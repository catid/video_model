"""Fused Triton 3.9 `VOSLoss v2` + bit-exact `top_z` reuse (`P0-K1a/b/c`).

Ultra-low-launch, zero-copy drop-in replacement (`FusedVOSLossV2`, `patch_vos_loss_v2`)
for `second_opt.vos.metrics.VOSLoss` (`loss_version="v2"`), compatible with both eager
mode and regional `torch.compile(mode="default", dynamic=False)`:

- Zero `.float()` / `.contiguous()` full-res copies: reads strided BF16/FP32
  `mask_logits[:, 1:]`, `mask_logits[:, :1]`, and `target_masks` directly in Triton.
- Exact `-inf`/`+inf` out-of-bounds `5x5` (arbitrary radius) morphological boundary band
  computed in registers and stored compactly as `uint8`.
- Exact 2-stage IEEE-754 radix OHEM selection (22-bit float precision = 14 mantissa bits,
  zero candidate overflow on constant/tied frames, exact consistent analytical backward).
- Exact bit-identical `top_z [N_frames, k_emp]` reuse between `empty_max_logit` and
  `joint_empty` (`logit(p_occ * sigmoid(z))` monotonicity identity).
- Fused Philox-PRNG FG-guaranteed + hardest-FP + deduplicated-uniform Lovasz sampler
  plus single-sort symmetric Lovasz-Hinge (`raw_err(-z, 1-y) == raw_err(z, y)` identity).
- Dedicated 1-launch lightweight Triton fwd+bwd op for `t=0` prompt reconstruction and
  native-resolution deep auxiliary heads (`aux_mask_logits`).
- Packed workspace allocations (1 int32 + 1 fp32 zero buffer) and fused scalar prep
  kernels eliminating ~90% of CPU launch overhead.
- 0-D GPU buffers for all dynamically annealed weights so `torch.compile` never
  recompiles when weights or `ohem_top_frac` anneal.
"""
from __future__ import annotations

import contextlib
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from second_opt.vos.metrics import (
    VOSLoss,
    _compute_joint_empty_loss,
    _morphological_boundary_band,
    _sampled_lovasz_hinge_visible,
    compute_corr_aux_loss,
    compute_pointrend_loss,
)

# ---------------------------------------------------------------------------
# Constants (fixed-tile SMEM <= 24 KB, well under 99 KB Blackwell ceiling)
# ---------------------------------------------------------------------------
_HIST_BINS: int = 2048
_HIST_STRIPES: int = 4
_MAX_Z_CAND: int = 4096
_META_F32_COLS: int = 24
_META_I32_COLS: int = 24

_HIST_BINS_C = tl.constexpr(2048)
_HIST_STRIPES_C = tl.constexpr(4)
_META_F32_COLS_C = tl.constexpr(24)
_META_I32_COLS_C = tl.constexpr(24)
_VALID_BIT_C = tl.constexpr(0x40000000)
_Y_BIT_C = tl.constexpr(0x20000000)
_IDX_MASK_C = tl.constexpr(0x1FFFFFFF)

# Layout of packed float32 `meta [N_frames, 24]`:
#   0: fg_area, 1: valid_cnt, 2: tp, 3: fp, 4: fn, 5: tp_b, 6: fp_b, 7: fn_b,
#   8: full_bce_num, 9: full_bce_den, 10: lov_fg_cnt, 11: lov_bg_cnt,
#  12: gt_vis, 13: scale_w, 14: has_vp, 15: fw, 16: vis_fw, 17: emp_fw,
#  18: ohem_above_num, 19: ohem_above_den, 20: frame_ohem, 21: alpha_tie,
#  22: ohem_den, 23: full_emp_sp_sum
#
# Layout of packed int32 `imeta [N_frames, 24]`:
#   0: ohem_b1, 1: ohem_krem1, 2: ohem_use_topk, 3: tau22,
#   4: z_b1, 5: z_above1, 6: z_cnt_b1, 7: z_need_refine,
#   8: z_tau (uint32 stored as int32), 9: z_shift, 10: z_above,
#  11: topz_strict_cnt, 12: zcand_cnt,
#  13: lov_fg_b1, 14: lov_fg_krem, 15: lov_fg_take,
#  16: lov_bg_b1, 17: lov_bg_krem, 18: lov_bg_take,
#  19: lov_fg_scnt, 20: lov_fg_tcnt, 21: lov_bg_scnt, 22: lov_bg_tcnt, 23: unused


# ---------------------------------------------------------------------------
# Inline Triton Device Helpers
# ---------------------------------------------------------------------------
@triton.jit
def _bce_with_logits_pw(z, y, pos_w):
    """Exact PyTorch `F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_w)`
    with zero catastrophic cancellation across (-inf, +inf) for binary and soft y.
    """
    wp = 1.0 + (pos_w - 1.0) * y
    abs_z = tl.abs(z)
    log1p_exp = tl.log(1.0 + tl.exp(-abs_z))
    pos_branch = (1.0 - y) * z + wp * log1p_exp
    neg_branch = (-pos_w * y) * z + wp * log1p_exp
    return tl.where(z >= 0.0, pos_branch, neg_branch)


@triton.jit
def _bce_with_logits_pw_grad(p, y, pos_w):
    wp = 1.0 + (pos_w - 1.0) * y
    return wp * p - pos_w * y


@triton.jit
def _softplus_stable(x):
    return tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))


@triton.jit
def _float_to_mono_u32(x):
    bits = x.to(tl.uint32, bitcast=True)
    sign_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    return bits ^ sign_mask


@triton.jit
def _nonneg_float_to_u32(x):
    return tl.maximum(x, 0.0).to(tl.uint32, bitcast=True)


# ---------------------------------------------------------------------------
# Pass 1: Strided Load + Exact Halo Band + Frame Stats + Level-1 Histograms
# ---------------------------------------------------------------------------
@triton.jit
def _vos_pass1_stats_band_hist_kernel(
    logits_ptr,
    targets_ptr,
    pv_ptr,
    gt_vis_in_ptr,
    band_out_ptr,
    meta_ptr,          # [N_frames, 24] fp32 (zero-initialized)
    hist_ohem1_ptr,    # [N_frames, 4, 2048] int32
    hist_z1_ptr,       # [N_frames, 4, 2048] int32
    hist_lov_fg_ptr,   # [N_frames, 2048] int32
    hist_lov_bg_ptr,   # [N_frames, 2048] int32
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_pb,
    stride_pt,
    stride_ph,
    stride_pw,
    pos_w,
    boundary_w,
    label_smooth,
    lov_seed_ptr,
    HAS_PV: tl.constexpr,
    COMPUTE_BAND: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    NEED_BD_TVERSKY: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    NEED_OHEM_HIST: tl.constexpr,
    NEED_Z_HIST: tl.constexpr,
    NEED_LOV_HIST: tl.constexpr,
    LOV_ERROR_ORDERED: tl.constexpr,
    RADIUS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_f = tl.program_id(2)

    b = pid_f // T_sub
    t = pid_f - b * T_sub

    offs_h = pid_y * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
    in_bounds = (offs_h < H)[:, None] & (offs_w < W)[None, :]

    l_base = logits_ptr + b * stride_lb + t * stride_lt
    t_base = targets_ptr + b * stride_tb + t * stride_tt

    z = tl.load(
        l_base + offs_h[:, None] * stride_lh + offs_w[None, :] * stride_lw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        t_base + offs_h[:, None] * stride_th + offs_w[None, :] * stride_tw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)

    if HAS_PV:
        p_base = pv_ptr + b * stride_pb + t * stride_pt
        pv = tl.load(
            p_base + offs_h[:, None] * stride_ph + offs_w[None, :] * stride_pw,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float32)
        pv_eff = tl.where(in_bounds, pv, 0.0)
        is_valid = in_bounds & (pv > 0.5)
    else:
        pv_eff = tl.where(in_bounds, 1.0, 0.0)
        is_valid = in_bounds

    if COMPUTE_BAND:
        dil = tl.full((BLOCK_H, BLOCK_W), -1.0e30, dtype=tl.float32)
        ero = tl.full((BLOCK_H, BLOCK_W), 1.0e30, dtype=tl.float32)
        for dr in tl.static_range(-RADIUS, RADIUS + 1):
            nh = offs_h + dr
            nh_ok = (nh >= 0) & (nh < H)
            for dc in tl.static_range(-RADIUS, RADIUS + 1):
                nw = offs_w + dc
                n_ok = nh_ok[:, None] & ((nw >= 0) & (nw < W))[None, :]
                nb = tl.load(
                    t_base + nh[:, None] * stride_th + nw[None, :] * stride_tw,
                    mask=n_ok,
                    other=0.0,
                ).to(tl.float32)
                if IS_SOFT_TARGETS:
                    nb = tl.where(nb > 0.0, 1.0, 0.0)
                dil = tl.where(n_ok, tl.maximum(dil, nb), dil)
                ero = tl.where(n_ok, tl.minimum(ero, nb), ero)
        band = tl.minimum(tl.maximum(dil - ero, 0.0), 1.0)
        band = tl.where(in_bounds, band, 0.0)
        band_u8 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(band * 255.0), 0.0), 255.0).to(tl.uint8)
        tl.store(band_out_ptr + pid_f * (H * W) + offs_h[:, None] * W + offs_w[None, :], band_u8, mask=in_bounds)
        band = band_u8.to(tl.float32) * (1.0 / 255.0)
    else:
        band = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    p = tl.sigmoid(z)
    fs_base = meta_ptr + pid_f * _META_F32_COLS_C

    if HAS_PV:
        p_m = p * pv_eff
        t_m = y * pv_eff
        tl.atomic_add(fs_base + 0, tl.sum(t_m))
        tl.atomic_add(fs_base + 1, tl.sum(pv_eff))
        tl.atomic_add(fs_base + 2, tl.sum(p_m * t_m))
        tl.atomic_add(fs_base + 3, tl.sum(p_m * (1.0 - y)))
        tl.atomic_add(fs_base + 4, tl.sum((1.0 - p) * t_m))
    else:
        tl.atomic_add(fs_base + 0, tl.sum(tl.where(in_bounds, y, 0.0)))
        tl.atomic_add(fs_base + 1, tl.sum(pv_eff))
        tl.atomic_add(fs_base + 2, tl.sum(tl.where(in_bounds, p * y, 0.0)))
        tl.atomic_add(fs_base + 3, tl.sum(tl.where(in_bounds, p * (1.0 - y), 0.0)))
        tl.atomic_add(fs_base + 4, tl.sum(tl.where(in_bounds, (1.0 - p) * y, 0.0)))

    if NEED_BD_TVERSKY:
        bw = band * pv_eff
        p_b = p * bw
        t_b = y * bw
        tl.atomic_add(fs_base + 5, tl.sum(p_b * y))
        tl.atomic_add(fs_base + 6, tl.sum(p_b * (1.0 - y)))
        tl.atomic_add(fs_base + 7, tl.sum((1.0 - p) * t_b))

    if USE_LABEL_SMOOTH:
        gv = tl.load(gt_vis_in_ptr + pid_f)
        t_bce = tl.where(gv > 0.5, y * (1.0 - label_smooth) + 0.5 * label_smooth, y)
    else:
        t_bce = y

    bce = _bce_with_logits_pw(z, t_bce, pos_w)
    if NEED_OHEM_BAND:
        pix_w = (1.0 + boundary_w * band) * pv_eff
    else:
        pix_w = pv_eff

    score_ohem = bce * pix_w
    tl.atomic_add(fs_base + 8, tl.sum(tl.where(in_bounds, score_ohem, 0.0)))
    tl.atomic_add(fs_base + 9, tl.sum(tl.where(in_bounds, pix_w, 0.0)))

    stripe = (pid_x + pid_y) & (_HIST_STRIPES_C - 1)

    if NEED_OHEM_HIST:
        score_ok = is_valid & (score_ohem == score_ohem)
        u_ohem = _nonneg_float_to_u32(tl.where(score_ok, score_ohem, 0.0))
        b1_ohem = tl.minimum(tl.maximum((u_ohem >> 20).to(tl.int32), 0), _HIST_BINS_C - 1)
        h_ohem_base = hist_ohem1_ptr + (pid_f * _HIST_STRIPES_C + stripe) * _HIST_BINS_C
        tl.atomic_add(h_ohem_base + b1_ohem, 1, mask=score_ok)

    if NEED_Z_HIST:
        z_ok = in_bounds & (z == z)
        z_masked = tl.where(is_valid & z_ok, z, -1.0e4)
        b1_z = tl.minimum(tl.maximum((_float_to_mono_u32(z_masked) >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)
        h_z_base = hist_z1_ptr + (pid_f * _HIST_STRIPES_C + stripe) * _HIST_BINS_C
        tl.atomic_add(h_z_base + b1_z, 1, mask=in_bounds)

    if NEED_LOV_HIST:
        lov_seed = tl.load(lov_seed_ptr)
        flat_idx = offs_h[:, None] * W + offs_w[None, :]
        u_rng = tl.rand(lov_seed + pid_f * 1315423911, flat_idx)
        y_lov = tl.where(y > 0.0, 1.0, 0.0) if IS_SOFT_TARGETS else tl.where(y > 0.5, 1.0, 0.0)
        z_ok_l = z == z
        is_fg = is_valid & z_ok_l & (y_lov > 0.5)
        is_bg = is_valid & z_ok_l & (y_lov <= 0.5)
        tl.atomic_add(fs_base + 10, tl.sum(tl.where(is_fg, 1.0, 0.0)))
        tl.atomic_add(fs_base + 11, tl.sum(tl.where(is_bg, 1.0, 0.0)))

        z_safe = tl.where(z_ok_l, z, 0.0)
        if LOV_ERROR_ORDERED:
            s_fg = -z_safe + 0.25 * u_rng
            s_bg = z_safe + 0.25 * u_rng
        else:
            s_fg = -tl.abs(z_safe) + 0.25 * u_rng
            s_bg = -tl.abs(z_safe) + 0.25 * u_rng

        b_fg = tl.minimum(tl.maximum((_float_to_mono_u32(s_fg) >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)
        b_bg = tl.minimum(tl.maximum((_float_to_mono_u32(s_bg) >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)
        tl.atomic_add(hist_lov_fg_ptr + pid_f * _HIST_BINS_C + b_fg, 1, mask=is_fg)
        tl.atomic_add(hist_lov_bg_ptr + pid_f * _HIST_BINS_C + b_bg, 1, mask=is_bg)


# ---------------------------------------------------------------------------
# Packed L1 Histogram Resolver (1 CTA per frame, writes directly into meta/imeta)
# ---------------------------------------------------------------------------
@triton.jit
def _vos_resolve_l1_kernel(
    meta_ptr,
    imeta_ptr,
    hist_ohem1_ptr,
    hist_z1_ptr,
    hist_lov_fg_ptr,
    hist_lov_bg_ptr,
    ohem_top_frac_ptr,
    gt_vis_ov_ptr,
    scale_w_ov_ptr,
    vf_ptr,
    sw_ptr,
    HW,
    T_sub,
    ohem_min_pixels,
    k_emp,
    k_lov_fg,
    k_lov_bg,
    scale_area_beta,
    scale_area_ref,
    scale_area_min,
    scale_area_max,
    HAS_PV: tl.constexpr,
    HAS_GT_VIS_OV: tl.constexpr,
    HAS_SCALE_W_OV: tl.constexpr,
    LIGHTWEIGHT: tl.constexpr,
    NEED_OHEM_HIST: tl.constexpr,
    NEED_Z_HIST: tl.constexpr,
    NEED_LOV_HIST: tl.constexpr,
    HIST_BINS: tl.constexpr,
    HIST_STRIPES: tl.constexpr,
    MAX_Z_CAND: tl.constexpr,
):
    f = tl.program_id(0)
    b = f // T_sub

    m_base = meta_ptr + f * _META_F32_COLS_C
    i_base = imeta_ptr + f * _META_I32_COLS_C

    fg_area = tl.load(m_base + 0)
    valid_cnt = tl.load(m_base + 1)
    vf_f = tl.load(vf_ptr + f)
    sw_b = tl.load(sw_ptr + b)

    if HAS_PV:
        has_vp = tl.where(valid_cnt > 0.0, 1.0, 0.0) * vf_f
    else:
        has_vp = vf_f
        valid_cnt = HW.to(tl.float32)

    if HAS_GT_VIS_OV:
        gt_vis = tl.load(gt_vis_ov_ptr + f)
    else:
        gt_vis = tl.where(fg_area > 0.5, 1.0, 0.0)

    if HAS_SCALE_W_OV:
        scale_w = tl.load(scale_w_ov_ptr + f)
    else:
        if scale_area_beta > 0.0:
            area_frac = tl.maximum(fg_area / tl.maximum(valid_cnt, 1.0), scale_area_min)
            sw_raw = tl.exp(scale_area_beta * tl.log(scale_area_ref / area_frac))
            scale_w = tl.minimum(tl.maximum(sw_raw, 1.0), scale_area_max)
        else:
            scale_w = 1.0

    fw = has_vp * sw_b
    vis_fw = fw * gt_vis * scale_w
    emp_fw = fw * (1.0 - gt_vis)

    tl.store(m_base + 12, gt_vis)
    tl.store(m_base + 13, scale_w)
    tl.store(m_base + 14, has_vp)
    tl.store(m_base + 15, fw)
    tl.store(m_base + 16, vis_fw)
    tl.store(m_base + 17, emp_fw)

    bins = tl.arange(0, HIST_BINS)
    rev_bins = (HIST_BINS - 1) - bins

    if NEED_OHEM_HIST:
        frac = tl.load(ohem_top_frac_ptr)
        k_raw = tl.extra.cuda.libdevice.rint(HW.to(tl.float32) * frac).to(tl.int32)
        k_ohem = tl.minimum(HW, tl.maximum(ohem_min_pixels, k_raw))
        use_topk = (not LIGHTWEIGHT) & (k_ohem < HW) & (frac < 1.0)
        tl.store(i_base + 2, tl.where(use_topk, 1, 0))

        h_rev = tl.zeros((HIST_BINS,), dtype=tl.int32)
        for s in tl.static_range(0, HIST_STRIPES):
            h_rev += tl.load(hist_ohem1_ptr + (f * HIST_STRIPES + s) * HIST_BINS + rev_bins)
        total_valid = tl.sum(h_rev)
        k_eff = tl.minimum(k_ohem, total_valid)
        cs = tl.cumsum(h_rev, axis=0)
        ge_mask = (cs >= k_eff) & (k_eff > 0)
        best_rev = tl.min(tl.where(ge_mask, bins, HIST_BINS), axis=0)
        best_rev = tl.where(best_rev >= HIST_BINS, HIST_BINS - 1, best_rev)
        b1 = (HIST_BINS - 1) - best_rev
        above_cnt = tl.sum(tl.where(bins < best_rev, h_rev, 0))
        k_rem = tl.maximum(k_eff - above_cnt, 0)
        tl.store(i_base + 0, b1)
        tl.store(i_base + 1, k_rem)

    if NEED_Z_HIST:
        h_z_rev = tl.zeros((HIST_BINS,), dtype=tl.int32)
        for s in tl.static_range(0, HIST_STRIPES):
            h_z_rev += tl.load(hist_z1_ptr + (f * HIST_STRIPES + s) * HIST_BINS + rev_bins)
        cs_z = tl.cumsum(h_z_rev, axis=0)
        best_z_rev = tl.min(tl.where(cs_z >= k_emp, bins, HIST_BINS), axis=0)
        best_z_rev = tl.where(best_z_rev >= HIST_BINS, HIST_BINS - 1, best_z_rev)
        b1_z = (HIST_BINS - 1) - best_z_rev
        above_z = tl.sum(tl.where(bins < best_z_rev, h_z_rev, 0))
        cnt_b1_z = tl.sum(tl.where(bins == best_z_rev, h_z_rev, 0))
        need_ref = tl.where((emp_fw > 0.0) & (cnt_b1_z > MAX_Z_CAND), 1, 0)
        tl.store(i_base + 4, b1_z)
        tl.store(i_base + 5, above_z)
        tl.store(i_base + 6, cnt_b1_z)
        tl.store(i_base + 7, need_ref)
        # Default tau/shift/above when no L2 refinement is needed
        tl.store(i_base + 8, b1_z)
        tl.store(i_base + 9, 21)
        tl.store(i_base + 10, above_z)

    if NEED_LOV_HIST:
        n_fg = tl.load(m_base + 10).to(tl.int32)
        n_bg = tl.load(m_base + 11).to(tl.int32)
        k_pair = k_lov_fg + k_lov_bg
        take_fg = tl.minimum(n_fg, tl.maximum(k_lov_fg, k_pair - n_bg))
        take_bg = tl.minimum(n_bg, k_pair - take_fg)
        tl.store(i_base + 15, take_fg)
        tl.store(i_base + 18, take_bg)

        hf_rev = tl.load(hist_lov_fg_ptr + f * HIST_BINS + rev_bins)
        cs_f = tl.cumsum(hf_rev, axis=0)
        best_f_rev = tl.min(tl.where((cs_f >= take_fg) & (take_fg > 0), bins, HIST_BINS), axis=0)
        best_f_rev = tl.where(best_f_rev >= HIST_BINS, HIST_BINS - 1, best_f_rev)
        b1_fg = (HIST_BINS - 1) - best_f_rev
        above_fg = tl.sum(tl.where(bins < best_f_rev, hf_rev, 0))
        tl.store(i_base + 13, b1_fg)
        tl.store(i_base + 14, tl.maximum(take_fg - above_fg, 0))

        hb_rev = tl.load(hist_lov_bg_ptr + f * HIST_BINS + rev_bins)
        cs_b = tl.cumsum(hb_rev, axis=0)
        best_b_rev = tl.min(tl.where((cs_b >= take_bg) & (take_bg > 0), bins, HIST_BINS), axis=0)
        best_b_rev = tl.where(best_b_rev >= HIST_BINS, HIST_BINS - 1, best_b_rev)
        b1_bg = (HIST_BINS - 1) - best_b_rev
        above_bg = tl.sum(tl.where(bins < best_b_rev, hb_rev, 0))
        tl.store(i_base + 16, b1_bg)
        tl.store(i_base + 17, tl.maximum(take_bg - above_bg, 0))


# ---------------------------------------------------------------------------
# Rare Guard Kernels: Refine top_z L2 ONLY if cnt_b1_z > MAX_Z_CAND (2 us no-op normally)
# ---------------------------------------------------------------------------
@triton.jit
def _vos_z_refine_l2_hist_kernel(
    logits_ptr,
    pv_ptr,
    imeta_ptr,
    hist_z2_ptr,
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_pb,
    stride_pt,
    stride_ph,
    stride_pw,
    HAS_PV: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_f = tl.program_id(2)
    i_base = imeta_ptr + pid_f * _META_I32_COLS_C
    if tl.load(i_base + 7) == 0:
        return

    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    b = pid_f // T_sub
    t = pid_f - b * T_sub
    b1_z = tl.load(i_base + 4)

    offs_h = pid_y * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
    in_bounds = (offs_h < H)[:, None] & (offs_w < W)[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + offs_h[:, None] * stride_lh + offs_w[None, :] * stride_lw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)
    if HAS_PV:
        pv = tl.load(
            pv_ptr + b * stride_pb + t * stride_pt + offs_h[:, None] * stride_ph + offs_w[None, :] * stride_pw,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float32)
        is_valid = in_bounds & (pv > 0.5)
    else:
        is_valid = in_bounds

    u_z = _float_to_mono_u32(tl.where(is_valid & (z == z), z, -1.0e4))
    b1 = tl.minimum(tl.maximum((u_z >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)
    hit = in_bounds & (b1 == b1_z)
    b2 = tl.minimum(tl.maximum(((u_z >> 10) & 0x7FF).to(tl.int32), 0), _HIST_BINS_C - 1)
    tl.atomic_add(hist_z2_ptr + pid_f * _HIST_BINS_C + b2, 1, mask=hit)


@triton.jit
def _vos_z_refine_l2_resolve_kernel(
    hist_z2_ptr,
    imeta_ptr,
    k_emp,
    HIST_BINS: tl.constexpr,
):
    f = tl.program_id(0)
    i_base = imeta_ptr + f * _META_I32_COLS_C
    if tl.load(i_base + 7) == 0:
        return
    b1_z = tl.load(i_base + 4)
    above1 = tl.load(i_base + 5)

    bins = tl.arange(0, HIST_BINS)
    rev_bins = (HIST_BINS - 1) - bins
    h2_rev = tl.load(hist_z2_ptr + f * HIST_BINS + rev_bins)
    k_rem1 = tl.maximum(k_emp - above1, 0)
    cs = tl.cumsum(h2_rev, axis=0)
    best_rev = tl.min(tl.where((cs >= k_rem1) & (k_rem1 > 0), bins, HIST_BINS), axis=0)
    best_rev = tl.where(best_rev >= HIST_BINS, HIST_BINS - 1, best_rev)
    b2_z = (HIST_BINS - 1) - best_rev
    above2 = tl.sum(tl.where(bins < best_rev, h2_rev, 0))
    tau22 = ((b1_z.to(tl.uint32) << 11) | b2_z.to(tl.uint32)).to(tl.int32)
    tl.store(i_base + 8, tau22)
    tl.store(i_base + 9, 10)
    tl.store(i_base + 10, above1 + above2)


# ---------------------------------------------------------------------------
# Pass 2: OHEM Level-2 + top_z Compaction + Lovasz FG/BG Compaction
# ---------------------------------------------------------------------------
@triton.jit
def _vos_pass2_ohem_topz_lov_kernel(
    logits_ptr,
    targets_ptr,
    pv_ptr,
    band_u8_ptr,
    meta_ptr,
    imeta_ptr,
    hist_ohem2_cnt_ptr,
    hist_ohem2_num_ptr,
    hist_ohem2_den_ptr,
    topz_strict_val_ptr,
    topz_strict_idxv_ptr,
    zcand_val_ptr,
    zcand_idxv_ptr,
    lov_z_out_ptr,
    lov_idx_yv_out_ptr,
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_pb,
    stride_pt,
    stride_ph,
    stride_pw,
    pos_w,
    boundary_w,
    label_smooth,
    lov_seed_ptr,
    k_emp,
    k_lov_total,
    HAS_PV: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_TOPZ: tl.constexpr,
    DO_LOV: tl.constexpr,
    LOV_ERROR_ORDERED: tl.constexpr,
    MAX_Z_CAND: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_f = tl.program_id(2)

    m_base = meta_ptr + pid_f * _META_F32_COLS_C
    i_base = imeta_ptr + pid_f * _META_I32_COLS_C

    use_ohem_f = tl.load(i_base + 2) if DO_OHEM else 0
    do_z_f = (tl.load(m_base + 17) > 0.0) if DO_TOPZ else False
    do_lov_f = (tl.load(m_base + 16) > 0.0) if DO_LOV else False

    if (use_ohem_f == 0) & (not do_z_f) & (not do_lov_f):
        return

    b = pid_f // T_sub
    t = pid_f - b * T_sub
    offs_h = pid_y * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
    in_bounds = (offs_h < H)[:, None] & (offs_w < W)[None, :]
    flat_idx = offs_h[:, None] * W + offs_w[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + offs_h[:, None] * stride_lh + offs_w[None, :] * stride_lw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)

    if HAS_PV:
        pv = tl.load(
            pv_ptr + b * stride_pb + t * stride_pt + offs_h[:, None] * stride_ph + offs_w[None, :] * stride_pw,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float32)
        pv_eff = tl.where(in_bounds, pv, 0.0)
        is_valid = in_bounds & (pv > 0.5)
    else:
        pv_eff = tl.where(in_bounds, 1.0, 0.0)
        is_valid = in_bounds

    if (use_ohem_f != 0) | do_lov_f:
        y = tl.load(
            targets_ptr + b * stride_tb + t * stride_tt + offs_h[:, None] * stride_th + offs_w[None, :] * stride_tw,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float32)
    else:
        y = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    # 1. OHEM Level-2
    if DO_OHEM:
        if use_ohem_f != 0:
            if NEED_OHEM_BAND:
                band_u8 = tl.load(band_u8_ptr + pid_f * (H * W) + flat_idx, mask=in_bounds, other=0)
                pix_w = (1.0 + boundary_w * (band_u8.to(tl.float32) * (1.0 / 255.0))) * pv_eff
            else:
                pix_w = pv_eff

            if USE_LABEL_SMOOTH:
                gv = tl.load(m_base + 12)
                t_bce = tl.where(gv > 0.5, y * (1.0 - label_smooth) + 0.5 * label_smooth, y)
            else:
                t_bce = y

            score = _bce_with_logits_pw(z, t_bce, pos_w) * pix_w
            score_ok = is_valid & (score == score)
            u_ohem = _nonneg_float_to_u32(tl.where(score_ok, score, 0.0))
            b1 = tl.minimum(tl.maximum((u_ohem >> 20).to(tl.int32), 0), _HIST_BINS_C - 1)
            b1_star = tl.load(i_base + 0)

            above = score_ok & (b1 > b1_star)
            tl.atomic_add(m_base + 18, tl.sum(tl.where(above, score, 0.0)))
            tl.atomic_add(m_base + 19, tl.sum(tl.where(above, pix_w, 0.0)))

            on_b1 = score_ok & (b1 == b1_star)
            b2 = tl.minimum(tl.maximum(((u_ohem >> 9) & 0x7FF).to(tl.int32), 0), _HIST_BINS_C - 1)
            off2 = pid_f * _HIST_BINS_C + b2
            tl.atomic_add(hist_ohem2_cnt_ptr + off2, 1, mask=on_b1)
            tl.atomic_add(hist_ohem2_num_ptr + off2, score, mask=on_b1)
            tl.atomic_add(hist_ohem2_den_ptr + off2, pix_w, mask=on_b1)

    # 2. Top-Z compaction (only on empty frames; packs is_valid into bit 30 of idx!)
    if DO_TOPZ:
        if do_z_f:
            z_ok = is_valid & (z == z)
            z_masked = tl.where(z_ok, z, -1.0e4)
            idxv = flat_idx | tl.where(z_ok, _VALID_BIT_C, 0)
            u_z = _float_to_mono_u32(z_masked)
            sh_z = tl.load(i_base + 9).to(tl.uint32)
            tau_z = tl.load(i_base + 8).to(tl.uint32)
            key_z = u_z >> sh_z

            is_strict = in_bounds & (key_z > tau_z)
            n_strict = tl.sum(is_strict.to(tl.int32))
            if n_strict > 0:
                base_s = tl.atomic_add(i_base + 11, n_strict)
                fl = tl.reshape(is_strict.to(tl.int32), (BLOCK_H * BLOCK_W,))
                slot = base_s + tl.cumsum(fl, axis=0) - 1
                m_s = (fl != 0) & (slot < k_emp)
                tl.store(topz_strict_val_ptr + pid_f * k_emp + slot, tl.reshape(z_masked, (BLOCK_H * BLOCK_W,)), mask=m_s)
                tl.store(topz_strict_idxv_ptr + pid_f * k_emp + slot, tl.reshape(idxv, (BLOCK_H * BLOCK_W,)), mask=m_s)

            is_cand = in_bounds & (key_z == tau_z)
            n_cand = tl.sum(is_cand.to(tl.int32))
            if n_cand > 0:
                base_c = tl.atomic_add(i_base + 12, n_cand)
                if base_c < MAX_Z_CAND:
                    fl = tl.reshape(is_cand.to(tl.int32), (BLOCK_H * BLOCK_W,))
                    slot = base_c + tl.cumsum(fl, axis=0) - 1
                    m_c = (fl != 0) & (slot < MAX_Z_CAND)
                    tl.store(zcand_val_ptr + pid_f * MAX_Z_CAND + slot, tl.reshape(z_masked, (BLOCK_H * BLOCK_W,)), mask=m_c)
                    tl.store(zcand_idxv_ptr + pid_f * MAX_Z_CAND + slot, tl.reshape(idxv, (BLOCK_H * BLOCK_W,)), mask=m_c)

    # 3. Lovasz FG & BG compaction (packs v in bit 30, y in bit 29, flat_idx in bits 0..28!)
    if DO_LOV:
        if do_lov_f:
            lov_seed = tl.load(lov_seed_ptr)
            u_rng = tl.rand(lov_seed + pid_f * 1315423911, flat_idx)
            y_lov = tl.where(y > 0.0, 1.0, 0.0) if IS_SOFT_TARGETS else tl.where(y > 0.5, 1.0, 0.0)
            z_ok_l = z == z
            is_fg = is_valid & z_ok_l & (y_lov > 0.5)
            is_bg = is_valid & z_ok_l & (y_lov <= 0.5)

            z_safe = tl.where(z_ok_l, z, 0.0)
            if LOV_ERROR_ORDERED:
                s_fg = -z_safe + 0.25 * u_rng
                s_bg = z_safe + 0.25 * u_rng
            else:
                s_fg = -tl.abs(z_safe) + 0.25 * u_rng
                s_bg = -tl.abs(z_safe) + 0.25 * u_rng

            b_fg = tl.minimum(tl.maximum((_float_to_mono_u32(s_fg) >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)
            b_bg = tl.minimum(tl.maximum((_float_to_mono_u32(s_bg) >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)

            b1_fg = tl.load(i_base + 13)
            krem_fg = tl.load(i_base + 14)
            take_fg = tl.load(i_base + 15)
            above_fg_cap = take_fg - krem_fg

            b1_bg = tl.load(i_base + 16)
            krem_bg = tl.load(i_base + 17)
            take_bg = tl.load(i_base + 18)
            above_bg_cap = take_bg - krem_bg

            z_flat = tl.reshape(z, (BLOCK_H * BLOCK_W,))
            i_fg_flat = tl.reshape(flat_idx | _VALID_BIT_C | _Y_BIT_C, (BLOCK_H * BLOCK_W,))
            i_bg_flat = tl.reshape(flat_idx | _VALID_BIT_C, (BLOCK_H * BLOCK_W,))
            row_base = pid_f * k_lov_total

            fg_strict = is_fg & (b_fg > b1_fg)
            n_fgs = tl.sum(fg_strict.to(tl.int32))
            if n_fgs > 0:
                base = tl.atomic_add(i_base + 19, n_fgs)
                fl = tl.reshape(fg_strict.to(tl.int32), (BLOCK_H * BLOCK_W,))
                slot = base + tl.cumsum(fl, axis=0) - 1
                m = (fl != 0) & (slot < above_fg_cap)
                tl.store(lov_z_out_ptr + row_base + slot, z_flat, mask=m)
                tl.store(lov_idx_yv_out_ptr + row_base + slot, i_fg_flat, mask=m)

            fg_tie = is_fg & (b_fg == b1_fg)
            n_fgt = tl.sum(fg_tie.to(tl.int32))
            if (n_fgt > 0) & (krem_fg > 0):
                base = tl.atomic_add(i_base + 20, n_fgt)
                if base < krem_fg:
                    fl = tl.reshape(fg_tie.to(tl.int32), (BLOCK_H * BLOCK_W,))
                    loc = base + tl.cumsum(fl, axis=0) - 1
                    m = (fl != 0) & (loc < krem_fg)
                    slot = above_fg_cap + loc
                    tl.store(lov_z_out_ptr + row_base + slot, z_flat, mask=m)
                    tl.store(lov_idx_yv_out_ptr + row_base + slot, i_fg_flat, mask=m)

            bg_strict = is_bg & (b_bg > b1_bg)
            n_bgs = tl.sum(bg_strict.to(tl.int32))
            if n_bgs > 0:
                base = tl.atomic_add(i_base + 21, n_bgs)
                fl = tl.reshape(bg_strict.to(tl.int32), (BLOCK_H * BLOCK_W,))
                loc = base + tl.cumsum(fl, axis=0) - 1
                m = (fl != 0) & (loc < above_bg_cap)
                slot = take_fg + loc
                tl.store(lov_z_out_ptr + row_base + slot, z_flat, mask=m)
                tl.store(lov_idx_yv_out_ptr + row_base + slot, i_bg_flat, mask=m)

            bg_tie = is_bg & (b_bg == b1_bg)
            n_bgt = tl.sum(bg_tie.to(tl.int32))
            if (n_bgt > 0) & (krem_bg > 0):
                base = tl.atomic_add(i_base + 22, n_bgt)
                if base < krem_bg:
                    fl = tl.reshape(bg_tie.to(tl.int32), (BLOCK_H * BLOCK_W,))
                    loc = base + tl.cumsum(fl, axis=0) - 1
                    m = (fl != 0) & (loc < krem_bg)
                    slot = take_fg + above_bg_cap + loc
                    tl.store(lov_z_out_ptr + row_base + slot, z_flat, mask=m)
                    tl.store(lov_idx_yv_out_ptr + row_base + slot, i_bg_flat, mask=m)


# ---------------------------------------------------------------------------
# Packed L2 OHEM Resolver + Final Scalar Loss Reduction (2 tiny launches!)
# ---------------------------------------------------------------------------
@triton.jit
def _vos_resolve_ohem_l2_kernel(
    meta_ptr,
    imeta_ptr,
    hist_ohem2_cnt_ptr,
    hist_ohem2_num_ptr,
    hist_ohem2_den_ptr,
    HIST_BINS: tl.constexpr,
):
    f = tl.program_id(0)
    m_base = meta_ptr + f * _META_F32_COLS_C
    i_base = imeta_ptr + f * _META_I32_COLS_C
    use_topk = tl.load(i_base + 2)
    if use_topk == 0:
        num = tl.load(m_base + 8)
        den = tl.maximum(tl.load(m_base + 9), 1.0)
        tl.store(m_base + 20, num / den)
        tl.store(m_base + 21, 1.0)
        tl.store(m_base + 22, den)
        tl.store(i_base + 3, 0)
        return

    b1 = tl.load(i_base + 0)
    k_rem1 = tl.load(i_base + 1)
    above_num = tl.load(m_base + 18)
    above_den = tl.load(m_base + 19)

    bins = tl.arange(0, HIST_BINS)
    rev_bins = (HIST_BINS - 1) - bins
    off = f * HIST_BINS + rev_bins
    h_cnt = tl.load(hist_ohem2_cnt_ptr + off)
    h_num = tl.load(hist_ohem2_num_ptr + off)
    h_den = tl.load(hist_ohem2_den_ptr + off)

    cs = tl.cumsum(h_cnt, axis=0)
    best_rev = tl.min(tl.where((cs >= k_rem1) & (k_rem1 > 0), bins, HIST_BINS), axis=0)
    best_rev = tl.where(best_rev >= HIST_BINS, HIST_BINS - 1, best_rev)
    b2 = (HIST_BINS - 1) - best_rev

    above2_cnt = tl.sum(tl.where(bins < best_rev, h_cnt, 0))
    above2_num = tl.sum(tl.where(bins < best_rev, h_num, 0.0))
    above2_den = tl.sum(tl.where(bins < best_rev, h_den, 0.0))

    tie_cnt = tl.sum(tl.where(bins == best_rev, h_cnt, 0))
    tie_num = tl.sum(tl.where(bins == best_rev, h_num, 0.0))
    tie_den = tl.sum(tl.where(bins == best_rev, h_den, 0.0))

    k_rem2 = tl.maximum(k_rem1 - above2_cnt, 0)
    alpha_tie = tl.where(tie_cnt > 0, k_rem2.to(tl.float32) / tie_cnt.to(tl.float32), 0.0)
    alpha_tie = tl.minimum(tl.maximum(alpha_tie, 0.0), 1.0)

    tot_num = above_num + above2_num + alpha_tie * tie_num
    tot_den = tl.maximum(above_den + above2_den + alpha_tie * tie_den, 1.0)

    tl.store(m_base + 20, tot_num / tot_den)
    tl.store(m_base + 21, alpha_tie)
    tl.store(m_base + 22, tot_den)
    tl.store(i_base + 3, (b1 << 11) | b2)


@triton.jit
def _vos_reduce_losses_kernel(
    meta_ptr,
    losses_out_ptr,  # [3]: loss_ohem, loss_tversky, loss_bd_tversky
    N_frames,
    tversky_alpha,
    tversky_beta,
    dice_eps,
    DO_OHEM: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_BD_TVERSKY: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    """Single-CTA kernel computing all 3 core scalar losses from `meta [N_frames, 24]`."""
    offs = tl.arange(0, BLOCK_F)
    m = offs < N_frames
    base = meta_ptr + offs * _META_F32_COLS_C

    fw = tl.load(base + 15, mask=m, other=0.0)
    vis_fw = tl.load(base + 16, mask=m, other=0.0)
    fw_sum_raw = tl.sum(fw)
    fw_sum = tl.maximum(fw_sum_raw, 1.0)
    any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)
    vis_sum_raw = tl.sum(vis_fw)
    vis_sum = tl.maximum(vis_sum_raw, 1.0)
    any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)

    if DO_OHEM:
        f_ohem = tl.load(base + 20, mask=m, other=0.0)
        l_ohem = tl.sum(f_ohem * fw) / fw_sum * any_valid
    else:
        l_ohem = 0.0

    if DO_TVERSKY:
        tp = tl.load(base + 2, mask=m, other=0.0)
        fp = tl.load(base + 3, mask=m, other=0.0)
        fn = tl.load(base + 4, mask=m, other=0.0)
        f_tv = 1.0 - (tp + dice_eps) / (tp + tversky_alpha * fp + tversky_beta * fn + dice_eps)
        l_tv = tl.sum(tl.where(m, f_tv * vis_fw, 0.0)) / vis_sum * any_vis
    else:
        l_tv = 0.0

    if DO_BD_TVERSKY:
        tp_b = tl.load(base + 5, mask=m, other=0.0)
        fp_b = tl.load(base + 6, mask=m, other=0.0)
        fn_b = tl.load(base + 7, mask=m, other=0.0)
        f_bdtv = 1.0 - (tp_b + dice_eps) / (tp_b + tversky_alpha * fp_b + tversky_beta * fn_b + dice_eps)
        l_bdtv = tl.sum(tl.where(m, f_bdtv * vis_fw, 0.0)) / vis_sum * any_vis
    else:
        l_bdtv = 0.0

    tl.store(losses_out_ptr + 0, l_ohem)
    tl.store(losses_out_ptr + 1, l_tv)
    tl.store(losses_out_ptr + 2, l_bdtv)


# ---------------------------------------------------------------------------
# Tiny Lovasz Uniform Pool Fill (packed idx_yv!)
# ---------------------------------------------------------------------------
@triton.jit
def _vos_lovasz_uni_fill_kernel(
    logits_ptr,
    targets_ptr,
    pv_ptr,
    meta_ptr,
    imeta_ptr,
    lov_z_out_ptr,
    lov_idx_yv_out_ptr,
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_pb,
    stride_pt,
    stride_ph,
    stride_pw,
    lov_seed_ptr,
    k_pair,
    k_uni,
    k_lov_total,
    HAS_PV: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    LOV_ERROR_ORDERED: tl.constexpr,
    BLOCK_U: tl.constexpr,
):
    pid_u = tl.program_id(0)
    pid_f = tl.program_id(1)
    if tl.load(meta_ptr + pid_f * _META_F32_COLS_C + 16) <= 0.0:
        return

    lov_seed = tl.load(lov_seed_ptr)
    uni_seed = lov_seed ^ 0x517CC1B7
    offs = pid_u * BLOCK_U + tl.arange(0, BLOCK_U)
    mask = offs < k_uni
    hw = H * W
    r_u32 = tl.randint(uni_seed + pid_f * 1000003, offs).to(tl.uint32)
    idx_uni = (r_u32 % hw.to(tl.uint32)).to(tl.int32)
    ih = idx_uni // W
    iw = idx_uni - ih * W

    b = pid_f // T_sub
    t = pid_f - b * T_sub
    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + ih * stride_lh + iw * stride_lw,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + ih * stride_th + iw * stride_tw,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    is_y1 = (y > 0.0) if IS_SOFT_TARGETS else (y > 0.5)

    if HAS_PV:
        pv = tl.load(
            pv_ptr + b * stride_pb + t * stride_pt + ih * stride_ph + iw * stride_pw,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        is_valid = mask & (pv > 0.5) & (z == z)
    else:
        is_valid = mask & (z == z)

    u_rng = tl.rand(lov_seed + pid_f * 1315423911, idx_uni)
    z_safe = tl.where(z == z, z, 0.0)
    if LOV_ERROR_ORDERED:
        s_fg = -z_safe + 0.25 * u_rng
        s_bg = z_safe + 0.25 * u_rng
    else:
        s_fg = -tl.abs(z_safe) + 0.25 * u_rng
        s_bg = -tl.abs(z_safe) + 0.25 * u_rng
    b_fg = tl.minimum(tl.maximum((_float_to_mono_u32(s_fg) >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)
    b_bg = tl.minimum(tl.maximum((_float_to_mono_u32(s_bg) >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)
    i_base = imeta_ptr + pid_f * _META_I32_COLS_C
    b1_fg = tl.load(i_base + 13)
    b1_bg = tl.load(i_base + 16)

    already_picked = tl.where(is_y1, b_fg >= b1_fg, b_bg >= b1_bg)
    fresh = is_valid & (~already_picked)
    packed = idx_uni | tl.where(fresh, _VALID_BIT_C, 0) | tl.where(is_y1, _Y_BIT_C, 0)

    dst = pid_f * k_lov_total + k_pair + offs
    tl.store(lov_z_out_ptr + dst, z, mask=mask)
    tl.store(lov_idx_yv_out_ptr + dst, packed, mask=mask)


# ---------------------------------------------------------------------------
# Fused Single-Sort Symmetric Lovasz-Hinge (reads packed idx_yv OR separate y/v)
# ---------------------------------------------------------------------------
@triton.jit
def _vos_lovasz_sym_sorted_kernel(
    err_sorted_ptr,
    perm_ptr,
    y_ptr,
    v_ptr,
    frame_lov_out_ptr,
    dz_sorted_out_ptr,
    K,
    HAS_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    f = tl.program_id(0)
    row_base = f * K

    gts1 = 0.0
    gts2 = 0.0
    for start in range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        m = offs < K
        p_idx = tl.load(perm_ptr + row_base + offs, mask=m, other=0)
        y_val = tl.load(y_ptr + row_base + p_idx, mask=m, other=0.0)
        if HAS_V:
            v_val = tl.load(v_ptr + row_base + p_idx, mask=m, other=0.0)
            y1 = y_val * v_val
            y2 = (1.0 - y_val) * v_val
        else:
            y1 = y_val
            y2 = 1.0 - y_val
        gts1 += tl.sum(tl.where(m, y1, 0.0))
        gts2 += tl.sum(tl.where(m, y2, 0.0))

    cs_y1 = 0.0
    cs_ny1 = 0.0
    cs_y2 = 0.0
    cs_ny2 = 0.0
    loss_acc = 0.0

    for start in range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        m = offs < K
        err = tl.load(err_sorted_ptr + row_base + offs, mask=m, other=-1.0e9)
        p_idx = tl.load(perm_ptr + row_base + offs, mask=m, other=0)
        y_val = tl.load(y_ptr + row_base + p_idx, mask=m, other=0.0)
        if HAS_V:
            v_val = tl.load(v_ptr + row_base + p_idx, mask=m, other=0.0)
            y1 = tl.where(m, y_val * v_val, 0.0)
            y2 = tl.where(m, (1.0 - y_val) * v_val, 0.0)
            valid_pos = m & (v_val > 0.5)
        else:
            y1 = tl.where(m, y_val, 0.0)
            y2 = tl.where(m, 1.0 - y_val, 0.0)
            valid_pos = m

        ny1 = tl.where(m, 1.0 - y1, 0.0)
        ny2 = tl.where(m, 1.0 - y2, 0.0)

        loc_y1 = cs_y1 + tl.cumsum(y1, axis=0)
        loc_ny1 = cs_ny1 + tl.cumsum(ny1, axis=0)
        loc_y2 = cs_y2 + tl.cumsum(y2, axis=0)
        loc_ny2 = cs_ny2 + tl.cumsum(ny2, axis=0)

        j1 = 1.0 - (gts1 - loc_y1) / tl.maximum(gts1 + loc_ny1, 1.0)
        j2 = 1.0 - (gts2 - loc_y2) / tl.maximum(gts2 + loc_ny2, 1.0)

        is_first = offs == 0
        jp1 = tl.where(is_first, 0.0, 1.0 - (gts1 - (loc_y1 - y1)) / tl.maximum(gts1 + (loc_ny1 - ny1), 1.0))
        jp2 = tl.where(is_first, 0.0, 1.0 - (gts2 - (loc_y2 - y2)) / tl.maximum(gts2 + (loc_ny2 - ny2), 1.0))

        g_sum = 0.5 * ((j1 - jp1) + (j2 - jp2))
        loss_acc += tl.sum(tl.where(m, tl.maximum(err, 0.0) * g_sum, 0.0))

        signs = 2.0 * y_val - 1.0
        tl.store(dz_sorted_out_ptr + row_base + offs, tl.where(valid_pos & (err > 0.0), -signs * g_sum, 0.0), mask=m)

        cs_y1 += tl.sum(y1)
        cs_ny1 += tl.sum(ny1)
        cs_y2 += tl.sum(y2)
        cs_ny2 += tl.sum(ny2)

    tl.store(frame_lov_out_ptr + f, loss_acc)


@triton.jit
def _vos_lovasz_sym_packed_kernel(
    err_sorted_ptr,
    perm_ptr,
    idx_yv_ptr,
    frame_lov_out_ptr,
    dz_sorted_out_ptr,
    K,
    BLOCK_K: tl.constexpr,
):
    """Fused symmetric Lovasz-Hinge directly over packed `idx_yv` (bit 30=v, bit 29=y)."""
    f = tl.program_id(0)
    row_base = f * K

    gts1 = 0.0
    gts2 = 0.0
    for start in range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        m = offs < K
        p_idx = tl.load(perm_ptr + row_base + offs, mask=m, other=0)
        pk = tl.load(idx_yv_ptr + row_base + p_idx, mask=m, other=0)
        v_val = tl.where((pk & _VALID_BIT_C) != 0, 1.0, 0.0)
        y_val = tl.where((pk & _Y_BIT_C) != 0, 1.0, 0.0)
        gts1 += tl.sum(tl.where(m, y_val * v_val, 0.0))
        gts2 += tl.sum(tl.where(m, (1.0 - y_val) * v_val, 0.0))

    cs_y1 = 0.0
    cs_ny1 = 0.0
    cs_y2 = 0.0
    cs_ny2 = 0.0
    loss_acc = 0.0

    for start in range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        m = offs < K
        err = tl.load(err_sorted_ptr + row_base + offs, mask=m, other=-1.0e9)
        p_idx = tl.load(perm_ptr + row_base + offs, mask=m, other=0)
        pk = tl.load(idx_yv_ptr + row_base + p_idx, mask=m, other=0)
        is_v = (pk & _VALID_BIT_C) != 0
        v_val = tl.where(is_v, 1.0, 0.0)
        y_val = tl.where((pk & _Y_BIT_C) != 0, 1.0, 0.0)
        y1 = tl.where(m, y_val * v_val, 0.0)
        y2 = tl.where(m, (1.0 - y_val) * v_val, 0.0)
        ny1 = tl.where(m, 1.0 - y1, 0.0)
        ny2 = tl.where(m, 1.0 - y2, 0.0)

        loc_y1 = cs_y1 + tl.cumsum(y1, axis=0)
        loc_ny1 = cs_ny1 + tl.cumsum(ny1, axis=0)
        loc_y2 = cs_y2 + tl.cumsum(y2, axis=0)
        loc_ny2 = cs_ny2 + tl.cumsum(ny2, axis=0)

        j1 = 1.0 - (gts1 - loc_y1) / tl.maximum(gts1 + loc_ny1, 1.0)
        j2 = 1.0 - (gts2 - loc_y2) / tl.maximum(gts2 + loc_ny2, 1.0)

        is_first = offs == 0
        jp1 = tl.where(is_first, 0.0, 1.0 - (gts1 - (loc_y1 - y1)) / tl.maximum(gts1 + (loc_ny1 - ny1), 1.0))
        jp2 = tl.where(is_first, 0.0, 1.0 - (gts2 - (loc_y2 - y2)) / tl.maximum(gts2 + (loc_ny2 - ny2), 1.0))

        g_sum = 0.5 * ((j1 - jp1) + (j2 - jp2))
        loss_acc += tl.sum(tl.where(m, tl.maximum(err, 0.0) * g_sum, 0.0))

        signs = 2.0 * y_val - 1.0
        tl.store(dz_sorted_out_ptr + row_base + offs, tl.where(m & is_v & (err > 0.0), -signs * g_sum, 0.0), mask=m)

        cs_y1 += tl.sum(y1)
        cs_ny1 += tl.sum(ny1)
        cs_y2 += tl.sum(y2)
        cs_ny2 += tl.sum(ny2)

    tl.store(frame_lov_out_ptr + f, loss_acc)


@triton.jit
def _vos_lovasz_prep_err_packed_kernel(
    z_ptr,
    idx_yv_ptr,
    err_out_ptr,
    K,
    BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_f = tl.program_id(1)
    offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m = offs < K
    off = pid_f * K + offs
    z = tl.load(z_ptr + off, mask=m, other=0.0)
    pk = tl.load(idx_yv_ptr + off, mask=m, other=0)
    is_v = (pk & _VALID_BIT_C) != 0
    signs = tl.where((pk & _Y_BIT_C) != 0, 1.0, -1.0)
    err = tl.where(is_v, 1.0 - z * signs, -1.0e9)
    tl.store(err_out_ptr + off, err, mask=m)


# ---------------------------------------------------------------------------
# Single-CTA Backward Scalar Prep + Single-Pass Fused Backward Kernel
# ---------------------------------------------------------------------------
@triton.jit
def _vos_bwd_prep_scalars_kernel(
    meta_ptr,
    grad_losses_ptr,  # [3]: g_ohem, g_tv, g_bdtv
    coeffs_out_ptr,   # [N_frames, 7]: c_ohem, c_tp, c_fp, c_fn, c_tp_b, c_fp_b, c_fn_b
    N_frames,
    tversky_alpha,
    tversky_beta,
    dice_eps,
    DO_OHEM: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_BD_TVERSKY: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_F)
    m = offs < N_frames
    base = meta_ptr + offs * _META_F32_COLS_C

    fw = tl.load(base + 15, mask=m, other=0.0)
    vis_fw = tl.load(base + 16, mask=m, other=0.0)
    fw_sum_raw = tl.sum(fw)
    fw_sum = tl.maximum(fw_sum_raw, 1.0)
    any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)
    vis_sum_raw = tl.sum(vis_fw)
    vis_sum = tl.maximum(vis_sum_raw, 1.0)
    any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)

    c_base = coeffs_out_ptr + offs * 7

    if DO_OHEM:
        g_ohem = tl.load(grad_losses_ptr + 0)
        ohem_den = tl.maximum(tl.load(base + 22, mask=m, other=1.0), 1.0)
        c_ohem = g_ohem * (fw / fw_sum * any_valid) / ohem_den
    else:
        c_ohem = tl.zeros((BLOCK_F,), dtype=tl.float32)
    tl.store(c_base + 0, c_ohem, mask=m)

    if DO_TVERSKY:
        g_tv = tl.load(grad_losses_ptr + 1) * (vis_fw / vis_sum * any_vis)
        tp = tl.load(base + 2, mask=m, other=0.0)
        fp = tl.load(base + 3, mask=m, other=0.0)
        fn = tl.load(base + 4, mask=m, other=0.0)
        num = tp + dice_eps
        den = tp + tversky_alpha * fp + tversky_beta * fn + dice_eps
        inv_d2 = g_tv / (den * den)
        tl.store(c_base + 1, -(den - num) * inv_d2, mask=m)
        tl.store(c_base + 2, tversky_alpha * num * inv_d2, mask=m)
        tl.store(c_base + 3, -tversky_beta * num * inv_d2, mask=m)
    else:
        z0 = tl.zeros((BLOCK_F,), dtype=tl.float32)
        tl.store(c_base + 1, z0, mask=m)
        tl.store(c_base + 2, z0, mask=m)
        tl.store(c_base + 3, z0, mask=m)

    if DO_BD_TVERSKY:
        g_bdtv = tl.load(grad_losses_ptr + 2) * (vis_fw / vis_sum * any_vis)
        tp_b = tl.load(base + 5, mask=m, other=0.0)
        fp_b = tl.load(base + 6, mask=m, other=0.0)
        fn_b = tl.load(base + 7, mask=m, other=0.0)
        num_b = tp_b + dice_eps
        den_b = tp_b + tversky_alpha * fp_b + tversky_beta * fn_b + dice_eps
        inv_db2 = g_bdtv / (den_b * den_b)
        tl.store(c_base + 4, -(den_b - num_b) * inv_db2, mask=m)
        tl.store(c_base + 5, tversky_alpha * num_b * inv_db2, mask=m)
        tl.store(c_base + 6, -tversky_beta * num_b * inv_db2, mask=m)
    else:
        z0 = tl.zeros((BLOCK_F,), dtype=tl.float32)
        tl.store(c_base + 4, z0, mask=m)
        tl.store(c_base + 5, z0, mask=m)
        tl.store(c_base + 6, z0, mask=m)


@triton.jit
def _vos_pixel_bwd_fused_kernel(
    logits_ptr,
    targets_ptr,
    pv_ptr,
    band_u8_ptr,
    meta_ptr,
    imeta_ptr,
    coeffs_ptr,        # [N_frames, 7] fp32
    d_logits_out_ptr,  # [N_frames, H*W] fp32
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_pb,
    stride_pt,
    stride_ph,
    stride_pw,
    pos_w,
    boundary_w,
    label_smooth,
    HAS_PV: tl.constexpr,
    HAS_BAND: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    NEED_BD_TVERSKY: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_f = tl.program_id(2)

    b = pid_f // T_sub
    t = pid_f - b * T_sub
    offs_h = pid_y * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
    in_bounds = (offs_h < H)[:, None] & (offs_w < W)[None, :]
    flat_idx = offs_h[:, None] * W + offs_w[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + offs_h[:, None] * stride_lh + offs_w[None, :] * stride_lw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + offs_h[:, None] * stride_th + offs_w[None, :] * stride_tw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)

    if HAS_PV:
        pv = tl.load(
            pv_ptr + b * stride_pb + t * stride_pt + offs_h[:, None] * stride_ph + offs_w[None, :] * stride_pw,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float32)
        pv_eff = tl.where(in_bounds, pv, 0.0)
        is_valid = in_bounds & (pv > 0.5)
    else:
        pv_eff = tl.where(in_bounds, 1.0, 0.0)
        is_valid = in_bounds

    if HAS_BAND:
        band = tl.load(band_u8_ptr + pid_f * (H * W) + flat_idx, mask=in_bounds, other=0).to(tl.float32) * (1.0 / 255.0)
    else:
        band = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    p = tl.sigmoid(z)
    dz = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    c_base = coeffs_ptr + pid_f * 7
    m_base = meta_ptr + pid_f * _META_F32_COLS_C
    i_base = imeta_ptr + pid_f * _META_I32_COLS_C

    if DO_OHEM:
        c_ohem = tl.load(c_base + 0)
        if c_ohem != 0.0:
            if USE_LABEL_SMOOTH:
                gv = tl.load(m_base + 12)
                t_bce = tl.where(gv > 0.5, y * (1.0 - label_smooth) + 0.5 * label_smooth, y)
            else:
                t_bce = y

            pix_w = ((1.0 + boundary_w * band) * pv_eff) if NEED_OHEM_BAND else pv_eff

            if tl.load(i_base + 2) != 0:
                score = _bce_with_logits_pw(z, t_bce, pos_w) * pix_w
                u22 = (_nonneg_float_to_u32(score) >> 9).to(tl.int32)
                tau22 = tl.load(i_base + 3)
                alpha_tie = tl.load(m_base + 21)
                sel_w = tl.where(
                    is_valid,
                    tl.where(u22 > tau22, 1.0, tl.where(u22 == tau22, alpha_tie, 0.0)),
                    0.0,
                )
            else:
                sel_w = tl.where(in_bounds, 1.0, 0.0)

            dz += (c_ohem * pix_w * sel_w) * _bce_with_logits_pw_grad(p, t_bce, pos_w)

    if DO_TVERSKY | NEED_BD_TVERSKY:
        dp = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        if DO_TVERSKY:
            c_tp = tl.load(c_base + 1)
            c_fp = tl.load(c_base + 2)
            c_fn = tl.load(c_base + 3)
            if HAS_PV:
                dp += c_tp * (y * pv_eff * pv_eff) + c_fp * ((1.0 - y) * pv_eff) + c_fn * (y * pv_eff)
            else:
                dp += (c_tp + c_fn) * y + c_fp * (1.0 - y)
        if NEED_BD_TVERSKY:
            c_tp_b = tl.load(c_base + 4)
            c_fp_b = tl.load(c_base + 5)
            c_fn_b = tl.load(c_base + 6)
            dp += (band * pv_eff) * ((c_tp_b + c_fn_b) * y + c_fp_b * (1.0 - y))
        dz += (p * (1.0 - p)) * dp

    tl.store(d_logits_out_ptr + pid_f * (H * W) + flat_idx, dz, mask=in_bounds)


@triton.jit
def _vos_sparse_scatter_packed_kernel(
    d_logits_fp32_ptr,
    idx_packed_ptr,
    grad_vals_ptr,
    HW,
    K,
    CHECK_VALID_BIT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_f = tl.program_id(1)
    offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m = offs < K
    src = pid_f * K + offs
    g = tl.load(grad_vals_ptr + src, mask=m, other=0.0)
    m = m & (g != 0.0)
    pk = tl.load(idx_packed_ptr + src, mask=m, other=0)
    if CHECK_VALID_BIT:
        m = m & ((pk & _VALID_BIT_C) != 0)
    pix_idx = pk & _IDX_MASK_C
    tl.atomic_add(d_logits_fp32_ptr + pid_f * HW + pix_idx, g, mask=m)


# ---------------------------------------------------------------------------
# Ultra-Fast Dedicated Lightweight V2 Kernels (for `recon` t=0 & `aux_mask_logits`)
# ---------------------------------------------------------------------------
@triton.jit
def _vos_lw_fwd_kernel(
    logits_ptr,
    targets_ptr,
    pv_ptr,
    gt_vis_in_ptr,
    stats_out_ptr,    # [N_frames, 8]: fg_area, valid_cnt, tp, fp, fn, bce_num, bce_den, emp_sp_sum
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_pb,
    stride_pt,
    stride_ph,
    stride_pw,
    pos_w,
    label_smooth,
    emp_margin,
    HAS_PV: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    COMPUTE_FULL_EMP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_f = tl.program_id(2)

    b = pid_f // T_sub
    t = pid_f - b * T_sub
    offs_h = pid_y * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
    in_bounds = (offs_h < H)[:, None] & (offs_w < W)[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + offs_h[:, None] * stride_lh + offs_w[None, :] * stride_lw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + offs_h[:, None] * stride_th + offs_w[None, :] * stride_tw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)

    if HAS_PV:
        pv = tl.load(
            pv_ptr + b * stride_pb + t * stride_pt + offs_h[:, None] * stride_ph + offs_w[None, :] * stride_pw,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float32)
        pv_eff = tl.where(in_bounds, pv, 0.0)
        is_valid = in_bounds & (pv > 0.5)
    else:
        pv_eff = tl.where(in_bounds, 1.0, 0.0)
        is_valid = in_bounds

    p = tl.sigmoid(z)
    sb = stats_out_ptr + pid_f * 8
    if HAS_PV:
        p_m = p * pv_eff
        t_m = y * pv_eff
        tl.atomic_add(sb + 0, tl.sum(t_m))
        tl.atomic_add(sb + 1, tl.sum(pv_eff))
        tl.atomic_add(sb + 2, tl.sum(p_m * t_m))
        tl.atomic_add(sb + 3, tl.sum(p_m * (1.0 - y)))
        tl.atomic_add(sb + 4, tl.sum((1.0 - p) * t_m))
    else:
        tl.atomic_add(sb + 0, tl.sum(tl.where(in_bounds, y, 0.0)))
        tl.atomic_add(sb + 1, tl.sum(pv_eff))
        tl.atomic_add(sb + 2, tl.sum(tl.where(in_bounds, p * y, 0.0)))
        tl.atomic_add(sb + 3, tl.sum(tl.where(in_bounds, p * (1.0 - y), 0.0)))
        tl.atomic_add(sb + 4, tl.sum(tl.where(in_bounds, (1.0 - p) * y, 0.0)))

    if USE_LABEL_SMOOTH:
        gv = tl.load(gt_vis_in_ptr + pid_f)
        t_bce = tl.where(gv > 0.5, y * (1.0 - label_smooth) + 0.5 * label_smooth, y)
    else:
        t_bce = y

    bce = _bce_with_logits_pw(z, t_bce, pos_w) * pv_eff
    tl.atomic_add(sb + 5, tl.sum(tl.where(in_bounds, bce, 0.0)))
    tl.atomic_add(sb + 6, tl.sum(pv_eff))

    if COMPUTE_FULL_EMP:
        z_m = tl.where(is_valid, z, -1.0e4)
        sp = _softplus_stable(z_m + emp_margin)
        tl.atomic_add(sb + 7, tl.sum(tl.where(in_bounds, sp, 0.0)))


@triton.jit
def _vos_lw_reduce_kernel(
    stats_ptr,       # [N_frames, 8]
    vf_ptr,          # [N_frames]
    sw_ptr,          # [B]
    gt_vis_ov_ptr,
    scale_w_ov_ptr,
    emp_w_ptr,       # 0-D fp32 buffer
    frame_emp_ext_ptr, # [N_frames] external topk empty loss when COMPUTE_FULL_EMP=False
    loss_out_ptr,    # 0-D scalar total
    lw_coeffs_ptr,   # [N_frames, 7]: c_bce, c_tp, c_fp, c_fn, c_emp_full, gt_vis, emp_frame_scale
    N_frames,
    HW,
    T_sub,
    ohem_w,
    tversky_w,
    tversky_alpha,
    tversky_beta,
    dice_eps,
    scale_area_beta,
    scale_area_ref,
    scale_area_min,
    scale_area_max,
    HAS_PV: tl.constexpr,
    HAS_GT_VIS_OV: tl.constexpr,
    HAS_SCALE_W_OV: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    COMPUTE_FULL_EMP: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_F)
    m = offs < N_frames
    b_idx = offs // T_sub

    sb = stats_ptr + offs * 8
    fg_area = tl.load(sb + 0, mask=m, other=0.0)
    valid_cnt = tl.load(sb + 1, mask=m, other=0.0)
    vf_f = tl.load(vf_ptr + offs, mask=m, other=0.0)
    sw_b = tl.load(sw_ptr + b_idx, mask=m, other=0.0)

    if HAS_PV:
        has_vp = tl.where(valid_cnt > 0.0, 1.0, 0.0) * vf_f
    else:
        has_vp = vf_f
        valid_cnt = HW.to(tl.float32)

    if HAS_GT_VIS_OV:
        gt_vis = tl.load(gt_vis_ov_ptr + offs, mask=m, other=0.0)
    else:
        gt_vis = tl.where(fg_area > 0.5, 1.0, 0.0)

    if HAS_SCALE_W_OV:
        scale_w = tl.load(scale_w_ov_ptr + offs, mask=m, other=1.0)
    else:
        if scale_area_beta > 0.0:
            area_frac = tl.maximum(fg_area / tl.maximum(valid_cnt, 1.0), scale_area_min)
            sw_raw = tl.exp(scale_area_beta * tl.log(scale_area_ref / area_frac))
            scale_w = tl.minimum(tl.maximum(sw_raw, 1.0), scale_area_max)
        else:
            scale_w = tl.full((BLOCK_F,), 1.0, dtype=tl.float32)

    fw = tl.where(m, has_vp * sw_b, 0.0)
    vis_fw = tl.where(m, fw * gt_vis * scale_w, 0.0)
    emp_fw = tl.where(m, fw * (1.0 - gt_vis), 0.0)

    fw_sum_raw = tl.sum(fw)
    fw_sum = tl.maximum(fw_sum_raw, 1.0)
    any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)
    vis_sum_raw = tl.sum(vis_fw)
    vis_sum = tl.maximum(vis_sum_raw, 1.0)
    any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)
    any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)

    bce_num = tl.load(sb + 5, mask=m, other=0.0)
    bce_den = tl.maximum(tl.load(sb + 6, mask=m, other=1.0), 1.0)
    loss_bce = tl.sum(tl.where(m, (bce_num / bce_den) * fw, 0.0)) / fw_sum * any_valid

    tp = tl.load(sb + 2, mask=m, other=0.0)
    fp = tl.load(sb + 3, mask=m, other=0.0)
    fn = tl.load(sb + 4, mask=m, other=0.0)
    num = tp + dice_eps
    den = tp + tversky_alpha * fp + tversky_beta * fn + dice_eps
    f_tv = 1.0 - num / den
    loss_tv = tl.sum(tl.where(m, f_tv * vis_fw, 0.0)) / vis_sum * any_vis

    emp_w = tl.load(emp_w_ptr) if DO_EMPTY else 0.0
    if DO_EMPTY:
        if COMPUTE_FULL_EMP:
            f_emp = tl.load(sb + 7, mask=m, other=0.0) / HW.to(tl.float32)
        else:
            f_emp = tl.load(frame_emp_ext_ptr + offs, mask=m, other=0.0)
        loss_emp = tl.sum(tl.where(m, f_emp * emp_fw, 0.0)) / fw_sum * any_emp
    else:
        loss_emp = 0.0

    total = ohem_w * loss_bce + tversky_w * loss_tv + emp_w * loss_emp
    tl.store(loss_out_ptr, total)

    # Save exact per-frame backward multipliers (scaled by grad_out in bwd!)
    cb = lw_coeffs_ptr + offs * 7
    c_bce = ohem_w * (fw / fw_sum * any_valid) / bce_den
    g_tv = tversky_w * (vis_fw / vis_sum * any_vis)
    inv_d2 = g_tv / (den * den)
    emp_f_scale = emp_w * (emp_fw / fw_sum * any_emp)
    c_emp_full = (emp_f_scale / HW.to(tl.float32)) if (DO_EMPTY and COMPUTE_FULL_EMP) else tl.zeros((BLOCK_F,), dtype=tl.float32)

    tl.store(cb + 0, c_bce, mask=m)
    tl.store(cb + 1, -(den - num) * inv_d2, mask=m)
    tl.store(cb + 2, tversky_alpha * num * inv_d2, mask=m)
    tl.store(cb + 3, -tversky_beta * num * inv_d2, mask=m)
    tl.store(cb + 4, c_emp_full, mask=m)
    tl.store(cb + 5, gt_vis, mask=m)
    tl.store(cb + 6, emp_f_scale, mask=m)


@triton.jit
def _vos_lw_bwd_kernel(
    logits_ptr,
    targets_ptr,
    pv_ptr,
    lw_coeffs_ptr,    # [N_frames, 7]
    grad_out_ptr,     # 0-D fp32 scalar
    d_logits_out_ptr, # [N_frames, H*W] (logits.dtype or fp32)
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_pb,
    stride_pt,
    stride_ph,
    stride_pw,
    pos_w,
    label_smooth,
    emp_margin,
    HAS_PV: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_FULL_EMP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_f = tl.program_id(2)

    b = pid_f // T_sub
    t = pid_f - b * T_sub
    offs_h = pid_y * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
    in_bounds = (offs_h < H)[:, None] & (offs_w < W)[None, :]
    flat_idx = offs_h[:, None] * W + offs_w[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + offs_h[:, None] * stride_lh + offs_w[None, :] * stride_lw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + offs_h[:, None] * stride_th + offs_w[None, :] * stride_tw,
        mask=in_bounds,
        other=0.0,
    ).to(tl.float32)

    if HAS_PV:
        pv = tl.load(
            pv_ptr + b * stride_pb + t * stride_pt + offs_h[:, None] * stride_ph + offs_w[None, :] * stride_pw,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float32)
        pv_eff = tl.where(in_bounds, pv, 0.0)
        is_valid = in_bounds & (pv > 0.5)
    else:
        pv_eff = tl.where(in_bounds, 1.0, 0.0)
        is_valid = in_bounds

    g_out = tl.load(grad_out_ptr)
    cb = lw_coeffs_ptr + pid_f * 7
    c_bce = tl.load(cb + 0) * g_out
    c_tp = tl.load(cb + 1) * g_out
    c_fp = tl.load(cb + 2) * g_out
    c_fn = tl.load(cb + 3) * g_out

    p = tl.sigmoid(z)
    if USE_LABEL_SMOOTH:
        gv = tl.load(cb + 5)
        t_bce = tl.where(gv > 0.5, y * (1.0 - label_smooth) + 0.5 * label_smooth, y)
    else:
        t_bce = y

    dz = (c_bce * pv_eff) * _bce_with_logits_pw_grad(p, t_bce, pos_w)
    if HAS_PV:
        dp = c_tp * (y * pv_eff * pv_eff) + c_fp * ((1.0 - y) * pv_eff) + c_fn * (y * pv_eff)
    else:
        dp = (c_tp + c_fn) * y + c_fp * (1.0 - y)
    dz += (p * (1.0 - p)) * dp

    if DO_FULL_EMP:
        c_emp = tl.load(cb + 4) * g_out
        if c_emp != 0.0:
            dz += tl.where(is_valid, c_emp * tl.sigmoid(z + emp_margin), 0.0)

    tl.store(d_logits_out_ptr + pid_f * (H * W) + flat_idx, dz, mask=in_bounds)


@triton.jit
def _vos_lw_topk_emp_bwd_scatter_kernel(
    d_logits_fp32_ptr,
    top_z_ptr,
    top_idx_ptr,
    lw_coeffs_ptr,
    grad_out_ptr,
    HW,
    K,
    emp_margin,
    BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_f = tl.program_id(1)
    emp_scale = tl.load(lw_coeffs_ptr + pid_f * 7 + 6) * tl.load(grad_out_ptr)
    if emp_scale == 0.0:
        return
    offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m = offs < K
    src = pid_f * K + offs
    pk = tl.load(top_idx_ptr + src, mask=m, other=0)
    m = m & ((pk & _VALID_BIT_C) != 0)
    tz = tl.load(top_z_ptr + src, mask=m, other=0.0)
    g = (emp_scale / K.to(tl.float32)) * tl.sigmoid(tz + emp_margin)
    tl.atomic_add(d_logits_fp32_ptr + pid_f * HW + (pk & _IDX_MASK_C), g, mask=m)


# ---------------------------------------------------------------------------
# Tile-Stratified Lovasz Helper (Standalone / Optional Mode)
# ---------------------------------------------------------------------------
@triton.jit
def _lovasz_tile_stratified_sample_kernel(
    logits_ptr,
    targets_ptr,
    pv_ptr,
    meta_ptr,
    idx_yv_out_ptr,
    z_out_ptr,
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_pb,
    stride_pt,
    stride_ph,
    stride_pw,
    seed_ptr,
    n_tiles_h,
    n_tiles_w,
    k_per_tile,
    k_total,
    HAS_PV: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    READ_META_VIS: tl.constexpr,
    BLOCK_PTS: tl.constexpr,
):
    pid_tile = tl.program_id(0)
    pid_f = tl.program_id(1)
    vis_val = tl.load(meta_ptr + pid_f * _META_F32_COLS_C + 16) if READ_META_VIS else tl.load(meta_ptr + pid_f)
    if vis_val <= 0.0:
        return

    seed = tl.load(seed_ptr)

    th_idx = pid_tile // n_tiles_w
    tw_idx = pid_tile - th_idx * n_tiles_w
    h0 = (th_idx * H) // n_tiles_h
    h1 = ((th_idx + 1) * H) // n_tiles_h
    w0 = (tw_idx * W) // n_tiles_w
    w1 = ((tw_idx + 1) * W) // n_tiles_w
    th = tl.maximum(h1 - h0, 1)
    tw = tl.maximum(w1 - w0, 1)
    tile_area = th * tw

    b = pid_f // T_sub
    t = pid_f - b * T_sub
    offs = tl.arange(0, BLOCK_PTS)
    m = offs < k_per_tile

    r_u32 = tl.randint(seed + pid_f * 1000003 + pid_tile * 7919, offs).to(tl.uint32)
    loc = (r_u32 % tile_area.to(tl.uint32)).to(tl.int32)
    lh = loc // tw
    lw = loc - lh * tw
    ih = tl.minimum(h0 + lh, H - 1)
    iw = tl.minimum(w0 + lw, W - 1)
    flat_idx = ih * W + iw

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + ih * stride_lh + iw * stride_lw,
        mask=m,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + ih * stride_th + iw * stride_tw,
        mask=m,
        other=0.0,
    ).to(tl.float32)
    is_y1 = (y > 0.0) if IS_SOFT_TARGETS else (y > 0.5)
    if HAS_PV:
        pv = tl.load(
            pv_ptr + b * stride_pb + t * stride_pt + ih * stride_ph + iw * stride_pw,
            mask=m,
            other=0.0,
        ).to(tl.float32)
        is_v = m & (pv > 0.5)
    else:
        is_v = m

    pk = flat_idx | tl.where(is_v, _VALID_BIT_C, 0) | tl.where(is_y1, _Y_BIT_C, 0)
    dst = pid_f * k_total + pid_tile * k_per_tile + offs
    m_dst = m & ((pid_tile * k_per_tile + offs) < k_total)
    tl.store(idx_yv_out_ptr + dst, pk, mask=m_dst)
    tl.store(z_out_ptr + dst, z, mask=m_dst)


def lovasz_tile_stratified_sample(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor | None,
    vis_fw: torch.Tensor,
    *,
    n_pts: int = 16384,
    is_soft_targets: bool = False,
    seed: int = 12345,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tile-stratified Lovasz pixel sampler (`8x8 = 64` tiles, `0` global topk)."""
    bsz, t_sub, _, h, w = logits_sub.shape
    n_frames = bsz * t_sub
    device = logits_sub.device
    n_th, n_tw = 8, 8
    n_tiles = n_th * n_tw
    k_total = min(int(n_pts), h * w)
    k_per_tile = max(1, (k_total + n_tiles - 1) // n_tiles)
    block_pts = triton.next_power_of_2(k_per_tile)

    pk_out = torch.zeros((n_frames, k_total), dtype=torch.int32, device=device)
    z_out = torch.zeros((n_frames, k_total), dtype=torch.float32, device=device)
    has_pv = pv_sub is not None
    pv_ref = pv_sub if has_pv else logits_sub
    seed_t = torch.tensor(int(seed), dtype=torch.int32, device=device)
    _lovasz_tile_stratified_sample_kernel[(n_tiles, n_frames)](
        logits_sub,
        targets_sub,
        pv_ref,
        vis_fw.reshape(n_frames).contiguous(),
        pk_out,
        z_out,
        h,
        w,
        t_sub,
        logits_sub.stride(0),
        logits_sub.stride(1),
        logits_sub.stride(3),
        logits_sub.stride(4),
        targets_sub.stride(0),
        targets_sub.stride(1),
        targets_sub.stride(3),
        targets_sub.stride(4),
        pv_ref.stride(0),
        pv_ref.stride(1),
        pv_ref.stride(3),
        pv_ref.stride(4),
        seed_t,
        n_th,
        n_tw,
        k_per_tile,
        k_total,
        HAS_PV=has_pv,
        IS_SOFT_TARGETS=is_soft_targets,
        READ_META_VIS=False,
        BLOCK_PTS=block_pts,
        num_warps=4,
    )
    idx_out = pk_out & 0x1FFFFFFF
    y_out = ((pk_out & 0x20000000) != 0).float()
    v_out = ((pk_out & 0x40000000) != 0).float()
    return idx_out, z_out, y_out, v_out


# ---------------------------------------------------------------------------
# Bit-Exact `joint_empty` from Reused `top_z` (`P0-K1a`: 256x Faster!)
# ---------------------------------------------------------------------------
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
    """Bit-exact `joint_empty` using monotonicity of `z_joint = logit(p_occ * sigmoid(z))`."""
    bsz, t_sub = occ_sub.shape
    occ_ls = F.logsigmoid(occ_sub.float()).reshape(bsz * t_sub, 1)
    log_p = (occ_ls + F.logsigmoid(top_z)).clamp(max=-1e-6)
    z_joint = log_p - torch.log((-torch.expm1(log_p)).clamp(min=1e-7))
    if top_z_valid is not None:
        z_joint = torch.where(top_z_valid > 0.5, z_joint, torch.full_like(z_joint, -1.0e4))
    frame_jemp = F.softplus(z_joint + float(margin)).mean(dim=-1).reshape(bsz, t_sub)
    return (frame_jemp * emp_fw).sum() / fw_sum * any_emp


# ---------------------------------------------------------------------------
# Custom Op 1: Single-Sort Symmetric Lovasz-Hinge (Separate y/v AND Packed idx_yv)
# ---------------------------------------------------------------------------
@torch.library.custom_op("gb300_loss::vos_sym_lovasz_from_samples_fwd", mutates_args=())
def _vos_sym_lovasz_from_samples_fwd_op(
    z_s: torch.Tensor,
    y_s: torch.Tensor,
    v_s: torch.Tensor,
    has_v: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ac = torch.is_autocast_enabled("cuda") if z_s.is_cuda else False
    del _ac
    with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
        zf = z_s.float().contiguous()
        yf = y_s.float().contiguous()
        vf = v_s.float().contiguous() if has_v else torch.empty(0, dtype=torch.float32, device=zf.device)
        n_frames, k_len = zf.shape
        raw_err = 1.0 - zf * (2.0 * yf - 1.0)
        errors = torch.where(vf > 0.5, raw_err, torch.full_like(raw_err, -1.0e9)) if has_v else raw_err
        err_sorted, perm = torch.sort(errors, dim=-1, descending=True)
        perm_i32 = perm.to(torch.int32).contiguous()
        err_sorted = err_sorted.contiguous()

        frame_lov = torch.empty((n_frames,), dtype=torch.float32, device=zf.device)
        dz_sorted = torch.empty((n_frames, k_len), dtype=torch.float32, device=zf.device)
        block_k = min(1024, triton.next_power_of_2(max(1, k_len)))
        _vos_lovasz_sym_sorted_kernel[(n_frames,)](
            err_sorted,
            perm_i32,
            yf,
            vf if has_v else yf,
            frame_lov,
            dz_sorted,
            k_len,
            HAS_V=has_v,
            BLOCK_K=block_k,
            num_warps=8 if block_k >= 512 else 4,
        )
        return frame_lov, perm_i32, dz_sorted


@_vos_sym_lovasz_from_samples_fwd_op.register_fake
def _vos_sym_lovasz_from_samples_fwd_fake(z_s, y_s, v_s, has_v):
    n_frames, k_len = z_s.shape
    return (
        torch.empty((n_frames,), dtype=torch.float32, device=z_s.device),
        torch.empty((n_frames, k_len), dtype=torch.int32, device=z_s.device),
        torch.empty((n_frames, k_len), dtype=torch.float32, device=z_s.device),
    )


@torch.library.custom_op("gb300_loss::vos_sym_lovasz_from_samples_bwd", mutates_args=())
def _vos_sym_lovasz_from_samples_bwd_op(
    grad_frame_lov: torch.Tensor,
    perm_i32: torch.Tensor,
    dz_sorted: torch.Tensor,
) -> torch.Tensor:
    with torch.amp.autocast(device_type=dz_sorted.device.type, enabled=False):
        dz_s = dz_sorted.float() * grad_frame_lov.float().unsqueeze(1)
        dz = torch.empty_like(dz_s)
        dz.scatter_(1, perm_i32.to(torch.int64), dz_s)
        return dz


@_vos_sym_lovasz_from_samples_bwd_op.register_fake
def _vos_sym_lovasz_from_samples_bwd_fake(grad_frame_lov, perm_i32, dz_sorted):
    return torch.empty_like(dz_sorted, dtype=torch.float32)


def _vos_sym_lovasz_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    _, perm_i32, dz_sorted = output
    ctx.save_for_backward(perm_i32, dz_sorted)


def _vos_sym_lovasz_backward(ctx: Any, grad_frame_lov: torch.Tensor, _gp: Any, _gd: Any):
    perm_i32, dz_sorted = ctx.saved_tensors
    return _vos_sym_lovasz_from_samples_bwd_op(grad_frame_lov, perm_i32, dz_sorted), None, None, None


_vos_sym_lovasz_from_samples_fwd_op.register_autograd(
    _vos_sym_lovasz_backward, setup_context=_vos_sym_lovasz_setup_context
)


def _vos_sym_lovasz_packed_fwd_impl(
    z_s: torch.Tensor,
    idx_yv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ac = torch.is_autocast_enabled("cuda") if z_s.is_cuda else False
    del _ac
    with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
        zf = z_s.float().contiguous()
        pk = idx_yv.contiguous()
        n_frames, k_len = zf.shape
        errors = torch.empty_like(zf)
        _vos_lovasz_prep_err_packed_kernel[(triton.cdiv(k_len, 256), n_frames)](
            zf, pk, errors, k_len, BLOCK_K=256, num_warps=4
        )
        err_sorted, perm = torch.sort(errors, dim=-1, descending=True)
        perm_i32 = perm.to(torch.int32).contiguous()
        frame_lov = torch.empty((n_frames,), dtype=torch.float32, device=zf.device)
        dz_sorted = torch.empty((n_frames, k_len), dtype=torch.float32, device=zf.device)
        block_k = min(1024, triton.next_power_of_2(max(1, k_len)))
        _vos_lovasz_sym_packed_kernel[(n_frames,)](
            err_sorted.contiguous(),
            perm_i32,
            pk,
            frame_lov,
            dz_sorted,
            k_len,
            BLOCK_K=block_k,
            num_warps=8 if block_k >= 512 else 4,
        )
        return frame_lov, perm_i32, dz_sorted


def _vos_sym_lovasz_from_samples_bwd_impl(
    grad_frame_lov: torch.Tensor,
    perm_i32: torch.Tensor,
    dz_sorted: torch.Tensor,
) -> torch.Tensor:
    with torch.amp.autocast(device_type=dz_sorted.device.type, enabled=False):
        dz_s = dz_sorted.float() * grad_frame_lov.float().unsqueeze(1)
        dz = torch.empty_like(dz_s)
        dz.scatter_(1, perm_i32.to(torch.int64), dz_s)
        return dz


class _VOSSymLovaszPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z_s: torch.Tensor, idx_yv: torch.Tensor) -> torch.Tensor:
        frame_lov, perm_i32, dz_sorted = _vos_sym_lovasz_packed_fwd_impl(z_s, idx_yv)
        ctx.save_for_backward(perm_i32, dz_sorted)
        return frame_lov

    @staticmethod
    def backward(ctx: Any, grad_frame_lov: torch.Tensor):
        perm_i32, dz_sorted = ctx.saved_tensors
        return _vos_sym_lovasz_from_samples_bwd_impl(grad_frame_lov, perm_i32, dz_sorted), None


@torch.library.custom_op("gb300_loss::vos_sym_lovasz_packed_fwd", mutates_args=())
def _vos_sym_lovasz_packed_fwd_op(
    z_s: torch.Tensor,
    idx_yv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _vos_sym_lovasz_packed_fwd_impl(z_s, idx_yv)


@_vos_sym_lovasz_packed_fwd_op.register_fake
def _vos_sym_lovasz_packed_fwd_fake(z_s, idx_yv):
    n_frames, k_len = z_s.shape
    return (
        torch.empty((n_frames,), dtype=torch.float32, device=z_s.device),
        torch.empty((n_frames, k_len), dtype=torch.int32, device=z_s.device),
        torch.empty((n_frames, k_len), dtype=torch.float32, device=z_s.device),
    )


def _vos_sym_lovasz_packed_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    _, perm_i32, dz_sorted = output
    ctx.save_for_backward(perm_i32, dz_sorted)


def _vos_sym_lovasz_packed_bwd(ctx: Any, grad_frame_lov: torch.Tensor, _gp: Any, _gd: Any):
    perm_i32, dz_sorted = ctx.saved_tensors
    return _vos_sym_lovasz_from_samples_bwd_op(grad_frame_lov, perm_i32, dz_sorted), None


_vos_sym_lovasz_packed_fwd_op.register_autograd(
    _vos_sym_lovasz_packed_bwd, setup_context=_vos_sym_lovasz_packed_setup_ctx
)


# ---------------------------------------------------------------------------
# Custom Op 2: Lean Packed-Workspace Full VOSLoss v2 Pixel Core (Only 8 outputs!)
# ---------------------------------------------------------------------------
def _vos_pixel_core_v2_fwd_impl(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor,
    has_pv: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gt_vis_ov: bool,
    scale_w_ov: torch.Tensor,
    has_scale_w_ov: bool,
    buf_ohem_top_frac: torch.Tensor,
    ohem_min_pixels: int,
    ohem_pos_weight: float,
    ohem_label_smoothing: float,
    boundary_weight: float,
    boundary_radius: int,
    tversky_alpha: float,
    tversky_beta: float,
    dice_eps: float,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    lovasz_error_ordered: bool,
    scale_area_beta: float,
    scale_area_ref: float,
    scale_area_min: float,
    scale_area_max: float,
    do_ohem: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_topz: bool,
    do_lovasz: bool,
    is_soft_targets: bool,
    lightweight: bool,
    lov_seed_buf: torch.Tensor,
    lov_mode_tile: bool,
) -> tuple[
    torch.Tensor,  # 0: losses [3] fp32 (ohem, tversky, bd_tversky) - differentiable
    torch.Tensor,  # 1: top_z [N_frames, k_emp] fp32 - differentiable
    torch.Tensor,  # 2: lov_z [N_frames, k_lov] fp32 - differentiable
    torch.Tensor,  # 3: top_z_idxv [N_frames, k_emp] int32 (bit 30 = valid)
    torch.Tensor,  # 4: lov_idx_yv [N_frames, k_lov] int32 (bit 30 = valid, bit 29 = y)
    torch.Tensor,  # 5: meta [N_frames, 24] fp32
    torch.Tensor,  # 6: imeta [N_frames, 24] int32
    torch.Tensor,  # 7: band_u8 [N_frames, H, W] uint8 (or [1])
]:
    _ac = torch.is_autocast_enabled("cuda") if logits_sub.is_cuda else False
    del _ac
    with torch.amp.autocast(device_type=logits_sub.device.type, enabled=False):
        bsz, t_sub, _, h, w = logits_sub.shape
        n_frames = bsz * t_sub
        hw = h * w
        device = logits_sub.device

        r = max(1, int(boundary_radius))
        need_ohem_band = (
            (not lightweight)
            and do_ohem
            and (boundary_weight > 0.0)
            and (min(h, w) >= max(32, 2 * r + 1))
        )
        need_bd_tversky = (
            (not lightweight)
            and do_bd_tversky
            and (min(h, w) >= (2 * r + 1))
        )
        compute_band = need_ohem_band or need_bd_tversky
        use_label_smooth = (ohem_label_smoothing > 0.0) and (not is_soft_targets)

        k_emp = min(max(1, int(empty_topk_pixels)), hw) if do_topz else 1
        max_z_cand = max(_MAX_Z_CAND, k_emp)
        k_lov = min(max(1, int(lovasz_num_points)), hw) if (do_lovasz and not lightweight) else 1
        need_z_hist = do_topz and (k_emp < hw)
        need_lov_sample = do_lovasz and (not lightweight) and (k_lov < hw)
        need_lov_hist = need_lov_sample and (not lov_mode_tile)
        need_ohem_hist = do_ohem and (not lightweight)

        if use_label_smooth and not has_gt_vis_ov:
            with torch.no_grad():
                fg_pre = (
                    (targets_sub.float() * pv_sub.float()).sum(dim=(2, 3, 4))
                    if has_pv
                    else targets_sub.float().sum(dim=(2, 3, 4))
                )
                gt_vis_pre = (fg_pre > 0.5).float().reshape(n_frames).contiguous()
        elif has_gt_vis_ov:
            gt_vis_pre = gt_vis_ov.float().reshape(n_frames).contiguous()
        else:
            gt_vis_pre = torch.empty((1,), dtype=torch.float32, device=device)

        # Packed workspace: 1 fp32 zero tensor (meta + ohem2_num + ohem2_den) + 1 int32 zero tensor (imeta + all hists)!
        meta = torch.zeros((n_frames, _META_F32_COLS), dtype=torch.float32, device=device)
        imeta = torch.zeros((n_frames, _META_I32_COLS), dtype=torch.int32, device=device)
        band_u8 = (
            torch.empty((n_frames, h, w), dtype=torch.uint8, device=device)
            if compute_band
            else torch.empty((1,), dtype=torch.uint8, device=device)
        )

        # Single int32 histogram workspace allocation (1 memset instead of 6!)
        sz_h_ohem1 = (n_frames * _HIST_STRIPES * _HIST_BINS) if need_ohem_hist else 0
        sz_h_z1 = (n_frames * _HIST_STRIPES * _HIST_BINS) if need_z_hist else 0
        sz_h_lfg = (n_frames * _HIST_BINS) if need_lov_hist else 0
        sz_h_lbg = (n_frames * _HIST_BINS) if need_lov_hist else 0
        sz_h_ohem2 = (n_frames * _HIST_BINS) if need_ohem_hist else 0
        sz_h_z2 = (n_frames * _HIST_BINS) if need_z_hist else 0
        tot_hi = max(1, sz_h_ohem1 + sz_h_z1 + sz_h_lfg + sz_h_lbg + sz_h_ohem2 + sz_h_z2)
        hist_i32_ws = torch.zeros((tot_hi,), dtype=torch.int32, device=device)

        off = 0
        hist_ohem1 = hist_i32_ws[off : off + sz_h_ohem1] if sz_h_ohem1 else hist_i32_ws[:1]; off += sz_h_ohem1
        hist_z1 = hist_i32_ws[off : off + sz_h_z1] if sz_h_z1 else hist_i32_ws[:1]; off += sz_h_z1
        hist_lov_fg = hist_i32_ws[off : off + sz_h_lfg] if sz_h_lfg else hist_i32_ws[:1]; off += sz_h_lfg
        hist_lov_bg = hist_i32_ws[off : off + sz_h_lbg] if sz_h_lbg else hist_i32_ws[:1]; off += sz_h_lbg
        hist_ohem2_cnt = hist_i32_ws[off : off + sz_h_ohem2] if sz_h_ohem2 else hist_i32_ws[:1]; off += sz_h_ohem2
        hist_z2 = hist_i32_ws[off : off + sz_h_z2] if sz_h_z2 else hist_i32_ws[:1]

        # Single fp32 histogram workspace for OHEM L2 num/den
        if need_ohem_hist:
            hist_f32_ws = torch.zeros((2, n_frames * _HIST_BINS), dtype=torch.float32, device=device)
            hist_ohem2_num = hist_f32_ws[0]
            hist_ohem2_den = hist_f32_ws[1]
        else:
            hist_ohem2_num = meta[:1, 0]
            hist_ohem2_den = meta[:1, 0]

        block_h, block_w = 16, 32
        grid_2d = (triton.cdiv(w, block_w), triton.cdiv(h, block_h), n_frames)
        pv_ref = pv_sub if has_pv else logits_sub

        # Pass 1
        _vos_pass1_stats_band_hist_kernel[grid_2d](
            logits_sub,
            targets_sub,
            pv_ref,
            gt_vis_pre,
            band_u8,
            meta,
            hist_ohem1,
            hist_z1,
            hist_lov_fg,
            hist_lov_bg,
            h,
            w,
            t_sub,
            logits_sub.stride(0),
            logits_sub.stride(1),
            logits_sub.stride(3),
            logits_sub.stride(4),
            targets_sub.stride(0),
            targets_sub.stride(1),
            targets_sub.stride(3),
            targets_sub.stride(4),
            pv_ref.stride(0),
            pv_ref.stride(1),
            pv_ref.stride(3),
            pv_ref.stride(4),
            float(ohem_pos_weight),
            float(boundary_weight),
            float(ohem_label_smoothing),
            lov_seed_buf,
            HAS_PV=has_pv,
            COMPUTE_BAND=compute_band,
            NEED_OHEM_BAND=need_ohem_band,
            NEED_BD_TVERSKY=need_bd_tversky,
            IS_SOFT_TARGETS=is_soft_targets,
            USE_LABEL_SMOOTH=use_label_smooth,
            NEED_OHEM_HIST=need_ohem_hist,
            NEED_Z_HIST=need_z_hist,
            NEED_LOV_HIST=need_lov_hist,
            LOV_ERROR_ORDERED=lovasz_error_ordered,
            RADIUS=r,
            BLOCK_H=block_h,
            BLOCK_W=block_w,
            num_warps=4,
        )

        k_lov_fg = max(1, k_lov // 4) if need_lov_sample else 1
        k_lov_bg = max(1, k_lov // 2) if need_lov_sample else 1
        k_lov_pair = k_lov_fg + k_lov_bg
        k_lov_uni = max(0, k_lov - k_lov_pair) if need_lov_sample else 0

        vf_flat = vf_sub.float().reshape(n_frames).contiguous()
        sw_flat = sw.float().reshape(bsz).contiguous()
        gv_ov_flat = gt_vis_ov.float().reshape(n_frames).contiguous() if has_gt_vis_ov else meta[:, 0]
        sw_ov_flat = scale_w_ov.float().reshape(n_frames).contiguous() if has_scale_w_ov else meta[:, 0]

        _vos_resolve_l1_kernel[(n_frames,)](
            meta,
            imeta,
            hist_ohem1,
            hist_z1,
            hist_lov_fg,
            hist_lov_bg,
            buf_ohem_top_frac,
            gv_ov_flat,
            sw_ov_flat,
            vf_flat,
            sw_flat,
            hw,
            t_sub,
            int(ohem_min_pixels),
            int(k_emp),
            int(k_lov_fg),
            int(k_lov_bg),
            float(scale_area_beta),
            float(scale_area_ref),
            float(scale_area_min),
            float(scale_area_max),
            HAS_PV=has_pv,
            HAS_GT_VIS_OV=has_gt_vis_ov,
            HAS_SCALE_W_OV=has_scale_w_ov,
            LIGHTWEIGHT=lightweight,
            NEED_OHEM_HIST=need_ohem_hist,
            NEED_Z_HIST=need_z_hist,
            NEED_LOV_HIST=need_lov_hist,
            HIST_BINS=_HIST_BINS,
            HIST_STRIPES=_HIST_STRIPES,
            MAX_Z_CAND=max_z_cand,
            num_warps=4,
        )

        # Rare narrow-range guard for top_z (instant 2 us early exit on normal frames)
        if need_z_hist:
            _vos_z_refine_l2_hist_kernel[grid_2d](
                logits_sub,
                pv_ref,
                imeta,
                hist_z2,
                h,
                w,
                t_sub,
                logits_sub.stride(0),
                logits_sub.stride(1),
                logits_sub.stride(3),
                logits_sub.stride(4),
                pv_ref.stride(0),
                pv_ref.stride(1),
                pv_ref.stride(3),
                pv_ref.stride(4),
                HAS_PV=has_pv,
                BLOCK_H=block_h,
                BLOCK_W=block_w,
                num_warps=4,
            )
            _vos_z_refine_l2_resolve_kernel[(n_frames,)](
                hist_z2, imeta, int(k_emp), HIST_BINS=_HIST_BINS, num_warps=4
            )

        if need_z_hist:
            topz_strict_val = torch.zeros((n_frames, k_emp), dtype=torch.float32, device=device)
            topz_strict_idxv = torch.zeros((n_frames, k_emp), dtype=torch.int32, device=device)
            zcand_val = torch.full((n_frames, max_z_cand), -1.0e30, dtype=torch.float32, device=device)
            zcand_idxv = torch.zeros((n_frames, max_z_cand), dtype=torch.int32, device=device)
        else:
            topz_strict_val = meta[:1, 0]
            topz_strict_idxv = imeta[:1, 0]
            zcand_val = meta[:1, 0]
            zcand_idxv = imeta[:1, 0]

        if need_lov_hist:
            lov_z = torch.zeros((n_frames, k_lov), dtype=torch.float32, device=device)
            lov_idx_yv = torch.zeros((n_frames, k_lov), dtype=torch.int32, device=device)
        else:
            lov_z = meta[:1, 0]
            lov_idx_yv = imeta[:1, 0]

        # Pass 2
        if need_ohem_hist or need_z_hist or need_lov_hist:
            _vos_pass2_ohem_topz_lov_kernel[grid_2d](
                logits_sub,
                targets_sub,
                pv_ref,
                band_u8,
                meta,
                imeta,
                hist_ohem2_cnt,
                hist_ohem2_num,
                hist_ohem2_den,
                topz_strict_val,
                topz_strict_idxv,
                zcand_val,
                zcand_idxv,
                lov_z,
                lov_idx_yv,
                h,
                w,
                t_sub,
                logits_sub.stride(0),
                logits_sub.stride(1),
                logits_sub.stride(3),
                logits_sub.stride(4),
                targets_sub.stride(0),
                targets_sub.stride(1),
                targets_sub.stride(3),
                targets_sub.stride(4),
                pv_ref.stride(0),
                pv_ref.stride(1),
                pv_ref.stride(3),
                pv_ref.stride(4),
                float(ohem_pos_weight),
                float(boundary_weight),
                float(ohem_label_smoothing),
                lov_seed_buf,
                int(k_emp),
                int(k_lov),
                HAS_PV=has_pv,
                NEED_OHEM_BAND=need_ohem_band,
                IS_SOFT_TARGETS=is_soft_targets,
                USE_LABEL_SMOOTH=use_label_smooth,
                DO_OHEM=need_ohem_hist,
                DO_TOPZ=need_z_hist,
                DO_LOV=need_lov_hist,
                LOV_ERROR_ORDERED=lovasz_error_ordered,
                MAX_Z_CAND=max_z_cand,
                BLOCK_H=block_h,
                BLOCK_W=block_w,
                num_warps=4,
            )

        # Resolve OHEM L2 + compute 3 core scalar losses in 2 tiny launches
        if do_ohem:
            if need_ohem_hist:
                _vos_resolve_ohem_l2_kernel[(n_frames,)](
                    meta, imeta, hist_ohem2_cnt, hist_ohem2_num, hist_ohem2_den, HIST_BINS=_HIST_BINS, num_warps=4
                )
            else:
                den = meta[:, 9].clamp(min=1.0)
                meta[:, 20] = meta[:, 8] / den
                meta[:, 21] = 1.0
                meta[:, 22] = den

        losses = torch.empty((3,), dtype=torch.float32, device=device)
        block_f = triton.next_power_of_2(max(1, n_frames))
        _vos_reduce_losses_kernel[(1,)](
            meta,
            losses,
            n_frames,
            float(tversky_alpha),
            float(tversky_beta),
            float(dice_eps),
            DO_OHEM=do_ohem,
            DO_TVERSKY=do_tversky,
            DO_BD_TVERSKY=need_bd_tversky,
            BLOCK_F=block_f,
            num_warps=4,
        )

        # Assemble exact top_z [N_frames, k_emp] + packed top_z_idxv
        if do_topz:
            if need_z_hist:
                cand_vals, cand_pos = torch.topk(zcand_val, k=k_emp, dim=-1, largest=True, sorted=True)
                cand_iv = zcand_idxv.gather(1, cand_pos)
                j_pos = torch.arange(k_emp, dtype=torch.int32, device=device).unsqueeze(0)
                ab = imeta[:, 10].unsqueeze(1)
                use_strict = j_pos < ab
                cand_slot = (j_pos - ab).clamp(min=0, max=k_emp - 1).to(torch.int64)
                top_z = torch.where(use_strict, topz_strict_val, cand_vals.gather(1, cand_slot))
                top_z_idxv = torch.where(use_strict, topz_strict_idxv, cand_iv.gather(1, cand_slot))
                is_emp_frame = (meta[:, 17] > 0.0).unsqueeze(1)
                top_z = torch.where(is_emp_frame, top_z, torch.zeros_like(top_z))
                top_z_idxv = torch.where(is_emp_frame, top_z_idxv, torch.zeros_like(top_z_idxv))
            else:
                z_all = logits_sub.float().reshape(n_frames, hw)
                idx_base = torch.arange(hw, dtype=torch.int32, device=device).unsqueeze(0).expand(n_frames, hw)
                if has_pv:
                    v_bool = pv_sub.float().reshape(n_frames, hw) > 0.5
                    top_z = torch.where(v_bool, z_all, torch.full_like(z_all, -1.0e4))
                    top_z_idxv = idx_base | torch.where(v_bool, 0x40000000, 0).to(torch.int32)
                else:
                    top_z = z_all.clone()
                    top_z_idxv = (idx_base | 0x40000000).to(torch.int32).clone()
        else:
            top_z = torch.zeros((n_frames, 1), dtype=torch.float32, device=device)
            top_z_idxv = torch.zeros((n_frames, 1), dtype=torch.int32, device=device)

        # Assemble Lovasz samples [N_frames, k_lov]
        if do_lovasz and not lightweight:
            if need_lov_hist:
                if k_lov_uni > 0:
                    _vos_lovasz_uni_fill_kernel[(triton.cdiv(k_lov_uni, 256), n_frames)](
                        logits_sub,
                        targets_sub,
                        pv_ref,
                        meta,
                        imeta,
                        lov_z,
                        lov_idx_yv,
                        h,
                        w,
                        t_sub,
                        logits_sub.stride(0),
                        logits_sub.stride(1),
                        logits_sub.stride(3),
                        logits_sub.stride(4),
                        targets_sub.stride(0),
                        targets_sub.stride(1),
                        targets_sub.stride(3),
                        targets_sub.stride(4),
                        pv_ref.stride(0),
                        pv_ref.stride(1),
                        pv_ref.stride(3),
                        pv_ref.stride(4),
                        lov_seed_buf,
                        int(k_lov_pair),
                        int(k_lov_uni),
                        int(k_lov),
                        HAS_PV=has_pv,
                        IS_SOFT_TARGETS=is_soft_targets,
                        LOV_ERROR_ORDERED=lovasz_error_ordered,
                        BLOCK_U=256,
                        num_warps=4,
                    )
            elif need_lov_sample and lov_mode_tile:
                n_th, n_tw = 8, 8
                n_tiles = n_th * n_tw
                k_per_tile = max(1, (k_lov + n_tiles - 1) // n_tiles)
                lov_idx_yv = torch.zeros((n_frames, k_lov), dtype=torch.int32, device=device)
                lov_z = torch.zeros((n_frames, k_lov), dtype=torch.float32, device=device)
                _lovasz_tile_stratified_sample_kernel[(n_tiles, n_frames)](
                    logits_sub,
                    targets_sub,
                    pv_ref,
                    meta,
                    lov_idx_yv,
                    lov_z,
                    h,
                    w,
                    t_sub,
                    logits_sub.stride(0),
                    logits_sub.stride(1),
                    logits_sub.stride(3),
                    logits_sub.stride(4),
                    targets_sub.stride(0),
                    targets_sub.stride(1),
                    targets_sub.stride(3),
                    targets_sub.stride(4),
                    pv_ref.stride(0),
                    pv_ref.stride(1),
                    pv_ref.stride(3),
                    pv_ref.stride(4),
                    lov_seed_buf,
                    n_th,
                    n_tw,
                    k_per_tile,
                    k_lov,
                    HAS_PV=has_pv,
                    IS_SOFT_TARGETS=is_soft_targets,
                    READ_META_VIS=True,
                    BLOCK_PTS=triton.next_power_of_2(k_per_tile),
                    num_warps=4,
                )
            else:
                lov_z = logits_sub.float().reshape(n_frames, hw).clone()
                t_raw = targets_sub.float().reshape(n_frames, hw)
                y_b = (t_raw > 0.0) if is_soft_targets else (t_raw > 0.5)
                v_b = (pv_sub.float().reshape(n_frames, hw) > 0.5) if has_pv else torch.ones((n_frames, hw), dtype=torch.bool, device=device)
                idx_b = torch.arange(hw, dtype=torch.int32, device=device).unsqueeze(0).expand(n_frames, hw)
                lov_idx_yv = (idx_b | torch.where(v_b, 0x40000000, 0).to(torch.int32) | torch.where(y_b, 0x20000000, 0).to(torch.int32)).clone()
        else:
            lov_z = torch.zeros((n_frames, 1), dtype=torch.float32, device=device)
            lov_idx_yv = torch.zeros((n_frames, 1), dtype=torch.int32, device=device)

        return losses, top_z, lov_z, top_z_idxv, lov_idx_yv, meta, imeta, band_u8


@torch.library.custom_op("gb300_loss::vos_pixel_core_v2_fwd", mutates_args=())
def _vos_pixel_core_v2_fwd_op(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor,
    has_pv: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gt_vis_ov: bool,
    scale_w_ov: torch.Tensor,
    has_scale_w_ov: bool,
    buf_ohem_top_frac: torch.Tensor,
    ohem_min_pixels: int,
    ohem_pos_weight: float,
    ohem_label_smoothing: float,
    boundary_weight: float,
    boundary_radius: int,
    tversky_alpha: float,
    tversky_beta: float,
    dice_eps: float,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    lovasz_error_ordered: bool,
    scale_area_beta: float,
    scale_area_ref: float,
    scale_area_min: float,
    scale_area_max: float,
    do_ohem: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_topz: bool,
    do_lovasz: bool,
    is_soft_targets: bool,
    lightweight: bool,
    lov_seed_buf: torch.Tensor,
    lov_mode_tile: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _vos_pixel_core_v2_fwd_impl(
        logits_sub, targets_sub, pv_sub, has_pv, vf_sub, sw, gt_vis_ov, has_gt_vis_ov,
        scale_w_ov, has_scale_w_ov, buf_ohem_top_frac, ohem_min_pixels, ohem_pos_weight,
        ohem_label_smoothing, boundary_weight, boundary_radius, tversky_alpha, tversky_beta,
        dice_eps, empty_topk_pixels, lovasz_num_points, lovasz_error_ordered, scale_area_beta,
        scale_area_ref, scale_area_min, scale_area_max, do_ohem, do_tversky, do_bd_tversky,
        do_topz, do_lovasz, is_soft_targets, lightweight, lov_seed_buf, lov_mode_tile,
    )


@_vos_pixel_core_v2_fwd_op.register_fake
def _vos_pixel_core_v2_fwd_fake(
    logits_sub, targets_sub, pv_sub, has_pv, vf_sub, sw, gt_vis_ov, has_gt_vis_ov,
    scale_w_ov, has_scale_w_ov, buf_ohem_top_frac, ohem_min_pixels, ohem_pos_weight,
    ohem_label_smoothing, boundary_weight, boundary_radius, tversky_alpha, tversky_beta,
    dice_eps, empty_topk_pixels, lovasz_num_points, lovasz_error_ordered, scale_area_beta,
    scale_area_ref, scale_area_min, scale_area_max, do_ohem, do_tversky, do_bd_tversky,
    do_topz, do_lovasz, is_soft_targets, lightweight, lov_seed_buf, lov_mode_tile,
):
    bsz, t_sub, _, h, w = logits_sub.shape
    n_frames = bsz * t_sub
    hw = h * w
    dev = logits_sub.device
    r = max(1, int(boundary_radius))
    need_ohem_band = (not lightweight) and do_ohem and (boundary_weight > 0.0) and (min(h, w) >= max(32, 2 * r + 1))
    need_bd = (not lightweight) and do_bd_tversky and (min(h, w) >= (2 * r + 1))
    k_emp = min(max(1, int(empty_topk_pixels)), hw) if do_topz else 1
    k_lov = min(max(1, int(lovasz_num_points)), hw) if (do_lovasz and not lightweight) else 1
    band_shape = (n_frames, h, w) if (need_ohem_band or need_bd) else (1,)
    return (
        torch.empty((3,), dtype=torch.float32, device=dev),
        torch.empty((n_frames, k_emp), dtype=torch.float32, device=dev),
        torch.empty((n_frames, k_lov), dtype=torch.float32, device=dev),
        torch.empty((n_frames, k_emp), dtype=torch.int32, device=dev),
        torch.empty((n_frames, k_lov), dtype=torch.int32, device=dev),
        torch.empty((n_frames, _META_F32_COLS), dtype=torch.float32, device=dev),
        torch.empty((n_frames, _META_I32_COLS), dtype=torch.int32, device=dev),
        torch.empty(band_shape, dtype=torch.uint8, device=dev),
    )


def _vos_pixel_core_v2_bwd_impl(
    grad_losses: torch.Tensor,
    grad_top_z: torch.Tensor,
    has_grad_top_z: bool,
    grad_lov_z: torch.Tensor,
    has_grad_lov_z: bool,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor,
    has_pv: bool,
    meta: torch.Tensor,
    imeta: torch.Tensor,
    band_u8: torch.Tensor,
    top_z_idxv: torch.Tensor,
    lov_idx_yv: torch.Tensor,
    ohem_pos_weight: float,
    ohem_label_smoothing: float,
    boundary_weight: float,
    boundary_radius: int,
    tversky_alpha: float,
    tversky_beta: float,
    dice_eps: float,
    do_ohem: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    is_soft_targets: bool,
    lightweight: bool,
) -> torch.Tensor:
    with torch.amp.autocast(device_type=logits_sub.device.type, enabled=False):
        bsz, t_sub, _, h, w = logits_sub.shape
        n_frames = bsz * t_sub
        hw = h * w
        device = logits_sub.device

        r = max(1, int(boundary_radius))
        need_ohem_band = (
            (not lightweight)
            and do_ohem
            and (boundary_weight > 0.0)
            and (min(h, w) >= max(32, 2 * r + 1))
        )
        need_bd_tversky = (
            (not lightweight)
            and do_bd_tversky
            and (min(h, w) >= (2 * r + 1))
        )
        has_band = need_ohem_band or need_bd_tversky
        use_label_smooth = (ohem_label_smoothing > 0.0) and (not is_soft_targets)

        # 1 tiny launch prepares all 7 per-frame backward coefficients!
        coeffs = torch.empty((n_frames, 7), dtype=torch.float32, device=device)
        block_f = triton.next_power_of_2(max(1, n_frames))
        _vos_bwd_prep_scalars_kernel[(1,)](
            meta,
            grad_losses.float().contiguous(),
            coeffs,
            n_frames,
            float(tversky_alpha),
            float(tversky_beta),
            float(dice_eps),
            DO_OHEM=do_ohem,
            DO_TVERSKY=do_tversky,
            DO_BD_TVERSKY=need_bd_tversky,
            BLOCK_F=block_f,
            num_warps=4,
        )

        # Single-pass dense backward (directly in logits.dtype if no sparse scatter needed!)
        need_fp32_buf = has_grad_top_z or has_grad_lov_z or (logits_sub.dtype == torch.float32)
        d_logits = torch.empty(
            (n_frames, hw),
            dtype=torch.float32 if need_fp32_buf else logits_sub.dtype,
            device=device,
        )
        block_h, block_w = 16, 32
        grid_2d = (triton.cdiv(w, block_w), triton.cdiv(h, block_h), n_frames)
        pv_ref = pv_sub if has_pv else logits_sub

        _vos_pixel_bwd_fused_kernel[grid_2d](
            logits_sub,
            targets_sub,
            pv_ref,
            band_u8,
            meta,
            imeta,
            coeffs,
            d_logits,
            h,
            w,
            t_sub,
            logits_sub.stride(0),
            logits_sub.stride(1),
            logits_sub.stride(3),
            logits_sub.stride(4),
            targets_sub.stride(0),
            targets_sub.stride(1),
            targets_sub.stride(3),
            targets_sub.stride(4),
            pv_ref.stride(0),
            pv_ref.stride(1),
            pv_ref.stride(3),
            pv_ref.stride(4),
            float(ohem_pos_weight),
            float(boundary_weight),
            float(ohem_label_smoothing),
            HAS_PV=has_pv,
            HAS_BAND=has_band,
            NEED_OHEM_BAND=need_ohem_band,
            NEED_BD_TVERSKY=need_bd_tversky,
            USE_LABEL_SMOOTH=use_label_smooth,
            DO_OHEM=do_ohem,
            DO_TVERSKY=do_tversky,
            BLOCK_H=block_h,
            BLOCK_W=block_w,
            num_warps=4,
        )

        if has_grad_top_z:
            gtz = grad_top_z.float().contiguous()
            k_emp = gtz.shape[1]
            _vos_sparse_scatter_packed_kernel[(triton.cdiv(k_emp, 256), n_frames)](
                d_logits,
                top_z_idxv.contiguous(),
                gtz,
                hw,
                k_emp,
                CHECK_VALID_BIT=True,
                BLOCK_K=256,
                num_warps=4,
            )

        if has_grad_lov_z:
            glz = grad_lov_z.float().contiguous()
            k_lov = glz.shape[1]
            _vos_sparse_scatter_packed_kernel[(triton.cdiv(k_lov, 256), n_frames)](
                d_logits,
                lov_idx_yv.contiguous(),
                glz,
                hw,
                k_lov,
                CHECK_VALID_BIT=True,
                BLOCK_K=256,
                num_warps=4,
            )

        d_out = d_logits.reshape(bsz, t_sub, 1, h, w)
        if d_out.dtype != logits_sub.dtype:
            d_out = d_out.to(dtype=logits_sub.dtype)
        return d_out


@torch.library.custom_op("gb300_loss::vos_pixel_core_v2_bwd", mutates_args=())
def _vos_pixel_core_v2_bwd_op(
    grad_losses: torch.Tensor,
    grad_top_z: torch.Tensor,
    has_grad_top_z: bool,
    grad_lov_z: torch.Tensor,
    has_grad_lov_z: bool,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor,
    has_pv: bool,
    meta: torch.Tensor,
    imeta: torch.Tensor,
    band_u8: torch.Tensor,
    top_z_idxv: torch.Tensor,
    lov_idx_yv: torch.Tensor,
    ohem_pos_weight: float,
    ohem_label_smoothing: float,
    boundary_weight: float,
    boundary_radius: int,
    tversky_alpha: float,
    tversky_beta: float,
    dice_eps: float,
    do_ohem: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    is_soft_targets: bool,
    lightweight: bool,
) -> torch.Tensor:
    return _vos_pixel_core_v2_bwd_impl(
        grad_losses, grad_top_z, has_grad_top_z, grad_lov_z, has_grad_lov_z,
        logits_sub, targets_sub, pv_sub, has_pv, meta, imeta, band_u8,
        top_z_idxv, lov_idx_yv, ohem_pos_weight, ohem_label_smoothing, boundary_weight,
        boundary_radius, tversky_alpha, tversky_beta, dice_eps, do_ohem, do_tversky,
        do_bd_tversky, is_soft_targets, lightweight,
    )


class _VOSPixelCoreV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *inputs: Any):
        out = _vos_pixel_core_v2_fwd_impl(*inputs)
        _vos_pixel_core_v2_setup_context(ctx, inputs, out)
        for t in out[3:]:
            ctx.mark_non_differentiable(t)
        return out

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor | None):
        logits_sub, targets_sub, pv_sub, meta, imeta, band_u8, top_z_idxv, lov_idx_yv = ctx.saved_tensors
        dev = logits_sub.device
        g_losses = grads[0] if grads[0] is not None else torch.zeros((3,), dtype=torch.float32, device=dev)
        has_gtz = grads[1] is not None
        g_tz = grads[1] if has_gtz else torch.empty((1, 1), dtype=torch.float32, device=dev)
        has_glz = grads[2] is not None
        g_lz = grads[2] if has_glz else torch.empty((1, 1), dtype=torch.float32, device=dev)
        d_logits = _vos_pixel_core_v2_bwd_impl(
            g_losses, g_tz, has_gtz, g_lz, has_glz,
            logits_sub, targets_sub, pv_sub,
            ctx.meta_args[0],
            meta, imeta, band_u8, top_z_idxv, lov_idx_yv,
            *ctx.meta_args[1:],
        )
        return (d_logits,) + (None,) * 34


@_vos_pixel_core_v2_bwd_op.register_fake
def _vos_pixel_core_v2_bwd_fake(
    grad_losses, grad_top_z, has_grad_top_z, grad_lov_z, has_grad_lov_z,
    logits_sub, targets_sub, pv_sub, has_pv, meta, imeta, band_u8,
    top_z_idxv, lov_idx_yv, ohem_pos_weight, ohem_label_smoothing, boundary_weight,
    boundary_radius, tversky_alpha, tversky_beta, dice_eps, do_ohem, do_tversky,
    do_bd_tversky, is_soft_targets, lightweight,
):
    return torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=logits_sub.device)


def _vos_pixel_core_v2_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    (
        logits_sub, targets_sub, pv_sub, has_pv,
        _vf, _sw, _gv, _hgv, _scw, _hscw, _frac, _minp,
        ohem_pos_weight, ohem_label_smoothing, boundary_weight, boundary_radius,
        tversky_alpha, tversky_beta, dice_eps, _kemp, _klov, _leo,
        _sab, _sar, _samin, _samax,
        do_ohem, do_tversky, do_bd_tversky, _dtz, _dlov, is_soft_targets, lightweight, _lseed, _lmt,
    ) = inputs
    _losses, _top_z, _lov_z, top_z_idxv, lov_idx_yv, meta, imeta, band_u8 = output
    ctx.save_for_backward(logits_sub, targets_sub, pv_sub, meta, imeta, band_u8, top_z_idxv, lov_idx_yv)
    ctx.meta_args = (
        has_pv, ohem_pos_weight, ohem_label_smoothing, boundary_weight, boundary_radius,
        tversky_alpha, tversky_beta, dice_eps, do_ohem, do_tversky, do_bd_tversky,
        is_soft_targets, lightweight,
    )


def _vos_pixel_core_v2_backward(ctx: Any, *grads: torch.Tensor | None):
    logits_sub, targets_sub, pv_sub, meta, imeta, band_u8, top_z_idxv, lov_idx_yv = ctx.saved_tensors
    dev = logits_sub.device
    g_losses = grads[0] if grads[0] is not None else torch.zeros((3,), dtype=torch.float32, device=dev)
    has_gtz = grads[1] is not None
    g_tz = grads[1] if has_gtz else torch.empty((1, 1), dtype=torch.float32, device=dev)
    has_glz = grads[2] is not None
    g_lz = grads[2] if has_glz else torch.empty((1, 1), dtype=torch.float32, device=dev)
    d_logits = _vos_pixel_core_v2_bwd_op(
        g_losses, g_tz, has_gtz, g_lz, has_glz,
        logits_sub, targets_sub, pv_sub,
        ctx.meta_args[0],
        meta, imeta, band_u8, top_z_idxv, lov_idx_yv,
        *ctx.meta_args[1:],
    )
    return (d_logits,) + (None,) * 34


_vos_pixel_core_v2_fwd_op.register_autograd(
    _vos_pixel_core_v2_backward, setup_context=_vos_pixel_core_v2_setup_context
)


# ---------------------------------------------------------------------------
# Custom Op 3: Ultra-Lean Lightweight V2 Op (for `recon` t=0 & `aux_mask_logits`)
# ---------------------------------------------------------------------------
def _vos_lw_v2_fwd_impl(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor,
    has_pv: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gt_vis_ov: bool,
    scale_w_ov: torch.Tensor,
    has_scale_w_ov: bool,
    buf_emp_w: torch.Tensor,
    ohem_w: float,
    ohem_pos_weight: float,
    ohem_label_smoothing: float,
    tversky_w: float,
    tversky_alpha: float,
    tversky_beta: float,
    dice_eps: float,
    do_empty: bool,
    empty_topk_pixels: int,
    empty_margin: float,
    scale_area_beta: float,
    scale_area_ref: float,
    scale_area_min: float,
    scale_area_max: float,
    is_soft_targets: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(loss_scalar, lw_coeffs [N_frames, 7], top_z_or_empty, top_idx_or_empty)`."""
    _ac = torch.is_autocast_enabled("cuda") if logits_sub.is_cuda else False
    del _ac
    with torch.amp.autocast(device_type=logits_sub.device.type, enabled=False):
        bsz, t_sub, _, h, w = logits_sub.shape
        n_frames = bsz * t_sub
        hw = h * w
        device = logits_sub.device

        use_label_smooth = (ohem_label_smoothing > 0.0) and (not is_soft_targets)
        k_emp = min(max(1, int(empty_topk_pixels)), hw)
        compute_full_emp = do_empty and (k_emp >= hw)
        need_topk_emp = do_empty and (k_emp < hw)

        if use_label_smooth and not has_gt_vis_ov:
            with torch.no_grad():
                fg_pre = (
                    (targets_sub.float() * pv_sub.float()).sum(dim=(2, 3, 4))
                    if has_pv
                    else targets_sub.float().sum(dim=(2, 3, 4))
                )
                gt_vis_pre = (fg_pre > 0.5).float().reshape(n_frames).contiguous()
        elif has_gt_vis_ov:
            gt_vis_pre = gt_vis_ov.float().reshape(n_frames).contiguous()
        else:
            gt_vis_pre = torch.empty((1,), dtype=torch.float32, device=device)

        stats = torch.zeros((n_frames, 8), dtype=torch.float32, device=device)
        block_h, block_w = 16, 32
        grid_2d = (triton.cdiv(w, block_w), triton.cdiv(h, block_h), n_frames)
        pv_ref = pv_sub if has_pv else logits_sub

        _vos_lw_fwd_kernel[grid_2d](
            logits_sub,
            targets_sub,
            pv_ref,
            gt_vis_pre,
            stats,
            h,
            w,
            t_sub,
            logits_sub.stride(0),
            logits_sub.stride(1),
            logits_sub.stride(3),
            logits_sub.stride(4),
            targets_sub.stride(0),
            targets_sub.stride(1),
            targets_sub.stride(3),
            targets_sub.stride(4),
            pv_ref.stride(0),
            pv_ref.stride(1),
            pv_ref.stride(3),
            pv_ref.stride(4),
            float(ohem_pos_weight),
            float(ohem_label_smoothing),
            float(empty_margin),
            HAS_PV=has_pv,
            USE_LABEL_SMOOTH=use_label_smooth,
            COMPUTE_FULL_EMP=compute_full_emp,
            BLOCK_H=block_h,
            BLOCK_W=block_w,
            num_warps=4,
        )

        if need_topk_emp:
            z_flat = logits_sub.float().reshape(n_frames, hw)
            if has_pv:
                v_flat = pv_sub.float().reshape(n_frames, hw) > 0.5
                z_m = torch.where(v_flat, z_flat, torch.full_like(z_flat, -1.0e4))
                tk = torch.topk(z_m, k=k_emp, dim=-1, largest=True, sorted=False)
                top_z = tk.values.contiguous()
                top_v = v_flat.gather(1, tk.indices)
                top_idx = (tk.indices.to(torch.int32) | torch.where(top_v, 0x40000000, 0).to(torch.int32)).contiguous()
            else:
                tk = torch.topk(z_flat, k=k_emp, dim=-1, largest=True, sorted=False)
                top_z = tk.values.contiguous()
                top_idx = (tk.indices.to(torch.int32) | 0x40000000).contiguous()
            frame_emp_ext = F.softplus(top_z + float(empty_margin)).mean(dim=-1).contiguous()
        else:
            top_z = torch.empty((1,), dtype=torch.float32, device=device)
            top_idx = torch.empty((1,), dtype=torch.int32, device=device)
            frame_emp_ext = stats[:, 0]

        loss_out = torch.empty((), dtype=torch.float32, device=device)
        lw_coeffs = torch.empty((n_frames, 7), dtype=torch.float32, device=device)
        gv_ov_flat = gt_vis_ov.float().reshape(n_frames).contiguous() if has_gt_vis_ov else stats[:, 0]
        sw_ov_flat = scale_w_ov.float().reshape(n_frames).contiguous() if has_scale_w_ov else stats[:, 0]
        block_f = triton.next_power_of_2(max(1, n_frames))

        _vos_lw_reduce_kernel[(1,)](
            stats,
            vf_sub.float().reshape(n_frames).contiguous(),
            sw.float().reshape(bsz).contiguous(),
            gv_ov_flat,
            sw_ov_flat,
            buf_emp_w,
            frame_emp_ext,
            loss_out,
            lw_coeffs,
            n_frames,
            hw,
            t_sub,
            float(ohem_w),
            float(tversky_w),
            float(tversky_alpha),
            float(tversky_beta),
            float(dice_eps),
            float(scale_area_beta),
            float(scale_area_ref),
            float(scale_area_min),
            float(scale_area_max),
            HAS_PV=has_pv,
            HAS_GT_VIS_OV=has_gt_vis_ov,
            HAS_SCALE_W_OV=has_scale_w_ov,
            DO_EMPTY=do_empty,
            COMPUTE_FULL_EMP=compute_full_emp,
            BLOCK_F=block_f,
            num_warps=4,
        )
        return loss_out, lw_coeffs, top_z, top_idx


@torch.library.custom_op("gb300_loss::vos_lw_v2_fwd", mutates_args=())
def _vos_lw_v2_fwd_op(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor,
    has_pv: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gt_vis_ov: bool,
    scale_w_ov: torch.Tensor,
    has_scale_w_ov: bool,
    buf_emp_w: torch.Tensor,
    ohem_w: float,
    ohem_pos_weight: float,
    ohem_label_smoothing: float,
    tversky_w: float,
    tversky_alpha: float,
    tversky_beta: float,
    dice_eps: float,
    do_empty: bool,
    empty_topk_pixels: int,
    empty_margin: float,
    scale_area_beta: float,
    scale_area_ref: float,
    scale_area_min: float,
    scale_area_max: float,
    is_soft_targets: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _vos_lw_v2_fwd_impl(
        logits_sub, targets_sub, pv_sub, has_pv, vf_sub, sw, gt_vis_ov, has_gt_vis_ov,
        scale_w_ov, has_scale_w_ov, buf_emp_w, ohem_w, ohem_pos_weight, ohem_label_smoothing,
        tversky_w, tversky_alpha, tversky_beta, dice_eps, do_empty, empty_topk_pixels,
        empty_margin, scale_area_beta, scale_area_ref, scale_area_min, scale_area_max,
        is_soft_targets,
    )


@_vos_lw_v2_fwd_op.register_fake
def _vos_lw_v2_fwd_fake(
    logits_sub, targets_sub, pv_sub, has_pv, vf_sub, sw, gt_vis_ov, has_gt_vis_ov,
    scale_w_ov, has_scale_w_ov, buf_emp_w, ohem_w, ohem_pos_weight, ohem_label_smoothing,
    tversky_w, tversky_alpha, tversky_beta, dice_eps, do_empty, empty_topk_pixels,
    empty_margin, scale_area_beta, scale_area_ref, scale_area_min, scale_area_max,
    is_soft_targets,
):
    bsz, t_sub, _, h, w = logits_sub.shape
    n_frames = bsz * t_sub
    hw = h * w
    dev = logits_sub.device
    k_emp = min(max(1, int(empty_topk_pixels)), hw)
    need_topk_emp = do_empty and (k_emp < hw)
    t_shape = (n_frames, k_emp) if need_topk_emp else (1,)
    return (
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((n_frames, 7), dtype=torch.float32, device=dev),
        torch.empty(t_shape, dtype=torch.float32, device=dev),
        torch.empty(t_shape, dtype=torch.int32, device=dev),
    )


def _vos_lw_v2_bwd_impl(
    grad_out: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor,
    has_pv: bool,
    lw_coeffs: torch.Tensor,
    top_z: torch.Tensor,
    top_idx: torch.Tensor,
    ohem_pos_weight: float,
    ohem_label_smoothing: float,
    do_empty: bool,
    empty_topk_pixels: int,
    empty_margin: float,
    is_soft_targets: bool,
) -> torch.Tensor:
    with torch.amp.autocast(device_type=logits_sub.device.type, enabled=False):
        bsz, t_sub, _, h, w = logits_sub.shape
        n_frames = bsz * t_sub
        hw = h * w
        device = logits_sub.device
        use_label_smooth = (ohem_label_smoothing > 0.0) and (not is_soft_targets)
        k_emp = min(max(1, int(empty_topk_pixels)), hw)
        do_full_emp = do_empty and (k_emp >= hw)
        need_topk_emp = do_empty and (k_emp < hw)

        need_fp32 = need_topk_emp or (logits_sub.dtype == torch.float32)
        d_logits = torch.empty(
            (n_frames, hw),
            dtype=torch.float32 if need_fp32 else logits_sub.dtype,
            device=device,
        )
        block_h, block_w = 16, 32
        grid_2d = (triton.cdiv(w, block_w), triton.cdiv(h, block_h), n_frames)
        pv_ref = pv_sub if has_pv else logits_sub
        go = grad_out.float().contiguous()

        _vos_lw_bwd_kernel[grid_2d](
            logits_sub,
            targets_sub,
            pv_ref,
            lw_coeffs,
            go,
            d_logits,
            h,
            w,
            t_sub,
            logits_sub.stride(0),
            logits_sub.stride(1),
            logits_sub.stride(3),
            logits_sub.stride(4),
            targets_sub.stride(0),
            targets_sub.stride(1),
            targets_sub.stride(3),
            targets_sub.stride(4),
            pv_ref.stride(0),
            pv_ref.stride(1),
            pv_ref.stride(3),
            pv_ref.stride(4),
            float(ohem_pos_weight),
            float(ohem_label_smoothing),
            float(empty_margin),
            HAS_PV=has_pv,
            USE_LABEL_SMOOTH=use_label_smooth,
            DO_FULL_EMP=do_full_emp,
            BLOCK_H=block_h,
            BLOCK_W=block_w,
            num_warps=4,
        )

        if need_topk_emp:
            _vos_lw_topk_emp_bwd_scatter_kernel[(triton.cdiv(k_emp, 256), n_frames)](
                d_logits,
                top_z,
                top_idx,
                lw_coeffs,
                go,
                hw,
                k_emp,
                float(empty_margin),
                BLOCK_K=256,
                num_warps=4,
            )

        d_out = d_logits.reshape(bsz, t_sub, 1, h, w)
        if d_out.dtype != logits_sub.dtype:
            d_out = d_out.to(dtype=logits_sub.dtype)
        return d_out


@torch.library.custom_op("gb300_loss::vos_lw_v2_bwd", mutates_args=())
def _vos_lw_v2_bwd_op(
    grad_out: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    pv_sub: torch.Tensor,
    has_pv: bool,
    lw_coeffs: torch.Tensor,
    top_z: torch.Tensor,
    top_idx: torch.Tensor,
    ohem_pos_weight: float,
    ohem_label_smoothing: float,
    do_empty: bool,
    empty_topk_pixels: int,
    empty_margin: float,
    is_soft_targets: bool,
) -> torch.Tensor:
    return _vos_lw_v2_bwd_impl(
        grad_out, logits_sub, targets_sub, pv_sub, has_pv, lw_coeffs, top_z, top_idx,
        ohem_pos_weight, ohem_label_smoothing, do_empty, empty_topk_pixels, empty_margin,
        is_soft_targets,
    )


class _VOSLwV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *inputs: Any) -> torch.Tensor:
        loss_out, lw_coeffs, top_z, top_idx = _vos_lw_v2_fwd_impl(*inputs)
        _vos_lw_v2_setup_ctx(ctx, inputs, (loss_out, lw_coeffs, top_z, top_idx))
        return loss_out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        logits_sub, targets_sub, pv_sub, lw_coeffs, top_z, top_idx = ctx.saved_tensors
        d_logits = _vos_lw_v2_bwd_impl(
            grad_out, logits_sub, targets_sub, pv_sub,
            ctx.lw_args[0], lw_coeffs, top_z, top_idx, *ctx.lw_args[1:],
        )
        return (d_logits,) + (None,) * 25


@_vos_lw_v2_bwd_op.register_fake
def _vos_lw_v2_bwd_fake(
    grad_out, logits_sub, targets_sub, pv_sub, has_pv, lw_coeffs, top_z, top_idx,
    ohem_pos_weight, ohem_label_smoothing, do_empty, empty_topk_pixels, empty_margin,
    is_soft_targets,
):
    return torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=logits_sub.device)


def _vos_lw_v2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    (
        logits_sub, targets_sub, pv_sub, has_pv,
        _vf, _sw, _gv, _hgv, _scw, _hscw, _empw,
        _ow, ohem_pos_weight, ohem_label_smoothing,
        _tw, _ta, _tb, _deps, do_empty, empty_topk_pixels, empty_margin,
        _sab, _sar, _samin, _samax, is_soft_targets,
    ) = inputs
    _, lw_coeffs, top_z, top_idx = output
    ctx.save_for_backward(logits_sub, targets_sub, pv_sub, lw_coeffs, top_z, top_idx)
    ctx.lw_args = (has_pv, ohem_pos_weight, ohem_label_smoothing, do_empty, empty_topk_pixels, empty_margin, is_soft_targets)


def _vos_lw_v2_backward(ctx: Any, grad_out: torch.Tensor, _g1: Any, _g2: Any, _g3: Any):
    logits_sub, targets_sub, pv_sub, lw_coeffs, top_z, top_idx = ctx.saved_tensors
    d_logits = _vos_lw_v2_bwd_op(
        grad_out, logits_sub, targets_sub, pv_sub,
        ctx.lw_args[0], lw_coeffs, top_z, top_idx, *ctx.lw_args[1:],
    )
    return (d_logits,) + (None,) * 25


_vos_lw_v2_fwd_op.register_autograd(_vos_lw_v2_backward, setup_context=_vos_lw_v2_setup_ctx)


# ---------------------------------------------------------------------------
# Drop-in `FusedVOSLossV2` + `patch_vos_loss_v2(criterion)`
# ---------------------------------------------------------------------------
_ANNEALED_WEIGHT_FIELDS = (
    "ohem_top_frac",
    "empty_max_logit_weight",
    "occ_pos_weight",
    "occ_focal_gamma",
    "joint_empty_weight",
    "pointrend_weight",
    "lovasz_weight",
    "aux_weight",
    "boundary_tversky_weight",
    "corr_aux_weight",
)


_ANNEALED_WEIGHT_FIELDS_SET = frozenset(_ANNEALED_WEIGHT_FIELDS)


class FusedVOSLossV2(VOSLoss):
    """Drop-in Triton-fused `VOSLoss v2` with 0-D GPU annealed weight buffers,
    dedicated lightweight aux/recon kernels, and bit-exact `top_z` reuse into `joint_empty`.
    """

    def __init__(
        self,
        *args: Any,
        lovasz_mode: str = "hist_exact",
        device: torch.device | str | None = None,
        **kwargs: Any,
    ) -> None:
        self._bufs_ready: bool = False
        super().__init__(*args, **kwargs)
        for _name in _FV2_UNSUPPORTED_TERMS:
            _fv2_reject_term(_name, getattr(self, _name, 0.0))
        if lovasz_mode not in ("hist_exact", "tile_stratified", "ref"):
            raise ValueError(f"Unsupported lovasz_mode={lovasz_mode!r}")
        self.lovasz_mode = str(lovasz_mode)
        self._init_gpu_weight_buffers(device=device)
        self._bufs_ready = True

    def _init_gpu_weight_buffers(self, device: torch.device | str | None = None) -> None:
        dev = torch.device(device) if device is not None else torch.device("cpu")
        with torch.inference_mode(False):
            for name in _ANNEALED_WEIGHT_FIELDS:
                val = float(getattr(self, name))
                self.register_buffer(
                    f"_buf_{name}",
                    torch.tensor(val, dtype=torch.float32, device=dev),
                    persistent=False,
                )
                setattr(self, f"_en_{name}", val > 0.0)
            self.register_buffer(
                "_buf_lov_seed",
                torch.tensor(1337, dtype=torch.int32, device=dev),
                persistent=False,
            )
        self._en_occ_pos_weight_ne1 = abs(float(self.occ_pos_weight) - 1.0) > 1e-9
        for _sname in (
            "ohem_weight",
            "tversky_weight",
            "prompt_recon_weight",
            "occ_weight",
            "focal_weight",
            "boundary_weight",
            "ohem_label_smoothing",
            "scale_area_beta",
        ):
            setattr(self, f"_en_{_sname}", float(getattr(self, _sname, 0.0)) > 0.0)
        self._en_ohem_pos_weight_ne1 = abs(float(self.ohem_pos_weight) - 1.0) > 1e-9
        self._sticky_ohem_max_frac = float(min(1.0, max(0.35, float(self.ohem_top_frac))))
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _ensure_lov_seed_slot

        _ensure_lov_seed_slot(self)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_compiled_call_impl", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        st = dict(state)
        st.pop("_compiled_call_impl", None)
        self.__dict__.update(st)
        object.__setattr__(self, "_gb300_dp_replica", False)
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _register_lov_seed_slot

        _register_lov_seed_slot(self)

    def __copy__(self) -> Any:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _private_ro_ctx,
            _register_lov_seed_slot,
        )

        cp = self.__class__.__new__(self.__class__)
        cp.__dict__.update(self.__dict__)
        cp.__dict__.pop("_compiled_call_impl", None)
        object.__setattr__(cp, "_gb300_dp_replica", False)
        object.__setattr__(cp, "_buffers", dict(self._buffers))
        with _private_ro_ctx():
            for bk in list(cp._buffers.keys()):
                cur_b = cp._buffers.get(bk)
                if isinstance(cur_b, torch.Tensor) and not cur_b.is_meta:
                    cp._buffers[bk] = cur_b.detach().clone()
        _register_lov_seed_slot(cp)
        return cp

    def _replicate_for_data_parallel(self) -> Any:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _private_ro_ctx,
            _register_lov_seed_slot,
        )

        replica = super()._replicate_for_data_parallel()
        replica.__dict__.pop("_compiled_call_impl", None)
        object.__setattr__(replica, "_gb300_dp_replica", True)
        with _private_ro_ctx():
            for bk in list(replica._buffers.keys()):
                cur_b = replica._buffers.get(bk)
                if isinstance(cur_b, torch.Tensor) and not cur_b.is_meta:
                    replica._buffers[bk] = cur_b.detach().clone()
        _register_lov_seed_slot(replica)
        return replica

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # Keep FP32 scalar buffers in exact `torch.float32` (and `_buf_lov_seed` in `int32`) across `.bfloat16()` / `.half()` /
        # `.double()`, moving device only (`#1674-1`), handling full/partial `meta -> to_empty` (`#1845-4b` / `#1853-2a`),
        # preserving direct edits across `real -> meta -> to_empty` (`#1872-3c`), and rolling back on exception (`#1872-4c`).
        orig_buffers = dict(self._buffers)
        meta_snap: dict[str, torch.Tensor] = self.__dict__.get("_meta_pre_snapshot", {})
        if not isinstance(meta_snap, dict):
            meta_snap = {}
        with torch.inference_mode(False):
            pre_f32 = {
                f"_buf_{name}": (self._buffers[f"_buf_{name}"], self._buffers[f"_buf_{name}"].detach().clone(), name)
                for name in _ANNEALED_WEIGHT_FIELDS
                if f"_buf_{name}" in self._buffers and isinstance(self._buffers[f"_buf_{name}"], torch.Tensor)
            }
            seed_ref = self._buffers.get("_buf_lov_seed")
            pre_seed = (seed_ref, seed_ref.detach().clone()) if isinstance(seed_ref, torch.Tensor) else None
        try:
            ret = super()._apply(fn, recurse=recurse)
            with torch.inference_mode(False):
                new_meta_snap = dict(meta_snap)
                for k, (old_ref, old_t, name) in pre_f32.items():
                    cur_t = self._buffers.get(k)
                    if not isinstance(cur_t, torch.Tensor):
                        continue
                    if old_t.is_meta:
                        if cur_t.is_meta:
                            if cur_t.dtype != torch.float32:
                                self._buffers[k] = torch.empty(old_t.shape, dtype=torch.float32, device="meta")
                        elif k in new_meta_snap:
                            self._buffers[k] = new_meta_snap.pop(k).to(device=cur_t.device, dtype=torch.float32)
                        else:
                            self._buffers[k] = torch.tensor(
                                float(getattr(self, name, 0.0)), dtype=torch.float32, device=cur_t.device
                            )
                    elif cur_t.is_meta:
                        new_meta_snap[k] = old_t.detach().to(device="cpu", dtype=torch.float32).clone()
                        if cur_t.dtype != torch.float32:
                            self._buffers[k] = torch.empty(old_t.shape, dtype=torch.float32, device="meta")
                    elif (cur_t is not old_ref) or cur_t.dtype != torch.float32 or cur_t.device != old_t.device:
                        self._buffers[k] = old_t.to(device=cur_t.device, dtype=torch.float32)
                        new_meta_snap.pop(k, None)
                cur_seed = self._buffers.get("_buf_lov_seed")
                if pre_seed is not None and isinstance(cur_seed, torch.Tensor):
                    seed_old_ref, seed_old_t = pre_seed
                    if seed_old_t.is_meta:
                        if cur_seed.is_meta:
                            if cur_seed.dtype != torch.int32:
                                self._buffers["_buf_lov_seed"] = torch.empty(seed_old_t.shape, dtype=torch.int32, device="meta")
                        elif "_buf_lov_seed" in new_meta_snap:
                            self._buffers["_buf_lov_seed"] = new_meta_snap.pop("_buf_lov_seed").to(
                                device=cur_seed.device, dtype=torch.int32
                            )
                        else:
                            self._buffers["_buf_lov_seed"] = torch.tensor(
                                int(self.__dict__.get("_py_lov_seed", 1337)), dtype=torch.int32, device=cur_seed.device
                            )
                    elif cur_seed.is_meta:
                        new_meta_snap["_buf_lov_seed"] = seed_old_t.detach().to(device="cpu", dtype=torch.int32).clone()
                        if cur_seed.dtype != torch.int32:
                            self._buffers["_buf_lov_seed"] = torch.empty(seed_old_t.shape, dtype=torch.int32, device="meta")
                    elif (cur_seed is not seed_old_ref) or cur_seed.dtype != torch.int32 or cur_seed.device != seed_old_t.device:
                        self._buffers["_buf_lov_seed"] = seed_old_t.to(device=cur_seed.device, dtype=torch.int32)
                        new_meta_snap.pop("_buf_lov_seed", None)
                object.__setattr__(self, "_meta_pre_snapshot", new_meta_snap)
        except BaseException:
            self._buffers.clear()
            self._buffers.update(orig_buffers)
            raise
        return ret

    def _sync_weight_buf(self, name: str, val: float) -> None:
        buf = getattr(self, f"_buf_{name}", None)
        if buf is not None:
            if buf.is_meta:
                msnap = self.__dict__.get("_meta_pre_snapshot")
                if isinstance(msnap, dict) and isinstance(msnap.get(f"_buf_{name}"), torch.Tensor):
                    new_msnap = dict(msnap)
                    with torch.inference_mode(False), torch.no_grad():
                        b_copy = msnap[f"_buf_{name}"].detach().clone()
                        b_copy.fill_(float(val))
                    new_msnap[f"_buf_{name}"] = b_copy
                    object.__setattr__(self, "_meta_pre_snapshot", new_msnap)
            else:
                from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _private_ro_ctx

                with _private_ro_ctx(buf), torch.no_grad():
                    if buf.is_inference() and not isinstance(buf, torch._subclasses.FakeTensor):
                        buf = buf.detach().clone()
                        self._buffers[f"_buf_{name}"] = buf
                    buf.fill_(float(val))
        sticky = bool(self.__dict__.get("_sticky_enable_gates", False))
        if float(val) > 0.0:
            object.__setattr__(self, f"_en_{name}", True)
        elif not sticky:
            object.__setattr__(self, f"_en_{name}", False)
        if name == "occ_pos_weight":
            if abs(float(val) - 1.0) > 1e-9:
                object.__setattr__(self, "_en_occ_pos_weight_ne1", True)
            elif not sticky:
                object.__setattr__(self, "_en_occ_pos_weight_ne1", False)
        elif name == "ohem_top_frac":
            prev_hw = float(self.__dict__.get("_sticky_ohem_max_frac", 0.35))
            if float(val) > prev_hw:
                object.__setattr__(self, "_sticky_ohem_max_frac", float(min(1.0, float(val))))

    def __setattr__(self, name: str, value: Any) -> None:
        # Direct assignment (e.g. annealing `crit.distractor_loss_weight = w`) must fail closed exactly like `set_*`.
        if name in _FV2_UNSUPPORTED_TERMS or name in _FV2_GEN9_TERMS:
            _fv2_reject_term(name, value)
        if name in ("distractor_topk_pixels", "distractor_min_pixels", "distractor_topk_blend"):
            from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _coerce_scalar_float, _to_f32_scalar

            fv_d = _coerce_scalar_float(name, value)
            if name == "distractor_topk_pixels":
                if int(fv_d) > 0:
                    raise NotImplementedError(
                        f"FusedVOSLossV2 does not implement `{name}` (got {value!r})"
                    )
                return
            if name == "distractor_min_pixels":
                if _to_f32_scalar(fv_d) != 4.0:
                    raise NotImplementedError(
                        f"FusedVOSLossV2 does not implement `{name} != 4.0` (got {value!r})"
                    )
                return
            raise NotImplementedError(
                f"FusedVOSLossV2 does not implement `{name}` (got {value!r})"
            )
        if (
            self.__dict__.get("_gb300_dp_replica", False)
            and name.startswith("_buf_")
            and name in self._buffers
            and isinstance(value, torch.Tensor)
            and not torch.compiler.is_compiling()
            and not value.is_meta
            and not isinstance(value, torch._subclasses.FakeTensor)
        ):
            from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _private_ro_ctx

            with _private_ro_ctx(value):
                value = value.detach().clone()
        super().__setattr__(name, value)
        if self.__dict__.get("_bufs_ready", False):
            sticky = bool(self.__dict__.get("_sticky_enable_gates", False))
            if name in _ANNEALED_WEIGHT_FIELDS_SET:
                self._sync_weight_buf(name, float(value))
            elif name in (
                "ohem_weight",
                "tversky_weight",
                "prompt_recon_weight",
                "occ_weight",
                "focal_weight",
                "boundary_weight",
                "ohem_label_smoothing",
                "scale_area_beta",
            ):
                if float(value) > 0.0:
                    object.__setattr__(self, f"_en_{name}", True)
                elif not sticky and f"_en_{name}" in self.__dict__:
                    object.__setattr__(self, f"_en_{name}", False)
            elif name == "ohem_pos_weight":
                if abs(float(value) - 1.0) > 1e-9:
                    object.__setattr__(self, "_en_ohem_pos_weight_ne1", True)
                elif not sticky and "_en_ohem_pos_weight_ne1" in self.__dict__:
                    object.__setattr__(self, "_en_ohem_pos_weight_ne1", False)

    def _ensure_buffers_device(self, device: torch.device) -> None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _ensure_lov_seed_slot

        if not torch.compiler.is_compiling():
            _ensure_lov_seed_slot(self)
            buf0 = self._buf_aux_weight
            need_move = buf0.device != device or buf0.is_inference() or self._buf_lov_seed.is_inference()
            if need_move:
                with torch.inference_mode(False):
                    for name in _ANNEALED_WEIGHT_FIELDS:
                        bname = f"_buf_{name}"
                        b = getattr(self, bname)
                        self._buffers[bname] = b.detach().to(device=device, dtype=torch.float32).clone()
                    self._buffers["_buf_lov_seed"] = (
                        self._buf_lov_seed.detach().to(device=device, dtype=torch.int32).clone()
                    )

    def _get_buf(self, name: str, device: torch.device) -> torch.Tensor:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _ensure_lov_seed_slot,
            _private_ro_ctx,
            _snap_ro_buf,
            _vos_q4_snap_mod_buf_op,
        )

        if torch.compiler.is_compiling():
            ref_t = torch.empty((), device=device, dtype=torch.float32)
            return _vos_q4_snap_mod_buf_op(ref_t, _ensure_lov_seed_slot(self), f"_buf_{name}", [])
        buf = getattr(self, f"_buf_{name}")
        if buf.device == device and not buf.is_inference():
            out = buf
        else:
            with _private_ro_ctx(buf):
                out = buf.detach().to(device=device).clone()
        return _snap_ro_buf(out)

    def set_ohem_top_frac(self, frac: float) -> None:
        super().set_ohem_top_frac(frac)

    def set_empty_max_logit_weight(self, weight: float) -> None:
        super().set_empty_max_logit_weight(weight)

    def set_occ_pos_weight(self, weight: float) -> None:
        super().set_occ_pos_weight(weight)

    def set_occ_focal_gamma(self, gamma: float) -> None:
        super().set_occ_focal_gamma(gamma)

    def set_joint_empty_weight(self, weight: float) -> None:
        super().set_joint_empty_weight(weight)

    def set_pointrend_weight(self, weight: float) -> None:
        super().set_pointrend_weight(weight)

    def set_lovasz_weight(self, weight: float) -> None:
        super().set_lovasz_weight(weight)

    def set_aux_weight(self, weight: float) -> None:
        super().set_aux_weight(weight)

    def set_boundary_tversky_weight(self, weight: float) -> None:
        super().set_boundary_tversky_weight(weight)

    def set_corr_aux_weight(self, weight: float) -> None:
        super().set_corr_aux_weight(weight)

    # ---- Fail-closed guards for upstream `VOSLoss` terms this fused path does NOT implement (6c29c46+) -----------
    # `train_vos` only forwards `unc_logits` / `pass1_mask_logits_s4` / `distractor_mask` when the criterion's forward
    # signature accepts them, so a non-zero weight here would otherwise be SILENTLY dropped.
    def set_unc_weight(self, weight: float) -> None:
        _fv2_reject_term("unc_weight", weight)
        self.unc_weight = 0.0

    def set_pass1_aux_weight(self, weight: float) -> None:
        _fv2_reject_term("pass1_aux_weight", weight)
        self.pass1_aux_weight = 0.0

    def set_distractor_loss_weight(self, weight: float) -> None:
        _fv2_reject_term("distractor_loss_weight", weight)
        self.distractor_loss_weight = 0.0

    def set_distractor_topk_pixels(self, k: int) -> None:
        setattr(self, "distractor_topk_pixels", k)

    def set_distractor_min_pixels(self, min_pixels: float) -> None:
        setattr(self, "distractor_min_pixels", min_pixels)

    def set_distractor_topk_blend(self, blend: float) -> None:
        setattr(self, "distractor_topk_blend", blend)

    def set_proto_loss_weight(self, weight: float) -> None:
        _fv2_reject_term("proto_loss_weight", weight)

    def set_flicker_loss_weight(self, weight: float) -> None:
        _fv2_reject_term("flicker_loss_weight", weight)

    def set_flicker_occ_weight(self, weight: float) -> None:
        _fv2_reject_term("flicker_occ_weight", weight)

    def set_occ_brier_weight(self, weight: float) -> None:
        _fv2_reject_term("occ_brier_weight", weight)

    def _advance_lov_seed(self, device: torch.device, x_ref: torch.Tensor | None = None) -> torch.Tensor:
        # 0-D GPU int32 buffer increment: fresh Lovasz PRNG every step even under torch.compile (`_EffectType.ORDERED`
        # `MUST_SAVE`, 0 recompiles, 0 HOP mutations, `#1700-4c`) and exact Pass-1 replay across nested `checkpoint` (`#1669-7`).
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _ensure_lov_seed_slot,
            _loss_ckpt_record_or_replay,
            _private_ro_ctx,
            _vos_q4_advance_lov_seed_op,
        )

        if torch.compiler.is_compiling():
            ref_t = x_ref.detach() if x_ref is not None else torch.empty((), device=device, dtype=torch.float32)
            return _vos_q4_advance_lov_seed_op(ref_t, _ensure_lov_seed_slot(self), 1000003, True)

        def _adv() -> torch.Tensor:
            with _private_ro_ctx(self._buf_lov_seed):
                b = self._buf_lov_seed
                if b.is_inference():
                    b = b.detach().clone()
                    self._buffers["_buf_lov_seed"] = b
                b.detach().add_(1000003)
                return b.detach().to(device=device, dtype=torch.int32).clone()

        out = _loss_ckpt_record_or_replay(_adv, sac_op_tag="fv2_adv_lov_seed")
        if out.device == device:
            return out
        with _private_ro_ctx(out):
            return out.to(device=device)

    def _lightweight_mask_loss_v2(
        self,
        logits_sub: torch.Tensor,
        targets_sub: torch.Tensor,
        pv_sub: torch.Tensor | None,
        vf_sub: torch.Tensor,
        sw: torch.Tensor,
        *,
        gt_vis_override: torch.Tensor | None = None,
        scale_w_override: torch.Tensor | None = None,
        is_soft_targets: bool = False,
    ) -> torch.Tensor:
        if logits_sub.shape[1] == 0:
            return logits_sub.sum(dtype=torch.float32) * 0.0
        dev = logits_sub.device
        empty_t = torch.empty((1,), dtype=torch.float32, device=dev)
        eff_ow = self.ohem_weight if bool(self.__dict__.get("_en_ohem_weight", self.ohem_weight > 0.0)) else 0.0
        eff_tw = self.tversky_weight if bool(self.__dict__.get("_en_tversky_weight", self.tversky_weight > 0.0)) else 0.0
        lw_args = (
            logits_sub,
            targets_sub,
            pv_sub if pv_sub is not None else empty_t,
            pv_sub is not None,
            vf_sub,
            sw,
            gt_vis_override if gt_vis_override is not None else empty_t,
            gt_vis_override is not None,
            scale_w_override if scale_w_override is not None else empty_t,
            scale_w_override is not None,
            self._get_buf("empty_max_logit_weight", dev),
            eff_ow,
            self.ohem_pos_weight if bool(self.__dict__.get("_en_ohem_pos_weight_ne1", True)) else 1.0,
            self.ohem_label_smoothing if bool(self.__dict__.get("_en_ohem_label_smoothing", True)) else 0.0,
            eff_tw,
            self.tversky_alpha,
            self.tversky_beta,
            self.dice_eps,
            self._en_empty_max_logit_weight,
            self.empty_topk_pixels,
            self.empty_max_logit_margin,
            self.scale_area_beta if bool(self.__dict__.get("_en_scale_area_beta", True)) else 0.0,
            self.scale_area_ref,
            self.scale_area_min,
            self.scale_area_max,
            is_soft_targets,
        )
        if torch.compiler.is_compiling():
            loss, _, _, _ = _vos_lw_v2_fwd_op(*lw_args)
            return loss
        return _VOSLwV2Fn.apply(*lw_args)

    def _fused_mask_loss_v2_impl(
        self,
        logits_sub: torch.Tensor,
        targets_sub: torch.Tensor,
        pv_sub: torch.Tensor | None,
        vf_sub: torch.Tensor,
        sw: torch.Tensor,
        *,
        gt_vis_override: torch.Tensor | None = None,
        scale_w_override: torch.Tensor | None = None,
        is_soft_targets: bool = False,
        lightweight: bool = False,
        need_topz_for_joint: bool = False,
    ):
        bsz, t_sub, _, h, w = logits_sub.shape
        device = logits_sub.device
        zero = logits_sub.sum(dtype=torch.float32) * 0.0
        if t_sub == 0:
            e2 = torch.zeros((bsz, 0), dtype=torch.float32, device=device)
            e1 = torch.zeros((0, 1), dtype=torch.float32, device=device)
            return zero, zero, zero, zero, zero, zero, e1, e1.to(torch.int32), e2, e2, e2, e2

        has_pv = pv_sub is not None
        has_gv_ov = gt_vis_override is not None
        has_sw_ov = scale_w_override is not None
        empty_t = torch.empty((1,), dtype=torch.float32, device=device)

        do_ohem = bool(self.__dict__.get("_en_ohem_weight", self.ohem_weight > 0.0))
        do_tversky = bool(self.__dict__.get("_en_tversky_weight", self.tversky_weight > 0.0))
        do_bd_tversky = (not lightweight) and self._en_boundary_tversky_weight
        do_empty = self._en_empty_max_logit_weight
        do_topz = do_empty or need_topz_for_joint
        do_lovasz = (not lightweight) and self._en_lovasz_weight
        use_ref_lovasz = do_lovasz and (self.lovasz_mode == "ref")
        lov_seed_buf = self._advance_lov_seed(device, x_ref=logits_sub)

        core_args = (
            logits_sub,
            targets_sub,
            pv_sub if has_pv else empty_t,
            has_pv,
            vf_sub,
            sw,
            gt_vis_override if has_gv_ov else empty_t,
            has_gv_ov,
            scale_w_override if has_sw_ov else empty_t,
            has_sw_ov,
            self._get_buf("ohem_top_frac", device),
            self.ohem_min_pixels,
            self.ohem_pos_weight if bool(self.__dict__.get("_en_ohem_pos_weight_ne1", True)) else 1.0,
            self.ohem_label_smoothing if bool(self.__dict__.get("_en_ohem_label_smoothing", True)) else 0.0,
            self.boundary_weight if bool(self.__dict__.get("_en_boundary_weight", True)) else 0.0,
            self.boundary_radius,
            self.tversky_alpha,
            self.tversky_beta,
            self.dice_eps,
            self.empty_topk_pixels,
            self.lovasz_num_points,
            self.lovasz_error_ordered,
            self.scale_area_beta if bool(self.__dict__.get("_en_scale_area_beta", True)) else 0.0,
            self.scale_area_ref,
            self.scale_area_min,
            self.scale_area_max,
            do_ohem,
            do_tversky,
            do_bd_tversky,
            do_topz,
            do_lovasz and (not use_ref_lovasz),
            is_soft_targets,
            lightweight,
            lov_seed_buf,
            self.lovasz_mode == "tile_stratified",
        )
        if torch.compiler.is_compiling():
            losses, top_z, lov_z, top_z_idxv, lov_idx_yv, meta, _imeta, _band = _vos_pixel_core_v2_fwd_op(*core_args)
        else:
            losses, top_z, lov_z, top_z_idxv, lov_idx_yv, meta, _imeta, _band = _VOSPixelCoreV2Fn.apply(*core_args)

        loss_ohem = losses[0]
        loss_tversky = losses[1]
        loss_bd_tversky = losses[2]

        gt_vis_2d = meta[:, 12].reshape(bsz, t_sub)
        scale_w_2d = meta[:, 13].reshape(bsz, t_sub)
        fw_2d = meta[:, 15].reshape(bsz, t_sub)
        vis_fw_2d = meta[:, 16].reshape(bsz, t_sub)
        emp_fw_2d = meta[:, 17].reshape(bsz, t_sub)

        if do_lovasz:
            vis_sum_raw = vis_fw_2d.sum()
            vis_fw_sum = vis_sum_raw.clamp(min=1.0)
            any_vis = (vis_sum_raw > 0.0).float()
            if use_ref_lovasz:
                n_frames = bsz * t_sub
                hw = h * w
                t_lov = (targets_sub.float() > 0.0).float() if is_soft_targets else targets_sub.float()
                pv_flat = None if pv_sub is None else pv_sub.float().reshape(n_frames, hw)
                frame_lov = _sampled_lovasz_hinge_visible(
                    logits_sub.float().reshape(n_frames, hw),
                    t_lov.reshape(n_frames, hw),
                    pv_flat,
                    n_pts=self.lovasz_num_points,
                    error_ordered=self.lovasz_error_ordered,
                ).reshape(bsz, t_sub)
            else:
                if torch.compiler.is_compiling():
                    frame_lov, _, _ = _vos_sym_lovasz_packed_fwd_op(lov_z, lov_idx_yv)
                else:
                    frame_lov = _VOSSymLovaszPackedFn.apply(lov_z, lov_idx_yv)
                frame_lov = frame_lov.reshape(bsz, t_sub)
            loss_lovasz = (frame_lov * vis_fw_2d).sum() / vis_fw_sum * any_vis
        else:
            loss_lovasz = zero

        if do_empty:
            fw_sum = fw_2d.sum().clamp(min=1.0)
            any_emp = (emp_fw_2d.sum() > 0.0).float()
            frame_empty = F.softplus(top_z + self.empty_max_logit_margin).mean(dim=-1).reshape(bsz, t_sub)
            loss_empty = (frame_empty * emp_fw_2d).sum() / fw_sum * any_emp
        else:
            loss_empty = zero

        total = (
            (self.ohem_weight if do_ohem else 0.0) * loss_ohem
            + self._get_buf("lovasz_weight", device) * loss_lovasz
            + (self.tversky_weight if do_tversky else 0.0) * loss_tversky
            + self._get_buf("boundary_tversky_weight", device) * loss_bd_tversky
            + self._get_buf("empty_max_logit_weight", device) * loss_empty
        )
        return (
            loss_ohem,
            loss_lovasz,
            loss_tversky,
            loss_empty,
            total,
            loss_bd_tversky,
            top_z,
            top_z_idxv,
            gt_vis_2d,
            scale_w_2d,
            fw_2d,
            emp_fw_2d,
        )

    def _sticky_mask_loss_v1_cpu(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_sub, _, h, w = logits.shape
        zero = logits.sum() * 0.0
        if bsz == 0 or t_sub == 0 or (h * w) == 0:
            return zero, zero, zero
        bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        if bool(self.__dict__.get("_en_focal_weight", self.focal_weight > 0.0)):
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            alpha_t = float(self.focal_alpha) * targets + (1.0 - float(self.focal_alpha)) * (1.0 - targets)
            focal_raw = alpha_t * ((1.0 - p_t).clamp(min=0.0) ** float(self.focal_gamma)) * bce_raw
            pix_loss = float(self.bce_weight) * bce_raw + float(self.focal_weight) * focal_raw
        else:
            pix_loss = float(self.bce_weight) * bce_raw
        if bool(self.__dict__.get("_en_boundary_weight", self.boundary_weight > 0.0)):
            from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _no_sac_ctx

            with torch.no_grad(), _no_sac_ctx(targets):
                r_v1 = int(self.boundary_radius)
                band = (
                    torch.zeros_like(targets)
                    if r_v1 <= 0
                    else _morphological_boundary_band(
                        targets.reshape(bsz * t_sub, 1, h, w), radius=r_v1
                    ).reshape(bsz, t_sub, 1, h, w)
                )
                b_mult = 1.0 + float(self.boundary_weight) * band
                pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
        else:
            pix_w = pixel_valid
        if pix_w is None:
            has_valid_pix = frame_valid
            frame_bce_focal = pix_loss.mean(dim=(2, 3, 4))
        else:
            frame_pix_denom = pix_w.sum(dim=(2, 3, 4))
            has_valid_pix = (frame_pix_denom > 0.0).float() * frame_valid
            frame_bce_focal = (pix_loss * pix_w).sum(dim=(2, 3, 4)) / frame_pix_denom.clamp(min=1.0)
        if pixel_valid is None:
            inter = (probs * targets).sum(dim=(2, 3, 4))
            denom = probs.sum(dim=(2, 3, 4)) + targets.sum(dim=(2, 3, 4))
        else:
            p_masked = probs * pixel_valid
            t_masked = targets * pixel_valid
            inter = (p_masked * t_masked).sum(dim=(2, 3, 4))
            denom = p_masked.sum(dim=(2, 3, 4)) + t_masked.sum(dim=(2, 3, 4))
        deps = float(self.dice_eps)
        frame_dice = 1.0 - (2.0 * inter + deps) / (denom + deps)
        fw = has_valid_pix * sample_weights.view(bsz, 1)
        fw_raw = fw.sum()
        fw_sum = fw_raw.clamp(min=1.0)
        any_valid = (fw_raw > 0.0).float()
        loss_bf = (frame_bce_focal * fw).sum() / fw_sum * any_valid
        loss_dice = (frame_dice * fw).sum() / fw_sum * any_valid
        total = loss_bf + float(self.dice_weight) * loss_dice
        return loss_bf, loss_dice, total

    def _sticky_mask_loss_v2_cpu(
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
        return_top_z: bool = False,
    ) -> tuple[Any, ...]:
        """Pure-tensor sticky-gated CPU `v2` core: `0` `.item()` calls (`fullgraph=True, dynamic=True` clean, `#1669-P2`),
        exact current-`k` OHEM mining even after `ohem_top_frac == 1.0 -> 0.25` (`#1669-3`), and `_snap_ro_buf` isolation."""
        bsz, t_sub, _, h, w = logits.shape
        zero = logits.sum() * 0.0
        n_frames = bsz * t_sub
        hw = h * w
        if n_frames == 0 or hw == 0:
            if return_bd_tversky and return_top_z:
                return zero, zero, zero, zero, zero, zero, None, None
            if return_bd_tversky:
                return zero, zero, zero, zero, zero, zero
            return zero, zero, zero, zero, zero

        device = logits.device
        en_ohem = bool(self.__dict__.get("_en_ohem_weight", self.ohem_weight > 0.0))
        en_tv = bool(self.__dict__.get("_en_tversky_weight", self.tversky_weight > 0.0))
        en_bd = bool(self.__dict__.get("_en_boundary_weight", self.boundary_weight > 0.0))
        en_ls = bool(self.__dict__.get("_en_ohem_label_smoothing", self.ohem_label_smoothing > 0.0))
        en_pw = bool(self.__dict__.get("_en_ohem_pos_weight_ne1", abs(float(self.ohem_pos_weight) - 1.0) > 1e-9))
        en_sa = bool(self.__dict__.get("_en_scale_area_beta", self.scale_area_beta > 0.0))
        en_lov = bool(self._en_lovasz_weight)
        en_bdtv = bool(self._en_boundary_tversky_weight)
        en_emp = bool(self._en_empty_max_logit_weight)

        with torch.no_grad():
            if pixel_valid is None:
                valid_count = logits.new_ones((bsz, t_sub, hw)).sum(dim=-1)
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
            gt_vis = gt_vis_override if gt_vis_override is not None else (fg_area > 0.5).float()  # type: ignore[operator]
            if scale_w_override is not None:
                scale_w = scale_w_override
            elif en_sa:
                assert fg_area is not None
                area_frac = (fg_area / valid_count.clamp(min=1.0)).clamp(min=float(self.scale_area_min))
                scale_w = (float(self.scale_area_ref) / area_frac).pow(float(self.scale_area_beta)).clamp(
                    min=1.0, max=float(self.scale_area_max)
                )
            else:
                scale_w = torch.ones((bsz, t_sub), dtype=torch.float32, device=device)

        fw = has_valid_pix * sample_weights.view(bsz, 1)
        fw_raw = fw.sum()
        fw_sum = fw_raw.clamp(min=1.0)
        any_valid = (fw_raw > 0.0).float()
        vis_fw = fw * gt_vis * scale_w
        vis_raw = vis_fw.sum()
        vis_fw_sum = vis_raw.clamp(min=1.0)
        any_vis = (vis_raw > 0.0).float()
        emp_fw = fw * (1.0 - gt_vis)
        any_emp = (emp_fw.sum() > 0.0).float()

        r_bd = int(self.boundary_radius)
        band: torch.Tensor | None = None
        if (not lightweight) and (en_ohem and en_bd or en_bdtv):
            from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _no_sac_ctx

            with torch.no_grad(), _no_sac_ctx(targets):
                t_bin_bd = (targets > 0.0).float() if is_soft_targets else targets
                band_raw = (
                    torch.zeros_like(t_bin_bd)
                    if r_bd <= 0
                    else _morphological_boundary_band(t_bin_bd.reshape(n_frames, 1, h, w), radius=r_bd).reshape(
                        bsz, t_sub, 1, h, w
                    )
                )
                # Gate small spatial dims identically to `CompilableVOSLoss` without Python `SymInt` `<` branches!
                min_hw_t = logits.new_ones((h,)).sum().minimum(logits.new_ones((w,)).sum())
                band_ohem_ok = (min_hw_t >= float(max(32, 2 * max(0, r_bd) + 1))).to(dtype=torch.float32)
                band_bdtv_ok = (min_hw_t >= float(2 * max(0, r_bd) + 1)).to(dtype=torch.float32)
                band = band_raw
        else:
            band_ohem_ok = zero
            band_bdtv_ok = zero

        if en_ohem:
            if en_ls and not is_soft_targets:
                eps_ls = float(self.ohem_label_smoothing)
                t_smooth = targets * (1.0 - eps_ls) + 0.5 * eps_ls
                t_bce = torch.where(gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5, t_smooth, targets)
            else:
                t_bce = targets
            if en_pw:
                pw_t = logits.new_tensor(float(self.ohem_pos_weight))
                bce_raw = F.binary_cross_entropy_with_logits(logits, t_bce, reduction="none", pos_weight=pw_t)
            else:
                bce_raw = F.binary_cross_entropy_with_logits(logits, t_bce, reduction="none")
            if (not lightweight) and en_bd and band is not None:
                with torch.no_grad():
                    b_mult = 1.0 + (float(self.boundary_weight) * band_ohem_ok) * band
                    pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
            else:
                pix_w = pixel_valid
            if lightweight:
                if pix_w is None:
                    frame_ohem = bce_raw.mean(dim=(2, 3, 4))
                else:
                    frame_ohem = (bce_raw * pix_w).sum(dim=(2, 3, 4)) / pix_w.sum(dim=(2, 3, 4)).clamp(min=1.0)
            else:
                bce_flat = bce_raw.reshape(n_frames, hw)
                pos_idx = torch.arange(hw, device=device, dtype=torch.float32).unsqueeze(0)
                hw_f64 = logits.new_ones((hw,), dtype=torch.float64).sum()
                hw_t = hw_f64.to(dtype=torch.float32)
                k_min = hw_t.clamp(max=float(max(1, int(self.ohem_min_pixels))))
                frac_f64 = self._get_buf("ohem_top_frac", device).to(dtype=torch.float64)
                k_t = torch.minimum(
                    torch.maximum(torch.round(frac_f64 * hw_f64).to(dtype=torch.float32), k_min),
                    hw_t,
                )
                ohem_mask = (pos_idx < k_t).to(dtype=torch.float32)
                if pix_w is None:
                    with torch.no_grad():
                        idx_ohem = torch.sort(bce_flat, dim=-1, descending=True).indices
                    sel_bce = bce_flat.gather(1, idx_ohem)
                    frame_ohem = ((sel_bce * ohem_mask).sum(dim=1) / k_t.clamp(min=1.0)).reshape(bsz, t_sub)
                else:
                    pw_flat = pix_w.reshape(n_frames, hw)
                    with torch.no_grad():
                        score_ohem = bce_flat * pw_flat
                        if pixel_valid is not None:
                            score_ohem = score_ohem.masked_fill(pixel_valid.reshape(n_frames, hw) <= 0.5, -1.0)
                        idx_ohem = torch.sort(score_ohem, dim=-1, descending=True).indices
                    sel_bce = bce_flat.gather(1, idx_ohem)
                    sel_w = pw_flat.gather(1, idx_ohem) * ohem_mask
                    frame_ohem = ((sel_bce * sel_w).sum(dim=1) / sel_w.sum(dim=1).clamp(min=1.0)).reshape(bsz, t_sub)
            loss_ohem = (frame_ohem * fw).sum() / fw_sum * any_valid
        else:
            loss_ohem = zero

        if (not lightweight) and en_lov:
            t_lov = (targets > 0.0).float() if is_soft_targets else targets
            pv_flat_lov = None if pixel_valid is None else pixel_valid.reshape(n_frames, hw)
            frame_lovasz = _sampled_lovasz_hinge_visible(
                logits.reshape(n_frames, hw),
                t_lov.reshape(n_frames, hw),
                pv_flat_lov,
                n_pts=self.lovasz_num_points,
                error_ordered=self.lovasz_error_ordered,
            ).reshape(bsz, t_sub)
            loss_lovasz = (frame_lovasz * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_lovasz = zero

        need_probs = en_tv or ((not lightweight) and en_bdtv and band is not None)
        probs_v2 = torch.sigmoid(logits) if need_probs else None
        deps_v2 = float(self.dice_eps)
        tva = float(self.tversky_alpha)
        tvb = float(self.tversky_beta)
        if en_tv:
            assert probs_v2 is not None
            if pixel_valid is None:
                tp = (probs_v2 * targets).sum(dim=(2, 3, 4))
                fp = (probs_v2 * (1.0 - targets)).sum(dim=(2, 3, 4))
                fn = ((1.0 - probs_v2) * targets).sum(dim=(2, 3, 4))
            else:
                p_m = probs_v2 * pixel_valid
                t_m = targets * pixel_valid
                tp = (p_m * t_m).sum(dim=(2, 3, 4))
                fp = (p_m * (1.0 - targets)).sum(dim=(2, 3, 4))
                fn = ((1.0 - probs_v2) * t_m).sum(dim=(2, 3, 4))
            frame_tv = 1.0 - (tp + deps_v2) / (tp + tva * fp + tvb * fn + deps_v2)
            loss_tversky = (frame_tv * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_tversky = zero

        if (not lightweight) and en_bdtv and band is not None:
            assert probs_v2 is not None
            bw = band if pixel_valid is None else (band * pixel_valid)
            p_b = probs_v2 * bw
            t_b = targets * bw
            tp_b = (p_b * targets).sum(dim=(2, 3, 4))
            fp_b = (p_b * (1.0 - targets)).sum(dim=(2, 3, 4))
            fn_b = ((1.0 - probs_v2) * t_b).sum(dim=(2, 3, 4))
            frame_bdtv = 1.0 - (tp_b + deps_v2) / (tp_b + tva * fp_b + tvb * fn_b + deps_v2)
            loss_bd_tversky = (frame_bdtv * vis_fw).sum() / vis_fw_sum * any_vis * band_bdtv_ok
        else:
            loss_bd_tversky = zero

        top_z_out: torch.Tensor | None = None
        top_z_valid_out: torch.Tensor | None = None
        if en_emp or return_top_z:
            k_emp = max(1, int(self.empty_topk_pixels))
            src_z = logits if pixel_valid is None else logits.masked_fill(pixel_valid <= 0.5, -1e4)
            sort_res = torch.sort(src_z.reshape(n_frames, hw), dim=-1, descending=True)
            sorted_z = sort_res.values[:, :k_emp]
            top_z_raw = sorted_z.reshape(bsz, t_sub, -1)
            if return_top_z:
                top_z_out = top_z_raw
                if pixel_valid is not None:
                    top_z_valid_out = pixel_valid.reshape(n_frames, hw).gather(1, sort_res.indices[:, :k_emp])
            if en_emp:
                frame_empty = F.softplus(top_z_raw + float(self.empty_max_logit_margin)).mean(dim=-1)
                loss_empty = (frame_empty * emp_fw).sum() / fw_sum * any_emp
            else:
                loss_empty = zero
        else:
            loss_empty = zero

        total = (
            (float(self.ohem_weight) if en_ohem else 0.0) * loss_ohem
            + self._get_buf("lovasz_weight", device) * loss_lovasz
            + (float(self.tversky_weight) if en_tv else 0.0) * loss_tversky
            + self._get_buf("boundary_tversky_weight", device) * loss_bd_tversky
            + self._get_buf("empty_max_logit_weight", device) * loss_empty
        )
        if return_bd_tversky and return_top_z:
            return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky, top_z_out, top_z_valid_out
        if return_bd_tversky:
            return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky
        return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total

    @contextlib.contextmanager
    def _ckpt_py_scalar_guard(self) -> Iterator[None]:
        if torch.compiler.is_compiling():
            yield
            return
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _VOS_Q4_SCALAR_FIELDS,
            _get_ckpt_replay_lock,
            _loss_ckpt_active_stack_with_inv,
            _loss_ckpt_record_or_replay_ex,
        )

        stack = _loss_ckpt_active_stack_with_inv()
        if not stack:
            yield
            return
        _FV2_CKPT_GATE_KEYS = (
            "_sticky_enable_gates",
            "_sticky_ohem_max_frac",
            "_en_ohem_weight",
            "_en_tversky_weight",
            "_en_lovasz_weight",
            "_en_aux_weight",
            "_en_boundary_tversky_weight",
            "_en_empty_max_logit_weight",
            "_en_joint_empty_weight",
            "_en_occ_weight",
            "_en_prompt_recon_weight",
            "_en_corr_aux_weight",
            "_en_pointrend_weight",
            "_en_focal_weight",
            "_en_boundary_weight",
            "_en_scale_area_beta",
            "_en_ohem_label_smoothing",
            "_en_ohem_pos_weight_ne1",
            "_en_occ_pos_weight_ne1",
            "_en_occ_focal_gamma",
            "loss_version",
            "aux_native_res",
            "lovasz_mode",
            "lovasz_num_points",
            "lovasz_error_ordered",
            "ohem_min_pixels",
            "boundary_radius",
            "empty_topk_pixels",
        )
        all_keys = _VOS_Q4_SCALAR_FIELDS + _FV2_CKPT_GATE_KEYS
        d = self.__dict__
        snap, was_replayed = _loss_ckpt_record_or_replay_ex(
            lambda: {k: d[k] for k in all_keys if k in d},
            stack_info=stack,
            sac_op_tag="fv2_gate_guard",
        )
        if not was_replayed:
            yield
            return
        with _get_ckpt_replay_lock(self):
            saved = {k: d[k] for k in snap if k in d}
            d.update(snap)
            try:
                yield
            finally:
                d.update(saved)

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
        with self._ckpt_py_scalar_guard():
            if not logits.is_cuda:
                if self.__dict__.get("_sticky_enable_gates", False) or torch.compiler.is_compiling():
                    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
                        return self._sticky_mask_loss_v2_cpu(
                            logits.float(),
                            targets.float(),
                            None if pixel_valid is None else pixel_valid.float(),
                            frame_valid.float(),
                            sample_weights.float(),
                            gt_vis_override=None if gt_vis_override is None else gt_vis_override.float(),
                            scale_w_override=None if scale_w_override is None else scale_w_override.float(),
                            is_soft_targets=is_soft_targets,
                            lightweight=lightweight,
                            return_bd_tversky=return_bd_tversky,
                        )
                from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _sanitize_vosloss_scalar_cache

                _sanitize_vosloss_scalar_cache(self)
                return super()._mask_loss_v2(
                    logits, targets, pixel_valid, frame_valid, sample_weights,
                    gt_vis_override=gt_vis_override, scale_w_override=scale_w_override,
                    is_soft_targets=is_soft_targets, lightweight=lightweight,
                    return_bd_tversky=return_bd_tversky,
                )
            self._ensure_buffers_device(logits.device)
            res = self._fused_mask_loss_v2_impl(
                logits, targets, pixel_valid, frame_valid, sample_weights,
                gt_vis_override=gt_vis_override, scale_w_override=scale_w_override,
                is_soft_targets=is_soft_targets, lightweight=lightweight,
                need_topz_for_joint=False,
            )
            loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky = res[:6]
            if return_bd_tversky:
                return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky
            return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total

    def _forward_sticky_ref(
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
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        self._ensure_buffers_device(mask_logits.device)
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits = mask_logits.float()
            targets = target_masks.float()
            if logits.ndim == 4:
                logits = logits.unsqueeze(2)
            if targets.ndim == 4:
                targets = targets.unsqueeze(2)
            if logits.shape != targets.shape:
                if logits.shape[:3] == targets.shape[:3]:
                    bsz_r, t_r, c_r = logits.shape[:3]
                    if bsz_r * t_r == 0:
                        logits = logits.new_zeros(targets.shape)
                    else:
                        logits = F.interpolate(
                            logits.reshape(bsz_r * t_r, c_r, logits.shape[-2], logits.shape[-1]),
                            size=(targets.shape[-2], targets.shape[-1]),
                            mode="bilinear",
                            align_corners=False,
                        ).reshape_as(targets)
                else:
                    raise ValueError(
                        f"mask_logits shape {logits.shape} incompatible with target_masks {targets.shape}"
                    )
            bsz, t_len, _, h, w = logits.shape
            dev = logits.device
            vf = (
                torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
                if valid_frame_mask is None
                else valid_frame_mask.to(device=dev, dtype=torch.float32)
            )
            if ignore_pixel_mask is None:
                ign_full = None
                pv = None
            else:
                ign = ignore_pixel_mask.to(device=dev, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                if ign.shape[-2:] != (h, w):
                    if bsz * t_len == 0:
                        ign = ign.new_zeros((bsz, t_len, 1, h, w))
                    else:
                        ign = F.interpolate(
                            ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                            size=(h, w),
                            mode="nearest",
                        ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign.clamp(0.0, 1.0)
                pv = (1.0 - ign_full) * vf.view(bsz, t_len, 1, 1, 1)
            sw = (
                torch.ones((bsz,), dtype=torch.float32, device=dev)
                if sample_weights is None
                else sample_weights.to(device=dev, dtype=torch.float32)
            )
            zero = logits.sum() * 0.0
            logits_prop = logits[:, 1:].contiguous() if t_len > 1 else logits[:, 1:]
            targets_prop = targets[:, 1:].contiguous() if t_len > 1 else targets[:, 1:]
            pv_prop = None if pv is None else pv[:, 1:].contiguous()
            pv_t0 = None if pv is None else pv[:, :1].contiguous()
            en_sa = bool(self.__dict__.get("_en_scale_area_beta", self.scale_area_beta > 0.0))
            if t_len > 1:
                with torch.no_grad():
                    if pv_prop is None:
                        vc_p = logits.new_ones((bsz, t_len - 1, h * w)).sum(dim=-1)
                        fg_p = targets_prop.sum(dim=(2, 3, 4))
                    else:
                        vc_p = pv_prop.sum(dim=(2, 3, 4))
                        fg_p = (targets_prop * pv_prop).sum(dim=(2, 3, 4))
                    gt_vis_prop: torch.Tensor | None = (fg_p > 0.5).float()
                    if en_sa:
                        af_p = (fg_p / vc_p.clamp(min=1.0)).clamp(min=float(self.scale_area_min))
                        scale_w_prop: torch.Tensor | None = (
                            (float(self.scale_area_ref) / af_p)
                            .pow(float(self.scale_area_beta))
                            .clamp(min=1.0, max=float(self.scale_area_max))
                        )
                    else:
                        scale_w_prop = torch.ones((bsz, t_len - 1), dtype=torch.float32, device=dev)
            else:
                gt_vis_prop = None
                scale_w_prop = None

            occ_sub: torch.Tensor | None = None
            if occ_logits is not None and t_len > 1:
                occ_l = occ_logits.float()
                occ_sub = occ_l[:, 1:, 0] if occ_l.ndim == 3 else occ_l[:, 1:]
            need_je_topz = (occ_sub is not None) and bool(self._en_joint_empty_weight) and (t_len > 1)
            prop_top_z: torch.Tensor | None = None
            prop_top_z_valid: torch.Tensor | None = None

            if self.loss_version == "v1":
                if t_len > 1:
                    prop_bf, prop_dice, prop_total = self._sticky_mask_loss_v1_cpu(
                        logits_prop, targets_prop, pv_prop, vf[:, 1:], sw
                    )
                else:
                    prop_bf = prop_dice = prop_total = zero
                prop_lovasz = prop_empty = prop_bd_tversky = zero
            else:
                if t_len > 1:
                    _res = self._sticky_mask_loss_v2_cpu(
                        logits_prop,
                        targets_prop,
                        pv_prop,
                        vf[:, 1:],
                        sw,
                        gt_vis_override=gt_vis_prop,
                        scale_w_override=scale_w_prop,
                        is_soft_targets=False,
                        return_bd_tversky=True,
                        return_top_z=need_je_topz,
                    )
                    prop_bf, prop_lovasz, prop_dice, prop_empty, prop_total, prop_bd_tversky = _res[:6]
                    prop_top_z = _res[6] if len(_res) > 6 else None
                    prop_top_z_valid = _res[7] if len(_res) > 7 else None
                else:
                    prop_bf = prop_lovasz = prop_dice = prop_empty = prop_total = prop_bd_tversky = zero

            total_loss = prop_total
            if bool(self.__dict__.get("_en_prompt_recon_weight", self.prompt_recon_weight > 0.0)):
                l_t0 = logits[:, :1].contiguous()
                t_t0 = targets[:, :1].contiguous()
                if self.loss_version == "v1":
                    _, _, recon_loss = self._sticky_mask_loss_v1_cpu(l_t0, t_t0, pv_t0, vf[:, :1], sw)
                else:
                    _, _, _, _, recon_loss = self._sticky_mask_loss_v2_cpu(
                        l_t0, t_t0, pv_t0, vf[:, :1], sw, lightweight=True
                    )
                total_loss = total_loss + float(self.prompt_recon_weight) * recon_loss
            else:
                recon_loss = zero

            if occ_sub is not None and bool(self.__dict__.get("_en_occ_weight", self.occ_weight > 0.0)) and t_len > 1:
                assert gt_vis_prop is not None
                if self._en_occ_pos_weight_ne1:
                    occ_bce = F.binary_cross_entropy_with_logits(
                        occ_sub, gt_vis_prop, reduction="none", pos_weight=self._get_buf("occ_pos_weight", dev)
                    )
                else:
                    occ_bce = F.binary_cross_entropy_with_logits(occ_sub, gt_vis_prop, reduction="none")
                if self._en_occ_focal_gamma:
                    occ_p = torch.sigmoid(occ_sub)
                    occ_pt = occ_p * gt_vis_prop + (1.0 - occ_p) * (1.0 - gt_vis_prop)
                    occ_bce = ((1.0 - occ_pt).clamp(min=0.0) ** self._get_buf("occ_focal_gamma", dev)) * occ_bce
                fw_occ = vf[:, 1:] * sw.view(bsz, 1)
                fw_occ_raw = fw_occ.sum()
                occ_loss = (occ_bce * fw_occ).sum() / fw_occ_raw.clamp(min=1.0) * (fw_occ_raw > 0.0).float()
                total_loss = total_loss + float(self.occ_weight) * occ_loss
            else:
                occ_loss = zero

            if need_je_topz and bsz > 0 and (h * w) > 0:
                assert occ_sub is not None and gt_vis_prop is not None
                has_vp_je = vf[:, 1:] if pv_prop is None else ((pv_prop.sum(dim=(2, 3, 4)) > 0.0).float() * vf[:, 1:])
                fw_je = has_vp_je * sw.view(bsz, 1)
                fw_je_sum = fw_je.sum().clamp(min=1.0)
                emp_fw_je = fw_je * (1.0 - gt_vis_prop)
                any_emp_je = (emp_fw_je.sum() > 0.0).float()
                if self.loss_version == "v1":
                    joint_empty_loss = _compute_joint_empty_loss(
                        logits_prop,
                        occ_sub,
                        pv_prop,
                        emp_fw_je,
                        fw_je_sum,
                        any_emp_je,
                        topk_pixels=int(self.empty_topk_pixels),
                        margin=float(self.empty_max_logit_margin),
                    )
                else:
                    if prop_top_z is None:
                        k_emp_je = max(1, int(self.empty_topk_pixels))
                        src_je = logits_prop if pv_prop is None else logits_prop.masked_fill(pv_prop <= 0.5, -1e4)
                        sort_je = torch.sort(src_je.reshape(bsz * (t_len - 1), h * w), dim=-1, descending=True)
                        prop_top_z = sort_je.values[:, :k_emp_je].reshape(bsz, t_len - 1, -1)
                        if pv_prop is not None:
                            prop_top_z_valid = pv_prop.reshape(bsz * (t_len - 1), h * w).gather(
                                1, sort_je.indices[:, :k_emp_je]
                            )
                    joint_empty_loss = compute_joint_empty_from_top_z(
                        prop_top_z.reshape(bsz * (t_len - 1), -1),
                        prop_top_z_valid,
                        occ_sub,
                        emp_fw_je,
                        fw_je_sum,
                        any_emp_je,
                        margin=float(self.empty_max_logit_margin),
                    )
                total_loss = total_loss + self._get_buf("joint_empty_weight", dev) * joint_empty_loss
            else:
                joint_empty_loss = zero

            aux_loss_total = zero
            if aux_mask_logits and self._en_aux_weight and t_len > 1:
                n_aux = len(aux_mask_logits)
                ign_prop = None if ign_full is None else ign_full[:, 1:].contiguous()
                for aux in aux_mask_logits:
                    aux_f = aux.float()
                    if aux_f.ndim == 4:
                        aux_f = aux_f.unsqueeze(2)
                    aux_prop = aux_f[:, 1:].contiguous()
                    ha, wa = aux_prop.shape[-2], aux_prop.shape[-1]
                    if self.loss_version == "v1":
                        if (ha, wa) != (h, w):
                            b_a, t_a, c_a = aux_prop.shape[:3]
                            aux_prop = F.interpolate(
                                aux_prop.reshape(b_a * t_a, c_a, ha, wa),
                                size=(h, w),
                                mode="bilinear",
                                align_corners=False,
                            ).reshape(b_a, t_a, c_a, h, w)
                        _, _, a_loss = self._sticky_mask_loss_v1_cpu(
                            aux_prop, targets_prop, pv_prop, vf[:, 1:], sw
                        )
                    elif self.aux_native_res and (ha, wa) != (h, w):
                        t_aux, ign_aux = self._downsample_for_aux(targets_prop, ign_prop, ha, wa)
                        pv_aux = (
                            None
                            if ign_aux is None
                            else (1.0 - ign_aux) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                        )
                        _, _, _, _, a_loss = self._sticky_mask_loss_v2_cpu(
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
                        if (ha, wa) != (h, w):
                            b_a, t_a, c_a = aux_prop.shape[:3]
                            aux_prop = F.interpolate(
                                aux_prop.reshape(b_a * t_a, c_a, ha, wa),
                                size=(h, w),
                                mode="bilinear",
                                align_corners=False,
                            ).reshape(b_a, t_a, c_a, h, w)
                        _, _, _, _, a_loss = self._sticky_mask_loss_v2_cpu(
                            aux_prop,
                            targets_prop,
                            pv_prop,
                            vf[:, 1:],
                            sw,
                            gt_vis_override=gt_vis_prop,
                            scale_w_override=scale_w_prop,
                            is_soft_targets=False,
                        )
                    aux_loss_total = aux_loss_total + (a_loss / float(n_aux))
                total_loss = total_loss + self._get_buf("aux_weight", dev) * aux_loss_total

            sticky_gates_r = bool(self.__dict__.get("_sticky_enable_gates", False))
            if sticky_gates_r and corr_aux_weight is not None and float(corr_aux_weight) > 0.0 and not torch.compiler.is_compiling():
                object.__setattr__(self, "_en_corr_aux_weight", True)
            use_corr_r = bool(corr_aux_dict) and (t_len > 1) and (
                (self._en_corr_aux_weight or (corr_aux_weight is not None and float(corr_aux_weight) > 0.0))
                if sticky_gates_r
                else (
                    (corr_aux_weight is not None and float(corr_aux_weight) > 0.0)
                    or (corr_aux_weight is None and self._en_corr_aux_weight)
                )
            )
            if use_corr_r:
                corr_aux_loss = compute_corr_aux_loss(
                    corr_aux_dict,
                    targets,
                    gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    sample_weights=sw,
                    dice_eps=float(self.dice_eps),
                )
                eff_cw = (
                    torch.tensor(float(max(0.0, corr_aux_weight)), dtype=torch.float32, device=dev)
                    if corr_aux_weight is not None
                    else self._get_buf("corr_aux_weight", dev)
                )
                total_loss = total_loss + eff_cw * corr_aux_loss
            else:
                corr_aux_loss = zero

            if sticky_gates_r and pointrend_weight is not None and float(pointrend_weight) > 0.0 and not torch.compiler.is_compiling():
                object.__setattr__(self, "_en_pointrend_weight", True)
            use_pr_r = (point_logits is not None) and (point_coords is not None) and (t_len > 1) and (
                (self._en_pointrend_weight or (pointrend_weight is not None and float(pointrend_weight) > 0.0))
                if sticky_gates_r
                else (
                    (pointrend_weight is not None and float(pointrend_weight) > 0.0)
                    or (pointrend_weight is None and self._en_pointrend_weight)
                )
            )
            if use_pr_r:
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
                eff_pw = (
                    torch.tensor(float(max(0.0, pointrend_weight)), dtype=torch.float32, device=dev)
                    if pointrend_weight is not None
                    else self._get_buf("pointrend_weight", dev)
                )
                total_loss = total_loss + eff_pw * pointrend_loss
            else:
                pointrend_loss = zero

            if not return_metrics:
                return total_loss, {}

            if torch.compiler.is_compiling():
                z0_s = zero.detach()
                metrics_s: dict[str, Any] = {
                    "loss_total": total_loss.detach(),
                    "loss_bce_focal": prop_bf.detach(),
                    "loss_dice": prop_dice.detach(),
                    "loss_occ": occ_loss.detach(),
                    "loss_joint_empty": joint_empty_loss.detach(),
                    "loss_recon": recon_loss.detach(),
                    "loss_aux": aux_loss_total.detach(),
                    "loss_corr_aux": corr_aux_loss.detach(),
                    "loss_pointrend": pointrend_loss.detach(),
                    "loss_pass1_s4": z0_s,
                    "loss_unc": z0_s,
                    "loss_distractor": z0_s,
                }
                if self.loss_version == "v2":
                    metrics_s["loss_ohem_bce"] = prop_bf.detach()
                    metrics_s["loss_lovasz"] = prop_lovasz.detach()
                    metrics_s["loss_tversky"] = prop_dice.detach()
                    metrics_s["loss_bd_tversky"] = prop_bd_tversky.detach()
                    metrics_s["loss_empty"] = prop_empty.detach()
                if self.__dict__.get("_emit_gen9_zero_metrics", False):
                    for _gk in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
                        metrics_s[_gk] = z0_s
                return total_loss, metrics_s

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
                "loss_pass1_s4": 0.0,
                "loss_unc": 0.0,
                "loss_distractor": 0.0,
            }
            if self.loss_version == "v2":
                metrics["loss_ohem_bce"] = float(prop_bf.detach().item())
                metrics["loss_lovasz"] = float(prop_lovasz.detach().item())
                metrics["loss_tversky"] = float(prop_dice.detach().item())
                metrics["loss_bd_tversky"] = float(prop_bd_tversky.detach().item())
                metrics["loss_empty"] = float(prop_empty.detach().item())
            if self.__dict__.get("_emit_gen9_zero_metrics", False):
                for _gk in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
                    metrics[_gk] = 0.0
            return total_loss, metrics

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
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with self._ckpt_py_scalar_guard():
            return self._forward_impl(
                mask_logits,
                target_masks,
                occ_logits=occ_logits,
                valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask,
                sample_weights=sample_weights,
                aux_mask_logits=aux_mask_logits,
                corr_aux_dict=corr_aux_dict,
                corr_aux_weight=corr_aux_weight,
                point_logits=point_logits,
                point_coords=point_coords,
                point_valid=point_valid,
                pointrend_weight=pointrend_weight,
                return_metrics=return_metrics,
            )

    def _forward_impl(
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
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if (self.loss_version != "v2") or (not mask_logits.is_cuda):
            if self.__dict__.get("_sticky_enable_gates", False) or torch.compiler.is_compiling():
                return self._forward_sticky_ref(
                    mask_logits, target_masks,
                    occ_logits=occ_logits, valid_frame_mask=valid_frame_mask,
                    ignore_pixel_mask=ignore_pixel_mask, sample_weights=sample_weights,
                    aux_mask_logits=aux_mask_logits, corr_aux_dict=corr_aux_dict,
                    corr_aux_weight=corr_aux_weight, point_logits=point_logits,
                    point_coords=point_coords, point_valid=point_valid,
                    pointrend_weight=pointrend_weight, return_metrics=return_metrics,
                )
            from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _sanitize_vosloss_scalar_cache

            _sanitize_vosloss_scalar_cache(self)
            loss, metrics = super().forward(
                mask_logits, target_masks,
                occ_logits=occ_logits, valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask, sample_weights=sample_weights,
                aux_mask_logits=aux_mask_logits, corr_aux_dict=corr_aux_dict,
                corr_aux_weight=corr_aux_weight, point_logits=point_logits,
                point_coords=point_coords, point_valid=point_valid,
                pointrend_weight=pointrend_weight, return_metrics=return_metrics,
            )
            if return_metrics and self.__dict__.get("_emit_gen9_zero_metrics", False):
                for _gk in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
                    metrics.setdefault(_gk, 0.0)
            return loss, metrics

        self._ensure_buffers_device(mask_logits.device)

        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits_in = mask_logits.unsqueeze(2) if mask_logits.ndim == 4 else mask_logits
            targets_in = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks
            if logits_in.shape != targets_in.shape:
                if logits_in.shape[:3] == targets_in.shape[:3]:
                    bsz_r, t_r, c_r = logits_in.shape[:3]
                    logits_in = F.interpolate(
                        logits_in.float().reshape(bsz_r * t_r, c_r, logits_in.shape[-2], logits_in.shape[-1]),
                        size=(targets_in.shape[-2], targets_in.shape[-1]),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(targets_in.shape)
                else:
                    raise ValueError(
                        f"mask_logits shape {logits_in.shape} incompatible with target_masks {targets_in.shape}"
                    )

            bsz, t_len, _, h, w = logits_in.shape
            device = logits_in.device

            vf = (
                torch.ones((bsz, t_len), dtype=torch.float32, device=device)
                if valid_frame_mask is None
                else valid_frame_mask.to(device=device, dtype=torch.float32)
            )
            if ignore_pixel_mask is None:
                ign_full = None
                pv = None
            else:
                ign = ignore_pixel_mask.to(device=device, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign.clamp(0.0, 1.0)
                pv = (1.0 - ign_full) * vf.view(bsz, t_len, 1, 1, 1)

            sw = (
                torch.ones((bsz,), dtype=torch.float32, device=device)
                if sample_weights is None
                else sample_weights.to(device=device, dtype=torch.float32)
            )

            zero = logits_in.sum(dtype=torch.float32) * 0.0
            logits_prop = logits_in[:, 1:]
            targets_prop = targets_in[:, 1:]
            pv_prop = None if pv is None else pv[:, 1:]
            pv_t0 = None if pv is None else pv[:, :1]

            occ_sub: torch.Tensor | None = None
            if occ_logits is not None and t_len > 1:
                occ_l = occ_logits.float()
                occ_sub = occ_l[:, 1:, 0] if occ_l.ndim == 3 else occ_l[:, 1:]

            need_joint_empty = (occ_sub is not None) and self._en_joint_empty_weight and (t_len > 1)

            if t_len > 1:
                (
                    prop_bf,
                    prop_lovasz,
                    prop_dice,
                    prop_empty,
                    prop_total,
                    prop_bd_tversky,
                    top_z,
                    top_z_idxv,
                    gt_vis_prop,
                    scale_w_prop,
                    fw_prop,
                    emp_fw_prop,
                ) = self._fused_mask_loss_v2_impl(
                    logits_prop,
                    targets_prop,
                    pv_prop,
                    vf[:, 1:],
                    sw,
                    is_soft_targets=False,
                    lightweight=False,
                    need_topz_for_joint=need_joint_empty,
                )
            else:
                prop_bf = prop_lovasz = prop_dice = prop_empty = prop_total = prop_bd_tversky = zero
                top_z = top_z_idxv = None
                gt_vis_prop = scale_w_prop = fw_prop = emp_fw_prop = None

            total_loss = prop_total

            # t = 0 prompt reconstruction via ultra-lean 2-launch lightweight kernel!
            if bool(self.__dict__.get("_en_prompt_recon_weight", self.prompt_recon_weight > 0.0)):
                recon_loss = self._lightweight_mask_loss_v2(
                    logits_in[:, :1],
                    targets_in[:, :1],
                    pv_t0,
                    vf[:, :1],
                    sw,
                    is_soft_targets=False,
                )
                total_loss = total_loss + self.prompt_recon_weight * recon_loss
            else:
                recon_loss = zero

            # Occlusion classification loss
            if occ_sub is not None and bool(self.__dict__.get("_en_occ_weight", self.occ_weight > 0.0)) and t_len > 1:
                assert gt_vis_prop is not None
                if self._en_occ_pos_weight_ne1:
                    occ_bce = F.binary_cross_entropy_with_logits(
                        occ_sub, gt_vis_prop, reduction="none", pos_weight=self._get_buf("occ_pos_weight", device)
                    )
                else:
                    occ_bce = F.binary_cross_entropy_with_logits(occ_sub, gt_vis_prop, reduction="none")
                if self._en_occ_focal_gamma:
                    occ_p = torch.sigmoid(occ_sub)
                    occ_pt = occ_p * gt_vis_prop + (1.0 - occ_p) * (1.0 - gt_vis_prop)
                    occ_bce = ((1.0 - occ_pt).clamp(min=0.0) ** self._get_buf("occ_focal_gamma", device)) * occ_bce
                fw_occ = vf[:, 1:] * sw.view(bsz, 1)
                fw_occ_raw = fw_occ.sum()
                occ_loss = (occ_bce * fw_occ).sum() / fw_occ_raw.clamp(min=1.0) * (fw_occ_raw > 0.0).float()
                total_loss = total_loss + self.occ_weight * occ_loss
            else:
                occ_loss = zero

            # P0-K1a: Bit-exact `joint_empty` reusing `top_z [N_frames, k_emp]` (256x faster!)
            if need_joint_empty:
                assert occ_sub is not None and top_z is not None and top_z_idxv is not None
                assert fw_prop is not None and emp_fw_prop is not None
                fw_je_sum = fw_prop.sum().clamp(min=1.0)
                any_emp_je = (emp_fw_prop.sum() > 0.0).float()
                top_z_vld = ((top_z_idxv & 0x40000000) != 0).float() if pv_prop is not None else None
                joint_empty_loss = compute_joint_empty_from_top_z(
                    top_z,
                    top_z_vld,
                    occ_sub,
                    emp_fw_prop,
                    fw_je_sum,
                    any_emp_je,
                    margin=self.empty_max_logit_margin,
                )
                total_loss = total_loss + self._get_buf("joint_empty_weight", device) * joint_empty_loss
            else:
                joint_empty_loss = zero

            # Multi-scale / deep auxiliary heads via ultra-lean lightweight kernel!
            aux_loss_total = zero
            if aux_mask_logits and self._en_aux_weight and t_len > 1:
                n_aux = len(aux_mask_logits)
                ign_prop = None if ign_full is None else ign_full[:, 1:].contiguous()
                targets_prop_f32: torch.Tensor | None = None
                for aux in aux_mask_logits:
                    aux_in = aux.unsqueeze(2) if aux.ndim == 4 else aux
                    aux_prop = aux_in[:, 1:]
                    ha, wa = aux_prop.shape[-2], aux_prop.shape[-1]
                    if self.aux_native_res and (ha, wa) != (h, w):
                        if targets_prop_f32 is None:
                            targets_prop_f32 = targets_prop.float().contiguous()
                        t_aux, ign_aux = self._downsample_for_aux(targets_prop_f32, ign_prop, ha, wa)
                        pv_aux = (
                            None
                            if ign_aux is None
                            else (1.0 - ign_aux) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                        )
                        a_loss = self._lightweight_mask_loss_v2(
                            aux_prop,
                            t_aux,
                            pv_aux,
                            vf[:, 1:],
                            sw,
                            gt_vis_override=gt_vis_prop,
                            scale_w_override=scale_w_prop,
                            is_soft_targets=True,
                        )
                    else:
                        if (ha, wa) != (h, w):
                            b_a, t_a, c_a = aux_prop.shape[:3]
                            aux_prop = F.interpolate(
                                aux_prop.float().reshape(b_a * t_a, c_a, ha, wa),
                                size=(h, w),
                                mode="bilinear",
                                align_corners=False,
                            ).reshape(b_a, t_a, c_a, h, w)
                        a_loss = self._fused_mask_loss_v2_impl(
                            aux_prop,
                            targets_prop,
                            pv_prop,
                            vf[:, 1:],
                            sw,
                            gt_vis_override=gt_vis_prop,
                            scale_w_override=scale_w_prop,
                            is_soft_targets=False,
                            lightweight=False,
                            need_topz_for_joint=False,
                        )[4]
                    aux_loss_total = aux_loss_total + (a_loss / float(n_aux))
                total_loss = total_loss + self._get_buf("aux_weight", device) * aux_loss_total

            # Bidirectional cost-volume auxiliary supervision
            sticky_gates = bool(self.__dict__.get("_sticky_enable_gates", False))
            if sticky_gates and corr_aux_weight is not None and float(corr_aux_weight) > 0.0 and not torch.compiler.is_compiling():
                object.__setattr__(self, "_en_corr_aux_weight", True)
            use_corr = bool(corr_aux_dict) and (t_len > 1) and (
                (self._en_corr_aux_weight or (corr_aux_weight is not None and float(corr_aux_weight) > 0.0))
                if sticky_gates
                else (
                    (corr_aux_weight is not None and float(corr_aux_weight) > 0.0)
                    or (corr_aux_weight is None and self._en_corr_aux_weight)
                )
            )
            if use_corr:
                assert corr_aux_dict is not None
                corr_aux_loss = compute_corr_aux_loss(
                    corr_aux_dict,
                    targets_in.float(),
                    gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    sample_weights=sw,
                    dice_eps=self.dice_eps,
                )
                eff_cw = (
                    torch.tensor(float(max(0.0, corr_aux_weight)), dtype=torch.float32, device=device)
                    if corr_aux_weight is not None
                    else self._get_buf("corr_aux_weight", device)
                )
                total_loss = total_loss + eff_cw * corr_aux_loss
            else:
                corr_aux_loss = zero

            # Post-decoder PointRend supervision
            if sticky_gates and pointrend_weight is not None and float(pointrend_weight) > 0.0 and not torch.compiler.is_compiling():
                object.__setattr__(self, "_en_pointrend_weight", True)
            use_pr = (point_logits is not None) and (point_coords is not None) and (t_len > 1) and (
                (self._en_pointrend_weight or (pointrend_weight is not None and float(pointrend_weight) > 0.0))
                if sticky_gates
                else (
                    (pointrend_weight is not None and float(pointrend_weight) > 0.0)
                    or (pointrend_weight is None and self._en_pointrend_weight)
                )
            )
            if use_pr:
                assert point_logits is not None and point_coords is not None
                pointrend_loss = compute_pointrend_loss(
                    point_logits,
                    point_coords,
                    targets_in.float(),
                    gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    ignore_pixel_mask=ign_full,
                    point_valid=point_valid,
                    sample_weights=sw,
                )
                eff_pw = (
                    torch.tensor(float(max(0.0, pointrend_weight)), dtype=torch.float32, device=device)
                    if pointrend_weight is not None
                    else self._get_buf("pointrend_weight", device)
                )
                total_loss = total_loss + eff_pw * pointrend_loss
            else:
                pointrend_loss = zero

            if not return_metrics:
                return total_loss, {}

            if torch.compiler.is_compiling():
                z0_s = zero.detach()
                metrics_s: dict[str, Any] = {
                    "loss_total": total_loss.detach(),
                    "loss_bce_focal": prop_bf.detach(),
                    "loss_dice": prop_dice.detach(),
                    "loss_occ": occ_loss.detach(),
                    "loss_joint_empty": joint_empty_loss.detach(),
                    "loss_recon": recon_loss.detach(),
                    "loss_aux": aux_loss_total.detach(),
                    "loss_corr_aux": corr_aux_loss.detach(),
                    "loss_pointrend": pointrend_loss.detach(),
                    "loss_pass1_s4": z0_s,
                    "loss_unc": z0_s,
                    "loss_distractor": z0_s,
                }
                if self.loss_version == "v2":
                    metrics_s["loss_ohem_bce"] = prop_bf.detach()
                    metrics_s["loss_lovasz"] = prop_lovasz.detach()
                    metrics_s["loss_tversky"] = prop_dice.detach()
                    metrics_s["loss_bd_tversky"] = prop_bd_tversky.detach()
                    metrics_s["loss_empty"] = prop_empty.detach()
                if self.__dict__.get("_emit_gen9_zero_metrics", False):
                    for _gk in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
                        metrics_s[_gk] = z0_s
                return total_loss, metrics_s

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
                "loss_ohem_bce": float(prop_bf.detach().item()),
                "loss_lovasz": float(prop_lovasz.detach().item()),
                "loss_tversky": float(prop_dice.detach().item()),
                "loss_bd_tversky": float(prop_bd_tversky.detach().item()),
                "loss_empty": float(prop_empty.detach().item()),
                # Key parity with upstream `VOSLoss` (6c29c46+): fail-closed disabled here, so exactly 0.0.
                "loss_pass1_s4": 0.0,
                "loss_unc": 0.0,
                "loss_distractor": 0.0,
            }
            if self.__dict__.get("_emit_gen9_zero_metrics", False):
                for _gk in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
                    metrics[_gk] = 0.0
            return total_loss, metrics


_FV2_UNSUPPORTED_TERMS: tuple[str, ...] = ("unc_weight", "pass1_aux_weight", "distractor_loss_weight")
_FV2_GEN9_TERMS: tuple[str, ...] = (
    "proto_loss_weight", "flicker_loss_weight", "flicker_mask_weight", "flicker_occ_weight", "occ_brier_weight",
)


def _fv2_reject_term(name: str, weight: Any) -> None:
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _positive_scalar

    if _positive_scalar(weight):
        raise NotImplementedError(
            f"FusedVOSLossV2 does not implement upstream VOSLoss `{name}` (got {weight!r}); train_vos would "
            "silently drop it (signature-gated kwargs). Use the upstream VOSLoss / Q4 criterion for this run."
        )


_NATIVE_TO_FV2_EN: tuple[tuple[str, str], ...] = (
    ("_enable_focal", "_en_focal_weight"),
    ("_enable_boundary", "_en_boundary_weight"),
    ("_enable_ohem_ls", "_en_ohem_label_smoothing"),
    ("_enable_ohem_pw", "_en_ohem_pos_weight_ne1"),
    ("_enable_scale_area", "_en_scale_area_beta"),
    ("_enable_bd_tversky", "_en_boundary_tversky_weight"),
    ("_enable_empty", "_en_empty_max_logit_weight"),
    ("_enable_lovasz", "_en_lovasz_weight"),
    ("_enable_joint_empty", "_en_joint_empty_weight"),
    ("_enable_aux", "_en_aux_weight"),
    ("_enable_corr_aux", "_en_corr_aux_weight"),
    ("_enable_pointrend", "_en_pointrend_weight"),
    ("_enable_occ_pw", "_en_occ_pos_weight_ne1"),
    ("_enable_occ_focal", "_en_occ_focal_gamma"),
    ("_enable_ohem", "_en_ohem_weight"),
    ("_enable_tversky", "_en_tversky_weight"),
    ("_enable_prompt_recon", "_en_prompt_recon_weight"),
    ("_enable_occ", "_en_occ_weight"),
)


def sync_fused_v2_enable_gates(out: FusedVOSLossV2, src: Any) -> None:
    """Propagate native `CompilableVOSLoss` / `VOSLossQ4` / `FusedVOSLossV2` gates & metric flags (#1576/#1620/#1621)."""
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
        _effective_base_gate,
        _iter_criterion_chain,
        _own_attr,
    )

    any_native_gate = any(_own_attr(_c, "_sticky_enable_gates", False) is True for _c in _iter_criterion_chain(src))
    for src_flag, dst_flag in _NATIVE_TO_FV2_EN:
        gv = _effective_base_gate(src, src_flag)
        if isinstance(gv, bool):
            any_native_gate = True
            object.__setattr__(out, dst_flag, gv)
    if any_native_gate:
        object.__setattr__(out, "_sticky_enable_gates", True)
    hw_vals = [float(out.__dict__.get("_sticky_ohem_max_frac", 0.35))]
    for _c in _iter_criterion_chain(src):
        for _hk in ("_ohem_max_frac", "_sticky_ohem_max_frac"):
            _hv = _own_attr(_c, _hk, None)
            if isinstance(_hv, (int, float)) and not isinstance(_hv, bool):
                hw_vals.append(float(_hv))
    object.__setattr__(out, "_sticky_ohem_max_frac", float(min(1.0, max(hw_vals))))
    emit_g9 = any(
        (_own_attr(_c, "_emit_gen9_zero_metrics", False) is True)
        or (isinstance(_own_attr(_c, "_py_scalars", None), dict) and "proto_loss_weight" in _own_attr(_c, "_py_scalars"))
        for _c in _iter_criterion_chain(src)
    )
    if emit_g9:
        object.__setattr__(out, "_emit_gen9_zero_metrics", True)


def patch_vos_loss_v2(
    criterion: VOSLoss,
    *,
    lovasz_mode: str = "hist_exact",
    device: torch.device | str | None = None,
) -> FusedVOSLossV2:
    """Convert an existing `VOSLoss` instance into a drop-in `FusedVOSLossV2`."""
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
        _effective_base_scalar,
        gated_effective_base_scalar,
        reject_gen9_extra_loss_terms,
        reject_multi_obj_criterion,
        reject_unimplemented_loss_terms,
        unwrap_transparent_criterion,
    )

    reject_multi_obj_criterion(criterion, "patch_vos_loss_v2")
    reject_gen9_extra_loss_terms(criterion, "patch_vos_loss_v2")
    reject_unimplemented_loss_terms(criterion, _FV2_UNSUPPORTED_TERMS, "patch_vos_loss_v2")
    if isinstance(criterion, FusedVOSLossV2):
        criterion.lovasz_mode = str(lovasz_mode)
        if device is not None:
            criterion._ensure_buffers_device(torch.device(device))
        return criterion

    owner = unwrap_transparent_criterion(criterion)
    eff_dev = device
    if eff_dev is None:
        buf = getattr(owner, "_buf_aux_weight", None)
        if isinstance(buf, torch.Tensor):
            eff_dev = buf.device
    _gs = lambda n, d=0.0: gated_effective_base_scalar(criterion, n, d)  # noqa: E731

    def _rs(n: str, d: float = 0.0) -> float:
        rv = _effective_base_scalar(criterion, n)
        return float(rv) if rv is not None else float(getattr(owner, n, d))

    out = FusedVOSLossV2(
        loss_version=owner.loss_version,
        bce_weight=_rs("bce_weight"),
        focal_weight=_rs("focal_weight"),
        focal_gamma=_rs("focal_gamma"),
        focal_alpha=_rs("focal_alpha"),
        dice_weight=_rs("dice_weight"),
        boundary_weight=_rs("boundary_weight"),
        boundary_radius=owner.boundary_radius,
        occ_weight=_gs("occ_weight"),
        prompt_recon_weight=_gs("prompt_recon_weight"),
        aux_weight=_rs("aux_weight"),
        dice_eps=_rs("dice_eps"),
        ohem_weight=_gs("ohem_weight"),
        ohem_top_frac=_rs("ohem_top_frac"),
        ohem_min_pixels=owner.ohem_min_pixels,
        ohem_pos_weight=_rs("ohem_pos_weight", 1.0),
        ohem_label_smoothing=_rs("ohem_label_smoothing"),
        lovasz_weight=_rs("lovasz_weight"),
        lovasz_num_points=owner.lovasz_num_points,
        lovasz_error_ordered=owner.lovasz_error_ordered,
        tversky_weight=_gs("tversky_weight"),
        tversky_alpha=_rs("tversky_alpha"),
        tversky_beta=_rs("tversky_beta"),
        boundary_tversky_weight=_rs("boundary_tversky_weight"),
        corr_aux_weight=_rs("corr_aux_weight"),
        empty_max_logit_weight=_rs("empty_max_logit_weight"),
        empty_max_logit_margin=_rs("empty_max_logit_margin"),
        empty_topk_pixels=owner.empty_topk_pixels,
        scale_area_beta=_rs("scale_area_beta"),
        scale_area_ref=_rs("scale_area_ref"),
        scale_area_min=_rs("scale_area_min"),
        scale_area_max=_rs("scale_area_max"),
        occ_pos_weight=_rs("occ_pos_weight", 1.0),
        occ_focal_gamma=_rs("occ_focal_gamma"),
        joint_empty_weight=_rs("joint_empty_weight"),
        pointrend_weight=_rs("pointrend_weight"),
        aux_native_res=owner.aux_native_res,
        lovasz_mode=lovasz_mode,
        device=eff_dev,
    )
    sync_fused_v2_enable_gates(out, criterion)
    return out


__all__ = [
    "FusedVOSLossV2",
    "compute_joint_empty_from_top_z",
    "lovasz_tile_stratified_sample",
    "patch_vos_loss_v2",
]
