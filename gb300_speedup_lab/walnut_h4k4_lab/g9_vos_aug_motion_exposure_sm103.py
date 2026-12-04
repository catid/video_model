"""Task G9-B #2: cleanroom sm_103a Triton fused Directional Motion-Blur + Smooth Exposure-Ramp VOS augmentation.

Designed to splice directly into Walnut's `second_opt/vos/vos_aug_triton.py` (Stage 1B, right after the
`_post_blur_kernel` / `_post_blur_copyback_kernel` pair) and to work standalone on any normalized frame tensor.

Frame layout & addressing (mirrors `vos_aug_triton.py`):
  * frames: `[B, T, 3, H, W]` or `[B*T, 3, H, W]`, BF16 or FP32, normalized (`rgb_norm in {'imagenet', 'minus1_1'}`),
    unit stride on `W` (any `B` / `T` / `C` / `H` strides; e.g. `vos_aug` `frames_out` or a strided slice).
  * flags: `[B, T]` int32 per-frame bit flags addressed FLAT as `flags_ptr + (b * T + t)` (the exact `vos_aug`
    convention for `sc.flags[:B, :T]`, so the vos_aug `flags` tensor itself can be passed). This module owns two new
    bits next to `FLAG_AA_DOWNSCALE = 1 << 12`:
        G9_FLAG_MOTION_BLUR = 1 << 13,  G9_FLAG_EXPOSURE = 1 << 14
    and reads `FLAG_REFLECT_PAD = 1 << 1` (same meaning as in vos_aug: reflect instead of border-clamp sampling).
  * meta: `[B, T, G9_ME_STRIDE=8]` FP32 per-frame record, addressed flat as `meta_ptr + (b * T + t) * 8`:
        [0] cos(theta)  [1] sin(theta)  [2] n_taps L (integer-valued, clamped to [1, 64])  [3] tap step (px)
        [4] gain(t)     [5] gamma(t)    [6] offset(t)                                    [7] reserved (0)
    (caller-written records: finite values, gamma > 0, |(L-1)/2 * step| < 2^20 px so tap offsets fit int32.)
    `g9_plan_motion_exposure` (one tiny GPU program per clip, 0 host syncs) fills it from per-clip uniforms and
    evaluates the smooth temporal exposure ramp; callers can also write arbitrary per-frame records themselves.

Semantics (pure-torch FP32 reference `g9_motion_exposure_reference` is the spec):
  1. de-normalize to linear [0, 1] pixel space: `lin = x * std + mean` (per channel; minus1_1: std = mean = 0.5).
  2. motion blur (frame active iff `flags & G9_FLAG_MOTION_BLUR` and `L >= 2`; `L == 1` is an exact no-op):
         o_k = (k - (L - 1) / 2) * step,  k = 0..L-1          (taps centred on the pixel, uniform weights 1/L)
         ix_k = x + o_k * cos(theta),  iy_k = y + o_k * sin(theta)   (pixel-centre coordinates, centres at integers)
         blur = (sum_k bilinear(lin, ix_k, iy_k)) * (1 / L)
     Border mode: replicate / border-clamp (== `F.grid_sample(padding_mode='border', align_corners=False)` ==
     vos_aug `_sample_rgb_bilinear_dev(pad_mode=0)`), or reflect when `flags & FLAG_REFLECT_PAD` (== grid_sample
     `'reflection'` == vos_aug `pad_mode=2` / `_reflect_coord_dev`). The blur only ever samples inside the output
     frame, so vos_aug's `FLAG_OOB_MEAN_PAD` needs no special case (a zoom-out mean pad is already frame content).
     Evaluation form (kernel == reference, bit for bit): the per-tap sub-pixel offset is the same for every pixel, so
     each tap is `w00*I[y+dy, x+dx] + w01*I[.., x+dx+1] + w10*I[y+dy+1, ..] + w11*I[.., ..]` with 4 scalar weights
     from `frac(o*cos), frac(o*sin)` and integer-index padding (border = index clamp; reflect = symmetric index
     reflection, period 2n) -- identical in exact arithmetic to clamping / reflecting the continuous coordinate as
     grid_sample does. The taps are averaged on the normalized values and de-normalized once afterwards: the blur
     weights sum to 1 and de-normalization is a per-channel affine map, so this equals blurring `lin` exactly in
     real arithmetic (verified against F.grid_sample on `lin` in FP64 by the test runner).
  3. exposure (frame active iff `flags & G9_FLAG_EXPOSURE`):  `y = clamp(gain * clamp(v, 0, 1) ** gamma + offset, 0, 1)`
     with the per-frame (gain, gamma, offset) of the smooth ramp
         s(t) = u^2 (3 - 2u),  u = t / max(T - 1, 1),   p(t) = p0 + (p1 - p0) * s(t)   for p in {gain, gamma, offset}.
  4. re-normalize: `out = (y - mean) * (1 / std)`  (the exact vos_aug `(r - _C_MEAN) * _C_INV_STD` form).
  Frames with neither op active are never read or written (bit-identical, ~0 cost: one flag load per program).

Exactness: every kernel is compiled with `enable_fp_fusion=False` (no mul+add -> FMA contraction), IEEE `div_rn`,
and libdevice `pow` / `cos` / `sin` / `exp`, evaluated in the same operation order as the torch reference, so FP32
outputs are expected bit-identical to the reference (gate: max |diff| <= 2 FP32 ULP of |ref|, measured 0 in the
test runner); BF16 outputs are the RNE rounding of the FP32 value (gate: within 1 BF16 ULP of `ref.to(bf16)`).

Execution: in-place on `frames`, 0 host syncs, CUDA-graph safe.
  * `_g9_me_blur_kernel` (grid `(<=64 tile progs, B*T)`): blurred frames (+ optional exposure) -> scratch `tmp`
    (vos_aug's `sc.blur_tmp` can be reused; blur reads neighbours, so it cannot run in place).
  * `_g9_me_pointwise_kernel` (low-register, bandwidth-bound): blurred frames are copied back from `tmp`,
    exposure-only frames are updated in place.
All kernels: 0 B spills (-O3 and -O3 -lineinfo --regAllocOptLevel=2), 0 B SMEM, no CTA barriers.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as _libdevice

__all__ = [
    "G9_FLAG_MOTION_BLUR", "G9_FLAG_EXPOSURE", "G9_FLAG_REFLECT_PAD", "G9_ME_STRIDE", "G9_ME_MAX_TAPS",
    "G9_N_RAND", "NORM_IDS", "g9_plan_motion_exposure", "g9_plan_motion_exposure_reference",
    "g9_motion_exposure_", "g9_motion_exposure_reference", "g9_launch_motion_exposure",
    "inspect_g9_spills_and_smem",
]

# ----------------------------------------------------------------------------- constants (host + constexpr mirrors)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MINUS1_1_MEAN = (0.5, 0.5, 0.5)
MINUS1_1_STD = (0.5, 0.5, 0.5)
NORM_IDS = {"imagenet": 0, "minus1_1": 1}

G9_FLAG_REFLECT_PAD = 1 << 1   # == vos_aug FLAG_REFLECT_PAD (read only)
G9_FLAG_MOTION_BLUR = 1 << 13  # first free bits after vos_aug FLAG_AA_DOWNSCALE = 1 << 12
G9_FLAG_EXPOSURE = 1 << 14
G9_ME_STRIDE = 8
G9_ME_MAX_TAPS = 64
G9_N_RAND = 12  # per-clip uniforms consumed by the planner

_C_IN_MEAN_R = tl.constexpr(IMAGENET_MEAN[0])
_C_IN_MEAN_G = tl.constexpr(IMAGENET_MEAN[1])
_C_IN_MEAN_B = tl.constexpr(IMAGENET_MEAN[2])
_C_IN_STD_R = tl.constexpr(IMAGENET_STD[0])
_C_IN_STD_G = tl.constexpr(IMAGENET_STD[1])
_C_IN_STD_B = tl.constexpr(IMAGENET_STD[2])
_C_IN_INV_STD_R = tl.constexpr(1.0 / IMAGENET_STD[0])
_C_IN_INV_STD_G = tl.constexpr(1.0 / IMAGENET_STD[1])
_C_IN_INV_STD_B = tl.constexpr(1.0 / IMAGENET_STD[2])

_C_G9_FLAG_REFLECT_PAD = tl.constexpr(G9_FLAG_REFLECT_PAD)
_C_G9_FLAG_MOTION_BLUR = tl.constexpr(G9_FLAG_MOTION_BLUR)
_C_G9_FLAG_EXPOSURE = tl.constexpr(G9_FLAG_EXPOSURE)
_C_G9_KEEP_MASK = tl.constexpr(~(G9_FLAG_MOTION_BLUR | G9_FLAG_EXPOSURE))
_C_G9_ME_STRIDE = tl.constexpr(G9_ME_STRIDE)
_C_G9_ME_MAX_TAPS = tl.constexpr(G9_ME_MAX_TAPS)
_C_G9_N_RAND = tl.constexpr(G9_N_RAND)
_C_G9_PI = tl.constexpr(math.pi)

_LAUNCH_OPTS = {"enable_fp_fusion": False}


def _norm_consts(rgb_norm: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if rgb_norm not in NORM_IDS:
        raise ValueError(f"Unsupported rgb_norm={rgb_norm!r}; choose 'imagenet' or 'minus1_1'")
    return (IMAGENET_MEAN, IMAGENET_STD) if rgb_norm == "imagenet" else (MINUS1_1_MEAN, MINUS1_1_STD)


# ----------------------------------------------------------------------------- device helpers


@triton.jit
def _g9_ch_consts(C: tl.constexpr, NORM: tl.constexpr):
    """(std, mean, inv_std) for channel C (constexpr-folded)."""
    if NORM == 0:
        std = _C_IN_STD_R if C == 0 else (_C_IN_STD_G if C == 1 else _C_IN_STD_B)
        mean = _C_IN_MEAN_R if C == 0 else (_C_IN_MEAN_G if C == 1 else _C_IN_MEAN_B)
        inv = _C_IN_INV_STD_R if C == 0 else (_C_IN_INV_STD_G if C == 1 else _C_IN_INV_STD_B)
    else:
        std = 0.5
        mean = 0.5
        inv = 2.0
    return std, mean, inv


@triton.jit
def _g9_denorm(v, C: tl.constexpr, NORM: tl.constexpr):
    std, mean, inv = _g9_ch_consts(C, NORM)
    return v * std + mean


@triton.jit
def _g9_renorm(v, C: tl.constexpr, NORM: tl.constexpr):
    std, mean, inv = _g9_ch_consts(C, NORM)
    return (v - mean) * inv


@triton.jit
def _g9_exposure(v, gain, gamma, off):
    xc = tl.minimum(tl.maximum(v, 0.0), 1.0)
    p = _libdevice.pow(xc, gamma)
    return tl.minimum(tl.maximum(gain * p + off, 0.0), 1.0)


@triton.jit
def _g9_pad_idx(i, n, refl):
    """Integer sample index -> in-bounds index. Border: clamp to [0, n-1]. Reflect: symmetric (edge-duplicating,
    period 2n) reflection, which is exactly grid_sample(align_corners=False) 'reflection' for bilinear taps."""
    if refl:
        p2 = 2 * n
        m = i % p2
        m = tl.where(m < 0, m + p2, m)
        i = tl.where(m >= n, p2 - 1 - m, m)
    else:
        i = tl.minimum(tl.maximum(i, 0), n - 1)
    return i


@triton.jit
def _g9_tap3(src, xo, yo, o, cth, sth, H, W, s_c, s_h, refl):
    """One blur tap in NORMALIZED space: bilinear sample at (x + o*cos, y + o*sin) for the whole tile.

    The sub-pixel offset (o*cos, o*sin) is identical for every pixel, so the bilinear weights are 4 per-tap scalars
    and the sample indices are a per-tap integer shift: padded column indices are computed on the [1, BW] row
    vector and padded row offsets on the [BH, 1] column vector (no per-pixel coordinate math).
    """
    ox = o * cth
    oy = o * sth
    fx = tl.floor(ox)
    fy = tl.floor(oy)
    wx = ox - fx
    wy = oy - fy
    dx = fx.to(tl.int32)
    dy = fy.to(tl.int32)
    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx
    cx0 = _g9_pad_idx(xo + dx, W, refl)
    cx1 = _g9_pad_idx(xo + (dx + 1), W, refl)
    ry0 = _g9_pad_idx(yo + dy, H, refl) * s_h
    ry1 = _g9_pad_idx(yo + (dy + 1), H, refl) * s_h
    o00 = ry0 + cx0
    o01 = ry0 + cx1
    o10 = ry1 + cx0
    o11 = ry1 + cx1
    r = (w00 * tl.load(src + o00).to(tl.float32) + w01 * tl.load(src + o01).to(tl.float32)
         + w10 * tl.load(src + o10).to(tl.float32) + w11 * tl.load(src + o11).to(tl.float32))
    src_g = src + s_c
    g = (w00 * tl.load(src_g + o00).to(tl.float32) + w01 * tl.load(src_g + o01).to(tl.float32)
         + w10 * tl.load(src_g + o10).to(tl.float32) + w11 * tl.load(src_g + o11).to(tl.float32))
    src_b = src_g + s_c
    bl = (w00 * tl.load(src_b + o00).to(tl.float32) + w01 * tl.load(src_b + o01).to(tl.float32)
          + w10 * tl.load(src_b + o10).to(tl.float32) + w11 * tl.load(src_b + o11).to(tl.float32))
    return r, g, bl


@triton.jit
def _g9_store3(dst, offs, mask, r, g, bl, s_c, NORM: tl.constexpr, OUT_IS_BF16: tl.constexpr):
    nr = _g9_renorm(r, 0, NORM)
    ng = _g9_renorm(g, 1, NORM)
    nb = _g9_renorm(bl, 2, NORM)
    if OUT_IS_BF16:
        tl.store(dst + offs, nr.to(tl.bfloat16), mask=mask)
        tl.store(dst + s_c + offs, ng.to(tl.bfloat16), mask=mask)
        tl.store(dst + 2 * s_c + offs, nb.to(tl.bfloat16), mask=mask)
    else:
        tl.store(dst + offs, nr, mask=mask)
        tl.store(dst + s_c + offs, ng, mask=mask)
        tl.store(dst + 2 * s_c + offs, nb, mask=mask)


# ----------------------------------------------------------------------------- kernels


@triton.jit(do_not_specialize=["B", "T", "l_min", "l_max"])
def _g9_me_plan_kernel(
    rand_ptr,      # [B, G9_N_RAND] fp32 uniforms in [0, 1)
    flags_ptr,     # [B, T] int32 (flat b*T+t; G9 bits are overwritten, other bits preserved)
    meta_ptr,      # [B, T, G9_ME_STRIDE] fp32 (flat)
    B, T,
    p_blur, p_expo,
    l_min, l_max, l_span_f,
    step,
    lg_lo, lg_span, lgm_lo, lgm_span, off_lo, off_span,
    tm1_f,
):
    """Per-clip zero-sync planner: blur direction / taps + smooth (smoothstep) exposure ramp -> per-frame records."""
    b = tl.program_id(0)
    if b >= B:
        return
    rp = rand_ptr + b * _C_G9_N_RAND
    do_blur = tl.load(rp + 0) < p_blur
    theta = tl.load(rp + 1) * _C_G9_PI
    cth = _libdevice.cos(theta)
    sth = _libdevice.sin(theta)
    nt = tl.minimum(l_min + tl.floor(tl.load(rp + 2) * l_span_f).to(tl.int32), l_max)
    nt_f = nt.to(tl.float32)
    do_expo = tl.load(rp + 3) < p_expo
    g0 = _libdevice.exp(lg_lo + lg_span * tl.load(rp + 4))
    g1 = _libdevice.exp(lg_lo + lg_span * tl.load(rp + 5))
    gm0 = _libdevice.exp(lgm_lo + lgm_span * tl.load(rp + 6))
    gm1 = _libdevice.exp(lgm_lo + lgm_span * tl.load(rp + 7))
    o0 = off_lo + off_span * tl.load(rp + 8)
    o1 = off_lo + off_span * tl.load(rp + 9)
    bits = tl.where(do_blur, _C_G9_FLAG_MOTION_BLUR, 0) | tl.where(do_expo, _C_G9_FLAG_EXPOSURE, 0)
    for t in range(0, T):
        u = tl.math.div_rn(t.to(tl.float32), tm1_f)
        sm = u * u * (3.0 - 2.0 * u)
        mp = meta_ptr + (b * T + t) * _C_G9_ME_STRIDE
        tl.store(mp + 0, cth)
        tl.store(mp + 1, sth)
        tl.store(mp + 2, nt_f)
        tl.store(mp + 3, step)
        tl.store(mp + 4, g0 + (g1 - g0) * sm)
        tl.store(mp + 5, gm0 + (gm1 - gm0) * sm)
        tl.store(mp + 6, o0 + (o1 - o0) * sm)
        tl.store(mp + 7, 0.0)
        fl = tl.load(flags_ptr + b * T + t)
        tl.store(flags_ptr + b * T + t, (fl & _C_G9_KEEP_MASK) | bits)


_G9_NO_SPEC = ["T", "H", "W", "fr_sb", "fr_st", "fr_sc", "fr_sh", "tm_sb", "tm_st", "tm_sc", "tm_sh"]


@triton.jit
def _g9_al(x, VEC: tl.constexpr):
    """`x` rounded down to a multiple of VEC (identity: the host guarantees divisibility whenever VEC > 1). This
    hands Triton's axis analysis an exact divisibility fact for the UNspecialized dims / strides, so every load and
    store of a kernel gets the same vector width -> one blocked layout, no convert_layout / SMEM / bar.sync."""
    if VEC > 1:
        x = (x // VEC) * VEC
    return x


# Dims / strides are deliberately NOT value-specialized (do_not_specialize): Triton's per-argument %16 / ==1
# specialization would otherwise give the frames and the scratch pointers different vector widths for some shapes,
# forcing SMEM layout conversions (+ CTA barriers inside the flag-gated region). Alignment instead comes from the
# single host-computed VEC constexpr (16-B vectors iff every stride, W and both base pointers allow it).
@triton.jit(do_not_specialize=_G9_NO_SPEC)
def _g9_me_blur_kernel(
    fr_ptr,        # frames [B, T, 3, H, W] (unit W stride), bf16 / fp32 normalized (read only here)
    tmp_ptr,       # scratch [B, T, 3, H, W]-addressable (unit W stride), same dtype; receives blurred frames
    flags_ptr,     # [B, T] int32 (flat)
    meta_ptr,      # [B, T, G9_ME_STRIDE] fp32 (flat)
    T, H, W,
    fr_sb, fr_st, fr_sc, fr_sh,
    tm_sb, tm_st, tm_sc, tm_sh,
    NORM: tl.constexpr,
    OUT_IS_BF16: tl.constexpr,
    VEC: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Pass 1: frames with an active blur (L >= 2): L-tap bilinear line blur -> de-norm -> [exposure] -> re-norm -> tmp."""
    bt = tl.program_id(1)
    fl = tl.load(flags_ptr + bt)
    if (fl & _C_G9_FLAG_MOTION_BLUR) == 0:
        return
    mp = meta_ptr + bt * _C_G9_ME_STRIDE
    n_taps = tl.minimum(tl.maximum(tl.load(mp + 2).to(tl.int32), 1), _C_G9_ME_MAX_TAPS)
    if n_taps <= 1:
        return
    do_expo = (fl & _C_G9_FLAG_EXPOSURE) != 0
    refl = (fl & _C_G9_FLAG_REFLECT_PAD) != 0
    cth = tl.load(mp + 0)
    sth = tl.load(mp + 1)
    step = tl.load(mp + 3)
    gain = tl.load(mp + 4)
    gamma = tl.load(mp + 5)
    off = tl.load(mp + 6)
    nf = n_taps.to(tl.float32)
    hl = (nf - 1.0) * 0.5
    inv_n = tl.math.div_rn(1.0, nf)

    W_v = _g9_al(W, VEC)
    f_sc = _g9_al(fr_sc, VEC)
    f_sh = _g9_al(fr_sh, VEC)
    t_sc = _g9_al(tm_sc, VEC)
    t_sh = _g9_al(tm_sh, VEC)
    b = bt // T
    t = bt - b * T
    src = fr_ptr + (b.to(tl.int64) * _g9_al(fr_sb, VEC) + t.to(tl.int64) * _g9_al(fr_st, VEC))
    dst = tmp_ptr + (b.to(tl.int64) * _g9_al(tm_sb, VEC) + t.to(tl.int64) * _g9_al(tm_st, VEC))
    ntx = tl.cdiv(W, BLOCK_W)
    n_tiles = ntx * tl.cdiv(H, BLOCK_H)
    offs_y = tl.arange(0, BLOCK_H)[:, None]
    offs_x = tl.arange(0, BLOCK_W)[None, :]
    stride_p = tl.num_programs(0)
    t_idx = tl.program_id(0)
    while t_idx < n_tiles:
        ty = t_idx // ntx
        tx = t_idx - ty * ntx
        yo = ty * BLOCK_H + offs_y
        xo = tx * BLOCK_W + offs_x
        in_o = (yo < H) & (xo < W_v)
        ar = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        ag = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        ab = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for k in range(0, n_taps):
            o = (k.to(tl.float32) - hl) * step
            tr, tg, tb = _g9_tap3(src, xo, yo, o, cth, sth, H, W, f_sc, f_sh, refl)
            ar += tr
            ag += tg
            ab += tb
        vr = _g9_denorm(ar * inv_n, 0, NORM)
        vg = _g9_denorm(ag * inv_n, 1, NORM)
        vb = _g9_denorm(ab * inv_n, 2, NORM)
        if do_expo:
            vr = _g9_exposure(vr, gain, gamma, off)
            vg = _g9_exposure(vg, gain, gamma, off)
            vb = _g9_exposure(vb, gain, gamma, off)
        _g9_store3(dst, yo * t_sh + xo, in_o, vr, vg, vb, t_sc, NORM, OUT_IS_BF16)
        t_idx += stride_p


@triton.jit(do_not_specialize=_G9_NO_SPEC)
def _g9_me_pointwise_kernel(
    fr_ptr, tmp_ptr, flags_ptr, meta_ptr,
    T, H, W,
    fr_sb, fr_st, fr_sc, fr_sh,
    tm_sb, tm_st, tm_sc, tm_sh,
    NORM: tl.constexpr,
    OUT_IS_BF16: tl.constexpr,
    VEC: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Pass 2 (low-register, bandwidth-bound): blurred frames -> copy tmp back; exposure-only frames -> in place."""
    bt = tl.program_id(1)
    fl = tl.load(flags_ptr + bt)
    if (fl & (_C_G9_FLAG_MOTION_BLUR | _C_G9_FLAG_EXPOSURE)) == 0:
        return
    mp = meta_ptr + bt * _C_G9_ME_STRIDE
    n_taps = tl.minimum(tl.maximum(tl.load(mp + 2).to(tl.int32), 1), _C_G9_ME_MAX_TAPS)
    do_blur = ((fl & _C_G9_FLAG_MOTION_BLUR) != 0) & (n_taps > 1)
    do_expo = (fl & _C_G9_FLAG_EXPOSURE) != 0
    if (do_blur.to(tl.int32) | do_expo.to(tl.int32)) == 0:
        return
    W_v = _g9_al(W, VEC)
    f_sc = _g9_al(fr_sc, VEC)
    f_sh = _g9_al(fr_sh, VEC)
    b = bt // T
    t = bt - b * T
    dst = fr_ptr + (b.to(tl.int64) * _g9_al(fr_sb, VEC) + t.to(tl.int64) * _g9_al(fr_st, VEC))
    ntx = tl.cdiv(W, BLOCK_W)
    n_tiles = ntx * tl.cdiv(H, BLOCK_H)
    offs_y = tl.arange(0, BLOCK_H)[:, None]
    offs_x = tl.arange(0, BLOCK_W)[None, :]
    stride_p = tl.num_programs(0)
    t_idx = tl.program_id(0)
    if do_blur:
        t_sc = _g9_al(tm_sc, VEC)
        t_sh = _g9_al(tm_sh, VEC)
        src = tmp_ptr + (b.to(tl.int64) * _g9_al(tm_sb, VEC) + t.to(tl.int64) * _g9_al(tm_st, VEC))
        while t_idx < n_tiles:
            ty = t_idx // ntx
            tx = t_idx - ty * ntx
            yo = ty * BLOCK_H + offs_y
            xo = tx * BLOCK_W + offs_x
            in_o = (yo < H) & (xo < W_v)
            so = yo * t_sh + xo
            do = yo * f_sh + xo
            for c in tl.static_range(3):
                tl.store(dst + c * f_sc + do, tl.load(src + c * t_sc + so, mask=in_o), mask=in_o)
            t_idx += stride_p
    else:
        gain = tl.load(mp + 4)
        gamma = tl.load(mp + 5)
        off = tl.load(mp + 6)
        while t_idx < n_tiles:
            ty = t_idx // ntx
            tx = t_idx - ty * ntx
            yo = ty * BLOCK_H + offs_y
            xo = tx * BLOCK_W + offs_x
            in_o = (yo < H) & (xo < W_v)
            po = yo * f_sh + xo
            r = _g9_exposure(_g9_denorm(tl.load(dst + po, mask=in_o, other=0.0).to(tl.float32), 0, NORM), gain, gamma, off)
            g = _g9_exposure(_g9_denorm(tl.load(dst + f_sc + po, mask=in_o, other=0.0).to(tl.float32), 1, NORM), gain, gamma, off)
            bl = _g9_exposure(_g9_denorm(tl.load(dst + 2 * f_sc + po, mask=in_o, other=0.0).to(tl.float32), 2, NORM), gain, gamma, off)
            _g9_store3(dst, po, in_o, r, g, bl, f_sc, NORM, OUT_IS_BF16)
            t_idx += stride_p


# ----------------------------------------------------------------------------- launch plumbing

_G9_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}


def _hooks_ok() -> bool:
    rt = triton.knobs.runtime
    if rt.debug or getattr(rt, "interpret", False):
        return False
    for h in (rt.launch_enter_hook, rt.launch_exit_hook):
        if h is not None and bool(getattr(h, "calls", True)):
            return False
    return True


def _g9_launch(jit_fn, cache_key, grid, args, kwargs, stream: int) -> None:
    """Zero-binder launcher (same pattern as vos_aug `_fast_launch_vos`); falls back to the normal Triton launch."""
    ok = _hooks_ok() and all(type(a) is not torch.Tensor or (a.data_ptr() & 15) == 0 for a in args)
    entry = _G9_CK_CACHE.get(cache_key)
    if entry is not None and ok:
        run_fn, fn_handle, packed_meta = entry
        g = tuple(int(v) for v in grid) + (1,) * (3 - len(grid))
        run_fn(g[0], g[1], g[2], stream, fn_handle, packed_meta, None, None, None, *args)
        return
    ck = jit_fn[grid](*args, **{**_LAUNCH_OPTS, **kwargs})
    if ck is not None and ok and cache_key not in _G9_CK_CACHE and not torch.cuda.is_current_stream_capturing():
        _G9_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)


def _as5d(x: torch.Tensor) -> torch.Tensor:
    return x if x.ndim == 5 else x.unsqueeze(0)


def _vec_width(f5: torch.Tensor, t5: torch.Tensor) -> int:
    """16-B vector width in elements iff W, every non-unit stride and both base pointers are 16-B aligned, else 1."""
    vec = 16 // f5.element_size()
    vals = [f5.shape[-1], *f5.stride()[:4], *t5.stride()[:4]]
    if all(v % vec == 0 for v in vals) and f5.data_ptr() % 16 == 0 and t5.data_ptr() % 16 == 0:
        return vec
    return 1


# (blur block_h, block_w, num_warps, pointwise block_h, block_w, num_warps) configs swept 0/0/0 B (-O3 and RA2).
_AUDITED_TILES = {(8, 64, 4, 8, 128, 4)}


def g9_launch_motion_exposure(
    frames: torch.Tensor,
    tmp: torch.Tensor,
    flags: torch.Tensor,
    meta: torch.Tensor,
    *,
    norm_id: int,
    block_h: int = 8,
    block_w: int = 64,
    num_warps: int = 4,
    max_tile_progs: int = 64,
    pw_block_h: int = 8,
    pw_block_w: int = 128,
    pw_num_warps: int = 4,
    pw_max_tile_progs: int = 64,
    launcher=None,
) -> None:
    """Low-level 2-kernel launch (no validation; vos_aug-style flat flags/meta addressing). frames/tmp 4D or 5D.

    Fast-launch cache keys carry every specialization input (dtypes, VEC, norm, block config; dims / strides are
    `do_not_specialize`); pointer 16-B alignment is checked per call (misaligned tensors take the normal launch).
    `launcher` may be vos_aug's `_fast_launch_vos` (same `(jit_fn, key, grid, args, kwargs, stream)` signature) but
    then `enable_fp_fusion=False` must be in the kwargs, which this function always adds.
    """
    if tmp.dtype != frames.dtype:
        raise ValueError("tmp dtype must equal frames dtype")
    if (block_h, block_w, num_warps, pw_block_h, pw_block_w, pw_num_warps) not in _AUDITED_TILES:
        # only the audited tile configs are 0/0/0 B under -O3 and RA2 (e.g. blur fp32 16x64/nw8 spills 8 B)
        raise ValueError(f"unaudited tile config {(block_h, block_w, num_warps, pw_block_h, pw_block_w, pw_num_warps)}")
    if _as5d(frames).shape[0] * _as5d(frames).shape[1] > 65535:
        raise ValueError("B*T > 65535 exceeds the CUDA grid-y limit (split the batch)")
    f5 = _as5d(frames)
    t5 = _as5d(tmp)
    B, T, _C, H, W = f5.shape
    dev = f5.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev).cuda_stream
    is_bf16 = f5.dtype == torch.bfloat16
    vec = _vec_width(f5, t5)
    launch = launcher if launcher is not None else _g9_launch
    fs, ts = f5.stride(), t5.stride()
    args = (f5, t5, flags, meta, T, H, W, fs[0], fs[1], fs[2], fs[3], ts[0], ts[1], ts[2], ts[3])
    n_tiles = triton.cdiv(W, block_w) * triton.cdiv(H, block_h)
    launch(
        _g9_me_blur_kernel,
        ("g9_me_blur", dev_idx, f5.dtype, vec, norm_id, block_h, block_w, num_warps),
        (max(1, min(n_tiles, int(max_tile_progs))), B * T),
        args,
        {"NORM": int(norm_id), "OUT_IS_BF16": is_bf16, "VEC": vec, "BLOCK_H": block_h, "BLOCK_W": block_w,
         "num_warps": num_warps, **_LAUNCH_OPTS},
        stream,
    )
    n_tiles_pw = triton.cdiv(W, pw_block_w) * triton.cdiv(H, pw_block_h)
    launch(
        _g9_me_pointwise_kernel,
        ("g9_me_pw", dev_idx, f5.dtype, vec, norm_id, pw_block_h, pw_block_w, pw_num_warps),
        (max(1, min(n_tiles_pw, int(pw_max_tile_progs))), B * T),
        args,
        {"NORM": int(norm_id), "OUT_IS_BF16": is_bf16, "VEC": vec, "BLOCK_H": pw_block_h, "BLOCK_W": pw_block_w,
         "num_warps": pw_num_warps, **_LAUNCH_OPTS},
        stream,
    )


_TMP_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _scratch_like(frames: torch.Tensor) -> torch.Tensor:
    """Process-cached blur scratch, keyed per (device, dtype, CURRENT STREAM): calls on one stream are ordered, so
    reuse is race-free; concurrent calls on different streams get different buffers. (The vos_aug splice passes its
    own `sc.blur_tmp` and never uses this cache.)"""
    f5 = _as5d(frames)
    n, (_c, h, w) = f5.shape[0] * f5.shape[1], f5.shape[2:]
    key = (f5.device, f5.dtype, torch.cuda.current_stream(f5.device).cuda_stream)
    buf = _TMP_CACHE.get(key)
    need = n * 3 * h * w
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), device=f5.device, dtype=f5.dtype)
        _TMP_CACHE[key] = buf
    return buf[:need].view(f5.shape[0], f5.shape[1], 3, h, w)


def _check_frames(frames: torch.Tensor) -> tuple[int, int]:
    if not frames.is_cuda:
        raise ValueError("g9 motion/exposure requires CUDA frames")
    if frames.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"frames dtype must be bf16/fp32, got {frames.dtype}")
    if frames.ndim not in (4, 5) or frames.shape[-3] != 3:
        raise ValueError(f"frames must be [B,T,3,H,W] or [N,3,H,W], got {tuple(frames.shape)}")
    if frames.stride(-1) != 1:
        raise ValueError("frames must have unit stride on W")
    f5 = _as5d(frames)
    return f5.shape[0] * f5.shape[1], f5.shape[-1] * f5.shape[-2]


def g9_motion_exposure_(
    frames: torch.Tensor,
    flags: torch.Tensor,
    meta: torch.Tensor,
    *,
    rgb_norm: str = "imagenet",
    tmp: torch.Tensor | None = None,
    **launch_kw: Any,
) -> torch.Tensor:
    """In-place fused directional motion blur + exposure ramp on normalized frames (0 host syncs). Returns `frames`.

    NaN inputs: the kernels clamp with non-propagating min/max, so a NaN pixel becomes a finite clamp bound in exposure
    (the torch reference's `clamp` propagates NaN); finite inputs are bit-identical to the reference."""
    n, _hw = _check_frames(frames)
    norm_id = NORM_IDS.get(rgb_norm)
    if norm_id is None:
        raise ValueError(f"Unsupported rgb_norm={rgb_norm!r}; choose 'imagenet' or 'minus1_1'")
    if flags.dtype != torch.int32 or flags.numel() != n or not flags.is_contiguous() or flags.device != frames.device:
        raise ValueError("flags must be a contiguous int32 CUDA tensor with B*T elements")
    if meta.dtype != torch.float32 or meta.numel() != n * G9_ME_STRIDE or not meta.is_contiguous() or meta.device != frames.device:
        raise ValueError(f"meta must be a contiguous fp32 CUDA tensor with B*T*{G9_ME_STRIDE} elements")
    if tmp is None:
        tmp = _scratch_like(frames)
    elif tmp.dtype != frames.dtype or tuple(_as5d(tmp).shape) != tuple(_as5d(frames).shape) or tmp.stride(-1) != 1:
        raise ValueError("tmp must match frames' (5D-viewed) shape/dtype with unit W stride")
    if n == 0 or frames.numel() == 0:
        return frames
    g9_launch_motion_exposure(frames, tmp, flags, meta, norm_id=norm_id, **launch_kw)
    return frames


def _plan_scalars(T: int, p_blur, p_expo, blur_taps, blur_step, gain_range, gamma_range, offset_range):
    l_min, l_max = int(blur_taps[0]), int(blur_taps[1])
    if not (1 <= l_min <= l_max <= G9_ME_MAX_TAPS):
        raise ValueError(f"blur_taps must satisfy 1 <= lo <= hi <= {G9_ME_MAX_TAPS}, got {blur_taps}")
    if not (gain_range[0] > 0 and gain_range[1] >= gain_range[0]):
        raise ValueError("gain_range must be positive and ordered")
    if not (gamma_range[0] > 0 and gamma_range[1] >= gamma_range[0]):
        raise ValueError("gamma_range must be positive and ordered (gamma > 0)")
    if not (math.isfinite(blur_step) and abs(blur_step) * l_max < 2 ** 20):
        raise ValueError("blur_step must be finite with |step| * taps < 2^20 px (int32 tap offsets)")
    lg_lo, lg_hi = math.log(gain_range[0]), math.log(gain_range[1])
    lgm_lo, lgm_hi = math.log(gamma_range[0]), math.log(gamma_range[1])
    return (float(p_blur), float(p_expo), l_min, l_max, float(l_max - l_min + 1), float(blur_step),
            lg_lo, lg_hi - lg_lo, lgm_lo, lgm_hi - lgm_lo, float(offset_range[0]),
            float(offset_range[1] - offset_range[0]), float(max(T - 1, 1)))


def g9_plan_motion_exposure(
    B: int,
    T: int,
    device: torch.device | str = "cuda",
    *,
    flags: torch.Tensor | None = None,
    meta: torch.Tensor | None = None,
    rand: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    p_blur: float = 0.25,
    p_expo: float = 0.25,
    blur_taps: tuple[int, int] = (3, 15),
    blur_step: float = 1.0,
    gain_range: tuple[float, float] = (0.6, 1.6),
    gamma_range: tuple[float, float] = (0.75, 1.35),
    offset_range: tuple[float, float] = (-0.06, 0.06),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU planner (1 program / clip, 0 host syncs). Returns `(flags [B,T] int32, meta [B,T,8] fp32, rand [B,12])`.

    Per clip: blur with prob `p_blur` (theta ~ U[0, pi), L ~ U{lo..hi}, constant over the clip); exposure ramp with
    prob `p_expo` (log-uniform gain/gamma endpoints, uniform offset endpoints, smoothstep over t = 0..T-1).
    Existing non-G9 bits in `flags` (e.g. the vos_aug flags tensor) are preserved.
    """
    dev = torch.device(device)
    sc = _plan_scalars(T, p_blur, p_expo, blur_taps, blur_step, gain_range, gamma_range, offset_range)
    if rand is None:
        rand = torch.rand((B, G9_N_RAND), device=dev, dtype=torch.float32, generator=generator)
    if flags is None:
        flags = torch.zeros((B, T), device=dev, dtype=torch.int32)
    if meta is None:
        meta = torch.empty((B, T, G9_ME_STRIDE), device=dev, dtype=torch.float32)
    if rand.dtype != torch.float32 or not rand.is_contiguous() or rand.shape != (B, G9_N_RAND):
        raise ValueError(f"rand must be a contiguous fp32 [B, {G9_N_RAND}] tensor")
    if flags.dtype != torch.int32 or meta.dtype != torch.float32 or flags.numel() != B * T or meta.numel() != B * T * G9_ME_STRIDE:
        raise ValueError("flags must be int32 [B, T] and meta fp32 [B, T, 8] (flat vos_aug addressing)")
    if B == 0 or T == 0:
        return flags, meta, rand
    stream = torch.cuda.current_stream(dev).cuda_stream
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    # B / T / l_min / l_max are do_not_specialize -> one compiled planner for every batch geometry
    _g9_launch(_g9_me_plan_kernel, ("g9_me_plan", dev_idx), (B,), (rand, flags, meta, B, T, *sc),
               {"num_warps": 1}, stream)
    return flags, meta, rand


# ----------------------------------------------------------------------------- pure-torch FP32 reference (the spec)


def g9_plan_motion_exposure_reference(rand: torch.Tensor, T: int, flags_in: torch.Tensor | None = None, **cfg: Any):
    """Pure-torch FP32 mirror of `_g9_me_plan_kernel` (same op order). Returns `(flags, meta)`."""
    B = rand.shape[0]
    dev = rand.device
    (p_blur, p_expo, l_min, l_max, l_span_f, step, lg_lo, lg_span, lgm_lo, lgm_span, off_lo, off_span, tm1_f) = _plan_scalars(
        T, cfg.get("p_blur", 0.25), cfg.get("p_expo", 0.25), cfg.get("blur_taps", (3, 15)), cfg.get("blur_step", 1.0),
        cfg.get("gain_range", (0.6, 1.6)), cfg.get("gamma_range", (0.75, 1.35)), cfg.get("offset_range", (-0.06, 0.06)))
    f32 = lambda v: torch.tensor(v, device=dev, dtype=torch.float32)  # noqa: E731
    r = rand.float()
    do_blur = r[:, 0] < f32(p_blur)
    theta = r[:, 1] * f32(math.pi)
    cth, sth = torch.cos(theta), torch.sin(theta)
    nt = torch.clamp_max(l_min + torch.floor(r[:, 2] * f32(l_span_f)).to(torch.int32), l_max)
    do_expo = r[:, 3] < f32(p_expo)
    g0 = torch.exp(f32(lg_lo) + f32(lg_span) * r[:, 4])
    g1 = torch.exp(f32(lg_lo) + f32(lg_span) * r[:, 5])
    gm0 = torch.exp(f32(lgm_lo) + f32(lgm_span) * r[:, 6])
    gm1 = torch.exp(f32(lgm_lo) + f32(lgm_span) * r[:, 7])
    o0 = f32(off_lo) + f32(off_span) * r[:, 8]
    o1 = f32(off_lo) + f32(off_span) * r[:, 9]
    u = torch.arange(T, device=dev, dtype=torch.float32) / f32(tm1_f)
    sm = (u * u * (f32(3.0) - f32(2.0) * u))[None, :]
    meta = torch.zeros((B, T, G9_ME_STRIDE), device=dev, dtype=torch.float32)
    meta[:, :, 0] = cth[:, None]
    meta[:, :, 1] = sth[:, None]
    meta[:, :, 2] = nt.float()[:, None]
    meta[:, :, 3] = step
    meta[:, :, 4] = g0[:, None] + (g1 - g0)[:, None] * sm
    meta[:, :, 5] = gm0[:, None] + (gm1 - gm0)[:, None] * sm
    meta[:, :, 6] = o0[:, None] + (o1 - o0)[:, None] * sm
    bits = torch.where(do_blur, G9_FLAG_MOTION_BLUR, 0) | torch.where(do_expo, G9_FLAG_EXPOSURE, 0)
    base = torch.zeros((B, T), device=dev, dtype=torch.int32) if flags_in is None else flags_in.reshape(B, T).to(torch.int32)
    flags = (base & ~(G9_FLAG_MOTION_BLUR | G9_FLAG_EXPOSURE)) | bits.to(torch.int32)[:, None]
    return flags, meta


def _ref_pad_idx(i: torch.Tensor, n: int, refl: bool) -> torch.Tensor:
    if refl:
        m = torch.remainder(i, 2 * n)
        return torch.where(m >= n, 2 * n - 1 - m, m)
    return torch.clamp(i, 0, n - 1)


def _ref_tap(xn: torch.Tensor, o: torch.Tensor, cth: torch.Tensor, sth: torch.Tensor, refl: bool) -> torch.Tensor:
    """xn [3, H, W] normalized fp32 -> one tap [3, H, W] (same op order as `_g9_tap3`)."""
    _c, H, W = xn.shape
    dev = xn.device
    ox, oy = o * cth, o * sth
    fx, fy = torch.floor(ox), torch.floor(oy)
    wx, wy = ox - fx, oy - fy
    dx, dy = int(fx.item()), int(fy.item())
    one = torch.tensor(1.0, device=dev)
    w00 = (one - wy) * (one - wx)
    w01 = (one - wy) * wx
    w10 = wy * (one - wx)
    w11 = wy * wx
    xs = torch.arange(W, device=dev, dtype=torch.int64)
    ys = torch.arange(H, device=dev, dtype=torch.int64)
    cx0, cx1 = _ref_pad_idx(xs + dx, W, refl), _ref_pad_idx(xs + dx + 1, W, refl)
    ry0, ry1 = _ref_pad_idx(ys + dy, H, refl), _ref_pad_idx(ys + dy + 1, H, refl)

    def g(rr, cc):
        return xn[:, rr][:, :, cc]

    return w00 * g(ry0, cx0) + w01 * g(ry0, cx1) + w10 * g(ry1, cx0) + w11 * g(ry1, cx1)


def g9_motion_exposure_reference(
    frames: torch.Tensor, flags: torch.Tensor, meta: torch.Tensor, *, rgb_norm: str = "imagenet"
) -> torch.Tensor:
    """Pure-torch FP32 reference (the spec). Returns an FP32 tensor shaped like `frames` (inactive frames copied)."""
    mean_t, std_t = _norm_consts(rgb_norm)
    f5 = _as5d(frames)
    B, T, _C, H, W = f5.shape
    dev = frames.device
    x = f5.reshape(B * T, 3, H, W).float()
    out = x.clone()
    fl = flags.reshape(-1).to(torch.int64).cpu().tolist()
    m = meta.reshape(B * T, G9_ME_STRIDE).float()
    mean = torch.tensor(mean_t, device=dev, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(std_t, device=dev, dtype=torch.float32).view(3, 1, 1)
    inv_std = torch.tensor(tuple(1.0 / s for s in std_t), device=dev, dtype=torch.float32).view(3, 1, 1)
    zero, one = torch.tensor(0.0, device=dev), torch.tensor(1.0, device=dev)
    for i in range(B * T):
        n_taps = min(max(int(m[i, 2].to(torch.int32).item()), 1), G9_ME_MAX_TAPS)
        do_blur = (fl[i] & G9_FLAG_MOTION_BLUR) != 0 and n_taps > 1
        do_expo = (fl[i] & G9_FLAG_EXPOSURE) != 0
        if not (do_blur or do_expo):
            continue
        if do_blur:  # blur in normalized space, then de-normalize (== blur in linear space, see module docstring)
            refl = (fl[i] & G9_FLAG_REFLECT_PAD) != 0
            nf = torch.tensor(float(n_taps), device=dev)
            hl = (nf - one) * 0.5
            inv_n = one / nf
            acc = torch.zeros_like(x[i])
            for k in range(n_taps):
                o = (torch.tensor(float(k), device=dev) - hl) * m[i, 3]
                acc = acc + _ref_tap(x[i], o, m[i, 0], m[i, 1], refl)
            v = (acc * inv_n) * std + mean
        else:
            v = x[i] * std + mean
        if do_expo:
            p = torch.pow(torch.clamp(torch.clamp(v, min=zero), max=one), m[i, 5].expand_as(v).contiguous())
            v = torch.clamp(torch.clamp(m[i, 4] * p + m[i, 6], min=zero), max=one)
        out[i] = (v - mean) * inv_std
    return out.reshape(frames.shape)


# ----------------------------------------------------------------------------- spill / smem inspection


def inspect_g9_spills_and_smem() -> dict[str, dict[str, int]]:
    """Max (n_spills, shared bytes, n_regs) over every compiled specialization of the 3 G9 kernels (call after use)."""
    report: dict[str, dict[str, int]] = {}
    for name, kern in (("plan", _g9_me_plan_kernel), ("blur", _g9_me_blur_kernel), ("pointwise", _g9_me_pointwise_kernel)):
        comp = []
        dc = getattr(kern, "device_caches", None)
        if isinstance(dc, dict):
            for entry in dc.values():
                inner = entry[0] if isinstance(entry, tuple) else entry
                if isinstance(inner, dict):
                    comp.extend(inner.values())
        rows = [(int(getattr(c, "n_spills", 0) or 0), int(getattr(c.metadata, "shared", 0) or 0), int(getattr(c, "n_regs", 0) or 0)) for c in comp]
        report[name] = {"compiled": len(rows), "n_spills": max((r[0] for r in rows), default=0),
                        "shared_bytes": max((r[1] for r in rows), default=0), "n_regs": max((r[2] for r in rows), default=0)}
    return report
