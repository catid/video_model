"""Zero-contention single-pass fused Triton VOS GPU augmentation pipeline (`K=1..3`).

Replaces the 19-`grid_sample` / 127-`where` FP32 `torch.compile` augmentation core
(`~9.5 ms` @ `512^2`, `~14.5 ms` @ `640^2`) with a direct `uint8` RGB + LSB-first
bitpacked mask single-pass Triton pipeline (`<0.35 ms` @ `512^2`, `<0.55 ms` @ `640^2`):

  - Stage 0A (`_bitmask_stats_kernel`): Parallel split hardware `popc` scan on raw packed
    bitmasks -> exact `[area, ymin, ymax, xmin, xmax, sumy, sumx]` (`~0.012 ms`).
  - Stage 0B (`_plan_geo_meta_kernel` -> `_verify_t0_warp_kernel` ->
    `_resolve_mbase_kernel` -> `_finalize_overlays_and_photo_kernel`):
    Zero-sync GPU RNG planner (`0` spills, `0 B` SMEM, parallel across clips).
  - Stage 0C (`_warped_rgb_mean_kernel`): Early-exit parallel warped RGB channel means
    ONLY for frames with `do_cj | do_pfd` (`~0.010 ms`).
  - Stage 1 (Disjoint Split-Path Single-Pass Writers — every frame written EXACTLY ONCE!):
      * `_vos_aug_base_warp_kernel`: Fast-path for the `~80-95%` of frames with no overlay /
        occ-box (`0` spills, `0 B` SMEM, 1-warp warp-shuffle `pix_cnt` -> `~0.09 ms`).
      * `_vos_aug_overlay_warp_kernel`: Handles ONLY the `~5-20%` of frames with donor
        overlays (`Copy-Paste`, `Evil-Twin`, `B1-DistPaste`, Gen 10 `B1-MultiObj`, `Occ M1`)
        or `Occ M3` separable `5x5` box (`0` spills, `0 B` SMEM, runtime loops).
  - Stage 2 (`_post_blur_*` + `_prompt_morph_partdrop_*`): Zero-full-clone early-exit `t>=1`
    `3x3` blur and `t=0` morphological jitter + outer-slice part-drop (`0` D2H syncs).

All kernels execute strictly with `0` D2H syncs, `0` Dynamo compiles, `0` register spills,
`SMEM == 0 B` on Stage-1 writers, and exact `F.grid_sample(align_corners=False)` parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as _libdevice

# Host Python constants (for tensor allocations & unit tests)
IMAGENET_MEAN_R = 0.485
IMAGENET_MEAN_G = 0.456
IMAGENET_MEAN_B = 0.406
IMAGENET_INV_STD_R = 1.0 / 0.229
IMAGENET_INV_STD_G = 1.0 / 0.224
IMAGENET_INV_STD_B = 1.0 / 0.225

FLAG_OOB_MEAN_PAD = 1 << 0
FLAG_REFLECT_PAD = 1 << 1
FLAG_ZERO_MASKS = 1 << 2
FLAG_OCC_BOX = 1 << 3
FLAG_OCC_BOX_SAME_BG = 1 << 4
FLAG_DO_CJ = 1 << 5
FLAG_DO_PFD = 1 << 6
FLAG_DO_BLUR = 1 << 7
FLAG_OCC_SWEEP = 1 << 8
FLAG_OCC_SWEEP_TEX_T0 = 1 << 9
FLAG_OCC_SWEEP_FLIP_X = 1 << 10
FLAG_OCC_SWEEP_FLIP_Y = 1 << 11
FLAG_AA_DOWNSCALE = 1 << 12

OV_FLAG_T0_GUARD = 1 << 0
OV_FLAG_UNION_DIST = 1 << 1
OV_FLAG_CLEAR_DIST = 1 << 2
OV_FLAG_IS_MO_PASTE = 1 << 3
OV_FLAG_HAS_BBOX = 1 << 4

MAX_OVERLAYS = 4
OV_STRIDE = 20
OCC_BOX_STRIDE = 16
CJ_STRIDE = 10
MORPH_STRIDE = 8
N_CLIP_RAND = 64
N_FRAME_RAND = 16
N_EXT_RAND = 24

# Triton tl.constexpr mirrors (required by Triton 3.9+ AST verifier)
_C_MEAN_R = tl.constexpr(IMAGENET_MEAN_R)
_C_MEAN_G = tl.constexpr(IMAGENET_MEAN_G)
_C_MEAN_B = tl.constexpr(IMAGENET_MEAN_B)
_C_INV_STD_R = tl.constexpr(IMAGENET_INV_STD_R)
_C_INV_STD_G = tl.constexpr(IMAGENET_INV_STD_G)
_C_INV_STD_B = tl.constexpr(IMAGENET_INV_STD_B)

_C_FLAG_OOB_MEAN_PAD = tl.constexpr(FLAG_OOB_MEAN_PAD)
_C_FLAG_REFLECT_PAD = tl.constexpr(FLAG_REFLECT_PAD)
_C_FLAG_ZERO_MASKS = tl.constexpr(FLAG_ZERO_MASKS)
_C_FLAG_OCC_BOX = tl.constexpr(FLAG_OCC_BOX)
_C_FLAG_OCC_BOX_SAME_BG = tl.constexpr(FLAG_OCC_BOX_SAME_BG)
_C_FLAG_DO_CJ = tl.constexpr(FLAG_DO_CJ)
_C_FLAG_DO_PFD = tl.constexpr(FLAG_DO_PFD)
_C_FLAG_DO_BLUR = tl.constexpr(FLAG_DO_BLUR)
_C_FLAG_OCC_SWEEP = tl.constexpr(FLAG_OCC_SWEEP)
_C_FLAG_OCC_SWEEP_TEX_T0 = tl.constexpr(FLAG_OCC_SWEEP_TEX_T0)
_C_FLAG_OCC_SWEEP_FLIP_X = tl.constexpr(FLAG_OCC_SWEEP_FLIP_X)
_C_FLAG_OCC_SWEEP_FLIP_Y = tl.constexpr(FLAG_OCC_SWEEP_FLIP_Y)
_C_FLAG_AA_DOWNSCALE = tl.constexpr(FLAG_AA_DOWNSCALE)

_C_OV_FLAG_T0_GUARD = tl.constexpr(OV_FLAG_T0_GUARD)
_C_OV_FLAG_UNION_DIST = tl.constexpr(OV_FLAG_UNION_DIST)
_C_OV_FLAG_CLEAR_DIST = tl.constexpr(OV_FLAG_CLEAR_DIST)
_C_OV_FLAG_IS_MO_PASTE = tl.constexpr(OV_FLAG_IS_MO_PASTE)
_C_OV_FLAG_HAS_BBOX = tl.constexpr(OV_FLAG_HAS_BBOX)

_C_MAX_OVERLAYS = tl.constexpr(MAX_OVERLAYS)
_C_OV_STRIDE = tl.constexpr(OV_STRIDE)
_C_OCC_BOX_STRIDE = tl.constexpr(OCC_BOX_STRIDE)
_C_CJ_STRIDE = tl.constexpr(CJ_STRIDE)
_C_MORPH_STRIDE = tl.constexpr(MORPH_STRIDE)
_C_N_CLIP_RAND = tl.constexpr(N_CLIP_RAND)
_C_N_FRAME_RAND = tl.constexpr(N_FRAME_RAND)
_C_N_EXT_RAND = tl.constexpr(N_EXT_RAND)


@dataclass
class _VOSAugScratch:
    """Reusable per-stream internal GPU scratch buffers (`0` small allocs/step, never returned to caller)."""

    device: torch.device
    max_b: int = 0
    max_k: int = 0
    max_t: int = 0
    max_hw: int = 0
    stats_i: torch.Tensor | None = None        # (B, K, T, 7) int32 (exact atomic accumulators)
    stats: torch.Tensor | None = None          # (B, K, T, 7) float32
    t_src: torch.Tensor | None = None          # (B, T) int32
    src_b: torch.Tensor | None = None          # (B, T) int32
    valid_tmp: torch.Tensor | None = None      # (B, T) int32
    m_cand: torch.Tensor | None = None         # (B, T, 6) float32
    m_base: torch.Tensor | None = None         # (B, T, 6) float32
    m_eff: torch.Tensor | None = None          # (B, T, 6) float32
    geo_flags: torch.Tensor | None = None      # (B, T) int32
    flags: torch.Tensor | None = None          # (B, T) int32
    t0_cnt: torch.Tensor | None = None         # (B,) int32
    ov_cnt: torch.Tensor | None = None         # (B, T) int32
    ov_meta: torch.Tensor | None = None        # (B, T, MAX_OVERLAYS, OV_STRIDE) float32
    occ_box: torch.Tensor | None = None        # (B, T, OCC_BOX_STRIDE) float32
    cj_meta: torch.Tensor | None = None        # (B, T, CJ_STRIDE) float32
    mean_rgb: torch.Tensor | None = None       # (B, T, 4) float32 (sum_r, sum_g, sum_b, cnt)
    pix_cnt: torch.Tensor | None = None        # (B, T, K) int32
    obj_valid_pre: torch.Tensor | None = None  # (B, K) int32
    morph_meta: torch.Tensor | None = None     # (B, K, MORPH_STRIDE) float32
    morph_cnt: torch.Tensor | None = None      # (B, K) int32
    ppd_minmax: torch.Tensor | None = None     # (B, K, 2) int32
    ppd_cnt: torch.Tensor | None = None        # (B, K) int32
    probs_32: torch.Tensor | None = None       # (32,) float32
    probs_24: torch.Tensor | None = None       # alias to probs_32 for legacy callers
    blur_tmp: torch.Tensor | None = None       # (B, T, 3, H, W) scratch for rare blurred frames (no full clone!)
    blur_tmp_dtype: torch.dtype | None = None
    prompt_tmp: torch.Tensor | None = None     # (B, K, H, W) float32 scratch for morph pass

    def ensure(self, b: int, k: int, t: int, hw: int = 0, dtype: torch.dtype = torch.bfloat16) -> None:
        if b > self.max_b or k > self.max_k or t > self.max_t or self.stats is None:
            nb = max(b, self.max_b, 4)
            nk = max(k, self.max_k, 3)
            nt = max(t, self.max_t, 8)
            dev = self.device
            self.max_b, self.max_k, self.max_t = nb, nk, nt
            self.stats_i = torch.empty((nb, nk, nt, 7), device=dev, dtype=torch.int32)
            self.stats = torch.empty((nb, nk, nt, 7), device=dev, dtype=torch.float32)
            self.t_src = torch.empty((nb, nt), device=dev, dtype=torch.int32)
            self.src_b = torch.empty((nb, nt), device=dev, dtype=torch.int32)
            self.valid_tmp = torch.empty((nb, nt), device=dev, dtype=torch.int32)
            self.m_cand = torch.empty((nb, nt, 6), device=dev, dtype=torch.float32)
            self.m_base = torch.empty((nb, nt, 6), device=dev, dtype=torch.float32)
            self.m_eff = torch.empty((nb, nt, 6), device=dev, dtype=torch.float32)
            self.geo_flags = torch.empty((nb, nt), device=dev, dtype=torch.int32)
            self.flags = torch.empty((nb, nt), device=dev, dtype=torch.int32)
            self.t0_cnt = torch.empty((nb,), device=dev, dtype=torch.int32)
            self.ov_cnt = torch.empty((nb, nt), device=dev, dtype=torch.int32)
            self.ov_meta = torch.empty((nb, nt, MAX_OVERLAYS, OV_STRIDE), device=dev, dtype=torch.float32)
            self.occ_box = torch.empty((nb, nt, OCC_BOX_STRIDE), device=dev, dtype=torch.float32)
            self.cj_meta = torch.empty((nb, nt, CJ_STRIDE), device=dev, dtype=torch.float32)
            self.mean_rgb = torch.empty((nb, nt, 4), device=dev, dtype=torch.float32)
            self.pix_cnt = torch.empty((nb, nt, nk), device=dev, dtype=torch.int32)
            self.obj_valid_pre = torch.empty((nb, nk), device=dev, dtype=torch.int32)
            self.morph_meta = torch.empty((nb, nk, MORPH_STRIDE), device=dev, dtype=torch.float32)
            self.morph_cnt = torch.empty((nb, nk), device=dev, dtype=torch.int32)
            self.ppd_minmax = torch.empty((nb, nk, 2), device=dev, dtype=torch.int32)
            self.ppd_cnt = torch.empty((nb, nk), device=dev, dtype=torch.int32)
            self.probs_32 = torch.zeros((32,), device=dev, dtype=torch.float32)
            self.probs_24 = self.probs_32
            self.blur_tmp = None
            self.prompt_tmp = None
            self.max_hw = 0
        if hw > 0 and (hw > self.max_hw or self.blur_tmp is None or self.blur_tmp_dtype != dtype):
            nhw = max(hw, self.max_hw)
            self.max_hw = nhw
            self.blur_tmp_dtype = dtype
            self.blur_tmp = torch.empty((self.max_b, self.max_t, 3, nhw, nhw), device=self.device, dtype=dtype)
            self.prompt_tmp = torch.empty((self.max_b, self.max_k, nhw, nhw), device=self.device, dtype=torch.float32)


_DEFAULT_SCRATCH_BY_DEVICE_STREAM: dict[tuple[int, int], _VOSAugScratch] = {}
_DEFAULT_SCRATCH_BY_DEVICE = _DEFAULT_SCRATCH_BY_DEVICE_STREAM


def _same_device(a: torch.device, b: torch.device) -> bool:
    if a.type != b.type:
        return False
    if a.type != "cuda":
        return True
    ai = torch.cuda.current_device() if a.index is None else int(a.index)
    bi = torch.cuda.current_device() if b.index is None else int(b.index)
    return ai == bi


def _get_scratch(device: torch.device, scratch: _VOSAugScratch | None) -> _VOSAugScratch:
    if scratch is not None and _same_device(scratch.device, device):
        return scratch
    if device.type == "cuda":
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    else:
        dev_idx = -1
        stream_id = 0
    key = (dev_idx, stream_id)
    sc = _DEFAULT_SCRATCH_BY_DEVICE_STREAM.get(key)
    if sc is None:
        sc = _VOSAugScratch(device=device)
        _DEFAULT_SCRATCH_BY_DEVICE_STREAM[key] = sc
    return sc


def _out_dtype_to_code(out_dtype: torch.dtype) -> int:
    if out_dtype == torch.float32:
        return 0
    if out_dtype == torch.bfloat16:
        return 1
    if out_dtype == torch.float16:
        return 2
    raise ValueError(f"Unsupported out_dtype={out_dtype!r}; expected torch.bfloat16, torch.float16, or torch.float32")


# =============================================================================
# Stage 0A: Parallel Split Hardware popc Bitmask Statistics (0 spills!)
# =============================================================================


@triton.jit
def _bitmask_stats_init_kernel(
    stats_ptr,    # [B, K, T, 7] float32
    stats_i_ptr,  # [B, K, T, 7] int32
    H_s,
    W_s,
    N_ITEMS,
):
    pid = tl.program_id(0)
    if pid >= N_ITEMS:
        return
    sb = stats_i_ptr + pid * 7
    tl.store(sb + 0, 0)
    tl.store(sb + 1, H_s)
    tl.store(sb + 2, -1)
    tl.store(sb + 3, W_s)
    tl.store(sb + 4, -1)
    tl.store(sb + 5, 0)
    tl.store(sb + 6, 0)
    sf = stats_ptr + pid * 7
    tl.store(sf + 0, 0.0)
    tl.store(sf + 1, H_s.to(tl.float32))
    tl.store(sf + 2, -1.0)
    tl.store(sf + 3, W_s.to(tl.float32))
    tl.store(sf + 4, -1.0)
    tl.store(sf + 5, 0.0)
    tl.store(sf + 6, 0.0)


@triton.jit
def _bitmask_stats_kernel(
    masks_p_ptr,  # [B, K, T, H_s, W_p] uint8
    stats_ptr,    # [B, K, T, 7] float32: area, ymin, ymax, xmin, xmax, sumy, sumx
    H_s,
    W_s,
    W_p,
    stride_b,
    stride_k,
    stride_t,
    K,
    T,
    BLOCK_BYTES: tl.constexpr,
):
    """Single-CTA-per-frame exact hardware popc bitmask stats (kept for unit-test compat)."""
    pid = tl.program_id(0)
    t = pid % T
    tmp = pid // T
    k = tmp % K
    b = tmp // K

    base_ptr = masks_p_ptr + b * stride_b + k * stride_k + t * stride_t
    n_bytes = H_s * W_p

    area_acc = tl.zeros((BLOCK_BYTES,), dtype=tl.int32)
    sum_y_acc = tl.zeros((BLOCK_BYTES,), dtype=tl.float32)
    sum_x_acc = tl.zeros((BLOCK_BYTES,), dtype=tl.float32)
    ymin_acc = tl.full((BLOCK_BYTES,), H_s, dtype=tl.int32)
    ymax_acc = tl.full((BLOCK_BYTES,), -1, dtype=tl.int32)
    xmin_acc = tl.full((BLOCK_BYTES,), W_s, dtype=tl.int32)
    xmax_acc = tl.full((BLOCK_BYTES,), -1, dtype=tl.int32)

    offs = tl.arange(0, BLOCK_BYTES)
    n_iters = tl.cdiv(n_bytes, BLOCK_BYTES)
    for it in range(0, n_iters):
        idx = it * BLOCK_BYTES + offs
        in_b = idx < n_bytes
        bval = tl.load(base_ptr + idx, mask=in_b, other=0).to(tl.int32)
        nz = (bval != 0) & in_b

        cnt = _libdevice.popc(bval)
        y = idx // W_p
        x0 = (idx - y * W_p) * 8

        area_acc += tl.where(nz, cnt, 0)
        sum_y_acc += tl.where(nz, cnt.to(tl.float32) * y.to(tl.float32), 0.0)

        b1 = (bval >> 1) & 1
        b2 = (bval >> 2) & 1
        b3 = (bval >> 3) & 1
        b4 = (bval >> 4) & 1
        b5 = (bval >> 5) & 1
        b6 = (bval >> 6) & 1
        b7 = (bval >> 7) & 1
        bit_off_sum = b1 + 2 * b2 + 3 * b3 + 4 * b4 + 5 * b5 + 6 * b6 + 7 * b7
        sum_x_acc += tl.where(nz, (cnt * x0 + bit_off_sum).to(tl.float32), 0.0)

        # Hardware ffs / clz: 0 branches!
        first_bit = _libdevice.ffs(bval) - 1
        last_bit = 31 - _libdevice.clz(bval)

        ymin_acc = tl.minimum(ymin_acc, tl.where(nz, y, H_s))
        ymax_acc = tl.maximum(ymax_acc, tl.where(nz, y, -1))
        xmin_acc = tl.minimum(xmin_acc, tl.where(nz, x0 + first_bit, W_s))
        xmax_acc = tl.maximum(xmax_acc, tl.where(nz, x0 + last_bit, -1))

    out_base = stats_ptr + pid * 7
    tl.store(out_base + 0, tl.sum(area_acc).to(tl.float32))
    tl.store(out_base + 1, tl.min(ymin_acc).to(tl.float32))
    tl.store(out_base + 2, tl.max(ymax_acc).to(tl.float32))
    tl.store(out_base + 3, tl.min(xmin_acc).to(tl.float32))
    tl.store(out_base + 4, tl.max(xmax_acc).to(tl.float32))
    tl.store(out_base + 5, tl.sum(sum_y_acc))
    tl.store(out_base + 6, tl.sum(sum_x_acc))


@triton.jit
def _bitmask_stats_split_kernel(
    masks_p_ptr,  # [B, K, T, H_s, W_p] uint8
    stats_i_ptr,  # [B, K, T, 7] int32 (initialized before launch)
    H_s,
    W_s,
    W_p,
    stride_b,
    stride_k,
    stride_t,
    K,
    T,
    N_SPLITS: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    t = pid % T
    tmp = pid // T
    k = tmp % K
    b = tmp // K

    base_ptr = masks_p_ptr + b * stride_b + k * stride_k + t * stride_t
    n_bytes = H_s * W_p
    chunk = tl.cdiv(n_bytes, N_SPLITS)
    b_start = sp * chunk
    b_end = tl.minimum(n_bytes, b_start + chunk)

    area_acc = tl.zeros((BLOCK_BYTES,), dtype=tl.int32)
    sum_y_acc = tl.zeros((BLOCK_BYTES,), dtype=tl.int32)
    sum_x_acc = tl.zeros((BLOCK_BYTES,), dtype=tl.int32)
    ymin_acc = tl.full((BLOCK_BYTES,), H_s, dtype=tl.int32)
    ymax_acc = tl.full((BLOCK_BYTES,), -1, dtype=tl.int32)
    xmin_acc = tl.full((BLOCK_BYTES,), W_s, dtype=tl.int32)
    xmax_acc = tl.full((BLOCK_BYTES,), -1, dtype=tl.int32)

    offs = tl.arange(0, BLOCK_BYTES)
    pos = b_start
    while pos < b_end:
        idx = pos + offs
        in_b = idx < b_end
        bval = tl.load(base_ptr + idx, mask=in_b, other=0).to(tl.int32)
        nz = (bval != 0) & in_b

        cnt = _libdevice.popc(bval)
        y = idx // W_p
        x0 = (idx - y * W_p) * 8

        area_acc += tl.where(nz, cnt, 0)
        sum_y_acc += tl.where(nz, cnt * y, 0)

        b1 = (bval >> 1) & 1
        b2 = (bval >> 2) & 1
        b3 = (bval >> 3) & 1
        b4 = (bval >> 4) & 1
        b5 = (bval >> 5) & 1
        b6 = (bval >> 6) & 1
        b7 = (bval >> 7) & 1
        bit_off_sum = b1 + 2 * b2 + 3 * b3 + 4 * b4 + 5 * b5 + 6 * b6 + 7 * b7
        sum_x_acc += tl.where(nz, cnt * x0 + bit_off_sum, 0)

        first_bit = _libdevice.ffs(bval) - 1
        last_bit = 31 - _libdevice.clz(bval)

        ymin_acc = tl.minimum(ymin_acc, tl.where(nz, y, H_s))
        ymax_acc = tl.maximum(ymax_acc, tl.where(nz, y, -1))
        xmin_acc = tl.minimum(xmin_acc, tl.where(nz, x0 + first_bit, W_s))
        xmax_acc = tl.maximum(xmax_acc, tl.where(nz, x0 + last_bit, -1))
        pos += BLOCK_BYTES

    a_tot = tl.sum(area_acc)
    if a_tot > 0:
        sb = stats_i_ptr + pid * 7
        tl.atomic_add(sb + 0, a_tot)
        tl.atomic_min(sb + 1, tl.min(ymin_acc))
        tl.atomic_max(sb + 2, tl.max(ymax_acc))
        tl.atomic_min(sb + 3, tl.min(xmin_acc))
        tl.atomic_max(sb + 4, tl.max(xmax_acc))
        tl.atomic_add(sb + 5, tl.sum(sum_y_acc))
        tl.atomic_add(sb + 6, tl.sum(sum_x_acc))


@triton.jit
def _ignore_all_ignored_kernel(
    ign_p_ptr,      # [B, T, H_s, W_p] uint8 bitpacked ignore mask
    t_src_ptr,      # [B, T] int32 temporally selected source frame index
    valid_tmp_ptr,  # [B, T] int32: bit 0 = valid, bit 1 = 100%-ignore flag (set here)
    H_s,
    W_s,
    W_p,
    stride_b,
    stride_t,
    T,
    BLOCK_BYTES: tl.constexpr,
):
    """Mark 100%-ignore valid slots in `valid_tmp` bit 1 (`3 = valid | all_ignore`), 0 spills & 0 divergent barriers."""
    pid = tl.program_id(0)
    b = pid // T
    v_cur = tl.load(valid_tmp_ptr + pid)
    ts = tl.load(t_src_ptr + pid)
    base_ptr = ign_p_ptr + b * stride_b + ts * stride_t
    n_bytes = H_s * W_p
    rem_bits = W_s & 7
    last_mask = tl.where(rem_bits == 0, 255, (1 << rem_bits) - 1)

    offs = tl.arange(0, BLOCK_BYTES)
    unign_acc = tl.zeros((BLOCK_BYTES,), dtype=tl.int32)
    n_iters = tl.cdiv(n_bytes, BLOCK_BYTES)
    for it in range(0, n_iters):
        idx = it * BLOCK_BYTES + offs
        in_b = idx < n_bytes
        bval = tl.load(base_ptr + idx, mask=in_b, other=255).to(tl.int32)
        col = idx % W_p
        bmask = tl.where(col == (W_p - 1), last_mask, 255)
        unign_acc |= tl.where(in_b & ((bval & bmask) != bmask), 1, 0)
    has_unign = tl.sum(unign_acc)
    if (v_cur != 0) & (has_unign == 0):
        tl.store(valid_tmp_ptr + pid, v_cur | 2)


# =============================================================================
# Stage 0B-1: Geometric & Temporal Planner Kernel (1 warp per clip, 0 spills)
# =============================================================================


@triton.jit
def _seed_ext_dev(rc_ptr, b):
    """Derive clip-local uint32 PRNG seed from existing `rand_clip` slots (0 extra torch.rand launch!)."""
    s = tl.load(rc_ptr + 0).to(tl.uint32, bitcast=True) ^ (tl.load(rc_ptr + 23).to(tl.uint32, bitcast=True) * 0x9E3779B9)
    s = s ^ (tl.load(rc_ptr + 40).to(tl.uint32, bitcast=True) * 0x85EBCA6B)
    s = s ^ (tl.load(rc_ptr + 52).to(tl.uint32, bitcast=True) * 0xC2B2AE35)
    s = s ^ (b.to(tl.uint32) * 0x27D4EB2D)
    s = (s ^ (s >> 16)) * 0x85EBCA6B
    s = (s ^ (s >> 13)) * 0xC2B2AE35
    return s ^ (s >> 16)


@triton.jit
def _hash_u01_dev(seed_u32, idx):
    """Murmur3-avalanche Uniform[0, 1) float32 from `(seed_u32, slot_idx)` (`0` memory traffic, `0` spills)."""
    x = (seed_u32 ^ (tl.full((), idx, dtype=tl.uint32) * 0x9E3779B9)) + 0x9E3779B9
    x = (x ^ (x >> 16)) * 0x85EBCA6B
    x = (x ^ (x >> 13)) * 0xC2B2AE35
    x = x ^ (x >> 16)
    return (x >> 8).to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _plan_geo_meta_kernel(
    stats_i_ptr,        # [B, K, T, 7] int32
    valid_in_ptr,       # [B, T] uint8
    b1_skip_ptr,        # [B] uint8
    orig_ar_ptr,        # [B] float32 (orig_w / orig_h; dummy when has_orig_ar=False)
    is_lw_ptr,          # [B] uint8 per-row long-window flag (dummy when has_is_lw=False)
    probs_ptr,          # [32] float32
    rand_clip_ptr,      # [B, N_CLIP_RAND] float32
    rand_bt_ptr,        # [B, T, N_FRAME_RAND] float32
    t_src_ptr,          # [B, T] int32
    valid_out_ptr,      # [B, T] int32
    m_cand_ptr,         # [B, T, 6] float32
    geo_flags_ptr,      # [B, T] int32
    t0_cnt_ptr,         # [B] int32
    B,
    K,
    T,
    H_s,
    W_s,
    H_o,
    W_o,
    scale_lo,
    scale_hi,
    max_rot_rad,
    sj_lo,
    sj_hi,
    tz_lo,
    tz_hi,
    tz_min_area_frac,
    zi_lo,
    zi_hi,
    zi_a_lo,
    zi_a_hi,
    ar_log_lo,
    ar_log_hi,
    has_b1_skip: tl.constexpr,
    zoom_out_mean_pad: tl.constexpr,
    anchor_swap_monotonic: tl.constexpr,
    ts_mode_id: tl.constexpr,
    do_training: tl.constexpr,
    has_probs_32: tl.constexpr = True,
    has_orig_ar: tl.constexpr = False,
    has_is_lw: tl.constexpr = False,
):
    b = tl.program_id(0)
    if b >= B:
        return

    z_i = tl.zeros((), dtype=tl.int32)
    z_f = tl.zeros((), dtype=tl.float32)
    one_f = tl.full((), 1.0, dtype=tl.float32)
    tl.store(t0_cnt_ptr + b, z_i)

    if not do_training:
        for t in range(0, T):
            tl.store(t_src_ptr + b * T + t, t)
            v_in = tl.load(valid_in_ptr + b * T + t).to(tl.int32)
            tl.store(valid_out_ptr + b * T + t, tl.where(v_in != 0, 1, 0))
            mb = m_cand_ptr + (b * T + t) * 6
            tl.store(mb + 0, one_f)
            tl.store(mb + 1, z_f)
            tl.store(mb + 2, z_f)
            tl.store(mb + 3, z_f)
            tl.store(mb + 4, one_f)
            tl.store(mb + 5, z_f)
            tl.store(geo_flags_ptr + b * T + t, z_i)
        return

    p_hflip = tl.load(probs_ptr + 0)
    p_aff = tl.load(probs_ptr + 1)
    p_rev = tl.load(probs_ptr + 3)
    p_tz = tl.load(probs_ptr + 7)
    p_zi = tl.load(probs_ptr + 8)
    p_sj = tl.load(probs_ptr + 9)
    p_ar = tl.load(probs_ptr + 10)
    p_as = tl.load(probs_ptr + 11)
    p_ts = tl.load(probs_ptr + 12)
    min_px_out = tl.load(probs_ptr + 18)
    p_b1 = tl.load(probs_ptr + 19)
    p_cam = tl.load(probs_ptr + 25) if has_probs_32 else z_f
    p_ac = tl.load(probs_ptr + 27) if has_probs_32 else z_f
    if has_is_lw:
        is_lw_b = tl.load(is_lw_ptr + b).to(tl.int32) != 0
        p_rev = tl.where(is_lw_b, z_f, p_rev)
        p_as = tl.where(is_lw_b, z_f, p_as)
        p_ts = tl.where(is_lw_b, z_f, p_ts)
        p_b1 = tl.where(is_lw_b, z_f, p_b1)

    hw_src_f = tl.maximum(one_f, (H_s * W_s).to(tl.float32))
    hw_out_f = tl.maximum(one_f, (H_o * W_o).to(tl.float32))
    min_px_src = min_px_out * (hw_src_f / hw_out_f)

    rc = rand_clip_ptr + b * _C_N_CLIP_RAND
    ext_seed = _seed_ext_dev(rc, b)

    b1_skip = z_i
    if has_b1_skip:
        b1_skip = tl.where(tl.load(b1_skip_ptr + b).to(tl.int32) != 0, 1, 0)
    do_b1 = tl.where((p_b1 > 0.0) & (T > 1) & (b1_skip == 0) & (tl.load(rc + 0) < p_b1), 1, 0)

    last_t = T - 1
    v_last = tl.load(valid_in_ptr + b * T + last_t).to(tl.int32)
    a_last = tl.load(stats_i_ptr + ((b * K + 0) * T + last_t) * 7 + 0).to(tl.float32)
    do_rev = tl.where(
        (p_rev > 0.0) & (T > 1) & (v_last != 0) & (a_last >= min_px_src) & (tl.load(rc + 1) < p_rev),
        1,
        0,
    )

    for t in range(0, T):
        ts0 = tl.where(do_rev != 0, T - 1 - t, t)
        v0 = tl.where(tl.load(valid_in_ptr + b * T + ts0).to(tl.int32) != 0, 1, 0)
        tl.store(t_src_ptr + b * T + t, ts0)
        tl.store(valid_out_ptr + b * T + t, v0)

    if T > 2:
        u_as = tl.load(rc + 2)
        if (p_as > 0.0) & (u_as < p_as):
            best_sc = tl.full((), -1.0, dtype=tl.float32)
            best_t = z_i
            for t in range(1, T):
                ts_t = tl.load(t_src_ptr + b * T + t)
                vv_t = tl.load(valid_out_ptr + b * T + t)
                aa_t = tl.load(stats_i_ptr + ((b * K + 0) * T + ts_t) * 7 + 0).to(tl.float32)
                sc_t = tl.load(rand_bt_ptr + (b * T + t) * _C_N_FRAME_RAND + 0)
                better = (vv_t != 0) & (aa_t >= min_px_src) & (sc_t > best_sc)
                best_sc = tl.where(better, sc_t, best_sc)
                best_t = tl.where(better, t, best_t)
            if best_sc >= 0.0:
                go_fwd = tl.load(rc + 3) < 0.5
                if anchor_swap_monotonic:
                    for pos in range(0, T):
                        n_tail = T - best_t
                        old_fwd = tl.where(pos < n_tail, best_t + pos, best_t - 1 - (pos - n_tail))
                        n_head = best_t + 1
                        old_bwd = tl.where(pos < n_head, best_t - pos, best_t + 1 + (pos - n_head))
                        old_i = tl.where(go_fwd, old_fwd, old_bwd)
                        tl.store(geo_flags_ptr + b * T + pos, tl.load(t_src_ptr + b * T + old_i))
                else:
                    tl.store(geo_flags_ptr + b * T + 0, tl.load(t_src_ptr + b * T + best_t))
                    out_pos = tl.full((), 1, dtype=tl.int32)
                    for d in range(1, T):
                        if best_t + d < T:
                            tl.store(geo_flags_ptr + b * T + out_pos, tl.load(t_src_ptr + b * T + (best_t + d)))
                            out_pos = out_pos + 1
                        if best_t - d >= 0:
                            tl.store(geo_flags_ptr + b * T + out_pos, tl.load(t_src_ptr + b * T + (best_t - d)))
                            out_pos = out_pos + 1
                for t in range(0, T):
                    ts_new = tl.load(geo_flags_ptr + b * T + t)
                    tl.store(t_src_ptr + b * T + t, ts_new)
                    v_new = tl.where(tl.load(valid_in_ptr + b * T + ts_new).to(tl.int32) != 0, 1, 0)
                    tl.store(valid_out_ptr + b * T + t, v_new)

    if (ts_mode_id != 0) & (T >= 4):
        u_ts = tl.load(rc + 4)
        if (p_ts > 0.0) & (u_ts < p_ts):
            u_row = tl.load(rc + 5)
            row_sel = tl.where(u_row < 0.34, 0, tl.where(u_row < 0.67, 1, 2))
            n_evens = (T + 1) // 2
            jump = tl.minimum(3, T - 2)
            len1 = 1 + (T - jump)
            mid = tl.maximum(2, T // 2 - 1)
            gap = tl.minimum(2, T - mid - 1)
            len2 = mid + (T - (mid + gap))
            if ts_mode_id == 1:
                has_last_extra = tl.where(((n_evens - 1) * 2) != (T - 1), 1, 0)
                len0 = n_evens + has_last_extra
                for pos in range(0, T):
                    oi0 = tl.where(pos < n_evens, pos * 2, T - 1)
                    oi1 = tl.where(pos == 0, 0, tl.where(pos < len1, jump + pos - 1, T - 1))
                    oi2 = tl.where(pos < mid, pos, tl.where(pos < len2, mid + gap + (pos - mid), T - 1))
                    old_i = tl.where(row_sel == 0, oi0, tl.where(row_sel == 1, oi1, oi2))
                    tl.store(geo_flags_ptr + b * T + pos, tl.load(t_src_ptr + b * T + old_i))
                for pos in range(0, T):
                    ts_new = tl.load(geo_flags_ptr + b * T + pos)
                    kv0 = tl.where(pos < len0, 1, 0)
                    kv1 = tl.where(pos < len1, 1, 0)
                    kv2 = tl.where(pos < len2, 1, 0)
                    keep_v = tl.where(row_sel == 0, kv0, tl.where(row_sel == 1, kv1, kv2))
                    v_old = tl.where(tl.load(valid_in_ptr + b * T + ts_new).to(tl.int32) != 0, 1, 0)
                    tl.store(t_src_ptr + b * T + pos, ts_new)
                    tl.store(valid_out_ptr + b * T + pos, v_old & keep_v)
            else:
                eff_row = tl.where(ts_mode_id == 2, row_sel, 0)
                last_odd = tl.where(((T - 1) % 2) == 1, T - 1, T - 2)
                for pos in range(0, T):
                    oi0 = tl.where(pos < n_evens, pos * 2, last_odd - 2 * (pos - n_evens))
                    oi1 = tl.where(pos == 0, 0, tl.where(pos < len1, jump + pos - 1, 1 + (pos - len1)))
                    oi2 = tl.where(pos < mid, pos, tl.where(pos < len2, mid + gap + (pos - mid), mid + (pos - len2)))
                    old_i = tl.where(eff_row == 0, oi0, tl.where(eff_row == 1, oi1, oi2))
                    tl.store(geo_flags_ptr + b * T + pos, tl.load(t_src_ptr + b * T + old_i))
                for pos in range(0, T):
                    ts_new = tl.load(geo_flags_ptr + b * T + pos)
                    v_old = tl.where(tl.load(valid_in_ptr + b * T + ts_new).to(tl.int32) != 0, 1, 0)
                    tl.store(t_src_ptr + b * T + pos, ts_new)
                    tl.store(valid_out_ptr + b * T + pos, v_old)

    t0_src = tl.load(t_src_ptr + b * T + 0)
    st0 = stats_i_ptr + ((b * K + 0) * T + t0_src) * 7
    m0_area_src = tl.load(st0 + 0).to(tl.float32)
    m0_ymin_s = tl.load(st0 + 1).to(tl.float32)
    m0_ymax_s = tl.load(st0 + 2).to(tl.float32)
    m0_xmin_s = tl.load(st0 + 3).to(tl.float32)
    m0_xmax_s = tl.load(st0 + 4).to(tl.float32)
    m0_sumy_s = tl.load(st0 + 5).to(tl.float32)
    m0_sumx_s = tl.load(st0 + 6).to(tl.float32)

    m0_area_frac = m0_area_src / hw_src_f
    m0_area_out_est = m0_area_frac * hw_out_f
    is_small_t0 = (m0_area_out_est < 256.0) | (m0_area_frac < 0.005)

    m_clip_area_sum = z_f
    for t in range(0, T):
        ts_t = tl.load(t_src_ptr + b * T + t)
        m_clip_area_sum = m_clip_area_sum + tl.load(stats_i_ptr + ((b * K + 0) * T + ts_t) * 7 + 0).to(tl.float32)
    m_clip_area_frac = m_clip_area_sum / (hw_src_f * T.to(tl.float32))

    has_aff = p_aff > 0.0
    do_aff = tl.where(has_aff & (tl.load(rc + 6) < p_aff), 1, 0)
    eff_slo = tl.where((p_sj > 0.0) & is_small_t0, tl.maximum(one_f, scale_lo), scale_lo)
    eff_shi = tl.where((p_sj > 0.0) & is_small_t0, tl.maximum(one_f, scale_hi), scale_hi)
    aff_scale = eff_slo + tl.load(rc + 7) * tl.maximum(z_f, eff_shi - eff_slo)
    aff_ang = (2.0 * tl.load(rc + 8) - 1.0) * max_rot_rad
    scale = tl.where(has_aff, aff_scale, one_f)
    ang_rad = tl.where(has_aff, aff_ang, z_f)

    do_tiny = tl.where((p_tz > 0.0) & (tl.load(rc + 9) < p_tz) & (m_clip_area_frac >= tz_min_area_frac), 1, 0)
    scale = tl.where(do_tiny != 0, tz_lo + tl.load(rc + 10) * (tz_hi - tz_lo), scale)
    do_aff = tl.where(do_tiny != 0, 1, do_aff)

    do_zi = tl.where(
        (p_zi > 0.0) & (do_tiny == 0) & (tl.load(rc + 11) < p_zi) & (m0_area_frac >= zi_a_lo) & (m0_area_frac <= zi_a_hi),
        1,
        0,
    )
    scale = tl.where(do_zi != 0, zi_lo + tl.load(rc + 12) * (zi_hi - zi_lo), scale)
    do_aff = tl.where(do_zi != 0, 1, do_aff)

    # Priority 3 (Flagship v3 WS1): Aspect-Preserving Random Crop (`aspect_crop_prob`, alpha ~ U(0.5, 1.0))
    # Uses stateless hash RNG slots 24..27 (0 Philox stream changes when OFF) & handles BOTH landscape & portrait!
    do_ac = z_i
    inv_sx_ac = one_f
    inv_sy_ac = one_f
    u_ac_tx = z_f
    u_ac_ty = z_f
    if has_orig_ar:
        raw_ar_in = tl.load(orig_ar_ptr + b).to(tl.float32)
        raw_ar_safe = tl.where((raw_ar_in > 0.0) & (raw_ar_in < 1e6), raw_ar_in, one_f)
        ar_clamped = tl.minimum(tl.maximum(raw_ar_safe, 0.5), 2.0)
        ar_non_sq = tl.abs(ar_clamped - one_f) > 0.05
        u_ac = _hash_u01_dev(ext_seed, 24)
        u_ac_alpha = _hash_u01_dev(ext_seed, 25)
        u_ac_tx = _hash_u01_dev(ext_seed, 26)
        u_ac_ty = _hash_u01_dev(ext_seed, 27)
        do_ac = tl.where(
            (p_ac > 0.0) & (do_tiny == 0) & (do_zi == 0) & ar_non_sq & (u_ac < p_ac),
            1,
            0,
        )
        ac_alpha = 0.5 + 0.5 * u_ac_alpha
        ar_eff = tl.exp(ac_alpha * tl.log(ar_clamped))
        inv_sx_ac = tl.where(ar_eff > one_f, one_f / ar_eff, one_f)
        inv_sy_ac = tl.where(ar_eff < one_f, ar_eff, one_f)
        ang_rad = tl.where(do_ac != 0, z_f, ang_rad)
        do_aff = tl.where(do_ac != 0, 1, do_aff)

    do_sj = tl.where((p_sj > 0.0) & (do_tiny == 0) & (do_zi == 0) & (do_ac == 0) & (tl.load(rc + 13) < p_sj), 1, 0)
    esj_lo = tl.where(is_small_t0, tl.maximum(one_f, sj_lo), sj_lo)
    esj_hi = tl.where(is_small_t0, tl.maximum(one_f, sj_hi), sj_hi)
    sj_s = esj_lo + tl.load(rc + 14) * tl.maximum(z_f, esj_hi - esj_lo)
    scale = tl.where(do_sj != 0, sj_s, scale)
    do_sj_zi = tl.where((do_sj != 0) & (sj_s > 1.0), 1, 0)
    ang_rad = tl.where(do_sj_zi != 0, z_f, ang_rad)
    do_aff = tl.where(do_sj != 0, 1, do_aff)

    do_ar = tl.where((p_ar > 0.0) & (do_ac == 0) & (tl.load(rc + 15) < p_ar), 1, 0)
    log_ar = ar_log_lo + tl.load(rc + 16) * (ar_log_hi - ar_log_lo)
    sqrt_ar = tl.where(do_ar != 0, tl.exp(0.5 * log_ar), one_f)
    do_aff = tl.where(do_ar != 0, 1, do_aff)

    inv_s = one_f / tl.maximum(scale, 1e-4)
    inv_sx = tl.where(do_ac != 0, inv_sx_ac, inv_s / sqrt_ar)
    inv_sy = tl.where(do_ac != 0, inv_sy_ac, inv_s * sqrt_ar)
    cos_r = tl.cos(ang_rad)
    sin_r = tl.sin(ang_rad)
    cos_ax = cos_r * inv_sx
    sin_ax = sin_r * inv_sx
    sin_ay = sin_r * inv_sy
    cos_ay = cos_r * inv_sy

    shift_cap = tl.where(inv_s > 1.0, 0.35, 0.18)
    max_shift = tl.minimum(tl.abs(1.0 - inv_s), shift_cap)
    tx = (2.0 * tl.load(rc + 17) - 1.0) * max_shift
    ty = (2.0 * tl.load(rc + 18) - 1.0) * max_shift

    do_target_center = (do_zi != 0) | (do_sj_zi != 0) | (do_ac != 0)
    m0_mass = tl.maximum(one_f, m0_area_src)
    cx_n = (m0_sumx_s / m0_mass + 0.5) * (2.0 / W_s.to(tl.float32)) - 1.0
    cy_n = (m0_sumy_s / m0_mass + 0.5) * (2.0 / H_s.to(tl.float32)) - 1.0
    lim_x = tl.maximum(z_f, 1.0 - inv_sx)
    lim_y = tl.maximum(z_f, 1.0 - inv_sy)
    j_mag = tl.where(do_zi != 0, 0.10, 0.15)
    jx = (2.0 * tl.load(rc + 19) - 1.0) * j_mag
    jy = (2.0 * tl.load(rc + 20) - 1.0) * j_mag

    has_m0 = m0_ymax_s >= m0_ymin_s
    y_min_n = (tl.where(has_m0, m0_ymin_s, (H_s - 1).to(tl.float32)) + 0.5) * (2.0 / H_s.to(tl.float32)) - 1.0
    y_max_n = (tl.where(has_m0, m0_ymax_s, z_f) + 0.5) * (2.0 / H_s.to(tl.float32)) - 1.0
    x_min_n = (tl.where(has_m0, m0_xmin_s, (W_s - 1).to(tl.float32)) + 0.5) * (2.0 / W_s.to(tl.float32)) - 1.0
    x_max_n = (tl.where(has_m0, m0_xmax_s, z_f) + 0.5) * (2.0 / W_s.to(tl.float32)) - 1.0
    bb_lo_x = tl.maximum(-lim_x, x_max_n - inv_sx)
    bb_hi_x = tl.minimum(lim_x, x_min_n + inv_sx)
    bb_lo_y = tl.maximum(-lim_y, y_max_n - inv_sy)
    bb_hi_y = tl.minimum(lim_y, y_min_n + inv_sy)
    tx_bb = tl.where(
        bb_lo_x <= bb_hi_x,
        tl.minimum(tl.maximum(cx_n + jx, bb_lo_x), bb_hi_x),
        tl.minimum(tl.maximum(cx_n + jx, -lim_x), lim_x),
    )
    ty_bb = tl.where(
        bb_lo_y <= bb_hi_y,
        tl.minimum(tl.maximum(cy_n + jy, bb_lo_y), bb_hi_y),
        tl.minimum(tl.maximum(cy_n + jy, -lim_y), lim_y),
    )
    tx_zi = tl.minimum(tl.maximum(cx_n + jx, -lim_x), lim_x)
    ty_zi = tl.minimum(tl.maximum(cy_n + jy, -lim_y), lim_y)
    tx_ac_fit = bb_lo_x + u_ac_tx * (bb_hi_x - bb_lo_x)
    ty_ac_fit = bb_lo_y + u_ac_ty * (bb_hi_y - bb_lo_y)
    tx_ac_fb = tl.minimum(tl.maximum(cx_n + (2.0 * u_ac_tx - 1.0) * 0.10, -lim_x), lim_x)
    ty_ac_fb = tl.minimum(tl.maximum(cy_n + (2.0 * u_ac_ty - 1.0) * 0.10, -lim_y), lim_y)
    tx_ac = tl.where(bb_lo_x <= bb_hi_x, tx_ac_fit, tx_ac_fb)
    ty_ac = tl.where(bb_lo_y <= bb_hi_y, ty_ac_fit, ty_ac_fb)
    tx = tl.where(do_ac != 0, tx_ac, tl.where(do_target_center, tl.where(p_sj > 0.0, tx_bb, tx_zi), tx))
    ty = tl.where(do_ac != 0, ty_ac, tl.where(do_target_center, tl.where(p_sj > 0.0, ty_bb, ty_zi), ty))

    cos_ax = tl.where(do_aff != 0, cos_ax, one_f)
    sin_ax = tl.where(do_aff != 0, sin_ax, z_f)
    sin_ay = tl.where(do_aff != 0, sin_ay, z_f)
    cos_ay = tl.where(do_aff != 0, cos_ay, one_f)
    tx = tl.where(do_aff != 0, tx, z_f)
    ty = tl.where(do_aff != 0, ty, z_f)

    do_flip = tl.where((p_hflip > 0.0) & (tl.load(rc + 21) < p_hflip), 1, 0)
    flip_sign = tl.where(do_flip != 0, -one_f, one_f)

    tx_eff = tl.where(do_target_center, tx, flip_sign * tx)
    b00 = flip_sign * cos_ax
    b01 = -sin_ax
    b02 = tx_eff
    b10 = flip_sign * sin_ay
    b11 = cos_ay
    b12 = ty

    # Pro6k P1: Smooth temporal camera-trajectory affine (pan/zoom/roll/shear along quadratic tau_t; t=0 untouched!)
    do_cam = tl.where((p_cam > 0.0) & (T > 1) & (do_b1 == 0) & (_hash_u01_dev(ext_seed, 16) < p_cam), 1, 0)
    cam_curve = (2.0 * _hash_u01_dev(ext_seed, 17) - 1.0) * 0.35
    cam_pan_x = (2.0 * _hash_u01_dev(ext_seed, 18) - 1.0) * 0.24
    cam_pan_y = (2.0 * _hash_u01_dev(ext_seed, 19) - 1.0) * 0.24
    cam_zoom = (2.0 * _hash_u01_dev(ext_seed, 20) - 1.0) * 0.12
    cam_roll = (2.0 * _hash_u01_dev(ext_seed, 21) - 1.0) * (6.0 * 3.141592653589793 / 180.0)
    cam_shx = (2.0 * _hash_u01_dev(ext_seed, 22) - 1.0) * 0.07
    cam_shy = (2.0 * _hash_u01_dev(ext_seed, 23) - 1.0) * 0.07
    t_cam_den = tl.maximum(one_f, (T - 1 + z_i).to(tl.float32))

    want_warp = tl.where((do_aff != 0) | (do_flip != 0) | (do_b1 != 0) | (do_cam != 0), 1, 0)
    is_drift = tl.load(rc + 22) < 0.5
    tx_cum = z_f
    ty_cum = z_f
    log_b1_lo = -0.5978370007556204
    log_b1_hi = 0.6151856390902335
    rot_b1_rad = 12.0 * 3.141592653589793 / 180.0

    for t in range(0, T):
        rbt = rand_bt_ptr + (b * T + t) * _C_N_FRAME_RAND
        dx_b1 = (2.0 * tl.load(rbt + 3) - 1.0) * 0.28
        dy_b1 = (2.0 * tl.load(rbt + 4) - 1.0) * 0.28
        tx_cum = tx_cum + tl.where(do_b1 != 0, dx_b1, z_f)
        ty_cum = ty_cum + tl.where(do_b1 != 0, dy_b1, z_f)

        is_b1_prop = tl.where((do_b1 != 0) & (t >= 1), 1, 0)
        is_cam_prop = tl.where((do_cam != 0) & (t >= 1), 1, 0)
        s_b1 = tl.exp(log_b1_lo + tl.load(rbt + 1) * (log_b1_hi - log_b1_lo))
        s_b1 = tl.where(is_small_t0, tl.maximum(0.85, s_b1), s_b1)
        inv_sb1 = one_f / s_b1
        r_b1 = (2.0 * tl.load(rbt + 2) - 1.0) * rot_b1_rad
        j00 = tl.cos(r_b1) * inv_sb1
        j01 = -tl.sin(r_b1) * inv_sb1
        j10 = tl.sin(r_b1) * inv_sb1
        j11 = tl.cos(r_b1) * inv_sb1
        tx_d = tl.minimum(tl.maximum(tx_cum, -0.72), 0.72)
        ty_d = tl.minimum(tl.maximum(ty_cum, -0.72), 0.72)
        tx_tel = (2.0 * tl.load(rbt + 5) - 1.0) * 0.72
        ty_tel = (2.0 * tl.load(rbt + 6) - 1.0) * 0.72
        j02 = tl.where(is_drift, tx_d, tx_tel)
        j12 = tl.where(is_drift, ty_d, ty_tel)

        u_t = t.to(tl.float32) / t_cam_den
        tau_t = u_t + cam_curve * u_t * (1.0 - u_t)
        inv_sc = one_f / tl.maximum(0.5, one_f + cam_zoom * tau_t)
        ang_c = cam_roll * tau_t
        cc_c = tl.cos(ang_c) * inv_sc
        ss_c = tl.sin(ang_c) * inv_sc
        shx_t = cam_shx * tau_t
        shy_t = cam_shy * tau_t
        k00 = cc_c - ss_c * shy_t
        k01 = cc_c * shx_t - ss_c
        k02 = cam_pan_x * tau_t
        k10 = ss_c + cc_c * shy_t
        k11 = ss_c * shx_t + cc_c
        k12 = cam_pan_y * tau_t

        use_prop = (is_b1_prop != 0) | (is_cam_prop != 0)
        p00 = tl.where(is_b1_prop != 0, j00, k00)
        p01 = tl.where(is_b1_prop != 0, j01, k01)
        p02 = tl.where(is_b1_prop != 0, j02, k02)
        p10 = tl.where(is_b1_prop != 0, j10, k10)
        p11 = tl.where(is_b1_prop != 0, j11, k11)
        p12 = tl.where(is_b1_prop != 0, j12, k12)

        c00 = tl.where(use_prop, b00 * p00 + b01 * p10, b00)
        c01 = tl.where(use_prop, b00 * p01 + b01 * p11, b01)
        c02 = tl.where(use_prop, b00 * p02 + b01 * p12 + b02, b02)
        c10 = tl.where(use_prop, b10 * p00 + b11 * p10, b10)
        c11 = tl.where(use_prop, b10 * p01 + b11 * p11, b11)
        c12 = tl.where(use_prop, b10 * p02 + b11 * p12 + b12, b12)

        mc = m_cand_ptr + (b * T + t) * 6
        tl.store(mc + 0, c00)
        tl.store(mc + 1, c01)
        tl.store(mc + 2, c02)
        tl.store(mc + 3, c10)
        tl.store(mc + 4, c11)
        tl.store(mc + 5, c12)

        oob_mp = tl.where(zoom_out_mean_pad | (is_b1_prop != 0), 1, 0)
        refl_p = tl.where((not zoom_out_mean_pad) & (do_b1 == 0), 1, 0)
        gf = want_warp | (oob_mp << 1) | (do_b1 << 2) | (is_b1_prop << 3) | (refl_p << 4)
        tl.store(geo_flags_ptr + b * T + t, gf)


# =============================================================================
# Stage 0B-2: Exact Bitmask t=0 Warp Survival Counter (0 full-res unpack!)
# =============================================================================


@triton.jit
def _sample_bit_nearest_dev(packed_base, ix_f, iy_f, H_s, W_s, W_p):
    nx = _libdevice.rint(ix_f).to(tl.int32)
    ny = _libdevice.rint(iy_f).to(tl.int32)
    in_b = (nx >= 0) & (nx < W_s) & (ny >= 0) & (ny < H_s)
    b_off = ny * W_p + (nx >> 3)
    byte_v = tl.load(packed_base + tl.where(in_b, b_off, 0), mask=in_b, other=0).to(tl.int32)
    return tl.where(in_b, (byte_v >> (nx & 7)) & 1, 0)


@triton.jit
def _sample_bit_2x2_or_dev(packed_base, ix_f, iy_f, H_s, W_s, W_p):
    x0 = tl.floor(ix_f).to(tl.int32)
    y0 = tl.floor(iy_f).to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    in00 = (x0 >= 0) & (x0 < W_s) & (y0 >= 0) & (y0 < H_s)
    in01 = (x1 >= 0) & (x1 < W_s) & (y0 >= 0) & (y0 < H_s)
    in10 = (x0 >= 0) & (x0 < W_s) & (y1 >= 0) & (y1 < H_s)
    in11 = (x1 >= 0) & (x1 < W_s) & (y1 >= 0) & (y1 < H_s)
    b00 = (tl.load(packed_base + tl.where(in00, y0 * W_p + (x0 >> 3), 0), mask=in00, other=0).to(tl.int32) >> (x0 & 7)) & 1
    b01 = (tl.load(packed_base + tl.where(in01, y0 * W_p + (x1 >> 3), 0), mask=in01, other=0).to(tl.int32) >> (x1 & 7)) & 1
    b10 = (tl.load(packed_base + tl.where(in10, y1 * W_p + (x0 >> 3), 0), mask=in10, other=0).to(tl.int32) >> (x0 & 7)) & 1
    b11 = (tl.load(packed_base + tl.where(in11, y1 * W_p + (x1 >> 3), 0), mask=in11, other=0).to(tl.int32) >> (x1 & 7)) & 1
    return tl.where(in00, b00, 0) | tl.where(in01, b01, 0) | tl.where(in10, b10, 0) | tl.where(in11, b11, 0)


@triton.jit
def _verify_t0_warp_kernel(
    masks_p_ptr,
    t_src_ptr,
    m_cand_ptr,
    geo_flags_ptr,
    t0_cnt_ptr,
    H_s,
    W_s,
    W_p,
    H_o,
    W_o,
    stride_b,
    stride_t,
    T,
    N_SPLITS: tl.constexpr,
    BLOCK_PIX: tl.constexpr,
    IS_DOWNSAMPLE: tl.constexpr,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    gf0 = tl.load(geo_flags_ptr + b * T + 0)
    if (gf0 & 1) == 0:
        return

    t0_src = tl.load(t_src_ptr + b * T + 0)
    m_ptr = m_cand_ptr + (b * T + 0) * 6
    m00 = tl.load(m_ptr + 0)
    m01 = tl.load(m_ptr + 1)
    m02 = tl.load(m_ptr + 2)
    m10 = tl.load(m_ptr + 3)
    m11 = tl.load(m_ptr + 4)
    m12 = tl.load(m_ptr + 5)

    p_base = masks_p_ptr + b * stride_b + t0_src * stride_t
    total_pix = H_o * W_o
    chunk = tl.cdiv(total_pix, N_SPLITS)
    p_start = sp * chunk
    p_end = tl.minimum(total_pix, p_start + chunk)
    inv_wo2 = 2.0 / W_o.to(tl.float32)
    inv_ho2 = 2.0 / H_o.to(tl.float32)
    half_ws = 0.5 * W_s.to(tl.float32)
    half_hs = 0.5 * H_s.to(tl.float32)

    acc = tl.zeros((BLOCK_PIX,), dtype=tl.int32)
    offs = tl.arange(0, BLOCK_PIX)
    p = p_start
    while p < p_end:
        idx = p + offs
        in_p = idx < p_end
        yo = idx // W_o
        xo = idx - yo * W_o
        ux = (xo.to(tl.float32) + 0.5) * inv_wo2 - 1.0
        uy = (yo.to(tl.float32) + 0.5) * inv_ho2 - 1.0
        sx = m00 * ux + m01 * uy + m02
        sy = m10 * ux + m11 * uy + m12
        ix = (sx + 1.0) * half_ws - 0.5
        iy = (sy + 1.0) * half_hs - 0.5
        if IS_DOWNSAMPLE:
            bit = _sample_bit_2x2_or_dev(p_base, ix, iy, H_s, W_s, W_p)
        else:
            bit = _sample_bit_nearest_dev(p_base, ix, iy, H_s, W_s, W_p)
        acc += tl.where(in_p, bit, 0)
        p += BLOCK_PIX

    s = tl.sum(acc)
    if s > 0:
        tl.atomic_add(t0_cnt_ptr + b, s)


# =============================================================================
# Stage 0B-3A & 3B: Parallel per-clip M_base + Overlay/Occ/Photo Finalizers (0 spills!)
# =============================================================================


@triton.jit
def _compose_affine_dev(a00, a01, a02, a10, a11, a12, b00, b01, b02, b10, b11, b12):
    c00 = a00 * b00 + a01 * b10
    c01 = a00 * b01 + a01 * b11
    c02 = a00 * b02 + a01 * b12 + a02
    c10 = a10 * b00 + a11 * b10
    c11 = a10 * b01 + a11 * b11
    c12 = a10 * b02 + a11 * b12 + a12
    return c00, c01, c02, c10, c11, c12


@triton.jit
def _fwd_transform_bbox_dev(
    ymin_s, ymax_s, xmin_s, xmax_s,
    m00, m01, m02, m10, m11, m12,
    H_s, W_s, H_o, W_o,
):
    hs_f = H_s.to(tl.float32)
    ws_f = W_s.to(tl.float32)
    ho_f = H_o.to(tl.float32)
    wo_f = W_o.to(tl.float32)
    has_fg = ymax_s >= ymin_s
    ux0 = (xmin_s + 0.5) * (2.0 / ws_f) - 1.0
    ux1 = (xmax_s + 0.5) * (2.0 / ws_f) - 1.0
    uy0 = (ymin_s + 0.5) * (2.0 / hs_f) - 1.0
    uy1 = (ymax_s + 0.5) * (2.0 / hs_f) - 1.0

    det = m00 * m11 - m01 * m10
    inv_det = 1.0 / tl.where(tl.abs(det) > 1e-6, det, 1.0)
    i00 = m11 * inv_det
    i01 = -m01 * inv_det
    i10 = -m10 * inv_det
    i11 = m00 * inv_det

    dx0, dy0 = ux0 - m02, uy0 - m12
    dx1, dy1 = ux1 - m02, uy0 - m12
    dx2, dy2 = ux0 - m02, uy1 - m12
    dx3, dy3 = ux1 - m02, uy1 - m12

    ox0, oy0 = i00 * dx0 + i01 * dy0, i10 * dx0 + i11 * dy0
    ox1, oy1 = i00 * dx1 + i01 * dy1, i10 * dx1 + i11 * dy1
    ox2, oy2 = i00 * dx2 + i01 * dy2, i10 * dx2 + i11 * dy2
    ox3, oy3 = i00 * dx3 + i01 * dy3, i10 * dx3 + i11 * dy3

    ox_min = tl.minimum(tl.minimum(ox0, ox1), tl.minimum(ox2, ox3))
    ox_max = tl.maximum(tl.maximum(ox0, ox1), tl.maximum(ox2, ox3))
    oy_min = tl.minimum(tl.minimum(oy0, oy1), tl.minimum(oy2, oy3))
    oy_max = tl.maximum(tl.maximum(oy0, oy1), tl.maximum(oy2, oy3))

    in_fov = has_fg & (ox_max >= -1.0) & (ox_min <= 1.0) & (oy_max >= -1.0) & (oy_min <= 1.0)
    px_min = tl.minimum(tl.maximum((tl.minimum(tl.maximum(ox_min, -1.0), 1.0) + 1.0) * (0.5 * wo_f) - 0.5, 0.0), wo_f - 1.0)
    px_max = tl.minimum(tl.maximum((tl.minimum(tl.maximum(ox_max, -1.0), 1.0) + 1.0) * (0.5 * wo_f) - 0.5, 0.0), wo_f - 1.0)
    py_min = tl.minimum(tl.maximum((tl.minimum(tl.maximum(oy_min, -1.0), 1.0) + 1.0) * (0.5 * ho_f) - 0.5, 0.0), ho_f - 1.0)
    py_max = tl.minimum(tl.maximum((tl.minimum(tl.maximum(oy_max, -1.0), 1.0) + 1.0) * (0.5 * ho_f) - 0.5, 0.0), ho_f - 1.0)
    return (
        tl.where(in_fov, py_min, ho_f),
        tl.where(in_fov, py_max, -1.0),
        tl.where(in_fov, px_min, wo_f),
        tl.where(in_fov, px_max, -1.0),
        in_fov,
    )


@triton.jit
def _compute_overlay_bbox_dev(
    stats_i_ptr,
    d_b,
    d_k,
    d_t,
    K,
    T,
    m00,
    m01,
    m02,
    m10,
    m11,
    m12,
    H_s,
    W_s,
    H_o,
    W_o,
):
    """Conservative padded output bbox `(oy0, oy1, ox0, ox1)` for fast tile culling in overlay warp."""
    st = stats_i_ptr + ((d_b * K + d_k) * T + d_t) * 7
    ymin_s = tl.load(st + 1).to(tl.float32)
    ymax_s = tl.load(st + 2).to(tl.float32)
    xmin_s = tl.load(st + 3).to(tl.float32)
    xmax_s = tl.load(st + 4).to(tl.float32)
    has_fg = ymax_s >= ymin_s

    hs_f = H_s.to(tl.float32)
    ws_f = W_s.to(tl.float32)
    ho_f = H_o.to(tl.float32)
    wo_f = W_o.to(tl.float32)

    ux0 = (xmin_s - 1.0 + 0.5) * (2.0 / ws_f) - 1.0
    ux1 = (xmax_s + 1.0 + 0.5) * (2.0 / ws_f) - 1.0
    uy0 = (ymin_s - 1.0 + 0.5) * (2.0 / hs_f) - 1.0
    uy1 = (ymax_s + 1.0 + 0.5) * (2.0 / hs_f) - 1.0

    det = m00 * m11 - m01 * m10
    det_ok = tl.abs(det) > 1e-6
    inv_det = 1.0 / tl.where(det_ok, det, 1.0)
    i00 = m11 * inv_det
    i01 = -m01 * inv_det
    i10 = -m10 * inv_det
    i11 = m00 * inv_det

    dx0, dy0 = ux0 - m02, uy0 - m12
    dx1, dy1 = ux1 - m02, uy0 - m12
    dx2, dy2 = ux0 - m02, uy1 - m12
    dx3, dy3 = ux1 - m02, uy1 - m12

    ox0, oy0 = i00 * dx0 + i01 * dy0, i10 * dx0 + i11 * dy0
    ox1, oy1 = i00 * dx1 + i01 * dy1, i10 * dx1 + i11 * dy1
    ox2, oy2 = i00 * dx2 + i01 * dy2, i10 * dx2 + i11 * dy2
    ox3, oy3 = i00 * dx3 + i01 * dy3, i10 * dx3 + i11 * dy3

    ox_min = tl.minimum(tl.minimum(ox0, ox1), tl.minimum(ox2, ox3))
    ox_max = tl.maximum(tl.maximum(ox0, ox1), tl.maximum(ox2, ox3))
    oy_min = tl.minimum(tl.minimum(oy0, oy1), tl.minimum(oy2, oy3))
    oy_max = tl.maximum(tl.maximum(oy0, oy1), tl.maximum(oy2, oy3))

    px_min = (ox_min + 1.0) * (0.5 * wo_f) - 0.5 - 5.0
    px_max = (ox_max + 1.0) * (0.5 * wo_f) - 0.5 + 5.0
    py_min = (oy_min + 1.0) * (0.5 * ho_f) - 0.5 - 5.0
    py_max = (oy_max + 1.0) * (0.5 * ho_f) - 0.5 + 5.0

    oy_lo = tl.where(has_fg, tl.where(det_ok, py_min, 0.0), 1e9)
    oy_hi = tl.where(has_fg, tl.where(det_ok, py_max, ho_f), -1e9)
    ox_lo = tl.where(has_fg, tl.where(det_ok, px_min, 0.0), 1e9)
    ox_hi = tl.where(has_fg, tl.where(det_ok, px_max, wo_f), -1e9)
    return oy_lo, oy_hi, ox_lo, ox_hi


@triton.jit
def _resolve_mbase_kernel(
    m_cand_ptr,
    geo_flags_ptr,
    t0_cnt_ptr,
    obj_valid_in_ptr,
    probs_ptr,
    m_base_ptr,
    m_eff_ptr,
    src_b_ptr,
    flags_ptr,
    ov_cnt_ptr,
    obj_valid_pre_ptr,
    pix_cnt_ptr,
    mean_rgb_ptr,
    B,
    K,
    T,
    H_s,
    W_s,
    H_o,
    W_o,
    has_obj_valid: tl.constexpr,
    do_training: tl.constexpr,
    has_probs_32: tl.constexpr = True,
):
    b = tl.program_id(0)
    if b >= B:
        return

    z_i = tl.zeros((), dtype=tl.int32)
    z_f = tl.zeros((), dtype=tl.float32)
    one_f = tl.full((), 1.0, dtype=tl.float32)
    min_px_eff = tl.load(probs_ptr + 18)
    do_aa_cfg = (tl.load(probs_ptr + 26) > 0.5) if has_probs_32 else False
    ws_f = (W_s + z_i).to(tl.float32)
    hs_f = (H_s + z_i).to(tl.float32)
    wo_f = tl.maximum(one_f, (W_o + z_i).to(tl.float32))
    ho_f = tl.maximum(one_f, (H_o + z_i).to(tl.float32))

    gf0 = tl.load(geo_flags_ptr + b * T + 0)
    want_w = gf0 & 1
    cnt0 = tl.load(t0_cnt_ptr + b).to(tl.float32)
    keep_w = tl.where((do_training) & (want_w != 0) & (cnt0 >= min_px_eff), 1, 0)

    for t in range(0, T):
        mc = m_cand_ptr + (b * T + t) * 6
        mb = m_base_ptr + (b * T + t) * 6
        me = m_eff_ptr + (b * T + t) * 6
        gf = tl.load(geo_flags_ptr + b * T + t)
        v0 = tl.where(keep_w != 0, tl.load(mc + 0), one_f)
        v1 = tl.where(keep_w != 0, tl.load(mc + 1), z_f)
        v2 = tl.where(keep_w != 0, tl.load(mc + 2), z_f)
        v3 = tl.where(keep_w != 0, tl.load(mc + 3), z_f)
        v4 = tl.where(keep_w != 0, tl.load(mc + 4), one_f)
        v5 = tl.where(keep_w != 0, tl.load(mc + 5), z_f)
        f_keep = tl.where((gf & 2) != 0, _C_FLAG_OOB_MEAN_PAD, 0) | tl.where((gf & 16) != 0, _C_FLAG_REFLECT_PAD, 0)
        # Pro6k W22-AUG-1: 2x2 supersampled bilinear AA whenever effective source stride > 1.20x
        j0x = (ws_f / wo_f) * v0
        j0y = (hs_f / wo_f) * v3
        j1x = (ws_f / ho_f) * v1
        j1y = (hs_f / ho_f) * v4
        j_step = tl.maximum(tl.sqrt(j0x * j0x + j0y * j0y), tl.sqrt(j1x * j1x + j1y * j1y))
        aa_fl = tl.where(do_aa_cfg & (j_step > 1.20), _C_FLAG_AA_DOWNSCALE, 0)
        tl.store(mb + 0, v0)
        tl.store(mb + 1, v1)
        tl.store(mb + 2, v2)
        tl.store(mb + 3, v3)
        tl.store(mb + 4, v4)
        tl.store(mb + 5, v5)
        tl.store(me + 0, v0)
        tl.store(me + 1, v1)
        tl.store(me + 2, v2)
        tl.store(me + 3, v3)
        tl.store(me + 4, v4)
        tl.store(me + 5, v5)
        tl.store(src_b_ptr + b * T + t, b)
        tl.store(flags_ptr + b * T + t, tl.where(keep_w != 0, f_keep, z_i) | aa_fl)
        tl.store(ov_cnt_ptr + b * T + t, z_i)
        tl.store(mean_rgb_ptr + (b * T + t) * 4 + 0, z_f)
        tl.store(mean_rgb_ptr + (b * T + t) * 4 + 1, z_f)
        tl.store(mean_rgb_ptr + (b * T + t) * 4 + 2, z_f)
        tl.store(mean_rgb_ptr + (b * T + t) * 4 + 3, z_f)
        for k in range(0, K):
            tl.store(pix_cnt_ptr + (b * T + t) * K + k, z_i)

    for k in range(0, K):
        if has_obj_valid:
            ov_in = tl.where(tl.load(obj_valid_in_ptr + b * K + k).to(tl.int32) != 0, 1, 0)
        else:
            ov_in = tl.where(k == 0, 1, 0)
        tl.store(obj_valid_pre_ptr + b * K + k, ov_in)


@triton.jit
def _pick_sweep_tex_origin_dev(
    stats_i_ptr,
    t_src_ptr,
    m_base_ptr,
    obj_valid_pre_ptr,
    b,
    t_tex,
    K,
    T,
    H_s,
    W_s,
    H_o,
    W_o,
    tex_w,
    tex_h,
):
    """O(1) 4-corner minimum-FG-overlap same-clip texture patch origin `(tx0, ty0)` (0 pixel reads!)."""
    z_i0 = tl.zeros((), dtype=tl.int32)
    wo_f = (W_o + z_i0).to(tl.float32)
    ho_f = (H_o + z_i0).to(tl.float32)
    ts_tex = tl.load(t_src_ptr + b * T + t_tex)
    bm = m_base_ptr + (b * T + t_tex) * 6
    m00 = tl.load(bm + 0); m01 = tl.load(bm + 1); m02 = tl.load(bm + 2)
    m10 = tl.load(bm + 3); m11 = tl.load(bm + 4); m12 = tl.load(bm + 5)

    fg_y0 = ho_f
    fg_y1 = -1.0
    fg_x0 = wo_f
    fg_x1 = -1.0
    any_fg = tl.zeros((), dtype=tl.int32)
    for kk in range(0, K):
        if tl.load(obj_valid_pre_ptr + b * K + kk) != 0:
            st = stats_i_ptr + ((b * K + kk) * T + ts_tex) * 7
            py0, py1, px0, px1, in_fov = _fwd_transform_bbox_dev(
                tl.load(st + 1).to(tl.float32), tl.load(st + 2).to(tl.float32),
                tl.load(st + 3).to(tl.float32), tl.load(st + 4).to(tl.float32),
                m00, m01, m02, m10, m11, m12, H_s, W_s, H_o, W_o,
            )
            fg_y0 = tl.where(in_fov, tl.minimum(fg_y0, py0), fg_y0)
            fg_y1 = tl.where(in_fov, tl.maximum(fg_y1, py1), fg_y1)
            fg_x0 = tl.where(in_fov, tl.minimum(fg_x0, px0), fg_x0)
            fg_x1 = tl.where(in_fov, tl.maximum(fg_x1, px1), fg_x1)
            any_fg = tl.where(in_fov, 1, any_fg)

    max_tx = tl.maximum(0.0, wo_f - tex_w)
    max_ty = tl.maximum(0.0, ho_f - tex_h)
    best_x = tl.zeros((), dtype=tl.float32)
    best_y = tl.zeros((), dtype=tl.float32)
    best_ov = tl.full((), 1.0e20, dtype=tl.float32)
    for ci in range(0, 4):
        cx = tl.where((ci & 1) == 0, 0.0, max_tx)
        cy = tl.where((ci & 2) == 0, 0.0, max_ty)
        ix0 = tl.maximum(fg_x0, cx)
        ix1 = tl.minimum(fg_x1 + 1.0, cx + tex_w)
        iy0 = tl.maximum(fg_y0, cy)
        iy1 = tl.minimum(fg_y1 + 1.0, cy + tex_h)
        ov = tl.where(any_fg != 0, tl.maximum(0.0, ix1 - ix0) * tl.maximum(0.0, iy1 - iy0), 0.0)
        better = ov < best_ov
        best_ov = tl.where(better, ov, best_ov)
        best_x = tl.where(better, cx, best_x)
        best_y = tl.where(better, cy, best_y)
    return best_x, best_y


@triton.jit
def _plan_occ_sweep_kernel(
    stats_i_ptr,
    masks_p_ptr,
    t_src_ptr,
    valid_tmp_ptr,
    m_base_ptr,
    obj_valid_pre_ptr,
    is_lw_ptr,
    probs_ptr,
    rand_clip_ptr,
    geo_flags_ptr,
    flags_ptr,
    occ_box_ptr,
    B,
    K,
    T,
    H_s,
    W_s,
    W_p,
    H_o,
    W_o,
    mp_sb,
    mp_sk,
    mp_st,
    IS_DOWNSAMPLE: tl.constexpr,
    has_is_lw: tl.constexpr = False,
    has_probs_32: tl.constexpr = True,
):
    """Stage 0B-3b: Pro6k Moving Occluder Sweep planner (`0` spills, `0 B` SMEM, exact post-warp pixel check)."""
    b = tl.program_id(0)
    if b >= B:
        return
    p_sweep = tl.load(probs_ptr + 24)
    if has_is_lw:
        is_lw_b = tl.load(is_lw_ptr + b).to(tl.int32) != 0
        lw_zero_occ = (tl.load(probs_ptr + 29) > 0.5) if has_probs_32 else False
        p_sweep = tl.where(is_lw_b & lw_zero_occ, 0.0, p_sweep)
    if (p_sweep <= 0.0) | (T < 4):
        return
    ext_seed = _seed_ext_dev(rand_clip_ptr + b * _C_N_CLIP_RAND, b)
    if _hash_u01_dev(ext_seed, 0) >= p_sweep:
        return

    z_i = tl.zeros((), dtype=tl.int32)
    z_f = tl.zeros((), dtype=tl.float32)
    one_f = tl.full((), 1.0, dtype=tl.float32)
    hs_f = (H_s + z_i).to(tl.float32)
    ws_f = (W_s + z_i).to(tl.float32)
    ho_f = (H_o + z_i).to(tl.float32)
    wo_f = (W_o + z_i).to(tl.float32)
    hw_src_f = tl.maximum(one_f, hs_f * ws_f)
    hw_out_f = tl.maximum(one_f, ho_f * wo_f)
    px_scale = hw_src_f / hw_out_f
    min_t0_src = 24.0 * px_scale
    max_t0_src = 0.55 * hw_src_f
    min_reapp_src = 12.0 * px_scale

    t0_src_sw = tl.load(t_src_ptr + b * T + 0)
    k_start = tl.minimum(tl.floor(_hash_u01_dev(ext_seed, 1) * (K + z_i).to(tl.float32)).to(tl.int32), K - 1)
    k_sw = tl.full((), -1, dtype=tl.int32)
    for off_k in range(0, K):
        kk = (k_start + off_k) % K
        if (k_sw < 0) & (tl.load(obj_valid_pre_ptr + b * K + kk) != 0):
            a0_k = tl.load(stats_i_ptr + ((b * K + kk) * T + t0_src_sw) * 7 + 0).to(tl.float32)
            if (a0_k >= min_t0_src) & (a0_k <= max_t0_src):
                k_sw = kk
    if k_sw < 0:
        return

    # [P2-P1-3] O(T) one-shot vectorized 8x8 exact post-warp pixel probe (`0` spills, `0 B` SMEM, `0` false positives!)
    inv_wo2 = 2.0 / wo_f
    inv_ho2 = 2.0 / ho_f
    half_ws = 0.5 * ws_f
    half_hs = 0.5 * hs_f
    offs_p = tl.arange(0, 64)
    ry_p = offs_p >> 3
    rx_p = offs_p & 7
    one_i64 = tl.full((), 1, dtype=tl.int64)
    in_ok_mask = tl.zeros((), dtype=tl.int64)
    after_ok_mask = tl.zeros((), dtype=tl.int64)
    for tt in range(1, T):
        if (tt < 62) & (tl.load(valid_tmp_ptr + b * T + tt) != 0):
            ts_tt = tl.load(t_src_ptr + b * T + tt)
            st_tt = stats_i_ptr + ((b * K + k_sw) * T + ts_tt) * 7
            a_tt = tl.load(st_tt + 0).to(tl.float32)
            if a_tt >= min_reapp_src:
                bm_tt = m_base_ptr + (b * T + tt) * 6
                m00 = tl.load(bm_tt + 0); m01 = tl.load(bm_tt + 1); m02 = tl.load(bm_tt + 2)
                m10 = tl.load(bm_tt + 3); m11 = tl.load(bm_tt + 4); m12 = tl.load(bm_tt + 5)
                py0_r, py1_r, px0_r, px1_r, fov_r = _fwd_transform_bbox_dev(
                    tl.load(st_tt + 1).to(tl.float32), tl.load(st_tt + 2).to(tl.float32),
                    tl.load(st_tt + 3).to(tl.float32), tl.load(st_tt + 4).to(tl.float32),
                    m00, m01, m02, m10, m11, m12, H_s, W_s, H_o, W_o,
                )
                if fov_r:
                    y0_i = tl.maximum(z_i, tl.floor(py0_r).to(tl.int32) - 1)
                    y1_i = tl.minimum(H_o - 1, tl.ceil(py1_r).to(tl.int32) + 1)
                    x0_i = tl.maximum(z_i, tl.floor(px0_r).to(tl.int32) - 1)
                    x1_i = tl.minimum(W_o - 1, tl.ceil(px1_r).to(tl.int32) + 1)
                    bh_i = tl.maximum(1, y1_i - y0_i + 1)
                    bw_i = tl.maximum(1, x1_i - x0_i + 1)
                    yo_v = y0_i + ((2 * ry_p + 1) * bh_i) // 16
                    xo_v = x0_i + ((2 * rx_p + 1) * bw_i) // 16
                    ux_v = (xo_v.to(tl.float32) + 0.5) * inv_wo2 - 1.0
                    uy_v = (yo_v.to(tl.float32) + 0.5) * inv_ho2 - 1.0
                    sx_v = m00 * ux_v + m01 * uy_v + m02
                    sy_v = m10 * ux_v + m11 * uy_v + m12
                    ix_v = (sx_v + 1.0) * half_ws - 0.5
                    iy_v = (sy_v + 1.0) * half_hs - 0.5
                    mp_base = masks_p_ptr + b * mp_sb + k_sw * mp_sk + ts_tt * mp_st
                    if IS_DOWNSAMPLE:
                        bit_v = _sample_bit_2x2_or_dev(mp_base, ix_v, iy_v, H_s, W_s, W_p)
                    else:
                        bit_v = _sample_bit_nearest_dev(mp_base, ix_v, iy_v, H_s, W_s, W_p)
                    hits = tl.sum(bit_v)
                    est_px = hits.to(tl.float32) * (bh_i * bw_i).to(tl.float32) * (1.0 / 64.0)
                    bit_tt = one_i64 << tt.to(tl.int64)
                    if (hits >= 1) & (est_px >= 8.0):
                        after_ok_mask = after_ok_mask | bit_tt
                    if (hits >= 1) & (est_px >= 12.0):
                        in_ok_mask = in_ok_mask | bit_tt

    win_lo = tl.where(T < 12, 2, 3)
    win_hi = tl.maximum(win_lo, tl.where(T < 12, tl.minimum(4, T - 2), tl.minimum(6, T - 3)))
    sw_L = tl.minimum(
        win_lo + tl.floor(_hash_u01_dev(ext_seed, 2) * (win_hi - win_lo + 1).to(tl.float32)).to(tl.int32),
        win_hi,
    )
    mid_t = T // 2
    want_cross = _hash_u01_dev(ext_seed, 3) < 0.55
    u_ts_base = _hash_u01_dev(ext_seed, 4)
    best_sc = tl.full((), -1.0, dtype=tl.float32)
    chosen_ts = tl.full((), -1, dtype=tl.int32)
    win_span = (one_i64 << sw_L.to(tl.int64)) - one_i64
    for t_s in range(1, T):
        t_e_c = t_s + sw_L - 1
        if (t_e_c < (T - 1)) & (t_e_c < 61):
            win_bits = win_span << t_s.to(tl.int64)
            after_cnt = tl.minimum(61 - t_e_c, T - 1 - t_e_c).to(tl.int64)
            after_bits = ((one_i64 << after_cnt) - one_i64) << (t_e_c + 1).to(tl.int64)
            is_vw = ((in_ok_mask & win_bits) != 0) & ((after_ok_mask & after_bits) != 0)
            is_cw = is_vw & (T >= 12) & (t_s < mid_t) & (t_e_c >= mid_t)
            u_k = u_ts_base + t_s.to(tl.float32) * 0.61803398875
            u_k = u_k - tl.floor(u_k)
            sc_w = tl.where(is_cw & want_cross, 2.0 + u_k, tl.where(is_vw, 1.0 + u_k, -1.0))
            if sc_w > best_sc:
                best_sc = sc_w
                chosen_ts = t_s
    if chosen_ts < 1:
        return

    chosen_te = chosen_ts + sw_L - 1
    cx_s = 0.5 * (wo_f - 1.0)
    cy_s = 0.5 * (ho_f - 1.0)
    cx_e = cx_s
    cy_e = cy_s
    bw_sum = z_f
    bh_sum = z_f
    n_vis_sw = z_i
    for tt in range(1, T):
        if (tt >= chosen_ts) & (tt <= chosen_te):
            ts_tt = tl.load(t_src_ptr + b * T + tt)
            bm_tt = m_base_ptr + (b * T + tt) * 6
            st_tt = stats_i_ptr + ((b * K + k_sw) * T + ts_tt) * 7
            py0_s, py1_s, px0_s, px1_s, fov_s = _fwd_transform_bbox_dev(
                tl.load(st_tt + 1).to(tl.float32), tl.load(st_tt + 2).to(tl.float32),
                tl.load(st_tt + 3).to(tl.float32), tl.load(st_tt + 4).to(tl.float32),
                tl.load(bm_tt + 0), tl.load(bm_tt + 1), tl.load(bm_tt + 2),
                tl.load(bm_tt + 3), tl.load(bm_tt + 4), tl.load(bm_tt + 5),
                H_s, W_s, H_o, W_o,
            )
            if fov_s:
                cxt = 0.5 * (px0_s + px1_s)
                cyt = 0.5 * (py0_s + py1_s)
                cx_s = tl.where(n_vis_sw == 0, cxt, cx_s)
                cy_s = tl.where(n_vis_sw == 0, cyt, cy_s)
                cx_e = cxt
                cy_e = cyt
                bw_sum = bw_sum + tl.maximum(1.0, px1_s - px0_s + 1.0)
                bh_sum = bh_sum + tl.maximum(1.0, py1_s - py0_s + 1.0)
                n_vis_sw = n_vis_sw + 1
    if n_vis_sw <= 0:
        return

    # Mark bit 5 of geo_flags[b, 0] so _finalize_overlays_and_photo_kernel enforces mutual exclusion with Occ!
    gf0 = tl.load(geo_flags_ptr + b * T + 0)
    tl.store(geo_flags_ptr + b * T + 0, gf0 | 32)

    inv_nv = one_f / n_vis_sw.to(tl.float32)
    bw_sw = tl.maximum(16.0, bw_sum * inv_nv)
    bh_sw = tl.maximum(16.0, bh_sum * inv_nv)
    horiz_sw = _hash_u01_dev(ext_seed, 5) < 0.75
    tilt_rad = (2.0 * _hash_u01_dev(ext_seed, 6) - 1.0) * (22.0 * 3.141592653589793 / 180.0)
    ct_s = tl.cos(tilt_rad)
    st_s = tl.sin(tilt_rad)
    nx_s = tl.where(horiz_sw, ct_s, -st_s)
    ny_s = tl.where(horiz_sw, st_s, ct_s)
    tgt_span = tl.where(horiz_sw, bw_sw, bh_sw)
    ortho_span = tl.where(horiz_sw, bh_sw, bw_sw)
    axis_len = tl.where(horiz_sw, wo_f, ho_f)

    w_lo_s = tl.maximum(8.0, 0.04 * axis_len)
    w_hi_s = tl.maximum(w_lo_s, tl.minimum(0.38 * axis_len, tl.maximum(16.0, 1.35 * tgt_span)))
    strip_w = tl.minimum(tl.maximum(tgt_span * (0.45 + _hash_u01_dev(ext_seed, 7) * 0.60), w_lo_s), w_hi_s)
    half_w = 0.5 * strip_w
    is_fin_s = _hash_u01_dev(ext_seed, 8) < 0.35
    half_len = tl.where(is_fin_s, tl.maximum(24.0, (0.75 + _hash_u01_dev(ext_seed, 9) * 0.70) * ortho_span), 1.0e6)

    dir_sign = tl.where(_hash_u01_dev(ext_seed, 10) < 0.5, -one_f, one_f)
    disp_n = (cx_e - cx_s) * nx_s + (cy_e - cy_s) * ny_s
    dir_sign = tl.where((tl.abs(disp_n) > 4.0) & ((disp_n * dir_sign) > 0.0), -dir_sign, dir_sign)
    sweep_amp = (0.38 + _hash_u01_dev(ext_seed, 11) * 0.34) * (0.5 * tgt_span + half_w)

    tex_is_t0 = _hash_u01_dev(ext_seed, 12) < 0.5
    sw_flags = (
        _C_FLAG_OCC_SWEEP
        | tl.where(tex_is_t0, _C_FLAG_OCC_SWEEP_TEX_T0, 0)
        | tl.where(_hash_u01_dev(ext_seed, 13) < 0.5, _C_FLAG_OCC_SWEEP_FLIP_X, 0)
        | tl.where(_hash_u01_dev(ext_seed, 14) < 0.5, _C_FLAG_OCC_SWEEP_FLIP_Y, 0)
    )
    u_tone = _hash_u01_dev(ext_seed, 15)
    u_bias = (u_tone * 7.1317) - tl.floor(u_tone * 7.1317)
    t_gain = 0.84 + u_tone * 0.32
    t_bias = (2.0 * u_bias - 1.0) * (12.0 / 255.0)
    tex_w = tl.minimum(wo_f, tl.maximum(32.0, ((W_o // 2) + z_i).to(tl.float32)))
    tex_h = tl.minimum(ho_f, tl.maximum(32.0, ((H_o // 2) + z_i).to(tl.float32)))

    tx0_t0 = z_f
    ty0_t0 = z_f
    if tex_is_t0:
        tx0_t0, ty0_t0 = _pick_sweep_tex_origin_dev(
            stats_i_ptr, t_src_ptr, m_base_ptr, obj_valid_pre_ptr,
            b, z_i, K, T, H_s, W_s, H_o, W_o, tex_w, tex_h,
        )

    bcx_0 = cx_s - nx_s * dir_sign * sweep_amp
    bcy_0 = cy_s - ny_s * dir_sign * sweep_amp
    sw_den_f = tl.maximum(one_f, (chosen_te - chosen_ts).to(tl.float32))
    anx = tl.abs(nx_s)
    any_ = tl.abs(ny_s)

    for tt in range(1, T):
        if (tt >= chosen_ts) & (tt <= chosen_te):
            u_sw = (tt - chosen_ts).to(tl.float32) / sw_den_f
            tcx_t = cx_s + u_sw * (cx_e - cx_s)
            tcy_t = cy_s + u_sw * (cy_e - cy_s)
            s_off = (2.0 * u_sw - 1.0) * dir_sign * sweep_amp
            bcx_t = tcx_t + nx_s * s_off
            bcy_t = tcy_t + ny_s * s_off
            sh_x = bcx_t - bcx_0
            sh_y = bcy_t - bcy_0

            if is_fin_s:
                hx_s = anx * half_w + any_ * half_len
                hy_s = any_ * half_w + anx * half_len
                by0_s = tl.minimum(tl.maximum(bcy_t - hy_s, z_f), ho_f - 1.0)
                by1_s = tl.minimum(tl.maximum(bcy_t + hy_s, z_f), ho_f - 1.0)
                bx0_s = tl.minimum(tl.maximum(bcx_t - hx_s, z_f), wo_f - 1.0)
                bx1_s = tl.minimum(tl.maximum(bcx_t + hx_s, z_f), wo_f - 1.0)
            else:
                if anx > 0.5:
                    span_x = (half_w + any_ * ho_f) / tl.maximum(anx, 1e-3)
                    by0_s = z_f
                    by1_s = ho_f - 1.0
                    bx0_s = tl.minimum(tl.maximum(bcx_t - span_x, z_f), wo_f - 1.0)
                    bx1_s = tl.minimum(tl.maximum(bcx_t + span_x, z_f), wo_f - 1.0)
                else:
                    span_y = (half_w + anx * wo_f) / tl.maximum(any_, 1e-3)
                    bx0_s = z_f
                    bx1_s = wo_f - 1.0
                    by0_s = tl.minimum(tl.maximum(bcy_t - span_y, z_f), ho_f - 1.0)
                    by1_s = tl.minimum(tl.maximum(bcy_t + span_y, z_f), ho_f - 1.0)

            if tex_is_t0:
                tx0_f, ty0_f = tx0_t0, ty0_t0
            else:
                tx0_f, ty0_f = _pick_sweep_tex_origin_dev(
                    stats_i_ptr, t_src_ptr, m_base_ptr, obj_valid_pre_ptr,
                    b, tt, K, T, H_s, W_s, H_o, W_o, tex_w, tex_h,
                )

            ob = occ_box_ptr + (b * T + tt) * _C_OCC_BOX_STRIDE
            tl.store(ob + 0, by0_s); tl.store(ob + 1, by1_s)
            tl.store(ob + 2, bx0_s); tl.store(ob + 3, bx1_s)
            tl.store(ob + 4, bcx_t); tl.store(ob + 5, bcy_t)
            tl.store(ob + 6, nx_s); tl.store(ob + 7, ny_s)
            tl.store(ob + 8, half_w); tl.store(ob + 9, half_len)
            tl.store(ob + 10, sh_x); tl.store(ob + 11, sh_y)
            tl.store(ob + 12, tx0_f); tl.store(ob + 13, ty0_f)
            tl.store(ob + 14, t_gain); tl.store(ob + 15, t_bias)
            fl_cur = tl.load(flags_ptr + b * T + tt)
            tl.store(flags_ptr + b * T + tt, fl_cur | sw_flags)


@triton.jit
def _finalize_overlays_and_photo_kernel(
    stats_i_ptr,
    t_src_ptr,
    valid_tmp_ptr,
    m_base_ptr,
    geo_flags_ptr,
    is_lw_ptr,
    probs_ptr,
    rand_clip_ptr,
    rand_bt_ptr,
    m_eff_ptr,
    src_b_ptr,
    flags_ptr,
    ov_cnt_ptr,
    ov_meta_ptr,
    occ_box_ptr,
    cj_meta_ptr,
    obj_valid_pre_ptr,
    morph_meta_ptr,
    B,
    K,
    T,
    H_s,
    W_s,
    H_o,
    W_o,
    occ_min_frames,
    occ_max_frames,
    pj_radius_cap,
    occ_aug_v2: tl.constexpr,
    b1_paste_to_distractor: tl.constexpr,
    do_training: tl.constexpr,
    has_probs_32: tl.constexpr = True,
    clean_occ_pan: tl.constexpr = False,
    has_is_lw: tl.constexpr = False,
):
    b = tl.program_id(0)
    if b >= B:
        return

    z_i = tl.zeros((), dtype=tl.int32)
    z_f = tl.zeros((), dtype=tl.float32)
    one_f = tl.full((), 1.0, dtype=tl.float32)
    hs_f = (H_s + z_i).to(tl.float32)
    ws_f = (W_s + z_i).to(tl.float32)
    ho_f = (H_o + z_i).to(tl.float32)
    wo_f = (W_o + z_i).to(tl.float32)
    min_px_eff = tl.load(probs_ptr + 18)
    do_aa_cfg = (tl.load(probs_ptr + 26) > 0.5) if has_probs_32 else False

    if not do_training:
        for k in range(0, K):
            mm = morph_meta_ptr + (b * K + k) * _C_MORPH_STRIDE
            tl.store(mm + 0, z_f)
            tl.store(mm + 1, z_f)
            tl.store(mm + 2, one_f)
            tl.store(mm + 3, z_f)
            tl.store(mm + 4, one_f)
            tl.store(mm + 5, min_px_eff)
            tl.store(mm + 6, tl.load(obj_valid_pre_ptr + b * K + k).to(tl.float32))
        return

    p_cj = tl.load(probs_ptr + 2)
    p_occ = tl.load(probs_ptr + 4)
    p_cp = tl.load(probs_ptr + 5)
    p_hd = tl.load(probs_ptr + 6)
    p_pfd = tl.load(probs_ptr + 13)
    p_bl = tl.load(probs_ptr + 14)
    p_pj = tl.load(probs_ptr + 15)
    p_ppd = tl.load(probs_ptr + 16)
    eff_pj_rad = tl.minimum(tl.maximum(one_f, tl.load(probs_ptr + 17)), pj_radius_cap.to(tl.float32))
    p_b1_occ = tl.load(probs_ptr + 20)
    p_b1_dp = tl.load(probs_ptr + 21)
    p_b1_mo = tl.load(probs_ptr + 22)
    is_lw_b = (tl.load(is_lw_ptr + b).to(tl.int32) != 0) if has_is_lw else False
    if has_is_lw:
        lw_zero_occ = (tl.load(probs_ptr + 29) > 0.5) if has_probs_32 else False
        p_occ = tl.where(is_lw_b & lw_zero_occ, z_f, p_occ)

    two_pi = 6.283185307179586
    rc = rand_clip_ptr + b * _C_N_CLIP_RAND
    gf0 = tl.load(geo_flags_ptr + b * T + 0)
    do_b1 = tl.where((gf0 & 4) != 0, 1, 0)
    do_sweep = tl.where((gf0 & 32) != 0, 1, 0)
    donor_b = tl.where(B > 1, (b + 1) % B, b)

    # Gen 10 B1-MultiObj Paste slot search
    free_k = tl.full((), -1, dtype=tl.int32)
    if (K >= 2) & (B > 1) & (p_b1_mo > 0.0):
        for kk in range(1, K):
            free_k = tl.where((free_k < 0) & (tl.load(obj_valid_pre_ptr + b * K + kk) == 0), kk, free_k)
    do_mo_paste = tl.where((free_k > 0) & (tl.load(rc + 50) < p_b1_mo), 1, 0)
    if do_mo_paste != 0:
        tl.store(obj_valid_pre_ptr + b * K + free_k, 1)

    # Overlay Slot A: Copy-Paste OR B1-MultiObj Paste
    do_cp = tl.where((p_cp > 0.0) & (B > 1) & (do_mo_paste == 0) & (tl.load(rc + 23) < p_cp), 1, 0)
    if (do_cp != 0) | (do_mo_paste != 0):
        s_cp = tl.where(do_mo_paste != 0, 0.65 + tl.load(rc + 24) * 0.70, 0.75 + tl.load(rc + 24) * 0.40)
        inv_s_cp = one_f / s_cp
        tx_cp = (2.0 * tl.load(rc + 25) - 1.0) * 0.45
        ty_cp = (2.0 * tl.load(rc + 26) - 1.0) * 0.45
        dist_fl = _C_OV_FLAG_UNION_DIST if b1_paste_to_distractor else _C_OV_FLAG_CLEAR_DIST
        for t in range(0, T):
            dm_ptr = m_base_ptr + (donor_b * T + t) * 6
            c00, c01, c02, c10, c11, c12 = _compose_affine_dev(
                tl.load(dm_ptr + 0), tl.load(dm_ptr + 1), tl.load(dm_ptr + 2),
                tl.load(dm_ptr + 3), tl.load(dm_ptr + 4), tl.load(dm_ptr + 5),
                inv_s_cp, z_f, tx_cp, z_f, inv_s_cp, ty_cp,
            )
            cnt = tl.load(ov_cnt_ptr + b * T + t)
            if cnt < _C_MAX_OVERLAYS:
                ov = ov_meta_ptr + ((b * T + t) * _C_MAX_OVERLAYS + cnt) * _C_OV_STRIDE
                tl.store(ov + 0, c00); tl.store(ov + 1, c01); tl.store(ov + 2, c02)
                tl.store(ov + 3, c10); tl.store(ov + 4, c11); tl.store(ov + 5, c12)
                tl.store(ov + 6, donor_b.to(tl.float32))
                tl.store(ov + 7, tl.load(t_src_ptr + donor_b * T + t).to(tl.float32))
                tl.store(ov + 8, z_f)
                tl.store(ov + 9, one_f); tl.store(ov + 10, one_f); tl.store(ov + 11, one_f)
                tl.store(ov + 12, tl.where(do_mo_paste != 0, free_k, -1).to(tl.float32))
                ov_fl = tl.where(t == 0, _C_OV_FLAG_T0_GUARD, 0) | tl.where(do_mo_paste != 0, _C_OV_FLAG_IS_MO_PASTE, dist_fl)
                tl.store(ov + 13, ov_fl.to(tl.float32))
                tl.store(ov + 14, z_f)
                tl.store(ov_cnt_ptr + b * T + t, cnt + 1)

    # Overlay Slot B: Self-Clone ("Evil Twin")
    do_twin = tl.where((p_hd > 0.0) & (tl.load(rc + 27) < p_hd), 1, 0)
    if do_twin != 0:
        ang_tw = tl.load(rc + 28) * two_pi
        rad_tw = 0.20 + tl.load(rc + 29) * 0.22
        tx0_tw = rad_tw * tl.cos(ang_tw)
        ty0_tw = rad_tw * tl.sin(ang_tw)
        vx_tw = (2.0 * tl.load(rc + 30) - 1.0) * 0.06
        vy_tw = (2.0 * tl.load(rc + 31) - 1.0) * 0.06
        inv_s_tw = one_f / (0.85 + tl.load(rc + 32) * 0.30)
        flip_tw = tl.where(tl.load(rc + 33) < 0.5, -one_f, one_f)
        gain_r = 0.90 + tl.load(rc + 34) * 0.20
        gain_g = 0.90 + tl.load(rc + 35) * 0.20
        gain_b = 0.90 + tl.load(rc + 36) * 0.20
        is_popin = tl.load(rc + 37) < 0.5
        t_den = tl.maximum(one_f, (T - 1).to(tl.float32))
        dist_fl_tw = _C_OV_FLAG_UNION_DIST if b1_paste_to_distractor else _C_OV_FLAG_CLEAR_DIST
        for t in range(0, T):
            if (not is_popin) | (t >= 1):
                tf = t.to(tl.float32) / t_den
                bm_ptr = m_base_ptr + (b * T + t) * 6
                c00, c01, c02, c10, c11, c12 = _compose_affine_dev(
                    tl.load(bm_ptr + 0), tl.load(bm_ptr + 1), tl.load(bm_ptr + 2),
                    tl.load(bm_ptr + 3), tl.load(bm_ptr + 4), tl.load(bm_ptr + 5),
                    flip_tw * inv_s_tw, z_f, tx0_tw + vx_tw * tf, z_f, inv_s_tw, ty0_tw + vy_tw * tf,
                )
                cnt = tl.load(ov_cnt_ptr + b * T + t)
                if cnt < _C_MAX_OVERLAYS:
                    ov = ov_meta_ptr + ((b * T + t) * _C_MAX_OVERLAYS + cnt) * _C_OV_STRIDE
                    tl.store(ov + 0, c00); tl.store(ov + 1, c01); tl.store(ov + 2, c02)
                    tl.store(ov + 3, c10); tl.store(ov + 4, c11); tl.store(ov + 5, c12)
                    tl.store(ov + 6, b.to(tl.float32))
                    tl.store(ov + 7, tl.load(t_src_ptr + b * T + t).to(tl.float32))
                    tl.store(ov + 8, z_f)
                    tl.store(ov + 9, gain_r); tl.store(ov + 10, gain_g); tl.store(ov + 11, gain_b)
                    tl.store(ov + 12, -one_f)
                    tl.store(ov + 13, (tl.where(t == 0, _C_OV_FLAG_T0_GUARD, 0) | dist_fl_tw).to(tl.float32))
                    tl.store(ov + 14, z_f)
                    tl.store(ov_cnt_ptr + b * T + t, cnt + 1)

    # Overlay Slot C: Gen 9 B1 Distractor Paste
    do_b1_dp = tl.where((do_b1 != 0) & (B > 1) & (tl.load(rc + 38) < p_b1_dp), 1, 0)
    if do_b1_dp != 0:
        dp_popin = tl.load(rc + 39) < 0.5
        dist_fl_dp = _C_OV_FLAG_UNION_DIST if b1_paste_to_distractor else _C_OV_FLAG_CLEAR_DIST
        if clean_occ_pan:
            # [Patch-P6C] Smooth linear-velocity trajectory `(tx0 + vx*t, ty0 + vy*t)` with constant scale
            # instead of per-frame random teleportation.
            rbt0 = rand_bt_ptr + (b * T + 0) * _C_N_FRAME_RAND
            rbt1 = rand_bt_ptr + (b * T + tl.minimum(1, T - 1)) * _C_N_FRAME_RAND
            inv_s_dp0 = one_f / (0.65 + tl.load(rbt0 + 7) * 0.65)
            tx0_dp = (2.0 * tl.load(rbt0 + 8) - 1.0) * 0.45
            ty0_dp = (2.0 * tl.load(rbt0 + 9) - 1.0) * 0.45
            t_den_dp = tl.maximum(one_f, (T - 1).to(tl.float32))
            vx_dp = ((2.0 * tl.load(rbt1 + 8) - 1.0) * 0.30) / t_den_dp
            vy_dp = ((2.0 * tl.load(rbt1 + 9) - 1.0) * 0.30) / t_den_dp
        for t in range(0, T):
            if (not dp_popin) | (t >= 1):
                if clean_occ_pan:
                    inv_s_dp = inv_s_dp0
                    tf_dp = t.to(tl.float32)
                    tx_dp = tx0_dp + vx_dp * tf_dp
                    ty_dp = ty0_dp + vy_dp * tf_dp
                else:
                    rbt = rand_bt_ptr + (b * T + t) * _C_N_FRAME_RAND
                    inv_s_dp = one_f / (0.65 + tl.load(rbt + 7) * 0.65)
                    tx_dp = (2.0 * tl.load(rbt + 8) - 1.0) * 0.55
                    ty_dp = (2.0 * tl.load(rbt + 9) - 1.0) * 0.55
                dm_ptr = m_base_ptr + (donor_b * T + t) * 6
                c00, c01, c02, c10, c11, c12 = _compose_affine_dev(
                    tl.load(dm_ptr + 0), tl.load(dm_ptr + 1), tl.load(dm_ptr + 2),
                    tl.load(dm_ptr + 3), tl.load(dm_ptr + 4), tl.load(dm_ptr + 5),
                    inv_s_dp, z_f, tx_dp, z_f, inv_s_dp, ty_dp,
                )
                cnt = tl.load(ov_cnt_ptr + b * T + t)
                if cnt < _C_MAX_OVERLAYS:
                    ov = ov_meta_ptr + ((b * T + t) * _C_MAX_OVERLAYS + cnt) * _C_OV_STRIDE
                    tl.store(ov + 0, c00); tl.store(ov + 1, c01); tl.store(ov + 2, c02)
                    tl.store(ov + 3, c10); tl.store(ov + 4, c11); tl.store(ov + 5, c12)
                    tl.store(ov + 6, donor_b.to(tl.float32))
                    tl.store(ov + 7, tl.load(t_src_ptr + donor_b * T + t).to(tl.float32))
                    tl.store(ov + 8, z_f)
                    tl.store(ov + 9, one_f); tl.store(ov + 10, one_f); tl.store(ov + 11, one_f)
                    tl.store(ov + 12, -one_f)
                    tl.store(ov + 13, (tl.where(t == 0, _C_OV_FLAG_T0_GUARD, 0) | dist_fl_dp).to(tl.float32))
                    tl.store(ov + 14, z_f)
                    tl.store(ov_cnt_ptr + b * T + t, cnt + 1)

    # 5. Synthetic Occlusion & Reappearance (mutually exclusive with Moving Occluder Sweep!)
    if (do_sweep == 0) & ((p_occ > 0.0) | (do_b1 != 0)) & (T > 1):
        do_occ_clip = tl.where((p_occ > 0.0) & (tl.load(rc + 40) < p_occ), 1, 0)
        k_lo = tl.maximum(1, tl.minimum(occ_min_frames, T - 1))
        k_hi = tl.maximum(k_lo, tl.minimum(occ_max_frames, T - 1))
        k_run = tl.minimum(k_lo + tl.floor(tl.load(rc + 41) * (k_hi - k_lo + 1).to(tl.float32)).to(tl.int32), k_hi)
        u_start = tl.load(rc + 42)
        t_start = 1 + tl.floor(u_start * tl.maximum(1, T - k_run).to(tl.float32)).to(tl.int32)

        already_abs = z_i
        for tt in range(1, T):
            ts_tt = tl.load(t_src_ptr + b * T + tt)
            v_tt = tl.load(valid_tmp_ptr + b * T + tt)
            # `v_tt == 1` iff frame is valid AND has >= 1 unignored pixel (`v_tt == 3` marks 100%-ignore frames!)
            already_abs = tl.where(
                (v_tt == 1) & (tl.load(stats_i_ptr + ((b * K + 0) * T + ts_tt) * 7 + 0) == 0),
                1,
                already_abs,
            )
        do_b1_occ = tl.where((already_abs == 0) & (tl.load(rc + 43) < p_b1_occ), 1, 0)
        if has_probs_32:
            skip_occ_if_abs = tl.load(probs_ptr + 28) > 0.5
            if has_is_lw:
                lw_skip_abs = tl.load(probs_ptr + 30) > 0.5
                skip_occ_if_abs = skip_occ_if_abs | (is_lw_b & lw_skip_abs)
            do_occ_clip = tl.where(skip_occ_if_abs & (already_abs != 0), 0, do_occ_clip)
        k_b1_hi = tl.maximum(1, tl.minimum(3, T - 2))
        k_b1 = tl.minimum(1 + tl.floor(tl.load(rc + 41) * k_b1_hi.to(tl.float32)).to(tl.int32), k_b1_hi)
        t_st_b1 = 1 + tl.floor(u_start * tl.maximum(1, T - 1 - k_b1).to(tl.float32)).to(tl.int32)

        do_occ_clip = tl.where(do_b1 != 0, do_b1_occ, do_occ_clip)
        k_run = tl.where(do_b1 != 0, k_b1, k_run)
        t_start = tl.where(do_b1 != 0, t_st_b1, t_start)

        if do_occ_clip != 0:
            mode_u = tl.load(rc + 44)
            use_v2 = occ_aug_v2 | ((do_b1 != 0) & (p_occ <= 0.0))
            is_m1 = use_v2 & (mode_u < 0.40)
            is_m2 = use_v2 & tl.where(do_b1 != 0, mode_u >= 0.40, (mode_u >= 0.40) & (mode_u < 0.75))
            is_pan = tl.load(rc + 45) < 0.5
            use_same_bg = tl.load(rc + 46) < 0.5
            tgt_mult = 1.15 + tl.load(rc + 47) * 0.70
            ang_sw = tl.load(rc + 48) * two_pi
            pan_mx = 0.65 + tl.load(rc + 49) * 0.30
            pan_my = 0.65 + tl.load(rc + 51) * 0.30
            t_mid = t_start.to(tl.float32) + 0.5 * (k_run.to(tl.float32) - 1.0)
            sw_den = tl.maximum(one_f, 0.5 * k_run.to(tl.float32))
            inv_wm1 = 2.0 / tl.maximum(one_f, wo_f - 1.0)
            inv_hm1 = 2.0 / tl.maximum(one_f, ho_f - 1.0)

            for t in range(1, T):
                if (t >= t_start) & (t < t_start + k_run):
                    ts_t = tl.load(t_src_ptr + b * T + t)
                    bm_ptr = m_base_ptr + (b * T + t) * 6
                    bm00 = tl.load(bm_ptr + 0); bm01 = tl.load(bm_ptr + 1); bm02 = tl.load(bm_ptr + 2)
                    bm10 = tl.load(bm_ptr + 3); bm11 = tl.load(bm_ptr + 4); bm12 = tl.load(bm_ptr + 5)

                    st_t = stats_i_ptr + ((b * K + 0) * T + ts_t) * 7
                    py0, py1, px0, px1, has_fg = _fwd_transform_bbox_dev(
                        tl.load(st_t + 1).to(tl.float32), tl.load(st_t + 2).to(tl.float32),
                        tl.load(st_t + 3).to(tl.float32), tl.load(st_t + 4).to(tl.float32),
                        bm00, bm01, bm02, bm10, bm11, bm12, H_s, W_s, H_o, W_o,
                    )
                    bh = tl.maximum(16.0, py1 - py0 + 1.0)
                    bw = tl.maximum(16.0, px1 - px0 + 1.0)
                    nx_t = tl.where(has_fg, 0.5 * (px0 + px1), 0.5 * (wo_f - 1.0)) * inv_wm1 - 1.0
                    ny_t = tl.where(has_fg, 0.5 * (py0 + py1), 0.5 * (ho_f - 1.0)) * inv_hm1 - 1.0

                    if is_m1:
                        if B > 1:
                            dt_src = tl.load(t_src_ptr + donor_b * T + t)
                            d_area = tl.load(stats_i_ptr + ((donor_b * K + 0) * T + dt_src) * 7 + 0)
                            eff_dt_slot = tl.where(d_area > 0, t, 0)
                            eff_dt_src = tl.load(t_src_ptr + donor_b * T + eff_dt_slot)
                            dm_ptr = m_base_ptr + (donor_b * T + eff_dt_slot) * 6
                            dm00 = tl.load(dm_ptr + 0); dm01 = tl.load(dm_ptr + 1); dm02 = tl.load(dm_ptr + 2)
                            dm10 = tl.load(dm_ptr + 3); dm11 = tl.load(dm_ptr + 4); dm12 = tl.load(dm_ptr + 5)
                            dst_t = stats_i_ptr + ((donor_b * K + 0) * T + eff_dt_src) * 7
                            dy0, dy1, dx0, dx1, d_ok = _fwd_transform_bbox_dev(
                                tl.load(dst_t + 1).to(tl.float32), tl.load(dst_t + 2).to(tl.float32),
                                tl.load(dst_t + 3).to(tl.float32), tl.load(dst_t + 4).to(tl.float32),
                                dm00, dm01, dm02, dm10, dm11, dm12, H_s, W_s, H_o, W_o,
                            )
                            dbh = tl.maximum(16.0, dy1 - dy0 + 1.0)
                            dbw = tl.maximum(16.0, dx1 - dx0 + 1.0)
                            nx_d = tl.where(d_ok, 0.5 * (dx0 + dx1), 0.5 * (wo_f - 1.0)) * inv_wm1 - 1.0
                            ny_d = tl.where(d_ok, 0.5 * (dy0 + dy1), 0.5 * (ho_f - 1.0)) * inv_hm1 - 1.0
                            inv_s_m1 = one_f / tl.minimum(tl.maximum(tl.maximum((bw * tgt_mult) / dbw, (bh * tgt_mult) / dbh), 0.5), 2.5)
                            sw_prog = tl.minimum(tl.maximum((t.to(tl.float32) - t_mid) / sw_den, -1.0), 1.0)
                            max_side_n = tl.maximum(bh / ho_f, bw / wo_f) * 2.0
                            des_x = nx_t + tl.cos(ang_sw) * sw_prog * 0.55 * max_side_n
                            des_y = ny_t + tl.sin(ang_sw) * sw_prog * 0.55 * max_side_n
                            c00, c01, c02, c10, c11, c12 = _compose_affine_dev(
                                dm00, dm01, dm02, dm10, dm11, dm12,
                                inv_s_m1, z_f, nx_d - inv_s_m1 * des_x,
                                z_f, inv_s_m1, ny_d - inv_s_m1 * des_y,
                            )
                            cnt = tl.load(ov_cnt_ptr + b * T + t)
                            if cnt < _C_MAX_OVERLAYS:
                                ov = ov_meta_ptr + ((b * T + t) * _C_MAX_OVERLAYS + cnt) * _C_OV_STRIDE
                                tl.store(ov + 0, c00); tl.store(ov + 1, c01); tl.store(ov + 2, c02)
                                tl.store(ov + 3, c10); tl.store(ov + 4, c11); tl.store(ov + 5, c12)
                                tl.store(ov + 6, donor_b.to(tl.float32))
                                tl.store(ov + 7, eff_dt_src.to(tl.float32))
                                tl.store(ov + 8, z_f)
                                tl.store(ov + 9, one_f); tl.store(ov + 10, one_f); tl.store(ov + 11, one_f)
                                tl.store(ov + 12, -one_f)
                                tl.store(ov + 13, tl.full((), 4.0, dtype=tl.float32))
                                tl.store(ov + 14, z_f)
                                tl.store(ov_cnt_ptr + b * T + t, cnt + 1)
                    elif is_m2:
                        me_ptr = m_eff_ptr + (b * T + t) * 6
                        fl_cur = tl.load(flags_ptr + b * T + t)
                        if clean_occ_pan:
                            # [Patch-P6C] Clean Occ M2 pan: restrict `is_pan` to a single-axis shift that is
                            # mathematically verified to move the full object OOB with <=42.5% single-axis gray band
                            # (avoiding 64-73% double-axis gray rectangles); otherwise fall back cleanly to donor cutaway.
                            bx0_n = (px0 + 0.5) * (2.0 / wo_f) - 1.0
                            bx1_n = (px1 + 0.5) * (2.0 / wo_f) - 1.0
                            by0_n = (py0 + 0.5) * (2.0 / ho_f) - 1.0
                            by1_n = (py1 + 0.5) * (2.0 / ho_f) - 1.0
                            need_x = tl.where(nx_t >= 0.0, 1.0 - bx0_n, 1.0 + bx1_n) + 0.06
                            need_y = tl.where(ny_t >= 0.0, 1.0 - by0_n, 1.0 + by1_n) + 0.06
                            use_x_pan = need_x <= need_y
                            best_shift = tl.minimum(need_x, need_y)
                            base_lin_norm = tl.maximum(
                                tl.abs(bm00) + tl.abs(bm01),
                                tl.abs(bm10) + tl.abs(bm11),
                            )
                            do_pan_eff = is_pan & has_fg & (best_shift <= 0.85) & (base_lin_norm <= 1.15)
                            dx_pan = tl.where(use_x_pan, tl.where(nx_t >= 0.0, -need_x, need_x), z_f)
                            dy_pan = tl.where(use_x_pan, z_f, tl.where(ny_t >= 0.0, -need_y, need_y))
                        else:
                            do_pan_eff = is_pan
                            dx_pan = tl.where(nx_t >= 0.0, -pan_mx, pan_mx)
                            dy_pan = tl.where(ny_t >= 0.0, -pan_my, pan_my)
                        if do_pan_eff:
                            p00, p01, p02, p10, p11, p12 = _compose_affine_dev(
                                bm00, bm01, bm02, bm10, bm11, bm12,
                                one_f, z_f, dx_pan,
                                z_f, one_f, dy_pan,
                            )
                            tl.store(me_ptr + 0, p00); tl.store(me_ptr + 1, p01); tl.store(me_ptr + 2, p02)
                            tl.store(me_ptr + 3, p10); tl.store(me_ptr + 4, p11); tl.store(me_ptr + 5, p12)
                            tl.store(ov_cnt_ptr + b * T + t, z_i)
                            want_mp = (do_b1 != 0) | ((tl.load(geo_flags_ptr + b * T + t) & 2) != 0)
                            tl.store(flags_ptr + b * T + t, tl.where(want_mp, (fl_cur | _C_FLAG_OOB_MEAN_PAD) & (~_C_FLAG_REFLECT_PAD), fl_cur))
                        elif B > 1:
                            # [SU-2] Donor cutaway strictly requires a distinct cross-clip donor (B > 1).
                            # When B == 1 and pan is unavailable/rejected, preserve the original frame & GT masks
                            # instead of turning a 180-deg rotated self-copy into a supervised negative!
                            dm_ptr = m_base_ptr + (donor_b * T + t) * 6
                            dm00 = tl.load(dm_ptr + 0)
                            dm01 = tl.load(dm_ptr + 1)
                            dm10 = tl.load(dm_ptr + 3)
                            dm11 = tl.load(dm_ptr + 4)
                            tl.store(me_ptr + 0, dm00)
                            tl.store(me_ptr + 1, dm01)
                            tl.store(me_ptr + 2, tl.load(dm_ptr + 2))
                            tl.store(me_ptr + 3, dm10)
                            tl.store(me_ptr + 4, dm11)
                            tl.store(me_ptr + 5, tl.load(dm_ptr + 5))
                            tl.store(src_b_ptr + b * T + t, donor_b)
                            tl.store(ov_cnt_ptr + b * T + t, z_i)
                            # [P2-P2-2] Recompute _C_FLAG_AA_DOWNSCALE from read-only donor m_base (0 cross-CTA race!)
                            if has_probs_32:
                                d_j0x = (ws_f / wo_f) * dm00
                                d_j0y = (hs_f / wo_f) * dm10
                                d_j1x = (ws_f / ho_f) * dm01
                                d_j1y = (hs_f / ho_f) * dm11
                                d_j_step = tl.maximum(
                                    tl.sqrt(d_j0x * d_j0x + d_j0y * d_j0y),
                                    tl.sqrt(d_j1x * d_j1x + d_j1y * d_j1y),
                                )
                                fl_m2 = (fl_cur & (~_C_FLAG_AA_DOWNSCALE)) | _C_FLAG_ZERO_MASKS
                                fl_m2 = tl.where(do_aa_cfg & (d_j_step > 1.20), fl_m2 | _C_FLAG_AA_DOWNSCALE, fl_m2)
                                tl.store(flags_ptr + b * T + t, fl_m2)
                            else:
                                tl.store(flags_ptr + b * T + t, fl_cur | _C_FLAG_ZERO_MASKS)
                    else:
                        rbt = rand_bt_ptr + (b * T + t) * _C_N_FRAME_RAND
                        by0 = tl.minimum(tl.maximum(py0 - ((0.15 + tl.load(rbt + 10) * 0.25) * bh + 6.0), z_f), ho_f - 1.0)
                        by1 = tl.minimum(tl.maximum(py1 + ((0.15 + tl.load(rbt + 11) * 0.25) * bh + 6.0), z_f), ho_f - 1.0)
                        bx0 = tl.minimum(tl.maximum(px0 - ((0.15 + tl.load(rbt + 12) * 0.25) * bw + 6.0), z_f), wo_f - 1.0)
                        bx1 = tl.minimum(tl.maximum(px1 + ((0.15 + tl.load(rbt + 13) * 0.25) * bw + 6.0), z_f), wo_f - 1.0)
                        ob = occ_box_ptr + (b * T + t) * _C_OCC_BOX_STRIDE
                        tl.store(ob + 0, by0); tl.store(ob + 1, by1); tl.store(ob + 2, bx0); tl.store(ob + 3, bx1)
                        tl.store(ob + 4, donor_b.to(tl.float32))
                        tl.store(ob + 5, tl.load(t_src_ptr + donor_b * T + t).to(tl.float32))
                        dm_ptr = m_base_ptr + (donor_b * T + t) * 6
                        tl.store(ob + 6, tl.load(dm_ptr + 0)); tl.store(ob + 7, tl.load(dm_ptr + 1)); tl.store(ob + 8, tl.load(dm_ptr + 2))
                        tl.store(ob + 9, tl.load(dm_ptr + 3)); tl.store(ob + 10, tl.load(dm_ptr + 4)); tl.store(ob + 11, tl.load(dm_ptr + 5))
                        tl.store(ob + 12, tl.where(has_fg, one_f, z_f))
                        # [ASTRA-P1-11] Never set _C_FLAG_ZERO_MASKS for local occ boxes: preserve masks outside the
                        # box and preserve all sibling/ignore/distractor labels untouched when ob[12]==0 (no box drawn).
                        # [SU-2] On singleton B == 1, always use same-frame background patch instead of self-donor.
                        fl_cur = tl.load(flags_ptr + b * T + t) | _C_FLAG_OCC_BOX
                        tl.store(flags_ptr + b * T + t, tl.where(use_v2 & (use_same_bg | (B == 1)), fl_cur | _C_FLAG_OCC_BOX_SAME_BG, fl_cur))

    # Single-call-site overlay bbox computation (0 spills in _finalize_overlays_and_photo_kernel!)
    for t in range(0, T):
        n_ov_t = tl.load(ov_cnt_ptr + b * T + t)
        for oi in range(0, n_ov_t):
            ov = ov_meta_ptr + ((b * T + t) * _C_MAX_OVERLAYS + oi) * _C_OV_STRIDE
            by0, by1, bx0, bx1 = _compute_overlay_bbox_dev(
                stats_i_ptr,
                tl.load(ov + 6).to(tl.int32),
                tl.load(ov + 8).to(tl.int32),
                tl.load(ov + 7).to(tl.int32),
                K,
                T,
                tl.load(ov + 0),
                tl.load(ov + 1),
                tl.load(ov + 2),
                tl.load(ov + 3),
                tl.load(ov + 4),
                tl.load(ov + 5),
                H_s,
                W_s,
                H_o,
                W_o,
            )
            tl.store(ov + 15, by0)
            tl.store(ov + 16, by1)
            tl.store(ov + 17, bx0)
            tl.store(ov + 18, bx1)
            tl.store(ov + 13, (tl.load(ov + 13).to(tl.int32) | _C_OV_FLAG_HAS_BBOX).to(tl.float32))

    # 6. Photometric CJ + PFD + Blur
    do_cj = tl.where((p_cj > 0.0) & (tl.load(rc + 52) < p_cj), 1, 0)
    bri = 0.80 + tl.load(rc + 53) * 0.40
    con = 0.80 + tl.load(rc + 54) * 0.40
    sat = 0.75 + tl.load(rc + 55) * 0.50

    do_pfd = tl.where((p_pfd > 0.0) & (T > 1) & (tl.load(rc + 56) < p_pfd), 1, 0)
    do_bl = tl.where((p_bl > 0.0) & (T > 1) & (tl.load(rc + 57) < p_bl), 1, 0)
    max_k_bl = tl.minimum(3, tl.maximum(1, T - 1))
    k_bl = tl.minimum(1 + tl.floor(tl.load(rc + 58) * max_k_bl.to(tl.float32)).to(tl.int32), max_k_bl)

    for t in range(0, T):
        rbt = rand_bt_ptr + (b * T + t) * _C_N_FRAME_RAND
        drift_t = 0.95 + tl.load(rbt + 14) * 0.10
        cj_p = cj_meta_ptr + (b * T + t) * _C_CJ_STRIDE
        tl.store(cj_p + 0, bri * drift_t)
        tl.store(cj_p + 1, con)
        tl.store(cj_p + 2, sat)
        u_g = tl.load(rbt + 15)
        u_g2 = (u_g * 7.1317) - tl.floor(u_g * 7.1317)
        u_g3 = (u_g * 13.719) - tl.floor(u_g * 13.719)
        u_c = (u_g * 23.311) - tl.floor(u_g * 23.311)
        tl.store(cj_p + 3, 0.92 + u_g * 0.16)
        tl.store(cj_p + 4, 0.92 + u_g2 * 0.16)
        tl.store(cj_p + 5, 0.92 + u_g3 * 0.16)
        tl.store(cj_p + 6, 0.90 + u_c * 0.20)

        fl_cur = tl.load(flags_ptr + b * T + t)
        fl_cur = tl.where(do_cj != 0, fl_cur | _C_FLAG_DO_CJ, fl_cur)
        fl_cur = tl.where((do_pfd != 0) & (t >= 1), fl_cur | _C_FLAG_DO_PFD, fl_cur)
        if (do_bl != 0) & (t >= 1):
            sc_t = tl.load(rand_bt_ptr + (b * T + t) * _C_N_FRAME_RAND + 15)
            rk = z_i
            for tt in range(1, T):
                sc_tt = tl.load(rand_bt_ptr + (b * T + tt) * _C_N_FRAME_RAND + 15)
                rk = rk + tl.where((sc_tt > sc_t) | ((sc_tt == sc_t) & (tt < t)), 1, 0)
            fl_cur = tl.where(rk < k_bl, fl_cur | _C_FLAG_DO_BLUR, fl_cur)
        tl.store(flags_ptr + b * T + t, fl_cur)

    # Stage 2 Meta
    for k in range(0, K):
        kf = k.to(tl.float32)
        u_pj = (tl.load(rc + 59) + kf * 0.38196601125) % 1.0
        u_rad = (tl.load(rc + 60) + kf * 0.61803398875) % 1.0
        u_ppd = (tl.load(rc + 61) + kf * 0.75487766625) % 1.0
        u_ang = (tl.load(rc + 62) + kf * 0.41421356237) % 1.0
        u_cut = (tl.load(rc + 63) + kf * 0.27182818285) % 1.0

        rad = tl.minimum(tl.maximum(1 + tl.floor(u_rad * eff_pj_rad).to(tl.int32), 1), pj_radius_cap)
        pj_active = (p_pj > 0.0) & (pj_radius_cap > 0)
        morph_op = tl.where(pj_active & (u_pj < 0.5 * p_pj), rad, tl.where(pj_active & (u_pj < p_pj), -rad, z_i))
        ang_p = u_ang * two_pi

        mm = morph_meta_ptr + (b * K + k) * _C_MORPH_STRIDE
        tl.store(mm + 0, morph_op.to(tl.float32))
        tl.store(mm + 1, tl.where((p_ppd > 0.0) & (u_ppd < p_ppd), one_f, z_f))
        tl.store(mm + 2, tl.cos(ang_p))
        tl.store(mm + 3, tl.sin(ang_p))
        tl.store(mm + 4, 0.72 + u_cut * 0.16)
        tl.store(mm + 5, min_px_eff)
        tl.store(mm + 6, tl.load(obj_valid_pre_ptr + b * K + k).to(tl.float32))


# =============================================================================
# Stage 0C: Parallel Early-Exit Warped RGB Mean Kernel (~0.010 ms, 0 spills!)
# =============================================================================


@triton.jit
def _reflect_coord_dev(coord, size_f):
    x = tl.abs(coord + 0.5)
    flips = tl.floor(x / size_f)
    extra = x - flips * size_f
    is_odd = (flips.to(tl.int32) & 1) != 0
    xr = tl.where(is_odd, size_f - extra, extra) - 0.5
    return tl.minimum(tl.maximum(xr, 0.0), size_f - 1.0)


@triton.jit
def _sample_rgb_bilinear_dev(
    rgb_frame_ptr,
    sx_n,
    sy_n,
    H_s,
    W_s,
    stride_h,
    stride_w,
    pad_mode: tl.constexpr,  # 0=border, 1=zeros, 2=reflect
):
    ws_f = W_s.to(tl.float32)
    hs_f = H_s.to(tl.float32)
    ix = (sx_n + 1.0) * (0.5 * ws_f) - 0.5
    iy = (sy_n + 1.0) * (0.5 * hs_f) - 0.5

    if pad_mode == 0:
        ix = tl.minimum(tl.maximum(ix, 0.0), ws_f - 1.0)
        iy = tl.minimum(tl.maximum(iy, 0.0), hs_f - 1.0)
    elif pad_mode == 2:
        ix = _reflect_coord_dev(ix, ws_f)
        iy = _reflect_coord_dev(iy, hs_f)

    x0 = tl.floor(ix).to(tl.int32)
    y0 = tl.floor(iy).to(tl.int32)
    wx = ix - x0.to(tl.float32)
    wy = iy - y0.to(tl.float32)
    x1 = x0 + 1
    y1 = y0 + 1

    if pad_mode == 1:
        v00 = (x0 >= 0) & (x0 < W_s) & (y0 >= 0) & (y0 < H_s)
        v01 = (x1 >= 0) & (x1 < W_s) & (y0 >= 0) & (y0 < H_s)
        v10 = (x0 >= 0) & (x0 < W_s) & (y1 >= 0) & (y1 < H_s)
        v11 = (x1 >= 0) & (x1 < W_s) & (y1 >= 0) & (y1 < H_s)
        cx0 = tl.where(v00 | v10, x0, 0)
        cx1 = tl.where(v01 | v11, x1, 0)
        cy0 = tl.where(v00 | v01, y0, 0)
        cy1 = tl.where(v10 | v11, y1, 0)
    else:
        cx0 = tl.minimum(tl.maximum(x0, 0), W_s - 1)
        cx1 = tl.minimum(tl.maximum(x1, 0), W_s - 1)
        cy0 = tl.minimum(tl.maximum(y0, 0), H_s - 1)
        cy1 = tl.minimum(tl.maximum(y1, 0), H_s - 1)
        v00 = cx0 >= 0
        v01 = v00
        v10 = v00
        v11 = v00

    o00 = cy0 * stride_h + cx0 * stride_w
    o01 = cy0 * stride_h + cx1 * stride_w
    o10 = cy1 * stride_h + cx0 * stride_w
    o11 = cy1 * stride_h + cx1 * stride_w

    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx
    inv255 = 1.0 / 255.0

    r = (
        w00 * tl.load(rgb_frame_ptr + o00 + 0, mask=v00, other=0).to(tl.float32)
        + w01 * tl.load(rgb_frame_ptr + o01 + 0, mask=v01, other=0).to(tl.float32)
        + w10 * tl.load(rgb_frame_ptr + o10 + 0, mask=v10, other=0).to(tl.float32)
        + w11 * tl.load(rgb_frame_ptr + o11 + 0, mask=v11, other=0).to(tl.float32)
    ) * inv255
    g = (
        w00 * tl.load(rgb_frame_ptr + o00 + 1, mask=v00, other=0).to(tl.float32)
        + w01 * tl.load(rgb_frame_ptr + o01 + 1, mask=v01, other=0).to(tl.float32)
        + w10 * tl.load(rgb_frame_ptr + o10 + 1, mask=v10, other=0).to(tl.float32)
        + w11 * tl.load(rgb_frame_ptr + o11 + 1, mask=v11, other=0).to(tl.float32)
    ) * inv255
    bl = (
        w00 * tl.load(rgb_frame_ptr + o00 + 2, mask=v00, other=0).to(tl.float32)
        + w01 * tl.load(rgb_frame_ptr + o01 + 2, mask=v01, other=0).to(tl.float32)
        + w10 * tl.load(rgb_frame_ptr + o10 + 2, mask=v10, other=0).to(tl.float32)
        + w11 * tl.load(rgb_frame_ptr + o11 + 2, mask=v11, other=0).to(tl.float32)
    ) * inv255
    return r, g, bl


@triton.jit
def _warped_rgb_mean_kernel(
    rgb_u8_ptr,
    src_b_ptr,
    t_src_ptr,
    m_eff_ptr,
    flags_ptr,
    mean_rgb_ptr,  # [B, T, 4] float32: atomic sum_r, sum_g, sum_b, cnt
    T,
    H_s,
    W_s,
    H_o,
    W_o,
    rgb_sb,
    rgb_st,
    rgb_sh,
    rgb_sw,
    STRIDE_SUB: tl.constexpr,
    N_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bt = tl.program_id(0)
    sp = tl.program_id(1)
    fl = tl.load(flags_ptr + bt)
    if (fl & (_C_FLAG_DO_CJ | _C_FLAG_DO_PFD)) == 0:
        return

    sb = tl.load(src_b_ptr + bt)
    st = tl.load(t_src_ptr + sb * T + (bt % T))
    me = m_eff_ptr + bt * 6
    m00 = tl.load(me + 0); m01 = tl.load(me + 1); m02 = tl.load(me + 2)
    m10 = tl.load(me + 3); m11 = tl.load(me + 4); m12 = tl.load(me + 5)

    oob_mp = (fl & _C_FLAG_OOB_MEAN_PAD) != 0
    refl = (fl & _C_FLAG_REFLECT_PAD) != 0
    rgb_f = rgb_u8_ptr + sb * rgb_sb + st * rgb_st

    nh = tl.cdiv(H_o, STRIDE_SUB)
    nw = tl.cdiv(W_o, STRIDE_SUB)
    total = nh * nw
    chunk = tl.cdiv(total, N_SPLITS)
    p_start = sp * chunk
    p_end = tl.minimum(total, p_start + chunk)
    inv_wo2 = 2.0 / W_o.to(tl.float32)
    inv_ho2 = 2.0 / H_o.to(tl.float32)

    sr = tl.zeros((BLOCK_N,), dtype=tl.float32)
    sg = tl.zeros((BLOCK_N,), dtype=tl.float32)
    sbl = tl.zeros((BLOCK_N,), dtype=tl.float32)
    scnt = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_N)

    pos = p_start
    while pos < p_end:
        idx = pos + offs
        in_p = idx < p_end
        iy = idx // nw
        ix = idx - iy * nw
        yo = (iy * STRIDE_SUB).to(tl.float32)
        xo = (ix * STRIDE_SUB).to(tl.float32)
        ux = (xo + 0.5) * inv_wo2 - 1.0
        uy = (yo + 0.5) * inv_ho2 - 1.0
        sx = m00 * ux + m01 * uy + m02
        sy = m10 * ux + m11 * uy + m12
        if refl:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 2)
        else:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 0)
        if oob_mp:
            oob = (tl.abs(sx) > 1.0) | (tl.abs(sy) > 1.0)
            r = tl.where(oob, _C_MEAN_R, r)
            g = tl.where(oob, _C_MEAN_G, g)
            bl = tl.where(oob, _C_MEAN_B, bl)
        sr += tl.where(in_p, r, 0.0)
        sg += tl.where(in_p, g, 0.0)
        sbl += tl.where(in_p, bl, 0.0)
        scnt += tl.where(in_p, 1.0, 0.0)
        pos += BLOCK_N

    c_tot = tl.sum(scnt)
    if c_tot > 0.0:
        mp = mean_rgb_ptr + bt * 4
        tl.atomic_add(mp + 0, tl.sum(sr))
        tl.atomic_add(mp + 1, tl.sum(sg))
        tl.atomic_add(mp + 2, tl.sum(sbl))
        tl.atomic_add(mp + 3, c_tot)


# =============================================================================
# Stage 1: Disjoint Split-Path Single-Pass Writers (`0` Spills, `SMEM == 0 B`!)
# =============================================================================


@triton.jit
def _sample_bit_mode_dev(packed_base, sx_n, sy_n, H_s, W_s, W_p, IS_DOWNSAMPLE: tl.constexpr):
    ix = (sx_n + 1.0) * (0.5 * W_s.to(tl.float32)) - 0.5
    iy = (sy_n + 1.0) * (0.5 * H_s.to(tl.float32)) - 0.5
    if IS_DOWNSAMPLE:
        return _sample_bit_2x2_or_dev(packed_base, ix, iy, H_s, W_s, W_p)
    else:
        return _sample_bit_nearest_dev(packed_base, ix, iy, H_s, W_s, W_p)


@triton.jit
def _vos_aug_base_warp_kernel(
    rgb_u8_ptr,        # [B, T, H_s, W_s, 3] uint8
    masks_p_ptr,       # [B, K, T, H_s, W_p] uint8
    ign_p_ptr,         # [B, T, H_s, W_p] uint8
    dist_p_ptr,        # [B, T, H_s, W_p] uint8
    src_b_ptr,         # [B, T] int32
    t_src_ptr,         # [B, T] int32
    m_eff_ptr,         # [B, T, 6] float32
    flags_ptr,         # [B, T] int32
    ov_cnt_ptr,        # [B, T] int32
    cj_meta_ptr,       # [B, T, CJ_STRIDE] float32
    mean_rgb_ptr,      # [B, T, 4] float32 (sum_r, sum_g, sum_b, cnt)
    obj_valid_pre_ptr, # [B, K] int32
    frames_out_ptr,    # [B, T, 3, H_o, W_o] bf16/fp32
    masks_out_ptr,     # [B, T, K, H_o, W_o] fp32
    ign_out_ptr,       # [B, T, 1, H_o, W_o] uint8
    dist_out_ptr,      # [B, T, 1, H_o, W_o] uint8
    pix_cnt_ptr,       # [B, T, K] int32
    T, H_s, W_s, W_p, H_o, W_o,
    rgb_sb, rgb_st, rgb_sh, rgb_sw,
    mp_sb, mp_sk, mp_st,
    ip_sb, ip_st,
    dp_sb, dp_st,
    fo_sb, fo_st, fo_sc, fo_sh,
    mo_sb, mo_st, mo_sk, mo_sh,
    K_CONST: tl.constexpr,
    HAS_IGN: tl.constexpr,
    HAS_DIST_IN: tl.constexpr,
    WRITE_DIST: tl.constexpr,
    IS_DOWNSAMPLE: tl.constexpr,
    OUT_DTYPE_CODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAYBE_AA: tl.constexpr = True,
):
    """Ultra-lean fast path for the frames with NO overlay / occ-box (`0` spills, `0 B` SMEM!)."""
    bt = tl.program_id(1)
    fl = tl.load(flags_ptr + bt)
    n_ov = tl.load(ov_cnt_ptr + bt)
    if (n_ov > 0) | ((fl & (_C_FLAG_OCC_BOX | _C_FLAG_OCC_SWEEP)) != 0):
        return

    b = bt // T
    t = bt - b * T
    total_pix = H_o * W_o
    inv_wo2 = 2.0 / W_o.to(tl.float32)
    inv_ho2 = 2.0 / H_o.to(tl.float32)

    sb = tl.load(src_b_ptr + bt)
    st = tl.load(t_src_ptr + sb * T + t)
    me = m_eff_ptr + bt * 6
    m00 = tl.load(me + 0); m01 = tl.load(me + 1); m02 = tl.load(me + 2)
    m10 = tl.load(me + 3); m11 = tl.load(me + 4); m12 = tl.load(me + 5)

    rgb_f = rgb_u8_ptr + sb * rgb_sb + st * rgb_st
    refl = (fl & _C_FLAG_REFLECT_PAD) != 0
    oob_mp = (fl & _C_FLAG_OOB_MEAN_PAD) != 0
    do_cj = (fl & _C_FLAG_DO_CJ) != 0
    do_pfd = (fl & _C_FLAG_DO_PFD) != 0
    zero_masks = (fl & _C_FLAG_ZERO_MASKS) != 0

    base_mr = 0.0; base_mg = 0.0; base_mb = 0.0
    bri_d = 1.0; con = 1.0; sat = 1.0
    gr_f = 1.0; gg_f = 1.0; gb_f = 1.0; cf_f = 1.0
    if do_cj | do_pfd:
        mp = mean_rgb_ptr + bt * 4
        inv_cnt = 1.0 / tl.maximum(1.0, tl.load(mp + 3))
        base_mr = tl.load(mp + 0) * inv_cnt
        base_mg = tl.load(mp + 1) * inv_cnt
        base_mb = tl.load(mp + 2) * inv_cnt
        cj_p = cj_meta_ptr + bt * _C_CJ_STRIDE
        if do_cj:
            bri_d = tl.load(cj_p + 0); con = tl.load(cj_p + 1); sat = tl.load(cj_p + 2)
        if do_pfd:
            gr_f = tl.load(cj_p + 3); gg_f = tl.load(cj_p + 4); gb_f = tl.load(cj_p + 5); cf_f = tl.load(cj_p + 6)

    ov0 = tl.load(obj_valid_pre_ptr + b * K_CONST + 0) != 0 if K_CONST >= 1 else False
    ov1 = tl.load(obj_valid_pre_ptr + b * K_CONST + 1) != 0 if K_CONST >= 2 else False
    ov2 = tl.load(obj_valid_pre_ptr + b * K_CONST + 2) != 0 if K_CONST >= 3 else False
    ov3 = tl.load(obj_valid_pre_ptr + b * K_CONST + 3) != 0 if K_CONST >= 4 else False

    pos = tl.program_id(0) * BLOCK_N
    idx = pos + tl.arange(0, BLOCK_N)
    in_o = idx < total_pix
    yo = idx // W_o
    xo = idx - yo * W_o

    ux = (xo.to(tl.float32) + 0.5) * inv_wo2 - 1.0
    uy = (yo.to(tl.float32) + 0.5) * inv_ho2 - 1.0
    sx = m00 * ux + m01 * uy + m02
    sy = m10 * ux + m11 * uy + m12

    do_aa = ((fl & _C_FLAG_AA_DOWNSCALE) != 0) if MAYBE_AA else False
    if not MAYBE_AA:
        if refl:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 2)
        else:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 0)
        if oob_mp:
            oob = (tl.abs(sx) > 1.0) | (tl.abs(sy) > 1.0)
            r = tl.where(oob, _C_MEAN_R, r)
            g = tl.where(oob, _C_MEAN_G, g)
            bl = tl.where(oob, _C_MEAN_B, bl)
    elif not do_aa:
        if refl:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 2)
        else:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 0)
        if oob_mp:
            oob = (tl.abs(sx) > 1.0) | (tl.abs(sy) > 1.0)
            r = tl.where(oob, _C_MEAN_R, r)
            g = tl.where(oob, _C_MEAN_G, g)
            bl = tl.where(oob, _C_MEAN_B, bl)
    else:
        qx_aa = 0.25 * inv_wo2
        qy_aa = 0.25 * inv_ho2
        r = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        bl = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for aa_i in range(0, 4):
            ox_a = tl.where((aa_i & 1) == 0, -qx_aa, qx_aa)
            oy_a = tl.where((aa_i & 2) == 0, -qy_aa, qy_aa)
            sx_a = sx + (m00 * ox_a + m01 * oy_a)
            sy_a = sy + (m10 * ox_a + m11 * oy_a)
            if refl:
                tr, tg, tbl = _sample_rgb_bilinear_dev(rgb_f, sx_a, sy_a, H_s, W_s, rgb_sh, rgb_sw, 2)
            else:
                tr, tg, tbl = _sample_rgb_bilinear_dev(rgb_f, sx_a, sy_a, H_s, W_s, rgb_sh, rgb_sw, 0)
            if oob_mp:
                oob_a = (tl.abs(sx_a) > 1.0) | (tl.abs(sy_a) > 1.0)
                tr = tl.where(oob_a, _C_MEAN_R, tr)
                tg = tl.where(oob_a, _C_MEAN_G, tg)
                tbl = tl.where(oob_a, _C_MEAN_B, tbl)
            r = r + 0.25 * tr
            g = g + 0.25 * tg
            bl = bl + 0.25 * tbl

    if do_cj:
        mr = base_mr * bri_d; mg = base_mg * bri_d; mb = base_mb * bri_d
        r = (r * bri_d - mr) * con + mr
        g = (g * bri_d - mg) * con + mg
        bl = (bl * bri_d - mb) * con + mb
        gray = 0.2989 * r + 0.5870 * g + 0.1140 * bl
        r = tl.minimum(tl.maximum((r - gray) * sat + gray, 0.0), 1.0)
        g = tl.minimum(tl.maximum((g - gray) * sat + gray, 0.0), 1.0)
        bl = tl.minimum(tl.maximum((bl - gray) * sat + gray, 0.0), 1.0)
    if do_pfd:
        mr2 = base_mr * gr_f; mg2 = base_mg * gg_f; mb2 = base_mb * gb_f
        r = tl.minimum(tl.maximum((r * gr_f - mr2) * cf_f + mr2, 0.0), 1.0)
        g = tl.minimum(tl.maximum((g * gg_f - mg2) * cf_f + mg2, 0.0), 1.0)
        bl = tl.minimum(tl.maximum((bl * gb_f - mb2) * cf_f + mb2, 0.0), 1.0)

    nr = (r - _C_MEAN_R) * _C_INV_STD_R
    ng = (g - _C_MEAN_G) * _C_INV_STD_G
    nbl = (bl - _C_MEAN_B) * _C_INV_STD_B

    f_base = frames_out_ptr + b * fo_sb + t * fo_st + yo * fo_sh + xo
    if OUT_DTYPE_CODE == 1:
        tl.store(f_base + 0 * fo_sc, nr.to(tl.bfloat16), mask=in_o)
        tl.store(f_base + 1 * fo_sc, ng.to(tl.bfloat16), mask=in_o)
        tl.store(f_base + 2 * fo_sc, nbl.to(tl.bfloat16), mask=in_o)
    elif OUT_DTYPE_CODE == 2:
        tl.store(f_base + 0 * fo_sc, nr.to(tl.float16), mask=in_o)
        tl.store(f_base + 1 * fo_sc, ng.to(tl.float16), mask=in_o)
        tl.store(f_base + 2 * fo_sc, nbl.to(tl.float16), mask=in_o)
    else:
        tl.store(f_base + 0 * fo_sc, nr, mask=in_o)
        tl.store(f_base + 1 * fo_sc, ng, mask=in_o)
        tl.store(f_base + 2 * fo_sc, nbl, mask=in_o)

    m_bits = tl.zeros((BLOCK_N,), dtype=tl.int32)
    if not zero_masks:
        if K_CONST >= 1:
            if ov0:
                m_bits = m_bits | (_sample_bit_mode_dev(masks_p_ptr + b * mp_sb + st * mp_st, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE) << 0)
        if K_CONST >= 2:
            if ov1:
                m_bits = m_bits | (_sample_bit_mode_dev(masks_p_ptr + b * mp_sb + 1 * mp_sk + st * mp_st, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE) << 1)
        if K_CONST >= 3:
            if ov2:
                m_bits = m_bits | (_sample_bit_mode_dev(masks_p_ptr + b * mp_sb + 2 * mp_sk + st * mp_st, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE) << 2)
        if K_CONST >= 4:
            if ov3:
                m_bits = m_bits | (_sample_bit_mode_dev(masks_p_ptr + b * mp_sb + 3 * mp_sk + st * mp_st, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE) << 3)
        if K_CONST > 1:
            m_bits = m_bits & (-m_bits)

    m_base = masks_out_ptr + b * mo_sb + t * mo_st + yo * mo_sh + xo
    z_offs = tl.zeros((BLOCK_N,), dtype=tl.int32)
    if K_CONST >= 1:
        mk0 = m_bits & 1
        tl.store(m_base + 0 * mo_sk, mk0.to(tl.float32), mask=in_o)
        tl.atomic_add(pix_cnt_ptr + bt * K_CONST + 0 + z_offs, mk0, mask=in_o & (mk0 != 0))
    if K_CONST >= 2:
        mk1 = (m_bits >> 1) & 1
        tl.store(m_base + 1 * mo_sk, mk1.to(tl.float32), mask=in_o)
        tl.atomic_add(pix_cnt_ptr + bt * K_CONST + 1 + z_offs, mk1, mask=in_o & (mk1 != 0))
    if K_CONST >= 3:
        mk2 = (m_bits >> 2) & 1
        tl.store(m_base + 2 * mo_sk, mk2.to(tl.float32), mask=in_o)
        tl.atomic_add(pix_cnt_ptr + bt * K_CONST + 2 + z_offs, mk2, mask=in_o & (mk2 != 0))
    if K_CONST >= 4:
        mk3 = (m_bits >> 3) & 1
        tl.store(m_base + 3 * mo_sk, mk3.to(tl.float32), mask=in_o)
        tl.atomic_add(pix_cnt_ptr + bt * K_CONST + 3 + z_offs, mk3, mask=in_o & (mk3 != 0))

    if HAS_IGN:
        ign_b = tl.zeros((BLOCK_N,), dtype=tl.int32)
        if not zero_masks:
            ign_b = _sample_bit_mode_dev(ign_p_ptr + b * ip_sb + st * ip_st, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE)
        tl.store(ign_out_ptr + bt * total_pix + idx, (ign_b != 0).to(tl.uint8), mask=in_o)
    if WRITE_DIST:
        dist_b = tl.zeros((BLOCK_N,), dtype=tl.int32)
        if (not zero_masks) & HAS_DIST_IN:
            dist_b = _sample_bit_mode_dev(dist_p_ptr + b * dp_sb + st * dp_st, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE)
        tl.store(dist_out_ptr + bt * total_pix + idx, (dist_b != 0).to(tl.uint8), mask=in_o)


@triton.jit
def _vos_aug_overlay_warp_kernel(
    rgb_u8_ptr,
    masks_p_ptr,
    ign_p_ptr,
    dist_p_ptr,
    src_b_ptr,
    t_src_ptr,
    m_eff_ptr,
    flags_ptr,
    ov_cnt_ptr,
    ov_meta_ptr,
    occ_box_ptr,
    cj_meta_ptr,
    mean_rgb_ptr,
    obj_valid_pre_ptr,
    frames_out_ptr,
    masks_out_ptr,
    ign_out_ptr,
    dist_out_ptr,
    pix_cnt_ptr,
    T, H_s, W_s, W_p, H_o, W_o,
    rgb_sb, rgb_st, rgb_sh, rgb_sw,
    mp_sb, mp_sk, mp_st,
    ip_sb, ip_st,
    dp_sb, dp_st,
    fo_sb, fo_st, fo_sc, fo_sh,
    mo_sb, mo_st, mo_sk, mo_sh,
    K_CONST: tl.constexpr,
    HAS_IGN: tl.constexpr,
    HAS_DIST_IN: tl.constexpr,
    WRITE_DIST: tl.constexpr,
    IS_DOWNSAMPLE: tl.constexpr,
    OUT_DTYPE_CODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAYBE_AA: tl.constexpr = True,
    CLEAN_OCC_PAN: tl.constexpr = False,
):
    """Handles ONLY the frames with overlays / occ-box (bbox-culled + d_raw skip -> `0` spills!)."""
    bt = tl.program_id(1)
    fl = tl.load(flags_ptr + bt)
    n_ov = tl.load(ov_cnt_ptr + bt)
    if (n_ov <= 0) & ((fl & (_C_FLAG_OCC_BOX | _C_FLAG_OCC_SWEEP)) == 0):
        return

    b = bt // T
    t = bt - b * T
    pid_n = tl.program_id(0)
    pos = pid_n * BLOCK_N
    idx = pos + tl.arange(0, BLOCK_N)
    total_pix = H_o * W_o
    in_o = idx < total_pix
    yo = idx // W_o
    xo = idx - yo * W_o
    y_tmin = pos // W_o
    y_tmax = tl.minimum(H_o - 1, (pos + BLOCK_N - 1) // W_o)
    same_row = y_tmin == y_tmax
    x_tmin = tl.where(same_row, pos - y_tmin * W_o, 0)
    x_tmax = tl.where(same_row, tl.minimum(W_o - 1, x_tmin + BLOCK_N - 1), W_o - 1)
    y_tmin_f = y_tmin.to(tl.float32)
    y_tmax_f = y_tmax.to(tl.float32)
    x_tmin_f = x_tmin.to(tl.float32)
    x_tmax_f = x_tmax.to(tl.float32)

    inv_wo2 = 2.0 / W_o.to(tl.float32)
    inv_ho2 = 2.0 / H_o.to(tl.float32)
    ux = (xo.to(tl.float32) + 0.5) * inv_wo2 - 1.0
    uy = (yo.to(tl.float32) + 0.5) * inv_ho2 - 1.0

    sb = tl.load(src_b_ptr + bt)
    st = tl.load(t_src_ptr + sb * T + t)
    me = m_eff_ptr + bt * 6
    m00 = tl.load(me + 0); m01 = tl.load(me + 1); m02 = tl.load(me + 2)
    m10 = tl.load(me + 3); m11 = tl.load(me + 4); m12 = tl.load(me + 5)

    sx = m00 * ux + m01 * uy + m02
    sy = m10 * ux + m11 * uy + m12

    rgb_f = rgb_u8_ptr + sb * rgb_sb + st * rgb_st
    refl_ov = (fl & _C_FLAG_REFLECT_PAD) != 0
    oob_mp_ov = (fl & _C_FLAG_OOB_MEAN_PAD) != 0
    do_aa_ov = ((fl & _C_FLAG_AA_DOWNSCALE) != 0) if MAYBE_AA else False
    if not MAYBE_AA:
        if refl_ov:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 2)
        else:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 0)
        if oob_mp_ov:
            oob = (tl.abs(sx) > 1.0) | (tl.abs(sy) > 1.0)
            r = tl.where(oob, _C_MEAN_R, r)
            g = tl.where(oob, _C_MEAN_G, g)
            bl = tl.where(oob, _C_MEAN_B, bl)
    elif not do_aa_ov:
        if refl_ov:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 2)
        else:
            r, g, bl = _sample_rgb_bilinear_dev(rgb_f, sx, sy, H_s, W_s, rgb_sh, rgb_sw, 0)
        if oob_mp_ov:
            oob = (tl.abs(sx) > 1.0) | (tl.abs(sy) > 1.0)
            r = tl.where(oob, _C_MEAN_R, r)
            g = tl.where(oob, _C_MEAN_G, g)
            bl = tl.where(oob, _C_MEAN_B, bl)
    else:
        qx_aa_ov = 0.25 * inv_wo2
        qy_aa_ov = 0.25 * inv_ho2
        r = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        bl = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for aa_i in range(0, 4):
            ox_a = tl.where((aa_i & 1) == 0, -qx_aa_ov, qx_aa_ov)
            oy_a = tl.where((aa_i & 2) == 0, -qy_aa_ov, qy_aa_ov)
            sx_a = sx + (m00 * ox_a + m01 * oy_a)
            sy_a = sy + (m10 * ox_a + m11 * oy_a)
            if refl_ov:
                tr, tg, tbl = _sample_rgb_bilinear_dev(rgb_f, sx_a, sy_a, H_s, W_s, rgb_sh, rgb_sw, 2)
            else:
                tr, tg, tbl = _sample_rgb_bilinear_dev(rgb_f, sx_a, sy_a, H_s, W_s, rgb_sh, rgb_sw, 0)
            if oob_mp_ov:
                oob_a = (tl.abs(sx_a) > 1.0) | (tl.abs(sy_a) > 1.0)
                tr = tl.where(oob_a, _C_MEAN_R, tr)
                tg = tl.where(oob_a, _C_MEAN_G, tg)
                tbl = tl.where(oob_a, _C_MEAN_B, tbl)
            r = r + 0.25 * tr
            g = g + 0.25 * tg
            bl = bl + 0.25 * tbl

    zero_masks = (fl & _C_FLAG_ZERO_MASKS) != 0
    m_bits = tl.zeros((BLOCK_N,), dtype=tl.int32)
    ign_bit = tl.zeros((BLOCK_N,), dtype=tl.int32)
    dist_bit = tl.zeros((BLOCK_N,), dtype=tl.int32)

    if not zero_masks:
        for k in range(0, K_CONST):
            if tl.load(obj_valid_pre_ptr + b * K_CONST + k) != 0:
                mp_k = masks_p_ptr + b * mp_sb + k * mp_sk + st * mp_st
                bk = _sample_bit_mode_dev(mp_k, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE)
                m_bits = m_bits | (bk << k)
        if K_CONST > 1:
            m_bits = m_bits & (-m_bits)
        if HAS_IGN:
            ign_bit = _sample_bit_mode_dev(ign_p_ptr + b * ip_sb + st * ip_st, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE)
        if HAS_DIST_IN:
            dist_bit = _sample_bit_mode_dev(dist_p_ptr + b * dp_sb + st * dp_st, sx, sy, H_s, W_s, W_p, IS_DOWNSAMPLE)

    if n_ov > 0:
        for ov_i in range(0, n_ov):
            ovp = ov_meta_ptr + (bt * _C_MAX_OVERLAYS + ov_i) * _C_OV_STRIDE
            ov_fl = tl.load(ovp + 13).to(tl.int32)
            tile_hit = True
            if (ov_fl & _C_OV_FLAG_HAS_BBOX) != 0:
                tile_hit = (
                    (y_tmax_f >= tl.load(ovp + 15))
                    & (y_tmin_f <= tl.load(ovp + 16))
                    & (x_tmax_f >= tl.load(ovp + 17))
                    & (x_tmin_f <= tl.load(ovp + 18))
                )
            if tile_hit:
                om00 = tl.load(ovp + 0); om01 = tl.load(ovp + 1); om02 = tl.load(ovp + 2)
                om10 = tl.load(ovp + 3); om11 = tl.load(ovp + 4); om12 = tl.load(ovp + 5)
                d_b = tl.load(ovp + 6).to(tl.int32)
                d_t = tl.load(ovp + 7).to(tl.int32)
                d_k = tl.load(ovp + 8).to(tl.int32)
                d_mp = masks_p_ptr + d_b * mp_sb + d_k * mp_sk + d_t * mp_st
                t0_guard_on = (ov_fl & _C_OV_FLAG_T0_GUARD) != 0

                d_raw = tl.zeros((BLOCK_N,), dtype=tl.int32)
                for dy in range(-1, 2):
                    nb_uy = uy + dy.to(tl.float32) * inv_ho2
                    for dx in range(-1, 2):
                        nb_ux = ux + dx.to(tl.float32) * inv_wo2
                        nb_in = ((yo + dy) >= 0) & ((yo + dy) < H_o) & ((xo + dx) >= 0) & ((xo + dx) < W_o)
                        nsx = om00 * nb_ux + om01 * nb_uy + om02
                        nsy = om10 * nb_ux + om11 * nb_uy + om12
                        d_bit = tl.where(nb_in, _sample_bit_mode_dev(d_mp, nsx, nsy, H_s, W_s, W_p, IS_DOWNSAMPLE), 0)
                        d_raw = d_raw | (d_bit << ((dy + 1) * 3 + (dx + 1)))

                if tl.max(d_raw) > 0:
                    dm_sum = tl.zeros((BLOCK_N,), dtype=tl.int32)
                    dm_center = (d_raw >> 4) & 1
                    if t0_guard_on:
                        m0_5x5 = tl.zeros((BLOCK_N,), dtype=tl.int32)
                        for gy in range(-2, 3):
                            g_uy = uy + gy.to(tl.float32) * inv_ho2
                            for gx in range(-2, 3):
                                g_ux = ux + gx.to(tl.float32) * inv_wo2
                                g_in = ((yo + gy) >= 0) & ((yo + gy) < H_o) & ((xo + gx) >= 0) & ((xo + gx) < W_o)
                                gsx = m00 * g_ux + m01 * g_uy + m02
                                gsy = m10 * g_ux + m11 * g_uy + m12
                                g_any = tl.zeros((BLOCK_N,), dtype=tl.int32)
                                for kk in range(0, K_CONST):
                                    if tl.load(obj_valid_pre_ptr + b * K_CONST + kk) != 0:
                                        g_any = g_any | _sample_bit_mode_dev(
                                            masks_p_ptr + b * mp_sb + kk * mp_sk + st * mp_st,
                                            gsx, gsy, H_s, W_s, W_p, IS_DOWNSAMPLE,
                                        )
                                m0_5x5 = m0_5x5 | (tl.where(g_in, g_any, 0) << ((gy + 2) * 5 + (gx + 2)))
                        for dy in range(-1, 2):
                            for dx in range(-1, 2):
                                db = (d_raw >> ((dy + 1) * 3 + (dx + 1))) & 1
                                dc = tl.where((m0_5x5 & (0x1CE7 << ((dy + 1) * 5 + (dx + 1)))) != 0, 0, db)
                                dm_sum += dc
                                dm_center = tl.where((dy == 0) & (dx == 0), dc, dm_center)
                    else:
                        for b_i in tl.static_range(9):
                            dm_sum += (d_raw >> b_i) & 1

                    if tl.max(dm_sum) > 0:
                        alpha = dm_sum.to(tl.float32) * (1.0 / 9.0)
                        dr, dg, dbl = _sample_rgb_bilinear_dev(
                            rgb_u8_ptr + d_b * rgb_sb + d_t * rgb_st,
                            om00 * ux + om01 * uy + om02,
                            om10 * ux + om11 * uy + om12,
                            H_s, W_s, rgb_sh, rgb_sw, 0 if CLEAN_OCC_PAN else 1,
                        )
                        dr = tl.minimum(tl.maximum(dr * tl.load(ovp + 9), 0.0), 1.0)
                        dg = tl.minimum(tl.maximum(dg * tl.load(ovp + 10), 0.0), 1.0)
                        dbl = tl.minimum(tl.maximum(dbl * tl.load(ovp + 11), 0.0), 1.0)
                        r = r * (1.0 - alpha) + dr * alpha
                        g = g * (1.0 - alpha) + dg * alpha
                        bl = bl * (1.0 - alpha) + dbl * alpha

                        if (ov_fl & _C_OV_FLAG_IS_MO_PASTE) != 0:
                            tgt_k = tl.load(ovp + 12).to(tl.int32)
                            if t >= 1:
                                m_bits = tl.where(dm_center != 0, 1 << tgt_k, m_bits)
                            else:
                                m_bits = tl.where(dm_center != 0, m_bits | (1 << tgt_k), m_bits)
                            # [ASTRA-P2-14 / CARBON-P2-2] Clear underlying base ignore/distractor under pasted FG.
                            if HAS_IGN:
                                ign_bit = tl.where(dm_center != 0, 0, ign_bit)
                            if WRITE_DIST:
                                dist_bit = tl.where(dm_center != 0, 0, dist_bit)
                        else:
                            if t >= 1:
                                m_bits = tl.where(dm_center != 0, 0, m_bits)
                            if HAS_IGN:
                                ign_bit = tl.where(dm_center != 0, 0, ign_bit)
                            if WRITE_DIST:
                                if (ov_fl & _C_OV_FLAG_UNION_DIST) != 0:
                                    dist_bit = dist_bit | dm_center
                                elif (ov_fl & _C_OV_FLAG_CLEAR_DIST) != 0:
                                    dist_bit = tl.where(dm_center != 0, 0, dist_bit)

    if (fl & _C_FLAG_OCC_BOX) != 0:
        ob = occ_box_ptr + bt * _C_OCC_BOX_STRIDE
        if tl.load(ob + 12) > 0.5:
            by0 = tl.load(ob + 0); by1 = tl.load(ob + 1)
            bx0 = tl.load(ob + 2); bx1 = tl.load(ob + 3)
            if (
                (y_tmax.to(tl.float32) >= by0 - 2.0)
                & (y_tmin.to(tl.float32) <= by1 + 2.0)
                & (x_tmax.to(tl.float32) >= bx0 - 2.0)
                & (x_tmin.to(tl.float32) <= bx1 + 2.0)
            ):
                y_f = yo.to(tl.float32); x_f = xo.to(tl.float32)
                ho_f = H_o.to(tl.float32); wo_f = W_o.to(tl.float32)
                cy = tl.zeros((BLOCK_N,), dtype=tl.float32)
                cx = tl.zeros((BLOCK_N,), dtype=tl.float32)
                for d in range(-2, 3):
                    df = d.to(tl.float32)
                    cy += tl.where(((y_f + df) >= 0.0) & ((y_f + df) < ho_f) & ((y_f + df) >= by0) & ((y_f + df) <= by1), 0.2, 0.0)
                    cx += tl.where(((x_f + df) >= 0.0) & ((x_f + df) < wo_f) & ((x_f + df) >= bx0) & ((x_f + df) <= bx1), 0.2, 0.0)
                a_box = cy * cx
                if (fl & _C_FLAG_OCC_BOX_SAME_BG) != 0:
                    sy_r = tl.maximum(1, H_o // 3); sx_r = tl.maximum(1, W_o // 3)
                    rux = (((xo - sx_r + W_o) % W_o).to(tl.float32) + 0.5) * inv_wo2 - 1.0
                    ruy = (((yo - sy_r + H_o) % H_o).to(tl.float32) + 0.5) * inv_ho2 - 1.0
                    pr, pg, pbl = _sample_rgb_bilinear_dev(
                        rgb_f, m00 * rux + m01 * ruy + m02, m10 * rux + m11 * ruy + m12, H_s, W_s, rgb_sh, rgb_sw, 0
                    )
                else:
                    d_b = tl.load(ob + 4).to(tl.int32); d_t = tl.load(ob + 5).to(tl.int32)
                    pr, pg, pbl = _sample_rgb_bilinear_dev(
                        rgb_u8_ptr + d_b * rgb_sb + d_t * rgb_st,
                        tl.load(ob + 6) * (-ux) + tl.load(ob + 7) * (-uy) + tl.load(ob + 8),
                        tl.load(ob + 9) * (-ux) + tl.load(ob + 10) * (-uy) + tl.load(ob + 11),
                        H_s, W_s, rgb_sh, rgb_sw, 0,
                    )
                r = r * (1.0 - a_box) + pr * a_box
                g = g * (1.0 - a_box) + pg * a_box
                bl = bl * (1.0 - a_box) + pbl * a_box
                # [ASTRA-P1-11] Clear target/ignore/distractor strictly over box-covered pixels (preserve outside!).
                in_box = (y_f >= by0) & (y_f <= by1) & (x_f >= bx0) & (x_f <= bx1)
                m_bits = tl.where(in_box, 0, m_bits)
                if HAS_IGN:
                    ign_bit = tl.where(in_box, 0, ign_bit)
                if WRITE_DIST:
                    dist_bit = tl.where(in_box, 0, dist_bit)
    elif (fl & _C_FLAG_OCC_SWEEP) != 0:
        ob = occ_box_ptr + bt * _C_OCC_BOX_STRIDE
        by0 = tl.load(ob + 0); by1 = tl.load(ob + 1)
        bx0 = tl.load(ob + 2); bx1 = tl.load(ob + 3)
        if (
            (y_tmax_f >= by0 - 2.0) & (y_tmin_f <= by1 + 2.0)
            & (x_tmax_f >= bx0 - 2.0) & (x_tmin_f <= bx1 + 2.0)
        ):
            y_f = yo.to(tl.float32); x_f = xo.to(tl.float32)
            bcx = tl.load(ob + 4); bcy = tl.load(ob + 5)
            nx_s = tl.load(ob + 6); ny_s = tl.load(ob + 7)
            hw_s = tl.load(ob + 8); hl_s = tl.load(ob + 9)
            dx_g = x_f - bcx; dy_g = y_f - bcy
            abs_dn = tl.abs(dx_g * nx_s + dy_g * ny_s)
            abs_dt = tl.abs(-dx_g * ny_s + dy_g * nx_s)
            in_strip = (abs_dn <= hw_s) & (abs_dt <= hl_s)
            if HAS_IGN:
                in_strip = in_strip & (ign_bit == 0)  # Strictly preserve 255-void RGB & mask!
            if tl.max(in_strip.to(tl.int32)) > 0:
                en = tl.minimum(tl.maximum(hw_s - abs_dn, 0.0), 1.5) * (1.0 / 1.5)
                et = tl.minimum(tl.maximum(hl_s - abs_dt, 0.0), 1.5) * (1.0 / 1.5)
                a_sw = tl.where(in_strip, 0.35 + 0.65 * tl.minimum(en, et), 0.0)

                sh_x = tl.load(ob + 10); sh_y = tl.load(ob + 11)
                tx0 = tl.load(ob + 12); ty0 = tl.load(ob + 13)
                t_gain = tl.load(ob + 14); t_bias = tl.load(ob + 15)
                tex_w = tl.minimum((W_o + tl.zeros((), dtype=tl.int32)).to(tl.float32), tl.maximum(32.0, ((W_o // 2) + tl.zeros((), dtype=tl.int32)).to(tl.float32)))
                tex_h = tl.minimum((H_o + tl.zeros((), dtype=tl.int32)).to(tl.float32), tl.maximum(32.0, ((H_o // 2) + tl.zeros((), dtype=tl.int32)).to(tl.float32)))
                fx = tl.where((fl & _C_FLAG_OCC_SWEEP_FLIP_X) != 0, -1.0, 1.0)
                fy = tl.where((fl & _C_FLAG_OCC_SWEEP_FLIP_Y) != 0, -1.0, 1.0)

                lx = _reflect_coord_dev((x_f - sh_x) * fx, tex_w)
                ly = _reflect_coord_dev((y_f - sh_y) * fy, tex_h)
                tux = (tx0 + lx + 0.5) * inv_wo2 - 1.0
                tuy = (ty0 + ly + 0.5) * inv_ho2 - 1.0

                tex_bt = tl.where((fl & _C_FLAG_OCC_SWEEP_TEX_T0) != 0, b * T, bt)
                tex_st = tl.load(t_src_ptr + tex_bt)
                tm = m_eff_ptr + tex_bt * 6
                tsx = tl.load(tm + 0) * tux + tl.load(tm + 1) * tuy + tl.load(tm + 2)
                tsy = tl.load(tm + 3) * tux + tl.load(tm + 4) * tuy + tl.load(tm + 5)
                pr, pg, pbl = _sample_rgb_bilinear_dev(
                    rgb_u8_ptr + b * rgb_sb + tex_st * rgb_st, tsx, tsy, H_s, W_s, rgb_sh, rgb_sw, 2
                )
                pr = tl.minimum(tl.maximum(pr * t_gain + t_bias, 0.0), 1.0)
                pg = tl.minimum(tl.maximum(pg * t_gain + t_bias, 0.0), 1.0)
                pbl = tl.minimum(tl.maximum(pbl * t_gain + t_bias, 0.0), 1.0)

                r = tl.where(in_strip, r * (1.0 - a_sw) + pr * a_sw, r)
                g = tl.where(in_strip, g * (1.0 - a_sw) + pg * a_sw, g)
                bl = tl.where(in_strip, bl * (1.0 - a_sw) + pbl * a_sw, bl)
                m_bits = tl.where(in_strip, 0, m_bits)
                if WRITE_DIST:
                    dist_bit = tl.where(in_strip, 0, dist_bit)

    if (fl & (_C_FLAG_DO_CJ | _C_FLAG_DO_PFD)) != 0:
        mp = mean_rgb_ptr + bt * 4
        inv_cnt = 1.0 / tl.maximum(1.0, tl.load(mp + 3))
        base_mr = tl.load(mp + 0) * inv_cnt
        base_mg = tl.load(mp + 1) * inv_cnt
        base_mb = tl.load(mp + 2) * inv_cnt
        cj_p = cj_meta_ptr + bt * _C_CJ_STRIDE
        if (fl & _C_FLAG_DO_CJ) != 0:
            bri_d = tl.load(cj_p + 0); con = tl.load(cj_p + 1); sat = tl.load(cj_p + 2)
            mr = base_mr * bri_d; mg = base_mg * bri_d; mb = base_mb * bri_d
            r = (r * bri_d - mr) * con + mr
            g = (g * bri_d - mg) * con + mg
            bl = (bl * bri_d - mb) * con + mb
            gray = 0.2989 * r + 0.5870 * g + 0.1140 * bl
            r = tl.minimum(tl.maximum((r - gray) * sat + gray, 0.0), 1.0)
            g = tl.minimum(tl.maximum((g - gray) * sat + gray, 0.0), 1.0)
            bl = tl.minimum(tl.maximum((bl - gray) * sat + gray, 0.0), 1.0)
        if (fl & _C_FLAG_DO_PFD) != 0:
            gr_f = tl.load(cj_p + 3); gg_f = tl.load(cj_p + 4)
            gb_f = tl.load(cj_p + 5); cf_f = tl.load(cj_p + 6)
            mr2 = base_mr * gr_f; mg2 = base_mg * gg_f; mb2 = base_mb * gb_f
            r = tl.minimum(tl.maximum((r * gr_f - mr2) * cf_f + mr2, 0.0), 1.0)
            g = tl.minimum(tl.maximum((g * gg_f - mg2) * cf_f + mg2, 0.0), 1.0)
            bl = tl.minimum(tl.maximum((bl * gb_f - mb2) * cf_f + mb2, 0.0), 1.0)

    nr = (r - _C_MEAN_R) * _C_INV_STD_R
    ng = (g - _C_MEAN_G) * _C_INV_STD_G
    nbl = (bl - _C_MEAN_B) * _C_INV_STD_B

    f_base = frames_out_ptr + b * fo_sb + t * fo_st + yo * fo_sh + xo
    if OUT_DTYPE_CODE == 1:
        tl.store(f_base + 0 * fo_sc, nr.to(tl.bfloat16), mask=in_o)
        tl.store(f_base + 1 * fo_sc, ng.to(tl.bfloat16), mask=in_o)
        tl.store(f_base + 2 * fo_sc, nbl.to(tl.bfloat16), mask=in_o)
    elif OUT_DTYPE_CODE == 2:
        tl.store(f_base + 0 * fo_sc, nr.to(tl.float16), mask=in_o)
        tl.store(f_base + 1 * fo_sc, ng.to(tl.float16), mask=in_o)
        tl.store(f_base + 2 * fo_sc, nbl.to(tl.float16), mask=in_o)
    else:
        tl.store(f_base + 0 * fo_sc, nr, mask=in_o)
        tl.store(f_base + 1 * fo_sc, ng, mask=in_o)
        tl.store(f_base + 2 * fo_sc, nbl, mask=in_o)

    m_base = masks_out_ptr + b * mo_sb + t * mo_st + yo * mo_sh + xo
    for k in range(0, K_CONST):
        mk = (m_bits >> k) & 1
        tl.store(m_base + k * mo_sk, mk.to(tl.float32), mask=in_o)
        cnt_k = tl.sum(tl.where(in_o, mk, 0))
        if cnt_k > 0:
            tl.atomic_add(pix_cnt_ptr + bt * K_CONST + k, cnt_k)

    if HAS_IGN:
        tl.store(ign_out_ptr + bt * total_pix + idx, (ign_bit != 0).to(tl.uint8), mask=in_o)
    if WRITE_DIST:
        tl.store(dist_out_ptr + bt * total_pix + idx, (dist_bit != 0).to(tl.uint8), mask=in_o)


# =============================================================================
# Stage 1B: Zero-Full-Clone Early-Exit Exact 3x3 Blur (<10% frames touched!)
# =============================================================================


@triton.jit
def _post_blur_kernel(
    frames_in_ptr,
    frames_tmp_ptr,
    flags_ptr,
    H_o,
    W_o,
    fo_st,
    fo_sc,
    fo_sh,
    ft_st,
    ft_sc,
    ft_sh,
    OUT_DTYPE_CODE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    bt = tl.program_id(1)
    if (tl.load(flags_ptr + bt) & _C_FLAG_DO_BLUR) == 0:
        return
    ntx = tl.cdiv(W_o, BLOCK_W)
    nty = tl.cdiv(H_o, BLOCK_H)
    n_tiles = ntx * nty
    base_in = frames_in_ptr + bt * fo_st
    base_out = frames_tmp_ptr + bt * ft_st
    offs_y = tl.arange(0, BLOCK_H)[:, None]
    offs_x = tl.arange(0, BLOCK_W)[None, :]
    stride_t = tl.num_programs(0)
    t_idx = tl.program_id(0)
    while t_idx < n_tiles:
        pid_y = t_idx // ntx
        pid_x = t_idx - pid_y * ntx
        yo = pid_y * BLOCK_H + offs_y
        xo = pid_x * BLOCK_W + offs_x
        in_o = (yo < H_o) & (xo < W_o)
        for c in tl.static_range(3):
            zero_norm = (
                -_C_MEAN_R * _C_INV_STD_R
                if c == 0
                else (-_C_MEAN_G * _C_INV_STD_G if c == 1 else -_C_MEAN_B * _C_INV_STD_B)
            )
            c_in = base_in + c * fo_sc
            acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            for dy in range(-1, 2):
                yy = yo + dy
                for dx in range(-1, 2):
                    xx = xo + dx
                    ok = (yy >= 0) & (yy < H_o) & (xx >= 0) & (xx < W_o)
                    val = tl.load(c_in + tl.where(ok, yy * fo_sh + xx, 0), mask=ok, other=zero_norm).to(tl.float32)
                    acc += tl.where(ok, val, zero_norm)
            res = acc * (1.0 / 9.0)
            c_out = base_out + c * ft_sc + yo * ft_sh + xo
            if OUT_DTYPE_CODE == 1:
                tl.store(c_out, res.to(tl.bfloat16), mask=in_o)
            elif OUT_DTYPE_CODE == 2:
                tl.store(c_out, res.to(tl.float16), mask=in_o)
            else:
                tl.store(c_out, res, mask=in_o)
        t_idx += stride_t


@triton.jit
def _post_blur_copyback_kernel(
    frames_tmp_ptr,
    frames_out_ptr,
    flags_ptr,
    H_o,
    W_o,
    ft_st,
    ft_sc,
    ft_sh,
    fo_st,
    fo_sc,
    fo_sh,
    BLOCK_N: tl.constexpr,
):
    bt = tl.program_id(1)
    if (tl.load(flags_ptr + bt) & _C_FLAG_DO_BLUR) == 0:
        return
    total = H_o * W_o
    offs = tl.arange(0, BLOCK_N)
    step = tl.num_programs(0) * BLOCK_N
    pos = tl.program_id(0) * BLOCK_N
    while pos < total:
        idx = pos + offs
        in_o = idx < total
        yo = idx // W_o
        xo = idx - yo * W_o
        for c in tl.static_range(3):
            v = tl.load(frames_tmp_ptr + bt * ft_st + c * ft_sc + yo * ft_sh + xo, mask=in_o, other=0)
            tl.store(frames_out_ptr + bt * fo_st + c * fo_sc + yo * fo_sh + xo, v, mask=in_o)
        pos += step


# =============================================================================
# Stage 2: t=0 Prompt Morphological Jitter + Outer-Slice Part-Drop (0 D2H syncs!)
# =============================================================================


@triton.jit
def _post_stage1_finalize_kernel(
    valid_tmp_ptr,      # [B, T] int32
    obj_valid_pre_ptr,  # [B, K] int32
    pix_cnt_ptr,        # [B, T, K] int32
    probs_ptr,          # [24] float32
    valid_out_u8_ptr,   # [B, T] uint8 (bool view)
    obj_valid_out_u8_ptr,  # [B, K] uint8 (bool view)
    present_k_u8_ptr,   # [B, T, K] uint8 (bool view)
    morph_cnt_ptr,      # [B, K] int32
    ppd_minmax_ptr,     # [B, K, 2] int32
    ppd_cnt_ptr,        # [B, K] int32
    B,
    K,
    T,
    DO_STAGE2: tl.constexpr,
):
    """Per-clip parallel post-Stage-1 boolean output + Stage-2 scratch initializer (replaces 9 PyTorch launches!)."""
    b = tl.program_id(0)
    if b >= B:
        return
    min_px = tl.load(probs_ptr + 18)
    for k in range(0, K):
        ov = tl.load(obj_valid_pre_ptr + b * K + k) != 0
        if k > 0:
            t0_ok = tl.load(pix_cnt_ptr + (b * T + 0) * K + k).to(tl.float32) >= min_px
            ov = ov & t0_ok
        tl.store(obj_valid_out_u8_ptr + b * K + k, tl.where(ov, 1, 0).to(tl.uint8))
        if DO_STAGE2:
            tl.store(morph_cnt_ptr + b * K + k, 0)
            tl.store(ppd_cnt_ptr + b * K + k, 0)
            tl.store(ppd_minmax_ptr + (b * K + k) * 2 + 0, 1000000000)
            tl.store(ppd_minmax_ptr + (b * K + k) * 2 + 1, -1000000000)
    for t in range(0, T):
        # [P2-2] `valid_tmp` bit 1 marks 100%-ignore valid slots (`3 = valid | all_ignore`):
        # strictly require `v == 1` so fully ignored frames NEVER regain supervision after warping!
        v = tl.load(valid_tmp_ptr + b * T + t)
        vo = v == 1
        tl.store(valid_out_u8_ptr + b * T + t, tl.where(vo, 1, 0).to(tl.uint8))
        for k in range(0, K):
            ov_k = tl.load(obj_valid_out_u8_ptr + b * K + k).to(tl.int32) != 0
            pc = tl.load(pix_cnt_ptr + (b * T + t) * K + k) > 0
            tl.store(present_k_u8_ptr + (b * T + t) * K + k, tl.where(pc & vo & ov_k, 1, 0).to(tl.uint8))


@triton.jit
def _prompt_morph_pass1_kernel(
    masks_t0_ptr,
    prompt_tmp_ptr,
    morph_meta_ptr,
    morph_cnt_ptr,
    K,
    H_o,
    W_o,
    mo_sb,
    mo_sk,
    mo_sh,
    pt_sb,
    pt_sk,
    pt_sh,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    bk = tl.program_id(1)
    b = bk // K
    k = bk - b * K
    mm = morph_meta_ptr + bk * _C_MORPH_STRIDE
    op = tl.load(mm + 0).to(tl.int32)
    if op == 0:
        return
    ntx = tl.cdiv(W_o, BLOCK_W)
    nty = tl.cdiv(H_o, BLOCK_H)
    n_tiles = ntx * nty
    src_base = masks_t0_ptr + b * mo_sb + k * mo_sk
    is_dil = op > 0
    rad = tl.where(is_dil, op, -op)
    offs_y = tl.arange(0, BLOCK_H)[:, None]
    offs_x = tl.arange(0, BLOCK_W)[None, :]
    stride_t = tl.num_programs(0)
    t_idx = tl.program_id(0)
    s_tot = tl.zeros((), dtype=tl.int32)
    while t_idx < n_tiles:
        pid_y = t_idx // ntx
        pid_x = t_idx - pid_y * ntx
        yo = pid_y * BLOCK_H + offs_y
        xo = pid_x * BLOCK_W + offs_x
        in_o = (yo < H_o) & (xo < W_o)
        if is_dil:
            acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)
            for dy in range(-rad, rad + 1):
                yy = yo + dy
                for dx in range(-rad, rad + 1):
                    xx = xo + dx
                    ok = (yy >= 0) & (yy < H_o) & (xx >= 0) & (xx < W_o)
                    v = tl.load(src_base + tl.where(ok, yy * mo_sh + xx, 0), mask=ok, other=0.0) > 0.5
                    acc = acc | v.to(tl.int32)
        else:
            acc = tl.full((BLOCK_H, BLOCK_W), 1, dtype=tl.int32)
            for dy in range(-rad, rad + 1):
                yy = yo + dy
                for dx in range(-rad, rad + 1):
                    xx = xo + dx
                    ok = (yy >= 0) & (yy < H_o) & (xx >= 0) & (xx < W_o)
                    v = tl.load(src_base + tl.where(ok, yy * mo_sh + xx, 0), mask=ok, other=1.0) > 0.5
                    acc = acc & tl.where(ok, v.to(tl.int32), 1)
        dst_base = prompt_tmp_ptr + b * pt_sb + k * pt_sk + yo * pt_sh + xo
        tl.store(dst_base, acc.to(tl.float32), mask=in_o)
        s_tot += tl.sum(tl.where(in_o, acc, 0))
        t_idx += stride_t
    if s_tot > 0:
        tl.atomic_add(morph_cnt_ptr + bk, s_tot)


@triton.jit
def _prompt_morph_commit_and_ppd_bounds_kernel(
    masks_t0_ptr,
    prompt_tmp_ptr,
    prompt_out_ptr,
    morph_meta_ptr,
    morph_cnt_ptr,
    pix_cnt_ptr,
    ppd_minmax_ptr,
    T,
    K,
    H_o,
    W_o,
    mo_sb,
    mo_sk,
    mo_sh,
    pt_sb,
    pt_sk,
    pt_sh,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    bk = tl.program_id(1)
    b = bk // K
    k = bk - b * K
    mm = morph_meta_ptr + bk * _C_MORPH_STRIDE
    op = tl.load(mm + 0).to(tl.int32)
    do_ppd = tl.load(mm + 1) > 0.5
    p_cos = tl.load(mm + 2)
    p_sin = tl.load(mm + 3)
    min_px = tl.load(mm + 5)
    ov_k = tl.load(mm + 6) > 0.5

    src_area = tl.load(pix_cnt_ptr + (b * T + 0) * K + k).to(tl.float32)
    cand_area = tl.load(morph_cnt_ptr + bk).to(tl.float32)

    dil_ok = (op > 0) & ((cand_area <= 2.0 * src_area) | (src_area >= 512.0))
    ero_ok = (op < 0) & (cand_area >= min_px)
    use_morph = dil_ok | ero_ok

    keep_slot = ov_k & ((k == 0) | (src_area >= min_px))
    eff_area = tl.where(use_morph, cand_area, src_area)
    need_ppd = keep_slot & do_ppd & (eff_area >= 512.0)

    ntx = tl.cdiv(W_o, BLOCK_W)
    nty = tl.cdiv(H_o, BLOCK_H)
    n_tiles = ntx * nty
    offs_y = tl.arange(0, BLOCK_H)[:, None]
    offs_x = tl.arange(0, BLOCK_W)[None, :]
    stride_t = tl.num_programs(0)
    t_idx = tl.program_id(0)
    hi_s = 1000000000
    lo_s = -1000000000
    pmin_acc = tl.full((), hi_s, dtype=tl.int32)
    pmax_acc = tl.full((), lo_s, dtype=tl.int32)

    while t_idx < n_tiles:
        pid_y = t_idx // ntx
        pid_x = t_idx - pid_y * ntx
        yo = pid_y * BLOCK_H + offs_y
        xo = pid_x * BLOCK_W + offs_x
        in_o = (yo < H_o) & (xo < W_o)
        if not keep_slot:
            val = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        elif use_morph:
            val = tl.load(prompt_tmp_ptr + b * pt_sb + k * pt_sk + yo * pt_sh + xo, mask=in_o, other=0.0)
        else:
            val = tl.load(masks_t0_ptr + b * mo_sb + k * mo_sk + yo * mo_sh + xo, mask=in_o, other=0.0)
        tl.store(prompt_out_ptr + bk * (H_o * W_o) + yo * W_o + xo, val, mask=in_o)
        if need_ppd:
            fg = in_o & (val > 0.5)
            proj_q = tl.floor((xo.to(tl.float32) * p_cos + yo.to(tl.float32) * p_sin) * 1024.0 + 0.5).to(tl.int32)
            pmin_acc = tl.minimum(pmin_acc, tl.min(tl.where(fg, proj_q, hi_s)))
            pmax_acc = tl.maximum(pmax_acc, tl.max(tl.where(fg, proj_q, lo_s)))
        t_idx += stride_t

    if need_ppd:
        if pmin_acc < hi_s:
            tl.atomic_min(ppd_minmax_ptr + bk * 2 + 0, pmin_acc)
        if pmax_acc > lo_s:
            tl.atomic_max(ppd_minmax_ptr + bk * 2 + 1, pmax_acc)


@triton.jit
def _prompt_ppd_count_kernel(
    prompt_out_ptr,
    morph_meta_ptr,
    ppd_minmax_ptr,
    ppd_cnt_ptr,
    H_o,
    W_o,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    bk = tl.program_id(1)
    mm = morph_meta_ptr + bk * _C_MORPH_STRIDE
    if tl.load(mm + 1) <= 0.5:
        return
    pmin_q = tl.load(ppd_minmax_ptr + bk * 2 + 0)
    pmax_q = tl.load(ppd_minmax_ptr + bk * 2 + 1)
    if pmax_q < pmin_q:
        return
    p_cos = tl.load(mm + 2)
    p_sin = tl.load(mm + 3)
    cut_f = tl.load(mm + 4)
    pmin = pmin_q.to(tl.float32) * (1.0 / 1024.0)
    pmax = pmax_q.to(tl.float32) * (1.0 / 1024.0)
    p_cut = pmin + cut_f * (pmax - pmin)

    ntx = tl.cdiv(W_o, BLOCK_W)
    nty = tl.cdiv(H_o, BLOCK_H)
    n_tiles = ntx * nty
    offs_y = tl.arange(0, BLOCK_H)[:, None]
    offs_x = tl.arange(0, BLOCK_W)[None, :]
    stride_t = tl.num_programs(0)
    t_idx = tl.program_id(0)
    s_tot = tl.zeros((), dtype=tl.int32)
    while t_idx < n_tiles:
        pid_y = t_idx // ntx
        pid_x = t_idx - pid_y * ntx
        yo = pid_y * BLOCK_H + offs_y
        xo = pid_x * BLOCK_W + offs_x
        in_o = (yo < H_o) & (xo < W_o)
        val = tl.load(prompt_out_ptr + bk * (H_o * W_o) + yo * W_o + xo, mask=in_o, other=0.0)
        proj = xo.to(tl.float32) * p_cos + yo.to(tl.float32) * p_sin
        s_tot += tl.sum(tl.where(in_o & (val > 0.5) & (proj <= p_cut), 1, 0))
        t_idx += stride_t
    if s_tot > 0:
        tl.atomic_add(ppd_cnt_ptr + bk, s_tot)


@triton.jit
def _prompt_ppd_apply_kernel(
    prompt_out_ptr,
    morph_meta_ptr,
    ppd_minmax_ptr,
    ppd_cnt_ptr,
    H_o,
    W_o,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    bk = tl.program_id(1)
    mm = morph_meta_ptr + bk * _C_MORPH_STRIDE
    if tl.load(mm + 1) <= 0.5:
        return
    if tl.load(ppd_cnt_ptr + bk) < 64:
        return
    pmin_q = tl.load(ppd_minmax_ptr + bk * 2 + 0)
    pmax_q = tl.load(ppd_minmax_ptr + bk * 2 + 1)
    if pmax_q < pmin_q:
        return
    p_cos = tl.load(mm + 2)
    p_sin = tl.load(mm + 3)
    cut_f = tl.load(mm + 4)
    pmin = pmin_q.to(tl.float32) * (1.0 / 1024.0)
    pmax = pmax_q.to(tl.float32) * (1.0 / 1024.0)
    p_cut = pmin + cut_f * (pmax - pmin)

    ntx = tl.cdiv(W_o, BLOCK_W)
    nty = tl.cdiv(H_o, BLOCK_H)
    n_tiles = ntx * nty
    offs_y = tl.arange(0, BLOCK_H)[:, None]
    offs_x = tl.arange(0, BLOCK_W)[None, :]
    stride_t = tl.num_programs(0)
    t_idx = tl.program_id(0)
    while t_idx < n_tiles:
        pid_y = t_idx // ntx
        pid_x = t_idx - pid_y * ntx
        yo = pid_y * BLOCK_H + offs_y
        xo = pid_x * BLOCK_W + offs_x
        in_o = (yo < H_o) & (xo < W_o)
        ptr = prompt_out_ptr + bk * (H_o * W_o) + yo * W_o + xo
        val = tl.load(ptr, mask=in_o, other=0.0)
        proj = xo.to(tl.float32) * p_cos + yo.to(tl.float32) * p_sin
        tl.store(ptr, tl.where(proj <= p_cut, val, 0.0), mask=in_o)
        t_idx += stride_t


@triton.jit
def _zero_invalid_k_slots_kernel(
    masks_out_ptr,
    obj_valid_pre_ptr,
    obj_valid_ptr,
    T,
    K,
    H_o,
    W_o,
    mo_sb,
    mo_st,
    mo_sk,
    mo_sh,
    BLOCK_N: tl.constexpr,
):
    btk = tl.program_id(1)
    k = btk % K
    if k == 0:
        return
    bt = btk // K
    b = bt // T
    # Skip slots already written as 0.0 in Stage-1 (pre == 0) AND still-valid slots (out != 0)!
    if (tl.load(obj_valid_pre_ptr + b * K + k) == 0) | (tl.load(obj_valid_ptr + b * K + k).to(tl.int32) != 0):
        return
    t = bt - b * T
    total = H_o * W_o
    offs = tl.arange(0, BLOCK_N)
    step = tl.num_programs(0) * BLOCK_N
    pos = tl.program_id(0) * BLOCK_N
    base = masks_out_ptr + b * mo_sb + t * mo_st + k * mo_sk
    while pos < total:
        idx = pos + offs
        in_o = idx < total
        yo = idx // W_o
        xo = idx - yo * W_o
        tl.store(base + yo * mo_sh + xo, 0.0, mask=in_o)
        pos += step


# =============================================================================
# Public Entry Point (`vos_aug_triton_forward`) + Parity Hook
# =============================================================================


def _ts_mode_to_id(temporal_stride_mode: str | None, temporal_stride_v2: bool) -> int:
    if temporal_stride_mode is None:
        return 2 if temporal_stride_v2 else 3
    m = str(temporal_stride_mode).strip().lower()
    if m == "off":
        return 0
    if m == "monotonic":
        return 1
    if m == "legacy_v2":
        return 2
    return 3


def vos_aug_triton_run_stage1_from_meta(
    rgb_u8: torch.Tensor,
    masks_packed_u8: torch.Tensor,
    ignore_packed_u8: torch.Tensor | None,
    distractor_packed_u8: torch.Tensor | None,
    *,
    src_b: torch.Tensor,
    t_src: torch.Tensor,
    m_eff: torch.Tensor,
    flags: torch.Tensor,
    ov_cnt: torch.Tensor,
    ov_meta: torch.Tensor,
    occ_box: torch.Tensor,
    cj_meta: torch.Tensor,
    mean_rgb: torch.Tensor,
    obj_valid_pre: torch.Tensor,
    H_o: int,
    W_o: int,
    out_dtype: torch.dtype = torch.bfloat16,
    has_ignore: bool = False,
    has_distractor: bool = False,
    write_distractor: bool = False,
    run_blur_pass: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Direct Stage-1 (+ optional early-exit blur) launcher accepting explicit GPU metadata."""
    assert rgb_u8.is_cuda, "vos_aug_triton requires CUDA tensors"
    dev = rgb_u8.device
    B, T, H_s, W_s, _ = rgb_u8.shape
    if masks_packed_u8.ndim == 4:
        mp_5d = masks_packed_u8.unsqueeze(1)
        K = 1
    else:
        mp_5d = masks_packed_u8
        K = int(mp_5d.shape[1])
    W_p = int(mp_5d.shape[-1])
    if K not in (1, 2, 3, 4):
        raise ValueError(f"vos_aug_triton supports K in 1..4, got K={K}")

    rgb_c = rgb_u8.contiguous()
    mp_c = mp_5d.contiguous()
    use_ign = bool(has_ignore and ignore_packed_u8 is not None)
    ign_c = ignore_packed_u8.contiguous() if use_ign else mp_c
    use_dist_in = bool(has_distractor and distractor_packed_u8 is not None)
    dist_c = distractor_packed_u8.contiguous() if use_dist_in else mp_c
    do_write_dist = bool(write_distractor or use_dist_in)

    # Convert [B, T, 3] direct mean into [B, T, 4] (sum, cnt=1.0) format cleanly
    if mean_rgb.shape[-1] == 3:
        mean_4 = torch.cat([mean_rgb.contiguous(), torch.ones((B, T, 1), device=dev, dtype=torch.float32)], dim=-1)
    else:
        mean_4 = mean_rgb.contiguous()

    frames_out = torch.empty((B, T, 3, H_o, W_o), device=dev, dtype=out_dtype)
    masks_out = torch.empty((B, T, K, H_o, W_o), device=dev, dtype=torch.float32)
    ign_out = torch.empty((B, T, 1, H_o, W_o), device=dev, dtype=torch.bool) if use_ign else None
    dist_out = torch.empty((B, T, 1, H_o, W_o), device=dev, dtype=torch.bool) if do_write_dist else None
    pix_cnt = torch.zeros((B, T, K), device=dev, dtype=torch.int32)

    is_down = bool(H_o < H_s or W_o < W_s)
    out_dtype_code = _out_dtype_to_code(out_dtype)
    BLOCK_N = 256
    grid_1d = (triton.cdiv(H_o * W_o, BLOCK_N), B * T)

    _vos_aug_base_warp_kernel[grid_1d](
        rgb_c, mp_c, ign_c, dist_c,
        src_b.contiguous(), t_src.contiguous(), m_eff.contiguous(), flags.contiguous(),
        ov_cnt.contiguous(), cj_meta.contiguous(), mean_4, obj_valid_pre.contiguous(),
        frames_out, masks_out,
        ign_out if ign_out is not None else masks_out,
        dist_out if dist_out is not None else masks_out,
        pix_cnt,
        T, H_s, W_s, W_p, H_o, W_o,
        rgb_c.stride(0), rgb_c.stride(1), rgb_c.stride(2), rgb_c.stride(3),
        mp_c.stride(0), mp_c.stride(1), mp_c.stride(2),
        ign_c.stride(0), ign_c.stride(1) if use_ign else 0,
        dist_c.stride(0), dist_c.stride(1) if use_dist_in else 0,
        frames_out.stride(0), frames_out.stride(1), frames_out.stride(2), frames_out.stride(3),
        masks_out.stride(0), masks_out.stride(1), masks_out.stride(2), masks_out.stride(3),
        K_CONST=K, HAS_IGN=use_ign, HAS_DIST_IN=use_dist_in, WRITE_DIST=do_write_dist,
        IS_DOWNSAMPLE=is_down, OUT_DTYPE_CODE=out_dtype_code, BLOCK_N=BLOCK_N,
        num_warps=8, num_stages=1,
    )

    BLOCK_N_OV = 128
    _vos_aug_overlay_warp_kernel[(triton.cdiv(H_o * W_o, BLOCK_N_OV), B * T)](
        rgb_c, mp_c, ign_c, dist_c,
        src_b.contiguous(), t_src.contiguous(), m_eff.contiguous(), flags.contiguous(),
        ov_cnt.contiguous(), ov_meta.contiguous(), occ_box.contiguous(),
        cj_meta.contiguous(), mean_4, obj_valid_pre.contiguous(),
        frames_out, masks_out,
        ign_out if ign_out is not None else masks_out,
        dist_out if dist_out is not None else masks_out,
        pix_cnt,
        T, H_s, W_s, W_p, H_o, W_o,
        rgb_c.stride(0), rgb_c.stride(1), rgb_c.stride(2), rgb_c.stride(3),
        mp_c.stride(0), mp_c.stride(1), mp_c.stride(2),
        ign_c.stride(0), ign_c.stride(1) if use_ign else 0,
        dist_c.stride(0), dist_c.stride(1) if use_dist_in else 0,
        frames_out.stride(0), frames_out.stride(1), frames_out.stride(2), frames_out.stride(3),
        masks_out.stride(0), masks_out.stride(1), masks_out.stride(2), masks_out.stride(3),
        K_CONST=K, HAS_IGN=use_ign, HAS_DIST_IN=use_dist_in, WRITE_DIST=do_write_dist,
        IS_DOWNSAMPLE=is_down, OUT_DTYPE_CODE=out_dtype_code, BLOCK_N=BLOCK_N_OV,
        num_warps=4,
    )

    if run_blur_pass:
        blur_tmp = torch.empty_like(frames_out)
        n_tiles_bl = triton.cdiv(W_o, 32) * triton.cdiv(H_o, 16)
        _post_blur_kernel[(min(32, n_tiles_bl), B * T)](
            frames_out, blur_tmp, flags.contiguous(), H_o, W_o,
            frames_out.stride(1), frames_out.stride(2), frames_out.stride(3),
            blur_tmp.stride(1), blur_tmp.stride(2), blur_tmp.stride(3),
            OUT_DTYPE_CODE=out_dtype_code, BLOCK_H=16, BLOCK_W=32, num_warps=4,
        )
        _post_blur_copyback_kernel[(min(32, triton.cdiv(H_o * W_o, 256)), B * T)](
            blur_tmp, frames_out, flags.contiguous(), H_o, W_o,
            blur_tmp.stride(1), blur_tmp.stride(2), blur_tmp.stride(3),
            frames_out.stride(1), frames_out.stride(2), frames_out.stride(3),
            BLOCK_N=256, num_warps=4,
        )

    return frames_out, masks_out, ign_out, dist_out, pix_cnt


_VOS_AUG_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}


def _fast_launch_hooks_ok() -> bool:
    rt = triton.knobs.runtime
    if rt.debug or getattr(rt, "interpret", False):
        return False
    eh = rt.launch_enter_hook
    if eh is not None and bool(getattr(eh, "calls", True)):
        return False
    xh = rt.launch_exit_hook
    if xh is not None and bool(getattr(xh, "calls", True)):
        return False
    return True


def _can_use_fast_triton_launch(runtime_args: tuple[Any, ...], *, hooks_ok: bool | None = None) -> bool:
    if hooks_ok is False or (hooks_ok is None and not _fast_launch_hooks_ok()):
        return False
    for a in runtime_args:
        if type(a) is torch.Tensor and (a.data_ptr() & 15) != 0:
            return False
    return True


def _fast_launch_vos(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    cuda_stream: int,
    hooks_ok: bool | None = None,
) -> None:
    """Zero-binder Triton C-launcher (~2 us vs ~22 us per kernel launch)."""
    entry = _VOS_AUG_CK_CACHE.get(cache_key)
    if entry is not None and _can_use_fast_triton_launch(runtime_args, hooks_ok=hooks_ok):
        run_fn, fn_handle, packed_meta = entry
        g0 = int(grid[0])
        g1 = int(grid[1]) if len(grid) > 1 else 1
        g2 = int(grid[2]) if len(grid) > 2 else 1
        run_fn(
            g0,
            g1,
            g2,
            cuda_stream,
            fn_handle,
            packed_meta,
            None,
            None,
            None,
            *runtime_args,
        )
        return
    ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    if (
        ck is not None
        and cache_key not in _VOS_AUG_CK_CACHE
        and _can_use_fast_triton_launch(runtime_args, hooks_ok=hooks_ok)
        and not torch.cuda.is_current_stream_capturing()
    ):
        _VOS_AUG_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)


def _as_u8_view(t: torch.Tensor, dev: torch.device) -> torch.Tensor:
    if t.device == dev and t.is_contiguous():
        if t.dtype == torch.uint8:
            return t
        if t.dtype == torch.bool:
            return t.view(torch.uint8)
    return t.to(device=dev, dtype=torch.uint8).contiguous()


def plan_clean_occ_pan_step(
    *,
    px0: float,
    px1: float,
    py0: float,
    py1: float,
    has_fg: bool,
    H_o: int,
    W_o: int,
    bm00: float = 1.0,
    bm01: float = 0.0,
    bm10: float = 0.0,
    bm11: float = 1.0,
    is_pan: bool = True,
    pan_mx: float = 0.80,
    pan_my: float = 0.80,
    clean_occ_pan: bool = True,
) -> tuple[bool, float, float, float]:
    """Pure-Python reference matching `_finalize_overlays_and_photo_kernel`'s Occ M2 pan planner.

    Returns `(do_pan, dx_pan, dy_pan, oob_area_frac_unit_base)` where `do_pan=False` means the
    frame cleanly takes the donor-cutaway branch (`0%` gray OOB box).
    """
    wo_f = float(W_o)
    ho_f = float(H_o)
    inv_wm1 = 2.0 / max(1.0, wo_f - 1.0)
    inv_hm1 = 2.0 / max(1.0, ho_f - 1.0)
    nx_t = (0.5 * (px0 + px1) if has_fg else 0.5 * (wo_f - 1.0)) * inv_wm1 - 1.0
    ny_t = (0.5 * (py0 + py1) if has_fg else 0.5 * (ho_f - 1.0)) * inv_hm1 - 1.0
    if not clean_occ_pan:
        dx = -pan_mx if nx_t >= 0.0 else pan_mx
        dy = -pan_my if ny_t >= 0.0 else pan_my
        if not is_pan:
            return False, 0.0, 0.0, 0.0
        keep_x = max(0.0, 1.0 - abs(dx) * 0.5)
        keep_y = max(0.0, 1.0 - abs(dy) * 0.5)
        return True, dx, dy, 1.0 - keep_x * keep_y
    bx0_n = (px0 + 0.5) * (2.0 / wo_f) - 1.0
    bx1_n = (px1 + 0.5) * (2.0 / wo_f) - 1.0
    by0_n = (py0 + 0.5) * (2.0 / ho_f) - 1.0
    by1_n = (py1 + 0.5) * (2.0 / ho_f) - 1.0
    need_x = (1.0 - bx0_n if nx_t >= 0.0 else 1.0 + bx1_n) + 0.06
    need_y = (1.0 - by0_n if ny_t >= 0.0 else 1.0 + by1_n) + 0.06
    use_x = need_x <= need_y
    best_shift = min(need_x, need_y)
    base_lin_norm = max(abs(bm00) + abs(bm01), abs(bm10) + abs(bm11))
    do_pan = bool(is_pan and has_fg and (best_shift <= 0.85) and (base_lin_norm <= 1.15))
    if not do_pan:
        return False, 0.0, 0.0, 0.0
    dx = (-need_x if nx_t >= 0.0 else need_x) if use_x else 0.0
    dy = 0.0 if use_x else (-need_y if ny_t >= 0.0 else need_y)
    keep_x = max(0.0, 1.0 - abs(dx) * 0.5)
    keep_y = max(0.0, 1.0 - abs(dy) * 0.5)
    return True, dx, dy, 1.0 - keep_x * keep_y


def plan_b1_dist_paste_trajectory(
    rand_bt_slots_789: list[tuple[float, float, float]],
    *,
    clean_occ_pan: bool = True,
) -> list[tuple[float, float, float]]:
    """Pure-Python reference matching Overlay Slot C (`b1_dist_paste`) scale & `(tx, ty)` per frame."""
    T = len(rand_bt_slots_789)
    if T == 0:
        return []
    if not clean_occ_pan:
        return [
            (1.0 / (0.65 + u7 * 0.65), (2.0 * u8 - 1.0) * 0.55, (2.0 * u9 - 1.0) * 0.55)
            for (u7, u8, u9) in rand_bt_slots_789
        ]
    u7_0, u8_0, u9_0 = rand_bt_slots_789[0]
    _, u8_1, u9_1 = rand_bt_slots_789[min(1, T - 1)]
    inv_s0 = 1.0 / (0.65 + u7_0 * 0.65)
    tx0 = (2.0 * u8_0 - 1.0) * 0.45
    ty0 = (2.0 * u9_0 - 1.0) * 0.45
    t_den = float(max(1, T - 1))
    vx = ((2.0 * u8_1 - 1.0) * 0.30) / t_den
    vy = ((2.0 * u9_1 - 1.0) * 0.30) / t_den
    return [(inv_s0, tx0 + vx * float(t), ty0 + vy * float(t)) for t in range(T)]


def _resolve_cutaway_m2_action_cpu(do_pan_eff: bool, batch_size: int) -> str:
    """CPU reference for SU-2 M2 occlusion branch: returns 'pan', 'donor_cutaway', or 'preserve'."""
    if do_pan_eff:
        return "pan"
    if int(batch_size) > 1:
        return "donor_cutaway"
    return "preserve"


def _finalize_valid_tmp_cpu(valid_tmp_val: int) -> bool:
    """CPU reference for P2-2 valid_tmp finalization (`1` = valid, `3` = valid|all_ignore -> False)."""
    return int(valid_tmp_val) == 1


def vos_aug_triton_forward(
    rgb_u8: torch.Tensor,
    masks_packed_u8: torch.Tensor,
    valid_bool: torch.Tensor,
    ignore_packed_u8: torch.Tensor | None,
    distractor_packed_u8: torch.Tensor | None,
    probs_gpu: torch.Tensor,
    *,
    training: bool = True,
    target_hw: int | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    obj_valid_bool: torch.Tensor | None = None,
    b1_skip_mask: torch.Tensor | None = None,
    orig_ar_gpu: torch.Tensor | None = None,
    is_lw_mask: torch.Tensor | None = None,
    has_ignore: bool = False,
    has_distractor: bool = False,
    occ_aug_v2: bool = True,
    occ_min_frames: int = 1,
    occ_max_frames: int = 4,
    scale_range: tuple[float, float] = (0.80, 1.25),
    max_rotation_deg: float = 10.0,
    tiny_zoom_scale_range: tuple[float, float] = (0.35, 0.55),
    tiny_zoom_min_area_frac: float = 0.03,
    tiny_zoom_in_scale_range: tuple[float, float] = (1.35, 1.80),
    tiny_zoom_in_area_range: tuple[float, float] = (0.0002, 0.025),
    scale_jitter_range: tuple[float, float] = (0.70, 1.65),
    aniso_ar_range: tuple[float, float] = (0.88, 1.14),
    zoom_out_mean_pad: bool = True,
    anchor_swap_monotonic: bool = True,
    temporal_stride_mode: str | None = "monotonic",
    temporal_stride_v2: bool = False,
    b1_paste_to_distractor: bool = True,
    pj_radius_cap: int = 3,
    ever_has_blur: bool = True,
    ever_has_prompt_jitter: bool = True,
    ever_has_prompt_part_drop: bool = True,
    ever_has_occ_sweep: bool = True,
    ever_has_downscale_aa: bool = True,
    clean_occ_pan: bool = False,
    generator: torch.Generator | None = None,
    scratch_bufs: _VOSAugScratch | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Single-pass Triton VOS GPU augmentation pipeline (`K=1..3`, `0` D2H syncs, `0` spills)."""
    assert rgb_u8.is_cuda, "vos_aug_triton_forward requires CUDA tensors"
    dev = rgb_u8.device
    B, T, H_s, W_s, _ = rgb_u8.shape
    is_multi_obj = (masks_packed_u8.ndim == 5) or (obj_valid_bool is not None)
    if masks_packed_u8.ndim == 4:
        mp_5d = masks_packed_u8.unsqueeze(1)
        K = 1
    elif masks_packed_u8.ndim == 5:
        mp_5d = masks_packed_u8
        K = int(mp_5d.shape[1])
    else:
        raise ValueError(f"Expected 4D or 5D masks_packed_u8, got shape {tuple(masks_packed_u8.shape)}")
    W_p = int(mp_5d.shape[-1])
    if K not in (1, 2, 3, 4):
        raise ValueError(f"vos_aug_triton_forward supports K in 1..4, got K={K}")

    H_o = int(target_hw) if (target_hw is not None and int(target_hw) > 0) else H_s
    W_o = H_o if (target_hw is not None and int(target_hw) > 0) else W_s

    sc = _get_scratch(dev, scratch_bufs)
    sc.ensure(B, K, T, hw=max(H_o, W_o), dtype=out_dtype)
    assert (
        sc.stats_i is not None
        and sc.stats is not None
        and sc.t_src is not None
        and sc.src_b is not None
        and sc.valid_tmp is not None
        and sc.m_cand is not None
        and sc.m_base is not None
        and sc.m_eff is not None
        and sc.geo_flags is not None
        and sc.flags is not None
        and sc.t0_cnt is not None
        and sc.ov_cnt is not None
        and sc.ov_meta is not None
        and sc.occ_box is not None
        and sc.cj_meta is not None
        and sc.mean_rgb is not None
        and sc.pix_cnt is not None
        and sc.obj_valid_pre is not None
        and sc.morph_meta is not None
        and sc.morph_cnt is not None
        and sc.ppd_minmax is not None
        and sc.ppd_cnt is not None
        and sc.probs_32 is not None
        and sc.blur_tmp is not None
        and sc.prompt_tmp is not None
    )

    stats_i = sc.stats_i[:B, :K, :T]
    stats = sc.stats[:B, :K, :T]
    t_src = sc.t_src[:B, :T]
    src_b = sc.src_b[:B, :T]
    valid_tmp = sc.valid_tmp[:B, :T]
    m_cand = sc.m_cand[:B, :T]
    m_base = sc.m_base[:B, :T]
    m_eff = sc.m_eff[:B, :T]
    geo_flags = sc.geo_flags[:B, :T]
    flags = sc.flags[:B, :T]
    t0_cnt = sc.t0_cnt[:B]
    ov_cnt = sc.ov_cnt[:B, :T]
    ov_meta = sc.ov_meta[:B, :T]
    occ_box = sc.occ_box[:B, :T]
    cj_meta = sc.cj_meta[:B, :T]
    mean_rgb = sc.mean_rgb[:B, :T]
    pix_cnt = sc.pix_cnt[:B, :T, :K]
    obj_valid_pre = sc.obj_valid_pre[:B, :K]
    morph_meta = sc.morph_meta[:B, :K]

    n_pr = int(probs_gpu.numel())
    if n_pr >= 32:
        probs_eff = probs_gpu.contiguous()
        has_probs_32 = True
    elif n_pr == 24:
        probs_eff = probs_gpu.contiguous()
        has_probs_32 = False
    else:
        sc.probs_32.zero_()
        sc.probs_32[:n_pr].copy_(probs_gpu[:n_pr])
        probs_eff = sc.probs_32
        has_probs_32 = True

    rgb_c = rgb_u8 if rgb_u8.is_contiguous() else rgb_u8.contiguous()
    mp_c = mp_5d if mp_5d.is_contiguous() else mp_5d.contiguous()
    valid_u8 = _as_u8_view(valid_bool, dev)
    has_b1_skip = b1_skip_mask is not None
    b1_skip_u8 = _as_u8_view(b1_skip_mask, dev) if has_b1_skip else valid_u8
    if is_lw_mask is not None and is_lw_mask.shape != (B,):
        raise ValueError(f"Expected is_lw_mask shape {(B,)}, got {tuple(is_lw_mask.shape)}")
    has_is_lw = is_lw_mask is not None
    is_lw_u8 = _as_u8_view(is_lw_mask, dev) if has_is_lw else valid_u8
    has_orig_ar = orig_ar_gpu is not None
    orig_ar_eff = (
        orig_ar_gpu.to(device=dev, dtype=torch.float32).contiguous()
        if has_orig_ar
        else probs_eff
    )
    has_ov_in = obj_valid_bool is not None
    ov_in_u8 = _as_u8_view(obj_valid_bool, dev) if has_ov_in else valid_u8

    n_rc = B * N_CLIP_RAND
    # Single torch.rand call identical to pre-patch Philox stream (0 extra RNG launches + 100% bit-exact parity!)
    rand_all = torch.rand((n_rc + B * T * N_FRAME_RAND,), device=dev, dtype=torch.float32, generator=generator)
    rand_clip = rand_all[:n_rc].view(B, N_CLIP_RAND)
    rand_bt = rand_all[n_rc:].view(B, T, N_FRAME_RAND)

    # Stage 0A: Parallel 4-split hardware popc bitmask stats (zero-binder C-launcher!)
    dev_idx = dev.index if dev.index is not None else 0
    c_stream = torch.cuda.current_stream(dev).cuda_stream
    if training:
        n_bkt = B * K * T
        _fast_launch_vos(
            _bitmask_stats_init_kernel,
            ("bs_init", dev_idx, H_s, W_s, n_bkt),
            (n_bkt,),
            (stats, stats_i, H_s, W_s, n_bkt),
            {"num_warps": 1},
            c_stream,
        )
        _fast_launch_vos(
            _bitmask_stats_split_kernel,
            ("bs_split", dev_idx, K, T, H_s, W_s, W_p, mp_c.stride(0), mp_c.stride(1), mp_c.stride(2)),
            (n_bkt, 16),
            (
                mp_c, stats_i, H_s, W_s, W_p,
                mp_c.stride(0), mp_c.stride(1), mp_c.stride(2),
                K, T,
            ),
            {"N_SPLITS": 16, "BLOCK_BYTES": 256, "num_warps": 4},
            c_stream,
        )

    ts_mode_id = _ts_mode_to_id(temporal_stride_mode, temporal_stride_v2)
    ar_lo = max(0.25, float(aniso_ar_range[0]))
    ar_hi = max(ar_lo, float(aniso_ar_range[1]))

    _fast_launch_vos(
        _plan_geo_meta_kernel,
        ("plan_geo", dev_idx, B, K, T, H_s, W_s, H_o, W_o, has_b1_skip, bool(zoom_out_mean_pad), bool(anchor_swap_monotonic), ts_mode_id, bool(training), has_probs_32, has_orig_ar, has_is_lw),
        (B,),
        (
            stats_i, valid_u8, b1_skip_u8, orig_ar_eff, is_lw_u8, probs_eff, rand_clip, rand_bt,
            t_src, valid_tmp, m_cand, geo_flags, t0_cnt,
            B, K, T, H_s, W_s, H_o, W_o,
            float(scale_range[0]), float(scale_range[1]),
            float(max_rotation_deg) * (math.pi / 180.0),
            float(scale_jitter_range[0]), float(scale_jitter_range[1]),
            float(tiny_zoom_scale_range[0]), float(tiny_zoom_scale_range[1]),
            float(tiny_zoom_min_area_frac),
            float(tiny_zoom_in_scale_range[0]), float(tiny_zoom_in_scale_range[1]),
            float(tiny_zoom_in_area_range[0]), float(tiny_zoom_in_area_range[1]),
            math.log(ar_lo), math.log(ar_hi),
        ),
        {
            "has_b1_skip": has_b1_skip,
            "zoom_out_mean_pad": bool(zoom_out_mean_pad),
            "anchor_swap_monotonic": bool(anchor_swap_monotonic),
            "ts_mode_id": ts_mode_id,
            "do_training": bool(training),
            "has_probs_32": has_probs_32,
            "has_orig_ar": has_orig_ar,
            "has_is_lw": has_is_lw,
            "num_warps": 1,
        },
        c_stream,
    )

    is_down = bool(H_o < H_s or W_o < W_s)

    if training:
        _fast_launch_vos(
            _verify_t0_warp_kernel,
            ("verify_t0", dev_idx, T, H_s, W_s, W_p, H_o, W_o, mp_c.stride(0), mp_c.stride(2), is_down),
            (B, 32),
            (
                mp_c, t_src, m_cand, geo_flags, t0_cnt,
                H_s, W_s, W_p, H_o, W_o,
                mp_c.stride(0), mp_c.stride(2), T,
            ),
            {"N_SPLITS": 32, "BLOCK_PIX": 512, "IS_DOWNSAMPLE": is_down, "num_warps": 4},
            c_stream,
        )

    _fast_launch_vos(
        _resolve_mbase_kernel,
        ("res_mbase", dev_idx, B, K, T, H_s, W_s, H_o, W_o, has_ov_in, bool(training), has_probs_32),
        (B,),
        (
            m_cand, geo_flags, t0_cnt, ov_in_u8, probs_eff,
            m_base, m_eff, src_b, flags, ov_cnt, obj_valid_pre, pix_cnt, mean_rgb,
            B, K, T, H_s, W_s, H_o, W_o,
        ),
        {"has_obj_valid": has_ov_in, "do_training": bool(training), "has_probs_32": has_probs_32, "num_warps": 1},
        c_stream,
    )

    if training and has_probs_32 and ever_has_occ_sweep:
        _fast_launch_vos(
            _plan_occ_sweep_kernel,
            ("plan_sw", dev_idx, B, K, T, H_s, W_s, W_p, H_o, W_o, mp_c.stride(0), mp_c.stride(1), mp_c.stride(2), is_down, has_is_lw, has_probs_32),
            (B,),
            (
                stats_i, mp_c, t_src, valid_tmp, m_base, obj_valid_pre, is_lw_u8, probs_eff, rand_clip,
                geo_flags, flags, occ_box,
                B, K, T, H_s, W_s, W_p, H_o, W_o, mp_c.stride(0), mp_c.stride(1), mp_c.stride(2),
            ),
            {"IS_DOWNSAMPLE": is_down, "has_is_lw": has_is_lw, "has_probs_32": has_probs_32, "num_warps": 1},
            c_stream,
        )

    use_ign = bool(has_ignore and ignore_packed_u8 is not None)
    ign_c = ignore_packed_u8.contiguous() if use_ign else mp_c
    if training and use_ign:
        _fast_launch_vos(
            _ignore_all_ignored_kernel,
            ("ign_all", dev_idx, T, H_s, W_s, W_p, ign_c.stride(0), ign_c.stride(1)),
            (B * T,),
            (
                ign_c, t_src, valid_tmp, H_s, W_s, W_p,
                ign_c.stride(0), ign_c.stride(1), T,
            ),
            {"BLOCK_BYTES": 256, "num_warps": 4},
            c_stream,
        )

    _fast_launch_vos(
        _finalize_overlays_and_photo_kernel,
        ("fin_ov", dev_idx, B, K, T, H_s, W_s, H_o, W_o, bool(occ_aug_v2), int(occ_min_frames), int(occ_max_frames), bool(b1_paste_to_distractor), int(max(0, min(3, pj_radius_cap))), bool(training), has_probs_32, bool(clean_occ_pan), has_is_lw),
        (B,),
        (
            stats_i, t_src, valid_tmp, m_base, geo_flags, is_lw_u8, probs_eff, rand_clip, rand_bt,
            m_eff, src_b, flags, ov_cnt, ov_meta, occ_box, cj_meta, obj_valid_pre, morph_meta,
            B, K, T, H_s, W_s, H_o, W_o,
            int(occ_min_frames), int(occ_max_frames), int(max(0, min(3, pj_radius_cap))),
        ),
        {
            "occ_aug_v2": bool(occ_aug_v2),
            "b1_paste_to_distractor": bool(b1_paste_to_distractor),
            "do_training": bool(training),
            "has_probs_32": has_probs_32,
            "clean_occ_pan": bool(clean_occ_pan),
            "has_is_lw": has_is_lw,
            "num_warps": 1,
        },
        c_stream,
    )

    if training:
        stride_sub = 1 if max(H_o, W_o) <= 64 else (4 if max(H_o, W_o) <= 256 else 8)
        _fast_launch_vos(
            _warped_rgb_mean_kernel,
            ("rgb_mean", dev_idx, T, H_s, W_s, H_o, W_o, stride_sub, rgb_c.stride(0), rgb_c.stride(1), rgb_c.stride(2), rgb_c.stride(3)),
            (B * T, 1),
            (
                rgb_c, src_b, t_src, m_eff, flags, mean_rgb,
                T, H_s, W_s, H_o, W_o,
                rgb_c.stride(0), rgb_c.stride(1), rgb_c.stride(2), rgb_c.stride(3),
            ),
            {"STRIDE_SUB": stride_sub, "N_SPLITS": 1, "BLOCK_N": 256, "num_warps": 8},
            c_stream,
        )

    use_dist_in = bool(has_distractor and distractor_packed_u8 is not None)
    dist_c = distractor_packed_u8.contiguous() if use_dist_in else mp_c
    do_write_dist = bool(use_dist_in or (training and b1_paste_to_distractor))

    out_dtype_code = _out_dtype_to_code(out_dtype)
    frames_out = torch.empty((B, T, 3, H_o, W_o), device=dev, dtype=out_dtype)
    masks_out = torch.empty((B, T, K, H_o, W_o), device=dev, dtype=torch.float32)
    ign_out = torch.empty((B, T, 1, H_o, W_o), device=dev, dtype=torch.bool) if use_ign else None
    dist_out = torch.empty((B, T, 1, H_o, W_o), device=dev, dtype=torch.bool) if do_write_dist else None

    BLOCK_N = 256
    grid_1d = (triton.cdiv(H_o * W_o, BLOCK_N), B * T)
    maybe_aa = bool(has_probs_32 and ever_has_downscale_aa)
    # [Astra Pass-3 P1 #12] Key strictly on exact `out_dtype` (NEVER a BF16-only bool!) so FP16 vs FP32
    # vs BF16 launchers never collide across warp or blur kernels!
    s1_key_common = (
        dev_idx, K, T, H_s, W_s, W_p, H_o, W_o,
        use_ign, use_dist_in, do_write_dist, is_down, out_dtype, maybe_aa,
        rgb_c.stride(0), mp_c.stride(0), frames_out.stride(0), masks_out.stride(0),
    )

    _fast_launch_vos(
        _vos_aug_base_warp_kernel,
        ("s1_base", *s1_key_common),
        grid_1d,
        (
            rgb_c, mp_c, ign_c, dist_c,
            src_b, t_src, m_eff, flags, ov_cnt, cj_meta, mean_rgb, obj_valid_pre,
            frames_out, masks_out,
            ign_out if ign_out is not None else masks_out,
            dist_out if dist_out is not None else masks_out,
            pix_cnt,
            T, H_s, W_s, W_p, H_o, W_o,
            rgb_c.stride(0), rgb_c.stride(1), rgb_c.stride(2), rgb_c.stride(3),
            mp_c.stride(0), mp_c.stride(1), mp_c.stride(2),
            ign_c.stride(0), ign_c.stride(1) if use_ign else 0,
            dist_c.stride(0), dist_c.stride(1) if use_dist_in else 0,
            frames_out.stride(0), frames_out.stride(1), frames_out.stride(2), frames_out.stride(3),
            masks_out.stride(0), masks_out.stride(1), masks_out.stride(2), masks_out.stride(3),
        ),
        {
            "K_CONST": K, "HAS_IGN": use_ign, "HAS_DIST_IN": use_dist_in, "WRITE_DIST": do_write_dist,
            "IS_DOWNSAMPLE": is_down, "OUT_DTYPE_CODE": out_dtype_code, "BLOCK_N": BLOCK_N,
            "MAYBE_AA": maybe_aa, "num_warps": 8, "num_stages": 1,
        },
        c_stream,
    )

    if training:
        BLOCK_N_OV = 128
        _fast_launch_vos(
            _vos_aug_overlay_warp_kernel,
            ("s1_ov", *s1_key_common, bool(clean_occ_pan)),
            (triton.cdiv(H_o * W_o, BLOCK_N_OV), B * T),
            (
                rgb_c, mp_c, ign_c, dist_c,
                src_b, t_src, m_eff, flags, ov_cnt, ov_meta, occ_box,
                cj_meta, mean_rgb, obj_valid_pre,
                frames_out, masks_out,
                ign_out if ign_out is not None else masks_out,
                dist_out if dist_out is not None else masks_out,
                pix_cnt,
                T, H_s, W_s, W_p, H_o, W_o,
                rgb_c.stride(0), rgb_c.stride(1), rgb_c.stride(2), rgb_c.stride(3),
                mp_c.stride(0), mp_c.stride(1), mp_c.stride(2),
                ign_c.stride(0), ign_c.stride(1) if use_ign else 0,
                dist_c.stride(0), dist_c.stride(1) if use_dist_in else 0,
                frames_out.stride(0), frames_out.stride(1), frames_out.stride(2), frames_out.stride(3),
                masks_out.stride(0), masks_out.stride(1), masks_out.stride(2), masks_out.stride(3),
            ),
            {
                "K_CONST": K, "HAS_IGN": use_ign, "HAS_DIST_IN": use_dist_in, "WRITE_DIST": do_write_dist,
                "IS_DOWNSAMPLE": is_down, "OUT_DTYPE_CODE": out_dtype_code, "BLOCK_N": BLOCK_N_OV,
                "MAYBE_AA": maybe_aa, "CLEAN_OCC_PAN": bool(clean_occ_pan), "num_warps": 4,
            },
            c_stream,
        )

    if training and ever_has_blur:
        btmp = sc.blur_tmp[:B, :T, :, :H_o, :W_o]
        n_tiles_bl = triton.cdiv(W_o, 32) * triton.cdiv(H_o, 16)
        _fast_launch_vos(
            _post_blur_kernel,
            ("pblur", dev_idx, H_o, W_o, out_dtype, frames_out.stride(1), btmp.stride(1)),
            (n_tiles_bl, B * T),
            (
                frames_out, btmp, flags, H_o, W_o,
                frames_out.stride(1), frames_out.stride(2), frames_out.stride(3),
                btmp.stride(1), btmp.stride(2), btmp.stride(3),
            ),
            {"OUT_DTYPE_CODE": out_dtype_code, "BLOCK_H": 16, "BLOCK_W": 32, "num_warps": 4},
            c_stream,
        )
        _fast_launch_vos(
            _post_blur_copyback_kernel,
            ("pblur_cb", dev_idx, H_o, W_o, out_dtype, frames_out.stride(1), btmp.stride(1)),
            (min(256, triton.cdiv(H_o * W_o, 256)), B * T),
            (
                btmp, frames_out, flags, H_o, W_o,
                btmp.stride(1), btmp.stride(2), btmp.stride(3),
                frames_out.stride(1), frames_out.stride(2), frames_out.stride(3),
            ),
            {"BLOCK_N": 256, "num_warps": 4},
            c_stream,
        )

    do_stage2 = bool(training and (ever_has_prompt_jitter or ever_has_prompt_part_drop))
    valid_out = torch.empty((B, T), device=dev, dtype=torch.bool)
    obj_valid_out_k = torch.empty((B, K), device=dev, dtype=torch.bool)
    present_k = torch.empty((B, T, K), device=dev, dtype=torch.bool)
    morph_cnt = sc.morph_cnt[:B, :K]
    ppd_minmax = sc.ppd_minmax[:B, :K]
    ppd_cnt = sc.ppd_cnt[:B, :K]

    _fast_launch_vos(
        _post_stage1_finalize_kernel,
        ("ps1_fin", dev_idx, B, K, T, do_stage2),
        (B,),
        (
            valid_tmp, obj_valid_pre, pix_cnt, probs_eff,
            valid_out.view(torch.uint8), obj_valid_out_k.view(torch.uint8), present_k.view(torch.uint8),
            morph_cnt, ppd_minmax, ppd_cnt,
            B, K, T,
        ),
        {"DO_STAGE2": do_stage2, "num_warps": 1},
        c_stream,
    )

    if K > 1:
        _fast_launch_vos(
            _zero_invalid_k_slots_kernel,
            ("zero_k", dev_idx, T, K, H_o, W_o, masks_out.stride(0)),
            (min(16, triton.cdiv(H_o * W_o, 256)), B * T * K),
            (
                masks_out, obj_valid_pre, obj_valid_out_k.view(torch.uint8),
                T, K, H_o, W_o,
                masks_out.stride(0), masks_out.stride(1), masks_out.stride(2), masks_out.stride(3),
            ),
            {"BLOCK_N": 256, "num_warps": 4},
            c_stream,
        )

    if do_stage2:
        prompt_out = torch.empty((B, K, H_o, W_o), device=dev, dtype=torch.float32)
        n_tiles_s2 = triton.cdiv(W_o, 32) * triton.cdiv(H_o, 16)
        grid_s2 = (n_tiles_s2, B * K)
        ptmp = sc.prompt_tmp[:B, :K, :H_o, :W_o]
        if ever_has_prompt_jitter:
            _fast_launch_vos(
                _prompt_morph_pass1_kernel,
                ("pm_p1", dev_idx, K, H_o, W_o, masks_out.stride(0), ptmp.stride(0)),
                grid_s2,
                (
                    masks_out, ptmp, morph_meta, morph_cnt,
                    K, H_o, W_o,
                    masks_out.stride(0), masks_out.stride(2), masks_out.stride(3),
                    ptmp.stride(0), ptmp.stride(1), ptmp.stride(2),
                ),
                {"BLOCK_H": 16, "BLOCK_W": 32, "num_warps": 4},
                c_stream,
            )
        _fast_launch_vos(
            _prompt_morph_commit_and_ppd_bounds_kernel,
            ("pm_cm", dev_idx, T, K, H_o, W_o, masks_out.stride(0), ptmp.stride(0)),
            grid_s2,
            (
                masks_out, ptmp, prompt_out, morph_meta, morph_cnt, pix_cnt, ppd_minmax,
                T, K, H_o, W_o,
                masks_out.stride(0), masks_out.stride(2), masks_out.stride(3),
                ptmp.stride(0), ptmp.stride(1), ptmp.stride(2),
            ),
            {"BLOCK_H": 16, "BLOCK_W": 32, "num_warps": 4},
            c_stream,
        )
        if ever_has_prompt_part_drop:
            _fast_launch_vos(
                _prompt_ppd_count_kernel,
                ("ppd_cnt", dev_idx, H_o, W_o),
                grid_s2,
                (prompt_out, morph_meta, ppd_minmax, ppd_cnt, H_o, W_o),
                {"BLOCK_H": 16, "BLOCK_W": 32, "num_warps": 4},
                c_stream,
            )
            _fast_launch_vos(
                _prompt_ppd_apply_kernel,
                ("ppd_app", dev_idx, H_o, W_o),
                grid_s2,
                (prompt_out, morph_meta, ppd_minmax, ppd_cnt, H_o, W_o),
                {"BLOCK_H": 16, "BLOCK_W": 32, "num_warps": 4},
                c_stream,
            )
    else:
        prompt_out = masks_out[:, 0].contiguous().clone()

    if is_multi_obj:
        return frames_out, prompt_out, masks_out, valid_out, present_k, ign_out, dist_out, obj_valid_out_k
    return frames_out, prompt_out, masks_out, valid_out, present_k[:, :, 0], ign_out, dist_out, None


def inspect_vos_aug_triton_spills_and_smem(
    device: torch.device | str = "cuda",
    *,
    K: int = 1,
    H: int = 512,
    W: int = 512,
    T: int = 8,
    B: int = 4,
) -> dict[str, dict[str, int]]:
    """Compile and inspect real Triton 3.9 register spills & shared memory bytes across ALL kernels."""
    dev = torch.device(device)
    rgb = torch.randint(0, 256, (B, T, H, W, 3), device=dev, dtype=torch.uint8)
    mp = (
        torch.zeros((B, K, T, H, W // 8), device=dev, dtype=torch.uint8)
        if K > 1
        else torch.zeros((B, T, H, W // 8), device=dev, dtype=torch.uint8)
    )
    mp[..., H // 4 : H // 2, (W // 8) // 4 : (W // 8) // 2] = 0xFF
    valid = torch.ones((B, T), device=dev, dtype=torch.bool)
    probs = torch.zeros((32,), device=dev, dtype=torch.float32)
    probs[0] = 0.5; probs[1] = 0.75; probs[2] = 0.75; probs[3] = 0.25; probs[4] = 0.35
    probs[5] = 0.25; probs[6] = 0.20; probs[9] = 0.25; probs[12] = 0.25; probs[13] = 0.25
    probs[14] = 0.25; probs[15] = 0.30; probs[16] = 0.20; probs[17] = 3.0; probs[18] = 8.0
    probs[19] = 0.25; probs[20] = 0.65; probs[21] = 0.55
    probs[22] = 0.65 if K > 1 else 0.0
    probs[23] = float(K)
    probs[24] = 0.25
    probs[25] = 0.35
    probs[26] = 1.0
    ov = torch.ones((B, K), device=dev, dtype=torch.bool) if K > 1 else None
    vos_aug_triton_forward(
        rgb, mp, valid, mp[:, 0] if K > 1 else mp, mp[:, 0] if K > 1 else mp, probs,
        target_hw=H, obj_valid_bool=ov, has_ignore=True, has_distractor=True,
    )
    torch.cuda.synchronize(dev)

    kernels = {
        "bitmask_stats_init": _bitmask_stats_init_kernel,
        "bitmask_stats_split": _bitmask_stats_split_kernel,
        "ignore_all_ignored": _ignore_all_ignored_kernel,
        "plan_geo_meta": _plan_geo_meta_kernel,
        "verify_t0_warp": _verify_t0_warp_kernel,
        "resolve_mbase": _resolve_mbase_kernel,
        "plan_occ_sweep": _plan_occ_sweep_kernel,
        "finalize_overlays_photo": _finalize_overlays_and_photo_kernel,
        "warped_rgb_mean": _warped_rgb_mean_kernel,
        "vos_aug_fused_stage1": _vos_aug_base_warp_kernel,
        "vos_aug_overlay_stage1": _vos_aug_overlay_warp_kernel,
        "post_blur": _post_blur_kernel,
        "post_blur_copyback": _post_blur_copyback_kernel,
        "post_stage1_finalize": _post_stage1_finalize_kernel,
        "prompt_morph_pass1": _prompt_morph_pass1_kernel,
        "prompt_morph_commit": _prompt_morph_commit_and_ppd_bounds_kernel,
        "prompt_ppd_count": _prompt_ppd_count_kernel,
        "prompt_ppd_apply": _prompt_ppd_apply_kernel,
        "zero_invalid_k": _zero_invalid_k_slots_kernel,
    }
    report: dict[str, dict[str, int]] = {}
    for name, kern in kernels.items():
        compiled_list = []
        # Triton 3.9 stores compiled kernels in `device_caches[dev_idx][0]` (fallback `cache`)
        dc = getattr(kern, "device_caches", None)
        if isinstance(dc, dict):
            for _d, entry in dc.items():
                inner = entry[0] if isinstance(entry, tuple) else entry
                if isinstance(inner, dict):
                    compiled_list.extend(inner.values())
        if not compiled_list:
            cache = getattr(kern, "cache", None)
            if isinstance(cache, dict):
                for _d, inner in cache.items():
                    if isinstance(inner, dict):
                        compiled_list.extend(inner.values())
                    else:
                        compiled_list.append(inner)
        max_spills = 0
        max_smem = 0
        max_nregs = 0
        for compiled in compiled_list:
            meta = getattr(compiled, "metadata", None)
            sp = int(getattr(compiled, "n_spills", getattr(meta, "n_spills", 0) if meta else 0) or 0)
            sm = int(getattr(meta, "shared", 0) if meta else 0)
            nr = int(getattr(compiled, "n_regs", getattr(meta, "n_regs", 0) if meta else 0) or 0)
            max_spills = max(max_spills, sp)
            max_smem = max(max_smem, sm)
            max_nregs = max(max_nregs, nr)
        report[name] = {
            "compiled": len(compiled_list),
            "n_spills": max_spills,
            "shared_bytes": max_smem,
            "n_regs": max_nregs,
        }
    return report
