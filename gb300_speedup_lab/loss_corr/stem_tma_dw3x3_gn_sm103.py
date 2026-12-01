"""Walnut CUPTI Priority 2: Stem/Decoder `ConvNeXtBlock2D` DW3x3 + GroupNorm (sm_103, Triton 3.9).

Covers every `ConvNeXtBlock2D` in the walnut stem/decoder at 512^2 (`stem.s2_blk` / `decoder.fuse_s2.1` C=64 @
256^2, `stem.s4_blk` / `decoder.fuse_s4.1` / `iter_corr.iter_fb_s4.1` C=128 @ 128^2, `corr_enc.1` C=192 @ 64^2,
`decoder.up16_8.1` / `tap_fuse.1` C=256 @ 64^2 / 32^2).

1. **`patch_stem_dw3x3_gn(model)` (default `mode="auto"`, the shipping path).** Per call, picks between the two
   UPSTREAM `ConvNeXtBlock2D` dw3x3+GN code paths, so there is zero accuracy drift by construction:
     - `d3`:    upstream `fused_dw3x3_gn` (Gen 9 Lever D3 rolling-row Triton chain);
     - `cudnn`: upstream's own non-D3 branch `fused_groupnorm(self.dwconv(x))` (cuDNN depthwise conv).
   `cudnn` is chosen at >= `DISPATCH_CFG["CUDNN_MIN_ELEMS"]` elements (default 0 = always, for C <= `CUDNN_MAX_C`).
   Full-block fwd+bwd summed GPU-kernel time (GB300, walnut blocks x count): mbs=4 13.54 -> 11.32 ms (-2.22 ms/step),
   mbs=8 26.31 -> 21.47 ms (-4.84 ms/step) (`/home/catid/gb300_runs/stem_dw3x3/bench_v5_gputime.json`; the v1 40M
   threshold was tuned on launch-bound wall time and left 0.38 / 0.10 ms/step on the table). Existing non-class forwards (e.g. the Gen 9
   `_g9_convnext_s2_forward`, faster still on C=64) are left untouched unless `override_foreign=True`.

2. **`stem_dw3x3_gn` / `mode="exact"`: BIT-IDENTICAL recompute-fused kernels (opt-in, memory saver).**
   Upstream D3 round-trips `h_dw` / `dh_dw` through HBM scratch:
     fwd: `pass1` (dwconv -> writes h_dw + Welford) -> `merge` -> `pass2` (reads h_dw, writes y)
     bwd: `bwd_pass1` (writes h_dw + ds/db) -> `reduce_c1c2` -> `pass2_dx` (reads h_dw, writes dh_dw) ->
          `dx` (reads dh_dw) -> `ddw` (reads dh_dw + x)
   This module recomputes the depthwise conv in registers instead:
     fwd: `stats` (no store) -> upstream `merge` -> `norm` (recompute dwconv -> y)
     bwd: `dsdb` (no store) -> upstream `reduce_c1c2` -> `dx_ddw` (ONE pass: h_dw at 3 column phases -> dh_dw in
          registers -> rolling conv^T `dx` + zero-atomic `ddw` partials; writes only dx)
   Identical tile decomposition / expression trees / Welford partials, the SAME upstream `merge` / `reduce_c1c2` /
   `dwdb` kernels and `dw_part.sum(dim=(0, 1))`, and exact emulation of upstream's BF16/FP16 scratch rounding
   (`HDW_ROUND`) => `torch.equal` outputs AND gradients vs upstream. 0 spills, SMEM <= 4 KiB, peak memory -20..-40%
   (C64@256^2 N=32: 668 -> 539 MiB), but 1.4-1.6x SLOWER than D3: these row-loop dwconv kernels are bound by memory
   latency, not bandwidth (~2 TB/s), which is why `auto` never selects them.

Compliance: `@torch.library.custom_op` (`gb300_stem_dw::*`) with exact non-aliasing `register_fake`, explicit
`AutocastCUDA` impls, `register_autograd`, zero atomics.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_DTYPE_TO_CODE: dict[torch.dtype, int] = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}
# `HDW_ROUND` codes: emulate upstream's scratch-buffer storage dtype for `h_dw` / `dh_dw`.
_ROUND_NONE: int = 0
_ROUND_BF16: int = 1
_ROUND_FP16: int = 2
# Implementation selector (custom-op int arg kept for forward-compatible graph specialization).
IMPL_EXACT: int = 1

_UP: Any = None
_UP_CHECKED: bool = False
_COMPILED: dict[str, Any] = {}


def _get_upstream() -> Any:
    """Upstream `second_opt.vos.fused_gn_gelu` (read-only: shared merge/reduce kernels + tile heuristics)."""
    global _UP, _UP_CHECKED
    if not _UP_CHECKED:
        _UP_CHECKED = True
        try:
            from second_opt.vos import fused_gn_gelu as up  # type: ignore[import-not-found]

            needed = (
                "_nhwc_gn_stats_merge_kernel",
                "_nhwc_gn_bwd_reduce_c1c2_kernel",
                "_nhwc_gn_bwd_dwdb_kernel",
                "_choose_block_c",
                "_choose_num_warps",
                "_choose_merge_warps",
            )
            _UP = up if all(hasattr(up, n) for n in needed) else None
        except Exception:  # pragma: no cover
            _UP = None
    return _UP


def _round_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return _ROUND_BF16
    if dtype == torch.float16:
        return _ROUND_FP16
    return _ROUND_NONE


def _resolve_out_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _is_strict_channels_last(t: torch.Tensor) -> bool:
    if t.ndim != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        return False
    _, c, h, w = t.shape
    return t.stride() == (c * h * w, 1, c * w, c)


def _to_nhwc_contiguous_4d(t: torch.Tensor) -> torch.Tensor:
    if t.is_contiguous(memory_format=torch.channels_last):
        return t.permute(0, 2, 3, 1)
    return t.to(memory_format=torch.channels_last).permute(0, 2, 3, 1)


# Rolling-path knobs. `NUM_STAGES` (software pipelining of the row loop) does NOT change numerics; the defaults
# (`BLOCK_W=0`, `SPLIT_H=0`, `NUM_WARPS=0` -> upstream heuristics) are required for bit-exactness vs upstream.
ROLLING_CFG: dict[str, int] = {"NUM_STAGES": 1, "BLOCK_W": 0, "SPLIT_H": 0, "NUM_WARPS": 0}


def _tile_config(C: int, W: int, H: int) -> tuple[int, int, int, int, int]:
    """EXACT upstream D3 tile decomposition (required for bit-identical Welford / ds-db / ddw partials)."""
    up = _get_upstream()
    BLOCK_C = int(up._choose_block_c(C))
    BLOCK_W = int(ROLLING_CFG["BLOCK_W"]) or (8 if BLOCK_C <= 64 else 4)
    n_w_tiles = triton.cdiv(W, BLOCK_W)
    SPLIT_H = min(H, int(ROLLING_CFG["SPLIT_H"]) or (4 if n_w_tiles >= 8 else 8))
    n_warps = int(ROLLING_CFG["NUM_WARPS"]) or int(up._choose_num_warps(BLOCK_C))
    return BLOCK_C, BLOCK_W, n_w_tiles, SPLIT_H, n_warps


_L2_BYTES_CACHE: dict[int, int] = {}


def _l2_bytes(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    v = _L2_BYTES_CACHE.get(idx)
    if v is None:
        try:
            v = int(getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0)) or (96 << 20)
        except Exception:  # pragma: no cover
            v = 96 << 20
        _L2_BYTES_CACHE[idx] = v
    return v


def _choose_l2_chunk(N: int, H: int, W: int, C: int, elem_bytes: int, n_tensors: int, device: torch.device) -> int:
    """Frames per chunk so the 2nd recompute pass re-reads `x` (+`dy`) from L2 (~60% of L2 budget)."""
    frame = max(1, H * W * C * elem_bytes * n_tensors)
    budget = int(_l2_bytes(device) * 0.6)
    return max(1, min(N, budget // frame))


# =============================================================================
# 1. Triton Kernels (register-only rolling windows, zero atomics, zero h_dw / dh_dw HBM)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _round_store_dtype(v, HDW_ROUND: tl.constexpr):
        if HDW_ROUND == 1:
            v = v.to(tl.bfloat16).to(tl.float32)
        elif HDW_ROUND == 2:
            v = v.to(tl.float16).to(tl.float32)
        return v

    @triton.jit
    def _sdw_fwd_stats_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dw_w_ptr,       # [C, 9] float32
        part_cnt_ptr,   # [N, TOT_S] float32
        part_mean_ptr,  # [N, TOT_S, C] float32
        part_m2_ptr,    # [N, TOT_S, C] float32
        H, W, C,
        N_W_TILES: tl.constexpr,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fwd stats: rolling 3x3 dwconv + anchor-shifted Welford partials (bit-identical to upstream pass1, NO h_dw store)."""
        pid_w = tl.program_id(0).to(tl.int32)
        pid_sh = tl.program_id(1).to(tl.int32)
        pid_nc = tl.program_id(2).to(tl.int64)
        n_ct = tl.cdiv(C, BLOCK_C)
        n = pid_nc // n_ct
        pid_c = (pid_nc % n_ct).to(tl.int32)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        n_off = n * H64 * W64 * C64
        row_s32 = W * C

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c64 = c_offs.to(tl.int64)
        wb = c64 * 9
        w0 = tl.load(dw_w_ptr + wb + 0, mask=c_mask, other=0.0)
        w1 = tl.load(dw_w_ptr + wb + 1, mask=c_mask, other=0.0)
        w2 = tl.load(dw_w_ptr + wb + 2, mask=c_mask, other=0.0)
        w3 = tl.load(dw_w_ptr + wb + 3, mask=c_mask, other=0.0)
        w4 = tl.load(dw_w_ptr + wb + 4, mask=c_mask, other=0.0)
        w5 = tl.load(dw_w_ptr + wb + 5, mask=c_mask, other=0.0)
        w6 = tl.load(dw_w_ptr + wb + 6, mask=c_mask, other=0.0)
        w7 = tl.load(dw_w_ptr + wb + 7, mask=c_mask, other=0.0)
        w8 = tl.load(dw_w_ptr + wb + 8, mask=c_mask, other=0.0)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        wm = w_offs < W
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        m_m1 = ((w_m1 >= 0) & (w_m1 < W))[:, None] & c_mask[None, :]
        m_0 = wm[:, None] & c_mask[None, :]
        m_p1 = ((w_p1 >= 0) & (w_p1 < W))[:, None] & c_mask[None, :]
        o_m1 = w_m1[:, None] * C + c_offs[None, :]
        o_0 = w_offs[:, None] * C + c_offs[None, :]
        o_p1 = w_p1[:, None] * C + c_offs[None, :]

        rows_per = tl.cdiv(H, SPLIT_H)
        h_start = pid_sh * rows_per
        h_end = tl.minimum(h_start + rows_per, H)
        w_cnt = tl.sum(wm.to(tl.float32), axis=0)

        x_n = x_ptr + n_off
        shift_c = tl.load(x_n + c_offs, mask=c_mask, other=0.0).to(tl.float32) * (
            w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8
        )

        sum_s_2d = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        sum_sq_2d = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        cnt = tl.full((), 0.0, tl.float32)
        acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        if (h_start < h_end) & (w_cnt > 0.0):
            for r in range(h_start - 1, h_end + 1):
                r_ok = (r >= 0) & (r < H)
                r_off = r * row_s32
                xl = tl.load(x_n + r_off + o_m1, mask=m_m1 & r_ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
                xc = tl.load(x_n + r_off + o_0, mask=m_0 & r_ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
                xr = tl.load(x_n + r_off + o_p1, mask=m_p1 & r_ok, other=0.0, eviction_policy="evict_last").to(tl.float32)

                c_bot = w6[None, :] * xl + w7[None, :] * xc + w8[None, :] * xr
                c_mid = w3[None, :] * xl + w4[None, :] * xc + w5[None, :] * xr
                c_top = w0[None, :] * xl + w1[None, :] * xc + w2[None, :] * xr

                emit_h = r - 1
                if (emit_h >= h_start) & (emit_h < h_end):
                    val = acc_prev + c_bot
                    xs = tl.where(wm[:, None], val - shift_c[None, :], 0.0)
                    sum_s_2d += xs
                    sum_sq_2d += xs * xs
                    cnt += w_cnt

                acc_prev = acc_curr + c_mid
                acc_curr = c_top

        sum_s = tl.sum(sum_s_2d, axis=0)
        sum_sq = tl.sum(sum_sq_2d, axis=0)
        s_idx = pid_sh * N_W_TILES + pid_w
        ns_idx = n * (SPLIT_H * N_W_TILES) + s_idx.to(tl.int64)
        mean_s = sum_s / tl.maximum(cnt, 1.0)
        mean_c = shift_c + mean_s
        m2_c = tl.maximum(sum_sq - sum_s * mean_s, 0.0)
        if pid_c == 0:
            tl.store(part_cnt_ptr + ns_idx, cnt)
        out_b = ns_idx * C64 + c64
        tl.store(part_mean_ptr + out_b, mean_c, mask=c_mask)
        tl.store(part_m2_ptr + out_b, m2_c, mask=c_mask)

    @triton.jit
    def _sdw_fwd_norm_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dw_w_ptr,       # [C, 9] float32
        gw_ptr,         # [C]
        gb_ptr,         # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        y_ptr,          # [N, H, W, C] contiguous NHWC (out dtype)
        H, W, C, G, C_PER_G,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HDW_ROUND: tl.constexpr,
    ):
        """Fwd norm: recompute rolling dwconv in registers, emulate upstream h_dw storage rounding, normalize + affine."""
        pid_w = tl.program_id(0).to(tl.int32)
        pid_sh = tl.program_id(1).to(tl.int32)
        pid_nc = tl.program_id(2).to(tl.int64)
        n_ct = tl.cdiv(C, BLOCK_C)
        n = pid_nc // n_ct
        pid_c = (pid_nc % n_ct).to(tl.int32)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        n_off = n * H64 * W64 * C64
        row_s32 = W * C

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c64 = c_offs.to(tl.int64)
        wb = c64 * 9
        w0 = tl.load(dw_w_ptr + wb + 0, mask=c_mask, other=0.0)
        w1 = tl.load(dw_w_ptr + wb + 1, mask=c_mask, other=0.0)
        w2 = tl.load(dw_w_ptr + wb + 2, mask=c_mask, other=0.0)
        w3 = tl.load(dw_w_ptr + wb + 3, mask=c_mask, other=0.0)
        w4 = tl.load(dw_w_ptr + wb + 4, mask=c_mask, other=0.0)
        w5 = tl.load(dw_w_ptr + wb + 5, mask=c_mask, other=0.0)
        w6 = tl.load(dw_w_ptr + wb + 6, mask=c_mask, other=0.0)
        w7 = tl.load(dw_w_ptr + wb + 7, mask=c_mask, other=0.0)
        w8 = tl.load(dw_w_ptr + wb + 8, mask=c_mask, other=0.0)

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)
        if HAS_WEIGHT:
            gw_c = tl.load(gw_ptr + c64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            gb_c = tl.load(gb_ptr + c64, mask=c_mask, other=0.0).to(tl.float32)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        wm = w_offs < W
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        m_m1 = ((w_m1 >= 0) & (w_m1 < W))[:, None] & c_mask[None, :]
        m_0 = wm[:, None] & c_mask[None, :]
        m_p1 = ((w_p1 >= 0) & (w_p1 < W))[:, None] & c_mask[None, :]
        o_m1 = w_m1[:, None] * C + c_offs[None, :]
        o_0 = w_offs[:, None] * C + c_offs[None, :]
        o_p1 = w_p1[:, None] * C + c_offs[None, :]

        rows_per = tl.cdiv(H, SPLIT_H)
        h_start = pid_sh * rows_per
        h_end = tl.minimum(h_start + rows_per, H)

        x_n = x_ptr + n_off
        y_n = y_ptr + n_off
        acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        if h_start < h_end:
            for r in range(h_start - 1, h_end + 1):
                r_ok = (r >= 0) & (r < H)
                r_off = r * row_s32
                xl = tl.load(x_n + r_off + o_m1, mask=m_m1 & r_ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
                xc = tl.load(x_n + r_off + o_0, mask=m_0 & r_ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
                xr = tl.load(x_n + r_off + o_p1, mask=m_p1 & r_ok, other=0.0, eviction_policy="evict_first").to(tl.float32)

                c_bot = w6[None, :] * xl + w7[None, :] * xc + w8[None, :] * xr
                c_mid = w3[None, :] * xl + w4[None, :] * xc + w5[None, :] * xr
                c_top = w0[None, :] * xl + w1[None, :] * xc + w2[None, :] * xr

                emit_h = r - 1
                if (emit_h >= h_start) & (emit_h < h_end):
                    val = _round_store_dtype(acc_prev + c_bot, HDW_ROUND)
                    z = (val - mean_c[None, :]) * rstd_c[None, :]
                    if HAS_WEIGHT:
                        z = z * gw_c[None, :]
                    if HAS_BIAS:
                        z = z + gb_c[None, :]
                    tl.store(y_n + emit_h * row_s32 + o_0, z, mask=m_0, eviction_policy="evict_first")

                acc_prev = acc_curr + c_mid
                acc_curr = c_top

    @triton.jit
    def _sdw_bwd_dsdb_kernel(
        dy_ptr,         # [N, H, W, C] contiguous NHWC
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dw_w_ptr,       # [C, 9] float32
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        part_ds_ptr,    # [N, TOT_S, C] float32
        part_db_ptr,    # [N, TOT_S, C] float32
        H, W, C, G, C_PER_G,
        N_W_TILES: tl.constexpr,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Bwd pass A: rolling recompute of h_dw (FP32, as upstream bwd_pass1) + partial (ds, db), NO h_dw store."""
        pid_w = tl.program_id(0).to(tl.int32)
        pid_sh = tl.program_id(1).to(tl.int32)
        pid_nc = tl.program_id(2).to(tl.int64)
        n_ct = tl.cdiv(C, BLOCK_C)
        n = pid_nc // n_ct
        pid_c = (pid_nc % n_ct).to(tl.int32)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        n_off = n * H64 * W64 * C64
        row_s32 = W * C

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c64 = c_offs.to(tl.int64)
        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)

        wb = c64 * 9
        w0 = tl.load(dw_w_ptr + wb + 0, mask=c_mask, other=0.0)
        w1 = tl.load(dw_w_ptr + wb + 1, mask=c_mask, other=0.0)
        w2 = tl.load(dw_w_ptr + wb + 2, mask=c_mask, other=0.0)
        w3 = tl.load(dw_w_ptr + wb + 3, mask=c_mask, other=0.0)
        w4 = tl.load(dw_w_ptr + wb + 4, mask=c_mask, other=0.0)
        w5 = tl.load(dw_w_ptr + wb + 5, mask=c_mask, other=0.0)
        w6 = tl.load(dw_w_ptr + wb + 6, mask=c_mask, other=0.0)
        w7 = tl.load(dw_w_ptr + wb + 7, mask=c_mask, other=0.0)
        w8 = tl.load(dw_w_ptr + wb + 8, mask=c_mask, other=0.0)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        wm = w_offs < W
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        m_m1 = ((w_m1 >= 0) & (w_m1 < W))[:, None] & c_mask[None, :]
        m_0 = wm[:, None] & c_mask[None, :]
        m_p1 = ((w_p1 >= 0) & (w_p1 < W))[:, None] & c_mask[None, :]
        o_m1 = w_m1[:, None] * C + c_offs[None, :]
        o_0 = w_offs[:, None] * C + c_offs[None, :]
        o_p1 = w_p1[:, None] * C + c_offs[None, :]

        rows_per = tl.cdiv(H, SPLIT_H)
        h_start = pid_sh * rows_per
        h_end = tl.minimum(h_start + rows_per, H)

        x_n = x_ptr + n_off
        dy_n = dy_ptr + n_off

        ds_2d = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        db_2d = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        if h_start < h_end:
            for r in range(h_start - 1, h_end + 1):
                r_ok = (r >= 0) & (r < H)
                r_off = r * row_s32
                xl = tl.load(x_n + r_off + o_m1, mask=m_m1 & r_ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
                xc = tl.load(x_n + r_off + o_0, mask=m_0 & r_ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
                xr = tl.load(x_n + r_off + o_p1, mask=m_p1 & r_ok, other=0.0, eviction_policy="evict_last").to(tl.float32)

                c_bot = w6[None, :] * xl + w7[None, :] * xc + w8[None, :] * xr
                c_mid = w3[None, :] * xl + w4[None, :] * xc + w5[None, :] * xr
                c_top = w0[None, :] * xl + w1[None, :] * xc + w2[None, :] * xr

                emit_h = r - 1
                if (emit_h >= h_start) & (emit_h < h_end):
                    val = acc_prev + c_bot
                    e_off = emit_h * row_s32 + o_0
                    dyf = tl.load(dy_n + e_off, mask=m_0, other=0.0, eviction_policy="evict_last").to(tl.float32)
                    x_hat = (val - mean_c[None, :]) * rstd_c[None, :]
                    ds_2d += dyf * x_hat
                    db_2d += dyf

                acc_prev = acc_curr + c_mid
                acc_curr = c_top

        s_idx = pid_sh * N_W_TILES + pid_w
        out_base = (n * (SPLIT_H * N_W_TILES) + s_idx.to(tl.int64)) * C64 + c64
        tl.store(part_ds_ptr + out_base, tl.sum(ds_2d, axis=0), mask=c_mask)
        tl.store(part_db_ptr + out_base, tl.sum(db_2d, axis=0), mask=c_mask)

    @triton.jit
    def _sdw_dhdw_at(
        acc_prev, c_bot, dy_n, e_off, m_e, valid_row,
        mean_c, rstd_c, gw_c, c1_c, c2_c,
        HAS_WEIGHT: tl.constexpr,
        HDW_ROUND: tl.constexpr,
    ):
        """dh_dw at one column phase, bit-identical to upstream `pass2_dx` reading/writing its rounded scratch."""
        hval = _round_store_dtype(acc_prev + c_bot, HDW_ROUND)
        m = m_e & valid_row
        dyf = tl.load(dy_n + e_off, mask=m, other=0.0).to(tl.float32)
        x_hat = (hval - mean_c[None, :]) * rstd_c[None, :]
        if HAS_WEIGHT:
            dgn = rstd_c[None, :] * (gw_c[None, :] * dyf - x_hat * c1_c[None, :] - c2_c[None, :])
        else:
            dgn = rstd_c[None, :] * (dyf - x_hat * c1_c[None, :] - c2_c[None, :])
        dgn = _round_store_dtype(dgn, HDW_ROUND)
        return tl.where(m, dgn, 0.0)

    @triton.jit
    def _sdw_bwd_dx_ddw_kernel(
        dy_ptr,         # [N, H, W, C] contiguous NHWC
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dw_w_ptr,       # [C, 9] float32
        gw_ptr,         # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        c1_ptr,         # [N, G] float32
        c2_ptr,         # [N, G] float32
        dx_ptr,         # [N, H, W, C] NHWC (x dtype)
        dw_part_ptr,    # [N, TOT_S, C, 9] float32
        H, W, C, G, C_PER_G,
        N_W_TILES: tl.constexpr,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HDW_ROUND: tl.constexpr,
        NEEDS_DX: tl.constexpr,
        NEEDS_DDW: tl.constexpr,
    ):
        """Bwd pass B (ONE pass): recompute h_dw at column phases {-1, 0, +1} -> dh_dw in registers ->
        rolling conv^T `dx` + zero-atomic `ddw` partials. Bit-identical to upstream `pass2_dx` -> `dx` -> `ddw`."""
        pid_w = tl.program_id(0).to(tl.int32)
        pid_sh = tl.program_id(1).to(tl.int32)
        pid_nc = tl.program_id(2).to(tl.int64)
        n_ct = tl.cdiv(C, BLOCK_C)
        n = pid_nc // n_ct
        pid_c = (pid_nc % n_ct).to(tl.int32)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        n_off = n * H64 * W64 * C64
        row_s32 = W * C

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c64 = c_offs.to(tl.int64)
        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        ng = n * G64 + g_offs
        mean_c = tl.load(mean_ptr + ng, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + ng, mask=c_mask, other=1.0)
        c1_c = tl.load(c1_ptr + ng, mask=c_mask, other=0.0)
        c2_c = tl.load(c2_ptr + ng, mask=c_mask, other=0.0)
        if HAS_WEIGHT:
            gw_c = tl.load(gw_ptr + c64, mask=c_mask, other=1.0).to(tl.float32)
        else:
            gw_c = rstd_c  # unused placeholder

        wb = c64 * 9
        w0 = tl.load(dw_w_ptr + wb + 0, mask=c_mask, other=0.0)
        w1 = tl.load(dw_w_ptr + wb + 1, mask=c_mask, other=0.0)
        w2 = tl.load(dw_w_ptr + wb + 2, mask=c_mask, other=0.0)
        w3 = tl.load(dw_w_ptr + wb + 3, mask=c_mask, other=0.0)
        w4 = tl.load(dw_w_ptr + wb + 4, mask=c_mask, other=0.0)
        w5 = tl.load(dw_w_ptr + wb + 5, mask=c_mask, other=0.0)
        w6 = tl.load(dw_w_ptr + wb + 6, mask=c_mask, other=0.0)
        w7 = tl.load(dw_w_ptr + wb + 7, mask=c_mask, other=0.0)
        w8 = tl.load(dw_w_ptr + wb + 8, mask=c_mask, other=0.0)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        w_m2 = w_offs - 2
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        w_p2 = w_offs + 2
        # x column masks/offsets for phases -2..+2 (h_dw at phase d uses x columns d-1..d+1)
        v_m2 = (w_m2 >= 0) & (w_m2 < W)
        v_m1 = (w_m1 >= 0) & (w_m1 < W)
        v_0 = w_offs < W
        v_p1 = (w_p1 >= 0) & (w_p1 < W)
        v_p2 = (w_p2 >= 0) & (w_p2 < W)
        m_m2 = v_m2[:, None] & c_mask[None, :]
        m_m1 = v_m1[:, None] & c_mask[None, :]
        m_0 = v_0[:, None] & c_mask[None, :]
        m_p1 = v_p1[:, None] & c_mask[None, :]
        m_p2 = v_p2[:, None] & c_mask[None, :]
        o_m2 = w_m2[:, None] * C + c_offs[None, :]
        o_m1 = w_m1[:, None] * C + c_offs[None, :]
        o_0 = w_offs[:, None] * C + c_offs[None, :]
        o_p1 = w_p1[:, None] * C + c_offs[None, :]
        o_p2 = w_p2[:, None] * C + c_offs[None, :]

        rows_per = tl.cdiv(H, SPLIT_H)
        h_start = pid_sh * rows_per
        h_end = tl.minimum(h_start + rows_per, H)

        x_n = x_ptr + n_off
        dy_n = dy_ptr + n_off
        dx_n = dx_ptr + n_off

        # Rolling h_dw accumulators at column phases L (-1), M (0), R (+1)
        aL_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        aL_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        aM_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        aM_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        aR_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        aR_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        # Rolling dx (conv^T) accumulators
        dx_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        dx_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        # ddw: center-phase dh_dw history (own rows only) + 9 tap partials
        dy_m1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        dy_m2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        dhM_last = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g3 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g4 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g5 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g6 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g7 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g8 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        if h_start < h_end:
            for r in range(h_start - 2, h_end + 3):
                q = r - 1  # dh_dw row produced this iteration
                if q <= h_end:
                    r_ok = (r >= 0) & (r < H)
                    r_off = r * row_s32
                    x_m2 = tl.load(x_n + r_off + o_m2, mask=m_m2 & r_ok, other=0.0).to(tl.float32)
                    x_m1 = tl.load(x_n + r_off + o_m1, mask=m_m1 & r_ok, other=0.0).to(tl.float32)
                    x_0 = tl.load(x_n + r_off + o_0, mask=m_0 & r_ok, other=0.0).to(tl.float32)
                    x_p1 = tl.load(x_n + r_off + o_p1, mask=m_p1 & r_ok, other=0.0).to(tl.float32)
                    x_p2 = tl.load(x_n + r_off + o_p2, mask=m_p2 & r_ok, other=0.0).to(tl.float32)

                    # Same expression trees as upstream (xl, xc, xr) at each phase.
                    bL = w6[None, :] * x_m2 + w7[None, :] * x_m1 + w8[None, :] * x_0
                    mL = w3[None, :] * x_m2 + w4[None, :] * x_m1 + w5[None, :] * x_0
                    tL = w0[None, :] * x_m2 + w1[None, :] * x_m1 + w2[None, :] * x_0
                    bM = w6[None, :] * x_m1 + w7[None, :] * x_0 + w8[None, :] * x_p1
                    mM = w3[None, :] * x_m1 + w4[None, :] * x_0 + w5[None, :] * x_p1
                    tM = w0[None, :] * x_m1 + w1[None, :] * x_0 + w2[None, :] * x_p1
                    bR = w6[None, :] * x_0 + w7[None, :] * x_p1 + w8[None, :] * x_p2
                    mR = w3[None, :] * x_0 + w4[None, :] * x_p1 + w5[None, :] * x_p2
                    tR = w0[None, :] * x_0 + w1[None, :] * x_p1 + w2[None, :] * x_p2

                    if q >= h_start - 1:
                        q_ok = (q >= 0) & (q < H)
                        e_row = q * row_s32
                        dL = _sdw_dhdw_at(aL_prev, bL, dy_n, e_row + o_m1, m_m1, q_ok,
                                          mean_c, rstd_c, gw_c, c1_c, c2_c, HAS_WEIGHT, HDW_ROUND)
                        dM = _sdw_dhdw_at(aM_prev, bM, dy_n, e_row + o_0, m_0, q_ok,
                                          mean_c, rstd_c, gw_c, c1_c, c2_c, HAS_WEIGHT, HDW_ROUND)
                        dR = _sdw_dhdw_at(aR_prev, bR, dy_n, e_row + o_p1, m_p1, q_ok,
                                          mean_c, rstd_c, gw_c, c1_c, c2_c, HAS_WEIGHT, HDW_ROUND)
                        if NEEDS_DX:
                            cb = w2[None, :] * dL + w1[None, :] * dM + w0[None, :] * dR
                            cm = w5[None, :] * dL + w4[None, :] * dM + w3[None, :] * dR
                            ct = w8[None, :] * dL + w7[None, :] * dM + w6[None, :] * dR
                            e_h = q - 1
                            if (e_h >= h_start) & (e_h < h_end):
                                tl.store(dx_n + e_h * row_s32 + o_0, dx_prev + cb, mask=m_0, eviction_policy="evict_first")
                            dx_prev = dx_curr + cm
                            dx_curr = ct
                        dhM_last = dM

                    aL_prev = aL_curr + mL
                    aL_curr = tL
                    aM_prev = aM_curr + mM
                    aM_curr = tM
                    aR_prev = aR_curr + mR
                    aR_curr = tR

                if NEEDS_DDW:
                    r_u = r - 1  # upstream ddw loop index (uses dh_dw(r_u) + x(r_u - 1))
                    if r_u >= h_start:
                        dy_0 = tl.where(r_u < h_end, dhM_last, 0.0)
                        hx = r_u - 1
                        if (hx >= 0) & (hx < H):
                            hx_off = hx * row_s32
                            xl = tl.load(x_n + hx_off + o_m1, mask=m_m1, other=0.0).to(tl.float32)
                            xc = tl.load(x_n + hx_off + o_0, mask=m_0, other=0.0).to(tl.float32)
                            xr = tl.load(x_n + hx_off + o_p1, mask=m_p1, other=0.0).to(tl.float32)
                            g0 += dy_0 * xl
                            g1 += dy_0 * xc
                            g2 += dy_0 * xr
                            g3 += dy_m1 * xl
                            g4 += dy_m1 * xc
                            g5 += dy_m1 * xr
                            g6 += dy_m2 * xl
                            g7 += dy_m2 * xc
                            g8 += dy_m2 * xr
                        dy_m2 = dy_m1
                        dy_m1 = dy_0

        if NEEDS_DDW:
            s_idx = pid_sh * N_W_TILES + pid_w
            p_base = ((n * (SPLIT_H * N_W_TILES) + s_idx.to(tl.int64)) * C64 + c64) * 9
            tl.store(dw_part_ptr + p_base + 0, tl.sum(g0, axis=0), mask=c_mask)
            tl.store(dw_part_ptr + p_base + 1, tl.sum(g1, axis=0), mask=c_mask)
            tl.store(dw_part_ptr + p_base + 2, tl.sum(g2, axis=0), mask=c_mask)
            tl.store(dw_part_ptr + p_base + 3, tl.sum(g3, axis=0), mask=c_mask)
            tl.store(dw_part_ptr + p_base + 4, tl.sum(g4, axis=0), mask=c_mask)
            tl.store(dw_part_ptr + p_base + 5, tl.sum(g5, axis=0), mask=c_mask)
            tl.store(dw_part_ptr + p_base + 6, tl.sum(g6, axis=0), mask=c_mask)
            tl.store(dw_part_ptr + p_base + 7, tl.sum(g7, axis=0), mask=c_mask)
            tl.store(dw_part_ptr + p_base + 8, tl.sum(g8, axis=0), mask=c_mask)


def _record(name: str, compiled: Any) -> None:
    """Keep EVERY compiled specialization (runtime binder may specialize the same named config several ways)."""
    if compiled is not None:
        _COMPILED.setdefault(f"{name}#{id(compiled):x}", compiled)


def get_stem_dw3x3_gn_compiled_kernels() -> dict[str, Any]:
    """Compiled kernel handles (for `n_spills` / `metadata.shared` hardware audits)."""
    return dict(_COMPILED)


# =============================================================================
# 2. torch.library custom ops (exact register_fake, AutocastCUDA, register_autograd)
# =============================================================================


@torch.library.custom_op("gb300_stem_dw::dw3x3_gn_fwd", mutates_args=())
def _sdw_fwd_op(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    out_dtype_code: int,
    out_channels_last: bool,
    impl: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    up = _get_upstream()
    N, C, H, W = x.shape
    G = int(num_groups)
    C_per_G = C // G
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    if N == 0 or H * W == 0:
        return (
            torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt),
            torch.empty((N, G), device=x.device, dtype=torch.float32),
            torch.empty((N, G), device=x.device, dtype=torch.float32),
        )
    x_nhwc = _to_nhwc_contiguous_4d(x)
    dw_w_f32 = dw_w.reshape(C, 9).to(dtype=torch.float32).contiguous()
    y_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=out_dtype)
    mean_out = torch.empty((N, G), device=x.device, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=x.device, dtype=torch.float32)
    if int(impl) != IMPL_EXACT:
        raise ValueError(f"unsupported impl={impl}")

    BLOCK_C, BLOCK_W, n_w_tiles, SPLIT_H, n_warps = _tile_config(C, W, H)
    tot_s = SPLIT_H * n_w_tiles
    SPLIT_PAD = triton.next_power_of_2(tot_s)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_chunk = _choose_l2_chunk(N, H, W, C, x_nhwc.element_size(), 1, x.device)

    part_cnt = torch.empty((n_chunk, tot_s), device=x.device, dtype=torch.float32)
    part_mean = torch.empty((n_chunk, tot_s, C), device=x.device, dtype=torch.float32)
    part_m2 = torch.empty((n_chunk, tot_s, C), device=x.device, dtype=torch.float32)
    has_w = gn_w is not None
    has_b = gn_b is not None
    w_arg = gn_w.contiguous() if has_w else mean_out
    b_arg = gn_b.contiguous() if has_b else mean_out
    rnd = _round_code(out_dtype)
    merge_warps = int(up._choose_merge_warps(SPLIT_PAD, D_PAD))

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        xs = x_nhwc[n0:n1]
        k1 = _sdw_fwd_stats_kernel[(n_w_tiles, SPLIT_H, cn * n_c_tiles)](
            xs, dw_w_f32, part_cnt[:cn], part_mean[:cn], part_m2[:cn],
            H, W, C, N_W_TILES=n_w_tiles, SPLIT_H=SPLIT_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
            num_warps=n_warps, num_stages=int(ROLLING_CFG["NUM_STAGES"]),
        )
        _record(f"fwd_stats_C{BLOCK_C}_W{BLOCK_W}", k1)
        up._nhwc_gn_stats_merge_kernel[(cn, G)](
            part_cnt[:cn], part_mean[:cn], part_m2[:cn], mean_out[n0:n1], rstd_out[n0:n1],
            C, G, C_per_G, float(eps), SPLIT_HW=tot_s, SPLIT_PAD=SPLIT_PAD, D_PAD=D_PAD,
            num_warps=merge_warps,
        )
        k2 = _sdw_fwd_norm_kernel[(n_w_tiles, SPLIT_H, cn * n_c_tiles)](
            xs, dw_w_f32, w_arg, b_arg, mean_out[n0:n1], rstd_out[n0:n1], y_nhwc[n0:n1],
            H, W, C, G, C_per_G, SPLIT_H=SPLIT_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
            HAS_WEIGHT=has_w, HAS_BIAS=has_b, HDW_ROUND=rnd, num_warps=n_warps, num_stages=int(ROLLING_CFG["NUM_STAGES"]),
        )
        _record(f"fwd_norm_C{BLOCK_C}_W{BLOCK_W}_R{rnd}_w{int(has_w)}b{int(has_b)}", k2)

    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        y_out = y_out.contiguous()
    return y_out, mean_out, rstd_out


@_sdw_fwd_op.register_fake
def _(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    out_dtype_code: int,
    out_channels_last: bool,
    impl: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    return (
        torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt),
        torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32),
        torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_stem_dw::dw3x3_gn_bwd", mutates_args=())
def _sdw_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    needs_dx: bool,
    needs_ddw: bool,
    needs_dgnw: bool,
    needs_dgnb: bool,
    dx_channels_last: bool,
    dw_w_channels_last: bool,
    impl: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    up = _get_upstream()
    N, C, H, W = x.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    dx_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dw_fmt = torch.channels_last if dw_w_channels_last else torch.contiguous_format
    if N == 0 or HW == 0:
        dx = (
            torch.zeros((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_fmt)
            if needs_dx
            else torch.empty((0,), device=x.device, dtype=x.dtype)
        )
        ddw = (
            torch.zeros(dw_w.shape, device=dw_w.device, dtype=dw_w.dtype, memory_format=dw_fmt)
            if needs_ddw
            else torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)
        )
        dgnw = torch.zeros_like(gn_w) if (needs_dgnw and gn_w is not None) else torch.empty((0,), device=x.device, dtype=torch.float32)
        dgnb = torch.zeros_like(gn_b) if (needs_dgnb and gn_b is not None) else torch.empty((0,), device=x.device, dtype=torch.float32)
        return dx, ddw, dgnw, dgnb

    x_nhwc = _to_nhwc_contiguous_4d(x)
    dy_nhwc = _to_nhwc_contiguous_4d(dy)
    dw_w_f32 = dw_w.reshape(C, 9).to(dtype=torch.float32).contiguous()
    has_w = gn_w is not None
    has_b = gn_b is not None
    w_arg = gn_w.contiguous() if has_w else mean
    mean_c = mean.contiguous()
    rstd_c = rstd.contiguous()

    if int(impl) != IMPL_EXACT:
        raise ValueError(f"unsupported impl={impl}")

    BLOCK_C, BLOCK_W, n_w_tiles, SPLIT_H, n_warps = _tile_config(C, W, H)
    tot_s = SPLIT_H * n_w_tiles
    SPLIT_PAD = triton.next_power_of_2(tot_s)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_chunk = _choose_l2_chunk(N, H, W, C, max(x_nhwc.element_size(), dy_nhwc.element_size()), 2, x.device)
    # Upstream bwd rounds h_dw / dh_dw through an `x.dtype` scratch buffer.
    rnd = _round_code(x.dtype)
    merge_warps = int(up._choose_merge_warps(SPLIT_PAD, D_PAD))

    part_ds = torch.empty((n_chunk, tot_s, C), device=x.device, dtype=torch.float32)
    part_db = torch.empty((n_chunk, tot_s, C), device=x.device, dtype=torch.float32)
    ds_nc = torch.empty((N, C), device=x.device, dtype=torch.float32)
    db_nc = torch.empty((N, C), device=x.device, dtype=torch.float32)
    c1 = torch.empty((n_chunk, G), device=x.device, dtype=torch.float32)
    c2 = torch.empty((n_chunk, G), device=x.device, dtype=torch.float32)
    dx_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=x.dtype) if needs_dx else None
    dw_part = torch.empty((N, tot_s, C, 9), device=x.device, dtype=torch.float32) if needs_ddw else None

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        xs = x_nhwc[n0:n1]
        dys = dy_nhwc[n0:n1]
        k1 = _sdw_bwd_dsdb_kernel[(n_w_tiles, SPLIT_H, cn * n_c_tiles)](
            dys, xs, dw_w_f32, mean_c[n0:n1], rstd_c[n0:n1], part_ds[:cn], part_db[:cn],
            H, W, C, G, C_per_G, N_W_TILES=n_w_tiles, SPLIT_H=SPLIT_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
            num_warps=n_warps, num_stages=int(ROLLING_CFG["NUM_STAGES"]),
        )
        _record(f"bwd_dsdb_C{BLOCK_C}_W{BLOCK_W}", k1)
        up._nhwc_gn_bwd_reduce_c1c2_kernel[(cn, G)](
            part_ds[:cn], part_db[:cn], w_arg, ds_nc[n0:n1], db_nc[n0:n1], c1[:cn], c2[:cn],
            HW, C, G, C_per_G, HAS_WEIGHT=has_w, SPLIT_HW=tot_s, SPLIT_PAD=SPLIT_PAD, D_PAD=D_PAD,
            num_warps=merge_warps,
        )
        if needs_dx or needs_ddw:
            k2 = _sdw_bwd_dx_ddw_kernel[(n_w_tiles, SPLIT_H, cn * n_c_tiles)](
                dys, xs, dw_w_f32, w_arg, mean_c[n0:n1], rstd_c[n0:n1], c1[:cn], c2[:cn],
                dx_nhwc[n0:n1] if dx_nhwc is not None else xs,
                dw_part[n0:n1] if dw_part is not None else part_ds,
                H, W, C, G, C_per_G, N_W_TILES=n_w_tiles, SPLIT_H=SPLIT_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
                HAS_WEIGHT=has_w, HDW_ROUND=rnd, NEEDS_DX=dx_nhwc is not None, NEEDS_DDW=dw_part is not None,
                num_warps=n_warps, num_stages=int(ROLLING_CFG["NUM_STAGES"]),
                # #1462 [P1]: ptxas self-caps the dx-only BLOCK_C=32 variant at 80 regs and spills 4 B; 128 -> 0/0 B.
                # (NOT for BLOCK_C=64: its dx-only variant needs > 128 regs and spills 26 B under that cap.)
                **({"maxnreg": 128} if (BLOCK_C <= 32 and dw_part is None) else {}),
            )
            _record(
                f"bwd_dx_ddw_C{BLOCK_C}_W{BLOCK_W}_R{rnd}_w{int(has_w)}_dx{int(dx_nhwc is not None)}_ddw{int(dw_part is not None)}",
                k2,
            )

    return _finish_bwd(x, dw_w, gn_w, gn_b, mean_c, ds_nc, db_nc, dx_nhwc, dw_part, needs_dgnw, needs_dgnb, dx_fmt, dw_fmt, dx_channels_last)


def _finish_bwd(x, dw_w, gn_w, gn_b, mean_c, ds_nc, db_nc, dx_nhwc, dw_part, needs_dgnw, needs_dgnb, dx_fmt, dw_fmt, dx_channels_last):  # type: ignore[no-untyped-def]
    """Shared tail: upstream `dwdb` kernel for (dgamma, dbeta) + `dw_part.sum(dim=(0, 1))` for ddw (as upstream)."""
    up = _get_upstream()
    N, C = int(x.shape[0]), int(x.shape[1])
    has_w = gn_w is not None
    has_b = gn_b is not None
    eff_dgnw = bool(needs_dgnw and has_w)
    eff_dgnb = bool(needs_dgnb and has_b)
    if eff_dgnw or eff_dgnb:
        dgnw_out = torch.empty((C,), device=x.device, dtype=gn_w.dtype) if eff_dgnw else torch.empty((0,), device=x.device, dtype=torch.float32)
        dgnb_out = torch.empty((C,), device=x.device, dtype=gn_b.dtype) if eff_dgnb else torch.empty((0,), device=x.device, dtype=torch.float32)
        up._nhwc_gn_bwd_dwdb_kernel[(triton.cdiv(C, 64),)](
            ds_nc, db_nc,
            dgnw_out if eff_dgnw else mean_c,
            dgnb_out if eff_dgnb else mean_c,
            N, C, NEEDS_DW=eff_dgnw, NEEDS_DB=eff_dgnb, BLOCK_C=64, num_warps=2,
        )
    else:
        dgnw_out = torch.empty((0,), device=x.device, dtype=torch.float32)
        dgnb_out = torch.empty((0,), device=x.device, dtype=torch.float32)

    if dw_part is not None:
        ddw_sum = dw_part.sum(dim=(0, 1))
        ddw_out = torch.empty(dw_w.shape, device=dw_w.device, dtype=dw_w.dtype, memory_format=dw_fmt)
        ddw_out.view(C, 9).copy_(ddw_sum)
    else:
        ddw_out = torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)

    if dx_nhwc is not None:
        dx_out = dx_nhwc.permute(0, 3, 1, 2)
        if not dx_channels_last:
            dx_out = dx_out.contiguous()
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)
    return dx_out, ddw_out, dgnw_out, dgnb_out


@_sdw_bwd_op.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    needs_dx: bool,
    needs_ddw: bool,
    needs_dgnw: bool,
    needs_dgnb: bool,
    dx_channels_last: bool,
    dw_w_channels_last: bool,
    impl: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dx_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dw_fmt = torch.channels_last if dw_w_channels_last else torch.contiguous_format
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=dx_fmt) if needs_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    ddw = torch.empty(dw_w.shape, device=dw_w.device, dtype=dw_w.dtype, memory_format=dw_fmt) if needs_ddw else torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)
    dgnw = torch.empty_like(gn_w) if (needs_dgnw and gn_w is not None) else torch.empty((0,), device=x.device, dtype=torch.float32)
    dgnb = torch.empty_like(gn_b) if (needs_dgnb and gn_b is not None) else torch.empty((0,), device=x.device, dtype=torch.float32)
    return dx, ddw, dgnw, dgnb


def _sdw_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, dw_w, gn_w, gn_b, num_groups, _eps, _out_dt, _out_cl, impl = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(x, dw_w, gn_w, gn_b, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.impl = int(impl)
    ctx.dx_cl = _is_strict_channels_last(x)
    ctx.dw_w_cl = _is_strict_channels_last(dw_w)


def _sdw_backward(ctx: Any, dy: torch.Tensor, _dmean: Any, _drstd: Any) -> tuple[Any, ...]:
    x, dw_w, gn_w, gn_b, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_ddw = bool(ctx.needs_input_grad[1])
    needs_dgnw = bool(ctx.needs_input_grad[2] and gn_w is not None)
    needs_dgnb = bool(ctx.needs_input_grad[3] and gn_b is not None)
    dx, ddw, dgnw, dgnb = _sdw_bwd_op(
        dy, x, dw_w, gn_w, gn_b, mean, rstd, ctx.num_groups,
        needs_dx, needs_ddw, needs_dgnw, needs_dgnb, ctx.dx_cl, ctx.dw_w_cl, ctx.impl,
    )
    return (
        dx if needs_dx else None,
        ddw if needs_ddw else None,
        dgnw if needs_dgnw else None,
        dgnb if needs_dgnb else None,
        None,
        None,
        None,
        None,
        None,
    )


_sdw_fwd_op.register_autograd(_sdw_backward, setup_context=_sdw_setup_ctx)

_STEM_DW_AUTOCAST_LIB = torch.library.Library("gb300_stem_dw", "IMPL")


def _sdw_fwd_autocast_cuda(x, dw_w, gn_w, gn_b, num_groups, eps, out_dtype_code, out_channels_last, impl):  # type: ignore[no-untyped-def]
    with torch.amp.autocast("cuda", enabled=False):
        return _sdw_fwd_op(x, dw_w, gn_w, gn_b, num_groups, eps, out_dtype_code, out_channels_last, impl)


def _sdw_bwd_autocast_cuda(  # type: ignore[no-untyped-def]
    dy, x, dw_w, gn_w, gn_b, mean, rstd, num_groups, needs_dx, needs_ddw, needs_dgnw, needs_dgnb, dx_cl, dw_cl, impl
):
    with torch.amp.autocast("cuda", enabled=False):
        return _sdw_bwd_op(
            dy, x, dw_w, gn_w, gn_b, mean, rstd, num_groups, needs_dx, needs_ddw, needs_dgnw, needs_dgnb, dx_cl, dw_cl, impl
        )


_STEM_DW_AUTOCAST_LIB.impl("dw3x3_gn_fwd", _sdw_fwd_autocast_cuda, "AutocastCUDA")
_STEM_DW_AUTOCAST_LIB.impl("dw3x3_gn_bwd", _sdw_bwd_autocast_cuda, "AutocastCUDA")


# =============================================================================
# 3. Public API + exact reference
# =============================================================================


def dw3x3_gn_reference(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact FP32 (or FP64) reference `group_norm(conv2d_dw3x3(x))` (== upstream `_fallback_dw3x3_gn`)."""
    C = int(x.shape[1])
    out_dtype = _resolve_out_dtype(x)
    comp = torch.float64 if x.dtype == torch.float64 else torch.float32
    h_dw = F.conv2d(x.to(comp), dw_w.to(comp), bias=None, stride=1, padding=1, groups=C)
    w_f = gn_w.to(comp) if gn_w is not None else None
    b_f = gn_b.to(comp) if gn_b is not None else None
    y = F.group_norm(h_dw, int(num_groups), w_f, b_f, float(eps)).to(dtype=out_dtype)
    if _is_strict_channels_last(x):
        y = y.to(memory_format=torch.channels_last)
    return y


def can_use_stem_dw3x3_gn(x: torch.Tensor, dw_w: torch.Tensor, num_groups: int) -> bool:
    C = int(x.shape[1]) if x.ndim == 4 else -1
    return bool(
        _HAS_TRITON
        and _get_upstream() is not None
        and x.ndim == 4
        and x.is_cuda
        and dw_w.is_cuda
        and tuple(dw_w.shape) == (C, 1, 3, 3)
        and x.dtype in _DTYPE_TO_CODE
        and _resolve_out_dtype(x) in _DTYPE_TO_CODE
        and int(num_groups) > 0
        and C % int(num_groups) == 0
    )


def stem_dw3x3_gn(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    exact_upstream: bool = True,
) -> torch.Tensor:
    """Drop-in for upstream `fused_dw3x3_gn`: BIT-IDENTICAL outputs + all grads on CUDA (zero h_dw / dh_dw HBM,
    ~20% lower peak memory); exact FP32 reference on CPU / unsupported inputs. `exact_upstream` must be True.
    """
    if x.ndim != 4 or dw_w.ndim != 4:
        raise ValueError(f"Expected 4D x and dw_w, got {tuple(x.shape)} and {tuple(dw_w.shape)}")
    C = int(x.shape[1])
    if int(num_groups) <= 0 or C % int(num_groups) != 0:
        raise ValueError(f"C={C} not divisible by num_groups={num_groups} (must be a positive divisor)")
    if not exact_upstream:
        raise ValueError("only the bit-exact implementation is provided (exact_upstream=True)")
    if not can_use_stem_dw3x3_gn(x, dw_w, num_groups):
        return dw3x3_gn_reference(x, dw_w, gn_w, gn_b, num_groups=num_groups, eps=eps)
    out_dtype = _resolve_out_dtype(x)
    y, _m, _r = _sdw_fwd_op(
        x, dw_w, gn_w, gn_b, int(num_groups), float(eps), _DTYPE_TO_CODE[out_dtype], _is_strict_channels_last(x),
        IMPL_EXACT,
    )
    return y


# =============================================================================
# 4. Drop-in `ConvNeXtBlock2D` patcher (mirrors upstream forward, swaps ONLY the dw3x3+GN op)
# =============================================================================


# Shape-aware dispatch between the two UPSTREAM `ConvNeXtBlock2D` dw3x3+GN code paths (both lossless by
# construction): `D3` = upstream `fused_dw3x3_gn` (rolling-row Triton), `CUDNN` = upstream's own non-D3 branch
# (`self.dwconv(x)` cuDNN depthwise conv + `fused_groupnorm`). Full `ConvNeXtBlock2D` fwd+bwd on GB300 (bf16
# NHWC), summed GPU-kernel ms per call (torch.profiler), upstream D3 -> cuDNN branch
# (/home/catid/gb300_runs/stem_dw3x3/bench_v5_gputime.json):
#   N=32: C64@256^2 3.074->2.515 | C128@128^2 1.730->1.486 | C192@64^2 0.875->0.700 | C256@64^2 1.011->0.857 |
#         C256@32^2 0.321->0.278
#   N=64: C64@256^2 6.089->4.880 | C128@128^2 3.310->2.782 | C192@64^2 1.704->1.303 | C256@64^2 1.937->1.590 |
#         C256@32^2 0.570->0.476
# cuDNN wins at every walnut shape on GPU time, which is what counts in GPU-bound 512^2 training (<2% idle per
# b300_power_utilization_profile.md). The v1 threshold (40M elements) came from isolated wall-time benches where
# small shapes are host-launch-bound (D3 issues fewer launches); for launch-bound configs (e.g. 256^2 mbs=4)
# set `DISPATCH_CFG["CUDNN_MIN_ELEMS"] = 40 * 1024 * 1024` to restore it.
DISPATCH_CFG: dict[str, int] = {"CUDNN_MIN_ELEMS": 0, "CUDNN_MAX_C": 1024}
MODE_AUTO = "auto"
MODE_D3 = "d3"
MODE_CUDNN = "cudnn"
MODE_EXACT = "exact"


def choose_dw3x3_gn_mode(x: torch.Tensor) -> str:
    N, C, H, W = (int(v) for v in x.shape)
    if C <= int(DISPATCH_CFG["CUDNN_MAX_C"]) and N * C * H * W >= int(DISPATCH_CFG["CUDNN_MIN_ELEMS"]):
        return MODE_CUDNN
    return MODE_D3


def _stem_dw_convnext_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    """Upstream `ConvNeXtBlock2D.forward` (bb0530a/b6a1e0c) with a shape-aware dw3x3+GN backend.

    `auto` (default) picks per call between upstream `fused_dw3x3_gn` (D3) and upstream's own cuDNN-dwconv +
    `fused_groupnorm` branch; `exact` selects this module's bit-exact recompute-fused kernels.
    """
    from second_opt.vos.models import _get_fused_gn

    fgn = _get_fused_gn() if getattr(self, "_use_fused_gn_gelu", True) else None
    if not (
        fgn is not None
        and hasattr(fgn, "fused_dw3x3_gn")
        and x.is_cuda
        and isinstance(self.norm, nn.GroupNorm)
        and self.dwconv.kernel_size == (3, 3)
        and self.dwconv.stride == (1, 1)
        and self.dwconv.padding == (1, 1)
        and self.dwconv.groups == self.dwconv.in_channels
        and self.dwconv.bias is None
        and not self.dwconv._forward_hooks
        and not self.norm._forward_hooks
        and can_use_stem_dw3x3_gn(x, self.dwconv.weight, self.norm.num_groups)
    ):
        return type(self).forward(self, x)
    mode = getattr(self, "_stem_dw3x3_gn_mode", MODE_AUTO)
    if mode == MODE_AUTO:
        mode = choose_dw3x3_gn_mode(x)
    if mode == MODE_CUDNN:
        h = fgn.fused_groupnorm(
            self.dwconv(x), self.norm.weight, self.norm.bias, num_groups=self.norm.num_groups, eps=self.norm.eps
        )
    elif mode == MODE_D3:
        h = fgn.fused_dw3x3_gn(
            x, self.dwconv.weight, self.norm.weight, self.norm.bias, num_groups=self.norm.num_groups, eps=self.norm.eps
        )
    else:
        h = stem_dw3x3_gn(
            x,
            self.dwconv.weight,
            self.norm.weight,
            self.norm.bias,
            num_groups=self.norm.num_groups,
            eps=self.norm.eps,
        )
    if (
        getattr(self, "_use_fused_convnext_pw", True)
        and hasattr(fgn, "fused_convnext_pw_mlp_resid")
        and h.is_cuda
        and isinstance(self.act, nn.GELU)
        and self.pw1.bias is None
        and self.pw2.bias is None
        and not self.pw1._forward_hooks
        and not self.pw2._forward_hooks
    ):
        return fgn.fused_convnext_pw_mlp_resid(
            h, x, self.pw1.weight, self.pw2.weight, gelu_approximate=getattr(self.act, "approximate", "none")
        )
    h = self.pw2(self.act(self.pw1(h)))
    return x + h


@dataclass
class StemDW3x3GNPatchReport:
    patched_convnext: int = 0
    skipped_already_patched: int = 0
    skipped_foreign_forward: int = 0


def _unwrap_orig(mod: nn.Module) -> nn.Module:
    while hasattr(mod, "_orig_mod"):
        mod = mod._orig_mod
    return mod


def patch_stem_dw3x3_gn(
    model: nn.Module, *, override_foreign: bool = False, mode: str = MODE_AUTO
) -> StemDW3x3GNPatchReport:
    """Install the shape-aware dw3x3+GN backend on every `ConvNeXtBlock2D` (idempotent; re-calls update `mode`).

    Modules whose `forward` was already replaced by another lab shim (e.g. Gen 9 `_g9_convnext_s2_forward`) are
    left alone unless `override_foreign=True` (the foreign forward is saved and restored by `unpatch_stem_dw3x3_gn`).
    """
    from second_opt.vos.models import ConvNeXtBlock2D

    if mode not in (MODE_AUTO, MODE_D3, MODE_CUDNN, MODE_EXACT):  # validate BEFORE mutating anything (#1462 [P2])
        raise ValueError(f"unknown mode {mode!r}")
    _get_upstream()
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod
    rep = StemDW3x3GNPatchReport()
    seen: set[int] = set()
    for mod in raw.modules():
        orig = _unwrap_orig(mod)
        if id(orig) in seen or not isinstance(orig, ConvNeXtBlock2D):
            continue
        seen.add(id(orig))
        if getattr(orig, "_stem_dw3x3_gn_patched", False) and _is_our_forward(orig.__dict__.get("forward")):
            orig._stem_dw3x3_gn_mode = mode  # type: ignore[attr-defined]
            rep.skipped_already_patched += 1
            continue
        if "forward" in orig.__dict__ and not override_foreign:
            rep.skipped_foreign_forward += 1
            continue
        orig._stem_dw3x3_gn_prev_forward = orig.__dict__.get("forward")  # type: ignore[attr-defined]
        orig._stem_dw3x3_gn_mode = mode  # type: ignore[attr-defined]
        orig._stem_dw3x3_gn_patched = True  # type: ignore[attr-defined]
        orig.forward = types.MethodType(_stem_dw_convnext_forward, orig)  # type: ignore[method-assign]
        rep.patched_convnext += 1
    return rep


def _is_our_forward(obj: Any) -> bool:
    return isinstance(obj, types.MethodType) and obj.__func__ is _stem_dw_convnext_forward


def _reaches_our_forward(obj: Any, depth: int = 0) -> bool:
    if obj is None or depth > 6:
        return False
    if obj is _stem_dw_convnext_forward or _is_our_forward(obj):
        return True
    for nxt in (getattr(obj, "__wrapped__", None), getattr(obj, "__func__", None)):
        if nxt is not None and nxt is not obj and _reaches_our_forward(nxt, depth + 1):
            return True
    for cell in getattr(obj, "__closure__", None) or ():
        try:
            if _reaches_our_forward(cell.cell_contents, depth + 1):
                return True
        except ValueError:
            continue
    return False


_STEM_META = ("_stem_dw3x3_gn_prev_forward", "_stem_dw3x3_gn_patched", "_stem_dw3x3_gn_mode")


def unpatch_stem_dw3x3_gn(model: nn.Module) -> int:
    """Restore the previous `forward` of every patched `ConvNeXtBlock2D` (identity-checked, #1462 [P1]).

    - Our forward is installed: restore the saved previous forward (or drop the override).
    - A later patch still CHAINS to our forward (e.g. Gen 9 saved it as `_orig_g9_convnext_forward`): raise
      `RuntimeError` before mutating anything (unpatch the outer patch first).
    - A later non-chaining patch replaced ours: leave it untouched and drop only our bookkeeping.
    Returns the number of forwards actually restored.
    """
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod
    targets: list[nn.Module] = []
    seen: set[int] = set()
    for mod in raw.modules():
        orig = _unwrap_orig(mod)
        if id(orig) in seen or not getattr(orig, "_stem_dw3x3_gn_patched", False):
            continue
        seen.add(id(orig))
        targets.append(orig)
    for orig in targets:  # validate first: never leave a half-unpatched model
        cur = orig.__dict__.get("forward")
        holders = [k for k, v in orig.__dict__.items() if k not in ("forward",) + _STEM_META and _reaches_our_forward(v)]
        if holders or (cur is not None and not _is_our_forward(cur) and _reaches_our_forward(cur)):
            raise RuntimeError(
                f"unpatch_stem_dw3x3_gn: {type(orig).__name__} has an outer patch chaining to the stem dw3x3 shim "
                f"({holders or ['forward']}); unpatch the outer patch first"
            )
    n = 0
    for orig in targets:
        cur = orig.__dict__.get("forward")
        if _is_our_forward(cur):
            prev = orig.__dict__.get("_stem_dw3x3_gn_prev_forward")
            if prev is None:
                orig.__dict__.pop("forward", None)
            else:
                orig.forward = prev  # type: ignore[method-assign]
            n += 1
        for k in _STEM_META:
            orig.__dict__.pop(k, None)
    return n


__all__ = [
    "StemDW3x3GNPatchReport",
    "can_use_stem_dw3x3_gn",
    "dw3x3_gn_reference",
    "get_stem_dw3x3_gn_compiled_kernels",
    "patch_stem_dw3x3_gn",
    "stem_dw3x3_gn",
    "unpatch_stem_dw3x3_gn",
]
