"""Walnut CUPTI Priority 2: Stem/Decoder `ConvNeXtBlock2D` DW3x3 + GroupNorm (sm_103, Triton 3.9).

Covers every `ConvNeXtBlock2D` in the walnut stem/decoder at 512^2 (`stem.s2_blk` / `decoder.fuse_s2.1` C=64 @
256^2, `stem.s4_blk` / `decoder.fuse_s4.1` / `iter_corr.iter_fb_s4.1` C=128 @ 128^2, `corr_enc.1` C=192 @ 64^2,
`decoder.up16_8.1` / `tap_fuse.1` C=256 @ 64^2 / 32^2).

1. **`patch_stem_dw3x3_gn(model)` (default `mode="auto"`, the shipping path).** Per call, picks between the two
   UPSTREAM `ConvNeXtBlock2D` dw3x3+GN code paths, so there is zero accuracy drift by construction:
     - `d3`:    upstream `fused_dw3x3_gn` (Gen 9 Lever D3 rolling-row Triton chain);
     - `cudnn`: upstream's own non-D3 branch `fused_groupnorm(self.dwconv(x))` (cuDNN depthwise conv).
   `cudnn` is chosen at >= `DISPATCH_CFG["CUDNN_MIN_ELEMS"]` elements (default 0 = always, for C <= `CUDNN_MAX_C`).
   For wide blocks (`C > DISPATCH_CFG["PW_TRITON_MAX_C"] = 64`: `C=128/192/256`, where persistent Triton PW-MLP
   exceeds the 99 KiB SMEM cap and upstream falls back to cuDNN `1x1` conv + standalone `GELU` + `add`), `auto` /
   `cudnn` also route `y = x + pw2(GELU(pw1(h)))` through `stem_pw_mlp_resid_wide` (`gb300_stem_dw::pw_mlp_resid_wide_*`,
   zero-copy NHWC `F.linear` + `F.gelu` + `beta=1` `torch.addmm` on `nvjet_sm103` Tensor Cores: -0.31 / -0.61 ms/step
   isolated PW-MLP and 12.890 -> 10.633 -> 10.445 ms @ mbs=4 / 25.099 -> 20.242 -> 19.943 ms @ mbs=8 full-block GPU
   time under `regional_compile`, composing in any patch order with `convnext_pw_mlp_resid_sm103` on `C <= 64`).
   Existing non-class forwards (e.g. the Gen 9 `_g9_convnext_s2_forward`, faster still on C=64) are left untouched
   unless `override_foreign=True`.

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
            torch.empty((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_fmt).zero_()
            if needs_dx
            else torch.empty((0,), device=x.device, dtype=x.dtype)
        )
        ddw = (
            torch.empty(dw_w.shape, device=dw_w.device, dtype=dw_w.dtype, memory_format=dw_fmt).zero_()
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
    ctx.mark_non_differentiable(mean, rstd)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, dw_w, gn_w, gn_b, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.impl = int(impl)
    ctx.dx_cl = _is_strict_channels_last(x)
    ctx.dw_w_cl = _is_strict_channels_last(dw_w)


def _sdw_backward(ctx: Any, dy: torch.Tensor | None, _dmean: Any, _drstd: Any) -> tuple[Any, ...]:
    if dy is None:
        return (None, None, None, None, None, None, None, None, None)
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


def _sdw_fwd_autocast_cpu(x, dw_w, gn_w, gn_b, num_groups, eps, out_dtype_code, out_channels_last, impl):  # type: ignore[no-untyped-def]
    with torch.amp.autocast("cpu", enabled=False):
        return _sdw_fwd_op(x, dw_w, gn_w, gn_b, num_groups, eps, out_dtype_code, out_channels_last, impl)


def _sdw_bwd_autocast_cpu(  # type: ignore[no-untyped-def]
    dy, x, dw_w, gn_w, gn_b, mean, rstd, num_groups, needs_dx, needs_ddw, needs_dgnw, needs_dgnb, dx_cl, dw_cl, impl
):
    with torch.amp.autocast("cpu", enabled=False):
        return _sdw_bwd_op(
            dy, x, dw_w, gn_w, gn_b, mean, rstd, num_groups, needs_dx, needs_ddw, needs_dgnw, needs_dgnb, dx_cl, dw_cl, impl
        )


_STEM_DW_AUTOCAST_LIB.impl("dw3x3_gn_fwd", _sdw_fwd_autocast_cuda, "AutocastCUDA")
_STEM_DW_AUTOCAST_LIB.impl("dw3x3_gn_bwd", _sdw_bwd_autocast_cuda, "AutocastCUDA")
_STEM_DW_AUTOCAST_LIB.impl("dw3x3_gn_fwd", _sdw_fwd_autocast_cpu, "AutocastCPU")
_STEM_DW_AUTOCAST_LIB.impl("dw3x3_gn_bwd", _sdw_bwd_autocast_cpu, "AutocastCPU")


# =============================================================================
# 2b. Zero-copy NHWC `F.linear + F.gelu + beta=1 torch.addmm` op for wide ConvNeXt PW-MLP (`C > 64`)
# =============================================================================
# For `C > 64` (`C in {128, 192, 256}`, `M_mid = 2*C`), persistent Triton PW-MLP exceeds the 99 KiB SMEM cap and
# upstream `fused_convnext_pw_mlp_resid` falls back to `xc + F.conv2d(F.gelu(F.conv2d(hc, w1c)), w2c)`. Even under
# `regional_compile` (`mode="default"`), Inductor keeps cuDNN `conv2d_c1_k1_nhwc` / `wgrad2d_c1_k1_nhwc` + standalone
# `gelu` + standalone `add` (3.506 ms @ mbs=4, 6.714 ms @ mbs=8 across the 6 `C>=128` blocks on GB300; tracing plain
# `torch.addmm` also decomposes `beta=1` back into `mm + triton_poi_fused_add`). Wrapping the zero-copy NHWC 2D view
# `y2 = torch.addmm(x2, F.gelu(F.linear(h2, w1_2d)), w2_2d.T)` in an opaque `gb300_stem_dw` custom op preserves
# `fullgraph=True` compile while executing `nvjet_sm103` Tensor-Core GEMMs with `beta=1` residual epilogue (zero fwd
# or bwd residual-add kernel -> 3.192 ms @ mbs=4, 6.106 ms @ mbs=8; /home/catid/gb300_runs/gn_gelu_scout/scout.log).

_PW_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.float64: 3,
}
_PW_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _PW_DTYPE_TO_CODE.items()}
_PW_GELU_EXACT: int = 1
_PW_GELU_TANH: int = 2


def _pw_gelu_mode(approximate: str | None) -> int:
    s = "none" if approximate is None else str(approximate).lower().strip()
    if s in ("none", "exact"):
        return _PW_GELU_EXACT
    if s == "tanh":
        return _PW_GELU_TANH
    raise ValueError(f"Unsupported GELU approximate mode: {approximate!r}")


def _nhwc_4d_to_2d(t: torch.Tensor) -> torch.Tensor:
    p = t.permute(0, 2, 3, 1)
    return p.reshape(-1, int(t.shape[1])) if p.is_contiguous() else p.contiguous().view(-1, int(t.shape[1]))


def _weight_1x1_to_2d(w: torch.Tensor) -> torch.Tensor:
    o_c, i_c = int(w.shape[0]), int(w.shape[1])
    p = w.permute(0, 2, 3, 1)
    return p.reshape(o_c, i_c) if p.is_contiguous() else p.contiguous().view(o_c, i_c)


def _2d_to_4d_out(t2d: torch.Tensor, N: int, C: int, H: int, W: int, channels_last: bool) -> torch.Tensor:
    mf = torch.channels_last if channels_last else torch.contiguous_format
    if N == 0 or H == 0 or W == 0:
        return torch.empty((N, C, H, W), device=t2d.device, dtype=t2d.dtype, memory_format=mf)
    v = t2d.view(N, H, W, C).permute(0, 3, 1, 2)
    if channels_last:
        return v
    v = v.contiguous()
    canon = (C * H * W, H * W, W, 1)
    return v if v.stride() == canon else v.as_strided((N, C, H, W), canon)


def _2d_to_1x1_out(w2d: torch.Tensor, o_c: int, i_c: int, channels_last: bool) -> torch.Tensor:
    return w2d.view(o_c, 1, 1, i_c).permute(0, 3, 1, 2) if channels_last else w2d.view(o_c, i_c, 1, 1)


def _mm_wgrad(lhs_t: torch.Tensor, rhs: torch.Tensor, target_dt: torch.dtype) -> torch.Tensor:
    if (
        lhs_t.is_cuda
        and lhs_t.dtype in (torch.bfloat16, torch.float16)
        and target_dt == torch.float32
        and (lhs_t.shape[0] % 8 == 0)
        and (rhs.shape[1] % 8 == 0)
    ):
        return torch.mm(lhs_t, rhs, out_dtype=torch.float32)
    out = torch.mm(lhs_t, rhs)
    return out if out.dtype == target_dt else out.to(dtype=target_dt)


def _validate_pw_wide_shapes(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> tuple[Any, Any, Any, Any, Any]:
    if h.ndim != 4 or x.ndim != 4 or h.shape != x.shape:
        raise ValueError(f"Expected matching 4D (N, C, H, W) h and x, got {tuple(h.shape)} and {tuple(x.shape)}")
    if w1.ndim != 4 or w2.ndim != 4 or w1.shape[2:] != (1, 1) or w2.shape[2:] != (1, 1):
        raise ValueError(f"Expected 1x1 conv weights [M_mid, C, 1, 1] and [C, M_mid, 1, 1], got {tuple(w1.shape)} and {tuple(w2.shape)}")
    N, C, H, W = h.shape
    MID = w1.shape[0]
    if C <= 0 or MID <= 0 or w1.shape[1] != C or w2.shape[0] != C or w2.shape[1] != MID:
        raise ValueError(f"Channel mismatch: C={C}, w1={tuple(w1.shape)}, w2={tuple(w2.shape)}")
    if not (h.device == x.device == w1.device == w2.device):
        raise ValueError(f"Device mismatch across h={h.device}, x={x.device}, w1={w1.device}, w2={w2.device}")
    if not (h.dtype in _PW_DTYPE_TO_CODE and x.dtype in _PW_DTYPE_TO_CODE and w1.dtype in _PW_DTYPE_TO_CODE and w2.dtype in _PW_DTYPE_TO_CODE):
        raise ValueError(f"Expected float16/bfloat16/float32/float64 tensors, got {h.dtype}, {x.dtype}, {w1.dtype}, {w2.dtype}")
    return N, C, H, W, MID


def _validate_pw_op_args(tensors: tuple[torch.Tensor, ...], gelu_mode: int, *dtype_codes: int) -> tuple[torch.dtype, ...]:
    for t in tensors:
        if t.dtype not in _PW_DTYPE_TO_CODE:
            raise ValueError(f"Unsupported tensor dtype {t.dtype}")
    if int(gelu_mode) not in (_PW_GELU_EXACT, _PW_GELU_TANH):
        raise ValueError(f"Invalid gelu_mode={gelu_mode}")
    out: list[torch.dtype] = []
    for c in dtype_codes:
        ic = int(c)
        if ic not in _PW_CODE_TO_DTYPE:
            raise ValueError(f"Invalid dtype_code={c}")
        out.append(_PW_CODE_TO_DTYPE[ic])
    return tuple(out)


@torch.library.custom_op("gb300_stem_dw::pw_mlp_resid_wide_fwd", mutates_args=())
def _pw_wide_fwd_op(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
    comp_dtype_code: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W, MID = _validate_pw_wide_shapes(h, x, w1, w2)
    eff_comp_code = int(out_dtype_code) if int(comp_dtype_code) == -1 else int(comp_dtype_code)
    out_dt, comp_dt = _validate_pw_op_args((h, x, w1, w2), gelu_mode, out_dtype_code, eff_comp_code)
    M = N * H * W
    if M == 0:
        mf = torch.channels_last if out_channels_last else torch.contiguous_format
        return (
            torch.empty((N, C, H, W), device=h.device, dtype=out_dt, memory_format=mf),
            torch.empty((0, MID), device=h.device, dtype=comp_dt),
            torch.empty((0, MID), device=h.device, dtype=comp_dt),
        )
    hc = h if h.dtype == comp_dt else h.to(dtype=comp_dt)
    w1c = w1 if w1.dtype == comp_dt else w1.to(dtype=comp_dt)
    w2c = w2 if w2.dtype == comp_dt else w2.to(dtype=comp_dt)
    approx = "tanh" if int(gelu_mode) == _PW_GELU_TANH else "none"
    if hc.is_cuda:
        with torch.cuda.device(hc.device):
            z2 = F.linear(_nhwc_4d_to_2d(hc), _weight_1x1_to_2d(w1c))
            a2 = F.gelu(z2, approximate=approx)
            if comp_dt == out_dt:
                xc = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
                y2 = torch.addmm(_nhwc_4d_to_2d(xc), a2, _weight_1x1_to_2d(w2c).t())
            else:
                xr = x if x.dtype == out_dt else x.to(dtype=out_dt)
                y2 = _nhwc_4d_to_2d(xr) + F.linear(a2, _weight_1x1_to_2d(w2c)).to(dtype=out_dt)
    else:
        z2 = F.linear(_nhwc_4d_to_2d(hc), _weight_1x1_to_2d(w1c))
        a2 = F.gelu(z2, approximate=approx)
        if comp_dt == out_dt:
            xc = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
            y2 = torch.addmm(_nhwc_4d_to_2d(xc), a2, _weight_1x1_to_2d(w2c).t())
        else:
            xr = x if x.dtype == out_dt else x.to(dtype=out_dt)
            y2 = _nhwc_4d_to_2d(xr) + F.linear(a2, _weight_1x1_to_2d(w2c)).to(dtype=out_dt)
    return _2d_to_4d_out(y2, N, C, H, W, bool(out_channels_last)), z2, a2


@_pw_wide_fwd_op.register_fake
def _(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
    comp_dtype_code: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W, MID = _validate_pw_wide_shapes(h, x, w1, w2)
    eff_comp_code = int(out_dtype_code) if int(comp_dtype_code) == -1 else int(comp_dtype_code)
    out_dt, comp_dt = _validate_pw_op_args((h, x, w1, w2), gelu_mode, out_dtype_code, eff_comp_code)
    mf = torch.channels_last if out_channels_last else torch.contiguous_format
    M = N * H * W
    return (
        torch.empty((N, C, H, W), device=h.device, dtype=out_dt, memory_format=mf),
        torch.empty((M, MID), device=h.device, dtype=comp_dt),
        torch.empty((M, MID), device=h.device, dtype=comp_dt),
    )


@torch.library.custom_op("gb300_stem_dw::pw_mlp_resid_wide_bwd", mutates_args=())
def _pw_wide_bwd_op(
    dy: torch.Tensor,
    h: torch.Tensor,
    z2: torch.Tensor,
    a2: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    needs_dh: bool,
    needs_dw1: bool,
    needs_dw2: bool,
    dh_dtype_code: int,
    w1_dtype_code: int,
    w2_dtype_code: int,
    dh_channels_last: bool,
    w1_channels_last: bool,
    w2_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W, MID = _validate_pw_wide_shapes(h, dy, w1, w2)
    M = N * H * W
    if z2.ndim != 2 or a2.ndim != 2 or z2.shape != (M, MID) or a2.shape != (M, MID):
        raise ValueError(f"Expected z2, a2 of shape {(M, MID)}, got {tuple(z2.shape)}, {tuple(a2.shape)}")
    if z2.device != dy.device or a2.device != dy.device:
        raise ValueError("Device mismatch on saved z2/a2")
    comp_dt, dh_dt, w1_dt, w2_dt = _validate_pw_op_args(
        (dy, h, z2, a2, w1, w2), gelu_mode, comp_dtype_code, dh_dtype_code, w1_dtype_code, w2_dtype_code
    )
    dh_mf = torch.channels_last if dh_channels_last else torch.contiguous_format
    w1_mf = torch.channels_last if w1_channels_last else torch.contiguous_format
    w2_mf = torch.channels_last if w2_channels_last else torch.contiguous_format
    if M == 0:
        dh0 = torch.empty((N, C, H, W), device=dy.device, dtype=dh_dt, memory_format=dh_mf).zero_() if needs_dh else torch.empty((0,), device=dy.device, dtype=dh_dt)
        dw1_0 = torch.empty((MID, C, 1, 1), device=dy.device, dtype=w1_dt, memory_format=w1_mf).zero_() if needs_dw1 else torch.empty((0,), device=dy.device, dtype=w1_dt)
        dw2_0 = torch.empty((C, MID, 1, 1), device=dy.device, dtype=w2_dt, memory_format=w2_mf).zero_() if needs_dw2 else torch.empty((0,), device=dy.device, dtype=w2_dt)
        return dh0, dw1_0, dw2_0

    approx = "tanh" if int(gelu_mode) == _PW_GELU_TANH else "none"
    ctx_mgr = torch.cuda.device(dy.device) if dy.is_cuda else contextlib_null()
    with ctx_mgr:
        dyc = dy if dy.dtype == comp_dt else dy.to(dtype=comp_dt)
        dy2 = _nhwc_4d_to_2d(dyc)
        if needs_dw2:
            a2c = a2 if a2.dtype == comp_dt else a2.to(dtype=comp_dt)
            dw2 = _2d_to_1x1_out(_mm_wgrad(dy2.t(), a2c, w2_dt), C, MID, bool(w2_channels_last))
        else:
            dw2 = torch.empty((0,), device=dy.device, dtype=w2_dt)
        if needs_dh or needs_dw1:
            w2c = w2 if w2.dtype == comp_dt else w2.to(dtype=comp_dt)
            da2 = torch.mm(dy2, _weight_1x1_to_2d(w2c))
            z2c = z2 if z2.dtype == comp_dt else z2.to(dtype=comp_dt)
            dz2 = torch.ops.aten.gelu_backward(da2, z2c, approximate=approx)
            if needs_dw1:
                hc = h if h.dtype == comp_dt else h.to(dtype=comp_dt)
                dw1 = _2d_to_1x1_out(_mm_wgrad(dz2.t(), _nhwc_4d_to_2d(hc), w1_dt), MID, C, bool(w1_channels_last))
            else:
                dw1 = torch.empty((0,), device=dy.device, dtype=w1_dt)
            if needs_dh:
                w1c = w1 if w1.dtype == comp_dt else w1.to(dtype=comp_dt)
                dh2 = torch.mm(dz2, _weight_1x1_to_2d(w1c))
                if dh2.dtype != dh_dt:
                    dh2 = dh2.to(dtype=dh_dt)
                dh = _2d_to_4d_out(dh2, N, C, H, W, bool(dh_channels_last))
            else:
                dh = torch.empty((0,), device=dy.device, dtype=dh_dt)
        else:
            dh = torch.empty((0,), device=dy.device, dtype=dh_dt)
            dw1 = torch.empty((0,), device=dy.device, dtype=w1_dt)
    return dh, dw1, dw2


@_pw_wide_bwd_op.register_fake
def _(
    dy: torch.Tensor,
    h: torch.Tensor,
    z2: torch.Tensor,
    a2: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    needs_dh: bool,
    needs_dw1: bool,
    needs_dw2: bool,
    dh_dtype_code: int,
    w1_dtype_code: int,
    w2_dtype_code: int,
    dh_channels_last: bool,
    w1_channels_last: bool,
    w2_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W, MID = _validate_pw_wide_shapes(h, dy, w1, w2)
    M = N * H * W
    if z2.ndim != 2 or a2.ndim != 2 or z2.shape != (M, MID) or a2.shape != (M, MID):
        raise ValueError(f"Expected z2, a2 of shape {(M, MID)}, got {tuple(z2.shape)}, {tuple(a2.shape)}")
    if z2.device != dy.device or a2.device != dy.device:
        raise ValueError("Device mismatch on saved z2/a2")
    _, dh_dt, w1_dt, w2_dt = _validate_pw_op_args(
        (dy, h, z2, a2, w1, w2), gelu_mode, comp_dtype_code, dh_dtype_code, w1_dtype_code, w2_dtype_code
    )
    dh_mf = torch.channels_last if dh_channels_last else torch.contiguous_format
    w1_mf = torch.channels_last if w1_channels_last else torch.contiguous_format
    w2_mf = torch.channels_last if w2_channels_last else torch.contiguous_format
    dh = torch.empty((N, C, H, W), device=dy.device, dtype=dh_dt, memory_format=dh_mf) if needs_dh else torch.empty((0,), device=dy.device, dtype=dh_dt)
    dw1 = torch.empty((MID, C, 1, 1), device=dy.device, dtype=w1_dt, memory_format=w1_mf) if needs_dw1 else torch.empty((0,), device=dy.device, dtype=w1_dt)
    dw2 = torch.empty((C, MID, 1, 1), device=dy.device, dtype=w2_dt, memory_format=w2_mf) if needs_dw2 else torch.empty((0,), device=dy.device, dtype=w2_dt)
    return dh, dw1, dw2


class _NullCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: Any) -> None:
        return None


_NULL_CTX = _NullCtx()


def contextlib_null() -> _NullCtx:
    return _NULL_CTX


def _pw_wide_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    h, x, w1, w2, gelu_mode, out_dtype_code, _out_cl, comp_dtype_code = inputs
    _y, z2, a2 = output
    ctx.mark_non_differentiable(z2, a2)
    ctx.set_materialize_grads(False)
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
        ctx.save_for_backward(h, z2, a2, w1, w2)
    ctx.gelu_mode = int(gelu_mode)
    ctx.comp_dtype_code = int(out_dtype_code) if int(comp_dtype_code) == -1 else int(comp_dtype_code)
    ctx.dh_dtype_code = _PW_DTYPE_TO_CODE[h.dtype]
    ctx.w1_dtype_code = _PW_DTYPE_TO_CODE[w1.dtype]
    ctx.w2_dtype_code = _PW_DTYPE_TO_CODE[w2.dtype]
    ctx.x_dtype = x.dtype
    ctx.dh_cl = _is_strict_channels_last(h)
    ctx.dx_cl = _is_strict_channels_last(x)
    ctx.w1_cl = _is_strict_channels_last(w1)
    ctx.w2_cl = _is_strict_channels_last(w2)


def _pw_wide_backward(ctx: Any, dy: torch.Tensor | None, _dz: Any, _da: Any) -> tuple[Any, ...]:
    if dy is None:
        return (None, None, None, None, None, None, None, None)
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dx = bool(ctx.needs_input_grad[1])
    needs_dw1 = bool(ctx.needs_input_grad[2])
    needs_dw2 = bool(ctx.needs_input_grad[3])
    if needs_dx:
        dx_mf = torch.channels_last if ctx.dx_cl else torch.contiguous_format
        N, C, H, W = dy.shape
        empty_concrete = (
            (not isinstance(N, torch.SymInt) and N == 0)
            or (not isinstance(H, torch.SymInt) and H == 0)
            or (not isinstance(W, torch.SymInt) and W == 0)
        )
        if empty_concrete:
            dx: torch.Tensor | None = torch.empty((N, C, H, W), device=dy.device, dtype=ctx.x_dtype, memory_format=dx_mf)
        else:
            layout_ok = _is_strict_channels_last(dy) if ctx.dx_cl else (not _is_strict_channels_last(dy) and dy.is_contiguous())
            dx = dy if (dy.dtype == ctx.x_dtype and layout_ok) else dy.to(dtype=ctx.x_dtype, memory_format=dx_mf)
    else:
        dx = None
    if needs_dh or needs_dw1 or needs_dw2:
        h, z2, a2, w1, w2 = ctx.saved_tensors
        dh, dw1, dw2 = _pw_wide_bwd_op(
            dy, h, z2, a2, w1, w2,
            ctx.gelu_mode, ctx.comp_dtype_code,
            needs_dh, needs_dw1, needs_dw2,
            ctx.dh_dtype_code, ctx.w1_dtype_code, ctx.w2_dtype_code,
            ctx.dh_cl, ctx.w1_cl, ctx.w2_cl,
        )
    else:
        dh = dw1 = dw2 = None
    return (
        dh if needs_dh else None,
        dx,
        dw1 if needs_dw1 else None,
        dw2 if needs_dw2 else None,
        None,
        None,
        None,
        None,
    )


_pw_wide_fwd_op.register_autograd(_pw_wide_backward, setup_context=_pw_wide_setup_ctx)


def _pw_wide_fwd_autocast_cuda(h, x, w1, w2, gelu_mode, out_dtype_code, out_channels_last, comp_dtype_code=-1):  # type: ignore[no-untyped-def]
    with torch.amp.autocast("cuda", enabled=False):
        return _pw_wide_fwd_op(h, x, w1, w2, gelu_mode, out_dtype_code, out_channels_last, comp_dtype_code)


def _pw_wide_bwd_autocast_cuda(  # type: ignore[no-untyped-def]
    dy, h, z2, a2, w1, w2, gelu_mode, comp_dtype_code,
    needs_dh, needs_dw1, needs_dw2,
    dh_dtype_code, w1_dtype_code, w2_dtype_code,
    dh_channels_last, w1_channels_last, w2_channels_last,
):
    with torch.amp.autocast("cuda", enabled=False):
        return _pw_wide_bwd_op(
            dy, h, z2, a2, w1, w2, gelu_mode, comp_dtype_code,
            needs_dh, needs_dw1, needs_dw2,
            dh_dtype_code, w1_dtype_code, w2_dtype_code,
            dh_channels_last, w1_channels_last, w2_channels_last,
        )


def _pw_wide_fwd_autocast_cpu(h, x, w1, w2, gelu_mode, out_dtype_code, out_channels_last, comp_dtype_code=-1):  # type: ignore[no-untyped-def]
    with torch.amp.autocast("cpu", enabled=False):
        return _pw_wide_fwd_op(h, x, w1, w2, gelu_mode, out_dtype_code, out_channels_last, comp_dtype_code)


def _pw_wide_bwd_autocast_cpu(  # type: ignore[no-untyped-def]
    dy, h, z2, a2, w1, w2, gelu_mode, comp_dtype_code,
    needs_dh, needs_dw1, needs_dw2,
    dh_dtype_code, w1_dtype_code, w2_dtype_code,
    dh_channels_last, w1_channels_last, w2_channels_last,
):
    with torch.amp.autocast("cpu", enabled=False):
        return _pw_wide_bwd_op(
            dy, h, z2, a2, w1, w2, gelu_mode, comp_dtype_code,
            needs_dh, needs_dw1, needs_dw2,
            dh_dtype_code, w1_dtype_code, w2_dtype_code,
            dh_channels_last, w1_channels_last, w2_channels_last,
        )


_STEM_DW_AUTOCAST_LIB.impl("pw_mlp_resid_wide_fwd", _pw_wide_fwd_autocast_cuda, "AutocastCUDA")
_STEM_DW_AUTOCAST_LIB.impl("pw_mlp_resid_wide_bwd", _pw_wide_bwd_autocast_cuda, "AutocastCUDA")
_STEM_DW_AUTOCAST_LIB.impl("pw_mlp_resid_wide_fwd", _pw_wide_fwd_autocast_cpu, "AutocastCPU")
_STEM_DW_AUTOCAST_LIB.impl("pw_mlp_resid_wide_bwd", _pw_wide_bwd_autocast_cpu, "AutocastCPU")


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
    C = x.shape[1] if x.ndim == 4 else -1
    return bool(
        _HAS_TRITON
        and _get_upstream() is not None
        and x.ndim == 4
        and x.is_cuda
        and dw_w.is_cuda
        and dw_w.shape == (C, 1, 3, 3)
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
    C = x.shape[1]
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


def _resolve_pw_dtypes(h: torch.Tensor) -> tuple[torch.dtype, torch.dtype]:
    if h.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        return dt, dt
    if h.device.type == "cpu" and torch.is_autocast_enabled("cpu") and h.dtype != torch.float64:
        ac_dt = torch.get_autocast_dtype("cpu")
        return ac_dt, torch.promote_types(h.dtype, ac_dt)
    return h.dtype, h.dtype


def can_use_stem_pw_mlp_resid_wide(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_approximate: str | None = "none",
) -> bool:
    """True iff `(h, x, w1, w2, gelu_approximate)` can run `gb300_stem_dw::pw_mlp_resid_wide_fwd`."""
    if h.ndim != 4 or x.ndim != 4 or h.shape != x.shape:
        return False
    if w1.ndim != 4 or w2.ndim != 4 or w1.shape[2:] != (1, 1) or w2.shape[2:] != (1, 1):
        return False
    _, C, _, _ = h.shape
    MID = w1.shape[0]
    if C <= 0 or MID <= 0 or w1.shape[1] != C or w2.shape[0] != C or w2.shape[1] != MID:
        return False
    if not (h.device == x.device == w1.device == w2.device):
        return False
    try:
        _pw_gelu_mode(gelu_approximate)
    except ValueError:
        return False
    comp_dt, out_dt = _resolve_pw_dtypes(h)
    return (
        comp_dt in _PW_DTYPE_TO_CODE
        and out_dt in _PW_DTYPE_TO_CODE
        and h.dtype in _PW_DTYPE_TO_CODE
        and x.dtype in _PW_DTYPE_TO_CODE
        and w1.dtype in _PW_DTYPE_TO_CODE
        and w2.dtype in _PW_DTYPE_TO_CODE
    )


def stem_pw_mlp_resid_wide(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    """Zero-copy NHWC `y = x + pw2(GELU(pw1(h)))` via `F.linear` + `F.gelu` + `beta=1 torch.addmm`.

    Matches upstream `fused_gn_gelu._fallback_convnext_pw_mlp_resid` contracts (shapes, dtypes, CUDA & CPU autocast,
    and `channels_last` vs `NCHW` output layout), while replacing cuDNN `1x1` conv + standalone residual `add` with
    `nvjet_sm103` Tensor-Core GEMMs + `beta=1` epilogue and staying opaque to `torch.compile(fullgraph=True)` so
    Inductor never decomposes `addmm` back into `mm + add`.
    """
    _validate_pw_wide_shapes(h, x, w1, w2)
    gmode = _pw_gelu_mode(gelu_approximate)
    comp_dt, out_dt = _resolve_pw_dtypes(h)
    if comp_dt not in _PW_DTYPE_TO_CODE or out_dt not in _PW_DTYPE_TO_CODE:
        raise ValueError(f"Unsupported compute/output dtypes {comp_dt}, {out_dt}")
    out_cl = _is_strict_channels_last(h) or _is_strict_channels_last(x)
    comp_code = -1 if comp_dt == out_dt else _PW_DTYPE_TO_CODE[comp_dt]
    y, _z2, _a2 = _pw_wide_fwd_op(h, x, w1, w2, gmode, _PW_DTYPE_TO_CODE[out_dt], out_cl, comp_code)
    return y


# =============================================================================
# 4. Drop-in `ConvNeXtBlock2D` patcher (mirrors upstream forward, swaps ONLY the dw3x3+GN op + C>64 PW-MLP)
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
# `PW_TRITON_MAX_C = 64` matches upstream `fused_convnext_pw_mlp_resid` and `convnext_pw_mlp_resid_sm103`: `C <= 64`
# delegates to `fgn.fused_convnext_pw_mlp_resid` (hitting `cnx103` when patched), while `C > 64` uses
# `stem_pw_mlp_resid_wide` (compiled full-block GPU-kernel ms in bench_v6_compiled_pw_wide.json: mbs=4 12.890 ->
# cudnn_nopw 10.633 -> auto 10.445 ms, mbs=8 25.099 -> 20.242 -> 19.943 ms; pass `fast_pw_wide=False` for launch-bound
# micro-batches).
DISPATCH_CFG: dict[str, int] = {"CUDNN_MIN_ELEMS": 0, "CUDNN_MAX_C": 1024, "PW_TRITON_MAX_C": 64}
MODE_AUTO = "auto"
MODE_D3 = "d3"
MODE_CUDNN = "cudnn"
MODE_EXACT = "exact"


def choose_dw3x3_gn_mode(x: torch.Tensor) -> str:
    N, C, H, W = x.shape
    min_elems = int(DISPATCH_CFG["CUDNN_MIN_ELEMS"])
    if C <= int(DISPATCH_CFG["CUDNN_MAX_C"]) and (min_elems <= 0 or N * C * H * W >= min_elems):
        return MODE_CUDNN
    return MODE_D3


def _stem_dw_convnext_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    """Upstream `ConvNeXtBlock2D.forward` (bb0530a/b6a1e0c) with shape-aware dw3x3+GN + `C > 64` `addmm` PW-MLP."""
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
        approx = getattr(self.act, "approximate", "none")
        pw_opt = getattr(self, "_stem_pw_wide_fast", None)
        use_pw_wide = (mode == MODE_CUDNN) if pw_opt is None else bool(pw_opt)
        if (
            use_pw_wide
            and h.shape[1] > int(DISPATCH_CFG["PW_TRITON_MAX_C"])
            and can_use_stem_pw_mlp_resid_wide(h, x, self.pw1.weight, self.pw2.weight, approx)
        ):
            return stem_pw_mlp_resid_wide(h, x, self.pw1.weight, self.pw2.weight, gelu_approximate=approx)
        return fgn.fused_convnext_pw_mlp_resid(
            h, x, self.pw1.weight, self.pw2.weight, gelu_approximate=approx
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
    model: nn.Module,
    *,
    override_foreign: bool = False,
    mode: str = MODE_AUTO,
    fast_pw_wide: bool | None = None,
) -> StemDW3x3GNPatchReport:
    """Install the shape-aware dw3x3+GN (+ `C > 64` `addmm` PW-MLP) backend on every `ConvNeXtBlock2D`.

    Idempotent; re-calls update `mode` and `fast_pw_wide` (`None` = active whenever `mode` resolves to `cudnn`,
    keeping `d3` / `exact` bitwise `torch.equal` to upstream). Modules whose `forward` was already replaced by
    another lab shim (e.g. Gen 9 `_g9_convnext_s2_forward`) are left alone unless `override_foreign=True`.
    """
    from second_opt.vos.models import ConvNeXtBlock2D

    if mode not in (MODE_AUTO, MODE_D3, MODE_CUDNN, MODE_EXACT):  # validate BEFORE mutating anything (#1462 [P2])
        raise ValueError(f"unknown mode {mode!r}")
    if fast_pw_wide is not None and not isinstance(fast_pw_wide, bool):
        raise ValueError(f"fast_pw_wide must be bool or None, got {fast_pw_wide!r}")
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
            orig._stem_pw_wide_fast = fast_pw_wide  # type: ignore[attr-defined]
            rep.skipped_already_patched += 1
            continue
        if "forward" in orig.__dict__ and not override_foreign:
            rep.skipped_foreign_forward += 1
            continue
        orig._stem_dw3x3_gn_prev_forward = orig.__dict__.get("forward")  # type: ignore[attr-defined]
        orig._stem_dw3x3_gn_mode = mode  # type: ignore[attr-defined]
        orig._stem_pw_wide_fast = fast_pw_wide  # type: ignore[attr-defined]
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


_STEM_META = (
    "_stem_dw3x3_gn_prev_forward",
    "_stem_dw3x3_gn_patched",
    "_stem_dw3x3_gn_mode",
    "_stem_pw_wide_fast",
)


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
    "can_use_stem_pw_mlp_resid_wide",
    "dw3x3_gn_reference",
    "get_stem_dw3x3_gn_compiled_kernels",
    "patch_stem_dw3x3_gn",
    "stem_dw3x3_gn",
    "stem_pw_mlp_resid_wide",
    "unpatch_stem_dw3x3_gn",
]
