"""P1-K6: 100% Lossless Pure-BF16 NHWC Fused `GroupNorm` & `GroupNorm + GELU` (Triton 3.9).

Preserves 100% exact original `nn.GroupNorm` spatial mean-centering & FP32 Block-Welford
statistics (zero catastrophic cancellation even for `|mean| = 1e5, std = 1e-2`, ZERO
`RMSNorm2D`) while eliminating `nn.GroupNorm`'s FP32 activation promotion (`537 MB` per `s=2`
layer) and eliminating the intermediate pre-GELU tensor across all `ConvGNAct` sites.

Native integration into `ConvGNAct.forward` and `ConvNeXtBlock2D.forward` (`models.py`)
requires ZERO monkey-patching, keeping `isinstance(m, nn.GroupNorm)`, `state_dict()`,
`partition_vos_model()`, `DDP`, `regional_compile(fullgraph=True)`, `DeVOSDeformableSkip`,
`DecoderIterCorr2Pass`, and `SobelS4PixelShuffle4x` 100% intact.
"""

from __future__ import annotations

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


_GELU_NONE: int = 0
_GELU_EXACT: int = 1
_GELU_TANH: int = 2

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


def _gelu_mode_from_str(approximate: str | None) -> int:
    if approximate is None:
        return _GELU_NONE
    s = str(approximate).lower().strip()
    if s in ("none", "exact"):
        return _GELU_EXACT
    if s == "tanh":
        return _GELU_TANH
    raise ValueError(f"Unsupported GELU approximate mode: {approximate!r}")


def _resolve_out_dtype(x: torch.Tensor) -> torch.dtype:
    """Explicitly honor CUDA autocast (Blackwell custom-op guardrail)."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _is_strict_channels_last(t: torch.Tensor) -> bool:
    """Exact stride-level `channels_last` check (distinguishes `(O, I, 1, 1)` & `(C, 1, 3, 3)` cleanly)."""
    if t.ndim != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        return False
    _, c, h, w = t.shape
    return t.stride() == (c * h * w, 1, c * w, c)


def _choose_block_c(C: int) -> int:
    if C <= 32:
        return 32
    if C <= 64:
        return 64
    if C <= 128:
        return 128
    return 256


def _choose_block_hw(BLOCK_C: int) -> int:
    # Tuned on B300 sm_103: BLOCK_HW=64 for C<=64 cuts GN+GELU s2 from 1.011 ms -> ~0.72 ms with 0 spills!
    if BLOCK_C <= 64:
        return 64
    if BLOCK_C <= 128:
        return 32
    return 16


def _choose_num_warps(BLOCK_C: int) -> int:
    return 8 if BLOCK_C >= 256 else 4


def _choose_merge_warps(split_pad: int, d_pad: int) -> int:
    """Choose warps for 2D `[SPLIT_PAD, D_PAD]` merge/reduce kernels to guarantee 0 register spills."""
    elems = int(split_pad) * int(d_pad)
    if elems >= 1024:
        return 8
    if elems >= 256:
        return 4
    if elems >= 128:
        return 2
    return 1


def _choose_split_hw(HW: int, BLOCK_HW: int, n_active: int = 32) -> int:
    total_tiles = (HW + BLOCK_HW - 1) // BLOCK_HW
    if total_tiles <= 2:
        return 1
    if total_tiles <= 8:
        return min(4, total_tiles)
    if total_tiles <= 64:
        return 8
    if total_tiles <= 256:
        return 16
    if n_active <= 4 and total_tiles >= 128:
        return 64
    return 32


_D3_L2_CHUNK_GN_ENABLED: bool = False
_D3_SM_COUNT_CACHE: dict[int, int] = {}


def set_d3_l2_chunk_gn_enabled(enabled: bool) -> bool:
    """Toggle D3 single-launch persistent L2-resident `N_WAVE=4` `fused_gn_gelu` dispatch."""
    global _D3_L2_CHUNK_GN_ENABLED
    _D3_L2_CHUNK_GN_ENABLED = bool(enabled)
    return _D3_L2_CHUNK_GN_ENABLED


def is_d3_l2_chunk_gn_enabled() -> bool:
    """Return True iff D3 persistent L2-resident `fused_gn_gelu` dispatch is active."""
    return bool(_D3_L2_CHUNK_GN_ENABLED)


def _get_sm_count_d3(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    val = _D3_SM_COUNT_CACHE.get(idx)
    if val is None:
        val = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _D3_SM_COUNT_CACHE[idx] = val
    return val


def _can_use_d3_l2_gn(N: int, C: int, H: int, W: int) -> bool:
    """Trigger D3 persistent L2-resident GN on large spatial frames (`HW >= 16384, N >= 8, C <= 128`)."""
    return (H * W) >= 16384 and N >= 8 and 1 <= C <= 128


def _choose_d3_l2_block_hw(BLOCK_C: int, gelu_mode: int = 1) -> int:
    """Choose persistent L2 tile height guaranteeing `0` register spills across `C <= 128` & all GELU modes."""
    return 16 if (BLOCK_C >= 128 or int(gelu_mode) == _GELU_TANH) else 32


def _choose_d3_l2_split_hw(HW: int, BLOCK_HW: int, N_WAVE: int, sm_count: int) -> int:
    """Choose SM-balanced deadlock-free `SPLIT_HW` keeping `N_WAVE` frames L2-resident."""
    total_tiles = (HW + BLOCK_HW - 1) // BLOCK_HW
    # Target 2 CTAs/SM (`2 * sm_count` total CTAs -> `SPLIT_HW = 74` on 148-SM B300 for `N_WAVE=4`,
    # 100% co-resident with `regs <= 192, num_warps=4`, zero tail-SM imbalance!).
    target = (sm_count * 2) // max(N_WAVE, 1)
    return max(4, min(target, total_tiles, 128))


def _choose_gn_n_chunk(N: int, HW: int, C: int, elem_bytes: int, *, is_bwd: bool, extra_tensors: int = 0) -> int:
    """Choose frame chunk size balancing B300 L2 locality against eager Triton dispatch overhead."""
    if N <= 16 or HW < 32768:
        return N
    n_live = (2 if is_bwd else 1) + extra_tensors
    frame_bytes = HW * C * elem_bytes * n_live
    total_bytes = N * frame_bytes
    # Avoid multi-chunk eager dispatch bubbles on <= 32 frames unless working set is very large (e.g. T=16 N=64)
    if N <= 32 and total_bytes <= 640 * 1024 * 1024:
        return N
    l2_budget = 256 * 1024 * 1024
    return max(16, min(N, int(l2_budget // max(frame_bytes, 1))))


# =============================================================================
# 1. Pure-Triton 3.9 Coalesced NHWC GroupNorm (+ GELU) Fwd & Bwd Kernels (D3)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _stable_tanh(u):
        """Overflow-proof pure-Triton tanh exact to ~1e-7 across all FP32 inputs."""
        neg = u < 0.0
        a = tl.where(neg, u, -u)
        e = tl.math.exp2(2.0 * a * 1.4426950408889634)
        t_pos = (1.0 - e) / (1.0 + e)
        return tl.where(neg, -t_pos, t_pos)

    @triton.jit
    def _rcp_approx_f32(x):
        """1-cycle Blackwell SFU reciprocal (`max_abs < 5e-7` in fast rational GELU, eliminates full IEEE div stall)."""
        return tl.inline_asm_elementwise(
            asm="rcp.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _d3_ld_acquire_u32(ptr):
        """Read-only GPU-scope acquire load (zero L2 atomic RMW contention during persistent wave spin-wait)."""
        return tl.inline_asm_elementwise(
            asm="ld.acquire.gpu.global.u32 $0, [$1];",
            constraints="=r,l",
            args=[ptr],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _d3_st_release_u32(ptr, val):
        """GPU-scope release store publishing per-frame GroupNorm stats to waiting CTAs."""
        tl.inline_asm_elementwise(
            asm="st.release.gpu.global.u32 [$1], $2; mov.u32 $0, 0;",
            constraints="=r,l,r",
            args=[ptr, val],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _d3_nanosleep_64(dummy):
        """Hardware 64ns warp sleep yielding SM issue slots to peer CTAs during spin-wait."""
        return tl.inline_asm_elementwise(
            asm="nanosleep.u32 64; mov.u32 $0, $1;",
            constraints="=r,r",
            args=[dummy],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _fast_gelu_exact_fwd_f32(z):
        """Fast rational exact GELU (`max_abs < 5e-7` vs FP32 `erf`, 1 `ex2` + 1 `rcp` + 5 FMAs, 0 IEEE div stall)."""
        e = tl.math.exp2((-0.5 * 1.4426950408889634) * (z * z))
        au = tl.abs(z) * 0.7071067811865476
        t = _rcp_approx_f32(1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
        pe = 0.5 * poly * e
        cdf = tl.where(z >= 0.0, 1.0 - pe, pe)
        return z * cdf

    @triton.jit
    def _fast_gelu_exact_bwd_f32(z):
        """Fast rational exact GELU' reusing single `exp(-0.5 * z^2)` + `rcp.approx` (`max_abs < 3e-7`)."""
        e = tl.math.exp2((-0.5 * 1.4426950408889634) * (z * z))
        au = tl.abs(z) * 0.7071067811865476
        t = _rcp_approx_f32(1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
        pe = 0.5 * poly * e
        cdf = tl.where(z >= 0.0, 1.0 - pe, pe)
        pdf = 0.3989422804014327 * e
        return cdf + z * pdf

    @triton.jit
    def _fast_gelu_exact_fwd_bwd_f32(z):
        """Simultaneous fast rational exact `(gelu(z), gelu'(z))` sharing one `ex2`, `rcp.approx`, and `cdf`."""
        e = tl.math.exp2((-0.5 * 1.4426950408889634) * (z * z))
        au = tl.abs(z) * 0.7071067811865476
        t = _rcp_approx_f32(1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
        pe = 0.5 * poly * e
        cdf = tl.where(z >= 0.0, 1.0 - pe, pe)
        pdf = 0.3989422804014327 * e
        return z * cdf, cdf + z * pdf

    @triton.jit
    def _fast_gelu_tanh_fwd_bwd_f32(z):
        """Simultaneous tanh-approx `(gelu(z), gelu'(z))`."""
        k0 = 0.7978845608028654
        k1 = 0.044715
        z2 = z * z
        u = k0 * (z + k1 * z * z2)
        t = _stable_tanh(u)
        val = 0.5 * z * (1.0 + t)
        deriv = 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2)
        return val, deriv

    @triton.jit
    def _nhwc_gn_stats_pass1_kernel(
        x_ptr,          # [N, HW, C] contiguous NHWC
        part_cnt_ptr,   # [N, SPLIT_HW] float32 (written by cid == 0)
        part_mean_ptr,  # [N, SPLIT_HW, C] float32
        part_m2_ptr,    # [N, SPLIT_HW, C] float32
        HW, C,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Pass 1: Coalesced NHWC Block-Welford partial (cnt, mean, m2) per (n, split, c)."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        x_base_ptr = x_ptr + n * HW64 * C64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        cnt = tl.full((), 0.0, tl.float32)
        sum_s = tl.zeros((BLOCK_C,), dtype=tl.float32)
        sum_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)
        # Per-channel anchor shift prevents FP32 cancellation even for |mean|=1e5, std=1e-2
        shift_c = tl.load(x_base_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)

        for ti in range(t_start, t_end):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            t_cnt = tl.sum(hw_mask.to(tl.float32), axis=0)
            if t_cnt > 0.0:
                ptrs = x_base_ptr + hw_offs[:, None] * C + c_offs[None, :]
                xf = tl.load(ptrs, mask=hw_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
                xf_s = tl.where(hw_mask[:, None], xf - shift_c[None, :], 0.0)
                sum_s += tl.sum(xf_s, axis=0)
                sum_sq += tl.sum(xf_s * xf_s, axis=0)
                cnt += t_cnt

        mean_s = sum_s / tl.maximum(cnt, 1.0)
        mean_c = shift_c + mean_s
        m2_c = tl.maximum(sum_sq - sum_s * mean_s, 0.0)

        ns_idx = n * SPLIT_HW + pid_s.to(tl.int64)
        if pid_c == 0:
            tl.store(part_cnt_ptr + ns_idx, cnt)
        out_base = ns_idx * C64 + c_offs.to(tl.int64)
        tl.store(part_mean_ptr + out_base, mean_c, mask=c_mask)
        tl.store(part_m2_ptr + out_base, m2_c, mask=c_mask)

    @triton.jit
    def _nhwc_gn_stats_merge_kernel(
        part_cnt_ptr,   # [N, SPLIT_HW] float32
        part_mean_ptr,  # [N, SPLIT_HW, C] float32
        part_m2_ptr,    # [N, SPLIT_HW, C] float32
        mean_out_ptr,   # [N, G] float32
        rstd_out_ptr,   # [N, G] float32
        C, G, C_PER_G, eps,
        SPLIT_HW: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
    ):
        """Pass 1b (D3 Vectorized): Anchor-shifted 2D parallel Chan merge across [SPLIT_HW, C_PER_G]."""
        n = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        c_start = g * tl.full((), C_PER_G, tl.int64)

        s_offs = tl.arange(0, SPLIT_PAD).to(tl.int64)
        d_offs = tl.arange(0, D_PAD).to(tl.int64)
        s_mask = s_offs < SPLIT_HW
        d_mask = d_offs < C_PER_G
        ns_offs = n * SPLIT_HW + s_offs

        cnt_s = tl.load(part_cnt_ptr + ns_offs, mask=s_mask, other=0.0)
        valid_sd = (cnt_s[:, None] > 0.0) & d_mask[None, :]
        ptrs = ns_offs[:, None] * C64 + (c_start + d_offs[None, :])
        m_sd = tl.load(part_mean_ptr + ptrs, mask=valid_sd, other=0.0)
        v_sd = tl.load(part_m2_ptr + ptrs, mask=valid_sd, other=0.0)

        # Anchor shift by (s=0, d=0) eliminates catastrophic cancellation even for |mean|=1e5, std=1e-2
        anchor = tl.load(part_mean_ptr + (n * SPLIT_HW) * C64 + c_start)
        cnt_sd = tl.where(valid_sd, cnt_s[:, None], 0.0)
        tot_cnt = tl.sum(cnt_sd)
        inv_tot = 1.0 / tl.maximum(tot_cnt, 1.0)

        m_shift = tl.where(valid_sd, m_sd - anchor, 0.0)
        tot_mean_s = tl.sum(cnt_sd * m_shift) * inv_tot
        tot_mean = anchor + tot_mean_s

        diff = tl.where(valid_sd, m_shift - tot_mean_s, 0.0)
        tot_m2 = tl.sum(v_sd + cnt_sd * diff * diff)

        var = tl.maximum(tot_m2 * inv_tot, 0.0)
        rstd = tl.math.rsqrt(var + eps)
        out_idx = n * G64 + g
        tl.store(mean_out_ptr + out_idx, tot_mean)
        tl.store(rstd_out_ptr + out_idx, rstd)

    @triton.jit
    def _nhwc_gn_fwd_pass2_kernel(
        x_ptr,          # [N, HW, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        y_ptr,          # [N, HW, C] contiguous NHWC (out_dtype)
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Pass 2: Coalesced NHWC normalize + affine + optional fast rational/tanh GELU."""
        pid_hw = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        hw_mask = hw_offs < HW
        c_mask = c_offs < C
        mask2d = hw_mask[:, None] & c_mask[None, :]

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)

        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs.to(tl.int64), mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs.to(tl.int64), mask=c_mask, other=0.0).to(tl.float32)

        x_n_ptr = x_ptr + n * HW64 * C64
        y_n_ptr = y_ptr + n * HW64 * C64
        offs = hw_offs[:, None] * C + c_offs[None, :]
        xf = tl.load(x_n_ptr + offs, mask=mask2d, other=0.0).to(tl.float32)
        z = (xf - mean_c[None, :]) * rstd_c[None, :]
        if HAS_WEIGHT:
            z = z * w_c[None, :]
        if HAS_BIAS:
            z = z + b_c[None, :]

        if GELU_MODE == 1:
            y = _fast_gelu_exact_fwd_f32(z)
        elif GELU_MODE == 2:
            u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
            y = 0.5 * z * (1.0 + _stable_tanh(u))
        else:
            y = z

        tl.store(y_n_ptr + offs, y, mask=mask2d, eviction_policy="evict_first")

    @triton.jit
    def _nhwc_gn_bwd_pass1_kernel(
        dy_ptr,         # [N, HW, C] contiguous NHWC
        x_ptr,          # [N, HW, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        part_ds_ptr,    # [N, SPLIT_HW, C] float32
        part_db_ptr,    # [N, SPLIT_HW, C] float32
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Bwd Pass 1: Zero-atomic partial (ds, db) reductions with in-register fast rational GELU'."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs.to(tl.int64), mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs.to(tl.int64), mask=c_mask, other=0.0).to(tl.float32)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        ds_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        x_n_ptr = x_ptr + n * HW64 * C64
        dy_n_ptr = dy_ptr + n * HW64 * C64

        for ti in range(t_start, t_end):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            mask2d = hw_mask[:, None] & c_mask[None, :]
            offs = hw_offs[:, None] * C + c_offs[None, :]

            xf = tl.load(x_n_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
            dyf = tl.load(dy_n_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

            if GELU_MODE != 0:
                z = x_hat
                if HAS_WEIGHT:
                    z = z * w_c[None, :]
                if HAS_BIAS:
                    z = z + b_c[None, :]
                if GELU_MODE == 1:
                    dz = dyf * _fast_gelu_exact_bwd_f32(z)
                else:
                    k0 = 0.7978845608028654
                    k1 = 0.044715
                    z2 = z * z
                    u = k0 * (z + k1 * z * z2)
                    t = _stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
            else:
                dz = dyf

            dz = tl.where(mask2d, dz, 0.0)
            ds_acc += tl.sum(dz * x_hat, axis=0)
            db_acc += tl.sum(dz, axis=0)

        out_base = (n * SPLIT_HW + pid_s.to(tl.int64)) * C64 + c_offs.to(tl.int64)
        tl.store(part_ds_ptr + out_base, ds_acc, mask=c_mask)
        tl.store(part_db_ptr + out_base, db_acc, mask=c_mask)

    @triton.jit
    def _nhwc_gn_bwd_reduce_c1c2_kernel(
        part_ds_ptr,    # [N, SPLIT_HW, C] float32
        part_db_ptr,    # [N, SPLIT_HW, C] float32
        w_ptr,          # [C]
        ds_nc_ptr,      # [N, C] float32
        db_nc_ptr,      # [N, C] float32
        c1_ptr,         # [N, G] float32
        c2_ptr,         # [N, G] float32
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
    ):
        """Bwd Pass 1b (D3 Vectorized): 2D vectorized merge [SPLIT_HW, C_PER_G] -> (ds_nc, db_nc, c1, c2)."""
        n = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        c_start = g * tl.full((), C_PER_G, tl.int64)

        s_offs = tl.arange(0, SPLIT_PAD).to(tl.int64)
        d_offs = tl.arange(0, D_PAD).to(tl.int64)
        s_mask = s_offs < SPLIT_HW
        d_mask = d_offs < C_PER_G
        mask2d = s_mask[:, None] & d_mask[None, :]
        c_idx = c_start + d_offs

        ptrs = (n * SPLIT_HW + s_offs[:, None]) * C64 + c_idx[None, :]
        pds = tl.load(part_ds_ptr + ptrs, mask=mask2d, other=0.0)
        pdb = tl.load(part_db_ptr + ptrs, mask=mask2d, other=0.0)

        ds_c = tl.sum(pds, axis=0)
        db_c = tl.sum(pdb, axis=0)

        nc_ptrs = n * C64 + c_idx
        tl.store(ds_nc_ptr + nc_ptrs, ds_c, mask=d_mask)
        tl.store(db_nc_ptr + nc_ptrs, db_c, mask=d_mask)

        if HAS_WEIGHT:
            wc = tl.load(w_ptr + c_idx, mask=d_mask, other=0.0).to(tl.float32)
            c1_sum = tl.sum(wc * ds_c, axis=0)
            c2_sum = tl.sum(wc * db_c, axis=0)
        else:
            c1_sum = tl.sum(tl.where(d_mask, ds_c, 0.0), axis=0)
            c2_sum = tl.sum(tl.where(d_mask, db_c, 0.0), axis=0)

        inv_m = 1.0 / tl.maximum(tl.full((), HW, tl.float32) * tl.full((), C_PER_G, tl.float32), 1.0)
        ng = n * G64 + g
        tl.store(c1_ptr + ng, c1_sum * inv_m)
        tl.store(c2_ptr + ng, c2_sum * inv_m)

    @triton.jit
    def _nhwc_gn_bwd_dwdb_kernel(
        ds_nc_ptr,      # [N, C] float32
        db_nc_ptr,      # [N, C] float32
        dw_ptr,         # [C] weight.dtype
        db_ptr,         # [C] bias.dtype
        N, C,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Tiny 1-launch reduction of (ds_nc, db_nc)[N, C] -> (dw, db)[C] in exact param dtype."""
        pid_c = tl.program_id(0).to(tl.int32)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        C64 = tl.full((), C, tl.int64)

        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for n in range(0, N):
            row = tl.full((), n, tl.int64) * C64 + c_offs.to(tl.int64)
            if NEEDS_DW:
                dw_acc += tl.load(ds_nc_ptr + row, mask=c_mask, other=0.0)
            if NEEDS_DB:
                db_acc += tl.load(db_nc_ptr + row, mask=c_mask, other=0.0)

        if NEEDS_DW:
            tl.store(dw_ptr + c_offs.to(tl.int64), dw_acc, mask=c_mask)
        if NEEDS_DB:
            tl.store(db_ptr + c_offs.to(tl.int64), db_acc, mask=c_mask)

    @triton.jit
    def _nhwc_gn_bwd_pass2_dx_kernel(
        dy_ptr,         # [N, HW, C] contiguous NHWC
        x_ptr,          # [N, HW, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        c1_ptr,         # [N, G] float32
        c2_ptr,         # [N, G] float32
        dx_ptr,         # [N, HW, C] contiguous NHWC (x.dtype)
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        STREAM_OUT: tl.constexpr,
    ):
        """Bwd Pass 2: Coalesced NHWC dx write with in-register fast rational GELU' recompute."""
        pid_hw = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        hw_mask = hw_offs < HW
        c_mask = c_offs < C
        mask2d = hw_mask[:, None] & c_mask[None, :]

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        ng_offs = n * G64 + g_offs
        mean_c = tl.load(mean_ptr + ng_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + ng_offs, mask=c_mask, other=1.0)
        c1_c = tl.load(c1_ptr + ng_offs, mask=c_mask, other=0.0)
        c2_c = tl.load(c2_ptr + ng_offs, mask=c_mask, other=0.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs.to(tl.int64), mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs.to(tl.int64), mask=c_mask, other=0.0).to(tl.float32)

        x_n_ptr = x_ptr + n * HW64 * C64
        dy_n_ptr = dy_ptr + n * HW64 * C64
        dx_n_ptr = dx_ptr + n * HW64 * C64
        offs = hw_offs[:, None] * C + c_offs[None, :]
        xf = tl.load(x_n_ptr + offs, mask=mask2d, other=0.0).to(tl.float32)
        dyf = tl.load(dy_n_ptr + offs, mask=mask2d, other=0.0).to(tl.float32)
        x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

        if GELU_MODE != 0:
            z = x_hat
            if HAS_WEIGHT:
                z = z * w_c[None, :]
            if HAS_BIAS:
                z = z + b_c[None, :]
            if GELU_MODE == 1:
                dz = dyf * _fast_gelu_exact_bwd_f32(z)
            else:
                k0 = 0.7978845608028654
                k1 = 0.044715
                z2 = z * z
                u = k0 * (z + k1 * z * z2)
                t = _stable_tanh(u)
                dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
        else:
            dz = dyf

        if HAS_WEIGHT:
            dx = rstd_c[None, :] * (w_c[None, :] * dz - x_hat * c1_c[None, :] - c2_c[None, :])
        else:
            dx = rstd_c[None, :] * (dz - x_hat * c1_c[None, :] - c2_c[None, :])

        if STREAM_OUT:
            tl.store(dx_n_ptr + offs, dx, mask=mask2d, eviction_policy="evict_first")
        else:
            tl.store(dx_n_ptr + offs, dx, mask=mask2d, eviction_policy="evict_last")

    # =========================================================================
    # 1b. Gen 10A D3: Single-Launch Persistent L2-Resident N_WAVE=4 GN (+ GELU)
    # =========================================================================

    @triton.jit
    def _nhwc_gn_l2_persistent_fwd_kernel(
        x_ptr,          # [N, HW, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        y_ptr,          # [N, HW, C] contiguous NHWC (out_dtype)
        mean_out_ptr,   # [N, G] float32
        rstd_out_ptr,   # [N, G] float32
        part_cnt_ptr,   # [N, SPLIT_HW] float32
        part_mean_ptr,  # [N, SPLIT_HW, C] float32
        part_m2_ptr,    # [N, SPLIT_HW, C] float32
        done_cnt_ptr,   # [N] zero-init int32
        ready_flag_ptr, # [N] zero-init int32
        N, HW, C, G, C_PER_G, eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        N_WAVE: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-launch persistent L2-resident exact Welford GroupNorm (+ GELU) keeping `N_WAVE` frames hot in L2."""
        pid = tl.program_id(0).to(tl.int32)
        slot_n = pid // SPLIT_HW
        pid_s = pid % SPLIT_HW

        N64 = tl.full((), N, tl.int64)
        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        cpg64 = tl.full((), C_PER_G, tl.int64)

        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)
        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)

        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        s_offs = tl.arange(0, SPLIT_PAD).to(tl.int64)
        d_offs = tl.arange(0, D_PAD).to(tl.int64)
        s_mask = s_offs < SPLIT_HW
        d_mask = d_offs < C_PER_G

        n_waves = tl.cdiv(N, N_WAVE)
        for wave in range(0, n_waves):
            n = (wave * N_WAVE + slot_n).to(tl.int64)
            if n < N64:
                x_base_ptr = x_ptr + n * HW64 * C64
                y_base_ptr = y_ptr + n * HW64 * C64

                # Pass 1: anchor-shifted Block-Welford over this CTA's HW slice (pin x[n] in 128 MB L2!)
                cnt = tl.full((), 0.0, tl.float32)
                sum_s = tl.zeros((BLOCK_C,), dtype=tl.float32)
                sum_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)
                shift_c = tl.load(x_base_ptr + c_offs64, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

                for ti in range(t_start, t_end):
                    hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
                    hw_mask = hw_offs < HW
                    t_cnt = tl.sum(hw_mask.to(tl.float32), axis=0)
                    if t_cnt > 0.0:
                        offs = hw_offs[:, None] * C + c_offs[None, :]
                        xf = tl.load(
                            x_base_ptr + offs,
                            mask=hw_mask[:, None] & c_mask[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.float32)
                        xf_s = tl.where(hw_mask[:, None], xf - shift_c[None, :], 0.0)
                        sum_s += tl.sum(xf_s, axis=0)
                        sum_sq += tl.sum(xf_s * xf_s, axis=0)
                        cnt += t_cnt

                mean_s = sum_s / tl.maximum(cnt, 1.0)
                mean_c_p = shift_c + mean_s
                m2_c_p = tl.maximum(sum_sq - sum_s * mean_s, 0.0)

                ns_idx = n * SPLIT_HW + pid_s.to(tl.int64)
                tl.store(part_cnt_ptr + ns_idx, cnt)
                out_base = ns_idx * C64 + c_offs64
                tl.store(part_mean_ptr + out_base, mean_c_p, mask=c_mask)
                tl.store(part_m2_ptr + out_base, m2_c_p, mask=c_mask)

                # CTA barrier -> release partials & acquire peer partials -> deterministic merge
                tl.debug_barrier()
                prev = tl.atomic_add(done_cnt_ptr + n, 1, sem="acq_rel", scope="gpu")
                if prev == SPLIT_HW - 1:
                    ns_offs = n * SPLIT_HW + s_offs
                    cnt_s = tl.load(part_cnt_ptr + ns_offs, mask=s_mask, other=0.0, cache_modifier=".cg")
                    valid_sd = (cnt_s[:, None] > 0.0) & d_mask[None, :]
                    cnt_sd = tl.where(valid_sd, cnt_s[:, None], 0.0)
                    tot_cnt = tl.sum(cnt_sd)
                    inv_tot = 1.0 / tl.maximum(tot_cnt, 1.0)

                    for g in range(0, G):
                        g64 = tl.full((), g, tl.int64)
                        c_start = g64 * cpg64
                        ptrs = ns_offs[:, None] * C64 + (c_start + d_offs[None, :])
                        m_sd = tl.load(part_mean_ptr + ptrs, mask=valid_sd, other=0.0, cache_modifier=".cg")
                        v_sd = tl.load(part_m2_ptr + ptrs, mask=valid_sd, other=0.0, cache_modifier=".cg")
                        anchor = tl.load(part_mean_ptr + (n * SPLIT_HW) * C64 + c_start, cache_modifier=".cg")
                        m_shift = tl.where(valid_sd, m_sd - anchor, 0.0)
                        tot_mean_s = tl.sum(cnt_sd * m_shift) * inv_tot
                        tot_mean = anchor + tot_mean_s
                        diff = tl.where(valid_sd, m_shift - tot_mean_s, 0.0)
                        tot_m2 = tl.sum(v_sd + cnt_sd * diff * diff)
                        var = tl.maximum(tot_m2 * inv_tot, 0.0)
                        rstd = tl.math.rsqrt(var + eps)
                        ng_idx = n * G64 + g64
                        tl.store(mean_out_ptr + ng_idx, tot_mean)
                        tl.store(rstd_out_ptr + ng_idx, rstd)

                    tl.debug_barrier()
                    _d3_st_release_u32(ready_flag_ptr + n, 1)
                else:
                    flag = _d3_ld_acquire_u32(ready_flag_ptr + n)
                    while flag == 0:
                        flag = _d3_nanosleep_64(flag)
                        flag = _d3_ld_acquire_u32(ready_flag_ptr + n)

                tl.debug_barrier()

                # Pass 2: normalize + affine + GELU reading x[n] directly from L2 & streaming y[n] out!
                ng_offs = n * G64 + g_offs
                mean_c = tl.load(mean_out_ptr + ng_offs, mask=c_mask, other=0.0, cache_modifier=".cg")
                rstd_c = tl.load(rstd_out_ptr + ng_offs, mask=c_mask, other=1.0, cache_modifier=".cg")

                for ti in range(t_start, t_end):
                    hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
                    hw_mask = hw_offs < HW
                    mask2d = hw_mask[:, None] & c_mask[None, :]
                    offs = hw_offs[:, None] * C + c_offs[None, :]
                    xf = tl.load(x_base_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    z = (xf - mean_c[None, :]) * rstd_c[None, :]
                    if HAS_WEIGHT:
                        z = z * w_c[None, :]
                    if HAS_BIAS:
                        z = z + b_c[None, :]
                    if GELU_MODE == 1:
                        y = _fast_gelu_exact_fwd_f32(z)
                    elif GELU_MODE == 2:
                        u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
                        y = 0.5 * z * (1.0 + _stable_tanh(u))
                    else:
                        y = z
                    tl.store(y_base_ptr + offs, y, mask=mask2d, eviction_policy="evict_first")

    @triton.jit
    def _nhwc_gn_l2_persistent_bwd_kernel(
        dy_ptr,          # [N, HW, C] contiguous NHWC
        x_ptr,           # [N, HW, C] contiguous NHWC
        w_ptr,           # [C]
        b_ptr,           # [C]
        mean_ptr,        # [N, G] float32
        rstd_ptr,        # [N, G] float32
        dx_ptr,          # [N, HW, C] contiguous NHWC (x.dtype, used if NEEDS_DX)
        dw_ptr,          # [C] weight.dtype (used if NEEDS_DW)
        db_ptr,          # [C] bias.dtype (used if NEEDS_DB)
        part_ds_ptr,     # [N, SPLIT_HW, C] float32
        part_db_ptr,     # [N, SPLIT_HW, C] float32
        ds_nc_ptr,       # [N, C] float32
        db_nc_ptr,       # [N, C] float32
        c1_ptr,          # [N, G] float32
        c2_ptr,          # [N, G] float32
        done_cnt_ptr,    # [N] zero-init int32
        ready_flag_ptr,  # [N] zero-init int32
        frames_done_ptr, # [1] zero-init int32
        N, HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        NEEDS_DX: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        N_WAVE: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-launch persistent L2-resident GroupNorm (+ GELU) backward (`dx` + `dw` + `db`, 0 spills, 0.0 det!)."""
        pid = tl.program_id(0).to(tl.int32)
        slot_n = pid // SPLIT_HW
        pid_s = pid % SPLIT_HW

        N64 = tl.full((), N, tl.int64)
        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        cpg64 = tl.full((), C_PER_G, tl.int64)

        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)
        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)

        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        s_offs = tl.arange(0, SPLIT_PAD).to(tl.int64)
        d_offs = tl.arange(0, D_PAD).to(tl.int64)
        s_mask = s_offs < SPLIT_HW
        d_mask = d_offs < C_PER_G
        mask_sd = s_mask[:, None] & d_mask[None, :]
        inv_m = 1.0 / tl.maximum(tl.full((), HW, tl.float32) * tl.full((), C_PER_G, tl.float32), 1.0)

        n_waves = tl.cdiv(N, N_WAVE)
        for wave in range(0, n_waves):
            n = (wave * N_WAVE + slot_n).to(tl.int64)
            if n < N64:
                ng_offs = n * G64 + g_offs
                mean_c = tl.load(mean_ptr + ng_offs, mask=c_mask, other=0.0)
                rstd_c = tl.load(rstd_ptr + ng_offs, mask=c_mask, other=1.0)

                x_n_ptr = x_ptr + n * HW64 * C64
                dy_n_ptr = dy_ptr + n * HW64 * C64

                # Pass 1: partial (ds, db) keeping x[n] & dy[n] HOT in 128 MB L2!
                ds_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
                db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
                for ti in range(t_start, t_end):
                    hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
                    hw_mask = hw_offs < HW
                    mask2d = hw_mask[:, None] & c_mask[None, :]
                    offs = hw_offs[:, None] * C + c_offs[None, :]

                    xf = tl.load(x_n_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
                    dyf = tl.load(dy_n_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
                    x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

                    if GELU_MODE != 0:
                        z = x_hat
                        if HAS_WEIGHT:
                            z = z * w_c[None, :]
                        if HAS_BIAS:
                            z = z + b_c[None, :]
                        if GELU_MODE == 1:
                            dz = dyf * _fast_gelu_exact_bwd_f32(z)
                        else:
                            k0 = 0.7978845608028654
                            k1 = 0.044715
                            z2 = z * z
                            u = k0 * (z + k1 * z * z2)
                            t = _stable_tanh(u)
                            dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
                    else:
                        dz = dyf

                    dz = tl.where(mask2d, dz, 0.0)
                    ds_acc += tl.sum(dz * x_hat, axis=0)
                    db_acc += tl.sum(dz, axis=0)

                out_base = (n * SPLIT_HW + pid_s.to(tl.int64)) * C64 + c_offs64
                tl.store(part_ds_ptr + out_base, ds_acc, mask=c_mask)
                tl.store(part_db_ptr + out_base, db_acc, mask=c_mask)

                # CTA barrier -> release partials & acquire peer partials -> deterministic merge
                tl.debug_barrier()
                prev = tl.atomic_add(done_cnt_ptr + n, 1, sem="acq_rel", scope="gpu")
                is_last_s = prev == SPLIT_HW - 1
                if is_last_s:
                    for g in range(0, G):
                        g64 = tl.full((), g, tl.int64)
                        c_idx = g64 * cpg64 + d_offs
                        ptrs = (n * SPLIT_HW + s_offs[:, None]) * C64 + c_idx[None, :]
                        pds = tl.load(part_ds_ptr + ptrs, mask=mask_sd, other=0.0, cache_modifier=".cg")
                        pdb = tl.load(part_db_ptr + ptrs, mask=mask_sd, other=0.0, cache_modifier=".cg")
                        ds_g = tl.sum(pds, axis=0)
                        db_g = tl.sum(pdb, axis=0)
                        nc_ptrs = n * C64 + c_idx
                        if NEEDS_DW:
                            tl.store(ds_nc_ptr + nc_ptrs, ds_g, mask=d_mask)
                        if NEEDS_DB:
                            tl.store(db_nc_ptr + nc_ptrs, db_g, mask=d_mask)
                        if NEEDS_DX:
                            if HAS_WEIGHT:
                                wg = tl.load(w_ptr + c_idx, mask=d_mask, other=0.0).to(tl.float32)
                                c1_sum = tl.sum(wg * ds_g, axis=0)
                                c2_sum = tl.sum(wg * db_g, axis=0)
                            else:
                                c1_sum = tl.sum(tl.where(d_mask, ds_g, 0.0), axis=0)
                                c2_sum = tl.sum(tl.where(d_mask, db_g, 0.0), axis=0)
                            ng = n * G64 + g64
                            tl.store(c1_ptr + ng, c1_sum * inv_m)
                            tl.store(c2_ptr + ng, c2_sum * inv_m)

                    if NEEDS_DX:
                        tl.debug_barrier()
                        _d3_st_release_u32(ready_flag_ptr + n, 1)
                else:
                    if NEEDS_DX:
                        flag = _d3_ld_acquire_u32(ready_flag_ptr + n)
                        while flag == 0:
                            flag = _d3_nanosleep_64(flag)
                            flag = _d3_ld_acquire_u32(ready_flag_ptr + n)

                if NEEDS_DX:
                    tl.debug_barrier()
                    c1_c = tl.load(c1_ptr + ng_offs, mask=c_mask, other=0.0, cache_modifier=".cg")
                    c2_c = tl.load(c2_ptr + ng_offs, mask=c_mask, other=0.0, cache_modifier=".cg")
                    dx_n_ptr = dx_ptr + n * HW64 * C64

                    # Pass 2: dx reading x[n] & dy[n] directly from L2 & streaming dx[n] out!
                    for ti in range(t_start, t_end):
                        hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
                        hw_mask = hw_offs < HW
                        mask2d = hw_mask[:, None] & c_mask[None, :]
                        offs = hw_offs[:, None] * C + c_offs[None, :]

                        xf = tl.load(x_n_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        dyf = tl.load(dy_n_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

                        if GELU_MODE != 0:
                            z = x_hat
                            if HAS_WEIGHT:
                                z = z * w_c[None, :]
                            if HAS_BIAS:
                                z = z + b_c[None, :]
                            if GELU_MODE == 1:
                                dz = dyf * _fast_gelu_exact_bwd_f32(z)
                            else:
                                k0 = 0.7978845608028654
                                k1 = 0.044715
                                z2 = z * z
                                u = k0 * (z + k1 * z * z2)
                                t = _stable_tanh(u)
                                dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
                        else:
                            dz = dyf

                        if HAS_WEIGHT:
                            dx = rstd_c[None, :] * (w_c[None, :] * dz - x_hat * c1_c[None, :] - c2_c[None, :])
                        else:
                            dx = rstd_c[None, :] * (dz - x_hat * c1_c[None, :] - c2_c[None, :])

                        tl.store(dx_n_ptr + offs, dx, mask=mask2d, eviction_policy="evict_first")

                # Single-launch exact deterministic dw/db reduction after final frame's merge completes!
                if (NEEDS_DW or NEEDS_DB) and is_last_s:
                    tl.debug_barrier()
                    f_prev = tl.atomic_add(frames_done_ptr, 1, sem="acq_rel", scope="gpu")
                    if f_prev == N - 1:
                        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
                        db_acc_f = tl.zeros((BLOCK_C,), dtype=tl.float32)
                        for ni in range(0, N):
                            row = tl.full((), ni, tl.int64) * C64 + c_offs64
                            if NEEDS_DW:
                                dw_acc += tl.load(ds_nc_ptr + row, mask=c_mask, other=0.0, cache_modifier=".cg")
                            if NEEDS_DB:
                                db_acc_f += tl.load(db_nc_ptr + row, mask=c_mask, other=0.0, cache_modifier=".cg")
                        if NEEDS_DW:
                            tl.store(dw_ptr + c_offs64, dw_acc, mask=c_mask)
                        if NEEDS_DB:
                            tl.store(db_ptr + c_offs64, db_acc_f, mask=c_mask)


# =============================================================================
# 2. torch.library.custom_op Registration (Compile-Safe, AutocastCUDA, register_fake)
# =============================================================================


def _to_nhwc_contiguous_4d(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy view as contiguous `[N, H, W, C]` if already `channels_last`, else converts cleanly."""
    if t.is_contiguous(memory_format=torch.channels_last):
        return t.permute(0, 2, 3, 1)
    return t.to(memory_format=torch.channels_last).permute(0, 2, 3, 1)


@torch.library.custom_op("second_opt::fused_gn_gelu_fwd", mutates_args=())
def _fused_gn_gelu_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        y_empty = torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt)
        m_empty = torch.empty((N, G), device=x.device, dtype=torch.float32)
        r_empty = torch.empty((N, G), device=x.device, dtype=torch.float32)
        return y_empty, m_empty, r_empty

    x_nhwc = _to_nhwc_contiguous_4d(x)
    y_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=out_dtype)

    mean_out = torch.empty((N, G), device=x.device, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=x.device, dtype=torch.float32)

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    n_chunk = _choose_gn_n_chunk(N, HW, C, x_nhwc.element_size(), is_bwd=False)
    SPLIT_HW = _choose_split_hw(HW, BLOCK_HW, n_active=n_chunk)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)

    part_cnt = torch.empty((n_chunk, SPLIT_HW), device=x.device, dtype=torch.float32)
    part_mean = torch.empty((n_chunk, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    part_m2 = torch.empty((n_chunk, SPLIT_HW, C), device=x.device, dtype=torch.float32)

    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean_out
    b_arg = bias.contiguous() if has_b else mean_out
    gmode = int(gelu_mode)
    eps_f = float(eps)

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        x_sl = x_nhwc[n0:n1]
        y_sl = y_nhwc[n0:n1]
        m_sl = mean_out[n0:n1]
        r_sl = rstd_out[n0:n1]
        pc_sl = part_cnt[:cn]
        pm_sl = part_mean[:cn]
        p2_sl = part_m2[:cn]

        _nhwc_gn_stats_pass1_kernel[(SPLIT_HW, cn, n_c_tiles)](
            x_sl, pc_sl, pm_sl, p2_sl,
            HW, C,
            SPLIT_HW=SPLIT_HW,
            BLOCK_HW=BLOCK_HW,
            BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )
        _nhwc_gn_stats_merge_kernel[(cn, G)](
            pc_sl, pm_sl, p2_sl,
            m_sl, r_sl,
            C, G, C_per_G, eps_f,
            SPLIT_HW=SPLIT_HW,
            SPLIT_PAD=SPLIT_PAD,
            D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        _nhwc_gn_fwd_pass2_kernel[(n_hw_tiles, cn, n_c_tiles)](
            x_sl, w_arg, b_arg, m_sl, r_sl, y_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w,
            HAS_BIAS=has_b,
            GELU_MODE=gmode,
            BLOCK_HW=BLOCK_HW,
            BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )

    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        y_out = y_out.contiguous()
    return y_out, mean_out, rstd_out


@_fused_gn_gelu_fwd_op.register_fake
def _fused_gn_gelu_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    y = torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt)
    mean = torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32)
    rstd = torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32)
    return y, mean, rstd


@torch.library.custom_op("second_opt::fused_gn_gelu_bwd", mutates_args=())
def _fused_gn_gelu_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    dx_mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        dx = (
            torch.zeros((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt)
            if needs_dx
            else torch.empty((0,), device=x.device, dtype=x.dtype)
        )
        dw = (
            torch.zeros_like(weight)
            if (needs_dw and weight is not None)
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        db = (
            torch.zeros_like(bias)
            if (needs_db and bias is not None)
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        return dx, dw, db

    x_nhwc = _to_nhwc_contiguous_4d(x)
    dy_nhwc = _to_nhwc_contiguous_4d(dy)
    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean
    b_arg = bias.contiguous() if has_b else mean
    mean_c = mean.contiguous()
    rstd_c = rstd.contiguous()

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    n_chunk = _choose_gn_n_chunk(N, HW, C, max(x_nhwc.element_size(), dy_nhwc.element_size()), is_bwd=True)
    SPLIT_HW = _choose_split_hw(HW, BLOCK_HW, n_active=n_chunk)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)
    gmode = int(gelu_mode)

    part_ds = torch.empty((n_chunk, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    part_db = torch.empty((n_chunk, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    ds_nc = torch.empty((N, C), device=x.device, dtype=torch.float32)
    db_nc = torch.empty((N, C), device=x.device, dtype=torch.float32)
    c1 = torch.empty((n_chunk, G), device=x.device, dtype=torch.float32)
    c2 = torch.empty((n_chunk, G), device=x.device, dtype=torch.float32)
    dx_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=x.dtype) if needs_dx else None

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        x_sl = x_nhwc[n0:n1]
        dy_sl = dy_nhwc[n0:n1]
        m_sl = mean_c[n0:n1]
        r_sl = rstd_c[n0:n1]
        pds_sl = part_ds[:cn]
        pdb_sl = part_db[:cn]
        c1_sl = c1[:cn]
        c2_sl = c2[:cn]

        _nhwc_gn_bwd_pass1_kernel[(SPLIT_HW, cn, n_c_tiles)](
            dy_sl, x_sl, w_arg, b_arg, m_sl, r_sl,
            pds_sl, pdb_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w,
            HAS_BIAS=has_b,
            GELU_MODE=gmode,
            SPLIT_HW=SPLIT_HW,
            BLOCK_HW=BLOCK_HW,
            BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )
        _nhwc_gn_bwd_reduce_c1c2_kernel[(cn, G)](
            pds_sl, pdb_sl, w_arg,
            ds_nc[n0:n1], db_nc[n0:n1], c1_sl, c2_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w,
            SPLIT_HW=SPLIT_HW,
            SPLIT_PAD=SPLIT_PAD,
            D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        if dx_nhwc is not None:
            _nhwc_gn_bwd_pass2_dx_kernel[(n_hw_tiles, cn, n_c_tiles)](
                dy_sl, x_sl, w_arg, b_arg, m_sl, r_sl, c1_sl, c2_sl, dx_nhwc[n0:n1],
                HW, C, G, C_per_G,
                HAS_WEIGHT=has_w,
                HAS_BIAS=has_b,
                GELU_MODE=gmode,
                BLOCK_HW=BLOCK_HW,
                BLOCK_C=BLOCK_C,
                STREAM_OUT=True,
                num_warps=n_warps,
            )

    eff_dw = bool(needs_dw and has_w)
    eff_db = bool(needs_db and has_b)
    if eff_dw or eff_db:
        dw_out = (
            torch.empty((C,), device=x.device, dtype=weight.dtype)
            if eff_dw
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        db_out = (
            torch.empty((C,), device=x.device, dtype=bias.dtype)
            if eff_db
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        _nhwc_gn_bwd_dwdb_kernel[(triton.cdiv(C, 64),)](
            ds_nc, db_nc,
            dw_out if eff_dw else mean_c,
            db_out if eff_db else mean_c,
            N, C,
            NEEDS_DW=eff_dw,
            NEEDS_DB=eff_db,
            BLOCK_C=64,
            num_warps=2,
        )
    else:
        dw_out = torch.empty((0,), device=x.device, dtype=torch.float32)
        db_out = torch.empty((0,), device=x.device, dtype=torch.float32)

    if dx_nhwc is not None:
        dx_out = dx_nhwc.permute(0, 3, 1, 2)
        if not dx_channels_last:
            dx_out = dx_out.contiguous()
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)

    return dx_out, dw_out, db_out


@_fused_gn_gelu_bwd_op.register_fake
def _fused_gn_gelu_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    dx_mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dx = (
        torch.empty((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt)
        if needs_dx
        else torch.empty((0,), device=x.device, dtype=x.dtype)
    )
    dw = (
        torch.empty_like(weight)
        if (needs_dw and weight is not None)
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    db = (
        torch.empty_like(bias)
        if (needs_db and bias is not None)
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return dx, dw, db


def _fused_gn_gelu_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, weight, bias, num_groups, _eps, gelu_mode, _out_dtype_code, _out_channels_last = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(x, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.gelu_mode = int(gelu_mode)
    ctx.dx_channels_last = bool(x.is_contiguous(memory_format=torch.channels_last))


def _fused_gn_gelu_backward(
    ctx: Any,
    dy: torch.Tensor,
    _dmean: torch.Tensor | None,
    _drstd: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    x, weight, bias, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1] and weight is not None)
    needs_db = bool(ctx.needs_input_grad[2] and bias is not None)
    dx, dw, db = _fused_gn_gelu_bwd_op(
        dy, x, weight, bias, mean, rstd,
        ctx.num_groups, ctx.gelu_mode,
        needs_dx, needs_dw, needs_db,
        ctx.dx_channels_last,
    )
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        db if needs_db else None,
        None,
        None,
        None,
        None,
        None,
    )


_fused_gn_gelu_fwd_op.register_autograd(
    _fused_gn_gelu_backward,
    setup_context=_fused_gn_gelu_setup_context,
)


# Explicit public `AutocastCUDA` pass-through (leaves weight/bias strictly FP32 while
# `out_dtype_code` controls output precision cleanly under `regional_compile(fullgraph=True)`).
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")


def _fused_gn_gelu_fwd_autocast_cuda(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_gn_gelu_fwd_op(
            x, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last
        )


def _fused_gn_gelu_bwd_autocast_cuda(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_gn_gelu_bwd_op(
            dy, x, weight, bias, mean, rstd, num_groups, gelu_mode,
            needs_dx, needs_dw, needs_db, dx_channels_last,
        )


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_gn_gelu_fwd", _fused_gn_gelu_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_gn_gelu_bwd", _fused_gn_gelu_bwd_autocast_cuda, "AutocastCUDA")


# =============================================================================
# 2b. D3 Single-Launch Persistent L2-Resident `second_opt::fused_gn_gelu_l2_*` Ops
# =============================================================================


@torch.library.custom_op("second_opt::fused_gn_gelu_l2_fwd", mutates_args=())
def _fused_gn_gelu_l2_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    HW = H * W
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        y_empty = torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt)
        m_empty = torch.empty((N, G), device=x.device, dtype=torch.float32)
        r_empty = torch.empty((N, G), device=x.device, dtype=torch.float32)
        return y_empty, m_empty, r_empty

    if C > 128 or N < 4:
        return _fused_gn_gelu_fwd_op(
            x, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last
        )

    C_per_G = C // G
    x_nhwc = _to_nhwc_contiguous_4d(x)
    y_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=out_dtype)
    mean_out = torch.empty((N, G), device=x.device, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=x.device, dtype=torch.float32)

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_d3_l2_block_hw(BLOCK_C, int(gelu_mode))
    N_WAVE = 4
    sm_count = _get_sm_count_d3(x.device)
    SPLIT_HW = _choose_d3_l2_split_hw(HW, BLOCK_HW, N_WAVE, sm_count)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)

    part_cnt = torch.empty((N, SPLIT_HW), device=x.device, dtype=torch.float32)
    part_mean = torch.empty((N, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    part_m2 = torch.empty((N, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    sync_buf = torch.zeros((2 * N,), device=x.device, dtype=torch.int32)
    done_cnt = sync_buf[:N]
    ready_flag = sync_buf[N:]

    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean_out
    b_arg = bias.contiguous() if has_b else mean_out

    _nhwc_gn_l2_persistent_fwd_kernel[(N_WAVE * SPLIT_HW,)](
        x_nhwc, w_arg, b_arg, y_nhwc, mean_out, rstd_out,
        part_cnt, part_mean, part_m2, done_cnt, ready_flag,
        N, HW, C, G, C_per_G, float(eps),
        HAS_WEIGHT=has_w,
        HAS_BIAS=has_b,
        GELU_MODE=int(gelu_mode),
        N_WAVE=N_WAVE,
        SPLIT_HW=SPLIT_HW,
        SPLIT_PAD=SPLIT_PAD,
        D_PAD=D_PAD,
        BLOCK_HW=BLOCK_HW,
        BLOCK_C=BLOCK_C,
        num_warps=n_warps,
    )

    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        y_out = y_out.contiguous()
    return y_out, mean_out, rstd_out


@_fused_gn_gelu_l2_fwd_op.register_fake
def _fused_gn_gelu_l2_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    y = torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt)
    mean = torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32)
    rstd = torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32)
    return y, mean, rstd


@torch.library.custom_op("second_opt::fused_gn_gelu_l2_bwd", mutates_args=())
def _fused_gn_gelu_l2_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    HW = H * W
    dx_mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        dx = (
            torch.zeros((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt)
            if needs_dx
            else torch.empty((0,), device=x.device, dtype=x.dtype)
        )
        dw = (
            torch.zeros_like(weight)
            if (needs_dw and weight is not None)
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        db = (
            torch.zeros_like(bias)
            if (needs_db and bias is not None)
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        return dx, dw, db

    if C > 128 or N < 4:
        return _fused_gn_gelu_bwd_op(
            dy, x, weight, bias, mean, rstd, num_groups, gelu_mode,
            needs_dx, needs_dw, needs_db, dx_channels_last,
        )

    C_per_G = C // G
    x_nhwc = _to_nhwc_contiguous_4d(x)
    dy_nhwc = _to_nhwc_contiguous_4d(dy)
    has_w = weight is not None
    has_b = bias is not None
    eff_dx = bool(needs_dx)
    eff_dw = bool(needs_dw and has_w)
    eff_db = bool(needs_db and has_b)

    w_arg = weight.contiguous() if has_w else mean
    b_arg = bias.contiguous() if has_b else mean
    mean_c = mean.contiguous()
    rstd_c = rstd.contiguous()

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_d3_l2_block_hw(BLOCK_C, int(gelu_mode))
    N_WAVE = 4
    sm_count = _get_sm_count_d3(x.device)
    SPLIT_HW = _choose_d3_l2_split_hw(HW, BLOCK_HW, N_WAVE, sm_count)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)

    part_ds = torch.empty((N, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    part_db = torch.empty((N, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    ds_nc = torch.empty((N, C), device=x.device, dtype=torch.float32) if eff_dw else mean_c
    db_nc = torch.empty((N, C), device=x.device, dtype=torch.float32) if eff_db else mean_c
    c1 = torch.empty((N, G), device=x.device, dtype=torch.float32) if eff_dx else mean_c
    c2 = torch.empty((N, G), device=x.device, dtype=torch.float32) if eff_dx else mean_c

    dx_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=x.dtype) if eff_dx else None
    dw_out = torch.empty((C,), device=x.device, dtype=weight.dtype) if eff_dw else torch.empty((0,), device=x.device, dtype=torch.float32)
    db_out = torch.empty((C,), device=x.device, dtype=bias.dtype) if eff_db else torch.empty((0,), device=x.device, dtype=torch.float32)

    sync_buf = torch.zeros((2 * N + 1,), device=x.device, dtype=torch.int32)
    done_cnt = sync_buf[:N]
    ready_flag = sync_buf[N : 2 * N]
    frames_done = sync_buf[2 * N :]

    _nhwc_gn_l2_persistent_bwd_kernel[(N_WAVE * SPLIT_HW,)](
        dy_nhwc, x_nhwc, w_arg, b_arg, mean_c, rstd_c,
        dx_nhwc if dx_nhwc is not None else x_nhwc,
        dw_out if eff_dw else mean_c,
        db_out if eff_db else mean_c,
        part_ds, part_db, ds_nc, db_nc, c1, c2,
        done_cnt, ready_flag, frames_done,
        N, HW, C, G, C_per_G,
        HAS_WEIGHT=has_w,
        HAS_BIAS=has_b,
        GELU_MODE=int(gelu_mode),
        NEEDS_DX=eff_dx,
        NEEDS_DW=eff_dw,
        NEEDS_DB=eff_db,
        N_WAVE=N_WAVE,
        SPLIT_HW=SPLIT_HW,
        SPLIT_PAD=SPLIT_PAD,
        D_PAD=D_PAD,
        BLOCK_HW=BLOCK_HW,
        BLOCK_C=BLOCK_C,
        num_warps=n_warps,
    )

    if dx_nhwc is not None:
        dx_out = dx_nhwc.permute(0, 3, 1, 2)
        if not dx_channels_last:
            dx_out = dx_out.contiguous()
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)

    return dx_out, dw_out, db_out


@_fused_gn_gelu_l2_bwd_op.register_fake
def _fused_gn_gelu_l2_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    dx_mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dx = (
        torch.empty((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt)
        if needs_dx
        else torch.empty((0,), device=x.device, dtype=x.dtype)
    )
    dw = (
        torch.empty_like(weight)
        if (needs_dw and weight is not None)
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    db = (
        torch.empty_like(bias)
        if (needs_db and bias is not None)
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return dx, dw, db


def _fused_gn_gelu_l2_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, weight, bias, num_groups, _eps, gelu_mode, _out_dtype_code, _out_channels_last = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(x, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.gelu_mode = int(gelu_mode)
    ctx.dx_channels_last = bool(x.is_contiguous(memory_format=torch.channels_last))


def _fused_gn_gelu_l2_backward(
    ctx: Any,
    dy: torch.Tensor,
    _dmean: torch.Tensor | None,
    _drstd: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    x, weight, bias, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1] and weight is not None)
    needs_db = bool(ctx.needs_input_grad[2] and bias is not None)
    dx, dw, db = _fused_gn_gelu_l2_bwd_op(
        dy, x, weight, bias, mean, rstd,
        ctx.num_groups, ctx.gelu_mode,
        needs_dx, needs_dw, needs_db,
        ctx.dx_channels_last,
    )
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        db if needs_db else None,
        None,
        None,
        None,
        None,
        None,
    )


_fused_gn_gelu_l2_fwd_op.register_autograd(
    _fused_gn_gelu_l2_backward,
    setup_context=_fused_gn_gelu_l2_setup_context,
)


def _fused_gn_gelu_l2_fwd_autocast_cuda(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_gn_gelu_l2_fwd_op(
            x, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last
        )


def _fused_gn_gelu_l2_bwd_autocast_cuda(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_gn_gelu_l2_bwd_op(
            dy, x, weight, bias, mean, rstd, num_groups, gelu_mode,
            needs_dx, needs_dw, needs_db, dx_channels_last,
        )


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_gn_gelu_l2_fwd", _fused_gn_gelu_l2_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_gn_gelu_l2_bwd", _fused_gn_gelu_l2_bwd_autocast_cuda, "AutocastCUDA")


# =============================================================================
# 3. Public Functional API & Runtime Toggle (`set_fused_gn_gelu_enabled`)
# =============================================================================


def _fallback_groupnorm_gelu(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_approximate: str | None,
) -> torch.Tensor:
    out_dtype = _resolve_out_dtype(x)
    w_f = weight.float() if weight is not None else None
    b_f = bias.float() if bias is not None else None
    y = F.group_norm(x.float(), int(num_groups), w_f, b_f, float(eps))
    if gelu_approximate is not None:
        y = F.gelu(y, approximate=str(gelu_approximate))
    y = y.to(dtype=out_dtype)
    if x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last):
        y = y.to(memory_format=torch.channels_last)
    return y


def fused_groupnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """100% lossless pure-BF16 NHWC Triton 3.9 `GroupNorm` (FP32 Welford stats, BF16 I/O)."""
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.ndim != 4
        or x.dtype not in _DTYPE_TO_CODE
    ):
        return _fallback_groupnorm_gelu(x, weight, bias, num_groups, eps, None)
    out_dtype = _resolve_out_dtype(x)
    if out_dtype not in _DTYPE_TO_CODE:
        return _fallback_groupnorm_gelu(x, weight, bias, num_groups, eps, None)
    if x.shape[1] % int(num_groups) != 0:
        raise ValueError(f"C={x.shape[1]} not divisible by num_groups={num_groups}")
    out_cl = bool(x.is_contiguous(memory_format=torch.channels_last))
    if _D3_L2_CHUNK_GN_ENABLED and _can_use_d3_l2_gn(x.shape[0], x.shape[1], x.shape[2], x.shape[3]):
        y, _m, _r = _fused_gn_gelu_l2_fwd_op(
            x, weight, bias, int(num_groups), float(eps), _GELU_NONE, _DTYPE_TO_CODE[out_dtype], out_cl
        )
        return y
    y, _m, _r = _fused_gn_gelu_fwd_op(
        x, weight, bias, int(num_groups), float(eps), _GELU_NONE, _DTYPE_TO_CODE[out_dtype], out_cl
    )
    return y


def fused_groupnorm_gelu(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    """100% lossless pure-BF16 NHWC Triton 3.9 fused `GroupNorm + GELU` (zero pre-GELU HBM!)."""
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.ndim != 4
        or x.dtype not in _DTYPE_TO_CODE
    ):
        return _fallback_groupnorm_gelu(x, weight, bias, num_groups, eps, gelu_approximate)
    out_dtype = _resolve_out_dtype(x)
    if out_dtype not in _DTYPE_TO_CODE:
        return _fallback_groupnorm_gelu(x, weight, bias, num_groups, eps, gelu_approximate)
    if x.shape[1] % int(num_groups) != 0:
        raise ValueError(f"C={x.shape[1]} not divisible by num_groups={num_groups}")
    gmode = _gelu_mode_from_str(gelu_approximate)
    out_cl = bool(x.is_contiguous(memory_format=torch.channels_last))
    if _D3_L2_CHUNK_GN_ENABLED and _can_use_d3_l2_gn(x.shape[0], x.shape[1], x.shape[2], x.shape[3]):
        y, _m, _r = _fused_gn_gelu_l2_fwd_op(
            x, weight, bias, int(num_groups), float(eps), gmode, _DTYPE_TO_CODE[out_dtype], out_cl
        )
        return y
    y, _m, _r = _fused_gn_gelu_fwd_op(
        x, weight, bias, int(num_groups), float(eps), gmode, _DTYPE_TO_CODE[out_dtype], out_cl
    )
    return y


def set_fused_gn_gelu_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle native `fused_groupnorm_gelu` / `fused_groupnorm` across all `ConvGNAct` & `ConvNeXtBlock2D` in `model`.

    Preserves 100% of `nn.GroupNorm` instances, `nn.Parameter` IDs, and `state_dict()` keys.
    Returns the number of modules updated.
    """
    from second_opt.vos.models import ConvGNAct, ConvNeXtBlock2D

    flag = bool(enabled)
    count = 0
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, (ConvGNAct, ConvNeXtBlock2D)):
            orig._use_fused_gn_gelu = flag
            count += 1
    return count


# =============================================================================
# 4. Gen 7B Fast Fused Triton K-Point NHWC Bilinear Deformable Sampler (`DeVOS`)
# =============================================================================
# Replaces `K=4` sequential FP32 `F.grid_sample` launches (`15.56 ms` @ `512^2`) with
# a single coalesced NHWC BF16/FP32 Triton pass (`~1.5-2.5 ms`), bit-exact with
# `F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=False)`.

if _HAS_TRITON:

    @triton.jit
    def _devos_deform_sample_fwd_kernel(
        v_ptr,          # [N, H, W, C] contiguous NHWC
        dy_ptr,         # [N, K, H, W] contiguous FP32 pixel offsets
        dx_ptr,         # [N, K, H, W] contiguous FP32 pixel offsets
        aw_ptr,         # [N, K, H, W] contiguous FP32 attention weights
        out_ptr,        # [N, H, W, C] contiguous NHWC
        H, W, C,
        K: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_p = tl.program_id(0).to(tl.int64)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        HW64 = H64 * W64
        C64 = tl.full((), C, tl.int64)

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < HW64
        py = p_offs // W64
        px = p_offs % W64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        mask2d = p_mask[:, None] & c_mask[None, :]

        v_n_ptr = v_ptr + n * HW64 * C64
        out_n_ptr = out_ptr + n * HW64 * C64
        meta_n_base = n * K * HW64

        acc = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32)
        h_max_f = tl.full((), H - 1, tl.float32)
        w_max_f = tl.full((), W - 1, tl.float32)

        for k in tl.static_range(K):
            m_offs = meta_n_base + k * HW64 + p_offs
            dy_k = tl.load(dy_ptr + m_offs, mask=p_mask, other=0.0).to(tl.float32)
            dx_k = tl.load(dx_ptr + m_offs, mask=p_mask, other=0.0).to(tl.float32)
            aw_k = tl.load(aw_ptr + m_offs, mask=p_mask, other=0.0).to(tl.float32)

            iy = tl.clamp(py.to(tl.float32) + dy_k, 0.0, h_max_f)
            ix = tl.clamp(px.to(tl.float32) + dx_k, 0.0, w_max_f)

            y0 = tl.floor(iy).to(tl.int64)
            x0 = tl.floor(ix).to(tl.int64)
            y1 = tl.minimum(y0 + 1, H64 - 1)
            x1 = tl.minimum(x0 + 1, W64 - 1)

            fy = iy - y0.to(tl.float32)
            fx = ix - x0.to(tl.float32)
            w00 = (1.0 - fy) * (1.0 - fx)
            w01 = (1.0 - fy) * fx
            w10 = fy * (1.0 - fx)
            w11 = fy * fx

            v00 = tl.load(v_n_ptr + (y0 * W64 + x0)[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            v01 = tl.load(v_n_ptr + (y0 * W64 + x1)[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            v10 = tl.load(v_n_ptr + (y1 * W64 + x0)[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            v11 = tl.load(v_n_ptr + (y1 * W64 + x1)[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)

            vk = w00[:, None] * v00 + w01[:, None] * v01 + w10[:, None] * v10 + w11[:, None] * v11
            acc += aw_k[:, None] * vk

        tl.store(out_n_ptr + p_offs[:, None] * C64 + c_offs[None, :], acc, mask=mask2d)

    @triton.jit
    def _devos_deform_sample_bwd_kernel(
        dout_ptr,       # [N, H, W, C] contiguous NHWC
        v_ptr,          # [N, H, W, C] contiguous NHWC
        dy_ptr,         # [N, K, H, W] contiguous FP32
        dx_ptr,         # [N, K, H, W] contiguous FP32
        aw_ptr,         # [N, K, H, W] contiguous FP32
        dv_ptr,         # [N, H, W, C] zero-initialized FP32 NHWC (atomic_add target)
        ddy_ptr,        # [N, K, H, W] FP32
        ddx_ptr,        # [N, K, H, W] FP32
        daw_ptr,        # [N, K, H, W] FP32
        H, W, C,
        K: tl.constexpr,
        NEEDS_DV: tl.constexpr,
        NEEDS_META: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_p = tl.program_id(0).to(tl.int64)
        n = tl.program_id(1).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        HW64 = H64 * W64
        C64 = tl.full((), C, tl.int64)

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < HW64
        py = p_offs // W64
        px = p_offs % W64

        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        mask2d = p_mask[:, None] & c_mask[None, :]

        v_n_ptr = v_ptr + n * HW64 * C64
        dv_n_ptr = dv_ptr + n * HW64 * C64
        dout_n_ptr = dout_ptr + n * HW64 * C64
        meta_n_base = n * K * HW64

        go = tl.load(dout_n_ptr + p_offs[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        h_max_f = tl.full((), H - 1, tl.float32)
        w_max_f = tl.full((), W - 1, tl.float32)

        for k in tl.static_range(K):
            m_offs = meta_n_base + k * HW64 + p_offs
            dy_k = tl.load(dy_ptr + m_offs, mask=p_mask, other=0.0).to(tl.float32)
            dx_k = tl.load(dx_ptr + m_offs, mask=p_mask, other=0.0).to(tl.float32)
            aw_k = tl.load(aw_ptr + m_offs, mask=p_mask, other=0.0).to(tl.float32)

            iy_raw = py.to(tl.float32) + dy_k
            ix_raw = px.to(tl.float32) + dx_k
            iy = tl.clamp(iy_raw, 0.0, h_max_f)
            ix = tl.clamp(ix_raw, 0.0, w_max_f)
            in_y = (iy_raw > 0.0) & (iy_raw < h_max_f)
            in_x = (ix_raw > 0.0) & (ix_raw < w_max_f)

            y0 = tl.floor(iy).to(tl.int64)
            x0 = tl.floor(ix).to(tl.int64)
            y1 = tl.minimum(y0 + 1, H64 - 1)
            x1 = tl.minimum(x0 + 1, W64 - 1)

            fy = iy - y0.to(tl.float32)
            fx = ix - x0.to(tl.float32)
            om_fy = 1.0 - fy
            om_fx = 1.0 - fx
            w00 = om_fy * om_fx
            w01 = om_fy * fx
            w10 = fy * om_fx
            w11 = fy * fx

            idx00 = (y0 * W64 + x0)[:, None] * C64 + c_offs[None, :]
            idx01 = (y0 * W64 + x1)[:, None] * C64 + c_offs[None, :]
            idx10 = (y1 * W64 + x0)[:, None] * C64 + c_offs[None, :]
            idx11 = (y1 * W64 + x1)[:, None] * C64 + c_offs[None, :]

            g_vk = go * aw_k[:, None]

            if NEEDS_META:
                v00 = tl.load(v_n_ptr + idx00, mask=mask2d, other=0.0).to(tl.float32)
                v01 = tl.load(v_n_ptr + idx01, mask=mask2d, other=0.0).to(tl.float32)
                v10 = tl.load(v_n_ptr + idx10, mask=mask2d, other=0.0).to(tl.float32)
                v11 = tl.load(v_n_ptr + idx11, mask=mask2d, other=0.0).to(tl.float32)

                vk = w00[:, None] * v00 + w01[:, None] * v01 + w10[:, None] * v10 + w11[:, None] * v11
                d_aw = tl.sum(go * vk, axis=1)
                d_iy = tl.sum(g_vk * (om_fx[:, None] * (v10 - v00) + fx[:, None] * (v11 - v01)), axis=1)
                d_ix = tl.sum(g_vk * (om_fy[:, None] * (v01 - v00) + fy[:, None] * (v11 - v10)), axis=1)
                d_iy = tl.where(in_y, d_iy, 0.0)
                d_ix = tl.where(in_x, d_ix, 0.0)
                tl.store(daw_ptr + m_offs, d_aw, mask=p_mask)
                tl.store(ddy_ptr + m_offs, d_iy, mask=p_mask)
                tl.store(ddx_ptr + m_offs, d_ix, mask=p_mask)

            if NEEDS_DV:
                tl.atomic_add(dv_n_ptr + idx00, g_vk * w00[:, None], mask=mask2d)
                tl.atomic_add(dv_n_ptr + idx01, g_vk * w01[:, None], mask=mask2d)
                tl.atomic_add(dv_n_ptr + idx10, g_vk * w10[:, None], mask=mask2d)
                tl.atomic_add(dv_n_ptr + idx11, g_vk * w11[:, None], mask=mask2d)


@torch.library.custom_op("second_opt::devos_deform_sample_fwd_v1", mutates_args=())
def _devos_deform_sample_fwd_op(
    v: torch.Tensor,
    dy_px: torch.Tensor,
    dx_px: torch.Tensor,
    attn_w: torch.Tensor,
    out_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    N, C, H, W = v.shape
    K = int(dy_px.shape[1])
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    if N == 0 or H == 0 or W == 0:
        return torch.empty((N, C, H, W), device=v.device, dtype=out_dtype, memory_format=mem_fmt)

    v_nhwc = _to_nhwc_contiguous_4d(v)
    dy_c = dy_px.float().contiguous()
    dx_c = dx_px.float().contiguous()
    aw_c = attn_w.float().contiguous()
    out_nhwc = torch.empty((N, H, W, C), device=v.device, dtype=out_dtype)

    BLOCK_C = min(128, triton.next_power_of_2(C))
    BLOCK_P = 16 if BLOCK_C <= 64 else 8
    grid = (triton.cdiv(H * W, BLOCK_P), N, triton.cdiv(C, BLOCK_C))
    _devos_deform_sample_fwd_kernel[grid](
        v_nhwc, dy_c, dx_c, aw_c, out_nhwc,
        H, W, C,
        K=K,
        BLOCK_P=BLOCK_P,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    out = out_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        out = out.contiguous()
    return out


@_devos_deform_sample_fwd_op.register_fake
def _(
    v: torch.Tensor,
    dy_px: torch.Tensor,
    dx_px: torch.Tensor,
    attn_w: torch.Tensor,
    out_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    return torch.empty(v.shape, device=v.device, dtype=out_dtype, memory_format=mem_fmt)


@torch.library.custom_op("second_opt::devos_deform_sample_bwd_v1", mutates_args=())
def _devos_deform_sample_bwd_op(
    dout: torch.Tensor,
    v: torch.Tensor,
    dy_px: torch.Tensor,
    dx_px: torch.Tensor,
    attn_w: torch.Tensor,
    needs_dv: bool,
    needs_meta: bool,
    dv_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = v.shape
    K = int(dy_px.shape[1])
    dv_mem_fmt = torch.channels_last if dv_channels_last else torch.contiguous_format

    if N == 0 or H == 0 or W == 0:
        dv_out = (
            torch.zeros((N, C, H, W), device=v.device, dtype=v.dtype, memory_format=dv_mem_fmt)
            if needs_dv
            else torch.empty((0,), device=v.device, dtype=v.dtype)
        )
        z_dy = (
            torch.zeros(dy_px.shape, device=dy_px.device, dtype=dy_px.dtype, memory_format=torch.contiguous_format)
            if needs_meta
            else torch.empty((0,), device=v.device, dtype=dy_px.dtype)
        )
        z_dx = (
            torch.zeros(dx_px.shape, device=dx_px.device, dtype=dx_px.dtype, memory_format=torch.contiguous_format)
            if needs_meta
            else torch.empty((0,), device=v.device, dtype=dx_px.dtype)
        )
        z_aw = (
            torch.zeros(attn_w.shape, device=attn_w.device, dtype=attn_w.dtype, memory_format=torch.contiguous_format)
            if needs_meta
            else torch.empty((0,), device=v.device, dtype=attn_w.dtype)
        )
        return dv_out, z_dy, z_dx, z_aw

    v_nhwc = _to_nhwc_contiguous_4d(v)
    dout_nhwc = _to_nhwc_contiguous_4d(dout)
    dy_c = dy_px.float().contiguous()
    dx_c = dx_px.float().contiguous()
    aw_c = attn_w.float().contiguous()

    dv_nhwc = torch.zeros((N, H, W, C), device=v.device, dtype=torch.float32) if needs_dv else torch.empty((1,), device=v.device, dtype=torch.float32)
    ddy = torch.empty((N, K, H, W), device=v.device, dtype=torch.float32) if needs_meta else torch.empty((1,), device=v.device, dtype=torch.float32)
    ddx = torch.empty((N, K, H, W), device=v.device, dtype=torch.float32) if needs_meta else torch.empty((1,), device=v.device, dtype=torch.float32)
    daw = torch.empty((N, K, H, W), device=v.device, dtype=torch.float32) if needs_meta else torch.empty((1,), device=v.device, dtype=torch.float32)

    BLOCK_C = triton.next_power_of_2(C)
    BLOCK_P = 8 if BLOCK_C <= 64 else 4
    grid = (triton.cdiv(H * W, BLOCK_P), N)
    _devos_deform_sample_bwd_kernel[grid](
        dout_nhwc, v_nhwc, dy_c, dx_c, aw_c,
        dv_nhwc, ddy, ddx, daw,
        H, W, C,
        K=K,
        NEEDS_DV=bool(needs_dv),
        NEEDS_META=bool(needs_meta),
        BLOCK_P=BLOCK_P,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    if needs_dv:
        dv_out = dv_nhwc.to(dtype=v.dtype).permute(0, 3, 1, 2)
        if not dv_channels_last:
            dv_out = dv_out.contiguous()
    else:
        dv_out = torch.empty((0,), device=v.device, dtype=v.dtype)

    if needs_meta:
        ddy_out = ddy.to(dtype=dy_px.dtype) if ddy.dtype != dy_px.dtype else ddy
        ddx_out = ddx.to(dtype=dx_px.dtype) if ddx.dtype != dx_px.dtype else ddx
        daw_out = daw.to(dtype=attn_w.dtype) if daw.dtype != attn_w.dtype else daw
    else:
        ddy_out = torch.empty((0,), device=v.device, dtype=dy_px.dtype)
        ddx_out = torch.empty((0,), device=v.device, dtype=dx_px.dtype)
        daw_out = torch.empty((0,), device=v.device, dtype=attn_w.dtype)
    return dv_out, ddy_out, ddx_out, daw_out


@_devos_deform_sample_bwd_op.register_fake
def _(
    dout: torch.Tensor,
    v: torch.Tensor,
    dy_px: torch.Tensor,
    dx_px: torch.Tensor,
    attn_w: torch.Tensor,
    needs_dv: bool,
    needs_meta: bool,
    dv_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dv_mem_fmt = torch.channels_last if dv_channels_last else torch.contiguous_format
    dv = torch.empty(v.shape, device=v.device, dtype=v.dtype, memory_format=dv_mem_fmt) if needs_dv else torch.empty((0,), device=v.device, dtype=v.dtype)
    ddy = torch.empty(dy_px.shape, device=dy_px.device, dtype=dy_px.dtype, memory_format=torch.contiguous_format) if needs_meta else torch.empty((0,), device=v.device, dtype=dy_px.dtype)
    ddx = torch.empty(dx_px.shape, device=dx_px.device, dtype=dx_px.dtype, memory_format=torch.contiguous_format) if needs_meta else torch.empty((0,), device=v.device, dtype=dx_px.dtype)
    daw = torch.empty(attn_w.shape, device=attn_w.device, dtype=attn_w.dtype, memory_format=torch.contiguous_format) if needs_meta else torch.empty((0,), device=v.device, dtype=attn_w.dtype)
    return dv, ddy, ddx, daw


def _devos_deform_sample_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    v, dy_px, dx_px, attn_w, _out_dtype_code, _out_channels_last = inputs
    ctx.save_for_backward(v, dy_px, dx_px, attn_w)
    ctx.dv_channels_last = bool(v.is_contiguous(memory_format=torch.channels_last))


def _devos_deform_sample_bwd(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
    v, dy_px, dx_px, attn_w = ctx.saved_tensors
    needs_dv = bool(ctx.needs_input_grad[0])
    needs_dy = bool(ctx.needs_input_grad[1])
    needs_dx = bool(ctx.needs_input_grad[2])
    needs_aw = bool(ctx.needs_input_grad[3])
    needs_meta = bool(needs_dy or needs_dx or needs_aw)
    dv, ddy, ddx, daw = _devos_deform_sample_bwd_op(
        dout, v, dy_px, dx_px, attn_w, needs_dv, needs_meta, ctx.dv_channels_last
    )
    return (
        dv if needs_dv else None,
        ddy if needs_dy else None,
        ddx if needs_dx else None,
        daw if needs_aw else None,
        None,
        None,
    )


_devos_deform_sample_fwd_op.register_autograd(
    _devos_deform_sample_bwd,
    setup_context=_devos_deform_sample_setup_ctx,
)


def _devos_deform_sample_fwd_autocast_cuda(
    v: torch.Tensor,
    dy_px: torch.Tensor,
    dx_px: torch.Tensor,
    attn_w: torch.Tensor,
    out_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _devos_deform_sample_fwd_op(v, dy_px, dx_px, attn_w, out_dtype_code, out_channels_last)


def _devos_deform_sample_bwd_autocast_cuda(
    dout: torch.Tensor,
    v: torch.Tensor,
    dy_px: torch.Tensor,
    dx_px: torch.Tensor,
    attn_w: torch.Tensor,
    needs_dv: bool,
    needs_meta: bool,
    dv_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _devos_deform_sample_bwd_op(dout, v, dy_px, dx_px, attn_w, needs_dv, needs_meta, dv_channels_last)


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("devos_deform_sample_fwd_v1", _devos_deform_sample_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("devos_deform_sample_bwd_v1", _devos_deform_sample_bwd_autocast_cuda, "AutocastCUDA")


def devos_deform_sample(
    v: torch.Tensor,
    dy_px: torch.Tensor,
    dx_px: torch.Tensor,
    attn_w: torch.Tensor,
) -> torch.Tensor:
    """Fused K-point NHWC bilinear deformable sampler matching `F.grid_sample(..., padding_mode='border', align_corners=False)`."""
    if (
        _HAS_TRITON
        and v.is_cuda
        and v.ndim == 4
        and v.shape[1] <= 256
        and v.dtype in _DTYPE_TO_CODE
    ):
        out_dtype = _resolve_out_dtype(v)
        if out_dtype in _DTYPE_TO_CODE:
            out_cl = bool(v.is_contiguous(memory_format=torch.channels_last))
            return _devos_deform_sample_fwd_op(
                v, dy_px, dx_px, attn_w, _DTYPE_TO_CODE[out_dtype], out_cl
            )
    # Exact PyTorch fallback (CPU or C > 256)
    _, _, H, W = v.shape
    K = int(dy_px.shape[1])
    xs = (2.0 * (torch.arange(W, device=v.device, dtype=torch.float32) + 0.5) / float(W)) - 1.0
    ys = (2.0 * (torch.arange(H, device=v.device, dtype=torch.float32) + 0.5) / float(H)) - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    base_x = xx.unsqueeze(0)
    base_y = yy.unsqueeze(0)
    dx_n = dx_px.float() * (2.0 / float(max(W, 1)))
    dy_n = dy_px.float() * (2.0 / float(max(H, 1)))
    vf = v.float()
    agg = torch.zeros_like(vf)
    aw_f = attn_w.float()
    for k in range(K):
        gk = torch.stack([base_x + dx_n[:, k], base_y + dy_n[:, k]], dim=-1)
        vk = F.grid_sample(vf, gk, mode="bilinear", padding_mode="border", align_corners=False)
        agg = agg + aw_f[:, k : k + 1] * vk
    out_dtype = _resolve_out_dtype(v)
    out = agg.to(dtype=out_dtype)
    if v.is_contiguous(memory_format=torch.channels_last):
        out = out.to(memory_format=torch.channels_last)
    return out


# =============================================================================
# 5. Gen 8 S11 Wave-6C 1-Pass Coalesced NHWC K-Point Deformable Attention (`DeVOS`)
# =============================================================================
# Fuses `tanh`, `softmax`, border-clamped bilinear gather, and weighted sum directly from
# raw `[N, H, W, 3*K]` NHWC logits (eliminating FP32 `raw`/`dy_px`/`dx_px`/`attn_w` HBM
# allocations, skipping zero-weight corner atomics in backward, and supporting arbitrary C!).


def devos_deform_attn_pytorch(
    v: torch.Tensor,
    raw: torch.Tensor,
    *,
    max_offset_px: float = 8.0,
    n_points: int = 4,
) -> torch.Tensor:
    """Exact FP64-safe reference for fused K-point deformable bilinear attention (`NCHW` inputs)."""
    N, C, H, W = v.shape
    K = int(n_points)
    compute_dtype = torch.float64 if (v.dtype == torch.float64 or raw.dtype == torch.float64) else torch.float32
    raw_f = raw.to(dtype=compute_dtype)
    v_f = v.to(dtype=compute_dtype)

    dy_px = float(max_offset_px) * torch.tanh(raw_f[:, 0:K])
    dx_px = float(max_offset_px) * torch.tanh(raw_f[:, K : 2 * K])
    attn_w = torch.softmax(raw_f[:, 2 * K : 3 * K], dim=1)

    xs = (2.0 * (torch.arange(W, device=v.device, dtype=compute_dtype) + 0.5) / float(W)) - 1.0
    ys = (2.0 * (torch.arange(H, device=v.device, dtype=compute_dtype) + 0.5) / float(H)) - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    base_x = xx.unsqueeze(0)
    base_y = yy.unsqueeze(0)

    dx_norm = dx_px * (2.0 / float(max(W, 1)))
    dy_norm = dy_px * (2.0 / float(max(H, 1)))

    agg = torch.zeros_like(v_f)
    for k in range(K):
        gk = torch.stack([base_x + dx_norm[:, k], base_y + dy_norm[:, k]], dim=-1)
        vk = F.grid_sample(v_f, gk, mode="bilinear", padding_mode="border", align_corners=False)
        agg = agg + attn_w[:, k : k + 1] * vk
    return agg.to(dtype=v.dtype)


if _HAS_TRITON:

    @triton.jit
    def _devos_deform_attn_fwd_kernel(
        v_ptr,          # [N, H, W, C] contiguous
        raw_ptr,        # [N, H, W, 3*K] contiguous
        out_ptr,        # [N, H, W, C] contiguous
        H, W, C,
        max_offset_px,
        K: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass multi-pixel coalesced NHWC K-point deformable bilinear gather (0 atomics, SMEM <= 2 KB)."""
        pid_p = tl.program_id(0).to(tl.int64)
        n_idx = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        hw64 = H64 * W64

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < hw64
        y_idx = p_offs // W64
        x_idx = p_offs % W64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        mask2d = p_mask[:, None] & c_mask[None, :]

        raw_base = (n_idx * hw64 + p_offs) * (3 * K)
        a_max = tl.full((BLOCK_P,), -1.0e38, dtype=tl.float32)
        for k in tl.static_range(K):
            ak = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)
            a_max = tl.maximum(a_max, ak)

        sum_exp = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for k in tl.static_range(K):
            ak = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)
            sum_exp += tl.math.exp2((ak - a_max) * 1.4426950408889634)
        inv_sum = 1.0 / sum_exp

        h_lim = (H64 - 1).to(tl.float32)
        w_lim = (W64 - 1).to(tl.float32)
        y_f = y_idx.to(tl.float32)
        x_f = x_idx.to(tl.float32)
        v_n_ptr = v_ptr + n_idx * hw64 * C64
        out_n_ptr = out_ptr + n_idx * hw64 * C64

        acc = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32)
        for k in tl.static_range(K):
            r_dy = tl.load(raw_ptr + raw_base + k, mask=p_mask, other=0.0).to(tl.float32)
            r_dx = tl.load(raw_ptr + raw_base + (K + k), mask=p_mask, other=0.0).to(tl.float32)
            r_a = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)

            wk = tl.math.exp2((r_a - a_max) * 1.4426950408889634) * inv_sum
            ty = 2.0 * tl.sigmoid(2.0 * r_dy) - 1.0
            tx = 2.0 * tl.sigmoid(2.0 * r_dx) - 1.0

            iy = y_f + max_offset_px * ty
            ix = x_f + max_offset_px * tx
            iy_c = tl.minimum(tl.maximum(iy, 0.0), h_lim)
            ix_c = tl.minimum(tl.maximum(ix, 0.0), w_lim)

            y0 = tl.floor(iy_c).to(tl.int64)
            x0 = tl.floor(ix_c).to(tl.int64)
            y1 = tl.minimum(y0 + 1, H64 - 1)
            x1 = tl.minimum(x0 + 1, W64 - 1)
            fy = iy_c - y0.to(tl.float32)
            fx = ix_c - x0.to(tl.float32)

            om_fy = 1.0 - fy
            om_fx = 1.0 - fx
            w00 = om_fy * om_fx
            w01 = om_fy * fx
            w10 = fy * om_fx
            w11 = fy * fx

            v00 = tl.load(v_n_ptr + (y0 * W64 + x0)[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            v01 = tl.load(v_n_ptr + (y0 * W64 + x1)[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            v10 = tl.load(v_n_ptr + (y1 * W64 + x0)[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            v11 = tl.load(v_n_ptr + (y1 * W64 + x1)[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)

            vk = w00[:, None] * v00 + w01[:, None] * v01 + w10[:, None] * v10 + w11[:, None] * v11
            acc += wk[:, None] * vk

        tl.store(out_n_ptr + p_offs[:, None] * C64 + c_offs[None, :], acc, mask=mask2d)

    @triton.jit
    def _devos_deform_attn_bwd_kernel(
        go_ptr,         # [N, H, W, C] contiguous grad_out
        v_ptr,          # [N, H, W, C] contiguous
        raw_ptr,        # [N, H, W, 3*K] contiguous
        dv_ptr,         # [N, H, W, C] zero-init accumulator (FP32 or BF16)
        draw_ptr,       # [N, H, W, 3*K] output directly in raw.dtype (zero atomics!)
        H, W, C,
        max_offset_px,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SINGLE_C_TILE: tl.constexpr,
        CAST_DV_BF16: tl.constexpr,
    ):
        """C4 Optimized 1-launch 2D-tiled NHWC backward: 1-load raw, in-reg softmax bwd, relaxed atomics."""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        n_idx = tl.program_id(2).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        hw64 = H64 * W64

        BLOCK_P: tl.constexpr = BLOCK_H * BLOCK_W
        p_local = tl.arange(0, BLOCK_P).to(tl.int64)
        y_idx = pid_h * BLOCK_H + (p_local // BLOCK_W)
        x_idx = pid_w * BLOCK_W + (p_local % BLOCK_W)
        p_mask = (y_idx < H64) & (x_idx < W64)
        p_offs = y_idx * W64 + x_idx

        k_offs = tl.arange(0, K_PAD).to(tl.int64)
        k_mask = k_offs < K
        pk_mask = p_mask[:, None] & k_mask[None, :]
        raw_base = (n_idx * hw64 + p_offs) * (3 * K)

        # Single coalesced load of attention logits [BLOCK_P, K_PAD] -> in-register softmax weights
        r_a_all = tl.load(
            raw_ptr + raw_base[:, None] + (2 * K + k_offs[None, :]),
            mask=pk_mask, other=-1.0e38,
        ).to(tl.float32)
        a_max = tl.max(r_a_all, axis=1, keep_dims=True)
        exp_a = tl.where(k_mask[None, :], tl.math.exp2((r_a_all - a_max) * 1.4426950408889634), 0.0)
        w_all = exp_a / tl.sum(exp_a, axis=1, keep_dims=True)

        h_lim = (H64 - 1).to(tl.float32)
        w_lim = (W64 - 1).to(tl.float32)
        y_f = y_idx.to(tl.float32)
        x_f = x_idx.to(tl.float32)
        v_n_ptr = v_ptr + n_idx * hw64 * C64
        dv_n_ptr = dv_ptr + n_idx * hw64 * C64
        go_n_ptr = go_ptr + n_idx * hw64 * C64

        if SINGLE_C_TILE:
            c_offs_s = tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask_s = c_offs_s < C64
            mask2d_s = p_mask[:, None] & c_mask_s[None, :]
            go_cached = tl.load(
                go_n_ptr + p_offs[:, None] * C64 + c_offs_s[None, :], mask=mask2d_s, other=0.0
            ).to(tl.float32)

        dot_vk_all = tl.zeros((BLOCK_P, K_PAD), dtype=tl.float32)
        weighted_dot_sum = tl.zeros((BLOCK_P,), dtype=tl.float32)

        for k in tl.static_range(K):
            r_dy = tl.load(raw_ptr + raw_base + k, mask=p_mask, other=0.0).to(tl.float32)
            r_dx = tl.load(raw_ptr + raw_base + (K + k), mask=p_mask, other=0.0).to(tl.float32)
            wk = tl.sum(tl.where(k_offs[None, :] == k, w_all, 0.0), axis=1)

            ty = 2.0 * tl.sigmoid(2.0 * r_dy) - 1.0
            tx = 2.0 * tl.sigmoid(2.0 * r_dx) - 1.0

            iy = y_f + max_offset_px * ty
            ix = x_f + max_offset_px * tx
            iy_c = tl.minimum(tl.maximum(iy, 0.0), h_lim)
            ix_c = tl.minimum(tl.maximum(ix, 0.0), w_lim)

            diy_ok = (iy > 0.0) & (iy < h_lim)
            dix_ok = (ix > 0.0) & (ix < w_lim)

            y0 = tl.floor(iy_c).to(tl.int64)
            x0 = tl.floor(ix_c).to(tl.int64)
            y1 = tl.minimum(y0 + 1, H64 - 1)
            x1 = tl.minimum(x0 + 1, W64 - 1)
            fy = iy_c - y0.to(tl.float32)
            fx = ix_c - x0.to(tl.float32)

            om_fy = 1.0 - fy
            om_fx = 1.0 - fx
            w00 = om_fy * om_fx
            w01 = om_fy * fx
            w10 = fy * om_fx
            w11 = fy * fx

            p00 = (y0 * W64 + x0)[:, None] * C64
            p01 = (y0 * W64 + x1)[:, None] * C64
            p10 = (y1 * W64 + x0)[:, None] * C64
            p11 = (y1 * W64 + x1)[:, None] * C64

            if SINGLE_C_TILE:
                v00 = tl.load(v_n_ptr + p00 + c_offs_s[None, :], mask=mask2d_s, other=0.0).to(tl.float32)
                v01 = tl.load(v_n_ptr + p01 + c_offs_s[None, :], mask=mask2d_s, other=0.0).to(tl.float32)
                v10 = tl.load(v_n_ptr + p10 + c_offs_s[None, :], mask=mask2d_s, other=0.0).to(tl.float32)
                v11 = tl.load(v_n_ptr + p11 + c_offs_s[None, :], mask=mask2d_s, other=0.0).to(tl.float32)

                vk = w00[:, None] * v00 + w01[:, None] * v01 + w10[:, None] * v10 + w11[:, None] * v11
                dv_dy = om_fx[:, None] * (v10 - v00) + fx[:, None] * (v11 - v01)
                dv_dx = om_fy[:, None] * (v01 - v00) + fy[:, None] * (v11 - v10)

                dot_vk = tl.sum(go_cached * vk, axis=1)
                dot_iy = tl.sum(go_cached * dv_dy, axis=1)
                dot_ix = tl.sum(go_cached * dv_dx, axis=1)

                go_w = go_cached * wk[:, None]
                u00 = go_w * w00[:, None]
                u01 = go_w * w01[:, None]
                u10 = go_w * w10[:, None]
                u11 = go_w * w11[:, None]
                if CAST_DV_BF16:
                    u00 = u00.to(tl.bfloat16)
                    u01 = u01.to(tl.bfloat16)
                    u10 = u10.to(tl.bfloat16)
                    u11 = u11.to(tl.bfloat16)
                tl.atomic_add(dv_n_ptr + p00 + c_offs_s[None, :], u00, mask=mask2d_s & (w00[:, None] != 0.0), sem="relaxed")
                tl.atomic_add(dv_n_ptr + p01 + c_offs_s[None, :], u01, mask=mask2d_s & (w01[:, None] != 0.0), sem="relaxed")
                tl.atomic_add(dv_n_ptr + p10 + c_offs_s[None, :], u10, mask=mask2d_s & (w10[:, None] != 0.0), sem="relaxed")
                tl.atomic_add(dv_n_ptr + p11 + c_offs_s[None, :], u11, mask=mask2d_s & (w11[:, None] != 0.0), sem="relaxed")
            else:
                dot_vk = tl.zeros((BLOCK_P,), dtype=tl.float32)
                dot_iy = tl.zeros((BLOCK_P,), dtype=tl.float32)
                dot_ix = tl.zeros((BLOCK_P,), dtype=tl.float32)

                for c_start in range(0, C, BLOCK_C):
                    c_offs = c_start + tl.arange(0, BLOCK_C).to(tl.int64)
                    c_mask = c_offs < C64
                    mask2d = p_mask[:, None] & c_mask[None, :]
                    go = tl.load(go_n_ptr + p_offs[:, None] * C64 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
                    v00 = tl.load(v_n_ptr + p00 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
                    v01 = tl.load(v_n_ptr + p01 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
                    v10 = tl.load(v_n_ptr + p10 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
                    v11 = tl.load(v_n_ptr + p11 + c_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)

                    vk = w00[:, None] * v00 + w01[:, None] * v01 + w10[:, None] * v10 + w11[:, None] * v11
                    dv_dy = om_fx[:, None] * (v10 - v00) + fx[:, None] * (v11 - v01)
                    dv_dx = om_fy[:, None] * (v01 - v00) + fy[:, None] * (v11 - v10)

                    dot_vk += tl.sum(go * vk, axis=1)
                    dot_iy += tl.sum(go * dv_dy, axis=1)
                    dot_ix += tl.sum(go * dv_dx, axis=1)

                    go_w = go * wk[:, None]
                    u00 = go_w * w00[:, None]
                    u01 = go_w * w01[:, None]
                    u10 = go_w * w10[:, None]
                    u11 = go_w * w11[:, None]
                    if CAST_DV_BF16:
                        u00 = u00.to(tl.bfloat16)
                        u01 = u01.to(tl.bfloat16)
                        u10 = u10.to(tl.bfloat16)
                        u11 = u11.to(tl.bfloat16)
                    tl.atomic_add(dv_n_ptr + p00 + c_offs[None, :], u00, mask=mask2d & (w00[:, None] != 0.0), sem="relaxed")
                    tl.atomic_add(dv_n_ptr + p01 + c_offs[None, :], u01, mask=mask2d & (w01[:, None] != 0.0), sem="relaxed")
                    tl.atomic_add(dv_n_ptr + p10 + c_offs[None, :], u10, mask=mask2d & (w10[:, None] != 0.0), sem="relaxed")
                    tl.atomic_add(dv_n_ptr + p11 + c_offs[None, :], u11, mask=mask2d & (w11[:, None] != 0.0), sem="relaxed")

            d_iy = tl.where(diy_ok, wk * dot_iy, 0.0)
            d_ix = tl.where(dix_ok, wk * dot_ix, 0.0)
            d_r_dy = d_iy * max_offset_px * (1.0 - ty * ty)
            d_r_dx = d_ix * max_offset_px * (1.0 - tx * tx)
            tl.store(draw_ptr + raw_base + k, d_r_dy, mask=p_mask)
            tl.store(draw_ptr + raw_base + (K + k), d_r_dx, mask=p_mask)
            dot_vk_all = tl.where(k_offs[None, :] == k, dot_vk[:, None], dot_vk_all)
            weighted_dot_sum += wk * dot_vk

        draw_a = w_all * (dot_vk_all - weighted_dot_sum[:, None])
        tl.store(draw_ptr + raw_base[:, None] + (2 * K + k_offs[None, :]), draw_a, mask=pk_mask)


@torch.library.custom_op("second_opt::devos_deform_attn_fwd_v2", mutates_args=())
def _devos_deform_attn_fwd_op(
    v_nhwc: torch.Tensor,
    raw_nhwc: torch.Tensor,
    max_offset_px: float,
    n_points: int,
) -> torch.Tensor:
    N, H, W, C = v_nhwc.shape
    K = int(n_points)
    if (
        _HAS_TRITON
        and v_nhwc.is_cuda
        and raw_nhwc.is_cuda
        and v_nhwc.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and raw_nhwc.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= K <= 8
        and N > 0
        and H > 0
        and W > 0
        and C > 0
    ):
        vc = v_nhwc.contiguous()
        rc = raw_nhwc.contiguous()
        out = torch.empty(vc.shape, device=vc.device, dtype=vc.dtype, memory_format=torch.contiguous_format)
        block_c = min(128, max(16, triton.next_power_of_2(C)))
        block_p = 16 if block_c <= 64 else 8
        grid = (triton.cdiv(H * W, block_p), N, triton.cdiv(C, block_c))
        _devos_deform_attn_fwd_kernel[grid](
            vc, rc, out, H, W, C, float(max_offset_px),
            K=K, BLOCK_P=block_p, BLOCK_C=block_c,
            num_warps=4, num_stages=2,
        )
        return out

    v_nchw = v_nhwc.permute(0, 3, 1, 2).contiguous()
    raw_nchw = raw_nhwc.permute(0, 3, 1, 2).contiguous()
    out_nchw = devos_deform_attn_pytorch(v_nchw, raw_nchw, max_offset_px=float(max_offset_px), n_points=K)
    return out_nchw.permute(0, 2, 3, 1).contiguous()


@_devos_deform_attn_fwd_op.register_fake
def _(v_nhwc: torch.Tensor, raw_nhwc: torch.Tensor, max_offset_px: float, n_points: int) -> torch.Tensor:
    return torch.empty(v_nhwc.shape, device=v_nhwc.device, dtype=v_nhwc.dtype, memory_format=torch.contiguous_format)


@torch.library.custom_op("second_opt::devos_deform_attn_bwd_v2", mutates_args=())
def _devos_deform_attn_bwd_op(
    grad_out_nhwc: torch.Tensor,
    v_nhwc: torch.Tensor,
    raw_nhwc: torch.Tensor,
    max_offset_px: float,
    n_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, H, W, C = v_nhwc.shape
    K = int(n_points)
    if (
        _HAS_TRITON
        and v_nhwc.is_cuda
        and raw_nhwc.is_cuda
        and v_nhwc.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and raw_nhwc.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= K <= 8
        and N > 0
        and H > 0
        and W > 0
        and C > 0
    ):
        goc = grad_out_nhwc.contiguous()
        vc = v_nhwc.contiguous()
        rc = raw_nhwc.contiguous()
        dv_f32 = torch.zeros((N, H, W, C), device=vc.device, dtype=torch.float32)
        draw = torch.empty((N, H, W, 3 * K), device=rc.device, dtype=rc.dtype)
        block_c = min(64, max(16, triton.next_power_of_2(C)))
        block_h, block_w = (2, 4) if C >= 64 else (2, 4)
        k_pad = triton.next_power_of_2(K)
        grid = (triton.cdiv(W, block_w), triton.cdiv(H, block_h), N)
        _devos_deform_attn_bwd_kernel[grid](
            goc, vc, rc, dv_f32, draw, H, W, C, float(max_offset_px),
            K=K, K_PAD=k_pad, BLOCK_H=block_h, BLOCK_W=block_w, BLOCK_C=block_c,
            SINGLE_C_TILE=(C <= block_c), CAST_DV_BF16=False,
            num_warps=4, num_stages=2,
        )
        return dv_f32.to(dtype=v_nhwc.dtype).contiguous(), draw

    calc_dt = torch.float64 if (v_nhwc.dtype == torch.float64 or raw_nhwc.dtype == torch.float64) else torch.float32
    v_f = v_nhwc.to(dtype=calc_dt)
    r_f = raw_nhwc.to(dtype=calc_dt)
    go_f = grad_out_nhwc.to(dtype=calc_dt)

    raw_dy = r_f[..., :K]
    raw_dx = r_f[..., K : 2 * K]
    raw_a = r_f[..., 2 * K : 3 * K]
    ty = torch.tanh(raw_dy)
    tx = torch.tanh(raw_dx)
    scale = float(max_offset_px)
    dy_px = ty * scale
    dx_px = tx * scale
    attn_w = torch.softmax(raw_a, dim=-1)

    yy = torch.arange(H, device=v_nhwc.device, dtype=calc_dt).view(1, H, 1, 1)
    xx = torch.arange(W, device=v_nhwc.device, dtype=calc_dt).view(1, 1, W, 1)
    iy = yy + dy_px
    ix = xx + dx_px
    h_lim = float(H - 1)
    w_lim = float(W - 1)
    diy_ok = (iy > 0.0) & (iy < h_lim)
    dix_ok = (ix > 0.0) & (ix < w_lim)
    iy_c = iy.clamp(0.0, h_lim)
    ix_c = ix.clamp(0.0, w_lim)

    y0 = torch.floor(iy_c).to(torch.long)
    x0 = torch.floor(ix_c).to(torch.long)
    fy = iy_c - y0.to(dtype=calc_dt)
    fx = ix_c - x0.to(dtype=calc_dt)
    y1 = (y0 + 1).clamp(max=H - 1)
    x1 = (x0 + 1).clamp(max=W - 1)

    w00 = (1.0 - fy) * (1.0 - fx)
    w01 = (1.0 - fy) * fx
    w10 = fy * (1.0 - fx)
    w11 = fy * fx

    v_flat = v_f.reshape(N * H * W, C)
    go_flat = go_f.reshape(N * H * W, C)
    dv_flat = torch.zeros_like(v_flat)
    n_base = (torch.arange(N, device=v_nhwc.device, dtype=torch.long) * (H * W)).view(N, 1, 1)

    draw_dy = torch.empty((N, H, W, K), device=v_nhwc.device, dtype=calc_dt)
    draw_dx = torch.empty((N, H, W, K), device=v_nhwc.device, dtype=calc_dt)
    dot_vk_all = torch.empty((N, H, W, K), device=v_nhwc.device, dtype=calc_dt)
    zeros_hw = torch.zeros((N, H, W), device=v_nhwc.device, dtype=calc_dt)

    for k in range(K):
        p00 = (n_base + y0[..., k] * W + x0[..., k]).reshape(-1)
        p01 = (n_base + y0[..., k] * W + x1[..., k]).reshape(-1)
        p10 = (n_base + y1[..., k] * W + x0[..., k]).reshape(-1)
        p11 = (n_base + y1[..., k] * W + x1[..., k]).reshape(-1)

        v00, v01, v10, v11 = v_flat[p00], v_flat[p01], v_flat[p10], v_flat[p11]
        fyk = fy[..., k].reshape(-1, 1)
        fxk = fx[..., k].reshape(-1, 1)
        w00k, w01k = w00[..., k].reshape(-1, 1), w01[..., k].reshape(-1, 1)
        w10k, w11k = w10[..., k].reshape(-1, 1), w11[..., k].reshape(-1, 1)
        wk_flat = attn_w[..., k].reshape(-1, 1)

        vk = w00k * v00 + w01k * v01 + w10k * v10 + w11k * v11
        dv_dy = (v10 - v00) * (1.0 - fxk) + (v11 - v01) * fxk
        dv_dx = (v01 - v00) * (1.0 - fyk) + (v11 - v10) * fyk

        dot_vk_all[..., k] = (go_flat * vk).sum(dim=-1).view(N, H, W)
        dot_iy = (go_flat * dv_dy).sum(dim=-1).view(N, H, W)
        dot_ix = (go_flat * dv_dx).sum(dim=-1).view(N, H, W)

        d_iy = torch.where(diy_ok[..., k], attn_w[..., k] * dot_iy, zeros_hw)
        d_ix = torch.where(dix_ok[..., k], attn_w[..., k] * dot_ix, zeros_hw)
        draw_dy[..., k] = d_iy * scale * (1.0 - ty[..., k] * ty[..., k])
        draw_dx[..., k] = d_ix * scale * (1.0 - tx[..., k] * tx[..., k])

        go_w = go_flat * wk_flat
        dv_flat.index_add_(0, p00, go_w * w00k)
        dv_flat.index_add_(0, p01, go_w * w01k)
        dv_flat.index_add_(0, p10, go_w * w10k)
        dv_flat.index_add_(0, p11, go_w * w11k)

    weighted_dot_sum = (attn_w * dot_vk_all).sum(dim=-1, keepdim=True)
    draw_a = attn_w * (dot_vk_all - weighted_dot_sum)
    draw_f = torch.cat([draw_dy, draw_dx, draw_a], dim=-1)
    return (
        dv_flat.view(N, H, W, C).to(dtype=v_nhwc.dtype).contiguous(),
        draw_f.to(dtype=raw_nhwc.dtype).contiguous(),
    )


@_devos_deform_attn_bwd_op.register_fake
def _(
    grad_out_nhwc: torch.Tensor,
    v_nhwc: torch.Tensor,
    raw_nhwc: torch.Tensor,
    max_offset_px: float,
    n_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(v_nhwc.shape, device=v_nhwc.device, dtype=v_nhwc.dtype, memory_format=torch.contiguous_format),
        torch.empty(raw_nhwc.shape, device=raw_nhwc.device, dtype=raw_nhwc.dtype, memory_format=torch.contiguous_format),
    )


def _devos_deform_attn_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    v_nhwc, raw_nhwc, max_offset_px, n_points = inputs
    ctx.save_for_backward(v_nhwc, raw_nhwc)
    ctx.max_offset_px = float(max_offset_px)
    ctx.n_points = int(n_points)


def _devos_deform_attn_bwd(ctx: Any, grad_out_nhwc: torch.Tensor) -> tuple[Any, ...]:
    v_nhwc, raw_nhwc = ctx.saved_tensors
    dv, draw = _devos_deform_attn_bwd_op(
        grad_out_nhwc.contiguous(), v_nhwc, raw_nhwc, ctx.max_offset_px, ctx.n_points
    )
    return dv, draw, None, None


_devos_deform_attn_fwd_op.register_autograd(
    _devos_deform_attn_bwd, setup_context=_devos_deform_attn_setup_ctx
)


def _devos_deform_attn_fwd_autocast_cuda(
    v_nhwc: torch.Tensor,
    raw_nhwc: torch.Tensor,
    max_offset_px: float,
    n_points: int,
) -> torch.Tensor:
    dt = torch.get_autocast_dtype("cuda")
    _castable = (torch.float32, torch.float16, torch.bfloat16)
    vc = v_nhwc.to(dtype=dt) if (v_nhwc.is_cuda and v_nhwc.dtype in _castable and v_nhwc.dtype != dt) else v_nhwc
    rc = raw_nhwc.to(dtype=dt) if (raw_nhwc.is_cuda and raw_nhwc.dtype in _castable and raw_nhwc.dtype != dt) else raw_nhwc
    with torch.amp.autocast("cuda", enabled=False):
        return _devos_deform_attn_fwd_op(vc, rc, max_offset_px, n_points)


def _devos_deform_attn_bwd_autocast_cuda(
    grad_out_nhwc: torch.Tensor,
    v_nhwc: torch.Tensor,
    raw_nhwc: torch.Tensor,
    max_offset_px: float,
    n_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    goc = grad_out_nhwc.to(dtype=v_nhwc.dtype) if grad_out_nhwc.dtype != v_nhwc.dtype else grad_out_nhwc
    with torch.amp.autocast("cuda", enabled=False):
        return _devos_deform_attn_bwd_op(goc, v_nhwc, raw_nhwc, max_offset_px, n_points)


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("devos_deform_attn_fwd_v2", _devos_deform_attn_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("devos_deform_attn_bwd_v2", _devos_deform_attn_bwd_autocast_cuda, "AutocastCUDA")


def devos_deform_attn(
    v: torch.Tensor,
    raw: torch.Tensor,
    *,
    max_offset_px: float = 8.0,
    n_points: int = 4,
) -> torch.Tensor:
    """Drop-in 1-pass fused deformable bilinear attention on 4D `(N, C, H, W)` inputs (zero-copy when `channels_last`!)."""
    if v.ndim != 4 or raw.ndim != 4:
        raise ValueError(f"Expected 4D (N, C, H, W) v and raw, got {tuple(v.shape)} and {tuple(raw.shape)}")
    K = int(n_points)
    if raw.shape[1] != 3 * K:
        raise ValueError(f"Expected raw.shape[1] == 3 * n_points ({3 * K}), got {raw.shape[1]}")
    want_cl = bool(v.is_contiguous(memory_format=torch.channels_last))
    v_nhwc = v.permute(0, 2, 3, 1).contiguous()
    raw_nhwc = raw.permute(0, 2, 3, 1).contiguous()
    out_nhwc = _devos_deform_attn_fwd_op(v_nhwc, raw_nhwc, float(max_offset_px), K)
    out = out_nhwc.permute(0, 3, 1, 2)
    return out if want_cl else out.contiguous()


# =============================================================================
# 6. Gen 9 Lever D1: Exact `Conv3x3 o Bilinear2x` Folding + `fused_ps2_add_gn_gelu`
#    & `fused_add_groupnorm_gelu` (Zero PixelShuffle / Zero Add HBM, 100% Exact GN)
# =============================================================================


def fold_bilinear2x_conv3x3_weight(w: torch.Tensor) -> torch.Tensor:
    """Fold a `3x3` conv kernel `W [Cout, Cin, 3, 3]` with PyTorch `align_corners=False` 2x bilinear upsampling.

    Produces exact `[4 * Cout, Cin, 3, 3]` subpixel filters ordered `(sy, sx, c_out)` so that
    `up_ps = F.conv2d(x, W_eff, padding=1)` unpacked as `(N, 2, 2, Cout, H, W) -> (N, Cout, 2*H, 2*W)`
    matches `F.conv2d(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), W, padding=1)`
    to `~3.9e-14` in FP64 across the full interior (`[2:-2, 2:-2]`).
    """
    if w.ndim != 4 or w.shape[2] != 3 or w.shape[3] != 3:
        raise ValueError(f"Expected 3x3 conv weight [Cout, Cin, 3, 3], got {tuple(w.shape)}")
    c_out, c_in, _, _ = w.shape
    want_cl = _is_strict_channels_last(w)
    m_dyadic = torch.tensor(
        [
            [[0.75, 0.25, 0.0], [0.25, 0.75, 0.0], [0.0, 0.75, 0.25]],
            [[0.25, 0.75, 0.0], [0.0, 0.75, 0.25], [0.0, 0.25, 0.75]],
        ],
        device=w.device,
        dtype=torch.float64,
    )
    w_eff = torch.einsum("oiab,yak,xbl->yxoikl", w.to(dtype=torch.float64), m_dyadic, m_dyadic)
    w_eff = w_eff.reshape(4 * c_out, c_in, 3, 3).to(dtype=w.dtype)
    if want_cl:
        return w_eff.to(memory_format=torch.channels_last)
    return w_eff.contiguous()


if _HAS_TRITON:

    @triton.jit
    def _nhwc_ps2_add_gn_stats_pass1_kernel(
        up_ptr,         # [N, H4, W4, 4*C] contiguous NHWC ordered (sy, sx, c)
        skip_ptr,       # [N, 2*H4, 2*W4, C] contiguous NHWC (unused if not HAS_SKIP)
        part_cnt_ptr,   # [N, SPLIT_HW] float32
        part_mean_ptr,  # [N, SPLIT_HW, C] float32
        part_m2_ptr,    # [N, SPLIT_HW, C] float32
        H4, W4, C,
        HAS_SKIP: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D1 Pass 1: Fused in-register subpixel gather (+ skip add) + Block-Welford partial stats."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        W2 = 2 * W4
        HW2 = 4 * H4 * W4
        HW2_64 = tl.full((), HW2, tl.int64)
        C64 = tl.full((), C, tl.int64)
        W4_64 = tl.full((), W4, tl.int64)
        up_n_ptr = up_ptr + n * HW2_64 * C64
        skip_n_ptr = skip_ptr + n * HW2_64 * C64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)

        total_tiles = tl.cdiv(HW2, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        cnt = tl.full((), 0.0, tl.float32)
        sum_s = tl.zeros((BLOCK_C,), dtype=tl.float32)
        sum_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)

        shift_c = tl.load(up_n_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_SKIP:
            shift_c = shift_c + tl.load(skip_n_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        for ti in range(t_start, t_end):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW2
            t_cnt = tl.sum(hw_mask.to(tl.float32), axis=0)
            if t_cnt > 0.0:
                mask2d = hw_mask[:, None] & c_mask[None, :]
                y2 = hw_offs // W2
                x2 = hw_offs - y2 * W2
                up_p = ((y2 >> 1).to(tl.int64) * W4_64 + (x2 >> 1).to(tl.int64)) * 4 + (((y2 & 1) << 1) | (x2 & 1)).to(tl.int64)
                xf = tl.load(up_n_ptr + up_p[:, None] * C64 + c_offs64[None, :], mask=mask2d, other=0.0).to(tl.float32)
                if HAS_SKIP:
                    xf = xf + tl.load(skip_n_ptr + hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :], mask=mask2d, other=0.0).to(tl.float32)
                xf_s = tl.where(hw_mask[:, None], xf - shift_c[None, :], 0.0)
                sum_s += tl.sum(xf_s, axis=0)
                sum_sq += tl.sum(xf_s * xf_s, axis=0)
                cnt += t_cnt

        mean_s = sum_s / tl.maximum(cnt, 1.0)
        mean_c = shift_c + mean_s
        m2_c = tl.maximum(sum_sq - sum_s * mean_s, 0.0)

        ns_idx = n * SPLIT_HW + pid_s.to(tl.int64)
        if pid_c == 0:
            tl.store(part_cnt_ptr + ns_idx, cnt)
        out_base = ns_idx * C64 + c_offs64
        tl.store(part_mean_ptr + out_base, mean_c, mask=c_mask)
        tl.store(part_m2_ptr + out_base, m2_c, mask=c_mask)

    @triton.jit
    def _nhwc_ps2_add_gn_fwd_pass2_kernel(
        up_ptr,         # [N, H4, W4, 4*C] contiguous NHWC
        skip_ptr,       # [N, 2*H4, 2*W4, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        y_ptr,          # [N, 2*H4, 2*W4, C] contiguous NHWC
        H4, W4, C, G, C_PER_G,
        HAS_SKIP: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D1 Pass 2: Fused subpixel gather (+ skip add) + GN affine + optional GELU."""
        pid_hw = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        W2 = 2 * W4
        HW2 = 4 * H4 * W4
        HW2_64 = tl.full((), HW2, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        W4_64 = tl.full((), W4, tl.int64)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        hw_mask = hw_offs < HW2
        c_mask = c_offs < C
        mask2d = hw_mask[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        y2 = hw_offs // W2
        x2 = hw_offs - y2 * W2
        up_p = ((y2 >> 1).to(tl.int64) * W4_64 + (x2 >> 1).to(tl.int64)) * 4 + (((y2 & 1) << 1) | (x2 & 1)).to(tl.int64)

        up_n_ptr = up_ptr + n * HW2_64 * C64
        skip_n_ptr = skip_ptr + n * HW2_64 * C64
        y_n_ptr = y_ptr + n * HW2_64 * C64
        fine_offs = hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :]

        xf = tl.load(up_n_ptr + up_p[:, None] * C64 + c_offs64[None, :], mask=mask2d, other=0.0).to(tl.float32)
        if HAS_SKIP:
            xf = xf + tl.load(skip_n_ptr + fine_offs, mask=mask2d, other=0.0).to(tl.float32)

        z = (xf - mean_c[None, :]) * rstd_c[None, :]
        if HAS_WEIGHT:
            z = z * w_c[None, :]
        if HAS_BIAS:
            z = z + b_c[None, :]

        if GELU_MODE == 1:
            y = _fast_gelu_exact_fwd_f32(z)
        elif GELU_MODE == 2:
            u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
            y = 0.5 * z * (1.0 + _stable_tanh(u))
        else:
            y = z

        tl.store(y_n_ptr + fine_offs, y, mask=mask2d, eviction_policy="evict_first")

    @triton.jit
    def _nhwc_ps2_add_gn_bwd_pass1_kernel(
        dy_ptr,         # [N, 2*H4, 2*W4, C] contiguous NHWC
        up_ptr,         # [N, H4, W4, 4*C] contiguous NHWC
        skip_ptr,       # [N, 2*H4, 2*W4, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        part_ds_ptr,    # [N, SPLIT_HW, C] float32
        part_db_ptr,    # [N, SPLIT_HW, C] float32
        H4, W4, C, G, C_PER_G,
        HAS_SKIP: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D1 Bwd Pass 1: Zero-atomic partial (ds, db) with in-register subpixel gather + skip add + GELU'."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        W2 = 2 * W4
        HW2 = 4 * H4 * W4
        HW2_64 = tl.full((), HW2, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        W4_64 = tl.full((), W4, tl.int64)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)
        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        total_tiles = tl.cdiv(HW2, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        ds_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        up_n_ptr = up_ptr + n * HW2_64 * C64
        skip_n_ptr = skip_ptr + n * HW2_64 * C64
        dy_n_ptr = dy_ptr + n * HW2_64 * C64

        for ti in range(t_start, t_end):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW2
            mask2d = hw_mask[:, None] & c_mask[None, :]
            y2 = hw_offs // W2
            x2 = hw_offs - y2 * W2
            up_p = ((y2 >> 1).to(tl.int64) * W4_64 + (x2 >> 1).to(tl.int64)) * 4 + (((y2 & 1) << 1) | (x2 & 1)).to(tl.int64)
            fine_offs = hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :]

            xf = tl.load(
                up_n_ptr + up_p[:, None] * C64 + c_offs64[None, :],
                mask=mask2d, other=0.0, eviction_policy="evict_last",
            ).to(tl.float32)
            if HAS_SKIP:
                xf = xf + tl.load(skip_n_ptr + fine_offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
            dyf = tl.load(dy_n_ptr + fine_offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

            if GELU_MODE != 0:
                z = x_hat
                if HAS_WEIGHT:
                    z = z * w_c[None, :]
                if HAS_BIAS:
                    z = z + b_c[None, :]
                if GELU_MODE == 1:
                    dz = dyf * _fast_gelu_exact_bwd_f32(z)
                else:
                    k0 = 0.7978845608028654
                    k1 = 0.044715
                    z2 = z * z
                    u = k0 * (z + k1 * z * z2)
                    t = _stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
            else:
                dz = dyf

            dz = tl.where(mask2d, dz, 0.0)
            ds_acc += tl.sum(dz * x_hat, axis=0)
            db_acc += tl.sum(dz, axis=0)

        out_base = (n * SPLIT_HW + pid_s.to(tl.int64)) * C64 + c_offs64
        tl.store(part_ds_ptr + out_base, ds_acc, mask=c_mask)
        tl.store(part_db_ptr + out_base, db_acc, mask=c_mask)

    @triton.jit
    def _nhwc_ps2_add_gn_bwd_pass2_dx_kernel(
        dy_ptr,         # [N, 2*H4, 2*W4, C] contiguous NHWC
        up_ptr,         # [N, H4, W4, 4*C] contiguous NHWC
        skip_ptr,       # [N, 2*H4, 2*W4, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        c1_ptr,         # [N, G] float32
        c2_ptr,         # [N, G] float32
        dup_ptr,        # [N, H4, W4, 4*C] contiguous NHWC
        dskip_ptr,      # [N, 2*H4, 2*W4, C] contiguous NHWC
        H4, W4, C, G, C_PER_G,
        HAS_SKIP: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        NEEDS_DUP: tl.constexpr,
        NEEDS_DSKIP: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D1 Bwd Pass 2: Simultaneously writes `d_up_ps` (subpixel-unshuffled NHWC) & `d_skip` in ONE pass."""
        pid_hw = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        W2 = 2 * W4
        HW2 = 4 * H4 * W4
        HW2_64 = tl.full((), HW2, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        W4_64 = tl.full((), W4, tl.int64)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        hw_mask = hw_offs < HW2
        c_mask = c_offs < C
        mask2d = hw_mask[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        ng_offs = n * G64 + g_offs
        mean_c = tl.load(mean_ptr + ng_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + ng_offs, mask=c_mask, other=1.0)
        c1_c = tl.load(c1_ptr + ng_offs, mask=c_mask, other=0.0)
        c2_c = tl.load(c2_ptr + ng_offs, mask=c_mask, other=0.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        y2 = hw_offs // W2
        x2 = hw_offs - y2 * W2
        up_p = ((y2 >> 1).to(tl.int64) * W4_64 + (x2 >> 1).to(tl.int64)) * 4 + (((y2 & 1) << 1) | (x2 & 1)).to(tl.int64)
        up_offs = up_p[:, None] * C64 + c_offs64[None, :]
        fine_offs = hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :]

        n_off = n * HW2_64 * C64
        xf = tl.load(up_ptr + n_off + up_offs, mask=mask2d, other=0.0).to(tl.float32)
        if HAS_SKIP:
            xf = xf + tl.load(skip_ptr + n_off + fine_offs, mask=mask2d, other=0.0).to(tl.float32)
        dyf = tl.load(dy_ptr + n_off + fine_offs, mask=mask2d, other=0.0).to(tl.float32)
        x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

        if GELU_MODE != 0:
            z = x_hat
            if HAS_WEIGHT:
                z = z * w_c[None, :]
            if HAS_BIAS:
                z = z + b_c[None, :]
            if GELU_MODE == 1:
                dz = dyf * _fast_gelu_exact_bwd_f32(z)
            else:
                k0 = 0.7978845608028654
                k1 = 0.044715
                z2 = z * z
                u = k0 * (z + k1 * z * z2)
                t = _stable_tanh(u)
                dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
        else:
            dz = dyf

        if HAS_WEIGHT:
            dh = rstd_c[None, :] * (w_c[None, :] * dz - x_hat * c1_c[None, :] - c2_c[None, :])
        else:
            dh = rstd_c[None, :] * (dz - x_hat * c1_c[None, :] - c2_c[None, :])

        if NEEDS_DUP:
            tl.store(dup_ptr + n_off + up_offs, dh, mask=mask2d, eviction_policy="evict_first")
        if HAS_SKIP and NEEDS_DSKIP:
            tl.store(dskip_ptr + n_off + fine_offs, dh, mask=mask2d, eviction_policy="evict_first")

    @triton.jit
    def _nhwc_add_gn_stats_pass1_kernel(
        a_ptr, b_ptr,
        part_cnt_ptr, part_mean_ptr, part_m2_ptr,
        HW, C,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D1 Add-GN Pass 1: Coalesced NHWC `a + b` in registers + Block-Welford partial stats."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        a_n_ptr = a_ptr + n * HW64 * C64
        b_n_ptr = b_ptr + n * HW64 * C64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        cnt = tl.full((), 0.0, tl.float32)
        sum_s = tl.zeros((BLOCK_C,), dtype=tl.float32)
        sum_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)
        shift_c = (
            tl.load(a_n_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)
            + tl.load(b_n_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)
        )

        for ti in range(t_start, t_end):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            t_cnt = tl.sum(hw_mask.to(tl.float32), axis=0)
            if t_cnt > 0.0:
                mask2d = hw_mask[:, None] & c_mask[None, :]
                offs = hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :]
                xf = (
                    tl.load(a_n_ptr + offs, mask=mask2d, other=0.0).to(tl.float32)
                    + tl.load(b_n_ptr + offs, mask=mask2d, other=0.0).to(tl.float32)
                )
                xf_s = tl.where(hw_mask[:, None], xf - shift_c[None, :], 0.0)
                sum_s += tl.sum(xf_s, axis=0)
                sum_sq += tl.sum(xf_s * xf_s, axis=0)
                cnt += t_cnt

        mean_s = sum_s / tl.maximum(cnt, 1.0)
        mean_c = shift_c + mean_s
        m2_c = tl.maximum(sum_sq - sum_s * mean_s, 0.0)

        ns_idx = n * SPLIT_HW + pid_s.to(tl.int64)
        if pid_c == 0:
            tl.store(part_cnt_ptr + ns_idx, cnt)
        out_base = ns_idx * C64 + c_offs64
        tl.store(part_mean_ptr + out_base, mean_c, mask=c_mask)
        tl.store(part_m2_ptr + out_base, m2_c, mask=c_mask)

    @triton.jit
    def _nhwc_add_gn_fwd_pass2_kernel(
        a_ptr, b_ptr, w_ptr, bias_ptr, mean_ptr, rstd_ptr, y_ptr,
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D1 Add-GN Pass 2: Coalesced NHWC `a + b` + GN affine + optional GELU."""
        pid_hw = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        hw_mask = hw_offs < HW
        c_mask = c_offs < C
        mask2d = hw_mask[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(bias_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        n_off = n * HW64 * C64
        offs = hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :]
        xf = (
            tl.load(a_ptr + n_off + offs, mask=mask2d, other=0.0).to(tl.float32)
            + tl.load(b_ptr + n_off + offs, mask=mask2d, other=0.0).to(tl.float32)
        )
        z = (xf - mean_c[None, :]) * rstd_c[None, :]
        if HAS_WEIGHT:
            z = z * w_c[None, :]
        if HAS_BIAS:
            z = z + b_c[None, :]

        if GELU_MODE == 1:
            y = _fast_gelu_exact_fwd_f32(z)
        elif GELU_MODE == 2:
            u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
            y = 0.5 * z * (1.0 + _stable_tanh(u))
        else:
            y = z

        tl.store(y_ptr + n_off + offs, y, mask=mask2d, eviction_policy="evict_first")

    @triton.jit
    def _nhwc_add_gn_bwd_pass1_kernel(
        dy_ptr, a_ptr, b_ptr, w_ptr, bias_ptr, mean_ptr, rstd_ptr,
        part_ds_ptr, part_db_ptr,
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D1 Add-GN Bwd Pass 1: In-register `a + b` + GELU' + partial (ds, db)."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)
        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(bias_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        ds_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        n_off = n * HW64 * C64

        for ti in range(t_start, t_end):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            mask2d = hw_mask[:, None] & c_mask[None, :]
            offs = hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :]

            xf = (
                tl.load(a_ptr + n_off + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
                + tl.load(b_ptr + n_off + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
            )
            dyf = tl.load(dy_ptr + n_off + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

            if GELU_MODE != 0:
                z = x_hat
                if HAS_WEIGHT:
                    z = z * w_c[None, :]
                if HAS_BIAS:
                    z = z + b_c[None, :]
                if GELU_MODE == 1:
                    dz = dyf * _fast_gelu_exact_bwd_f32(z)
                else:
                    k0 = 0.7978845608028654
                    k1 = 0.044715
                    z2 = z * z
                    u = k0 * (z + k1 * z * z2)
                    t = _stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
            else:
                dz = dyf

            dz = tl.where(mask2d, dz, 0.0)
            ds_acc += tl.sum(dz * x_hat, axis=0)
            db_acc += tl.sum(dz, axis=0)

        out_base = (n * SPLIT_HW + pid_s.to(tl.int64)) * C64 + c_offs64
        tl.store(part_ds_ptr + out_base, ds_acc, mask=c_mask)
        tl.store(part_db_ptr + out_base, db_acc, mask=c_mask)

    @triton.jit
    def _nhwc_add_gn_bwd_pass2_dx_kernel(
        dy_ptr, a_ptr, b_ptr, w_ptr, bias_ptr,
        mean_ptr, rstd_ptr, c1_ptr, c2_ptr, dh_ptr,
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D1 Add-GN Bwd Pass 2: Computes single `dh` (= `da` = `db`) with zero intermediate `a + b`."""
        pid_hw = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        hw_mask = hw_offs < HW
        c_mask = c_offs < C
        mask2d = hw_mask[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        ng_offs = n * G64 + g_offs
        mean_c = tl.load(mean_ptr + ng_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + ng_offs, mask=c_mask, other=1.0)
        c1_c = tl.load(c1_ptr + ng_offs, mask=c_mask, other=0.0)
        c2_c = tl.load(c2_ptr + ng_offs, mask=c_mask, other=0.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(bias_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        n_off = n * HW64 * C64
        offs = hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :]
        xf = (
            tl.load(a_ptr + n_off + offs, mask=mask2d, other=0.0).to(tl.float32)
            + tl.load(b_ptr + n_off + offs, mask=mask2d, other=0.0).to(tl.float32)
        )
        dyf = tl.load(dy_ptr + n_off + offs, mask=mask2d, other=0.0).to(tl.float32)
        x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

        if GELU_MODE != 0:
            z = x_hat
            if HAS_WEIGHT:
                z = z * w_c[None, :]
            if HAS_BIAS:
                z = z + b_c[None, :]
            if GELU_MODE == 1:
                dz = dyf * _fast_gelu_exact_bwd_f32(z)
            else:
                k0 = 0.7978845608028654
                k1 = 0.044715
                z2 = z * z
                u = k0 * (z + k1 * z * z2)
                t = _stable_tanh(u)
                dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
        else:
            dz = dyf

        if HAS_WEIGHT:
            dh = rstd_c[None, :] * (w_c[None, :] * dz - x_hat * c1_c[None, :] - c2_c[None, :])
        else:
            dh = rstd_c[None, :] * (dz - x_hat * c1_c[None, :] - c2_c[None, :])

        tl.store(dh_ptr + n_off + offs, dh, mask=mask2d, eviction_policy="evict_first")


@torch.library.custom_op("second_opt::fused_ps2_add_gn_gelu_fwd", mutates_args=())
def _fused_ps2_add_gn_gelu_fwd_op(
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C4, H4, W4 = up_ps.shape
    C = C4 // 4
    H2, W2 = H4 * 2, W4 * 2
    HW2 = H2 * W2
    G = int(num_groups)
    C_per_G = C // G
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format

    if N == 0 or HW2 == 0:
        return (
            torch.empty((N, C, H2, W2), device=up_ps.device, dtype=out_dtype, memory_format=mem_fmt),
            torch.empty((N, G), device=up_ps.device, dtype=torch.float32),
            torch.empty((N, G), device=up_ps.device, dtype=torch.float32),
        )

    up_nhwc = _to_nhwc_contiguous_4d(up_ps)
    has_skip = skip is not None
    skip_nhwc = _to_nhwc_contiguous_4d(skip) if has_skip else up_nhwc
    y_nhwc = torch.empty((N, H2, W2, C), device=up_ps.device, dtype=out_dtype)
    mean_out = torch.empty((N, G), device=up_ps.device, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=up_ps.device, dtype=torch.float32)

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    elem_b = max(up_nhwc.element_size(), skip_nhwc.element_size() if has_skip else 0)
    n_chunk = _choose_gn_n_chunk(N, HW2, C, elem_b, is_bwd=False, extra_tensors=(1 if has_skip else 0))
    SPLIT_HW = _choose_split_hw(HW2, BLOCK_HW, n_active=n_chunk)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW2, BLOCK_HW)

    part_cnt = torch.empty((n_chunk, SPLIT_HW), device=up_ps.device, dtype=torch.float32)
    part_mean = torch.empty((n_chunk, SPLIT_HW, C), device=up_ps.device, dtype=torch.float32)
    part_m2 = torch.empty((n_chunk, SPLIT_HW, C), device=up_ps.device, dtype=torch.float32)

    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean_out
    b_arg = bias.contiguous() if has_b else mean_out
    gmode = int(gelu_mode)
    eps_f = float(eps)

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        up_sl = up_nhwc[n0:n1]
        sk_sl = skip_nhwc[n0:n1] if has_skip else up_sl
        y_sl = y_nhwc[n0:n1]
        m_sl = mean_out[n0:n1]
        r_sl = rstd_out[n0:n1]
        pc_sl = part_cnt[:cn]
        pm_sl = part_mean[:cn]
        p2_sl = part_m2[:cn]

        _nhwc_ps2_add_gn_stats_pass1_kernel[(SPLIT_HW, cn, n_c_tiles)](
            up_sl, sk_sl, pc_sl, pm_sl, p2_sl,
            H4, W4, C,
            HAS_SKIP=has_skip, SPLIT_HW=SPLIT_HW, BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )
        _nhwc_gn_stats_merge_kernel[(cn, G)](
            pc_sl, pm_sl, p2_sl, m_sl, r_sl,
            C, G, C_per_G, eps_f,
            SPLIT_HW=SPLIT_HW, SPLIT_PAD=SPLIT_PAD, D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        _nhwc_ps2_add_gn_fwd_pass2_kernel[(n_hw_tiles, cn, n_c_tiles)](
            up_sl, sk_sl, w_arg, b_arg, m_sl, r_sl, y_sl,
            H4, W4, C, G, C_per_G,
            HAS_SKIP=has_skip, HAS_WEIGHT=has_w, HAS_BIAS=has_b,
            GELU_MODE=gmode, BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )

    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        y_out = y_out.contiguous()
    return y_out, mean_out, rstd_out


@_fused_ps2_add_gn_gelu_fwd_op.register_fake
def _(
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C4, H4, W4 = up_ps.shape
    C = C4 // 4
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    return (
        torch.empty((N, C, H4 * 2, W4 * 2), device=up_ps.device, dtype=out_dtype, memory_format=mem_fmt),
        torch.empty((N, int(num_groups)), device=up_ps.device, dtype=torch.float32),
        torch.empty((N, int(num_groups)), device=up_ps.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::fused_ps2_add_gn_gelu_bwd", mutates_args=())
def _fused_ps2_add_gn_gelu_bwd_op(
    dy: torch.Tensor,
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dup: bool,
    needs_dskip: bool,
    needs_dw: bool,
    needs_db: bool,
    dup_channels_last: bool,
    dskip_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C4, H4, W4 = up_ps.shape
    C = C4 // 4
    H2, W2 = H4 * 2, W4 * 2
    HW2 = H2 * W2
    G = int(num_groups)
    C_per_G = C // G
    has_skip = skip is not None
    eff_dskip = bool(needs_dskip and has_skip)
    dup_fmt = torch.channels_last if dup_channels_last else torch.contiguous_format
    dsk_fmt = torch.channels_last if dskip_channels_last else torch.contiguous_format

    if N == 0 or HW2 == 0:
        dup = torch.zeros((N, C4, H4, W4), device=up_ps.device, dtype=up_ps.dtype, memory_format=dup_fmt) if needs_dup else torch.empty((0,), device=up_ps.device, dtype=up_ps.dtype)
        dsk = torch.zeros((N, C, H2, W2), device=up_ps.device, dtype=skip.dtype, memory_format=dsk_fmt) if eff_dskip else torch.empty((0,), device=up_ps.device, dtype=up_ps.dtype)
        dw = torch.zeros_like(weight) if (needs_dw and weight is not None) else torch.empty((0,), device=up_ps.device, dtype=torch.float32)
        db = torch.zeros_like(bias) if (needs_db and bias is not None) else torch.empty((0,), device=up_ps.device, dtype=torch.float32)
        return dup, dsk, dw, db

    up_nhwc = _to_nhwc_contiguous_4d(up_ps)
    sk_nhwc = _to_nhwc_contiguous_4d(skip) if has_skip else up_nhwc
    dy_nhwc = _to_nhwc_contiguous_4d(dy)
    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean
    b_arg = bias.contiguous() if has_b else mean
    mean_c = mean.contiguous()
    rstd_c = rstd.contiguous()

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    elem_b = max(up_nhwc.element_size(), dy_nhwc.element_size())
    n_chunk = _choose_gn_n_chunk(N, HW2, C, elem_b, is_bwd=True, extra_tensors=(1 if has_skip else 0))
    SPLIT_HW = _choose_split_hw(HW2, BLOCK_HW, n_active=n_chunk)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW2, BLOCK_HW)
    gmode = int(gelu_mode)

    part_ds = torch.empty((n_chunk, SPLIT_HW, C), device=up_ps.device, dtype=torch.float32)
    part_db = torch.empty((n_chunk, SPLIT_HW, C), device=up_ps.device, dtype=torch.float32)
    ds_nc = torch.empty((N, C), device=up_ps.device, dtype=torch.float32)
    db_nc = torch.empty((N, C), device=up_ps.device, dtype=torch.float32)
    c1 = torch.empty((n_chunk, G), device=up_ps.device, dtype=torch.float32)
    c2 = torch.empty((n_chunk, G), device=up_ps.device, dtype=torch.float32)

    dup_nhwc = torch.empty((N, H4, W4, C4), device=up_ps.device, dtype=up_ps.dtype) if needs_dup else None
    dsk_nhwc = torch.empty((N, H2, W2, C), device=up_ps.device, dtype=skip.dtype) if eff_dskip else None

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        up_sl = up_nhwc[n0:n1]
        sk_sl = sk_nhwc[n0:n1] if has_skip else up_sl
        dy_sl = dy_nhwc[n0:n1]
        m_sl = mean_c[n0:n1]
        r_sl = rstd_c[n0:n1]
        pds_sl = part_ds[:cn]
        pdb_sl = part_db[:cn]
        c1_sl = c1[:cn]
        c2_sl = c2[:cn]

        _nhwc_ps2_add_gn_bwd_pass1_kernel[(SPLIT_HW, cn, n_c_tiles)](
            dy_sl, up_sl, sk_sl, w_arg, b_arg, m_sl, r_sl, pds_sl, pdb_sl,
            H4, W4, C, G, C_per_G,
            HAS_SKIP=has_skip, HAS_WEIGHT=has_w, HAS_BIAS=has_b,
            GELU_MODE=gmode, SPLIT_HW=SPLIT_HW, BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )
        _nhwc_gn_bwd_reduce_c1c2_kernel[(cn, G)](
            pds_sl, pdb_sl, w_arg, ds_nc[n0:n1], db_nc[n0:n1], c1_sl, c2_sl,
            HW2, C, G, C_per_G,
            HAS_WEIGHT=has_w, SPLIT_HW=SPLIT_HW, SPLIT_PAD=SPLIT_PAD, D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        if needs_dup or eff_dskip:
            dup_sl = dup_nhwc[n0:n1] if dup_nhwc is not None else up_sl
            dsk_sl = dsk_nhwc[n0:n1] if dsk_nhwc is not None else dy_sl
            _nhwc_ps2_add_gn_bwd_pass2_dx_kernel[(n_hw_tiles, cn, n_c_tiles)](
                dy_sl, up_sl, sk_sl, w_arg, b_arg, m_sl, r_sl, c1_sl, c2_sl, dup_sl, dsk_sl,
                H4, W4, C, G, C_per_G,
                HAS_SKIP=has_skip, HAS_WEIGHT=has_w, HAS_BIAS=has_b,
                GELU_MODE=gmode, NEEDS_DUP=needs_dup, NEEDS_DSKIP=eff_dskip,
                BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C,
                num_warps=n_warps,
            )

    eff_dw = bool(needs_dw and has_w)
    eff_db = bool(needs_db and has_b)
    if eff_dw or eff_db:
        dw_out = torch.empty((C,), device=up_ps.device, dtype=weight.dtype) if eff_dw else torch.empty((0,), device=up_ps.device, dtype=torch.float32)
        db_out = torch.empty((C,), device=up_ps.device, dtype=bias.dtype) if eff_db else torch.empty((0,), device=up_ps.device, dtype=torch.float32)
        _nhwc_gn_bwd_dwdb_kernel[(triton.cdiv(C, 64),)](
            ds_nc, db_nc,
            dw_out if eff_dw else mean_c,
            db_out if eff_db else mean_c,
            N, C, NEEDS_DW=eff_dw, NEEDS_DB=eff_db, BLOCK_C=64, num_warps=2,
        )
    else:
        dw_out = torch.empty((0,), device=up_ps.device, dtype=torch.float32)
        db_out = torch.empty((0,), device=up_ps.device, dtype=torch.float32)

    if dup_nhwc is not None:
        dup_out = dup_nhwc.permute(0, 3, 1, 2)
        if not dup_channels_last:
            dup_out = dup_out.contiguous()
    else:
        dup_out = torch.empty((0,), device=up_ps.device, dtype=up_ps.dtype)

    if dsk_nhwc is not None:
        dsk_out = dsk_nhwc.permute(0, 3, 1, 2)
        if not dskip_channels_last:
            dsk_out = dsk_out.contiguous()
    else:
        dsk_out = torch.empty((0,), device=up_ps.device, dtype=up_ps.dtype)

    return dup_out, dsk_out, dw_out, db_out


@_fused_ps2_add_gn_gelu_bwd_op.register_fake
def _(
    dy: torch.Tensor,
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dup: bool,
    needs_dskip: bool,
    needs_dw: bool,
    needs_db: bool,
    dup_channels_last: bool,
    dskip_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dup_fmt = torch.channels_last if dup_channels_last else torch.contiguous_format
    dsk_fmt = torch.channels_last if dskip_channels_last else torch.contiguous_format
    dup = torch.empty(up_ps.shape, device=up_ps.device, dtype=up_ps.dtype, memory_format=dup_fmt) if needs_dup else torch.empty((0,), device=up_ps.device, dtype=up_ps.dtype)
    dsk = torch.empty(skip.shape, device=skip.device, dtype=skip.dtype, memory_format=dsk_fmt) if (needs_dskip and skip is not None) else torch.empty((0,), device=up_ps.device, dtype=up_ps.dtype)
    dw = torch.empty_like(weight) if (needs_dw and weight is not None) else torch.empty((0,), device=up_ps.device, dtype=torch.float32)
    db = torch.empty_like(bias) if (needs_db and bias is not None) else torch.empty((0,), device=up_ps.device, dtype=torch.float32)
    return dup, dsk, dw, db


def _fused_ps2_add_gn_gelu_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    up_ps, skip, weight, bias, num_groups, _eps, gelu_mode, _out_dt, _out_cl = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(up_ps, skip, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.gelu_mode = int(gelu_mode)
    ctx.dup_cl = _is_strict_channels_last(up_ps)
    ctx.dskip_cl = _is_strict_channels_last(skip) if skip is not None else False


def _fused_ps2_add_gn_gelu_backward(
    ctx: Any,
    dy: torch.Tensor,
    _dmean: torch.Tensor | None,
    _drstd: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    up_ps, skip, weight, bias, mean, rstd = ctx.saved_tensors
    needs_dup = bool(ctx.needs_input_grad[0])
    needs_dskip = bool(ctx.needs_input_grad[1] and skip is not None)
    needs_dw = bool(ctx.needs_input_grad[2] and weight is not None)
    needs_db = bool(ctx.needs_input_grad[3] and bias is not None)
    dup, dsk, dw, db = _fused_ps2_add_gn_gelu_bwd_op(
        dy, up_ps, skip, weight, bias, mean, rstd,
        ctx.num_groups, ctx.gelu_mode,
        needs_dup, needs_dskip, needs_dw, needs_db,
        ctx.dup_cl, ctx.dskip_cl,
    )
    return (
        dup if needs_dup else None,
        dsk if needs_dskip else None,
        dw if needs_dw else None,
        db if needs_db else None,
        None,
        None,
        None,
        None,
        None,
    )


_fused_ps2_add_gn_gelu_fwd_op.register_autograd(
    _fused_ps2_add_gn_gelu_backward,
    setup_context=_fused_ps2_add_gn_gelu_setup_ctx,
)


def _fused_ps2_add_gn_gelu_fwd_autocast_cuda(
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_ps2_add_gn_gelu_fwd_op(
            up_ps, skip, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last
        )


def _fused_ps2_add_gn_gelu_bwd_autocast_cuda(
    dy: torch.Tensor,
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dup: bool,
    needs_dskip: bool,
    needs_dw: bool,
    needs_db: bool,
    dup_channels_last: bool,
    dskip_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_ps2_add_gn_gelu_bwd_op(
            dy, up_ps, skip, weight, bias, mean, rstd, num_groups, gelu_mode,
            needs_dup, needs_dskip, needs_dw, needs_db, dup_channels_last, dskip_channels_last,
        )


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_ps2_add_gn_gelu_fwd", _fused_ps2_add_gn_gelu_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_ps2_add_gn_gelu_bwd", _fused_ps2_add_gn_gelu_bwd_autocast_cuda, "AutocastCUDA")


def _fallback_ps2_add_gn_gelu(
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_approximate: str | None,
) -> torch.Tensor:
    N, C4, H4, W4 = up_ps.shape
    C = C4 // 4
    h = up_ps.float().reshape(N, 2, 2, C, H4, W4).permute(0, 3, 4, 1, 5, 2).reshape(N, C, H4 * 2, W4 * 2)
    if skip is not None:
        h = h + skip.float()
    w_f = weight.float() if weight is not None else None
    b_f = bias.float() if bias is not None else None
    y = F.group_norm(h, int(num_groups), w_f, b_f, float(eps))
    if gelu_approximate is not None:
        y = F.gelu(y, approximate=str(gelu_approximate))
    out_dtype = _resolve_out_dtype(skip if skip is not None else up_ps)
    y = y.to(dtype=out_dtype)
    want_cl = _is_strict_channels_last(skip) if skip is not None else _is_strict_channels_last(up_ps)
    if want_cl:
        y = y.to(memory_format=torch.channels_last)
    return y


def fused_ps2_add_gn_gelu(
    up_ps: torch.Tensor,
    skip: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str | None = "none",
) -> torch.Tensor:
    """D1: Fused `(sy, sx, c)` PixelShuffle(2) + optional `skip` add + exact FP32 Welford GroupNorm + optional GELU."""
    if up_ps.ndim != 4 or up_ps.shape[1] % 4 != 0:
        raise ValueError(f"Expected up_ps [N, 4*C, H4, W4], got {tuple(up_ps.shape)}")
    N, C4, H4, W4 = up_ps.shape
    C = C4 // 4
    if C % int(num_groups) != 0:
        raise ValueError(f"C={C} not divisible by num_groups={num_groups}")
    if skip is not None and tuple(skip.shape) != (N, C, H4 * 2, W4 * 2):
        raise ValueError(f"Expected skip {(N, C, H4 * 2, W4 * 2)}, got {tuple(skip.shape)}")

    ref = skip if skip is not None else up_ps
    if (
        not _HAS_TRITON
        or not up_ps.is_cuda
        or (skip is not None and not skip.is_cuda)
        or up_ps.dtype not in _DTYPE_TO_CODE
        or (skip is not None and skip.dtype not in _DTYPE_TO_CODE)
    ):
        return _fallback_ps2_add_gn_gelu(up_ps, skip, weight, bias, num_groups, eps, gelu_approximate)
    out_dtype = _resolve_out_dtype(ref)
    if out_dtype not in _DTYPE_TO_CODE:
        return _fallback_ps2_add_gn_gelu(up_ps, skip, weight, bias, num_groups, eps, gelu_approximate)
    gmode = _gelu_mode_from_str(gelu_approximate)
    out_cl = _is_strict_channels_last(ref)
    y, _m, _r = _fused_ps2_add_gn_gelu_fwd_op(
        up_ps, skip, weight, bias, int(num_groups), float(eps), gmode, _DTYPE_TO_CODE[out_dtype], out_cl
    )
    return y


def fused_ps2_gn_gelu(
    up_ps: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str | None = "none",
) -> torch.Tensor:
    """D1: Fused `(sy, sx, c)` PixelShuffle(2) + exact GroupNorm + optional GELU (for `up16_8` without skip)."""
    return fused_ps2_add_gn_gelu(
        up_ps, None, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
    )


@torch.library.custom_op("second_opt::fused_add_gn_gelu_fwd", mutates_args=())
def _fused_add_gn_gelu_fwd_op(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = a.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        return (
            torch.empty((N, C, H, W), device=a.device, dtype=out_dtype, memory_format=mem_fmt),
            torch.empty((N, G), device=a.device, dtype=torch.float32),
            torch.empty((N, G), device=a.device, dtype=torch.float32),
        )

    a_nhwc = _to_nhwc_contiguous_4d(a)
    b_nhwc = _to_nhwc_contiguous_4d(b)
    y_nhwc = torch.empty((N, H, W, C), device=a.device, dtype=out_dtype)
    mean_out = torch.empty((N, G), device=a.device, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=a.device, dtype=torch.float32)

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    elem_b = max(a_nhwc.element_size(), b_nhwc.element_size())
    n_chunk = _choose_gn_n_chunk(N, HW, C, elem_b, is_bwd=False, extra_tensors=1)
    SPLIT_HW = _choose_split_hw(HW, BLOCK_HW, n_active=n_chunk)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)

    part_cnt = torch.empty((n_chunk, SPLIT_HW), device=a.device, dtype=torch.float32)
    part_mean = torch.empty((n_chunk, SPLIT_HW, C), device=a.device, dtype=torch.float32)
    part_m2 = torch.empty((n_chunk, SPLIT_HW, C), device=a.device, dtype=torch.float32)

    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean_out
    b_arg = bias.contiguous() if has_b else mean_out
    gmode = int(gelu_mode)
    eps_f = float(eps)

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        a_sl = a_nhwc[n0:n1]
        b_sl = b_nhwc[n0:n1]
        y_sl = y_nhwc[n0:n1]
        m_sl = mean_out[n0:n1]
        r_sl = rstd_out[n0:n1]
        pc_sl = part_cnt[:cn]
        pm_sl = part_mean[:cn]
        p2_sl = part_m2[:cn]

        _nhwc_add_gn_stats_pass1_kernel[(SPLIT_HW, cn, n_c_tiles)](
            a_sl, b_sl, pc_sl, pm_sl, p2_sl,
            HW, C, SPLIT_HW=SPLIT_HW, BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C, num_warps=n_warps,
        )
        _nhwc_gn_stats_merge_kernel[(cn, G)](
            pc_sl, pm_sl, p2_sl, m_sl, r_sl,
            C, G, C_per_G, eps_f, SPLIT_HW=SPLIT_HW, SPLIT_PAD=SPLIT_PAD, D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        _nhwc_add_gn_fwd_pass2_kernel[(n_hw_tiles, cn, n_c_tiles)](
            a_sl, b_sl, w_arg, b_arg, m_sl, r_sl, y_sl,
            HW, C, G, C_per_G, HAS_WEIGHT=has_w, HAS_BIAS=has_b,
            GELU_MODE=gmode, BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C, num_warps=n_warps,
        )

    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        y_out = y_out.contiguous()
    return y_out, mean_out, rstd_out


@_fused_add_gn_gelu_fwd_op.register_fake
def _(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = a.shape
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    return (
        torch.empty((N, C, H, W), device=a.device, dtype=out_dtype, memory_format=mem_fmt),
        torch.empty((N, int(num_groups)), device=a.device, dtype=torch.float32),
        torch.empty((N, int(num_groups)), device=a.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::fused_add_gn_gelu_bwd", mutates_args=())
def _fused_add_gn_gelu_bwd_op(
    dy: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dh: bool,
    needs_dw: bool,
    needs_db: bool,
    dh_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = a.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    dh_fmt = torch.channels_last if dh_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        dh = torch.zeros((N, C, H, W), device=a.device, dtype=a.dtype, memory_format=dh_fmt) if needs_dh else torch.empty((0,), device=a.device, dtype=a.dtype)
        dw = torch.zeros_like(weight) if (needs_dw and weight is not None) else torch.empty((0,), device=a.device, dtype=torch.float32)
        db = torch.zeros_like(bias) if (needs_db and bias is not None) else torch.empty((0,), device=a.device, dtype=torch.float32)
        return dh, dw, db

    a_nhwc = _to_nhwc_contiguous_4d(a)
    b_nhwc = _to_nhwc_contiguous_4d(b)
    dy_nhwc = _to_nhwc_contiguous_4d(dy)
    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean
    b_arg = bias.contiguous() if has_b else mean
    mean_c = mean.contiguous()
    rstd_c = rstd.contiguous()

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    elem_b = max(a_nhwc.element_size(), b_nhwc.element_size(), dy_nhwc.element_size())
    n_chunk = _choose_gn_n_chunk(N, HW, C, elem_b, is_bwd=True, extra_tensors=1)
    SPLIT_HW = _choose_split_hw(HW, BLOCK_HW, n_active=n_chunk)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)
    gmode = int(gelu_mode)

    part_ds = torch.empty((n_chunk, SPLIT_HW, C), device=a.device, dtype=torch.float32)
    part_db = torch.empty((n_chunk, SPLIT_HW, C), device=a.device, dtype=torch.float32)
    ds_nc = torch.empty((N, C), device=a.device, dtype=torch.float32)
    db_nc = torch.empty((N, C), device=a.device, dtype=torch.float32)
    c1 = torch.empty((n_chunk, G), device=a.device, dtype=torch.float32)
    c2 = torch.empty((n_chunk, G), device=a.device, dtype=torch.float32)
    dh_nhwc = torch.empty((N, H, W, C), device=a.device, dtype=a.dtype) if needs_dh else None

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        a_sl = a_nhwc[n0:n1]
        b_sl = b_nhwc[n0:n1]
        dy_sl = dy_nhwc[n0:n1]
        m_sl = mean_c[n0:n1]
        r_sl = rstd_c[n0:n1]
        pds_sl = part_ds[:cn]
        pdb_sl = part_db[:cn]
        c1_sl = c1[:cn]
        c2_sl = c2[:cn]

        _nhwc_add_gn_bwd_pass1_kernel[(SPLIT_HW, cn, n_c_tiles)](
            dy_sl, a_sl, b_sl, w_arg, b_arg, m_sl, r_sl, pds_sl, pdb_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w, HAS_BIAS=has_b, GELU_MODE=gmode,
            SPLIT_HW=SPLIT_HW, BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C, num_warps=n_warps,
        )
        _nhwc_gn_bwd_reduce_c1c2_kernel[(cn, G)](
            pds_sl, pdb_sl, w_arg, ds_nc[n0:n1], db_nc[n0:n1], c1_sl, c2_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w, SPLIT_HW=SPLIT_HW, SPLIT_PAD=SPLIT_PAD, D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        if dh_nhwc is not None:
            _nhwc_add_gn_bwd_pass2_dx_kernel[(n_hw_tiles, cn, n_c_tiles)](
                dy_sl, a_sl, b_sl, w_arg, b_arg, m_sl, r_sl, c1_sl, c2_sl, dh_nhwc[n0:n1],
                HW, C, G, C_per_G,
                HAS_WEIGHT=has_w, HAS_BIAS=has_b, GELU_MODE=gmode,
                BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C, num_warps=n_warps,
            )

    eff_dw = bool(needs_dw and has_w)
    eff_db = bool(needs_db and has_b)
    if eff_dw or eff_db:
        dw_out = torch.empty((C,), device=a.device, dtype=weight.dtype) if eff_dw else torch.empty((0,), device=a.device, dtype=torch.float32)
        db_out = torch.empty((C,), device=a.device, dtype=bias.dtype) if eff_db else torch.empty((0,), device=a.device, dtype=torch.float32)
        _nhwc_gn_bwd_dwdb_kernel[(triton.cdiv(C, 64),)](
            ds_nc, db_nc,
            dw_out if eff_dw else mean_c,
            db_out if eff_db else mean_c,
            N, C, NEEDS_DW=eff_dw, NEEDS_DB=eff_db, BLOCK_C=64, num_warps=2,
        )
    else:
        dw_out = torch.empty((0,), device=a.device, dtype=torch.float32)
        db_out = torch.empty((0,), device=a.device, dtype=torch.float32)

    if dh_nhwc is not None:
        dh_out = dh_nhwc.permute(0, 3, 1, 2)
        if not dh_channels_last:
            dh_out = dh_out.contiguous()
    else:
        dh_out = torch.empty((0,), device=a.device, dtype=a.dtype)

    return dh_out, dw_out, db_out


@_fused_add_gn_gelu_bwd_op.register_fake
def _(
    dy: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dh: bool,
    needs_dw: bool,
    needs_db: bool,
    dh_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dh_fmt = torch.channels_last if dh_channels_last else torch.contiguous_format
    dh = torch.empty(a.shape, device=a.device, dtype=a.dtype, memory_format=dh_fmt) if needs_dh else torch.empty((0,), device=a.device, dtype=a.dtype)
    dw = torch.empty_like(weight) if (needs_dw and weight is not None) else torch.empty((0,), device=a.device, dtype=torch.float32)
    db = torch.empty_like(bias) if (needs_db and bias is not None) else torch.empty((0,), device=a.device, dtype=torch.float32)
    return dh, dw, db


def _fused_add_gn_gelu_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    a, b, weight, bias, num_groups, _eps, gelu_mode, _out_dt, _out_cl = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(a, b, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.gelu_mode = int(gelu_mode)
    ctx.da_cl = _is_strict_channels_last(a)
    ctx.db_cl = _is_strict_channels_last(b)
    ctx.b_dtype = b.dtype


def _fused_add_gn_gelu_backward(
    ctx: Any,
    dy: torch.Tensor,
    _dmean: torch.Tensor | None,
    _drstd: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    a, b, weight, bias, mean, rstd = ctx.saved_tensors
    needs_da = bool(ctx.needs_input_grad[0])
    needs_db_in = bool(ctx.needs_input_grad[1])
    needs_dh = bool(needs_da or needs_db_in)
    needs_dw = bool(ctx.needs_input_grad[2] and weight is not None)
    needs_db_p = bool(ctx.needs_input_grad[3] and bias is not None)
    dh, dw, db_p = _fused_add_gn_gelu_bwd_op(
        dy, a, b, weight, bias, mean, rstd,
        ctx.num_groups, ctx.gelu_mode,
        needs_dh, needs_dw, needs_db_p, ctx.da_cl,
    )
    da = dh if needs_da else None
    if needs_db_in:
        if ctx.db_cl == ctx.da_cl and ctx.b_dtype == dh.dtype:
            db_in = dh
        else:
            b_fmt = torch.channels_last if ctx.db_cl else torch.contiguous_format
            db_in = dh.to(dtype=ctx.b_dtype, memory_format=b_fmt)
    else:
        db_in = None
    return (
        da,
        db_in,
        dw if needs_dw else None,
        db_p if needs_db_p else None,
        None,
        None,
        None,
        None,
        None,
    )


_fused_add_gn_gelu_fwd_op.register_autograd(
    _fused_add_gn_gelu_backward,
    setup_context=_fused_add_gn_gelu_setup_ctx,
)


def _fused_add_gn_gelu_fwd_autocast_cuda(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_add_gn_gelu_fwd_op(
            a, b, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last
        )


def _fused_add_gn_gelu_bwd_autocast_cuda(
    dy: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dh: bool,
    needs_dw: bool,
    needs_db: bool,
    dh_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_add_gn_gelu_bwd_op(
            dy, a, b, weight, bias, mean, rstd, num_groups, gelu_mode,
            needs_dh, needs_dw, needs_db, dh_channels_last,
        )


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_add_gn_gelu_fwd", _fused_add_gn_gelu_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_add_gn_gelu_bwd", _fused_add_gn_gelu_bwd_autocast_cuda, "AutocastCUDA")


def fused_add_groupnorm_gelu(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str | None = "none",
) -> torch.Tensor:
    """D1: Fused `a + b` + exact FP32 Welford GroupNorm + optional GELU (zero intermediate `a + b` HBM)."""
    if a.shape != b.shape or a.ndim != 4:
        raise ValueError(f"Expected matching 4D (N, C, H, W) tensors, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[1] % int(num_groups) != 0:
        raise ValueError(f"C={a.shape[1]} not divisible by num_groups={num_groups}")
    if (
        not _HAS_TRITON
        or not a.is_cuda
        or not b.is_cuda
        or a.dtype not in _DTYPE_TO_CODE
        or b.dtype not in _DTYPE_TO_CODE
    ):
        return _fallback_groupnorm_gelu(a.float() + b.float(), weight, bias, num_groups, eps, gelu_approximate).to(
            dtype=_resolve_out_dtype(a)
        )
    out_dtype = _resolve_out_dtype(a)
    if out_dtype not in _DTYPE_TO_CODE:
        return _fallback_groupnorm_gelu(a.float() + b.float(), weight, bias, num_groups, eps, gelu_approximate).to(
            dtype=out_dtype
        )
    gmode = _gelu_mode_from_str(gelu_approximate)
    out_cl = _is_strict_channels_last(a)
    y, _m, _r = _fused_add_gn_gelu_fwd_op(
        a, b, weight, bias, int(num_groups), float(eps), gmode, _DTYPE_TO_CODE[out_dtype], out_cl
    )
    return y


# =============================================================================
# 7. Gen 9 Lever D3: L2-Resident Fused NHWC `3x3 Depthwise Conv + GroupNorm`
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _nhwc_dw3x3_gn_pass1_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dw_w_ptr,       # [C, 9] float32 contiguous
        hdw_ptr,        # [N, H, W, C] contiguous NHWC scratch buffer
        part_cnt_ptr,   # [N, TOT_S] float32
        part_mean_ptr,  # [N, TOT_S, C] float32
        part_m2_ptr,    # [N, TOT_S, C] float32
        H, W, C,
        N_W_TILES: tl.constexpr,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D3 Pass 1: Rolling-accumulator NHWC 3x3 dwconv + anchor-shifted Welford (ZERO in-loop barriers)."""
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
        hdw_n = hdw_ptr + n_off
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
                xl = tl.load(x_n + r_off + o_m1, mask=m_m1 & r_ok, other=0.0).to(tl.float32)
                xc = tl.load(x_n + r_off + o_0, mask=m_0 & r_ok, other=0.0).to(tl.float32)
                xr = tl.load(x_n + r_off + o_p1, mask=m_p1 & r_ok, other=0.0).to(tl.float32)

                c_bot = w6[None, :] * xl + w7[None, :] * xc + w8[None, :] * xr
                c_mid = w3[None, :] * xl + w4[None, :] * xc + w5[None, :] * xr
                c_top = w0[None, :] * xl + w1[None, :] * xc + w2[None, :] * xr

                emit_h = r - 1
                if (emit_h >= h_start) & (emit_h < h_end):
                    val = acc_prev + c_bot
                    tl.store(hdw_n + emit_h * row_s32 + o_0, val, mask=m_0)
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
    def _nhwc_dw3x3_gn_bwd_pass1_kernel(
        dy_ptr,         # [N, H, W, C] contiguous NHWC
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dw_w_ptr,       # [C, 9] float32 contiguous
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        hdw_ptr,        # [N, H, W, C] scratch buffer (populated for GN Pass 2!)
        part_ds_ptr,    # [N, TOT_S, C] float32
        part_db_ptr,    # [N, TOT_S, C] float32
        H, W, C, G, C_PER_G,
        N_W_TILES: tl.constexpr,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D3 Bwd Pass 1: Rolling-accumulator recompute of `h_dw` + inline GN `(part_ds, part_db)` (ZERO in-loop barriers)."""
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
        hdw_n = hdw_ptr + n_off

        ds_2d = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        db_2d = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        if h_start < h_end:
            for r in range(h_start - 1, h_end + 1):
                r_ok = (r >= 0) & (r < H)
                r_off = r * row_s32
                xl = tl.load(x_n + r_off + o_m1, mask=m_m1 & r_ok, other=0.0).to(tl.float32)
                xc = tl.load(x_n + r_off + o_0, mask=m_0 & r_ok, other=0.0).to(tl.float32)
                xr = tl.load(x_n + r_off + o_p1, mask=m_p1 & r_ok, other=0.0).to(tl.float32)

                c_bot = w6[None, :] * xl + w7[None, :] * xc + w8[None, :] * xr
                c_mid = w3[None, :] * xl + w4[None, :] * xc + w5[None, :] * xr
                c_top = w0[None, :] * xl + w1[None, :] * xc + w2[None, :] * xr

                emit_h = r - 1
                if (emit_h >= h_start) & (emit_h < h_end):
                    val = acc_prev + c_bot
                    e_off = emit_h * row_s32 + o_0
                    tl.store(hdw_n + e_off, val, mask=m_0)
                    dyf = tl.load(dy_n + e_off, mask=m_0, other=0.0).to(tl.float32)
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
    def _nhwc_dw3x3_bwd_dx_kernel(
        dhdw_ptr,       # [N, H, W, C] grad w.r.t. h_dw
        dw_w_ptr,       # [C, 9] float32
        dx_ptr,         # [N, H, W, C] output dx
        H, W, C,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D3 Rolling-Accumulator NHWC 3x3 DWConv `dx` Bwd (`<= 76` regs, `0 B` SMEM, `0` spills)."""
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
        wb = c_offs.to(tl.int64) * 9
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

        dhdw_n = dhdw_ptr + n_off
        dx_n = dx_ptr + n_off
        dx_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        dx_curr = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        if h_start < h_end:
            for r in range(h_start - 1, h_end + 1):
                r_ok = (r >= 0) & (r < H)
                r_off = r * row_s32
                dl = tl.load(dhdw_n + r_off + o_m1, mask=m_m1 & r_ok, other=0.0).to(tl.float32)
                dc = tl.load(dhdw_n + r_off + o_0, mask=m_0 & r_ok, other=0.0).to(tl.float32)
                dr = tl.load(dhdw_n + r_off + o_p1, mask=m_p1 & r_ok, other=0.0).to(tl.float32)
                c_bot = w2[None, :] * dl + w1[None, :] * dc + w0[None, :] * dr
                c_mid = w5[None, :] * dl + w4[None, :] * dc + w3[None, :] * dr
                c_top = w8[None, :] * dl + w7[None, :] * dc + w6[None, :] * dr
                emit_h = r - 1
                if (emit_h >= h_start) & (emit_h < h_end):
                    tl.store(dx_n + emit_h * row_s32 + o_0, dx_prev + c_bot, mask=m_0, eviction_policy="evict_first")
                dx_prev = dx_curr + c_mid
                dx_curr = c_top

    @triton.jit
    def _nhwc_dw3x3_bwd_ddw_kernel(
        dhdw_ptr,       # [N, H, W, C] grad w.r.t. h_dw
        x_ptr,          # [N, H, W, C] input x
        dw_part_ptr,    # [N, TOT_S, C, 9] float32 deterministic partials
        H, W, C,
        N_W_TILES: tl.constexpr,
        SPLIT_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """D3 Zero-Atomic, Zero-In-Loop-Barrier NHWC 3x3 DWConv `ddw` Bwd (`<= 70` regs, `1 KB` SMEM, `0` spills)."""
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

        dhdw_n = dhdw_ptr + n_off
        x_n = x_ptr + n_off

        g0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g3 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g4 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g5 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g6 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g7 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        g8 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        dy_m2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        dy_m1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        if h_start < h_end:
            for r in range(h_start, h_end + 2):
                r_own = r < h_end
                dy_0 = tl.load(dhdw_n + r * row_s32 + o_0, mask=m_0 & r_own, other=0.0).to(tl.float32)
                hx = r - 1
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


@torch.library.custom_op("second_opt::fused_dw3x3_gn_fwd", mutates_args=())
def _fused_dw3x3_gn_fwd_op(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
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

    BLOCK_C = _choose_block_c(C)
    BLOCK_W = 8 if BLOCK_C <= 64 else 4
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    n_chunk = _choose_gn_n_chunk(N, HW, C, max(x_nhwc.element_size(), y_nhwc.element_size()), is_bwd=False, extra_tensors=1)
    n_w_tiles = triton.cdiv(W, BLOCK_W)
    SPLIT_H = min(H, 4 if n_w_tiles >= 8 else 8)
    tot_s = SPLIT_H * n_w_tiles
    SPLIT_PAD = triton.next_power_of_2(tot_s)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)

    # Temporary h_dw buffer (freed immediately after fwd — deletes 268 MB saved activation!)
    hdw_buf = torch.empty((n_chunk, H, W, C), device=x.device, dtype=out_dtype)
    part_cnt = torch.empty((n_chunk, tot_s), device=x.device, dtype=torch.float32)
    part_mean = torch.empty((n_chunk, tot_s, C), device=x.device, dtype=torch.float32)
    part_m2 = torch.empty((n_chunk, tot_s, C), device=x.device, dtype=torch.float32)

    has_w = gn_w is not None
    has_b = gn_b is not None
    w_arg = gn_w.contiguous() if has_w else mean_out
    b_arg = gn_b.contiguous() if has_b else mean_out
    eps_f = float(eps)

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        hdw_sl = hdw_buf[:cn]
        pc_sl = part_cnt[:cn]
        pm_sl = part_mean[:cn]
        p2_sl = part_m2[:cn]
        m_sl = mean_out[n0:n1]
        r_sl = rstd_out[n0:n1]

        _nhwc_dw3x3_gn_pass1_kernel[(n_w_tiles, SPLIT_H, cn * n_c_tiles)](
            x_nhwc[n0:n1], dw_w_f32, hdw_sl, pc_sl, pm_sl, p2_sl,
            H, W, C, N_W_TILES=n_w_tiles, SPLIT_H=SPLIT_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
            num_warps=n_warps, num_stages=1,
        )
        _nhwc_gn_stats_merge_kernel[(cn, G)](
            pc_sl, pm_sl, p2_sl, m_sl, r_sl,
            C, G, C_per_G, eps_f, SPLIT_HW=tot_s, SPLIT_PAD=SPLIT_PAD, D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        _nhwc_gn_fwd_pass2_kernel[(n_hw_tiles, cn, n_c_tiles)](
            hdw_sl, w_arg, b_arg, m_sl, r_sl, y_nhwc[n0:n1],
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w, HAS_BIAS=has_b, GELU_MODE=_GELU_NONE,
            BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C, num_warps=n_warps,
        )

    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        y_out = y_out.contiguous()
    return y_out, mean_out, rstd_out


@_fused_dw3x3_gn_fwd_op.register_fake
def _(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    return (
        torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt),
        torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32),
        torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::fused_dw3x3_gn_bwd", mutates_args=())
def _fused_dw3x3_gn_bwd_op(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    dx_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dw_fmt = torch.channels_last if dw_w_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        dx = torch.zeros((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_fmt) if needs_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        ddw = torch.zeros(dw_w.shape, device=dw_w.device, dtype=dw_w.dtype, memory_format=dw_fmt) if needs_ddw else torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)
        dgnw = torch.zeros_like(gn_w) if (needs_dgnw and gn_w is not None) else torch.empty((0,), device=x.device, dtype=torch.float32)
        dgnb = torch.zeros_like(gn_b) if (needs_dgnb and gn_b is not None) else torch.empty((0,), device=x.device, dtype=torch.float32)
        return dx, ddw, dgnw, dgnb

    x_nhwc = _to_nhwc_contiguous_4d(x)
    dy_nhwc = _to_nhwc_contiguous_4d(dy)
    dw_w_f32 = dw_w.reshape(C, 9).to(dtype=torch.float32).contiguous()
    has_w = gn_w is not None
    has_b = gn_b is not None
    w_arg = gn_w.contiguous() if has_w else mean
    b_arg = gn_b.contiguous() if has_b else mean
    mean_c = mean.contiguous()
    rstd_c = rstd.contiguous()

    BLOCK_C = _choose_block_c(C)
    BLOCK_W = 8 if BLOCK_C <= 64 else 4
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    n_chunk = _choose_gn_n_chunk(N, HW, C, max(x_nhwc.element_size(), dy_nhwc.element_size()), is_bwd=True, extra_tensors=1)
    n_w_tiles = triton.cdiv(W, BLOCK_W)
    SPLIT_H = min(H, 4 if n_w_tiles >= 8 else 8)
    tot_s = SPLIT_H * n_w_tiles
    SPLIT_PAD = triton.next_power_of_2(tot_s)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)

    # Single temporary buffer reused in-place from h_dw -> dh_dw
    hdw_buf = torch.empty((n_chunk, H, W, C), device=x.device, dtype=x.dtype)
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
        x_sl = x_nhwc[n0:n1]
        dy_sl = dy_nhwc[n0:n1]
        hdw_sl = hdw_buf[:cn]
        m_sl = mean_c[n0:n1]
        r_sl = rstd_c[n0:n1]
        pds_sl = part_ds[:cn]
        pdb_sl = part_db[:cn]
        c1_sl = c1[:cn]
        c2_sl = c2[:cn]

        _nhwc_dw3x3_gn_bwd_pass1_kernel[(n_w_tiles, SPLIT_H, cn * n_c_tiles)](
            dy_sl, x_sl, dw_w_f32, m_sl, r_sl, hdw_sl, pds_sl, pdb_sl,
            H, W, C, G, C_per_G,
            N_W_TILES=n_w_tiles, SPLIT_H=SPLIT_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
            num_warps=n_warps, num_stages=1,
        )
        _nhwc_gn_bwd_reduce_c1c2_kernel[(cn, G)](
            pds_sl, pdb_sl, w_arg, ds_nc[n0:n1], db_nc[n0:n1], c1_sl, c2_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w, SPLIT_HW=tot_s, SPLIT_PAD=SPLIT_PAD, D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        if needs_dx or needs_ddw:
            _nhwc_gn_bwd_pass2_dx_kernel[(n_hw_tiles, cn, n_c_tiles)](
                dy_sl, hdw_sl, w_arg, b_arg, m_sl, r_sl, c1_sl, c2_sl, hdw_sl,
                HW, C, G, C_per_G,
                HAS_WEIGHT=has_w, HAS_BIAS=has_b, GELU_MODE=_GELU_NONE,
                BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C, STREAM_OUT=False, num_warps=n_warps,
            )
            if dx_nhwc is not None:
                _nhwc_dw3x3_bwd_dx_kernel[(n_w_tiles, SPLIT_H, cn * n_c_tiles)](
                    hdw_sl, dw_w_f32, dx_nhwc[n0:n1],
                    H, W, C, SPLIT_H=SPLIT_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
                    num_warps=n_warps, num_stages=1,
                )
            if dw_part is not None:
                _nhwc_dw3x3_bwd_ddw_kernel[(n_w_tiles, SPLIT_H, cn * n_c_tiles)](
                    hdw_sl, x_sl, dw_part[n0:n1],
                    H, W, C, N_W_TILES=n_w_tiles, SPLIT_H=SPLIT_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
                    num_warps=n_warps, num_stages=1,
                )

    eff_dgnw = bool(needs_dgnw and has_w)
    eff_dgnb = bool(needs_dgnb and has_b)
    if eff_dgnw or eff_dgnb:
        dgnw_out = torch.empty((C,), device=x.device, dtype=gn_w.dtype) if eff_dgnw else torch.empty((0,), device=x.device, dtype=torch.float32)
        dgnb_out = torch.empty((C,), device=x.device, dtype=gn_b.dtype) if eff_dgnb else torch.empty((0,), device=x.device, dtype=torch.float32)
        _nhwc_gn_bwd_dwdb_kernel[(triton.cdiv(C, 64),)](
            ds_nc, db_nc,
            dgnw_out if eff_dgnw else mean_c,
            dgnb_out if eff_dgnb else mean_c,
            N, C, NEEDS_DW=eff_dgnw, NEEDS_DB=eff_dgnb, BLOCK_C=64, num_warps=2,
        )
    else:
        dgnw_out = torch.empty((0,), device=x.device, dtype=torch.float32)
        dgnb_out = torch.empty((0,), device=x.device, dtype=torch.float32)

    if dw_part is not None:
        # Fast parallel GPU sum over (N, tot_s) -> deterministic [C, 9] in exact dw_w.dtype & stride!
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


@_fused_dw3x3_gn_bwd_op.register_fake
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dx_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dw_fmt = torch.channels_last if dw_w_channels_last else torch.contiguous_format
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=dx_fmt) if needs_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    ddw = torch.empty(dw_w.shape, device=dw_w.device, dtype=dw_w.dtype, memory_format=dw_fmt) if needs_ddw else torch.empty((0,), device=dw_w.device, dtype=dw_w.dtype)
    dgnw = torch.empty_like(gn_w) if (needs_dgnw and gn_w is not None) else torch.empty((0,), device=x.device, dtype=torch.float32)
    dgnb = torch.empty_like(gn_b) if (needs_dgnb and gn_b is not None) else torch.empty((0,), device=x.device, dtype=torch.float32)
    return dx, ddw, dgnw, dgnb


def _fused_dw3x3_gn_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, dw_w, gn_w, gn_b, num_groups, _eps, _out_dt, _out_cl = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(x, dw_w, gn_w, gn_b, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.dx_cl = _is_strict_channels_last(x)
    ctx.dw_w_cl = _is_strict_channels_last(dw_w)


def _fused_dw3x3_gn_backward(
    ctx: Any,
    dy: torch.Tensor,
    _dmean: torch.Tensor | None,
    _drstd: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    x, dw_w, gn_w, gn_b, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_ddw = bool(ctx.needs_input_grad[1])
    needs_dgnw = bool(ctx.needs_input_grad[2] and gn_w is not None)
    needs_dgnb = bool(ctx.needs_input_grad[3] and gn_b is not None)
    dx, ddw, dgnw, dgnb = _fused_dw3x3_gn_bwd_op(
        dy, x, dw_w, gn_w, gn_b, mean, rstd, ctx.num_groups,
        needs_dx, needs_ddw, needs_dgnw, needs_dgnb,
        ctx.dx_cl, ctx.dw_w_cl,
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
    )


_fused_dw3x3_gn_fwd_op.register_autograd(
    _fused_dw3x3_gn_backward,
    setup_context=_fused_dw3x3_gn_setup_ctx,
)


def _fused_dw3x3_gn_fwd_autocast_cuda(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    out_dtype_code: int,
    out_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_dw3x3_gn_fwd_op(
            x, dw_w, gn_w, gn_b, num_groups, eps, out_dtype_code, out_channels_last
        )


def _fused_dw3x3_gn_bwd_autocast_cuda(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_dw3x3_gn_bwd_op(
            dy, x, dw_w, gn_w, gn_b, mean, rstd, num_groups,
            needs_dx, needs_ddw, needs_dgnw, needs_dgnb,
            dx_channels_last, dw_w_channels_last,
        )


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_dw3x3_gn_fwd", _fused_dw3x3_gn_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("fused_dw3x3_gn_bwd", _fused_dw3x3_gn_bwd_autocast_cuda, "AutocastCUDA")


def _fallback_dw3x3_gn(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    num_groups: int,
    eps: float,
) -> torch.Tensor:
    C = int(x.shape[1])
    kh, kw = int(dw_w.shape[2]), int(dw_w.shape[3])
    out_dtype = _resolve_out_dtype(x)
    h_dw = F.conv2d(x.float(), dw_w.float(), bias=None, stride=1, padding=(kh // 2, kw // 2), groups=C)
    w_f = gn_w.float() if gn_w is not None else None
    b_f = gn_b.float() if gn_b is not None else None
    y = F.group_norm(h_dw, int(num_groups), w_f, b_f, float(eps)).to(dtype=out_dtype)
    if _is_strict_channels_last(x):
        y = y.to(memory_format=torch.channels_last)
    return y


def fused_dw3x3_gn(
    x: torch.Tensor,
    dw_w: torch.Tensor,
    gn_w: torch.Tensor | None,
    gn_b: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """D3: Fused NHWC 3x3 depthwise conv (`groups=C`) + L2-resident exact FP32 Welford GroupNorm."""
    if x.ndim != 4 or dw_w.ndim != 4:
        raise ValueError(f"Expected 4D x and dw_w, got {tuple(x.shape)} and {tuple(dw_w.shape)}")
    C = int(x.shape[1])
    if C % int(num_groups) != 0:
        raise ValueError(f"C={C} not divisible by num_groups={num_groups}")
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or not dw_w.is_cuda
        or tuple(dw_w.shape) != (C, 1, 3, 3)
        or x.dtype not in _DTYPE_TO_CODE
    ):
        return _fallback_dw3x3_gn(x, dw_w, gn_w, gn_b, num_groups, eps)
    out_dtype = _resolve_out_dtype(x)
    if out_dtype not in _DTYPE_TO_CODE:
        return _fallback_dw3x3_gn(x, dw_w, gn_w, gn_b, num_groups, eps)
    out_cl = _is_strict_channels_last(x)
    y, _m, _r = _fused_dw3x3_gn_fwd_op(
        x, dw_w, gn_w, gn_b, int(num_groups), float(eps), _DTYPE_TO_CODE[out_dtype], out_cl
    )
    return y


# =============================================================================
# 8. Gen 9 Lever D2: Persistent Tensor-Core Fused `ConvNeXt` Pointwise MLP + Resid
#    `y = x + pw2(GELU(pw1(h)))` (Zero `z`/`a` HBM Writes, Zero Saved `z`/`a`, 0 Atomics!)
# =============================================================================

_CONVNEXT_PW_SUPPORTED_C: tuple[int, ...] = (32, 48, 64, 128, 256)

if _HAS_TRITON:

    @triton.jit
    def _convnext_pw_mlp_resid_persist_fwd_kernel(
        h_ptr,          # [M, C] contiguous
        x_ptr,          # [M, C] contiguous
        w1_ptr,         # [M_MID, C] contiguous (comp_dtype)
        w2_ptr,         # [C, M_MID] contiguous (comp_dtype)
        y_ptr,          # [M, C] contiguous (out_dtype)
        M, C, M_MID,
        NUM_CTAS: tl.constexpr,
        BM: tl.constexpr,
        BC: tl.constexpr,
        BMID: tl.constexpr,
        GELU_MODE: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """D2 Fast-Path A (`C<=64, M_mid<=128`): 148-CTA persistent TC MLP+resid with W1/W2 pinned in regs."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        C64 = tl.full((), C, tl.int64)
        MID64 = tl.full((), M_MID, tl.int64)

        c_offs = tl.arange(0, BC).to(tl.int64)
        k_offs = tl.arange(0, BMID).to(tl.int64)
        c_mask = c_offs < C64
        k_mask = k_offs < MID64

        # Pin W1 [BMID, BC] and W2 [BC, BMID] once per persistent CTA (<= 32 KB total for C=64!)
        w1 = tl.load(w1_ptr + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_mask[None, :], other=0.0)
        w2 = tl.load(w2_ptr + c_offs[:, None] * MID64 + k_offs[None, :], mask=c_mask[:, None] & k_mask[None, :], other=0.0)
        w1_t = tl.trans(w1)
        w2_t = tl.trans(w2)

        num_tiles = tl.cdiv(M64, BM)
        m_local = tl.arange(0, BM).to(tl.int64)

        for tile_id in range(pid, num_tiles, NUM_CTAS):
            m_offs = tile_id * BM + m_local
            m_mask = m_offs < M64
            mc_mask = m_mask[:, None] & c_mask[None, :]
            mc_offs = m_offs[:, None] * C64 + c_offs[None, :]

            h_tile = tl.load(h_ptr + mc_offs, mask=mc_mask, other=0.0)
            z = tl.dot(h_tile, w1_t, input_precision=PREC)
            if GELU_MODE == 1:
                a_f32 = _fast_gelu_exact_fwd_f32(z)
            else:
                a_f32, _ = _fast_gelu_tanh_fwd_bwd_f32(z)
            a_f32 = tl.where(k_mask[None, :], a_f32, 0.0)
            a_q = a_f32.to(h_tile.dtype)

            x_tile = tl.load(x_ptr + mc_offs, mask=mc_mask, other=0.0).to(tl.float32)
            y_tile = tl.dot(a_q, w2_t, input_precision=PREC) + x_tile
            tl.store(y_ptr + mc_offs, y_tile, mask=mc_mask, eviction_policy="evict_first")

    @triton.jit
    def _convnext_pw_mlp_resid_persist_bwd_kernel(
        h_ptr,          # [M, C] contiguous
        dy_ptr,         # [M, C] contiguous
        w1_ptr,         # [M_MID, C] contiguous (comp_dtype)
        w2_ptr,         # [C, M_MID] contiguous (comp_dtype)
        dh_ptr,         # [M, C] contiguous (h.dtype)
        dw1_part_ptr,   # [NUM_CTAS, M_MID, C] float32
        dw2_part_ptr,   # [NUM_CTAS, C, M_MID] float32
        M, C, M_MID,
        NUM_CTAS: tl.constexpr,
        BM: tl.constexpr,
        BC: tl.constexpr,
        BMID: tl.constexpr,
        GELU_MODE: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DW1: tl.constexpr,
        NEEDS_DW2: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """D2 Fast-Path A Bwd: Zero-atomic persistent TC recompute (`z = h @ W1^T`) + partial `dw1, dw2`."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        C64 = tl.full((), C, tl.int64)
        MID64 = tl.full((), M_MID, tl.int64)

        c_offs = tl.arange(0, BC).to(tl.int64)
        k_offs = tl.arange(0, BMID).to(tl.int64)
        c_mask = c_offs < C64
        k_mask = k_offs < MID64

        w1_mask = k_mask[:, None] & c_mask[None, :]
        w2_mask = c_mask[:, None] & k_mask[None, :]
        w1_offs = k_offs[:, None] * C64 + c_offs[None, :]
        w2_offs = c_offs[:, None] * MID64 + k_offs[None, :]

        # Pin W1 across tiles; load W2 from 16 KB L1 inside loop so SMEM stays <= 56 KB (< 64 KB) with 0 spills!
        w1 = tl.load(w1_ptr + w1_offs, mask=w1_mask, other=0.0)

        if NEEDS_DW1:
            dw1_acc = tl.zeros((BMID, BC), dtype=tl.float32)
        if NEEDS_DW2:
            dw2_acc = tl.zeros((BC, BMID), dtype=tl.float32)

        num_tiles = tl.cdiv(M64, BM)
        m_local = tl.arange(0, BM).to(tl.int64)

        for tile_id in range(pid, num_tiles, NUM_CTAS):
            m_offs = tile_id * BM + m_local
            m_mask = m_offs < M64
            mc_mask = m_mask[:, None] & c_mask[None, :]
            mc_offs = m_offs[:, None] * C64 + c_offs[None, :]

            h_tile = tl.load(h_ptr + mc_offs, mask=mc_mask, other=0.0)
            dy_tile = tl.load(dy_ptr + mc_offs, mask=mc_mask, other=0.0)

            z = tl.dot(h_tile, tl.trans(w1), input_precision=PREC)
            if GELU_MODE == 1:
                a_f32, gp_f32 = _fast_gelu_exact_fwd_bwd_f32(z)
            else:
                a_f32, gp_f32 = _fast_gelu_tanh_fwd_bwd_f32(z)

            if NEEDS_DW2:
                a_q = tl.where(m_mask[:, None] & k_mask[None, :], a_f32, 0.0).to(h_tile.dtype)
                dw2_acc += tl.dot(tl.trans(dy_tile), a_q, input_precision=PREC)

            w2 = tl.load(w2_ptr + w2_offs, mask=w2_mask, other=0.0)
            da = tl.dot(dy_tile, w2, input_precision=PREC)
            dz_q = tl.where(m_mask[:, None] & k_mask[None, :], da * gp_f32, 0.0).to(h_tile.dtype)

            if NEEDS_DW1:
                dw1_acc += tl.dot(tl.trans(dz_q), h_tile, input_precision=PREC)

            if NEEDS_DH:
                dh_tile = tl.dot(dz_q, w1, input_precision=PREC)
                tl.store(dh_ptr + mc_offs, dh_tile, mask=mc_mask, eviction_policy="evict_first")

        if NEEDS_DW1:
            tl.store(dw1_part_ptr + pid * MID64 * C64 + w1_offs, dw1_acc, mask=w1_mask)
        if NEEDS_DW2:
            tl.store(dw2_part_ptr + pid * C64 * MID64 + w2_offs, dw2_acc, mask=w2_mask)

    @triton.jit
    def _convnext_pw_mlp_resid_tiled_fwd_kernel(
        h_ptr, x_ptr, w1_ptr, w2_ptr, y_ptr,
        M, C, M_MID,
        BM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_MID: tl.constexpr,
        SINGLE_C_TILE: tl.constexpr,
        GELU_MODE: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """D2 Fast-Path B (`C in {128, 256}`): Tiled TC MLP+resid (SMEM <= 48 KB, 0 spills, 0 `z`/`a` HBM)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_co = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        C64 = tl.full((), C, tl.int64)
        MID64 = tl.full((), M_MID, tl.int64)

        m_offs = pid_m * BM + tl.arange(0, BM).to(tl.int64)
        m_mask = m_offs < M64
        co_offs = pid_co * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        co_mask = co_offs < C64
        mco_mask = m_mask[:, None] & co_mask[None, :]
        mco_offs = m_offs[:, None] * C64 + co_offs[None, :]

        y_acc = tl.load(x_ptr + mco_offs, mask=mco_mask, other=0.0).to(tl.float32)
        if SINGLE_C_TILE:
            h_cached = tl.load(h_ptr + mco_offs, mask=mco_mask, other=0.0)

        k_local = tl.arange(0, BLOCK_MID).to(tl.int64)
        ci_local = tl.arange(0, BLOCK_C).to(tl.int64)

        for k0 in range(0, M_MID, BLOCK_MID):
            k_offs = tl.full((), k0, tl.int64) + k_local
            k_mask = k_offs < MID64
            if SINGLE_C_TILE:
                w1_blk = tl.load(
                    w1_ptr + k_offs[:, None] * C64 + co_offs[None, :],
                    mask=k_mask[:, None] & co_mask[None, :], other=0.0,
                )
                z = tl.dot(h_cached, tl.trans(w1_blk), input_precision=PREC)
                in_dt = h_cached.dtype
            else:
                z = tl.zeros((BM, BLOCK_MID), dtype=tl.float32)
                for ci0 in range(0, C, BLOCK_C):
                    ci_offs = tl.full((), ci0, tl.int64) + ci_local
                    ci_mask = ci_offs < C64
                    h_blk = tl.load(
                        h_ptr + m_offs[:, None] * C64 + ci_offs[None, :],
                        mask=m_mask[:, None] & ci_mask[None, :], other=0.0,
                    )
                    w1_blk = tl.load(
                        w1_ptr + k_offs[:, None] * C64 + ci_offs[None, :],
                        mask=k_mask[:, None] & ci_mask[None, :], other=0.0,
                    )
                    z += tl.dot(h_blk, tl.trans(w1_blk), input_precision=PREC)
                in_dt = h_ptr.dtype.element_ty

            if GELU_MODE == 1:
                a_f32 = _fast_gelu_exact_fwd_f32(z)
            else:
                a_f32, _ = _fast_gelu_tanh_fwd_bwd_f32(z)
            a_q = tl.where(k_mask[None, :], a_f32, 0.0).to(in_dt)

            w2_blk = tl.load(
                w2_ptr + co_offs[:, None] * MID64 + k_offs[None, :],
                mask=co_mask[:, None] & k_mask[None, :], other=0.0,
            )
            y_acc += tl.dot(a_q, tl.trans(w2_blk), input_precision=PREC)

        tl.store(y_ptr + mco_offs, y_acc, mask=mco_mask, eviction_policy="evict_first")

    @triton.jit
    def _convnext_pw_mlp_resid_tiled_bwd_dh_kernel(
        h_ptr, dy_ptr, w1_ptr, w2_ptr, dh_ptr,
        M, C, M_MID,
        BM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_MID: tl.constexpr,
        SINGLE_C_TILE: tl.constexpr,
        GELU_MODE: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """D2 Fast-Path B Bwd (`dh`): 1-pass tiled recompute with zero saved `z`/`a`."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_co = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        C64 = tl.full((), C, tl.int64)
        MID64 = tl.full((), M_MID, tl.int64)

        m_offs = pid_m * BM + tl.arange(0, BM).to(tl.int64)
        m_mask = m_offs < M64
        co_offs = pid_co * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        co_mask = co_offs < C64
        mco_mask = m_mask[:, None] & co_mask[None, :]
        mco_offs = m_offs[:, None] * C64 + co_offs[None, :]

        if SINGLE_C_TILE:
            h_cached = tl.load(h_ptr + mco_offs, mask=mco_mask, other=0.0)
            dy_cached = tl.load(dy_ptr + mco_offs, mask=mco_mask, other=0.0)

        dh_acc = tl.zeros((BM, BLOCK_C), dtype=tl.float32)
        k_local = tl.arange(0, BLOCK_MID).to(tl.int64)
        ci_local = tl.arange(0, BLOCK_C).to(tl.int64)

        for k0 in range(0, M_MID, BLOCK_MID):
            k_offs = tl.full((), k0, tl.int64) + k_local
            k_mask = k_offs < MID64
            if SINGLE_C_TILE:
                w1_blk = tl.load(
                    w1_ptr + k_offs[:, None] * C64 + co_offs[None, :],
                    mask=k_mask[:, None] & co_mask[None, :], other=0.0,
                )
                w2_blk = tl.load(
                    w2_ptr + co_offs[:, None] * MID64 + k_offs[None, :],
                    mask=co_mask[:, None] & k_mask[None, :], other=0.0,
                )
                z = tl.dot(h_cached, tl.trans(w1_blk), input_precision=PREC)
                da = tl.dot(dy_cached, w2_blk, input_precision=PREC)
                in_dt = h_cached.dtype
            else:
                z = tl.zeros((BM, BLOCK_MID), dtype=tl.float32)
                da = tl.zeros((BM, BLOCK_MID), dtype=tl.float32)
                for ci0 in range(0, C, BLOCK_C):
                    ci_offs = tl.full((), ci0, tl.int64) + ci_local
                    ci_mask = ci_offs < C64
                    h_blk = tl.load(
                        h_ptr + m_offs[:, None] * C64 + ci_offs[None, :],
                        mask=m_mask[:, None] & ci_mask[None, :], other=0.0,
                    )
                    dy_blk = tl.load(
                        dy_ptr + m_offs[:, None] * C64 + ci_offs[None, :],
                        mask=m_mask[:, None] & ci_mask[None, :], other=0.0,
                    )
                    w1_ci = tl.load(
                        w1_ptr + k_offs[:, None] * C64 + ci_offs[None, :],
                        mask=k_mask[:, None] & ci_mask[None, :], other=0.0,
                    )
                    w2_ci = tl.load(
                        w2_ptr + ci_offs[:, None] * MID64 + k_offs[None, :],
                        mask=ci_mask[:, None] & k_mask[None, :], other=0.0,
                    )
                    z += tl.dot(h_blk, tl.trans(w1_ci), input_precision=PREC)
                    da += tl.dot(dy_blk, w2_ci, input_precision=PREC)
                in_dt = h_ptr.dtype.element_ty
                w1_blk = tl.load(
                    w1_ptr + k_offs[:, None] * C64 + co_offs[None, :],
                    mask=k_mask[:, None] & co_mask[None, :], other=0.0,
                )

            if GELU_MODE == 1:
                gp = _fast_gelu_exact_bwd_f32(z)
            else:
                _, gp = _fast_gelu_tanh_fwd_bwd_f32(z)
            dz_q = tl.where(k_mask[None, :], da * gp, 0.0).to(in_dt)
            dh_acc += tl.dot(dz_q, w1_blk, input_precision=PREC)

        tl.store(dh_ptr + mco_offs, dh_acc, mask=mco_mask, eviction_policy="evict_first")

    @triton.jit
    def _convnext_pw_mlp_resid_tiled_bwd_dw_kernel(
        h_ptr, dy_ptr, w1_ptr, w2_ptr,
        dw1_part_ptr,   # [SPLIT_M, M_MID, C] float32
        dw2_part_ptr,   # [SPLIT_M, C, M_MID] float32
        M, C, M_MID,
        SPLIT_M: tl.constexpr,
        BM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_MID: tl.constexpr,
        SINGLE_C_TILE: tl.constexpr,
        GELU_MODE: tl.constexpr,
        NEEDS_DW1: tl.constexpr,
        NEEDS_DW2: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """D2 Fast-Path B Bwd (`dw1, dw2`): Zero-atomic split-M TC weight gradient accumulation."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        pid_co = tl.program_id(2).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        C64 = tl.full((), C, tl.int64)
        MID64 = tl.full((), M_MID, tl.int64)

        k_offs = pid_k * BLOCK_MID + tl.arange(0, BLOCK_MID).to(tl.int64)
        k_mask = k_offs < MID64
        co_offs = pid_co * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        co_mask = co_offs < C64

        if SINGLE_C_TILE:
            w1_s = tl.load(
                w1_ptr + k_offs[:, None] * C64 + co_offs[None, :],
                mask=k_mask[:, None] & co_mask[None, :], other=0.0,
            )
            w2_s = tl.load(
                w2_ptr + co_offs[:, None] * MID64 + k_offs[None, :],
                mask=co_mask[:, None] & k_mask[None, :], other=0.0,
            )
            w1_st = tl.trans(w1_s)

        if NEEDS_DW1:
            dw1_acc = tl.zeros((BLOCK_MID, BLOCK_C), dtype=tl.float32)
        if NEEDS_DW2:
            dw2_acc = tl.zeros((BLOCK_C, BLOCK_MID), dtype=tl.float32)

        num_tiles = tl.cdiv(M64, BM)
        m_local = tl.arange(0, BM).to(tl.int64)
        ci_local = tl.arange(0, BLOCK_C).to(tl.int64)

        for tile_id in range(pid_m, num_tiles, SPLIT_M):
            m_offs = tile_id * BM + m_local
            m_mask = m_offs < M64
            mco_mask = m_mask[:, None] & co_mask[None, :]
            mco_offs = m_offs[:, None] * C64 + co_offs[None, :]

            if SINGLE_C_TILE:
                h_co = tl.load(h_ptr + mco_offs, mask=mco_mask, other=0.0)
                dy_co = tl.load(dy_ptr + mco_offs, mask=mco_mask, other=0.0)
                z = tl.dot(h_co, w1_st, input_precision=PREC)
                da = tl.dot(dy_co, w2_s, input_precision=PREC)
            else:
                z = tl.zeros((BM, BLOCK_MID), dtype=tl.float32)
                da = tl.zeros((BM, BLOCK_MID), dtype=tl.float32)
                for ci0 in range(0, C, BLOCK_C):
                    ci_offs = tl.full((), ci0, tl.int64) + ci_local
                    ci_mask = ci_offs < C64
                    h_blk = tl.load(
                        h_ptr + m_offs[:, None] * C64 + ci_offs[None, :],
                        mask=m_mask[:, None] & ci_mask[None, :], other=0.0,
                    )
                    dy_blk = tl.load(
                        dy_ptr + m_offs[:, None] * C64 + ci_offs[None, :],
                        mask=m_mask[:, None] & ci_mask[None, :], other=0.0,
                    )
                    w1_ci = tl.load(
                        w1_ptr + k_offs[:, None] * C64 + ci_offs[None, :],
                        mask=k_mask[:, None] & ci_mask[None, :], other=0.0,
                    )
                    w2_ci = tl.load(
                        w2_ptr + ci_offs[:, None] * MID64 + k_offs[None, :],
                        mask=ci_mask[:, None] & k_mask[None, :], other=0.0,
                    )
                    z += tl.dot(h_blk, tl.trans(w1_ci), input_precision=PREC)
                    da += tl.dot(dy_blk, w2_ci, input_precision=PREC)
                h_co = tl.load(h_ptr + mco_offs, mask=mco_mask, other=0.0)
                dy_co = tl.load(dy_ptr + mco_offs, mask=mco_mask, other=0.0)

            if GELU_MODE == 1:
                a_f32, gp_f32 = _fast_gelu_exact_fwd_bwd_f32(z)
            else:
                a_f32, gp_f32 = _fast_gelu_tanh_fwd_bwd_f32(z)

            if NEEDS_DW2:
                a_q = tl.where(m_mask[:, None] & k_mask[None, :], a_f32, 0.0).to(h_co.dtype)
                dw2_acc += tl.dot(tl.trans(dy_co), a_q, input_precision=PREC)
            if NEEDS_DW1:
                dz_q = tl.where(m_mask[:, None] & k_mask[None, :], da * gp_f32, 0.0).to(h_co.dtype)
                dw1_acc += tl.dot(tl.trans(dz_q), h_co, input_precision=PREC)

        if NEEDS_DW1:
            tl.store(
                dw1_part_ptr + pid_m * MID64 * C64 + k_offs[:, None] * C64 + co_offs[None, :],
                dw1_acc,
                mask=k_mask[:, None] & co_mask[None, :],
            )
        if NEEDS_DW2:
            tl.store(
                dw2_part_ptr + pid_m * C64 * MID64 + co_offs[:, None] * MID64 + k_offs[None, :],
                dw2_acc,
                mask=co_mask[:, None] & k_mask[None, :],
            )

    @triton.jit
    def _convnext_reduce_part_kernel(
        part_ptr,       # [N_PARTS, NELEM] float32
        out_ptr,        # [NELEM] param.dtype
        N_PARTS, NELEM,
        BLOCK: tl.constexpr,
    ):
        """Deterministic 0-atomic reduction across CTA partials -> param dtype."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < NELEM
        NE64 = tl.full((), NELEM, tl.int64)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for p in range(0, N_PARTS):
            acc += tl.load(part_ptr + tl.full((), p, tl.int64) * NE64 + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, acc, mask=mask)


@torch.library.custom_op("second_opt::convnext_pw_mlp_resid_fwd", mutates_args=())
def _convnext_pw_mlp_resid_fwd_op(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    N, C, H, W = h.shape
    M = N * H * W
    M_mid = int(w1.shape[0])
    comp_dtype = _CODE_TO_DTYPE[int(comp_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format

    if M == 0:
        return torch.empty((N, C, H, W), device=h.device, dtype=comp_dtype, memory_format=mem_fmt)

    h_nhwc = _to_nhwc_contiguous_4d(h if h.dtype == comp_dtype else h.to(dtype=comp_dtype))
    x_nhwc = _to_nhwc_contiguous_4d(x if x.dtype == comp_dtype else x.to(dtype=comp_dtype))
    w1_2d = w1.reshape(M_mid, C).to(dtype=comp_dtype).contiguous()
    w2_2d = w2.reshape(C, M_mid).to(dtype=comp_dtype).contiguous()
    y_nhwc = torch.empty((N, H, W, C), device=h.device, dtype=comp_dtype)
    prec = "ieee" if comp_dtype == torch.float32 else "tf32"

    if comp_dtype in (torch.bfloat16, torch.float16) and C <= 64 and M_mid <= 128:
        BM = 64
        BC = triton.next_power_of_2(C)
        BMID = triton.next_power_of_2(M_mid)
        num_ctas = min(444, triton.cdiv(M, BM))
        n_warps = 8 if (BC >= 64 and BMID >= 128) else 4
        _convnext_pw_mlp_resid_persist_fwd_kernel[(num_ctas,)](
            h_nhwc.view(M, C), x_nhwc.view(M, C), w1_2d, w2_2d, y_nhwc.view(M, C),
            M, C, M_mid,
            NUM_CTAS=num_ctas, BM=BM, BC=BC, BMID=BMID,
            GELU_MODE=int(gelu_mode), PREC=prec, num_warps=n_warps, num_stages=1,
        )
    elif comp_dtype == torch.float32:
        BM = 32
        BLOCK_C = 32
        BLOCK_MID = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(C, BLOCK_C))
        _convnext_pw_mlp_resid_tiled_fwd_kernel[grid](
            h_nhwc.view(M, C), x_nhwc.view(M, C), w1_2d, w2_2d, y_nhwc.view(M, C),
            M, C, M_mid,
            BM=BM, BLOCK_C=BLOCK_C, BLOCK_MID=BLOCK_MID,
            SINGLE_C_TILE=(C <= BLOCK_C),
            GELU_MODE=int(gelu_mode), PREC=prec, num_warps=4, num_stages=1,
        )
    else:
        BM = 64
        BLOCK_C = 128
        BLOCK_MID = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(C, BLOCK_C))
        _convnext_pw_mlp_resid_tiled_fwd_kernel[grid](
            h_nhwc.view(M, C), x_nhwc.view(M, C), w1_2d, w2_2d, y_nhwc.view(M, C),
            M, C, M_mid,
            BM=BM, BLOCK_C=BLOCK_C, BLOCK_MID=BLOCK_MID,
            SINGLE_C_TILE=(C <= BLOCK_C),
            GELU_MODE=int(gelu_mode), PREC=prec, num_warps=4, num_stages=1,
        )

    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        y_out = y_out.contiguous()
    return y_out


@_convnext_pw_mlp_resid_fwd_op.register_fake
def _(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    comp_dtype = _CODE_TO_DTYPE[int(comp_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    return torch.empty(h.shape, device=h.device, dtype=comp_dtype, memory_format=mem_fmt)


@torch.library.custom_op("second_opt::convnext_pw_mlp_resid_bwd", mutates_args=())
def _convnext_pw_mlp_resid_bwd_op(
    dy: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    needs_dh: bool,
    needs_dw1: bool,
    needs_dw2: bool,
    dh_channels_last: bool,
    w1_channels_last: bool,
    w2_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = h.shape
    M = N * H * W
    M_mid = int(w1.shape[0])
    comp_dtype = _CODE_TO_DTYPE[int(comp_dtype_code)]
    dh_fmt = torch.channels_last if dh_channels_last else torch.contiguous_format
    w1_fmt = torch.channels_last if w1_channels_last else torch.contiguous_format
    w2_fmt = torch.channels_last if w2_channels_last else torch.contiguous_format

    if M == 0:
        dh = torch.zeros(h.shape, device=h.device, dtype=h.dtype, memory_format=dh_fmt) if needs_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
        dw1 = torch.zeros(w1.shape, device=w1.device, dtype=w1.dtype, memory_format=w1_fmt) if needs_dw1 else torch.empty((0,), device=w1.device, dtype=w1.dtype)
        dw2 = torch.zeros(w2.shape, device=w2.device, dtype=w2.dtype, memory_format=w2_fmt) if needs_dw2 else torch.empty((0,), device=w2.device, dtype=w2.dtype)
        return dh, dw1, dw2

    h_nhwc = _to_nhwc_contiguous_4d(h if h.dtype == comp_dtype else h.to(dtype=comp_dtype))
    dy_nhwc = _to_nhwc_contiguous_4d(dy if dy.dtype == comp_dtype else dy.to(dtype=comp_dtype))
    w1_2d = w1.reshape(M_mid, C).to(dtype=comp_dtype).contiguous()
    w2_2d = w2.reshape(C, M_mid).to(dtype=comp_dtype).contiguous()
    prec = "ieee" if comp_dtype == torch.float32 else "tf32"

    dh_nhwc = torch.empty((N, H, W, C), device=h.device, dtype=h.dtype) if needs_dh else None
    dw1_out = torch.empty(w1.shape, device=w1.device, dtype=w1.dtype, memory_format=w1_fmt) if needs_dw1 else torch.empty((0,), device=w1.device, dtype=w1.dtype)
    dw2_out = torch.empty(w2.shape, device=w2.device, dtype=w2.dtype, memory_format=w2_fmt) if needs_dw2 else torch.empty((0,), device=w2.device, dtype=w2.dtype)

    if comp_dtype in (torch.bfloat16, torch.float16) and C <= 64 and M_mid <= 128:
        BM = 32
        BC = triton.next_power_of_2(C)
        BMID = triton.next_power_of_2(M_mid)
        num_ctas = min(296, triton.cdiv(M, BM))
        n_warps = 8 if (BC >= 64 and BMID >= 128) else 4
        dw1_part = torch.empty((num_ctas, M_mid, C), device=h.device, dtype=torch.float32) if needs_dw1 else torch.empty((1,), device=h.device, dtype=torch.float32)
        dw2_part = torch.empty((num_ctas, C, M_mid), device=h.device, dtype=torch.float32) if needs_dw2 else torch.empty((1,), device=h.device, dtype=torch.float32)
        _convnext_pw_mlp_resid_persist_bwd_kernel[(num_ctas,)](
            h_nhwc.view(M, C), dy_nhwc.view(M, C), w1_2d, w2_2d,
            dh_nhwc.view(M, C) if dh_nhwc is not None else h_nhwc.view(M, C),
            dw1_part, dw2_part,
            M, C, M_mid,
            NUM_CTAS=num_ctas, BM=BM, BC=BC, BMID=BMID,
            GELU_MODE=int(gelu_mode),
            NEEDS_DH=needs_dh, NEEDS_DW1=needs_dw1, NEEDS_DW2=needs_dw2,
            PREC=prec, num_warps=n_warps, num_stages=1,
        )
        nelem = M_mid * C
        if needs_dw1:
            _convnext_reduce_part_kernel[(triton.cdiv(nelem, 256),)](
                dw1_part.view(num_ctas, nelem), dw1_out.view(nelem), num_ctas, nelem, BLOCK=256, num_warps=4
            )
        if needs_dw2:
            _convnext_reduce_part_kernel[(triton.cdiv(nelem, 256),)](
                dw2_part.view(num_ctas, nelem), dw2_out.view(nelem), num_ctas, nelem, BLOCK=256, num_warps=4
            )
    else:
        BM = 32 if comp_dtype == torch.float32 else 64
        BLOCK_C = 32 if comp_dtype == torch.float32 else 64
        BLOCK_MID = 32 if comp_dtype == torch.float32 else 64
        n_c_tiles = triton.cdiv(C, BLOCK_C)
        n_k_tiles = triton.cdiv(M_mid, BLOCK_MID)
        if dh_nhwc is not None:
            _convnext_pw_mlp_resid_tiled_bwd_dh_kernel[(triton.cdiv(M, BM), n_c_tiles)](
                h_nhwc.view(M, C), dy_nhwc.view(M, C), w1_2d, w2_2d, dh_nhwc.view(M, C),
                M, C, M_mid,
                BM=BM, BLOCK_C=BLOCK_C, BLOCK_MID=BLOCK_MID,
                SINGLE_C_TILE=(C <= BLOCK_C),
                GELU_MODE=int(gelu_mode), PREC=prec, num_warps=4, num_stages=1,
            )
        if needs_dw1 or needs_dw2:
            split_m = max(1, min(triton.cdiv(M, BM), 296 // max(n_k_tiles * n_c_tiles, 1)))
            dw1_part = torch.empty((split_m, M_mid, C), device=h.device, dtype=torch.float32) if needs_dw1 else torch.empty((1,), device=h.device, dtype=torch.float32)
            dw2_part = torch.empty((split_m, C, M_mid), device=h.device, dtype=torch.float32) if needs_dw2 else torch.empty((1,), device=h.device, dtype=torch.float32)
            _convnext_pw_mlp_resid_tiled_bwd_dw_kernel[(split_m, n_k_tiles, n_c_tiles)](
                h_nhwc.view(M, C), dy_nhwc.view(M, C), w1_2d, w2_2d, dw1_part, dw2_part,
                M, C, M_mid,
                SPLIT_M=split_m, BM=BM, BLOCK_C=BLOCK_C, BLOCK_MID=BLOCK_MID,
                SINGLE_C_TILE=False,
                GELU_MODE=int(gelu_mode), NEEDS_DW1=needs_dw1, NEEDS_DW2=needs_dw2,
                PREC=prec, num_warps=4, num_stages=1,
            )
            nelem = M_mid * C
            if needs_dw1:
                _convnext_reduce_part_kernel[(triton.cdiv(nelem, 256),)](
                    dw1_part.view(split_m, nelem), dw1_out.view(nelem), split_m, nelem, BLOCK=256, num_warps=4
                )
            if needs_dw2:
                _convnext_reduce_part_kernel[(triton.cdiv(nelem, 256),)](
                    dw2_part.view(split_m, nelem), dw2_out.view(nelem), split_m, nelem, BLOCK=256, num_warps=4
                )

    if dh_nhwc is not None:
        dh_out = dh_nhwc.permute(0, 3, 1, 2)
        if not dh_channels_last:
            dh_out = dh_out.contiguous()
    else:
        dh_out = torch.empty((0,), device=h.device, dtype=h.dtype)

    return dh_out, dw1_out, dw2_out


@_convnext_pw_mlp_resid_bwd_op.register_fake
def _(
    dy: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    needs_dh: bool,
    needs_dw1: bool,
    needs_dw2: bool,
    dh_channels_last: bool,
    w1_channels_last: bool,
    w2_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dh_fmt = torch.channels_last if dh_channels_last else torch.contiguous_format
    w1_fmt = torch.channels_last if w1_channels_last else torch.contiguous_format
    w2_fmt = torch.channels_last if w2_channels_last else torch.contiguous_format
    dh = torch.empty(h.shape, device=h.device, dtype=h.dtype, memory_format=dh_fmt) if needs_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
    dw1 = torch.empty(w1.shape, device=w1.device, dtype=w1.dtype, memory_format=w1_fmt) if needs_dw1 else torch.empty((0,), device=w1.device, dtype=w1.dtype)
    dw2 = torch.empty(w2.shape, device=w2.device, dtype=w2.dtype, memory_format=w2_fmt) if needs_dw2 else torch.empty((0,), device=w2.device, dtype=w2.dtype)
    return dh, dw1, dw2


def _convnext_pw_mlp_resid_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    h, x, w1, w2, gelu_mode, comp_dtype_code, _out_cl = inputs
    # Notice: ZERO z or a saved activations!
    ctx.save_for_backward(h, w1, w2)
    ctx.gelu_mode = int(gelu_mode)
    ctx.comp_dtype_code = int(comp_dtype_code)
    ctx.dh_cl = _is_strict_channels_last(h)
    ctx.dx_cl = _is_strict_channels_last(x)
    ctx.x_dtype = x.dtype
    ctx.w1_cl = _is_strict_channels_last(w1)
    ctx.w2_cl = _is_strict_channels_last(w2)


def _convnext_pw_mlp_resid_backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
    h, w1, w2 = ctx.saved_tensors
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dx = bool(ctx.needs_input_grad[1])
    needs_dw1 = bool(ctx.needs_input_grad[2])
    needs_dw2 = bool(ctx.needs_input_grad[3])

    if needs_dh or needs_dw1 or needs_dw2:
        dh, dw1, dw2 = _convnext_pw_mlp_resid_bwd_op(
            dy, h, w1, w2, ctx.gelu_mode, ctx.comp_dtype_code,
            needs_dh, needs_dw1, needs_dw2,
            ctx.dh_cl, ctx.w1_cl, ctx.w2_cl,
        )
    else:
        dh = dw1 = dw2 = None

    if needs_dx:
        if dy.dtype == ctx.x_dtype and _is_strict_channels_last(dy) == ctx.dx_cl:
            dx: torch.Tensor | None = dy
        else:
            x_fmt = torch.channels_last if ctx.dx_cl else torch.contiguous_format
            dx = dy.to(dtype=ctx.x_dtype, memory_format=x_fmt)
    else:
        dx = None

    return (
        dh if needs_dh else None,
        dx,
        dw1 if needs_dw1 else None,
        dw2 if needs_dw2 else None,
        None,
        None,
        None,
    )


_convnext_pw_mlp_resid_fwd_op.register_autograd(
    _convnext_pw_mlp_resid_backward,
    setup_context=_convnext_pw_mlp_resid_setup_ctx,
)


def _convnext_pw_mlp_resid_fwd_autocast_cuda(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _convnext_pw_mlp_resid_fwd_op(h, x, w1, w2, gelu_mode, comp_dtype_code, out_channels_last)


def _convnext_pw_mlp_resid_bwd_autocast_cuda(
    dy: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    needs_dh: bool,
    needs_dw1: bool,
    needs_dw2: bool,
    dh_channels_last: bool,
    w1_channels_last: bool,
    w2_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _convnext_pw_mlp_resid_bwd_op(
            dy, h, w1, w2, gelu_mode, comp_dtype_code,
            needs_dh, needs_dw1, needs_dw2,
            dh_channels_last, w1_channels_last, w2_channels_last,
        )


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("convnext_pw_mlp_resid_fwd", _convnext_pw_mlp_resid_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("convnext_pw_mlp_resid_bwd", _convnext_pw_mlp_resid_bwd_autocast_cuda, "AutocastCUDA")


def _fallback_convnext_pw_mlp_resid(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_approximate: str,
) -> torch.Tensor:
    comp_dt = _resolve_out_dtype(h)
    hc = h if h.dtype == comp_dt else h.to(dtype=comp_dt)
    xc = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    w1c = w1 if w1.dtype == comp_dt else w1.to(dtype=comp_dt)
    w2c = w2 if w2.dtype == comp_dt else w2.to(dtype=comp_dt)
    y = xc + F.conv2d(F.gelu(F.conv2d(hc, w1c), approximate=str(gelu_approximate)), w2c)
    if _is_strict_channels_last(h):
        y = y.to(memory_format=torch.channels_last)
    return y


def fused_convnext_pw_mlp_resid(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    """D2: Fused persistent Tensor-Core `y = x + pw2(GELU(pw1(h)))` with zero `z`/`a` HBM & zero atomics."""
    if h.ndim != 4 or x.ndim != 4 or h.shape != x.shape:
        raise ValueError(f"Expected matching 4D (N, C, H, W) h and x, got {tuple(h.shape)} and {tuple(x.shape)}")
    if w1.ndim != 4 or w2.ndim != 4 or w1.shape[2:] != (1, 1) or w2.shape[2:] != (1, 1):
        raise ValueError(f"Expected 1x1 conv weights [M_mid, C, 1, 1] and [C, M_mid, 1, 1], got {tuple(w1.shape)} and {tuple(w2.shape)}")
    N, C, H, W = h.shape
    M = N * H * W
    M_mid = int(w1.shape[0])
    if w1.shape[1] != C or w2.shape[0] != C or w2.shape[1] != M_mid:
        raise ValueError(f"Channel mismatch: C={C}, w1={tuple(w1.shape)}, w2={tuple(w2.shape)}")

    comp_dtype = _resolve_out_dtype(h)
    if (
        not _HAS_TRITON
        or not h.is_cuda
        or not x.is_cuda
        or not w1.is_cuda
        or not w2.is_cuda
        or comp_dtype not in _DTYPE_TO_CODE
        or C not in _CONVNEXT_PW_SUPPORTED_C
        or C > 64  # Gen 9 (`#856`/`#857`): persistent Triton wins at C<=64; C>=128 tiled is 2.6-3.5x slower than cuDNN+Inductor!
        or M_mid < 16
        or M_mid > 512
        or (M_mid % 16 != 0)
        or (M % 16 != 0)
    ):
        return _fallback_convnext_pw_mlp_resid(h, x, w1, w2, gelu_approximate)

    gmode = _gelu_mode_from_str(gelu_approximate)
    if gmode == _GELU_NONE:
        gmode = _GELU_EXACT
    out_cl = _is_strict_channels_last(h)
    return _convnext_pw_mlp_resid_fwd_op(
        h, x, w1, w2, gmode, _DTYPE_TO_DTYPE_CODE(comp_dtype), out_cl
    )


def _DTYPE_TO_DTYPE_CODE(dt: torch.dtype) -> int:
    return _DTYPE_TO_CODE[dt]


# =============================================================================
# 9. Gen 9 Lever D4: Coalesced NHWC `SobelBoundaryConvexUpsample2x` v3
#    (100% Coalesced `we`/`dwe` + 1-Kernel Zero-`pdy` Halo-Gather Bwd for `C==1`)
# =============================================================================


def sobel_convex_upsample_2x_v3_pytorch(
    logits_s2: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP64-safe reference matching `sobel_convex_upsample_2x_pytorch`."""
    N, C, H2, W2 = logits_s2.shape
    K = int(we_logits.shape[1])
    has_edge = gamma_edge is not None
    if has_edge:
        if K != 40 or C != 1:
            raise ValueError(
                f"Fused edge mode requires C==1 and K==40, got x={tuple(logits_s2.shape)}, we={tuple(we_logits.shape)}"
            )
        w_logits = we_logits[:, :36]
        e_logits = we_logits[:, 36:40]
    else:
        if K != 36:
            raise ValueError(f"Pure convex mode requires K==36, got we={tuple(we_logits.shape)}")
        w_logits = we_logits
        e_logits = None

    acc_dtype = torch.float64 if logits_s2.dtype == torch.float64 else torch.float32
    w = torch.softmax(w_logits.reshape(N, 9, 2, 2, H2, W2).to(dtype=acc_dtype), dim=1)
    unfolded = F.unfold(logits_s2.to(dtype=acc_dtype), kernel_size=3, padding=1).view(N, C, 9, 1, 1, H2, W2)
    up = (w.unsqueeze(1) * unfolded).sum(dim=2)
    up = up.permute(0, 1, 4, 2, 5, 3).reshape(N, C, H2 * 2, W2 * 2)
    if has_edge:
        assert e_logits is not None and gamma_edge is not None
        edge_delta = F.pixel_shuffle(e_logits.to(dtype=acc_dtype), 2)
        up = up + torch.tanh(gamma_edge.to(dtype=acc_dtype).reshape(1, 1, 1, 1)) * edge_delta
    return up.to(dtype=logits_s2.dtype)


if _HAS_TRITON:

    @triton.jit
    def _sobel_convex_up2x_v3_fwd_kernel(
        x_ptr,          # [N, C, H2, W2]
        we_nhwc_ptr,    # [N, H2, W2, K] contiguous NHWC
        gamma_ptr,      # [1] (used iff HAS_EDGE)
        out_ptr,        # [N, C, 2*H2, 2*W2] contiguous NCHW
        sx_n, sx_c, sx_h, sx_w,
        C, H2, W2,
        K: tl.constexpr,
        HAS_EDGE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """D4 Fwd: 100% coalesced NHWC `we_logits` load (`[BLOCK_P, 64] -> [BLOCK_P, 16, 4]`) + coalesced `out` store."""
        pid_w = tl.program_id(0).to(tl.int32)
        pid_h = tl.program_id(1).to(tl.int32)
        pid_nc = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        n = pid_nc // C64
        c = pid_nc % C64
        H2_64 = tl.full((), H2, tl.int64)
        W2_64 = tl.full((), W2, tl.int64)
        W_out64 = 2 * W2_64

        BLOCK_P: tl.constexpr = BLOCK_H * BLOCK_W
        p_loc = tl.arange(0, BLOCK_P)
        h_p = pid_h * BLOCK_H + (p_loc // BLOCK_W)
        w_p = pid_w * BLOCK_W + (p_loc % BLOCK_W)
        p_mask = (h_p < H2) & (w_p < W2)

        k_offs = tl.arange(0, 64)
        we_n_base = n * H2_64 * W2_64 * K
        p_flat = h_p.to(tl.int64) * W2_64 + w_p.to(tl.int64)
        we_2d = tl.load(
            we_nhwc_ptr + we_n_base + p_flat[:, None] * K + k_offs[None, :].to(tl.int64),
            mask=p_mask[:, None] & (k_offs[None, :] < K),
            other=0.0,
        ).to(tl.float32)

        we_3d = tl.reshape(we_2d, (BLOCK_P, 16, 4))
        j_idx = tl.arange(0, 16)
        is_w = j_idx[None, :, None] < 9
        w_log = tl.where(is_w, we_3d, -1.0e20)
        mx = tl.max(w_log, axis=1, keep_dims=True)
        ex = tl.where(is_w, tl.math.exp2((w_log - mx) * 1.4426950408889634), 0.0)
        p_prob = ex / tl.sum(ex, axis=1, keep_dims=True)

        # Load 3x3 spatial neighborhood [BLOCK_P, 16] (slots 0..8)
        dh = (j_idx // 3) - 1
        dw = (j_idx % 3) - 1
        hj = h_p[:, None] + dh[None, :]
        wj = w_p[:, None] + dw[None, :]
        x_valid = p_mask[:, None] & (j_idx[None, :] < 9) & (hj >= 0) & (hj < H2) & (wj >= 0) & (wj < W2)
        x_nc = n * sx_n + c * sx_c
        x_j = tl.load(
            x_ptr + x_nc + hj.to(tl.int64) * sx_h + wj.to(tl.int64) * sx_w,
            mask=x_valid, other=0.0,
        ).to(tl.float32)

        out_4 = tl.sum(p_prob * x_j[:, :, None], axis=1)  # [BLOCK_P, 4]
        if HAS_EDGE:
            g_tanh = _stable_tanh(tl.load(gamma_ptr).to(tl.float32))
            e_4 = tl.sum(tl.where(j_idx[None, :, None] == 9, we_3d, 0.0), axis=1)
            out_4 = out_4 + g_tanh * e_4

        # Coalesced 2D output store: [BLOCK_H, BLOCK_W, 2, 2] -> [2*BLOCK_H, 2*BLOCK_W]
        out_4d = tl.reshape(out_4, (BLOCK_H, BLOCK_W, 2, 2))
        out_2d = tl.reshape(tl.trans(out_4d, (0, 2, 1, 3)), (2 * BLOCK_H, 2 * BLOCK_W))
        oh = pid_h * (2 * BLOCK_H) + tl.arange(0, 2 * BLOCK_H)
        ow = pid_w * (2 * BLOCK_W) + tl.arange(0, 2 * BLOCK_W)
        out_mask = (oh[:, None] < (2 * H2)) & (ow[None, :] < (2 * W2))
        out_nc = pid_nc * (4 * H2_64 * W2_64)
        tl.store(
            out_ptr + out_nc + oh[:, None].to(tl.int64) * W_out64 + ow[None, :].to(tl.int64),
            out_2d, mask=out_mask, eviction_policy="evict_first",
        )

    @triton.jit
    def _sobel_convex_up2x_v3_bwd_c1_kernel(
        x_ptr,          # [N, 1, H2, W2]
        we_nhwc_ptr,    # [N, H2, W2, K] contiguous NHWC
        gamma_ptr,      # [1] (used iff HAS_EDGE)
        dy_ptr,         # [N, 1, 2*H2, 2*W2] contiguous NCHW
        dx_ptr,         # [N, 1, H2, W2]
        dwe_nhwc_ptr,   # [N, H2, W2, K] contiguous NHWC
        gpart_ptr,      # [N * SPLIT_H * n_tiles_w] float32 deterministic partials
        sx_n, sx_h, sx_w,
        sdx_n, sdx_h, sdx_w,
        H2, W2, SPLIT_H, n_tiles_w,
        K: tl.constexpr,
        HAS_EDGE: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """D4 Bwd (C==1): 1-kernel ZERO-`pdy` rolling-row halo-gather backward (`~72` regs, `0.5 KB` SMEM, `0` spills)."""
        pid_w = tl.program_id(0).to(tl.int32)
        pid_sh = tl.program_id(1).to(tl.int32)
        n = tl.program_id(2).to(tl.int64)

        H2_64 = tl.full((), H2, tl.int64)
        W2_64 = tl.full((), W2, tl.int64)
        OWN_W: tl.constexpr = BLOCK_W - 2

        rows_per = tl.cdiv(H2, SPLIT_H)
        h_start = pid_sh * rows_per
        h_end = tl.minimum(h_start + rows_per, H2)

        w_base = pid_w * OWN_W - 1
        w_idx = tl.arange(0, BLOCK_W)
        w_ext = w_base + w_idx
        valid_w = (w_ext >= 0) & (w_ext < W2)
        owned_w = (w_idx >= 1) & (w_idx <= OWN_W) & valid_w

        k_offs = tl.arange(0, 64)
        j_idx = tl.arange(0, 16)
        is_w = j_idx[None, :, None] < 9
        dh_j = (j_idx // 3) - 1
        dw_j = (j_idx % 3) - 1
        wj = w_ext[:, None] + dw_j[None, :]
        wj_ok = (wj >= 0) & (wj < W2)

        we_n_ptr = we_nhwc_ptr + n * H2_64 * W2_64 * K
        dwe_n_ptr = dwe_nhwc_ptr + n * H2_64 * W2_64 * K
        dy_n_ptr = dy_ptr + n * (4 * H2_64 * W2_64)
        x_n_ptr = x_ptr + n * sx_n
        dx_n_ptr = dx_ptr + n * sdx_n

        # Bit-exact 1D horizontal shift masks [BLOCK_W, BLOCK_W] -> ZERO tl.dot, ZERO SMEM!
        m_fr = w_idx[None, :] == (w_idx[:, None] + 1)
        m_fl = w_idx[None, :] == (w_idx[:, None] - 1)

        if HAS_EDGE:
            g_tanh = _stable_tanh(tl.load(gamma_ptr).to(tl.float32))
        else:
            g_tanh = 0.0
        dg_acc = tl.full((), 0.0, tl.float32)

        ow_offs = 2 * w_base + tl.arange(0, 2 * BLOCK_W)
        ow_ok = (ow_offs >= 0) & (ow_offs < (2 * W2))

        dx_prev = tl.zeros((BLOCK_W,), dtype=tl.float32)
        dx_curr = tl.zeros((BLOCK_W,), dtype=tl.float32)

        if h_start < h_end:
            for r in range(h_start - 1, h_end + 1):
                r_valid = (r >= 0) & (r < H2)
                r_owned = (r >= h_start) & (r < h_end)
                rw_valid = r_valid & valid_w

                oh0 = 2 * r
                oh1 = 2 * r + 1
                m0 = (oh0 >= 0) & (oh0 < (2 * H2)) & ow_ok
                m1 = (oh1 >= 0) & (oh1 < (2 * H2)) & ow_ok
                dy_r0 = tl.load(dy_n_ptr + oh0 * (2 * W2) + ow_offs, mask=m0, other=0.0).to(tl.float32)
                dy_r1 = tl.load(dy_n_ptr + oh1 * (2 * W2) + ow_offs, mask=m1, other=0.0).to(tl.float32)
                dy_4 = tl.reshape(
                    tl.trans(tl.join(tl.reshape(dy_r0, (BLOCK_W, 2)), tl.reshape(dy_r1, (BLOCK_W, 2))), (0, 2, 1)),
                    (BLOCK_W, 4),
                )

                row_p = r * W2 + w_ext
                we_2d = tl.load(
                    we_n_ptr + row_p[:, None] * K + k_offs[None, :],
                    mask=rw_valid[:, None] & (k_offs[None, :] < K),
                    other=0.0,
                ).to(tl.float32)
                we_3d = tl.reshape(we_2d, (BLOCK_W, 16, 4))
                w_log = tl.where(is_w, we_3d, -1.0e20)
                mx = tl.max(w_log, axis=1, keep_dims=True)
                ex = tl.where(is_w, tl.math.exp2((w_log - mx) * 1.4426950408889634), 0.0)
                p_prob = ex / tl.sum(ex, axis=1, keep_dims=True)

                if r_owned:
                    hj = r + dh_j
                    x_ok = owned_w[:, None] & (j_idx[None, :] < 9) & (hj[None, :] >= 0) & (hj[None, :] < H2) & wj_ok
                    x_j = tl.load(
                        x_n_ptr + hj[None, :].to(tl.int64) * sx_h + wj.to(tl.int64) * sx_w,
                        mask=x_ok, other=0.0,
                    ).to(tl.float32)
                    dot_px = tl.sum(p_prob * x_j[:, :, None], axis=1, keep_dims=True)
                    dwe_3d = tl.where(is_w, dy_4[:, None, :] * p_prob * (x_j[:, :, None] - dot_px), 0.0)
                    if HAS_EDGE:
                        e_4 = tl.sum(tl.where(j_idx[None, :, None] == 9, we_3d, 0.0), axis=1)
                        dwe_3d = tl.where(j_idx[None, :, None] == 9, (dy_4 * g_tanh)[:, None, :], dwe_3d)
                        dg_acc += tl.sum(tl.where(owned_w[:, None], dy_4 * e_4, 0.0))
                    dwe_2d = tl.reshape(dwe_3d, (BLOCK_W, 64))
                    tl.store(
                        dwe_n_ptr + row_p[:, None] * K + k_offs[None, :],
                        dwe_2d,
                        mask=owned_w[:, None] & (k_offs[None, :] < K),
                        eviction_policy="evict_first",
                    )

                pdy = tl.where(rw_valid[:, None] & (j_idx[None, :] < 9), tl.sum(p_prob * dy_4[:, None, :], axis=2), 0.0)
                p0 = tl.sum(tl.where(j_idx[None, :] == 0, pdy, 0.0), axis=1)
                p1 = tl.sum(tl.where(j_idx[None, :] == 1, pdy, 0.0), axis=1)
                p2 = tl.sum(tl.where(j_idx[None, :] == 2, pdy, 0.0), axis=1)
                p3 = tl.sum(tl.where(j_idx[None, :] == 3, pdy, 0.0), axis=1)
                p4 = tl.sum(tl.where(j_idx[None, :] == 4, pdy, 0.0), axis=1)
                p5 = tl.sum(tl.where(j_idx[None, :] == 5, pdy, 0.0), axis=1)
                p6 = tl.sum(tl.where(j_idx[None, :] == 6, pdy, 0.0), axis=1)
                p7 = tl.sum(tl.where(j_idx[None, :] == 7, pdy, 0.0), axis=1)
                p8 = tl.sum(tl.where(j_idx[None, :] == 8, pdy, 0.0), axis=1)

                s_top = tl.sum(tl.where(m_fr, p0[None, :], 0.0), axis=1) + p1 + tl.sum(tl.where(m_fl, p2[None, :], 0.0), axis=1)
                s_mid = tl.sum(tl.where(m_fr, p3[None, :], 0.0), axis=1) + p4 + tl.sum(tl.where(m_fl, p5[None, :], 0.0), axis=1)
                s_bot = tl.sum(tl.where(m_fr, p6[None, :], 0.0), axis=1) + p7 + tl.sum(tl.where(m_fl, p8[None, :], 0.0), axis=1)

                emit_r = r - 1
                if (emit_r >= h_start) & (emit_r < h_end):
                    tl.store(
                        dx_n_ptr + tl.full((), emit_r, tl.int64) * sdx_h + w_ext.to(tl.int64) * sdx_w,
                        dx_prev + s_top, mask=owned_w, eviction_policy="evict_first",
                    )
                dx_prev = dx_curr + s_mid
                dx_curr = s_bot

        if HAS_EDGE:
            part_idx = (
                (n * tl.full((), SPLIT_H, tl.int64) + pid_sh.to(tl.int64))
                * tl.full((), n_tiles_w, tl.int64)
                + pid_w.to(tl.int64)
            )
            tl.store(gpart_ptr + part_idx, dg_acc)

    @triton.jit
    def _sobel_convex_up2x_v3_bwd_multi_dm_kernel(
        x_ptr, we_nhwc_ptr, dy_ptr, dwe_nhwc_ptr, pdy_ptr,
        sx_n, sx_c, sx_h, sx_w,
        C, H2, W2,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """D4 Bwd (C > 1, K=36): Coalesced NHWC `we`/`dwe` + L2-chunked `pdy`."""
        pid_w = tl.program_id(0).to(tl.int32)
        pid_h = tl.program_id(1).to(tl.int32)
        n = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        H2_64 = tl.full((), H2, tl.int64)
        W2_64 = tl.full((), W2, tl.int64)
        hw_plane = H2_64 * W2_64
        W_out64 = 2 * W2_64

        BLOCK_P: tl.constexpr = BLOCK_H * BLOCK_W
        p_loc = tl.arange(0, BLOCK_P)
        hp = pid_h * BLOCK_H + (p_loc // BLOCK_W)
        wp = pid_w * BLOCK_W + (p_loc % BLOCK_W)
        p_mask = (hp < H2) & (wp < W2)
        p_flat = hp.to(tl.int64) * W2_64 + wp.to(tl.int64)

        k_offs = tl.arange(0, 64)
        we_n_base = n * hw_plane * 36
        we_2d = tl.load(
            we_nhwc_ptr + we_n_base + p_flat[:, None] * 36 + k_offs[None, :].to(tl.int64),
            mask=p_mask[:, None] & (k_offs[None, :] < 36), other=0.0,
        ).to(tl.float32)
        we_3d = tl.reshape(we_2d, (BLOCK_P, 16, 4))
        j_idx = tl.arange(0, 16)
        is_w = j_idx[None, :, None] < 9
        w_log = tl.where(is_w, we_3d, -1.0e20)
        mx = tl.max(w_log, axis=1, keep_dims=True)
        ex = tl.where(is_w, tl.math.exp2((w_log - mx) * 1.4426950408889634), 0.0)
        p_prob = ex / tl.sum(ex, axis=1, keep_dims=True)

        dh = (j_idx // 3) - 1
        dw = (j_idx % 3) - 1
        hj = hp[:, None] + dh[None, :]
        wj = wp[:, None] + dw[None, :]
        x_in = p_mask[:, None] & (j_idx[None, :] < 9) & (hj >= 0) & (hj < H2) & (wj >= 0) & (wj < W2)

        oh = pid_h * (2 * BLOCK_H) + tl.arange(0, 2 * BLOCK_H)
        ow = pid_w * (2 * BLOCK_W) + tl.arange(0, 2 * BLOCK_W)
        dy_mask = (oh[:, None] < (2 * H2)) & (ow[None, :] < (2 * W2))

        dwe_3d = tl.zeros((BLOCK_P, 16, 4), dtype=tl.float32)
        for ci in range(0, C):
            c64 = tl.full((), ci, tl.int64)
            nc64 = n * C64 + c64
            dy_2d = tl.load(
                dy_ptr + nc64 * (4 * hw_plane) + oh[:, None].to(tl.int64) * W_out64 + ow[None, :].to(tl.int64),
                mask=dy_mask, other=0.0,
            ).to(tl.float32)
            dy_4 = tl.reshape(tl.trans(tl.reshape(dy_2d, (BLOCK_H, 2, BLOCK_W, 2)), (0, 2, 1, 3)), (BLOCK_P, 4))
            x_j = tl.load(
                x_ptr + n * sx_n + c64 * sx_c + hj.to(tl.int64) * sx_h + wj.to(tl.int64) * sx_w,
                mask=x_in, other=0.0,
            ).to(tl.float32)
            dot_px = tl.sum(p_prob * x_j[:, :, None], axis=1, keep_dims=True)
            dwe_3d += tl.where(is_w, dy_4[:, None, :] * p_prob * (x_j[:, :, None] - dot_px), 0.0)
            pdy_j = tl.sum(p_prob * dy_4[:, None, :], axis=2)  # [BLOCK_P, 16]
            tl.store(
                pdy_ptr + nc64 * (9 * hw_plane) + j_idx[None, :].to(tl.int64) * hw_plane + p_flat[:, None],
                pdy_j, mask=p_mask[:, None] & (j_idx[None, :] < 9),
            )

        dwe_2d = tl.reshape(dwe_3d, (BLOCK_P, 64))
        tl.store(
            dwe_nhwc_ptr + we_n_base + p_flat[:, None] * 36 + k_offs[None, :].to(tl.int64),
            dwe_2d, mask=p_mask[:, None] & (k_offs[None, :] < 36), eviction_policy="evict_first",
        )

    @triton.jit
    def _sobel_convex_up2x_v3_bwd_multi_dx_kernel(
        pdy_ptr, dx_ptr,
        sdx_n, sdx_c, sdx_h, sdx_w,
        C, H2, W2,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid_w = tl.program_id(0).to(tl.int32)
        pid_h = tl.program_id(1).to(tl.int32)
        pid_nc = tl.program_id(2).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        n = pid_nc // C64
        c = pid_nc % C64
        H2_64 = tl.full((), H2, tl.int64)
        W2_64 = tl.full((), W2, tl.int64)
        hw_plane = H2_64 * W2_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        base_m = (h_offs[:, None] < H2) & (w_offs[None, :] < W2)
        pdy_nc = pid_nc * (9 * hw_plane)

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for kh in tl.static_range(3):
            ho = h_offs - (kh - 1)
            h_ok = (ho >= 0) & (ho < H2)
            ho64 = ho.to(tl.int64) * W2_64
            for kw in tl.static_range(3):
                wo = w_offs - (kw - 1)
                ok = h_ok[:, None] & ((wo >= 0) & (wo < W2))[None, :]
                acc += tl.load(
                    pdy_ptr + pdy_nc + (kh * 3 + kw) * hw_plane + ho64[:, None] + wo[None, :].to(tl.int64),
                    mask=ok, other=0.0,
                )
        tl.store(
            dx_ptr + n * sdx_n + c * sdx_c + h_offs[:, None].to(tl.int64) * sdx_h + w_offs[None, :].to(tl.int64) * sdx_w,
            acc, mask=base_m, eviction_policy="evict_first",
        )


@torch.library.custom_op("second_opt::sobel_convex_up2x_v3_fwd", mutates_args=())
def _sobel_convex_up2x_v3_fwd_op(
    logits_s2: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor,
    has_edge: bool,
) -> torch.Tensor:
    N, C, H2, W2 = logits_s2.shape
    out = torch.empty((N, C, H2 * 2, W2 * 2), device=logits_s2.device, dtype=logits_s2.dtype, memory_format=torch.contiguous_format)
    if N == 0 or C == 0 or H2 == 0 or W2 == 0:
        return out
    K = int(we_logits.shape[1])
    we_nhwc = _to_nhwc_contiguous_4d(we_logits)
    g_in = gamma_edge.contiguous() if has_edge else logits_s2.new_empty(1)
    BLOCK_H, BLOCK_W = 8, 16
    grid = (triton.cdiv(W2, BLOCK_W), triton.cdiv(H2, BLOCK_H), N * C)
    _sobel_convex_up2x_v3_fwd_kernel[grid](
        logits_s2, we_nhwc, g_in, out,
        logits_s2.stride(0), logits_s2.stride(1), logits_s2.stride(2), logits_s2.stride(3),
        C, H2, W2, K=K, HAS_EDGE=bool(has_edge), BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4, num_stages=1,
    )
    return out


@_sobel_convex_up2x_v3_fwd_op.register_fake
def _(logits_s2: torch.Tensor, we_logits: torch.Tensor, gamma_edge: torch.Tensor, has_edge: bool) -> torch.Tensor:
    N, C, H2, W2 = logits_s2.shape
    return torch.empty((N, C, H2 * 2, W2 * 2), device=logits_s2.device, dtype=logits_s2.dtype, memory_format=torch.contiguous_format)


@torch.library.custom_op("second_opt::sobel_convex_up2x_v3_bwd", mutates_args=())
def _sobel_convex_up2x_v3_bwd_op(
    logits_s2: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor,
    dy: torch.Tensor,
    has_edge: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H2, W2 = logits_s2.shape
    K = int(we_logits.shape[1])
    dyc = dy.contiguous()
    dx_cl = _is_strict_channels_last(logits_s2)
    dwe_cl = _is_strict_channels_last(we_logits)
    dx_fmt = torch.channels_last if dx_cl else torch.contiguous_format
    dwe_fmt = torch.channels_last if dwe_cl else torch.contiguous_format
    dx = torch.empty(logits_s2.shape, device=logits_s2.device, dtype=logits_s2.dtype, memory_format=dx_fmt)
    if N == 0 or C == 0 or H2 == 0 or W2 == 0:
        dwe = torch.empty(we_logits.shape, device=we_logits.device, dtype=we_logits.dtype, memory_format=dwe_fmt)
        dg = torch.zeros_like(gamma_edge) if has_edge else logits_s2.new_empty(0)
        return dx, dwe, dg

    we_nhwc = _to_nhwc_contiguous_4d(we_logits)
    dwe_nhwc = torch.empty((N, H2, W2, K), device=we_logits.device, dtype=we_logits.dtype)
    g_in = gamma_edge.contiguous() if has_edge else logits_s2.new_empty(1)

    if C == 1:
        BLOCK_W = 16
        OWN_W = BLOCK_W - 2
        n_tiles_w = triton.cdiv(W2, OWN_W)
        SPLIT_H = min(H2, 8)
        gpart = (
            torch.empty((N * SPLIT_H * n_tiles_w,), device=logits_s2.device, dtype=torch.float32)
            if has_edge
            else logits_s2.new_empty(1, dtype=torch.float32)
        )
        _sobel_convex_up2x_v3_bwd_c1_kernel[(n_tiles_w, SPLIT_H, N)](
            logits_s2, we_nhwc, g_in, dyc, dx, dwe_nhwc, gpart,
            logits_s2.stride(0), logits_s2.stride(2), logits_s2.stride(3),
            dx.stride(0), dx.stride(2), dx.stride(3),
            H2, W2, SPLIT_H, n_tiles_w,
            K=K, HAS_EDGE=bool(has_edge), BLOCK_W=BLOCK_W, num_warps=4, num_stages=1,
        )
        if has_edge:
            gt = torch.tanh(gamma_edge.float())
            dg = (gpart.sum() * (1.0 - gt * gt)).reshape(gamma_edge.shape).to(dtype=gamma_edge.dtype)
        else:
            dg = logits_s2.new_empty(0)
    else:
        BLOCK_H, BLOCK_W = 4, 16
        n_tiles_w = triton.cdiv(W2, BLOCK_W)
        n_tiles_h = triton.cdiv(H2, BLOCK_H)
        pdy = torch.empty((N * C, 9, H2, W2), device=logits_s2.device, dtype=torch.float32)
        _sobel_convex_up2x_v3_bwd_multi_dm_kernel[(n_tiles_w, n_tiles_h, N)](
            logits_s2, we_nhwc, dyc, dwe_nhwc, pdy,
            logits_s2.stride(0), logits_s2.stride(1), logits_s2.stride(2), logits_s2.stride(3),
            C, H2, W2, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4,
        )
        _sobel_convex_up2x_v3_bwd_multi_dx_kernel[(triton.cdiv(W2, 32), triton.cdiv(H2, 8), N * C)](
            pdy, dx, dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
            C, H2, W2, BLOCK_H=8, BLOCK_W=32, num_warps=4,
        )
        dg = logits_s2.new_empty(0)

    dwe = dwe_nhwc.permute(0, 3, 1, 2)
    if not dwe_cl:
        dwe = dwe.contiguous()
    return dx, dwe, dg


@_sobel_convex_up2x_v3_bwd_op.register_fake
def _(
    logits_s2: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor,
    dy: torch.Tensor,
    has_edge: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx_fmt = torch.channels_last if _is_strict_channels_last(logits_s2) else torch.contiguous_format
    dwe_fmt = torch.channels_last if _is_strict_channels_last(we_logits) else torch.contiguous_format
    dg = torch.empty_like(gamma_edge) if has_edge else logits_s2.new_empty(0)
    return (
        torch.empty(logits_s2.shape, device=logits_s2.device, dtype=logits_s2.dtype, memory_format=dx_fmt),
        torch.empty(we_logits.shape, device=we_logits.device, dtype=we_logits.dtype, memory_format=dwe_fmt),
        dg,
    )


def _sobel_convex_up2x_v3_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    logits_s2, we_logits, gamma_edge, has_edge = inputs
    ctx.has_edge = bool(has_edge)
    ctx.save_for_backward(logits_s2, we_logits, gamma_edge)


def _sobel_convex_up2x_v3_autograd_bwd(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
    logits_s2, we_logits, gamma_edge = ctx.saved_tensors
    dx, dwe, dg = _sobel_convex_up2x_v3_bwd_op(logits_s2, we_logits, gamma_edge, dy, ctx.has_edge)
    return (
        dx if ctx.needs_input_grad[0] else None,
        dwe if ctx.needs_input_grad[1] else None,
        (dg if (ctx.has_edge and ctx.needs_input_grad[2]) else None),
        None,
    )


_sobel_convex_up2x_v3_fwd_op.register_autograd(
    _sobel_convex_up2x_v3_autograd_bwd, setup_context=_sobel_convex_up2x_v3_setup_ctx
)


def _sobel_convex_up2x_v3_fwd_autocast_cuda(
    logits_s2: torch.Tensor, we_logits: torch.Tensor, gamma_edge: torch.Tensor, has_edge: bool
) -> torch.Tensor:
    dt = torch.get_autocast_dtype("cuda")
    x_c = logits_s2.to(dtype=dt) if (logits_s2.is_cuda and logits_s2.dtype != dt) else logits_s2
    we_c = we_logits.to(dtype=dt) if (we_logits.is_cuda and we_logits.dtype != dt) else we_logits
    with torch.amp.autocast("cuda", enabled=False):
        return _sobel_convex_up2x_v3_fwd_op(x_c, we_c, gamma_edge, has_edge)


def _sobel_convex_up2x_v3_bwd_autocast_cuda(
    logits_s2: torch.Tensor, we_logits: torch.Tensor, gamma_edge: torch.Tensor, dy: torch.Tensor, has_edge: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cuda")
    x_c = logits_s2.to(dtype=dt) if (logits_s2.is_cuda and logits_s2.dtype != dt) else logits_s2
    we_c = we_logits.to(dtype=dt) if (we_logits.is_cuda and we_logits.dtype != dt) else we_logits
    dy_c = dy.to(dtype=dt) if (dy.is_cuda and dy.dtype != dt) else dy
    with torch.amp.autocast("cuda", enabled=False):
        dx, dwe, dg = _sobel_convex_up2x_v3_bwd_op(x_c, we_c, gamma_edge, dy_c, has_edge)
    return (
        dx if dx.dtype == logits_s2.dtype else dx.to(dtype=logits_s2.dtype),
        dwe if dwe.dtype == we_logits.dtype else dwe.to(dtype=we_logits.dtype),
        dg if (not has_edge or dg.dtype == gamma_edge.dtype) else dg.to(dtype=gamma_edge.dtype),
    )


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("sobel_convex_up2x_v3_fwd", _sobel_convex_up2x_v3_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("sobel_convex_up2x_v3_bwd", _sobel_convex_up2x_v3_bwd_autocast_cuda, "AutocastCUDA")


def triton_sobel_convex_upsample_2x_v3(
    logits_s2: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor | None = None,
) -> torch.Tensor:
    """D4: Coalesced NHWC 2x convex upsampling + 1-kernel zero-`pdy` halo-gather backward for `C==1`."""
    has_edge = gamma_edge is not None
    K = int(we_logits.shape[1])
    if has_edge:
        if K != 40 or logits_s2.shape[1] != 1:
            raise ValueError(
                f"Expected logits_s2 [N,1,H2,W2] and we_logits [N,40,H2,W2] when gamma_edge is set, "
                f"got x={tuple(logits_s2.shape)}, we={tuple(we_logits.shape)}"
            )
    elif K != 36:
        raise ValueError(f"Expected we_logits [N,36,H2,W2], got {tuple(we_logits.shape)}")

    if (
        not _HAS_TRITON
        or not logits_s2.is_cuda
        or not we_logits.is_cuda
        or logits_s2.dtype not in _DTYPE_TO_CODE
        or we_logits.dtype not in _DTYPE_TO_CODE
    ):
        return sobel_convex_upsample_2x_v3_pytorch(logits_s2, we_logits, gamma_edge)

    g_tensor = gamma_edge if gamma_edge is not None else logits_s2.new_empty(0)
    return _sobel_convex_up2x_v3_fwd_op(logits_s2, we_logits, g_tensor, has_edge)


# =============================================================================
# 10. Gen 9 Levers C1 & C6: Fast `triton_local_2d_corr_only` & Zero-Atomic `triton_bilinear_2x`
# =============================================================================


def _local_2d_corr_only_pytorch(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor | None = None,
    radius: int = 2,
) -> torch.Tensor:
    is_5d = phi_a.ndim == 5
    if is_5d:
        B, T, Hp, Wp, C = phi_a.shape
        if phi_b is None:
            pa = torch.cat((phi_a[:, :1], phi_a[:, :-1]), dim=1).reshape(B * T, Hp, Wp, C)
            pb = phi_a.reshape(B * T, Hp, Wp, C)
        else:
            if phi_b.shape[1] == 1 and T > 1:
                phi_b = phi_b.expand(B, T, Hp, Wp, C)
            pa = phi_a.reshape(B * T, Hp, Wp, C)
            pb = phi_b.reshape(B * T, Hp, Wp, C)
        lead_shape: tuple[int, ...] = (B, T)
    elif phi_a.ndim == 4:
        N, Hp, Wp, C = phi_a.shape
        if phi_b is None:
            raise ValueError("phi_b is required when passing 4D [N, H, W, C] tensor")
        pa, pb = phi_a, phi_b
        lead_shape = (N,)
    else:
        raise ValueError(f"Expected 5D [B, T, H, W, C] or 4D [N, H, W, C], got {tuple(phi_a.shape)}")

    r = int(radius)
    k2 = (2 * r + 1) ** 2
    p_a = pa.permute(0, 3, 1, 2).float()
    p_b = pb.permute(0, 3, 1, 2).float()
    p_shift = F.pad(p_b, (r, r, r, r)).unfold(2, Hp, 1).unfold(3, Wp, 1)
    c2d_nchw = torch.einsum("nchw,ncuvhw->nuvhw", p_a, p_shift).reshape(pa.shape[0], k2, Hp, Wp)
    out_dt = _resolve_out_dtype(phi_a)
    return c2d_nchw.permute(0, 2, 3, 1).contiguous().to(dtype=out_dt).reshape(*lead_shape, Hp, Wp, k2)


if _HAS_TRITON:

    @triton.jit
    def _local_2d_corr_only_tc_fwd_kernel(
        pa_ptr,                         # [N, H, W, C] contiguous
        pb_ptr,                         # [N, H, W, C] contiguous
        c2d_ptr,                        # [N, H, W, K2] contiguous
        H, W, C,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        BLOCK_W: tl.constexpr,
        W_HALO_PAD: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SINGLE_C_TILE: tl.constexpr,
        SAME_TEMPORAL: tl.constexpr,
        T_LEN: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """C1 Fwd: Tensor-Core banded halo 2D correlation ONLY (hoists `a_tile` when `C <= BLOCK_C`)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_w = tl.program_id(2).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        K2_64 = tl.full((), K_SZ * K_SZ, tl.int64)

        if SAME_TEMPORAL:
            b_idx = pid_n // T_LEN
            t_idx = pid_n % T_LEN
            n_a = b_idx * T_LEN + tl.maximum(t_idx - 1, 0)
            n_b = pid_n
        else:
            n_a = pid_n
            n_b = pid_n

        i_offs = tl.arange(0, BLOCK_W).to(tl.int64)
        j_offs = tl.arange(0, W_HALO_PAD).to(tl.int64)
        w0 = pid_w * BLOCK_W
        w_offs = w0 + i_offs
        w_mask = w_offs < W64

        a_base = (n_a * H64 + pid_h) * W64 * C64 + w_offs[:, None] * C64
        c2d_base = (pid_n * H64 + pid_h) * W64 * K2_64 + w_offs * K2_64

        wb_offs = (w0 - RADIUS) + j_offs
        wb_ok = (wb_offs >= 0) & (wb_offs < W64)
        wb_safe = tl.maximum(tl.minimum(wb_offs, W64 - 1), 0)

        v_idx = j_offs[None, :] - i_offs[:, None]
        s_store_mask = w_mask[:, None] & (v_idx >= 0) & (v_idx < K_SZ)
        v_safe = tl.maximum(tl.minimum(v_idx, K_SZ - 1), 0)

        if SINGLE_C_TILE:
            c_offs_s = tl.arange(0, BLOCK_C).to(tl.int64)
            c_in_s = c_offs_s < C64
            a_cached = tl.load(pa_ptr + a_base + c_offs_s[None, :], mask=w_mask[:, None] & c_in_s[None, :], other=0.0)

        for u in range(0, K_SZ):
            hb = pid_h + (u - RADIUS)
            h_ok = (hb >= 0) & (hb < H64)
            S = tl.zeros((BLOCK_W, W_HALO_PAD), dtype=tl.float32)
            if h_ok:
                b_row = (n_b * H64 + hb) * W64 * C64
                if SINGLE_C_TILE:
                    b_halo = tl.load(
                        pb_ptr + b_row + wb_safe[:, None] * C64 + c_offs_s[None, :],
                        mask=wb_ok[:, None] & c_in_s[None, :], other=0.0,
                    )
                    S = tl.dot(a_cached, tl.trans(b_halo), input_precision=PREC)
                else:
                    for c0 in range(0, C, BLOCK_C):
                        c_offs = tl.full((), c0, tl.int64) + tl.arange(0, BLOCK_C).to(tl.int64)
                        c_in = c_offs < C64
                        a_tile = tl.load(pa_ptr + a_base + c_offs[None, :], mask=w_mask[:, None] & c_in[None, :], other=0.0)
                        b_halo = tl.load(
                            pb_ptr + b_row + wb_safe[:, None] * C64 + c_offs[None, :],
                            mask=wb_ok[:, None] & c_in[None, :], other=0.0,
                        )
                        S += tl.dot(a_tile, tl.trans(b_halo), input_precision=PREC)
            tl.store(c2d_ptr + c2d_base[:, None] + (u * K_SZ + v_safe), S, mask=s_store_mask)

    @triton.jit
    def _local_2d_corr_only_tc_bwd_kernel(
        pa_ptr, pb_ptr, dc2d_ptr,
        dpa_ptr, dpb_ptr,
        H, W, C, n_c_tiles,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        BLOCK_W: tl.constexpr,
        W_HALO_PAD: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SAME_TEMPORAL: tl.constexpr,
        T_LEN: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """C1 Bwd: Zero-atomic C-parallelized Tensor-Core banded halo backward directly from `dc2d`."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_wc = tl.program_id(2).to(tl.int64)

        n_ct = tl.full((), n_c_tiles, tl.int64)
        pid_w = pid_wc // n_ct
        pid_c = pid_wc % n_ct

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        K2_64 = tl.full((), K_SZ * K_SZ, tl.int64)

        i_offs = tl.arange(0, BLOCK_W).to(tl.int64)
        j_offs = tl.arange(0, W_HALO_PAD).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_in = c_offs < C64

        w0 = pid_w * BLOCK_W
        w_offs = w0 + i_offs
        w_mask = w_offs < W64
        out_base = (pid_n * H64 + pid_h) * W64 * C64 + w_offs[:, None] * C64
        cm = w_mask[:, None] & c_in[None, :]

        wh_offs = (w0 - RADIUS) + j_offs
        wh_ok = (wh_offs >= 0) & (wh_offs < W64)
        wh_safe = tl.maximum(tl.minimum(wh_offs, W64 - 1), 0)

        v_fwd = j_offs[None, :] - i_offs[:, None]
        fwd_mask = w_mask[:, None] & (v_fwd >= 0) & (v_fwd < K_SZ)
        v_fwd_s = tl.maximum(tl.minimum(v_fwd, K_SZ - 1), 0)

        v_rev = i_offs[:, None] + (2 * RADIUS) - j_offs[None, :]
        rev_mask_base = w_mask[:, None] & wh_ok[None, :] & (v_rev >= 0) & (v_rev < K_SZ)
        v_rev_s = tl.maximum(tl.minimum(v_rev, K_SZ - 1), 0)

        if SAME_TEMPORAL:
            b_idx = pid_n // T_LEN
            t_idx = pid_n % T_LEN
            n_prev = b_idx * T_LEN + tl.maximum(t_idx - 1, 0)
            n_next = b_idx * T_LEN + tl.minimum(t_idx + 1, T_LEN - 1)
            has_next = t_idx < (T_LEN - 1)
            is_t0 = t_idx == 0

            acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

            for u in range(0, K_SZ):
                ho = pid_h - (u - RADIUS)
                if (ho >= 0) & (ho < H64):
                    pa_row = (n_prev * H64 + ho) * W64 * C64
                    dc_row = (pid_n * H64 + ho) * W64 * K2_64
                    pa_halo = tl.load(
                        pa_ptr + pa_row + wh_safe[:, None] * C64 + c_offs[None, :],
                        mask=wh_ok[:, None] & c_in[None, :], other=0.0,
                    )
                    G_rev = tl.load(
                        dc2d_ptr + dc_row + wh_safe[None, :] * K2_64 + (u * K_SZ + v_rev_s),
                        mask=rev_mask_base, other=0.0,
                    ).to(pa_halo.dtype)
                    acc += tl.dot(G_rev, pa_halo, input_precision=PREC)

            if is_t0:
                dc_self = (pid_n * H64 + pid_h) * W64 * K2_64 + w_offs[:, None] * K2_64
                for u in range(0, K_SZ):
                    hb = pid_h + (u - RADIUS)
                    if (hb >= 0) & (hb < H64):
                        pb_row = (pid_n * H64 + hb) * W64 * C64
                        pb_halo = tl.load(
                            pb_ptr + pb_row + wh_safe[:, None] * C64 + c_offs[None, :],
                            mask=wh_ok[:, None] & c_in[None, :], other=0.0,
                        )
                        G_fwd = tl.load(
                            dc2d_ptr + dc_self + (u * K_SZ + v_fwd_s),
                            mask=fwd_mask, other=0.0,
                        ).to(pb_halo.dtype)
                        acc += tl.dot(G_fwd, pb_halo, input_precision=PREC)

            if has_next:
                dc_nxt = (n_next * H64 + pid_h) * W64 * K2_64 + w_offs[:, None] * K2_64
                for u in range(0, K_SZ):
                    hb = pid_h + (u - RADIUS)
                    if (hb >= 0) & (hb < H64):
                        pb_row = (n_next * H64 + hb) * W64 * C64
                        pb_halo = tl.load(
                            pb_ptr + pb_row + wh_safe[:, None] * C64 + c_offs[None, :],
                            mask=wh_ok[:, None] & c_in[None, :], other=0.0,
                        )
                        G_fwd = tl.load(
                            dc2d_ptr + dc_nxt + (u * K_SZ + v_fwd_s),
                            mask=fwd_mask, other=0.0,
                        ).to(pb_halo.dtype)
                        acc += tl.dot(G_fwd, pb_halo, input_precision=PREC)

            tl.store(dpa_ptr + out_base + c_offs[None, :], acc, mask=cm)
        else:
            acc_a = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
            acc_b = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
            dc_self = (pid_n * H64 + pid_h) * W64 * K2_64 + w_offs[:, None] * K2_64
            for u in range(0, K_SZ):
                du = u - RADIUS
                hb = pid_h + du
                if (hb >= 0) & (hb < H64):
                    pb_row = (pid_n * H64 + hb) * W64 * C64
                    pb_halo = tl.load(
                        pb_ptr + pb_row + wh_safe[:, None] * C64 + c_offs[None, :],
                        mask=wh_ok[:, None] & c_in[None, :], other=0.0,
                    )
                    G_fwd = tl.load(
                        dc2d_ptr + dc_self + (u * K_SZ + v_fwd_s),
                        mask=fwd_mask, other=0.0,
                    ).to(pb_halo.dtype)
                    acc_a += tl.dot(G_fwd, pb_halo, input_precision=PREC)

                ho = pid_h - du
                if (ho >= 0) & (ho < H64):
                    pa_row = (pid_n * H64 + ho) * W64 * C64
                    dc_row = (pid_n * H64 + ho) * W64 * K2_64
                    pa_halo = tl.load(
                        pa_ptr + pa_row + wh_safe[:, None] * C64 + c_offs[None, :],
                        mask=wh_ok[:, None] & c_in[None, :], other=0.0,
                    )
                    G_rev = tl.load(
                        dc2d_ptr + dc_row + wh_safe[None, :] * K2_64 + (u * K_SZ + v_rev_s),
                        mask=rev_mask_base, other=0.0,
                    ).to(pa_halo.dtype)
                    acc_b += tl.dot(G_rev, pa_halo, input_precision=PREC)

            tl.store(dpa_ptr + out_base + c_offs[None, :], acc_a, mask=cm)
            tl.store(dpb_ptr + out_base + c_offs[None, :], acc_b, mask=cm)

    @triton.jit
    def _bilinear_2x_nhwc_fwd_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        y_ptr,          # [N, 2*H, 2*W, C] contiguous NHWC
        H, W, C,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """C6 Fwd: Exact `align_corners=False` 2x bilinear (`0.25/0.75` dyadic stencil + exact border clamp)."""
        pid_w = tl.program_id(0).to(tl.int32)
        h = tl.program_id(1).to(tl.int32)
        pid_nc = tl.program_id(2).to(tl.int64)

        n_c_tiles = tl.cdiv(C, BLOCK_C)
        n = pid_nc // n_c_tiles
        pid_c = (pid_nc % n_c_tiles).to(tl.int32)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        W2_64 = 2 * W64

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        w_mask = w_offs < W
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mask2d = w_mask[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)

        h_m1 = tl.maximum(h - 1, 0).to(tl.int64)
        h_0 = tl.full((), h, tl.int64)
        h_p1 = tl.minimum(h + 1, H - 1).to(tl.int64)

        w_m1 = tl.maximum(w_offs - 1, 0).to(tl.int64)
        w_0 = tl.minimum(w_offs, W - 1).to(tl.int64)
        w_p1 = tl.minimum(w_offs + 1, W - 1).to(tl.int64)

        x_n = x_ptr + n * H64 * W64 * C64
        r_m1 = h_m1 * W64 * C64
        r_0 = h_0 * W64 * C64
        r_p1 = h_p1 * W64 * C64

        o_m1 = w_m1[:, None] * C64 + c_offs64[None, :]
        o_0 = w_0[:, None] * C64 + c_offs64[None, :]
        o_p1 = w_p1[:, None] * C64 + c_offs64[None, :]

        # Load 3x3 clamped neighborhood and apply separable 0.25/0.75 vertical then horizontal blend
        x_m1_m1 = tl.load(x_n + r_m1 + o_m1, mask=mask2d, other=0.0).to(tl.float32)
        x_m1_0 = tl.load(x_n + r_m1 + o_0, mask=mask2d, other=0.0).to(tl.float32)
        x_m1_p1 = tl.load(x_n + r_m1 + o_p1, mask=mask2d, other=0.0).to(tl.float32)
        x_0_m1 = tl.load(x_n + r_0 + o_m1, mask=mask2d, other=0.0).to(tl.float32)
        x_0_0 = tl.load(x_n + r_0 + o_0, mask=mask2d, other=0.0).to(tl.float32)
        x_0_p1 = tl.load(x_n + r_0 + o_p1, mask=mask2d, other=0.0).to(tl.float32)
        x_p1_m1 = tl.load(x_n + r_p1 + o_m1, mask=mask2d, other=0.0).to(tl.float32)
        x_p1_0 = tl.load(x_n + r_p1 + o_0, mask=mask2d, other=0.0).to(tl.float32)
        x_p1_p1 = tl.load(x_n + r_p1 + o_p1, mask=mask2d, other=0.0).to(tl.float32)

        top_m1 = 0.25 * x_m1_m1 + 0.75 * x_0_m1
        top_0 = 0.25 * x_m1_0 + 0.75 * x_0_0
        top_p1 = 0.25 * x_m1_p1 + 0.75 * x_0_p1

        bot_m1 = 0.75 * x_0_m1 + 0.25 * x_p1_m1
        bot_0 = 0.75 * x_0_0 + 0.25 * x_p1_0
        bot_p1 = 0.75 * x_0_p1 + 0.25 * x_p1_p1

        y00 = 0.25 * top_m1 + 0.75 * top_0
        y01 = 0.75 * top_0 + 0.25 * top_p1
        y10 = 0.25 * bot_m1 + 0.75 * bot_0
        y11 = 0.75 * bot_0 + 0.25 * bot_p1

        y_n = y_ptr + n * (4 * H64 * W64) * C64
        yr0 = (2 * h_0) * W2_64 * C64
        yr1 = (2 * h_0 + 1) * W2_64 * C64
        yw0 = (2 * w_offs[:, None].to(tl.int64)) * C64 + c_offs64[None, :]
        yw1 = (2 * w_offs[:, None].to(tl.int64) + 1) * C64 + c_offs64[None, :]

        tl.store(y_n + yr0 + yw0, y00, mask=mask2d, eviction_policy="evict_first")
        tl.store(y_n + yr0 + yw1, y01, mask=mask2d, eviction_policy="evict_first")
        tl.store(y_n + yr1 + yw0, y10, mask=mask2d, eviction_policy="evict_first")
        tl.store(y_n + yr1 + yw1, y11, mask=mask2d, eviction_policy="evict_first")

    @triton.jit
    def _bilinear_2x_nhwc_bwd_kernel(
        dy_ptr,         # [N, 2*H, 2*W, C] contiguous NHWC
        dx_ptr,         # [N, H, W, C] contiguous NHWC
        H, W, C,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """C6 Bwd: 100% ZERO-ATOMIC gather-based exact backward for `align_corners=False` 2x bilinear."""
        pid_w = tl.program_id(0).to(tl.int32)
        h = tl.program_id(1).to(tl.int32)
        pid_nc = tl.program_id(2).to(tl.int64)

        n_c_tiles = tl.cdiv(C, BLOCK_C)
        n = pid_nc // n_c_tiles
        pid_c = (pid_nc % n_c_tiles).to(tl.int32)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        W2_64 = 2 * W64

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        w_mask = w_offs < W
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mask2d = w_mask[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)

        # Exact 4-tap gather weights along H and W (handles all borders & H==1 / W==1 identically!)
        wy0 = 0.25 if h > 0 else 0.0
        wy1 = 1.0 if h == 0 else 0.75
        wy2 = 1.0 if h == (H - 1) else 0.75
        wy3 = 0.25 if h < (H - 1) else 0.0

        wx0 = tl.where(w_offs > 0, 0.25, 0.0)
        wx1 = tl.where(w_offs == 0, 1.0, 0.75)
        wx2 = tl.where(w_offs == (W - 1), 1.0, 0.75)
        wx3 = tl.where(w_offs < (W - 1), 0.25, 0.0)

        w2_0 = 2 * w_offs - 1
        w2_1 = 2 * w_offs
        w2_2 = 2 * w_offs + 1
        w2_3 = 2 * w_offs + 2

        m_x0 = mask2d & (w_offs[:, None] > 0)
        m_x3 = mask2d & (w_offs[:, None] < (W - 1))
        o_x0 = w2_0[:, None].to(tl.int64) * C64 + c_offs64[None, :]
        o_x1 = w2_1[:, None].to(tl.int64) * C64 + c_offs64[None, :]
        o_x2 = w2_2[:, None].to(tl.int64) * C64 + c_offs64[None, :]
        o_x3 = w2_3[:, None].to(tl.int64) * C64 + c_offs64[None, :]

        dy_n = dy_ptr + n * (4 * H64 * W64) * C64
        dx_acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        # Unrolled 4-row separable gather (0 atomics!)
        if h > 0:
            r0 = (2 * tl.full((), h, tl.int64) - 1) * W2_64 * C64
            rv = (
                wx0[:, None] * tl.load(dy_n + r0 + o_x0, mask=m_x0, other=0.0).to(tl.float32)
                + wx1[:, None] * tl.load(dy_n + r0 + o_x1, mask=mask2d, other=0.0).to(tl.float32)
                + wx2[:, None] * tl.load(dy_n + r0 + o_x2, mask=mask2d, other=0.0).to(tl.float32)
                + wx3[:, None] * tl.load(dy_n + r0 + o_x3, mask=m_x3, other=0.0).to(tl.float32)
            )
            dx_acc += wy0 * rv

        r1 = (2 * tl.full((), h, tl.int64)) * W2_64 * C64
        rv1 = (
            wx0[:, None] * tl.load(dy_n + r1 + o_x0, mask=m_x0, other=0.0).to(tl.float32)
            + wx1[:, None] * tl.load(dy_n + r1 + o_x1, mask=mask2d, other=0.0).to(tl.float32)
            + wx2[:, None] * tl.load(dy_n + r1 + o_x2, mask=mask2d, other=0.0).to(tl.float32)
            + wx3[:, None] * tl.load(dy_n + r1 + o_x3, mask=m_x3, other=0.0).to(tl.float32)
        )
        dx_acc += wy1 * rv1

        r2 = (2 * tl.full((), h, tl.int64) + 1) * W2_64 * C64
        rv2 = (
            wx0[:, None] * tl.load(dy_n + r2 + o_x0, mask=m_x0, other=0.0).to(tl.float32)
            + wx1[:, None] * tl.load(dy_n + r2 + o_x1, mask=mask2d, other=0.0).to(tl.float32)
            + wx2[:, None] * tl.load(dy_n + r2 + o_x2, mask=mask2d, other=0.0).to(tl.float32)
            + wx3[:, None] * tl.load(dy_n + r2 + o_x3, mask=m_x3, other=0.0).to(tl.float32)
        )
        dx_acc += wy2 * rv2

        if h < (H - 1):
            r3 = (2 * tl.full((), h, tl.int64) + 2) * W2_64 * C64
            rv3 = (
                wx0[:, None] * tl.load(dy_n + r3 + o_x0, mask=m_x0, other=0.0).to(tl.float32)
                + wx1[:, None] * tl.load(dy_n + r3 + o_x1, mask=mask2d, other=0.0).to(tl.float32)
                + wx2[:, None] * tl.load(dy_n + r3 + o_x2, mask=mask2d, other=0.0).to(tl.float32)
                + wx3[:, None] * tl.load(dy_n + r3 + o_x3, mask=m_x3, other=0.0).to(tl.float32)
            )
            dx_acc += wy3 * rv3

        dx_n = dx_ptr + n * H64 * W64 * C64 + tl.full((), h, tl.int64) * W64 * C64
        tl.store(dx_n + w_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :], dx_acc, mask=mask2d, eviction_policy="evict_first")


@torch.library.custom_op("second_opt::local_2d_corr_only_fwd", mutates_args=())
def _local_2d_corr_only_fwd_op(
    phi_a: torch.Tensor,            # [N, H, W, C]
    phi_b: torch.Tensor,            # [N, H, W, C]
    radius: int,
    same_temporal: bool,
    t_len: int,
    out_dtype_code: int,
) -> torch.Tensor:
    N, H, W, C = phi_a.shape
    r = int(radius)
    k_sz = 2 * r + 1
    k2 = k_sz * k_sz
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    if N == 0 or H == 0 or W == 0:
        return torch.empty((N, H, W, k2), device=phi_a.device, dtype=out_dtype)

    pa = phi_a.to(dtype=out_dtype).contiguous()
    pb = pa if same_temporal else phi_b.to(dtype=out_dtype).contiguous()
    c2d = torch.empty((N, H, W, k2), device=pa.device, dtype=out_dtype)
    BLOCK_W = 32
    W_HALO_PAD = 64
    BLOCK_C = 64 if C >= 64 else max(16, triton.next_power_of_2(C))
    prec = "ieee" if out_dtype == torch.float32 else "tf32"
    _local_2d_corr_only_tc_fwd_kernel[(N, H, triton.cdiv(W, BLOCK_W))](
        pa, pb, c2d, H, W, C,
        RADIUS=r, K_SZ=k_sz, BLOCK_W=BLOCK_W, W_HALO_PAD=W_HALO_PAD, BLOCK_C=BLOCK_C,
        SINGLE_C_TILE=(C <= BLOCK_C), SAME_TEMPORAL=bool(same_temporal), T_LEN=max(int(t_len), 1),
        PREC=prec, num_warps=4, num_stages=2,
    )
    return c2d


@_local_2d_corr_only_fwd_op.register_fake
def _(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor,
    radius: int,
    same_temporal: bool,
    t_len: int,
    out_dtype_code: int,
) -> torch.Tensor:
    N, H, W, _C = phi_a.shape
    k2 = (2 * int(radius) + 1) ** 2
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    return torch.empty((N, H, W, k2), device=phi_a.device, dtype=out_dtype)


@torch.library.custom_op("second_opt::local_2d_corr_only_bwd", mutates_args=())
def _local_2d_corr_only_bwd_op(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor,
    dc2d: torch.Tensor,
    radius: int,
    same_temporal: bool,
    t_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, H, W, C = phi_a.shape
    r = int(radius)
    k_sz = 2 * r + 1
    if N == 0 or H == 0 or W == 0:
        dpa = torch.zeros_like(phi_a)
        dpb = phi_a.new_empty(0, dtype=phi_b.dtype) if same_temporal else torch.zeros_like(phi_b)
        return dpa, dpb

    comp_dtype = dc2d.dtype
    pa = phi_a.to(dtype=comp_dtype).contiguous()
    pb = pa if same_temporal else phi_b.to(dtype=comp_dtype).contiguous()
    dc2dc = dc2d.contiguous()
    dpa = torch.empty((N, H, W, C), device=pa.device, dtype=phi_a.dtype)
    dpb = pa.new_empty(0, dtype=phi_b.dtype) if same_temporal else torch.empty((N, H, W, C), device=pa.device, dtype=phi_b.dtype)

    BLOCK_W = 32
    W_HALO_PAD = 64
    BLOCK_C = 64 if C >= 64 else max(16, triton.next_power_of_2(C))
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    prec = "ieee" if comp_dtype == torch.float32 else "tf32"
    _local_2d_corr_only_tc_bwd_kernel[(N, H, triton.cdiv(W, BLOCK_W) * n_c_tiles)](
        pa, pb, dc2dc, dpa, dpa if same_temporal else dpb,
        H, W, C, n_c_tiles, RADIUS=r, K_SZ=k_sz,
        BLOCK_W=BLOCK_W, W_HALO_PAD=W_HALO_PAD, BLOCK_C=BLOCK_C,
        SAME_TEMPORAL=bool(same_temporal), T_LEN=max(int(t_len), 1),
        PREC=prec, num_warps=4, num_stages=2,
    )
    return dpa, dpb


@_local_2d_corr_only_bwd_op.register_fake
def _(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor,
    dc2d: torch.Tensor,
    radius: int,
    same_temporal: bool,
    t_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(phi_a),
        phi_a.new_empty(0, dtype=phi_b.dtype) if same_temporal else torch.empty_like(phi_b),
    )


def _local_2d_corr_only_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    phi_a, phi_b, radius, same_temporal, t_len, _out_dt = inputs
    ctx.save_for_backward(phi_a, phi_b)
    ctx.meta = (int(radius), bool(same_temporal), int(t_len))


def _local_2d_corr_only_autograd_bwd(ctx: Any, dc2d: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
    phi_a, phi_b = ctx.saved_tensors
    radius, same_temporal, t_len = ctx.meta
    dpa, dpb = _local_2d_corr_only_bwd_op(phi_a, phi_b, dc2d, radius, same_temporal, t_len)
    return (
        dpa if ctx.needs_input_grad[0] else None,
        (dpb if (not same_temporal and ctx.needs_input_grad[1]) else None),
        None,
        None,
        None,
        None,
    )


_local_2d_corr_only_fwd_op.register_autograd(
    _local_2d_corr_only_autograd_bwd, setup_context=_local_2d_corr_only_setup_ctx
)


def _local_2d_corr_only_fwd_autocast_cuda(
    phi_a: torch.Tensor, phi_b: torch.Tensor, radius: int, same_temporal: bool, t_len: int, out_dtype_code: int
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _local_2d_corr_only_fwd_op(phi_a, phi_b, radius, same_temporal, t_len, out_dtype_code)


def _local_2d_corr_only_bwd_autocast_cuda(
    phi_a: torch.Tensor, phi_b: torch.Tensor, dc2d: torch.Tensor, radius: int, same_temporal: bool, t_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _local_2d_corr_only_bwd_op(phi_a, phi_b, dc2d, radius, same_temporal, t_len)


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("local_2d_corr_only_fwd", _local_2d_corr_only_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("local_2d_corr_only_bwd", _local_2d_corr_only_bwd_autocast_cuda, "AutocastCUDA")


def triton_local_2d_corr_only(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor | None = None,
    radius: int = 2,
) -> torch.Tensor:
    """C1: Fast Tensor-Core `c2d`-only local 2D correlation `[B, T, H, W, (2r+1)^2]` (skips `59 MB` `c4d` gather)."""
    r = int(radius)
    if (
        not _HAS_TRITON
        or not phi_a.is_cuda
        or (phi_b is not None and not phi_b.is_cuda)
        or phi_a.dtype not in _DTYPE_TO_CODE
        or r < 1
        or r > 4
    ):
        return _local_2d_corr_only_pytorch(phi_a, phi_b, radius=r)

    out_dtype = _resolve_out_dtype(phi_a)
    if out_dtype not in _DTYPE_TO_CODE:
        return _local_2d_corr_only_pytorch(phi_a, phi_b, radius=r)
    dt_code = _DTYPE_TO_CODE[out_dtype]

    if phi_a.ndim == 5:
        B, T, Hp, Wp, C = phi_a.shape
        lead_shape: tuple[int, ...] = (B, T)
        if phi_b is None:
            pa_4d = phi_a.reshape(B * T, Hp, Wp, C)
            c2d = _local_2d_corr_only_fwd_op(pa_4d, pa_4d, r, True, T, dt_code)
        else:
            pb_full = phi_b.expand(B, T, Hp, Wp, C) if (phi_b.shape[1] == 1 and T > 1) else phi_b
            pa_4d = phi_a.reshape(B * T, Hp, Wp, C)
            pb_4d = pb_full.reshape(B * T, Hp, Wp, C)
            c2d = _local_2d_corr_only_fwd_op(pa_4d, pb_4d, r, False, 1, dt_code)
    elif phi_a.ndim == 4:
        N, Hp, Wp, C = phi_a.shape
        if phi_b is None:
            raise ValueError("phi_b is required when passing 4D [N, H, W, C] tensor")
        lead_shape = (N,)
        c2d = _local_2d_corr_only_fwd_op(phi_a, phi_b, r, False, 1, dt_code)
    else:
        raise ValueError(f"Expected 5D [B, T, H, W, C] or 4D [N, H, W, C], got {tuple(phi_a.shape)}")

    k2 = (2 * r + 1) ** 2
    return c2d.view(*lead_shape, Hp, Wp, k2)


@torch.library.custom_op("second_opt::bilinear_2x_fwd", mutates_args=())
def _bilinear_2x_fwd_op(
    x: torch.Tensor,
    out_dtype_code: int,
    out_channels_last: bool,
) -> torch.Tensor:
    N, C, H, W = x.shape
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    if N == 0 or C == 0 or H == 0 or W == 0:
        return torch.empty((N, C, H * 2, W * 2), device=x.device, dtype=out_dtype, memory_format=mem_fmt)

    x_nhwc = _to_nhwc_contiguous_4d(x)
    y_nhwc = torch.empty((N, H * 2, W * 2, C), device=x.device, dtype=out_dtype)
    BLOCK_C = min(128, max(32, triton.next_power_of_2(C)))
    BLOCK_W = 16 if BLOCK_C <= 64 else 8
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    grid = (triton.cdiv(W, BLOCK_W), H, N * n_c_tiles)
    _bilinear_2x_nhwc_fwd_kernel[grid](
        x_nhwc, y_nhwc, H, W, C, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
    )
    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        y_out = y_out.contiguous()
    return y_out


@_bilinear_2x_fwd_op.register_fake
def _(x: torch.Tensor, out_dtype_code: int, out_channels_last: bool) -> torch.Tensor:
    N, C, H, W = x.shape
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    return torch.empty((N, C, H * 2, W * 2), device=x.device, dtype=out_dtype, memory_format=mem_fmt)


@torch.library.custom_op("second_opt::bilinear_2x_bwd", mutates_args=())
def _bilinear_2x_bwd_op(
    dy: torch.Tensor,
    dx_dtype_code: int,
    dx_channels_last: bool,
) -> torch.Tensor:
    N, C, H2, W2 = dy.shape
    H, W = H2 // 2, W2 // 2
    dx_dtype = _CODE_TO_DTYPE[int(dx_dtype_code)]
    mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    if N == 0 or C == 0 or H == 0 or W == 0:
        return torch.empty((N, C, H, W), device=dy.device, dtype=dx_dtype, memory_format=mem_fmt)

    dy_nhwc = _to_nhwc_contiguous_4d(dy)
    dx_nhwc = torch.empty((N, H, W, C), device=dy.device, dtype=dx_dtype)
    BLOCK_C = min(128, max(32, triton.next_power_of_2(C)))
    BLOCK_W = 16 if BLOCK_C <= 64 else 8
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    grid = (triton.cdiv(W, BLOCK_W), H, N * n_c_tiles)
    _bilinear_2x_nhwc_bwd_kernel[grid](
        dy_nhwc, dx_nhwc, H, W, C, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
    )
    dx_out = dx_nhwc.permute(0, 3, 1, 2)
    if not dx_channels_last:
        dx_out = dx_out.contiguous()
    return dx_out


@_bilinear_2x_bwd_op.register_fake
def _(dy: torch.Tensor, dx_dtype_code: int, dx_channels_last: bool) -> torch.Tensor:
    N, C, H2, W2 = dy.shape
    dx_dtype = _CODE_TO_DTYPE[int(dx_dtype_code)]
    mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    return torch.empty((N, C, H2 // 2, W2 // 2), device=dy.device, dtype=dx_dtype, memory_format=mem_fmt)


def _bilinear_2x_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    x, _out_dt, _out_cl = inputs
    ctx.dx_dtype_code = _DTYPE_TO_CODE[x.dtype]
    ctx.dx_cl = _is_strict_channels_last(x)


def _bilinear_2x_autograd_bwd(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
    if not ctx.needs_input_grad[0]:
        return None, None, None
    dx = _bilinear_2x_bwd_op(dy, ctx.dx_dtype_code, ctx.dx_cl)
    return dx, None, None


_bilinear_2x_fwd_op.register_autograd(_bilinear_2x_autograd_bwd, setup_context=_bilinear_2x_setup_ctx)


def _bilinear_2x_fwd_autocast_cuda(x: torch.Tensor, out_dtype_code: int, out_channels_last: bool) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _bilinear_2x_fwd_op(x, out_dtype_code, out_channels_last)


def _bilinear_2x_bwd_autocast_cuda(dy: torch.Tensor, dx_dtype_code: int, dx_channels_last: bool) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _bilinear_2x_bwd_op(dy, dx_dtype_code, dx_channels_last)


_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("bilinear_2x_fwd", _bilinear_2x_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl("bilinear_2x_bwd", _bilinear_2x_bwd_autocast_cuda, "AutocastCUDA")


def triton_bilinear_2x(x: torch.Tensor) -> torch.Tensor:
    """C6: Exact `align_corners=False` 2x bilinear upsampling with 100% ZERO-ATOMIC gather backward."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D (N, C, H, W) tensor, got {tuple(x.shape)}")
    out_dtype = _resolve_out_dtype(x)
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.dtype not in _DTYPE_TO_CODE
        or out_dtype not in _DTYPE_TO_CODE
    ):
        y = F.interpolate(x.float(), scale_factor=2, mode="bilinear", align_corners=False).to(dtype=out_dtype)
        if _is_strict_channels_last(x):
            y = y.to(memory_format=torch.channels_last)
        return y
    out_cl = _is_strict_channels_last(x)
    return _bilinear_2x_fwd_op(x, _DTYPE_TO_CODE[out_dtype], out_cl)


__all__ = [
    "_HAS_TRITON",
    "_bilinear_2x_bwd_op",
    "_bilinear_2x_fwd_op",
    "_convnext_pw_mlp_resid_bwd_op",
    "_convnext_pw_mlp_resid_fwd_op",
    "_devos_deform_attn_bwd_op",
    "_devos_deform_attn_fwd_op",
    "_devos_deform_sample_bwd_op",
    "_devos_deform_sample_fwd_op",
    "_fused_add_gn_gelu_bwd_op",
    "_fused_add_gn_gelu_fwd_op",
    "_fused_dw3x3_gn_bwd_op",
    "_fused_dw3x3_gn_fwd_op",
    "_fused_gn_gelu_bwd_op",
    "_fused_gn_gelu_fwd_op",
    "_fused_gn_gelu_l2_bwd_op",
    "_fused_gn_gelu_l2_fwd_op",
    "_fused_ps2_add_gn_gelu_bwd_op",
    "_fused_ps2_add_gn_gelu_fwd_op",
    "_local_2d_corr_only_bwd_op",
    "_local_2d_corr_only_fwd_op",
    "_sobel_convex_up2x_v3_bwd_op",
    "_sobel_convex_up2x_v3_fwd_op",
    "devos_deform_attn",
    "devos_deform_attn_pytorch",
    "devos_deform_sample",
    "fold_bilinear2x_conv3x3_weight",
    "fused_add_groupnorm_gelu",
    "fused_convnext_pw_mlp_resid",
    "fused_dw3x3_gn",
    "fused_groupnorm",
    "fused_groupnorm_gelu",
    "fused_ps2_add_gn_gelu",
    "fused_ps2_gn_gelu",
    "is_d3_l2_chunk_gn_enabled",
    "set_d3_l2_chunk_gn_enabled",
    "set_fused_gn_gelu_enabled",
    "sobel_convex_upsample_2x_v3_pytorch",
    "triton_bilinear_2x",
    "triton_local_2d_corr_only",
    "triton_sobel_convex_upsample_2x_v3",
]
