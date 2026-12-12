"""Task G8 Part B-1 (GroupNorm half): bit-exact software-pipelined NHWC GroupNorm(+GELU) kernels + reversible drop-in.

Walnut port of `f216ae6:g8_gn_sm103.py`:
  - Defaults `s19=False` and makes the optional `s19` import lazy/safe (never crashes in Walnut where `s19` is absent).
  - Retargets Walnut's live NHWC GroupNorm+GELU paths (`second_opt.vos.fused_gn_gelu`: `_nhwc_add_gn_*` and
    `_nhwc_ps2_add_gn_*`, reached by both direct `fused_add_gn_gelu` / `fused_ps2_add_gn_gelu` and 5b `_init_fn`).
  - Keeps `dz` in FP32 throughout `ds`/`db` accumulation and `dX` correction in all kernels (fixing the CroissAttn BF16
    rounding finding on the optional s19 GN+GELU backward and matching forward/backward affine arithmetic), and
    initializes empty-shape `[N, G]` stats cleanly instead of returning uninitialized memory.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

from second_opt.vos import fused_gn_gelu as _fgg

if _HAS_TRITON:
    from second_opt.vos.fused_gn_gelu import (  # noqa: F401  (Triton-resolved jit helpers)
        _fast_gelu_exact_bwd_f32,
        _fast_gelu_exact_fwd_f32,
        _stable_tanh,
    )

# Optional legacy s19 hook is disabled in Walnut (zero external lab imports).
_s19 = None
_ORIG_S19_FWD_CORE = None
_ORIG_S19_BWD_CORE = None
_HAS_S19 = False

# Pipelining depth per kernel (tuned on GB300 at the FULL-stack shapes; any value is bit-exact).
NS_STATS = 4
NS_BWD_P1 = 3
NS_PW = 3  # elementwise TILES_PER_CTA loops (s19 fwd pass 2 / bwd pass 2)
NS_UP_STATS = 4
NS_UP_BWD_P1 = 3
UP_P2_TPC = 8
UP_P2_NS = 3

_G8_GN_COMPILED_KERNELS: dict[Any, Any] = {}


def get_g8_gn_compiled_kernels() -> dict[Any, Any]:
    return dict(_G8_GN_COMPILED_KERNELS)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _G8_GN_COMPILED_KERNELS:
        _G8_GN_COMPILED_KERNELS[key] = ck


# =============================================================================
# (A) Optional s17/s19 `gn_gelu_fast` family -- pipelined copies (FP32 dz fixed)
# =============================================================================

if _HAS_TRITON and _HAS_S19:  # pragma: no cover

    @triton.jit
    def _g8_gn_stats_p1_kernel(
        x_ptr, part_cnt_ptr, part_mean_ptr, part_m2_ptr,
        HW, C,
        SPLIT_HW: tl.constexpr, BLOCK_HW: tl.constexpr, BLOCK_C: tl.constexpr, NS: tl.constexpr,
    ):
        """== `s17._s17_gn_stats_pass1_kernel` (median-of-3 anchor-shifted partial moments) + pipelined tile loops."""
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
        hw_start = t_start * BLOCK_HW
        hw_end_excl = tl.minimum(t_end * BLOCK_HW, HW)
        cnt_i = tl.maximum(hw_end_excl - hw_start, 0)
        cnt = cnt_i.to(tl.float32)
        ns_idx = n * SPLIT_HW + pid_s.to(tl.int64)
        if pid_c == 0:
            tl.store(part_cnt_ptr + ns_idx, cnt)
        if cnt_i > 0:
            p0 = tl.full((), hw_start, tl.int64)
            p2 = tl.full((), hw_end_excl - 1, tl.int64)
            p1 = (p0 + p2) >> 1
            a0 = tl.load(x_base_ptr + p0 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            a1 = tl.load(x_base_ptr + p1 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            a2 = tl.load(x_base_ptr + p2 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            shift_c = tl.maximum(tl.minimum(a0, a1), tl.minimum(tl.maximum(a0, a1), a2))
            sum_tile = tl.zeros((BLOCK_HW, BLOCK_C), dtype=tl.float32)
            sq_tile = tl.zeros((BLOCK_HW, BLOCK_C), dtype=tl.float32)
            hw_r = tl.arange(0, BLOCK_HW)
            full_end = tl.minimum(t_end, HW // BLOCK_HW)
            for ti in tl.range(t_start, full_end, num_stages=NS):
                hw_offs = ti * BLOCK_HW + hw_r
                ptrs = x_base_ptr + hw_offs[:, None].to(tl.int64) * C64 + c_offs[None, :]
                xf = tl.load(ptrs, mask=c_mask[None, :], other=0.0).to(tl.float32)
                d = xf - shift_c[None, :]
                sum_tile += d
                sq_tile += d * d
            for ti in tl.range(full_end, t_end, num_stages=NS):
                hw_offs = ti * BLOCK_HW + hw_r
                hm = hw_offs < HW
                m2 = hm[:, None] & c_mask[None, :]
                ptrs = x_base_ptr + hw_offs[:, None].to(tl.int64) * C64 + c_offs[None, :]
                xf = tl.load(ptrs, mask=m2, other=0.0).to(tl.float32)
                d = tl.where(hm[:, None], xf - shift_c[None, :], 0.0)
                sum_tile += d
                sq_tile += d * d
            s1 = tl.sum(sum_tile, axis=0)
            s2 = tl.sum(sq_tile, axis=0)
            mean_s = s1 / cnt
            m2_c = tl.maximum(s2 - s1 * mean_s, 0.0)
            mean_c = shift_c + mean_s
        else:
            mean_c = tl.zeros((BLOCK_C,), dtype=tl.float32)
            m2_c = tl.zeros((BLOCK_C,), dtype=tl.float32)
        out_base = ns_idx * C64 + c_offs.to(tl.int64)
        tl.store(part_mean_ptr + out_base, mean_c, mask=c_mask)
        tl.store(part_m2_ptr + out_base, m2_c, mask=c_mask)

    @triton.jit
    def _g8_gn_fwd_p2_kernel(
        x_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr, y_ptr,
        HW,
        C: tl.constexpr, G: tl.constexpr, C_PER_G: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr, GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr, TILES_PER_CTA: tl.constexpr, NS: tl.constexpr,
    ):
        """Pipelined s19 fwd pass 2 with affine order `((x - mean) * rstd) * weight + bias` matching backward."""
        pid_blk = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        HW64 = tl.full((), HW, tl.int64)
        c_offs = tl.arange(0, C)
        g_offs = (c_offs // C_PER_G).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G + g_offs)
        rstd_c = tl.load(rstd_ptr + n * G + g_offs)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs).to(tl.float32)
        x_n = x_ptr + n * HW64 * C
        y_n = y_ptr + n * HW64 * C
        hw_r = tl.arange(0, BLOCK_HW)
        base_tile = pid_blk * TILES_PER_CTA
        for dt in tl.range(0, TILES_PER_CTA, num_stages=NS):
            hw_offs = (base_tile + dt) * BLOCK_HW + hw_r
            hm = hw_offs < HW
            offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
            xf = tl.load(x_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            z = (xf - mean_c[None, :]) * rstd_c[None, :]
            if HAS_WEIGHT:
                z = z * w_c[None, :]
            if HAS_BIAS:
                z = z + b_c[None, :]
            if GELU_MODE == 1:
                y = _gelu_fwd_exact_f32(z)
            elif GELU_MODE == 2:
                u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
                y = 0.5 * z * (1.0 + _s19_stable_tanh(u))
            else:
                y = z
            tl.store(y_n + offs, y, mask=hm[:, None])

    @triton.jit
    def _g8_gn_bwd_p1_kernel(
        dy_ptr, x_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr, part_ds_ptr, part_db_ptr, dz_out_ptr,
        HW,
        C: tl.constexpr, G: tl.constexpr, C_PER_G: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr, GELU_MODE: tl.constexpr, STORE_DZ: tl.constexpr,
        SPLIT_HW: tl.constexpr, BLOCK_HW: tl.constexpr, NS: tl.constexpr,
    ):
        """Pipelined s19 bwd pass 1 keeping `dz` strictly in FP32 through `ds`/`db` accumulation and `dz_out`."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        HW64 = tl.full((), HW, tl.int64)
        c_offs = tl.arange(0, C)
        g_offs = (c_offs // C_PER_G).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G + g_offs)
        rstd_c = tl.load(rstd_ptr + n * G + g_offs)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs).to(tl.float32)
        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)
        ds_tile = tl.zeros((BLOCK_HW, C), dtype=tl.float32)
        db_tile = tl.zeros((BLOCK_HW, C), dtype=tl.float32)
        x_n = x_ptr + n * HW64 * C
        dy_n = dy_ptr + n * HW64 * C
        dz_n = dz_out_ptr + n * HW64 * C
        hw_r = tl.arange(0, BLOCK_HW)
        full_end = tl.maximum(t_start, tl.minimum(t_end, HW // BLOCK_HW))
        for ti in tl.range(t_start, full_end, num_stages=NS):
            hw_offs = ti * BLOCK_HW + hw_r
            offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
            xf = tl.load(x_n + offs).to(tl.float32)
            dyf = tl.load(dy_n + offs).to(tl.float32)
            x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]
            if GELU_MODE != 0:
                z = x_hat * w_c[None, :] if HAS_WEIGHT else x_hat
                if HAS_BIAS:
                    z = z + b_c[None, :]
                if GELU_MODE == 1:
                    _, gp = _gelu_fwd_bwd_exact_f32(z)
                    dz = dyf * gp
                else:
                    k0 = 0.7978845608028654
                    k1 = 0.044715
                    z2 = z * z
                    u = k0 * (z + k1 * z * z2)
                    t = _s19_stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
                if STORE_DZ:
                    tl.store(dz_n + offs, dz)
            else:
                dz = dyf
            ds_tile += dz * x_hat
            db_tile += dz
        for ti in tl.range(full_end, t_end, num_stages=NS):
            hw_offs = ti * BLOCK_HW + hw_r
            hm = hw_offs < HW
            offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
            xf = tl.load(x_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            dyf = tl.load(dy_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]
            if GELU_MODE != 0:
                z = x_hat * w_c[None, :] if HAS_WEIGHT else x_hat
                if HAS_BIAS:
                    z = z + b_c[None, :]
                if GELU_MODE == 1:
                    _, gp = _gelu_fwd_bwd_exact_f32(z)
                    dz = dyf * gp
                else:
                    k0 = 0.7978845608028654
                    k1 = 0.044715
                    z2 = z * z
                    u = k0 * (z + k1 * z * z2)
                    t = _s19_stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
                if STORE_DZ:
                    tl.store(dz_n + offs, dz, mask=hm[:, None])
            else:
                dz = dyf
            dz = tl.where(hm[:, None], dz, 0.0)
            ds_tile += dz * x_hat
            db_tile += dz
        out_base = (n * SPLIT_HW + pid_s.to(tl.int64)) * C + c_offs.to(tl.int64)
        tl.store(part_ds_ptr + out_base, tl.sum(ds_tile, axis=0))
        tl.store(part_db_ptr + out_base, tl.sum(db_tile, axis=0))

    @triton.jit
    def _g8_gn_bwd_p2_kernel(
        dz_ptr, x_ptr, w_ptr, mean_ptr, rstd_ptr, c1_ptr, c2_ptr, dx_ptr,
        HW,
        C: tl.constexpr, G: tl.constexpr, C_PER_G: tl.constexpr, HAS_WEIGHT: tl.constexpr,
        BLOCK_HW: tl.constexpr, TILES_PER_CTA: tl.constexpr, NS: tl.constexpr,
    ):
        """== `s19._s19_gn_bwd_pass2_vec_kernel` + pipelined TILES_PER_CTA loop."""
        pid_blk = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        HW64 = tl.full((), HW, tl.int64)
        c_offs = tl.arange(0, C)
        g_offs = (c_offs // C_PER_G).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G + g_offs)
        rstd_c = tl.load(rstd_ptr + n * G + g_offs)
        c1_c = tl.load(c1_ptr + n * G + g_offs)
        c2_c = tl.load(c2_ptr + n * G + g_offs)
        w_c = tl.load(w_ptr + c_offs).to(tl.float32) if HAS_WEIGHT else tl.full((C,), 1.0, tl.float32)
        b_c = -c1_c * rstd_c * rstd_c
        x_n = x_ptr + n * HW64 * C
        dz_n = dz_ptr + n * HW64 * C
        dx_n = dx_ptr + n * HW64 * C
        hw_r = tl.arange(0, BLOCK_HW)
        base_tile = pid_blk * TILES_PER_CTA
        for dt in tl.range(0, TILES_PER_CTA, num_stages=NS):
            hw_offs = (base_tile + dt) * BLOCK_HW + hw_r
            hm = hw_offs < HW
            offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
            xf = tl.load(x_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            dzf = tl.load(dz_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            dx = (libdevice.mul_rn(dzf, w_c[None, :]) - c2_c[None, :]) * rstd_c[None, :] + (xf - mean_c[None, :]) * b_c[None, :]
            tl.store(dx_n + offs, dx, mask=hm[:, None])


def g8_s19_gn_fwd_core(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optional drop-in for `s19._s19_gn_fwd_core` (unavailable in Walnut unless s19 is installed)."""
    if not _HAS_S19 or _s19 is None:
        raise RuntimeError("s19_2tap_vosloss_fast is not installed; use patch_walnut_h4k4_g8_gn(s19=False, upstream=True).")
    s = _s19
    N, C, H, W = x.shape
    G = int(num_groups)
    HW = H * W
    out_dt = s._resolve_compute_dtype(x)
    is_cl = s._is_channels_last_4d(x)
    if N == 0 or HW == 0 or C == 0:
        rstd_init = (1.0 / math.sqrt(float(eps))) if float(eps) > 0.0 else 0.0
        return (
            s._empty_like_layout((N, C, H, W), x.device, out_dt, is_cl),
            torch.zeros((N, G), device=x.device, dtype=torch.float32),
            torch.full((N, G), rstd_init, device=x.device, dtype=torch.float32),
        )
    if (not x.is_cuda) or (not s._HAS_TRITON) or out_dt == torch.float64 or C not in s._SUPPORTED_FAST_GN_C or (C % G) != 0:
        return s._s19_gn_fwd_pytorch_with_stats(x, weight, bias, G, eps, gelu_mode)
    if (
        out_dt == torch.float32
        or HW % 16 != 0 or weight is None or bias is None or (C // G == 1 and C >= 64)
    ):
        return _ORIG_S19_FWD_CORE(x, weight, bias, num_groups, eps, gelu_mode)

    dev = x.device
    stream_h = torch.cuda.current_stream(dev).cuda_stream
    x_in = x if x.dtype == out_dt else x.to(dtype=out_dt)
    x_nhwc = s._to_nhwc_contig(x_in)
    c_per_g = C // G
    block_hw, split_hw, tpc, nw = s._s19_choose_gn_tile(HW, C)
    cpg_tile = min(32, 1 << (max(1, c_per_g) - 1).bit_length())

    part_cnt = torch.empty((N, split_hw), device=dev, dtype=torch.float32)
    part_mean = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)
    part_m2 = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)
    mean_out = torch.empty((N, G), device=dev, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=dev, dtype=torch.float32)

    block_c_p1 = 128 if C > 128 else C
    nw_p1 = 4
    gz_p1 = C // block_c_p1
    ns_st, ns_pw = NS_STATS, NS_PW
    k_p1 = ("g8gn_sp1", split_hw, block_hw, block_c_p1, nw_p1, out_dt, ns_st)
    a_p1 = (x_nhwc, part_cnt, part_mean, part_m2, HW, C)
    if not s._try_fast_run(k_p1, split_hw, N, gz_p1, stream_h, a_p1):
        s._fast_triton_launch(
            _g8_gn_stats_p1_kernel, "g8_gn_stats_p1", k_p1, (split_hw, N, gz_p1), a_p1,
            {"SPLIT_HW": split_hw, "BLOCK_HW": block_hw, "BLOCK_C": block_c_p1, "NS": ns_st, "num_warps": nw_p1},
            dev, stream_h,
        )

    k_sm = ("gn_sm", c_per_g, split_hw, cpg_tile)
    a_sm = (part_cnt, part_mean, part_m2, mean_out, rstd_out, C, G, float(eps))
    if not s._try_fast_run(k_sm, N, G, 1, stream_h, a_sm):
        s._fast_triton_launch(
            s._get_s17()._s17_gn_stats_merge_vec_kernel, "s19_gn_stats_merge", k_sm, (N, G), a_sm,
            {"C_PER_G": c_per_g, "SPLIT_HW": split_hw, "CPG_TILE": cpg_tile, "num_warps": 4},
            dev, stream_h,
        )

    has_w = weight is not None
    has_b = bias is not None
    w_t = weight.contiguous() if has_w else mean_out
    b_t = bias.contiguous() if has_b else mean_out
    y_nhwc = torch.empty((N, H, W, C), device=dev, dtype=out_dt)
    n_blk = (((HW + block_hw - 1) // block_hw) + tpc - 1) // tpc
    k_fp2 = ("g8gn_fp2", C, G, has_w, has_b, gelu_mode, block_hw, tpc, nw, out_dt, w_t.dtype, b_t.dtype, ns_pw)
    a_fp2 = (x_nhwc, w_t, b_t, mean_out, rstd_out, y_nhwc, HW)
    if not s._try_fast_run(k_fp2, n_blk, N, 1, stream_h, a_fp2):
        s._fast_triton_launch(
            _g8_gn_fwd_p2_kernel, "g8_gn_fwd_p2", k_fp2, (n_blk, N), a_fp2,
            {
                "C": C, "G": G, "C_PER_G": c_per_g, "HAS_WEIGHT": has_w, "HAS_BIAS": has_b,
                "GELU_MODE": gelu_mode, "BLOCK_HW": block_hw, "TILES_PER_CTA": tpc, "NS": ns_pw, "num_warps": nw,
            },
            dev, stream_h,
        )
    return s._from_nhwc_to_layout(y_nhwc, is_cl), mean_out, rstd_out


def g8_s19_gn_bwd_core(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optional drop-in for `s19._s19_gn_bwd_core` keeping `dz` in FP32 through `ds`/`db` and `dx`."""
    if not _HAS_S19 or _s19 is None:
        raise RuntimeError("s19_2tap_vosloss_fast is not installed; use patch_walnut_h4k4_g8_gn(s19=False, upstream=True).")
    s = _s19
    N, C, H, W = x.shape
    G = int(num_groups)
    HW = H * W
    is_cl = s._is_channels_last_4d(x)
    if N == 0 or HW == 0 or C == 0:
        return (
            s._empty_like_layout((N, C, H, W), x.device, x.dtype, is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype),
            torch.zeros_like(weight) if (weight is not None and need_dw) else torch.empty((0,), device=x.device, dtype=x.dtype),
            torch.zeros_like(bias) if (bias is not None and need_db) else torch.empty((0,), device=x.device, dtype=x.dtype),
        )
    if (not x.is_cuda) or (not s._HAS_TRITON) or x.dtype == torch.float64 or C not in s._SUPPORTED_FAST_GN_C or (C % G) != 0:
        return s._s19_gn_bwd_pytorch(dy, x, weight, bias, mean, rstd, G, eps, gelu_mode, need_dx, need_dw, need_db)
    if x.dtype == torch.float32 or gelu_mode not in (0, 1) or weight is None or bias is None or HW % 16 != 0:
        return _ORIG_S19_BWD_CORE(dy, x, weight, bias, mean, rstd, num_groups, eps, gelu_mode, need_dx, need_dw, need_db)

    dev = x.device
    stream_h = torch.cuda.current_stream(dev).cuda_stream
    x_nhwc = s._to_nhwc_contig(x)
    dy_nhwc = s._to_nhwc_contig(dy if dy.dtype == x.dtype else dy.to(dtype=x.dtype))
    c_per_g = C // G
    block_hw, split_hw, tpc, nw = s._s19_choose_gn_tile(HW, C)
    cpg_tile = min(32, 1 << (max(1, c_per_g) - 1).bit_length())

    has_w = weight is not None
    has_b = bias is not None
    w_t = weight.contiguous() if has_w else mean
    b_t = bias.contiguous() if has_b else mean
    store_dz = bool(need_dx and gelu_mode != 0)
    # Keep intermediate `dz` in FP32 so pass 2 (`dX`) matches the FP32 `ds`/`db` reductions with no BF16 boundary.
    dz_buf = torch.empty((N, H, W, C), device=dev, dtype=torch.float32) if store_dz else torch.empty((1,), device=dev, dtype=torch.float32)
    dx_nhwc = torch.empty((N, H, W, C), device=dev, dtype=x.dtype) if need_dx else torch.empty((1,), device=dev, dtype=x.dtype)
    part_ds = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)
    part_db = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)

    nw_bp1 = 8 if (gelu_mode == s._GELU_TANH and block_hw * C >= 2048) else nw
    ns_b1, ns_pw = NS_BWD_P1, NS_PW
    k_bp1 = ("g8gn_bp1_f32", C, G, has_w, has_b, gelu_mode, store_dz, split_hw, block_hw, nw_bp1, x.dtype, w_t.dtype, b_t.dtype, ns_b1)
    a_bp1 = (dy_nhwc, x_nhwc, w_t, b_t, mean, rstd, part_ds, part_db, dz_buf, HW)
    if not s._try_fast_run(k_bp1, split_hw, N, 1, stream_h, a_bp1):
        s._fast_triton_launch(
            _g8_gn_bwd_p1_kernel, "g8_gn_bwd_p1", k_bp1, (split_hw, N), a_bp1,
            {
                "C": C, "G": G, "C_PER_G": c_per_g, "HAS_WEIGHT": has_w, "HAS_BIAS": has_b,
                "GELU_MODE": gelu_mode, "STORE_DZ": store_dz, "SPLIT_HW": split_hw, "BLOCK_HW": block_hw,
                "NS": ns_b1, "num_warps": nw_bp1,
            },
            dev, stream_h,
        )

    ds_nc = torch.empty((N, C), device=dev, dtype=torch.float32)
    db_nc = torch.empty((N, C), device=dev, dtype=torch.float32)
    c1 = torch.empty((N, G), device=dev, dtype=torch.float32)
    c2 = torch.empty((N, G), device=dev, dtype=torch.float32)
    k_c1 = ("gn_c1c2", c_per_g, has_w, split_hw, cpg_tile, w_t.dtype)
    a_c1 = (part_ds, part_db, w_t, ds_nc, db_nc, c1, c2, HW, C, G)
    if not s._try_fast_run(k_c1, N, G, 1, stream_h, a_c1):
        s._fast_triton_launch(
            s._get_s17()._s17_gn_bwd_reduce_c1c2_vec_kernel, "s19_gn_bwd_c1c2", k_c1, (N, G), a_c1,
            {"C_PER_G": c_per_g, "HAS_WEIGHT": has_w, "SPLIT_HW": split_hw, "CPG_TILE": cpg_tile, "num_warps": 4},
            dev, stream_h,
        )

    if need_dx:
        dz_src = dz_buf if store_dz else dy_nhwc
        n_blk = (((HW + block_hw - 1) // block_hw) + tpc - 1) // tpc
        k_bp2 = ("g8gn_bp2_f32", C, G, has_w, block_hw, tpc, nw, x.dtype, dz_src.dtype, w_t.dtype, ns_pw)
        a_bp2 = (dz_src, x_nhwc, w_t, mean, rstd, c1, c2, dx_nhwc, HW)
        if not s._try_fast_run(k_bp2, n_blk, N, 1, stream_h, a_bp2):
            s._fast_triton_launch(
                _g8_gn_bwd_p2_kernel, "g8_gn_bwd_p2", k_bp2, (n_blk, N), a_bp2,
                {
                    "C": C, "G": G, "C_PER_G": c_per_g, "HAS_WEIGHT": has_w,
                    "BLOCK_HW": block_hw, "TILES_PER_CTA": tpc, "NS": ns_pw, "num_warps": nw,
                },
                dev, stream_h,
            )
        dx_out = s._from_nhwc_to_layout(dx_nhwc, is_cl)
    else:
        dx_out = torch.empty((0,), device=dev, dtype=x.dtype)

    do_dw = bool(has_w and need_dw)
    do_db = bool(has_b and need_db)
    dw_out = torch.empty((C,), device=dev, dtype=weight.dtype) if do_dw else torch.empty((0,), device=dev, dtype=x.dtype)
    db_out = torch.empty((C,), device=dev, dtype=bias.dtype) if do_db else torch.empty((0,), device=dev, dtype=x.dtype)
    if do_dw or do_db:
        dw_arg = dw_out if do_dw else ds_nc
        db_arg = db_out if do_db else db_nc
        k_dw = ("gn_dwdb", do_dw, do_db, C, dw_arg.dtype, db_arg.dtype)
        a_dw = (ds_nc, db_nc, dw_arg, db_arg, N, C)
        if not s._try_fast_run(k_dw, 1, 1, 1, stream_h, a_dw):
            s._fast_triton_launch(
                s._get_s17()._s17_gn_bwd_dwdb_kernel, "s19_gn_bwd_dwdb", k_dw, (1,), a_dw,
                {"NEEDS_DW": do_dw, "NEEDS_DB": do_db, "BLOCK_C": C, "num_warps": 4},
                dev, stream_h,
            )
    return dx_out, dw_out, db_out


# =============================================================================
# (B) Walnut `second_opt.vos.fused_gn_gelu` add / ps2-add GN -- pipelined, signature-compatible copies
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g8_nhwc_add_gn_stats_pass1_kernel(
        a_ptr, b_ptr,
        part_cnt_ptr, part_mean_ptr, part_m2_ptr,
        HW, C,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = NS_UP_STATS,
    ):
        """== upstream `_nhwc_add_gn_stats_pass1_kernel` (per-tile Block-Welford) + pipelined tile loop."""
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
        # Every tile in [t_start, t_end) has >= 1 valid row (t_end <= cdiv(HW, BLOCK_HW)), so the upstream
        # `if t_cnt > 0.0` guard is always true; dropping it lets the loop software-pipeline (bit-identical).
        for ti in tl.range(t_start, t_end, num_stages=NS):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            t_cnt = tl.sum(hw_mask.to(tl.float32), axis=0)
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
    def _g8_nhwc_add_gn_bwd_pass1_kernel(
        dy_ptr, a_ptr, b_ptr, w_ptr, bias_ptr, mean_ptr, rstd_ptr,
        part_ds_ptr, part_db_ptr,
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = NS_UP_BWD_P1,
    ):
        """== upstream `_nhwc_add_gn_bwd_pass1_kernel` + pipelined tile loop (`dz` stays FP32 into `ds`/`db`)."""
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
        for ti in tl.range(t_start, t_end, num_stages=NS):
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
    def _g8_nhwc_ps2_add_gn_stats_pass1_kernel(
        up_ptr, skip_ptr,
        part_cnt_ptr, part_mean_ptr, part_m2_ptr,
        H4, W4, C,
        HAS_SKIP: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = NS_UP_STATS,
    ):
        """== upstream `_nhwc_ps2_add_gn_stats_pass1_kernel` (subpixel gather + skip) + pipelined tile loop."""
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
        for ti in tl.range(t_start, t_end, num_stages=NS):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW2
            t_cnt = tl.sum(hw_mask.to(tl.float32), axis=0)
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
    def _g8_nhwc_ps2_add_gn_bwd_pass1_kernel(
        dy_ptr, up_ptr, skip_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr,
        part_ds_ptr, part_db_ptr,
        H4, W4, C, G, C_PER_G,
        HAS_SKIP: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = NS_UP_BWD_P1,
    ):
        """== upstream `_nhwc_ps2_add_gn_bwd_pass1_kernel` + pipelined tile loop (`dz` stays FP32 into `ds`/`db`)."""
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
        for ti in tl.range(t_start, t_end, num_stages=NS):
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

    # ---- upstream elementwise pass-2 kernels: TILES_PER_CTA pipelined tile loop (per-element math unchanged) ----

    @triton.jit
    def _g8_nhwc_add_gn_fwd_pass2_kernel(
        a_ptr, b_ptr, w_ptr, bias_ptr, mean_ptr, rstd_ptr, y_ptr,
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES_PER_CTA: tl.constexpr = 1,
        NS: tl.constexpr = 1,
    ):
        """== upstream `_nhwc_add_gn_fwd_pass2_kernel`, TILES_PER_CTA consecutive HW tiles per CTA (pipelined)."""
        pid_blk = tl.program_id(0).to(tl.int32)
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
        n_off = n * HW64 * C64
        for t in tl.range(0, TILES_PER_CTA, num_stages=NS):
            hw_offs = (pid_blk * TILES_PER_CTA + t) * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            mask2d = hw_mask[:, None] & c_mask[None, :]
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
    def _g8_nhwc_add_gn_bwd_pass2_dx_kernel(
        dy_ptr, a_ptr, b_ptr, w_ptr, bias_ptr,
        mean_ptr, rstd_ptr, c1_ptr, c2_ptr, dh_ptr,
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES_PER_CTA: tl.constexpr = 1,
        NS: tl.constexpr = 1,
    ):
        """== upstream `_nhwc_add_gn_bwd_pass2_dx_kernel`, TILES_PER_CTA consecutive HW tiles per CTA (pipelined)."""
        pid_blk = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)
        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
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
        for t in tl.range(0, TILES_PER_CTA, num_stages=NS):
            hw_offs = (pid_blk * TILES_PER_CTA + t) * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            mask2d = hw_mask[:, None] & c_mask[None, :]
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
                    tt = _stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + tt) + 0.5 * z * (1.0 - tt * tt) * k0 * (1.0 + 3.0 * k1 * z2))
            else:
                dz = dyf
            if HAS_WEIGHT:
                dh = rstd_c[None, :] * (w_c[None, :] * dz - x_hat * c1_c[None, :] - c2_c[None, :])
            else:
                dh = rstd_c[None, :] * (dz - x_hat * c1_c[None, :] - c2_c[None, :])
            tl.store(dh_ptr + n_off + offs, dh, mask=mask2d, eviction_policy="evict_first")

    @triton.jit
    def _g8_nhwc_ps2_add_gn_fwd_pass2_kernel(
        up_ptr, skip_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr, y_ptr,
        H4, W4, C, G, C_PER_G,
        HAS_SKIP: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES_PER_CTA: tl.constexpr = 1,
        NS: tl.constexpr = 1,
    ):
        """== upstream `_nhwc_ps2_add_gn_fwd_pass2_kernel`, TILES_PER_CTA consecutive HW tiles per CTA (pipelined)."""
        pid_blk = tl.program_id(0).to(tl.int32)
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
        up_n_ptr = up_ptr + n * HW2_64 * C64
        skip_n_ptr = skip_ptr + n * HW2_64 * C64
        y_n_ptr = y_ptr + n * HW2_64 * C64
        for t in tl.range(0, TILES_PER_CTA, num_stages=NS):
            hw_offs = (pid_blk * TILES_PER_CTA + t) * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW2
            mask2d = hw_mask[:, None] & c_mask[None, :]
            y2 = hw_offs // W2
            x2 = hw_offs - y2 * W2
            up_p = ((y2 >> 1).to(tl.int64) * W4_64 + (x2 >> 1).to(tl.int64)) * 4 + (((y2 & 1) << 1) | (x2 & 1)).to(tl.int64)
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
    def _g8_nhwc_ps2_add_gn_bwd_pass2_dx_kernel(
        dy_ptr, up_ptr, skip_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr, c1_ptr, c2_ptr, dup_ptr, dskip_ptr,
        H4, W4, C, G, C_PER_G,
        HAS_SKIP: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        NEEDS_DUP: tl.constexpr,
        NEEDS_DSKIP: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES_PER_CTA: tl.constexpr = 1,
        NS: tl.constexpr = 1,
    ):
        """== upstream `_nhwc_ps2_add_gn_bwd_pass2_dx_kernel`, TILES_PER_CTA consecutive HW tiles per CTA (pipelined)."""
        pid_blk = tl.program_id(0).to(tl.int32)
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
        ng_offs = n * G64 + g_offs
        mean_c = tl.load(mean_ptr + ng_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + ng_offs, mask=c_mask, other=1.0)
        c1_c = tl.load(c1_ptr + ng_offs, mask=c_mask, other=0.0)
        c2_c = tl.load(c2_ptr + ng_offs, mask=c_mask, other=0.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)
        n_off = n * HW2_64 * C64
        for t in tl.range(0, TILES_PER_CTA, num_stages=NS):
            hw_offs = (pid_blk * TILES_PER_CTA + t) * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW2
            mask2d = hw_mask[:, None] & c_mask[None, :]
            y2 = hw_offs // W2
            x2 = hw_offs - y2 * W2
            up_p = ((y2 >> 1).to(tl.int64) * W4_64 + (x2 >> 1).to(tl.int64)) * 4 + (((y2 & 1) << 1) | (x2 & 1)).to(tl.int64)
            up_offs = up_p[:, None] * C64 + c_offs64[None, :]
            fine_offs = hw_offs[:, None].to(tl.int64) * C64 + c_offs64[None, :]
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
                    tt = _stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + tt) + 0.5 * z * (1.0 - tt * tt) * k0 * (1.0 + 3.0 * k1 * z2))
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


# =============================================================================
# 3. Reversible, refcounted, process-wide drop-in
# =============================================================================


class _UpLauncher:
    """`kernel[grid](...)`-compatible shim for swapped `second_opt.vos.fused_gn_gelu` reduction kernels."""

    def __init__(self, kernel: Any, name: str, n_act: int, gelu_gated: bool, small_c: tuple[int, int] | None = None) -> None:
        self.kernel = kernel
        self.name = name
        self.n_act = n_act
        self.gelu_gated = gelu_gated
        self.small_c = small_c
        self.orig: Any = None
        self.fn = kernel.fn if kernel is not None else None

    def __getitem__(self, grid: Any) -> Any:
        launch = self.kernel[grid]
        name, n_act, gelu_gated, small_c = self.name, self.n_act, self.gelu_gated, self.small_c

        def run(*args: Any, **kw: Any) -> Any:
            gm = int(kw.get("GELU_MODE", 0))
            bc = int(kw.get("BLOCK_C", 1 << 30))
            if (
                (gelu_gated and gm == 0)
                or any(args[i].dtype == torch.float32 for i in range(n_act))
                or (not gelu_gated and bc >= 256)
                or (gelu_gated and gm == 2 and bc >= 256)
            ):
                return self.orig[grid](*args, **kw)
            if small_c is not None and gm == 1 and bc <= 64 and int(kw.get("num_warps", 4)) == 4:
                kw["NS"], kw["maxnreg"] = small_c
            ck = launch(*args, **kw)
            key = (name, args[0].dtype, gm, bc, int(kw.get("BLOCK_HW", 0)), int(kw.get("SPLIT_HW", 0)),
                   int(kw.get("NS", 0)), int(kw.get("num_warps", 4)))
            _record(key, ck)
            return ck

        return run


class _UpP2Launcher:
    """`kernel[grid](...)`-compatible shim for swapped `second_opt.vos.fused_gn_gelu` elementwise pass-2 kernels."""

    def __init__(self, kernel: Any, name: str, is_fwd: bool, n_act: int, ps2_bwd: bool = False) -> None:
        self.kernel = kernel
        self.name = name
        self.is_fwd = is_fwd
        self.ps2_bwd = ps2_bwd
        self.n_act = n_act
        self.orig: Any = None
        self.fn = kernel.fn if kernel is not None else None

    def __getitem__(self, grid: Any) -> Any:
        kernel, name, is_fwd, n_act = self.kernel, self.name, self.is_fwd, self.n_act

        def run(*args: Any, **kw: Any) -> Any:
            bc = int(kw.get("BLOCK_C", 0))
            if (
                callable(grid)
                or (is_fwd and bc >= 128)
                or (int(kw.get("GELU_MODE", 0)) == 2 and bc >= 256)
                or (not is_fwd and not kw.get("HAS_WEIGHT", True))
                or (self.ps2_bwd and ((not kw.get("HAS_SKIP", True) and bc <= 64) or bc <= 32))
                or any(args[i].dtype == torch.float32 for i in range(n_act))
            ):
                return self.orig[grid](*args, **kw)
            g = ((int(grid[0]) + UP_P2_TPC - 1) // UP_P2_TPC,) + tuple(grid[1:])
            ck = kernel[g](*args, TILES_PER_CTA=UP_P2_TPC, NS=UP_P2_NS, **kw)
            key = (name, args[0].dtype, int(kw.get("GELU_MODE", 0)), bc, int(kw.get("BLOCK_HW", 0)),
                   bool(kw.get("HAS_SKIP", True)), bool(kw.get("HAS_WEIGHT", True)), int(kw.get("num_warps", 4)))
            _record(key, ck)
            return ck

        return run


if _HAS_TRITON:
    _UP_ADD_FWD_P2 = _UpP2Launcher(_g8_nhwc_add_gn_fwd_pass2_kernel, "add_fwd_p2", True, 2)
    _UP_ADD_BWD_P2 = _UpP2Launcher(_g8_nhwc_add_gn_bwd_pass2_dx_kernel, "add_bwd_p2", False, 3)
    _UP_PS2_FWD_P2 = _UpP2Launcher(_g8_nhwc_ps2_add_gn_fwd_pass2_kernel, "ps2_fwd_p2", True, 2)
    _UP_PS2_BWD_P2 = _UpP2Launcher(_g8_nhwc_ps2_add_gn_bwd_pass2_dx_kernel, "ps2_bwd_p2", False, 3, ps2_bwd=True)
    _UP_ADD_STATS = _UpLauncher(_g8_nhwc_add_gn_stats_pass1_kernel, "add_stats_p1", 2, False)
    _UP_ADD_BWD_P1 = _UpLauncher(_g8_nhwc_add_gn_bwd_pass1_kernel, "add_bwd_p1", 3, True, small_c=(2, 128))
    _UP_PS2_STATS = _UpLauncher(_g8_nhwc_ps2_add_gn_stats_pass1_kernel, "ps2_stats_p1", 2, False)
    _UP_PS2_BWD_P1 = _UpLauncher(_g8_nhwc_ps2_add_gn_bwd_pass1_kernel, "ps2_bwd_p1", 3, True)
    _FGG_SWAPS: tuple[tuple[str, Any], ...] = (
        ("_nhwc_add_gn_stats_pass1_kernel", _UP_ADD_STATS),
        ("_nhwc_add_gn_bwd_pass1_kernel", _UP_ADD_BWD_P1),
        ("_nhwc_ps2_add_gn_stats_pass1_kernel", _UP_PS2_STATS),
        ("_nhwc_ps2_add_gn_bwd_pass1_kernel", _UP_PS2_BWD_P1),
        ("_nhwc_add_gn_fwd_pass2_kernel", _UP_ADD_FWD_P2),
        ("_nhwc_add_gn_bwd_pass2_dx_kernel", _UP_ADD_BWD_P2),
        ("_nhwc_ps2_add_gn_fwd_pass2_kernel", _UP_PS2_FWD_P2),
        ("_nhwc_ps2_add_gn_bwd_pass2_dx_kernel", _UP_PS2_BWD_P2),
    )
else:  # pragma: no cover
    _FGG_SWAPS = ()

_S19_SWAPS: tuple[tuple[str, Any], ...] = (
    ("_s19_gn_fwd_core", g8_s19_gn_fwd_core),
    ("_s19_gn_bwd_core", g8_s19_gn_bwd_core),
)
_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "orig": None, "buried": {}}


def patch_walnut_h4k4_g8_gn(model: Any = None, *, s19: bool = False, upstream: bool = True) -> dict[str, Any]:
    """Install the pipelined NHWC GroupNorm+GELU kernels process-wide (refcounted; `model` unused).

    Defaults to `s19=False, upstream=True` (accelerating Walnut's 8 `second_opt.vos.fused_gn_gelu._nhwc_{ps2_,}add_gn_*`
    kernels without requiring `s19`). If `s19=True` is requested when `s19` is unavailable, it is skipped cleanly.
    """
    with _LOCK:
        if not _HAS_TRITON:
            return {"refs": 0, "swapped": [], "s19_available": _HAS_S19}
        if _STATE["refs"] == 0:
            buried = _STATE["buried"]
            orig: list[tuple[Any, str, Any]] = [e for e in buried.values()]
            pairs: list[tuple[Any, tuple[tuple[str, Any], ...], bool]] = [(_fgg, _FGG_SWAPS, bool(upstream))]
            if _HAS_S19 and _s19 is not None:
                pairs.insert(0, (_s19, _S19_SWAPS, bool(s19)))
            for mod, swaps, on in pairs:
                if not on:
                    continue
                for name, fn in swaps:
                    if name in buried:
                        continue
                    if not hasattr(mod, name):
                        continue
                    prev = getattr(mod, name)
                    if hasattr(fn, "orig"):
                        fn.orig = prev
                    orig.append((mod, name, prev))
                    setattr(mod, name, fn)
            _STATE["orig"], _STATE["buried"] = orig, {}
        _STATE["refs"] += 1
        return {
            "refs": _STATE["refs"],
            "swapped": [f"{m.__name__.rsplit('.', 1)[-1]}.{n}" for m, n, _ in (_STATE["orig"] or ())],
            "s19_available": _HAS_S19,
        }


def unpatch_walnut_h4k4_g8_gn(model: Any = None) -> int:
    """Drop one reference; the last one restores every original global that still holds OUR replacement."""
    with _LOCK:
        if _STATE["refs"] == 0:
            return 0
        _STATE["refs"] -= 1
        if _STATE["refs"] == 0:
            ours = dict(_S19_SWAPS + _FGG_SWAPS)
            for mod, name, orig_fn in (_STATE["orig"] or ()):
                if getattr(mod, name, None) is ours.get(name):
                    setattr(mod, name, orig_fn)
                else:
                    _STATE["buried"][name] = (mod, name, orig_fn)
            _STATE["orig"] = None
        return _STATE["refs"]


def g8_gn_patched() -> bool:
    return _STATE["refs"] > 0


__all__ = [
    "g8_s19_gn_fwd_core",
    "g8_s19_gn_bwd_core",
    "get_g8_gn_compiled_kernels",
    "patch_walnut_h4k4_g8_gn",
    "unpatch_walnut_h4k4_g8_gn",
    "g8_gn_patched",
]
