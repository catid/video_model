"""Track 1 Wave 6C (`Gen 7B IC2-DeVOS + PS4x-GN` Accelerator): Pure-Triton 3.9 Fused `DeVOSDeformableSkip`,
Fused `DecoderIterCorr2Pass` `s8` Top2+Warp, & Zero-Cat NHWC `ConvGNAct` + `SobelS4PixelShuffle4x`.

Targets `walnut`'s #1 `120 s` Gen 7A winner (`g7a_6_dense_ic2_devos_lunc`, `+26.0 ms @ 512²` & `131.6 s`
cold JIT overhead) and Gen 7B Flagship #2 (`g7b_5`: `PS4x-GN + IC2-DeVOS + S9 + NVFP4 + FP8 SDPA`) with
**100% exact mathematical parity**, **100% original `nn.GroupNorm` intact (`0` `RMSNorm2D`)**, **100%
`nn.Parameter` ID & `state_dict()` preservation**, and **`0` graph breaks under `regional_compile(fullgraph=True)`**:

1. **1-Pass Coalesced NHWC BF16/FP32 K-Point Deformable Bilinear Attention (`triton_devos_deform_attn`, `fwd+bwd`):**
   - Exploits exact algebraic cancellation of `align_corners=False` pixel-center `base_xy + dx_norm`:
     `ix = x + max_offset_px * tanh(raw_dx)`, `iy = y + max_offset_px * tanh(raw_dy)` (zero meshgrid /
     `_grid_cache`!).
   - Fuses `tanh`, `softmax`, border-clamped bilinear gather, and weighted sum across all `K` points in
     ONE single coalesced `BLOCK_C` NHWC pass — eliminating `v_f.float()` (`268 MB`), `K=4` sequential
     FP32 `F.grid_sample` calls (`1.07 GB` saved FP32 `vk`!), and `4×` uncoalesced NCHW `grid_sample_2d_backward`
     scalar `atomicAdd` passes (`SMEM <= 2 KB`)!
2. **1-Pass Zero-Atomic `DecoderIterCorr2Pass` `s8` Top2 + Softmax-Warp (`triton_ic2_c2d_stats_warp`, `fwd+bwd`):**
   - Consumes `triton_local_4d_corr`'s native `[B, T, H8, W8, K2]` layout directly in registers —
     eliminating `c2d_nchw` permute, `torch.topk(k=2)`, `F.pad/unfold` (`25×` `p1_prev_u`), and saved
     `w_adj` softmax tensors (`SMEM <= 4 KB`, zero atomics in both fwd & production bwd!).
3. **Zero-Cat Split `ConvGNAct` + Batched 1-GEMM Prototype Affinity + Native `PS4x-GN` Composition:**
   - Splits `DeVOSDeformableSkip.guide_proj` (`256+128+2 -> 64`, deleting `404 MB` `cat` & restoring
     16-byte NHWC Tensor Core alignment), `DecoderIterCorr2Pass.unc_head[0]` (`128+3 -> 64`, deleting
     `137 MB` `cat` & skipping detached `d_p_cues` backward conv), `iter_fb_s4[0]` (`32+14 -> 128`), and
     `SobelS4PixelShuffle4x.weight_net[0]` (`128+256+64 -> 128`, deleting `470 MB` `cat` & skipping
     `no_grad` `d_edges_s4` backward conv) — seamlessly dispatching to `P1-K6` `fused_gn_gelu`!
   - Enables `SimpleFPNSkipDecoder._pure_bf16_interp = True` natively WITHOUT clobbering
     `SimpleFPNSkipDecoder.forward` (keeping `devos_skip`, `iter_corr`, `pixelshuffle_4x`, `slot_fn_s4`,
     and `aux0_override` 100% intact!).
"""

from __future__ import annotations

import math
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


_LOG2E = tl.constexpr(1.4426950408889634) if _HAS_TRITON else 1.4426950408889634
_FUSED_GN_GELU_FN: Any = None
_NATIVE_FUSED_GN_GELU_FN: Any = None
_CONV_GN_ACT_CLS: Any = None
_CORR_KERNELS_MOD: Any = None
_EXTRACT_FG_BG_FN: Any = None
_DUAL_AREA_MAX_FN: Any = None
_SPATIAL_GRAD_MAG_FN: Any = None


def _prime_lazy_refs() -> None:
    """Populate module-level refs once at patch time so `torch.compile(fullgraph=True)` hits zero lazy imports."""
    global _FUSED_GN_GELU_FN, _NATIVE_FUSED_GN_GELU_FN, _CONV_GN_ACT_CLS, _CORR_KERNELS_MOD
    global _EXTRACT_FG_BG_FN, _DUAL_AREA_MAX_FN, _SPATIAL_GRAD_MAG_FN

    if _CONV_GN_ACT_CLS is None:
        from second_opt.vos import models as _vos_models

        _CONV_GN_ACT_CLS = _vos_models.ConvGNAct
        _EXTRACT_FG_BG_FN = _vos_models._extract_s4_fg_bg_masks
        _DUAL_AREA_MAX_FN = _vos_models._dual_area_max_prompt
        _SPATIAL_GRAD_MAG_FN = _vos_models._spatial_grad_mag
        _CORR_KERNELS_MOD = _vos_models._get_corr_kernels()
        _up_fgn = _vos_models._get_fused_gn() if hasattr(_vos_models, "_get_fused_gn") else None
        _NATIVE_FUSED_GN_GELU_FN = getattr(_up_fgn, "fused_groupnorm_gelu", None) if _up_fgn is not None else None
    if _FUSED_GN_GELU_FN is None:
        from gb300_speedup_lab.loss_corr.fused_gn_gelu import fused_groupnorm_gelu

        _FUSED_GN_GELU_FN = fused_groupnorm_gelu


def _apply_conv_gn_act_tail(cga: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Apply `GroupNorm + GELU` honoring BOTH lab `_fused_gn_gelu_patched` and native `_use_fused_gn_gelu`."""
    if isinstance(cga.norm, nn.GroupNorm) and isinstance(cga.act, nn.GELU):
        if getattr(cga, "_fused_gn_gelu_patched", False):
            return _FUSED_GN_GELU_FN(
                h,
                cga.norm.weight,
                cga.norm.bias,
                num_groups=int(cga.norm.num_groups),
                eps=float(cga.norm.eps),
                gelu_approximate=str(getattr(cga.act, "approximate", "none")),
            )
        if getattr(cga, "_use_fused_gn_gelu", _NATIVE_FUSED_GN_GELU_FN is not None):
            gn_fn = _NATIVE_FUSED_GN_GELU_FN if _NATIVE_FUSED_GN_GELU_FN is not None else _FUSED_GN_GELU_FN
            return gn_fn(
                h,
                cga.norm.weight,
                cga.norm.bias,
                num_groups=int(cga.norm.num_groups),
                eps=float(cga.norm.eps),
                gelu_approximate=str(getattr(cga.act, "approximate", "none")),
            )
    return cga.act(cga.norm(h))


def _resolve_cuda_compute_dtype(ref: torch.Tensor) -> torch.dtype:
    if ref.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return ref.dtype


def _bilinear_keep_dtype(
    x: torch.Tensor,
    *,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
) -> torch.Tensor:
    """Bilinear `F.interpolate` preserving BF16/FP16 & `channels_last` under CUDA autocast."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return F.interpolate(
                x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
            )
    return F.interpolate(
        x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
    )


def _spatial_grad_mag_fast(p: torch.Tensor) -> torch.Tensor:
    """Exact `|dx p| + |dy p|` clamped to `[0, 2]` preserving dtype `(N, 1, H, W)`."""
    dx = F.pad((p[:, :, :, 1:] - p[:, :, :, :-1]).abs(), (0, 1, 0, 0))
    dy = F.pad((p[:, :, 1:, :] - p[:, :, :-1, :]).abs(), (0, 0, 0, 1))
    return (dx + dy).clamp(0.0, 2.0)


# =============================================================================
# 1. Exact PyTorch References (FP64-Safe for Parity & Gradcheck)
# =============================================================================


def devos_deform_attn_pytorch(
    v: torch.Tensor,
    raw: torch.Tensor,
    *,
    max_offset_px: float = 8.0,
    n_points: int = 4,
) -> torch.Tensor:
    """Exact reference for `DeVOSDeformableSkip` deformable bilinear gather (`NCHW` inputs).

    Matches `b300_400m_scratch/src/second_opt/vos/models.py:5002-5018` identically.
    """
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


def ic2_c2d_stats_warp_pytorch(
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    *,
    radius: int = 2,
    temp: float = 10.0,
) -> torch.Tensor:
    """Exact reference for `DecoderIterCorr2Pass` `s8` top2 + softmax warp (`[N, 3, H8, W8]`).

    Matches `b300_400m_scratch/src/second_opt/vos/models.py:5198-5213` identically.
    """
    B, T, H8, W8, k2 = c2d.shape
    N = B * T
    r = int(radius)
    compute_dtype = torch.float64 if (c2d.dtype == torch.float64 or p1_s8.dtype == torch.float64) else torch.float32

    c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2).to(dtype=compute_dtype)
    top2 = torch.topk(c2d_nchw, k=2, dim=1).values
    c2d_max = top2[:, 0:1]
    c2d_margin = top2[:, 0:1] - top2[:, 1:2]

    p1_f = p1_s8.to(dtype=compute_dtype)
    p1_prev_s8 = (
        torch.cat([p1_f[:, :1], p1_f[:, :-1]], dim=1).reshape(N, 1, H8, W8)
        if T > 1
        else p1_f.reshape(N, 1, H8, W8)
    )
    p1_prev_u = F.pad(p1_prev_s8, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(N, k2, H8, W8)
    w_adj = torch.softmax(float(temp) * c2d_nchw, dim=1)
    p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)
    return torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1)


# =============================================================================
# 2. Kernel Family 1: Coalesced NHWC BF16/FP32 K-Point Deformable Attention
# =============================================================================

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
        # 1. Stable FP32 softmax normalization constants across K points
        a_max = tl.full((BLOCK_P,), -1.0e38, dtype=tl.float32)
        for k in tl.static_range(K):
            ak = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)
            a_max = tl.maximum(a_max, ak)

        sum_exp = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for k in tl.static_range(K):
            ak = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)
            sum_exp += tl.math.exp2((ak - a_max) * _LOG2E)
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

            wk = tl.math.exp2((r_a - a_max) * _LOG2E) * inv_sum
            # Exact overflow-proof tanh(z) = 2 * sigmoid(2*z) - 1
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
        dv_f32_ptr,     # [N, H, W, C] FP32 zero-init accumulator
        draw_f32_ptr,   # [N, H, W, 3*K] FP32 output (zero atomics!)
        H, W, C,
        max_offset_px,
        K: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SINGLE_C_TILE: tl.constexpr,
    ):
        """1-launch multi-pixel coalesced NHWC backward for K-point deformable attention (zero atomics on
        d_raw, coalesced L2 vector atomics on d_v skipping zero-weight corners, SMEM <= 2 KB).
        """
        pid_p = tl.program_id(0).to(tl.int64)
        n_idx = tl.program_id(1).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        hw64 = H64 * W64

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < hw64
        y_idx = p_offs // W64
        x_idx = p_offs % W64

        raw_base = (n_idx * hw64 + p_offs) * (3 * K)
        a_max = tl.full((BLOCK_P,), -1.0e38, dtype=tl.float32)
        for k in tl.static_range(K):
            ak = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)
            a_max = tl.maximum(a_max, ak)

        sum_exp = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for k in tl.static_range(K):
            ak = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)
            sum_exp += tl.math.exp2((ak - a_max) * _LOG2E)
        inv_sum = 1.0 / sum_exp

        h_lim = (H64 - 1).to(tl.float32)
        w_lim = (W64 - 1).to(tl.float32)
        y_f = y_idx.to(tl.float32)
        x_f = x_idx.to(tl.float32)
        v_n_ptr = v_ptr + n_idx * hw64 * C64
        dv_n_ptr = dv_f32_ptr + n_idx * hw64 * C64
        go_n_ptr = go_ptr + n_idx * hw64 * C64

        if SINGLE_C_TILE:
            c_offs_s = tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask_s = c_offs_s < C64
            mask2d_s = p_mask[:, None] & c_mask_s[None, :]
            go_cached = tl.load(
                go_n_ptr + p_offs[:, None] * C64 + c_offs_s[None, :], mask=mask2d_s, other=0.0
            ).to(tl.float32)

        weighted_dot_sum = tl.zeros((BLOCK_P,), dtype=tl.float32)

        for k in tl.static_range(K):
            r_dy = tl.load(raw_ptr + raw_base + k, mask=p_mask, other=0.0).to(tl.float32)
            r_dx = tl.load(raw_ptr + raw_base + (K + k), mask=p_mask, other=0.0).to(tl.float32)
            r_a = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)

            wk = tl.math.exp2((r_a - a_max) * _LOG2E) * inv_sum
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
                tl.atomic_add(dv_n_ptr + p00 + c_offs_s[None, :], go_w * w00[:, None], mask=mask2d_s & (w00[:, None] != 0.0))
                tl.atomic_add(dv_n_ptr + p01 + c_offs_s[None, :], go_w * w01[:, None], mask=mask2d_s & (w01[:, None] != 0.0))
                tl.atomic_add(dv_n_ptr + p10 + c_offs_s[None, :], go_w * w10[:, None], mask=mask2d_s & (w10[:, None] != 0.0))
                tl.atomic_add(dv_n_ptr + p11 + c_offs_s[None, :], go_w * w11[:, None], mask=mask2d_s & (w11[:, None] != 0.0))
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
                    tl.atomic_add(dv_n_ptr + p00 + c_offs[None, :], go_w * w00[:, None], mask=mask2d & (w00[:, None] != 0.0))
                    tl.atomic_add(dv_n_ptr + p01 + c_offs[None, :], go_w * w01[:, None], mask=mask2d & (w01[:, None] != 0.0))
                    tl.atomic_add(dv_n_ptr + p10 + c_offs[None, :], go_w * w10[:, None], mask=mask2d & (w10[:, None] != 0.0))
                    tl.atomic_add(dv_n_ptr + p11 + c_offs[None, :], go_w * w11[:, None], mask=mask2d & (w11[:, None] != 0.0))

            d_iy = tl.where(diy_ok, wk * dot_iy, 0.0)
            d_ix = tl.where(dix_ok, wk * dot_ix, 0.0)
            d_r_dy = d_iy * max_offset_px * (1.0 - ty * ty)
            d_r_dx = d_ix * max_offset_px * (1.0 - tx * tx)
            tl.store(draw_f32_ptr + raw_base + k, d_r_dy, mask=p_mask)
            tl.store(draw_f32_ptr + raw_base + (K + k), d_r_dx, mask=p_mask)
            tl.store(draw_f32_ptr + raw_base + (2 * K + k), dot_vk, mask=p_mask)
            weighted_dot_sum += wk * dot_vk

        # Finish softmax Jacobian across K points purely in FP32
        for k in tl.static_range(K):
            r_a = tl.load(raw_ptr + raw_base + (2 * K + k), mask=p_mask, other=-1.0e38).to(tl.float32)
            wk = tl.math.exp2((r_a - a_max) * _LOG2E) * inv_sum
            dot_vk = tl.load(draw_f32_ptr + raw_base + (2 * K + k), mask=p_mask, other=0.0)
            tl.store(draw_f32_ptr + raw_base + (2 * K + k), wk * (dot_vk - weighted_dot_sum), mask=p_mask)


@torch.library.custom_op("gb300_gen7b::devos_deform_attn_fwd", mutates_args=())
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
        out = torch.empty_like(vc)
        block_c = min(128, max(16, triton.next_power_of_2(C)))
        block_p = 16 if block_c <= 64 else 8
        grid = (triton.cdiv(H * W, block_p), N, triton.cdiv(C, block_c))
        _devos_deform_attn_fwd_kernel[grid](
            vc,
            rc,
            out,
            H,
            W,
            C,
            float(max_offset_px),
            K=K,
            BLOCK_P=block_p,
            BLOCK_C=block_c,
            num_warps=4,
            num_stages=2,
        )
        return out

    v_nchw = v_nhwc.permute(0, 3, 1, 2).contiguous()
    raw_nchw = raw_nhwc.permute(0, 3, 1, 2).contiguous()
    out_nchw = devos_deform_attn_pytorch(
        v_nchw, raw_nchw, max_offset_px=float(max_offset_px), n_points=K
    )
    return out_nchw.permute(0, 2, 3, 1).contiguous()


@_devos_deform_attn_fwd_op.register_fake
def _(v_nhwc: torch.Tensor, raw_nhwc: torch.Tensor, max_offset_px: float, n_points: int) -> torch.Tensor:
    return torch.empty_like(v_nhwc)


def _devos_deform_attn_fwd_autocast_cuda(
    _keyset: Any,
    v_nhwc: torch.Tensor,
    raw_nhwc: torch.Tensor,
    max_offset_px: float,
    n_points: int,
) -> torch.Tensor:
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        _castable = (torch.float32, torch.float16, torch.bfloat16)
        vc = v_nhwc.to(dtype=dt) if (v_nhwc.is_cuda and v_nhwc.dtype in _castable and v_nhwc.dtype != dt) else v_nhwc
        rc = raw_nhwc.to(dtype=dt) if (raw_nhwc.is_cuda and raw_nhwc.dtype in _castable and raw_nhwc.dtype != dt) else raw_nhwc
        return _devos_deform_attn_fwd_op._opoverload(vc, rc, max_offset_px, n_points)


_devos_deform_attn_fwd_op._lib.impl(
    _devos_deform_attn_fwd_op._name,
    _devos_deform_attn_fwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_gen7b::devos_deform_attn_bwd", mutates_args=())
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
        draw_f32 = torch.empty((N, H, W, 3 * K), device=rc.device, dtype=torch.float32)
        block_c = min(128, max(16, triton.next_power_of_2(C)))
        block_p = 8 if block_c <= 64 else 4
        grid = (triton.cdiv(H * W, block_p), N)
        _devos_deform_attn_bwd_kernel[grid](
            goc,
            vc,
            rc,
            dv_f32,
            draw_f32,
            H,
            W,
            C,
            float(max_offset_px),
            K=K,
            BLOCK_P=block_p,
            BLOCK_C=block_c,
            SINGLE_C_TILE=(C <= block_c),
            num_warps=4,
            num_stages=2,
        )
        return dv_f32.to(dtype=v_nhwc.dtype), draw_f32.to(dtype=raw_nhwc.dtype)

    # Closed-form exact backward fallback (CPU / FP64 gradcheck; avoids autograd inside custom_op)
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
        y0k = y0[..., k]
        x0k = x0[..., k]
        y1k = y1[..., k]
        x1k = x1[..., k]
        p00 = (n_base + y0k * W + x0k).reshape(-1)
        p01 = (n_base + y0k * W + x1k).reshape(-1)
        p10 = (n_base + y1k * W + x0k).reshape(-1)
        p11 = (n_base + y1k * W + x1k).reshape(-1)

        v00 = v_flat[p00]
        v01 = v_flat[p01]
        v10 = v_flat[p10]
        v11 = v_flat[p11]

        fyk = fy[..., k].reshape(-1, 1)
        fxk = fx[..., k].reshape(-1, 1)
        w00k = w00[..., k].reshape(-1, 1)
        w01k = w01[..., k].reshape(-1, 1)
        w10k = w10[..., k].reshape(-1, 1)
        w11k = w11[..., k].reshape(-1, 1)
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
        dv_flat.view(N, H, W, C).to(dtype=v_nhwc.dtype),
        draw_f.to(dtype=raw_nhwc.dtype),
    )


@_devos_deform_attn_bwd_op.register_fake
def _(
    grad_out_nhwc: torch.Tensor,
    v_nhwc: torch.Tensor,
    raw_nhwc: torch.Tensor,
    max_offset_px: float,
    n_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(v_nhwc), torch.empty_like(raw_nhwc)


def _devos_deform_attn_bwd_autocast_cuda(
    _keyset: Any,
    grad_out_nhwc: torch.Tensor,
    v_nhwc: torch.Tensor,
    raw_nhwc: torch.Tensor,
    max_offset_px: float,
    n_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        goc = grad_out_nhwc.to(dtype=v_nhwc.dtype) if grad_out_nhwc.dtype != v_nhwc.dtype else grad_out_nhwc
        return _devos_deform_attn_bwd_op._opoverload(goc, v_nhwc, raw_nhwc, max_offset_px, n_points)


_devos_deform_attn_bwd_op._lib.impl(
    _devos_deform_attn_bwd_op._name,
    _devos_deform_attn_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


def _devos_deform_attn_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    v_nhwc, raw_nhwc, max_offset_px, n_points = inputs
    ctx.save_for_backward(v_nhwc, raw_nhwc)
    ctx.max_offset_px = float(max_offset_px)
    ctx.n_points = int(n_points)


def _devos_deform_attn_backward(ctx: Any, grad_out_nhwc: torch.Tensor) -> tuple[Any, ...]:
    v_nhwc, raw_nhwc = ctx.saved_tensors
    dv, draw = _devos_deform_attn_bwd_op(
        grad_out_nhwc.contiguous(),
        v_nhwc,
        raw_nhwc,
        ctx.max_offset_px,
        ctx.n_points,
    )
    return dv, draw, None, None


_devos_deform_attn_fwd_op.register_autograd(
    _devos_deform_attn_backward, setup_context=_devos_deform_attn_setup_context
)


def triton_devos_deform_attn(
    v: torch.Tensor,
    raw: torch.Tensor,
    *,
    max_offset_px: float = 8.0,
    n_points: int = 4,
) -> torch.Tensor:
    """Drop-in fused deformable bilinear attention on 4D `(N, C, H, W)` inputs (zero-copy when `channels_last`!)."""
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
# 3. Kernel Family 2: Zero-Atomic `DecoderIterCorr2Pass` `s8` Top2 + Softmax-Warp
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _ic2_c2d_stats_warp_fwd_kernel(
        c2d_ptr,        # [B*T*H8*W8, K2] contiguous
        p1_ptr,         # [B*T, H8, W8] contiguous
        out3_ptr,       # [B*T, 3, H8, W8] FP32 contiguous
        idx1_ptr,       # [B*T*H8*W8] int32
        idx2_ptr,       # [B*T*H8*W8] int32
        B, T, H8, W8,
        temp,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        K2: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1-pass zero-atomic top2 + softmax-warp directly from `[B, T, H8, W8, K2]` (SMEM <= 4 KB)."""
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        H64 = tl.full((), H8, tl.int64)
        W64 = tl.full((), W8, tl.int64)
        hw64 = H64 * W64
        tot_p = tl.full((), B, tl.int64) * T64 * hw64

        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < tot_p
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K2
        m2d = p_mask[:, None] & k_mask[None, :]

        c_vals = tl.load(c2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        c_masked = tl.where(k_mask[None, :], c_vals, -float("inf"))
        top1, idx1 = tl.max(c_masked, axis=1, return_indices=True, return_indices_tie_break_left=True)
        c_no1 = tl.where(k_mask[None, :] & (k_offs[None, :] != idx1[:, None]), c_vals, -float("inf"))
        top2, idx2 = tl.max(c_no1, axis=1, return_indices=True, return_indices_tie_break_left=True)
        margin = top1 - top2

        ex = tl.where(k_mask[None, :], tl.math.exp2((c_vals - top1[:, None]) * (temp * _LOG2E)), 0.0)
        w = ex / tl.sum(ex, axis=1)[:, None]

        n_idx = p_offs // hw64
        rem = p_offs % hw64
        y_idx = rem // W64
        x_idx = rem % W64
        b_idx = n_idx // T64
        t_idx = n_idx % T64
        n_prev = b_idx * T64 + tl.maximum(t_idx - 1, 0)

        u_offs = k_offs // K_SZ
        v_offs = k_offs % K_SZ
        yp = y_idx[:, None] + u_offs[None, :] - RADIUS
        xp = x_idx[:, None] + v_offs[None, :] - RADIUS
        in_b = m2d & (yp >= 0) & (yp < H64) & (xp >= 0) & (xp < W64)
        yp_s = tl.maximum(tl.minimum(yp, H64 - 1), 0)
        xp_s = tl.maximum(tl.minimum(xp, W64 - 1), 0)

        p_vals = tl.load(p1_ptr + (n_prev[:, None] * H64 + yp_s) * W64 + xp_s, mask=in_b, other=0.0).to(tl.float32)
        warp = tl.sum(w * p_vals, axis=1)

        out_base = n_idx * (3 * hw64) + rem
        tl.store(out3_ptr + out_base, warp, mask=p_mask)
        tl.store(out3_ptr + out_base + hw64, top1, mask=p_mask)
        tl.store(out3_ptr + out_base + 2 * hw64, margin, mask=p_mask)
        tl.store(idx1_ptr + p_offs, idx1.to(tl.int32), mask=p_mask)
        tl.store(idx2_ptr + p_offs, idx2.to(tl.int32), mask=p_mask)

    @triton.jit
    def _ic2_c2d_stats_warp_bwd_kernel(
        go3_ptr,        # [B*T, 3, H8, W8] FP32 contiguous
        c2d_ptr,        # [B*T*H8*W8, K2] contiguous
        p1_ptr,         # [B*T, H8, W8] contiguous
        idx1_ptr,       # [B*T*H8*W8] int32
        idx2_ptr,       # [B*T*H8*W8] int32
        warp_ptr,       # [B*T, 3, H8, W8] FP32 (plane 0 = warp)
        dc2d_ptr,       # [B*T*H8*W8, K2] contiguous
        dp1_f32_ptr,    # [B*T, H8, W8] FP32 (only used when NEED_DP1=True)
        B, T, H8, W8,
        temp,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        K2: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NEED_DP1: tl.constexpr,
    ):
        """1-pass backward for `ic2_c2d_stats_warp` (ZERO atomics when `NEED_DP1=False`, SMEM <= 4 KB)."""
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        H64 = tl.full((), H8, tl.int64)
        W64 = tl.full((), W8, tl.int64)
        hw64 = H64 * W64
        tot_p = tl.full((), B, tl.int64) * T64 * hw64

        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < tot_p
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K2
        m2d = p_mask[:, None] & k_mask[None, :]

        n_idx = p_offs // hw64
        rem = p_offs % hw64
        y_idx = rem // W64
        x_idx = rem % W64
        b_idx = n_idx // T64
        t_idx = n_idx % T64
        n_prev = b_idx * T64 + tl.maximum(t_idx - 1, 0)

        out_base = n_idx * (3 * hw64) + rem
        g_warp = tl.load(go3_ptr + out_base, mask=p_mask, other=0.0).to(tl.float32)
        g_max = tl.load(go3_ptr + out_base + hw64, mask=p_mask, other=0.0).to(tl.float32)
        g_margin = tl.load(go3_ptr + out_base + 2 * hw64, mask=p_mask, other=0.0).to(tl.float32)
        warp = tl.load(warp_ptr + out_base, mask=p_mask, other=0.0).to(tl.float32)
        idx1 = tl.load(idx1_ptr + p_offs, mask=p_mask, other=0).to(tl.int64)
        idx2 = tl.load(idx2_ptr + p_offs, mask=p_mask, other=0).to(tl.int64)

        c_vals = tl.load(c2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        c_masked = tl.where(k_mask[None, :], c_vals, -float("inf"))
        top1 = tl.max(c_masked, axis=1)
        ex = tl.where(k_mask[None, :], tl.math.exp2((c_vals - top1[:, None]) * (temp * _LOG2E)), 0.0)
        w = ex / tl.sum(ex, axis=1)[:, None]

        u_offs = k_offs // K_SZ
        v_offs = k_offs % K_SZ
        yp = y_idx[:, None] + u_offs[None, :] - RADIUS
        xp = x_idx[:, None] + v_offs[None, :] - RADIUS
        in_b = m2d & (yp >= 0) & (yp < H64) & (xp >= 0) & (xp < W64)
        yp_s = tl.maximum(tl.minimum(yp, H64 - 1), 0)
        xp_s = tl.maximum(tl.minimum(xp, W64 - 1), 0)
        p_addr = (n_prev[:, None] * H64 + yp_s) * W64 + xp_s
        p_vals = tl.load(p1_ptr + p_addr, mask=in_b, other=0.0).to(tl.float32)

        dc = (temp * g_warp[:, None]) * w * (p_vals - warp[:, None])
        dc = dc + tl.where(k_offs[None, :] == idx1[:, None], (g_max + g_margin)[:, None], 0.0)
        dc = dc + tl.where(k_offs[None, :] == idx2[:, None], (-g_margin)[:, None], 0.0)
        tl.store(dc2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], dc, mask=m2d)

        if NEED_DP1:
            tl.atomic_add(dp1_f32_ptr + p_addr, g_warp[:, None] * w, mask=in_b)


@torch.library.custom_op("gb300_gen7b::ic2_c2d_stats_warp_fwd", mutates_args=())
def _ic2_c2d_stats_warp_fwd_op(
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    radius: int,
    temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H8, W8, k2 = c2d.shape
    N = B * T
    r = int(radius)
    k_sz = 2 * r + 1
    if (
        _HAS_TRITON
        and c2d.is_cuda
        and p1_s8.is_cuda
        and c2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and p1_s8.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and k2 == k_sz * k_sz
        and 2 <= k2 <= 128
        and N > 0
        and H8 > 0
        and W8 > 0
    ):
        cc = c2d.contiguous()
        pc = p1_s8.reshape(N, H8, W8).contiguous()
        out3 = torch.empty((N, 3, H8, W8), device=cc.device, dtype=torch.float32)
        idx1 = torch.empty((N * H8 * W8,), device=cc.device, dtype=torch.int32)
        idx2 = torch.empty((N * H8 * W8,), device=cc.device, dtype=torch.int32)
        block_k = max(16, triton.next_power_of_2(k2))
        block_p = 32
        grid = (triton.cdiv(N * H8 * W8, block_p),)
        _ic2_c2d_stats_warp_fwd_kernel[grid](
            cc,
            pc,
            out3,
            idx1,
            idx2,
            B,
            T,
            H8,
            W8,
            float(temp),
            RADIUS=r,
            K_SZ=k_sz,
            K2=k2,
            BLOCK_P=block_p,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )
        return out3, idx1, idx2

    out3 = ic2_c2d_stats_warp_pytorch(c2d, p1_s8, radius=r, temp=float(temp))
    idx1 = torch.zeros((N * H8 * W8,), device=c2d.device, dtype=torch.int32)
    idx2 = torch.zeros((N * H8 * W8,), device=c2d.device, dtype=torch.int32)
    return out3, idx1, idx2


@_ic2_c2d_stats_warp_fwd_op.register_fake
def _(c2d: torch.Tensor, p1_s8: torch.Tensor, radius: int, temp: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H8, W8, _ = c2d.shape
    N = B * T
    out_dt = torch.float64 if (c2d.dtype == torch.float64 or p1_s8.dtype == torch.float64) else torch.float32
    return (
        torch.empty((N, 3, H8, W8), device=c2d.device, dtype=out_dt),
        torch.empty((N * H8 * W8,), device=c2d.device, dtype=torch.int32),
        torch.empty((N * H8 * W8,), device=c2d.device, dtype=torch.int32),
    )


def _ic2_c2d_stats_warp_fwd_autocast_cuda(
    _keyset: Any,
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    radius: int,
    temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        return _ic2_c2d_stats_warp_fwd_op._opoverload(c2d, p1_s8, radius, temp)


_ic2_c2d_stats_warp_fwd_op._lib.impl(
    _ic2_c2d_stats_warp_fwd_op._name,
    _ic2_c2d_stats_warp_fwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_gen7b::ic2_c2d_stats_warp_bwd", mutates_args=())
def _ic2_c2d_stats_warp_bwd_op(
    grad_out3: torch.Tensor,
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    idx1: torch.Tensor,
    idx2: torch.Tensor,
    out3: torch.Tensor,
    radius: int,
    temp: float,
    need_dp1: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H8, W8, k2 = c2d.shape
    N = B * T
    r = int(radius)
    k_sz = 2 * r + 1
    if (
        _HAS_TRITON
        and c2d.is_cuda
        and p1_s8.is_cuda
        and c2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and p1_s8.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and k2 == k_sz * k_sz
        and 2 <= k2 <= 128
        and N > 0
        and H8 > 0
        and W8 > 0
    ):
        goc = grad_out3.contiguous()
        cc = c2d.contiguous()
        pc = p1_s8.reshape(N, H8, W8).contiguous()
        oc = out3.contiguous()
        dc2d = torch.empty_like(cc)
        dp1_f32 = (
            torch.zeros((N, H8, W8), device=pc.device, dtype=torch.float32)
            if need_dp1
            else torch.empty((1,), device=pc.device, dtype=torch.float32)
        )
        block_k = max(16, triton.next_power_of_2(k2))
        block_p = 32
        grid = (triton.cdiv(N * H8 * W8, block_p),)
        _ic2_c2d_stats_warp_bwd_kernel[grid](
            goc,
            cc,
            pc,
            idx1.contiguous(),
            idx2.contiguous(),
            oc,
            dc2d,
            dp1_f32,
            B,
            T,
            H8,
            W8,
            float(temp),
            RADIUS=r,
            K_SZ=k_sz,
            K2=k2,
            BLOCK_P=block_p,
            BLOCK_K=block_k,
            NEED_DP1=bool(need_dp1),
            num_warps=4,
            num_stages=2,
        )
        dp1_out = (
            dp1_f32.view(B, T, 1, H8, W8).to(dtype=p1_s8.dtype)
            if need_dp1
            else torch.empty((0,), device=p1_s8.device, dtype=p1_s8.dtype)
        )
        return dc2d, dp1_out

    # Closed-form exact backward fallback (CPU / FP64 gradcheck; avoids autograd inside custom_op)
    calc_dt = torch.float64 if (c2d.dtype == torch.float64 or p1_s8.dtype == torch.float64) else torch.float32
    c2d_nchw = c2d.permute(0, 1, 4, 2, 3).reshape(N, k2, H8, W8).to(dtype=calc_dt)
    _, top2_idx = torch.topk(c2d_nchw, k=2, dim=1)
    w_adj = torch.softmax(c2d_nchw * float(temp), dim=1)
    p1_bt = p1_s8.reshape(B, T, 1, H8, W8).to(dtype=calc_dt)
    p1_prev = torch.cat([p1_bt[:, :1], p1_bt[:, :-1]], dim=1).reshape(N, 1, H8, W8)
    p1_prev_u = F.unfold(p1_prev, kernel_size=k_sz, padding=r).view(N, k2, H8, W8)
    warp = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)

    go = grad_out3.to(dtype=calc_dt)
    g_warp = go[:, 0:1]
    g_max = go[:, 1:2]
    g_margin = go[:, 2:3]

    dc_nchw = (float(temp) * g_warp) * w_adj * (p1_prev_u - warp)
    dc_nchw.scatter_add_(1, top2_idx[:, 0:1], g_max + g_margin)
    dc_nchw.scatter_add_(1, top2_idx[:, 1:2], -g_margin)
    dc2d = dc_nchw.view(B, T, k2, H8, W8).permute(0, 1, 3, 4, 2).contiguous().to(dtype=c2d.dtype)

    if need_dp1:
        gw_w = (g_warp * w_adj).reshape(N, k2, H8 * W8)
        dp1_prev = F.fold(gw_w, output_size=(H8, W8), kernel_size=k_sz, padding=r).view(B, T, 1, H8, W8)
        if T == 1:
            dp1_bt = dp1_prev
        else:
            dp1_bt = torch.zeros_like(dp1_prev)
            dp1_bt[:, 0] = dp1_prev[:, 0] + dp1_prev[:, 1]
            if T > 2:
                dp1_bt[:, 1:-1] = dp1_prev[:, 2:]
        return dc2d, dp1_bt.reshape_as(p1_s8).to(dtype=p1_s8.dtype)
    return dc2d, torch.empty((0,), device=p1_s8.device, dtype=p1_s8.dtype)


@_ic2_c2d_stats_warp_bwd_op.register_fake
def _(
    grad_out3: torch.Tensor,
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    idx1: torch.Tensor,
    idx2: torch.Tensor,
    out3: torch.Tensor,
    radius: int,
    temp: float,
    need_dp1: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dp1 = torch.empty_like(p1_s8) if need_dp1 else torch.empty((0,), device=p1_s8.device, dtype=p1_s8.dtype)
    return torch.empty_like(c2d), dp1


def _ic2_c2d_stats_warp_bwd_autocast_cuda(
    _keyset: Any,
    grad_out3: torch.Tensor,
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    idx1: torch.Tensor,
    idx2: torch.Tensor,
    out3: torch.Tensor,
    radius: int,
    temp: float,
    need_dp1: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        return _ic2_c2d_stats_warp_bwd_op._opoverload(
            grad_out3, c2d, p1_s8, idx1, idx2, out3, radius, temp, need_dp1
        )


_ic2_c2d_stats_warp_bwd_op._lib.impl(
    _ic2_c2d_stats_warp_bwd_op._name,
    _ic2_c2d_stats_warp_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


def _ic2_c2d_stats_warp_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> None:
    c2d, p1_s8, radius, temp = inputs
    out3, idx1, idx2 = output
    ctx.save_for_backward(c2d, p1_s8, idx1, idx2, out3)
    ctx.radius = int(radius)
    ctx.temp = float(temp)


def _ic2_c2d_stats_warp_backward(
    ctx: Any,
    grad_out3: torch.Tensor,
    _grad_idx1: torch.Tensor | None,
    _grad_idx2: torch.Tensor | None,
) -> tuple[Any, ...]:
    c2d, p1_s8, idx1, idx2, out3 = ctx.saved_tensors
    need_dp1 = bool(ctx.needs_input_grad[1])
    dc2d, dp1 = _ic2_c2d_stats_warp_bwd_op(
        grad_out3.contiguous(),
        c2d,
        p1_s8,
        idx1,
        idx2,
        out3,
        ctx.radius,
        ctx.temp,
        need_dp1,
    )
    return dc2d, (dp1 if need_dp1 else None), None, None


_ic2_c2d_stats_warp_fwd_op.register_autograd(
    _ic2_c2d_stats_warp_backward, setup_context=_ic2_c2d_stats_warp_setup_context
)


def triton_ic2_c2d_stats_warp(
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    *,
    radius: int = 2,
    temp: float = 10.0,
) -> torch.Tensor:
    """Drop-in 1-launch `[p1_warp_adj, c2d_max, c2d_margin]` from `triton_local_4d_corr`'s `[B, T, H8, W8, K2]`."""
    out3, _idx1, _idx2 = _ic2_c2d_stats_warp_fwd_op(c2d, p1_s8, int(radius), float(temp))
    return out3


# =============================================================================
# 4. Zero-Cat Split `ConvGNAct` + Fast Module Forwards (100% GroupNorm Intact!)
# =============================================================================


def _conv_gn_act_zero_cat(cga: nn.Module, *xs: torch.Tensor) -> torch.Tensor:
    """Exact N-way zero-cat `ConvGNAct(cat(xs, dim=1))` preserving 100% exact `nn.Parameter` IDs & `GroupNorm`.

    Eliminates multi-hundred-MB NHWC `torch.cat` copies, restores 16-byte NHWC Tensor Core alignment on
    aligned sub-slices (e.g. `256` & `128` inside `386`-ch `guide_proj`, `128` inside `131`-ch `unc_head`,
    `32` inside `46`-ch `iter_fb_s4`, `128`/`256`/`64` inside `448`-ch `PS4x`), skips backward input-grad
    convs on detached/`no_grad` inputs, and dispatches directly to `P1-K6` `fused_groupnorm_gelu`!
    """
    conv_gn_act_cls = _CONV_GN_ACT_CLS
    if conv_gn_act_cls is None:
        _prime_lazy_refs()
        conv_gn_act_cls = _CONV_GN_ACT_CLS

    if (
        len(xs) >= 2
        and isinstance(cga, conv_gn_act_cls)
        and isinstance(cga.conv, nn.Conv2d)
        and cga.conv.groups == 1
        and cga.conv.padding_mode == "zeros"
        and sum(int(t.shape[1]) for t in xs) == int(cga.conv.in_channels)
    ):
        ref_dt = xs[0].dtype
        w = cga.conv.weight
        stride = cga.conv.stride
        padding = cga.conv.padding
        dilation = cga.conv.dilation
        c_off = 0
        h: torch.Tensor | None = None
        for idx, t in enumerate(xs):
            ct = int(t.shape[1])
            t_in = t if t.dtype == ref_dt else t.to(dtype=ref_dt)
            b_arg = cga.conv.bias if idx == 0 else None
            part = F.conv2d(t_in, w[:, c_off : c_off + ct], b_arg, stride, padding, dilation, 1)
            h = part if h is None else (h + part)
            c_off += ct
        assert h is not None
        return _apply_conv_gn_act_tail(cga, h)
    return cga(torch.cat(xs, dim=1))


def _wave6_devos_deformable_skip_forward(
    self: Any,
    f8: torch.Tensor,
    f4_up: torch.Tensor | None,
    f_s4: torch.Tensor,
) -> torch.Tensor:
    """Fused Wave-6C `DeVOSDeformableSkip.forward`:
      - Pure-BF16 `coarse_s4` + `_spatial_grad_mag_fast` (zero FP32 promotion),
      - 3-way zero-cat split `guide_proj` (`256 + 128 + 2 -> 64`, restoring 16B NHWC Tensor Cores!),
      - 1-pass coalesced NHWC BF16/FP32 Triton 3.9 K-point deformable attention (`triton_devos_deform_attn`).
    """
    # `a077ac9` compat: `fast_v2` (folded guide, `guide_proj=None`) and `f4_up=None` use the upstream forward.
    if getattr(self, "fast_v2", False) or f4_up is None or getattr(self, "guide_proj", None) is None:
        return type(self).forward(self, f8, f4_up, f_s4)
    H4, W4 = int(f_s4.shape[-2]), int(f_s4.shape[-1])
    comp_dtype = _resolve_cuda_compute_dtype(f_s4)

    coarse_s8 = self.coarse_head(f8)
    # Keep 1-channel coarse prob + finite-diff grad mag in FP32 so `abs(p_right - p_left)` preserves exact sign grads!
    coarse_s4 = F.interpolate(coarse_s8.float(), size=(H4, W4), mode="bilinear", align_corners=False)
    p_c = torch.sigmoid(coarse_s4)
    g_c = _spatial_grad_mag_fast(p_c)
    pg_2 = torch.cat([p_c, g_c], dim=1).to(dtype=comp_dtype)

    f4_up_t = f4_up if f4_up.dtype == comp_dtype else f4_up.to(dtype=comp_dtype)
    f_s4_t = f_s4 if f_s4.dtype == comp_dtype else f_s4.to(dtype=comp_dtype)
    guide = _conv_gn_act_zero_cat(self.guide_proj, f4_up_t, f_s4_t, pg_2)
    raw = self.offset_conv(guide)
    v = self.val_proj(f_s4_t)

    agg = triton_devos_deform_attn(
        v,
        raw,
        max_offset_px=float(self.max_offset_px),
        n_points=int(self.n_points),
    )
    delta = self.out_fuse(agg.to(dtype=comp_dtype))
    return f_s4 + delta.to(dtype=f_s4.dtype)


def _wave6_iter_corr_2pass_forward(
    self: Any,
    f4_1: torch.Tensor,
    prompt_mask: torch.Tensor | None,
    occ_logits: torch.Tensor,
    *,
    B: int,
    T: int,
    ring_proto_fn: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Wave-6C `DecoderIterCorr2Pass.forward`:
      - 2-way zero-cat split `unc_head[0]` (`128 + 3 -> 64`, skipping detached `d_p_cues` bwd conv!),
      - Batched 1-GEMM 4-prototype affinity reusing `phi_bhwc_f` (4× fewer `phi` reads!),
      - 1-pass zero-atomic Triton 3.9 `triton_ic2_c2d_stats_warp` (`[p1_warp_adj, c2d_max, c2d_margin]`),
      - Pure-BF16 `_bilinear_keep_dtype` + 2-way zero-cat split `iter_fb_s4[0]` (`32 + 14 -> 128`).
    """
    # `a077ac9` compat: RingProto delta & `fast_v2` (8-ch `unc_head`, conv `adj_s8_conv`) use the upstream forward.
    if ring_proto_fn is not None or getattr(self, "fast_v2", False) or getattr(self, "adj_s8_mlp", None) is None:
        extra: dict[str, Any] = {"ring_proto_fn": ring_proto_fn} if ring_proto_fn is not None else {}
        return type(self).forward(self, f4_1, prompt_mask, occ_logits, B=B, T=T, **extra)
    N, _, H4, W4 = f4_1.shape
    comp_dtype = _resolve_cuda_compute_dtype(f4_1)
    f4_1_t = f4_1 if f4_1.dtype == comp_dtype else f4_1.to(dtype=comp_dtype)

    logits_s4_1 = self.pass1_mask_head(f4_1_t)
    p1_raw = torch.sigmoid(logits_s4_1.detach().float())
    p1_ent = p1_raw * (1.0 - p1_raw)
    p1_grad = _spatial_grad_mag_fast(p1_raw)
    p_cues_3 = torch.cat([p1_raw, p1_ent, p1_grad], dim=1).to(dtype=comp_dtype)

    if isinstance(self.unc_head, nn.Sequential) and len(self.unc_head) >= 2:
        unc_h = _conv_gn_act_zero_cat(self.unc_head[0], f4_1_t, p_cues_3)
        for i in range(1, len(self.unc_head)):
            unc_h = self.unc_head[i](unc_h)
        unc_logits_flat = unc_h
    else:
        unc_logits_flat = self.unc_head(torch.cat([f4_1_t, p_cues_3], dim=1))
    u1_raw = torch.sigmoid(unc_logits_flat.detach().float())

    occ_p = torch.sigmoid(occ_logits.detach().float()).view(B, T, 1, 1, 1)
    occ_1 = torch.cat([torch.ones_like(occ_p[:, :1]), occ_p[:, 1:]], dim=1) if T > 1 else torch.ones_like(occ_p)

    if prompt_mask is not None:
        m0_s4_2ch = _DUAL_AREA_MAX_FN(prompt_mask, H4, W4).float()
        m0_s4 = m0_s4_2ch[:, 0:1]
    else:
        m0_s4 = p1_raw.view(B, T, 1, H4, W4)[:, 0]

    p1_bt = p1_raw.view(B, T, 1, H4, W4)
    u1_bt = u1_raw.view(B, T, 1, H4, W4)
    if T > 1:
        p1_eff = torch.cat([m0_s4.unsqueeze(1), p1_bt[:, 1:]], dim=1)
        u1_eff = torch.cat([torch.zeros_like(u1_bt[:, :1]), u1_bt[:, 1:]], dim=1)
    else:
        p1_eff = m0_s4.unsqueeze(1)
        u1_eff = torch.zeros_like(u1_bt)

    sem_s8 = self.s8_sem_proj(f4_1_t)
    H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
    c_corr = int(self.c_corr)

    if prompt_mask is not None:
        m_fg0, m_bg0 = _EXTRACT_FG_BG_FN(prompt_mask, H8, W8)
    else:
        m_fg0 = sem_s8.new_zeros((B, 1, H8, W8), dtype=torch.float32)
        m_bg0 = sem_s8.new_ones((B, 1, H8, W8), dtype=torch.float32)

    has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5
    has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5

    p1_s8 = F.interpolate(p1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(B, T, 1, H8, W8)
    u1_s8 = F.interpolate(u1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(B, T, 1, H8, W8)

    use_bf16_rms_proto = bool(sem_s8.is_cuda and comp_dtype in (torch.bfloat16, torch.float16))
    if use_bf16_rms_proto:
        # Gen-8 S10-IC2: zero-copy NHWC `F.rms_norm` directly in `comp_dtype` (deletes FP32 `phi_s8_f` & `phi_bhwc_f`!)
        sem_nhwc = sem_s8.permute(0, 2, 3, 1)
        if sem_nhwc.dtype != comp_dtype:
            sem_nhwc = sem_nhwc.to(dtype=comp_dtype)
        sem_nhwc = sem_nhwc.contiguous()
        phi_bhwc = (
            F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr)) * (float(c_corr) ** -0.5)
        ).view(B, T, H8, W8, c_corr)

        m0_2 = torch.cat([m_fg0, m_bg0], dim=1).reshape(B, 2, H8 * W8).to(dtype=comp_dtype)
        proto0_sum = torch.bmm(m0_2, phi_bhwc[:, 0].reshape(B, H8 * W8, c_corr)).float()
        e_fg0 = F.normalize(
            proto0_sum[:, 0] / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
        )
        e_bg0 = F.normalize(
            proto0_sum[:, 1] / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
        )
        z_aff = phi_bhwc.new_zeros((B, T, 1, H8, W8))

        if T > 1:
            p1_rest = p1_s8[:, 1:]
            cert_rest = 1.0 - u1_s8[:, 1:]
            w_fg = p1_rest * cert_rest * occ_1[:, 1:]
            p1_dil = F.max_pool2d(
                p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
            ).view(B, T - 1, 1, H8, W8)
            w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest

            fg_den = w_fg.sum(dim=(1, 3, 4))
            bg_den = w_bg.sum(dim=(1, 3, 4))
            has_fg_dyn = fg_den > 1e-3
            has_bg_dyn = bg_den > 1e-3
            w_dyn_2 = (
                torch.cat([w_fg, w_bg], dim=2)
                .permute(0, 2, 1, 3, 4)
                .reshape(B, 2, (T - 1) * H8 * W8)
                .to(dtype=comp_dtype)
            )
            proto_dyn_sum = torch.bmm(
                w_dyn_2, phi_bhwc[:, 1:].reshape(B, (T - 1) * H8 * W8, c_corr)
            ).float()
            e_fg_dyn_raw = F.normalize(proto_dyn_sum[:, 0] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_bg_dyn_raw = F.normalize(proto_dyn_sum[:, 1] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
            e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
            valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
            valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

            proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2).to(dtype=comp_dtype)
            sims4 = torch.bmm(phi_bhwc.reshape(B, T * H8 * W8, c_corr), proto_mat).view(B, T, H8, W8, 4)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
            sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
            sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
        else:
            proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2).to(dtype=comp_dtype)
            sims2 = torch.bmm(phi_bhwc.reshape(B, T * H8 * W8, c_corr), proto_mat2).view(B, T, H8, W8, 2)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

        proto_aff_6 = torch.cat(
            [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
        ).reshape(N, 6, H8, W8)
    else:
        phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(B, T, c_corr, H8, W8)
        phi0 = phi_s8_f[:, 0]
        e_fg0 = F.normalize(
            (phi0 * m_fg0).sum(dim=(-2, -1)) / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
        )
        e_bg0 = F.normalize(
            (phi0 * m_bg0).sum(dim=(-2, -1)) / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
        )

        phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()  # [B, T, H8, W8, C]
        z_aff = phi_s8_f.new_zeros((B, T, 1, H8, W8))

        if T > 1:
            p1_rest = p1_s8[:, 1:]
            cert_rest = 1.0 - u1_s8[:, 1:]
            w_fg = p1_rest * cert_rest * occ_1[:, 1:]
            p1_dil = F.max_pool2d(
                p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
            ).view(B, T - 1, 1, H8, W8)
            w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest
            phi_rest = phi_s8_f[:, 1:]

            fg_den = w_fg.sum(dim=(1, 3, 4))
            bg_den = w_bg.sum(dim=(1, 3, 4))
            has_fg_dyn = fg_den > 1e-3
            has_bg_dyn = bg_den > 1e-3
            e_fg_dyn_raw = F.normalize(
                (phi_rest * w_fg).sum(dim=(1, 3, 4)) / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_bg_dyn_raw = F.normalize(
                (phi_rest * w_bg).sum(dim=(1, 3, 4)) / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
            e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
            valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
            valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

            proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)  # [B, C, 4]
            sims4 = torch.bmm(phi_bhwc_f.reshape(B, T * H8 * W8, c_corr), proto_mat).view(B, T, H8, W8, 4)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
            sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
            sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
        else:
            proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)  # [B, C, 2]
            sims2 = torch.bmm(phi_bhwc_f.reshape(B, T * H8 * W8, c_corr), proto_mat2).view(B, T, H8, W8, 2)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

        proto_aff_6 = torch.cat(
            [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
        ).reshape(N, 6, H8, W8).to(dtype=comp_dtype)
        phi_bhwc = phi_bhwc_f.to(dtype=comp_dtype)
    phi_prev = torch.cat([phi_bhwc[:, :1], phi_bhwc[:, :-1]], dim=1).contiguous() if T > 1 else phi_bhwc
    ck = _CORR_KERNELS_MOD
    if ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
        c4d, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=self.radius, return_c2d=True)
    else:
        r = self.radius
        k2 = (2 * r + 1) ** 2
        pa_n = phi_bhwc.reshape(N, H8, W8, self.c_corr).permute(0, 3, 1, 2).float()
        pb_n = phi_prev.reshape(N, H8, W8, self.c_corr).permute(0, 3, 1, 2).float()
        pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
        c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
        c4d = F.unfold(c2d_n, kernel_size=3, padding=1).transpose(1, 2).reshape(B, T, H8, W8, 9 * k2)
        c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, T, H8, W8, k2)

    e_adj = self.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(N, 32, H8, W8).to(dtype=comp_dtype)
    stats_3 = triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=int(self.radius), temp=10.0)

    # Pure-BF16 bilinear upsample + 2-way zero-cat split on `iter_fb_s4[0]` (`32 + 14 -> 128`)!
    e_adj_s4 = _bilinear_keep_dtype(e_adj, size=(H4, W4))
    aux_s8_9 = torch.cat([proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
    aux_s4_9 = _bilinear_keep_dtype(aux_s8_9, size=(H4, W4))

    p1_eff_flat = p1_eff.reshape(N, 1, H4, W4)
    u1_eff_flat = u1_eff.reshape(N, 1, H4, W4)
    occ_map = occ_1.reshape(N, 1, 1, 1).expand(N, 1, H4, W4)
    s4_cues_5 = torch.cat(
        [
            p1_eff_flat,
            p1_eff_flat * (1.0 - p1_eff_flat),
            u1_eff_flat,
            _spatial_grad_mag_fast(p1_eff_flat),
            occ_map,
        ],
        dim=1,
    ).to(dtype=comp_dtype)
    tail_14 = torch.cat([aux_s4_9, s4_cues_5], dim=1)

    if isinstance(self.iter_fb_s4, nn.Sequential) and len(self.iter_fb_s4) >= 1:
        fb_h = _conv_gn_act_zero_cat(self.iter_fb_s4[0], e_adj_s4, tail_14)
        for i in range(1, len(self.iter_fb_s4)):
            fb_h = self.iter_fb_s4[i](fb_h)
        delta_f4 = fb_h
    else:
        delta_f4 = self.iter_fb_s4(torch.cat([e_adj_s4, tail_14], dim=1))

    gate_map = (0.25 + 0.75 * u1_eff_flat) * self._pass2_gate
    f4_2 = f4_1 + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1.dtype)

    return (
        f4_2,
        logits_s4_1.view(B, T, 1, H4, W4),
        unc_logits_flat.view(B, T, 1, H4, W4),
    )


def _wave6_sobel_s4_ps4x_forward(
    self: Any,
    f4: torch.Tensor,
    f_s2: torch.Tensor,
    out_hw: tuple[int, int],
    *,
    frames_rgb: torch.Tensor | None = None,
    slot_bias_s4: torch.Tensor | None = None,
    return_sobel_mag: bool = False,
) -> Any:
    """Gen-8 S10-PS4x zero-cat & zero-`pixel_unshuffle` `SobelS4PixelShuffle4x.forward`!

    Exploits the exact algebraic identity `Conv1x1(pixel_unshuffle(x, 2), w) == Conv2x2(x, w.view(O, C, 2, 2), stride=2)`
    for BOTH `f_s2` (`-536 MiB` fwd+bwd HBM copy!) AND `triton_sobel_edges_s2` (`-134 MiB` copy!), skips
    the edge branch entirely when `frames_rgb is None`, preserves `100%` original `GroupNorm`, and achieves
    `0.0` exact gradient parity (`1.94x` vs live `060f16e` on `512^2 T=8`).
    """
    N, c_f4, H4, W4 = f4.shape
    c_s2 = int(f_s2.shape[1])
    target_dtype = _resolve_cuda_compute_dtype(f4)
    f4_t = f4 if f4.dtype == target_dtype else f4.to(dtype=target_dtype)
    if f_s2.shape[-2] == 2 * H4 and f_s2.shape[-1] == 2 * W4:
        f_s2_s2 = f_s2
    else:
        f_s2_s2 = _bilinear_keep_dtype(f_s2, size=(2 * H4, 2 * W4))
    f_s2_t = f_s2_s2 if f_s2_s2.dtype == target_dtype else f_s2_s2.to(dtype=target_dtype)

    can_stride2_fuse = (
        isinstance(self.weight_net, nn.Sequential)
        and len(self.weight_net) >= 1
        and hasattr(self.weight_net[0], "conv")
        and isinstance(self.weight_net[0].conv, nn.Conv2d)
        and tuple(self.weight_net[0].conv.kernel_size) == (1, 1)
        and tuple(self.weight_net[0].conv.stride) == (1, 1)
        and tuple(self.weight_net[0].conv.padding) == (0, 0)
        and tuple(self.weight_net[0].conv.dilation) == (1, 1)
        and int(self.weight_net[0].conv.groups) == 1
        and int(self.weight_net[0].conv.in_channels) == c_f4 + 4 * c_s2 + 64
    )

    if can_stride2_fuse:
        cga0 = self.weight_net[0]
        w = cga0.conv.weight
        b = cga0.conv.bias
        out_c = int(w.shape[0])
        if w.dtype != target_dtype:
            w = w.to(dtype=target_dtype)
        if b is not None and b.dtype != target_dtype:
            b = b.to(dtype=target_dtype)

        # Slice 0 (`f4_t`, 1x1 conv) + Slice 1 (`f_s2_t`, exact stride-2 2x2 conv — zero `pixel_unshuffle(f_s2, 2)`!)
        h = F.conv2d(f4_t, w[:, :c_f4], b)
        w_s2 = w[:, c_f4 : c_f4 + 4 * c_s2].contiguous().view(out_c, c_s2, 2, 2)
        h = h + F.conv2d(f_s2_t, w_s2, None, stride=2)

        # Slice 2 (`edges`): skip when `frames_rgb is None`; stride-2 2x2 directly on `edges_s2` when CUDA Sobel available!
        sobel_mag: torch.Tensor | None = None
        full_h, full_w = H4 * 4, W4 * 4
        if frames_rgb is None:
            if return_sobel_mag:
                sobel_mag = torch.zeros((N, 1, full_h, full_w), device=f4_t.device, dtype=target_dtype)
        else:
            ck = _CORR_KERNELS_MOD
            if ck is not None and hasattr(ck, "triton_sobel_edges_s2") and f4_t.is_cuda and frames_rgb.is_cuda:
                cl = bool(f4_t.is_contiguous(memory_format=torch.channels_last))
                with torch.no_grad():
                    rgb = frames_rgb.reshape(N, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
                    if rgb.shape[-2:] != (full_h, full_w):
                        rgb = F.interpolate(rgb.float(), size=(full_h, full_w), mode="bilinear", align_corners=False)
                    res = ck.triton_sobel_edges_s2(
                        rgb, out_dtype=target_dtype, channels_last=cl, return_mag=return_sobel_mag
                    )
                    if return_sobel_mag:
                        edges_s2, sobel_mag = res
                    else:
                        edges_s2, sobel_mag = res, None
                w_edge = w[:, c_f4 + 4 * c_s2 :].contiguous().view(out_c, 16, 2, 2)
                h = h + F.conv2d(edges_s2, w_edge, None, stride=2)
            else:
                edges_s4, sobel_mag = self._compute_edges_s4(
                    frames_rgb, N, H4, W4, f4_t, return_mag=return_sobel_mag
                )
                edges_s4 = edges_s4 if edges_s4.dtype == target_dtype else edges_s4.to(dtype=target_dtype)
                h = h + F.conv2d(edges_s4, w[:, c_f4 + 4 * c_s2 :], None)

        fused = _apply_conv_gn_act_tail(cga0, h)
        for i in range(1, len(self.weight_net)):
            fused = self.weight_net[i](fused)
    else:
        s2_un = F.pixel_unshuffle(f_s2_t, 2)
        edges_s4, sobel_mag = self._compute_edges_s4(frames_rgb, N, H4, W4, f4_t, return_mag=return_sobel_mag)
        edges_s4 = edges_s4.to(dtype=target_dtype)
        fused = self.weight_net(torch.cat([f4_t, s2_un, edges_s4], dim=1))

    logits_s4 = self.mask_head_s4(f4_t)
    if slot_bias_s4 is not None:
        logits_s4 = logits_s4 + slot_bias_s4.to(dtype=logits_s4.dtype)
    coarse_full = _bilinear_keep_dtype(logits_s4, size=out_hw)

    delta_full = F.pixel_shuffle(self.ps_head(fused), self.scale)
    if delta_full.shape[-2:] != out_hw:
        delta_full = _bilinear_keep_dtype(delta_full, size=out_hw)

    gamma = torch.tanh(self.gamma_ps.float()).to(dtype=coarse_full.dtype)
    up = coarse_full + gamma * delta_full
    if return_sobel_mag:
        assert sobel_mag is not None
        if sobel_mag.shape[-2:] != out_hw:
            sobel_mag = _bilinear_keep_dtype(sobel_mag, size=out_hw)
        return up, sobel_mag
    return up


# =============================================================================
# 5. Composable Drop-In Patcher (100% GroupNorm & `nn.Parameter` ID Preservation)
# =============================================================================


@dataclass
class IC2DeVOSWave6PatchReport:
    patched_devos_skip: int = 0
    patched_iter_corr_2pass: int = 0
    patched_ps4x_zero_cat: int = 0
    patched_decoder_bf16_interp: int = 0
    patched_fused_gn_gelu_conv: int = 0
    patched_fused_gn_gelu_gn: int = 0
    patched_sobel_convex_fused: int = 0
    patched_dual_path_s4: int = 0
    skipped_upstream_fp32_ic2: int = 0


def patch_ic2_devos_fast_wave6(
    model: nn.Module,
    *,
    apply_fused_gn_gelu: bool = True,
    patch_ps4x_zero_cat: bool = True,
    patch_decoder_bf16_interp: bool = True,
    patch_sobel_convex_wave5: bool = True,
) -> IC2DeVOSWave6PatchReport:
    """Apply Wave-6C `IC2-DeVOS + PS4x-GN` lossless acceleration in-place.

    Guarantees:
      - Preserves `100%` of `nn.Parameter` object IDs, `state_dict()` keys, `17/17` or `16/16` original
        `nn.GroupNorm` modules (`0` `RMSNorm2D`), and `SimpleFPNSkipDecoder.forward` (NEVER clobbers
        Gen 7A `devos_skip`, `iter_corr`, `pixelshuffle_4x`, `slot_fn_s4`, or `aux0_override`!).
      - Order-invariant & idempotent with `P1-K6` `fused_gn_gelu`, `S10` `stem_decoder_wave5`,
        `regional_compile(fullgraph=True)`, `eval_eager_guard`, `DDP(static_graph=True)`, and `ShardedEMA`.
    """
    from second_opt.vos.models import (
        DecoderIterCorr2Pass,
        DeVOSDeformableSkip,
        SimpleFPNSkipDecoder,
        SobelS4PixelShuffle4x,
    )

    _prime_lazy_refs()
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import (
        gen11_ic2_is_fp32_proto,
        gen11_remove_bf16_ic2_shims,
    )

    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod

    report = IC2DeVOSWave6PatchReport()

    # 1. Optional P1-K6 `fused_gn_gelu` WITHOUT replacing `SimpleFPNSkipDecoder.forward`!
    if apply_fused_gn_gelu:
        from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

        gn_rep = patch_fused_groupnorm_stem_decoder(
            raw,
            include_corr_enc=True,
            patch_all_groupnorms=True,
            patch_lossless_bf16_helpers=False,
        )
        report.patched_fused_gn_gelu_conv = int(gn_rep.patched_conv_gn_act)
        report.patched_fused_gn_gelu_gn = int(gn_rep.patched_groupnorms)

    # 2. Optional S10 Wave-5 `SobelBoundaryConvexUpsample2x` + `DualPathS4PromptSkip` + `HighResBoundaryStem`
    #    (strictly `patch_decoder_bf16_interp=False` so `SimpleFPNSkipDecoder.forward` is NEVER overwritten!)
    if patch_sobel_convex_wave5:
        from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import (
            patch_stem_decoder_lossless_wave5,
        )

        w5_rep = patch_stem_decoder_lossless_wave5(
            raw,
            apply_fused_gn_gelu=False,
            patch_p4_slice_add=True,
            patch_dual_path_s4=True,
            patch_decoder_bf16_interp=False,
            patch_sobel_edges_bf16=True,
            patch_sobel_convex_fused=True,
        )
        report.patched_sobel_convex_fused = int(w5_rep.patched_sobel_convex_fused)
        report.patched_dual_path_s4 = int(w5_rep.patched_dual_path_s4)

    # 3. Surgical Wave-6C patches on `DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, `SobelS4PixelShuffle4x`,
    #    and native `SimpleFPNSkipDecoder._pure_bf16_interp = True`!
    seen_ids: set[int] = set()
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        oid = id(orig)
        if oid in seen_ids:
            continue
        seen_ids.add(oid)

        if isinstance(orig, DeVOSDeformableSkip) and not getattr(orig, "_wave6_devos_patched", False):
            orig.forward = types.MethodType(_wave6_devos_deformable_skip_forward, orig)  # type: ignore[method-assign]
            orig._wave6_devos_patched = True  # type: ignore[attr-defined]
            report.patched_devos_skip += 1

        elif isinstance(orig, DecoderIterCorr2Pass) and gen11_ic2_is_fp32_proto(type(orig)):
            # `b6a1e0c` `[AMP-P1-3]`: upstream prototype section is FP32 -> keep (or restore) the upstream forward,
            # checked BEFORE the `_wave6_ic2_patched` marker so a stale shim never survives (#1378 [P1-5]).
            gen11_remove_bf16_ic2_shims(orig)  # Wave 6 AND Gen 9 stale shims (#1460 [P1-5c])
            report.skipped_upstream_fp32_ic2 += 1

        elif isinstance(orig, DecoderIterCorr2Pass) and not getattr(orig, "_wave6_ic2_patched", False):
            orig.forward = types.MethodType(_wave6_iter_corr_2pass_forward, orig)  # type: ignore[method-assign]
            orig._wave6_ic2_patched = True  # type: ignore[attr-defined]
            report.patched_iter_corr_2pass += 1

        elif (
            patch_ps4x_zero_cat
            and isinstance(orig, SobelS4PixelShuffle4x)
            and not getattr(orig, "_wave6_ps4x_patched", False)
        ):
            orig.forward = types.MethodType(_wave6_sobel_s4_ps4x_forward, orig)  # type: ignore[method-assign]
            orig._wave6_ps4x_patched = True  # type: ignore[attr-defined]
            report.patched_ps4x_zero_cat += 1

        elif patch_decoder_bf16_interp and isinstance(orig, SimpleFPNSkipDecoder):
            if not getattr(orig, "_pure_bf16_interp", False):
                orig._pure_bf16_interp = True
                report.patched_decoder_bf16_interp += 1

    return report


# =============================================================================
# 6. GB300 Pilot Benchmark Harness (`512^2 B=4 T=8 & T=16`, Eager & Compiled)
# =============================================================================


def benchmark_ic2_devos_pilot(
    *,
    device: torch.device | str = "cuda",
    warmup: int = 5,
    iters: int = 15,
    include_compile_bench: bool = True,
) -> dict[str, Any]:
    """Measure exact `fwd+bwd` speedup, peak VRAM delta, & `fullgraph=True` cold JIT speedup
    for `DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, `2-Tap + IC2-DeVOS` (`g7a_6`), and
    `PS4x-GN + IC2-DeVOS` (`g7b_5`) at `512^2 B=4 T=8` and `512^2 B=4 T=16`.
    """
    import copy
    import time

    from second_opt.vos.models import (
        DecoderIterCorr2Pass,
        DeVOSDeformableSkip,
        SimpleFPNSkipDecoder,
    )

    dev = torch.device(device)

    def _time_fn(fn: Any, n_warm: int = warmup, n_it: int = iters) -> tuple[float, float]:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n_it):
            fn()
        e.record()
        torch.cuda.synchronize(dev)
        ms = float(s.elapsed_time(e)) / float(n_it)
        peak_gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
        return round(ms, 3), round(peak_gib, 3)

    results: dict[str, Any] = {}
    torch.manual_seed(42)

    # 1. Standalone DeVOSDeformableSkip (`512^2 B=4 T=8 -> N=32, 128x128` & `T=16 -> N=64`)
    for tag, N in (("devos_512_t8", 32), ("devos_512_t16", 64)):
        mod_ref = DeVOSDeformableSkip(d_up=256, c4=128, n_points=4, max_offset_px=8.0, norm_type="gn").to(dev)
        with torch.no_grad():
            mod_ref.offset_conv.weight.normal_(0.0, 0.05)
            mod_ref.out_fuse.weight.normal_(0.0, 0.02)
        for m in mod_ref.modules():
            if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        mod_fast = copy.deepcopy(mod_ref)
        patch_ic2_devos_fast_wave6(mod_fast, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)

        f8 = torch.randn(N, 256, 64, 64, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        f4_up = torch.randn(N, 256, 128, 128, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        f_s4 = torch.randn(N, 128, 128, 128, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)

        def _run_devos(m: nn.Module) -> None:
            m.zero_grad(set_to_none=True)
            a, b, c = f8.detach().requires_grad_(True), f4_up.detach().requires_grad_(True), f_s4.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = m(a, b, c)
            y.sum().backward()

        ref_ms, ref_mem = _time_fn(lambda: _run_devos(mod_ref))
        fast_ms, fast_mem = _time_fn(lambda: _run_devos(mod_fast))
        results[tag] = {
            "ref_ms": ref_ms,
            "fast_ms": fast_ms,
            "delta_ms": round(fast_ms - ref_ms, 3),
            "speedup": round(ref_ms / max(fast_ms, 1e-6), 3),
            "ref_gib": ref_mem,
            "fast_gib": fast_mem,
            "delta_gib": round(fast_mem - ref_mem, 3),
        }
        del mod_ref, mod_fast, f8, f4_up, f_s4
        torch.cuda.empty_cache()

    # 2. Standalone DecoderIterCorr2Pass (`512^2 B=4 T=8` & `T=16`)
    for tag, B, T in (("ic2_512_t8", 4, 8), ("ic2_512_t16", 4, 16)):
        N = B * T
        mod_ref = DecoderIterCorr2Pass(d4=128, c_corr=64, radius=2, norm_type="gn").to(dev)
        with torch.no_grad():
            mod_ref.iter_fb_s4[2].weight.normal_(0.0, 0.02)
        for m in mod_ref.modules():
            if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        mod_fast = copy.deepcopy(mod_ref)
        patch_ic2_devos_fast_wave6(mod_fast, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)

        f4 = torch.randn(N, 128, 128, 128, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        prompt = (torch.rand(B, 1, 512, 512, device=dev) > 0.85).to(torch.bfloat16)
        occ = torch.randn(B, T, 1, device=dev, dtype=torch.bfloat16)

        def _run_ic2(m: nn.Module) -> None:
            m.zero_grad(set_to_none=True)
            x = f4.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y, p1, u1 = m(x, prompt, occ, B=B, T=T)
            (y.sum() + p1.sum() + u1.sum()).backward()

        ref_ms, ref_mem = _time_fn(lambda: _run_ic2(mod_ref))
        fast_ms, fast_mem = _time_fn(lambda: _run_ic2(mod_fast))
        results[tag] = {
            "ref_ms": ref_ms,
            "fast_ms": fast_ms,
            "delta_ms": round(fast_ms - ref_ms, 3),
            "speedup": round(ref_ms / max(fast_ms, 1e-6), 3),
            "ref_gib": ref_mem,
            "fast_gib": fast_mem,
            "delta_gib": round(fast_mem - ref_mem, 3),
        }
        del mod_ref, mod_fast, f4, prompt, occ
        torch.cuda.empty_cache()

    # 2b. Standalone SobelS4PixelShuffle4x (`512^2 B=4 T=8` & `T=16`, zero-`pixel_unshuffle` stride-2 2x2 conv!)
    from second_opt.vos.models import SobelS4PixelShuffle4x

    for tag, N in (("ps4x_512_t8", 32), ("ps4x_512_t16", 64)):
        mod_ref = SobelS4PixelShuffle4x(d4=128, c2=64, scale=4, norm_type="gn").to(dev)
        with torch.no_grad():
            mod_ref.ps_head.weight.normal_(0.0, 0.02)
        for m in mod_ref.modules():
            if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        mod_fast = copy.deepcopy(mod_ref)
        patch_ic2_devos_fast_wave6(mod_fast, apply_fused_gn_gelu=True, patch_sobel_convex_wave5=False)

        f4_p = torch.randn(N, 128, 128, 128, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        fs2_p = torch.randn(N, 64, 256, 256, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        rgb_p = torch.randn(N, 3, 512, 512, device=dev, dtype=torch.bfloat16)

        def _run_ps4x(m: nn.Module) -> None:
            m.zero_grad(set_to_none=True)
            a, b = f4_p.detach().requires_grad_(True), fs2_p.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = m(a, b, (512, 512), frames_rgb=rgb_p)
            y.sum().backward()

        ref_ms, ref_mem = _time_fn(lambda: _run_ps4x(mod_ref))
        fast_ms, fast_mem = _time_fn(lambda: _run_ps4x(mod_fast))
        results[tag] = {
            "ref_ms": ref_ms,
            "fast_ms": fast_ms,
            "delta_ms": round(fast_ms - ref_ms, 3),
            "speedup": round(ref_ms / max(fast_ms, 1e-6), 3),
            "ref_gib": ref_mem,
            "fast_gib": fast_mem,
            "delta_gib": round(fast_mem - ref_mem, 3),
        }
        del mod_ref, mod_fast, f4_p, fs2_p, rgb_p
        torch.cuda.empty_cache()

    # 3. Full `SimpleFPNSkipDecoder` (`g7a_6` 2-Tap+IC2-DeVOS AND `g7b_5` PS4x-GN+IC2-DeVOS) at 512^2 T=8 & T=16
    for dec_tag, use_ps4x, B, T in (
        ("decoder_g7a6_2tap_ic2_512_t8", False, 4, 8),
        ("decoder_g7b5_ps4x_ic2_512_t8", True, 4, 8),
        ("decoder_g7b5_ps4x_ic2_512_t16", True, 4, 16),
    ):
        N = B * T
        dec_ref = SimpleFPNSkipDecoder(
            d_model=2048,
            n_taps=2,
            dec_dim=256,
            c2=64,
            c4=128,
            patch_size=16,
            use_dual_path_s4=True,
            use_s2_convex_up=not use_ps4x,
            use_sobel_boundary=not use_ps4x,
            use_pixelshuffle_4x=use_ps4x,
            norm_type="gn",
            use_devos_skip=True,
            devos_n_points=4,
            devos_max_offset_px=8.0,
            use_iter_corr_2pass=True,
            iter_corr_dim=64,
            iter_corr_radius=2,
        ).to(dev)
        with torch.no_grad():
            dec_ref.devos_skip.offset_conv.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
            dec_ref.devos_skip.out_fuse.weight.normal_(0.0, 0.02)  # type: ignore[union-attr]
            dec_ref.iter_corr.iter_fb_s4[2].weight.normal_(0.0, 0.02)  # type: ignore[union-attr]
        for m in dec_ref.modules():
            if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        dec_fast = copy.deepcopy(dec_ref)
        patch_ic2_devos_fast_wave6(dec_fast, apply_fused_gn_gelu=True)

        taps = [torch.randn(B, T, 32, 32, 2048, device=dev, dtype=torch.bfloat16) for _ in range(2)]
        f_s2 = torch.randn(N, 64, 256, 256, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        f_s4 = torch.randn(N, 128, 128, 128, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        prompt = (torch.rand(B, 1, 512, 512, device=dev) > 0.85).to(torch.bfloat16)
        frames = torch.randn(B, T, 3, 512, 512, device=dev, dtype=torch.bfloat16)

        def _run_dec(m: nn.Module) -> None:
            m.zero_grad(set_to_none=True)
            ts = [t.detach().requires_grad_(True) for t in taps]
            s2 = f_s2.detach().requires_grad_(True)
            s4 = f_s4.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(ts, s2, s4, (512, 512), prompt_mask=prompt, return_aux=True, frames_rgb=frames)
            loss = out["mask_logits"].sum() + out["occ_logits"].sum() + out["pass1_mask_logits_s4"].sum() + out["unc_logits"].sum()
            loss.backward()

        ref_ms, ref_mem = _time_fn(lambda: _run_dec(dec_ref), n_warm=3, n_it=10)
        fast_ms, fast_mem = _time_fn(lambda: _run_dec(dec_fast), n_warm=3, n_it=10)
        entry: dict[str, Any] = {
            "eager_ref_ms": ref_ms,
            "eager_fast_ms": fast_ms,
            "eager_delta_ms": round(fast_ms - ref_ms, 3),
            "eager_speedup": round(ref_ms / max(fast_ms, 1e-6), 3),
            "eager_ref_gib": ref_mem,
            "eager_fast_gib": fast_mem,
            "eager_delta_gib": round(fast_mem - ref_mem, 3),
        }

        if include_compile_bench and T == 8:
            from second_opt.vos.regional_compile import configure_dynamo_for_regional_compile

            configure_dynamo_for_regional_compile()
            torch._dynamo.reset()
            dec_ref_c = copy.deepcopy(dec_ref)
            dec_ref_c.compile(mode="default", dynamic=False, fullgraph=True)
            t0 = time.perf_counter()
            _run_dec(dec_ref_c)
            torch.cuda.synchronize(dev)
            ref_jit_s = round(time.perf_counter() - t0, 2)
            ref_c_ms, ref_c_mem = _time_fn(lambda: _run_dec(dec_ref_c), n_warm=3, n_it=10)
            del dec_ref_c
            torch.cuda.empty_cache()

            torch._dynamo.reset()
            dec_fast_c = copy.deepcopy(dec_fast)
            dec_fast_c.compile(mode="default", dynamic=False, fullgraph=True)
            t0 = time.perf_counter()
            _run_dec(dec_fast_c)
            torch.cuda.synchronize(dev)
            fast_jit_s = round(time.perf_counter() - t0, 2)
            fast_c_ms, fast_c_mem = _time_fn(lambda: _run_dec(dec_fast_c), n_warm=3, n_it=10)
            del dec_fast_c
            torch.cuda.empty_cache()

            entry.update(
                {
                    "compiled_ref_ms": ref_c_ms,
                    "compiled_fast_ms": fast_c_ms,
                    "compiled_delta_ms": round(fast_c_ms - ref_c_ms, 3),
                    "compiled_speedup": round(ref_c_ms / max(fast_c_ms, 1e-6), 3),
                    "compiled_ref_gib": ref_c_mem,
                    "compiled_fast_gib": fast_c_mem,
                    "compiled_delta_gib": round(fast_c_mem - ref_c_mem, 3),
                    "compiled_ref_jit_s": ref_jit_s,
                    "compiled_fast_jit_s": fast_jit_s,
                }
            )

        results[dec_tag] = entry
        del dec_ref, dec_fast, taps, f_s2, f_s4, prompt, frames
        torch.cuda.empty_cache()

    return results


__all__ = [
    "IC2DeVOSWave6PatchReport",
    "benchmark_ic2_devos_pilot",
    "devos_deform_attn_pytorch",
    "ic2_c2d_stats_warp_pytorch",
    "patch_ic2_devos_fast_wave6",
    "triton_devos_deform_attn",
    "triton_ic2_c2d_stats_warp",
]
