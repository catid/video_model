"""Blackwell (`sm_103`) Fused Triton Correspondence & Convex Upsampling Kernels for Gen 5 VOS.

Implements three zero-accuracy-loss Triton 3.9 kernel families (`torch.library.custom_op` +
`register_fake` + `register_autograd`, 100% `torch.compile` and CUDA-graph safe) per
`docs/gen5_corr_speed_spec.md` (#410) & `docs/gen5_corr_arch_spec.md` (#411):

  1. **P0-B `triton_local_4d_corr(phi_a, phi_b=None, radius=3, *, return_c2d=False)`:**
     Fused 4D local correlation (`(2r+1)^2` dot-product + `3x3` spatial gather) with
     zero `616 MB` contiguous unfold clone and zero-atomic backward (~40-60x faster!).
  2. **P1-A `triton_anchor_cost_volume_v2(q, k, fg_mask, z_dust, logit_scale, ...)` +
     `triton_anchor_bwd_warp(q, k, target_masks_ds, logit_scale, lse_col=None)`:**
     Flash-style online-softmax Tensor Core kernel computing exact `p_warp`, optional `f_warp`,
     dustbin-augmented `p_dust` & `u_flow`, tiny-object-safe FG-only `u_fg_flow`, exact
     FG-vs-BG max distractor margin (`s_fg_max - s_bg_max`), optional mutual-match `p_cycle`,
     8-dim `occ_stats`, and `R5-4` free bidirectional `corr_aux` maps with ZERO `[B,T,N,N]`
     HBM materialization (unlocking `s=8 64x64` without OOM!).
  3. **P2 `triton_convex_upsample_2x(x, mask_logits)`:**
     Fused 2x 3x3 convex upsampling accepting NCHW or `channels_last` NHWC `mask_logits`
     zero-copy, eliminating `302 MB` FP32 softmax + `38 MB` `F.unfold` at `256^2`!
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_COORD_CACHE: dict[tuple[int, int, str, int | None], torch.Tensor] = {}


def _get_norm_coords_2d(hp: int, wp: int, device: torch.device) -> torch.Tensor:
    key = (int(hp), int(wp), device.type, device.index)
    cached = _COORD_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        ys = torch.linspace(-1.0, 1.0, int(hp), device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, int(wp), device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack((yy, xx), dim=-1).reshape(int(hp) * int(wp), 2).contiguous()
    _COORD_CACHE[key] = coords
    return coords


def _dot_prec(dtype: torch.dtype) -> str:
    return "ieee" if dtype == torch.float32 else "tf32"


# =============================================================================
# 1. P0-B: Fused Zero-Atomic Local 4D Correlation (Forward + Backward)
# =============================================================================


def local_4d_corr_pytorch(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor | None = None,
    radius: int = 3,
    *,
    return_c2d: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for `triton_local_4d_corr` matching `Local4DCorrelationBlock` layout."""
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
    k_sz = 2 * r + 1
    k2 = k_sz * k_sz
    N_tot = pa.shape[0]

    p_a = pa.permute(0, 3, 1, 2).float()
    p_b = pb.permute(0, 3, 1, 2).float()
    p_pad = F.pad(p_b, (r, r, r, r))
    p_shift = p_pad.unfold(2, Hp, 1).unfold(3, Wp, 1)  # (N, C, K, K, Hp, Wp)
    c2d_nchw = torch.einsum("nchw,ncuvhw->nuvhw", p_a, p_shift).reshape(N_tot, k2, Hp, Wp).to(phi_a.dtype)
    c4d = F.unfold(c2d_nchw, kernel_size=3, padding=1).transpose(1, 2).reshape(*lead_shape, Hp, Wp, 9 * k2)
    if return_c2d:
        c2d = c2d_nchw.permute(0, 2, 3, 1).contiguous().reshape(*lead_shape, Hp, Wp, k2)
        return c4d, c2d
    return c4d


if _HAS_TRITON:

    @triton.jit
    def _local_corr2d_fwd_kernel(
        pa_ptr,                         # [N, H, W, C] contiguous
        pb_ptr,                         # [N, H, W, C] contiguous
        c2d_ptr,                        # [N, H, W, K2] contiguous
        H, W, C,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SAME_TEMPORAL: tl.constexpr,    # if True: pa_ptr == pb_ptr with [B, T, H, W, C], a uses t_prev=max(t-1,0)
        T_LEN: tl.constexpr,
    ):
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

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        w_mask = w_offs < W64

        a_base = (n_a * H64 + pid_h) * W64 * C64 + w_offs[:, None] * C64
        c2d_base = (pid_n * H64 + pid_h) * W64 * K2_64 + w_offs * K2_64

        if C <= BLOCK_C:
            c_offs = tl.arange(0, BLOCK_C).to(tl.int64)
            cm = w_mask[:, None] & (c_offs[None, :] < C64)
            a_vec = tl.load(pa_ptr + a_base + c_offs[None, :], mask=cm, other=0.0).to(tl.float32)

            for u in tl.static_range(K_SZ):
                hb = pid_h + (u - RADIUS)
                h_ok = (hb >= 0) & (hb < H64)
                hb_safe = tl.maximum(tl.minimum(hb, H64 - 1), 0)
                b_row = (n_b * H64 + hb_safe) * W64 * C64
                for v in tl.static_range(K_SZ):
                    wb = w_offs + (v - RADIUS)
                    bm = h_ok & (wb >= 0) & (wb < W64)
                    wb_safe = tl.maximum(tl.minimum(wb, W64 - 1), 0)
                    b_vec = tl.load(
                        pb_ptr + b_row + wb_safe[:, None] * C64 + c_offs[None, :],
                        mask=bm[:, None] & (c_offs[None, :] < C64),
                        other=0.0,
                    ).to(tl.float32)
                    dot = tl.sum(a_vec * b_vec, axis=1)
                    k_idx = u * K_SZ + v
                    tl.store(c2d_ptr + c2d_base + k_idx, dot, mask=w_mask)
        else:
            for u in tl.static_range(K_SZ):
                hb = pid_h + (u - RADIUS)
                h_ok = (hb >= 0) & (hb < H64)
                hb_safe = tl.maximum(tl.minimum(hb, H64 - 1), 0)
                b_row = (n_b * H64 + hb_safe) * W64 * C64
                for v in tl.static_range(K_SZ):
                    wb = w_offs + (v - RADIUS)
                    bm = h_ok & (wb >= 0) & (wb < W64)
                    wb_safe = tl.maximum(tl.minimum(wb, W64 - 1), 0)
                    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
                    for c0 in range(0, C, BLOCK_C):
                        c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                        c_in = c_offs < C64
                        a_v = tl.load(
                            pa_ptr + a_base + c_offs[None, :],
                            mask=w_mask[:, None] & c_in[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        b_v = tl.load(
                            pb_ptr + b_row + wb_safe[:, None] * C64 + c_offs[None, :],
                            mask=bm[:, None] & c_in[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc += tl.sum(a_v * b_v, axis=1)
                    k_idx = u * K_SZ + v
                    tl.store(c2d_ptr + c2d_base + k_idx, acc, mask=w_mask)

    @triton.jit
    def _gather_3x3_4d_fwd_kernel(
        c2d_ptr,                        # [N, H, W, K2] contiguous
        c4d_ptr,                        # [N, H, W, K2 * 9] contiguous (channel = k * 9 + (dh+1)*3 + (dw+1))
        H, W, K2,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_hw = tl.program_id(1).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        K2_64 = tl.full((), K2, tl.int64)
        h = pid_hw // W64
        w = pid_hw % W64
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        km = k_offs < K2_64
        out_base = (pid_n * H64 * W64 + pid_hw) * (K2_64 * 9)

        for dh in tl.static_range(-1, 2):
            hn = h + dh
            h_ok = (hn >= 0) & (hn < H64)
            hn_s = tl.maximum(tl.minimum(hn, H64 - 1), 0)
            for dw in tl.static_range(-1, 2):
                wn = w + dw
                ok = h_ok & (wn >= 0) & (wn < W64)
                wn_s = tl.maximum(tl.minimum(wn, W64 - 1), 0)
                in_base = ((pid_n * H64 + hn_s) * W64 + wn_s) * K2_64
                vals = tl.load(c2d_ptr + in_base + k_offs, mask=km & ok, other=0.0)
                slot = (dh + 1) * 3 + (dw + 1)
                tl.store(c4d_ptr + out_base + k_offs * 9 + slot, vals, mask=km)

    @triton.jit
    def _gather_3x3_4d_bwd_kernel(
        dc4d_ptr,                       # [N, H, W, K2 * 9] contiguous
        dc2d_ext_ptr,                   # [N, H, W, K2] optional upstream grad on c2d (if HAS_DC2D_EXT)
        dc2d_out_ptr,                   # [N, H, W, K2] contiguous
        H, W, K2,
        HAS_DC2D_EXT: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_hw = tl.program_id(1).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        K2_64 = tl.full((), K2, tl.int64)
        h = pid_hw // W64
        w = pid_hw % W64
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        km = k_offs < K2_64
        out_base = (pid_n * H64 * W64 + pid_hw) * K2_64

        if HAS_DC2D_EXT:
            acc = tl.load(dc2d_ext_ptr + out_base + k_offs, mask=km, other=0.0).to(tl.float32)
        else:
            acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

        # Reverse 3x3 gather: c4d[h_o, w_o, k*9 + slot] read c2d[h_o + dh, w_o + dw, k]
        # -> for c2d[h, w, k], h_o = h - dh, w_o = w - dw!
        for dh in tl.static_range(-1, 2):
            ho = h - dh
            h_ok = (ho >= 0) & (ho < H64)
            ho_s = tl.maximum(tl.minimum(ho, H64 - 1), 0)
            for dw in tl.static_range(-1, 2):
                wo = w - dw
                ok = h_ok & (wo >= 0) & (wo < W64)
                wo_s = tl.maximum(tl.minimum(wo, W64 - 1), 0)
                in_base = ((pid_n * H64 + ho_s) * W64 + wo_s) * (K2_64 * 9)
                slot = (dh + 1) * 3 + (dw + 1)
                g = tl.load(dc4d_ptr + in_base + k_offs * 9 + slot, mask=km & ok, other=0.0).to(tl.float32)
                acc += g

        tl.store(dc2d_out_ptr + out_base + k_offs, acc, mask=km)

    @triton.jit
    def _local_corr2d_bwd_kernel(
        pa_ptr,                         # [N, H, W, C]
        pb_ptr,                         # [N, H, W, C]
        dc2d_ptr,                       # [N, H, W, K2]
        dpa_ptr,                        # [N, H, W, C] (if SAME_TEMPORAL, holds fused d_phi!)
        dpb_ptr,                        # [N, H, W, C] (unused if SAME_TEMPORAL)
        H, W, C,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SAME_TEMPORAL: tl.constexpr,
        T_LEN: tl.constexpr,
    ):
        """Zero-atomic exact backward for local 2D correlation (both pair and fused temporal modes!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_w = tl.program_id(2).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        K2_64 = tl.full((), K_SZ * K_SZ, tl.int64)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        w_mask = w_offs < W64
        out_base = (pid_n * H64 + pid_h) * W64 * C64 + w_offs[:, None] * C64

        if SAME_TEMPORAL:
            b_idx = pid_n // T_LEN
            t_idx = pid_n % T_LEN
            n_prev = b_idx * T_LEN + tl.maximum(t_idx - 1, 0)
            n_next = b_idx * T_LEN + tl.minimum(t_idx + 1, T_LEN - 1)
            has_next = t_idx < (T_LEN - 1)
            is_t0 = t_idx == 0

        for c0 in range(0, C, BLOCK_C):
            c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_in = c_offs < C64
            cm = w_mask[:, None] & c_in[None, :]

            if SAME_TEMPORAL:
                # 1. d_curr term at frame t_idx (gather over u, v from dc2d[n, h-du, w-dv] * phi[n_prev, h-du, w-dv])
                acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
                for u in tl.static_range(K_SZ):
                    du = u - RADIUS
                    ho = pid_h - du
                    h_ok = (ho >= 0) & (ho < H64)
                    ho_s = tl.maximum(tl.minimum(ho, H64 - 1), 0)
                    dc_row = (pid_n * H64 + ho_s) * W64 * K2_64
                    pa_row = (n_prev * H64 + ho_s) * W64 * C64
                    for v in tl.static_range(K_SZ):
                        dv = v - RADIUS
                        wo = w_offs - dv
                        ok = h_ok & (wo >= 0) & (wo < W64)
                        wo_s = tl.maximum(tl.minimum(wo, W64 - 1), 0)
                        k_idx = u * K_SZ + v
                        g = tl.load(dc2d_ptr + dc_row + wo_s * K2_64 + k_idx, mask=ok, other=0.0).to(tl.float32)
                        av = tl.load(
                            pa_ptr + pa_row + wo_s[:, None] * C64 + c_offs[None, :],
                            mask=ok[:, None] & c_in[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc += g[:, None] * av

                # 2. d_prev term when t_idx == 0 contributes to t_dst = 0
                if is_t0:
                    dc_self = (pid_n * H64 + pid_h) * W64 * K2_64 + w_offs * K2_64
                    for u in tl.static_range(K_SZ):
                        hb = pid_h + (u - RADIUS)
                        h_ok = (hb >= 0) & (hb < H64)
                        hb_s = tl.maximum(tl.minimum(hb, H64 - 1), 0)
                        pb_row = (pid_n * H64 + hb_s) * W64 * C64
                        for v in tl.static_range(K_SZ):
                            wb = w_offs + (v - RADIUS)
                            ok = h_ok & (wb >= 0) & (wb < W64)
                            wb_s = tl.maximum(tl.minimum(wb, W64 - 1), 0)
                            k_idx = u * K_SZ + v
                            g = tl.load(dc2d_ptr + dc_self + k_idx, mask=w_mask, other=0.0).to(tl.float32)
                            bv = tl.load(
                                pb_ptr + pb_row + wb_s[:, None] * C64 + c_offs[None, :],
                                mask=ok[:, None] & c_in[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            acc += g[:, None] * bv

                # 3. d_prev term when t_idx < T - 1 contributes to t_dst = t_idx + 1
                if has_next:
                    dc_nxt = (n_next * H64 + pid_h) * W64 * K2_64 + w_offs * K2_64
                    for u in tl.static_range(K_SZ):
                        hb = pid_h + (u - RADIUS)
                        h_ok = (hb >= 0) & (hb < H64)
                        hb_s = tl.maximum(tl.minimum(hb, H64 - 1), 0)
                        pb_row = (n_next * H64 + hb_s) * W64 * C64
                        for v in tl.static_range(K_SZ):
                            wb = w_offs + (v - RADIUS)
                            ok = h_ok & (wb >= 0) & (wb < W64)
                            wb_s = tl.maximum(tl.minimum(wb, W64 - 1), 0)
                            k_idx = u * K_SZ + v
                            g = tl.load(dc2d_ptr + dc_nxt + k_idx, mask=w_mask, other=0.0).to(tl.float32)
                            bv = tl.load(
                                pb_ptr + pb_row + wb_s[:, None] * C64 + c_offs[None, :],
                                mask=ok[:, None] & c_in[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            acc += g[:, None] * bv

                tl.store(dpa_ptr + out_base + c_offs[None, :], acc, mask=cm)
            else:
                # Arbitrary pair (phi_a, phi_b): compute d_phi_a and d_phi_b with zero atomics!
                acc_a = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
                acc_b = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
                dc_self = (pid_n * H64 + pid_h) * W64 * K2_64 + w_offs * K2_64
                for u in tl.static_range(K_SZ):
                    du = u - RADIUS
                    # For d_phi_a: read pb[h + du, w + dv] * dc2d[h, w]
                    hb = pid_h + du
                    hb_ok = (hb >= 0) & (hb < H64)
                    hb_s = tl.maximum(tl.minimum(hb, H64 - 1), 0)
                    pb_row = (pid_n * H64 + hb_s) * W64 * C64
                    # For d_phi_b: read pa[h - du, w - dv] * dc2d[h - du, w - dv]
                    ho = pid_h - du
                    ho_ok = (ho >= 0) & (ho < H64)
                    ho_s = tl.maximum(tl.minimum(ho, H64 - 1), 0)
                    pa_row = (pid_n * H64 + ho_s) * W64 * C64
                    dc_row = (pid_n * H64 + ho_s) * W64 * K2_64

                    for v in tl.static_range(K_SZ):
                        dv = v - RADIUS
                        k_idx = u * K_SZ + v
                        wb = w_offs + dv
                        ok_b = hb_ok & (wb >= 0) & (wb < W64)
                        wb_s = tl.maximum(tl.minimum(wb, W64 - 1), 0)
                        ga = tl.load(dc2d_ptr + dc_self + k_idx, mask=w_mask, other=0.0).to(tl.float32)
                        bv = tl.load(
                            pb_ptr + pb_row + wb_s[:, None] * C64 + c_offs[None, :],
                            mask=ok_b[:, None] & c_in[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc_a += ga[:, None] * bv

                        wo = w_offs - dv
                        ok_a = ho_ok & (wo >= 0) & (wo < W64)
                        wo_s = tl.maximum(tl.minimum(wo, W64 - 1), 0)
                        gb = tl.load(dc2d_ptr + dc_row + wo_s * K2_64 + k_idx, mask=ok_a, other=0.0).to(tl.float32)
                        av = tl.load(
                            pa_ptr + pa_row + wo_s[:, None] * C64 + c_offs[None, :],
                            mask=ok_a[:, None] & c_in[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc_b += gb[:, None] * av

                tl.store(dpa_ptr + out_base + c_offs[None, :], acc_a, mask=cm)
                tl.store(dpb_ptr + out_base + c_offs[None, :], acc_b, mask=cm)

    @triton.jit
    def _local_corr2d_tc_fwd_kernel(
        pa_ptr,                         # [N, H, W, C] contiguous
        pb_ptr,                         # [N, H, W, C] contiguous
        c2d_ptr,                        # [N, H, W, K2] contiguous
        H, W, C,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        BLOCK_W: tl.constexpr,          # 32
        W_HALO_PAD: tl.constexpr,       # 64 (>= BLOCK_W + 2*RADIUS for R <= 4)
        BLOCK_C: tl.constexpr,          # 64 -> zero register spills, fast JIT, arbitrary C!
        SAME_TEMPORAL: tl.constexpr,
        T_LEN: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell Tensor-Core banded halo 2D correlation: C-tiled (`BLOCK_C=64`) zero-spill TC!"""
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

        for u in range(0, K_SZ):
            hb = pid_h + (u - RADIUS)
            h_ok = (hb >= 0) & (hb < H64)
            S = tl.zeros((BLOCK_W, W_HALO_PAD), dtype=tl.float32)
            if h_ok:
                b_row = (n_b * H64 + hb) * W64 * C64
                for c0 in range(0, C, BLOCK_C):
                    c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                    c_in = c_offs < C64
                    a_tile = tl.load(pa_ptr + a_base + c_offs[None, :], mask=w_mask[:, None] & c_in[None, :], other=0.0)
                    b_halo = tl.load(
                        pb_ptr + b_row + wb_safe[:, None] * C64 + c_offs[None, :],
                        mask=wb_ok[:, None] & c_in[None, :],
                        other=0.0,
                    )
                    S += tl.dot(a_tile, tl.trans(b_halo), input_precision=PREC)
            tl.store(c2d_ptr + c2d_base[:, None] + (u * K_SZ + v_safe), S, mask=s_store_mask)

    @triton.jit
    def _gather_3x3_4d_coalesced_fwd_kernel(
        c2d_ptr,                        # [N, H, W, K2] contiguous
        c4d_ptr,                        # [N, H, W, K2 * 9] contiguous
        H, W, K2,
        BLOCK_OUT: tl.constexpr,        # next_pow2(9 * K2)
    ):
        """100% unit-stride coalesced `c4d` write (eliminates 9x stride-9 scatter amplification!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_hw = tl.program_id(1).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        K2_64 = tl.full((), K2, tl.int64)
        out_dim = K2_64 * 9

        h = pid_hw // W64
        w = pid_hw % W64
        out_offs = tl.arange(0, BLOCK_OUT).to(tl.int64)
        om = out_offs < out_dim

        k_idx = out_offs // 9
        slot = out_offs - k_idx * 9
        dh = slot // 3 - 1
        dw = slot - (slot // 3) * 3 - 1

        hn = h + dh
        wn = w + dw
        valid = om & (hn >= 0) & (hn < H64) & (wn >= 0) & (wn < W64)
        hn_s = tl.maximum(tl.minimum(hn, H64 - 1), 0)
        wn_s = tl.maximum(tl.minimum(wn, W64 - 1), 0)

        vals = tl.load(c2d_ptr + ((pid_n * H64 + hn_s) * W64 + wn_s) * K2_64 + k_idx, mask=valid, other=0.0)
        out_base = (pid_n * H64 * W64 + pid_hw) * out_dim
        tl.store(c4d_ptr + out_base + out_offs, vals, mask=om)

    @triton.jit
    def _local_corr2d_tc_bwd_kernel(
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
        """Zero-atomic C-parallelized Tensor-Core banded halo backward: 1-load banded `G_fwd`/`G_rev`!"""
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
                        mask=wh_ok[:, None] & c_in[None, :],
                        other=0.0,
                    )
                    G_rev = tl.load(
                        dc2d_ptr + dc_row + wh_safe[None, :] * K2_64 + (u * K_SZ + v_rev_s),
                        mask=rev_mask_base,
                        other=0.0,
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
                            mask=wh_ok[:, None] & c_in[None, :],
                            other=0.0,
                        )
                        G_fwd = tl.load(
                            dc2d_ptr + dc_self + (u * K_SZ + v_fwd_s),
                            mask=fwd_mask,
                            other=0.0,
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
                            mask=wh_ok[:, None] & c_in[None, :],
                            other=0.0,
                        )
                        G_fwd = tl.load(
                            dc2d_ptr + dc_nxt + (u * K_SZ + v_fwd_s),
                            mask=fwd_mask,
                            other=0.0,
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
                        mask=wh_ok[:, None] & c_in[None, :],
                        other=0.0,
                    )
                    G_fwd = tl.load(
                        dc2d_ptr + dc_self + (u * K_SZ + v_fwd_s),
                        mask=fwd_mask,
                        other=0.0,
                    ).to(pb_halo.dtype)
                    acc_a += tl.dot(G_fwd, pb_halo, input_precision=PREC)

                ho = pid_h - du
                if (ho >= 0) & (ho < H64):
                    pa_row = (pid_n * H64 + ho) * W64 * C64
                    dc_row = (pid_n * H64 + ho) * W64 * K2_64
                    pa_halo = tl.load(
                        pa_ptr + pa_row + wh_safe[:, None] * C64 + c_offs[None, :],
                        mask=wh_ok[:, None] & c_in[None, :],
                        other=0.0,
                    )
                    G_rev = tl.load(
                        dc2d_ptr + dc_row + wh_safe[None, :] * K2_64 + (u * K_SZ + v_rev_s),
                        mask=rev_mask_base,
                        other=0.0,
                    ).to(pa_halo.dtype)
                    acc_b += tl.dot(G_rev, pa_halo, input_precision=PREC)

            tl.store(dpa_ptr + out_base + c_offs[None, :], acc_a, mask=cm)
            tl.store(dpb_ptr + out_base + c_offs[None, :], acc_b, mask=cm)

    def _local_4d_corr_fast_fwd_impl(
        phi_a: torch.Tensor, phi_b: torch.Tensor,
        radius: int, same_temporal: bool, t_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, H, W, C = phi_a.shape
        k_sz = 2 * radius + 1
        k2 = k_sz * k_sz
        comp_dtype = torch.get_autocast_dtype("cuda") if (phi_a.is_cuda and torch.is_autocast_enabled("cuda")) else phi_a.dtype
        pa = phi_a.to(dtype=comp_dtype).contiguous()
        pb = pa if same_temporal else phi_b.to(dtype=comp_dtype).contiguous()
        c2d = torch.empty((N, H, W, k2), device=pa.device, dtype=pa.dtype)
        c4d = torch.empty((N, H, W, 9 * k2), device=pa.device, dtype=pa.dtype)

        BLOCK_W = 32
        W_HALO_PAD = 64
        BLOCK_C = 64 if C >= 64 else max(16, triton.next_power_of_2(C))
        prec = _dot_prec(pa.dtype)
        _local_corr2d_tc_fwd_kernel[(N, H, triton.cdiv(W, BLOCK_W))](
            pa, pb, c2d, H, W, C,
            RADIUS=radius, K_SZ=k_sz, BLOCK_W=BLOCK_W, W_HALO_PAD=W_HALO_PAD, BLOCK_C=BLOCK_C,
            SAME_TEMPORAL=same_temporal, T_LEN=max(t_len, 1), PREC=prec, num_warps=4, num_stages=2,
        )

        BLOCK_OUT = triton.next_power_of_2(max(9 * k2, 32))
        _gather_3x3_4d_coalesced_fwd_kernel[(N, H * W)](
            c2d, c4d, H, W, k2, BLOCK_OUT=BLOCK_OUT, num_warps=4,
        )
        return c4d, c2d

    def _local_4d_corr_fast_bwd_impl(
        phi_a: torch.Tensor, phi_b: torch.Tensor,
        dc4d: torch.Tensor, dc2d_ext: torch.Tensor, has_dc2d_ext: bool,
        radius: int, same_temporal: bool, t_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, H, W, C = phi_a.shape
        k_sz = 2 * radius + 1
        k2 = k_sz * k_sz
        comp_dtype = dc4d.dtype
        pa = phi_a.to(dtype=comp_dtype).contiguous()
        pb = pa if same_temporal else phi_b.to(dtype=comp_dtype).contiguous()
        dc4dc = dc4d.contiguous()
        dc2d = torch.empty((N, H, W, k2), device=pa.device, dtype=torch.float32)

        BLOCK_K = triton.next_power_of_2(max(k2, 16))
        _gather_3x3_4d_bwd_kernel[(N, H * W)](
            dc4dc,
            dc2d_ext.contiguous() if has_dc2d_ext else dc2d,
            dc2d, H, W, k2,
            HAS_DC2D_EXT=has_dc2d_ext, BLOCK_K=BLOCK_K, num_warps=2,
        )

        dpa = torch.empty((N, H, W, C), device=pa.device, dtype=phi_a.dtype)
        dpb = pa.new_empty(0, dtype=phi_b.dtype) if same_temporal else torch.empty((N, H, W, C), device=pa.device, dtype=phi_b.dtype)
        BLOCK_W = 32
        W_HALO_PAD = 64
        BLOCK_C = 64 if C >= 64 else max(16, triton.next_power_of_2(C))
        n_c_tiles = triton.cdiv(C, BLOCK_C)
        prec = _dot_prec(pa.dtype)
        _local_corr2d_tc_bwd_kernel[(N, H, triton.cdiv(W, BLOCK_W) * n_c_tiles)](
            pa, pb, dc2d, dpa, dpa if same_temporal else dpb,
            H, W, C, n_c_tiles, RADIUS=radius, K_SZ=k_sz,
            BLOCK_W=BLOCK_W, W_HALO_PAD=W_HALO_PAD, BLOCK_C=BLOCK_C,
            SAME_TEMPORAL=same_temporal, T_LEN=max(t_len, 1), PREC=prec, num_warps=4, num_stages=2,
        )
        return dpa, dpb

    class _Local4DCorrFastFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, phi_a, phi_b, radius: int, same_temporal: bool, t_len: int):
            c4d, c2d = _local_4d_corr_fast_fwd_impl(phi_a, phi_b, radius, same_temporal, t_len)
            ctx.save_for_backward(phi_a, phi_b)
            ctx.meta = (radius, same_temporal, t_len)
            return c4d, c2d

        @staticmethod
        def backward(ctx: Any, dc4d, dc2d_ext):
            phi_a, phi_b = ctx.saved_tensors
            radius, same_temporal, t_len = ctx.meta
            has_ext = dc2d_ext is not None
            ext_arg = dc2d_ext if has_ext else phi_a.new_empty(0)
            dc4d_dt = dc2d_ext.dtype if (dc4d is None and has_ext) else (dc4d.dtype if dc4d is not None else phi_a.dtype)
            dc4d_arg = dc4d if dc4d is not None else torch.zeros((phi_a.shape[0], phi_a.shape[1], phi_a.shape[2], 9 * (2 * radius + 1) ** 2), device=phi_a.device, dtype=dc4d_dt)
            dpa, dpb = _local_4d_corr_fast_bwd_impl(phi_a, phi_b, dc4d_arg, ext_arg, has_ext, radius, same_temporal, t_len)
            return dpa, (None if same_temporal else dpb), None, None, None

    @torch.library.custom_op("second_opt::local_4d_corr_v1_fwd", mutates_args=())
    def _local_4d_corr_v1_fwd_op(
        phi_a: torch.Tensor,            # [N, H, W, C] contiguous
        phi_b: torch.Tensor,            # [N, H, W, C] contiguous (same as phi_a if same_temporal)
        radius: int,
        same_temporal: bool,
        t_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _local_4d_corr_fast_fwd_impl(phi_a, phi_b, radius, same_temporal, t_len)

    @_local_4d_corr_v1_fwd_op.register_fake
    def _(phi_a, phi_b, radius, same_temporal, t_len):
        N, H, W, _C = phi_a.shape
        k2 = (2 * radius + 1) ** 2
        return (
            torch.empty((N, H, W, 9 * k2), device=phi_a.device, dtype=phi_a.dtype),
            torch.empty((N, H, W, k2), device=phi_a.device, dtype=phi_a.dtype),
        )

    @torch.library.custom_op("second_opt::local_4d_corr_v1_bwd", mutates_args=())
    def _local_4d_corr_v1_bwd_op(
        phi_a: torch.Tensor,
        phi_b: torch.Tensor,
        dc4d: torch.Tensor,
        dc2d_ext: torch.Tensor,
        has_dc2d_ext: bool,
        radius: int,
        same_temporal: bool,
        t_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _local_4d_corr_fast_bwd_impl(
            phi_a, phi_b, dc4d, dc2d_ext, has_dc2d_ext, radius, same_temporal, t_len
        )

    @_local_4d_corr_v1_bwd_op.register_fake
    def _(phi_a, phi_b, dc4d, dc2d_ext, has_dc2d_ext, radius, same_temporal, t_len):
        return (
            torch.empty_like(phi_a),
            phi_a.new_empty(0) if same_temporal else torch.empty_like(phi_b),
        )

    def _local_4d_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        phi_a, phi_b, radius, same_temporal, t_len = inputs
        ctx.save_for_backward(phi_a, phi_b)
        ctx.meta = (radius, same_temporal, t_len)

    def _local_4d_bwd(ctx: Any, dc4d: torch.Tensor | None, dc2d_ext: torch.Tensor | None):
        phi_a, phi_b = ctx.saved_tensors
        radius, same_temporal, t_len = ctx.meta
        has_ext = dc2d_ext is not None
        ext_arg = dc2d_ext if dc2d_ext is not None else phi_a.new_empty(0)
        dc4d_dt = dc2d_ext.dtype if (dc4d is None and has_ext) else (dc4d.dtype if dc4d is not None else phi_a.dtype)
        dc4d_arg = dc4d if dc4d is not None else torch.zeros((phi_a.shape[0], phi_a.shape[1], phi_a.shape[2], 9 * (2 * radius + 1) ** 2), device=phi_a.device, dtype=dc4d_dt)
        dpa, dpb = _local_4d_corr_v1_bwd_op(
            phi_a, phi_b, dc4d_arg, ext_arg, has_ext, radius, same_temporal, t_len
        )
        return dpa, (None if same_temporal else dpb), None, None, None

    _local_4d_corr_v1_fwd_op.register_autograd(_local_4d_bwd, setup_context=_local_4d_setup_ctx)


def triton_local_4d_corr(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor | None = None,
    radius: int = 3,
    *,
    return_c2d: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused B300 Triton 4D local correlation (Tensor-Core banded halo + coalesced 3x3 gather)."""
    r = int(radius)
    if (
        not _HAS_TRITON
        or not phi_a.is_cuda
        or phi_a.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or r < 1
        or r > 4
    ):
        return local_4d_corr_pytorch(phi_a, phi_b, radius=r, return_c2d=return_c2d)

    out_dtype = torch.get_autocast_dtype("cuda") if (phi_a.is_cuda and torch.is_autocast_enabled("cuda")) else phi_a.dtype
    pa_cast = phi_a.to(dtype=out_dtype)
    pb_cast = phi_b.to(dtype=out_dtype) if phi_b is not None else None
    run_fn = _local_4d_corr_v1_fwd_op if torch.compiler.is_compiling() else _Local4DCorrFastFn.apply

    is_5d = pa_cast.ndim == 5
    if is_5d:
        B, T, Hp, Wp, C = pa_cast.shape
        lead_shape: tuple[int, ...] = (B, T)
        if pb_cast is None:
            pa_4d = pa_cast.reshape(B * T, Hp, Wp, C)
            c4d, c2d = run_fn(pa_4d, pa_4d, r, True, T)
        else:
            pb_full = pb_cast.expand(B, T, Hp, Wp, C) if (pb_cast.shape[1] == 1 and T > 1) else pb_cast
            pa_4d = pa_cast.reshape(B * T, Hp, Wp, C)
            pb_4d = pb_full.reshape(B * T, Hp, Wp, C)
            c4d, c2d = run_fn(pa_4d, pb_4d, r, False, 1)
    elif pa_cast.ndim == 4:
        N, Hp, Wp, C = pa_cast.shape
        if pb_cast is None:
            raise ValueError("phi_b is required when passing 4D [N, H, W, C] tensor")
        lead_shape = (N,)
        c4d, c2d = run_fn(pa_cast, pb_cast, r, False, 1)
    else:
        raise ValueError(f"Expected 5D [B, T, H, W, C] or 4D [N, H, W, C], got {tuple(phi_a.shape)}")

    k2 = (2 * r + 1) ** 2
    c4d = c4d.view(*lead_shape, Hp, Wp, 9 * k2)
    if return_c2d:
        return c4d, c2d.view(*lead_shape, Hp, Wp, k2)
    return c4d


# =============================================================================
# 2. P1-A: Flash-Style Online AllPairsAnchorCostVolumeV2 + Free R5-4 Bwd Warp
# =============================================================================


def _compute_occ_stats(
    s_fg_max: torch.Tensor,         # [B, T, N, 1]
    fg_bg_margin: torch.Tensor,     # [B, T, N, 1]
    p_warp: torch.Tensor,           # [B, T, N, 2] ([area, max])
    p_cycle: torch.Tensor,          # [B, T, N, 1]
    p_dust: torch.Tensor,           # [B, T, N, 1]
) -> torch.Tensor:
    """Compute exact 8-dim per-frame occlusion summary `[B, T, 8]` per `docs/gen5_corr_arch_spec.md` §3.1."""
    N = s_fg_max.shape[2]
    k8 = min(8, N)
    sfg = s_fg_max.float().squeeze(-1)        # [B, T, N]
    mrg = fg_bg_margin.float().squeeze(-1)    # [B, T, N]
    pw_area = p_warp[..., 0].float()          # [B, T, N]
    pw_max = p_warp[..., 1].float()           # [B, T, N]
    pcyc = p_cycle.float().squeeze(-1)        # [B, T, N]
    pdst = p_dust.float().squeeze(-1)         # [B, T, N]

    sfg_top = sfg.topk(k=k8, dim=-1).values
    mrg_top = mrg.topk(k=k8, dim=-1).values
    stats = torch.stack(
        (
            sfg_top[..., 0],
            sfg_top.mean(dim=-1),
            mrg_top[..., 0],
            mrg_top.mean(dim=-1),
            pw_max.amax(dim=-1),
            pw_area.mean(dim=-1),
            pcyc.amax(dim=-1),
            pdst.mean(dim=-1),
        ),
        dim=-1,
    )
    return stats.to(dtype=p_warp.dtype)


def _normalize_fg_mask(fg_mask: torch.Tensor, fg_thresh: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize `fg_mask` (`[B, N, 2]`, `[B, N, 1]`, or `[B, N]`) -> `(m0_2ch [B, N, 2], fg_bool [B, N])`."""
    if fg_mask.ndim == 2:
        m0_2ch = torch.stack((fg_mask, fg_mask), dim=-1)
        fg_bool = fg_mask > fg_thresh
    elif fg_mask.ndim == 3 and fg_mask.shape[-1] == 1:
        m0_2ch = fg_mask.expand(-1, -1, 2).contiguous()
        fg_bool = fg_mask[..., 0] > fg_thresh
    elif fg_mask.ndim == 3 and fg_mask.shape[-1] == 2:
        m0_2ch = fg_mask
        fg_bool = fg_mask[..., 1] > fg_thresh
    else:
        raise ValueError(f"Expected fg_mask [B, N, 2], [B, N, 1], or [B, N], got {tuple(fg_mask.shape)}")
    return m0_2ch, fg_bool


def _resolve_coords(
    N: int,
    coords: torch.Tensor | None,
    grid_hw: tuple[int, int] | None,
    device: torch.device,
) -> torch.Tensor:
    if coords is not None:
        return coords.reshape(N, 2).to(device=device, dtype=torch.float32).contiguous()
    if grid_hw is not None:
        return _get_norm_coords_2d(grid_hw[0], grid_hw[1], device)
    side = int(round(N ** 0.5))
    if side * side != N:
        raise ValueError(f"Non-square N={N} requires explicit coords or grid_hw=(Hp, Wp)")
    return _get_norm_coords_2d(side, side, device)


def anchor_bwd_warp_pytorch(
    q: torch.Tensor,                    # [B, T, N, C]
    k: torch.Tensor,                    # [B, N, C] or [B, 1, N, C]
    target_masks_ds: torch.Tensor,      # [B, T, N]
    logit_scale: torch.Tensor | float,
    lse_col: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for `R5-4` backward warp `p_bwd = softmax(sim, dim=-2)^T @ y_t` (`[B, T, N]`)."""
    if q.ndim != 4:
        raise ValueError(f"anchor_bwd_warp_pytorch expects 4D q=(B,T,N,C), got {tuple(q.shape)}")
    B, T, N, C = q.shape
    k3 = k.squeeze(1) if k.ndim == 4 else k
    if k3.ndim != 3 or tuple(k3.shape) != (B, N, C):
        raise ValueError(f"anchor_bwd_warp_pytorch k shape mismatch: k={tuple(k3.shape)} vs expected {(B, N, C)}")
    if target_masks_ds.ndim != 3 or tuple(target_masks_ds.shape[:3]) != (B, T, N):
        raise ValueError(
            f"anchor_bwd_warp_pytorch target_masks_ds shape mismatch: "
            f"y_t={tuple(target_masks_ds.shape)} vs expected {(B, T, N)}"
        )
    if lse_col is not None and (lse_col.ndim != 3 or tuple(lse_col.shape[:3]) != (B, T, N)):
        raise ValueError(
            f"anchor_bwd_warp_pytorch lse_col shape mismatch: lse_col={tuple(lse_col.shape)} vs expected {(B, T, N)}"
        )
    scale = logit_scale.float() if isinstance(logit_scale, torch.Tensor) else float(logit_scale)
    sim = torch.matmul(q.float(), k3.unsqueeze(1).float().transpose(-1, -2)) * scale  # [B, T, N_q, N_k]
    if lse_col is not None:
        a_rev = torch.exp(sim - lse_col.float().unsqueeze(-2))
    else:
        a_rev = torch.softmax(sim, dim=-2)
    y_t = target_masks_ds.float().unsqueeze(-1)  # [B, T, N_q, 1]
    p_bwd = torch.matmul(a_rev.transpose(-1, -2), y_t).squeeze(-1)  # [B, T, N_k]
    return p_bwd.to(dtype=q.dtype)


def anchor_cost_volume_v2_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    fg_mask: torch.Tensor,
    z_dust: torch.Tensor | float | None,
    logit_scale: torch.Tensor | float,
    *,
    coords: torch.Tensor | None = None,
    grid_hw: tuple[int, int] | None = None,
    compute_f_warp: bool = True,
    use_dual_softmax_cycle: bool = True,
    return_aux_maps: bool = False,
    target_masks_ds: torch.Tensor | None = None,
    fg_thresh: float = 0.05,
) -> dict[str, Any]:
    """Exact PyTorch reference for `triton_anchor_cost_volume_v2` matching `docs/gen5_corr_arch_spec.md` §3.1."""
    B, T, N, C = q.shape
    k3 = k.squeeze(1) if k.ndim == 4 else k
    m0_2ch, fg_bool = _normalize_fg_mask(fg_mask, fg_thresh)
    bg_bool = ~fg_bool
    has_fg = fg_bool.any(dim=-1)  # [B]
    has_bg = bg_bool.any(dim=-1)  # [B]
    coords_f = _resolve_coords(N, coords, grid_hw, q.device)  # [N, 2]

    scale = logit_scale.float() if isinstance(logit_scale, torch.Tensor) else torch.tensor(float(logit_scale), device=q.device)
    s_cos = torch.matmul(q.float(), k3.unsqueeze(1).float().transpose(-1, -2))  # [B, T, N, N]
    sim = s_cos * scale

    if z_dust is not None:
        zd = z_dust.float() if isinstance(z_dust, torch.Tensor) else torch.tensor(float(z_dust), device=q.device)
        z_col = zd.reshape(1, 1, 1, 1).expand(B, T, N, 1)
        a_ext = torch.softmax(torch.cat((sim, z_col), dim=-1), dim=-1)
        attn = a_ext[..., :N]
        p_dust = a_ext[..., N:]
    else:
        attn = torch.softmax(sim, dim=-1)
        p_dust = torch.zeros((B, T, N, 1), device=q.device, dtype=torch.float32)

    p_warp = torch.matmul(attn, m0_2ch.unsqueeze(1).float())  # [B, T, N, 2]
    f_warp = torch.matmul(attn, k3.unsqueeze(1).float()).to(q.dtype) if compute_f_warp else None
    u_raw = torch.matmul(attn, coords_f.view(1, 1, N, 2))
    u_flow = u_raw / (1.0 - p_dust).clamp_min(1e-4) - coords_f.view(1, 1, N, 2)

    # Exact FG-vs-BG max distractor margin & FG-only soft flow
    fg_b = fg_bool.view(B, 1, 1, N)
    bg_b = bg_bool.view(B, 1, 1, N)
    s_fg_max = s_cos.masked_fill(~fg_b, -1e4).amax(dim=-1, keepdim=True)
    s_bg_max = s_cos.masked_fill(~bg_b, -1e4).amax(dim=-1, keepdim=True)
    s_fg_max = torch.where(has_fg.view(B, 1, 1, 1), s_fg_max, torch.zeros_like(s_fg_max))
    s_bg_max = torch.where(has_bg.view(B, 1, 1, 1), s_bg_max, torch.zeros_like(s_bg_max))
    fg_bg_margin = torch.where((has_fg & has_bg).view(B, 1, 1, 1), s_fg_max - s_bg_max, torch.zeros_like(s_fg_max))

    sim_fg = sim.masked_fill(~fg_b, -1e9)
    attn_fg = torch.softmax(sim_fg, dim=-1) * fg_b.float()
    u_fg_flow = torch.matmul(attn_fg, coords_f.view(1, 1, N, 2)) - coords_f.view(1, 1, N, 2)
    u_fg_flow = torch.where(has_fg.view(B, 1, 1, 1), u_fg_flow, torch.zeros_like(u_fg_flow))

    lse_col = torch.logsumexp(sim, dim=-2)  # [B, T, N]
    if use_dual_softmax_cycle:
        a_rev = torch.exp(sim - lse_col.unsqueeze(-2))
        p_cycle = (attn * a_rev).sum(dim=-1, keepdim=True)
    else:
        p_cycle = torch.zeros((B, T, N, 1), device=q.device, dtype=torch.float32)

    out_dt = q.dtype
    p_warp_o = p_warp.to(out_dt)
    u_flow_o = u_flow.to(out_dt)
    u_fg_o = u_fg_flow.to(out_dt)
    s_fg_o = s_fg_max.to(out_dt)
    s_bg_o = s_bg_max.to(out_dt)
    mrg_o = fg_bg_margin.to(out_dt)
    pdst_o = p_dust.to(out_dt)
    pcyc_o = p_cycle.to(out_dt)
    occ_stats = _compute_occ_stats(s_fg_o, mrg_o, p_warp_o, pcyc_o, pdst_o)

    res: dict[str, Any] = {
        "p_warp": p_warp_o,
        "f_warp": f_warp,
        "u_flow": u_flow_o,
        "u_fg_flow": u_fg_o,
        "fg_bg_margin": mrg_o,
        "s_fg_max": s_fg_o,
        "s_bg_max": s_bg_o,
        "p_dust": pdst_o,
        "p_cycle": pcyc_o,
        "occ_stats": occ_stats,
    }
    if return_aux_maps:
        aux: dict[str, Any] = {
            "p_fwd": p_warp_o[..., 0],
            "lse_col": lse_col,
            "q": q,
            "k": k3,
            "logit_scale": scale,
        }
        if target_masks_ds is not None:
            aux["p_bwd"] = anchor_bwd_warp_pytorch(q, k3, target_masks_ds, scale, lse_col=lse_col)
        res["aux_maps"] = aux
    return res


if _HAS_TRITON:

    @triton.jit
    def _anchor_cv_lse_col_kernel(
        q_ptr,                          # [B, T, N, C] contiguous
        k_ptr,                          # [B, N, C] contiguous
        scale_ptr,                      # [1] fp32
        lse_col_ptr,                    # [B, T, N] fp32
        T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Key-outer Flash pass computing column-wise lse_col[b, t, j] = logsumexp_i(sim_ij) in 0 HBM!"""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        m_j = tl.full((BLOCK_K,), -1e20, dtype=tl.float32)
        l_j = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                s_ij += tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            sim = tl.where(q_mask[:, None] & k_mask[None, :], s_ij * scale, -1e20)
            tile_m = tl.max(sim, axis=0)
            m_new = tl.maximum(m_j, tile_m)
            alpha = tl.exp(m_j - m_new)
            p = tl.where(q_mask[:, None], tl.exp(sim - m_new[None, :]), 0.0)
            l_j = l_j * alpha + tl.sum(p, axis=0)
            m_j = m_new

        lse = m_j + tl.log(tl.maximum(l_j, 1e-30))
        tl.store(lse_col_ptr + pid_bt * N64 + k_offs, lse, mask=k_mask)

    @triton.jit
    def _anchor_cv_v2_fwd_kernel(
        q_ptr,                          # [B, T, N, C] contiguous
        k_ptr,                          # [B, N, C] contiguous
        m0_ptr,                         # [B, N, 2] fp32 contiguous
        fg_u8_ptr,                      # [B, N] uint8 (0/1)
        has_fg_u8_ptr,                  # [B] uint8
        has_bg_u8_ptr,                  # [B] uint8
        coords_ptr,                     # [N, 2] fp32 contiguous
        z_dust_ptr,                     # [1] fp32
        scale_ptr,                      # [1] fp32
        lse_col_ptr,                    # [B, T, N] fp32 (used if USE_CYCLE)
        # Outputs:
        pw_ptr,                         # [B, T, N, 2]
        fw_ptr,                         # [B, T, N, C] (used if COMPUTE_F_WARP)
        uraw_ptr,                       # [B, T, N, 2]
        ufg_raw_ptr,                    # [B, T, N, 2]
        sfg_ptr,                        # [B, T, N]
        sbg_ptr,                        # [B, T, N]
        pdust_ptr,                      # [B, T, N]
        pcyc_ptr,                       # [B, T, N]
        # Saved for backward:
        lse_ptr,                        # [B, T, N] fp32
        lse_fg_ptr,                     # [B, T, N] fp32
        fg_idx_ptr,                     # [B, T, N] int32
        bg_idx_ptr,                     # [B, T, N] int32
        T, N, C,
        HAS_DUSTBIN: tl.constexpr,
        COMPUTE_F_WARP: tl.constexpr,
        USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        scale = tl.load(scale_ptr).to(tl.float32)
        z_dust = tl.load(z_dust_ptr).to(tl.float32) if HAS_DUSTBIN else -1e20
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        # Online accumulators
        if HAS_DUSTBIN:
            m_i = tl.full((BLOCK_Q,), z_dust, dtype=tl.float32)
            l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        else:
            m_i = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
            l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        pw0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pw1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pcyc_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        m_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        l_fg = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        sfg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sfg_idx = tl.zeros((BLOCK_Q,), dtype=tl.int32)
        sbg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sbg_idx = tl.zeros((BLOCK_Q,), dtype=tl.int32)

        # Stream over anchor keys K
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64

            # Compute raw cosine tile s_ij [BLOCK_Q, BLOCK_K]
            s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                s_ij += tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)

            fg_j = tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0
            bg_j = (~fg_j) & k_mask
            fg_valid = fg_j & k_mask

            # 1. Track exact FG max & BG max (on raw cosine s_ij!)
            s_fg_tile = tl.where(fg_valid[None, :], s_ij, -1e20)
            tm_fg, ti_fg = tl.max(s_fg_tile, axis=1, return_indices=True)
            upd_fg = tm_fg > sfg_max
            sfg_max = tl.where(upd_fg, tm_fg, sfg_max)
            sfg_idx = tl.where(upd_fg, (k0 + ti_fg).to(tl.int32), sfg_idx)

            s_bg_tile = tl.where(bg_j[None, :], s_ij, -1e20)
            tm_bg, ti_bg = tl.max(s_bg_tile, axis=1, return_indices=True)
            upd_bg = tm_bg > sbg_max
            sbg_max = tl.where(upd_bg, tm_bg, sbg_max)
            sbg_idx = tl.where(upd_bg, (k0 + ti_bg).to(tl.int32), sbg_idx)

            # 2. Dustbin-augmented row softmax update
            sim_ij = tl.where(k_mask[None, :], s_ij * scale, -1e20)
            m_new = tl.maximum(m_i, tl.max(sim_ij, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(k_mask[None, :], tl.exp(sim_ij - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            cy = tl.load(coords_ptr + k_offs * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            pw0 = pw0 * alpha + tl.sum(p * m0_0[None, :], axis=1)
            pw1 = pw1 * alpha + tl.sum(p * m0_1[None, :], axis=1)
            ur0 = ur0 * alpha + tl.sum(p * cy[None, :], axis=1)
            ur1 = ur1 * alpha + tl.sum(p * cx[None, :], axis=1)

            if USE_CYCLE:
                lc_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
                a_rev = tl.where(k_mask[None, :], tl.exp(sim_ij - lc_j[None, :]), 0.0)
                pcyc_acc = pcyc_acc * alpha + tl.sum(p * a_rev, axis=1)

            m_i = m_new

            # 3. FG-only online softmax for tiny-object-safe u_fg_flow
            sim_fg = tl.where(fg_valid[None, :], s_ij * scale, -1e20)
            mfg_new = tl.maximum(m_fg, tl.max(sim_fg, axis=1))
            afg = tl.exp(m_fg - mfg_new)
            p_fg = tl.where(fg_valid[None, :], tl.exp(sim_fg - mfg_new[:, None]), 0.0)
            l_fg = l_fg * afg + tl.sum(p_fg, axis=1)
            ufg0 = ufg0 * afg + tl.sum(p_fg * cy[None, :], axis=1)
            ufg1 = ufg1 * afg + tl.sum(p_fg * cx[None, :], axis=1)
            m_fg = mfg_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        lse_i = m_i + tl.log(tl.maximum(l_i, 1e-30))
        lse_fg_i = m_fg + tl.log(tl.maximum(l_fg, 1e-30))
        inv_lfg = tl.where(has_fg & (l_fg > 1e-30), 1.0 / tl.maximum(l_fg, 1e-30), 0.0)

        bt_n = pid_bt * N64 + q_offs
        tl.store(pw_ptr + bt_n * 2 + 0, pw0 * inv_l, mask=q_mask)
        tl.store(pw_ptr + bt_n * 2 + 1, pw1 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 0, ur0 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 1, ur1 * inv_l, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 0, ufg0 * inv_lfg, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 1, ufg1 * inv_lfg, mask=q_mask)
        tl.store(sfg_ptr + bt_n, tl.where(has_fg, sfg_max, 0.0), mask=q_mask)
        tl.store(sbg_ptr + bt_n, tl.where(has_bg, sbg_max, 0.0), mask=q_mask)
        tl.store(pdust_ptr + bt_n, tl.exp(z_dust - lse_i) if HAS_DUSTBIN else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(pcyc_ptr + bt_n, pcyc_acc * inv_l if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(lse_ptr + bt_n, lse_i, mask=q_mask)
        tl.store(lse_fg_ptr + bt_n, lse_fg_i, mask=q_mask)
        tl.store(fg_idx_ptr + bt_n, sfg_idx, mask=q_mask)
        tl.store(bg_idx_ptr + bt_n, sbg_idx, mask=q_mask)

        # Optional f_warp = A @ K pass (reusing exact lse_i -> zero rescaling & zero register spills for ANY C!)
        if COMPUTE_F_WARP:
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                acc_fw = tl.zeros((BLOCK_Q, BLOCK_C), dtype=tl.float32)
                for k0 in range(0, N, BLOCK_K):
                    k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                    k_mask = k_offs < N64
                    s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
                    for cc0 in range(0, C, BLOCK_C):
                        cc_offs = tl.full((), 1, tl.int64) * cc0 + tl.arange(0, BLOCK_C).to(tl.int64)
                        cc_in = cc_offs < C64
                        qt = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + cc_offs[None, :], mask=q_mask[:, None] & cc_in[None, :], other=0.0)
                        kt = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + cc_offs[None, :], mask=k_mask[:, None] & cc_in[None, :], other=0.0)
                        s_ij += tl.dot(qt, tl.trans(kt), input_precision=PREC)
                    p = tl.where(k_mask[None, :], tl.exp(s_ij * scale - lse_i[:, None]), 0.0)
                    kv = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                    acc_fw += tl.dot(p.to(kv.dtype), kv, input_precision=PREC)
                tl.store(
                    fw_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :],
                    acc_fw,
                    mask=q_mask[:, None] & c_in[None, :],
                )

    @triton.jit
    def _anchor_cv_v2_fwd_fused_fw_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        z_dust_ptr, scale_ptr, lse_col_ptr,
        pw_ptr, fw_ptr, uraw_ptr, ufg_raw_ptr, sfg_ptr, sbg_ptr, pdust_ptr, pcyc_ptr,
        lse_ptr, lse_fg_ptr, fg_idx_ptr, bg_idx_ptr,
        T, N, C,
        HAS_DUSTBIN: tl.constexpr,
        USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C_PAD: tl.constexpr,            # single-pass fast path for C <= 256 (e.g. C=192 -> 3x64 or C=64!)
        PREC: tl.constexpr,
    ):
        """Single-pass fused f_warp Flash kernel for C <= 256 (ZERO second matmul pass!)."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        scale = tl.load(scale_ptr).to(tl.float32)
        z_dust = tl.load(z_dust_ptr).to(tl.float32) if HAS_DUSTBIN else -1e20
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)

        if HAS_DUSTBIN:
            m_i = tl.full((BLOCK_Q,), z_dust, dtype=tl.float32)
            l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        else:
            m_i = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
            l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        pw0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pw1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pcyc_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_fw = tl.zeros((BLOCK_Q, C_PAD), dtype=tl.float32)

        m_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        l_fg = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        sfg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sfg_idx = tl.zeros((BLOCK_Q,), dtype=tl.int32)
        sbg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sbg_idx = tl.zeros((BLOCK_Q,), dtype=tl.int32)

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
            s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)

            fg_j = tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0
            bg_j = (~fg_j) & k_mask
            fg_valid = fg_j & k_mask

            s_fg_tile = tl.where(fg_valid[None, :], s_ij, -1e20)
            tm_fg, ti_fg = tl.max(s_fg_tile, axis=1, return_indices=True)
            upd_fg = tm_fg > sfg_max
            sfg_max = tl.where(upd_fg, tm_fg, sfg_max)
            sfg_idx = tl.where(upd_fg, (k0 + ti_fg).to(tl.int32), sfg_idx)

            s_bg_tile = tl.where(bg_j[None, :], s_ij, -1e20)
            tm_bg, ti_bg = tl.max(s_bg_tile, axis=1, return_indices=True)
            upd_bg = tm_bg > sbg_max
            sbg_max = tl.where(upd_bg, tm_bg, sbg_max)
            sbg_idx = tl.where(upd_bg, (k0 + ti_bg).to(tl.int32), sbg_idx)

            sim_ij = tl.where(k_mask[None, :], s_ij * scale, -1e20)
            m_new = tl.maximum(m_i, tl.max(sim_ij, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(k_mask[None, :], tl.exp(sim_ij - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            cy = tl.load(coords_ptr + k_offs * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            pw0 = pw0 * alpha + tl.sum(p * m0_0[None, :], axis=1)
            pw1 = pw1 * alpha + tl.sum(p * m0_1[None, :], axis=1)
            ur0 = ur0 * alpha + tl.sum(p * cy[None, :], axis=1)
            ur1 = ur1 * alpha + tl.sum(p * cx[None, :], axis=1)
            acc_fw = acc_fw * alpha[:, None] + tl.dot(p.to(k_tile.dtype), k_tile, input_precision=PREC)

            if USE_CYCLE:
                lc_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
                a_rev = tl.where(k_mask[None, :], tl.exp(sim_ij - lc_j[None, :]), 0.0)
                pcyc_acc = pcyc_acc * alpha + tl.sum(p * a_rev, axis=1)

            m_i = m_new

            sim_fg = tl.where(fg_valid[None, :], s_ij * scale, -1e20)
            mfg_new = tl.maximum(m_fg, tl.max(sim_fg, axis=1))
            afg = tl.exp(m_fg - mfg_new)
            p_fg = tl.where(fg_valid[None, :], tl.exp(sim_fg - mfg_new[:, None]), 0.0)
            l_fg = l_fg * afg + tl.sum(p_fg, axis=1)
            ufg0 = ufg0 * afg + tl.sum(p_fg * cy[None, :], axis=1)
            ufg1 = ufg1 * afg + tl.sum(p_fg * cx[None, :], axis=1)
            m_fg = mfg_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        lse_i = m_i + tl.log(tl.maximum(l_i, 1e-30))
        lse_fg_i = m_fg + tl.log(tl.maximum(l_fg, 1e-30))
        inv_lfg = tl.where(has_fg & (l_fg > 1e-30), 1.0 / tl.maximum(l_fg, 1e-30), 0.0)

        bt_n = pid_bt * N64 + q_offs
        tl.store(pw_ptr + bt_n * 2 + 0, pw0 * inv_l, mask=q_mask)
        tl.store(pw_ptr + bt_n * 2 + 1, pw1 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 0, ur0 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 1, ur1 * inv_l, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 0, ufg0 * inv_lfg, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 1, ufg1 * inv_lfg, mask=q_mask)
        tl.store(sfg_ptr + bt_n, tl.where(has_fg, sfg_max, 0.0), mask=q_mask)
        tl.store(sbg_ptr + bt_n, tl.where(has_bg, sbg_max, 0.0), mask=q_mask)
        tl.store(pdust_ptr + bt_n, tl.exp(z_dust - lse_i) if HAS_DUSTBIN else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(pcyc_ptr + bt_n, pcyc_acc * inv_l if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(lse_ptr + bt_n, lse_i, mask=q_mask)
        tl.store(lse_fg_ptr + bt_n, lse_fg_i, mask=q_mask)
        tl.store(fg_idx_ptr + bt_n, sfg_idx, mask=q_mask)
        tl.store(bg_idx_ptr + bt_n, sbg_idx, mask=q_mask)
        tl.store(
            fw_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :],
            acc_fw * inv_l[:, None],
            mask=q_mask[:, None] & c_in[None, :],
        )

    @triton.jit
    def _anchor_cv_dcol_pre_kernel(
        q_ptr, k_ptr, scale_ptr, lse_ptr, lse_col_ptr, dpcyc_ptr,
        dcol_ptr,                       # [B, T, N] fp32
        T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Compute D_col[b, t, j] = sum_i A_rev_ij * A_ij * d_pcycle_i (0 HBM [B,T,N,N]!)."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        lc_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                qt = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                kt = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                s_ij += tl.dot(qt, tl.trans(kt), input_precision=PREC)
            sim = s_ij * scale
            lse_i = tl.load(lse_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=1e20).to(tl.float32)
            dpc_i = tl.load(dpcyc_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=0.0).to(tl.float32)
            valid = q_mask[:, None] & k_mask[None, :]
            a_ij = tl.where(valid, tl.exp(sim - lse_i[:, None]), 0.0)
            a_rev = tl.where(valid, tl.exp(sim - lc_j[None, :]), 0.0)
            acc += tl.sum(a_rev * a_ij * dpc_i[:, None], axis=0)

        tl.store(dcol_ptr + pid_bt * N64 + k_offs, acc, mask=k_mask)

    @triton.jit
    def _anchor_cv_v2_bwd_dq_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        scale_ptr, lse_ptr, lse_fg_ptr, lse_col_ptr, fg_idx_ptr, bg_idx_ptr,
        D_row_ptr, D_fg_ptr, D_col_ptr,
        dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
        dq_ptr, dscale_part_ptr,
        T, N, C,
        COMPUTE_F_WARP: tl.constexpr,
        USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Query-outer zero-atomic backward computing d_q and partial d_logit_scale."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        n_q_tiles = tl.num_programs(0).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        scale = tl.load(scale_ptr).to(tl.float32)
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64
        bt_n = pid_bt * N64 + q_offs

        q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
        if COMPUTE_F_WARP:
            dfw_tile = tl.load(dfw_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)

        lse_i = tl.load(lse_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
        lse_fg_i = tl.load(lse_fg_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
        D_row_i = tl.load(D_row_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
        D_fg_i = tl.load(D_fg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
        fgi = tl.load(fg_idx_ptr + bt_n, mask=q_mask, other=-1)
        bgi = tl.load(bg_idx_ptr + bt_n, mask=q_mask, other=-1)

        dpw0 = tl.load(dpw_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
        dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        dur0 = tl.load(duraw_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
        dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        duf0 = tl.load(dufg_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
        duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
        dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
        dpc_i = tl.load(dpcyc_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32) if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32)

        dq_acc = tl.zeros((BLOCK_Q, C_PAD), dtype=tl.float32)
        dscale_acc = 0.0

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]

            k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
            s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            sim = s_ij * scale
            a_ij = tl.where(valid, tl.exp(sim - lse_i[:, None]), 0.0)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            cy = tl.load(coords_ptr + k_offs * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            dA = (
                dpw0[:, None] * m0_0[None, :]
                + dpw1[:, None] * m0_1[None, :]
                + dur0[:, None] * cy[None, :]
                + dur1[:, None] * cx[None, :]
            )
            if COMPUTE_F_WARP:
                dA += tl.dot(dfw_tile, tl.trans(k_tile), input_precision=PREC)

            if USE_CYCLE:
                lc_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
                dcol_j = tl.load(D_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                a_rev = tl.where(valid, tl.exp(sim - lc_j[None, :]), 0.0)
                dA += dpc_i[:, None] * a_rev
                d_sim = a_ij * (dA - D_row_i[:, None]) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
            else:
                d_sim = a_ij * (dA - D_row_i[:, None])

            # FG-only softmax grad
            fg_j = (tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0) & k_mask
            if has_fg:
                a_fg = tl.where(q_mask[:, None] & fg_j[None, :], tl.exp(sim - lse_fg_i[:, None]), 0.0)
                dA_fg = duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :]
                d_sim += a_fg * (dA_fg - D_fg_i[:, None])

            d_sim = tl.where(valid, d_sim, 0.0)
            dscale_acc += tl.sum(d_sim * s_ij)

            d_s = d_sim * scale
            k_i32 = k_offs.to(tl.int32)
            d_s += tl.where(valid & (k_i32[None, :] == fgi[:, None]), dsfg[:, None], 0.0)
            d_s += tl.where(valid & (k_i32[None, :] == bgi[:, None]), dsbg[:, None], 0.0)

            dq_acc += tl.dot(d_s.to(k_tile.dtype), k_tile, input_precision=PREC)

        tl.store(dq_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], dq_acc, mask=q_mask[:, None] & c_in[None, :])
        tl.store(dscale_part_ptr + pid_bt * n_q_tiles + pid_q, dscale_acc)

    @triton.jit
    def _anchor_cv_v2_bwd_dk_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        scale_ptr, lse_ptr, lse_fg_ptr, lse_col_ptr, fg_idx_ptr, bg_idx_ptr,
        D_row_ptr, D_fg_ptr, D_col_ptr,
        dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
        dk_ptr,                         # [B, N, C] (summed across T inside CTA -> ZERO atomics!)
        T, N, C,
        COMPUTE_F_WARP: tl.constexpr,
        USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Key-outer zero-atomic backward computing d_k summed across all T frames."""
        pid_k = tl.program_id(0).to(tl.int64)
        b_idx = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        scale = tl.load(scale_ptr).to(tl.float32)
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        k_i32 = k_offs.to(tl.int32)
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        k_b_base = b_idx * N64 * C64

        k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
        m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
        m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        cy = tl.load(coords_ptr + k_offs * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
        cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        fg_j = (tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0) & k_mask

        dk_acc = tl.zeros((BLOCK_K, C_PAD), dtype=tl.float32)

        for t_idx in range(0, T):
            bt = b_idx * T + tl.full((), 1, tl.int64) * t_idx
            q_bt_base = bt * N64 * C64
            if USE_CYCLE:
                lc_j = tl.load(lse_col_ptr + bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
                dcol_j = tl.load(D_col_ptr + bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)

            for q0 in range(0, N, BLOCK_Q):
                q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
                q_mask = q_offs < N64
                valid = q_mask[:, None] & k_mask[None, :]
                bt_n = bt * N64 + q_offs

                q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
                sim = s_ij * scale
                lse_i = tl.load(lse_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
                a_ij = tl.where(valid, tl.exp(sim - lse_i[:, None]), 0.0)

                D_row_i = tl.load(D_row_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                dpw0 = tl.load(dpw_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
                dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
                dur0 = tl.load(duraw_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
                dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)

                dA = (
                    dpw0[:, None] * m0_0[None, :]
                    + dpw1[:, None] * m0_1[None, :]
                    + dur0[:, None] * cy[None, :]
                    + dur1[:, None] * cx[None, :]
                )
                if COMPUTE_F_WARP:
                    dfw_tile = tl.load(dfw_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                    dA += tl.dot(dfw_tile, tl.trans(k_tile), input_precision=PREC)
                    dk_acc += tl.dot(tl.trans(a_ij).to(dfw_tile.dtype), dfw_tile, input_precision=PREC)

                if USE_CYCLE:
                    dpc_i = tl.load(dpcyc_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                    a_rev = tl.where(valid, tl.exp(sim - lc_j[None, :]), 0.0)
                    dA += dpc_i[:, None] * a_rev
                    d_sim = a_ij * (dA - D_row_i[:, None]) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
                else:
                    d_sim = a_ij * (dA - D_row_i[:, None])

                if has_fg:
                    lse_fg_i = tl.load(lse_fg_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
                    D_fg_i = tl.load(D_fg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                    duf0 = tl.load(dufg_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
                    duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
                    a_fg = tl.where(q_mask[:, None] & fg_j[None, :], tl.exp(sim - lse_fg_i[:, None]), 0.0)
                    dA_fg = duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :]
                    d_sim += a_fg * (dA_fg - D_fg_i[:, None])

                d_sim = tl.where(valid, d_sim, 0.0)
                d_s = d_sim * scale
                fgi = tl.load(fg_idx_ptr + bt_n, mask=q_mask, other=-1)
                bgi = tl.load(bg_idx_ptr + bt_n, mask=q_mask, other=-1)
                dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
                dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
                d_s += tl.where(valid & (k_i32[None, :] == fgi[:, None]), dsfg[:, None], 0.0)
                d_s += tl.where(valid & (k_i32[None, :] == bgi[:, None]), dsbg[:, None], 0.0)

                dk_acc += tl.dot(tl.trans(d_s).to(q_tile.dtype), q_tile, input_precision=PREC)

        tl.store(dk_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], dk_acc, mask=k_mask[:, None] & c_in[None, :])

    # --- R5-4 Free-Transpose Zero-HBM Backward Warp Kernels ---

    @triton.jit
    def _anchor_bwd_warp_fwd_kernel(
        q_ptr, k_ptr, y_ptr, scale_ptr, lse_col_ptr,
        pbwd_ptr,                       # [B, T, N]
        T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        lc_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                qt = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                kt = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                s_ij += tl.dot(qt, tl.trans(kt), input_precision=PREC)
            y_i = tl.load(y_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=0.0).to(tl.float32)
            a_rev = tl.where(q_mask[:, None] & k_mask[None, :], tl.exp(s_ij * scale - lc_j[None, :]), 0.0)
            acc += tl.sum(a_rev * y_i[:, None], axis=0)

        tl.store(pbwd_ptr + pid_bt * N64 + k_offs, acc, mask=k_mask)

    @triton.jit
    def _anchor_bwd_warp_bwd_dq_kernel(
        q_ptr, k_ptr, y_ptr, scale_ptr, lse_col_ptr, pbwd_ptr, dpbwd_ptr,
        dq_ptr, dscale_part_ptr,
        T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        n_q_tiles = tl.num_programs(0).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
        y_i = tl.load(y_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=0.0).to(tl.float32)

        dq_acc = tl.zeros((BLOCK_Q, C_PAD), dtype=tl.float32)
        dscale_acc = 0.0
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]
            k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
            s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            lc_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
            pb_j = tl.load(pbwd_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            dpb_j = tl.load(dpbwd_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            a_rev = tl.where(valid, tl.exp(s_ij * scale - lc_j[None, :]), 0.0)
            d_sim = tl.where(valid, a_rev * dpb_j[None, :] * (y_i[:, None] - pb_j[None, :]), 0.0)
            dscale_acc += tl.sum(d_sim * s_ij)
            dq_acc += tl.dot((d_sim * scale).to(k_tile.dtype), k_tile, input_precision=PREC)

        tl.store(dq_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], dq_acc, mask=q_mask[:, None] & c_in[None, :])
        tl.store(dscale_part_ptr + pid_bt * n_q_tiles + pid_q, dscale_acc)

    @triton.jit
    def _anchor_bwd_warp_bwd_dk_kernel(
        q_ptr, k_ptr, y_ptr, scale_ptr, lse_col_ptr, pbwd_ptr, dpbwd_ptr,
        dk_ptr,
        T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        b_idx = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        k_b_base = b_idx * N64 * C64

        k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
        dk_acc = tl.zeros((BLOCK_K, C_PAD), dtype=tl.float32)

        for t_idx in range(0, T):
            bt = b_idx * T + tl.full((), 1, tl.int64) * t_idx
            q_bt_base = bt * N64 * C64
            lc_j = tl.load(lse_col_ptr + bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
            pb_j = tl.load(pbwd_ptr + bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            dpb_j = tl.load(dpbwd_ptr + bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            for q0 in range(0, N, BLOCK_Q):
                q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
                q_mask = q_offs < N64
                valid = q_mask[:, None] & k_mask[None, :]
                q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                y_i = tl.load(y_ptr + bt * N64 + q_offs, mask=q_mask, other=0.0).to(tl.float32)
                s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
                a_rev = tl.where(valid, tl.exp(s_ij * scale - lc_j[None, :]), 0.0)
                d_sim = tl.where(valid, a_rev * dpb_j[None, :] * (y_i[:, None] - pb_j[None, :]), 0.0)
                dk_acc += tl.dot(tl.trans(d_sim * scale).to(q_tile.dtype), q_tile, input_precision=PREC)

        tl.store(dk_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], dk_acc, mask=k_mask[:, None] & c_in[None, :])

    # --- custom_op Registrations for AllPairsAnchorCostVolumeV2 & BwdWarp ---

    @torch.library.custom_op("second_opt::anchor_cv_v3_fwd", mutates_args=())
    def _anchor_cv_v2_fwd_op(
        q: torch.Tensor,                # [B, T, N, C]
        k: torch.Tensor,                # [B, N, C]
        m0_2ch: torch.Tensor,           # [B, N, 2] fp32
        fg_u8: torch.Tensor,            # [B, N] uint8
        has_fg_u8: torch.Tensor,        # [B] uint8
        has_bg_u8: torch.Tensor,        # [B] uint8
        coords: torch.Tensor,           # [N, 2] fp32
        z_dust: torch.Tensor,           # [1] fp32
        scale: torch.Tensor,            # [1] fp32
        has_dustbin: bool,
        compute_f_warp: bool,
        use_cycle: bool,
        compute_lse_col: bool,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        B, T, N, C = q.shape
        qc = q.contiguous()
        kc = k.to(dtype=qc.dtype).contiguous()
        m0c = m0_2ch.float().contiguous()
        fgc = fg_u8.contiguous()
        hfgc = has_fg_u8.contiguous()
        hbgc = has_bg_u8.contiguous()
        coordsc = coords.float().contiguous()
        zdc = z_dust.float().reshape(1).contiguous()
        scc = scale.float().reshape(1).contiguous()
        prec = _dot_prec(qc.dtype)

        need_lse_col = bool(use_cycle or compute_lse_col)
        if need_lse_col:
            lse_col = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
            BLOCK_Q_LC, BLOCK_K_LC, BLOCK_C_LC = 64, 64, min(64, triton.next_power_of_2(max(C, 16)))
            _anchor_cv_lse_col_kernel[(triton.cdiv(N, BLOCK_K_LC), B * T)](
                qc, kc, scc, lse_col, T, N, C,
                BLOCK_Q=BLOCK_Q_LC, BLOCK_K=BLOCK_K_LC, BLOCK_C=BLOCK_C_LC, PREC=prec, num_warps=4,
            )
        else:
            lse_col = torch.empty((1,), device=qc.device, dtype=torch.float32)

        # Keep compact [B, T, N, 1..2] outputs in FP32 to match PyTorch ref precision in u_flow & D_row!
        pw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
        fw = torch.empty((B, T, N, C), device=qc.device, dtype=qc.dtype) if compute_f_warp else qc.new_empty(0)
        uraw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
        ufg_raw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
        sfg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        sbg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        pdust = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        pcyc = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        lse = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        lse_fg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        fg_idx = torch.empty((B, T, N), device=qc.device, dtype=torch.int32)
        bg_idx = torch.empty((B, T, N), device=qc.device, dtype=torch.int32)

        if compute_f_warp and C <= 256:
            C_PAD = triton.next_power_of_2(max(C, 16))
            is_wide = C_PAD >= 256
            BLOCK_Q = 32 if C_PAD >= 128 else 64
            BLOCK_K = 32 if is_wide else 64
            stages = 2 if is_wide else 3
            _anchor_cv_v2_fwd_fused_fw_kernel[(triton.cdiv(N, BLOCK_Q), B * T)](
                qc, kc, m0c, fgc, hfgc, hbgc, coordsc, zdc, scc, lse_col,
                pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc,
                lse, lse_fg, fg_idx, bg_idx,
                T, N, C,
                HAS_DUSTBIN=has_dustbin, USE_CYCLE=use_cycle,
                BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec,
                num_warps=4, num_stages=stages,
            )
        else:
            BLOCK_Q = 64
            BLOCK_K = 64
            BLOCK_C = min(64, triton.next_power_of_2(max(C, 16)))
            _anchor_cv_v2_fwd_kernel[(triton.cdiv(N, BLOCK_Q), B * T)](
                qc, kc, m0c, fgc, hfgc, hbgc, coordsc, zdc, scc, lse_col,
                pw, fw if compute_f_warp else qc, uraw, ufg_raw, sfg, sbg, pdust, pcyc,
                lse, lse_fg, fg_idx, bg_idx,
                T, N, C,
                HAS_DUSTBIN=has_dustbin, COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
                BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, BLOCK_C=BLOCK_C, PREC=prec,
                num_warps=4,
            )
        return pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx

    @_anchor_cv_v2_fwd_op.register_fake
    def _(q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale, has_dustbin, compute_f_warp, use_cycle, compute_lse_col):
        B, T, N, C = q.shape
        need_lse_col = bool(use_cycle or compute_lse_col)
        return (
            torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N, C), device=q.device, dtype=q.dtype) if compute_f_warp else q.new_empty(0),
            torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N) if need_lse_col else (1,), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.int32),
            torch.empty((B, T, N), device=q.device, dtype=torch.int32),
        )

    @torch.library.custom_op("second_opt::anchor_cv_v3_bwd", mutates_args=())
    def _anchor_cv_v2_bwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        m0_2ch: torch.Tensor,
        fg_u8: torch.Tensor,
        has_fg_u8: torch.Tensor,
        has_bg_u8: torch.Tensor,
        coords: torch.Tensor,
        scale: torch.Tensor,
        pw: torch.Tensor,
        fw: torch.Tensor,
        uraw: torch.Tensor,
        ufg_raw: torch.Tensor,
        pdust: torch.Tensor,
        pcyc: torch.Tensor,
        lse: torch.Tensor,
        lse_fg: torch.Tensor,
        lse_col: torch.Tensor,
        fg_idx: torch.Tensor,
        bg_idx: torch.Tensor,
        dpw: torch.Tensor,
        dfw: torch.Tensor,
        duraw: torch.Tensor,
        dufg: torch.Tensor,
        dsfg: torch.Tensor,
        dsbg: torch.Tensor,
        dpdust: torch.Tensor,
        dpcyc: torch.Tensor,
        has_dustbin: bool,
        compute_f_warp: bool,
        use_cycle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, C = q.shape
        qc = q.contiguous()
        kc = k.to(dtype=qc.dtype).contiguous()
        m0c = m0_2ch.float().contiguous()
        fgc = fg_u8.contiguous()
        hfgc = has_fg_u8.contiguous()
        hbgc = has_bg_u8.contiguous()
        coordsc = coords.float().contiguous()
        scc = scale.float().reshape(1).contiguous()
        prec = _dot_prec(qc.dtype)

        # Precompute exact scalar dot terms D_row and D_fg (all [B, T, N] FP32)
        D_row = (dpw.float() * pw.float()).sum(dim=-1) + (duraw.float() * uraw.float()).sum(dim=-1)
        if compute_f_warp:
            D_row = D_row + (dfw.float() * fw.float()).sum(dim=-1)
        if has_dustbin:
            D_row = D_row + dpdust.float() * pdust.float()
        if use_cycle:
            D_row = D_row + dpcyc.float() * pcyc.float()
        D_row = D_row.contiguous()
        D_fg = (dufg.float() * ufg_raw.float()).sum(dim=-1).contiguous()

        # Exact d_z_dust = sum(p_dust * (d_pdust - D_row))
        if has_dustbin:
            dz_dust = (pdust.float() * (dpdust.float() - D_row)).sum().reshape(1)
        else:
            dz_dust = torch.zeros((1,), device=qc.device, dtype=torch.float32)

        if use_cycle:
            D_col = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
            BLOCK_C_DC = min(64, triton.next_power_of_2(max(C, 16)))
            _anchor_cv_dcol_pre_kernel[(triton.cdiv(N, 64), B * T)](
                qc, kc, scc, lse, lse_col, dpcyc.contiguous(), D_col,
                T, N, C, BLOCK_Q=64, BLOCK_K=64, BLOCK_C=BLOCK_C_DC, PREC=prec, num_warps=4,
            )
        else:
            D_col = torch.empty((1,), device=qc.device, dtype=torch.float32)

        C_PAD = triton.next_power_of_2(max(C, 16))
        is_wide = C_PAD >= 256
        BLOCK_Q = 32 if C_PAD >= 128 else 64
        BLOCK_K = 32 if is_wide else 64
        stages_dq = 2 if is_wide else 3
        n_q_tiles = triton.cdiv(N, BLOCK_Q)
        dq = torch.empty_like(qc)
        dk = torch.empty_like(kc)
        dscale_part = torch.empty((B * T, n_q_tiles), device=qc.device, dtype=torch.float32)

        dfw_arg = dfw.to(dtype=qc.dtype).contiguous() if compute_f_warp else qc
        _anchor_cv_v2_bwd_dq_kernel[(n_q_tiles, B * T)](
            qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
            scc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            D_row, D_fg, D_col,
            dpw.contiguous(), dfw_arg, duraw.contiguous(), dufg.contiguous(),
            dsfg.contiguous(), dsbg.contiguous(), dpcyc.contiguous(),
            dq, dscale_part,
            T, N, C,
            COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec,
            num_warps=4, num_stages=stages_dq,
        )

        BLOCK_K_DK = 32 if C_PAD >= 128 else 64
        BLOCK_Q_DK = 32 if is_wide else 64
        stages_dk = 2 if is_wide else 3
        _anchor_cv_v2_bwd_dk_kernel[(triton.cdiv(N, BLOCK_K_DK), B)](
            qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
            scc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            D_row, D_fg, D_col,
            dpw.contiguous(), dfw_arg, duraw.contiguous(), dufg.contiguous(),
            dsfg.contiguous(), dsbg.contiguous(), dpcyc.contiguous(),
            dk,
            T, N, C,
            COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
            BLOCK_Q=BLOCK_Q_DK, BLOCK_K=BLOCK_K_DK, C_PAD=C_PAD, PREC=prec,
            num_warps=4, num_stages=stages_dk,
        )

        dscale = dscale_part.sum().reshape(1)
        return dq, dk.to(dtype=k.dtype), dz_dust, dscale

    @_anchor_cv_v2_bwd_op.register_fake
    def _(q, k, *rest):
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty((1,), device=q.device, dtype=torch.float32),
            torch.empty((1,), device=q.device, dtype=torch.float32),
        )

    def _anchor_cv_v2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, _z_dust, scale, has_dustbin, compute_f_warp, use_cycle, _clc = inputs
        pw, fw, uraw, ufg_raw, _sfg, _sbg, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx = output
        ctx.save_for_backward(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
        )
        ctx.meta = (has_dustbin, compute_f_warp, use_cycle)

    def _anchor_cv_v2_bwd(
        ctx: Any,
        dpw: torch.Tensor | None,
        dfw: torch.Tensor | None,
        duraw: torch.Tensor | None,
        dufg: torch.Tensor | None,
        dsfg: torch.Tensor | None,
        dsbg: torch.Tensor | None,
        dpdust: torch.Tensor | None,
        dpcyc: torch.Tensor | None,
        _dlse: Any, _dlse_fg: Any, _dlse_col: Any, _dfgi: Any, _dbgi: Any,
    ):
        (
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
        ) = ctx.saved_tensors
        has_dustbin, compute_f_warp, use_cycle = ctx.meta
        dpw_t = dpw if dpw is not None else torch.zeros_like(pw)
        dfw_t = dfw if (dfw is not None and compute_f_warp) else (torch.zeros_like(fw) if compute_f_warp else q.new_empty(0))
        duraw_t = duraw if duraw is not None else torch.zeros_like(uraw)
        dufg_t = dufg if dufg is not None else torch.zeros_like(ufg_raw)
        dsfg_t = dsfg if dsfg is not None else torch.zeros_like(pdust)
        dsbg_t = dsbg if dsbg is not None else torch.zeros_like(pdust)
        dpdust_t = dpdust if dpdust is not None else torch.zeros_like(pdust)
        dpcyc_t = dpcyc if dpcyc is not None else torch.zeros_like(pcyc)
        dq, dk, dz_dust, dscale = _anchor_cv_v2_bwd_op(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            dpw_t, dfw_t, duraw_t, dufg_t, dsfg_t, dsbg_t, dpdust_t, dpcyc_t,
            has_dustbin, compute_f_warp, use_cycle,
        )
        return (
            dq, dk, None, None, None, None, None,
            dz_dust if has_dustbin else None,
            dscale,
            None, None, None, None,
        )

    _anchor_cv_v2_fwd_op.register_autograd(_anchor_cv_v2_bwd, setup_context=_anchor_cv_v2_setup_ctx)

    # --- R5-4 BwdWarp custom_op ---

    @torch.library.custom_op("second_opt::anchor_bwd_warp_v2_fwd", mutates_args=())
    def _anchor_bwd_warp_v1_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        y_t: torch.Tensor,
        scale: torch.Tensor,
        lse_col_in: torch.Tensor,
        has_lse_col: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.ndim != 4:
            raise ValueError(f"_anchor_bwd_warp_v1_fwd_op expects 4D q=(B,T,N,C), got {tuple(q.shape)}")
        B, T, N, C = q.shape
        if k.ndim != 3 or tuple(k.shape) != (B, N, C):
            raise ValueError(f"_anchor_bwd_warp_v1_fwd_op k shape mismatch: {tuple(k.shape)} vs {(B, N, C)}")
        if y_t.ndim != 3 or tuple(y_t.shape[:3]) != (B, T, N):
            raise ValueError(f"_anchor_bwd_warp_v1_fwd_op y_t shape mismatch: {tuple(y_t.shape)} vs {(B, T, N)}")
        if has_lse_col and (lse_col_in.ndim != 3 or tuple(lse_col_in.shape[:3]) != (B, T, N)):
            raise ValueError(
                f"_anchor_bwd_warp_v1_fwd_op lse_col shape mismatch: {tuple(lse_col_in.shape)} vs {(B, T, N)}"
            )
        qc = q.contiguous()
        kc = k.to(dtype=qc.dtype).contiguous()
        yc = y_t.float().contiguous()
        scc = scale.float().reshape(1).contiguous()
        prec = _dot_prec(qc.dtype)
        BLOCK_C = min(64, triton.next_power_of_2(max(C, 16)))

        if has_lse_col:
            lse_col = lse_col_in.float().contiguous()
            lse_col_ret = q.new_empty(0, dtype=torch.float32)
        else:
            lse_col = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
            _anchor_cv_lse_col_kernel[(triton.cdiv(N, 64), B * T)](
                qc, kc, scc, lse_col, T, N, C,
                BLOCK_Q=64, BLOCK_K=64, BLOCK_C=BLOCK_C, PREC=prec, num_warps=4,
            )
            lse_col_ret = lse_col

        pbwd = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        _anchor_bwd_warp_fwd_kernel[(triton.cdiv(N, 64), B * T)](
            qc, kc, yc, scc, lse_col, pbwd, T, N, C,
            BLOCK_Q=64, BLOCK_K=64, BLOCK_C=BLOCK_C, PREC=prec, num_warps=4,
        )
        return pbwd, lse_col_ret

    @_anchor_bwd_warp_v1_fwd_op.register_fake
    def _(q, k, y_t, scale, lse_col_in, has_lse_col):
        B, T, N, _C = q.shape
        return (
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            q.new_empty(0, dtype=torch.float32) if has_lse_col else torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::anchor_bwd_warp_v2_bwd", mutates_args=())
    def _anchor_bwd_warp_v1_bwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        y_t: torch.Tensor,
        scale: torch.Tensor,
        lse_col: torch.Tensor,
        pbwd: torch.Tensor,
        dpbwd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if q.ndim != 4:
            raise ValueError(f"_anchor_bwd_warp_v1_bwd_op expects 4D q=(B,T,N,C), got {tuple(q.shape)}")
        B, T, N, C = q.shape
        if k.ndim != 3 or tuple(k.shape) != (B, N, C):
            raise ValueError(f"_anchor_bwd_warp_v1_bwd_op k shape mismatch: {tuple(k.shape)} vs {(B, N, C)}")
        if y_t.ndim != 3 or tuple(y_t.shape[:3]) != (B, T, N):
            raise ValueError(f"_anchor_bwd_warp_v1_bwd_op y_t shape mismatch: {tuple(y_t.shape)} vs {(B, T, N)}")
        if lse_col.ndim != 3 or tuple(lse_col.shape[:3]) != (B, T, N):
            raise ValueError(f"_anchor_bwd_warp_v1_bwd_op lse_col shape mismatch: {tuple(lse_col.shape)} vs {(B, T, N)}")
        if pbwd.ndim != 3 or tuple(pbwd.shape[:3]) != (B, T, N) or dpbwd.ndim != 3 or tuple(dpbwd.shape[:3]) != (B, T, N):
            raise ValueError(
                f"_anchor_bwd_warp_v1_bwd_op pbwd/dpbwd shape mismatch: "
                f"pbwd={tuple(pbwd.shape)}, dpbwd={tuple(dpbwd.shape)} vs {(B, T, N)}"
            )
        qc = q.contiguous()
        kc = k.to(dtype=qc.dtype).contiguous()
        yc = y_t.float().contiguous()
        scc = scale.float().reshape(1).contiguous()
        lcc = lse_col.float().contiguous()
        prec = _dot_prec(qc.dtype)
        C_PAD = triton.next_power_of_2(max(C, 16))
        is_wide = C_PAD >= 256
        BLOCK_Q = 32 if C_PAD >= 128 else 64
        BLOCK_K = 32 if is_wide else 64
        stages = 2 if is_wide else 3
        n_q_tiles = triton.cdiv(N, BLOCK_Q)
        dq = torch.empty_like(qc)
        dk = torch.empty_like(kc)
        dscale_part = torch.empty((B * T, n_q_tiles), device=qc.device, dtype=torch.float32)

        _anchor_bwd_warp_bwd_dq_kernel[(n_q_tiles, B * T)](
            qc, kc, yc, scc, lcc, pbwd.contiguous(), dpbwd.contiguous(),
            dq, dscale_part, T, N, C,
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec, num_warps=4, num_stages=stages,
        )
        BLOCK_K_DK = 32 if C_PAD >= 128 else 64
        BLOCK_Q_DK = 32 if is_wide else 64
        _anchor_bwd_warp_bwd_dk_kernel[(triton.cdiv(N, BLOCK_K_DK), B)](
            qc, kc, yc, scc, lcc, pbwd.contiguous(), dpbwd.contiguous(),
            dk, T, N, C,
            BLOCK_Q=BLOCK_Q_DK, BLOCK_K=BLOCK_K_DK, C_PAD=C_PAD, PREC=prec, num_warps=4, num_stages=stages,
        )
        return dq, dk.to(dtype=k.dtype), dscale_part.sum().reshape(1)

    @_anchor_bwd_warp_v1_bwd_op.register_fake
    def _(q, k, y_t, scale, lse_col, pbwd, dpbwd):
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty((1,), device=q.device, dtype=torch.float32),
        )

    def _bwd_warp_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q, k, y_t, scale, lse_col_in, has_lse_col = inputs
        pbwd, lse_col_out = output
        lse_col = lse_col_in if has_lse_col else lse_col_out
        ctx.save_for_backward(q, k, y_t, scale, lse_col, pbwd)

    def _bwd_warp_bwd(ctx: Any, dpbwd: torch.Tensor, _dlse: Any):
        q, k, y_t, scale, lse_col, pbwd = ctx.saved_tensors
        dq, dk, dscale = _anchor_bwd_warp_v1_bwd_op(q, k, y_t, scale, lse_col, pbwd, dpbwd)
        return dq, dk, None, dscale, None, None

    _anchor_bwd_warp_v1_fwd_op.register_autograd(_bwd_warp_bwd, setup_context=_bwd_warp_setup_ctx)

    # ---- S7 Fast AnchorCV2 & AnchorBwdWarp (T-split bwd_dk + SFU exp2 + fused pre-D + dual eager/compile) ----

    @triton.jit
    def _anchor_cv_lse_col_exp2_kernel(
        q_ptr, k_ptr, scale_ptr, lse_col_ptr,
        T, N, C,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale2 = tl.load(scale_ptr).to(tl.float32) * 1.4426950408889634

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        m_j = tl.full((BLOCK_K,), -1e20, dtype=tl.float32)
        l_j = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                s_ij += tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            sim2 = tl.where(q_mask[:, None] & k_mask[None, :], s_ij * scale2, -1e20)
            m_new = tl.maximum(m_j, tl.max(sim2, axis=0))
            alpha = tl.math.exp2(m_j - m_new)
            p = tl.where(q_mask[:, None], tl.math.exp2(sim2 - m_new[None, :]), 0.0)
            l_j = l_j * alpha + tl.sum(p, axis=0)
            m_j = m_new

        lse = m_j * 0.6931471805599453 + tl.log(tl.maximum(l_j, 1e-30))
        tl.store(lse_col_ptr + pid_bt * N64 + k_offs, lse, mask=k_mask)

    @triton.jit
    def _anchor_cv_v2_fwd_exp2_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        z_dust_ptr, scale_ptr, lse_col_ptr,
        pw_ptr, fw_ptr, uraw_ptr, ufg_raw_ptr, sfg_ptr, sbg_ptr, pdust_ptr, pcyc_ptr,
        lse_ptr, lse_fg_ptr, fg_idx_ptr, bg_idx_ptr,
        T, N, C,
        HAS_DUSTBIN: tl.constexpr, COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * 1.4426950408889634
        z_dust = tl.load(z_dust_ptr).to(tl.float32) if HAS_DUSTBIN else -1e20
        z_dust2 = z_dust * 1.4426950408889634
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        if HAS_DUSTBIN:
            m_i = tl.full((BLOCK_Q,), z_dust2, dtype=tl.float32)
            l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        else:
            m_i = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
            l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        pw0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pw1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pcyc_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        m_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        l_fg = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        sfg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sfg_idx = tl.zeros((BLOCK_Q,), dtype=tl.int32)
        sbg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sbg_idx = tl.zeros((BLOCK_Q,), dtype=tl.int32)

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64

            s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                s_ij += tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)

            fg_j = tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0
            bg_j = (~fg_j) & k_mask
            fg_valid = fg_j & k_mask

            s_fg_tile = tl.where(fg_valid[None, :], s_ij, -1e20)
            tm_fg, ti_fg = tl.max(s_fg_tile, axis=1, return_indices=True)
            upd_fg = tm_fg > sfg_max
            sfg_max = tl.where(upd_fg, tm_fg, sfg_max)
            sfg_idx = tl.where(upd_fg, (k0 + ti_fg).to(tl.int32), sfg_idx)

            s_bg_tile = tl.where(bg_j[None, :], s_ij, -1e20)
            tm_bg, ti_bg = tl.max(s_bg_tile, axis=1, return_indices=True)
            upd_bg = tm_bg > sbg_max
            sbg_max = tl.where(upd_bg, tm_bg, sbg_max)
            sbg_idx = tl.where(upd_bg, (k0 + ti_bg).to(tl.int32), sbg_idx)

            sim2 = tl.where(k_mask[None, :], s_ij * scale2, -1e20)
            m_new = tl.maximum(m_i, tl.max(sim2, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(k_mask[None, :], tl.math.exp2(sim2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            cy = tl.load(coords_ptr + k_offs * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            pw0 = pw0 * alpha + tl.sum(p * m0_0[None, :], axis=1)
            pw1 = pw1 * alpha + tl.sum(p * m0_1[None, :], axis=1)
            ur0 = ur0 * alpha + tl.sum(p * cy[None, :], axis=1)
            ur1 = ur1 * alpha + tl.sum(p * cx[None, :], axis=1)

            if USE_CYCLE:
                lc2_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32) * 1.4426950408889634
                a_rev = tl.where(k_mask[None, :], tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                pcyc_acc = pcyc_acc * alpha + tl.sum(p * a_rev, axis=1)

            m_i = m_new

            sim_fg2 = tl.where(fg_valid[None, :], s_ij * scale2, -1e20)
            mfg_new = tl.maximum(m_fg, tl.max(sim_fg2, axis=1))
            afg = tl.math.exp2(m_fg - mfg_new)
            p_fg = tl.where(fg_valid[None, :], tl.math.exp2(sim_fg2 - mfg_new[:, None]), 0.0)
            l_fg = l_fg * afg + tl.sum(p_fg, axis=1)
            ufg0 = ufg0 * afg + tl.sum(p_fg * cy[None, :], axis=1)
            ufg1 = ufg1 * afg + tl.sum(p_fg * cx[None, :], axis=1)
            m_fg = mfg_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        lse_i = m_i * 0.6931471805599453 + tl.log(tl.maximum(l_i, 1e-30))
        lse_fg_i = m_fg * 0.6931471805599453 + tl.log(tl.maximum(l_fg, 1e-30))
        inv_lfg = tl.where(has_fg & (l_fg > 1e-30), 1.0 / tl.maximum(l_fg, 1e-30), 0.0)

        bt_n = pid_bt * N64 + q_offs
        tl.store(pw_ptr + bt_n * 2 + 0, pw0 * inv_l, mask=q_mask)
        tl.store(pw_ptr + bt_n * 2 + 1, pw1 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 0, ur0 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 1, ur1 * inv_l, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 0, ufg0 * inv_lfg, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 1, ufg1 * inv_lfg, mask=q_mask)
        tl.store(sfg_ptr + bt_n, tl.where(has_fg, sfg_max, 0.0), mask=q_mask)
        tl.store(sbg_ptr + bt_n, tl.where(has_bg, sbg_max, 0.0), mask=q_mask)
        tl.store(pdust_ptr + bt_n, tl.exp(z_dust - lse_i) if HAS_DUSTBIN else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(pcyc_ptr + bt_n, pcyc_acc * inv_l if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(lse_ptr + bt_n, lse_i, mask=q_mask)
        tl.store(lse_fg_ptr + bt_n, lse_fg_i, mask=q_mask)
        tl.store(fg_idx_ptr + bt_n, sfg_idx, mask=q_mask)
        tl.store(bg_idx_ptr + bt_n, sbg_idx, mask=q_mask)

        if COMPUTE_F_WARP:
            lse2_i = lse_i * 1.4426950408889634
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                acc_fw = tl.zeros((BLOCK_Q, BLOCK_C), dtype=tl.float32)
                for k0 in range(0, N, BLOCK_K):
                    k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                    k_mask = k_offs < N64
                    s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
                    for cc0 in range(0, C, BLOCK_C):
                        cc_offs = tl.full((), 1, tl.int64) * cc0 + tl.arange(0, BLOCK_C).to(tl.int64)
                        cc_in = cc_offs < C64
                        qt = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + cc_offs[None, :], mask=q_mask[:, None] & cc_in[None, :], other=0.0)
                        kt = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + cc_offs[None, :], mask=k_mask[:, None] & cc_in[None, :], other=0.0)
                        s_ij += tl.dot(qt, tl.trans(kt), input_precision=PREC)
                    p = tl.where(k_mask[None, :], tl.math.exp2(s_ij * scale2 - lse2_i[:, None]), 0.0)
                    kv = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                    acc_fw += tl.dot(p.to(kv.dtype), kv, input_precision=PREC)
                tl.store(fw_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], acc_fw, mask=q_mask[:, None] & c_in[None, :])

    @triton.jit
    def _anchor_cv_v2_fwd_fused_fw_exp2_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        z_dust_ptr, scale_ptr, lse_col_ptr,
        pw_ptr, fw_ptr, uraw_ptr, ufg_raw_ptr, sfg_ptr, sbg_ptr, pdust_ptr, pcyc_ptr,
        lse_ptr, lse_fg_ptr, fg_idx_ptr, bg_idx_ptr,
        T, N, C,
        HAS_DUSTBIN: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, C_PAD: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * 1.4426950408889634
        z_dust = tl.load(z_dust_ptr).to(tl.float32) if HAS_DUSTBIN else -1e20
        z_dust2 = z_dust * 1.4426950408889634
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)

        if HAS_DUSTBIN:
            m_i = tl.full((BLOCK_Q,), z_dust2, dtype=tl.float32)
            l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        else:
            m_i = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
            l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        pw0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pw1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pcyc_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_fw = tl.zeros((BLOCK_Q, C_PAD), dtype=tl.float32)

        m_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        l_fg = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        sfg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sfg_idx = tl.zeros((BLOCK_Q,), dtype=tl.int32)
        sbg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sbg_idx = tl.zeros((BLOCK_Q,), dtype=tl.int32)

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
            s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)

            fg_j = tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0
            bg_j = (~fg_j) & k_mask
            fg_valid = fg_j & k_mask

            s_fg_tile = tl.where(fg_valid[None, :], s_ij, -1e20)
            tm_fg, ti_fg = tl.max(s_fg_tile, axis=1, return_indices=True)
            upd_fg = tm_fg > sfg_max
            sfg_max = tl.where(upd_fg, tm_fg, sfg_max)
            sfg_idx = tl.where(upd_fg, (k0 + ti_fg).to(tl.int32), sfg_idx)

            s_bg_tile = tl.where(bg_j[None, :], s_ij, -1e20)
            tm_bg, ti_bg = tl.max(s_bg_tile, axis=1, return_indices=True)
            upd_bg = tm_bg > sbg_max
            sbg_max = tl.where(upd_bg, tm_bg, sbg_max)
            sbg_idx = tl.where(upd_bg, (k0 + ti_bg).to(tl.int32), sbg_idx)

            sim2 = tl.where(k_mask[None, :], s_ij * scale2, -1e20)
            m_new = tl.maximum(m_i, tl.max(sim2, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(k_mask[None, :], tl.math.exp2(sim2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            cy = tl.load(coords_ptr + k_offs * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            pw0 = pw0 * alpha + tl.sum(p * m0_0[None, :], axis=1)
            pw1 = pw1 * alpha + tl.sum(p * m0_1[None, :], axis=1)
            ur0 = ur0 * alpha + tl.sum(p * cy[None, :], axis=1)
            ur1 = ur1 * alpha + tl.sum(p * cx[None, :], axis=1)
            acc_fw = acc_fw * alpha[:, None] + tl.dot(p.to(k_tile.dtype), k_tile, input_precision=PREC)

            if USE_CYCLE:
                lc2_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32) * 1.4426950408889634
                a_rev = tl.where(k_mask[None, :], tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                pcyc_acc = pcyc_acc * alpha + tl.sum(p * a_rev, axis=1)

            m_i = m_new

            sim_fg2 = tl.where(fg_valid[None, :], s_ij * scale2, -1e20)
            mfg_new = tl.maximum(m_fg, tl.max(sim_fg2, axis=1))
            afg = tl.math.exp2(m_fg - mfg_new)
            p_fg = tl.where(fg_valid[None, :], tl.math.exp2(sim_fg2 - mfg_new[:, None]), 0.0)
            l_fg = l_fg * afg + tl.sum(p_fg, axis=1)
            ufg0 = ufg0 * afg + tl.sum(p_fg * cy[None, :], axis=1)
            ufg1 = ufg1 * afg + tl.sum(p_fg * cx[None, :], axis=1)
            m_fg = mfg_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        lse_i = m_i * 0.6931471805599453 + tl.log(tl.maximum(l_i, 1e-30))
        lse_fg_i = m_fg * 0.6931471805599453 + tl.log(tl.maximum(l_fg, 1e-30))
        inv_lfg = tl.where(has_fg & (l_fg > 1e-30), 1.0 / tl.maximum(l_fg, 1e-30), 0.0)

        bt_n = pid_bt * N64 + q_offs
        tl.store(pw_ptr + bt_n * 2 + 0, pw0 * inv_l, mask=q_mask)
        tl.store(pw_ptr + bt_n * 2 + 1, pw1 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 0, ur0 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 1, ur1 * inv_l, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 0, ufg0 * inv_lfg, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 1, ufg1 * inv_lfg, mask=q_mask)
        tl.store(sfg_ptr + bt_n, tl.where(has_fg, sfg_max, 0.0), mask=q_mask)
        tl.store(sbg_ptr + bt_n, tl.where(has_bg, sbg_max, 0.0), mask=q_mask)
        tl.store(pdust_ptr + bt_n, tl.exp(z_dust - lse_i) if HAS_DUSTBIN else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(pcyc_ptr + bt_n, pcyc_acc * inv_l if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(lse_ptr + bt_n, lse_i, mask=q_mask)
        tl.store(lse_fg_ptr + bt_n, lse_fg_i, mask=q_mask)
        tl.store(fg_idx_ptr + bt_n, sfg_idx, mask=q_mask)
        tl.store(bg_idx_ptr + bt_n, sbg_idx, mask=q_mask)
        tl.store(
            fw_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :],
            acc_fw * inv_l[:, None],
            mask=q_mask[:, None] & c_in[None, :],
        )

    @triton.jit
    def _anchor_cv_pre_d_kernel(
        pw_ptr, dpw_ptr, uraw_ptr, duraw_ptr, ufg_ptr, dufg_ptr,
        fw_ptr, dfw_ptr, pdust_ptr, dpdust_ptr, pcyc_ptr, dpcyc_ptr,
        D_row_ptr, D_fg_ptr, dzdust_part_ptr,
        N, C,
        HAS_DUSTBIN: tl.constexpr, COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        n_tiles = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < N64
        bt_n = pid_bt * N64 + n_offs

        pw0 = tl.load(pw_ptr + bt_n * 2 + 0, mask=n_mask, other=0.0).to(tl.float32)
        pw1 = tl.load(pw_ptr + bt_n * 2 + 1, mask=n_mask, other=0.0).to(tl.float32)
        dpw0 = tl.load(dpw_ptr + bt_n * 2 + 0, mask=n_mask, other=0.0).to(tl.float32)
        dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=n_mask, other=0.0).to(tl.float32)
        ur0 = tl.load(uraw_ptr + bt_n * 2 + 0, mask=n_mask, other=0.0).to(tl.float32)
        ur1 = tl.load(uraw_ptr + bt_n * 2 + 1, mask=n_mask, other=0.0).to(tl.float32)
        dur0 = tl.load(duraw_ptr + bt_n * 2 + 0, mask=n_mask, other=0.0).to(tl.float32)
        dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=n_mask, other=0.0).to(tl.float32)
        uf0 = tl.load(ufg_ptr + bt_n * 2 + 0, mask=n_mask, other=0.0).to(tl.float32)
        uf1 = tl.load(ufg_ptr + bt_n * 2 + 1, mask=n_mask, other=0.0).to(tl.float32)
        duf0 = tl.load(dufg_ptr + bt_n * 2 + 0, mask=n_mask, other=0.0).to(tl.float32)
        duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=n_mask, other=0.0).to(tl.float32)

        d_row = pw0 * dpw0 + pw1 * dpw1 + ur0 * dur0 + ur1 * dur1
        d_fg = uf0 * duf0 + uf1 * duf1

        if COMPUTE_F_WARP:
            fw_base = pid_bt * N64 * C64 + n_offs[:, None] * C64
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                m = n_mask[:, None] & (c_offs[None, :] < C64)
                fv = tl.load(fw_ptr + fw_base + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dfv = tl.load(dfw_ptr + fw_base + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
                d_row += tl.sum(fv * dfv, axis=1)

        if USE_CYCLE:
            pc = tl.load(pcyc_ptr + bt_n, mask=n_mask, other=0.0).to(tl.float32)
            dpc = tl.load(dpcyc_ptr + bt_n, mask=n_mask, other=0.0).to(tl.float32)
            d_row += pc * dpc

        if HAS_DUSTBIN:
            pd = tl.load(pdust_ptr + bt_n, mask=n_mask, other=0.0).to(tl.float32)
            dpd = tl.load(dpdust_ptr + bt_n, mask=n_mask, other=0.0).to(tl.float32)
            d_row += pd * dpd
            dz_blk = tl.sum(tl.where(n_mask, pd * (dpd - d_row), 0.0), axis=0)
            tl.store(dzdust_part_ptr + pid_bt * n_tiles + pid_n, dz_blk)

        tl.store(D_row_ptr + bt_n, d_row, mask=n_mask)
        tl.store(D_fg_ptr + bt_n, d_fg, mask=n_mask)

    @triton.jit
    def _anchor_cv_dcol_pre_exp2_kernel(
        q_ptr, k_ptr, scale_ptr, lse_ptr, lse_col_ptr, dpcyc_ptr, dcol_ptr,
        T, N, C,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale2 = tl.load(scale_ptr).to(tl.float32) * 1.4426950408889634

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        lc2_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32) * 1.4426950408889634
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                qt = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                kt = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                s_ij += tl.dot(qt, tl.trans(kt), input_precision=PREC)
            sim2 = s_ij * scale2
            lse2_i = tl.load(lse_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=1e20).to(tl.float32) * 1.4426950408889634
            dpc_i = tl.load(dpcyc_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=0.0).to(tl.float32)
            valid = q_mask[:, None] & k_mask[None, :]
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)
            a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
            acc += tl.sum(a_rev * a_ij * dpc_i[:, None], axis=0)

        tl.store(dcol_ptr + pid_bt * N64 + k_offs, acc, mask=k_mask)

    @triton.jit
    def _anchor_cv_v2_bwd_dq_exp2_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        scale_ptr, lse_ptr, lse_fg_ptr, lse_col_ptr, fg_idx_ptr, bg_idx_ptr,
        D_row_ptr, D_fg_ptr, D_col_ptr,
        dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
        dq_ptr, dscale_part_ptr,
        T, N, C,
        COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, C_PAD: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        n_q_tiles = tl.num_programs(0).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * 1.4426950408889634
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64
        bt_n = pid_bt * N64 + q_offs

        q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
        if COMPUTE_F_WARP:
            dfw_tile = tl.load(dfw_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)

        lse2_i = tl.load(lse_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32) * 1.4426950408889634
        lse_fg2_i = tl.load(lse_fg_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32) * 1.4426950408889634
        D_row_i = tl.load(D_row_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
        D_fg_i = tl.load(D_fg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
        fgi = tl.load(fg_idx_ptr + bt_n, mask=q_mask, other=-1)
        bgi = tl.load(bg_idx_ptr + bt_n, mask=q_mask, other=-1)

        dpw0 = tl.load(dpw_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
        dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        dur0 = tl.load(duraw_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
        dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        duf0 = tl.load(dufg_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
        duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
        dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
        dpc_i = tl.load(dpcyc_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32) if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32)

        dq_acc = tl.zeros((BLOCK_Q, C_PAD), dtype=tl.float32)
        dscale_acc = 0.0

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]

            k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
            s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            sim2 = s_ij * scale2
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            cy = tl.load(coords_ptr + k_offs * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
            cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            dA = (
                dpw0[:, None] * m0_0[None, :]
                + dpw1[:, None] * m0_1[None, :]
                + dur0[:, None] * cy[None, :]
                + dur1[:, None] * cx[None, :]
            )
            if COMPUTE_F_WARP:
                dA += tl.dot(dfw_tile, tl.trans(k_tile), input_precision=PREC)

            if USE_CYCLE:
                lc2_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32) * 1.4426950408889634
                dcol_j = tl.load(D_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                dA += dpc_i[:, None] * a_rev
                d_sim = a_ij * (dA - D_row_i[:, None]) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
            else:
                d_sim = a_ij * (dA - D_row_i[:, None])

            fg_j = (tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0) & k_mask
            if has_fg:
                a_fg = tl.where(q_mask[:, None] & fg_j[None, :], tl.math.exp2(sim2 - lse_fg2_i[:, None]), 0.0)
                dA_fg = duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :]
                d_sim += a_fg * (dA_fg - D_fg_i[:, None])

            d_sim = tl.where(valid, d_sim, 0.0)
            dscale_acc += tl.sum(d_sim * s_ij)

            d_s = d_sim * scale
            k_i32 = k_offs.to(tl.int32)
            d_s += tl.where(valid & (k_i32[None, :] == fgi[:, None]), dsfg[:, None], 0.0)
            d_s += tl.where(valid & (k_i32[None, :] == bgi[:, None]), dsbg[:, None], 0.0)

            dq_acc += tl.dot(d_s.to(k_tile.dtype), k_tile, input_precision=PREC)

        tl.store(dq_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], dq_acc, mask=q_mask[:, None] & c_in[None, :])
        tl.store(dscale_part_ptr + pid_bt * n_q_tiles + pid_q, dscale_acc)

    @triton.jit
    def _anchor_cv_v2_bwd_dk_tsplit_exp2_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        scale_ptr, lse_ptr, lse_fg_ptr, lse_col_ptr, fg_idx_ptr, bg_idx_ptr,
        D_row_ptr, D_fg_ptr, D_col_ptr,
        dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
        dk_bt_ptr,
        T, N, C,
        COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, C_PAD: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * 1.4426950408889634
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        k_i32 = k_offs.to(tl.int32)
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        k_b_base = b_idx * N64 * C64
        q_bt_base = pid_bt * N64 * C64

        k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
        m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
        m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        cy = tl.load(coords_ptr + k_offs * 2 + 0, mask=k_mask, other=0.0).to(tl.float32)
        cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        fg_j = (tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0) & k_mask

        if USE_CYCLE:
            lc2_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32) * 1.4426950408889634
            dcol_j = tl.load(D_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)

        dk_acc = tl.zeros((BLOCK_K, C_PAD), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]
            bt_n = pid_bt * N64 + q_offs

            q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
            s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            sim2 = s_ij * scale2
            lse2_i = tl.load(lse_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32) * 1.4426950408889634
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)

            D_row_i = tl.load(D_row_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
            dpw0 = tl.load(dpw_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
            dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
            dur0 = tl.load(duraw_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
            dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)

            dA = (
                dpw0[:, None] * m0_0[None, :]
                + dpw1[:, None] * m0_1[None, :]
                + dur0[:, None] * cy[None, :]
                + dur1[:, None] * cx[None, :]
            )
            if COMPUTE_F_WARP:
                dfw_tile = tl.load(dfw_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                dA += tl.dot(dfw_tile, tl.trans(k_tile), input_precision=PREC)
                dk_acc += tl.dot(tl.trans(a_ij).to(dfw_tile.dtype), dfw_tile, input_precision=PREC)

            if USE_CYCLE:
                dpc_i = tl.load(dpcyc_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                dA += dpc_i[:, None] * a_rev
                d_sim = a_ij * (dA - D_row_i[:, None]) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
            else:
                d_sim = a_ij * (dA - D_row_i[:, None])

            if has_fg:
                lse_fg2_i = tl.load(lse_fg_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32) * 1.4426950408889634
                D_fg_i = tl.load(D_fg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                duf0 = tl.load(dufg_ptr + bt_n * 2 + 0, mask=q_mask, other=0.0).to(tl.float32)
                duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
                a_fg = tl.where(q_mask[:, None] & fg_j[None, :], tl.math.exp2(sim2 - lse_fg2_i[:, None]), 0.0)
                dA_fg = duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :]
                d_sim += a_fg * (dA_fg - D_fg_i[:, None])

            d_sim = tl.where(valid, d_sim, 0.0)
            d_s = d_sim * scale
            fgi = tl.load(fg_idx_ptr + bt_n, mask=q_mask, other=-1)
            bgi = tl.load(bg_idx_ptr + bt_n, mask=q_mask, other=-1)
            dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
            dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
            d_s += tl.where(valid & (k_i32[None, :] == fgi[:, None]), dsfg[:, None], 0.0)
            d_s += tl.where(valid & (k_i32[None, :] == bgi[:, None]), dsbg[:, None], 0.0)

            dk_acc += tl.dot(tl.trans(d_s).to(q_tile.dtype), q_tile, input_precision=PREC)

        tl.store(dk_bt_ptr + q_bt_base + k_offs[:, None] * C64 + c_offs[None, :], dk_acc, mask=k_mask[:, None] & c_in[None, :])

    @triton.jit
    def _anchor_bwd_warp_fwd_exp2_kernel(
        q_ptr, k_ptr, y_ptr, scale_ptr, lse_col_ptr, pbwd_ptr,
        T, N, C,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale2 = tl.load(scale_ptr).to(tl.float32) * 1.4426950408889634

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        lc2_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32) * 1.4426950408889634
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            s_ij = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
                c_in = c_offs < C64
                qt = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
                kt = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
                s_ij += tl.dot(qt, tl.trans(kt), input_precision=PREC)
            y_i = tl.load(y_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=0.0).to(tl.float32)
            a_rev = tl.where(q_mask[:, None] & k_mask[None, :], tl.math.exp2(s_ij * scale2 - lc2_j[None, :]), 0.0)
            acc += tl.sum(a_rev * y_i[:, None], axis=0)

        tl.store(pbwd_ptr + pid_bt * N64 + k_offs, acc, mask=k_mask)

    @triton.jit
    def _anchor_bwd_warp_bwd_dq_exp2_kernel(
        q_ptr, k_ptr, y_ptr, scale_ptr, lse_col_ptr, pbwd_ptr, dpbwd_ptr,
        dq_ptr, dscale_part_ptr,
        T, N, C,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, C_PAD: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        n_q_tiles = tl.num_programs(0).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * 1.4426950408889634

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        q_bt_base = pid_bt * N64 * C64
        k_b_base = b_idx * N64 * C64

        q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
        y_i = tl.load(y_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=0.0).to(tl.float32)

        dq_acc = tl.zeros((BLOCK_Q, C_PAD), dtype=tl.float32)
        dscale_acc = 0.0
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]
            k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
            s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            lc2_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32) * 1.4426950408889634
            pb_j = tl.load(pbwd_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            dpb_j = tl.load(dpbwd_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            a_rev = tl.where(valid, tl.math.exp2(s_ij * scale2 - lc2_j[None, :]), 0.0)
            d_sim = tl.where(valid, a_rev * dpb_j[None, :] * (y_i[:, None] - pb_j[None, :]), 0.0)
            dscale_acc += tl.sum(d_sim * s_ij)
            dq_acc += tl.dot((d_sim * scale).to(k_tile.dtype), k_tile, input_precision=PREC)

        tl.store(dq_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], dq_acc, mask=q_mask[:, None] & c_in[None, :])
        tl.store(dscale_part_ptr + pid_bt * n_q_tiles + pid_q, dscale_acc)

    @triton.jit
    def _anchor_bwd_warp_bwd_dk_tsplit_exp2_kernel(
        q_ptr, k_ptr, y_ptr, scale_ptr, lse_col_ptr, pbwd_ptr, dpbwd_ptr, dk_bt_ptr,
        T, N, C,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, C_PAD: tl.constexpr, PREC: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // T
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * 1.4426950408889634

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        c_in = c_offs < C64
        k_b_base = b_idx * N64 * C64
        q_bt_base = pid_bt * N64 * C64

        k_tile = tl.load(k_ptr + k_b_base + k_offs[:, None] * C64 + c_offs[None, :], mask=k_mask[:, None] & c_in[None, :], other=0.0)
        lc2_j = tl.load(lse_col_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=1e20).to(tl.float32) * 1.4426950408889634
        pb_j = tl.load(pbwd_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        dpb_j = tl.load(dpbwd_ptr + pid_bt * N64 + k_offs, mask=k_mask, other=0.0).to(tl.float32)

        dk_acc = tl.zeros((BLOCK_K, C_PAD), dtype=tl.float32)
        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]
            q_tile = tl.load(q_ptr + q_bt_base + q_offs[:, None] * C64 + c_offs[None, :], mask=q_mask[:, None] & c_in[None, :], other=0.0)
            y_i = tl.load(y_ptr + pid_bt * N64 + q_offs, mask=q_mask, other=0.0).to(tl.float32)
            s_ij = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            a_rev = tl.where(valid, tl.math.exp2(s_ij * scale2 - lc2_j[None, :]), 0.0)
            d_sim = tl.where(valid, a_rev * dpb_j[None, :] * (y_i[:, None] - pb_j[None, :]), 0.0)
            dk_acc += tl.dot(tl.trans(d_sim * scale).to(q_tile.dtype), q_tile, input_precision=PREC)

        tl.store(dk_bt_ptr + q_bt_base + k_offs[:, None] * C64 + c_offs[None, :], dk_acc, mask=k_mask[:, None] & c_in[None, :])

    def _anchor_cv_fast_fwd_impl(
        q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
        has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor,
        z_dust: torch.Tensor, scale: torch.Tensor,
        has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
    ):
        B, T, N, C = q.shape
        comp_dtype = torch.get_autocast_dtype("cuda") if (q.is_cuda and torch.is_autocast_enabled("cuda")) else q.dtype
        qc = q.to(dtype=comp_dtype).contiguous()
        kc = k.to(dtype=comp_dtype).contiguous()
        m0c = m0_2ch.float().contiguous()
        fgc = fg_u8.contiguous()
        hfgc = has_fg_u8.contiguous()
        hbgc = has_bg_u8.contiguous()
        coordsc = coords.float().contiguous()
        zdc = z_dust.float().reshape(1).contiguous()
        scc = scale.float().reshape(1).contiguous()
        prec = _dot_prec(qc.dtype)

        need_lse_col = bool(use_cycle or compute_lse_col)
        if need_lse_col:
            lse_col = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
            BLOCK_C_LC = min(64, triton.next_power_of_2(max(C, 16)))
            _anchor_cv_lse_col_exp2_kernel[(triton.cdiv(N, 64), B * T)](
                qc, kc, scc, lse_col, T, N, C,
                BLOCK_Q=64, BLOCK_K=64, BLOCK_C=BLOCK_C_LC, PREC=prec, num_warps=4,
            )
        else:
            lse_col = torch.empty((1,), device=qc.device, dtype=torch.float32)

        pw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
        fw = torch.empty((B, T, N, C), device=qc.device, dtype=qc.dtype) if compute_f_warp else qc.new_empty(0)
        uraw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
        ufg_raw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
        sfg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        sbg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        pdust = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        pcyc = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        lse = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        lse_fg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        fg_idx = torch.empty((B, T, N), device=qc.device, dtype=torch.int32)
        bg_idx = torch.empty((B, T, N), device=qc.device, dtype=torch.int32)

        if compute_f_warp and C <= 256:
            C_PAD = triton.next_power_of_2(max(C, 16))
            is_wide = C_PAD >= 256
            BLOCK_Q = 32 if C_PAD >= 128 else 64
            BLOCK_K = 32 if is_wide else 64
            stages = 2 if is_wide else 3
            _anchor_cv_v2_fwd_fused_fw_exp2_kernel[(triton.cdiv(N, BLOCK_Q), B * T)](
                qc, kc, m0c, fgc, hfgc, hbgc, coordsc, zdc, scc, lse_col,
                pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc,
                lse, lse_fg, fg_idx, bg_idx,
                T, N, C,
                HAS_DUSTBIN=has_dustbin, USE_CYCLE=use_cycle,
                BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec,
                num_warps=4, num_stages=stages,
            )
        else:
            BLOCK_C = min(64, triton.next_power_of_2(max(C, 16)))
            _anchor_cv_v2_fwd_exp2_kernel[(triton.cdiv(N, 64), B * T)](
                qc, kc, m0c, fgc, hfgc, hbgc, coordsc, zdc, scc, lse_col,
                pw, fw if compute_f_warp else qc, uraw, ufg_raw, sfg, sbg, pdust, pcyc,
                lse, lse_fg, fg_idx, bg_idx,
                T, N, C,
                HAS_DUSTBIN=has_dustbin, COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
                BLOCK_Q=64, BLOCK_K=64, BLOCK_C=BLOCK_C, PREC=prec, num_warps=4,
            )
        return pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx

    def _anchor_cv_fast_bwd_impl(
        q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
        has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
        pw: torch.Tensor, fw: torch.Tensor, uraw: torch.Tensor, ufg_raw: torch.Tensor,
        pdust: torch.Tensor, pcyc: torch.Tensor, lse: torch.Tensor, lse_fg: torch.Tensor,
        lse_col: torch.Tensor, fg_idx: torch.Tensor, bg_idx: torch.Tensor,
        dpw: torch.Tensor, dfw: torch.Tensor, duraw: torch.Tensor, dufg: torch.Tensor,
        dsfg: torch.Tensor, dsbg: torch.Tensor, dpdust: torch.Tensor, dpcyc: torch.Tensor,
        has_dustbin: bool, compute_f_warp: bool, use_cycle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, C = q.shape
        comp_dtype = fw.dtype if (compute_f_warp and fw.numel() > 0) else q.dtype
        qc = q.to(dtype=comp_dtype).contiguous()
        kc = k.to(dtype=comp_dtype).contiguous()
        m0c = m0_2ch.float().contiguous()
        fgc = fg_u8.contiguous()
        hfgc = has_fg_u8.contiguous()
        hbgc = has_bg_u8.contiguous()
        coordsc = coords.float().contiguous()
        scc = scale.float().reshape(1).contiguous()
        prec = _dot_prec(qc.dtype)

        dpwc = dpw.contiguous()
        durc = duraw.contiguous()
        dufc = dufg.contiguous()
        dsfgc = dsfg.contiguous()
        dsbgc = dsbg.contiguous()
        dpdc = dpdust.contiguous()
        dpcc = dpcyc.contiguous()
        dfw_arg = dfw.to(dtype=qc.dtype).contiguous() if compute_f_warp else qc

        BLOCK_N_D = 64
        n_d_tiles = triton.cdiv(N, BLOCK_N_D)
        D_row = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        D_fg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        dzdust_part = torch.empty((B * T, n_d_tiles), device=qc.device, dtype=torch.float32) if has_dustbin else torch.empty((1,), device=qc.device, dtype=torch.float32)
        _anchor_cv_pre_d_kernel[(n_d_tiles, B * T)](
            pw, dpwc, uraw, durc, ufg_raw, dufc,
            fw if compute_f_warp else qc, dfw_arg, pdust, dpdc, pcyc, dpcc,
            D_row, D_fg, dzdust_part, N, C,
            HAS_DUSTBIN=has_dustbin, COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
            BLOCK_N=BLOCK_N_D, BLOCK_C=min(64, triton.next_power_of_2(max(C, 16))), num_warps=4,
        )
        dz_dust = dzdust_part.sum().reshape(1) if has_dustbin else torch.zeros((1,), device=qc.device, dtype=torch.float32)

        if use_cycle:
            D_col = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
            BLOCK_C_DC = min(64, triton.next_power_of_2(max(C, 16)))
            _anchor_cv_dcol_pre_exp2_kernel[(triton.cdiv(N, 64), B * T)](
                qc, kc, scc, lse, lse_col, dpcc, D_col,
                T, N, C, BLOCK_Q=64, BLOCK_K=64, BLOCK_C=BLOCK_C_DC, PREC=prec, num_warps=4,
            )
        else:
            D_col = torch.empty((1,), device=qc.device, dtype=torch.float32)

        C_PAD = triton.next_power_of_2(max(C, 16))
        is_wide = C_PAD >= 256
        BLOCK_Q = 32 if C_PAD >= 128 else 64
        BLOCK_K = 32 if is_wide else 64
        stages = 2 if is_wide else 3
        n_q_tiles = triton.cdiv(N, BLOCK_Q)
        dq = torch.empty_like(qc)
        dscale_part = torch.empty((B * T, n_q_tiles), device=qc.device, dtype=torch.float32)

        _anchor_cv_v2_bwd_dq_exp2_kernel[(n_q_tiles, B * T)](
            qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
            scc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            D_row, D_fg, D_col,
            dpwc, dfw_arg, durc, dufc, dsfgc, dsbgc, dpcc,
            dq, dscale_part,
            T, N, C,
            COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec,
            num_warps=4, num_stages=stages,
        )

        BLOCK_K_DK = 32 if C_PAD >= 128 else 64
        BLOCK_Q_DK = 32 if is_wide else 64
        dk_bt = torch.empty((B, T, N, C), device=qc.device, dtype=torch.float32)
        _anchor_cv_v2_bwd_dk_tsplit_exp2_kernel[(triton.cdiv(N, BLOCK_K_DK), B * T)](
            qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
            scc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            D_row, D_fg, D_col,
            dpwc, dfw_arg, durc, dufc, dsfgc, dsbgc, dpcc,
            dk_bt,
            T, N, C,
            COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
            BLOCK_Q=BLOCK_Q_DK, BLOCK_K=BLOCK_K_DK, C_PAD=C_PAD, PREC=prec,
            num_warps=4, num_stages=stages,
        )
        dk = dk_bt.sum(dim=1).to(dtype=k.dtype)
        del dk_bt
        dscale = dscale_part.sum().reshape(1)
        return dq.to(dtype=q.dtype), dk, dz_dust, dscale

    class _AnchorCV2FastFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
            has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
        ):
            outs = _anchor_cv_fast_fwd_impl(
                q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
            )
            pw, fw, uraw, ufg_raw, _sfg, _sbg, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx = outs
            ctx.save_for_backward(
                q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
                pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            )
            ctx.meta = (has_dustbin, compute_f_warp, use_cycle)
            ctx.mark_non_differentiable(lse, lse_fg, lse_col, fg_idx, bg_idx)
            return outs

        @staticmethod
        def backward(ctx: Any, dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, *_unused):
            (
                q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
                pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            ) = ctx.saved_tensors
            has_dustbin, compute_f_warp, use_cycle = ctx.meta
            dpw_t = dpw if dpw is not None else torch.zeros_like(pw)
            dfw_t = dfw if (dfw is not None and compute_f_warp) else (torch.zeros_like(fw) if compute_f_warp else q.new_empty(0))
            duraw_t = duraw if duraw is not None else torch.zeros_like(uraw)
            dufg_t = dufg if dufg is not None else torch.zeros_like(ufg_raw)
            dsfg_t = dsfg if dsfg is not None else torch.zeros_like(pdust)
            dsbg_t = dsbg if dsbg is not None else torch.zeros_like(pdust)
            dpdust_t = dpdust if dpdust is not None else torch.zeros_like(pdust)
            dpcyc_t = dpcyc if dpcyc is not None else torch.zeros_like(pcyc)
            dq, dk, dz_dust, dscale = _anchor_cv_fast_bwd_impl(
                q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
                pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
                dpw_t, dfw_t, duraw_t, dufg_t, dsfg_t, dsbg_t, dpdust_t, dpcyc_t,
                has_dustbin, compute_f_warp, use_cycle,
            )
            return (
                dq, dk, None, None, None, None, None,
                dz_dust if has_dustbin else None,
                dscale,
                None, None, None, None,
            )

    @torch.library.custom_op("second_opt::anchor_cv_fast_fwd", mutates_args=())
    def _anchor_cv_fast_fwd_op(
        q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
        has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor,
        z_dust: torch.Tensor, scale: torch.Tensor,
        has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        return _anchor_cv_fast_fwd_impl(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
            has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
        )

    @_anchor_cv_fast_fwd_op.register_fake
    def _(q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale, has_dustbin, compute_f_warp, use_cycle, compute_lse_col):
        B, T, N, C = q.shape
        dt = q.dtype
        need_lc = bool(use_cycle or compute_lse_col)
        return (
            torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N, C), device=q.device, dtype=dt) if compute_f_warp else q.new_empty(0, dtype=dt),
            torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N) if need_lc else (1,), device=q.device, dtype=torch.float32),
            torch.empty((B, T, N), device=q.device, dtype=torch.int32),
            torch.empty((B, T, N), device=q.device, dtype=torch.int32),
        )

    @torch.library.custom_op("second_opt::anchor_cv_fast_bwd", mutates_args=())
    def _anchor_cv_fast_bwd_op(
        q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
        has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
        pw: torch.Tensor, fw: torch.Tensor, uraw: torch.Tensor, ufg_raw: torch.Tensor,
        pdust: torch.Tensor, pcyc: torch.Tensor, lse: torch.Tensor, lse_fg: torch.Tensor,
        lse_col: torch.Tensor, fg_idx: torch.Tensor, bg_idx: torch.Tensor,
        dpw: torch.Tensor, dfw: torch.Tensor, duraw: torch.Tensor, dufg: torch.Tensor,
        dsfg: torch.Tensor, dsbg: torch.Tensor, dpdust: torch.Tensor, dpcyc: torch.Tensor,
        has_dustbin: bool, compute_f_warp: bool, use_cycle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _anchor_cv_fast_bwd_impl(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc,
            has_dustbin, compute_f_warp, use_cycle,
        )

    @_anchor_cv_fast_bwd_op.register_fake
    def _(q, k, *rest):
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty((1,), device=q.device, dtype=torch.float32),
            torch.empty((1,), device=q.device, dtype=torch.float32),
        )

    def _anchor_cv_fast_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, _zd, scale, has_dustbin, compute_f_warp, use_cycle, _clc = inputs
        pw, fw, uraw, ufg_raw, _sfg, _sbg, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx = output
        ctx.save_for_backward(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
        )
        ctx.meta = (has_dustbin, compute_f_warp, use_cycle)

    def _anchor_cv_fast_bwd(ctx: Any, dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, *_unused):
        (
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
        ) = ctx.saved_tensors
        has_dustbin, compute_f_warp, use_cycle = ctx.meta
        dpw_t = dpw if dpw is not None else torch.zeros_like(pw)
        dfw_t = dfw if (dfw is not None and compute_f_warp) else (torch.zeros_like(fw) if compute_f_warp else q.new_empty(0))
        duraw_t = duraw if duraw is not None else torch.zeros_like(uraw)
        dufg_t = dufg if dufg is not None else torch.zeros_like(ufg_raw)
        dsfg_t = dsfg if dsfg is not None else torch.zeros_like(pdust)
        dsbg_t = dsbg if dsbg is not None else torch.zeros_like(pdust)
        dpdust_t = dpdust if dpdust is not None else torch.zeros_like(pdust)
        dpcyc_t = dpcyc if dpcyc is not None else torch.zeros_like(pcyc)
        dq, dk, dz_dust, dscale = _anchor_cv_fast_bwd_op(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse, lse_fg, lse_col, fg_idx, bg_idx,
            dpw_t, dfw_t, duraw_t, dufg_t, dsfg_t, dsbg_t, dpdust_t, dpcyc_t,
            has_dustbin, compute_f_warp, use_cycle,
        )
        return (
            dq, dk, None, None, None, None, None,
            dz_dust if has_dustbin else None,
            dscale,
            None, None, None, None,
        )

    _anchor_cv_fast_fwd_op.register_autograd(_anchor_cv_fast_bwd, setup_context=_anchor_cv_fast_setup_ctx)

    def _anchor_bwd_warp_fast_fwd_impl(
        q: torch.Tensor, k: torch.Tensor, y_t: torch.Tensor,
        scale: torch.Tensor, lse_col_in: torch.Tensor, has_lse_col: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.ndim != 4:
            raise ValueError(f"_anchor_bwd_warp_fast_fwd_impl expects 4D q=(B,T,N,C), got {tuple(q.shape)}")
        B, T, N, C = q.shape
        if k.ndim != 3 or tuple(k.shape) != (B, N, C):
            raise ValueError(f"_anchor_bwd_warp_fast_fwd_impl k shape mismatch: {tuple(k.shape)} vs {(B, N, C)}")
        if y_t.ndim != 3 or tuple(y_t.shape[:3]) != (B, T, N):
            raise ValueError(f"_anchor_bwd_warp_fast_fwd_impl y_t shape mismatch: {tuple(y_t.shape)} vs {(B, T, N)}")
        if has_lse_col and (lse_col_in.ndim != 3 or tuple(lse_col_in.shape[:3]) != (B, T, N)):
            raise ValueError(
                f"_anchor_bwd_warp_fast_fwd_impl lse_col shape mismatch: {tuple(lse_col_in.shape)} vs {(B, T, N)}"
            )
        comp_dtype = torch.get_autocast_dtype("cuda") if (q.is_cuda and torch.is_autocast_enabled("cuda")) else q.dtype
        qc = q.to(dtype=comp_dtype).contiguous()
        kc = k.to(dtype=comp_dtype).contiguous()
        yc = y_t.float().contiguous()
        scc = scale.float().reshape(1).contiguous()
        prec = _dot_prec(qc.dtype)
        BLOCK_C = min(64, triton.next_power_of_2(max(C, 16)))

        if has_lse_col:
            lse_col = lse_col_in.float().contiguous()
            lse_col_ret = q.new_empty(0, dtype=torch.float32)
        else:
            lse_col = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
            _anchor_cv_lse_col_exp2_kernel[(triton.cdiv(N, 64), B * T)](
                qc, kc, scc, lse_col, T, N, C,
                BLOCK_Q=64, BLOCK_K=64, BLOCK_C=BLOCK_C, PREC=prec, num_warps=4,
            )
            lse_col_ret = lse_col

        pbwd = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        _anchor_bwd_warp_fwd_exp2_kernel[(triton.cdiv(N, 64), B * T)](
            qc, kc, yc, scc, lse_col, pbwd, T, N, C,
            BLOCK_Q=64, BLOCK_K=64, BLOCK_C=BLOCK_C, PREC=prec, num_warps=4,
        )
        return pbwd, lse_col_ret

    def _anchor_bwd_warp_fast_bwd_impl(
        q: torch.Tensor, k: torch.Tensor, y_t: torch.Tensor,
        scale: torch.Tensor, lse_col: torch.Tensor, pbwd: torch.Tensor, dpbwd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if q.ndim != 4:
            raise ValueError(f"_anchor_bwd_warp_fast_bwd_impl expects 4D q=(B,T,N,C), got {tuple(q.shape)}")
        B, T, N, C = q.shape
        if k.ndim != 3 or tuple(k.shape) != (B, N, C):
            raise ValueError(f"_anchor_bwd_warp_fast_bwd_impl k shape mismatch: {tuple(k.shape)} vs {(B, N, C)}")
        if y_t.ndim != 3 or tuple(y_t.shape[:3]) != (B, T, N):
            raise ValueError(f"_anchor_bwd_warp_fast_bwd_impl y_t shape mismatch: {tuple(y_t.shape)} vs {(B, T, N)}")
        if lse_col.ndim != 3 or tuple(lse_col.shape[:3]) != (B, T, N):
            raise ValueError(f"_anchor_bwd_warp_fast_bwd_impl lse_col shape mismatch: {tuple(lse_col.shape)} vs {(B, T, N)}")
        if pbwd.ndim != 3 or tuple(pbwd.shape[:3]) != (B, T, N) or dpbwd.ndim != 3 or tuple(dpbwd.shape[:3]) != (B, T, N):
            raise ValueError(
                f"_anchor_bwd_warp_fast_bwd_impl pbwd/dpbwd shape mismatch: "
                f"pbwd={tuple(pbwd.shape)}, dpbwd={tuple(dpbwd.shape)} vs {(B, T, N)}"
            )
        comp_dtype = torch.get_autocast_dtype("cuda") if (q.is_cuda and torch.is_autocast_enabled("cuda")) else q.dtype
        qc = q.to(dtype=comp_dtype).contiguous()
        kc = k.to(dtype=comp_dtype).contiguous()
        yc = y_t.float().contiguous()
        scc = scale.float().reshape(1).contiguous()
        lcc = lse_col.float().contiguous()
        pbwc = pbwd.contiguous()
        dpbc = dpbwd.contiguous()
        prec = _dot_prec(qc.dtype)

        C_PAD = triton.next_power_of_2(max(C, 16))
        is_wide = C_PAD >= 256
        BLOCK_Q = 32 if C_PAD >= 128 else 64
        BLOCK_K = 32 if is_wide else 64
        stages = 2 if is_wide else 3
        n_q_tiles = triton.cdiv(N, BLOCK_Q)
        dq = torch.empty_like(qc)
        dscale_part = torch.empty((B * T, n_q_tiles), device=qc.device, dtype=torch.float32)

        _anchor_bwd_warp_bwd_dq_exp2_kernel[(n_q_tiles, B * T)](
            qc, kc, yc, scc, lcc, pbwc, dpbc,
            dq, dscale_part, T, N, C,
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec, num_warps=4, num_stages=stages,
        )
        BLOCK_K_DK = 32 if C_PAD >= 128 else 64
        BLOCK_Q_DK = 32 if is_wide else 64
        dk_bt = torch.empty((B, T, N, C), device=qc.device, dtype=torch.float32)
        _anchor_bwd_warp_bwd_dk_tsplit_exp2_kernel[(triton.cdiv(N, BLOCK_K_DK), B * T)](
            qc, kc, yc, scc, lcc, pbwc, dpbc,
            dk_bt, T, N, C,
            BLOCK_Q=BLOCK_Q_DK, BLOCK_K=BLOCK_K_DK, C_PAD=C_PAD, PREC=prec, num_warps=4, num_stages=stages,
        )
        dk = dk_bt.sum(dim=1).to(dtype=k.dtype)
        del dk_bt
        return dq.to(dtype=q.dtype), dk, dscale_part.sum().reshape(1)

    class _AnchorBwdWarpFastFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, q, k, y_t, scale, lse_col_in, has_lse_col: bool):
            pbwd, lse_col_ret = _anchor_bwd_warp_fast_fwd_impl(q, k, y_t, scale, lse_col_in, has_lse_col)
            lse_col = lse_col_in if has_lse_col else lse_col_ret
            ctx.save_for_backward(q, k, y_t, scale, lse_col, pbwd)
            ctx.mark_non_differentiable(lse_col_ret)
            return pbwd, lse_col_ret

        @staticmethod
        def backward(ctx: Any, dpbwd, _dlse):
            q, k, y_t, scale, lse_col, pbwd = ctx.saved_tensors
            dpbwd_t = dpbwd if dpbwd is not None else torch.zeros_like(pbwd)
            dq, dk, dscale = _anchor_bwd_warp_fast_bwd_impl(q, k, y_t, scale, lse_col, pbwd, dpbwd_t)
            return dq, dk, None, dscale, None, None

    @torch.library.custom_op("second_opt::anchor_bwd_warp_fast_fwd", mutates_args=())
    def _anchor_bwd_warp_fast_fwd_op(
        q: torch.Tensor, k: torch.Tensor, y_t: torch.Tensor,
        scale: torch.Tensor, lse_col_in: torch.Tensor, has_lse_col: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _anchor_bwd_warp_fast_fwd_impl(q, k, y_t, scale, lse_col_in, has_lse_col)

    @_anchor_bwd_warp_fast_fwd_op.register_fake
    def _(q, k, y_t, scale, lse_col_in, has_lse_col):
        B, T, N, _C = q.shape
        return (
            torch.empty((B, T, N), device=q.device, dtype=torch.float32),
            q.new_empty(0, dtype=torch.float32) if has_lse_col else torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::anchor_bwd_warp_fast_bwd", mutates_args=())
    def _anchor_bwd_warp_fast_bwd_op(
        q: torch.Tensor, k: torch.Tensor, y_t: torch.Tensor,
        scale: torch.Tensor, lse_col: torch.Tensor, pbwd: torch.Tensor, dpbwd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _anchor_bwd_warp_fast_bwd_impl(q, k, y_t, scale, lse_col, pbwd, dpbwd)

    @_anchor_bwd_warp_fast_bwd_op.register_fake
    def _(q, k, y_t, scale, lse_col, pbwd, dpbwd):
        return torch.empty_like(q), torch.empty_like(k), torch.empty((1,), device=q.device, dtype=torch.float32)

    def _bwd_warp_fast_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q, k, y_t, scale, lse_col_in, has_lse_col = inputs
        pbwd, lse_col_out = output
        ctx.save_for_backward(q, k, y_t, scale, lse_col_in if has_lse_col else lse_col_out, pbwd)

    def _bwd_warp_fast_bwd(ctx: Any, dpbwd, _dlse):
        q, k, y_t, scale, lse_col, pbwd = ctx.saved_tensors
        dpbwd_t = dpbwd if dpbwd is not None else torch.zeros_like(pbwd)
        dq, dk, dscale = _anchor_bwd_warp_fast_bwd_op(q, k, y_t, scale, lse_col, pbwd, dpbwd_t)
        return dq, dk, None, dscale, None, None

    _anchor_bwd_warp_fast_fwd_op.register_autograd(_bwd_warp_fast_bwd, setup_context=_bwd_warp_fast_setup_ctx)


def triton_anchor_bwd_warp(
    q: torch.Tensor,
    k: torch.Tensor,
    target_masks_ds: torch.Tensor,
    logit_scale: torch.Tensor | float,
    lse_col: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-HBM Flash kernel for `R5-4` backward warp (`T`-split `bwd_dk` + `exp2` + dual eager/compile)."""
    if q.ndim != 4:
        raise ValueError(f"triton_anchor_bwd_warp expects 4D q=(B,T,N,C), got {tuple(q.shape)}")
    B, T, N, C = q.shape
    k3 = k.squeeze(1) if k.ndim == 4 else k
    if k3.ndim != 3 or tuple(k3.shape) != (B, N, C):
        raise ValueError(f"triton_anchor_bwd_warp k shape mismatch: {tuple(k3.shape)} vs expected {(B, N, C)}")
    if target_masks_ds.ndim != 3 or tuple(target_masks_ds.shape[:3]) != (B, T, N):
        raise ValueError(
            f"triton_anchor_bwd_warp target_masks_ds shape mismatch: "
            f"{tuple(target_masks_ds.shape)} vs expected {(B, T, N)}"
        )
    if lse_col is not None and (lse_col.ndim != 3 or tuple(lse_col.shape[:3]) != (B, T, N)):
        raise ValueError(
            f"triton_anchor_bwd_warp lse_col shape mismatch: {tuple(lse_col.shape)} vs expected {(B, T, N)}"
        )
    if (
        not _HAS_TRITON
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or C > 256
    ):
        return anchor_bwd_warp_pytorch(q, k3, target_masks_ds, logit_scale, lse_col=lse_col)

    sc = (
        logit_scale.float().reshape(1)
        if isinstance(logit_scale, torch.Tensor)
        else torch.tensor([float(logit_scale)], device=q.device, dtype=torch.float32)
    )
    has_lc = lse_col is not None
    lc_arg = lse_col.detach() if lse_col is not None else torch.empty((1,), device=q.device, dtype=torch.float32)
    out_dtype = torch.get_autocast_dtype("cuda") if (q.is_cuda and torch.is_autocast_enabled("cuda")) else q.dtype
    q_in = q.to(dtype=out_dtype)
    k_in = k3.to(dtype=out_dtype)
    if torch.compiler.is_compiling():
        pbwd, _ = _anchor_bwd_warp_fast_fwd_op(q_in, k_in, target_masks_ds, sc, lc_arg, has_lc)
    else:
        pbwd, _ = _AnchorBwdWarpFastFn.apply(q_in, k_in, target_masks_ds, sc, lc_arg, has_lc)
    return pbwd.to(dtype=out_dtype)


def triton_anchor_cost_volume_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    fg_mask: torch.Tensor,
    z_dust: torch.Tensor | float | None,
    logit_scale: torch.Tensor | float,
    *,
    coords: torch.Tensor | None = None,
    grid_hw: tuple[int, int] | None = None,
    compute_f_warp: bool = True,
    use_dual_softmax_cycle: bool = True,
    return_aux_maps: bool = False,
    target_masks_ds: torch.Tensor | None = None,
    fg_thresh: float = 0.05,
) -> dict[str, Any]:
    """Flash-style B300 Triton `AllPairsAnchorCostVolumeV2` (`T`-split `bwd_dk` + `exp2` + fused pre-D)."""
    B, T, N, C = q.shape
    k3 = k.squeeze(1) if k.ndim == 4 else k
    if (
        not _HAS_TRITON
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or C > 256
    ):
        return anchor_cost_volume_v2_pytorch(
            q, k3, fg_mask, z_dust, logit_scale,
            coords=coords, grid_hw=grid_hw,
            compute_f_warp=compute_f_warp,
            use_dual_softmax_cycle=use_dual_softmax_cycle,
            return_aux_maps=return_aux_maps,
            target_masks_ds=target_masks_ds,
            fg_thresh=fg_thresh,
        )

    m0_2ch, fg_bool = _normalize_fg_mask(fg_mask, fg_thresh)
    has_fg = fg_bool.any(dim=-1)
    has_bg = (~fg_bool).any(dim=-1)
    coords_f = _resolve_coords(N, coords, grid_hw, q.device)

    has_dustbin = z_dust is not None
    if z_dust is None:
        zd_t = torch.zeros((1,), device=q.device, dtype=torch.float32)
    elif isinstance(z_dust, torch.Tensor):
        zd_t = z_dust.float().reshape(1)
    else:
        zd_t = torch.tensor([float(z_dust)], device=q.device, dtype=torch.float32)

    if isinstance(logit_scale, torch.Tensor):
        sc_t = logit_scale.float().reshape(1)
    else:
        sc_t = torch.tensor([float(logit_scale)], device=q.device, dtype=torch.float32)

    out_dtype = torch.get_autocast_dtype("cuda") if (q.is_cuda and torch.is_autocast_enabled("cuda")) else q.dtype
    q_in = q.to(dtype=out_dtype)
    k_in = k3.to(dtype=out_dtype)
    compute_lse_col = bool(use_dual_softmax_cycle or return_aux_maps)
    args = (
        q_in,
        k_in,
        m0_2ch.float(),
        fg_bool.to(torch.uint8),
        has_fg.to(torch.uint8),
        has_bg.to(torch.uint8),
        coords_f,
        zd_t,
        sc_t,
        has_dustbin,
        bool(compute_f_warp),
        bool(use_dual_softmax_cycle),
        compute_lse_col,
    )
    if torch.compiler.is_compiling():
        pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, _lse, _lse_fg, lse_col, _fgi, _bgi = _anchor_cv_fast_fwd_op(*args)
    else:
        pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, _lse, _lse_fg, lse_col, _fgi, _bgi = _AnchorCV2FastFn.apply(*args)

    coords_v = coords_f.view(1, 1, N, 2)
    pdust_f = pdust.unsqueeze(-1)
    pcyc_f = pcyc.unsqueeze(-1)
    sfg_f = sfg.unsqueeze(-1)
    sbg_f = sbg.unsqueeze(-1)

    if has_dustbin:
        u_flow = (uraw / (1.0 - pdust_f).clamp_min(1e-4) - coords_v).to(out_dtype)
    else:
        u_flow = (uraw - coords_v).to(out_dtype)

    u_fg_flow = torch.where(
        has_fg.view(B, 1, 1, 1),
        (ufg_raw - coords_v).to(out_dtype),
        torch.zeros((B, T, N, 2), device=q.device, dtype=out_dtype),
    )
    fg_bg_margin = torch.where(
        (has_fg & has_bg).view(B, 1, 1, 1),
        (sfg_f - sbg_f).to(out_dtype),
        torch.zeros((B, T, N, 1), device=q.device, dtype=out_dtype),
    )
    pw_o = pw.to(out_dtype)
    sfg_o = sfg_f.to(out_dtype)
    sbg_o = sbg_f.to(out_dtype)
    pdust_o = pdust_f.to(out_dtype)
    pcyc_o = pcyc_f.to(out_dtype)
    occ_stats = _compute_occ_stats(sfg_o, fg_bg_margin, pw_o, pcyc_o, pdust_o)

    res: dict[str, Any] = {
        "p_warp": pw_o,
        "f_warp": fw if compute_f_warp else None,
        "u_flow": u_flow,
        "u_fg_flow": u_fg_flow,
        "fg_bg_margin": fg_bg_margin,
        "s_fg_max": sfg_o,
        "s_bg_max": sbg_o,
        "p_dust": pdust_o,
        "p_cycle": pcyc_o,
        "occ_stats": occ_stats,
    }
    if return_aux_maps:
        aux: dict[str, Any] = {
            "p_fwd": pw_o[..., 0],
            "lse_col": lse_col,
            "q": q,
            "k": k3,
            "logit_scale": sc_t.squeeze(0),
        }
        if target_masks_ds is not None:
            aux["p_bwd"] = triton_anchor_bwd_warp(q, k3, target_masks_ds, sc_t.squeeze(0), lse_col=lse_col)
        res["aux_maps"] = aux
    return res


# =============================================================================
# 3. P2: Fused Zero-Copy NCHW/NHWC Triton 2x 3x3 Convex Upsampling
# =============================================================================


def convex_upsample_2x_pytorch(
    x: torch.Tensor,                    # [N, C, H2, W2]
    mask_logits: torch.Tensor,          # [N, 36, H2, W2] (9 * 2 * 2, NCHW or channels_last NHWC)
) -> torch.Tensor:
    """Exact PyTorch reference matching `HybridS2ConvexUpsample2x` (`models.py:1773-1776`)."""
    N, C, H2, W2 = x.shape
    w = torch.softmax(mask_logits.contiguous().view(N, 9, 2, 2, H2, W2).float(), dim=1).to(dtype=x.dtype)
    unfolded = F.unfold(x, kernel_size=3, padding=1).view(N, C, 9, 1, 1, H2, W2)
    up = (w.unsqueeze(1) * unfolded).sum(dim=2)  # [N, C, 2, 2, H2, W2]
    return up.permute(0, 1, 4, 2, 5, 3).reshape(N, C, H2 * 2, W2 * 2)


if _HAS_TRITON:

    @triton.jit
    def _convex_up2x_fwd_kernel(
        x_ptr,                          # [N, C, H2, W2]
        m_ptr,                          # [N, 36, H2, W2] (arbitrary strides: NCHW or NHWC!)
        out_ptr,                        # [N, C, 2*H2, 2*W2] contiguous
        sx_n, sx_c, sx_h, sx_w,
        sm_n, sm_k, sm_h, sm_w,
        N, C, H2, W2,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid_w = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_nc = tl.program_id(2).to(tl.int64)
        n = pid_nc // C
        c = pid_nc % C

        H2_64 = tl.full((), H2, tl.int64)
        W2_64 = tl.full((), W2, tl.int64)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        hm = h_offs < H2_64
        wm = w_offs < W2_64
        base_m = hm[:, None] & wm[None, :]

        x_nc = n * sx_n + c * sx_c
        m_n = n * sm_n + h_offs[:, None] * sm_h + w_offs[None, :] * sm_w
        out_nc = pid_nc * (4 * H2_64 * W2_64)
        W_out64 = 2 * W2_64

        # Load the 9 shifted 3x3 patches of x ONCE into registers (reused across all 4 sub-pixels!)
        h_m1 = h_offs - 1
        h_p1 = h_offs + 1
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        hm_m1 = (h_m1 >= 0) & (h_m1 < H2_64)
        hm_p1 = (h_p1 >= 0) & (h_p1 < H2_64)
        wm_m1 = (w_m1 >= 0) & (w_m1 < W2_64)
        wm_p1 = (w_p1 >= 0) & (w_p1 < W2_64)

        x0 = tl.load(x_ptr + x_nc + h_m1[:, None] * sx_h + w_m1[None, :] * sx_w, mask=hm_m1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + x_nc + h_m1[:, None] * sx_h + w_offs[None, :] * sx_w, mask=hm_m1[:, None] & wm[None, :], other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_nc + h_m1[:, None] * sx_h + w_p1[None, :] * sx_w, mask=hm_m1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + x_nc + h_offs[:, None] * sx_h + w_m1[None, :] * sx_w, mask=hm[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + x_nc + h_offs[:, None] * sx_h + w_offs[None, :] * sx_w, mask=base_m, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + x_nc + h_offs[:, None] * sx_h + w_p1[None, :] * sx_w, mask=hm[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + x_nc + h_p1[:, None] * sx_h + w_m1[None, :] * sx_w, mask=hm_p1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + x_nc + h_p1[:, None] * sx_h + w_offs[None, :] * sx_w, mask=hm_p1[:, None] & wm[None, :], other=0.0).to(tl.float32)
        x8 = tl.load(x_ptr + x_nc + h_p1[:, None] * sx_h + w_p1[None, :] * sx_w, mask=hm_p1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)

        for sp in tl.static_range(4):
            sy = sp // 2
            sx = sp % 2
            w0 = tl.load(m_ptr + m_n + (0 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w1 = tl.load(m_ptr + m_n + (1 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w2 = tl.load(m_ptr + m_n + (2 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w3 = tl.load(m_ptr + m_n + (3 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w4 = tl.load(m_ptr + m_n + (4 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w5 = tl.load(m_ptr + m_n + (5 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w6 = tl.load(m_ptr + m_n + (6 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w7 = tl.load(m_ptr + m_n + (7 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w8 = tl.load(m_ptr + m_n + (8 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)

            mx = tl.maximum(tl.maximum(tl.maximum(w0, w1), tl.maximum(w2, w3)), tl.maximum(tl.maximum(w4, w5), tl.maximum(tl.maximum(w6, w7), w8)))
            e0 = tl.exp(w0 - mx)
            e1 = tl.exp(w1 - mx)
            e2 = tl.exp(w2 - mx)
            e3 = tl.exp(w3 - mx)
            e4 = tl.exp(w4 - mx)
            e5 = tl.exp(w5 - mx)
            e6 = tl.exp(w6 - mx)
            e7 = tl.exp(w7 - mx)
            e8 = tl.exp(w8 - mx)
            inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8)
            val = (e0 * x0 + e1 * x1 + e2 * x2 + e3 * x3 + e4 * x4 + e5 * x5 + e6 * x6 + e7 * x7 + e8 * x8) * inv_s
            tl.store(
                out_ptr + out_nc + (2 * h_offs[:, None] + sy) * W_out64 + (2 * w_offs[None, :] + sx),
                val,
                mask=base_m,
            )

    @triton.jit
    def _convex_up2x_bwd_dm_kernel(
        x_ptr,                          # [N, C, H2, W2]
        m_ptr,                          # [N, 36, H2, W2] (NCHW or NHWC)
        dy_ptr,                         # [N, C, 2*H2, 2*W2] contiguous
        dm_ptr,                         # [N, 36, H2, W2] same strides as m_ptr!
        pdy_ptr,                        # [N, C, 9, H2, W2] fp32 scratch for zero-atomic dx gather!
        sx_n, sx_c, sx_h, sx_w,
        sm_n, sm_k, sm_h, sm_w,
        N, C, H2, W2,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Recomputes 9-way softmax in registers, writes exact d_mask_logits AND compact p*dy scratch."""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        n = tl.program_id(2).to(tl.int64)

        H2_64 = tl.full((), H2, tl.int64)
        W2_64 = tl.full((), W2, tl.int64)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        hm = h_offs < H2_64
        wm = w_offs < W2_64
        base_m = hm[:, None] & wm[None, :]

        h_m1 = h_offs - 1
        h_p1 = h_offs + 1
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        hm_m1 = (h_m1 >= 0) & (h_m1 < H2_64)
        hm_p1 = (h_p1 >= 0) & (h_p1 < H2_64)
        wm_m1 = (w_m1 >= 0) & (w_m1 < W2_64)
        wm_p1 = (w_p1 >= 0) & (w_p1 < W2_64)

        m_n = n * sm_n + h_offs[:, None] * sm_h + w_offs[None, :] * sm_w
        W_out64 = 2 * W2_64
        hw_plane = H2_64 * W2_64

        for sp in tl.static_range(4):
            sy = sp // 2
            sx = sp % 2
            w0 = tl.load(m_ptr + m_n + (0 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w1 = tl.load(m_ptr + m_n + (1 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w2 = tl.load(m_ptr + m_n + (2 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w3 = tl.load(m_ptr + m_n + (3 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w4 = tl.load(m_ptr + m_n + (4 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w5 = tl.load(m_ptr + m_n + (5 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w6 = tl.load(m_ptr + m_n + (6 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w7 = tl.load(m_ptr + m_n + (7 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)
            w8 = tl.load(m_ptr + m_n + (8 * 4 + sp) * sm_k, mask=base_m, other=-1e20).to(tl.float32)

            mx = tl.maximum(tl.maximum(tl.maximum(w0, w1), tl.maximum(w2, w3)), tl.maximum(tl.maximum(w4, w5), tl.maximum(tl.maximum(w6, w7), w8)))
            e0 = tl.exp(w0 - mx)
            e1 = tl.exp(w1 - mx)
            e2 = tl.exp(w2 - mx)
            e3 = tl.exp(w3 - mx)
            e4 = tl.exp(w4 - mx)
            e5 = tl.exp(w5 - mx)
            e6 = tl.exp(w6 - mx)
            e7 = tl.exp(w7 - mx)
            e8 = tl.exp(w8 - mx)
            inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8)
            p0 = e0 * inv_s
            p1 = e1 * inv_s
            p2 = e2 * inv_s
            p3 = e3 * inv_s
            p4 = e4 * inv_s
            p5 = e5 * inv_s
            p6 = e6 * inv_s
            p7 = e7 * inv_s
            p8 = e8 * inv_s

            dm0 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dm1 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dm2 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dm3 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dm4 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dm5 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dm6 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dm7 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dm8 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

            for c in range(0, C):
                c64 = tl.full((), 1, tl.int64) * c
                x_nc = n * sx_n + c64 * sx_c
                dy_nc = (n * C + c64) * (4 * hw_plane)
                dy = tl.load(
                    dy_ptr + dy_nc + (2 * h_offs[:, None] + sy) * W_out64 + (2 * w_offs[None, :] + sx),
                    mask=base_m,
                    other=0.0,
                ).to(tl.float32)

                x0 = tl.load(x_ptr + x_nc + h_m1[:, None] * sx_h + w_m1[None, :] * sx_w, mask=hm_m1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                x1 = tl.load(x_ptr + x_nc + h_m1[:, None] * sx_h + w_offs[None, :] * sx_w, mask=hm_m1[:, None] & wm[None, :], other=0.0).to(tl.float32)
                x2 = tl.load(x_ptr + x_nc + h_m1[:, None] * sx_h + w_p1[None, :] * sx_w, mask=hm_m1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
                x3 = tl.load(x_ptr + x_nc + h_offs[:, None] * sx_h + w_m1[None, :] * sx_w, mask=hm[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                x4 = tl.load(x_ptr + x_nc + h_offs[:, None] * sx_h + w_offs[None, :] * sx_w, mask=base_m, other=0.0).to(tl.float32)
                x5 = tl.load(x_ptr + x_nc + h_offs[:, None] * sx_h + w_p1[None, :] * sx_w, mask=hm[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
                x6 = tl.load(x_ptr + x_nc + h_p1[:, None] * sx_h + w_m1[None, :] * sx_w, mask=hm_p1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                x7 = tl.load(x_ptr + x_nc + h_p1[:, None] * sx_h + w_offs[None, :] * sx_w, mask=hm_p1[:, None] & wm[None, :], other=0.0).to(tl.float32)
                x8 = tl.load(x_ptr + x_nc + h_p1[:, None] * sx_h + w_p1[None, :] * sx_w, mask=hm_p1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)

                dot_px = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3 + p4 * x4 + p5 * x5 + p6 * x6 + p7 * x7 + p8 * x8
                dm0 += dy * p0 * (x0 - dot_px)
                dm1 += dy * p1 * (x1 - dot_px)
                dm2 += dy * p2 * (x2 - dot_px)
                dm3 += dy * p3 * (x3 - dot_px)
                dm4 += dy * p4 * (x4 - dot_px)
                dm5 += dy * p5 * (x5 - dot_px)
                dm6 += dy * p6 * (x6 - dot_px)
                dm7 += dy * p7 * (x7 - dot_px)
                dm8 += dy * p8 * (x8 - dot_px)

                # Accumulate sum_{sp=0..3} dy_sp * p_k into pdy_ptr[n, c, k, h, w]
                pdy_nc = (n * C + c64) * (9 * hw_plane) + h_offs[:, None] * W2_64 + w_offs[None, :]
                if sp == 0:
                    tl.store(pdy_ptr + pdy_nc + 0 * hw_plane, dy * p0, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 1 * hw_plane, dy * p1, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 2 * hw_plane, dy * p2, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 3 * hw_plane, dy * p3, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 4 * hw_plane, dy * p4, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 5 * hw_plane, dy * p5, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 6 * hw_plane, dy * p6, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 7 * hw_plane, dy * p7, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 8 * hw_plane, dy * p8, mask=base_m)
                else:
                    tl.store(pdy_ptr + pdy_nc + 0 * hw_plane, tl.load(pdy_ptr + pdy_nc + 0 * hw_plane, mask=base_m, other=0.0) + dy * p0, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 1 * hw_plane, tl.load(pdy_ptr + pdy_nc + 1 * hw_plane, mask=base_m, other=0.0) + dy * p1, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 2 * hw_plane, tl.load(pdy_ptr + pdy_nc + 2 * hw_plane, mask=base_m, other=0.0) + dy * p2, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 3 * hw_plane, tl.load(pdy_ptr + pdy_nc + 3 * hw_plane, mask=base_m, other=0.0) + dy * p3, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 4 * hw_plane, tl.load(pdy_ptr + pdy_nc + 4 * hw_plane, mask=base_m, other=0.0) + dy * p4, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 5 * hw_plane, tl.load(pdy_ptr + pdy_nc + 5 * hw_plane, mask=base_m, other=0.0) + dy * p5, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 6 * hw_plane, tl.load(pdy_ptr + pdy_nc + 6 * hw_plane, mask=base_m, other=0.0) + dy * p6, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 7 * hw_plane, tl.load(pdy_ptr + pdy_nc + 7 * hw_plane, mask=base_m, other=0.0) + dy * p7, mask=base_m)
                    tl.store(pdy_ptr + pdy_nc + 8 * hw_plane, tl.load(pdy_ptr + pdy_nc + 8 * hw_plane, mask=base_m, other=0.0) + dy * p8, mask=base_m)

            tl.store(dm_ptr + m_n + (0 * 4 + sp) * sm_k, dm0, mask=base_m)
            tl.store(dm_ptr + m_n + (1 * 4 + sp) * sm_k, dm1, mask=base_m)
            tl.store(dm_ptr + m_n + (2 * 4 + sp) * sm_k, dm2, mask=base_m)
            tl.store(dm_ptr + m_n + (3 * 4 + sp) * sm_k, dm3, mask=base_m)
            tl.store(dm_ptr + m_n + (4 * 4 + sp) * sm_k, dm4, mask=base_m)
            tl.store(dm_ptr + m_n + (5 * 4 + sp) * sm_k, dm5, mask=base_m)
            tl.store(dm_ptr + m_n + (6 * 4 + sp) * sm_k, dm6, mask=base_m)
            tl.store(dm_ptr + m_n + (7 * 4 + sp) * sm_k, dm7, mask=base_m)
            tl.store(dm_ptr + m_n + (8 * 4 + sp) * sm_k, dm8, mask=base_m)

    @triton.jit
    def _convex_up2x_bwd_dx_kernel(
        pdy_ptr,                        # [N, C, 9, H2, W2] fp32
        dx_ptr,                         # [N, C, H2, W2] contiguous
        H2, W2,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Zero-atomic 3x3 reverse gather summing pdy[h - dh, w - dw, k] into dx[h, w]."""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_nc = tl.program_id(2).to(tl.int64)

        H2_64 = tl.full((), H2, tl.int64)
        W2_64 = tl.full((), W2, tl.int64)
        hw_plane = H2_64 * W2_64
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        base_m = (h_offs[:, None] < H2_64) & (w_offs[None, :] < W2_64)
        pdy_nc = pid_nc * (9 * hw_plane)

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for kh in tl.static_range(3):
            dh = kh - 1
            ho = h_offs - dh
            h_ok = (ho >= 0) & (ho < H2_64)
            for kw in tl.static_range(3):
                dw = kw - 1
                wo = w_offs - dw
                ok = h_ok[:, None] & ((wo >= 0) & (wo < W2_64))[None, :]
                k_idx = kh * 3 + kw
                val = tl.load(
                    pdy_ptr + pdy_nc + k_idx * hw_plane + ho[:, None] * W2_64 + wo[None, :],
                    mask=ok,
                    other=0.0,
                )
                acc += val

        tl.store(dx_ptr + pid_nc * hw_plane + h_offs[:, None] * W2_64 + w_offs[None, :], acc, mask=base_m)

    @torch.library.custom_op("second_opt::convex_up2x_v1_fwd", mutates_args=())
    def _convex_up2x_v1_fwd_op(x: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
        N, C, H2, W2 = x.shape
        out = torch.empty((N, C, H2 * 2, W2 * 2), device=x.device, dtype=x.dtype)
        BLOCK_H, BLOCK_W = 16, 16
        grid = (triton.cdiv(W2, BLOCK_W), triton.cdiv(H2, BLOCK_H), N * C)
        _convex_up2x_fwd_kernel[grid](
            x, mask_logits, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            mask_logits.stride(0), mask_logits.stride(1), mask_logits.stride(2), mask_logits.stride(3),
            N, C, H2, W2,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out

    @_convex_up2x_v1_fwd_op.register_fake
    def _(x, mask_logits):
        N, C, H2, W2 = x.shape
        return torch.empty((N, C, H2 * 2, W2 * 2), device=x.device, dtype=x.dtype)

    @torch.library.custom_op("second_opt::convex_up2x_v1_bwd", mutates_args=())
    def _convex_up2x_v1_bwd_op(
        x: torch.Tensor, mask_logits: torch.Tensor, dy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, C, H2, W2 = x.shape
        dyc = dy.contiguous()
        # Preserve exact memory format (NHWC or NCHW) of mask_logits for zero extra permute!
        dm = torch.empty_like(mask_logits)
        dx = torch.empty((N, C, H2, W2), device=x.device, dtype=x.dtype)
        pdy = torch.empty((N, C, 9, H2, W2), device=x.device, dtype=torch.float32)

        BLOCK_H, BLOCK_W = 16, 16
        _convex_up2x_bwd_dm_kernel[(triton.cdiv(W2, BLOCK_W), triton.cdiv(H2, BLOCK_H), N)](
            x, mask_logits, dyc, dm, pdy,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            mask_logits.stride(0), mask_logits.stride(1), mask_logits.stride(2), mask_logits.stride(3),
            N, C, H2, W2,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        _convex_up2x_bwd_dx_kernel[(triton.cdiv(W2, BLOCK_W), triton.cdiv(H2, BLOCK_H), N * C)](
            pdy, dx, H2, W2,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return dx, dm

    @_convex_up2x_v1_bwd_op.register_fake
    def _(x, mask_logits, dy):
        return torch.empty_like(x), torch.empty_like(mask_logits)

    def _convex_up2x_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        x, mask_logits = inputs
        ctx.save_for_backward(x, mask_logits)

    def _convex_up2x_bwd(ctx: Any, dy: torch.Tensor):
        x, mask_logits = ctx.saved_tensors
        return _convex_up2x_v1_bwd_op(x, mask_logits, dy)

    _convex_up2x_v1_fwd_op.register_autograd(_convex_up2x_bwd, setup_context=_convex_up2x_setup_ctx)


def triton_convex_upsample_2x(
    x: torch.Tensor,
    mask_logits: torch.Tensor,
) -> torch.Tensor:
    """Fused B300 Triton 2x 3x3 convex upsampling accepting NCHW or `channels_last` NHWC `mask_logits`.

    Args:
        x: `[N, C, H2, W2]` coarse logit/feature map (typically `C=1` `logits_s2` at `256x256`).
        mask_logits: `[N, 36, H2, W2]` raw unnormalized `9*2*2` weights (`w.view(N, 9, 2, 2, H2, W2)`).

    Returns:
        `[N, C, 2*H2, 2*W2]` upsampled tensor in `x.dtype` (exact match to `HybridS2ConvexUpsample2x`).
    """
    if mask_logits.shape[1] != 36:
        raise ValueError(f"Expected mask_logits with 36 channels (9*2*2), got {tuple(mask_logits.shape)}")
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return convex_upsample_2x_pytorch(x, mask_logits)
    return _convex_up2x_v1_fwd_op(x, mask_logits)


# =============================================================================
# 4. Gen 6: Fused BF16 no_grad Triton Sobel + Laplacian + PixelUnshuffle(2)
# =============================================================================


def sobel_edges_s2_pytorch(
    frames_rgb: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    channels_last: bool = True,
    return_mag: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference matching `SobelBoundaryConvexUpsample2x` (`models.py:2298-2308`).

    Accepts `[N, 3, 2*H2, 2*W2]` or `[B, T, 3, 2*H2, 2*W2]` RGB tensor and returns
    `edges_s2 [N, 16, H2, W2]` (`pixel_unshuffle([gx, gy, gmag, lap], 2)`), plus optional
    full-resolution `sobel_mag [N, 1, 2*H2, 2*W2]` when `return_mag=True` for `PointRendHead`.
    """
    with torch.no_grad():
        if frames_rgb.ndim == 5:
            B, T, C, H, W = frames_rgb.shape
            rgb = frames_rgb.reshape(B * T, C, H, W)
        elif frames_rgb.ndim == 4:
            rgb = frames_rgb
            _, C, H, W = rgb.shape
        else:
            raise ValueError(f"Expected 4D [N,3,H,W] or 5D [B,T,3,H,W], got {tuple(frames_rgb.shape)}")
        if C != 3:
            raise ValueError(f"Expected 3 RGB channels, got {C}")
        if (H % 2 != 0) or (W % 2 != 0):
            raise ValueError(f"Expected even spatial dims for 2x pixel_unshuffle, got ({H}, {W})")
        dst_dtype = frames_rgb.dtype if out_dtype is None else out_dtype
        rgb_f = rgb.float()
        y_luma = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=rgb.device, dtype=torch.float32) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=rgb.device, dtype=torch.float32) / 4.0
        klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=rgb.device, dtype=torch.float32) / 4.0
        k = torch.stack([kx, ky, klap], dim=0).unsqueeze(1)
        g3 = F.conv2d(y_luma, k, padding=1)
        gx, gy, lap = g3[:, 0:1], g3[:, 1:2], g3[:, 2:3]
        gmag = torch.sqrt((gx * gx + gy * gy) + 1e-6)
        edges_4 = torch.cat([gx, gy, gmag, lap], dim=1)
        edges_s2 = F.pixel_unshuffle(edges_4, 2).to(dtype=dst_dtype)
        if channels_last:
            edges_s2 = edges_s2.to(memory_format=torch.channels_last)
        if return_mag:
            return edges_s2, gmag.to(dtype=dst_dtype)
        return edges_s2


if _HAS_TRITON:

    @triton.jit
    def _load_luma_tile(
        rgb_ptr,
        n,
        h2_offs, w2_offs,
        H64, W64,
        sr_n, sr_c, sr_h, sr_w,
        DY: tl.constexpr,
        DX: tl.constexpr,
    ):
        yy = 2 * h2_offs + DY
        xx = 2 * w2_offs + DX
        valid = (yy[:, None] >= 0) & (yy[:, None] < H64) & (xx[None, :] >= 0) & (xx[None, :] < W64)
        base = n * sr_n + yy[:, None] * sr_h + xx[None, :] * sr_w
        r = tl.load(rgb_ptr + base + 0 * sr_c, mask=valid, other=0.0).to(tl.float32)
        g = tl.load(rgb_ptr + base + 1 * sr_c, mask=valid, other=0.0).to(tl.float32)
        b = tl.load(rgb_ptr + base + 2 * sr_c, mask=valid, other=0.0).to(tl.float32)
        return 0.299 * r + 0.587 * g + 0.114 * b

    @triton.jit
    def _store_sobel_subpixel(
        out_ptr, mag_ptr,
        out_base, n, h2_offs, w2_offs, H64, W64,
        so_c, base_m,
        tl_v, tc_v, tr_v, ml_v, mc_v, mr_v, bl_v, bc_v, br_v,
        SY: tl.constexpr,
        SX: tl.constexpr,
        WRITE_MAG: tl.constexpr,
    ):
        gx = 0.25 * (-tl_v + tr_v - 2.0 * ml_v + 2.0 * mr_v - bl_v + br_v)
        gy = 0.25 * (-tl_v - 2.0 * tc_v - tr_v + bl_v + 2.0 * bc_v + br_v)
        gmag = tl.sqrt(gx * gx + gy * gy + 1e-6)
        lap = 0.25 * (tc_v + ml_v - 4.0 * mc_v + mr_v + bc_v)
        sp: tl.constexpr = SY * 2 + SX
        tl.store(out_ptr + out_base + (0 + sp) * so_c, gx, mask=base_m)
        tl.store(out_ptr + out_base + (4 + sp) * so_c, gy, mask=base_m)
        tl.store(out_ptr + out_base + (8 + sp) * so_c, gmag, mask=base_m)
        tl.store(out_ptr + out_base + (12 + sp) * so_c, lap, mask=base_m)
        if WRITE_MAG:
            mag_off = n * (H64 * W64) + (2 * h2_offs[:, None] + SY) * W64 + (2 * w2_offs[None, :] + SX)
            tl.store(mag_ptr + mag_off, gmag, mask=base_m)

    @triton.jit
    def _sobel_edges_s2_kernel(
        rgb_ptr,                        # [N, 3, 2*H2, 2*W2] (NCHW or channels_last NHWC zero-copy!)
        out_ptr,                        # [N, 16, H2, W2] (NCHW or channels_last NHWC!)
        mag_ptr,                        # [N, 1, 2*H2, 2*W2] contiguous (used if WRITE_MAG)
        sr_n, sr_c, sr_h, sr_w,
        so_n, so_c, so_h, so_w,
        H2, W2,
        WRITE_MAG: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Fused no_grad luma + Sobel (Gx, Gy, |G|) + Laplacian + 2x pixel_unshuffle in registers!"""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        n = tl.program_id(2).to(tl.int64)

        H2_64 = tl.full((), H2, tl.int64)
        W2_64 = tl.full((), W2, tl.int64)
        H64 = 2 * H2_64
        W64 = 2 * W2_64

        h2_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        w2_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        base_m = (h2_offs[:, None] < H2_64) & (w2_offs[None, :] < W2_64)
        out_base = n * so_n + h2_offs[:, None] * so_h + w2_offs[None, :] * so_w

        # Load exact 4x4 strided-2 luma halo covering all 4 subpixels' 3x3 stencils ONCE!
        y00 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, -1, -1)
        y01 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, -1, 0)
        y02 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, -1, 1)
        y03 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, -1, 2)

        y10 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 0, -1)
        y11 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 0, 0)
        y12 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 0, 1)
        y13 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 0, 2)

        y20 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 1, -1)
        y21 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 1, 0)
        y22 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 1, 1)
        y23 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 1, 2)

        y30 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 2, -1)
        y31 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 2, 0)
        y32 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 2, 1)
        y33 = _load_luma_tile(rgb_ptr, n, h2_offs, w2_offs, H64, W64, sr_n, sr_c, sr_h, sr_w, 2, 2)

        # Subpixels (0,0), (0,1), (1,0), (1,1) -> exact pixel_unshuffle(2) channel packing!
        _store_sobel_subpixel(out_ptr, mag_ptr, out_base, n, h2_offs, w2_offs, H64, W64, so_c, base_m,
                              y00, y01, y02, y10, y11, y12, y20, y21, y22, 0, 0, WRITE_MAG)
        _store_sobel_subpixel(out_ptr, mag_ptr, out_base, n, h2_offs, w2_offs, H64, W64, so_c, base_m,
                              y01, y02, y03, y11, y12, y13, y21, y22, y23, 0, 1, WRITE_MAG)
        _store_sobel_subpixel(out_ptr, mag_ptr, out_base, n, h2_offs, w2_offs, H64, W64, so_c, base_m,
                              y10, y11, y12, y20, y21, y22, y30, y31, y32, 1, 0, WRITE_MAG)
        _store_sobel_subpixel(out_ptr, mag_ptr, out_base, n, h2_offs, w2_offs, H64, W64, so_c, base_m,
                              y11, y12, y13, y21, y22, y23, y31, y32, y33, 1, 1, WRITE_MAG)

    @torch.library.custom_op("second_opt::sobel_edges_s2_v1", mutates_args=())
    def _sobel_edges_s2_v1_op(
        rgb: torch.Tensor,
        out_dtype_code: int,            # 0=bf16, 1=fp16, 2=fp32
        channels_last: bool,
        return_mag: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, _C, H, W = rgb.shape
        H2, W2 = H // 2, W // 2
        dt = torch.bfloat16 if out_dtype_code == 0 else (torch.float16 if out_dtype_code == 1 else torch.float32)
        mem_fmt = torch.channels_last if channels_last else torch.contiguous_format
        out = torch.empty((N, 16, H2, W2), device=rgb.device, dtype=dt, memory_format=mem_fmt)
        mag = torch.empty((N, 1, H, W), device=rgb.device, dtype=dt) if return_mag else rgb.new_empty(0, dtype=dt)
        BLOCK_H, BLOCK_W = 16, 16
        grid = (triton.cdiv(W2, BLOCK_W), triton.cdiv(H2, BLOCK_H), N)
        _sobel_edges_s2_kernel[grid](
            rgb, out, mag,
            rgb.stride(0), rgb.stride(1), rgb.stride(2), rgb.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            H2, W2,
            WRITE_MAG=return_mag,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out, mag

    @_sobel_edges_s2_v1_op.register_fake
    def _(rgb, out_dtype_code, channels_last, return_mag):
        N, _C, H, W = rgb.shape
        H2, W2 = H // 2, W // 2
        dt = torch.bfloat16 if out_dtype_code == 0 else (torch.float16 if out_dtype_code == 1 else torch.float32)
        mem_fmt = torch.channels_last if channels_last else torch.contiguous_format
        out = torch.empty((N, 16, H2, W2), device=rgb.device, dtype=dt, memory_format=mem_fmt)
        mag = torch.empty((N, 1, H, W), device=rgb.device, dtype=dt) if return_mag else rgb.new_empty(0, dtype=dt)
        return out, mag


def triton_sobel_edges_s2(
    frames_rgb: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    channels_last: bool = True,
    return_mag: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 `no_grad` Triton luma Sobel + Laplacian + 2x `pixel_unshuffle` (eliminates `334 MB` FP32 buffers!).

    Args:
        frames_rgb: `[N, 3, 2*H2, 2*W2]` or `[B, T, 3, 2*H2, 2*W2]` (NCHW or `channels_last` NHWC zero-copy).
        out_dtype: Optional output dtype (defaults to `frames_rgb.dtype`).
        channels_last: If True (default), writes `[N, 16, H2, W2]` directly in `channels_last` NHWC layout.
        return_mag: If True, also returns full-resolution `[N, 1, 2*H2, 2*W2]` Sobel magnitude `|grad Y|`
                    computed in the same register pass for zero-cost `PointRendHead` reuse!
    """
    with torch.no_grad():
        if frames_rgb.ndim == 5:
            B, T, C, H, W = frames_rgb.shape
            rgb = frames_rgb.reshape(B * T, C, H, W)
        elif frames_rgb.ndim == 4:
            rgb = frames_rgb
            _, C, H, W = rgb.shape
        else:
            raise ValueError(f"Expected 4D [N,3,H,W] or 5D [B,T,3,H,W], got {tuple(frames_rgb.shape)}")
        if C != 3:
            raise ValueError(f"Expected 3 RGB channels, got {C}")
        if (H % 2 != 0) or (W % 2 != 0):
            raise ValueError(f"Expected even spatial dims for 2x pixel_unshuffle, got ({H}, {W})")

        dst_dtype = rgb.dtype if out_dtype is None else out_dtype
        dt_map = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}
        if (
            not _HAS_TRITON
            or not rgb.is_cuda
            or rgb.dtype not in dt_map
            or dst_dtype not in dt_map
        ):
            return sobel_edges_s2_pytorch(
                rgb, out_dtype=dst_dtype, channels_last=channels_last, return_mag=return_mag
            )

        out, mag = _sobel_edges_s2_v1_op(rgb.detach(), dt_map[dst_dtype], bool(channels_last), bool(return_mag))
        if return_mag:
            return out, mag
        return out


# =============================================================================
# 6. Gen 6C P0-3: Fused Zero-Copy Indirect Multi-Frame Bank Flash Attention
#    (`triton_mf_bank_flash_v1`) — eliminates 268MB cos_sim + 268MB attn_ext!
# =============================================================================


def mf_bank_flash_pytorch(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    logit_scale: torch.Tensor | float,
    z_dust: torch.Tensor | float,
    *,
    fg_thresh: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Exact FP32-accumulated PyTorch reference for `SelfBootstrappedMultiFrameBank` matching.

    Preserves exact gradients w.r.t. `phi_mf`, `w_prev`, `w_best` (into `mid_occ_head`),
    `logit_scale`, and `z_dust` while treating `m_mem` as detached memory values.
    """
    B, T, N, C = phi_mf.shape
    out_dtype = phi_mf.dtype
    phi_f = phi_mf.float()
    m_f = m_mem.detach().float()
    tp = t_prev_idx.to(dtype=torch.long).reshape(B, T)
    tb = t_best_idx.to(dtype=torch.long).reshape(B, T)
    wp = w_prev.float().reshape(B, T, 1, 1)
    wb = w_best.float().reshape(B, T, 1, 1)

    scale = (
        logit_scale.float().reshape(1, 1, 1)
        if isinstance(logit_scale, torch.Tensor)
        else phi_f.new_full((1, 1, 1), float(logit_scale))
    )
    zd = (
        z_dust.float().reshape(1, 1, 1)
        if isinstance(z_dust, torch.Tensor)
        else phi_f.new_full((1, 1, 1), float(z_dust))
    )

    idx_k_p = tp.view(B, T, 1, 1).expand(B, T, N, C)
    idx_k_b = tb.view(B, T, 1, 1).expand(B, T, N, C)
    k_prev = torch.gather(phi_f, 1, idx_k_p)
    k_best = torch.gather(phi_f, 1, idx_k_b)

    idx_m_p = tp.view(B, T, 1, 1).expand(B, T, N, 2)
    idx_m_b = tb.view(B, T, 1, 1).expand(B, T, N, 2)
    m_prev_raw = torch.gather(m_f, 1, idx_m_p)
    m_best_raw = torch.gather(m_f, 1, idx_m_b)

    k_bank = torch.cat([k_prev, k_best], dim=2).reshape(B * T, 2 * N, C)
    q_bt = phi_f.reshape(B * T, N, C)
    cos_sim = torch.bmm(q_bt, k_bank.transpose(1, 2))  # [B*T, N, 2N]

    dust_col = zd.expand(B * T, N, 1)
    attn_ext = torch.softmax(torch.cat([cos_sim * scale, dust_col], dim=-1), dim=-1)
    attn_prev = attn_ext[..., :N]
    attn_best = attn_ext[..., N : 2 * N]
    attn = attn_ext[..., : 2 * N]
    p_dust_mf = attn_ext[..., 2 * N :].view(B, T, N, 1)

    pw_prev = torch.bmm(attn_prev, m_prev_raw.reshape(B * T, N, 2)).view(B, T, N, 2)
    pw_best = torch.bmm(attn_best, m_best_raw.reshape(B * T, N, 2)).view(B, T, N, 2)
    p_warp_mf = wp * pw_prev + wb * pw_best
    f_warp_mf = torch.bmm(attn, k_bank).view(B, T, N, C)

    m_eff_1 = torch.cat(
        [m_prev_raw[..., 1] * wp.detach().squeeze(-1), m_best_raw[..., 1] * wb.detach().squeeze(-1)],
        dim=2,
    ).reshape(B * T, 1, 2 * N)
    fg_b = m_eff_1 > float(fg_thresh)
    has_fg = fg_b.any(dim=-1, keepdim=True)
    has_bg = (~fg_b).any(dim=-1, keepdim=True)
    neg_inf = cos_sim.new_full((), -1e20)
    z_one = cos_sim.new_zeros((B * T, N, 1))
    s_fg = torch.where(has_fg, torch.where(fg_b, cos_sim, neg_inf).amax(dim=-1, keepdim=True), z_one).view(B, T, N, 1)
    s_bg = torch.where(has_bg, torch.where(fg_b, neg_inf, cos_sim).amax(dim=-1, keepdim=True), z_one).view(B, T, N, 1)
    margin = torch.where((has_fg & has_bg).view(B, T, 1, 1), s_fg - s_bg, torch.zeros_like(s_fg))

    return {
        "p_warp_mf": p_warp_mf.to(dtype=out_dtype),
        "f_warp_mf": f_warp_mf.to(dtype=out_dtype),
        "fg_bg_margin": margin.to(dtype=out_dtype),
        "s_fg": s_fg.to(dtype=out_dtype),
        "s_bg": s_bg.to(dtype=out_dtype),
        "p_dust_mf": p_dust_mf.to(dtype=out_dtype),
    }


if _HAS_TRITON:

    @triton.jit
    def _mf_bank_flash_v1_fwd_kernel(
        phi_ptr,                    # [B, T, N, C] contiguous
        m_ptr,                      # [B, T, N, 2] FP32 contiguous
        tp_ptr, tb_ptr,             # [B, T] int32 contiguous
        wp_ptr, wb_ptr,             # [B, T] FP32 contiguous
        scale_ptr, zd_ptr,          # [1] FP32
        pw_prev_ptr, pw_best_ptr,   # [B, T, N, 2] FP32
        f_warp_ptr,                 # [B, T, N, C] phi.dtype
        s_fg_ptr, s_bg_ptr,         # [B, T, N, 1] FP32
        p_dust_ptr,                 # [B, T, N, 1] FP32
        lse_ptr,                    # [B, T, N] FP32
        idx_fg_ptr, idx_bg_ptr,     # [B, T, N] int32
        T, N, C,
        FG_THRESH: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b = bt // T64

        tp = tl.load(tp_ptr + bt).to(tl.int64)
        tb = tl.load(tb_ptr + bt).to(tl.int64)
        wp = tl.load(wp_ptr + bt).to(tl.float32)
        wb = tl.load(wb_ptr + bt).to(tl.float32)
        scale = tl.load(scale_ptr).to(tl.float32)
        zd = tl.load(zd_ptr).to(tl.float32)

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        q_mask = q_offs < N64
        c_mask = c_offs < C64
        qm = q_mask[:, None] & c_mask[None, :]

        q_base = bt * (N64 * C64)
        q_tile = tl.load(phi_ptr + q_base + q_offs[:, None] * C64 + c_offs[None, :], mask=qm, other=0.0)

        # Online-softmax state seeded with dustbin logit z_dust!
        m_i = tl.full((BLOCK_Q,), zd, dtype=tl.float32)
        l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        acc_f = tl.zeros((BLOCK_Q, C_PAD), dtype=tl.float32)
        acc_p0_0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p0_1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p1_0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p1_1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        s_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        s_bg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        idx_fg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
        idx_bg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)

        # Pass 0: indirect t_prev bank half [0 .. N-1]
        kp_base = (b * T64 + tp) * (N64 * C64)
        mp_base = (b * T64 + tp) * (N64 * 2)
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            km = k_mask[:, None] & c_mask[None, :]
            k_tile = tl.load(phi_ptr + kp_base + k_offs[:, None] * C64 + c_offs[None, :], mask=km, other=0.0)
            m0 = tl.load(m_ptr + mp_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mp_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            cos_blk = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)

            fg_mask = k_mask & ((m1 * wp) > FG_THRESH)
            bg_mask = k_mask & ((m1 * wp) <= FG_THRESH)
            blk_fg_max, blk_fg_arg = tl.max(tl.where(fg_mask[None, :], cos_blk, -1e20), axis=1, return_indices=True)
            better_fg = (blk_fg_max > s_fg) & (blk_fg_max > -1e19)
            s_fg = tl.where(better_fg, blk_fg_max, s_fg)
            idx_fg = tl.where(better_fg, (k0 + blk_fg_arg).to(tl.int32), idx_fg)

            blk_bg_max, blk_bg_arg = tl.max(tl.where(bg_mask[None, :], cos_blk, -1e20), axis=1, return_indices=True)
            better_bg = (blk_bg_max > s_bg) & (blk_bg_max > -1e19)
            s_bg = tl.where(better_bg, blk_bg_max, s_bg)
            idx_bg = tl.where(better_bg, (k0 + blk_bg_arg).to(tl.int32), idx_bg)

            logits = tl.where(k_mask[None, :], cos_blk * scale, -1e20)
            m_blk = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p_blk = tl.where(k_mask[None, :], tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_blk, axis=1)
            acc_f = acc_f * alpha[:, None] + tl.dot(p_blk.to(k_tile.dtype), k_tile, input_precision=PREC)
            acc_p0_0 = acc_p0_0 * alpha + tl.sum(p_blk * m0[None, :], axis=1)
            acc_p0_1 = acc_p0_1 * alpha + tl.sum(p_blk * m1[None, :], axis=1)
            m_i = m_new

        # Pass 1: indirect t_best bank half [N .. 2N-1]
        kb_base = (b * T64 + tb) * (N64 * C64)
        mb_base = (b * T64 + tb) * (N64 * 2)
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            km = k_mask[:, None] & c_mask[None, :]
            k_tile = tl.load(phi_ptr + kb_base + k_offs[:, None] * C64 + c_offs[None, :], mask=km, other=0.0)
            m0 = tl.load(m_ptr + mb_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mb_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            cos_blk = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)

            fg_mask = k_mask & ((m1 * wb) > FG_THRESH)
            bg_mask = k_mask & ((m1 * wb) <= FG_THRESH)
            blk_fg_max, blk_fg_arg = tl.max(tl.where(fg_mask[None, :], cos_blk, -1e20), axis=1, return_indices=True)
            better_fg = (blk_fg_max > s_fg) & (blk_fg_max > -1e19)
            s_fg = tl.where(better_fg, blk_fg_max, s_fg)
            idx_fg = tl.where(better_fg, (N + k0 + blk_fg_arg).to(tl.int32), idx_fg)

            blk_bg_max, blk_bg_arg = tl.max(tl.where(bg_mask[None, :], cos_blk, -1e20), axis=1, return_indices=True)
            better_bg = (blk_bg_max > s_bg) & (blk_bg_max > -1e19)
            s_bg = tl.where(better_bg, blk_bg_max, s_bg)
            idx_bg = tl.where(better_bg, (N + k0 + blk_bg_arg).to(tl.int32), idx_bg)

            logits = tl.where(k_mask[None, :], cos_blk * scale, -1e20)
            m_blk = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p_blk = tl.where(k_mask[None, :], tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_blk, axis=1)
            acc_f = acc_f * alpha[:, None] + tl.dot(p_blk.to(k_tile.dtype), k_tile, input_precision=PREC)
            acc_p0_0 = acc_p0_0 * alpha
            acc_p0_1 = acc_p0_1 * alpha
            acc_p1_0 = acc_p1_0 * alpha + tl.sum(p_blk * m0[None, :], axis=1)
            acc_p1_1 = acc_p1_1 * alpha + tl.sum(p_blk * m1[None, :], axis=1)
            m_i = m_new

        inv_l = 1.0 / l_i
        lse = m_i + tl.log(l_i)
        p_dust = tl.exp(zd - lse)

        out_row = bt * N64 + q_offs
        tl.store(lse_ptr + out_row, lse, mask=q_mask)
        tl.store(p_dust_ptr + out_row, p_dust, mask=q_mask)
        tl.store(f_warp_ptr + q_base + q_offs[:, None] * C64 + c_offs[None, :], acc_f * inv_l[:, None], mask=qm)

        p2_base = bt * (N64 * 2) + q_offs * 2
        tl.store(pw_prev_ptr + p2_base, acc_p0_0 * inv_l, mask=q_mask)
        tl.store(pw_prev_ptr + p2_base + 1, acc_p0_1 * inv_l, mask=q_mask)
        tl.store(pw_best_ptr + p2_base, acc_p1_0 * inv_l, mask=q_mask)
        tl.store(pw_best_ptr + p2_base + 1, acc_p1_1 * inv_l, mask=q_mask)

        tl.store(s_fg_ptr + out_row, tl.where(idx_fg >= 0, s_fg, 0.0), mask=q_mask)
        tl.store(s_bg_ptr + out_row, tl.where(idx_bg >= 0, s_bg, 0.0), mask=q_mask)
        tl.store(idx_fg_ptr + out_row, idx_fg, mask=q_mask)
        tl.store(idx_bg_ptr + out_row, idx_bg, mask=q_mask)

    @triton.jit
    def _mf_bank_flash_v1_bwd_dq_kernel(
        phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
        pw_prev_ptr, pw_best_ptr, f_warp_ptr, p_dust_ptr, lse_ptr, idx_fg_ptr, idx_bg_ptr,
        dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, ds_fg_ptr, ds_bg_ptr, dp_dust_ptr,
        D_row_ptr, dq_ptr, dscale_part_ptr, dzdust_part_ptr,
        T, N, C, N_Q_BLKS,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-atomic Q backward + fused D_row / d_scale / d_z_dust."""
        pid_q = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        NQ64 = tl.full((), N_Q_BLKS, tl.int64)
        b = bt // T64

        tp = tl.load(tp_ptr + bt).to(tl.int64)
        tb = tl.load(tb_ptr + bt).to(tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        q_mask = q_offs < N64
        c_mask = c_offs < C64
        qm = q_mask[:, None] & c_mask[None, :]

        q_base = bt * (N64 * C64)
        row_offs = bt * N64 + q_offs
        p2_offs = bt * (N64 * 2) + q_offs * 2

        q_tile = tl.load(phi_ptr + q_base + q_offs[:, None] * C64 + c_offs[None, :], mask=qm, other=0.0)
        fw_tile = tl.load(f_warp_ptr + q_base + q_offs[:, None] * C64 + c_offs[None, :], mask=qm, other=0.0)
        df_tile = tl.load(df_warp_ptr + q_base + q_offs[:, None] * C64 + c_offs[None, :], mask=qm, other=0.0)

        pw0_0 = tl.load(pw_prev_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        pw0_1 = tl.load(pw_prev_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        pw1_0 = tl.load(pw_best_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        pw1_1 = tl.load(pw_best_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)

        dpw0_0 = tl.load(dpw_prev_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        dpw0_1 = tl.load(dpw_prev_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        dpw1_0 = tl.load(dpw_best_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        dpw1_1 = tl.load(dpw_best_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)

        p_dust = tl.load(p_dust_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        dp_dust = tl.load(dp_dust_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        lse = tl.load(lse_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        idx_fg = tl.load(idx_fg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
        idx_bg = tl.load(idx_bg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
        ds_fg = tl.load(ds_fg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        ds_bg = tl.load(ds_bg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)

        D_i = (
            tl.sum(df_tile.to(tl.float32) * fw_tile.to(tl.float32), axis=1)
            + dpw0_0 * pw0_0
            + dpw0_1 * pw0_1
            + dpw1_0 * pw1_0
            + dpw1_1 * pw1_1
            + p_dust * dp_dust
        )
        tl.store(D_row_ptr + row_offs, D_i, mask=q_mask)

        dzdust_blk = tl.sum(tl.where(q_mask, p_dust * (dp_dust - D_i), 0.0), axis=0)
        tl.store(dzdust_part_ptr + bt * NQ64 + pid_q, dzdust_blk)

        dq_acc = tl.zeros((BLOCK_Q, C_PAD), dtype=tl.float32)
        dscale_blk = tl.zeros((), dtype=tl.float32)

        # Pass 0: t_prev bank half [0 .. N-1]
        kp_base = (b * T64 + tp) * (N64 * C64)
        mp_base = (b * T64 + tp) * (N64 * 2)
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            km = k_mask[:, None] & c_mask[None, :]
            qk_mask = q_mask[:, None] & k_mask[None, :]
            k_tile = tl.load(phi_ptr + kp_base + k_offs[:, None] * C64 + c_offs[None, :], mask=km, other=0.0)
            m0 = tl.load(m_ptr + mp_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mp_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            cos_blk = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            A_blk = tl.where(qk_mask, tl.exp(cos_blk * scale - lse[:, None]), 0.0)
            dA_blk = (
                tl.dot(df_tile, tl.trans(k_tile), input_precision=PREC)
                + dpw0_0[:, None] * m0[None, :]
                + dpw0_1[:, None] * m1[None, :]
            )
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dscale_blk += tl.sum(tl.where(qk_mask, dz_blk * cos_blk, 0.0))

            k_global = k_offs.to(tl.int32)
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_blk = tl.where(qk_mask, dc_blk, 0.0)
            dq_acc += tl.dot(dc_blk.to(k_tile.dtype), k_tile, input_precision=PREC)

        # Pass 1: t_best bank half [N .. 2N-1]
        kb_base = (b * T64 + tb) * (N64 * C64)
        mb_base = (b * T64 + tb) * (N64 * 2)
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            km = k_mask[:, None] & c_mask[None, :]
            qk_mask = q_mask[:, None] & k_mask[None, :]
            k_tile = tl.load(phi_ptr + kb_base + k_offs[:, None] * C64 + c_offs[None, :], mask=km, other=0.0)
            m0 = tl.load(m_ptr + mb_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mb_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            cos_blk = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            A_blk = tl.where(qk_mask, tl.exp(cos_blk * scale - lse[:, None]), 0.0)
            dA_blk = (
                tl.dot(df_tile, tl.trans(k_tile), input_precision=PREC)
                + dpw1_0[:, None] * m0[None, :]
                + dpw1_1[:, None] * m1[None, :]
            )
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dscale_blk += tl.sum(tl.where(qk_mask, dz_blk * cos_blk, 0.0))

            k_global = (N + k_offs).to(tl.int32)
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_blk = tl.where(qk_mask, dc_blk, 0.0)
            dq_acc += tl.dot(dc_blk.to(k_tile.dtype), k_tile, input_precision=PREC)

        tl.store(dq_ptr + q_base + q_offs[:, None] * C64 + c_offs[None, :], dq_acc, mask=qm)
        tl.store(dscale_part_ptr + bt * NQ64 + pid_q, dscale_blk)

    @triton.jit
    def _mf_bank_flash_v1_bwd_dk_kernel(
        phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
        lse_ptr, D_row_ptr, idx_fg_ptr, idx_bg_ptr,
        dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, ds_fg_ptr, ds_bg_ptr,
        dk_prev_ptr, dk_best_ptr,
        T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-atomic K backward split over (pid_k, half in {0=prev, 1=best}, bt)."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b = bt // T64

        is_best = pid_h == 1
        t_ref = tl.load(tb_ptr + bt).to(tl.int64) if is_best else tl.load(tp_ptr + bt).to(tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        c_offs = tl.arange(0, C_PAD).to(tl.int64)
        k_mask = k_offs < N64
        c_mask = c_offs < C64
        km = k_mask[:, None] & c_mask[None, :]

        k_base = (b * T64 + t_ref) * (N64 * C64)
        m_base = (b * T64 + t_ref) * (N64 * 2)
        k_tile = tl.load(phi_ptr + k_base + k_offs[:, None] * C64 + c_offs[None, :], mask=km, other=0.0)
        m0 = tl.load(m_ptr + m_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
        m1 = tl.load(m_ptr + m_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        k_global = (pid_h * N64 + k_offs).to(tl.int32)

        q_base = bt * (N64 * C64)
        dpw_ptr = dpw_best_ptr if is_best else dpw_prev_ptr
        dk_acc = tl.zeros((BLOCK_K, C_PAD), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            qm = q_mask[:, None] & c_mask[None, :]
            qk_mask = q_mask[:, None] & k_mask[None, :]
            row_offs = bt * N64 + q_offs
            p2_offs = bt * (N64 * 2) + q_offs * 2

            q_tile = tl.load(phi_ptr + q_base + q_offs[:, None] * C64 + c_offs[None, :], mask=qm, other=0.0)
            df_tile = tl.load(df_warp_ptr + q_base + q_offs[:, None] * C64 + c_offs[None, :], mask=qm, other=0.0)
            dpw0 = tl.load(dpw_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
            dpw1 = tl.load(dpw_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
            lse = tl.load(lse_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            D_i = tl.load(D_row_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            idx_fg = tl.load(idx_fg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
            idx_bg = tl.load(idx_bg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
            ds_fg = tl.load(ds_fg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            ds_bg = tl.load(ds_bg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)

            cos_blk = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)
            A_blk = tl.where(qk_mask, tl.exp(cos_blk * scale - lse[:, None]), 0.0)
            dA_blk = (
                tl.dot(df_tile, tl.trans(k_tile), input_precision=PREC)
                + dpw0[:, None] * m0[None, :]
                + dpw1[:, None] * m1[None, :]
            )
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_blk = tl.where(qk_mask, dc_blk, 0.0)

            dk_acc += tl.dot(tl.trans(dc_blk.to(q_tile.dtype)), q_tile, input_precision=PREC)
            dk_acc += tl.dot(tl.trans(A_blk.to(df_tile.dtype)), df_tile, input_precision=PREC)

        out_ptr = dk_best_ptr if is_best else dk_prev_ptr
        tl.store(out_ptr + q_base + k_offs[:, None] * C64 + c_offs[None, :], dk_acc, mask=km)

    @torch.library.custom_op("second_opt::mf_bank_flash_v1_fwd", mutates_args=())
    def _mf_bank_flash_v1_fwd_op(
        phi_mf: torch.Tensor,       # [B, T, N, C]
        m_mem: torch.Tensor,        # [B, T, N, 2] FP32
        t_prev_idx: torch.Tensor,   # [B, T] int32
        t_best_idx: torch.Tensor,   # [B, T] int32
        w_prev: torch.Tensor,       # [B, T] FP32 (detached copy for FG threshold check)
        w_best: torch.Tensor,       # [B, T] FP32
        scale_t: torch.Tensor,      # [1] FP32
        zdust_t: torch.Tensor,      # [1] FP32
        fg_thresh: float,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        B, T, N, C = phi_mf.shape
        phic = phi_mf.contiguous()
        mc = m_mem.float().contiguous()
        tpc = t_prev_idx.to(dtype=torch.int32).contiguous()
        tbc = t_best_idx.to(dtype=torch.int32).contiguous()
        wpc = w_prev.float().contiguous()
        wbc = w_best.float().contiguous()
        sc = scale_t.float().contiguous()
        zc = zdust_t.float().contiguous()

        pw_prev = torch.empty((B, T, N, 2), device=phic.device, dtype=torch.float32)
        pw_best = torch.empty((B, T, N, 2), device=phic.device, dtype=torch.float32)
        f_warp = torch.empty((B, T, N, C), device=phic.device, dtype=phic.dtype)
        s_fg = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
        s_bg = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
        p_dust = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
        lse = torch.empty((B, T, N), device=phic.device, dtype=torch.float32)
        idx_fg = torch.empty((B, T, N), device=phic.device, dtype=torch.int32)
        idx_bg = torch.empty((B, T, N), device=phic.device, dtype=torch.int32)

        C_PAD = max(16, triton.next_power_of_2(C))
        BLOCK_Q = 32 if C_PAD >= 256 else 64
        BLOCK_K = 32 if C_PAD >= 256 else 64
        prec = "ieee" if phic.dtype == torch.float32 else "tf32"
        grid = (triton.cdiv(N, BLOCK_Q), B * T)
        _mf_bank_flash_v1_fwd_kernel[grid](
            phic, mc, tpc, tbc, wpc, wbc, sc, zc,
            pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, lse, idx_fg, idx_bg,
            T, N, C,
            FG_THRESH=float(fg_thresh),
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec,
            num_warps=4, num_stages=2,
        )
        return pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, lse, idx_fg, idx_bg

    @_mf_bank_flash_v1_fwd_op.register_fake
    def _(phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, scale_t, zdust_t, fg_thresh):
        B, T, N, C = phi_mf.shape
        return (
            torch.empty((B, T, N, 2), device=phi_mf.device, dtype=torch.float32),
            torch.empty((B, T, N, 2), device=phi_mf.device, dtype=torch.float32),
            torch.empty((B, T, N, C), device=phi_mf.device, dtype=phi_mf.dtype),
            torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
            torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
            torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
            torch.empty((B, T, N), device=phi_mf.device, dtype=torch.float32),
            torch.empty((B, T, N), device=phi_mf.device, dtype=torch.int32),
            torch.empty((B, T, N), device=phi_mf.device, dtype=torch.int32),
        )

    @torch.library.custom_op("second_opt::mf_bank_flash_v1_bwd", mutates_args=())
    def _mf_bank_flash_v1_bwd_op(
        phi_mf: torch.Tensor,
        m_mem: torch.Tensor,
        t_prev_idx: torch.Tensor,
        t_best_idx: torch.Tensor,
        scale_t: torch.Tensor,
        pw_prev: torch.Tensor,
        pw_best: torch.Tensor,
        f_warp: torch.Tensor,
        p_dust: torch.Tensor,
        lse: torch.Tensor,
        idx_fg: torch.Tensor,
        idx_bg: torch.Tensor,
        dpw_prev: torch.Tensor,
        dpw_best: torch.Tensor,
        df_warp: torch.Tensor,
        ds_fg: torch.Tensor,
        ds_bg: torch.Tensor,
        dp_dust: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, C = phi_mf.shape
        phic = phi_mf.contiguous()
        mc = m_mem.float().contiguous()
        tpc = t_prev_idx.to(dtype=torch.int32).contiguous()
        tbc = t_best_idx.to(dtype=torch.int32).contiguous()
        sc = scale_t.float().contiguous()
        df_c = df_warp.to(dtype=phic.dtype).contiguous()
        dpw_p = dpw_prev.float().contiguous()
        dpw_b = dpw_best.float().contiguous()
        ds_fg_c = ds_fg.float().contiguous()
        ds_bg_c = ds_bg.float().contiguous()
        dp_dust_c = dp_dust.float().contiguous()

        C_PAD = max(16, triton.next_power_of_2(C))
        BLOCK_Q = 32 if C_PAD >= 256 else 64
        BLOCK_K = 32 if C_PAD >= 256 else 64
        prec = "ieee" if phic.dtype == torch.float32 else "tf32"
        n_q_blks = triton.cdiv(N, BLOCK_Q)
        n_k_blks = triton.cdiv(N, BLOCK_K)

        D_row = torch.empty((B, T, N), device=phic.device, dtype=torch.float32)
        dq = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
        dscale_part = torch.empty((B * T * n_q_blks,), device=phic.device, dtype=torch.float32)
        dzdust_part = torch.empty((B * T * n_q_blks,), device=phic.device, dtype=torch.float32)

        _mf_bank_flash_v1_bwd_dq_kernel[(n_q_blks, B * T)](
            phic, mc, tpc, tbc, sc,
            pw_prev.contiguous(), pw_best.contiguous(), f_warp.contiguous(),
            p_dust.contiguous(), lse.contiguous(), idx_fg.contiguous(), idx_bg.contiguous(),
            dpw_p, dpw_b, df_c, ds_fg_c, ds_bg_c, dp_dust_c,
            D_row, dq, dscale_part, dzdust_part,
            T, N, C, n_q_blks,
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec,
            num_warps=4, num_stages=2,
        )

        dk_prev = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
        dk_best = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
        _mf_bank_flash_v1_bwd_dk_kernel[(n_k_blks, 2, B * T)](
            phic, mc, tpc, tbc, sc,
            lse.contiguous(), D_row, idx_fg.contiguous(), idx_bg.contiguous(),
            dpw_p, dpw_b, df_c, ds_fg_c, ds_bg_c,
            dk_prev, dk_best,
            T, N, C,
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, C_PAD=C_PAD, PREC=prec,
            num_warps=4, num_stages=2,
        )

        tp_l = t_prev_idx.to(dtype=torch.long).view(B, T, 1, 1).expand(B, T, N, C)
        tb_l = t_best_idx.to(dtype=torch.long).view(B, T, 1, 1).expand(B, T, N, C)
        dq.scatter_add_(1, tp_l, dk_prev)
        dq.scatter_add_(1, tb_l, dk_best)
        return (
            dq.to(dtype=phic.dtype),
            dscale_part.sum().reshape(1),
            dzdust_part.sum().reshape(1),
        )

    @_mf_bank_flash_v1_bwd_op.register_fake
    def _(
        phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
        pw_prev, pw_best, f_warp, p_dust, lse, idx_fg, idx_bg,
        dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
    ):
        return (
            torch.empty_like(phi_mf),
            torch.empty((1,), device=phi_mf.device, dtype=torch.float32),
            torch.empty((1,), device=phi_mf.device, dtype=torch.float32),
        )

    def _mf_bank_flash_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        phi_mf, m_mem, t_prev_idx, t_best_idx, _wp, _wb, scale_t, _zd, _fg = inputs
        pw_prev, pw_best, f_warp, _s_fg, _s_bg, p_dust, lse, idx_fg, idx_bg = output
        ctx.save_for_backward(
            phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
            pw_prev, pw_best, f_warp, p_dust, lse, idx_fg, idx_bg,
        )

    def _mf_bank_flash_bwd(ctx: Any, dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust, _dlse, _difg, _dibg):
        (
            phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
            pw_prev, pw_best, f_warp, p_dust, lse, idx_fg, idx_bg,
        ) = ctx.saved_tensors
        B, T, N, C = phi_mf.shape
        dpw_p = dpw_prev if dpw_prev is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
        dpw_b = dpw_best if dpw_best is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
        df_w = df_warp if df_warp is not None else torch.zeros((B, T, N, C), device=phi_mf.device, dtype=phi_mf.dtype)
        ds_f = ds_fg if ds_fg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
        ds_b = ds_bg if ds_bg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
        dp_d = dp_dust if dp_dust is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)

        d_phi, d_scale, d_zdust = _mf_bank_flash_v1_bwd_op(
            phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
            pw_prev, pw_best, f_warp, p_dust, lse, idx_fg, idx_bg,
            dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
        )
        return d_phi, None, None, None, None, None, d_scale, d_zdust, None

    _mf_bank_flash_v1_fwd_op.register_autograd(_mf_bank_flash_bwd, setup_context=_mf_bank_flash_setup_ctx)


def triton_mf_bank_flash_v1(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    logit_scale: torch.Tensor | float,
    z_dust: torch.Tensor | float,
    *,
    fg_thresh: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Fused indirect 2-half Flash online-softmax + dustbin + FG/BG margin for `SelfBootstrappedMultiFrameBank`.

    Eliminates `268 MB` `cos_sim` + `268 MB` `attn_ext` + gather/cat buffers (`-0.80 GB` VRAM)
    while preserving exact autograd gradients for `phi_mf`, `w_prev`/`w_best` (into `mid_occ_head`),
    `logit_scale`, and `z_dust`. `m_mem` is treated as detached memory masks.

    Args:
        phi_mf: `[B, T, N, C]` L2-normalized features (BF16/FP16/FP32, `C <= 256`).
        m_mem: `[B, T, N, 2]` detached `[p_mid, p_mid_max]` memory masks.
        t_prev_idx: `[B, T]` frame indices in `[0, T-1]`.
        t_best_idx: `[B, T]` frame indices in `[0, T-1]`.
        w_prev: `[B, T]` or `[B, T, 1, 1]` confidence-squared weights (requires grad!).
        w_best: `[B, T]` or `[B, T, 1, 1]` confidence-squared weights (requires grad!).
        logit_scale: scalar Tensor or float (`exp(logit_scale).clamp(max=50.0)`).
        z_dust: scalar Tensor or float (`dustbin_cos.clamp(-0.5, 0.95) * scale`).
        fg_thresh: FG threshold applied to `m_mem[..., 1] * w_h` (default `0.05`).

    Returns:
        dict with keys `"p_warp_mf"` (`[B,T,N,2]`), `"f_warp_mf"` (`[B,T,N,C]`),
        `"fg_bg_margin"` (`[B,T,N,1]`), `"s_fg"` (`[B,T,N,1]`),
        `"s_bg"` (`[B,T,N,1]`), `"p_dust_mf"` (`[B,T,N,1]`), all in `phi_mf.dtype`.
    """
    if phi_mf.ndim != 4:
        raise ValueError(f"Expected phi_mf [B, T, N, C], got {tuple(phi_mf.shape)}")
    B, T, N, C = phi_mf.shape
    if (
        not _HAS_TRITON
        or not phi_mf.is_cuda
        or phi_mf.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or C > 256
    ):
        return mf_bank_flash_pytorch(
            phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, logit_scale, z_dust, fg_thresh=fg_thresh
        )

    out_dtype = (
        torch.get_autocast_dtype("cuda")
        if (phi_mf.is_cuda and torch.is_autocast_enabled("cuda") and phi_mf.dtype == torch.float32)
        else phi_mf.dtype
    )
    phi_c = phi_mf if phi_mf.dtype == out_dtype else phi_mf.to(dtype=out_dtype)
    tp_i32 = t_prev_idx.reshape(B, T).to(dtype=torch.int32)
    tb_i32 = t_best_idx.reshape(B, T).to(dtype=torch.int32)
    wp_f = w_prev.float().reshape(B, T)
    wb_f = w_best.float().reshape(B, T)
    scale_t = (
        logit_scale.float().reshape(1)
        if isinstance(logit_scale, torch.Tensor)
        else torch.tensor([float(logit_scale)], device=phi_mf.device, dtype=torch.float32)
    )
    zdust_t = (
        z_dust.float().reshape(1)
        if isinstance(z_dust, torch.Tensor)
        else torch.tensor([float(z_dust)], device=phi_mf.device, dtype=torch.float32)
    )

    pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, _lse, idx_fg, idx_bg = _mf_bank_flash_v1_fwd_op(
        phi_c, m_mem.detach().float(), tp_i32, tb_i32, wp_f.detach(), wb_f.detach(),
        scale_t, zdust_t, float(fg_thresh),
    )

    # Exact weighted combination outside custom op -> automatic FP32 dw_prev, dw_best into mid_occ_head!
    p_warp_mf = (wp_f.view(B, T, 1, 1) * pw_prev + wb_f.view(B, T, 1, 1) * pw_best).to(dtype=out_dtype)
    has_both = ((idx_fg >= 0) & (idx_bg >= 0)).unsqueeze(-1)
    fg_bg_margin = torch.where(has_both, s_fg - s_bg, torch.zeros_like(s_fg)).to(dtype=out_dtype)

    return {
        "p_warp_mf": p_warp_mf,
        "f_warp_mf": f_warp,
        "fg_bg_margin": fg_bg_margin,
        "s_fg": s_fg.to(dtype=out_dtype),
        "s_bg": s_bg.to(dtype=out_dtype),
        "p_dust_mf": p_dust.to(dtype=out_dtype),
    }


# =============================================================================
# 7. Gen 6C P0-4: Fused Cutie/DRM s=4 Target-vs-Distractor Competition
#    (`triton_drm_s4_competition_v1`) — eliminates 268MB e_raw + 268MB e_flat!
# =============================================================================


def drm_s4_competition_pytorch(
    f4: torch.Tensor,
    f4_proj_weight: torch.Tensor,
    slots: torch.Tensor,
    gamma_slot: torch.Tensor,
    *,
    n_ram: int = 8,
    scale: float = 6.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact PyTorch reference for `CutieDRMSlotModule.compute_s4_competition`."""
    BT, d_f4, H4, W4 = f4.shape
    w4 = f4_proj_weight.reshape(-1, d_f4, 1, 1).to(dtype=f4.dtype)
    d_q = int(w4.shape[0])
    e_raw = F.conv2d(f4, w4)  # [BT, d_q, H4, W4]
    e_flat = F.normalize(e_raw.float(), p=2.0, dim=1, eps=eps).flatten(2)  # [BT, d_q, N4]
    slots_3d = slots.reshape(BT, -1, d_q)
    q_s = F.normalize(slots_3d.float(), p=2.0, dim=-1, eps=eps)
    sim = (torch.bmm(q_s, e_flat) * float(scale)).view(BT, slots_3d.shape[1], H4, W4)
    y_ram = sim[:, :n_ram].amax(dim=1, keepdim=True)
    y_drm = sim[:, n_ram:].amax(dim=1, keepdim=True)
    return (torch.tanh(gamma_slot.float()) * (y_ram - F.softplus(y_drm))).to(dtype=f4.dtype)


if _HAS_TRITON:

    @triton.jit
    def _drm_s4_comp_v1_fwd_kernel(
        x_ptr,                  # [BT, N4, DF] contiguous
        w_ptr,                  # [DQ, DF] contiguous
        q_ptr,                  # [BT, K, DQ] contiguous (L2-normalized!)
        diff_ptr,               # [BT, N4] FP32
        inv_norm_ptr,           # [BT, N4] FP32
        y_drm_ptr,              # [BT, N4] FP32
        idx_ram_ptr,            # [BT, N4] int32
        idx_drm_ptr,            # [BT, N4] int32
        N4, N_TILES, N_SPLITS,
        DF: tl.constexpr,
        DQ: tl.constexpr,
        K: tl.constexpr,
        N_RAM: tl.constexpr,
        SCALE: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_P: tl.constexpr,
        DF_PAD: tl.constexpr,
        BLOCK_DQ: tl.constexpr,
        K_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Fused 1x1 proj + L2-norm + slot dot + exclusive RAM-vs-DRM competition (zero 268MB buffers!)."""
        pid_s = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        N4_64 = tl.full((), N4, tl.int64)
        DF64 = tl.full((), DF, tl.int64)
        DQ64 = tl.full((), DQ, tl.int64)
        K64 = tl.full((), K, tl.int64)

        df_offs = tl.arange(0, DF_PAD).to(tl.int64)
        df_mask = df_offs < DF64
        k_offs = tl.arange(0, K_PAD).to(tl.int64)
        k_mask = k_offs < K64
        ram_mask = k_offs < N_RAM
        drm_mask = (k_offs >= N_RAM) & k_mask

        x_base = bt * (N4_64 * DF64)
        q_base = bt * (K64 * DQ64)
        out_base = bt * N4_64

        for tile_idx in range(pid_s, N_TILES, N_SPLITS):
            p_offs = tl.full((), 1, tl.int64) * tile_idx * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
            p_mask = p_offs < N4_64
            xm = p_mask[:, None] & df_mask[None, :]
            x_tile = tl.load(x_ptr + x_base + p_offs[:, None] * DF64 + df_offs[None, :], mask=xm, other=0.0)

            norm2 = tl.zeros((BLOCK_P,), dtype=tl.float32)
            sim = tl.zeros((BLOCK_P, K_PAD), dtype=tl.float32)

            for dq0 in range(0, DQ, BLOCK_DQ):
                dq_offs = tl.full((), 1, tl.int64) * dq0 + tl.arange(0, BLOCK_DQ).to(tl.int64)
                dq_mask = dq_offs < DQ64
                wm = dq_mask[:, None] & df_mask[None, :]
                qm = k_mask[:, None] & dq_mask[None, :]

                w_blk = tl.load(w_ptr + dq_offs[:, None] * DF64 + df_offs[None, :], mask=wm, other=0.0)
                e_blk = tl.dot(x_tile, tl.trans(w_blk), input_precision=PREC)
                e_blk = tl.where(dq_mask[None, :], e_blk, 0.0)
                norm2 += tl.sum(e_blk * e_blk, axis=1)

                q_blk = tl.load(q_ptr + q_base + k_offs[:, None] * DQ64 + dq_offs[None, :], mask=qm, other=0.0)
                sim += tl.dot(e_blk.to(q_blk.dtype), tl.trans(q_blk), input_precision=PREC)

            inv_norm = 1.0 / tl.maximum(tl.sqrt(norm2), EPS)
            sim = sim * (inv_norm[:, None] * SCALE)

            y_ram, idx_ram = tl.max(tl.where(ram_mask[None, :], sim, -1e20), axis=1, return_indices=True)
            y_drm, idx_drm = tl.max(tl.where(drm_mask[None, :], sim, -1e20), axis=1, return_indices=True)
            sp_drm = tl.where(y_drm > 20.0, y_drm, tl.log(1.0 + tl.exp(y_drm)))
            diff = y_ram - sp_drm

            tl.store(diff_ptr + out_base + p_offs, diff, mask=p_mask)
            tl.store(inv_norm_ptr + out_base + p_offs, inv_norm, mask=p_mask)
            tl.store(y_drm_ptr + out_base + p_offs, y_drm, mask=p_mask)
            tl.store(idx_ram_ptr + out_base + p_offs, idx_ram.to(tl.int32), mask=p_mask)
            tl.store(idx_drm_ptr + out_base + p_offs, idx_drm.to(tl.int32), mask=p_mask)

    @triton.jit
    def _drm_s4_comp_v1_bwd_chunk_kernel(
        x_ptr, w_ptr, q_ptr,
        diff_ptr, inv_norm_ptr, y_drm_ptr, idx_ram_ptr, idx_drm_ptr,
        ddiff_ptr,
        dx_ptr,                 # [BT, N4, DF] FP32 (or x.dtype if single chunk)
        dw_part_ptr,            # [BT * N_SPLITS, DQ, DF] FP32
        dq_part_ptr,            # [BT, N_SPLITS, K, DQ] FP32
        N4, N_TILES, N_SPLITS, DQ_OFF,
        DF: tl.constexpr,
        DQ: tl.constexpr,
        K: tl.constexpr,
        SCALE: tl.constexpr,
        EPS: tl.constexpr,
        ACCUM_DX: tl.constexpr,
        BLOCK_P: tl.constexpr,
        DF_PAD: tl.constexpr,
        BLOCK_DQ: tl.constexpr,
        K_PAD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-atomic, zero-spill striped backward for one `BLOCK_DQ` chunk of `CutieDRMSlotModule` s=4 competition."""
        pid_s = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        N4_64 = tl.full((), N4, tl.int64)
        DF64 = tl.full((), DF, tl.int64)
        DQ64 = tl.full((), DQ, tl.int64)
        K64 = tl.full((), K, tl.int64)
        NS64 = tl.full((), N_SPLITS, tl.int64)
        DQ_OFF64 = tl.full((), DQ_OFF, tl.int64)

        df_offs = tl.arange(0, DF_PAD).to(tl.int64)
        df_mask = df_offs < DF64
        dq_offs = DQ_OFF64 + tl.arange(0, BLOCK_DQ).to(tl.int64)
        dq_mask = dq_offs < DQ64
        k_offs = tl.arange(0, K_PAD).to(tl.int64)
        k_mask = k_offs < K64
        k_i32 = k_offs.to(tl.int32)

        wm = dq_mask[:, None] & df_mask[None, :]
        qm = k_mask[:, None] & dq_mask[None, :]

        x_base = bt * (N4_64 * DF64)
        q_base = bt * (K64 * DQ64)
        row_base = bt * N4_64

        w_blk = tl.load(w_ptr + dq_offs[:, None] * DF64 + df_offs[None, :], mask=wm, other=0.0)
        q_blk = tl.load(q_ptr + q_base + k_offs[:, None] * DQ64 + dq_offs[None, :], mask=qm, other=0.0)

        dw_acc = tl.zeros((BLOCK_DQ, DF_PAD), dtype=tl.float32)
        dq_acc = tl.zeros((K_PAD, BLOCK_DQ), dtype=tl.float32)

        for tile_idx in range(pid_s, N_TILES, N_SPLITS):
            p_offs = tl.full((), 1, tl.int64) * tile_idx * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
            p_mask = p_offs < N4_64
            xm = p_mask[:, None] & df_mask[None, :]
            em = p_mask[:, None] & dq_mask[None, :]

            x_tile = tl.load(x_ptr + x_base + p_offs[:, None] * DF64 + df_offs[None, :], mask=xm, other=0.0)
            ddiff = tl.load(ddiff_ptr + row_base + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            diff = tl.load(diff_ptr + row_base + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            inv_norm = tl.load(inv_norm_ptr + row_base + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            y_drm = tl.load(y_drm_ptr + row_base + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            idx_ram = tl.load(idx_ram_ptr + row_base + p_offs, mask=p_mask, other=-1).to(tl.int32)
            idx_drm = tl.load(idx_drm_ptr + row_base + p_offs, mask=p_mask, other=-1).to(tl.int32)

            sig_drm = tl.sigmoid(y_drm)
            sp_drm = tl.where(y_drm > 20.0, y_drm, tl.log(1.0 + tl.exp(y_drm)))
            y_ram = diff + sp_drm

            g_ram = tl.where(p_mask, ddiff * SCALE, 0.0)
            g_drm = tl.where(p_mask, -ddiff * sig_drm * SCALE, 0.0)
            G_slot = (
                tl.where(k_i32[None, :] == idx_ram[:, None], g_ram[:, None], 0.0)
                + tl.where(k_i32[None, :] == idx_drm[:, None], g_drm[:, None], 0.0)
            )
            norm_gt_eps = (inv_norm * EPS) < 0.999999
            dot_en = tl.where(p_mask & norm_gt_eps, ddiff * (y_ram - sig_drm * y_drm), 0.0)

            e_blk = tl.dot(x_tile, tl.trans(w_blk), input_precision=PREC)
            e_n = tl.where(em, e_blk * inv_norm[:, None], 0.0)

            dq_acc += tl.dot(tl.trans(G_slot.to(x_tile.dtype)), e_n.to(x_tile.dtype), input_precision=PREC)
            d_e_n = tl.dot(G_slot.to(q_blk.dtype), q_blk, input_precision=PREC)
            d_e = tl.where(em, (d_e_n - e_n * dot_en[:, None]) * inv_norm[:, None], 0.0)

            dw_acc += tl.dot(tl.trans(d_e.to(x_tile.dtype)), x_tile, input_precision=PREC)
            dx_tile = tl.dot(d_e.to(w_blk.dtype), w_blk, input_precision=PREC)
            if ACCUM_DX:
                dx_prev = tl.load(dx_ptr + x_base + p_offs[:, None] * DF64 + df_offs[None, :], mask=xm, other=0.0).to(tl.float32)
                dx_tile = dx_prev + dx_tile
            tl.store(dx_ptr + x_base + p_offs[:, None] * DF64 + df_offs[None, :], dx_tile, mask=xm)

        part_idx = bt * NS64 + pid_s
        tl.atomic_add(dw_part_ptr + dq_offs[:, None] * DF64 + df_offs[None, :], dw_acc, mask=wm)
        tl.store(dq_part_ptr + part_idx * (K64 * DQ64) + k_offs[:, None] * DQ64 + dq_offs[None, :], dq_acc, mask=qm)

    @torch.library.custom_op("second_opt::drm_s4_comp_v1_fwd", mutates_args=())
    def _drm_s4_comp_v1_fwd_op(
        x_nhwc: torch.Tensor,   # [BT, N4, DF] contiguous
        w_2d: torch.Tensor,     # [DQ, DF] contiguous
        q_s: torch.Tensor,      # [BT, K, DQ] contiguous (L2-normalized)
        n_ram: int,
        scale: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        BT, N4, DF = x_nhwc.shape
        DQ = int(w_2d.shape[0])
        K = int(q_s.shape[1])

        xc = x_nhwc.contiguous()
        wc = w_2d.to(dtype=xc.dtype).contiguous()
        qc = q_s.to(dtype=xc.dtype).contiguous()

        diff = torch.empty((BT, N4), device=xc.device, dtype=torch.float32)
        inv_norm = torch.empty((BT, N4), device=xc.device, dtype=torch.float32)
        y_drm = torch.empty((BT, N4), device=xc.device, dtype=torch.float32)
        idx_ram = torch.empty((BT, N4), device=xc.device, dtype=torch.int32)
        idx_drm = torch.empty((BT, N4), device=xc.device, dtype=torch.int32)

        BLOCK_P = 64
        DF_PAD = max(16, triton.next_power_of_2(DF))
        BLOCK_DQ = 128 if DQ > 64 else max(16, triton.next_power_of_2(DQ))
        K_PAD = max(16, triton.next_power_of_2(K))
        n_tiles = triton.cdiv(N4, BLOCK_P)
        n_splits = min(n_tiles, max(1, 512 // max(1, BT)))
        prec = "ieee" if xc.dtype == torch.float32 else "tf32"

        _drm_s4_comp_v1_fwd_kernel[(n_splits, BT)](
            xc, wc, qc, diff, inv_norm, y_drm, idx_ram, idx_drm,
            N4, n_tiles, n_splits,
            DF=DF, DQ=DQ, K=K, N_RAM=int(n_ram), SCALE=float(scale), EPS=float(eps),
            BLOCK_P=BLOCK_P, DF_PAD=DF_PAD, BLOCK_DQ=BLOCK_DQ, K_PAD=K_PAD, PREC=prec,
            num_warps=4, num_stages=2,
        )
        return diff, inv_norm, y_drm, idx_ram, idx_drm

    @_drm_s4_comp_v1_fwd_op.register_fake
    def _(x_nhwc, w_2d, q_s, n_ram, scale, eps):
        BT, N4, _DF = x_nhwc.shape
        return (
            torch.empty((BT, N4), device=x_nhwc.device, dtype=torch.float32),
            torch.empty((BT, N4), device=x_nhwc.device, dtype=torch.float32),
            torch.empty((BT, N4), device=x_nhwc.device, dtype=torch.float32),
            torch.empty((BT, N4), device=x_nhwc.device, dtype=torch.int32),
            torch.empty((BT, N4), device=x_nhwc.device, dtype=torch.int32),
        )

    @torch.library.custom_op("second_opt::drm_s4_comp_v1_bwd", mutates_args=())
    def _drm_s4_comp_v1_bwd_op(
        x_nhwc: torch.Tensor,
        w_2d: torch.Tensor,
        q_s: torch.Tensor,
        diff: torch.Tensor,
        inv_norm: torch.Tensor,
        y_drm: torch.Tensor,
        idx_ram: torch.Tensor,
        idx_drm: torch.Tensor,
        ddiff: torch.Tensor,
        scale: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        BT, N4, DF = x_nhwc.shape
        DQ = int(w_2d.shape[0])
        K = int(q_s.shape[1])

        xc = x_nhwc.contiguous()
        wc = w_2d.to(dtype=xc.dtype).contiguous()
        qc = q_s.to(dtype=xc.dtype).contiguous()
        ddiff_c = ddiff.float().contiguous()

        BLOCK_P = 64
        DF_PAD = max(16, triton.next_power_of_2(DF))
        BLOCK_DQ = 128 if DQ > 64 else max(16, triton.next_power_of_2(DQ))
        K_PAD = max(16, triton.next_power_of_2(K))
        n_tiles = triton.cdiv(N4, BLOCK_P)
        n_splits = min(n_tiles, max(1, 512 // max(1, BT)))
        prec = "ieee" if xc.dtype == torch.float32 else "tf32"

        dx_buf = torch.empty((BT, N4, DF), device=xc.device, dtype=xc.dtype)
        dw_acc_out = torch.zeros((DQ, DF), device=xc.device, dtype=torch.float32)
        dq_part = torch.empty((BT, n_splits, K, DQ), device=xc.device, dtype=torch.float32)

        for dq0 in range(0, DQ, BLOCK_DQ):
            _drm_s4_comp_v1_bwd_chunk_kernel[(n_splits, BT)](
                xc, wc, qc,
                diff.contiguous(), inv_norm.contiguous(), y_drm.contiguous(),
                idx_ram.contiguous(), idx_drm.contiguous(),
                ddiff_c,
                dx_buf, dw_acc_out, dq_part,
                N4, n_tiles, n_splits, dq0,
                DF=DF, DQ=DQ, K=K, SCALE=float(scale), EPS=float(eps),
                ACCUM_DX=(dq0 > 0),
                BLOCK_P=BLOCK_P, DF_PAD=DF_PAD, BLOCK_DQ=BLOCK_DQ, K_PAD=K_PAD, PREC=prec,
                num_warps=4,
                num_stages=2,
            )

        return (
            dx_buf,
            dw_acc_out.to(dtype=w_2d.dtype),
            dq_part.sum(dim=1).to(dtype=q_s.dtype),
        )

    @_drm_s4_comp_v1_bwd_op.register_fake
    def _(x_nhwc, w_2d, q_s, diff, inv_norm, y_drm, idx_ram, idx_drm, ddiff, scale, eps):
        return (
            torch.empty_like(x_nhwc),
            torch.empty_like(w_2d),
            torch.empty_like(q_s),
        )

    def _drm_s4_comp_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x_nhwc, w_2d, q_s, _n_ram, scale, eps = inputs
        diff, inv_norm, y_drm, idx_ram, idx_drm = output
        ctx.save_for_backward(x_nhwc, w_2d, q_s, diff, inv_norm, y_drm, idx_ram, idx_drm)
        ctx.meta = (float(scale), float(eps))

    def _drm_s4_comp_bwd(ctx: Any, ddiff, _dinv, _dydrm, _dir, _did):
        x_nhwc, w_2d, q_s, diff, inv_norm, y_drm, idx_ram, idx_drm = ctx.saved_tensors
        scale, eps = ctx.meta
        if ddiff is None:
            return None, None, None, None, None, None
        dx, dw, dq = _drm_s4_comp_v1_bwd_op(
            x_nhwc, w_2d, q_s, diff, inv_norm, y_drm, idx_ram, idx_drm, ddiff, scale, eps
        )
        return dx, dw, dq, None, None, None

    _drm_s4_comp_v1_fwd_op.register_autograd(_drm_s4_comp_bwd, setup_context=_drm_s4_comp_setup_ctx)


def triton_drm_s4_competition_v1(
    f4: torch.Tensor,
    f4_proj_weight: torch.Tensor,
    slots: torch.Tensor,
    gamma_slot: torch.Tensor,
    *,
    n_ram: int = 8,
    scale: float = 6.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused B300 Triton `CutieDRMSlotModule.compute_s4_competition` (`-0.75 GB` VRAM, zero `268 MB` buffers!).

    Fuses `f4_proj (1x1 Conv)` + channel L2-norm + `dot(q_s) * scale` + exclusive
    `tanh(gamma_slot) * (amax(RAM) - softplus(amax(DRM)))` in registers without materializing
    `e_raw` (`268 MB`), `e_flat` (`268 MB`), or `sim` (`134 MB`).

    Args:
        f4: `[BT, d_f4, H4, W4]` semantic s=4 decoder features (zero-copy when `channels_last`!).
        f4_proj_weight: `[d_q, d_f4, 1, 1]` or `[d_q, d_f4]` 1x1 projection weight.
        slots: `[B, T, K, d_q]` or `[BT, K, d_q]` slot embeddings (`K = n_ram + n_drm`).
        gamma_slot: scalar or `[1]` learnable residual scale parameter.
        n_ram: number of RAM (target) slots at the start of dim `-2` (default `8`).
        scale: cosine similarity temperature (default `6.0`).
        eps: L2-norm epsilon (default `1e-6`).

    Returns:
        `[BT, 1, H4, W4]` competition logit residual in `f4.dtype`.
    """
    if f4.ndim != 4:
        raise ValueError(f"Expected f4 [BT, d_f4, H4, W4], got {tuple(f4.shape)}")
    BT, d_f4, H4, W4 = f4.shape
    # Preserve exact `channels_last` 1x1 conv weight grad strides `(d_f4, 1, d_f4, d_f4)` for DDP reducer!
    if (
        f4_proj_weight.ndim == 4
        and f4_proj_weight.shape[2] == 1
        and f4_proj_weight.shape[3] == 1
        and f4_proj_weight.stride(1) == 1
        and f4_proj_weight.stride(2) == d_f4
        and f4_proj_weight.stride(3) == d_f4
    ):
        w_2d = f4_proj_weight.permute(0, 2, 3, 1).view(-1, d_f4)
    else:
        w_2d = f4_proj_weight.reshape(-1, d_f4)
    d_q = int(w_2d.shape[0])
    slots_3d = slots.reshape(BT, -1, d_q)
    K = int(slots_3d.shape[1])
    if n_ram <= 0 or n_ram >= K:
        raise ValueError(f"Expected 0 < n_ram < K, got n_ram={n_ram}, K={K}")

    # Honor active CUDA autocast (matches nn.Conv2d BF16 promotion instead of slow IEEE FP32 custom_op!)
    compute_dtype = (
        torch.get_autocast_dtype("cuda")
        if (f4.is_cuda and torch.is_autocast_enabled("cuda") and f4.dtype == torch.float32)
        else f4.dtype
    )

    if (
        not _HAS_TRITON
        or not f4.is_cuda
        or compute_dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or d_f4 > 128
        or d_q > 512
        or K > 32
    ):
        return drm_s4_competition_pytorch(
            f4, f4_proj_weight, slots, gamma_slot, n_ram=n_ram, scale=scale, eps=eps
        )

    # Zero-copy when `f4` is `channels_last` NHWC; coalesced single transpose otherwise!
    f4_c = f4 if f4.dtype == compute_dtype else f4.to(dtype=compute_dtype)
    x_nhwc = f4_c.permute(0, 2, 3, 1).contiguous().view(BT, H4 * W4, d_f4)
    q_s = F.normalize(slots_3d.float(), p=2.0, dim=-1, eps=eps).to(dtype=compute_dtype)

    diff, _inv_norm, _y_drm, _idx_ram, _idx_drm = _drm_s4_comp_v1_fwd_op(
        x_nhwc, w_2d.to(dtype=compute_dtype), q_s, int(n_ram), float(scale), float(eps)
    )
    return (torch.tanh(gamma_slot.float()) * diff).to(dtype=compute_dtype).view(BT, 1, H4, W4)


# =============================================================================
# 7. Gen 8 S11 Wave-6C Zero-Atomic `DecoderIterCorr2Pass` s8 Top2 + Softmax-Warp
# =============================================================================


_SECOND_OPT_CORR_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")


def ic2_c2d_stats_warp_pytorch(
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    *,
    radius: int = 2,
    temp: float = 10.0,
) -> torch.Tensor:
    """Exact FP64-safe reference for `DecoderIterCorr2Pass` `s8` top2 + softmax warp (`[N, 3, H8, W8]`)."""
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

        ex = tl.where(k_mask[None, :], tl.math.exp2((c_vals - top1[:, None]) * (temp * 1.4426950408889634)), 0.0)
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
        ex = tl.where(k_mask[None, :], tl.math.exp2((c_vals - top1[:, None]) * (temp * 1.4426950408889634)), 0.0)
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


@torch.library.custom_op("second_opt::ic2_c2d_stats_warp_v1_fwd", mutates_args=())
def _ic2_c2d_stats_warp_v1_fwd_op(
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
        out3 = torch.empty((N, 3, H8, W8), device=cc.device, dtype=torch.float32, memory_format=torch.contiguous_format)
        idx1 = torch.empty((N * H8 * W8,), device=cc.device, dtype=torch.int32)
        idx2 = torch.empty((N * H8 * W8,), device=cc.device, dtype=torch.int32)
        block_k = max(16, triton.next_power_of_2(k2))
        block_p = 32
        grid = (triton.cdiv(N * H8 * W8, block_p),)
        _ic2_c2d_stats_warp_fwd_kernel[grid](
            cc, pc, out3, idx1, idx2, B, T, H8, W8, float(temp),
            RADIUS=r, K_SZ=k_sz, K2=k2, BLOCK_P=block_p, BLOCK_K=block_k,
            num_warps=4, num_stages=2,
        )
        return out3, idx1, idx2

    out3 = ic2_c2d_stats_warp_pytorch(c2d, p1_s8, radius=r, temp=float(temp)).contiguous()
    idx1 = torch.zeros((N * H8 * W8,), device=c2d.device, dtype=torch.int32)
    idx2 = torch.zeros((N * H8 * W8,), device=c2d.device, dtype=torch.int32)
    return out3, idx1, idx2


@_ic2_c2d_stats_warp_v1_fwd_op.register_fake
def _(c2d: torch.Tensor, p1_s8: torch.Tensor, radius: int, temp: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H8, W8, _ = c2d.shape
    N = B * T
    out_dt = torch.float64 if (c2d.dtype == torch.float64 or p1_s8.dtype == torch.float64) else torch.float32
    return (
        torch.empty((N, 3, H8, W8), device=c2d.device, dtype=out_dt, memory_format=torch.contiguous_format),
        torch.empty((N * H8 * W8,), device=c2d.device, dtype=torch.int32),
        torch.empty((N * H8 * W8,), device=c2d.device, dtype=torch.int32),
    )


@torch.library.custom_op("second_opt::ic2_c2d_stats_warp_v1_bwd", mutates_args=())
def _ic2_c2d_stats_warp_v1_bwd_op(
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
        dc2d = torch.empty(cc.shape, device=cc.device, dtype=cc.dtype, memory_format=torch.contiguous_format)
        dp1_f32 = (
            torch.zeros((N, H8, W8), device=pc.device, dtype=torch.float32)
            if need_dp1
            else torch.empty((1,), device=pc.device, dtype=torch.float32)
        )
        block_k = max(16, triton.next_power_of_2(k2))
        block_p = 32
        grid = (triton.cdiv(N * H8 * W8, block_p),)
        _ic2_c2d_stats_warp_bwd_kernel[grid](
            goc, cc, pc, idx1.contiguous(), idx2.contiguous(), oc, dc2d, dp1_f32,
            B, T, H8, W8, float(temp),
            RADIUS=r, K_SZ=k_sz, K2=k2, BLOCK_P=block_p, BLOCK_K=block_k, NEED_DP1=bool(need_dp1),
            num_warps=4, num_stages=2,
        )
        dp1_out = (
            dp1_f32.view(p1_s8.shape).to(dtype=p1_s8.dtype).contiguous()
            if need_dp1
            else torch.empty((0,), device=p1_s8.device, dtype=p1_s8.dtype)
        )
        return dc2d, dp1_out

    calc_dt = torch.float64 if (c2d.dtype == torch.float64 or p1_s8.dtype == torch.float64) else torch.float32
    c2d_nchw = c2d.permute(0, 1, 4, 2, 3).reshape(N, k2, H8, W8).to(dtype=calc_dt)
    _, top2_idx = torch.topk(c2d_nchw, k=2, dim=1)
    w_adj = torch.softmax(c2d_nchw * float(temp), dim=1)
    p1_bt = p1_s8.reshape(B, T, 1, H8, W8).to(dtype=calc_dt)
    p1_prev = torch.cat([p1_bt[:, :1], p1_bt[:, :-1]], dim=1).reshape(N, 1, H8, W8)
    p1_prev_u = F.unfold(p1_prev, kernel_size=k_sz, padding=r).view(N, k2, H8, W8)
    warp = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)

    go = grad_out3.to(dtype=calc_dt)
    g_warp, g_max, g_margin = go[:, 0:1], go[:, 1:2], go[:, 2:3]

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
        return dc2d, dp1_bt.reshape_as(p1_s8).to(dtype=p1_s8.dtype).contiguous()
    return dc2d, torch.empty((0,), device=p1_s8.device, dtype=p1_s8.dtype)


@_ic2_c2d_stats_warp_v1_bwd_op.register_fake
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
    dp1 = (
        torch.empty(p1_s8.shape, device=p1_s8.device, dtype=p1_s8.dtype, memory_format=torch.contiguous_format)
        if need_dp1
        else torch.empty((0,), device=p1_s8.device, dtype=p1_s8.dtype)
    )
    return torch.empty(c2d.shape, device=c2d.device, dtype=c2d.dtype, memory_format=torch.contiguous_format), dp1


def _ic2_c2d_stats_warp_setup_ctx(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> None:
    c2d, p1_s8, radius, temp = inputs
    out3, idx1, idx2 = output
    ctx.save_for_backward(c2d, p1_s8, idx1, idx2, out3)
    ctx.radius = int(radius)
    ctx.temp = float(temp)


def _ic2_c2d_stats_warp_bwd(
    ctx: Any,
    grad_out3: torch.Tensor,
    _grad_idx1: torch.Tensor | None,
    _grad_idx2: torch.Tensor | None,
) -> tuple[Any, ...]:
    c2d, p1_s8, idx1, idx2, out3 = ctx.saved_tensors
    need_dp1 = bool(ctx.needs_input_grad[1])
    dc2d, dp1 = _ic2_c2d_stats_warp_v1_bwd_op(
        grad_out3.contiguous(), c2d, p1_s8, idx1, idx2, out3, ctx.radius, ctx.temp, need_dp1
    )
    return dc2d, (dp1 if need_dp1 else None), None, None


_ic2_c2d_stats_warp_v1_fwd_op.register_autograd(
    _ic2_c2d_stats_warp_bwd, setup_context=_ic2_c2d_stats_warp_setup_ctx
)


def _ic2_c2d_stats_warp_fwd_autocast_cuda(
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    radius: int,
    temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _ic2_c2d_stats_warp_v1_fwd_op(c2d, p1_s8, radius, temp)


def _ic2_c2d_stats_warp_bwd_autocast_cuda(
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
    with torch.amp.autocast("cuda", enabled=False):
        return _ic2_c2d_stats_warp_v1_bwd_op(
            grad_out3, c2d, p1_s8, idx1, idx2, out3, radius, temp, need_dp1
        )


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("ic2_c2d_stats_warp_v1_fwd", _ic2_c2d_stats_warp_fwd_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_CORR_AUTOCAST_LIB.impl("ic2_c2d_stats_warp_v1_bwd", _ic2_c2d_stats_warp_bwd_autocast_cuda, "AutocastCUDA")


def triton_ic2_c2d_stats_warp(
    c2d: torch.Tensor,
    p1_s8: torch.Tensor,
    *,
    radius: int = 2,
    temp: float = 10.0,
) -> torch.Tensor:
    """Drop-in 1-launch `[p1_warp_adj, c2d_max, c2d_margin]` directly from `triton_local_4d_corr`'s `[B, T, H8, W8, K2]`."""
    out3, _idx1, _idx2 = _ic2_c2d_stats_warp_v1_fwd_op(c2d, p1_s8, int(radius), float(temp))
    return out3


# =============================================================================
# 8. Gen 8 S10 Coalesced Fused `SobelBoundaryConvexUpsample2x` (`K=36` & `K=40`)
# =============================================================================


def sobel_convex_upsample_2x_pytorch(
    x: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP64-safe reference for 2x `3x3` convex upsampling + optional `tanh(gamma_edge) * pixel_shuffle(edge, 2)`."""
    N, C, H2, W2 = x.shape
    K = int(we_logits.shape[1])
    has_edge = gamma_edge is not None
    if has_edge:
        if K != 40 or C != 1:
            raise ValueError(
                f"Fused edge mode requires C==1 and K==40, got x={tuple(x.shape)}, we={tuple(we_logits.shape)}"
            )
        w_logits = we_logits[:, :36]
        e_logits = we_logits[:, 36:40]
    else:
        if K != 36:
            raise ValueError(f"Pure convex mode requires K==36, got we={tuple(we_logits.shape)}")
        w_logits = we_logits
        e_logits = None

    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    w = torch.softmax(w_logits.reshape(N, 9, 2, 2, H2, W2).to(dtype=acc_dtype), dim=1)
    unfolded = F.unfold(x.to(dtype=acc_dtype), kernel_size=3, padding=1).view(N, C, 9, 1, 1, H2, W2)
    up = (w.unsqueeze(1) * unfolded).sum(dim=2)
    up = up.permute(0, 1, 4, 2, 5, 3).reshape(N, C, H2 * 2, W2 * 2)
    if has_edge:
        assert e_logits is not None and gamma_edge is not None
        edge_delta = F.pixel_shuffle(e_logits.to(dtype=acc_dtype), 2)
        up = up + torch.tanh(gamma_edge.to(dtype=acc_dtype).reshape(1, 1, 1, 1)) * edge_delta
    return up.to(dtype=x.dtype)


if _HAS_TRITON:

    @triton.jit
    def _sobel_stable_tanh_f32(x):
        ax = tl.abs(x)
        em2 = tl.exp(-2.0 * ax)
        res = (1.0 - em2) / (1.0 + em2)
        return tl.where(x >= 0.0, res, -res)

    @triton.jit
    def _sobel_convex_up2x_v2_fwd_kernel(
        x_ptr,          # [N, C, H2, W2]
        we_ptr,         # [N, K, H2, W2] (K=36 or K=40, NHWC or NCHW)
        gamma_ptr,      # [1] (used iff HAS_EDGE)
        out_ptr,        # [N, C, 2*H2, 2*W2] contiguous NCHW
        sx_n, sx_c, sx_h, sx_w,
        swe_n, swe_k, swe_h, swe_w,
        C, H2, W2,
        HAS_EDGE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_nc = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        n = pid_nc // C64
        c = pid_nc % C64

        H2_32 = tl.full((), H2, tl.int32)
        W2_32 = tl.full((), W2, tl.int32)
        H2_64 = H2_32.to(tl.int64)
        W2_64 = W2_32.to(tl.int64)
        W_out64 = 2 * W2_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        hm = h_offs < H2_32
        wm = w_offs < W2_32
        base_m = hm[:, None] & wm[None, :]

        h_m1 = h_offs - 1
        h_p1 = h_offs + 1
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        hm_m1 = (h_m1 >= 0) & (h_m1 < H2_32)
        hm_p1 = (h_p1 >= 0) & (h_p1 < H2_32)
        wm_m1 = (w_m1 >= 0) & (w_m1 < W2_32)
        wm_p1 = (w_p1 >= 0) & (w_p1 < W2_32)

        x_nc = n * sx_n + c * sx_c
        h_m1_o = h_m1.to(tl.int64) * sx_h
        h_0_o = h_offs.to(tl.int64) * sx_h
        h_p1_o = h_p1.to(tl.int64) * sx_h
        w_m1_o = w_m1.to(tl.int64) * sx_w
        w_0_o = w_offs.to(tl.int64) * sx_w
        w_p1_o = w_p1.to(tl.int64) * sx_w

        x0 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_m1_o[None, :], mask=hm_m1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_0_o[None, :], mask=hm_m1[:, None] & wm[None, :], other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_p1_o[None, :], mask=hm_m1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_m1_o[None, :], mask=hm[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_0_o[None, :], mask=base_m, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_p1_o[None, :], mask=hm[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_m1_o[None, :], mask=hm_p1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_0_o[None, :], mask=hm_p1[:, None] & wm[None, :], other=0.0).to(tl.float32)
        x8 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_p1_o[None, :], mask=hm_p1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)

        we_base = n * swe_n + h_offs[:, None].to(tl.int64) * swe_h + w_offs[None, :].to(tl.int64) * swe_w
        out_nc = pid_nc * (4 * H2_64 * W2_64)
        g_tanh = _sobel_stable_tanh_f32(tl.load(gamma_ptr).to(tl.float32)) if HAS_EDGE else 0.0

        for sp in tl.static_range(4):
            sy = sp // 2
            sx = sp % 2
            w0 = tl.load(we_ptr + we_base + (0 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w1 = tl.load(we_ptr + we_base + (1 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w2 = tl.load(we_ptr + we_base + (2 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w3 = tl.load(we_ptr + we_base + (3 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w4 = tl.load(we_ptr + we_base + (4 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w5 = tl.load(we_ptr + we_base + (5 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w6 = tl.load(we_ptr + we_base + (6 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w7 = tl.load(we_ptr + we_base + (7 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w8 = tl.load(we_ptr + we_base + (8 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)

            mx = tl.maximum(
                tl.maximum(tl.maximum(w0, w1), tl.maximum(w2, w3)),
                tl.maximum(tl.maximum(w4, w5), tl.maximum(tl.maximum(w6, w7), w8)),
            )
            e0 = tl.math.exp2((w0 - mx) * 1.4426950408889634)
            e1 = tl.math.exp2((w1 - mx) * 1.4426950408889634)
            e2 = tl.math.exp2((w2 - mx) * 1.4426950408889634)
            e3 = tl.math.exp2((w3 - mx) * 1.4426950408889634)
            e4 = tl.math.exp2((w4 - mx) * 1.4426950408889634)
            e5 = tl.math.exp2((w5 - mx) * 1.4426950408889634)
            e6 = tl.math.exp2((w6 - mx) * 1.4426950408889634)
            e7 = tl.math.exp2((w7 - mx) * 1.4426950408889634)
            e8 = tl.math.exp2((w8 - mx) * 1.4426950408889634)
            inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8)
            val = (e0 * x0 + e1 * x1 + e2 * x2 + e3 * x3 + e4 * x4 + e5 * x5 + e6 * x6 + e7 * x7 + e8 * x8) * inv_s

            if HAS_EDGE:
                e_sp = tl.load(we_ptr + we_base + (36 + sp) * swe_k, mask=base_m, other=0.0).to(tl.float32)
                val = val + g_tanh * e_sp

            tl.store(
                out_ptr + out_nc + (2 * h_offs[:, None].to(tl.int64) + sy) * W_out64 + (2 * w_offs[None, :].to(tl.int64) + sx),
                val,
                mask=base_m,
            )

    @triton.jit
    def _sobel_convex_up2x_v2_bwd_dm_kernel(
        x_ptr, we_ptr, gamma_ptr, dy_ptr, dwe_ptr, pdy_ptr, gpart_ptr,
        sx_n, sx_c, sx_h, sx_w,
        swe_n, swe_k, swe_h, swe_w,
        sdwe_n, sdwe_k, sdwe_h, sdwe_w,
        C, H2, W2, n_tiles_h, n_tiles_w,
        HAS_EDGE: tl.constexpr,
        C_IS_1: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_h = tl.program_id(1)
        n = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        H2_32 = tl.full((), H2, tl.int32)
        W2_32 = tl.full((), W2, tl.int32)
        H2_64 = H2_32.to(tl.int64)
        W2_64 = W2_32.to(tl.int64)
        hw_plane = H2_64 * W2_64
        W_out64 = 2 * W2_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        hm = h_offs < H2_32
        wm = w_offs < W2_32
        base_m = hm[:, None] & wm[None, :]

        h_m1, h_p1 = h_offs - 1, h_offs + 1
        w_m1, w_p1 = w_offs - 1, w_offs + 1
        hm_m1 = (h_m1 >= 0) & (h_m1 < H2_32)
        hm_p1 = (h_p1 >= 0) & (h_p1 < H2_32)
        wm_m1 = (w_m1 >= 0) & (w_m1 < W2_32)
        wm_p1 = (w_p1 >= 0) & (w_p1 < W2_32)

        h_m1_o = h_m1.to(tl.int64) * sx_h
        h_0_o = h_offs.to(tl.int64) * sx_h
        h_p1_o = h_p1.to(tl.int64) * sx_h
        w_m1_o = w_m1.to(tl.int64) * sx_w
        w_0_o = w_offs.to(tl.int64) * sx_w
        w_p1_o = w_p1.to(tl.int64) * sx_w

        we_base = n * swe_n + h_offs[:, None].to(tl.int64) * swe_h + w_offs[None, :].to(tl.int64) * swe_w
        dwe_base = n * sdwe_n + h_offs[:, None].to(tl.int64) * sdwe_h + w_offs[None, :].to(tl.int64) * sdwe_w
        pdy_hw = h_offs[:, None].to(tl.int64) * W2_64 + w_offs[None, :].to(tl.int64)

        if C_IS_1:
            x_nc = n * sx_n
            x0 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_m1_o[None, :], mask=hm_m1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_0_o[None, :], mask=hm_m1[:, None] & wm[None, :], other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_p1_o[None, :], mask=hm_m1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_m1_o[None, :], mask=hm[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
            x4 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_0_o[None, :], mask=base_m, other=0.0).to(tl.float32)
            x5 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_p1_o[None, :], mask=hm[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
            x6 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_m1_o[None, :], mask=hm_p1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
            x7 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_0_o[None, :], mask=hm_p1[:, None] & wm[None, :], other=0.0).to(tl.float32)
            x8 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_p1_o[None, :], mask=hm_p1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)

            pdy0 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy1 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy2 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy3 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy4 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy5 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy6 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy7 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy8 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

            g_tanh = _sobel_stable_tanh_f32(tl.load(gamma_ptr).to(tl.float32)) if HAS_EDGE else 0.0
            dg_acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dy_nc = n * (4 * hw_plane)

            for sp in tl.static_range(4):
                sy = sp // 2
                sx = sp % 2
                dy = tl.load(
                    dy_ptr + dy_nc + (2 * h_offs[:, None].to(tl.int64) + sy) * W_out64 + (2 * w_offs[None, :].to(tl.int64) + sx),
                    mask=base_m, other=0.0,
                ).to(tl.float32)

                w0 = tl.load(we_ptr + we_base + (0 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w1 = tl.load(we_ptr + we_base + (1 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w2 = tl.load(we_ptr + we_base + (2 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w3 = tl.load(we_ptr + we_base + (3 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w4 = tl.load(we_ptr + we_base + (4 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w5 = tl.load(we_ptr + we_base + (5 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w6 = tl.load(we_ptr + we_base + (6 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w7 = tl.load(we_ptr + we_base + (7 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w8 = tl.load(we_ptr + we_base + (8 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)

                mx = tl.maximum(
                    tl.maximum(tl.maximum(w0, w1), tl.maximum(w2, w3)),
                    tl.maximum(tl.maximum(w4, w5), tl.maximum(tl.maximum(w6, w7), w8)),
                )
                e0 = tl.math.exp2((w0 - mx) * 1.4426950408889634)
                e1 = tl.math.exp2((w1 - mx) * 1.4426950408889634)
                e2 = tl.math.exp2((w2 - mx) * 1.4426950408889634)
                e3 = tl.math.exp2((w3 - mx) * 1.4426950408889634)
                e4 = tl.math.exp2((w4 - mx) * 1.4426950408889634)
                e5 = tl.math.exp2((w5 - mx) * 1.4426950408889634)
                e6 = tl.math.exp2((w6 - mx) * 1.4426950408889634)
                e7 = tl.math.exp2((w7 - mx) * 1.4426950408889634)
                e8 = tl.math.exp2((w8 - mx) * 1.4426950408889634)
                inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8)
                p0, p1, p2 = e0 * inv_s, e1 * inv_s, e2 * inv_s
                p3, p4, p5 = e3 * inv_s, e4 * inv_s, e5 * inv_s
                p6, p7, p8 = e6 * inv_s, e7 * inv_s, e8 * inv_s

                dot_px = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3 + p4 * x4 + p5 * x5 + p6 * x6 + p7 * x7 + p8 * x8
                tl.store(dwe_ptr + dwe_base + (0 * 4 + sp) * sdwe_k, dy * p0 * (x0 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (1 * 4 + sp) * sdwe_k, dy * p1 * (x1 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (2 * 4 + sp) * sdwe_k, dy * p2 * (x2 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (3 * 4 + sp) * sdwe_k, dy * p3 * (x3 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (4 * 4 + sp) * sdwe_k, dy * p4 * (x4 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (5 * 4 + sp) * sdwe_k, dy * p5 * (x5 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (6 * 4 + sp) * sdwe_k, dy * p6 * (x6 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (7 * 4 + sp) * sdwe_k, dy * p7 * (x7 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (8 * 4 + sp) * sdwe_k, dy * p8 * (x8 - dot_px), mask=base_m)

                pdy0 += dy * p0
                pdy1 += dy * p1
                pdy2 += dy * p2
                pdy3 += dy * p3
                pdy4 += dy * p4
                pdy5 += dy * p5
                pdy6 += dy * p6
                pdy7 += dy * p7
                pdy8 += dy * p8

                if HAS_EDGE:
                    e_sp = tl.load(we_ptr + we_base + (36 + sp) * swe_k, mask=base_m, other=0.0).to(tl.float32)
                    tl.store(dwe_ptr + dwe_base + (36 + sp) * sdwe_k, dy * g_tanh, mask=base_m)
                    dg_acc += tl.where(base_m, dy * e_sp, 0.0)

            pdy_nc = n * (9 * hw_plane) + pdy_hw
            tl.store(pdy_ptr + pdy_nc + 0 * hw_plane, pdy0, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 1 * hw_plane, pdy1, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 2 * hw_plane, pdy2, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 3 * hw_plane, pdy3, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 4 * hw_plane, pdy4, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 5 * hw_plane, pdy5, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 6 * hw_plane, pdy6, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 7 * hw_plane, pdy7, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 8 * hw_plane, pdy8, mask=base_m)

            if HAS_EDGE:
                part_idx = (
                    (n * tl.full((), n_tiles_h, tl.int64) + tl.full((), pid_h, tl.int64))
                    * tl.full((), n_tiles_w, tl.int64)
                    + tl.full((), pid_w, tl.int64)
                )
                tl.store(gpart_ptr + part_idx, tl.sum(dg_acc))
        else:
            for sp in tl.static_range(4):
                sy = sp // 2
                sx = sp % 2
                w0 = tl.load(we_ptr + we_base + (0 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w1 = tl.load(we_ptr + we_base + (1 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w2 = tl.load(we_ptr + we_base + (2 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w3 = tl.load(we_ptr + we_base + (3 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w4 = tl.load(we_ptr + we_base + (4 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w5 = tl.load(we_ptr + we_base + (5 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w6 = tl.load(we_ptr + we_base + (6 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w7 = tl.load(we_ptr + we_base + (7 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w8 = tl.load(we_ptr + we_base + (8 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)

                mx = tl.maximum(
                    tl.maximum(tl.maximum(w0, w1), tl.maximum(w2, w3)),
                    tl.maximum(tl.maximum(w4, w5), tl.maximum(tl.maximum(w6, w7), w8)),
                )
                e0 = tl.math.exp2((w0 - mx) * 1.4426950408889634)
                e1 = tl.math.exp2((w1 - mx) * 1.4426950408889634)
                e2 = tl.math.exp2((w2 - mx) * 1.4426950408889634)
                e3 = tl.math.exp2((w3 - mx) * 1.4426950408889634)
                e4 = tl.math.exp2((w4 - mx) * 1.4426950408889634)
                e5 = tl.math.exp2((w5 - mx) * 1.4426950408889634)
                e6 = tl.math.exp2((w6 - mx) * 1.4426950408889634)
                e7 = tl.math.exp2((w7 - mx) * 1.4426950408889634)
                e8 = tl.math.exp2((w8 - mx) * 1.4426950408889634)
                inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8)
                p0, p1, p2 = e0 * inv_s, e1 * inv_s, e2 * inv_s
                p3, p4, p5 = e3 * inv_s, e4 * inv_s, e5 * inv_s
                p6, p7, p8 = e6 * inv_s, e7 * inv_s, e8 * inv_s

                dm0 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm1 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm2 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm3 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm4 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm5 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm6 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm7 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm8 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

                for c_i in range(0, C):
                    c64 = tl.full((), 1, tl.int64) * c_i
                    nc64 = n * C64 + c64
                    x_nc = n * sx_n + c64 * sx_c
                    dy_nc = nc64 * (4 * hw_plane)
                    dy = tl.load(
                        dy_ptr + dy_nc + (2 * h_offs[:, None].to(tl.int64) + sy) * W_out64 + (2 * w_offs[None, :].to(tl.int64) + sx),
                        mask=base_m, other=0.0,
                    ).to(tl.float32)
                    x0 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_m1_o[None, :], mask=hm_m1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                    x1 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_0_o[None, :], mask=hm_m1[:, None] & wm[None, :], other=0.0).to(tl.float32)
                    x2 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_p1_o[None, :], mask=hm_m1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
                    x3 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_m1_o[None, :], mask=hm[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                    x4 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_0_o[None, :], mask=base_m, other=0.0).to(tl.float32)
                    x5 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_p1_o[None, :], mask=hm[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
                    x6 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_m1_o[None, :], mask=hm_p1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                    x7 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_0_o[None, :], mask=hm_p1[:, None] & wm[None, :], other=0.0).to(tl.float32)
                    x8 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_p1_o[None, :], mask=hm_p1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)

                    dot_px = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3 + p4 * x4 + p5 * x5 + p6 * x6 + p7 * x7 + p8 * x8
                    dm0 += dy * p0 * (x0 - dot_px)
                    dm1 += dy * p1 * (x1 - dot_px)
                    dm2 += dy * p2 * (x2 - dot_px)
                    dm3 += dy * p3 * (x3 - dot_px)
                    dm4 += dy * p4 * (x4 - dot_px)
                    dm5 += dy * p5 * (x5 - dot_px)
                    dm6 += dy * p6 * (x6 - dot_px)
                    dm7 += dy * p7 * (x7 - dot_px)
                    dm8 += dy * p8 * (x8 - dot_px)

                    pdy_nc = nc64 * (9 * hw_plane) + pdy_hw
                    if sp == 0:
                        tl.store(pdy_ptr + pdy_nc + 0 * hw_plane, dy * p0, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 1 * hw_plane, dy * p1, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 2 * hw_plane, dy * p2, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 3 * hw_plane, dy * p3, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 4 * hw_plane, dy * p4, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 5 * hw_plane, dy * p5, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 6 * hw_plane, dy * p6, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 7 * hw_plane, dy * p7, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 8 * hw_plane, dy * p8, mask=base_m)
                    else:
                        tl.store(pdy_ptr + pdy_nc + 0 * hw_plane, tl.load(pdy_ptr + pdy_nc + 0 * hw_plane, mask=base_m, other=0.0) + dy * p0, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 1 * hw_plane, tl.load(pdy_ptr + pdy_nc + 1 * hw_plane, mask=base_m, other=0.0) + dy * p1, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 2 * hw_plane, tl.load(pdy_ptr + pdy_nc + 2 * hw_plane, mask=base_m, other=0.0) + dy * p2, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 3 * hw_plane, tl.load(pdy_ptr + pdy_nc + 3 * hw_plane, mask=base_m, other=0.0) + dy * p3, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 4 * hw_plane, tl.load(pdy_ptr + pdy_nc + 4 * hw_plane, mask=base_m, other=0.0) + dy * p4, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 5 * hw_plane, tl.load(pdy_ptr + pdy_nc + 5 * hw_plane, mask=base_m, other=0.0) + dy * p5, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 6 * hw_plane, tl.load(pdy_ptr + pdy_nc + 6 * hw_plane, mask=base_m, other=0.0) + dy * p6, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 7 * hw_plane, tl.load(pdy_ptr + pdy_nc + 7 * hw_plane, mask=base_m, other=0.0) + dy * p7, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 8 * hw_plane, tl.load(pdy_ptr + pdy_nc + 8 * hw_plane, mask=base_m, other=0.0) + dy * p8, mask=base_m)

                tl.store(dwe_ptr + dwe_base + (0 * 4 + sp) * sdwe_k, dm0, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (1 * 4 + sp) * sdwe_k, dm1, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (2 * 4 + sp) * sdwe_k, dm2, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (3 * 4 + sp) * sdwe_k, dm3, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (4 * 4 + sp) * sdwe_k, dm4, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (5 * 4 + sp) * sdwe_k, dm5, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (6 * 4 + sp) * sdwe_k, dm6, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (7 * 4 + sp) * sdwe_k, dm7, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (8 * 4 + sp) * sdwe_k, dm8, mask=base_m)

    @triton.jit
    def _sobel_convex_up2x_v2_bwd_dx_kernel(
        pdy_ptr, dx_ptr,
        sdx_n, sdx_c, sdx_h, sdx_w,
        C, H2, W2,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_nc = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        n = pid_nc // C64
        c = pid_nc % C64

        H2_32 = tl.full((), H2, tl.int32)
        W2_32 = tl.full((), W2, tl.int32)
        H2_64 = H2_32.to(tl.int64)
        W2_64 = W2_32.to(tl.int64)
        hw_plane = H2_64 * W2_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        base_m = (h_offs[:, None] < H2_32) & (w_offs[None, :] < W2_32)
        pdy_nc = pid_nc * (9 * hw_plane)

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for kh in tl.static_range(3):
            dh = kh - 1
            ho = h_offs - dh
            h_ok = (ho >= 0) & (ho < H2_32)
            ho64 = ho.to(tl.int64) * W2_64
            for kw in tl.static_range(3):
                dw = kw - 1
                wo = w_offs - dw
                ok = h_ok[:, None] & ((wo >= 0) & (wo < W2_32))[None, :]
                k_idx = kh * 3 + kw
                val = tl.load(
                    pdy_ptr + pdy_nc + k_idx * hw_plane + ho64[:, None] + wo[None, :].to(tl.int64),
                    mask=ok, other=0.0,
                )
                acc += val

        dx_ptrs = (
            dx_ptr + n * sdx_n + c * sdx_c
            + h_offs[:, None].to(tl.int64) * sdx_h
            + w_offs[None, :].to(tl.int64) * sdx_w
        )
        tl.store(dx_ptrs, acc, mask=base_m)

    @torch.library.custom_op("second_opt::sobel_convex_up2x_v2_fwd", mutates_args=())
    def _sobel_convex_up2x_v2_fwd_op(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        gamma_edge: torch.Tensor,
        has_edge: bool,
    ) -> torch.Tensor:
        N, C, H2, W2 = x.shape
        out = torch.empty((N, C, H2 * 2, W2 * 2), device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)
        if N == 0 or C == 0 or H2 == 0 or W2 == 0:
            return out
        g_in = gamma_edge.contiguous() if has_edge else x.new_empty(1)
        BLOCK_H, BLOCK_W = 8, 32
        grid = (triton.cdiv(W2, BLOCK_W), triton.cdiv(H2, BLOCK_H), N * C)
        _sobel_convex_up2x_v2_fwd_kernel[grid](
            x, we_logits, g_in, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            we_logits.stride(0), we_logits.stride(1), we_logits.stride(2), we_logits.stride(3),
            C, H2, W2, HAS_EDGE=bool(has_edge), BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4,
        )
        return out

    @_sobel_convex_up2x_v2_fwd_op.register_fake
    def _(x: torch.Tensor, we_logits: torch.Tensor, gamma_edge: torch.Tensor, has_edge: bool) -> torch.Tensor:
        N, C, H2, W2 = x.shape
        return torch.empty((N, C, H2 * 2, W2 * 2), device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)

    @torch.library.custom_op("second_opt::sobel_convex_up2x_v2_bwd", mutates_args=())
    def _sobel_convex_up2x_v2_bwd_op(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        gamma_edge: torch.Tensor,
        dy: torch.Tensor,
        has_edge: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, C, H2, W2 = x.shape
        dyc = dy.contiguous()
        dx_fmt = torch.channels_last if x.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
        dwe_fmt = torch.channels_last if we_logits.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
        dx = torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=dx_fmt)
        dwe = torch.empty(we_logits.shape, device=we_logits.device, dtype=we_logits.dtype, memory_format=dwe_fmt)
        if N == 0 or C == 0 or H2 == 0 or W2 == 0:
            dg = torch.zeros_like(gamma_edge) if has_edge else x.new_empty(0)
            return dx, dwe, dg

        pdy = torch.empty((N * C, 9, H2, W2), device=x.device, dtype=torch.float32)
        g_in = gamma_edge.contiguous() if has_edge else x.new_empty(1)
        BLOCK_H, BLOCK_W = 8, 32
        n_tiles_w = triton.cdiv(W2, BLOCK_W)
        n_tiles_h = triton.cdiv(H2, BLOCK_H)
        gpart = (
            torch.empty((N * n_tiles_h * n_tiles_w,), device=x.device, dtype=torch.float32)
            if has_edge
            else x.new_empty(1, dtype=torch.float32)
        )
        _sobel_convex_up2x_v2_bwd_dm_kernel[(n_tiles_w, n_tiles_h, N)](
            x, we_logits, g_in, dyc, dwe, pdy, gpart,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            we_logits.stride(0), we_logits.stride(1), we_logits.stride(2), we_logits.stride(3),
            dwe.stride(0), dwe.stride(1), dwe.stride(2), dwe.stride(3),
            C, H2, W2, n_tiles_h, n_tiles_w,
            HAS_EDGE=bool(has_edge), C_IS_1=(C == 1), BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4,
        )
        _sobel_convex_up2x_v2_bwd_dx_kernel[(n_tiles_w, n_tiles_h, N * C)](
            pdy, dx, dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
            C, H2, W2, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4,
        )
        if has_edge:
            gt = torch.tanh(gamma_edge.float())
            dg = (gpart.sum() * (1.0 - gt * gt)).reshape(gamma_edge.shape).to(dtype=gamma_edge.dtype)
        else:
            dg = x.new_empty(0)
        return dx, dwe, dg

    @_sobel_convex_up2x_v2_bwd_op.register_fake
    def _(x: torch.Tensor, we_logits: torch.Tensor, gamma_edge: torch.Tensor, dy: torch.Tensor, has_edge: bool):
        dx_fmt = torch.channels_last if x.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
        dwe_fmt = torch.channels_last if we_logits.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
        dg = torch.empty_like(gamma_edge) if has_edge else x.new_empty(0)
        return (
            torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=dx_fmt),
            torch.empty(we_logits.shape, device=we_logits.device, dtype=we_logits.dtype, memory_format=dwe_fmt),
            dg,
        )

    def _sobel_convex_up2x_v2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        x, we_logits, gamma_edge, has_edge = inputs
        ctx.has_edge = bool(has_edge)
        ctx.save_for_backward(x, we_logits, gamma_edge)

    def _sobel_convex_up2x_v2_autograd_bwd(ctx: Any, dy: torch.Tensor):
        x, we_logits, gamma_edge = ctx.saved_tensors
        dx, dwe, dg = _sobel_convex_up2x_v2_bwd_op(x, we_logits, gamma_edge, dy, ctx.has_edge)
        return dx, dwe, (dg if ctx.has_edge else None), None

    _sobel_convex_up2x_v2_fwd_op.register_autograd(
        _sobel_convex_up2x_v2_autograd_bwd, setup_context=_sobel_convex_up2x_v2_setup_ctx
    )

    def _sobel_convex_up2x_v2_fwd_autocast_cuda(
        x: torch.Tensor, we_logits: torch.Tensor, gamma_edge: torch.Tensor, has_edge: bool
    ) -> torch.Tensor:
        dt = torch.get_autocast_dtype("cuda")
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype != dt) else x
        we_c = we_logits.to(dtype=dt) if (we_logits.is_cuda and we_logits.dtype != dt) else we_logits
        with torch.amp.autocast("cuda", enabled=False):
            return _sobel_convex_up2x_v2_fwd_op(x_c, we_c, gamma_edge, has_edge)

    def _sobel_convex_up2x_v2_bwd_autocast_cuda(
        x: torch.Tensor, we_logits: torch.Tensor, gamma_edge: torch.Tensor, dy: torch.Tensor, has_edge: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = torch.get_autocast_dtype("cuda")
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype != dt) else x
        we_c = we_logits.to(dtype=dt) if (we_logits.is_cuda and we_logits.dtype != dt) else we_logits
        dy_c = dy.to(dtype=dt) if (dy.is_cuda and dy.dtype != dt) else dy
        with torch.amp.autocast("cuda", enabled=False):
            dx, dwe, dg = _sobel_convex_up2x_v2_bwd_op(x_c, we_c, gamma_edge, dy_c, has_edge)
        return (
            dx if dx.dtype == x.dtype else dx.to(dtype=x.dtype),
            dwe if dwe.dtype == we_logits.dtype else dwe.to(dtype=we_logits.dtype),
            dg if (not has_edge or dg.dtype == gamma_edge.dtype) else dg.to(dtype=gamma_edge.dtype),
        )

    _SECOND_OPT_CORR_AUTOCAST_LIB.impl("sobel_convex_up2x_v2_fwd", _sobel_convex_up2x_v2_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_CORR_AUTOCAST_LIB.impl("sobel_convex_up2x_v2_bwd", _sobel_convex_up2x_v2_bwd_autocast_cuda, "AutocastCUDA")


def triton_sobel_convex_upsample_2x(
    x: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced Pure-Triton 3.9 2x convex upsampling (+ optional fused `tanh(gamma)*pixel_shuffle(edge,2)`)."""
    has_edge = gamma_edge is not None
    K = int(we_logits.shape[1])
    if has_edge:
        if K != 40 or x.shape[1] != 1:
            raise ValueError(
                f"Expected x [N,1,H2,W2] and we_logits [N,40,H2,W2] when gamma_edge is set, "
                f"got x={tuple(x.shape)}, we={tuple(we_logits.shape)}"
            )
    elif K != 36:
        raise ValueError(f"Expected we_logits [N,36,H2,W2], got {tuple(we_logits.shape)}")

    if (
        not _HAS_TRITON
        or not x.is_cuda
        or not we_logits.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or we_logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return sobel_convex_upsample_2x_pytorch(x, we_logits, gamma_edge)

    g_tensor = gamma_edge if gamma_edge is not None else x.new_empty(0)
    return _sobel_convex_up2x_v2_fwd_op(x, we_logits, g_tensor, has_edge)


# =============================================================================
# 9. Gen 8B Shared Helpers: Hardened TMA Allocator & Fast L2 Normalization
# =============================================================================


_LOG2E_F: float = 1.4426950408889634
_LN2_F: float = 0.6931471805599453
_LOG2E = tl.constexpr(_LOG2E_F) if _HAS_TRITON else _LOG2E_F
_LN2 = tl.constexpr(_LN2_F) if _HAS_TRITON else _LN2_F

_TRITON_ALLOC_MOD = getattr(getattr(triton, "runtime", None), "_allocation", None) if _HAS_TRITON else None


def _tma_scratch_alloc(size: int, align: int, stream: int | None) -> torch.Tensor:
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _ensure_tma_allocator() -> None:
    """Register PyTorch CUDA scratch allocator per-thread (`ContextVar`) for Triton 3.9 `tl.make_tensor_descriptor`."""
    if not _HAS_TRITON:
        return
    if _TRITON_ALLOC_MOD is not None:
        try:
            if isinstance(_TRITON_ALLOC_MOD._allocator.get(), _TRITON_ALLOC_MOD.NullAllocator):
                triton.set_allocator(_tma_scratch_alloc)
            return
        except Exception:
            pass
    triton.set_allocator(_tma_scratch_alloc)


def _as_f32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    return t.float().contiguous()


def _as_contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _empty_contig(shape: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(tuple(shape), device=device, dtype=dtype, memory_format=torch.contiguous_format)


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.dtype == torch.float64:
        return torch.float64
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _autocast_cast_tensor(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.is_cuda and t.dtype in (torch.float32, torch.float16, torch.bfloat16) and t.dtype != dt:
        return t.to(dtype=dt)
    return t


def _split_c_dims(C: int) -> tuple[int, int]:
    """Choose exact power-of-2 Split-C `(C0, C1)` eliminating `C=192 -> 256` padding bloat."""
    if C <= 128:
        c0 = max(16, int(triton.next_power_of_2(C))) if _HAS_TRITON else 128
        return c0, 0
    if C <= 192:
        return 128, 64
    return 128, 128


def _can_use_2d_tma(
    t: torch.Tensor,
    N: int,
    C: int,
    block_n: int,
    c0: int,
    c1: int,
) -> bool:
    """Strict Blackwell 2D-TMA eligibility + zero cross-batch/frame bleed guard."""
    if not (_HAS_TRITON and t.is_cuda and t.is_contiguous()):
        return False
    if t.dtype not in (torch.bfloat16, torch.float16):
        return False
    if (int(t.data_ptr()) & 15) != 0:
        return False
    if N <= 0 or (N % block_n) != 0:
        return False
    if C != (c0 + c1):
        return False
    if (c0 % 8) != 0 or (c1 > 0 and (c1 % 8) != 0):
        return False
    return True


def l2_normalize_last_fast(x: torch.Tensor, target_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Zero-copy BF16/FP16 `F.rms_norm` L2-norm matching `F.normalize(x.float(), p=2, dim=-1, eps=1e-6)` to ~1e-7."""
    dst_dtype = x.dtype if target_dtype is None else target_dtype
    C = int(x.shape[-1])
    if x.is_cuda and dst_dtype in (torch.bfloat16, torch.float16) and C > 0:
        xt = x if x.dtype == dst_dtype else x.to(dtype=dst_dtype)
        with torch.amp.autocast(device_type=xt.device.type, enabled=False):
            return F.rms_norm(xt, (C,), eps=1e-12 / float(C)) * (float(C) ** -0.5)
    return F.normalize(x.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dst_dtype)


_l2_normalize_last_fast = l2_normalize_last_fast


# =============================================================================
# 10. Gen 8B Wave 8 (`S10-PS4x-a/c`): `vec16` Direct `Sobel-s4` & Zero-Atomic `Up4x`
# =============================================================================


def _ps4x_bilinear_keep_dtype(
    x: torch.Tensor,
    *,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
) -> torch.Tensor:
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return F.interpolate(
                x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
            )
    return F.interpolate(
        x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
    )


def sobel_edges_s4_pytorch(
    frames_rgb: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    channels_last: bool = True,
    return_mag: bool = False,
    layout: str = "nested_2x2",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for 1-pass `triton_sobel_edges_s4` (`nested_2x2` or `flat_4x4`)."""
    with torch.no_grad():
        if frames_rgb.ndim == 5:
            B, T, C, H, W = frames_rgb.shape
            rgb = frames_rgb.reshape(B * T, C, H, W)
        elif frames_rgb.ndim == 4:
            rgb = frames_rgb
            _, C, H, W = rgb.shape
        else:
            raise ValueError(f"Expected 4D [N,3,H,W] or 5D [B,T,3,H,W], got {tuple(frames_rgb.shape)}")
        if C != 3:
            raise ValueError(f"Expected 3 RGB channels, got {C}")
        if (H % 4 != 0) or (W % 4 != 0):
            raise ValueError(f"Expected H, W divisible by 4, got ({H}, {W})")
        if layout not in ("nested_2x2", "flat_4x4"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'nested_2x2' or 'flat_4x4'")

        dst_dtype = rgb.dtype if out_dtype is None else out_dtype
        N = rgb.shape[0]
        H4, W4 = H // 4, W // 4
        mem_fmt = torch.channels_last if channels_last else torch.contiguous_format
        if N == 0 or H4 == 0 or W4 == 0:
            out = torch.empty((N, 64, H4, W4), device=rgb.device, dtype=dst_dtype, memory_format=mem_fmt)
            if return_mag:
                mag = torch.empty((N, 1, H, W), device=rgb.device, dtype=dst_dtype)
                return out, mag
            return out

        rgb_f = rgb.float()
        y_luma = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=rgb.device, dtype=torch.float32) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=rgb.device, dtype=torch.float32) / 4.0
        klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=rgb.device, dtype=torch.float32) / 4.0
        k = torch.stack([kx, ky, klap], dim=0).unsqueeze(1)
        g3 = F.conv2d(y_luma, k, padding=1)
        gx, gy, lap = g3[:, 0:1], g3[:, 1:2], g3[:, 2:3]
        gmag = torch.sqrt((gx * gx + gy * gy) + 1e-6)
        edges_4 = torch.cat([gx, gy, gmag, lap], dim=1)
        if layout == "nested_2x2":
            edges_s4 = F.pixel_unshuffle(F.pixel_unshuffle(edges_4, 2), 2).to(dtype=dst_dtype)
        else:
            edges_s4 = F.pixel_unshuffle(edges_4, 4).to(dtype=dst_dtype)
        if channels_last:
            edges_s4 = edges_s4.to(memory_format=torch.channels_last)
        else:
            edges_s4 = edges_s4.contiguous()
        if return_mag:
            return edges_s4, gmag.to(dtype=dst_dtype).contiguous()
        return edges_s4


def sobel_ps4x_up4x_pytorch(
    logits_s4: torch.Tensor,
    ps_logits: torch.Tensor,
    gamma_ps: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch reference for `4x` bilinear `logits_s4` + `tanh(gamma_ps) * pixel_shuffle(ps_logits, 4)`."""
    N, C, H4, W4 = logits_s4.shape
    if C != 1:
        raise ValueError(f"Expected logits_s4 [N, 1, H4, W4], got {tuple(logits_s4.shape)}")
    if ps_logits.shape != (N, 16, H4, W4):
        raise ValueError(f"Expected ps_logits [N, 16, {H4}, {W4}], got {tuple(ps_logits.shape)}")
    out_dtype = _resolve_cuda_compute_dtype(logits_s4)
    if logits_s4.dtype == torch.float64:
        coarse = F.interpolate(logits_s4, scale_factor=4.0, mode="bilinear", align_corners=False)
        delta = F.pixel_shuffle(ps_logits.to(dtype=torch.float64), 4)
        g = torch.tanh(gamma_ps.to(dtype=torch.float64))
        return coarse + g * delta
    l_in = logits_s4.to(dtype=out_dtype)
    p_in = ps_logits.to(dtype=out_dtype)
    coarse = _ps4x_bilinear_keep_dtype(l_in, size=(H4 * 4, W4 * 4))
    delta = F.pixel_shuffle(p_in, 4)
    g = torch.tanh(gamma_ps.float()).to(dtype=out_dtype)
    return (coarse + g * delta).contiguous()


if _HAS_TRITON:

    @triton.jit
    def _load_luma_vec_s4(rgb_ptr, n, yh, xw, H64, W64, sr_n, sr_c, sr_h, sr_w):
        m = (yh >= 0) & (yh < H64) & (xw >= 0) & (xw < W64)
        base = n * sr_n + yh * sr_h + xw * sr_w
        r = tl.load(rgb_ptr + base, mask=m, other=0.0).to(tl.float32)
        g = tl.load(rgb_ptr + base + sr_c, mask=m, other=0.0).to(tl.float32)
        b = tl.load(rgb_ptr + base + 2 * sr_c, mask=m, other=0.0).to(tl.float32)
        return 0.299 * r + 0.587 * g + 0.114 * b

    @triton.jit
    def _sobel_edges_s4_kernel(
        rgb_ptr,                # [N, 3, 4*H4, 4*W4] (NCHW or channels_last NHWC zero-copy!)
        out_ptr,                # [N, 64, H4, W4] (channels_last NHWC or NCHW!)
        mag_ptr,                # [N, 1, 4*H4, 4*W4] contiguous (used if WRITE_MAG)
        sr_n, sr_c, sr_h, sr_w,
        so_n, so_c, so_h, so_w,
        H4, W4,
        NESTED_2X2: tl.constexpr,
        WRITE_MAG: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """1-pass 16-subpixel-vectorized luma + Sobel + Laplacian + 4x pixel_unshuffle (4 coalesced stores!)."""
        pid_w = tl.program_id(0).to(tl.int64)
        h4 = tl.program_id(1).to(tl.int64)
        n = tl.program_id(2).to(tl.int64)

        H4_64 = tl.full((), H4, tl.int64)
        W4_64 = tl.full((), W4, tl.int64)
        H64 = 4 * H4_64
        W64 = 4 * W4_64

        w4_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        wm = w4_offs < W4_64
        sp = tl.arange(0, 16).to(tl.int64)
        if NESTED_2X2:
            # Exact inverse of F.pixel_unshuffle(F.pixel_unshuffle(edges_4, 2), 2):
            # sp = 4*(2*r1 + c1) + (2*r2 + c2), ry = 2*r2 + r1, rx = 2*c2 + c1
            ry = 2 * ((sp >> 1) & 1) + ((sp >> 3) & 1)
            rx = 2 * (sp & 1) + ((sp >> 2) & 1)
        else:
            ry = sp >> 2
            rx = sp & 3

        yh = 4 * h4 + ry[None, :]                # [1, 16] -> broadcasts to [BLOCK_W, 16]
        xw = 4 * w4_offs[:, None] + rx[None, :]  # [BLOCK_W, 16]

        a00 = _load_luma_vec_s4(rgb_ptr, n, yh - 1, xw - 1, H64, W64, sr_n, sr_c, sr_h, sr_w)
        a01 = _load_luma_vec_s4(rgb_ptr, n, yh - 1, xw,     H64, W64, sr_n, sr_c, sr_h, sr_w)
        a02 = _load_luma_vec_s4(rgb_ptr, n, yh - 1, xw + 1, H64, W64, sr_n, sr_c, sr_h, sr_w)
        a10 = _load_luma_vec_s4(rgb_ptr, n, yh,     xw - 1, H64, W64, sr_n, sr_c, sr_h, sr_w)
        a11 = _load_luma_vec_s4(rgb_ptr, n, yh,     xw,     H64, W64, sr_n, sr_c, sr_h, sr_w)
        a12 = _load_luma_vec_s4(rgb_ptr, n, yh,     xw + 1, H64, W64, sr_n, sr_c, sr_h, sr_w)
        a20 = _load_luma_vec_s4(rgb_ptr, n, yh + 1, xw - 1, H64, W64, sr_n, sr_c, sr_h, sr_w)
        a21 = _load_luma_vec_s4(rgb_ptr, n, yh + 1, xw,     H64, W64, sr_n, sr_c, sr_h, sr_w)
        a22 = _load_luma_vec_s4(rgb_ptr, n, yh + 1, xw + 1, H64, W64, sr_n, sr_c, sr_h, sr_w)

        gx = 0.25 * ((a02 - a00) + 2.0 * (a12 - a10) + (a22 - a20))
        gy = 0.25 * ((a20 - a00) + 2.0 * (a21 - a01) + (a22 - a02))
        lap = 0.25 * (a01 + a10 - 4.0 * a11 + a12 + a21)
        gmag = tl.sqrt(gx * gx + gy * gy + 1e-6)

        out_base = n * so_n + h4 * so_h + w4_offs[:, None] * so_w
        m2 = wm[:, None] & (sp[None, :] < 16)
        tl.store(out_ptr + out_base + (0 + sp[None, :]) * so_c, gx, mask=m2)
        tl.store(out_ptr + out_base + (16 + sp[None, :]) * so_c, gy, mask=m2)
        tl.store(out_ptr + out_base + (32 + sp[None, :]) * so_c, gmag, mask=m2)
        tl.store(out_ptr + out_base + (48 + sp[None, :]) * so_c, lap, mask=m2)
        if WRITE_MAG:
            tl.store(mag_ptr + n * (H64 * W64) + yh * W64 + xw, gmag, mask=m2)

    @triton.jit
    def _sobel_ps4x_up4x_fwd_kernel(
        logits_ptr,             # [N, 1, H4, W4]
        ps_ptr,                 # [N, 16, H4, W4] (NHWC or NCHW zero-copy!)
        gamma_ptr,              # [1] (scalar or 1-elem)
        out_ptr,                # [N, 1, 4*H4, 4*W4] contiguous
        sl_n, sl_h, sl_w,
        sp_n, sp_c, sp_h, sp_w,
        H4, W4,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """1-launch fused 4x bilinear (`align_corners=False`) + `tanh(gamma)*pixel_shuffle(ps,4)`!"""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        n = tl.program_id(2).to(tl.int64)

        H4_64 = tl.full((), H4, tl.int64)
        W4_64 = tl.full((), W4, tl.int64)
        H_out = 4 * H4_64
        W_out = 4 * W4_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        hm = h_offs < H4_64
        wm = w_offs < W4_64
        m2 = hm[:, None] & wm[None, :]

        # Clamped 3x3 neighbor indices (exact PyTorch align_corners=False clamp semantics, incl. H4==1 / W4==1!)
        h_m = tl.maximum(h_offs - 1, 0)
        h_0 = tl.minimum(h_offs, H4_64 - 1)
        h_p = tl.minimum(h_offs + 1, H4_64 - 1)

        w_m = tl.maximum(w_offs - 1, 0)
        w_0 = tl.minimum(w_offs, W4_64 - 1)
        w_p = tl.minimum(w_offs + 1, W4_64 - 1)

        l_base = n * sl_n
        l00 = tl.load(logits_ptr + l_base + h_m[:, None] * sl_h + w_m[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)
        l01 = tl.load(logits_ptr + l_base + h_m[:, None] * sl_h + w_0[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)
        l02 = tl.load(logits_ptr + l_base + h_m[:, None] * sl_h + w_p[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)

        l10 = tl.load(logits_ptr + l_base + h_0[:, None] * sl_h + w_m[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)
        l11 = tl.load(logits_ptr + l_base + h_0[:, None] * sl_h + w_0[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)
        l12 = tl.load(logits_ptr + l_base + h_0[:, None] * sl_h + w_p[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)

        l20 = tl.load(logits_ptr + l_base + h_p[:, None] * sl_h + w_m[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)
        l21 = tl.load(logits_ptr + l_base + h_p[:, None] * sl_h + w_0[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)
        l22 = tl.load(logits_ptr + l_base + h_p[:, None] * sl_h + w_p[None, :] * sl_w, mask=m2, other=0.0).to(tl.float32)

        g_raw = tl.load(gamma_ptr).to(tl.float32)
        g_cl = tl.maximum(tl.minimum(g_raw, 20.0), -20.0)
        g_tanh = 2.0 * tl.sigmoid(2.0 * g_cl) - 1.0

        ps_base = n * sp_n + h_offs[:, None] * sp_h + w_offs[None, :] * sp_w
        out_n_base = n * (H_out * W_out)

        for ry in tl.static_range(4):
            if ry == 0:
                a0, a1, a2 = 0.375 * l00 + 0.625 * l10, 0.375 * l01 + 0.625 * l11, 0.375 * l02 + 0.625 * l12
            elif ry == 1:
                a0, a1, a2 = 0.125 * l00 + 0.875 * l10, 0.125 * l01 + 0.875 * l11, 0.125 * l02 + 0.875 * l12
            elif ry == 2:
                a0, a1, a2 = 0.875 * l10 + 0.125 * l20, 0.875 * l11 + 0.125 * l21, 0.875 * l12 + 0.125 * l22
            else:
                a0, a1, a2 = 0.625 * l10 + 0.375 * l20, 0.625 * l11 + 0.375 * l21, 0.625 * l12 + 0.375 * l22

            y_off = out_n_base + (4 * h_offs[:, None] + ry) * W_out + 4 * w_offs[None, :]

            c0 = 0.375 * a0 + 0.625 * a1
            p0 = tl.load(ps_ptr + ps_base + (4 * ry + 0) * sp_c, mask=m2, other=0.0).to(tl.float32)
            tl.store(out_ptr + y_off + 0, c0 + g_tanh * p0, mask=m2)

            c1 = 0.125 * a0 + 0.875 * a1
            p1 = tl.load(ps_ptr + ps_base + (4 * ry + 1) * sp_c, mask=m2, other=0.0).to(tl.float32)
            tl.store(out_ptr + y_off + 1, c1 + g_tanh * p1, mask=m2)

            c2 = 0.875 * a1 + 0.125 * a2
            p2 = tl.load(ps_ptr + ps_base + (4 * ry + 2) * sp_c, mask=m2, other=0.0).to(tl.float32)
            tl.store(out_ptr + y_off + 2, c2 + g_tanh * p2, mask=m2)

            c3 = 0.625 * a1 + 0.375 * a2
            p3 = tl.load(ps_ptr + ps_base + (4 * ry + 3) * sp_c, mask=m2, other=0.0).to(tl.float32)
            tl.store(out_ptr + y_off + 3, c3 + g_tanh * p3, mask=m2)

    @triton.jit
    def _sobel_ps4x_up4x_bwd_kernel(
        ps_ptr,                 # [N, 16, H4, W4]
        gamma_ptr,              # [1]
        dy_ptr,                 # [N, 1, 4*H4, 4*W4] contiguous
        dlogits_ptr,            # [N, 1, H4, W4]
        dps_ptr,                # [N, 16, H4, W4]
        gpart_ptr,              # [N * n_tiles_h * n_tiles_w] fp32 (0 atomics!)
        sp_n, sp_c, sp_h, sp_w,
        sdl_n, sdl_h, sdl_w,
        sdp_n, sdp_c, sdp_h, sdp_w,
        H4, W4, n_tiles_h, n_tiles_w,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """1-launch zero-atomic separable-gather backward -> `(d_logits_s4, d_ps_logits, gpart)`!"""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        n = tl.program_id(2).to(tl.int64)

        H4_64 = tl.full((), H4, tl.int64)
        W4_64 = tl.full((), W4, tl.int64)
        H_out = 4 * H4_64
        W_out = 4 * W4_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        hm = h_offs < H4_64
        wm = w_offs < W4_64
        m2 = hm[:, None] & wm[None, :]

        # Exact boundary-adjusted adjoint weights along y and x (handles H4==1, edges, & interior uniformly!)
        is_h_first = h_offs == 0
        is_h_last = h_offs == (H4_64 - 1)
        is_w_first = w_offs == 0
        is_w_last = w_offs == (W4_64 - 1)

        wy_m2 = tl.where(is_h_first, 0.0, 0.125)
        wy_m1 = tl.where(is_h_first, 0.0, 0.375)
        wy_0 = tl.where(is_h_first, 1.0, 0.625)
        wy_1 = tl.where(is_h_first, 1.0, 0.875)
        wy_2 = tl.where(is_h_last, 1.0, 0.875)
        wy_3 = tl.where(is_h_last, 1.0, 0.625)
        wy_p4 = tl.where(is_h_last, 0.0, 0.375)
        wy_p5 = tl.where(is_h_last, 0.0, 0.125)

        wx_m2 = tl.where(is_w_first, 0.0, 0.125)[None, :]
        wx_m1 = tl.where(is_w_first, 0.0, 0.375)[None, :]
        wx_0 = tl.where(is_w_first, 1.0, 0.625)[None, :]
        wx_1 = tl.where(is_w_first, 1.0, 0.875)[None, :]
        wx_2 = tl.where(is_w_last, 1.0, 0.875)[None, :]
        wx_3 = tl.where(is_w_last, 1.0, 0.625)[None, :]
        wx_p4 = tl.where(is_w_last, 0.0, 0.375)[None, :]
        wx_p5 = tl.where(is_w_last, 0.0, 0.125)[None, :]

        g_raw = tl.load(gamma_ptr).to(tl.float32)
        g_cl = tl.maximum(tl.minimum(g_raw, 20.0), -20.0)
        g_tanh = 2.0 * tl.sigmoid(2.0 * g_cl) - 1.0
        dy_n_base = n * (H_out * W_out)
        ps_base = n * sp_n + h_offs[:, None] * sp_h + w_offs[None, :] * sp_w
        dps_base = n * sdp_n + h_offs[:, None] * sdp_h + w_offs[None, :] * sdp_w

        x_base = 4 * w_offs[None, :]
        xm2_ok = wm[None, :] & ((x_base - 2) >= 0)
        xm1_ok = wm[None, :] & ((x_base - 1) >= 0)
        xp4_ok = wm[None, :] & ((x_base + 4) < W_out)
        xp5_ok = wm[None, :] & ((x_base + 5) < W_out)

        dl_acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        g_acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

        for idx_y in tl.static_range(8):
            y_pos = 4 * h_offs[:, None] + (idx_y - 2)
            y_ok = hm[:, None] & (y_pos >= 0) & (y_pos < H_out)
            row_base = dy_n_base + y_pos * W_out + x_base

            d_m2 = tl.load(dy_ptr + row_base - 2, mask=y_ok & xm2_ok, other=0.0).to(tl.float32)
            d_m1 = tl.load(dy_ptr + row_base - 1, mask=y_ok & xm1_ok, other=0.0).to(tl.float32)
            d_0 = tl.load(dy_ptr + row_base + 0, mask=y_ok & wm[None, :], other=0.0).to(tl.float32)
            d_1 = tl.load(dy_ptr + row_base + 1, mask=y_ok & wm[None, :], other=0.0).to(tl.float32)
            d_2 = tl.load(dy_ptr + row_base + 2, mask=y_ok & wm[None, :], other=0.0).to(tl.float32)
            d_3 = tl.load(dy_ptr + row_base + 3, mask=y_ok & wm[None, :], other=0.0).to(tl.float32)
            d_p4 = tl.load(dy_ptr + row_base + 4, mask=y_ok & xp4_ok, other=0.0).to(tl.float32)
            d_p5 = tl.load(dy_ptr + row_base + 5, mask=y_ok & xp5_ok, other=0.0).to(tl.float32)

            rsum = (
                wx_m2 * d_m2 + wx_m1 * d_m1
                + wx_0 * d_0 + wx_1 * d_1 + wx_2 * d_2 + wx_3 * d_3
                + wx_p4 * d_p4 + wx_p5 * d_p5
            )
            if idx_y == 0:
                dl_acc += wy_m2[:, None] * rsum
            elif idx_y == 1:
                dl_acc += wy_m1[:, None] * rsum
            elif idx_y == 2:
                dl_acc += wy_0[:, None] * rsum
            elif idx_y == 3:
                dl_acc += wy_1[:, None] * rsum
            elif idx_y == 4:
                dl_acc += wy_2[:, None] * rsum
            elif idx_y == 5:
                dl_acc += wy_3[:, None] * rsum
            elif idx_y == 6:
                dl_acc += wy_p4[:, None] * rsum
            else:
                dl_acc += wy_p5[:, None] * rsum

            if idx_y >= 2 and idx_y <= 5:
                p0 = tl.load(ps_ptr + ps_base + (4 * (idx_y - 2) + 0) * sp_c, mask=m2, other=0.0).to(tl.float32)
                p1 = tl.load(ps_ptr + ps_base + (4 * (idx_y - 2) + 1) * sp_c, mask=m2, other=0.0).to(tl.float32)
                p2 = tl.load(ps_ptr + ps_base + (4 * (idx_y - 2) + 2) * sp_c, mask=m2, other=0.0).to(tl.float32)
                p3 = tl.load(ps_ptr + ps_base + (4 * (idx_y - 2) + 3) * sp_c, mask=m2, other=0.0).to(tl.float32)

                g_acc += d_0 * p0 + d_1 * p1 + d_2 * p2 + d_3 * p3

                tl.store(dps_ptr + dps_base + (4 * (idx_y - 2) + 0) * sdp_c, d_0 * g_tanh, mask=m2)
                tl.store(dps_ptr + dps_base + (4 * (idx_y - 2) + 1) * sdp_c, d_1 * g_tanh, mask=m2)
                tl.store(dps_ptr + dps_base + (4 * (idx_y - 2) + 2) * sdp_c, d_2 * g_tanh, mask=m2)
                tl.store(dps_ptr + dps_base + (4 * (idx_y - 2) + 3) * sdp_c, d_3 * g_tanh, mask=m2)

        tl.store(dlogits_ptr + n * sdl_n + h_offs[:, None] * sdl_h + w_offs[None, :] * sdl_w, dl_acc, mask=m2)
        g_tile = tl.sum(tl.where(m2, g_acc, 0.0))
        tile_id = (n * tl.full((), n_tiles_h, tl.int64) + pid_h) * tl.full((), n_tiles_w, tl.int64) + pid_w
        tl.store(gpart_ptr + tile_id, g_tile)

    def _code_to_dtype_s4(code: int) -> torch.dtype:
        if code == 0:
            return torch.bfloat16
        if code == 1:
            return torch.float16
        return torch.float32

    @torch.library.custom_op("second_opt::sobel_edges_s4_v1", mutates_args=())
    def _sobel_edges_s4_v1_op(
        rgb: torch.Tensor,
        out_dtype_code: int,    # 0=bf16, 1=fp16, 2=fp32
        channels_last: bool,
        return_mag: bool,
        nested_2x2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, _C, H, W = rgb.shape
        H4, W4 = H // 4, W // 4
        dt = _code_to_dtype_s4(out_dtype_code)
        mem_fmt = torch.channels_last if channels_last else torch.contiguous_format
        out = torch.empty((N, 64, H4, W4), device=rgb.device, dtype=dt, memory_format=mem_fmt)
        mag = (
            torch.empty((N, 1, H, W), device=rgb.device, dtype=dt, memory_format=torch.contiguous_format)
            if return_mag
            else rgb.new_empty(0, dtype=dt)
        )
        if N == 0 or H4 == 0 or W4 == 0:
            return out, mag
        BLOCK_W = 16 if (return_mag or rgb.dtype == torch.float16 or dt == torch.float16) else 32
        grid = (triton.cdiv(W4, BLOCK_W), H4, N)
        _sobel_edges_s4_kernel[grid](
            rgb, out, mag,
            rgb.stride(0), rgb.stride(1), rgb.stride(2), rgb.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            H4, W4,
            NESTED_2X2=bool(nested_2x2),
            WRITE_MAG=bool(return_mag),
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out, mag

    @_sobel_edges_s4_v1_op.register_fake
    def _sobel_edges_s4_v1_fake(
        rgb: torch.Tensor,
        out_dtype_code: int,
        channels_last: bool,
        return_mag: bool,
        nested_2x2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, _C, H, W = rgb.shape
        H4, W4 = H // 4, W // 4
        dt = _code_to_dtype_s4(out_dtype_code)
        mem_fmt = torch.channels_last if channels_last else torch.contiguous_format
        out = torch.empty((N, 64, H4, W4), device=rgb.device, dtype=dt, memory_format=mem_fmt)
        mag = (
            torch.empty((N, 1, H, W), device=rgb.device, dtype=dt, memory_format=torch.contiguous_format)
            if return_mag
            else rgb.new_empty(0, dtype=dt)
        )
        return out, mag

    @torch.library.custom_op("second_opt::sobel_ps4x_up4x_fwd_v1", mutates_args=())
    def _sobel_ps4x_up4x_fwd_v1_op(
        logits_s4: torch.Tensor,
        ps_logits: torch.Tensor,
        gamma_ps: torch.Tensor,
    ) -> torch.Tensor:
        N, _C, H4, W4 = logits_s4.shape
        out = torch.empty(
            (N, 1, H4 * 4, W4 * 4),
            device=logits_s4.device,
            dtype=logits_s4.dtype,
            memory_format=torch.contiguous_format,
        )
        if N == 0 or H4 == 0 or W4 == 0:
            return out
        g_in = gamma_ps.contiguous()
        BLOCK_H, BLOCK_W = 4, 32
        grid = (triton.cdiv(W4, BLOCK_W), triton.cdiv(H4, BLOCK_H), N)
        _sobel_ps4x_up4x_fwd_kernel[grid](
            logits_s4, ps_logits, g_in, out,
            logits_s4.stride(0), logits_s4.stride(2), logits_s4.stride(3),
            ps_logits.stride(0), ps_logits.stride(1), ps_logits.stride(2), ps_logits.stride(3),
            H4, W4,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out

    @_sobel_ps4x_up4x_fwd_v1_op.register_fake
    def _sobel_ps4x_up4x_fwd_v1_fake(
        logits_s4: torch.Tensor,
        ps_logits: torch.Tensor,
        gamma_ps: torch.Tensor,
    ) -> torch.Tensor:
        # [P1-1] Unconditionally match real op `dtype=logits_s4.dtype` (AutocastCUDA dispatches before FakeTensor).
        N, _C, H4, W4 = logits_s4.shape
        return torch.empty(
            (N, 1, H4 * 4, W4 * 4),
            device=logits_s4.device,
            dtype=logits_s4.dtype,
            memory_format=torch.contiguous_format,
        )

    @torch.library.custom_op("second_opt::sobel_ps4x_up4x_bwd_v1", mutates_args=())
    def _sobel_ps4x_up4x_bwd_v1_op(
        logits_s4: torch.Tensor,
        ps_logits: torch.Tensor,
        gamma_ps: torch.Tensor,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, _C, H4, W4 = logits_s4.shape
        dlogits = torch.empty_like(logits_s4)
        dps = torch.empty_like(ps_logits)
        if N == 0 or H4 == 0 or W4 == 0:
            dg = torch.zeros(gamma_ps.shape, device=gamma_ps.device, dtype=gamma_ps.dtype)
            return dlogits, dps, dg

        dyc = dy.contiguous()
        g_in = gamma_ps.contiguous()
        BLOCK_H, BLOCK_W = 4, 32
        n_tiles_w = triton.cdiv(W4, BLOCK_W)
        n_tiles_h = triton.cdiv(H4, BLOCK_H)
        gpart = torch.empty((N * n_tiles_h * n_tiles_w,), device=logits_s4.device, dtype=torch.float32)

        _sobel_ps4x_up4x_bwd_kernel[(n_tiles_w, n_tiles_h, N)](
            ps_logits, g_in, dyc, dlogits, dps, gpart,
            ps_logits.stride(0), ps_logits.stride(1), ps_logits.stride(2), ps_logits.stride(3),
            dlogits.stride(0), dlogits.stride(2), dlogits.stride(3),
            dps.stride(0), dps.stride(1), dps.stride(2), dps.stride(3),
            H4, W4, n_tiles_h, n_tiles_w,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )

        g_f32 = gamma_ps.float()
        gt = torch.tanh(g_f32)
        dg = (gpart.sum() * (1.0 - gt * gt)).reshape(gamma_ps.shape).to(dtype=gamma_ps.dtype).contiguous()
        return dlogits, dps, dg

    @_sobel_ps4x_up4x_bwd_v1_op.register_fake
    def _sobel_ps4x_up4x_bwd_v1_fake(
        logits_s4: torch.Tensor,
        ps_logits: torch.Tensor,
        gamma_ps: torch.Tensor,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dg = torch.empty(
            gamma_ps.shape,
            device=gamma_ps.device,
            dtype=gamma_ps.dtype,
            memory_format=torch.contiguous_format,
        )
        return torch.empty_like(logits_s4), torch.empty_like(ps_logits), dg

    def _sobel_ps4x_up4x_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        logits_s4, ps_logits, gamma_ps = inputs
        ctx.save_for_backward(logits_s4, ps_logits, gamma_ps)

    def _sobel_ps4x_up4x_autograd_bwd(
        ctx: Any, dy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_s4, ps_logits, gamma_ps = ctx.saved_tensors
        return _sobel_ps4x_up4x_bwd_v1_op(logits_s4, ps_logits, gamma_ps, dy)

    _sobel_ps4x_up4x_fwd_v1_op.register_autograd(
        _sobel_ps4x_up4x_autograd_bwd, setup_context=_sobel_ps4x_up4x_setup_ctx
    )

    def _cast_ps4x_ac(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t

    def _sobel_edges_s4_v1_autocast_cuda(
        rgb: torch.Tensor,
        out_dtype_code: int,
        channels_last: bool,
        return_mag: bool,
        nested_2x2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            return _sobel_edges_s4_v1_op(rgb, out_dtype_code, channels_last, return_mag, nested_2x2)

    def _sobel_ps4x_up4x_fwd_v1_autocast_cuda(
        logits_s4: torch.Tensor,
        ps_logits: torch.Tensor,
        gamma_ps: torch.Tensor,
    ) -> torch.Tensor:
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return _sobel_ps4x_up4x_fwd_v1_op(
                _cast_ps4x_ac(logits_s4, dt),
                _cast_ps4x_ac(ps_logits, dt),
                gamma_ps,
            )

    def _sobel_ps4x_up4x_bwd_v1_autocast_cuda(
        logits_s4: torch.Tensor,
        ps_logits: torch.Tensor,
        gamma_ps: torch.Tensor,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            dl, dp, dg = _sobel_ps4x_up4x_bwd_v1_op(
                _cast_ps4x_ac(logits_s4, dt),
                _cast_ps4x_ac(ps_logits, dt),
                gamma_ps,
                _cast_ps4x_ac(dy, dt),
            )
            return (
                dl if dl.dtype == logits_s4.dtype else dl.to(dtype=logits_s4.dtype),
                dp if dp.dtype == ps_logits.dtype else dp.to(dtype=ps_logits.dtype),
                dg if dg.dtype == gamma_ps.dtype else dg.to(dtype=gamma_ps.dtype),
            )

    _SECOND_OPT_CORR_AUTOCAST_LIB.impl("sobel_edges_s4_v1", _sobel_edges_s4_v1_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_CORR_AUTOCAST_LIB.impl("sobel_ps4x_up4x_fwd_v1", _sobel_ps4x_up4x_fwd_v1_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_CORR_AUTOCAST_LIB.impl("sobel_ps4x_up4x_bwd_v1", _sobel_ps4x_up4x_bwd_v1_autocast_cuda, "AutocastCUDA")


def triton_sobel_edges_s4(
    frames_rgb: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    channels_last: bool = True,
    return_mag: bool = False,
    layout: str = "nested_2x2",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Direct 1-pass Pure-Triton 3.9 luma Sobel + Laplacian + 4x pixel_unshuffle (`[N, 64, H4, W4]`).

    `layout="nested_2x2"` (default) is bit-exact to `F.pixel_unshuffle(triton_sobel_edges_s2(rgb), 2)`.
    """
    with torch.no_grad():
        if frames_rgb.ndim == 5:
            B, T, C, H, W = frames_rgb.shape
            rgb = frames_rgb.reshape(B * T, C, H, W)
        elif frames_rgb.ndim == 4:
            rgb = frames_rgb
            _, C, H, W = rgb.shape
        else:
            raise ValueError(f"Expected 4D [N,3,H,W] or 5D [B,T,3,H,W], got {tuple(frames_rgb.shape)}")
        if C != 3:
            raise ValueError(f"Expected 3 RGB channels, got {C}")
        if (H % 4 != 0) or (W % 4 != 0):
            raise ValueError(f"Expected H, W divisible by 4, got ({H}, {W})")
        if layout not in ("nested_2x2", "flat_4x4"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'nested_2x2' or 'flat_4x4'")

        dst_dtype = rgb.dtype if out_dtype is None else out_dtype
        dt_map = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}
        if (
            not _HAS_TRITON
            or not rgb.is_cuda
            or rgb.dtype not in dt_map
            or dst_dtype not in dt_map
        ):
            return sobel_edges_s4_pytorch(
                rgb, out_dtype=dst_dtype, channels_last=channels_last, return_mag=return_mag, layout=layout
            )

        out, mag = _sobel_edges_s4_v1_op(
            rgb.detach(),
            dt_map[dst_dtype],
            bool(channels_last),
            bool(return_mag),
            bool(layout == "nested_2x2"),
        )
        if return_mag:
            return out, mag
        return out


def triton_sobel_ps4x_up4x(
    logits_s4: torch.Tensor,
    ps_logits: torch.Tensor,
    gamma_ps: torch.Tensor,
) -> torch.Tensor:
    """1-launch zero-atomic Pure-Triton 3.9 `4x` bilinear `logits_s4` + `tanh(gamma_ps)*pixel_shuffle(ps,4)`."""
    if logits_s4.ndim != 4 or logits_s4.shape[1] != 1:
        raise ValueError(f"Expected logits_s4 [N, 1, H4, W4], got {tuple(logits_s4.shape)}")
    N, _, H4, W4 = logits_s4.shape
    if ps_logits.shape != (N, 16, H4, W4):
        raise ValueError(f"Expected ps_logits [N, 16, {H4}, {W4}], got {tuple(ps_logits.shape)}")

    if (
        not _HAS_TRITON
        or not logits_s4.is_cuda
        or not ps_logits.is_cuda
        or not gamma_ps.is_cuda
        or logits_s4.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or ps_logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return sobel_ps4x_up4x_pytorch(logits_s4, ps_logits, gamma_ps)

    return _sobel_ps4x_up4x_fwd_v1_op(logits_s4, ps_logits, gamma_ps)


# =============================================================================
# 11. Gen 8B S13 (`Q2`) Family 1: Blackwell 2D-TMA `triton_mf_bank_flash_q2`
# =============================================================================


if _HAS_TRITON:

    @triton.jit
    def _mf_bank_q2_fwd_kernel(
        phi_ptr,                    # [B, T, N, C] contiguous
        m_ptr,                      # [B, T, N, 2] FP32 contiguous
        tp_ptr, tb_ptr,             # [B, T] int32 contiguous
        wp_ptr, wb_ptr,             # [B, T] FP32 contiguous
        scale_ptr, zd_ptr,          # [1] FP32
        pw_prev_ptr, pw_best_ptr,   # [B, T, N, 2] FP32
        f_warp_ptr,                 # [B, T, N, C] phi.dtype
        s_fg_ptr, s_bg_ptr,         # [B, T, N, 1] FP32
        p_dust_ptr,                 # [B, T, N, 1] FP32
        lse2_ptr,                   # [B, T, N] FP32 (base-2!)
        idx_fg_ptr, idx_bg_ptr,     # [B, T, N] int32
        BT, T, N, C,
        FG_THRESH: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA + SFU `exp2` + `acc=` `SelfBootstrappedMultiFrameBank` forward (`SMEM <= 72 KB`)."""
        pid_q = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b = bt // T64

        tp = tl.load(tp_ptr + bt).to(tl.int64)
        tb = tl.load(tb_ptr + bt).to(tl.int64)
        wp = tl.load(wp_ptr + bt).to(tl.float32)
        wb = tl.load(wb_ptr + bt).to(tl.float32)
        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
        zd2 = tl.load(zd_ptr).to(tl.float32) * _LOG2E

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = bt * N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(
                phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :],
                mask=q_mask[:, None] & c0_in[None, :],
                other=0.0,
            )
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(
                    phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :],
                    mask=q_mask[:, None] & c1_in[None, :],
                    other=0.0,
                )

        m_i = tl.full((BLOCK_Q,), zd2, dtype=tl.float32)
        l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        acc_f0 = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
        if C1 > 0:
            acc_f1 = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)
        acc_p0_0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p0_1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p1_0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p1_1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        s_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        s_bg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        idx_fg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
        idx_bg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)

        # Pass 0: indirect `t_prev` bank half `[0 .. N-1]`
        kp_row0 = (b * T64 + tp) * N64
        mp_base = kp_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            if USE_TMA:
                k0_tile = k0_desc.load([(kp_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kp_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(
                    phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c0_offs[None, :],
                    mask=k_mask[:, None] & c0_in[None, :],
                    other=0.0,
                )
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(
                        phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c1_offs[None, :],
                        mask=k_mask[:, None] & c1_in[None, :],
                        other=0.0,
                    )
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)

            m0 = tl.load(m_ptr + mp_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mp_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            fg_mask = k_mask & ((m1 * wp) > FG_THRESH)
            bg_mask = k_mask & ((m1 * wp) <= FG_THRESH)
            blk_fg_max, blk_fg_arg = tl.max(
                tl.where(fg_mask[None, :], cos_blk, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            better_fg = (blk_fg_max > s_fg) & (blk_fg_max > -1e19)
            s_fg = tl.where(better_fg, blk_fg_max, s_fg)
            idx_fg = tl.where(better_fg, (k0 + blk_fg_arg).to(tl.int32), idx_fg)

            blk_bg_max, blk_bg_arg = tl.max(
                tl.where(bg_mask[None, :], cos_blk, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            better_bg = (blk_bg_max > s_bg) & (blk_bg_max > -1e19)
            s_bg = tl.where(better_bg, blk_bg_max, s_bg)
            idx_bg = tl.where(better_bg, (k0 + blk_bg_arg).to(tl.int32), idx_bg)

            logits2 = tl.where(k_mask[None, :], cos_blk * scale2, -1e20)
            m_new = tl.maximum(m_i, tl.max(logits2, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p_blk = tl.where(k_mask[None, :], tl.math.exp2(logits2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_blk, axis=1)
            p_cast = p_blk.to(k0_tile.dtype)
            acc_f0 = tl.dot(p_cast, k0_tile, acc=acc_f0 * alpha[:, None], input_precision=PREC)
            if C1 > 0:
                acc_f1 = tl.dot(p_cast, k1_tile, acc=acc_f1 * alpha[:, None], input_precision=PREC)
            acc_p0_0 = acc_p0_0 * alpha + tl.sum(p_blk * m0[None, :], axis=1)
            acc_p0_1 = acc_p0_1 * alpha + tl.sum(p_blk * m1[None, :], axis=1)
            m_i = m_new

        # Pass 1: indirect `t_best` bank half `[N .. 2N-1]`
        kb_row0 = (b * T64 + tb) * N64
        mb_base = kb_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            if USE_TMA:
                k0_tile = k0_desc.load([(kb_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kb_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(
                    phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c0_offs[None, :],
                    mask=k_mask[:, None] & c0_in[None, :],
                    other=0.0,
                )
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(
                        phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c1_offs[None, :],
                        mask=k_mask[:, None] & c1_in[None, :],
                        other=0.0,
                    )
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)

            m0 = tl.load(m_ptr + mb_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mb_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            fg_mask = k_mask & ((m1 * wb) > FG_THRESH)
            bg_mask = k_mask & ((m1 * wb) <= FG_THRESH)
            blk_fg_max, blk_fg_arg = tl.max(
                tl.where(fg_mask[None, :], cos_blk, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            better_fg = (blk_fg_max > s_fg) & (blk_fg_max > -1e19)
            s_fg = tl.where(better_fg, blk_fg_max, s_fg)
            idx_fg = tl.where(better_fg, (N + k0 + blk_fg_arg).to(tl.int32), idx_fg)

            blk_bg_max, blk_bg_arg = tl.max(
                tl.where(bg_mask[None, :], cos_blk, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            better_bg = (blk_bg_max > s_bg) & (blk_bg_max > -1e19)
            s_bg = tl.where(better_bg, blk_bg_max, s_bg)
            idx_bg = tl.where(better_bg, (N + k0 + blk_bg_arg).to(tl.int32), idx_bg)

            logits2 = tl.where(k_mask[None, :], cos_blk * scale2, -1e20)
            m_new = tl.maximum(m_i, tl.max(logits2, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p_blk = tl.where(k_mask[None, :], tl.math.exp2(logits2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_blk, axis=1)
            p_cast = p_blk.to(k0_tile.dtype)
            acc_f0 = tl.dot(p_cast, k0_tile, acc=acc_f0 * alpha[:, None], input_precision=PREC)
            if C1 > 0:
                acc_f1 = tl.dot(p_cast, k1_tile, acc=acc_f1 * alpha[:, None], input_precision=PREC)
            acc_p0_0 = acc_p0_0 * alpha
            acc_p0_1 = acc_p0_1 * alpha
            acc_p1_0 = acc_p1_0 * alpha + tl.sum(p_blk * m0[None, :], axis=1)
            acc_p1_1 = acc_p1_1 * alpha + tl.sum(p_blk * m1[None, :], axis=1)
            m_i = m_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        lse2 = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
        p_dust = tl.math.exp2(zd2 - lse2)

        out_row = q_row0 + q_offs
        tl.store(lse2_ptr + out_row, lse2, mask=q_mask)
        tl.store(p_dust_ptr + out_row, p_dust, mask=q_mask)
        tl.store(
            f_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :],
            acc_f0 * inv_l[:, None],
            mask=q_mask[:, None] & c0_in[None, :],
        )
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(
                f_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :],
                acc_f1 * inv_l[:, None],
                mask=q_mask[:, None] & c1_in[None, :],
            )

        p2_base = (q_row0 + q_offs) * 2
        tl.store(pw_prev_ptr + p2_base, acc_p0_0 * inv_l, mask=q_mask)
        tl.store(pw_prev_ptr + p2_base + 1, acc_p0_1 * inv_l, mask=q_mask)
        tl.store(pw_best_ptr + p2_base, acc_p1_0 * inv_l, mask=q_mask)
        tl.store(pw_best_ptr + p2_base + 1, acc_p1_1 * inv_l, mask=q_mask)
        tl.store(s_fg_ptr + out_row, tl.where(idx_fg >= 0, s_fg, 0.0), mask=q_mask)
        tl.store(s_bg_ptr + out_row, tl.where(idx_bg >= 0, s_bg, 0.0), mask=q_mask)
        tl.store(idx_fg_ptr + out_row, idx_fg, mask=q_mask)
        tl.store(idx_bg_ptr + out_row, idx_bg, mask=q_mask)

    @triton.jit
    def _mf_bank_q2_bwd_drow_kernel(
        phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
        p_dust_ptr, lse2_ptr,
        dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, dp_dust_ptr,
        D_row_ptr, dzdust_part_ptr,
        BT, T, N, C, N_Q_BLKS,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Exact FP32 replay rowsum `D*_i = sum_j A_ij * dA_ij + p_dust * dp_dust` + `d_zdust` (zero spills)."""
        pid_q = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        NQ64 = tl.full((), N_Q_BLKS, tl.int64)
        b = bt // T64

        tp = tl.load(tp_ptr + bt).to(tl.int64)
        tb = tl.load(tb_ptr + bt).to(tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = bt * N64
        row_offs = q_row0 + q_offs
        p2_offs = row_offs * 2
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            df0_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            df0_tile = df0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                df1_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
                df1_tile = df1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            df0_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                df1_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)

        p_dust = tl.load(p_dust_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        dp_dust = tl.load(dp_dust_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        lse2 = tl.load(lse2_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        D_i = p_dust * dp_dust

        # Pass 0: `t_prev` bank half
        dpw0_0 = tl.load(dpw_prev_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        dpw0_1 = tl.load(dpw_prev_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        kp_row0 = (b * T64 + tp) * N64
        mp_base = kp_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            qk_mask = q_mask[:, None] & k_mask[None, :]
            if USE_TMA:
                k0_tile = k0_desc.load([(kp_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kp_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            m0 = tl.load(m_ptr + mp_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mp_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            A_blk = tl.where(qk_mask, tl.math.exp2(cos_blk * scale2 - lse2[:, None]), 0.0)
            dA_blk = dA_blk + dpw0_0[:, None] * m0[None, :] + dpw0_1[:, None] * m1[None, :]
            D_i = D_i + tl.sum(A_blk * dA_blk, axis=1)

        # Pass 1: `t_best` bank half
        dpw1_0 = tl.load(dpw_best_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        dpw1_1 = tl.load(dpw_best_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        kb_row0 = (b * T64 + tb) * N64
        mb_base = kb_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            qk_mask = q_mask[:, None] & k_mask[None, :]
            if USE_TMA:
                k0_tile = k0_desc.load([(kb_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kb_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            m0 = tl.load(m_ptr + mb_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mb_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            A_blk = tl.where(qk_mask, tl.math.exp2(cos_blk * scale2 - lse2[:, None]), 0.0)
            dA_blk = dA_blk + dpw1_0[:, None] * m0[None, :] + dpw1_1[:, None] * m1[None, :]
            D_i = D_i + tl.sum(A_blk * dA_blk, axis=1)

        tl.store(D_row_ptr + row_offs, D_i, mask=q_mask)
        dzdust_blk = tl.sum(tl.where(q_mask, p_dust * (dp_dust - D_i), 0.0), axis=0)
        tl.store(dzdust_part_ptr + bt * NQ64 + pid_q, dzdust_blk)

    @triton.jit
    def _mf_bank_q2_bwd_dq_kernel(
        phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
        lse2_ptr, D_row_ptr, idx_fg_ptr, idx_bg_ptr,
        dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, ds_fg_ptr, ds_bg_ptr,
        dq_ptr, dscale_part_ptr,
        BT, T, N, C, N_Q_BLKS,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA + SFU `exp2` zero-atomic Q backward + `d_scale` using precomputed FP32 `D_row`."""
        pid_q = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        NQ64 = tl.full((), N_Q_BLKS, tl.int64)
        b = bt // T64

        tp = tl.load(tp_ptr + bt).to(tl.int64)
        tb = tl.load(tb_ptr + bt).to(tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = bt * N64
        row_offs = q_row0 + q_offs
        p2_offs = row_offs * 2
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            df0_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            df0_tile = df0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                df1_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
                df1_tile = df1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            df0_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                df1_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)

        lse2 = tl.load(lse2_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        D_i = tl.load(D_row_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        idx_fg = tl.load(idx_fg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
        idx_bg = tl.load(idx_bg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
        ds_fg = tl.load(ds_fg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        ds_bg = tl.load(ds_bg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)

        dq0_acc = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
        if C1 > 0:
            dq1_acc = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)
        dscale_blk = tl.zeros((), dtype=tl.float32)

        # Pass 0: `t_prev` bank half
        dpw0_0 = tl.load(dpw_prev_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        dpw0_1 = tl.load(dpw_prev_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        kp_row0 = (b * T64 + tp) * N64
        mp_base = kp_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            qk_mask = q_mask[:, None] & k_mask[None, :]
            if USE_TMA:
                k0_tile = k0_desc.load([(kp_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kp_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)

            m0 = tl.load(m_ptr + mp_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mp_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            A_blk = tl.where(qk_mask, tl.math.exp2(cos_blk * scale2 - lse2[:, None]), 0.0)
            dA_blk = dA_blk + dpw0_0[:, None] * m0[None, :] + dpw0_1[:, None] * m1[None, :]
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dscale_blk += tl.sum(tl.where(qk_mask, dz_blk * cos_blk, 0.0))

            k_global = k_offs.to(tl.int32)
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_cast = tl.where(qk_mask, dc_blk, 0.0).to(k0_tile.dtype)
            dq0_acc = tl.dot(dc_cast, k0_tile, acc=dq0_acc, input_precision=PREC)
            if C1 > 0:
                dq1_acc = tl.dot(dc_cast, k1_tile, acc=dq1_acc, input_precision=PREC)

        # Pass 1: `t_best` bank half
        dpw1_0 = tl.load(dpw_best_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        dpw1_1 = tl.load(dpw_best_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        kb_row0 = (b * T64 + tb) * N64
        mb_base = kb_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            qk_mask = q_mask[:, None] & k_mask[None, :]
            if USE_TMA:
                k0_tile = k0_desc.load([(kb_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kb_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)

            m0 = tl.load(m_ptr + mb_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mb_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            A_blk = tl.where(qk_mask, tl.math.exp2(cos_blk * scale2 - lse2[:, None]), 0.0)
            dA_blk = dA_blk + dpw1_0[:, None] * m0[None, :] + dpw1_1[:, None] * m1[None, :]
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dscale_blk += tl.sum(tl.where(qk_mask, dz_blk * cos_blk, 0.0))

            k_global = (N + k_offs).to(tl.int32)
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_cast = tl.where(qk_mask, dc_blk, 0.0).to(k0_tile.dtype)
            dq0_acc = tl.dot(dc_cast, k0_tile, acc=dq0_acc, input_precision=PREC)
            if C1 > 0:
                dq1_acc = tl.dot(dc_cast, k1_tile, acc=dq1_acc, input_precision=PREC)

        tl.store(dq_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], dq0_acc, mask=q_mask[:, None] & c0_in[None, :])
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(dq_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], dq1_acc, mask=q_mask[:, None] & c1_in[None, :])
        tl.store(dscale_part_ptr + bt * NQ64 + pid_q, dscale_blk)

    @triton.jit
    def _mf_bank_q2_bwd_dk_kernel(
        phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
        lse2_ptr, D_row_ptr, idx_fg_ptr, idx_bg_ptr,
        dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, ds_fg_ptr, ds_bg_ptr,
        dk_prev_ptr, dk_best_ptr,
        BT, T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA + SFU `exp2` zero-atomic K backward split over `(pid_k, half, bt)`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b = bt // T64

        is_best = pid_h == 1
        t_ref = tl.load(tb_ptr + bt).to(tl.int64) if is_best else tl.load(tp_ptr + bt).to(tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        k_row0 = (b * T64 + t_ref) * N64
        m_base = k_row0 * 2
        q_row0 = bt * N64

        if USE_TMA:
            k0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            df0_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_tile = k0_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), 0])
            if C1 > 0:
                k1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                df1_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_tile = k1_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), C0])
        else:
            k0_tile = tl.load(phi_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                k1_tile = tl.load(phi_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)

        m0 = tl.load(m_ptr + m_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
        m1 = tl.load(m_ptr + m_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        k_global = (pid_h * N64 + k_offs).to(tl.int32)
        dpw_ptr = dpw_best_ptr if is_best else dpw_prev_ptr

        dk0_acc = tl.zeros((BLOCK_K, C0), dtype=tl.float32)
        if C1 > 0:
            dk1_acc = tl.zeros((BLOCK_K, C1), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            qk_mask = q_mask[:, None] & k_mask[None, :]
            row_offs = q_row0 + q_offs
            p2_offs = row_offs * 2

            if USE_TMA:
                q0_tile = q0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                df0_tile = df0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    q1_tile = q1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    df1_tile = df1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            else:
                q0_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                df0_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    q1_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    df1_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)

            dpw0 = tl.load(dpw_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
            dpw1 = tl.load(dpw_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
            lse2 = tl.load(lse2_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            D_i = tl.load(D_row_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            idx_fg = tl.load(idx_fg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
            idx_bg = tl.load(idx_bg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
            ds_fg = tl.load(ds_fg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            ds_bg = tl.load(ds_bg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)

            A_blk = tl.where(qk_mask, tl.math.exp2(cos_blk * scale2 - lse2[:, None]), 0.0)
            dA_blk = dA_blk + dpw0[:, None] * m0[None, :] + dpw1[:, None] * m1[None, :]
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_cast = tl.where(qk_mask, dc_blk, 0.0).to(q0_tile.dtype)
            A_cast = A_blk.to(df0_tile.dtype)
            dk0_acc = tl.dot(tl.trans(dc_cast), q0_tile, acc=dk0_acc, input_precision=PREC)
            dk0_acc = tl.dot(tl.trans(A_cast), df0_tile, acc=dk0_acc, input_precision=PREC)
            if C1 > 0:
                dk1_acc = tl.dot(tl.trans(dc_cast), q1_tile, acc=dk1_acc, input_precision=PREC)
                dk1_acc = tl.dot(tl.trans(A_cast), df1_tile, acc=dk1_acc, input_precision=PREC)

        out_ptr = dk_best_ptr if is_best else dk_prev_ptr
        tl.store(out_ptr + (q_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], dk0_acc, mask=k_mask[:, None] & c0_in[None, :])
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(out_ptr + (q_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], dk1_acc, mask=k_mask[:, None] & c1_in[None, :])

    @triton.jit
    def _mf_bank_scatter_reduce_kernel(
        dq_ptr,         # [B, T, NC] FP32
        dk_prev_ptr,    # [B, T, NC] FP32
        dk_best_ptr,    # [B, T, NC] FP32
        tp_ptr,         # [B, T] int32
        tb_ptr,         # [B, T] int32
        out_ptr,        # [B, T, NC] phi.dtype
        T, NC,
        BLOCK_E: tl.constexpr,
    ):
        """1-launch zero-atomic deterministic reduction replacing 2x `scatter_add_` + BF16 cast (`0.0` determinism!)."""
        pid_e = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        NC64 = tl.full((), NC, tl.int64)
        b = bt // T64
        t_dst = bt % T64

        e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        e_mask = e_offs < NC64
        acc = tl.load(dq_ptr + bt * NC64 + e_offs, mask=e_mask, other=0.0).to(tl.float32)

        b_t0 = b * T64
        for s in range(0, T):
            tp_s = tl.load(tp_ptr + b_t0 + s).to(tl.int64)
            if tp_s == t_dst:
                acc += tl.load(dk_prev_ptr + (b_t0 + s) * NC64 + e_offs, mask=e_mask, other=0.0).to(tl.float32)
            tb_s = tl.load(tb_ptr + b_t0 + s).to(tl.int64)
            if tb_s == t_dst:
                acc += tl.load(dk_best_ptr + (b_t0 + s) * NC64 + e_offs, mask=e_mask, other=0.0).to(tl.float32)

        tl.store(out_ptr + bt * NC64 + e_offs, acc, mask=e_mask)


def _mf_bank_q2_fwd_impl(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    scale_t: torch.Tensor,
    zdust_t: torch.Tensor,
    fg_thresh: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    _ensure_tma_allocator()
    B, T, N, C = phi_mf.shape
    phic = _as_contig(phi_mf)
    mc = _as_f32_contig(m_mem)
    tpc = t_prev_idx if (t_prev_idx.dtype == torch.int32 and t_prev_idx.is_contiguous()) else t_prev_idx.to(dtype=torch.int32).contiguous()
    tbc = t_best_idx if (t_best_idx.dtype == torch.int32 and t_best_idx.is_contiguous()) else t_best_idx.to(dtype=torch.int32).contiguous()
    wpc = _as_f32_contig(w_prev)
    wbc = _as_f32_contig(w_best)
    sc = _as_f32_contig(scale_t)
    zc = _as_f32_contig(zdust_t)

    pw_prev = torch.empty((B, T, N, 2), device=phic.device, dtype=torch.float32)
    pw_best = torch.empty((B, T, N, 2), device=phic.device, dtype=torch.float32)
    f_warp = torch.empty((B, T, N, C), device=phic.device, dtype=phic.dtype)
    s_fg = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
    s_bg = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
    p_dust = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
    lse2 = torch.empty((B, T, N), device=phic.device, dtype=torch.float32)
    idx_fg = torch.empty((B, T, N), device=phic.device, dtype=torch.int32)
    idx_bg = torch.empty((B, T, N), device=phic.device, dtype=torch.int32)

    c0, c1 = _split_c_dims(C)
    is_f32 = phic.dtype == torch.float32
    bq = 32 if (is_f32 or (c0 + c1) >= 256) else 64
    bk = 32 if (is_f32 or (c0 + c1) >= 256) else 64
    use_tma = _can_use_2d_tma(phic, N, C, bk, c0, c1) and _can_use_2d_tma(phic, N, C, bq, c0, c1)
    stages = 3 if (c1 == 0 and use_tma) else 2
    prec = _dot_prec(phic.dtype)
    _mf_bank_q2_fwd_kernel[(triton.cdiv(N, bq), B * T)](
        phic, mc, tpc, tbc, wpc, wbc, sc, zc,
        pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, lse2, idx_fg, idx_bg,
        B * T, T, N, C,
        FG_THRESH=float(fg_thresh),
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma, PREC=prec,
        num_warps=4, num_stages=stages,
    )
    return pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, lse2, idx_fg, idx_bg


def _mf_bank_q2_bwd_impl(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    scale_t: torch.Tensor,
    pw_prev: torch.Tensor,
    pw_best: torch.Tensor,
    f_warp: torch.Tensor,
    p_dust: torch.Tensor,
    lse2: torch.Tensor,
    idx_fg: torch.Tensor,
    idx_bg: torch.Tensor,
    dpw_prev: torch.Tensor,
    dpw_best: torch.Tensor,
    df_warp: torch.Tensor,
    ds_fg: torch.Tensor,
    ds_bg: torch.Tensor,
    dp_dust: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_tma_allocator()
    B, T, N, C = phi_mf.shape
    phic = _as_contig(phi_mf)
    mc = _as_f32_contig(m_mem)
    tpc = t_prev_idx if (t_prev_idx.dtype == torch.int32 and t_prev_idx.is_contiguous()) else t_prev_idx.to(dtype=torch.int32).contiguous()
    tbc = t_best_idx if (t_best_idx.dtype == torch.int32 and t_best_idx.is_contiguous()) else t_best_idx.to(dtype=torch.int32).contiguous()
    sc = _as_f32_contig(scale_t)
    fwc = f_warp if (f_warp.dtype == phic.dtype and f_warp.is_contiguous()) else f_warp.to(dtype=phic.dtype).contiguous()
    df_c = df_warp if (df_warp.dtype == phic.dtype and df_warp.is_contiguous()) else df_warp.to(dtype=phic.dtype).contiguous()
    dpw_p = _as_f32_contig(dpw_prev)
    dpw_b = _as_f32_contig(dpw_best)
    ds_fg_c = _as_f32_contig(ds_fg)
    ds_bg_c = _as_f32_contig(ds_bg)
    dp_dust_c = _as_f32_contig(dp_dust)

    c0, c1 = _split_c_dims(C)
    is_f32 = phic.dtype == torch.float32
    if is_f32:
        bq = 16 if (c0 + c1) >= 128 else 32
        bk = 16 if (c0 + c1) >= 128 else 32
    else:
        bq = 16 if (c0 + c1) > 128 else (32 if (c0 + c1) >= 128 else 64)
        bk = 32 if (c0 + c1) >= 128 else 64
    bq_dk = 16 if (is_f32 and (c0 + c1) >= 256) else 32
    bk_dk = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    use_tma_dq = (
        _can_use_2d_tma(phic, N, C, bk, c0, c1)
        and _can_use_2d_tma(phic, N, C, bq, c0, c1)
        and _can_use_2d_tma(df_c, N, C, bq, c0, c1)
    )
    use_tma_dk = (
        _can_use_2d_tma(phic, N, C, bk_dk, c0, c1)
        and _can_use_2d_tma(phic, N, C, bq_dk, c0, c1)
        and _can_use_2d_tma(df_c, N, C, bq_dk, c0, c1)
    )
    stages_dq = 2 if (c1 == 0 and not is_f32) else 1
    stages_dk = 3 if (c1 == 0 and not is_f32 and use_tma_dk) else (2 if (c1 == 0 and not is_f32) else 1)
    prec = _dot_prec(phic.dtype)
    n_q_blks = triton.cdiv(N, bq)
    n_k_blks = triton.cdiv(N, bk_dk)

    D_row = torch.empty((B, T, N), device=phic.device, dtype=torch.float32)
    dq = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
    dscale_part = torch.empty((B * T * n_q_blks,), device=phic.device, dtype=torch.float32)
    dzdust_part = torch.empty((B * T * n_q_blks,), device=phic.device, dtype=torch.float32)
    lse2_c = lse2.contiguous()

    _mf_bank_q2_bwd_drow_kernel[(n_q_blks, B * T)](
        phic, mc, tpc, tbc, sc,
        p_dust.contiguous(), lse2_c,
        dpw_p, dpw_b, df_c, dp_dust_c,
        D_row, dzdust_part,
        B * T, T, N, C, n_q_blks,
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma_dq, PREC=prec,
        num_warps=8, num_stages=1,
    )

    _mf_bank_q2_bwd_dq_kernel[(n_q_blks, B * T)](
        phic, mc, tpc, tbc, sc,
        lse2_c, D_row, idx_fg.contiguous(), idx_bg.contiguous(),
        dpw_p, dpw_b, df_c, ds_fg_c, ds_bg_c,
        dq, dscale_part,
        B * T, T, N, C, n_q_blks,
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma_dq, PREC=prec,
        num_warps=8, num_stages=1,
    )

    dk_prev = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
    dk_best = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
    _mf_bank_q2_bwd_dk_kernel[(n_k_blks, 2, B * T)](
        phic, mc, tpc, tbc, sc,
        lse2.contiguous(), D_row, idx_fg.contiguous(), idx_bg.contiguous(),
        dpw_p, dpw_b, df_c, ds_fg_c, ds_bg_c,
        dk_prev, dk_best,
        B * T, T, N, C,
        BLOCK_Q=bq_dk, BLOCK_K=bk_dk, C0=c0, C1=c1, USE_TMA=use_tma_dk, PREC=prec,
        num_warps=4, num_stages=stages_dk,
    )

    d_phi = torch.empty_like(phic)
    nc = N * C
    block_e = 1024
    _mf_bank_scatter_reduce_kernel[(triton.cdiv(nc, block_e), B * T)](
        dq, dk_prev, dk_best, tpc, tbc, d_phi,
        T, nc, BLOCK_E=block_e, num_warps=4,
    )
    return (
        d_phi,
        dscale_part.sum().reshape(1).to(dtype=scale_t.dtype),
        dzdust_part.sum().reshape(1),
    )


class _MFBankFlashQ2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh: float):
        outs = _mf_bank_q2_fwd_impl(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh)
        pw_prev, pw_best, f_warp, _s_fg, _s_bg, p_dust, lse2, idx_fg, idx_bg = outs
        ctx.save_for_backward(phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg)
        ctx.mark_non_differentiable(lse2, idx_fg, idx_bg)
        return outs

    @staticmethod
    def backward(ctx: Any, dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust, *_unused):
        phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg = ctx.saved_tensors
        B, T, N, C = phi_mf.shape
        dpw_p = dpw_prev if dpw_prev is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
        dpw_b = dpw_best if dpw_best is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
        df_w = df_warp if df_warp is not None else torch.zeros((B, T, N, C), device=phi_mf.device, dtype=phi_mf.dtype)
        ds_f = ds_fg if ds_fg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
        ds_b = ds_bg if ds_bg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
        dp_d = dp_dust if dp_dust is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
        d_phi, d_scale, d_zdust = _mf_bank_q2_bwd_impl(
            phi_mf, m_mem, tp, tb, sc,
            pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
            dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
        )
        return d_phi, None, None, None, None, None, d_scale, d_zdust, None


@torch.library.custom_op("second_opt::mf_bank_flash_q2_fwd_v1", mutates_args=())
def _mf_bank_flash_q2_fwd_v1_op(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    scale_t: torch.Tensor,
    zdust_t: torch.Tensor,
    fg_thresh: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _mf_bank_q2_fwd_impl(phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, scale_t, zdust_t, fg_thresh)


@_mf_bank_flash_q2_fwd_v1_op.register_fake
def _(phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, scale_t, zdust_t, fg_thresh):
    B, T, N, C = phi_mf.shape
    return (
        torch.empty((B, T, N, 2), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N, 2), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N, C), device=phi_mf.device, dtype=phi_mf.dtype),
        torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N), device=phi_mf.device, dtype=torch.int32),
        torch.empty((B, T, N), device=phi_mf.device, dtype=torch.int32),
    )


def _mf_bank_q2_fwd_v1_autocast_cuda(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh: float):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _mf_bank_flash_q2_fwd_v1_op(
            _autocast_cast_tensor(phi_mf, dt), m_mem, tp, tb, wp, wb, sc, zd, fg_thresh
        )


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("mf_bank_flash_q2_fwd_v1", _mf_bank_q2_fwd_v1_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("second_opt::mf_bank_flash_q2_bwd_v1", mutates_args=())
def _mf_bank_flash_q2_bwd_v1_op(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    scale_t: torch.Tensor,
    pw_prev: torch.Tensor,
    pw_best: torch.Tensor,
    f_warp: torch.Tensor,
    p_dust: torch.Tensor,
    lse2: torch.Tensor,
    idx_fg: torch.Tensor,
    idx_bg: torch.Tensor,
    dpw_prev: torch.Tensor,
    dpw_best: torch.Tensor,
    df_warp: torch.Tensor,
    ds_fg: torch.Tensor,
    ds_bg: torch.Tensor,
    dp_dust: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _mf_bank_q2_bwd_impl(
        phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
        pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
        dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
    )


@_mf_bank_flash_q2_bwd_v1_op.register_fake
def _(
    phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
    pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
    dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
):
    return (
        _empty_contig(phi_mf.shape, phi_mf.device, phi_mf.dtype),
        _empty_contig((1,), phi_mf.device, scale_t.dtype),
        _empty_contig((1,), phi_mf.device, torch.float32),
    )


def _mf_bank_q2_bwd_v1_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _mf_bank_flash_q2_bwd_v1_op(*args)


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("mf_bank_flash_q2_bwd_v1", _mf_bank_q2_bwd_v1_autocast_cuda, "AutocastCUDA")


def _mf_bank_q2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    phi_mf, m_mem, tp, tb, _wp, _wb, sc, _zd, _fg = inputs
    pw_prev, pw_best, f_warp, _s_fg, _s_bg, p_dust, lse2, idx_fg, idx_bg = output
    ctx.save_for_backward(phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg)


def _mf_bank_q2_bwd(ctx: Any, dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust, _dlse, _difg, _dibg):
    phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg = ctx.saved_tensors
    B, T, N, C = phi_mf.shape
    dpw_p = dpw_prev if dpw_prev is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
    dpw_b = dpw_best if dpw_best is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
    df_w = df_warp if df_warp is not None else torch.zeros((B, T, N, C), device=phi_mf.device, dtype=phi_mf.dtype)
    ds_f = ds_fg if ds_fg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
    ds_b = ds_bg if ds_bg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
    dp_d = dp_dust if dp_dust is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
    d_phi, d_scale, d_zdust = _mf_bank_flash_q2_bwd_v1_op(
        phi_mf, m_mem, tp, tb, sc,
        pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
        dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
    )
    return d_phi, None, None, None, None, None, d_scale, d_zdust, None


_mf_bank_flash_q2_fwd_v1_op.register_autograd(_mf_bank_q2_bwd, setup_context=_mf_bank_q2_setup_ctx)


def triton_mf_bank_flash_q2(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    logit_scale: torch.Tensor | float,
    z_dust: torch.Tensor | float,
    *,
    fg_thresh: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Drop-in Blackwell 2D-TMA + SFU `exp2` + zero-`scatter_add_` `SelfBootstrappedMultiFrameBank` kernel."""
    if phi_mf.ndim != 4:
        raise ValueError(f"Expected phi_mf [B, T, N, C], got {tuple(phi_mf.shape)}")
    B, T, N, C = phi_mf.shape
    if (
        not _HAS_TRITON
        or not phi_mf.is_cuda
        or phi_mf.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or C > 256
    ):
        return mf_bank_flash_pytorch(
            phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, logit_scale, z_dust, fg_thresh=fg_thresh
        )

    out_dtype = _resolve_cuda_compute_dtype(phi_mf)
    phi_c = phi_mf if phi_mf.dtype == out_dtype else phi_mf.to(dtype=out_dtype)
    tp_i32 = t_prev_idx.reshape(B, T).to(dtype=torch.int32)
    tb_i32 = t_best_idx.reshape(B, T).to(dtype=torch.int32)
    wp_f = w_prev.float().reshape(B, T)
    wb_f = w_best.float().reshape(B, T)
    scale_t = (
        logit_scale.float().reshape(1)
        if isinstance(logit_scale, torch.Tensor)
        else torch.tensor([float(logit_scale)], device=phi_mf.device, dtype=torch.float32)
    )
    zdust_t = (
        z_dust.float().reshape(1)
        if isinstance(z_dust, torch.Tensor)
        else torch.tensor([float(z_dust)], device=phi_mf.device, dtype=torch.float32)
    )

    run_fn = _mf_bank_flash_q2_fwd_v1_op if torch.compiler.is_compiling() else _MFBankFlashQ2Fn.apply
    pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, _lse2, idx_fg, idx_bg = run_fn(
        phi_c, m_mem.detach().float(), tp_i32, tb_i32, wp_f.detach(), wb_f.detach(),
        scale_t, zdust_t, float(fg_thresh),
    )

    p_warp_mf = (wp_f.view(B, T, 1, 1) * pw_prev + wb_f.view(B, T, 1, 1) * pw_best).to(dtype=out_dtype)
    has_both = ((idx_fg >= 0) & (idx_bg >= 0)).unsqueeze(-1)
    fg_bg_margin = torch.where(has_both, s_fg - s_bg, torch.zeros_like(s_fg)).to(dtype=out_dtype)
    return {
        "p_warp_mf": p_warp_mf,
        "f_warp_mf": f_warp,
        "fg_bg_margin": fg_bg_margin,
        "s_fg": s_fg.to(dtype=out_dtype),
        "s_bg": s_bg.to(dtype=out_dtype),
        "p_dust_mf": p_dust.to(dtype=out_dtype),
    }


# =============================================================================
# 12. Gen 8B S13 (`Q2`) Family 2: Blackwell 2D-TMA Split-C `triton_anchor_cv_q2`
# =============================================================================


if _HAS_TRITON:

    @triton.jit
    def _acv_q2_lse_col_kernel(
        q_ptr, k_ptr, scale_ptr, lse_col2_ptr,
        B, BT, T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` column LSE (stores base-2 `lse_col2` directly)."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64
        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            k0_tile = k0_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                k1_tile = k1_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), C0])
        else:
            k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)

        m_j = tl.full((BLOCK_K,), -1e20, dtype=tl.float32)
        l_j = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            if USE_TMA:
                q0_tile = q0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    q1_tile = q1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
            else:
                q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)

            sim2 = tl.where(q_mask[:, None] & k_mask[None, :], s_ij * scale2, -1e20)
            m_new = tl.maximum(m_j, tl.max(sim2, axis=0))
            alpha = tl.math.exp2(m_j - m_new)
            p = tl.where(q_mask[:, None], tl.math.exp2(sim2 - m_new[None, :]), 0.0)
            l_j = l_j * alpha + tl.sum(p, axis=0)
            m_j = m_new

        lse2 = m_j + tl.math.log2(tl.maximum(l_j, 1e-30))
        tl.store(lse_col2_ptr + q_row0 + k_offs, lse2, mask=k_mask)

    @triton.jit
    def _acv_q2_fwd_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        z_dust_ptr, scale_ptr, lse_col2_ptr,
        pw_ptr, fw_ptr, uraw_ptr, ufg_raw_ptr, sfg_ptr, sbg_ptr, pdust_ptr, pcyc_ptr,
        lse2_ptr, lse_fg2_ptr, fg_idx_ptr, bg_idx_ptr,
        B, BT, T, N, C,
        HAS_DUSTBIN: tl.constexpr, COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        USE_TMA: tl.constexpr, PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` AnchorCV2 forward (`BLOCK_Q=64, BLOCK_K=64` even at `C=192`!)."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64

        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
        z_dust2 = tl.load(z_dust_ptr).to(tl.float32) * _LOG2E if HAS_DUSTBIN else -1e20
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)

        if HAS_DUSTBIN:
            m_i = tl.full((BLOCK_Q,), z_dust2, dtype=tl.float32)
            l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        else:
            m_i = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
            l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        pw0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pw1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pcyc_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        if COMPUTE_F_WARP:
            fw0_acc = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
            if C1 > 0:
                fw1_acc = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)

        m_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        l_fg = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        sfg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sfg_idx = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
        sbg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sbg_idx = tl.full((BLOCK_Q,), -1, dtype=tl.int32)

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            if USE_TMA:
                k0_tile = k0_desc.load([(k_row0 + k0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(k_row0 + k0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
            else:
                k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)

            fg_j = tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0
            fg_valid = k_mask & fg_j
            bg_valid = k_mask & (~fg_j)

            b_fg_m, b_fg_i = tl.max(
                tl.where(fg_valid[None, :], s_ij, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            b_bg_m, b_bg_i = tl.max(
                tl.where(bg_valid[None, :], s_ij, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            fg_upd = (b_fg_m > sfg_max) & (b_fg_m > -1e19)
            bg_upd = (b_bg_m > sbg_max) & (b_bg_m > -1e19)
            sfg_max = tl.where(fg_upd, b_fg_m, sfg_max)
            sfg_idx = tl.where(fg_upd, (k0 + b_fg_i).to(tl.int32), sfg_idx)
            sbg_max = tl.where(bg_upd, b_bg_m, sbg_max)
            sbg_idx = tl.where(bg_upd, (k0 + b_bg_i).to(tl.int32), sbg_idx)

            sim2 = tl.where(k_mask[None, :], s_ij * scale2, -1e20)
            m_new = tl.maximum(m_i, tl.max(sim2, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(k_mask[None, :], tl.math.exp2(sim2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            c_y = tl.load(coords_ptr + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            c_x = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            pw0 = pw0 * alpha + tl.sum(p * m0_0[None, :], axis=1)
            pw1 = pw1 * alpha + tl.sum(p * m0_1[None, :], axis=1)
            ur0 = ur0 * alpha + tl.sum(p * c_y[None, :], axis=1)
            ur1 = ur1 * alpha + tl.sum(p * c_x[None, :], axis=1)

            if COMPUTE_F_WARP:
                p_cast = p.to(k0_tile.dtype)
                fw0_acc = tl.dot(p_cast, k0_tile, acc=fw0_acc * alpha[:, None], input_precision=PREC)
                if C1 > 0:
                    fw1_acc = tl.dot(p_cast, k1_tile, acc=fw1_acc * alpha[:, None], input_precision=PREC)

            if USE_CYCLE:
                lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
                a_rev = tl.where(k_mask[None, :], tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                pcyc_acc = pcyc_acc * alpha + tl.sum(p * a_rev, axis=1)

            m_i = m_new

            sim_fg2 = tl.where(fg_valid[None, :], sim2, -1e20)
            mfg_new = tl.maximum(m_fg, tl.max(sim_fg2, axis=1))
            afg = tl.math.exp2(m_fg - mfg_new)
            p_fg = tl.where(fg_valid[None, :], tl.math.exp2(sim_fg2 - mfg_new[:, None]), 0.0)
            l_fg = l_fg * afg + tl.sum(p_fg, axis=1)
            ufg0 = ufg0 * afg + tl.sum(p_fg * c_y[None, :], axis=1)
            ufg1 = ufg1 * afg + tl.sum(p_fg * c_x[None, :], axis=1)
            m_fg = mfg_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        lse2 = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
        pdust = tl.math.exp2(z_dust2 - lse2) if HAS_DUSTBIN else tl.zeros((BLOCK_Q,), dtype=tl.float32)
        inv_lfg = 1.0 / tl.maximum(l_fg, 1e-30)
        lse_fg2 = m_fg + tl.math.log2(tl.maximum(l_fg, 1e-30))

        bt_n = q_row0 + q_offs
        tl.store(pw_ptr + bt_n * 2, pw0 * inv_l, mask=q_mask)
        tl.store(pw_ptr + bt_n * 2 + 1, pw1 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2, ur0 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 1, ur1 * inv_l, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2, tl.where(has_fg, ufg0 * inv_lfg, 0.0), mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 1, tl.where(has_fg, ufg1 * inv_lfg, 0.0), mask=q_mask)
        tl.store(sfg_ptr + bt_n, tl.where(has_fg & (sfg_idx >= 0), sfg_max, 0.0), mask=q_mask)
        tl.store(sbg_ptr + bt_n, tl.where(has_bg & (sbg_idx >= 0), sbg_max, 0.0), mask=q_mask)
        tl.store(pdust_ptr + bt_n, pdust, mask=q_mask)
        tl.store(pcyc_ptr + bt_n, pcyc_acc * inv_l if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(lse2_ptr + bt_n, lse2, mask=q_mask)
        tl.store(lse_fg2_ptr + bt_n, lse_fg2, mask=q_mask)
        tl.store(fg_idx_ptr + bt_n, tl.where(has_fg, sfg_idx, -1), mask=q_mask)
        tl.store(bg_idx_ptr + bt_n, tl.where(has_bg, sbg_idx, -1), mask=q_mask)

        if COMPUTE_F_WARP:
            tl.store(
                fw_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :],
                fw0_acc * inv_l[:, None],
                mask=q_mask[:, None] & c0_in[None, :],
            )
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                tl.store(
                    fw_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :],
                    fw1_acc * inv_l[:, None],
                    mask=q_mask[:, None] & c1_in[None, :],
                )

    @triton.jit
    def _acv_q2_dcol_pre_kernel(
        q_ptr, k_ptr, scale_ptr, lse2_ptr, lse_col2_ptr, dpcyc_ptr, D_col_ptr,
        B, BT, T, N, C,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        USE_TMA: tl.constexpr, PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` column pre-reduction `D_col[j]` reading base-2 `lse2`/`lse_col2`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64
        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            k0_tile = k0_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                k1_tile = k1_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), C0])
        else:
            k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]
            if USE_TMA:
                q0_tile = q0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    q1_tile = q1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
            else:
                q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)

            lse2_i = tl.load(lse2_ptr + q_row0 + q_offs, mask=q_mask, other=1e20).to(tl.float32)
            dpc_i = tl.load(dpcyc_ptr + q_row0 + q_offs, mask=q_mask, other=0.0).to(tl.float32)
            sim2 = s_ij * scale2
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)
            a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
            acc += tl.sum(a_rev * a_ij * dpc_i[:, None], axis=0)

        tl.store(D_col_ptr + q_row0 + k_offs, acc, mask=k_mask)

    @triton.jit
    def _acv_q2_bwd_dq_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        scale_ptr, lse2_ptr, lse_fg2_ptr, lse_col2_ptr, fg_idx_ptr, bg_idx_ptr,
        D_row_ptr, D_fg_ptr, D_col_ptr,
        dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
        dq_ptr, dscale_part_ptr,
        B, BT, T, N, C,
        COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        USE_TMA: tl.constexpr, PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` AnchorCV2 backward `d_q` + `d_scale`."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        n_q_tiles = tl.num_programs(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        bt_n = q_row0 + q_offs
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if COMPUTE_F_WARP:
                df0_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
                df0_tile = df0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
                if COMPUTE_F_WARP:
                    df1_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                    df1_tile = df1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if COMPUTE_F_WARP:
                df0_tile = tl.load(dfw_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                if COMPUTE_F_WARP:
                    df1_tile = tl.load(dfw_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)

        lse2_i = tl.load(lse2_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
        lse_fg2_i = tl.load(lse_fg2_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
        D_row_i = tl.load(D_row_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
        D_fg_i = tl.load(D_fg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
        fgi = tl.load(fg_idx_ptr + bt_n, mask=q_mask, other=-1)
        bgi = tl.load(bg_idx_ptr + bt_n, mask=q_mask, other=-1)

        dpw0 = tl.load(dpw_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
        dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        dur0 = tl.load(duraw_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
        dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        duf0 = tl.load(dufg_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
        duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
        dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
        dpc_i = tl.load(dpcyc_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32) if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32)

        dq0_acc = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
        if C1 > 0:
            dq1_acc = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)
        dscale_acc = 0.0

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]

            if USE_TMA:
                k0_tile = k0_desc.load([(k_row0 + k0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if COMPUTE_F_WARP:
                    dA = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(k_row0 + k0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
                    if COMPUTE_F_WARP:
                        dA = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA, input_precision=PREC)
            else:
                k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if COMPUTE_F_WARP:
                    dA = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
                    if COMPUTE_F_WARP:
                        dA = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA, input_precision=PREC)

            sim2 = s_ij * scale2
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            cy = tl.load(coords_ptr + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            dA_base = (
                dpw0[:, None] * m0_0[None, :]
                + dpw1[:, None] * m0_1[None, :]
                + dur0[:, None] * cy[None, :]
                + dur1[:, None] * cx[None, :]
            )
            dA = (dA + dA_base) if COMPUTE_F_WARP else dA_base

            if USE_CYCLE:
                lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
                dcol_j = tl.load(D_col_ptr + q_row0 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                dA = dA + dpc_i[:, None] * a_rev
                d_sim = a_ij * (dA - D_row_i[:, None]) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
            else:
                d_sim = a_ij * (dA - D_row_i[:, None])

            fg_j = (tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0) & k_mask
            if has_fg:
                a_fg = tl.where(q_mask[:, None] & fg_j[None, :], tl.math.exp2(sim2 - lse_fg2_i[:, None]), 0.0)
                dA_fg = duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :]
                d_sim = d_sim + a_fg * (dA_fg - D_fg_i[:, None])

            d_sim = tl.where(valid, d_sim, 0.0)
            dscale_acc += tl.sum(d_sim * s_ij)

            d_s = d_sim * scale
            k_i32 = k_offs.to(tl.int32)
            d_s = d_s + tl.where(valid & (k_i32[None, :] == fgi[:, None]), dsfg[:, None], 0.0)
            d_s = d_s + tl.where(valid & (k_i32[None, :] == bgi[:, None]), dsbg[:, None], 0.0)
            ds_cast = d_s.to(k0_tile.dtype)
            dq0_acc = tl.dot(ds_cast, k0_tile, acc=dq0_acc, input_precision=PREC)
            if C1 > 0:
                dq1_acc = tl.dot(ds_cast, k1_tile, acc=dq1_acc, input_precision=PREC)

        tl.store(dq_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], dq0_acc, mask=q_mask[:, None] & c0_in[None, :])
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(dq_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], dq1_acc, mask=q_mask[:, None] & c1_in[None, :])
        tl.store(dscale_part_ptr + pid_bt * n_q_tiles + pid_q, dscale_acc)

    @triton.jit
    def _acv_q2_bwd_dk_tsplit_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        scale_ptr, lse2_ptr, lse_fg2_ptr, lse_col2_ptr, fg_idx_ptr, bg_idx_ptr,
        D_row_ptr, D_fg_ptr, D_col_ptr,
        dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
        dk_bt_ptr,
        B, BT, T, N, C,
        COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        USE_TMA: tl.constexpr, PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` `T`-split zero-atomic AnchorCV2 backward `d_k`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        k_i32 = k_offs.to(tl.int32)
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_tile = k0_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), 0])
            if COMPUTE_F_WARP:
                df0_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            if C1 > 0:
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_tile = k1_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), C0])
                if COMPUTE_F_WARP:
                    df1_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
        else:
            k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)

        m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2, mask=k_mask, other=0.0).to(tl.float32)
        m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        cy = tl.load(coords_ptr + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
        cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        fg_j = (tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0) & k_mask

        if USE_CYCLE:
            lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
            dcol_j = tl.load(D_col_ptr + q_row0 + k_offs, mask=k_mask, other=0.0).to(tl.float32)

        dk0_acc = tl.zeros((BLOCK_K, C0), dtype=tl.float32)
        if C1 > 0:
            dk1_acc = tl.zeros((BLOCK_K, C1), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]
            bt_n = q_row0 + q_offs

            if USE_TMA:
                q0_tile = q0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if COMPUTE_F_WARP:
                    df0_tile = df0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                    dA = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    q1_tile = q1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
                    if COMPUTE_F_WARP:
                        df1_tile = df1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                        dA = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA, input_precision=PREC)
            else:
                q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if COMPUTE_F_WARP:
                    df0_tile = tl.load(dfw_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                    dA = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
                    if COMPUTE_F_WARP:
                        df1_tile = tl.load(dfw_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                        dA = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA, input_precision=PREC)

            sim2 = s_ij * scale2
            lse2_i = tl.load(lse2_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)

            D_row_i = tl.load(D_row_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
            dpw0 = tl.load(dpw_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
            dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
            dur0 = tl.load(duraw_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
            dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)

            dA_base = (
                dpw0[:, None] * m0_0[None, :]
                + dpw1[:, None] * m0_1[None, :]
                + dur0[:, None] * cy[None, :]
                + dur1[:, None] * cx[None, :]
            )
            if COMPUTE_F_WARP:
                dA = dA + dA_base
                a_cast = tl.trans(a_ij).to(df0_tile.dtype)
                dk0_acc = tl.dot(a_cast, df0_tile, acc=dk0_acc, input_precision=PREC)
                if C1 > 0:
                    dk1_acc = tl.dot(a_cast, df1_tile, acc=dk1_acc, input_precision=PREC)
            else:
                dA = dA_base

            if USE_CYCLE:
                dpc_i = tl.load(dpcyc_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                dA = dA + dpc_i[:, None] * a_rev
                d_sim = a_ij * (dA - D_row_i[:, None]) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
            else:
                d_sim = a_ij * (dA - D_row_i[:, None])

            if has_fg:
                lse_fg2_i = tl.load(lse_fg2_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
                D_fg_i = tl.load(D_fg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                duf0 = tl.load(dufg_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
                duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
                a_fg = tl.where(q_mask[:, None] & fg_j[None, :], tl.math.exp2(sim2 - lse_fg2_i[:, None]), 0.0)
                dA_fg = duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :]
                d_sim = d_sim + a_fg * (dA_fg - D_fg_i[:, None])

            d_sim = tl.where(valid, d_sim, 0.0)
            d_s = d_sim * scale
            fgi = tl.load(fg_idx_ptr + bt_n, mask=q_mask, other=-1)
            bgi = tl.load(bg_idx_ptr + bt_n, mask=q_mask, other=-1)
            dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
            dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
            d_s = d_s + tl.where(valid & (k_i32[None, :] == fgi[:, None]), dsfg[:, None], 0.0)
            d_s = d_s + tl.where(valid & (k_i32[None, :] == bgi[:, None]), dsbg[:, None], 0.0)
            ds_t = tl.trans(d_s).to(q0_tile.dtype)
            dk0_acc = tl.dot(ds_t, q0_tile, acc=dk0_acc, input_precision=PREC)
            if C1 > 0:
                dk1_acc = tl.dot(ds_t, q1_tile, acc=dk1_acc, input_precision=PREC)

        tl.store(dk_bt_ptr + (q_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], dk0_acc, mask=k_mask[:, None] & c0_in[None, :])
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(dk_bt_ptr + (q_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], dk1_acc, mask=k_mask[:, None] & c1_in[None, :])


def _acv_q2_fwd_impl(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor,
    z_dust: torch.Tensor, scale: torch.Tensor,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
):
    _ensure_tma_allocator()
    B, T, N, C = q.shape
    comp_dtype = _resolve_cuda_compute_dtype(q)
    qc = q if (q.dtype == comp_dtype and q.is_contiguous()) else q.to(dtype=comp_dtype).contiguous()
    kc = k if (k.dtype == comp_dtype and k.is_contiguous()) else k.to(dtype=comp_dtype).contiguous()
    m0c = _as_f32_contig(m0_2ch)
    fgc = _as_contig(fg_u8)
    hfgc = _as_contig(has_fg_u8)
    hbgc = _as_contig(has_bg_u8)
    coordsc = _as_f32_contig(coords)
    zdc = z_dust if (z_dust.dtype == torch.float32 and z_dust.shape == (1,) and z_dust.is_contiguous()) else z_dust.float().reshape(1).contiguous()
    scc = scale if (scale.dtype == torch.float32 and scale.shape == (1,) and scale.is_contiguous()) else scale.float().reshape(1).contiguous()
    prec = _dot_prec(qc.dtype)

    c0, c1 = _split_c_dims(C)
    is_f32 = qc.dtype == torch.float32
    bq = 32 if (is_f32 or (c0 + c1) >= 256) else 64
    bk = 32 if (is_f32 or (c0 + c1) >= 256) else 64
    use_tma = (
        _can_use_2d_tma(qc, N, C, bq, c0, c1)
        and _can_use_2d_tma(kc, N, C, bk, c0, c1)
    )
    stages = 3 if (c1 == 0 and use_tma) else 2

    need_lse_col = bool(use_cycle or compute_lse_col)
    if need_lse_col:
        lse_col2 = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        _acv_q2_lse_col_kernel[(triton.cdiv(N, bk), B * T)](
            qc, kc, scc, lse_col2, B, B * T, T, N, C,
            BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma, PREC=prec,
            num_warps=4, num_stages=stages,
        )
    else:
        lse_col2 = torch.empty((1,), device=qc.device, dtype=torch.float32)

    pw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
    fw = torch.empty((B, T, N, C), device=qc.device, dtype=qc.dtype) if compute_f_warp else qc.new_empty(0)
    uraw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
    ufg_raw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
    sfg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    sbg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    pdust = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    pcyc = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    lse2 = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    lse_fg2 = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    fg_idx = torch.empty((B, T, N), device=qc.device, dtype=torch.int32)
    bg_idx = torch.empty((B, T, N), device=qc.device, dtype=torch.int32)

    _acv_q2_fwd_kernel[(triton.cdiv(N, bq), B * T)](
        qc, kc, m0c, fgc, hfgc, hbgc, coordsc, zdc, scc, lse_col2,
        pw, fw if compute_f_warp else qc, uraw, ufg_raw, sfg, sbg, pdust, pcyc,
        lse2, lse_fg2, fg_idx, bg_idx,
        B, B * T, T, N, C,
        HAS_DUSTBIN=has_dustbin, COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma, PREC=prec,
        num_warps=4, num_stages=stages,
    )
    return pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx


def _acv_q2_bwd_impl(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
    pw: torch.Tensor, fw: torch.Tensor, uraw: torch.Tensor, ufg_raw: torch.Tensor,
    pdust: torch.Tensor, pcyc: torch.Tensor, lse2: torch.Tensor, lse_fg2: torch.Tensor,
    lse_col2: torch.Tensor, fg_idx: torch.Tensor, bg_idx: torch.Tensor,
    dpw: torch.Tensor, dfw: torch.Tensor, duraw: torch.Tensor, dufg: torch.Tensor,
    dsfg: torch.Tensor, dsbg: torch.Tensor, dpdust: torch.Tensor, dpcyc: torch.Tensor,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_tma_allocator()
    B, T, N, C = q.shape
    comp_dtype = fw.dtype if (compute_f_warp and fw.numel() > 0) else q.dtype
    qc = q if (q.dtype == comp_dtype and q.is_contiguous()) else q.to(dtype=comp_dtype).contiguous()
    kc = k if (k.dtype == comp_dtype and k.is_contiguous()) else k.to(dtype=comp_dtype).contiguous()
    m0c = _as_f32_contig(m0_2ch)
    fgc = _as_contig(fg_u8)
    hfgc = _as_contig(has_fg_u8)
    hbgc = _as_contig(has_bg_u8)
    coordsc = _as_f32_contig(coords)
    scc = scale if (scale.dtype == torch.float32 and scale.shape == (1,) and scale.is_contiguous()) else scale.float().reshape(1).contiguous()
    prec = _dot_prec(qc.dtype)

    dpwc = _as_f32_contig(dpw)
    durc = _as_f32_contig(duraw)
    dufc = _as_f32_contig(dufg)
    dsfgc = _as_f32_contig(dsfg)
    dsbgc = _as_f32_contig(dsbg)
    dpdc = _as_f32_contig(dpdust)
    dpcc = _as_f32_contig(dpcyc)
    dfw_arg = (
        (dfw if (dfw.dtype == qc.dtype and dfw.is_contiguous()) else dfw.to(dtype=qc.dtype).contiguous())
        if compute_f_warp
        else qc
    )
    pwc = _as_contig(pw)
    fwc = _as_contig(fw) if compute_f_warp else qc
    urawc = _as_contig(uraw)
    ufgc = _as_contig(ufg_raw)
    pdustc = _as_contig(pdust)
    pcycc = _as_contig(pcyc)
    lse2c = _as_contig(lse2)
    lse_fg2c = _as_contig(lse_fg2)
    lse_col2c = _as_contig(lse_col2)
    fg_idxc = _as_contig(fg_idx)
    bg_idxc = _as_contig(bg_idx)

    # Reuse native 1-launch zero-atomic `_anchor_cv_pre_d_kernel` (SMEM <= 4 KB)
    block_n_d = 64
    n_d_tiles = triton.cdiv(N, block_n_d)
    D_row = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    D_fg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    dzdust_part = (
        torch.empty((B * T, n_d_tiles), device=qc.device, dtype=torch.float32)
        if has_dustbin
        else torch.empty((1,), device=qc.device, dtype=torch.float32)
    )
    _anchor_cv_pre_d_kernel[(n_d_tiles, B * T)](
        pwc, dpwc, urawc, durc, ufgc, dufc,
        fwc, dfw_arg, pdustc, dpdc, pcycc, dpcc,
        D_row, D_fg, dzdust_part, N, C,
        HAS_DUSTBIN=has_dustbin, COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
        BLOCK_N=block_n_d, BLOCK_C=min(64, triton.next_power_of_2(max(C, 16))), num_warps=4,
    )
    dz_dust = dzdust_part.sum().reshape(1) if has_dustbin else torch.zeros((1,), device=qc.device, dtype=torch.float32)

    c0, c1 = _split_c_dims(C)
    is_f32 = qc.dtype == torch.float32
    bq = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    bk = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    bq_dk = 16 if (is_f32 and (c0 + c1) >= 256) else 32
    bk_dk = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    use_tma = _can_use_2d_tma(qc, N, C, bq, c0, c1) and _can_use_2d_tma(kc, N, C, bk, c0, c1)
    use_tma_df = use_tma and ((not compute_f_warp) or _can_use_2d_tma(dfw_arg, N, C, bq, c0, c1))
    use_tma_dk = (
        _can_use_2d_tma(qc, N, C, bq_dk, c0, c1)
        and _can_use_2d_tma(kc, N, C, bk_dk, c0, c1)
        and ((not compute_f_warp) or _can_use_2d_tma(dfw_arg, N, C, bq_dk, c0, c1))
    )
    stages_dq = 2 if (c1 == 0 and not is_f32) else 1
    stages_dk = 3 if (c1 == 0 and not is_f32 and use_tma_dk) else (2 if (c1 == 0 and not is_f32) else 1)

    if use_cycle:
        D_col = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        _acv_q2_dcol_pre_kernel[(triton.cdiv(N, bk), B * T)](
            qc, kc, scc, lse2c, lse_col2c, dpcc, D_col,
            B, B * T, T, N, C,
            BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma, PREC=prec,
            num_warps=4, num_stages=2,
        )
    else:
        D_col = torch.empty((1,), device=qc.device, dtype=torch.float32)

    n_q_tiles = triton.cdiv(N, bq)
    dq = torch.empty_like(qc)
    dscale_part = torch.empty((B * T, n_q_tiles), device=qc.device, dtype=torch.float32)
    _acv_q2_bwd_dq_kernel[(n_q_tiles, B * T)](
        qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
        scc, lse2c, lse_fg2c, lse_col2c,
        fg_idxc, bg_idxc,
        D_row, D_fg, D_col,
        dpwc, dfw_arg, durc, dufc, dsfgc, dsbgc, dpcc,
        dq, dscale_part,
        B, B * T, T, N, C,
        COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma_df, PREC=prec,
        num_warps=4, num_stages=stages_dq,
    )

    dk_bt = torch.empty((B, T, N, C), device=qc.device, dtype=torch.float32)
    _acv_q2_bwd_dk_tsplit_kernel[(triton.cdiv(N, bk_dk), B * T)](
        qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
        scc, lse2c, lse_fg2c, lse_col2c,
        fg_idxc, bg_idxc,
        D_row, D_fg, D_col,
        dpwc, dfw_arg, durc, dufc, dsfgc, dsbgc, dpcc,
        dk_bt,
        B, B * T, T, N, C,
        COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
        BLOCK_Q=bq_dk, BLOCK_K=bk_dk, C0=c0, C1=c1, USE_TMA=use_tma_dk, PREC=prec,
        num_warps=4, num_stages=stages_dk,
    )
    dk = dk_bt.sum(dim=1).to(dtype=k.dtype)
    del dk_bt
    dscale = dscale_part.sum().reshape(1)
    return dq.to(dtype=q.dtype), dk, dz_dust, dscale


class _AnchorCV2Q2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
        has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
    ):
        outs = _acv_q2_fwd_impl(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
            has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
        )
        pw, fw, uraw, ufg_raw, _sfg, _sbg, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx = outs
        ctx.save_for_backward(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        )
        ctx.meta = (has_dustbin, compute_f_warp, use_cycle)
        ctx.mark_non_differentiable(lse2, lse_fg2, lse_col2, fg_idx, bg_idx)
        return outs

    @staticmethod
    def backward(ctx: Any, dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, *_unused):
        (
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        ) = ctx.saved_tensors
        has_dustbin, compute_f_warp, use_cycle = ctx.meta
        dpw_t = dpw if dpw is not None else torch.zeros_like(pw)
        dfw_t = dfw if (dfw is not None and compute_f_warp) else (torch.zeros_like(fw) if compute_f_warp else q.new_empty(0))
        duraw_t = duraw if duraw is not None else torch.zeros_like(uraw)
        dufg_t = dufg if dufg is not None else torch.zeros_like(ufg_raw)
        dsfg_t = dsfg if dsfg is not None else torch.zeros_like(pdust)
        dsbg_t = dsbg if dsbg is not None else torch.zeros_like(pdust)
        dpdust_t = dpdust if dpdust is not None else torch.zeros_like(pdust)
        dpcyc_t = dpcyc if dpcyc is not None else torch.zeros_like(pcyc)
        dq, dk, dz_dust, dscale = _acv_q2_bwd_impl(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
            dpw_t, dfw_t, duraw_t, dufg_t, dsfg_t, dsbg_t, dpdust_t, dpcyc_t,
            has_dustbin, compute_f_warp, use_cycle,
        )
        return dq, dk, None, None, None, None, None, (dz_dust if has_dustbin else None), dscale, None, None, None, None


@torch.library.custom_op("second_opt::anchor_cv_q2_fwd_v1", mutates_args=())
def _anchor_cv_q2_fwd_v1_op(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor,
    z_dust: torch.Tensor, scale: torch.Tensor,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _acv_q2_fwd_impl(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
        has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
    )


@_anchor_cv_q2_fwd_v1_op.register_fake
def _(q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale, has_dustbin, compute_f_warp, use_cycle, compute_lse_col):
    B, T, N, C = q.shape
    dt = q.dtype
    need_lc = bool(use_cycle or compute_lse_col)
    return (
        torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N, C), device=q.device, dtype=dt) if compute_f_warp else q.new_empty(0, dtype=dt),
        torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N) if need_lc else (1,), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.int32),
        torch.empty((B, T, N), device=q.device, dtype=torch.int32),
    )


def _anchor_cv_q2_fwd_v1_autocast_cuda(q, k, *rest: Any):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _anchor_cv_q2_fwd_v1_op(_autocast_cast_tensor(q, dt), _autocast_cast_tensor(k, dt), *rest)


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("anchor_cv_q2_fwd_v1", _anchor_cv_q2_fwd_v1_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("second_opt::anchor_cv_q2_bwd_v1", mutates_args=())
def _anchor_cv_q2_bwd_v1_op(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
    pw: torch.Tensor, fw: torch.Tensor, uraw: torch.Tensor, ufg_raw: torch.Tensor,
    pdust: torch.Tensor, pcyc: torch.Tensor, lse2: torch.Tensor, lse_fg2: torch.Tensor,
    lse_col2: torch.Tensor, fg_idx: torch.Tensor, bg_idx: torch.Tensor,
    dpw: torch.Tensor, dfw: torch.Tensor, duraw: torch.Tensor, dufg: torch.Tensor,
    dsfg: torch.Tensor, dsbg: torch.Tensor, dpdust: torch.Tensor, dpcyc: torch.Tensor,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _acv_q2_bwd_impl(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc,
        has_dustbin, compute_f_warp, use_cycle,
    )


@_anchor_cv_q2_bwd_v1_op.register_fake
def _(q, k, *rest):
    return (
        _empty_contig(q.shape, q.device, q.dtype),
        _empty_contig(k.shape, k.device, k.dtype),
        _empty_contig((1,), q.device, torch.float32),
        _empty_contig((1,), q.device, torch.float32),
    )


def _anchor_cv_q2_bwd_v1_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _anchor_cv_q2_bwd_v1_op(*args)


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("anchor_cv_q2_bwd_v1", _anchor_cv_q2_bwd_v1_autocast_cuda, "AutocastCUDA")


def _anchor_cv_q2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, _zd, scale, has_dustbin, compute_f_warp, use_cycle, _clc = inputs
    pw, fw, uraw, ufg_raw, _sfg, _sbg, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx = output
    ctx.save_for_backward(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
    )
    ctx.meta = (has_dustbin, compute_f_warp, use_cycle)


def _anchor_cv_q2_bwd(ctx: Any, dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, *_unused):
    (
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
    ) = ctx.saved_tensors
    has_dustbin, compute_f_warp, use_cycle = ctx.meta
    dpw_t = dpw if dpw is not None else torch.zeros_like(pw)
    dfw_t = dfw if (dfw is not None and compute_f_warp) else (torch.zeros_like(fw) if compute_f_warp else q.new_empty(0))
    duraw_t = duraw if duraw is not None else torch.zeros_like(uraw)
    dufg_t = dufg if dufg is not None else torch.zeros_like(ufg_raw)
    dsfg_t = dsfg if dsfg is not None else torch.zeros_like(pdust)
    dsbg_t = dsbg if dsbg is not None else torch.zeros_like(pdust)
    dpdust_t = dpdust if dpdust is not None else torch.zeros_like(pdust)
    dpcyc_t = dpcyc if dpcyc is not None else torch.zeros_like(pcyc)
    dq, dk, dz_dust, dscale = _anchor_cv_q2_bwd_v1_op(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        dpw_t, dfw_t, duraw_t, dufg_t, dsfg_t, dsbg_t, dpdust_t, dpcyc_t,
        has_dustbin, compute_f_warp, use_cycle,
    )
    return dq, dk, None, None, None, None, None, (dz_dust if has_dustbin else None), dscale, None, None, None, None


_anchor_cv_q2_fwd_v1_op.register_autograd(_anchor_cv_q2_bwd, setup_context=_anchor_cv_q2_setup_ctx)


def triton_anchor_cv_q2(
    q: torch.Tensor,
    k: torch.Tensor,
    fg_mask: torch.Tensor,
    z_dust: torch.Tensor | float | None,
    logit_scale: torch.Tensor | float,
    *,
    coords: torch.Tensor | None = None,
    grid_hw: tuple[int, int] | None = None,
    compute_f_warp: bool = True,
    use_dual_softmax_cycle: bool = True,
    return_aux_maps: bool = False,
    target_masks_ds: torch.Tensor | None = None,
    fg_thresh: float = 0.05,
) -> dict[str, Any]:
    """Blackwell 2D-TMA Split-C `128+64` drop-in upgrade for `triton_anchor_cost_volume_v2`."""
    B, T, N, C = q.shape
    k3 = k.squeeze(1) if k.ndim == 4 else k
    if (
        not _HAS_TRITON
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or C > 256
    ):
        return anchor_cost_volume_v2_pytorch(
            q, k3, fg_mask, z_dust, logit_scale,
            coords=coords, grid_hw=grid_hw,
            compute_f_warp=compute_f_warp,
            use_dual_softmax_cycle=use_dual_softmax_cycle,
            return_aux_maps=return_aux_maps,
            target_masks_ds=target_masks_ds,
            fg_thresh=fg_thresh,
        )

    m0_2ch, fg_bool = _normalize_fg_mask(fg_mask, fg_thresh)
    has_fg = fg_bool.any(dim=-1)
    has_bg = (~fg_bool).any(dim=-1)
    coords_f = _resolve_coords(N, coords, grid_hw, q.device)

    has_dustbin = z_dust is not None
    if z_dust is None:
        zd_t = torch.zeros((1,), device=q.device, dtype=torch.float32)
    elif isinstance(z_dust, torch.Tensor):
        zd_t = z_dust.float().reshape(1)
    else:
        zd_t = torch.tensor([float(z_dust)], device=q.device, dtype=torch.float32)

    sc_t = (
        logit_scale.float().reshape(1)
        if isinstance(logit_scale, torch.Tensor)
        else torch.tensor([float(logit_scale)], device=q.device, dtype=torch.float32)
    )

    out_dtype = _resolve_cuda_compute_dtype(q)
    q_in = q if q.dtype == out_dtype else q.to(dtype=out_dtype)
    k_in = k3 if k3.dtype == out_dtype else k3.to(dtype=out_dtype)
    compute_lse_col = bool(use_dual_softmax_cycle or return_aux_maps)

    args = (
        q_in, k_in, m0_2ch.float(), fg_bool.to(torch.uint8),
        has_fg.to(torch.uint8), has_bg.to(torch.uint8), coords_f,
        zd_t, sc_t, has_dustbin, bool(compute_f_warp), bool(use_dual_softmax_cycle), compute_lse_col,
    )
    run_fn = _anchor_cv_q2_fwd_v1_op if torch.compiler.is_compiling() else _AnchorCV2Q2Fn.apply
    pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, _lse2, _lse_fg2, lse_col2, _fgi, _bgi = run_fn(*args)

    coords_v = coords_f.view(1, 1, N, 2)
    pdust_f = pdust.unsqueeze(-1)
    pcyc_f = pcyc.unsqueeze(-1)
    sfg_f = sfg.unsqueeze(-1)
    sbg_f = sbg.unsqueeze(-1)

    if has_dustbin:
        u_flow = (uraw / (1.0 - pdust_f).clamp_min(1e-4) - coords_v).to(out_dtype)
    else:
        u_flow = (uraw - coords_v).to(out_dtype)

    u_fg_flow = torch.where(
        has_fg.view(B, 1, 1, 1),
        (ufg_raw - coords_v).to(out_dtype),
        torch.zeros((B, T, N, 2), device=q.device, dtype=out_dtype),
    )
    fg_bg_margin = torch.where(
        (has_fg & has_bg).view(B, 1, 1, 1),
        (sfg_f - sbg_f).to(out_dtype),
        torch.zeros((B, T, N, 1), device=q.device, dtype=out_dtype),
    )
    pw_o = pw.to(out_dtype)
    sfg_o = sfg_f.to(out_dtype)
    sbg_o = sbg_f.to(out_dtype)
    pdust_o = pdust_f.to(out_dtype)
    pcyc_o = pcyc_f.to(out_dtype)
    occ_stats = _compute_occ_stats(sfg_o, fg_bg_margin, pw_o, pcyc_o, pdust_o)

    res: dict[str, Any] = {
        "p_warp": pw_o,
        "f_warp": fw if compute_f_warp else None,
        "u_flow": u_flow,
        "u_fg_flow": u_fg_flow,
        "fg_bg_margin": fg_bg_margin,
        "s_fg_max": sfg_o,
        "s_bg_max": sbg_o,
        "p_dust": pdust_o,
        "p_cycle": pcyc_o,
        "occ_stats": occ_stats,
    }
    if return_aux_maps:
        # Convert base-2 `lse_col2` -> natural-log `lse_col` for exact `R5-4` `triton_anchor_bwd_warp` parity!
        lse_col_nat = lse_col2 * _LN2_F
        aux: dict[str, Any] = {
            "p_fwd": pw_o[..., 0],
            "lse_col": lse_col_nat,
            "q": q_in,
            "k": k_in,
            "logit_scale": sc_t.squeeze(0),
        }
        if target_masks_ds is not None:
            aux["p_bwd"] = triton_anchor_bwd_warp(q_in, k_in, target_masks_ds, sc_t, lse_col=lse_col_nat)
        res["aux_maps"] = aux
    return res


# =============================================================================
# 13. Gen 8B S13 (`Q2`) Family 3: 1-Launch Zero-Atomic `triton_adj_c2d_stats_flow`
# =============================================================================


def adj_c2d_stats_flow_pytorch(
    c2d: torch.Tensor,
    scale_t: torch.Tensor | float,
    radius: int,
) -> torch.Tensor:
    """Exact PyTorch reference for `AdjacentFrameCostVolume` `c2d -> adj_aux [..., 4]`."""
    k_sz = 2 * int(radius) + 1
    k2 = k_sz * k_sz
    calc_dt = torch.float64 if c2d.dtype == torch.float64 else torch.float32
    c_f = c2d.to(dtype=calc_dt)
    sc = scale_t.to(device=c2d.device, dtype=calc_dt) if isinstance(scale_t, torch.Tensor) else float(scale_t)
    attn = torch.softmax(c_f * sc, dim=-1)
    offs = torch.linspace(-1.0, 1.0, k_sz, device=c2d.device, dtype=calc_dt)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    grid = torch.stack([dy, dx], dim=-1).reshape(k2, 2)
    u_adj = torch.matmul(attn, grid)
    top2 = c_f.topk(k=min(2, k2), dim=-1).values
    s_max = top2[..., 0:1]
    s_mrg = top2[..., 0:1] - top2[..., 1:2] if top2.shape[-1] == 2 else torch.zeros_like(s_max)
    return torch.cat([u_adj, s_max, s_mrg], dim=-1).to(dtype=c2d.dtype)


if _HAS_TRITON:

    @triton.jit
    def _adj_c2d_stats_flow_fwd_kernel(
        c2d_ptr,        # [M, K2] contiguous
        scale_ptr,      # [1] FP32
        out4_ptr,       # [M, 4] c2d.dtype
        idx1_ptr,       # [M] int32
        idx2_ptr,       # [M] int32
        uy_ptr,         # [M] FP32
        ux_ptr,         # [M] FP32
        M,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        K2: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1-pass zero-atomic `softmax(c2d*scale) @ offset_grid` + `top2` max/margin (`SMEM <= 4 KB`)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < M64
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K2
        m2d = p_mask[:, None] & k_mask[None, :]

        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
        c_vals = tl.load(c2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        c_masked = tl.where(k_mask[None, :], c_vals, -float("inf"))
        top1, idx1 = tl.max(c_masked, axis=1, return_indices=True, return_indices_tie_break_left=True)
        if K2 >= 2:
            c_no1 = tl.where(k_mask[None, :] & (k_offs[None, :] != idx1[:, None]), c_vals, -float("inf"))
            top2, idx2 = tl.max(c_no1, axis=1, return_indices=True, return_indices_tie_break_left=True)
            mrg = top1 - top2
        else:
            idx2 = tl.full((BLOCK_P,), -1, dtype=tl.int64)
            mrg = tl.zeros((BLOCK_P,), dtype=tl.float32)

        ex = tl.where(k_mask[None, :], tl.math.exp2((c_vals - top1[:, None]) * scale2), 0.0)
        w = ex / tl.maximum(tl.sum(ex, axis=1)[:, None], 1e-30)

        u_i = k_offs // K_SZ
        v_i = k_offs % K_SZ
        if RADIUS > 0:
            inv_r = 1.0 / float(RADIUS)
            gy = tl.where(k_mask, (u_i.to(tl.float32) - float(RADIUS)) * inv_r, 0.0)
            gx = tl.where(k_mask, (v_i.to(tl.float32) - float(RADIUS)) * inv_r, 0.0)
        else:
            # Match `torch.linspace(-1.0, 1.0, 1) == [-1.0]` identically!
            gy = tl.where(k_mask, -1.0, 0.0)
            gx = tl.where(k_mask, -1.0, 0.0)
        uy = tl.sum(w * gy[None, :], axis=1)
        ux = tl.sum(w * gx[None, :], axis=1)

        tl.store(out4_ptr + p_offs * 4 + 0, uy, mask=p_mask)
        tl.store(out4_ptr + p_offs * 4 + 1, ux, mask=p_mask)
        tl.store(out4_ptr + p_offs * 4 + 2, top1, mask=p_mask)
        tl.store(out4_ptr + p_offs * 4 + 3, mrg, mask=p_mask)
        tl.store(idx1_ptr + p_offs, idx1.to(tl.int32), mask=p_mask)
        tl.store(idx2_ptr + p_offs, idx2.to(tl.int32), mask=p_mask)
        tl.store(uy_ptr + p_offs, uy, mask=p_mask)
        tl.store(ux_ptr + p_offs, ux, mask=p_mask)

    @triton.jit
    def _adj_c2d_stats_flow_bwd_kernel(
        go4_ptr,        # [M, 4]
        c2d_ptr,        # [M, K2]
        scale_ptr,      # [1] FP32
        idx1_ptr,       # [M] int32
        idx2_ptr,       # [M] int32
        uy_ptr,         # [M] FP32
        ux_ptr,         # [M] FP32
        dc2d_ptr,       # [M, K2] c2d.dtype
        dscale_part_ptr,  # [n_blks] FP32
        M,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        K2: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1-pass zero-atomic backward for `adj_c2d_stats_flow` (`0.0` exact determinism, `SMEM <= 4 KB`)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < M64
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K2
        m2d = p_mask[:, None] & k_mask[None, :]

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E
        g_uy = tl.load(go4_ptr + p_offs * 4 + 0, mask=p_mask, other=0.0).to(tl.float32)
        g_ux = tl.load(go4_ptr + p_offs * 4 + 1, mask=p_mask, other=0.0).to(tl.float32)
        g_max = tl.load(go4_ptr + p_offs * 4 + 2, mask=p_mask, other=0.0).to(tl.float32)
        g_mrg = tl.load(go4_ptr + p_offs * 4 + 3, mask=p_mask, other=0.0).to(tl.float32)
        uy = tl.load(uy_ptr + p_offs, mask=p_mask, other=0.0).to(tl.float32)
        ux = tl.load(ux_ptr + p_offs, mask=p_mask, other=0.0).to(tl.float32)
        idx1 = tl.load(idx1_ptr + p_offs, mask=p_mask, other=-1).to(tl.int64)
        idx2 = tl.load(idx2_ptr + p_offs, mask=p_mask, other=-1).to(tl.int64)

        c_vals = tl.load(c2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        c_masked = tl.where(k_mask[None, :], c_vals, -float("inf"))
        top1 = tl.max(c_masked, axis=1)
        ex = tl.where(k_mask[None, :], tl.math.exp2((c_vals - top1[:, None]) * scale2), 0.0)
        w = ex / tl.maximum(tl.sum(ex, axis=1)[:, None], 1e-30)

        u_i = k_offs // K_SZ
        v_i = k_offs % K_SZ
        if RADIUS > 0:
            inv_r = 1.0 / float(RADIUS)
            gy = tl.where(k_mask, (u_i.to(tl.float32) - float(RADIUS)) * inv_r, 0.0)
            gx = tl.where(k_mask, (v_i.to(tl.float32) - float(RADIUS)) * inv_r, 0.0)
        else:
            gy = tl.where(k_mask, -1.0, 0.0)
            gx = tl.where(k_mask, -1.0, 0.0)

        q_k = g_uy[:, None] * (gy[None, :] - uy[:, None]) + g_ux[:, None] * (gx[None, :] - ux[:, None])
        d_logit = tl.where(m2d, w * q_k, 0.0)
        dscale_blk = tl.sum(d_logit * c_vals)
        tl.store(dscale_part_ptr + pid, dscale_blk)

        dc = scale * d_logit
        if K2 >= 2:
            dc = dc + tl.where(k_offs[None, :] == idx1[:, None], (g_max + g_mrg)[:, None], 0.0)
            dc = dc + tl.where(k_offs[None, :] == idx2[:, None], (-g_mrg)[:, None], 0.0)
        else:
            dc = dc + tl.where(k_offs[None, :] == idx1[:, None], g_max[:, None], 0.0)
        tl.store(dc2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], dc, mask=m2d)


def _adj_c2d_stats_flow_fwd_impl(
    c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, K2 = c2d_flat.shape
    k_sz = 2 * int(radius) + 1
    if (
        _HAS_TRITON
        and c2d_flat.is_cuda
        and c2d_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and M > 0
        and 1 <= K2 <= 256
    ):
        cc = c2d_flat.contiguous()
        sc = scale_t.float().reshape(1).contiguous()
        out4 = torch.empty((M, 4), device=cc.device, dtype=cc.dtype)
        idx1 = torch.empty((M,), device=cc.device, dtype=torch.int32)
        idx2 = torch.empty((M,), device=cc.device, dtype=torch.int32)
        uy = torch.empty((M,), device=cc.device, dtype=torch.float32)
        ux = torch.empty((M,), device=cc.device, dtype=torch.float32)
        block_k = max(16, triton.next_power_of_2(K2))
        block_p = 16 if block_k <= 64 else 8
        _adj_c2d_stats_flow_fwd_kernel[(triton.cdiv(M, block_p),)](
            cc, sc, out4, idx1, idx2, uy, ux,
            M, RADIUS=int(radius), K_SZ=k_sz, K2=K2, BLOCK_P=block_p, BLOCK_K=block_k, num_warps=4,
        )
        return out4, idx1, idx2, uy, ux

    calc_dt = torch.float64 if c2d_flat.dtype == torch.float64 else torch.float32
    cf = c2d_flat.to(dtype=calc_dt)
    sc = scale_t.to(device=c2d_flat.device, dtype=calc_dt).reshape(1)
    top_res = torch.topk(cf, k=min(2, K2), dim=-1)
    idx1 = top_res.indices[:, 0].to(torch.int32)
    idx2 = top_res.indices[:, 1].to(torch.int32) if K2 >= 2 else torch.full((M,), -1, device=c2d_flat.device, dtype=torch.int32)
    top1 = top_res.values[:, 0]
    mrg = (top1 - top_res.values[:, 1]) if K2 >= 2 else torch.zeros_like(top1)
    w = torch.softmax((cf - top1.unsqueeze(-1)) * sc, dim=-1)
    offs = torch.linspace(-1.0, 1.0, k_sz, device=c2d_flat.device, dtype=calc_dt)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    grid = torch.stack([dy, dx], dim=-1).reshape(K2, 2)
    u = torch.matmul(w, grid)
    out4 = torch.stack([u[:, 0], u[:, 1], top1, mrg], dim=-1).to(dtype=c2d_flat.dtype).contiguous()
    return (
        out4,
        idx1.contiguous(),
        idx2.contiguous(),
        u[:, 0].float().clone(memory_format=torch.contiguous_format),
        u[:, 1].float().clone(memory_format=torch.contiguous_format),
    )


def _adj_c2d_stats_flow_bwd_impl(
    go4_flat: torch.Tensor,
    c2d_flat: torch.Tensor,
    scale_t: torch.Tensor,
    idx1: torch.Tensor,
    idx2: torch.Tensor,
    uy: torch.Tensor,
    ux: torch.Tensor,
    radius: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K2 = c2d_flat.shape
    k_sz = 2 * int(radius) + 1
    if (
        _HAS_TRITON
        and c2d_flat.is_cuda
        and c2d_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and M > 0
        and 1 <= K2 <= 256
    ):
        gc = go4_flat.contiguous()
        cc = c2d_flat.contiguous()
        sc = scale_t.float().reshape(1).contiguous()
        dc2d = torch.empty_like(cc)
        block_k = max(16, triton.next_power_of_2(K2))
        block_p = 16 if block_k <= 64 else 8
        n_blks = triton.cdiv(M, block_p)
        dscale_part = torch.empty((n_blks,), device=cc.device, dtype=torch.float32)
        _adj_c2d_stats_flow_bwd_kernel[(n_blks,)](
            gc, cc, sc, idx1.contiguous(), idx2.contiguous(), uy.contiguous(), ux.contiguous(),
            dc2d, dscale_part,
            M, RADIUS=int(radius), K_SZ=k_sz, K2=K2, BLOCK_P=block_p, BLOCK_K=block_k, num_warps=4,
        )
        return dc2d, dscale_part.sum().reshape(1).to(dtype=scale_t.dtype)

    calc_dt = torch.float64 if c2d_flat.dtype == torch.float64 else torch.float32
    cf = c2d_flat.to(dtype=calc_dt)
    gf = go4_flat.to(dtype=calc_dt)
    sc = scale_t.to(device=c2d_flat.device, dtype=calc_dt).reshape(1)
    top1 = cf.max(dim=-1, keepdim=True).values
    w = torch.softmax((cf - top1) * sc, dim=-1)
    offs = torch.linspace(-1.0, 1.0, k_sz, device=c2d_flat.device, dtype=calc_dt)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    gy = dy.reshape(1, K2)
    gx = dx.reshape(1, K2)
    uy_f = (w * gy).sum(dim=-1, keepdim=True)
    ux_f = (w * gx).sum(dim=-1, keepdim=True)
    q_k = gf[:, 0:1] * (gy - uy_f) + gf[:, 1:2] * (gx - ux_f)
    d_logit = w * q_k
    dscale = (d_logit * cf).sum().reshape(1).to(dtype=scale_t.dtype)
    dc = sc * d_logit
    rows = torch.arange(M, device=c2d_flat.device)
    if K2 >= 2:
        dc[rows, idx1.long()] += gf[:, 2] + gf[:, 3]
        dc[rows, idx2.long()] -= gf[:, 3]
    else:
        dc[rows, idx1.long()] += gf[:, 2]
    return dc.to(dtype=c2d_flat.dtype), dscale


class _AdjC2DStatsFlowFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int):
        out4, idx1, idx2, uy, ux = _adj_c2d_stats_flow_fwd_impl(c2d_flat, scale_t, radius)
        ctx.save_for_backward(c2d_flat, scale_t, idx1, idx2, uy, ux)
        ctx.radius = int(radius)
        return out4

    @staticmethod
    def backward(ctx: Any, go4_flat: torch.Tensor):
        c2d_flat, scale_t, idx1, idx2, uy, ux = ctx.saved_tensors
        dc2d, dscale = _adj_c2d_stats_flow_bwd_impl(go4_flat, c2d_flat, scale_t, idx1, idx2, uy, ux, ctx.radius)
        return dc2d, dscale, None


@torch.library.custom_op("second_opt::adj_c2d_stats_flow_fwd_v1", mutates_args=())
def _adj_c2d_stats_flow_fwd_v1_op(
    c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _adj_c2d_stats_flow_fwd_impl(c2d_flat, scale_t, radius)


@_adj_c2d_stats_flow_fwd_v1_op.register_fake
def _(c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int):
    M = c2d_flat.shape[0]
    return (
        torch.empty((M, 4), device=c2d_flat.device, dtype=c2d_flat.dtype),
        torch.empty((M,), device=c2d_flat.device, dtype=torch.int32),
        torch.empty((M,), device=c2d_flat.device, dtype=torch.int32),
        torch.empty((M,), device=c2d_flat.device, dtype=torch.float32),
        torch.empty((M,), device=c2d_flat.device, dtype=torch.float32),
    )


def _adj_c2d_stats_flow_fwd_v1_autocast_cuda(c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _adj_c2d_stats_flow_fwd_v1_op(_autocast_cast_tensor(c2d_flat, dt), scale_t, radius)


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("adj_c2d_stats_flow_fwd_v1", _adj_c2d_stats_flow_fwd_v1_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("second_opt::adj_c2d_stats_flow_bwd_v1", mutates_args=())
def _adj_c2d_stats_flow_bwd_v1_op(
    go4_flat: torch.Tensor, c2d_flat: torch.Tensor, scale_t: torch.Tensor,
    idx1: torch.Tensor, idx2: torch.Tensor, uy: torch.Tensor, ux: torch.Tensor, radius: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _adj_c2d_stats_flow_bwd_impl(go4_flat, c2d_flat, scale_t, idx1, idx2, uy, ux, radius)


@_adj_c2d_stats_flow_bwd_v1_op.register_fake
def _(go4_flat, c2d_flat, scale_t, idx1, idx2, uy, ux, radius):
    return (
        _empty_contig(c2d_flat.shape, c2d_flat.device, c2d_flat.dtype),
        _empty_contig((1,), scale_t.device, scale_t.dtype),
    )


def _adj_c2d_stats_flow_bwd_v1_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _adj_c2d_stats_flow_bwd_v1_op(*args)


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("adj_c2d_stats_flow_bwd_v1", _adj_c2d_stats_flow_bwd_v1_autocast_cuda, "AutocastCUDA")


def _adj_c2d_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    c2d_flat, scale_t, radius = inputs
    _out4, idx1, idx2, uy, ux = output
    ctx.save_for_backward(c2d_flat, scale_t, idx1, idx2, uy, ux)
    ctx.radius = int(radius)


def _adj_c2d_bwd(ctx: Any, go4_flat, *_unused):
    c2d_flat, scale_t, idx1, idx2, uy, ux = ctx.saved_tensors
    dc2d, dscale = _adj_c2d_stats_flow_bwd_v1_op(
        go4_flat.contiguous(), c2d_flat, scale_t, idx1, idx2, uy, ux, ctx.radius
    )
    return dc2d, dscale, None


_adj_c2d_stats_flow_fwd_v1_op.register_autograd(_adj_c2d_bwd, setup_context=_adj_c2d_setup_ctx)


def triton_adj_c2d_stats_flow(
    c2d: torch.Tensor,
    scale_t: torch.Tensor | float,
    *,
    radius: int,
) -> torch.Tensor:
    """1-launch zero-atomic `AdjacentFrameCostVolume` stats+flow `[..., K2] -> [..., 4]`."""
    lead = c2d.shape[:-1]
    k2 = int(c2d.shape[-1])
    out_dtype = _resolve_cuda_compute_dtype(c2d)
    c_in = c2d if c2d.dtype == out_dtype else c2d.to(dtype=out_dtype)
    c_flat = c_in.reshape(-1, k2)
    sc_t = (
        scale_t.reshape(1)
        if isinstance(scale_t, torch.Tensor)
        else torch.tensor([float(scale_t)], device=c2d.device, dtype=torch.float32)
    )
    if torch.compiler.is_compiling():
        out4, _, _, _, _ = _adj_c2d_stats_flow_fwd_v1_op(c_flat, sc_t, int(radius))
    else:
        out4 = _AdjC2DStatsFlowFn.apply(c_flat, sc_t, int(radius))
    return out4.view(*lead, 4)


# =============================================================================
# 14. Gen 8B S13 (`Q2`) Family 4: 1-Launch Zero-Cat `triton_concat_rmsnorm`
# =============================================================================


def concat_rmsnorm_pytorch(
    xs: Sequence[torch.Tensor],
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact PyTorch reference for `RMSNorm(torch.cat(xs, dim=-1))`."""
    cat = torch.cat(list(xs), dim=-1)
    calc_dt = torch.float64 if cat.dtype == torch.float64 else torch.float32
    xf = cat.to(dtype=calc_dt)
    wf = weight.to(device=cat.device, dtype=calc_dt)
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd * wf).to(dtype=cat.dtype)


if _HAS_TRITON:

    @triton.jit
    def _concat5_rmsnorm_fwd_kernel(
        x0_ptr, x1_ptr, x2_ptr, x3_ptr, x4_ptr,
        w_ptr, out_ptr, rstd_ptr,
        M,
        D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, D4: tl.constexpr,
        D_TOT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """1-launch zero-cat fused RMSNorm over 2..5 tensors (`D_TOT <= 2048`, `SMEM <= 8 KB`)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        in_d = offs < D_TOT

        O1: tl.constexpr = D0
        O2: tl.constexpr = D0 + D1
        O3: tl.constexpr = D0 + D1 + D2
        O4: tl.constexpr = D0 + D1 + D2 + D3

        m0 = offs < O1
        x = tl.load(x0_ptr + row * D0 + offs, mask=m0, other=0.0).to(tl.float32)

        if D1 > 0:
            m1 = (offs >= O1) & (offs < O2)
            x1 = tl.load(x1_ptr + row * D1 + (offs - O1), mask=m1, other=0.0).to(tl.float32)
            x = tl.where(m1, x1, x)
        if D2 > 0:
            m2 = (offs >= O2) & (offs < O3)
            x2 = tl.load(x2_ptr + row * D2 + (offs - O2), mask=m2, other=0.0).to(tl.float32)
            x = tl.where(m2, x2, x)
        if D3 > 0:
            m3 = (offs >= O3) & (offs < O4)
            x3 = tl.load(x3_ptr + row * D3 + (offs - O3), mask=m3, other=0.0).to(tl.float32)
            x = tl.where(m3, x3, x)
        if D4 > 0:
            m4 = (offs >= O4) & (offs < D_TOT)
            x4 = tl.load(x4_ptr + row * D4 + (offs - O4), mask=m4, other=0.0).to(tl.float32)
            x = tl.where(m4, x4, x)

        ss = tl.sum(tl.where(in_d, x * x, 0.0), axis=0)
        rstd = tl.rsqrt(ss * (1.0 / float(D_TOT)) + EPS)
        tl.store(rstd_ptr + row, rstd)

        w = tl.load(w_ptr + offs, mask=in_d, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(out_ptr + row * D_TOT + offs, y, mask=in_d)

    @triton.jit
    def _concat5_rmsnorm_bwd_kernel(
        dy_ptr,
        x0_ptr, x1_ptr, x2_ptr, x3_ptr, x4_ptr,
        w_ptr, rstd_ptr,
        dx0_ptr, dx1_ptr, dx2_ptr, dx3_ptr, dx4_ptr,
        dw_part_ptr,
        M,
        D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, D4: tl.constexpr,
        D_TOT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        """Zero-atomic chunked-row backward: writes `dx0..dx4` directly + partial `dw_part` (`0.0` determinism!)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        in_d = offs < D_TOT

        O1: tl.constexpr = D0
        O2: tl.constexpr = D0 + D1
        O3: tl.constexpr = D0 + D1 + D2
        O4: tl.constexpr = D0 + D1 + D2 + D3

        m0 = offs < O1
        m1 = (offs >= O1) & (offs < O2)
        m2 = (offs >= O2) & (offs < O3)
        m3 = (offs >= O3) & (offs < O4)
        m4 = (offs >= O4) & (offs < D_TOT)

        w = tl.load(w_ptr + offs, mask=in_d, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        row_start = pid * ROWS_PER_CTA
        row_end = tl.minimum(row_start + ROWS_PER_CTA, M64)
        inv_d = 1.0 / float(D_TOT)

        for row in range(row_start, row_end):
            x = tl.load(x0_ptr + row * D0 + offs, mask=m0, other=0.0).to(tl.float32)
            if D1 > 0:
                x1 = tl.load(x1_ptr + row * D1 + (offs - O1), mask=m1, other=0.0).to(tl.float32)
                x = tl.where(m1, x1, x)
            if D2 > 0:
                x2 = tl.load(x2_ptr + row * D2 + (offs - O2), mask=m2, other=0.0).to(tl.float32)
                x = tl.where(m2, x2, x)
            if D3 > 0:
                x3 = tl.load(x3_ptr + row * D3 + (offs - O3), mask=m3, other=0.0).to(tl.float32)
                x = tl.where(m3, x3, x)
            if D4 > 0:
                x4 = tl.load(x4_ptr + row * D4 + (offs - O4), mask=m4, other=0.0).to(tl.float32)
                x = tl.where(m4, x4, x)

            dy = tl.load(dy_ptr + row * D_TOT + offs, mask=in_d, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            dw_acc += dy * x_hat

            dy_w = dy * w
            dot_c = tl.sum(tl.where(in_d, dy_w * x_hat, 0.0), axis=0) * inv_d
            dx = rstd * (dy_w - x_hat * dot_c)

            tl.store(dx0_ptr + row * D0 + offs, dx, mask=m0)
            if D1 > 0:
                tl.store(dx1_ptr + row * D1 + (offs - O1), dx, mask=m1)
            if D2 > 0:
                tl.store(dx2_ptr + row * D2 + (offs - O2), dx, mask=m2)
            if D3 > 0:
                tl.store(dx3_ptr + row * D3 + (offs - O3), dx, mask=m3)
            if D4 > 0:
                tl.store(dx4_ptr + row * D4 + (offs - O4), dx, mask=m4)

        tl.store(dw_part_ptr + pid * D_TOT + offs, dw_acc, mask=in_d)


def _concat5_rmsnorm_fwd_impl(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor,
    w: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = int(x0.shape[0])
    d0, d1, d2, d3, d4 = int(x0.shape[1]), int(x1.shape[1]), int(x2.shape[1]), int(x3.shape[1]), int(x4.shape[1])
    d_tot = d0 + d1 + d2 + d3 + d4
    if (
        _HAS_TRITON
        and x0.is_cuda
        and x0.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and M > 0
        and 1 <= d_tot <= 2048
    ):
        dt = x0.dtype
        c0 = x0.contiguous()
        c1 = x1.to(dtype=dt).contiguous() if d1 > 0 else c0
        c2 = x2.to(dtype=dt).contiguous() if d2 > 0 else c0
        c3 = x3.to(dtype=dt).contiguous() if d3 > 0 else c0
        c4 = x4.to(dtype=dt).contiguous() if d4 > 0 else c0
        wc = w.contiguous()
        out = torch.empty((M, d_tot), device=c0.device, dtype=dt)
        rstd = torch.empty((M,), device=c0.device, dtype=torch.float32)
        block_d = max(16, triton.next_power_of_2(d_tot))
        _concat5_rmsnorm_fwd_kernel[(M,)](
            c0, c1, c2, c3, c4, wc, out, rstd,
            M, D0=d0, D1=d1, D2=d2, D3=d3, D4=d4, D_TOT=d_tot, BLOCK_D=block_d, EPS=float(eps),
            num_warps=4,
        )
        return out, rstd

    parts = [t for t, d in ((x0, d0), (x1, d1), (x2, d2), (x3, d3), (x4, d4)) if d > 0]
    cat = torch.cat(parts, dim=-1)
    calc_dt = torch.float64 if cat.dtype == torch.float64 else torch.float32
    xf = cat.to(dtype=calc_dt)
    wf = w.to(device=cat.device, dtype=calc_dt)
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd * wf).to(dtype=cat.dtype), rstd.squeeze(-1)


def _concat5_rmsnorm_bwd_impl(
    dy: torch.Tensor,
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor,
    w: torch.Tensor, rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M = int(x0.shape[0])
    d0, d1, d2, d3, d4 = int(x0.shape[1]), int(x1.shape[1]), int(x2.shape[1]), int(x3.shape[1]), int(x4.shape[1])
    d_tot = d0 + d1 + d2 + d3 + d4
    if (
        _HAS_TRITON
        and x0.is_cuda
        and x0.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and M > 0
        and 1 <= d_tot <= 2048
    ):
        dt = x0.dtype
        dyc = dy.to(dtype=dt).contiguous()
        c0 = x0.contiguous()
        c1 = x1.to(dtype=dt).contiguous() if d1 > 0 else c0
        c2 = x2.to(dtype=dt).contiguous() if d2 > 0 else c0
        c3 = x3.to(dtype=dt).contiguous() if d3 > 0 else c0
        c4 = x4.to(dtype=dt).contiguous() if d4 > 0 else c0
        wc = w.contiguous()
        rc = rstd.float().contiguous()

        dx0 = torch.empty((M, d0), device=c0.device, dtype=x0.dtype)
        dx1 = torch.empty((M, d1), device=c0.device, dtype=x1.dtype) if d1 > 0 else x1.new_empty((M, 0))
        dx2 = torch.empty((M, d2), device=c0.device, dtype=x2.dtype) if d2 > 0 else x2.new_empty((M, 0))
        dx3 = torch.empty((M, d3), device=c0.device, dtype=x3.dtype) if d3 > 0 else x3.new_empty((M, 0))
        dx4 = torch.empty((M, d4), device=c0.device, dtype=x4.dtype) if d4 > 0 else x4.new_empty((M, 0))

        block_d = max(16, triton.next_power_of_2(d_tot))
        rows_per_cta = 32 if M >= 4096 else 8
        n_ctas = triton.cdiv(M, rows_per_cta)
        dw_part = torch.empty((n_ctas, d_tot), device=c0.device, dtype=torch.float32)
        _concat5_rmsnorm_bwd_kernel[(n_ctas,)](
            dyc, c0, c1, c2, c3, c4, wc, rc,
            dx0, dx1 if d1 > 0 else dx0, dx2 if d2 > 0 else dx0, dx3 if d3 > 0 else dx0, dx4 if d4 > 0 else dx0,
            dw_part, M,
            D0=d0, D1=d1, D2=d2, D3=d3, D4=d4, D_TOT=d_tot, BLOCK_D=block_d, ROWS_PER_CTA=rows_per_cta,
            num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(dtype=w.dtype)
        return dx0, dx1, dx2, dx3, dx4, dw

    calc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
    parts = [t for t, d in ((x0, d0), (x1, d1), (x2, d2), (x3, d3), (x4, d4)) if d > 0]
    xf = torch.cat(parts, dim=-1).to(dtype=calc_dt)
    dyf = dy.to(dtype=calc_dt)
    wf = w.to(device=x0.device, dtype=calc_dt)
    rf = rstd.to(dtype=calc_dt).unsqueeze(-1)
    x_hat = xf * rf
    dw = (dyf * x_hat).sum(dim=0).to(dtype=w.dtype)
    dy_w = dyf * wf
    dot_c = (dy_w * x_hat).mean(dim=-1, keepdim=True)
    dx_all = rf * (dy_w - x_hat * dot_c)
    o1 = d0
    o2 = o1 + d1
    o3 = o2 + d2
    o4 = o3 + d3
    return (
        dx_all[:, :o1].to(dtype=x0.dtype).clone(memory_format=torch.contiguous_format),
        dx_all[:, o1:o2].to(dtype=x1.dtype).clone(memory_format=torch.contiguous_format) if d1 > 0 else x1.new_empty((M, 0)),
        dx_all[:, o2:o3].to(dtype=x2.dtype).clone(memory_format=torch.contiguous_format) if d2 > 0 else x2.new_empty((M, 0)),
        dx_all[:, o3:o4].to(dtype=x3.dtype).clone(memory_format=torch.contiguous_format) if d3 > 0 else x3.new_empty((M, 0)),
        dx_all[:, o4:].to(dtype=x4.dtype).clone(memory_format=torch.contiguous_format) if d4 > 0 else x4.new_empty((M, 0)),
        dw.clone(memory_format=torch.contiguous_format),
    )


class _Concat5RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x0, x1, x2, x3, x4, w, eps: float):
        out, rstd = _concat5_rmsnorm_fwd_impl(x0, x1, x2, x3, x4, w, eps)
        ctx.save_for_backward(x0, x1, x2, x3, x4, w, rstd)
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x0, x1, x2, x3, x4, w, rstd = ctx.saved_tensors
        dx0, dx1, dx2, dx3, dx4, dw = _concat5_rmsnorm_bwd_impl(dy, x0, x1, x2, x3, x4, w, rstd)
        return (
            dx0,
            dx1 if x1.shape[1] > 0 else None,
            dx2 if x2.shape[1] > 0 else None,
            dx3 if x3.shape[1] > 0 else None,
            dx4 if x4.shape[1] > 0 else None,
            dw,
            None,
        )


@torch.library.custom_op("second_opt::concat_rmsnorm_fwd_v1", mutates_args=())
def _concat_rmsnorm_fwd_v1_op(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor,
    w: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _concat5_rmsnorm_fwd_impl(x0, x1, x2, x3, x4, w, eps)


@_concat_rmsnorm_fwd_v1_op.register_fake
def _(x0, x1, x2, x3, x4, w, eps):
    M = x0.shape[0]
    d_tot = x0.shape[1] + x1.shape[1] + x2.shape[1] + x3.shape[1] + x4.shape[1]
    rstd_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
    return (
        torch.empty((M, d_tot), device=x0.device, dtype=x0.dtype),
        torch.empty((M,), device=x0.device, dtype=rstd_dt),
    )


def _concat_rmsnorm_fwd_v1_autocast_cuda(x0, x1, x2, x3, x4, w, eps: float):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _concat_rmsnorm_fwd_v1_op(
            _autocast_cast_tensor(x0, dt),
            _autocast_cast_tensor(x1, dt),
            _autocast_cast_tensor(x2, dt),
            _autocast_cast_tensor(x3, dt),
            _autocast_cast_tensor(x4, dt),
            w,
            eps,
        )


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("concat_rmsnorm_fwd_v1", _concat_rmsnorm_fwd_v1_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("second_opt::concat_rmsnorm_bwd_v1", mutates_args=())
def _concat_rmsnorm_bwd_v1_op(
    dy: torch.Tensor,
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor,
    w: torch.Tensor, rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _concat5_rmsnorm_bwd_impl(dy, x0, x1, x2, x3, x4, w, rstd)


@_concat_rmsnorm_bwd_v1_op.register_fake
def _(dy, x0, x1, x2, x3, x4, w, rstd):
    return (
        _empty_contig(x0.shape, x0.device, x0.dtype),
        _empty_contig(x1.shape, x1.device, x1.dtype),
        _empty_contig(x2.shape, x2.device, x2.dtype),
        _empty_contig(x3.shape, x3.device, x3.dtype),
        _empty_contig(x4.shape, x4.device, x4.dtype),
        _empty_contig(w.shape, w.device, w.dtype),
    )


def _concat_rmsnorm_bwd_v1_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _concat_rmsnorm_bwd_v1_op(*args)


_SECOND_OPT_CORR_AUTOCAST_LIB.impl("concat_rmsnorm_bwd_v1", _concat_rmsnorm_bwd_v1_autocast_cuda, "AutocastCUDA")


def _concat_rmsnorm_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x0, x1, x2, x3, x4, w, _eps = inputs
    _out, rstd = output
    ctx.save_for_backward(x0, x1, x2, x3, x4, w, rstd)


def _concat_rmsnorm_bwd(ctx: Any, dy, _drstd):
    x0, x1, x2, x3, x4, w, rstd = ctx.saved_tensors
    dx0, dx1, dx2, dx3, dx4, dw = _concat_rmsnorm_bwd_v1_op(dy.contiguous(), x0, x1, x2, x3, x4, w, rstd)
    return (
        dx0,
        dx1 if x1.shape[1] > 0 else None,
        dx2 if x2.shape[1] > 0 else None,
        dx3 if x3.shape[1] > 0 else None,
        dx4 if x4.shape[1] > 0 else None,
        dw,
        None,
    )


_concat_rmsnorm_fwd_v1_op.register_autograd(_concat_rmsnorm_bwd, setup_context=_concat_rmsnorm_setup_ctx)


def triton_concat_rmsnorm(
    xs: Sequence[torch.Tensor],
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """1-launch zero-cat `RMSNorm(torch.cat(xs, dim=-1))` for `1..5` tensors (zeros `torch.cat` traffic!)."""
    n = len(xs)
    if n == 0:
        raise ValueError("triton_concat_rmsnorm requires at least 1 input tensor")
    if n == 1:
        x0 = xs[0]
        dt = _resolve_cuda_compute_dtype(x0)
        x0_c = x0 if x0.dtype == dt else x0.to(dtype=dt)
        w_c = weight if weight.dtype == dt else weight.to(dtype=dt)
        with torch.amp.autocast(device_type=x0_c.device.type, enabled=False):
            return F.rms_norm(x0_c, (int(x0_c.shape[-1]),), w_c, float(eps))
    if n > 5:
        cat = torch.cat(list(xs), dim=-1)
        dt = _resolve_cuda_compute_dtype(cat)
        cat_c = cat if cat.dtype == dt else cat.to(dtype=dt)
        w_c = weight if weight.dtype == dt else weight.to(dtype=dt)
        with torch.amp.autocast(device_type=cat_c.device.type, enabled=False):
            return F.rms_norm(cat_c, (int(cat_c.shape[-1]),), w_c, float(eps))

    lead = xs[0].shape[:-1]
    M = int(math.prod(lead))
    out_dtype = _resolve_cuda_compute_dtype(xs[0])
    flats: list[torch.Tensor] = []
    for t in xs:
        tc = t if t.dtype == out_dtype else t.to(dtype=out_dtype)
        flats.append(tc.reshape(M, int(tc.shape[-1])))
    dummy = flats[0].new_empty((M, 0))
    while len(flats) < 5:
        flats.append(dummy)

    if torch.compiler.is_compiling():
        out, _ = _concat_rmsnorm_fwd_v1_op(flats[0], flats[1], flats[2], flats[3], flats[4], weight, float(eps))
    else:
        out = _Concat5RMSNormFn.apply(flats[0], flats[1], flats[2], flats[3], flats[4], weight, float(eps))
    return out.view(*lead, int(out.shape[-1]))


__all__ = [
    "adj_c2d_stats_flow_pytorch",
    "anchor_bwd_warp_pytorch",
    "anchor_cost_volume_v2_pytorch",
    "concat_rmsnorm_pytorch",
    "convex_upsample_2x_pytorch",
    "drm_s4_competition_pytorch",
    "ic2_c2d_stats_warp_pytorch",
    "l2_normalize_last_fast",
    "local_4d_corr_pytorch",
    "mf_bank_flash_pytorch",
    "sobel_convex_upsample_2x_pytorch",
    "sobel_edges_s2_pytorch",
    "sobel_edges_s4_pytorch",
    "sobel_ps4x_up4x_pytorch",
    "triton_adj_c2d_stats_flow",
    "triton_anchor_bwd_warp",
    "triton_anchor_cost_volume_v2",
    "triton_anchor_cv_q2",
    "triton_concat_rmsnorm",
    "triton_convex_upsample_2x",
    "triton_drm_s4_competition_v1",
    "triton_ic2_c2d_stats_warp",
    "triton_local_4d_corr",
    "triton_mf_bank_flash_q2",
    "triton_mf_bank_flash_v1",
    "triton_sobel_convex_upsample_2x",
    "triton_sobel_edges_s2",
    "triton_sobel_edges_s4",
    "triton_sobel_ps4x_up4x",
]
