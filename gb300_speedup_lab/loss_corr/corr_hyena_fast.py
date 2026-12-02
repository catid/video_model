"""Milestone 3 (`P1-K5`): Fast `AnchorCV2/BwdWarp`, `HyenaND3D` Fused `dwconv1d_t + inner_gate`, & `Local4DCorr`.

Three drop-in Triton 3.9 kernel upgrades for `corrgdn2_v2` on GB300 (`sm_103`):
1. **`AnchorCV2` & `AnchorBwdWarp` (`P1-K5a`):**
   - `T`-split `bwd_dk` grid `(cdiv(N, BLOCK_K), B * T)` (`128 -> 1,024` CTAs @ `512²`, `72 -> 576` @ `384²`!)
     writing `dk_bt [B, T, N, C]` FP32 + exact `.sum(dim=1)` reduction (zero atomics, `8×` higher SM occupancy!).
   - Hardware SFU `tl.math.exp2` with pre-scaled `scale_log2 = scale * log2(e)` across `lse_col`,
     `fwd`, `dcol_pre`, `bwd_dq`, `bwd_dk`, and `bwd_warp` (zero `mul(log2e)` inside `[BLOCK_Q, BLOCK_K]`!).
   - 1-launch fused `D_row / D_fg / dz_dust` pre-reduction kernel replacing 12 PyTorch elementwise ops.
   - Dual eager (`torch.autograd.Function`) / compile (`@torch.library.custom_op` + autocast-safe
     non-aliasing `register_fake`) dispatch eliminating eager custom_op aliasing-check overhead.
2. **`HyenaND3D` Fused `dwconv1d_t + inner_gate` (`P1-K5b`, `short_conv_mode="separable"`):**
   - Fuses the 3-tap temporal depthwise conv (`short_conv_t`, both causal and symmetric) directly into
     `_hyena_inner_gate` (`z = RMSNorm(L2Norm(q) * SiLU(k))`) using in-place L2-hot `z_bhl` staging
     (1× `qs/ks` read, zero `q/k` allocation or saved activations -> **`-256 MiB/layer`** @ `512²`).
   - Zero-atomic backward with in-place L2-hot `q,k -> dq,dk` staging (`1×` `qs/ks` read) followed by
     fused `dx + dw` backward per stream (freeing transient `dq/dk` immediately).
   - Installs BOTH `HyenaND3D.forward` AND `HyenaND3D._forward_from_qkv` so it stacks seamlessly with
     `fp8_trunk` (`P0-K3` `fused_rmsnorm_qkv_mxfp8.py:1473`) in either patch order!
3. **`Local4DCorr` Tensor-Core Banded Halo Tile + Coalesced `3×3` Gather (`P1-K5c`):**
   - Replaces the `49×` uncoalesced scalar FP32 dot loop in `_local_corr2d_fwd` and `147×` FMA loop in
     `_local_corr2d_bwd` with `7×` coalesced halo loads + C-tiled (`BLOCK_C=64`) Blackwell Tensor-Core
     `tl.dot` (`[32, 64] @ [64, 64]`, zero register spills, arbitrary `C`).
   - Replaces stride-9 scattered stores in `_gather_3x3_4d_fwd` with 100% unit-stride coalesced writes.
   - *(Deliberately skips `triton_sobel_edges_s2` — already 0.169 ms.)*

All Triton kernels use fixed tiles with SMEM `<= 64 KB` (`<< 99 KB` ceiling) and `tl.full((), ..., tl.float32)`
guards against Triton's `int(1)` specialization. Never modifies `b300_400m_scratch/` on disk.
"""
from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from second_opt.vos import corr_kernels as _ck
from second_opt.vos.corr_kernels import (
    _compute_occ_stats,
    _dot_prec,
    _gather_3x3_4d_bwd_kernel,
    _local_corr2d_bwd_kernel,
    _local_corr2d_fwd_kernel,
    _normalize_fg_mask,
    _resolve_coords,
    anchor_bwd_warp_pytorch,
    anchor_cost_volume_v2_pytorch,
    local_4d_corr_pytorch,
)
from second_opt.vos.hyena_nd import (
    HyenaND3D,
    _hyena_conv1d_t_v1_fwd_op,
    _hyena_dwconv2d_qkv_fwd_op,
    _hyena_dwconv3d_qkv_fwd_op,
    _hyena_fftconv2d_v1_fwd_op,
    _hyena_fftconv3d_fwd_op,
    _hyena_inner_gate_fwd_op,
    _hyena_outer_gate_fwd_op,
)


# =============================================================================
# 1. P1-K5a: `AnchorCV2` & `AnchorBwdWarp` (`T`-split `bwd_dk` + `tl.math.exp2`)
# =============================================================================
@triton.jit
def _anchor_cv_lse_col_exp2_kernel(
    q_ptr,                          # [B, T, N, C] contiguous
    k_ptr,                          # [B, N, C] contiguous
    scale_ptr,                      # [1] fp32
    lse_col_ptr,                    # [B, T, N] fp32 (natural log)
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
    HAS_DUSTBIN: tl.constexpr,
    USE_CYCLE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    C_PAD: tl.constexpr,
    PREC: tl.constexpr,
):
    """Single-pass fused `f_warp` Flash kernel with hardware `tl.math.exp2` (`C <= 256`)."""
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
    HAS_DUSTBIN: tl.constexpr,
    COMPUTE_F_WARP: tl.constexpr,
    USE_CYCLE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """1-launch fused `D_row`, `D_fg`, and `dz_dust` pre-reduction (replaces 12 PyTorch ops & 24 MB temp!)."""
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
    q_ptr, k_ptr, scale_ptr, lse_ptr, lse_col_ptr, dpcyc_ptr,
    dcol_ptr,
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
    COMPUTE_F_WARP: tl.constexpr,
    USE_CYCLE: tl.constexpr,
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
    dk_bt_ptr,                      # [B, T, N, C] FP32 -> summed across T (8x CTA occupancy!)
    T, N, C,
    COMPUTE_F_WARP: tl.constexpr,
    USE_CYCLE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    C_PAD: tl.constexpr,
    PREC: tl.constexpr,
):
    """T-split Key-outer backward (`grid = (cdiv(N, BLOCK_K), B * T)` -> 1,024 CTAs @ 512²!) + `exp2`."""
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
    q_ptr, k_ptr, y_ptr, scale_ptr, lse_col_ptr,
    pbwd_ptr,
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
    q_ptr, k_ptr, y_ptr, scale_ptr, lse_col_ptr, pbwd_ptr, dpbwd_ptr,
    dk_bt_ptr,                      # [B, T, N, C] FP32 -> summed across T!
    T, N, C,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    C_PAD: tl.constexpr,
    PREC: tl.constexpr,
):
    """T-split BwdWarp Key backward (`grid = (cdiv(N, BLOCK_K), B * T)` -> 1,024 CTAs @ 512²!) + `exp2`."""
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
    q: torch.Tensor,
    k: torch.Tensor,
    m0_2ch: torch.Tensor,
    fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor,
    has_bg_u8: torch.Tensor,
    coords: torch.Tensor,
    z_dust: torch.Tensor,
    scale: torch.Tensor,
    has_dustbin: bool,
    compute_f_warp: bool,
    use_cycle: bool,
    compute_lse_col: bool,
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

    # 1. Fused 1-launch D_row / D_fg / dz_dust pre-reduction!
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

    # T-split bwd_dk (`grid = (cdiv(N, BLOCK_K_DK), B * T)` -> 1,024 CTAs @ 512²!)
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


@torch.library.custom_op("gb300_corr::anchor_cv_fast_fwd", mutates_args=())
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
def _anchor_cv_fast_fwd_fake(q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale, has_dustbin, compute_f_warp, use_cycle, compute_lse_col):
    B, T, N, C = q.shape
    dt = torch.get_autocast_dtype("cuda") if (q.is_cuda and torch.is_autocast_enabled("cuda")) else q.dtype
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


@torch.library.custom_op("gb300_corr::anchor_cv_fast_bwd", mutates_args=())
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
def _anchor_cv_fast_bwd_fake(q, k, *rest):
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


# --- Fast BwdWarp (T-split dk + exp2 + dual eager/compile) ---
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


@torch.library.custom_op("gb300_corr::anchor_bwd_warp_fast_fwd", mutates_args=())
def _anchor_bwd_warp_fast_fwd_op(
    q: torch.Tensor, k: torch.Tensor, y_t: torch.Tensor,
    scale: torch.Tensor, lse_col_in: torch.Tensor, has_lse_col: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _anchor_bwd_warp_fast_fwd_impl(q, k, y_t, scale, lse_col_in, has_lse_col)


@_anchor_bwd_warp_fast_fwd_op.register_fake
def _anchor_bwd_warp_fast_fwd_fake(q, k, y_t, scale, lse_col_in, has_lse_col):
    B, T, N, _C = q.shape
    return (
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        q.new_empty(0, dtype=torch.float32) if has_lse_col else torch.empty((B, T, N), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_corr::anchor_bwd_warp_fast_bwd", mutates_args=())
def _anchor_bwd_warp_fast_bwd_op(
    q: torch.Tensor, k: torch.Tensor, y_t: torch.Tensor,
    scale: torch.Tensor, lse_col: torch.Tensor, pbwd: torch.Tensor, dpbwd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _anchor_bwd_warp_fast_bwd_impl(q, k, y_t, scale, lse_col, pbwd, dpbwd)


@_anchor_bwd_warp_fast_bwd_op.register_fake
def _anchor_bwd_warp_fast_bwd_fake(q, k, y_t, scale, lse_col, pbwd, dpbwd):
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


def triton_anchor_bwd_warp_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    target_masks_ds: torch.Tensor,
    logit_scale: torch.Tensor | float,
    lse_col: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in fast `triton_anchor_bwd_warp` (`T`-split `bwd_dk` + `tl.math.exp2` + dual eager/compile)."""
    # bb0530a re-sync: mirror upstream `triton_anchor_bwd_warp` shape validation (fail closed, before any fallback).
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
    if (not q.is_cuda) or (q.dtype not in (torch.bfloat16, torch.float16, torch.float32)) or C > 256:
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


def triton_anchor_cost_volume_v2_fast(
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
    """Drop-in fast `triton_anchor_cost_volume_v2` (`T`-split `bwd_dk` + `tl.math.exp2` + fused pre-D)."""
    B, T, N, C = q.shape
    k3 = k.squeeze(1) if k.ndim == 4 else k
    if (not q.is_cuda) or (q.dtype not in (torch.bfloat16, torch.float16, torch.float32)) or C > 256:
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
        q_in, k_in, m0_2ch.float(), fg_bool.to(torch.uint8), has_fg.to(torch.uint8), has_bg.to(torch.uint8),
        coords_f, zd_t, sc_t, has_dustbin, bool(compute_f_warp), bool(use_dual_softmax_cycle), compute_lse_col,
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
            aux["p_bwd"] = triton_anchor_bwd_warp_fast(q, k3, target_masks_ds, sc_t.squeeze(0), lse_col=lse_col)
        res["aux_maps"] = aux
    return res


# =============================================================================
# 2. P1-K5b: `HyenaND3D` Fused `dwconv1d_t + inner_gate` (`short_conv_mode="separable"`)
# =============================================================================
@triton.jit
def _hyena_fused_dw1d_qk_gate_fwd_kernel(
    qs_ptr, ks_ptr,                 # [B, T, S, C] contiguous
    w_t_ptr,                        # [3, 3, C] contiguous (0..2=wq, 3..5=wk)
    in_norm_w_ptr,                  # [C]
    z_bhl_ptr,                      # [B, C, T*S] contiguous
    inv_ql2_ptr, rstd_ptr,          # [B, T, S] FP32
    T, S, C,
    T_SHIFT: tl.constexpr,          # 1 for bidir, 2 for causal
    eps: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Zero-atomic 1-launch fused `dwconv1d_t(Q, K) + inner_gate + BLH->BHL` (`-256 MiB` saved!)."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_bt = tl.program_id(1).to(tl.int64)

    T64 = tl.full((), T, tl.int64)
    S64 = tl.full((), S, tl.int64)
    C64 = tl.full((), C, tl.int64)
    N64 = T64 * S64
    SC64 = S64 * C64
    C_f32 = tl.full((), C, tl.float32)

    b = pid_bt // T64
    t = pid_bt % T64

    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    s_mask = s_offs < S64
    s_c_off = s_offs[:, None] * C64
    bhl_base = b * (C64 * N64)
    ts_offs = t * S64 + s_offs

    t0 = t - T_SHIFT
    t1 = t + 1 - T_SHIFT
    t2 = t + 2 - T_SHIFT
    ok0 = (t0 >= 0) & (t0 < T64)
    ok1 = (t1 >= 0) & (t1 < T64)
    ok2 = (t2 >= 0) & (t2 < T64)
    r0 = (b * T64 + tl.maximum(tl.minimum(t0, T64 - 1), 0)) * SC64
    r1 = (b * T64 + tl.maximum(tl.minimum(t1, T64 - 1), 0)) * SC64
    r2 = (b * T64 + tl.maximum(tl.minimum(t2, T64 - 1), 0)) * SC64

    # Pass 1: accumulate q_sq & qk_sq in registers AND stage u_raw into L2-hot z_bhl!
    q_sq = tl.zeros((BLOCK_S,), dtype=tl.float32)
    qk_sq = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        m = s_mask[:, None] & c_mask[None, :]
        sc = s_c_off + c_offs[None, :]

        q = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        k = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        if ok0:
            wq0 = tl.load(w_t_ptr + 0 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            wk0 = tl.load(w_t_ptr + 3 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            q += tl.load(qs_ptr + r0 + sc, mask=m, other=0.0).to(tl.float32) * wq0[None, :]
            k += tl.load(ks_ptr + r0 + sc, mask=m, other=0.0).to(tl.float32) * wk0[None, :]
        if ok1:
            wq1 = tl.load(w_t_ptr + 1 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            wk1 = tl.load(w_t_ptr + 4 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            q += tl.load(qs_ptr + r1 + sc, mask=m, other=0.0).to(tl.float32) * wq1[None, :]
            k += tl.load(ks_ptr + r1 + sc, mask=m, other=0.0).to(tl.float32) * wk1[None, :]
        if ok2:
            wq2 = tl.load(w_t_ptr + 2 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            wk2 = tl.load(w_t_ptr + 5 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            q += tl.load(qs_ptr + r2 + sc, mask=m, other=0.0).to(tl.float32) * wq2[None, :]
            k += tl.load(ks_ptr + r2 + sc, mask=m, other=0.0).to(tl.float32) * wk2[None, :]

        u = q * (k * tl.sigmoid(k))
        q_sq += tl.sum(tl.where(m, q * q, 0.0), axis=1)
        qk_sq += tl.sum(tl.where(m, u * u, 0.0), axis=1)
        tl.store(
            z_bhl_ptr + bhl_base + c_offs[:, None] * N64 + ts_offs[None, :],
            tl.trans(u),
            mask=c_mask[:, None] & s_mask[None, :],
        )

    inv_ql2 = 1.0 / tl.maximum(tl.sqrt(q_sq), 1e-12)
    rstd = tl.math.rsqrt((qk_sq * inv_ql2 * inv_ql2) / C_f32 + eps)
    combined = inv_ql2 * rstd
    bt_s = pid_bt * S64 + s_offs
    tl.store(inv_ql2_ptr + bt_s, inv_ql2, mask=s_mask)
    tl.store(rstd_ptr + bt_s, rstd, mask=s_mask)

    # Pass 2: pure in-place L2-hot scale on z_bhl (ZERO qs/ks reload, ZERO SiLU, ZERO transpose!)
    for c0 in range(0, C, BLOCK_C):
        c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        m_cn = c_mask[:, None] & s_mask[None, :]
        z_off = bhl_base + c_offs[:, None] * N64 + ts_offs[None, :]
        u_cn = tl.load(z_bhl_ptr + z_off, mask=m_cn, other=0.0).to(tl.float32)
        wn = tl.load(in_norm_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        z_cn = u_cn * (wn[:, None] * combined[None, :])
        tl.store(z_bhl_ptr + z_off, z_cn, mask=m_cn)


@triton.jit
def _hyena_dw1d_v_fwd_kernel(
    vs_ptr,                         # [B, T, S, C]
    wv_ptr,                         # [3, C]
    v_out_ptr,                      # [B, T, S, C]
    T, S, C,
    T_SHIFT: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """1-pass coalesced `dwconv1d_t` for V only."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bt = tl.program_id(2).to(tl.int64)

    T64 = tl.full((), T, tl.int64)
    S64 = tl.full((), S, tl.int64)
    C64 = tl.full((), C, tl.int64)
    SC64 = S64 * C64
    b = pid_bt // T64
    t = pid_bt % T64

    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    sm = s_offs < S64
    cm = c_offs < C64
    m = sm[:, None] & cm[None, :]
    sc = s_offs[:, None] * C64 + c_offs[None, :]

    acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    for kt in tl.static_range(3):
        in_t = t + (kt - T_SHIFT)
        if (in_t >= 0) & (in_t < T64):
            wk = tl.load(wv_ptr + kt * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            xv = tl.load(vs_ptr + (b * T64 + in_t) * SC64 + sc, mask=m, other=0.0).to(tl.float32)
            acc += xv * wk[None, :]
    tl.store(v_out_ptr + pid_bt * SC64 + sc, acc, mask=m)


@triton.jit
def _hyena_fused_dw1d_qk_gate_bwd_kernel(
    qs_ptr, ks_ptr,                 # [B, T, S, C] contiguous
    w_t_ptr,                        # [3, 3, C] contiguous
    in_norm_w_ptr,                  # [C]
    dz_bhl_ptr,                     # [B, C, T*S] contiguous
    inv_ql2_ptr, rstd_ptr,          # [B, T, S] FP32
    dq_out_ptr, dk_out_ptr,         # [B, T, S, C] contiguous (Pass 1 stages q,k; Pass 2 overwrites dq,dk!)
    dw_norm_part_ptr,               # [n_progs, C] FP32
    T, S, C, n_s_progs,
    T_SHIFT: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Zero-atomic 1x-qs/ks-read fused inner-gate bwd (in-place L2-hot `q,k -> dq,dk` staging!)."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_bt = tl.program_id(1).to(tl.int64)
    prog_id = pid_bt * tl.full((), n_s_progs, tl.int64) + pid_s

    T64 = tl.full((), T, tl.int64)
    S64 = tl.full((), S, tl.int64)
    C64 = tl.full((), C, tl.int64)
    N64 = T64 * S64
    SC64 = S64 * C64
    C_f32 = tl.full((), C, tl.float32)

    b = pid_bt // T64
    t = pid_bt % T64

    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    s_mask = s_offs < S64
    s_c_off = s_offs[:, None] * C64
    bhl_base = b * (C64 * N64)
    ts_offs = t * S64 + s_offs
    bt_s = pid_bt * S64 + s_offs
    out_row = pid_bt * SC64

    inv_ql2 = tl.load(inv_ql2_ptr + bt_s, mask=s_mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + bt_s, mask=s_mask, other=0.0).to(tl.float32)
    combined = inv_ql2 * rstd

    t0 = t - T_SHIFT
    t1 = t + 1 - T_SHIFT
    t2 = t + 2 - T_SHIFT
    ok0 = (t0 >= 0) & (t0 < T64)
    ok1 = (t1 >= 0) & (t1 < T64)
    ok2 = (t2 >= 0) & (t2 < T64)
    r0 = (b * T64 + tl.maximum(tl.minimum(t0, T64 - 1), 0)) * SC64
    r1 = (b * T64 + tl.maximum(tl.minimum(t1, T64 - 1), 0)) * SC64
    r2 = (b * T64 + tl.maximum(tl.minimum(t2, T64 - 1), 0)) * SC64

    # Pass 1: compute q,k once -> stage in dq_out_ptr/dk_out_ptr (L2-hot!) + c_rms + dw_norm_part
    c_rms = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        m = s_mask[:, None] & c_mask[None, :]
        sc = s_c_off + c_offs[None, :]

        q = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        k = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        if ok0:
            wq0 = tl.load(w_t_ptr + 0 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            wk0 = tl.load(w_t_ptr + 3 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            q += tl.load(qs_ptr + r0 + sc, mask=m, other=0.0).to(tl.float32) * wq0[None, :]
            k += tl.load(ks_ptr + r0 + sc, mask=m, other=0.0).to(tl.float32) * wk0[None, :]
        if ok1:
            wq1 = tl.load(w_t_ptr + 1 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            wk1 = tl.load(w_t_ptr + 4 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            q += tl.load(qs_ptr + r1 + sc, mask=m, other=0.0).to(tl.float32) * wq1[None, :]
            k += tl.load(ks_ptr + r1 + sc, mask=m, other=0.0).to(tl.float32) * wk1[None, :]
        if ok2:
            wq2 = tl.load(w_t_ptr + 2 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            wk2 = tl.load(w_t_ptr + 5 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            q += tl.load(qs_ptr + r2 + sc, mask=m, other=0.0).to(tl.float32) * wq2[None, :]
            k += tl.load(ks_ptr + r2 + sc, mask=m, other=0.0).to(tl.float32) * wk2[None, :]

        tl.store(dq_out_ptr + out_row + sc, q, mask=m)
        tl.store(dk_out_ptr + out_row + sc, k, mask=m)

        dz = tl.trans(
            tl.load(dz_bhl_ptr + bhl_base + c_offs[:, None] * N64 + ts_offs[None, :], mask=c_mask[:, None] & s_mask[None, :], other=0.0).to(tl.float32)
        )
        wn = tl.load(in_norm_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        u_hat = (q * (k * tl.sigmoid(k))) * combined[:, None]
        dw_c = tl.sum(tl.where(m, dz * u_hat, 0.0), axis=0)
        tl.store(dw_norm_part_ptr + prog_id * C64 + c_offs, dw_c, mask=c_mask)
        c_rms += tl.sum(tl.where(m, (dz * wn[None, :]) * u_hat, 0.0), axis=1)

    c_rms = c_rms / C_f32
    dot_q = c_rms * (C_f32 * eps) * (rstd * rstd)

    # Pass 2: read staged L2-hot q,k -> overwrite dq,dk IN PLACE (zero qs/ks reloads!)
    for c0 in range(0, C, BLOCK_C):
        c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C64
        m = s_mask[:, None] & c_mask[None, :]
        sc = s_c_off + c_offs[None, :]

        q = tl.load(dq_out_ptr + out_row + sc, mask=m, other=0.0).to(tl.float32)
        k = tl.load(dk_out_ptr + out_row + sc, mask=m, other=0.0).to(tl.float32)
        dz = tl.trans(
            tl.load(dz_bhl_ptr + bhl_base + c_offs[:, None] * N64 + ts_offs[None, :], mask=c_mask[:, None] & s_mask[None, :], other=0.0).to(tl.float32)
        )
        wn = tl.load(in_norm_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(k)
        sk = k * sig
        q_hat = q * inv_ql2[:, None]
        u_hat = q_hat * sk * rstd[:, None]
        du = (dz * wn[None, :] - u_hat * c_rms[:, None]) * rstd[:, None]
        dq = (du * sk - q_hat * dot_q[:, None]) * inv_ql2[:, None]
        dk = du * q_hat * (sig * (1.0 + k * (1.0 - sig)))

        tl.store(dq_out_ptr + out_row + sc, dq, mask=m)
        tl.store(dk_out_ptr + out_row + sc, dk, mask=m)


@triton.jit
def _hyena_dw1d_v_bwd_fused_kernel(
    vs_ptr, dv_ptr,                 # [B, T, S, C]
    wv_ptr,                         # [3, C]
    dvs_ptr,                        # [B, T, S, C]
    dwv_part_ptr,                   # [B*T, 3, C] FP32
    T, S, C,
    T_SHIFT: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused 1-launch zero-atomic `dx + dw` backward for a single Q/K/V stream (reuses `dy[t]` in regs!)."""
    pid_c = tl.program_id(0).to(tl.int64)
    pid_bt = tl.program_id(1).to(tl.int64)

    T64 = tl.full((), T, tl.int64)
    S64 = tl.full((), S, tl.int64)
    C64 = tl.full((), C, tl.int64)
    SC64 = S64 * C64
    b = pid_bt // T64
    t = pid_bt % T64

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    cm = c_offs < C64
    wv0 = tl.load(wv_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
    wv1 = tl.load(wv_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
    wv2 = tl.load(wv_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

    dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    in0 = t - T_SHIFT
    in1 = t + 1 - T_SHIFT
    in2 = t + 2 - T_SHIFT
    ok_in0 = (in0 >= 0) & (in0 < T64)
    ok_in1 = (in1 >= 0) & (in1 < T64)
    ok_in2 = (in2 >= 0) & (in2 < T64)
    rin0 = (b * T64 + tl.maximum(tl.minimum(in0, T64 - 1), 0)) * SC64
    rin1 = (b * T64 + tl.maximum(tl.minimum(in1, T64 - 1), 0)) * SC64
    rin2 = (b * T64 + tl.maximum(tl.minimum(in2, T64 - 1), 0)) * SC64

    r_cur = pid_bt * SC64
    ok_tp1 = (t + 1) < T64
    r_tp1 = (b * T64 + tl.minimum(t + 1, T64 - 1)) * SC64
    ok_tm1 = (t - 1) >= 0
    r_tm1 = (b * T64 + tl.maximum(t - 1, 0)) * SC64
    ok_tp2 = (t + 2) < T64
    r_tp2 = (b * T64 + tl.minimum(t + 2, T64 - 1)) * SC64

    for s0 in range(0, S, BLOCK_S):
        s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
        m = (s_offs < S64)[:, None] & cm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        dv_cur = tl.load(dv_ptr + r_cur + sc, mask=m, other=0.0).to(tl.float32)
        if ok_in0:
            dw0 += tl.sum(tl.where(m, tl.load(vs_ptr + rin0 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
        if ok_in1:
            dw1 += tl.sum(tl.where(m, tl.load(vs_ptr + rin1 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
        if ok_in2:
            dw2 += tl.sum(tl.where(m, tl.load(vs_ptr + rin2 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)

        if T_SHIFT == 1:
            acc = dv_cur * wv1[None, :]
            if ok_tp1:
                acc += tl.load(dv_ptr + r_tp1 + sc, mask=m, other=0.0).to(tl.float32) * wv0[None, :]
            if ok_tm1:
                acc += tl.load(dv_ptr + r_tm1 + sc, mask=m, other=0.0).to(tl.float32) * wv2[None, :]
        else:
            acc = dv_cur * wv2[None, :]
            if ok_tp1:
                acc += tl.load(dv_ptr + r_tp1 + sc, mask=m, other=0.0).to(tl.float32) * wv1[None, :]
            if ok_tp2:
                acc += tl.load(dv_ptr + r_tp2 + sc, mask=m, other=0.0).to(tl.float32) * wv0[None, :]
        tl.store(dvs_ptr + r_cur + sc, acc, mask=m)

    dw_base = pid_bt * (3 * C64)
    tl.store(dwv_part_ptr + dw_base + 0 * C64 + c_offs, dw0, mask=cm)
    tl.store(dwv_part_ptr + dw_base + 1 * C64 + c_offs, dw1, mask=cm)
    tl.store(dwv_part_ptr + dw_base + 2 * C64 + c_offs, dw2, mask=cm)


def _hyena_fused_dw1d_gate_fwd_impl(
    qs: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
    w_t: torch.Tensor, in_norm_w: torch.Tensor,
    eps: float, causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, W, C = qs.shape
    S = H * W
    t_shift = 2 if causal_temporal else 1
    out_dtype = torch.get_autocast_dtype("cuda") if (qs.is_cuda and torch.is_autocast_enabled("cuda")) else qs.dtype
    qsc = qs.contiguous()
    ksc = ks.contiguous()
    vsc = vs.contiguous()
    w_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()

    z = torch.empty((B, C, T, H, W), device=qsc.device, dtype=out_dtype)
    v = torch.empty((B, T, H, W, C), device=qsc.device, dtype=out_dtype)
    inv_ql2 = torch.empty((B, T, S), device=qsc.device, dtype=torch.float32)
    rstd = torch.empty((B, T, S), device=qsc.device, dtype=torch.float32)

    BLOCK_S, BLOCK_C = 64, 64
    _hyena_fused_dw1d_qk_gate_fwd_kernel[(triton.cdiv(S, BLOCK_S), B * T)](
        qsc.view(B, T, S, C), ksc.view(B, T, S, C), w_3_3_c, inwc,
        z.view(B, C, T * S), inv_ql2, rstd,
        T, S, C, T_SHIFT=t_shift, eps=eps, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
    )
    _hyena_dw1d_v_fwd_kernel[(triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_C), B * T)](
        vsc.view(B, T, S, C), w_3_3_c[2], v.view(B, T, S, C),
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return z, v, inv_ql2, rstd


def _hyena_fused_dw1d_gate_bwd_impl(
    qs: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
    w_t: torch.Tensor, in_norm_w: torch.Tensor,
    dz_bhl: torch.Tensor, dv_blh: torch.Tensor,
    inv_ql2: torch.Tensor, rstd: torch.Tensor,
    eps: float, causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, W, C = qs.shape
    S = H * W
    t_shift = 2 if causal_temporal else 1
    qsc = qs.contiguous()
    ksc = ks.contiguous()
    vsc = vs.contiguous()
    w_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()
    dzc = dz_bhl.contiguous()
    dvc = dv_blh.contiguous()

    BLOCK_S, BLOCK_C = 64, 64
    n_s_progs = triton.cdiv(S, BLOCK_S)
    n_progs = B * T * n_s_progs

    # Kernel 1: 1x-qs/ks-read fused inner-gate bwd (in-place q,k -> dq,dk staging!)
    dq_tmp = torch.empty_like(qsc)
    dk_tmp = torch.empty_like(ksc)
    dw_norm_part = torch.empty((n_progs, C), device=qsc.device, dtype=torch.float32)
    _hyena_fused_dw1d_qk_gate_bwd_kernel[(n_s_progs, B * T)](
        qsc.view(B, T, S, C), ksc.view(B, T, S, C), w_3_3_c, inwc,
        dzc.view(B, C, T * S), inv_ql2, rstd,
        dq_tmp.view(B, T, S, C), dk_tmp.view(B, T, S, C), dw_norm_part,
        T, S, C, n_s_progs, T_SHIFT=t_shift, eps=eps, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
    )

    # Kernels 2-4: fused zero-atomic dx + dw backward for Q, K, V (freeing transient dq_tmp/dk_tmp!)
    grid_dw = (triton.cdiv(C, BLOCK_C), B * T)
    dw_part = torch.empty((3, B * T, 3, C), device=qsc.device, dtype=torch.float32)
    dqs = torch.empty_like(qsc)
    _hyena_dw1d_v_bwd_fused_kernel[grid_dw](
        qsc.view(B, T, S, C), dq_tmp.view(B, T, S, C), w_3_3_c[0],
        dqs.view(B, T, S, C), dw_part[0],
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
    )
    del dq_tmp

    dks = torch.empty_like(ksc)
    _hyena_dw1d_v_bwd_fused_kernel[grid_dw](
        ksc.view(B, T, S, C), dk_tmp.view(B, T, S, C), w_3_3_c[1],
        dks.view(B, T, S, C), dw_part[1],
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
    )
    del dk_tmp

    dvs = torch.empty_like(vsc)
    _hyena_dw1d_v_bwd_fused_kernel[grid_dw](
        vsc.view(B, T, S, C), dvc.view(B, T, S, C), w_3_3_c[2],
        dvs.view(B, T, S, C), dw_part[2],
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
    )

    dw_norm = dw_norm_part.sum(dim=0).to(dtype=in_norm_w.dtype)
    dw_3_3_c = dw_part.sum(dim=1)
    dw_t = dw_3_3_c.transpose(1, 2).contiguous().view_as(w_t).to(dtype=w_t.dtype)
    return dqs, dks, dvs, dw_t, dw_norm


class _HyenaFusedDW1DGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, qs, ks, vs, w_t, in_norm_w, eps: float, causal_temporal: bool):
        z, v, inv_ql2, rstd = _hyena_fused_dw1d_gate_fwd_impl(qs, ks, vs, w_t, in_norm_w, eps, causal_temporal)
        ctx.save_for_backward(qs, ks, vs, w_t, in_norm_w, inv_ql2, rstd)
        ctx.meta = (float(eps), bool(causal_temporal))
        return z, v

    @staticmethod
    def backward(ctx: Any, dz_bhl, dv_blh):
        qs, ks, vs, w_t, in_norm_w, inv_ql2, rstd = ctx.saved_tensors
        eps, causal_temporal = ctx.meta
        dz_arg = dz_bhl if dz_bhl is not None else torch.zeros((qs.shape[0], qs.shape[4], qs.shape[1], qs.shape[2], qs.shape[3]), device=qs.device, dtype=qs.dtype)
        dv_arg = dv_blh if dv_blh is not None else torch.zeros_like(vs)
        dqs, dks, dvs, dw_t, d_inw = _hyena_fused_dw1d_gate_bwd_impl(
            qs, ks, vs, w_t, in_norm_w, dz_arg, dv_arg, inv_ql2, rstd, eps, causal_temporal
        )
        return dqs, dks, dvs, dw_t, d_inw, None, None


@torch.library.custom_op("gb300_corr::hyena_fused_dw1d_gate_fwd", mutates_args=())
def _hyena_fused_dw1d_gate_fwd_op(
    qs: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
    w_t: torch.Tensor, in_norm_w: torch.Tensor,
    eps: float, causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _hyena_fused_dw1d_gate_fwd_impl(qs, ks, vs, w_t, in_norm_w, eps, causal_temporal)


@_hyena_fused_dw1d_gate_fwd_op.register_fake
def _hyena_fused_dw1d_gate_fwd_fake(qs, ks, vs, w_t, in_norm_w, eps, causal_temporal):
    B, T, H, W, C = qs.shape
    dt = torch.get_autocast_dtype("cuda") if (qs.is_cuda and torch.is_autocast_enabled("cuda")) else qs.dtype
    return (
        torch.empty((B, C, T, H, W), device=qs.device, dtype=dt),
        torch.empty((B, T, H, W, C), device=qs.device, dtype=dt),
        torch.empty((B, T, H * W), device=qs.device, dtype=torch.float32),
        torch.empty((B, T, H * W), device=qs.device, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_corr::hyena_fused_dw1d_gate_bwd", mutates_args=())
def _hyena_fused_dw1d_gate_bwd_op(
    qs: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
    w_t: torch.Tensor, in_norm_w: torch.Tensor,
    dz_bhl: torch.Tensor, dv_blh: torch.Tensor,
    inv_ql2: torch.Tensor, rstd: torch.Tensor,
    eps: float, causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _hyena_fused_dw1d_gate_bwd_impl(
        qs, ks, vs, w_t, in_norm_w, dz_bhl, dv_blh, inv_ql2, rstd, eps, causal_temporal
    )


@_hyena_fused_dw1d_gate_bwd_op.register_fake
def _hyena_fused_dw1d_gate_bwd_fake(qs, ks, vs, w_t, in_norm_w, dz_bhl, dv_blh, inv_ql2, rstd, eps, causal_temporal):
    return (
        torch.empty_like(qs),
        torch.empty_like(ks),
        torch.empty_like(vs),
        torch.empty_like(w_t),
        torch.empty_like(in_norm_w),
    )


def _hyena_fused_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    qs, ks, vs, w_t, in_norm_w, eps, causal_temporal = inputs
    _z, _v, inv_ql2, rstd = output
    ctx.save_for_backward(qs, ks, vs, w_t, in_norm_w, inv_ql2, rstd)
    ctx.meta = (float(eps), bool(causal_temporal))


def _hyena_fused_bwd(ctx: Any, dz_bhl, dv_blh, _dinv, _drstd):
    qs, ks, vs, w_t, in_norm_w, inv_ql2, rstd = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dz_arg = dz_bhl if dz_bhl is not None else torch.zeros((qs.shape[0], qs.shape[4], qs.shape[1], qs.shape[2], qs.shape[3]), device=qs.device, dtype=qs.dtype)
    dv_arg = dv_blh if dv_blh is not None else torch.zeros_like(vs)
    dqs, dks, dvs, dw_t, d_inw = _hyena_fused_dw1d_gate_bwd_op(
        qs, ks, vs, w_t, in_norm_w, dz_arg, dv_arg, inv_ql2, rstd, eps, causal_temporal
    )
    return dqs, dks, dvs, dw_t, d_inw, None, None


_hyena_fused_dw1d_gate_fwd_op.register_autograd(_hyena_fused_bwd, setup_context=_hyena_fused_setup_ctx)


def hyena_fused_dw1d_t_inner_gate(
    qs: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `dwconv1d_t + inner_gate`: `(qs, ks, vs) -> (z_bhl, v_blh)` with zero `q, k` HBM."""
    out_dtype = torch.get_autocast_dtype("cuda") if (qs.is_cuda and torch.is_autocast_enabled("cuda")) else qs.dtype
    qs_in = qs.to(dtype=out_dtype)
    ks_in = ks.to(dtype=out_dtype)
    vs_in = vs.to(dtype=out_dtype)
    if torch.compiler.is_compiling():
        z, v, _, _ = _hyena_fused_dw1d_gate_fwd_op(qs_in, ks_in, vs_in, w_t, in_norm_w, float(eps), bool(causal_temporal))
        return z, v
    return _HyenaFusedDW1DGateFn.apply(qs_in, ks_in, vs_in, w_t, in_norm_w, float(eps), bool(causal_temporal))


# =============================================================================
# bb0530a (Gen 10A/10B) drift guard shared by ALL lab `HyenaND3D` shims
# (`corr_hyena_fast`, `hyena_loss_wave3`, `hyena_q3_wave7`, `hyena_640_gridz_and_fft_wave10`).
# Upstream `HyenaND3D._forward_from_qkv` now natively owns: Q3 pre/post-FFT seams, fused dw1d_t+gate, fused
# SIREN3+Gauss mask (SFU sin, FP32-train exact gate via `z_dtype`), fused post-FFT MXFP8 `wo`, `wo_fn`/`is_flat`,
# Wave-10 640^2 RFFT-Toeplitz + `toep_w10` eval cache, and gridZ>65,535 3D chunking. Every lab post-QKV shim
# mirrors only a strict subset (none take `wo_fn`/`is_flat`; none use the fused SIREN3 / MXFP8-wo paths), so on
# such upstreams the patchers DELEGATE: install nothing, strip stale lab overrides, keep flags/counts.
# =============================================================================
_HYENA_LAB_SHIM_MODULES: frozenset[str] = frozenset({
    __name__,
    "gb300_speedup_lab.loss_corr.hyena_loss_wave3",
    "gb300_speedup_lab.loss_corr.hyena_q3_wave7",
    "gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10",
})
_HYENA_PATCHED_METHODS: tuple[str, ...] = ("forward", "_forward_from_qkv", "_run_fftconv2d_eval_cached")


def hyena_upstream_native_gen10() -> bool:
    """True when upstream `HyenaND3D` natively subsumes every lab Hyena shim (bb0530a Gen 10+)."""
    import inspect

    from second_opt.vos import hyena_nd as _hnd

    need = (
        "_hyena640_fftconv2d_fwd_op",
        "_hyena640_fftconv2d_eval_cached_op",
        "hyena_q3_pre_fft",
        "hyena_q3_post_fft",
        "hyena_fused_dw1d_t_inner_gate",
        "_HYENA_WAVE10_ENABLED",
    )
    if not all(hasattr(_hnd, n) for n in need):
        return False
    try:
        pq = inspect.signature(_hnd.HyenaND3D._forward_from_qkv).parameters
        pm = inspect.signature(_hnd.HyenaND3D._can_use_fused_siren3_mask).parameters
    except (AttributeError, TypeError, ValueError):
        return False
    return all(k in pq for k in ("is_flat", "conditioning", "prompt_mask", "z_fg", "wo_fn")) and ("z_dtype" in pm)


def restore_upstream_hyena_methods(mod: nn.Module) -> int:
    """Drop instance-level overrides installed by OUR lab Hyena shims (or class-identical rebinds) only."""
    restored = 0
    for attr in _HYENA_PATCHED_METHODS:
        bound = mod.__dict__.get(attr)
        if bound is None:
            continue
        fn = getattr(bound, "__func__", bound)
        if fn is getattr(type(mod), attr, None) or getattr(fn, "__module__", None) in _HYENA_LAB_SHIM_MODULES:
            del mod.__dict__[attr]
            restored += 1
    return restored


def hyena_post_qkv_needs_upstream(
    mixer: HyenaND3D, *, is_flat: bool, wo_fn: Any, conditioning: torch.Tensor | None = None
) -> bool:
    """Legacy (pre-Gen-10) lab post-QKV paths do not implement these -> run the upstream class method."""
    del conditioning
    return bool(is_flat) or (wo_fn is not None) or (getattr(mixer, "film_mode", "none") == "external")


def hyena_delegate_upstream_post_qkv(
    mixer: HyenaND3D,
    x_5d: torch.Tensor | None,
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    is_flat: bool = False,
    conditioning: torch.Tensor | None = None,
    prompt_mask: torch.Tensor | None = None,
    z_fg: torch.Tensor | None = None,
    wo_fn: Any = None,
) -> torch.Tensor:
    """Run the pristine upstream CLASS `_forward_from_qkv` (never the patched instance attr -> no recursion).

    `is_flat` / `wo_fn` are only forwarded when set, so an older upstream lacking them fails closed (TypeError)
    instead of silently dropping the fused out-projection.
    """
    kw: dict[str, Any] = {"conditioning": conditioning, "prompt_mask": prompt_mask, "z_fg": z_fg}
    if is_flat:
        kw["is_flat"] = True
    if wo_fn is not None:
        kw["wo_fn"] = wo_fn
    return type(mixer)._forward_from_qkv(mixer, x_5d, q_proj, k_proj, v_proj, **kw)


def _hyena_fast_post_qkv(
    mixer: HyenaND3D,
    h_5d: torch.Tensor | None,
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    is_flat: bool = False,
    prompt_mask: torch.Tensor | None = None,
    conditioning: torch.Tensor | None = None,
    z_fg: torch.Tensor | None = None,
    wo_fn: Any = None,
) -> torch.Tensor:
    """Post-QKV path of `HyenaND3D` fusing `dwconv1d_t + inner_gate` (stacks with `fp8_trunk`!)."""
    if hyena_post_qkv_needs_upstream(mixer, is_flat=is_flat, wo_fn=wo_fn):
        return hyena_delegate_upstream_post_qkv(
            mixer, h_5d, q_proj, k_proj, v_proj, is_flat=is_flat,
            conditioning=conditioning, prompt_mask=prompt_mask, z_fg=z_fg, wo_fn=wo_fn,
        )
    B, T, H, W, C = q_proj.shape
    use_triton = mixer._use_triton(q_proj)
    if mixer.film_mode == "none":
        cond = None
    else:
        assert h_5d is not None
        cond = mixer._resolve_conditioning(h_5d, conditioning, prompt_mask, z_fg)

    if use_triton:
        if mixer.short_conv_mode == "separable":
            assert mixer.short_conv is not None and mixer.short_conv_t is not None
            qs, ks, vs = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, mixer.short_conv.weight)
            z, v = hyena_fused_dw1d_t_inner_gate(
                qs, ks, vs, mixer.short_conv_t.weight, mixer.in_norm_w, mixer.rms_norm_eps, mixer.causal_temporal
            )
        elif mixer.short_conv_mode == "3d":
            assert mixer.short_conv is not None
            q, k, v = _hyena_dwconv3d_qkv_fwd_op(q_proj, k_proj, v_proj, mixer.short_conv.weight, mixer.causal_temporal)
            z, _, _ = _hyena_inner_gate_fwd_op(q, k, mixer.in_norm_w, mixer.rms_norm_eps)
        elif mixer.short_conv_mode == "spatial_2d":
            assert mixer.short_conv is not None
            q, k, v = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, mixer.short_conv.weight)
            z, _, _ = _hyena_inner_gate_fwd_op(q, k, mixer.in_norm_w, mixer.rms_norm_eps)
        else:
            q, k, v = q_proj, k_proj, v_proj
            z, _, _ = _hyena_inner_gate_fwd_op(q, k, mixer.in_norm_w, mixer.rms_norm_eps)
    else:
        if mixer.short_conv_mode == "none":
            q = q_proj.movedim(-1, 1).contiguous()
            k = k_proj.movedim(-1, 1).contiguous()
            v = v_proj.movedim(-1, 1).contiguous()
            qkv_dtype = q.dtype
        else:
            assert mixer.short_conv is not None
            qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1).movedim(-1, 1).contiguous()
            if mixer.short_conv_mode == "3d":
                if mixer.causal_temporal:
                    qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
                qkv = mixer.short_conv(qkv)
            elif mixer.short_conv_mode == "spatial_2d":
                qkv = mixer.short_conv(qkv)
            else:
                assert mixer.short_conv_t is not None
                qkv = mixer.short_conv(qkv)
                if mixer.causal_temporal:
                    qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
                qkv = mixer.short_conv_t(qkv)
            q, k, v = qkv.chunk(3, dim=1)
            qkv_dtype = qkv.dtype
        q_hat = F.normalize(q.float(), p=2.0, dim=1, eps=1e-12)
        z = mixer._rmsnorm_cf_pytorch(q_hat * F.silu(k.float()), mixer.in_norm_w, mixer.rms_norm_eps).to(qkv_dtype)

    # Downstream long conv + outer gate (identical to `hyena_nd.py:5237-5330`)
    if mixer.spatial_temporal_mode != "3d":
        assert mixer.temporal_kernel is not None
        kern_blh, coords = mixer.kernel_gen((1, H, W), conditioning=cond, use_triton=use_triton)
        kern_hw = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2)
        kern_t = mixer.temporal_kernel(T, conditioning=cond, causal=mixer.causal_temporal, out_dtype=z.dtype)
        if use_triton:
            h_hw = _hyena_fftconv2d_v1_fwd_op(z, kern_hw, mixer.shortcut, H - 1, W - 1, mixer.save_fft_cache)
        else:
            k_exp = kern_hw if mixer.kernel_group_size == 1 else kern_hw.repeat_interleave(mixer.kernel_group_size, dim=1)
            fft_hw = (2 * H, 2 * W)
            fx = torch.fft.rfft2(z.float(), s=fft_hw, dim=(3, 4))
            fk = torch.fft.rfft2(k_exp.float(), s=fft_hw, dim=(2, 3)).unsqueeze(2)
            h_full = torch.fft.irfft2(fx * fk, s=fft_hw, dim=(3, 4))
            h_hw = (
                h_full[:, :, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
                + mixer.shortcut.float().view(1, C, 1, 1, 1) * z.float()
            ).to(z.dtype)
        if use_triton and T <= 32:
            h_tot = _hyena_conv1d_t_v1_fwd_op(h_hw, kern_t, mixer.temporal_kernel.shortcut_t, mixer.causal_temporal)
        else:
            h_tot = mixer._conv1d_t_pytorch(h_hw, kern_t, mixer.temporal_kernel.shortcut_t, mixer.causal_temporal, mixer.kernel_group_size)
        if use_triton:
            y_blh, _ = _hyena_outer_gate_fwd_op(h_tot, h_tot, v, mixer.shortcut, mixer.out_norm_w, mixer.rms_norm_eps, False)
        else:
            y_cf = mixer._rmsnorm_cf_pytorch(torch.sigmoid(v.float()) * h_tot.float(), mixer.out_norm_w, mixer.rms_norm_eps).to(z.dtype)
            y_blh = y_cf.movedim(1, -1).contiguous()
    else:
        kern_blh, coords = mixer.kernel_gen((T, H, W), conditioning=cond, use_triton=use_triton)
        kern_bhl = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton)
        if mixer.causal_temporal:
            kern_bhl = kern_bhl[:, :, T - 1 :, :, :].contiguous()
            crop_t, crop_h, crop_w = 0, H - 1, W - 1
        else:
            crop_t, crop_h, crop_w = T - 1, H - 1, W - 1
        if use_triton and (2 * T) <= 64:
            chunk = mixer.fft_chunk_size
            if chunk == 0:
                if kern_bhl.shape[0] == B and B > 1 and (B * C * T * H * W) >= 8_000_000:
                    chunk = -1
                elif (H >= 128 or W >= 128) and C > 128 and mixer.kernel_group_size == 1:
                    chunk = 128
            h_conv = _hyena_fftconv3d_fwd_op(z, kern_bhl, crop_t, crop_h, crop_w, chunk, mixer.save_fft_cache)
        else:
            k_exp = kern_bhl if mixer.kernel_group_size == 1 else kern_bhl.repeat_interleave(mixer.kernel_group_size, dim=1)
            fft_shape = (2 * T, 2 * H, 2 * W)
            fx = torch.fft.rfftn(z.float(), s=fft_shape, dim=(2, 3, 4))
            fk = torch.fft.rfftn(k_exp.float(), s=fft_shape, dim=(2, 3, 4))
            h_full = torch.fft.irfftn(fx * fk, s=fft_shape, dim=(2, 3, 4))
            h_conv = h_full[:, :, crop_t : crop_t + T, crop_h : crop_h + H, crop_w : crop_w + W].to(z.dtype)
        if use_triton:
            y_blh, _ = _hyena_outer_gate_fwd_op(h_conv, z, v, mixer.shortcut, mixer.out_norm_w, mixer.rms_norm_eps, True)
        else:
            h_tot = h_conv + mixer.shortcut.to(z.dtype).view(1, C, 1, 1, 1) * z
            y_cf = mixer._rmsnorm_cf_pytorch(torch.sigmoid(v.float()) * h_tot.float(), mixer.out_norm_w, mixer.rms_norm_eps).to(z.dtype)
            y_blh = y_cf.movedim(1, -1).contiguous()

    return mixer.wo(y_blh) if mixer.wo is not None else y_blh


def _hyena_fast_forward(
    self: HyenaND3D,
    x: torch.Tensor,
    *,
    grid_thw: tuple[int, int, int] | None = None,
    conditioning: torch.Tensor | None = None,
    prompt_mask: torch.Tensor | None = None,
    z_fg: torch.Tensor | None = None,
) -> torch.Tensor:
    if self.short_conv_mode != "separable":
        return HyenaND3D.forward(
            self, x, grid_thw=grid_thw, conditioning=conditioning, prompt_mask=prompt_mask, z_fg=z_fg,
        )
    is_flat = x.ndim == 3
    if is_flat:
        if grid_thw is None:
            raise ValueError("grid_thw=(T, H, W) is required when passing flattened [B, L, C] input")
        B, L, C_in = x.shape
        T, H, W = grid_thw
        if L != T * H * W:
            raise ValueError(f"Expected L={T*H*W} for grid_thw={grid_thw}, got {L}")
        x_5d = x.view(B, T, H, W, C_in)
    elif x.ndim == 5:
        B, T, H, W, C_in = x.shape
        x_5d = x
    else:
        raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got shape {tuple(x.shape)}")
    if C_in != self.d_in:
        raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

    q_proj = self.wq(x_5d)
    k_proj = self.wk(x_5d)
    v_proj = self.wv(x_5d)
    out = _hyena_fast_post_qkv(
        self, x_5d, q_proj, k_proj, v_proj, prompt_mask=prompt_mask, conditioning=conditioning, z_fg=z_fg,
    )
    return out.view(B, T * H * W, self.d_model) if is_flat else out


# =============================================================================
# 3. P1-K5c: `Local4DCorr` Tensor-Core Banded Halo Tile + Coalesced `3×3` Gather
# =============================================================================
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
    BLOCK_OUT: tl.constexpr,        # next_pow2(9 * K2) -> 512 for R=3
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
    BLOCK_C: tl.constexpr,          # 64 -> parallelized in grid, zero spills, arbitrary C!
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

        # 1. d_curr term at frame t_idx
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

        # 2. d_prev term when t_idx == 0 contributes to t_dst = 0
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

        # 3. d_prev term when t_idx < T - 1 contributes to t_dst = t_idx + 1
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


@torch.library.custom_op("gb300_corr::local_4d_corr_fast_fwd", mutates_args=())
def _local_4d_corr_fast_fwd_op(
    phi_a: torch.Tensor, phi_b: torch.Tensor, radius: int, same_temporal: bool, t_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _local_4d_corr_fast_fwd_impl(phi_a, phi_b, radius, same_temporal, t_len)


@_local_4d_corr_fast_fwd_op.register_fake
def _local_4d_corr_fast_fwd_fake(phi_a, phi_b, radius, same_temporal, t_len):
    N, H, W, _C = phi_a.shape
    k2 = (2 * radius + 1) ** 2
    dt = torch.get_autocast_dtype("cuda") if (phi_a.is_cuda and torch.is_autocast_enabled("cuda")) else phi_a.dtype
    return (
        torch.empty((N, H, W, 9 * k2), device=phi_a.device, dtype=dt),
        torch.empty((N, H, W, k2), device=phi_a.device, dtype=dt),
    )


@torch.library.custom_op("gb300_corr::local_4d_corr_fast_bwd", mutates_args=())
def _local_4d_corr_fast_bwd_op(
    phi_a: torch.Tensor, phi_b: torch.Tensor,
    dc4d: torch.Tensor, dc2d_ext: torch.Tensor, has_dc2d_ext: bool,
    radius: int, same_temporal: bool, t_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _local_4d_corr_fast_bwd_impl(phi_a, phi_b, dc4d, dc2d_ext, has_dc2d_ext, radius, same_temporal, t_len)


@_local_4d_corr_fast_bwd_op.register_fake
def _local_4d_corr_fast_bwd_fake(phi_a, phi_b, dc4d, dc2d_ext, has_dc2d_ext, radius, same_temporal, t_len):
    return (
        torch.empty_like(phi_a),
        phi_a.new_empty(0, dtype=phi_b.dtype) if same_temporal else torch.empty_like(phi_b),
    )


def _local_4d_fast_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    phi_a, phi_b, radius, same_temporal, t_len = inputs
    ctx.save_for_backward(phi_a, phi_b)
    ctx.meta = (radius, same_temporal, t_len)


def _local_4d_fast_bwd(ctx: Any, dc4d, dc2d_ext):
    phi_a, phi_b = ctx.saved_tensors
    radius, same_temporal, t_len = ctx.meta
    has_ext = dc2d_ext is not None
    ext_arg = dc2d_ext if has_ext else phi_a.new_empty(0)
    dc4d_dt = dc2d_ext.dtype if (dc4d is None and has_ext) else (dc4d.dtype if dc4d is not None else phi_a.dtype)
    dc4d_arg = dc4d if dc4d is not None else torch.zeros((phi_a.shape[0], phi_a.shape[1], phi_a.shape[2], 9 * (2 * radius + 1) ** 2), device=phi_a.device, dtype=dc4d_dt)
    dpa, dpb = _local_4d_corr_fast_bwd_op(phi_a, phi_b, dc4d_arg, ext_arg, has_ext, radius, same_temporal, t_len)
    return dpa, (None if same_temporal else dpb), None, None, None


_local_4d_corr_fast_fwd_op.register_autograd(_local_4d_fast_bwd, setup_context=_local_4d_fast_setup_ctx)


def triton_local_4d_corr_fast(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor | None = None,
    radius: int = 3,
    *,
    return_c2d: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Drop-in fast `triton_local_4d_corr` (Tensor-Core banded halo tile + coalesced `3×3` gather)."""
    r = int(radius)
    if (
        not phi_a.is_cuda
        or phi_a.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or r < 1
        or r > 4
    ):
        return local_4d_corr_pytorch(phi_a, phi_b, radius=r, return_c2d=return_c2d)

    out_dtype = torch.get_autocast_dtype("cuda") if (phi_a.is_cuda and torch.is_autocast_enabled("cuda")) else phi_a.dtype
    pa_cast = phi_a.to(dtype=out_dtype)
    pb_cast = phi_b.to(dtype=out_dtype) if phi_b is not None else None
    compiling = torch.compiler.is_compiling()
    run_fn = _local_4d_corr_fast_fwd_op if compiling else _Local4DCorrFastFn.apply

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
# 4. Drop-In Patchers & Clean Restore Hooks (In-Memory Only; `b300_400m_scratch` Untouched!)
# =============================================================================
_ORIG_CK_FUNCS: dict[str, Any] = {}


def patch_anchor_cv_fast(model: nn.Module | None = None, *, patch_module: bool = True) -> dict[str, int]:
    """Redirect `second_opt.vos.corr_kernels` `AnchorCV2` & `AnchorBwdWarp` in-memory to fast `T`-split + `exp2`."""
    del model
    patched = 0
    if patch_module:
        for attr, fn in (
            ("triton_anchor_cost_volume_v2", triton_anchor_cost_volume_v2_fast),
            ("triton_anchor_bwd_warp", triton_anchor_bwd_warp_fast),
        ):
            if attr not in _ORIG_CK_FUNCS:
                _ORIG_CK_FUNCS[attr] = getattr(_ck, attr)
            if getattr(_ck, attr) is not fn:
                setattr(_ck, attr, fn)
                patched += 1
    return {"anchor_cv_funcs": patched}


def patch_local_4d_corr_fast(model: nn.Module | None = None, *, patch_module: bool = True) -> dict[str, int]:
    """Redirect `second_opt.vos.corr_kernels.triton_local_4d_corr` in-memory to TC halo + coalesced gather."""
    del model
    patched = 0
    if patch_module:
        attr = "triton_local_4d_corr"
        if attr not in _ORIG_CK_FUNCS:
            _ORIG_CK_FUNCS[attr] = getattr(_ck, attr)
        if getattr(_ck, attr) is not triton_local_4d_corr_fast:
            setattr(_ck, attr, triton_local_4d_corr_fast)
            patched += 1
    return {"local_4d_corr_funcs": patched}


def unpatch_corr_kernels_module() -> int:
    """Restore original `second_opt.vos.corr_kernels` functions saved before patching.

    Callable-identity checked (#1460 5a): an attribute is restored only if it still holds OUR fast function; if a
    later patcher (e.g. S18 `triton_anchor_bwd_warp_s18`) replaced it, that outer override is left in place and only
    our bookkeeping is dropped. Returns the number of attributes actually restored.
    """
    ours = {
        "triton_anchor_cost_volume_v2": triton_anchor_cost_volume_v2_fast,
        "triton_anchor_bwd_warp": triton_anchor_bwd_warp_fast,
        "triton_local_4d_corr": triton_local_4d_corr_fast,
    }
    restored = 0
    for attr, orig_fn in list(_ORIG_CK_FUNCS.items()):
        if getattr(_ck, attr, None) is ours.get(attr):
            setattr(_ck, attr, orig_fn)
            restored += 1
    _ORIG_CK_FUNCS.clear()
    return restored


def patch_hyena_fused_dw1d_gate(model: nn.Module) -> int:
    """Patch all `HyenaND3D(short_conv_mode="separable")` modules with fused `dwconv1d_t + inner_gate`.

    bb0530a+ upstream (`hyena_upstream_native_gen10()`): covered by DELEGATION (no lab override installed; stale lab
    overrides stripped; module counted + flagged) so upstream's superset fast path runs bit-exactly.

    Installs BOTH `mixer.forward` AND `mixer._forward_from_qkv` (matching `fp8_trunk/fused_rmsnorm_qkv_mxfp8.py:1473`)
    so it stacks cleanly with `P0-K3` in either patch order!
    """
    native = hyena_upstream_native_gen10()
    patched = 0
    for mod in model.modules():
        if isinstance(mod, HyenaND3D) and mod.short_conv_mode == "separable":
            if native:
                # bb0530a+: upstream natively runs Q3 pre-FFT / fused dw1d_t+gate (+ wo_fn, fused SIREN3, W10).
                # Native check BEFORE the legacy marker (#1378 [P1-5]): strip stale lab overrides first.
                stripped = restore_upstream_hyena_methods(mod)
                if getattr(mod, "_hyena_fused_dw1d_gate_patched", False) and not stripped:
                    continue
                mod._hyena_fused_dw1d_gate_patched = True  # type: ignore[attr-defined]
                mod._hyena_delegated_upstream_native = True  # type: ignore[attr-defined]
                patched += 1
                continue
            if getattr(mod, "_hyena_fused_dw1d_gate_patched", False):
                continue
            mod._orig_hyena_forward = mod.forward  # type: ignore[attr-defined]
            mod.forward = types.MethodType(_hyena_fast_forward, mod)  # type: ignore[method-assign]
            mod._forward_from_qkv = types.MethodType(_hyena_fast_post_qkv, mod)  # type: ignore[attr-defined]
            mod._hyena_fused_dw1d_gate_patched = True  # type: ignore[attr-defined]
            patched += 1
    return patched


def patch_corr_hyena_fast(
    model: nn.Module,
    *,
    enable_anchor_cv: bool = True,
    enable_hyena_fused_dw1d_gate: bool = True,
    enable_local_4d_corr: bool = True,
) -> dict[str, int]:
    """Unified drop-in patcher for all Milestone 3 (`P1-K5`) kernel upgrades."""
    counts: dict[str, int] = {}
    if enable_anchor_cv:
        counts.update(patch_anchor_cv_fast(model, patch_module=True))
    if enable_hyena_fused_dw1d_gate:
        counts["hyena_fused_dw1d_gate"] = patch_hyena_fused_dw1d_gate(model)
    if enable_local_4d_corr:
        counts.update(patch_local_4d_corr_fast(model, patch_module=True))
    return counts


__all__ = [
    "hyena_delegate_upstream_post_qkv",
    "hyena_fused_dw1d_t_inner_gate",
    "hyena_post_qkv_needs_upstream",
    "hyena_upstream_native_gen10",
    "restore_upstream_hyena_methods",
    "patch_anchor_cv_fast",
    "patch_corr_hyena_fast",
    "patch_hyena_fused_dw1d_gate",
    "patch_local_4d_corr_fast",
    "triton_anchor_bwd_warp_fast",
    "triton_anchor_cost_volume_v2_fast",
    "triton_local_4d_corr_fast",
    "unpatch_corr_kernels_module",
]
