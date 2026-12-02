"""Track 1 Wave 3 (`loss_corr`): Fused Zero-HBM-Spectra `HyenaFFTConv2D`, Fused `HyenaDWConv2D`, & CUDAGraph `FastVOSLossV2Wave3`.

Three 100%-lossless GB300 (`sm_103`) upgrades in brand-new files (frozen M1–M3 untouched):
1. **`HyenaFFTConv2D` v3 (`hyena_fftconv2d_fast`):**
   - Fuses `rfft2(x) -> cmul(K_hat) -> irfft2 + shortcut * x` into a SINGLE `GROUP_SIZE`-amortized
     register-resident Triton kernel for all `nyq64`-eligible (`24×24`, `32×32`, `20×20`, `28×28`,
     etc.) and small (`<=16×16`) grids — eliminating `537 MiB` fwd + `1.61 GiB` bwd intermediate
     spectrum HBM allocations (`4.30 GiB/layer` spectrum traffic -> `0 B`!).
   - Single-launch fused backward computing `dx`, `ds_part`, and group-accumulated `dK_hat` in one
     pass (`8×` fewer atomics, zero `Xr/Xi/Gr/Gi/dXr/dXi` HBM buffers).
2. **`HyenaDWConv2D` v3 (`hyena_dwconv2d_qkv_fast`):**
   - 2-accumulator row-sliding-window forward (`1×` row load, `1×` weight load per CTA) + 1-launch
     zero-atomic fused `dx + dw` backward per stream (`3` launches instead of `6`, `1×` `x/dy` read).
   - Composes seamlessly with M3 `hyena_fused_dw1d_t_inner_gate` AND `fp8_trunk` (`P0-K3`) in any
     patch order via `mixer._forward_from_qkv`.
3. **`FastVOSLossV2Wave3` (`patch_vos_loss_v2_wave3`):**
   - Striped 8-way Lovász/OHEM/Z Pass-1 histogram reduction eliminating unstriped L2 atomic stalls
     on `hist_lov_fg`/`hist_lov_bg`, plus single-transfer packed metrics readout.
   - Bounded-LRU (`max_entries=2` for `384²`/`512²`) static-pool `CUDAGraph` fwd+bwd capture over
     the entire pixel + `t=0` recon + occ + `joint_empty` + `aux` loss core, eliminating `~3.2 ms`
     of Grace ARM64 Python launch overhead while honoring in-place 0-D GPU buffer annealing,
     on-GPU Philox seed advancement, automatic eager/compile/val fallback, and `< 85 MiB` VRAM!

All Triton kernels keep SMEM `<= 64 KB` (`<< 99 KB` ceiling), handle CUDA autocast explicitly
outside `custom_op` with non-aliasing `register_fake`s, and never touch `b300_400m_scratch/`.
"""
from __future__ import annotations

from collections import OrderedDict
import types
from typing import Any, Sequence
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from second_opt.vos.hyena_nd import (
    HyenaND3D,
    _can_use_nyq64,
    _dot_prec_for_dtype,
    _get_spatial_2d_dft_tables,
    _hyena_conv1d_t_v1_fwd_op,
    _hyena_dwconv3d_qkv_fwd_op,
    _hyena_fftconv2d_v2_fwd_op,
    _hyena_fftconv3d_fwd_op,
    _hyena_inner_gate_fwd_op,
    _hyena_outer_gate_fwd_op,
    _next_pow2_min16,
    _rfft2_64_s32_kernel,
    _run_triton_irfft2_crop,
    _run_triton_rfft2,
)
from second_opt.vos.metrics import (
    VOSLoss,
    compute_corr_aux_loss,
    compute_pointrend_loss,
)
from gb300_speedup_lab.loss_corr.corr_hyena_fast import (
    hyena_delegate_upstream_post_qkv,
    hyena_fused_dw1d_t_inner_gate,
    hyena_post_qkv_needs_upstream,
    hyena_upstream_native_gen10,
    restore_upstream_hyena_methods,
)
from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import (
    FusedVOSLossV2,
    _HIST_BINS,
    _MAX_Z_CAND,
    _META_F32_COLS,
    _META_I32_COLS,
    _VOSSymLovaszPackedFn,
    _bce_with_logits_pw,
    _float_to_mono_u32,
    _lovasz_tile_stratified_sample_kernel,
    _nonneg_float_to_u32,
    _vos_lovasz_uni_fill_kernel,
    _vos_pass2_ohem_topz_lov_kernel,
    _vos_pixel_core_v2_bwd_impl,
    _vos_reduce_losses_kernel,
    _vos_resolve_ohem_l2_kernel,
    _vos_z_refine_l2_hist_kernel,
    _vos_z_refine_l2_resolve_kernel,
    compute_joint_empty_from_top_z,
)

# =============================================================================
# 1. `HyenaFFTConv2D` v3: Zero-Intermediate-HBM `num_warps=2` 2D FFT-Conv
# =============================================================================
@triton.jit
def _fftconv2d_64_s32_fused_fwd_kernel(
    x_ptr,                          # [B * C * T, H_in, W_in] contiguous
    K_re_ptr, K_im_ptr,             # [Bk * C_k, 64, 32] FP32 (128B-aligned!)
    Kn_re_ptr, Kn_im_ptr,           # [Bk * C_k, 64] FP32
    shortcut_ptr,                   # [C]
    Wr_re_ptr, Wr_im_ptr, w_sign_ptr,
    Wh_re_ptr, Wh_im_ptr,
    IWh_re_ptr, IWh_im_ptr,
    IWr_re_ptr, IWr_im_ptr, w_nyq_ptr,
    out_ptr,                        # [B * C * T, H_in, W_in]
    C, C_k, T,
    H_in: tl.constexpr, W_in: tl.constexpr,
    H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    FILM_BATCHED: tl.constexpr,
    PREC: tl.constexpr,
):
    """Single-launch zero-HBM-spectra `rfft2 -> cmul -> irfft2 + shortcut` (`nw=2` optimal on `sm_103`)."""
    pid = tl.program_id(0).to(tl.int64)
    T64 = tl.full((), T, tl.int64)
    C64 = tl.full((), C, tl.int64)
    Ck64 = tl.full((), C_k, tl.int64)
    bc = pid // T64
    b = bc // C64
    c = bc % C64
    ck = c // GROUP_SIZE
    bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

    h_offs = tl.arange(0, H_in_pad)
    w_offs = tl.arange(0, W_in_pad)
    fh_offs = tl.arange(0, 64)
    fw_offs = tl.arange(0, 32)
    xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
    f_off = pid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :]

    x = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)

    # 1. Forward 2D RFFT (64x64 nyq split)
    Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
    row_r = tl.dot(x, Wr_r, input_precision=PREC)
    Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
    row_i = tl.dot(x, Wr_i, input_precision=PREC)
    w_sign = tl.load(w_sign_ptr + w_offs)
    nyq_row = tl.sum(x * w_sign[None, :], axis=1)

    Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
    Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
    xr = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
    xi = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)
    xnr = tl.sum(Wh_r * nyq_row[None, :], axis=1)
    xni = tl.sum(Wh_i * nyq_row[None, :], axis=1)

    # 2. Complex multiply with aligned L2-hot K_hat in registers
    k_base = (bk * Ck64 + ck) * (64 * 32)
    kn_base = (bk * Ck64 + ck) * 64
    kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
    ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
    knr = tl.load(Kn_re_ptr + kn_base + fh_offs).to(tl.float32)
    kni = tl.load(Kn_im_ptr + kn_base + fh_offs).to(tl.float32)

    yr = xr * kr - xi * ki
    yi = xr * ki + xi * kr
    ynr = xnr * knr - xni * kni
    yni = xnr * kni + xni * knr

    # 3. Inverse 2D IRFFT + crop + L1-reloaded shortcut (0 B intermediate spectra HBM!)
    IWh_r = tl.load(IWh_re_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
    IWh_i = tl.load(IWh_im_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
    col_r = tl.dot(IWh_r, yr, input_precision=PREC) - tl.dot(IWh_i, yi, input_precision=PREC)
    col_i = tl.dot(IWh_r, yi, input_precision=PREC) + tl.dot(IWh_i, yr, input_precision=PREC)
    nyq_col_r = tl.sum(IWh_r * ynr[None, :] - IWh_i * yni[None, :], axis=1)

    IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
    IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
    w_nyq = tl.load(w_nyq_ptr + w_offs)
    y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC) + nyq_col_r[:, None] * w_nyq[None, :]

    s_c = tl.load(shortcut_ptr + c).to(tl.float32)
    x_l1 = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
    tl.store(out_ptr + f_off, y + s_c * x_l1, mask=xm)


@triton.jit
def _fftconv2d_64_s32_dx_ds_kernel(
    x_ptr, dy_ptr,                  # [B * C * T, H_in, W_in] contiguous
    K_re_ptr, K_im_ptr,             # [Bk * C_k, 64, 32] FP32
    Kn_re_ptr, Kn_im_ptr,           # [Bk * C_k, 64] FP32
    shortcut_ptr,                   # [C]
    Wrg_re_ptr, Wrg_im_ptr, w_sign_g_ptr,
    Whg_re_ptr, Whg_im_ptr,
    IWh_re_ptr, IWh_im_ptr,
    IWr_re_ptr, IWr_im_ptr, w_nyq_ptr,
    dx_ptr,                         # [B * C * T, H_in, W_in]
    ds_part_ptr,                    # [B * C * T] FP32
    C, C_k, T,
    H_in: tl.constexpr, W_in: tl.constexpr,
    H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    FILM_BATCHED: tl.constexpr,
    PREC: tl.constexpr,
):
    """Zero-HBM-spectra `dx + ds_part` backward (`nw=2`, zero register spilling!)."""
    pid = tl.program_id(0).to(tl.int64)
    T64 = tl.full((), T, tl.int64)
    C64 = tl.full((), C, tl.int64)
    Ck64 = tl.full((), C_k, tl.int64)
    bc = pid // T64
    b = bc // C64
    c = bc % C64
    ck = c // GROUP_SIZE
    bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

    h_offs = tl.arange(0, H_in_pad)
    w_offs = tl.arange(0, W_in_pad)
    fh_offs = tl.arange(0, 64)
    fw_offs = tl.arange(0, 32)
    xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
    f_off = pid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :]

    dy = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
    tl.store(ds_part_ptr + pid, tl.sum(dy * x))

    Wrg_r = tl.load(Wrg_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
    grow_r = tl.dot(dy, Wrg_r, input_precision=PREC)
    Wrg_i = tl.load(Wrg_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
    grow_i = tl.dot(dy, Wrg_i, input_precision=PREC)
    wsg = tl.load(w_sign_g_ptr + w_offs)
    gnyq = tl.sum(dy * wsg[None, :], axis=1)

    Whg_r = tl.load(Whg_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
    Whg_i = tl.load(Whg_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
    Gr = tl.dot(Whg_r, grow_r, input_precision=PREC) - tl.dot(Whg_i, grow_i, input_precision=PREC)
    Gi = tl.dot(Whg_r, grow_i, input_precision=PREC) + tl.dot(Whg_i, grow_r, input_precision=PREC)
    Gnr = tl.sum(Whg_r * gnyq[None, :], axis=1)
    Gni = tl.sum(Whg_i * gnyq[None, :], axis=1)

    k_base = (bk * Ck64 + ck) * (64 * 32)
    kn_base = (bk * Ck64 + ck) * 64
    Kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
    Ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
    Knr = tl.load(Kn_re_ptr + kn_base + fh_offs).to(tl.float32)
    Kni = tl.load(Kn_im_ptr + kn_base + fh_offs).to(tl.float32)

    dXr = Gr * Kr + Gi * Ki
    dXi = Gi * Kr - Gr * Ki
    dXnr = Gnr * Knr + Gni * Kni
    dXni = Gni * Knr - Gnr * Kni

    IWh_r = tl.load(IWh_re_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
    IWh_i = tl.load(IWh_im_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
    col_r = tl.dot(IWh_r, dXr, input_precision=PREC) - tl.dot(IWh_i, dXi, input_precision=PREC)
    col_i = tl.dot(IWh_r, dXi, input_precision=PREC) + tl.dot(IWh_i, dXr, input_precision=PREC)
    nyq_col_r = tl.sum(IWh_r * dXnr[None, :] - IWh_i * dXni[None, :], axis=1)

    IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
    IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
    wn = tl.load(w_nyq_ptr + w_offs)
    dx_v = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC) + nyq_col_r[:, None] * wn[None, :]

    s_c = tl.load(shortcut_ptr + c).to(tl.float32)
    dy_l1 = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
    tl.store(dx_ptr + f_off, dx_v + s_c * dy_l1, mask=xm)


@triton.jit
def _fftconv2d_64_s32_dk_zero_hbm_kernel(
    x_ptr, dy_ptr,                  # [B * C * T, H_in, W_in] contiguous
    Wr_re_ptr, Wr_im_ptr, w_sign_ptr, Wh_re_ptr, Wh_im_ptr,
    Wrg_re_ptr, Wrg_im_ptr, w_sign_g_ptr, Whg_re_ptr, Whg_im_ptr,
    dKr_part_ptr, dKi_part_ptr,     # [N_SPLITS, Bk * C_k, 64, 33] FP32 (only ~33 MiB vs 1.61 GiB!)
    B, C, C_k, T, BkCk, N_SPLITS,
    H_in: tl.constexpr, W_in: tl.constexpr,
    H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
    FH_TILE: tl.constexpr,          # 32 -> [32, 32] tiles -> zero spill at nw=2!
    GROUP_SIZE: tl.constexpr,
    FILM_BATCHED: tl.constexpr,
    PREC: tl.constexpr,
):
    """Zero-HBM-spectra, zero-atomic `FH_TILE=32` `dK_hat` backward (`x` and `dy` never simultaneously live)."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_fh = tl.program_id(1).to(tl.int64)
    pid_bkck = tl.program_id(2).to(tl.int64)
    T64 = tl.full((), T, tl.int64)
    C64 = tl.full((), C, tl.int64)
    Ck64 = tl.full((), C_k, tl.int64)
    BkCk64 = tl.full((), BkCk, tl.int64)

    if FILM_BATCHED:
        bk = pid_bkck // Ck64
        ck = pid_bkck % Ck64
        total_items = GROUP_SIZE * T
    else:
        bk = tl.full((), 0, tl.int64)
        ck = pid_bkck
        total_items = B * GROUP_SIZE * T

    per_split = (total_items + N_SPLITS - 1) // N_SPLITS
    start = tl.minimum(pid_s * per_split, total_items)
    end = tl.minimum(start + per_split, total_items)

    h_offs = tl.arange(0, H_in_pad)
    w_offs = tl.arange(0, W_in_pad)
    fh_offs = pid_fh * FH_TILE + tl.arange(0, FH_TILE)
    fw_offs = tl.arange(0, 32)
    xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)

    acc_r = tl.zeros((FH_TILE, 32), dtype=tl.float32)
    acc_i = tl.zeros((FH_TILE, 32), dtype=tl.float32)
    acc_nr = tl.zeros((FH_TILE,), dtype=tl.float32)
    acc_ni = tl.zeros((FH_TILE,), dtype=tl.float32)

    for item in range(start, end):
        t = item % T
        rem = item // T
        g = rem % GROUP_SIZE
        b_loc = rem // GROUP_SIZE
        b = bk if FILM_BATCHED else tl.full((), 1, tl.int64) * b_loc
        c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
        fid = (b * C64 + c) * T64 + tl.full((), 1, tl.int64) * t
        f_off = fid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :]

        # Compute X_hat half-tile and drop `x` before loading `dy` (zero register spill!)
        x = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        ws = tl.load(w_sign_ptr + w_offs)
        xrow_r = tl.dot(x, Wr_r, input_precision=PREC)
        xrow_i = tl.dot(x, Wr_i, input_precision=PREC)
        xnyq = tl.sum(x * ws[None, :], axis=1)
        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Xr = tl.dot(Wh_r, xrow_r, input_precision=PREC) - tl.dot(Wh_i, xrow_i, input_precision=PREC)
        Xi = tl.dot(Wh_r, xrow_i, input_precision=PREC) + tl.dot(Wh_i, xrow_r, input_precision=PREC)
        Xnr = tl.sum(Wh_r * xnyq[None, :], axis=1)
        Xni = tl.sum(Wh_i * xnyq[None, :], axis=1)

        dy = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
        Wrg_r = tl.load(Wrg_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        Wrg_i = tl.load(Wrg_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        wsg = tl.load(w_sign_g_ptr + w_offs)
        grow_r = tl.dot(dy, Wrg_r, input_precision=PREC)
        grow_i = tl.dot(dy, Wrg_i, input_precision=PREC)
        gnyq = tl.sum(dy * wsg[None, :], axis=1)
        Whg_r = tl.load(Whg_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Whg_i = tl.load(Whg_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Gr = tl.dot(Whg_r, grow_r, input_precision=PREC) - tl.dot(Whg_i, grow_i, input_precision=PREC)
        Gi = tl.dot(Whg_r, grow_i, input_precision=PREC) + tl.dot(Whg_i, grow_r, input_precision=PREC)
        Gnr = tl.sum(Whg_r * gnyq[None, :], axis=1)
        Gni = tl.sum(Whg_i * gnyq[None, :], axis=1)

        acc_r += Gr * Xr + Gi * Xi
        acc_i += Gi * Xr - Gr * Xi
        acc_nr += Gnr * Xnr + Gni * Xni
        acc_ni += Gni * Xnr - Gnr * Xni

    dk_base = (pid_s * BkCk64 + pid_bkck) * (64 * 33)
    tl.store(dKr_part_ptr + dk_base + fh_offs[:, None] * 33 + fw_offs[None, :], acc_r)
    tl.store(dKi_part_ptr + dk_base + fh_offs[:, None] * 33 + fw_offs[None, :], acc_i)
    tl.store(dKr_part_ptr + dk_base + fh_offs * 33 + 32, acc_nr)
    tl.store(dKi_part_ptr + dk_base + fh_offs * 33 + 32, acc_ni)


@triton.jit
def _fftconv2d_small_fused_fwd_kernel(
    x_ptr,                          # [B, C, T, H_in, W_in]
    K_re_ptr, K_im_ptr,             # [Bk*C_k, FH, FW_HALF] FP32
    shortcut_ptr,                   # [C]
    Wr_re_ptr, Wr_im_ptr, Wh_re_ptr, Wh_im_ptr,
    IWh_re_ptr, IWh_im_ptr, IWr_re_ptr, IWr_im_ptr,
    out_ptr,
    B, C, C_k, T, n_g_chunks,
    H_in: tl.constexpr, W_in: tl.constexpr,
    FH: tl.constexpr, FW_HALF: tl.constexpr,
    H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
    FH_PAD: tl.constexpr, FWH_PAD: tl.constexpr,
    GROUP_SIZE: tl.constexpr, G_CHUNK: tl.constexpr,
    FILM_BATCHED: tl.constexpr,
    PREC: tl.constexpr,
):
    """Single-launch fused 2D FFT-conv for small grids (`FH, FW <= 32`), 0 B spectra HBM!"""
    pid = tl.program_id(0).to(tl.int64)
    T64 = tl.full((), T, tl.int64)
    C64 = tl.full((), C, tl.int64)
    Ck64 = tl.full((), C_k, tl.int64)
    ngc = tl.full((), n_g_chunks, tl.int64)

    gc = pid % ngc
    rem = pid // ngc
    t = rem % T64
    rem = rem // T64
    ck = rem % Ck64
    b = rem // Ck64
    bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

    h_offs = tl.arange(0, H_in_pad)
    w_offs = tl.arange(0, W_in_pad)
    fh_offs = tl.arange(0, FH_PAD)
    fw_offs = tl.arange(0, FWH_PAD)
    xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
    km = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_HALF)
    hw_off = h_offs[:, None] * W_in + w_offs[None, :]
    HW64 = tl.full((), H_in * W_in, tl.int64)
    k_base = (bk * Ck64 + ck) * (FH * FW_HALF)
    g0 = gc * G_CHUNK

    Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
    Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
    Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
    Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
    IWh_r = tl.load(IWh_re_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
    IWh_i = tl.load(IWh_im_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
    IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
    IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
    kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
    ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)

    for gi in range(0, G_CHUNK):
        g = g0 + tl.full((), 1, tl.int64) * gi
        if g < GROUP_SIZE:
            c = ck * GROUP_SIZE + g
            f_base = ((b * C64 + c) * T64 + t) * HW64
            x = tl.load(x_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
            row_r = tl.dot(x, Wr_r, input_precision=PREC)
            row_i = tl.dot(x, Wr_i, input_precision=PREC)
            xr = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
            xi = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)
            yr = tl.where(km, xr * kr - xi * ki, 0.0)
            yi = tl.where(km, xr * ki + xi * kr, 0.0)
            col_r = tl.dot(IWh_r, yr, input_precision=PREC) - tl.dot(IWh_i, yi, input_precision=PREC)
            col_i = tl.dot(IWh_i, yr, input_precision=PREC) + tl.dot(IWh_r, yi, input_precision=PREC)
            y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC)
            s_c = tl.load(shortcut_ptr + c).to(tl.float32)
            x_l1 = tl.load(x_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
            tl.store(out_ptr + f_base + hw_off, y + s_c * x_l1, mask=xm)


@triton.jit
def _fftconv2d_small_fused_bwd_kernel(
    x_ptr, dy_ptr,
    K_re_ptr, K_im_ptr,
    shortcut_ptr,
    Wr_g_re_ptr, Wr_g_im_ptr, Wh_g_re_ptr, Wh_g_im_ptr,
    Wr_x_re_ptr, Wr_x_im_ptr, Wh_x_re_ptr, Wh_x_im_ptr,
    IWh_dx_re_ptr, IWh_dx_im_ptr, IWr_dx_re_ptr, IWr_dx_im_ptr,
    dx_ptr, ds_part_ptr, dKr_ptr, dKi_ptr,
    B, C, C_k, T, n_g_chunks,
    H_in: tl.constexpr, W_in: tl.constexpr,
    FH: tl.constexpr, FW_HALF: tl.constexpr,
    H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
    FH_PAD: tl.constexpr, FWH_PAD: tl.constexpr,
    GROUP_SIZE: tl.constexpr, G_CHUNK: tl.constexpr,
    FILM_BATCHED: tl.constexpr,
    PREC: tl.constexpr,
):
    """Single-launch fused 2D FFT-conv backward for small grids (`FH, FW <= 32`)."""
    pid = tl.program_id(0).to(tl.int64)
    T64 = tl.full((), T, tl.int64)
    C64 = tl.full((), C, tl.int64)
    Ck64 = tl.full((), C_k, tl.int64)
    ngc = tl.full((), n_g_chunks, tl.int64)

    gc = pid % ngc
    rem = pid // ngc
    t = rem % T64
    rem = rem // T64
    ck = rem % Ck64
    b = rem // Ck64
    bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

    h_offs = tl.arange(0, H_in_pad)
    w_offs = tl.arange(0, W_in_pad)
    fh_offs = tl.arange(0, FH_PAD)
    fw_offs = tl.arange(0, FWH_PAD)
    xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
    km = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_HALF)
    hw_off = h_offs[:, None] * W_in + w_offs[None, :]
    HW64 = tl.full((), H_in * W_in, tl.int64)
    k_base = (bk * Ck64 + ck) * (FH * FW_HALF)
    g0 = gc * G_CHUNK

    kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
    ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)

    acc_dkr = tl.zeros((FH_PAD, FWH_PAD), dtype=tl.float32)
    acc_dki = tl.zeros((FH_PAD, FWH_PAD), dtype=tl.float32)

    for gi in range(0, G_CHUNK):
        g = g0 + tl.full((), 1, tl.int64) * gi
        if g < GROUP_SIZE:
            c = ck * GROUP_SIZE + g
            f_idx = (b * C64 + c) * T64 + t
            f_base = f_idx * HW64
            dy = tl.load(dy_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
            tl.store(ds_part_ptr + f_idx, tl.sum(dy * x))

            Wrg_r = tl.load(Wr_g_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
            Wrg_i = tl.load(Wr_g_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
            Whg_r = tl.load(Wh_g_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
            Whg_i = tl.load(Wh_g_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
            gr_r = tl.dot(dy, Wrg_r, input_precision=PREC)
            gi_r = tl.dot(dy, Wrg_i, input_precision=PREC)
            gr = tl.dot(Whg_r, gr_r, input_precision=PREC) - tl.dot(Whg_i, gi_r, input_precision=PREC)
            gi_m = tl.dot(Whg_r, gi_r, input_precision=PREC) + tl.dot(Whg_i, gr_r, input_precision=PREC)

            Wrx_r = tl.load(Wr_x_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
            Wrx_i = tl.load(Wr_x_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
            Whx_r = tl.load(Wh_x_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
            Whx_i = tl.load(Wh_x_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
            xr_r = tl.dot(x, Wrx_r, input_precision=PREC)
            xi_r = tl.dot(x, Wrx_i, input_precision=PREC)
            xr = tl.dot(Whx_r, xr_r, input_precision=PREC) - tl.dot(Whx_i, xi_r, input_precision=PREC)
            xi = tl.dot(Whx_r, xi_r, input_precision=PREC) + tl.dot(Whx_i, xr_r, input_precision=PREC)

            acc_dkr += gr * xr + gi_m * xi
            acc_dki += gi_m * xr - gr * xi

            dxr = tl.where(km, gr * kr + gi_m * ki, 0.0)
            dxi = tl.where(km, gi_m * kr - gr * ki, 0.0)
            IWh_r = tl.load(IWh_dx_re_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
            IWh_i = tl.load(IWh_dx_im_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
            IWr_r = tl.load(IWr_dx_re_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
            IWr_i = tl.load(IWr_dx_im_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
            col_r = tl.dot(IWh_r, dxr, input_precision=PREC) - tl.dot(IWh_i, dxi, input_precision=PREC)
            col_i = tl.dot(IWh_i, dxr, input_precision=PREC) + tl.dot(IWh_r, dxi, input_precision=PREC)
            dx_v = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC)
            s_c = tl.load(shortcut_ptr + c).to(tl.float32)
            dy_l1 = tl.load(dy_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
            tl.store(dx_ptr + f_base + hw_off, dx_v + s_c * dy_l1, mask=xm)

    tl.atomic_add(dKr_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], acc_dkr, mask=km)
    tl.atomic_add(dKi_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], acc_dki, mask=km)


def _hyena_fftconv2d_fast_fwd_impl(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    group_size = C // C_k
    FH, FW = 2 * H, 2 * W
    FW_half = FW // 2 + 1
    film_batched = Bk > 1
    prec = _dot_prec_for_dtype(x.dtype)
    xc = x.contiguous()
    kc = k.contiguous()
    sc = shortcut.contiguous()
    BkCk = Bk * C_k
    g_chunk = min(group_size, 8)
    n_g_chunks = triton.cdiv(group_size, g_chunk)

    if _can_use_nyq64(H, W, KH, KW, crop_h, crop_w):
        N_frames = B * C * T
        tabk = _get_spatial_2d_dft_tables(KH, KW, 64, 64, 0, 0, KH, KW, x.device)
        Kr = torch.empty((BkCk, 64, 32), device=x.device, dtype=torch.float32)
        Ki = torch.empty((BkCk, 64, 32), device=x.device, dtype=torch.float32)
        Knr = torch.empty((BkCk, 64), device=x.device, dtype=torch.float32)
        Kni = torch.empty((BkCk, 64), device=x.device, dtype=torch.float32)
        _rfft2_64_s32_kernel[(BkCk,)](
            kc.view(BkCk, KH, KW),
            tabk["Wr_re32"], tabk["Wr_im32"], tabk["w_sign"],
            tabk["Wh_re"], tabk["Wh_im"],
            Kr, Ki, Knr, Kni,
            H_in=KH, W_in=KW,
            H_in_pad=_next_pow2_min16(KH), W_in_pad=_next_pow2_min16(KW),
            PREC=prec, num_warps=4,
        )
        tab = _get_spatial_2d_dft_tables(H, W, 64, 64, crop_h, crop_w, H, W, x.device)
        out = torch.empty_like(xc)
        _fftconv2d_64_s32_fused_fwd_kernel[(N_frames,)](
            xc.view(N_frames, H, W), Kr, Ki, Knr, Kni, sc,
            tab["Wr_re32"], tab["Wr_im32"], tab["w_sign"],
            tab["Wh_re"], tab["Wh_im"],
            tab["IWh_re"], tab["IWh_im"],
            tab["IWr_re32"], tab["IWr_im32"], tab["w_nyq"],
            out.view(N_frames, H, W),
            C, C_k, T,
            H_in=H, W_in=W, H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
            GROUP_SIZE=group_size, FILM_BATCHED=film_batched, PREC=prec, num_warps=2,
        )
        return out, Kr, Ki, Knr, Kni

    if FH <= 32 and FW <= 32:
        Kr_f, Ki_f = _run_triton_rfft2(kc, FH, FW, prec, spec_dtype=torch.float32)
        Kr = Kr_f.view(BkCk, FH, FW_half).contiguous()
        Ki = Ki_f.view(BkCk, FH, FW_half).contiguous()
        tab = _get_spatial_2d_dft_tables(H, W, FH, FW, crop_h, crop_w, H, W, x.device)
        out = torch.empty_like(xc)
        _fftconv2d_small_fused_fwd_kernel[(B * C_k * T * n_g_chunks,)](
            xc, Kr, Ki, sc,
            tab["Wr_re"], tab["Wr_im"], tab["Wh_re"], tab["Wh_im"],
            tab["IWh_re"], tab["IWh_im"], tab["IWr_re"], tab["IWr_im"],
            out,
            B, C, C_k, T, n_g_chunks,
            H_in=H, W_in=W, FH=FH, FW_HALF=FW_half,
            H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
            FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
            GROUP_SIZE=group_size, G_CHUNK=g_chunk,
            FILM_BATCHED=film_batched, PREC=prec, num_warps=2,
        )
        empty = xc.new_empty(0)
        return out, Kr, Ki, empty, empty

    raise RuntimeError("hyena_fftconv2d_fast_fwd_impl only handles nyq64 or FH,FW<=32 grids")


def _hyena_fftconv2d_fast_bwd_impl(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    dy: torch.Tensor,
    Kr: torch.Tensor,
    Ki: torch.Tensor,
    Knr: torch.Tensor,
    Kni: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    group_size = C // C_k
    FH, FW = 2 * H, 2 * W
    FW_half = FW // 2 + 1
    film_batched = Bk > 1
    prec = _dot_prec_for_dtype(x.dtype)
    xc = x.contiguous()
    dyc = dy.contiguous()
    sc = shortcut.contiguous()
    BkCk = Bk * C_k
    g_chunk = min(group_size, 8)
    n_g_chunks = triton.cdiv(group_size, g_chunk)

    if _can_use_nyq64(H, W, KH, KW, crop_h, crop_w):
        N_frames = B * C * T
        tab_g = _get_spatial_2d_dft_tables(H, W, 64, 64, crop_h, crop_w, H, W, x.device)
        tab_dx = _get_spatial_2d_dft_tables(H, W, 64, 64, 0, 0, H, W, x.device)
        dx = torch.empty_like(xc)
        ds_part = torch.empty((N_frames,), device=x.device, dtype=torch.float32)
        h_pad = _next_pow2_min16(H)
        w_pad = _next_pow2_min16(W)
        _fftconv2d_64_s32_dx_ds_kernel[(N_frames,)](
            xc.view(N_frames, H, W), dyc.view(N_frames, H, W),
            Kr, Ki, Knr, Kni, sc,
            tab_g["Wr_g_re32"], tab_g["Wr_g_im32"], tab_g["w_sign_g"],
            tab_g["Wh_g_re"], tab_g["Wh_g_im"],
            tab_dx["IWh_re"], tab_dx["IWh_im"],
            tab_dx["IWr_re32"], tab_dx["IWr_im32"], tab_dx["w_nyq"],
            dx.view(N_frames, H, W), ds_part,
            C, C_k, T,
            H_in=H, W_in=W, H_in_pad=h_pad, W_in_pad=w_pad,
            GROUP_SIZE=group_size, FILM_BATCHED=film_batched, PREC=prec, num_warps=2,
        )
        total_items = (group_size * T) if film_batched else (B * group_size * T)
        n_splits = max(1, min(8, total_items))
        dKr_part = torch.empty((n_splits, BkCk, 64, 33), device=x.device, dtype=torch.float32)
        dKi_part = torch.empty((n_splits, BkCk, 64, 33), device=x.device, dtype=torch.float32)
        _fftconv2d_64_s32_dk_zero_hbm_kernel[(n_splits, 2, BkCk)](
            xc.view(N_frames, H, W), dyc.view(N_frames, H, W),
            tab_dx["Wr_re32"], tab_dx["Wr_im32"], tab_dx["w_sign"],
            tab_dx["Wh_re"], tab_dx["Wh_im"],
            tab_g["Wr_g_re32"], tab_g["Wr_g_im32"], tab_g["w_sign_g"],
            tab_g["Wh_g_re"], tab_g["Wh_g_im"],
            dKr_part, dKi_part,
            B, C, C_k, T, BkCk, n_splits,
            H_in=H, W_in=W, H_in_pad=h_pad, W_in_pad=w_pad,
            FH_TILE=32, GROUP_SIZE=group_size, FILM_BATCHED=film_batched, PREC=prec, num_warps=2,
        )
        dKr = dKr_part.sum(dim=0) if n_splits > 1 else dKr_part[0]
        dKi = dKi_part.sum(dim=0) if n_splits > 1 else dKi_part[0]
        dk = _run_triton_irfft2_crop(
            dKr.view(Bk, C_k, 64, 33), dKi.view(Bk, C_k, 64, 33),
            64, 64, 0, 0, KH, KW, k.dtype, prec,
        )
        ds = ds_part.view(B, C, T).sum(dim=(0, 2)).to(shortcut.dtype)
        return dx, dk, ds

    if FH <= 32 and FW <= 32:
        tab_g = _get_spatial_2d_dft_tables(H, W, FH, FW, crop_h, crop_w, H, W, x.device)
        tab_dx = _get_spatial_2d_dft_tables(H, W, FH, FW, 0, 0, H, W, x.device)
        dx = torch.empty_like(xc)
        ds_part = torch.empty((B * C * T,), device=x.device, dtype=torch.float32)
        dKr = torch.zeros((BkCk, FH, FW_half), device=x.device, dtype=torch.float32)
        dKi = torch.zeros((BkCk, FH, FW_half), device=x.device, dtype=torch.float32)
        _fftconv2d_small_fused_bwd_kernel[(B * C_k * T * n_g_chunks,)](
            xc, dyc, Kr, Ki, sc,
            tab_g["Wr_g_re"], tab_g["Wr_g_im"], tab_g["Wh_g_re"], tab_g["Wh_g_im"],
            tab_dx["Wr_re"], tab_dx["Wr_im"], tab_dx["Wh_re"], tab_dx["Wh_im"],
            tab_dx["IWh_re"], tab_dx["IWh_im"], tab_dx["IWr_re"], tab_dx["IWr_im"],
            dx, ds_part, dKr, dKi,
            B, C, C_k, T, n_g_chunks,
            H_in=H, W_in=W, FH=FH, FW_HALF=FW_half,
            H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
            FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
            GROUP_SIZE=group_size, G_CHUNK=g_chunk,
            FILM_BATCHED=film_batched, PREC=prec, num_warps=2,
        )
        dk = _run_triton_irfft2_crop(
            dKr.view(Bk, C_k, FH, FW_half), dKi.view(Bk, C_k, FH, FW_half),
            FH, FW, 0, 0, KH, KW, k.dtype, prec,
        )
        ds = ds_part.view(B, C, T).sum(dim=(0, 2)).to(shortcut.dtype)
        return dx, dk, ds

    raise RuntimeError("hyena_fftconv2d_fast_bwd_impl only handles nyq64 or FH,FW<=32 grids")


class _HyenaFFTConv2DFastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int):
        out, Kr, Ki, Knr, Kni = _hyena_fftconv2d_fast_fwd_impl(x, k, shortcut, crop_h, crop_w)
        ctx.save_for_backward(x, k, shortcut, Kr, Ki, Knr, Kni)
        ctx.meta = (int(crop_h), int(crop_w))
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None):
        x, k, shortcut, Kr, Ki, Knr, Kni = ctx.saved_tensors
        crop_h, crop_w = ctx.meta
        dy_arg = dy if dy is not None else torch.zeros_like(x)
        dx, dk, ds = _hyena_fftconv2d_fast_bwd_impl(x, k, shortcut, dy_arg, Kr, Ki, Knr, Kni, crop_h, crop_w)
        return dx, dk, ds, None, None


@torch.library.custom_op("gb300_wave3::hyena_fftconv2d_fast_fwd", mutates_args=())
def _hyena_fftconv2d_fast_fwd_op(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _hyena_fftconv2d_fast_fwd_impl(x, k, shortcut, crop_h, crop_w)


@_hyena_fftconv2d_fast_fwd_op.register_fake
def _hyena_fftconv2d_fast_fwd_fake(x, k, shortcut, crop_h, crop_w):
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    BkCk = Bk * C_k
    dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x.dtype
    if _can_use_nyq64(H, W, KH, KW, crop_h, crop_w):
        return (
            torch.empty((B, C, T, H, W), device=x.device, dtype=dt),
            torch.empty((BkCk, 64, 32), device=x.device, dtype=torch.float32),
            torch.empty((BkCk, 64, 32), device=x.device, dtype=torch.float32),
            torch.empty((BkCk, 64), device=x.device, dtype=torch.float32),
            torch.empty((BkCk, 64), device=x.device, dtype=torch.float32),
        )
    FH, FW = 2 * H, 2 * W
    FW_half = FW // 2 + 1
    return (
        torch.empty((B, C, T, H, W), device=x.device, dtype=dt),
        torch.empty((BkCk, FH, FW_half), device=x.device, dtype=torch.float32),
        torch.empty((BkCk, FH, FW_half), device=x.device, dtype=torch.float32),
        x.new_empty(0),
        x.new_empty(0),
    )


@torch.library.custom_op("gb300_wave3::hyena_fftconv2d_fast_bwd", mutates_args=())
def _hyena_fftconv2d_fast_bwd_op(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, dy: torch.Tensor,
    Kr: torch.Tensor, Ki: torch.Tensor, Knr: torch.Tensor, Kni: torch.Tensor,
    crop_h: int, crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _hyena_fftconv2d_fast_bwd_impl(x, k, shortcut, dy, Kr, Ki, Knr, Kni, crop_h, crop_w)


@_hyena_fftconv2d_fast_bwd_op.register_fake
def _hyena_fftconv2d_fast_bwd_fake(x, k, shortcut, dy, Kr, Ki, Knr, Kni, crop_h, crop_w):
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(k.shape, device=k.device, dtype=k.dtype),
        torch.empty(shortcut.shape, device=shortcut.device, dtype=shortcut.dtype),
    )


def _hyena_fftconv2d_fast_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, k, shortcut, crop_h, crop_w = inputs
    _out, Kr, Ki, Knr, Kni = output
    ctx.save_for_backward(x, k, shortcut, Kr, Ki, Knr, Kni)
    ctx.meta = (int(crop_h), int(crop_w))


def _hyena_fftconv2d_fast_bwd(ctx: Any, dy: torch.Tensor | None, *_unused: Any):
    x, k, shortcut, Kr, Ki, Knr, Kni = ctx.saved_tensors
    crop_h, crop_w = ctx.meta
    dy_arg = dy if dy is not None else torch.zeros_like(x)
    dx, dk, ds = _hyena_fftconv2d_fast_bwd_op(x, k, shortcut, dy_arg, Kr, Ki, Knr, Kni, crop_h, crop_w)
    return dx, dk, ds, None, None


_hyena_fftconv2d_fast_fwd_op.register_autograd(_hyena_fftconv2d_fast_bwd, setup_context=_hyena_fftconv2d_fast_setup_ctx)


def hyena_fftconv2d_fast(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    save_cache: bool = True,
) -> torch.Tensor:
    """Drop-in zero-HBM-spectra fused `HyenaFFTConv2D` (defers large `>32×32` grids to baseline)."""
    _B, _C, _T, H, W = x.shape
    _Bk, _Ck, KH, KW = k.shape
    FH, FW = 2 * H, 2 * W
    out_dtype = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x.dtype
    x_in = x.to(dtype=out_dtype)
    k_in = k.to(dtype=out_dtype)
    can_fast = x.is_cuda and (
        _can_use_nyq64(H, W, KH, KW, crop_h, crop_w) or (FH <= 32 and FW <= 32)
    )
    if not can_fast:
        return _hyena_fftconv2d_v2_fwd_op(x_in, k_in, shortcut, crop_h, crop_w, save_cache)[0]

    if torch.compiler.is_compiling():
        return _hyena_fftconv2d_fast_fwd_op(x_in, k_in, shortcut, int(crop_h), int(crop_w))[0]
    return _HyenaFFTConv2DFastFn.apply(x_in, k_in, shortcut, int(crop_h), int(crop_w))


# =============================================================================
# 2. `HyenaDWConv2D` v3: 1-Launch 3-Stream Sliding Conv + Zero-Barrier 3-Stream `dw`
# =============================================================================
@triton.jit
def _dw2d_qkv_3stream_conv_kernel(
    q_ptr, k_ptr, v_ptr,            # [B * T, H, W, C] contiguous
    w_ptr,                          # [3, 9, C] contiguous
    oq_ptr, ok_ptr, ov_ptr,         # [B * T, H, W, C]
    BT, H, W, C, n_w,
    SIGN: tl.constexpr,             # +1 for fwd, -1 for adjoint dx
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """1-launch 3-stream (Q/K/V) sliding-window `3×3` dwconv2d (`SIGN=+1` fwd / `SIGN=-1` dx)."""
    pid_cw = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_sbt = tl.program_id(2).to(tl.int64)
    nw64 = tl.full((), n_w, tl.int64)
    pid_w = pid_cw % nw64
    pid_c = pid_cw // nw64
    BT64 = tl.full((), BT, tl.int64)
    s = pid_sbt // BT64
    bt = pid_sbt % BT64

    H64 = tl.full((), H, tl.int64)
    W64 = tl.full((), W, tl.int64)
    C64 = tl.full((), C, tl.int64)
    WC64 = W64 * C64

    x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
    y_ptr = tl.where(s == 0, oq_ptr, tl.where(s == 1, ok_ptr, ov_ptr))

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    cm = c_offs < C64
    wb = s * (9 * C64)
    if SIGN == 1:
        w00 = tl.load(w_ptr + wb + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w01 = tl.load(w_ptr + wb + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w02 = tl.load(w_ptr + wb + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w10 = tl.load(w_ptr + wb + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w11 = tl.load(w_ptr + wb + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w12 = tl.load(w_ptr + wb + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w20 = tl.load(w_ptr + wb + 6 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w21 = tl.load(w_ptr + wb + 7 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w22 = tl.load(w_ptr + wb + 8 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
    else:
        w00 = tl.load(w_ptr + wb + 8 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w01 = tl.load(w_ptr + wb + 7 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w02 = tl.load(w_ptr + wb + 6 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w10 = tl.load(w_ptr + wb + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w11 = tl.load(w_ptr + wb + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w12 = tl.load(w_ptr + wb + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w20 = tl.load(w_ptr + wb + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w21 = tl.load(w_ptr + wb + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w22 = tl.load(w_ptr + wb + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

    w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
    wm = w_offs < W64
    iw_m1 = w_offs - 1
    iw_p1 = w_offs + 1
    m_m1 = ((iw_m1 >= 0) & (iw_m1 < W64))[:, None] & cm[None, :]
    m_0 = wm[:, None] & cm[None, :]
    m_p1 = ((iw_p1 >= 0) & (iw_p1 < W64))[:, None] & cm[None, :]
    off_m1 = iw_m1[:, None] * C64 + c_offs[None, :]
    off_0 = w_offs[:, None] * C64 + c_offs[None, :]
    off_p1 = iw_p1[:, None] * C64 + c_offs[None, :]

    h0 = pid_h * BLOCK_H
    h_end = tl.minimum(h0 + BLOCK_H, H64)
    bt_base = bt * H64 * WC64

    if h0 > 0:
        rb = bt_base + (h0 - 1) * WC64
        xm1 = tl.load(x_ptr + rb + off_m1, mask=m_m1, other=0.0).to(tl.float32)
        x0 = tl.load(x_ptr + rb + off_0, mask=m_0, other=0.0).to(tl.float32)
        xp1 = tl.load(x_ptr + rb + off_p1, mask=m_p1, other=0.0).to(tl.float32)
        acc_cur = xm1 * w00[None, :] + x0 * w01[None, :] + xp1 * w02[None, :]
    else:
        acc_cur = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

    for dr in range(0, BLOCK_H):
        r = h0 + dr
        if r < h_end:
            rb = bt_base + r * WC64
            xm1 = tl.load(x_ptr + rb + off_m1, mask=m_m1, other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + rb + off_0, mask=m_0, other=0.0).to(tl.float32)
            xp1 = tl.load(x_ptr + rb + off_p1, mask=m_p1, other=0.0).to(tl.float32)
            if dr > 0:
                y_prev = acc_prev + xm1 * w20[None, :] + x0 * w21[None, :] + xp1 * w22[None, :]
                tl.store(y_ptr + bt_base + (r - 1) * WC64 + off_0, y_prev, mask=m_0)
            acc_prev = acc_cur + xm1 * w10[None, :] + x0 * w11[None, :] + xp1 * w12[None, :]
            acc_cur = xm1 * w00[None, :] + x0 * w01[None, :] + xp1 * w02[None, :]

    if h_end > h0:
        if h_end < H64:
            rb = bt_base + h_end * WC64
            xm1 = tl.load(x_ptr + rb + off_m1, mask=m_m1, other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + rb + off_0, mask=m_0, other=0.0).to(tl.float32)
            xp1 = tl.load(x_ptr + rb + off_p1, mask=m_p1, other=0.0).to(tl.float32)
            acc_prev = acc_prev + xm1 * w20[None, :] + x0 * w21[None, :] + xp1 * w22[None, :]
        tl.store(y_ptr + bt_base + (h_end - 1) * WC64 + off_0, acc_prev, mask=m_0)


@triton.jit
def _dw2d_qkv_3stream_dw_nobarrier_kernel(
    q_ptr, k_ptr, v_ptr,            # [B * T, H, W, C] contiguous
    dq_ptr, dk_ptr, dv_ptr,         # [B * T, H, W, C] contiguous
    dw_part_ptr,                    # [3, B * T, 9, C] FP32
    BT, H, W, C,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """1-launch 3-stream zero-barrier `dw` kernel (ZERO `tl.sum` inside the H/W loops!)."""
    pid_c = tl.program_id(0).to(tl.int64)
    pid_kh = tl.program_id(1).to(tl.int64)
    pid_sbt = tl.program_id(2).to(tl.int64)
    BT64 = tl.full((), BT, tl.int64)
    s = pid_sbt // BT64
    bt = pid_sbt % BT64
    H64 = tl.full((), H, tl.int64)
    W64 = tl.full((), W, tl.int64)
    C64 = tl.full((), C, tl.int64)
    WC64 = W64 * C64

    x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
    dy_ptr = tl.where(s == 0, dq_ptr, tl.where(s == 1, dk_ptr, dv_ptr))

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    cm = c_offs < C64
    bt_base = bt * H64 * WC64

    acc0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

    dh = pid_kh - 1
    r_end = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(H64, H64 - dh))
    r_start = tl.minimum(tl.maximum(tl.full((), 0, tl.int64), -dh), r_end)

    for w0 in range(0, W, BLOCK_W):
        w_offs = tl.full((), 1, tl.int64) * w0 + tl.arange(0, BLOCK_W).to(tl.int64)
        wm = w_offs < W64
        iw_m1 = w_offs - 1
        iw_p1 = w_offs + 1
        m_m1 = ((iw_m1 >= 0) & (iw_m1 < W64))[:, None] & cm[None, :]
        m_0 = wm[:, None] & cm[None, :]
        m_p1 = ((iw_p1 >= 0) & (iw_p1 < W64))[:, None] & cm[None, :]
        off_m1 = iw_m1[:, None] * C64 + c_offs[None, :]
        off_0 = w_offs[:, None] * C64 + c_offs[None, :]
        off_p1 = iw_p1[:, None] * C64 + c_offs[None, :]

        for r in range(r_start, r_end):
            rb_dy = bt_base + r * WC64
            rb_x = bt_base + (r + dh) * WC64
            dy0 = tl.load(dy_ptr + rb_dy + off_0, mask=m_0, other=0.0).to(tl.float32)
            xm1 = tl.load(x_ptr + rb_x + off_m1, mask=m_m1, other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + rb_x + off_0, mask=m_0, other=0.0).to(tl.float32)
            xp1 = tl.load(x_ptr + rb_x + off_p1, mask=m_p1, other=0.0).to(tl.float32)
            acc0 += xm1 * dy0
            acc1 += x0 * dy0
            acc2 += xp1 * dy0

    dw_base = (s * BT64 + bt) * (9 * C64) + (pid_kh * 3) * C64
    tl.store(dw_part_ptr + dw_base + 0 * C64 + c_offs, tl.sum(acc0, axis=0), mask=cm)
    tl.store(dw_part_ptr + dw_base + 1 * C64 + c_offs, tl.sum(acc1, axis=0), mask=cm)
    tl.store(dw_part_ptr + dw_base + 2 * C64 + c_offs, tl.sum(acc2, axis=0), mask=cm)


def _hyena_dwconv2d_qkv_fast_fwd_impl(
    q_blh: torch.Tensor, k_blh: torch.Tensor, v_blh: torch.Tensor, weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, W, C = q_blh.shape
    BT = B * T
    qc, kc, vc = q_blh.contiguous(), k_blh.contiguous(), v_blh.contiguous()
    w_3_9_c = weight.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    oq = torch.empty_like(qc)
    ok = torch.empty_like(kc)
    ov = torch.empty_like(vc)
    BLOCK_H = 16
    BLOCK_W = 32 if W >= 16 else max(16, triton.next_power_of_2(max(W, 1)))
    BLOCK_C = 64
    n_w = triton.cdiv(W, BLOCK_W)
    grid = (triton.cdiv(C, BLOCK_C) * n_w, triton.cdiv(H, BLOCK_H), 3 * BT)
    _dw2d_qkv_3stream_conv_kernel[grid](
        qc, kc, vc, w_3_9_c, oq, ok, ov,
        BT, H, W, C, n_w, SIGN=1, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=2,
    )
    return oq, ok, ov


def _hyena_dwconv2d_qkv_fast_bwd_impl(
    q_blh: torch.Tensor, k_blh: torch.Tensor, v_blh: torch.Tensor, weight: torch.Tensor,
    dq_blh: torch.Tensor, dk_blh: torch.Tensor, dv_blh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, W, C = q_blh.shape
    BT = B * T
    qc, kc, vc = q_blh.contiguous(), k_blh.contiguous(), v_blh.contiguous()
    dqc, dkc, dvc = dq_blh.contiguous(), dk_blh.contiguous(), dv_blh.contiguous()
    w_3_9_c = weight.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    dxq = torch.empty_like(qc)
    dxk = torch.empty_like(kc)
    dxv = torch.empty_like(vc)
    BLOCK_H = 16
    BLOCK_W = 32 if W >= 16 else max(16, triton.next_power_of_2(max(W, 1)))
    BLOCK_C_DX = 64
    n_w = triton.cdiv(W, BLOCK_W)
    grid_dx = (triton.cdiv(C, BLOCK_C_DX) * n_w, triton.cdiv(H, BLOCK_H), 3 * BT)
    _dw2d_qkv_3stream_conv_kernel[grid_dx](
        dqc, dkc, dvc, w_3_9_c, dxq, dxk, dxv,
        BT, H, W, C, n_w, SIGN=-1, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C_DX, num_warps=2,
    )
    BLOCK_C_DW = 128 if C >= 128 else 64
    nw_dw = 4 if BLOCK_C_DW >= 128 else 2
    dw_part = torch.empty((3, BT, 9, C), device=q_blh.device, dtype=torch.float32)
    _dw2d_qkv_3stream_dw_nobarrier_kernel[(triton.cdiv(C, BLOCK_C_DW), 3, 3 * BT)](
        qc, kc, vc, dqc, dkc, dvc, dw_part,
        BT, H, W, C, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C_DW, num_warps=nw_dw,
    )
    dw = dw_part.sum(dim=1).transpose(1, 2).contiguous().view_as(weight).to(dtype=weight.dtype)
    return dxq, dxk, dxv, dw


class _HyenaDWConv2DFastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q_blh, k_blh, v_blh, weight):
        qs, ks, vs = _hyena_dwconv2d_qkv_fast_fwd_impl(q_blh, k_blh, v_blh, weight)
        ctx.save_for_backward(q_blh, k_blh, v_blh, weight)
        return qs, ks, vs

    @staticmethod
    def backward(ctx: Any, dq_blh, dk_blh, dv_blh):
        q_blh, k_blh, v_blh, weight = ctx.saved_tensors
        dq_a = dq_blh if dq_blh is not None else torch.zeros_like(q_blh)
        dk_a = dk_blh if dk_blh is not None else torch.zeros_like(k_blh)
        dv_a = dv_blh if dv_blh is not None else torch.zeros_like(v_blh)
        return _hyena_dwconv2d_qkv_fast_bwd_impl(q_blh, k_blh, v_blh, weight, dq_a, dk_a, dv_a)


@torch.library.custom_op("gb300_wave3::hyena_dwconv2d_qkv_fast_fwd", mutates_args=())
def _hyena_dwconv2d_qkv_fast_fwd_op(
    q_blh: torch.Tensor, k_blh: torch.Tensor, v_blh: torch.Tensor, weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _hyena_dwconv2d_qkv_fast_fwd_impl(q_blh, k_blh, v_blh, weight)


@_hyena_dwconv2d_qkv_fast_fwd_op.register_fake
def _hyena_dwconv2d_qkv_fast_fwd_fake(q_blh, k_blh, v_blh, weight):
    dt = torch.get_autocast_dtype("cuda") if (q_blh.is_cuda and torch.is_autocast_enabled("cuda")) else q_blh.dtype
    return (
        torch.empty(q_blh.shape, device=q_blh.device, dtype=dt),
        torch.empty(k_blh.shape, device=k_blh.device, dtype=dt),
        torch.empty(v_blh.shape, device=v_blh.device, dtype=dt),
    )


@torch.library.custom_op("gb300_wave3::hyena_dwconv2d_qkv_fast_bwd", mutates_args=())
def _hyena_dwconv2d_qkv_fast_bwd_op(
    q_blh: torch.Tensor, k_blh: torch.Tensor, v_blh: torch.Tensor, weight: torch.Tensor,
    dq_blh: torch.Tensor, dk_blh: torch.Tensor, dv_blh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _hyena_dwconv2d_qkv_fast_bwd_impl(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh)


@_hyena_dwconv2d_qkv_fast_bwd_op.register_fake
def _hyena_dwconv2d_qkv_fast_bwd_fake(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh):
    return (
        torch.empty(q_blh.shape, device=q_blh.device, dtype=q_blh.dtype),
        torch.empty(k_blh.shape, device=k_blh.device, dtype=k_blh.dtype),
        torch.empty(v_blh.shape, device=v_blh.device, dtype=v_blh.dtype),
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype),
    )


def _hyena_dwconv2d_fast_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_blh, k_blh, v_blh, weight = inputs
    ctx.save_for_backward(q_blh, k_blh, v_blh, weight)


def _hyena_dwconv2d_fast_bwd(ctx: Any, dq_blh, dk_blh, dv_blh):
    q_blh, k_blh, v_blh, weight = ctx.saved_tensors
    dq_a = dq_blh if dq_blh is not None else torch.zeros_like(q_blh)
    dk_a = dk_blh if dk_blh is not None else torch.zeros_like(k_blh)
    dv_a = dv_blh if dv_blh is not None else torch.zeros_like(v_blh)
    return _hyena_dwconv2d_qkv_fast_bwd_op(q_blh, k_blh, v_blh, weight, dq_a, dk_a, dv_a)


_hyena_dwconv2d_qkv_fast_fwd_op.register_autograd(_hyena_dwconv2d_fast_bwd, setup_context=_hyena_dwconv2d_fast_setup_ctx)


def hyena_dwconv2d_qkv_fast(
    q_blh: torch.Tensor, k_blh: torch.Tensor, v_blh: torch.Tensor, weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in fast row-sliding fwd + fused `dx+dw` bwd `dwconv2d` for Q, K, V."""
    out_dtype = torch.get_autocast_dtype("cuda") if (q_blh.is_cuda and torch.is_autocast_enabled("cuda")) else q_blh.dtype
    qi = q_blh.to(dtype=out_dtype)
    ki = k_blh.to(dtype=out_dtype)
    vi = v_blh.to(dtype=out_dtype)
    if torch.compiler.is_compiling():
        return _hyena_dwconv2d_qkv_fast_fwd_op(qi, ki, vi, weight)
    return _HyenaDWConv2DFastFn.apply(qi, ki, vi, weight)


# --- Order-Independent `HyenaND3D` Wave-3 Post-QKV + Forward Patcher ---
def _hyena_wave3_post_qkv(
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
    """Wave-3 `HyenaND3D` post-QKV path stacking `dwconv2d_fast` + `fused_dw1d_gate` + `fftconv2d_fast`."""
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
            qs, ks, vs = hyena_dwconv2d_qkv_fast(q_proj, k_proj, v_proj, mixer.short_conv.weight)
            z, v = hyena_fused_dw1d_t_inner_gate(
                qs, ks, vs, mixer.short_conv_t.weight, mixer.in_norm_w, mixer.rms_norm_eps, mixer.causal_temporal
            )
        elif mixer.short_conv_mode == "spatial_2d":
            assert mixer.short_conv is not None
            q, k, v = hyena_dwconv2d_qkv_fast(q_proj, k_proj, v_proj, mixer.short_conv.weight)
            z, _, _ = _hyena_inner_gate_fwd_op(q, k, mixer.in_norm_w, mixer.rms_norm_eps)
        elif mixer.short_conv_mode == "3d":
            assert mixer.short_conv is not None
            q, k, v = _hyena_dwconv3d_qkv_fwd_op(q_proj, k_proj, v_proj, mixer.short_conv.weight, mixer.causal_temporal)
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

    if mixer.spatial_temporal_mode != "3d":
        assert mixer.temporal_kernel is not None
        kern_blh, coords = mixer.kernel_gen((1, H, W), conditioning=cond, use_triton=use_triton)
        kern_hw = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2)
        kern_t = mixer.temporal_kernel(T, conditioning=cond, causal=mixer.causal_temporal, out_dtype=z.dtype)
        if use_triton:
            h_hw = hyena_fftconv2d_fast(z, kern_hw, mixer.shortcut, H - 1, W - 1, mixer.save_fft_cache)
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


def _hyena_wave3_forward(
    self: HyenaND3D,
    x: torch.Tensor,
    *,
    grid_thw: tuple[int, int, int] | None = None,
    conditioning: torch.Tensor | None = None,
    prompt_mask: torch.Tensor | None = None,
    z_fg: torch.Tensor | None = None,
) -> torch.Tensor:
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
    out = _hyena_wave3_post_qkv(
        self, x_5d, q_proj, k_proj, v_proj, prompt_mask=prompt_mask, conditioning=conditioning, z_fg=z_fg,
    )
    return out.view(B, T * H * W, self.d_model) if is_flat else out


def patch_hyena_wave3(model: nn.Module) -> int:
    """Patch all `HyenaND3D` modules with Wave-3 zero-HBM-spectra `FFTConv2D` + fused `DWConv2D` + M3 `DW1D+Gate`.

    Order-independent with BOTH `fp8_trunk` (`P0-K3`) AND M3 `patch_hyena_fused_dw1d_gate`!

    bb0530a+ upstream (`hyena_upstream_native_gen10()`): covered by DELEGATION (no lab override; stale lab
    overrides stripped; flags + count kept) so upstream's superset path (`wo_fn`, fused SIREN3, Q3, W10) runs.
    """
    native = hyena_upstream_native_gen10()
    patched = 0
    seen_ids: set[int] = set()
    stack_mods: list[Any] = [model]
    while stack_mods:
        mod = stack_mods.pop()
        if mod is None or id(mod) in seen_ids:
            continue
        seen_ids.add(id(mod))
        kids = getattr(mod, "_modules", None)
        if isinstance(kids, dict):
            for ch in reversed(list(kids.values())):
                if ch is not None and id(ch) not in seen_ids:
                    stack_mods.append(ch)
        if isinstance(mod, HyenaND3D):
            if native:
                # Native check BEFORE the legacy marker (#1378 [P1-5]): strip stale lab overrides first.
                stripped = restore_upstream_hyena_methods(mod)
                if getattr(mod, "_hyena_wave3_patched", False) and not stripped:
                    continue
                mod._hyena_fused_dw1d_gate_patched = True  # type: ignore[attr-defined]
                mod._hyena_wave3_patched = True  # type: ignore[attr-defined]
                mod._hyena_delegated_upstream_native = True  # type: ignore[attr-defined]
                patched += 1
                continue
            if getattr(mod, "_hyena_wave3_patched", False):
                continue
            mod.forward = types.MethodType(_hyena_wave3_forward, mod)  # type: ignore[method-assign]
            mod._forward_from_qkv = types.MethodType(_hyena_wave3_post_qkv, mod)  # type: ignore[attr-defined]
            mod._hyena_fused_dw1d_gate_patched = True  # type: ignore[attr-defined]
            mod._hyena_wave3_patched = True  # type: ignore[attr-defined]
            patched += 1
    return patched


# =============================================================================
# 3. `FastVOSLossV2Wave3`: Striped Pass-1 + Static-Pool `CUDAGraph` Fwd+Bwd
# =============================================================================
_W3_STRIPES: int = 8
_W3_STRIPES_C = tl.constexpr(8)
_HIST_BINS_C = tl.constexpr(2048)
_META_F32_COLS_C = tl.constexpr(24)
_META_I32_COLS_C = tl.constexpr(24)


@triton.jit
def _vos_pass1_wave3_kernel(
    logits_ptr, targets_ptr, pv_ptr, gt_vis_in_ptr, band_out_ptr,
    meta_ptr,
    hist_ohem1_ptr,                 # [N_frames, 8, 2048] int32
    hist_z1_ptr,                    # [N_frames, 8, 2048] int32
    hist_lov_fg_ptr,                # [N_frames, 8, 2048] int32 (8-way striped -> zero contention!)
    hist_lov_bg_ptr,                # [N_frames, 8, 2048] int32 (8-way striped -> zero contention!)
    H, W, T_sub,
    stride_lb, stride_lt, stride_lh, stride_lw,
    stride_tb, stride_tt, stride_th, stride_tw,
    stride_pb, stride_pt, stride_ph, stride_pw,
    pos_w, boundary_w, label_smooth,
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
    """Wave-3 Pass-1: 8-way striped histograms on ALL 4 hist arrays (eliminating 1,800-way Lovász stall!)."""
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

    z = tl.load(l_base + offs_h[:, None] * stride_lh + offs_w[None, :] * stride_lw, mask=in_bounds, other=0.0).to(tl.float32)
    y = tl.load(t_base + offs_h[:, None] * stride_th + offs_w[None, :] * stride_tw, mask=in_bounds, other=0.0).to(tl.float32)

    if HAS_PV:
        p_base = pv_ptr + b * stride_pb + t * stride_pt
        pv = tl.load(p_base + offs_h[:, None] * stride_ph + offs_w[None, :] * stride_pw, mask=in_bounds, other=0.0).to(tl.float32)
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
                nb = tl.load(t_base + nh[:, None] * stride_th + nw[None, :] * stride_tw, mask=n_ok, other=0.0).to(tl.float32)
                if IS_SOFT_TARGETS:
                    nb = tl.where(nb > 0.0, 1.0, 0.0)
                dil = tl.where(n_ok, tl.maximum(dil, nb), dil)
                ero = tl.where(n_ok, tl.minimum(ero, nb), ero)
        band = tl.where(in_bounds, tl.minimum(tl.maximum(dil - ero, 0.0), 1.0), 0.0)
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
    pix_w = (1.0 + boundary_w * band) * pv_eff if NEED_OHEM_BAND else pv_eff
    score_ohem = bce * pix_w
    tl.atomic_add(fs_base + 8, tl.sum(tl.where(in_bounds, score_ohem, 0.0)))
    tl.atomic_add(fs_base + 9, tl.sum(tl.where(in_bounds, pix_w, 0.0)))

    stripe = (pid_x + 3 * pid_y) & (_W3_STRIPES_C - 1)
    h_off = (pid_f * _W3_STRIPES_C + stripe) * _HIST_BINS_C

    if NEED_OHEM_HIST:
        score_ok = is_valid & (score_ohem == score_ohem)
        u_ohem = _nonneg_float_to_u32(tl.where(score_ok, score_ohem, 0.0))
        b1_ohem = tl.minimum(tl.maximum((u_ohem >> 20).to(tl.int32), 0), _HIST_BINS_C - 1)
        tl.atomic_add(hist_ohem1_ptr + h_off + b1_ohem, 1, mask=score_ok)

    if NEED_Z_HIST:
        z_ok = in_bounds & (z == z)
        z_masked = tl.where(is_valid & z_ok, z, -1.0e4)
        b1_z = tl.minimum(tl.maximum((_float_to_mono_u32(z_masked) >> 21).to(tl.int32), 0), _HIST_BINS_C - 1)
        tl.atomic_add(hist_z1_ptr + h_off + b1_z, 1, mask=in_bounds)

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
        tl.atomic_add(hist_lov_fg_ptr + h_off + b_fg, 1, mask=is_fg)
        tl.atomic_add(hist_lov_bg_ptr + h_off + b_bg, 1, mask=is_bg)


@triton.jit
def _vos_resolve_l1_wave3_kernel(
    meta_ptr, imeta_ptr,
    hist_ohem1_ptr, hist_z1_ptr, hist_lov_fg_ptr, hist_lov_bg_ptr,
    ohem_top_frac_ptr, gt_vis_ov_ptr, scale_w_ov_ptr, vf_ptr, sw_ptr,
    HW, T_sub, ohem_min_pixels, k_emp, k_lov_fg, k_lov_bg,
    scale_area_beta, scale_area_ref, scale_area_min, scale_area_max,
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
    """L1 resolver matching 8-way striped OHEM, Z, and Lovász histograms."""
    f = tl.program_id(0)
    b = f // T_sub

    m_base = meta_ptr + f * _META_F32_COLS_C
    i_base = imeta_ptr + f * _META_I32_COLS_C

    fg_area = tl.load(m_base + 0)
    valid_cnt = tl.load(m_base + 1)
    vf = tl.load(vf_ptr + f)
    sw = tl.load(sw_ptr + b)

    if HAS_PV:
        has_vp = tl.where(valid_cnt > 0.0, 1.0, 0.0) * vf
    else:
        has_vp = vf
        valid_cnt = HW.to(tl.float32)
    gt_vis = tl.load(gt_vis_ov_ptr + f) if HAS_GT_VIS_OV else tl.where(fg_area > 0.5, 1.0, 0.0)

    if HAS_SCALE_W_OV:
        scale_w = tl.load(scale_w_ov_ptr + f)
    else:
        if scale_area_beta > 0.0:
            area_frac = tl.maximum(fg_area / tl.maximum(valid_cnt, 1.0), scale_area_min)
            ratio = scale_area_ref / area_frac
            scale_w = tl.minimum(tl.maximum(tl.exp(scale_area_beta * tl.log(tl.maximum(ratio, 1e-12))), 1.0), scale_area_max)
        else:
            scale_w = 1.0

    fw = has_vp * sw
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

        hf_rev = tl.zeros((HIST_BINS,), dtype=tl.int32)
        for s in tl.static_range(0, HIST_STRIPES):
            hf_rev += tl.load(hist_lov_fg_ptr + (f * HIST_STRIPES + s) * HIST_BINS + rev_bins)
        cs_f = tl.cumsum(hf_rev, axis=0)
        best_f_rev = tl.min(tl.where((cs_f >= take_fg) & (take_fg > 0), bins, HIST_BINS), axis=0)
        best_f_rev = tl.where(best_f_rev >= HIST_BINS, HIST_BINS - 1, best_f_rev)
        b1_fg = (HIST_BINS - 1) - best_f_rev
        above_fg = tl.sum(tl.where(bins < best_f_rev, hf_rev, 0))
        tl.store(i_base + 13, b1_fg)
        tl.store(i_base + 14, tl.maximum(take_fg - above_fg, 0))

        hb_rev = tl.zeros((HIST_BINS,), dtype=tl.int32)
        for s in tl.static_range(0, HIST_STRIPES):
            hb_rev += tl.load(hist_lov_bg_ptr + (f * HIST_STRIPES + s) * HIST_BINS + rev_bins)
        cs_b = tl.cumsum(hb_rev, axis=0)
        best_b_rev = tl.min(tl.where((cs_b >= take_bg) & (take_bg > 0), bins, HIST_BINS), axis=0)
        best_b_rev = tl.where(best_b_rev >= HIST_BINS, HIST_BINS - 1, best_b_rev)
        b1_bg = (HIST_BINS - 1) - best_b_rev
        above_bg = tl.sum(tl.where(bins < best_b_rev, hb_rev, 0))
        tl.store(i_base + 16, b1_bg)
        tl.store(i_base + 17, tl.maximum(take_bg - above_bg, 0))


def _vos_pixel_core_v2_wave3_fwd_impl(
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
):
    """Wave-3 `vos_pixel_core_v2_fwd` using 8-way striped histograms on ALL 4 histogram buffers."""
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

        meta = torch.zeros((n_frames, _META_F32_COLS), dtype=torch.float32, device=device)
        imeta = torch.zeros((n_frames, _META_I32_COLS), dtype=torch.int32, device=device)
        band_u8 = (
            torch.empty((n_frames, h, w), dtype=torch.uint8, device=device)
            if compute_band
            else torch.empty((1,), dtype=torch.uint8, device=device)
        )

        # Single int32 histogram workspace allocation (8-way striped on ALL 4 L1 hists!)
        sz_h_ohem1 = (n_frames * _W3_STRIPES * _HIST_BINS) if need_ohem_hist else 0
        sz_h_z1 = (n_frames * _W3_STRIPES * _HIST_BINS) if need_z_hist else 0
        sz_h_lfg = (n_frames * _W3_STRIPES * _HIST_BINS) if need_lov_hist else 0
        sz_h_lbg = (n_frames * _W3_STRIPES * _HIST_BINS) if need_lov_hist else 0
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

        # Pass 1 (Wave-3 8-way striped histograms on ALL 4 hist arrays!)
        _vos_pass1_wave3_kernel[grid_2d](
            logits_sub, targets_sub, pv_ref, gt_vis_pre, band_u8, meta,
            hist_ohem1, hist_z1, hist_lov_fg, hist_lov_bg,
            h, w, t_sub,
            logits_sub.stride(0), logits_sub.stride(1), logits_sub.stride(3), logits_sub.stride(4),
            targets_sub.stride(0), targets_sub.stride(1), targets_sub.stride(3), targets_sub.stride(4),
            pv_ref.stride(0), pv_ref.stride(1), pv_ref.stride(3), pv_ref.stride(4),
            float(ohem_pos_weight), float(boundary_weight), float(ohem_label_smoothing),
            lov_seed_buf,
            HAS_PV=has_pv, COMPUTE_BAND=compute_band, NEED_OHEM_BAND=need_ohem_band,
            NEED_BD_TVERSKY=need_bd_tversky, IS_SOFT_TARGETS=is_soft_targets,
            USE_LABEL_SMOOTH=use_label_smooth, NEED_OHEM_HIST=need_ohem_hist,
            NEED_Z_HIST=need_z_hist, NEED_LOV_HIST=need_lov_hist,
            LOV_ERROR_ORDERED=lovasz_error_ordered, RADIUS=r,
            BLOCK_H=block_h, BLOCK_W=block_w, num_warps=4,
        )

        k_lov_fg = max(1, k_lov // 4) if need_lov_sample else 1
        k_lov_bg = max(1, k_lov // 2) if need_lov_sample else 1
        k_lov_pair = k_lov_fg + k_lov_bg
        k_lov_uni = max(0, k_lov - k_lov_pair) if need_lov_sample else 0

        vf_flat = vf_sub.float().reshape(n_frames).contiguous()
        sw_flat = sw.float().reshape(bsz).contiguous()
        gv_ov_flat = gt_vis_ov.float().reshape(n_frames).contiguous() if has_gt_vis_ov else meta[:, 0]
        sw_ov_flat = scale_w_ov.float().reshape(n_frames).contiguous() if has_scale_w_ov else meta[:, 0]

        _vos_resolve_l1_wave3_kernel[(n_frames,)](
            meta, imeta, hist_ohem1, hist_z1, hist_lov_fg, hist_lov_bg,
            buf_ohem_top_frac, gv_ov_flat, sw_ov_flat, vf_flat, sw_flat,
            hw, t_sub, int(ohem_min_pixels), int(k_emp), int(k_lov_fg), int(k_lov_bg),
            float(scale_area_beta), float(scale_area_ref), float(scale_area_min), float(scale_area_max),
            HAS_PV=has_pv, HAS_GT_VIS_OV=has_gt_vis_ov, HAS_SCALE_W_OV=has_scale_w_ov,
            LIGHTWEIGHT=lightweight, NEED_OHEM_HIST=need_ohem_hist,
            NEED_Z_HIST=need_z_hist, NEED_LOV_HIST=need_lov_hist,
            HIST_BINS=_HIST_BINS, HIST_STRIPES=_W3_STRIPES, MAX_Z_CAND=max_z_cand,
            num_warps=4,
        )

        # Rare narrow-range guard for top_z (2 us early exit on normal frames)
        if need_z_hist:
            _vos_z_refine_l2_hist_kernel[grid_2d](
                logits_sub, pv_ref, imeta, hist_z2, h, w, t_sub,
                logits_sub.stride(0), logits_sub.stride(1), logits_sub.stride(3), logits_sub.stride(4),
                pv_ref.stride(0), pv_ref.stride(1), pv_ref.stride(3), pv_ref.stride(4),
                HAS_PV=has_pv, BLOCK_H=block_h, BLOCK_W=block_w, num_warps=4,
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

        if need_ohem_hist or need_z_hist or need_lov_hist:
            _vos_pass2_ohem_topz_lov_kernel[grid_2d](
                logits_sub, targets_sub, pv_ref, band_u8, meta, imeta,
                hist_ohem2_cnt, hist_ohem2_num, hist_ohem2_den,
                topz_strict_val, topz_strict_idxv, zcand_val, zcand_idxv,
                lov_z, lov_idx_yv,
                h, w, t_sub,
                logits_sub.stride(0), logits_sub.stride(1), logits_sub.stride(3), logits_sub.stride(4),
                targets_sub.stride(0), targets_sub.stride(1), targets_sub.stride(3), targets_sub.stride(4),
                pv_ref.stride(0), pv_ref.stride(1), pv_ref.stride(3), pv_ref.stride(4),
                float(ohem_pos_weight), float(boundary_weight), float(ohem_label_smoothing),
                lov_seed_buf, int(k_emp), int(k_lov),
                HAS_PV=has_pv, NEED_OHEM_BAND=need_ohem_band, IS_SOFT_TARGETS=is_soft_targets,
                USE_LABEL_SMOOTH=use_label_smooth, DO_OHEM=need_ohem_hist,
                DO_TOPZ=need_z_hist, DO_LOV=need_lov_hist,
                LOV_ERROR_ORDERED=lovasz_error_ordered, MAX_Z_CAND=max_z_cand,
                BLOCK_H=block_h, BLOCK_W=block_w, num_warps=4,
            )

        if do_ohem:
            if need_ohem_hist:
                _vos_resolve_ohem_l2_kernel[(n_frames,)](
                    meta, imeta, hist_ohem2_cnt, hist_ohem2_num, hist_ohem2_den,
                    HIST_BINS=_HIST_BINS, num_warps=4,
                )
            else:
                den = meta[:, 9].clamp(min=1.0)
                meta[:, 20] = meta[:, 8] / den
                meta[:, 21] = 1.0
                meta[:, 22] = den

        losses = torch.empty((3,), dtype=torch.float32, device=device)
        _vos_reduce_losses_kernel[(1,)](
            meta, losses, n_frames,
            float(tversky_alpha), float(tversky_beta), float(dice_eps),
            DO_OHEM=do_ohem, DO_TVERSKY=do_tversky, DO_BD_TVERSKY=need_bd_tversky,
            BLOCK_F=triton.next_power_of_2(max(1, n_frames)), num_warps=4,
        )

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

        if do_lovasz and not lightweight:
            if need_lov_hist:
                if k_lov_uni > 0:
                    _vos_lovasz_uni_fill_kernel[(triton.cdiv(k_lov_uni, 256), n_frames)](
                        logits_sub, targets_sub, pv_ref, meta, imeta, lov_z, lov_idx_yv,
                        h, w, t_sub,
                        logits_sub.stride(0), logits_sub.stride(1), logits_sub.stride(3), logits_sub.stride(4),
                        targets_sub.stride(0), targets_sub.stride(1), targets_sub.stride(3), targets_sub.stride(4),
                        pv_ref.stride(0), pv_ref.stride(1), pv_ref.stride(3), pv_ref.stride(4),
                        lov_seed_buf, int(k_lov_pair), int(k_lov_uni), int(k_lov),
                        HAS_PV=has_pv, IS_SOFT_TARGETS=is_soft_targets,
                        LOV_ERROR_ORDERED=lovasz_error_ordered, BLOCK_U=256, num_warps=4,
                    )
            elif need_lov_sample and lov_mode_tile:
                n_th, n_tw = 8, 8
                n_tiles = n_th * n_tw
                k_per_tile = max(1, (k_lov + n_tiles - 1) // n_tiles)
                lov_idx_yv = torch.zeros((n_frames, k_lov), dtype=torch.int32, device=device)
                lov_z = torch.zeros((n_frames, k_lov), dtype=torch.float32, device=device)
                _lovasz_tile_stratified_sample_kernel[(n_tiles, n_frames)](
                    logits_sub, targets_sub, pv_ref, meta, lov_idx_yv, lov_z,
                    h, w, t_sub,
                    logits_sub.stride(0), logits_sub.stride(1), logits_sub.stride(3), logits_sub.stride(4),
                    targets_sub.stride(0), targets_sub.stride(1), targets_sub.stride(3), targets_sub.stride(4),
                    pv_ref.stride(0), pv_ref.stride(1), pv_ref.stride(3), pv_ref.stride(4),
                    lov_seed_buf, n_th, n_tw, k_per_tile, k_lov,
                    HAS_PV=has_pv, IS_SOFT_TARGETS=is_soft_targets, READ_META_VIS=True,
                    BLOCK_PTS=triton.next_power_of_2(k_per_tile), num_warps=4,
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


class _VOSPixelCoreWave3Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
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
    ):
        outputs = _vos_pixel_core_v2_wave3_fwd_impl(
            logits_sub, targets_sub, pv_sub, has_pv, vf_sub, sw, gt_vis_ov, has_gt_vis_ov,
            scale_w_ov, has_scale_w_ov, buf_ohem_top_frac, ohem_min_pixels, ohem_pos_weight,
            ohem_label_smoothing, boundary_weight, boundary_radius, tversky_alpha, tversky_beta,
            dice_eps, empty_topk_pixels, lovasz_num_points, lovasz_error_ordered, scale_area_beta,
            scale_area_ref, scale_area_min, scale_area_max, do_ohem, do_tversky, do_bd_tversky,
            do_topz, do_lovasz, is_soft_targets, lightweight, lov_seed_buf, lov_mode_tile,
        )
        _losses, _top_z, _lov_z, top_z_idxv, lov_idx_yv, meta, imeta, band_u8 = outputs
        ctx.save_for_backward(logits_sub, targets_sub, pv_sub, meta, imeta, band_u8, top_z_idxv, lov_idx_yv)
        ctx.params = (
            has_pv, ohem_pos_weight, ohem_label_smoothing, boundary_weight, boundary_radius,
            tversky_alpha, tversky_beta, dice_eps, do_ohem, do_tversky, do_bd_tversky,
            is_soft_targets, lightweight,
        )
        ctx.mark_non_differentiable(top_z_idxv, lov_idx_yv, meta, imeta, band_u8)
        return outputs

    @staticmethod
    def backward(ctx: Any, grad_losses, grad_top_z, grad_lov_z, *_unused):
        logits_sub, targets_sub, pv_sub, meta, imeta, band_u8, top_z_idxv, lov_idx_yv = ctx.saved_tensors
        (
            has_pv, ohem_pos_weight, ohem_label_smoothing, boundary_weight, boundary_radius,
            tversky_alpha, tversky_beta, dice_eps, do_ohem, do_tversky, do_bd_tversky,
            is_soft_targets, lightweight,
        ) = ctx.params
        gl = grad_losses if grad_losses is not None else torch.zeros((3,), dtype=torch.float32, device=logits_sub.device)
        has_gtz = grad_top_z is not None
        gtz = grad_top_z if has_gtz else logits_sub.new_empty(0, dtype=torch.float32)
        has_glz = grad_lov_z is not None
        glz = grad_lov_z if has_glz else logits_sub.new_empty(0, dtype=torch.float32)
        d_logits = _vos_pixel_core_v2_bwd_impl(
            gl, gtz, has_gtz, glz, has_glz,
            logits_sub, targets_sub, pv_sub, has_pv, meta, imeta, band_u8, top_z_idxv, lov_idx_yv,
            ohem_pos_weight, ohem_label_smoothing, boundary_weight, boundary_radius,
            tversky_alpha, tversky_beta, dice_eps,
            do_ohem, do_tversky, do_bd_tversky, is_soft_targets, lightweight,
        )
        return (d_logits,) + (None,) * 34


class _VOSLossCUDAGraphEntry:
    """Single captured fwd+bwd CUDA Graph pair sharing a dedicated graph memory pool."""
    __slots__ = (
        "pool", "fwd_graph", "bwd_graph",
        "s_logits", "s_targets", "s_occ", "s_auxs", "s_vf", "s_ign", "s_sw",
        "s_total_loss", "s_metrics_vec", "s_gt_vis_prop",
        "s_dloss", "s_g_logits", "s_g_occ", "s_g_auxs",
        "req_logits", "req_occ", "req_auxs",
        "_inflight_ref",
    )

    def __init__(self, **kwargs: Any) -> None:
        self._inflight_ref: weakref.ReferenceType[torch.Tensor] | None = None
        for k, v in kwargs.items():
            setattr(self, k, v)

    def is_in_flight(self) -> bool:
        return self._inflight_ref is not None and self._inflight_ref() is not None


class _Wave3InflightTok:
    __slots__ = ("__weakref__",)


class _Wave3InflightSentinelTensor(torch.Tensor):
    """0-byte saved-for-backward sentinel whose `_tok` survives `saved_tensors_hooks(lambda t: t.detach(), ...)` (`#1700-5a`)
    while releasing synchronously in C++ `PyNode::release_variables()` at the end of `backward(retain_graph=False)` (`#1668-2`)."""

    @staticmethod
    def __new__(cls, tok: _Wave3InflightTok) -> "_Wave3InflightSentinelTensor":
        with torch.inference_mode(False):
            base = torch.empty((0,), dtype=torch.uint8)
        t = torch.Tensor._make_subclass(cls, base, False)
        t._tok = tok  # type: ignore[attr-defined]
        return t

    @staticmethod
    def _find_tok(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return getattr(obj, "_tok", None)
        if isinstance(obj, (tuple, list)):
            for x in obj:
                t = _Wave3InflightSentinelTensor._find_tok(x)
                if t is not None:
                    return t
        elif isinstance(obj, dict):
            for x in obj.values():
                t = _Wave3InflightSentinelTensor._find_tok(x)
                if t is not None:
                    return t
        return None

    @staticmethod
    def _stamp_tok(obj: Any, tok: Any) -> None:
        if isinstance(obj, torch.Tensor):
            obj._tok = tok  # type: ignore[attr-defined]
        elif isinstance(obj, (tuple, list)):
            for x in obj:
                _Wave3InflightSentinelTensor._stamp_tok(x, tok)

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kw = {} if kwargs is None else kwargs
        res = super().__torch_function__(func, types, args, kw)
        tok = cls._find_tok(args)
        if tok is None and kw:
            tok = cls._find_tok(kw)
        if tok is not None:
            cls._stamp_tok(res, tok)
            if args and isinstance(args[0], torch.Tensor):
                cls._stamp_tok(args[0], tok)
            if "out" in kw:
                cls._stamp_tok(kw["out"], tok)
        return res


class _VOSLossCUDAGraphReplayFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        entry: _VOSLossCUDAGraphEntry,
        logits: torch.Tensor,
        targets: torch.Tensor,
        occ: torch.Tensor | None,
        vf: torch.Tensor | None,
        ign: torch.Tensor | None,
        sw: torch.Tensor | None,
        *auxs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            entry.s_logits.copy_(logits)
            entry.s_targets.copy_(targets)
            if occ is not None and entry.s_occ is not None:
                entry.s_occ.copy_(occ)
            if vf is not None and entry.s_vf is not None:
                entry.s_vf.copy_(vf)
            if ign is not None and entry.s_ign is not None:
                entry.s_ign.copy_(ign)
            if sw is not None and entry.s_sw is not None:
                entry.s_sw.copy_(sw)
            for s_a, a in zip(entry.s_auxs, auxs):
                s_a.copy_(a)
        entry.fwd_graph.replay()
        tok = _Wave3InflightTok()
        sentinel = _Wave3InflightSentinelTensor(tok)
        ctx.save_for_backward(sentinel)
        entry._inflight_ref = weakref.ref(tok)
        del sentinel, tok
        ctx.entry = entry
        ctx.n_aux = len(auxs)
        out_loss = entry.s_total_loss.clone()
        out_metrics = entry.s_metrics_vec.clone()
        out_gt_vis = entry.s_gt_vis_prop.clone()
        ctx.mark_non_differentiable(out_metrics, out_gt_vis)
        return out_loss, out_metrics, out_gt_vis

    @staticmethod
    def backward(ctx: Any, dloss: torch.Tensor | None, _dm: Any, _dgv: Any):
        entry: _VOSLossCUDAGraphEntry = ctx.entry
        with torch.no_grad():
            if dloss is None:
                entry.s_dloss.zero_()
            else:
                entry.s_dloss.copy_(dloss)
        entry.bwd_graph.replay()
        g_logits = entry.s_g_logits.clone() if entry.req_logits else None
        g_occ = entry.s_g_occ.clone() if (entry.req_occ and entry.s_g_occ is not None) else None
        g_auxs = tuple(
            (g.clone() if req else None)
            for g, req in zip(entry.s_g_auxs, entry.req_auxs)
        )
        return (None, g_logits, None, g_occ, None, None, None) + g_auxs


class FastVOSLossV2Wave3(FusedVOSLossV2):
    """Wave-3 `FusedVOSLossV2`: 8-way striped Pass-1 + bounded Static-Pool `CUDAGraph` fwd+bwd.

    Beats `CompilableVOSLoss` (`2.79 ms / 276 MiB @ 512²`) on BOTH latency (`~1.2 ms`) AND VRAM
    (`< 85 MiB`) while preserving 100% lossless parity, dynamic 0-D buffer annealing (`ohem_top_frac`,
    `lovasz_weight`, `aux_weight`, etc. without recapture!), fresh on-GPU Philox Lovász sampling,
    `torch.compile(fullgraph=True)` compatibility, and automatic eager fallback on val/eval shapes.
    """

    def __init__(
        self,
        *args: Any,
        use_cudagraph: bool = True,
        max_graph_entries: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._use_cudagraph: bool = bool(use_cudagraph)
        self._max_graph_entries: int = max(1, int(max_graph_entries))
        self._cg_cache: OrderedDict[tuple[Any, ...], _VOSLossCUDAGraphEntry] = OrderedDict()
        self._cg_capture_count: int = 0

    def clear_graphs(self) -> None:
        """Release all captured CUDA Graphs and their memory pools (e.g. on stage switch)."""
        self._cg_cache.clear()

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        ret = super()._apply(fn, recurse=recurse)
        if "_cg_cache" in self.__dict__:
            self._cg_cache.clear()
        return ret

    def __getstate__(self) -> dict[str, Any]:
        # Never pickle/deepcopy captured `torch.cuda.CUDAGraph` pools (`#1668-2`) or bound `_compiled_call_impl` (`#1845-4a`).
        state = dict(self.__dict__)
        state.pop("_compiled_call_impl", None)
        state["_cg_cache"] = OrderedDict()
        state["_cg_capture_count"] = 0
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        if not isinstance(self.__dict__.get("_cg_cache"), OrderedDict):
            self._cg_cache = OrderedDict()
        if "_cg_capture_count" not in self.__dict__:
            self._cg_capture_count = 0

    def __copy__(self) -> Any:
        cp = super().__copy__()
        object.__setattr__(cp, "_cg_cache", OrderedDict())
        object.__setattr__(cp, "_cg_capture_count", 0)
        return cp

    def _replicate_for_data_parallel(self) -> Any:
        replica = super()._replicate_for_data_parallel()
        object.__setattr__(replica, "_cg_cache", OrderedDict())
        object.__setattr__(replica, "_cg_capture_count", 0)
        return replica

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
        """Uses Wave-3 8-way striped Pass-1 in eager/CUDAGraph mode; base custom_op under torch.compile."""
        if torch.compiler.is_compiling() or self.lovasz_mode == "ref":
            return super()._fused_mask_loss_v2_impl(
                logits_sub, targets_sub, pv_sub, vf_sub, sw,
                gt_vis_override=gt_vis_override, scale_w_override=scale_w_override,
                is_soft_targets=is_soft_targets, lightweight=lightweight,
                need_topz_for_joint=need_topz_for_joint,
            )

        bsz, t_sub, _, h, w = logits_sub.shape
        device = logits_sub.device
        zero = logits_sub.sum(dtype=torch.float32) * 0.0
        if t_sub == 0:
            return zero, zero, zero, zero, zero, zero, None, None, None, None, None, None

        has_pv = pv_sub is not None
        has_gt_vis_ov = gt_vis_override is not None
        has_scale_w_ov = scale_w_override is not None
        empty_t = torch.empty((1,), dtype=torch.float32, device=device)

        do_ohem = bool(self.__dict__.get("_en_ohem_weight", self.ohem_weight > 0.0))
        do_tversky = bool(self.__dict__.get("_en_tversky_weight", self.tversky_weight > 0.0))
        do_bd_tversky = (not lightweight) and self._en_boundary_tversky_weight
        do_empty = self._en_empty_max_logit_weight
        do_topz = do_empty or need_topz_for_joint
        do_lovasz = (not lightweight) and self._en_lovasz_weight
        lov_seed_buf = self._advance_lov_seed(device)
        eff_opw, eff_ols, eff_bdw, eff_sab = self._eff_wave3_modifiers()

        losses, top_z, lov_z, top_z_idxv, lov_idx_yv, meta, _imeta, _band_u8 = _VOSPixelCoreWave3Fn.apply(
            logits_sub,
            targets_sub,
            pv_sub if has_pv else empty_t,
            has_pv,
            vf_sub,
            sw,
            gt_vis_override if has_gt_vis_ov else empty_t,
            has_gt_vis_ov,
            scale_w_override if has_scale_w_ov else empty_t,
            has_scale_w_ov,
            self._get_buf("ohem_top_frac", device),
            int(self.ohem_min_pixels),
            eff_opw,
            eff_ols,
            eff_bdw,
            int(self.boundary_radius),
            float(self.tversky_alpha),
            float(self.tversky_beta),
            float(self.dice_eps),
            int(self.empty_topk_pixels),
            int(self.lovasz_num_points),
            bool(self.lovasz_error_ordered),
            eff_sab,
            float(self.scale_area_ref),
            float(self.scale_area_min),
            float(self.scale_area_max),
            do_ohem,
            do_tversky,
            do_bd_tversky,
            do_topz,
            do_lovasz,
            bool(is_soft_targets),
            bool(lightweight),
            lov_seed_buf,
            self.lovasz_mode == "tile_stratified",
        )

        loss_ohem = losses[0]
        loss_tversky = losses[1]
        loss_bd_tversky = losses[2]

        gt_vis = meta[:, 12].reshape(bsz, t_sub)
        scale_w = meta[:, 13].reshape(bsz, t_sub)
        fw = meta[:, 15].reshape(bsz, t_sub)
        vis_fw = meta[:, 16].reshape(bsz, t_sub)
        emp_fw = meta[:, 17].reshape(bsz, t_sub)
        fw_sum = fw.sum().clamp(min=1.0)
        vis_sum_raw = vis_fw.sum()
        vis_fw_sum = vis_sum_raw.clamp(min=1.0)
        any_vis = (vis_sum_raw > 0.0).float()
        any_emp = (emp_fw.sum() > 0.0).float()

        if do_lovasz:
            frame_lov = _VOSSymLovaszPackedFn.apply(lov_z, lov_idx_yv).reshape(bsz, t_sub)
            loss_lovasz = (frame_lov * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_lovasz = zero

        if do_empty:
            frame_empty = F.softplus(top_z + float(self.empty_max_logit_margin)).mean(dim=-1).reshape(bsz, t_sub)
            loss_empty = (frame_empty * emp_fw).sum() / fw_sum * any_emp
        else:
            loss_empty = zero

        total = (
            (float(self.ohem_weight) if do_ohem else 0.0) * loss_ohem
            + self._get_buf("lovasz_weight", device) * loss_lovasz
            + (float(self.tversky_weight) if do_tversky else 0.0) * loss_tversky
            + self._get_buf("boundary_tversky_weight", device) * loss_bd_tversky
            + self._get_buf("empty_max_logit_weight", device) * loss_empty
        )
        return (
            loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky,
            top_z if do_topz else None,
            top_z_idxv if do_topz else None,
            gt_vis, scale_w, fw, emp_fw,
        )

    def _pixel_occ_aux_core(
        self,
        logits_in: torch.Tensor,
        targets_in: torch.Tensor,
        occ_logits: torch.Tensor | None,
        vf_in: torch.Tensor | None,
        ign_in: torch.Tensor | None,
        sw_in: torch.Tensor | None,
        aux_list: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-tensor pixel + recon + occ + joint_empty + aux core (0 `.item()` calls -> CUDAGraph safe!)."""
        bsz, t_len, _, h, w = logits_in.shape
        device = logits_in.device

        vf = torch.ones((bsz, t_len), dtype=torch.float32, device=device) if vf_in is None else vf_in.to(device=device, dtype=torch.float32)
        if ign_in is None:
            ign_full = None
            pv = None
        else:
            ign = ign_in.to(device=device, dtype=torch.float32)
            if ign.ndim == 4:
                ign = ign.unsqueeze(2)
            if ign.shape[-2:] != (h, w):
                ign = F.interpolate(ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]), size=(h, w), mode="nearest").reshape(bsz, t_len, 1, h, w)
            ign_full = ign.clamp(0.0, 1.0)
            pv = (1.0 - ign_full) * vf.view(bsz, t_len, 1, 1, 1)

        sw = torch.ones((bsz,), dtype=torch.float32, device=device) if sw_in is None else sw_in.to(device=device, dtype=torch.float32)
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
        (
            prop_bf, prop_lovasz, prop_dice, prop_empty, prop_total, prop_bd_tversky,
            top_z, top_z_idxv, gt_vis_prop, scale_w_prop, fw_prop, emp_fw_prop,
        ) = self._fused_mask_loss_v2_impl(
            logits_prop, targets_prop, pv_prop, vf[:, 1:], sw,
            is_soft_targets=False, lightweight=False, need_topz_for_joint=need_joint_empty,
        )
        assert gt_vis_prop is not None and fw_prop is not None and emp_fw_prop is not None
        total_loss = prop_total

        if bool(self.__dict__.get("_en_prompt_recon_weight", self.prompt_recon_weight > 0.0)):
            recon_loss = self._lightweight_mask_loss_v2(
                logits_in[:, :1], targets_in[:, :1], pv_t0, vf[:, :1], sw, is_soft_targets=False,
            )
            total_loss = total_loss + self.prompt_recon_weight * recon_loss
        else:
            recon_loss = zero

        if occ_sub is not None and bool(self.__dict__.get("_en_occ_weight", self.occ_weight > 0.0)):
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

        if need_joint_empty:
            assert occ_sub is not None and top_z is not None and top_z_idxv is not None
            fw_je_sum = fw_prop.sum().clamp(min=1.0)
            any_emp_je = (emp_fw_prop.sum() > 0.0).float()
            top_z_vld = ((top_z_idxv & 0x40000000) != 0).float() if pv_prop is not None else None
            joint_empty_loss = compute_joint_empty_from_top_z(
                top_z, top_z_vld, occ_sub, emp_fw_prop, fw_je_sum, any_emp_je,
                margin=self.empty_max_logit_margin,
            )
            total_loss = total_loss + self._get_buf("joint_empty_weight", device) * joint_empty_loss
        else:
            joint_empty_loss = zero

        aux_loss_total = zero
        if aux_list and self._en_aux_weight:
            n_aux = len(aux_list)
            ign_prop = None if ign_full is None else ign_full[:, 1:].contiguous()
            targets_prop_f32: torch.Tensor | None = None
            for aux in aux_list:
                aux_in = aux.unsqueeze(2) if aux.ndim == 4 else aux
                aux_prop = aux_in[:, 1:]
                ha, wa = aux_prop.shape[-2], aux_prop.shape[-1]
                if self.aux_native_res and (ha, wa) != (h, w):
                    if targets_prop_f32 is None:
                        targets_prop_f32 = targets_prop.float().contiguous()
                    t_aux, ign_aux = self._downsample_for_aux(targets_prop_f32, ign_prop, ha, wa)
                    pv_aux = None if ign_aux is None else (1.0 - ign_aux) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                    a_loss = self._lightweight_mask_loss_v2(
                        aux_prop, t_aux, pv_aux, vf[:, 1:], sw,
                        gt_vis_override=gt_vis_prop, scale_w_override=scale_w_prop, is_soft_targets=True,
                    )
                else:
                    if (ha, wa) != (h, w):
                        b_a, t_a, c_a = aux_prop.shape[:3]
                        aux_prop = F.interpolate(
                            aux_prop.float().reshape(b_a * t_a, c_a, ha, wa),
                            size=(h, w), mode="bilinear", align_corners=False,
                        ).reshape(b_a, t_a, c_a, h, w)
                    a_loss = self._fused_mask_loss_v2_impl(
                        aux_prop, targets_prop, pv_prop, vf[:, 1:], sw,
                        gt_vis_override=gt_vis_prop, scale_w_override=scale_w_prop,
                        is_soft_targets=False, lightweight=False, need_topz_for_joint=False,
                    )[4]
                aux_loss_total = aux_loss_total + (a_loss / float(n_aux))
            total_loss = total_loss + self._get_buf("aux_weight", device) * aux_loss_total

        metrics_vec = torch.stack((
            prop_bf.detach(),
            prop_lovasz.detach(),
            prop_dice.detach(),
            prop_bd_tversky.detach(),
            prop_empty.detach(),
            occ_loss.detach(),
            joint_empty_loss.detach(),
            recon_loss.detach(),
            aux_loss_total.detach(),
        ))
        return total_loss, metrics_vec, gt_vis_prop.detach()

    def _eff_wave3_modifiers(self) -> tuple[float, float, float, float]:
        """Effective `(ohem_pos_weight, ohem_label_smoothing, boundary_weight, scale_area_beta)` honoring `_en_*` (#1644-1)."""
        return (
            float(self.ohem_pos_weight) if bool(self.__dict__.get("_en_ohem_pos_weight_ne1", True)) else 1.0,
            float(self.ohem_label_smoothing) if bool(self.__dict__.get("_en_ohem_label_smoothing", True)) else 0.0,
            float(self.boundary_weight) if bool(self.__dict__.get("_en_boundary_weight", True)) else 0.0,
            float(self.scale_area_beta) if bool(self.__dict__.get("_en_scale_area_beta", True)) else 0.0,
        )

    def _get_or_capture_graph(
        self,
        key: tuple[Any, ...],
        logits_in: torch.Tensor,
        targets_in: torch.Tensor,
        occ_logits: torch.Tensor | None,
        vf_in: torch.Tensor | None,
        ign_in: torch.Tensor | None,
        sw_in: torch.Tensor | None,
        aux_list: tuple[torch.Tensor, ...],
    ) -> _VOSLossCUDAGraphEntry:
        entry = self._cg_cache.get(key)
        if entry is not None:
            self._cg_cache.move_to_end(key)
            return entry

        while len(self._cg_cache) >= self._max_graph_entries:
            self._cg_cache.popitem(last=False)

        device = logits_in.device
        req_logits = bool(logits_in.requires_grad)
        req_occ = bool(
            occ_logits is not None
            and occ_logits.requires_grad
            and (bool(self.__dict__.get("_en_occ_weight", self.occ_weight > 0.0)) or self._en_joint_empty_weight)
        )
        req_auxs = tuple(bool(a.requires_grad and self._en_aux_weight) for a in aux_list)

        s_logits = logits_in.detach().contiguous().clone().requires_grad_(req_logits)
        s_targets = targets_in.detach().contiguous().clone()
        s_occ = occ_logits.detach().contiguous().clone().requires_grad_(req_occ) if occ_logits is not None else None
        s_vf = vf_in.detach().contiguous().clone() if vf_in is not None else None
        s_ign = ign_in.detach().contiguous().clone() if ign_in is not None else None
        s_sw = sw_in.detach().contiguous().clone() if sw_in is not None else None
        s_auxs = tuple(a.detach().contiguous().clone().requires_grad_(req) for a, req in zip(aux_list, req_auxs))
        s_dloss = torch.ones((), device=device, dtype=torch.float32)

        diff_inputs: list[torch.Tensor] = []
        if req_logits:
            diff_inputs.append(s_logits)
        if req_occ and s_occ is not None:
            diff_inputs.append(s_occ)
        for s_a, req in zip(s_auxs, req_auxs):
            if req:
                diff_inputs.append(s_a)

        s_g_logits = torch.zeros_like(s_logits) if req_logits else None
        s_g_occ = torch.zeros_like(s_occ) if (req_occ and s_occ is not None) else None
        s_g_auxs = tuple(torch.zeros_like(s_a) if req else None for s_a, req in zip(s_auxs, req_auxs))
        dst_grads: list[torch.Tensor] = []
        if s_g_logits is not None:
            dst_grads.append(s_g_logits)
        if s_g_occ is not None:
            dst_grads.append(s_g_occ)
        for g in s_g_auxs:
            if g is not None:
                dst_grads.append(g)

        # Preserve `_buf_lov_seed` across warmup+capture so replay #1 advances by the exact same +1000003 as eager!
        seed_snapshot = self._buf_lov_seed.detach().clone()

        # Warmup on side stream before CUDAGraph capture (prevents JIT / allocator capture traps)
        cap_stream = torch.cuda.Stream(device=device)
        cur_stream = torch.cuda.current_stream(device=device)
        cap_stream.wait_stream(cur_stream)
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                with torch.enable_grad():
                    w_loss, _w_m, _w_gv = self._pixel_occ_aux_core(
                        s_logits, s_targets, s_occ, s_vf, s_ign, s_sw, s_auxs
                    )
                    if diff_inputs:
                        w_gs = torch.autograd.grad(
                            w_loss, diff_inputs, grad_outputs=s_dloss, allow_unused=True
                        )
                        for dst, g in zip(dst_grads, w_gs):
                            if g is not None:
                                dst.copy_(g)
                            else:
                                dst.zero_()
                del w_loss
        cap_stream.synchronize()

        pool = torch.cuda.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()

        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(fwd_graph, pool=pool, stream=cap_stream):
                with torch.enable_grad():
                    s_total_loss, s_metrics_vec, s_gt_vis_prop = self._pixel_occ_aux_core(
                        s_logits, s_targets, s_occ, s_vf, s_ign, s_sw, s_auxs
                    )
            with torch.cuda.graph(bwd_graph, pool=pool, stream=cap_stream):
                if diff_inputs:
                    b_gs = torch.autograd.grad(
                        s_total_loss,
                        diff_inputs,
                        grad_outputs=s_dloss,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    for dst, g in zip(dst_grads, b_gs):
                        if g is not None:
                            dst.copy_(g)
                        else:
                            dst.zero_()
        cap_stream.synchronize()
        self._buf_lov_seed.copy_(seed_snapshot)

        # Detach captured output handles so C++ autograd graph is released cleanly!
        s_total_loss_det = s_total_loss.detach()
        del s_total_loss

        entry = _VOSLossCUDAGraphEntry(
            pool=pool,
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            s_logits=s_logits,
            s_targets=s_targets,
            s_occ=s_occ,
            s_auxs=s_auxs,
            s_vf=s_vf,
            s_ign=s_ign,
            s_sw=s_sw,
            s_total_loss=s_total_loss_det,
            s_metrics_vec=s_metrics_vec.detach(),
            s_gt_vis_prop=s_gt_vis_prop.detach(),
            s_dloss=s_dloss,
            s_g_logits=s_g_logits,
            s_g_occ=s_g_occ,
            s_g_auxs=s_g_auxs,
            req_logits=req_logits,
            req_occ=req_occ,
            req_auxs=req_auxs,
        )
        self._cg_cache[key] = entry
        self._cg_capture_count += 1
        return entry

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
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _loss_ckpt_active_frame

        can_cg = (
            self._use_cudagraph
            and self.training
            and self.loss_version == "v2"
            and mask_logits.is_cuda
            and self.lovasz_mode != "ref"
            and (not torch.compiler.is_compiling())
            and (
                getattr(
                    getattr(getattr(torch, "_dynamo", None), "eval_frame", None),
                    "_stance",
                    None,
                )
                is None
                or getattr(torch._dynamo.eval_frame._stance, "stance", "default") != "force_eager"
            )
            and (not torch.cuda.is_current_stream_capturing())
            and torch.is_grad_enabled()
            and (_loss_ckpt_active_frame()[0] is None)
        )
        if not can_cg:
            return super().forward(
                mask_logits, target_masks,
                occ_logits=occ_logits, valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask, sample_weights=sample_weights,
                aux_mask_logits=aux_mask_logits, corr_aux_dict=corr_aux_dict,
                corr_aux_weight=corr_aux_weight, point_logits=point_logits,
                point_coords=point_coords, point_valid=point_valid,
                pointrend_weight=pointrend_weight, return_metrics=return_metrics,
            )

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
            if t_len <= 1:
                return super().forward(
                    mask_logits, target_masks,
                    occ_logits=occ_logits, valid_frame_mask=valid_frame_mask,
                    ignore_pixel_mask=ignore_pixel_mask, sample_weights=sample_weights,
                    aux_mask_logits=aux_mask_logits, corr_aux_dict=corr_aux_dict,
                    corr_aux_weight=corr_aux_weight, point_logits=point_logits,
                    point_coords=point_coords, point_valid=point_valid,
                    pointrend_weight=pointrend_weight, return_metrics=return_metrics,
                )

            aux_tuple = tuple(aux_mask_logits) if aux_mask_logits else ()
            eff_opw_k, eff_ols_k, eff_bdw_k, eff_sab_k = self._eff_wave3_modifiers()
            key = (
                logits_in.device,
                tuple(logits_in.shape), logits_in.dtype, bool(logits_in.requires_grad),
                targets_in.dtype,
                None if occ_logits is None else (tuple(occ_logits.shape), occ_logits.dtype, bool(occ_logits.requires_grad)),
                tuple((tuple(a.shape), a.dtype, bool(a.requires_grad)) for a in aux_tuple),
                None if valid_frame_mask is None else (tuple(valid_frame_mask.shape), valid_frame_mask.dtype),
                None if ignore_pixel_mask is None else (tuple(ignore_pixel_mask.shape), ignore_pixel_mask.dtype),
                None if sample_weights is None else (tuple(sample_weights.shape), sample_weights.dtype),
                # Static non-buffered hyperparameters & enable flags (annealed positive weights update in-place -> 0 recapture!)
                self.lovasz_mode, self.aux_native_res,
                float(self.ohem_weight), float(self.tversky_weight),
                float(self.occ_weight), float(self.prompt_recon_weight),
                eff_bdw_k, eff_opw_k, eff_ols_k, eff_sab_k,
                int(self.ohem_min_pixels), int(self.boundary_radius),
                float(self.tversky_alpha), float(self.tversky_beta), float(self.dice_eps),
                int(self.empty_topk_pixels), int(self.lovasz_num_points), bool(self.lovasz_error_ordered),
                float(self.scale_area_ref), float(self.scale_area_min), float(self.scale_area_max),
                float(self.empty_max_logit_margin),
                self._en_boundary_tversky_weight, self._en_empty_max_logit_weight,
                self._en_lovasz_weight, self._en_joint_empty_weight,
                self._en_aux_weight, self._en_occ_pos_weight_ne1, self._en_occ_focal_gamma,
                bool(self.__dict__.get("_en_ohem_weight", self.ohem_weight > 0.0)),
                bool(self.__dict__.get("_en_tversky_weight", self.tversky_weight > 0.0)),
                bool(self.__dict__.get("_en_prompt_recon_weight", self.prompt_recon_weight > 0.0)),
                bool(self.__dict__.get("_en_occ_weight", self.occ_weight > 0.0)),
            )

            cached_entry = self._cg_cache.get(key)
            if cached_entry is not None and cached_entry.is_in_flight():
                # Another forward using this static graph entry has not yet run `.backward()` (e.g. `(l1 + l2).backward()`):
                # run eager Wave-3 Triton so `l1`'s static pool tensors and cloned weights remain isolated (#1646-2).
                return super().forward(
                    mask_logits, target_masks,
                    occ_logits=occ_logits, valid_frame_mask=valid_frame_mask,
                    ignore_pixel_mask=ignore_pixel_mask, sample_weights=sample_weights,
                    aux_mask_logits=aux_mask_logits, corr_aux_dict=corr_aux_dict,
                    corr_aux_weight=corr_aux_weight, point_logits=point_logits,
                    point_coords=point_coords, point_valid=point_valid,
                    pointrend_weight=pointrend_weight, return_metrics=return_metrics,
                )

            entry = self._get_or_capture_graph(
                key, logits_in, targets_in, occ_logits,
                valid_frame_mask, ignore_pixel_mask, sample_weights, aux_tuple,
            )
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                total_loss, metrics_vec, gt_vis_prop = _VOSLossCUDAGraphReplayFn.apply(
                    entry, logits_in, targets_in, occ_logits,
                    valid_frame_mask, ignore_pixel_mask, sample_weights, *aux_tuple,
                )

            device = logits_in.device
            zero = total_loss.detach() * 0.0
            sticky_gates = bool(self.__dict__.get("_sticky_enable_gates", False))
            # Optional external corr_aux & PointRend outside pixel CUDAGraph (dynamic dicts / coords!)
            if sticky_gates and corr_aux_weight is not None and float(corr_aux_weight) > 0.0:
                object.__setattr__(self, "_en_corr_aux_weight", True)
            use_corr = bool(corr_aux_dict) and (
                self._en_corr_aux_weight
                if sticky_gates
                else (
                    (corr_aux_weight is not None and float(corr_aux_weight) > 0.0)
                    or (corr_aux_weight is None and self._en_corr_aux_weight)
                )
            )
            if use_corr:
                assert corr_aux_dict is not None
                vf_c = (
                    torch.ones((bsz, t_len - 1), dtype=torch.float32, device=device)
                    if valid_frame_mask is None
                    else valid_frame_mask.to(device=device, dtype=torch.float32)[:, 1:]
                )
                sw_c = (
                    torch.ones((bsz,), dtype=torch.float32, device=device)
                    if sample_weights is None
                    else sample_weights.to(device=device, dtype=torch.float32)
                )
                corr_aux_loss = compute_corr_aux_loss(
                    corr_aux_dict, targets_in.float(), gt_vis_prop,
                    valid_frame_mask=vf_c, sample_weights=sw_c, dice_eps=self.dice_eps,
                )
                eff_cw = (
                    torch.tensor(float(max(0.0, corr_aux_weight)), dtype=torch.float32, device=device)
                    if corr_aux_weight is not None
                    else self._get_buf("corr_aux_weight", device)
                )
                total_loss = total_loss + eff_cw * corr_aux_loss
            else:
                corr_aux_loss = zero

            if sticky_gates and pointrend_weight is not None and float(pointrend_weight) > 0.0:
                object.__setattr__(self, "_en_pointrend_weight", True)
            use_pr = (point_logits is not None) and (point_coords is not None) and (
                self._en_pointrend_weight
                if sticky_gates
                else (
                    (pointrend_weight is not None and float(pointrend_weight) > 0.0)
                    or (pointrend_weight is None and self._en_pointrend_weight)
                )
            )
            if use_pr:
                assert point_logits is not None and point_coords is not None
                vf_p = (
                    torch.ones((bsz, t_len - 1), dtype=torch.float32, device=device)
                    if valid_frame_mask is None
                    else valid_frame_mask.to(device=device, dtype=torch.float32)[:, 1:]
                )
                sw_p = (
                    torch.ones((bsz,), dtype=torch.float32, device=device)
                    if sample_weights is None
                    else sample_weights.to(device=device, dtype=torch.float32)
                )
                ign_p = None
                if ignore_pixel_mask is not None:
                    ig = ignore_pixel_mask.to(device=device, dtype=torch.float32)
                    if ig.ndim == 4:
                        ig = ig.unsqueeze(2)
                    if ig.shape[-2:] != (h, w):
                        ig = F.interpolate(ig.reshape(bsz * t_len, 1, ig.shape[-2], ig.shape[-1]), size=(h, w), mode="nearest").reshape(bsz, t_len, 1, h, w)
                    ign_p = ig.clamp(0.0, 1.0)
                pointrend_loss = compute_pointrend_loss(
                    point_logits, point_coords, targets_in.float(),
                    gt_vis=gt_vis_prop, valid_frame_mask=vf_p, ignore_pixel_mask=ign_p,
                    point_valid=point_valid, sample_weights=sw_p,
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

            # Single packed D2H transfer (1 sync instead of 14 separate .item() calls!)
            m_all = torch.cat((
                metrics_vec,
                torch.stack((total_loss.detach(), corr_aux_loss.detach(), pointrend_loss.detach())),
            )).cpu().tolist()
            prop_bf_v, prop_lov_v, prop_dice_v, prop_bd_v, prop_emp_v, occ_v, je_v, rec_v, aux_v, tot_v, ca_v, pr_v = m_all
            metrics: dict[str, float] = {
                "loss_total": float(tot_v),
                "loss_bce_focal": float(prop_bf_v),
                "loss_dice": float(prop_dice_v),
                "loss_occ": float(occ_v),
                "loss_joint_empty": float(je_v),
                "loss_recon": float(rec_v),
                "loss_aux": float(aux_v),
                "loss_corr_aux": float(ca_v),
                "loss_pointrend": float(pr_v),
                "loss_ohem_bce": float(prop_bf_v),
                "loss_lovasz": float(prop_lov_v),
                "loss_tversky": float(prop_dice_v),
                "loss_bd_tversky": float(prop_bd_v),
                "loss_empty": float(prop_emp_v),
                # Key parity with upstream `VOSLoss` (6c29c46+): these terms are fail-closed disabled on this class
                # (see `_W3_UNSUPPORTED_TERMS`), so they are exactly 0.0 here.
                "loss_pass1_s4": 0.0,
                "loss_unc": 0.0,
                "loss_distractor": 0.0,
            }
            if self.__dict__.get("_emit_gen9_zero_metrics", False):
                for _gk in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
                    metrics[_gk] = 0.0
            return total_loss, metrics

    # ---- Fail-closed guards for upstream VOSLoss terms this fused path does NOT implement --------------------------
    # `train_vos` only forwards `unc_logits` / `pass1_mask_logits_s4` / `distractor_mask` when the criterion's forward
    # signature accepts them, so a non-zero weight on this class would otherwise be SILENTLY dropped.
    def set_unc_weight(self, weight: float) -> None:
        _w3_reject_term("unc_weight", weight)
        self.unc_weight = 0.0

    def set_pass1_aux_weight(self, weight: float) -> None:
        _w3_reject_term("pass1_aux_weight", weight)
        self.pass1_aux_weight = 0.0

    def set_distractor_loss_weight(self, weight: float) -> None:
        _w3_reject_term("distractor_loss_weight", weight)
        self.distractor_loss_weight = 0.0


_W3_UNSUPPORTED_TERMS: tuple[str, ...] = ("unc_weight", "pass1_aux_weight", "distractor_loss_weight")


def _w3_reject_term(name: str, weight: Any) -> None:
    if float(weight) > 0.0:
        raise NotImplementedError(
            f"FastVOSLossV2Wave3 does not implement upstream VOSLoss `{name}` (got {float(weight)}); train_vos would "
            "silently drop it (signature-gated kwargs). Use the upstream VOSLoss/FusedVOSLossV2 path for this run."
        )


def patch_vos_loss_v2_wave3(
    criterion: Any,
    *,
    lovasz_mode: str | None = None,
    use_cudagraph: bool = True,
    max_graph_entries: int = 2,
    device: torch.device | str | None = None,
) -> FastVOSLossV2Wave3:
    """Drop-in Wave-3 upgrade from `VOSLoss`, `FusedVOSLossV2`, or `CompilableVOSLoss` to `FastVOSLossV2Wave3`."""
    # bb0530a Gen 10: refuse the native K>1 `VOSMultiObjLossQ4` (single-object wrapper would silently drop terms).
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import reject_multi_obj_criterion

    reject_multi_obj_criterion(criterion, "patch_vos_loss_v2_wave3")
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
        _effective_base_scalar,
        gated_effective_base_scalar,
        reject_gen9_extra_loss_terms,
        reject_unimplemented_loss_terms,
        unwrap_transparent_criterion,
    )
    from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import sync_fused_v2_enable_gates

    reject_gen9_extra_loss_terms(criterion, "patch_vos_loss_v2_wave3")
    reject_unimplemented_loss_terms(criterion, _W3_UNSUPPORTED_TERMS, "patch_vos_loss_v2_wave3")
    for _term in _W3_UNSUPPORTED_TERMS:
        _w3_reject_term(_term, gated_effective_base_scalar(criterion, _term, 0.0))
    if isinstance(criterion, FastVOSLossV2Wave3):
        if lovasz_mode is not None:
            criterion.lovasz_mode = str(lovasz_mode)
        criterion._use_cudagraph = bool(use_cudagraph)
        criterion._max_graph_entries = max(1, int(max_graph_entries))
        if device is not None:
            criterion._ensure_buffers_device(torch.device(device))
        return criterion
    owner = unwrap_transparent_criterion(criterion)
    eff_mode = str(lovasz_mode) if lovasz_mode is not None else str(getattr(owner, "lovasz_mode", "hist_exact"))
    eff_dev = device
    if eff_dev is None:
        buf = getattr(owner, "_buf_aux_weight", None)
        if isinstance(buf, torch.Tensor):
            eff_dev = buf.device
    _gs = lambda n, d=0.0: gated_effective_base_scalar(criterion, n, d)  # noqa: E731

    def _rs(n: str, d: float = 0.0) -> float:
        rv = _effective_base_scalar(criterion, n)
        return float(rv) if rv is not None else float(getattr(owner, n, d))

    out = FastVOSLossV2Wave3(
        bce_weight=_rs("bce_weight"),
        focal_weight=_rs("focal_weight"),
        focal_alpha=_rs("focal_alpha"),
        focal_gamma=_rs("focal_gamma"),
        dice_weight=_rs("dice_weight"),
        dice_eps=_rs("dice_eps"),
        boundary_weight=_rs("boundary_weight"),
        boundary_radius=int(owner.boundary_radius),
        occ_weight=_gs("occ_weight"),
        occ_pos_weight=_rs("occ_pos_weight", 1.0),
        occ_focal_gamma=_rs("occ_focal_gamma"),
        prompt_recon_weight=_gs("prompt_recon_weight"),
        aux_weight=_rs("aux_weight"),
        corr_aux_weight=_rs("corr_aux_weight"),
        loss_version=str(owner.loss_version),
        ohem_weight=_gs("ohem_weight"),
        ohem_top_frac=_rs("ohem_top_frac"),
        ohem_min_pixels=int(owner.ohem_min_pixels),
        ohem_pos_weight=_rs("ohem_pos_weight", 1.0),
        ohem_label_smoothing=_rs("ohem_label_smoothing"),
        lovasz_weight=_rs("lovasz_weight"),
        lovasz_num_points=int(owner.lovasz_num_points),
        lovasz_error_ordered=bool(owner.lovasz_error_ordered),
        tversky_weight=_gs("tversky_weight"),
        tversky_alpha=_rs("tversky_alpha"),
        tversky_beta=_rs("tversky_beta"),
        boundary_tversky_weight=_rs("boundary_tversky_weight"),
        empty_max_logit_weight=_rs("empty_max_logit_weight"),
        empty_max_logit_margin=_rs("empty_max_logit_margin"),
        empty_topk_pixels=int(owner.empty_topk_pixels),
        joint_empty_weight=_rs("joint_empty_weight"),
        scale_area_beta=_rs("scale_area_beta"),
        scale_area_ref=_rs("scale_area_ref"),
        scale_area_min=_rs("scale_area_min"),
        scale_area_max=_rs("scale_area_max"),
        aux_native_res=bool(owner.aux_native_res),
        pointrend_weight=_rs("pointrend_weight"),
        lovasz_mode=eff_mode,
        use_cudagraph=use_cudagraph,
        max_graph_entries=max_graph_entries,
        device=eff_dev,
    )
    sync_fused_v2_enable_gates(out, criterion)
    return out


def patch_hyena_loss_wave3(
    model: nn.Module | None = None,
    criterion: VOSLoss | None = None,
    *,
    use_loss_cudagraph: bool = True,
    max_graph_entries: int = 2,
    device: torch.device | str | None = None,
) -> tuple[dict[str, int], FastVOSLossV2Wave3 | None]:
    """Unified Wave-3 drop-in patcher for `HyenaND3D` + `FastVOSLossV2Wave3`."""
    counts: dict[str, int] = {}
    if model is not None:
        counts["hyena_wave3"] = patch_hyena_wave3(model)
    new_crit = (
        patch_vos_loss_v2_wave3(
            criterion,
            use_cudagraph=use_loss_cudagraph,
            max_graph_entries=max_graph_entries,
            device=device,
        )
        if criterion is not None
        else None
    )
    return counts, new_crit


__all__ = [
    "FastVOSLossV2Wave3",
    "hyena_dwconv2d_qkv_fast",
    "hyena_fftconv2d_fast",
    "patch_hyena_loss_wave3",
    "patch_hyena_wave3",
    "patch_vos_loss_v2_wave3",
]
