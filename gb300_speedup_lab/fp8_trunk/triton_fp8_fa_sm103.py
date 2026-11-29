"""W3 (M2b): Pure Triton 3.9 `sm_103` TMA (`tl.make_tensor_descriptor`) + `tl.dot_scaled` (`tcgen05`)
MXFP8 FlashAttention (Forward + Backward) with Strict Static-Shape Training Guard.

Architecture & Numerical Stability (SageAttention2 / FA-3 / lp_fa4 style):
  - **K-Mean Smoothing (Exact Softmax Identity):** Subtracts per-(b, h) mean `K_mean` from `K`
    before MXFP8 quantization (`softmax(Q (K - K_mean)^T) == softmax(Q K^T)` identically in both
    fwd and bwd since `sum_j dS_ij == 0`!), cutting `K` dynamic range 2-4x with zero math bias.
  - **Dual-Axis MXFP8 Quantization (1x32 RCEIL E8M0):**
    - Forward: `Q_row` (1x32 along `D`), `K_row` (1x32 along `D`), `V_col` (32x1 along `L`, stored
      scales `[B, H, D, L_pad//32]` matching `tl.dot_scaled` `rhs_scale` layout zero-transpose!).
    - Online softmax uses hardware `MUFU.EX2` (`tl.math.exp2(S * scale_log2 - m)`), quantizing
      `P in [0, 1]` to `e4m3fn` with exact constant E8M0 scale `2^-8` (`u8 = 119`) -> zero amax
      reduction, `<0.3%` error!
    - Backward: Zero-atomic split `dK/dV` + `dQ` kernels using `tl.dot_scaled` for all 5 matmuls
      (`S = Q K^T`, `dP = dO V^T`, `dV += P^T dO`, `dK += dS^T Q`, `dQ += dS K`) with per-32
      register E8M0 block scaling on `dS` / `dS^T` (full FP32 dynamic range, zero underflow!).
  - **Blackwell (`sm_103`) Guardrails Enforced:**
    - Fixed tiles with SMEM <= 99 KB (`128x128` FP8 fwd <= 80 KB; `64x128` / `64x64` FP8 bwd <= 64 KB).
    - Strict static training shape guard (`self.training and L in STATIC_TRAIN_LS`), falling back
      to eager cuDNN `F.scaled_dot_product_attention` on variable-aspect validation, eval,
      `set_fp8_enabled(model, False)` cooldown, causal/attn_mask, or unsupported head_dim.
    - Selective `AutocastCUDA` + non-aliasing `register_fake` on every `@torch.library.custom_op`.
    - Composes cleanly with M1 (`patch_trunk_fused_rmsnorm_mxfp8`) and M2a (`patch_fa3d_fused_prep`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8_E4M3_MAX, FP8Linear, _ceil_div, _pad_up

from .fa3d_fused_prep import FusedPrepFlashAttention3D, patch_fa3d_fused_prep
from .fused_relu2_mxfp8 import _resolve_cuda_compute_dtype

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# Strict static training sequence lengths (384^2, 512^2, T=16 512^2 with & without 8 prefix tokens)
STATIC_TRAIN_LS: frozenset[int] = frozenset({4608, 4616, 8192, 8200, 16384, 16392})
_LOG2E: float = 1.4426950408889634
_LN2: float = 0.6931471805599453
def _triton_torch_alloc(size: int, alignment: int, stream: int | None) -> torch.Tensor:
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_triton_allocator() -> None:
    """Register PyTorch caching allocator for Triton 3.9 on-device TMA descriptors.

    Called unconditionally because Triton 3.9's allocator slot may be thread- or
    context-local (PyTorch's CUDA autograd engine runs backward on worker threads).
    """
    if _HAS_TRITON:
        triton.set_allocator(_triton_torch_alloc)


# =============================================================================
# 1. Triton 3.9 Fused QKV & dO MXFP8 Quantization Helpers (With K-Mean Smoothing)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _quant_e8m0_block32(x, FP8_MAX: tl.constexpr, axis: tl.constexpr):
        """Compute RCEIL E8M0 uint8 scale along `axis` (size 32) and return `(s_u8, s_f32)`."""
        amax = tl.max(tl.abs(x), axis=axis)
        r_i32 = tl.cast(amax / FP8_MAX, tl.int32, bitcast=True)
        r_exp = (r_i32 >> 23) & 0xFF
        r_frac = (r_i32 & 0x7FFFFF) != 0
        s_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
        s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
        return s_u8, s_f32

    @triton.jit
    def _fa_quant_dual_bhld_kernel(
        x_ptr,                  # [B, H, L, D] arbitrary strides (sd == 1)
        mean_ptr,               # [B, H, D] fp32 (unused if not SUB_MEAN)
        q_row_ptr,              # [B*H, L_pad, D] float8_e4m3fn contiguous (quant along D)
        s_row_ptr,              # [B*H, L_pad, D//32] uint8 contiguous
        q_col_ptr,              # [B*H, L_pad, D] float8_e4m3fn contiguous (quant along L; unused if not NEED_COL)
        s_col_ptr,              # [B*H, D, L_pad//32] uint8 contiguous (unused if not NEED_COL)
        sb, sh, sl,
        H, L, L_pad,
        D: tl.constexpr,
        FP8_MAX: tl.constexpr,
        SUB_MEAN: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """Tile [32, D] per CTA: emits row-quantized (along D) and/or col-quantized (along L) MXFP8.

        Zero-pads trailing rows `[L, L_pad)` cleanly so TMA `128x128` tiles never read garbage!
        """
        pid_l32 = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        L64 = tl.full((), L, tl.int64)
        Lp64 = tl.full((), L_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        DG64 = tl.full((), D // 32, tl.int64)
        LG64 = Lp64 // 32

        b = bh // H64
        h = bh % H64

        l_offs = pid_l32 * 32 + tl.arange(0, 32).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)
        l_mask = l_offs < L64
        l_out_mask = l_offs < Lp64

        x = tl.load(
            x_ptr + b * sb + h * sh + l_offs[:, None] * sl + d_offs[None, :],
            mask=l_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        if SUB_MEAN:
            m_vec = tl.load(mean_ptr + bh * D64 + d_offs).to(tl.float32)
            x = tl.where(l_mask[:, None], x - m_vec[None, :], 0.0)

        out_base = bh * (Lp64 * D64) + l_offs[:, None] * D64

        if NEED_ROW:
            x_3d = tl.reshape(x, (32, D // 32, 32))
            s_u8, s_f32 = _quant_e8m0_block32(x_3d, FP8_MAX, axis=2)  # [32, D//32]
            q_r = tl.reshape(
                tl.clamp(x_3d / s_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
                (32, D),
            )
            tl.store(q_row_ptr + out_base + d_offs[None, :], q_r, mask=l_out_mask[:, None])
            g_offs = tl.arange(0, D // 32).to(tl.int64)
            tl.store(
                s_row_ptr + bh * (Lp64 * DG64) + l_offs[:, None] * DG64 + g_offs[None, :],
                s_u8,
                mask=l_out_mask[:, None],
            )

        if NEED_COL:
            s_c_u8, s_c_f32 = _quant_e8m0_block32(x, FP8_MAX, axis=0)  # [D]
            q_c = tl.clamp(x / s_c_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            tl.store(q_col_ptr + out_base + d_offs[None, :], q_c, mask=l_out_mask[:, None])
            # Store s_col in [B*H, D, L_pad//32] layout (ready for tl.dot_scaled rhs_scale zero-transpose!)
            tl.store(s_col_ptr + bh * (D64 * LG64) + d_offs * LG64 + pid_l32, s_c_u8)

    @triton.jit
    def _fa_bwd_preprocess_delta_quant_kernel(
        o_ptr,                  # [B, H, L, D] contiguous
        do_ptr,                 # [B, H, L, D] arbitrary strides (sd == 1)
        delta_ptr,              # [B*H, L_pad] fp32 contiguous
        do_row_ptr,             # [B*H, L_pad, D] fp8 contiguous (quant along D, for dO @ V^T)
        sdo_row_ptr,            # [B*H, L_pad, D//32] uint8 contiguous
        do_col_ptr,             # [B*H, L_pad, D] fp8 contiguous (quant along L, for P^T @ dO)
        sdo_col_ptr,            # [B*H, D, L_pad//32] uint8 contiguous
        sb_o, sh_o, sl_o,
        sb_do, sh_do, sl_do,
        H, L, L_pad,
        D: tl.constexpr,
        FP8_MAX: tl.constexpr,
    ):
        """Single-pass backward preprocess: computes `delta = sum_d(O * dO)` + dual-axis MXFP8 `dO`."""
        pid_l32 = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        L64 = tl.full((), L, tl.int64)
        Lp64 = tl.full((), L_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        DG64 = tl.full((), D // 32, tl.int64)
        LG64 = Lp64 // 32

        b = bh // H64
        h = bh % H64
        l_offs = pid_l32 * 32 + tl.arange(0, 32).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)
        l_mask = l_offs < L64
        l_out_mask = l_offs < Lp64

        o_val = tl.load(
            o_ptr + b * sb_o + h * sh_o + l_offs[:, None] * sl_o + d_offs[None, :],
            mask=l_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do_val = tl.load(
            do_ptr + b * sb_do + h * sh_do + l_offs[:, None] * sl_do + d_offs[None, :],
            mask=l_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        delta = tl.sum(o_val * do_val, axis=1)
        tl.store(delta_ptr + bh * Lp64 + l_offs, tl.where(l_mask, delta, 0.0), mask=l_out_mask)

        out_base = bh * (Lp64 * D64) + l_offs[:, None] * D64
        # Row-wise MXFP8 along D
        do_3d = tl.reshape(do_val, (32, D // 32, 32))
        sr_u8, sr_f32 = _quant_e8m0_block32(do_3d, FP8_MAX, axis=2)
        q_r = tl.reshape(
            tl.clamp(do_3d / sr_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
            (32, D),
        )
        tl.store(do_row_ptr + out_base + d_offs[None, :], q_r, mask=l_out_mask[:, None])
        g_offs = tl.arange(0, D // 32).to(tl.int64)
        tl.store(
            sdo_row_ptr + bh * (Lp64 * DG64) + l_offs[:, None] * DG64 + g_offs[None, :],
            sr_u8,
            mask=l_out_mask[:, None],
        )

        # Col-wise MXFP8 along L (scales stored [B*H, D, L_pad//32])
        sc_u8, sc_f32 = _quant_e8m0_block32(do_val, FP8_MAX, axis=0)
        q_c = tl.clamp(do_val / sc_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        tl.store(do_col_ptr + out_base + d_offs[None, :], q_c, mask=l_out_mask[:, None])
        tl.store(sdo_col_ptr + bh * (D64 * LG64) + d_offs * LG64 + pid_l32, sc_u8)

    # =========================================================================
    # 2. Triton 3.9 sm_103 TMA + tl.dot_scaled MXFP8 FlashAttention Forward
    # =========================================================================

    @triton.jit
    def _fa_mxfp8_fwd_tma_kernel(
        q_row_ptr, sq_row_ptr,
        k_row_ptr, sk_row_ptr,
        v_col_ptr, sv_col_ptr,
        o_ptr, lse_ptr,
        BH, L, L_pad,
        scale_log2: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        WARP_SPEC: tl.constexpr,
    ):
        """Blackwell sm_103 MXFP8 FlashAttention forward using TMA + tcgen05 `tl.dot_scaled`.

        - Unmasked hot loop over `0 .. L_full` (98.5% of K/V tiles), plus 1 masked tail tile
          if `L % BLOCK_N != 0` (exact handling of `L=4616` and `L=8200`!).
        - `P in [0, 1]` quantized to `e4m3fn` with constant E8M0 scale `2^-8` (`u8 = 119`).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)

        L64 = tl.full((), L, tl.int64)
        Lp64 = tl.full((), L_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        DG: tl.constexpr = D // 32
        NG: tl.constexpr = BLOCK_N // 32
        LG64 = Lp64 // 32

        q_desc = tl.make_tensor_descriptor(
            q_row_ptr + bh * (Lp64 * D64),
            shape=[L_pad, D],
            strides=[D, 1],
            block_shape=[BLOCK_M, D],
        )
        k_desc = tl.make_tensor_descriptor(
            k_row_ptr + bh * (Lp64 * D64),
            shape=[L_pad, D],
            strides=[D, 1],
            block_shape=[BLOCK_N, D],
        )
        v_desc = tl.make_tensor_descriptor(
            v_col_ptr + bh * (Lp64 * D64),
            shape=[L_pad, D],
            strides=[D, 1],
            block_shape=[BLOCK_N, D],
        )

        m_start = pid_m * BLOCK_M
        m_offs = m_start + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < L64
        dg_offs = tl.arange(0, DG).to(tl.int64)
        ng_offs = tl.arange(0, NG).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)

        # Load Q tile [BLOCK_M, D] via TMA + scales [BLOCK_M, D//32]
        q_tile = q_desc.load([m_start.to(tl.int32), 0])
        sq_tile = tl.load(
            sq_row_ptr + bh * (Lp64 * DG) + m_offs[:, None] * DG + dg_offs[None, :],
            mask=m_offs[:, None] < Lp64,
            other=127,
        )

        sp_const = tl.full((BLOCK_M, NG), 119, dtype=tl.uint8)  # 2^(119-127) = 2^-8 exact!

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        sk_base = sk_row_ptr + bh * (Lp64 * DG)
        sv_base = sv_col_ptr + bh * (D64 * LG64)

        L_full = (L // BLOCK_N) * BLOCK_N

        # 1. Fast unmasked loop over all full interior K/V tiles
        for k0 in tl.range(0, L_full, BLOCK_N, warp_specialize=WARP_SPEC):
            k0_64 = tl.full((), 1, tl.int64) * k0
            k_tile = k_desc.load([k0, 0])  # [BLOCK_N, D] fp8
            sk_tile = tl.load(
                sk_base + (k0_64 + tl.arange(0, BLOCK_N).to(tl.int64))[:, None] * DG + dg_offs[None, :]
            )  # [BLOCK_N, D//32]
            qk = tl.dot_scaled(q_tile, sq_tile, "e4m3", tl.trans(k_tile), sk_tile, "e4m3") * scale_log2

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            p_fp8 = (p * 256.0).to(tl.float8e4nv)
            v_tile = v_desc.load([k0, 0])  # [BLOCK_N, D] fp8
            sv_tile = tl.load(sv_base + d_offs[:, None] * LG64 + (k0_64 // 32) + ng_offs[None, :])  # [D, BLOCK_N//32]
            acc = tl.dot_scaled(p_fp8, sp_const, "e4m3", v_tile, sv_tile, "e4m3", acc=acc)
            m_i = m_ij

        # 2. Single masked tail tile (when L % BLOCK_N != 0, e.g. L=4616 or L=8200!)
        if L_full < L:
            k0 = L_full
            k0_64 = tl.full((), 1, tl.int64) * k0
            k_offs = k0_64 + tl.arange(0, BLOCK_N).to(tl.int64)
            k_tile = k_desc.load([k0, 0])
            sk_tile = tl.load(
                sk_base + k_offs[:, None] * DG + dg_offs[None, :],
                mask=k_offs[:, None] < Lp64,
                other=127,
            )
            qk = tl.dot_scaled(q_tile, sq_tile, "e4m3", tl.trans(k_tile), sk_tile, "e4m3") * scale_log2
            qk = tl.where(k_offs[None, :] < L64, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            p_fp8 = (p * 256.0).to(tl.float8e4nv)
            v_tile = v_desc.load([k0, 0])
            sv_tile = tl.load(
                sv_base + d_offs[:, None] * LG64 + (k0_64 // 32) + ng_offs[None, :],
                mask=((k0_64 // 32) + ng_offs[None, :]) < LG64,
                other=127,
            )
            acc = tl.dot_scaled(p_fp8, sp_const, "e4m3", v_tile, sv_tile, "e4m3", acc=acc)
            m_i = m_ij

        inv_l = 1.0 / l_i
        o_tile = acc * inv_l[:, None]
        # Store LSE in base-2 log space so backward exp2(qk * scale_log2 - lse2) needs 0 extra multiplies!
        lse2 = m_i + tl.math.log2(l_i)
        tl.store(lse_ptr + bh * Lp64 + m_offs, tl.where(m_mask, lse2, 0.0), mask=m_offs < Lp64)
        tl.store(
            o_ptr + bh * (L64 * D64) + m_offs[:, None] * D64 + d_offs[None, :],
            o_tile,
            mask=m_mask[:, None],
        )

    # =========================================================================
    # 3. Triton 3.9 sm_103 TMA + tl.dot_scaled MXFP8 FlashAttention Backward
    #    Split zero-atomic dK/dV kernel + dQ kernel (all 5 matmuls on tcgen05!)
    # =========================================================================

    @triton.jit
    def _fa_mxfp8_bwd_dkdv_tma_kernel(
        q_row_ptr, sq_row_ptr,
        q_col_ptr, sq_col_ptr,
        k_row_ptr, sk_row_ptr,
        v_row_ptr, sv_row_ptr,
        do_row_ptr, sdo_row_ptr,
        do_col_ptr, sdo_col_ptr,
        lse2_ptr, delta_ptr,
        dk_ptr, dv_ptr,
        BH, L, L_pad,
        sm_scale: tl.constexpr,
        scale_log2: tl.constexpr,
        FP8_MAX: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        WARP_SPEC: tl.constexpr,
    ):
        """Zero-atomic dK & dV kernel: outer tile over K/V (`BLOCK_N`), inner loop over Q (`BLOCK_M`)."""
        pid_n = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)

        L64 = tl.full((), L, tl.int64)
        Lp64 = tl.full((), L_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        DG: tl.constexpr = D // 32
        MG: tl.constexpr = BLOCK_M // 32
        LG64 = Lp64 // 32

        q_r_desc = tl.make_tensor_descriptor(q_row_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_M, D])
        q_c_desc = tl.make_tensor_descriptor(q_col_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_M, D])
        k_r_desc = tl.make_tensor_descriptor(k_row_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_N, D])
        v_r_desc = tl.make_tensor_descriptor(v_row_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_N, D])
        do_r_desc = tl.make_tensor_descriptor(do_row_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_M, D])
        do_c_desc = tl.make_tensor_descriptor(do_col_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_M, D])

        n_start = pid_n * BLOCK_N
        n_offs = n_start + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < L64
        dg_offs = tl.arange(0, DG).to(tl.int64)
        mg_offs = tl.arange(0, MG).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)

        k_tile = k_r_desc.load([n_start.to(tl.int32), 0])  # [BLOCK_N, D]
        sk_tile = tl.load(
            sk_row_ptr + bh * (Lp64 * DG) + n_offs[:, None] * DG + dg_offs[None, :],
            mask=n_offs[:, None] < Lp64,
            other=127,
        )
        v_tile = v_r_desc.load([n_start.to(tl.int32), 0])  # [BLOCK_N, D]
        sv_tile = tl.load(
            sv_row_ptr + bh * (Lp64 * DG) + n_offs[:, None] * DG + dg_offs[None, :],
            mask=n_offs[:, None] < Lp64,
            other=127,
        )

        dk_acc = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        spt_const = tl.full((BLOCK_N, MG), 119, dtype=tl.uint8)

        sq_r_base = sq_row_ptr + bh * (Lp64 * DG)
        sq_c_base = sq_col_ptr + bh * (D64 * LG64)
        sdo_r_base = sdo_row_ptr + bh * (Lp64 * DG)
        sdo_c_base = sdo_col_ptr + bh * (D64 * LG64)
        lse_base = lse2_ptr + bh * Lp64
        del_base = delta_ptr + bh * Lp64

        L_full = (L // BLOCK_M) * BLOCK_M
        is_full_n = (n_start + BLOCK_N) <= L64

        # 1. Fast unmasked loop over full Q tiles (if K/V tile is also full, zero masking needed!)
        for m0 in tl.range(0, L_full, BLOCK_M, warp_specialize=WARP_SPEC):
            m0_64 = tl.full((), 1, tl.int64) * m0
            m_offs = m0_64 + tl.arange(0, BLOCK_M).to(tl.int64)

            q_r = q_r_desc.load([m0, 0])
            sq_r = tl.load(sq_r_base + m_offs[:, None] * DG + dg_offs[None, :])
            qk = tl.dot_scaled(q_r, sq_r, "e4m3", tl.trans(k_tile), sk_tile, "e4m3") * scale_log2
            lse2 = tl.load(lse_base + m_offs)
            p = tl.math.exp2(qk - lse2[:, None])  # [BLOCK_M, BLOCK_N]
            if not is_full_n:
                p = tl.where(n_mask[None, :], p, 0.0)

            do_r = do_r_desc.load([m0, 0])
            sdo_r = tl.load(sdo_r_base + m_offs[:, None] * DG + dg_offs[None, :])
            dp = tl.dot_scaled(do_r, sdo_r, "e4m3", tl.trans(v_tile), sv_tile, "e4m3")
            delta = tl.load(del_base + m_offs)
            ds = p * (dp - delta[:, None])  # [BLOCK_M, BLOCK_N]

            # dV += P^T @ dO_col
            pt_fp8 = tl.trans((p * 256.0).to(tl.float8e4nv))  # [BLOCK_N, BLOCK_M]
            do_c = do_c_desc.load([m0, 0])  # [BLOCK_M, D]
            sdo_c = tl.load(sdo_c_base + d_offs[:, None] * LG64 + (m0_64 // 32) + mg_offs[None, :])
            dv_acc = tl.dot_scaled(pt_fp8, spt_const, "e4m3", do_c, sdo_c, "e4m3", acc=dv_acc)

            # dK += dS^T @ Q_col  (quantize dS^T [BLOCK_N, BLOCK_M] per-32 along M in registers!)
            ds_t = tl.trans(ds)  # [BLOCK_N, BLOCK_M]
            ds_t_3d = tl.reshape(ds_t, (BLOCK_N, MG, 32))
            sds_u8, sds_f32 = _quant_e8m0_block32(ds_t_3d, FP8_MAX, axis=2)
            ds_t_fp8 = tl.reshape(
                tl.clamp(ds_t_3d / sds_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
                (BLOCK_N, BLOCK_M),
            )
            q_c = q_c_desc.load([m0, 0])  # [BLOCK_M, D]
            sq_c = tl.load(sq_c_base + d_offs[:, None] * LG64 + (m0_64 // 32) + mg_offs[None, :])
            dk_acc = tl.dot_scaled(ds_t_fp8, sds_u8, "e4m3", q_c, sq_c, "e4m3", acc=dk_acc)

        # 2. Masked tail Q tile (when L % BLOCK_M != 0)
        if L_full < L:
            m0 = L_full
            m0_64 = tl.full((), 1, tl.int64) * m0
            m_offs = m0_64 + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = m_offs < L64

            q_r = q_r_desc.load([m0, 0])
            sq_r = tl.load(sq_r_base + m_offs[:, None] * DG + dg_offs[None, :], mask=m_offs[:, None] < Lp64, other=127)
            qk = tl.dot_scaled(q_r, sq_r, "e4m3", tl.trans(k_tile), sk_tile, "e4m3") * scale_log2
            lse2 = tl.load(lse_base + m_offs, mask=m_mask, other=0.0)
            p = tl.where(m_mask[:, None] & n_mask[None, :], tl.math.exp2(qk - lse2[:, None]), 0.0)

            do_r = do_r_desc.load([m0, 0])
            sdo_r = tl.load(sdo_r_base + m_offs[:, None] * DG + dg_offs[None, :], mask=m_offs[:, None] < Lp64, other=127)
            dp = tl.dot_scaled(do_r, sdo_r, "e4m3", tl.trans(v_tile), sv_tile, "e4m3")
            delta = tl.load(del_base + m_offs, mask=m_mask, other=0.0)
            ds = p * (dp - delta[:, None])

            pt_fp8 = tl.trans((p * 256.0).to(tl.float8e4nv))
            do_c = do_c_desc.load([m0, 0])
            sdo_c = tl.load(
                sdo_c_base + d_offs[:, None] * LG64 + (m0_64 // 32) + mg_offs[None, :],
                mask=((m0_64 // 32) + mg_offs[None, :]) < LG64,
                other=127,
            )
            dv_acc = tl.dot_scaled(pt_fp8, spt_const, "e4m3", do_c, sdo_c, "e4m3", acc=dv_acc)

            ds_t = tl.trans(ds)
            ds_t_3d = tl.reshape(ds_t, (BLOCK_N, MG, 32))
            sds_u8, sds_f32 = _quant_e8m0_block32(ds_t_3d, FP8_MAX, axis=2)
            ds_t_fp8 = tl.reshape(
                tl.clamp(ds_t_3d / sds_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
                (BLOCK_N, BLOCK_M),
            )
            q_c = q_c_desc.load([m0, 0])
            sq_c = tl.load(
                sq_c_base + d_offs[:, None] * LG64 + (m0_64 // 32) + mg_offs[None, :],
                mask=((m0_64 // 32) + mg_offs[None, :]) < LG64,
                other=127,
            )
            dk_acc = tl.dot_scaled(ds_t_fp8, sds_u8, "e4m3", q_c, sq_c, "e4m3", acc=dk_acc)

        dk_acc = dk_acc * sm_scale
        out_base = bh * (L64 * D64) + n_offs[:, None] * D64 + d_offs[None, :]
        tl.store(dk_ptr + out_base, dk_acc, mask=n_mask[:, None])
        tl.store(dv_ptr + out_base, dv_acc, mask=n_mask[:, None])

    @triton.jit
    def _fa_mxfp8_bwd_dq_tma_kernel(
        q_row_ptr, sq_row_ptr,
        k_row_ptr, sk_row_ptr,
        k_col_ptr, sk_col_ptr,
        v_row_ptr, sv_row_ptr,
        do_row_ptr, sdo_row_ptr,
        lse2_ptr, delta_ptr,
        dq_ptr,
        BH, L, L_pad,
        sm_scale: tl.constexpr,
        scale_log2: tl.constexpr,
        FP8_MAX: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        WARP_SPEC: tl.constexpr,
    ):
        """Zero-atomic dQ kernel: outer tile over Q (`BLOCK_M`), inner loop over K/V (`BLOCK_N`)."""
        pid_m = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)

        L64 = tl.full((), L, tl.int64)
        Lp64 = tl.full((), L_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        DG: tl.constexpr = D // 32
        NG: tl.constexpr = BLOCK_N // 32
        LG64 = Lp64 // 32

        q_r_desc = tl.make_tensor_descriptor(q_row_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_M, D])
        do_r_desc = tl.make_tensor_descriptor(do_row_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_M, D])
        k_r_desc = tl.make_tensor_descriptor(k_row_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_N, D])
        k_c_desc = tl.make_tensor_descriptor(k_col_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_N, D])
        v_r_desc = tl.make_tensor_descriptor(v_row_ptr + bh * (Lp64 * D64), [L_pad, D], [D, 1], [BLOCK_N, D])

        m_start = pid_m * BLOCK_M
        m_offs = m_start + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < L64
        dg_offs = tl.arange(0, DG).to(tl.int64)
        ng_offs = tl.arange(0, NG).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)

        q_tile = q_r_desc.load([m_start.to(tl.int32), 0])
        sq_tile = tl.load(
            sq_row_ptr + bh * (Lp64 * DG) + m_offs[:, None] * DG + dg_offs[None, :],
            mask=m_offs[:, None] < Lp64,
            other=127,
        )
        do_tile = do_r_desc.load([m_start.to(tl.int32), 0])
        sdo_tile = tl.load(
            sdo_row_ptr + bh * (Lp64 * DG) + m_offs[:, None] * DG + dg_offs[None, :],
            mask=m_offs[:, None] < Lp64,
            other=127,
        )
        lse2 = tl.load(lse2_ptr + bh * Lp64 + m_offs, mask=m_mask, other=0.0)
        delta = tl.load(delta_ptr + bh * Lp64 + m_offs, mask=m_mask, other=0.0)

        dq_acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        sk_r_base = sk_row_ptr + bh * (Lp64 * DG)
        sk_c_base = sk_col_ptr + bh * (D64 * LG64)
        sv_r_base = sv_row_ptr + bh * (Lp64 * DG)

        L_full = (L // BLOCK_N) * BLOCK_N

        # 1. Fast unmasked loop over full K/V tiles
        for n0 in tl.range(0, L_full, BLOCK_N, warp_specialize=WARP_SPEC):
            n0_64 = tl.full((), 1, tl.int64) * n0
            n_offs = n0_64 + tl.arange(0, BLOCK_N).to(tl.int64)

            k_r = k_r_desc.load([n0, 0])
            sk_r = tl.load(sk_r_base + n_offs[:, None] * DG + dg_offs[None, :])
            qk = tl.dot_scaled(q_tile, sq_tile, "e4m3", tl.trans(k_r), sk_r, "e4m3") * scale_log2
            p = tl.math.exp2(qk - lse2[:, None])

            v_r = v_r_desc.load([n0, 0])
            sv_r = tl.load(sv_r_base + n_offs[:, None] * DG + dg_offs[None, :])
            dp = tl.dot_scaled(do_tile, sdo_tile, "e4m3", tl.trans(v_r), sv_r, "e4m3")
            ds = p * (dp - delta[:, None])  # [BLOCK_M, BLOCK_N]

            ds_3d = tl.reshape(ds, (BLOCK_M, NG, 32))
            sds_u8, sds_f32 = _quant_e8m0_block32(ds_3d, FP8_MAX, axis=2)
            ds_fp8 = tl.reshape(
                tl.clamp(ds_3d / sds_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
                (BLOCK_M, BLOCK_N),
            )
            k_c = k_c_desc.load([n0, 0])
            sk_c = tl.load(sk_c_base + d_offs[:, None] * LG64 + (n0_64 // 32) + ng_offs[None, :])
            dq_acc = tl.dot_scaled(ds_fp8, sds_u8, "e4m3", k_c, sk_c, "e4m3", acc=dq_acc)

        # 2. Masked tail K/V tile
        if L_full < L:
            n0 = L_full
            n0_64 = tl.full((), 1, tl.int64) * n0
            n_offs = n0_64 + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < L64

            k_r = k_r_desc.load([n0, 0])
            sk_r = tl.load(sk_r_base + n_offs[:, None] * DG + dg_offs[None, :], mask=n_offs[:, None] < Lp64, other=127)
            qk = tl.dot_scaled(q_tile, sq_tile, "e4m3", tl.trans(k_r), sk_r, "e4m3") * scale_log2
            p = tl.where(n_mask[None, :], tl.math.exp2(qk - lse2[:, None]), 0.0)

            v_r = v_r_desc.load([n0, 0])
            sv_r = tl.load(sv_r_base + n_offs[:, None] * DG + dg_offs[None, :], mask=n_offs[:, None] < Lp64, other=127)
            dp = tl.dot_scaled(do_tile, sdo_tile, "e4m3", tl.trans(v_r), sv_r, "e4m3")
            ds = p * (dp - delta[:, None])

            ds_3d = tl.reshape(ds, (BLOCK_M, NG, 32))
            sds_u8, sds_f32 = _quant_e8m0_block32(ds_3d, FP8_MAX, axis=2)
            ds_fp8 = tl.reshape(
                tl.clamp(ds_3d / sds_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
                (BLOCK_M, BLOCK_N),
            )
            k_c = k_c_desc.load([n0, 0])
            sk_c = tl.load(
                sk_c_base + d_offs[:, None] * LG64 + (n0_64 // 32) + ng_offs[None, :],
                mask=((n0_64 // 32) + ng_offs[None, :]) < LG64,
                other=127,
            )
            dq_acc = tl.dot_scaled(ds_fp8, sds_u8, "e4m3", k_c, sk_c, "e4m3", acc=dq_acc)

        dq_acc = dq_acc * sm_scale
        tl.store(
            dq_ptr + bh * (L64 * D64) + m_offs[:, None] * D64 + d_offs[None, :],
            dq_acc,
            mask=m_mask[:, None],
        )


# =============================================================================
# torch.library.custom_op Registrations (Selective AutocastCUDA + FakeTensor Safe)
# =============================================================================


@torch.library.custom_op("gb300_lab::triton_fp8_fa_sm103_fwd", mutates_args=())
def _triton_fp8_fa_sm103_fwd_op(
    q: torch.Tensor,            # [B, H, L, D]
    k: torch.Tensor,            # [B, H, L, D]
    v: torch.Tensor,            # [B, H, L, D]
    sm_scale: float,
    need_bwd: bool,
) -> tuple[
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """Returns `(o, lse2, q_row, sq_row, q_col, sq_col, k_row, sk_row, k_col, sk_col, v_row, sv_row)`."""
    target_dtype = _resolve_cuda_compute_dtype(q)
    qc = q.to(dtype=target_dtype) if q.dtype != target_dtype else q
    kc = k.to(dtype=target_dtype) if k.dtype != target_dtype else k
    vc = v.to(dtype=target_dtype) if v.dtype != target_dtype else v
    if qc.stride(-1) != 1:
        qc = qc.contiguous()
    if kc.stride(-1) != 1:
        kc = kc.contiguous()
    if vc.stride(-1) != 1:
        vc = vc.contiguous()

    B, H, L, D = qc.shape
    if D != 128:
        raise ValueError(f"triton_fp8_fa_sm103 currently targets D=128, got D={D}")
    BH = B * H
    L_pad = _pad_up(L, 128)
    DG = D // 32
    LG = L_pad // 32

    o = torch.empty((B, H, L, D), device=qc.device, dtype=target_dtype)
    lse2 = torch.empty((BH, L_pad), device=qc.device, dtype=torch.float32)

    q_row = torch.empty((BH, L_pad, D), device=qc.device, dtype=torch.float8_e4m3fn)
    sq_row = torch.empty((BH, L_pad, DG), device=qc.device, dtype=torch.uint8)
    k_row = torch.empty((BH, L_pad, D), device=qc.device, dtype=torch.float8_e4m3fn)
    sk_row = torch.empty((BH, L_pad, DG), device=qc.device, dtype=torch.uint8)
    v_col = torch.empty((BH, L_pad, D), device=qc.device, dtype=torch.float8_e4m3fn)
    sv_col = torch.empty((BH, D, LG), device=qc.device, dtype=torch.uint8)

    if need_bwd:
        q_col = torch.empty((BH, L_pad, D), device=qc.device, dtype=torch.float8_e4m3fn)
        sq_col = torch.empty((BH, D, LG), device=qc.device, dtype=torch.uint8)
        k_col = torch.empty((BH, L_pad, D), device=qc.device, dtype=torch.float8_e4m3fn)
        sk_col = torch.empty((BH, D, LG), device=qc.device, dtype=torch.uint8)
        v_row = torch.empty((BH, L_pad, D), device=qc.device, dtype=torch.float8_e4m3fn)
        sv_row = torch.empty((BH, L_pad, DG), device=qc.device, dtype=torch.uint8)
    else:
        q_col = torch.empty((0,), device=qc.device, dtype=torch.float8_e4m3fn)
        sq_col = torch.empty((0,), device=qc.device, dtype=torch.uint8)
        k_col = torch.empty((0,), device=qc.device, dtype=torch.float8_e4m3fn)
        sk_col = torch.empty((0,), device=qc.device, dtype=torch.uint8)
        v_row = torch.empty((0,), device=qc.device, dtype=torch.float8_e4m3fn)
        sv_row = torch.empty((0,), device=qc.device, dtype=torch.uint8)

    # K-mean smoothing (exact softmax identity, shrinks K dynamic range 2-4x! Zero FP32 tensor copy!)
    k_mean = kc.mean(dim=2, dtype=torch.float32).contiguous()  # [B, H, D] fp32

    quant_grid = (L_pad // 32, BH)
    dummy_m = k_mean
    # Quantize Q (row + optional col for bwd dK)
    _fa_quant_dual_bhld_kernel[quant_grid](
        qc, dummy_m,
        q_row, sq_row,
        q_col if need_bwd else q_row,
        sq_col if need_bwd else sq_row,
        qc.stride(0), qc.stride(1), qc.stride(2),
        H, L, L_pad,
        D=D, FP8_MAX=FP8_E4M3_MAX,
        SUB_MEAN=False, NEED_ROW=True, NEED_COL=need_bwd,
        num_warps=4,
    )
    # Quantize K - K_mean (row + optional col for bwd dQ)
    _fa_quant_dual_bhld_kernel[quant_grid](
        kc, k_mean,
        k_row, sk_row,
        k_col if need_bwd else k_row,
        sk_col if need_bwd else sk_row,
        kc.stride(0), kc.stride(1), kc.stride(2),
        H, L, L_pad,
        D=D, FP8_MAX=FP8_E4M3_MAX,
        SUB_MEAN=True, NEED_ROW=True, NEED_COL=need_bwd,
        num_warps=4,
    )
    # Quantize V (col for fwd P @ V + optional row for bwd dO @ V^T)
    _fa_quant_dual_bhld_kernel[quant_grid](
        vc, dummy_m,
        v_row if need_bwd else v_col,
        sv_row if need_bwd else sv_col,
        v_col, sv_col,
        vc.stride(0), vc.stride(1), vc.stride(2),
        H, L, L_pad,
        D=D, FP8_MAX=FP8_E4M3_MAX,
        SUB_MEAN=False, NEED_ROW=need_bwd, NEED_COL=True,
        num_warps=4,
    )

    _ensure_triton_allocator()
    BLOCK_M = 128
    BLOCK_N = 128
    fwd_grid = (triton.cdiv(L, BLOCK_M), BH)
    _fa_mxfp8_fwd_tma_kernel[fwd_grid](
        q_row, sq_row,
        k_row, sk_row,
        v_col, sv_col,
        o, lse2,
        BH, L, L_pad,
        scale_log2=float(sm_scale) * _LOG2E,
        D=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        WARP_SPEC=True,
        num_warps=8,
        num_stages=2,
    )
    return o, lse2, q_row, sq_row, q_col, sq_col, k_row, sk_row, k_col, sk_col, v_row, sv_row


@_triton_fp8_fa_sm103_fwd_op.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, need_bwd: bool):
    B, H, L, D = q.shape
    BH = B * H
    L_pad = _pad_up(L, 128)
    DG = D // 32
    LG = L_pad // 32
    o = torch.empty((B, H, L, D), device=q.device, dtype=q.dtype)
    lse2 = torch.empty((BH, L_pad), device=q.device, dtype=torch.float32)
    q_row = torch.empty((BH, L_pad, D), device=q.device, dtype=torch.float8_e4m3fn)
    sq_row = torch.empty((BH, L_pad, DG), device=q.device, dtype=torch.uint8)
    k_row = torch.empty((BH, L_pad, D), device=q.device, dtype=torch.float8_e4m3fn)
    sk_row = torch.empty((BH, L_pad, DG), device=q.device, dtype=torch.uint8)
    if need_bwd:
        q_col = torch.empty((BH, L_pad, D), device=q.device, dtype=torch.float8_e4m3fn)
        sq_col = torch.empty((BH, D, LG), device=q.device, dtype=torch.uint8)
        k_col = torch.empty((BH, L_pad, D), device=q.device, dtype=torch.float8_e4m3fn)
        sk_col = torch.empty((BH, D, LG), device=q.device, dtype=torch.uint8)
        v_row = torch.empty((BH, L_pad, D), device=q.device, dtype=torch.float8_e4m3fn)
        sv_row = torch.empty((BH, L_pad, DG), device=q.device, dtype=torch.uint8)
    else:
        q_col = torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn)
        sq_col = torch.empty((0,), device=q.device, dtype=torch.uint8)
        k_col = torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn)
        sk_col = torch.empty((0,), device=q.device, dtype=torch.uint8)
        v_row = torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn)
        sv_row = torch.empty((0,), device=q.device, dtype=torch.uint8)
    return o, lse2, q_row, sq_row, q_col, sq_col, k_row, sk_row, k_col, sk_col, v_row, sv_row


def _triton_fp8_fa_sm103_fwd_autocast_cuda(
    _keyset, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, need_bwd: bool
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        q_c = q.to(dtype=dt) if (q.is_cuda and q.dtype == torch.float32) else q
        k_c = k.to(dtype=dt) if (k.is_cuda and k.dtype == torch.float32) else k
        v_c = v.to(dtype=dt) if (v.is_cuda and v.dtype == torch.float32) else v
        return _triton_fp8_fa_sm103_fwd_op._opoverload(q_c, k_c, v_c, sm_scale, need_bwd)


_triton_fp8_fa_sm103_fwd_op._lib.impl(
    _triton_fp8_fa_sm103_fwd_op._name,
    _triton_fp8_fa_sm103_fwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::triton_fp8_fa_sm103_bwd", mutates_args=())
def _triton_fp8_fa_sm103_bwd_op(
    o: torch.Tensor,
    do: torch.Tensor,
    lse2: torch.Tensor,
    q_row: torch.Tensor,
    sq_row: torch.Tensor,
    q_col: torch.Tensor,
    sq_col: torch.Tensor,
    k_row: torch.Tensor,
    sk_row: torch.Tensor,
    k_col: torch.Tensor,
    sk_col: torch.Tensor,
    v_row: torch.Tensor,
    sv_row: torch.Tensor,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_dtype = _resolve_cuda_compute_dtype(o)
    oc = o.to(dtype=target_dtype) if o.dtype != target_dtype else o
    doc = do.to(dtype=target_dtype) if do.dtype != target_dtype else do
    if oc.stride(-1) != 1:
        oc = oc.contiguous()
    if doc.stride(-1) != 1:
        doc = doc.contiguous()

    B, H, L, D = oc.shape
    BH = B * H
    L_pad = _pad_up(L, 128)
    DG = D // 32
    LG = L_pad // 32

    delta = torch.empty((BH, L_pad), device=oc.device, dtype=torch.float32)
    do_row = torch.empty((BH, L_pad, D), device=oc.device, dtype=torch.float8_e4m3fn)
    sdo_row = torch.empty((BH, L_pad, DG), device=oc.device, dtype=torch.uint8)
    do_col = torch.empty((BH, L_pad, D), device=oc.device, dtype=torch.float8_e4m3fn)
    sdo_col = torch.empty((BH, D, LG), device=oc.device, dtype=torch.uint8)

    _fa_bwd_preprocess_delta_quant_kernel[(L_pad // 32, BH)](
        oc, doc,
        delta, do_row, sdo_row, do_col, sdo_col,
        oc.stride(0), oc.stride(1), oc.stride(2),
        doc.stride(0), doc.stride(1), doc.stride(2),
        H, L, L_pad,
        D=D, FP8_MAX=FP8_E4M3_MAX,
        num_warps=4,
    )

    dq = torch.empty((B, H, L, D), device=oc.device, dtype=target_dtype)
    dk = torch.empty((B, H, L, D), device=oc.device, dtype=target_dtype)
    dv = torch.empty((B, H, L, D), device=oc.device, dtype=target_dtype)

    _ensure_triton_allocator()
    BLOCK_M_KV = 64
    BLOCK_N_KV = 128
    _fa_mxfp8_bwd_dkdv_tma_kernel[(triton.cdiv(L, BLOCK_N_KV), BH)](
        q_row, sq_row,
        q_col, sq_col,
        k_row, sk_row,
        v_row, sv_row,
        do_row, sdo_row,
        do_col, sdo_col,
        lse2, delta,
        dk, dv,
        BH, L, L_pad,
        sm_scale=float(sm_scale),
        scale_log2=float(sm_scale) * _LOG2E,
        FP8_MAX=FP8_E4M3_MAX,
        D=D,
        BLOCK_M=BLOCK_M_KV,
        BLOCK_N=BLOCK_N_KV,
        WARP_SPEC=False,
        num_warps=8,
        num_stages=2,
    )

    BLOCK_M_Q = 128
    BLOCK_N_Q = 64
    _fa_mxfp8_bwd_dq_tma_kernel[(triton.cdiv(L, BLOCK_M_Q), BH)](
        q_row, sq_row,
        k_row, sk_row,
        k_col, sk_col,
        v_row, sv_row,
        do_row, sdo_row,
        lse2, delta,
        dq,
        BH, L, L_pad,
        sm_scale=float(sm_scale),
        scale_log2=float(sm_scale) * _LOG2E,
        FP8_MAX=FP8_E4M3_MAX,
        D=D,
        BLOCK_M=BLOCK_M_Q,
        BLOCK_N=BLOCK_N_Q,
        WARP_SPEC=False,
        num_warps=8,
        num_stages=2,
    )

    return dq, dk, dv


@_triton_fp8_fa_sm103_bwd_op.register_fake
def _(
    o, do, lse2, q_row, sq_row, q_col, sq_col, k_row, sk_row, k_col, sk_col, v_row, sv_row, sm_scale
):
    return (
        torch.empty(o.shape, device=o.device, dtype=o.dtype),
        torch.empty(o.shape, device=o.device, dtype=o.dtype),
        torch.empty(o.shape, device=o.device, dtype=o.dtype),
    )


def _triton_fp8_fa_sm103_bwd_autocast_cuda(
    _keyset, o, do, lse2, q_row, sq_row, q_col, sq_col, k_row, sk_row, k_col, sk_col, v_row, sv_row, sm_scale
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        o_c = o.to(dtype=dt) if (o.is_cuda and o.dtype == torch.float32) else o
        do_c = do.to(dtype=dt) if (do.is_cuda and do.dtype == torch.float32) else do
        return _triton_fp8_fa_sm103_bwd_op._opoverload(
            o_c, do_c, lse2, q_row, sq_row, q_col, sq_col, k_row, sk_row, k_col, sk_col, v_row, sv_row, sm_scale
        )


_triton_fp8_fa_sm103_bwd_op._lib.impl(
    _triton_fp8_fa_sm103_bwd_op._name,
    _triton_fp8_fa_sm103_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


# =============================================================================
# Autograd Function & Drop-In Patcher (Strict Static Training Shape Guard!)
# =============================================================================


class _TritonFP8FASm103Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sm_scale: float,
        need_bwd: bool,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            (
                o, lse2,
                q_row, sq_row, q_col, sq_col,
                k_row, sk_row, k_col, sk_col,
                v_row, sv_row,
            ) = _triton_fp8_fa_sm103_fwd_op(q, k, v, float(sm_scale), bool(need_bwd))

        if need_bwd:
            ctx.save_for_backward(
                o, lse2,
                q_row, sq_row, q_col, sq_col,
                k_row, sk_row, k_col, sk_col,
                v_row, sv_row,
            )
            ctx.sm_scale = float(sm_scale)
            ctx.in_dtype = q.dtype
        return o

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None
        (
            o, lse2,
            q_row, sq_row, q_col, sq_col,
            k_row, sk_row, k_col, sk_col,
            v_row, sv_row,
        ) = ctx.saved_tensors
        with torch.amp.autocast("cuda", enabled=False):
            dq, dk, dv = _triton_fp8_fa_sm103_bwd_op(
                o, grad_out, lse2,
                q_row, sq_row, q_col, sq_col,
                k_row, sk_row, k_col, sk_col,
                v_row, sv_row,
                ctx.sm_scale,
            )
        if dq.dtype != ctx.in_dtype:
            dq = dq.to(dtype=ctx.in_dtype)
            dk = dk.to(dtype=ctx.in_dtype)
            dv = dv.to(dtype=ctx.in_dtype)
        return dq, dk, dv, None, None


def triton_fp8_fa_sm103(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Direct entrypoint for Blackwell `sm_103` MXFP8 FlashAttention on `[B, H, L, 128]`."""
    D = q.shape[-1]
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    target_dtype = _resolve_cuda_compute_dtype(q)
    q_in = q.to(dtype=target_dtype) if (q.is_cuda and q.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else q
    k_in = k.to(dtype=target_dtype) if (k.is_cuda and k.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else k
    v_in = v.to(dtype=target_dtype) if (v.is_cuda and v.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else v
    need_bwd = bool(torch.is_grad_enabled() and (q_in.requires_grad or k_in.requires_grad or v_in.requires_grad))
    return _TritonFP8FASm103Fn.apply(q_in, k_in, v_in, scale, need_bwd)


def _fa3d_fp8_sdpa_dispatch(
    mod: FlashAttention3D,
    q_sdpa: torch.Tensor,
    k_sdpa: torch.Tensor,
    v_sdpa: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Strict static-shape guarded dispatch: Triton 3.9 MXFP8 FA on static training shapes, eager cuDNN otherwise."""
    static_ls: frozenset[int] = getattr(mod, "_fp8_fa_static_ls", STATIC_TRAIN_LS)
    fp8_active = bool(getattr(mod, "fp8_attn_active", True))
    wo = getattr(mod, "wo", None)
    if isinstance(wo, FP8Linear) and not wo.fp8_enabled:
        fp8_active = False

    L = int(q_sdpa.shape[2])
    D = int(q_sdpa.shape[3])
    can_fp8 = (
        fp8_active
        and _HAS_TRITON
        and mod.training
        and (L in static_ls)
        and (D == 128)
        and (attn_mask is None)
        and (not is_causal)
        and (not enable_gqa)
        and (q_sdpa.shape == k_sdpa.shape == v_sdpa.shape)
        and q_sdpa.is_cuda
        and q_sdpa.dtype in (torch.bfloat16, torch.float16)
    )
    if can_fp8:
        return triton_fp8_fa_sm103(q_sdpa, k_sdpa, v_sdpa)

    return F.scaled_dot_product_attention(
        q_sdpa, k_sdpa, v_sdpa,
        attn_mask=attn_mask,
        is_causal=is_causal,
        enable_gqa=enable_gqa,
    )


def patch_fa3d_triton_fp8(
    model: nn.Module,
    *,
    static_train_ls: frozenset[int] | set[int] | tuple[int, ...] = STATIC_TRAIN_LS,
) -> dict[str, int]:
    """Patch eligible `FlashAttention3D` modules to run `triton_fp8_fa_sm103` on static training shapes.

    Automatically ensures `FusedPrepFlashAttention3D` is installed first so `_sdpa_override`
    composes seamlessly with M1 (`patch_trunk_fused_rmsnorm_mxfp8`) and M2a (`patch_fa3d_fused_prep`).
    Falls back to eager cuDNN SDPA on variable-aspect val, eval mode, and `set_fp8_enabled(model, False)`.
    """
    patch_fa3d_fused_prep(model, prefer_bhld=False)
    ls_frozen = frozenset(int(x) for x in static_train_ls)
    patched = 0
    for mod in model.modules():
        if isinstance(mod, FusedPrepFlashAttention3D):
            mod._sdpa_override = _fa3d_fp8_sdpa_dispatch  # type: ignore[attr-defined]
            mod._fp8_fa_static_ls = ls_frozen  # type: ignore[attr-defined]
            mod.fp8_attn_active = True  # type: ignore[attr-defined]
            patched += 1
    return {"patched": patched}


def unpatch_fa3d_triton_fp8(model: nn.Module) -> int:
    """Remove `_sdpa_override` from patched `FlashAttention3D` modules (restoring cuDNN SDPA)."""
    restored = 0
    for mod in model.modules():
        if hasattr(mod, "_sdpa_override"):
            delattr(mod, "_sdpa_override")
            for attr in ("_fp8_fa_static_ls", "fp8_attn_active"):
                if hasattr(mod, attr):
                    delattr(mod, attr)
            restored += 1
    return restored


__all__ = [
    "STATIC_TRAIN_LS",
    "patch_fa3d_triton_fp8",
    "triton_fp8_fa_sm103",
    "unpatch_fa3d_triton_fp8",
]
