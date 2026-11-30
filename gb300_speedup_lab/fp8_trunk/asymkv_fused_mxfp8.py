"""Track 1+2 Cross-Pollination: Fused `AsymKV-FA3D` + Shared Dual-Axis MXFP8 QKV + `min_hw=24` Guard.

Eliminates the `-8 to -14 ms/step` (at `512^2`) and `-25+ ms/step` (at `T=16`) unfused overhead
left on the table when `AsymKVFlashAttention3D` sets `_skip_fused_shared_qkv = True` and bypasses
both `P0-K3` (`fused_rmsnorm_qkv_mxfp8`) and `M2a` (`fa3d_fused_prep`), while enforcing the
proven `#166` `min_hw=24` geometry guard:

  1. **Built-in `min_hw=24` Geometry Guard (`#166`):**
     - When `min(H, W) < min_hw` (e.g., Stage-1 `256^2` where `Hp=Wp=16 < 24`), transparently
       dispatches to full-res dense `P0-K3` (`fused_rmsnorm_shared_qkv_mxfp8`) + `M2a`
       (`vos_fa3d_qkv_prep_v1` + `fused_bhld_out_proj_mxfp8`), eliminating the `-4.0 pp` `SA-V`
       `8x8` K/V collapse with zero speed loss.
  2. **Fused Asymmetric-KV `(RMSNorm) + Q/KV Dual-Axis SWIZZLE_32_4_4 MXFP8` (`Hp, Wp >= min_hw`):**
     - Preserves prefix (`R=8`) + prompt frame `t=0` at full `1x` resolution and `2x2`-averages
       propagated frames `t=1..T-1` directly inside a Triton 3.9 quantization kernel — zero BF16
       `norm1(x)` HBM write, zero BF16 `x_kv` materialization, zero `F.avg_pool2d` / `torch.cat`
       launches, and 1x shared `(kv_row, kv_col_t)` feeding BOTH `wk` and `wv` (preserving
       separate `wq`, `wk`, `wv`, `wo` `FP8Linear(nn.Linear)` weights for `NorOKLS(2048)`!).
     - Zero-atomic 1-launch fused backward (`_asymkv_rmsnorm_bwd_kernel`) gathering `dq_h` +
       scaled `(dk_kv + dv_kv)` directly into exact `RMSNorm` backward (`dx`, `dw_norm1`).
  3. **Fused Asymmetric-KV Q/K RMSNorm + FOV-Aligned 2D/3D-RoPE + `v0_resid` (`L_q != L_kv`):**
     - Single 1-launch Triton 3.9 forward (`grid=(n_tiles_q + n_tiles_kv, B)`) and zero-atomic
       1-launch persistent backward reading strided upstream SDPA grads zero-copy.
     - Reuses `fused_bhld_out_proj_mxfp8` (`mxfp8_quant_bhld_to_blc_v1`) directly on `attn_out`
       and composes seamlessly with `_sdpa_override` (native `cuDNN 9.26` FP8 SDPA),
       `TrunkCUDAGraph`, `set_fp8_enabled(model, False)` BF16 cooldown, and `eval_eager_guard`.

Blackwell (`sm_103`) guardrails enforced:
  - 100% pure Triton 3.9 (NO `QuACK RMSNorm`), SMEM <= 16 KB/CTA (<< 99 KB), zero `.amax(`.
  - Every `@torch.library.custom_op` explicitly registers `AutocastCUDA` + non-aliasing `register_fake`.
  - Zero persistent scratch buffers; zero edits to frozen `b300_400m_scratch/` or committed modules.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.compile_stem.arch_speedups import AsymKVFlashAttention3D
from second_opt.vos.attention_3d import FlashAttention3D, _apply_norm_and_3d_rope
from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)
from second_opt.vos.models import VOSHybridBlock, _drop_path

from .fa3d_fused_prep import (
    FusedPrepFlashAttention3D,
    fused_bhld_out_proj_mxfp8,
    vos_fa3d_qkv_prep_v1,
)
from .fused_relu2_mxfp8 import _has_module_hooks, _resolve_cuda_compute_dtype
from .fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    _fused_rmsnorm_mxfp8_quant_v1,
    fused_rmsnorm_shared_qkv_mxfp8,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 1. Triton 3.9 Kernels: AsymKV 2x2-Pool RMSNorm -> Dual-Axis MXFP8 & Fused Bwd
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _asymkv_pool_rmsnorm_mxfp8_quant_kernel(
        x_ptr,              # [M_q, D] bf16/fp32 contiguous
        rstd_ptr,           # [M_q] fp32 contiguous (produced by Q RMSNorm kernel)
        w_ptr,              # [D] fp32/bf16 contiguous
        kv_row_ptr,         # [M_kv_pad, D] float8_e4m3fn contiguous
        s_row_u8_ptr,       # flat uint8 view of [num_r_tiles*128, num_c_tiles*4] e8m0
        kv_col_t_ptr,       # [D, M_kv_pad] float8_e4m3fn contiguous (unused if not DUAL_AXIS)
        s_col_u8_ptr,       # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] e8m0
        M_kv,
        M_kv_pad,
        D,
        L_q,
        L_kv,
        R_pre,
        H,
        W,
        H_kv,
        W_kv,
        num_r_tiles,        # cdiv(M_kv_pad, 128)
        num_c_tiles,        # cdiv(D, 128)
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """Fused 2x2-pooled `t>0` (1x prefix & `t=0`) RMSNorm + Dual-Axis SWIZZLE_32_4_4 MXFP8 Quant.

        Each CTA owns one disjoint 32-row (`r_sub`) stripe of `SWIZZLE_32_4_4` -> zero atomics,
        zero races, and exact zero-padding for trailing `M_kv_pad % 128 != 0` stripes.
        """
        pid_r32 = tl.program_id(0).to(tl.int64)
        M_kv64 = tl.full((), M_kv, tl.int64)
        M_pad64 = tl.full((), M_kv_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        Lq64 = tl.full((), L_q, tl.int64)
        Lkv64 = tl.full((), L_kv, tl.int64)
        R64 = tl.full((), R_pre, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        Hkv64 = tl.full((), H_kv, tl.int64)
        Wkv64 = tl.full((), W_kv, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        tile_r = pid_r32 // 4
        r_sub = pid_r32 % 4
        r_local = tl.arange(0, 32).to(tl.int64)
        c_sub = tl.arange(0, 4).to(tl.int64)
        outer_c = tl.arange(0, 128).to(tl.int64)
        col_swiz_base = (outer_c % 32) * 16 + (outer_c // 32) * 4

        # Zero-pad trailing 32-row scale stripes when M_kv_pad % 128 != 0 (e.g. M_kv=11296 -> %128=32!)
        if pid_r32 * 32 >= M_pad64:
            z_row = tl.zeros((32, 4), dtype=tl.uint8)
            z_col = tl.zeros((128,), dtype=tl.uint8)
            for tile_c in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tile_c
                row_tile_base = (tile_r * nc64 + tc64) * 512
                tl.store(
                    s_row_u8_ptr + row_tile_base + r_local[:, None] * 16 + r_sub * 4 + c_sub[None, :],
                    z_row,
                )
                if DUAL_AXIS:
                    col_tile_base = (tc64 * nr64 + tile_r) * 512
                    tl.store(s_col_u8_ptr + col_tile_base + col_swiz_base + r_sub, z_col)
        else:
            r_offs = pid_r32 * 32 + r_local
            r_mask = r_offs < M_kv64
            r_out_mask = r_offs < M_pad64

            # Map each KV row index -> source Q row index(es)
            safe_r = tl.where(r_mask, r_offs, 0)
            b = safe_r // Lkv64
            l_kv = safe_r % Lkv64
            hw = H64 * W64
            n_full = R64 + hw
            is_full = l_kv < n_full

            q00_full = b * Lq64 + l_kv

            hw_kv = Hkv64 * Wkv64
            rem = tl.maximum(l_kv - n_full, 0)
            t_rel = rem // hw_kv
            sp = rem % hw_kv
            hy = sp // Wkv64
            wx = sp % Wkv64
            y0 = hy * 2
            x0 = wx * 2
            q_base = b * Lq64 + R64 + (t_rel + 1) * hw + y0 * W64 + x0

            v01 = (x0 + 1) < W64
            v10 = (y0 + 1) < H64
            v11 = v01 & v10
            cnt = 1.0 + v01.to(tl.float32) + v10.to(tl.float32) + v11.to(tl.float32)
            scale = tl.where(is_full, 1.0, 1.0 / cnt)

            m00 = r_mask
            m01 = r_mask & (~is_full) & v01
            m10 = r_mask & (~is_full) & v10
            m11 = r_mask & (~is_full) & v11

            idx00 = tl.where(m00, tl.where(is_full, q00_full, q_base), 0)
            idx01 = tl.where(m01, q_base + 1, 0)
            idx10 = tl.where(m10, q_base + W64, 0)
            idx11 = tl.where(m11, q_base + W64 + 1, 0)

            r00 = tl.load(rstd_ptr + idx00, mask=m00, other=0.0).to(tl.float32) * scale
            r01 = tl.load(rstd_ptr + idx01, mask=m01, other=0.0).to(tl.float32) * scale
            r10 = tl.load(rstd_ptr + idx10, mask=m10, other=0.0).to(tl.float32) * scale
            r11 = tl.load(rstd_ptr + idx11, mask=m11, other=0.0).to(tl.float32) * scale

            any_pooled = tl.sum((r_mask & (~is_full)).to(tl.int32), axis=0) > 0

            # Stream across 128-col tiles (16 KB FP32 working set; w[c] factors outside the 2x2 average!)
            for tile_c in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tile_c
                c_offs = tc64 * 128 + outer_c
                c_mask = c_offs < D64
                m_out = r_out_mask[:, None] & c_mask[None, :]
                w_val = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)

                x00 = tl.load(
                    x_ptr + idx00[:, None] * D64 + c_offs[None, :],
                    mask=m00[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc = x00 * r00[:, None]
                if any_pooled:
                    x01 = tl.load(
                        x_ptr + idx01[:, None] * D64 + c_offs[None, :],
                        mask=m01[:, None] & c_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    x10 = tl.load(
                        x_ptr + idx10[:, None] * D64 + c_offs[None, :],
                        mask=m10[:, None] & c_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    x11 = tl.load(
                        x_ptr + idx11[:, None] * D64 + c_offs[None, :],
                        mask=m11[:, None] & c_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc = acc + x01 * r01[:, None] + x10 * r10[:, None] + x11 * r11[:, None]

                y = acc * w_val[None, :]  # [32, 128] FP32 (16 KB)

                # Row-wise 1x32 MXFP8 + SWIZZLE_32_4_4
                y_3d = tl.reshape(y, (32, 4, 32))
                row_amax = tl.max(tl.abs(y_3d), axis=2)  # [32, 4]
                r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
                r_exp = (r_i32 >> 23) & 0xFF
                r_frac = (r_i32 & 0x7FFFFF) != 0
                s_row_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
                s_row_f32 = tl.cast(tl.maximum(s_row_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_row = tl.reshape(
                    tl.clamp(y_3d / s_row_f32[:, :, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv),
                    (32, 128),
                )
                tl.store(kv_row_ptr + r_offs[:, None] * D64 + c_offs[None, :], q_row, mask=m_out)
                row_tile_base = (tile_r * nc64 + tc64) * 512
                tl.store(
                    s_row_u8_ptr + row_tile_base + r_local[:, None] * 16 + r_sub * 4 + c_sub[None, :],
                    s_row_u8,
                )

                # Col-wise 32x1 MXFP8 + transpose + SWIZZLE_32_4_4 directly from register tile `y`
                if DUAL_AXIS:
                    col_amax = tl.max(tl.abs(y), axis=0)  # [128]
                    c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                    c_exp = (c_i32 >> 23) & 0xFF
                    c_frac = (c_i32 & 0x7FFFFF) != 0
                    s_col_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                    s_col_f32 = tl.cast(tl.maximum(s_col_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                    q_col = tl.clamp(y / s_col_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    qt = tl.trans(q_col)  # [128, 32]
                    tl.store(
                        kv_col_t_ptr + c_offs[:, None] * M_pad64 + r_offs[None, :],
                        qt,
                        mask=c_mask[:, None] & r_out_mask[None, :],
                    )
                    col_tile_base = (tc64 * nr64 + tile_r) * 512
                    tl.store(s_col_u8_ptr + col_tile_base + col_swiz_base + r_sub, s_col_u8)

    @triton.jit
    def _asymkv_rmsnorm_bwd_kernel(
        x_ptr,              # [M_q, D]
        w_ptr,              # [D]
        rstd_ptr,           # [M_q] fp32
        dq_ptr,             # [M_q, D] (unused if not HAS_DQ)
        dk_ptr,             # [M_kv, D] (unused if not HAS_DK)
        dv_ptr,             # [M_kv, D] (unused if not HAS_DV)
        dx_ptr,             # [M_q, D]
        dw_part_ptr,        # [n_progs, D] fp32
        M_q,
        L_q,
        L_kv,
        R_pre,
        H,
        W,
        H_kv,
        W_kv,
        D: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_DQ: tl.constexpr,
        HAS_DK: tl.constexpr,
        HAS_DV: tl.constexpr,
    ):
        """Zero-atomic 1-launch fused `P^T` unpool-gather + 3-way RMSNorm backward."""
        pid = tl.program_id(0).to(tl.int64)
        Mq64 = tl.full((), M_q, tl.int64)
        Lq64 = tl.full((), L_q, tl.int64)
        Lkv64 = tl.full((), L_kv, tl.int64)
        R64 = tl.full((), R_pre, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        Hkv64 = tl.full((), H_kv, tl.int64)
        Wkv64 = tl.full((), W_kv, tl.int64)
        D64 = tl.full((), D, tl.int64)
        hw = H64 * W64
        n_full = R64 + hw
        hw_kv = Hkv64 * Wkv64

        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = cols < D64
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        start_row = pid * ROWS_PER_PROG
        end_row = tl.minimum(start_row + ROWS_PER_PROG, Mq64)
        row = start_row
        while row < end_row:
            off_q = row * D64 + cols
            x = tl.load(x_ptr + off_q, mask=mask, other=0.0).to(tl.float32)

            if HAS_DQ:
                dy = tl.load(dq_ptr + off_q, mask=mask, other=0.0).to(tl.float32)
            else:
                dy = tl.zeros((BLOCK_D,), dtype=tl.float32)

            if HAS_DK or HAS_DV:
                b = row // Lq64
                l_q = row % Lq64
                if l_q < n_full:
                    kv_idx = b * Lkv64 + l_q
                    scale = 1.0
                else:
                    rem = l_q - n_full
                    t_rel = rem // hw
                    sp = rem % hw
                    y_sp = sp // W64
                    x_sp = sp % W64
                    hy = y_sp // 2
                    wx = x_sp // 2
                    kv_idx = b * Lkv64 + n_full + t_rel * hw_kv + hy * Wkv64 + wx
                    cy = tl.where((hy * 2 + 1) < H64, 2.0, 1.0)
                    cx = tl.where((wx * 2 + 1) < W64, 2.0, 1.0)
                    scale = 1.0 / (cy * cx)
                off_kv = kv_idx * D64 + cols
                kv_g = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if HAS_DK:
                    kv_g = kv_g + tl.load(dk_ptr + off_kv, mask=mask, other=0.0).to(tl.float32)
                if HAS_DV:
                    kv_g = kv_g + tl.load(dv_ptr + off_kv, mask=mask, other=0.0).to(tl.float32)
                dy = dy + scale * kv_g

            rstd = tl.load(rstd_ptr + row)
            xhat = x * rstd
            dw_acc += dy * xhat
            wdy = dy * w
            c = tl.sum(wdy * xhat, axis=0) / D
            dx_val = (wdy - xhat * c) * rstd
            tl.store(dx_ptr + off_q, dx_val, mask=mask)
            row += 1

        tl.store(dw_part_ptr + pid * D64 + cols, dw_acc, mask=mask)

    # =========================================================================
    # 2. Triton 3.9 Kernels: Fused AsymKV Q/K RMSNorm + FOV-2D-RoPE + v0_resid
    # =========================================================================

    @triton.jit
    def _asymkv_fa3d_qkv_prep_fwd_kernel(
        q_in_ptr,               # [B, L_q, H_Q, D] contiguous
        k_in_ptr,               # [B, L_kv, H_KV, D] contiguous
        v_in_ptr,               # [B, L_kv, H_KV, D] contiguous (unused if not PROCESS_V)
        v0_ptr,                 # [B, L_kv, H_KV, D] contiguous (unused if not HAS_V0)
        qw_ptr,                 # [D] (unused if not USE_Q_NORM)
        kw_ptr,                 # [D] (unused if not USE_K_NORM)
        v_logit_ptr,            # [H_KV] fp32 (unused if not HAS_V_LAM)
        cos_q_ptr, sin_q_ptr,   # [L_q - n_prefix, HALF_D] fp32 (unused if not USE_ROPE)
        cos_k_ptr, sin_k_ptr,   # [L_kv - n_prefix, HALF_D] fp32 (unused if not USE_ROPE)
        q_out_ptr,              # [B, L_q, H_Q, D] or [B, H_Q, L_q, D]
        k_out_ptr,              # [B, L_kv, H_KV, D] or [B, H_KV, L_kv, D]
        v_out_ptr,              # [B, L_kv, H_KV, D] or [B, H_KV, L_kv, D] (unused if not PROCESS_V)
        rstd_q_ptr,             # [B * L_q, H_Q] fp32 (unused if not USE_Q_NORM)
        rstd_k_ptr,             # [B * L_kv, H_KV] fp32 (unused if not USE_K_NORM)
        L_q,
        L_kv,
        n_prefix,
        n_tiles_q,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PROCESS_V: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """1-launch fused Q(L_q) + K/V(L_kv) QK-Norm + FOV-aligned 2D/3D-RoPE + v0_resid."""
        pid_tile = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)

        Lq64 = tl.full((), L_q, tl.int64)
        Lkv64 = tl.full((), L_kv, tl.int64)
        NP64 = tl.full((), n_prefix, tl.int64)
        NTQ64 = tl.full((), n_tiles_q, tl.int64)
        HQ64 = tl.full((), H_Q, tl.int64)
        HKV64 = tl.full((), H_KV, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HD64

        if pid_tile < NTQ64:
            # --- Q tile on [0, L_q) ---
            l_offs = pid_tile * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
            l_mask = l_offs < Lq64
            m = l_mask[:, None] & d_mask[None, :]
            bl_offs = b * Lq64 + l_offs

            if USE_ROPE:
                is_patch = l_offs >= NP64
                p_pos = tl.maximum(l_offs - NP64, 0)
                pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
                cos = tl.load(cos_q_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
                sin = tl.load(sin_q_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                qw2 = tl.load(qw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)

            q_in_bl = bl_offs[:, None] * (HQ64 * D64)
            for h in range(0, H_Q):
                h64 = tl.full((), 1, tl.int64) * h
                in_base = q_in_bl + h64 * D64
                x1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                x2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_Q_NORM:
                    ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                    rstd = tl.math.rsqrt(ms + eps)
                    tl.store(rstd_q_ptr + bl_offs * HQ64 + h64, rstd, mask=l_mask)
                    u1 = x1 * rstd[:, None] * qw1[None, :]
                    u2 = x2 * rstd[:, None] * qw2[None, :]
                else:
                    u1 = x1
                    u2 = x2
                if USE_ROPE:
                    y1 = u1 * cos - u2 * sin
                    y2 = u1 * sin + u2 * cos
                else:
                    y1 = u1
                    y2 = u2
                if OUT_BHLD:
                    out_base = ((b * HQ64 + h64) * Lq64 + l_offs[:, None]) * D64
                else:
                    out_base = in_base
                tl.store(q_out_ptr + out_base + d_offs[None, :], y1, mask=m)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=m)
        else:
            # --- K & V tile on [0, L_kv) ---
            kv_tile = pid_tile - NTQ64
            l_offs = kv_tile * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
            l_mask = l_offs < Lkv64
            m = l_mask[:, None] & d_mask[None, :]
            bl_offs = b * Lkv64 + l_offs

            if USE_ROPE:
                is_patch = l_offs >= NP64
                p_pos = tl.maximum(l_offs - NP64, 0)
                pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
                cos = tl.load(cos_k_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
                sin = tl.load(sin_k_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                kw2 = tl.load(kw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)

            kv_in_bl = bl_offs[:, None] * (HKV64 * D64)
            for h in range(0, H_KV):
                h64 = tl.full((), 1, tl.int64) * h
                in_base = kv_in_bl + h64 * D64
                if OUT_BHLD:
                    out_base = ((b * HKV64 + h64) * Lkv64 + l_offs[:, None]) * D64
                else:
                    out_base = in_base

                x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_K_NORM:
                    ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                    rstd = tl.math.rsqrt(ms + eps)
                    tl.store(rstd_k_ptr + bl_offs * HKV64 + h64, rstd, mask=l_mask)
                    u1 = x1 * rstd[:, None] * kw1[None, :]
                    u2 = x2 * rstd[:, None] * kw2[None, :]
                else:
                    u1 = x1
                    u2 = x2
                if USE_ROPE:
                    y1 = u1 * cos - u2 * sin
                    y2 = u1 * sin + u2 * cos
                else:
                    y1 = u1
                    y2 = u2
                tl.store(k_out_ptr + out_base + d_offs[None, :], y1, mask=m)
                tl.store(k_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=m)

                if PROCESS_V:
                    v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    if HAS_V0:
                        v0_1 = tl.load(v0_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                        v0_2 = tl.load(v0_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                        if HAS_V_LAM:
                            lam = tl.sigmoid(tl.load(v_logit_ptr + h64).to(tl.float32))
                        else:
                            lam = 0.5
                        vo1 = (1.0 - lam) * v1 + lam * v0_1
                        vo2 = (1.0 - lam) * v2 + lam * v0_2
                    else:
                        vo1 = v1
                        vo2 = v2
                    tl.store(v_out_ptr + out_base + d_offs[None, :], vo1, mask=m)
                    tl.store(v_out_ptr + out_base + HD64 + d_offs[None, :], vo2, mask=m)

    @triton.jit
    def _asymkv_fa3d_qkv_prep_bwd_kernel(
        q_in_ptr, k_in_ptr, v_in_ptr, v0_ptr,
        qw_ptr, kw_ptr, v_logit_ptr,
        rstd_q_ptr, rstd_k_ptr,
        cos_q_ptr, sin_q_ptr,
        cos_k_ptr, sin_k_ptr,
        dq_out_ptr, dk_out_ptr, dv_out_ptr,
        dq_in_ptr, dk_in_ptr, dv_in_ptr, dv0_ptr,
        dqw_part_ptr, dkw_part_ptr, dvlam_part_ptr,
        sq_b, sq_l, sq_h,
        sk_b, sk_l, sk_h,
        sv_b, sv_l, sv_h,
        B, L_q, L_kv, n_prefix,
        n_tiles_q,
        n_tiles_kv,
        n_tiles_q_tot,
        total_tiles,
        TILES_PER_PROG,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PROCESS_V: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """Zero-atomic 1-launch persistent backward reading arbitrary-stride `(dq_out, dk_out, dv_out)`."""
        pid = tl.program_id(0).to(tl.int64)
        Lq64 = tl.full((), L_q, tl.int64)
        Lkv64 = tl.full((), L_kv, tl.int64)
        NP64 = tl.full((), n_prefix, tl.int64)
        HQ64 = tl.full((), H_Q, tl.int64)
        HKV64 = tl.full((), H_KV, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        ntq64 = tl.full((), n_tiles_q, tl.int64)
        ntkv64 = tl.full((), n_tiles_kv, tl.int64)
        ntq_tot64 = tl.full((), n_tiles_q_tot, tl.int64)
        tot64 = tl.full((), total_tiles, tl.int64)
        tpp64 = tl.full((), TILES_PER_PROG, tl.int64)

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HD64

        if USE_Q_NORM:
            qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            qw2 = tl.load(qw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dqw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dqw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        if USE_K_NORM:
            kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            kw2 = tl.load(kw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dkw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dkw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        if PROCESS_V and HAS_V0 and HAS_V_LAM:
            for h in range(0, H_KV):
                h64 = tl.full((), 1, tl.int64) * h
                tl.store(dvlam_part_ptr + pid * HKV64 + h64, 0.0)

        t_start = pid * tpp64
        t_end = tl.minimum(t_start + tpp64, tot64)
        t_cur = t_start
        while t_cur < t_end:
            if t_cur < ntq_tot64:
                b = t_cur // ntq64
                tl_idx = t_cur % ntq64
                l_offs = tl_idx * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
                l_mask = l_offs < Lq64
                m = l_mask[:, None] & d_mask[None, :]
                bl_offs = b * Lq64 + l_offs

                if USE_ROPE:
                    is_patch = l_offs >= NP64
                    p_pos = tl.maximum(l_offs - NP64, 0)
                    pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
                    cos = tl.load(cos_q_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
                    sin = tl.load(sin_q_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

                q_in_bl = bl_offs[:, None] * (HQ64 * D64)
                for h in range(0, H_Q):
                    h64 = tl.full((), 1, tl.int64) * h
                    dq_o_base = b * sq_b + l_offs[:, None] * sq_l + h64 * sq_h
                    dy1 = tl.load(dq_out_ptr + dq_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    dy2 = tl.load(dq_out_ptr + dq_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    if USE_ROPE:
                        du1 = dy1 * cos + dy2 * sin
                        du2 = -dy1 * sin + dy2 * cos
                    else:
                        du1 = dy1
                        du2 = dy2
                    in_base = q_in_bl + h64 * D64
                    if USE_Q_NORM:
                        x1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                        x2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_q_ptr + bl_offs * HQ64 + h64, mask=l_mask, other=0.0).to(tl.float32)
                        xh1 = x1 * rstd[:, None]
                        xh2 = x2 * rstd[:, None]
                        dqw1_acc += tl.sum(tl.where(m, du1 * xh1, 0.0), axis=0)
                        dqw2_acc += tl.sum(tl.where(m, du2 * xh2, 0.0), axis=0)
                        wdu1 = du1 * qw1[None, :]
                        wdu2 = du2 * qw2[None, :]
                        c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                        dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                        dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                    else:
                        dx1 = du1
                        dx2 = du2
                    tl.store(dq_in_ptr + in_base + d_offs[None, :], dx1, mask=m)
                    tl.store(dq_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=m)
            else:
                t_kv = t_cur - ntq_tot64
                b = t_kv // ntkv64
                tl_idx = t_kv % ntkv64
                l_offs = tl_idx * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
                l_mask = l_offs < Lkv64
                m = l_mask[:, None] & d_mask[None, :]
                bl_offs = b * Lkv64 + l_offs

                if USE_ROPE:
                    is_patch = l_offs >= NP64
                    p_pos = tl.maximum(l_offs - NP64, 0)
                    pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
                    cos = tl.load(cos_k_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
                    sin = tl.load(sin_k_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

                kv_in_bl = bl_offs[:, None] * (HKV64 * D64)
                for h in range(0, H_KV):
                    h64 = tl.full((), 1, tl.int64) * h
                    dk_o_base = b * sk_b + l_offs[:, None] * sk_l + h64 * sk_h
                    dy1 = tl.load(dk_out_ptr + dk_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    dy2 = tl.load(dk_out_ptr + dk_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    if USE_ROPE:
                        du1 = dy1 * cos + dy2 * sin
                        du2 = -dy1 * sin + dy2 * cos
                    else:
                        du1 = dy1
                        du2 = dy2
                    in_base = kv_in_bl + h64 * D64
                    if USE_K_NORM:
                        x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                        x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_k_ptr + bl_offs * HKV64 + h64, mask=l_mask, other=0.0).to(tl.float32)
                        xh1 = x1 * rstd[:, None]
                        xh2 = x2 * rstd[:, None]
                        dkw1_acc += tl.sum(tl.where(m, du1 * xh1, 0.0), axis=0)
                        dkw2_acc += tl.sum(tl.where(m, du2 * xh2, 0.0), axis=0)
                        wdu1 = du1 * kw1[None, :]
                        wdu2 = du2 * kw2[None, :]
                        c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                        dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                        dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                    else:
                        dx1 = du1
                        dx2 = du2
                    tl.store(dk_in_ptr + in_base + d_offs[None, :], dx1, mask=m)
                    tl.store(dk_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=m)

                    if PROCESS_V:
                        dv_o_base = b * sv_b + l_offs[:, None] * sv_l + h64 * sv_h
                        dv1 = tl.load(dv_out_ptr + dv_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                        dv2 = tl.load(dv_out_ptr + dv_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                        if HAS_V0:
                            if HAS_V_LAM:
                                lam = tl.sigmoid(tl.load(v_logit_ptr + h64).to(tl.float32))
                                v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                                v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                                v0_1 = tl.load(v0_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                                v0_2 = tl.load(v0_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                                dlam_t = tl.sum(
                                    tl.where(m, dv1 * (v0_1 - v1) + dv2 * (v0_2 - v2), 0.0)
                                ) * (lam * (1.0 - lam))
                                prev = tl.load(dvlam_part_ptr + pid * HKV64 + h64)
                                tl.store(dvlam_part_ptr + pid * HKV64 + h64, prev + dlam_t)
                            else:
                                lam = 0.5
                            tl.store(dv_in_ptr + in_base + d_offs[None, :], (1.0 - lam) * dv1, mask=m)
                            tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], (1.0 - lam) * dv2, mask=m)
                            tl.store(dv0_ptr + in_base + d_offs[None, :], lam * dv1, mask=m)
                            tl.store(dv0_ptr + in_base + HD64 + d_offs[None, :], lam * dv2, mask=m)
                        else:
                            tl.store(dv_in_ptr + in_base + d_offs[None, :], dv1, mask=m)
                            tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], dv2, mask=m)

            t_cur += 1

        if USE_Q_NORM:
            tl.store(dqw_part_ptr + pid * D64 + d_offs, dqw1_acc, mask=d_mask)
            tl.store(dqw_part_ptr + pid * D64 + HD64 + d_offs, dqw2_acc, mask=d_mask)
        if USE_K_NORM:
            tl.store(dkw_part_ptr + pid * D64 + d_offs, dkw1_acc, mask=d_mask)
            tl.store(dkw_part_ptr + pid * D64 + HD64 + d_offs, dkw2_acc, mask=d_mask)


# =============================================================================
# 3. `torch.library.custom_op` Registrations (AutocastCUDA + FakeTensor Safe)
# =============================================================================


def _asymkv_pool_rmsnorm_pytorch_ref(
    x_2d: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    R_pre: int,
) -> torch.Tensor:
    """Exact FP32 reference for prefix+t0 full-res + `t>0` 2x2-avg pooled RMSNorm."""
    D = x_2d.shape[1]
    L_q = R_pre + T * H * W
    y_full = (x_2d.float() * rstd.float().unsqueeze(-1) * weight.float().unsqueeze(0)).view(B, L_q, D)
    x_sp = (y_full[:, R_pre:] if R_pre > 0 else y_full).view(B, T, H, W, D)
    y_t0 = x_sp[:, 0].reshape(B, H * W, D)
    x_rest = x_sp[:, 1:].reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2)
    y_rest4 = F.avg_pool2d(x_rest, kernel_size=2, stride=2, ceil_mode=((H % 2 != 0) or (W % 2 != 0)))
    H_kv, W_kv = int(y_rest4.shape[-2]), int(y_rest4.shape[-1])
    y_rest = y_rest4.permute(0, 2, 3, 1).reshape(B, (T - 1) * H_kv * W_kv, D)
    parts = [y_full[:, :R_pre], y_t0, y_rest] if R_pre > 0 else [y_t0, y_rest]
    return torch.cat(parts, dim=1).reshape(-1, D).contiguous()


@torch.library.custom_op("gb300_lab::asymkv_pool_rmsnorm_mxfp8_quant_v1", mutates_args=())
def _asymkv_pool_rmsnorm_mxfp8_quant_v1(
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    R_pre: int,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(kv_row, s_kv_row, kv_col_t, s_kv_col)` for AsymKV pooled RMSNorm tokens."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [M_q, D] x, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    rc = rstd.float().contiguous()
    wc = weight.contiguous()
    M_q, D = xc.shape
    if D % 32 != 0:
        raise ValueError(f"MXFP8 requires D % 32 == 0, got D={D}")
    L_q = R_pre + T * H * W
    if M_q != B * L_q:
        raise ValueError(f"M_q={M_q} != B*L_q={B * L_q}")
    H_kv = (H + 1) // 2
    W_kv = (W + 1) // 2
    L_kv = R_pre + H * W + (T - 1) * H_kv * W_kv
    M_kv = B * L_kv
    M_kv_pad = _pad_up(M_kv, 32)
    out_fp8 = torch.float8_e4m3fn

    if _HAS_TRITON and xc.is_cuda:
        num_r_tiles = _ceil_div(M_kv_pad, 128)
        num_c_tiles = _ceil_div(D, 128)
        kv_row = torch.empty((M_kv_pad, D), device=xc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.uint8)
        if dual_axis:
            kv_col_t = torch.empty((D, M_kv_pad), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.uint8)
        else:
            kv_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        _asymkv_pool_rmsnorm_mxfp8_quant_kernel[(num_r_tiles * 4,)](
            xc,
            rc,
            wc,
            kv_row,
            s_row_u8,
            kv_col_t,
            s_col_u8,
            M_kv,
            M_kv_pad,
            D,
            L_q,
            L_kv,
            R_pre,
            H,
            W,
            H_kv,
            W_kv,
            num_r_tiles,
            num_c_tiles,
            FP8_MAX=FP8_E4M3_MAX,
            DUAL_AXIS=bool(dual_axis),
            num_warps=4,
            num_stages=2,
        )
        s_row = s_row_u8.view(torch.float8_e8m0fnu)
        s_col = s_col_u8.view(torch.float8_e8m0fnu) if dual_axis else s_col_u8
        return kv_row, s_row, kv_col_t, s_col

    y_kv = _asymkv_pool_rmsnorm_pytorch_ref(xc, rc, wc, B, T, H, W, R_pre)
    y_kv_pad = F.pad(y_kv, (0, 0, 0, M_kv_pad - M_kv)) if M_kv_pad > M_kv else y_kv
    kv_row, s_row = _quantize_mxfp8_axis_pytorch(y_kv_pad)
    if dual_axis:
        kv_col_t, s_col = _quantize_mxfp8_axis_pytorch(y_kv_pad.t().contiguous())
    else:
        kv_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.uint8)
    return kv_row, s_row, kv_col_t, s_col


@_asymkv_pool_rmsnorm_mxfp8_quant_v1.register_fake
def _(
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    R_pre: int,
    dual_axis: bool,
):
    D = x.shape[1]
    H_kv = (H + 1) // 2
    W_kv = (W + 1) // 2
    M_kv = B * (R_pre + H * W + (T - 1) * H_kv * W_kv)
    M_kv_pad = _pad_up(M_kv, 32)
    num_r_tiles = _ceil_div(M_kv_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    out_fp8 = torch.float8_e4m3fn
    kv_row = torch.empty((M_kv_pad, D), device=x.device, dtype=out_fp8)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        kv_col_t = torch.empty((D, M_kv_pad), device=x.device, dtype=out_fp8)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=x.device, dtype=torch.float8_e8m0fnu)
    else:
        kv_col_t = torch.empty((0,), device=x.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=x.device, dtype=torch.uint8)
    return kv_row, s_row, kv_col_t, s_col


def _asymkv_pool_rmsnorm_autocast_cuda(
    _keyset,
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    R_pre: int,
    dual_axis: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        xc = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
        return _asymkv_pool_rmsnorm_mxfp8_quant_v1._opoverload(xc, rstd, weight, B, T, H, W, R_pre, dual_axis)


_asymkv_pool_rmsnorm_mxfp8_quant_v1._lib.impl(
    _asymkv_pool_rmsnorm_mxfp8_quant_v1._name,
    _asymkv_pool_rmsnorm_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::asymkv_rmsnorm_bwd_v1", mutates_args=())
def _asymkv_rmsnorm_bwd_v1(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    R_pre: int,
    has_dq: bool,
    has_dk: bool,
    has_dv: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 3-way `(dq_h, dk_kv, dv_kv) -> (dx, dw_norm1)` backward for AsymKV RMSNorm."""
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    wc = weight.contiguous()
    rc = rstd.float().contiguous()
    M_q, D = xc.shape
    L_q = R_pre + T * H * W
    H_kv = (H + 1) // 2
    W_kv = (W + 1) // 2
    L_kv = R_pre + H * W + (T - 1) * H_kv * W_kv

    dqc = dq.contiguous() if has_dq else xc
    dkc = dk.contiguous() if has_dk else xc
    dvc = dv.contiguous() if has_dv else xc

    if _HAS_TRITON and xc.is_cuda and D <= 8192:
        dx = torch.empty((M_q, D), device=xc.device, dtype=xc.dtype)
        n_progs = min(max(1, _ceil_div(M_q, 16)), 296)
        rows_per_prog = _ceil_div(M_q, n_progs)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        num_warps = 8 if block_d >= 2048 else (4 if block_d >= 512 else 2)
        _asymkv_rmsnorm_bwd_kernel[(n_progs,)](
            xc,
            wc,
            rc,
            dqc,
            dkc,
            dvc,
            dx,
            dw_part,
            M_q,
            L_q,
            L_kv,
            R_pre,
            H,
            W,
            H_kv,
            W_kv,
            D=D,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_D=block_d,
            HAS_DQ=bool(has_dq),
            HAS_DK=bool(has_dk),
            HAS_DV=bool(has_dv),
            num_warps=num_warps,
        )
        dw = dw_part.sum(dim=0).to(dtype=weight.dtype)
        return dx, dw

    # Exact PyTorch fallback
    dy = dq.float() if has_dq else torch.zeros((M_q, D), device=xc.device, dtype=torch.float32)
    if has_dk or has_dv:
        kv_g = (dk.float() if has_dk else 0.0) + (dv.float() if has_dv else 0.0)
        kv_g3 = kv_g.view(B, L_kv, D)
        n_full = R_pre + H * W
        dy3 = dy.view(B, L_q, D).clone()
        dy3[:, :n_full] += kv_g3[:, :n_full]
        g_rest = kv_g3[:, n_full:].view(B * (T - 1), H_kv, W_kv, D)
        # Exact adjoint of avg_pool2d(kernel=2, stride=2, ceil_mode=odd)
        g_up = g_rest.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)[:, :H, :W, :]
        cy = torch.full((H,), 2.0, device=xc.device, dtype=torch.float32)
        cx = torch.full((W,), 2.0, device=xc.device, dtype=torch.float32)
        if H % 2 == 1:
            cy[-1] = 1.0
        if W % 2 == 1:
            cx[-1] = 1.0
        inv_cnt = 1.0 / (cy[:, None] * cx[None, :])
        g_up = g_up * inv_cnt.view(1, H, W, 1)
        dy3[:, n_full:] += g_up.reshape(B, (T - 1) * H * W, D)
        dy = dy3.reshape(M_q, D)

    xhat = xc.float() * rc.unsqueeze(-1)
    dw = (dy * xhat).sum(dim=0).to(dtype=weight.dtype)
    wdy = dy * wc.float().unsqueeze(0)
    c = (wdy * xhat).mean(dim=-1, keepdim=True)
    dx = ((wdy - xhat * c) * rc.unsqueeze(-1)).to(dtype=xc.dtype)
    return dx, dw


@_asymkv_rmsnorm_bwd_v1.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    R_pre: int,
    has_dq: bool,
    has_dk: bool,
    has_dv: bool,
):
    return torch.empty_like(x), torch.empty_like(weight)


def _asymkv_rmsnorm_bwd_autocast_cuda(
    _keyset,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    R_pre: int,
    has_dq: bool,
    has_dk: bool,
    has_dv: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        xc = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
        return _asymkv_rmsnorm_bwd_v1._opoverload(
            xc, weight, rstd, dq, dk, dv, B, T, H, W, R_pre, has_dq, has_dk, has_dv
        )


_asymkv_rmsnorm_bwd_v1._lib.impl(
    _asymkv_rmsnorm_bwd_v1._name,
    _asymkv_rmsnorm_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::asymkv_fa3d_qkv_prep_fwd_v1", mutates_args=())
def _asymkv_fa3d_qkv_prep_fwd_v1(
    q: torch.Tensor,            # [B, L_q, H_Q, D]
    k: torch.Tensor,            # [B, L_kv, H_KV, D]
    v: torch.Tensor,            # [B, L_kv, H_KV, D]
    v0: torch.Tensor,           # [B, L_kv, H_KV, D] or empty
    q_norm_w: torch.Tensor,     # [D] or empty
    k_norm_w: torch.Tensor,     # [D] or empty
    v_logit: torch.Tensor,      # [H_KV] fp32 or empty
    cos_q: torch.Tensor,        # [L_q - n_prefix, D//2] or empty
    sin_q: torch.Tensor,        # [L_q - n_prefix, D//2] or empty
    cos_k: torch.Tensor,        # [L_kv - n_prefix, D//2] or empty
    sin_k: torch.Tensor,        # [L_kv - n_prefix, D//2] or empty
    eps: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(q_out, k_out, v_out, rstd_q, rstd_k)` for asymmetric `L_q != L_kv` FA3D."""
    target_dtype = _resolve_cuda_compute_dtype(q)
    qc = (q.to(dtype=target_dtype) if q.dtype != target_dtype else q).contiguous()
    kc = (k.to(dtype=target_dtype) if k.dtype != target_dtype else k).contiguous()
    vc = (v.to(dtype=target_dtype) if v.dtype != target_dtype else v).contiguous()
    B, L_q, H_Q, D = qc.shape
    _, L_kv, H_KV, _ = kc.shape
    if D % 2 != 0:
        raise ValueError(f"Expected even head_dim D, got {D}")
    half_d = D // 2

    v0c = (v0.to(dtype=target_dtype) if v0.dtype != target_dtype else v0).contiguous() if has_v0 else vc
    qwc = q_norm_w.contiguous() if use_q_norm else qc
    kwc = k_norm_w.contiguous() if use_k_norm else kc
    vlc = v_logit.float().contiguous() if has_v_lam else qc
    cq = cos_q.float().contiguous() if use_rope else qc
    sq = sin_q.float().contiguous() if use_rope else qc
    ck = cos_k.float().contiguous() if use_rope else kc
    sk = sin_k.float().contiguous() if use_rope else kc

    if _HAS_TRITON and qc.is_cuda and D <= 512 and qc.dtype in (torch.bfloat16, torch.float16, torch.float32):
        q_shape = (B, H_Q, L_q, D) if out_bhld else (B, L_q, H_Q, D)
        kv_shape = (B, H_KV, L_kv, D) if out_bhld else (B, L_kv, H_KV, D)
        q_out = torch.empty(q_shape, device=qc.device, dtype=qc.dtype)
        k_out = torch.empty(kv_shape, device=kc.device, dtype=kc.dtype)
        v_out = torch.empty(kv_shape, device=vc.device, dtype=vc.dtype) if process_v else torch.empty((0,), device=vc.device, dtype=vc.dtype)
        rstd_q = torch.empty((B * L_q, H_Q), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((B * L_kv, H_KV), device=kc.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=kc.device, dtype=torch.float32)

        block_l = 32
        block_hd = max(16, triton.next_power_of_2(half_d))
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        _asymkv_fa3d_qkv_prep_fwd_kernel[(n_tiles_q + n_tiles_kv, B)](
            qc, kc, vc, v0c, qwc, kwc, vlc,
            cq, sq, ck, sk,
            q_out, k_out, v_out, rstd_q, rstd_k,
            L_q, L_kv, int(n_prefix), n_tiles_q,
            H_Q=H_Q,
            H_KV=H_KV,
            HALF_D=half_d,
            eps=float(eps),
            USE_Q_NORM=bool(use_q_norm),
            USE_K_NORM=bool(use_k_norm),
            USE_ROPE=bool(use_rope),
            PROCESS_V=bool(process_v),
            HAS_V0=bool(has_v0),
            HAS_V_LAM=bool(has_v_lam),
            OUT_BHLD=bool(out_bhld),
            BLOCK_L=block_l,
            BLOCK_HD=block_hd,
            num_warps=4,
            num_stages=2,
        )
        return q_out, k_out, v_out, rstd_q, rstd_k

    # Exact PyTorch fallback (handles CPU, FP64 gradcheck, D > 512)
    acc_dt = torch.float64 if qc.dtype == torch.float64 else torch.float32
    qf = qc.to(dtype=acc_dt)
    if use_q_norm:
        rstd_q = torch.rsqrt(qf.square().mean(dim=-1) + float(eps)).reshape(B * L_q, H_Q)
        qf = qf * rstd_q.view(B, L_q, H_Q, 1) * q_norm_w.to(dtype=acc_dt).view(1, 1, 1, D)
    else:
        rstd_q = torch.empty((0,), device=qc.device, dtype=acc_dt)

    kf = kc.to(dtype=acc_dt)
    if use_k_norm:
        rstd_k = torch.rsqrt(kf.square().mean(dim=-1) + float(eps)).reshape(B * L_kv, H_KV)
        kf = kf * rstd_k.view(B, L_kv, H_KV, 1) * k_norm_w.to(dtype=acc_dt).view(1, 1, 1, D)
    else:
        rstd_k = torch.empty((0,), device=kc.device, dtype=acc_dt)

    if use_rope:
        def _rot(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            pre = t[:, :n_prefix] if n_prefix > 0 else None
            p = t[:, n_prefix:] if n_prefix > 0 else t
            p1, p2 = p[..., :half_d], p[..., half_d:]
            c4 = c.view(1, p.shape[1], 1, half_d)
            s4 = s.view(1, p.shape[1], 1, half_d)
            pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
            return torch.cat([pre, pr], dim=1) if pre is not None else pr

        qf = _rot(qf, cos_q.to(dtype=acc_dt), sin_q.to(dtype=acc_dt))
        kf = _rot(kf, cos_k.to(dtype=acc_dt), sin_k.to(dtype=acc_dt))

    q_out = qf.to(dtype=qc.dtype)
    k_out = kf.to(dtype=kc.dtype)
    if process_v:
        if has_v0:
            lam = (
                torch.sigmoid(v_logit.to(dtype=acc_dt)).view(1, 1, H_KV, 1)
                if has_v_lam
                else 0.5
            )
            v_out = ((1.0 - lam) * vc.to(dtype=acc_dt) + lam * v0c.to(dtype=acc_dt)).to(dtype=vc.dtype)
        else:
            v_out = vc.clone()
    else:
        v_out = torch.empty((0,), device=vc.device, dtype=vc.dtype)

    if out_bhld:
        q_out = q_out.transpose(1, 2).contiguous()
        k_out = k_out.transpose(1, 2).contiguous()
        if process_v:
            v_out = v_out.transpose(1, 2).contiguous()
    return q_out, k_out, v_out, rstd_q, rstd_k


@_asymkv_fa3d_qkv_prep_fwd_v1.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    eps: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
):
    B, L_q, H_Q, D = q.shape
    _, L_kv, H_KV, _ = k.shape
    q_shape = (B, H_Q, L_q, D) if out_bhld else (B, L_q, H_Q, D)
    kv_shape = (B, H_KV, L_kv, D) if out_bhld else (B, L_kv, H_KV, D)
    q_out = torch.empty(q_shape, device=q.device, dtype=q.dtype)
    k_out = torch.empty(kv_shape, device=k.device, dtype=k.dtype)
    v_out = torch.empty(kv_shape, device=v.device, dtype=v.dtype) if process_v else torch.empty((0,), device=v.device, dtype=v.dtype)
    rstd_q = torch.empty((B * L_q, H_Q), device=q.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=q.device, dtype=torch.float32)
    rstd_k = torch.empty((B * L_kv, H_KV), device=k.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=k.device, dtype=torch.float32)
    return q_out, k_out, v_out, rstd_q, rstd_k


def _asymkv_fa3d_qkv_prep_fwd_autocast_cuda(
    _keyset,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    eps: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        qc = q.to(dtype=dt) if (q.is_cuda and q.dtype == torch.float32) else q
        kc = k.to(dtype=dt) if (k.is_cuda and k.dtype == torch.float32) else k
        vc = v.to(dtype=dt) if (v.is_cuda and v.dtype == torch.float32) else v
        v0c = v0.to(dtype=dt) if (has_v0 and v0.is_cuda and v0.dtype == torch.float32) else v0
        return _asymkv_fa3d_qkv_prep_fwd_v1._opoverload(
            qc, kc, vc, v0c, q_norm_w, k_norm_w, v_logit,
            cos_q, sin_q, cos_k, sin_k,
            eps, n_prefix, use_q_norm, use_k_norm, use_rope,
            process_v, has_v0, has_v_lam, out_bhld,
        )


_asymkv_fa3d_qkv_prep_fwd_v1._lib.impl(
    _asymkv_fa3d_qkv_prep_fwd_v1._name,
    _asymkv_fa3d_qkv_prep_fwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::asymkv_fa3d_qkv_prep_bwd_v1", mutates_args=())
def _asymkv_fa3d_qkv_prep_bwd_v1(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    dq_out: torch.Tensor,       # [B, L_q, H_Q, D] (arbitrary strides with last stride == 1)
    dk_out: torch.Tensor,       # [B, L_kv, H_KV, D] (arbitrary strides with last stride == 1)
    dv_out: torch.Tensor,       # [B, L_kv, H_KV, D] (arbitrary strides with last stride == 1)
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam)`."""
    B, L_q, H_Q, D = q_in.shape
    _, L_kv, H_KV, _ = k_in.shape
    half_d = D // 2

    target_dtype = _resolve_cuda_compute_dtype(q_in)
    qc = (q_in.to(dtype=target_dtype) if q_in.dtype != target_dtype else q_in).contiguous()
    kc = (k_in.to(dtype=target_dtype) if k_in.dtype != target_dtype else k_in).contiguous()
    vc = ((v_in.to(dtype=target_dtype) if v_in.dtype != target_dtype else v_in).contiguous()) if process_v else kc
    v0c = ((v0.to(dtype=target_dtype) if v0.dtype != target_dtype else v0).contiguous()) if (process_v and has_v0) else kc
    qwc = q_norm_w.contiguous() if use_q_norm else qc
    kwc = k_norm_w.contiguous() if use_k_norm else kc
    vlc = v_logit.float().contiguous() if (process_v and has_v0 and has_v_lam) else qc
    rq = rstd_q.float().contiguous() if use_q_norm else qc
    rk = rstd_k.float().contiguous() if use_k_norm else kc
    cq = cos_q.float().contiguous() if use_rope else qc
    sq = sin_q.float().contiguous() if use_rope else qc
    ck = cos_k.float().contiguous() if use_rope else kc
    sk = sin_k.float().contiguous() if use_rope else kc

    dqo = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
    dko = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
    dvo = (dv_out if dv_out.stride(-1) == 1 else dv_out.contiguous()) if process_v else dko

    if _HAS_TRITON and qc.is_cuda and D <= 512 and qc.dtype in (torch.bfloat16, torch.float16, torch.float32):
        dq_in = torch.empty_like(qc)
        dk_in = torch.empty_like(kc)
        dv_in = torch.empty_like(vc) if process_v else torch.empty((0,), device=kc.device, dtype=kc.dtype)
        dv0 = torch.empty_like(v0c) if (process_v and has_v0) else torch.empty((0,), device=kc.device, dtype=kc.dtype)

        block_l = 32
        block_hd = max(16, triton.next_power_of_2(half_d))
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        n_tiles_q_tot = B * n_tiles_q
        total_tiles = n_tiles_q_tot + B * n_tiles_kv
        n_progs = min(max(1, total_tiles), 296)
        tiles_per_prog = _ceil_div(total_tiles, n_progs)

        dqw_part = torch.empty((n_progs, D), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)
        dkw_part = torch.empty((n_progs, D), device=kc.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=kc.device, dtype=torch.float32)
        dvlam_part = torch.empty((n_progs, H_KV), device=kc.device, dtype=torch.float32) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=kc.device, dtype=torch.float32)

        _asymkv_fa3d_qkv_prep_bwd_kernel[(n_progs,)](
            qc, kc, vc, v0c, qwc, kwc, vlc, rq, rk,
            cq, sq, ck, sk,
            dqo, dko, dvo,
            dq_in, dk_in, dv_in, dv0,
            dqw_part, dkw_part, dvlam_part,
            int(dqo.stride(0)), int(dqo.stride(1)), int(dqo.stride(2)),
            int(dko.stride(0)), int(dko.stride(1)), int(dko.stride(2)),
            int(dvo.stride(0)), int(dvo.stride(1)), int(dvo.stride(2)),
            B, L_q, L_kv, int(n_prefix),
            n_tiles_q, n_tiles_kv, n_tiles_q_tot, total_tiles, tiles_per_prog,
            H_Q=H_Q,
            H_KV=H_KV,
            HALF_D=half_d,
            USE_Q_NORM=bool(use_q_norm),
            USE_K_NORM=bool(use_k_norm),
            USE_ROPE=bool(use_rope),
            PROCESS_V=bool(process_v),
            HAS_V0=bool(has_v0),
            HAS_V_LAM=bool(has_v_lam),
            BLOCK_L=block_l,
            BLOCK_HD=block_hd,
            num_warps=4,
            num_stages=2,
        )
        dqw = dqw_part.sum(dim=0).to(dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)
        dkw = dkw_part.sum(dim=0).to(dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=kc.device, dtype=torch.float32)
        dv_lam = dvlam_part.sum(dim=0) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=kc.device, dtype=torch.float32)
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    # Exact PyTorch fallback (preserves FP64 for gradcheck!)
    acc_dt = torch.float64 if qc.dtype == torch.float64 else torch.float32

    def _inv_rot(dy: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        pre = dy[:, :n_prefix] if n_prefix > 0 else None
        p = dy[:, n_prefix:] if n_prefix > 0 else dy
        dy1, dy2 = p[..., :half_d], p[..., half_d:]
        c4 = c.view(1, p.shape[1], 1, half_d)
        s4 = s.view(1, p.shape[1], 1, half_d)
        pr = torch.cat([dy1 * c4 + dy2 * s4, -dy1 * s4 + dy2 * c4], dim=-1)
        return torch.cat([pre, pr], dim=1) if pre is not None else pr

    du_q = _inv_rot(dqo.to(dtype=acc_dt), cos_q.to(dtype=acc_dt), sin_q.to(dtype=acc_dt)) if use_rope else dqo.to(dtype=acc_dt)
    if use_q_norm:
        rq_a = rstd_q.to(dtype=acc_dt).view(B, L_q, H_Q, 1)
        xh = qc.to(dtype=acc_dt) * rq_a
        dqw = (du_q * xh).sum(dim=(0, 1, 2)).to(dtype=q_norm_w.dtype)
        wdu = du_q * q_norm_w.to(dtype=acc_dt).view(1, 1, 1, D)
        c = (wdu * xh).mean(dim=-1, keepdim=True)
        dq_in = ((wdu - xh * c) * rq_a).to(dtype=qc.dtype)
    else:
        dq_in = du_q.to(dtype=qc.dtype)
        dqw = torch.empty((0,), device=qc.device, dtype=acc_dt)

    du_k = _inv_rot(dko.to(dtype=acc_dt), cos_k.to(dtype=acc_dt), sin_k.to(dtype=acc_dt)) if use_rope else dko.to(dtype=acc_dt)
    if use_k_norm:
        rk_a = rstd_k.to(dtype=acc_dt).view(B, L_kv, H_KV, 1)
        xh = kc.to(dtype=acc_dt) * rk_a
        dkw = (du_k * xh).sum(dim=(0, 1, 2)).to(dtype=k_norm_w.dtype)
        wdu = du_k * k_norm_w.to(dtype=acc_dt).view(1, 1, 1, D)
        c = (wdu * xh).mean(dim=-1, keepdim=True)
        dk_in = ((wdu - xh * c) * rk_a).to(dtype=kc.dtype)
    else:
        dk_in = du_k.to(dtype=kc.dtype)
        dkw = torch.empty((0,), device=kc.device, dtype=acc_dt)

    if process_v:
        dvf = dvo.to(dtype=acc_dt)
        if has_v0:
            if has_v_lam:
                lam = torch.sigmoid(v_logit.to(dtype=acc_dt)).view(1, 1, H_KV, 1)
                dv_lam = (dvf * (v0c.to(dtype=acc_dt) - vc.to(dtype=acc_dt))).sum(dim=(0, 1, 3)) * (
                    lam.view(H_KV) * (1.0 - lam.view(H_KV))
                )
            else:
                lam = 0.5
                dv_lam = torch.empty((0,), device=kc.device, dtype=acc_dt)
            dv_in = ((1.0 - lam) * dvf).to(dtype=vc.dtype)
            dv0 = (lam * dvf).to(dtype=v0c.dtype)
        else:
            dv_in = dvf.to(dtype=vc.dtype)
            dv0 = torch.empty((0,), device=kc.device, dtype=kc.dtype)
            dv_lam = torch.empty((0,), device=kc.device, dtype=acc_dt)
    else:
        dv_in = torch.empty((0,), device=kc.device, dtype=kc.dtype)
        dv0 = torch.empty((0,), device=kc.device, dtype=kc.dtype)
        dv_lam = torch.empty((0,), device=kc.device, dtype=acc_dt)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


@_asymkv_fa3d_qkv_prep_bwd_v1.register_fake
def _(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
):
    H_KV = k_in.shape[2]
    dq_in = torch.empty_like(q_in)
    dk_in = torch.empty_like(k_in)
    dv_in = torch.empty_like(v_in) if process_v else torch.empty((0,), device=k_in.device, dtype=k_in.dtype)
    dv0 = torch.empty_like(v0) if (process_v and has_v0) else torch.empty((0,), device=k_in.device, dtype=k_in.dtype)
    dqw = torch.empty_like(q_norm_w) if use_q_norm else torch.empty((0,), device=q_in.device, dtype=torch.float32)
    dkw = torch.empty_like(k_norm_w) if use_k_norm else torch.empty((0,), device=k_in.device, dtype=torch.float32)
    dv_lam = torch.empty((H_KV,), device=k_in.device, dtype=torch.float32) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=k_in.device, dtype=torch.float32)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


def _asymkv_fa3d_qkv_prep_bwd_autocast_cuda(
    _keyset,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        qc = q_in.to(dtype=dt) if (q_in.is_cuda and q_in.dtype == torch.float32) else q_in
        kc = k_in.to(dtype=dt) if (k_in.is_cuda and k_in.dtype == torch.float32) else k_in
        vc = v_in.to(dtype=dt) if (process_v and v_in.is_cuda and v_in.dtype == torch.float32) else v_in
        v0c = v0.to(dtype=dt) if (process_v and has_v0 and v0.is_cuda and v0.dtype == torch.float32) else v0
        return _asymkv_fa3d_qkv_prep_bwd_v1._opoverload(
            qc, kc, vc, v0c, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k,
            cos_q, sin_q, cos_k, sin_k, dq_out, dk_out, dv_out,
            n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
        )


_asymkv_fa3d_qkv_prep_bwd_v1._lib.impl(
    _asymkv_fa3d_qkv_prep_bwd_v1._name,
    _asymkv_fa3d_qkv_prep_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


# =============================================================================
# 4. Autograd Functions & Functional Entrypoints
# =============================================================================


class _FusedRMSNormAsymKVQKVFn(torch.autograd.Function):
    """Fused `RMSNorm` + Full-Res `Q` MXFP8 + Shared `2x2`-Pooled `KV` MXFP8 -> `(q, k, v)`."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,         # [M_q, D]
        norm_w: torch.Tensor,       # [D]
        wq: torch.Tensor,           # [d_q, D]
        wk: torch.Tensor,           # [d_kv, D]
        wv: torch.Tensor,           # [d_kv, D]
        eps: float,
        B: int,
        T: int,
        H: int,
        W: int,
        R_pre: int,
        need_dx: bool,
        need_dnorm_w: bool,
        need_dwq: bool,
        need_dwk: bool,
        need_dwv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M_q = x_2d.shape[0]
        H_kv = (H + 1) // 2
        W_kv = (W + 1) // 2
        L_kv = R_pre + H * W + (T - 1) * H_kv * W_kv
        M_kv = B * L_kv

        need_dh = bool(need_dx or need_dnorm_w)
        need_dwkv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dwkv)

        with torch.amp.autocast("cuda", enabled=False):
            # 1. Full-res Q RMSNorm + Dual-Axis MXFP8 quant (ZERO BF16 `h` write!)
            _, _, rstd, hq_row, shq_row, hq_col_t, shq_col = _fused_rmsnorm_mxfp8_quant_v1(
                x_2d, x_2d, norm_w, float(eps), False, False, bool(need_dwq)
            )
            # 2. 2x2-Pooled t>0 (1x prefix & t=0) KV RMSNorm + 1x Shared Dual-Axis MXFP8 quant!
            hkv_row, shkv_row, hkv_col_t, shkv_col = _asymkv_pool_rmsnorm_mxfp8_quant_v1(
                x_2d, rstd, norm_w, int(B), int(T), int(H), int(W), int(R_pre), bool(need_dwkv)
            )

            # 3. Separate MXFP8 projections preserving `wq`, `wk`, `wv` for NorOKLS(2048)!
            wq_row, swq_row, wq_col_t, swq_col = quantize_mxfp8_swizzled(wq, False, need_dh)
            wk_row, swk_row, wk_col_t, swk_col = quantize_mxfp8_swizzled(wk, False, need_dh)
            wv_row, swv_row, wv_col_t, swv_col = quantize_mxfp8_swizzled(wv, False, need_dh)

            q = F.scaled_mm(
                hq_row, wq_row.t(), shq_row, F.ScalingType.BlockWise1x32,
                swq_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            k = F.scaled_mm(
                hkv_row, wk_row.t(), shkv_row, F.ScalingType.BlockWise1x32,
                swk_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            v = F.scaled_mm(
                hkv_row, wv_row.t(), shkv_row, F.ScalingType.BlockWise1x32,
                swv_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            if q.shape[0] != M_q:
                q = q.narrow(0, 0, M_q)
            if k.shape[0] != M_kv:
                k = k.narrow(0, 0, M_kv)
            if v.shape[0] != M_kv:
                v = v.narrow(0, 0, M_kv)

        if need_bwd:
            empty = x_2d.new_empty((0,))
            ctx.save_for_backward(
                x_2d if need_dh else empty,
                norm_w if need_dh else empty,
                rstd if need_dh else empty,
                hq_col_t if need_dwq else empty,
                shq_col if need_dwq else empty,
                hkv_col_t if need_dwkv else empty,
                shkv_col if need_dwkv else empty,
                wq_col_t if need_dh else empty,
                swq_col if need_dh else empty,
                wk_col_t if need_dh else empty,
                swk_col if need_dh else empty,
                wv_col_t if need_dh else empty,
                swv_col if need_dh else empty,
            )
            ctx.meta = (B, T, H, W, R_pre, M_q, M_kv, x_2d.dtype, wq.dtype, wk.dtype, wv.dtype)
        return q, k, v

    @staticmethod
    def backward(
        ctx: Any,
        grad_q: torch.Tensor | None,
        grad_k: torch.Tensor | None,
        grad_v: torch.Tensor | None,
    ):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dnorm_w = bool(ctx.needs_input_grad[1])
        need_dwq = bool(ctx.needs_input_grad[2])
        need_dwk = bool(ctx.needs_input_grad[3])
        need_dwv = bool(ctx.needs_input_grad[4])
        need_dh = need_dx or need_dnorm_w
        if not (need_dh or need_dwq or need_dwk or need_dwv):
            return (None,) * 16

        (
            x_2d,
            norm_w,
            rstd,
            hq_col_t,
            shq_col,
            hkv_col_t,
            shkv_col,
            wq_col_t,
            swq_col,
            wk_col_t,
            swk_col,
            wv_col_t,
            swv_col,
        ) = ctx.saved_tensors
        B, T, H, W, R_pre, M_q, M_kv, x_dtype, wq_dtype, wk_dtype, wv_dtype = ctx.meta

        dx = dnorm_w = dwq = dwk = dwv = None
        dh_q: torch.Tensor | None = None
        dh_k: torch.Tensor | None = None
        dh_v: torch.Tensor | None = None

        with torch.amp.autocast("cuda", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dqc = grad_q.contiguous()
                dq_row, sdq_row, dq_col_t, sdq_col = quantize_mxfp8_swizzled(dqc, False, need_dwq)
                if need_dh:
                    dh_q = F.scaled_mm(
                        dq_row, wq_col_t.t(), sdq_row, F.ScalingType.BlockWise1x32,
                        swq_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_q.shape[0] != M_q:
                        dh_q = dh_q.narrow(0, 0, M_q)
                if need_dwq:
                    out_dt = torch.float32 if wq_dtype == torch.float32 else torch.bfloat16
                    dwq = F.scaled_mm(
                        dq_col_t, hq_col_t.t(), sdq_col, F.ScalingType.BlockWise1x32,
                        shq_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwq.dtype != wq_dtype:
                        dwq = dwq.to(wq_dtype)

            if grad_k is not None and (need_dh or need_dwk):
                dkc = grad_k.contiguous()
                dk_row, sdk_row, dk_col_t, sdk_col = quantize_mxfp8_swizzled(dkc, False, need_dwk)
                if need_dh:
                    dh_k = F.scaled_mm(
                        dk_row, wk_col_t.t(), sdk_row, F.ScalingType.BlockWise1x32,
                        swk_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_k.shape[0] != M_kv:
                        dh_k = dh_k.narrow(0, 0, M_kv)
                if need_dwk:
                    out_dt = torch.float32 if wk_dtype == torch.float32 else torch.bfloat16
                    dwk = F.scaled_mm(
                        dk_col_t, hkv_col_t.t(), sdk_col, F.ScalingType.BlockWise1x32,
                        shkv_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwk.dtype != wk_dtype:
                        dwk = dwk.to(wk_dtype)

            if grad_v is not None and (need_dh or need_dwv):
                dvc = grad_v.contiguous()
                dv_row, sdv_row, dv_col_t, sdv_col = quantize_mxfp8_swizzled(dvc, False, need_dwv)
                if need_dh:
                    dh_v = F.scaled_mm(
                        dv_row, wv_col_t.t(), sdv_row, F.ScalingType.BlockWise1x32,
                        swv_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    if dh_v.shape[0] != M_kv:
                        dh_v = dh_v.narrow(0, 0, M_kv)
                if need_dwv:
                    out_dt = torch.float32 if wv_dtype == torch.float32 else torch.bfloat16
                    dwv = F.scaled_mm(
                        dv_col_t, hkv_col_t.t(), sdv_col, F.ScalingType.BlockWise1x32,
                        shkv_col, F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=out_dt, use_fast_accum=False,
                    )
                    if dwv.dtype != wv_dtype:
                        dwv = dwv.to(wv_dtype)

            if need_dh:
                has_dq = dh_q is not None
                has_dk = dh_k is not None
                has_dv = dh_v is not None
                if has_dq or has_dk or has_dv:
                    empty = x_2d.new_empty((0,))
                    dx_raw, dnorm_w_raw = _asymkv_rmsnorm_bwd_v1(
                        x_2d,
                        norm_w,
                        rstd,
                        dh_q if has_dq else empty,
                        dh_k if has_dk else empty,
                        dh_v if has_dv else empty,
                        int(B),
                        int(T),
                        int(H),
                        int(W),
                        int(R_pre),
                        has_dq,
                        has_dk,
                        has_dv,
                    )
                    if need_dx:
                        dx = dx_raw.to(dtype=x_dtype) if dx_raw.dtype != x_dtype else dx_raw
                    if need_dnorm_w:
                        dnorm_w = dnorm_w_raw
                else:
                    if need_dx:
                        dx = torch.zeros_like(x_2d)
                    if need_dnorm_w:
                        dnorm_w = torch.zeros_like(norm_w)

        return dx, dnorm_w, dwq, dwk, dwv, None, None, None, None, None, None, None, None, None, None, None


def fused_rmsnorm_asymkv_qkv_mxfp8(
    x: torch.Tensor,            # [B, L_q, D]
    norm_w: torch.Tensor,       # [D]
    wq: torch.Tensor,           # [d_q, D]
    wk: torch.Tensor,           # [d_kv, D]
    wv: torch.Tensor,           # [d_kv, D]
    *,
    thw: tuple[int, int, int],
    n_prefix_tokens: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Fused `RMSNorm` + Full-Res `Q` MXFP8 + Shared `2x2`-Pooled `KV` MXFP8.

    Returns `(q_flat [B, L_q, d_q], k_flat [B, L_kv, d_kv], v_flat [B, L_kv, d_kv], H_kv, W_kv)`.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D [B, L_q, D] tensor, got {tuple(x.shape)}")
    B, L_q, D = x.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    R_pre = int(n_prefix_tokens)
    H_kv = (H + 1) // 2
    W_kv = (W + 1) // 2
    L_kv = R_pre + H * W + (T - 1) * H_kv * W_kv

    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    x_2d = x_in.reshape(B * L_q, D).contiguous()
    nw = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
    wqc = wq if wq.is_contiguous() else wq.contiguous()
    wkc = wk if wk.is_contiguous() else wk.contiguous()
    wvc = wv if wv.is_contiguous() else wv.contiguous()

    grad_en = torch.is_grad_enabled()
    q_2d, k_2d, v_2d = _FusedRMSNormAsymKVQKVFn.apply(
        x_2d,
        nw,
        wqc,
        wkc,
        wvc,
        float(eps),
        B,
        T,
        H,
        W,
        R_pre,
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and nw.requires_grad),
        bool(grad_en and wqc.requires_grad),
        bool(grad_en and wkc.requires_grad),
        bool(grad_en and wvc.requires_grad),
    )
    return (
        q_2d.view(B, L_q, wqc.shape[0]),
        k_2d.view(B, L_kv, wkc.shape[0]),
        v_2d.view(B, L_kv, wvc.shape[0]),
        H_kv,
        W_kv,
    )


class _FusedAsymKVFA3DQKVPrepFn(torch.autograd.Function):
    """Autograd wrapper for 1-launch fused `AsymKV` Q/K RMSNorm + FOV-2D-RoPE + `v0_resid`."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0_resid: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit_1d: torch.Tensor | None,
        cos_q: torch.Tensor | None,
        sin_q: torch.Tensor | None,
        cos_k: torch.Tensor | None,
        sin_k: torch.Tensor | None,
        eps: float,
        n_prefix: int,
        out_bhld: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = (cos_q is not None) and (sin_q is not None) and (cos_k is not None) and (sin_k is not None)
        has_v0 = v0_resid is not None
        has_v_lam = has_v0 and (v_logit_1d is not None)
        process_v = bool(has_v0 or out_bhld)

        empty_q = q.new_empty((0,))
        empty_f32 = torch.empty((0,), device=q.device, dtype=torch.float32)

        q_out, k_out, v_out, rstd_q, rstd_k = _asymkv_fa3d_qkv_prep_fwd_v1(
            q,
            k,
            v,
            v0_resid if has_v0 else empty_q,
            q_norm_w if use_q_norm else empty_f32,
            k_norm_w if use_k_norm else empty_f32,
            v_logit_1d if has_v_lam else empty_f32,
            cos_q if use_rope else empty_f32,
            sin_q if use_rope else empty_f32,
            cos_k if use_rope else empty_f32,
            sin_k if use_rope else empty_f32,
            float(eps),
            int(n_prefix),
            use_q_norm,
            use_k_norm,
            use_rope,
            process_v,
            has_v0,
            has_v_lam,
            bool(out_bhld),
        )
        v_ret = v_out if process_v else (v.to(dtype=q_out.dtype) if v.dtype != q_out.dtype else v.view_as(v))

        ctx.save_for_backward(
            q if use_q_norm else empty_q,
            k if use_k_norm else empty_q,
            v if (process_v and has_v0 and has_v_lam) else empty_q,
            v0_resid if (process_v and has_v0 and has_v_lam) else empty_q,
            q_norm_w if use_q_norm else empty_f32,
            k_norm_w if use_k_norm else empty_f32,
            v_logit_1d if has_v_lam else empty_f32,
            rstd_q if use_q_norm else empty_f32,
            rstd_k if use_k_norm else empty_f32,
            cos_q if use_rope else empty_f32,
            sin_q if use_rope else empty_f32,
            cos_k if use_rope else empty_f32,
            sin_k if use_rope else empty_f32,
        )
        ctx.flags = (
            int(n_prefix),
            use_q_norm,
            use_k_norm,
            use_rope,
            process_v,
            has_v0,
            has_v_lam,
            bool(out_bhld),
            q.shape,
            k.shape,
            q.dtype,
            k.dtype,
            v.dtype,
            v0_resid.dtype if v0_resid is not None else v.dtype,
            v_logit_1d.dtype if v_logit_1d is not None else torch.float32,
        )
        return q_out, k_out, v_ret

    @staticmethod
    def backward(
        ctx: Any,
        grad_q_out: torch.Tensor | None,
        grad_k_out: torch.Tensor | None,
        grad_v_out: torch.Tensor | None,
    ):
        (
            q_in,
            k_in,
            v_in,
            v0,
            q_norm_w,
            k_norm_w,
            v_logit_1d,
            rstd_q,
            rstd_k,
            cos_q,
            sin_q,
            cos_k,
            sin_k,
        ) = ctx.saved_tensors
        (
            n_prefix,
            use_q_norm,
            use_k_norm,
            use_rope,
            process_v,
            has_v0,
            has_v_lam,
            out_bhld,
            q_shape,
            k_shape,
            q_dtype,
            k_dtype,
            v_dtype,
            v0_dtype,
            vl_dtype,
        ) = ctx.flags

        B, L_q, H_Q, D = q_shape
        _, L_kv, H_KV, _ = k_shape
        dev = rstd_q.device if use_q_norm else (grad_q_out.device if grad_q_out is not None else k_in.device)

        if grad_q_out is None:
            dqo_blhd = torch.zeros((B, L_q, H_Q, D), device=dev, dtype=q_dtype)
        else:
            dqo_blhd = grad_q_out.transpose(1, 2) if out_bhld else grad_q_out

        if grad_k_out is None:
            dko_blhd = torch.zeros((B, L_kv, H_KV, D), device=dev, dtype=k_dtype)
        else:
            dko_blhd = grad_k_out.transpose(1, 2) if out_bhld else grad_k_out

        if process_v:
            if grad_v_out is None:
                dvo_blhd = torch.zeros((B, L_kv, H_KV, D), device=dev, dtype=v_dtype)
            else:
                dvo_blhd = grad_v_out.transpose(1, 2) if out_bhld else grad_v_out
        else:
            dvo_blhd = dko_blhd

        # Ensure shape-valid dummy q_in / k_in when Q/K norms are disabled
        q_pass = q_in if use_q_norm else torch.empty((B, L_q, H_Q, D), device=dev, dtype=q_dtype)
        k_pass = k_in if use_k_norm else torch.empty((B, L_kv, H_KV, D), device=dev, dtype=k_dtype)
        v_pass = v_in if (process_v and has_v0 and has_v_lam) else torch.empty((B, L_kv, H_KV, D), device=dev, dtype=v_dtype)
        v0_pass = v0 if (process_v and has_v0 and has_v_lam) else torch.empty((B, L_kv, H_KV, D), device=dev, dtype=v0_dtype)

        with torch.amp.autocast("cuda", enabled=False):
            dq_in, dk_in, dv_in_raw, dv0_raw, dqw_raw, dkw_raw, dv_lam_raw = _asymkv_fa3d_qkv_prep_bwd_v1(
                q_pass,
                k_pass,
                v_pass,
                v0_pass,
                q_norm_w,
                k_norm_w,
                v_logit_1d,
                rstd_q,
                rstd_k,
                cos_q,
                sin_q,
                cos_k,
                sin_k,
                dqo_blhd,
                dko_blhd,
                dvo_blhd,
                n_prefix,
                use_q_norm,
                use_k_norm,
                use_rope,
                process_v,
                has_v0,
                has_v_lam,
            )

        dq_ret = (dq_in.to(dtype=q_dtype) if dq_in.dtype != q_dtype else dq_in) if ctx.needs_input_grad[0] else None
        dk_ret = (dk_in.to(dtype=k_dtype) if dk_in.dtype != k_dtype else dk_in) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[2]:
            if process_v:
                dv_ret = dv_in_raw.to(dtype=v_dtype) if dv_in_raw.dtype != v_dtype else dv_in_raw
            else:
                dv_ret = grad_v_out.to(dtype=v_dtype) if (grad_v_out is not None and grad_v_out.dtype != v_dtype) else grad_v_out
        else:
            dv_ret = None
        dv0_ret = (
            (dv0_raw.to(dtype=v0_dtype) if dv0_raw.dtype != v0_dtype else dv0_raw)
            if (has_v0 and ctx.needs_input_grad[3])
            else None
        )
        dqw_ret = dqw_raw if (use_q_norm and ctx.needs_input_grad[4]) else None
        dkw_ret = dkw_raw if (use_k_norm and ctx.needs_input_grad[5]) else None
        dv_lam_ret = (
            (dv_lam_raw.to(dtype=vl_dtype) if dv_lam_raw.dtype != vl_dtype else dv_lam_raw)
            if (has_v_lam and ctx.needs_input_grad[6])
            else None
        )
        return (
            dq_ret,
            dk_ret,
            dv_ret,
            dv0_ret,
            dqw_ret,
            dkw_ret,
            dv_lam_ret,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def asymkv_fa3d_qkv_prep_v1(
    q: torch.Tensor,            # [B, L_q, H_Q, D]
    k: torch.Tensor,            # [B, L_kv, H_KV, D]
    v: torch.Tensor,            # [B, L_kv, H_KV, D]
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos_q: torch.Tensor | None = None,
    sin_q: torch.Tensor | None = None,
    cos_k: torch.Tensor | None = None,
    sin_k: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    eps: float = 1e-6,
    n_prefix_tokens: int = 0,
    out_bhld: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch fused Q/K RMSNorm + FOV-aligned 2D/3D-RoPE + `v0_resid` for asymmetric `L_q != L_kv`."""
    H_KV = int(k.shape[2])
    v_logit_1d: torch.Tensor | None = None
    if v0_resid is not None and v_resid_lambda is not None:
        if isinstance(v_resid_lambda, torch.Tensor):
            lf = v_resid_lambda if v_resid_lambda.dtype == torch.float64 else v_resid_lambda.float()
            if lf.ndim == 0:
                v_logit_1d = lf.expand(H_KV)
            elif lf.ndim == 1:
                if lf.shape[0] == H_KV:
                    v_logit_1d = lf
                elif lf.shape[0] == 1:
                    v_logit_1d = lf.expand(H_KV)
                else:
                    raise ValueError(f"v_resid_lambda 1D length {lf.shape[0]} must be 1 or H_KV={H_KV}")
            else:
                raise ValueError(f"Expected 0D or 1D v_resid_lambda, got shape {tuple(lf.shape)}")
        else:
            v_logit_1d = torch.full((H_KV,), float(v_resid_lambda), device=v.device, dtype=torch.float32)

    return _FusedAsymKVFA3DQKVPrepFn.apply(
        q,
        k,
        v,
        v0_resid,
        q_norm_w,
        k_norm_w,
        v_logit_1d,
        cos_q,
        sin_q,
        cos_k,
        sin_k,
        float(eps),
        int(n_prefix_tokens),
        bool(out_bhld),
    )


# =============================================================================
# 5. Drop-In Subclasses (`FusedAsymKVFlashAttention3D` & `FusedAsymKVHybridBlock`)
# =============================================================================


class FusedAsymKVFlashAttention3D(AsymKVFlashAttention3D, FusedPrepFlashAttention3D):
    """Fused `AsymKVFlashAttention3D` with built-in `min_hw=24` guard, M2a prep, & `_sdpa_override`.

    MRO: `FusedAsymKVFlashAttention3D -> AsymKVFlashAttention3D -> FusedPrepFlashAttention3D -> FlashAttention3D`.
    - `isinstance(..., AsymKVFlashAttention3D)` is `True` (full compatibility with `AsymKV` tooling).
    - `isinstance(..., FusedPrepFlashAttention3D)` is `True` (automatic `patch_fa3d_cudnn_fp8` composition!).
    - Keeps `_skip_fused_shared_qkv = True` so unpatched `FusedRMSNormMXFP8HybridBlock` never bypasses
      `AsymKV` pooling; `FusedAsymKVHybridBlock` dispatches directly to dense vs fused AsymKV!
    """

    def _should_use_asym_kv(
        self,
        thw: tuple[int, int, int] | None,
        *,
        is_causal: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> bool:
        """Return True iff asymmetric `2x2` KV pooling should run (respecting `#166` `min_hw` guard)."""
        causal_flag = self.is_causal if is_causal is None else bool(is_causal)
        min_hw = max(2, int(getattr(self, "_asymkv_min_hw", 24)))
        if (
            external_kv is not None
            or thw is None
            or int(thw[0]) <= 1
            or int(thw[1]) < min_hw
            or int(thw[2]) < min_hw
            or causal_flag
            or attn_mask is not None
        ):
            return False
        return True

    def _dispatch_sdpa(
        self,
        q_sdpa: torch.Tensor,
        k_sdpa: torch.Tensor,
        v_sdpa: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        sdpa_override = getattr(self, "_sdpa_override", None)
        if sdpa_override is not None:
            return sdpa_override(
                self,
                q_sdpa,
                k_sdpa,
                v_sdpa,
                attn_mask=attn_mask,
                is_causal=is_causal and attn_mask is None,
                enable_gqa=self.enable_gqa,
            )
        return F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=is_causal and attn_mask is None,
            enable_gqa=self.enable_gqa,
        )

    def _forward_from_asym_qkv(
        self,
        q: torch.Tensor,            # [B, L_q, H_Q, D]
        k: torch.Tensor,            # [B, L_kv, H_KV, D]
        v: torch.Tensor,            # [B, L_kv, H_KV, D]
        *,
        B: int,
        L_q: int,
        thw: tuple[int, int, int],
        kv_hw: tuple[int, int],
        is_5d: bool,
        n_prefix_tokens: int = 0,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        bhld_wo_fn: Any = None,
    ) -> Any:
        """Fused post-QKV path for asymmetric `L_q != L_kv`: prep -> SDPA -> zero-copy MXFP8 `wo`."""
        use_triton = (
            (self.backend != "pytorch")
            and _HAS_TRITON
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (self.head_dim % 2 == 0)
            and (self.head_dim <= 512)
        )
        cos_q = sin_q = cos_k = sin_k = None
        if self.use_3d_rope:
            cos_q, sin_q = self._get_rope(thw, q.device, t_offset=0)
            cos_k, sin_k = self._get_asym_kv_rope(thw, kv_hw, q.device)

        want_bhld = bool(getattr(self, "_prefer_bhld_prep", False))
        if use_triton and (self.use_3d_rope or self.use_qk_norm or v0_resid is not None or want_bhld):
            q_p, k_p, v_p = asymkv_fa3d_qkv_prep_v1(
                q,
                k,
                v,
                q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                eps=self.rms_norm_eps,
                n_prefix_tokens=n_prefix_tokens,
                out_bhld=want_bhld,
            )
            if want_bhld:
                q_sdpa, k_sdpa, v_sdpa = q_p, k_p, v_p
                k_ret = k_p.transpose(1, 2) if return_kv else None
                v_ret = v_p.transpose(1, 2) if return_kv else None
            else:
                q_sdpa, k_sdpa, v_sdpa = q_p.transpose(1, 2), k_p.transpose(1, 2), v_p.transpose(1, 2)
                k_ret, v_ret = (k_p, v_p) if return_kv else (None, None)
        else:
            if self.use_3d_rope:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, cos_q, sin_q, self.rms_norm_eps, use_triton, n_prefix_tokens)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, cos_k, sin_k, self.rms_norm_eps, use_triton, n_prefix_tokens)
            elif self.use_qk_norm:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)
            if v0_resid is not None:
                if v_resid_lambda is None:
                    v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
                else:
                    lam = (
                        torch.sigmoid(v_resid_lambda.float())
                        if isinstance(v_resid_lambda, torch.Tensor)
                        else torch.sigmoid(torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32))
                    )
                    lam = lam.view(1, 1, -1 if (lam.ndim == 1 and lam.shape[0] == self.n_kv_heads) else 1, 1)
                    v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)
            q_sdpa, k_sdpa, v_sdpa = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            k_ret, v_ret = (k, v) if return_kv else (None, None)

        attn_out = self._dispatch_sdpa(q_sdpa, k_sdpa, v_sdpa, attn_mask=None, is_causal=False)
        out = self._run_out_proj(attn_out, B, L_q, bhld_wo_fn=bhld_wo_fn)
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, thw[0], thw[1], thw[2], out_dim)
        if return_kv:
            assert k_ret is not None and v_ret is not None
            return out, (k_ret, v_ret)
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        is_causal: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        n_prefix_tokens: int = 0,
        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
    ) -> Any:
        is_5d = x.ndim == 5
        if is_5d:
            B, T, H, W, C_in = x.shape
            L = T * H * W
            x_flat = x.reshape(B, L, C_in)
            thw: tuple[int, int, int] | None = (T, H, W)
        elif x.ndim == 3:
            B, L, C_in = x.shape
            thw = grid_thw
            x_flat = x
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")

        # 1. Built-in `#166` `min_hw` guard: delegate to full-res fused dense `FusedPrepFlashAttention3D`!
        if not self._should_use_asym_kv(thw, is_causal=is_causal, attn_mask=attn_mask, external_kv=external_kv):
            return FusedPrepFlashAttention3D.forward(
                self,
                x,
                grid_thw=grid_thw,
                is_causal=is_causal,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                external_kv=external_kv,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
            )

        assert thw is not None
        if C_in != self.d_in:
            raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")
        T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
        R = int(n_prefix_tokens)
        if L != R + T * H * W:
            raise ValueError(f"L={L} does not match n_prefix_tokens={R} + grid_thw={thw}")
        if self.wk is None or self.wv is None:
            raise ValueError("external_kv=(k, v) is required when has_kv_proj=False")

        # 2. Standalone BF16 / non-block AsymKV projection + fused AsymKV prep & `wo`!
        q = self.wq(x_flat).view(B, L, self.n_heads, self.head_dim)
        x_sp = (x_flat[:, R:] if R > 0 else x_flat).view(B, T, H, W, C_in)
        x_t0 = x_sp[:, 0].reshape(B, H * W, C_in)
        x_rest_pooled, H_kv, W_kv = self._pool_rest_frames(x_sp[:, 1:])
        x_kv = (
            torch.cat([x_flat[:, :R], x_t0, x_rest_pooled], dim=1).contiguous()
            if R > 0
            else torch.cat([x_t0, x_rest_pooled], dim=1).contiguous()
        )
        L_kv = int(x_kv.shape[1])
        k = self.wk(x_kv).view(B, L_kv, self.n_kv_heads, self.head_dim)
        v = self.wv(x_kv).view(B, L_kv, self.n_kv_heads, self.head_dim)

        return self._forward_from_asym_qkv(
            q,
            k,
            v,
            B=B,
            L_q=L,
            thw=(T, H, W),
            kv_hw=(H_kv, W_kv),
            is_5d=is_5d,
            n_prefix_tokens=R,
            return_kv=return_kv,
            v0_resid=v0_resid,
            v_resid_lambda=v_resid_lambda,
        )


class FusedAsymKVHybridBlock(FusedRMSNormMXFP8HybridBlock):
    """Drop-in `VOSHybridBlock` fusing `norm1 + AsymKV Q/KV MXFP8` AND `min_hw` dense `P0-K3`!

    Subclasses `FusedRMSNormMXFP8HybridBlock` so:
      - `patch_trunk_fused_rmsnorm_mxfp8(model)` never overwrites it regardless of call order.
      - `_run_norm2_mlp` keeps full `P0-K2` + `P0-K3` `Add+RMSNorm+ReLU^2` MXFP8 fusion intact.
      - `TrunkCUDAGraph` (`forward_flat_registers` & `forward`) dispatches directly through it.
      - `set_fp8_enabled(model, False)` / `eval()` cleanly falls back to BF16 with 0 recompiles.
    """

    def _can_use_fused_asym_qkv(self, x: torch.Tensor, M_q: int, M_kv: int) -> bool:
        if not getattr(self, "fp8_active", True):
            return False
        if not x.is_cuda or self.d_model > 8192 or (self.d_model % 32 != 0):
            return False
        mixer = self.mixer
        if not isinstance(mixer, FusedAsymKVFlashAttention3D):
            return False
        if getattr(mixer, "pool_mode", "avg") != "avg":
            return False
        if _has_module_hooks(self.norm1) or _has_module_hooks(mixer):
            return False
        wq, wk, wv = mixer.wq, mixer.wk, mixer.wv
        if not (isinstance(wq, FP8Linear) and isinstance(wk, FP8Linear) and isinstance(wv, FP8Linear)):
            return False
        if wq.bias is not None or wk.bias is not None or wv.bias is not None:
            return False
        if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
            return False
        if _has_module_hooks(wq) or _has_module_hooks(wk) or _has_module_hooks(wv):
            return False
        return wq._can_use_fp8(x, M_q) and wk._can_use_fp8(x, M_kv) and wv._can_use_fp8(x, M_kv)

    def _can_use_dense_p0k3_on_asym(self, x: torch.Tensor, M_q: int) -> bool:
        """Check whether dense `P0-K3` shared QKV is eligible when `min_hw` guard disables pooling."""
        if not getattr(self, "fp8_active", True):
            return False
        if not x.is_cuda or self.d_model > 8192 or (self.d_model % 32 != 0):
            return False
        mixer = self.mixer
        if not isinstance(mixer, FusedAsymKVFlashAttention3D):
            return False
        if _has_module_hooks(self.norm1) or _has_module_hooks(mixer):
            return False
        wq, wk, wv = mixer.wq, mixer.wk, mixer.wv
        if not (isinstance(wq, FP8Linear) and isinstance(wk, FP8Linear) and isinstance(wv, FP8Linear)):
            return False
        if wq.bias is not None or wk.bias is not None or wv.bias is not None:
            return False
        if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
            return False
        if _has_module_hooks(wq) or _has_module_hooks(wk) or _has_module_hooks(wv):
            return False
        return wq._can_use_fp8(x, M_q) and wk._can_use_fp8(x, M_q) and wv._can_use_fp8(x, M_q)

    def _run_asym_fa3d_mixer(
        self,
        x_flat: torch.Tensor,       # [B, L_q, C]
        *,
        thw: tuple[int, int, int],
        is_5d: bool,
        n_prefix_tokens: int,
        attn_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        mixer = self.mixer
        assert isinstance(mixer, FusedAsymKVFlashAttention3D)
        B, L_q, _C = x_flat.shape
        T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
        R = int(n_prefix_tokens)
        M_q = B * L_q
        use_vr = bool(self.use_value_resid and v0_resid is not None)
        v_in = v0_resid if use_vr else None
        v_lam = self.v_resid_logit if use_vr else None

        use_asym = mixer._should_use_asym_kv(
            (T, H_sp, W_sp), is_causal=None, attn_mask=attn_mask, external_kv=None
        )
        if not use_asym:
            # `#166` `min_hw` guard triggered (e.g. 256^2) -> Full-res DENSE `P0-K3` + `M2a` prep!
            if self._can_use_dense_p0k3_on_asym(x_flat, M_q):
                _, q_f, k_f, v_f = fused_rmsnorm_shared_qkv_mxfp8(
                    x_flat,
                    self.norm1.weight,
                    mixer.wq.weight,
                    mixer.wk.weight,
                    mixer.wv.weight,
                    eps=self.norm1.eps,
                    return_y=False,
                )
                fa_res = mixer._forward_from_qkv(
                    q_f.view(B, L_q, mixer.n_heads, mixer.head_dim),
                    k_f.view(B, L_q, mixer.n_kv_heads, mixer.head_dim),
                    v_f.view(B, L_q, mixer.n_kv_heads, mixer.head_dim),
                    B=B,
                    L=L_q,
                    thw=(T, H_sp, W_sp),
                    is_5d=is_5d,
                    attn_mask=attn_mask,
                    n_prefix_tokens=R,
                    return_kv=return_kv,
                    v0_resid=v_in,
                    v_resid_lambda=v_lam,
                )
            else:
                h_flat = self.norm1(x_flat)
                h_in = h_flat.view(B, T, H_sp, W_sp, -1) if is_5d else h_flat
                fa_kw: dict[str, Any] = {} if is_5d else {"grid_thw": (T, H_sp, W_sp), "n_prefix_tokens": R}
                if attn_mask is not None:
                    fa_kw["attn_mask"] = attn_mask
                if use_vr:
                    fa_kw["v0_resid"] = v_in
                    fa_kw["v_resid_lambda"] = v_lam
                fa_res = mixer(h_in, return_kv=return_kv, **fa_kw)
            return fa_res if return_kv else (fa_res, None)

        # Asymmetric-KV active (`Hp, Wp >= min_hw`): fused RMSNorm + Q/KV MXFP8 when eligible!
        H_kv = (H_sp + 1) // 2
        W_kv = (W_sp + 1) // 2
        L_kv = R + H_sp * W_sp + (T - 1) * H_kv * W_kv
        M_kv = B * L_kv

        if self._can_use_fused_asym_qkv(x_flat, M_q, M_kv):
            q_f, k_f, v_f, H_kv, W_kv = fused_rmsnorm_asymkv_qkv_mxfp8(
                x_flat,
                self.norm1.weight,
                mixer.wq.weight,
                mixer.wk.weight,
                mixer.wv.weight,
                thw=(T, H_sp, W_sp),
                n_prefix_tokens=R,
                eps=self.norm1.eps,
            )
            fa_res = mixer._forward_from_asym_qkv(
                q_f.view(B, L_q, mixer.n_heads, mixer.head_dim),
                k_f.view(B, L_kv, mixer.n_kv_heads, mixer.head_dim),
                v_f.view(B, L_kv, mixer.n_kv_heads, mixer.head_dim),
                B=B,
                L_q=L_q,
                thw=(T, H_sp, W_sp),
                kv_hw=(H_kv, W_kv),
                is_5d=is_5d,
                n_prefix_tokens=R,
                return_kv=return_kv,
                v0_resid=v_in,
                v_resid_lambda=v_lam,
            )
        else:
            # BF16 cooldown / eval / dwconv fallback -> still uses fused AsymKV QKV prep inside mixer!
            h_flat = self.norm1(x_flat)
            h_in = h_flat.view(B, T, H_sp, W_sp, -1) if is_5d else h_flat
            fa_kw = {} if is_5d else {"grid_thw": (T, H_sp, W_sp), "n_prefix_tokens": R}
            if use_vr:
                fa_kw["v0_resid"] = v_in
                fa_kw["v_resid_lambda"] = v_lam
            fa_res = mixer(h_in, return_kv=return_kv, **fa_kw)
        return fa_res if return_kv else (fa_res, None)

    def forward_flat_registers(
        self,
        x_cat: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int],
        n_prefix_tokens: int,
        prompt_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> Any:
        if (
            self.kind != "A"
            or not isinstance(self.mixer, FusedAsymKVFlashAttention3D)
            or (salience_map is not None and getattr(self, "_fa_accepts_salience", False))
        ):
            extra_kw: dict[str, Any] = {}
            if occ_logit is not None:
                extra_kw["occ_logit"] = occ_logit
            if salience_map is not None:
                extra_kw["salience_map"] = salience_map
            return super().forward_flat_registers(
                x_cat,
                grid_thw=grid_thw,
                n_prefix_tokens=n_prefix_tokens,
                prompt_mask=prompt_mask,
                v0_resid=v0_resid,
                return_kv=return_kv,
                **extra_kw,
            )

        mix_cat_raw, kv_out = self._run_asym_fa3d_mixer(
            x_cat,
            thw=grid_thw,
            is_5d=False,
            n_prefix_tokens=n_prefix_tokens,
            attn_mask=None,
            v0_resid=v0_resid,
            return_kv=return_kv,
        )
        mix_cat = _drop_path(mix_cat_raw, self.drop_path, self.training)
        out_cat = self._run_norm2_mlp(x_cat, mix_cat)
        return (out_cat, kv_out) if return_kv else out_cat

    def forward(
        self,
        x: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        registers: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        vis_gate: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> Any:
        if (
            self.kind != "A"
            or not isinstance(self.mixer, FusedAsymKVFlashAttention3D)
            or (salience_map is not None and getattr(self, "_fa_accepts_salience", False))
        ):
            extra_kw: dict[str, Any] = {}
            if occ_logit is not None:
                extra_kw["occ_logit"] = occ_logit
            if salience_map is not None:
                extra_kw["salience_map"] = salience_map
            return super().forward(
                x,
                prompt_mask=prompt_mask,
                conditioning=conditioning,
                registers=registers,
                v0_resid=v0_resid,
                vis_gate=vis_gate,
                return_kv=return_kv,
                **extra_kw,
            )

        if registers is not None:
            B, T, H_sp, W_sp, C = x.shape
            R = registers.shape[1]
            x_cat = torch.cat([registers, x.reshape(B, T * H_sp * W_sp, C)], dim=1)
            flat_res = self.forward_flat_registers(
                x_cat,
                grid_thw=(T, H_sp, W_sp),
                n_prefix_tokens=R,
                prompt_mask=prompt_mask,
                v0_resid=v0_resid,
                return_kv=return_kv,
            )
            if return_kv:
                out_cat, kv_out = flat_res
            else:
                out_cat, kv_out = flat_res, None
            x_out = out_cat[:, R:].view(B, T, H_sp, W_sp, C)
            reg_out = out_cat[:, :R]
            return (x_out, reg_out, kv_out) if return_kv else (x_out, reg_out)

        B, T, H_sp, W_sp, C = x.shape
        x_flat = x.reshape(B, T * H_sp * W_sp, C)
        attn_mask = (
            self._get_block_causal_mask(T, H_sp * W_sp, x.device)
            if (self.causal_temporal and T > 1)
            else None
        )
        mix_raw, kv_out = self._run_asym_fa3d_mixer(
            x_flat,
            thw=(T, H_sp, W_sp),
            is_5d=True,
            n_prefix_tokens=0,
            attn_mask=attn_mask,
            v0_resid=v0_resid,
            return_kv=return_kv,
        )
        mix_out = _drop_path(mix_raw, self.drop_path, self.training)
        out = self._run_norm2_mlp(x, mix_out)
        return (out, kv_out) if return_kv else out


# =============================================================================
# 6. Public Patcher / Unpatcher
# =============================================================================


def patch_asymkv_fused_mxfp8(
    model: nn.Module,
    *,
    min_hw: int = 24,
    pool_mode: str = "avg",
    prefer_bhld: bool = False,
    convert_plain_fa3d: bool = False,
    fuse_norm2: bool = True,
) -> dict[str, int]:
    """Patch `AsymKVFlashAttention3D` (and enclosing `VOSHybridBlock`s) with full fused MXFP8 + `min_hw` guard.

    Preserves all `wq/wk/wv/wo/w1/w2` `FP8Linear` objects, `nn.Parameter` identities, `state_dict()`,
    `NorOKLS(2048)`, `PowerModelEMA`, `TrunkCUDAGraph`, `eval_eager_guard`, and `set_fp8_enabled(False)`.
    Composes cleanly in any call order with `patch_trunk_fused_rmsnorm_mxfp8`, `patch_fa3d_fused_prep`,
    `patch_fa3d_cudnn_fp8`, `patch_vos_mlp_fused_relu2`, and `patch_trunk_cudagraph`!
    """
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod  # no eager getattr (DDP-safe)

    eff_min_hw = max(2, int(min_hw))
    mixers_patched = 0
    blocks_patched = 0
    converted_plain = 0

    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        # Optional one-shot conversion of plain FlashAttention3D (or FusedPrepFlashAttention3D) -> AsymKV
        if convert_plain_fa3d:
            for child_name, child in list(orig.named_children()):
                if isinstance(child, FlashAttention3D) and not isinstance(child, AsymKVFlashAttention3D):
                    asym = AsymKVFlashAttention3D.from_flash_attention_3d(child, pool_mode=pool_mode)
                    setattr(orig, child_name, asym)
                    converted_plain += 1

    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, AsymKVFlashAttention3D):
            if not isinstance(orig, FusedAsymKVFlashAttention3D):
                orig._orig_asym_fa3d_cls = orig.__class__  # type: ignore[attr-defined]
                orig.__class__ = FusedAsymKVFlashAttention3D
            orig._asymkv_min_hw = eff_min_hw  # type: ignore[attr-defined]
            orig._prefer_bhld_prep = bool(prefer_bhld)  # type: ignore[attr-defined]
            orig._skip_fused_shared_qkv = True  # type: ignore[attr-defined]
            mixers_patched += 1

    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, VOSHybridBlock) and isinstance(getattr(orig, "mixer", None), FusedAsymKVFlashAttention3D):
            if not isinstance(orig, FusedAsymKVHybridBlock):
                orig._orig_asym_hybrid_blk_cls = orig.__class__  # type: ignore[attr-defined]
                orig.__class__ = FusedAsymKVHybridBlock
            if not hasattr(orig, "_fp8_active"):
                orig._fp8_active = True  # type: ignore[attr-defined]
            orig._fuse_norm2 = bool(fuse_norm2)  # type: ignore[attr-defined]
            blocks_patched += 1

    return {
        "mixers_patched": mixers_patched,
        "blocks_patched": blocks_patched,
        "converted_plain_fa3d": converted_plain,
        "min_hw": eff_min_hw,
    }


def unpatch_asymkv_fused_mxfp8(model: nn.Module) -> dict[str, int]:
    """Restore patched `FusedAsymKVHybridBlock` & `FusedAsymKVFlashAttention3D` back to prior classes."""
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod  # no eager getattr (DDP-safe)

    blocks_restored = 0
    mixers_restored = 0
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, FusedAsymKVHybridBlock):
            prev_cls = getattr(orig, "_orig_asym_hybrid_blk_cls", FusedRMSNormMXFP8HybridBlock)
            orig.__class__ = prev_cls
            if hasattr(orig, "_orig_asym_hybrid_blk_cls"):
                delattr(orig, "_orig_asym_hybrid_blk_cls")
            blocks_restored += 1
        elif isinstance(orig, FusedAsymKVFlashAttention3D):
            prev_cls = getattr(orig, "_orig_asym_fa3d_cls", AsymKVFlashAttention3D)
            orig.__class__ = prev_cls
            for attr in ("_orig_asym_fa3d_cls", "_asymkv_min_hw", "_prefer_bhld_prep"):
                if hasattr(orig, attr):
                    delattr(orig, attr)
            mixers_restored += 1
    return {"blocks_restored": blocks_restored, "mixers_restored": mixers_restored}


__all__ = [
    "FusedAsymKVFlashAttention3D",
    "FusedAsymKVHybridBlock",
    "asymkv_fa3d_qkv_prep_v1",
    "fused_rmsnorm_asymkv_qkv_mxfp8",
    "patch_asymkv_fused_mxfp8",
    "unpatch_asymkv_fused_mxfp8",
]
