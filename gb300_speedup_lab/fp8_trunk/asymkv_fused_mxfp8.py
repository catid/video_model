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
  - 100% pure Triton 3.9 RMSNorm, SMEM <= 16 KB/CTA (<< 99 KB), zero Python amax calls.
  - Every `@torch.library.custom_op` explicitly registers `AutocastCUDA` + non-aliasing `register_fake`.
  - Zero persistent scratch buffers; zero edits to frozen `b300_400m_scratch/` or committed modules.
"""

from __future__ import annotations

import contextlib
import inspect
import sys
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _ckpt_mod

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
from second_opt.model import RMSNorm, _relu2
from second_opt.vos.models import VOSHybridBlock, VOSMLP, _drop_path

from .fa3d_fused_prep import (
    FusedPrepFlashAttention3D,
    fused_bhld_out_proj_mxfp8,
    vos_fa3d_qkv_prep_v1,
)
from .fused_relu2_mxfp8 import FusedReLU2MXFP8MLP


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """`LowerPrecisionFp` autocast guard (`#1704-2`, `#1732-1`): cast fp16/bf16/fp32 under CUDA autocast; preserve fp64."""
    if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


_ASYM_CODE_RE_FWD = _ckpt_mod.CheckpointFunction.forward.__code__
_FUSED_PREP_FWD_ACCEPTS_SALIENCE: bool = any(
    p.name == "salience_map" or p.kind == inspect.Parameter.VAR_KEYWORD
    for p in inspect.signature(FusedPrepFlashAttention3D.forward).parameters.values()
)


def _asym_in_reentrant_ckpt_fwd() -> bool:
    if torch.compiler.is_compiling():
        return False
    f: Any = sys._getframe(1)
    while f is not None:
        if f.f_code is _ASYM_CODE_RE_FWD:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())):
                return True
        f = f.f_back
    return False
from .fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    _FusedAddRMSNormLinearMXFP8Fn,
    _FusedAddRMSNormReLU2MLPMXFP8Fn,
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
        c_local = tl.arange(0, 32).to(tl.int64)
        c_sub = tl.arange(0, 4).to(tl.int64)

        # Zero-pad trailing 32-row scale stripes when M_kv_pad % 128 != 0 (e.g. M_kv=11296 -> %128=32!)
        if pid_r32 * 32 >= M_pad64:
            z_row = tl.zeros((32, 4), dtype=tl.uint8)
            z_col32 = tl.zeros((32,), dtype=tl.uint8)
            for tile_c in range(0, num_c_tiles):
                tc64 = tl.full((), 1, tl.int64) * tile_c
                row_tile_base = (tile_r * nc64 + tc64) * 512
                tl.store(
                    s_row_u8_ptr + row_tile_base + r_local[:, None] * 16 + r_sub * 4 + c_sub[None, :],
                    z_row,
                )
                if DUAL_AXIS:
                    col_tile_base = (tc64 * nr64 + tile_r) * 512
                    for cs in tl.static_range(4):
                        tl.store(s_col_u8_ptr + col_tile_base + c_local * 16 + cs * 4 + r_sub, z_col32)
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

            off00 = idx00 * D64
            off01 = idx01 * D64
            off10 = idx10 * D64
            off11 = idx11 * D64

            r00 = tl.load(rstd_ptr + idx00, mask=m00, other=0.0).to(tl.float32) * scale
            r01 = tl.load(rstd_ptr + idx01, mask=m01, other=0.0).to(tl.float32) * scale
            r10 = tl.load(rstd_ptr + idx10, mask=m10, other=0.0).to(tl.float32) * scale
            r11 = tl.load(rstd_ptr + idx11, mask=m11, other=0.0).to(tl.float32) * scale

            any_pooled = tl.sum((r_mask & (~is_full)).to(tl.int32), axis=0) > 0
            r_row_off = r_offs * D64

            # Stream across 32x32 MXFP8 blocks (4 KiB FP32 working set -> 0 register spills on sm_103a!)
            num_c_sub = num_c_tiles * 4
            cb = num_c_sub * 0
            while cb < num_c_sub:
                cb64 = cb.to(tl.int64)
                tc64 = cb64 // 4
                cs64 = cb64 % 4
                c_offs = cb64 * 32 + c_local
                c_mask = c_offs < D64
                m_out = r_out_mask[:, None] & c_mask[None, :]
                w_val = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)

                acc = (
                    tl.load(
                        x_ptr + off00[:, None] + c_offs[None, :],
                        mask=m00[:, None] & c_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    * r00[:, None]
                )
                if any_pooled:
                    acc += (
                        tl.load(
                            x_ptr + off01[:, None] + c_offs[None, :],
                            mask=m01[:, None] & c_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        * r01[:, None]
                    )
                    acc += (
                        tl.load(
                            x_ptr + off10[:, None] + c_offs[None, :],
                            mask=m10[:, None] & c_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        * r10[:, None]
                    )
                    acc += (
                        tl.load(
                            x_ptr + off11[:, None] + c_offs[None, :],
                            mask=m11[:, None] & c_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        * r11[:, None]
                    )

                y = acc * w_val[None, :]  # [32, 32] FP32 (4 KiB)

                # Row-wise 1x32 MXFP8 + SWIZZLE_32_4_4
                row_amax = tl.max(tl.abs(y), axis=1)  # [32]
                r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
                r_exp = (r_i32 >> 23) & 0xFF
                r_frac = (r_i32 & 0x7FFFFF) != 0
                s_row_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
                s_row_f32 = tl.cast(tl.maximum(s_row_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_row = tl.clamp(y / s_row_f32[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                tl.store(kv_row_ptr + r_row_off[:, None] + c_offs[None, :], q_row, mask=m_out)
                row_tile_base = (tile_r * nc64 + tc64) * 512
                tl.store(
                    s_row_u8_ptr + row_tile_base + r_local * 16 + r_sub * 4 + cs64,
                    s_row_u8,
                )

                # Col-wise 32x1 MXFP8 + transpose + SWIZZLE_32_4_4 directly from register tile `y`
                if DUAL_AXIS:
                    col_amax = tl.max(tl.abs(y), axis=0)  # [32]
                    c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                    c_exp = (c_i32 >> 23) & 0xFF
                    c_frac = (c_i32 & 0x7FFFFF) != 0
                    s_col_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                    s_col_f32 = tl.cast(tl.maximum(s_col_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                    q_col = tl.clamp(y / s_col_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    qt = tl.trans(q_col)  # [32, 32]
                    tl.store(
                        kv_col_t_ptr + c_offs[:, None] * M_pad64 + r_offs[None, :],
                        qt,
                        mask=c_mask[:, None] & r_out_mask[None, :],
                    )
                    col_tile_base = (tc64 * nr64 + tile_r) * 512
                    tl.store(s_col_u8_ptr + col_tile_base + c_local * 16 + cs64 * 4 + r_sub, s_col_u8)

                cb += 1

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

_GB300_LAB_ASYMKV_AUTOCAST_LIB = torch.library.Library("gb300_lab", "IMPL")


def _cast_asym_cuda_autocast_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.dtype in (torch.float16, torch.bfloat16, torch.float32) and t.dtype != dt) else t


def _asym_is_fake_or_meta(t: torch.Tensor) -> bool:
    return bool(t.is_meta or torch._is_functional_tensor(t) or isinstance(t, torch._subclasses.FakeTensor))


def _asym_is_tracing_or_compiling() -> bool:
    return bool(
        torch.compiler.is_compiling()
        or torch.fx.experimental.proxy_tensor.get_proxy_mode() is not None
    )


def _asym_is_standalone_fake(*tensors: torch.Tensor | None) -> bool:
    if _asym_is_tracing_or_compiling():
        return False
    return any(isinstance(t, torch._subclasses.FakeTensor) for t in tensors if isinstance(t, torch.Tensor))


def _asym_has_invalid_live_cuda_ordinal(*tensors: Any) -> bool:
    if _asym_is_tracing_or_compiling() or not torch.cuda.is_initialized():
        return False
    n_dev = torch.cuda.device_count()
    for t in tensors:
        if isinstance(t, torch._subclasses.FakeTensor) and t.device.type == "cuda":
            idx = t.device.index
            if idx is not None and (idx < 0 or idx >= n_dev):
                return True
    return False


def _asym_prep_fake_grad_arg(t: torch.Tensor, want_grad: bool) -> torch.Tensor:
    tc = t.clone() if t.is_inference() else t
    return tc if want_grad else tc.detach()


def _contig_16b(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous tensor whose `is_neg`/`is_conj` bits are resolved and CUDA base pointer is 16B aligned (`#1712-4`, `#1952`)."""
    if _asym_is_tracing_or_compiling():
        return t.resolve_conj().resolve_neg().contiguous()
    if t.is_conj() or t.is_neg():
        t = t.resolve_conj().resolve_neg()
    c = t if t.is_contiguous() else t.contiguous()
    if c.is_cuda and not _asym_is_fake_or_meta(c) and c.numel() > 0 and (c.data_ptr() & 15) != 0:
        return c.clone(memory_format=torch.contiguous_format)
    return c


def _fresh_non_aliasing(out: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
    """Guarantee `custom_op(mutates_args=())` outputs are contiguous and never alias any input storage (`[P2-3]`)."""
    res = out if out.is_contiguous() else out.contiguous()
    if res.numel() == 0:
        for inp in inputs:
            if isinstance(inp, torch.Tensor) and inp.device == res.device and inp is res:
                return torch.empty_like(res)
        return res
    if _asym_is_fake_or_meta(res):
        for inp in inputs:
            if isinstance(inp, torch.Tensor) and inp.device == res.device and inp is res:
                return res.clone()
        return res
    out_ptr = res.untyped_storage().data_ptr()
    for inp in inputs:
        if (
            isinstance(inp, torch.Tensor)
            and not _asym_is_fake_or_meta(inp)
            and inp.device == res.device
            and inp.numel() > 0
        ):
            if inp.untyped_storage().data_ptr() == out_ptr:
                return res.clone()
    return res


def _is_asym_broadcastable_to(src_shape: tuple[Any, ...], dst_shape: tuple[Any, ...]) -> bool:
    if len(src_shape) > len(dst_shape):
        return False
    padded = (1,) * (len(dst_shape) - len(src_shape)) + tuple(src_shape)
    for s, d in zip(padded, dst_shape):
        if s != d and s != 1:
            return False
    return True


def _check_asym_broadcastable_to(src_shape: tuple[Any, ...], dst_shape: tuple[Any, ...], name: str) -> None:
    if not _is_asym_broadcastable_to(src_shape, dst_shape):
        raise ValueError(f"{name} shape {tuple(src_shape)} is not broadcastable to {tuple(dst_shape)}")


def _validate_and_expand_asym_v0(
    v0: torch.Tensor,
    expected_shape: tuple[int, int, int, int],
    device: torch.device,
) -> torch.Tensor:
    _check_asym_real_float(v0, "v0_resid")
    if v0.device != device:
        raise ValueError(f"v0_resid must be on {device}, got {v0.device}")
    _check_asym_broadcastable_to(tuple(v0.shape), expected_shape, "v0_resid")
    return v0 if tuple(v0.shape) == expected_shape else v0.expand(expected_shape)


def _reduce_asym_grad_to_shape(
    grad: torch.Tensor, target_shape: tuple[Any, ...], out_dtype: torch.dtype
) -> torch.Tensor:
    if tuple(grad.shape) == tuple(target_shape):
        return (grad.to(dtype=out_dtype) if grad.dtype != out_dtype else grad).contiguous()
    nd_diff = grad.ndim - len(target_shape)
    padded = (1,) * nd_diff + tuple(target_shape)
    red_dims = tuple(i for i, (gs, ts) in enumerate(zip(grad.shape, padded)) if ts == 1 and gs != 1)
    acc_dt = torch.float64 if grad.dtype == torch.float64 else torch.float32
    gf = grad.to(dtype=acc_dt)
    if red_dims:
        gf = gf.sum(dim=red_dims, keepdim=True)
    if nd_diff > 0:
        gf = gf.reshape(target_shape)
    return gf.to(dtype=out_dtype).contiguous()


_ASYM_REAL_FLOAT_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _check_asym_real_float(t: torch.Tensor, name: str, *, allow_fp64: bool = True) -> None:
    allowed = _ASYM_REAL_FLOAT_DTYPES if allow_fp64 else (torch.float16, torch.bfloat16, torch.float32)
    if t.dtype not in allowed:
        raise ValueError(f"{name} must have floating-point dtype in {allowed}, got {t.dtype}")


def _asymkv_compute_lkv(T: int, H: int, W: int, R_pre: int) -> tuple[int, int, int]:
    """Compute `(H_kv, W_kv, L_kv)` including `T == 0` prefix-only geometry (`#1672-4c`)."""
    H_kv = (H + 1) // 2
    W_kv = (W + 1) // 2
    L_kv = R_pre if T == 0 else (R_pre + H * W + (T - 1) * H_kv * W_kv)
    return H_kv, W_kv, L_kv


def _validate_asymkv_pool_quant(
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    R_pre: int,
) -> tuple[Any, Any, int, int, int, Any, int]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [M_q, D] x, got {tuple(x.shape)}")
    _check_asym_real_float(x, "x", allow_fp64=False)
    _check_asym_real_float(rstd, "rstd")
    _check_asym_real_float(weight, "weight")
    M_q, D = x.shape
    if D <= 0 or D % 32 != 0:
        raise ValueError(f"MXFP8 requires D > 0 and D % 32 == 0, got D={D}")
    if B < 0 or T < 0 or H < 1 or W < 1 or R_pre < 0:
        raise ValueError(f"Invalid AsymKV geometry B={B}, T={T}, H={H}, W={W}, R_pre={R_pre}")
    L_q = R_pre + T * H * W
    if M_q != B * L_q:
        raise ValueError(f"M_q={M_q} != B*L_q={B * L_q}")
    if rstd.device != x.device or weight.device != x.device:
        raise ValueError(f"x/rstd/weight device mismatch: {x.device}, {rstd.device}, {weight.device}")
    if rstd.numel() != M_q:
        raise ValueError(f"rstd must have M_q={M_q} elements, got {tuple(rstd.shape)}")
    if weight.numel() != D:
        raise ValueError(f"weight must have D={D} elements, got {tuple(weight.shape)}")
    H_kv, W_kv, L_kv = _asymkv_compute_lkv(T, H, W, R_pre)
    M_kv = B * L_kv
    M_kv_pad = _pad_up(M_kv, 32)
    return M_q, D, H_kv, W_kv, L_kv, M_kv, M_kv_pad


def _validate_asymkv_rmsnorm_bwd(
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
) -> tuple[Any, Any, int, int, int, int, Any]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [M_q, D] x, got {tuple(x.shape)}")
    _check_asym_real_float(x, "x", allow_fp64=False)
    _check_asym_real_float(weight, "weight")
    _check_asym_real_float(rstd, "rstd")
    M_q, D = x.shape
    if D <= 0:
        raise ValueError(f"Expected D > 0, got D={D}")
    if B < 0 or T < 0 or H < 1 or W < 1 or R_pre < 0:
        raise ValueError(f"Invalid AsymKV geometry B={B}, T={T}, H={H}, W={W}, R_pre={R_pre}")
    L_q = R_pre + T * H * W
    if M_q != B * L_q:
        raise ValueError(f"M_q={M_q} != B*L_q={B * L_q}")
    H_kv, W_kv, L_kv = _asymkv_compute_lkv(T, H, W, R_pre)
    M_kv = B * L_kv
    dev = x.device
    if weight.device != dev or weight.numel() != D:
        raise ValueError(f"weight must have D={D} elements on {dev}, got {tuple(weight.shape)} on {weight.device}")
    if rstd.device != dev or rstd.numel() != M_q:
        raise ValueError(f"rstd must have M_q={M_q} elements on {dev}, got {tuple(rstd.shape)} on {rstd.device}")
    if has_dq:
        _check_asym_real_float(dq, "dq", allow_fp64=False)
        if dq.device != dev or tuple(dq.shape) != (M_q, D):
            raise ValueError(f"dq must be {(M_q, D)} on {dev}, got {tuple(dq.shape)} on {dq.device}")
    if has_dk:
        _check_asym_real_float(dk, "dk", allow_fp64=False)
        if dk.device != dev or tuple(dk.shape) != (M_kv, D):
            raise ValueError(f"dk must be {(M_kv, D)} on {dev}, got {tuple(dk.shape)} on {dk.device}")
    if has_dv:
        _check_asym_real_float(dv, "dv", allow_fp64=False)
        if dv.device != dev or tuple(dv.shape) != (M_kv, D):
            raise ValueError(f"dv must be {(M_kv, D)} on {dev}, got {tuple(dv.shape)} on {dv.device}")
    return M_q, D, L_q, H_kv, W_kv, L_kv, M_kv


def _norm_asym_rope_2d(
    cos_t: torch.Tensor, sin_t: torch.Tensor, L_tok: Any, n_prefix: int, half_d: int, dev: torch.device, label: str
) -> tuple[torch.Tensor, torch.Tensor]:
    if cos_t.device != dev or sin_t.device != dev:
        raise ValueError(f"{label} RoPE tables must be on {dev}, got {cos_t.device} / {sin_t.device}")
    if tuple(cos_t.shape) != tuple(sin_t.shape):
        raise ValueError(f"{label} cos/sin shapes differ: {tuple(cos_t.shape)} vs {tuple(sin_t.shape)}")
    c, s = cos_t, sin_t
    if c.ndim == 3 and c.shape[0] == 1:
        c, s = c.select(0, 0), s.select(0, 0)
    if L_tok > 0:
        raw_rot = L_tok - int(n_prefix)
        n_rot = raw_rot if isinstance(raw_rot, torch.SymInt) else max(int(raw_rot), 0)
        if c.ndim != 2 or c.shape[0] != n_rot or c.shape[1] != half_d:
            raise ValueError(
                f"{label} RoPE tables must have shape [{n_rot}, {half_d}] (or [1, {n_rot}, {half_d}]), "
                f"got {tuple(cos_t.shape)}"
            )
    return c, s


def _validate_asymkv_prep_fwd(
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
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, L, H, D] Q/K/V, got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    _check_asym_real_float(q, "q")
    _check_asym_real_float(k, "k")
    _check_asym_real_float(v, "v")
    dev = q.device
    if k.device != dev or v.device != dev:
        raise ValueError(f"Q/K/V must share the same device; got {dev}, {k.device}, {v.device}")
    B, L_q, _H_Q, D = q.shape
    B_k, L_kv, H_KV, D_k = k.shape
    if D <= 0 or D % 2 != 0:
        raise ValueError(f"Expected positive even head_dim D, got {D}")
    if B_k != B or D_k != D or tuple(v.shape) != (B, L_kv, H_KV, D):
        raise ValueError(
            f"AsymKV prep shape mismatch: Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if int(n_prefix) < 0:
        raise ValueError(f"n_prefix must be >= 0, got {n_prefix}")
    if use_q_norm:
        _check_asym_real_float(q_norm_w, "q_norm_w")
        if q_norm_w.device != dev or q_norm_w.numel() != D:
            raise ValueError(f"q_norm_w must have {D} elements on {dev}, got {tuple(q_norm_w.shape)}")
    if use_k_norm:
        _check_asym_real_float(k_norm_w, "k_norm_w")
        if k_norm_w.device != dev or k_norm_w.numel() != D:
            raise ValueError(f"k_norm_w must have {D} elements on {dev}, got {tuple(k_norm_w.shape)}")
    if has_v0:
        _check_asym_real_float(v0, "v0_resid")
        if v0.device != dev:
            raise ValueError(f"v0_resid must be on {dev}, got {v0.device}")
        _check_asym_broadcastable_to(tuple(v0.shape), (B, L_kv, H_KV, D), "v0_resid")
        if has_v_lam:
            _check_asym_real_float(v_logit, "v_logit")
            if v_logit.device != dev or v_logit.ndim != 1 or v_logit.shape[0] != H_KV:
                raise ValueError(f"v_logit must be [H_KV={H_KV}] on {dev}, got {tuple(v_logit.shape)}")
    if use_rope:
        half_d = D // 2
        cq, sq = _norm_asym_rope_2d(cos_q, sin_q, L_q, n_prefix, half_d, dev, "Q")
        ck, sk = _norm_asym_rope_2d(cos_k, sin_k, L_kv, n_prefix, half_d, dev, "K")
        return cq, sq, ck, sk
    return cos_q, sin_q, cos_k, sin_k


def _validate_asymkv_prep_bwd(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cq, sq, ck, sk = _validate_asymkv_prep_fwd(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, cos_k, sin_k,
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, process_v and has_v0, process_v and has_v0 and has_v_lam,
    )
    B, L_q, H_Q, D = q_in.shape
    _, L_kv, H_KV, _ = k_in.shape
    dev = q_in.device
    if dq_out.device != dev or tuple(dq_out.shape) != (B, L_q, H_Q, D):
        raise ValueError(f"dq_out must be {(B, L_q, H_Q, D)} on {dev}, got {tuple(dq_out.shape)}")
    if dk_out.device != dev or tuple(dk_out.shape) != (B, L_kv, H_KV, D):
        raise ValueError(f"dk_out must be {(B, L_kv, H_KV, D)} on {dev}, got {tuple(dk_out.shape)}")
    if process_v and (dv_out.device != dev or tuple(dv_out.shape) != (B, L_kv, H_KV, D)):
        raise ValueError(f"dv_out must be {(B, L_kv, H_KV, D)} on {dev}, got {tuple(dv_out.shape)}")
    if B > 0 and L_q > 0 and H_Q > 0 and use_q_norm and (rstd_q.device != dev or rstd_q.numel() != B * L_q * H_Q):
        raise ValueError(f"rstd_q must have {B * L_q * H_Q} elements on {dev}, got {tuple(rstd_q.shape)}")
    if B > 0 and L_kv > 0 and H_KV > 0 and use_k_norm and (rstd_k.device != dev or rstd_k.numel() != B * L_kv * H_KV):
        raise ValueError(f"rstd_k must have {B * L_kv * H_KV} elements on {dev}, got {tuple(rstd_k.shape)}")
    return cq, sq, ck, sk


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
    """Exact FP32 reference for prefix+t0 full-res + `t>0` 2x2-avg pooled RMSNorm (incl. `T == 0`, `#1672-4c`)."""
    with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False):
        D = x_2d.shape[1]
        H_kv, W_kv, L_kv = _asymkv_compute_lkv(T, H, W, R_pre)
        if B == 0 or L_kv == 0:
            return torch.empty((0, D), device=x_2d.device, dtype=torch.float32)
        L_q = R_pre + T * H * W
        y_full = (x_2d.float() * rstd.float().view(-1, 1) * weight.float().view(1, D)).view(B, L_q, D)
        if T == 0:
            return y_full.reshape(-1, D).contiguous()
        x_sp = (y_full.narrow(1, R_pre, L_q - R_pre) if R_pre > 0 else y_full).view(B, T, H, W, D)
        y_t0 = x_sp.select(1, 0).reshape(B, H * W, D)
        if T == 1:
            parts = [y_full.narrow(1, 0, R_pre), y_t0] if R_pre > 0 else [y_t0]
            return torch.cat(parts, dim=1).reshape(-1, D).contiguous()
        x_rest = x_sp.narrow(1, 1, T - 1).reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2)
        y_rest4 = F.avg_pool2d(x_rest, kernel_size=2, stride=2, ceil_mode=((H % 2 != 0) or (W % 2 != 0)))
        y_rest = y_rest4.permute(0, 2, 3, 1).reshape(B, (T - 1) * H_kv * W_kv, D)
        parts = [y_full.narrow(1, 0, R_pre), y_t0, y_rest] if R_pre > 0 else [y_t0, y_rest]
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
    M_q, D, H_kv, W_kv, L_kv, M_kv, M_kv_pad = _validate_asymkv_pool_quant(x, rstd, weight, B, T, H, W, R_pre)
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = _contig_16b(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    rc = _contig_16b(rstd.float())
    wc = _contig_16b(weight.float() if (weight.dtype == torch.float64 and xc.dtype != torch.float64) else weight)
    L_q = R_pre + T * H * W
    out_fp8 = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(M_kv_pad, 128)
    num_c_tiles = _ceil_div(D, 128)

    if M_kv == 0:
        kv_row = torch.empty((0, D), device=xc.device, dtype=out_fp8)
        s_row = torch.empty((0, num_c_tiles * 4), device=xc.device, dtype=torch.float8_e8m0fnu)
        if dual_axis:
            kv_col_t = torch.empty((D, 0), device=xc.device, dtype=out_fp8)
            s_col = torch.empty((num_c_tiles * 128, 0), device=xc.device, dtype=torch.float8_e8m0fnu)
        else:
            kv_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
            s_col = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        return kv_row, s_row, kv_col_t, s_col

    if _HAS_TRITON and xc.is_cuda and xc.dtype in (torch.bfloat16, torch.float16, torch.float32):
        kv_row = torch.empty((M_kv_pad, D), device=xc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.uint8)
        if dual_axis:
            kv_col_t = torch.empty((D, M_kv_pad), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.uint8)
        else:
            kv_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        with torch.cuda.device(xc.device):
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
    _, D, _, _, _, _, M_kv_pad = _validate_asymkv_pool_quant(x, rstd, weight, B, T, H, W, R_pre)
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
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_pool_rmsnorm_mxfp8_quant_v1(
            _cast_asym_cuda_autocast_fp(x, dt), rstd, weight, B, T, H, W, R_pre, dual_axis
        )


_GB300_LAB_ASYMKV_AUTOCAST_LIB.impl(
    "asymkv_pool_rmsnorm_mxfp8_quant_v1", _asymkv_pool_rmsnorm_autocast_cuda, "AutocastCUDA"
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
    M_q, D, L_q, H_kv, W_kv, L_kv, _M_kv = _validate_asymkv_rmsnorm_bwd(
        x, weight, rstd, dq, dk, dv, B, T, H, W, R_pre, has_dq, has_dk, has_dv
    )
    xc = _contig_16b(x)
    if M_q == 0:
        return torch.zeros((0, D), device=xc.device, dtype=xc.dtype), torch.zeros_like(weight).contiguous()

    wc = _contig_16b(weight.float() if (weight.dtype == torch.float64 and xc.dtype != torch.float64) else weight)
    rc = _contig_16b(rstd.float())
    dqc = _contig_16b(dq.float() if (dq.dtype == torch.float64 and xc.dtype != torch.float64) else dq) if has_dq else xc
    dkc = _contig_16b(dk.float() if (dk.dtype == torch.float64 and xc.dtype != torch.float64) else dk) if has_dk else xc
    dvc = _contig_16b(dv.float() if (dv.dtype == torch.float64 and xc.dtype != torch.float64) else dv) if has_dv else xc

    if _HAS_TRITON and xc.is_cuda and D <= 8192 and xc.dtype in (torch.bfloat16, torch.float16, torch.float32):
        dx = torch.empty((M_q, D), device=xc.device, dtype=xc.dtype)
        n_progs = min(max(1, _ceil_div(M_q, 16)), 296)
        rows_per_prog = _ceil_div(M_q, n_progs)
        dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        num_warps = 8 if block_d >= 2048 else (4 if block_d >= 512 else 2)
        with torch.cuda.device(xc.device):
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
        dw = dw_part.sum(dim=0).to(dtype=weight.dtype).contiguous()
        return dx, _fresh_non_aliasing(dw, x, weight, rstd, dq, dk, dv)

    # Exact PyTorch fallback (guard against CPU FP16 autocast `#1672-5c`, `T == 0` `#1672-4c`, & strided/`_neg_view` grads)
    with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False):
        dy = dqc.float().clone() if has_dq else torch.zeros((M_q, D), device=xc.device, dtype=torch.float32)
        if has_dk or has_dv:
            kv_g = (dkc.float() if has_dk else 0.0) + (dvc.float() if has_dv else 0.0)
            kv_g3 = kv_g.reshape(B, L_kv, D)
            n_full = R_pre if T == 0 else (R_pre + H * W)
            dy3 = dy.reshape(B, L_q, D).clone()
            dy3[:, :n_full] += kv_g3[:, :n_full]
            if T > 1:
                g_rest = kv_g3[:, n_full:].view(B * (T - 1), H_kv, W_kv, D)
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

        xhat = xc.float() * rc.view(M_q, 1)
        dw = (dy * xhat).sum(dim=0).to(dtype=weight.dtype).contiguous()
        wdy = dy * wc.float().view(1, D)
        c = (wdy * xhat).mean(dim=-1, keepdim=True)
        dx = ((wdy - xhat * c) * rc.view(M_q, 1)).to(dtype=xc.dtype).contiguous()
    return _fresh_non_aliasing(dx, x, weight, rstd, dq, dk, dv), _fresh_non_aliasing(dw, x, weight, rstd, dq, dk, dv)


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
    M_q, D, _, _, _, _, _ = _validate_asymkv_rmsnorm_bwd(
        x, weight, rstd, dq, dk, dv, B, T, H, W, R_pre, has_dq, has_dk, has_dv
    )
    return torch.empty((M_q, D), device=x.device, dtype=x.dtype), torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)


def _asymkv_rmsnorm_bwd_autocast_cuda(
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
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_rmsnorm_bwd_v1(
            x,
            weight,
            rstd,
            dq,
            dk,
            dv,
            B,
            T,
            H,
            W,
            R_pre,
            has_dq,
            has_dk,
            has_dv,
        )


_GB300_LAB_ASYMKV_AUTOCAST_LIB.impl("asymkv_rmsnorm_bwd_v1", _asymkv_rmsnorm_bwd_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("gb300_lab::asymkv_fa3d_qkv_prep_fwd_v1", mutates_args=())
def _asymkv_fa3d_qkv_prep_fwd_v1(
    q: torch.Tensor,            # [B, L_q, H_Q, D]
    k: torch.Tensor,            # [B, L_kv, H_KV, D]
    v: torch.Tensor,            # [B, L_kv, H_KV, D]
    v0: torch.Tensor,           # broadcastable to [B, L_kv, H_KV, D] or empty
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
    cq_n, sq_n, ck_n, sk_n = _validate_asymkv_prep_fwd(
        q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos_q, sin_q, cos_k, sin_k,
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
    )
    target_dtype = _resolve_cuda_compute_dtype(q)
    qc = _contig_16b(q.to(dtype=target_dtype) if q.dtype != target_dtype else q)
    kc = _contig_16b(k.to(dtype=target_dtype) if k.dtype != target_dtype else k)
    vc = _contig_16b(v.to(dtype=target_dtype) if v.dtype != target_dtype else v)
    B, L_q, H_Q, D = qc.shape
    _, L_kv, H_KV, _ = kc.shape
    half_d = D // 2
    rstd_dt = torch.float64 if qc.dtype == torch.float64 else torch.float32

    q_shape = (B, H_Q, L_q, D) if out_bhld else (B, L_q, H_Q, D)
    kv_shape = (B, H_KV, L_kv, D) if out_bhld else (B, L_kv, H_KV, D)
    if B == 0 or (L_q == 0 and L_kv == 0):
        q_e = torch.empty(q_shape, device=qc.device, dtype=qc.dtype)
        k_e = torch.empty(kv_shape, device=kc.device, dtype=kc.dtype)
        v_e = torch.empty(kv_shape, device=vc.device, dtype=vc.dtype) if process_v else torch.empty((0,), device=vc.device, dtype=vc.dtype)
        rq_e = torch.empty((B * L_q, H_Q), device=qc.device, dtype=rstd_dt) if use_q_norm else torch.empty((0,), device=qc.device, dtype=rstd_dt)
        rk_e = torch.empty((B * L_kv, H_KV), device=kc.device, dtype=rstd_dt) if use_k_norm else torch.empty((0,), device=kc.device, dtype=rstd_dt)
        return q_e, k_e, v_e, rq_e, rk_e

    if has_v0:
        v0_exp = v0 if tuple(v0.shape) == (B, L_kv, H_KV, D) else v0.expand(B, L_kv, H_KV, D)
        v0c = _contig_16b(v0_exp.to(dtype=target_dtype) if v0_exp.dtype != target_dtype else v0_exp)
    else:
        v0c = vc
    qwc = _contig_16b(q_norm_w.float() if (q_norm_w.dtype == torch.float64 and qc.dtype != torch.float64) else q_norm_w) if use_q_norm else qc
    kwc = _contig_16b(k_norm_w.float() if (k_norm_w.dtype == torch.float64 and kc.dtype != torch.float64) else k_norm_w) if use_k_norm else kc
    vlc = _contig_16b(v_logit.float()) if has_v_lam else qc
    cq = _contig_16b(cq_n.float()) if use_rope else qc
    sq = _contig_16b(sq_n.float()) if use_rope else qc
    ck = _contig_16b(ck_n.float()) if use_rope else kc
    sk = _contig_16b(sk_n.float()) if use_rope else kc

    if (
        _HAS_TRITON
        and qc.is_cuda
        and D <= 512
        and H_Q > 0
        and H_KV > 0
        and (L_q > 0 or L_kv > 0)
        and qc.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        q_out = torch.empty(q_shape, device=qc.device, dtype=qc.dtype)
        k_out = torch.empty(kv_shape, device=kc.device, dtype=kc.dtype)
        v_out = torch.empty(kv_shape, device=vc.device, dtype=vc.dtype) if process_v else torch.empty((0,), device=vc.device, dtype=vc.dtype)
        rstd_q = torch.empty((B * L_q, H_Q), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((B * L_kv, H_KV), device=kc.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=kc.device, dtype=torch.float32)

        block_hd = max(16, triton.next_power_of_2(half_d))
        block_l = 32 if block_hd <= 64 else (16 if block_hd <= 128 else 8)
        prep_warps = 4 if block_hd <= 64 else 8
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        with torch.cuda.device(qc.device):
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
                num_warps=prep_warps,
                num_stages=2,
            )
        return q_out, k_out, v_out, rstd_q, rstd_k

    # Exact PyTorch fallback (handles CPU, FP64 gradcheck, D > 512, zero-head/zero-len edge cases; `#1672-4c,5c`)
    with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False):
        acc_dt = torch.float64 if qc.dtype == torch.float64 else torch.float32
        qf = qc.to(dtype=acc_dt)
        if use_q_norm:
            rstd_q = torch.rsqrt(qf.square().mean(dim=-1) + float(eps)).reshape(B * L_q, H_Q)
            qf = qf * rstd_q.view(B, L_q, H_Q, 1) * q_norm_w.to(dtype=acc_dt).view(1, 1, 1, D)
        else:
            rstd_q = torch.empty((0,), device=qc.device, dtype=rstd_dt)

        kf = kc.to(dtype=acc_dt)
        if use_k_norm:
            rstd_k = torch.rsqrt(kf.square().mean(dim=-1) + float(eps)).reshape(B * L_kv, H_KV)
            kf = kf * rstd_k.view(B, L_kv, H_KV, 1) * k_norm_w.to(dtype=acc_dt).view(1, 1, 1, D)
        else:
            rstd_k = torch.empty((0,), device=kc.device, dtype=rstd_dt)

        if use_rope:
            def _rot(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
                if t.shape[1] == 0:
                    return t
                pre = t[:, :n_prefix] if n_prefix > 0 else None
                p = t[:, n_prefix:] if n_prefix > 0 else t
                if p.shape[1] == 0:
                    return t
                p1, p2 = p[..., :half_d], p[..., half_d:]
                c4 = c.view(1, p.shape[1], 1, half_d)
                s4 = s.view(1, p.shape[1], 1, half_d)
                pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
                return torch.cat([pre, pr], dim=1) if pre is not None else pr

            qf = _rot(qf, cq_n.to(dtype=acc_dt), sq_n.to(dtype=acc_dt))
            kf = _rot(kf, ck_n.to(dtype=acc_dt), sk_n.to(dtype=acc_dt))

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
    all_in = (q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos_q, sin_q, cos_k, sin_k)
    return (
        _fresh_non_aliasing(q_out, *all_in),
        _fresh_non_aliasing(k_out, *all_in),
        _fresh_non_aliasing(v_out, *all_in),
        _fresh_non_aliasing(rstd_q, *all_in),
        _fresh_non_aliasing(rstd_k, *all_in),
    )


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
    _validate_asymkv_prep_fwd(
        q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos_q, sin_q, cos_k, sin_k,
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
    )
    B, L_q, H_Q, D = q.shape
    _, L_kv, H_KV, _ = k.shape
    out_dt = _resolve_cuda_compute_dtype(q)
    rstd_dt = torch.float64 if out_dt == torch.float64 else torch.float32
    q_shape = (B, H_Q, L_q, D) if out_bhld else (B, L_q, H_Q, D)
    kv_shape = (B, H_KV, L_kv, D) if out_bhld else (B, L_kv, H_KV, D)
    q_out = torch.empty(q_shape, device=q.device, dtype=out_dt)
    k_out = torch.empty(kv_shape, device=k.device, dtype=out_dt)
    v_out = torch.empty(kv_shape, device=v.device, dtype=out_dt) if process_v else torch.empty((0,), device=v.device, dtype=out_dt)
    rstd_q = torch.empty((B * L_q, H_Q), device=q.device, dtype=rstd_dt) if use_q_norm else torch.empty((0,), device=q.device, dtype=rstd_dt)
    rstd_k = torch.empty((B * L_kv, H_KV), device=k.device, dtype=rstd_dt) if use_k_norm else torch.empty((0,), device=k.device, dtype=rstd_dt)
    return q_out, k_out, v_out, rstd_q, rstd_k


def _asymkv_fa3d_qkv_prep_fwd_autocast_cuda(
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
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_fa3d_qkv_prep_fwd_v1(
            _cast_asym_cuda_autocast_fp(q, dt),
            _cast_asym_cuda_autocast_fp(k, dt),
            _cast_asym_cuda_autocast_fp(v, dt),
            _cast_asym_cuda_autocast_fp(v0, dt) if has_v0 else v0,
            q_norm_w,
            k_norm_w,
            v_logit,
            cos_q,
            sin_q,
            cos_k,
            sin_k,
            eps,
            n_prefix,
            use_q_norm,
            use_k_norm,
            use_rope,
            process_v,
            has_v0,
            has_v_lam,
            out_bhld,
        )


_GB300_LAB_ASYMKV_AUTOCAST_LIB.impl(
    "asymkv_fa3d_qkv_prep_fwd_v1", _asymkv_fa3d_qkv_prep_fwd_autocast_cuda, "AutocastCUDA"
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
    cq_n, sq_n, ck_n, sk_n = _validate_asymkv_prep_bwd(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k,
        cos_q, sin_q, cos_k, sin_k, dq_out, dk_out, dv_out,
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
    )
    B, L_q, H_Q, D = q_in.shape
    _, L_kv, H_KV, _ = k_in.shape
    half_d = D // 2
    v0_orig_shape = tuple(v0.shape) if (process_v and has_v0) else ()

    target_dtype = q_in.dtype
    acc_dt = torch.float64 if target_dtype == torch.float64 else torch.float32
    dev = q_in.device
    if B == 0 or (L_q == 0 and L_kv == 0):
        dq_e = torch.zeros((B, L_q, H_Q, D), device=dev, dtype=target_dtype)
        dk_e = torch.zeros((B, L_kv, H_KV, D), device=dev, dtype=target_dtype)
        dv_e = torch.zeros((B, L_kv, H_KV, D), device=dev, dtype=target_dtype) if process_v else torch.empty((0,), device=dev, dtype=target_dtype)
        dv0_e = torch.zeros(v0_orig_shape, device=dev, dtype=target_dtype) if (process_v and has_v0) else torch.empty((0,), device=dev, dtype=target_dtype)
        dqw_e = torch.zeros(q_norm_w.shape, device=dev, dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=dev, dtype=acc_dt)
        dkw_e = torch.zeros(k_norm_w.shape, device=dev, dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=dev, dtype=acc_dt)
        dvl_e = torch.zeros((H_KV,), device=dev, dtype=acc_dt) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=acc_dt)
        return dq_e, dk_e, dv_e, dv0_e, dqw_e, dkw_e, dvl_e

    qc = _contig_16b(q_in)
    kc = _contig_16b(k_in.to(dtype=target_dtype) if k_in.dtype != target_dtype else k_in)
    vc = _contig_16b(v_in.to(dtype=target_dtype) if v_in.dtype != target_dtype else v_in) if process_v else kc
    if process_v and has_v0:
        v0_exp = v0 if v0_orig_shape == (B, L_kv, H_KV, D) else v0.expand(B, L_kv, H_KV, D)
        v0c = _contig_16b(v0_exp.to(dtype=target_dtype) if v0_exp.dtype != target_dtype else v0_exp)
    else:
        v0c = kc
    qwc = _contig_16b(q_norm_w.float() if (q_norm_w.dtype == torch.float64 and qc.dtype != torch.float64) else q_norm_w) if use_q_norm else qc
    kwc = _contig_16b(k_norm_w.float() if (k_norm_w.dtype == torch.float64 and kc.dtype != torch.float64) else k_norm_w) if use_k_norm else kc
    vlc = _contig_16b(v_logit.float()) if (process_v and has_v0 and has_v_lam) else qc
    rq = _contig_16b(rstd_q.float()) if use_q_norm else qc
    rk = _contig_16b(rstd_k.float()) if use_k_norm else kc
    cq = _contig_16b(cq_n.float()) if use_rope else qc
    sq = _contig_16b(sq_n.float()) if use_rope else qc
    ck = _contig_16b(ck_n.float()) if use_rope else kc
    sk = _contig_16b(sk_n.float()) if use_rope else kc

    def _prep_grad_16b(g: torch.Tensor) -> torch.Tensor:
        if g.dtype == torch.float64 and qc.dtype != torch.float64:
            g = g.float()
        if (
            not g.is_conj()
            and not g.is_neg()
            and g.stride(-1) == 1
            and (not g.is_cuda or _asym_is_fake_or_meta(g) or g.numel() == 0 or (g.data_ptr() & 15) == 0)
        ):
            return g
        return _contig_16b(g)

    dqo = _prep_grad_16b(dq_out)
    dko = _prep_grad_16b(dk_out)
    dvo = _prep_grad_16b(dv_out) if process_v else dko

    if (
        _HAS_TRITON
        and qc.is_cuda
        and D <= 512
        and H_Q > 0
        and H_KV > 0
        and (L_q > 0 or L_kv > 0)
        and qc.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        dq_in = torch.empty_like(qc)
        dk_in = torch.empty_like(kc)
        dv_in = torch.empty_like(vc) if process_v else torch.empty((0,), device=kc.device, dtype=kc.dtype)
        dv0_full = torch.empty_like(v0c) if (process_v and has_v0) else torch.empty((0,), device=kc.device, dtype=kc.dtype)

        block_hd = max(16, triton.next_power_of_2(half_d))
        block_l = 32 if block_hd <= 64 else (16 if block_hd <= 128 else 8)
        prep_warps = 4 if block_hd <= 64 else 8
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        n_tiles_q_tot = B * n_tiles_q
        total_tiles = n_tiles_q_tot + B * n_tiles_kv
        n_progs = min(max(1, total_tiles), 296)
        tiles_per_prog = _ceil_div(total_tiles, n_progs)

        dqw_part = torch.empty((n_progs, D), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)
        dkw_part = torch.empty((n_progs, D), device=kc.device, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=kc.device, dtype=torch.float32)
        dvlam_part = torch.empty((n_progs, H_KV), device=kc.device, dtype=torch.float32) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=kc.device, dtype=torch.float32)

        with torch.cuda.device(qc.device):
            _asymkv_fa3d_qkv_prep_bwd_kernel[(n_progs,)](
                qc, kc, vc, v0c, qwc, kwc, vlc, rq, rk,
                cq, sq, ck, sk,
                dqo, dko, dvo,
                dq_in, dk_in, dv_in, dv0_full,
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
                num_warps=prep_warps,
                num_stages=2,
            )
        dqw = dqw_part.sum(dim=0).to(dtype=q_norm_w.dtype).contiguous() if use_q_norm else torch.empty((0,), device=qc.device, dtype=torch.float32)
        dkw = dkw_part.sum(dim=0).to(dtype=k_norm_w.dtype).contiguous() if use_k_norm else torch.empty((0,), device=kc.device, dtype=torch.float32)
        dv_lam = dvlam_part.sum(dim=0).contiguous() if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=kc.device, dtype=torch.float32)
        dv0 = _reduce_asym_grad_to_shape(dv0_full, v0_orig_shape, v0c.dtype) if (process_v and has_v0) else dv0_full
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    # Exact PyTorch fallback (preserves FP64 for gradcheck; guards CPU FP16 autocast `#1672-4c,5c`!)
    with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False):
        def _inv_rot(dy: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            if dy.shape[1] == 0:
                return dy
            pre = dy[:, :n_prefix] if n_prefix > 0 else None
            p = dy[:, n_prefix:] if n_prefix > 0 else dy
            if p.shape[1] == 0:
                return dy
            dy1, dy2 = p[..., :half_d], p[..., half_d:]
            c4 = c.view(1, p.shape[1], 1, half_d)
            s4 = s.view(1, p.shape[1], 1, half_d)
            pr = torch.cat([dy1 * c4 + dy2 * s4, -dy1 * s4 + dy2 * c4], dim=-1)
            return torch.cat([pre, pr], dim=1) if pre is not None else pr

        du_q = _inv_rot(dqo.to(dtype=acc_dt), cq_n.to(dtype=acc_dt), sq_n.to(dtype=acc_dt)) if use_rope else dqo.to(dtype=acc_dt)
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

        du_k = _inv_rot(dko.to(dtype=acc_dt), ck_n.to(dtype=acc_dt), sk_n.to(dtype=acc_dt)) if use_rope else dko.to(dtype=acc_dt)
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
                dv0 = _reduce_asym_grad_to_shape(lam * dvf, v0_orig_shape, v0c.dtype)
            else:
                dv_in = dvf.to(dtype=vc.dtype)
                dv0 = torch.empty((0,), device=kc.device, dtype=kc.dtype)
                dv_lam = torch.empty((0,), device=kc.device, dtype=acc_dt)
        else:
            dv_in = torch.empty((0,), device=kc.device, dtype=kc.dtype)
            dv0 = torch.empty((0,), device=kc.device, dtype=kc.dtype)
            dv_lam = torch.empty((0,), device=kc.device, dtype=acc_dt)

    all_in_bwd = (
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k,
        cos_q, sin_q, cos_k, sin_k, dq_out, dk_out, dv_out,
    )
    return (
        _fresh_non_aliasing(dq_in, *all_in_bwd),
        _fresh_non_aliasing(dk_in, *all_in_bwd),
        _fresh_non_aliasing(dv_in, *all_in_bwd),
        _fresh_non_aliasing(dv0, *all_in_bwd),
        _fresh_non_aliasing(dqw, *all_in_bwd),
        _fresh_non_aliasing(dkw, *all_in_bwd),
        _fresh_non_aliasing(dv_lam, *all_in_bwd),
    )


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
    _validate_asymkv_prep_bwd(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k,
        cos_q, sin_q, cos_k, sin_k, dq_out, dk_out, dv_out,
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
    )
    H_KV = k_in.shape[2]
    out_dt = q_in.dtype
    acc_dt = torch.float64 if out_dt == torch.float64 else torch.float32
    dq_in = torch.empty(q_in.shape, device=q_in.device, dtype=out_dt)
    dk_in = torch.empty(k_in.shape, device=k_in.device, dtype=out_dt)
    dv_in = torch.empty(v_in.shape, device=v_in.device, dtype=out_dt) if process_v else torch.empty((0,), device=k_in.device, dtype=out_dt)
    dv0 = torch.empty(v0.shape, device=v0.device, dtype=out_dt) if (process_v and has_v0) else torch.empty((0,), device=k_in.device, dtype=out_dt)
    dqw = torch.empty(q_norm_w.shape, device=q_norm_w.device, dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=q_in.device, dtype=acc_dt)
    dkw = torch.empty(k_norm_w.shape, device=k_norm_w.device, dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=k_in.device, dtype=acc_dt)
    dv_lam = torch.empty((H_KV,), device=k_in.device, dtype=acc_dt) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=k_in.device, dtype=acc_dt)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


def _asymkv_fa3d_qkv_prep_bwd_autocast_cuda(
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
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_fa3d_qkv_prep_bwd_v1(
            q_in,
            k_in,
            v_in,
            v0,
            q_norm_w,
            k_norm_w,
            v_logit,
            rstd_q,
            rstd_k,
            cos_q,
            sin_q,
            cos_k,
            sin_k,
            dq_out,
            dk_out,
            dv_out,
            n_prefix,
            use_q_norm,
            use_k_norm,
            use_rope,
            process_v,
            has_v0,
            has_v_lam,
        )


_GB300_LAB_ASYMKV_AUTOCAST_LIB.impl(
    "asymkv_fa3d_qkv_prep_bwd_v1", _asymkv_fa3d_qkv_prep_bwd_autocast_cuda, "AutocastCUDA"
)


# =============================================================================
# 4. Autograd Functions & Functional Entrypoints
# =============================================================================


class _FusedRMSNormAsymKVQKVFn:
    """Non-`Function` proxy avoiding Python 3.13 Dynamo `LOAD_SUPER_ATTR` (`super().apply`) crash (`#1952`)
    while bypassing C++ `THPFunction_apply` / `AccumulateGrad` on standalone `FakeTensor`s (`#1891`, `#1929-4`)."""

    @staticmethod
    def apply(*args: Any):
        (
            x_2d, norm_w, wq, wk, wv, eps, B, T, H, W, R_pre,
            need_dx, need_dnorm_w, need_dwq, need_dwk, need_dwv,
        ) = args
        if _asym_is_standalone_fake(x_2d, norm_w, wq, wk, wv):
            if _asym_has_invalid_live_cuda_ordinal(x_2d, norm_w, wq, wk, wv):
                with torch.no_grad():
                    _, _, L_kv_oob = _asymkv_compute_lkv(int(T), int(H), int(W), int(R_pre))
                    M_kv_oob = int(B) * L_kv_oob
                    return (
                        x_2d.new_empty((x_2d.shape[0], wq.shape[0]), dtype=torch.bfloat16),
                        x_2d.new_empty((M_kv_oob, wk.shape[0]), dtype=torch.bfloat16),
                        x_2d.new_empty((M_kv_oob, wv.shape[0]), dtype=torch.bfloat16),
                    )
            any_bwd = bool(torch.is_grad_enabled() and (need_dx or need_dnorm_w or need_dwq or need_dwk or need_dwv))
            grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
            with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False), grad_ctx:
                xd = _asym_prep_fake_grad_arg(x_2d, bool(any_bwd and need_dx))
                nwd = _asym_prep_fake_grad_arg(norm_w, bool(any_bwd and need_dnorm_w))
                wqd = _asym_prep_fake_grad_arg(wq, bool(any_bwd and need_dwq))
                wkd = _asym_prep_fake_grad_arg(wk, bool(any_bwd and need_dwk))
                wvd = _asym_prep_fake_grad_arg(wv, bool(any_bwd and need_dwv))
                M_q, D = xd.shape
                if M_q == 0:
                    rstd_fk = torch.empty((0,), device=xd.device, dtype=torch.float32)
                    hq_f = xd.float()
                else:
                    xf = xd.float()
                    rstd_fk = torch.rsqrt(xf.square().mean(dim=-1) + float(eps))
                    hq_f = xf * rstd_fk.unsqueeze(-1) * nwd.float().unsqueeze(0)
                hkv_f = _asymkv_pool_rmsnorm_pytorch_ref(xd, rstd_fk, nwd, int(B), int(T), int(H), int(W), int(R_pre))
                q = F.linear(hq_f, wqd.float()).to(torch.bfloat16)
                k = F.linear(hkv_f, wkd.float()).to(torch.bfloat16)
                v = F.linear(hkv_f, wvd.float()).to(torch.bfloat16)
                return q, k, v
        return _FusedRMSNormAsymKVQKVFnImpl.apply(*args)


class _FusedRMSNormAsymKVQKVFnImpl(torch.autograd.Function):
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
        ctx.set_materialize_grads(False)
        x_2d = _contig_16b(x_2d)
        norm_w = _contig_16b(norm_w)
        wq = _contig_16b(wq)
        wk = _contig_16b(wk)
        wv = _contig_16b(wv)
        M_q = x_2d.shape[0]
        H_kv, W_kv, L_kv = _asymkv_compute_lkv(T, H, W, R_pre)
        M_kv = B * L_kv

        need_dh = bool(need_dx or need_dnorm_w)
        need_dwkv = bool(need_dwk or need_dwv)
        need_bwd = bool(need_dh or need_dwq or need_dwkv)

        if M_q == 0 or M_kv == 0 or not x_2d.is_cuda:
            with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False):
                D = x_2d.shape[1]
                empty = x_2d.new_empty((0,))
                if M_q == 0:
                    rstd_cpu = torch.empty((0,), device=x_2d.device, dtype=torch.float32)
                    hq_f = torch.empty((0, D), device=x_2d.device, dtype=torch.float32)
                else:
                    xf = x_2d.float()
                    rstd_cpu = torch.rsqrt(xf.square().mean(dim=-1) + float(eps))
                    hq_f = xf * rstd_cpu.unsqueeze(-1) * norm_w.float().unsqueeze(0)
                hkv_f = _asymkv_pool_rmsnorm_pytorch_ref(x_2d, rstd_cpu, norm_w, int(B), int(T), int(H), int(W), int(R_pre))
                q = F.linear(hq_f, wq.float()).to(torch.bfloat16)
                k = F.linear(hkv_f, wk.float()).to(torch.bfloat16)
                v = F.linear(hkv_f, wv.float()).to(torch.bfloat16)
                if need_bwd:
                    ctx.save_for_backward(
                        x_2d if need_dh else empty,
                        norm_w if need_dh else empty,
                        rstd_cpu if need_dh else empty,
                        hq_f if need_dwq else empty,
                        empty,
                        hkv_f if need_dwkv else empty,
                        empty,
                        wq if need_dh else empty,
                        empty,
                        wk if need_dh else empty,
                        empty,
                        wv if need_dh else empty,
                        empty,
                    )
                    ctx.meta = (B, T, H, W, R_pre, M_q, M_kv, x_2d.dtype, wq.dtype, wk.dtype, wv.dtype, True)
                return q, k, v

        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            _, _, rstd, hq_row, shq_row, hq_col_t, shq_col = _fused_rmsnorm_mxfp8_quant_v1(
                x_2d, x_2d, norm_w, float(eps), False, False, bool(need_dwq)
            )
            hkv_row, shkv_row, hkv_col_t, shkv_col = _asymkv_pool_rmsnorm_mxfp8_quant_v1(
                x_2d, rstd, norm_w, int(B), int(T), int(H), int(W), int(R_pre), bool(need_dwkv)
            )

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
            ctx.meta = (B, T, H, W, R_pre, M_q, M_kv, x_2d.dtype, wq.dtype, wk.dtype, wv.dtype, False)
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
        B, T, H, W, R_pre, M_q, M_kv, x_dtype, wq_dtype, wk_dtype, wv_dtype, is_pt_fb = ctx.meta

        dx = dnorm_w = dwq = dwk = dwv = None
        dh_q: torch.Tensor | None = None
        dh_k: torch.Tensor | None = None
        dh_v: torch.Tensor | None = None

        if is_pt_fb:
            with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False):
                if grad_q is not None and (need_dh or need_dwq):
                    gq_r = grad_q.resolve_conj().resolve_neg() if (_asym_is_tracing_or_compiling() or grad_q.is_conj() or grad_q.is_neg()) else grad_q
                    dqf = gq_r.float()
                    if need_dh:
                        dh_q = (dqf @ wq_col_t.float()).to(torch.bfloat16)
                    if need_dwq:
                        dwq = (dqf.t() @ hq_col_t).to(wq_dtype)
                if grad_k is not None and (need_dh or need_dwk):
                    gk_r = grad_k.resolve_conj().resolve_neg() if (_asym_is_tracing_or_compiling() or grad_k.is_conj() or grad_k.is_neg()) else grad_k
                    dkf = gk_r.float()
                    if need_dh:
                        dh_k = (dkf @ wk_col_t.float()).to(torch.bfloat16)
                    if need_dwk:
                        dwk = (dkf.t() @ hkv_col_t).to(wk_dtype)
                if grad_v is not None and (need_dh or need_dwv):
                    gv_r = grad_v.resolve_conj().resolve_neg() if (_asym_is_tracing_or_compiling() or grad_v.is_conj() or grad_v.is_neg()) else grad_v
                    dvf = gv_r.float()
                    if need_dh:
                        dh_v = (dvf @ wv_col_t.float()).to(torch.bfloat16)
                    if need_dwv:
                        dwv = (dvf.t() @ hkv_col_t).to(wv_dtype)
                if need_dh:
                    has_dq = dh_q is not None
                    has_dk = dh_k is not None
                    has_dv = dh_v is not None
                    if (has_dq or has_dk or has_dv) and M_q > 0:
                        empty = x_2d.new_empty((0,))
                        dx_raw, dnorm_w_raw = _asymkv_rmsnorm_bwd_v1(
                            x_2d, norm_w, rstd,
                            dh_q if has_dq else empty,
                            dh_k if has_dk else empty,
                            dh_v if has_dv else empty,
                            int(B), int(T), int(H), int(W), int(R_pre),
                            has_dq, has_dk, has_dv,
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

        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            if grad_q is not None and (need_dh or need_dwq):
                dqc = _contig_16b(grad_q)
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
                dkc = _contig_16b(grad_k)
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
                dvc = _contig_16b(grad_v)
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
    _check_asym_real_float(x, "x", allow_fp64=False)
    _check_asym_real_float(norm_w, "norm_w")
    B, L_q, D = x.shape
    if D <= 0 or D % 32 != 0:
        raise ValueError(f"MXFP8 requires D > 0 and D % 32 == 0, got D={D}")
    if len(thw) != 3:
        raise ValueError(f"Expected 3-tuple thw, got {thw}")
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    R_pre = int(n_prefix_tokens)
    if B < 0 or T < 0 or H < 1 or W < 1 or R_pre < 0:
        raise ValueError(f"Invalid AsymKV geometry B={B}, T={T}, H={H}, W={W}, R_pre={R_pre}")
    if L_q != R_pre + T * H * W:
        raise ValueError(f"L_q={L_q} != n_prefix_tokens={R_pre} + T*H*W={T * H * W}")
    dev = x.device
    if norm_w.device != dev or norm_w.numel() != D:
        raise ValueError(f"norm_w must have {D} elements on {dev}, got {tuple(norm_w.shape)}")
    for w_name, w_t in (("wq", wq), ("wk", wk), ("wv", wv)):
        _check_asym_real_float(w_t, w_name, allow_fp64=False)
        if (
            w_t.device != dev
            or w_t.ndim != 2
            or w_t.shape[1] != D
            or w_t.shape[0] <= 0
            or (w_t.shape[0] % 32 != 0)
        ):
            raise ValueError(
                f"{w_name} must be 2D [out % 32 == 0, D={D}] on {dev}, got {tuple(w_t.shape)} on {w_t.device}"
            )
    H_kv, W_kv, L_kv = _asymkv_compute_lkv(T, H, W, R_pre)

    oob_fake_cuda = _asym_has_invalid_live_cuda_ordinal(x, norm_w, wq, wk, wv)
    req_x = bool(x.requires_grad and not oob_fake_cuda)
    req_nw = bool(norm_w.requires_grad and not oob_fake_cuda)
    req_wq = bool(wq.requires_grad and not oob_fake_cuda)
    req_wk = bool(wk.requires_grad and not oob_fake_cuda)
    req_wv = bool(wv.requires_grad and not oob_fake_cuda)

    x_src = x.detach() if oob_fake_cuda else x
    nw_src = norm_w.detach() if oob_fake_cuda else norm_w
    wq_src = wq.detach() if oob_fake_cuda else wq
    wk_src = wk.detach() if oob_fake_cuda else wk
    wv_src = wv.detach() if oob_fake_cuda else wv

    target_dtype = _resolve_cuda_compute_dtype(x_src)
    x_in = x_src.to(dtype=target_dtype) if (x_src.is_cuda and x_src.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x_src
    x_2d = _contig_16b(x_in.reshape(B * L_q, D))
    nw = _contig_16b(nw_src)
    wqc = _contig_16b(wq_src)
    wkc = _contig_16b(wk_src)
    wvc = _contig_16b(wv_src)
    if torch.compiler.is_compiling():
        if wkc is wqc:
            wkc = wkc.view_as(wkc)
        if wvc is wqc or wvc is wkc:
            wvc = wvc.view_as(wvc)

    grad_en = bool((torch.is_grad_enabled() or _asym_in_reentrant_ckpt_fwd()) and not oob_fake_cuda)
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
        bool(grad_en and req_x),
        bool(grad_en and req_nw),
        bool(grad_en and req_wq),
        bool(grad_en and req_wk),
        bool(grad_en and req_wv),
    )
    return (
        q_2d.view(B, L_q, wqc.shape[0]),
        k_2d.view(B, L_kv, wkc.shape[0]),
        v_2d.view(B, L_kv, wvc.shape[0]),
        H_kv,
        W_kv,
    )


class _FusedAsymKVFA3DQKVPrepFn:
    """Non-`Function` proxy avoiding Python 3.13 Dynamo `LOAD_SUPER_ATTR` (`super().apply`) crash (`#1952`)
    while bypassing C++ `THPFunction_apply` / `AccumulateGrad` on standalone `FakeTensor`s (`#1891`, `#1929-4`)."""

    @staticmethod
    def apply(*args: Any):
        (
            q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit_1d,
            cos_q, sin_q, cos_k, sin_k, eps, n_prefix, out_bhld,
        ) = args
        if _asym_is_standalone_fake(q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit_1d, cos_q, sin_q, cos_k, sin_k):
            use_q_norm = q_norm_w is not None
            use_k_norm = k_norm_w is not None
            use_rope = (cos_q is not None) and (sin_q is not None)
            ck_eff = cos_k if cos_k is not None else cos_q
            sk_eff = sin_k if sin_k is not None else sin_q
            has_v0 = v0_resid is not None
            has_v_lam = has_v0 and (v_logit_1d is not None)
            process_v = bool(has_v0 or out_bhld)
            empty_q = q.new_empty((0,))
            empty_f32 = torch.empty((0,), device=q.device, dtype=torch.float32)
            cq_n, sq_n, ck_n, sk_n = _validate_asymkv_prep_fwd(
                q, k, v,
                v0_resid if has_v0 else empty_q,
                q_norm_w if use_q_norm else empty_f32,
                k_norm_w if use_k_norm else empty_f32,
                v_logit_1d if has_v_lam else empty_f32,
                cos_q if use_rope else empty_f32,
                sin_q if use_rope else empty_f32,
                ck_eff if use_rope else empty_f32,
                sk_eff if use_rope else empty_f32,
                int(n_prefix), use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
            )
            out_dt = _resolve_cuda_compute_dtype(q)
            B, L_q, H_Q, D = q.shape
            _, L_kv, H_KV, _ = k.shape
            if _asym_has_invalid_live_cuda_ordinal(q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit_1d, cos_q, sin_q, cos_k, sin_k):
                with torch.no_grad():
                    q_sh = (B, H_Q, L_q, D) if out_bhld else (B, L_q, H_Q, D)
                    kv_sh = (B, H_KV, L_kv, D) if out_bhld else (B, L_kv, H_KV, D)
                    v_sh = kv_sh if out_bhld else (B, L_kv, H_KV, D)
                    return (
                        q.new_empty(q_sh, dtype=out_dt),
                        k.new_empty(kv_sh, dtype=out_dt),
                        v.new_empty(v_sh, dtype=out_dt),
                    )
            acc_dt = torch.float64 if out_dt == torch.float64 else torch.float32
            want_g = bool(
                torch.is_grad_enabled()
                and any(
                    t is not None and bool(t.requires_grad)
                    for t in (q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit_1d)
                )
            )
            grad_ctx = contextlib.nullcontext() if want_g else torch.no_grad()
            with torch.amp.autocast("cpu", enabled=False), torch.amp.autocast("cuda", enabled=False), grad_ctx:
                half_d = D // 2
                n_pre = int(n_prefix)
                qf = _asym_prep_fake_grad_arg(q, want_g and bool(q.requires_grad)).to(dtype=acc_dt)
                kf = _asym_prep_fake_grad_arg(k, want_g and bool(k.requires_grad)).to(dtype=acc_dt)
                vd = _asym_prep_fake_grad_arg(v, want_g and bool(v.requires_grad))
                if use_q_norm and q_norm_w is not None:
                    qwf = _asym_prep_fake_grad_arg(q_norm_w, want_g and bool(q_norm_w.requires_grad)).to(dtype=acc_dt)
                    qf = qf * torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + float(eps)) * qwf.view(1, 1, 1, D)
                if use_k_norm and k_norm_w is not None:
                    kwf = _asym_prep_fake_grad_arg(k_norm_w, want_g and bool(k_norm_w.requires_grad)).to(dtype=acc_dt)
                    kf = kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + float(eps)) * kwf.view(1, 1, 1, D)
                if use_rope:
                    def _rot_fk(t_in: torch.Tensor, ct: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
                        t_len = int(t_in.shape[1])
                        if t_len == 0:
                            return t_in
                        pre = t_in.narrow(1, 0, min(n_pre, t_len)) if n_pre > 0 else None
                        p = t_in.narrow(1, min(n_pre, t_len), max(t_len - n_pre, 0)) if n_pre > 0 else t_in
                        if p.shape[1] == 0:
                            return t_in
                        p1, p2 = p.narrow(-1, 0, half_d), p.narrow(-1, half_d, half_d)
                        c4, s4 = ct.view(1, p.shape[1], 1, half_d), st.view(1, p.shape[1], 1, half_d)
                        pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
                        return torch.cat([pre, pr], dim=1) if pre is not None else pr

                    qf = _rot_fk(qf, cq_n.detach().to(dtype=acc_dt), sq_n.detach().to(dtype=acc_dt))
                    kf = _rot_fk(kf, ck_n.detach().to(dtype=acc_dt), sk_n.detach().to(dtype=acc_dt))
                q_out = qf.to(dtype=out_dt)
                k_out = kf.to(dtype=out_dt)
                if process_v:
                    if has_v0 and v0_resid is not None:
                        v0f = _asym_prep_fake_grad_arg(v0_resid, want_g and bool(v0_resid.requires_grad)).to(dtype=acc_dt)
                        v0e = v0f if tuple(v0f.shape) == (B, L_kv, H_KV, D) else v0f.expand(B, L_kv, H_KV, D)
                        if has_v_lam and v_logit_1d is not None:
                            vlf = _asym_prep_fake_grad_arg(v_logit_1d, want_g and bool(v_logit_1d.requires_grad)).to(dtype=acc_dt)
                            lam = torch.sigmoid(vlf).view(1, 1, H_KV, 1)
                            v_out = ((1.0 - lam) * vd.to(dtype=acc_dt) + lam * v0e).to(dtype=out_dt)
                        else:
                            v_out = (0.5 * vd.to(dtype=acc_dt) + 0.5 * v0e).to(dtype=out_dt)
                    else:
                        v_out = vd.to(dtype=out_dt) if vd.dtype != out_dt else vd.clone()
                else:
                    v_out = vd.to(dtype=out_dt) if vd.dtype != out_dt else vd.clone()
                if out_bhld:
                    q_out = q_out.transpose(1, 2).contiguous()
                    k_out = k_out.transpose(1, 2).contiguous()
                    if process_v:
                        v_out = v_out.transpose(1, 2).contiguous()
                return q_out.contiguous(), k_out.contiguous(), v_out.contiguous()
        return _FusedAsymKVFA3DQKVPrepFnImpl.apply(*args)


class _FusedAsymKVFA3DQKVPrepFnImpl(torch.autograd.Function):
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
        ctx.set_materialize_grads(False)
        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = (cos_q is not None) and (sin_q is not None)
        ck_eff = cos_k if cos_k is not None else cos_q
        sk_eff = sin_k if sin_k is not None else sin_q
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
            ck_eff if use_rope else empty_f32,
            sk_eff if use_rope else empty_f32,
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
        v_ret = v_out if process_v else (v.to(dtype=q_out.dtype) if v.dtype != q_out.dtype else v.clone())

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
            ck_eff if use_rope else empty_f32,
            sk_eff if use_rope else empty_f32,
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
            tuple(v0_resid.shape) if v0_resid is not None else (),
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
        if grad_q_out is None and grad_k_out is None and grad_v_out is None:
            return (None,) * 14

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
            v0_shape,
            q_dtype,
            k_dtype,
            v_dtype,
            v0_dtype,
            vl_dtype,
        ) = ctx.flags

        B, L_q, H_Q, D = q_shape
        _, L_kv, H_KV, _ = k_shape
        dev = q_in.device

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

        q_pass = q_in if use_q_norm else torch.empty((B, L_q, H_Q, D), device=dev, dtype=q_dtype)
        k_pass = k_in if use_k_norm else torch.empty((B, L_kv, H_KV, D), device=dev, dtype=k_dtype)
        v_pass = v_in if (process_v and has_v0 and has_v_lam) else torch.empty((B, L_kv, H_KV, D), device=dev, dtype=v_dtype)
        v0_pass = (
            v0
            if (process_v and has_v0 and has_v_lam)
            else torch.empty(v0_shape if (process_v and has_v0) else (B, L_kv, H_KV, D), device=dev, dtype=v0_dtype)
        )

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
                dv_ret = (
                    (grad_v_out.to(dtype=v_dtype) if grad_v_out.dtype != v_dtype else grad_v_out.clone())
                    if grad_v_out is not None
                    else torch.zeros((B, L_kv, H_KV, D), device=dev, dtype=v_dtype)
                )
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
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, L, H, D] Q/K/V, got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    _check_asym_real_float(q, "q")
    _check_asym_real_float(k, "k")
    _check_asym_real_float(v, "v")
    if v0_resid is not None:
        _check_asym_real_float(v0_resid, "v0_resid")
    if q_norm_w is not None:
        _check_asym_real_float(q_norm_w, "q_norm_w")
    if k_norm_w is not None:
        _check_asym_real_float(k_norm_w, "k_norm_w")
    if (cos_q is None) != (sin_q is None):
        raise ValueError("cos_q and sin_q must both be provided or both be None")
    if (cos_k is None) != (sin_k is None):
        raise ValueError("cos_k and sin_k must both be provided or both be None")
    if cos_q is None and cos_k is not None:
        raise ValueError("cos_k/sin_k provided without cos_q/sin_q")
    H_KV = k.shape[2]
    oob_fake_cuda = _asym_has_invalid_live_cuda_ordinal(q, k, v, v0_resid, q_norm_w, k_norm_w, v_resid_lambda)
    v_logit_1d: torch.Tensor | None = None
    if v0_resid is not None and v_resid_lambda is not None:
        if isinstance(v_resid_lambda, torch.Tensor):
            if v_resid_lambda.device != v.device:
                raise ValueError(f"v_resid_lambda device {v_resid_lambda.device} != V device {v.device}")
            vl_src = v_resid_lambda.detach() if oob_fake_cuda else v_resid_lambda
            lf = vl_src if vl_src.dtype == torch.float64 else vl_src.float()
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

    cos_k_arg = None if (cos_k is cos_q) else cos_k
    sin_k_arg = None if (sin_k is sin_q) else sin_k
    if torch.compiler.is_compiling():
        if k is q:
            k = k.view_as(k)
        if v is q or v is k:
            v = v.view_as(v)
        if v0_resid is not None and (v0_resid is q or v0_resid is k or v0_resid is v):
            v0_resid = v0_resid.view_as(v0_resid)
        if k_norm_w is not None and k_norm_w is q_norm_w:
            k_norm_w = k_norm_w.view_as(k_norm_w)
        if sin_q is not None and sin_q is cos_q:
            sin_q = sin_q.view_as(sin_q)
        if cos_k_arg is not None and (cos_k_arg is cos_q or cos_k_arg is sin_q):
            cos_k_arg = cos_k_arg.view_as(cos_k_arg)
        if sin_k_arg is not None and (sin_k_arg is cos_q or sin_k_arg is sin_q or sin_k_arg is cos_k_arg):
            sin_k_arg = sin_k_arg.view_as(sin_k_arg)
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
        cos_k_arg,
        sin_k_arg,
        float(eps),
        int(n_prefix_tokens),
        bool(out_bhld),
    )


# =============================================================================
# 5. Drop-In Subclasses (`FusedAsymKVFlashAttention3D` & `FusedAsymKVHybridBlock`)
# =============================================================================


class _AsymAttrMissingType:
    """Picklable & deepcopy-identity-preserving missing-attribute sentinel."""

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_get_asym_attr_missing, ())

    def __deepcopy__(self, memo: Any) -> "_AsymAttrMissingType":
        return _ASYM_ATTR_MISSING


_ASYM_ATTR_MISSING = _AsymAttrMissingType()


def _get_asym_attr_missing() -> _AsymAttrMissingType:
    return _ASYM_ATTR_MISSING


def _rebind_s15_on_asym_mixer(
    asym: AsymKVFlashAttention3D,
    src_attn: FlashAttention3D | None = None,
) -> None:
    """Migrate or refresh `S15` bindings when converting/upgrading to `FusedAsymKVFlashAttention3D` (`#1615-B2-4a`)."""
    ref_mod = src_attn if src_attn is not None else asym
    was_s15 = bool(
        getattr(ref_mod, "_s15_generic_patched", False)
        or getattr(ref_mod, "_s15_asym_patched", False)
    )
    has_foreign_bound = any(
        k in asym.__dict__ and type(asym.__dict__[k]).__name__ == "_S15Bound"
        for k in ("_forward_from_qkv", "_forward_from_asym_qkv")
    )
    if not was_s15 and not has_foreign_bound:
        return

    from .fa3d_fused_fp8_sdpa import (
        DEFAULT_S15_HEADROOMS,
        S15_STATIC_KV_LS,
        S15_STATIC_TRAIN_LS,
        _S15Bound,
        _S15ClassMethodRef,
        _s15_retarget_saved_callable,
        patch_fa3d_fused_fp8_sdpa,
    )

    if src_attn is not None:
        saved_active = bool(getattr(src_attn, "s15_fp8_sdpa_active", True))
        saved_ls = getattr(src_attn, "_s15_static_ls", S15_STATIC_TRAIN_LS)
        saved_kv_ls = getattr(src_attn, "_s15_static_kv_ls", S15_STATIC_KV_LS)
        saved_delayed = bool(getattr(src_attn, "_s15_use_delayed_amax", True))
        saved_hr = tuple(getattr(src_attn, "_s15_headrooms", DEFAULT_S15_HEADROOMS))
        saved_ds_coef = float(getattr(src_attn, "_s15_ds_scale_coef", 0.25))
        prev_saved_attrs = (
            dict(src_attn._orig_s15_saved_attrs)
            if hasattr(src_attn, "_orig_s15_saved_attrs")
            else None
        )
        prev_had_ring = bool(getattr(src_attn, "_orig_s15_had_ring", False))
        prev_ring = getattr(src_attn, "_orig_s15_prev_ring", None)
        prev_ring_persistent = bool(getattr(src_attn, "_orig_s15_prev_ring_persistent", True))
        prev_had_ring_attr = bool(getattr(src_attn, "_orig_s15_had_ring_attr", False))
        prev_ring_attr = getattr(src_attn, "_orig_s15_prev_ring_attr", None)
        has_prev_use_fp8 = hasattr(src_attn, "_orig_s15_use_fp8_sdpa")
        prev_use_fp8 = bool(getattr(src_attn, "_orig_s15_use_fp8_sdpa", False))

        for mname, orig_key, bound_key, flag_key in (
            ("_forward_from_qkv", "_orig_s15_forward_from_qkv", "_s15_generic_bound", "_s15_generic_patched"),
            ("_forward_from_asym_qkv", "_orig_s15_forward_from_asym_qkv", "_s15_asym_bound", "_s15_asym_patched"),
            ("_replicate_for_data_parallel", "_orig_s15_replicate", "_s15_rep_bound", "_s15_rep_patched"),
            ("__reduce_ex__", "_orig_s15_reduce_ex", "_s15_red_bound", "_s15_red_patched"),
        ):
            if mname in asym.__dict__:
                cur_m = asym.__dict__[mname]
                if isinstance(cur_m, _S15Bound) and cur_m._owner_ref() is not asym:
                    retargeted = _s15_retarget_saved_callable(asym, mname, getattr(src_attn, orig_key, None))
                    if isinstance(retargeted, _S15ClassMethodRef):
                        delattr(asym, mname)
                    else:
                        setattr(asym, mname, retargeted)
            for k_del in (orig_key, bound_key, flag_key):
                if k_del in asym.__dict__:
                    delattr(asym, k_del)
        for meta_k in (
            "_orig_s15_saved_attrs",
            "_orig_s15_had_ring",
            "_orig_s15_prev_ring",
            "_orig_s15_prev_ring_persistent",
            "_orig_s15_had_ring_attr",
            "_orig_s15_prev_ring_attr",
            "_orig_s15_use_fp8_sdpa",
        ):
            if meta_k in asym.__dict__:
                delattr(asym, meta_k)

        if was_s15:
            patch_fa3d_fused_fp8_sdpa(
                asym,
                static_train_ls=saved_ls,
                static_kv_ls=saved_kv_ls,
                use_delayed_amax=saved_delayed,
                headrooms=saved_hr,
                ds_scale_coef=saved_ds_coef,
            )
            asym.s15_fp8_sdpa_active = saved_active  # type: ignore[attr-defined]
            if prev_saved_attrs is not None:
                asym._orig_s15_saved_attrs = prev_saved_attrs  # type: ignore[attr-defined]
            asym._orig_s15_had_ring = prev_had_ring  # type: ignore[attr-defined]
            asym._orig_s15_prev_ring = prev_ring  # type: ignore[attr-defined]
            asym._orig_s15_prev_ring_persistent = prev_ring_persistent  # type: ignore[attr-defined]
            asym._orig_s15_had_ring_attr = prev_had_ring_attr  # type: ignore[attr-defined]
            asym._orig_s15_prev_ring_attr = prev_ring_attr  # type: ignore[attr-defined]
            if has_prev_use_fp8:
                asym._orig_s15_use_fp8_sdpa = prev_use_fp8  # type: ignore[attr-defined]
                if not saved_active:
                    asym.use_fp8_sdpa = prev_use_fp8
    elif was_s15 and isinstance(asym, FusedAsymKVFlashAttention3D) and not getattr(asym, "_s15_asym_patched", False):
        saved_active = bool(getattr(asym, "s15_fp8_sdpa_active", True))
        patch_fa3d_fused_fp8_sdpa(
            asym,
            static_train_ls=getattr(asym, "_s15_static_ls", S15_STATIC_TRAIN_LS),
            static_kv_ls=getattr(asym, "_s15_static_kv_ls", S15_STATIC_KV_LS),
            use_delayed_amax=bool(getattr(asym, "_s15_use_delayed_amax", True)),
            headrooms=tuple(getattr(asym, "_s15_headrooms", DEFAULT_S15_HEADROOMS)),
            ds_scale_coef=float(getattr(asym, "_s15_ds_scale_coef", 0.25)),
        )
        asym.s15_fp8_sdpa_active = saved_active  # type: ignore[attr-defined]
        if not saved_active and hasattr(asym, "_orig_s15_use_fp8_sdpa"):
            asym.use_fp8_sdpa = bool(asym._orig_s15_use_fp8_sdpa)  # type: ignore[attr-defined]


def _asym_has_module_hooks(mod: nn.Module) -> bool:
    """Check both module-local AND `nn.modules.module._global_*` forward/backward hooks (`#1672-6c`)."""
    return bool(
        getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_forward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_forward_hooks", None)
        or getattr(nn.modules.module, "_global_backward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_backward_hooks", None)
    )


def _asym_has_custom_forward(mod: nn.Module, *allowed_cls: type) -> bool:
    if "forward" in mod.__dict__:
        return True
    cls_fwd = type(mod).forward
    for c in allowed_cls:
        if cls_fwd is c.forward:
            return False
    return True


class FusedAsymKVFlashAttention3D(AsymKVFlashAttention3D, FusedPrepFlashAttention3D):
    """Fused `AsymKVFlashAttention3D` with built-in `min_hw=24` guard, M2a prep, & `_sdpa_override`.

    MRO: `FusedAsymKVFlashAttention3D -> AsymKVFlashAttention3D -> FusedPrepFlashAttention3D -> FlashAttention3D`.
    - `isinstance(..., AsymKVFlashAttention3D)` is `True` (full compatibility with `AsymKV` tooling).
    - `isinstance(..., FusedPrepFlashAttention3D)` is `True` (automatic `patch_fa3d_cudnn_fp8` composition!).
    - Keeps `_skip_fused_shared_qkv = True` so unpatched `FusedRMSNormMXFP8HybridBlock` never bypasses
      `AsymKV` pooling; `FusedAsymKVHybridBlock` dispatches directly to dense vs fused AsymKV!
    """

    def _can_use_fused_wo_mxfp8(self, attn_bhld: torch.Tensor, M: int) -> bool:
        wo = self.wo
        if not isinstance(wo, FP8Linear) or wo.bias is not None or wo.fp8_cfg.recipe != "mxfp8":
            return False
        if _asym_has_module_hooks(wo) or _asym_has_custom_forward(wo, FP8Linear):
            return False
        if (self.head_dim % 32 != 0) or (self.d_attn % 32 != 0):
            return False
        return wo._can_use_fp8(attn_bhld, M)

    @classmethod
    def from_flash_attention_3d(
        cls,
        attn: FlashAttention3D,
        *,
        pool_mode: str = "avg",
    ) -> "FusedAsymKVFlashAttention3D":
        mod = super().from_flash_attention_3d(attn, pool_mode=pool_mode)
        assert isinstance(mod, cls)
        if mod is not attn:
            _rebind_s15_on_asym_mixer(mod, attn)
        return mod

    def _get_asym_kv_rope(
        self,
        thw: tuple[int, int, int],
        kv_hw_or_device: Any,
        device: torch.device | None = None,
        *,
        stride: int = 2,
        t_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Support both `(thw, kv_hw, device)` (`AsymKVFlashAttention3D`) and `(thw, device, stride=..., t_offset=...)` (`FlashAttention3D`)."""
        if isinstance(kv_hw_or_device, (torch.device, str)):
            dev = torch.device(kv_hw_or_device)
            if hasattr(FlashAttention3D, "_get_asym_kv_rope"):
                return FlashAttention3D._get_asym_kv_rope(
                    self, thw, dev, stride=stride, t_offset=t_offset
                )
            s = max(1, int(stride))
            kv_hw_fb = ((int(thw[1]) + s - 1) // s, (int(thw[2]) + s - 1) // s)
            return AsymKVFlashAttention3D._get_asym_kv_rope(self, thw, kv_hw_fb, dev)
        if device is None:
            raise TypeError("_get_asym_kv_rope(thw, kv_hw, device) requires `device`")
        return AsymKVFlashAttention3D._get_asym_kv_rope(self, thw, kv_hw_or_device, device)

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
        salience_map: torch.Tensor | None = None,
    ) -> Any:
        """Fused post-QKV path for asymmetric `L_q != L_kv`: prep -> SDPA -> zero-copy MXFP8 `wo`."""
        _ = salience_map
        L_kv = int(k.shape[1])
        v0_eff = v0_resid
        if v0_eff is not None:
            if (
                bool(getattr(self, "asym_kv_pool", False))
                and v0_eff.ndim == 4
                and L_kv != L_q
                and v0_eff.shape == (B, L_q, self.n_kv_heads, self.head_dim)
                and L_q == int(n_prefix_tokens) + int(thw[0]) * int(thw[1]) * int(thw[2])
                and hasattr(self, "_pool_asym_kv_tokens")
            ):
                v0_flat = v0_eff.reshape(B, L_q, self.n_kv_heads * self.head_dim)
                v0_p = self._pool_asym_kv_tokens(
                    v0_flat, B, thw, int(n_prefix_tokens), max(2, int(getattr(self, "asym_kv_stride", 2) or 2))
                )
                v0_eff = v0_p.view(B, v0_p.shape[1], self.n_kv_heads, self.head_dim)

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
        if use_triton and (self.use_3d_rope or self.use_qk_norm or v0_eff is not None or want_bhld):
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
                v0_resid=v0_eff,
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
            if k.ndim != 4 or v.ndim != 4 or k.shape != (B, L_kv, self.n_kv_heads, self.head_dim) or v.shape != k.shape:
                raise ValueError(
                    f"Expected k, v of shape {(B, L_kv, self.n_kv_heads, self.head_dim)}, "
                    f"got k={tuple(k.shape)}, v={tuple(v.shape)}"
                )
            if k.device != q.device or v.device != q.device:
                raise ValueError(f"q ({q.device}), k ({k.device}), v ({v.device}) must be on the same device")
            v0_exp = (
                _validate_and_expand_asym_v0(v0_eff, (B, L_kv, self.n_kv_heads, self.head_dim), v.device)
                if v0_eff is not None
                else None
            )
            if self.use_3d_rope:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, cos_q, sin_q, self.rms_norm_eps, use_triton, n_prefix_tokens)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, cos_k, sin_k, self.rms_norm_eps, use_triton, n_prefix_tokens)
            elif self.use_qk_norm:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)
            if v0_exp is not None:
                if v_resid_lambda is None:
                    v = (0.5 * v.float() + 0.5 * v0_exp.float()).to(v.dtype)
                else:
                    if isinstance(v_resid_lambda, torch.Tensor):
                        if v_resid_lambda.device != v.device:
                            raise ValueError(f"v_resid_lambda device {v_resid_lambda.device} != v device {v.device}")
                        lam = torch.sigmoid(v_resid_lambda.float())
                        if lam.ndim == 0:
                            lam = lam.view(1, 1, 1, 1)
                        elif lam.ndim == 1 and lam.shape[0] in (1, self.n_kv_heads):
                            lam = lam.view(1, 1, -1, 1)
                        else:
                            raise ValueError(
                                f"v_resid_lambda must be 0D or 1D of length 1/{self.n_kv_heads}, got {tuple(v_resid_lambda.shape)}"
                            )
                    else:
                        lam = torch.sigmoid(torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)).view(1, 1, 1, 1)
                    v = ((1.0 - lam) * v.float() + lam * v0_exp.float()).to(v.dtype)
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
        salience_map: torch.Tensor | None = None,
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

        topk_k = int(getattr(self, "asym_kv_topk_k", 0) or 0)
        if salience_map is not None and topk_k > 0 and hasattr(self, "build_asym_kv_topk"):
            if self._should_use_asym_kv(thw, is_causal=is_causal, attn_mask=None, external_kv=external_kv):
                assert thw is not None
                if C_in != self.d_in:
                    raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")
                T_s, H_s, W_s = int(thw[0]), int(thw[1]), int(thw[2])
                R_s = int(n_prefix_tokens)
                if L != R_s + T_s * H_s * W_s:
                    raise ValueError(f"L={L} does not match n_prefix_tokens={R_s} + grid_thw={thw}")
                if self.wk is None or self.wv is None:
                    raise ValueError("external_kv=(k, v) is required when has_kv_proj=False")
                s_topk = max(2, int(getattr(self, "asym_kv_stride", 2) or 2))
                H_k = (H_s + s_topk - 1) // s_topk
                W_k = (W_s + s_topk - 1) // s_topk
                k_eff = min(topk_k, H_s * W_s)
                L_kv_expected = R_s + H_s * W_s + (T_s - 1) * (H_k * W_k + k_eff)
                if attn_mask is None or attn_mask.shape[-1] == L_kv_expected:
                    x_kv_tk, kv_cos_sin, topk_idx = self.build_asym_kv_topk(
                        x_flat,
                        salience_map,
                        B,
                        (T_s, H_s, W_s),
                        R_s,
                        k_per_frame=topk_k,
                        stride=s_topk,
                        return_topk_idx=True,
                    )
                    eff_v0_tk = (
                        self.build_v0_asym_topk(
                            v0_resid,
                            topk_idx,
                            B,
                            (T_s, H_s, W_s),
                            R_s,
                            stride=s_topk,
                            mode=getattr(self, "asym_kv_v0_resid_mode", "parent_gather"),
                        )
                        if (v0_resid is not None and hasattr(self, "build_v0_asym_topk"))
                        else v0_resid
                    )
                    q_flat = self.wq(x_flat)
                    k_flat = self.wk(x_kv_tk)
                    v_flat = self.wv(x_kv_tk)
                    return self._forward_from_qkv(
                        q_flat,
                        k_flat,
                        v_flat,
                        B=B,
                        L=L,
                        thw=(T_s, H_s, W_s),
                        is_5d=is_5d,
                        is_causal=is_causal,
                        attn_mask=attn_mask,
                        n_prefix_tokens=R_s,
                        return_kv=return_kv,
                        v0_resid=eff_v0_tk,
                        v_resid_lambda=v_resid_lambda,
                        kv_cos_sin=kv_cos_sin,
                    )

        # 1. Built-in `#166` `min_hw` guard: delegate to full-res fused dense `FusedPrepFlashAttention3D`!
        if not self._should_use_asym_kv(thw, is_causal=is_causal, attn_mask=attn_mask, external_kv=external_kv):
            prep_kw: dict[str, Any] = {}
            if salience_map is not None and topk_k > 0 and _FUSED_PREP_FWD_ACCEPTS_SALIENCE:
                prep_kw["salience_map"] = salience_map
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
                **prep_kw,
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

        asym_kw: dict[str, Any] = {}
        if salience_map is not None:
            asym_kw["salience_map"] = salience_map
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
            **asym_kw,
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
        if (
            _asym_has_module_hooks(self.norm1)
            or _asym_has_custom_forward(self.norm1, RMSNorm)
            or _asym_has_module_hooks(mixer)
            or _asym_has_custom_forward(
                mixer,
                FusedAsymKVFlashAttention3D,
                AsymKVFlashAttention3D,
                FusedPrepFlashAttention3D,
                FlashAttention3D,
            )
        ):
            return False
        wq, wk, wv = mixer.wq, mixer.wk, mixer.wv
        if not (isinstance(wq, FP8Linear) and isinstance(wk, FP8Linear) and isinstance(wv, FP8Linear)):
            return False
        if wq.bias is not None or wk.bias is not None or wv.bias is not None:
            return False
        if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
            return False
        for w_lin in (wq, wk, wv):
            if _asym_has_module_hooks(w_lin) or _asym_has_custom_forward(w_lin, FP8Linear):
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
        if (
            _asym_has_module_hooks(self.norm1)
            or _asym_has_custom_forward(self.norm1, RMSNorm)
            or _asym_has_module_hooks(mixer)
            or _asym_has_custom_forward(
                mixer,
                FusedAsymKVFlashAttention3D,
                AsymKVFlashAttention3D,
                FusedPrepFlashAttention3D,
                FlashAttention3D,
            )
        ):
            return False
        wq, wk, wv = mixer.wq, mixer.wk, mixer.wv
        if not (isinstance(wq, FP8Linear) and isinstance(wk, FP8Linear) and isinstance(wv, FP8Linear)):
            return False
        if wq.bias is not None or wk.bias is not None or wv.bias is not None:
            return False
        if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
            return False
        for w_lin in (wq, wk, wv):
            if _asym_has_module_hooks(w_lin) or _asym_has_custom_forward(w_lin, FP8Linear):
                return False
        return wq._can_use_fp8(x, M_q) and wk._can_use_fp8(x, M_q) and wv._can_use_fp8(x, M_q)

    def _can_use_fused_norm2_w1(self, x: torch.Tensor, M: int) -> tuple[bool, bool]:
        """Override honoring global forward/backward hooks & custom `forward` (`#1672-6c`)."""
        if not getattr(self, "fp8_active", True) or not getattr(self, "_fuse_norm2", True):
            return False, False
        if not x.is_cuda or self.d_model > 8192 or (self.d_model % 32 != 0):
            return False, False
        if not isinstance(self.mlp, VOSMLP) or self.mlp.w3 is not None:
            return False, False
        if getattr(self.mlp, "_skip_fused_norm2_mxfp8", False):
            return False, False
        if (
            _asym_has_module_hooks(self.norm2)
            or _asym_has_custom_forward(self.norm2, RMSNorm)
            or _asym_has_module_hooks(self.mlp)
            or _asym_has_custom_forward(self.mlp, FusedReLU2MXFP8MLP, VOSMLP)
        ):
            return False, False
        w1 = self.mlp.w1
        w2 = self.mlp.w2
        if (
            not isinstance(w1, FP8Linear)
            or w1.fp8_cfg.recipe != "mxfp8"
            or _asym_has_module_hooks(w1)
            or _asym_has_custom_forward(w1, FP8Linear)
            or not w1._can_use_fp8(x, M)
        ):
            return False, False
        can_full_mlp = (
            isinstance(self.mlp, FusedReLU2MXFP8MLP)
            and getattr(self.mlp, "fp8_active", True)
            and isinstance(w2, FP8Linear)
            and w2.fp8_cfg.recipe == "mxfp8"
            and not _asym_has_module_hooks(w2)
            and not _asym_has_custom_forward(w2, FP8Linear)
            and w2._can_use_fp8(x, M)
        )
        return True, can_full_mlp

    def _apply_norm2_mlp_pair(
        self, x_res: torch.Tensor, mix_out: torch.Tensor, dp: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(x_sum, out_delta)` preserving `promote_types(x_res, mix_out)` mixed residual precision (`#1672-5a`, `#1839-3`)."""
        orig_shape = x_res.shape
        D = orig_shape[-1]
        M = x_res.numel() // D
        sum_dtype = torch.promote_types(x_res.dtype, mix_out.dtype)
        can_n2, can_full = (False, False) if sum_dtype == torch.float64 else self._can_use_fused_norm2_w1(x_res, M)
        if not can_n2:
            if _asym_has_module_hooks(self.norm2) or _asym_has_custom_forward(self.norm2, RMSNorm):
                x_sum = x_res + mix_out
                if x_sum.dtype != sum_dtype:
                    x_sum = x_sum.to(sum_dtype)
                h2 = self.norm2(x_sum)
            else:
                x_sum, h2 = self.norm2.add_norm(x_res, mix_out)
                if x_sum.dtype != sum_dtype:
                    x_sum = x_sum.to(sum_dtype)
            w1_mod = getattr(self.mlp, "w1", None)
            w1_dt = getattr(getattr(w1_mod, "weight", None), "dtype", h2.dtype)
            dev_t = "cuda" if h2.is_cuda else "cpu"
            if (
                not torch.is_autocast_enabled(dev_t)
                and h2.dtype != w1_dt
                and not (isinstance(w1_mod, FP8Linear) and w1_mod._can_use_fp8(h2, M))
            ):
                h2 = h2.to(dtype=w1_dt)
            return x_sum, _drop_path(self.mlp(h2), dp, self.training)

        req_x = bool(x_res.requires_grad)
        req_r = bool(mix_out.requires_grad)
        req_nw2 = bool(self.norm2.weight.requires_grad)
        req_w1 = bool(self.mlp.w1.weight.requires_grad)
        work_dt = sum_dtype
        x_in = x_res.to(dtype=work_dt) if x_res.dtype != work_dt else x_res
        r_in = mix_out.to(dtype=work_dt) if mix_out.dtype != work_dt else mix_out
        x_2d = _contig_16b(x_in.reshape(M, D))
        r_2d = _contig_16b(r_in.reshape(M, D))
        nw2 = _contig_16b(self.norm2.weight)
        w1c = _contig_16b(self.mlp.w1.weight)
        if torch.compiler.is_compiling() and r_2d is x_2d:
            r_2d = r_2d.view_as(r_2d)
        grad_en = bool(torch.is_grad_enabled() or _asym_in_reentrant_ckpt_fwd())

        if can_full:
            req_w2 = bool(self.mlp.w2.weight.requires_grad)
            w2c = _contig_16b(self.mlp.w2.weight)
            if torch.compiler.is_compiling() and w2c is w1c:
                w2c = w2c.view_as(w2c)
            with torch.amp.autocast("cuda", enabled=False):
                x_sum_2d, mlp_out_2d = _FusedAddRMSNormReLU2MLPMXFP8Fn.apply(
                    x_2d,
                    r_2d,
                    nw2,
                    w1c,
                    w2c,
                    float(self.norm2.eps),
                    bool(grad_en and req_x),
                    bool(grad_en and req_r),
                    bool(grad_en and req_nw2),
                    bool(grad_en and req_w1),
                    bool(grad_en and req_w2),
                )
            x_sum = x_sum_2d.view(orig_shape)
            mlp_out = mlp_out_2d.view(orig_shape)
            return x_sum, _drop_path(mlp_out, dp, self.training)

        with torch.amp.autocast("cuda", enabled=False):
            x_sum_2d, h_pre_2d = _FusedAddRMSNormLinearMXFP8Fn.apply(
                x_2d,
                r_2d,
                nw2,
                w1c,
                float(self.norm2.eps),
                bool(grad_en and req_x),
                bool(grad_en and req_r),
                bool(grad_en and req_nw2),
                bool(grad_en and req_w1),
            )
        x_sum = x_sum_2d.view(orig_shape)
        h_pre = h_pre_2d.view(*orig_shape[:-1], w1c.shape[0])
        mlp_out = self.mlp.w2(_relu2(h_pre))
        return x_sum, _drop_path(mlp_out, dp, self.training)

    def _apply_norm2_mlp(self, x_base: torch.Tensor, mix_delta: torch.Tensor, dp: float) -> torch.Tensor:
        out_base, out_delta = self._apply_norm2_mlp_pair(x_base, mix_delta, dp)
        return out_base + out_delta

    def _run_norm2_mlp_pair(self, x_res: torch.Tensor, mix_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._apply_norm2_mlp_pair(x_res, mix_out, self.drop_path)

    def _run_norm2_mlp(self, x_res: torch.Tensor, mix_out: torch.Tensor) -> torch.Tensor:
        out_base, out_delta = self._run_norm2_mlp_pair(x_res, mix_out)
        return out_base + out_delta

    def _run_asym_fa3d_mixer(
        self,
        x_flat: torch.Tensor,       # [B, L_q, C]
        *,
        thw: tuple[int, int, int],
        is_5d: bool,
        n_prefix_tokens: int,
        attn_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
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
                if salience_map is not None:
                    fa_kw["salience_map"] = salience_map
                fa_res = mixer(h_in, return_kv=return_kv, **fa_kw)
            return fa_res if return_kv else (fa_res, None)

        if salience_map is not None and int(getattr(mixer, "asym_kv_topk_k", 0) or 0) > 0 and hasattr(mixer, "build_asym_kv_topk"):
            h_flat = self.norm1(x_flat)
            h_in = h_flat.view(B, T, H_sp, W_sp, -1) if is_5d else h_flat
            fa_kw_s: dict[str, Any] = {} if is_5d else {"grid_thw": (T, H_sp, W_sp), "n_prefix_tokens": R}
            if attn_mask is not None:
                fa_kw_s["attn_mask"] = attn_mask
            if use_vr:
                fa_kw_s["v0_resid"] = v_in
                fa_kw_s["v_resid_lambda"] = v_lam
            fa_res = mixer(h_in, return_kv=return_kv, salience_map=salience_map, **fa_kw_s)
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
            if salience_map is not None:
                fa_kw["salience_map"] = salience_map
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
        if self.kind != "A" or not isinstance(self.mixer, FusedAsymKVFlashAttention3D):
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
            salience_map=salience_map,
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
        if self.kind != "A" or not isinstance(self.mixer, FusedAsymKVFlashAttention3D):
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
            flat_kw: dict[str, Any] = {}
            if occ_logit is not None:
                flat_kw["occ_logit"] = occ_logit
            if salience_map is not None:
                flat_kw["salience_map"] = salience_map
            flat_res = self.forward_flat_registers(
                x_cat,
                grid_thw=(T, H_sp, W_sp),
                n_prefix_tokens=R,
                prompt_mask=prompt_mask,
                v0_resid=v0_resid,
                return_kv=return_kv,
                **flat_kw,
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
            salience_map=salience_map,
            return_kv=return_kv,
        )
        mix_out = _drop_path(mix_raw, self.drop_path, self.training)
        out = self._run_norm2_mlp(x, mix_out)
        return (out, kv_out) if return_kv else out

    def forward_flat_registers_pending(
        self,
        x_cat: torch.Tensor,
        pending_res: torch.Tensor | None = None,
        *,
        grid_thw: tuple[int, int, int],
        n_prefix_tokens: int,
        prompt_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
        defer_output_residual: bool = False,
        return_x_in_sum: bool = False,
    ) -> Any:
        if self.kind != "A" or not isinstance(self.mixer, FusedAsymKVFlashAttention3D):
            return super().forward_flat_registers_pending(
                x_cat,
                pending_res,
                grid_thw=grid_thw,
                n_prefix_tokens=n_prefix_tokens,
                prompt_mask=prompt_mask,
                v0_resid=v0_resid,
                occ_logit=occ_logit,
                salience_map=salience_map,
                return_kv=return_kv,
                defer_output_residual=defer_output_residual,
                return_x_in_sum=return_x_in_sum,
            )

        x_sum = (x_cat + pending_res) if pending_res is not None else x_cat
        mix_cat_raw, kv_out = self._run_asym_fa3d_mixer(
            x_sum,
            thw=grid_thw,
            is_5d=False,
            n_prefix_tokens=n_prefix_tokens,
            attn_mask=None,
            v0_resid=v0_resid,
            salience_map=salience_map,
            return_kv=return_kv,
        )
        mix_cat = _drop_path(mix_cat_raw, self.drop_path, self.training)
        out_base, out_delta = self._run_norm2_mlp_pair(x_sum, mix_cat)
        out_val: Any = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
        if return_x_in_sum:
            return (out_val, kv_out, x_sum) if return_kv else (out_val, x_sum)
        return (out_val, kv_out) if return_kv else out_val

    def forward_5d_pending(
        self,
        x: torch.Tensor,
        pending_res: torch.Tensor | None = None,
        *,
        prompt_mask: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        registers: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        vis_gate: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
        defer_output_residual: bool = False,
        return_x_in_sum: bool = False,
    ) -> Any:
        if self.kind != "A" or not isinstance(self.mixer, FusedAsymKVFlashAttention3D):
            return super().forward_5d_pending(
                x,
                pending_res,
                prompt_mask=prompt_mask,
                conditioning=conditioning,
                registers=registers,
                v0_resid=v0_resid,
                vis_gate=vis_gate,
                occ_logit=occ_logit,
                salience_map=salience_map,
                return_kv=return_kv,
                defer_output_residual=defer_output_residual,
                return_x_in_sum=return_x_in_sum,
            )

        if registers is not None:
            B, T, H_sp, W_sp, C = x.shape
            R = registers.shape[1]
            x_sp = (x + pending_res) if pending_res is not None else x
            cat_dt = torch.promote_types(registers.dtype, x_sp.dtype)
            reg_in = registers.to(cat_dt) if registers.dtype != cat_dt else registers
            sp_in = x_sp.to(cat_dt) if x_sp.dtype != cat_dt else x_sp
            x_cat = torch.cat([reg_in, sp_in.reshape(B, T * H_sp * W_sp, C)], dim=1)
            res_cat = self.forward_flat_registers_pending(
                x_cat,
                None,
                grid_thw=(T, H_sp, W_sp),
                n_prefix_tokens=R,
                prompt_mask=prompt_mask,
                v0_resid=v0_resid,
                occ_logit=occ_logit,
                salience_map=salience_map,
                return_kv=return_kv,
                defer_output_residual=defer_output_residual,
                return_x_in_sum=return_x_in_sum,
            )
            if return_x_in_sum:
                if return_kv:
                    out_cat, kv_out, x_in_s = res_cat
                else:
                    out_cat, x_in_s = res_cat
                    kv_out = None
            else:
                if return_kv:
                    out_cat, kv_out = res_cat
                else:
                    out_cat = res_cat
                    kv_out = None
                x_in_s = None
            if defer_output_residual:
                out_base, out_delta = out_cat
                x_out: Any = (out_base[:, R:].view(B, T, H_sp, W_sp, C), out_delta[:, R:].view(B, T, H_sp, W_sp, C))
                reg_out = out_base[:, :R] + out_delta[:, :R]
            else:
                x_out = out_cat[:, R:].view(B, T, H_sp, W_sp, C)
                reg_out = out_cat[:, :R]
            if return_x_in_sum:
                x_in_5d = x_in_s[:, R:].view(B, T, H_sp, W_sp, C) if x_in_s is not None else x_sp
                return (x_out, reg_out, kv_out, x_in_5d) if return_kv else (x_out, reg_out, x_in_5d)
            return (x_out, reg_out, kv_out) if return_kv else (x_out, reg_out)

        B, T, H_sp, W_sp, C = x.shape
        x_sum = (x + pending_res) if pending_res is not None else x
        x_flat = x_sum.reshape(B, T * H_sp * W_sp, C)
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
            salience_map=salience_map,
            return_kv=return_kv,
        )
        mix_out = _drop_path(mix_raw, self.drop_path, self.training)
        out_base, out_delta = self._run_norm2_mlp_pair(x_sum, mix_out)
        out_val: Any = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
        if return_x_in_sum:
            return (out_val, kv_out, x_sum) if return_kv else (out_val, x_sum)
        return (out_val, kv_out) if return_kv else out_val


# =============================================================================
# 6. Public Patcher / Unpatcher
# =============================================================================


def _unwrap_asym_root_module(model: nn.Module) -> nn.Module:
    """Unwrap `OptimizedModule` (`_orig_mod`) and `DDP`/`DataParallel` without skipping user `.module` children (`[P2-2]`)."""
    raw: Any = model
    while True:
        if hasattr(raw, "_orig_mod") and isinstance(raw._orig_mod, nn.Module):
            raw = raw._orig_mod
        elif isinstance(raw, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
            raw = raw.module
        elif not isinstance(raw, nn.Module) and hasattr(raw, "module") and isinstance(raw.module, nn.Module):
            raw = raw.module
        else:
            break
    return raw


def _asym_walk_modules(root: nn.Module) -> list[nn.Module]:
    """`id()`-visited DFS over `nn.Module._modules` so unhashable `nn.Module` (`__hash__ = None`) never raises (`#1712-6`)."""
    out: list[nn.Module] = []
    visited: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        m = stack.pop()
        mid = id(m)
        if mid in visited:
            continue
        visited.add(mid)
        out.append(m)
        children = list(getattr(m, "_modules", {}).values())
        for ch in reversed(children):
            if isinstance(ch, nn.Module):
                stack.append(ch)
    return out


_ASYM_MIXER_MANAGED_ATTRS: tuple[str, ...] = (
    "_asymkv_min_hw",
    "_prefer_bhld_prep",
    "_skip_fused_shared_qkv",
)

_ASYM_BLK_MANAGED_ATTRS: tuple[str, ...] = (
    "_fp8_active",
    "_fuse_norm2",
)

_ASYM_CONV_PLAIN_ATTRS: tuple[str, ...] = (
    "pool_mode",
    "_asym_rope_tables",
    "asym_kv_stride",
)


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
    `patch_fa3d_cudnn_fp8`, `patch_fa3d_fused_fp8_sdpa`, `patch_vos_mlp_fused_relu2`, and `patch_trunk_cudagraph`!
    """
    raw = _unwrap_asym_root_module(model)

    eff_min_hw = max(2, int(min_hw))
    pm_norm = str(pool_mode).strip().lower()
    if pm_norm not in ("avg", "dwconv"):
        raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected 'avg' or 'dwconv'")
    mixers_patched = 0
    blocks_patched = 0
    converted_plain = 0

    if convert_plain_fa3d:
        seen_conv: set[int] = set()
        for mod in _asym_walk_modules(raw):
            child_orig = mod
            while hasattr(child_orig, "_orig_mod") and isinstance(child_orig._orig_mod, nn.Module):
                child_orig = child_orig._orig_mod
            cid = id(child_orig)
            if cid in seen_conv:
                continue
            seen_conv.add(cid)
            if (
                type(child_orig) in (FlashAttention3D, FusedPrepFlashAttention3D)
                and "forward" not in child_orig.__dict__
            ):
                if not hasattr(child_orig, "_orig_asym_fa3d_saved_attrs"):
                    child_orig._orig_asym_fa3d_saved_attrs = {  # type: ignore[attr-defined]
                        a: (child_orig.__dict__[a] if a in child_orig.__dict__ else _ASYM_ATTR_MISSING)
                        for a in _ASYM_MIXER_MANAGED_ATTRS
                    }
                child_orig._orig_converted_plain_fa3d_cls = child_orig.__class__  # type: ignore[attr-defined]
                child_orig._orig_converted_plain_fa3d_attrs = {  # type: ignore[attr-defined]
                    a: (child_orig.__dict__[a] if a in child_orig.__dict__ else _ASYM_ATTR_MISSING)
                    for a in _ASYM_CONV_PLAIN_ATTRS
                }
                child_orig._orig_converted_plain_fa3d_had_dw = "dw_pool" in child_orig._modules  # type: ignore[attr-defined]
                child_orig._orig_converted_plain_fa3d_dw = child_orig._modules.get("dw_pool", None)  # type: ignore[attr-defined]
                child_orig.__class__ = AsymKVFlashAttention3D
                child_orig._init_asym_kv(pool_mode=pm_norm)
                if getattr(child_orig, "dw_pool", None) is not None:
                    child_orig.dw_pool.train(child_orig.training)
                converted_plain += 1

    seen_mixers: set[int] = set()
    for mod in _asym_walk_modules(raw):
        orig = mod
        while hasattr(orig, "_orig_mod") and isinstance(orig._orig_mod, nn.Module):
            orig = orig._orig_mod
        oid = id(orig)
        if oid in seen_mixers:
            continue
        seen_mixers.add(oid)
        if isinstance(orig, AsymKVFlashAttention3D):
            if "forward" in orig.__dict__:
                continue
            if not isinstance(orig, FusedAsymKVFlashAttention3D) and type(orig) is not AsymKVFlashAttention3D:
                continue
            if not hasattr(orig, "_orig_asym_fa3d_saved_attrs"):
                orig._orig_asym_fa3d_saved_attrs = {  # type: ignore[attr-defined]
                    a: (orig.__dict__[a] if a in orig.__dict__ else _ASYM_ATTR_MISSING)
                    for a in _ASYM_MIXER_MANAGED_ATTRS
                }
            if (
                convert_plain_fa3d
                and hasattr(orig, "_orig_converted_plain_fa3d_cls")
                and getattr(orig, "pool_mode", None) != pm_norm
            ):
                orig._modules.pop("dw_pool", None)
                orig._init_asym_kv(pool_mode=pm_norm)
                if getattr(orig, "dw_pool", None) is not None:
                    orig.dw_pool.train(orig.training)
            if not isinstance(orig, FusedAsymKVFlashAttention3D):
                orig._orig_asym_fa3d_cls = orig.__class__  # type: ignore[attr-defined]
                orig.__class__ = FusedAsymKVFlashAttention3D
            orig._asymkv_min_hw = eff_min_hw  # type: ignore[attr-defined]
            orig._prefer_bhld_prep = bool(prefer_bhld)  # type: ignore[attr-defined]
            orig._skip_fused_shared_qkv = True  # type: ignore[attr-defined]
            _rebind_s15_on_asym_mixer(orig, None)
            mixers_patched += 1

    seen_blocks: set[int] = set()
    for mod in _asym_walk_modules(raw):
        orig = mod
        while hasattr(orig, "_orig_mod") and isinstance(orig._orig_mod, nn.Module):
            orig = orig._orig_mod
        oid = id(orig)
        if oid in seen_blocks:
            continue
        seen_blocks.add(oid)
        if isinstance(orig, VOSHybridBlock) and isinstance(getattr(orig, "mixer", None), FusedAsymKVFlashAttention3D):
            if any(
                fn_k in orig.__dict__
                for fn_k in (
                    "forward",
                    "forward_flat_registers",
                    "forward_flat_registers_pending",
                    "forward_5d_pending",
                )
            ):
                continue
            if (
                not isinstance(orig, FusedAsymKVHybridBlock)
                and type(orig) not in (VOSHybridBlock, FusedRMSNormMXFP8HybridBlock)
            ):
                continue
            if not hasattr(orig, "_orig_asym_blk_saved_attrs"):
                orig._orig_asym_blk_saved_attrs = {  # type: ignore[attr-defined]
                    a: (orig.__dict__[a] if a in orig.__dict__ else _ASYM_ATTR_MISSING)
                    for a in _ASYM_BLK_MANAGED_ATTRS
                }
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
    raw = _unwrap_asym_root_module(model)

    blocks_restored = 0
    mixers_restored = 0
    seen: set[int] = set()
    for mod in _asym_walk_modules(raw):
        orig = mod
        while hasattr(orig, "_orig_mod") and isinstance(orig._orig_mod, nn.Module):
            orig = orig._orig_mod
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        is_fused_blk = isinstance(orig, FusedAsymKVHybridBlock) and (
            hasattr(orig, "_orig_asym_hybrid_blk_cls") or hasattr(orig, "_orig_asym_blk_saved_attrs")
        )
        is_orphaned_blk = (
            isinstance(orig, VOSHybridBlock)
            and not isinstance(orig, FusedAsymKVHybridBlock)
            and type(orig) in (VOSHybridBlock, FusedRMSNormMXFP8HybridBlock)
            and (hasattr(orig, "_orig_asym_hybrid_blk_cls") or hasattr(orig, "_orig_asym_blk_saved_attrs"))
        )
        is_fused_asym = isinstance(orig, FusedAsymKVFlashAttention3D) and (
            hasattr(orig, "_orig_asym_fa3d_cls") or hasattr(orig, "_orig_asym_fa3d_saved_attrs")
        )
        is_orphaned_asym = (
            isinstance(orig, FlashAttention3D)
            and not isinstance(orig, FusedAsymKVFlashAttention3D)
            and type(orig) in (FlashAttention3D, FusedPrepFlashAttention3D)
            and (
                hasattr(orig, "_orig_converted_plain_fa3d_cls")
                or hasattr(orig, "_orig_asym_fa3d_cls")
                or hasattr(orig, "_orig_asym_fa3d_saved_attrs")
            )
        )
        if is_fused_blk or is_orphaned_blk:
            # #1672-6d: Preflight ownership — if we upgraded `orig.__class__` (`_orig_asym_hybrid_blk_cls` set)
            # AND a foreign subclass now sits on top (`type(orig) is not FusedAsymKVHybridBlock`), do NOT strip
            # `_orig_asym_*` or managed attrs until the foreign subclass is unpatched first!
            if is_fused_blk and hasattr(orig, "_orig_asym_hybrid_blk_cls") and type(orig) is not FusedAsymKVHybridBlock:
                continue
            if hasattr(orig, "_orig_asym_hybrid_blk_cls"):
                if is_fused_blk:
                    orig.__class__ = orig._orig_asym_hybrid_blk_cls  # type: ignore[attr-defined]
                delattr(orig, "_orig_asym_hybrid_blk_cls")
            saved_blk = getattr(orig, "_orig_asym_blk_saved_attrs", None)
            if isinstance(saved_blk, dict):
                for a in _ASYM_BLK_MANAGED_ATTRS:
                    prev_v = saved_blk.get(a, _ASYM_ATTR_MISSING)
                    if prev_v is _ASYM_ATTR_MISSING:
                        if a in orig.__dict__:
                            delattr(orig, a)
                    else:
                        setattr(orig, a, prev_v)
                delattr(orig, "_orig_asym_blk_saved_attrs")
            blocks_restored += 1
        elif is_fused_asym or is_orphaned_asym:
            # #1672-6d: Preflight ownership when a foreign subclass was stacked AFTER `patch_asymkv_fused_mxfp8`!
            if is_fused_asym and hasattr(orig, "_orig_asym_fa3d_cls") and type(orig) is not FusedAsymKVFlashAttention3D:
                continue
            will_drop_fused_asym = is_orphaned_asym or (
                hasattr(orig, "_orig_asym_fa3d_cls")
                and type(orig) is FusedAsymKVFlashAttention3D
                and not issubclass(orig._orig_asym_fa3d_cls, FusedAsymKVFlashAttention3D)  # type: ignore[attr-defined]
            )
            asym_b_cur = getattr(orig, "_s15_asym_bound", None)
            if will_drop_fused_asym and (
                getattr(orig, "_s15_asym_patched", False) or asym_b_cur is not None
            ):
                from .fa3d_fused_fp8_sdpa import _S15ClassMethodRef, _s15_restore_method

                saved_asym_fn = getattr(
                    orig, "_orig_s15_forward_from_asym_qkv", _S15ClassMethodRef(orig, "_forward_from_asym_qkv")
                )
                owns_asym_slot = orig.__dict__.get("_forward_from_asym_qkv") is asym_b_cur
                _s15_restore_method(orig, "_forward_from_asym_qkv", saved_asym_fn, asym_b_cur)
                if owns_asym_slot or asym_b_cur is None:
                    for k_del in ("_orig_s15_forward_from_asym_qkv", "_s15_asym_bound", "_s15_asym_patched"):
                        if k_del in orig.__dict__:
                            delattr(orig, k_del)
                else:
                    orig._s15_asym_patched = False  # type: ignore[attr-defined]
            if hasattr(orig, "_orig_asym_fa3d_cls"):
                if is_fused_asym:
                    orig.__class__ = orig._orig_asym_fa3d_cls  # type: ignore[attr-defined]
                delattr(orig, "_orig_asym_fa3d_cls")
            conv_prev_cls = getattr(orig, "_orig_converted_plain_fa3d_cls", None)
            if conv_prev_cls is not None:
                if getattr(orig, "_orig_converted_plain_fa3d_had_dw", False):
                    orig._modules["dw_pool"] = getattr(orig, "_orig_converted_plain_fa3d_dw", None)
                else:
                    orig._modules.pop("dw_pool", None)
                saved_conv = getattr(orig, "_orig_converted_plain_fa3d_attrs", None)
                if isinstance(saved_conv, dict):
                    for a_c in _ASYM_CONV_PLAIN_ATTRS:
                        prev_c = saved_conv.get(a_c, _ASYM_ATTR_MISSING)
                        if prev_c is _ASYM_ATTR_MISSING:
                            if a_c in orig.__dict__:
                                delattr(orig, a_c)
                        else:
                            setattr(orig, a_c, prev_c)
                if not is_orphaned_asym:
                    orig.__class__ = conv_prev_cls
                for k_conv_del in (
                    "_orig_converted_plain_fa3d_cls",
                    "_orig_converted_plain_fa3d_attrs",
                    "_orig_converted_plain_fa3d_had_dw",
                    "_orig_converted_plain_fa3d_dw",
                ):
                    if k_conv_del in orig.__dict__:
                        delattr(orig, k_conv_del)
            saved_m = getattr(orig, "_orig_asym_fa3d_saved_attrs", None)
            if isinstance(saved_m, dict):
                for a in _ASYM_MIXER_MANAGED_ATTRS:
                    prev_v = saved_m.get(a, _ASYM_ATTR_MISSING)
                    if (
                        is_orphaned_asym
                        and a == "_prefer_bhld_prep"
                        and type(orig) is FlashAttention3D
                        and conv_prev_cls is FusedPrepFlashAttention3D
                    ):
                        prev_v = _ASYM_ATTR_MISSING
                    if prev_v is _ASYM_ATTR_MISSING:
                        if a in orig.__dict__:
                            delattr(orig, a)
                    else:
                        setattr(orig, a, prev_v)
                delattr(orig, "_orig_asym_fa3d_saved_attrs")
            if type(orig) is FusedPrepFlashAttention3D and getattr(orig, "_fa3d_fused_prep_disarmed", False):
                from .fa3d_fused_prep import unpatch_fa3d_fused_prep

                unpatch_fa3d_fused_prep(orig)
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
