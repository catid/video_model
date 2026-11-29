"""Llama-style Causal LM architecture, B300 Triton kernels, and 2D-matrix parameter partitioning.

Default 530M benchmark configuration (docs/env_and_benchmark.md):
  d_model=1536, n_layers=16, n_heads=12 (d_head=128), d_ff=4096 (SwiGLU),
  Pre-RMSNorm, RoPE, native cuDNN/Flash SDPA, no linear biases, tied embeddings (vocab=50304).
  Produces 112 hidden 2D weight matrices (7 per layer x 16 layers = 453.0M params,
  85.4% of 530.3M total), dividing evenly into 2 layers (14 matrices) per GPU on 8 GPUs.

B300 (sm_103) optimizations preserved transparently with exact PyTorch fallbacks:
  - Fused Triton RMSNorm & Fused Residual-Add + RMSNorm (~4.8x faster than F.rms_norm on B300).
  - Fused Triton Q+K RoPE (and Fused QK-Norm + QK-RoPE when `qk_norm=True`) in contiguous
    (B, T, H, D) layout, eliminating post-SDPA `.transpose(1, 2).contiguous()` copies.
  - Fused Triton SwiGLU (~7.0 TB/s on B300 HBM3e).
  - Fused / Chunked In-Place Triton Linear Cross-Entropy (~7.1 TB/s on B300, cutting head
    VRAM by 4x-11x and eliminating FP32 logit materialization).
  - Exact preservation of all 7 `nn.Linear` modules (`wq, wk, wv, wo, w1, w3, w2`) and
    `MatrixParamSpec.module` for Shampoo, OKLS, Muon, and K-FAC hooks.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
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

MATRIX_ROLE_ORDER = ("wq", "wk", "wv", "wo", "w1", "w3", "w2")
MATRIX_ROLE_ORDER_RELU2 = ("wq", "wk", "wv", "wo", "w1", "w2")
MATRIX_ROLE_ORDER_BY_MLP: dict[str, tuple[str, ...]] = {
    "swiglu": MATRIX_ROLE_ORDER,
    "relu2": MATRIX_ROLE_ORDER_RELU2,
}

# Switch from full in-place FusedLinearCE to chunked mode when [N, V] logits exceed 8 GiB
_AUTO_CHUNK_LOGITS_BYTES = 8 * (1024**3)
_DEFAULT_CHUNK_SIZE = 16384


# =============================================================================
# B300-Optimized Triton Kernels (Registered via torch.library.custom_op)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / D
        rstd = tl.math.rsqrt(ms + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(y_ptr + row * D + cols, x * rstd * w, mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        N,
        D: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        start_row = pid * ROWS_PER_PROG
        end_row = tl.minimum(start_row + ROWS_PER_PROG, N)
        for row in range(start_row, end_row):
            off = row * D + cols
            x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            xhat = x * rstd
            dw_acc += dy * xhat
            wdy = dy * w
            c = tl.sum(wdy * xhat, axis=0) / D
            tl.store(dx_ptr + off, (wdy - xhat * c) * rstd, mask=mask)
        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)

    @triton.jit
    def _add_rmsnorm_fwd_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        sum_ptr,
        y_ptr,
        rstd_ptr,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        off = row * D + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
        s = x + r
        tl.store(sum_ptr + off, s, mask=mask)
        # Re-read/round through target dtype semantics via s directly (matches BF16 add+norm closely)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(s * s, axis=0) / D
        rstd = tl.math.rsqrt(ms + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(y_ptr + off, s * rstd * w, mask=mask)

    @triton.jit
    def _add_rmsnorm_bwd_kernel(
        sum_ptr,
        w_ptr,
        dsum_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        N,
        D: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        start_row = pid * ROWS_PER_PROG
        end_row = tl.minimum(start_row + ROWS_PER_PROG, N)
        for row in range(start_row, end_row):
            off = row * D + cols
            s = tl.load(sum_ptr + off, mask=mask, other=0.0).to(tl.float32)
            ds = tl.load(dsum_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            xhat = s * rstd
            dw_acc += dy * xhat
            wdy = dy * w
            c = tl.sum(wdy * xhat, axis=0) / D
            dx_norm = (wdy - xhat * c) * rstd
            tl.store(dx_ptr + off, ds + dx_norm, mask=mask)
        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)

    @triton.jit
    def _fused_qk_rope_kernel(
        q_in_ptr,
        k_in_ptr,
        q_out_ptr,
        k_out_ptr,
        cos_ptr,
        sin_ptr,
        T,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        SIGN: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        is_k = tl.program_id(1)
        t = bt % T
        in_ptr = tl.where(is_k == 0, q_in_ptr, k_in_ptr)
        out_ptr = tl.where(is_k == 0, q_out_ptr, k_out_ptr)
        H_cur = tl.where(is_k == 0, H_Q, H_KV)

        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        cos = tl.load(cos_ptr + t * HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + t * HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32) * SIGN

        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_cur
        mask = h_mask[:, None] & d_mask[None, :]
        row_base = bt * (H_cur * 2 * HALF_D) + h_offs[:, None] * (2 * HALF_D)
        x1 = tl.load(in_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        y1 = x1 * cos[None, :] - x2 * sin[None, :]
        y2 = x1 * sin[None, :] + x2 * cos[None, :]
        tl.store(out_ptr + row_base + d_offs[None, :], y1, mask=mask)
        tl.store(out_ptr + row_base + HALF_D + d_offs[None, :], y2, mask=mask)

    @triton.jit
    def _fused_qk_norm_rope_fwd_kernel(
        q_in_ptr,
        k_in_ptr,
        qw_ptr,
        kw_ptr,
        q_out_ptr,
        k_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        cos_ptr,
        sin_ptr,
        T,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        is_k = tl.program_id(1)
        t = bt % T
        in_ptr = tl.where(is_k == 0, q_in_ptr, k_in_ptr)
        w_ptr = tl.where(is_k == 0, qw_ptr, kw_ptr)
        out_ptr = tl.where(is_k == 0, q_out_ptr, k_out_ptr)
        rstd_ptr = tl.where(is_k == 0, q_rstd_ptr, k_rstd_ptr)
        H_cur = tl.where(is_k == 0, H_Q, H_KV)

        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        cos = tl.load(cos_ptr + t * HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + t * HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_cur
        mask = h_mask[:, None] & d_mask[None, :]
        row_base = bt * (H_cur * 2 * HALF_D) + h_offs[:, None] * (2 * HALF_D)
        x1 = tl.load(in_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(
            tl.float32
        )

        # Per-head RMSNorm across full D = 2 * HALF_D
        ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
        rstd = tl.math.rsqrt(ms + eps)
        tl.store(rstd_ptr + bt * H_cur + h_offs, rstd, mask=h_mask)

        u1 = x1 * rstd[:, None] * w1[None, :]
        u2 = x2 * rstd[:, None] * w2[None, :]
        y1 = u1 * cos[None, :] - u2 * sin[None, :]
        y2 = u1 * sin[None, :] + u2 * cos[None, :]
        tl.store(out_ptr + row_base + d_offs[None, :], y1, mask=mask)
        tl.store(out_ptr + row_base + HALF_D + d_offs[None, :], y2, mask=mask)

    @triton.jit
    def _fused_qk_norm_rope_bwd_kernel(
        q_in_ptr,
        k_in_ptr,
        qw_ptr,
        kw_ptr,
        dq_out_ptr,
        dk_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        cos_ptr,
        sin_ptr,
        dq_in_ptr,
        dk_in_ptr,
        dqw_part_ptr,
        dkw_part_ptr,
        BT,
        T,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        is_k = tl.program_id(1)
        in_ptr = tl.where(is_k == 0, q_in_ptr, k_in_ptr)
        w_ptr = tl.where(is_k == 0, qw_ptr, kw_ptr)
        dout_ptr = tl.where(is_k == 0, dq_out_ptr, dk_out_ptr)
        rstd_ptr = tl.where(is_k == 0, q_rstd_ptr, k_rstd_ptr)
        din_ptr = tl.where(is_k == 0, dq_in_ptr, dk_in_ptr)
        dw_part_ptr = tl.where(is_k == 0, dqw_part_ptr, dkw_part_ptr)
        H_cur = tl.where(is_k == 0, H_Q, H_KV)

        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_cur
        mask = h_mask[:, None] & d_mask[None, :]

        w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
        dw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        start_bt = pid * ROWS_PER_PROG
        end_bt = tl.minimum(start_bt + ROWS_PER_PROG, BT)
        for bt in range(start_bt, end_bt):
            t = bt % T
            cos = tl.load(cos_ptr + t * HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + t * HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + bt * H_cur + h_offs, mask=h_mask, other=0.0)
            row_base = bt * (H_cur * 2 * HALF_D) + h_offs[:, None] * (2 * HALF_D)

            x1 = tl.load(in_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(in_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            dy1 = tl.load(dout_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            dy2 = tl.load(dout_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(
                tl.float32
            )

            # Inverse RoPE rotation
            du1 = dy1 * cos[None, :] + dy2 * sin[None, :]
            du2 = -dy1 * sin[None, :] + dy2 * cos[None, :]

            # RMSNorm backward per head
            xh1 = x1 * rstd[:, None]
            xh2 = x2 * rstd[:, None]
            dw1_acc += tl.sum(tl.where(mask, du1 * xh1, 0.0), axis=0)
            dw2_acc += tl.sum(tl.where(mask, du2 * xh2, 0.0), axis=0)

            wdu1 = du1 * w1[None, :]
            wdu2 = du2 * w2[None, :]
            c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
            dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
            dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
            tl.store(din_ptr + row_base + d_offs[None, :], dx1, mask=mask)
            tl.store(din_ptr + row_base + HALF_D + d_offs[None, :], dx2, mask=mask)

        tl.store(dw_part_ptr + pid * (2 * HALF_D) + d_offs, dw1_acc, mask=d_mask)
        tl.store(dw_part_ptr + pid * (2 * HALF_D) + HALF_D + d_offs, dw2_acc, mask=d_mask)

    @triton.jit
    def _swiglu_fwd_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (a * tl.sigmoid(a)) * b, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        a_ptr, b_ptr, dout_ptr, da_ptr, db_ptr, n_elements, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(a)
        silu_a = a * sig
        tl.store(da_ptr + offs, dout * b * (sig * (1.0 + a * (1.0 - sig))), mask=mask)
        tl.store(db_ptr + offs, dout * silu_a, mask=mask)

    @triton.jit
    def _relu2_fwd_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(out_ptr + offs, r * r, mask=mask)

    @triton.jit
    def _relu2_bwd_kernel(x_ptr, dout_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(dx_ptr + offs, dout * (2.0 * r), mask=mask)

    @triton.jit
    def _tanh_approx(u):
        return tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            [u],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fused_ce_exp2_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        n_cols: tl.constexpr,
        stride_row,
        inv_n_tokens,
        softcap,
        inv_softcap,
        HAS_SOFTCAP: tl.constexpr,
        WRITE_GRAD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row_idx * stride_row
        target = tl.load(targets_ptr + row_idx).to(tl.int64)
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        m = -float("inf")
        d = 0.0
        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            if HAS_SOFTCAP:
                x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                x = softcap * _tanh_approx(x * inv_softcap)
                x = tl.where(mask, x, -float("inf"))
            else:
                x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            block_max = tl.max(x, axis=0)
            new_m = tl.maximum(m, block_max)
            d = d * tl.math.exp2((m - new_m) * LOG2E) + tl.sum(
                tl.math.exp2((x - new_m) * LOG2E), axis=0
            )
            m = new_m

        lse = m + tl.math.log2(d) * LN2
        target_logit = tl.load(row_ptr + target).to(tl.float32)
        if HAS_SOFTCAP:
            target_logit = softcap * _tanh_approx(target_logit * inv_softcap)
        tl.store(losses_ptr + row_idx, lse - target_logit)

        if WRITE_GRAD:
            lse_log2e = lse * LOG2E
            for off in range(0, n_cols, BLOCK_SIZE):
                cols = off + tl.arange(0, BLOCK_SIZE)
                mask = cols < n_cols
                if HAS_SOFTCAP:
                    x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    t = _tanh_approx(x * inv_softcap)
                    s = softcap * t
                    p = tl.math.exp2(s * LOG2E - lse_log2e)
                    grad = tl.where(cols == target, p - 1.0, p) * (1.0 - t * t) * inv_n_tokens
                else:
                    x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                    p = tl.math.exp2(x * LOG2E - lse_log2e)
                    grad = tl.where(cols == target, p - 1.0, p) * inv_n_tokens
                tl.store(row_ptr + cols, grad, mask=mask)

    # ---- torch.library.custom_op registrations (torch.compile-safe) ----

    @torch.library.custom_op("second_opt::rmsnorm_fwd", mutates_args=())
    def _rmsnorm_fwd_op(
        x: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.contiguous().view(-1, D)
        N = x_2d.shape[0]
        y = torch.empty_like(x_2d)
        rstd = torch.empty(N, device=x.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        nw = 4 if BLOCK_D <= 2048 else 8
        _rmsnorm_fwd_kernel[(N,)](
            x_2d, weight.contiguous(), y, rstd, D=D, eps=eps, BLOCK_D=BLOCK_D, num_warps=nw
        )
        return y.view(orig_shape), rstd

    @_rmsnorm_fwd_op.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, eps: float):
        N = x.numel() // x.shape[-1]
        return torch.empty_like(x), torch.empty(N, device=x.device, dtype=torch.float32)

    @torch.library.custom_op("second_opt::rmsnorm_bwd", mutates_args=())
    def _rmsnorm_bwd_op(
        x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.contiguous().view(-1, D)
        dy_2d = dy.contiguous().view(-1, D)
        N = x_2d.shape[0]
        dx = torch.empty_like(x_2d)
        BLOCK_D = triton.next_power_of_2(D)
        if N < 4096:
            rpp = max(1, N // 128)
        elif N <= 32768:
            rpp = 16
        else:
            rpp = 32
        n_progs = triton.cdiv(N, rpp)
        dw_part = torch.empty((n_progs, D), device=x.device, dtype=torch.float32)
        nw = 4 if BLOCK_D <= 4096 else 16
        _rmsnorm_bwd_kernel[(n_progs,)](
            x_2d,
            weight.contiguous(),
            dy_2d,
            rstd,
            dx,
            dw_part,
            N,
            D=D,
            ROWS_PER_PROG=rpp,
            BLOCK_D=BLOCK_D,
            num_warps=nw,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype)
        return dx.view(orig_shape), dw

    @_rmsnorm_bwd_op.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor):
        return torch.empty_like(x), torch.empty_like(weight)

    def _rmsnorm_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, weight, _eps = inputs
        _y, rstd = output
        ctx.save_for_backward(x, weight, rstd)

    def _rmsnorm_backward(ctx: Any, dy: torch.Tensor, _drstd: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = _rmsnorm_bwd_op(x, weight, dy, rstd)
        return dx, dw, None

    _rmsnorm_fwd_op.register_autograd(_rmsnorm_backward, setup_context=_rmsnorm_setup_ctx)

    @torch.library.custom_op("second_opt::add_rmsnorm_fwd", mutates_args=())
    def _add_rmsnorm_fwd_op(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.contiguous().view(-1, D)
        r_2d = residual.contiguous().view(-1, D)
        N = x_2d.shape[0]
        s_2d = torch.empty_like(x_2d)
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty(N, device=x.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        nw = 4 if BLOCK_D <= 2048 else 8
        _add_rmsnorm_fwd_kernel[(N,)](
            x_2d,
            r_2d,
            weight.contiguous(),
            s_2d,
            y_2d,
            rstd,
            D=D,
            eps=eps,
            BLOCK_D=BLOCK_D,
            num_warps=nw,
        )
        return s_2d.view(orig_shape), y_2d.view(orig_shape), rstd

    @_add_rmsnorm_fwd_op.register_fake
    def _(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        N = x.numel() // x.shape[-1]
        return (
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty(N, device=x.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::add_rmsnorm_bwd", mutates_args=())
    def _add_rmsnorm_bwd_op(
        x_sum: torch.Tensor,
        weight: torch.Tensor,
        dsum: torch.Tensor,
        dy: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x_sum.shape
        D = orig_shape[-1]
        s_2d = x_sum.contiguous().view(-1, D)
        ds_2d = dsum.contiguous().view(-1, D)
        dy_2d = dy.contiguous().view(-1, D)
        N = s_2d.shape[0]
        dx = torch.empty_like(s_2d)
        BLOCK_D = triton.next_power_of_2(D)
        if N < 4096:
            rpp = max(1, N // 128)
        elif N <= 32768:
            rpp = 16
        else:
            rpp = 32
        nw = 4 if BLOCK_D <= 4096 else 16
        n_progs = triton.cdiv(N, rpp)
        dw_part = torch.empty((n_progs, D), device=x_sum.device, dtype=torch.float32)
        _add_rmsnorm_bwd_kernel[(n_progs,)](
            s_2d,
            weight.contiguous(),
            ds_2d,
            dy_2d,
            rstd,
            dx,
            dw_part,
            N,
            D=D,
            ROWS_PER_PROG=rpp,
            BLOCK_D=BLOCK_D,
            num_warps=nw,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype)
        return dx.view(orig_shape), dw

    @_add_rmsnorm_bwd_op.register_fake
    def _(
        x_sum: torch.Tensor,
        weight: torch.Tensor,
        dsum: torch.Tensor,
        dy: torch.Tensor,
        rstd: torch.Tensor,
    ):
        return torch.empty_like(x_sum), torch.empty_like(weight)

    def _add_rmsnorm_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        _x, _res, weight, _eps = inputs
        x_sum, _y, rstd = output
        ctx.save_for_backward(x_sum, weight, rstd)

    def _add_rmsnorm_backward(
        ctx: Any, dsum: torch.Tensor | None, dy: torch.Tensor | None, _drstd: torch.Tensor | None
    ):
        x_sum, weight, rstd = ctx.saved_tensors
        if dsum is None:
            dsum = torch.zeros_like(x_sum)
        if dy is None:
            return dsum, dsum, None, None
        dx, dw = _add_rmsnorm_bwd_op(x_sum, weight, dsum, dy, rstd)
        return dx, dx, dw, None

    _add_rmsnorm_fwd_op.register_autograd(
        _add_rmsnorm_backward, setup_context=_add_rmsnorm_setup_ctx
    )

    @torch.library.custom_op("second_opt::fused_qk_rope", mutates_args=())
    def _fused_qk_rope_op(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sign: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H_Q, D = q.shape
        H_KV = k.shape[2]
        qc = q.contiguous()
        kc = k.contiguous()
        qo = torch.empty_like(qc)
        ko = torch.empty_like(kc)
        HALF_D = D // 2
        BLOCK_H = triton.next_power_of_2(max(H_Q, H_KV))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        _fused_qk_rope_kernel[(B * T, 2)](
            qc,
            kc,
            qo,
            ko,
            cos.contiguous(),
            sin.contiguous(),
            T=T,
            H_Q=H_Q,
            H_KV=H_KV,
            HALF_D=HALF_D,
            SIGN=sign,
            BLOCK_H=BLOCK_H,
            BLOCK_HD=BLOCK_HD,
            num_warps=2,
        )
        return qo, ko

    @_fused_qk_rope_op.register_fake
    def _(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sign: int):
        return torch.empty_like(q), torch.empty_like(k)

    def _rope_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        _q, _k, cos, sin, sign = inputs
        ctx.save_for_backward(cos, sin)
        ctx.sign = sign

    def _rope_bwd(ctx: Any, dq: torch.Tensor, dk: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dq_in, dk_in = _fused_qk_rope_op(dq, dk, cos, sin, -ctx.sign)
        return dq_in, dk_in, None, None, None

    _fused_qk_rope_op.register_autograd(_rope_bwd, setup_context=_rope_setup_ctx)

    @torch.library.custom_op("second_opt::fused_qk_norm_rope_fwd", mutates_args=())
    def _fused_qk_norm_rope_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H_Q, D = q.shape
        H_KV = k.shape[2]
        qc = q.contiguous()
        kc = k.contiguous()
        qo = torch.empty_like(qc)
        ko = torch.empty_like(kc)
        q_rstd = torch.empty((B * T, H_Q), device=q.device, dtype=torch.float32)
        k_rstd = torch.empty((B * T, H_KV), device=k.device, dtype=torch.float32)
        HALF_D = D // 2
        BLOCK_H = triton.next_power_of_2(max(H_Q, H_KV))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        _fused_qk_norm_rope_fwd_kernel[(B * T, 2)](
            qc,
            kc,
            qw.contiguous(),
            kw.contiguous(),
            qo,
            ko,
            q_rstd,
            k_rstd,
            cos.contiguous(),
            sin.contiguous(),
            T=T,
            H_Q=H_Q,
            H_KV=H_KV,
            HALF_D=HALF_D,
            eps=eps,
            BLOCK_H=BLOCK_H,
            BLOCK_HD=BLOCK_HD,
            num_warps=2,
        )
        return qo, ko, q_rstd, k_rstd

    @_fused_qk_norm_rope_fwd_op.register_fake
    def _(q, k, qw, kw, cos, sin, eps):
        B, T, H_Q, _D = q.shape
        H_KV = k.shape[2]
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty((B * T, H_Q), device=q.device, dtype=torch.float32),
            torch.empty((B * T, H_KV), device=k.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::fused_qk_norm_rope_bwd", mutates_args=())
    def _fused_qk_norm_rope_bwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        dq_out: torch.Tensor,
        dk_out: torch.Tensor,
        q_rstd: torch.Tensor,
        k_rstd: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H_Q, D = q.shape
        H_KV = k.shape[2]
        BT = B * T
        qc = q.contiguous()
        kc = k.contiguous()
        dqc = dq_out.contiguous()
        dkc = dk_out.contiguous()
        dq_in = torch.empty_like(qc)
        dk_in = torch.empty_like(kc)
        HALF_D = D // 2
        BLOCK_H = triton.next_power_of_2(max(H_Q, H_KV))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        rpp = 32 if BT >= 4096 else max(1, BT // 64)
        n_progs = triton.cdiv(BT, rpp)
        dqw_part = torch.empty((n_progs, D), device=q.device, dtype=torch.float32)
        dkw_part = torch.empty((n_progs, D), device=k.device, dtype=torch.float32)
        _fused_qk_norm_rope_bwd_kernel[(n_progs, 2)](
            qc,
            kc,
            qw.contiguous(),
            kw.contiguous(),
            dqc,
            dkc,
            q_rstd,
            k_rstd,
            cos.contiguous(),
            sin.contiguous(),
            dq_in,
            dk_in,
            dqw_part,
            dkw_part,
            BT=BT,
            T=T,
            H_Q=H_Q,
            H_KV=H_KV,
            HALF_D=HALF_D,
            ROWS_PER_PROG=rpp,
            BLOCK_H=BLOCK_H,
            BLOCK_HD=BLOCK_HD,
            num_warps=2,
        )
        dqw = dqw_part.sum(dim=0).to(qw.dtype)
        dkw = dkw_part.sum(dim=0).to(kw.dtype)
        return dq_in, dk_in, dqw, dkw

    @_fused_qk_norm_rope_bwd_op.register_fake
    def _(q, k, qw, kw, dq_out, dk_out, q_rstd, k_rstd, cos, sin):
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty_like(qw),
            torch.empty_like(kw),
        )

    def _qk_norm_rope_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q, k, qw, kw, cos, sin, _eps = inputs
        _qo, _ko, q_rstd, k_rstd = output
        ctx.save_for_backward(q, k, qw, kw, q_rstd, k_rstd, cos, sin)

    def _qk_norm_rope_bwd(
        ctx: Any, dq_out: torch.Tensor, dk_out: torch.Tensor, _dq_rstd: Any, _dk_rstd: Any
    ):
        q, k, qw, kw, q_rstd, k_rstd, cos, sin = ctx.saved_tensors
        dq_in, dk_in, dqw, dkw = _fused_qk_norm_rope_bwd_op(
            q, k, qw, kw, dq_out, dk_out, q_rstd, k_rstd, cos, sin
        )
        return dq_in, dk_in, dqw, dkw, None, None, None

    _fused_qk_norm_rope_fwd_op.register_autograd(
        _qk_norm_rope_bwd, setup_context=_qk_norm_rope_setup_ctx
    )

    @torch.library.custom_op("second_opt::swiglu_fwd", mutates_args=())
    def _swiglu_fwd_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ac = a.contiguous()
        bc = b.contiguous()
        out = torch.empty_like(ac)
        n = ac.numel()
        _swiglu_fwd_kernel[(triton.cdiv(n, 2048),)](ac, bc, out, n, BLOCK=2048, num_warps=8)
        return out

    @_swiglu_fwd_op.register_fake
    def _(a: torch.Tensor, b: torch.Tensor):
        return torch.empty_like(a)

    @torch.library.custom_op("second_opt::swiglu_bwd", mutates_args=())
    def _swiglu_bwd_op(
        a: torch.Tensor, b: torch.Tensor, dout: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ac = a.contiguous()
        bc = b.contiguous()
        dc = dout.contiguous()
        da = torch.empty_like(ac)
        db = torch.empty_like(bc)
        n = ac.numel()
        _swiglu_bwd_kernel[(triton.cdiv(n, 4096),)](
            ac, bc, dc, da, db, n, BLOCK=4096, num_warps=16
        )
        return da, db

    @_swiglu_bwd_op.register_fake
    def _(a: torch.Tensor, b: torch.Tensor, dout: torch.Tensor):
        return torch.empty_like(a), torch.empty_like(b)

    def _swiglu_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        a, b = inputs
        ctx.save_for_backward(a, b)

    def _swiglu_bwd(ctx: Any, dout: torch.Tensor):
        a, b = ctx.saved_tensors
        return _swiglu_bwd_op(a, b, dout)

    _swiglu_fwd_op.register_autograd(_swiglu_bwd, setup_context=_swiglu_setup_ctx)

    @torch.library.custom_op("second_opt::relu2_fwd", mutates_args=())
    def _relu2_fwd_op(x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        _relu2_fwd_kernel[(triton.cdiv(n, 4096),)](xc, out, n, BLOCK=4096, num_warps=8)
        return out

    @_relu2_fwd_op.register_fake
    def _(x: torch.Tensor):
        return torch.empty_like(x)

    @torch.library.custom_op("second_opt::relu2_bwd", mutates_args=())
    def _relu2_bwd_op(x: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        dc = dout.contiguous()
        dx = torch.empty_like(xc)
        n = xc.numel()
        _relu2_bwd_kernel[(triton.cdiv(n, 4096),)](xc, dc, dx, n, BLOCK=4096, num_warps=16)
        return dx

    @_relu2_bwd_op.register_fake
    def _(x: torch.Tensor, dout: torch.Tensor):
        return torch.empty_like(x)

    def _relu2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        (x,) = inputs
        ctx.save_for_backward(x)

    def _relu2_bwd(ctx: Any, dout: torch.Tensor):
        (x,) = ctx.saved_tensors
        return _relu2_bwd_op(x, dout)

    _relu2_fwd_op.register_autograd(_relu2_bwd, setup_context=_relu2_setup_ctx)


class _FusedLinearCrossEntropyFn(torch.autograd.Function):
    """Fused in-place BF16/FP32 Triton Linear Cross-Entropy (zero FP32 logit expansion)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        logit_softcap: float = 0.0,
    ):
        compute_dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else h_2d.dtype
        )
        h_c = h_2d if h_2d.dtype == compute_dtype else h_2d.to(compute_dtype)
        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        n_tokens = h_c.shape[0]
        vocab_size = w_c.shape[0]
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        has_softcap = logit_softcap > 0.0
        softcap = float(logit_softcap) if has_softcap else 1.0
        inv_softcap = (1.0 / softcap) if has_softcap else 1.0
        logits = F.linear(h_c, w_c)
        losses = torch.empty(n_tokens, device=logits.device, dtype=torch.float32)
        block_size = min(4096 if has_softcap else 8192, triton.next_power_of_2(vocab_size))
        _fused_ce_exp2_kernel[(n_tokens,)](
            logits,
            targets_1d.contiguous(),
            losses,
            n_cols=vocab_size,
            stride_row=logits.stride(0),
            inv_n_tokens=1.0 / float(n_tokens),
            softcap=softcap,
            inv_softcap=inv_softcap,
            HAS_SOFTCAP=has_softcap,
            WRITE_GRAD=need_grad,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
        if need_grad:
            ctx.save_for_backward(logits, h_c, w_c)
            ctx.h_dtype = h_2d.dtype
            ctx.w_dtype = weight.dtype
        return losses.mean()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        dlogits, h_c, w_c = ctx.saved_tensors
        dh = torch.mm(dlogits, w_c) if ctx.needs_input_grad[0] else None
        dw = torch.mm(dlogits.t(), h_c) if ctx.needs_input_grad[1] else None
        if dh is not None:
            dh = (dh * grad_output.to(dh.dtype)).to(ctx.h_dtype)
        if dw is not None:
            dw = (dw * grad_output.to(dw.dtype)).to(ctx.w_dtype)
        return dh, dw, None, None


class _ChunkedFusedLinearCEFn(torch.autograd.Function):
    """Chunked Fused Triton Linear Cross-Entropy for large batch sizes (11x lower head VRAM)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        logit_softcap: float = 0.0,
    ):
        compute_dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else h_2d.dtype
        )
        h_c = h_2d if h_2d.dtype == compute_dtype else h_2d.to(compute_dtype)
        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        n_tokens = h_c.shape[0]
        vocab_size = w_c.shape[0]
        targets_c = targets_1d.contiguous()
        losses = torch.empty(n_tokens, device=h_c.device, dtype=torch.float32)
        inv_n = 1.0 / float(n_tokens)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        has_softcap = logit_softcap > 0.0
        softcap = float(logit_softcap) if has_softcap else 1.0
        inv_softcap = (1.0 / softcap) if has_softcap else 1.0
        dh = torch.empty_like(h_c) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(w_c, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        dw_tmp = torch.empty_like(w_c) if dw is not None else None
        block_size = min(4096 if has_softcap else 8192, triton.next_power_of_2(vocab_size))
        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            hc = h_c[start:end]
            tc = targets_c[start:end]
            logits_c = F.linear(hc, w_c)
            _fused_ce_exp2_kernel[(end - start,)](
                logits_c,
                tc,
                losses[start:end],
                n_cols=vocab_size,
                stride_row=logits_c.stride(0),
                inv_n_tokens=inv_n,
                softcap=softcap,
                inv_softcap=inv_softcap,
                HAS_SOFTCAP=has_softcap,
                WRITE_GRAD=need_grad,
                BLOCK_SIZE=block_size,
                num_warps=8,
            )
            if need_grad:
                if dh is not None:
                    torch.mm(logits_c, w_c, out=dh[start:end])
                if dw is not None and dw_tmp is not None:
                    torch.mm(logits_c.t(), hc, out=dw_tmp)
                    dw.add_(dw_tmp)
        ctx.save_for_backward(dh, dw)
        ctx.h_dtype = h_2d.dtype
        ctx.w_dtype = weight.dtype
        return losses.mean()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        dh, dw = ctx.saved_tensors
        if dh is not None:
            dh.mul_(grad_output.to(dh.dtype))
            if dh.dtype != ctx.h_dtype:
                dh = dh.to(ctx.h_dtype)
        if dw is not None:
            dw.mul_(grad_output.to(dw.dtype))
            if dw.dtype != ctx.w_dtype:
                dw = dw.to(ctx.w_dtype)
        return dh, dw, None, None, None


def _fused_linear_cross_entropy(
    h_2d: torch.Tensor,
    weight: torch.Tensor,
    targets_1d: torch.Tensor,
    *,
    chunk_size: int = 0,
    return_per_token_loss: bool = False,
    logit_softcap: float = 0.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch fused/chunked Triton CE on CUDA, or exact PyTorch CE on CPU/FP64."""
    use_triton_ce = (
        _HAS_TRITON
        and h_2d.is_cuda
        and h_2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and targets_1d.dtype in (torch.int64, torch.int32)
    )
    if not use_triton_ce:
        logits = F.linear(h_2d, weight)
        if logit_softcap > 0.0:
            cap = float(logit_softcap)
            logits = cap * torch.tanh(logits / cap)
        if return_per_token_loss:
            per_tok = F.cross_entropy(logits, targets_1d, reduction="none").to(torch.float32)
            return per_tok.mean(), per_tok
        return F.cross_entropy(logits, targets_1d)

    # No-grad fast path (eval / validation): always chunked with WRITE_GRAD=False for low VRAM
    if not torch.is_grad_enabled() or return_per_token_loss:
        compute_dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else h_2d.dtype
        )
        h_c = h_2d if h_2d.dtype == compute_dtype else h_2d.to(compute_dtype)
        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        n_tokens = h_c.shape[0]
        vocab_size = w_c.shape[0]
        targets_c = targets_1d.contiguous()
        cs = chunk_size if chunk_size > 0 else _DEFAULT_CHUNK_SIZE
        losses = torch.empty(n_tokens, device=h_c.device, dtype=torch.float32)
        has_softcap = logit_softcap > 0.0
        softcap = float(logit_softcap) if has_softcap else 1.0
        inv_softcap = (1.0 / softcap) if has_softcap else 1.0
        block_size = min(4096 if has_softcap else 8192, triton.next_power_of_2(vocab_size))
        for start in range(0, n_tokens, cs):
            end = min(start + cs, n_tokens)
            logits_c = F.linear(h_c[start:end], w_c)
            _fused_ce_exp2_kernel[(end - start,)](
                logits_c,
                targets_c[start:end],
                losses[start:end],
                n_cols=vocab_size,
                stride_row=logits_c.stride(0),
                inv_n_tokens=1.0 / float(n_tokens),
                softcap=softcap,
                inv_softcap=inv_softcap,
                HAS_SOFTCAP=has_softcap,
                WRITE_GRAD=False,
                BLOCK_SIZE=block_size,
                num_warps=8,
            )
        mean_loss = losses.mean()
        if return_per_token_loss:
            return mean_loss, losses
        return mean_loss

    # Training autograd path: auto-select full in-place vs chunked by logit footprint
    n_tokens = h_2d.shape[0]
    vocab_size = weight.shape[0]
    elem_bytes = 2 if (torch.is_autocast_enabled("cuda") or h_2d.dtype != torch.float32) else 4
    use_chunk = chunk_size > 0 or (n_tokens * vocab_size * elem_bytes > _AUTO_CHUNK_LOGITS_BYTES)
    if use_chunk:
        cs = chunk_size if chunk_size > 0 else _DEFAULT_CHUNK_SIZE
        return _ChunkedFusedLinearCEFn.apply(h_2d, weight, targets_1d, cs, float(logit_softcap))
    return _FusedLinearCrossEntropyFn.apply(h_2d, weight, targets_1d, float(logit_softcap))


# =============================================================================
# Model Configuration & Architecture
# =============================================================================


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "875m": dict(
        vocab_size=50304,
        d_model=2048,
        n_layers=16,
        n_heads=16,
        d_ff=5120,
        max_seq_len=1024,
    ),
    "530m": dict(
        vocab_size=50304,
        d_model=1536,
        n_layers=16,
        n_heads=12,
        d_ff=4096,
        max_seq_len=1024,
    ),
    "360m": dict(
        vocab_size=50304,
        d_model=1024,
        n_layers=24,
        n_heads=16,
        d_ff=2816,
        max_seq_len=1024,
    ),
    "125m": dict(
        vocab_size=50304,
        d_model=768,
        n_layers=12,
        n_heads=12,
        d_ff=2048,
        max_seq_len=1024,
    ),
    "tiny": dict(
        vocab_size=50304,
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_ff=256,
        max_seq_len=128,
    ),
    # Iso-parameter (~608M +/- 1.2%) d_model=4096 presets (docs/d4096_architecture_plan.md).
    # All keep lm_head_zero_init=False by default to avoid the FineWeb-Edu unigram saddle point.
    "d4096_l4_ff4608_gqa": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=4,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=4608,
        d_emb=None,
        tie_embeddings=True,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l4_ff5632_gqa_f1536": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=4,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=5632,
        d_emb=1536,
        tie_embeddings=False,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l6_ff2560_gqa_f1536": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=6,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=2560,
        d_emb=1536,
        tie_embeddings=False,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l8_ff2816_ba2048_f1536": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=8,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        d_ff=2816,
        d_emb=1536,
        tie_embeddings=False,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l8_ff2432_ba2048_tied": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=8,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        d_ff=2432,
        d_emb=None,
        tie_embeddings=True,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l8_ff3584_ba2048_ft1536": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=8,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        d_ff=3584,
        d_emb=1536,
        tie_embeddings=True,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    # Larger 1.0B-1.8B d_model=4096 scaling presets
    "d4096_l8_ff4096": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=8,
        n_heads=32,
        n_kv_heads=None,
        head_dim=128,
        d_ff=4096,
        d_emb=None,
        tie_embeddings=True,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l8_ff6144_gqa": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=8,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=6144,
        d_emb=None,
        tie_embeddings=True,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l8_ff8192_gqa": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=8,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=8192,
        d_emb=None,
        tie_embeddings=True,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l6_ff6144_gqa": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=6,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=6144,
        d_emb=None,
        tie_embeddings=True,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
    "d4096_l12_ff4096_gqa": dict(
        vocab_size=50304,
        d_model=4096,
        n_layers=12,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=4096,
        d_emb=None,
        tie_embeddings=True,
        qk_norm=True,
        lm_head_zero_init=False,
        init_std=0.015625,
        max_seq_len=1024,
    ),
}


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 1536
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int | None = None
    head_dim: int | None = None
    d_ff: int = 4096
    d_emb: int | None = None
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    qk_norm: bool = False
    lm_head_zero_init: bool = False
    mlp_type: str = "swiglu"
    logit_softcap: float = 0.0
    init_std: float = 0.02
    resid_init_scale: float | None = None
    fused_ce_chunk_size: int = 0

    def __post_init__(self) -> None:
        self.mlp_type = str(self.mlp_type).lower()
        if self.mlp_type not in MATRIX_ROLE_ORDER_BY_MLP:
            raise ValueError(
                f"Unsupported mlp_type {self.mlp_type!r}; expected one of {sorted(MATRIX_ROLE_ORDER_BY_MLP)}"
            )
        self.logit_softcap = float(self.logit_softcap)
        if self.logit_softcap < 0.0:
            raise ValueError(f"logit_softcap must be >= 0.0, got {self.logit_softcap}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.head_dim is None:
            if self.d_model % self.n_heads != 0:
                raise ValueError(
                    f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
                )
            self.head_dim = self.d_model // self.n_heads
        else:
            self.head_dim = int(self.head_dim)
            if self.head_dim <= 0:
                raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

        kv_heads = self.effective_n_kv_heads
        if kv_heads <= 0 or self.n_heads % kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({kv_heads})"
            )

        if self.d_emb is not None:
            self.d_emb = int(self.d_emb)
            if self.d_emb <= 0:
                raise ValueError(f"d_emb must be positive, got {self.d_emb}")

        if self.resid_init_scale is not None and self.resid_init_scale <= 0.0:
            raise ValueError(f"resid_init_scale must be positive, got {self.resid_init_scale}")

        if self.lm_head_zero_init and self.tie_embeddings and not self.has_factorized_embeddings:
            raise ValueError(
                "lm_head_zero_init=True requires tie_embeddings=False (untied embeddings) "
                "or factorized embeddings (d_emb != None)"
            )

    @property
    def effective_n_kv_heads(self) -> int:
        return self.n_heads if self.n_kv_heads is None else int(self.n_kv_heads)

    @property
    def d_attn(self) -> int:
        assert self.head_dim is not None
        return self.n_heads * int(self.head_dim)

    @property
    def kv_dim(self) -> int:
        assert self.head_dim is not None
        return self.effective_n_kv_heads * int(self.head_dim)

    @property
    def effective_d_emb(self) -> int:
        return self.d_model if self.d_emb is None else int(self.d_emb)

    @property
    def has_factorized_embeddings(self) -> bool:
        return self.d_emb is not None and int(self.d_emb) != self.d_model

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def available_presets(cls) -> list[str]:
        return list(MODEL_PRESETS.keys())

    @classmethod
    def from_preset(cls, preset: str) -> "ModelConfig":
        key = preset.lower()
        if key not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown model preset {preset!r}. Choose from {sorted(MODEL_PRESETS)}"
            )
        return cls(**MODEL_PRESETS[key])


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            _HAS_TRITON
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.dim <= 8192
        ):
            y, _ = _rmsnorm_fwd_op(x, self.weight, self.eps)
            return y
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, (self.dim,), w, self.eps)

    def add_norm(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `x_sum = x + residual` and `y = RMSNorm(x_sum)` in a single fused kernel."""
        if (
            _HAS_TRITON
            and x.is_cuda
            and residual.is_cuda
            and x.dtype == residual.dtype
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.dim <= 8192
        ):
            x_sum, y, _ = _add_rmsnorm_fwd_op(x, residual, self.weight, self.eps)
            return x_sum, y
        x_sum = x + residual
        return x_sum, self.forward(x_sum)


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, T, half)
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # Works for both (B, n_heads, T, head_dim) with (1, 1, T, half)
    # and (B, T, n_heads, head_dim) with (1, T, 1, half).
    if cos.dtype != x.dtype:
        cos = cos.to(dtype=x.dtype)
    if sin.dtype != x.dtype:
        sin = sin.to(dtype=x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat((y1, y2), dim=-1)


def _swiglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if (
        _HAS_TRITON
        and a.is_cuda
        and b.is_cuda
        and a.dtype == b.dtype
        and a.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _swiglu_fwd_op(a, b)
    return F.silu(a) * b


def _relu2(x: torch.Tensor) -> torch.Tensor:
    if (
        _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _relu2_fwd_op(x)
    return F.relu(x).square()


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.effective_n_kv_heads
        assert config.head_dim is not None
        self.head_dim = int(config.head_dim)
        self.d_attn = config.d_attn
        self.kv_dim = config.kv_dim
        self.enable_gqa = self.n_kv_heads != self.n_heads
        self.use_qk_norm = bool(config.qk_norm)
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.mlp_type = config.mlp_type

        self.norm1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.wq = nn.Linear(config.d_model, self.d_attn, bias=False)
        self.wk = nn.Linear(config.d_model, self.kv_dim, bias=False)
        self.wv = nn.Linear(config.d_model, self.kv_dim, bias=False)
        self.wo = nn.Linear(self.d_attn, config.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.norm2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=False)  # SwiGLU gate / ReLU^2 up
        if self.mlp_type == "swiglu":
            self.w3: nn.Linear | None = nn.Linear(config.d_model, config.d_ff, bias=False)
        else:
            self.w3 = None
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=False)  # MLP down

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        residual: torch.Tensor | None = None,
        return_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _dim = x.shape
        if residual is not None:
            x, h = self.norm1.add_norm(x, residual)
        else:
            h = self.norm1(x)

        q = self.wq(h).view(bsz, seqlen, self.n_heads, self.head_dim)
        k = self.wk(h).view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        v = self.wv(h).view(bsz, seqlen, self.n_kv_heads, self.head_dim)

        use_triton_rope = (
            _HAS_TRITON
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.head_dim <= 512
            and self.n_heads <= 128
        )

        if use_triton_rope:
            cos_2d = rope_cos if rope_cos.ndim == 2 else rope_cos.view(seqlen, self.head_dim // 2)
            sin_2d = rope_sin if rope_sin.ndim == 2 else rope_sin.view(seqlen, self.head_dim // 2)
            if self.use_qk_norm and self.q_norm is not None and self.k_norm is not None:
                q, k, _, _ = _fused_qk_norm_rope_fwd_op(
                    q, k, self.q_norm.weight, self.k_norm.weight, cos_2d, sin_2d, self.rms_norm_eps
                )
            else:
                q, k = _fused_qk_rope_op(q, k, cos_2d, sin_2d, 1)
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True,
                enable_gqa=self.enable_gqa,
            )
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seqlen, self.d_attn)
        else:
            if self.use_qk_norm and self.q_norm is not None and self.k_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)
            if rope_cos.ndim == 2:
                cos_bthd = rope_cos[None, :, None, :]
                sin_bthd = rope_sin[None, :, None, :]
            else:
                cos_bthd = rope_cos.transpose(1, 2)
                sin_bthd = rope_sin.transpose(1, 2)
            q = apply_rope(q, cos_bthd, sin_bthd)
            k = apply_rope(k, cos_bthd, sin_bthd)
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True,
                enable_gqa=self.enable_gqa,
            )
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seqlen, self.d_attn)

        attn_proj = self.wo(attn_out)
        x, h2 = self.norm2.add_norm(x, attn_proj)
        if self.w3 is not None:
            mlp_out = self.w2(_swiglu(self.w1(h2), self.w3(h2)))
        else:
            mlp_out = self.w2(_relu2(self.w1(h2)))
        if return_residual:
            return x, mlp_out
        return x + mlp_out


class LlamaLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d_emb = config.effective_d_emb
        self.tok_emb = nn.Embedding(config.vocab_size, d_emb)
        if config.has_factorized_embeddings:
            self.emb_proj: nn.Linear | None = nn.Linear(d_emb, config.d_model, bias=False)
            self.lm_proj: nn.Linear | None = nn.Linear(config.d_model, d_emb, bias=False)
            self.lm_norm: RMSNorm | None = RMSNorm(d_emb, eps=config.rms_norm_eps)
        else:
            self.emb_proj = None
            self.lm_proj = None
            self.lm_norm = None
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(d_emb, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        assert config.head_dim is not None
        cos, sin = precompute_rope_cache(
            config.max_seq_len, int(config.head_dim), theta=config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer(
            "rope_cos_2d", cos.squeeze(0).squeeze(0).contiguous(), persistent=False
        )
        self.register_buffer(
            "rope_sin_2d", sin.squeeze(0).squeeze(0).contiguous(), persistent=False
        )

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.init_std
        if self.config.resid_init_scale is not None:
            resid_std = std * self.config.resid_init_scale
        else:
            resid_std = std / math.sqrt(2.0 * self.config.n_layers)

        if self.config.has_factorized_embeddings:
            d_emb = self.config.effective_d_emb
            emb_std = 0.02
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=emb_std)
            assert self.emb_proj is not None and self.lm_proj is not None and self.lm_norm is not None
            nn.init.normal_(self.emb_proj.weight, mean=0.0, std=1.0 / math.sqrt(d_emb))
            nn.init.normal_(
                self.lm_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.config.d_model)
            )
            if self.config.tie_embeddings:
                # Tied factorized embeddings: keep tok_emb==lm_head and lm_proj nonzero so
                # lm_norm sees unit-RMS activations; if lm_head_zero_init is explicitly enabled,
                # zero ONLY lm_norm.weight for exact ln(V) loss with O(1) Step-1 gradient.
                if self.config.lm_head_zero_init:
                    nn.init.zeros_(self.lm_norm.weight)
                else:
                    nn.init.ones_(self.lm_norm.weight)
            else:
                # Untied factorized embeddings: keep lm_proj nonzero and lm_norm=1; if
                # lm_head_zero_init is explicitly enabled, zero ONLY lm_head.weight.
                nn.init.ones_(self.lm_norm.weight)
                if self.config.lm_head_zero_init:
                    nn.init.zeros_(self.lm_head.weight)
                else:
                    nn.init.normal_(self.lm_head.weight, mean=0.0, std=emb_std)
        else:
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
            if not self.config.tie_embeddings:
                if self.config.lm_head_zero_init:
                    nn.init.zeros_(self.lm_head.weight)
                else:
                    nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

        for block in self.blocks:
            orig = getattr(block, "_orig_mod", block)
            up_projs = [orig.wq, orig.wk, orig.wv, orig.w1]
            if orig.w3 is not None:
                up_projs.append(orig.w3)
            for proj in up_projs:
                nn.init.normal_(proj.weight, mean=0.0, std=std)
            for proj in (orig.wo, orig.w2):
                nn.init.normal_(proj.weight, mean=0.0, std=resid_std)
            nn.init.ones_(orig.norm1.weight)
            nn.init.ones_(orig.norm2.weight)
            if orig.q_norm is not None:
                nn.init.ones_(orig.q_norm.weight)
            if orig.k_norm is not None:
                nn.init.ones_(orig.k_norm.weight)
        nn.init.ones_(self.norm_f.weight)

    def compile_blocks(self, mode: str = "default") -> None:
        """Compile each Transformer block cleanly before DDP wrapping."""
        for block in self.blocks:
            block.compile(mode=mode)

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            emb = self.tok_emb.weight.numel()
            if not self.config.tie_embeddings:
                emb += self.lm_head.weight.numel()
            if self.emb_proj is not None:
                emb += self.emb_proj.weight.numel()
            if self.lm_proj is not None:
                emb += self.lm_proj.weight.numel()
            return total - emb
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        return_per_token_loss: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen = input_ids.shape
        if seqlen > self.config.max_seq_len:
            raise ValueError(
                f"Input seq_len {seqlen} exceeds max_seq_len {self.config.max_seq_len}"
            )
        x = self.tok_emb(input_ids)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            ac_dtype = torch.get_autocast_dtype("cuda")
            if x.dtype != ac_dtype:
                x = x.to(ac_dtype)
        if self.emb_proj is not None:
            x = self.emb_proj(x)

        cos = self.rope_cos_2d[:seqlen]
        sin = self.rope_sin_2d[:seqlen]

        residual: torch.Tensor | None = None
        for block in self.blocks:
            x, residual = block(x, cos, sin, residual, True)

        if residual is not None:
            _, h = self.norm_f.add_norm(x, residual)
        else:
            h = self.norm_f(x)
        if self.lm_proj is not None:
            h = self.lm_proj(h)
        if self.lm_norm is not None:
            h = self.lm_norm(h)
        if targets is None:
            logits = self.lm_head(h)
            if self.config.logit_softcap > 0.0:
                cap = self.config.logit_softcap
                logits = cap * torch.tanh(logits / cap)
            return logits

        h_2d = h.reshape(-1, h.size(-1))
        t_1d = targets.reshape(-1)
        out = _fused_linear_cross_entropy(
            h_2d,
            self.lm_head.weight,
            t_1d,
            chunk_size=self.config.fused_ce_chunk_size,
            return_per_token_loss=return_per_token_loss,
            logit_softcap=self.config.logit_softcap,
        )
        if return_per_token_loss:
            mean_loss, per_tok = out
            return mean_loss, per_tok.view(bsz, seqlen)
        return out


@dataclass(frozen=True)
class MatrixParamSpec:
    """Descriptor for a single hidden 2D Transformer weight matrix."""

    name: str
    param: nn.Parameter
    layer_idx: int
    role: str
    module: nn.Linear | None = field(default=None, repr=False, compare=False)

    @property
    def shape(self) -> tuple[int, int]:
        s = self.param.shape
        return (int(s[0]), int(s[1]))

    @property
    def numel(self) -> int:
        return int(self.param.numel())


@dataclass
class ParameterPartition:
    """Disjoint partition of all model parameters into 2D hidden matrices and aux params."""

    matrix_params: list[MatrixParamSpec]
    embedding_params: list[tuple[str, nn.Parameter]]
    norm_params: list[tuple[str, nn.Parameter]]

    @property
    def matrix_tensors(self) -> list[nn.Parameter]:
        return [spec.param for spec in self.matrix_params]

    @property
    def aux_tensors(self) -> list[nn.Parameter]:
        return [p for _, p in self.embedding_params] + [p for _, p in self.norm_params]

    @property
    def n_layers(self) -> int:
        if not self.matrix_params:
            return 0
        return max(spec.layer_idx for spec in self.matrix_params) + 1

    def aux_param_groups(
        self,
        lr: float,
        embed_weight_decay: float = 0.0,
    ) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        if self.embedding_params:
            groups.append(
                {
                    "params": [p for _, p in self.embedding_params],
                    "lr": lr,
                    "weight_decay": embed_weight_decay,
                    "group_name": "aux_embeddings",
                    "is_aux": True,
                }
            )
        if self.norm_params:
            groups.append(
                {
                    "params": [p for _, p in self.norm_params],
                    "lr": lr,
                    "weight_decay": 0.0,
                    "group_name": "aux_norms",
                    "is_aux": True,
                }
            )
        return groups


def unwrap_model(model: nn.Module) -> LlamaLM:
    """Unwrap DDP / torch.compile wrappers to recover the underlying LlamaLM."""
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        if hasattr(cur, "module"):
            cur = getattr(cur, "module")
        elif hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
    if not isinstance(cur, LlamaLM):
        raise TypeError(f"Expected LlamaLM after unwrapping, got {type(cur).__name__}")
    return cur


def partition_parameters(model: nn.Module) -> ParameterPartition:
    """Separate all hidden 2D weight matrices (7*L for SwiGLU, 6*L for ReLU^2) from aux params.

    Guarantees an exact, duplicate-free partition covering 100% of `model.parameters()`.
    Works identically before or after `compile_blocks()` / `DistributedDataParallel`.
    """
    lm = unwrap_model(model)
    role_order = MATRIX_ROLE_ORDER_BY_MLP[lm.config.mlp_type]
    matrix_params: list[MatrixParamSpec] = []
    embedding_params: list[tuple[str, nn.Parameter]] = []
    norm_params: list[tuple[str, nn.Parameter]] = []
    seen_ids: set[int] = set()

    def _claim(p: nn.Parameter) -> bool:
        pid = id(p)
        if pid in seen_ids:
            return False
        seen_ids.add(pid)
        return True

    if _claim(lm.tok_emb.weight):
        embedding_params.append(("tok_emb.weight", lm.tok_emb.weight))
    if lm.emb_proj is not None and _claim(lm.emb_proj.weight):
        embedding_params.append(("emb_proj.weight", lm.emb_proj.weight))
    if lm.lm_proj is not None and _claim(lm.lm_proj.weight):
        embedding_params.append(("lm_proj.weight", lm.lm_proj.weight))
    if _claim(lm.lm_head.weight):
        embedding_params.append(("lm_head.weight", lm.lm_head.weight))

    for layer_idx, block in enumerate(lm.blocks):
        orig = getattr(block, "_orig_mod", block)
        if _claim(orig.norm1.weight):
            norm_params.append((f"blocks.{layer_idx}.norm1.weight", orig.norm1.weight))
        if orig.q_norm is not None and _claim(orig.q_norm.weight):
            norm_params.append((f"blocks.{layer_idx}.q_norm.weight", orig.q_norm.weight))
        if orig.k_norm is not None and _claim(orig.k_norm.weight):
            norm_params.append((f"blocks.{layer_idx}.k_norm.weight", orig.k_norm.weight))
        if _claim(orig.norm2.weight):
            norm_params.append((f"blocks.{layer_idx}.norm2.weight", orig.norm2.weight))
        for role in role_order:
            linear = getattr(orig, role, None)
            if linear is None:
                raise AssertionError(
                    f"Expected nn.Linear for blocks.{layer_idx}.{role} (mlp_type={lm.config.mlp_type!r})"
                )
            weight = linear.weight
            if weight.ndim != 2:
                raise AssertionError(f"Expected 2D weight for blocks.{layer_idx}.{role}")
            if _claim(weight):
                matrix_params.append(
                    MatrixParamSpec(
                        name=f"blocks.{layer_idx}.{role}.weight",
                        param=weight,
                        layer_idx=layer_idx,
                        role=role,
                        module=linear,
                    )
                )

    if _claim(lm.norm_f.weight):
        norm_params.append(("norm_f.weight", lm.norm_f.weight))
    if lm.lm_norm is not None and _claim(lm.lm_norm.weight):
        norm_params.append(("lm_norm.weight", lm.lm_norm.weight))

    all_model_ids = {id(p) for p in lm.parameters()}
    if seen_ids != all_model_ids:
        missing = len(all_model_ids - seen_ids)
        extra = len(seen_ids - all_model_ids)
        raise AssertionError(
            f"Parameter partition mismatch: missing={missing}, extra={extra}"
        )

    return ParameterPartition(
        matrix_params=matrix_params,
        embedding_params=embedding_params,
        norm_params=norm_params,
    )
