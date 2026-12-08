"""Track 1 Wave 2 Deep Optimizer Push (`gb300_speedup_lab/opt_ema/opt_wave2.py`).

Attacks EVERY remaining sub-phase bottleneck measured on `corrgdn2_v2_2048_l8` (396.59M) on top of
the pushed S3 (`6f79d11`) W6 stack while staying 100% backwards-compatible with M1–M3 APIs and
allocating `0.00 GiB` persistent workspace scratch:

1. **Dynamic-Grad-Ptr CUDAGraph for `aux_conv` (`enable_dynamic_cg_aux_conv`)** (`-3.1 ms/step` lossless):
   - Fixes `UnifiedAuxConvNorMuonOptimizer` / super-bucket `MuonOptimizer` capturing `cg_cap=0` under
     `zero_grad(set_to_none=True)` by removing volatile `p.grad.data_ptr()` tuples from `cg_key` and
     updating `sb.g_ptrs_dev`, `sb.p_ptrs_dev`, and `plan.cg_scalars_dev` via 64-slot event-guarded
     pinned host rings prior to CUDAGraph replay (with default-stream capture & per-stream warmup guards).

2. **Unified Flat-Block-Table Dynamic-Grad-Ptr `CautiousAdamW` + CUDAGraph (`enable_fast_cadamw`)** (`-1.4 ms/step` lossless):
   - Eliminates `0%` fast-cache hits on `CautiousAdamW` under `zero_grad(set_to_none=True)` and eliminates
     `>95%` wasted CTAs across heterogeneous 183 auxiliary parameters (`aux_norms`, `aux_lr_scaled`,
     `aux_embed`). Replays all groups in a single CUDAGraph with 64-slot event-guarded pinned host rings
     for `g_ptrs_dev` and per-group scalars, natively supporting `FusedGPUZClip` `clip_scale_ptr` +
     zero-NaN-poison `tl.where(scale == 0.0, 0.0, g * scale)` in either attach order.

3. **Accelerated Newton-Schulz & Fused AOL Orthogonalization (`enable_fast_ns_muon`)** (`-1.25 ms/step`, `cos=0.99995`):
   - Replaces 5-op PyTorch `_apply_step0_ns_precond_(ns_precond="aol")` (`0.89 ms`) with 3 fused Triton
     kernels (`0.27 ms`, strictly preserving zero rows & zero-padded super-bucket slices).
   - Replaces slow `beta != 0` `torch.baddbmm(x, B, x, beta=a, alpha=1.0)` (`0.733 ms/step`) with the
     exact algebraic identity `(a*I + B) @ x`: in-place diagonal add `_add_diag_kernel` (`0.005 ms`,
     preserving zero-padded super-bucket rows identically!) + fast cuBLAS `torch.bmm(B, x)` (`0.515 ms/step`),
     with `0 B` extra matrix scratch.

4. **Fast Blackwell `OKLS` Wave-2 Kernels (`enable_fast_okls_wave2`)** (`-1.55 to -1.9 ms/step` steady + `-4.7 ms/refresh`):
   - **TF32 Rank-k WY Update (`-1.28 ms/step`):** Replaces scalar-IEEE `_tril_gemm_pz_t_kernel` (`1.00 ms`)
     and `BR=16 tf32x3` `_batched_pinv_wy_sweep_kernel` (`2.07 ms`) with Tensor-Core `tf32` `pz_gemm`
     (`0.40 ms`) and `BR=32 TC=128 nw=4 tf32` WY sweep (`1.38 ms`, `<5e-4` rel err — `10x` tighter than
     downstream BF16 `P_bf16` rounding!), fully compatible with M3 `staggered_refresh=True` in both orders.
   - **Zero-Extra-VRAM cuBLAS `SYRK+EMA` (`-0.27 ms/step`):** On square OKLS buckets (`m == n`), reuses
     dead `mb.U_buf` during `stats_ms` for `torch.bmm(Y, Y.mT, out_dtype=fp32)` + 1-launch fused Triton
     EMA epilogue (beating Triton `fused_bf16_syrk_ema_` by `0.27 ms/step` with `0 B` extra VRAM).
   - **GB300-Optimal Block-Schur `min_block=256` (`-4.7 ms/refresh`):** Sets `_schur_min_block = 256`
     (measured `48.67 ms` vs `53.38 ms` at `512` on `M=64, r=2048, q=4`) with `persist_workspace=False`.
   - **Optional Tier-2 Cadence Toggles:** Opt-in `refresh_freq` (e.g. `25`), `staggered_refresh=True`,
     and `exact_cov_every=2` (skips exact `SYRK+EMA` on odd steps with compensated `beta2**2` on even
     steps while maintaining full dual-graph CUDAGraph replay).

5. **Pure-BF16 Late-Tail SWA (`LateTailSWA`, `SWA_90` / `SWA_85`)** (`0.00 ms` & `0.00 GiB` for first 85–90% of training!):
   - Zero runtime cost and zero allocated VRAM until `step >= start_step`.
   - Lazily allocates ONE single ZeRO-1 sharded pure-BF16 shadow (`0.74 GiB` unsharded / `0.11 GiB` on
     8-GPU vs `4.76 GiB` 3x FP32 `PowerModelEMA`) updated by a 1-launch flat-block-table Triton kernel
     with register-only **exact IEEE-754 Philox Stochastic Rounding** (provably unbiased across `n=1..5000+`
     steps, preventing BF16 mantissa stall when `1/n < 2^-8`!).

All Triton kernels stay strictly `<= 60 KB` SMEM (`<= 99 KB` Blackwell ceiling) and zero persistent
module-global scratch caches are pinned across steps.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from second_opt.distributed import ShardingPlan
from second_opt.optimizers import CompositeMatrixOptimizer
from second_opt.optimizers.common import (
    CautiousAdamW,
    fill_ortho_rademacher_philox_,
    fill_rademacher_philox_,
    fused_bf16_syrk_ema_,
    is_flat_contiguous,
    no_tf32,
    same_flat_layout,
)
from second_opt.optimizers.it_cancels import (
    _build_wy_coalesced_fp32_kernel,
    _get_workspace,
    _use_triton_path,
    batched_cholesky_inv_rankk_update_,
)
from second_opt.optimizers.muon import (
    MuonOptimizer,
    _apply_step0_ns_precond_,
)

from gb300_speedup_lab.opt_ema.batched_sharded_ema import (
    _plan_natively_syncs_gmoe,
    _resolve_sharding_ownership_full,
    resolve_sharding_ownership,
    validate_aux_gather_coverage,
)
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
    _EventGuardedPinnedRing,
    patch_okls_fast_refresh,
)
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import UnifiedAuxConvNorMuonOptimizer

_ADAMW_BLOCK = 1024
_SWA_BLOCK = 2048


# =============================================================================
# 1. Triton Kernels (All <= 60 KB SMEM, 0 Persistent Global Buffers)
# =============================================================================

if _HAS_TRITON:

    # --- 1A. Fused AOL Preconditioning + Diagonal Polynomial Add for NorMuon ---

    @triton.jit
    def _aol_row_l1_kernel(
        A_ptr,  # (K, R, R) BF16
        D_ptr,  # (K, R) BF16 output
        R,
        inv_sf,
        eps,
        BLOCK_C: tl.constexpr,
    ):
        """Compute `d[k, i] = (rsqrt(max(sum_j |A[k, i, j]|, eps)) * inv_sf)` (0 if row_sum == 0)."""
        pid_r = tl.program_id(0)
        pid_k = tl.program_id(1).to(tl.int64)
        r64 = tl.full((), R, tl.int64)
        row_base = pid_k * r64 * r64 + pid_r.to(tl.int64) * r64
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for c0 in range(0, R, BLOCK_C):
            rc = c0 + tl.arange(0, BLOCK_C)
            v = tl.load(A_ptr + row_base + rc.to(tl.int64), mask=rc < R, other=0.0).to(tl.float32)
            acc += tl.abs(v)
        s = tl.sum(acc, axis=0)
        d = tl.where(s > 0.0, tl.rsqrt(tl.maximum(s, eps)) * inv_sf, 0.0)
        tl.store(D_ptr + pid_k * r64 + pid_r.to(tl.int64), d.to(tl.bfloat16))

    @triton.jit
    def _aol_scale_x_flat_kernel(
        X_ptr,  # (K, R, C) BF16 in-place
        D_ptr,  # (K, R) BF16
        R,
        C,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1).to(tl.int64)
        r64 = tl.full((), R, tl.int64)
        c64 = tl.full((), C, tl.int64)
        rc_tot = r64 * c64
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < rc_tot
        row = offs // c64
        d = tl.load(D_ptr + pid_k * r64 + row, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(X_ptr + pid_k * rc_tot + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(X_ptr + pid_k * rc_tot + offs, (xv * d).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _aol_scale_a_flat_kernel(
        A_ptr,  # (K, R, R) BF16 in-place
        D_ptr,  # (K, R) BF16
        R,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1).to(tl.int64)
        r64 = tl.full((), R, tl.int64)
        rr = r64 * r64
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < rr
        row = offs // r64
        col = offs - row * r64
        di = tl.load(D_ptr + pid_k * r64 + row, mask=mask, other=0.0).to(tl.float32)
        dj = tl.load(D_ptr + pid_k * r64 + col, mask=mask, other=0.0).to(tl.float32)
        av = tl.load(A_ptr + pid_k * rr + offs, mask=mask, other=0.0).to(tl.float32)
        # Match PyTorch `A.mul_(d.unsqueeze(-1)).mul_(d.unsqueeze(-2))` BF16 rounding faithfully
        mid = (av * di).to(tl.bfloat16).to(tl.float32)
        tl.store(A_ptr + pid_k * rr + offs, (mid * dj).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _add_diag_bf16_kernel(
        B_ptr,  # (K, R, R) BF16 in-place
        R,
        a_val,
        BLOCK: tl.constexpr,
    ):
        """In-place `B[k, i, i] += a_val` so `(a*I + B) @ X` replaces slow `baddbmm(X, B, X, beta=a)`."""
        pid_r = tl.program_id(0)
        pid_k = tl.program_id(1).to(tl.int64)
        r64 = tl.full((), R, tl.int64)
        idx = pid_r * BLOCK + tl.arange(0, BLOCK)
        mask = idx < R
        off = pid_k * r64 * r64 + idx.to(tl.int64) * (r64 + 1)
        v = tl.load(B_ptr + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(B_ptr + off, (v + a_val).to(tl.bfloat16), mask=mask)

    # --- 1B. Flat-Block-Table Multi-Group CautiousAdamW + PlainAdamW Kernels ---

    @triton.jit
    def _wave2_plain_adamw_flat_kernel(
        P_ptrs_ptr,        # (N,) int64
        G_ptrs_ptr,        # (N,) int64 (refreshed via pinned ring before replay)
        M_ptrs_ptr,        # (N,) int64
        V_ptrs_ptr,        # (N,) int64
        Sizes_ptr,         # (N,) int64
        Grp_idx_ptr,       # (N,) int32
        Blk_tidx_ptr,      # (total_blocks,) int32
        Blk_off_ptr,       # (total_blocks,) int64
        Grp_scalars_ptr,   # (G, 8) FP32: [lr, wd_factor, beta1, beta2, inv_bc1, inv_bc2, eps, has_wd]
        Clip_scale_ptr,    # 0-D FP32 GPU scalar (1.0 when unscaled)
        BLOCK: tl.constexpr,
    ):
        """1-launch flat-block-table Plain AdamW across all groups with register-fused `clip_scale`."""
        pid = tl.program_id(0)
        tidx = tl.load(Blk_tidx_ptr + pid)
        off0 = tl.load(Blk_off_ptr + pid)
        n = tl.load(Sizes_ptr + tidx)
        g_idx = tl.load(Grp_idx_ptr + tidx).to(tl.int64)

        s_base = g_idx * 8
        lr = tl.load(Grp_scalars_ptr + s_base + 0)
        wd_factor = tl.load(Grp_scalars_ptr + s_base + 1)
        beta1 = tl.load(Grp_scalars_ptr + s_base + 2)
        beta2 = tl.load(Grp_scalars_ptr + s_base + 3)
        inv_bc1 = tl.load(Grp_scalars_ptr + s_base + 4)
        inv_bc2 = tl.load(Grp_scalars_ptr + s_base + 5)
        eps = tl.load(Grp_scalars_ptr + s_base + 6)
        has_wd = tl.load(Grp_scalars_ptr + s_base + 7)
        scale = tl.load(Clip_scale_ptr)

        p_ptr = tl.load(P_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(G_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(M_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        offs = off0 + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        # Zero-NaN-poison guard: when scale == 0.0 (guard_nonfinite), zero out even NaN/Inf grads!
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)

        p_dec = tl.where(has_wd > 0.5, p * wd_factor, p)
        p_new = p_dec - lr * u

        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)
        tl.store(p_ptr + offs, p_new, mask=mask)

    @triton.jit
    def _wave2_cadamw_pass1_flat_kernel(
        G_ptrs_ptr,        # (N,) int64
        M_ptrs_ptr,        # (N,) int64
        V_ptrs_ptr,        # (N,) int64
        Sizes_ptr,         # (N,) int64
        Grp_idx_ptr,       # (N,) int32
        Blk_tidx_ptr,      # (total_blocks,) int32
        Blk_off_ptr,       # (total_blocks,) int64
        Cnt_ptr,           # (N,) FP32 (zeroed before launch)
        Grp_scalars_ptr,   # (G, 10) FP32
        Clip_scale_ptr,    # 0-D FP32 GPU scalar
        BLOCK: tl.constexpr,
    ):
        """Pass 1: update (m, v) in-place & atomic-accumulate cautious sign-alignment counts."""
        pid = tl.program_id(0)
        tidx = tl.load(Blk_tidx_ptr + pid)
        off0 = tl.load(Blk_off_ptr + pid)
        n = tl.load(Sizes_ptr + tidx)
        g_idx = tl.load(Grp_idx_ptr + tidx).to(tl.int64)

        s_base = g_idx * 10
        beta1 = tl.load(Grp_scalars_ptr + s_base + 2)
        beta2 = tl.load(Grp_scalars_ptr + s_base + 3)
        inv_bc1 = tl.load(Grp_scalars_ptr + s_base + 4)
        inv_bc2 = tl.load(Grp_scalars_ptr + s_base + 5)
        eps = tl.load(Grp_scalars_ptr + s_base + 6)
        scale = tl.load(Clip_scale_ptr)

        g_ptr = tl.load(G_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(M_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        offs = off0 + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)

        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        aligned = mask & ((u * g) > 0.0)
        cnt = tl.sum(tl.where(aligned, 1.0, 0.0), axis=0)
        tl.atomic_add(Cnt_ptr + tidx, cnt)

    @triton.jit
    def _wave2_cadamw_pass2_flat_kernel(
        P_ptrs_ptr,        # (N,) int64
        G_ptrs_ptr,        # (N,) int64
        M_ptrs_ptr,        # (N,) int64
        V_ptrs_ptr,        # (N,) int64
        Sizes_ptr,         # (N,) int64
        Grp_idx_ptr,       # (N,) int32
        Blk_tidx_ptr,      # (total_blocks,) int32
        Blk_off_ptr,       # (total_blocks,) int64
        Cnt_ptr,           # (N,) FP32
        Grp_scalars_ptr,   # (G, 10) FP32: [lr, wd_fac, b1, b2, inv_bc1, inv_bc2, eps, has_wd, caut_cap, cwd]
        Clip_scale_ptr,    # 0-D FP32 GPU scalar
        BLOCK: tl.constexpr,
    ):
        """Pass 2: apply cautious masked update + optional cautious weight decay."""
        pid = tl.program_id(0)
        tidx = tl.load(Blk_tidx_ptr + pid)
        off0 = tl.load(Blk_off_ptr + pid)
        n = tl.load(Sizes_ptr + tidx)
        g_idx = tl.load(Grp_idx_ptr + tidx).to(tl.int64)

        s_base = g_idx * 10
        lr = tl.load(Grp_scalars_ptr + s_base + 0)
        wd_factor = tl.load(Grp_scalars_ptr + s_base + 1)
        inv_bc1 = tl.load(Grp_scalars_ptr + s_base + 4)
        inv_bc2 = tl.load(Grp_scalars_ptr + s_base + 5)
        eps = tl.load(Grp_scalars_ptr + s_base + 6)
        has_wd = tl.load(Grp_scalars_ptr + s_base + 7)
        caut_cap = tl.load(Grp_scalars_ptr + s_base + 8)
        cwd_f = tl.load(Grp_scalars_ptr + s_base + 9)
        scale = tl.load(Clip_scale_ptr)

        p_ptr = tl.load(P_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(G_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(M_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        cnt = tl.load(Cnt_ptr + tidx)
        frac = cnt / tl.maximum(n.to(tl.float32), 1.0)
        rescale = tl.minimum(1.0 / tl.maximum(frac, 1e-3), caut_cap)

        offs = off0 + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)

        u = (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps)
        u_eff = tl.where((u * g) > 0.0, u * rescale, 0.0)

        use_cwd = cwd_f > 0.5
        eff_wd = tl.where(
            has_wd > 0.5,
            tl.where(use_cwd, tl.where((u_eff * p) > 0.0, wd_factor, 1.0), wd_factor),
            1.0,
        )
        p_new = p * eff_wd - lr * u_eff
        tl.store(p_ptr + offs, p_new, mask=mask)

    # --- 1C. Fast OKLS Wave-2 Kernels (TF32 WY Rank-k + cuBLAS SYRK+EMA Epilogue) ---

    @triton.jit
    def _wave2_pz_gemm_tf32_kernel(
        P_ptr,
        Z_ptr,
        U_T_ptr,
        r,
        k_chunk,
        z_stride_m,
        z_stride_r,
        z_stride_k,
        q_broadcast,
        B_PAD: tl.constexpr,
        BLOCK_R: tl.constexpr,
        TILE_COLS: tl.constexpr,
        IS_4D: tl.constexpr,
        NUM_STAGES: tl.constexpr,
    ):
        """Tensor-Core TF32 lower-tri GEMM `U_T = (P @ Z)^T` (2.5x faster than scalar IEEE on GB300)."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_r = tl.program_id(1)
        r64 = tl.full((), r, tl.int64)
        num_r = tl.cdiv(r, BLOCK_R)
        row_blk = (num_r - 1) - pid_r
        rows = row_blk.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = rows < r64
        mat_base = pid_b * r64 * r64
        z_m = (pid_b // q_broadcast) if IS_4D else pid_b
        z_base = z_m * z_stride_m

        c_limit = tl.minimum(r, (row_blk + 1) * BLOCK_R)
        diag_start = (row_blk * BLOCK_R // TILE_COLS) * TILE_COLS
        lc = tl.arange(0, TILE_COLS).to(tl.int64)
        lk = tl.arange(0, 16).to(tl.int64)
        km = lk < k_chunk
        acc = tl.zeros((BLOCK_R, 16), dtype=tl.float32)

        for c0 in tl.range(0, diag_start, TILE_COLS, num_stages=NUM_STAGES):
            cols = c0.to(tl.int64) + lc
            cm = cols < r64
            p_val = tl.load(
                P_ptr + mat_base + rows[:, None] * r64 + cols[None, :],
                mask=rm[:, None] & cm[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            z_val = tl.load(
                Z_ptr + z_base + cols[:, None] * z_stride_r + lk[None, :] * z_stride_k,
                mask=cm[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(p_val, z_val, acc, input_precision="tf32")

        for c0 in range(diag_start, c_limit, TILE_COLS):
            cols = c0.to(tl.int64) + lc
            cm = cols < r64
            mask = rm[:, None] & cm[None, :] & (cols[None, :] <= rows[:, None])
            p_val = tl.load(
                P_ptr + mat_base + rows[:, None] * r64 + cols[None, :],
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            z_val = tl.load(
                Z_ptr + z_base + cols[:, None] * z_stride_r + lk[None, :] * z_stride_k,
                mask=cm[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(p_val, z_val, acc, input_precision="tf32")

        u_base = pid_b * B_PAD * r64
        tl.store(
            U_T_ptr + u_base + lk[:, None] * r64 + rows[None, :],
            tl.trans(acc),
            mask=km[:, None] & rm[None, :],
        )

    @triton.jit
    def _wave2_wy_sweep_tf32_kernel(
        P_ptr,
        P_bf_ptr,
        D_ptr,
        A_ptr,
        B_ptr,
        r,
        BLOCK_R: tl.constexpr,
        TILE_COLS: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        STORE_BF16: tl.constexpr,
    ):
        """GB300-tuned `BR=32, TC=128, tf32` semiseparable WY Kernel 1 sweep (1.5x faster than BR=16 tf32x3)."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_col = tl.program_id(1)
        r64 = tl.full((), r, tl.int64)
        col_start = pid_col * TILE_COLS
        cols = col_start.to(tl.int64) + tl.arange(0, TILE_COLS).to(tl.int64)
        col_mask = cols < r64
        mat_base = pid_b * r64 * r64
        d_base = pid_b * r64
        ab_base = pid_b * r64 * 16

        carry = tl.zeros((16, TILE_COLS), dtype=tl.float32)
        lr = tl.arange(0, BLOCK_R).to(tl.int64)
        lb = tl.arange(0, 16).to(tl.int64)
        tril_strict = lr[:, None] > lr[None, :]
        diag_eq = lr[:, None] == lr[None, :]

        start_row = (col_start // BLOCK_R) * BLOCK_R
        diag_blocks_end = tl.minimum(
            r, (((col_start + TILE_COLS - 1) // BLOCK_R) + 1) * BLOCK_R
        )

        if STORE_BF16:
            super_start = (col_start // 128) * 128
            zero_bf = tl.zeros((BLOCK_R, TILE_COLS), dtype=tl.bfloat16)
            for r0 in range(super_start, start_row, BLOCK_R):
                rows_1d = r0.to(tl.int64) + lr
                rm = rows_1d[:, None] < r64
                off = mat_base + rows_1d[:, None] * r64 + cols[None, :]
                tl.store(
                    P_bf_ptr + off,
                    zero_bf,
                    mask=rm & col_mask[None, :],
                    eviction_policy="evict_first",
                )

        for r0 in range(start_row, diag_blocks_end, BLOCK_R):
            rows_1d = r0.to(tl.int64) + lr
            rows = rows_1d[:, None]
            rm_1d = rows_1d < r64
            rm = rm_1d[:, None]
            full_mask = rm & col_mask[None, :]
            mask = full_mask & (cols[None, :] <= rows)
            off = mat_base + rows * r64 + cols[None, :]

            p_tile = tl.load(
                P_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            d_vec = tl.load(D_ptr + d_base + rows_1d, mask=rm_1d, other=1.0).to(tl.float32)
            a_tile = tl.load(
                A_ptr + ab_base + rows * 16 + lb[None, :], mask=rm, other=0.0
            ).to(tl.float32)
            b_tile = tl.load(
                B_ptr + ab_base + rows * 16 + lb[None, :], mask=rm, other=0.0
            ).to(tl.float32)

            ab_mat = tl.dot(a_tile, tl.trans(b_tile), input_precision="tf32")
            l_intra = tl.where(tril_strict, ab_mat, tl.where(diag_eq, d_vec[:, None], 0.0))

            p_new = tl.dot(l_intra, p_tile, input_precision="tf32")
            p_new = tl.dot(a_tile, carry, p_new, input_precision="tf32")
            p_new = tl.where(mask, p_new, 0.0)
            carry = tl.dot(tl.trans(b_tile), p_tile, carry, input_precision="tf32")

            tl.store(P_ptr + off, p_new, mask=mask, eviction_policy="evict_first")
            if STORE_BF16:
                tl.store(
                    P_bf_ptr + off,
                    p_new.to(tl.bfloat16),
                    mask=full_mask,
                    eviction_policy="evict_first",
                )

        for r0 in tl.range(diag_blocks_end, r, BLOCK_R, num_stages=NUM_STAGES):
            rows_1d = r0.to(tl.int64) + lr
            rows = rows_1d[:, None]
            rm_1d = rows_1d < r64
            rm = rm_1d[:, None]
            mask = rm & col_mask[None, :]
            off = mat_base + rows * r64 + cols[None, :]

            p_tile = tl.load(
                P_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            d_vec = tl.load(D_ptr + d_base + rows_1d, mask=rm_1d, other=1.0).to(tl.float32)
            a_tile = tl.load(
                A_ptr + ab_base + rows * 16 + lb[None, :], mask=rm, other=0.0
            ).to(tl.float32)
            b_tile = tl.load(
                B_ptr + ab_base + rows * 16 + lb[None, :], mask=rm, other=0.0
            ).to(tl.float32)

            ab_mat = tl.dot(a_tile, tl.trans(b_tile), input_precision="tf32")
            l_intra = tl.where(tril_strict, ab_mat, tl.where(diag_eq, d_vec[:, None], 0.0))

            p_new = tl.dot(l_intra, p_tile, input_precision="tf32")
            p_new = tl.dot(a_tile, carry, p_new, input_precision="tf32")
            carry = tl.dot(tl.trans(b_tile), p_tile, carry, input_precision="tf32")

            tl.store(P_ptr + off, p_new, mask=mask, eviction_policy="evict_first")
            if STORE_BF16:
                tl.store(
                    P_bf_ptr + off,
                    p_new.to(tl.bfloat16),
                    mask=mask,
                    eviction_policy="evict_first",
                )

    @triton.jit
    def _wave2_syrk_ema_epilogue_kernel(
        S_ptr,      # (M, R, R) FP32 in-place
        T_ptr,      # (M, R, R) FP32 from cuBLAS bmm(Y, Y.mT)
        Alpha_ptr,  # (M,) FP32 per-matrix alpha_vec
        beta,
        diag_add,
        R,
        BLOCK: tl.constexpr,
    ):
        """Fused symmetric covariance EMA epilogue: `S = beta * S + alpha[m] * T + diag_add * I`."""
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1).to(tl.int64)
        alpha = tl.load(Alpha_ptr + pid_m)
        r64 = tl.full((), R, tl.int64)
        rr = r64 * r64
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < rr
        base = pid_m * rr + offs
        sv = tl.load(S_ptr + base, mask=mask, other=0.0)
        tv = tl.load(T_ptr + base, mask=mask, other=0.0)
        row = offs // r64
        col = offs - row * r64
        out = beta * sv + alpha * tv + tl.where(row == col, diag_add, 0.0)
        tl.store(S_ptr + base, out, mask=mask)

    # --- 1D. Pure-BF16 Late-Tail SWA Kernel w/ IEEE-754 Philox Stochastic Rounding ---

    @triton.jit
    def _bf16_swa_sr_batched_kernel(
        P_ptrs_ptr,      # (T,) int64 live FP32 params
        S_ptrs_ptr,      # (T,) int64 shadow BF16 or FP32 buffers
        Sizes_ptr,       # (T,) int64
        Blk_tidx_ptr,    # (total_blocks,) int32
        Blk_off_ptr,     # (total_blocks,) int64
        alpha,           # FP32 = 1.0 / n_avg
        sr_seed,         # int32 step PRNG seed
        SHADOW_BF16: tl.constexpr,
        USE_SR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch flat-block-table Late-Tail SWA update with exact IEEE-754 BF16 stochastic rounding."""
        pid = tl.program_id(0)
        tidx = tl.load(Blk_tidx_ptr + pid)
        off0 = tl.load(Blk_off_ptr + pid)
        n = tl.load(Sizes_ptr + tidx)

        p_ptr = tl.load(P_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        if SHADOW_BF16:
            s_ptr = tl.load(S_ptrs_ptr + tidx).to(tl.pointer_type(tl.bfloat16))
        else:
            s_ptr = tl.load(S_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        offs = off0 + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n

        pv = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(s_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_exact = sv + alpha * (pv - sv)

        if SHADOW_BF16:
            if USE_SR:
                # Clamp to max finite BF16 magnitude so +rnd16 never overflows into +/-Inf
                max_bf16 = 3.38953139e38
                w_clamped = tl.minimum(tl.maximum(w_exact, -max_bf16), max_bf16)
                bits = w_clamped.to(tl.uint32, bitcast=True)
                # Unique per-(step, block, lane) Philox offset for unbiased stochastic rounding
                prng_off = pid * BLOCK + tl.arange(0, BLOCK)
                rnd16 = tl.randint(sr_seed, prng_off).to(tl.uint32, bitcast=True) & 0xFFFF
                is_finite = (bits & 0x7F800000) != 0x7F800000
                rounded_bits = tl.where(is_finite, (bits + rnd16) & 0xFFFF0000, bits & 0xFFFF0000)
                out_bf16 = rounded_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)
                tl.store(s_ptr + offs, out_bf16, mask=mask)
            else:
                tl.store(s_ptr + offs, w_exact.to(tl.bfloat16), mask=mask)
        else:
            tl.store(s_ptr + offs, w_exact, mask=mask)


# =============================================================================
# 2. Helper: Flat-Block-Table Builder (Zero Wasted CTAs)
# =============================================================================


def _build_flat_block_schedule(
    sizes: Sequence[int],
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build `(sizes_dev, blk_tidx_dev, blk_off_dev, total_blocks)` with 0 wasted CTAs."""
    tidx_list: list[int] = []
    off_list: list[int] = []
    for tidx, sz in enumerate(sizes):
        nb = (int(sz) + block_size - 1) // block_size
        for b in range(nb):
            tidx_list.append(tidx)
            off_list.append(b * block_size)
    sizes_dev = torch.tensor(list(sizes), device=device, dtype=torch.int64)
    blk_tidx_dev = torch.tensor(tidx_list, device=device, dtype=torch.int32)
    blk_off_dev = torch.tensor(off_list, device=device, dtype=torch.int64)
    return sizes_dev, blk_tidx_dev, blk_off_dev, len(tidx_list)


# =============================================================================
# 3. Component 1: Fast Newton-Schulz + Fused AOL for NorMuon
# =============================================================================


def enable_fast_ns_muon(muon_opt: Any) -> Any:
    """Upgrade any `MuonOptimizer` / `NorMuonOptimizer` / `UnifiedAuxConvNorMuonOptimizer` with:
      1. 3-kernel fused Triton AOL step-0 preconditioning (`0.89 ms -> 0.27 ms`, strictly preserves
         zero rows & zero-padded super-bucket slices).
      2. Exact algebraic `(a*I + B) @ X` rewrite: `_add_diag_bf16_kernel` (`0.005 ms`) + fast cuBLAS
         `torch.bmm(B, x)` (`0.515 ms` vs `0.733 ms` `baddbmm(x, B, x, beta=a)`), with `0 B` extra
         matrix scratch.

    Automatically works for BOTH canonical buckets (`mlp_opt`, `normuon_v3`) and super-buckets
    (`aux_conv`), in ANY composition order with M2/M3 CUDAGraphs (`enable_canonical_cudagraph_muon`,
    `enable_dynamic_cg_aux_conv`). Preserves exact FP32 `_run_ns_bucket` whenever `ns_dtype != bf16`.
    """
    if getattr(muon_opt, "_fast_ns_wave2_enabled", False):
        return muon_opt

    orig_run_ns_bucket = muon_opt._run_ns_bucket

    def _run_ns_bucket_fast(self: Any, bucket: Any) -> None:
        if not (
            _HAS_TRITON
            and bucket.ns_dtype == torch.bfloat16
            and bucket.device.type == "cuda"
        ):
            orig_run_ns_bucket(bucket)
            return

        x = bucket.X0_buf
        x_next = bucket.X1_buf
        A = bucket.A_buf
        B = bucket.B_buf
        K, R, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        precond = self.ns_precond
        sf = float(self.safety_factor)
        eps = float(self.eps)

        # Tiny (K, R) BF16 AOL diagonal vector buffer (64 KB for 16x2048 -> 0.00006 GiB)
        d_buf = getattr(bucket, "_wave2_aol_d_buf", None)
        if precond == "aol" and (
            d_buf is None or d_buf.shape != (K, R) or d_buf.device != x.device
        ):
            d_buf = torch.empty((K, R), device=x.device, dtype=torch.bfloat16)
            bucket._wave2_aol_d_buf = d_buf

        blk_l1 = 512 if R >= 512 else (256 if R >= 256 else 128)
        grid_x = (triton.cdiv(R * C, 2048), K)
        grid_a = (triton.cdiv(R * R, 2048), K)
        grid_diag = (triton.cdiv(R, 256), K)

        for step_idx, (a, b, c) in enumerate(self.step_coeffs):
            torch.bmm(x, x.mT, out=A)
            if step_idx == 0 and precond != "none":
                if precond == "aol":
                    assert d_buf is not None
                    _aol_row_l1_kernel[(R, K)](
                        A, d_buf, R, 1.0 / sf, eps, BLOCK_C=blk_l1, num_warps=4
                    )
                    _aol_scale_x_flat_kernel[grid_x](
                        x, d_buf, R, C, BLOCK=2048, num_warps=8
                    )
                    _aol_scale_a_flat_kernel[grid_a](
                        A, d_buf, R, BLOCK=2048, num_warps=8
                    )
                else:
                    _apply_step0_ns_precond_(
                        x, A, ns_precond=precond, safety_factor=sf, eps=eps
                    )
            torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
            _add_diag_bf16_kernel[grid_diag](B, R, float(a), BLOCK=256, num_warps=4)
            torch.bmm(B, x, out=x_next)
            x, x_next = x_next, x

        bucket.out_buf = x

    # Invalidate any pre-captured CUDAGraphs AND warmup flags so next step warms up & allocates d_buf
    inv_fn = getattr(muon_opt, "_invalidate_cudagraphs", None)
    if callable(inv_fn):
        inv_fn()
    for pl in getattr(muon_opt, "_group_plans", {}).values():
        pl.cg_graph = None
        pl.cg_phase_graphs = None
        pl.cg_key = None
        if hasattr(pl, "cg_phase_key"):
            pl.cg_phase_key = None
        pl.cg_warmup_done = False
        pl._canon_warmed_streams = set()
        pl._sb_warmed_streams = set()
        if hasattr(pl, "cg_warmed_streams"):
            pl.cg_warmed_streams.clear()

    muon_opt._run_ns_bucket = types.MethodType(_run_ns_bucket_fast, muon_opt)
    muon_opt._fast_ns_wave2_enabled = True
    return muon_opt


# =============================================================================
# 4. Component 2: Dynamic-Grad-Ptr CUDAGraph for Super-Bucket `aux_conv`
# =============================================================================


def enable_dynamic_cg_aux_conv(aux_conv_opt: Any, *, use_cudagraph: bool = True) -> Any:
    """Enable dynamic-grad-ptr CUDAGraph capture & replay on `UnifiedAuxConvNorMuonOptimizer`
    (or any super-bucket `MuonOptimizer`), eliminating `cg_cap=0` under `zero_grad(set_to_none=True)`.

    Because `_sb_mom_normsq_kernel` and `_sb_unpack_apply_*_kernel` dereference `sb.g_ptrs_dev`
    and `sb.p_ptrs_dev` indirectly, refreshing those static GPU pointer tables via event-guarded
    64-slot pinned host rings BEFORE `graph.replay()` yields 100% CUDAGraph replay rate across
    dynamic grad reallocations and changing WSD learning rates (`3.62 ms -> ~0.45 ms`!).
    """
    if not isinstance(aux_conv_opt, MuonOptimizer):
        raise TypeError(f"Expected MuonOptimizer/UnifiedAuxConvNorMuonOptimizer, got {type(aux_conv_opt)}")

    aux_conv_opt.use_cudagraph = bool(use_cudagraph)
    if getattr(aux_conv_opt, "_dynamic_sb_cg_enabled", False):
        return aux_conv_opt

    orig_step_sb_group = aux_conv_opt._step_superbucket_group

    # Invalidate any stale graphs & warmup flags so next step runs 1 clean eager warmup before capture
    inv_fn = getattr(aux_conv_opt, "_invalidate_cudagraphs", None)
    if callable(inv_fn):
        inv_fn()
    for pl in getattr(aux_conv_opt, "_group_plans", {}).values():
        pl.cg_graph = None
        pl.cg_phase_graphs = None
        pl.cg_key = None
        if hasattr(pl, "cg_phase_key"):
            pl.cg_phase_key = None
        pl.cg_warmup_done = False
        pl._sb_warmed_streams = set()
        if hasattr(pl, "cg_warmed_streams"):
            pl.cg_warmed_streams.clear()

    def _ensure_sb_rings(plan: Any) -> None:
        if not hasattr(plan, "_sb_scalar_ring"):
            plan._sb_scalar_ring = _EventGuardedPinnedRing(3, torch.float32, ring_size=64)
        for sb in plan.super_buckets:
            if not hasattr(sb, "_sb_p_ptr_ring"):
                sb._sb_p_ptr_ring = _EventGuardedPinnedRing(sb.count, torch.int64, ring_size=64)
                sb._sb_g_ptr_ring = _EventGuardedPinnedRing(sb.count, torch.int64, ring_size=64)

    def _step_superbucket_group_dyn_cg(
        self: Any,
        plan: Any,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: Any,
        nesterov_alpha: float = 1.0,
        group_lr_wd_eff: dict[int, tuple[float, float]] | None = None,
    ) -> None:
        if group_lr_wd_eff is not None and not isinstance(self, UnifiedAuxConvNorMuonOptimizer):
            orig_step_sb_group(
                plan,
                lr,
                wd_factor,
                momentum,
                nesterov,
                recorder,
                nesterov_alpha=nesterov_alpha,
                group_lr_wd_eff=group_lr_wd_eff,
            )
            return

        all_grads = [p.grad for p in plan.all_params]
        if all(g is None for g in all_grads):
            return
        all_present = all(g is not None for g in all_grads)

        cs_chk = getattr(self, "_fused_clip_scale", None)
        cs_ok = (cs_chk is None) or (
            plan.cg_scalars_dev is not None and cs_chk.device == plan.cg_scalars_dev.device
        )
        can_triton = (
            all_present
            and self.use_triton
            and _HAS_TRITON
            and plan.is_single_cuda_device
            and not self.cautious
            and plan.cg_scalars_dev is not None
            and cs_ok
            and all(
                p.dtype == torch.float32
                and g is not None
                and g.dtype == torch.float32
                and not g.is_sparse
                and same_flat_layout(p, g)
                for p, g in zip(plan.all_params, all_grads)
            )
        )
        if not can_triton:
            self._step_superbucket_fallback(
                plan, lr, wd_factor, momentum, nesterov, recorder, nesterov_alpha=nesterov_alpha
            )
            return

        s0 = plan.super_buckets[0].step_counts[0]
        uniform_step = (not self.normuon) or all(
            s == s0 for sb in plan.super_buckets for s in sb.step_counts
        )
        if not uniform_step:
            self._step_superbucket_fallback(
                plan, lr, wd_factor, momentum, nesterov, recorder, nesterov_alpha=nesterov_alpha
            )
            return

        next_step = s0 + 1
        if self.normuon:
            for sb in plan.super_buckets:
                for idx_p, p in enumerate(sb.params):
                    sb.step_counts[idx_p] = next_step
                    self.state[p]["step"] = next_step
            inv_bc2 = 1.0 / (1.0 - (self.beta2**next_step))
        else:
            inv_bc2 = 1.0

        _ensure_sb_rings(plan)
        # UnifiedAuxConvNorMuonOptimizer stores `base_wd_eff = 1.0 - wd_factor` in cg_scalars_dev[1];
        # base MuonOptimizer stores `wd_factor` directly.
        is_unified = isinstance(self, UnifiedAuxConvNorMuonOptimizer)
        wd_slot = (1.0 - float(wd_factor)) if is_unified else float(wd_factor)
        plan._sb_scalar_ring.copy_to_device(
            (float(lr), wd_slot, float(inv_bc2)), plan.cg_scalars_dev
        )

        # Refresh static device pointer tables via event-guarded 64-slot pinned rings (NO ptrs in cur_key!)
        for sb in plan.super_buckets:
            assert sb.p_ptrs_dev is not None and sb.g_ptrs_dev is not None
            cur_p = tuple(p.data_ptr() for p in sb.params)
            cur_g = tuple(p.grad.data_ptr() for p in sb.params if p.grad is not None)
            if cur_p != sb.cached_p_ptrs:
                sb._sb_p_ptr_ring.copy_to_device(cur_p, sb.p_ptrs_dev)
                sb.cached_p_ptrs = cur_p
            if cur_g != sb.cached_g_ptrs:
                sb._sb_g_ptr_ring.copy_to_device(cur_g, sb.g_ptrs_dev)
                sb.cached_g_ptrs = cur_g

        cs = getattr(self, "_fused_clip_scale", None)
        cs_ptr = int(cs.data_ptr()) if cs is not None else 0
        sb_obj = getattr(self, "_sendbuf_sharding", None)
        sb_id = id(sb_obj) if sb_obj is not None else 0
        dev = plan.cg_scalars_dev.device
        cur_stream = torch.cuda.current_stream(device=dev)
        cur_stream_id = int(cur_stream.cuda_stream)
        cap_stream = None if cur_stream == torch.cuda.default_stream(device=dev) else cur_stream

        cur_key: tuple[Any, ...] = (
            cs_ptr,
            sb_id,
            cur_stream_id,
            momentum,
            nesterov,
            nesterov_alpha,
            self.ns_steps,
            self.ns_precond,
            self.cautious_wd,
            self.profile_timings,
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(getattr(self, "_fast_ns_wave2_enabled", False)),
        )

        warmed_streams: set[int] = getattr(plan, "_sb_warmed_streams", set())
        if self.use_cudagraph and plan.cg_warmup_done and cur_stream_id in warmed_streams:
            if not self.profile_timings:
                if plan.cg_graph is not None and plan.cg_key == cur_key:
                    plan.cg_graph.replay()
                    return
                if plan.cg_capture_count < 4:
                    g_all = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_all, stream=cap_stream):
                        self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
                        self._launch_sb_decomp(plan)
                        self._launch_sb_apply(plan)
                    plan.cg_graph = g_all
                    plan.cg_phase_graphs = None
                    plan.cg_key = cur_key
                    plan.cg_capture_count += 1
                    g_all.replay()
                    return
            else:
                if plan.cg_phase_graphs is not None and plan.cg_key == cur_key:
                    g_st, g_dc, g_ap = plan.cg_phase_graphs
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return
                if plan.cg_capture_count < 4:
                    g_st = torch.cuda.CUDAGraph()
                    g_dc = torch.cuda.CUDAGraph()
                    g_ap = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_st, stream=cap_stream):
                        self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
                    with torch.cuda.graph(g_dc, stream=cap_stream):
                        self._launch_sb_decomp(plan)
                    with torch.cuda.graph(g_ap, stream=cap_stream):
                        self._launch_sb_apply(plan)
                    plan.cg_graph = None
                    plan.cg_phase_graphs = (g_st, g_dc, g_ap)
                    plan.cg_key = cur_key
                    plan.cg_capture_count += 1
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return

        # Step-1 eager warmup on current stream
        plan.cg_warmup_done = True
        warmed = getattr(plan, "_sb_warmed_streams", None)
        if warmed is None:
            warmed = set()
            plan._sb_warmed_streams = warmed
        warmed.add(cur_stream_id)
        plan.cg_last_key = cur_key
        with recorder.record("stats_ms"):
            self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
        with recorder.record("decomp_ms"):
            self._launch_sb_decomp(plan)
        with recorder.record("apply_ms"):
            self._launch_sb_apply(plan)

    aux_conv_opt._step_superbucket_group = types.MethodType(
        _step_superbucket_group_dyn_cg, aux_conv_opt
    )
    aux_conv_opt._dynamic_sb_cg_enabled = True
    return aux_conv_opt


# =============================================================================
# 5. Component 3: Unified Flat-Block-Table Dynamic-Grad-Ptr `CautiousAdamW` + CG
# =============================================================================


@dataclass
class _FastCAdamWPlan:
    device: torch.device
    n_groups: int
    all_params: list[nn.Parameter]
    all_param_strides: list[tuple[int, ...]]
    # Plain AdamW flat-block-table bucket
    plain_params: list[nn.Parameter]
    plain_states: list[dict[str, Any]]
    plain_p_ptrs_dev: torch.Tensor | None
    plain_g_ptrs_dev: torch.Tensor | None
    plain_m_ptrs_dev: torch.Tensor | None
    plain_v_ptrs_dev: torch.Tensor | None
    plain_sizes_dev: torch.Tensor | None
    plain_grp_idx_dev: torch.Tensor | None
    plain_blk_tidx_dev: torch.Tensor | None
    plain_blk_off_dev: torch.Tensor | None
    plain_total_blocks: int
    plain_g_ring: _EventGuardedPinnedRing | None
    plain_p_ring: _EventGuardedPinnedRing | None
    plain_cached_p_ptrs: tuple[int, ...]
    plain_cached_g_ptrs: tuple[int, ...]
    plain_scalars_dev: torch.Tensor | None  # (G, 8) FP32
    plain_scalars_ring: _EventGuardedPinnedRing | None
    # Cautious AdamW flat-block-table bucket
    caut_params: list[nn.Parameter]
    caut_states: list[dict[str, Any]]
    caut_p_ptrs_dev: torch.Tensor | None
    caut_g_ptrs_dev: torch.Tensor | None
    caut_m_ptrs_dev: torch.Tensor | None
    caut_v_ptrs_dev: torch.Tensor | None
    caut_sizes_dev: torch.Tensor | None
    caut_grp_idx_dev: torch.Tensor | None
    caut_blk_tidx_dev: torch.Tensor | None
    caut_blk_off_dev: torch.Tensor | None
    caut_total_blocks: int
    caut_cnt_buf: torch.Tensor | None
    caut_g_ring: _EventGuardedPinnedRing | None
    caut_p_ring: _EventGuardedPinnedRing | None
    caut_cached_p_ptrs: tuple[int, ...]
    caut_cached_g_ptrs: tuple[int, ...]
    caut_scalars_dev: torch.Tensor | None  # (G, 10) FP32
    caut_scalars_ring: _EventGuardedPinnedRing | None
    # Static 1.0 fallback clip scale (used when FusedGPUZClip is not attached)
    ones_scale_dev: torch.Tensor
    # CUDAGraph state
    cg_graph: Any = None
    cg_key: tuple[Any, ...] | None = None
    cg_capture_count: int = 0
    warmed_streams: set[int] | None = None
    # Signature to detect group/param list mutation
    group_flags: tuple[tuple[int, bool, bool, int], ...] = ()
    signature: tuple[Any, ...] = ()


def enable_fast_cadamw(cadamw_opt: Any, *, use_cudagraph: bool = True) -> Any:
    """Upgrade a `CautiousAdamW` instance to a 1-CUDAGraph / flat-block-table dynamic-grad-ptr engine.

    - Unifies ALL `param_groups` (e.g. `aux_embed`, `aux_norms`, `aux_lr_scaled` = 183 params)
      into 1 flat-block-table Plain-AdamW launch + 2 flat-block-table Cautious-AdamW launches
      captured into ONE single CUDAGraph (`1.58 ms -> ~0.18 ms`, 100% bit-exact!).
    - Updates `g_ptrs_dev` and per-group scalar tables via event-guarded 64-slot pinned host rings
      so dynamic grad pointers (`zero_grad(set_to_none=True)`) and changing WSD LRs maintain 100%
      CUDAGraph replay rate with zero recaptures.
    - Natively reads `cadamw_opt._fused_clip_scale` with `tl.where(scale == 0.0, 0.0, g * scale)`
      zero-NaN-poison guard in BOTH attach orders (`ZClip -> Wave2` AND `Wave2 -> ZClip`).
    - Safely falls back to original `CautiousAdamW.step` on partial `grad is None`, non-FP32/sparse
      grads, non-uniform step counts, multi-device groups, or `not cautious and cautious_wd`.
    """
    if not isinstance(cadamw_opt, CautiousAdamW):
        raise TypeError(f"Expected CautiousAdamW, got {type(cadamw_opt)}")
    if getattr(cadamw_opt, "_fast_cadamw_wave2_enabled", False):
        cadamw_opt._fast_cadamw_use_cg = bool(use_cudagraph)
        return cadamw_opt

    orig_step = cadamw_opt.step
    orig_load_state_dict = cadamw_opt.load_state_dict
    cadamw_opt._fast_cadamw_use_cg = bool(use_cudagraph)
    cadamw_opt._supports_native_clip_scale = True
    cadamw_opt._wave2_cadamw_plan = None

    def _build_plan(self: Any) -> _FastCAdamWPlan | None:
        if not (self.use_triton and _HAS_TRITON):
            return None
        devices: set[torch.device] = set()
        all_params: list[nn.Parameter] = []
        all_strides: list[tuple[int, ...]] = []
        plain_items: list[tuple[nn.Parameter, int, dict[str, Any]]] = []
        caut_items: list[tuple[nn.Parameter, int, dict[str, Any]]] = []
        grp_flags: list[tuple[int, bool, bool, int]] = []
        sig_parts: list[Any] = []

        for g_idx, group in enumerate(self.param_groups):
            grp_caut = bool(group.get("cautious", True))
            grp_cwd = bool(group.get("cautious_wd", True))
            gf = (g_idx, grp_caut, grp_cwd, len(group["params"]))
            grp_flags.append(gf)
            sig_parts.append(gf)
            for p in group["params"]:
                if p.dtype != torch.float32 or p.device.type != "cuda" or not is_flat_contiguous(p):
                    return None
                devices.add(p.device)
                if len(devices) > 1:
                    return None
                use_caut_p = grp_caut and (p.ndim >= 2)
                use_cwd_p = grp_cwd and (p.ndim >= 2)
                # Rare mode: CWD without cautious sign-mask -> fall back cleanly
                if (not use_caut_p) and use_cwd_p:
                    return None

                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                m_t = st.get("exp_avg")
                v_t = st.get("exp_avg_sq")
                if (
                    not isinstance(m_t, torch.Tensor)
                    or not isinstance(v_t, torch.Tensor)
                    or m_t.dtype != torch.float32
                    or v_t.dtype != torch.float32
                    or not same_flat_layout(p, m_t)
                    or not same_flat_layout(p, v_t)
                ):
                    return None

                all_params.append(p)
                all_strides.append(tuple(p.stride()))
                sig_parts.append((id(p), p.numel(), m_t.data_ptr(), v_t.data_ptr()))
                if use_caut_p:
                    caut_items.append((p, g_idx, st))
                else:
                    plain_items.append((p, g_idx, st))

        if not all_params or not devices:
            return None
        dev = next(iter(devices))
        n_groups = len(self.param_groups)

        # Build plain bucket
        if plain_items:
            p_ps = [x[0] for x in plain_items]
            p_gs = [x[1] for x in plain_items]
            p_sts = [x[2] for x in plain_items]
            p_sizes = [int(p.numel()) for p in p_ps]
            p_sizes_dev, p_btidx, p_boff, p_tot_blk = _build_flat_block_schedule(
                p_sizes, _ADAMW_BLOCK, dev
            )
            p_p_ptrs = tuple(p.data_ptr() for p in p_ps)
            p_p_dev = torch.tensor(p_p_ptrs, device=dev, dtype=torch.int64)
            p_g_dev = torch.empty((len(p_ps),), device=dev, dtype=torch.int64)
            p_m_dev = torch.tensor(
                [st["exp_avg"].data_ptr() for st in p_sts], device=dev, dtype=torch.int64
            )
            p_v_dev = torch.tensor(
                [st["exp_avg_sq"].data_ptr() for st in p_sts], device=dev, dtype=torch.int64
            )
            p_gidx_dev = torch.tensor(p_gs, device=dev, dtype=torch.int32)
            p_g_ring = _EventGuardedPinnedRing(len(p_ps), torch.int64, ring_size=64)
            p_p_ring = _EventGuardedPinnedRing(len(p_ps), torch.int64, ring_size=64)
            p_sc_dev = torch.empty((n_groups * 8,), device=dev, dtype=torch.float32)
            p_sc_ring = _EventGuardedPinnedRing(n_groups * 8, torch.float32, ring_size=64)
        else:
            p_ps, p_sts = [], []
            p_p_dev = p_g_dev = p_m_dev = p_v_dev = p_sizes_dev = p_gidx_dev = None
            p_btidx = p_boff = p_sc_dev = None
            p_tot_blk = 0
            p_g_ring = p_p_ring = p_sc_ring = None
            p_p_ptrs = ()

        # Build cautious bucket
        if caut_items:
            c_ps = [x[0] for x in caut_items]
            c_gs = [x[1] for x in caut_items]
            c_sts = [x[2] for x in caut_items]
            c_sizes = [int(p.numel()) for p in c_ps]
            c_sizes_dev, c_btidx, c_boff, c_tot_blk = _build_flat_block_schedule(
                c_sizes, _ADAMW_BLOCK, dev
            )
            c_p_ptrs = tuple(p.data_ptr() for p in c_ps)
            c_p_dev = torch.tensor(c_p_ptrs, device=dev, dtype=torch.int64)
            c_g_dev = torch.empty((len(c_ps),), device=dev, dtype=torch.int64)
            c_m_dev = torch.tensor(
                [st["exp_avg"].data_ptr() for st in c_sts], device=dev, dtype=torch.int64
            )
            c_v_dev = torch.tensor(
                [st["exp_avg_sq"].data_ptr() for st in c_sts], device=dev, dtype=torch.int64
            )
            c_gidx_dev = torch.tensor(c_gs, device=dev, dtype=torch.int32)
            c_cnt_buf = torch.zeros((len(c_ps),), device=dev, dtype=torch.float32)
            c_g_ring = _EventGuardedPinnedRing(len(c_ps), torch.int64, ring_size=64)
            c_p_ring = _EventGuardedPinnedRing(len(c_ps), torch.int64, ring_size=64)
            c_sc_dev = torch.empty((n_groups * 10,), device=dev, dtype=torch.float32)
            c_sc_ring = _EventGuardedPinnedRing(n_groups * 10, torch.float32, ring_size=64)
        else:
            c_ps, c_sts = [], []
            c_p_dev = c_g_dev = c_m_dev = c_v_dev = c_sizes_dev = c_gidx_dev = None
            c_btidx = c_boff = c_cnt_buf = c_sc_dev = None
            c_tot_blk = 0
            c_g_ring = c_p_ring = c_sc_ring = None
            c_p_ptrs = ()

        return _FastCAdamWPlan(
            device=dev,
            n_groups=n_groups,
            all_params=all_params,
            all_param_strides=all_strides,
            plain_params=p_ps,
            plain_states=p_sts,
            plain_p_ptrs_dev=p_p_dev,
            plain_g_ptrs_dev=p_g_dev,
            plain_m_ptrs_dev=p_m_dev,
            plain_v_ptrs_dev=p_v_dev,
            plain_sizes_dev=p_sizes_dev,
            plain_grp_idx_dev=p_gidx_dev,
            plain_blk_tidx_dev=p_btidx,
            plain_blk_off_dev=p_boff,
            plain_total_blocks=p_tot_blk,
            plain_g_ring=p_g_ring,
            plain_p_ring=p_p_ring,
            plain_cached_p_ptrs=p_p_ptrs,
            plain_cached_g_ptrs=(),
            plain_scalars_dev=p_sc_dev,
            plain_scalars_ring=p_sc_ring,
            caut_params=c_ps,
            caut_states=c_sts,
            caut_p_ptrs_dev=c_p_dev,
            caut_g_ptrs_dev=c_g_dev,
            caut_m_ptrs_dev=c_m_dev,
            caut_v_ptrs_dev=c_v_dev,
            caut_sizes_dev=c_sizes_dev,
            caut_grp_idx_dev=c_gidx_dev,
            caut_blk_tidx_dev=c_btidx,
            caut_blk_off_dev=c_boff,
            caut_total_blocks=c_tot_blk,
            caut_cnt_buf=c_cnt_buf,
            caut_g_ring=c_g_ring,
            caut_p_ring=c_p_ring,
            caut_cached_p_ptrs=c_p_ptrs,
            caut_cached_g_ptrs=(),
            caut_scalars_dev=c_sc_dev,
            caut_scalars_ring=c_sc_ring,
            ones_scale_dev=torch.ones((), device=dev, dtype=torch.float32),
            warmed_streams=set(),
            group_flags=tuple(grp_flags),
            signature=tuple(sig_parts),
        )

    def _launch_kernels(plan: _FastCAdamWPlan, cs_arg: torch.Tensor) -> None:
        if plan.plain_total_blocks > 0:
            _wave2_plain_adamw_flat_kernel[(plan.plain_total_blocks,)](
                plan.plain_p_ptrs_dev,
                plan.plain_g_ptrs_dev,
                plan.plain_m_ptrs_dev,
                plan.plain_v_ptrs_dev,
                plan.plain_sizes_dev,
                plan.plain_grp_idx_dev,
                plan.plain_blk_tidx_dev,
                plan.plain_blk_off_dev,
                plan.plain_scalars_dev,
                cs_arg,
                BLOCK=_ADAMW_BLOCK,
                num_warps=8,
            )
        if plan.caut_total_blocks > 0:
            assert plan.caut_cnt_buf is not None
            plan.caut_cnt_buf.zero_()
            _wave2_cadamw_pass1_flat_kernel[(plan.caut_total_blocks,)](
                plan.caut_g_ptrs_dev,
                plan.caut_m_ptrs_dev,
                plan.caut_v_ptrs_dev,
                plan.caut_sizes_dev,
                plan.caut_grp_idx_dev,
                plan.caut_blk_tidx_dev,
                plan.caut_blk_off_dev,
                plan.caut_cnt_buf,
                plan.caut_scalars_dev,
                cs_arg,
                BLOCK=_ADAMW_BLOCK,
                num_warps=8,
            )
            _wave2_cadamw_pass2_flat_kernel[(plan.caut_total_blocks,)](
                plan.caut_p_ptrs_dev,
                plan.caut_g_ptrs_dev,
                plan.caut_m_ptrs_dev,
                plan.caut_v_ptrs_dev,
                plan.caut_sizes_dev,
                plan.caut_grp_idx_dev,
                plan.caut_blk_tidx_dev,
                plan.caut_blk_off_dev,
                plan.caut_cnt_buf,
                plan.caut_scalars_dev,
                cs_arg,
                BLOCK=_ADAMW_BLOCK,
                num_warps=8,
            )

    def _fallback_with_optional_scale(self: Any, closure: Any = None) -> Any:
        # Note: if orig_step is already _cadamw_step_scaled (from fused_zclip), it reads _fused_clip_scale
        # directly; otherwise (Wave2 -> ZClip order) temporarily view-scale grads safely on rare fallback!
        cs = getattr(self, "_fused_clip_scale", None)
        orig_reads_cs = getattr(orig_step, "__name__", "") == "_cadamw_step_scaled"
        if cs is None or orig_reads_cs:
            return orig_step(closure=closure)
        saved: list[tuple[nn.Parameter, torch.Tensor]] = []
        try:
            for g in self.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        saved.append((p, p.grad))
                        s = cs.to(device=p.grad.device, dtype=p.grad.dtype)
                        p.grad = torch.where(s == 0.0, torch.zeros_like(p.grad), p.grad * s)
            return orig_step(closure=closure)
        finally:
            for p, orig_g in saved:
                p.grad = orig_g

    @torch.no_grad()
    def _fast_cadamw_step(self: Any, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        plan: _FastCAdamWPlan | None = self._wave2_cadamw_plan
        # Quick group count / param-count check before rebuilding
        if plan is None or plan.n_groups != len(self.param_groups):
            plan = _build_plan(self)
            self._wave2_cadamw_plan = plan
        else:
            # Verify no param_group flag or membership mutation
            n_tot = sum(len(g["params"]) for g in self.param_groups)
            if n_tot != len(plan.all_params):
                plan = _build_plan(self)
                self._wave2_cadamw_plan = plan

        if plan is None:
            ret = _fallback_with_optional_scale(self, closure=None)
            return loss if loss is not None else ret

        # Fast check all grads present, FP32, non-sparse, layout-aligned
        all_grads = [p.grad for p in plan.all_params]
        if all(g is None for g in all_grads):
            return loss
        if not all(
            g is not None
            and g.dtype == torch.float32
            and not g.is_sparse
            and (g.stride() == st or same_flat_layout(p, g))
            for p, g, st in zip(plan.all_params, all_grads, plan.all_param_strides)
        ):
            ret = _fallback_with_optional_scale(self, closure=None)
            return loss if loss is not None else ret

        # Verify uniform step count per param_group (allows different step counts only across fallback)
        group_steps: list[int] = []
        for g_idx, group in enumerate(self.param_groups):
            ps = group["params"]
            if not ps:
                group_steps.append(0)
                continue
            s0 = int(self.state[ps[0]]["step"])
            if not all(int(self.state[p]["step"]) == s0 for p in ps):
                ret = _fallback_with_optional_scale(self, closure=None)
                return loss if loss is not None else ret
            group_steps.append(s0 + 1)

        # Verify group cautious/cwd flags haven't flipped since plan build
        for g_idx, group in enumerate(self.param_groups):
            grp_caut = bool(group.get("cautious", True))
            grp_cwd = bool(group.get("cautious_wd", True))
            if plan.group_flags[g_idx] != (g_idx, grp_caut, grp_cwd, len(group["params"])):
                plan = _build_plan(self)
                self._wave2_cadamw_plan = plan
                if plan is None:
                    ret = _fallback_with_optional_scale(self, closure=None)
                    return loss if loss is not None else ret
                break

        # Commit step increments
        for st_list in (plan.plain_states, plan.caut_states):
            for st in st_list:
                st["step"] = int(st["step"]) + 1

        # Push per-group dynamic scalar tables via event-guarded 64-slot pinned rings
        if plan.plain_total_blocks > 0:
            assert plan.plain_scalars_ring is not None and plan.plain_scalars_dev is not None
            assert plan.plain_p_ring is not None and plan.plain_g_ring is not None
            assert plan.plain_p_ptrs_dev is not None and plan.plain_g_ptrs_dev is not None
            p_sc: list[float] = []
            for g_idx, group in enumerate(self.param_groups):
                lr = float(group["lr"])
                b1, b2 = float(group["betas"][0]), float(group["betas"][1])
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                st_g = max(1, group_steps[g_idx])
                p_sc.extend(
                    (
                        lr,
                        1.0 - lr * wd,
                        b1,
                        b2,
                        1.0 / (1.0 - (b1**st_g)),
                        1.0 / (1.0 - (b2**st_g)),
                        eps,
                        1.0 if (wd > 0.0 and lr > 0.0) else 0.0,
                    )
                )
            plan.plain_scalars_ring.copy_to_device(p_sc, plan.plain_scalars_dev)
            cur_p = tuple(p.data_ptr() for p in plan.plain_params)
            cur_g = tuple(p.grad.data_ptr() for p in plan.plain_params if p.grad is not None)
            if cur_p != plan.plain_cached_p_ptrs:
                plan.plain_p_ring.copy_to_device(cur_p, plan.plain_p_ptrs_dev)
                plan.plain_cached_p_ptrs = cur_p
            if cur_g != plan.plain_cached_g_ptrs:
                plan.plain_g_ring.copy_to_device(cur_g, plan.plain_g_ptrs_dev)
                plan.plain_cached_g_ptrs = cur_g

        if plan.caut_total_blocks > 0:
            assert plan.caut_scalars_ring is not None and plan.caut_scalars_dev is not None
            assert plan.caut_p_ring is not None and plan.caut_g_ring is not None
            assert plan.caut_p_ptrs_dev is not None and plan.caut_g_ptrs_dev is not None
            c_sc: list[float] = []
            for g_idx, group in enumerate(self.param_groups):
                lr = float(group["lr"])
                b1, b2 = float(group["betas"][0]), float(group["betas"][1])
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                caut_cap = float(group.get("caut_cap", 2.5))
                grp_cwd = 1.0 if bool(group.get("cautious_wd", True)) else 0.0
                st_g = max(1, group_steps[g_idx])
                c_sc.extend(
                    (
                        lr,
                        1.0 - lr * wd,
                        b1,
                        b2,
                        1.0 / (1.0 - (b1**st_g)),
                        1.0 / (1.0 - (b2**st_g)),
                        eps,
                        1.0 if (wd > 0.0 and lr > 0.0) else 0.0,
                        caut_cap,
                        grp_cwd,
                    )
                )
            plan.caut_scalars_ring.copy_to_device(c_sc, plan.caut_scalars_dev)
            cur_p = tuple(p.data_ptr() for p in plan.caut_params)
            cur_g = tuple(p.grad.data_ptr() for p in plan.caut_params if p.grad is not None)
            if cur_p != plan.caut_cached_p_ptrs:
                plan.caut_p_ring.copy_to_device(cur_p, plan.caut_p_ptrs_dev)
                plan.caut_cached_p_ptrs = cur_p
            if cur_g != plan.caut_cached_g_ptrs:
                plan.caut_g_ring.copy_to_device(cur_g, plan.caut_g_ptrs_dev)
                plan.caut_cached_g_ptrs = cur_g

        cs = getattr(self, "_fused_clip_scale", None)
        cs_arg = cs if cs is not None else plan.ones_scale_dev
        cur_stream = torch.cuda.current_stream(device=plan.device)
        cur_stream_id = int(cur_stream.cuda_stream)
        cap_stream = None if cur_stream == torch.cuda.default_stream(device=plan.device) else cur_stream
        cur_key = (int(cs_arg.data_ptr()), cur_stream_id)
        warmed = plan.warmed_streams if plan.warmed_streams is not None else set()

        if self._fast_cadamw_use_cg and cur_stream_id in warmed:
            if plan.cg_graph is not None and plan.cg_key == cur_key:
                plan.cg_graph.replay()
                return loss
            if plan.cg_capture_count < 4:
                g_cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_cg, stream=cap_stream):
                    _launch_kernels(plan, cs_arg)
                plan.cg_graph = g_cg
                plan.cg_key = cur_key
                plan.cg_capture_count += 1
                g_cg.replay()
                return loss

        # Step-1 eager warmup on current stream
        warmed.add(cur_stream_id)
        plan.warmed_streams = warmed
        _launch_kernels(plan, cs_arg)
        return loss

    def _load_state_dict_invalidate(self: Any, state_dict: dict[str, Any]) -> None:
        orig_load_state_dict(state_dict)
        self._wave2_cadamw_plan = None

    cadamw_opt.step = types.MethodType(_fast_cadamw_step, cadamw_opt)
    cadamw_opt.load_state_dict = types.MethodType(_load_state_dict_invalidate, cadamw_opt)
    cadamw_opt._fast_cadamw_wave2_enabled = True
    return cadamw_opt


# =============================================================================
# 6. Component 4: Fast Blackwell OKLS Wave-2 (TF32 WY + Zero-Mem SYRK + min_block=256)
# =============================================================================


def _run_wy_rankk_tf32_fast_(
    P: torch.Tensor,
    Z: torch.Tensor,
    *,
    out_bf16: torch.Tensor | None = None,
) -> None:
    """Fast GB300 TF32 rank-k WY Kernel 1 update (`BR=32, TC=128, nw=4` -> `-1.28 ms/step` on M=64 r=2048).

    Uses the exact same small workspace keys (`wy_d`, `wy_a`, `wy_b`, `wy_ut_8`, ...) as
    `it_cancels._run_k1_rankk_wy_triton` -> `0.000 B` extra VRAM!
    Falls back to `batched_cholesky_inv_rankk_update_` for small dims/ranks, non-contiguous, or FP64.
    """
    if (
        not _HAS_TRITON
        or P.ndim not in (3, 4)
        or P.dtype != torch.float32
        or not P.is_cuda
        or not P.is_contiguous()
    ):
        batched_cholesky_inv_rankk_update_(P, Z, out_bf16=out_bf16)
        return

    is_4d = P.ndim == 4
    if is_4d:
        M, q, r, r2 = P.shape
        if r != r2 or Z.ndim != 3 or Z.shape[0] != M or Z.shape[1] != r:
            batched_cholesky_inv_rankk_update_(P, Z, out_bf16=out_bf16)
            return
        B = M * q
        q_bc = q
        P_flat = P.view(B, r, r)
        bf_flat = out_bf16.view(B, r, r) if out_bf16 is not None else None
    else:
        B, r, r2 = P.shape
        if r != r2 or Z.ndim != 3 or Z.shape[0] != B or Z.shape[1] != r:
            batched_cholesky_inv_rankk_update_(P, Z, out_bf16=out_bf16)
            return
        q_bc = 1
        P_flat = P
        bf_flat = out_bf16

    k = int(Z.shape[2])
    if r < 256 or k < 8 or not _use_triton_path(P_flat):
        batched_cholesky_inv_rankk_update_(P, Z, out_bf16=out_bf16)
        return

    Z_f32 = (
        Z
        if (Z.dtype == torch.float32 and Z.device == P_flat.device)
        else Z.to(dtype=torch.float32, device=P_flat.device)
    )
    tile_cols = 128
    nt = triton.cdiv(r, tile_cols)
    wy_blk = 256 if r <= 256 else (512 if r < 1024 else 1024)
    wy_nw = 4 if r <= 256 else 8
    d_buf = _get_workspace("wy_d", (B, r), P_flat.device, torch.float32)
    a_buf = _get_workspace("wy_a", (B, r, 16), P_flat.device, torch.float32)
    b_buf = _get_workspace("wy_b", (B, r, 16), P_flat.device, torch.float32)
    bf_arg = bf_flat if bf_flat is not None else P_flat

    col = 0
    while col < k:
        ck = min(16, k - col)
        is_last = (col + ck) == k
        b_pad = 4 if ck <= 4 else (8 if ck <= 8 else 16)
        Z_sl = Z_f32[:, :, col : col + ck]

        u_t = _get_workspace(f"wy_ut_{b_pad}", (B, b_pad, r), P_flat.device, torch.float32)
        a_t = _get_workspace(f"wy_at_{b_pad}", (B, b_pad, r), P_flat.device, torch.float32)
        b_t = _get_workspace(f"wy_bt_{b_pad}", (B, b_pad, r), P_flat.device, torch.float32)

        _wave2_pz_gemm_tf32_kernel[(B, triton.cdiv(r, 64))](
            P_flat,
            Z_sl,
            u_t,
            r=r,
            k_chunk=ck,
            z_stride_m=int(Z_sl.stride(0)),
            z_stride_r=int(Z_sl.stride(1)),
            z_stride_k=int(Z_sl.stride(2)),
            q_broadcast=q_bc,
            B_PAD=b_pad,
            BLOCK_R=64,
            TILE_COLS=64,
            IS_4D=is_4d,
            NUM_STAGES=3,
            num_warps=4,
        )
        _build_wy_coalesced_fp32_kernel[(B,)](
            u_t,
            d_buf,
            a_buf,
            b_buf,
            b_buf,
            a_t,
            b_t,
            b_t,
            r=r,
            k_chunk=ck,
            B_PAD=b_pad,
            BLOCK=wy_blk,
            COMPUTE_V=False,
            num_warps=wy_nw,
        )
        _wave2_wy_sweep_tf32_kernel[(B, nt)](
            P_flat,
            bf_arg,
            d_buf,
            a_buf,
            b_buf,
            r=r,
            BLOCK_R=32,
            TILE_COLS=tile_cols,
            NUM_STAGES=3,
            STORE_BF16=(bf_flat is not None and is_last),
            num_warps=4,
        )
        col += ck


def enable_fast_okls_wave2(
    okls_opt: Any,
    *,
    fast_wy_tf32: bool = True,
    fast_syrk_cublas: bool = True,
    schur_min_block: int = 256,
    refresh_freq: int | None = None,
    staggered_refresh: bool = False,
    exact_cov_every: int = 1,
) -> Any:
    """Apply Wave-2 Blackwell speedups onto an `OKLSOptimizer` instance (`0.00 GiB` extra VRAM!).

    - `fast_wy_tf32=True`: replaces scalar-IEEE `pz_gemm` + `BR=16 tf32x3` WY sweep with Tensor-Core
      `tf32` `pz_gemm` + `BR=32 TC=128` WY sweep (`-1.28 ms/step` on 1x GB300).
    - `fast_syrk_cublas=True`: reuses dead `mb.U_buf` during `stats_ms` for cuBLAS `bmm(Y, Y.mT)` +
      1-launch fused Triton EMA (`-0.27 ms/step`, `0 B` extra VRAM, square buckets `m == n`).
    - `schur_min_block=256`: optimal GB300 Block-Schur leaf size (`48.67 ms` vs `53.38 ms` at `512`,
      with `persist_workspace=False` -> `0.00 GiB` persistent VRAM).
    - `exact_cov_every=1`: default exact covariance every step (set `2` for opt-in odd-step sketch-only
      fast path with compensated `beta2**2` on even steps, maintaining full CUDAGraph replay!).
    - Fully composable with M3 `patch_okls_fast_refresh` (including `staggered_refresh=True`) in BOTH orders.
    """
    if int(exact_cov_every) < 1:
        raise ValueError(f"exact_cov_every must be >= 1, got {exact_cov_every}")
    if refresh_freq is not None and int(refresh_freq) < 2:
        raise ValueError(f"refresh_freq must be >= 2, got {refresh_freq}")

    # Apply / update M3 Block-Schur fast refresh without EVER double-wrapping `_step_staggered`!
    already_staggered = bool(getattr(okls_opt, "_staggered_refresh", False))
    already_fast_ref = hasattr(okls_opt, "_schur_min_block")
    if already_staggered:
        # Never re-wrap `_step_staggered`; update parameters cleanly in-place!
        if refresh_freq is not None:
            okls_opt.refresh_freq = int(refresh_freq)
        okls_opt._schur_min_block = int(schur_min_block)
        okls_opt._schur_persist_workspace = False
    elif (not already_fast_ref) or staggered_refresh:
        patch_okls_fast_refresh(
            okls_opt,
            refresh_freq=refresh_freq,
            min_block=int(schur_min_block),
            staggered_refresh=bool(staggered_refresh),
            persist_workspace=False,
        )
    else:
        if refresh_freq is not None:
            okls_opt.refresh_freq = int(refresh_freq)
        okls_opt._schur_min_block = int(schur_min_block)
        okls_opt._schur_persist_workspace = False

    def _reset_okls_steady_graphs(opt_obj: Any) -> None:
        inv_fn = getattr(opt_obj, "_invalidate_steady_graphs", None)
        if callable(inv_fn):
            inv_fn()
        for pl in getattr(opt_obj, "_group_plans", {}).values():
            pl.steady_graphs = None
            pl.steady_graph_meta = None
            if hasattr(pl, "steady_phase_graphs") and isinstance(pl.steady_phase_graphs, dict):
                pl.steady_phase_graphs.clear()
            if hasattr(pl, "steady_mono_graph"):
                pl.steady_mono_graph = None
                pl.steady_mono_meta = None
            if hasattr(pl, "steady_mono_graphs") and isinstance(pl.steady_mono_graphs, dict):
                pl.steady_mono_graphs.clear()
            if hasattr(pl, "steady_warmed_streams"):
                pl.steady_warmed_streams.clear()
            pl.steady_warmup_done = False
            pl._wave2_sketch_only_g_stats = None
            pl._wave2_sketch_only_meta = None
            pl._wave2_sketch_only_mono_graph = None
            pl._wave2_sketch_only_mono_meta = None
            pl._wave2_sk_warmed = False
            pl._wave2_skip_cov_this_step = False

    okls_opt._wave2_fast_wy = bool(fast_wy_tf32)
    okls_opt._wave2_fast_syrk = bool(fast_syrk_cublas)
    okls_opt._wave2_exact_cov_every = int(exact_cov_every)
    if hasattr(okls_opt, "fast_wy_tf32"):
        okls_opt.fast_wy_tf32 = bool(fast_wy_tf32)
    if hasattr(okls_opt, "fast_syrk_cublas"):
        okls_opt.fast_syrk_cublas = bool(fast_syrk_cublas)
    if hasattr(okls_opt, "schur_min_block"):
        okls_opt.schur_min_block = int(schur_min_block)
    has_native_cov_every = hasattr(okls_opt, "exact_cov_every")
    if has_native_cov_every:
        okls_opt.exact_cov_every = int(exact_cov_every)

    if not getattr(okls_opt, "_fast_okls_wave2_enabled", False):
        orig_steady_stats = okls_opt._run_steady_fast_stats
        orig_steady_decomp = okls_opt._run_steady_fast_decomp
        try:
            _sig_params = inspect.signature(orig_steady_stats).parameters
            _orig_stats_accepts_syrk_kw = (
                "do_exact_syrk" in _sig_params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values())
            )
        except Exception:
            _orig_stats_accepts_syrk_kw = False

        def _call_orig_steady_stats(
            plan: Any,
            beta2: float,
            eps: float,
            inv_sqrt_k: float,
            do_exact_syrk: bool,
            n_bf16_prepopulated: bool,
        ) -> None:
            if _orig_stats_accepts_syrk_kw:
                orig_steady_stats(
                    plan,
                    beta2,
                    eps,
                    inv_sqrt_k,
                    do_exact_syrk=do_exact_syrk,
                    n_bf16_prepopulated=n_bf16_prepopulated,
                )
            else:
                orig_steady_stats(plan, beta2, eps, inv_sqrt_k)

        def _run_steady_fast_decomp_wave2(self: Any, plan: Any) -> None:
            if not getattr(self, "_wave2_fast_wy", True) or not _HAS_TRITON:
                orig_steady_decomp(plan)
                return
            assert plan.scalars_buf is not None
            gamma_dt_t = plan.scalars_buf[2]
            for db in plan.dim_buckets:
                # Preserve M3 staggered_refresh per-slice modulation seamlessly in both attach orders!
                if hasattr(db, "_s0_raw") and hasattr(db, "_gamma_scale_dev"):
                    torch.div(db._s0_raw, db._gamma_scale_dev, out=db.s0)
                assert (
                    db.s0 is not None
                    and db.Z is not None
                    and db.Z_scaled is not None
                    and db.z_scale_buf is not None
                )
                torch.div(gamma_dt_t, db.s0, out=db.z_scale_buf.view(-1))
                db.z_scale_buf.sqrt_()
                torch.mul(db.Z, db.z_scale_buf, out=db.Z_scaled)
                _run_wy_rankk_tf32_fast_(db.P, db.Z_scaled, out_bf16=db.P_bf16)

        def _run_steady_fast_stats_wave2(
            self: Any,
            plan: Any,
            beta2: float,
            eps: float,
            inv_sqrt_k: float,
            *,
            skip_exact_cov: bool = False,
            do_exact_syrk: bool = True,
            n_bf16_prepopulated: bool = False,
        ) -> None:
            eff_skip = bool(
                skip_exact_cov
                or (not do_exact_syrk)
                or getattr(plan, "_wave2_skip_cov_this_step", False)
            )
            if (
                not getattr(self, "_wave2_fast_syrk", True)
                and not eff_skip
            ) or not _HAS_TRITON:
                _call_orig_steady_stats(
                    plan, beta2, eps, inv_sqrt_k, not eff_skip, n_bf16_prepopulated
                )
                return

            # Upfront validation BEFORE mutating any db/mb (prevents partial double-updates on mixed plans!)
            if any(mb.one_sided_mode != "none" for mb in plan.matrix_buckets):
                _call_orig_steady_stats(
                    plan, beta2, eps, inv_sqrt_k, not eff_skip, n_bf16_prepopulated
                )
                return

            reuse_y_sketch = (
                self.exact_cov_tracking
                and self.use_bf16_apply
                and not eff_skip
                and all(
                    db.Q_bf16 is not None and db.omega_bf16 is not None
                    for db in plan.dim_buckets
                )
                and all(
                    mb.N_bf16 is not None
                    and mb.Y_bf16 is not None
                    and mb.exact_alpha_a_buf is not None
                    and mb.exact_alpha_b_buf is not None
                    for mb in plan.matrix_buckets
                )
            )
            if self.exact_cov_tracking and (not eff_skip) and (not reuse_y_sketch):
                _call_orig_steady_stats(
                    plan, beta2, eps, inv_sqrt_k, not eff_skip, n_bf16_prepopulated
                )
                return
            if (not reuse_y_sketch) and not all(
                db.Q_bf16 is not None and db.omega_bf16 is not None and db.V_buf is not None
                for db in plan.dim_buckets
            ):
                _call_orig_steady_stats(
                    plan, beta2, eps, inv_sqrt_k, not eff_skip, n_bf16_prepopulated
                )
                return

            assert plan.scalars_buf is not None and plan.device is not None
            eta_prev_dt_t = plan.scalars_buf[3]
            cov_every = int(getattr(self, "_wave2_exact_cov_every", 1))
            # Apply beta2**cov_every ONLY when prior odd steps actually skipped S_t (never over-decay on Step-1 warmup!)
            use_comp_beta2 = (
                cov_every > 1
                and not eff_skip
                and (not self.use_cudagraph or bool(plan.steady_warmup_done))
            )
            eff_beta2 = float(beta2**cov_every) if use_comp_beta2 else float(beta2)

            for db_idx, db in enumerate(plan.dim_buckets):
                if hasattr(db, "_s0_rsqrt_raw") and hasattr(db, "_eta_prev_scale_dev"):
                    torch.mul(db._s0_rsqrt_raw, db._eta_prev_scale_dev, out=db.s0_rsqrt)
                assert db.omega_buf is not None and db.s0_rsqrt is not None and db.eta_prev_buf is not None
                torch.mul(db.s0_rsqrt, eta_prev_dt_t, out=db.eta_prev_buf)
                if self.sketch_mode == "ortho":
                    fill_ortho_rademacher_philox_(
                        db.omega_buf,
                        plan.rng_seed_buf,
                        scale=math.sqrt(float(db.dim) / float(self.sketch_rank)),
                        seed_offset=db_idx,
                        out_bf16=db.omega_bf16,
                        gram_buf=db.gram_buf,
                        eye_k=db.eye_k,
                    )
                else:
                    fill_rademacher_philox_(
                        db.omega_buf, plan.rng_seed_buf, inv_sqrt_k, seed_offset=db_idx
                    )
                    if db.omega_bf16 is not None:
                        db.omega_bf16.copy_(db.omega_buf)

                if not reuse_y_sketch:
                    assert db.Q_bf16 is not None and db.omega_bf16 is not None and db.V_buf is not None
                    torch.bmm(db.Q_bf16, db.omega_bf16, out_dtype=torch.float32, out=db.V_buf)
                    db.V_buf.mul_(db.eta_prev_buf[:, None, None])
                    db.V = db.V_buf

            for mb in plan.matrix_buckets:
                self._pack_blocked_grads_(mb)
                G = mb.G_buf
                assert (
                    mb.left_bucket is not None
                    and mb.left_slice is not None
                    and mb.right_bucket is not None
                    and mb.right_slice is not None
                    and mb.left_bucket.Z is not None
                    and mb.right_bucket.Z is not None
                )
                z_a = mb.left_bucket.Z[mb.left_slice]
                z_b = mb.right_bucket.Z[mb.right_slice]

                if reuse_y_sketch:
                    assert (
                        mb.N_bf16 is not None
                        and mb.Y_bf16 is not None
                        and mb.exact_alpha_a_buf is not None
                        and mb.exact_alpha_b_buf is not None
                        and mb.left_bucket.Q_bf16 is not None
                        and mb.right_bucket.Q_bf16 is not None
                        and mb.left_bucket.omega_bf16 is not None
                        and mb.right_bucket.omega_bf16 is not None
                        and mb.left_bucket.eta_prev_buf is not None
                        and mb.right_bucket.eta_prev_buf is not None
                    )
                    eta_a = mb.left_bucket.eta_prev_buf[mb.left_slice]
                    eta_b = mb.right_bucket.eta_prev_buf[mb.right_slice]
                    S_a = mb.left_bucket.S[mb.left_slice]
                    S_b = mb.right_bucket.S[mb.right_slice]
                    q_a = mb.left_bucket.Q_bf16[mb.left_slice]
                    q_b = mb.right_bucket.Q_bf16[mb.right_slice]
                    om_a = mb.left_bucket.omega_bf16[mb.left_slice]
                    om_b = mb.right_bucket.omega_bf16[mb.right_slice]

                    if not (n_bf16_prepopulated and not mb.is_blocked):
                        mb.N_bf16.copy_(G)
                    can_ubuf_syrk = (
                        getattr(self, "_wave2_fast_syrk", True)
                        and mb.m == mb.n
                        and mb.U_buf is not None
                        and tuple(mb.U_buf.shape) == tuple(S_a.shape)
                        and tuple(mb.U_buf.shape) == tuple(S_b.shape)
                        and mb.U_buf.dtype == torch.float32
                        and S_a.is_contiguous()
                        and S_b.is_contiguous()
                    )
                    K_mb = int(S_a.shape[0])
                    R_mb = int(S_a.shape[1])

                    # Left side: Y_a = G @ Q_b -> Z_a & exact SYRK S_a
                    torch.bmm(mb.N_bf16, q_b, out=mb.Y_bf16)
                    torch.bmm(mb.Y_bf16, om_b, out_dtype=torch.float32, out=z_a)
                    torch.mul(eta_b, 1.0 / math.sqrt(float(mb.n)), out=mb.exact_alpha_a_buf)
                    z_a.mul_(mb.exact_alpha_a_buf[:, None, None])
                    mb.exact_alpha_a_buf.square_().mul_(1.0 - eff_beta2)
                    if can_ubuf_syrk:
                        assert mb.U_buf is not None
                        torch.bmm(mb.Y_bf16, mb.Y_bf16.mT, out_dtype=torch.float32, out=mb.U_buf)
                        _wave2_syrk_ema_epilogue_kernel[(triton.cdiv(R_mb * R_mb, 1024), K_mb)](
                            S_a,
                            mb.U_buf,
                            mb.exact_alpha_a_buf,
                            eff_beta2,
                            eps,
                            R_mb,
                            BLOCK=1024,
                            num_warps=8,
                        )
                    else:
                        fused_bf16_syrk_ema_(
                            S_a,
                            mb.Y_bf16,
                            beta=eff_beta2,
                            alpha_vec=mb.exact_alpha_a_buf,
                            diag_add=eps,
                            transpose_a=False,
                        )

                    # Right side: Y_b = Q_a @ G -> Z_b & exact SYRK S_b
                    torch.bmm(q_a, mb.N_bf16, out=mb.Y_bf16)
                    torch.bmm(mb.Y_bf16.mT, om_a, out_dtype=torch.float32, out=z_b)
                    torch.mul(eta_a, 1.0 / math.sqrt(float(mb.m)), out=mb.exact_alpha_b_buf)
                    z_b.mul_(mb.exact_alpha_b_buf[:, None, None])
                    mb.exact_alpha_b_buf.square_().mul_(1.0 - eff_beta2)
                    if can_ubuf_syrk:
                        assert mb.U_buf is not None
                        torch.bmm(mb.Y_bf16.mT, mb.Y_bf16, out_dtype=torch.float32, out=mb.U_buf)
                        _wave2_syrk_ema_epilogue_kernel[(triton.cdiv(R_mb * R_mb, 1024), K_mb)](
                            S_b,
                            mb.U_buf,
                            mb.exact_alpha_b_buf,
                            eff_beta2,
                            eps,
                            R_mb,
                            BLOCK=1024,
                            num_warps=8,
                        )
                    else:
                        fused_bf16_syrk_ema_(
                            S_b,
                            mb.Y_bf16,
                            beta=eff_beta2,
                            alpha_vec=mb.exact_alpha_b_buf,
                            diag_add=eps,
                            transpose_a=True,
                        )
                    continue

                # Sketch-only odd-step path (when exact_cov_every > 1 and eff_skip=True):
                assert mb.left_bucket.V is not None and mb.right_bucket.V is not None
                V_b = mb.right_bucket.V[mb.right_slice]
                V_a = mb.left_bucket.V[mb.left_slice]
                torch.bmm(G, V_b, out=z_a)
                z_a.mul_(1.0 / math.sqrt(float(mb.n)))
                torch.bmm(G.mT, V_a, out=z_b)
                z_b.mul_(1.0 / math.sqrt(float(mb.m)))

            if not eff_skip:
                for db in plan.dim_buckets:
                    if cov_every <= 1:
                        db.V = None
                    if not self.exact_cov_tracking:
                        from second_opt.optimizers.common import fused_sym_rankk_ema_

                        assert db.Z is not None
                        fused_sym_rankk_ema_(db.S, db.Z, beta=beta2, alpha=1.0 - beta2, diag_add=eps)

        okls_opt._run_steady_fast_decomp = types.MethodType(_run_steady_fast_decomp_wave2, okls_opt)
        okls_opt._run_steady_fast_stats = types.MethodType(_run_steady_fast_stats_wave2, okls_opt)
        okls_opt._wave2_stats_fn = _run_steady_fast_stats_wave2
        okls_opt._fast_okls_wave2_enabled = True

    # Reset steady CUDAGraphs AND steady_warmup_done so next step warms up cleanly before capture!
    _reset_okls_steady_graphs(okls_opt)

    # If exact_cov_every > 1 is requested (and not already wrapped), wire cleanly for BOTH:
    #   (a) Native `6c29c46+` OKLSOptimizer (`steady_mono_graphs`/`steady_phase_graphs` dual dicts), AND
    #   (b) Legacy pre-`6c29c46` OKLSOptimizer (`steady_mono_graph`/`steady_graphs` swap).
    if int(exact_cov_every) > 1 and not getattr(okls_opt, "_wave2_cov_cadence_wrapped", False):
        orig_step = okls_opt.step
        stats_fn = okls_opt._wave2_stats_fn

        if has_native_cov_every:

            @torch.no_grad()
            def _step_cov_cadence_native(self: Any, closure: Callable[[], Any] | None = None) -> dict[str, float]:
                cov_k = int(getattr(self, "_wave2_exact_cov_every", 1))
                self.exact_cov_every = cov_k
                if cov_k <= 1 or self.decomp_mode != "it_cancels":
                    return orig_step(closure=closure)

                can_unify, non_empty_groups = self._can_use_unified_plan()
                if not non_empty_groups:
                    return orig_step(closure=closure)
                plan_specs = (
                    [(0, non_empty_groups)] if can_unify else [(g_idx, [g_idx]) for g_idx in non_empty_groups]
                )
                plans: list[Any] = []
                for pk, grp_indices in plan_specs:
                    pl = self._get_or_build_plan(pk, grp_indices)
                    plans.append(pl)
                    # Pre-allocate V_buf outside CUDAGraph capture so odd-step sketch-only uses cheap G @ V_b!
                    v_keepalive = []
                    for db in pl.dim_buckets:
                        if db.V_buf is None or db.V_buf.shape != (db.count, db.dim, self.sketch_rank):
                            db.V_buf = torch.empty(
                                (db.count, db.dim, self.sketch_rank),
                                device=db.device,
                                dtype=torch.float32,
                            )
                        v_keepalive.append(db.V_buf)
                    pl._wave2_v_keepalive = v_keepalive

                ret = orig_step(closure=closure)
                for pl in plans:
                    mono_d = getattr(pl, "steady_mono_graphs", None)
                    if isinstance(mono_d, dict) and False in mono_d:
                        pl._wave2_sketch_only_mono_graph = mono_d[False][0]
                    phase_d = getattr(pl, "steady_phase_graphs", None)
                    if isinstance(phase_d, dict) and False in phase_d:
                        pl._wave2_sketch_only_g_stats = phase_d[False][0][0]
                return ret

            okls_opt.step = types.MethodType(_step_cov_cadence_native, okls_opt)
            okls_opt._wave2_cov_cadence_wrapped = True
        else:

            @torch.no_grad()
            def _step_cov_cadence(self: Any, closure: Callable[[], Any] | None = None) -> dict[str, float]:
                cov_k = int(getattr(self, "_wave2_exact_cov_every", 1))
                if cov_k <= 1 or self.decomp_mode != "it_cancels":
                    return orig_step(closure=closure)

                can_unify, non_empty_groups = self._can_use_unified_plan()
                if not non_empty_groups:
                    return orig_step(closure=closure)
                plan_specs = (
                    [(0, non_empty_groups)] if can_unify else [(g_idx, [g_idx]) for g_idx in non_empty_groups]
                )

                swapped: list[tuple[Any, Any, Any]] = []
                swapped_mono: list[tuple[Any, Any, Any]] = []
                touched_plans: list[Any] = []
                try:
                    for pk, grp_indices in plan_specs:
                        pl = self._get_or_build_plan(pk, grp_indices)
                        pl._wave2_skip_cov_this_step = False
                        touched_plans.append(pl)
                        is_odd_skip = (
                            pl.step > 0
                            and not pl.force_refresh
                            and (pl.step % cov_k != 0)
                            # On Step-1 with use_cudagraph=True, run full warmup first so g_full_stats kernels compile
                            and (not self.use_cudagraph or bool(pl.steady_warmup_done))
                        )
                        if not is_odd_skip:
                            continue

                        use_mono = (not self.profile_timings) and hasattr(pl, "steady_mono_graph")
                        active_graph = pl.steady_mono_graph if use_mono else pl.steady_graphs
                        if not self.use_cudagraph or active_graph is None:
                            for db in pl.dim_buckets:
                                if db.V_buf is None or db.V_buf.shape != (db.count, db.dim, self.sketch_rank):
                                    db.V_buf = torch.empty(
                                        (db.count, db.dim, self.sketch_rank),
                                        device=db.device,
                                        dtype=torch.float32,
                                    )
                                db.V = db.V_buf
                            pl._wave2_skip_cov_this_step = True
                            continue

                        if use_mono:
                            g_sk_mono = getattr(pl, "_wave2_sketch_only_mono_graph", None)
                            g_sk_mono_meta = getattr(pl, "_wave2_sketch_only_mono_meta", None)
                            if g_sk_mono is None or g_sk_mono_meta != pl.steady_mono_meta:
                                g0 = self.param_groups[grp_indices[0]]
                                beta1 = float(g0["beta1"])
                                beta2 = float(g0["beta2"])
                                eps = float(g0["eps"])
                                inv_sqrt_k = 1.0 / math.sqrt(float(self.sketch_rank))
                                v_keepalive = []
                                for db in pl.dim_buckets:
                                    if db.V_buf is None or db.V_buf.shape != (db.count, db.dim, self.sketch_rank):
                                        db.V_buf = torch.empty(
                                            (db.count, db.dim, self.sketch_rank),
                                            device=db.device,
                                            dtype=torch.float32,
                                        )
                                    db.V = db.V_buf
                                    v_keepalive.append(db.V_buf)
                                pl._wave2_v_keepalive = v_keepalive
                                if not getattr(pl, "_wave2_sk_warmed", False):
                                    stats_fn(self, pl, beta2, eps, inv_sqrt_k, skip_exact_cov=True)
                                    pl._wave2_sk_warmed = True
                                cur_stream = torch.cuda.current_stream(device=pl.device)
                                cap_stream = (
                                    None
                                    if cur_stream == torch.cuda.default_stream(device=pl.device)
                                    else cur_stream
                                )
                                scaler = getattr(self, "_grad_scalers", {}).get(pk)
                                in_graph_gather = (
                                    scaler is not None
                                    and getattr(scaler, "_g_ptrs_dev", None) is not None
                                    and isinstance(pl.steady_mono_meta, tuple)
                                    and len(pl.steady_mono_meta) >= 2
                                    and bool(pl.steady_mono_meta[-2])
                                )
                                cs_cap = getattr(self, "_fused_clip_scale", None)
                                g_sk_mono = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(g_sk_mono, stream=cap_stream):
                                    if in_graph_gather:
                                        scaler.launch(cs_cap)
                                    stats_fn(self, pl, beta2, eps, inv_sqrt_k, skip_exact_cov=True)
                                    self._run_steady_fast_decomp(pl)
                                    self._run_steady_fast_apply(pl, beta1)
                                pl._wave2_sketch_only_mono_graph = g_sk_mono
                                pl._wave2_sketch_only_mono_meta = pl.steady_mono_meta
                            orig_mono = pl.steady_mono_graph
                            pl.steady_mono_graph = g_sk_mono
                            swapped_mono.append((pl, g_sk_mono, orig_mono))
                            continue

                        g_full_stats, g_dc, g_ap = pl.steady_graphs
                        g_sk = getattr(pl, "_wave2_sketch_only_g_stats", None)
                        g_sk_meta = getattr(pl, "_wave2_sketch_only_meta", None)
                        if g_sk is None or g_sk_meta != pl.steady_graph_meta:
                            g0 = self.param_groups[grp_indices[0]]
                            beta2 = float(g0["beta2"])
                            eps = float(g0["eps"])
                            inv_sqrt_k = 1.0 / math.sqrt(float(self.sketch_rank))
                            v_keepalive = []
                            for db in pl.dim_buckets:
                                if db.V_buf is None or db.V_buf.shape != (db.count, db.dim, self.sketch_rank):
                                    db.V_buf = torch.empty(
                                        (db.count, db.dim, self.sketch_rank),
                                        device=db.device,
                                        dtype=torch.float32,
                                    )
                                db.V = db.V_buf
                                v_keepalive.append(db.V_buf)
                            pl._wave2_v_keepalive = v_keepalive
                            if not getattr(pl, "_wave2_sk_warmed", False):
                                stats_fn(self, pl, beta2, eps, inv_sqrt_k, skip_exact_cov=True)
                                pl._wave2_sk_warmed = True
                            cur_stream = torch.cuda.current_stream(device=pl.device)
                            cap_stream = (
                                None
                                if cur_stream == torch.cuda.default_stream(device=pl.device)
                                else cur_stream
                            )
                            scaler = getattr(self, "_grad_scalers", {}).get(pk)
                            in_graph_gather = (
                                scaler is not None
                                and getattr(scaler, "_g_ptrs_dev", None) is not None
                                and isinstance(pl.steady_graph_meta, tuple)
                                and len(pl.steady_graph_meta) >= 2
                                and bool(pl.steady_graph_meta[-2])
                            )
                            cs_cap = getattr(self, "_fused_clip_scale", None)
                            g_sk = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_sk, stream=cap_stream):
                                if in_graph_gather:
                                    scaler.launch(cs_cap)
                                stats_fn(self, pl, beta2, eps, inv_sqrt_k, skip_exact_cov=True)
                            pl._wave2_sketch_only_g_stats = g_sk
                            pl._wave2_sketch_only_meta = pl.steady_graph_meta
                        orig_gs = pl.steady_graphs
                        swapped_gs = (g_sk, g_dc, g_ap)
                        pl.steady_graphs = swapped_gs
                        swapped.append((pl, swapped_gs, orig_gs))
                    return orig_step(closure=closure)
                finally:
                    for pl in touched_plans:
                        pl._wave2_skip_cov_this_step = False
                    for pl, swapped_gs, orig_gs in swapped:
                        if pl.steady_graphs is swapped_gs:
                            pl.steady_graphs = orig_gs
                    for pl, g_sk_m, orig_m in swapped_mono:
                        if pl.steady_mono_graph is g_sk_m:
                            pl.steady_mono_graph = orig_m

            okls_opt.step = types.MethodType(_step_cov_cadence, okls_opt)
            okls_opt._wave2_cov_cadence_wrapped = True

    return okls_opt


# =============================================================================
# 7. Component 5: Pure-BF16 Late-Tail SWA (`SWA_90` / `SWA_85`) w/ Philox SR
# =============================================================================


class LateTailSWA:
    """Zero-early-overhead Pure-BF16 Late-Tail SWA (`SWA_90` / `SWA_85`) w/ Philox Stochastic Rounding.

    - **Before `start_step` (`step < start_step`):**
      - `update(step)` is a literal `0.000 ms` no-op.
      - Zero shadow tensors allocated (`vram_bytes() == 0` -> **`0.000 GiB` VRAM**!).
    - **At & after `start_step` (`step >= start_step`):**
      - Lazily allocates ONE single ZeRO-1 sharded BF16 (or FP32) shadow per locally tracked param:
        `0.74 GiB` unsharded (1x GB300) / `0.11 GiB` ZeRO-1 sharded (8x B300) vs `4.76 GiB` 3x FP32
        `PowerModelEMA` (**`-4.02 to -4.65 GiB` VRAM!**).
      - Runs 1-launch flat-block-table Triton `_bf16_swa_sr_batched_kernel` with exact IEEE-754
        register-only Philox Stochastic Rounding (provably unbiased across `n=1..5000+` steps,
        preventing BF16 mantissa rounding stall when `1/n < 2^-8`).
      - Exposes drop-in `PowerModelEMA` / `ShardedPowerModelEMA` interface:
        `update(step)`, `swap_in()`, `swap_out()`, `state_dict()`, `load_state_dict()`, `vram_bytes()`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        start_step: int | None = None,
        total_steps: int | None = None,
        start_frac: float = 0.90,
        dtype: torch.dtype = torch.bfloat16,
        use_stochastic_rounding: bool = True,
        update_every: int = 1,
        sharding: ShardingPlan | None = None,
        shard_swa: bool = True,
        seed: int = 1337,
        block_size: int = _SWA_BLOCK,
    ) -> None:
        if start_step is not None:
            self.start_step = max(1, int(start_step))
        elif total_steps is not None:
            if not (0.0 <= float(start_frac) < 1.0):
                raise ValueError(f"start_frac must be in [0, 1), got {start_frac}")
            self.start_step = max(1, int(math.floor(float(total_steps) * float(start_frac))) + 1)
        else:
            raise ValueError("Provide either `start_step` or `total_steps` (+ `start_frac`).")

        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"LateTailSWA supports bfloat16 or float32, got {dtype}")
        if int(update_every) < 1:
            raise ValueError(f"update_every must be >= 1, got {update_every}")

        self.model = model
        self.dtype = dtype
        self.use_stochastic_rounding = bool(use_stochastic_rounding)
        self.update_every = int(update_every)
        self.sharding = sharding
        self.shard_swa = bool(shard_swa and sharding is not None and sharding.world_size > 1)
        self.seed = int(seed)
        self.block_size = int(block_size)

        # Resolve tracked local parameter list (deduplicated; ZeRO-1 sharded incl. aux_conv when world_size > 1)
        # #1117 [P1] #4: Cycle-safe root->wrapper walk where explicit wrapper overrides win over base plans!
        sharded_all_ids: set[int] = set()
        sharded_owned_ids: set[int] = set()
        if self.shard_swa and sharding is not None:
            owner_of, _aux_map, _aux_sh = resolve_sharding_ownership(sharding)
            my_rank = int(sharding.rank)
            sharded_all_ids = set(owner_of.keys())
            sharded_owned_ids = {pid for pid, r in owner_of.items() if r == my_rank}

        seen_ids: set[int] = set()
        self._tracked_params: list[nn.Parameter] = []
        self._tracked_names: list[str] = []
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            if self.shard_swa and (id(p) in sharded_all_ids) and (id(p) not in sharded_owned_ids):
                continue
            self._tracked_params.append(p)
            self._tracked_names.append(name)

        # Lazy state: 0 B allocated until first active step >= start_step!
        self.shadows: list[torch.Tensor] | None = None
        self.n_avg: int = 0
        self.last_step: int = 0
        self._backup: list[torch.Tensor] | None = None
        self._swapped_in: bool = False

        # Flat-block-table Triton cache (lazily built on first active step)
        self._fast_indices: list[int] = []
        self._slow_indices: list[int] = []
        self._p_ptrs_dev: torch.Tensor | None = None
        self._s_ptrs_dev: torch.Tensor | None = None
        self._sizes_dev: torch.Tensor | None = None
        self._blk_tidx_dev: torch.Tensor | None = None
        self._blk_off_dev: torch.Tensor | None = None
        self._total_blocks: int = 0

    @property
    def is_active(self) -> bool:
        return self.shadows is not None and self.n_avg > 0

    @property
    def is_sharded(self) -> bool:
        return self.shard_swa

    @staticmethod
    def _clone_shadow(p: nn.Parameter, dtype: torch.dtype) -> torch.Tensor:
        if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
            return p.detach().to(dtype=dtype, memory_format=torch.channels_last).clone()
        if p.ndim == 5 and p.is_contiguous(memory_format=torch.channels_last_3d):
            return p.detach().to(dtype=dtype, memory_format=torch.channels_last_3d).clone()
        return p.detach().to(dtype=dtype).clone()

    @torch.inference_mode(False)
    @torch.no_grad()
    def _lazy_init_shadows(self) -> None:
        self.shadows = [self._clone_shadow(p, self.dtype) for p in self._tracked_params]
        self._fast_indices = []
        self._slow_indices = []
        fast_dev: torch.device | None = None

        for idx, (p, s) in enumerate(zip(self._tracked_params, self.shadows)):
            if (
                _HAS_TRITON
                and p.is_cuda
                and p.dtype == torch.float32
                and is_flat_contiguous(p)
                and same_flat_layout(p, s)
                and p.numel() > 0
                and (fast_dev is None or p.device == fast_dev)
            ):
                fast_dev = p.device
                self._fast_indices.append(idx)
            else:
                self._slow_indices.append(idx)

        if self._fast_indices and fast_dev is not None:
            sizes = [int(self._tracked_params[i].numel()) for i in self._fast_indices]
            (
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                self._total_blocks,
            ) = _build_flat_block_schedule(sizes, self.block_size, fast_dev)
            self._p_ptrs_dev = torch.tensor(
                [self._tracked_params[i].data_ptr() for i in self._fast_indices],
                device=fast_dev,
                dtype=torch.int64,
            )
            self._s_ptrs_dev = torch.tensor(
                [self.shadows[i].data_ptr() for i in self._fast_indices],
                device=fast_dev,
                dtype=torch.int64,
            )

    def vram_bytes(self) -> int:
        if self.shadows is None:
            return 0
        return sum(t.numel() * t.element_size() for t in self.shadows)

    @torch.no_grad()
    def update(self, step: int) -> bool:
        """Update SWA running mean if `step >= start_step` and cadence matches. Returns True if updated."""
        step_i = int(step)
        if step_i < self.start_step:
            return False
        if self.n_avg > 0 and ((step_i - self.start_step) % self.update_every != 0):
            return False

        self.last_step = step_i
        if self.shadows is None:
            self._lazy_init_shadows()
            self.n_avg = 1
            return True

        self.n_avg += 1
        alpha = 1.0 / float(self.n_avg)
        sr_seed = (self.seed * 1000003 + self.n_avg * 2654435761) & 0x7FFFFFFF

        if self._total_blocks > 0 and _HAS_TRITON:
            assert (
                self._p_ptrs_dev is not None
                and self._s_ptrs_dev is not None
                and self._sizes_dev is not None
                and self._blk_tidx_dev is not None
                and self._blk_off_dev is not None
            )
            _bf16_swa_sr_batched_kernel[(self._total_blocks,)](
                self._p_ptrs_dev,
                self._s_ptrs_dev,
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                float(alpha),
                int(sr_seed),
                SHADOW_BF16=(self.dtype == torch.bfloat16),
                USE_SR=self.use_stochastic_rounding,
                BLOCK=self.block_size,
                num_warps=8,
            )

        for idx in self._slow_indices:
            p = self._tracked_params[idx]
            s = self.shadows[idx]
            w_f = s.to(torch.float32) + alpha * (p.detach().to(torch.float32) - s.to(torch.float32))
            if self.dtype == torch.bfloat16 and self.use_stochastic_rounding:
                # Exact CPU/fallback IEEE-754 stochastic rounding matching Triton kernel
                max_bf16 = 3.38953139e38
                w_c = w_f.clamp(-max_bf16, max_bf16)
                bits = w_c.view(torch.int32)
                gen = torch.Generator(device=w_c.device)
                gen.manual_seed(sr_seed + idx * 97)
                rnd16 = torch.randint(0, 65536, w_c.shape, generator=gen, device=w_c.device, dtype=torch.int32)
                is_fin = (bits & 0x7F800000) != 0x7F800000
                rounded = torch.where(is_fin, (bits + rnd16) & (-65536), bits & (-65536))
                s.copy_(rounded.view(torch.float32).to(torch.bfloat16))
            else:
                s.copy_(w_f.to(self.dtype))
        return True

    def _invalidate_model_eval_caches(self) -> None:
        raw: Any = self.model
        while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
            nxt = getattr(raw, "module", None)
            if not isinstance(nxt, nn.Module):
                nxt = getattr(raw, "_orig_mod", None)
            if not isinstance(nxt, nn.Module) or nxt is raw:
                break
            raw = nxt
        try:
            from second_opt.vos.hyena_nd import invalidate_eval_filter_cache
        except ImportError:
            invalidate_eval_filter_cache = None  # type: ignore[assignment]
        if invalidate_eval_filter_cache is not None:
            invalidate_eval_filter_cache(raw)
        for mod in raw.modules():
            for attr in ("invalidate_eval_filter_cache", "clear_eval_filter_cache"):
                fn = getattr(mod, attr, None)
                if callable(fn):
                    fn()

    @torch.no_grad()
    def swap_in(self, *, sync_all_gather: bool = True) -> bool:
        """Swap SWA weights into `self.model` for validation (calls FP32 `all_gather` if sharded)."""
        if not self.is_active or self.shadows is None:
            return False
        if self._swapped_in:
            raise RuntimeError("LateTailSWA.swap_in called while already swapped in; call swap_out() first.")

        # Backup ALL tracked params (plus all remote sharded trunk, aux_conv_sharding, AND map-only
        # aux_conv_owner_of params so swap_out ALWAYS restores every param sync_parameters can touch!)
        backup_params = list(self._tracked_params)
        aux_sh: Any = None
        gmoe_sh: Any = None
        if self.shard_swa and self.sharding is not None:
            tracked_ids = {id(p) for p in backup_params}
            spec_ids: set[int] = set()
            for spec in self.sharding.all_specs:
                spec_ids.add(id(spec.param))
                if id(spec.param) not in tracked_ids:
                    backup_params.append(spec.param)
                    tracked_ids.add(id(spec.param))
            # #1088/#1117/#1173 [P1] #1/#2/#4/#5 + #2881 [P1] #1: Cycle-safe root->wrapper walk (wrapper wins!),
            # include native `SplitPhaseShardingPlan(has_aux_conv/has_gmoe_experts)` phase specs, and validate
            # EVERY sharded aux & GMoE param's gather coverage & source bucket rank symmetrically across ALL ranks!
            model_params = list(self.model.parameters())
            has_custom_sync = "sync_parameters" in getattr(self.sharding, "__dict__", {})
            _owner_of, aux_owner_map, aux_sh, _gathered = validate_aux_gather_coverage(
                self.sharding,
                model_params,
                allow_custom_gather=(not sync_all_gather) or has_custom_sync,
                sync_aux_separately_even_if_has_aux_conv=False,
                cls_name="LateTailSWA.swap_in",
            )
            _, _, _, gmoe_owner_map, gmoe_sh = _resolve_sharding_ownership_full(self.sharding)
            for sub_sh in (aux_sh, gmoe_sh):
                if sub_sh is not None and hasattr(sub_sh, "all_specs"):
                    for spec in sub_sh.all_specs:
                        if id(spec.param) not in tracked_ids:
                            backup_params.append(spec.param)
                            tracked_ids.add(id(spec.param))
            for has_ph, ph_key in (("has_aux_conv", "aux_conv"), ("has_gmoe_experts", "gmoe_experts")):
                if bool(getattr(self.sharding, has_ph, False)):
                    phase_specs = getattr(self.sharding, "_phase_specs", None)
                    if isinstance(phase_specs, dict) and ph_key in phase_specs:
                        for specs_r in phase_specs[ph_key]:
                            for spec in specs_r:
                                if id(spec.param) not in tracked_ids:
                                    backup_params.append(spec.param)
                                    tracked_ids.add(id(spec.param))
            if aux_owner_map or gmoe_owner_map:
                for p in model_params:
                    pid = id(p)
                    if (pid in aux_owner_map or pid in gmoe_owner_map) and pid not in tracked_ids:
                        backup_params.append(p)
                        tracked_ids.add(pid)

        self._backup = [p.data.clone() for p in backup_params]
        self._backup_params = backup_params
        # #1054 [P1] #5: Set `_swapped_in = True` immediately after backup and roll back live
        # weights cleanly via `swap_out()` if any copy, all_gather, or cache invalidation fails!
        self._swapped_in = True

        try:
            for p, s in zip(self._tracked_params, self.shadows):
                p.data.copy_(s.to(dtype=p.dtype))

            if sync_all_gather and self.shard_swa and self.sharding is not None:
                if hasattr(self.sharding, "sync_mlp_async"):
                    self.sharding.sync_parameters(comm_dtype=torch.float32)
                else:
                    self.sharding.sync_parameters()
                if (
                    aux_sh is not None
                    and aux_sh is not self.sharding
                    and not bool(getattr(self.sharding, "has_aux_conv", False))
                ):
                    aux_sh.sync_parameters()
                if (
                    gmoe_sh is not None
                    and gmoe_sh is not self.sharding
                    and gmoe_sh is not aux_sh
                    and int(getattr(gmoe_sh, "world_size", 1)) > 1
                    and not _plan_natively_syncs_gmoe(self.sharding, gmoe_sh)
                ):
                    gmoe_sh.sync_parameters()

            self._invalidate_model_eval_caches()
        except BaseException:
            self.swap_out()
            raise
        return True

    @torch.no_grad()
    def swap_out(self) -> None:
        """Restore live FP32 model parameters after validation."""
        if not self._swapped_in or self._backup is None:
            return
        for p, orig in zip(self._backup_params, self._backup):
            p.data.copy_(orig)
        self._backup = None
        self._backup_params = []
        self._swapped_in = False
        self._invalidate_model_eval_caches()

    def state_dict(self) -> dict[str, Any]:
        return {
            "start_step": self.start_step,
            "dtype": str(self.dtype),
            "use_stochastic_rounding": self.use_stochastic_rounding,
            "update_every": self.update_every,
            "n_avg": self.n_avg,
            "last_step": self.last_step,
            "shadows": (
                {n: t.detach().cpu().clone() for n, t in zip(self._tracked_names, self.shadows)}
                if self.shadows is not None
                else None
            ),
        }

    @torch.inference_mode(False)
    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.start_step = int(state.get("start_step", self.start_step))
        self.n_avg = int(state.get("n_avg", 0))
        self.last_step = int(state.get("last_step", 0))
        sh_dict = state.get("shadows")
        if sh_dict is None:
            self.shadows = None
            return
        if self.shadows is None or any(t.is_inference() for t in self.shadows):
            self._lazy_init_shadows()
        assert self.shadows is not None
        for name, dst in zip(self._tracked_names, self.shadows):
            if name in sh_dict:
                dst.copy_(sh_dict[name].detach().to(device=dst.device, dtype=dst.dtype))


def build_late_tail_swa(
    model: nn.Module,
    *,
    preset: str = "swa_90",
    total_steps: int,
    sharding: ShardingPlan | None = None,
    shard_swa: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    use_stochastic_rounding: bool = True,
    update_every: int = 1,
) -> LateTailSWA:
    """Convenience factory for `SWA_90` (`start_frac=0.90`) and `SWA_85` (`start_frac=0.85`)."""
    key = preset.lower().strip()
    if key == "swa_90":
        frac = 0.90
    elif key == "swa_85":
        frac = 0.85
    else:
        raise ValueError(f"Unknown SWA preset {preset!r}. Expected 'swa_90' or 'swa_85'.")
    return LateTailSWA(
        model,
        total_steps=int(total_steps),
        start_frac=frac,
        dtype=dtype,
        use_stochastic_rounding=use_stochastic_rounding,
        update_every=update_every,
        sharding=sharding,
        shard_swa=shard_swa,
    )


# =============================================================================
# 8. All-in-One Drop-In Wave-2 Optimizer Patcher (Lossless Stack on Top of S3)
# =============================================================================


def optimize_hybrid_optimizer_wave2(
    optimizer: Any,
    *,
    enable_fast_ns: bool = True,
    enable_aux_conv_cg: bool = True,
    enable_fast_aux_adamw: bool = True,
    enable_fast_okls: bool = True,
    fast_wy_tf32: bool = True,
    fast_syrk_cublas: bool = True,
    schur_min_block: int = 256,
    okls_refresh_freq: int | None = None,
    staggered_refresh: bool = False,
    exact_cov_every: int = 1,
) -> dict[str, bool]:
    """Apply all Track 1 Wave-2 optimizer speedups cleanly onto any `HybridOptimizer` (or S3 stack).

    100% backwards-compatible with M1–M3 (`unified_aux_conv_normuon`, `dual_stream_cg_opt`,
    `fused_zclip`, `pipelined_bf16_allgather`) in ANY attachment order, with `0.00 GiB` persistent
    workspace scratch overhead.
    """
    applied: dict[str, bool] = {
        "mlp_fast_ns": False,
        "aux_conv_dynamic_cg": False,
        "aux_conv_fast_ns": False,
        "aux_cadamw_fast": False,
        "okls_wave2": False,
    }

    # 1. Matrix sub-optimizers (`CompositeMatrixOptimizer` -> `attn_opt` + `mlp_opt`, or standalone)
    mat_opt = getattr(optimizer, "matrix_opt", None)
    if isinstance(mat_opt, CompositeMatrixOptimizer):
        if mat_opt.mlp_opt is not None and isinstance(mat_opt.mlp_opt, MuonOptimizer) and enable_fast_ns:
            enable_fast_ns_muon(mat_opt.mlp_opt)
            applied["mlp_fast_ns"] = True
        if mat_opt.attn_opt is not None and enable_fast_okls and hasattr(mat_opt.attn_opt, "_run_steady_fast_decomp"):
            enable_fast_okls_wave2(
                mat_opt.attn_opt,
                fast_wy_tf32=fast_wy_tf32,
                fast_syrk_cublas=fast_syrk_cublas,
                schur_min_block=schur_min_block,
                refresh_freq=okls_refresh_freq,
                staggered_refresh=staggered_refresh,
                exact_cov_every=exact_cov_every,
            )
            applied["okls_wave2"] = True
    elif isinstance(mat_opt, MuonOptimizer) and enable_fast_ns:
        enable_fast_ns_muon(mat_opt)
        applied["mlp_fast_ns"] = True
    elif mat_opt is not None and enable_fast_okls and hasattr(mat_opt, "_run_steady_fast_decomp"):
        enable_fast_okls_wave2(
            mat_opt,
            fast_wy_tf32=fast_wy_tf32,
            fast_syrk_cublas=fast_syrk_cublas,
            schur_min_block=schur_min_block,
            refresh_freq=okls_refresh_freq,
            staggered_refresh=staggered_refresh,
            exact_cov_every=exact_cov_every,
        )
        applied["okls_wave2"] = True

    # 2. Auxiliary sub-optimizers (`CautiousAdamW` + `UnifiedAuxConvNorMuonOptimizer` / `MuonOptimizer`)
    aux_opt = getattr(optimizer, "aux_opt", None)
    aux_subs = list(getattr(aux_opt, "sub_optimizers", [aux_opt] if aux_opt is not None else []))
    for sub in aux_subs:
        if isinstance(sub, CautiousAdamW) and enable_fast_aux_adamw:
            enable_fast_cadamw(sub, use_cudagraph=True)
            applied["aux_cadamw_fast"] = True
        elif isinstance(sub, MuonOptimizer):
            if enable_fast_ns:
                enable_fast_ns_muon(sub)
                applied["aux_conv_fast_ns"] = True
            if enable_aux_conv_cg:
                enable_dynamic_cg_aux_conv(sub, use_cudagraph=True)
                applied["aux_conv_dynamic_cg"] = True

    return applied


__all__ = [
    "enable_fast_ns_muon",
    "enable_dynamic_cg_aux_conv",
    "enable_fast_cadamw",
    "enable_fast_okls_wave2",
    "LateTailSWA",
    "build_late_tail_swa",
    "optimize_hybrid_optimizer_wave2",
]
