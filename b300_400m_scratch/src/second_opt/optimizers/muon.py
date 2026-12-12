"""B300-optimized Muon (MomentUm Orthogonalized by Newton-Schulz) 2D-matrix optimizer.

Implements canonical Jordan et al. (2024) / Moonlight (Liu et al. 2025) Muon for
2D Transformer hidden weight matrices, plus optional Amsel et al. (2025) Polar Express
minimax quintic Newton-Schulz coefficients:
  - FP32 momentum buffers with Nesterov acceleration (`momentum=0.95`, `nesterov=True`).
  - 5-step quintic Newton-Schulz orthogonalization in BF16 on CUDA Tensor Cores
    (FP32 fallback on CPU, or IEEE FP32 on CUDA when `use_bf16_ns=False`):
      * Always orients matrices as `(min(m, n), max(m, n))` by transposing tall
        matrices (`m > n`), keeping Gram matrices `A = X @ X^T` on the smaller
        dimension (`min(m, n)` — e.g. `1536` instead of `4096` for Llama-530M SwiGLU,
        reducing NS FLOPs by ~7x).
      * Canonical shape bucketing merges `(4096, 1536)^T` and `(1536, 4096)` into a
        SINGLE `(6, 1536, 4096)` batched BF16 NS call, and all 8 `(1536, 1536)`
        attention weights into ONE `(8, 1536, 1536)` call (just 2 batched NS calls
        total per GPU on 8-GPU sharded 530M Llama!).
      * Uses `torch.bmm` + `torch.baddbmm` with pre-allocated static scratch buffers
        for zero per-step allocations and bit-exact parity with per-matrix `addmm`.
  - Fused batched Triton kernels on CUDA for momentum/Nesterov/norm/pack (`stats_ms`)
    and decoupled-WD + aspect-ratio-scaled parameter update (`apply_ms`), with zero
    recompilation across dynamic cosine learning rates and arbitrary shapes, and an
    exact vectorized PyTorch fallback for CPU / non-FP32 / partial-grad cases.
  - Configurable RMS aspect-ratio scaling:
      * `"moonlight"` (default): `0.2 * sqrt(max(m, n))` matching AdamW update RMS so
        AdamW LR & decoupled weight decay (`weight_decay=0.1`) transfer cleanly.
      * `"sqrt_ratio"`: `sqrt(max(1.0, m / n))` (original Jordan et al. 2024 scaling).

Registers with `second_opt.train.OPTIMIZER_REGISTRY`:
  - `muon`: B300-optimized Muon wrapped in `HybridOptimizer` with identical ZeRO-1
    layer sharding and identical auxiliary AdamW on embeddings & RMSNorm.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import torch

from second_opt.distributed import ShardingPlan
from second_opt.model import ParameterPartition
from second_opt.optimizers.common import (
    StepTimingRecorder,
    _EventGuardedPinnedRing,
    _HAS_HOST_TMA,
    _TritonTensorDescriptor,
    _safe_scale_tensor,
    _supports_host_tma,
    build_hybrid_matrix_optimizer,
    is_flat_contiguous,
    matrix_shape_2d,
    param_as_2d,
    resolve_aux_opt_kwargs,
    same_flat_layout,
    select_owned_specs,
)
from second_opt.optimizers.it_cancels import no_tf32
from second_opt.train import HybridOptimizer, register_optimizer

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no-triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

if _HAS_TRITON:
    from second_opt.optimizers.common import _tri_pid_to_mn

_MATRIX_TIMING_KEYS = ("stats_ms", "decomp_ms", "apply_ms")

# Canonical Jordan et al. (2024) quintic Newton-Schulz coefficients
JORDAN_NS_COEFFICIENTS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# Amsel et al. (2025) "The Polar Express" 5-step minimax quintic coefficients
# (optimized for BF16 stability on [1e-3, 1.0] with safety_factor=1.02)
POLAR_EXPRESS_COEFFICIENTS: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)
POLAR_EXPRESS_SAFETY_FACTOR: float = 1.02

# Classical 5th-order Taylor expansion of (1 - (1 - x^2))^(-1/2) for optional steps > 5
_CLASSIC_QUINTIC_COEFFICIENTS: tuple[float, float, float] = (1.875, -1.25, 0.375)

# AOL-polished 5-step Polar Express (drops PE[1] made redundant by AOL row-L1 preconditioning
# and appends classic quintic polish: rms_orth_err=0.0073 up to kappa=100, 26x tighter than raw PE-5!)
POLAR_EXPRESS_AOL5_COEFFICIENTS: tuple[tuple[float, float, float], ...] = (
    POLAR_EXPRESS_COEFFICIENTS[0],
    POLAR_EXPRESS_COEFFICIENTS[2],
    POLAR_EXPRESS_COEFFICIENTS[3],
    POLAR_EXPRESS_COEFFICIENTS[4],
    _CLASSIC_QUINTIC_COEFFICIENTS,
)


# =============================================================================
# Fused Batched Triton Kernels (CUDA FP32 Master Weights & Grads)
# =============================================================================

if _HAS_TRITON:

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

    @triton.jit
    def _muon_stats_pass1_kernel(
        M_ptr,          # (K, MN) contiguous FP32 momentum buffer
        G_ptrs_ptr,     # (K,) int64 device pointers to contiguous FP32 gradients
        U_ptr,          # (K, MN) contiguous FP32 scratch (written only when NESTEROV=True)
        ClipScale_ptr,  # (1,) FP32 static clip scale (read iff HAS_CLIP_SCALE)
        MN,
        momentum,
        nesterov_alpha,
        NESTEROV: tl.constexpr,
        HAS_CLIP_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN

        g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * MN

        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        if HAS_CLIP_SCALE:
            cs = tl.load(ClipScale_ptr)
            g = tl.where(cs == 0.0, 0.0, g * cs)
        m = tl.load(M_ptr + slice_off + offs, mask=mask, other=0.0)
        m_new = momentum * m + g
        tl.store(M_ptr + slice_off + offs, m_new, mask=mask)
        if NESTEROV:
            u = nesterov_alpha * g + momentum * m_new
            tl.store(U_ptr + slice_off + offs, u, mask=mask)

    @triton.jit
    def _muon_norm_pack_contig_kernel(
        U_ptr,          # (K, MN) contiguous FP32
        X_ptr,          # (K, MN) contiguous BF16 or FP32
        Norms_ptr,      # (K,) FP32 Frobenius norms
        MN,
        safety_factor,
        eps,
        OUT_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN

        norm = tl.load(Norms_ptr + pid_k)
        inv_scale = 1.0 / (norm * safety_factor + eps)
        slice_off = pid_k.to(tl.int64) * MN
        u = tl.load(U_ptr + slice_off + offs, mask=mask, other=0.0)
        out = u * inv_scale
        if OUT_BF16:
            tl.store(X_ptr + slice_off + offs, out.to(tl.bfloat16), mask=mask)
        else:
            tl.store(X_ptr + slice_off + offs, out, mask=mask)

    @triton.jit
    def _muon_norm_pack_trans_kernel(
        U_ptr,          # (K, m, n) contiguous FP32
        X_ptr,          # (K, n, m) contiguous BF16 or FP32
        Norms_ptr,      # (K,) FP32 Frobenius norms
        m,
        n,
        mn,
        safety_factor,
        eps,
        OUT_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)

        norm = tl.load(Norms_ptr + pid_k)
        inv_scale = 1.0 / (norm * safety_factor + eps)

        slice_off = pid_k.to(tl.int64) * mn
        u_base = U_ptr + slice_off
        x_base = X_ptr + slice_off

        u_tile = tl.load(
            u_base + rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64),
            mask=mask,
            other=0.0,
        )
        out_tile = u_tile * inv_scale
        if OUT_BF16:
            out_tile_t = tl.trans(out_tile.to(tl.bfloat16))
        else:
            out_tile_t = tl.trans(out_tile)

        tl.store(
            x_base + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
            out_tile_t,
            mask=tl.trans(mask),
        )

    @triton.jit
    def _muon_apply_contig_kernel(
        P_ptrs_ptr,     # (K,) int64 device pointers to contiguous FP32 parameters
        G_ptrs_ptr,     # (K,) int64 device pointers to contiguous FP32 grads (used iff CAUTIOUS)
        U_ptr,          # (K, MN) contiguous BF16 or FP32 orthogonalized updates
        Scale_ptr,      # (K, v_len) FP32 NorMuon per-row/col scale (used iff HAS_NORMUON)
        Caut_ptr,       # (K,) FP32 cautious rescale factor (used iff CAUTIOUS)
        SendBuf_ptr,    # flat BF16 all_gather send_buf (written iff WRITE_SENDBUF)
        SendOffs_ptr,   # (K,) int64 offsets into SendBuf_ptr (used iff WRITE_SENDBUF)
        ClipScale_ptr,  # (1,) FP32 static clip scale (read iff CAUTIOUS and HAS_CLIP_SCALE)
        m,
        n,
        MN,
        wd_factor,
        neg_eff_lr,
        HAS_NORMUON: tl.constexpr,
        NORM_ROW: tl.constexpr,
        CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        HAS_CLIP_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN

        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * MN

        pv = tl.load(p_ptr + offs, mask=mask, other=0.0)
        uv = tl.load(U_ptr + slice_off + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_NORMUON:
            if NORM_ROW:
                idx_v = offs // n
                sv = tl.load(Scale_ptr + pid_k.to(tl.int64) * m + idx_v, mask=mask, other=1.0)
            else:
                idx_v = offs - (offs // n) * n
                sv = tl.load(Scale_ptr + pid_k.to(tl.int64) * n + idx_v, mask=mask, other=1.0)
            uv = uv * sv
        if CAUTIOUS:
            g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
            gv = tl.load(g_ptr + offs, mask=mask, other=0.0)
            if HAS_CLIP_SCALE:
                cs = tl.load(ClipScale_ptr)
                gv = tl.where(cs == 0.0, 0.0, gv * cs)
            c_sc = tl.load(Caut_ptr + pid_k)
            uv = tl.where((uv * gv) > 0.0, uv * c_sc, 0.0)
        if CAUTIOUS_WD:
            eff_wd = tl.where((uv * pv) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = pv * eff_wd + neg_eff_lr * uv
        tl.store(p_ptr + offs, p_new, mask=mask)
        if WRITE_SENDBUF:
            sb_off = tl.load(SendOffs_ptr + pid_k)
            tl.store(SendBuf_ptr + sb_off + offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _muon_apply_trans_kernel(
        P_ptrs_ptr,     # (K,) int64 device pointers to contiguous FP32 parameters (m, n)
        G_ptrs_ptr,     # (K,) int64 device pointers to contiguous FP32 grads (used iff CAUTIOUS)
        U_ptr,          # (K, n, m) contiguous BF16 or FP32 orthogonalized updates
        Scale_ptr,      # (K, m) FP32 NorMuon per-row scale (used iff HAS_NORMUON)
        Caut_ptr,       # (K,) FP32 cautious rescale factor (used iff CAUTIOUS)
        SendBuf_ptr,    # flat BF16 all_gather send_buf (written iff WRITE_SENDBUF)
        SendOffs_ptr,   # (K,) int64 offsets into SendBuf_ptr (used iff WRITE_SENDBUF)
        ClipScale_ptr,  # (1,) FP32 static clip scale (read iff CAUTIOUS and HAS_CLIP_SCALE)
        m,
        n,
        mn,
        wd_factor,
        neg_eff_lr,
        HAS_NORMUON: tl.constexpr,
        CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        HAS_CLIP_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)

        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * mn
        u_base = U_ptr + slice_off

        u_tile_t = tl.load(
            u_base + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
            mask=tl.trans(mask),
            other=0.0,
        ).to(tl.float32)
        u_tile = tl.trans(u_tile_t)

        if HAS_NORMUON:
            s_m = tl.load(
                Scale_ptr + pid_k.to(tl.int64) * m + rm.to(tl.int64),
                mask=rm < m,
                other=1.0,
            )
            u_tile = u_tile * s_m[:, None]

        if CAUTIOUS:
            g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
            g_tile = tl.load(
                g_ptr + rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64),
                mask=mask,
                other=0.0,
            )
            if HAS_CLIP_SCALE:
                cs = tl.load(ClipScale_ptr)
                g_tile = tl.where(cs == 0.0, 0.0, g_tile * cs)
            c_sc = tl.load(Caut_ptr + pid_k)
            u_tile = tl.where((u_tile * g_tile) > 0.0, u_tile * c_sc, 0.0)

        lin_offs = rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64)
        p_ptrs = p_ptr + lin_offs
        pv = tl.load(p_ptrs, mask=mask, other=0.0)
        if CAUTIOUS_WD:
            eff_wd = tl.where((u_tile * pv) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = pv * eff_wd + neg_eff_lr * u_tile
        tl.store(p_ptrs, p_new, mask=mask)
        if WRITE_SENDBUF:
            sb_off = tl.load(SendOffs_ptr + pid_k)
            tl.store(SendBuf_ptr + sb_off + lin_offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _canon_normuon_vmean_kernel(
        U_ptr,          # (K, R, C) contiguous BF16 or FP32 NS output
        V_mean_ptr,     # (K, v_len) FP32 output per-neuron mean square
        R,
        C,
        REDUCE_DIM1: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """Zero-alloc BF16/FP32 -> FP32 mean-square reduction for canonical NorMuon (CUDAGraph-safe)."""
        pid_v = tl.program_id(0)
        pid_k = tl.program_id(1).to(tl.int64)
        v_len = C if REDUCE_DIM1 else R
        v_start = pid_v * BLOCK_V
        if v_start >= v_len:
            return
        v_idx = v_start + tl.arange(0, BLOCK_V)
        vmask = v_idx < v_len
        u_base = U_ptr + pid_k * (tl.full((), R, tl.int64) * tl.full((), C, tl.int64))
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)

        if REDUCE_DIM1:
            j0 = 0
            while j0 < R:
                jj = j0 + tl.arange(0, BLOCK_J)
                jmask = (jj[:, None] < R) & vmask[None, :]
                tile = tl.load(
                    u_base + jj[:, None].to(tl.int64) * C + v_idx[None, :].to(tl.int64),
                    mask=jmask,
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(tile * tile, axis=0)
                j0 += BLOCK_J
            v_mean = acc / tl.full((), R, tl.float32)
        else:
            j0 = 0
            while j0 < C:
                jj = j0 + tl.arange(0, BLOCK_J)
                jmask = vmask[:, None] & (jj[None, :] < C)
                tile = tl.load(
                    u_base + v_idx[:, None].to(tl.int64) * C + jj[None, :].to(tl.int64),
                    mask=jmask,
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(tile * tile, axis=1)
                j0 += BLOCK_J
            v_mean = acc / tl.full((), C, tl.float32)

        tl.store(V_mean_ptr + pid_k * v_len + v_idx, v_mean, mask=vmask)

    @triton.jit
    def _normuon_v_ema_scale_cg_kernel(
        V_mean_ptr,     # (K, v_len) FP32 per-neuron mean square
        V_buf_ptr,      # (K, v_len) FP32 EMA buffer (updated in-place)
        Scale_ptr,      # (K, v_len) FP32 output Frobenius-preserving scale vector
        Scalars_ptr,    # (3,) FP32 dynamic scalars [lr, wd_factor, inv_bc2]
        v_len,
        beta2,
        eps_v,
        BLOCK_V: tl.constexpr,
    ):
        """CUDA-Graph-safe NorMuon V EMA update + Frobenius-preserving ratio (1 CTA per matrix)."""
        pid_k = tl.program_id(0).to(tl.int64)
        base = pid_k * v_len
        inv_bc2 = tl.load(Scalars_ptr + 2)

        orig_sq = 0.0
        new_sq = 0.0
        j0 = 0
        while j0 < v_len:
            offs = j0 + tl.arange(0, BLOCK_V)
            mask = offs < v_len
            vm = tl.load(V_mean_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            vb = tl.load(V_buf_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            v_new = beta2 * vb + (1.0 - beta2) * vm
            tl.store(V_buf_ptr + base + offs, v_new, mask=mask)
            inv_rms = tl.math.rsqrt(tl.maximum(v_new * inv_bc2, eps_v))
            tl.store(Scale_ptr + base + offs, inv_rms, mask=mask)
            orig_sq += tl.sum(tl.where(mask, vm, 0.0), axis=0)
            new_sq += tl.sum(tl.where(mask, vm * inv_rms * inv_rms, 0.0), axis=0)
            j0 += BLOCK_V

        ratio = tl.where(orig_sq > 0.0, tl.sqrt(orig_sq / tl.maximum(new_sq, 1e-30)), 1.0)
        j0 = 0
        while j0 < v_len:
            offs = j0 + tl.arange(0, BLOCK_V)
            mask = offs < v_len
            inv_rms = tl.load(Scale_ptr + base + offs, mask=mask, other=1.0)
            tl.store(Scale_ptr + base + offs, inv_rms * ratio, mask=mask)
            j0 += BLOCK_V

    @triton.jit
    def _muon_apply_contig_cg_kernel(
        P_ptrs_ptr,
        U_ptr,
        Scale_ptr,
        Scalars_ptr,    # (3,) FP32 dynamic scalars [lr, wd_factor, inv_bc2]
        SendBuf_ptr,
        SendOffs_ptr,
        scale_factor,
        m,
        n,
        MN,
        HAS_NORMUON: tl.constexpr,
        NORM_ROW: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """CUDA-Graph-safe canonical Muon/NorMuon contiguous apply (+ optional BF16 send_buf pack)."""
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN

        lr = tl.load(Scalars_ptr + 0)
        wd_factor = tl.load(Scalars_ptr + 1)
        neg_eff_lr = -(lr * scale_factor)

        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * MN
        pv = tl.load(p_ptr + offs, mask=mask, other=0.0)
        uv = tl.load(U_ptr + slice_off + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_NORMUON:
            if NORM_ROW:
                idx_v = offs // n
                sv = tl.load(Scale_ptr + pid_k.to(tl.int64) * m + idx_v, mask=mask, other=1.0)
            else:
                idx_v = offs - (offs // n) * n
                sv = tl.load(Scale_ptr + pid_k.to(tl.int64) * n + idx_v, mask=mask, other=1.0)
            uv = uv * sv
        if CAUTIOUS_WD:
            eff_wd = tl.where((uv * pv) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = pv * eff_wd + neg_eff_lr * uv
        tl.store(p_ptr + offs, p_new, mask=mask)
        if WRITE_SENDBUF:
            sb_off = tl.load(SendOffs_ptr + pid_k)
            tl.store(SendBuf_ptr + sb_off + offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _muon_apply_trans_cg_kernel(
        P_ptrs_ptr,
        U_ptr,
        Scale_ptr,
        Scalars_ptr,    # (3,) FP32 dynamic scalars [lr, wd_factor, inv_bc2]
        SendBuf_ptr,
        SendOffs_ptr,
        scale_factor,
        m,
        n,
        mn,
        HAS_NORMUON: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """CUDA-Graph-safe canonical Muon/NorMuon transposed apply (+ optional BF16 send_buf pack)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)

        lr = tl.load(Scalars_ptr + 0)
        wd_factor = tl.load(Scalars_ptr + 1)
        neg_eff_lr = -(lr * scale_factor)

        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * mn
        u_base = U_ptr + slice_off
        u_tile_t = tl.load(
            u_base + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
            mask=tl.trans(mask),
            other=0.0,
        ).to(tl.float32)
        u_tile = tl.trans(u_tile_t)

        if HAS_NORMUON:
            s_m = tl.load(
                Scale_ptr + pid_k.to(tl.int64) * m + rm.to(tl.int64),
                mask=rm < m,
                other=1.0,
            )
            u_tile = u_tile * s_m[:, None]

        lin_offs = rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64)
        p_ptrs = p_ptr + lin_offs
        pv = tl.load(p_ptrs, mask=mask, other=0.0)
        if CAUTIOUS_WD:
            eff_wd = tl.where((u_tile * pv) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = pv * eff_wd + neg_eff_lr * u_tile
        tl.store(p_ptrs, p_new, mask=mask)
        if WRITE_SENDBUF:
            sb_off = tl.load(SendOffs_ptr + pid_k)
            tl.store(SendBuf_ptr + sb_off + lin_offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _muon_cautious_count_contig_kernel(
        U_ptr,
        G_ptrs_ptr,
        Out_count_ptr,
        ClipScale_ptr,
        MN,
        HAS_CLIP_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Accumulate count of aligned coords (U * G > 0) for non-transposed slice (atomic per CTA)."""
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN
        g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        uv = tl.load(U_ptr + pid_k.to(tl.int64) * MN + offs, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + offs, mask=mask, other=0.0)
        if HAS_CLIP_SCALE:
            cs = tl.load(ClipScale_ptr)
            gv = tl.where(cs == 0.0, 0.0, gv * cs)
        cnt = tl.sum(tl.where(mask & ((uv * gv) > 0.0), 1.0, 0.0), axis=0)
        tl.atomic_add(Out_count_ptr + pid_k, cnt)

    @triton.jit
    def _muon_cautious_count_trans_kernel(
        U_ptr,
        G_ptrs_ptr,
        Out_count_ptr,
        ClipScale_ptr,
        m,
        n,
        mn,
        HAS_CLIP_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Accumulate count of aligned coords (U^T * G > 0) for transposed slice (atomic per CTA)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)
        g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        u_t = tl.load(
            U_ptr + pid_k.to(tl.int64) * mn + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
            mask=tl.trans(mask),
            other=0.0,
        ).to(tl.float32)
        g_tile = tl.load(
            g_ptr + rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64),
            mask=mask,
            other=0.0,
        )
        if HAS_CLIP_SCALE:
            cs = tl.load(ClipScale_ptr)
            g_tile = tl.where(cs == 0.0, 0.0, g_tile * cs)
        cnt = tl.sum(tl.where(mask & ((tl.trans(u_t) * g_tile) > 0.0), 1.0, 0.0))
        tl.atomic_add(Out_count_ptr + pid_k, cnt)

    @triton.jit
    def _normuon_v_ema_scale_kernel(
        V_mean_ptr,  # (K, v_len) FP32 per-neuron mean square
        V_buf_ptr,   # (K, v_len) FP32 EMA buffer (updated in-place)
        Scale_ptr,   # (K, v_len) FP32 output Frobenius-preserving scale vector
        v_len,
        beta2,
        inv_bc2,
        eps_v,
        BLOCK_V: tl.constexpr,
    ):
        """Fused single-launch NorMuon V EMA update + Frobenius-preserving ratio (1 CTA per matrix)."""
        pid_k = tl.program_id(0).to(tl.int64)
        base = pid_k * v_len
        offs = tl.arange(0, BLOCK_V)
        mask = offs < v_len
        vm = tl.load(V_mean_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        vb = tl.load(V_buf_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        v_new = beta2 * vb + (1.0 - beta2) * vm
        tl.store(V_buf_ptr + base + offs, v_new, mask=mask)
        inv_rms = tl.math.rsqrt(tl.maximum(v_new * inv_bc2, eps_v))
        orig_sq = tl.sum(tl.where(mask, vm, 0.0), axis=0)
        new_sq = tl.sum(tl.where(mask, vm * inv_rms * inv_rms, 0.0), axis=0)
        ratio = tl.where(orig_sq > 0.0, tl.sqrt(orig_sq / tl.maximum(new_sq, 1e-30)), 1.0)
        tl.store(Scale_ptr + base + offs, inv_rms * ratio, mask=mask)

    @triton.jit
    def _sb_mom_normsq_kernel(
        G_ptrs_ptr,    # (K,) int64 pointers to flat-contiguous FP32 gradients
        M_flat_ptr,    # (total_mn,) contiguous FP32 momentum buffer
        U_flat_ptr,    # (total_mn,) contiguous FP32 Nesterov scratch (written iff NESTEROV)
        M_offs_ptr,    # (K,) int64 starting flat offset per matrix
        MN_ptr,        # (K,) int64 numel per matrix
        NormSq_ptr,    # (K,) float32 Frobenius norm-squared accum (zeroed before launch)
        ClipScale_ptr, # (1,) FP32 static clip scale (read iff HAS_CLIP_SCALE)
        momentum,
        nesterov_alpha,
        NESTEROV: tl.constexpr,
        HAS_CLIP_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Super-bucket Pass 1: update FP32 momentum, compute Nesterov/MARS-alpha, accumulate ||U_k||_F^2."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        mn = tl.load(MN_ptr + pid_k)
        start = pid_b * BLOCK
        if start >= mn:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < mn

        g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        m_off = tl.load(M_offs_ptr + pid_k)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        if HAS_CLIP_SCALE:
            cs = tl.load(ClipScale_ptr)
            g = tl.where(cs == 0.0, 0.0, g * cs)
        m = tl.load(M_flat_ptr + m_off + offs, mask=mask, other=0.0)
        m_new = momentum * m + g
        tl.store(M_flat_ptr + m_off + offs, m_new, mask=mask)
        if NESTEROV:
            u = nesterov_alpha * g + momentum * m_new
            tl.store(U_flat_ptr + m_off + offs, u, mask=mask)
        else:
            u = m_new
        nsq = tl.sum(tl.where(mask, u * u, 0.0), axis=0)
        tl.atomic_add(NormSq_ptr + pid_k, nsq)

    @triton.jit
    def _sb_norm_pack_pad_kernel(
        U_flat_ptr,    # (total_mn,) contiguous FP32 (U_flat if NESTEROV else M_flat)
        X0_ptr,        # (K, R, C) contiguous BF16/FP32 zero-padded canonical NS input
        M_offs_ptr,    # (K,) int64 starting flat offset per matrix
        Orig_m_ptr,    # (K,) int32 original m_k
        Orig_n_ptr,    # (K,) int32 original n_k
        Trans_ptr,     # (K,) int32 1 iff m_k > n_k else 0
        NormSq_ptr,    # (K,) float32 ||U_k||_F^2 from Pass 1
        R,
        C,
        safety_factor,
        eps,
        OUT_BF16: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Super-bucket Pass 2: normalize by ||U_k||_F, orient (r<=c), and zero-pad into (K, R, C)."""
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_k = tl.program_id(2).to(tl.int64)

        rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        cc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        out_mask = (rr[:, None] < R) & (cc[None, :] < C)

        m_k = tl.load(Orig_m_ptr + pid_k)
        n_k = tl.load(Orig_n_ptr + pid_k)
        is_tr = tl.load(Trans_ptr + pid_k)
        r_k = tl.where(is_tr != 0, n_k, m_k)
        c_k = tl.where(is_tr != 0, m_k, n_k)

        x_base = X0_ptr + pid_k * (tl.full((), R, tl.int64) * tl.full((), C, tl.int64))
        x_ptrs = x_base + rr[:, None].to(tl.int64) * C + cc[None, :].to(tl.int64)

        if (pid_r * BLOCK_R >= r_k) | (pid_c * BLOCK_C >= c_k):
            zeros = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
            if OUT_BF16:
                tl.store(x_ptrs, zeros.to(tl.bfloat16), mask=out_mask)
            else:
                tl.store(x_ptrs, zeros, mask=out_mask)
            return

        m_off = tl.load(M_offs_ptr + pid_k)
        norm = tl.sqrt(tl.load(NormSq_ptr + pid_k))
        inv_scale = 1.0 / (norm * safety_factor + eps)
        u_base = U_flat_ptr + m_off

        if is_tr != 0:
            # Original (m_k=c_k, n_k=r_k): coalesced load (cc, rr) then in-register transpose -> (rr, cc)
            src_mask_t = (cc[:, None] < m_k) & (rr[None, :] < n_k)
            u_t = tl.load(
                u_base + cc[:, None].to(tl.int64) * n_k + rr[None, :].to(tl.int64),
                mask=src_mask_t,
                other=0.0,
            )
            u_tile = tl.trans(u_t) * inv_scale
        else:
            src_mask = (rr[:, None] < m_k) & (cc[None, :] < n_k)
            u_tile = (
                tl.load(
                    u_base + rr[:, None].to(tl.int64) * n_k + cc[None, :].to(tl.int64),
                    mask=src_mask,
                    other=0.0,
                )
                * inv_scale
            )

        if OUT_BF16:
            tl.store(x_ptrs, u_tile.to(tl.bfloat16), mask=out_mask)
        else:
            tl.store(x_ptrs, u_tile, mask=out_mask)

    @triton.jit
    def _sb_normuon_vmean_kernel(
        U_canon_ptr,   # (K, R, C) contiguous BF16/FP32 NS output (strictly zero outside [:r_k, :c_k])
        V_mean_ptr,    # (total_vlen,) FP32 output per-neuron mean square
        V_offs_ptr,    # (K,) int64 starting offset in V_mean_ptr
        V_len_ptr,     # (K,) int32 neuron axis length
        Orig_m_ptr,    # (K,) int32 original m_k
        Orig_n_ptr,    # (K,) int32 original n_k
        Trans_ptr,     # (K,) int32 1 iff m_k > n_k
        Norm_row_ptr,  # (K,) int32 1 iff norm_row_wise
        R,
        C,
        BLOCK_V: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """Super-bucket NorMuon Pass 3a: compute exact per-neuron mean square over valid [:r_k, :c_k]."""
        pid_v = tl.program_id(0)
        pid_k = tl.program_id(1).to(tl.int64)
        v_len = tl.load(V_len_ptr + pid_k)
        v_start = pid_v * BLOCK_V
        if v_start >= v_len:
            return
        v_idx = v_start + tl.arange(0, BLOCK_V)
        vmask = v_idx < v_len

        m_k = tl.load(Orig_m_ptr + pid_k)
        n_k = tl.load(Orig_n_ptr + pid_k)
        is_tr = tl.load(Trans_ptr + pid_k)
        norm_row = tl.load(Norm_row_ptr + pid_k)
        r_k = tl.where(is_tr != 0, n_k, m_k)
        c_k = tl.where(is_tr != 0, m_k, n_k)
        reduce_r = (is_tr != 0) | (norm_row == 0)

        u_base = U_canon_ptr + pid_k * (tl.full((), R, tl.int64) * tl.full((), C, tl.int64))
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)

        if reduce_r:
            j0 = 0
            while j0 < r_k:
                jj = j0 + tl.arange(0, BLOCK_J)
                jmask = (jj[:, None] < r_k) & vmask[None, :]
                tile = tl.load(
                    u_base + jj[:, None].to(tl.int64) * C + v_idx[None, :].to(tl.int64),
                    mask=jmask,
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(tile * tile, axis=0)
                j0 += BLOCK_J
            v_mean = acc / r_k.to(tl.float32)
        else:
            j0 = 0
            while j0 < c_k:
                jj = j0 + tl.arange(0, BLOCK_J)
                jmask = vmask[:, None] & (jj[None, :] < c_k)
                tile = tl.load(
                    u_base + v_idx[:, None].to(tl.int64) * C + jj[None, :].to(tl.int64),
                    mask=jmask,
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(tile * tile, axis=1)
                j0 += BLOCK_J
            v_mean = acc / c_k.to(tl.float32)

        v_off = tl.load(V_offs_ptr + pid_k)
        tl.store(V_mean_ptr + v_off + v_idx, v_mean, mask=vmask)

    @triton.jit
    def _sb_normuon_vema_kernel(
        V_mean_ptr,    # (total_vlen,) FP32 per-neuron mean square
        V_flat_ptr,    # (total_vlen,) FP32 EMA buffer (updated in-place)
        Scale_flat_ptr,# (total_vlen,) FP32 output Frobenius-preserving scale vector
        V_offs_ptr,    # (K,) int64 starting offset per matrix
        V_len_ptr,     # (K,) int32 neuron axis length
        Scalars_ptr,   # (3,) FP32 dynamic GPU scalars: [lr, wd_factor, inv_bc2]
        beta2,
        eps_v,
        BLOCK_V: tl.constexpr,
    ):
        """Super-bucket NorMuon Pass 3b: CUDA-Graph-safe V EMA update + Frobenius-preserving ratio."""
        pid_k = tl.program_id(0).to(tl.int64)
        v_off = tl.load(V_offs_ptr + pid_k)
        v_len = tl.load(V_len_ptr + pid_k)
        inv_bc2 = tl.load(Scalars_ptr + 2)

        orig_sq = 0.0
        new_sq = 0.0
        j0 = 0
        while j0 < v_len:
            offs = j0 + tl.arange(0, BLOCK_V)
            mask = offs < v_len
            vm = tl.load(V_mean_ptr + v_off + offs, mask=mask, other=0.0)
            vb = tl.load(V_flat_ptr + v_off + offs, mask=mask, other=0.0)
            v_new = beta2 * vb + (1.0 - beta2) * vm
            tl.store(V_flat_ptr + v_off + offs, v_new, mask=mask)
            inv_rms = tl.math.rsqrt(tl.maximum(v_new * inv_bc2, eps_v))
            tl.store(Scale_flat_ptr + v_off + offs, inv_rms, mask=mask)
            orig_sq += tl.sum(tl.where(mask, vm, 0.0), axis=0)
            new_sq += tl.sum(tl.where(mask, vm * inv_rms * inv_rms, 0.0), axis=0)
            j0 += BLOCK_V

        ratio = tl.where(orig_sq > 0.0, tl.sqrt(orig_sq / tl.maximum(new_sq, 1e-30)), 1.0)
        j0 = 0
        while j0 < v_len:
            offs = j0 + tl.arange(0, BLOCK_V)
            mask = offs < v_len
            inv_rms = tl.load(Scale_flat_ptr + v_off + offs, mask=mask, other=1.0)
            tl.store(Scale_flat_ptr + v_off + offs, inv_rms * ratio, mask=mask)
            j0 += BLOCK_V

    @triton.jit
    def _sb_unpack_apply_kernel(
        P_ptrs_ptr,    # (K,) int64 pointers to flat-contiguous FP32 parameters
        U_canon_ptr,   # (K, R, C) contiguous BF16/FP32 NS output
        Scale_flat_ptr,# (total_vlen,) FP32 NorMuon scale vector (used iff HAS_NORMUON)
        V_offs_ptr,    # (K,) int64 starting offset in Scale_flat_ptr
        Orig_m_ptr,    # (K,) int32 original m_k
        Orig_n_ptr,    # (K,) int32 original n_k
        Trans_ptr,     # (K,) int32 1 iff m_k > n_k
        Norm_row_ptr,  # (K,) int32 1 iff norm_row_wise
        ScaleFac_ptr,  # (K,) float32 muon_scale_factor(m_k, n_k)
        LrMult_ptr,    # (K,) float32 per-matrix LR multiplier (used iff HAS_MULT)
        WdMult_ptr,    # (K,) float32 per-matrix WD multiplier (used iff HAS_MULT)
        Scalars_ptr,   # (3,) FP32 dynamic GPU scalars: [ref_lr, wd_factor_or_ref_wd_eff, inv_bc2]
        SendBuf_ptr,   # flat BF16 all_gather send_buf (written iff WRITE_SENDBUF)
        SendOffs_ptr,  # (K,) int64 offsets into SendBuf_ptr (used iff WRITE_SENDBUF)
        R,
        C,
        HAS_NORMUON: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        HAS_MULT: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Super-bucket Pass 3c: CUDA-Graph-safe unpack + NorMuon scale + per-matrix LR/WD + CWD.

        With `WRITE_SENDBUF`, also writes the updated parameter as BF16 into the ZeRO-1 `send_buf`
        at the same flat-storage offset the BF16 pack kernel would use (bit-identical to a separate pack).
        """
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_k = tl.program_id(2).to(tl.int64)

        m_k = tl.load(Orig_m_ptr + pid_k)
        n_k = tl.load(Orig_n_ptr + pid_k)
        is_tr = tl.load(Trans_ptr + pid_k)
        r_k = tl.where(is_tr != 0, n_k, m_k)
        c_k = tl.where(is_tr != 0, m_k, n_k)

        if (pid_r * BLOCK >= r_k) | (pid_c * BLOCK >= c_k):
            return

        rr = pid_r * BLOCK + tl.arange(0, BLOCK)
        cc = pid_c * BLOCK + tl.arange(0, BLOCK)
        in_mask = (rr[:, None] < r_k) & (cc[None, :] < c_k)

        u_base = U_canon_ptr + pid_k * (tl.full((), R, tl.int64) * tl.full((), C, tl.int64))
        u_tile = tl.load(
            u_base + rr[:, None].to(tl.int64) * C + cc[None, :].to(tl.int64),
            mask=in_mask,
            other=0.0,
        ).to(tl.float32)

        if HAS_NORMUON:
            v_off = tl.load(V_offs_ptr + pid_k)
            norm_row = tl.load(Norm_row_ptr + pid_k)
            reduce_r = (is_tr != 0) | (norm_row == 0)
            if reduce_r:
                s_c = tl.load(Scale_flat_ptr + v_off + cc, mask=cc < c_k, other=1.0)
                u_tile = u_tile * s_c[None, :]
            else:
                s_r = tl.load(Scale_flat_ptr + v_off + rr, mask=rr < r_k, other=1.0)
                u_tile = u_tile * s_r[:, None]

        lr = tl.load(Scalars_ptr + 0)
        s1 = tl.load(Scalars_ptr + 1)
        scale_fac = tl.load(ScaleFac_ptr + pid_k)
        if HAS_MULT:
            lr_m = tl.load(LrMult_ptr + pid_k)
            wd_m = tl.load(WdMult_ptr + pid_k)
            neg_eff_lr = -(lr * lr_m * scale_fac)
            wd_factor = 1.0 - wd_m * s1
        else:
            neg_eff_lr = -(lr * scale_fac)
            wd_factor = s1
        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))

        if is_tr != 0:
            u_orig = tl.trans(u_tile)
            p_mask = (cc[:, None] < m_k) & (rr[None, :] < n_k)
            lin_offs = cc[:, None].to(tl.int64) * n_k + rr[None, :].to(tl.int64)
            p_ptrs = p_ptr + lin_offs
            pv = tl.load(p_ptrs, mask=p_mask, other=0.0)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_orig * pv) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            p_new = pv * eff_wd + neg_eff_lr * u_orig
            tl.store(p_ptrs, p_new, mask=p_mask)
            if WRITE_SENDBUF:
                sb_off = tl.load(SendOffs_ptr + pid_k)
                tl.store(SendBuf_ptr + sb_off + lin_offs, p_new.to(tl.bfloat16), mask=p_mask)
        else:
            lin_offs = rr[:, None].to(tl.int64) * n_k + cc[None, :].to(tl.int64)
            p_ptrs = p_ptr + lin_offs
            pv = tl.load(p_ptrs, mask=in_mask, other=0.0)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_tile * pv) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            p_new = pv * eff_wd + neg_eff_lr * u_tile
            tl.store(p_ptrs, p_new, mask=in_mask)
            if WRITE_SENDBUF:
                sb_off = tl.load(SendOffs_ptr + pid_k)
                tl.store(SendBuf_ptr + sb_off + lin_offs, p_new.to(tl.bfloat16), mask=in_mask)

    @triton.jit
    def _batched_syrk_bf16_2dtma_kernel(
        x_desc,         # 2D TensorDescriptor [K * R, C], block_shape=[BLOCK, BLOCK_K]
        a_desc,         # 2D TensorDescriptor [K * R, R], block_shape=[BLOCK, BLOCK]
        R,
        C,
        BLOCK: tl.constexpr,        # 128
        BLOCK_K: tl.constexpr,      # 64 -> 3 * 32 KB = 96 KB SMEM <= 99 KB (2 CTAs/SM)
        NUM_STAGES: tl.constexpr,   # 3
    ):
        """Blackwell 2D-TMA upper-triangle batched BF16 `A = X @ X^T` (`R % BLOCK == 0`, `C % BLOCK_K == 0`)."""
        pid_tri = tl.program_id(0)
        pid_k = tl.program_id(1)
        tm, tn = _tri_pid_to_mn(pid_tri)

        row_base = pid_k * R
        m_off = row_base + tm * BLOCK
        n_off = row_base + tn * BLOCK

        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        for k0 in tl.range(0, C, BLOCK_K, num_stages=NUM_STAGES, warp_specialize=False):
            xm = x_desc.load([m_off, k0])
            xn = x_desc.load([n_off, k0])
            acc = tl.dot(xm, tl.trans(xn), acc)

        if tm == tn:
            c_bf = (0.5 * (acc + tl.trans(acc))).to(tl.bfloat16)
            a_desc.store([m_off, tn * BLOCK], c_bf)
        else:
            c_bf = acc.to(tl.bfloat16)
            a_desc.store([m_off, tn * BLOCK], c_bf)
            a_desc.store([n_off, tm * BLOCK], tl.trans(c_bf))

    @triton.jit
    def _batched_syrk_bf16_ptr_kernel(
        X_ptr,          # (K, R, C) contiguous BF16
        A_ptr,          # (K, R, R) contiguous BF16 output
        R,
        C,
        BLOCK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NUM_STAGES: tl.constexpr,
    ):
        """Universal BF16 upper-triangle batched `A = X @ X^T` for arbitrary `(K, R, C)`."""
        pid_tri = tl.program_id(0)
        pid_k = tl.program_id(1).to(tl.int64)
        tm, tn = _tri_pid_to_mn(pid_tri)

        R64 = tl.full((), R, tl.int64)
        C64 = tl.full((), C, tl.int64)
        x_base = X_ptr + pid_k * (R64 * C64)
        a_base = A_ptr + pid_k * (R64 * R64)

        rm = tm.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rn = tn.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rm_mask = rm < R64
        rn_mask = rn < R64
        rk_offs = tl.arange(0, BLOCK_K).to(tl.int64)

        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)

        if tm == tn:
            for k0 in tl.range(0, C, BLOCK_K, num_stages=NUM_STAGES, warp_specialize=False):
                kc = k0.to(tl.int64) + rk_offs
                km = kc < C64
                xm = tl.load(
                    x_base + rm[:, None] * C64 + kc[None, :],
                    mask=rm_mask[:, None] & km[None, :],
                    other=0.0,
                )
                acc = tl.dot(xm, tl.trans(xm), acc)
            acc_sym = 0.5 * (acc + tl.trans(acc))
            out_mask = rm_mask[:, None] & rm_mask[None, :]
            tl.store(a_base + rm[:, None] * R64 + rm[None, :], acc_sym.to(tl.bfloat16), mask=out_mask)
        else:
            for k0 in tl.range(0, C, BLOCK_K, num_stages=NUM_STAGES, warp_specialize=False):
                kc = k0.to(tl.int64) + rk_offs
                km = kc < C64
                xm = tl.load(
                    x_base + rm[:, None] * C64 + kc[None, :],
                    mask=rm_mask[:, None] & km[None, :],
                    other=0.0,
                )
                xn = tl.load(
                    x_base + rn[:, None] * C64 + kc[None, :],
                    mask=rn_mask[:, None] & km[None, :],
                    other=0.0,
                )
                acc = tl.dot(xm, tl.trans(xn), acc)
            c_bf = acc.to(tl.bfloat16)
            upper_mask = rm_mask[:, None] & rn_mask[None, :]
            tl.store(a_base + rm[:, None] * R64 + rn[None, :], c_bf, mask=upper_mask)
            lower_mask = rn_mask[:, None] & rm_mask[None, :]
            tl.store(a_base + rn[:, None] * R64 + rm[None, :], tl.trans(c_bf), mask=lower_mask)

    @triton.jit
    def _batched_ns_poly_bf16_2dtma_kernel(
        a_desc,         # 2D TensorDescriptor [K * R, R], block_shape=[BLOCK, BLOCK_K]
        a_sq_desc,      # 2D TensorDescriptor [K * R, R], block_shape=[BLOCK, BLOCK]
        b_desc,         # 2D TensorDescriptor [K * R, R], block_shape=[BLOCK, BLOCK]
        R,
        a_coeff,
        b_coeff,
        c_coeff,
        BLOCK: tl.constexpr,        # 128
        BLOCK_K: tl.constexpr,      # 64 -> 96 KB SMEM <= 99 KB (2 CTAs/SM)
        NUM_STAGES: tl.constexpr,   # 3
    ):
        """Blackwell 2D-TMA 1-launch upper-triangle `B = a*I + b*A + c*(A @ A)` (`R % BLOCK == 0`)."""
        pid_tri = tl.program_id(0)
        pid_k = tl.program_id(1)
        tm, tn = _tri_pid_to_mn(pid_tri)

        row_base = pid_k * R
        m_off = row_base + tm * BLOCK
        n_off = row_base + tn * BLOCK

        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        for k0 in tl.range(0, R, BLOCK_K, num_stages=NUM_STAGES, warp_specialize=False):
            am = a_desc.load([m_off, k0])
            an = a_desc.load([n_off, k0])
            acc = tl.dot(am, tl.trans(an), acc)

        a_tile = a_sq_desc.load([m_off, tn * BLOCK]).to(tl.float32)
        if tm == tn:
            a_sym = 0.5 * (a_tile + tl.trans(a_tile))
            acc_sym = 0.5 * (acc + tl.trans(acc))
            idx = tl.arange(0, BLOCK)
            res = b_coeff * a_sym + c_coeff * acc_sym + tl.where(idx[:, None] == idx[None, :], a_coeff, 0.0)
            b_desc.store([m_off, tn * BLOCK], res.to(tl.bfloat16))
        else:
            res_bf = (b_coeff * a_tile + c_coeff * acc).to(tl.bfloat16)
            b_desc.store([m_off, tn * BLOCK], res_bf)
            b_desc.store([n_off, tm * BLOCK], tl.trans(res_bf))

    @triton.jit
    def _batched_ns_poly_bf16_ptr_kernel(
        A_ptr,          # (K, R, R) symmetric contiguous BF16
        B_ptr,          # (K, R, R) contiguous BF16 output
        R,
        a_coeff,
        b_coeff,
        c_coeff,
        BLOCK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NUM_STAGES: tl.constexpr,
    ):
        """Universal 1-launch upper-triangle `B = a*I + b*A + c*(A @ A)` for arbitrary `(K, R, R)`."""
        pid_tri = tl.program_id(0)
        pid_k = tl.program_id(1).to(tl.int64)
        tm, tn = _tri_pid_to_mn(pid_tri)

        R64 = tl.full((), R, tl.int64)
        mat_off = pid_k * (R64 * R64)
        a_base = A_ptr + mat_off
        b_base = B_ptr + mat_off

        rm = tm.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rn = tn.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rm_mask = rm < R64
        rn_mask = rn < R64
        rk_offs = tl.arange(0, BLOCK_K).to(tl.int64)

        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)

        if tm == tn:
            for k0 in tl.range(0, R, BLOCK_K, num_stages=NUM_STAGES, warp_specialize=False):
                kc = k0.to(tl.int64) + rk_offs
                km = kc < R64
                am = tl.load(
                    a_base + rm[:, None] * R64 + kc[None, :],
                    mask=rm_mask[:, None] & km[None, :],
                    other=0.0,
                )
                acc = tl.dot(am, tl.trans(am), acc)
            out_mask = rm_mask[:, None] & rm_mask[None, :]
            a_tile = tl.load(a_base + rm[:, None] * R64 + rm[None, :], mask=out_mask, other=0.0).to(tl.float32)
            a_sym = 0.5 * (a_tile + tl.trans(a_tile))
            acc_sym = 0.5 * (acc + tl.trans(acc))
            idx = tl.arange(0, BLOCK)
            diag_mask = idx[:, None] == idx[None, :]
            res = b_coeff * a_sym + c_coeff * acc_sym + tl.where(diag_mask, a_coeff, 0.0)
            tl.store(b_base + rm[:, None] * R64 + rm[None, :], res.to(tl.bfloat16), mask=out_mask)
        else:
            for k0 in tl.range(0, R, BLOCK_K, num_stages=NUM_STAGES, warp_specialize=False):
                kc = k0.to(tl.int64) + rk_offs
                km = kc < R64
                am = tl.load(
                    a_base + rm[:, None] * R64 + kc[None, :],
                    mask=rm_mask[:, None] & km[None, :],
                    other=0.0,
                )
                an = tl.load(
                    a_base + rn[:, None] * R64 + kc[None, :],
                    mask=rn_mask[:, None] & km[None, :],
                    other=0.0,
                )
                acc = tl.dot(am, tl.trans(an), acc)
            upper_mask = rm_mask[:, None] & rn_mask[None, :]
            a_tile = tl.load(a_base + rm[:, None] * R64 + rn[None, :], mask=upper_mask, other=0.0).to(tl.float32)
            res_bf = (b_coeff * a_tile + c_coeff * acc).to(tl.bfloat16)
            tl.store(b_base + rm[:, None] * R64 + rn[None, :], res_bf, mask=upper_mask)
            lower_mask = rn_mask[:, None] & rm_mask[None, :]
            tl.store(b_base + rn[:, None] * R64 + rm[None, :], tl.trans(res_bf), mask=lower_mask)


# =============================================================================
# Wave-5B Pure-BF16 Upper-Triangle SYRK & Fused A^2+Poly Dispatch Helpers
# =============================================================================

VALID_SYRK_NS_MODES: frozenset[str] = frozenset({"auto", "bf16_tma", "bf16_triton", "cublas"})


@dataclass(frozen=True)
class SyrkNSDispatchConfig:
    """Resolved per-bucket Pure-BF16 SYRK + Fused `A^2+Poly` dispatch configuration."""

    use_syrk: bool
    use_poly: bool
    syrk_precision: str  # "cublas" | "bf16_tma" | "bf16_ptr"
    poly_precision: str  # "cublas" | "bf16_tma" | "bf16_ptr"
    min_r: int = 512


def _select_bf16_syrk_tile(R: int, C: int, K: int) -> tuple[int, int, int, int]:
    """Return `(BLOCK, BLOCK_K, num_stages, num_warps)` tuned for Blackwell 2-CTA/SM (`SMEM <= 96 KB`)."""
    if R >= 256 and K * ((R + 127) // 128) * (((R + 127) // 128) + 1) // 2 >= 64:
        return (128, 64, 3, 4)
    if R >= 128:
        return (64, 64, 4, 4)
    return (32, 32, 3, 4)


def resolve_syrk_ns_dispatch(
    K: int,
    R: int,
    C: int,
    *,
    mode: str = "auto",
    min_r: int = 512,
    device: torch.device | None = None,
) -> SyrkNSDispatchConfig:
    """Resolve Pure-BF16 upper-triangle SYRK + fused `A^2+Poly` dispatch for a `(K, R, C)` bucket."""
    m = str(mode).strip().lower()
    if m not in VALID_SYRK_NS_MODES:
        raise ValueError(f"Unknown syrk_ns_mode={mode!r}. Expected one of: {sorted(VALID_SYRK_NS_MODES)}")
    if m == "cublas" or R < int(min_r):
        return SyrkNSDispatchConfig(False, False, "cublas", "cublas", min_r=int(min_r))
    if m == "bf16_tma":
        return SyrkNSDispatchConfig(True, True, "bf16_tma", "bf16_tma", min_r=int(min_r))
    if m == "bf16_triton":
        return SyrkNSDispatchConfig(True, True, "bf16_ptr", "bf16_ptr", min_r=int(min_r))

    # mode == "auto": empirical Blackwell/Hopper (sm >= 90) Pure-BF16 dispatch:
    # - Wide large MLP buckets (R >= 1024, C > R, e.g. 2x2048x7680): 2D-TMA SYRK + 2D-TMA Poly.
    # - Large square / medium buckets (R >= 512): cuBLAS SYRK + fused upper-tri Poly (deletes _add_diag).
    if _supports_host_tma(device):
        if R >= 1024 and C > R:
            poly_prec = "bf16_tma" if (R % 128 == 0) else "bf16_ptr"
            return SyrkNSDispatchConfig(True, True, "bf16_tma", poly_prec, min_r=int(min_r))
        if R >= 512:
            poly_prec = "bf16_tma" if (R >= 1024 and R % 128 == 0) else "bf16_ptr"
            return SyrkNSDispatchConfig(False, True, "cublas", poly_prec, min_r=int(min_r))
    return SyrkNSDispatchConfig(False, False, "cublas", "cublas", min_r=int(min_r))


def triton_batched_syrk_bf16(
    X: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    use_tma: bool = True,
    block_size: int | None = None,
    block_k: int | None = None,
    num_stages: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Compute symmetric batched `out[k] = X[k] @ X[k]^T` over strictly upper-triangle tiles (`0.0` sym)."""
    if X.ndim != 3:
        raise ValueError(f"Expected 3D tensor (K, R, C), got shape {tuple(X.shape)}")
    K, R, C = int(X.shape[0]), int(X.shape[1]), int(X.shape[2])
    if out is None:
        out = torch.empty((K, R, R), device=X.device, dtype=X.dtype)
    elif tuple(out.shape) != (K, R, R) or out.dtype != X.dtype or out.device != X.device:
        raise ValueError(
            f"out must have shape {(K, R, R)}, dtype {X.dtype}, device {X.device}; "
            f"got {tuple(out.shape)}, {out.dtype}, {out.device}"
        )

    if not (_HAS_TRITON and X.is_cuda and X.dtype == torch.bfloat16):
        torch.bmm(X, X.mT, out=out)
        out.copy_((0.5 * (out.float() + out.mT.float())).to(out.dtype))
        return out

    Xc = X if X.is_contiguous() else X.contiguous()
    if not out.is_contiguous():
        raise ValueError("out tensor must be contiguous for triton_batched_syrk_bf16")

    d_blk, d_bk, d_st, d_nw = _select_bf16_syrk_tile(R, C, K)
    blk = int(block_size or d_blk)
    bk = int(block_k or d_bk)
    st = int(num_stages or d_st)
    nw = int(num_warps or d_nw)

    while 2 * blk * bk * 2 * st > 98304 and st > 1:
        st -= 1

    nt = triton.cdiv(R, blk)
    grid = (nt * (nt + 1) // 2, K)
    can_2d_tma = (
        bool(use_tma)
        and _supports_host_tma(Xc.device)
        and (R % blk == 0)
        and (C % bk == 0)
        and (R >= blk)
        and (C >= bk)
        and (Xc.data_ptr() % 16 == 0)
        and (out.data_ptr() % 16 == 0)
    )
    if can_2d_tma:
        x_desc = _TritonTensorDescriptor.from_tensor(Xc.view(K * R, C), block_shape=[blk, bk])
        a_desc = _TritonTensorDescriptor.from_tensor(out.view(K * R, R), block_shape=[blk, blk])
        _batched_syrk_bf16_2dtma_kernel[grid](
            x_desc, a_desc, R, C, BLOCK=blk, BLOCK_K=bk, NUM_STAGES=st, num_warps=nw
        )
    else:
        _batched_syrk_bf16_ptr_kernel[grid](
            Xc, out, R, C, BLOCK=blk, BLOCK_K=bk, NUM_STAGES=st, num_warps=nw
        )
    return out


def triton_batched_ns_poly_from_A(
    A: torch.Tensor,
    a: float,
    b: float,
    c: float,
    *,
    out: torch.Tensor | None = None,
    use_tma: bool = True,
    block_size: int | None = None,
    block_k: int | None = None,
    num_stages: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Compute symmetric `out[k] = a*I + b*A[k] + c*(A[k] @ A[k])` in 1 launch over upper-tri tiles."""
    if A.ndim != 3 or int(A.shape[1]) != int(A.shape[2]):
        raise ValueError(f"Expected square batched tensor (K, R, R), got shape {tuple(A.shape)}")
    K, R = int(A.shape[0]), int(A.shape[1])
    if out is None:
        out = torch.empty((K, R, R), device=A.device, dtype=A.dtype)
    elif tuple(out.shape) != (K, R, R) or out.dtype != A.dtype or out.device != A.device:
        raise ValueError(
            f"out must have shape {(K, R, R)}, dtype {A.dtype}, device {A.device}; "
            f"got {tuple(out.shape)}, {out.dtype}, {out.device}"
        )

    if not (_HAS_TRITON and A.is_cuda and A.dtype == torch.bfloat16):
        torch.baddbmm(A, A, A, beta=float(b), alpha=float(c), out=out)
        torch.diagonal(out, dim1=-2, dim2=-1).add_(float(a))
        out.copy_((0.5 * (out.float() + out.mT.float())).to(out.dtype))
        return out

    Ac = A if A.is_contiguous() else A.contiguous()
    if not out.is_contiguous():
        raise ValueError("out tensor must be contiguous for triton_batched_ns_poly_from_A")

    d_blk, d_bk, d_st, d_nw = _select_bf16_syrk_tile(R, R, K)
    blk = int(block_size or d_blk)
    bk = int(block_k or d_bk)
    st = int(num_stages or d_st)
    nw = int(num_warps or d_nw)

    while 2 * blk * bk * 2 * st > 98304 and st > 1:
        st -= 1

    nt = triton.cdiv(R, blk)
    grid = (nt * (nt + 1) // 2, K)
    can_2d_tma = (
        bool(use_tma)
        and _supports_host_tma(Ac.device)
        and (R % blk == 0)
        and (R % bk == 0)
        and (R >= blk)
        and (R >= bk)
        and (Ac.data_ptr() % 16 == 0)
        and (out.data_ptr() % 16 == 0)
    )
    if can_2d_tma:
        a2d = Ac.view(K * R, R)
        a_desc = _TritonTensorDescriptor.from_tensor(a2d, block_shape=[blk, bk])
        a_sq_desc = _TritonTensorDescriptor.from_tensor(a2d, block_shape=[blk, blk])
        b_desc = _TritonTensorDescriptor.from_tensor(out.view(K * R, R), block_shape=[blk, blk])
        _batched_ns_poly_bf16_2dtma_kernel[grid](
            a_desc,
            a_sq_desc,
            b_desc,
            R,
            float(a),
            float(b),
            float(c),
            BLOCK=blk,
            BLOCK_K=bk,
            NUM_STAGES=st,
            num_warps=nw,
        )
    else:
        _batched_ns_poly_bf16_ptr_kernel[grid](
            Ac,
            out,
            R,
            float(a),
            float(b),
            float(c),
            BLOCK=blk,
            BLOCK_K=bk,
            NUM_STAGES=st,
            num_warps=nw,
        )
    return out


# =============================================================================
# Coefficient / Scaling Helpers & Standalone Newton-Schulz Utility
# =============================================================================


def _normalize_ns_precond(ns_precond: str = "none", spec_norm_init: bool = False) -> str:
    """Normalize Step-0 Gram-reuse NS preconditioning mode ('none', 'specnorm', or 'aol')."""
    val = str(ns_precond or "none").lower().strip()
    if val in ("none", "", "off", "false"):
        return "specnorm" if spec_norm_init else "none"
    aliases = {
        "specnorm": "specnorm",
        "spec_norm": "specnorm",
        "spectral": "specnorm",
        "aol": "aol",
        "turbo": "aol",
        "turbo_aol": "aol",
    }
    if val not in aliases:
        raise ValueError(
            f"Unknown ns_precond {ns_precond!r}. Expected 'none', 'specnorm', or 'aol'."
        )
    return aliases[val]


def _apply_step0_ns_precond_(
    x: torch.Tensor,
    A: torch.Tensor,
    *,
    ns_precond: str,
    safety_factor: float,
    eps: float,
) -> None:
    """Apply zero-extra-GEMM Step-0 Gram-reuse preconditioning in-place on `(x, A)`.

    Computes all norms/row-sums in FP32 to avoid BF16 squaring overflow, strictly preserves
    zero matrices & zero-padded super-bucket regions, and is 100% CUDA-Graph safe.
    """
    if ns_precond == "none":
        return
    sf = float(safety_factor)
    if ns_precond == "specnorm":
        # Scalar spectral upper bound: ||X||_2 = ||A||_2^{1/2} <= ||A||_F^{1/2}.
        # Zero-alloc FP32 reduction directly from BF16 A; strictly unbiased polar(X).
        a_norm = torch.linalg.vector_norm(A, dim=(1, 2), dtype=torch.float32)  # (K,)
        inv_s = torch.where(
            a_norm > 0.0,
            (a_norm.sqrt() * sf + eps).reciprocal(),
            torch.zeros_like(a_norm),
        )
        inv_s_3d = inv_s.view(-1, 1, 1)
        x.mul_(inv_s_3d.to(x.dtype))
        A.mul_((inv_s_3d * inv_s_3d).to(A.dtype))
        return
    if ns_precond == "aol":
        # Turbo-Muon AOL (Boissin et al., arXiv:2512.04632): D_ii = (sum_j |A_ij|)^{-1/2} / sf.
        # Zero-alloc FP32 row-L1 reduction directly from BF16 A; Schur's test guarantees ||(D/sf)A(D/sf)||_2 <= 1/sf^2.
        row_sum = torch.linalg.vector_norm(A, ord=1, dim=-1, dtype=torch.float32)  # (K, r)
        d_f = torch.where(
            row_sum > 0.0,
            row_sum.clamp_min(eps).rsqrt().mul_(1.0 / sf),
            torch.zeros_like(row_sum),
        )
        d = d_f.to(x.dtype)
        x.mul_(d.unsqueeze(-1))
        A.mul_(d.unsqueeze(-1)).mul_(d.unsqueeze(-2))
        return
    raise ValueError(f"Unknown ns_precond: {ns_precond!r}")


def resolve_ns_coefficients(
    ns_mode: str = "jordan",
    ns_steps: int = 5,
    ns_coefficients: tuple[float, float, float] | Sequence[tuple[float, float, float]] | None = None,
) -> tuple[tuple[tuple[float, float, float], ...], float]:
    """Resolve per-step quintic Newton-Schulz `(a, b, c)` schedule and default safety factor."""
    if ns_steps < 1:
        raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
    raw_mode = ns_mode.lower()
    if raw_mode in ("polar_express_6", "pe6"):
        mode = "polar_express"
        eff_steps = 6 if ns_steps == 5 else int(ns_steps)
    elif raw_mode in ("polar_express_aol5", "pe_aol5", "pe5_polished"):
        mode = "polar_express_aol5"
        eff_steps = 5 if ns_steps in (5, 6) else int(ns_steps)
    else:
        mode = "jordan" if raw_mode in ("jordan", "quintic") else raw_mode
        eff_steps = int(ns_steps)
    if mode not in ("jordan", "polar_express", "polar_express_aol5"):
        raise ValueError(
            f"Unknown ns_mode {ns_mode!r}. Expected 'jordan', 'quintic', 'polar_express', "
            f"'polar_express_6', or 'polar_express_aol5'."
        )

    default_sf = (
        POLAR_EXPRESS_SAFETY_FACTOR if mode in ("polar_express", "polar_express_aol5") else 1.0
    )

    if ns_coefficients is not None:
        seq = list(ns_coefficients)
        if len(seq) == 3 and all(isinstance(x, (int, float)) for x in seq):
            triple = (float(seq[0]), float(seq[1]), float(seq[2]))
            return (triple,) * eff_steps, default_sf
        if len(seq) != eff_steps:
            raise ValueError(
                f"Expected ns_coefficients to be a 3-tuple or sequence of length ns_steps={eff_steps}, "
                f"got length {len(seq)}"
            )
        parsed: list[tuple[float, float, float]] = []
        for idx, item in enumerate(seq):
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise ValueError(f"ns_coefficients[{idx}] must be a 3-tuple (a, b, c), got {item!r}")
            parsed.append((float(item[0]), float(item[1]), float(item[2])))
        return tuple(parsed), default_sf

    if mode == "jordan":
        return (JORDAN_NS_COEFFICIENTS,) * eff_steps, 1.0

    if mode == "polar_express_aol5":
        if eff_steps <= len(POLAR_EXPRESS_AOL5_COEFFICIENTS):
            return POLAR_EXPRESS_AOL5_COEFFICIENTS[:eff_steps], POLAR_EXPRESS_SAFETY_FACTOR
        extra = (_CLASSIC_QUINTIC_COEFFICIENTS,) * (eff_steps - len(POLAR_EXPRESS_AOL5_COEFFICIENTS))
        return POLAR_EXPRESS_AOL5_COEFFICIENTS + extra, POLAR_EXPRESS_SAFETY_FACTOR

    # Polar Express minimax schedule (extend beyond 5 steps with classic quintic refinement)
    if eff_steps <= len(POLAR_EXPRESS_COEFFICIENTS):
        return POLAR_EXPRESS_COEFFICIENTS[:eff_steps], POLAR_EXPRESS_SAFETY_FACTOR
    extra = (_CLASSIC_QUINTIC_COEFFICIENTS,) * (eff_steps - len(POLAR_EXPRESS_COEFFICIENTS))
    return POLAR_EXPRESS_COEFFICIENTS + extra, POLAR_EXPRESS_SAFETY_FACTOR


def muon_scale_factor(
    m: int,
    n: int,
    scale_mode: str = "moonlight",
    *,
    mup_gamma: float = 1.0,
    mup_d_ref: int = 2048,
) -> float:
    """Compute Muon aspect-ratio update scale for an `(m, n)` weight matrix."""
    mode = _normalize_scale_mode(scale_mode)
    if mode == "moonlight":
        # Matches AdamW update RMS (~0.2) across all rectangular shapes (Liu et al. 2025)
        return 0.2 * math.sqrt(float(max(m, n)))
    if mode == "sqrt_ratio":
        # Canonical Jordan et al. (2024) scaling: sqrt(max(1, fan_out / fan_in))
        return math.sqrt(max(1.0, float(m) / float(n)))
    if mode == "mup_okls":
        # muP down-projection damped Moonlight scaling matching OKLS aspect-ratio transfer:
        # leaves square (QKV/O) & fan-out (w1: m > n) identical to Moonlight while damping
        # wide fan-in down-projections (w2: m < n) by (sqrt(m / n))^mup_gamma.
        return 0.2 * math.sqrt(float(max(m, n))) * (min(1.0, math.sqrt(float(m) / float(n))) ** float(mup_gamma))
    if mode == "mup_okls_anchored":
        # Spectral-muP width-anchored scaling (Gen 7 Spec Section 3.3): bit-exact to `mup_okls`
        # at `min(m, n) == mup_d_ref` (2048) while scaling narrower/wider streams by
        # `min(2.0, sqrt(mup_d_ref / min(m, n)))` so dual-width architectures (e.g. d_hi=512
        # alongside d_lo=2048 in CorrDeltaGridV4 / DeltaTok-v5) learn at 1.0x spectral muP parity.
        base = 0.2 * math.sqrt(float(max(m, n))) * (min(1.0, math.sqrt(float(m) / float(n))) ** float(mup_gamma))
        if mup_d_ref <= 0:
            return base
        anchor = min(2.0, math.sqrt(float(mup_d_ref) / float(min(m, n))))
        return base * anchor
    raise ValueError(
        f"Unknown scale_mode {scale_mode!r}. Expected 'moonlight', 'sqrt_ratio', 'mup_okls', or 'mup_okls_anchored'."
    )


def _normalize_scale_mode(raw: str) -> str:
    val = str(raw).lower()
    aliases = {
        "moonlight": "moonlight",
        "match_rms_adamw": "moonlight",
        "sqrt_ratio": "sqrt_ratio",
        "original": "sqrt_ratio",
        "jordan": "sqrt_ratio",
        "mup_okls": "mup_okls",
        "mup": "mup_okls",
        "mup_okls_anchored": "mup_okls_anchored",
        "mup_anchored": "mup_okls_anchored",
    }
    if val not in aliases:
        raise ValueError(
            f"Unknown scale_mode {raw!r}. Expected 'moonlight', 'sqrt_ratio', 'mup_okls', or 'mup_okls_anchored'."
        )
    return aliases[val]


@torch.no_grad()
def newton_schulz_orthogonalize(
    G: torch.Tensor,
    *,
    ns_steps: int = 5,
    ns_mode: str = "jordan",
    ns_coefficients: tuple[float, float, float] | Sequence[tuple[float, float, float]] | None = None,
    ns_precond: str = "none",
    spec_norm_init: bool = False,
    eps: float = 1e-7,
    safety_factor: float | None = None,
    use_bf16: bool | None = None,
) -> torch.Tensor:
    """Compute approximate polar factor UV^T of 2D `(m, n)` or 3D `(K, m, n)` tensor via quintic NS.

    Transposes tall matrices (`m > n`) so the Gram matrix `A = X @ X^T` always operates
    on `min(m, n)`, normalizes in FP32 by `||G||_F * safety_factor + eps`, optionally applies
    zero-extra-GEMM Step-0 Gram-reuse preconditioning (`ns_precond='specnorm'` or `'aol'`),
    and executes `ns_steps` iterations of `A = X @ X^T`, `B = b * A + c * (A @ A)`,
    `X = a * X + B @ X` in BF16 on CUDA Tensor Cores (FP32 fallback on CPU / `use_bf16=False`).
    """
    if G.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor, got shape {tuple(G.shape)}")
    step_coeffs, default_sf = resolve_ns_coefficients(ns_mode, ns_steps, ns_coefficients)
    sf = default_sf if safety_factor is None else float(safety_factor)
    if sf <= 0.0:
        raise ValueError(f"safety_factor must be > 0, got {sf}")
    precond = _normalize_ns_precond(ns_precond, spec_norm_init)
    pack_sf = 1.0 if precond != "none" else sf

    is_2d = G.ndim == 2
    X_in = G.unsqueeze(0) if is_2d else G
    m, n = int(X_in.shape[-2]), int(X_in.shape[-1])
    transposed = m > n
    if transposed:
        X_in = X_in.mT

    # Normalize in FP32 to preserve precision and avoid BF16 norm underflow
    X_f = X_in.to(torch.float32)
    norms = torch.linalg.vector_norm(X_f, dim=(1, 2), keepdim=True)
    X_f = X_f / (norms * pack_sf + eps)

    run_bf16 = (X_f.is_cuda if use_bf16 is None else (bool(use_bf16) and X_f.is_cuda))
    work_dtype = torch.bfloat16 if run_bf16 else torch.float32
    x = X_f.to(work_dtype).contiguous()
    x_next = torch.empty_like(x)
    K, r, _ = x.shape
    A = torch.empty((K, r, r), device=x.device, dtype=work_dtype)
    B = torch.empty((K, r, r), device=x.device, dtype=work_dtype)

    ctx = no_tf32() if (work_dtype == torch.float32 and x.is_cuda) else contextlib.nullcontext()
    with ctx:
        for step_idx, (a, b, c) in enumerate(step_coeffs):
            torch.bmm(x, x.mT, out=A)
            if step_idx == 0 and precond != "none":
                _apply_step0_ns_precond_(
                    x, A, ns_precond=precond, safety_factor=sf, eps=eps
                )
            torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
            torch.baddbmm(x, B, x, beta=a, alpha=1.0, out=x_next)
            x, x_next = x_next, x

    if transposed:
        x = x.mT
    return x.squeeze(0) if is_2d else x


# =============================================================================
# Shape-Bucketed Execution Plan Dataclasses
# =============================================================================


@dataclass
class _OrientationSlice:
    """Exact-shape sub-bucket inside a canonical `(r, c)` NS bucket."""

    device: torch.device
    m: int
    n: int
    transposed: bool
    bucket_slice: slice
    scale_factor: float
    params: list[torch.nn.Parameter]
    M_buf: torch.Tensor
    U_buf: torch.Tensor
    norm_row_wise: bool = True
    V_buf: torch.Tensor | None = None
    scale_vec_buf: torch.Tensor | None = None
    cautious_buf: torch.Tensor | None = None
    step_counts: list[int] = field(default_factory=list)
    p_ptrs_dev: torch.Tensor | None = None
    g_ptrs_dev: torch.Tensor | None = None
    p_ptrs_cpu: torch.Tensor | None = None
    g_ptrs_cpu: torch.Tensor | None = None
    cached_p_ptrs: tuple[int, ...] = ()
    cached_g_ptrs: tuple[int, ...] = ()
    p_ptr_ring: _EventGuardedPinnedRing | None = None
    g_ptr_ring: _EventGuardedPinnedRing | None = None
    norms_buf: torch.Tensor | None = None
    v_mean_buf: torch.Tensor | None = None


@dataclass
class _CanonicalBucket:
    """Contiguous canonical `(K, r, c)` (`r <= c`) Newton-Schulz bucket with static scratch."""

    device: torch.device
    r: int
    c: int
    count: int
    ns_dtype: torch.dtype
    X0_buf: torch.Tensor
    X1_buf: torch.Tensor
    A_buf: torch.Tensor
    B_buf: torch.Tensor
    out_buf: torch.Tensor
    slices: list[_OrientationSlice] = field(default_factory=list)
    _aol_d_buf: torch.Tensor | None = None


@dataclass
class _PaddedSuperBucket:
    """Zero-padded super-bucket merging heterogeneous shapes into one `(K, R, C)` (`R <= C`) NS call."""

    device: torch.device
    R: int
    C: int
    count: int
    ns_dtype: torch.dtype
    params: list[torch.nn.Parameter]
    orig_m: list[int]
    orig_n: list[int]
    transposed: list[bool]
    norm_row_wise: list[bool]
    scale_factors: list[float]
    m_offs: list[int]
    mn_list: list[int]
    max_mn: int
    v_offs: list[int]
    v_lens: list[int]
    max_vlen: int
    step_counts: list[int]

    # Contiguous flat FP32 state & scratch buffers
    M_flat: torch.Tensor
    U_flat: torch.Tensor
    NormSq_buf: torch.Tensor
    V_flat: torch.Tensor | None
    V_mean_flat: torch.Tensor | None
    Scale_flat: torch.Tensor | None

    # Static zero-padded NS scratch buffers (K, R, C) & (K, R, R)
    X0_buf: torch.Tensor
    X1_buf: torch.Tensor
    A_buf: torch.Tensor
    B_buf: torch.Tensor
    out_buf: torch.Tensor

    # Static CUDA metadata tables for fused Triton pack / NorMuon-scale / unpack-apply
    p_ptrs_dev: torch.Tensor | None = None
    g_ptrs_dev: torch.Tensor | None = None
    p_ptrs_cpu: torch.Tensor | None = None
    g_ptrs_cpu: torch.Tensor | None = None
    cached_p_ptrs: tuple[int, ...] = ()
    cached_g_ptrs: tuple[int, ...] = ()
    m_offs_dev: torch.Tensor | None = None
    mn_dev: torch.Tensor | None = None
    orig_m_dev: torch.Tensor | None = None
    orig_n_dev: torch.Tensor | None = None
    trans_dev: torch.Tensor | None = None
    norm_row_dev: torch.Tensor | None = None
    scale_fac_dev: torch.Tensor | None = None
    v_offs_dev: torch.Tensor | None = None
    v_len_dev: torch.Tensor | None = None
    p_ptr_ring: _EventGuardedPinnedRing | None = None
    g_ptr_ring: _EventGuardedPinnedRing | None = None
    param_group_indices: list[int] = field(default_factory=list)
    lr_mult_dev: torch.Tensor | None = None
    wd_mult_dev: torch.Tensor | None = None
    lr_mult_ring: _EventGuardedPinnedRing | None = None
    wd_mult_ring: _EventGuardedPinnedRing | None = None
    cached_lr_mult: tuple[float, ...] = ()
    cached_wd_mult: tuple[float, ...] = ()
    _aol_d_buf: torch.Tensor | None = None


def _cluster_padded_buckets(
    params: list[torch.nn.Parameter],
    max_padded_buckets: int,
) -> list[tuple[torch.device, int, int, list[torch.nn.Parameter]]]:
    """Greedily cluster heterogeneous `(r_i, c_i)` matrices into `<= max_padded_buckets` super-buckets.

    Minimizes extra padded quintic Newton-Schulz FLOPs `(K * R^2 * (R + 2C))` at every merge step,
    then pads `(R, C)` up to a multiple of 16 on CUDA for optimal BF16 Tensor Core alignment.
    Zero-padding outside `[:r_i, :c_i]` is 100% mathematically invariant (`0.00e+00` error) under
    any odd polynomial Newton-Schulz / Polar Express iteration.
    """
    by_dev: dict[torch.device, dict[tuple[int, int], list[torch.nn.Parameter]]] = {}
    for p in params:
        m, n = matrix_shape_2d(p, allow_conv2d=True, allow_conv3d=True)
        r, c = (n, m) if m > n else (m, n)
        by_dev.setdefault(p.device, {}).setdefault((r, c), []).append(p)

    result: list[tuple[torch.device, int, int, list[torch.nn.Parameter]]] = []
    for device, shape_map in by_dev.items():
        # Each cluster: [R, C, plist]
        clusters: list[list[Any]] = [
            [r, c, list(plist)] for (r, c), plist in shape_map.items()
        ]

        def _flops(r_v: int, c_v: int, k_v: int) -> int:
            return k_v * r_v * r_v * (r_v + 2 * c_v)

        while len(clusters) > max_padded_buckets:
            best_cost = None
            best_pair = (0, 1)
            n_cl = len(clusters)
            for i in range(n_cl):
                ri, ci, pi = clusters[i]
                fi = _flops(ri, ci, len(pi))
                for j in range(i + 1, n_cl):
                    rj, cj, pj = clusters[j]
                    rm = ri if ri >= rj else rj
                    cm = ci if ci >= cj else cj
                    delta = _flops(rm, cm, len(pi) + len(pj)) - (fi + _flops(rj, cj, len(pj)))
                    if best_cost is None or delta < best_cost:
                        best_cost = delta
                        best_pair = (i, j)
            i, j = best_pair
            ri, ci, pi = clusters[i]
            rj, cj, pj = clusters[j]
            clusters[i] = [max(ri, rj), max(ci, cj), pi + pj]
            clusters.pop(j)

        # Deterministic ordering by (R, C)
        clusters.sort(key=lambda cl: (cl[0], cl[1]))
        for r_v, c_v, plist in clusters:
            if device.type == "cuda":
                r_pad = ((r_v + 15) // 16) * 16
                c_pad = ((c_v + 15) // 16) * 16
            else:
                r_pad, c_pad = r_v, c_v
            result.append((device, r_pad, c_pad, plist))
    return result


@dataclass
class _GroupPlan:
    """Cached canonical shape-bucketed (or zero-padded super-bucketed) plan for one param group."""

    param_keys: tuple[tuple[int, torch.device, tuple[int, int]], ...]
    canonical_buckets: list[_CanonicalBucket] = field(default_factory=list)
    super_buckets: list[_PaddedSuperBucket] = field(default_factory=list)
    all_params: list[torch.nn.Parameter] = field(default_factory=list)
    is_single_cuda_device: bool = False
    cg_scalars_dev: torch.Tensor | None = None
    cg_scalars_cpu: torch.Tensor | None = None
    cg_ring_slot: int = 0
    cg_warmup_done: bool = False
    cg_graph: Any = None
    cg_phase_graphs: tuple[Any, Any, Any] | None = None
    cg_key: tuple[Any, ...] | None = None
    cg_phase_key: tuple[Any, ...] | None = None
    cg_last_key: tuple[Any, ...] | None = None
    cg_capture_count: int = 0
    cg_mono_capture_count: int = 0
    cg_phase_capture_count: int = 0
    cg_scalar_ring: _EventGuardedPinnedRing | None = None
    cg_warmed_streams: set[int] = field(default_factory=set)
    canon_cg_packed_sendbuf: bool = False
    canon_cg_phase_packed_sendbuf: bool = False
    sb_cg_packed_sendbuf: bool = False
    is_unified_multigroup: bool = False


# =============================================================================
# MuonOptimizer & NorMuonOptimizer
# =============================================================================


class MuonOptimizer(torch.optim.Optimizer):
    """B300-optimized Muon & NorMuon optimizer for 2D hidden matrix (and 4D Conv2d) weights.

    Supports:
      - Vanilla Muon (Jordan et al. 2024 / Moonlight Liu et al. 2025) via `normuon=False` (default).
      - NorMuon (Li et al. 2025, *"NorMuon: Making Muon more efficient and scalable"*) via
        `normuon=True` (or `@register_optimizer("normuon")`): norm-preserving per-neuron second-moment
        RMS normalization fused directly into the Triton apply kernels (`< 0.05 ms`, `< 0.01%` VRAM).
      - Optional Cautious masking (Liang et al. 2024) via `cautious=True`.
      - Transparent 2D `nn.Linear` and 4D `nn.Conv2d` (zero-copy `(C_out, C_in*kH*kW)` view) support.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        *,
        momentum: float = 0.95,
        nesterov: bool = True,
        nesterov_alpha: float = 1.0,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
        ns_mode: str = "jordan",
        ns_coefficients: tuple[float, float, float] | Sequence[tuple[float, float, float]] | None = None,
        ns_precond: str = "none",
        spec_norm_init: bool = False,
        eps: float = 1e-7,
        safety_factor: float | None = None,
        scale_mode: str = "moonlight",
        mup_gamma: float = 1.0,
        mup_d_ref: int = 2048,
        normuon: bool = False,
        beta2: float = 0.95,
        normuon_eps: float = 1e-10,
        normuon_axis: str = "long",
        cautious: bool = False,
        cautious_wd: bool = False,
        adamc_wd: bool = False,
        max_padded_buckets: int = 0,
        use_cudagraph: bool = False,
        use_bf16_ns: bool | None = None,
        use_triton: bool = True,
        fast_ns: bool = True,
        syrk_ns_mode: str = "auto",
        profile_timings: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"Invalid momentum: {momentum} (expected [0, 1))")
        if nesterov_alpha < 0.0 or not math.isfinite(float(nesterov_alpha)):
            raise ValueError(f"Invalid nesterov_alpha: {nesterov_alpha} (expected >= 0)")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if not (0.0 < beta2 < 1.0):
            raise ValueError(f"Invalid beta2: {beta2} (expected (0, 1))")
        if normuon_eps <= 0.0:
            raise ValueError(f"Invalid normuon_eps: {normuon_eps}")
        if mup_d_ref < 0:
            raise ValueError(f"Invalid mup_d_ref: {mup_d_ref} (expected >= 0)")
        norm_axis = str(normuon_axis).lower()
        if norm_axis not in ("long", "row"):
            raise ValueError(f"Invalid normuon_axis: {normuon_axis!r} (expected 'long' or 'row')")

        step_coeffs, default_sf = resolve_ns_coefficients(ns_mode, ns_steps, ns_coefficients)
        sf = default_sf if safety_factor is None else float(safety_factor)
        if sf <= 0.0:
            raise ValueError(f"Invalid safety_factor: {sf}")
        norm_precond = _normalize_ns_precond(ns_precond, spec_norm_init)
        norm_scale_mode = _normalize_scale_mode(scale_mode)

        # Do NOT include "base_lr" in defaults so HybridOptimizer / create_optimizer
        # can manage per-group base_lr cleanly without clobbering schedules.
        defaults: dict[str, Any] = {
            "lr": float(lr),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "nesterov_alpha": float(nesterov_alpha),
            "weight_decay": float(weight_decay),
        }
        super().__init__(params, defaults)

        for group in self.param_groups:
            group.setdefault("base_lr", float(group["lr"]))
            for p in group["params"]:
                if p.ndim not in (2, 4, 5):
                    raise ValueError(
                        f"MuonOptimizer only supports 2D matrix parameters (or 4D/5D Conv weights), "
                        f"got shape {tuple(p.shape)}"
                    )
                if torch.is_complex(p):
                    raise ValueError("MuonOptimizer does not support complex parameters")

        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.nesterov_alpha = float(nesterov_alpha)
        self.ns_steps = len(step_coeffs)
        self.ns_mode = ns_mode.lower()
        self.step_coeffs = step_coeffs
        self.ns_precond = norm_precond
        self.eps = float(eps)
        self.safety_factor = float(sf)
        self._pack_safety_factor = 1.0 if norm_precond != "none" else float(sf)
        self.scale_mode = norm_scale_mode
        self.mup_gamma = float(mup_gamma)
        self.mup_d_ref = int(mup_d_ref)
        self.normuon = bool(normuon)
        self.beta2 = float(beta2)
        self.normuon_eps = float(normuon_eps)
        self.normuon_axis = norm_axis
        self.cautious = bool(cautious)
        self.cautious_wd = bool(cautious_wd)
        self.adamc_wd = bool(adamc_wd)
        if max_padded_buckets < 0:
            raise ValueError(f"Invalid max_padded_buckets: {max_padded_buckets}")
        self.max_padded_buckets = int(max_padded_buckets)
        self.use_cudagraph = bool(use_cudagraph)
        self.use_bf16_ns = use_bf16_ns
        self.use_triton = bool(use_triton)
        self.fast_ns = bool(fast_ns)
        norm_syrk_mode = str(syrk_ns_mode).strip().lower()
        if norm_syrk_mode not in VALID_SYRK_NS_MODES:
            raise ValueError(
                f"Invalid syrk_ns_mode={syrk_ns_mode!r}. Expected one of: {sorted(VALID_SYRK_NS_MODES)}"
            )
        self.syrk_ns_mode = norm_syrk_mode
        self.profile_timings = bool(profile_timings)
        self._supports_native_clip_scale: bool = True

        self._group_plans: dict[int, _GroupPlan] = {}
        self._recorder = StepTimingRecorder(use_cuda=False, enabled=self.profile_timings)
        self.last_step_timings: dict[str, float] = {k: 0.0 for k in _MATRIX_TIMING_KEYS}
        self._fused_clip_scale: torch.Tensor | None = None
        self._sendbuf_sharding: Any = None
        self._sendbuf_phase: str = "mlp"
        self._sendbuf_cache: dict[int, tuple[tuple[int, ...], Any]] = {}
        self._sendbuf_packed_this_step: bool = False

    def _invalidate_cudagraphs(self) -> None:
        for plan in self._group_plans.values():
            plan.cg_graph = None
            plan.cg_phase_graphs = None
            plan.cg_key = None
            plan.cg_phase_key = None
            plan.cg_last_key = None
            plan.cg_capture_count = 0
            plan.cg_mono_capture_count = 0
            plan.cg_phase_capture_count = 0

    def set_profile_timings(self, enabled: bool) -> None:
        """Toggle per-phase CUDA timing without invalidating cached dual-slot CUDAGraphs."""
        en = bool(enabled)
        self.profile_timings = en
        self._recorder.configure(enabled=en)

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        """Bind or clear a static 0-D GPU `clip_scale` buffer for Pass-1 register fusion."""
        self._fused_clip_scale = clip_scale
        self._invalidate_cudagraphs()

    def set_fused_sendbuf(self, sharding: Any | None, phase: str = "mlp") -> None:
        """Bind or clear fused BF16 `send_buf` writeback inside the apply Triton kernel."""
        self._sendbuf_sharding = sharding
        self._sendbuf_phase = str(phase)
        self._sendbuf_cache.clear()
        self._invalidate_cudagraphs()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        # Immediately rebuild contiguous bucket buffers so restored momentum/NorMuon state
        # is copied into this optimizer's own storage and never aliases another instance.
        self._group_plans.clear()
        can_unify_sb, non_empty_groups = self._can_unify_superbucket_groups()
        if can_unify_sb:
            self._get_or_build_unified_superbucket_plan(non_empty_groups)
            return
        for group_idx, group in enumerate(self.param_groups):
            if group["params"]:
                self._get_or_build_plan(group_idx, group)

    def _ns_dtype_for(self, device: torch.device) -> torch.dtype:
        if device.type != "cuda":
            return torch.float32
        if self.use_bf16_ns is None or self.use_bf16_ns:
            return torch.bfloat16
        return torch.float32

    def _build_padded_superbucket_plan(
        self,
        plan_key: int,
        params: list[torch.nn.Parameter],
        param_keys: tuple[tuple[int, torch.device, tuple[int, int]], ...],
        *,
        param_to_group_idx: dict[int, int] | None = None,
        is_unified_multigroup: bool = False,
    ) -> _GroupPlan:
        for p in params:
            if p.ndim not in (2, 4, 5):
                raise ValueError(
                    f"MuonOptimizer only supports 2D matrix parameters (or 4D/5D Conv weights), "
                    f"got shape {tuple(p.shape)}"
                )

        clusters = _cluster_padded_buckets(params, self.max_padded_buckets)
        super_buckets: list[_PaddedSuperBucket] = []
        devices_seen: set[torch.device] = set()

        for device, R, C, plist in clusters:
            devices_seen.add(device)
            K = len(plist)
            ns_dtype = self._ns_dtype_for(device)

            orig_m: list[int] = []
            orig_n: list[int] = []
            transposed: list[bool] = []
            norm_row_wise: list[bool] = []
            scale_factors: list[float] = []
            m_offs: list[int] = []
            mn_list: list[int] = []
            v_offs: list[int] = []
            v_lens: list[int] = []

            cur_m_off = 0
            cur_v_off = 0
            for p in plist:
                m_i, n_i = matrix_shape_2d(p, allow_conv2d=True, allow_conv3d=True)
                tr_i = m_i > n_i
                nr_i = (self.normuon_axis == "row") or (m_i >= n_i)
                v_len_i = m_i if nr_i else n_i
                mn_i = m_i * n_i

                orig_m.append(m_i)
                orig_n.append(n_i)
                transposed.append(tr_i)
                norm_row_wise.append(nr_i)
                scale_factors.append(
                    muon_scale_factor(
                        m_i, n_i, self.scale_mode, mup_gamma=self.mup_gamma, mup_d_ref=self.mup_d_ref
                    )
                )
                m_offs.append(cur_m_off)
                mn_list.append(mn_i)
                v_offs.append(cur_v_off)
                v_lens.append(v_len_i)
                cur_m_off += mn_i
                cur_v_off += v_len_i

            M_flat = torch.zeros((cur_m_off,), device=device, dtype=torch.float32)
            U_flat = torch.empty((cur_m_off,), device=device, dtype=torch.float32)
            NormSq_buf = torch.zeros((K,), device=device, dtype=torch.float32)

            V_flat = (
                torch.zeros((cur_v_off,), device=device, dtype=torch.float32)
                if self.normuon
                else None
            )
            V_mean_flat = (
                torch.empty((cur_v_off,), device=device, dtype=torch.float32)
                if self.normuon
                else None
            )
            Scale_flat = (
                torch.ones((cur_v_off,), device=device, dtype=torch.float32)
                if self.normuon
                else None
            )

            step_counts: list[int] = []
            for idx_p, p in enumerate(plist):
                st = self.state[p]
                m_i, n_i = orig_m[idx_p], orig_n[idx_p]
                off_m, mn_i = m_offs[idx_p], mn_list[idx_p]
                m_view = M_flat[off_m : off_m + mn_i].view(m_i, n_i)
                existing = st.get("momentum_buffer")
                if existing is not None and existing.numel() == mn_i:
                    m_view.copy_(existing.to(device=device, dtype=torch.float32).view(m_i, n_i))
                st["momentum_buffer"] = m_view

                if V_flat is not None:
                    off_v, vl_i = v_offs[idx_p], v_lens[idx_p]
                    v_view = V_flat[off_v : off_v + vl_i]
                    existing_v = st.get("second_momentum_buffer")
                    if existing_v is not None and existing_v.numel() == vl_i:
                        v_view.copy_(existing_v.to(device=device, dtype=torch.float32).view(vl_i))
                    st["second_momentum_buffer"] = v_view
                    step_val = int(st.get("step", 0))
                    st["step"] = step_val
                    step_counts.append(step_val)
                else:
                    step_counts.append(0)

            X0_buf = torch.zeros((K, R, C), device=device, dtype=ns_dtype)
            X1_buf = torch.zeros((K, R, C), device=device, dtype=ns_dtype)
            A_buf = torch.empty((K, R, R), device=device, dtype=ns_dtype)
            B_buf = torch.empty((K, R, R), device=device, dtype=ns_dtype)
            out_buf = X1_buf if (len(self.step_coeffs) % 2 == 1) else X0_buf

            p_ptrs_dev = g_ptrs_dev = p_ptrs_cpu = g_ptrs_cpu = None
            p_ptr_ring = g_ptr_ring = None
            lr_mult_dev = wd_mult_dev = None
            lr_mult_ring = wd_mult_ring = None
            cached_p_ptrs: tuple[int, ...] = ()
            m_offs_dev = mn_dev = orig_m_dev = orig_n_dev = trans_dev = None
            norm_row_dev = scale_fac_dev = v_offs_dev = v_len_dev = None
            pg_indices = (
                [param_to_group_idx[id(p)] for p in plist]
                if param_to_group_idx is not None
                else [plan_key] * K
            )

            if device.type == "cuda":
                cached_p_ptrs = tuple(p.data_ptr() for p in plist)
                p_ptrs_dev = torch.tensor(cached_p_ptrs, device=device, dtype=torch.int64)
                g_ptrs_dev = torch.empty(K, device=device, dtype=torch.int64)
                p_ptr_ring = _EventGuardedPinnedRing(K, torch.int64, device)
                g_ptr_ring = _EventGuardedPinnedRing(K, torch.int64, device)
                m_offs_dev = torch.tensor(m_offs, device=device, dtype=torch.int64)
                mn_dev = torch.tensor(mn_list, device=device, dtype=torch.int64)
                orig_m_dev = torch.tensor(orig_m, device=device, dtype=torch.int32)
                orig_n_dev = torch.tensor(orig_n, device=device, dtype=torch.int32)
                trans_dev = torch.tensor([1 if t else 0 for t in transposed], device=device, dtype=torch.int32)
                norm_row_dev = torch.tensor([1 if r else 0 for r in norm_row_wise], device=device, dtype=torch.int32)
                scale_fac_dev = torch.tensor(scale_factors, device=device, dtype=torch.float32)
                v_offs_dev = torch.tensor(v_offs, device=device, dtype=torch.int64)
                v_len_dev = torch.tensor(v_lens, device=device, dtype=torch.int32)
                if is_unified_multigroup:
                    lr_mult_dev = torch.ones(K, device=device, dtype=torch.float32)
                    wd_mult_dev = torch.ones(K, device=device, dtype=torch.float32)
                    lr_mult_ring = _EventGuardedPinnedRing(K, torch.float32, device)
                    wd_mult_ring = _EventGuardedPinnedRing(K, torch.float32, device)

            super_buckets.append(
                _PaddedSuperBucket(
                    device=device,
                    R=R,
                    C=C,
                    count=K,
                    ns_dtype=ns_dtype,
                    params=plist,
                    orig_m=orig_m,
                    orig_n=orig_n,
                    transposed=transposed,
                    norm_row_wise=norm_row_wise,
                    scale_factors=scale_factors,
                    m_offs=m_offs,
                    mn_list=mn_list,
                    max_mn=max(mn_list),
                    v_offs=v_offs,
                    v_lens=v_lens,
                    max_vlen=max(v_lens),
                    step_counts=step_counts,
                    M_flat=M_flat,
                    U_flat=U_flat,
                    NormSq_buf=NormSq_buf,
                    V_flat=V_flat,
                    V_mean_flat=V_mean_flat,
                    Scale_flat=Scale_flat,
                    X0_buf=X0_buf,
                    X1_buf=X1_buf,
                    A_buf=A_buf,
                    B_buf=B_buf,
                    out_buf=out_buf,
                    p_ptrs_dev=p_ptrs_dev,
                    g_ptrs_dev=g_ptrs_dev,
                    p_ptrs_cpu=p_ptrs_cpu,
                    g_ptrs_cpu=g_ptrs_cpu,
                    cached_p_ptrs=cached_p_ptrs,
                    cached_g_ptrs=(),
                    m_offs_dev=m_offs_dev,
                    mn_dev=mn_dev,
                    orig_m_dev=orig_m_dev,
                    orig_n_dev=orig_n_dev,
                    trans_dev=trans_dev,
                    norm_row_dev=norm_row_dev,
                    scale_fac_dev=scale_fac_dev,
                    v_offs_dev=v_offs_dev,
                    v_len_dev=v_len_dev,
                    p_ptr_ring=p_ptr_ring,
                    g_ptr_ring=g_ptr_ring,
                    param_group_indices=pg_indices,
                    lr_mult_dev=lr_mult_dev,
                    wd_mult_dev=wd_mult_dev,
                    lr_mult_ring=lr_mult_ring,
                    wd_mult_ring=wd_mult_ring,
                )
            )

        is_single_cuda = len(devices_seen) == 1 and next(iter(devices_seen)).type == "cuda"
        cg_scalars_dev = None
        cg_scalar_ring = None
        if is_single_cuda:
            dev0 = next(iter(devices_seen))
            cg_scalars_dev = torch.zeros((3,), device=dev0, dtype=torch.float32)
            cg_scalar_ring = _EventGuardedPinnedRing(3, torch.float32, dev0)

        plan = _GroupPlan(
            param_keys=param_keys,
            canonical_buckets=[],
            super_buckets=super_buckets,
            all_params=[p for sb in super_buckets for p in sb.params],
            is_single_cuda_device=is_single_cuda,
            cg_scalars_dev=cg_scalars_dev,
            cg_scalar_ring=cg_scalar_ring,
            is_unified_multigroup=is_unified_multigroup,
        )
        self._group_plans[plan_key] = plan
        return plan

    def _can_unify_superbucket_groups(self) -> tuple[bool, list[int]]:
        """Return `(can_unify, non_empty_group_indices)` when multiple super-bucket groups can merge."""
        non_empty = [idx for idx, g in enumerate(self.param_groups) if g["params"]]
        if self.max_padded_buckets <= 0 or len(non_empty) <= 1:
            return False, non_empty
        g0 = self.param_groups[non_empty[0]]
        ref = (
            float(g0["momentum"]),
            bool(g0["nesterov"]),
            float(g0.get("nesterov_alpha", self.nesterov_alpha)),
        )
        for idx in non_empty[1:]:
            gi = self.param_groups[idx]
            cur = (
                float(gi["momentum"]),
                bool(gi["nesterov"]),
                float(gi.get("nesterov_alpha", self.nesterov_alpha)),
            )
            if cur != ref:
                return False, non_empty
        return True, non_empty

    def _get_or_build_unified_superbucket_plan(self, group_indices: list[int]) -> _GroupPlan:
        all_params: list[torch.nn.Parameter] = []
        param_to_g: dict[int, int] = {}
        for g_idx in group_indices:
            for p in self.param_groups[g_idx]["params"]:
                all_params.append(p)
                param_to_g[id(p)] = g_idx
        param_keys = tuple(
            (id(p), p.device, matrix_shape_2d(p, allow_conv2d=True, allow_conv3d=True))
            for p in all_params
        )
        cached = self._group_plans.get(-1)
        if cached is not None and cached.param_keys == param_keys:
            return cached
        return self._build_padded_superbucket_plan(
            -1,
            all_params,
            param_keys,
            param_to_group_idx=param_to_g,
            is_unified_multigroup=True,
        )

    def _get_or_build_plan(self, group_idx: int, group: dict[str, Any]) -> _GroupPlan:
        params: list[torch.nn.Parameter] = list(group["params"])
        param_keys = tuple(
            (id(p), p.device, matrix_shape_2d(p, allow_conv2d=True, allow_conv3d=True))
            for p in params
        )
        cached = self._group_plans.get(group_idx)
        if cached is not None and cached.param_keys == param_keys:
            return cached

        if self.max_padded_buckets > 0 and params:
            return self._build_padded_superbucket_plan(group_idx, params, param_keys)

        # Group by canonical (device, min(m, n), max(m, n)) preserving deterministic order,
        # and within each canonical bucket separate non-transposed (m <= n) vs transposed (m > n).
        canon_groups: dict[tuple[torch.device, int, int], dict[bool, list[torch.nn.Parameter]]] = {}
        for p in params:
            if p.ndim not in (2, 4, 5):
                raise ValueError(
                    f"MuonOptimizer only supports 2D matrix parameters (or 4D/5D Conv weights), "
                    f"got shape {tuple(p.shape)}"
                )
            m, n = matrix_shape_2d(p, allow_conv2d=True, allow_conv3d=True)
            r, c = (n, m) if m > n else (m, n)
            transposed = m > n
            key = (p.device, r, c)
            by_orient = canon_groups.setdefault(key, {False: [], True: []})
            by_orient[transposed].append(p)

        canonical_buckets: list[_CanonicalBucket] = []
        for (device, r, c), by_orient in canon_groups.items():
            wide_list = by_orient[False]
            tall_list = by_orient[True]
            total_k = len(wide_list) + len(tall_list)
            ns_dtype = self._ns_dtype_for(device)

            X0_buf = torch.empty((total_k, r, c), device=device, dtype=ns_dtype)
            X1_buf = torch.empty((total_k, r, c), device=device, dtype=ns_dtype)
            A_buf = torch.empty((total_k, r, r), device=device, dtype=ns_dtype)
            B_buf = torch.empty((total_k, r, r), device=device, dtype=ns_dtype)

            slices: list[_OrientationSlice] = []
            offset = 0
            for transposed, plist in ((False, wide_list), (True, tall_list)):
                if not plist:
                    continue
                k_sub = len(plist)
                m_sub, n_sub = (c, r) if transposed else (r, c)
                M_buf = torch.zeros((k_sub, m_sub, n_sub), device=device, dtype=torch.float32)
                U_buf = torch.empty((k_sub, m_sub, n_sub), device=device, dtype=torch.float32)

                norm_row_wise = (self.normuon_axis == "row") or (m_sub >= n_sub)
                v_len = m_sub if norm_row_wise else n_sub
                V_buf = (
                    torch.zeros((k_sub, v_len), device=device, dtype=torch.float32)
                    if self.normuon
                    else None
                )
                scale_vec_buf = (
                    torch.ones((k_sub, v_len), device=device, dtype=torch.float32)
                    if self.normuon
                    else None
                )
                cautious_buf = (
                    torch.ones((k_sub,), device=device, dtype=torch.float32)
                    if self.cautious
                    else None
                )
                step_counts: list[int] = []

                # Attach zero-copy FP32 state views to self.state[p]
                for idx_p, p in enumerate(plist):
                    st = self.state[p]
                    existing = st.get("momentum_buffer")
                    if existing is not None and existing.numel() == m_sub * n_sub:
                        M_buf[idx_p].copy_(
                            existing.to(device=device, dtype=torch.float32).view(m_sub, n_sub)
                        )
                    st["momentum_buffer"] = M_buf[idx_p]
                    if V_buf is not None:
                        existing_v = st.get("second_momentum_buffer")
                        if existing_v is not None and existing_v.numel() == v_len:
                            V_buf[idx_p].copy_(
                                existing_v.to(device=device, dtype=torch.float32).view(v_len)
                            )
                        st["second_momentum_buffer"] = V_buf[idx_p]
                        step_val = int(st.get("step", 0))
                        st["step"] = step_val
                        step_counts.append(step_val)
                    else:
                        step_counts.append(0)

                p_ptrs_dev: torch.Tensor | None = None
                g_ptrs_dev: torch.Tensor | None = None
                p_ptrs_cpu: torch.Tensor | None = None
                g_ptrs_cpu: torch.Tensor | None = None
                p_ptr_ring: _EventGuardedPinnedRing | None = None
                g_ptr_ring: _EventGuardedPinnedRing | None = None
                norms_buf: torch.Tensor | None = None
                v_mean_buf: torch.Tensor | None = None
                cached_p_ptrs: tuple[int, ...] = ()
                if device.type == "cuda":
                    cached_p_ptrs = tuple(p.data_ptr() for p in plist)
                    p_ptrs_dev = torch.tensor(cached_p_ptrs, device=device, dtype=torch.int64)
                    g_ptrs_dev = torch.empty(k_sub, device=device, dtype=torch.int64)
                    p_ptr_ring = _EventGuardedPinnedRing(k_sub, torch.int64, device)
                    g_ptr_ring = _EventGuardedPinnedRing(k_sub, torch.int64, device)
                    norms_buf = torch.empty((k_sub,), device=device, dtype=torch.float32)
                    if self.normuon:
                        v_mean_buf = torch.empty((k_sub, v_len), device=device, dtype=torch.float32)

                slices.append(
                    _OrientationSlice(
                        device=device,
                        m=m_sub,
                        n=n_sub,
                        transposed=transposed,
                        bucket_slice=slice(offset, offset + k_sub),
                        scale_factor=muon_scale_factor(
                            m_sub,
                            n_sub,
                            self.scale_mode,
                            mup_gamma=self.mup_gamma,
                            mup_d_ref=self.mup_d_ref,
                        ),
                        params=plist,
                        M_buf=M_buf,
                        U_buf=U_buf,
                        norm_row_wise=norm_row_wise,
                        V_buf=V_buf,
                        scale_vec_buf=scale_vec_buf,
                        cautious_buf=cautious_buf,
                        step_counts=step_counts,
                        p_ptrs_dev=p_ptrs_dev,
                        g_ptrs_dev=g_ptrs_dev,
                        p_ptrs_cpu=p_ptrs_cpu,
                        g_ptrs_cpu=g_ptrs_cpu,
                        cached_p_ptrs=cached_p_ptrs,
                        cached_g_ptrs=(),
                        p_ptr_ring=p_ptr_ring,
                        g_ptr_ring=g_ptr_ring,
                        norms_buf=norms_buf,
                        v_mean_buf=v_mean_buf,
                    )
                )
                offset += k_sub

            canonical_buckets.append(
                _CanonicalBucket(
                    device=device,
                    r=r,
                    c=c,
                    count=total_k,
                    ns_dtype=ns_dtype,
                    X0_buf=X0_buf,
                    X1_buf=X1_buf,
                    A_buf=A_buf,
                    B_buf=B_buf,
                    out_buf=X0_buf,
                    slices=slices,
                )
            )

        devices_seen = {b.device for b in canonical_buckets}
        is_single_cuda = len(devices_seen) == 1 and next(iter(devices_seen)).type == "cuda"
        cg_scalars_dev = None
        cg_scalar_ring = None
        if is_single_cuda:
            dev0 = next(iter(devices_seen))
            cg_scalars_dev = torch.zeros((3,), device=dev0, dtype=torch.float32)
            cg_scalar_ring = _EventGuardedPinnedRing(3, torch.float32, dev0)

        plan = _GroupPlan(
            param_keys=param_keys,
            canonical_buckets=canonical_buckets,
            all_params=[p for b in canonical_buckets for sub in b.slices for p in sub.params],
            is_single_cuda_device=is_single_cuda,
            cg_scalars_dev=cg_scalars_dev,
            cg_scalar_ring=cg_scalar_ring,
        )
        self._group_plans[group_idx] = plan
        return plan

    def _can_use_triton_stats(self, sub: _OrientationSlice, grads: list[torch.Tensor]) -> bool:
        return (
            self.use_triton
            and _HAS_TRITON
            and sub.device.type == "cuda"
            and sub.g_ptrs_dev is not None
            and all(
                p.dtype == torch.float32 and g.dtype == torch.float32 and same_flat_layout(p, g)
                for p, g in zip(sub.params, grads)
            )
        )

    def _can_use_triton_apply(self, sub: _OrientationSlice) -> bool:
        return (
            self.use_triton
            and _HAS_TRITON
            and sub.device.type == "cuda"
            and sub.p_ptrs_dev is not None
            and all(p.dtype == torch.float32 and is_flat_contiguous(p) for p in sub.params)
        )

    @staticmethod
    def _refresh_ptr_table(
        ptrs: tuple[int, ...],
        cached: tuple[int, ...],
        dev_buf: torch.Tensor,
        cpu_buf: torch.Tensor | None,
    ) -> tuple[int, ...]:
        if ptrs == cached:
            return cached
        if cpu_buf is not None:
            for idx, ptr in enumerate(ptrs):
                cpu_buf[idx] = ptr
            dev_buf.copy_(cpu_buf, non_blocking=cpu_buf.is_pinned())
        else:
            dev_buf.copy_(torch.tensor(ptrs, device=dev_buf.device, dtype=torch.int64))
        return ptrs

    def _run_stats_slice(
        self,
        bucket: _CanonicalBucket,
        sub: _OrientationSlice,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float = 1.0,
    ) -> tuple[bool, list[bool] | None]:
        """Update FP32 momentum, compute Nesterov/MARS-alpha direction, normalize, and pack into `bucket.X0_buf`.

        Returns `(any_active, active_mask)` where `active_mask is None` on the all-active fast path.
        """
        raw_grads = [p.grad for p in sub.params]
        if all(g is None for g in raw_grads):
            return False, []

        all_present = all(g is not None for g in raw_grads)
        dst = bucket.X0_buf[sub.bucket_slice]
        sf = self._pack_safety_factor
        eps = self.eps

        if all_present:
            grads: list[torch.Tensor] = [g.detach() for g in raw_grads if g is not None]
            for g in grads:
                if g.is_sparse:
                    raise RuntimeError("MuonOptimizer does not support sparse gradients")

            cs = self._fused_clip_scale
            use_cs_triton = cs is not None and cs.device == sub.device
            if self._can_use_triton_stats(sub, grads) and (cs is None or use_cs_triton):
                assert sub.g_ptrs_dev is not None
                cur_g_ptrs = tuple(g.data_ptr() for g in grads)
                if cur_g_ptrs != sub.cached_g_ptrs:
                    if sub.g_ptr_ring is not None:
                        sub.g_ptr_ring.copy_to_device(cur_g_ptrs, sub.g_ptrs_dev)
                        sub.cached_g_ptrs = cur_g_ptrs
                    else:
                        sub.cached_g_ptrs = self._refresh_ptr_table(
                            cur_g_ptrs, sub.cached_g_ptrs, sub.g_ptrs_dev, sub.g_ptrs_cpu
                        )
                k_sub = len(grads)
                mn = sub.m * sub.n
                block = 1024
                cs_arg = cs if (use_cs_triton and cs is not None) else sub.M_buf
                _muon_stats_pass1_kernel[(triton.cdiv(mn, block), k_sub)](
                    sub.M_buf,
                    sub.g_ptrs_dev,
                    sub.U_buf,
                    cs_arg,
                    mn,
                    momentum,
                    nesterov_alpha,
                    NESTEROV=nesterov,
                    HAS_CLIP_SCALE=use_cs_triton,
                    BLOCK=block,
                    num_warps=8,
                )
                u_src = sub.U_buf if nesterov else sub.M_buf
                if sub.norms_buf is not None:
                    torch.linalg.vector_norm(u_src, dim=(1, 2), out=sub.norms_buf)
                    norms = sub.norms_buf
                else:
                    norms = torch.linalg.vector_norm(u_src, dim=(1, 2))
                out_bf16 = bucket.ns_dtype == torch.bfloat16
                if sub.transposed:
                    _muon_norm_pack_trans_kernel[
                        (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
                    ](
                        u_src,
                        dst,
                        norms,
                        sub.m,
                        sub.n,
                        mn,
                        sf,
                        eps,
                        OUT_BF16=out_bf16,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        num_warps=8,
                    )
                else:
                    _muon_norm_pack_contig_kernel[(triton.cdiv(mn, block), k_sub)](
                        u_src,
                        dst,
                        norms,
                        mn,
                        sf,
                        eps,
                        OUT_BF16=out_bf16,
                        BLOCK=block,
                        num_warps=8,
                    )
                return True, None

            # Vectorized PyTorch path (CPU / BF16 grads / non-contiguous or mixed-layout grads / use_triton=False)
            g_2d_list = [
                param_as_2d(g, allow_conv2d=True, allow_conv3d=True, ref=p)
                for p, g in zip(sub.params, grads)
            ]
            if len(g_2d_list) == 1:
                sub.U_buf[0].copy_(g_2d_list[0])
            elif all(g.dtype == torch.float32 for g in g_2d_list):
                torch.stack(g_2d_list, dim=0, out=sub.U_buf)
            else:
                for idx_g, g in enumerate(g_2d_list):
                    sub.U_buf[idx_g].copy_(g)
            if cs is not None:
                sub.U_buf.copy_(_safe_scale_tensor(sub.U_buf, cs))

            sub.M_buf.mul_(momentum).add_(sub.U_buf)
            if nesterov:
                if nesterov_alpha != 1.0:
                    sub.U_buf.mul_(nesterov_alpha)
                sub.U_buf.add_(sub.M_buf, alpha=momentum)
            else:
                sub.U_buf.copy_(sub.M_buf)

            norms = torch.linalg.vector_norm(sub.U_buf, dim=(1, 2), keepdim=True)
            sub.U_buf.div_(norms.mul_(sf).add_(eps))
            if sub.transposed:
                dst.copy_(sub.U_buf.mT)
            else:
                dst.copy_(sub.U_buf)
            return True, None

        # Partial grad=None path: leave inactive momentum buffers untouched & zero their NS slot
        cs = self._fused_clip_scale
        active_mask: list[bool] = []
        for idx_p, (p, g) in enumerate(zip(sub.params, raw_grads)):
            if g is None:
                dst[idx_p].zero_()
                active_mask.append(False)
                continue
            if g.is_sparse:
                raise RuntimeError("MuonOptimizer does not support sparse gradients")
            g_f = param_as_2d(g.detach(), allow_conv2d=True, allow_conv3d=True, ref=p).to(torch.float32)
            if cs is not None:
                g_f = _safe_scale_tensor(g_f, cs)
            m_i = sub.M_buf[idx_p]
            m_i.mul_(momentum).add_(g_f)
            if nesterov:
                u_i = (
                    g_f.add(m_i, alpha=momentum)
                    if nesterov_alpha == 1.0
                    else g_f.mul(nesterov_alpha).add_(m_i, alpha=momentum)
                )
            else:
                u_i = m_i
            norm_i = torch.linalg.vector_norm(u_i)
            x_i = u_i / (norm_i * sf + eps)
            dst[idx_p].copy_(x_i.T if sub.transposed else x_i)
            active_mask.append(True)
        return True, active_mask

    def _run_ns_bucket(self, bucket: _CanonicalBucket) -> None:
        """Execute `ns_steps` batched quintic Newton-Schulz iterations on `bucket`."""
        x = bucket.X0_buf
        x_next = bucket.X1_buf
        A = bucket.A_buf
        B = bucket.B_buf
        precond = self.ns_precond

        if (
            self.fast_ns
            and self.use_triton
            and _HAS_TRITON
            and bucket.ns_dtype == torch.bfloat16
            and bucket.device.type == "cuda"
        ):
            K, R, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            sf = float(self.safety_factor)
            eps = float(self.eps)
            d_buf = bucket._aol_d_buf
            if precond == "aol" and (
                d_buf is None or d_buf.shape != (K, R) or d_buf.device != x.device
            ):
                d_buf = torch.empty((K, R), device=x.device, dtype=torch.bfloat16)
                bucket._aol_d_buf = d_buf

            blk_l1 = 512 if R >= 512 else (256 if R >= 256 else 128)
            grid_x = (triton.cdiv(R * C, 2048), K)
            grid_a = (triton.cdiv(R * R, 2048), K)
            use_fast_bmm = R >= 128
            grid_diag = (triton.cdiv(R, 256), K)
            syrk_cfg = resolve_syrk_ns_dispatch(
                K, R, C, mode=self.syrk_ns_mode, min_r=512, device=x.device
            )

            for step_idx, (a, b, c) in enumerate(self.step_coeffs):
                if syrk_cfg.use_syrk:
                    triton_batched_syrk_bf16(
                        x, out=A, use_tma=(syrk_cfg.syrk_precision == "bf16_tma")
                    )
                else:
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
                if syrk_cfg.use_poly:
                    triton_batched_ns_poly_from_A(
                        A,
                        float(a),
                        float(b),
                        float(c),
                        out=B,
                        use_tma=(syrk_cfg.poly_precision == "bf16_tma"),
                    )
                    torch.bmm(B, x, out=x_next)
                else:
                    torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
                    if use_fast_bmm:
                        _add_diag_bf16_kernel[grid_diag](B, R, float(a), BLOCK=256, num_warps=4)
                        torch.bmm(B, x, out=x_next)
                    else:
                        torch.baddbmm(x, B, x, beta=a, alpha=1.0, out=x_next)
                x, x_next = x_next, x

            bucket.out_buf = x
            return

        ctx = (
            no_tf32()
            if (bucket.ns_dtype == torch.float32 and bucket.device.type == "cuda")
            else contextlib.nullcontext()
        )
        with ctx:
            for step_idx, (a, b, c) in enumerate(self.step_coeffs):
                torch.bmm(x, x.mT, out=A)
                if step_idx == 0 and precond != "none":
                    _apply_step0_ns_precond_(
                        x, A, ns_precond=precond, safety_factor=self.safety_factor, eps=self.eps
                    )
                torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
                torch.baddbmm(x, B, x, beta=a, alpha=1.0, out=x_next)
                x, x_next = x_next, x

        bucket.out_buf = x

    def _update_normuon_scales(
        self,
        sub: _OrientationSlice,
        u_canon: torch.Tensor,
        active_mask: list[bool] | None,
    ) -> torch.Tensor:
        """Update per-neuron second-moment EMA and compute exact norm-preserving scale vector."""
        assert sub.V_buf is not None and sub.scale_vec_buf is not None
        beta2 = self.beta2
        eps_v = self.normuon_eps
        # Determine reduction dim on canonical tensor u_canon:
        #   - transposed=True  -> u_canon is (K, n, m), norm_row_wise=True -> reduce dim=1 (n) -> (K, m)
        #   - transposed=False -> u_canon is (K, m, n):
        #       norm_row_wise=True  -> reduce dim=2 (n) -> (K, m)
        #       norm_row_wise=False -> reduce dim=1 (m) -> (K, n)
        red_dim = 1 if (sub.transposed or not sub.norm_row_wise) else 2
        if (
            self.use_triton
            and _HAS_TRITON
            and u_canon.is_cuda
            and u_canon.is_contiguous()
            and sub.v_mean_buf is not None
        ):
            k_sub, r_u, c_u = (int(u_canon.shape[0]), int(u_canon.shape[1]), int(u_canon.shape[2]))
            v_len = int(sub.v_mean_buf.shape[1])
            _canon_normuon_vmean_kernel[(triton.cdiv(v_len, 32), k_sub)](
                u_canon,
                sub.v_mean_buf,
                r_u,
                c_u,
                REDUCE_DIM1=(red_dim == 1),
                BLOCK_V=32,
                BLOCK_J=256,
                num_warps=8,
            )
            v_mean = sub.v_mean_buf
        else:
            v_mean = u_canon.to(torch.float32).square().mean(dim=red_dim)  # (K, v_len)

        if active_mask is None:
            for idx_p, p in enumerate(sub.params):
                sub.step_counts[idx_p] += 1
                self.state[p]["step"] = sub.step_counts[idx_p]
            s0 = sub.step_counts[0]
            uniform_step = all(s == s0 for s in sub.step_counts)
            v_len = int(sub.V_buf.shape[1])
            if (
                uniform_step
                and self.use_triton
                and _HAS_TRITON
                and sub.device.type == "cuda"
                and v_len <= 8192
            ):
                inv_bc2 = 1.0 / (1.0 - (beta2**s0))
                block_v = 1 << (max(1, v_len) - 1).bit_length()
                block_v = max(64, block_v)
                vm_c = v_mean.contiguous()
                _normuon_v_ema_scale_kernel[(len(sub.params),)](
                    vm_c,
                    sub.V_buf,
                    sub.scale_vec_buf,
                    v_len,
                    beta2,
                    inv_bc2,
                    eps_v,
                    BLOCK_V=block_v,
                    num_warps=4 if block_v <= 1024 else 8,
                )
                return sub.scale_vec_buf

            sub.V_buf.lerp_(v_mean, 1.0 - beta2)
            # Fast uniform-step bias correction
            if uniform_step:
                inv_bc2 = 1.0 / (1.0 - (beta2**s0))
                v_hat = sub.V_buf * inv_bc2
            else:
                bc_vec = torch.tensor(
                    [1.0 / (1.0 - (beta2**s)) for s in sub.step_counts],
                    device=sub.device,
                    dtype=torch.float32,
                ).unsqueeze(-1)
                v_hat = sub.V_buf * bc_vec
            inv_rms = v_hat.clamp_min(eps_v).rsqrt()
            orig_norm_sq = v_mean.sum(dim=-1, keepdim=True)
            new_norm_sq = (v_mean * (inv_rms * inv_rms)).sum(dim=-1, keepdim=True)
            norm_ratio = torch.where(
                orig_norm_sq > 0.0,
                torch.sqrt(orig_norm_sq / new_norm_sq.clamp_min(1e-30)),
                torch.ones_like(orig_norm_sq),
            )
            torch.mul(inv_rms, norm_ratio, out=sub.scale_vec_buf)
            return sub.scale_vec_buf

        # Partial active_mask: leave inactive parameters' V_buf and step strictly untouched!
        for idx_p, (p, is_act) in enumerate(zip(sub.params, active_mask)):
            if not is_act:
                sub.scale_vec_buf[idx_p].fill_(1.0)
                continue
            sub.step_counts[idx_p] += 1
            t_i = sub.step_counts[idx_p]
            self.state[p]["step"] = t_i
            vm_i = v_mean[idx_p]
            sub.V_buf[idx_p].lerp_(vm_i, 1.0 - beta2)
            v_hat_i = sub.V_buf[idx_p] / (1.0 - (beta2**t_i))
            inv_rms_i = v_hat_i.clamp_min(eps_v).rsqrt()
            orig_sq = vm_i.sum()
            new_sq = (vm_i * (inv_rms_i * inv_rms_i)).sum()
            ratio = (
                torch.sqrt(orig_sq / new_sq.clamp_min(1e-30))
                if float(orig_sq.item()) > 0.0
                else torch.ones_like(orig_sq)
            )
            sub.scale_vec_buf[idx_p].copy_(inv_rms_i * ratio)
        return sub.scale_vec_buf

    def _resolve_sendbuf_entry(self, sub: _OrientationSlice) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        if self._sendbuf_sharding is None:
            return None
        p_ids = tuple(id(p) for p in sub.params)
        cached = self._sendbuf_cache.get(id(sub))
        if cached is not None and cached[0] == p_ids:
            return cached[1]
        entry = self._sendbuf_sharding.get_send_buf_and_offsets(
            self._sendbuf_phase, sub.params, comm_dtype=torch.bfloat16
        )
        self._sendbuf_cache[id(sub)] = (p_ids, entry)
        return entry

    def _run_apply_slice(
        self,
        bucket: _CanonicalBucket,
        sub: _OrientationSlice,
        lr: float,
        wd_factor: float,
        active_mask: list[bool] | None,
    ) -> bool:
        """Apply optional NorMuon scaling, optional cautious masking/CWD, decoupled WD, and step.

        Returns True iff every parameter in `sub` was written directly into BF16 `send_buf`.
        """
        eff_lr = lr * sub.scale_factor
        u_canon = bucket.out_buf[sub.bucket_slice]

        scale_vec: torch.Tensor | None = None
        if self.normuon:
            scale_vec = self._update_normuon_scales(sub, u_canon, active_mask)

        # Check whether Triton apply can run (when cautious=True, also requires layout-matched FP32 grads)
        can_triton = active_mask is None and self._can_use_triton_apply(sub)
        if can_triton and self.cautious:
            grads_opt = [p.grad for p in sub.params]
            if not (
                sub.g_ptrs_dev is not None
                and all(
                    g is not None and g.dtype == torch.float32 and same_flat_layout(p, g)
                    for p, g in zip(sub.params, grads_opt)
                )
            ):
                can_triton = False
            else:
                cur_g_ptrs = tuple(g.data_ptr() for g in grads_opt if g is not None)
                if cur_g_ptrs != sub.cached_g_ptrs:
                    if sub.g_ptr_ring is not None:
                        sub.g_ptr_ring.copy_to_device(cur_g_ptrs, sub.g_ptrs_dev)
                        sub.cached_g_ptrs = cur_g_ptrs
                    else:
                        sub.cached_g_ptrs = self._refresh_ptr_table(
                            cur_g_ptrs, sub.cached_g_ptrs, sub.g_ptrs_dev, sub.g_ptrs_cpu
                        )

        if can_triton:
            assert sub.p_ptrs_dev is not None
            cur_p_ptrs = tuple(p.data_ptr() for p in sub.params)
            if cur_p_ptrs != sub.cached_p_ptrs:
                if sub.p_ptr_ring is not None:
                    sub.p_ptr_ring.copy_to_device(cur_p_ptrs, sub.p_ptrs_dev)
                    sub.cached_p_ptrs = cur_p_ptrs
                else:
                    sub.cached_p_ptrs = self._refresh_ptr_table(
                        cur_p_ptrs, sub.cached_p_ptrs, sub.p_ptrs_dev, sub.p_ptrs_cpu
                    )
            k_sub = len(sub.params)
            mn = sub.m * sub.n
            g_ptrs_arg = sub.g_ptrs_dev if (self.cautious and sub.g_ptrs_dev is not None) else sub.p_ptrs_dev
            scale_arg = scale_vec if scale_vec is not None else sub.M_buf
            caut_arg = sub.cautious_buf if (self.cautious and sub.cautious_buf is not None) else sub.M_buf

            sb_entry = self._resolve_sendbuf_entry(sub)
            write_sb = bool(sb_entry is not None and sb_entry[2])
            sb_buf_arg = sb_entry[0] if (write_sb and sb_entry is not None) else sub.M_buf
            sb_offs_arg = sb_entry[1] if (write_sb and sb_entry is not None) else sub.p_ptrs_dev

            cs_apply = self._fused_clip_scale
            use_cs_apply = cs_apply is not None and cs_apply.device == sub.M_buf.device
            cs_apply_arg = cs_apply if (use_cs_apply and cs_apply is not None) else sub.M_buf

            if self.cautious:
                assert sub.cautious_buf is not None and sub.g_ptrs_dev is not None
                sub.cautious_buf.zero_()
                if sub.transposed:
                    _muon_cautious_count_trans_kernel[
                        (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
                    ](
                        u_canon,
                        sub.g_ptrs_dev,
                        sub.cautious_buf,
                        cs_apply_arg,
                        sub.m,
                        sub.n,
                        mn,
                        HAS_CLIP_SCALE=use_cs_apply,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        num_warps=8,
                    )
                else:
                    _muon_cautious_count_contig_kernel[(triton.cdiv(mn, 1024), k_sub)](
                        u_canon,
                        sub.g_ptrs_dev,
                        sub.cautious_buf,
                        cs_apply_arg,
                        mn,
                        HAS_CLIP_SCALE=use_cs_apply,
                        BLOCK=1024,
                        num_warps=8,
                    )
                sub.cautious_buf.div_(float(mn)).clamp_min_(1e-3).reciprocal_()

            if sub.transposed:
                _muon_apply_trans_kernel[
                    (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
                ](
                    sub.p_ptrs_dev,
                    g_ptrs_arg,
                    u_canon,
                    scale_arg,
                    caut_arg,
                    sb_buf_arg,
                    sb_offs_arg,
                    cs_apply_arg,
                    sub.m,
                    sub.n,
                    mn,
                    wd_factor,
                    -eff_lr,
                    HAS_NORMUON=self.normuon,
                    CAUTIOUS=self.cautious,
                    CAUTIOUS_WD=self.cautious_wd,
                    WRITE_SENDBUF=write_sb,
                    HAS_CLIP_SCALE=use_cs_apply,
                    BLOCK_M=64,
                    BLOCK_N=64,
                    num_warps=8,
                )
            else:
                block = 1024
                _muon_apply_contig_kernel[(triton.cdiv(mn, block), k_sub)](
                    sub.p_ptrs_dev,
                    g_ptrs_arg,
                    u_canon,
                    scale_arg,
                    caut_arg,
                    sb_buf_arg,
                    sb_offs_arg,
                    cs_apply_arg,
                    sub.m,
                    sub.n,
                    mn,
                    wd_factor,
                    -eff_lr,
                    HAS_NORMUON=self.normuon,
                    NORM_ROW=sub.norm_row_wise,
                    CAUTIOUS=self.cautious,
                    CAUTIOUS_WD=self.cautious_wd,
                    WRITE_SENDBUF=write_sb,
                    HAS_CLIP_SCALE=use_cs_apply,
                    BLOCK=block,
                    num_warps=8,
                )
            return write_sb

        u_orient = (u_canon.mT if sub.transposed else u_canon).to(torch.float32)
        if scale_vec is not None:
            if sub.norm_row_wise:
                u_orient = u_orient * scale_vec.unsqueeze(2)
            else:
                u_orient = u_orient * scale_vec.unsqueeze(1)

        if self.cautious:
            u_masked = u_orient.clone()
            cs_eager = self._fused_clip_scale
            for idx_p, p in enumerate(sub.params):
                if active_mask is not None and not active_mask[idx_p]:
                    continue
                assert p.grad is not None
                g_2d = param_as_2d(
                    p.grad.detach(), allow_conv2d=True, allow_conv3d=True, ref=p
                ).to(torch.float32)
                if cs_eager is not None:
                    g_2d = _safe_scale_tensor(g_2d, cs_eager)
                m_mask = (u_masked[idx_p] * g_2d) > 0.0
                c_sc = m_mask.to(torch.float32).mean().clamp_min(1e-3).reciprocal()
                u_masked[idx_p] = torch.where(m_mask, u_masked[idx_p] * c_sc, torch.zeros_like(u_masked[idx_p]))
            u_orient = u_masked

        if (
            active_mask is None
            and not self.cautious_wd
            and all(p.dtype == torch.float32 and p.ndim == 2 for p in sub.params)
        ):
            if wd_factor != 1.0:
                torch._foreach_mul_(sub.params, wd_factor)
            if u_orient.dtype == torch.float32 and u_orient.is_contiguous():
                torch._foreach_add_(sub.params, list(u_orient.unbind(0)), alpha=-eff_lr)
            else:
                sub.U_buf.copy_(u_orient)
                torch._foreach_add_(sub.params, list(sub.U_buf.unbind(0)), alpha=-eff_lr)
            return False

        for idx_p, p in enumerate(sub.params):
            if active_mask is not None and not active_mask[idx_p]:
                continue
            u_i = u_orient[idx_p].to(dtype=torch.float32)
            p_2d = param_as_2d(p.data, allow_conv2d=True, allow_conv3d=True)
            is_view = p_2d.data_ptr() == p.data.data_ptr()
            if p.dtype == torch.float32 and is_view:
                if wd_factor != 1.0:
                    if self.cautious_wd:
                        p_2d.mul_(torch.where((u_i * p_2d) > 0.0, wd_factor, 1.0))
                    else:
                        p_2d.mul_(wd_factor)
                p_2d.add_(u_i, alpha=-eff_lr)
            else:
                # Compute WD + step in FP32 so small lr*wd does not vanish under BF16/FP16 rounding
                p_f = p_2d.to(torch.float32)
                if wd_factor != 1.0:
                    if self.cautious_wd:
                        p_f.mul_(torch.where((u_i * p_f) > 0.0, wd_factor, 1.0))
                    else:
                        p_f.mul_(wd_factor)
                p_f.add_(u_i, alpha=-eff_lr)
                if is_view:
                    p_2d.copy_(p_f)
                else:
                    p.data.copy_(p_f.view_as(p.data))
        return False

    def _launch_sb_stats(
        self,
        plan: _GroupPlan,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float = 1.0,
    ) -> None:
        """Launch fused Triton super-bucket Pass 1 (mom+normsq+clip_scale) & Pass 2 (norm+pack+pad)."""
        sf = self._pack_safety_factor
        eps = self.eps
        block = 1024
        cs = self._fused_clip_scale
        for sb in plan.super_buckets:
            assert (
                sb.g_ptrs_dev is not None
                and sb.m_offs_dev is not None
                and sb.mn_dev is not None
                and sb.orig_m_dev is not None
                and sb.orig_n_dev is not None
                and sb.trans_dev is not None
            )
            use_cs = cs is not None and cs.device == sb.device
            cs_arg = cs if (use_cs and cs is not None) else sb.NormSq_buf
            sb.NormSq_buf.zero_()
            _sb_mom_normsq_kernel[(triton.cdiv(sb.max_mn, block), sb.count)](
                sb.g_ptrs_dev,
                sb.M_flat,
                sb.U_flat,
                sb.m_offs_dev,
                sb.mn_dev,
                sb.NormSq_buf,
                cs_arg,
                momentum,
                nesterov_alpha,
                NESTEROV=nesterov,
                HAS_CLIP_SCALE=use_cs,
                BLOCK=block,
                num_warps=8,
            )
            u_src = sb.U_flat if nesterov else sb.M_flat
            out_bf16 = sb.ns_dtype == torch.bfloat16
            _sb_norm_pack_pad_kernel[(triton.cdiv(sb.R, 64), triton.cdiv(sb.C, 64), sb.count)](
                u_src,
                sb.X0_buf,
                sb.m_offs_dev,
                sb.orig_m_dev,
                sb.orig_n_dev,
                sb.trans_dev,
                sb.NormSq_buf,
                sb.R,
                sb.C,
                sf,
                eps,
                OUT_BF16=out_bf16,
                BLOCK_R=64,
                BLOCK_C=64,
                num_warps=8,
            )

    def _launch_sb_decomp(self, plan: _GroupPlan) -> None:
        """Launch batched quintic NS / Polar Express on all zero-padded super-buckets."""
        for sb in plan.super_buckets:
            self._run_ns_bucket(sb)  # type: ignore[arg-type]

    def _launch_sb_apply(self, plan: _GroupPlan) -> None:
        """Launch fused Triton NorMuon V-EMA scale + unpack + per-matrix LR/WD + CWD + update.

        When a ZeRO-1 `send_buf` is bound and covers every parameter of a super-bucket, the apply
        kernel also writes BF16 weights into it (`plan.sb_cg_packed_sendbuf` records full coverage).
        """
        assert plan.cg_scalars_dev is not None
        has_mult = bool(plan.is_unified_multigroup)
        all_sent = self._sendbuf_sharding is not None
        for sb in plan.super_buckets:
            assert (
                sb.p_ptrs_dev is not None
                and sb.orig_m_dev is not None
                and sb.orig_n_dev is not None
                and sb.trans_dev is not None
                and sb.norm_row_dev is not None
                and sb.scale_fac_dev is not None
                and sb.v_offs_dev is not None
                and sb.v_len_dev is not None
            )
            scale_arg = sb.Scale_flat if (self.normuon and sb.Scale_flat is not None) else sb.M_flat
            if self.normuon:
                assert sb.V_flat is not None and sb.V_mean_flat is not None and sb.Scale_flat is not None
                _sb_normuon_vmean_kernel[(triton.cdiv(sb.max_vlen, 64), sb.count)](
                    sb.out_buf,
                    sb.V_mean_flat,
                    sb.v_offs_dev,
                    sb.v_len_dev,
                    sb.orig_m_dev,
                    sb.orig_n_dev,
                    sb.trans_dev,
                    sb.norm_row_dev,
                    sb.R,
                    sb.C,
                    BLOCK_V=64,
                    BLOCK_J=64,
                    num_warps=4,
                )
                _sb_normuon_vema_kernel[(sb.count,)](
                    sb.V_mean_flat,
                    sb.V_flat,
                    sb.Scale_flat,
                    sb.v_offs_dev,
                    sb.v_len_dev,
                    plan.cg_scalars_dev,
                    self.beta2,
                    self.normuon_eps,
                    BLOCK_V=1024,
                    num_warps=4,
                )

            lr_m_arg = sb.lr_mult_dev if (has_mult and sb.lr_mult_dev is not None) else sb.scale_fac_dev
            wd_m_arg = sb.wd_mult_dev if (has_mult and sb.wd_mult_dev is not None) else sb.scale_fac_dev
            sb_entry = self._resolve_sendbuf_entry(sb)  # type: ignore[arg-type]
            write_sb = bool(sb_entry is not None and sb_entry[2])
            if not write_sb:
                all_sent = False
            sb_buf_arg = sb_entry[0] if (write_sb and sb_entry is not None) else sb.M_flat
            sb_offs_arg = sb_entry[1] if (write_sb and sb_entry is not None) else sb.p_ptrs_dev
            _sb_unpack_apply_kernel[(triton.cdiv(sb.R, 64), triton.cdiv(sb.C, 64), sb.count)](
                sb.p_ptrs_dev,
                sb.out_buf,
                scale_arg,
                sb.v_offs_dev,
                sb.orig_m_dev,
                sb.orig_n_dev,
                sb.trans_dev,
                sb.norm_row_dev,
                sb.scale_fac_dev,
                lr_m_arg,
                wd_m_arg,
                plan.cg_scalars_dev,
                sb_buf_arg,
                sb_offs_arg,
                sb.R,
                sb.C,
                HAS_NORMUON=self.normuon,
                CAUTIOUS_WD=self.cautious_wd,
                HAS_MULT=has_mult,
                WRITE_SENDBUF=write_sb,
                BLOCK=64,
                num_warps=8,
            )
        plan.sb_cg_packed_sendbuf = bool(all_sent)

    def _step_superbucket_fallback(
        self,
        plan: _GroupPlan,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: StepTimingRecorder,
        nesterov_alpha: float = 1.0,
        group_lr_wd: dict[int, tuple[float, float]] | None = None,
    ) -> None:
        """Exact PyTorch fallback for super-buckets (CPU / BF16 params / partial grad=None / cautious)."""
        sf = self._pack_safety_factor
        eps = self.eps
        beta2 = self.beta2
        eps_v = self.normuon_eps
        cs = self._fused_clip_scale

        sb_active: list[list[bool]] = []
        with recorder.record("stats_ms"):
            for sb in plan.super_buckets:
                sb.X0_buf.zero_()
                act_list: list[bool] = []
                for idx_p, p in enumerate(sb.params):
                    g = p.grad
                    if g is None:
                        act_list.append(False)
                        continue
                    if g.is_sparse:
                        raise RuntimeError("MuonOptimizer does not support sparse gradients")
                    act_list.append(True)
                    m_i, n_i = sb.orig_m[idx_p], sb.orig_n[idx_p]
                    off_m, mn_i = sb.m_offs[idx_p], sb.mn_list[idx_p]
                    g_f = param_as_2d(g.detach(), allow_conv2d=True, allow_conv3d=True, ref=p).to(torch.float32)
                    if cs is not None:
                        g_f = _safe_scale_tensor(g_f, cs)
                    m_view = sb.M_flat[off_m : off_m + mn_i].view(m_i, n_i)
                    m_view.mul_(momentum).add_(g_f)
                    if nesterov:
                        u_i = (
                            g_f.add(m_view, alpha=momentum)
                            if nesterov_alpha == 1.0
                            else g_f.mul(nesterov_alpha).add_(m_view, alpha=momentum)
                        )
                    else:
                        u_i = m_view
                    norm_i = torch.linalg.vector_norm(u_i)
                    x_i = u_i / (norm_i * sf + eps)
                    if sb.transposed[idx_p]:
                        r_k, c_k = n_i, m_i
                        sb.X0_buf[idx_p, :r_k, :c_k].copy_(x_i.T)
                    else:
                        r_k, c_k = m_i, n_i
                        sb.X0_buf[idx_p, :r_k, :c_k].copy_(x_i)
                sb_active.append(act_list)

        with recorder.record("decomp_ms"):
            for sb, act_list in zip(plan.super_buckets, sb_active):
                if any(act_list):
                    self._run_ns_bucket(sb)  # type: ignore[arg-type]

        with recorder.record("apply_ms"):
            for sb, act_list in zip(plan.super_buckets, sb_active):
                if not any(act_list):
                    continue
                for idx_p, (p, is_act) in enumerate(zip(sb.params, act_list)):
                    if not is_act:
                        continue
                    m_i, n_i = sb.orig_m[idx_p], sb.orig_n[idx_p]
                    tr_i = sb.transposed[idx_p]
                    r_k, c_k = (n_i, m_i) if tr_i else (m_i, n_i)
                    u_c = sb.out_buf[idx_p, :r_k, :c_k].to(torch.float32)
                    u_orig = u_c.T if tr_i else u_c

                    if self.normuon:
                        assert sb.V_flat is not None
                        sb.step_counts[idx_p] += 1
                        t_i = sb.step_counts[idx_p]
                        self.state[p]["step"] = t_i
                        nr_i = sb.norm_row_wise[idx_p]
                        off_v, vl_i = sb.v_offs[idx_p], sb.v_lens[idx_p]
                        v_buf_i = sb.V_flat[off_v : off_v + vl_i]
                        vm_i = u_orig.square().mean(dim=1 if nr_i else 0)
                        v_buf_i.lerp_(vm_i, 1.0 - beta2)
                        v_hat_i = v_buf_i / (1.0 - (beta2**t_i))
                        inv_rms_i = v_hat_i.clamp_min(eps_v).rsqrt()
                        orig_sq = vm_i.sum()
                        new_sq = (vm_i * (inv_rms_i * inv_rms_i)).sum()
                        ratio = torch.where(
                            orig_sq > 0.0,
                            torch.sqrt(orig_sq / new_sq.clamp_min(1e-30)),
                            torch.ones_like(orig_sq),
                        )
                        sc_i = inv_rms_i * ratio
                        u_orig = u_orig * (sc_i.unsqueeze(1) if nr_i else sc_i.unsqueeze(0))

                    if self.cautious:
                        assert p.grad is not None
                        g_2d = param_as_2d(p.grad.detach(), allow_conv2d=True, allow_conv3d=True, ref=p).to(torch.float32)
                        if cs is not None:
                            g_2d = _safe_scale_tensor(g_2d, cs)
                        m_mask = (u_orig * g_2d) > 0.0
                        c_sc = 1.0 / max(float(m_mask.to(torch.float32).mean().item()), 1e-3)
                        u_orig = torch.where(m_mask, u_orig * c_sc, torch.zeros_like(u_orig))

                    if group_lr_wd is not None and sb.param_group_indices:
                        p_lr, p_wd_factor = group_lr_wd[sb.param_group_indices[idx_p]]
                    else:
                        p_lr, p_wd_factor = lr, wd_factor
                    eff_lr = p_lr * sb.scale_factors[idx_p]
                    p_2d = param_as_2d(p.data, allow_conv2d=True, allow_conv3d=True)
                    is_view = p_2d.data_ptr() == p.data.data_ptr()
                    if p.dtype == torch.float32 and is_view:
                        if p_wd_factor != 1.0:
                            if self.cautious_wd:
                                p_2d.mul_(torch.where((u_orig * p_2d) > 0.0, p_wd_factor, 1.0))
                            else:
                                p_2d.mul_(p_wd_factor)
                        p_2d.add_(u_orig, alpha=-eff_lr)
                    else:
                        p_f = p_2d.to(torch.float32)
                        if p_wd_factor != 1.0:
                            if self.cautious_wd:
                                p_f.mul_(torch.where((u_orig * p_f) > 0.0, p_wd_factor, 1.0))
                            else:
                                p_f.mul_(p_wd_factor)
                        p_f.add_(u_orig, alpha=-eff_lr)
                        if is_view:
                            p_2d.copy_(p_f)
                        else:
                            p.data.copy_(p_f.view_as(p.data))

    def _step_superbucket_group(
        self,
        plan: _GroupPlan,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: StepTimingRecorder,
        nesterov_alpha: float = 1.0,
        group_lr_wd_eff: dict[int, tuple[float, float]] | None = None,
    ) -> bool:
        """Execute one zero-padded super-bucket step with pointer-ring CUDAGraph replay.

        Returns True iff every parameter was written directly into the bound BF16 `send_buf`.
        """
        all_grads = [p.grad for p in plan.all_params]
        if all(g is None for g in all_grads):
            return False
        all_present = all(g is not None for g in all_grads)

        cs = self._fused_clip_scale
        cs_ok = (cs is None) or (
            plan.cg_scalars_dev is not None and cs.device == plan.cg_scalars_dev.device
        )
        can_triton = (
            all_present
            and self.use_triton
            and _HAS_TRITON
            and plan.is_single_cuda_device
            and not self.cautious
            and plan.cg_scalars_dev is not None
            and plan.cg_scalar_ring is not None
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
            grp_lr_wdf = (
                {g_idx: (glr, 1.0 - gwde) for g_idx, (glr, gwde) in group_lr_wd_eff.items()}
                if group_lr_wd_eff is not None
                else None
            )
            self._step_superbucket_fallback(
                plan,
                lr,
                wd_factor,
                momentum,
                nesterov,
                recorder,
                nesterov_alpha=nesterov_alpha,
                group_lr_wd=grp_lr_wdf,
            )
            return False

        s0 = plan.super_buckets[0].step_counts[0]
        uniform_step = (not self.normuon) or all(
            s == s0 for sb in plan.super_buckets for s in sb.step_counts
        )
        if not uniform_step:
            grp_lr_wdf = (
                {g_idx: (glr, 1.0 - gwde) for g_idx, (glr, gwde) in group_lr_wd_eff.items()}
                if group_lr_wd_eff is not None
                else None
            )
            self._step_superbucket_fallback(
                plan,
                lr,
                wd_factor,
                momentum,
                nesterov,
                recorder,
                nesterov_alpha=nesterov_alpha,
                group_lr_wd=grp_lr_wdf,
            )
            return False

        next_step = s0 + 1
        if self.normuon:
            for sb in plan.super_buckets:
                for idx_p, p in enumerate(sb.params):
                    sb.step_counts[idx_p] = next_step
                    self.state[p]["step"] = next_step
            inv_bc2 = 1.0 / (1.0 - (self.beta2**next_step))
        else:
            inv_bc2 = 1.0

        assert plan.cg_scalars_dev is not None and plan.cg_scalar_ring is not None
        if plan.is_unified_multigroup and group_lr_wd_eff is not None:
            ref_lr = max((glr for glr, _ in group_lr_wd_eff.values()), default=0.0)
            ref_wd_eff = max((gwde for _, gwde in group_lr_wd_eff.values()), default=0.0)
            plan.cg_scalar_ring.copy_to_device(
                (float(ref_lr), float(ref_wd_eff), float(inv_bc2)), plan.cg_scalars_dev
            )
            for sb in plan.super_buckets:
                assert (
                    sb.lr_mult_dev is not None
                    and sb.wd_mult_dev is not None
                    and sb.lr_mult_ring is not None
                    and sb.wd_mult_ring is not None
                )
                cur_lm = tuple(
                    (group_lr_wd_eff[gi][0] / ref_lr) if ref_lr > 0.0 else 0.0
                    for gi in sb.param_group_indices
                )
                cur_wm = tuple(
                    (group_lr_wd_eff[gi][1] / ref_wd_eff) if ref_wd_eff > 0.0 else 0.0
                    for gi in sb.param_group_indices
                )
                if cur_lm != sb.cached_lr_mult:
                    sb.lr_mult_ring.copy_to_device(cur_lm, sb.lr_mult_dev)
                    sb.cached_lr_mult = cur_lm
                if cur_wm != sb.cached_wd_mult:
                    sb.wd_mult_ring.copy_to_device(cur_wm, sb.wd_mult_dev)
                    sb.cached_wd_mult = cur_wm
        else:
            plan.cg_scalar_ring.copy_to_device(
                (float(lr), float(wd_factor), float(inv_bc2)), plan.cg_scalars_dev
            )

        # Refresh static device pointer tables via event-guarded 64-slot pinned rings!
        # Because kernels dereference p_ptrs_dev / g_ptrs_dev indirectly, changing grad
        # pointers NEVER invalidate the captured CUDAGraph (works on both DDP and solo-GPU!).
        for sb in plan.super_buckets:
            assert (
                sb.p_ptrs_dev is not None
                and sb.g_ptrs_dev is not None
                and sb.p_ptr_ring is not None
                and sb.g_ptr_ring is not None
            )
            cur_p = tuple(p.data_ptr() for p in sb.params)
            cur_g = tuple(p.grad.data_ptr() for p in sb.params if p.grad is not None)
            if cur_p != sb.cached_p_ptrs:
                sb.p_ptr_ring.copy_to_device(cur_p, sb.p_ptrs_dev)
                sb.cached_p_ptrs = cur_p
            if cur_g != sb.cached_g_ptrs:
                sb.g_ptr_ring.copy_to_device(cur_g, sb.g_ptrs_dev)
                sb.cached_g_ptrs = cur_g

        dev = plan.cg_scalars_dev.device
        cur_stream = torch.cuda.current_stream(device=dev)
        cur_stream_id = int(cur_stream.cuda_stream)
        cap_stream = None if cur_stream == torch.cuda.default_stream(device=dev) else cur_stream
        cs_ptr = int(cs.data_ptr()) if cs is not None else 0
        sb_id = id(self._sendbuf_sharding) if self._sendbuf_sharding is not None else 0
        cur_key: tuple[Any, ...] = (
            cs_ptr,
            sb_id,
            self._sendbuf_phase if self._sendbuf_sharding is not None else "",
            cur_stream_id,
            plan.is_unified_multigroup,
            momentum,
            nesterov,
            nesterov_alpha,
            self.ns_steps,
            self.ns_precond,
            self.cautious_wd,
            self.fast_ns,
            self.syrk_ns_mode,
            bool(torch.backends.cuda.matmul.allow_tf32),
        )

        if self.use_cudagraph and plan.cg_warmup_done and cur_stream_id in plan.cg_warmed_streams:
            if not self.profile_timings:
                if plan.cg_graph is not None and plan.cg_key == cur_key:
                    plan.cg_graph.replay()
                    return bool(plan.sb_cg_packed_sendbuf)
                if plan.cg_last_key == cur_key and plan.cg_mono_capture_count < 4:
                    g_all = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_all, stream=cap_stream):
                        self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
                        self._launch_sb_decomp(plan)
                        self._launch_sb_apply(plan)
                    plan.cg_graph = g_all
                    plan.cg_key = cur_key
                    plan.cg_mono_capture_count += 1
                    plan.cg_capture_count = plan.cg_mono_capture_count + plan.cg_phase_capture_count
                    g_all.replay()
                    return bool(plan.sb_cg_packed_sendbuf)
            else:
                if plan.cg_phase_graphs is not None and plan.cg_phase_key == cur_key:
                    g_st, g_dc, g_ap = plan.cg_phase_graphs
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return bool(plan.sb_cg_packed_sendbuf)
                if plan.cg_last_key == cur_key and plan.cg_phase_capture_count < 4:
                    g_st = torch.cuda.CUDAGraph()
                    g_dc = torch.cuda.CUDAGraph()
                    g_ap = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_st, stream=cap_stream):
                        self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
                    with torch.cuda.graph(g_dc, stream=cap_stream):
                        self._launch_sb_decomp(plan)
                    with torch.cuda.graph(g_ap, stream=cap_stream):
                        self._launch_sb_apply(plan)
                    plan.cg_phase_graphs = (g_st, g_dc, g_ap)
                    plan.cg_phase_key = cur_key
                    plan.cg_phase_capture_count += 1
                    plan.cg_capture_count = plan.cg_mono_capture_count + plan.cg_phase_capture_count
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return bool(plan.sb_cg_packed_sendbuf)

        plan.cg_warmup_done = True
        plan.cg_warmed_streams.add(cur_stream_id)
        plan.cg_last_key = cur_key
        with recorder.record("stats_ms"):
            self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
        with recorder.record("decomp_ms"):
            self._launch_sb_decomp(plan)
        with recorder.record("apply_ms"):
            self._launch_sb_apply(plan)
        return bool(plan.sb_cg_packed_sendbuf)

    def _launch_canon_stats(
        self,
        plan: _GroupPlan,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float = 1.0,
    ) -> None:
        sf = self._pack_safety_factor
        eps = self.eps
        cs = self._fused_clip_scale
        block = 1024
        for bucket in plan.canonical_buckets:
            out_bf16 = bucket.ns_dtype == torch.bfloat16
            for sub in bucket.slices:
                assert sub.g_ptrs_dev is not None and sub.norms_buf is not None
                k_sub = len(sub.params)
                mn = sub.m * sub.n
                use_cs = cs is not None and cs.device == sub.device
                cs_arg = cs if (use_cs and cs is not None) else sub.M_buf
                _muon_stats_pass1_kernel[(triton.cdiv(mn, block), k_sub)](
                    sub.M_buf,
                    sub.g_ptrs_dev,
                    sub.U_buf,
                    cs_arg,
                    mn,
                    momentum,
                    nesterov_alpha,
                    NESTEROV=nesterov,
                    HAS_CLIP_SCALE=use_cs,
                    BLOCK=block,
                    num_warps=8,
                )
                u_src = sub.U_buf if nesterov else sub.M_buf
                torch.linalg.vector_norm(u_src, dim=(1, 2), out=sub.norms_buf)
                dst = bucket.X0_buf[sub.bucket_slice]
                if sub.transposed:
                    _muon_norm_pack_trans_kernel[
                        (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
                    ](
                        u_src,
                        dst,
                        sub.norms_buf,
                        sub.m,
                        sub.n,
                        mn,
                        sf,
                        eps,
                        OUT_BF16=out_bf16,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        num_warps=8,
                    )
                else:
                    _muon_norm_pack_contig_kernel[(triton.cdiv(mn, block), k_sub)](
                        u_src,
                        dst,
                        sub.norms_buf,
                        mn,
                        sf,
                        eps,
                        OUT_BF16=out_bf16,
                        BLOCK=block,
                        num_warps=8,
                    )

    def _launch_canon_decomp(self, plan: _GroupPlan) -> None:
        for bucket in plan.canonical_buckets:
            self._run_ns_bucket(bucket)

    def _launch_canon_apply(self, plan: _GroupPlan) -> None:
        assert plan.cg_scalars_dev is not None
        all_sent = self._sendbuf_sharding is not None
        for bucket in plan.canonical_buckets:
            for sub in bucket.slices:
                assert sub.p_ptrs_dev is not None
                k_sub = len(sub.params)
                mn = sub.m * sub.n
                u_canon = bucket.out_buf[sub.bucket_slice]
                scale_arg = sub.M_buf
                if self.normuon:
                    assert (
                        sub.V_buf is not None
                        and sub.scale_vec_buf is not None
                        and sub.v_mean_buf is not None
                    )
                    red_dim = 1 if (sub.transposed or not sub.norm_row_wise) else 2
                    r_u, c_u = int(u_canon.shape[1]), int(u_canon.shape[2])
                    v_len = int(sub.V_buf.shape[1])
                    _canon_normuon_vmean_kernel[(triton.cdiv(v_len, 32), k_sub)](
                        u_canon,
                        sub.v_mean_buf,
                        r_u,
                        c_u,
                        REDUCE_DIM1=(red_dim == 1),
                        BLOCK_V=32,
                        BLOCK_J=256,
                        num_warps=8,
                    )
                    _normuon_v_ema_scale_cg_kernel[(k_sub,)](
                        sub.v_mean_buf,
                        sub.V_buf,
                        sub.scale_vec_buf,
                        plan.cg_scalars_dev,
                        v_len,
                        self.beta2,
                        self.normuon_eps,
                        BLOCK_V=1024,
                        num_warps=4,
                    )
                    scale_arg = sub.scale_vec_buf

                sb_entry = self._resolve_sendbuf_entry(sub)
                write_sb = bool(sb_entry is not None and sb_entry[2])
                if not write_sb:
                    all_sent = False
                sb_buf_arg = sb_entry[0] if (write_sb and sb_entry is not None) else sub.M_buf
                sb_offs_arg = sb_entry[1] if (write_sb and sb_entry is not None) else sub.p_ptrs_dev

                if sub.transposed:
                    _muon_apply_trans_cg_kernel[
                        (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
                    ](
                        sub.p_ptrs_dev,
                        u_canon,
                        scale_arg,
                        plan.cg_scalars_dev,
                        sb_buf_arg,
                        sb_offs_arg,
                        sub.scale_factor,
                        sub.m,
                        sub.n,
                        mn,
                        HAS_NORMUON=self.normuon,
                        CAUTIOUS_WD=self.cautious_wd,
                        WRITE_SENDBUF=write_sb,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        num_warps=8,
                    )
                else:
                    block = 1024
                    _muon_apply_contig_cg_kernel[(triton.cdiv(mn, block), k_sub)](
                        sub.p_ptrs_dev,
                        u_canon,
                        scale_arg,
                        plan.cg_scalars_dev,
                        sb_buf_arg,
                        sb_offs_arg,
                        sub.scale_factor,
                        sub.m,
                        sub.n,
                        mn,
                        HAS_NORMUON=self.normuon,
                        NORM_ROW=sub.norm_row_wise,
                        CAUTIOUS_WD=self.cautious_wd,
                        WRITE_SENDBUF=write_sb,
                        BLOCK=block,
                        num_warps=8,
                    )
        plan.canon_cg_packed_sendbuf = bool(all_sent)

    def _step_canonical_cg_group(
        self,
        plan: _GroupPlan,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: StepTimingRecorder,
        nesterov_alpha: float = 1.0,
    ) -> tuple[bool, bool]:
        """Execute one canonical-bucket step via pointer-ring CUDAGraph.

        Returns `(handled, packed_sendbuf)`.
        """
        if not (
            self.use_cudagraph
            and self.use_triton
            and _HAS_TRITON
            and not self.cautious
            and plan.is_single_cuda_device
            and plan.cg_scalars_dev is not None
            and plan.cg_scalar_ring is not None
            and bool(plan.canonical_buckets)
        ):
            return False, False

        cs = self._fused_clip_scale
        if cs is not None and cs.device != plan.cg_scalars_dev.device:
            return False, False

        all_grads = [p.grad for p in plan.all_params]
        if all(g is None for g in all_grads):
            return True, False
        if not all(
            p.dtype == torch.float32
            and g is not None
            and g.dtype == torch.float32
            and not g.is_sparse
            and is_flat_contiguous(p)
            and same_flat_layout(p, g)
            for p, g in zip(plan.all_params, all_grads)
        ):
            return False, False

        s0 = plan.canonical_buckets[0].slices[0].step_counts[0]
        if self.normuon and not all(
            s == s0 for b in plan.canonical_buckets for sub in b.slices for s in sub.step_counts
        ):
            return False, False

        next_step = s0 + 1
        if self.normuon:
            for b in plan.canonical_buckets:
                for sub in b.slices:
                    for idx_p, p in enumerate(sub.params):
                        sub.step_counts[idx_p] = next_step
                        self.state[p]["step"] = next_step
            inv_bc2 = 1.0 / (1.0 - (self.beta2**next_step))
        else:
            inv_bc2 = 1.0

        plan.cg_scalar_ring.copy_to_device(
            (float(lr), float(wd_factor), float(inv_bc2)), plan.cg_scalars_dev
        )

        for b in plan.canonical_buckets:
            for sub in b.slices:
                assert (
                    sub.p_ptrs_dev is not None
                    and sub.g_ptrs_dev is not None
                    and sub.p_ptr_ring is not None
                    and sub.g_ptr_ring is not None
                )
                cur_p = tuple(p.data_ptr() for p in sub.params)
                cur_g = tuple(p.grad.data_ptr() for p in sub.params if p.grad is not None)
                if cur_p != sub.cached_p_ptrs:
                    sub.p_ptr_ring.copy_to_device(cur_p, sub.p_ptrs_dev)
                    sub.cached_p_ptrs = cur_p
                if cur_g != sub.cached_g_ptrs:
                    sub.g_ptr_ring.copy_to_device(cur_g, sub.g_ptrs_dev)
                    sub.cached_g_ptrs = cur_g

        dev = plan.cg_scalars_dev.device
        cur_stream = torch.cuda.current_stream(device=dev)
        cur_stream_id = int(cur_stream.cuda_stream)
        cap_stream = None if cur_stream == torch.cuda.default_stream(device=dev) else cur_stream
        cs_ptr = int(cs.data_ptr()) if cs is not None else 0
        sb_id = id(self._sendbuf_sharding) if self._sendbuf_sharding is not None else 0
        cur_key: tuple[Any, ...] = (
            cs_ptr,
            sb_id,
            self._sendbuf_phase if self._sendbuf_sharding is not None else "",
            cur_stream_id,
            momentum,
            nesterov,
            nesterov_alpha,
            self.ns_steps,
            self.ns_precond,
            self.cautious_wd,
            self.fast_ns,
            self.syrk_ns_mode,
            bool(torch.backends.cuda.matmul.allow_tf32),
        )

        if plan.cg_warmup_done and cur_stream_id in plan.cg_warmed_streams:
            if not self.profile_timings:
                if plan.cg_graph is not None and plan.cg_key == cur_key:
                    plan.cg_graph.replay()
                    return True, bool(plan.canon_cg_packed_sendbuf)
                if plan.cg_last_key == cur_key and plan.cg_mono_capture_count < 4:
                    g_all = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_all, stream=cap_stream):
                        self._launch_canon_stats(plan, momentum, nesterov, nesterov_alpha)
                        self._launch_canon_decomp(plan)
                        self._launch_canon_apply(plan)
                    plan.cg_graph = g_all
                    plan.cg_key = cur_key
                    plan.cg_mono_capture_count += 1
                    plan.cg_capture_count = plan.cg_mono_capture_count + plan.cg_phase_capture_count
                    g_all.replay()
                    return True, bool(plan.canon_cg_packed_sendbuf)
            else:
                if plan.cg_phase_graphs is not None and plan.cg_phase_key == cur_key:
                    g_st, g_dc, g_ap = plan.cg_phase_graphs
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return True, bool(plan.canon_cg_phase_packed_sendbuf)
                if plan.cg_last_key == cur_key and plan.cg_phase_capture_count < 4:
                    g_st = torch.cuda.CUDAGraph()
                    g_dc = torch.cuda.CUDAGraph()
                    g_ap = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_st, stream=cap_stream):
                        self._launch_canon_stats(plan, momentum, nesterov, nesterov_alpha)
                    with torch.cuda.graph(g_dc, stream=cap_stream):
                        self._launch_canon_decomp(plan)
                    with torch.cuda.graph(g_ap, stream=cap_stream):
                        self._launch_canon_apply(plan)
                    plan.cg_phase_graphs = (g_st, g_dc, g_ap)
                    plan.cg_phase_key = cur_key
                    plan.canon_cg_phase_packed_sendbuf = bool(plan.canon_cg_packed_sendbuf)
                    plan.cg_phase_capture_count += 1
                    plan.cg_capture_count = plan.cg_mono_capture_count + plan.cg_phase_capture_count
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return True, bool(plan.canon_cg_phase_packed_sendbuf)

        plan.cg_warmup_done = True
        plan.cg_warmed_streams.add(cur_stream_id)
        plan.cg_last_key = cur_key
        with recorder.record("stats_ms"):
            self._launch_canon_stats(plan, momentum, nesterov, nesterov_alpha)
        with recorder.record("decomp_ms"):
            self._launch_canon_decomp(plan)
        with recorder.record("apply_ms"):
            self._launch_canon_apply(plan)
        return True, bool(plan.canon_cg_packed_sendbuf)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> dict[str, float]:
        """Perform a single Muon optimization step and return granular phase timings."""
        if closure is not None:
            with torch.enable_grad():
                closure()

        self._sendbuf_packed_this_step = False
        has_any_grad = any(
            p.grad is not None for group in self.param_groups for p in group["params"]
        )
        if not has_any_grad:
            zero_timings = {k: 0.0 for k in _MATRIX_TIMING_KEYS}
            self.last_step_timings = dict(zero_timings)
            return zero_timings

        has_cuda = any(
            p.is_cuda for group in self.param_groups for p in group["params"]
        )
        recorder = self._recorder
        recorder.configure(use_cuda=has_cuda, enabled=self.profile_timings)
        recorder.reset()

        # Fast unified multi-group super-bucket path (e.g. aux_conv + aux_corr_lr_scale in 1 CG!)
        can_unify_sb, non_empty_groups = self._can_unify_superbucket_groups()
        if can_unify_sb:
            g0 = self.param_groups[non_empty_groups[0]]
            momentum = float(g0["momentum"])
            nesterov = bool(g0["nesterov"])
            nesterov_alpha = float(g0.get("nesterov_alpha", self.nesterov_alpha))
            group_lr_wd_eff: dict[int, tuple[float, float]] = {}
            for g_idx in non_empty_groups:
                g = self.param_groups[g_idx]
                glr = float(g["lr"])
                gpeak = float(g.get("base_lr", glr))
                gwd = float(g["weight_decay"])
                if self.adamc_wd:
                    gwde = (gwd * glr * (glr / gpeak)) if gpeak > 0.0 else 0.0
                else:
                    gwde = glr * gwd
                group_lr_wd_eff[g_idx] = (glr, gwde)
            uplan = self._get_or_build_unified_superbucket_plan(non_empty_groups)
            ref_lr0, ref_wde0 = group_lr_wd_eff[non_empty_groups[0]]
            sb_packed = self._step_superbucket_group(
                uplan,
                ref_lr0,
                1.0 - ref_wde0,
                momentum,
                nesterov,
                recorder,
                nesterov_alpha=nesterov_alpha,
                group_lr_wd_eff=group_lr_wd_eff,
            )
            self._sendbuf_packed_this_step = bool(self._sendbuf_sharding is not None and sb_packed)
            timings = recorder.collect(keys=_MATRIX_TIMING_KEYS, lazy=True)
            self.last_step_timings = timings
            return timings

        all_groups_packed = self._sendbuf_sharding is not None
        any_group_ran = False
        for group_idx, group in enumerate(self.param_groups):
            if not group["params"]:
                continue
            any_group_ran = True

            lr = float(group["lr"])
            peak_lr = float(group.get("base_lr", lr))
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            nesterov_alpha = float(group.get("nesterov_alpha", self.nesterov_alpha))
            weight_decay = float(group["weight_decay"])
            if self.adamc_wd:
                wd_eff = (weight_decay * lr * (lr / peak_lr)) if peak_lr > 0.0 else 0.0
            else:
                wd_eff = lr * weight_decay
            wd_factor = 1.0 - wd_eff

            plan = self._get_or_build_plan(group_idx, group)

            if plan.super_buckets:
                sb_packed = self._step_superbucket_group(
                    plan,
                    lr,
                    wd_factor,
                    momentum,
                    nesterov,
                    recorder,
                    nesterov_alpha=nesterov_alpha,
                )
                if not sb_packed:
                    all_groups_packed = False
                continue

            if self.use_cudagraph:
                handled, packed = self._step_canonical_cg_group(
                    plan,
                    lr,
                    wd_factor,
                    momentum,
                    nesterov,
                    recorder,
                    nesterov_alpha=nesterov_alpha,
                )
                if handled:
                    if not packed:
                        all_groups_packed = False
                    continue

            # -----------------------------------------------------------------
            # Phase 1: stats_ms (Momentum + Nesterov + Frobenius Norm + Pack)
            # -----------------------------------------------------------------
            bucket_active: list[bool] = []
            slice_states: list[list[tuple[bool, list[bool] | None]]] = []
            with recorder.record("stats_ms"):
                for bucket in plan.canonical_buckets:
                    any_in_bucket = False
                    sub_states: list[tuple[bool, list[bool] | None]] = []
                    for sub in bucket.slices:
                        any_act, act_mask = self._run_stats_slice(
                            bucket, sub, momentum, nesterov, nesterov_alpha=nesterov_alpha
                        )
                        sub_states.append((any_act, act_mask))
                        if any_act:
                            any_in_bucket = True
                    bucket_active.append(any_in_bucket)
                    slice_states.append(sub_states)

            # -----------------------------------------------------------------
            # Phase 2: decomp_ms (Shape-Bucketed Batched Quintic Newton-Schulz)
            # -----------------------------------------------------------------
            with recorder.record("decomp_ms"):
                for bucket, is_active in zip(plan.canonical_buckets, bucket_active):
                    if not is_active:
                        continue
                    self._run_ns_bucket(bucket)

            # -----------------------------------------------------------------
            # Phase 3: apply_ms (Aspect-Ratio Scaling + Decoupled WD + Step)
            # -----------------------------------------------------------------
            with recorder.record("apply_ms"):
                for bucket, is_active, sub_states in zip(
                    plan.canonical_buckets, bucket_active, slice_states
                ):
                    if not is_active:
                        all_groups_packed = False
                        continue
                    for sub, (any_act, act_mask) in zip(bucket.slices, sub_states):
                        if not any_act:
                            all_groups_packed = False
                            continue
                        sub_packed = self._run_apply_slice(bucket, sub, lr, wd_factor, act_mask)
                        if not sub_packed:
                            all_groups_packed = False

        self._sendbuf_packed_this_step = bool(any_group_ran and all_groups_packed)
        timings = recorder.collect(keys=_MATRIX_TIMING_KEYS, lazy=True)
        self.last_step_timings = timings
        return timings


class NorMuonOptimizer(MuonOptimizer):
    """Neuron-wise Normalized Muon (NorMuon, Li et al. 2025) convenience subclass (`normuon=True`)."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        *,
        momentum: float = 0.95,
        beta2: float = 0.95,
        nesterov: bool = True,
        nesterov_alpha: float = 1.0,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
        ns_mode: str = "jordan",
        ns_coefficients: tuple[float, float, float] | Sequence[tuple[float, float, float]] | None = None,
        ns_precond: str = "none",
        spec_norm_init: bool = False,
        eps: float = 1e-7,
        normuon_eps: float = 1e-10,
        normuon_axis: str = "long",
        cautious: bool = False,
        cautious_wd: bool = False,
        adamc_wd: bool = False,
        safety_factor: float | None = None,
        scale_mode: str = "moonlight",
        mup_gamma: float = 1.0,
        mup_d_ref: int = 2048,
        max_padded_buckets: int = 0,
        use_cudagraph: bool = False,
        use_bf16_ns: bool | None = None,
        use_triton: bool = True,
        fast_ns: bool = True,
        syrk_ns_mode: str = "auto",
        profile_timings: bool = True,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            nesterov_alpha=nesterov_alpha,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            ns_mode=ns_mode,
            ns_coefficients=ns_coefficients,
            ns_precond=ns_precond,
            spec_norm_init=spec_norm_init,
            eps=eps,
            safety_factor=safety_factor,
            scale_mode=scale_mode,
            mup_gamma=mup_gamma,
            mup_d_ref=mup_d_ref,
            normuon=True,
            beta2=beta2,
            normuon_eps=normuon_eps,
            normuon_axis=normuon_axis,
            cautious=cautious,
            cautious_wd=cautious_wd,
            adamc_wd=adamc_wd,
            max_padded_buckets=max_padded_buckets,
            use_cudagraph=use_cudagraph,
            use_bf16_ns=use_bf16_ns,
            use_triton=use_triton,
            fast_ns=fast_ns,
            syrk_ns_mode=syrk_ns_mode,
            profile_timings=profile_timings,
        )


# =============================================================================
# Registry Factories (`@register_optimizer("muon")`, `@register_optimizer("normuon")`, ...)
# =============================================================================


def _build_muon_hybrid(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
    default_normuon: bool,
    default_scale_mode: str = "moonlight",
    default_mup_gamma: float = 1.0,
    default_cautious_wd: bool = False,
    default_adamc_wd: bool = False,
    default_ns_mode: str | None = None,
    default_ns_steps: int = 5,
    default_ns_precond: str = "none",
    default_aux_opt_mode: str = "adamw",
    default_aux_conv_normuon: bool = False,
    default_aux_conv_ns_mode: str | None = None,
    default_aux_conv_ns_steps: int = 5,
    default_aux_conv_ns_precond: str = "none",
    default_aux_corr_lr_scale: float = 1.0,
) -> HybridOptimizer:
    del betas, eps  # Canonical Muon momentum (0.95) & NS eps (1e-7) are independent of AdamW CLI flags

    owned_specs = select_owned_specs(partition, sharding, shard_optimizer)
    owned_params = [spec.param for spec in owned_specs]

    momentum = float(kwargs.get("momentum", 0.95))
    nesterov = bool(kwargs.get("nesterov", True))
    nesterov_alpha = float(kwargs.get("nesterov_alpha", 1.0))
    muon_wd = float(kwargs.get("weight_decay", weight_decay))
    ns_steps = int(kwargs.get("ns_steps", default_ns_steps))

    fallback_ns_mode = (
        default_ns_mode
        if default_ns_mode is not None
        else ("polar_express" if bool(kwargs.get("use_polar_express", False)) else "jordan")
    )
    ns_mode = str(kwargs.get("ns_mode", fallback_ns_mode)).lower()
    ns_coefficients = kwargs.get("ns_coefficients", None)
    ns_precond = _normalize_ns_precond(
        str(kwargs.get("ns_precond", default_ns_precond)),
        bool(kwargs.get("spec_norm_init", False)),
    )
    ns_eps = float(kwargs.get("ns_eps", kwargs.get("eps", 1e-7)))
    sf_raw = kwargs.get("safety_factor", None)
    safety_factor = None if sf_raw is None else float(sf_raw)
    scale_mode = str(kwargs.get("scale_mode", kwargs.get("adjust_lr_fn", default_scale_mode)))
    mup_gamma = float(kwargs.get("mup_gamma", default_mup_gamma))
    mup_d_ref = int(kwargs.get("mup_d_ref", 2048))
    normuon = bool(kwargs.get("normuon", default_normuon))
    beta2 = float(kwargs.get("beta2", 0.95))
    normuon_eps = float(kwargs.get("normuon_eps", 1e-10))
    normuon_axis = str(kwargs.get("normuon_axis", "long"))
    cautious = bool(kwargs.get("cautious", False))
    cautious_wd = bool(kwargs.get("cautious_wd", default_cautious_wd))
    adamc_wd = bool(kwargs.get("adamc_wd", default_adamc_wd))
    use_bf16_ns = kwargs.get("use_bf16_ns", None)
    if use_bf16_ns is not None:
        use_bf16_ns = bool(use_bf16_ns)
    use_triton = bool(kwargs.get("use_triton", True))
    fast_ns = bool(kwargs.get("fast_ns", True))
    syrk_ns_mode = str(kwargs.get("syrk_ns_mode", "auto"))
    profile_timings = bool(kwargs.get("profile_timings", True))

    matrix_opt: MuonOptimizer | None = None
    if owned_params:
        opt_cls = NorMuonOptimizer if normuon else MuonOptimizer
        common_kw: dict[str, Any] = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            nesterov_alpha=nesterov_alpha,
            weight_decay=muon_wd,
            ns_steps=ns_steps,
            ns_mode=ns_mode,
            ns_coefficients=ns_coefficients,
            ns_precond=ns_precond,
            eps=ns_eps,
            safety_factor=safety_factor,
            scale_mode=scale_mode,
            mup_gamma=mup_gamma,
            mup_d_ref=mup_d_ref,
            beta2=beta2,
            normuon_eps=normuon_eps,
            normuon_axis=normuon_axis,
            cautious=cautious,
            cautious_wd=cautious_wd,
            adamc_wd=adamc_wd,
            use_bf16_ns=use_bf16_ns,
            use_triton=use_triton,
            fast_ns=fast_ns,
            syrk_ns_mode=syrk_ns_mode,
            profile_timings=profile_timings,
        )
        if opt_cls is MuonOptimizer:
            common_kw["normuon"] = False
        matrix_opt = opt_cls(
            [
                {
                    "params": owned_params,
                    "lr": lr,
                    "base_lr": lr,
                    "weight_decay": muon_wd,
                    "group_name": "matrix_2d",
                    "is_aux": False,
                }
            ],
            **common_kw,
        )

    aux_kw = resolve_aux_opt_kwargs(
        kwargs,
        default_aux_opt_mode=default_aux_opt_mode,
        default_aux_conv_normuon=default_aux_conv_normuon,
        default_aux_conv_ns_mode=default_aux_conv_ns_mode,
        default_aux_conv_ns_steps=default_aux_conv_ns_steps,
        default_aux_conv_ns_precond=default_aux_conv_ns_precond,
        default_aux_corr_lr_scale=default_aux_corr_lr_scale,
    )
    return build_hybrid_matrix_optimizer(
        matrix_opt=matrix_opt,
        partition=partition,
        sharding=sharding,
        aux_lr=aux_lr,
        embed_weight_decay=embed_weight_decay,
        shard_optimizer=shard_optimizer,
        handles_own_sync=False,
        **aux_kw,
    )


@register_optimizer("muon")
def build_muon_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build ZeRO-1 sharded Muon + auxiliary AdamW wrapped in `HybridOptimizer`."""
    return _build_muon_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_normuon=False,
    )


@register_optimizer("normuon")
def build_normuon_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build ZeRO-1 sharded NorMuon (Li et al. 2025) + auxiliary AdamW wrapped in `HybridOptimizer`."""
    return _build_muon_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_normuon=True,
    )


@register_optimizer("normuon_v2")
def build_normuon_v2_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build NorMuon v2: NorMuon + AdamC quadratic WD + Cautious WD + muP down-proj scaling."""
    return _build_muon_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_normuon=True,
        default_scale_mode="mup_okls",
        default_mup_gamma=1.0,
        default_cautious_wd=True,
        default_adamc_wd=True,
    )


@register_optimizer("normuon_v25")
def build_normuon_v25_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build NorMuon v2.5: Pareto-calibrated mup_gamma=0.5 + AdamC + CWD + C-AdamW+CWD aux."""
    return _build_muon_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_normuon=True,
        default_scale_mode="mup_okls",
        default_mup_gamma=0.5,
        default_cautious_wd=True,
        default_adamc_wd=True,
        default_aux_opt_mode="cautious_adamw",
        default_aux_conv_normuon=False,
    )


@register_optimizer("normuon_v3")
def build_normuon_v3_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build Gen 6 Turbo-AOL PE-6 NorMuon v3: Gram-reuse AOL + PE-6 + SuperBkt+CG aux_conv PE-6 (corr_lr=1.5x)."""
    return _build_muon_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_normuon=True,
        default_scale_mode="mup_okls",
        default_mup_gamma=0.5,
        default_cautious_wd=True,
        default_adamc_wd=True,
        default_ns_mode="polar_express",
        default_ns_steps=6,
        default_ns_precond="aol",
        default_aux_opt_mode="cautious_adamw",
        default_aux_conv_normuon=True,
        default_aux_conv_ns_mode="polar_express",
        default_aux_conv_ns_steps=6,
        default_aux_conv_ns_precond="specnorm",
        default_aux_corr_lr_scale=1.5,
    )


__all__ = [
    "JORDAN_NS_COEFFICIENTS",
    "POLAR_EXPRESS_COEFFICIENTS",
    "POLAR_EXPRESS_SAFETY_FACTOR",
    "VALID_SYRK_NS_MODES",
    "SyrkNSDispatchConfig",
    "MuonOptimizer",
    "NorMuonOptimizer",
    "build_muon_optimizer",
    "build_normuon_optimizer",
    "build_normuon_v2_optimizer",
    "build_normuon_v25_optimizer",
    "build_normuon_v3_optimizer",
    "muon_scale_factor",
    "newton_schulz_orthogonalize",
    "resolve_ns_coefficients",
    "resolve_syrk_ns_dispatch",
    "triton_batched_ns_poly_from_A",
    "triton_batched_syrk_bf16",
]
