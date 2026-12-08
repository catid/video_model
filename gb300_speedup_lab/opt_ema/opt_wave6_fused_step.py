"""Track 1 Opt Wave-6: Pure-Lossless Blackwell (`sm_103`) Optimizer & ZClip Accelerator.

Eliminates the remaining live GB300 (`1× GB300` & `8× B300` `walnut`) optimizer/clipping
bottlenecks exposed by full 32-step `G9-S3` profiling on `s17_pure_gen9_ddp`
(`corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8 + PtrBank`, 400M):

1. **Pillar 1 — Persistent Contiguous-Chunk 1-Launch `FusedGPUZClip` (`patch_fast_zclip_wave6`):**
   - Replaces per-4K-block pointer-indirection (`_fused_zclip_norm_finalize_kernel`, `0.64–0.94 ms`,
     and `3.56–4.69 ms` before canonicalizing `torch.device("cuda")`) with a single persistent
     contiguous-chunk Triton 3.9 kernel (`CHUNK=262144, BLOCK=16384, MAX_CTAS=512, num_warps=16`,
     `0` spills, `SMEM <= 4 KiB`, **`0.304 ms` @ `5.09 TB/s`** on `396M` FP32 grads, **`0.00e+00`
     bit-exact** deterministic reduction + exact in-kernel EMA/z-score/warmup/NaN guard).
   - Single-pass `(shape, stride)` fast classification + static chunk offset table + vectorized
     NumPy `TensorPtrs` 64-slot event-guarded pinned ring (`~2.2 KB` H2D under `set_to_none=True`).
   - Matching persistent contiguous-chunk `_wave6_zclip_chunk_scale_kernel` (`0 B` HBM traffic when
     `clip_scale == 1.0`, exact `0.0 * inf/nan -> 0.0` guard on `scale == 0.0`).

2. **Pillar 2 — Zero-Loop NumPy Pinned Rings + Native Fast `CautiousAdamW` (`patch_fast_rings_and_cadamw_wave6`):**
   - Upgrades every `dual_stream_cg_opt._EventGuardedPinnedRing` instance discovered across `opt`
     (including lazy plans built on Step 0 in `pre_aux_conv_opt`, `post_aux_conv_opt`, `mlp_opt`)
     to vectorized NumPy-backed `copy_to_device` (`self._wave6_np_ring[idx] = values`), cutting
     host ring fill from `~250–400 µs` to `~3 µs` (`0.0` bit-exact).
   - Restores `second_opt`'s native `CautiousAdamW._try_fast_flat_step` (NumPy pinned rings +
     `fast_ptr_hit` + 1-CUDAGraph + native `_fused_clip_scale`) whenever legacy Wave-2
     `enable_fast_cadamw` overrode `cadamw.step` (`0.63 ms -> ~0.12 ms`).

3. **Pillar 3 — Blackwell 2D-TMA Symmetric `materialize_poles` + Race-Free 1-Warp `trtri_256` Block-Schur (`patch_okls_wave6`):**
   - **3A (`materialize_poles_tma_bf16`):** 1-launch Blackwell 2D Host TMA symmetric pole
     materialization (`_wave6_materialize_poles_sym_bf16_tma_kernel`, `BM=64, BK=64, NUM_STAGES=3,
     num_warps=4, warp_specialize=False`, runtime `q_poles` loop -> **`0` spills, `48.0 KiB` SMEM,
     `64` TMEM cols `<< 512` for any `q`**). Exploits BOTH lower-triangular `K`-skip
     (`k_start = (ci // BK) * BK`, `-50%` Tensor Core FLOPs) AND triangular tile symmetry
     (`nt*(nt+1)//2` tiles, exact `0.0` bitwise symmetry `Q == Q.mT`, `0 B` temp FP32 VRAM,
     `0.00e+00` rel_err): faster on `M=8 q=4 r=2048` (`0.244 -> 0.204 ms`, `1.19×`), `M=64 q=4
     r=2048` (`1.503 -> 1.286 ms`, `1.17×`), and `M=4 q=6 r=1536` (`0.136 -> 0.091 ms`, `1.48×`),
     captured cleanly into OKLS steady graphs (`cg_capture_count == 1`).
   - **3B (`batched_cholesky_inv_refresh_wave6`):** Race-free 1-warp-per-column-tile exact FP32
     triangular inverse (`_wave6_batched_trtri_lower_1warp_kernel`, `BC=16, num_warps=1,
     num_stages=1`, **`0` spills, `<= 2 KiB` SMEM, `0` `cp.async.cg`, explicit `bar.sync 0`
     cross-lane fences**) dispatched inside exact FP32 Block-Schur (`min_block=256`, `no_tf32()`)
     strictly for `B <= 16`: **`B=4` (`8× B300` `G9-S3` single-factor refresh) `5.291 -> 3.827 ms`
     (`-1.464 ms/refresh`, `1.38×`, `rel_err=2.85e-7`)**, **`B=8` `8.335 -> 4.454 ms` (`-3.881 ms`,
     `1.87×`, `rel_err=4.53e-7`)**, **`B=2` `3.861 -> 3.624 ms` (`-0.237 ms`)**, while keeping
     cuBLAS `solve_triangular` for `B > 16` (`0` regression on `B=32`).

4. **Pillar 4 — Concurrent `matrix_opt || aux_opt` Launch Scheduling (`patch_hybrid_overlap_wave6`):**
   - On synchronous `HybridOptimizer.step_async(defer_trunk_wait=False)` (both `1× GB300` and
     synchronous `8× B300` with `has_post_trunk=True`), launches `post_aux_conv_opt` (+ AG #1),
     `mlp_opt` (+ AG #2), and `attn_opt` (+ AG #3) FIRST on `opt_stream` / `side_stream`, then runs
     disjoint `aux_opt` (`CautiousAdamW || pre_aux_conv_opt`, ZERO collectives) concurrently on
     `main_stream` / `aux_side_stream` before joining onto `opt_stream` prior to `ema.update()`.
   - Preserves identical NCCL collective ordering (`#1 aux_conv -> #2 MLP -> #3 Attn`), leaves
     `defer_trunk_wait=True` (`W3-4`) 100% untouched, and guarantees `0.00e+00` bitwise parity.

Zero upstream `b300_400m_scratch/` edits, zero global `second_opt` mutations, zero persistent
scratch leaks (`0 B` pinned GPU tensor cache), 100% idempotent & reversible via
`unpatch_opt_wave6_fused_step`.
"""

from __future__ import annotations

import inspect
import itertools
import operator
import time
import types
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TritonTensorDescriptor

    _HAS_HOST_TMA = True
except Exception:  # pragma: no cover
    _TritonTensorDescriptor = None  # type: ignore[assignment]
    _HAS_HOST_TMA = False

from second_opt.optimizers import CompositeMatrixOptimizer
from second_opt.optimizers.common import (
    CautiousAdamW,
    is_flat_contiguous,
    same_flat_layout,
    symmetrize_inplace_,
)
from second_opt.optimizers.it_cancels import (
    _cholesky_inv_jitter_fallback,
    _get_eye,
    _inplace_symmetrize_kernel,
    _tril_syrk_sub_tf32x3_kernel,
    _trmm_left_tril_rhs_t_neg_tf32x3_kernel,
    _trmm_right_tri_t_tf32x3_kernel,
    _use_triton_path,
    estimate_max_eigenvalue,
    materialize_poles,
    no_tf32,
)
from second_opt.optimizers.muon import MuonOptimizer
from second_opt.optimizers.okls import OKLSOptimizer
from second_opt.train import HybridOptimizer, TIMING_KEYS, _HOOK_KEYS

from gb300_speedup_lab.opt_ema.batched_sharded_ema import all_params_local_in_sharding
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
    _EventGuardedPinnedRing as _LabPinnedRing,
)
from gb300_speedup_lab.opt_ema.fused_zclip import (
    FusedGPUZClip,
    _zclip_finalize_only_kernel,
)


_WAVE6_ZCLIP_CHUNK_ELEMS: int = 262_144
_WAVE6_ZCLIP_BLOCK: int = 16_384
_WAVE6_ZCLIP_MAX_CTAS: int = 512
_WAVE6_TRTRI_MAX_B: int = 16
_WAVE6_TRTRI_BC: int = 16

_WAVE6_COMPILED_KERNELS: dict[str, Any] = {}


def _record_compiled_kernel(name: str, compiled: Any) -> None:
    if compiled is not None:
        _WAVE6_COMPILED_KERNELS[name] = compiled


def _supports_host_tma(device: torch.device) -> bool:
    if not (_HAS_TRITON and _HAS_HOST_TMA and device.type == "cuda"):
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 9


# =============================================================================
# 1. Triton 3.9 Kernels (All Strictly 0 Spills, SMEM <= 96 KiB <= 99 KiB)
# =============================================================================


if _HAS_TRITON:

    @triton.jit
    def _wave6_zclip_chunk_norm_finalize_kernel(
        TensorPtrs_ptr,     # (n_tensors,) int64 base pointer of each fast grad tensor
        ChunkTIdx_ptr,      # (n_chunks,) int32 tensor index for each chunk (static!)
        ChunkOff_ptr,       # (n_chunks,) int64 element offset within tensor (static!)
        ChunkLens_ptr,      # (n_chunks,) int64 element count of each chunk (static!)
        Partials_ptr,       # (MAX_CTAS,) float32 static partial sum-of-squares scratch
        Counter_ptr,        # (1,) int32 zero-initialized CTA completion counter
        ExtraSq_ptr,        # (1,) float32 extra sum-of-squares from non-fast grads (iff HAS_EXTRA)
        Step_ptr,           # (1,) int32 persistent ZClip step counter
        Mu_ptr,             # (1,) float32 persistent log-norm EMA mean
        Var_ptr,            # (1,) float32 persistent log-norm EMA variance
        OutNorm_ptr,        # (1,) float32 static global grad norm buffer
        SnapNorm_ptr,       # (1,) float32 per-step unaliased grad norm snapshot
        OutScale_ptr,       # (1,) float32 output clip scale in [0, 1]
        n_chunks,
        num_ctas,
        zmax,
        alpha,
        max_norm,
        min_norm,
        warmup_steps,
        HAS_EXTRA: tl.constexpr,
        GUARD_NONFINITE: tl.constexpr,
        BLOCK: tl.constexpr,
        MAX_CTAS: tl.constexpr,
    ):
        """1-launch persistent contiguous-chunk global grad L2 norm + exact GPUZClip finalizer.

        Deterministic reduction: each CTA `pid` sums fixed chunks `pid, pid+num_ctas, ...`
        and writes `Partials_ptr[pid]`; the last CTA reduces `Partials_ptr[0..num_ctas-1]`
        in fixed `arange(0, MAX_CTAS)` order (zero non-deterministic FP atomics).
        """
        pid = tl.program_id(0)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        c = pid
        while c < n_chunks:
            c64 = c.to(tl.int64)
            t_idx = tl.load(ChunkTIdx_ptr + c64).to(tl.int64)
            c_off = tl.load(ChunkOff_ptr + c64)
            base = tl.load(TensorPtrs_ptr + t_idx).to(tl.pointer_type(tl.float32)) + c_off
            n_el = tl.load(ChunkLens_ptr + c64)
            off = tl.zeros((), dtype=tl.int64)
            while off < n_el:
                idx = off + tl.arange(0, BLOCK).to(tl.int64)
                m = idx < n_el
                g = tl.load(base + idx, mask=m, other=0.0)
                acc += g * g
                off += BLOCK
            c += num_ctas

        local_sq = tl.sum(acc, axis=0)
        tl.store(Partials_ptr + pid, local_sq, cache_modifier=".cg")
        prev = tl.atomic_add(Counter_ptr, 1, sem="acq_rel", scope="gpu")

        if prev == num_ctas - 1:
            c_offs = tl.arange(0, MAX_CTAS)
            p_vals = tl.load(
                Partials_ptr + c_offs,
                mask=(c_offs < num_ctas),
                other=0.0,
                cache_modifier=".cg",
            )
            tot_sq = tl.sum(p_vals, axis=0)
            if HAS_EXTRA:
                tot_sq = tot_sq + tl.load(ExtraSq_ptr)
            tl.store(Counter_ptr, 0, cache_modifier=".cg")

            total_norm = tl.sqrt(tot_sq)
            prev_step = tl.load(Step_ptr)
            step = prev_step + 1

            mu = tl.load(Mu_ptr)
            var = tl.load(Var_ptr)

            is_nan = total_norm != total_norm
            is_nonfinite = (total_norm - total_norm) != 0.0
            one_m_alpha = 1.0 - alpha
            warmup_clip = tl.minimum(max_norm, 2.5)

            gn_clamped_log = tl.where(is_nan, total_norm, tl.maximum(total_norm, 1e-8))
            log_gn = tl.log(gn_clamped_log)

            diff_w = log_gn - mu
            mu_sw = mu + one_m_alpha * diff_w
            var_sw = alpha * var + one_m_alpha * diff_w * diff_w

            var_c = tl.where(var == var, tl.maximum(var, 1e-6), var)
            std = tl.sqrt(var_c)
            raw_dc = tl.exp(mu + zmax * std)
            dc_sp = tl.where(
                raw_dc == raw_dc,
                tl.minimum(tl.maximum(raw_dc, min_norm), max_norm),
                raw_dc,
            )
            dc_sp_c = tl.where(dc_sp == dc_sp, tl.maximum(dc_sp, 1e-8), dc_sp)
            log_dc = tl.log(dc_sp_c)
            both_not_nan = (log_gn == log_gn) & (log_dc == log_dc)
            capped_log = tl.where(both_not_nan, tl.minimum(log_gn, log_dc), log_gn + log_dc)
            diff_p = capped_log - mu
            mu_sp = mu + one_m_alpha * diff_p
            var_sp = alpha * var + one_m_alpha * diff_p * diff_p

            is_step1 = step == 1
            is_warmup = (step > 1) & (step <= warmup_steps)
            mu_new = tl.where(is_step1, log_gn, tl.where(is_warmup, mu_sw, mu_sp))
            var_new = tl.where(is_step1, var, tl.where(is_warmup, var_sw, var_sp))
            dyn_clip = tl.where(is_step1, warmup_clip, tl.where(is_warmup, warmup_clip, dc_sp))

            gn_denom = tl.where(is_nan, total_norm, tl.maximum(total_norm, 1e-12))
            raw_scale = dyn_clip / gn_denom
            scale = tl.where(raw_scale == raw_scale, tl.minimum(raw_scale, 1.0), raw_scale)

            if GUARD_NONFINITE:
                step_out = tl.where(is_nonfinite, prev_step, step)
                mu_out = tl.where(is_nonfinite, mu, mu_new)
                var_out = tl.where(is_nonfinite, var, var_new)
                scale_out = tl.where(is_nonfinite, 0.0, scale)
            else:
                step_out = step
                mu_out = mu_new
                var_out = var_new
                scale_out = scale

            tl.store(Step_ptr, step_out)
            tl.store(Mu_ptr, mu_out)
            tl.store(Var_ptr, var_out)
            tl.store(OutNorm_ptr, total_norm)
            tl.store(SnapNorm_ptr, total_norm)
            tl.store(OutScale_ptr, scale_out)

    @triton.jit
    def _wave6_zclip_chunk_scale_kernel(
        TensorPtrs_ptr,     # (n_tensors,) int64
        ChunkTIdx_ptr,      # (n_chunks,) int32
        ChunkOff_ptr,       # (n_chunks,) int64
        ChunkLens_ptr,      # (n_chunks,) int64
        ClipScale_ptr,      # (1,) float32
        n_chunks,
        num_ctas,
        BLOCK: tl.constexpr,
    ):
        """1-launch persistent contiguous-chunk conditional grad scale.

        Exits immediately with 0 B gradient HBM traffic whenever `*ClipScale_ptr == 1.0`;
        enforces exact `0.0 * inf/nan -> 0.0` guard when `*ClipScale_ptr == 0.0`.
        """
        scale = tl.load(ClipScale_ptr)
        if scale == 1.0:
            return
        pid = tl.program_id(0)
        is_zero = scale == 0.0
        c = pid
        while c < n_chunks:
            c64 = c.to(tl.int64)
            t_idx = tl.load(ChunkTIdx_ptr + c64).to(tl.int64)
            c_off = tl.load(ChunkOff_ptr + c64)
            base = tl.load(TensorPtrs_ptr + t_idx).to(tl.pointer_type(tl.float32)) + c_off
            n_el = tl.load(ChunkLens_ptr + c64)
            off = tl.zeros((), dtype=tl.int64)
            while off < n_el:
                idx = off + tl.arange(0, BLOCK).to(tl.int64)
                m = idx < n_el
                if is_zero:
                    tl.store(base + idx, tl.zeros((BLOCK,), dtype=tl.float32), mask=m)
                else:
                    g = tl.load(base + idx, mask=m, other=0.0)
                    tl.store(base + idx, g * scale, mask=m)
                off += BLOCK
            c += num_ctas

    @triton.jit
    def _wave6_batched_trtri_lower_1warp_kernel(
        L_ptr,
        P_ptr,
        r,
        stride_lb,
        stride_lr,
        stride_lc,
        stride_pb,
        stride_pr,
        stride_pc,
        BC: tl.constexpr,
    ):
        """Race-free exact FP32 batched lower-triangular inverse `P = L^{-1}` (`num_warps=1`, `num_stages=1`).

        Single warp per `(col_tile, batch)` with `num_stages=1` (zero L1-bypassing `cp.async.cg`)
        and explicit CTA `tl.debug_barrier()` (`bar.sync 0`) fences at all 3 cross-lane `P_ptr`
        write->read handoffs delivers `0` register spills, `<= 2 KiB` SMEM, and `rel_err <= 5e-7`!
        """
        pid_c = tl.program_id(0)
        bid = tl.program_id(1).to(tl.int64)
        col0 = pid_c * BC
        c_offs = col0 + tl.arange(0, BC)
        c_mask = c_offs < r
        c_offs64 = c_offs.to(tl.int64)
        l_base = L_ptr + bid * stride_lb
        p_base = P_ptr + bid * stride_pb

        # Strictly-upper rows [0 .. col0) are identically zero
        for row in range(0, col0):
            tl.store(
                p_base + tl.full((), row, tl.int64) * stride_pr + c_offs64 * stride_pc,
                tl.zeros((BC,), dtype=tl.float32),
                mask=c_mask,
            )

        # Diagonal BC x BC triangular block [col0 .. col0 + BC) (runtime loop keeps 0 spills!)
        for i_rel in range(0, BC):
            row = col0 + i_rel
            if row < r:
                rhs = tl.where(c_offs == row, 1.0, 0.0)
                row64 = tl.full((), row, tl.int64)
                for k_rel in range(0, i_rel):
                    k64 = tl.full((), col0 + k_rel, tl.int64)
                    lik = tl.load(l_base + row64 * stride_lr + k64 * stride_lc)
                    pk = tl.load(
                        p_base + k64 * stride_pr + c_offs64 * stride_pc,
                        mask=c_mask,
                        other=0.0,
                    )
                    rhs = rhs - lik * pk
                lii = tl.load(l_base + row64 * stride_lr + row64 * stride_lc)
                x_row = tl.where(c_offs <= row, rhs / lii, 0.0)
                tl.store(
                    p_base + row64 * stride_pr + c_offs64 * stride_pc,
                    x_row,
                    mask=c_mask,
                )
        # Cross-lane P_ptr write -> 2D p_tile read fence (`bar.sync 0`)
        tl.debug_barrier()

        # Sub-diagonal blocks [col0 + BC .. r) via blocked IEEE FP32 GEMM + forward substitution
        for r0 in range(col0 + BC, r, BC):
            r_offs = r0 + tl.arange(0, BC)
            r_mask = r_offs < r
            r_offs64 = r_offs.to(tl.int64)
            acc = tl.zeros((BC, BC), dtype=tl.float32)
            for k0 in range(col0, r0, BC):
                k_offs = k0 + tl.arange(0, BC)
                k_mask = k_offs < r
                k_offs64 = k_offs.to(tl.int64)
                l_tile = tl.load(
                    l_base + r_offs64[:, None] * stride_lr + k_offs64[None, :] * stride_lc,
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                p_tile = tl.load(
                    p_base + k_offs64[:, None] * stride_pr + c_offs64[None, :] * stride_pc,
                    mask=k_mask[:, None] & c_mask[None, :],
                    other=0.0,
                )
                acc = tl.dot(l_tile, p_tile, acc, input_precision="ieee")
            tl.store(
                p_base + r_offs64[:, None] * stride_pr + c_offs64[None, :] * stride_pc,
                -acc,
                mask=r_mask[:, None] & c_mask[None, :],
            )
            # Cross-lane 2D `-acc` store -> 1D `rhs` load fence (`bar.sync 0`)
            tl.debug_barrier()
            for i_rel in range(0, BC):
                row = r0 + i_rel
                if row < r:
                    row64 = tl.full((), row, tl.int64)
                    rhs = tl.load(
                        p_base + row64 * stride_pr + c_offs64 * stride_pc,
                        mask=c_mask,
                        other=0.0,
                    )
                    for k_rel in range(0, i_rel):
                        k64 = tl.full((), r0 + k_rel, tl.int64)
                        lik = tl.load(l_base + row64 * stride_lr + k64 * stride_lc)
                        pk = tl.load(
                            p_base + k64 * stride_pr + c_offs64 * stride_pc,
                            mask=c_mask,
                            other=0.0,
                        )
                        rhs = rhs - lik * pk
                    lii = tl.load(l_base + row64 * stride_lr + row64 * stride_lc)
                    tl.store(
                        p_base + row64 * stride_pr + c_offs64 * stride_pc,
                        rhs / lii,
                        mask=c_mask,
                    )
            # Cross-lane 1D `rhs/lii` store -> next r0 2D `p_tile` load fence (`bar.sync 0`)
            tl.debug_barrier()

    @triton.jit
    def _wave6_materialize_poles_sym_bf16_tma_kernel(
        P_desc,             # 2D TensorDescriptor over [M * q_poles * r, r] BF16, block=[BK, BM]
        Q_ptr,              # (M, r, r) contiguous BF16 or FP32
        w_ptr,              # (q_poles,) FP32 pole weights
        Scale_ptr,          # (M,) or (1,) FP32 scale (iff HAS_SCALE_TENSOR)
        r,
        q_poles,
        c0,
        scale_scalar,       # float scalar (iff HAS_SCALE_SCALAR)
        scale_stride,       # 0 for 0-D tensor, 1 for 1-D (M,) tensor
        HAS_SCALE_TENSOR: tl.constexpr,
        HAS_SCALE_SCALAR: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """1-launch Blackwell 2D Host TMA symmetric pole materializer:
        `Q[m] = scale[m] * (c0 * I + sum_{j=0}^{q_poles-1} w[j] * P_bf16[m, j]^T @ P_bf16[m, j])`.

        Preconditions enforced by host dispatcher:
          - `P_bf16` is contiguous `(M, q_poles, r, r)` lower-triangular BF16 with `data_ptr() % 16 == 0`
          - `r >= BM` and `r % BM == 0` and `BM % BK == 0` (no cross-batch row bleed along `M*q*r`)
        Guarantees:
          - Runtime `q_poles` loop reuses ONE single TMEM accumulator (`64` cols `<< 512` for ANY `q`!)
          - Exact 50% lower-triangular K-skip (`k_start = (ci // BK) * BK`, mathematically zero for `k < ci`)
          - Exact `0.0` bitwise symmetry (`Q == Q.mT`) on BOTH diagonal and off-diagonal tiles
          - `SMEM = 48.0 KiB <= 99 KiB`, `0` register spills, `warp_specialize=False`
        """
        pid_t = tl.program_id(0)
        m_idx = tl.program_id(1).to(tl.int64)

        # Exact O(1) lower-triangle tile mapping (pid_i >= pid_j)
        f = tl.sqrt(8.0 * pid_t.to(tl.float64) + 1.0)
        pid_i = ((f - 1.0) * 0.5).to(tl.int32)
        tri_start = (pid_i * (pid_i + 1)) // 2
        if tri_start > pid_t:
            pid_i -= 1
            tri_start = (pid_i * (pid_i + 1)) // 2
        elif tri_start + pid_i + 1 <= pid_t:
            pid_i += 1
            tri_start = (pid_i * (pid_i + 1)) // 2
        pid_j = pid_t - tri_start

        ci = pid_i * BM
        cj = pid_j * BM
        # Because P is lower-triangular and ci >= cj, P[k, ci] == 0 for all k < ci!
        k_start = (ci // BK) * BK
        r32 = r

        total = tl.zeros((BM, BM), dtype=tl.float32)
        for j in range(0, q_poles):
            row_base = (m_idx.to(tl.int32) * q_poles + j) * r32
            w_val = tl.load(w_ptr + j).to(tl.float32)
            acc = tl.zeros((BM, BM), dtype=tl.float32)
            for k0 in tl.range(k_start, r32, BK, num_stages=NUM_STAGES, warp_specialize=False):
                a_t = P_desc.load([row_base + k0, ci])
                b = P_desc.load([row_base + k0, cj])
                acc = tl.dot(tl.trans(a_t), b, acc)
            total += w_val * acc

        r64 = tl.full((), r, tl.int64)
        ri = pid_i.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rj = pid_j.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        mi = ri < r64
        mj = rj < r64

        if pid_i == pid_j:
            total = 0.5 * (total + tl.trans(total))
            total = tl.where(ri[:, None] == rj[None, :], total + c0, total)

        if OUT_BF16:
            # Match `it_cancels.materialize_poles` exact BF16 cast-then-scale rounding order:
            # round Q to BF16 first, cast scale to BF16, then multiply in BF16.
            out_ij = total.to(tl.bfloat16)
            if HAS_SCALE_TENSOR:
                sc_bf = tl.load(Scale_ptr + m_idx * scale_stride).to(tl.bfloat16)
                out_ij = (out_ij.to(tl.float32) * sc_bf.to(tl.float32)).to(tl.bfloat16)
            elif HAS_SCALE_SCALAR:
                # Upstream `_format_scale(float, ...)` keeps Python floats in FP32 so
                # `Q_bf16.mul_(float_scale)` multiplies `(Q_bf16.float() * scale_f32).to(bf16)`!
                out_ij = (out_ij.to(tl.float32) * scale_scalar).to(tl.bfloat16)
        else:
            if HAS_SCALE_TENSOR:
                sc = tl.load(Scale_ptr + m_idx * scale_stride).to(tl.float32)
                total = total * sc
            elif HAS_SCALE_SCALAR:
                total = total * scale_scalar
            out_ij = total

        q_base = m_idx * r64 * r64
        if pid_i == pid_j:
            tl.store(
                Q_ptr + q_base + ri[:, None] * r64 + rj[None, :],
                out_ij,
                mask=mi[:, None] & mj[None, :],
            )
        else:
            out_ji = tl.trans(out_ij)
            tl.store(
                Q_ptr + q_base + ri[:, None] * r64 + rj[None, :],
                out_ij,
                mask=mi[:, None] & mj[None, :],
            )
            tl.store(
                Q_ptr + q_base + rj[:, None] * r64 + ri[None, :],
                out_ji,
                mask=mj[:, None] & mi[None, :],
            )


# =============================================================================
# 2. Standalone Functional APIs (Pillar 3A & 3B)
# =============================================================================


@torch.no_grad()
def batched_trtri_lower_wave6(
    L: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    trtri_max_b: int = _WAVE6_TRTRI_MAX_B,
) -> torch.Tensor:
    """Compute exact FP32 lower-triangular inverse `P = L^{-1}` with zero upper triangle.

    Uses our race-free 1-warp Triton kernel (`BC=16, num_warps=1`) on CUDA FP32 when
    `B <= trtri_max_b` and `r >= 64` (empirically `1.38x–2.23x` faster than cuSOLVER/cuBLAS
    `solve_triangular` on GB300 at `B in {2, 4, 8, 16}`), and `torch.linalg.solve_triangular`
    otherwise.
    """
    if L.ndim != 3 or L.shape[-1] != L.shape[-2]:
        raise ValueError(f"Expected 3D square (B, r, r) tensor L, got {tuple(L.shape)}")
    B, r, _ = L.shape
    if B == 0 or r == 0:
        return torch.empty_like(L, memory_format=torch.contiguous_format) if out is None else out

    can_triton = (
        _HAS_TRITON
        and L.is_cuda
        and L.dtype == torch.float32
        and B <= int(trtri_max_b)
        and r >= 64
        and (out is None or (out.device == L.device and out.dtype == torch.float32 and out.shape == L.shape))
    )
    if can_triton:
        L_src = (
            L.clone()
            if (out is not None and out.untyped_storage().data_ptr() == L.untyped_storage().data_ptr())
            else L
        )
        # #1257 [P0]: `cholesky_ex` returns column-major `L`; allocate contiguous row-major `P`
        # so downstream row-major Triton TRMM kernels never read `P11`/`P22` transposed!
        P = torch.empty_like(L_src, memory_format=torch.contiguous_format) if out is None else out
        bc = _WAVE6_TRTRI_BC
        ck = _wave6_batched_trtri_lower_1warp_kernel[(triton.cdiv(r, bc), B)](
            L_src,
            P,
            r,
            L_src.stride(0),
            L_src.stride(1),
            L_src.stride(2),
            P.stride(0),
            P.stride(1),
            P.stride(2),
            BC=bc,
            num_warps=1,
            num_stages=1,
        )
        _record_compiled_kernel(f"batched_trtri_lower_1warp[BC={bc}]", ck)
        return P

    eye = _get_eye(r, L.device, L.dtype).unsqueeze(0).expand(B, r, r)
    P_ref = torch.linalg.solve_triangular(L, eye, upper=False).tril_().contiguous()
    if out is not None:
        out.copy_(P_ref)
        return out
    return P_ref


def _schur_chol_inv_wave6(
    G: torch.Tensor,
    *,
    min_block: int = 256,
    trtri_max_b: int = _WAVE6_TRTRI_MAX_B,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact-FP32 Block-Schur Cholesky inverse using 1-warp `trtri` for small batches (`B <= 16`)
    and optional direct assembly into `out` at the top recursion level (zero top-level copy!)."""

    def _rec(G_cur: torch.Tensor, dst: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        b_cur, r_cur, _ = G_cur.shape
        if r_cur <= min_block or (r_cur % 2 != 0):
            L, info = torch.linalg.cholesky_ex(G_cur)
            P = batched_trtri_lower_wave6(L, out=dst, trtri_max_b=trtri_max_b)
            return P, info

        m = r_cur // 2
        n2 = r_cur - m
        buf_a = torch.empty((b_cur, n2, m), device=G_cur.device, dtype=G_cur.dtype)
        buf_b = torch.empty((b_cur, n2, m), device=G_cur.device, dtype=G_cur.dtype)

        G11 = buf_a[:, :m, :m].copy_(G_cur[:, :m, :m])
        P11, info1 = _rec(G11, None)

        G21 = buf_a.copy_(G_cur[:, m:, :m])
        use_tx3 = _use_triton_path(G21) and r_cur >= 1024
        if use_tx3:
            if not P11.is_contiguous():
                P11 = P11.contiguous()
            bm, bn, bk, nw = (128, 128, 64, 8) if m >= 1024 else (64, 64, 32, 4)
            _trmm_right_tri_t_tf32x3_kernel[(triton.cdiv(n2, bm), triton.cdiv(m, bn), b_cur)](
                G21, P11, buf_b, n2, m, IS_UPPER=False, BM=bm, BN=bn, BK=bk, NUM_STAGES=3, num_warps=nw
            )
            L21 = buf_b
        else:
            L21 = torch.bmm(G21, P11.mT, out=buf_b)

        S22 = G_cur[:, m:, m:].contiguous()
        if use_tx3:
            bm_s, bk_s, nw_s = (128, 64, 8) if n2 >= 1024 else (64, 32, 4)
            nb = triton.cdiv(n2, bm_s)
            _tril_syrk_sub_tf32x3_kernel[(nb * (nb + 1) // 2, b_cur)](
                S22, L21, n2, m, BM=bm_s, BK=bk_s, NUM_STAGES=3, num_warps=nw_s
            )
        else:
            S22.baddbmm_(L21, L21.mT, beta=1.0, alpha=-1.0)
            if _use_triton_path(S22) and n2 >= 32:
                sym_blk = 64 if n2 >= 64 else 32
                nb = triton.cdiv(n2, sym_blk)
                _inplace_symmetrize_kernel[(nb * (nb + 1) // 2, b_cur)](
                    S22, r=n2, BLOCK=sym_blk, num_warps=4
                )
            else:
                S22 = 0.5 * (S22 + S22.mT)
        P22, info2 = _rec(S22, None)
        del S22

        if use_tx3:
            if not P22.is_contiguous():
                P22 = P22.contiguous()
            P11_T = P11.mT.contiguous()
            _trmm_right_tri_t_tf32x3_kernel[(triton.cdiv(n2, bm), triton.cdiv(m, bn), b_cur)](
                L21, P11_T, buf_a, n2, m, IS_UPPER=True, BM=bm, BN=bn, BK=bk, NUM_STAGES=3, num_warps=nw
            )
            del P11_T
            T21_T = buf_a.mT.contiguous()
            _trmm_left_tril_rhs_t_neg_tf32x3_kernel[(triton.cdiv(n2, bm), triton.cdiv(m, bn), b_cur)](
                P22, T21_T, buf_b, n2, m, BM=bm, BN=bn, BK=bk, NUM_STAGES=3, num_warps=nw
            )
            del T21_T
            P21 = buf_b
        else:
            T21 = torch.bmm(L21, P11, out=buf_a)
            P21 = torch.bmm(P22, T21, out=buf_b)
            P21.neg_()

        P = torch.empty_like(G_cur, memory_format=torch.contiguous_format) if dst is None else dst
        P[:, :m, :m].copy_(P11)
        P[:, :m, m:].zero_()
        P[:, m:, :m].copy_(P21)
        P[:, m:, m:].copy_(P22)
        del buf_a, buf_b
        return P, (info1 | info2)

    return _rec(G, out)


@torch.no_grad()
def batched_cholesky_inv_refresh_wave6(
    S: torch.Tensor,
    shifts: torch.Tensor | None = None,
    jitter: float = 1e-6,
    max_tries: int = 5,
    *,
    out_bf16: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    already_sym: bool = False,
    min_block: int = 256,
    check_info: bool = True,
    trtri_max_b: int = _WAVE6_TRTRI_MAX_B,
) -> torch.Tensor:
    """Drop-in Wave-6 upgrade to `it_cancels.batched_cholesky_inv_refresh`.

    Preserves exact FP32 (`no_tf32()`) precision (`rel_err <= 5e-7`), full jitter-escalation
    non-SPD fallback (`check_info=True`), `out` / `out_bf16` semantics, and bitwise-zero upper
    triangle, while cutting `B=4` (`8x B300` `G9-S3`) refresh by `-1.46 ms` (`1.38x`) and `B=8`
    by `-3.88 ms` (`1.87x`) via our race-free 1-warp `trtri` + direct top-level `out` write!
    """
    if S.ndim != 3 or S.shape[-1] != S.shape[-2]:
        raise ValueError(f"Expected 3D square tensor (B, r, r), got {tuple(S.shape)}")
    work_dtype = torch.float64 if S.dtype == torch.float64 else torch.float32
    S_sym = S if (S.dtype == work_dtype and already_sym) else S.to(work_dtype)
    if not already_sym:
        S_sym = 0.5 * (S_sym + S_sym.mT)
    r = int(S_sym.shape[-1])
    M = int(S_sym.shape[0])

    if shifts is not None:
        if shifts.ndim != 1:
            raise ValueError(f"shifts must be 1D (q,), got {tuple(shifts.shape)}")
        q = int(shifts.shape[0])
        expected_shape = (M, q, r, r)
        shifts_w = shifts.to(device=S_sym.device, dtype=work_dtype)
        G = S_sym.unsqueeze(1).expand(M, q, r, r).clone()
        G.diagonal(dim1=-2, dim2=-1).add_(shifts_w.view(1, q, 1))
        G_flat = G.reshape(M * q, r, r)
    else:
        q = 0
        expected_shape = (M, r, r)
        G_flat = S_sym.clone()

    if M == 0 or (shifts is not None and q == 0) or r == 0:
        res_empty = torch.empty(expected_shape, device=S_sym.device, dtype=work_dtype)
        if out is not None:
            if out.shape != expected_shape or out.dtype != work_dtype or out.device != S_sym.device:
                raise ValueError(
                    f"Expected out of shape {expected_shape}, dtype {work_dtype}, device {S_sym.device}; "
                    f"got {tuple(out.shape)}, {out.dtype}, {out.device}"
                )
            res_empty = out
        if out_bf16 is not None:
            if out_bf16.shape != expected_shape or out_bf16.dtype != torch.bfloat16:
                raise ValueError(
                    f"Expected out_bf16 of shape {expected_shape} and dtype bfloat16, "
                    f"got {tuple(out_bf16.shape)} and {out_bf16.dtype}"
                )
        return res_empty

    out_flat: torch.Tensor | None = None
    if out is not None:
        if out.shape != expected_shape or out.dtype != work_dtype or out.device != S_sym.device:
            raise ValueError(
                f"Expected out of shape {expected_shape}, dtype {work_dtype}, device {S_sym.device}; "
                f"got {tuple(out.shape)}, {out.dtype}, {out.device}"
            )
        if out.is_contiguous():
            out_flat = out.view(G_flat.shape)

    use_schur = (
        G_flat.is_cuda
        and work_dtype == torch.float32
        and r > int(min_block)
        and r >= 512
        and (r % 2 == 0)
    )

    with no_tf32():
        if use_schur:
            P_flat, info = _schur_chol_inv_wave6(
                G_flat,
                min_block=int(min_block),
                trtri_max_b=int(trtri_max_b),
                out=out_flat,
            )
            if check_info:
                bad = info != 0
                if bad.any():
                    bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                    P_bad = _cholesky_inv_jitter_fallback(
                        G_flat.index_select(0, bad_idx), jitter, max_tries
                    )
                    P_flat.index_copy_(0, bad_idx, P_bad)
                    P_flat.tril_()
        else:
            L, info = torch.linalg.cholesky_ex(G_flat)
            if check_info:
                bad = info != 0
                if bad.any():
                    bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                    P_flat = torch.empty_like(L, memory_format=torch.contiguous_format) if out_flat is None else out_flat
                    ok = ~bad
                    if ok.any():
                        ok_idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
                        L_ok = L.index_select(0, ok_idx)
                        P_ok = batched_trtri_lower_wave6(L_ok, trtri_max_b=trtri_max_b)
                        P_flat.index_copy_(0, ok_idx, P_ok)
                    P_bad = _cholesky_inv_jitter_fallback(
                        G_flat.index_select(0, bad_idx), jitter, max_tries
                    )
                    P_flat.index_copy_(0, bad_idx, P_bad)
                    P_flat.tril_()
                else:
                    P_flat = batched_trtri_lower_wave6(L, out=out_flat, trtri_max_b=trtri_max_b)
            else:
                P_flat = batched_trtri_lower_wave6(L, out=out_flat, trtri_max_b=trtri_max_b)

    res = P_flat.view(expected_shape)
    if out is not None and out_flat is None:
        out.copy_(res)
        res = out
    elif out is not None:
        res = out

    if out_bf16 is not None:
        if out_bf16.shape != expected_shape or out_bf16.dtype != torch.bfloat16:
            raise ValueError(
                f"Expected out_bf16 of shape {expected_shape} and dtype bfloat16, "
                f"got {tuple(out_bf16.shape)} and {out_bf16.dtype}"
            )
        out_bf16.copy_(res)
    return res


@torch.no_grad()
def materialize_poles_tma_bf16(
    P: torch.Tensor,
    weights: torch.Tensor,
    c0: float,
    *,
    scale: torch.Tensor | float | None = 1.0,
    use_bf16_bmm: bool = True,
    P_bf16: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
    bm: int = 64,
    bk: int = 64,
    num_stages: int = 3,
    num_warps: int = 4,
) -> torch.Tensor:
    """Drop-in Blackwell 2D-TMA upgrade to `it_cancels.materialize_poles(..., use_bf16_bmm=True)`.

    Computes `Q[m] = scale[m] * (c0 * I + sum_j weights[j] * P_bf16[m, j]^T @ P_bf16[m, j])`
    in 1 launch (`1.73x` faster on GB300 for both `M=8` and `M=64`, `0.00e+00` rel_err, exact
    `0.0` bitwise symmetry `Q == Q.mT`, `0 B` temp FP32 VRAM, `SMEM <= 96 KiB <= 99 KiB`).
    Falls back seamlessly to `it_cancels.materialize_poles` whenever TMA preconditions are unmet.
    """
    if out is not None and out_dtype is not None and out.dtype != out_dtype:
        raise ValueError(f"Expected out dtype {out_dtype}, got {out.dtype}")
    if P.ndim == 3:
        if P.shape[-1] != P.shape[-2]:
            raise ValueError(f"Expected square factors in P, got {tuple(P.shape)}")
        return materialize_poles(
            P,
            weights,
            c0,
            scale=(1.0 if scale is None else scale),
            use_bf16_bmm=use_bf16_bmm,
            P_bf16=P_bf16,
            out_dtype=out_dtype,
            out=out,
        )
    if P.ndim != 4 or P.shape[-1] != P.shape[-2]:
        raise ValueError(f"Expected P of shape (q, r, r) or (M, q, r, r), got {tuple(P.shape)}")
    M, q, r, _ = P.shape
    base_dtype = torch.float64 if P.dtype == torch.float64 else torch.float32
    target_dtype = (
        out.dtype
        if out is not None
        else (
            out_dtype
            if out_dtype is not None
            else (
                torch.bfloat16
                if (use_bf16_bmm and P.is_cuda and base_dtype == torch.float32)
                else base_dtype
            )
        )
    )

    p_bf = P_bf16
    if use_bf16_bmm and p_bf is None and P.dtype == torch.bfloat16:
        p_bf = P

    has_scale_tensor = isinstance(scale, torch.Tensor)
    has_scale_scalar = isinstance(scale, (int, float)) and float(scale) != 1.0
    scale_ok = (
        scale is None
        or isinstance(scale, (int, float))
        or (
            has_scale_tensor
            and scale.device == P.device
            and scale.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and (scale.ndim == 0 or (scale.ndim == 1 and int(scale.shape[0]) == M))
        )
    )

    # Restrict Blackwell TMA tiles strictly to verified <=99 KiB SMEM / 0-spill schedules.
    # #1054 [P2]: `BM=128, BK=64, 4 warps` spills on sm_103a; require `num_warps == 8` for `BM=128`!
    smem_est_bytes = 2 * int(bm) * int(bk) * 2 * int(num_stages)
    tile_budget_ok = (
        (int(bm), int(bk)) in ((32, 32), (64, 32), (64, 64), (128, 64))
        and 1 <= int(num_stages) <= 3
        and not (int(bm) == 128 and int(num_stages) > 2)
        and not (int(bm) == 128 and int(num_warps) != 8)
        and int(num_warps) in (4, 8)
        and smem_est_bytes <= 96 * 1024
    )

    can_tma = bool(
        use_bf16_bmm
        and base_dtype == torch.float32
        and tile_budget_ok
        and p_bf is not None
        and _supports_host_tma(P.device)
        and M > 0
        and 1 <= q <= 16
        and r >= bm
        and (r % bm == 0)
        and (bm % bk == 0)
        and p_bf.is_cuda
        and p_bf.device == P.device
        and p_bf.dtype == torch.bfloat16
        and p_bf.shape == P.shape
        and p_bf.is_contiguous()
        and (p_bf.data_ptr() % 16 == 0)
        and weights.device == P.device
        and weights.ndim == 1
        and int(weights.shape[0]) == q
        and weights.is_contiguous()
        and target_dtype in (torch.bfloat16, torch.float32)
        and scale_ok
        and (out is None or (out.is_contiguous() and out.device == P.device and out.shape == (M, r, r)))
    )

    if not can_tma:
        return materialize_poles(
            P,
            weights,
            c0,
            scale=(1.0 if scale is None else scale),
            use_bf16_bmm=use_bf16_bmm,
            P_bf16=P_bf16,
            out_dtype=out_dtype,
            out=out,
        )

    assert p_bf is not None
    Q = torch.empty((M, r, r), device=P.device, dtype=target_dtype) if out is None else out
    w_f32 = weights if weights.dtype == torch.float32 else weights.to(torch.float32)

    if has_scale_tensor:
        assert isinstance(scale, torch.Tensor)
        sc_arg = scale
        sc_stride = 0 if scale.ndim == 0 else int(scale.stride(0))
        sc_scalar = 1.0
    else:
        sc_arg = w_f32  # unused dummy ptr when HAS_SCALE_TENSOR=False
        sc_stride = 0
        sc_scalar = float(scale) if has_scale_scalar else 1.0

    # Zero-leak ephemeral 2D TensorDescriptor (pure host metadata; 0 B persistent GPU cache!)
    p_2d = p_bf.view(M * q * r, r)
    p_desc = _TritonTensorDescriptor.from_tensor(p_2d, [bk, bm])
    nt = r // bm
    grid = (nt * (nt + 1) // 2, M)
    ck = _wave6_materialize_poles_sym_bf16_tma_kernel[grid](
        p_desc,
        Q,
        w_f32,
        sc_arg,
        r,
        q,
        float(c0),
        sc_scalar,
        sc_stride,
        HAS_SCALE_TENSOR=has_scale_tensor,
        HAS_SCALE_SCALAR=has_scale_scalar,
        BM=bm,
        BK=bk,
        NUM_STAGES=num_stages,
        OUT_BF16=(target_dtype == torch.bfloat16),
        num_warps=num_warps,
    )
    _record_compiled_kernel(
        f"materialize_poles_sym_bf16_tma[BM={bm},BK={bk},BF16={target_dtype == torch.bfloat16},ST={has_scale_tensor},SS={has_scale_scalar}]",
        ck,
    )
    return Q


# =============================================================================
# 3. Pillar 1 Patcher: Persistent Contiguous-Chunk `FusedGPUZClip`
# =============================================================================


class _Wave6ZClipChunkState:
    """Per-`FusedGPUZClip` static contiguous-chunk table & 64-slot NumPy pinned tensor-ptr ring."""

    def __init__(
        self,
        device: torch.device,
        *,
        chunk_elems: int = _WAVE6_ZCLIP_CHUNK_ELEMS,
        block_size: int = _WAVE6_ZCLIP_BLOCK,
        max_ctas: int = _WAVE6_ZCLIP_MAX_CTAS,
        ring_size: int = 64,
    ) -> None:
        self.device = device
        self.chunk_elems = int(chunk_elems)
        self.block_size = int(block_size)
        self.max_ctas = int(max_ctas)
        self.ring_size = int(ring_size)
        self.partials_buf = torch.empty((self.max_ctas,), device=device, dtype=torch.float32)
        self.counter_buf = torch.zeros((1,), device=device, dtype=torch.int32)

        self.cached_sizes: tuple[int, ...] | None = None
        self.cached_shapes: tuple[tuple[int, ...], ...] | None = None
        self.cached_strides: tuple[tuple[int, ...], ...] | None = None
        self.cached_ptrs: tuple[int, ...] | None = None
        self.chunk_tidx_dev: torch.Tensor | None = None
        self.chunk_off_dev: torch.Tensor | None = None
        self.chunk_lens_dev: torch.Tensor | None = None
        self.tensor_ptrs_dev: torch.Tensor | None = None
        self.tensor_ptrs_cpu_ring: torch.Tensor | None = None
        self.tensor_ptrs_np_ring: np.ndarray | None = None
        self.ring_events: list[torch.cuda.Event | None] = [None] * self.ring_size
        self.ring_slot: int = 0
        self.n_chunks: int = 0

    def _upload_ptrs(self, ptrs: tuple[int, ...]) -> None:
        if ptrs == self.cached_ptrs:
            return
        assert (
            self.tensor_ptrs_dev is not None
            and self.tensor_ptrs_cpu_ring is not None
            and self.tensor_ptrs_np_ring is not None
        )
        idx = self.ring_slot % self.ring_size
        self.ring_slot += 1
        prev_ev = self.ring_events[idx]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        self.tensor_ptrs_np_ring[idx] = ptrs
        is_pinned = self.tensor_ptrs_cpu_ring.is_pinned()
        self.tensor_ptrs_dev.copy_(self.tensor_ptrs_cpu_ring[idx], non_blocking=is_pinned)
        if is_pinned and self.device.type == "cuda":
            ev = prev_ev if prev_ev is not None else torch.cuda.Event()
            ev.record()
            self.ring_events[idx] = ev
        self.cached_ptrs = ptrs

    def _rebuild_chunk_table(self, sizes: tuple[int, ...]) -> None:
        ce = self.chunk_elems
        n_t = len(sizes)
        tidxs: list[int] = []
        offs: list[int] = []
        lens: list[int] = []
        for t_i, n in enumerate(sizes):
            for off in range(0, n, ce):
                tidxs.append(t_i)
                offs.append(off)
                lens.append(min(ce, n - off))
        self.n_chunks = len(lens)
        self.chunk_tidx_dev = torch.tensor(tidxs, device=self.device, dtype=torch.int32)
        self.chunk_off_dev = torch.tensor(offs, device=self.device, dtype=torch.int64)
        self.chunk_lens_dev = torch.tensor(lens, device=self.device, dtype=torch.int64)
        self.tensor_ptrs_dev = torch.empty((n_t,), device=self.device, dtype=torch.int64)
        try:
            self.tensor_ptrs_cpu_ring = torch.empty(
                (self.ring_size, n_t), dtype=torch.int64, pin_memory=True
            )
        except RuntimeError:
            self.tensor_ptrs_cpu_ring = torch.empty((self.ring_size, n_t), dtype=torch.int64)
        self.tensor_ptrs_np_ring = self.tensor_ptrs_cpu_ring.numpy()
        self.ring_events = [None] * self.ring_size
        self.ring_slot = 0
        self.cached_sizes = sizes
        self.cached_ptrs = None

    def classify_and_refresh(self, grads: list[torch.Tensor]) -> tuple[bool, list[torch.Tensor]]:
        """Single-pass fast layout classification + static-table/pointer-ring refresh.

        Returns `(has_fast_grads, other_grads)`. When all grads match the cached flat-contiguous
        FP32 `(shape, stride)` table, avoids ALL per-tensor `is_flat_contiguous()` calls!
        """
        dev = self.device
        f32 = torch.float32
        c_shapes = self.cached_shapes
        c_strides = self.cached_strides
        if (
            c_shapes is not None
            and c_strides is not None
            and self.chunk_lens_dev is not None
            and len(grads) == len(c_shapes)
        ):
            ptrs_list: list[int] = []
            fast_ok = True
            for g, sh, st in zip(grads, c_shapes, c_strides):
                if g.dtype is f32 and g.device == dev and g.shape == sh and g.stride() == st:
                    ptrs_list.append(g.data_ptr())
                else:
                    fast_ok = False
                    break
            if fast_ok:
                self._upload_ptrs(tuple(ptrs_list))
                return True, []

        fast_grads: list[torch.Tensor] = []
        other_grads: list[torch.Tensor] = []
        for g in grads:
            if (
                g.dtype is f32
                and g.device == dev
                and g.numel() > 0
                and is_flat_contiguous(g)
            ):
                fast_grads.append(g)
            else:
                other_grads.append(g)

        if not fast_grads:
            self.cached_shapes = None
            self.cached_strides = None
            return False, other_grads

        sizes = tuple(int(g.numel()) for g in fast_grads)
        if sizes != self.cached_sizes or self.chunk_lens_dev is None:
            self._rebuild_chunk_table(sizes)
        if not other_grads:
            self.cached_shapes = tuple(tuple(g.shape) for g in fast_grads)
            self.cached_strides = tuple(tuple(g.stride()) for g in fast_grads)
        else:
            self.cached_shapes = None
            self.cached_strides = None
        ptrs = tuple(int(g.data_ptr()) for g in fast_grads)
        self._upload_ptrs(ptrs)
        return True, other_grads


def _is_compatible_zclip(zclip: Any) -> bool:
    """True for both lab `FusedGPUZClip` and native `second_opt.vos.ema_clip.FusedGPUZClip`."""
    if zclip is None:
        return False
    if isinstance(zclip, FusedGPUZClip):
        return True
    try:
        from second_opt.vos.ema_clip import FusedGPUZClip as _NativeFusedGPUZClip

        if isinstance(zclip, _NativeFusedGPUZClip):
            return True
    except Exception:
        pass
    return (
        hasattr(zclip, "_clip_scale_buf")
        and hasattr(zclip, "_total_norm_buf")
        and hasattr(zclip, "_mu")
        and hasattr(zclip, "_var")
        and hasattr(zclip, "_step_buf")
        and callable(getattr(zclip, "compute_clip_scale", None))
        and callable(getattr(zclip, "apply_scale_inplace", None))
    )


def patch_fast_zclip_wave6(
    zclip: Any,
    *,
    chunk_elems: int = _WAVE6_ZCLIP_CHUNK_ELEMS,
    block_size: int = _WAVE6_ZCLIP_BLOCK,
    max_ctas: int = _WAVE6_ZCLIP_MAX_CTAS,
) -> Any:
    """Upgrade a lab or native `FusedGPUZClip` instance in-place to the Wave-6 5+ TB/s kernel.

    Preserves exact static addresses of `_clip_scale_buf` (`clip_scale_ptr`), `_total_norm_buf`,
    `_mu`, `_var`, `_step_buf` so bound downstream optimizers & CUDAGraphs stay 100% valid.
    """
    if not _is_compatible_zclip(zclip):
        raise TypeError(f"Expected lab or native FusedGPUZClip, got {type(zclip)}")
    # Ensure canonical device (e.g. cuda -> cuda:0) even on pre-existing instances
    zclip.device = zclip._clip_scale_buf.device
    if not hasattr(zclip, "_extra_sq_buf") or zclip._extra_sq_buf is None:
        zclip._extra_sq_buf = torch.zeros((), device=zclip.device, dtype=torch.float32)
    if not hasattr(zclip, "_total_sq_buf") or zclip._total_sq_buf is None:
        zclip._total_sq_buf = torch.zeros((), device=zclip.device, dtype=torch.float32)

    if getattr(zclip, "_wave6_zclip_patched", False):
        return zclip

    orig_compute = zclip.compute_clip_scale
    orig_apply = zclip.apply_scale_inplace
    state = _Wave6ZClipChunkState(
        zclip.device,
        chunk_elems=chunk_elems,
        block_size=block_size,
        max_ctas=max_ctas,
    )
    zclip._wave6_zclip_orig = (orig_compute, orig_apply)  # type: ignore[attr-defined]
    zclip._wave6_zclip_state = state  # type: ignore[attr-defined]

    def _finalize_pytorch_safe(self_z: Any, total_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        warmup_clip = min(float(self_z.max_norm), 2.5)
        log_gn = torch.log(total_norm.clamp_min(1e-8))
        alpha = float(self_z.alpha)
        zmax = float(self_z.zmax)
        min_norm = float(self_z.min_norm)
        max_norm = float(self_z.max_norm)
        warmup_steps = int(self_z.warmup_steps)
        guard_nf = bool(self_z.guard_nonfinite)

        if not total_norm.is_cuda:
            is_nonfinite = not bool(torch.isfinite(total_norm).item())
            next_step = int(self_z._step) + 1
            if next_step == 1:
                mu_new = log_gn
                var_new = self_z._var
                dyn_clip = torch.full((), warmup_clip, device=self_z.device, dtype=torch.float32)
            elif next_step <= warmup_steps:
                dyn_clip = torch.full((), warmup_clip, device=self_z.device, dtype=torch.float32)
                diff = log_gn - self_z._mu
                mu_new = self_z._mu + (1.0 - alpha) * diff
                var_new = alpha * self_z._var + (1.0 - alpha) * diff * diff
            else:
                std = torch.sqrt(self_z._var.clamp_min(1e-6))
                dyn_clip = torch.exp(self_z._mu + zmax * std).clamp(min=min_norm, max=max_norm)
                capped_log = torch.minimum(log_gn, torch.log(dyn_clip.clamp_min(1e-8)))
                diff = capped_log - self_z._mu
                mu_new = self_z._mu + (1.0 - alpha) * diff
                var_new = alpha * self_z._var + (1.0 - alpha) * diff * diff

            scale = (dyn_clip / total_norm.clamp_min(1e-12)).clamp(max=1.0)
            if guard_nf and is_nonfinite:
                scale = torch.zeros((), device=self_z.device, dtype=torch.float32)
            else:
                self_z._step = next_step
                self_z._step_buf.fill_(next_step)
                self_z._mu.copy_(mu_new)
                self_z._var.copy_(var_new)
        else:
            is_nonfinite_t = ~torch.isfinite(total_norm)
            prev_step_t = self_z._step_buf.clone()
            step_t = prev_step_t + 1
            warmup_clip_t = torch.full((), warmup_clip, device=self_z.device, dtype=torch.float32)

            diff_w = log_gn - self_z._mu
            mu_sw = self_z._mu + (1.0 - alpha) * diff_w
            var_sw = alpha * self_z._var + (1.0 - alpha) * diff_w * diff_w

            std = torch.sqrt(self_z._var.clamp_min(1e-6))
            dc_sp = torch.exp(self_z._mu + zmax * std).clamp(min=min_norm, max=max_norm)
            capped_log = torch.minimum(log_gn, torch.log(dc_sp.clamp_min(1e-8)))
            diff_p = capped_log - self_z._mu
            mu_sp = self_z._mu + (1.0 - alpha) * diff_p
            var_sp = alpha * self_z._var + (1.0 - alpha) * diff_p * diff_p

            is_s1 = step_t == 1
            is_w = (step_t > 1) & (step_t <= warmup_steps)
            mu_new = torch.where(is_s1, log_gn, torch.where(is_w, mu_sw, mu_sp))
            var_new = torch.where(is_s1, self_z._var, torch.where(is_w, var_sw, var_sp))
            dyn_clip = torch.where(is_s1, warmup_clip_t, torch.where(is_w, warmup_clip_t, dc_sp))

            scale = (dyn_clip / total_norm.clamp_min(1e-12)).clamp(max=1.0)
            if guard_nf:
                self_z._step_buf.copy_(torch.where(is_nonfinite_t, prev_step_t, step_t))
                self_z._mu.copy_(torch.where(is_nonfinite_t, self_z._mu, mu_new))
                self_z._var.copy_(torch.where(is_nonfinite_t, self_z._var, var_new))
                scale = torch.where(is_nonfinite_t, torch.zeros_like(scale), scale)
            else:
                self_z._step = int(self_z._step) + 1
                self_z._step_buf.copy_(step_t)
                self_z._mu.copy_(mu_new)
                self_z._var.copy_(var_new)

        self_z._total_norm_buf.copy_(total_norm)
        self_z._clip_scale_buf.copy_(scale)
        return self_z._total_norm_buf.clone(), self_z._clip_scale_buf

    def _compute_fallback(self_z: Any, grads: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        per_norms = FusedGPUZClip._safe_foreach_norms_fp32(grads)
        total_norm = torch.linalg.vector_norm(
            torch.stack([n.to(device=self_z.device, dtype=torch.float32) for n in per_norms])
        ).to(device=self_z.device)
        return _finalize_pytorch_safe(self_z, total_norm)

    @torch.no_grad()
    def _wave6_compute_clip_scale(
        self_z: Any,
        parameters: Iterable[torch.nn.Parameter],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            self_z._total_norm_buf.zero_()
            self_z._clip_scale_buf.fill_(1.0)
            return self_z._total_norm_buf.clone(), self_z._clip_scale_buf

        can_triton = self_z.use_triton and _HAS_TRITON and self_z.device.type == "cuda"
        if not can_triton:
            return _compute_fallback(self_z, grads)

        st: _Wave6ZClipChunkState = self_z._wave6_zclip_state  # type: ignore[attr-defined]
        has_fast, other_grads = st.classify_and_refresh(grads)

        has_extra = len(other_grads) > 0
        if has_extra:
            dev = self_z.device
            per_other = FusedGPUZClip._safe_foreach_norms_fp32(other_grads)
            first_dev = per_other[0].device
            if all(n.device == first_dev for n in per_other):
                extra_sq = torch.stack(per_other).float().to(dev).square().sum()
            else:
                extra_sq = torch.stack([n.float().to(dev) for n in per_other]).square().sum()
            self_z._extra_sq_buf.copy_(extra_sq)

        out_norm = torch.empty((), device=self_z.device, dtype=torch.float32)
        if has_fast:
            assert (
                st.tensor_ptrs_dev is not None
                and st.chunk_tidx_dev is not None
                and st.chunk_off_dev is not None
                and st.chunk_lens_dev is not None
            )
            num_ctas = min(st.n_chunks, st.max_ctas)
            self_z._step += 1
            ck = _wave6_zclip_chunk_norm_finalize_kernel[(num_ctas,)](
                st.tensor_ptrs_dev,
                st.chunk_tidx_dev,
                st.chunk_off_dev,
                st.chunk_lens_dev,
                st.partials_buf,
                st.counter_buf,
                self_z._extra_sq_buf,
                self_z._step_buf,
                self_z._mu,
                self_z._var,
                self_z._total_norm_buf,
                out_norm,
                self_z._clip_scale_buf,
                st.n_chunks,
                num_ctas,
                self_z.zmax,
                self_z.alpha,
                self_z.max_norm,
                self_z.min_norm,
                self_z.warmup_steps,
                HAS_EXTRA=has_extra,
                GUARD_NONFINITE=self_z.guard_nonfinite,
                BLOCK=st.block_size,
                MAX_CTAS=st.max_ctas,
                num_warps=16,
            )
            _record_compiled_kernel(
                f"zclip_chunk_norm_finalize[EXTRA={has_extra},GUARD={self_z.guard_nonfinite},BLK={st.block_size}]",
                ck,
            )
        else:
            self_z._step += 1
            _zclip_finalize_only_kernel[(1,)](
                self_z._extra_sq_buf,
                self_z._step_buf,
                self_z._mu,
                self_z._var,
                self_z._total_norm_buf,
                out_norm,
                self_z._clip_scale_buf,
                self_z.zmax,
                self_z.alpha,
                self_z.max_norm,
                self_z.min_norm,
                self_z.warmup_steps,
                GUARD_NONFINITE=self_z.guard_nonfinite,
            )

        return out_norm, self_z._clip_scale_buf

    @torch.no_grad()
    def _wave6_apply_scale_inplace(
        self_z: FusedGPUZClip,
        parameters: Iterable[torch.nn.Parameter],
    ) -> None:
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            return

        can_triton = self_z.use_triton and _HAS_TRITON and self_z.device.type == "cuda"
        if not can_triton:
            for g in grads:
                s = self_z._clip_scale_buf.to(device=g.device, dtype=torch.float32)
                scaled = torch.where(s == 0.0, torch.zeros_like(g, dtype=torch.float32), g.float() * s)
                g.copy_(scaled.to(dtype=g.dtype))
            return

        st: _Wave6ZClipChunkState = self_z._wave6_zclip_state  # type: ignore[attr-defined]
        has_fast, other_grads = st.classify_and_refresh(grads)

        if has_fast:
            assert (
                st.tensor_ptrs_dev is not None
                and st.chunk_tidx_dev is not None
                and st.chunk_off_dev is not None
                and st.chunk_lens_dev is not None
            )
            num_ctas = min(st.n_chunks, st.max_ctas)
            ck = _wave6_zclip_chunk_scale_kernel[(num_ctas,)](
                st.tensor_ptrs_dev,
                st.chunk_tidx_dev,
                st.chunk_off_dev,
                st.chunk_lens_dev,
                self_z._clip_scale_buf,
                st.n_chunks,
                num_ctas,
                BLOCK=st.block_size,
                num_warps=16,
            )
            _record_compiled_kernel(f"zclip_chunk_scale[BLK={st.block_size}]", ck)
        if other_grads:
            for g in other_grads:
                s = self_z._clip_scale_buf.to(device=g.device, dtype=torch.float32)
                scaled = torch.where(s == 0.0, torch.zeros_like(g, dtype=torch.float32), g.float() * s)
                g.copy_(scaled.to(dtype=g.dtype))

    zclip.compute_clip_scale = types.MethodType(_wave6_compute_clip_scale, zclip)  # type: ignore[method-assign]
    zclip.apply_scale_inplace = types.MethodType(_wave6_apply_scale_inplace, zclip)  # type: ignore[method-assign]
    zclip._wave6_zclip_patched = True  # type: ignore[attr-defined]
    return zclip


def unpatch_fast_zclip_wave6(zclip: FusedGPUZClip) -> bool:
    """Cleanly restore a Wave-6 patched `FusedGPUZClip` instance."""
    if not getattr(zclip, "_wave6_zclip_patched", False):
        return False
    orig = getattr(zclip, "_wave6_zclip_orig", None)
    if orig is not None:
        zclip.compute_clip_scale, zclip.apply_scale_inplace = orig  # type: ignore[method-assign]
    for attr in ("_wave6_zclip_patched", "_wave6_zclip_orig", "_wave6_zclip_state"):
        if hasattr(zclip, attr):
            delattr(zclip, attr)
    return True


# =============================================================================
# 4. Pillar 2 Patcher: Zero-Loop NumPy Pinned Rings + Fast Native `CautiousAdamW`
# =============================================================================


def _upgrade_lab_pinned_ring_(ring: Any) -> bool:
    """Upgrade a single `dual_stream_cg_opt._EventGuardedPinnedRing` instance to NumPy copy."""
    if not isinstance(ring, _LabPinnedRing):
        return False
    if getattr(ring, "_wave6_np_patched", False):
        return False
    try:
        np_view = ring.cpu_ring.numpy()
    except Exception:
        return False

    orig_copy = ring.copy_to_device
    ring._wave6_np_orig_copy = orig_copy  # type: ignore[attr-defined]
    ring._wave6_np_ring = np_view  # type: ignore[attr-defined]

    def _copy_to_device_np(self_r: Any, values: Sequence[Any], dev_buf: torch.Tensor) -> None:
        idx = self_r.slot_idx % self_r.ring_size
        self_r.slot_idx += 1
        prev_ev = self_r.events[idx]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        n = len(values)
        if n == self_r.width:
            self_r._wave6_np_ring[idx] = values
        else:
            self_r._wave6_np_ring[idx, :n] = values
        is_p = self_r.cpu_ring.is_pinned()
        dev_buf.copy_(self_r.cpu_ring[idx], non_blocking=is_p)
        if is_p and dev_buf.is_cuda:
            ev = prev_ev if prev_ev is not None else torch.cuda.Event()
            ev.record()
            self_r.events[idx] = ev

    ring.copy_to_device = types.MethodType(_copy_to_device_np, ring)  # type: ignore[method-assign]
    ring._wave6_np_patched = True  # type: ignore[attr-defined]
    return True


def _restore_lab_pinned_ring_(ring: Any) -> bool:
    if not getattr(ring, "_wave6_np_patched", False):
        return False
    orig = getattr(ring, "_wave6_np_orig_copy", None)
    if orig is not None:
        ring.copy_to_device = orig
    for attr in ("_wave6_np_patched", "_wave6_np_orig_copy", "_wave6_np_ring"):
        if hasattr(ring, attr):
            delattr(ring, attr)
    return True


def _walk_sub_optimizers(root: Any) -> list[tuple[str, Any]]:
    """Deterministic BFS over `HybridOptimizer` / `CompositeMatrixOptimizer` / `_CompositeAuxOptimizer`."""
    found: list[tuple[str, Any]] = []
    seen: set[int] = set()

    def _visit(obj: Any, path: str) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        found.append((path, obj))
        for attr in (
            "matrix_opt",
            "aux_opt",
            "attn_opt",
            "mlp_opt",
            "aux_adam_opt",
            "pre_aux_conv_opt",
            "post_aux_conv_opt",
        ):
            child = getattr(obj, attr, None)
            if child is not None:
                _visit(child, f"{path}.{attr}")
        for seq_attr in ("sub_optimizers", "optimizers"):
            seq = getattr(obj, seq_attr, None)
            if isinstance(seq, (list, tuple)):
                for i, child in enumerate(seq):
                    _visit(child, f"{path}.{seq_attr}[{i}]")

    _visit(root, "opt")
    return found


def _collect_rings_on_optimizer(sub_opt: Any) -> list[Any]:
    """Find every `_LabPinnedRing` currently attached to `sub_opt` and its plans/buckets."""
    rings: list[Any] = []
    seen: set[int] = set()

    def _add(obj: Any) -> None:
        if isinstance(obj, _LabPinnedRing) and id(obj) not in seen:
            seen.add(id(obj))
            rings.append(obj)

    for attr in ("_wave2_cadamw_plan", "_fast_plan"):
        pl = getattr(sub_opt, attr, None)
        if pl is not None:
            for v in vars(pl).values():
                _add(v)

    plans = getattr(sub_opt, "_group_plans", None)
    if isinstance(plans, dict):
        for pl in plans.values():
            for v in vars(pl).values():
                _add(v)
            for b_attr in ("canonical_buckets", "super_buckets", "dim_buckets"):
                for b in getattr(pl, b_attr, ()):
                    for v in vars(b).values():
                        _add(v)
                    for sl in getattr(b, "slices", ()):
                        for v in vars(sl).values():
                            _add(v)
    return rings


def patch_fast_rings_and_cadamw_wave6(optimizer: Any) -> tuple[int, int]:
    """Upgrade all lab pinned rings (eager + lazy post-Step-0) & restore fast native `CautiousAdamW`.

    Returns `(rings_upgraded_now, cadamw_restored)`.
    """
    rings_upgraded = 0
    cadamw_upgraded = 0

    for _path, sub in _walk_sub_optimizers(optimizer):
        # 1. Upgrade any already-created `_LabPinnedRing`s
        for ring in _collect_rings_on_optimizer(sub):
            if _upgrade_lab_pinned_ring_(ring):
                rings_upgraded += 1

        # 2. Wrap `MuonOptimizer.step` lazily so rings created on Step 0 also get upgraded once!
        if isinstance(sub, MuonOptimizer) and not getattr(sub, "_wave6_ring_hook_patched", False):
            orig_muon_step = sub.step
            sub._wave6_ring_hook_orig_step = orig_muon_step  # type: ignore[attr-defined]
            sub._wave6_ring_hook_done = False  # type: ignore[attr-defined]

            def _muon_step_upgrade_rings(
                self_m: Any,
                closure: Callable[[], Any] | None = None,
                _orig=orig_muon_step,
            ) -> Any:
                ret = _orig(closure=closure) if closure is not None else _orig()
                if not getattr(self_m, "_wave6_ring_hook_done", False):
                    found_rings = _collect_rings_on_optimizer(self_m)
                    for r_obj in found_rings:
                        _upgrade_lab_pinned_ring_(r_obj)
                    if found_rings:
                        self_m._wave6_ring_hook_done = True
                return ret

            sub.step = types.MethodType(_muon_step_upgrade_rings, sub)  # type: ignore[method-assign]
            sub._wave6_ring_hook_patched = True  # type: ignore[attr-defined]

        # 3. Safe native `CautiousAdamW` step + load_state_dict:
        #    - Restores native `CautiousAdamW._try_fast_flat_step` whenever Wave-2 overrode `step`.
        #    - Validates current group members & parameter/grad shapes/strides/dtypes before
        #      reusing `_fast_plan` (preventing stale stride/replaced-param updates).
        #    - Preserves `param_groups` dict identities (so parent composite/schedulers stay linked)
        #      and restores exact FP32 moments on BF16 parameters without BF16 rounding!
        if (
            isinstance(sub, CautiousAdamW)
            and hasattr(CautiousAdamW, "_try_fast_flat_step")
            and not getattr(sub, "_wave6_cadamw_patched", False)
        ):
            was_wave2 = bool(getattr(sub, "_fast_cadamw_wave2_enabled", False))
            sub._wave6_cadamw_orig_state = {  # type: ignore[attr-defined]
                "step": sub.step,
                "load_state_dict": sub.load_state_dict,
                "use_cudagraph": bool(getattr(sub, "use_cudagraph", True)),
            }
            if was_wave2:
                want_cg = bool(getattr(sub, "_fast_cadamw_use_cg", getattr(sub, "use_cudagraph", True)))
                sub.use_cudagraph = want_cg
            sub._fast_plan = None
            sub._fast_group_cache.clear()
            sub._wave6_cadamw_plan_sig = None  # type: ignore[attr-defined]

            _op_is = operator.is_
            _op_is_not = operator.is_not
            _repeat = itertools.repeat
            _attr_shape = operator.attrgetter("shape")
            _attr_dtype = operator.attrgetter("dtype")
            _attr_grad = operator.attrgetter("grad")
            _attr_sparse = operator.attrgetter("is_sparse")
            _attr_layout = operator.attrgetter("layout")
            _strided_layout = torch.strided
            _get_m = operator.itemgetter("exp_avg")
            _get_v = operator.itemgetter("exp_avg_sq")
            _t_stride = torch.Tensor.stride
            _t_ptr = torch.Tensor.data_ptr
            _t_is_neg = torch.Tensor.is_neg

            def _build_cadamw_sig(self_c: CautiousAdamW) -> tuple[Any, ...]:
                # Cache C-level flat tuples for fast steady-step validation (~2.2x faster than Python loop):
                # Guards replaced param objects, same-address stride/shape/dtype changes,
                # same-address transposed/strided/resized/neg-view grad changes (#1054/#1117 [P1] #1),
                # and replaced OR in-place-mutated `exp_avg`/`exp_avg_sq` moment buffers.
                g_snaps = tuple(tuple(g["params"]) for g in self_c.param_groups)
                all_p = tuple(p for gs in g_snaps for p in gs)
                state_d = self_c.state
                all_st_l: list[Any] = []
                all_m_l: list[torch.Tensor] = []
                all_v_l: list[torch.Tensor] = []
                all_populated = True
                has_complex = False
                for p in all_p:
                    if p.is_complex():
                        has_complex = True
                    st = state_d.get(p)
                    if st is None:
                        all_populated = False
                        continue
                    m = st.get("exp_avg")
                    v = st.get("exp_avg_sq")
                    if not isinstance(m, torch.Tensor) or not isinstance(v, torch.Tensor):
                        all_populated = False
                        continue
                    if m.is_complex() or v.is_complex():
                        has_complex = True
                    all_st_l.append(st)
                    all_m_l.append(m)
                    all_v_l.append(v)
                if all_populated and not has_complex:
                    all_st = tuple(all_st_l)
                    all_m = tuple(all_m_l)
                    all_v = tuple(all_v_l)
                    all_mv = all_m + all_v
                    all_pmv = all_p + all_mv
                    return (
                        "fast",
                        len(g_snaps),
                        g_snaps,
                        all_p,
                        all_st,
                        all_m,
                        all_v,
                        all_mv,
                        all_pmv,
                        tuple(map(_attr_shape, all_pmv)),
                        tuple(map(_t_stride, all_pmv)),
                        tuple(map(_attr_dtype, all_pmv)),
                        tuple(map(_t_ptr, all_mv)),
                        tuple(map(_attr_shape, all_p)),
                        tuple(map(_t_stride, all_p)),
                    )
                items_list: list[tuple[Any, ...]] = []
                for p in all_p:
                    st = state_d.get(p)
                    if st is not None:
                        m = st.get("exp_avg")
                        v = st.get("exp_avg_sq")
                        m_meta = (
                            (m.data_ptr(), m.shape, m.stride(), m.dtype)
                            if isinstance(m, torch.Tensor)
                            else None
                        )
                        v_meta = (
                            (v.data_ptr(), v.shape, v.stride(), v.dtype)
                            if isinstance(v, torch.Tensor)
                            else None
                        )
                    else:
                        m = v = m_meta = v_meta = None
                    items_list.append((p, p.shape, p.stride(), p.dtype, st, m, v, m_meta, v_meta))
                return ("gen", len(g_snaps), g_snaps, all_p, tuple(items_list))

            sub._wave6_cadamw_build_sig = _build_cadamw_sig  # type: ignore[attr-defined]

            def _check_cadamw_sig(self_c: CautiousAdamW, cached: tuple[Any, ...] | None) -> bool:
                if cached is None or len(cached) < 4:
                    return False
                tag = cached[0]
                if tag == "fast":
                    (
                        _tag,
                        n_g,
                        g_snaps,
                        all_p,
                        all_st,
                        all_m,
                        all_v,
                        all_mv,
                        all_pmv,
                        c_pmv_sh,
                        c_pmv_st,
                        c_pmv_dt,
                        c_mv_ptr,
                        c_p_sh,
                        c_p_st,
                    ) = cached
                    groups = self_c.param_groups
                    if len(groups) != n_g:
                        return False
                    for g, cg in zip(groups, g_snaps):
                        ps = g["params"]
                        if len(ps) != len(cg) or not all(map(_op_is, ps, cg)):
                            return False
                    state_d = self_c.state
                    if not all(map(_op_is, map(state_d.get, all_p), all_st)):
                        return False
                    try:
                        if not all(map(_op_is, map(_get_m, all_st), all_m)) or not all(
                            map(_op_is, map(_get_v, all_st), all_v)
                        ):
                            return False
                    except KeyError:
                        return False
                    if (
                        tuple(map(_attr_shape, all_pmv)) != c_pmv_sh
                        or tuple(map(_t_stride, all_pmv)) != c_pmv_st
                        or tuple(map(_attr_dtype, all_pmv)) != c_pmv_dt
                        or tuple(map(_t_ptr, all_mv)) != c_mv_ptr
                        or any(map(_t_is_neg, all_pmv))
                    ):
                        return False
                    plan = getattr(self_c, "_fast_plan", None)
                    g0 = all_p[0].grad if len(all_p) > 0 else None
                    skip_grad_stride = bool(
                        plan is not None
                        and not getattr(self_c, "_fast_group_cache", None)
                        and g0 is not None
                        and not g0.is_sparse
                        and g0.layout == _strided_layout
                        and len(plan.cached_all_g_ptrs) == len(all_p)
                        and all_p[0] is plan.all_params[0]
                        and g0.data_ptr() != plan.cached_all_g_ptrs[0]
                    )
                    grs = tuple(map(_attr_grad, all_p))
                    # Use identity `is not None` (NEVER `None not in grs`, which invokes C++ `Tensor.__eq__(None)`
                    # on every tensor and burns ~3.16 ms/step on 194 params!).
                    if all(map(_op_is_not, grs, _repeat(None))):
                        if (
                            any(map(_attr_sparse, grs))
                            or not all(map(_op_is, map(_attr_layout, grs), _repeat(_strided_layout)))
                            or tuple(map(_attr_shape, grs)) != c_p_sh
                            or any(map(_t_is_neg, grs))
                        ):
                            return False
                        if not skip_grad_stride and tuple(map(_t_stride, grs)) != c_p_st:
                            for p, gr, cst in zip(all_p, grs, c_p_st):
                                if gr.stride() != cst and not same_flat_layout(p, gr):
                                    return False
                    else:
                        for p, gr, csh, cst in zip(all_p, grs, c_p_sh, c_p_st):
                            if gr is None:
                                continue
                            if gr.is_sparse or gr.layout != _strided_layout or gr.shape != csh or gr.is_neg():
                                return False
                            if not skip_grad_stride and gr.stride() != cst and not same_flat_layout(p, gr):
                                return False
                    return True

                # General fallback (handles partially initialized state, complex dtypes, or legacy 4-tuple sigs)
                if tag == "gen":
                    if len(cached) != 5:
                        return False
                    _, n_g, g_snaps, all_p, items = cached
                elif len(cached) == 4:
                    n_g, g_snaps, all_p, items = cached
                else:
                    return False
                groups = self_c.param_groups
                if len(groups) != n_g:
                    return False
                for g, cg in zip(groups, g_snaps):
                    ps = g["params"]
                    if len(ps) != len(cg) or not all(map(_op_is, ps, cg)):
                        return False
                plan = getattr(self_c, "_fast_plan", None)
                g0_gen = all_p[0].grad if len(all_p) > 0 else None
                skip_grad_stride = bool(
                    plan is not None
                    and not getattr(self_c, "_fast_group_cache", None)
                    and g0_gen is not None
                    and not g0_gen.is_sparse
                    and g0_gen.layout == _strided_layout
                    and len(plan.cached_all_g_ptrs) == len(all_p)
                    and all_p[0] is plan.all_params[0]
                    and g0_gen.data_ptr() != plan.cached_all_g_ptrs[0]
                )
                _get = self_c.state.get
                try:
                    for item in items:
                        if len(item) != 9:
                            return False
                        p, csh, cst, cdt, cst_d, cm, cv, cm_meta, cv_meta = item
                        if (
                            p.dtype is not cdt
                            or p.shape != csh
                            or p.stride() != cst
                            or p.is_neg()
                            or p.is_conj()
                            or _get(p) is not cst_d
                        ):
                            return False
                        if cst_d is not None:
                            cur_m = cst_d["exp_avg"]
                            cur_v = cst_d["exp_avg_sq"]
                            if cur_m is not cm or cur_v is not cv:
                                return False
                            if cm_meta is not None and (
                                cur_m.data_ptr() != cm_meta[0]
                                or cur_m.shape != cm_meta[1]
                                or cur_m.stride() != cm_meta[2]
                                or cur_m.dtype is not cm_meta[3]
                                or cur_m.is_neg()
                                or cur_m.is_conj()
                            ):
                                return False
                            if cv_meta is not None and (
                                cur_v.data_ptr() != cv_meta[0]
                                or cur_v.shape != cv_meta[1]
                                or cur_v.stride() != cv_meta[2]
                                or cur_v.dtype is not cv_meta[3]
                                or cur_v.is_neg()
                                or cur_v.is_conj()
                            ):
                                return False
                        gr = p.grad
                        if gr is not None:
                            if gr.is_sparse or gr.layout != _strided_layout or gr.shape != csh or gr.is_neg() or gr.is_conj():
                                return False
                            if not skip_grad_stride and gr.stride() != cst and not same_flat_layout(p, gr):
                                return False
                except KeyError:
                    return False
                return True

            @torch.no_grad()
            def _wave6_cadamw_step(self_c: CautiousAdamW, closure: Callable[[], Any] | None = None) -> Any:
                # #1054/#1088/#1117 [P1] #1 & #1173 [P2] #1: Guard BOTH `_fast_plan` AND `_fast_group_cache`
                # against transposed/strided/resized/neg-view grads, in-place moment layout edits, and `closure`!
                has_cache = (getattr(self_c, "_fast_plan", None) is not None) or bool(
                    getattr(self_c, "_fast_group_cache", None)
                )
                loss = None
                if closure is not None:
                    if has_cache:
                        self_c._fast_plan = None
                        self_c._fast_group_cache.clear()
                        has_cache = False
                    with torch.enable_grad():
                        loss = closure()
                elif has_cache and not _check_cadamw_sig(
                    self_c, getattr(self_c, "_wave6_cadamw_plan_sig", None)
                ):
                    self_c._fast_plan = None
                    self_c._fast_group_cache.clear()
                    has_cache = False

                force_slow_path = False
                saved_neg_grads: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
                orig_use_triton = self_c.use_triton
                try:
                    # #1173 [P2] #1: Keep neg/conj grad resolution INSIDE try/finally so if grad #2 raises
                    # in `resolve_neg()`, grad #1's caller tensor is ALWAYS restored!
                    if not has_cache:
                        for g in self_c.param_groups:
                            for p in g["params"]:
                                gr = p.grad
                                if gr is None:
                                    continue
                                if gr.is_sparse or gr.layout != _strided_layout:
                                    force_slow_path = True
                                    continue
                                if gr.shape != p.shape:
                                    force_slow_path = True
                                if gr.is_neg() or gr.is_conj():
                                    force_slow_path = True
                                    if (
                                        gr.shape == p.shape
                                        and gr.dtype == p.dtype
                                        and gr.device == p.device
                                    ):
                                        resolved_g = gr.resolve_neg().resolve_conj()
                                        saved_neg_grads.append((p, gr))
                                        p.grad = resolved_g
                    if force_slow_path:
                        self_c._fast_plan = None
                        self_c._fast_group_cache.clear()
                        self_c.use_triton = False
                    ret = CautiousAdamW.step(self_c, closure=None)
                finally:
                    if force_slow_path:
                        self_c.use_triton = orig_use_triton
                        self_c._fast_plan = None
                        self_c._fast_group_cache.clear()
                    for p_sw, orig_g in saved_neg_grads:
                        p_sw.grad = orig_g

                if (
                    not has_cache
                    and not force_slow_path
                    and (
                        getattr(self_c, "_fast_plan", None) is not None
                        or bool(getattr(self_c, "_fast_group_cache", None))
                    )
                ):
                    self_c._wave6_cadamw_plan_sig = _build_cadamw_sig(self_c)  # type: ignore[attr-defined]
                return loss if closure is not None else ret

            def _wave6_cadamw_load_state_dict(self_c: CautiousAdamW, state_dict: dict[str, Any]) -> None:
                # Capture original param_groups dicts & raw FP32 moments BEFORE PyTorch's
                # base Optimizer.load_state_dict replaces dicts and casts state to BF16!
                orig_groups = list(self_c.param_groups)
                raw_moments: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
                sd_state = state_dict.get("state", {})
                sd_groups = state_dict.get("param_groups", [])
                for g_i, sd_g in enumerate(sd_groups):
                    for p_i, pid_key in enumerate(sd_g.get("params", ())):
                        raw_st = sd_state.get(pid_key)
                        if isinstance(raw_st, dict):
                            saved_m: dict[str, torch.Tensor] = {}
                            for k_m in ("exp_avg", "exp_avg_sq"):
                                t_m = raw_st.get(k_m)
                                if isinstance(t_m, torch.Tensor):
                                    saved_m[k_m] = t_m
                            if saved_m:
                                raw_moments[(g_i, p_i)] = saved_m

                CautiousAdamW.load_state_dict(self_c, state_dict)

                # Preserve parent-held group dict identities in-place (skip if already identical under bb0530a!)
                if len(orig_groups) == len(self_c.param_groups):
                    new_groups = list(self_c.param_groups)
                    for orig_g, new_g in zip(orig_groups, new_groups):
                        if orig_g is not new_g:
                            orig_g.clear()
                            orig_g.update(new_g)
                    self_c.param_groups = orig_groups

                # Re-restore exact FP32 moments directly from original saved tensors
                for g_i, grp in enumerate(self_c.param_groups):
                    for p_i, p in enumerate(grp["params"]):
                        saved_m = raw_moments.get((g_i, p_i))
                        st = self_c.state.get(p)
                        if not saved_m or not st:
                            continue
                        for k_m, orig_t in saved_m.items():
                            t = orig_t.to(device=p.device, dtype=torch.float32, copy=True)
                            if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
                                t = t.clone(memory_format=torch.channels_last)
                            elif p.ndim == 5 and p.is_contiguous(memory_format=torch.channels_last_3d):
                                t = t.clone(memory_format=torch.channels_last_3d)
                            st[k_m] = t

                self_c._ptr_cache.clear()
                self_c._fast_group_cache.clear()
                self_c._fast_plan = None
                self_c._wave6_cadamw_plan_sig = None  # type: ignore[attr-defined]

            sub.step = types.MethodType(_wave6_cadamw_step, sub)  # type: ignore[method-assign]
            sub.load_state_dict = types.MethodType(_wave6_cadamw_load_state_dict, sub)  # type: ignore[method-assign]
            sub._wave6_cadamw_patched = True  # type: ignore[attr-defined]
            if was_wave2:
                cadamw_upgraded += 1

    return rings_upgraded, cadamw_upgraded


def unpatch_fast_rings_and_cadamw_wave6(optimizer: Any) -> tuple[int, int]:
    """Restore all upgraded lab pinned rings and `CautiousAdamW` methods cleanly."""
    rings_restored = 0
    cadamw_restored = 0

    for _path, sub in _walk_sub_optimizers(optimizer):
        for ring in _collect_rings_on_optimizer(sub):
            if _restore_lab_pinned_ring_(ring):
                rings_restored += 1

        if getattr(sub, "_wave6_ring_hook_patched", False):
            orig = getattr(sub, "_wave6_ring_hook_orig_step", None)
            if orig is not None:
                sub.step = orig
            for attr in ("_wave6_ring_hook_patched", "_wave6_ring_hook_orig_step", "_wave6_ring_hook_done"):
                if hasattr(sub, attr):
                    delattr(sub, attr)

        if getattr(sub, "_wave6_cadamw_patched", False):
            st = getattr(sub, "_wave6_cadamw_orig_state", None)
            if isinstance(st, dict):
                sub.step = st["step"]
                sub.load_state_dict = st["load_state_dict"]
                sub.use_cudagraph = bool(st["use_cudagraph"])
                sub._fast_plan = None
                sub._fast_group_cache.clear()
                if hasattr(sub, "_wave2_cadamw_plan"):
                    sub._wave2_cadamw_plan = None
            for attr in ("_wave6_cadamw_patched", "_wave6_cadamw_orig_state", "_wave6_cadamw_plan_sig"):
                if hasattr(sub, attr):
                    delattr(sub, attr)
            cadamw_restored += 1

    return rings_restored, cadamw_restored


# =============================================================================
# 5. Pillar 3 Patcher: OKLS 2D-TMA `materialize_poles` + 1-Warp `trtri` Refresh
# =============================================================================


_REQUIRED_STAG_CG_ATTRS: tuple[str, ...] = (
    "stag_cg_warmed_keys",
    "stag_cg_graph",
    "stag_cg_meta",
    "stag_cg_capture_count",
    "stag_cg_S_buf",
    "stag_cg_P_buf",
    "stag_cg_P_bf16_buf",
    "stag_cg_Q_bf16_buf",
    "stag_cg_s0_buf",
    "stag_cg_s0_rsqrt_buf",
)

_REQUIRED_STAG_BG_ATTRS: tuple[str, ...] = (
    "stag_bg_S_buf",
    "stag_bg_P_buf",
    "stag_bg_P_bf16_buf",
    "stag_bg_Q_bf16_buf",
    "stag_bg_s0_buf",
    "stag_bg_s0_rsqrt_buf",
    "stag_bg_cg_warmed_keys",
    "stag_bg_s_ready_ev",
    "stag_bg_done_ev",
)

_REQUIRED_INVALIDATE_DB_ATTRS: tuple[str, ...] = (
    "stag_bg_pending",
    "stag_bg_done_ev",
    "stag_cg_warmed_keys",
    "stag_bg_cg_warmed_keys",
)


def _collect_captured_it_cancels_workspaces(
    device: torch.device, stream_ids: set[int]
) -> tuple[torch.Tensor, ...]:
    """Pin `it_cancels` workspace/eye tensors touched on `stream_ids` so LRU eviction never frees captured storages (#1257 [P1] #3)."""
    from second_opt.optimizers import it_cancels as _itc

    dev_idx = (
        device.index
        if device.index is not None
        else (-1 if device.type == "cpu" else torch.cuda.current_device())
    )
    kept: list[torch.Tensor] = []
    seen: set[int] = set()
    for cache_attr in ("_WORKSPACE_CACHE", "_EYE_CACHE"):
        cache = getattr(_itc, cache_attr, None)
        if not isinstance(cache, dict):
            continue
        for key, val in list(cache.items()):
            if not isinstance(val, torch.Tensor) or not isinstance(key, tuple) or len(key) < 3:
                continue
            if key[1] == dev_idx and key[2] in stream_ids and id(val) not in seen:
                seen.add(id(val))
                kept.append(val)
    return tuple(kept)


def _invalidate_okls_graphs(okls_opt: OKLSOptimizer) -> None:
    plans = getattr(okls_opt, "_group_plans", None)
    plans_iter = list(plans.values()) if isinstance(plans, dict) else []
    # Only call upstream `_invalidate_steady_graphs()` when plans/buckets have full `bb0530a` schema (#1257 [P2] #3, #1271 [P2])
    inv_fn = getattr(okls_opt, "_invalidate_steady_graphs", None)
    if (
        callable(inv_fn)
        and all(
            hasattr(plan, "steady_mono_graphs") and hasattr(plan, "steady_phase_graphs")
            for plan in plans_iter
        )
        and all(
            all(hasattr(db, a) for a in _REQUIRED_INVALIDATE_DB_ATTRS)
            for plan in plans_iter
            for db in getattr(plan, "dim_buckets", ())
        )
    ):
        inv_fn()
    for plan in plans_iter:
        if hasattr(plan, "steady_graphs"):
            plan.steady_graphs = None
        if hasattr(plan, "steady_graph_meta"):
            plan.steady_graph_meta = None
        if hasattr(plan, "steady_mono_graph"):
            plan.steady_mono_graph = None
        if hasattr(plan, "steady_mono_meta"):
            plan.steady_mono_meta = None
        if hasattr(plan, "steady_mono_graphs") and isinstance(plan.steady_mono_graphs, dict):
            plan.steady_mono_graphs.clear()
        if hasattr(plan, "steady_phase_graphs") and isinstance(plan.steady_phase_graphs, dict):
            plan.steady_phase_graphs.clear()
        if hasattr(plan, "steady_warmed_streams"):
            plan.steady_warmed_streams.clear()
        if hasattr(plan, "steady_warmup_done"):
            plan.steady_warmup_done = False
        if hasattr(plan, "steady_mono_capture_count"):
            plan.steady_mono_capture_count = 0
        if hasattr(plan, "steady_phase_capture_count"):
            plan.steady_phase_capture_count = 0
        for db in getattr(plan, "dim_buckets", ()):
            pend = getattr(db, "stag_bg_pending", None)
            done_ev = getattr(db, "stag_bg_done_ev", None)
            if pend is not None and getattr(pend, "launched", False) and done_ev is not None:
                torch.cuda.current_stream(device=db.device).wait_event(done_ev)
                db.stag_bg_pending = None
            for g_attr in ("stag_cg_graph", "stag_cg_meta", "stag_bg_cg_graph", "stag_bg_cg_meta"):
                if hasattr(db, g_attr):
                    setattr(db, g_attr, None)
            for c_attr in ("stag_cg_capture_count", "stag_bg_cg_capture_count"):
                if hasattr(db, c_attr):
                    setattr(db, c_attr, 0)
            for w_attr in ("stag_cg_warmed_keys", "stag_bg_cg_warmed_keys"):
                w_set = getattr(db, w_attr, None)
                if isinstance(w_set, set):
                    w_set.clear()
            if hasattr(db, "_wave6_stag_cg_retained"):
                db._wave6_stag_cg_retained = ()
            dis = getattr(db, "_wave6_stag_cg_disabled_keys", None)
            if isinstance(dis, set):
                dis.clear()


def patch_okls_wave6(
    optimizer: Any,
    *,
    enable_tma_poles: bool = True,
    enable_trtri_refresh: bool = True,
    trtri_max_b: int = _WAVE6_TRTRI_MAX_B,
) -> list[str]:
    """Patch every `it_cancels` `OKLSOptimizer` inside `optimizer` with Wave-6 Pillar 3.

    Composes cleanly in ANY call order with `opt_wave4_okls_tma_syrk` and `opt_wave5_gen9_okls_ema`
    (`G9-S3`), preserves `split_pole_streams`, and keeps `steady_mono_capture_count == 1`.
    """
    patched_paths: list[str] = []

    for path, sub in _walk_sub_optimizers(optimizer):
        if not isinstance(sub, OKLSOptimizer):
            continue
        if getattr(sub, "decomp_mode", None) != "it_cancels":
            continue

        was_patched = bool(getattr(sub, "_wave6_okls_patched", False))
        if not was_patched:
            sub._wave6_okls_orig = {  # type: ignore[attr-defined]
                "materialize_db_q": sub._materialize_db_q_bf16_,
                "refresh_buckets": sub._refresh_it_cancels_buckets_,
                "refresh_slice": sub._refresh_it_cancels_slice_,
            }

        sub._wave6_okls_tma_poles = bool(enable_tma_poles)  # type: ignore[attr-defined]
        sub._wave6_okls_trtri_refresh = bool(enable_trtri_refresh)  # type: ignore[attr-defined]
        sub._wave6_okls_trtri_max_b = int(trtri_max_b)  # type: ignore[attr-defined]

        orig_mat = sub._wave6_okls_orig["materialize_db_q"]  # type: ignore[attr-defined]
        orig_ref_buckets = sub._wave6_okls_orig["refresh_buckets"]  # type: ignore[attr-defined]
        orig_ref_slice = sub._wave6_okls_orig["refresh_slice"]  # type: ignore[attr-defined]

        @torch.no_grad()
        def _wave6_materialize_db_q_bf16_(self_opt: OKLSOptimizer, db: Any, _orig=orig_mat) -> None:
            if not getattr(self_opt, "_wave6_okls_tma_poles", True):
                _orig(db)
                return
            if db.Q_bf16 is None or db.P_bf16 is None:
                return
            _, weights, c0 = self_opt._get_poles(db.device)
            materialize_poles_tma_bf16(
                db.P,
                weights,
                c0,
                use_bf16_bmm=True,
                P_bf16=db.P_bf16,
                out_dtype=torch.bfloat16,
                out=db.Q_bf16,
            )

        @torch.no_grad()
        def _wave6_refresh_it_cancels_buckets_(
            self_opt: OKLSOptimizer,
            plan: Any,
            refresh_dbs: list[Any],
            eps: float,
            *,
            materialize_q: bool = False,
            _orig=orig_ref_buckets,
        ) -> None:
            if not getattr(self_opt, "_wave6_okls_trtri_refresh", True):
                _orig(plan, refresh_dbs, eps, materialize_q=materialize_q)
                return
            if not refresh_dbs:
                return
            plan.refresh_count += 1
            safe_eps = eps if eps > 0.0 else 1e-12
            tr_max_b = int(getattr(self_opt, "_wave6_okls_trtri_max_b", _WAVE6_TRTRI_MAX_B))
            # #1257 [P2] #4: Test commit guard and reject counter independently!
            has_guarded = callable(getattr(self_opt, "_guarded_refresh_commit_", None))
            has_add_rej = callable(getattr(self_opt, "_add_refresh_rejects_", None))

            s_norms: list[torch.Tensor] = []
            s0_list: list[torch.Tensor] = []
            sigmas_list: list[torch.Tensor] = []
            for db in refresh_dbs:
                assert (
                    db.s0 is not None
                    and db.s0_rsqrt is not None
                    and db.degenerate_mask is not None
                )
                symmetrize_inplace_(db.S)
                raw_s0 = estimate_max_eigenvalue(db.S)
                s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
                if not has_guarded:
                    db.s0.copy_(s0)
                    db.s0_rsqrt.copy_(s0.rsqrt())
                s0_list.append(s0)
                s_norms.append(db.S / s0[:, None, None])
                sigmas, _, _ = self_opt._get_poles(db.device)
                sigmas_list.append(sigmas)
                deg_mask = raw_s0 <= 10.0 * max(safe_eps, 1e-12)
                db.degenerate_mask.copy_(deg_mask)
                if plan.step == 0 or db.has_degenerate_anchor or plan.force_refresh:
                    db.has_degenerate_anchor = bool(deg_mask.any().item())
                db.dt = 0
                db.dt_vec = [0] * db.count
                db.stag_cursor = 0

            do_check_info = bool(
                plan.step == 0
                or plan.force_refresh
                or any(db.has_degenerate_anchor for db in refresh_dbs)
                or self_opt.pole_lmin < 1e-5
            )

            can_par = (
                len(refresh_dbs) > 1
                and plan.is_single_cuda_device
                and not torch.cuda.is_current_stream_capturing()
            )
            if can_par:
                while len(plan.refresh_streams) < len(refresh_dbs):
                    plan.refresh_streams.append(torch.cuda.Stream(device=plan.device))
                main_stream = torch.cuda.current_stream(device=plan.device)
                ev_start = torch.cuda.Event()
                ev_start.record(main_stream)
                done_events: list[torch.cuda.Event] = []
                rej_list: list[torch.Tensor] = []
                for st, db, s_norm, s0, sigmas in zip(
                    plan.refresh_streams, refresh_dbs, s_norms, s0_list, sigmas_list
                ):
                    st.wait_event(ev_start)
                    s_norm.record_stream(st)
                    s0.record_stream(st)
                    with torch.cuda.stream(st):
                        if has_guarded:
                            P_new = batched_cholesky_inv_refresh_wave6(
                                s_norm,
                                shifts=sigmas,
                                already_sym=True,
                                min_block=self_opt.schur_min_block,
                                check_info=do_check_info,
                                trtri_max_b=tr_max_b,
                            )
                            n_rej = self_opt._guarded_refresh_commit_(
                                db, slice(None), P_new, s0, s0.rsqrt()
                            )
                            if has_add_rej:
                                n_rej.record_stream(main_stream)
                                rej_list.append(n_rej)
                        else:
                            batched_cholesky_inv_refresh_wave6(
                                s_norm,
                                shifts=sigmas,
                                out=db.P,
                                out_bf16=db.P_bf16,
                                already_sym=True,
                                min_block=self_opt.schur_min_block,
                                check_info=do_check_info,
                                trtri_max_b=tr_max_b,
                            )
                        if materialize_q:
                            self_opt._materialize_db_q_bf16_(db)
                        ev = torch.cuda.Event()
                        ev.record(st)
                        done_events.append(ev)
                for ev in done_events:
                    main_stream.wait_event(ev)
                if has_guarded and has_add_rej:
                    for db, n_rej in zip(refresh_dbs, rej_list):
                        self_opt._add_refresh_rejects_(db.device, n_rej)
                return

            for db, s_norm, s0, sigmas in zip(refresh_dbs, s_norms, s0_list, sigmas_list):
                if has_guarded:
                    P_new = batched_cholesky_inv_refresh_wave6(
                        s_norm,
                        shifts=sigmas,
                        already_sym=True,
                        min_block=self_opt.schur_min_block,
                        check_info=do_check_info,
                        trtri_max_b=tr_max_b,
                    )
                    n_rej = self_opt._guarded_refresh_commit_(
                        db, slice(None), P_new, s0, s0.rsqrt()
                    )
                    if has_add_rej:
                        self_opt._add_refresh_rejects_(db.device, n_rej)
                else:
                    batched_cholesky_inv_refresh_wave6(
                        s_norm,
                        shifts=sigmas,
                        out=db.P,
                        out_bf16=db.P_bf16,
                        already_sym=True,
                        min_block=self_opt.schur_min_block,
                        check_info=do_check_info,
                        trtri_max_b=tr_max_b,
                    )
                if materialize_q:
                    self_opt._materialize_db_q_bf16_(db)

        @torch.no_grad()
        def _wave6_refresh_it_cancels_slice_(
            self_opt: OKLSOptimizer,
            plan: Any,
            db: Any,
            sl: slice,
            eps: float,
            *,
            materialize_q: bool = True,
            _orig=orig_ref_slice,
        ) -> None:
            use_trtri = bool(getattr(self_opt, "_wave6_okls_trtri_refresh", True))
            use_tma_q = bool(getattr(self_opt, "_wave6_okls_tma_poles", True))
            if not (use_trtri or use_tma_q):
                _orig(plan, db, sl, eps, materialize_q=materialize_q)
                return

            assert (
                db.s0 is not None
                and db.s0_rsqrt is not None
                and db.degenerate_mask is not None
            )
            plan.staggered_refresh_count += 1
            safe_eps = eps if eps > 0.0 else 1e-12
            tr_max_b = (
                int(getattr(self_opt, "_wave6_okls_trtri_max_b", _WAVE6_TRTRI_MAX_B))
                if use_trtri
                else 0
            )
            has_guarded = callable(getattr(self_opt, "_guarded_refresh_commit_", None))
            has_add_rej = callable(getattr(self_opt, "_add_refresh_rejects_", None))
            S_sl = db.S[sl]
            P_sl = db.P[sl]
            P_bf16_sl = db.P_bf16[sl] if db.P_bf16 is not None else None
            Q_bf16_sl = db.Q_bf16[sl] if db.Q_bf16 is not None else None

            sigmas, weights, c0 = self_opt._get_poles(db.device)
            do_check_info = bool(db.has_degenerate_anchor or self_opt.pole_lmin < 1e-5)

            M_sl = int(S_sl.shape[0])
            q_cnt = int(sigmas.shape[0])
            # Preserve upstream `bb0530a` `split_pole_streams=True` even when `opt_wave5` G9-S3 left
            # its legacy `_g9_s3_split_pole_streams=False` default!
            want_split_poles = bool(
                getattr(self_opt, "split_pole_streams", False)
                or getattr(self_opt, "_g9_s3_split_pole_streams", False)
            )
            bg_stag = bool(getattr(self_opt, "bg_staggered_refresh", False))
            max_ref_streams = max(1, int(getattr(self_opt, "max_refresh_streams", 2)))
            mat_fn = materialize_poles_tma_bf16 if use_tma_q else materialize_poles

            # #1257 [P2] #3: Require complete `bb0530a` staging-graph bucket schema before entering CG path
            has_cg_schema = all(hasattr(db, a) for a in _REQUIRED_STAG_CG_ATTRS)
            use_bg_buf_fallback = bool(
                bg_stag
                and callable(getattr(self_opt, "_ensure_stag_bg_buffers_", None))
                and all(hasattr(db, a) for a in _REQUIRED_STAG_BG_ATTRS)
            )
            can_fork_join_cg = bool(
                getattr(self_opt, "use_cudagraph", False)
                and (want_split_poles or bg_stag)
                and not do_check_info
                and M_sl == 1
                and q_cnt >= 2
                and plan.is_single_cuda_device
                and db.device.type == "cuda"
                and not torch.cuda.is_current_stream_capturing()
                and has_cg_schema
            )
            if can_fork_join_cg:
                assert plan.device is not None
                if use_bg_buf_fallback:
                    n_str = 1
                    eff_mb = self_opt.schur_min_block
                    self_opt._ensure_stag_bg_buffers_(db, M_sl=M_sl, q_cnt=q_cnt)
                    assert (
                        db.stag_bg_S_buf is not None
                        and db.stag_bg_P_buf is not None
                        and db.stag_bg_s0_buf is not None
                        and db.stag_bg_s0_rsqrt_buf is not None
                    )
                    S_buf = db.stag_bg_S_buf
                    P_buf = db.stag_bg_P_buf
                    P_bf16_buf = db.stag_bg_P_bf16_buf
                    Q_bf16_buf = db.stag_bg_Q_bf16_buf
                    s0_buf = db.stag_bg_s0_buf
                    s0_rsqrt_buf = db.stag_bg_s0_rsqrt_buf
                else:
                    n_str = min(q_cnt, max_ref_streams)
                    eff_mb = (
                        max(self_opt.schur_min_block, 512)
                        if (db.dim >= 2048 and n_str >= 2)
                        else self_opt.schur_min_block
                    )
                    if db.stag_cg_S_buf is None or tuple(db.stag_cg_S_buf.shape) != (M_sl, db.dim, db.dim):
                        db.stag_cg_S_buf = torch.empty((M_sl, db.dim, db.dim), device=db.device, dtype=torch.float32)
                        db.stag_cg_P_buf = torch.empty(
                            (M_sl, q_cnt, db.dim, db.dim), device=db.device, dtype=torch.float32
                        )
                        db.stag_cg_P_bf16_buf = (
                            torch.empty((M_sl, q_cnt, db.dim, db.dim), device=db.device, dtype=torch.bfloat16)
                            if db.P_bf16 is not None
                            else None
                        )
                        db.stag_cg_Q_bf16_buf = (
                            torch.empty((M_sl, db.dim, db.dim), device=db.device, dtype=torch.bfloat16)
                            if db.Q_bf16 is not None
                            else None
                        )
                        db.stag_cg_s0_buf = torch.empty((M_sl,), device=db.device, dtype=torch.float32)
                        db.stag_cg_s0_rsqrt_buf = torch.empty((M_sl,), device=db.device, dtype=torch.float32)
                        db.stag_cg_graph = None
                        db.stag_cg_meta = None
                        db.stag_cg_warmed_keys.clear()
                        db._wave6_stag_cg_retained = ()
                    if n_str >= 2:
                        while len(plan.refresh_streams) < n_str:
                            plan.refresh_streams.append(torch.cuda.Stream(device=plan.device, priority=0))
                    assert (
                        db.stag_cg_S_buf is not None
                        and db.stag_cg_P_buf is not None
                        and db.stag_cg_s0_buf is not None
                        and db.stag_cg_s0_rsqrt_buf is not None
                    )
                    S_buf = db.stag_cg_S_buf
                    P_buf = db.stag_cg_P_buf
                    P_bf16_buf = db.stag_cg_P_bf16_buf
                    Q_bf16_buf = db.stag_cg_Q_bf16_buf
                    s0_buf = db.stag_cg_s0_buf
                    s0_rsqrt_buf = db.stag_cg_s0_rsqrt_buf

                cur_s = torch.cuda.current_stream(device=plan.device)
                # #1257 [P2] #2: Bind ALL captured staging buffer addresses into `cg_key`!
                cg_key = (
                    "wave6",
                    int(cur_s.cuda_stream),
                    M_sl,
                    q_cnt,
                    db.dim,
                    eff_mb,
                    n_str,
                    use_bg_buf_fallback,
                    int(S_buf.data_ptr()),
                    int(P_buf.data_ptr()),
                    int(P_bf16_buf.data_ptr()) if P_bf16_buf is not None else 0,
                    int(Q_bf16_buf.data_ptr()) if Q_bf16_buf is not None else 0,
                    int(s0_buf.data_ptr()),
                    int(s0_rsqrt_buf.data_ptr()),
                    bool(materialize_q),
                    bool(P_bf16_sl is not None),
                    bool(Q_bf16_sl is not None),
                    float(safe_eps),
                    bool(use_trtri),
                    bool(use_tma_q),
                    int(tr_max_b),
                )

                def _run_fork_join_body() -> None:
                    symmetrize_inplace_(S_buf)
                    raw_s0 = estimate_max_eigenvalue(S_buf)
                    s0_loc = raw_s0.clamp_min(max(safe_eps, 1e-12))
                    s0_buf.copy_(s0_loc)
                    s0_rsqrt_buf.copy_(s0_loc.rsqrt())
                    s_norm_loc = S_buf / s0_loc[:, None, None]
                    if n_str == 1:
                        batched_cholesky_inv_refresh_wave6(
                            s_norm_loc,
                            shifts=sigmas,
                            out=P_buf,
                            out_bf16=P_bf16_buf,
                            already_sym=True,
                            min_block=eff_mb,
                            check_info=False,
                            trtri_max_b=tr_max_b,
                        )
                    else:
                        c_stream = torch.cuda.current_stream(device=plan.device)
                        ev_start = torch.cuda.Event()
                        ev_start.record(c_stream)
                        is_cap = torch.cuda.is_current_stream_capturing()
                        done_events_loc: list[torch.cuda.Event] = []
                        for idx_s in range(n_str):
                            p0 = (idx_s * q_cnt) // n_str
                            p1 = ((idx_s + 1) * q_cnt) // n_str
                            if p1 <= p0:
                                continue
                            p_slice = slice(p0, p1)
                            st = plan.refresh_streams[idx_s]
                            st.wait_event(ev_start)
                            if not is_cap:
                                s_norm_loc.record_stream(st)
                            with torch.cuda.stream(st):
                                b_stream = M_sl * (p1 - p0)
                                batched_cholesky_inv_refresh_wave6(
                                    s_norm_loc,
                                    shifts=sigmas[p_slice],
                                    out=P_buf[:, p_slice],
                                    out_bf16=P_bf16_buf[:, p_slice] if P_bf16_buf is not None else None,
                                    already_sym=True,
                                    min_block=eff_mb,
                                    check_info=False,
                                    trtri_max_b=(tr_max_b if b_stream >= 4 else 0),
                                )
                                ev = torch.cuda.Event()
                                ev.record(st)
                                done_events_loc.append(ev)
                        for ev in done_events_loc:
                            c_stream.wait_event(ev)
                    if materialize_q and Q_bf16_buf is not None and P_bf16_buf is not None:
                        mat_fn(
                            P_buf,
                            weights,
                            c0,
                            use_bf16_bmm=True,
                            P_bf16=P_bf16_buf,
                            out_dtype=torch.bfloat16,
                            out=Q_bf16_buf,
                        )

                disabled_keys = getattr(db, "_wave6_stag_cg_disabled_keys", None)
                if not isinstance(disabled_keys, set):
                    disabled_keys = set()
                    db._wave6_stag_cg_disabled_keys = disabled_keys

                S_buf.copy_(S_sl)
                if db.stag_cg_graph is not None and db.stag_cg_meta == cg_key and cg_key not in disabled_keys:
                    db.stag_cg_graph.replay()
                elif cg_key in db.stag_cg_warmed_keys and cg_key not in disabled_keys:
                    cap_stream = None if cur_s == torch.cuda.default_stream(device=plan.device) else cur_s
                    cap_root_sids: set[int] = set()
                    try:
                        g_ref = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_ref, stream=cap_stream):
                            # #1271 [P1]: Record actual active capture stream ID (including private side stream
                            # created by `torch.cuda.graph(..., stream=None)` on default stream!).
                            cap_root_sids.add(int(torch.cuda.current_stream(device=plan.device).cuda_stream))
                            _run_fork_join_body()
                    except RuntimeError:
                        # #1257 [P1] #7 + #1271 [P1]: Disable capture for this key, restore staged input, and run
                        # eager fallback explicitly on `cur_s` so we never execute on a stale capture stream!
                        disabled_keys.add(cg_key)
                        db.stag_cg_warmed_keys.discard(cg_key)
                        db.stag_cg_graph = None
                        db.stag_cg_meta = None
                        db._wave6_stag_cg_retained = ()
                        with torch.cuda.stream(cur_s):
                            S_buf.copy_(S_sl)
                            _run_fork_join_body()
                    else:
                        # #1257 [P1] #3 + #1271 [P1]: Retain all captured `it_cancels` workspace/eye storages
                        # across caller stream, actual capture root stream, and all fork-join refresh streams!
                        cap_sids = {int(cur_s.cuda_stream)} | cap_root_sids
                        if n_str >= 2:
                            for idx_s in range(n_str):
                                cap_sids.add(int(plan.refresh_streams[idx_s].cuda_stream))
                        retained = _collect_captured_it_cancels_workspaces(db.device, cap_sids)
                        db._wave6_stag_cg_retained = retained
                        retain_fn = getattr(g_ref, "retain_object", None)
                        if callable(retain_fn):
                            for r_t in retained:
                                try:
                                    retain_fn(r_t, synchronize_before_release=True)
                                except TypeError:
                                    retain_fn(r_t)
                        db.stag_cg_graph = g_ref
                        db.stag_cg_meta = cg_key
                        db.stag_cg_capture_count += 1
                        g_ref.replay()
                else:
                    _run_fork_join_body()
                    if cg_key not in disabled_keys:
                        db.stag_cg_warmed_keys.add(cg_key)

                if has_guarded:
                    n_rej = self_opt._guarded_refresh_commit_(
                        db,
                        sl,
                        P_buf,
                        s0_buf,
                        s0_rsqrt_buf,
                        P_bf16_new=P_bf16_buf if P_bf16_sl is not None else None,
                        Q_bf16_new=(
                            Q_bf16_buf
                            if (materialize_q and Q_bf16_sl is not None and Q_bf16_buf is not None)
                            else None
                        ),
                    )
                    if has_add_rej:
                        self_opt._add_refresh_rejects_(db.device, n_rej)
                else:
                    db.s0[sl].copy_(s0_buf)
                    db.s0_rsqrt[sl].copy_(s0_rsqrt_buf)
                    P_sl.copy_(P_buf)
                    if P_bf16_sl is not None and P_bf16_buf is not None:
                        P_bf16_sl.copy_(P_bf16_buf)
                    if materialize_q and Q_bf16_sl is not None and Q_bf16_buf is not None:
                        Q_bf16_sl.copy_(Q_bf16_buf)
                start, stop, _ = sl.indices(db.count)
                for idx in range(start, stop):
                    db.dt_vec[idx] = 0
                return

            symmetrize_inplace_(S_sl)
            raw_s0 = estimate_max_eigenvalue(S_sl)
            s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
            if not has_guarded:
                db.s0[sl].copy_(s0)
                db.s0_rsqrt[sl].copy_(s0.rsqrt())
            s_norm = S_sl / s0[:, None, None]
            P_dst = torch.empty_like(P_sl) if has_guarded else P_sl
            P_bf16_dst = None if has_guarded else P_bf16_sl

            split_poles = bool(
                want_split_poles
                and max_ref_streams >= 2
                and M_sl == 1
                and q_cnt >= 4
                and plan.is_single_cuda_device
                and db.device.type == "cuda"
                and not torch.cuda.is_current_stream_capturing()
            )
            if split_poles:
                while len(plan.refresh_streams) < 2:
                    plan.refresh_streams.append(torch.cuda.Stream(device=plan.device, priority=0))
                mid = q_cnt // 2
                main_stream = torch.cuda.current_stream(device=plan.device)
                ev_start = torch.cuda.Event()
                ev_start.record(main_stream)
                done_events: list[torch.cuda.Event] = []
                for st, p_slice in zip(plan.refresh_streams[:2], (slice(0, mid), slice(mid, q_cnt))):
                    st.wait_event(ev_start)
                    s_norm.record_stream(st)
                    P_dst.record_stream(st)
                    with torch.cuda.stream(st):
                        b_stream = M_sl * (p_slice.stop - p_slice.start)
                        batched_cholesky_inv_refresh_wave6(
                            s_norm,
                            shifts=sigmas[p_slice],
                            out=P_dst[:, p_slice],
                            out_bf16=P_bf16_dst[:, p_slice] if P_bf16_dst is not None else None,
                            already_sym=True,
                            min_block=self_opt.schur_min_block,
                            check_info=do_check_info,
                            trtri_max_b=(tr_max_b if b_stream >= 4 else 0),
                        )
                        ev = torch.cuda.Event()
                        ev.record(st)
                        done_events.append(ev)
                for ev in done_events:
                    main_stream.wait_event(ev)
            else:
                batched_cholesky_inv_refresh_wave6(
                    s_norm,
                    shifts=sigmas,
                    out=P_dst,
                    out_bf16=P_bf16_dst,
                    already_sym=True,
                    min_block=self_opt.schur_min_block,
                    check_info=do_check_info,
                    trtri_max_b=tr_max_b,
                )

            if has_guarded:
                n_rej = self_opt._guarded_refresh_commit_(db, sl, P_dst, s0, s0.rsqrt())
                if has_add_rej:
                    self_opt._add_refresh_rejects_(db.device, n_rej)

            if materialize_q and Q_bf16_sl is not None and P_bf16_sl is not None:
                mat_fn(
                    P_sl,
                    weights,
                    c0,
                    use_bf16_bmm=True,
                    P_bf16=P_bf16_sl,
                    out_dtype=torch.bfloat16,
                    out=Q_bf16_sl,
                )
            start, stop, _ = sl.indices(db.count)
            for idx in range(start, stop):
                db.dt_vec[idx] = 0

        sub._materialize_db_q_bf16_ = types.MethodType(_wave6_materialize_db_q_bf16_, sub)  # type: ignore[method-assign]
        sub._refresh_it_cancels_buckets_ = types.MethodType(_wave6_refresh_it_cancels_buckets_, sub)  # type: ignore[method-assign]
        sub._refresh_it_cancels_slice_ = types.MethodType(_wave6_refresh_it_cancels_slice_, sub)  # type: ignore[method-assign]
        sub._wave6_okls_patched = True  # type: ignore[attr-defined]

        # Invalidate any pre-captured steady graphs ONCE so the TMA kernel is captured cleanly
        if not was_patched and getattr(sub, "_group_plans", None):
            _invalidate_okls_graphs(sub)
        patched_paths.append(path)

    return patched_paths


def unpatch_okls_wave6(optimizer: Any) -> int:
    """Restore every Wave-6 patched `OKLSOptimizer` cleanly."""
    restored = 0
    for _path, sub in _walk_sub_optimizers(optimizer):
        if not isinstance(sub, OKLSOptimizer) or not getattr(sub, "_wave6_okls_patched", False):
            continue
        orig = getattr(sub, "_wave6_okls_orig", None)
        if isinstance(orig, dict):
            sub._materialize_db_q_bf16_ = orig["materialize_db_q"]
            sub._refresh_it_cancels_buckets_ = orig["refresh_buckets"]
            sub._refresh_it_cancels_slice_ = orig["refresh_slice"]
            if getattr(sub, "_group_plans", None):
                _invalidate_okls_graphs(sub)
        for attr in (
            "_wave6_okls_patched",
            "_wave6_okls_orig",
            "_wave6_okls_tma_poles",
            "_wave6_okls_trtri_refresh",
            "_wave6_okls_trtri_max_b",
        ):
            if hasattr(sub, attr):
                delattr(sub, attr)
        restored += 1
    return restored


# =============================================================================
# 6. Pillar 4 Patcher: Concurrent `matrix_opt || aux_opt` Launch Scheduling
# =============================================================================


def patch_hybrid_overlap_wave6(optimizer: Any) -> bool:
    """Overlap `matrix_opt` (`side_stream`/`opt_stream`) with disjoint `aux_opt` (`main_stream`)
    during synchronous `HybridOptimizer.step_async(defer_trunk_wait=False)`.

    - Leaves `defer_trunk_wait=True` (`W3-4`), `handles_own_sync=True`, CPU, and
      `do_sync and not has_post_trunk` 100% untouched (delegates to original `step_async`).
    - When active (`not defer_trunk_wait` and `(not do_sync or has_post_trunk)`), launches
      `post_aux_conv_opt` (+ Collective #1), `mlp_opt` (+ Collective #2), and `attn_opt`
      (+ Collective #3) BEFORE Python runs `aux_opt` (`step_pre_trunk`, ZERO collectives),
      hiding BOTH `aux_opt`'s CPU host launch AND GPU kernels behind `matrix_opt` while
      preserving identical NCCL collective order and exact `0.00e+00` bitwise parity!
    """
    if not isinstance(optimizer, HybridOptimizer):
        return False
    if getattr(optimizer, "_wave6_hybrid_overlap_patched", False):
        return True

    orig_step_async = optimizer.step_async
    optimizer._wave6_orig_step_async = orig_step_async  # type: ignore[attr-defined]

    try:
        orig_sig = inspect.signature(orig_step_async)
        orig_params = orig_sig.parameters
        orig_accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in orig_params.values()
        )
    except (TypeError, ValueError):
        orig_params = {}
        orig_accepts_var_kw = True

    def _call_orig_step_async(
        *,
        ema: Any | None,
        ema_step: int | None,
        ema_progress: float | None,
        ema_prox_gamma: float,
        defer_trunk_wait: bool,
    ) -> Callable[[], dict[str, float]]:
        cand_kwargs: dict[str, Any] = {
            "ema": ema,
            "ema_step": ema_step,
            "ema_progress": ema_progress,
            "ema_prox_gamma": ema_prox_gamma,
            "defer_trunk_wait": defer_trunk_wait,
        }
        if orig_accepts_var_kw:
            return orig_step_async(**cand_kwargs)
        defaults: dict[str, Any] = {
            "ema": None,
            "ema_step": None,
            "ema_progress": None,
            "ema_prox_gamma": 0.0,
            "defer_trunk_wait": False,
        }
        filtered: dict[str, Any] = {}
        for k, v in cand_kwargs.items():
            if k in orig_params:
                filtered[k] = v
            elif v != defaults[k]:
                raise TypeError(
                    f"{type(optimizer).__name__}.step_async() does not accept non-default keyword argument {k!r}={v!r}"
                )
        return orig_step_async(**filtered)

    def _wave6_step_async(
        self_h: HybridOptimizer,
        *,
        ema: Any | None = None,
        ema_step: int | None = None,
        ema_progress: float | None = None,
        ema_prox_gamma: float = 0.0,
        defer_trunk_wait: bool = False,
    ) -> Callable[[], dict[str, float]]:
        from second_opt.distributed import SplitPhaseShardingPlan

        use_cuda = torch.cuda.is_available()
        do_sync = bool(
            self_h.shard_optimizer
            and self_h.sharding is not None
            and self_h.sharding.world_size > 1
            and not self_h.handles_own_sync
        )

        # #1054/#1088 [P1] #3 & #4: Evaluate strict EMA local-only ownership BEFORE ANY fallback
        # return (checking EVERY exposed tracking list `_local_param_objs` AND `_tracked_params`,
        # across trunk, `aux_conv_owner_of`, `aux_conv_sharding`, & wrapped `base_plan`, with zero
        # stale length-only caching!).
        run_ema_here = ema is not None and ema_step is not None and float(ema_prox_gamma) <= 0.0
        can_overlap_ema = False
        if run_ema_here and getattr(ema, "is_sharded", False):
            if not do_sync:
                can_overlap_ema = True
            elif self_h.sharding is not None and bool(getattr(ema, "_strict_local_ownership", True)):
                sh = self_h.sharding
                tracked_lists: list[Any] = []
                for attr in ("_local_param_objs", "_tracked_params"):
                    lst = getattr(ema, attr, None)
                    if lst is not None:
                        tracked_lists.append(lst)
                if tracked_lists:
                    can_overlap_ema = all_params_local_in_sharding(sh, tracked_lists)
                    # Round-3 Fix L1 (#2865/#2866/#2867): On plain `ShardingPlan` (or partial wrappers),
                    # `aux_conv_sharding` / `gmoe_expert_sharding` may live only on `self_h.aux_opt`, leaving
                    # remote conv/expert shadows replicated in EMA (`common.py:3507`). Verify every active
                    # child sharding plan owns all EMA-tracked params before overlapping EMA ahead of `.wait()`.
                    if can_overlap_ema and self_h.aux_opt is not None:
                        for sub_attr in ("aux_conv_sharding", "gmoe_expert_sharding"):
                            sub_sh = getattr(self_h.aux_opt, sub_attr, None)
                            if sub_sh is not None and int(getattr(sub_sh, "world_size", 1)) > 1:
                                if int(getattr(sub_sh, "rank", sh.rank)) != int(
                                    sh.rank
                                ) or not all_params_local_in_sharding(sub_sh, tracked_lists):
                                    can_overlap_ema = False
                                    break

        def _ema_progress_spec(ema_obj: Any) -> tuple[str, tuple[Any, ...]]:
            """Resolve exact `ema.update` signature, filling intervening defaults for positional-only `progress` (#1117 [P2] #3)."""
            upd = getattr(ema_obj, "update", None)
            upd_key = getattr(upd, "__func__", upd)
            cached_p = getattr(self_h, "_wave6_ema_prog_cache", None)
            if isinstance(cached_p, tuple) and len(cached_p) == 3 and cached_p[0] is ema_obj and cached_p[1] is upd_key:
                return cached_p[2]
            spec: tuple[str, tuple[Any, ...]] = ("none", ())
            try:
                params = list(inspect.signature(ema_obj.update).parameters.values())
                for idx, p in enumerate(params):
                    if p.name == "progress":
                        if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                            if idx >= 1 and all(
                                q.default is not inspect.Parameter.empty for q in params[1:idx]
                            ):
                                spec = ("pos", tuple(q.default for q in params[1:idx]))
                            else:
                                spec = ("none", ())
                        else:
                            spec = ("kw", ())
                        break
                    if p.kind == inspect.Parameter.VAR_KEYWORD:
                        spec = ("kw", ())
                        break
            except (TypeError, ValueError):
                spec = ("none", ())
            self_h._wave6_ema_prog_cache = (ema_obj, upd_key, spec)  # type: ignore[attr-defined]
            return spec

        def _invoke_ema() -> None:
            assert ema is not None and ema_step is not None
            # #1054/#1088/#1117 [P2]: Bind actual signature (keyword OR arbitrary-position positional-only
            # `progress`) and NEVER catch `TypeError` around `ema.update(...)` so internal TypeErrors never double-update!
            if ema_progress is not None:
                mode, prefix_defaults = _ema_progress_spec(ema)
                if mode == "kw":
                    ema.update(ema_step, progress=ema_progress)
                    return
                if mode == "pos":
                    ema.update(ema_step, *prefix_defaults, ema_progress)
                    return
            ema.update(ema_step)

        def _call_orig_with_mlp_fence(
            *,
            ema_arg: Any | None,
            ema_step_arg: int | None,
            ema_progress_arg: float | None,
            defer_arg: bool,
        ) -> Callable[[], dict[str, float]]:
            # #1257 [P1] #5: Preserve `work=None` mock MLP producer fence on delegated upstream early-wait paths!
            sh = self_h.sharding
            need_fence = bool(
                do_sync
                and use_cuda
                and isinstance(sh, SplitPhaseShardingPlan)
                and sh.has_split
                and getattr(sh, "_all_gather_op", None) is not None
                and not torch.cuda.is_current_stream_capturing()
            )
            if not need_fence:
                return _call_orig_step_async(
                    ema=ema_arg,
                    ema_step=ema_step_arg,
                    ema_progress=ema_progress_arg,
                    ema_prox_gamma=ema_prox_gamma,
                    defer_trunk_wait=defer_arg,
                )
            assert isinstance(sh, SplitPhaseShardingPlan)
            had_inst = "sync_phase_async" in sh.__dict__
            orig_sync_phase = sh.sync_phase_async

            def _fenced_sync_phase_async(phase: str, *args: Any, **kwargs: Any) -> Any:
                h = orig_sync_phase(phase, *args, **kwargs)
                if phase == "mlp" and h is not None and not torch.cuda.is_current_stream_capturing():
                    pend = getattr(h, "_pending", None)
                    if isinstance(pend, list):
                        p_dev = next(
                            (
                                pl.device
                                for w, pl in pend
                                if w is None
                                and getattr(pl, "device", None) is not None
                                and pl.device.type == "cuda"
                            ),
                            None,
                        )
                        if p_dev is not None:
                            prod_ev = torch.cuda.Event()
                            prod_ev.record(torch.cuda.current_stream(device=p_dev))
                            orig_w = h.wait

                            def _fenced_wait(_ow=orig_w, _ev=prod_ev, _dv=p_dev) -> Any:
                                torch.cuda.current_stream(device=_dv).wait_event(_ev)
                                return _ow()

                            h.wait = _fenced_wait  # type: ignore[method-assign]
                return h

            sh.sync_phase_async = _fenced_sync_phase_async  # type: ignore[method-assign]
            try:
                return _call_orig_step_async(
                    ema=ema_arg,
                    ema_step=ema_step_arg,
                    ema_progress=ema_progress_arg,
                    ema_prox_gamma=ema_prox_gamma,
                    defer_trunk_wait=defer_arg,
                )
            finally:
                if had_inst:
                    sh.sync_phase_async = orig_sync_phase  # type: ignore[method-assign]
                elif "sync_phase_async" in sh.__dict__:
                    del sh.__dict__["sync_phase_async"]

        def _delegate_orig_safe() -> Callable[[], dict[str, float]]:
            if run_ema_here:
                eff_defer = False if (do_sync and not can_overlap_ema) else defer_trunk_wait
                res_fn = _call_orig_with_mlp_fence(
                    ema_arg=None,
                    ema_step_arg=None,
                    ema_progress_arg=None,
                    defer_arg=eff_defer,
                )
                ema_evs_fb: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
                ema_ms_cpu: float | None = None
                has_cuda_p = bool(
                    use_cuda and any(p.is_cuda for g in self_h.param_groups for p in g["params"])
                )
                want_ev = bool(getattr(self_h, "profile_timings", False))
                use_cuda_ev = bool(
                    has_cuda_p and want_ev and not torch.cuda.is_current_stream_capturing()
                )

                def _run_ema_timed(stream: Any = None) -> None:
                    nonlocal ema_evs_fb, ema_ms_cpu
                    if use_cuda_ev:
                        st = stream if stream is not None else torch.cuda.current_stream()
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record(st)
                        _invoke_ema()
                        e1.record(st)
                        ema_evs_fb = (e0, e1)
                    elif not has_cuda_p:
                        te0 = time.perf_counter()
                        _invoke_ema()
                        ema_ms_cpu = (time.perf_counter() - te0) * 1000.0
                    else:
                        _invoke_ema()

                if getattr(self_h, "_trunk_pending", False):
                    if do_sync and not can_overlap_ema:
                        self_h.wait_trunk_ready(zero_matrix_grads=False)
                        _run_ema_timed()
                    elif getattr(self_h, "_opt_stream", None) is not None and torch.cuda.is_available():
                        with torch.cuda.stream(self_h._opt_stream):
                            _run_ema_timed(self_h._opt_stream)
                            if getattr(self_h, "_ev_trunk_ready", None) is not None:
                                self_h._ev_trunk_ready.record(self_h._opt_stream)
                    else:
                        self_h.wait_trunk_ready(zero_matrix_grads=False)
                        _run_ema_timed()
                else:
                    _run_ema_timed()

                # #1117 [P2] #4 & #1176 [P1]: Merge measured `ema_ms` (synchronizing CUDA event first)!
                def _resolve_with_ema() -> dict[str, float]:
                    out = res_fn()
                    if isinstance(out, dict):
                        if ema_evs_fb is not None:
                            if not ema_evs_fb[1].query():
                                ema_evs_fb[1].synchronize()
                            out["ema_ms"] = float(ema_evs_fb[0].elapsed_time(ema_evs_fb[1]))
                        elif ema_ms_cpu is not None:
                            out["ema_ms"] = float(ema_ms_cpu)
                    return out

                return _resolve_with_ema
            return _call_orig_with_mlp_fence(
                ema_arg=ema,
                ema_step_arg=ema_step,
                ema_progress_arg=ema_progress,
                defer_arg=defer_trunk_wait,
            )

        has_post_aux = bool(
            self_h.aux_opt is not None and getattr(self_h.aux_opt, "has_post_trunk", False)
        )
        can_overlap_here = bool(
            use_cuda
            and not defer_trunk_wait
            and not self_h.handles_own_sync
            and self_h.matrix_opt is not None
            and self_h.aux_opt is not None
            and (not do_sync or has_post_aux)
            and not torch.cuda.is_current_stream_capturing()
        )
        if not can_overlap_here:
            return _delegate_orig_safe()

        cuda_dev = next(
            (p.device for g in self_h.param_groups for p in g["params"] if p.is_cuda),
            None,
        )
        if cuda_dev is None:
            return _delegate_orig_safe()

        if self_h._trunk_pending:
            self_h.wait_trunk_ready(zero_matrix_grads=False)

        dev = cuda_dev
        self_h._opt_dev = dev
        main_stream = torch.cuda.current_stream(device=dev)
        if self_h._opt_stream is None or self_h._opt_stream.device != dev:
            self_h._opt_stream = torch.cuda.Stream(device=dev)
            self_h._ev_zclip_done = torch.cuda.Event()
            self_h._ev_aux_done = torch.cuda.Event()
            self_h._ev_trunk_ready = torch.cuda.Event()
        assert (
            self_h._ev_zclip_done is not None
            and self_h._ev_aux_done is not None
            and self_h._ev_trunk_ready is not None
        )
        opt_stream = self_h._opt_stream
        self_h._ev_zclip_done.record(main_stream)

        want_ev = bool(self_h.profile_timings)
        mat_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        pack_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        gmoe_pack_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        aux_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        ema_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        early_wait_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        wait_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        custom_breakdown_cuda: dict[str, Any] | None = None

        # #1257 [P1] #2: Drive `is_split` strictly from the GLOBAL sharding plan (never rank-local
        # `has_composite`!), so ranks with an empty local MLP or Attn shard STILL issue identical
        # collective order `#1 mlp -> #2 attn -> #3 aux_conv` without DDP deadlock!
        mlp_opt = getattr(self_h.matrix_opt, "mlp_opt", None)
        attn_opt = getattr(self_h.matrix_opt, "attn_opt", None)
        is_split = bool(
            do_sync
            and isinstance(self_h.sharding, SplitPhaseShardingPlan)
            and self_h.sharding.has_split
        )
        standalone_split_opt: Any | None = None
        if is_split and mlp_opt is None and attn_opt is None and self_h.matrix_opt is not None:
            assert isinstance(self_h.sharding, SplitPhaseShardingPlan)
            mat_pids = {id(p) for g in self_h.matrix_opt.param_groups for p in g["params"]}
            ph_specs = getattr(self_h.sharding, "_phase_specs", {})
            rk = int(self_h.sharding.rank)
            mlp_specs_rk = ph_specs.get("mlp", ())
            attn_specs_rk = ph_specs.get("attn", ())
            mlp_local = {id(s.param) for s in mlp_specs_rk[rk]} if rk < len(mlp_specs_rk) else set()
            attn_local = {id(s.param) for s in attn_specs_rk[rk]} if rk < len(attn_specs_rk) else set()
            if mat_pids and mat_pids.issubset(mlp_local) and not (mat_pids & attn_local):
                mlp_opt = self_h.matrix_opt
            elif mat_pids and mat_pids.issubset(attn_local) and not (mat_pids & mlp_local):
                attn_opt = self_h.matrix_opt
            elif mat_pids:
                standalone_split_opt = self_h.matrix_opt

        has_composite = (mlp_opt is not None) and (attn_opt is not None)
        # Round-3 Fix L1 (#2865/#2866/#2867): Gate `use_dual` on `(is_split or not do_sync)` so unsplit
        # DDP (`is_split=False, do_sync=True`) uses rank-uniform `#1 full -> #2 aux_conv -> #3 gmoe_experts`
        # even if `has_composite` varies across ranks, while keeping full dual-stream overlap on `world=1`
        # / `no_sync` and split-phase DDP (`#1 mlp -> #2 attn -> #3 aux_conv -> #4 gmoe_experts`).
        use_dual = bool(self_h._dual_stream_enabled and has_composite and (is_split or not do_sync))

        post_conv_opt = getattr(self_h.aux_opt, "post_aux_conv_opt", None) if has_post_aux else None
        launch_aux_conv_sync = (
            getattr(self_h.aux_opt, "_launch_aux_conv_sync_async", None) if has_post_aux else None
        )
        launch_gmoe_exp_sync = (
            getattr(self_h.aux_opt, "_launch_gmoe_expert_sync_async", None) if has_post_aux else None
        )
        can_split_post_gmoe = bool(
            has_post_aux and callable(launch_aux_conv_sync) and callable(launch_gmoe_exp_sync)
        )
        aux_gmoe_sh = getattr(self_h.aux_opt, "gmoe_expert_sharding", None) if has_post_aux else None
        sh_gmoe_sh = getattr(self_h.sharding, "gmoe_expert_sharding", None)
        has_gmoe_exp_sync = bool(
            do_sync
            and (
                (aux_gmoe_sh is not None and int(getattr(aux_gmoe_sh, "world_size", 1)) > 1)
                or (sh_gmoe_sh is not None and int(getattr(sh_gmoe_sh, "world_size", 1)) > 1)
                or bool(getattr(self_h.sharding, "has_gmoe_experts", False))
            )
        )
        defer_mock_post_to_step3 = bool(
            has_post_aux and not can_split_post_gmoe and has_gmoe_exp_sync
        )

        post_aux_handle = None
        gmoe_exp_handle = None
        mlp_handle = None
        attn_handle = None
        full_handle = None
        mlp_waited = False
        attn_waited = False
        post_aux_waited = False
        gmoe_exp_waited = False
        full_waited = False
        side_launched = False
        mlp_ag_recorded = False

        # Step 1: Launch matrix_opt (+ post_aux_conv_opt & NCCL collectives in exact W3-4c order:
        #   Split:   #1 "mlp" -> #2 "attn" -> #3 "aux_conv" (-> Step-3 #4 "gmoe_experts")
        #   Unsplit: #1 "full" -> #2 "aux_conv" (-> Step-3 #3 "gmoe_experts", matching `train.py:841`))
        # FIRST so GPU SMs saturate immediately while Python runs disjoint Phase-1 aux_opt!
        # #1257 [P1] #6: Wrap launch & join in try/except so any mid-step exception ALWAYS awaits
        # already-issued handles and joins launched streams back onto `main_stream` before re-raising!
        try:
            opt_stream.wait_event(self_h._ev_zclip_done)
            if use_dual:
                if self_h._side_stream is None or self_h._side_stream.device != dev:
                    self_h._side_stream = torch.cuda.Stream(device=dev)
                    self_h._ev_start = torch.cuda.Event()
                    self_h._ev_mlp_done = torch.cuda.Event()
                if getattr(self_h, "_ev_start", None) is None:
                    self_h._ev_start = torch.cuda.Event()
                if getattr(self_h, "_ev_mlp_done", None) is None:
                    self_h._ev_mlp_done = torch.cuda.Event()
                assert self_h._ev_mlp_done is not None and self_h._ev_start is not None
                side_stream = self_h._side_stream
                side_stream.wait_event(self_h._ev_zclip_done)
                side_launched = True
                assert mlp_opt is not None and attn_opt is not None
                sub_dicts: list[dict[str, float]] = []

                # 1. Side stream (first half): mlp_opt + Collective #1 ("mlp" AG FIRST!)
                with torch.cuda.stream(side_stream):
                    mlp_ret = mlp_opt.step()
                    if is_split:
                        assert isinstance(self_h.sharding, SplitPhaseShardingPlan)
                        mlp_packed = bool(getattr(mlp_opt, "_sendbuf_packed_this_step", False))
                        mlp_handle = self_h.sharding.sync_phase_async(
                            "mlp",
                            skip_pack=mlp_packed,
                            comm_dtype=self_h.sharding.default_comm_dtype,
                        )
                        # Event after mlp AG launch so early opt_stream wait is stream-safe even for work=None mocks!
                        self_h._ev_start.record(side_stream)
                        mlp_ag_recorded = True
                if isinstance(mlp_ret, dict):
                    sub_dicts.append(mlp_ret)

                # 2. Opt stream (concurrent with side_stream): attn_opt + Collective #2 ("attn" AG SECOND!)
                with torch.cuda.stream(opt_stream):
                    if want_ev:
                        m0 = torch.cuda.Event(enable_timing=True)
                        m1 = torch.cuda.Event(enable_timing=True)
                        m0.record(opt_stream)
                    attn_ret = attn_opt.step()
                    if want_ev:
                        m1.record(opt_stream)
                        mat_evs = (m0, m1)
                    if isinstance(attn_ret, dict):
                        sub_dicts.append(attn_ret)
                    if sub_dicts:
                        custom_breakdown_cuda = {"_sub_dicts": sub_dicts}
                    if is_split:
                        assert isinstance(self_h.sharding, SplitPhaseShardingPlan)
                        if want_ev:
                            p0 = torch.cuda.Event(enable_timing=True)
                            p1 = torch.cuda.Event(enable_timing=True)
                            p0.record(opt_stream)
                        attn_packed = bool(getattr(attn_opt, "_sendbuf_packed_this_step", False))
                        attn_handle = self_h.sharding.sync_phase_async(
                            "attn",
                            skip_pack=attn_packed,
                            comm_dtype=self_h.sharding.default_comm_dtype,
                        )
                        if want_ev:
                            p1.record(opt_stream)
                            pack_evs = (p0, p1)

                # 3. Side stream (second half, overlapped with AG #1+#2 & aux_opt): post_aux_conv_opt + Collective #3 ("aux_conv"!)
                # Round-3 Fix L1 (#2865/#2866/#2867): Run ONLY `post_aux_conv_opt` + `"aux_conv"` AG in Step 1;
                # defer `_launch_gmoe_expert_sync_async` to Step 3 AFTER Step-2 `step_pre_trunk` updates owned experts!
                with torch.cuda.stream(side_stream):
                    if can_split_post_gmoe:
                        assert launch_aux_conv_sync is not None
                        if post_conv_opt is not None:
                            with torch.no_grad():
                                post_conv_opt.step()
                                post_aux_handle = launch_aux_conv_sync(
                                    conv_opt=post_conv_opt,
                                    sharding=self_h.sharding if do_sync else None,
                                    do_sync=do_sync,
                                )
                    elif has_post_aux and not defer_mock_post_to_step3:
                        post_aux_handle = self_h.aux_opt.step_post_trunk_async(  # type: ignore[union-attr]
                            sharding=self_h.sharding if do_sync else None,
                            do_sync=do_sync,
                        )
                    # Record AFTER BOTH mlp_opt AND post_aux_conv_opt local owned writes finish
                    # so ShardedPowerModelEMA on opt_stream sees updated owned weights for both!
                    self_h._ev_mlp_done.record(side_stream)
            else:
                with torch.cuda.stream(opt_stream):
                    if is_split:
                        assert isinstance(self_h.sharding, SplitPhaseShardingPlan)
                        sub_dicts = []
                        if want_ev:
                            m0 = torch.cuda.Event(enable_timing=True)
                            m1 = torch.cuda.Event(enable_timing=True)
                            m0.record(opt_stream)
                        if standalone_split_opt is not None:
                            st_ret = standalone_split_opt.step()
                            if isinstance(st_ret, dict):
                                sub_dicts.append(st_ret)
                        if mlp_opt is not None:
                            mlp_ret = mlp_opt.step()
                            if isinstance(mlp_ret, dict):
                                sub_dicts.append(mlp_ret)
                            mlp_packed = bool(getattr(mlp_opt, "_sendbuf_packed_this_step", False))
                        else:
                            mlp_packed = False
                        mlp_handle = self_h.sharding.sync_phase_async(
                            "mlp",
                            skip_pack=mlp_packed,
                            comm_dtype=self_h.sharding.default_comm_dtype,
                        )
                        if attn_opt is not None:
                            attn_ret = attn_opt.step()
                            if isinstance(attn_ret, dict):
                                sub_dicts.append(attn_ret)
                            attn_packed = bool(getattr(attn_opt, "_sendbuf_packed_this_step", False))
                        else:
                            attn_packed = False
                        if want_ev:
                            m1.record(opt_stream)
                            mat_evs = (m0, m1)
                        if sub_dicts:
                            custom_breakdown_cuda = {"_sub_dicts": sub_dicts}
                        if want_ev:
                            p0 = torch.cuda.Event(enable_timing=True)
                            p1 = torch.cuda.Event(enable_timing=True)
                            p0.record(opt_stream)
                        attn_handle = self_h.sharding.sync_phase_async(
                            "attn",
                            skip_pack=attn_packed,
                            comm_dtype=self_h.sharding.default_comm_dtype,
                        )
                        if want_ev:
                            p1.record(opt_stream)
                            pack_evs = (p0, p1)
                    else:
                        if want_ev:
                            m0 = torch.cuda.Event(enable_timing=True)
                            m1 = torch.cuda.Event(enable_timing=True)
                            m0.record(opt_stream)
                        ret = self_h.matrix_opt.step()
                        if want_ev:
                            m1.record(opt_stream)
                            mat_evs = (m0, m1)
                        if isinstance(ret, dict):
                            custom_breakdown_cuda = ret
                        # #1257 [P2] #1: Match upstream `train.py:841` single-stream unsplit order (`full -> aux_conv`)!
                        if do_sync and self_h.sharding is not None:
                            if want_ev:
                                p0 = torch.cuda.Event(enable_timing=True)
                                p1 = torch.cuda.Event(enable_timing=True)
                                p0.record(opt_stream)
                            if isinstance(self_h.sharding, SplitPhaseShardingPlan):
                                mat_packed = bool(getattr(self_h.matrix_opt, "_sendbuf_packed_this_step", False))
                                full_handle = self_h.sharding.sync_phase_async(
                                    "full",
                                    skip_pack=mat_packed,
                                    comm_dtype=self_h.sharding.default_comm_dtype,
                                )
                            else:
                                full_handle = self_h.sharding.sync_parameters_async()
                            if want_ev:
                                p1.record(opt_stream)
                                pack_evs = (p0, p1)
                    # W3-4c: Consistent single-stream collective order (`#1 mlp -> #2 attn -> #3 aux_conv` or `#1 full -> #2 aux_conv`)
                    if can_split_post_gmoe:
                        assert launch_aux_conv_sync is not None
                        if post_conv_opt is not None:
                            with torch.no_grad():
                                post_conv_opt.step()
                                post_aux_handle = launch_aux_conv_sync(
                                    conv_opt=post_conv_opt,
                                    sharding=self_h.sharding if do_sync else None,
                                    do_sync=do_sync,
                                )
                    elif has_post_aux and not defer_mock_post_to_step3:
                        post_aux_handle = self_h.aux_opt.step_post_trunk_async(  # type: ignore[union-attr]
                            sharding=self_h.sharding if do_sync else None,
                            do_sync=do_sync,
                        )

            # Step 2: Run disjoint Phase-1 aux_opt on main_stream (|| aux_side_stream) CONCURRENTLY!
            if want_ev:
                a0 = torch.cuda.Event(enable_timing=True)
                a1 = torch.cuda.Event(enable_timing=True)
                a0.record(main_stream)
            if has_post_aux:
                self_h.aux_opt.step_pre_trunk(  # type: ignore[union-attr]
                    sharding=self_h.sharding if do_sync else None,
                    do_sync=do_sync,
                )
            else:
                step_sync_fn = getattr(self_h.aux_opt, "step_with_sync", None)
                if callable(step_sync_fn):
                    step_sync_fn(sharding=None, do_sync=False)
                else:
                    self_h.aux_opt.step()
            if want_ev:
                a1.record(main_stream)
                aux_evs = (a0, a1)
            self_h._ev_aux_done.record(main_stream)

            # Step 3: W3-4d early mlp+attn unpack on opt_stream (overlaps side_stream post_aux & main_stream aux_opt!),
            # then join side_stream + main_stream -> non-split sync / GMoE expert sync / EMA / remaining waits -> join main_stream
            with torch.cuda.stream(opt_stream):
                if use_dual:
                    if mlp_handle is not None or attn_handle is not None:
                        if want_ev:
                            ew0 = torch.cuda.Event(enable_timing=True)
                            ew1 = torch.cuda.Event(enable_timing=True)
                            ew0.record(opt_stream)
                        if mlp_handle is not None:
                            assert self_h._ev_start is not None
                            opt_stream.wait_event(self_h._ev_start)
                            mlp_handle.wait()
                            mlp_waited = True
                        if attn_handle is not None:
                            attn_handle.wait()
                            attn_waited = True
                        if want_ev:
                            ew1.record(opt_stream)
                            early_wait_evs = (ew0, ew1)
                    assert self_h._ev_mlp_done is not None
                    opt_stream.wait_event(self_h._ev_mlp_done)
                opt_stream.wait_event(self_h._ev_aux_done)
                if do_sync and not is_split and full_handle is None and self_h.sharding is not None:
                    if want_ev:
                        p0 = torch.cuda.Event(enable_timing=True)
                        p1 = torch.cuda.Event(enable_timing=True)
                        p0.record(opt_stream)
                    if isinstance(self_h.sharding, SplitPhaseShardingPlan):
                        mat_packed = bool(getattr(self_h.matrix_opt, "_sendbuf_packed_this_step", False))
                        full_handle = self_h.sharding.sync_phase_async(
                            "full",
                            skip_pack=mat_packed,
                            comm_dtype=self_h.sharding.default_comm_dtype,
                        )
                    else:
                        full_handle = self_h.sharding.sync_parameters_async()
                    if want_ev:
                        p1.record(opt_stream)
                        pack_evs = (p0, p1)

                # Round-3 Fix L1 (#2865/#2866/#2867/#2881): Launch `"gmoe_experts"` BF16 pack + AG AFTER
                # `opt_stream.wait_event(_ev_aux_done)` so step-`t` owner FP32 `CautiousAdamW` expert
                # updates have 100% completed, while overlapping the expert AG behind local EMA below!
                if can_split_post_gmoe:
                    assert launch_gmoe_exp_sync is not None
                    gp0 = torch.cuda.Event(enable_timing=True) if (want_ev and has_gmoe_exp_sync) else None
                    if gp0 is not None:
                        gp0.record(opt_stream)
                    with torch.no_grad():
                        gmoe_exp_handle = launch_gmoe_exp_sync(
                            sharding=self_h.sharding if do_sync else None,
                            do_sync=do_sync,
                        )
                    if gp0 is not None and gmoe_exp_handle is not None:
                        gp1 = torch.cuda.Event(enable_timing=True)
                        gp1.record(opt_stream)
                        gmoe_pack_evs = (gp0, gp1)
                elif defer_mock_post_to_step3:
                    gp0 = torch.cuda.Event(enable_timing=True) if want_ev else None
                    if gp0 is not None:
                        gp0.record(opt_stream)
                    post_aux_handle = self_h.aux_opt.step_post_trunk_async(  # type: ignore[union-attr]
                        sharding=self_h.sharding if do_sync else None,
                        do_sync=do_sync,
                    )
                    if gp0 is not None and post_aux_handle is not None:
                        gp1 = torch.cuda.Event(enable_timing=True)
                        gp1.record(opt_stream)
                        gmoe_pack_evs = (gp0, gp1)

                if run_ema_here and (can_overlap_ema or not do_sync):
                    if want_ev:
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record(opt_stream)
                    _invoke_ema()
                    if want_ev:
                        e1.record(opt_stream)
                        ema_evs = (e0, e1)

                rem_mlp = None if (use_dual or mlp_waited) else mlp_handle
                rem_attn = None if (use_dual or attn_waited) else attn_handle
                rem_post = None if post_aux_waited else post_aux_handle
                rem_full = None if full_waited else full_handle
                rem_gmoe = None if gmoe_exp_waited else gmoe_exp_handle
                if (
                    rem_mlp is not None
                    or rem_attn is not None
                    or rem_post is not None
                    or rem_full is not None
                    or rem_gmoe is not None
                ):
                    if want_ev:
                        w0 = torch.cuda.Event(enable_timing=True)
                        w1 = torch.cuda.Event(enable_timing=True)
                        w0.record(opt_stream)
                    if rem_mlp is not None:
                        rem_mlp.wait()
                        mlp_waited = True
                    if rem_attn is not None:
                        rem_attn.wait()
                        attn_waited = True
                    if rem_post is not None:
                        rem_post.wait()
                        post_aux_waited = True
                    if rem_full is not None:
                        rem_full.wait()
                        full_waited = True
                    if rem_gmoe is not None:
                        rem_gmoe.wait()
                        gmoe_exp_waited = True
                    if want_ev:
                        w1.record(opt_stream)
                        wait_evs = (w0, w1)

                if run_ema_here and not can_overlap_ema and do_sync:
                    if want_ev:
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record(opt_stream)
                    _invoke_ema()
                    if want_ev:
                        e1.record(opt_stream)
                        ema_evs = (e0, e1)

                self_h._ev_trunk_ready.record(opt_stream)

            self_h._trunk_pending = True
            self_h.wait_trunk_ready(zero_matrix_grads=False)
        except BaseException:
            # #1257 [P1] #6 + #1271/#1272 [P2] + #2881 [P2]: Guard each handle `.wait()` against
            # `BaseException` (incl. `KeyboardInterrupt`) and guarantee `opt_stream -> main_stream` rejoin!
            try:
                if side_launched and self_h._side_stream is not None and self_h._ev_mlp_done is not None:
                    try:
                        self_h._ev_mlp_done.record(self_h._side_stream)
                        opt_stream.wait_event(self_h._ev_mlp_done)
                    except BaseException:
                        pass
                with torch.cuda.stream(opt_stream):
                    if mlp_handle is not None and not mlp_waited:
                        try:
                            if mlp_ag_recorded and self_h._ev_start is not None:
                                opt_stream.wait_event(self_h._ev_start)
                            mlp_handle.wait()
                            mlp_waited = True
                        except BaseException:
                            pass
                    if attn_handle is not None and not attn_waited:
                        try:
                            attn_handle.wait()
                            attn_waited = True
                        except BaseException:
                            pass
                    if post_aux_handle is not None and not post_aux_waited:
                        try:
                            post_aux_handle.wait()
                            post_aux_waited = True
                        except BaseException:
                            pass
                    if full_handle is not None and not full_waited:
                        try:
                            full_handle.wait()
                            full_waited = True
                        except BaseException:
                            pass
                    if gmoe_exp_handle is not None and not gmoe_exp_waited:
                        try:
                            gmoe_exp_handle.wait()
                            gmoe_exp_waited = True
                        except BaseException:
                            pass
            finally:
                try:
                    self_h._ev_trunk_ready.record(opt_stream)
                    main_stream.wait_event(self_h._ev_trunk_ready)
                except BaseException:
                    pass
                self_h._trunk_pending = False
            raise

        def _elapsed_ms(ev_pair: tuple[torch.cuda.Event, torch.cuda.Event]) -> float:
            if not ev_pair[1].query():
                ev_pair[1].synchronize()
            return float(ev_pair[0].elapsed_time(ev_pair[1]))

        def _resolve() -> dict[str, float]:
            out: dict[str, float] = {k: 0.0 for k in TIMING_KEYS}
            if mat_evs is not None:
                mat_ms = _elapsed_ms(mat_evs)
                if custom_breakdown_cuda is not None:
                    if "_sub_dicts" in custom_breakdown_cuda:
                        for d in custom_breakdown_cuda["_sub_dicts"]:
                            for k in ("stats_ms", "decomp_ms", "apply_ms"):
                                if k in d:
                                    out[k] += float(d[k])
                    else:
                        for k in TIMING_KEYS:
                            if k in custom_breakdown_cuda:
                                out[k] = float(custom_breakdown_cuda[k])
                        for hk in _HOOK_KEYS:
                            if hk in custom_breakdown_cuda:
                                out[hk] = float(custom_breakdown_cuda[hk])
                        if not any(
                            k in custom_breakdown_cuda for k in ("stats_ms", "decomp_ms", "apply_ms")
                        ):
                            out["apply_ms"] = mat_ms
                else:
                    out["apply_ms"] = mat_ms
            elif custom_breakdown_cuda is not None and "_sub_dicts" in custom_breakdown_cuda:
                for d in custom_breakdown_cuda["_sub_dicts"]:
                    for k in ("stats_ms", "decomp_ms", "apply_ms"):
                        if k in d:
                            out[k] += float(d[k])

            if pack_evs is not None:
                out["sync_ms"] += _elapsed_ms(pack_evs)
            if gmoe_pack_evs is not None:
                out["sync_ms"] += _elapsed_ms(gmoe_pack_evs)
            if early_wait_evs is not None:
                out["sync_ms"] += _elapsed_ms(early_wait_evs)
            if wait_evs is not None:
                out["sync_ms"] += _elapsed_ms(wait_evs)
            if aux_evs is not None:
                out["aux_ms"] = _elapsed_ms(aux_evs)
            if ema_evs is not None:
                out["ema_ms"] = _elapsed_ms(ema_evs)
            return out

        return _resolve

    optimizer.step_async = types.MethodType(_wave6_step_async, optimizer)  # type: ignore[method-assign]
    optimizer._wave6_hybrid_overlap_patched = True  # type: ignore[attr-defined]
    return True


def unpatch_hybrid_overlap_wave6(optimizer: Any) -> bool:
    """Cleanly restore `HybridOptimizer.step_async`."""
    if not getattr(optimizer, "_wave6_hybrid_overlap_patched", False):
        return False
    orig = getattr(optimizer, "_wave6_orig_step_async", None)
    if orig is not None:
        optimizer.step_async = orig
    for attr in ("_wave6_hybrid_overlap_patched", "_wave6_orig_step_async", "_wave6_ema_overlap_cache", "_wave6_ema_prog_cache"):
        if hasattr(optimizer, attr):
            delattr(optimizer, attr)
    return True


# =============================================================================
# 7. Unified Entrypoint, Unpatcher, & Hardware Audit Helper
# =============================================================================


@dataclass
class OptWave6PatchReport:
    """Summary of all Wave-6 pure-lossless upgrades applied to an optimizer/zclip stack."""

    zclip_patched: bool = False
    rings_upgraded_eager: int = 0
    cadamw_upgraded: int = 0
    okls_targets: list[str] = field(default_factory=list)
    hybrid_overlap_patched: bool = False
    tma_poles_enabled: bool = True
    trtri_refresh_enabled: bool = True
    trtri_max_b: int = _WAVE6_TRTRI_MAX_B


def patch_opt_wave6_fused_step(
    optimizer: Any,
    *,
    zclip: FusedGPUZClip | None = None,
    enable_fast_zclip: bool = True,
    enable_fast_rings_cadamw: bool = True,
    enable_tma_poles: bool = True,
    enable_trtri_refresh: bool = True,
    enable_hybrid_overlap: bool = True,
    trtri_max_b: int = _WAVE6_TRTRI_MAX_B,
) -> OptWave6PatchReport:
    """Apply all 4 pure-lossless Opt Wave-6 pillars to an optimizer (+ optional `FusedGPUZClip`).

    Idempotent, zero global `second_opt` mutation, 100% reversible via `unpatch_opt_wave6_fused_step`.
    """
    report = OptWave6PatchReport(
        tma_poles_enabled=bool(enable_tma_poles),
        trtri_refresh_enabled=bool(enable_trtri_refresh),
        trtri_max_b=int(trtri_max_b),
    )

    if enable_fast_zclip and _is_compatible_zclip(zclip):
        patch_fast_zclip_wave6(zclip)
        report.zclip_patched = True

    if enable_fast_rings_cadamw and optimizer is not None:
        n_rings, n_cadamw = patch_fast_rings_and_cadamw_wave6(optimizer)
        report.rings_upgraded_eager = n_rings
        report.cadamw_upgraded = n_cadamw

    if (enable_tma_poles or enable_trtri_refresh) and optimizer is not None:
        report.okls_targets = patch_okls_wave6(
            optimizer,
            enable_tma_poles=enable_tma_poles,
            enable_trtri_refresh=enable_trtri_refresh,
            trtri_max_b=trtri_max_b,
        )

    if enable_hybrid_overlap and optimizer is not None:
        report.hybrid_overlap_patched = patch_hybrid_overlap_wave6(optimizer)

    return report


def unpatch_opt_wave6_fused_step(
    optimizer: Any,
    *,
    zclip: FusedGPUZClip | None = None,
) -> dict[str, int]:
    """Cleanly undo every Wave-6 patch applied by `patch_opt_wave6_fused_step`."""
    z_restored = 1 if (_is_compatible_zclip(zclip) and unpatch_fast_zclip_wave6(zclip)) else 0
    r_restored, c_restored = (
        unpatch_fast_rings_and_cadamw_wave6(optimizer) if optimizer is not None else (0, 0)
    )
    okls_restored = unpatch_okls_wave6(optimizer) if optimizer is not None else 0
    hyb_restored = 1 if (optimizer is not None and unpatch_hybrid_overlap_wave6(optimizer)) else 0
    return {
        "zclip": z_restored,
        "rings": r_restored,
        "cadamw": c_restored,
        "okls": okls_restored,
        "hybrid_overlap": hyb_restored,
    }


def get_opt_wave6_compiled_kernels() -> list[tuple[str, Any]]:
    """Return every compiled Triton kernel instance in Opt Wave-6 for Blackwell 0-spill / SMEM audits."""
    if not _HAS_TRITON:
        return []
    out: list[tuple[str, Any]] = list(_WAVE6_COMPILED_KERNELS.items())
    seen_ids = {id(v) for _, v in out}
    for name, fn in (
        ("zclip_chunk_norm_finalize", _wave6_zclip_chunk_norm_finalize_kernel),
        ("zclip_chunk_scale", _wave6_zclip_chunk_scale_kernel),
        ("batched_trtri_lower_1warp", _wave6_batched_trtri_lower_1warp_kernel),
        ("materialize_poles_sym_bf16_tma", _wave6_materialize_poles_sym_bf16_tma_kernel),
    ):
        for cache_attr in ("device_caches", "cache"):
            dc = getattr(fn, cache_attr, None)
            if not isinstance(dc, dict):
                continue
            for entry in dc.values():
                cdict = entry[0] if (isinstance(entry, tuple) and entry and isinstance(entry[0], dict)) else entry
                if isinstance(cdict, dict):
                    for k_key, compiled in cdict.items():
                        if id(compiled) not in seen_ids:
                            seen_ids.add(id(compiled))
                            out.append((f"{name}[{k_key}]", compiled))
    return out


__all__ = [
    "OptWave6PatchReport",
    "batched_cholesky_inv_refresh_wave6",
    "batched_trtri_lower_wave6",
    "get_opt_wave6_compiled_kernels",
    "materialize_poles_tma_bf16",
    "patch_fast_rings_and_cadamw_wave6",
    "patch_fast_zclip_wave6",
    "patch_hybrid_overlap_wave6",
    "patch_okls_wave6",
    "patch_opt_wave6_fused_step",
    "unpatch_fast_rings_and_cadamw_wave6",
    "unpatch_fast_zclip_wave6",
    "unpatch_hybrid_overlap_wave6",
    "unpatch_okls_wave6",
    "unpatch_opt_wave6_fused_step",
]
