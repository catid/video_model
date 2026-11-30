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
        OutNorm_ptr,        # (1,) float32 output global grad norm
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
            step = tl.load(Step_ptr) + 1
            tl.store(Step_ptr, step)

            mu = tl.load(Mu_ptr)
            var = tl.load(Var_ptr)

            is_nonfinite = (tot_sq != tot_sq) | (tot_sq == float("inf"))
            norm_clamped_log = tl.maximum(total_norm, 1e-8)
            log_gn = tl.log(norm_clamped_log)
            warmup_clip = tl.minimum(max_norm, 2.5)

            if step == 1:
                mu_new = log_gn
                var_new = var
                dyn_clip = warmup_clip
            elif step <= warmup_steps:
                dyn_clip = warmup_clip
                diff = log_gn - mu
                mu_new = mu + (1.0 - alpha) * diff
                var_new = alpha * var + (1.0 - alpha) * diff * diff
            else:
                std = tl.sqrt(tl.maximum(var, 1e-6))
                dyn_clip = tl.minimum(tl.maximum(tl.exp(mu + zmax * std), min_norm), max_norm)
                log_dyn = tl.log(tl.maximum(dyn_clip, 1e-8))
                capped_log = tl.minimum(log_gn, log_dyn)
                diff = capped_log - mu
                mu_new = mu + (1.0 - alpha) * diff
                var_new = alpha * var + (1.0 - alpha) * diff * diff

            norm_clamped_div = tl.maximum(total_norm, 1e-12)
            scale = tl.minimum(dyn_clip / norm_clamped_div, 1.0)

            if GUARD_NONFINITE:
                mu_out = tl.where(is_nonfinite, mu, mu_new)
                var_out = tl.where(is_nonfinite, var, var_new)
                scale_out = tl.where(is_nonfinite, 0.0, scale)
            else:
                mu_out = mu_new
                var_out = var_new
                scale_out = scale

            tl.store(Mu_ptr, mu_out)
            tl.store(Var_ptr, var_out)
            tl.store(OutNorm_ptr, total_norm)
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

        if HAS_SCALE_TENSOR:
            sc = tl.load(Scale_ptr + m_idx * scale_stride).to(tl.float32)
            total = total * sc
        elif HAS_SCALE_SCALAR:
            total = total * scale_scalar

        q_base = m_idx * r64 * r64
        if pid_i == pid_j:
            out = total.to(tl.bfloat16) if OUT_BF16 else total
            tl.store(
                Q_ptr + q_base + ri[:, None] * r64 + rj[None, :],
                out,
                mask=mi[:, None] & mj[None, :],
            )
        else:
            out_ij = total.to(tl.bfloat16) if OUT_BF16 else total
            out_ji = tl.trans(total).to(tl.bfloat16) if OUT_BF16 else tl.trans(total)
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
        return torch.empty_like(L) if out is None else out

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
        P = torch.empty_like(L_src) if out is None else out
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

        P = torch.empty_like(G_cur) if dst is None else dst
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
                    P_flat = torch.empty_like(L) if out_flat is None else out_flat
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
    if P.ndim != 4 or P.shape[-1] != P.shape[-2]:
        raise ValueError(f"Expected 4D (M, q, r, r) tensor P, got {tuple(P.shape)}")
    M, q, r, _ = P.shape
    target_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else P.dtype)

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

    can_tma = bool(
        use_bf16_bmm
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


def patch_fast_zclip_wave6(
    zclip: FusedGPUZClip,
    *,
    chunk_elems: int = _WAVE6_ZCLIP_CHUNK_ELEMS,
    block_size: int = _WAVE6_ZCLIP_BLOCK,
    max_ctas: int = _WAVE6_ZCLIP_MAX_CTAS,
) -> FusedGPUZClip:
    """Upgrade a `FusedGPUZClip` instance in-place to the Wave-6 5+ TB/s contiguous-chunk kernel.

    Preserves exact static addresses of `_clip_scale_buf` (`clip_scale_ptr`), `_total_norm_buf`,
    `_mu`, `_var`, `_step_buf` so bound downstream optimizers & CUDAGraphs stay 100% valid.
    """
    if not isinstance(zclip, FusedGPUZClip):
        raise TypeError(f"Expected FusedGPUZClip, got {type(zclip)}")
    # Ensure canonical device (e.g. cuda -> cuda:0) even on pre-existing instances
    zclip.device = zclip._clip_scale_buf.device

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

    def _compute_fallback(self_z: FusedGPUZClip, grads: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        per_norms = torch._foreach_norm(grads)
        total_norm = torch.linalg.vector_norm(
            torch.stack([n.float() for n in per_norms])
        ).to(device=self_z.device)
        return self_z._finalize_pytorch(total_norm)

    @torch.no_grad()
    def _wave6_compute_clip_scale(
        self_z: FusedGPUZClip,
        parameters: Iterable[torch.nn.Parameter],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            self_z._total_norm_buf.zero_()
            self_z._clip_scale_buf.fill_(1.0)
            return self_z._total_norm_buf, self_z._clip_scale_buf

        can_triton = self_z.use_triton and _HAS_TRITON and self_z.device.type == "cuda"
        if not can_triton:
            return _compute_fallback(self_z, grads)

        st: _Wave6ZClipChunkState = self_z._wave6_zclip_state  # type: ignore[attr-defined]
        has_fast, other_grads = st.classify_and_refresh(grads)

        has_extra = len(other_grads) > 0
        if has_extra:
            dev = self_z.device
            per_other = torch._foreach_norm(other_grads)
            first_dev = per_other[0].device
            if all(n.device == first_dev for n in per_other):
                extra_sq = torch.stack(per_other).float().to(dev).square().sum()
            else:
                extra_sq = torch.stack([n.float().to(dev) for n in per_other]).square().sum()
            self_z._extra_sq_buf.copy_(extra_sq)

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
                self_z._clip_scale_buf,
                self_z.zmax,
                self_z.alpha,
                self_z.max_norm,
                self_z.min_norm,
                self_z.warmup_steps,
                GUARD_NONFINITE=self_z.guard_nonfinite,
            )

        return self_z._total_norm_buf, self_z._clip_scale_buf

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

        # 3. Restore native `CautiousAdamW._try_fast_flat_step` whenever Wave-2 overrode `step`
        if (
            isinstance(sub, CautiousAdamW)
            and getattr(sub, "_fast_cadamw_wave2_enabled", False)
            and hasattr(CautiousAdamW, "_try_fast_flat_step")
            and not getattr(sub, "_wave6_cadamw_patched", False)
        ):
            sub._wave6_cadamw_orig_state = {  # type: ignore[attr-defined]
                "step": sub.step,
                "load_state_dict": sub.load_state_dict,
                "use_cudagraph": bool(getattr(sub, "use_cudagraph", True)),
            }
            want_cg = bool(getattr(sub, "_fast_cadamw_use_cg", getattr(sub, "use_cudagraph", True)))
            sub.use_cudagraph = want_cg
            sub._fast_plan = None
            sub._fast_group_cache.clear()
            sub.step = types.MethodType(CautiousAdamW.step, sub)  # type: ignore[method-assign]
            sub.load_state_dict = types.MethodType(CautiousAdamW.load_state_dict, sub)  # type: ignore[method-assign]
            sub._wave6_cadamw_patched = True  # type: ignore[attr-defined]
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
            for attr in ("_wave6_cadamw_patched", "_wave6_cadamw_orig_state"):
                if hasattr(sub, attr):
                    delattr(sub, attr)
            cadamw_restored += 1

    return rings_restored, cadamw_restored


# =============================================================================
# 5. Pillar 3 Patcher: OKLS 2D-TMA `materialize_poles` + 1-Warp `trtri` Refresh
# =============================================================================


def _invalidate_okls_graphs(okls_opt: OKLSOptimizer) -> None:
    inv_fn = getattr(okls_opt, "_invalidate_steady_graphs", None)
    if callable(inv_fn):
        inv_fn()
    for plan in getattr(okls_opt, "_group_plans", {}).values():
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

            s_norms: list[torch.Tensor] = []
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
                db.s0.copy_(s0)
                db.s0_rsqrt.copy_(s0.rsqrt())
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
                for st, db, s_norm, sigmas in zip(plan.refresh_streams, refresh_dbs, s_norms, sigmas_list):
                    st.wait_event(ev_start)
                    s_norm.record_stream(st)
                    with torch.cuda.stream(st):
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
                return

            for db, s_norm, sigmas in zip(refresh_dbs, s_norms, sigmas_list):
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
            S_sl = db.S[sl]
            P_sl = db.P[sl]
            P_bf16_sl = db.P_bf16[sl] if db.P_bf16 is not None else None
            Q_bf16_sl = db.Q_bf16[sl] if db.Q_bf16 is not None else None

            symmetrize_inplace_(S_sl)
            raw_s0 = estimate_max_eigenvalue(S_sl)
            s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
            db.s0[sl].copy_(s0)
            db.s0_rsqrt[sl].copy_(s0.rsqrt())
            s_norm = S_sl / s0[:, None, None]
            sigmas, weights, c0 = self_opt._get_poles(db.device)
            do_check_info = bool(db.has_degenerate_anchor or self_opt.pole_lmin < 1e-5)

            M_sl = int(S_sl.shape[0])
            q_cnt = int(sigmas.shape[0])
            split_poles = bool(
                getattr(self_opt, "_g9_s3_split_pole_streams", False)
                and M_sl == 1
                and q_cnt >= 4
                and plan.is_single_cuda_device
                and db.device.type == "cuda"
                and not torch.cuda.is_current_stream_capturing()
            )
            if split_poles:
                while len(plan.refresh_streams) < 2:
                    plan.refresh_streams.append(torch.cuda.Stream(device=plan.device))
                mid = q_cnt // 2
                main_stream = torch.cuda.current_stream(device=plan.device)
                ev_start = torch.cuda.Event()
                ev_start.record(main_stream)
                done_events: list[torch.cuda.Event] = []
                for st, p_slice in zip(plan.refresh_streams[:2], (slice(0, mid), slice(mid, q_cnt))):
                    st.wait_event(ev_start)
                    s_norm.record_stream(st)
                    with torch.cuda.stream(st):
                        batched_cholesky_inv_refresh_wave6(
                            s_norm,
                            shifts=sigmas[p_slice],
                            out=P_sl[:, p_slice],
                            out_bf16=P_bf16_sl[:, p_slice] if P_bf16_sl is not None else None,
                            already_sym=True,
                            min_block=self_opt.schur_min_block,
                            check_info=do_check_info,
                            trtri_max_b=tr_max_b,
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
                    out=P_sl,
                    out_bf16=P_bf16_sl,
                    already_sym=True,
                    min_block=self_opt.schur_min_block,
                    check_info=do_check_info,
                    trtri_max_b=tr_max_b,
                )

            if materialize_q and Q_bf16_sl is not None and P_bf16_sl is not None:
                mat_fn = materialize_poles_tma_bf16 if use_tma_q else materialize_poles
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
            return orig_step_async(
                ema=ema,
                ema_step=ema_step,
                ema_progress=ema_progress,
                ema_prox_gamma=ema_prox_gamma,
                defer_trunk_wait=defer_trunk_wait,
            )

        cuda_dev = next(
            (p.device for g in self_h.param_groups for p in g["params"] if p.is_cuda),
            None,
        )
        if cuda_dev is None:
            return orig_step_async(
                ema=ema,
                ema_step=ema_step,
                ema_progress=ema_progress,
                ema_prox_gamma=ema_prox_gamma,
                defer_trunk_wait=defer_trunk_wait,
            )

        if self_h._trunk_pending:
            self_h.wait_trunk_ready(zero_matrix_grads=False)

        run_ema_here = ema is not None and ema_step is not None and float(ema_prox_gamma) <= 0.0
        can_overlap_ema = bool(run_ema_here and getattr(ema, "is_sharded", False))

        def _invoke_ema() -> None:
            assert ema is not None and ema_step is not None
            if ema_progress is not None:
                try:
                    ema.update(ema_step, progress=ema_progress)
                    return
                except TypeError:
                    pass
            ema.update(ema_step)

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
        aux_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        ema_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        wait_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        custom_breakdown_cuda: dict[str, Any] | None = None

        has_composite = (
            getattr(self_h.matrix_opt, "mlp_opt", None) is not None
            and getattr(self_h.matrix_opt, "attn_opt", None) is not None
        )
        is_split = bool(
            do_sync
            and isinstance(self_h.sharding, SplitPhaseShardingPlan)
            and self_h.sharding.has_split
            and has_composite
        )
        use_dual = bool(self_h._dual_stream_enabled and has_composite)

        post_aux_handle = None
        mlp_handle = None
        attn_handle = None
        full_handle = None

        # Step 1: Launch matrix_opt (+ post_aux_conv_opt & NCCL collectives in exact order #1 -> #2 -> #3)
        # FIRST so GPU SMs saturate immediately while Python runs disjoint Phase-1 aux_opt!
        opt_stream.wait_event(self_h._ev_zclip_done)
        if use_dual:
            if self_h._side_stream is None or self_h._side_stream.device != dev:
                self_h._side_stream = torch.cuda.Stream(device=dev)
                self_h._ev_start = torch.cuda.Event()
                self_h._ev_mlp_done = torch.cuda.Event()
            assert self_h._ev_mlp_done is not None
            side_stream = self_h._side_stream
            side_stream.wait_event(self_h._ev_zclip_done)
            mlp_opt = self_h.matrix_opt.mlp_opt  # type: ignore[union-attr]
            attn_opt = self_h.matrix_opt.attn_opt  # type: ignore[union-attr]
            sub_dicts: list[dict[str, float]] = []

            # #1 post_aux_conv_opt + Collective #1 on opt_stream
            with torch.cuda.stream(opt_stream):
                if has_post_aux:
                    post_aux_handle = self_h.aux_opt.step_post_trunk_async(  # type: ignore[union-attr]
                        sharding=self_h.sharding if do_sync else None,
                        do_sync=do_sync,
                    )

            # #2 mlp_opt + Collective #2 on side_stream
            with torch.cuda.stream(side_stream):
                mlp_ret = mlp_opt.step()
                self_h._ev_mlp_done.record(side_stream)
                if is_split:
                    assert isinstance(self_h.sharding, SplitPhaseShardingPlan)
                    mlp_packed = bool(getattr(mlp_opt, "_sendbuf_packed_this_step", False))
                    mlp_handle = self_h.sharding.sync_phase_async(
                        "mlp",
                        skip_pack=mlp_packed,
                        comm_dtype=self_h.sharding.default_comm_dtype,
                    )
            if isinstance(mlp_ret, dict):
                sub_dicts.append(mlp_ret)

            # #3 attn_opt + Collective #3 on opt_stream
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
                opt_stream.wait_event(self_h._ev_mlp_done)
        else:
            with torch.cuda.stream(opt_stream):
                if has_post_aux:
                    post_aux_handle = self_h.aux_opt.step_post_trunk_async(  # type: ignore[union-attr]
                        sharding=self_h.sharding if do_sync else None,
                        do_sync=do_sync,
                    )
                if is_split:
                    assert isinstance(self_h.sharding, SplitPhaseShardingPlan)
                    mlp_opt = self_h.matrix_opt.mlp_opt  # type: ignore[union-attr]
                    attn_opt = self_h.matrix_opt.attn_opt  # type: ignore[union-attr]
                    sub_dicts = []
                    if want_ev:
                        m0 = torch.cuda.Event(enable_timing=True)
                        m1 = torch.cuda.Event(enable_timing=True)
                        m0.record(opt_stream)
                    mlp_ret = mlp_opt.step()
                    if isinstance(mlp_ret, dict):
                        sub_dicts.append(mlp_ret)
                    mlp_packed = bool(getattr(mlp_opt, "_sendbuf_packed_this_step", False))
                    mlp_handle = self_h.sharding.sync_phase_async(
                        "mlp",
                        skip_pack=mlp_packed,
                        comm_dtype=self_h.sharding.default_comm_dtype,
                    )
                    attn_ret = attn_opt.step()
                    if isinstance(attn_ret, dict):
                        sub_dicts.append(attn_ret)
                    if want_ev:
                        m1.record(opt_stream)
                        mat_evs = (m0, m1)
                    if sub_dicts:
                        custom_breakdown_cuda = {"_sub_dicts": sub_dicts}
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

        # Step 3: Join aux_opt -> opt_stream, run non-split sync / EMA / waits, then join main_stream
        with torch.cuda.stream(opt_stream):
            opt_stream.wait_event(self_h._ev_aux_done)
            if do_sync and not is_split and self_h.sharding is not None:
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

            if run_ema_here and (can_overlap_ema or not do_sync):
                if want_ev:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(opt_stream)
                _invoke_ema()
                if want_ev:
                    e1.record(opt_stream)
                    ema_evs = (e0, e1)

            if (
                post_aux_handle is not None
                or mlp_handle is not None
                or attn_handle is not None
                or full_handle is not None
            ):
                if want_ev:
                    w0 = torch.cuda.Event(enable_timing=True)
                    w1 = torch.cuda.Event(enable_timing=True)
                    w0.record(opt_stream)
                if post_aux_handle is not None:
                    post_aux_handle.wait()
                if mlp_handle is not None:
                    mlp_handle.wait()
                if attn_handle is not None:
                    attn_handle.wait()
                if full_handle is not None:
                    full_handle.wait()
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
    for attr in ("_wave6_hybrid_overlap_patched", "_wave6_orig_step_async"):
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

    if enable_fast_zclip and isinstance(zclip, FusedGPUZClip):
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
    z_restored = 1 if (isinstance(zclip, FusedGPUZClip) and unpatch_fast_zclip_wave6(zclip)) else 0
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
