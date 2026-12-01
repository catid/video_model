"""1-Launch Triton GPUZClip + Register-Fused Pass-1 Gradient Scaling (Milestone 1).

Eliminates:
  - 267-459 Python `.float()` calls & `torch._foreach_norm` overhead (`~0.35 ms`).
  - Unconditional `3.17 GB` `torch._foreach_mul_(grads, scale)` round-trips on `93%+` unclipped
    steps (`~1.15 ms`), reducing total `GPUZClip` overhead from `~1.46 ms` to `~0.28-0.30 ms`!

Architecture:
  1. **True 1-Launch Norm + Online ZClip Finalize (`_fused_zclip_norm_finalize_kernel`):**
     - Persistent grid (`<= 512` CTAs) accumulates per-CTA gradient sum-of-squares over a precomputed
       flat block schedule across all flat-contiguous CUDA FP32 grads (incl. `channels_last` convs).
     - Deterministic L2-coherent last-CTA reduction (`sem="acq_rel", scope="gpu"` + `.cg` loads/stores)
       computes `total_norm`, updates GPU-resident `_mu` & `_var` with exact `GPUZClip` formulas
       (including warmup, spike capping, and exact NaN/Inf propagation or optional safe nonfinite
       guard), and writes 0-D FP32 `clip_scale` to a static GPU address (`self.clip_scale`).
     - Zero CPU sync, zero `.zero_()` pre-launch, 100% CUDAGraph-safe static pointer!
  2. **Zero-Round-Trip Pass-1 Optimizer Read of `clip_scale_ptr`:**
     - Provides register-fused Pass-1 Triton kernels & drop-in wrappers for `OKLSOptimizer`,
       `MuonOptimizer` / `NorMuonOptimizer` (canonical & super-bucket), and `CautiousAdamW`,
       multiplying `g = g * (*clip_scale_ptr)` in registers (and skipping 7/8 remote matrix grads!).
  3. **Zero-Bandwidth Fallback (`_batched_conditional_grad_scale_kernel`) for Unpatched Optimizers:**
     - When `apply_scale=True`, launches 1 Triton kernel whose CTAs read `s = tl.load(ClipScale_ptr)`
       and exit immediately when `s == 1.0` (`0 B` HBM read/write on `93%+` of steps!).

Strictly read-only imports from `second_opt`; never modifies `b300_400m_scratch/`.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch

from second_opt.optimizers.common import is_flat_contiguous

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_ZCLIP_BLOCK = 2048
_ZCLIP_MAX_CTAS = 512


if _HAS_TRITON:

    @triton.jit
    def _fused_zclip_norm_finalize_kernel(
        G_ptrs_ptr,       # (T,) int64 device pointers to flat-contiguous FP32 grads
        Sizes_ptr,        # (T,) int64 tensor numels
        BlkTIdx_ptr,      # (total_blocks,) int32 tensor index per work block
        BlkOff_ptr,       # (total_blocks,) int64 element offset per work block
        Partials_ptr,     # (MAX_CTAS,) float32 scratch buffer
        Counter_ptr,      # (1,) int32 atomic arrival counter (starts at 0, reset to 0 by last CTA)
        ExtraSq_ptr,      # (1,) float32 extra sum-of-squares from non-fast tensors (used iff HAS_EXTRA)
        Step_ptr,         # (1,) int32 GPU step counter (incremented in-place)
        Mu_ptr,           # (1,) float32 EMA of log(||g||_2) (updated in-place)
        Var_ptr,          # (1,) float32 EMA variance of log(||g||_2) (updated in-place)
        TotalNorm_ptr,    # (1,) float32 static output total grad norm
        OutNorm_ptr,      # (1,) float32 per-step unaliased total grad norm snapshot
        ClipScale_ptr,    # (1,) float32 output clip scale in [0, 1] (or NaN if unguarded NaN)
        total_blocks,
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
        """True 1-launch global L2 grad norm + online ZClip EMA + clip_scale write."""
        pid = tl.program_id(0)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)

        b = pid
        while b < total_blocks:
            b64 = b.to(tl.int64)
            t_idx = tl.load(BlkTIdx_ptr + b64).to(tl.int64)
            start = tl.load(BlkOff_ptr + b64).to(tl.int64)
            n_el = tl.load(Sizes_ptr + t_idx)
            g_ptr = tl.load(G_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
            offs = start + tl.arange(0, BLOCK).to(tl.int64)
            mask = offs < n_el
            g = tl.load(g_ptr + offs, mask=mask, other=0.0)
            acc += g * g
            b += num_ctas

        local_sq = tl.sum(acc, axis=0)
        tl.store(Partials_ptr + pid, local_sq, cache_modifier=".cg")
        prev = tl.atomic_add(Counter_ptr, 1, sem="acq_rel", scope="gpu")

        if prev == num_ctas - 1:
            c_offs = tl.arange(0, MAX_CTAS)
            c_mask = c_offs < num_ctas
            p_vals = tl.load(Partials_ptr + c_offs, mask=c_mask, other=0.0, cache_modifier=".cg")
            total_sq = tl.sum(p_vals, axis=0)
            if HAS_EXTRA:
                total_sq = total_sq + tl.load(ExtraSq_ptr)
            total_norm = tl.sqrt(total_sq)

            # Reset arrival counter for the next step before finishing
            tl.store(Counter_ptr, 0, cache_modifier=".cg")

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

            # Compute all three step branches cleanly with uniform FP32 SSA types
            # Branch 1: step == 1
            mu_s1 = log_gn
            var_s1 = var
            dc_s1 = warmup_clip

            # Branch 2: 1 < step <= warmup_steps
            diff_w = log_gn - mu
            mu_sw = mu + one_m_alpha * diff_w
            var_sw = alpha * var + one_m_alpha * diff_w * diff_w
            dc_sw = warmup_clip

            # Branch 3: step > warmup_steps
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
            mu_new = tl.where(is_step1, mu_s1, tl.where(is_warmup, mu_sw, mu_sp))
            var_new = tl.where(is_step1, var_s1, tl.where(is_warmup, var_sw, var_sp))
            dyn_clip = tl.where(is_step1, dc_s1, tl.where(is_warmup, dc_sw, dc_sp))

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
            tl.store(TotalNorm_ptr, total_norm)
            tl.store(OutNorm_ptr, total_norm)
            tl.store(ClipScale_ptr, scale_out)

    @triton.jit
    def _zclip_finalize_only_kernel(
        TotalSq_ptr,
        Step_ptr,
        Mu_ptr,
        Var_ptr,
        TotalNorm_ptr,
        OutNorm_ptr,
        ClipScale_ptr,
        zmax,
        alpha,
        max_norm,
        min_norm,
        warmup_steps,
        GUARD_NONFINITE: tl.constexpr,
    ):
        """1-CTA finalize used when all grads were on the non-FP32-contiguous path."""
        total_sq = tl.load(TotalSq_ptr)
        total_norm = tl.sqrt(total_sq)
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
        tl.store(TotalNorm_ptr, total_norm)
        tl.store(OutNorm_ptr, total_norm)
        tl.store(ClipScale_ptr, scale_out)

    @triton.jit
    def _batched_conditional_grad_scale_kernel(
        G_ptrs_ptr,       # (T,) int64 pointers to flat-contiguous FP32 grads
        Sizes_ptr,        # (T,) int64 tensor numels
        BlkTIdx_ptr,      # (total_blocks,) int32 tensor index per block
        BlkOff_ptr,       # (total_blocks,) int64 element offset per block
        ClipScale_ptr,    # (1,) float32 clip scale
        BLOCK: tl.constexpr,
    ):
        """1-launch conditional grad scaling: exits in ~2 us with 0 B HBM traffic when scale == 1.0."""
        s = tl.load(ClipScale_ptr)
        if s == 1.0:
            return
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        g_ptr = tl.load(G_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g_scaled = tl.where(s == 0.0, 0.0, g * s)
        tl.store(g_ptr + offs, g_scaled, mask=mask)

    # -------------------------------------------------------------------------
    # Pass-1 Register-Fused Optimizer Kernels Reading Static `ClipScale_ptr`
    # -------------------------------------------------------------------------

    @triton.jit
    def _okls_stack_scale_kernel(
        G_ptrs_ptr,       # (K,) int64 pointers to source FP32 grad tensors
        Dst_ptrs_ptr,     # (K,) int64 pointers to destination FP32 G_buf slices
        Sizes_ptr,        # (K,) int64 numels
        BlkTIdx_ptr,      # (total_blocks,) int32 tensor index per block
        BlkOff_ptr,       # (total_blocks,) int64 elem offset per block
        ClipScale_ptr,    # (1,) float32 static clip scale buffer
        BLOCK: tl.constexpr,
    ):
        """Fused OKLS grad stack + clip_scale multiplication (replaces _foreach_copy_ + _foreach_mul_)."""
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        scale = tl.load(ClipScale_ptr)
        src_ptr = tl.load(G_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        dst_ptr = tl.load(Dst_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        g = tl.load(src_ptr + offs, mask=mask, other=0.0)
        g_scaled = tl.where(scale == 0.0, 0.0, g * scale)
        tl.store(dst_ptr + offs, g_scaled, mask=mask)

    @triton.jit
    def _muon_stats_pass1_scaled_kernel(
        M_ptr,            # (K, MN) contiguous FP32 momentum buffer
        G_ptrs_ptr,       # (K,) int64 pointers to contiguous FP32 grads
        U_ptr,            # (K, MN) contiguous FP32 scratch (written iff NESTEROV)
        ClipScale_ptr,    # (1,) float32 static clip scale buffer
        MN,
        momentum,
        nesterov_alpha,
        NESTEROV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Canonical Muon Pass-1 with register-fused `g = g * (*ClipScale_ptr)`."""
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN

        scale = tl.load(ClipScale_ptr)
        g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * MN

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(M_ptr + slice_off + offs, mask=mask, other=0.0)
        m_new = momentum * m + g
        tl.store(M_ptr + slice_off + offs, m_new, mask=mask)
        if NESTEROV:
            u = nesterov_alpha * g + momentum * m_new
            tl.store(U_ptr + slice_off + offs, u, mask=mask)

    @triton.jit
    def _sb_mom_normsq_scaled_kernel(
        G_ptrs_ptr,       # (K,) int64 pointers to flat-contiguous FP32 grads
        M_flat_ptr,       # (total_mn,) contiguous FP32 momentum buffer
        U_flat_ptr,       # (total_mn,) contiguous FP32 Nesterov scratch
        M_offs_ptr,       # (K,) int64 starting flat offset per matrix
        MN_ptr,           # (K,) int64 numel per matrix
        NormSq_ptr,       # (K,) float32 Frobenius norm-squared accum (zeroed before launch)
        ClipScale_ptr,    # (1,) float32 static clip scale buffer
        momentum,
        nesterov_alpha,
        NESTEROV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Super-bucket Muon Pass-1 with register-fused `g = g * (*ClipScale_ptr)`."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        mn = tl.load(MN_ptr + pid_k)
        start = pid_b * BLOCK
        if start >= mn:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < mn

        scale = tl.load(ClipScale_ptr)
        g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        m_off = tl.load(M_offs_ptr + pid_k)
        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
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
    def _cadamw_batched_pass1_scaled_kernel(
        Ptrs_ptr,         # (4, T) int64 table: row 0=P, 1=G, 2=M, 3=V
        Sizes_ptr,        # (T,) int64 tensor numels
        Cnt_ptr,          # (T,) float32 aligned counts (zeroed before launch)
        ClipScale_ptr,    # (1,) float32 static clip scale buffer
        n_tensors,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        BLOCK: tl.constexpr,
    ):
        """CautiousAdamW Pass-1 with register-fused `g = g * (*ClipScale_ptr)`."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        n_el = tl.load(Sizes_ptr + pid_t)
        start = pid_b * BLOCK
        if start >= n_el:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el

        scale = tl.load(ClipScale_ptr)
        g_ptr = tl.load(Ptrs_ptr + n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(Ptrs_ptr + 2 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(Ptrs_ptr + 3 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)
        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        aligned = tl.sum(tl.where(mask & ((u * g) > 0.0), 1.0, 0.0), axis=0)
        tl.atomic_add(Cnt_ptr + pid_t, aligned)

    @triton.jit
    def _cadamw_batched_pass2_scaled_kernel(
        Ptrs_ptr,         # (4, T) int64 table: row 0=P, 1=G, 2=M, 3=V
        Sizes_ptr,        # (T,) int64 tensor numels
        Cnt_ptr,          # (T,) float32 aligned counts from pass 1
        ClipScale_ptr,    # (1,) float32 static clip scale buffer
        n_tensors,
        inv_bc1,
        inv_bc2,
        eps,
        lr,
        wd_factor,
        caut_cap,
        HAS_WD: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """CautiousAdamW Pass-2 with register-fused `g = g * (*ClipScale_ptr)`."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        n_el = tl.load(Sizes_ptr + pid_t)
        start = pid_b * BLOCK
        if start >= n_el:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el

        c_scale = tl.load(ClipScale_ptr)
        phi_bar = tl.load(Cnt_ptr + pid_t) / n_el.to(tl.float32)
        scale = tl.minimum(1.0 / tl.maximum(phi_bar, 1e-3), caut_cap)

        p_ptr = tl.load(Ptrs_ptr + pid_t).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(Ptrs_ptr + n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(Ptrs_ptr + 2 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(Ptrs_ptr + 3 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))

        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(c_scale == 0.0, 0.0, g_raw * c_scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        u = (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps)
        u_tilde = tl.where((u * g) > 0.0, u * scale, 0.0)
        if HAS_WD:
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_tilde * p) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            p = p * eff_wd
        tl.store(p_ptr + offs, p - lr * u_tilde, mask=mask)

    @triton.jit
    def _plain_adamw_batched_scaled_kernel(
        Ptrs_ptr,         # (4, T) int64 table: row 0=P, 1=G, 2=M, 3=V
        Sizes_ptr,        # (T,) int64 tensor numels
        ClipScale_ptr,    # (1,) float32 static clip scale buffer
        n_tensors,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        lr,
        wd_factor,
        HAS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch batched plain AdamW with register-fused `g = g * (*ClipScale_ptr)`."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        n_el = tl.load(Sizes_ptr + pid_t)
        start = pid_b * BLOCK
        if start >= n_el:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el

        c_scale = tl.load(ClipScale_ptr)
        p_ptr = tl.load(Ptrs_ptr + pid_t).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(Ptrs_ptr + n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(Ptrs_ptr + 2 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(Ptrs_ptr + 3 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))

        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(c_scale == 0.0, 0.0, g_raw * c_scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)
        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        if HAS_WD:
            p = p * wd_factor
        tl.store(p_ptr + offs, p - lr * u, mask=mask)


def _build_grad_block_schedule(
    sizes: tuple[int, ...],
    block: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    t_indices: list[int] = []
    elem_offs: list[int] = []
    for idx, n_el in enumerate(sizes):
        if n_el <= 0:
            continue
        n_blk = (n_el + block - 1) // block
        t_indices.extend([idx] * n_blk)
        elem_offs.extend(range(0, n_blk * block, block))
    sizes_dev = torch.tensor(sizes, device=device, dtype=torch.int64)
    blk_tidx_dev = torch.tensor(t_indices, device=device, dtype=torch.int32)
    blk_off_dev = torch.tensor(elem_offs, device=device, dtype=torch.int64)
    return sizes_dev, blk_tidx_dev, blk_off_dev, len(t_indices)


class FusedGPUZClip:
    """1-launch Triton zero-CPU-sync ZClip adaptive gradient clipper.

    API & mathematical behavior match `second_opt.vos.train_vos.GPUZClip` exactly, while:
      - Computing global grad norm + updating `_mu`/`_var` + writing `self.clip_scale` (a static
        0-D GPU FP32 tensor) in ONE Triton kernel launch.
      - Supporting two modes:
          1. **Fused Pass-1 mode (`apply_scale=False` or `compute_clip_scale()`):** Writes
             `self.clip_scale` without touching gradients (`0 B` write!), letting downstream
             optimizers multiply `g * (*clip_scale_ptr)` in Pass-1 registers.
          2. **Drop-in `clip(parameters)` mode (`apply_scale=True` by default for drop-in parity,
             or set `apply_scale=False` in constructor when optimizers consume `clip_scale`):**
             Runs a 1-launch conditional scale kernel that exits immediately with `0 B` HBM traffic
             whenever `clip_scale == 1.0` (`~93%` of training steps!).
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        zmax: float = 2.5,
        alpha: float = 0.97,
        max_norm: float = 5.0,
        min_norm: float = 0.5,
        warmup_steps: int = 20,
        apply_scale: bool = True,
        guard_nonfinite: bool = False,
        use_triton: bool = True,
        block_size: int = _ZCLIP_BLOCK,
        max_ctas: int = _ZCLIP_MAX_CTAS,
    ) -> None:
        self.device = torch.device(device)
        self.zmax = float(zmax)
        self.alpha = float(alpha)
        self.max_norm = float(max_norm)
        self.min_norm = float(min_norm)
        self.warmup_steps = int(warmup_steps)
        self.apply_scale = bool(apply_scale)
        self.guard_nonfinite = bool(guard_nonfinite)
        self.use_triton = bool(use_triton)
        self._block_size = int(block_size)
        self._max_ctas = int(max_ctas)

        self._step: int = 0
        self._step_buf = torch.zeros((), device=self.device, dtype=torch.int32)
        self._mu = torch.zeros((), device=self.device, dtype=torch.float32)
        self._var = torch.full((), 0.25, device=self.device, dtype=torch.float32)
        self._total_sq_buf = torch.zeros((), device=self.device, dtype=torch.float32)
        self._total_norm_buf = torch.zeros((), device=self.device, dtype=torch.float32)
        self._clip_scale_buf = torch.ones((), device=self.device, dtype=torch.float32)
        # Canonicalize `torch.device("cuda")` (index=None) -> `torch.device("cuda:<idx>")`
        # so `g.device == self.device` hits the 1-launch Triton fast path instead of falling
        # back to per-tensor `other_grads`!
        self.device = self._clip_scale_buf.device

        # Static reduction scratch buffers (zero steady-state mallocs, 100% CUDAGraph safe)
        self._partials_buf = torch.empty((self._max_ctas,), device=self.device, dtype=torch.float32)
        self._counter_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._extra_sq_buf = torch.zeros((), device=self.device, dtype=torch.float32)

        # Pre-allocate disjoint 256-slot capture norm slab eagerly so fresh clippers patched inside
        # CUDA graph capture already have distinct 16-byte-aligned output slots with 0 allocs (#1173 [P2]).
        if not (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            _cap_slab = torch.empty((256, 4), device=self.device, dtype=torch.float32)
            self._capture_norm_snapshot_slab = _cap_slab
            self._capture_norm_snapshot_views = [_cap_slab[i, 0] for i in range(256)]
            self._capture_norm_snapshot_slot = 0

        # Cached pointer/schedule state (64-slot event-guarded pinned ring prevents async DMA overwrite)
        self._ptr_ring_size: int = 64
        self._cached_sizes: tuple[int, ...] | None = None
        self._cached_ptrs: tuple[int, ...] | None = None
        self._g_ptrs_dev: torch.Tensor | None = None
        self._g_ptrs_cpu_ring: torch.Tensor | None = None
        self._g_ptrs_np_ring: Any = None
        self._g_ptrs_ring_events: list[torch.cuda.Event | None] = [None] * self._ptr_ring_size
        self._ptr_ring_slot: int = 0
        self._sizes_dev: torch.Tensor | None = None
        self._blk_tidx_dev: torch.Tensor | None = None
        self._blk_off_dev: torch.Tensor | None = None
        self._total_blocks: int = 0

    @property
    def clip_scale(self) -> torch.Tensor:
        """Static 0-D FP32 GPU buffer holding the latest clip scale in `[0, 1]`."""
        return self._clip_scale_buf

    @property
    def clip_scale_ptr(self) -> int:
        """Static device address of the 0-D FP32 `clip_scale` scalar (100% CUDAGraph safe)."""
        return int(self._clip_scale_buf.data_ptr())

    @property
    def total_norm(self) -> torch.Tensor:
        """Static 0-D FP32 GPU buffer holding the latest global gradient L2 norm."""
        return self._total_norm_buf

    def _refresh_schedule(self, fast_grads: list[torch.Tensor]) -> None:
        sizes = tuple(int(g.numel()) for g in fast_grads)
        ptrs = tuple(int(g.data_ptr()) for g in fast_grads)
        n_t = len(fast_grads)

        if sizes != self._cached_sizes or self._sizes_dev is None:
            (
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                self._total_blocks,
            ) = _build_grad_block_schedule(sizes, self._block_size, self.device)
            self._g_ptrs_dev = torch.empty((n_t,), device=self.device, dtype=torch.int64)
            try:
                self._g_ptrs_cpu_ring = torch.empty(
                    (self._ptr_ring_size, n_t), dtype=torch.int64, pin_memory=True
                )
            except RuntimeError:
                self._g_ptrs_cpu_ring = torch.empty((self._ptr_ring_size, n_t), dtype=torch.int64)
            try:
                self._g_ptrs_np_ring = self._g_ptrs_cpu_ring.numpy()
            except Exception:
                self._g_ptrs_np_ring = None
            self._g_ptrs_ring_events = [None] * self._ptr_ring_size
            self._ptr_ring_slot = 0
            self._cached_sizes = sizes
            self._cached_ptrs = None

        if ptrs != self._cached_ptrs:
            assert self._g_ptrs_dev is not None and self._g_ptrs_cpu_ring is not None
            idx = self._ptr_ring_slot % self._ptr_ring_size
            self._ptr_ring_slot += 1
            prev_ev = self._g_ptrs_ring_events[idx]
            if prev_ev is not None and not prev_ev.query():
                prev_ev.synchronize()
            slot = self._g_ptrs_cpu_ring[idx]
            if self._g_ptrs_np_ring is not None:
                self._g_ptrs_np_ring[idx] = ptrs
            else:
                for i, ptr in enumerate(ptrs):
                    slot[i] = ptr
            is_pinned = self._g_ptrs_cpu_ring.is_pinned()
            self._g_ptrs_dev.copy_(slot, non_blocking=is_pinned)
            if is_pinned and self.device.type == "cuda":
                ev = prev_ev if prev_ev is not None else torch.cuda.Event()
                ev.record()
                self._g_ptrs_ring_events[idx] = ev
            self._cached_ptrs = ptrs

    def _finalize_pytorch(self, total_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact CPU / non-Triton PyTorch fallback matching `GPUZClip`."""
        warmup_clip = min(self.max_norm, 2.5)
        log_gn = torch.log(total_norm.clamp_min(1e-8))

        if not total_norm.is_cuda:
            is_nonfinite = not bool(torch.isfinite(total_norm).item())
            next_step = self._step + 1
            if next_step == 1:
                mu_new = log_gn
                var_new = self._var
                dyn_clip = torch.full((), warmup_clip, device=self.device, dtype=torch.float32)
            elif next_step <= self.warmup_steps:
                dyn_clip = torch.full((), warmup_clip, device=self.device, dtype=torch.float32)
                diff = log_gn - self._mu
                mu_new = self._mu + (1.0 - self.alpha) * diff
                var_new = self.alpha * self._var + (1.0 - self.alpha) * diff * diff
            else:
                std = torch.sqrt(self._var.clamp_min(1e-6))
                dyn_clip = torch.exp(self._mu + self.zmax * std).clamp(min=self.min_norm, max=self.max_norm)
                capped_log = torch.minimum(log_gn, torch.log(dyn_clip.clamp_min(1e-8)))
                diff = capped_log - self._mu
                mu_new = self._mu + (1.0 - self.alpha) * diff
                var_new = self.alpha * self._var + (1.0 - self.alpha) * diff * diff

            scale = (dyn_clip / total_norm.clamp_min(1e-12)).clamp(max=1.0)
            if self.guard_nonfinite and is_nonfinite:
                scale = torch.zeros((), device=self.device, dtype=torch.float32)
            else:
                self._step = next_step
                self._step_buf.fill_(next_step)
                self._mu.copy_(mu_new)
                self._var.copy_(var_new)
        else:
            # Zero-CPU-sync CUDA PyTorch fallback driven by GPU-resident `_step_buf`
            is_nonfinite_t = ~torch.isfinite(total_norm)
            prev_step_t = self._step_buf.clone()
            step_t = prev_step_t + 1
            warmup_clip_t = torch.full((), warmup_clip, device=self.device, dtype=torch.float32)

            diff_w = log_gn - self._mu
            mu_sw = self._mu + (1.0 - self.alpha) * diff_w
            var_sw = self.alpha * self._var + (1.0 - self.alpha) * diff_w * diff_w

            std = torch.sqrt(self._var.clamp_min(1e-6))
            dc_sp = torch.exp(self._mu + self.zmax * std).clamp(min=self.min_norm, max=self.max_norm)
            capped_log = torch.minimum(log_gn, torch.log(dc_sp.clamp_min(1e-8)))
            diff_p = capped_log - self._mu
            mu_sp = self._mu + (1.0 - self.alpha) * diff_p
            var_sp = self.alpha * self._var + (1.0 - self.alpha) * diff_p * diff_p

            is_s1 = step_t == 1
            is_w = (step_t > 1) & (step_t <= self.warmup_steps)
            mu_new = torch.where(is_s1, log_gn, torch.where(is_w, mu_sw, mu_sp))
            var_new = torch.where(is_s1, self._var, torch.where(is_w, var_sw, var_sp))
            dyn_clip = torch.where(is_s1, warmup_clip_t, torch.where(is_w, warmup_clip_t, dc_sp))

            scale = (dyn_clip / total_norm.clamp_min(1e-12)).clamp(max=1.0)
            if self.guard_nonfinite:
                self._step_buf.copy_(torch.where(is_nonfinite_t, prev_step_t, step_t))
                self._mu.copy_(torch.where(is_nonfinite_t, self._mu, mu_new))
                self._var.copy_(torch.where(is_nonfinite_t, self._var, var_new))
                scale = torch.where(is_nonfinite_t, torch.zeros_like(scale), scale)
            else:
                self._step += 1
                self._step_buf.copy_(step_t)
                self._mu.copy_(mu_new)
                self._var.copy_(var_new)

        self._total_norm_buf.copy_(total_norm)
        self._clip_scale_buf.copy_(scale)
        # Return a per-step clone of `total_norm` so deferred finite checks cannot be
        # overwritten by later finite steps, while keeping `self._clip_scale_buf` static.
        return self._total_norm_buf.clone(), self._clip_scale_buf

    @staticmethod
    def _safe_foreach_norms_fp32(grads: list[torch.Tensor]) -> list[torch.Tensor]:
        """Compute per-tensor L2 norms in >=FP32 so finite FP16/BF16 grads never overflow >65504."""
        lowp: list[torch.Tensor] = []
        highp: list[torch.Tensor] = []
        for g in grads:
            if g.dtype in (torch.float16, torch.bfloat16):
                lowp.append(g)
            else:
                highp.append(g)
        out: list[torch.Tensor] = []
        if lowp:
            out.extend(torch._foreach_norm(lowp, 2, torch.float32))
        if highp:
            out.extend(n.float() for n in torch._foreach_norm(highp))
        return out

    @torch.no_grad()
    def compute_clip_scale(
        self,
        parameters: Iterable[torch.nn.Parameter],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute global grad norm, update ZClip EMA, and populate `self.clip_scale` in 1 launch.

        Does NOT modify gradient tensors in memory; returns `(total_norm_snapshot, clip_scale)`
        where `clip_scale` stays at its static 0-D GPU address so downstream optimizers can fuse
        `g = g * clip_scale` in Pass-1 registers, and `total_norm_snapshot` is an independent
        0-D tensor safe for deferred non-finite logging/checks.
        """
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            self._total_norm_buf.zero_()
            self._clip_scale_buf.fill_(1.0)
            return self._total_norm_buf.clone(), self._clip_scale_buf

        can_triton = self.use_triton and _HAS_TRITON and self.device.type == "cuda"
        if not can_triton:
            per_norms = self._safe_foreach_norms_fp32(grads)
            total_norm = torch.linalg.vector_norm(
                torch.stack([n.to(device=self.device, dtype=torch.float32) for n in per_norms])
            ).to(device=self.device)
            return self._finalize_pytorch(total_norm)

        fast_grads: list[torch.Tensor] = []
        other_grads: list[torch.Tensor] = []
        for g in grads:
            if (
                g.device == self.device
                and g.dtype == torch.float32
                and g.numel() > 0
                and is_flat_contiguous(g)
            ):
                fast_grads.append(g)
            else:
                other_grads.append(g)

        has_extra = len(other_grads) > 0
        if has_extra:
            per_other = self._safe_foreach_norms_fp32(other_grads)
            first_dev = per_other[0].device
            if all(n.device == first_dev for n in per_other):
                extra_sq = torch.stack(per_other).float().to(self.device).square().sum()
            else:
                extra_sq = torch.stack([n.float().to(self.device) for n in per_other]).square().sum()
            self._extra_sq_buf.copy_(extra_sq)

        out_norm = torch.empty((), device=self.device, dtype=torch.float32)
        if fast_grads:
            self._refresh_schedule(fast_grads)
            assert (
                self._g_ptrs_dev is not None
                and self._sizes_dev is not None
                and self._blk_tidx_dev is not None
                and self._blk_off_dev is not None
            )
            num_ctas = min(self._total_blocks, self._max_ctas)
            self._step += 1
            _fused_zclip_norm_finalize_kernel[(num_ctas,)](
                self._g_ptrs_dev,
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                self._partials_buf,
                self._counter_buf,
                self._extra_sq_buf,
                self._step_buf,
                self._mu,
                self._var,
                self._total_norm_buf,
                out_norm,
                self._clip_scale_buf,
                self._total_blocks,
                num_ctas,
                self.zmax,
                self.alpha,
                self.max_norm,
                self.min_norm,
                self.warmup_steps,
                HAS_EXTRA=has_extra,
                GUARD_NONFINITE=self.guard_nonfinite,
                BLOCK=self._block_size,
                MAX_CTAS=self._max_ctas,
                num_warps=8,
            )
        else:
            # All grads were non-FP32 / non-contiguous (still zero CPU sync!)
            self._step += 1
            _zclip_finalize_only_kernel[(1,)](
                self._extra_sq_buf,
                self._step_buf,
                self._mu,
                self._var,
                self._total_norm_buf,
                out_norm,
                self._clip_scale_buf,
                self.zmax,
                self.alpha,
                self.max_norm,
                self.min_norm,
                self.warmup_steps,
                GUARD_NONFINITE=self.guard_nonfinite,
            )

        return out_norm, self._clip_scale_buf

    @torch.no_grad()
    def apply_scale_inplace(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Apply `self.clip_scale` in-place to grads (zero HBM traffic on unclipped `scale == 1.0`)."""
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            return

        can_triton = self.use_triton and _HAS_TRITON and self.device.type == "cuda"
        if not can_triton:
            for g in grads:
                g.copy_(_safe_scale_tensor(g, self._clip_scale_buf))
            return

        fast_grads: list[torch.Tensor] = []
        other_grads: list[torch.Tensor] = []
        for g in grads:
            if (
                g.device == self.device
                and g.dtype == torch.float32
                and g.numel() > 0
                and is_flat_contiguous(g)
            ):
                fast_grads.append(g)
            else:
                other_grads.append(g)

        if fast_grads:
            self._refresh_schedule(fast_grads)
            assert (
                self._g_ptrs_dev is not None
                and self._sizes_dev is not None
                and self._blk_tidx_dev is not None
                and self._blk_off_dev is not None
            )
            _batched_conditional_grad_scale_kernel[(self._total_blocks,)](
                self._g_ptrs_dev,
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                self._clip_scale_buf,
                BLOCK=self._block_size,
                num_warps=8,
            )
        if other_grads:
            for g in other_grads:
                g.copy_(_safe_scale_tensor(g, self._clip_scale_buf))

    @torch.no_grad()
    def clip(
        self,
        parameters: Any,
        *,
        apply_scale: bool | None = None,
    ) -> torch.Tensor:
        """Drop-in replacement for `GPUZClip.clip(parameters)`.

        When `apply_scale` is False (either via constructor or call kwarg), skips touching gradient
        memory completely so Pass-1 fused optimizers can read `self.clip_scale` in registers.
        When `apply_scale` is True, executes the 1-launch conditional scale kernel (0 B HBM on
        unclipped steps where `scale == 1.0`).
        """
        param_list = list(parameters)
        total_norm, _ = self.compute_clip_scale(param_list)
        do_apply = self.apply_scale if apply_scale is None else bool(apply_scale)
        if do_apply:
            self.apply_scale_inplace(param_list)
        return total_norm


def _safe_scale_tensor(g: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Multiply `g * scale` without `Inf/NaN * 0.0 -> NaN` poison or FP16 scale underflow."""
    if g.dtype in (torch.float16, torch.bfloat16):
        s = scale.to(device=g.device, dtype=torch.float32)
        g_f = g.to(torch.float32)
        out_f = torch.where(s == 0.0, torch.zeros_like(g_f), g_f * s)
        return out_f.to(dtype=g.dtype)
    s = scale.to(device=g.device, dtype=g.dtype)
    return torch.where(s == 0.0, torch.zeros_like(g), g * s)


def _compatible_flat_copy_layout(src: torch.Tensor, dst: torch.Tensor) -> bool:
    """True iff flat physical-order copy from `src` to `dst` preserves logical element order."""
    if src.numel() != dst.numel() or src.numel() <= 0:
        return False
    if not (is_flat_contiguous(src) and is_flat_contiguous(dst)):
        return False
    if src.shape == dst.shape and src.stride() == dst.stride():
        return True
    return bool(src.is_contiguous() and dst.is_contiguous())


@torch.no_grad()
def okls_stack_grads_scaled(
    src_grads: list[torch.Tensor],
    dst_views: list[torch.Tensor],
    clip_scale: torch.Tensor,
    *,
    block_size: int = _ZCLIP_BLOCK,
) -> None:
    """Copy `src_grads` into `dst_views` while multiplying by 0-D `clip_scale` in 1 Triton launch."""
    if not src_grads:
        return
    if len(src_grads) != len(dst_views):
        raise ValueError("src_grads and dst_views must have equal length")

    dev = clip_scale.device
    can_triton = (
        _HAS_TRITON
        and dev.type == "cuda"
        and all(
            s.device == dev
            and d.device == dev
            and s.dtype == torch.float32
            and d.dtype == torch.float32
            and _compatible_flat_copy_layout(s, d)
            for s, d in zip(src_grads, dst_views)
        )
    )
    if not can_triton:
        for dst, src in zip(dst_views, src_grads):
            dst.copy_(_safe_scale_tensor(src.to(dtype=dst.dtype).reshape_as(dst), clip_scale))
        return

    sizes = tuple(int(s.numel()) for s in src_grads)
    sizes_dev, blk_tidx_dev, blk_off_dev, total_blocks = _build_grad_block_schedule(
        sizes, block_size, dev
    )
    src_ptrs = torch.tensor([s.data_ptr() for s in src_grads], device=dev, dtype=torch.int64)
    dst_ptrs = torch.tensor([d.data_ptr() for d in dst_views], device=dev, dtype=torch.int64)
    _okls_stack_scale_kernel[(total_blocks,)](
        src_ptrs,
        dst_ptrs,
        sizes_dev,
        blk_tidx_dev,
        blk_off_dev,
        clip_scale,
        BLOCK=block_size,
        num_warps=8,
    )


class _CachedOKLSGradStackScaler:
    """Zero-alloc cached launcher for `_okls_stack_scale_kernel` with 64-slot event-guarded ring."""

    def __init__(self, clip_scale: torch.Tensor, block_size: int = _ZCLIP_BLOCK) -> None:
        self.clip_scale = clip_scale
        self.block_size = int(block_size)
        self._ring_size: int = 64
        self._cached_sizes: tuple[int, ...] | None = None
        self._cached_src_ptrs: tuple[int, ...] | None = None
        self._cached_dst_ptrs: tuple[int, ...] | None = None
        self._src_ptrs_dev: torch.Tensor | None = None
        self._dst_ptrs_dev: torch.Tensor | None = None
        self._src_cpu_ring: torch.Tensor | None = None
        self._dst_cpu_ring: torch.Tensor | None = None
        self._ring_events: list[torch.cuda.Event | None] = [None] * self._ring_size
        self._ring_slot: int = 0
        self._sizes_dev: torch.Tensor | None = None
        self._blk_tidx_dev: torch.Tensor | None = None
        self._blk_off_dev: torch.Tensor | None = None
        self._total_blocks: int = 0

    @torch.no_grad()
    def stack_and_scale(self, dst_views: list[torch.Tensor], src_grads: list[torch.Tensor]) -> None:
        if not src_grads:
            return
        dev = self.clip_scale.device
        can_triton = (
            _HAS_TRITON
            and dev.type == "cuda"
            and all(
                s.device == dev
                and d.device == dev
                and s.dtype == torch.float32
                and d.dtype == torch.float32
                and _compatible_flat_copy_layout(s, d)
                for s, d in zip(src_grads, dst_views)
            )
        )
        if not can_triton:
            for dst, src in zip(dst_views, src_grads):
                dst.copy_(_safe_scale_tensor(src.to(dtype=dst.dtype).reshape_as(dst), self.clip_scale))
            return

        sizes = tuple(int(s.numel()) for s in src_grads)
        src_ptrs = tuple(int(s.data_ptr()) for s in src_grads)
        dst_ptrs = tuple(int(d.data_ptr()) for d in dst_views)
        n_t = len(src_grads)

        if sizes != self._cached_sizes or self._sizes_dev is None:
            (
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                self._total_blocks,
            ) = _build_grad_block_schedule(sizes, self.block_size, dev)
            self._src_ptrs_dev = torch.empty((n_t,), device=dev, dtype=torch.int64)
            self._dst_ptrs_dev = torch.empty((n_t,), device=dev, dtype=torch.int64)
            try:
                self._src_cpu_ring = torch.empty((self._ring_size, n_t), dtype=torch.int64, pin_memory=True)
                self._dst_cpu_ring = torch.empty((self._ring_size, n_t), dtype=torch.int64, pin_memory=True)
            except RuntimeError:
                self._src_cpu_ring = torch.empty((self._ring_size, n_t), dtype=torch.int64)
                self._dst_cpu_ring = torch.empty((self._ring_size, n_t), dtype=torch.int64)
            self._ring_events = [None] * self._ring_size
            self._ring_slot = 0
            self._cached_sizes = sizes
            self._cached_src_ptrs = None
            self._cached_dst_ptrs = None

        need_src = src_ptrs != self._cached_src_ptrs
        need_dst = dst_ptrs != self._cached_dst_ptrs
        if need_src or need_dst:
            assert (
                self._src_ptrs_dev is not None
                and self._dst_ptrs_dev is not None
                and self._src_cpu_ring is not None
                and self._dst_cpu_ring is not None
            )
            idx = self._ring_slot % self._ring_size
            self._ring_slot += 1
            prev_ev = self._ring_events[idx]
            if prev_ev is not None and not prev_ev.query():
                prev_ev.synchronize()
            did_pinned_dma = False
            if need_src:
                slot = self._src_cpu_ring[idx]
                for i, ptr in enumerate(src_ptrs):
                    slot[i] = ptr
                is_p = self._src_cpu_ring.is_pinned()
                self._src_ptrs_dev.copy_(slot, non_blocking=is_p)
                did_pinned_dma = did_pinned_dma or is_p
                self._cached_src_ptrs = src_ptrs
            if need_dst:
                slot = self._dst_cpu_ring[idx]
                for i, ptr in enumerate(dst_ptrs):
                    slot[i] = ptr
                is_p = self._dst_cpu_ring.is_pinned()
                self._dst_ptrs_dev.copy_(slot, non_blocking=is_p)
                did_pinned_dma = did_pinned_dma or is_p
                self._cached_dst_ptrs = dst_ptrs
            if did_pinned_dma and dev.type == "cuda":
                ev = prev_ev if prev_ev is not None else torch.cuda.Event()
                ev.record()
                self._ring_events[idx] = ev
        assert (
            self._src_ptrs_dev is not None
            and self._dst_ptrs_dev is not None
            and self._sizes_dev is not None
            and self._blk_tidx_dev is not None
            and self._blk_off_dev is not None
        )
        _okls_stack_scale_kernel[(self._total_blocks,)](
            self._src_ptrs_dev,
            self._dst_ptrs_dev,
            self._sizes_dev,
            self._blk_tidx_dev,
            self._blk_off_dev,
            self.clip_scale,
            BLOCK=self.block_size,
            num_warps=8,
        )


def _attach_clip_scale_to_muon(opt: Any, clip_scale: torch.Tensor) -> None:
    """Bind Pass-1 register-fused `clip_scale` read onto a `MuonOptimizer`/`NorMuonOptimizer` instance."""
    import types

    from second_opt.optimizers.common import param_as_2d
    from second_opt.optimizers.muon import (
        _muon_norm_pack_contig_kernel,
        _muon_norm_pack_trans_kernel,
        _sb_norm_pack_pad_kernel,
    )

    # Prefer upstream native `set_fused_clip_scale` (present on `ed592bc+` MuonOptimizer,
    # NorMuonOptimizer, and UnifiedAuxConvNorMuonOptimizer) to guarantee zero double-scaling
    # and clean CUDAGraph invalidation across canonical, super-bucket, and fallback paths.
    set_native = getattr(opt, "set_fused_clip_scale", None)
    if callable(set_native):
        set_native(clip_scale)
        return

    opt._fused_clip_scale = clip_scale
    # Invalidate any previously captured CUDAGraphs so they capture the scaled Pass-1 kernel
    for plan in getattr(opt, "_group_plans", {}).values():
        plan.cg_graph = None
        plan.cg_phase_graphs = None
        plan.cg_key = None

    # Subclasses with native `_fused_clip_scale` handling (e.g. UnifiedAuxConvNorMuonOptimizer)
    # already fuse `clip_scale` cleanly without method rebinding.
    if getattr(opt, "_supports_native_clip_scale", False):
        return

    def _run_stats_slice_scaled(
        self: Any,
        bucket: Any,
        sub: Any,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float = 1.0,
    ) -> tuple[bool, list[bool] | None]:
        raw_grads = [p.grad for p in sub.params]
        if all(g is None for g in raw_grads):
            return False, []
        all_present = all(g is not None for g in raw_grads)
        dst = bucket.X0_buf[sub.bucket_slice]
        sf = self._pack_safety_factor
        eps = self.eps
        cs = self._fused_clip_scale

        if all_present:
            grads: list[torch.Tensor] = [g.detach() for g in raw_grads if g is not None]
            for g in grads:
                if g.is_sparse:
                    raise RuntimeError("MuonOptimizer does not support sparse gradients")

            if self._can_use_triton_stats(sub, grads) and cs.device == sub.device:
                assert sub.g_ptrs_dev is not None
                cur_g_ptrs = tuple(g.data_ptr() for g in grads)
                sub.cached_g_ptrs = self._refresh_ptr_table(
                    cur_g_ptrs, sub.cached_g_ptrs, sub.g_ptrs_dev, sub.g_ptrs_cpu
                )
                k_sub = len(grads)
                mn = sub.m * sub.n
                block = 1024
                _muon_stats_pass1_scaled_kernel[(triton.cdiv(mn, block), k_sub)](
                    sub.M_buf,
                    sub.g_ptrs_dev,
                    sub.U_buf,
                    cs,
                    mn,
                    momentum,
                    nesterov_alpha,
                    NESTEROV=nesterov,
                    BLOCK=block,
                    num_warps=8,
                )
                u_src = sub.U_buf if nesterov else sub.M_buf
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

            # Vectorized PyTorch path
            cs_dev = cs.to(device=sub.device, dtype=torch.float32)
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
            sub.U_buf.copy_(_safe_scale_tensor(sub.U_buf, cs_dev))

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

        # Partial grad=None path
        cs_dev = cs.to(device=sub.device, dtype=torch.float32)
        active_mask: list[bool] = []
        for idx_p, (p, g) in enumerate(zip(sub.params, raw_grads)):
            if g is None:
                dst[idx_p].zero_()
                active_mask.append(False)
                continue
            if g.is_sparse:
                raise RuntimeError("MuonOptimizer does not support sparse gradients")
            g_f = _safe_scale_tensor(
                param_as_2d(g.detach(), allow_conv2d=True, allow_conv3d=True, ref=p).to(torch.float32),
                cs_dev,
            )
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

    def _launch_sb_stats_scaled(
        self: Any,
        plan: Any,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float = 1.0,
    ) -> None:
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
            sb.NormSq_buf.zero_()
            _sb_mom_normsq_scaled_kernel[(triton.cdiv(sb.max_mn, block), sb.count)](
                sb.g_ptrs_dev,
                sb.M_flat,
                sb.U_flat,
                sb.m_offs_dev,
                sb.mn_dev,
                sb.NormSq_buf,
                cs,
                momentum,
                nesterov_alpha,
                NESTEROV=nesterov,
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

    orig_sb_fallback = opt._step_superbucket_fallback

    def _step_superbucket_fallback_scaled(
        self: Any,
        plan: Any,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: Any,
        nesterov_alpha: float = 1.0,
    ) -> None:
        # Temporarily view-scale grads via non-mutating replacement only on rare fallback path
        saved: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        cs = self._fused_clip_scale
        try:
            for p in plan.all_params:
                if p.grad is not None:
                    saved.append((p, p.grad))
                    p.grad = _safe_scale_tensor(p.grad, cs)
            orig_sb_fallback(
                plan, lr, wd_factor, momentum, nesterov, recorder, nesterov_alpha=nesterov_alpha
            )
        finally:
            for p, orig_g in saved:
                p.grad = orig_g

    opt._run_stats_slice = types.MethodType(_run_stats_slice_scaled, opt)
    opt._launch_sb_stats = types.MethodType(_launch_sb_stats_scaled, opt)
    opt._step_superbucket_fallback = types.MethodType(_step_superbucket_fallback_scaled, opt)


def _attach_clip_scale_to_cadamw(opt: Any, clip_scale: torch.Tensor) -> None:
    """Bind Pass-1/2 register-fused `clip_scale` read onto a `CautiousAdamW` instance."""
    import types

    from second_opt.optimizers.common import same_flat_layout

    set_native = getattr(opt, "set_fused_clip_scale", None)
    if callable(set_native):
        set_native(clip_scale)
        return

    opt._fused_clip_scale = clip_scale
    if getattr(opt, "_supports_native_clip_scale", False):
        return
    opt._fast_group_cache.clear()
    opt._ptr_cache.clear()

    @torch.no_grad()
    def _cadamw_step_scaled(self: Any, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        cs = self._fused_clip_scale
        for group_idx, group in enumerate(self.param_groups):
            params = group["params"]
            if not params:
                continue
            lr = float(group["lr"])
            beta1, beta2 = (float(group["betas"][0]), float(group["betas"][1]))
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            grp_caut = bool(group.get("cautious", True))
            grp_cwd = bool(group.get("cautious_wd", True))
            caut_cap = float(group.get("caut_cap", 2.5))
            wd_factor = 1.0 - lr * wd
            has_wd = wd > 0.0 and lr > 0.0

            # Fast steady-state cached path (validates exact param identity, ptrs, shapes, strides, dtypes)
            fast_entry = self._fast_group_cache.get(group_idx)
            if fast_entry is not None and fast_entry["n_params"] == len(params):
                f_kind = fast_entry["kind"]
                if (f_kind == "plain" and not grp_caut and not grp_cwd) or (
                    f_kind == "caut" and grp_caut
                ):
                    f_p_ids = fast_entry["p_ids"]
                    f_p_meta = fast_entry["p_meta"]
                    f_g_meta = fast_entry["g_meta"]
                    gs_raw = [p.grad for p in params]
                    if all(
                        g is not None
                        and id(p) == pid
                        and (p.data_ptr(), p.shape, p.stride(), p.dtype) == pm
                        and (g.data_ptr(), g.shape, g.stride(), g.dtype) == gm
                        for p, g, pid, pm, gm in zip(params, gs_raw, f_p_ids, f_p_meta, f_g_meta)
                    ):
                        f_states = fast_entry["states"]
                        next_step = int(f_states[0]["step"]) + 1
                        if all(int(st["step"]) == next_step - 1 for st in f_states):
                            for st in f_states:
                                st["step"] = next_step
                            dev = fast_entry["device"]
                            inv_bc1 = 1.0 / (1.0 - (beta1**next_step))
                            inv_bc2 = 1.0 / (1.0 - (beta2**next_step))
                            n_t = fast_entry["n_t"]
                            block = 1024
                            grid = (triton.cdiv(fast_entry["max_n"], block), n_t)
                            if f_kind == "plain":
                                _plain_adamw_batched_scaled_kernel[grid](
                                    fast_entry["ptrs_dev"],
                                    fast_entry["sizes_dev"],
                                    cs,
                                    n_t,
                                    beta1,
                                    beta2,
                                    inv_bc1,
                                    inv_bc2,
                                    eps,
                                    lr,
                                    wd_factor,
                                    HAS_WD=has_wd,
                                    BLOCK=block,
                                    num_warps=8,
                                )
                            else:
                                cnt_buf = self._get_cnt_buf(dev, n_t)
                                _cadamw_batched_pass1_scaled_kernel[grid](
                                    fast_entry["ptrs_dev"],
                                    fast_entry["sizes_dev"],
                                    cnt_buf,
                                    cs,
                                    n_t,
                                    beta1,
                                    beta2,
                                    inv_bc1,
                                    inv_bc2,
                                    eps,
                                    BLOCK=block,
                                    num_warps=8,
                                )
                                _cadamw_batched_pass2_scaled_kernel[grid](
                                    fast_entry["ptrs_dev"],
                                    fast_entry["sizes_dev"],
                                    cnt_buf,
                                    cs,
                                    n_t,
                                    inv_bc1,
                                    inv_bc2,
                                    eps,
                                    lr,
                                    wd_factor,
                                    caut_cap,
                                    HAS_WD=has_wd,
                                    CAUTIOUS_WD=grp_cwd,
                                    BLOCK=block,
                                    num_warps=8,
                                )
                            continue

            plain_by_dev_step: dict[
                tuple[torch.device, int],
                list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            ] = {}
            triton_caut_by_dev_step: dict[
                tuple[torch.device, int],
                list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            ] = {}

            for p in params:
                if p.grad is None:
                    continue
                g = p.grad.detach()
                if g.is_sparse:
                    raise RuntimeError("CautiousAdamW does not support sparse gradients")

                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                st["step"] = int(st["step"]) + 1
                step_t = int(st["step"])
                m = st["exp_avg"]
                v = st["exp_avg_sq"]
                inv_bc1 = 1.0 / (1.0 - (beta1**step_t))
                inv_bc2 = 1.0 / (1.0 - (beta2**step_t))

                use_caut_p = grp_caut and (p.ndim >= 2)
                use_cwd_p = grp_cwd and (p.ndim >= 2)

                can_triton_p = (
                    self.use_triton
                    and _HAS_TRITON
                    and p.is_cuda
                    and p.device == cs.device
                    and p.dtype == torch.float32
                    and g.dtype == torch.float32
                    and p.numel() > 0
                    and same_flat_layout(p, m)
                    and same_flat_layout(p, v)
                )

                if not use_caut_p and not use_cwd_p:
                    if can_triton_p:
                        g_al = self._align_grad_layout(p, g)
                        if same_flat_layout(p, g_al):
                            plain_by_dev_step.setdefault((p.device, step_t), []).append(
                                (p.data, g_al, m, v)
                            )
                            continue
                    g_f = _safe_scale_tensor(g.to(torch.float32), cs)
                    m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                    u = (m * inv_bc1) / ((v * inv_bc2).sqrt_() + eps)
                    p_f = p.data.to(torch.float32)
                    if has_wd:
                        p_f.mul_(wd_factor)
                    p_f.add_(u, alpha=-lr)
                    p.data.copy_(p_f)
                    continue

                if use_caut_p and can_triton_p:
                    g_al = self._align_grad_layout(p, g)
                    if same_flat_layout(p, g_al):
                        triton_caut_by_dev_step.setdefault((p.device, step_t), []).append(
                            (p.data, g_al, m, v)
                        )
                        continue

                # PyTorch fallback (CPU / BF16 / non-cautious CWD)
                g_f = _safe_scale_tensor(g.to(torch.float32), cs)
                m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                u = (m * inv_bc1) / ((v * inv_bc2).sqrt_() + eps)
                if use_caut_p:
                    mask = (u * g_f) > 0.0
                    phi_bar = mask.to(torch.float32).mean()
                    scale = phi_bar.clamp_min(1e-3).reciprocal().clamp_max(caut_cap)
                    u_tilde = torch.where(mask, u * scale, torch.zeros_like(u))
                else:
                    u_tilde = u
                if p.dtype == torch.float32:
                    if has_wd:
                        if use_cwd_p:
                            p.data.mul_(torch.where((u_tilde * p.data) > 0.0, wd_factor, 1.0))
                        else:
                            p.data.mul_(wd_factor)
                    p.data.add_(u_tilde, alpha=-lr)
                else:
                    p_f = p.data.to(torch.float32)
                    if has_wd:
                        if use_cwd_p:
                            p_f.mul_(torch.where((u_tilde * p_f) > 0.0, wd_factor, 1.0))
                        else:
                            p_f.mul_(wd_factor)
                    p_f.add_(u_tilde, alpha=-lr)
                    p.data.copy_(p_f)

            for (dev, step_t), items in plain_by_dev_step.items():
                n_t = len(items)
                inv_bc1 = 1.0 / (1.0 - (beta1**step_t))
                inv_bc2 = 1.0 / (1.0 - (beta2**step_t))
                ptrs_dev, sizes_dev, max_n = self._get_batched_ptr_tables(
                    group_idx * 2, dev, items
                )
                block = 1024
                grid = (triton.cdiv(max_n, block), n_t)
                _plain_adamw_batched_scaled_kernel[grid](
                    ptrs_dev,
                    sizes_dev,
                    cs,
                    n_t,
                    beta1,
                    beta2,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    lr,
                    wd_factor,
                    HAS_WD=has_wd,
                    BLOCK=block,
                    num_warps=8,
                )
                if (
                    not grp_caut
                    and not grp_cwd
                    and n_t == len(params)
                    and len(plain_by_dev_step) == 1
                    and not triton_caut_by_dev_step
                    and all(
                        p.grad is not None and it[1].data_ptr() == p.grad.data_ptr()
                        for p, it in zip(params, items)
                    )
                ):
                    self._fast_group_cache[group_idx] = {
                        "kind": "plain",
                        "device": dev,
                        "n_params": len(params),
                        "n_t": n_t,
                        "ptrs_dev": ptrs_dev,
                        "sizes_dev": sizes_dev,
                        "max_n": max_n,
                        "states": [self.state[p] for p in params],
                        "p_ids": tuple(id(p) for p in params),
                        "p_meta": tuple((p.data_ptr(), p.shape, p.stride(), p.dtype) for p in params),
                        "g_meta": tuple((it[1].data_ptr(), it[1].shape, it[1].stride(), it[1].dtype) for it in items),
                    }

            for (dev, step_t), items in triton_caut_by_dev_step.items():
                n_t = len(items)
                inv_bc1 = 1.0 / (1.0 - (beta1**step_t))
                inv_bc2 = 1.0 / (1.0 - (beta2**step_t))
                ptrs_dev, sizes_dev, max_n = self._get_batched_ptr_tables(
                    group_idx * 2 + 1, dev, items
                )
                cnt_buf = self._get_cnt_buf(dev, n_t)
                block = 1024
                grid = (triton.cdiv(max_n, block), n_t)
                _cadamw_batched_pass1_scaled_kernel[grid](
                    ptrs_dev,
                    sizes_dev,
                    cnt_buf,
                    cs,
                    n_t,
                    beta1,
                    beta2,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    BLOCK=block,
                    num_warps=8,
                )
                _cadamw_batched_pass2_scaled_kernel[grid](
                    ptrs_dev,
                    sizes_dev,
                    cnt_buf,
                    cs,
                    n_t,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    lr,
                    wd_factor,
                    caut_cap,
                    HAS_WD=has_wd,
                    CAUTIOUS_WD=grp_cwd,
                    BLOCK=block,
                    num_warps=8,
                )
                if (
                    grp_caut
                    and n_t == len(params)
                    and len(triton_caut_by_dev_step) == 1
                    and not plain_by_dev_step
                    and all(
                        p.grad is not None and it[1].data_ptr() == p.grad.data_ptr()
                        for p, it in zip(params, items)
                    )
                ):
                    self._fast_group_cache[group_idx] = {
                        "kind": "caut",
                        "device": dev,
                        "n_params": len(params),
                        "n_t": n_t,
                        "ptrs_dev": ptrs_dev,
                        "sizes_dev": sizes_dev,
                        "max_n": max_n,
                        "states": [self.state[p] for p in params],
                        "p_ids": tuple(id(p) for p in params),
                        "p_meta": tuple((p.data_ptr(), p.shape, p.stride(), p.dtype) for p in params),
                        "g_meta": tuple((it[1].data_ptr(), it[1].shape, it[1].stride(), it[1].dtype) for it in items),
                    }

        return loss

    opt.step = types.MethodType(_cadamw_step_scaled, opt)


def _attach_clip_scale_to_okls(opt: Any, clip_scale: torch.Tensor) -> None:
    """Bind Pass-1 register-fused `clip_scale` read onto an `OKLSOptimizer` instance.

    Delegates directly to upstream `OKLSOptimizer.set_fused_clip_scale` when available
    (preventing `clip_scale**2` double-scaling on fallback paths and avoiding global
    `torch._foreach_copy_` monkeypatching during dual-stream execution).
    """
    import types

    set_native = getattr(opt, "set_fused_clip_scale", None)
    if callable(set_native):
        set_native(clip_scale)
        return

    opt._fused_clip_scale = clip_scale
    opt._okls_grad_scalers = {}
    orig_step = opt.step

    # Intercept only OKLS's own plan grad-copy without modifying `b300_400m_scratch/`
    @torch.no_grad()
    def _okls_step_scaled(self: Any, closure: Any = None) -> dict[str, float]:
        # Build/inspect plans so we know exact `all_G_views` identities
        can_unify, non_empty_groups = self._can_use_unified_plan()
        plan_specs = (
            [(0, non_empty_groups)] if can_unify else [(g_idx, [g_idx]) for g_idx in non_empty_groups]
        )
        known_g_views: dict[int, _CachedOKLSGradStackScaler] = {}
        for plan_key, grp_indices in plan_specs:
            plan = self._get_or_build_plan(plan_key, grp_indices)
            scaler = self._okls_grad_scalers.get(plan_key)
            if scaler is None:
                scaler = _CachedOKLSGradStackScaler(self._fused_clip_scale)
                self._okls_grad_scalers[plan_key] = scaler
            known_g_views[id(plan.all_G_views)] = scaler

        # Fast-path hook: if `torch._foreach_copy_` targets OKLS's `all_G_views`, fuse `* clip_scale`
        orig_foreach_copy = torch._foreach_copy_
        did_fused_copy = [False]

        def _intercept_foreach_copy(dst_list: Any, src_list: Any, *args: Any, **kwargs: Any) -> Any:
            scaler = known_g_views.get(id(dst_list))
            if scaler is not None and not args and not kwargs:
                did_fused_copy[0] = True
                scaler.stack_and_scale(dst_list, src_list)
                return None
            return orig_foreach_copy(dst_list, src_list, *args, **kwargs)

        torch._foreach_copy_ = _intercept_foreach_copy  # type: ignore[assignment]
        try:
            # Handle rare CPU / partial-grad fallback where `_stack_grads_fp32` is used instead
            if not all(
                p.grad is not None and p.is_cuda
                for g in self.param_groups
                for p in g["params"]
            ):
                torch._foreach_copy_ = orig_foreach_copy  # type: ignore[assignment]
                saved: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
                cs = self._fused_clip_scale
                try:
                    for g in self.param_groups:
                        for p in g["params"]:
                            if p.grad is not None:
                                saved.append((p, p.grad))
                                p.grad = _safe_scale_tensor(p.grad, cs)
                    return orig_step(closure=closure)
                finally:
                    for p, orig_g in saved:
                        p.grad = orig_g
            return orig_step(closure=closure)
        finally:
            torch._foreach_copy_ = orig_foreach_copy  # type: ignore[assignment]

    opt.step = types.MethodType(_okls_step_scaled, opt)


def attach_clip_scale_to_optimizer(
    optimizer: Any,
    zclip_or_scale: Any,
) -> bool:
    """Attach a static 0-D `clip_scale` GPU buffer to a `HybridOptimizer` or sub-optimizer tree.

    Accepts either a lab or native `FusedGPUZClip` (any object exposing a Tensor `.clip_scale`),
    a raw 0-D `torch.Tensor`, or `None` (to detach). Inspects ALL leaf optimizers across the
    tree before binding:
      - If 100% of leaf optimizers support fused Pass-1 `clip_scale` (via native
        `set_fused_clip_scale` or `MuonOptimizer`/`CautiousAdamW`/`OKLSOptimizer`), binds every
        leaf, sets `zclip.apply_scale = False` (preventing double-clipping), and returns `True`.
      - If ANY leaf is unsupported (e.g., plain `torch.optim.SGD`/`AdamW`) or `clip_scale is None`,
        clears native fused bindings on all leaves, sets `zclip.apply_scale = True` (preventing
        unclipped leaves), and returns `False`.
    """
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.optimizers.muon import MuonOptimizer
    from second_opt.optimizers.okls import OKLSOptimizer

    if zclip_or_scale is None:
        zclip: Any = None
        clip_scale: torch.Tensor | None = None
    elif isinstance(zclip_or_scale, torch.Tensor):
        zclip = None
        clip_scale = zclip_or_scale
    else:
        cs = getattr(zclip_or_scale, "clip_scale", None)
        if not isinstance(cs, torch.Tensor):
            raise TypeError(
                "zclip_or_scale must be a FusedGPUZClip exposing a Tensor `.clip_scale`, "
                f"a torch.Tensor, or None; got {type(zclip_or_scale).__name__}"
            )
        zclip = zclip_or_scale
        clip_scale = cs

    if clip_scale is not None and clip_scale.numel() != 1:
        raise ValueError(
            f"clip_scale must be a 1-element scalar tensor, got shape {tuple(clip_scale.shape)}"
        )

    leaves: list[Any] = []
    visited: set[int] = set()
    _CHILD_ATTRS = (
        "matrix_opt",
        "aux_opt",
        "attn_opt",
        "mlp_opt",
        "aux_conv_opt",
        "pre_aux_conv_opt",
        "post_aux_conv_opt",
        "expert_opt",
        "base_opt",
        "aux_adam_opt",
        "adam_opt",
    )

    def _collect(obj: Any) -> None:
        if obj is None or id(obj) in visited:
            return
        visited.add(id(obj))
        children: list[Any] = []
        for attr in _CHILD_ATTRS:
            sub = getattr(obj, attr, None)
            if sub is not None and id(sub) != id(obj):
                children.append(sub)
        for sub in getattr(obj, "sub_optimizers", []) or []:
            if sub is not None and id(sub) != id(obj):
                children.append(sub)
        if children:
            for ch in children:
                _collect(ch)
        else:
            leaves.append(obj)

    _collect(optimizer)

    def _clear_leaf(leaf: Any) -> None:
        fn = getattr(leaf, "set_fused_clip_scale", None)
        if callable(fn):
            fn(None)
        elif hasattr(leaf, "_fused_clip_scale"):
            leaf._fused_clip_scale = None

    if clip_scale is None:
        for leaf in leaves:
            _clear_leaf(leaf)
        if zclip is not None and hasattr(zclip, "apply_scale"):
            zclip.apply_scale = True
        return False

    def _is_leaf_supported(leaf: Any) -> bool:
        return callable(getattr(leaf, "set_fused_clip_scale", None)) or isinstance(
            leaf, (MuonOptimizer, CautiousAdamW, OKLSOptimizer)
        )

    all_supported = bool(leaves) and all(_is_leaf_supported(leaf) for leaf in leaves)
    if not all_supported:
        for leaf in leaves:
            _clear_leaf(leaf)
        if zclip is not None and hasattr(zclip, "apply_scale"):
            zclip.apply_scale = True
        return False

    for leaf in leaves:
        fn = getattr(leaf, "set_fused_clip_scale", None)
        if callable(fn):
            fn(clip_scale)
        elif isinstance(leaf, MuonOptimizer):
            _attach_clip_scale_to_muon(leaf, clip_scale)
        elif isinstance(leaf, CautiousAdamW):
            _attach_clip_scale_to_cadamw(leaf, clip_scale)
        elif isinstance(leaf, OKLSOptimizer):
            _attach_clip_scale_to_okls(leaf, clip_scale)

    if zclip is not None and hasattr(zclip, "apply_scale"):
        zclip.apply_scale = False
    return True


__all__ = [
    "FusedGPUZClip",
    "okls_stack_grads_scaled",
    "attach_clip_scale_to_optimizer",
]
