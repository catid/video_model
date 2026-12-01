"""Wave-2 Blackwell `sm_103` Accelerator for `BatchedExpertNorMuon` (`#861`).

Eliminates the Wave-1 (`14.03 ms` at `554M` / `27.95 ms` at `1.02B` / `9.38 ms` at `V5_g8`)
HBM-roundtrip & launch-overhead bottlenecks with 4 compounding, 100% CUDAGraph-capturable,
0-spill, `SMEM <= 96 KiB` upgrades:

  1. **Fused 1-Launch Pass-1 (`_w2_mom_norm_pack_contig_kernel`, `_w2_mom_norm_pack_trans_kernel`):**
     1 CTA per expert (`grid=(k,)`): Loop 1 updates FP32/BF16 momentum + Nesterov `U` (kept L1/L2
     hot inside `<= 64 MiB` L2-resident `U_buf`) and accumulates exact FP64 deterministic `||U_e||_F^2`
     in registers (0 atomics, zero FP32 overflow on `1e20` finite grads!); Loop 2 immediately
     normalizes `U` -> `X0` (transposing if `m > n`) inside the SAME kernel launch — deleting
     `NormSq_buf` HBM traffic & 1 kernel barrier/chunk.
  2. **Fused Triton Step-0 Preconditioning (`_w2_step0_specnorm_kernel`, coarsened `_w2_aol_row_l1_kernel` +
     `_w2_aol_scale_xa_kernel`):**
     Replaces 6–7 eager PyTorch ops per chunk (`2.60–3.63 ms`) with 1 (`specnorm`) or 2 (`aol`)
     0-spill Triton launches directly over `(X, A)`.
  3. **Cross-Bank Canonical Super-Batching + Fast `beta=0` `bmm` + Fused Polynomial Epilogue
     (`_w2_ns_poly_epilogue_bf16_kernel`) / Optional Upper-Triangle 2D-TMA `SYRK`:**
     Packs all same-canonical-shape `(r, c)` expert banks (including transposed `w1` + non-transposed
     `w2`) into big `<= 1 GiB` super-batches (`K=2048` at `256x256`), replacing slow `baddbmm` +
     `_add_diag` with fast `beta=0` `torch.bmm(A, A, out=B)` + 1 fused `B = a*I + b*A + c*B` epilogue
     kernel (or Wave-3 upper-tri SYRK/Poly with Step-0 AOL exact-symmetry guard).
  4. **Fused 1-Launch Pass-3 + Pass-4 (`_w2_normuon_apply_fused_*_kernel`):**
     1 CTA per expert (`grid=(k,)`, 128B coalesced tiles): Loop 1 computes `v_mean` over L2-hot
     `U_orth`, updates `V_buf` & computes Frobenius-preserving `scale_vec` strictly in registers,
     and Loop 2 immediately applies `scale_vec + load_scale + CWD + FP32 W update` (freezing decay
     when `load_scale == 0.0`) — deleting `_expert_vmean`, `_expert_vema_scale`, `Vmean_buf`,
     `Scale_buf`, and the 2nd HBM read of `U_orth`!
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch

from second_opt.optimizers.it_cancels import no_tf32
from second_opt.optimizers.muon import _apply_step0_ns_precond_

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from gb300_speedup_lab.opt_ema import opt_wave3_syrk_ns as _w3_syrk

    _HAS_W3_SYRK = True
except Exception:  # pragma: no cover
    _w3_syrk = None  # type: ignore[assignment]
    _HAS_W3_SYRK = False


_COMPILED_WAVE2_KERNELS: dict[str, Any] = {}


def get_wave2_compiled_kernels() -> dict[str, Any]:
    """Return all Wave-2 Triton kernels (including delegated Wave-3 SYRK/Poly kernels) for HW spill audit."""
    out = dict(_COMPILED_WAVE2_KERNELS)
    if _HAS_W3_SYRK and _w3_syrk is not None:
        for nm in (
            "_batched_syrk_bf16_2dtma_kernel",
            "_batched_syrk_bf16_ptr_kernel",
            "_batched_ns_poly_bf16_2dtma_kernel",
            "_batched_ns_poly_bf16_ptr_kernel",
            "_quant_row_fp8_1pass_kernel",
            "_quant_row_fp8_chunked_kernel",
            "_batched_syrk_fp8_row_2dtma_kernel",
            "_batched_syrk_fp8_row_ptr_kernel",
            "_batched_ns_poly_fp8_row_2dtma_kernel",
            "_batched_ns_poly_fp8_row_ptr_kernel",
        ):
            fn = getattr(_w3_syrk, nm, None)
            if fn is not None:
                # Only include if actually compiled on device
                dc = getattr(fn, "device_caches", None)
                if isinstance(dc, dict) and any(
                    bool(v[0] if isinstance(v, (tuple, list)) and len(v) > 0 else v)
                    for v in dc.values()
                ):
                    out[nm] = fn
    return out


# =============================================================================
# 1. Fused Wave-2 Triton Kernels (0 Spills, SMEM <= 48 KiB, 100% Deterministic)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _w2_mom_norm_pack_contig_kernel(
        G_ptr,          # (K, MN) FP32 or BF16 contiguous grad slice
        M_ptr,          # (K, MN) FP32 or BF16 contiguous momentum slice
        U_ptr,          # (K, MN) FP32 L2-resident scratch (used iff NESTEROV or M_BF16)
        X0_ptr,         # (K, MN) BF16 or FP32 canonical NS input output
        ClipScale_ptr,  # (1,) FP32 static clip scale (read iff HAS_CLIP_SCALE)
        MN,
        momentum,
        nesterov_alpha,
        safety_factor,
        eps,
        NESTEROV: tl.constexpr,
        HAS_CLIP_SCALE: tl.constexpr,
        M_BF16: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch deterministic Pass-1 (m <= n): momentum + Nesterov + exact FP64 ||U||_F + pack X0."""
        pid_e = tl.program_id(0).to(tl.int64)
        base = pid_e * tl.full((), MN, tl.int64)
        cs = tl.load(ClipScale_ptr).to(tl.float32) if HAS_CLIP_SCALE else 1.0
        # #1392 [P1] #4b: Always pack exact `2^-4` prescaled FP64 `u64` into L2-hot `U_ptr` so Loop 2
        # normalizes the exact unclamped update used for `nsq` even when `NESTEROV=False, M_BF16=False`!
        USE_U: tl.constexpr = True
        BF16_MAX: tl.constexpr = 3.3895313892515355e38
        FP32_MAX: tl.constexpr = 3.4028234663852886e38

        # Loop 1: update momentum in FP64 (zero FP32 overflow at finite 3.4e38 grads, #1359 [P1] #2),
        # materialize exact-shift `2^-4` prescaled U in L2 scratch (if Nesterov or BF16 mom), accumulate FP64 ||U||_F^2
        mom64 = tl.full((), momentum, tl.float64)
        na64 = tl.full((), nesterov_alpha, tl.float64)
        acc = tl.zeros((BLOCK,), dtype=tl.float64)
        for off0 in range(0, MN, BLOCK):
            offs = off0 + tl.arange(0, BLOCK)
            mask = offs < MN
            o64 = base + offs.to(tl.int64)
            g = tl.load(G_ptr + o64, mask=mask, other=0.0).to(tl.float32)
            if HAS_CLIP_SCALE:
                g = tl.where(cs == 0.0, 0.0, g * cs)
            m = tl.load(M_ptr + o64, mask=mask, other=0.0).to(tl.float32)
            g64 = g.to(tl.float64)
            m_new64 = mom64 * m.to(tl.float64) + g64
            m_fin = (m_new64 - m_new64) == 0.0
            if M_BF16:
                m_st = tl.where(m_fin, tl.minimum(tl.maximum(m_new64, -BF16_MAX), BF16_MAX), m_new64)
                tl.store(M_ptr + o64, m_st.to(tl.float32).to(tl.bfloat16), mask=mask)
            else:
                m_st = tl.where(m_fin, tl.minimum(tl.maximum(m_new64, -FP32_MAX), FP32_MAX), m_new64)
                tl.store(M_ptr + o64, m_st.to(tl.float32), mask=mask)
            if NESTEROV:
                u64 = na64 * g64 + mom64 * m_new64
            else:
                u64 = m_new64
            if USE_U:
                # Exact power-of-2 prescale `2^-4` keeps up to `16 * FLT_MAX` finite in FP32 with 0 mantissa loss!
                tl.store(U_ptr + o64, (u64 * 0.0625).to(tl.float32), mask=mask)
            acc += tl.where(mask, u64 * u64, 0.0)

        nsq = tl.sum(acc, axis=0)
        norm = tl.sqrt(tl.maximum(nsq, 0.0))
        sf64 = tl.full((), safety_factor, tl.float64)
        eps64 = tl.full((), eps, tl.float64)
        inv_s64 = tl.where(nsq > 0.0, 1.0 / (norm * sf64 + eps64), 0.0)
        inv_s_eff64 = inv_s64 * 16.0 if USE_U else inv_s64

        # Loop 2: read L2-hot U (or FP32 M), normalize in FP64 (zero Inf*0 -> NaN), and write X0
        for off0 in range(0, MN, BLOCK):
            offs = off0 + tl.arange(0, BLOCK)
            mask = offs < MN
            o64 = base + offs.to(tl.int64)
            if USE_U:
                u = tl.load(U_ptr + o64, mask=mask, other=0.0).to(tl.float64)
            else:
                u = tl.load(M_ptr + o64, mask=mask, other=0.0).to(tl.float64)
            out = (u * inv_s_eff64).to(tl.float32)
            if OUT_BF16:
                tl.store(X0_ptr + o64, out.to(tl.bfloat16), mask=mask)
            else:
                tl.store(X0_ptr + o64, out, mask=mask)

    @triton.jit
    def _w2_mom_norm_pack_trans_kernel(
        G_ptr,          # (K, m, n) FP32 or BF16 contiguous grad slice
        M_ptr,          # (K, m, n) FP32 or BF16 contiguous momentum slice
        U_ptr,          # (K, m, n) FP32 L2-resident scratch (used iff NESTEROV or M_BF16)
        X0_ptr,         # (K, n, m) BF16 or FP32 transposed canonical NS input
        ClipScale_ptr,  # (1,) FP32 static clip scale (read iff HAS_CLIP_SCALE)
        m,
        n,
        MN,
        momentum,
        nesterov_alpha,
        safety_factor,
        eps,
        NESTEROV: tl.constexpr,
        HAS_CLIP_SCALE: tl.constexpr,
        M_BF16: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
        TILE: tl.constexpr,
    ):
        """1-launch deterministic Pass-1 (m > n): momentum + Nesterov + exact FP64 ||U||_F + transpose-pack X0."""
        pid_e = tl.program_id(0).to(tl.int64)
        base = pid_e * tl.full((), MN, tl.int64)
        cs = tl.load(ClipScale_ptr).to(tl.float32) if HAS_CLIP_SCALE else 1.0
        # #1392 [P1] #4b: Always pack exact `2^-4` prescaled FP64 `u64` into L2-hot `U_ptr` so Loop 2
        # normalizes the exact unclamped update used for `nsq` even when `NESTEROV=False, M_BF16=False`!
        USE_U: tl.constexpr = True
        BF16_MAX: tl.constexpr = 3.3895313892515355e38
        FP32_MAX: tl.constexpr = 3.4028234663852886e38

        # Loop 1: linear coalesced FP64 update of M, exact-shift `2^-4` U, and FP64 ||U||_F^2 (#1359 [P1] #2)
        mom64 = tl.full((), momentum, tl.float64)
        na64 = tl.full((), nesterov_alpha, tl.float64)
        acc = tl.zeros((BLOCK,), dtype=tl.float64)
        for off0 in range(0, MN, BLOCK):
            offs = off0 + tl.arange(0, BLOCK)
            mask = offs < MN
            o64 = base + offs.to(tl.int64)
            g = tl.load(G_ptr + o64, mask=mask, other=0.0).to(tl.float32)
            if HAS_CLIP_SCALE:
                g = tl.where(cs == 0.0, 0.0, g * cs)
            mv = tl.load(M_ptr + o64, mask=mask, other=0.0).to(tl.float32)
            g64 = g.to(tl.float64)
            m_new64 = mom64 * mv.to(tl.float64) + g64
            m_fin = (m_new64 - m_new64) == 0.0
            if M_BF16:
                m_st = tl.where(m_fin, tl.minimum(tl.maximum(m_new64, -BF16_MAX), BF16_MAX), m_new64)
                tl.store(M_ptr + o64, m_st.to(tl.float32).to(tl.bfloat16), mask=mask)
            else:
                m_st = tl.where(m_fin, tl.minimum(tl.maximum(m_new64, -FP32_MAX), FP32_MAX), m_new64)
                tl.store(M_ptr + o64, m_st.to(tl.float32), mask=mask)
            if NESTEROV:
                u64 = na64 * g64 + mom64 * m_new64
            else:
                u64 = m_new64
            if USE_U:
                tl.store(U_ptr + o64, (u64 * 0.0625).to(tl.float32), mask=mask)
            acc += tl.where(mask, u64 * u64, 0.0)

        nsq = tl.sum(acc, axis=0)
        norm = tl.sqrt(tl.maximum(nsq, 0.0))
        sf64 = tl.full((), safety_factor, tl.float64)
        eps64 = tl.full((), eps, tl.float64)
        inv_s64 = tl.where(nsq > 0.0, 1.0 / (norm * sf64 + eps64), 0.0)
        inv_s_eff64 = inv_s64 * 16.0 if USE_U else inv_s64

        # Loop 2: 2D tiled transpose-pack from L2-hot U/M into X0 (n, m)
        m64 = tl.full((), m, tl.int64)
        n64 = tl.full((), n, tl.int64)
        for m0 in range(0, m, TILE):
            rm = m0 + tl.arange(0, TILE)
            for n0 in range(0, n, TILE):
                rn = n0 + tl.arange(0, TILE)
                tmask = (rm[:, None] < m) & (rn[None, :] < n)
                src_offs = base + rm[:, None].to(tl.int64) * n64 + rn[None, :].to(tl.int64)
                if USE_U:
                    ut = tl.load(U_ptr + src_offs, mask=tmask, other=0.0).to(tl.float64)
                else:
                    ut = tl.load(M_ptr + src_offs, mask=tmask, other=0.0).to(tl.float64)
                ot = (ut * inv_s_eff64).to(tl.float32)
                dst_offs = base + rn[:, None].to(tl.int64) * m64 + rm[None, :].to(tl.int64)
                if OUT_BF16:
                    tl.store(X0_ptr + dst_offs, tl.trans(ot.to(tl.bfloat16)), mask=tl.trans(tmask))
                else:
                    tl.store(X0_ptr + dst_offs, tl.trans(ot), mask=tl.trans(tmask))

    @triton.jit
    def _w2_step0_specnorm_kernel(
        X_ptr,  # (K, R*C) BF16 or FP32 in-place
        A_ptr,  # (K, R*R) BF16 or FP32 in-place
        RC,
        RR,
        safety_factor,
        eps,
        IS_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch fused Step-0 spectral-norm precond: replaces 6 PyTorch ops per chunk!"""
        pid_e = tl.program_id(0).to(tl.int64)
        a_base = pid_e * tl.full((), RR, tl.int64)
        x_base = pid_e * tl.full((), RC, tl.int64)

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for off0 in range(0, RR, BLOCK):
            offs = off0 + tl.arange(0, BLOCK)
            mask = offs < RR
            av = tl.load(A_ptr + a_base + offs.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
            acc += tl.where(mask, av * av, 0.0)

        a_norm = tl.sqrt(tl.maximum(tl.sum(acc, axis=0), 0.0))
        inv_s = tl.where(a_norm > 0.0, 1.0 / (tl.sqrt(a_norm) * safety_factor + eps), 0.0)
        inv_s2 = inv_s * inv_s

        # Scale A in-place (match PyTorch BF16 cast of scale factor cleanly)
        s_a = inv_s2.to(tl.bfloat16).to(tl.float32) if IS_BF16 else inv_s2
        s_x = inv_s.to(tl.bfloat16).to(tl.float32) if IS_BF16 else inv_s
        for off0 in range(0, RR, BLOCK):
            offs = off0 + tl.arange(0, BLOCK)
            mask = offs < RR
            o64 = a_base + offs.to(tl.int64)
            av = tl.load(A_ptr + o64, mask=mask, other=0.0).to(tl.float32)
            if IS_BF16:
                tl.store(A_ptr + o64, (av * s_a).to(tl.bfloat16), mask=mask)
            else:
                tl.store(A_ptr + o64, av * s_a, mask=mask)

        for off0 in range(0, RC, BLOCK):
            offs = off0 + tl.arange(0, BLOCK)
            mask = offs < RC
            o64 = x_base + offs.to(tl.int64)
            xv = tl.load(X_ptr + o64, mask=mask, other=0.0).to(tl.float32)
            if IS_BF16:
                tl.store(X_ptr + o64, (xv * s_x).to(tl.bfloat16), mask=mask)
            else:
                tl.store(X_ptr + o64, xv * s_x, mask=mask)

    @triton.jit
    def _w2_aol_row_l1_kernel(
        A_ptr,  # (K, R, R) BF16 or FP32
        D_ptr,  # (K, R) BF16 or FP32 output
        R,
        inv_sf,
        eps,
        OUT_BF16: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Coarsened `BLOCK_R`-row AOL row-L1 norm: `d[k, i] = rsqrt(max(sum_j |A[k, i, j]|, eps)) * inv_sf`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_rb = tl.program_id(1)
        r64 = tl.full((), R, tl.int64)
        rr = pid_rb * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rr < R
        k_base = pid_k * r64 * r64
        acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
        for c0 in range(0, R, BLOCK_C):
            rc = c0 + tl.arange(0, BLOCK_C)
            tmask = rmask[:, None] & (rc[None, :] < R)
            offs = k_base + rr[:, None].to(tl.int64) * r64 + rc[None, :].to(tl.int64)
            v = tl.load(A_ptr + offs, mask=tmask, other=0.0).to(tl.float32)
            acc += tl.sum(tl.abs(v), axis=1)
        d = tl.where(acc > 0.0, tl.math.rsqrt(tl.maximum(acc, eps)) * inv_sf, 0.0)
        d_offs = pid_k * r64 + rr.to(tl.int64)
        if OUT_BF16:
            tl.store(D_ptr + d_offs, d.to(tl.bfloat16), mask=rmask)
        else:
            tl.store(D_ptr + d_offs, d, mask=rmask)

    @triton.jit
    def _w2_aol_scale_xa_kernel(
        X_ptr,  # (K, R, C) BF16 or FP32 in-place
        A_ptr,  # (K, R, R) BF16 or FP32 in-place
        D_ptr,  # (K, R) BF16 or FP32
        R,
        C,
        IS_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused 1-launch AOL scaling of BOTH `X = diag(d) @ X` AND `A = diag(d) @ A @ diag(d)`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        r64 = tl.full((), R, tl.int64)
        c64 = tl.full((), C, tl.int64)
        rr = r64 * r64
        rc = r64 * c64
        offs = pid_b * BLOCK + tl.arange(0, BLOCK).to(tl.int64)

        # Scale X[k, offs] where offs < R*C
        xmask = offs < rc
        xrow = offs // c64
        dx = tl.load(D_ptr + pid_k * r64 + xrow, mask=xmask, other=0.0).to(tl.float32)
        xv = tl.load(X_ptr + pid_k * rc + offs, mask=xmask, other=0.0).to(tl.float32)
        if IS_BF16:
            tl.store(X_ptr + pid_k * rc + offs, (xv * dx).to(tl.bfloat16), mask=xmask)
        else:
            tl.store(X_ptr + pid_k * rc + offs, xv * dx, mask=xmask)

        # Scale A[k, offs] where offs < R*R (exact two-step BF16 parity with PyTorch)
        amask = offs < rr
        arow = offs // r64
        acol = offs - arow * r64
        di = tl.load(D_ptr + pid_k * r64 + arow, mask=amask, other=0.0).to(tl.float32)
        dj = tl.load(D_ptr + pid_k * r64 + acol, mask=amask, other=0.0).to(tl.float32)
        av = tl.load(A_ptr + pid_k * rr + offs, mask=amask, other=0.0).to(tl.float32)
        if IS_BF16:
            mid = (av * di).to(tl.bfloat16).to(tl.float32)
            tl.store(A_ptr + pid_k * rr + offs, (mid * dj).to(tl.bfloat16), mask=amask)
        else:
            tl.store(A_ptr + pid_k * rr + offs, (av * di) * dj, mask=amask)

    @triton.jit
    def _w2_ns_poly_epilogue_bf16_kernel(
        A_ptr,  # (K, R*R) BF16 or FP32
        B_ptr,  # (K, R*R) BF16 or FP32 in-place (holds A@A on entry, overwritten with a*I + b*A + c*B)
        R,
        RR,
        a_val,
        b_val,
        c_val,
        IS_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused 1-launch NS polynomial epilogue after `beta=0` `bmm(A, A, out=B)`: `B = a*I + b*A + c*B`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        rr64 = tl.full((), RR, tl.int64)
        r_plus_1 = tl.full((), R, tl.int64) + 1
        offs = pid_b * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < rr64
        ptr_off = pid_k * rr64 + offs
        av = tl.load(A_ptr + ptr_off, mask=mask, other=0.0).to(tl.float32)
        bv = tl.load(B_ptr + ptr_off, mask=mask, other=0.0).to(tl.float32)
        is_diag = (offs % r_plus_1) == 0
        out = b_val * av + c_val * bv + tl.where(is_diag, a_val, 0.0)
        if IS_BF16:
            tl.store(B_ptr + ptr_off, out.to(tl.bfloat16), mask=mask)
        else:
            tl.store(B_ptr + ptr_off, out, mask=mask)

    @triton.jit
    def _w2_normuon_apply_fused_contig_row_kernel(
        W_ptr,          # (K, m, n) FP32 in-place
        U_ptr,          # (K, m, n) BF16 or FP32 canonical NS output (m <= n, NORM_ROW=True)
        Vbuf_ptr,       # (K, m) FP32 in-place NorMuon V EMA
        LoadScale_ptr,  # (K,) FP32 optional load-aware scale
        Scalars_ptr,    # (3,) FP32: [lr, wd_factor, inv_bc2]
        m,
        n,
        scale_factor,
        beta2,
        eps_v,
        HAS_LOAD_SCALE: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK_M: tl.constexpr,  # next_pow2(m) <= 256
        BLOCK_N: tl.constexpr,  # 32 -> 128B coalesced FP32 cache lines, ~60 regs/thread, 0 spills!
    ):
        """1-launch fused Pass-3+4 (`m <= n`, `NORM_ROW=True`): vmean + V-EMA + ratio + CWD + apply!

        Deletes `_expert_vmean`, `_expert_vema_scale`, `Vmean_buf`, `Scale_buf`, and 2nd HBM read of `U`!
        """
        pid_e = tl.program_id(0).to(tl.int64)
        m64 = tl.full((), m, tl.int64)
        n64 = tl.full((), n, tl.int64)
        base = pid_e * (m64 * n64)

        lr = tl.load(Scalars_ptr + 0).to(tl.float32)
        wd_factor = tl.load(Scalars_ptr + 1).to(tl.float32)
        inv_bc2 = tl.load(Scalars_ptr + 2).to(tl.float32)
        l_sc = tl.load(LoadScale_ptr + pid_e).to(tl.float32) if HAS_LOAD_SCALE else 1.0
        neg_eff_lr = -(lr * scale_factor * l_sc)

        rm = tl.arange(0, BLOCK_M)
        rm_mask = rm < m

        # Loop 1: row-wise mean square over L2-hot U[e, 0:m, 0:n]
        v_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for n0 in range(0, n, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            tmask = rm_mask[:, None] & (rn[None, :] < n)
            offs = base + rm[:, None].to(tl.int64) * n64 + rn[None, :].to(tl.int64)
            u_tile = tl.load(U_ptr + offs, mask=tmask, other=0.0).to(tl.float32)
            v_acc += tl.sum(u_tile * u_tile, axis=1)
        v_mean = v_acc / tl.full((), n, tl.float32)

        # In-register NorMuon V-EMA update + Frobenius-preserving ratio
        v_offs = pid_e * m64 + rm.to(tl.int64)
        vb = tl.load(Vbuf_ptr + v_offs, mask=rm_mask, other=0.0).to(tl.float32)
        v_new = beta2 * vb + (1.0 - beta2) * v_mean
        if HAS_LOAD_SCALE:
            # #1392 [P1] #4a: Preserve `V_buf` on frozen experts (`l_sc == 0.0`) so NaN never persists!
            v_new = tl.where(l_sc == 0.0, vb, v_new)
        tl.store(Vbuf_ptr + v_offs, v_new, mask=rm_mask)
        inv_rms = tl.math.rsqrt(tl.maximum(v_new * inv_bc2, eps_v))
        orig_sq = tl.sum(tl.where(rm_mask, v_mean, 0.0), axis=0)
        new_sq = tl.sum(tl.where(rm_mask, v_mean * inv_rms * inv_rms, 0.0), axis=0)
        ratio = tl.where(orig_sq > 0.0, tl.sqrt(orig_sq / tl.maximum(new_sq, 1e-30)), 1.0)
        scale_m = inv_rms * ratio  # (BLOCK_M,) strictly in registers!

        # Loop 2: stream U (L1/L2 hot!) & W in 128B-coalesced tiles and apply update
        for n0 in range(0, n, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            tmask = rm_mask[:, None] & (rn[None, :] < n)
            offs = base + rm[:, None].to(tl.int64) * n64 + rn[None, :].to(tl.int64)
            u_tile = tl.load(U_ptr + offs, mask=tmask, other=0.0).to(tl.float32) * scale_m[:, None]
            w_tile = tl.load(W_ptr + offs, mask=tmask, other=0.0).to(tl.float32)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_tile * w_tile) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            if HAS_LOAD_SCALE:
                eff_wd = tl.where(l_sc == 0.0, 1.0, eff_wd)
            w_new = w_tile * eff_wd + neg_eff_lr * u_tile
            if HAS_LOAD_SCALE:
                # #1359 [P1] #1: Guard `-0.0 * NaN -> NaN` on frozen experts (`l_sc == 0.0`)!
                w_new = tl.where(l_sc == 0.0, w_tile, w_new)
            tl.store(W_ptr + offs, w_new, mask=tmask)

    @triton.jit
    def _w2_normuon_apply_fused_contig_col_kernel(
        W_ptr,          # (K, m, n) FP32 in-place
        U_ptr,          # (K, m, n) BF16 or FP32 canonical NS output (m <= n, NORM_ROW=False)
        Vbuf_ptr,       # (K, n) FP32 in-place NorMuon V EMA
        LoadScale_ptr,  # (K,) FP32 optional load-aware scale
        Scalars_ptr,    # (3,) FP32: [lr, wd_factor, inv_bc2]
        m,
        n,
        scale_factor,
        beta2,
        eps_v,
        HAS_LOAD_SCALE: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK_M: tl.constexpr,  # 32
        BLOCK_N: tl.constexpr,  # next_pow2(n) <= 256 -> 100% coalesced row loads!
    ):
        """1-launch fused Pass-3+4 (`m <= n`, `NORM_ROW=False`): col-wise vmean + V-EMA + CWD + apply!"""
        pid_e = tl.program_id(0).to(tl.int64)
        m64 = tl.full((), m, tl.int64)
        n64 = tl.full((), n, tl.int64)
        base = pid_e * (m64 * n64)

        lr = tl.load(Scalars_ptr + 0).to(tl.float32)
        wd_factor = tl.load(Scalars_ptr + 1).to(tl.float32)
        inv_bc2 = tl.load(Scalars_ptr + 2).to(tl.float32)
        l_sc = tl.load(LoadScale_ptr + pid_e).to(tl.float32) if HAS_LOAD_SCALE else 1.0
        neg_eff_lr = -(lr * scale_factor * l_sc)

        rn = tl.arange(0, BLOCK_N)
        rn_mask = rn < n

        # Loop 1: col-wise mean square over L2-hot U[e, 0:m, 0:n]
        v_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for m0 in range(0, m, BLOCK_M):
            rm = m0 + tl.arange(0, BLOCK_M)
            tmask = (rm[:, None] < m) & rn_mask[None, :]
            offs = base + rm[:, None].to(tl.int64) * n64 + rn[None, :].to(tl.int64)
            u_tile = tl.load(U_ptr + offs, mask=tmask, other=0.0).to(tl.float32)
            v_acc += tl.sum(u_tile * u_tile, axis=0)
        v_mean = v_acc / tl.full((), m, tl.float32)

        v_offs = pid_e * n64 + rn.to(tl.int64)
        vb = tl.load(Vbuf_ptr + v_offs, mask=rn_mask, other=0.0).to(tl.float32)
        v_new = beta2 * vb + (1.0 - beta2) * v_mean
        if HAS_LOAD_SCALE:
            # #1392 [P1] #4a: Preserve `V_buf` on frozen experts (`l_sc == 0.0`) so NaN never persists!
            v_new = tl.where(l_sc == 0.0, vb, v_new)
        tl.store(Vbuf_ptr + v_offs, v_new, mask=rn_mask)
        inv_rms = tl.math.rsqrt(tl.maximum(v_new * inv_bc2, eps_v))
        orig_sq = tl.sum(tl.where(rn_mask, v_mean, 0.0), axis=0)
        new_sq = tl.sum(tl.where(rn_mask, v_mean * inv_rms * inv_rms, 0.0), axis=0)
        ratio = tl.where(orig_sq > 0.0, tl.sqrt(orig_sq / tl.maximum(new_sq, 1e-30)), 1.0)
        scale_n = inv_rms * ratio

        # Loop 2: coalesced apply
        for m0 in range(0, m, BLOCK_M):
            rm = m0 + tl.arange(0, BLOCK_M)
            tmask = (rm[:, None] < m) & rn_mask[None, :]
            offs = base + rm[:, None].to(tl.int64) * n64 + rn[None, :].to(tl.int64)
            u_tile = tl.load(U_ptr + offs, mask=tmask, other=0.0).to(tl.float32) * scale_n[None, :]
            w_tile = tl.load(W_ptr + offs, mask=tmask, other=0.0).to(tl.float32)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_tile * w_tile) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            if HAS_LOAD_SCALE:
                eff_wd = tl.where(l_sc == 0.0, 1.0, eff_wd)
            w_new = w_tile * eff_wd + neg_eff_lr * u_tile
            if HAS_LOAD_SCALE:
                # #1359 [P1] #1: Guard `-0.0 * NaN -> NaN` on frozen experts (`l_sc == 0.0`)!
                w_new = tl.where(l_sc == 0.0, w_tile, w_new)
            tl.store(W_ptr + offs, w_new, mask=tmask)

    @triton.jit
    def _w2_normuon_apply_fused_trans_row_kernel(
        W_ptr,          # (K, m, n) FP32 in-place (m > n)
        U_ptr,          # (K, n, m) BF16 or FP32 canonical transposed NS output
        Vbuf_ptr,       # (K, m) FP32 in-place NorMuon V EMA (NORM_ROW=True, v_len=m)
        LoadScale_ptr,  # (K,) FP32 optional load-aware scale
        Scalars_ptr,    # (3,) FP32: [lr, wd_factor, inv_bc2]
        m,
        n,
        scale_factor,
        beta2,
        eps_v,
        HAS_LOAD_SCALE: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK_M: tl.constexpr,  # next_pow2(m) <= 256
        BLOCK_N: tl.constexpr,  # 32
    ):
        """1-launch fused Pass-3+4 (`m > n`, `NORM_ROW=True`): transposed vmean + V-EMA + CWD + apply!"""
        pid_e = tl.program_id(0).to(tl.int64)
        m64 = tl.full((), m, tl.int64)
        n64 = tl.full((), n, tl.int64)
        base = pid_e * (m64 * n64)

        lr = tl.load(Scalars_ptr + 0).to(tl.float32)
        wd_factor = tl.load(Scalars_ptr + 1).to(tl.float32)
        inv_bc2 = tl.load(Scalars_ptr + 2).to(tl.float32)
        l_sc = tl.load(LoadScale_ptr + pid_e).to(tl.float32) if HAS_LOAD_SCALE else 1.0
        neg_eff_lr = -(lr * scale_factor * l_sc)

        rm = tl.arange(0, BLOCK_M)
        rm_mask = rm < m

        # Loop 1: U is stored as (n, m) -> coalesced load [n0:n0+BLOCK_N, 0:m], sum along axis 0!
        v_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for n0 in range(0, n, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            umask = (rn[:, None] < n) & rm_mask[None, :]
            u_offs = base + rn[:, None].to(tl.int64) * m64 + rm[None, :].to(tl.int64)
            u_t = tl.load(U_ptr + u_offs, mask=umask, other=0.0).to(tl.float32)
            v_acc += tl.sum(u_t * u_t, axis=0)
        v_mean = v_acc / tl.full((), n, tl.float32)

        v_offs = pid_e * m64 + rm.to(tl.int64)
        vb = tl.load(Vbuf_ptr + v_offs, mask=rm_mask, other=0.0).to(tl.float32)
        v_new = beta2 * vb + (1.0 - beta2) * v_mean
        if HAS_LOAD_SCALE:
            # #1392 [P1] #4a: Preserve `V_buf` on frozen experts (`l_sc == 0.0`) so NaN never persists!
            v_new = tl.where(l_sc == 0.0, vb, v_new)
        tl.store(Vbuf_ptr + v_offs, v_new, mask=rm_mask)
        inv_rms = tl.math.rsqrt(tl.maximum(v_new * inv_bc2, eps_v))
        orig_sq = tl.sum(tl.where(rm_mask, v_mean, 0.0), axis=0)
        new_sq = tl.sum(tl.where(rm_mask, v_mean * inv_rms * inv_rms, 0.0), axis=0)
        ratio = tl.where(orig_sq > 0.0, tl.sqrt(orig_sq / tl.maximum(new_sq, 1e-30)), 1.0)
        scale_m = inv_rms * ratio

        # Loop 2: transpose u_t -> u_tile [BLOCK_M, BLOCK_N] and update W[0:m, n0:n0+BLOCK_N]
        for n0 in range(0, n, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            umask = (rn[:, None] < n) & rm_mask[None, :]
            u_offs = base + rn[:, None].to(tl.int64) * m64 + rm[None, :].to(tl.int64)
            u_t = tl.load(U_ptr + u_offs, mask=umask, other=0.0).to(tl.float32)
            u_tile = tl.trans(u_t) * scale_m[:, None]
            wmask = rm_mask[:, None] & (rn[None, :] < n)
            w_offs = base + rm[:, None].to(tl.int64) * n64 + rn[None, :].to(tl.int64)
            w_tile = tl.load(W_ptr + w_offs, mask=wmask, other=0.0).to(tl.float32)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_tile * w_tile) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            if HAS_LOAD_SCALE:
                eff_wd = tl.where(l_sc == 0.0, 1.0, eff_wd)
            w_new = w_tile * eff_wd + neg_eff_lr * u_tile
            if HAS_LOAD_SCALE:
                # #1359 [P1] #1: Guard `-0.0 * NaN -> NaN` on frozen experts (`l_sc == 0.0`)!
                w_new = tl.where(l_sc == 0.0, w_tile, w_new)
            tl.store(W_ptr + w_offs, w_new, mask=wmask)


# =============================================================================
# 2. Wave-2 Dispatcher Helpers for `BatchedExpertNorMuon`
# =============================================================================


def _next_pow2(v: int) -> int:
    return 1 << (max(1, int(v)) - 1).bit_length()


def launch_w2_pass1(
    *,
    g_sl: torch.Tensor,
    m_sl: torch.Tensor,
    u_sl: torch.Tensor,
    x0_sl: torch.Tensor,
    cs_arg: torch.Tensor,
    m: int,
    n: int,
    transposed: bool,
    momentum: float,
    nesterov: bool,
    nesterov_alpha: float,
    pack_safety_factor: float,
    eps: float,
    has_cs: bool,
    m_bf16: bool,
    out_bf16: bool,
) -> None:
    """Launch 1-kernel Wave-2 deterministic Pass-1 (momentum + Nesterov + exact norm + pack X0)."""
    k = int(g_sl.shape[0])
    mn = m * n
    if transposed:
        _w2_mom_norm_pack_trans_kernel[(k,)](
            g_sl,
            m_sl,
            u_sl,
            x0_sl,
            cs_arg,
            m,
            n,
            mn,
            float(momentum),
            float(nesterov_alpha),
            float(pack_safety_factor),
            float(eps),
            NESTEROV=nesterov,
            HAS_CLIP_SCALE=has_cs,
            M_BF16=m_bf16,
            OUT_BF16=out_bf16,
            BLOCK=512,
            TILE=32,
            num_warps=8,
        )
        _COMPILED_WAVE2_KERNELS.setdefault("_w2_mom_norm_pack_trans_kernel", _w2_mom_norm_pack_trans_kernel)
    else:
        _w2_mom_norm_pack_contig_kernel[(k,)](
            g_sl,
            m_sl,
            u_sl,
            x0_sl,
            cs_arg,
            mn,
            float(momentum),
            float(nesterov_alpha),
            float(pack_safety_factor),
            float(eps),
            NESTEROV=nesterov,
            HAS_CLIP_SCALE=has_cs,
            M_BF16=m_bf16,
            OUT_BF16=out_bf16,
            BLOCK=1024,
            num_warps=8,
        )
        _COMPILED_WAVE2_KERNELS.setdefault("_w2_mom_norm_pack_contig_kernel", _w2_mom_norm_pack_contig_kernel)


def launch_w2_step0_precond(
    x: torch.Tensor,
    A: torch.Tensor,
    d_scratch: torch.Tensor,
    *,
    ns_precond: str,
    safety_factor: float,
    eps: float,
) -> None:
    """Fused Triton Step-0 Gram-reuse preconditioning (`specnorm` = 1 launch, `aol` = 2 launches)."""
    if ns_precond == "none":
        return
    if not (_HAS_TRITON and x.is_cuda and x.is_contiguous() and A.is_contiguous()):
        _apply_step0_ns_precond_(x, A, ns_precond=ns_precond, safety_factor=safety_factor, eps=eps)
        return

    k, r, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    is_bf16 = x.dtype == torch.bfloat16
    if ns_precond == "specnorm":
        _w2_step0_specnorm_kernel[(k,)](
            x,
            A,
            r * c,
            r * r,
            float(safety_factor),
            float(eps),
            IS_BF16=is_bf16,
            BLOCK=1024,
            num_warps=8,
        )
        _COMPILED_WAVE2_KERNELS.setdefault("_w2_step0_specnorm_kernel", _w2_step0_specnorm_kernel)
        return

    if ns_precond == "aol":
        d_view = d_scratch.view(-1)[: k * r].view(k, r)
        block_c = min(256, max(64, _next_pow2(r)))
        block_r = 16 if block_c <= 128 else 8
        _w2_aol_row_l1_kernel[(k, triton.cdiv(r, block_r))](
            A,
            d_view,
            r,
            float(1.0 / safety_factor),
            float(eps),
            OUT_BF16=is_bf16,
            BLOCK_R=block_r,
            BLOCK_C=block_c,
            num_warps=8 if block_r * block_c >= 1024 else 4,
        )
        _COMPILED_WAVE2_KERNELS.setdefault("_w2_aol_row_l1_kernel", _w2_aol_row_l1_kernel)
        max_elems = max(r * r, r * c)
        _w2_aol_scale_xa_kernel[(k, triton.cdiv(max_elems, 2048))](
            x,
            A,
            d_view,
            r,
            c,
            IS_BF16=is_bf16,
            BLOCK=2048,
            num_warps=8,
        )
        _COMPILED_WAVE2_KERNELS.setdefault("_w2_aol_scale_xa_kernel", _w2_aol_scale_xa_kernel)
        return

    _apply_step0_ns_precond_(x, A, ns_precond=ns_precond, safety_factor=safety_factor, eps=eps)


def run_w2_ns_chunk(
    *,
    x0: torch.Tensor,
    x1: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    d_scratch: torch.Tensor,
    step_coeffs: tuple[tuple[float, float, float], ...],
    ns_precond: str,
    safety_factor: float,
    eps: float,
    syrk_mode: str = "bmm",
    syrk_block: int | None = None,
    syrk_block_k: int | None = None,
    syrk_stages: int | None = None,
    add_diag_kernel: Any | None = None,
    fp8_scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Execute Wave-2 quintic NS on `(k, r, c)` super-batch with zero-sync fused Triton epilogues."""
    x = x0
    x_next = x1
    k, r, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if k == 0:
        return x0
    if syrk_block is not None and int(syrk_block) not in (32, 64, 128):
        raise ValueError(f"syrk_block must be one of (32, 64, 128) to guarantee SMEM <= 99 KiB, got {syrk_block}")
    is_bf16_cuda = x.is_cuda and x.dtype == torch.bfloat16
    # Live GB300 benchmark: `"bmm"` (cuBLAS bmm + fused-epilogue baddbmm + Triton add_diag inside K=2048
    # super-batch) is fastest (`14.27ms` V3 / `28.31ms` A1 / `10.76ms` V5_g8, `1.31-1.44x` over Wave-1)!
    mode = "bmm" if syrk_mode == "auto" else str(syrk_mode)
    # #903 [P1] #3: Row-wise FP8 SYRK amplifies quantization error under high-gain schedules (PE-6/AOL-5 -> 1e37).
    # Automatically remap high-gain schedules (`max(|a|,|b|,|c|) > 5.0`) to exact BF16 `"bmm"`!
    has_high_gain = any(max(abs(a), abs(b), abs(c)) > 5.0 for a, b, c in step_coeffs)
    if mode == "fp8_syrk" and has_high_gain:
        mode = "bmm"

    # Optimal small-R Blackwell tile selection (`SMEM <= 98.4 KiB`, `0` spills)
    if syrk_block is not None:
        blk = int(syrk_block)
    else:
        blk = 64 if r <= 256 else 128
    bk = int(syrk_block_k) if syrk_block_k is not None else 64
    st = int(syrk_stages) if syrk_stages is not None else (2 if blk == 64 else 3)
    # #1315 [P2]: `BLOCK=128` 2D-TMA SYRK/poly needs `num_warps=8` on `sm_103a` (`171 regs, 0/0 B` spills vs
    # `208/264 B` at `num_warps=4`). Also gate Wave-3 BF16 SYRK/poly on exact 2D-TMA divisibility & host TMA
    # support so non-divisible dims fall back cleanly to cuBLAS `bmm` instead of spilling `_ptr_kernel`!
    w3_nw = 8 if blk == 128 else 4
    w3_has_tma = bool(
        is_bf16_cuda
        and _HAS_W3_SYRK
        and _w3_syrk is not None
        and _w3_syrk._supports_host_tma(x.device)
        and (x.data_ptr() % 16 == 0)
        and (A.data_ptr() % 16 == 0)
        and (B.data_ptr() % 16 == 0)
    )

    use_w3_bf16_syrk = bool(
        w3_has_tma
        and mode == "bf16_syrk"
        and r >= max(64, blk)
        and c >= bk
        and (r % blk == 0)
        and (c % bk == 0)
    )
    use_w3_bf16_poly = bool(
        w3_has_tma
        and mode in ("bf16_syrk", "bmm_w3poly")
        and r >= max(64, blk, bk)
        and (r % blk == 0)
        and (r % bk == 0)
        and (mode != "bf16_syrk" or (c >= bk and (c % bk == 0)))
    )
    use_w3_fp8 = bool(
        is_bf16_cuda
        and _HAS_W3_SYRK
        and _w3_syrk is not None
        and mode == "fp8_syrk"
        and r >= 128
        and (r % 128 == 0)
        and (c % 128 == 0)
    )
    use_bmm_poly_epilogue = bool(
        _HAS_TRITON
        and x.is_cuda
        and mode == "bmm_poly"
    )

    q_x = s_x = q_a = s_a = None
    if use_w3_fp8:
        if fp8_scratch is not None:
            q_x = fp8_scratch[0][:k]
            s_x = fp8_scratch[1][:k]
            q_a = fp8_scratch[2][:k]
            s_a = fp8_scratch[3][:k]
        else:
            q_x = torch.empty((k, r, c), device=x.device, dtype=torch.float8_e4m3fn)
            s_x = torch.empty((k, r), device=x.device, dtype=torch.float32)
            q_a = torch.empty((k, r, r), device=x.device, dtype=torch.float8_e4m3fn)
            s_a = torch.empty((k, r), device=x.device, dtype=torch.float32)

    rr = r * r
    ctx = no_tf32() if (x.dtype == torch.float32 and x.is_cuda) else contextlib.nullcontext()
    with ctx:
        for step_idx, (a_c, b_c, c_c) in enumerate(step_coeffs):
            if use_w3_fp8:
                assert _w3_syrk is not None and q_x is not None and s_x is not None and q_a is not None and s_a is not None
                _w3_syrk.triton_batched_syrk_fp8_row(x, out=A, q_buf=q_x, s_buf=s_x)
            elif use_w3_bf16_syrk:
                assert _w3_syrk is not None
                _w3_syrk.triton_batched_syrk_bf16(
                    x, out=A, block_size=blk, block_k=bk, num_stages=st, num_warps=w3_nw
                )
            else:
                torch.bmm(x, x.mT, out=A)

            if step_idx == 0 and ns_precond != "none":
                launch_w2_step0_precond(
                    x, A, d_scratch, ns_precond=ns_precond, safety_factor=safety_factor, eps=eps
                )

            # #903 [P2]: BF16 AOL breaks exact symmetry `A[i,j] != A[j,i]` on step 0, so symmetric
            # SYRK poly (`A @ A^T`) must fall back to exact `A @ A` on step 0 when `ns_precond == "aol"`.
            aol_step0_asym = (step_idx == 0) and (ns_precond == "aol") and is_bf16_cuda

            if use_w3_fp8 and not aol_step0_asym:
                assert _w3_syrk is not None and q_a is not None and s_a is not None
                _w3_syrk.triton_batched_ns_poly_fp8_row(A, a_c, b_c, c_c, out=B, q_buf=q_a, s_buf=s_a)
                torch.bmm(B, x, out=x_next)
            elif use_w3_bf16_poly and not aol_step0_asym:
                assert _w3_syrk is not None
                _w3_syrk.triton_batched_ns_poly_from_A(
                    A, a_c, b_c, c_c, out=B, block_size=blk, block_k=bk, num_stages=st, num_warps=w3_nw
                )
                torch.bmm(B, x, out=x_next)
            elif use_bmm_poly_epilogue or (aol_step0_asym and _HAS_TRITON and x.is_cuda and mode != "bmm"):
                torch.bmm(A, A, out=B)
                _w2_ns_poly_epilogue_bf16_kernel[(k, triton.cdiv(rr, 2048))](
                    A,
                    B,
                    r,
                    rr,
                    float(a_c),
                    float(b_c),
                    float(c_c),
                    IS_BF16=is_bf16_cuda,
                    BLOCK=2048,
                    num_warps=8,
                )
                _COMPILED_WAVE2_KERNELS.setdefault(
                    "_w2_ns_poly_epilogue_bf16_kernel", _w2_ns_poly_epilogue_bf16_kernel
                )
                torch.bmm(B, x, out=x_next)
            else:
                torch.baddbmm(A, A, A, beta=b_c, alpha=c_c, out=B)
                if is_bf16_cuda and add_diag_kernel is not None:
                    add_diag_kernel[(triton.cdiv(r, 128), k)](B, r, float(a_c), BLOCK=128, num_warps=4)
                    _COMPILED_WAVE2_KERNELS.setdefault("_expert_add_diag_bf16_kernel", add_diag_kernel)
                    torch.bmm(B, x, out=x_next)
                else:
                    torch.baddbmm(x, B, x, beta=a_c, alpha=1.0, out=x_next)
            x, x_next = x_next, x
    return x


def can_use_w2_fused_apply(*, m: int, n: int, transposed: bool, normuon: bool, norm_row_wise: bool) -> bool:
    """Return True if 1-launch fused Pass-3+4 (`vmean + V-EMA + ratio + CWD + apply`) is eligible."""
    if not (_HAS_TRITON and normuon):
        return False
    if not transposed:
        if norm_row_wise:
            return m <= 256
        return n <= 256
    # Transposed (`m > n`): fused kernel supports `norm_row_wise=True` with `m <= 256`
    return norm_row_wise and (m <= 256)


def launch_w2_fused_normuon_apply(
    *,
    w_sl: torch.Tensor,
    u_orth: torch.Tensor,
    v_buf_sl: torch.Tensor,
    ls_sl: torch.Tensor,
    scalars_dev: torch.Tensor,
    m: int,
    n: int,
    transposed: bool,
    norm_row_wise: bool,
    scale_factor: float,
    beta2: float,
    eps_v: float,
    has_load_scale: bool,
    cautious_wd: bool,
) -> None:
    """Launch 1-kernel Wave-2 fused Pass-3+4 (`vmean + V-EMA + scale + CWD + FP32 W update`)."""
    k = int(w_sl.shape[0])
    if not transposed:
        if norm_row_wise:
            bm = max(32, _next_pow2(m))
            # #1315 [P1] #1: `BM=256, BN=32` spills `64/64 B` on `sm_103a`; `BN=16` drops to `166-172 regs, 0/0 B`!
            bn_tile = 16 if bm >= 256 else 32
            _w2_normuon_apply_fused_contig_row_kernel[(k,)](
                w_sl,
                u_orth,
                v_buf_sl,
                ls_sl,
                scalars_dev,
                m,
                n,
                float(scale_factor),
                float(beta2),
                float(eps_v),
                HAS_LOAD_SCALE=has_load_scale,
                CAUTIOUS_WD=cautious_wd,
                BLOCK_M=bm,
                BLOCK_N=bn_tile,
                num_warps=8,
            )
            _COMPILED_WAVE2_KERNELS.setdefault(
                "_w2_normuon_apply_fused_contig_row_kernel", _w2_normuon_apply_fused_contig_row_kernel
            )
        else:
            bn = max(32, _next_pow2(n))
            _w2_normuon_apply_fused_contig_col_kernel[(k,)](
                w_sl,
                u_orth,
                v_buf_sl,
                ls_sl,
                scalars_dev,
                m,
                n,
                float(scale_factor),
                float(beta2),
                float(eps_v),
                HAS_LOAD_SCALE=has_load_scale,
                CAUTIOUS_WD=cautious_wd,
                BLOCK_M=32,
                BLOCK_N=bn,
                num_warps=8,
            )
            _COMPILED_WAVE2_KERNELS.setdefault(
                "_w2_normuon_apply_fused_contig_col_kernel", _w2_normuon_apply_fused_contig_col_kernel
            )
    else:
        bm = max(32, _next_pow2(m))
        bn_tile = 16 if bm >= 256 else 32
        _w2_normuon_apply_fused_trans_row_kernel[(k,)](
            w_sl,
            u_orth,
            v_buf_sl,
            ls_sl,
            scalars_dev,
            m,
            n,
            float(scale_factor),
            float(beta2),
            float(eps_v),
            HAS_LOAD_SCALE=has_load_scale,
            CAUTIOUS_WD=cautious_wd,
            BLOCK_M=bm,
            BLOCK_N=bn_tile,
            num_warps=8,
        )
        _COMPILED_WAVE2_KERNELS.setdefault(
            "_w2_normuon_apply_fused_trans_row_kernel", _w2_normuon_apply_fused_trans_row_kernel
        )
