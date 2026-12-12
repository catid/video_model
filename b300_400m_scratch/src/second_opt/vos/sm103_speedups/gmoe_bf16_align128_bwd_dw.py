"""Task G4 Part A-1: BF16 GMoE expert-FFN backward (dW / dX) on CUTLASS grouped GEMMs (H4-K4 GMoE `[4, 5, 6, 7]`).

Production (`second_opt.vos.gmoe.expert_ops`, `BACKEND="triton"`) backward per GMoE layer
(400M H4-K4 `4H:4A`, 8x8x512, torch.profiler, `walnut_h4k4_runs/g4_post129f9da_profiler.json`):

    gather_dau_dswiglu (fused dY[src] @ W2_e + SwiGLU-bwd)   ~3.5 ms
    wgrad x2 (Triton K-grouped dW1 / dW2, in-kernel gathers)  ~3.8 ms   <- #1 kernel of the whole step
    dgrad_fc1_rows (Triton row-grouped dXs = dH @ W1_e)       ~0.9 ms
    combine                                                   ~0.4 ms

This module keeps the production forward bit-for-bit (it calls the upstream `gmoe_expert_ffn_fwd` op, same saved
`H` / routing metadata) and replaces the backward with (default `dau_mode="exact"`):

    1. dH, Aw, dgate_r = production fused `gather_dau_dswiglu` (dAu stays FP32 in registers -> bit-identical)
    2. ONE Triton launch gathering both dW K-operands in sorted-row order (raw offs):
         dOg[r] = dY[src[r]] * [gate_r != 0]  (masked load -> exact 0, NaN-safe)      xs[r] = x[src[r]]
    3. dW2  = grouped_mm(dOg^T, Aw, offs)            (CUTLASS 2D-2D, K-grouped, BF16 in / FP32 acc)
       dW1  = grouped_mm(dH^T, xs, offs)
       + exact 0.0 for empty experts (grouped_mm leaves empty groups unwritten)
    4. dXs  = grouped_mm(dH, W1, offs)               (CUTLASS 2D-3D)
       dx   = upstream `combine`, dgate = dgate_r[inv] (+ zero-expert sentinel masking), as upstream.

`dau_mode="fast"` additionally moves dAu onto CUTLASS (`grouped_mm(dOg, W2)` + upstream 1-pass `act_bwd`). torch 2.15
`grouped_mm` can only emit mat_a's dtype, so dAu is rounded to BF16 before the SwiGLU-bwd / router-grad row dot
(router-grad rel. error ~1e-3 vs production); it is opt-in only.

BF16 operands with FP32 accumulation, no quantization. In "exact" mode dH / Aw / dgate are bit-identical to
production and dX / dW1 / dW2 differ only by FP32 accumulation order inside the GEMMs (BF16-rounding level).
Transient memory per layer: dOg [R, Dout] + xs [R, Din] (BF16).

ALIGN note: Walnut's `fp8_nvfp4_grouped_mm_sm103` study attributed part of its `-5.51 ms` `bwd_dw` win to
`ALIGN=128` padded `offs`. On torch 2.15 / GB300 the CUTLASS 2D-2D grouped GEMM runs at the same speed with raw
(unpadded) `offs` (0.931 vs 0.933 ms for dW1+dW2 at R=1,049,088), so this drop-in uses raw `offs` and avoids the
padded re-layout of `dH` / `Aw` entirely (`align=1`). The win comes from the fused gathers + CUTLASS grouped GEMMs.

Public API: `patch_gmoe_bf16_bwd_dw(model)` / `unpatch_gmoe_bf16_bwd_dw(model)` / `g4_expert_ffn(...)`.
"""
from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.gmoe import expert_ops as _so_eo
from second_opt.vos.gmoe import triton_grouped as _so_tg
from second_opt.vos.gmoe.layers import RoutedExperts as _SoRoutedExperts

try:
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

NS = "walnut_g4"
_G4_COMPILED_KERNELS: dict[Any, Any] = {}


def get_g4_compiled_kernels() -> dict[Any, Any]:
    return dict(_G4_COMPILED_KERNELS)


def clear_g4_caches() -> None:
    _G4_COMPILED_KERNELS.clear()


def _record(key: Any, ck: Any) -> None:
    if ck is not None and (not torch.cuda.is_initialized() or not torch.cuda.is_current_stream_capturing()):
        _G4_COMPILED_KERNELS[key] = ck


# =============================================================================
# 1. Triton kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g4_gather2_kernel(
        a_ptr,          # [S, Da] (dY)
        b_ptr,          # [S, Db] (x)
        src_ptr,        # [R] int64/int32 source row of sorted slot r
        gate_ptr,       # [R] sorted gate (read only when MASK_A)
        ga_ptr,         # [R, Da] gathered a
        gb_ptr,         # [R, Db] gathered b
        R,
        Da,
        Db,
        stride_a,
        stride_b,
        stride_ga,
        stride_gb,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
        MASK_A: tl.constexpr,
        MASK_B: tl.constexpr,
    ):
        """ga[r] = a[src[r]] (exact 0 where gate[r] == 0 if MASK_A), gb[r] = b[src[r]] (exact 0 if MASK_B)."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = rows < R
        s = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        ma = rm[:, None] & (cols < Da)[None, :]
        mb = rm[:, None] & (cols < Db)[None, :]
        if MASK_A or MASK_B:
            gr = tl.load(gate_ptr + rows, mask=rm, other=1.0)
            gz = (gr != 0.0)[:, None]
        if MASK_A:
            va = tl.load(a_ptr + s[:, None] * stride_a + cols[None, :], mask=ma & gz, other=0.0)
        else:
            va = tl.load(a_ptr + s[:, None] * stride_a + cols[None, :], mask=ma, other=0.0)
        tl.store(ga_ptr + rows[:, None] * stride_ga + cols[None, :], va, mask=ma)
        if MASK_B:
            vb = tl.load(b_ptr + s[:, None] * stride_b + cols[None, :], mask=mb & gz, other=0.0)
        else:
            vb = tl.load(b_ptr + s[:, None] * stride_b + cols[None, :], mask=mb, other=0.0)
        tl.store(gb_ptr + rows[:, None] * stride_gb + cols[None, :], vb, mask=mb)

    @triton.jit
    def _g4_zero_gate_rows_kernel(
        g_ptr,          # [R, D] in-place
        gate_ptr,       # [R] fp32/fp64 sorted gate
        R,
        D,
        stride_g,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero rows whose gate is exactly 0 (only those rows are written; NaN/Inf rows become exact 0)."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = rows < R
        gr = tl.load(gate_ptr + rows, mask=rm, other=1.0)
        zr = rm & (gr == 0.0)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        m = zr[:, None] & (cols < D)[None, :]
        z = tl.zeros([BLOCK_R, BLOCK_D], dtype=g_ptr.dtype.element_ty)
        tl.store(g_ptr + rows[:, None] * stride_g + cols[None, :], z, mask=m)

    @triton.jit
    def _g4_wgrad_fp32_kernel(
        a_desc,         # TMA descriptor over a [R, M] (block [BK, BM]); ignored unless USE_TMA
        b_desc,         # TMA descriptor over b [R, N] (block [BK, BN]); ignored unless USE_TMA
        a_ptr,          # [R, M] rows (sorted by expert), unit column stride
        b_ptr,          # [R, N] rows, unit column stride
        offs_ptr,       # [E] int32 inclusive cumulative row counts
        out_ptr,        # [E, M, N] FP32
        R,
        M,
        N,
        stride_a,
        stride_b,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        USE_TMA: tl.constexpr,
    ):
        """dW[e] = A[rows_e]^T @ B[rows_e] with FP32 accumulate AND FP32 store, one fixed spill-free config.

        Same row-chunk order / tile math as upstream `_wgrad_kernel` -> bit-identical FP32 results. Grid is
        (mn_tile, expert): CTAs resident together work on the SAME expert, so its A / B rows are re-read from L2
        instead of HBM. Full BK chunks use TMA when USE_TMA, the ragged tail uses masked loads. Empty experts store 0."""
        e = tl.program_id(1)
        pid = tl.program_id(0)
        nt_n = tl.cdiv(N, BN)
        pm = pid // nt_n
        pn = pid % nt_n
        r_beg = tl.minimum(tl.maximum(tl.load(offs_ptr + e - 1, mask=e > 0, other=0), 0), R)
        r_end = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r_beg), R)
        m0 = pm * BM
        n0 = pn * BN
        m = m0 + tl.arange(0, BM)
        n = n0 + tl.arange(0, BN)
        mm = m < M
        nm = n < N
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        if USE_TMA:
            nfull = (r_end - r_beg) // BK
            for i in range(0, nfull):
                r0 = r_beg + i * BK
                at = a_desc.load([r0, m0])
                bt = b_desc.load([r0, n0])
                acc = tl.dot(tl.trans(at), bt, acc)
            rows = r_beg + nfull * BK + tl.arange(0, BK)
            rk = rows < r_end
            r64 = rows.to(tl.int64)
            at = tl.load(a_ptr + r64[None, :] * stride_a + m[:, None], mask=mm[:, None] & rk[None, :], other=0.0)
            bt = tl.load(b_ptr + r64[:, None] * stride_b + n[None, :], mask=rk[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(at, bt, acc)
        else:
            for r0 in range(r_beg, r_end, BK):
                rows = r0 + tl.arange(0, BK)
                rk = rows < r_end
                r64 = rows.to(tl.int64)
                at = tl.load(a_ptr + r64[None, :] * stride_a + m[:, None], mask=mm[:, None] & rk[None, :], other=0.0)
                bt = tl.load(b_ptr + r64[:, None] * stride_b + n[None, :], mask=rk[:, None] & nm[None, :], other=0.0)
                acc = tl.dot(at, bt, acc)
        tl.store(out_ptr + e.to(tl.int64) * M * N + m.to(tl.int64)[:, None] * N + n[None, :], acc,
                 mask=mm[:, None] & nm[None, :])


# Fixed FP32-wgrad config (0/0/0 B spills under -O3 and RA2, 98,352 B SMEM <= 99 KiB).
_WGRAD_FP32_CFG = dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=3)


def _tma_ok(t: torch.Tensor, block_cols: int) -> bool:
    return (t.stride(1) == 1 and t.data_ptr() % 16 == 0 and (t.stride(0) * t.element_size()) % 16 == 0
            and int(t.shape[1]) >= block_cols)


def g4_wgrad_fp32(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int) -> torch.Tensor:
    """FP32 dW [E, M, N] = per-expert a[rows_e]^T @ b[rows_e]  (a [R, M], b [R, N] BF16/FP16, offs [E] int32)."""
    if offs.ndim != 1 or int(offs.numel()) != int(e):
        raise ValueError(f"g4_wgrad_fp32: offs must be 1-D with length {int(e)}, got shape {tuple(offs.shape)}")
    a = a if a.stride(1) == 1 else a.contiguous()
    b = b if b.stride(1) == 1 else b.contiguous()
    m_dim, n_dim = int(a.shape[1]), int(b.shape[1])
    out = torch.empty((e, m_dim, n_dim), device=b.device, dtype=torch.float32)
    if e == 0 or m_dim == 0 or n_dim == 0 or int(a.shape[0]) == 0:
        return out.zero_()
    if e > 65535:
        raise ValueError("g4_wgrad_fp32: more than 65535 experts")
    c = _WGRAD_FP32_CFG
    offs_i = (offs if offs.dtype == torch.int32 else offs.to(torch.int32)).contiguous()
    use_tma = _tma_ok(a, c["BM"]) and _tma_ok(b, c["BN"])
    if use_tma:
        ad = TensorDescriptor.from_tensor(a, block_shape=[c["BK"], c["BM"]])
        bd = TensorDescriptor.from_tensor(b, block_shape=[c["BK"], c["BN"]])
    else:
        ad, bd = a, b
    grid = (triton.cdiv(m_dim, c["BM"]) * triton.cdiv(n_dim, c["BN"]), e)
    r_rows = min(int(a.shape[0]), int(b.shape[0]))
    ck = _g4_wgrad_fp32_kernel[grid](ad, bd, a, b, offs_i, out, r_rows, m_dim, n_dim, a.stride(0), b.stride(0),
                                     BM=c["BM"], BN=c["BN"], BK=c["BK"], USE_TMA=use_tma,
                                     num_warps=c["num_warps"], num_stages=c["num_stages"])
    _record(("g4_wgrad_fp32", a.dtype, use_tma), ck)
    return out


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _gather2(
    a: torch.Tensor,
    b: torch.Tensor,
    src: torch.Tensor,
    gate_r: torch.Tensor | None = None,
    *,
    mask_a: bool = True,
    mask_b: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(a[src], b[src]); if `gate_r` is given, gate==0 rows of `a` (if mask_a) and `b` (if mask_b) are exact zeros."""
    r = int(src.numel())
    da, db = int(a.shape[1]), int(b.shape[1])
    if gate_r is not None:
        if gate_r.dim() != 1 or int(gate_r.shape[0]) != r:
            raise ValueError(f"_gather2: gate_r must have shape ({r},), got {tuple(gate_r.shape)}")
        gate_r = gate_r.contiguous()
    ga = a.new_empty((r, da))
    gb = b.new_empty((r, db))
    if r == 0:
        return ga, gb
    eff_ma = bool(gate_r is not None and mask_a)
    eff_mb = bool(gate_r is not None and mask_b)
    if _HAS_TRITON and a.is_cuda and a.dtype == b.dtype and a.stride(1) == 1 and b.stride(1) == 1:
        dmax = max(da, db)
        block_d = min(256, _next_pow2(dmax))
        block_r = 16
        grid = (triton.cdiv(r, block_r), triton.cdiv(dmax, block_d))
        ck = _g4_gather2_kernel[grid](
            a, b, src, gate_r if (eff_ma or eff_mb) else src, ga, gb, r, da, db, a.stride(0), b.stride(0), ga.stride(0),
            gb.stride(0), BLOCK_R=block_r, BLOCK_D=block_d, MASK_A=eff_ma, MASK_B=eff_mb, num_warps=4,
        )
        _record(("g4_gather2", a.dtype, block_d, eff_ma, eff_mb), ck)
        return ga, gb
    sl = src.to(torch.long)
    ga, gb = a.index_select(0, sl), b.index_select(0, sl)
    if eff_ma and gate_r is not None:
        ga = ga.masked_fill((gate_r == 0)[:, None], 0)
    if eff_mb and gate_r is not None:
        gb = gb.masked_fill((gate_r == 0)[:, None], 0)
    return ga, gb


if _HAS_TRITON:

    @triton.jit
    def _g4_zero_gate_exact_dgate_kernel(
        h_ptr, w2_ptr, dout_ptr, src_ptr, offs_ptr, gate_ptr, dgate_ptr,
        E, S, Dout, Fdim, stride_h, stride_w2e, stride_w2d, stride_w2f, stride_dy,
        ACT: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_F: tl.constexpr,
        OUT_FP64: tl.constexpr, PROJ_FP64: tl.constexpr,
        CHECK_ACTIVE_NONFINITE: tl.constexpr = False,
    ):
        """Device-only exact Stage-0 `reference.py:52` dgate refinement on `gate == 0` rows (zero host sync).

        Active `gate != 0` rows exit immediately when `CHECK_ACTIVE_NONFINITE=False` (production G8/G14 fast path);
        when `CHECK_ACTIVE_NONFINITE=True` (upstream `_so_eo`/`_so_tg` fallback paths), active rows exit without
        writing whenever `dout[src[r]]` is all-finite and otherwise compute exact post-W2 `sum(y_out * dout)` so
        active `0 * Inf -> NaN` matches `reference.py:41-42`. On `gate == 0` rows, computes `y_out = a_fwd @ W2_e^T`
        rounded to the forward output dtype (`dout_ptr.dtype`) BEFORE testing finiteness, sanitizes nonfinite channels
        to 0.0, dots with `dout[src[r]]`, and stores the exact post-W2 result unconditionally.
        """
        r = tl.program_id(0)
        gr = tl.load(gate_ptr + r)
        z_gate = tl.full((), 0.0, gate_ptr.dtype.element_ty)
        is_zero = gr == z_gate
        src_r = tl.load(src_ptr + r)
        if not CHECK_ACTIVE_NONFINITE:
            if not is_zero:
                return
        else:
            if not is_zero:
                if (src_r < 0) or (src_r >= S):
                    return
                dy_bad = 0
                dy_chk = dout_ptr + src_r.to(tl.int64) * stride_dy
                for d0 in range(0, Dout, BLOCK_D):
                    dc = d0 + tl.arange(0, BLOCK_D)
                    dm = dc < Dout
                    if PROJ_FP64:
                        dy_v = tl.load(dy_chk + dc, mask=dm, other=0.0).to(tl.float64)
                    else:
                        dy_v = tl.load(dy_chk + dc, mask=dm, other=0.0).to(tl.float32)
                    dy_ok = (dy_v == dy_v) & (tl.abs(dy_v) < float("inf"))
                    dy_bad += tl.sum(tl.where(dm & (~dy_ok), 1, 0), axis=0)
                if dy_bad == 0:
                    return
        z_out = tl.full((), 0.0, dgate_ptr.dtype.element_ty)
        e_idx = 0
        for e0 in range(0, E, 64):
            ee = e0 + tl.arange(0, 64)
            em = ee < E
            ov = tl.load(offs_ptr + ee, mask=em, other=0)
            e_idx += tl.sum(tl.where(em & (ov <= r), 1, 0), axis=0)
        if e_idx >= E:
            tl.store(dgate_ptr + r, z_out)
            return
        r64 = r.to(tl.int64)
        a_bad = 0
        if is_zero:
            for f0 in range(0, Fdim, BLOCK_F):
                fc = f0 + tl.arange(0, BLOCK_F)
                fm = fc < Fdim
                if PROJ_FP64:
                    if ACT == 0:
                        g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float64)
                        u = tl.load(h_ptr + r64 * stride_h + Fdim + fc, mask=fm, other=0.0).to(tl.float64)
                        sig = 1.0 / (1.0 + tl.math.exp(-g))
                        a = (g * sig * u).to(h_ptr.dtype.element_ty).to(tl.float64)
                    else:
                        g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float64)
                        rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                        a = (rl * rl).to(h_ptr.dtype.element_ty).to(tl.float64)
                else:
                    if ACT == 0:
                        g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float32)
                        u = tl.load(h_ptr + r64 * stride_h + Fdim + fc, mask=fm, other=0.0).to(tl.float32)
                        a = (g * tl.sigmoid(g) * u).to(h_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float32)
                        rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                        a = (rl * rl).to(h_ptr.dtype.element_ty).to(tl.float32)
                a_ok = (a == a) & (tl.abs(a) < float("inf"))
                a_bad += tl.sum(tl.where(fm & (~a_ok), 1, 0), axis=0)
        if (src_r < 0) or (src_r >= S):
            tl.store(dgate_ptr + r, z_out)
            return
        dy_r = dout_ptr + src_r.to(tl.int64) * stride_dy
        dgate_acc = tl.full((), 0.0, tl.float64 if (OUT_FP64 or PROJ_FP64) else tl.float32)
        if is_zero & (a_bad > 0):
            # All y_out channels are nonfinite -> sanitized y_clean == 0.0; IEEE 0.0 * dy_v still propagates
            # NaN when upstream `dout` has NaN/Inf (matching reference.py:52).
            for d0 in range(0, Dout, BLOCK_D):
                dc = d0 + tl.arange(0, BLOCK_D)
                dm = dc < Dout
                if OUT_FP64 or PROJ_FP64:
                    dy_v = tl.load(dy_r + dc, mask=dm, other=0.0).to(tl.float64)
                    dgate_acc += tl.sum(tl.where(dm, 0.0 * dy_v, 0.0), axis=0)
                else:
                    dy_v = tl.load(dy_r + dc, mask=dm, other=0.0).to(tl.float32)
                    dgate_acc += tl.sum(tl.where(dm, 0.0 * dy_v, 0.0), axis=0)
            tl.store(dgate_ptr + r, dgate_acc.to(dgate_ptr.dtype.element_ty))
            return
        w2_e = w2_ptr + e_idx.to(tl.int64) * stride_w2e
        for d0 in range(0, Dout, BLOCK_D):
            dc = d0 + tl.arange(0, BLOCK_D)
            dm = dc < Dout
            oz = tl.zeros([BLOCK_D], dtype=tl.float64 if PROJ_FP64 else tl.float32)
            for f0 in range(0, Fdim, BLOCK_F):
                fc = f0 + tl.arange(0, BLOCK_F)
                fm = fc < Fdim
                if PROJ_FP64:
                    if ACT == 0:
                        g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float64)
                        u = tl.load(h_ptr + r64 * stride_h + Fdim + fc, mask=fm, other=0.0).to(tl.float64)
                        sig = 1.0 / (1.0 + tl.math.exp(-g))
                        a = (g * sig * u).to(h_ptr.dtype.element_ty).to(tl.float64)
                    else:
                        g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float64)
                        rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                        a = (rl * rl).to(h_ptr.dtype.element_ty).to(tl.float64)
                    w2_tile = tl.load(
                        w2_e + dc[:, None].to(tl.int64) * stride_w2d + fc[None, :].to(tl.int64) * stride_w2f,
                        mask=dm[:, None] & fm[None, :],
                        other=0.0,
                    ).to(tl.float64)
                else:
                    if ACT == 0:
                        g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float32)
                        u = tl.load(h_ptr + r64 * stride_h + Fdim + fc, mask=fm, other=0.0).to(tl.float32)
                        a = (g * tl.sigmoid(g) * u).to(h_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float32)
                        rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                        a = (rl * rl).to(h_ptr.dtype.element_ty).to(tl.float32)
                    w2_tile = tl.load(
                        w2_e + dc[:, None].to(tl.int64) * stride_w2d + fc[None, :].to(tl.int64) * stride_w2f,
                        mask=dm[:, None] & fm[None, :],
                        other=0.0,
                    ).to(tl.float32)
                oz += tl.sum(w2_tile * a[None, :], axis=1)
            oz_cast = oz.to(dout_ptr.dtype.element_ty).to(tl.float64 if PROJ_FP64 else tl.float32)
            oz_ok = (oz_cast == oz_cast) & (tl.abs(oz_cast) < float("inf"))
            oz_eff = tl.where(is_zero & (~oz_ok), 0.0, oz_cast)
            # On gate==0, sanitize ONLY `y_out` (`oz_eff`), then multiply `oz_eff * dy_v` directly without masking
            # out `oz_eff == 0` so `[0, 1] · [NaN/Inf, 1]` returns NaN (matching reference.py:52). On active rows
            # with nonfinite `dout`, `oz_eff == oz_cast` preserves exact IEEE `0 * Inf -> NaN` (`reference.py:41-42`).
            if OUT_FP64 or PROJ_FP64:
                dy_v = tl.load(dy_r + dc, mask=dm, other=0.0).to(tl.float64)
                dgate_acc += tl.sum(tl.where(dm, oz_eff.to(tl.float64) * dy_v, 0.0), axis=0)
            else:
                dy_v = tl.load(dy_r + dc, mask=dm, other=0.0).to(tl.float32)
                dgate_acc += tl.sum(tl.where(dm, oz_eff * dy_v, 0.0), axis=0)
        tl.store(dgate_ptr + r, dgate_acc.to(dgate_ptr.dtype.element_ty))

    @triton.jit
    def _g4_zero_gate_exact_dgate_tiled_kernel(
        h_ptr, w2_ptr, dout_ptr, src_ptr, offs_ptr, gate_ptr, dgate_ptr,
        R, E, S, Dout, Fdim, stride_h, stride_w2e, stride_w2d, stride_w2f, stride_dy,
        ACT: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_F: tl.constexpr,
        OUT_FP64: tl.constexpr, PROJ_FP64: tl.constexpr,
    ):
        """[CF-2] `BLOCK_R=64` tiled fast-exit exact zero-gate `dgate` refinement (64x fewer CTAs when `gate_r != 0`).

        Each CTA inspects `BLOCK_R` contiguous `gate_r` entries in one coalesced vector load; if none are
        exact `0.0`, the CTA exits immediately without touching `dout`, `h`, or `w2`. Any `gate_r == 0.0`
        row executes the exact post-W2 sanitized `reference.py:52` NaN-isolation dot product.
        """
        r0 = tl.program_id(0) * BLOCK_R
        offs_r = r0 + tl.arange(0, BLOCK_R)
        rm = offs_r < R
        z_gate = tl.full((), 0.0, gate_ptr.dtype.element_ty)
        one_gate = tl.full((), 1.0, gate_ptr.dtype.element_ty)
        gr_vec = tl.load(gate_ptr + offs_r, mask=rm, other=one_gate)
        any_zero = tl.sum(tl.where(rm & (gr_vec == z_gate), 1, 0), axis=0)
        if any_zero == 0:
            return
        z_out = tl.full((), 0.0, dgate_ptr.dtype.element_ty)
        for ri in range(0, BLOCK_R):
            r = r0 + ri
            if r < R:
                gr = tl.load(gate_ptr + r)
                if gr == z_gate:
                    src_r = tl.load(src_ptr + r)
                    e_idx = 0
                    for e0 in range(0, E, 64):
                        ee = e0 + tl.arange(0, 64)
                        em = ee < E
                        ov = tl.load(offs_ptr + ee, mask=em, other=0)
                        e_idx += tl.sum(tl.where(em & (ov <= r), 1, 0), axis=0)
                    if (e_idx >= E) or (src_r < 0) or (src_r >= S):
                        tl.store(dgate_ptr + r, z_out)
                    else:
                        r64 = r.to(tl.int64)
                        a_bad = 0
                        for f0 in range(0, Fdim, BLOCK_F):
                            fc = f0 + tl.arange(0, BLOCK_F)
                            fm = fc < Fdim
                            if PROJ_FP64:
                                if ACT == 0:
                                    g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float64)
                                    u = tl.load(h_ptr + r64 * stride_h + Fdim + fc, mask=fm, other=0.0).to(tl.float64)
                                    sig = 1.0 / (1.0 + tl.math.exp(-g))
                                    a = (g * sig * u).to(h_ptr.dtype.element_ty).to(tl.float64)
                                else:
                                    g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float64)
                                    rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                                    a = (rl * rl).to(h_ptr.dtype.element_ty).to(tl.float64)
                            else:
                                if ACT == 0:
                                    g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float32)
                                    u = tl.load(h_ptr + r64 * stride_h + Fdim + fc, mask=fm, other=0.0).to(tl.float32)
                                    a = (g * tl.sigmoid(g) * u).to(h_ptr.dtype.element_ty).to(tl.float32)
                                else:
                                    g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float32)
                                    rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                                    a = (rl * rl).to(h_ptr.dtype.element_ty).to(tl.float32)
                            a_ok = (a == a) & (tl.abs(a) < float("inf"))
                            a_bad += tl.sum(tl.where(fm & (~a_ok), 1, 0), axis=0)
                        dy_r = dout_ptr + src_r.to(tl.int64) * stride_dy
                        dgate_acc = tl.full((), 0.0, tl.float64 if (OUT_FP64 or PROJ_FP64) else tl.float32)
                        if a_bad > 0:
                            for d0 in range(0, Dout, BLOCK_D):
                                dc = d0 + tl.arange(0, BLOCK_D)
                                dm = dc < Dout
                                if OUT_FP64 or PROJ_FP64:
                                    dy_v = tl.load(dy_r + dc, mask=dm, other=0.0).to(tl.float64)
                                    dgate_acc += tl.sum(tl.where(dm, 0.0 * dy_v, 0.0), axis=0)
                                else:
                                    dy_v = tl.load(dy_r + dc, mask=dm, other=0.0).to(tl.float32)
                                    dgate_acc += tl.sum(tl.where(dm, 0.0 * dy_v, 0.0), axis=0)
                        else:
                            w2_e = w2_ptr + e_idx.to(tl.int64) * stride_w2e
                            for d0 in range(0, Dout, BLOCK_D):
                                dc = d0 + tl.arange(0, BLOCK_D)
                                dm = dc < Dout
                                oz = tl.zeros([BLOCK_D], dtype=tl.float64 if PROJ_FP64 else tl.float32)
                                for f0 in range(0, Fdim, BLOCK_F):
                                    fc = f0 + tl.arange(0, BLOCK_F)
                                    fm = fc < Fdim
                                    if PROJ_FP64:
                                        if ACT == 0:
                                            g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float64)
                                            u = tl.load(h_ptr + r64 * stride_h + Fdim + fc, mask=fm, other=0.0).to(tl.float64)
                                            sig = 1.0 / (1.0 + tl.math.exp(-g))
                                            a = (g * sig * u).to(h_ptr.dtype.element_ty).to(tl.float64)
                                        else:
                                            g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float64)
                                            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                                            a = (rl * rl).to(h_ptr.dtype.element_ty).to(tl.float64)
                                        w2_tile = tl.load(
                                            w2_e + dc[:, None].to(tl.int64) * stride_w2d + fc[None, :].to(tl.int64) * stride_w2f,
                                            mask=dm[:, None] & fm[None, :],
                                            other=0.0,
                                        ).to(tl.float64)
                                    else:
                                        if ACT == 0:
                                            g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float32)
                                            u = tl.load(h_ptr + r64 * stride_h + Fdim + fc, mask=fm, other=0.0).to(tl.float32)
                                            a = (g * tl.sigmoid(g) * u).to(h_ptr.dtype.element_ty).to(tl.float32)
                                        else:
                                            g = tl.load(h_ptr + r64 * stride_h + fc, mask=fm, other=0.0).to(tl.float32)
                                            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                                            a = (rl * rl).to(h_ptr.dtype.element_ty).to(tl.float32)
                                        w2_tile = tl.load(
                                            w2_e + dc[:, None].to(tl.int64) * stride_w2d + fc[None, :].to(tl.int64) * stride_w2f,
                                            mask=dm[:, None] & fm[None, :],
                                            other=0.0,
                                        ).to(tl.float32)
                                    oz += tl.sum(w2_tile * a[None, :], axis=1)
                                oz_cast = oz.to(dout_ptr.dtype.element_ty).to(tl.float64 if PROJ_FP64 else tl.float32)
                                oz_ok = (oz_cast == oz_cast) & (tl.abs(oz_cast) < float("inf"))
                                oz_eff = tl.where(~oz_ok, 0.0, oz_cast)
                                if OUT_FP64 or PROJ_FP64:
                                    dy_v = tl.load(dy_r + dc, mask=dm, other=0.0).to(tl.float64)
                                    dgate_acc += tl.sum(tl.where(dm, oz_eff.to(tl.float64) * dy_v, 0.0), axis=0)
                                else:
                                    dy_v = tl.load(dy_r + dc, mask=dm, other=0.0).to(tl.float32)
                                    dgate_acc += tl.sum(tl.where(dm, oz_eff * dy_v, 0.0), axis=0)
                        tl.store(dgate_ptr + r, dgate_acc.to(dgate_ptr.dtype.element_ty))

    @triton.jit
    def _g4_gmm_rows_exact_kernel(
        a_ptr, b_ptr, offs_ptr, out_ptr,
        E, K, N,
        stride_ar, stride_ak, stride_be, stride_bk, stride_bn, stride_or, stride_on,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ACC_FP64: tl.constexpr,
    ):
        """Device-only capture-safe exact row-grouped GEMM `out[r] = a[r] @ b[e(r)]` (FP16/BF16/FP32/FP64, any width)."""
        r = tl.program_id(0)
        pn = tl.program_id(1)
        e_idx = 0
        for e0 in range(0, E, 64):
            ee = e0 + tl.arange(0, 64)
            em = ee < E
            ov = tl.load(offs_ptr + ee, mask=em, other=0)
            e_idx += tl.sum(tl.where(em & (ov <= r), 1, 0), axis=0)
        nc = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = nc < N
        r64 = r.to(tl.int64)
        if e_idx >= E:
            tl.store(out_ptr + r64 * stride_or + nc.to(tl.int64) * stride_on,
                     tl.zeros([BLOCK_N], dtype=out_ptr.dtype.element_ty), mask=nm)
            return
        acc = tl.zeros([BLOCK_N], dtype=tl.float64 if ACC_FP64 else tl.float32)
        b_e = b_ptr + e_idx.to(tl.int64) * stride_be
        for k0 in range(0, K, BLOCK_K):
            kc = k0 + tl.arange(0, BLOCK_K)
            km = kc < K
            if ACC_FP64:
                av = tl.load(a_ptr + r64 * stride_ar + kc.to(tl.int64) * stride_ak, mask=km, other=0.0).to(tl.float64)
                bv = tl.load(b_e + kc[:, None].to(tl.int64) * stride_bk + nc[None, :].to(tl.int64) * stride_bn,
                             mask=km[:, None] & nm[None, :], other=0.0).to(tl.float64)
            else:
                av = tl.load(a_ptr + r64 * stride_ar + kc.to(tl.int64) * stride_ak, mask=km, other=0.0).to(tl.float32)
                bv = tl.load(b_e + kc[:, None].to(tl.int64) * stride_bk + nc[None, :].to(tl.int64) * stride_bn,
                             mask=km[:, None] & nm[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(av[:, None] * bv, axis=0)
        tl.store(out_ptr + r64 * stride_or + nc.to(tl.int64) * stride_on,
                 acc.to(out_ptr.dtype.element_ty), mask=nm)

    @triton.jit
    def _g4_wgrad_exact_kernel(
        a_ptr, b_ptr, offs_ptr, out_ptr,
        R, M, N, stride_ar, stride_am, stride_br, stride_bn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ACC_FP64: tl.constexpr,
    ):
        """Device-only capture-safe exact K-grouped wgrad `out[e] = a[rows_e]^T @ b[rows_e]` (any dtype/width)."""
        pid = tl.program_id(0)
        e = tl.program_id(1)
        nt_n = tl.cdiv(N, BN)
        pm = pid // nt_n
        pn = pid % nt_n
        r_end = tl.minimum(tl.maximum(tl.load(offs_ptr + e), 0), R)
        r_beg = tl.minimum(tl.maximum(tl.load(offs_ptr + e - 1, mask=e > 0, other=0), 0), R)
        mc = pm * BM + tl.arange(0, BM)
        nc = pn * BN + tl.arange(0, BN)
        mm = mc < M
        nm = nc < N
        acc = tl.zeros([BM, BN], dtype=tl.float64 if ACC_FP64 else tl.float32)
        if r_end > r_beg:
            for r0 in range(r_beg, r_end, BK):
                rows = r0 + tl.arange(0, BK)
                rk = (rows >= 0) & (rows < r_end)
                r64 = rows.to(tl.int64)
                if ACC_FP64:
                    at = tl.load(
                        a_ptr + r64[None, :] * stride_ar + mc[:, None].to(tl.int64) * stride_am,
                        mask=mm[:, None] & rk[None, :], other=0.0,
                    ).to(tl.float64)
                    bt = tl.load(
                        b_ptr + r64[:, None] * stride_br + nc[None, :].to(tl.int64) * stride_bn,
                        mask=rk[:, None] & nm[None, :], other=0.0,
                    ).to(tl.float64)
                else:
                    at = tl.load(
                        a_ptr + r64[None, :] * stride_ar + mc[:, None].to(tl.int64) * stride_am,
                        mask=mm[:, None] & rk[None, :], other=0.0,
                    ).to(tl.float32)
                    bt = tl.load(
                        b_ptr + r64[:, None] * stride_br + nc[None, :].to(tl.int64) * stride_bn,
                        mask=rk[:, None] & nm[None, :], other=0.0,
                    ).to(tl.float32)
                acc += tl.sum(at[:, :, None] * bt[None, :, :], axis=1)
        tl.store(
            out_ptr + e.to(tl.int64) * M * N + mc.to(tl.int64)[:, None] * N + nc[None, :].to(tl.int64),
            acc.to(out_ptr.dtype.element_ty),
            mask=mm[:, None] & nm[None, :],
        )


def g4_gmm_rows_exact(
    a: torch.Tensor, b_ekn: torch.Tensor, offs: torch.Tensor, *, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Device-only capture-safe exact row-grouped GEMM `[R, K] @ [E, K, N] -> [R, N]` (FP16/BF16/FP32/FP64)."""
    if a.ndim != 2 or b_ekn.ndim != 3:
        raise ValueError(
            f"g4_gmm_rows_exact: expected 2-D a and 3-D b_ekn, got {tuple(a.shape)} and {tuple(b_ekn.shape)}"
        )
    r, k_dim = int(a.shape[0]), int(a.shape[1])
    e, k_b, n_out = (int(v) for v in b_ekn.shape)
    if k_dim != k_b:
        raise ValueError(f"g4_gmm_rows_exact: K dimension mismatch a={tuple(a.shape)} vs b_ekn={tuple(b_ekn.shape)}")
    if offs.ndim != 1 or int(offs.numel()) != e:
        raise ValueError(f"g4_gmm_rows_exact: offs must be 1-D with length {e}, got shape {tuple(offs.shape)}")
    odt = out_dtype if out_dtype is not None else a.dtype
    out = torch.empty((r, n_out), device=a.device, dtype=odt)
    if r == 0 or n_out == 0:
        return out
    if e == 0 or k_dim == 0:
        return out.zero_()
    offs_i = (offs if offs.dtype == torch.int32 else offs.to(torch.int32)).contiguous()
    acc_fp64 = (odt == torch.float64) or (a.dtype == torch.float64) or (b_ekn.dtype == torch.float64)
    if _HAS_TRITON and a.is_cuda:
        bn, bk = 16, 32
        grid = (r, triton.cdiv(n_out, bn))
        ck = _g4_gmm_rows_exact_kernel[grid](
            a, b_ekn, offs_i, out, e, k_dim, n_out,
            a.stride(0), a.stride(1), b_ekn.stride(0), b_ekn.stride(1), b_ekn.stride(2), out.stride(0), out.stride(1),
            BLOCK_N=bn, BLOCK_K=bk, ACC_FP64=acc_fp64, num_warps=4,
        )
        _record(("g4_gmm_rows_exact", a.dtype, b_ekn.dtype, odt), ck)
        return out
    compute_dt = torch.float64 if acc_fp64 else (torch.float32 if odt == torch.float32 else a.dtype)
    return _so_eo._gmm_rows(a.to(compute_dt), b_ekn.to(compute_dt), offs_i, out_dtype=odt)


def g4_gmm_rows_fp64(a: torch.Tensor, b_ekn: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Device-only capture-safe FP64 row-grouped GEMM `[R, K] @ [E, K, N] -> [R, N]` (FP64)."""
    return g4_gmm_rows_exact(a, b_ekn, offs, out_dtype=torch.float64)


def g4_wgrad_exact(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int, *, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Device-only capture-safe exact K-grouped wgrad `dW[e] = a[rows_e]^T @ b[rows_e]` (any dtype/width)."""
    if offs.ndim != 1 or int(offs.numel()) != int(e):
        raise ValueError(f"g4_wgrad_exact: offs must be 1-D with length {int(e)}, got shape {tuple(offs.shape)}")
    m_dim, n_dim = int(a.shape[1]), int(b.shape[1])
    odt = out_dtype if out_dtype is not None else b.dtype
    out = torch.empty((e, m_dim, n_dim), device=b.device, dtype=odt)
    if e == 0 or m_dim == 0 or n_dim == 0 or int(a.shape[0]) == 0:
        return out.zero_()
    if e > 65535:
        raise ValueError("g4_wgrad_exact: more than 65535 experts")
    offs_i = (offs if offs.dtype == torch.int32 else offs.to(torch.int32)).contiguous()
    acc_fp64 = (odt == torch.float64) or (a.dtype == torch.float64) or (b.dtype == torch.float64)
    if _HAS_TRITON and b.is_cuda:
        bm, bn, bk = (8, 8, 16) if acc_fp64 else (16, 16, 16)
        grid = (triton.cdiv(m_dim, bm) * triton.cdiv(n_dim, bn), e)
        r_rows = min(int(a.shape[0]), int(b.shape[0]))
        ck = _g4_wgrad_exact_kernel[grid](
            a, b, offs_i, out, r_rows, m_dim, n_dim,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            BM=bm, BN=bn, BK=bk, ACC_FP64=acc_fp64, num_warps=4,
        )
        _record(("g4_wgrad_exact", a.dtype, b.dtype, odt), ck)
        return out
    compute_dt = torch.float64 if acc_fp64 else torch.float32
    return _so_eo._gmm_k(a.to(compute_dt).t(), b.to(compute_dt), offs_i, e, out_dtype=odt)


def _zero_gate_rows_(g: torch.Tensor, gate_r: torch.Tensor) -> torch.Tensor:
    r, d = int(g.shape[0]), int(g.shape[1])
    if gate_r.dim() != 1 or int(gate_r.shape[0]) != r:
        raise ValueError(f"_zero_gate_rows_: gate_r must have shape ({r},), got {tuple(gate_r.shape)}")
    if r == 0:
        return g
    gate_c = gate_r.contiguous()
    if _HAS_TRITON and g.is_cuda and g.stride(1) == 1:
        block_d = min(256, _next_pow2(d))
        grid = (triton.cdiv(r, 32), triton.cdiv(d, block_d))
        ck = _g4_zero_gate_rows_kernel[grid](g, gate_c, r, d, g.stride(0), BLOCK_R=32, BLOCK_D=block_d, num_warps=4)
        _record(("g4_zero_gate_rows", g.dtype, block_d), ck)
        return g
    return g.masked_fill_((gate_c == 0)[:, None], 0)


def refine_zero_gate_dgate_(
    dgate_r: torch.Tensor,
    h: torch.Tensor,
    w2_c: torch.Tensor,
    dout: torch.Tensor,
    src: torch.Tensor,
    offs: torch.Tensor,
    gate_r: torch.Tensor,
    act: int,
    *,
    check_active_nonfinite: bool = False,
) -> torch.Tensor:
    """In-place exact Stage-0 `reference.py:52` dgate refinement on `gate_r == 0` rows (0 host sync on CUDA)."""
    r = int(dgate_r.shape[0])
    e, d_out, f = (int(v) for v in w2_c.shape)
    s = int(dout.shape[0])
    if r == 0 or e == 0 or s == 0:
        return dgate_r
    gate_c = gate_r.contiguous()
    src_c = src.contiguous()
    offs_c = offs.contiguous()
    if (
        _HAS_TRITON
        and dgate_r.is_cuda
        and dgate_r.is_contiguous()
        and dgate_r.dtype in (torch.float32, torch.float64)
        and gate_c.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    ):
        proj_fp64 = (h.dtype == torch.float64) or (w2_c.dtype == torch.float64) or (dout.dtype == torch.float64)
        bd, bf = (8, 32) if proj_fp64 else (16, 128)
        if not bool(check_active_nonfinite):
            block_r = 64
            ck = _g4_zero_gate_exact_dgate_tiled_kernel[(triton.cdiv(r, block_r),)](
                h, w2_c, dout, src_c, offs_c, gate_c, dgate_r,
                r, e, s, d_out, f, h.stride(0), w2_c.stride(0), w2_c.stride(1), w2_c.stride(2), dout.stride(0),
                ACT=int(act), BLOCK_R=block_r, BLOCK_D=bd, BLOCK_F=bf,
                OUT_FP64=(dgate_r.dtype == torch.float64), PROJ_FP64=proj_fp64,
                num_warps=4,
            )
            _record(
                ("g4_zero_gate_exact_dgate_tiled", h.dtype, gate_c.dtype, dgate_r.dtype, int(act), block_r),
                ck,
            )
            return dgate_r
        ck = _g4_zero_gate_exact_dgate_kernel[(r,)](
            h, w2_c, dout, src_c, offs_c, gate_c, dgate_r,
            e, s, d_out, f, h.stride(0), w2_c.stride(0), w2_c.stride(1), w2_c.stride(2), dout.stride(0),
            ACT=int(act), BLOCK_D=bd, BLOCK_F=bf,
            OUT_FP64=(dgate_r.dtype == torch.float64), PROJ_FP64=proj_fp64,
            CHECK_ACTIVE_NONFINITE=True, num_warps=4,
        )
        _record(
            ("g4_zero_gate_exact_dgate", h.dtype, gate_c.dtype, dgate_r.dtype, int(act), True),
            ck,
        )
        return dgate_r
    # Pure-PyTorch / CPU exact path (matches reference.py:52 bit-for-bit)
    z_mask = gate_c == 0
    if not bool(z_mask.any()):
        return dgate_r
    # Forward projection precision matches forward (`h.dtype`/`w2_c.dtype`, FP32 accumulate for BF16/FP16/FP32,
    # NEVER widened to FP64 just because `gate.dtype == torch.float64`); only the sanitized dot product promotes!
    proj_dt = torch.float64 if (h.dtype == torch.float64 or w2_c.dtype == torch.float64) else torch.float32
    acc_dt = torch.float64 if (gate_c.dtype == torch.float64 or h.dtype == torch.float64 or dgate_r.dtype == torch.float64) else torch.float32
    starts = [0] + offs_c.tolist()
    for ex in range(e):
        s0, s1 = max(0, min(starts[ex], r)), max(0, min(starts[ex + 1], r))
        if s1 <= s0:
            continue
        sub_z = z_mask[s0:s1]
        if not bool(sub_z.any()):
            continue
        rows_ex = torch.nonzero(sub_z, as_tuple=False).reshape(-1) + s0
        h_z = h.index_select(0, rows_ex)
        if int(act) == 0:
            g_z = h_z[:, :f].to(proj_dt)
            u_z = h_z[:, f:].to(proj_dt)
            a_z_fwd = (g_z * torch.sigmoid(g_z) * u_z).to(h.dtype)
        else:
            g_z = h_z.to(proj_dt)
            rl_z = torch.where(g_z != g_z, g_z, g_z.clamp_min(0.0))
            a_z_fwd = (rl_z * rl_z).to(h.dtype)
        a_bad = ~torch.isfinite(a_z_fwd).all(dim=1)
        # Reconstruct forward W2 projection in forward operand/accumulation dtype BEFORE testing finiteness.
        if a_z_fwd.dtype == w2_c.dtype == dout.dtype:
            o_z_raw = a_z_fwd @ w2_c[ex].t()
        else:
            o_z_raw = (a_z_fwd.to(proj_dt) @ w2_c[ex].to(proj_dt).t()).to(dout.dtype)
        o_fin = torch.where(
            torch.isfinite(o_z_raw),
            o_z_raw.to(acc_dt),
            torch.zeros(o_z_raw.shape, device=o_z_raw.device, dtype=acc_dt),
        )
        o_fin = torch.where(a_bad[:, None], torch.zeros_like(o_fin), o_fin)
        src_z = src_c.index_select(0, rows_ex).long()
        in_s = (src_z >= 0) & (src_z < s)
        dy_z = dout.index_select(0, src_z.clamp(0, max(s - 1, 0))).to(acc_dt)
        dy_z = torch.where(in_s[:, None], dy_z, torch.zeros_like(dy_z))
        # Sanitize ONLY `o_fin` and multiply `o_fin * dy_z` directly so `[0, 1] · [NaN/Inf, 1]` -> NaN;
        # always write the exact post-W2 result unconditionally for every `gate == 0` row.
        dg_z = (o_fin * dy_z).sum(dim=1)
        dgate_r.index_copy_(0, rows_ex, dg_z.to(dgate_r.dtype))
    return dgate_r


def _refine_dgate_for_upstream_bwd(
    dgate: torch.Tensor,
    dout: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w2: torch.Tensor,
    h: torch.Tensor,
    perm: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    k: int,
    act: int,
) -> torch.Tensor:
    """Apply Stage-0 post-W2 zero-gate refinement to `dgate` returned by upstream `_so_eo.expert_ffn_bwd`."""
    s = int(dout.shape[0])
    e = int(w2.shape[0])
    if s == 0 or e == 0 or int(perm.numel()) == 0:
        return dgate
    dout_c = dout.to(x.dtype).contiguous()
    w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
    src = torch.div(perm, int(k), rounding_mode="floor")
    gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
    dg_dt = torch.float64 if (gate.dtype == torch.float64 or x.dtype == torch.float64) else torch.float32
    dgate_r = dgate.reshape(-1).index_select(0, perm).to(dg_dt).contiguous()
    refine_zero_gate_dgate_(dgate_r, h, w2_c, dout_c, src, offs, gate_r, act, check_active_nonfinite=True)
    inv_l = inv.long()
    dg = dgate_r.index_select(0, inv_l.clamp(0, int(dgate_r.shape[0]) - 1))
    valid_inv = (inv_l >= 0) & (inv_l < offs[-1].long())
    dg = torch.where(valid_inv, dg, torch.zeros_like(dg))
    return dg.view(s, int(k)).to(gate.dtype)


# =============================================================================
# 2. Grouped GEMM helpers (CUTLASS `F.grouped_mm` for BF16 CUDA; exact loop fallback otherwise)
# =============================================================================


def _needs_wide_gate_bwd(x_dtype: torch.dtype, gate_dtype: torch.dtype) -> bool:
    """True when `gate` has wider dynamic range than `x` (e.g. FP64 gate with non-FP64 x, or FP32 gate with FP16 x)."""
    return (gate_dtype == torch.float64 and x_dtype != torch.float64) or (
        x_dtype == torch.float16 and gate_dtype in (torch.float32, torch.float64)
    )


def _gmm_rows(a: torch.Tensor, b_ekn: torch.Tensor, offs: torch.Tensor,
              out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """out[rows_e] = a[rows_e] @ b_ekn[e]  (a [R, K], b [E, K, N]) -> [R, N]."""
    r, k_dim, n = int(a.shape[0]), int(a.shape[1]), int(b_ekn.shape[2])
    if r == 0:
        return a.new_zeros((0, n), dtype=out_dtype or a.dtype)
    if a.is_cuda and a.dtype == torch.bfloat16 and b_ekn.dtype == torch.bfloat16:
        a_16b = (a.data_ptr() % 16 == 0) and (a.stride(1) == 1) and ((a.stride(0) * 2) % 16 == 0)
        b_16b = (b_ekn.data_ptr() % 16 == 0) and (
            (b_ekn.stride(1) == 1 and (b_ekn.stride(2) * 2) % 16 == 0 and (b_ekn.stride(0) * 2) % 16 == 0)
            or (b_ekn.stride(2) == 1 and (b_ekn.stride(1) * 2) % 16 == 0 and (b_ekn.stride(0) * 2) % 16 == 0)
        )
        if (k_dim % 8 == 0) and (n % 8 == 0) and a_16b and b_16b:
            if out_dtype is not None and out_dtype != a.dtype:
                return F.grouped_mm(a, b_ekn, offs=offs, out_dtype=out_dtype)
            # Rows >= offs[-1] (zero-expert sentinel slots) are left unwritten by grouped_mm, exactly like the
            # production Triton kernels; every consumer (act_bwd -> dgate masked by `inv >= offs[-1]`, K-grouped dW
            # bounded by offs, `combine(..., offs)` HAS_LIMIT) excludes them, so no extra full-tensor pass is needed.
            return F.grouped_mm(a, b_ekn, offs=offs)
        a_c = a if a.is_contiguous() else a.contiguous()
        out = _so_tg.grouped_rows(a_c, b_ekn, offs, b_ekn.stride(1), b_ekn.stride(2), n, k_dim)
        return out.to(out_dtype) if (out_dtype is not None and out.dtype != out_dtype) else out
    if a.is_cuda and _HAS_TRITON:
        return g4_gmm_rows_exact(a, b_ekn, offs, out_dtype=out_dtype)
    return _so_eo._gmm_rows(a, b_ekn, offs, out_dtype=out_dtype)


def _gmm_k(a_t: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int,
           out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """dW[e] = a_t[:, rows_e] @ b[rows_e]  (a_t [M, R], b [R, N]) -> [E, M, N]; empty experts exact 0 on EVERY path.

    `out_dtype=torch.float32` (FP32 master weights, Task G9-A): torch 2.15 `F.grouped_mm` cannot emit FP32 from BF16
    operands, so the K-grouped GEMM runs on G4's fixed-config Triton `g4_wgrad_fp32` (FP32 accumulate AND FP32
    output, bit-identical to upstream `wgrad(out_dtype=fp32)`; empty experts store the zero accumulator)."""
    m, n = int(a_t.shape[0]), int(b.shape[1])
    odt = out_dtype if out_dtype is not None else b.dtype
    if e == 0:
        return b.new_zeros((0, m, n), dtype=odt)
    if b.shape[0] == 0:
        return b.new_zeros((e, m, n), dtype=odt)
    if odt != b.dtype:
        if (_HAS_TRITON and b.is_cuda and b.dtype in (torch.bfloat16, torch.float16) and a_t.dtype == b.dtype
                and odt == torch.float32 and int(offs.numel()) == int(e)):
            return g4_wgrad_fp32(a_t.t(), b, offs, e)
        if _HAS_TRITON and b.is_cuda and int(offs.numel()) == int(e) and e <= 65535:
            return g4_wgrad_exact(a_t.t(), b, offs, e, out_dtype=odt)
        if b.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("_gmm_k: no capture-safe kernel for this out_dtype / operand dtype combination")
        out = b.new_zeros((e, m, n), dtype=odt)
        starts = [0] + offs.tolist()
        for ex in range(e):  # reference path for exotic dtype combos (CPU; host sync)
            s0, s1 = starts[ex], starts[ex + 1]
            if s1 > s0:
                out[ex] = a_t[:, s0:s1].to(odt) @ b[s0:s1].to(odt)
        return out
    if b.is_cuda and b.dtype == torch.bfloat16 and a_t.dtype == torch.bfloat16:
        a_16b = (a_t.data_ptr() % 16 == 0) and (
            (a_t.stride(0) == 1 and (a_t.stride(1) * 2) % 16 == 0)
            or (a_t.stride(1) == 1 and (a_t.stride(0) * 2) % 16 == 0)
        )
        b_16b = (b.data_ptr() % 16 == 0) and (
            (b.stride(0) == 1 and (b.stride(1) * 2) % 16 == 0)
            or (b.stride(1) == 1 and (b.stride(0) * 2) % 16 == 0)
        )
        if (m % 8 == 0) and (n % 8 == 0) and a_16b and b_16b:
            dw = F.grouped_mm(a_t, b, offs=offs)
            counts = torch.diff(offs, prepend=offs.new_zeros(1))
            return torch.where((counts > 0)[:, None, None], dw, torch.zeros_like(dw))
        if _HAS_TRITON and int(offs.numel()) == int(e):
            return g4_wgrad_fp32(a_t.t(), b, offs, e).to(odt)
        return _so_tg.wgrad_exact(a_t.t().contiguous(), b.contiguous(), offs, e, out_dtype=odt)
    if _HAS_TRITON and b.is_cuda and int(offs.numel()) == int(e) and e <= 65535:
        return g4_wgrad_exact(a_t.t(), b, offs, e, out_dtype=odt)
    dw = _so_eo._gmm_k(a_t, b, offs, e)
    if dw.is_cuda and dw.shape[0] == offs.numel():  # native grouped_mm leaves empty groups undefined on some builds
        counts = torch.diff(offs, prepend=offs.new_zeros(1))
        dw = torch.where((counts > 0)[:, None, None], dw, torch.zeros_like(dw))
    return dw


def _gmm_k_fp32(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int) -> torch.Tensor:
    """Direct-FP32 K-grouped weight grad: dW[e] = a[rows_e]^T @ b[rows_e] -> [E, M, N] float32.

    Preserves full 23-bit FP32 accumulation directly into FP32 master gradients (zero BF16 truncation
    and zero `ToCopyBackward0`), and writes exact 0.0 for empty expert slices (`offs[e] <= offs[e-1]`).
    """
    m, n = int(a.shape[1]), int(b.shape[1])
    if e == 0:
        return b.new_zeros((0, m, n), dtype=torch.float32)
    if b.shape[0] == 0:
        return b.new_zeros((e, m, n), dtype=torch.float32)
    if (_HAS_TRITON and b.is_cuda and b.dtype in (torch.bfloat16, torch.float16) and a.dtype == b.dtype
            and int(offs.numel()) == int(e) and e <= 65535):
        return g4_wgrad_fp32(a, b, offs, e)
    if b.is_cuda and b.dtype == torch.bfloat16 and a.dtype == torch.bfloat16:
        ac = a if a.is_contiguous() else a.contiguous()
        bc = b if b.is_contiguous() else b.contiguous()
        return _so_tg.wgrad_exact(ac, bc, offs, e, out_dtype=torch.float32)
    return _so_eo._gmm_k(a.t(), b, offs, e, out_dtype=torch.float32)


# =============================================================================
# 3. Custom ops: forward (upstream, bit-identical) + CUTLASS backward
# =============================================================================


def _fwd_fp64_gate(
    x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1_c: torch.Tensor, w2_c: torch.Tensor, act: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture-safe forward for FP64 gate with narrower `x` (promotes `o * gate` to FP64 before casting to `x.dtype`)."""
    s, k = int(idx.shape[0]), int(idx.shape[1])
    e = int(w1_c.shape[0])
    perm, inv, offs = _so_eo._route_meta(idx, e)
    r = int(perm.numel())
    if x.is_cuda and r > 0 and e > 0:
        te, ts = _so_tg.build_tile_map(offs, r, 128)
    else:
        te = idx.new_empty(0, dtype=torch.int32)
        ts = idx.new_empty(0, dtype=torch.int32)
    if r == 0 or e == 0:
        return x.new_zeros((s, int(w2_c.shape[1]))), x.new_empty((r, int(w1_c.shape[1]))), perm, inv, offs, te, ts
    src = torch.div(perm, k, rounding_mode="floor")
    xs = x.index_select(0, src.long())
    h = g4_gmm_rows_exact(xs, w1_c.transpose(1, 2), offs, out_dtype=x.dtype)
    if x.is_cuda:
        a = _so_eo.act_fwd(h, act)
    else:
        if act == 0:
            f = h.shape[1] // 2
            a = (F.silu(h[:, :f]) * h[:, f:]).to(x.dtype)
        else:
            rl = torch.where(h != h, h, h.clamp_min(0))
            a = (rl * rl).to(x.dtype)
    o = g4_gmm_rows_exact(a, w2_c.transpose(1, 2), offs, out_dtype=x.dtype)
    gflat = gate.reshape(-1).contiguous()
    inv_l = inv.long()
    live = (gflat != 0) & (inv_l >= 0) & (inv_l < offs[-1].long())
    o_m = o.index_select(0, inv_l.clamp(0, max(int(o.shape[0]) - 1, 0)))
    out = torch.where(live[:, None], o_m.to(torch.float64) * gflat.to(torch.float64)[:, None], 0.0)
    out = out.view(s, k, int(w2_c.shape[1])).sum(1).to(x.dtype)
    return out, h, perm, inv, offs, te, ts


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_fwd_v1", mutates_args=())
def g4_expert_ffn_fwd(
    x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, act: int,
    dau_cutlass_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Exact production forward (same kernels, same saved H / routing metadata); cast FP32 masters inside forward
    # so autograd backward emits direct FP32 dW1/dW2 without `ToCopyBackward0`.
    w1_c = w1.to(x.dtype).contiguous() if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
    if gate.dtype == torch.float64 and x.dtype != torch.float64:
        return _fwd_fp64_gate(x, idx, gate, w1_c, w2_c, act)
    out, h, perm, inv, offs, te, ts = _so_eo.expert_ffn_fwd(x, idx, gate, w1_c, w2_c, act)
    return out, h, perm, inv, offs, te, ts


@g4_expert_ffn_fwd.register_fake
def _(x, idx, gate, w1, w2, act, dau_cutlass_bf16=False):
    s, k = idx.shape
    r = s * k
    out = x.new_empty(s, w2.shape[1])
    h = x.new_empty(r, w1.shape[1])
    perm = idx.new_empty(r, dtype=torch.int64)
    inv = idx.new_empty(r, dtype=torch.int32)
    offs = idx.new_empty(w1.shape[0], dtype=torch.int32)
    p = (r + 127) // 128 + w1.shape[0]
    return out, h, perm, inv, offs, idx.new_empty(p, dtype=torch.int32), idx.new_empty(p, dtype=torch.int32)


def _bwd_impl(
    dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    h: torch.Tensor, perm: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor, te: torch.Tensor,
    ts: torch.Tensor, k: int, act: int, dau_cutlass_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s = int(dout.shape[0])
    e = int(w1.shape[0])
    dout = dout.to(x.dtype).contiguous()
    w1_c = w1.to(x.dtype).contiguous() if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
    src = perm // k
    gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
    if dau_cutlass_bf16:
        # "fast": dAu on CUTLASS too. torch 2.15 `grouped_mm` only emits mat_a's dtype, so dAu is rounded to BF16
        # before the SwiGLU-bwd row dot (router-grad rel. error ~1e-3 vs production's FP32-register dAu).
        dog, xs = _gather2(dout, x, src, gate_r, mask_a=False, mask_b=True)  # unmasked dOg feeds dAu; xs masked on gate==0
        dau = _gmm_rows(dog, w2_c, offs)
        dh, aw, dgate_r = _so_eo.act_bwd(h, dau, gate_r, act)
        del dau
        _zero_gate_rows_(dog, gate_r)                       # gate==0 rows dropped from dW2 (production semantics)
    else:
        # default "exact": production fused `gather_dau_dswiglu` (dAu stays FP32 in registers -> dH / Aw / dgate
        # bit-identical to production) + ONE gather launch for the dW K-operands (gate==0 rows of BOTH dOg & xs
        # masked to exact 0 in-kernel, NaN-safe).
        dh, aw, dgate_r = _so_tg.gather_dau_dswiglu(dout, src, w2_c, offs, h, gate_r, tile_map=(te, ts), act=act)
        dog, xs = _gather2(dout, x, src, gate_r, mask_a=True, mask_b=True)
    # Post-W2 zero-gate finite isolation + active 0*Inf->NaN parity (Stage-0 reference.py:41-52 on public G4 backward)
    refine_zero_gate_dgate_(dgate_r, h, w2_c, dout, src, offs, gate_r, act, check_active_nonfinite=True)
    # 5. weight grads (direct FP32 accumulation when master weights are FP32; CUTLASS BF16 + empty-zero otherwise)
    dw2 = _gmm_k_fp32(dog, aw, offs, e) if w2.dtype == torch.float32 else _gmm_k(dog.t(), aw, offs, e)
    del dog, aw
    dw1 = _gmm_k_fp32(dh, xs, offs, e) if w1.dtype == torch.float32 else _gmm_k(dh.t(), xs, offs, e)
    del xs
    # 6. input grad (mask gate==0 routes before combine so 0 * NaN in inactive W1 cannot poison dX)
    dxs = _gmm_rows(dh, w1_c, offs)      # [R, Din]
    dx = _so_eo.combine(dxs, inv, gate.reshape(-1).contiguous(), s, k, x.dtype, offs, gate_mask_only=True)
    inv_l = inv.long()
    if dgate_r.shape[0] > 0:
        dg = dgate_r.index_select(0, inv_l.clamp(0, dgate_r.shape[0] - 1))
    else:
        dg = dgate_r.new_zeros(inv_l.shape)
    if e > 0:  # zero-expert sentinel & OOB slots get exactly zero gate gradient
        valid_inv = (inv_l >= 0) & (inv_l < offs[-1].long())
        dg = torch.where(valid_inv, dg, torch.zeros_like(dg))
    dgate = dg.view(s, k).to(gate.dtype)
    return dx, dgate, dw1.to(w1.dtype) if dw1.dtype != w1.dtype else dw1, dw2.to(w2.dtype) if dw2.dtype != w2.dtype else dw2


def _bwd_wide_gate_v1(
    dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    h: torch.Tensor, perm: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor, te: torch.Tensor,
    ts: torch.Tensor, k: int, act: int, dau_cutlass_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from second_opt.vos.sm103_speedups import g8_gmoe_gather_opt as _g8

    src = torch.div(perm, int(k), rounding_mode="floor").to(torch.int32)
    slot = (perm - src.to(perm.dtype) * int(k)).to(torch.int32)
    w1_c = w1.to(x.dtype).contiguous() if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype).contiguous() if w2.dtype != x.dtype else w2
    dx, dgate, dw1, dw2 = _g8._bwd_v2_impl(
        dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts,
        int(k), int(act), (_g8.DAU_CUTLASS_BF16 if dau_cutlass_bf16 else _g8.DAU_PROD_FUSED),
        w1.dtype == torch.float32, w2.dtype == torch.float32,
    )
    if dw1.dtype != w1.dtype:
        dw1 = dw1.to(w1.dtype)
    if dw2.dtype != w2.dtype:
        dw2 = dw2.to(w2.dtype)
    return dx, dgate, dw1, dw2


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_bwd_v1", mutates_args=())
def g4_expert_ffn_bwd(
    dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    h: torch.Tensor, perm: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor, te: torch.Tensor,
    ts: torch.Tensor, k: int, act: int, dau_cutlass_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _needs_wide_gate_bwd(x.dtype, gate.dtype):
        return _bwd_wide_gate_v1(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act, dau_cutlass_bf16)
    return _bwd_impl(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act, dau_cutlass_bf16)


@g4_expert_ffn_bwd.register_fake
def _(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act, dau_cutlass_bf16=False):
    return x.new_empty(x.shape), gate.new_empty(gate.shape), w1.new_empty(w1.shape), w2.new_empty(w2.shape)


def _setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, idx, gate, w1, w2, act, dau_cutlass_bf16 = inputs
    _, h, perm, inv, offs, te, ts = output
    ctx.mark_non_differentiable(h, perm, inv, offs, te, ts)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, gate, w1, w2, h, perm, inv, offs, te, ts)
    ctx.k = int(idx.shape[1])
    ctx.act = int(act)
    ctx.dau_fast = bool(dau_cutlass_bf16)


def _backward(ctx: Any, dout, _dh, _dperm, _dinv, _doffs, _dte, _dts):
    x, gate, w1, w2, h, perm, inv, offs, te, ts = ctx.saved_tensors
    if dout is None:
        dout = torch.zeros(x.shape[0], w2.shape[1], device=x.device, dtype=x.dtype)
    if _needs_wide_gate_bwd(x.dtype, gate.dtype):
        dx, dgate, dw1, dw2 = g4_expert_ffn_bwd(
            dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, ctx.k, ctx.act, ctx.dau_fast
        )
    elif not (x.is_cuda and x.dtype == torch.bfloat16):
        # Non-BF16 same/narrow-gate path: exact upstream backward + post-W2 zero-gate isolation
        dx, dgate, dw1, dw2 = _so_eo.expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts,
                                                    ctx.k, ctx.act)
        dgate = _refine_dgate_for_upstream_bwd(dgate, dout, x, gate, w2, h, perm, inv, offs, ctx.k, ctx.act)
    else:
        dx, dgate, dw1, dw2 = g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, ctx.k,
                                                ctx.act, ctx.dau_fast)
    return dx, None, dgate, dw1, dw2, None, None


g4_expert_ffn_fwd.register_autograd(_backward, setup_context=_setup_ctx)

_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _fwd_autocast(x, idx, gate, w1, w2, act, dau_cutlass_bf16=False):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        # Preserve FP32 master weights across the autograd boundary so backward computes FP32 dW1/dW2 directly.
        w1_in = w1 if (dt == torch.bfloat16 and w1.dtype == torch.float32) else _ac_cast(w1, dt)
        w2_in = w2 if (dt == torch.bfloat16 and w2.dtype == torch.float32) else _ac_cast(w2, dt)
        return g4_expert_ffn_fwd(_ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
                                 w1_in, w2_in, act, dau_cutlass_bf16)


def _bwd_autocast(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act, dau_cutlass_bf16=False):
    with torch.amp.autocast("cuda", enabled=False):
        return g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act, dau_cutlass_bf16)


_AUTOCAST_LIB.impl("gmoe_expert_ffn_fwd_v1", _fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_expert_ffn_bwd_v1", _bwd_autocast, "AutocastCUDA")


def g4_expert_ffn(
    x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    act: str | int = "swiglu", *, dau_mode: str = "exact",
) -> torch.Tensor:
    """Drop-in for `second_opt.vos.gmoe.expert_ops.expert_ffn` with the CUTLASS BF16 backward.

    `dau_mode="exact"` (default): production fused FP32 dAu (dH / Aw / router grad bit-identical to production);
    `dau_mode="fast"`: dAu on CUTLASS BF16 as well (router-grad rel. error ~1e-3, faster).
    """
    if dau_mode not in ("exact", "fast"):
        raise ValueError(f"dau_mode must be 'exact' or 'fast', got {dau_mode!r}")
    a = _so_eo.ACTS[act] if isinstance(act, str) else int(act)
    if w1.shape[0] == 0 or not x.is_cuda:
        return _so_eo.expert_ffn(x, idx, gate, w1, w2, a)
    if (not torch.compiler.is_compiling()) and idx.is_cuda and idx.numel() and not torch.cuda.is_current_stream_capturing():
        torch._assert_async(((idx >= 0) & (idx <= w1.shape[0])).all(), "expert id out of range [0, E]")
    idx = torch.where((idx < 0) | (idx > w1.shape[0]), torch.full_like(idx, w1.shape[0]), idx).to(torch.int32)
    if idx.numel() > 2 ** 31 - 4096 or w1.shape[1] * w1.shape[2] >= 2 ** 31 or w2.shape[1] * w2.shape[2] >= 2 ** 31:
        raise ValueError("g4_expert_ffn: routed rows and per-expert weight size must be < 2^31")
    return g4_expert_ffn_fwd(x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(),
                             w2.contiguous(), a, dau_mode == "fast")[0]


# =============================================================================
# 4. Reversible instance-level patcher
# =============================================================================

_TAG = "_g4_bf16_bwd_dw_orig_forward"


def _gluon_dims_ok(mod: nn.Module) -> bool:
    """Walnut `RoutedExperts.forward` (layers.py:529): Gluon tcgen05 kernels only engage when d_in/d_out/d_ff <= 256,
    so a `use_gluon_*` flag on the H4-K4 512->384->512 experts must NOT bypass G4 (Task G9-A #2)."""
    return (int(getattr(mod, "d_in", 1 << 30)) <= 256 and int(getattr(mod, "d_out", 1 << 30)) <= 256
            and int(getattr(mod, "d_ff", 1 << 30)) <= 256)


def _g4_routed_experts_forward(self: nn.Module, x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, *,
                               route: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    dims_ok = _gluon_dims_ok(self)
    use_gluon = dims_ok and (
        bool(getattr(self, "use_gluon_fc2_combine_tma", False))
        or (bool(getattr(self, "use_gluon_infer_resident", False)) and (not self.training) and (not torch.is_grad_enabled()))
    )
    if use_gluon or not (x.is_cuda and x.dtype == torch.bfloat16) or not bool(getattr(self, "_g4_bwd_enabled", True)):
        return self.__dict__[_TAG](x, idx, gate, route=route)
    mode = str(getattr(self, "_g4_dau_mode", "exact"))
    if self.w1.dtype != x.dtype or self.w2.dtype != x.dtype:
        # FP32 (non-BF16) master weights: keep them at the autograd boundary so the backward emits dW in the masters'
        # dtype directly (FP32 accumulate + FP32 output), reusing valid ZeRO-1 BF16 shadows for the forward (G9-A #5)
        from second_opt.vos.sm103_speedups import g8_gmoe_gather_opt as _g8

        w1_sh, w2_sh = _g8.valid_bf16_shadows(self, x)
        return _g8.g8_expert_ffn_v2(
            x, idx, gate, self.w1, self.w2, self.act, route=route, w1_bf16=w1_sh, w2_bf16=w2_sh,
            dau_impl=(_g8.DAU_CUTLASS_BF16 if mode == "fast" else _g8.DAU_PROD_FUSED),
        )
    return g4_expert_ffn(x, idx, gate, self.w1, self.w2, self.act, dau_mode=mode)


def _unwrap(model: nn.Module) -> nn.Module:
    raw = model
    seen: set[int] = set()
    while id(raw) not in seen:
        seen.add(id(raw))
        nxt = getattr(raw, "module", None)
        if not isinstance(nxt, nn.Module):
            nxt = getattr(raw, "_orig_mod", None)
        if not isinstance(nxt, nn.Module):
            break
        raw = nxt
    return raw


def patch_gmoe_bf16_bwd_dw(model: nn.Module, *, enabled: bool = True, dau_mode: str = "exact") -> dict[str, Any]:
    """Route every `RoutedExperts` in `model` through the CUTLASS BF16 backward (forward unchanged)."""
    if dau_mode not in ("exact", "fast"):
        raise ValueError(f"dau_mode must be 'exact' or 'fast', got {dau_mode!r}")
    raw = _unwrap(model)
    n = 0
    for mod in raw.modules():
        if isinstance(mod, _SoRoutedExperts):
            if _TAG not in mod.__dict__:
                mod.__dict__[_TAG] = mod.forward
                mod.forward = types.MethodType(_g4_routed_experts_forward, mod)
            mod._g4_bwd_enabled = bool(enabled)
            mod._g4_dau_mode = dau_mode
            n += 1
    return {"patched_routed_experts": n, "enabled": bool(enabled), "dau_mode": dau_mode}


def unpatch_gmoe_bf16_bwd_dw(model: nn.Module) -> dict[str, Any]:
    raw = _unwrap(model)
    n = 0
    for mod in raw.modules():
        if isinstance(mod, _SoRoutedExperts) and _TAG in mod.__dict__:
            orig = mod.__dict__.pop(_TAG)
            if isinstance(orig, types.MethodType) and orig.__self__ is mod and orig.__func__ is _SoRoutedExperts.forward:
                mod.__dict__.pop("forward", None)
            else:
                mod.forward = orig
            mod.__dict__.pop("_g4_bwd_enabled", None)
            mod.__dict__.pop("_g4_dau_mode", None)
            n += 1
    return {"unpatched_routed_experts": n}


__all__ = [
    "clear_g4_caches",
    "g4_expert_ffn",
    "g4_expert_ffn_bwd",
    "g4_expert_ffn_fwd",
    "g4_wgrad_fp32",
    "get_g4_compiled_kernels",
    "patch_gmoe_bf16_bwd_dw",
    "unpatch_gmoe_bf16_bwd_dw",
]
