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
    ):
        """ga[r] = a[src[r]] (exact 0 where gate[r] == 0 if MASK_A), gb[r] = b[src[r]] in ONE launch."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = rows < R
        s = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        ma = rm[:, None] & (cols < Da)[None, :]
        if MASK_A:
            gr = tl.load(gate_ptr + rows, mask=rm, other=1.0)
            va = tl.load(a_ptr + s[:, None] * stride_a + cols[None, :], mask=ma & (gr != 0.0)[:, None], other=0.0)
        else:
            va = tl.load(a_ptr + s[:, None] * stride_a + cols[None, :], mask=ma, other=0.0)
        tl.store(ga_ptr + rows[:, None] * stride_ga + cols[None, :], va, mask=ma)
        mb = rm[:, None] & (cols < Db)[None, :]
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
        instead of HBM (upstream's (expert, mn_tile) order re-streamed them from HBM: 2.26 -> 0.89 ms for dW1 at
        R = 1M). Full BK chunks use TMA when USE_TMA, the ragged tail uses masked loads. Empty experts store 0.

        Barrier-scan waiver (documented, tested): the K loop runs `[offs[e-1], offs[e])` with `e = program_id(1)`.
        All threads of the CTA load the SAME two `offs` words (address = param + ctaid only), `offs` is read-only
        for the whole launch and the kernel has no atomics / global reductions, so the loop-latch predicate is
        CTA-uniform. The vendored `ptx_barrier_scan` taints every `ld.global` value and reports that latch; the
        test proves every reported predicate is thread-invariant with a %tid / shared-load aware analysis."""
        e = tl.program_id(1)
        pid = tl.program_id(0)
        nt_n = tl.cdiv(N, BN)
        pm = pid // nt_n
        pn = pid % nt_n
        r_beg = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        r_end = tl.maximum(tl.load(offs_ptr + e), r_beg)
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


# Fixed FP32-wgrad config (GB300, R = 1,048,576, E = 256, (mn_tile, expert) grid): dW1 768x512 0.892 ms (TMA) /
# 0.949 ms (pointer); dW2 512x384 0.563 / 0.588 ms -- vs upstream autotuned `_wgrad_kernel` FP32 2.262 / 1.196 ms and
# CUTLASS BF16-out `grouped_mm` 0.981 / 0.487 ms; bit-identical to upstream. 122 regs, 0/0/0 B under -O3 and RA2,
# 98,352 B SMEM (<= 99 KiB). (Upstream's autotune space has nw=8/BN=64 FP32 configs that spill 8 B under RA2.)
_WGRAD_FP32_CFG = dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=3)


def _tma_ok(t: torch.Tensor, block_cols: int) -> bool:
    return (t.stride(1) == 1 and t.data_ptr() % 16 == 0 and (t.stride(0) * t.element_size()) % 16 == 0
            and int(t.shape[1]) >= block_cols)


def g4_wgrad_fp32(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int) -> torch.Tensor:
    """FP32 dW [E, M, N] = per-expert a[rows_e]^T @ b[rows_e]  (a [R, M], b [R, N] BF16/FP16, offs [E] int32)."""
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
    ck = _g4_wgrad_fp32_kernel[grid](ad, bd, a, b, offs_i, out, m_dim, n_dim, a.stride(0), b.stride(0),
                                     BM=c["BM"], BN=c["BN"], BK=c["BK"], USE_TMA=use_tma,
                                     num_warps=c["num_warps"], num_stages=c["num_stages"])
    _record(("g4_wgrad_fp32", a.dtype, use_tma), ck)
    return out


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _gather2(
    a: torch.Tensor, b: torch.Tensor, src: torch.Tensor, gate_r: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """(a[src], b[src]); if `gate_r` is given, rows of the `a` gather with gate == 0 are exact zeros."""
    r = int(src.numel())
    da, db = int(a.shape[1]), int(b.shape[1])
    ga = a.new_empty((r, da))
    gb = b.new_empty((r, db))
    if r == 0:
        return ga, gb
    if _HAS_TRITON and a.is_cuda and a.dtype == b.dtype and a.stride(1) == 1 and b.stride(1) == 1:
        dmax = max(da, db)
        block_d = min(256, _next_pow2(dmax))
        block_r = 16
        grid = (triton.cdiv(r, block_r), triton.cdiv(dmax, block_d))
        mask_a = gate_r is not None
        ck = _g4_gather2_kernel[grid](
            a, b, src, gate_r if mask_a else src, ga, gb, r, da, db, a.stride(0), b.stride(0), ga.stride(0),
            gb.stride(0), BLOCK_R=block_r, BLOCK_D=block_d, MASK_A=mask_a, num_warps=4,
        )
        _record(("g4_gather2", a.dtype, block_d, mask_a), ck)
        return ga, gb
    sl = src.to(torch.long)
    ga, gb = a.index_select(0, sl), b.index_select(0, sl)
    if gate_r is not None:
        ga = ga.masked_fill((gate_r == 0)[:, None], 0)
    return ga, gb


def _zero_gate_rows_(g: torch.Tensor, gate_r: torch.Tensor) -> torch.Tensor:
    r, d = int(g.shape[0]), int(g.shape[1])
    if r == 0:
        return g
    if _HAS_TRITON and g.is_cuda and g.stride(1) == 1:
        block_d = min(256, _next_pow2(d))
        grid = (triton.cdiv(r, 32), triton.cdiv(d, block_d))
        ck = _g4_zero_gate_rows_kernel[grid](g, gate_r, r, d, g.stride(0), BLOCK_R=32, BLOCK_D=block_d, num_warps=4)
        _record(("g4_zero_gate_rows", g.dtype, block_d), ck)
        return g
    return g.masked_fill_((gate_r == 0)[:, None], 0)


# =============================================================================
# 2. Grouped GEMM helpers (CUTLASS `F.grouped_mm` for BF16 CUDA; exact loop fallback otherwise)
# =============================================================================


def _gmm_rows(a: torch.Tensor, b_ekn: torch.Tensor, offs: torch.Tensor,
              out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """out[rows_e] = a[rows_e] @ b_ekn[e]  (a [R, K], b [E, K, N]) -> [R, N]."""
    r, n = int(a.shape[0]), int(b_ekn.shape[2])
    if r == 0:
        return a.new_zeros((0, n), dtype=out_dtype or a.dtype)
    if a.is_cuda and a.dtype == torch.bfloat16 and b_ekn.dtype == torch.bfloat16:
        if out_dtype is not None and out_dtype != a.dtype:
            return F.grouped_mm(a, b_ekn, offs=offs, out_dtype=out_dtype)
        # Rows >= offs[-1] (zero-expert sentinel slots) are left unwritten by grouped_mm, exactly like the
        # production Triton kernels; every consumer (act_bwd -> dgate masked by `inv >= offs[-1]`, K-grouped dW
        # bounded by offs, `combine(..., offs)` HAS_LIMIT) excludes them, so no extra full-tensor pass is needed.
        return F.grouped_mm(a, b_ekn, offs=offs)
    return _so_eo._gmm_rows(a, b_ekn, offs)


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
        if b.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("_gmm_k: no capture-safe kernel for this out_dtype / operand dtype combination")
        out = b.new_zeros((e, m, n), dtype=odt)
        starts = [0] + offs.tolist()
        for ex in range(e):  # reference path for exotic dtype combos (FP32/FP64 operands; host sync)
            s0, s1 = starts[ex], starts[ex + 1]
            if s1 > s0:
                out[ex] = a_t[:, s0:s1].to(odt) @ b[s0:s1].to(odt)
        return out
    if b.is_cuda and b.dtype == torch.bfloat16 and a_t.dtype == torch.bfloat16:
        dw = F.grouped_mm(a_t, b, offs=offs)
        counts = torch.diff(offs, prepend=offs.new_zeros(1))
        return torch.where((counts > 0)[:, None, None], dw, torch.zeros_like(dw))
    dw = _so_eo._gmm_k(a_t, b, offs, e)
    if dw.is_cuda and dw.shape[0] == offs.numel():  # native grouped_mm leaves empty groups undefined on some builds
        counts = torch.diff(offs, prepend=offs.new_zeros(1))
        dw = torch.where((counts > 0)[:, None, None], dw, torch.zeros_like(dw))
    return dw


# =============================================================================
# 3. Custom ops: forward (upstream, bit-identical) + CUTLASS backward
# =============================================================================


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_fwd_v1", mutates_args=())
def g4_expert_ffn_fwd(
    x: torch.Tensor, idx: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, act: int,
    dau_cutlass_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Exact production forward (same kernels, same saved H / routing metadata).
    out, h, perm, inv, offs, te, ts = _so_eo.expert_ffn_fwd(x, idx, gate, w1, w2, act)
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
    src = perm // k
    gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
    if dau_cutlass_bf16:
        # "fast": dAu on CUTLASS too. torch 2.15 `grouped_mm` only emits mat_a's dtype, so dAu is rounded to BF16
        # before the SwiGLU-bwd row dot (router-grad rel. error ~1e-3 vs production's FP32-register dAu).
        dog, xs = _gather2(dout, x, src)                     # unmasked dOg feeds dAu
        dau = _gmm_rows(dog, w2, offs)
        dh, aw, dgate_r = _so_eo.act_bwd(h, dau, gate_r, act)
        del dau
        _zero_gate_rows_(dog, gate_r)                       # gate==0 rows dropped from dW2 (production semantics)
    else:
        # default "exact": production fused `gather_dau_dswiglu` (dAu stays FP32 in registers -> dH / Aw / dgate
        # bit-identical to production) + ONE gather launch for the dW K-operands (gate==0 rows of dOg masked to
        # exact 0 in-kernel, NaN-safe, same as production's `src_w2` drop).
        dh, aw, dgate_r = _so_tg.gather_dau_dswiglu(dout, src, w2, offs, h, gate_r, tile_map=(te, ts), act=act)
        dog, xs = _gather2(dout, x, src, gate_r)
    # 5. weight grads (K-grouped CUTLASS 2D-2D)
    dw2 = _gmm_k(dog.t(), aw, offs, e)   # [E, Dout, F]
    del dog, aw
    dw1 = _gmm_k(dh.t(), xs, offs, e)    # [E, H, Din]
    del xs
    # 6. input grad
    dxs = _gmm_rows(dh, w1, offs)        # [R, Din]
    dx = _so_eo.combine(dxs, inv, None, s, k, x.dtype, offs)
    dg = dgate_r.index_select(0, inv.long())
    if e > 0:  # zero-expert sentinel slots (sorted rows >= offs[-1]) get exactly zero gate gradient
        dg = torch.where(inv.long() >= offs[-1].long(), torch.zeros_like(dg), dg)
    dgate = dg.view(s, k).to(gate.dtype)
    return dx, dgate, dw1.to(w1.dtype), dw2.to(w2.dtype)


@torch.library.custom_op(f"{NS}::gmoe_expert_ffn_bwd_v1", mutates_args=())
def g4_expert_ffn_bwd(
    dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    h: torch.Tensor, perm: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor, te: torch.Tensor,
    ts: torch.Tensor, k: int, act: int, dau_cutlass_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    if not (x.is_cuda and x.dtype == torch.bfloat16):
        # FP32/FP64 (gradcheck / parity) path: exact upstream backward
        dx, dgate, dw1, dw2 = _so_eo.expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts,
                                                    ctx.k, ctx.act)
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
        return g4_expert_ffn_fwd(_ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
                                 _ac_cast(w1, dt), _ac_cast(w2, dt), act, dau_cutlass_bf16)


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
    if idx.dtype != torch.int32:
        if idx.is_cuda and idx.numel() and not torch.cuda.is_current_stream_capturing():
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
    use_gluon = dims_ok and (bool(getattr(self, "use_gluon_fc2_combine_tma", False)) or (
        bool(getattr(self, "use_gluon_infer_resident", False)) and (not self.training) and (not torch.is_grad_enabled())
    ))
    if use_gluon or not (x.is_cuda and x.dtype == torch.bfloat16) or not bool(getattr(self, "_g4_bwd_enabled", True)):
        return self.__dict__[_TAG](x, idx, gate, route=route)
    mode = str(getattr(self, "_g4_dau_mode", "exact"))
    if self.w1.dtype != x.dtype or self.w2.dtype != x.dtype:
        # FP32 (non-BF16) master weights: keep them at the autograd boundary so the backward emits dW in the masters'
        # dtype directly (FP32 accumulate + FP32 output), reusing valid ZeRO-1 BF16 shadows for the forward (G9-A #5)
        from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as _g8

        w1_sh, w2_sh = _g8.valid_bf16_shadows(self, x)
        return _g8.g8_expert_ffn_v2(x, idx, gate, self.w1, self.w2, self.act, route=route, w1_bf16=w1_sh,
                                    w2_bf16=w2_sh,
                                    dau_impl=(_g8.DAU_CUTLASS_BF16 if mode == "fast" else _g8.DAU_PROD_FUSED))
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
    "get_g4_compiled_kernels",
    "patch_gmoe_bf16_bwd_dw",
    "unpatch_gmoe_bf16_bwd_dw",
]
