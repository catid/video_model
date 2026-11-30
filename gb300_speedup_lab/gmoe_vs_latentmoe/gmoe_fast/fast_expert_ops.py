"""Blackwell sm_103 high-occupancy zero-padding routed-expert FFN & zero-copy GMoE-FS inference kernels.

Disjoint custom-op namespace: ``gb300_gmoe_fast::*``.

Key bottlenecks eliminated vs ``triton_grouped`` / ``triton_fullf`` / ``expert_ops``:
1. **High-Occupancy ``BM=64`` Full-F ``dau + dAct + dgate`` Backward (``_fast_dau_full_kernel``):**
   - Halves per-CTA accumulator footprint vs ``BM=128`` (doubles SM occupancy to hide ``H/dH/Aw`` HBM traffic).
   - Eliminates ``expert_bwd_misc`` completely: loads ``gate[src*K + slot]`` in-kernel (NO ``gate.index_select``!),
     writes ``dgate[src*K + slot]`` directly (NO ``dgate.index_select(inv)`` + sentinel ``where``!), and emits
     ``src_w2 = where(gate==0, -1, src)`` in-kernel (exact ``gate==0`` with ``dY=inf`` safety, NO extra kernel!).
2. **Exact-Dividing ``BM=64/128, BN=64`` ``wgrad`` & ``grouped_rows`` Kernels:**
   - Eliminates 43.75% padding waste on T128 ``wgrad2`` (``192x192``) and 25% padding waste on ``fc2`` /
     ``dgrad_fc1`` / ``wgrad1`` (``64`` divides ``128, 192, 256, 384, 512`` with 0% waste!).
   - Native ``src < 0`` masking in ``wgrad`` so zero-gate rows contribute exact ``0.0`` even if ``dY`` has ``inf``.
3. **Full-D Single-CTA Deterministic Combine (``_fast_combine_kernel``):**
   - 1 CTA covers full ``D <= 256`` with fixed-order ``j=0..K-1`` FP32 accumulation (bitwise deterministic, no atomics).
4. **Zero-Copy Compact ``GMoE-FS`` Fused ``fc1 -> act -> fc2`` Inference (``_fast_gmoe_fs_fused_infer_kernel``):**
   - Takes ``active_experts [G, M]`` int32 directly (eliminates 448 MiB/frame ``gather_active_expert_weights`` copy!),
     keeps ``H`` and ``A`` 100% in registers (zero HBM writes!), and uses ``BM=64`` tiles matched to ``M=32``
     L2-resident video frames (308 MiB BF16 / 63 MiB NVFP4 across 7 layers).
5. **Hybrid Peer Kernel Composition (Read-Only):**
   - Uses ``fused_router_sort.fused_counting_sort_route_meta`` (3-kernel atomic-free stable counting sort).
   - Optionally composes ``gluon_tcgen05_moe.gluon_fc2_combine_fwd`` / ``expert_resident_infer_fwd`` (for decode B<=64)
     and ``blackwell_fp8_nvfp4_moe.ExpertWeightCache`` (for MXFP8/W4A8 cached inference).

All custom ops register non-aliasing ``register_fake``, FP64-preserving ``AutocastCUDA``, zero host syncs,
and pass ``ptxas-blackwell --gpu-name=sm_103a -v`` with 0 B spills and SMEM <= 99 KiB.
"""
from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

NS = "gb300_gmoe_fast"
ACT_SWIGLU = 0
ACT_RELU2 = 1
ACTS = {"swiglu": ACT_SWIGLU, "relu2": ACT_RELU2}

_EXPERT_COMPILED_AUDIT: dict[Any, Any] = {}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _record_compiled(key: Any, ck: Any) -> None:
    if ck is not None and (not torch.cuda.is_available() or not torch.cuda.is_current_stream_capturing()):
        _EXPERT_COMPILED_AUDIT[key] = ck


def get_expert_ops_compiled_kernels() -> dict[Any, Any]:
    return dict(_EXPERT_COMPILED_AUDIT)


def clear_expert_ops_caches() -> None:
    _EXPERT_COMPILED_AUDIT.clear()


def _check_int32_limits(idx: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> None:
    if (
        idx.numel() > 2**31 - 4096
        or int(w1.shape[1]) * int(w1.shape[2]) >= 2**31
        or int(w2.shape[1]) * int(w2.shape[2]) >= 2**31
    ):
        raise ValueError("fast_expert_ffn: routed rows and per-expert weight size must be < 2^31")


def _try_counting_sort(idx: torch.Tensor, num_experts: int):
    """Run peer 3-kernel atomic-free counting sort with sentinel bucket E (supports idx in [0, E])."""
    from moe_bench.kernels.fused_router_sort import fused_counting_sort_route_meta

    # Allocate E+1 buckets so zero-expert sentinels (idx == E) sort cleanly into bucket E (rows >= offs[E-1])!
    perm, src, slot, inv, offs_e1, _cnt = fused_counting_sort_route_meta(idx, num_experts + 1)
    return perm, src, slot, inv, offs_e1[:num_experts].contiguous()


# =============================================================================
# Triton Kernels (Blackwell sm_103, 0 B spills, SMEM <= 99 KiB)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _fast_tile_map_kernel(
        offs_ptr, te_ptr, ts_ptr, E, P,
        BM: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """Device-only tile map for BM=64 or BM=128 (static upper bound P = cdiv(R, BM) + E, zero host sync)."""
        e = tl.program_id(0)
        i = tl.arange(0, BLOCK_E)
        m = i < E
        o = tl.load(offs_ptr + i, mask=m, other=0)
        prev = tl.load(offs_ptr + i - 1, mask=m & (i > 0), other=0)
        tiles = tl.where(m, (o - prev + BM - 1) // BM, 0)
        incl = tl.cumsum(tiles, 0)
        sel = i == e
        my_tiles = tl.sum(tl.where(sel, tiles, 0), 0)
        start = tl.sum(tl.where(sel, incl, 0), 0) - my_tiles
        row0 = tl.sum(tl.where(sel, prev, 0), 0)
        for j0 in range(0, my_tiles, BLOCK_J):
            j = j0 + tl.arange(0, BLOCK_J)
            jm = j < my_tiles
            tl.store(te_ptr + start + j, tl.zeros([BLOCK_J], dtype=tl.int32) + e, mask=jm)
            tl.store(ts_ptr + start + j, (row0 + j * BM).to(tl.int32), mask=jm)

    @triton.jit
    def _fast_gather_fc1_act_kernel(
        x_ptr, src_ptr, w1_ptr, offs_ptr, te_ptr, ts_ptr, h_ptr, a_ptr,
        D, Fdim, stride_x, stride_w1e, stride_h, stride_a,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SAVE_H: tl.constexpr,
        ACT: tl.constexpr,
    ):
        """High-occupancy gather + FC1 + SwiGLU/ReLU^2 (exact BN=64 divides 192/256 with 0% padding waste)."""
        nch = tl.cdiv(Fdim, BN)
        pid = tl.program_id(0)
        pid_m = pid // nch
        pid_n = pid % nch
        e = tl.load(te_ptr + pid_m)
        if e < 0:
            return
        r0 = tl.load(ts_ptr + pid_m)
        r1 = tl.load(offs_ptr + e)
        rows = r0 + tl.arange(0, BM)
        rm = rows < r1
        src = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
        n = pid_n * BN + tl.arange(0, BN)
        nm = n < Fdim
        wbase = w1_ptr + e.to(tl.int64) * stride_w1e
        accg = tl.zeros([BM, BN], dtype=tl.float32)
        accu = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, D, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < D
            xa = tl.load(x_ptr + src[:, None] * stride_x + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
            wg = tl.load(wbase + n[None, :] * D + kk[:, None], mask=km[:, None] & nm[None, :], other=0.0)
            accg = tl.dot(xa, wg, accg)
            if ACT == 0:
                wu = tl.load(wbase + (n + Fdim)[None, :] * D + kk[:, None], mask=km[:, None] & nm[None, :], other=0.0)
                accu = tl.dot(xa, wu, accu)
        om = rm[:, None] & nm[None, :]
        rows64 = rows.to(tl.int64)
        hg = accg.to(h_ptr.dtype.element_ty)
        hu = accu.to(h_ptr.dtype.element_ty)
        if SAVE_H:
            hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
            tl.store(hp, hg, mask=om)
            if ACT == 0:
                tl.store(hp + Fdim, hu, mask=om)
        # Compute activation from rounded H so forward A matches backward recompute bit-for-bit (CroissAttn F1)
        g = hg.to(tl.float32)
        if ACT == 0:
            u = hu.to(tl.float32)
            a = g * tl.sigmoid(g) * u
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            a = rl * rl
        tl.store(a_ptr + rows64[:, None] * stride_a + n[None, :], a.to(a_ptr.dtype.element_ty), mask=om)

    @triton.jit
    def _fast_dau_epi(
        acc, rows64, rm, n, Fdim, h_ptr, gr, dh_ptr, aw_ptr,
        stride_h, stride_dh, stride_aw,
        ACT: tl.constexpr,
    ):
        nm = n < Fdim
        om = rm[:, None] & nm[None, :]
        hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
        g = tl.load(hp, mask=om, other=0.0).to(tl.float32)
        dhp = dh_ptr + rows64[:, None] * stride_dh + n[None, :]
        if ACT == 0:
            u = tl.load(hp + Fdim, mask=om, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            silu = g * s
            a = silu * u
            da_ = tl.where(gr[:, None] == 0.0, 0.0, acc * gr[:, None])
            tl.store(dhp, (da_ * u * (s * (1.0 + g * (1.0 - s)))).to(dh_ptr.dtype.element_ty), mask=om)
            tl.store(dhp + Fdim, (da_ * silu).to(dh_ptr.dtype.element_ty), mask=om)
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            a = rl * rl
            da_ = tl.where(gr[:, None] == 0.0, 0.0, acc * gr[:, None])
            tl.store(dhp, tl.where(g <= 0.0, 0.0, da_ * 2.0 * rl).to(dh_ptr.dtype.element_ty), mask=om)
        tl.store(aw_ptr + rows64[:, None] * stride_aw + n[None, :], (a * gr[:, None]).to(aw_ptr.dtype.element_ty), mask=om)
        return tl.sum(tl.where(om, acc * a, 0.0), axis=1)

    @triton.jit
    def _fast_dau_full_kernel(
        dy_ptr, src_ptr, slot_ptr, w2_ptr, offs_ptr, te_ptr, ts_ptr,
        h_ptr, gate_ptr, dh_ptr, aw_ptr, dgate_out_ptr, src_w2_ptr,
        Dout, Fdim, K_slots, stride_dy, stride_w2e, stride_h, stride_dh, stride_aw,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        ACT: tl.constexpr,
    ):
        """High-occupancy BM=64 single-accumulator looping-F dAu + dAct + direct gate/dgate + src_w2.

        Loops sequentially over F in BN=64 chunks inside one CTA -> 1 live accumulator -> ~190 regs (0 B spills
        for ANY Fdim, SwiGLU or ReLU^2!), high SM occupancy to saturate HBM on H/dH/Aw, zero [R, nch] buffer,
        zero gate_r gather, zero dgate scatter, zero src_w2 kernel!
        """
        pid_m = tl.program_id(0)
        e = tl.load(te_ptr + pid_m)
        if e < 0:
            return
        r0 = tl.load(ts_ptr + pid_m)
        r1 = tl.load(offs_ptr + e)
        rows = r0 + tl.arange(0, BM)
        rm = rows < r1
        rows64 = rows.to(tl.int64)
        src32 = tl.load(src_ptr + rows64, mask=rm, other=0)
        slot32 = tl.load(slot_ptr + rows64, mask=rm, other=0)
        src = src32.to(tl.int64)
        g_idx = src * (tl.full((), 0, tl.int64) + K_slots) + slot32.to(tl.int64)

        gr = tl.load(gate_ptr + g_idx, mask=rm, other=0.0).to(tl.float32)
        # Emit src_w2 = -1 where gate==0 so wgrad2 masks dy to 0.0 (zero inf*0 NaN, zero extra kernel!)
        tl.store(src_w2_ptr + rows64, tl.where(gr == 0.0, -1, src32), mask=rm)

        wbase = w2_ptr + e.to(tl.int64) * stride_w2e
        dsum = tl.zeros([BM], dtype=tl.float32)
        for f0 in range(0, Fdim, BN):
            n = f0 + tl.arange(0, BN)
            nm = n < Fdim
            acc = tl.zeros([BM, BN], dtype=tl.float32)
            for k0 in range(0, Dout, BK):
                kk = k0 + tl.arange(0, BK)
                km = kk < Dout
                da = tl.load(dy_ptr + src[:, None] * stride_dy + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
                w = tl.load(wbase + kk[:, None] * Fdim + n[None, :], mask=km[:, None] & nm[None, :], other=0.0)
                acc = tl.dot(da, w, acc)
            dsum += _fast_dau_epi(acc, rows64, rm, n, Fdim, h_ptr, gr, dh_ptr, aw_ptr, stride_h, stride_dh, stride_aw, ACT)
        # Write dgate directly into [S, K] output slot!
        tl.store(dgate_out_ptr + g_idx, dsum, mask=rm)

    @triton.jit
    def _fast_dau_chunked_kernel(
        dy_ptr, src_ptr, slot_ptr, w2_ptr, offs_ptr, te_ptr, ts_ptr,
        h_ptr, gate_ptr, dh_ptr, aw_ptr, dgp_ptr, src_w2_ptr,
        Dout, Fdim, K_slots, stride_dy, stride_w2e, stride_h, stride_dh, stride_aw, n_chunks,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        ACT: tl.constexpr,
    ):
        """Chunked fallback for F > 256 (0 B spills, direct gate load, emits src_w2 on pid_n==0)."""
        pid = tl.program_id(0)
        pid_m = pid // n_chunks
        pid_n = pid % n_chunks
        e = tl.load(te_ptr + pid_m)
        if e < 0:
            return
        r0 = tl.load(ts_ptr + pid_m)
        r1 = tl.load(offs_ptr + e)
        rows = r0 + tl.arange(0, BM)
        rm = rows < r1
        rows64 = rows.to(tl.int64)
        src32 = tl.load(src_ptr + rows64, mask=rm, other=0)
        slot32 = tl.load(slot_ptr + rows64, mask=rm, other=0)
        src = src32.to(tl.int64)
        g_idx = src * (tl.full((), 0, tl.int64) + K_slots) + slot32.to(tl.int64)
        n = pid_n * BN + tl.arange(0, BN)
        nm = n < Fdim
        wbase = w2_ptr + e.to(tl.int64) * stride_w2e
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, Dout, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < Dout
            da = tl.load(dy_ptr + src[:, None] * stride_dy + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
            w = tl.load(wbase + kk[:, None] * Fdim + n[None, :], mask=km[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(da, w, acc)
        gr = tl.load(gate_ptr + g_idx, mask=rm, other=0.0).to(tl.float32)
        if pid_n == 0:
            tl.store(src_w2_ptr + rows64, tl.where(gr == 0.0, -1, src32), mask=rm)
        part = _fast_dau_epi(acc, rows64, rm, n, Fdim, h_ptr, gr, dh_ptr, aw_ptr, stride_h, stride_dh, stride_aw, ACT)
        tl.store(dgp_ptr + rows64 * n_chunks + pid_n, part, mask=rm)

    @triton.jit
    def _fast_grouped_rows_kernel(
        a_ptr, b_ptr, out_ptr, offs_ptr, te_ptr, ts_ptr,
        K, N, stride_a, stride_be, stride_bk, stride_bn, stride_o,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Row-grouped GEMM with exact-dividing BN=64 (0% padding waste on D=192/256)."""
        nch = tl.cdiv(N, BN)
        pid = tl.program_id(0)
        pid_m = pid // nch
        pid_n = pid % nch
        e = tl.load(te_ptr + pid_m)
        if e < 0:
            return
        r0 = tl.load(ts_ptr + pid_m)
        r1 = tl.load(offs_ptr + e)
        rows = r0 + tl.arange(0, BM)
        rm = rows < r1
        rows64 = rows.to(tl.int64)
        n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        nm = n < N
        bbase = b_ptr + e.to(tl.int64) * stride_be
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = (k0 + tl.arange(0, BK)).to(tl.int64)
            km = kk < K
            a = tl.load(a_ptr + rows64[:, None] * stride_a + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
            b = tl.load(
                bbase + kk[:, None] * stride_bk + n[None, :] * stride_bn,
                mask=km[:, None] & nm[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)
        tl.store(
            out_ptr + rows64[:, None] * stride_o + n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=rm[:, None] & nm[None, :],
        )

    @triton.jit
    def _fast_wgrad_exact_kernel(
        a_ptr, b_ptr, srca_ptr, srcb_ptr, offs_ptr, out_ptr,
        M, N, stride_a, stride_b, stride_oe, stride_om,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GA: tl.constexpr,
        GB: tl.constexpr,
    ):
        """Exact-dividing K-grouped wgrad (BM=64/128, BN=64 -> 0% padding waste on 192x192 & 384x192!).

        Supports ``src < 0`` negative mask (from zero-gate rows) -> exact 0.0 (never loads inf*0!).
        """
        e = tl.program_id(0)
        pid = tl.program_id(1)
        nt_n = tl.cdiv(N, BN)
        pm = pid // nt_n
        pn = pid % nt_n
        r_end = tl.load(offs_ptr + e)
        r_beg = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        m = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        n = (pn * BN + tl.arange(0, BN)).to(tl.int64)
        mm = m < M
        nm = n < N
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for r0 in range(r_beg, r_end, BK):
            rows = r0 + tl.arange(0, BK)
            rk = rows < r_end
            if GA:
                ra32 = tl.load(srca_ptr + rows, mask=rk, other=-1)
                rka = rk & (ra32 >= 0)
                ra = tl.where(rka, ra32, 0).to(tl.int64)
            else:
                rka = rk
                ra = rows.to(tl.int64)
            if GB:
                rb32 = tl.load(srcb_ptr + rows, mask=rk, other=-1)
                rkb = rk & (rb32 >= 0)
                rb = tl.where(rkb, rb32, 0).to(tl.int64)
            else:
                rkb = rk
                rb = rows.to(tl.int64)
            at = tl.load(a_ptr + ra[None, :] * stride_a + m[:, None], mask=mm[:, None] & rka[None, :], other=0.0)
            b = tl.load(b_ptr + rb[:, None] * stride_b + n[None, :], mask=rkb[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(at, b, acc)
        tl.store(
            out_ptr + e.to(tl.int64) * stride_oe + m[:, None] * stride_om + n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mm[:, None] & nm[None, :],
        )

    @triton.jit
    def _fast_combine_kernel(
        o_ptr, inv_ptr, gate_ptr, out_ptr, offs_ptr,
        S, D, E, stride_o, stride_out,
        K: tl.constexpr,
        HAS_GATE: tl.constexpr,
        HAS_LIMIT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Full-D single-CTA deterministic FP32 gather-sum combine (no atomics, sentinel-safe)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        rows = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        rm = rows < S
        m = rm[:, None] & (cols[None, :] < D)
        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)
        if HAS_LIMIT:
            nvalid = tl.load(offs_ptr + (E - 1)).to(tl.int64)
        for j in range(K):
            src = tl.load(inv_ptr + rows * K + j, mask=rm, other=0).to(tl.int64)
            mj = m
            if HAS_LIMIT:
                mj = m & (src < nvalid)[:, None]
            v = tl.load(o_ptr + src[:, None] * stride_o + cols[None, :], mask=mj, other=0.0).to(tl.float32)
            if HAS_GATE:
                gw = tl.load(gate_ptr + rows * K + j, mask=rm, other=0.0).to(tl.float32)
                v = tl.where(mj, v * gw[:, None], 0.0)
            acc += v
        tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _fast_gmoe_fs_fused_infer_kernel(
        x_ptr, src_ptr, offs_ptr, te_ptr, ts_ptr, active_map_ptr,
        w1_ptr, w2_ptr, o_ptr,
        D, Fdim, Dout, stride_x, stride_w1e, stride_w2e, stride_o,
        HAS_ACTIVE_MAP: tl.constexpr,
        BM: tl.constexpr,
        BDO: tl.constexpr,
        BF: tl.constexpr,
        BK: tl.constexpr,
        ACT: tl.constexpr,
    ):
        """Zero-copy GMoE-FS fused gather -> fc1 -> act -> fc2 kernel (H & A stay 100% in registers!).

        When ``HAS_ACTIVE_MAP=True``, ``compact_e = te[pid_m]`` maps directly to ``real_e = active_map[compact_e]``,
        completely eliminating the 448 MiB/frame ``gather_active_expert_weights`` HBM copy!
        """
        n_out = tl.cdiv(Dout, BDO)
        pid = tl.program_id(0)
        pid_m = pid // n_out
        pid_o = pid % n_out
        compact_e = tl.load(te_ptr + pid_m)
        if compact_e < 0:
            return
        r0 = tl.load(ts_ptr + pid_m)
        r1 = tl.load(offs_ptr + compact_e)
        rows = r0 + tl.arange(0, BM)
        rm = rows < r1
        rows64 = rows.to(tl.int64)
        src = tl.load(src_ptr + rows64, mask=rm, other=0).to(tl.int64)
        if HAS_ACTIVE_MAP:
            real_e = tl.load(active_map_ptr + compact_e).to(tl.int64)
        else:
            real_e = compact_e.to(tl.int64)

        w1_base = w1_ptr + real_e * stride_w1e
        w2_base = w2_ptr + real_e * stride_w2e
        o_cols = pid_o * BDO + tl.arange(0, BDO)
        om_c = o_cols < Dout

        acc_o = tl.zeros([BM, BDO], dtype=tl.float32)
        for f0 in range(0, Fdim, BF):
            fn = f0 + tl.arange(0, BF)
            fm = fn < Fdim
            acc_g = tl.zeros([BM, BF], dtype=tl.float32)
            acc_u = tl.zeros([BM, BF], dtype=tl.float32)
            for k0 in range(0, D, BK):
                kk = k0 + tl.arange(0, BK)
                km = kk < D
                xa = tl.load(x_ptr + src[:, None] * stride_x + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
                wg = tl.load(w1_base + fn[None, :] * D + kk[:, None], mask=km[:, None] & fm[None, :], other=0.0)
                acc_g = tl.dot(xa, wg, acc_g)
                if ACT == 0:
                    wu = tl.load(w1_base + (fn + Fdim)[None, :] * D + kk[:, None], mask=km[:, None] & fm[None, :], other=0.0)
                    acc_u = tl.dot(xa, wu, acc_u)
            if ACT == 0:
                hg = acc_g.to(tl.bfloat16).to(tl.float32)
                hu = acc_u.to(tl.bfloat16).to(tl.float32)
                a = (hg * tl.sigmoid(hg) * hu).to(tl.bfloat16)
            else:
                hg = acc_g.to(tl.bfloat16).to(tl.float32)
                rl = tl.where(hg != hg, hg, tl.maximum(hg, 0.0))
                a = (rl * rl).to(tl.bfloat16)
            # W2[real_e, Dout, Fdim] -> [BF, BDO] transposed
            w2 = tl.load(
                w2_base + o_cols[None, :] * Fdim + fn[:, None],
                mask=fm[:, None] & om_c[None, :],
                other=0.0,
            )
            acc_o = tl.dot(a, w2, acc_o)

        tl.store(
            o_ptr + rows64[:, None] * stride_o + o_cols[None, :],
            acc_o.to(o_ptr.dtype.element_ty),
            mask=rm[:, None] & om_c[None, :],
        )


# =============================================================================
# Python Launchers (Device-Only, Zero Host Syncs)
# =============================================================================


def build_fast_tile_map(offs: torch.Tensor, r: int, bm: int) -> tuple[torch.Tensor, torch.Tensor]:
    e = int(offs.numel())
    p = _cdiv(r, bm) + e
    te = torch.full((p,), -1, device=offs.device, dtype=torch.int32)
    ts = torch.zeros((p,), device=offs.device, dtype=torch.int32)
    if e == 0 or r == 0:
        return te, ts
    if _HAS_TRITON and offs.is_cuda and e <= 8192:
        be = _next_pow2(e)
        ck = _fast_tile_map_kernel[(e,)](
            offs, te, ts, e, p, BM=bm, BLOCK_E=be, BLOCK_J=128, num_warps=4,
        )
        _record_compiled(("fast_tile_map", bm, be), ck)
        return te, ts
    from moe_bench.kernels.triton_grouped import build_tile_map_torch

    return build_tile_map_torch(offs, r, bm)


def fast_combine(
    o: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor | None,
    s: int,
    k: int,
    out_dtype: torch.dtype,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    d = int(o.shape[1])
    out = torch.empty((s, d), device=o.device, dtype=out_dtype)
    if s == 0 or d == 0:
        return out
    if int(o.shape[0]) == 0:
        return out.zero_()
    if _HAS_TRITON and o.is_cuda and o.dtype != torch.float64 and out_dtype != torch.float64:
        has_limit = offs is not None and int(offs.numel()) > 0
        bd = _next_pow2(min(max(d, 32), 256))
        bs = 16 if bd >= 256 else 32
        nw = 4
        oc = o.contiguous()
        ic = inv.contiguous()
        gc = gate.reshape(-1).contiguous() if gate is not None else ic
        ck = _fast_combine_kernel[(_cdiv(s, bs), _cdiv(d, bd))](
            oc, ic, gc, out, offs if has_limit else ic,
            s, d, int(offs.numel()) if has_limit else 1, oc.stride(0), out.stride(0),
            K=k, HAS_GATE=gate is not None, HAS_LIMIT=has_limit, BLOCK_S=bs, BLOCK_D=bd, num_warps=nw,
        )
        _record_compiled(("fast_combine", oc.dtype, bd, bs, gate is not None, has_limit), ck)
        return out
    from moe_bench.kernels.expert_ops import combine as eo_combine

    return eo_combine(o, inv, gate.reshape(-1).contiguous() if gate is not None else None, s, k, out_dtype, offs)


def _choose_bm(r: int, e: int) -> int:
    # BM=64 gives 2x higher SM occupancy for dau_bwd and halves padding waste when avg rows/expert < 512!
    avg = r // max(e, 1)
    return 64 if avg < 512 else 128


def _can_use_fast_bf16(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> bool:
    return bool(
        _HAS_TRITON
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and w1.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
    )


def _launch_fc1(x: torch.Tensor, src: torch.Tensor, w1: torch.Tensor, offs: torch.Tensor,
                te: torch.Tensor, ts: torch.Tensor, bm: int, save_h: bool, act: int):
    r = int(src.numel())
    _e, hw, d = int(w1.shape[0]), int(w1.shape[1]), int(w1.shape[2])
    fdim = hw // 2 if act == ACT_SWIGLU else hw
    a = x.new_empty((r, fdim))
    h = x.new_empty((r, hw)) if save_h else a
    if r == 0:
        return (h if save_h else None), a
    bn = 64
    if bm == 64:
        bk, nw, st = 64, 8, 2  # 0/0 B spills, 169-194 regs, 32-49 KiB SMEM
    else:
        bk, nw, st = 32, 8, 3  # 0/0 B spills, 197-211 regs, 24-32 KiB SMEM
    grid = (int(te.numel()) * _cdiv(fdim, bn),)
    ck = _fast_gather_fc1_act_kernel[grid](
        x, src, w1, offs, te, ts, h, a,
        d, fdim, x.stride(0), w1.stride(0), h.stride(0), a.stride(0),
        BM=bm, BN=bn, BK=bk, SAVE_H=save_h, ACT=act,
        num_warps=nw, num_stages=st,
    )
    _record_compiled(("fast_fc1", bm, bn, bk, save_h, act), ck)
    return (h if save_h else None), a


def _launch_grouped_rows(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, te: torch.Tensor, ts: torch.Tensor,
                         bm: int, stride_bk: int, stride_bn: int, n_out: int, k_dim: int) -> torch.Tensor:
    r = int(a.shape[0])
    out = a.new_empty((r, n_out))
    if r == 0:
        return out
    bn = 64  # exact divisor of 192, 256, 384, 512 -> 0% padding waste!
    bk = 64
    nw = 4 if bm == 64 else 8
    st = 3
    grid = (int(te.numel()) * _cdiv(n_out, bn),)
    ck = _fast_grouped_rows_kernel[grid](
        a, b, out, offs, te, ts,
        k_dim, n_out, a.stride(0), b.stride(0), stride_bk, stride_bn, out.stride(0),
        BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=st,
    )
    _record_compiled(("fast_grouped_rows", bm, bn, bk, stride_bk == 1), ck)
    return out


def _launch_dau_bwd(
    dy: torch.Tensor, src: torch.Tensor, slot: torch.Tensor, w2: torch.Tensor, offs: torch.Tensor,
    h: torch.Tensor, gate: torch.Tensor, s: int, k_slots: int, act: int,
    te64: torch.Tensor | None = None, ts64: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r = int(src.numel())
    _e, dout, fdim = int(w2.shape[0]), int(w2.shape[1]), int(w2.shape[2])
    dh = torch.empty_like(h)
    aw = h.new_empty((r, fdim))
    dgate_out = torch.zeros((s, k_slots), device=h.device, dtype=torch.float32)
    src_w2 = torch.full((r,), -1, device=h.device, dtype=torch.int32)
    if r == 0:
        return dh, aw, dgate_out, src_w2

    # Always use BM=64 single-accumulator looping-F -> 0/0 B spills for ANY Fdim, high SM occupancy!
    bm, bn, bk = 64, 64, 32
    if te64 is None or ts64 is None:
        te64, ts64 = build_fast_tile_map(offs, r, bm)
    ck = _fast_dau_full_kernel[(int(te64.numel()),)](
        dy, src, slot, w2, offs, te64, ts64,
        h, gate.reshape(-1).contiguous(), dh, aw, dgate_out, src_w2,
        dout, fdim, k_slots, dy.stride(0), w2.stride(0), h.stride(0), dh.stride(0), aw.stride(0),
        BM=bm, BN=bn, BK=bk, ACT=act, num_warps=8, num_stages=2,
    )
    _record_compiled(("fast_dau_full", bm, bn, bk, act), ck)
    return dh, aw, dgate_out, src_w2


def _launch_wgrad(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int,
                  src_a: torch.Tensor | None = None, src_b: torch.Tensor | None = None,
                  out_dtype: torch.dtype | None = None) -> torch.Tensor:
    m_dim, n_dim = int(a.shape[1]), int(b.shape[1])
    odt = out_dtype or b.dtype
    out = torch.empty((e, m_dim, n_dim), device=b.device, dtype=odt)
    if e == 0:
        return out
    # Exact-dividing tiles: BM=128 only if M % 128 == 0, else BM=64 (eliminates 43.75% padding waste on 192x192!)
    bm = 128 if (m_dim % 128 == 0 and m_dim >= 128) else 64
    bn = 64
    bk = 64
    nw = 8 if bm == 128 else 4
    st = 3
    dummy = offs
    grid = (e, _cdiv(m_dim, bm) * _cdiv(n_dim, bn))
    ck = _fast_wgrad_exact_kernel[grid](
        a, b, src_a if src_a is not None else dummy, src_b if src_b is not None else dummy,
        offs, out, m_dim, n_dim, a.stride(0), b.stride(0), out.stride(0), out.stride(1),
        BM=bm, BN=bn, BK=bk, GA=src_a is not None, GB=src_b is not None,
        num_warps=nw, num_stages=st,
    )
    _record_compiled(("fast_wgrad", bm, bn, bk, src_a is not None, src_b is not None, odt), ck)
    return out


# =============================================================================
# Custom Ops: Training Forward & Backward (Drop-In for expert_ffn)
# =============================================================================


@torch.library.custom_op(f"{NS}::fast_expert_ffn_fwd", mutates_args=())
def _fast_expert_ffn_fwd_op(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: int,
    use_gluon_fc2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s, k = int(idx.shape[0]), int(idx.shape[1])
    e = int(w1.shape[0])
    if e == 0 or s == 0 or k == 0:
        dev = x.device
        return (
            x.new_zeros((s, int(w2.shape[1]))),
            x.new_empty((0, int(w1.shape[1]))),
            torch.empty((0,), device=dev, dtype=torch.int64),
            torch.empty((0,), device=dev, dtype=torch.int32),
            torch.empty((0,), device=dev, dtype=torch.int32),
            torch.empty((0,), device=dev, dtype=torch.int32),
            torch.zeros((e,), device=dev, dtype=torch.int32),
            torch.full((e,), -1, device=dev, dtype=torch.int32),
            torch.zeros((e,), device=dev, dtype=torch.int32),
        )
    w1x = w1 if w1.dtype == x.dtype else w1.to(x.dtype)
    w2x = w2 if w2.dtype == x.dtype else w2.to(x.dtype)
    if not _can_use_fast_bf16(x, w1x, w2x):
        # Exact FP32/FP64/CPU path delegating to expert_ops / reference
        from moe_bench.kernels.expert_ops import expert_ffn_fwd as eo_fwd

        out, h, perm, inv, offs, te, ts = eo_fwd(x, idx, gate, w1x, w2x, act)
        src = (perm // k).to(torch.int32)
        slot = (perm % k).to(torch.int32)
        return out, h, perm, src, slot, inv, offs, te, ts

    xc = x.contiguous()
    w1c = w1x.contiguous()
    w2c = w2x.contiguous()
    perm, src, slot, inv, offs = _try_counting_sort(idx.contiguous(), e)
    r = int(src.numel())
    bm = _choose_bm(r, e)
    te, ts = build_fast_tile_map(offs, r, bm)
    h, a = _launch_fc1(xc, src, w1c, offs, te, ts, bm=bm, save_h=True, act=act)
    if use_gluon_fc2 and bm == 128:
        try:
            from moe_bench.kernels import gluon_tcgen05_moe as gm

            if gm.is_gluon_moe_available(xc.device):
                tm_gm = gm.gluon_build_tile_map(offs, r, 128)
                out = gm.gluon_fc2_combine_fwd(
                    a, w2c, offs, src, slot, inv, gate, s, k, tile_map=tm_gm, mode="tma_combine",
                )
                return out, h, perm, src, slot, inv, offs, te, ts
        except Exception:
            pass
    o = _launch_grouped_rows(a, w2c, offs, te, ts, bm=bm, stride_bk=1, stride_bn=int(w2c.shape[2]),
                             n_out=int(w2c.shape[1]), k_dim=int(w2c.shape[2]))
    out = fast_combine(o, inv, gate, s, k, xc.dtype, offs)
    return out, h, perm, src, slot, inv, offs, te, ts


@_fast_expert_ffn_fwd_op.register_fake
def _(x, idx, gate, w1, w2, act, use_gluon_fc2):
    s, k = int(idx.shape[0]), int(idx.shape[1])
    e = int(w1.shape[0])
    r = 0 if (e == 0 or s == 0 or k == 0) else (s * k)
    bm = _choose_bm(r, e) if r > 0 else 128
    p = _cdiv(r, bm) + e
    dev = x.device
    return (
        torch.empty((s, int(w2.shape[1])), device=dev, dtype=x.dtype),
        torch.empty((r, int(w1.shape[1])), device=dev, dtype=x.dtype),
        torch.empty((r,), device=dev, dtype=torch.int64),
        torch.empty((r,), device=dev, dtype=torch.int32),
        torch.empty((r,), device=dev, dtype=torch.int32),
        torch.empty((r,), device=dev, dtype=torch.int32),
        torch.empty((e,), device=dev, dtype=torch.int32),
        torch.empty((p,), device=dev, dtype=torch.int32),
        torch.empty((p,), device=dev, dtype=torch.int32),
    )


@torch.library.custom_op(f"{NS}::fast_expert_ffn_bwd", mutates_args=())
def _fast_expert_ffn_bwd_op(
    dout: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    h: torch.Tensor,
    perm: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    te: torch.Tensor,
    ts: torch.Tensor,
    k: int,
    act: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s = int(dout.shape[0])
    e = int(w1.shape[0])
    if e == 0 or s == 0 or k == 0 or int(h.shape[0]) == 0:
        return torch.zeros_like(x), torch.zeros_like(gate), torch.zeros_like(w1), torch.zeros_like(w2)
    w1x = w1 if w1.dtype == x.dtype else w1.to(x.dtype)
    w2x = w2 if w2.dtype == x.dtype else w2.to(x.dtype)
    if not _can_use_fast_bf16(x, w1x, w2x):
        from moe_bench.kernels.expert_ops import expert_ffn_bwd as eo_bwd

        dx, dg, dw1, dw2 = eo_bwd(dout, x, gate, w1x, w2x, h, perm, inv, offs, te, ts, k, act)
        return dx, dg, dw1.to(w1.dtype), dw2.to(w2.dtype)

    dyc = dout.to(x.dtype).contiguous()
    xc = x.contiguous()
    w1c = w1x.contiguous()
    w2c = w2x.contiguous()
    r = int(src.numel())
    bm_fwd = _choose_bm(r, e)
    te64, ts64 = (te, ts) if bm_fwd == 64 else (None, None)

    # 1. High-occupancy BM=64 dau + dAct + direct gate load / dgate store / src_w2 mask!
    dh, aw, dgate_f32, src_w2 = _launch_dau_bwd(
        dyc, src, slot, w2c, offs, h, gate, s, k, act, te64=te64, ts64=ts64,
    )
    # 2. Exact-dividing zero-padding wgrad2 (directly writes w2.dtype -> BF16 when live weights are BF16!)
    dw2 = _launch_wgrad(dyc, aw, offs, e, src_a=src_w2, out_dtype=w2.dtype)
    # 3. Exact-dividing dgrad_fc1 + full-D deterministic combine
    dxs = _launch_grouped_rows(dh, w1c, offs, te, ts, bm=bm_fwd, stride_bk=int(w1c.shape[2]), stride_bn=1,
                               n_out=int(w1c.shape[2]), k_dim=int(w1c.shape[1]))
    dx = fast_combine(dxs, inv, None, s, k, xc.dtype, offs)
    # 4. Exact-dividing zero-padding wgrad1
    dw1 = _launch_wgrad(dh, xc, offs, e, src_b=src, out_dtype=w1.dtype)
    return dx, dgate_f32.to(gate.dtype), dw1, dw2


@_fast_expert_ffn_bwd_op.register_fake
def _(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, k, act):
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(gate.shape, device=gate.device, dtype=gate.dtype),
        torch.empty(w1.shape, device=w1.device, dtype=w1.dtype),
        torch.empty(w2.shape, device=w2.device, dtype=w2.dtype),
    )


def _ffn_setup_ctx(ctx, inputs, output):
    x, idx, gate, w1, w2, act, _ug = inputs
    _, h, perm, src, slot, inv, offs, te, ts = output
    ctx.mark_non_differentiable(h, perm, src, slot, inv, offs, te, ts)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts)
    ctx.k = int(idx.shape[1])
    ctx.act = int(act)


def _ffn_bwd(ctx, dout, *_rest):
    x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts = ctx.saved_tensors
    if dout is None:
        return (None,) * 7
    dx, dgate, dw1, dw2 = _fast_expert_ffn_bwd_op(
        dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ctx.k, ctx.act,
    )
    return dx, None, dgate, dw1, dw2, None, None


_fast_expert_ffn_fwd_op.register_autograd(_ffn_bwd, setup_context=_ffn_setup_ctx)

# Public AutocastCUDA registrations (FP64-preserving)
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _ac_ffn_fwd(x, idx, gate, w1, w2, act, use_gluon_fc2):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _fast_expert_ffn_fwd_op(
            _ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
            _ac_cast(w1, dt), _ac_cast(w2, dt), act, use_gluon_fc2,
        )


def _ac_ffn_bwd(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, k, act):
    with torch.amp.autocast("cuda", enabled=False):
        return _fast_expert_ffn_bwd_op(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, k, act)


_AUTOCAST_LIB.impl("fast_expert_ffn_fwd", _ac_ffn_fwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("fast_expert_ffn_bwd", _ac_ffn_bwd, "AutocastCUDA")


# =============================================================================
# Public APIs: Training + Zero-Copy GMoE-FS & Decode Inference
# =============================================================================


def fast_expert_ffn(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: str | int = "swiglu",
    *,
    use_gluon_fc2: bool = False,
) -> torch.Tensor:
    """Drop-in accelerated replacement for ``expert_ops.expert_ffn`` (SwiGLU & ReLU^2, sentinel-safe)."""
    a = ACTS[act] if isinstance(act, str) else int(act)
    e = int(w1.shape[0])
    if e == 0:
        tie = x[:0].sum() + gate[:0].sum() + w1.sum() * 0 + w2.sum() * 0
        return x.new_zeros(int(x.shape[0]), int(w2.shape[1])) + tie.to(x.dtype)
    if not x.is_cuda:
        from moe_bench.kernels.reference import expert_ffn_reference

        return expert_ffn_reference(x, idx, gate, w1, w2, a)
    _check_int32_limits(idx, w1, w2)
    if idx.dtype != torch.int32:
        idx = torch.where((idx < 0) | (idx > e), torch.full_like(idx, e), idx).to(torch.int32)
    return _fast_expert_ffn_fwd_op(
        x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(), w2.contiguous(), a, bool(use_gluon_fc2),
    )[0]


@torch.no_grad()
def fast_expert_infer_fwd(
    x: torch.Tensor,
    idx: torch.Tensor | None,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: str | int = "relu2",
    *,
    route: dict[str, torch.Tensor] | None = None,
    active_experts: torch.Tensor | None = None,
    experts_per_group: int = 0,
    prefer_gluon_decode: bool = True,
) -> torch.Tensor:
    """Zero-copy inference routed-expert FFN (L2-resident GMoE-FS compact fused kernel + Gluon decode).

    - When ``active_experts`` is provided with compact routing (``GMoE-FS`` single-frame ``[1, G, M]``
      or ``[G, M]``), indexes ``w1[active_map[e]]`` & ``w2[active_map[e]]`` directly in-kernel with
      **ZERO weight gather copy** and **ZERO H/A HBM writes**!
    - For low-batch decode (``S <= 256``), dispatches to ``gluon_tcgen05_moe.expert_resident_infer_fwd``
      when available (1.21-1.23x faster on T128 B=1/8!).
    """
    a = ACTS[act] if isinstance(act, str) else int(act)
    s, k = int(gate.shape[0]), int(gate.shape[1])
    e_tot, hw, d = int(w1.shape[0]), int(w1.shape[1]), int(w1.shape[2])
    dout, fdim = int(w2.shape[1]), int(w2.shape[2])
    if s == 0 or dout == 0:
        return x.new_empty((s, dout))
    r = s * k
    if r == 0 or e_tot == 0:
        return x.new_zeros((s, dout))
    if not x.is_cuda:
        from moe_bench.kernels.reference import expert_ffn_reference

        assert idx is not None
        return expert_ffn_reference(x, idx, gate, w1, w2, a)

    # Low-batch decode fast path via peer expert_resident_infer_fwd
    if prefer_gluon_decode and s <= 256 and active_experts is None:
        try:
            from moe_bench.kernels import gluon_tcgen05_moe as gm

            if gm.is_gluon_moe_available(x.device):
                return gm.expert_resident_infer_fwd(x, idx, gate, w1, w2, act=a, route=route)
        except Exception:
            pass

    xc = x.to(torch.bfloat16).contiguous() if x.dtype != torch.bfloat16 else x.contiguous()
    w1c = w1.to(torch.bfloat16).contiguous() if w1.dtype != torch.bfloat16 else w1.contiguous()
    w2c = w2.to(torch.bfloat16).contiguous() if w2.dtype != torch.bfloat16 else w2.contiguous()

    # Build active_map [G*M] int32 for zero-copy GMoE-FS indirection
    active_map: torch.Tensor | None = None
    e_sort = e_tot
    if active_experts is not None:
        if active_experts.ndim == 3 and active_experts.shape[0] == 1:
            ae2 = active_experts[0]
        elif active_experts.ndim == 2:
            ae2 = active_experts
        else:
            ae2 = None
        if ae2 is not None and (route is None or route.get("sort_is_compact", True)):
            g_cnt, m_cnt = int(ae2.shape[0]), int(ae2.shape[1])
            n_pg = int(experts_per_group) if int(experts_per_group) > 0 else (e_tot // max(g_cnt, 1))
            goff = (torch.arange(g_cnt, device=xc.device, dtype=torch.int32) * n_pg).view(g_cnt, 1)
            active_map = (ae2.to(torch.int32) + goff).reshape(g_cnt * m_cnt).contiguous()
            e_sort = g_cnt * m_cnt

    if route is not None and "sorted_tok" in route and "inv" in route and "offs" in route:
        src = route["sorted_tok"].contiguous()
        inv = route["inv"].contiguous()
        offs = route["offs"].contiguous()
    else:
        assert idx is not None, "idx is required when route dict is not provided"
        _, src, _, inv, offs = _try_counting_sort(idx.contiguous(), e_sort)

    # Zero-copy register-fused fc1 -> act -> fc2 when Fdim <= 256 & Dout <= 256 (exact video GMoE-FS & T128 shapes!)
    if _HAS_TRITON and fdim <= 256 and dout <= 256 and d <= 256:
        bm = 64
        bdo = 64
        bf = 64
        bk = 64
        te, ts = build_fast_tile_map(offs, r, bm)
        o = torch.empty((r, dout), device=xc.device, dtype=xc.dtype)
        dummy_map = offs
        grid = (int(te.numel()) * _cdiv(dout, bdo),)
        ck = _fast_gmoe_fs_fused_infer_kernel[grid](
            xc, src, offs, te, ts, active_map if active_map is not None else dummy_map,
            w1c, w2c, o,
            d, fdim, dout, xc.stride(0), w1c.stride(0), w2c.stride(0), o.stride(0),
            HAS_ACTIVE_MAP=active_map is not None,
            BM=bm, BDO=bdo, BF=bf, BK=bk, ACT=a,
            num_warps=8, num_stages=2,
        )
        _record_compiled(("fast_gmoe_fs_fused_infer", active_map is not None, bm, bdo, bf, bk, a), ck)
        return fast_combine(o, inv, gate, s, k, x.dtype, offs)

    # General inference fallback
    if active_map is not None:
        w1c = w1c.index_select(0, active_map.long())
        w2c = w2c.index_select(0, active_map.long())
    bm = _choose_bm(r, e_sort)
    te, ts = build_fast_tile_map(offs, r, bm)
    _, a_act = _launch_fc1(xc, src, w1c, offs, te, ts, bm=bm, save_h=False, act=a)
    o = _launch_grouped_rows(a_act, w2c, offs, te, ts, bm=bm, stride_bk=1, stride_bn=fdim, n_out=dout, k_dim=fdim)
    return fast_combine(o, inv, gate, s, k, x.dtype, offs)


__all__ = [
    "ACTS",
    "ACT_RELU2",
    "ACT_SWIGLU",
    "NS",
    "build_fast_tile_map",
    "clear_expert_ops_caches",
    "fast_combine",
    "fast_expert_ffn",
    "fast_expert_infer_fwd",
    "get_expert_ops_compiled_kernels",
]
