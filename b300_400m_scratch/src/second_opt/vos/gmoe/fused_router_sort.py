"""Fused CUDA-graph-safe, zero-host-sync Triton router + deterministic counting sort (Blackwell sm_103).

Workstream B kernels for ``GMoE`` (arXiv:2611.36205), ``GMoE-FS`` frame-subset routing
(SPEC_VIDEO_MOE.md section 8.2) and ``LatentMoE`` (arXiv:2601.18089), all under the disjoint
``gb300_moe_router::*`` custom-op namespace.

1. ``fused_softmax_topk_fwd`` / ``fused_softmax_topk_bwd``
   2-D tiled ``[BT rows, N]`` FP32 softmax + bias Top-K (lowest-index tie-break) with unnormalized
   (or optionally renormalized) gates.  Only ``lse [S]`` is saved for backward (no ``[S, N]`` probs in
   HBM).  ``probs_mean [G, N]`` and per-expert ``counts [G, N]`` are produced from per-CTA partials
   followed by a fixed-order reduction: no float or integer atomics, bitwise run-to-run determinism.
   Backward recomputes ``p = exp(x - lse)`` and handles both the gate path and the aux (``probs_mean``)
   path, including per-frame ``probs_mean`` gradients (used by GMoE-FS).

2. ``gmoe_fs_route_fwd``  (SPEC_VIDEO_MOE.md 8.2)
   ``Pbar_{f,g} = mean_{t in f} softmax(logits_{f,t,g})``;  ``A_{f,g} = TopM(Pbar_{f,g} + c_g, M)``;
   token selection ``TopK_{m in A_{f,g}}(p_{f,t,g,m} + b_{g,m}, k')`` gathering only the ``M`` active
   logits per token while keeping exact full-softmax gates ``p = exp(logit - lse)``.  Returns global
   ids in ``[0, G*N')`` and per-frame compact ids in ``[0, G*M)`` (compact id ``g*M + m`` refers to
   ``active_experts[f, g, m]``), plus ``frame_pbar``, ``tok_counts``, ``frame_counts`` and
   ``subset_miss_count`` (rows whose unrestricted top-1 lies outside ``A_{f,g}``).

3. ``counting_sort_route_meta``
   3-kernel zero-atomic stable counting sort producing ``(perm, sorted_tok, sorted_slot, inv, offs,
   counts)``, bit-identical to ``expert_ops._route_meta`` (``argsort(stable=True)`` based).

4. ``select_topk``  (selection-only drop-in for ``torch.topk`` over probs or logits, int32 ids).
"""

from __future__ import annotations

import math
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

NS = "second_opt"
MAX_TRITON_N = 2048       # per-group expert count handled by the Triton kernels
MAX_TRITON_M = 512        # GMoE-FS frame subset size handled by the Triton kernels
TILE_ELEMS = 2048         # elements per [BT, N_PAD] register tile (4 warps -> 16 fp32 regs / tile)
TARGET_CTAS = 1024
_ROUTER_COMPILED_AUDIT: dict[Any, Any] = {}


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _record_compiled(key: Any, ck: Any) -> None:
    if ck is not None and not torch.cuda.is_current_stream_capturing():
        _ROUTER_COMPILED_AUDIT[key] = ck


def get_fused_router_compiled_kernels() -> dict[Any, Any]:
    """Recorded Triton ``CompiledKernel`` objects (for 0-spill / <=99 KiB SMEM audits)."""
    return dict(_ROUTER_COMPILED_AUDIT)


def clear_fused_router_caches() -> None:
    _ROUTER_COMPILED_AUDIT.clear()


def _use_triton_cuda(t: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and t.is_cuda and t.dtype != torch.float64)


def _row_tile(n_pad: int) -> int:
    return max(2, TILE_ELEMS // n_pad)


def _num_warps(n_pad: int) -> int:
    return 4 if n_pad <= 1024 else 8


# Top-k selection kernels: (rows per CTA, warps) keyed by padded width.  Top-k is reduction-latency bound,
# so few warps per row (intra-warp shuffles, no cross-warp SMEM round trips) win.  Tuned on GB300.
TOPK_CFG: dict[tuple[int, bool], tuple[int, int]] = {
    # (n_pad, with_stats) -> (rows per CTA, warps); 0-spill winners of the GB300 sweep (tools: bench/tune notes)
    (16, False): (16, 1), (32, False): (4, 2), (64, False): (16, 2), (128, False): (16, 2), (256, False): (2, 1),
    (512, False): (2, 2), (1024, False): (1, 2), (2048, False): (1, 2),
    (16, True): (16, 1), (32, True): (4, 1), (64, True): (8, 1), (128, True): (8, 4), (256, True): (4, 1),
    (512, True): (2, 2), (1024, True): (2, 4), (2048, True): (1, 4),
}
FS_TOKEN_CFG: dict[int, tuple[int, int]] = {16: (16, 1), 32: (16, 1), 64: (8, 1), 128: (4, 1), 256: (2, 1),
                                            512: (2, 2)}
BWD_CFG: dict[int, tuple[int, int]] = {128: (4, 1), 256: (2, 1), 512: (1, 1), 1024: (1, 2)}  # n_pad -> (rows, warps)


def _topk_cfg(n_pad: int, with_stats: bool = False) -> tuple[int, int]:
    return TOPK_CFG.get((n_pad, bool(with_stats)), (max(1, 2048 // n_pad), 4))


SORT_CHUNK = 1024
COLSCAN_BE = 16    # experts per col-scan CTA (small -> many CTAs even for E ~ 1k)
COLSCAN_BC = 64    # chunk rows scanned per loop step
CHECK_IDS = True   # async device assert on expert-id range (skipped inside CUDA-graph capture)


def _choose_sort_chunks(r: int, num_experts: int) -> int:
    """Number of row chunks (= CTAs of the hist/scatter kernels).

    Each CTA walks its chunk in 32-row tiles with a dependent load/store chain per tile, so the chunk length is
    the latency knob: target >= ~256 CTAs (chunk = R/256) but keep chunk in [128, SORT_CHUNK] and the
    ``[C, E]`` chunk histogram <= 16 MiB."""
    if r <= 0:
        return 1
    chunk = min(SORT_CHUNK, max(128, _cdiv(_cdiv(r, 256), 32) * 32))
    max_c = max(1, min(8192, (1 << 22) // max(num_experts, 1)))
    return max(1, min(max_c, _cdiv(r, chunk)))


def _choose_row_chunks(t: int, g: int, bt: int) -> tuple[int, int]:
    """Rows per CTA (multiple of ``bt``) and number of row chunks for stats-producing kernels."""
    n_tiles = max(1, _cdiv(t, bt))
    want = max(1, _cdiv(TARGET_CTAS, max(g, 1)))
    c = min(n_tiles, want)
    tiles_per = _cdiv(n_tiles, c)
    chunk_rows = tiles_per * bt
    c = max(1, _cdiv(t, chunk_rows))
    return c, chunk_rows


# =============================================================================
# Triton kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _pick_lowest_live(sel_clean, live, ids, BIG: tl.constexpr):
        """Lowest-``ids`` lane among LIVE lanes attaining the live max (NaNs already mapped to -inf).
        Preserves exact IEEE-754 order (+inf > finite > -FLT_MAX > -inf == NaN) and never repeats a lane."""
        v = tl.where(live, sel_clean, -float("inf"))
        mx = tl.max(v, axis=1)
        return tl.min(tl.where(live & (v == mx[:, None]), ids, BIG), axis=1)

    # ---------------------------- counting sort ----------------------------

    @triton.jit
    def _csort_chunk_hist_kernel(idx_ptr, hist_ptr, R, E, chunk_len, TILE: tl.constexpr):
        """Per-chunk histogram, conflict-free: only the first lane of each expert in a tile stores."""
        c64 = tl.program_id(0).to(tl.int64)
        cl64 = tl.full((), 0, tl.int64) + chunk_len
        r64 = tl.full((), 0, tl.int64) + R
        e64 = tl.full((), 0, tl.int64) + E
        c_start = c64 * cl64
        c_end = tl.minimum(c_start + cl64, r64)
        row_base = c64 * e64
        ar = tl.arange(0, TILE)
        ar64 = ar.to(tl.int64)
        pos = c_start
        while pos < c_end:
            offs64 = pos + ar64
            valid = offs64 < c_end
            e_raw = tl.load(idx_ptr + offs64, mask=valid, other=-1).to(tl.int64)
            valid = valid & (e_raw >= 0) & (e_raw < e64)   # check range before narrowing to int32
            e_vec = tl.where(valid, e_raw, -1).to(tl.int32)
            same = valid[:, None] & valid[None, :] & (e_vec[:, None] == e_vec[None, :])
            earlier = same & (ar[None, :] < ar[:, None])
            is_first = valid & (tl.sum(earlier.to(tl.int32), axis=1) == 0)
            in_tile_cnt = tl.sum(same.to(tl.int32), axis=1)
            e_safe = tl.where(is_first, e_vec, 0).to(tl.int64)
            cur = tl.load(hist_ptr + row_base + e_safe, mask=is_first, other=0)
            tl.store(hist_ptr + row_base + e_safe, cur + in_tile_cnt, mask=is_first)
            tl.debug_barrier()
            pos += TILE

    @triton.jit
    def _csort_col_scan_kernel(hist_ptr, counts_ptr, C, E, BLOCK_C: tl.constexpr, BLOCK_E: tl.constexpr):
        """In-place exclusive scan of hist[:, e] over chunks + total per-expert counts."""
        pid = tl.program_id(0)
        e_offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        em = e_offs < E
        e64 = e_offs.to(tl.int64)
        E64 = (tl.full((), 0, tl.int64) + E)
        cr = tl.arange(0, BLOCK_C)
        carry = tl.zeros([BLOCK_E], dtype=tl.int32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + cr
            m2 = (cc < C)[:, None] & em[None, :]
            p = hist_ptr + cc.to(tl.int64)[:, None] * E64 + e64[None, :]
            v = tl.load(p, mask=m2, other=0)
            inc = tl.cumsum(v, axis=0)
            tl.store(p, inc - v + carry[None, :], mask=m2)
            carry += tl.sum(v, axis=0)
        tl.store(counts_ptr + e64, carry, mask=em)

    @triton.jit
    def _csort_expert_prefix_kernel(counts_ptr, offs_ptr, E, E_PAD: tl.constexpr):
        ar = tl.arange(0, E_PAD)
        em = ar < E
        c = tl.load(counts_ptr + ar, mask=em, other=0)
        tl.store(offs_ptr + ar, tl.cumsum(c, axis=0), mask=em)

    @triton.jit
    def _csort_stable_scatter_kernel(idx_ptr, cursor_ptr, offs_ptr, counts_ptr, perm_ptr, stok_ptr,
                                     sslot_ptr, inv_ptr, R, E, K, chunk_len, TILE: tl.constexpr):
        c64 = tl.program_id(0).to(tl.int64)
        cl64 = tl.full((), 0, tl.int64) + chunk_len
        r64 = tl.full((), 0, tl.int64) + R
        e64 = tl.full((), 0, tl.int64) + E
        k64 = tl.full((), 0, tl.int64) + K
        c_start = c64 * cl64
        c_end = tl.minimum(c_start + cl64, r64)
        row_base = c64 * e64
        ar = tl.arange(0, TILE)
        ar64 = ar.to(tl.int64)
        pos = c_start
        while pos < c_end:
            offs64 = pos + ar64
            valid = offs64 < c_end
            e_raw = tl.load(idx_ptr + offs64, mask=valid, other=-1).to(tl.int64)
            valid = valid & (e_raw >= 0) & (e_raw < e64)
            e_vec = tl.where(valid, e_raw, -1).to(tl.int32)
            same = valid[:, None] & valid[None, :] & (e_vec[:, None] == e_vec[None, :])
            earlier = same & (ar[None, :] < ar[:, None])
            rank = tl.sum(earlier.to(tl.int32), axis=1)
            cnt = tl.sum(same.to(tl.int32), axis=1)
            is_first = valid & (rank == 0)
            e_safe = tl.where(valid, e_vec, 0).to(tl.int64)
            cur = tl.load(cursor_ptr + row_base + e_safe, mask=valid, other=0)
            base = tl.load(offs_ptr + e_safe, mask=valid, other=0) - tl.load(counts_ptr + e_safe, mask=valid, other=0)
            dst = (base + cur + rank).to(tl.int64)
            tl.store(perm_ptr + dst, offs64, mask=valid)
            tl.store(stok_ptr + dst, (offs64 // k64).to(tl.int32), mask=valid)
            tl.store(sslot_ptr + dst, (offs64 % k64).to(tl.int32), mask=valid)
            tl.store(inv_ptr + offs64, dst.to(tl.int32), mask=valid)
            tl.store(cursor_ptr + row_base + e_safe, cur + cnt, mask=is_first)
            tl.debug_barrier()
            pos += TILE

    @triton.jit
    def _router_gemm_fwd_kernel(
        z_ptr, w_ptr, out_ptr,
        T, G, N, D: tl.constexpr,
        stride_zt, stride_zg, stride_wg, stride_wn, stride_ot, stride_og,
        BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        """Zero-copy TF32 router GEMM: `z [T, G, D] (bf16) @ w [G, N, D]^T (fp32) -> out [T, G, N] (fp32)`."""
        pid_t = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2)
        rows = pid_t * BT + tl.arange(0, BT).to(tl.int64)
        cols = pid_n * BN + tl.arange(0, BN)
        rm = rows < T
        cm = cols < N
        acc = tl.zeros([BT, BN], dtype=tl.float32)
        z_base = z_ptr + g * stride_zg
        w_base = w_ptr + g * stride_wg
        for k0 in range(0, D, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < D
            zt = tl.load(z_base + rows[:, None] * stride_zt + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0).to(tl.float32)
            wt = tl.load(w_base + cols[None, :] * stride_wn + kk[:, None], mask=km[:, None] & cm[None, :], other=0.0).to(tl.float32)
            acc = tl.dot(zt, wt, acc, input_precision="tf32x3")
        tl.store(out_ptr + rows[:, None] * stride_ot + g * stride_og + cols[None, :], acc, mask=rm[:, None] & cm[None, :])

    @triton.jit
    def _router_gemm_dz_kernel(
        dl_ptr, w_ptr, dz_ptr,
        T, G, N, D: tl.constexpr,
        stride_dt, stride_dg, stride_wg, stride_wn, stride_zt, stride_zg,
        BT: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr,
    ):
        """Zero-copy TF32 router dZ: `dl [T, G, N] (fp32) @ w [G, N, D] (fp32) -> dz [T, G, D] (bf16)`."""
        pid_t = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2)
        rows = pid_t * BT + tl.arange(0, BT).to(tl.int64)
        cols = pid_d * BD + tl.arange(0, BD)
        rm = rows < T
        cm = cols < D
        acc = tl.zeros([BT, BD], dtype=tl.float32)
        d_base = dl_ptr + g * stride_dg
        w_base = w_ptr + g * stride_wg
        for n0 in range(0, N, BN):
            nn = n0 + tl.arange(0, BN)
            nm = nn < N
            dt = tl.load(d_base + rows[:, None] * stride_dt + nn[None, :], mask=rm[:, None] & nm[None, :], other=0.0).to(tl.float32)
            wt = tl.load(w_base + nn[:, None] * stride_wn + cols[None, :], mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            acc = tl.dot(dt, wt, acc, input_precision="tf32")
        tl.store(
            dz_ptr + rows[:, None] * stride_zt + g * stride_zg + cols[None, :],
            acc.to(dz_ptr.dtype.element_ty),
            mask=rm[:, None] & cm[None, :],
        )

    @triton.jit
    def _router_gemm_dw_splitk_kernel(
        dl_ptr, z_ptr, dw_part_ptr,
        T, G, N, D: tl.constexpr,
        stride_dt, stride_dg, stride_zt, stride_zg,
        chunk_t,
        BT: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
    ):
        """Deterministic Split-K TF32 router dW: `dl^T @ z -> dw_part [C, G, N, D] (fp32)`."""
        c = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        pid_nd = tl.program_id(2)
        nt_d = tl.cdiv(D, BD)
        pid_n = pid_nd // nt_d
        pid_d = pid_nd % nt_d
        nn = pid_n * BN + tl.arange(0, BN)
        dd = pid_d * BD + tl.arange(0, BD)
        nm = nn < N
        dm = dd < D
        t0 = c * chunk_t
        t1 = tl.minimum(t0 + chunk_t, T)
        acc = tl.zeros([BN, BD], dtype=tl.float32)
        d_base = dl_ptr + g * stride_dg
        z_base = z_ptr + g * stride_zg
        tb = t0
        while tb < t1:
            rows = tb + tl.arange(0, BT).to(tl.int64)
            rm = rows < t1
            dt = tl.load(d_base + rows[None, :] * stride_dt + nn[:, None], mask=nm[:, None] & rm[None, :], other=0.0).to(tl.float32)
            zt = tl.load(z_base + rows[:, None] * stride_zt + dd[None, :], mask=rm[:, None] & dm[None, :], other=0.0).to(tl.float32)
            acc = tl.dot(dt, zt, acc, input_precision="tf32")
            tb += BT
        off = ((c * G + g) * N + nn[:, None].to(tl.int64)) * D + dd[None, :].to(tl.int64)
        tl.store(dw_part_ptr + off, acc, mask=nm[:, None] & dm[None, :])

    # ---------------------------- router forward ----------------------------

    @triton.jit
    def _router_fwd_kernel(
        x_ptr, bias_ptr, idx_ptr, gate_ptr, lse_ptr, psum_ptr, pcnt_ptr,
        T, G, N, K, stride_xt, stride_xg, chunk_rows,
        HAS_BIAS: tl.constexpr, SCORE_MODE: tl.constexpr, NORM_TOPK: tl.constexpr,
        WITH_STATS: tl.constexpr, STORE_GATE: tl.constexpr, FLAT_IDS: tl.constexpr,
        COMPUTE_LSE: tl.constexpr,
        BT: tl.constexpr, N_PAD: tl.constexpr,
    ):
        """CTA (chunk c, group g): rows [c*chunk_rows, +chunk_rows) in [BT, N_PAD] tiles.

        SCORE_MODE: 0 = raw scores, 1 = softmax, 2 = sigmoid.
        """
        c64 = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1)
        g64 = g.to(tl.int64)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        T64 = tl.full((), 0, tl.int64) + T
        cr64 = tl.full((), 0, tl.int64) + chunk_rows
        n = tl.arange(0, N_PAD)
        nm = n < N
        rr64 = tl.arange(0, BT).to(tl.int64)
        if HAS_BIAS:
            b = tl.load(bias_ptr + g64 * N64 + n, mask=nm, other=0.0).to(tl.float32)
        else:
            b = tl.zeros([N_PAD], dtype=tl.float32)
        # per-row-slot accumulators: one cross-row reduction per CTA instead of one per tile
        p_acc = tl.zeros([BT, N_PAD], dtype=tl.float32)
        c_acc = tl.zeros([BT, N_PAD], dtype=tl.int32)
        t0 = c64 * cr64
        t1 = tl.minimum(t0 + cr64, T64)
        tb = t0
        while tb < t1:
            rows64 = tb + rr64
            rm = rows64 < t1
            m2 = rm[:, None] & nm[None, :]
            x = tl.load(x_ptr + rows64[:, None] * stride_xt + g64 * stride_xg + n[None, :],
                        mask=m2, other=-float("inf")).to(tl.float32)
            s_row = rows64 * G64 + g64
            if SCORE_MODE == 1:
                rmax = tl.where(rm, tl.max(x, axis=1), 0.0)
                ex = tl.where(m2, tl.exp(x - rmax[:, None]), 0.0)
                se = tl.where(rm, tl.sum(ex, axis=1), 1.0)
                p = ex / se[:, None]
                if COMPUTE_LSE:
                    tl.store(lse_ptr + s_row, rmax + tl.log(se), mask=rm)
            elif SCORE_MODE == 2:
                p = tl.where(m2, tl.sigmoid(x), 0.0)
                if COMPUTE_LSE:
                    rmax_l = tl.where(rm, tl.max(x, axis=1), 0.0)
                    ex_l = tl.where(m2, tl.exp(x - rmax_l[:, None]), 0.0)
                    se_l = tl.where(rm, tl.sum(ex_l, axis=1), 1.0)
                    tl.store(lse_ptr + s_row, rmax_l + tl.log(se_l), mask=rm)
            else:
                p = tl.where(m2, x, 0.0)
            if WITH_STATS:
                p_acc += p
            raw_sel = p + b[None, :]
            sel_clean = tl.where(raw_sel != raw_sel, -float("inf"), raw_sel)
            live = m2
            gsum = tl.zeros([BT], dtype=tl.float32)
            out_row = s_row * K64
            for j in range(0, K):
                # lowest index among live lanes attaining the max (exact IEEE-754 order, zero duplicates)
                bi = tl.minimum(_pick_lowest_live(sel_clean, live, n[None, :], N_PAD), N - 1)
                hit = (n[None, :] == bi[:, None]) & live
                if WITH_STATS:
                    c_acc += hit.to(tl.int32)
                live = live & (~hit)
                out_id = bi + g * N if FLAT_IDS else bi
                tl.store(idx_ptr + out_row + j, out_id, mask=rm)
                if STORE_GATE:
                    xg = tl.load(x_ptr + rows64 * stride_xt + g64 * stride_xg + bi.to(tl.int64),
                                 mask=rm, other=0.0).to(tl.float32)
                    if SCORE_MODE == 1:
                        gv = tl.where(rm, tl.exp(xg - rmax) / se, 0.0)
                    elif SCORE_MODE == 2:
                        gv = tl.where(rm, tl.sigmoid(xg), 0.0)
                    else:
                        gv = tl.where(rm, xg, 0.0)
                    tl.store(gate_ptr + out_row + j, gv, mask=rm)
                    if NORM_TOPK:
                        gsum += gv
            if STORE_GATE and NORM_TOPK:
                inv_gs = 1.0 / tl.maximum(gsum, 1e-20)
                for j in range(0, K):
                    gv = tl.load(gate_ptr + out_row + j, mask=rm, other=0.0)
                    tl.store(gate_ptr + out_row + j, gv * inv_gs, mask=rm)
            tb += BT
        if WITH_STATS:
            po = (c64 * G64 + g64) * N64 + n
            tl.store(psum_ptr + po, tl.sum(p_acc, axis=0), mask=nm)
            tl.store(pcnt_ptr + po, tl.sum(c_acc, axis=0), mask=nm)

    @triton.jit
    def _reduce_partials_kernel(src_ptr, dst_ptr, C, G, N, scale,
                                IS_INT: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_N: tl.constexpr):
        """dst[f, g, n] = scale * sum_c src[f, c, g, n] in fixed order (deterministic)."""
        fg = tl.program_id(0)
        bn = tl.program_id(1)
        f = fg // G
        g = fg % G
        G64 = (tl.full((), 0, tl.int64) + G)
        N64 = (tl.full((), 0, tl.int64) + N)
        n = bn * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = n < N
        cr = tl.arange(0, BLOCK_C)
        base = (f.to(tl.int64) * (tl.full((), 0, tl.int64) + C) * G64 + g.to(tl.int64)) * N64
        if IS_INT:
            acc = tl.zeros([BLOCK_N], dtype=tl.int32)
        else:
            acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + cr
            m2 = (cc < C)[:, None] & nm[None, :]
            v = tl.load(src_ptr + base + cc.to(tl.int64)[:, None] * (G64 * N64) + n[None, :], mask=m2, other=0)
            acc += tl.sum(v, axis=0)
        out = dst_ptr + (f.to(tl.int64) * G64 + g.to(tl.int64)) * N64 + n
        if IS_INT:
            tl.store(out, acc.to(dst_ptr.dtype.element_ty), mask=nm)
        else:
            tl.store(out, (acc * scale).to(dst_ptr.dtype.element_ty), mask=nm)

    # ---------------------------- router backward ----------------------------

    @triton.jit
    def _router_bwd_kernel(
        x_ptr, lse_ptr, idx_ptr, gate_ptr, dgate_ptr, dpm_ptr, dx_ptr,
        S, G, N, K, T_f, stride_xs, stride_dxs,
        HAS_DPMEAN: tl.constexpr, NORM_TOPK: tl.constexpr, IS_SIGMOID: tl.constexpr,
        BS: tl.constexpr, N_PAD: tl.constexpr,
    ):
        """Softmax: dx = p * (u - <p, u>).  Sigmoid: dx = p * (1 - p) * u.

        u = d(probs_mean)[frame, g]/T_f + scatter(dL/dp_selected).
        """
        pid64 = tl.program_id(0).to(tl.int64)
        S64 = tl.full((), 0, tl.int64) + S
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        Tf64 = tl.full((), 0, tl.int64) + T_f
        rows64 = pid64 * BS + tl.arange(0, BS).to(tl.int64)
        rm = rows64 < S64
        n = tl.arange(0, N_PAD)
        nm = n < N
        m2 = rm[:, None] & nm[None, :]
        g_r = (rows64 % G64).to(tl.int32)
        f_r = (rows64 // G64) // Tf64
        x = tl.load(x_ptr + rows64[:, None] * stride_xs + n[None, :], mask=m2, other=-float("inf")).to(tl.float32)
        if IS_SIGMOID:
            p = tl.where(m2, tl.sigmoid(x), 0.0)
        else:
            rmax = tl.where(rm, tl.max(x, axis=1), 0.0)
            ex = tl.where(m2, tl.exp(x - rmax[:, None]), 0.0)
            p = ex / tl.where(rm, tl.sum(ex, axis=1), 1.0)[:, None]
        if HAS_DPMEAN:
            fg = f_r * G64 + g_r.to(tl.int64)
            u = tl.load(dpm_ptr + fg[:, None] * N64 + n[None, :], mask=m2, other=0.0).to(tl.float32)
        else:
            u = tl.zeros([BS, N_PAD], dtype=tl.float32)
        goff = g_r * N
        if NORM_TOPK:
            sum_p = tl.zeros([BS], dtype=tl.float32)
            dot = tl.zeros([BS], dtype=tl.float32)
            for j in range(0, K):
                loc = tl.load(idx_ptr + rows64 * K64 + j, mask=rm, other=0) - goff
                gv = tl.load(gate_ptr + rows64 * K64 + j, mask=rm, other=0.0).to(tl.float32)
                dgv = tl.load(dgate_ptr + rows64 * K64 + j, mask=rm, other=0.0).to(tl.float32)
                sum_p += tl.sum(tl.where(n[None, :] == loc[:, None], p, 0.0), axis=1)
                dot += dgv * gv
            inv = 1.0 / tl.maximum(sum_p, 1e-20)
            corr = tl.where(sum_p >= 1e-20, dot, 0.0)
            for j in range(0, K):
                loc = tl.load(idx_ptr + rows64 * K64 + j, mask=rm, other=0) - goff
                dgv = tl.load(dgate_ptr + rows64 * K64 + j, mask=rm, other=0.0).to(tl.float32)
                u = tl.where(n[None, :] == loc[:, None], u + ((dgv - corr) * inv)[:, None], u)
        else:
            for j in range(0, K):
                loc = tl.load(idx_ptr + rows64 * K64 + j, mask=rm, other=0) - goff
                dgv = tl.load(dgate_ptr + rows64 * K64 + j, mask=rm, other=0.0).to(tl.float32)
                u = tl.where(n[None, :] == loc[:, None], u + dgv[:, None], u)
        if IS_SIGMOID:
            dx = tl.where(m2, p * (1.0 - p) * u, 0.0)
        else:
            dpu = tl.sum(p * u, axis=1)
            dx = p * (u - dpu[:, None])
        tl.store(dx_ptr + rows64[:, None] * stride_dxs + n[None, :], dx, mask=m2)

    # ---------------------------- GMoE-FS ----------------------------

    @triton.jit
    def _gmoe_fs_stats_kernel(
        x_ptr, tb_ptr, lse_ptr, rmax_ptr, rse_ptr, top1_ptr, psum_ptr,
        T_f, G, N, C, chunk_rows, stride_xf, stride_xt, stride_xg,
        HAS_TOK_BIAS: tl.constexpr, BT: tl.constexpr, N_PAD: tl.constexpr,
    ):
        """CTA (frame f, chunk c, group g): lse, unrestricted top-1 and partial prob sums."""
        fc = tl.program_id(0)
        g = tl.program_id(1)
        f = fc // C
        c = fc % C
        f64 = f.to(tl.int64)
        c64 = c.to(tl.int64)
        g64 = g.to(tl.int64)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        C64 = tl.full((), 0, tl.int64) + C
        Tf64 = tl.full((), 0, tl.int64) + T_f
        cr64 = tl.full((), 0, tl.int64) + chunk_rows
        n = tl.arange(0, N_PAD)
        nm = n < N
        rr64 = tl.arange(0, BT).to(tl.int64)
        if HAS_TOK_BIAS:
            tb = tl.load(tb_ptr + g64 * N64 + n, mask=nm, other=0.0).to(tl.float32)
        else:
            tb = tl.zeros([N_PAD], dtype=tl.float32)
        p_acc = tl.zeros([BT, N_PAD], dtype=tl.float32)
        t0 = c64 * cr64
        t1 = tl.minimum(t0 + cr64, Tf64)
        tt = t0
        while tt < t1:
            rows64 = tt + rr64
            rm = rows64 < t1
            m2 = rm[:, None] & nm[None, :]
            x = tl.load(x_ptr + f64 * stride_xf + rows64[:, None] * stride_xt + g64 * stride_xg + n[None, :],
                        mask=m2, other=-float("inf")).to(tl.float32)
            rmax = tl.where(rm, tl.max(x, axis=1), 0.0)
            ex = tl.where(m2, tl.exp(x - rmax[:, None]), 0.0)
            se = tl.where(rm, tl.sum(ex, axis=1), 1.0)
            p = ex / se[:, None]
            row_id = (f64 * Tf64 + rows64) * G64 + g64
            tl.store(lse_ptr + row_id, rmax + tl.log(se), mask=rm)
            tl.store(rmax_ptr + row_id, rmax, mask=rm)
            tl.store(rse_ptr + row_id, se, mask=rm)
            raw_s1 = p + tb[None, :]
            s1_clean = tl.where(raw_s1 != raw_s1, -float("inf"), raw_s1)
            t1i = tl.minimum(_pick_lowest_live(s1_clean, m2, n[None, :], N_PAD), N - 1)
            tl.store(top1_ptr + row_id, t1i.to(tl.int32), mask=rm)
            p_acc += p
            tt += BT
        po = ((f64 * C64 + c64) * G64 + g64) * N64 + n
        tl.store(psum_ptr + po, tl.sum(p_acc, axis=0), mask=nm)

    @triton.jit
    def _gmoe_fs_topm_kernel(pbar_ptr, fb_ptr, active_ptr, G, N, M,
                             HAS_FRAME_BIAS: tl.constexpr, N_PAD: tl.constexpr):
        f = tl.program_id(0)
        g = tl.program_id(1)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        M64 = tl.full((), 0, tl.int64) + M
        fg = f.to(tl.int64) * G64 + g.to(tl.int64)
        n = tl.arange(0, N_PAD)
        nm = n < N
        pb = tl.load(pbar_ptr + fg * N64 + n, mask=nm, other=0.0)
        if HAS_FRAME_BIAS:
            pb += tl.load(fb_ptr + g.to(tl.int64) * N64 + n, mask=nm, other=0.0).to(tl.float32)
        sel_clean = tl.where(pb != pb, -float("inf"), pb)
        live = nm
        out_base = fg * M64
        for m_i in range(0, M):
            v = tl.where(live, sel_clean, -float("inf"))
            mx = tl.max(v, axis=0)
            be = tl.minimum(tl.min(tl.where(live & (v == mx), n, N_PAD), axis=0), N - 1)
            tl.store(active_ptr + out_base + m_i, be.to(tl.int32))
            live = live & (n != be)

    @triton.jit
    def _gmoe_fs_token_kernel(
        x_ptr, rmax_ptr, rse_ptr, active_ptr, tb_ptr, top1_ptr, gidx_ptr, cidx_ptr, gate_ptr, miss_ptr,
        T_f, G, N, M, K, NB, stride_xf, stride_xt, stride_xg,
        HAS_TOK_BIAS: tl.constexpr, NORM_TOPK: tl.constexpr,
        BT: tl.constexpr, M_PAD: tl.constexpr,
    ):
        """CTA (frame f, row block, group g): gathers the M active logits/row -> TopK inside A_{f,g}."""
        fb = tl.program_id(0)
        g = tl.program_id(1)
        f = fb // NB
        blk = fb % NB
        f64 = f.to(tl.int64)
        g64 = g.to(tl.int64)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        M64 = tl.full((), 0, tl.int64) + M
        K64 = tl.full((), 0, tl.int64) + K
        Tf64 = tl.full((), 0, tl.int64) + T_f
        mo = tl.arange(0, M_PAD)
        mmask = mo < M
        a_ids = tl.load(active_ptr + (f64 * G64 + g64) * M64 + mo, mask=mmask, other=0)
        rows64 = blk.to(tl.int64) * BT + tl.arange(0, BT).to(tl.int64)
        rm = rows64 < Tf64
        m2 = rm[:, None] & mmask[None, :]
        row_id = (f64 * Tf64 + rows64) * G64 + g64
        rmax = tl.load(rmax_ptr + row_id, mask=rm, other=0.0)
        rse = tl.load(rse_ptr + row_id, mask=rm, other=1.0)
        x = tl.load(x_ptr + f64 * stride_xf + rows64[:, None] * stride_xt + g64 * stride_xg
                    + a_ids.to(tl.int64)[None, :], mask=m2, other=-float("inf")).to(tl.float32)
        p = tl.where(m2, tl.exp(x - rmax[:, None]) / rse[:, None], 0.0)
        if HAS_TOK_BIAS:
            tbs = tl.load(tb_ptr + g64 * N64 + a_ids, mask=mmask, other=0.0).to(tl.float32)
        else:
            tbs = tl.zeros([M_PAD], dtype=tl.float32)
        u1 = tl.load(top1_ptr + row_id, mask=rm, other=0)
        hit1 = tl.sum((m2 & (a_ids[None, :] == u1[:, None])).to(tl.int32), axis=1)
        tl.store(miss_ptr + row_id, (hit1 == 0).to(tl.int32), mask=rm)
        raw_sel = p + tbs[None, :]
        sel_clean = tl.where(raw_sel != raw_sel, -float("inf"), raw_sel)
        live = m2
        gsum = tl.zeros([BT], dtype=tl.float32)
        out_row = row_id * K64
        for j in range(0, K):
            # ties break on the GLOBAL expert id (identical to full routing when M == N')
            be = tl.minimum(_pick_lowest_live(sel_clean, live, a_ids[None, :], 1 << 30), N - 1)
            hit = (a_ids[None, :] == be[:, None]) & live
            bm = tl.sum(tl.where(hit, mo[None, :], 0), axis=1)
            bp = tl.sum(tl.where(hit, p, 0.0), axis=1)
            live = live & (~hit)
            tl.store(gidx_ptr + out_row + j, be + g * N, mask=rm)
            tl.store(cidx_ptr + out_row + j, bm + g * M, mask=rm)
            tl.store(gate_ptr + out_row + j, bp, mask=rm)
            if NORM_TOPK:
                gsum += bp
        if NORM_TOPK:
            inv_gs = 1.0 / tl.maximum(gsum, 1e-20)
            for j in range(0, K):
                gv = tl.load(gate_ptr + out_row + j, mask=rm, other=0.0)
                tl.store(gate_ptr + out_row + j, gv * inv_gs, mask=rm)


def _reduce_partials(src: torch.Tensor, dst: torch.Tensor, f: int, c: int, g: int, n: int,
                     scale: float, key: str) -> None:
    is_int = not src.dtype.is_floating_point
    block_n = min(256, max(16, _next_pow2(n)))
    block_c = max(2, min(64, TILE_ELEMS // block_n))
    ck = _reduce_partials_kernel[(f * g, _cdiv(n, block_n))](
        src, dst, c, g, n, float(scale), IS_INT=is_int, BLOCK_C=block_c, BLOCK_N=block_n, num_warps=4
    )
    _record_compiled((key, src.device.index, is_int, block_c, block_n), ck)


# =============================================================================
# Reference PyTorch implementations (CPU / FP64 gradcheck / out-of-range shapes)
# =============================================================================


def _stable_topk_idx(sel: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k indices with deterministic lowest-index tie-break (matches the Triton max/min-index selection)."""
    sel = torch.where(sel != sel, torch.full_like(sel, float("-inf")), sel)  # NaN ranks last
    return torch.sort(sel, dim=-1, descending=True, stable=True).indices[..., :k]


_INT32_MAX = (1 << 31) - 1


def _ref_counting_sort_route_meta(flat_idx: torch.Tensor, num_experts: int, k: int):
    flat = flat_idx.reshape(-1).to(torch.int64)
    r = flat.numel()
    dev = flat.device
    if r == 0:
        z = torch.zeros(num_experts, device=dev, dtype=torch.int32)
        return (
            torch.empty(0, device=dev, dtype=torch.int64),
            torch.empty(0, device=dev, dtype=torch.int32),
            torch.empty(0, device=dev, dtype=torch.int32),
            torch.empty(0, device=dev, dtype=torch.int32),
            z.clone(),
            z,
        )
    if (not flat.is_cuda) and (not bool(((flat >= 0) & (flat < num_experts)).all())):
        raise ValueError(f"expert id outside [0, {num_experts})")
    perm = torch.argsort(flat, stable=True).contiguous()
    sorted_tok = (perm // k).to(torch.int32).contiguous()
    sorted_slot = (perm % k).to(torch.int32).contiguous()
    inv = torch.empty(r, device=dev, dtype=torch.int32)
    inv[perm] = torch.arange(r, device=dev, dtype=torch.int32)
    counts = torch.zeros(num_experts, device=dev, dtype=torch.int32).scatter_add_(
        0, flat, torch.ones(r, device=dev, dtype=torch.int32)
    )
    offs = torch.cumsum(counts, 0, dtype=torch.int32)
    return perm, sorted_tok, sorted_slot, inv, offs, counts


def _wdt(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _ref_softmax_topk_fwd(logits_3d, bias, has_bias, k, norm_topk, with_stats=True):
    t, g, n = logits_3d.shape
    dev = logits_3d.device
    wdt = _wdt(logits_3d)
    sn = n if with_stats else 0
    if t == 0 or g == 0:
        return (
            torch.empty((0, k), device=dev, dtype=torch.int32),
            torch.empty((0, k), device=dev, dtype=wdt),
            torch.empty((0,), device=dev, dtype=wdt),
            torch.zeros((g, sn), device=dev, dtype=wdt),
            torch.zeros((g, sn), device=dev, dtype=torch.int64),
        )
    lf = logits_3d.to(dtype=wdt)
    lse = torch.logsumexp(lf, dim=-1)
    probs = torch.softmax(lf, dim=-1)
    sel = probs if not has_bias else probs + bias.to(dtype=wdt).reshape(1, g, n)
    idx_loc = _stable_topk_idx(sel, k)
    gate = probs.gather(-1, idx_loc)
    if norm_topk:
        gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-20)
    g_offs = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)
    flat_idx = (idx_loc + g_offs).to(torch.int32).reshape(t * g, k).contiguous()
    if with_stats:
        fl = flat_idx.reshape(-1).long()
        counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(0, fl, torch.ones_like(fl)).view(g, n)
        probs_mean = (probs.sum(dim=0) / float(t)).contiguous()
    else:
        counts = torch.zeros((g, sn), device=dev, dtype=torch.int64)
        probs_mean = torch.zeros((g, sn), device=dev, dtype=wdt)
    return flat_idx, gate.reshape(t * g, k).contiguous(), lse.reshape(t * g).contiguous(), probs_mean, counts


def _ref_softmax_topk_bwd(dgate, d_pmean, has_dpmean, logits_3d, lse, flat_idx, gate, norm_topk, rows_per_frame):
    t, g, n = logits_3d.shape
    wdt = _wdt(logits_3d)
    s = t * g
    if s == 0:
        return torch.empty((t, g, n), device=logits_3d.device, dtype=wdt)
    lf = logits_3d.to(dtype=wdt).reshape(s, n)
    p = torch.softmax(lf, dim=-1)
    rows = torch.arange(s, device=lf.device, dtype=torch.int64)
    g_ids = rows % g
    f_ids = (rows // g) // max(rows_per_frame, 1)
    loc = flat_idx.long() - (g_ids * n).unsqueeze(-1)
    if has_dpmean:
        u = (d_pmean.to(dtype=wdt).reshape(-1, g, n) / float(max(rows_per_frame, 1)))[f_ids, g_ids].clone()
    else:
        u = torch.zeros_like(p)
    dg = dgate.to(dtype=wdt)
    if norm_topk:
        raw = p.gather(-1, loc).sum(-1, keepdim=True)
        den = raw.clamp_min(1e-20)
        dot = (dg * gate.to(dtype=wdt)).sum(-1, keepdim=True)
        corr = torch.where(raw >= 1e-20, dot, torch.zeros_like(dot))
        u = u.scatter_add(-1, loc, (dg - corr) / den)
    else:
        u = u.scatter_add(-1, loc, dg)
    dx = p * (u - (p * u).sum(-1, keepdim=True))
    return dx.reshape(t, g, n).contiguous()


def _ref_sigmoid_topk_fwd(logits_3d, bias, has_bias, k, norm_topk, with_stats=True, compute_lse=False):
    t, g, n = logits_3d.shape
    dev = logits_3d.device
    wdt = _wdt(logits_3d)
    sn = n if with_stats else 0
    if t == 0 or g == 0:
        return (
            torch.empty((0, k), device=dev, dtype=torch.int32),
            torch.empty((0, k), device=dev, dtype=wdt),
            torch.empty((0,), device=dev, dtype=wdt),
            torch.zeros((g, sn), device=dev, dtype=wdt),
            torch.zeros((g, sn), device=dev, dtype=torch.int64),
        )
    lf = logits_3d.to(dtype=wdt)
    lse = torch.logsumexp(lf, dim=-1).reshape(t * g).contiguous() if compute_lse else torch.empty((0,), device=dev, dtype=wdt)
    probs = torch.sigmoid(lf)
    sel = probs if not has_bias else probs + bias.to(dtype=wdt).reshape(1, g, n)
    idx_loc = _stable_topk_idx(sel, k)
    gate = probs.gather(-1, idx_loc)
    if norm_topk:
        gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-20)
    g_offs = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)
    flat_idx = (idx_loc + g_offs).to(torch.int32).reshape(t * g, k).contiguous()
    if with_stats:
        fl = flat_idx.reshape(-1).long()
        counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(0, fl, torch.ones_like(fl)).view(g, n)
        probs_mean = (probs.sum(dim=0) / float(t)).contiguous()
    else:
        counts = torch.zeros((g, sn), device=dev, dtype=torch.int64)
        probs_mean = torch.zeros((g, sn), device=dev, dtype=wdt)
    return flat_idx, gate.reshape(t * g, k).contiguous(), lse, probs_mean, counts


def _ref_sigmoid_topk_bwd(dgate, d_pmean, has_dpmean, logits_3d, flat_idx, gate, norm_topk, rows_per_frame):
    t, g, n = logits_3d.shape
    wdt = _wdt(logits_3d)
    s = t * g
    if s == 0:
        return torch.empty((t, g, n), device=logits_3d.device, dtype=wdt)
    lf = logits_3d.to(dtype=wdt).reshape(s, n)
    p = torch.sigmoid(lf)
    rows = torch.arange(s, device=lf.device, dtype=torch.int64)
    g_ids = rows % g
    f_ids = (rows // g) // max(rows_per_frame, 1)
    loc = flat_idx.long() - (g_ids * n).unsqueeze(-1)
    if has_dpmean:
        u = (d_pmean.to(dtype=wdt).reshape(-1, g, n) / float(max(rows_per_frame, 1)))[f_ids, g_ids].clone()
    else:
        u = torch.zeros_like(p)
    dg = dgate.to(dtype=wdt)
    if norm_topk:
        raw = p.gather(-1, loc).sum(-1, keepdim=True)
        den = raw.clamp_min(1e-20)
        dot = (dg * gate.to(dtype=wdt)).sum(-1, keepdim=True)
        corr = torch.where(raw >= 1e-20, dot, torch.zeros_like(dot))
        u = u.scatter_add(-1, loc, (dg - corr) / den)
    else:
        u = u.scatter_add(-1, loc, dg)
    dx = p * (1.0 - p) * u
    return dx.reshape(t, g, n).contiguous()


def _ref_gmoe_fs_route_fwd(logits_4d, tok_bias, has_tok_bias, frame_bias, has_frame_bias, frame_m, k, norm_topk):
    bf, tf, g, n = logits_4d.shape
    dev = logits_4d.device
    wdt = _wdt(logits_4d)
    if bf == 0 or g == 0:
        return (
            torch.empty((0, k), device=dev, dtype=torch.int32),
            torch.empty((0, k), device=dev, dtype=torch.int32),
            torch.empty((bf, g, frame_m), device=dev, dtype=torch.int32),
            torch.empty((0, k), device=dev, dtype=wdt),
            torch.empty((0,), device=dev, dtype=wdt),
            torch.zeros((bf, g, n), device=dev, dtype=wdt),
            torch.zeros((g, n), device=dev, dtype=torch.int64),
            torch.zeros((g, n), device=dev, dtype=torch.int64),
            torch.zeros((), device=dev, dtype=torch.int64),
        )
    if tf == 0:
        pbar = torch.zeros((bf, g, n), device=dev, dtype=wdt)
        sel_f = pbar if not has_frame_bias else pbar + frame_bias.to(dtype=wdt).reshape(1, g, n)
        active = _stable_topk_idx(sel_f, frame_m)  # valid deterministic [0, N) ids even when T_f == 0
        fr_flat = (active + (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)).reshape(-1)
        frame_counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(
            0, fr_flat, torch.ones_like(fr_flat)).view(g, n)
        return (
            torch.empty((0, k), device=dev, dtype=torch.int32),
            torch.empty((0, k), device=dev, dtype=torch.int32),
            active.to(dtype=torch.int32, memory_format=torch.contiguous_format),
            torch.empty((0, k), device=dev, dtype=wdt),
            torch.empty((0,), device=dev, dtype=wdt),
            pbar,
            torch.zeros((g, n), device=dev, dtype=torch.int64),
            frame_counts,
            torch.zeros((), device=dev, dtype=torch.int64),
        )
    lf = logits_4d.to(dtype=wdt)
    lse = torch.logsumexp(lf, dim=-1)
    probs = torch.softmax(lf, dim=-1)
    pbar = (probs.sum(dim=1) / float(tf)).contiguous()
    sel_f = pbar if not has_frame_bias else pbar + frame_bias.to(dtype=wdt).reshape(1, g, n)
    active = _stable_topk_idx(sel_f, frame_m)  # [Bf, G, M]
    tb = tok_bias.to(dtype=wdt).reshape(1, 1, g, n) if has_tok_bias else None
    sel_u = probs if tb is None else probs + tb
    top1 = _stable_topk_idx(sel_u, 1)[..., 0] if n > 0 else torch.zeros((bf, tf, g), device=dev, dtype=torch.int64)
    in_sub = (active.unsqueeze(1) == top1.unsqueeze(-1)).any(dim=-1)
    miss = (~in_sub).to(torch.int64).sum()
    a_exp = active.unsqueeze(1).expand(bf, tf, g, frame_m)
    p_sub = probs.gather(-1, a_exp)
    sel_sub = p_sub if tb is None else p_sub + tb.expand(bf, tf, g, n).gather(-1, a_exp)
    # ties break on the global expert id (matches the Triton kernel and full routing when M == N')
    id_order = torch.argsort(a_exp, dim=-1, stable=True)
    top_m = id_order.gather(-1, _stable_topk_idx(sel_sub.gather(-1, id_order), k))
    loc_e = a_exp.gather(-1, top_m)
    gate = p_sub.gather(-1, top_m)
    if norm_topk:
        gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-20)
    goff = torch.arange(g, device=dev, dtype=torch.int64).view(1, 1, g, 1)
    global_idx = (loc_e + goff * n).to(dtype=torch.int32, memory_format=torch.contiguous_format).reshape(
        bf * tf * g, k).contiguous()
    compact_idx = (top_m + goff * frame_m).to(dtype=torch.int32, memory_format=torch.contiguous_format).reshape(
        bf * tf * g, k).contiguous()
    tf_flat = global_idx.reshape(-1).long()
    tok_counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(
        0, tf_flat, torch.ones_like(tf_flat)).view(g, n)
    fr_flat = (active + (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)).reshape(-1)
    frame_counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(
        0, fr_flat, torch.ones_like(fr_flat)).view(g, n)
    return (global_idx, compact_idx, active.to(dtype=torch.int32, memory_format=torch.contiguous_format),
            gate.reshape(bf * tf * g, k).contiguous(), lse.reshape(bf * tf * g).contiguous(),
            pbar, tok_counts, frame_counts, miss)


# =============================================================================
# Custom ops
# =============================================================================


def _validate_sort_args(flat_idx: torch.Tensor, num_experts: int, k: int) -> int:
    if flat_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"counting_sort_route_meta expects int32/int64 expert ids, got {flat_idx.dtype}")
    if num_experts < 0 or k < 0:
        raise ValueError(f"num_experts ({num_experts}) and k ({k}) must be >= 0")
    if num_experts > _INT32_MAX:
        raise ValueError(f"num_experts ({num_experts}) exceeds int32 range")
    r = flat_idx.numel()
    if r > _INT32_MAX:
        raise ValueError(f"flat_idx.numel() ({r}) exceeds int32 output ABI")
    if r > 0 and (num_experts < 1 or k < 1):
        raise ValueError(f"non-empty sort (r={r}) requires num_experts >= 1 and k >= 1, got E={num_experts}, k={k}")
    return r


@torch.library.custom_op(f"{NS}::gmoe_counting_sort_route_meta", mutates_args=())
def _counting_sort_route_meta_op(
    flat_idx: torch.Tensor, num_experts: int, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r = _validate_sort_args(flat_idx, num_experts, k)
    flat = flat_idx.reshape(-1).contiguous()
    dev = flat.device
    if r == 0 or (not _HAS_TRITON) or (not flat.is_cuda):
        return _ref_counting_sort_route_meta(flat, num_experts, k)
    capturing = torch.cuda.is_current_stream_capturing()
    if CHECK_IDS and not capturing:
        # device-side assert (no host sync): out-of-range ids would otherwise leave perm/inv slots unwritten
        torch._assert_async(((flat >= 0) & (flat < num_experts)).all(), "expert id outside [0, num_experts)")
    c = _choose_sort_chunks(r, num_experts)
    chunk_len = _cdiv(r, c)
    tile = 32
    hist = torch.zeros((c, num_experts), device=dev, dtype=torch.int32)
    counts = torch.empty((num_experts,), device=dev, dtype=torch.int32)
    offs = torch.empty((num_experts,), device=dev, dtype=torch.int32)
    # Under CUDA graph capture (or CHECK_IDS=False), zero-init perm/sorted_* and fill inv with sentinel r
    # so skipped OOB IDs never expose garbage pointers AND never alias valid sorted row 0 in combine().
    alloc = torch.zeros if (capturing or not CHECK_IDS) else torch.empty
    perm = alloc((r,), device=dev, dtype=torch.int64)
    sorted_tok = alloc((r,), device=dev, dtype=torch.int32)
    sorted_slot = alloc((r,), device=dev, dtype=torch.int32)
    inv = torch.full((r,), r, device=dev, dtype=torch.int32) if (capturing or not CHECK_IDS) else torch.empty(
        (r,), device=dev, dtype=torch.int32)
    ck = _csort_chunk_hist_kernel[(c,)](flat, hist, r, num_experts, chunk_len, TILE=tile, num_warps=1)
    _record_compiled(("csort_hist", dev.index, flat.dtype), ck)
    block_e = min(COLSCAN_BE, max(16, _next_pow2(num_experts)))
    block_c = COLSCAN_BC
    ck = _csort_col_scan_kernel[(_cdiv(num_experts, block_e),)](
        hist, counts, c, num_experts, BLOCK_C=block_c, BLOCK_E=block_e, num_warps=4)
    _record_compiled(("csort_col_scan", dev.index, block_e), ck)
    if num_experts <= 8192:
        e_pad = max(16, _next_pow2(num_experts))
        ck = _csort_expert_prefix_kernel[(1,)](counts, offs, num_experts, E_PAD=e_pad,
                                               num_warps=4 if e_pad <= 2048 else 8)
        _record_compiled(("csort_prefix", dev.index, e_pad), ck)
    else:
        torch.cumsum(counts, 0, dtype=torch.int32, out=offs)
    ck = _csort_stable_scatter_kernel[(c,)](flat, hist, offs, counts, perm, sorted_tok, sorted_slot, inv,
                                            r, num_experts, k, chunk_len, TILE=tile, num_warps=1)
    _record_compiled(("csort_scatter", dev.index, flat.dtype), ck)
    return perm, sorted_tok, sorted_slot, inv, offs, counts


@_counting_sort_route_meta_op.register_fake
def _(flat_idx, num_experts, k):
    r = _validate_sort_args(flat_idx, num_experts, k)
    dev = flat_idx.device
    i32 = torch.int32
    return (torch.empty((r,), device=dev, dtype=torch.int64), torch.empty((r,), device=dev, dtype=i32),
            torch.empty((r,), device=dev, dtype=i32), torch.empty((r,), device=dev, dtype=i32),
            torch.empty((num_experts,), device=dev, dtype=i32), torch.empty((num_experts,), device=dev, dtype=i32))


def _launch_router_fwd(
    x3, bias, has_bias, k, *,
    score_mode: int, norm_topk: bool, with_stats: bool, store_gate: bool, flat_ids: bool,
    compute_lse: bool = True,
):
    """Shared launcher. x3 [T, G, N] with unit inner stride. Returns (idx, gate, lse, pmean, counts).

    ``score_mode``: 0 = raw scores, 1 = softmax, 2 = sigmoid.
    """
    t, g, n = x3.shape
    dev = x3.device
    n_pad = max(16, _next_pow2(n))
    bt, nw = _topk_cfg(n_pad, with_stats)
    if with_stats:
        c, chunk_rows = _choose_row_chunks(t, g, bt)
    else:
        chunk_rows = bt
        c = max(1, _cdiv(t, bt))
    idx = torch.empty((t * g, k), device=dev, dtype=torch.int32)
    gate = torch.empty((t * g, k), device=dev, dtype=torch.float32) if store_gate else idx
    want_lse = bool(compute_lse and score_mode in (1, 2))
    lse = torch.empty((t * g,), device=dev, dtype=torch.float32) if want_lse else torch.empty((0,), device=dev, dtype=torch.float32)
    lse_arg = lse if want_lse else idx
    if with_stats:
        psum = torch.empty((c, g, n), device=dev, dtype=torch.float32)
        pcnt = torch.empty((c, g, n), device=dev, dtype=torch.int32)
    else:
        psum = pcnt = idx
    bc = bias.float().contiguous() if has_bias else x3
    ck = _router_fwd_kernel[(c, g)](
        x3, bc, idx, gate, lse_arg, psum, pcnt, t, g, n, k, x3.stride(0), x3.stride(1), chunk_rows,
        HAS_BIAS=bool(has_bias), SCORE_MODE=int(score_mode), NORM_TOPK=bool(norm_topk), WITH_STATS=bool(with_stats),
        STORE_GATE=bool(store_gate), FLAT_IDS=bool(flat_ids), COMPUTE_LSE=want_lse, BT=bt, N_PAD=n_pad,
        num_warps=nw,
    )
    _record_compiled(("router_fwd", dev.index, x3.dtype, bool(has_bias), int(score_mode), bool(norm_topk),
                      bool(with_stats), bool(store_gate), want_lse, n_pad, bt, nw), ck)
    if with_stats:
        pmean = torch.empty((g, n), device=dev, dtype=torch.float32)
        counts = torch.empty((g, n), device=dev, dtype=torch.int64)
        _reduce_partials(psum, pmean, 1, c, g, n, 1.0 / float(t), "reduce_f32")
        _reduce_partials(pcnt, counts, 1, c, g, n, 1.0, "reduce_i32")
    else:
        pmean = torch.zeros((g, 0), device=dev, dtype=torch.float32)
        counts = torch.zeros((g, 0), device=dev, dtype=torch.int64)
    return idx, gate, lse, pmean, counts


def _x3_view(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


def _validate_router_fwd_args(logits_3d: torch.Tensor, bias: torch.Tensor, has_bias: bool, k: int, op_name: str):
    if logits_3d.ndim != 3:
        raise ValueError(f"{op_name} expects [T, G, N], got {tuple(logits_3d.shape)}")
    t, g, n = logits_3d.shape
    if not (1 <= k <= n):
        raise ValueError(f"top-k {k} out of range for N={n}")
    if has_bias and bias.numel() != g * n:
        raise ValueError(f"{op_name} bias numel {bias.numel()} != G*N ({g}*{n}={g * n})")
    return t, g, n


def _validate_router_bwd_args(
    dgate: torch.Tensor, d_pmean: torch.Tensor, has_dpmean: bool, logits_3d: torch.Tensor,
    lse: torch.Tensor | None, flat_idx: torch.Tensor, gate: torch.Tensor, op_name: str = "fused_softmax_topk_bwd",
):
    if logits_3d.ndim != 3:
        raise ValueError(f"{op_name} expects logits_3d [T, G, N], got {tuple(logits_3d.shape)}")
    t, g, n = logits_3d.shape
    s = t * g
    if flat_idx.ndim != 2 or flat_idx.shape[0] != s:
        raise ValueError(f"flat_idx expects [{s}, K], got {tuple(flat_idx.shape)}")
    if dgate.shape != flat_idx.shape or gate.shape != flat_idx.shape:
        raise ValueError(f"dgate {tuple(dgate.shape)} and gate {tuple(gate.shape)} must match flat_idx {tuple(flat_idx.shape)}")
    if lse is not None and lse.shape != (s,):
        raise ValueError(f"lse expects [{s}], got {tuple(lse.shape)}")
    if has_dpmean and g * n > 0 and (d_pmean.numel() == 0 or d_pmean.numel() % (g * n) != 0):
        raise ValueError(f"d_pmean numel {d_pmean.numel()} incompatible with G*N={g * n}")
    return t, g, n


def _validate_gmoe_fs_args(
    logits_4d: torch.Tensor, tok_bias: torch.Tensor, has_tok_bias: bool,
    frame_bias: torch.Tensor, has_frame_bias: bool, frame_m: int, k: int,
):
    if logits_4d.ndim != 4:
        raise ValueError(f"gmoe_fs_route_fwd expects [B_f, T_f, G, N], got {tuple(logits_4d.shape)}")
    bf, tf, g, n = logits_4d.shape
    if not (1 <= k <= frame_m <= n):
        raise ValueError(f"Require 1 <= k ({k}) <= frame_m ({frame_m}) <= N ({n})")
    if has_tok_bias and tok_bias.numel() != g * n:
        raise ValueError(f"tok_bias numel {tok_bias.numel()} != G*N ({g * n})")
    if has_frame_bias and frame_bias.numel() != g * n:
        raise ValueError(f"frame_bias numel {frame_bias.numel()} != G*N ({g * n})")
    return bf, tf, g, n


@torch.library.custom_op(f"{NS}::gmoe_fused_softmax_topk_fwd", mutates_args=())
def _fused_softmax_topk_fwd_op(
    logits_3d: torch.Tensor, bias: torch.Tensor, has_bias: bool, k: int, norm_topk: bool, with_stats: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t, g, n = _validate_router_fwd_args(logits_3d, bias, has_bias, k, "fused_softmax_topk_fwd")
    if t == 0 or g == 0 or (not _use_triton_cuda(logits_3d)) or n > MAX_TRITON_N:
        return _ref_softmax_topk_fwd(logits_3d, bias, has_bias, k, norm_topk, with_stats)
    return _launch_router_fwd(_x3_view(logits_3d), bias, has_bias, k, score_mode=1, norm_topk=norm_topk,
                              with_stats=with_stats, store_gate=True, flat_ids=True, compute_lse=True)


@_fused_softmax_topk_fwd_op.register_fake
def _(logits_3d, bias, has_bias, k, norm_topk, with_stats):
    t, g, n = _validate_router_fwd_args(logits_3d, bias, has_bias, k, "fused_softmax_topk_fwd")
    dev = logits_3d.device
    wdt = _wdt(logits_3d)
    sn = n if with_stats else 0
    return (torch.empty((t * g, k), device=dev, dtype=torch.int32), torch.empty((t * g, k), device=dev, dtype=wdt),
            torch.empty((t * g,), device=dev, dtype=wdt), torch.empty((g, sn), device=dev, dtype=wdt),
            torch.empty((g, sn), device=dev, dtype=torch.int64))


@torch.library.custom_op(f"{NS}::gmoe_fused_softmax_topk_bwd", mutates_args=())
def _fused_softmax_topk_bwd_op(
    dgate: torch.Tensor, d_pmean: torch.Tensor, has_dpmean: bool, logits_3d: torch.Tensor, lse: torch.Tensor,
    flat_idx: torch.Tensor, gate: torch.Tensor, norm_topk: bool, rows_per_frame: int,
) -> torch.Tensor:
    """d logits for gate + probs_mean paths. ``d_pmean`` is [F, G, N] (or [G, N] for F == 1), unscaled."""
    t, g, n = _validate_router_bwd_args(dgate, d_pmean, has_dpmean, logits_3d, lse, flat_idx, gate)
    s = t * g
    dev = logits_3d.device
    if t == 0 or g == 0 or (not _use_triton_cuda(logits_3d)) or n > MAX_TRITON_N:
        return _ref_softmax_topk_bwd(dgate, d_pmean, has_dpmean, logits_3d, lse, flat_idx, gate, norm_topk,
                                     rows_per_frame)
    k = flat_idx.shape[1]
    xc = logits_3d.contiguous().view(s, n)
    dx = torch.empty((s, n), device=dev, dtype=torch.float32)
    dpm = (d_pmean.float() * (1.0 / float(max(rows_per_frame, 1)))).contiguous() if has_dpmean else dx
    n_pad = max(16, _next_pow2(n))
    bs, bw = BWD_CFG.get(n_pad, (_row_tile(n_pad), _num_warps(n_pad)))
    ck = _router_bwd_kernel[(_cdiv(s, bs),)](
        xc, xc, flat_idx.contiguous(), gate.float().contiguous(), dgate.float().contiguous(),
        dpm, dx, s, g, n, k, max(int(rows_per_frame), 1), xc.stride(0), dx.stride(0),
        HAS_DPMEAN=bool(has_dpmean), NORM_TOPK=bool(norm_topk), IS_SIGMOID=False, BS=bs, N_PAD=n_pad, num_warps=bw,
    )
    _record_compiled(("router_bwd", dev.index, xc.dtype, False, bool(has_dpmean), bool(norm_topk), n_pad, bs, bw), ck)
    return dx.view(t, g, n)


@_fused_softmax_topk_bwd_op.register_fake
def _(dgate, d_pmean, has_dpmean, logits_3d, lse, flat_idx, gate, norm_topk, rows_per_frame):
    _validate_router_bwd_args(dgate, d_pmean, has_dpmean, logits_3d, lse, flat_idx, gate)
    return torch.empty(logits_3d.shape, device=logits_3d.device, dtype=_wdt(logits_3d))


def _softmax_topk_setup_ctx(ctx, inputs, output):
    logits_3d, _b, _hb, _k, norm_topk, _ws = inputs
    flat_idx, gate, lse, _pm, _cnt = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(logits_3d, lse, flat_idx, gate)
    ctx.norm_topk = bool(norm_topk)


def _softmax_topk_autograd_bwd(ctx, _didx, dgate, dlse, d_pmean, _dcnt):
    logits_3d, lse, flat_idx, gate = ctx.saved_tensors
    if dgate is None and dlse is None and d_pmean is None:
        return None, None, None, None, None, None
    has_dp = d_pmean is not None and d_pmean.numel() > 0
    if dgate is not None or has_dp:
        dg = dgate if dgate is not None else torch.zeros_like(gate)
        dp = d_pmean if has_dp else logits_3d.new_empty((0,))
        dx = _fused_softmax_topk_bwd_op(dg, dp, has_dp, logits_3d, lse, flat_idx, gate, ctx.norm_topk,
                                        int(logits_3d.shape[0]))
    else:
        dx = torch.zeros(logits_3d.shape, device=logits_3d.device, dtype=_wdt(logits_3d))
    if dlse is not None and logits_3d.numel() > 0:
        p = torch.softmax(logits_3d.to(dtype=dx.dtype), dim=-1)
        dx = dx + dlse.to(dtype=dx.dtype).reshape(logits_3d.shape[:-1]).unsqueeze(-1) * p
    return dx.to(dtype=logits_3d.dtype), None, None, None, None, None


_fused_softmax_topk_fwd_op.register_autograd(_softmax_topk_autograd_bwd, setup_context=_softmax_topk_setup_ctx)


@torch.library.custom_op(f"{NS}::gmoe_fused_sigmoid_topk_fwd", mutates_args=())
def _fused_sigmoid_topk_fwd_op(
    logits_3d: torch.Tensor, bias: torch.Tensor, has_bias: bool, k: int, norm_topk: bool,
    with_stats: bool, compute_lse: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t, g, n = _validate_router_fwd_args(logits_3d, bias, has_bias, k, "fused_sigmoid_topk_fwd")
    if t == 0 or g == 0 or (not _use_triton_cuda(logits_3d)) or n > MAX_TRITON_N:
        return _ref_sigmoid_topk_fwd(logits_3d, bias, has_bias, k, norm_topk, with_stats, compute_lse)
    return _launch_router_fwd(_x3_view(logits_3d), bias, has_bias, k, score_mode=2, norm_topk=norm_topk,
                              with_stats=with_stats, store_gate=True, flat_ids=True, compute_lse=compute_lse)


@_fused_sigmoid_topk_fwd_op.register_fake
def _(logits_3d, bias, has_bias, k, norm_topk, with_stats, compute_lse):
    t, g, n = _validate_router_fwd_args(logits_3d, bias, has_bias, k, "fused_sigmoid_topk_fwd")
    dev = logits_3d.device
    wdt = _wdt(logits_3d)
    sn = n if with_stats else 0
    lse_len = (t * g) if compute_lse else 0
    return (torch.empty((t * g, k), device=dev, dtype=torch.int32), torch.empty((t * g, k), device=dev, dtype=wdt),
            torch.empty((lse_len,), device=dev, dtype=wdt), torch.empty((g, sn), device=dev, dtype=wdt),
            torch.empty((g, sn), device=dev, dtype=torch.int64))


@torch.library.custom_op(f"{NS}::gmoe_fused_sigmoid_topk_bwd", mutates_args=())
def _fused_sigmoid_topk_bwd_op(
    dgate: torch.Tensor, d_pmean: torch.Tensor, has_dpmean: bool, logits_3d: torch.Tensor,
    flat_idx: torch.Tensor, gate: torch.Tensor, norm_topk: bool, rows_per_frame: int,
) -> torch.Tensor:
    """d logits for sigmoid gate + probs_mean paths: ``dx = p * (1 - p) * u``."""
    t, g, n = _validate_router_bwd_args(
        dgate, d_pmean, has_dpmean, logits_3d, None, flat_idx, gate, op_name="fused_sigmoid_topk_bwd"
    )
    s = t * g
    dev = logits_3d.device
    if t == 0 or g == 0 or (not _use_triton_cuda(logits_3d)) or n > MAX_TRITON_N:
        return _ref_sigmoid_topk_bwd(dgate, d_pmean, has_dpmean, logits_3d, flat_idx, gate, norm_topk, rows_per_frame)
    k = flat_idx.shape[1]
    xc = logits_3d.contiguous().view(s, n)
    dx = torch.empty((s, n), device=dev, dtype=torch.float32)
    dpm = (d_pmean.float() * (1.0 / float(max(rows_per_frame, 1)))).contiguous() if has_dpmean else dx
    n_pad = max(16, _next_pow2(n))
    bs, bw = BWD_CFG.get(n_pad, (_row_tile(n_pad), _num_warps(n_pad)))
    ck = _router_bwd_kernel[(_cdiv(s, bs),)](
        xc, xc, flat_idx.contiguous(), gate.float().contiguous(), dgate.float().contiguous(),
        dpm, dx, s, g, n, k, max(int(rows_per_frame), 1), xc.stride(0), dx.stride(0),
        HAS_DPMEAN=bool(has_dpmean), NORM_TOPK=bool(norm_topk), IS_SIGMOID=True, BS=bs, N_PAD=n_pad, num_warps=bw,
    )
    _record_compiled(("router_bwd", dev.index, xc.dtype, True, bool(has_dpmean), bool(norm_topk), n_pad, bs, bw), ck)
    return dx.view(t, g, n)


@_fused_sigmoid_topk_bwd_op.register_fake
def _(dgate, d_pmean, has_dpmean, logits_3d, flat_idx, gate, norm_topk, rows_per_frame):
    _validate_router_bwd_args(
        dgate, d_pmean, has_dpmean, logits_3d, None, flat_idx, gate, op_name="fused_sigmoid_topk_bwd"
    )
    return torch.empty(logits_3d.shape, device=logits_3d.device, dtype=_wdt(logits_3d))


def _sigmoid_topk_setup_ctx(ctx, inputs, output):
    logits_3d, _b, _hb, _k, norm_topk, _ws, compute_lse = inputs
    flat_idx, gate, _lse, _pm, _cnt = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(logits_3d, flat_idx, gate)
    ctx.norm_topk = bool(norm_topk)
    ctx.compute_lse = bool(compute_lse)


def _sigmoid_topk_autograd_bwd(ctx, _didx, dgate, dlse, d_pmean, _dcnt):
    logits_3d, flat_idx, gate = ctx.saved_tensors
    has_dlse = ctx.compute_lse and dlse is not None and dlse.numel() > 0
    has_dp = d_pmean is not None and d_pmean.numel() > 0
    if dgate is None and (not has_dlse) and (not has_dp):
        return None, None, None, None, None, None, None
    if dgate is not None or has_dp:
        dg = dgate if dgate is not None else torch.zeros_like(gate)
        dp = d_pmean if has_dp else logits_3d.new_empty((0,))
        dx = _fused_sigmoid_topk_bwd_op(dg, dp, has_dp, logits_3d, flat_idx, gate, ctx.norm_topk,
                                        int(logits_3d.shape[0]))
    else:
        dx = torch.zeros(logits_3d.shape, device=logits_3d.device, dtype=_wdt(logits_3d))
    if has_dlse and logits_3d.numel() > 0:
        p_sm = torch.softmax(logits_3d.to(dtype=dx.dtype), dim=-1)
        dx = dx + dlse.to(dtype=dx.dtype).reshape(logits_3d.shape[:-1]).unsqueeze(-1) * p_sm
    return dx.to(dtype=logits_3d.dtype), None, None, None, None, None, None


_fused_sigmoid_topk_fwd_op.register_autograd(_sigmoid_topk_autograd_bwd, setup_context=_sigmoid_topk_setup_ctx)


@torch.library.custom_op(f"{NS}::gmoe_select_topk", mutates_args=())
def _select_topk_op(scores_3d: torch.Tensor, bias: torch.Tensor, has_bias: bool, k: int, softmax: bool,
                    flat_ids: bool) -> torch.Tensor:
    t, g, n = _validate_router_fwd_args(scores_3d, bias, has_bias, k, "select_topk")
    dev = scores_3d.device
    if t == 0 or g == 0:
        return torch.empty((0, k), device=dev, dtype=torch.int32)
    if (not _use_triton_cuda(scores_3d)) or n > MAX_TRITON_N:
        wdt = _wdt(scores_3d)
        sf = scores_3d.to(wdt)
        sel = torch.softmax(sf, dim=-1) if softmax else sf
        if has_bias:
            sel = sel + bias.to(wdt).reshape(1, g, n)
        idx = _stable_topk_idx(sel, k)
        if flat_ids:
            idx = idx + (torch.arange(g, device=dev, dtype=idx.dtype) * n).view(1, g, 1)
        return idx.to(dtype=torch.int32, memory_format=torch.contiguous_format).reshape(t * g, k).contiguous()
    idx, *_ = _launch_router_fwd(_x3_view(scores_3d), bias, has_bias, k, score_mode=(1 if softmax else 0),
                                 norm_topk=False, with_stats=False, store_gate=False, flat_ids=flat_ids,
                                 compute_lse=False)
    return idx


@_select_topk_op.register_fake
def _(scores_3d, bias, has_bias, k, softmax, flat_ids):
    t, g, _n = _validate_router_fwd_args(scores_3d, bias, has_bias, k, "select_topk")
    return torch.empty((t * g, k), device=scores_3d.device, dtype=torch.int32)


@torch.library.custom_op(f"{NS}::gmoe_fs_route_fwd", mutates_args=())
def _gmoe_fs_route_fwd_op(
    logits_4d: torch.Tensor, tok_bias: torch.Tensor, has_tok_bias: bool, frame_bias: torch.Tensor,
    has_frame_bias: bool, frame_m: int, k: int, norm_topk: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    bf, tf, g, n = _validate_gmoe_fs_args(logits_4d, tok_bias, has_tok_bias, frame_bias, has_frame_bias, frame_m, k)
    dev = logits_4d.device
    if (bf == 0 or tf == 0 or g == 0 or (not _use_triton_cuda(logits_4d)) or n > MAX_TRITON_N
            or frame_m > MAX_TRITON_M):
        return _ref_gmoe_fs_route_fwd(logits_4d, tok_bias, has_tok_bias, frame_bias, has_frame_bias, frame_m, k,
                                      norm_topk)
    x = logits_4d if logits_4d.stride(-1) == 1 else logits_4d.contiguous()
    tb = tok_bias.float().contiguous() if has_tok_bias else x
    fb = frame_bias.float().contiguous() if has_frame_bias else x
    s = bf * tf * g
    n_pad = max(16, _next_pow2(n))
    m_pad = max(16, _next_pow2(frame_m))
    bt, nws = _topk_cfg(n_pad, True)
    c, chunk_rows = _choose_row_chunks(tf, bf * g, bt)
    lse = torch.empty((s,), device=dev, dtype=torch.float32)
    rmax = torch.empty((s,), device=dev, dtype=torch.float32)
    rse = torch.empty((s,), device=dev, dtype=torch.float32)
    top1 = torch.empty((s,), device=dev, dtype=torch.int32)
    psum = torch.empty((bf, c, g, n), device=dev, dtype=torch.float32)
    ck = _gmoe_fs_stats_kernel[(bf * c, g)](
        x, tb, lse, rmax, rse, top1, psum, tf, g, n, c, chunk_rows, x.stride(0), x.stride(1), x.stride(2),
        HAS_TOK_BIAS=bool(has_tok_bias), BT=bt, N_PAD=n_pad, num_warps=nws)
    _record_compiled(("gmoe_fs_stats", dev.index, x.dtype, bool(has_tok_bias), n_pad, bt, nws), ck)
    pbar = torch.empty((bf, g, n), device=dev, dtype=torch.float32)
    _reduce_partials(psum, pbar, bf, c, g, n, 1.0 / float(tf), "reduce_f32")
    active = torch.empty((bf, g, frame_m), device=dev, dtype=torch.int32)
    ck = _gmoe_fs_topm_kernel[(bf, g)](pbar, fb, active, g, n, frame_m, HAS_FRAME_BIAS=bool(has_frame_bias),
                                       N_PAD=n_pad, num_warps=4 if n_pad <= 1024 else 8)
    _record_compiled(("gmoe_fs_topm", dev.index, bool(has_frame_bias), n_pad), ck)
    bt2, nw2 = FS_TOKEN_CFG.get(m_pad, (2, 4))
    nb = _cdiv(tf, bt2)
    global_idx = torch.empty((s, k), device=dev, dtype=torch.int32)
    compact_idx = torch.empty((s, k), device=dev, dtype=torch.int32)
    gate = torch.empty((s, k), device=dev, dtype=torch.float32)
    miss = torch.empty((s,), device=dev, dtype=torch.int32)
    ck = _gmoe_fs_token_kernel[(bf * nb, g)](
        x, rmax, rse, active, tb, top1, global_idx, compact_idx, gate, miss, tf, g, n, frame_m, k, nb,
        x.stride(0), x.stride(1), x.stride(2), HAS_TOK_BIAS=bool(has_tok_bias), NORM_TOPK=bool(norm_topk),
        BT=bt2, M_PAD=m_pad, num_warps=nw2)
    _record_compiled(("gmoe_fs_token", dev.index, x.dtype, bool(has_tok_bias), bool(norm_topk), m_pad, bt2, nw2), ck)
    # Integer scatter-add counts (order-independent -> deterministic); tiny vs. the routing kernels.
    tfl = global_idx.reshape(-1).long()
    tok_counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(0, tfl, torch.ones_like(tfl)).view(g, n)
    ffl = (active.long() + (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)).reshape(-1)
    frame_counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(
        0, ffl, torch.ones_like(ffl)).view(g, n)
    miss_count = miss.sum(dtype=torch.int64)
    return global_idx, compact_idx, active, gate, lse, pbar, tok_counts, frame_counts, miss_count


@_gmoe_fs_route_fwd_op.register_fake
def _(logits_4d, tok_bias, has_tok_bias, frame_bias, has_frame_bias, frame_m, k, norm_topk):
    bf, tf, g, n = _validate_gmoe_fs_args(logits_4d, tok_bias, has_tok_bias, frame_bias, has_frame_bias, frame_m, k)
    dev = logits_4d.device
    wdt = _wdt(logits_4d)
    s = bf * tf * g
    i32, i64 = torch.int32, torch.int64
    return (torch.empty((s, k), device=dev, dtype=i32), torch.empty((s, k), device=dev, dtype=i32),
            torch.empty((bf, g, frame_m), device=dev, dtype=i32), torch.empty((s, k), device=dev, dtype=wdt),
            torch.empty((s,), device=dev, dtype=wdt), torch.empty((bf, g, n), device=dev, dtype=wdt),
            torch.empty((g, n), device=dev, dtype=i64), torch.empty((g, n), device=dev, dtype=i64),
            torch.empty((), device=dev, dtype=i64))


def _gmoe_fs_setup_ctx(ctx, inputs, output):
    logits_4d, _tb, _htb, _fb, _hfb, _fm, _k, norm_topk = inputs
    global_idx, _ci, _act, gate, lse, _pbar, _tc, _fc, _miss = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(logits_4d, lse, global_idx, gate)
    ctx.norm_topk = bool(norm_topk)


def _gmoe_fs_autograd_bwd(ctx, _dg, _dc, _da, dgate, dlse, dpbar, _dtc, _dfc, _dm):
    logits_4d, lse, global_idx, gate = ctx.saved_tensors
    if dgate is None and dlse is None and dpbar is None:
        return (None,) * 8
    has_dp = dpbar is not None and dpbar.numel() > 0
    bf, tf, g, n = logits_4d.shape
    if dgate is not None or has_dp:
        dg = dgate if dgate is not None else torch.zeros_like(gate)
        dp = dpbar if has_dp else logits_4d.new_empty((0,))
        dx = _fused_softmax_topk_bwd_op(dg, dp, has_dp, logits_4d.reshape(bf * tf, g, n), lse, global_idx, gate,
                                        ctx.norm_topk, int(tf)).reshape(bf, tf, g, n)
    else:
        dx = torch.zeros(logits_4d.shape, device=logits_4d.device, dtype=_wdt(logits_4d))
    if dlse is not None and logits_4d.numel() > 0:
        p = torch.softmax(logits_4d.to(dtype=dx.dtype), dim=-1)
        dx = dx + dlse.to(dtype=dx.dtype).reshape(bf, tf, g, 1) * p
    return (dx.to(dtype=logits_4d.dtype),) + (None,) * 7


_gmoe_fs_route_fwd_op.register_autograd(_gmoe_fs_autograd_bwd, setup_context=_gmoe_fs_setup_ctx)


# Router math stays FP32 under autocast (FP64 preserved).
_ROUTER_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _f32(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _ac_fwd(logits_3d, bias, has_bias, k, norm_topk, with_stats):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_softmax_topk_fwd_op(_f32(logits_3d), _f32(bias), has_bias, k, norm_topk, with_stats)


def _ac_bwd(dgate, d_pmean, has_dpmean, logits_3d, lse, flat_idx, gate, norm_topk, rows_per_frame):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_softmax_topk_bwd_op(_f32(dgate), _f32(d_pmean), has_dpmean, _f32(logits_3d), _f32(lse),
                                          flat_idx, _f32(gate), norm_topk, rows_per_frame)


def _ac_fwd_sig(logits_3d, bias, has_bias, k, norm_topk, with_stats, compute_lse):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_sigmoid_topk_fwd_op(
            _f32(logits_3d), _f32(bias), has_bias, k, norm_topk, with_stats, compute_lse
        )


def _ac_bwd_sig(dgate, d_pmean, has_dpmean, logits_3d, flat_idx, gate, norm_topk, rows_per_frame):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_sigmoid_topk_bwd_op(
            _f32(dgate), _f32(d_pmean), has_dpmean, _f32(logits_3d), flat_idx, _f32(gate), norm_topk, rows_per_frame
        )


def _ac_fs(logits_4d, tok_bias, has_tok_bias, frame_bias, has_frame_bias, frame_m, k, norm_topk):
    with torch.amp.autocast("cuda", enabled=False):
        return _gmoe_fs_route_fwd_op(_f32(logits_4d), _f32(tok_bias), has_tok_bias, _f32(frame_bias),
                                     has_frame_bias, frame_m, k, norm_topk)


def _ac_sel(scores_3d, bias, has_bias, k, softmax, flat_ids):
    with torch.amp.autocast("cuda", enabled=False):
        return _select_topk_op(scores_3d, bias, has_bias, k, softmax, flat_ids)


def _ac_sort(flat_idx, num_experts, k):
    with torch.amp.autocast("cuda", enabled=False):
        return _counting_sort_route_meta_op(flat_idx, num_experts, k)


_ROUTER_AUTOCAST_LIB.impl("gmoe_counting_sort_route_meta", _ac_sort, "AutocastCUDA")
_ROUTER_AUTOCAST_LIB.impl("gmoe_fused_softmax_topk_fwd", _ac_fwd, "AutocastCUDA")
_ROUTER_AUTOCAST_LIB.impl("gmoe_fused_softmax_topk_bwd", _ac_bwd, "AutocastCUDA")
_ROUTER_AUTOCAST_LIB.impl("gmoe_fused_sigmoid_topk_fwd", _ac_fwd_sig, "AutocastCUDA")
_ROUTER_AUTOCAST_LIB.impl("gmoe_fused_sigmoid_topk_bwd", _ac_bwd_sig, "AutocastCUDA")
_ROUTER_AUTOCAST_LIB.impl("gmoe_fs_route_fwd", _ac_fs, "AutocastCUDA")
_ROUTER_AUTOCAST_LIB.impl("gmoe_select_topk", _ac_sel, "AutocastCUDA")


@torch.library.custom_op(f"{NS}::gmoe_router_gemm_fwd", mutates_args=())
def _router_gemm_fwd_op(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    t, g, d = z.shape
    n = w.shape[1]
    if t == 0 or g == 0 or n == 0:
        return torch.empty((t, g, n), device=z.device, dtype=torch.float32 if z.dtype != torch.float64 else torch.float64)
    if _use_triton_cuda(z) and z.dtype == torch.bfloat16 and w.dtype == torch.float32 and d >= 16 and n >= 16:
        zc = z.contiguous()
        wc = w.contiguous()
        out = torch.empty((t, g, n), device=z.device, dtype=torch.float32)
        bt, bn, bk = 64, min(64, max(16, _next_pow2(n))), 64
        ck = _router_gemm_fwd_kernel[(_cdiv(t, bt), g, _cdiv(n, bn))](
            zc, wc, out, t, g, n, d,
            zc.stride(0), zc.stride(1), wc.stride(0), wc.stride(1), out.stride(0), out.stride(1),
            BT=bt, BN=bn, BK=bk, num_warps=4, num_stages=2,
        )
        _record_compiled(("router_gemm_fwd", d, bn), ck)
        return out
    wdt = _wdt(z)
    return torch.einsum("tgd,gnd->tgn", z.to(wdt), w.to(wdt)).contiguous()


@_router_gemm_fwd_op.register_fake
def _(z, w):
    t, g, _d = z.shape
    n = w.shape[1]
    return torch.empty((t, g, n), device=z.device, dtype=_wdt(z))


@torch.library.custom_op(f"{NS}::gmoe_router_gemm_bwd", mutates_args=())
def _router_gemm_bwd_op(
    dl: torch.Tensor, z: torch.Tensor, w: torch.Tensor, need_dz: bool, need_dw: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    t, g, d = z.shape
    n = w.shape[1]
    if t == 0 or g == 0 or n == 0:
        dz = torch.zeros_like(z) if need_dz else z.new_empty((0,))
        dw = torch.zeros_like(w) if need_dw else w.new_empty((0,))
        return dz, dw
    if _use_triton_cuda(z) and z.dtype == torch.bfloat16 and w.dtype == torch.float32 and d >= 16 and n >= 16:
        dlc = dl.float().contiguous()
        zc = z.contiguous()
        wc = w.contiguous()
        if need_dz:
            dz = torch.empty_like(zc)
            bt, bd, bn = 64, min(64, max(16, _next_pow2(d))), min(64, max(16, _next_pow2(n)))
            ck_z = _router_gemm_dz_kernel[(_cdiv(t, bt), g, _cdiv(d, bd))](
                dlc, wc, dz, t, g, n, d,
                dlc.stride(0), dlc.stride(1), wc.stride(0), wc.stride(1), dz.stride(0), dz.stride(1),
                BT=bt, BD=bd, BN=bn, num_warps=4, num_stages=2,
            )
            _record_compiled(("router_gemm_dz", d, bn), ck_z)
        else:
            dz = z.new_empty((0,))
        if need_dw:
            c = min(32, max(1, _cdiv(t, 256)))
            chunk_t = _cdiv(t, c)
            bn = min(64, max(16, _next_pow2(n)))
            bd = min(64, max(16, _next_pow2(d)))
            part = torch.empty((c, g, n, d), device=z.device, dtype=torch.float32)
            ck_w = _router_gemm_dw_splitk_kernel[(c, g, _cdiv(n, bn) * _cdiv(d, bd))](
                dlc, zc, part, t, g, n, d,
                dlc.stride(0), dlc.stride(1), zc.stride(0), zc.stride(1), chunk_t,
                BT=64, BN=bn, BD=bd, num_warps=4, num_stages=2,
            )
            _record_compiled(("router_gemm_dw", d, bn), ck_w)
            dw = part.sum(dim=0)
        else:
            dw = w.new_empty((0,))
        return dz, dw
    wdt = _wdt(z)
    dlf = dl.to(wdt)
    zf = z.to(wdt)
    wf = w.to(wdt)
    dz = torch.einsum("tgn,gnd->tgd", dlf, wf).to(z.dtype).contiguous() if need_dz else z.new_empty((0,))
    dw = torch.einsum("tgn,tgd->gnd", dlf, zf).to(w.dtype).contiguous() if need_dw else w.new_empty((0,))
    return dz, dw


@_router_gemm_bwd_op.register_fake
def _(dl, z, w, need_dz, need_dw):
    return (
        z.new_empty(z.shape) if need_dz else z.new_empty((0,)),
        w.new_empty(w.shape) if need_dw else w.new_empty((0,)),
    )


def _router_gemm_setup_ctx(ctx, inputs, output):
    z, w = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(z, w)


def _router_gemm_autograd_bwd(ctx, dl):
    z, w = ctx.saved_tensors
    if dl is None:
        return None, None
    need_dz = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[1])
    if not (need_dz or need_dw):
        return None, None
    dz, dw = _router_gemm_bwd_op(dl, z, w, need_dz, need_dw)
    return (dz if need_dz else None), (dw if need_dw else None)


_router_gemm_fwd_op.register_autograd(_router_gemm_autograd_bwd, setup_context=_router_gemm_setup_ctx)


def _ac_router_gemm_fwd(z, w):
    with torch.amp.autocast("cuda", enabled=False):
        return _router_gemm_fwd_op(z, _f32(w))


def _ac_router_gemm_bwd(dl, z, w, need_dz, need_dw):
    with torch.amp.autocast("cuda", enabled=False):
        return _router_gemm_bwd_op(_f32(dl), z, _f32(w), need_dz, need_dw)


_ROUTER_AUTOCAST_LIB.impl("gmoe_router_gemm_fwd", _ac_router_gemm_fwd, "AutocastCUDA")
_ROUTER_AUTOCAST_LIB.impl("gmoe_router_gemm_bwd", _ac_router_gemm_bwd, "AutocastCUDA")


def fused_router_gemm(z: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """Zero-copy TF32 router GEMM (`[T, G, d_g] bf16 @ [G, N', d_g]^T fp32 -> [T, G, N'] fp32`)."""
    return _router_gemm_fwd_op(z, router_w)


# =============================================================================
# Public API
# =============================================================================


def fused_counting_sort_route_meta(flat_idx: torch.Tensor, num_experts: int):
    """Stable device-only counting sort of ``[S, K]`` expert ids.

    Returns ``(perm int64, sorted_tok int32, sorted_slot int32, inv int32, offs int32 inclusive, counts int32)``
    with ``perm == argsort(flat, stable=True)`` and ``inv[perm] == arange``.
    """
    if flat_idx.ndim != 2:
        raise ValueError(f"fused_counting_sort_route_meta expects [S, K], got {tuple(flat_idx.shape)}")
    return _counting_sort_route_meta_op(flat_idx, int(num_experts), int(flat_idx.shape[1]))


def select_topk(scores: torch.Tensor, k: int, bias: torch.Tensor | None = None, *, softmax: bool = False,
                flat_ids: bool = True) -> torch.Tensor:
    """Selection-only Top-K (non-differentiable) replacing ``torch.topk(...).indices``.

    ``scores``: ``[S, N]`` or ``[T, G, N]`` probabilities (``softmax=False``) or logits (``softmax=True``,
    then selection is on ``softmax(logits) + bias``).  ``bias``: ``[N]`` / ``[G, N]``.
    Returns int32 ids, lowest-index tie-break: ``[S, k]`` local ids for 2-D input; ``[T*G, k]`` for 3-D
    input (flat ``g*N + i`` ids when ``flat_ids`` else local ids).
    """
    s3 = scores.unsqueeze(1) if scores.ndim == 2 else scores
    if s3.ndim != 3:
        raise ValueError(f"select_topk expects [S, N] or [T, G, N], got {tuple(scores.shape)}")
    _t, g, n = s3.shape
    has_bias = bias is not None
    b = bias.detach().reshape(g, n) if has_bias else s3.new_empty((0,))
    return _select_topk_op(s3.detach(), b, has_bias, int(k), bool(softmax), bool(flat_ids))


def _aux(counts, pmean, t, coef, n):
    if coef > 0.0 and t > 0:
        # [P2-2] Normalize expert counts by total routed assignments (`sum_i c_i = k * T`, matching
        # `routing.load_balance_aux_loss`), not `T` (which inflated aux loss by `k = 4x`).
        total = counts.sum(dim=-1, keepdim=True).clamp_min(1).to(pmean.dtype)
        return (coef * float(n)) * ((counts.to(pmean.dtype) / total) * pmean).sum()
    return pmean.new_zeros(())


def fused_topk_route(logits: torch.Tensor, k: int, *, bias: torch.Tensor | None = None, norm_topk: bool = False,
                     aux_coef: float = 0.0, with_stats: bool = True, compute_sort: bool = False,
                     score: str = "softmax", compute_lse: bool = True) -> dict[str, Any]:
    """LatentMoE / fine-grained routing over ``[T, E]`` logits (FP32 softmax/sigmoid + bias Top-K + aux loss).

    ``aux_loss = aux_coef * E * sum_i f_i P_i`` with ``f = counts / counts.sum(-1, keepdim=True).clamp_min(1)``
    (matches ``routing.load_balance_aux_loss``).  ``with_stats=False`` skips ``probs_mean`` / ``counts`` (inference).
    """
    if logits.ndim != 2:
        raise ValueError(f"fused_topk_route expects [T, E], got {tuple(logits.shape)}")
    if score not in ("softmax", "sigmoid"):
        raise ValueError(f"fused_topk_route unsupported score={score!r}; expected 'softmax' or 'sigmoid'")
    t, e = logits.shape
    has_bias = bias is not None
    b = bias.detach().reshape(1, e) if has_bias else logits.new_empty((0,))
    stats = bool(with_stats or aux_coef > 0.0)
    if score == "sigmoid":
        idx, gate, lse, pm, cnt = _fused_sigmoid_topk_fwd_op(
            logits.unsqueeze(1), b, has_bias, int(k), bool(norm_topk), stats, bool(compute_lse)
        )
    else:
        idx, gate, lse, pm, cnt = _fused_softmax_topk_fwd_op(
            logits.unsqueeze(1), b, has_bias, int(k), bool(norm_topk), stats
        )
    out: dict[str, Any] = {"idx": idx, "gate": gate, "lse": lse}
    if stats:
        out.update(probs_mean=pm.squeeze(0), counts=cnt.squeeze(0),
                   aux_loss=_aux(cnt.squeeze(0), pm.squeeze(0), t, float(aux_coef), e))
    if compute_sort:
        perm, st, ss, inv, offs, counts32 = fused_counting_sort_route_meta(idx, e)
        out.update(perm=perm, sorted_tok=st, sorted_slot=ss, inv=inv, offs=offs, sort_counts=counts32)
    return out


def fused_grouped_topk_route(logits: torch.Tensor, k: int, *, bias: torch.Tensor | None = None,
                             norm_topk: bool = False, aux_coef_base: float = 0.0, recalibrate_aux: bool = True,
                             with_stats: bool = True, compute_sort: bool = False,
                             score: str = "softmax", compute_lse: bool = True) -> dict[str, Any]:
    """GMoE routing over ``[T, G, N']`` logits; flat ids ``g*N' + i`` for source row ``t*G + g``.

    Supports both ``score="softmax"`` and DeepSeek-V3 ``score="sigmoid"`` (with optional ``norm_topk=True``
    and skippable ``compute_lse=False`` when ``router_z_loss_coef == 0``).
    ``aux_loss = (gamma/sqrt(G)) * N' * sum_{g,i} f^g_i P^g_i`` (``recalibrate_aux``), as in
    ``moe_layers.GroupedMoE``.
    """
    if logits.ndim != 3:
        raise ValueError(f"fused_grouped_topk_route expects [T, G, N'], got {tuple(logits.shape)}")
    if score not in ("softmax", "sigmoid"):
        raise ValueError(f"fused_grouped_topk_route unsupported score={score!r}; expected 'softmax' or 'sigmoid'")
    t, g, n = logits.shape
    has_bias = bias is not None
    b = bias.detach().reshape(g, n) if has_bias else logits.new_empty((0,))
    coef = (float(aux_coef_base) / math.sqrt(float(max(g, 1)))) if recalibrate_aux else float(aux_coef_base)
    stats = bool(with_stats or coef > 0.0)
    if score == "sigmoid":
        idx, gate, lse, pm, cnt = _fused_sigmoid_topk_fwd_op(
            logits, b, has_bias, int(k), bool(norm_topk), stats, bool(compute_lse)
        )
    else:
        idx, gate, lse, pm, cnt = _fused_softmax_topk_fwd_op(logits, b, has_bias, int(k), bool(norm_topk), stats)
    out: dict[str, Any] = {"flat_idx": idx, "gate": gate, "lse": lse}
    if stats:
        out.update(probs_mean=pm, counts=cnt, aux_loss=_aux(cnt, pm, t, coef, n))
    if compute_sort:
        perm, st, ss, inv, offs, counts32 = fused_counting_sort_route_meta(idx, g * n)
        out.update(perm=perm, sorted_tok=st, sorted_slot=ss, inv=inv, offs=offs, sort_counts=counts32)
    return out


def fused_gmoe_fs_route(logits: torch.Tensor, frame_m: int, k: int, *, tok_bias: torch.Tensor | None = None,
                        frame_bias: torch.Tensor | None = None, norm_topk: bool = False, aux_coef_base: float = 0.0,
                        recalibrate_aux: bool = True, compute_sort: bool = False,
                        sort_compact: bool = True) -> dict[str, Any]:
    """Streaming-legal GMoE-FS frame-subset router over ``[B_f, T_f, G, N']`` logits.

    ``compute_sort`` with ``sort_compact`` and ``B_f == 1`` sorts compact ids over ``G*M`` experts
    (``sort_is_compact=True``), so a grouped GEMM over the gathered active weights touches only ``G*M`` experts.
    When ``B_f > 1`` or ``sort_compact=False``, global ids over ``G*N'`` are sorted (``sort_is_compact=False``).
    ``aux_loss`` uses ``f = tok_counts / tok_counts.sum(-1, keepdim=True).clamp_min(1)`` and ``P = mean_f frame_pbar``.
    """
    if logits.ndim != 4:
        raise ValueError(f"fused_gmoe_fs_route expects [B_f, T_f, G, N'], got {tuple(logits.shape)}")
    bf, tf, g, n = logits.shape
    has_tb, has_fb = tok_bias is not None, frame_bias is not None
    tb = tok_bias.detach().reshape(g, n) if has_tb else logits.new_empty((0,))
    fb = frame_bias.detach().reshape(g, n) if has_fb else logits.new_empty((0,))
    (gidx, cidx, active, gate, lse, pbar, tok_counts, frame_counts, miss) = _gmoe_fs_route_fwd_op(
        logits, tb, has_tb, fb, has_fb, int(frame_m), int(k), bool(norm_topk))
    coef = (float(aux_coef_base) / math.sqrt(float(max(g, 1)))) if recalibrate_aux else float(aux_coef_base)
    p_mean = pbar.mean(dim=0) if bf > 0 else pbar.new_zeros((g, n))
    out: dict[str, Any] = {
        "global_idx": gidx, "compact_idx": cidx, "active_experts": active, "gate": gate, "lse": lse,
        "frame_pbar": pbar, "tok_counts": tok_counts, "frame_counts": frame_counts,
        "aux_loss": _aux(tok_counts, p_mean, bf * tf, coef, n),
        "subset_miss_count": miss,
        "subset_miss_rate": miss.to(torch.float32) / float(max(bf * tf * g, 1)),
    }
    if compute_sort:
        is_compact = bool(sort_compact and bf == 1)
        if is_compact:
            res = fused_counting_sort_route_meta(cidx, g * int(frame_m))
            out["sort_num_experts"] = g * int(frame_m)
        else:
            res = fused_counting_sort_route_meta(gidx, g * n)
            out["sort_num_experts"] = g * n
        out["sort_is_compact"] = is_compact
        perm, st, ss, inv, offs, counts32 = res
        out.update(perm=perm, sorted_tok=st, sorted_slot=ss, inv=inv, offs=offs, sort_counts=counts32)
    return out


def gather_active_expert_weights(w: torch.Tensor, active_experts: torch.Tensor, n_per_group: int) -> torch.Tensor:
    """``w [G*N', ...]`` -> ``[G*M, ...]`` rows for frame 0's ``active_experts [1, G, M]`` (compact order)."""
    if active_experts.ndim != 3 or active_experts.shape[0] != 1:
        raise ValueError(f"gather_active_expert_weights expects active_experts [1, G, M], got {tuple(active_experts.shape)}")
    g, m = active_experts.shape[1], active_experts.shape[2]
    flat = (active_experts[0].long() + (torch.arange(g, device=w.device) * n_per_group).view(g, 1)).reshape(g * m)
    return w.index_select(0, flat)


__all__ = [
    "NS",
    "clear_fused_router_caches",
    "fused_counting_sort_route_meta",
    "fused_gmoe_fs_route",
    "fused_grouped_topk_route",
    "fused_router_gemm",
    "fused_topk_route",
    "gather_active_expert_weights",
    "get_fused_router_compiled_kernels",
    "select_topk",
]
