"""G14-B GO #2 v2: gather-fused, bit-exact Gluon GMoE weight-gradient (K-grouped wgrad) for sm_100 / sm_103.

Replaces, bit-identically, this part of the production backward fast path (`g8_gmoe_gather_opt._bwd_v2_impl`):

    dog, xs = _g4._gather2(dout, x, src)
    _g4._zero_gate_rows_(dog, gate_r); _g4._zero_gate_rows_(xs, gate_r)
    dw2 = _wgrad(dog, aw, offs, e, fp32=True)        # [E, Dout, F]  FP32  (= _g4_wgrad_fp32_kernel)
    dw1 = _wgrad(dh, xs, offs, e, fp32=True)         # [E, 2F, D]    FP32

with one warp-specialized tcgen05 kernel per weight that gathers the dout / x rows in-kernel, so the [R, 512] dOg / xs
intermediates (and the gather2 + 2x zero_gate_rows passes) disappear.

Bit-exactness vs `_g4_wgrad_fp32_kernel` (TTGIR / PTX of the reference were read; same recipe here):
  * every output element is accumulated exactly like the reference's 128 x 128 tile: K = the expert's rows in chunks of
    BK = 64 starting at offs[e-1], in order; each chunk is one 128x128x64 tcgen05 MMA per 128 x 128 output block
    (4 x `tcgen05.mma.cta_group::1.kind::f16` M=128 N=128 K=16, A = rows^T MN-major, B = rows N-major, FP32
    accumulator in TMEM) -- identical instruction descriptors (idesc 136414352, checked by the test). Larger tiles only
    issue several of these MMAs per chunk into separate TMEM accumulators; no element's instruction sequence changes;
  * the reference zero-initialises the TMEM accumulator, runs its first full chunk with useD=false, every later full
    chunk with useD=true, and ALWAYS finishes with one masked tail chunk (rows >= offs[e] -> 0 in both operands, an
    all-zero chunk when the row count is a multiple of 64, the only chunk for empty experts) with useD=true. Here the
    epilogue zeroes the accumulators (tcgen05.st 0) before the MMA warp uses them, the MMA warp uses
    `use_acc = (chunk > 0) | (nfull == 0)` and always issues the tail chunk -> the same useD sequence and the same
    signed-zero behaviour (empty experts are exact +0);
  * gathered operand (dout for dW2, x for dW1): row r of a chunk reads src[r] with cp.async zero-fill when
    gate_r[r] == 0 (== `_zero_gate_rows_`, NaN/Inf-safe) or r >= offs[e] (== the reference's masked tail load);
  * direct operand (aw for dW2, dh for dW1): full chunks by TMA box loads, the tail chunk by a TMA row gather whose
    rows >= offs[e] point at the out-of-bounds row R (TMA zero fill == the reference's masked tail load), so sentinel
    rows (>= offs[-1], garbage in production) never enter any product;
  * FP32 result stored once per output block (no atomics, no split-K, no cross-CTA reduction): deterministic.

Tiles (one per CTA, 1 CTA/SM): experts are sorted by row count (descending, stable; device-side `torch.sort`, no host
sync). The KS (=4) largest experts get S tiles = 1 gathered x 1 direct 128-col block (1 MMA per chunk, so the skew
critical path stays one 128x128 tile); all other experts get L tiles = 1 gathered block x NM (=3) consecutive direct
blocks (dW1: 384x128 of [2F, D], dW2: 128x384 of [Dout, F]) whose NM MMAs share the gathered chunk. The kernel is
SMEM-bandwidth bound (operand writes + tcgen05 operand reads, ~190 B/ns/SM measured): an S chunk moves 64 KB, an L chunk
160 KB for 3x the FLOPs (-17% bytes per FLOP, 1/3 of the gather work, 1/3 of the per-tile prologue / epilogue).
Tile ids are expert-major in LPT order, so the hardware block scheduler does greedy LPT list scheduling and all tiles of
one expert run concurrently (its rows stay L2-resident); the largest single tile bounds ANY schedule because K cannot
be split without changing the FP32 summation order. (Measured alternatives: static persistent round-robin loses 1.5x
under skewed routing; CLC-driven persistence puts a shared-memory-derived loop around the epilogue partition's
barriers; a 2-tile-per-CTA stream was 2-3% slower; TMA tile::gather4 for the gathered chunk was 2.6x slower.)

Warp roles (209,280 B SMEM: a ring of NSUB = 12 [64 x 128] bf16 sub-tiles = 6 S stages or 3 L stages; NM x 128 TMEM
columns):
  * default (4 warps): zero the TMEM accumulators, then TMEM -> registers -> coalesced FP32 stores (S tiles mask off
    blocks 1..NM-1; no branch on a loaded value in this multi-warp partition);
  * direct loader (1 warp): per chunk 1 (S) or NM (L) TMA box loads / tail row gathers of the direct operand;
  * MMA (1 warp): per chunk 1 or NM tcgen05 MMAs; the last one commits the ring stage back; final commit -> epilogue;
  * gather (NGW = 4 warps): (src, gate) words of chunk c + LA are cp.async-prefetched into a private SMEM ring, then
    each warp cp.async-gathers its [32 rows x 64 cols] quarter of the chunk (16 B per lane, zero-fill masks) and
    arrives on the stage's mbarrier (cp.async.mbarrier.arrive.noinc); the MMA warp issues `fence.proxy.async` after
    the stage barrier completes, before the tcgen05 MMA reads the cp.async-written (generic proxy) data.
ptx_barrier_scan: every finding skips only `barrier.sync 1` (the warp_specialize dispatch / partition exit): the
dispatch switch plus the 1-warp direct-loader / MMA K loops (S and L specializations), whose offs-derived trip counts
are thread-invariant (proved in the test with the G9-A `_thread_variant_regs` analysis).

Public API:
    g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e) -> dW2 [E, Dout, F] FP32
    g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e)    -> dW1 [E, 2F, D]  FP32
    supported_dw2(dout, src, gate_r, aw, offs, e) / supported_dw1(dh, x, src, gate_r, offs, e)
    Unsupported inputs fall back to the reference path (gather + zero_gate_rows + `_wgrad`).
"""
from __future__ import annotations

from typing import Any

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    fence_async_shared,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tma,
)
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

__all__ = ["DEFAULT_CFG", "G14W_STATS", "g14_wgrad_dw1_gather", "g14_wgrad_dw2_gather", "get_g14w_compiled_kernels",
           "smem_bytes", "supported_dw1", "supported_dw2"]


# =============================================================================
# Device code
# =============================================================================

@gluon.jit
def _cta_tile(order_ptr, offs_ptr, E, Rd, ND: gl.constexpr, NM: gl.constexpr, KS: gl.constexpr, TPE_S: gl.constexpr,
              BK: gl.constexpr):
    """The CTA's tile. Tile ids (= program id) are expert-major over `order` (experts by row count, descending):
    the first KS experts get S tiles (1 gathered x 1 direct 128-col block, TPE_S per expert), the rest get L tiles
    (1 gathered block x NM consecutive direct blocks sharing the gathered chunk, TPE_S // NM per expert).
    Returns (expert, e_ok, first row, row end, gathered col0, direct col0, #full chunks, is_L), clamped to [0, Rd]."""
    TPE_L: gl.constexpr = TPE_S // NM
    t = gl.program_id(0)
    is_l = t >= KS * TPE_S
    tl_ = t - KS * TPE_S
    rank = gl.where(is_l, KS + tl_ // TPE_L, t // TPE_S)
    rem = gl.where(is_l, tl_ % TPE_L, t % TPE_S)
    ndb = gl.where(is_l, ND // NM, ND)               # direct column groups per gathered block
    gb = rem // ndb
    db = (rem - gb * ndb) * gl.where(is_l, NM, 1)
    e_raw = gl.load(order_ptr + rank)
    e_ok = (e_raw >= 0) & (e_raw < E)
    e = gl.where(e_ok, e_raw, 0)
    r_beg = gl.load(offs_ptr + gl.maximum(e - 1, 0))
    r_beg = gl.where(e_ok, gl.minimum(gl.maximum(gl.where(e > 0, r_beg, 0), 0), Rd), 0)
    r_end = gl.where(e_ok, gl.minimum(gl.maximum(gl.load(offs_ptr + e), r_beg), Rd), 0)
    return e, e_ok, r_beg, r_end, gb * 128, db * 128, (r_end - r_beg) // BK, is_l


@gluon.jit
def _gather_loop(g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src, idx_gate, idx_bar, ready, empty,
                 r_beg, r_end, gcol0, nfull, WID: gl.constexpr, NGW: gl.constexpr, W: gl.constexpr,
                 BK: gl.constexpr, NSUB: gl.constexpr, IDXST: gl.constexpr, LA: gl.constexpr):
    """Gathered operand: warp WID copies rows [rw*RW, +RW) x cols [cw*CW, +CW) of every [BK, 128] chunk tile with
    cp.async (16 B per lane), zero-filling rows whose gate_r == 0, whose src is outside [0, Sg), or that lie at/after
    the expert's row end. W = ring sub-tiles per stage (2 for S tiles, 1 + NM for L tiles)."""
    STG: gl.constexpr = NSUB // W
    NCW: gl.constexpr = 2 if NGW >= 2 else 1
    CW: gl.constexpr = 128 // NCW                     # 64 cols = one 128 B swizzle-atom row per warp
    RW: gl.constexpr = BK // (NGW // NCW)
    cw: gl.constexpr = WID % NCW
    rw: gl.constexpr = WID // NCW
    TC: gl.constexpr = CW // 8
    ld_lay: gl.constexpr = gl.BlockedLayout([1, 8], [32 // TC, TC], [1, 1], [1, 0])
    row_lay: gl.constexpr = gl.SliceLayout(1, ld_lay)
    cp_lay: gl.constexpr = gl.BlockedLayout([RW // 32], [32], [1], [0])
    ar = rw * RW + gl.arange(0, RW, layout=row_lay)
    arc = rw * RW + gl.arange(0, RW, layout=cp_lay)
    cols = gl.arange(0, CW, layout=gl.SliceLayout(0, ld_lay))
    colp = g_ptr + (gcol0 + cw * CW + cols)[None, :]
    nch = nfull + 1
    # (src, gate) words of chunk c -> idx ring slot c % IDXST, LA chunks ahead of the gathers
    for c in gl.static_range(LA):
        rows = r_beg + c * BK + arc
        m = (rows < r_end) & (c < nch)
        async_copy.async_load(idx_src.index(c), src_ptr + rows.to(gl.int64), mask=m)
        async_copy.async_load(idx_gate.index(c), gate_ptr + rows.to(gl.int64), mask=m)
        async_copy.mbarrier_arrive(idx_bar.index(c), increment_count=False)
    for c in range(nch):
        cn = c + LA
        bn = cn % IDXST
        rows = r_beg + cn * BK + arc
        m = (rows < r_end) & (cn < nch)
        async_copy.async_load(idx_src.index(bn), src_ptr + rows.to(gl.int64), mask=m)
        async_copy.async_load(idx_gate.index(bn), gate_ptr + rows.to(gl.int64), mask=m)
        async_copy.mbarrier_arrive(idx_bar.index(bn), increment_count=False)
        b = c % IDXST
        mbarrier.wait(idx_bar.index(b), (c // IDXST) & 1)
        sv = idx_src.index(b).load(row_lay)
        gv = idx_gate.index(b).load(row_lay)
        in_g = (sv >= 0) & (sv < Sg)
        keep = ((r_beg + c * BK + ar) < r_end) & (gv != 0.0) & in_g   # NaN gate keeps valid row; OOB src zero-filled
        sv_safe = gl.where(in_g, sv, 0)
        ptrs = colp + (sv_safe.to(gl.int64) * g_stride)[:, None]
        s = c % STG
        mbarrier.wait(empty.index(s), ((c // STG) & 1) ^ 1)
        dst = ring.index(s * W)
        if NCW > 1:
            dst = dst.slice(cw * CW, CW, dim=1)
        if RW < BK:
            dst = dst.slice(rw * RW, RW, dim=0)
        async_copy.async_load(dst, ptrs, mask=keep[:, None])        # masked lanes: src-size 0 -> zero fill
        async_copy.mbarrier_arrive(ready.index(s), increment_count=False)
    # drain the look-ahead index prefetches before the barriers are invalidated
    for c in gl.static_range(LA):
        cc = nch + c
        mbarrier.wait(idx_bar.index(cc % IDXST), (cc // IDXST) & 1)


@gluon.jit
def _gather_warp(g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src, idx_gate, idx_bar_all, ready, empty,
                 order_ptr, offs_ptr, E, Rd, WID: gl.constexpr, NGW: gl.constexpr, ND: gl.constexpr, NM: gl.constexpr,
                 KS: gl.constexpr, TPE_S: gl.constexpr, BK: gl.constexpr, NSUB: gl.constexpr, IDXST: gl.constexpr,
                 LA: gl.constexpr):
    idx_bar = idx_bar_all.slice(WID * IDXST, IDXST)
    e, _e_ok, r_beg, r_end, gcol0, dcol0, nfull, is_l = _cta_tile(order_ptr, offs_ptr, E, Rd, ND, NM, KS, TPE_S, BK)
    if is_l:
        _gather_loop(g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src, idx_gate, idx_bar, ready, empty, r_beg,
                     r_end, gcol0, nfull, WID, NGW, 1 + NM, BK, NSUB, IDXST, LA)
    else:
        _gather_loop(g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src, idx_gate, idx_bar, ready, empty, r_beg,
                     r_end, gcol0, nfull, WID, NGW, 2, BK, NSUB, IDXST, LA)


@gluon.jit
def _direct_loop(d_desc, dg_desc, ring, ready, empty, r_beg, r_end, dcol0, nfull, Rd, NB: gl.constexpr,
                 BK: gl.constexpr, NSUB: gl.constexpr):
    """Direct operand (rows r), NB consecutive 128-col blocks per chunk (sub-tiles 1..NB of a stage): full chunks by
    TMA box loads, the tail chunk by TMA row gathers with rows >= r_end redirected to the OOB row Rd (zero fill == the
    reference's masked tail load)."""
    W: gl.constexpr = 1 + NB
    STG: gl.constexpr = NSUB // W
    off_lay: gl.constexpr = gl.SliceLayout(1, gl.BlockedLayout([BK, 1], [1, 32], [1, 1], [0, 1]))
    ar = gl.arange(0, BK, layout=off_lay)
    for c in range(nfull):
        s = c % STG
        mbarrier.wait(empty.index(s), ((c // STG) & 1) ^ 1)
        mbarrier.expect(ready.index(s), NB * (BK * 128 * 2))
        for j in gl.static_range(NB):
            tma.async_load(d_desc, [r_beg + c * BK, dcol0 + j * 128], ready.index(s), ring.index(s * W + 1 + j))
    s = nfull % STG
    rows = r_beg + nfull * BK + ar
    di = gl.where(rows < r_end, rows, Rd)
    mbarrier.wait(empty.index(s), ((nfull // STG) & 1) ^ 1)
    mbarrier.expect(ready.index(s), NB * (BK * 128 * 2))
    for j in gl.static_range(NB):
        tma.async_gather(dg_desc, di, dcol0 + j * 128, ready.index(s), ring.index(s * W + 1 + j))


@gluon.jit
def _direct_loader(d_desc, dg_desc, ring, ready, empty, order_ptr, offs_ptr, E, Rd, ND: gl.constexpr,
                   NM: gl.constexpr, KS: gl.constexpr, TPE_S: gl.constexpr, BK: gl.constexpr, NSUB: gl.constexpr):
    e, _e_ok, r_beg, r_end, gcol0, dcol0, nfull, is_l = _cta_tile(order_ptr, offs_ptr, E, Rd, ND, NM, KS, TPE_S, BK)
    if is_l:
        _direct_loop(d_desc, dg_desc, ring, ready, empty, r_beg, r_end, dcol0, nfull, Rd, NM, BK, NSUB)
    else:
        _direct_loop(d_desc, dg_desc, ring, ready, empty, r_beg, r_end, dcol0, nfull, Rd, 1, BK, NSUB)


@gluon.jit
def _mma_loop(ring, acc, ready, empty, nfull, GATHER_A: gl.constexpr, NB: gl.constexpr, NSUB: gl.constexpr):
    W: gl.constexpr = 1 + NB
    STG: gl.constexpr = NSUB // W
    for c in range(nfull + 1):
        s = c % STG
        mbarrier.wait(ready.index(s), (c // STG) & 1)
        fence_async_shared()  # cp.async (generic proxy) writes of the gathered operand -> tcgen05 (async proxy) reads
        g = ring.index(s * W)
        ua = (c > 0) | (nfull == 0)  # reference useD: first full chunk false; later full chunks and the tail true
        for j in gl.static_range(NB):
            d = ring.index(s * W + 1 + j)
            if GATHER_A:
                a_op = g
                b_op = d
            else:
                a_op = d
                b_op = g
            if j == NB - 1:  # the commit after the last MMA of the chunk covers all NB MMAs -> slot free
                tcgen05_mma(a_op.permute((1, 0)), b_op, acc.index(j), use_acc=ua, mbarriers=[empty.index(s)])
            else:
                tcgen05_mma(a_op.permute((1, 0)), b_op, acc.index(j), use_acc=ua)


@gluon.jit
def _mma_warp(ring, acc, ready, empty, acc_full, acc_zero, order_ptr, offs_ptr, E, Rd, GATHER_A: gl.constexpr,
              ND: gl.constexpr, NM: gl.constexpr, KS: gl.constexpr, TPE_S: gl.constexpr, BK: gl.constexpr,
              NSUB: gl.constexpr):
    e, _e_ok, r_beg, r_end, gcol0, dcol0, nfull, is_l = _cta_tile(order_ptr, offs_ptr, E, Rd, ND, NM, KS, TPE_S, BK)
    mbarrier.wait(acc_zero, 0)  # TMEM accumulators zeroed by the epilogue warps (reference: tmem_store 0)
    if is_l:
        _mma_loop(ring, acc, ready, empty, nfull, GATHER_A, NM, NSUB)
    else:
        _mma_loop(ring, acc, ready, empty, nfull, GATHER_A, 1, NSUB)
    tcgen05_commit(acc_full)


@gluon.jit
def _epilogue(acc, acc_full, acc_zero, out_ptr, order_ptr, offs_ptr, E, M, N, Rd, GATHER_A: gl.constexpr,
              ND: gl.constexpr, NM: gl.constexpr, KS: gl.constexpr, TPE_S: gl.constexpr, BK: gl.constexpr,
              EPN: gl.constexpr, ST_LAY: gl.constexpr):
    lay: gl.constexpr = acc.index(0).slice(0, EPN).get_reg_layout()   # tcgen05.ld 32x32b: thread == TMEM lane
    zero = gl.zeros([128, EPN], gl.float32, lay)
    for j in gl.static_range(NM):
        for q in gl.static_range(128 // EPN):
            acc.index(j).slice(q * EPN, EPN).store(zero)
    mbarrier.arrive(acc_zero)
    e, e_ok, r_beg, r_end, gcol0, dcol0, nfull, is_l = _cta_tile(order_ptr, offs_ptr, E, Rd, ND, NM, KS, TPE_S, BK)
    nm = gl.where(is_l, NM, 1)
    ar_r = gl.arange(0, 128, layout=gl.SliceLayout(1, ST_LAY))
    ar_c = gl.arange(0, EPN, layout=gl.SliceLayout(0, ST_LAY))
    ebase = out_ptr + e.to(gl.int64) * M * N
    mbarrier.wait(acc_full, 0)
    for j in gl.static_range(NM):
        if GATHER_A:
            m0 = gcol0
            n0 = dcol0 + j * 128
        else:
            m0 = dcol0 + j * 128
            n0 = gcol0
        base = ebase + (m0 + ar_r).to(gl.int64)[:, None] * N + (n0 + ar_c)[None, :]
        msk = (gl.full([128, EPN], j, gl.int32, ST_LAY) < nm) & e_ok  # S tiles store block 0; bad order masked off
        for q in gl.static_range(128 // EPN):
            v = acc.index(j).slice(q * EPN, EPN).load(lay)
            gl.store(base + q * EPN, gl.convert_layout(v, ST_LAY), mask=msk)


@gluon.jit
def _g14_wgrad_kernel(d_desc, dg_desc, g_ptr, g_stride, Sg, src_ptr, gate_ptr, order_ptr, offs_ptr, out_ptr, E, M, N, Rd,
                      GATHER_A: gl.constexpr, ND: gl.constexpr, NM: gl.constexpr, KS: gl.constexpr,
                      TPE_S: gl.constexpr, BK: gl.constexpr, NSUB: gl.constexpr, IDXST: gl.constexpr,
                      LA: gl.constexpr, EPN: gl.constexpr, NGW: gl.constexpr, GW_REGS: gl.constexpr,
                      DL_REGS: gl.constexpr, MMA_REGS: gl.constexpr, ST_LAY: gl.constexpr):
    ring = gl.allocate_shared_memory(gl.bfloat16, [NSUB, BK, 128], d_desc.layout)   # [BK, 128] operand sub-tiles
    idx_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    RW: gl.constexpr = BK // (NGW // (2 if NGW >= 2 else 1))
    idx_src0 = gl.allocate_shared_memory(gl.int32, [IDXST, RW], idx_l)
    idx_gate0 = gl.allocate_shared_memory(gl.float32, [IDXST, RW], idx_l)
    idx_src1 = gl.allocate_shared_memory(gl.int32, [IDXST, RW], idx_l)
    idx_gate1 = gl.allocate_shared_memory(gl.float32, [IDXST, RW], idx_l)
    idx_src2 = gl.allocate_shared_memory(gl.int32, [IDXST, RW], idx_l)
    idx_gate2 = gl.allocate_shared_memory(gl.float32, [IDXST, RW], idx_l)
    idx_src3 = gl.allocate_shared_memory(gl.int32, [IDXST, RW], idx_l)
    idx_gate3 = gl.allocate_shared_memory(gl.float32, [IDXST, RW], idx_l)
    idx_bar = gl.allocate_shared_memory(gl.int64, [4 * IDXST, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(4 * IDXST):
        mbarrier.init(idx_bar.index(i), count=32)   # one cp.async arrive per gather lane
    NST: gl.constexpr = NSUB // 2                    # max stages (S tiles); L tiles use NSUB // (1 + NM)
    ready = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(NST):
        mbarrier.init(ready.index(s), count=1 + 32 * NGW)   # direct expect-arrive + per-lane cp.async arrives
        mbarrier.init(empty.index(s), count=1)
    acc_full = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(acc_full, count=1)
    acc_zero = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(acc_zero, count=1)
    acc = allocate_tensor_memory(gl.float32, [NM, 128, 128], TensorMemoryLayout([128, 128], col_stride=1))
    if NGW == 4:
        gl.warp_specialize(
            [(_epilogue, (acc, acc_full, acc_zero, out_ptr, order_ptr, offs_ptr, E, M, N, Rd, GATHER_A, ND, NM, KS, TPE_S,
                          BK, EPN, ST_LAY)),
             (_direct_loader, (d_desc, dg_desc, ring, ready, empty, order_ptr, offs_ptr, E, Rd, ND, NM, KS, TPE_S, BK,
                               NSUB)),
             (_mma_warp, (ring, acc, ready, empty, acc_full, acc_zero, order_ptr, offs_ptr, E, Rd, GATHER_A, ND, NM, KS,
                          TPE_S, BK, NSUB)),
             (_gather_warp, (g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src0, idx_gate0, idx_bar, ready, empty,
                             order_ptr, offs_ptr, E, Rd, 0, NGW, ND, NM, KS, TPE_S, BK, NSUB, IDXST, LA)),
             (_gather_warp, (g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src1, idx_gate1, idx_bar, ready, empty,
                             order_ptr, offs_ptr, E, Rd, 1, NGW, ND, NM, KS, TPE_S, BK, NSUB, IDXST, LA)),
             (_gather_warp, (g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src2, idx_gate2, idx_bar, ready, empty,
                             order_ptr, offs_ptr, E, Rd, 2, NGW, ND, NM, KS, TPE_S, BK, NSUB, IDXST, LA)),
             (_gather_warp, (g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src3, idx_gate3, idx_bar, ready, empty,
                             order_ptr, offs_ptr, E, Rd, 3, NGW, ND, NM, KS, TPE_S, BK, NSUB, IDXST, LA))],
            worker_num_warps=[1, 1, 1, 1, 1, 1],
            worker_num_regs=[DL_REGS, MMA_REGS, GW_REGS, GW_REGS, GW_REGS, GW_REGS],
        )
    else:
        gl.warp_specialize(
            [(_epilogue, (acc, acc_full, acc_zero, out_ptr, order_ptr, offs_ptr, E, M, N, Rd, GATHER_A, ND, NM, KS, TPE_S,
                          BK, EPN, ST_LAY)),
             (_direct_loader, (d_desc, dg_desc, ring, ready, empty, order_ptr, offs_ptr, E, Rd, ND, NM, KS, TPE_S, BK,
                               NSUB)),
             (_mma_warp, (ring, acc, ready, empty, acc_full, acc_zero, order_ptr, offs_ptr, E, Rd, GATHER_A, ND, NM, KS,
                          TPE_S, BK, NSUB)),
             (_gather_warp, (g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src0, idx_gate0, idx_bar, ready, empty,
                             order_ptr, offs_ptr, E, Rd, 0, NGW, ND, NM, KS, TPE_S, BK, NSUB, IDXST, LA)),
             (_gather_warp, (g_ptr, g_stride, Sg, src_ptr, gate_ptr, ring, idx_src1, idx_gate1, idx_bar, ready, empty,
                             order_ptr, offs_ptr, E, Rd, 1, NGW, ND, NM, KS, TPE_S, BK, NSUB, IDXST, LA))],
            worker_num_warps=[1, 1, 1, 1],
            worker_num_regs=[DL_REGS, MMA_REGS, GW_REGS, GW_REGS],
        )
    for i in gl.static_range(4 * IDXST):
        mbarrier.invalidate(idx_bar.index(i))
    for s in gl.static_range(NST):
        mbarrier.invalidate(ready.index(s))
        mbarrier.invalidate(empty.index(s))
    mbarrier.invalidate(acc_full)
    mbarrier.invalidate(acc_zero)


# =============================================================================
# Host side
# =============================================================================

# NM=0: auto (largest of 4 / 3 / 2 / 1 dividing the direct operand's 128-col block count); KS: experts (largest first)
# that keep 1-MMA S tiles so the skew critical path stays one 128x128 tile.
DEFAULT_CFG = dict(BK=64, NSUB=12, IDXST=8, LA=6, EPN=32, EPI_WARPS=4, NGW=4, NM=0, KS=4,
                   GW_REGS=152, DL_REGS=96, MMA_REGS=64)
SMEM_LIMIT = 227 * 1024   # sm_100 / sm_103 max dynamic SMEM per CTA (1 CTA/SM tcgen05 kernel, rule #2392)
G14W_STATS: dict[str, int] = {}
_COMPILED: dict[Any, Any] = {}


def get_g14w_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _COMPILED and not torch.cuda.is_current_stream_capturing():
        _COMPILED[key] = ck


def _stat(name: str) -> None:
    G14W_STATS[name] = G14W_STATS.get(name, 0) + 1


def smem_bytes(cfg: dict | None = None) -> int:
    """Static SMEM estimate: operand ring + idx rings + barriers + epilogue layout-conversion scratch."""
    c = dict(DEFAULT_CFG, **(cfg or {}))
    ring = c["NSUB"] * c["BK"] * 128 * 2
    rw = c["BK"] // (c["NGW"] // (2 if c["NGW"] >= 2 else 1))
    idx = 4 * 2 * c["IDXST"] * rw * 4
    return ring + idx + 1024 + 128 * c["EPN"] * 4


def _pick_nm(n_direct_blocks: int, nm: int) -> int:
    if nm:
        return nm
    return next(k for k in (4, 3, 2, 1) if n_direct_blocks % k == 0)


def _store_layout(epn: int, nw: int):
    """[128, epn] FP32 store layout: 4 contiguous fp32 (16 B) per lane, 8 lanes span a 128 B row segment."""
    assert epn == 32 and nw in (4, 8)
    lb = [[0, 4], [0, 8], [0, 16], [1, 0], [2, 0]]
    nwb = nw.bit_length() - 1
    rbits = [4 << i for i in range(5)]   # rows 4, 8, 16, 32, 64
    wb = [[r, 0] for r in rbits[:nwb]]
    rb = [[0, 1], [0, 2]] + [[r, 0] for r in rbits[nwb:]]
    return gl.DistributedLinearLayout(reg_bases=rb, lane_bases=lb, warp_bases=wb, block_bases=[], shape=[128, epn])


def _lpt_order(offs: torch.Tensor, max_rows: int | None = None) -> torch.Tensor:
    """Experts by row count, descending (stable); device-side, no host sync, capture-safe."""
    oc = offs.clamp(0, int(max_rows)) if max_rows is not None else offs
    cnt = torch.diff(oc, prepend=oc.new_zeros(1)).clamp_min(0)
    return torch.sort(cnt, descending=True, stable=True).indices.to(torch.int32)


def _validate_order(order: torch.Tensor, offs: torch.Tensor, e: int, *, trusted: bool = False) -> torch.Tensor:
    """Strictly validate caller-supplied expert `order` (1D contiguous int32 permutation of `[0, e)`)."""
    if not isinstance(order, torch.Tensor):
        raise ValueError(f"g14_wgrad: order must be a torch.Tensor, got {type(order).__name__}")
    if order.dim() != 1 or int(order.numel()) != int(e):
        raise ValueError(f"g14_wgrad: order must have shape ({e},), got {tuple(order.shape)}")
    if order.device != offs.device:
        raise ValueError(f"g14_wgrad: order device {order.device} != offs device {offs.device}")
    if order.dtype != torch.int32 or not order.is_contiguous():
        raise ValueError(f"g14_wgrad: order must be contiguous int32, got {order.dtype} contiguous={order.is_contiguous()}")
    if not trusted:
        if torch.compiler.is_compiling() or (order.is_cuda and torch.cuda.is_current_stream_capturing()):
            raise ValueError("g14_wgrad: caller-supplied untrusted `order` cannot be verified during compile/capture")
        o64 = order.to(torch.int64)
        in_range = bool(((o64 >= 0) & (o64 < int(e))).all().item())
        if not in_range:
            raise ValueError(f"g14_wgrad: order entries must lie in [0, {e})")
        counts = torch.bincount(o64, minlength=int(e))
        if not bool((counts == 1).all().item()):
            raise ValueError(f"g14_wgrad: order must be a permutation of [0, {e}) with no duplicates")
    return order


def _cfg_layout_ok(cfg: dict) -> tuple[bool, str]:
    ngw = int(cfg["NGW"])
    if ngw not in (2, 4):
        return False, f"unsupported NGW={ngw!r}; implemented gather warp counts are (2, 4)"
    bk = int(cfg["BK"])
    if bk < 32 or (bk & (bk - 1)) != 0:
        return False, f"BK={bk!r} must be a power of 2 >= 32"
    ncw = 2 if ngw >= 2 else 1
    row_warps = ngw // ncw
    if bk % row_warps != 0:
        return False, f"BK={bk!r} must be divisible by NGW//NCW={row_warps}"
    rw = bk // row_warps
    if rw < 32 or rw % 32 != 0 or (rw & (rw - 1)) != 0:
        return False, f"RW=BK//(NGW//NCW)={rw} must be a power of 2 >= 32 (sizePerThread >= 1 for BlockedLayout)"
    if not (int(cfg["IDXST"]) >= 2 and 1 <= int(cfg["LA"]) < int(cfg["IDXST"])):
        return False, f"LA={cfg['LA']!r} must satisfy 1 <= LA < IDXST={cfg['IDXST']!r}"
    if int(cfg["KS"]) < 1:
        return False, f"KS={cfg['KS']!r} must be >= 1"
    return True, ""


def _launch(a, b, gather_a, src, gate_r, offs, order, out, cfg):
    """dW[e] = A[rows_e]^T @ B[rows_e]; A = a[src] (gather_a) else B = b[src]; gate==0 rows of the gathered one = 0."""
    ok_cfg, reason = _cfg_layout_ok(cfg)
    if not ok_cfg:
        raise ValueError(f"g14_wgrad: {reason}")
    BK = int(cfg["BK"])
    e, m_dim, n_dim = out.shape
    g, d = (a, b) if gather_a else (b, a)
    ng, nd = int(g.shape[1]) // 128, int(d.shape[1]) // 128
    nm = _pick_nm(nd, cfg["NM"])
    ks = min(int(cfg["KS"]), int(e)) if nm > 1 else int(e)
    lay = gl.NVMMASharedLayout.get_default_for([BK, 128], gl.bfloat16)
    d_desc = TensorDescriptor.from_tensor(d, [BK, 128], lay)
    dg_desc = TensorDescriptor.from_tensor(d, [1, 128], lay)
    tpe_s = ng * nd
    grid = (ks * tpe_s + (int(e) - ks) * (tpe_s // nm),)
    ck = _g14_wgrad_kernel[grid](
        d_desc, dg_desc, g, g.stride(0), int(g.shape[0]), src, gate_r, order, offs, out, int(e), m_dim, n_dim, int(d.shape[0]),
        GATHER_A=gather_a, ND=nd, NM=nm, KS=ks, TPE_S=tpe_s, BK=BK, NSUB=cfg["NSUB"], IDXST=cfg["IDXST"],
        LA=cfg["LA"], EPN=cfg["EPN"], NGW=cfg["NGW"], GW_REGS=cfg["GW_REGS"], DL_REGS=cfg["DL_REGS"],
        MMA_REGS=cfg["MMA_REGS"], ST_LAY=_store_layout(cfg["EPN"], cfg["EPI_WARPS"]), num_warps=cfg["EPI_WARPS"])
    return ck, nm


def _tma2d_ok(t: torch.Tensor) -> bool:
    return (t.dim() == 2 and t.stride(1) == 1 and t.data_ptr() % 16 == 0 and (t.stride(0) * t.element_size()) % 16 == 0
            and t.shape[0] < 2 ** 31 - 1)


def _validate_wgrad_inputs(d: torch.Tensor, src: torch.Tensor, gate_r: torch.Tensor, offs: torch.Tensor, e: int) -> None:
    """Validate shapes of 1D routing/gate metadata BEFORE kernel or fallback dispatch (prevents OOB loads)."""
    if d.dim() != 2:
        raise ValueError(f"g14_wgrad: direct operand must be 2D, got {tuple(d.shape)}")
    r = int(d.shape[0])
    if src.dim() != 1 or int(src.shape[0]) != r:
        raise ValueError(f"g14_wgrad: src must have shape ({r},), got {tuple(src.shape)}")
    if gate_r.dim() != 1 or int(gate_r.shape[0]) != r:
        raise ValueError(f"g14_wgrad: gate_r must have shape ({r},), got {tuple(gate_r.shape)}")
    if offs.dim() != 1 or int(offs.shape[0]) != int(e):
        raise ValueError(f"g14_wgrad: offs must have shape ({int(e)},), got {tuple(offs.shape)}")


def _common_ok(g, d, src, gate_r, offs, e, cfg) -> bool:
    """g: tensor gathered by src ([S, Dg]); d: direct operand ([R, Dd]); both bf16 CUDA on an sm_10x device."""
    c = dict(DEFAULT_CFG, **(cfg or {}))
    if not all(torch.is_tensor(t) for t in (g, d, src, gate_r, offs)):
        return False
    if not (g.is_cuda and d.is_cuda and src.is_cuda and gate_r.is_cuda and offs.is_cuda):
        return False
    if len({t.device for t in (g, d, src, gate_r, offs)}) != 1:
        return False
    if g.dtype != torch.bfloat16 or d.dtype != torch.bfloat16:
        return False
    if torch.cuda.get_device_capability(g.device)[0] != 10:
        return False
    if not (_tma2d_ok(g) and _tma2d_ok(d)):
        return False
    r = int(d.shape[0])
    if src.dtype != torch.int32 or src.dim() != 1 or not src.is_contiguous() or int(src.numel()) != r:
        return False
    if gate_r.dtype != torch.float32 or gate_r.dim() != 1 or not gate_r.is_contiguous() or int(gate_r.numel()) != r:
        return False
    if offs.dtype != torch.int32 or offs.dim() != 1 or not offs.is_contiguous() or int(offs.numel()) != int(e):
        return False
    if not (0 < int(e) <= 65535) or r == 0 or r >= 2 ** 31 - 4096 or int(g.shape[0]) >= 2 ** 31 - 1:
        return False
    if int(g.shape[0]) == 0:
        return False
    if int(c["EPN"]) != 32 or int(c["EPI_WARPS"]) not in (4, 8):
        return False
    ok_cfg, _ = _cfg_layout_ok(c)
    if not ok_cfg:
        return False
    if g.shape[1] % 128 or d.shape[1] % 128 or not 0 <= int(c["NM"]) <= 4:
        return False
    nm = _pick_nm(int(d.shape[1]) // 128, int(c["NM"]))
    if (int(d.shape[1]) // 128) % nm or c["NSUB"] // (1 + nm) < 2 or c["NSUB"] % 2:
        return False
    if smem_bytes(c) > SMEM_LIMIT:
        return False
    return True


def supported_dw2(dout, src, gate_r, aw, offs, e, cfg=None) -> bool:
    return _common_ok(dout, aw, src, gate_r, offs, e, cfg) and int(e) * int(dout.shape[1]) * int(aw.shape[1]) < 2 ** 62


def supported_dw1(dh, x, src, gate_r, offs, e, cfg=None) -> bool:
    return _common_ok(x, dh, src, gate_r, offs, e, cfg) and int(e) * int(dh.shape[1]) * int(x.shape[1]) < 2 ** 62


def _clamp_offs_local(offs: torch.Tensor, r: int) -> torch.Tensor:
    """Device-only per-expert local bounds clamping into `[0, r]` matching `_cta_tile` L110-112 (no cummax!)."""
    return offs.to(torch.int32).contiguous().clamp(0, int(r))


def _wgrad_local_fp32(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int) -> torch.Tensor:
    """Exact FP32 K-grouped wgrad using per-expert local `[r_beg, r_end)` bounds matching `_cta_tile` L110-112."""
    from second_opt.vos.sm103_speedups import gmoe_bf16_align128_bwd_dw as _g4

    r = int(b.shape[0])
    offs_c = _clamp_offs_local(offs, r)
    if e == 0 or r == 0:
        return b.new_zeros((int(e), int(a.shape[1]), int(b.shape[1])), dtype=torch.float32)
    if a.is_cuda and b.is_cuda:
        if a.dtype in (torch.bfloat16, torch.float16) and b.dtype == a.dtype and int(e) <= 65535:
            return _g4.g4_wgrad_fp32(a, b, offs_c, int(e))
        return _g4.g4_wgrad_exact(a, b, offs_c, int(e), out_dtype=torch.float32)
    out = b.new_zeros((int(e), int(a.shape[1]), int(b.shape[1])), dtype=torch.float32)
    starts = [0] + offs_c.tolist()
    for ex in range(int(e)):
        s0, s1 = starts[ex], starts[ex + 1]
        if s1 > s0:
            out[ex] = a[s0:s1].float().t() @ b[s0:s1].float()
    return out


def _safe_gather_masked(src_mat: torch.Tensor, src: torch.Tensor, gate_r: torch.Tensor) -> torch.Tensor:
    """Device-only capture-safe gather masking BOTH out-of-range `src` and `gate_r == 0` rows to exact zero."""
    from second_opt.vos.sm103_speedups import gmoe_bf16_align128_bwd_dw as _g4

    s_rows = int(src_mat.shape[0])
    r = int(src.numel())
    if r == 0 or s_rows == 0:
        return src_mat.new_zeros((r, int(src_mat.shape[1])))
    src_l = src.long()
    in_b = (src_l >= 0) & (src_l < s_rows)
    gathered = src_mat.index_select(0, src_l.clamp(0, s_rows - 1))
    gathered = torch.where(in_b[:, None], gathered, torch.zeros_like(gathered))
    _g4._zero_gate_rows_(gathered, gate_r.contiguous())
    return gathered


def _ref_dw2(dout, src, gate_r, aw, offs, e):
    _validate_wgrad_inputs(aw, src, gate_r, offs, int(e))
    dog = _safe_gather_masked(dout, src, gate_r)
    return _wgrad_local_fp32(dog, aw, offs, int(e))


def _ref_dw1(dh, x, src, gate_r, offs, e):
    _validate_wgrad_inputs(dh, src, gate_r, offs, int(e))
    xs = _safe_gather_masked(x, src, gate_r)
    return _wgrad_local_fp32(dh, xs, offs, int(e))


def g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e, cfg=None, order=None, *, _trusted_order: bool = False):
    """dW2 [E, Dout, F] FP32 = per expert (dout[src[rows_e]] * [gate_r != 0])^T @ aw[rows_e] (bit-identical to the
    production gather2 + zero_gate_rows + `_wgrad(dog, aw, offs, e, fp32=True)`). `order` = optional precomputed
    permutation of `[0, E)` (validated strictly when caller-supplied)."""
    _validate_wgrad_inputs(aw, src, gate_r, offs, int(e))
    c = dict(DEFAULT_CFG, **(cfg or {}))
    if not supported_dw2(dout, src, gate_r, aw, offs, e, c):
        _stat("dw2_fallback")
        return _ref_dw2(dout, src, gate_r, aw, offs, int(e))
    eff_order = (
        _lpt_order(offs, int(aw.shape[0]))
        if order is None
        else _validate_order(order, offs, int(e), trusted=bool(_trusted_order))
    )
    out = torch.empty((int(e), dout.shape[1], aw.shape[1]), device=aw.device, dtype=torch.float32)
    ck, nm = _launch(dout, aw, True, src, gate_r, offs, eff_order, out, c)
    _record(("dw2", nm, getattr(ck, "hash", id(ck))), ck)
    _stat("dw2")
    return out


def g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e, cfg=None, order=None, *, _trusted_order: bool = False):
    """dW1 [E, 2F, D] FP32 = per expert dh[rows_e]^T @ (x[src[rows_e]] * [gate_r != 0]) (bit-identical to the
    production gather2 + zero_gate_rows + `_wgrad(dh, xs, offs, e, fp32=True)`)."""
    _validate_wgrad_inputs(dh, src, gate_r, offs, int(e))
    c = dict(DEFAULT_CFG, **(cfg or {}))
    if not supported_dw1(dh, x, src, gate_r, offs, e, c):
        _stat("dw1_fallback")
        return _ref_dw1(dh, x, src, gate_r, offs, int(e))
    eff_order = (
        _lpt_order(offs, int(dh.shape[0]))
        if order is None
        else _validate_order(order, offs, int(e), trusted=bool(_trusted_order))
    )
    out = torch.empty((int(e), dh.shape[1], x.shape[1]), device=dh.device, dtype=torch.float32)
    ck, nm = _launch(dh, x, False, src, gate_r, offs, eff_order, out, c)
    _record(("dw1", nm, getattr(ck, "hash", id(ck))), ck)
    _stat("dw1")
    return out
