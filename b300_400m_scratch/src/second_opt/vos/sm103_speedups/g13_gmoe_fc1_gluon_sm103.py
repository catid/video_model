"""Task G13-B increment: GMoE routed-expert fc1 (`gather_fc1_swiglu`) as a persistent warp-specialized Gluon kernel.

Drop-in for `second_opt.vos.gmoe.triton_grouped.gather_fc1_swiglu` (module attribute; every caller -- G8's
`_so_tg.gather_fc1_swiglu`, `expert_ops`, `gluon_tcgen05_moe` -- looks it up at call time). Bit-identical H / A on all
routed rows (rows >= offs[-1] untouched, like production); inputs outside the supported set (non-bf16, act != 0,
save_h=False, non-int32 indices, misaligned strides, ...) run the recorded original.
Helper design notes (gmoe-fc1-opt):

    G13-B: faster GMoE fc1 (`gather_fc1_swiglu`) for the 400M H4-K4 GMoE layers -- warp-specialized persistent Gluon
    kernel (TMA row gather + tcgen05 + TMEM) for sm_100 / sm_103, bit-identical to the production Triton kernel.

    Drop-in for `second_opt.vos.gmoe.triton_grouped.gather_fc1_swiglu(x, src, w1, offs, save_h=True, tile_map=tm, act=0)`
    (same arguments, outputs and masking semantics). Fast path: bf16 SwiGLU (act=0) with save_h=True, int32 src / offs,
    contiguous w1 [E, 2F, D], D % 64 == 0, F % 64 == 0. Every other call is forwarded to the production kernel unchanged.

    Bit-exactness vs production `_gather_fc1_swiglu_kernel`
      * each H element is the FP32 tcgen05 accumulation of the same bf16 products in the same K order: tcgen05 kind::f16
        K=16 instructions for k = 0..D-1 into one FP32 accumulator per element (exactly what `tl.dot` issues; the BN / BK
        tiling does not change any element's accumulation sequence), then the same RNE bf16 rounding;
      * A = silu(Hg_bf16) * Hu_bf16 is computed from the *rounded* H with the identical expression
        `g * (1 / (1 + exp(-g))) * u` (= production `g * tl.sigmoid(g) * u`; same TTGIR->LLVM lowering:
        ex2.approx + div.full.f32 under TRITON_DEFAULT_FP_FUSION=1), then RNE bf16;
      * only rows < offs[e] of every tile are written (the production row mask); sentinel rows >= offs[-1] are never
        written; rows >= offs[e] of a partial tile gather the OOB row S (TMA zero fill) and are never stored.

    Why this structure (measured on GB300 at the production shape, skewed top-4 routing; see bench_ab.py)
      * the TMA row gather of X dominates the mainloop: a gather-free probe of the per-chunk design ran the mainloop
        2.5x faster, so X is gathered ONCE per 128-row tile into an SMEM-resident [128, D] tile and reused by all F/BNH
        column chunks (production re-reads X for each of its 6 N-chunks);
      * W streaming depth matters next (BNH=64, 5-deep 16 KiB ring beats BNH=128 / 2-deep);
      * the epilogue writes H/A with line-coalesced pointer stores (8 lanes x 16 B = a full 128 B line per row, via an
        SMEM layout conversion), keeping the per-SM TMA engine free for the gathers; 16 epilogue warps hide TMEM latency;
      * all hot loops are dynamic (fully unrolled NCH x KSTEPS bodies blew the instruction cache: 2.1x slower).

    Kernel layout (1 persistent CTA per SM, SMEM 222,484 B <= 227 KiB, TMEM 256 cols; 1-CTA/SM tcgen05 rule #2392)
      work item = one row tile p of the production 128-row tile map, dealt round-robin (p = pid + i * nprog, so
      consecutive tiles of an expert run concurrently on neighbouring SMs and the expert's W stays L2-resident).
      For each chunk c in [0, F/BNH): KSTEPS tcgen05 MMAs with N = 2*BNH (W tile = gate rows | up rows).
        * loader (1 warp): the tile's 128 src indices are prefetched one tile ahead (cp.async -> SMEM, mbarrier);
          X K-slice ki is gathered (tile::gather4) into its resident slot as soon as the previous tile's last chunk has
          consumed it (x_empty[ki]); W boxes stream through a WST-deep ring;
        * MMA (1 warp): per chunk, KSTEPS tcgen05_mma into a double-buffered TMEM accumulator; the last chunk's MMA on
          slice ki also releases x_empty[ki];
        * epilogue (EPI_WARPS warps, default partition): TMEM -> registers in 32-col slices -> bf16 H / SwiGLU A ->
          coalesced masked stores. Validity only predicates mbarrier waits / arrives and store masks, so no CTA barrier
          sits under a load-derived branch (ptx_barrier_scan: only the warp_specialize dispatch finding remains).

Public API:
    install_g13_gmoe_fc1(model=None) -> report       (refcounted, buried-safe)
    uninstall_g13_gmoe_fc1(model=None) -> report
"""
from __future__ import annotations

import inspect
import threading
from typing import Any


import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_mma,
    tcgen05_commit,
    tma,
)
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

from second_opt.vos.gmoe import triton_grouped as _tg

__all__ = ["gather_fc1_swiglu", "supported", "DEFAULT_CFG", "smem_bytes"]


@gluon.jit
def _tile_info(p, te_ptr, ts_ptr, offs_ptr, E, R):
    e_raw = gl.load(te_ptr + p)
    e_ok = (e_raw >= 0) & (e_raw < E)
    e = gl.where(e_ok, e_raw, -1)
    r0_raw = gl.load(ts_ptr + p)
    r0 = gl.where(e_ok, r0_raw, 0)
    r1_raw = gl.load(offs_ptr + gl.where(e_ok, e_raw, 0))
    r1 = gl.minimum(gl.maximum(r1_raw, 0), R)
    return e, r0, r1


@gluon.jit
def _idx_prefetch(idx_buf, bar, src_ptr, r0, R, valid, BM: gl.constexpr):
    """cp.async the tile's BM src indices into SMEM; every lane arrives on `bar` (count 32) once its copies land."""
    cp_lay: gl.constexpr = gl.BlockedLayout([BM // 32], [32], [1], [0])
    rows = r0 + gl.arange(0, BM, layout=cp_lay)
    async_copy.async_load(idx_buf, src_ptr + gl.maximum(rows, 0).to(gl.int64), mask=(rows >= 0) & (rows < R) & valid)
    async_copy.mbarrier_arrive(bar, increment_count=False)


@gluon.jit
def _loader(x_desc, w_desc, src_ptr, xs, ws, idx_smem, x_ready, x_empty, w_ready, w_empty, idx_bar,
            te_ptr, ts_ptr, offs_ptr, n_tiles, E, S, R, Fdim, Hdim,
            BM: gl.constexpr, BNH: gl.constexpr, BK: gl.constexpr, KSTEPS: gl.constexpr, WST: gl.constexpr,
            NCH: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    # tile::gather4 needs the row offsets broadcast across the warp: every lane holds all BM offsets
    off_lay: gl.constexpr = gl.SliceLayout(1, gl.BlockedLayout([BM, 1], [1, 32], [1, 1], [0, 1]))
    ar = gl.arange(0, BM, layout=off_lay)
    e, r0, r1 = _tile_info(pid, te_ptr, ts_ptr, offs_ptr, E, R)
    _idx_prefetch(idx_smem.index(0), idx_bar.index(0), src_ptr, r0, R, e >= 0, BM)
    n = 0   # valid tiles processed (X slot phase)
    it = 0  # W ring counter
    i = 0   # loop iteration (idx double-buffer phase)
    for p in range(pid, n_tiles, npg):
        pn = p + npg
        en, r0n, r1n = _tile_info(gl.minimum(pn, n_tiles - 1), te_ptr, ts_ptr, offs_ptr, E, R)
        vn = (pn < n_tiles) & (en >= 0)
        b = i % 2
        if b == 0:
            _idx_prefetch(idx_smem.index(1), idx_bar.index(1), src_ptr, r0n, R, vn, BM)
        else:
            _idx_prefetch(idx_smem.index(0), idx_bar.index(0), src_ptr, r0n, R, vn, BM)
        mbarrier.wait(idx_bar.index(b), (i // 2) & 1)  # exactly one phase per loop iteration per buffer
        if e >= 0:
            srcv = idx_smem.index(b).load(off_lay)
            rpos = r0 + ar
            xo = gl.where((rpos >= 0) & (rpos < r1), srcv, S)  # OOB row -> TMA zero fill (masked rows never stored)
            wrow = e * Hdim
            for c in range(NCH):
                wg = wrow + c * BNH
                wu = wg + Fdim
                for ki in range(KSTEPS):
                    if c == 0:
                        mbarrier.wait(x_empty.index(ki), (n & 1) ^ 1)
                        mbarrier.expect(x_ready.index(ki), BM * BK * 2)
                        tma.async_gather(x_desc, xo, ki * BK, x_ready.index(ki), xs.index(ki))
                    s = it % WST
                    mbarrier.wait(w_empty.index(s), ((it // WST) & 1) ^ 1)
                    mbarrier.expect(w_ready.index(s), 2 * BNH * BK * 2)
                    wsl = ws.index(s)
                    tma.async_load(w_desc, [wg, ki * BK], w_ready.index(s), wsl.slice(0, BNH))
                    tma.async_load(w_desc, [wu, ki * BK], w_ready.index(s), wsl.slice(BNH, BNH))
                    it += 1
            n += 1
        e = en
        r0 = r0n
        r1 = r1n
        i += 1
    # drain the last (look-ahead) index prefetch before the barriers are invalidated
    mbarrier.wait(idx_bar.index(i % 2), (i // 2) & 1)


@gluon.jit
def _mma(xs, ws, acc, x_ready, x_empty, w_ready, w_empty, acc_full, acc_empty, te_ptr, n_tiles, E,
         KSTEPS: gl.constexpr, WST: gl.constexpr, NUM_ACC: gl.constexpr, NCH: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    n = 0
    it = 0
    t = 0
    e_raw = gl.load(te_ptr + pid)
    e = gl.where((e_raw >= 0) & (e_raw < E), e_raw, -1)
    for p in range(pid, n_tiles, npg):
        en_raw = gl.load(te_ptr + gl.minimum(p + npg, n_tiles - 1))  # prefetch next tile's expert
        en = gl.where((en_raw >= 0) & (en_raw < E), en_raw, -1)
        if e >= 0:
            for c in range(NCH):
                a = t % NUM_ACC
                mbarrier.wait(acc_empty.index(a), ((t // NUM_ACC) & 1) ^ 1)
                acc_a = acc.index(a)
                for ki in range(KSTEPS):
                    mbarrier.wait(x_ready.index(ki), n & 1, pred=c == 0)
                    s = it % WST
                    mbarrier.wait(w_ready.index(s), (it // WST) & 1)
                    tcgen05_mma(xs.index(ki), ws.index(s).permute((1, 0)), acc_a, use_acc=ki > 0,
                                mbarriers=[w_empty.index(s), x_empty.index(ki)],
                                mbarrier_preds=[True, c == NCH - 1])
                    it += 1
                tcgen05_commit(acc_full.index(a))
                t += 1
            n += 1
        e = en


@gluon.jit
def _epilogue(acc, acc_full, acc_empty, h_ptr, a_ptr, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, Fdim, stride_h, stride_a,
              BM: gl.constexpr, BNH: gl.constexpr, EPN: gl.constexpr, NUM_ACC: gl.constexpr, NCH: gl.constexpr,
              ST_LAY: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    lay: gl.constexpr = acc.index(0).slice(0, EPN).get_reg_layout()  # tcgen05.ld 32x32b: thread == row
    ar_r = gl.arange(0, BM, layout=gl.SliceLayout(1, ST_LAY))
    ar_c = gl.arange(0, EPN, layout=gl.SliceLayout(0, ST_LAY))
    NJ: gl.constexpr = BNH // EPN
    t = 0
    e, r0, r1 = _tile_info(pid, te_ptr, ts_ptr, offs_ptr, E, R)
    for p in range(pid, n_tiles, npg):
        # prefetch the next tile's info so its dependent global-load chain overlaps this tile's epilogue
        en, r0n, r1n = _tile_info(gl.minimum(p + npg, n_tiles - 1), te_ptr, ts_ptr, offs_ptr, E, R)
        valid = e >= 0
        rows = r0 + ar_r
        om = ((rows >= 0) & (rows < r1) & (rows < R) & valid)[:, None]  # strict [0, min(offs[e], R)) mask
        r64 = gl.maximum(rows, 0).to(gl.int64)[:, None]
        hrow = h_ptr + r64 * stride_h
        arow = a_ptr + r64 * stride_a
        for c in range(NCH):
            a = t % NUM_ACC
            mbarrier.wait(acc_full.index(a), (t // NUM_ACC) & 1, pred=valid)
            acc_a = acc.index(a)
            for j in gl.static_range(NJ):
                hg = acc_a.slice(j * EPN, EPN).load(lay).to(gl.bfloat16)
                hu = acc_a.slice(BNH + j * EPN, EPN).load(lay).to(gl.bfloat16)
                if j == NJ - 1:
                    mbarrier.arrive(acc_empty.index(a), pred=valid)
                # activation from the *rounded* H, identical expression to production: g * sigmoid(g) * u
                g = hg.to(gl.float32)
                uu = hu.to(gl.float32)
                av = (g * (1 / (1 + gl.exp(-g))) * uu).to(gl.bfloat16)
                cols = (c * BNH + j * EPN) + ar_c
                gl.store(hrow + cols[None, :], gl.convert_layout(hg, ST_LAY), mask=om)
                gl.store(hrow + (cols + Fdim)[None, :], gl.convert_layout(hu, ST_LAY), mask=om)
                gl.store(arow + cols[None, :], gl.convert_layout(av, ST_LAY), mask=om)
            t += valid.to(gl.int32)
        e = en
        r0 = r0n
        r1 = r1n


@gluon.jit
def _g13_gmoe_fc1_kernel(x_desc, w_desc, src_ptr, te_ptr, ts_ptr, offs_ptr, h_ptr, a_ptr,
                         n_tiles, E, S, R, Fdim, Hdim, stride_h, stride_a,
                         BM: gl.constexpr, BNH: gl.constexpr, BK: gl.constexpr, KSTEPS: gl.constexpr,
                         WST: gl.constexpr, NUM_ACC: gl.constexpr, NCH: gl.constexpr, EPN: gl.constexpr,
                         LOAD_REGS: gl.constexpr, MMA_REGS: gl.constexpr, ST_LAY: gl.constexpr):
    xs = gl.allocate_shared_memory(gl.bfloat16, [KSTEPS, BM, BK], x_desc.layout)  # resident X row tile
    ws = gl.allocate_shared_memory(gl.bfloat16, [WST, 2 * BNH, BK], w_desc.layout)
    idx_smem = gl.allocate_shared_memory(gl.int32, [2, BM], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    idx_bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(idx_bar.index(i), count=32)  # one cp.async arrive per loader lane
    x_ready = gl.allocate_shared_memory(gl.int64, [KSTEPS, 1], mbarrier.MBarrierLayout())
    x_empty = gl.allocate_shared_memory(gl.int64, [KSTEPS, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(KSTEPS):
        mbarrier.init(x_ready.index(i), count=1)
        mbarrier.init(x_empty.index(i), count=1)
    w_ready = gl.allocate_shared_memory(gl.int64, [WST, 1], mbarrier.MBarrierLayout())
    w_empty = gl.allocate_shared_memory(gl.int64, [WST, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(WST):
        mbarrier.init(w_ready.index(s), count=1)
        mbarrier.init(w_empty.index(s), count=1)
    acc_full = gl.allocate_shared_memory(gl.int64, [NUM_ACC, 1], mbarrier.MBarrierLayout())
    acc_empty = gl.allocate_shared_memory(gl.int64, [NUM_ACC, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(NUM_ACC):
        mbarrier.init(acc_full.index(i), count=1)
        mbarrier.init(acc_empty.index(i), count=1)
    tl_acc: gl.constexpr = TensorMemoryLayout([BM, 2 * BNH], col_stride=1)
    acc = allocate_tensor_memory(gl.float32, [NUM_ACC, BM, 2 * BNH], tl_acc)

    gl.warp_specialize(
        [
            (_epilogue, (acc, acc_full, acc_empty, h_ptr, a_ptr, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, Fdim,
                         stride_h, stride_a, BM, BNH, EPN, NUM_ACC, NCH, ST_LAY)),
            (_loader, (x_desc, w_desc, src_ptr, xs, ws, idx_smem, x_ready, x_empty, w_ready, w_empty, idx_bar,
                       te_ptr, ts_ptr, offs_ptr, n_tiles, E, S, R, Fdim, Hdim, BM, BNH, BK, KSTEPS, WST, NCH)),
            (_mma, (xs, ws, acc, x_ready, x_empty, w_ready, w_empty, acc_full, acc_empty, te_ptr, n_tiles, E,
                    KSTEPS, WST, NUM_ACC, NCH)),
        ],
        worker_num_warps=[1, 1],
        worker_num_regs=[LOAD_REGS, MMA_REGS],
    )
    for i in gl.static_range(2):
        mbarrier.invalidate(idx_bar.index(i))
    for i in gl.static_range(KSTEPS):
        mbarrier.invalidate(x_ready.index(i))
        mbarrier.invalidate(x_empty.index(i))
    for s in gl.static_range(WST):
        mbarrier.invalidate(w_ready.index(s))
        mbarrier.invalidate(w_empty.index(s))
    for i in gl.static_range(NUM_ACC):
        mbarrier.invalidate(acc_full.index(i))
        mbarrier.invalidate(acc_empty.index(i))


DEFAULT_CFG = dict(BNH=64, BK=64, WST=5, NUM_ACC=2, EPN=32, EPI_WARPS=16, LOAD_REGS=152, MMA_REGS=56)
SMEM_LIMIT = 227 * 1024  # sm_100 / sm_103 max dynamic SMEM per CTA (1 CTA/SM persistent tcgen05 kernel)
_SM = {}
_LAST = {}


def _num_sms(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM:
        _SM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SM[i]


def _line_layout(epn, nw):
    """[128, epn] bf16 store layout: 8 contiguous bf16 (16 B) per register group, lanes span 128 B (epn=64) or
    64 B (epn=32) of a row, warps / remaining register bits tile the rows -> full-line coalesced stores."""
    lb = [[0, 8], [0, 16], [0, 32], [1, 0], [2, 0]] if epn == 64 else [[0, 8], [0, 16], [1, 0], [2, 0], [4, 0]]
    r_lane = 4 if epn == 64 else 8
    rbits = [r_lane << i for i in range(7) if (r_lane << i) < 128]
    nwb = nw.bit_length() - 1
    wb = [[r, 0] for r in rbits[:nwb]]
    rb = [[0, 1], [0, 2], [0, 4]] + [[r, 0] for r in rbits[nwb:]]
    return gl.DistributedLinearLayout(reg_bases=rb, lane_bases=lb, warp_bases=wb, block_bases=[], shape=[128, epn])


def smem_bytes(cfg, d=512):
    """Static SMEM estimate (X tile + W ring + idx + layout-conversion scratch); compiled value is 222,484 B."""
    bk, bnh = cfg["BK"], cfg["BNH"]
    return (d // bk) * 128 * bk * 2 + cfg["WST"] * 2 * bnh * bk * 2 + 1024 + 128 * cfg["EPN"] * 2 + 2048


def supported(x, src, w1, offs, save_h, act, cfg=None):
    cfg = cfg or DEFAULT_CFG
    if not (torch.is_tensor(x) and x.is_cuda and x.dtype == torch.bfloat16 and w1.dtype == torch.bfloat16):
        return False
    if act != 0 or not save_h or w1.dim() != 3 or x.dim() != 2:
        return False
    if torch.cuda.get_device_capability(x.device)[0] != 10:
        return False
    e, two_f, d = w1.shape
    f = two_f // 2
    if getattr(_tg, "FULL_F_FC1", False) and f <= 256:  # production would take triton_fullf.fc1_full: defer to it
        return False
    if two_f % 2 or x.shape[1] != d or x.stride(1) != 1 or (x.stride(0) * 2) % 16 or x.data_ptr() % 16:
        return False
    if not w1.is_contiguous() or w1.data_ptr() % 16:
        return False
    if d % cfg["BK"] or f % cfg["BNH"] or cfg["BNH"] % cfg["EPN"] or src.dtype != torch.int32:
        return False
    if offs.dtype != torch.int32 or not (src.is_contiguous() and offs.is_contiguous() and offs.numel() == e > 0):
        return False
    if smem_bytes(cfg, d) > SMEM_LIMIT:
        return False
    if x.shape[0] <= 0 or x.shape[0] >= 2 ** 31 - 1 or src.numel() >= 2 ** 31 - 256 or e * two_f >= 2 ** 31:
        return False
    return True


def _launch(x, src, w1, offs, te, ts, h, a, cfg, warmup=False):
    e, two_f, d = w1.shape
    f = two_f // 2
    BNH, BK, EPN = cfg["BNH"], cfg["BK"], cfg["EPN"]
    lay_x = gl.NVMMASharedLayout.get_default_for([128, BK], gl.bfloat16)
    lay_w = gl.NVMMASharedLayout.get_default_for([BNH, BK], gl.bfloat16)
    x_desc = TensorDescriptor.from_tensor(x, [1, BK], lay_x)
    w_desc = TensorDescriptor.from_tensor(w1.view(e * two_f, d), [BNH, BK], lay_w)
    n_tiles = te.numel()
    nsm = 160 if warmup else _num_sms(x.device)
    grid = (min(n_tiles, nsm),)
    args = (x_desc, w_desc, src, te, ts, offs, h, a, n_tiles, int(e), x.shape[0], src.numel(), f, two_f,
            h.stride(0), a.stride(0))
    kw = dict(BM=128, BNH=BNH, BK=BK, KSTEPS=d // BK, WST=cfg["WST"], NUM_ACC=cfg["NUM_ACC"], NCH=f // BNH,
              EPN=EPN, LOAD_REGS=cfg["LOAD_REGS"], MMA_REGS=cfg["MMA_REGS"],
              ST_LAY=_line_layout(EPN, cfg["EPI_WARPS"]), num_warps=cfg["EPI_WARPS"])
    if warmup:
        return _g13_gmoe_fc1_kernel.warmup(*args, grid=grid, **kw)
    return _g13_gmoe_fc1_kernel[grid](*args, **kw)


_TLS = threading.local()


def _clamp_offs_monotone(offs: torch.Tensor, r: int) -> torch.Tensor:
    """Device-only capture-safe clamping of `offs` into monotone `[0, r]` so `build_tile_map` can never overflow."""
    oc = offs.to(torch.int32).contiguous().clamp(0, int(r))
    if int(oc.numel()) > 1:
        oc = torch.cummax(oc, dim=0).values
    return oc


def _mark_trusted_tile_map(te: torch.Tensor, ts: torch.Tensor, offs: torch.Tensor, r: int | None = None) -> None:
    """One-shot thread-local handoff for fresh `build_tile_map(offs, r, 128)` right before `gather_fc1_swiglu`."""
    _TLS.trusted_tm = (te, ts, offs, None if r is None else int(r))


def _resolve_safe_tile_map(
    tile_map: Any,
    e: int,
    r: int,
    device: torch.device,
    offs_raw: torch.Tensor,
    offs_safe: torch.Tensor,
    trusted: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate or construct `(te, ts)` safely for BOTH the G13 Gluon kernel AND any fallback (`save_h=False`).

    - One-shot internal handoff from `g8_expert_ffn_fwd_v2` passes through with ZERO host syncs and ZERO extra work.
    - `tile_map=None` builds directly from clamped `offs_safe` (cannot overflow `build_tile_map` buffers).
    - ANY caller-supplied `tile_map` is structurally validated (shape/dtype/device/contiguity) and, outside compile /
      CUDA-graph capture, verified to match `build_tile_map(offs_safe, r, 128)` (rejecting OOB or stale expert maps);
      during compile / CUDA-graph capture, untrusted maps are rebuilt cleanly from `offs_safe` with zero host syncs.
    """
    if tile_map is None:
        return _tg.build_tile_map(offs_safe, r, 128)
    if not isinstance(tile_map, (tuple, list)) or len(tile_map) != 2:
        raise ValueError(f"g13_gather_fc1_swiglu: tile_map must be a 2-tuple (te, ts), got {type(tile_map).__name__}")
    te, ts = tile_map
    if not (isinstance(te, torch.Tensor) and isinstance(ts, torch.Tensor)):
        raise ValueError("g13_gather_fc1_swiglu: tile_map entries must be torch.Tensors")
    if te.dim() != 1 or ts.dim() != 1 or int(te.numel()) != int(ts.numel()):
        raise ValueError(f"g13_gather_fc1_swiglu: tile_map shape mismatch te={tuple(te.shape)} vs ts={tuple(ts.shape)}")
    if te.device != device or ts.device != device:
        raise ValueError(f"g13_gather_fc1_swiglu: tile_map device mismatch ({te.device}, {ts.device}) vs {device}")
    if te.dtype != torch.int32 or ts.dtype != torch.int32 or not (te.is_contiguous() and ts.is_contiguous()):
        raise ValueError(f"g13_gather_fc1_swiglu: tile_map must be contiguous int32, got ({te.dtype}, {ts.dtype})")
    if r > 0 and int(te.numel()) == 0:
        raise ValueError("g13_gather_fc1_swiglu: tile_map cannot be empty when R > 0")
    is_trusted = (
        trusted is not None
        and trusted[0] is te
        and trusted[1] is ts
        and trusted[2] is offs_raw
        and (trusted[3] is None or trusted[3] == int(r))
    )
    if is_trusted:
        return te, ts
    if torch.compiler.is_compiling() or (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        return _tg.build_tile_map(offs_safe, r, 128)
    if r > 0:
        te_ok = ((te == -1) | ((te >= 0) & (te < int(e)))).all()
        ts_ok = ((ts >= 0) & (ts < int(r))).all()
        if not bool((te_ok & ts_ok).item()):
            raise ValueError(
                f"g13_gather_fc1_swiglu: tile_map out-of-range entries (expected te in {{-1}} U [0, {e}), ts in [0, {r}))"
            )
        ref_te, ref_ts = _tg.build_tile_map(offs_safe, r, 128)
        if te.shape != ref_te.shape or not (torch.equal(te, ref_te) and torch.equal(ts, ref_ts)):
            raise ValueError(
                "g13_gather_fc1_swiglu: stale/mismatched tile_map does not match offs expert layout"
            )
    return te, ts


def compile_only(cfg=None, s=524288, r=2097152, e=256, f=384, d=512):
    """CPU-side compile (warmup) at the production shape; used by compile_only.py (no GPU needed)."""
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    x = torch.empty(s, d, dtype=torch.bfloat16)
    w1 = torch.empty(e, 2 * f, d, dtype=torch.bfloat16)
    src = torch.empty(r, dtype=torch.int32)
    offs = torch.empty(e, dtype=torch.int32)
    te = torch.empty(r // 128 + e, dtype=torch.int32)
    h = torch.empty(r, 2 * f, dtype=torch.bfloat16)
    a = torch.empty(r, f, dtype=torch.bfloat16)
    return _launch(x, src, w1, offs, te, te, h, a, cfg, warmup=True)


def g13_gather_fc1_swiglu(x, src, w1, offs, save_h=True, tile_map=None, act=0, cfg=None):
    """Drop-in for triton_grouped.gather_fc1_swiglu (same args / outputs / masking semantics).

    x [S, D] bf16, src [R] int32 (expert-sorted dispatched row -> source row), w1 [E, 2F, D] bf16 ([gate | up] rows),
    offs [E] int32 (inclusive expert row ends), tile_map = triton_grouped.build_tile_map(offs, R, 128).
    Returns (H [R, 2F] bf16, A [R, F] bf16); rows >= offs[-1] are left unwritten exactly like production."""
    trusted = getattr(_TLS, "trusted_tm", None)
    _TLS.trusted_tm = None
    cfg = dict(DEFAULT_CFG if cfg is None else {**DEFAULT_CFG, **cfg})
    if not isinstance(x, torch.Tensor) or x.dim() != 2:
        raise ValueError(
            f"g13_gather_fc1_swiglu: x must be a 2-D Tensor, got {getattr(x, 'shape', type(x).__name__)}"
        )
    if not isinstance(src, torch.Tensor) or src.dim() != 1:
        raise ValueError(
            f"g13_gather_fc1_swiglu: src must be a 1-D Tensor, got {getattr(src, 'shape', type(src).__name__)}"
        )
    if not isinstance(w1, torch.Tensor) or w1.dim() != 3:
        raise ValueError(
            f"g13_gather_fc1_swiglu: w1 must be a 3-D Tensor, got {getattr(w1, 'shape', type(w1).__name__)}"
        )
    if int(x.shape[1]) != int(w1.shape[2]):
        raise ValueError(
            f"g13_gather_fc1_swiglu: x width {int(x.shape[1])} != w1 width {int(w1.shape[2])}"
        )
    if int(act) == 0 and int(w1.shape[1]) % 2 != 0:
        raise ValueError(
            f"g13_gather_fc1_swiglu: SwiGLU w1.shape[1] must be even, got {int(w1.shape[1])}"
        )
    r = int(src.numel())
    e = int(w1.shape[0])
    if not isinstance(offs, torch.Tensor) or offs.dim() != 1 or int(offs.numel()) != e:
        raise ValueError(
            f"g13_gather_fc1_swiglu: offs must be a 1-D Tensor with length {e}, "
            f"got {getattr(offs, 'shape', type(offs).__name__)}"
        )
    if e == 0:
        _stat("gmoe_fc1_fallback")
        two_f = int(w1.shape[1])
        f_out = two_f // 2 if int(act) == 0 else two_f
        return (x.new_empty(r, two_f) if save_h else None), x.new_empty(r, f_out)
    src_c = src.contiguous()
    offs_safe = _clamp_offs_monotone(offs, r)
    if not supported(x, src, w1, offs, save_h, act, cfg):
        _stat("gmoe_fc1_fallback")
        x_c = x.contiguous()
        w1_c = w1.contiguous()
        s_rows = int(x_c.shape[0])
        if r > 0:
            if s_rows == 0:
                if e > 0:
                    if not (torch.compiler.is_compiling() or (x_c.is_cuda and torch.cuda.is_current_stream_capturing())):
                        if int(offs_safe[-1].item()) > 0:
                            raise ValueError("g13_gather_fc1_swiglu: active routed rows with empty x (shape[0] == 0)")
                    else:
                        raise ValueError("g13_gather_fc1_swiglu: non-empty src with empty x (shape[0] == 0)")
                two_f = int(w1_c.shape[1])
                f_out = two_f // 2 if int(act) == 0 else two_f
                return (x_c.new_empty(r, two_f) if save_h else None), x_c.new_empty(r, f_out)
            if not (torch.compiler.is_compiling() or (src_c.is_cuda and torch.cuda.is_current_stream_capturing())):
                valid_n = int(offs_safe[-1].item()) if e > 0 else 0
                if valid_n > 0:
                    active_src = src_c[:valid_n]
                    if bool(((active_src < 0) | (active_src >= s_rows)).any().item()):
                        raise ValueError(
                            f"g13_gather_fc1_swiglu: src index out of range [0, {s_rows})"
                        )
            src_c = src_c.clamp(0, s_rows - 1).contiguous()
        safe_tm = tile_map
        if isinstance(x_c, torch.Tensor) and x_c.is_cuda and r > 0 and e > 0:
            safe_tm = _resolve_safe_tile_map(tile_map, e, r, x_c.device, offs, offs_safe, trusted)
        return _original()(x_c, src_c, w1_c, offs_safe, save_h=save_h, tile_map=safe_tm, act=act)
    two_f = int(w1.shape[1])
    a = x.new_empty(r, two_f // 2)
    h = x.new_empty(r, two_f)
    if r == 0:
        return h, a
    te, ts = _resolve_safe_tile_map(tile_map, e, r, x.device, offs, offs_safe, trusted)
    ck = _launch(x, src_c, w1, offs_safe, te, ts, h, a, cfg)
    _LAST["ck"] = ck
    _record(("gmoe_fc1", getattr(ck, "hash", id(ck))), ck)
    _stat("gmoe_fc1")
    return h, a



# =============================================================================
# Patcher (process-wide module-attribute swap, refcounted, buried-safe)
# =============================================================================

_COMPILED: dict[Any, Any] = {}
G13G_STATS: dict[str, int] = {}


def get_g13g_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _COMPILED and not torch.cuda.is_current_stream_capturing():
        _COMPILED[key] = ck


def _stat(name: str) -> None:
    G13G_STATS[name] = G13G_STATS.get(name, 0) + 1


_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "orig": None, "active": False}


def _original():
    """The production function (the recorded original once installed; never our own drop-in)."""
    o = _STATE["orig"]
    if o is None:
        o = _tg.gather_fc1_swiglu
        if o is _dropin:  # pragma: no cover - only reachable if the state was cleared while installed
            raise RuntimeError("g13 gmoe fc1: original gather_fc1_swiglu not recorded")
    return o


def _dropin(x, src, w1, offs, save_h=True, tile_map=None, act=0):
    if _STATE["active"]:
        return g13_gather_fc1_swiglu(x, src, w1, offs, save_h=save_h, tile_map=tile_map, act=act)
    _stat("gmoe_fc1_passthrough")
    return _original()(x, src, w1, offs, save_h=save_h, tile_map=tile_map, act=act)


_dropin.__signature__ = inspect.signature(_tg.gather_fc1_swiglu)  # callers may probe the signature


def install_g13_gmoe_fc1(model: Any = None) -> dict[str, Any]:
    with _LOCK:
        if _STATE["refs"] == 0:
            cur = _tg.gather_fc1_swiglu
            if cur is not _dropin and (_STATE["orig"] is None or cur is _STATE["orig"]):
                _STATE["orig"] = cur
                _tg.gather_fc1_swiglu = _dropin
            # else: buried under a later wrapper that delegates to our drop-in -> re-activate in place
            _STATE["active"] = True
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "cfg": dict(DEFAULT_CFG)}


def uninstall_g13_gmoe_fc1(model: Any = None) -> dict[str, Any]:
    with _LOCK:
        if _STATE["refs"] == 0:
            return {"refs": 0}
        _STATE["refs"] -= 1
        if _STATE["refs"] > 0:
            return {"refs": _STATE["refs"]}
        _STATE["active"] = False
        if _tg.gather_fc1_swiglu is _dropin:
            _tg.gather_fc1_swiglu = _STATE["orig"]
            _STATE["orig"] = None
            return {"refs": 0, "restored": 1, "buried": 0}
        return {"refs": 0, "restored": 0, "buried": 1}


__all__ = [
    "DEFAULT_CFG",
    "G13G_STATS",
    "g13_gather_fc1_swiglu",
    "get_g13g_compiled_kernels",
    "install_g13_gmoe_fc1",
    "uninstall_g13_gmoe_fc1",
]
