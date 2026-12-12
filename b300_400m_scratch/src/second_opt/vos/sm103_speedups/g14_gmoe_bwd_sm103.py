#!/usr/bin/env python3
"""Task G14-B GO #1 + GO #2 integration: faster bit-exact GMoE routed-expert backward for the 400M H4-K4 model.

Drop-in for `g8_gmoe_gather_opt._bwd_v2_impl` (the body of the `walnut_g8::gmoe_expert_ffn_bwd_v2` custom op, looked
up as a module global at call time). On the G8 fast path (bf16 SwiGLU, `dau_impl == DAU_G8`, FP32 dW1/dW2, aligned
operands) it runs, per GMoE layer:

  1. dAu = dY[src] @ W2_e by a persistent warp-specialized Gluon tcgen05 kernel (GO #1, below) that gathers the dOg
     rows itself (no `_g4._gather2` dOg / xs copies), written as FP32 into the dH allocation, then G8's own
     `_g8_dswiglu_inplace_kernel` (unchanged; ~6.4 TB/s) -> dH, Aw, dgate partials;
  3. dW2 / dW1 by `g14_gmoe_wgrad_gather_v2_sm103` (GO #2, helper gmoe-wgrad-opt): K-grouped FP32 wgrad kernels that
     gather dY / x rows by `src` themselves with gate==0 rows zero-filled (replacing `_zero_gate_rows_` x 2 +
     `_g4_wgrad_fp32_kernel` x 2);
  4. dXs, the dX combine and dgate exactly as G8.
Everything else (fallback dtypes / dims / dau_impl / non-FP32 dW) runs the recorded original `_bwd_v2_impl`.
Bit-exact: every output (dX, dgate, dW1, dW2) is bitwise identical to G8's fast path.

GO #1 kernel (`_g14_dau32_kernel`), replaces G8's `_g8_dau32_kernel`:
  * persistent over the production 128-row tile map (te, ts); 1-warp TMA loader (W2), eight 1-warp cp.async row
    gatherers (dOg rows dY[src], 16 B per lane, rows >= offs[e] zero-filled and never stored), 1-warp tcgen05
    issuer, 4-warp epilogue; the A row tile [128, Dout] is
    SMEM-resident for all F / 128 output chunks, W2_e [64, 128] k-tiles stream through a 5-deep TMA ring, the
    accumulator is TMEM double-buffered so the stores overlap the next chunk;
  * bit-exact: the same `tcgen05.mma.cta_group::1.kind::f16` 128x128x64 recipe and k order as `_g8_dau32_kernel`
    (first k-step `use_acc=False`); FP32 stored with line-coalesced masked stores (rows < offs[e] only, G8's mask).
  Measured (GB300, R = 1,048,576, skewed top-4 routing): 0.54 ms (gather included) vs G8's dOg gather (~0.54 ms for
  the `_gather2` dOg half / `index_select`) + `_g8_dau32_kernel` (0.73 ms).
"""
from __future__ import annotations

import math

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    fence_async_shared,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tma,
)
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor


@gluon.jit
def _tile_info(p, te_ptr, ts_ptr, offs_ptr, E, R):
    e = gl.load(te_ptr + p)
    e_ok = (e >= 0) & (e < E)
    e_safe = gl.where(e_ok, e, 0)
    r0 = gl.minimum(gl.maximum(gl.load(ts_ptr + p), 0), R)
    r1 = gl.minimum(gl.maximum(gl.load(offs_ptr + e_safe), r0), R)
    return gl.where(e_ok, e, -1), r0, r1


@gluon.jit
def _loader(w_desc, ws, w_ready, w_empty, te_ptr, n_tiles, E, Dout,
            BN: gl.constexpr, BK: gl.constexpr, KSTEPS: gl.constexpr, WST: gl.constexpr, NCH: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    it = 0  # W ring counter
    for p in range(pid, n_tiles, npg):
        e = gl.load(te_ptr + p)
        if (e >= 0) & (e < E):
            wrow = e * Dout
            for c in range(NCH):
                for ki in range(KSTEPS):
                    s = it % WST
                    mbarrier.wait(w_empty.index(s), ((it // WST) & 1) ^ 1)
                    mbarrier.expect(w_ready.index(s), BK * BN * 2)
                    tma.async_load(w_desc, [wrow + ki * BK, c * BN], w_ready.index(s), ws.index(s))
                    it += 1


@gluon.jit
def _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R,
             WID: gl.constexpr, BM: gl.constexpr, BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    """One 1-warp partition per WID: rows [WID * BM/NGW, +BM/NGW) of the resident A tile are gathered
    from dY by `src` with cp.async (16 B per lane); rows at/past the expert's end or with OOB src are zero-filled."""
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    RW: gl.constexpr = BM // NGW
    ld_lay: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // BK, BK // 8], [1, 1], [1, 0])
    cols = gl.arange(0, BK, layout=gl.SliceLayout(0, ld_lay))
    ar = WID * RW + gl.arange(0, RW, layout=gl.SliceLayout(1, ld_lay))
    n = 0
    for p in range(pid, n_tiles, npg):
        e, r0, r1 = _tile_info(p, te_ptr, ts_ptr, offs_ptr, E, R)
        if e >= 0:
            rows = r0 + ar
            keep = rows < r1
            sv = gl.load(src_ptr + rows.to(gl.int64), mask=keep, other=0)
            in_a = (sv >= 0) & (sv < Sa)
            keep_a = keep & in_a
            sv_safe = gl.where(in_a, sv, 0)
            rptr = a_ptr + (sv_safe.to(gl.int64) * a_stride)[:, None]
            for ki in range(KSTEPS):
                mbarrier.wait(x_empty.index(ki), (n & 1) ^ 1)
                async_copy.async_load(xs.index(ki).slice(WID * RW, RW, dim=0), rptr + (ki * BK + cols)[None, :],
                                      mask=keep_a[:, None])
                async_copy.mbarrier_arrive(x_ready.index(ki), increment_count=False)
            n += 1


@gluon.jit
def _xg0(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM: gl.constexpr,
         BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, 0, BM, BK, KSTEPS,
             NGW)


@gluon.jit
def _xg1(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM: gl.constexpr,
         BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, 1, BM, BK, KSTEPS,
             NGW)


@gluon.jit
def _xg2(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM: gl.constexpr,
         BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, 2, BM, BK, KSTEPS,
             NGW)


@gluon.jit
def _xg3(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM: gl.constexpr,
         BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, 3, BM, BK, KSTEPS,
             NGW)


@gluon.jit
def _xg4(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM: gl.constexpr,
         BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, 4, BM, BK, KSTEPS,
             NGW)


@gluon.jit
def _xg5(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM: gl.constexpr,
         BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, 5, BM, BK, KSTEPS,
             NGW)


@gluon.jit
def _xg6(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM: gl.constexpr,
         BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, 6, BM, BK, KSTEPS,
             NGW)


@gluon.jit
def _xg7(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM: gl.constexpr,
         BK: gl.constexpr, KSTEPS: gl.constexpr, NGW: gl.constexpr):
    _xgather(a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, 7, BM, BK, KSTEPS,
             NGW)


@gluon.jit
def _mma(xs, ws, acc, x_ready, x_empty, w_ready, w_empty, acc_full, acc_empty, te_ptr, n_tiles, E,
         KSTEPS: gl.constexpr, WST: gl.constexpr, NCH: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    n = 0
    it = 0
    t = 0
    for p in range(pid, n_tiles, npg):
        e = gl.load(te_ptr + p)
        if (e >= 0) & (e < E):
            for c in range(NCH):
                a = t % 2
                mbarrier.wait(acc_empty.index(a), ((t // 2) & 1) ^ 1)
                acc_a = acc.index(a)
                for ki in range(KSTEPS):
                    mbarrier.wait(x_ready.index(ki), n & 1, pred=c == 0)
                    # A rows were written by cp.async (generic proxy): order them before the async-proxy tcgen05 read
                    fence_async_shared()
                    s = it % WST
                    mbarrier.wait(w_ready.index(s), (it // WST) & 1)
                    # same instruction recipe + k order as `_g8_dau32_kernel` (`tc_gen5_mma` 128x128x64, first
                    # k-step overwrites)
                    tcgen05_mma(xs.index(ki), ws.index(s), acc_a, use_acc=ki > 0,
                                mbarriers=[w_empty.index(s), x_empty.index(ki)],
                                mbarrier_preds=[True, c == NCH - 1])
                    it += 1
                tcgen05_commit(acc_full.index(a))
                t += 1
            n += 1


@gluon.jit
def _epilogue(acc, acc_full, acc_empty, out_ptr, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, Fdim,
              BM: gl.constexpr, BN: gl.constexpr, NCH: gl.constexpr, EPN: gl.constexpr, ST_LAY: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    lay: gl.constexpr = acc.index(0).slice(0, EPN).get_reg_layout()  # tcgen05.ld 32x32b: thread == row
    ar_r = gl.arange(0, BM, layout=gl.SliceLayout(1, ST_LAY))
    ar_c = gl.arange(0, EPN, layout=gl.SliceLayout(0, ST_LAY))
    t = 0
    for p in range(pid, n_tiles, npg):
        e, r0, r1 = _tile_info(p, te_ptr, ts_ptr, offs_ptr, E, R)
        valid = e >= 0
        rows = (r0 + ar_r).to(gl.int64)
        m2 = ((rows < r1) & valid)[:, None]  # G8's row mask (rows < offs[e], clamped <= R)
        orow = out_ptr + rows[:, None] * Fdim
        for c in range(NCH):
            a = t % 2
            mbarrier.wait(acc_full.index(a), (t // 2) & 1, pred=valid)
            acc_a = acc.index(a)
            for j in gl.static_range(BN // EPN):
                v = acc_a.slice(j * EPN, EPN).load(lay)
                if j == BN // EPN - 1:
                    gl.barrier()  # all epilogue warps' TMEM reads are complete before the single-thread release
                    mbarrier.arrive(acc_empty.index(a), pred=valid)
                cols = c * BN + j * EPN + ar_c
                gl.store(orow + cols[None, :], gl.convert_layout(v, ST_LAY), mask=m2)
            t += valid.to(gl.int32)


@gluon.jit
def _g14_dau32_kernel(w_desc, a_ptr, a_stride, Sa, src_ptr, out_ptr, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, Dout, Fdim,
                      BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, KSTEPS: gl.constexpr,
                      WST: gl.constexpr, NCH: gl.constexpr, EPN: gl.constexpr, ST_LAY: gl.constexpr,
                      NGW: gl.constexpr, GW_REGS: gl.constexpr,
                      LOAD_REGS: gl.constexpr, MMA_REGS: gl.constexpr):
    xs = gl.allocate_shared_memory(gl.bfloat16, [KSTEPS, BM, BK], gl.NVMMASharedLayout.get_default_for(
        [BM, BK], gl.bfloat16))
    ws = gl.allocate_shared_memory(gl.bfloat16, [WST, BK, BN], w_desc.layout)
    x_ready = gl.allocate_shared_memory(gl.int64, [KSTEPS, 1], mbarrier.MBarrierLayout())
    x_empty = gl.allocate_shared_memory(gl.int64, [KSTEPS, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(KSTEPS):
        mbarrier.init(x_ready.index(i), count=32 * NGW)  # one cp.async arrive per gather lane
        mbarrier.init(x_empty.index(i), count=1)
    w_ready = gl.allocate_shared_memory(gl.int64, [WST, 1], mbarrier.MBarrierLayout())
    w_empty = gl.allocate_shared_memory(gl.int64, [WST, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(WST):
        mbarrier.init(w_ready.index(s), count=1)
        mbarrier.init(w_empty.index(s), count=1)
    acc_full = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    acc_empty = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(acc_full.index(i), count=1)
        mbarrier.init(acc_empty.index(i), count=1)
    tl_acc: gl.constexpr = TensorMemoryLayout([BM, BN], col_stride=1)
    acc = allocate_tensor_memory(gl.float32, [2, BM, BN], tl_acc)
    gl.warp_specialize(
        [
            (_epilogue, (acc, acc_full, acc_empty, out_ptr, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, Fdim, BM, BN, NCH,
                         EPN, ST_LAY)),
            (_loader, (w_desc, ws, w_ready, w_empty, te_ptr, n_tiles, E, Dout, BN, BK, KSTEPS, WST, NCH)),
            (_xg0, (a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM, BK, KSTEPS,
                    NGW)),
            (_xg1, (a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM, BK, KSTEPS,
                    NGW)),
            (_xg2, (a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM, BK, KSTEPS,
                    NGW)),
            (_xg3, (a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM, BK, KSTEPS,
                    NGW)),
            (_xg4, (a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM, BK, KSTEPS,
                    NGW)),
            (_xg5, (a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM, BK, KSTEPS,
                    NGW)),
            (_xg6, (a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM, BK, KSTEPS,
                    NGW)),
            (_xg7, (a_ptr, a_stride, Sa, src_ptr, xs, x_ready, x_empty, te_ptr, ts_ptr, offs_ptr, n_tiles, E, R, BM, BK, KSTEPS,
                    NGW)),
            (_mma, (xs, ws, acc, x_ready, x_empty, w_ready, w_empty, acc_full, acc_empty, te_ptr, n_tiles, E,
                    KSTEPS, WST, NCH)),
        ],
        worker_num_warps=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        worker_num_regs=[LOAD_REGS, GW_REGS, GW_REGS, GW_REGS, GW_REGS, GW_REGS, GW_REGS, GW_REGS, GW_REGS, MMA_REGS],
    )
    for i in gl.static_range(KSTEPS):
        mbarrier.invalidate(x_ready.index(i))
        mbarrier.invalidate(x_empty.index(i))
    for s in gl.static_range(WST):
        mbarrier.invalidate(w_ready.index(s))
        mbarrier.invalidate(w_empty.index(s))
    for i in gl.static_range(2):
        mbarrier.invalidate(acc_full.index(i))
        mbarrier.invalidate(acc_empty.index(i))


def line_layout_f32(epn: int, nw: int) -> gl.DistributedLinearLayout:
    """[128, epn] fp32 store layout: 4 contiguous fp32 (16 B) per register pair, lanes along the row (epn=32: 8 lanes
    x 16 B = one 128 B line), remaining lanes / warps / registers tile the rows."""
    cb = int(math.log2(epn))
    reg_c = [[0, 1], [0, 2]]
    lane_c = [[0, 1 << i] for i in range(2, cb)]
    n_lane_r = 5 - len(lane_c)
    rbits = [1 << i for i in range(7)]
    lane_r = [[r, 0] for r in rbits[:n_lane_r]]
    nwb = nw.bit_length() - 1
    warp_r = [[r, 0] for r in rbits[n_lane_r:n_lane_r + nwb]]
    reg_r = [[r, 0] for r in rbits[n_lane_r + nwb:]]
    return gl.DistributedLinearLayout(reg_bases=reg_c + reg_r, lane_bases=lane_c + lane_r, warp_bases=warp_r,
                                      block_bases=[], shape=[128, epn])


DAU_CFG = dict(BN=128, BK=64, WST=5, EPN=32, EPI_WARPS=4, NGW=8, GW_REGS=56, LOAD_REGS=40, MMA_REGS=40)  # NGW fixed: 8 partitions
_SM: dict[int, int] = {}


def _num_sms(dev: torch.device) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM:
        _SM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SM[i]


def launch_dau32(a, w2, offs, tm, out32, src, cfg=None, nsm=None, warmup=False):
    """out32 [R, F] fp32 (rows < offs[e] of each tile written) = a[src[rows]] @ W2_e, the A rows gathered in-kernel
    from a [S, Dout] (row stride a.stride(0), unit column stride) by cp.async."""
    cfg = cfg or DAU_CFG
    e, dout, f = (int(v) for v in w2.shape)
    BM, BN, BK = 128, cfg["BN"], cfg["BK"]
    te, ts = tm
    lay_w = gl.NVMMASharedLayout.get_default_for([BK, BN], gl.bfloat16)
    w_desc = TensorDescriptor.from_tensor(w2.view(e * dout, f), [BK, BN], lay_w)
    n_tiles = int(te.numel())
    sa = int(a.shape[0])
    r = int(out32.shape[0])
    grid = (min(n_tiles, nsm or (160 if warmup else _num_sms(a.device))),)
    args = (w_desc, a, a.stride(0), sa, src, out32, te, ts, offs, n_tiles, e, r, dout, f)
    kw = dict(BM=BM, BN=BN, BK=BK, KSTEPS=dout // BK, WST=cfg["WST"], NCH=f // BN, EPN=cfg["EPN"],
              ST_LAY=line_layout_f32(cfg["EPN"], cfg["EPI_WARPS"]), NGW=8, GW_REGS=cfg["GW_REGS"],
              LOAD_REGS=cfg["LOAD_REGS"], MMA_REGS=cfg["MMA_REGS"], num_warps=cfg["EPI_WARPS"])
    if warmup:
        return _g14_dau32_kernel.warmup(*args, grid=grid, **kw)
    return _g14_dau32_kernel[grid](*args, **kw)


# =============================================================================
# Integrated backward (drop-in for g8_gmoe_gather_opt._bwd_v2_impl) + patcher
# =============================================================================

import inspect  # noqa: E402
import threading  # noqa: E402
from typing import Any  # noqa: E402

import triton  # noqa: E402

from second_opt.vos.sm103_speedups import g8_gmoe_gather_opt as _g8  # noqa: E402
from second_opt.vos.sm103_speedups import g14_gmoe_wgrad_gather_v2_sm103 as _g14w  # noqa: E402

G14B_STATS: dict[str, int] = {}
_COMPILED: dict[Any, Any] = {}


def _stat(name: str) -> None:
    G14B_STATS[name] = G14B_STATS.get(name, 0) + 1


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _COMPILED and not torch.cuda.is_current_stream_capturing():
        _COMPILED[key] = ck


def get_g14b_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def dau32_supported(dog: torch.Tensor, w2: torch.Tensor, cfg=None) -> bool:
    """dog: the dY [S, Dout] the rows are gathered from."""
    c = cfg or DAU_CFG
    if not (dog.is_cuda and dog.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16 and dog.dim() == 2
            and w2.dim() == 3 and dog.is_contiguous() and w2.is_contiguous()):
        return False
    if torch.cuda.get_device_capability(dog.device)[0] != 10:
        return False
    e, dout, f = (int(v) for v in w2.shape)
    if int(dog.shape[1]) != dout or dout % c["BK"] or f % c["BN"] or dout // c["BK"] > 8 or dout < c["BK"]:
        return False
    if dog.data_ptr() % 16 or w2.data_ptr() % 16 or int(dog.shape[0]) >= 2 ** 31 - 1 or e * dout >= 2 ** 31:
        return False
    return True


def g14_dau_dswiglu(dy, src, w2, offs, tm, h, gate_r):
    """== g8_dau_dswiglu(dy[src], w2, offs, tm, h, gate_r) (same outputs / bits): Gluon dAu with the dOg rows dY[src]
    gathered in-kernel (FP32 into the dH bytes) + G8's dSwiGLU kernel."""
    r = int(src.numel())
    e, dout, f = (int(v) for v in w2.shape)
    dh = torch.empty_like(h, memory_format=torch.contiguous_format)
    aw = h.new_empty(r, f)
    if r == 0:
        return dh, aw, torch.zeros(0, device=h.device, dtype=torch.float32)
    d32 = dh.view(torch.float32)  # [R, F] fp32 aliasing the dH bytes (exactly like G8)
    ck = launch_dau32(dy, w2, offs, tm, d32, src)
    _record(("dau32", getattr(ck, "hash", id(ck))), ck)
    br, bf = _g8._EPI_CFG["BLOCK_R"], _g8._EPI_CFG["BLOCK_F"]
    n64 = f // 64
    dgp = torch.zeros(r, n64, device=h.device, dtype=torch.float32)  # rows >= offs[-1] (sentinel) stay 0
    _g8._g8_dswiglu_inplace_kernel[(triton.cdiv(r, br),)](h, dh, gate_r, aw, dgp, offs, e, f, n64,
                                                           BLOCK_R=br, BLOCK_F=bf, NF=f // bf,
                                                           num_warps=_g8._EPI_CFG["num_warps"])
    return dh, aw, dgp.sum(1)  # same 64-column partials + same torch reduction as G8 / production


def _fast_g14(dout, x, gate, w1_c, w2_c, h, src, k, act, dau_impl, dw1_fp32, dw2_fp32, gate_r) -> bool:
    if not (dau_impl == _g8.DAU_G8 and dw1_fp32 and dw2_fp32 and act == 0 and gate.dtype != torch.float64):
        return False
    if not (_g8._fast_ok(x, w1_c, w2_c, act, k) and _g8._aligned(x, w1_c, w2_c, h)):
        return False
    e = int(w1_c.shape[0])
    if not (src.dtype == torch.int32 and src.is_contiguous()):
        return False
    if not dau32_supported(dout, w2_c):  # gathered from dY: same dtype / width
        return False
    if int(src.numel()) >= 2 ** 31 - 1 or int(dout.shape[0]) * int(dout.shape[1]) >= 2 ** 62:
        return False
    return True


def g14_bwd_v2_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32,
                    dw2_fp32):
    s = int(dout.shape[0])
    e = int(w1_c.shape[0])
    dout = dout.to(x.dtype).contiguous()
    if gate.dtype == torch.float64:
        _stat("bwd_fallback")
        return _original()(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32,
                           dw2_fp32)
    gflat = gate.reshape(-1).contiguous()
    r_tot = int(gflat.numel())
    perm = (src.long().clamp(0, max(s - 1, 0)) * int(k) + slot.long().clamp(0, max(int(k) - 1, 0))).clamp(
        0, max(r_tot - 1, 0)
    )
    gate_r = gflat.index_select(0, perm).float().contiguous() if r_tot > 0 else gflat.new_empty((0,), dtype=torch.float32)
    if not _fast_g14(dout, x, gate, w1_c, w2_c, h, src, k, act, dau_impl, dw1_fp32, dw2_fp32, gate_r) or not (
            _g14w.supported_dw2(dout, src, gate_r, h[:, : w2_c.shape[2]], offs, e)
            and _g14w.supported_dw1(h, x, src, gate_r, offs, e)):
        _stat("bwd_fallback")
        return _original()(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32,
                           dw2_fp32)
    # UNMASKED dOg = dY[src] (dAu / dgate see raw dY rows, like G8), gathered inside the dAu kernel
    dh, aw, dgate_r = g14_dau_dswiglu(dout, src, w2_c, offs, (te, ts), h, gate_r)
    # [CF-2] `_g8_dswiglu_inplace_kernel` already propagates active non-finites; only `gate_r == 0` rows need post-W2 refinement.
    _g8._g4.refine_zero_gate_dgate_(dgate_r, h, w2_c, dout, src, offs, gate_r, act, check_active_nonfinite=False)
    order = _g14w._lpt_order(offs, int(h.shape[0]))
    # NaN/Inf-safe dW: gate==0 rows of the gathered operand are zero-filled in-kernel (== `_zero_gate_rows_`)
    dw2 = _g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e, order=order, _trusted_order=True)
    del aw
    dw1 = _g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e, order=order, _trusted_order=True)
    dxs = _g8._g4._gmm_rows(dh, w1_c, offs)
    dx = _g8.g8_combine(dxs, inv, gflat, s, int(k), x.dtype, offs, gate_mask_only=True)
    inv_l = inv.long()
    if dgate_r.shape[0] > 0:
        dg = dgate_r.index_select(0, inv_l.clamp(0, int(dgate_r.shape[0]) - 1))
    else:
        dg = dgate_r.new_zeros(inv_l.shape)
    if e > 0:
        dg = torch.where((inv_l >= 0) & (inv_l < offs[-1].long()), dg, torch.zeros_like(dg))
    _stat("bwd_g14")
    return dx, dg.view(s, int(k)).to(gate.dtype), dw1, dw2


_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "orig": None, "true_orig": None, "active": False}


def _original():
    o = _STATE["orig"] if _STATE["orig"] is not None else _STATE["true_orig"]
    if o is None:
        o = _g8._bwd_v2_impl
        if o is _dropin:  # pragma: no cover
            raise RuntimeError("g14 gmoe bwd: original _bwd_v2_impl not recorded")
    return o


def _dropin(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32):
    if _STATE["active"]:
        return g14_bwd_v2_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl,
                               dw1_fp32, dw2_fp32)
    _stat("bwd_passthrough")
    return _original()(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32,
                       dw2_fp32)


_dropin.__signature__ = inspect.signature(_g8._bwd_v2_impl)


def install_g14_gmoe_bwd(model: Any = None) -> dict[str, Any]:
    with _LOCK:
        if _STATE["refs"] == 0:
            cur = _g8._bwd_v2_impl
            if cur is not _dropin and (_STATE["orig"] is None or cur is _STATE["orig"]):
                if _STATE["true_orig"] is None:
                    _STATE["true_orig"] = cur
                _STATE["orig"] = cur
                _g8._bwd_v2_impl = _dropin
            _STATE["active"] = True
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"]}


def uninstall_g14_gmoe_bwd(model: Any = None) -> dict[str, Any]:
    with _LOCK:
        if _STATE["refs"] == 0:
            return {"refs": 0}
        _STATE["refs"] -= 1
        if _STATE["refs"] > 0:
            return {"refs": _STATE["refs"]}
        _STATE["active"] = False
        if _g8._bwd_v2_impl is _dropin:
            _g8._bwd_v2_impl = _STATE["orig"]
            _STATE["orig"] = None
            return {"refs": 0, "restored": 1, "buried": 0}
        return {"refs": 0, "restored": 0, "buried": 1}


__all__ = [
    "DAU_CFG",
    "G14B_STATS",
    "dau32_supported",
    "g14_bwd_v2_impl",
    "g14_dau_dswiglu",
    "get_g14b_compiled_kernels",
    "install_g14_gmoe_bwd",
    "launch_dau32",
    "uninstall_g14_gmoe_bwd",
]
