"""G45-PR2E-ACV-1024-NoSpill-SM103 v1.

Specialized ACV Q2 replay for the 64 by 64 patch grid. Install before
regional compile. Both eager and compiled calls keep the PR-2E custom ops,
allocator, column kernels, prepass and deterministic frame reduction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl

_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2e_src/src"
_WORK = _ROOT / "cache/tmp_g45"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g45_pr2e_acv_1024_nospill_gb300_bench.json"
_WAVE = "G45-PR2E-ACV-1024-NoSpill-SM103"
_VERSION = "v1"

if not __package__:
    sys.path.insert(0, str(_MODULE.parents[2]))
if __name__ == "__main__":
    sys.path.insert(0, str(_SRC))

from second_opt.vos import corr_kernels as ck
from gb300_speedup_lab.walnut_h4k4_lab import (
    g42_pr2e_acv_and_mfbank_1024_sm103 as g42,
    ptx_barrier_scan,
)

_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _descriptors(ptr, rows: tl.constexpr, block: tl.constexpr):
    lo = tl.make_tensor_descriptor(ptr, [rows, 192], [192, 1], [block, 128])
    hi = tl.make_tensor_descriptor(ptr, [rows, 192], [192, 1], [block, 64])
    return lo, hi


@triton.jit
def _product(a, b):
    acc = tl.dot(a[0], tl.trans(b[0]))
    return tl.dot(a[1], tl.trans(b[1]), acc=acc)


@triton.jit
def _write(ptr, rows, lo, hi):
    tl.store(ptr + rows[:, None] * 192 + tl.arange(0, 128)[None, :], lo)
    tl.store(ptr + rows[:, None] * 192 + 128 + tl.arange(0, 64)[None, :], hi)


@triton.jit
def _mul(x, y):
    # Keep the rounding point before a subsequent subtraction or addition.
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
                                     dtype=tl.float32, is_pure=True, pack=1, args=[x, y])


@triton.jit
def _winner(scores, valid, best, index, start):
    value, where = tl.max(tl.where(valid[None, :], scores, -1e20), 1,
                          return_indices=True, return_indices_tie_break_left=True)
    update = (value > best) & (value > -1e19)
    return tl.where(update, value, best), tl.where(update, start + where, index)


@triton.jit
def _g45_fwd_kernel(
    q_ptr, k_ptr, m0_ptr, fg_u8_ptr, hfg_u8_ptr, hbg_u8_ptr, coords_ptr,
    dust_ptr, scale_ptr, col_ptr, pw_ptr, fw_ptr, raw_ptr, ufg_ptr, sf_ptr,
    sb_ptr, pd_ptr, pc_ptr, lse_ptr, lf_ptr, fi_idx_ptr, bi_idx_ptr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    bt = tl.program_id(1)
    batch = bt // 16
    q0 = bt * 4096 + tl.program_id(0) * BLOCK_Q
    qd = _descriptors(q_ptr, 131072, BLOCK_Q)
    kd = _descriptors(k_ptr, 8192, BLOCK_K)
    q = qd[0].load([q0, 0]), qd[1].load([q0, 128])
    scale = tl.load(scale_ptr) * _LOG2E
    dust = tl.load(dust_ptr) * _LOG2E

    # Contiguous metadata tiles stage through shared memory. Holding the
    # strided global gathers across the two argmax reductions spills even
    # with a one-stage K loop. Each descriptor row covers exactly 64 keys.
    coords_d = tl.make_tensor_descriptor(coords_ptr, [64, 128], [128, 1], [1, 128])
    mask_d = tl.make_tensor_descriptor(m0_ptr, [128, 128], [128, 1], [1, 128])
    fg_d = tl.make_tensor_descriptor(fg_u8_ptr, [128, 64], [64, 1], [1, 64])
    zero = tl.full((BLOCK_Q,), 0., tl.float32)
    mx = tl.full((BLOCK_Q,), dust, tl.float32)
    z = tl.full((BLOCK_Q,), 1., tl.float32)
    fmx = tl.full((BLOCK_Q,), -1e20, tl.float32)
    sf, sb = fmx, fmx
    fi = tl.full((BLOCK_Q,), -1, tl.int32)
    bi = fi
    p0, p1, y, x, cycle = zero, zero, zero, zero, zero
    fz, fy, fx = zero, zero, zero
    warp0 = tl.full((BLOCK_Q, 128), 0., tl.float32)
    warp1 = tl.full((BLOCK_Q, 64), 0., tl.float32)

    for start in range(0, 4096, BLOCK_K):
        base = batch * 4096 + start
        k = kd[0].load([base, 0]), kd[1].load([base, 128])
        s = _product(q, k)
        j = start + tl.arange(0, BLOCK_K)
        fg = tl.reshape(fg_d.load([base // 64, 0]), (64,)) != 0
        sf, fi = _winner(s, fg, sf, fi, start)
        sb, bi = _winner(s, ~fg, sb, bi, start)
        logits = _mul(s, scale)
        new = tl.maximum(mx, tl.max(logits, 1))
        a = tl.exp2(mx - new)
        p = tl.exp2(logits - new[:, None])
        z = z * a + tl.sum(p, 1)
        mx = new
        prob = p.to(tl.bfloat16)
        warp0 = tl.dot(prob, k[0], acc=warp0 * a[:, None])
        warp1 = tl.dot(prob, k[1], acc=warp1 * a[:, None])
        reverse = tl.exp2(logits - tl.load(col_ptr + bt * 4096 + j)[None, :])
        cycle = cycle * a + tl.sum(p * reverse, 1)
        m0, m1 = tl.split(tl.reshape(mask_d.load([base // 64, 0]), (64, 2)))
        p0 = p0 * a + tl.sum(p * m0[None, :], 1)
        p1 = p1 * a + tl.sum(p * m1[None, :], 1)
        cy, cx = tl.split(tl.reshape(coords_d.load([start // 64, 0]), (64, 2)))
        y = y * a + tl.sum(p * cy[None, :], 1)
        x = x * a + tl.sum(p * cx[None, :], 1)
        masked = tl.where(fg[None, :], logits, -1e20)
        fnew = tl.maximum(fmx, tl.max(masked, 1))
        fa = tl.exp2(fmx - fnew)
        fp = tl.where(fg[None, :], tl.exp2(masked - fnew[:, None]), 0.)
        fz = fz * fa + tl.sum(fp, 1)
        fy = fy * fa + tl.sum(fp * cy[None, :], 1)
        fx = fx * fa + tl.sum(fp * cx[None, :], 1)
        fmx = fnew

    i = q0 + tl.arange(0, BLOCK_Q)
    hf = tl.load(hfg_u8_ptr + batch) != 0
    hb = tl.load(hbg_u8_ptr + batch) != 0
    inv = 1. / tl.maximum(z, 1e-30)
    finv = 1. / tl.maximum(fz, 1e-30)
    lse = mx + tl.log2(tl.maximum(z, 1e-30))
    tl.store(lse_ptr + i, lse)
    tl.store(lf_ptr + i, fmx + tl.log2(tl.maximum(fz, 1e-30)))
    tl.store(pd_ptr + i, tl.exp2(dust - lse))
    tl.store(pc_ptr + i, cycle * inv)
    tl.store(pw_ptr + 2 * i, p0 * inv)
    tl.store(pw_ptr + 2 * i + 1, p1 * inv)
    tl.store(raw_ptr + 2 * i, y * inv)
    tl.store(raw_ptr + 2 * i + 1, x * inv)
    tl.store(ufg_ptr + 2 * i, tl.where(hf, fy * finv, 0.))
    tl.store(ufg_ptr + 2 * i + 1, tl.where(hf, fx * finv, 0.))
    tl.store(sf_ptr + i, tl.where(hf & (fi >= 0), sf, 0.))
    tl.store(sb_ptr + i, tl.where(hb & (bi >= 0), sb, 0.))
    tl.store(fi_idx_ptr + i, tl.where(hf, fi, -1))
    tl.store(bi_idx_ptr + i, tl.where(hb, bi, -1))
    _write(fw_ptr, i, warp0 * inv[:, None], warp1 * inv[:, None])


@triton.jit
def _replay(
    s, da, i, j, batch, bt, scale, m0_ptr, fg_u8_ptr, coords_ptr,
    lse_ptr, lf_ptr, col_ptr, fi_idx_ptr, bi_idx_ptr, row_ptr, fr_ptr, dc_ptr,
    dp_ptr, du_ptr, df_ptr, dsf_ptr, dsb_ptr, dcy_ptr, hf, hb, DK: tl.constexpr,
):
    col = batch * 4096 + j
    cj = bt * 4096 + j
    scale2 = scale * _LOG2E
    a = tl.exp2(tl.fma(s, scale2, -tl.load(lse_ptr + i)[:, None]))
    logits = _mul(s, scale2)
    if DK:
        rev = tl.exp2(logits - tl.load(col_ptr + cj)[None, :])
    else:
        rev = tl.exp2(tl.fma(s, scale2, -tl.load(col_ptr + cj)[None, :]))

    p0 = tl.load(dp_ptr + 2 * i)
    p1 = tl.load(dp_ptr + 2 * i + 1)
    m0 = tl.load(m0_ptr + 2 * col)
    m1 = tl.load(m0_ptr + 2 * col + 1)
    # PR-2E vectorizes adjacent keys into f32x2. The rounded product is
    # channel zero on even keys and channel one on odd keys, for both
    # two-channel projections. A uniform FMA changes the BF16 gradients.
    even = ((j & 1) == 0)[None, :]
    bias = tl.where(even,
                    tl.fma(p1[:, None], m1[None, :], p0[:, None] * m0[None, :]),
                    tl.fma(p0[:, None], m0[None, :], p1[:, None] * m1[None, :]))
    y = tl.load(coords_ptr + 2 * j)
    x = tl.load(coords_ptr + 2 * j + 1)
    bias = tl.fma(tl.load(du_ptr + 2 * i)[:, None], y[None, :], bias)
    bias = tl.fma(tl.load(du_ptr + 2 * i + 1)[:, None], x[None, :], bias)
    dpc = tl.load(dcy_ptr + i)
    da = tl.fma(dpc[:, None], rev, da + bias)
    grad = tl.fma(rev, tl.fma(a, dpc[:, None], -tl.load(dc_ptr + cj)[None, :]),
                  a * (da - tl.load(row_ptr + i)[:, None]))

    fy = tl.load(df_ptr + 2 * i)
    fx = tl.load(df_ptr + 2 * i + 1)
    fg_bias = tl.where(even,
                       tl.fma(fx[:, None], x[None, :], fy[:, None] * y[None, :]),
                       tl.fma(fy[:, None], y[None, :], fx[:, None] * x[None, :]))
    fg = (tl.load(fg_u8_ptr + col) != 0) & hf
    lf = tl.load(lf_ptr + i)
    # dK reuses the rounded logits for column and foreground replay.
    # dQ contracts both differences into FMAs on this toolchain.
    if DK:
        arg = logits - lf[:, None]
    else:
        arg = tl.fma(s, scale2, -lf[:, None])
    af = tl.where(fg[None, :], tl.exp2(arg), 0.)
    grad = tl.fma(af, fg_bias - tl.load(fr_ptr + i)[:, None], grad)

    fg_term = tl.where(j[None, :] == tl.load(fi_idx_ptr + i)[:, None],
                       tl.where(hf, tl.load(dsf_ptr + i), 0.)[:, None], 0.)
    bg_term = tl.where(j[None, :] == tl.load(bi_idx_ptr + i)[:, None],
                       tl.where(hb, tl.load(dsb_ptr + i), 0.)[:, None], 0.)
    if DK:
        ds = tl.fma(grad, scale, fg_term)
    else:
        ds = _mul(grad, scale) + fg_term
    return (ds + bg_term).to(tl.bfloat16), grad, a


@triton.jit
def _g45_dq_kernel(
    q_ptr, k_ptr, m0_ptr, fg_u8_ptr, hfg_u8_ptr, hbg_u8_ptr, coords_ptr, scale_ptr,
    lse_ptr, lf_ptr, col_ptr, fi_idx_ptr, bi_idx_ptr, row_ptr, fr_ptr, dc_ptr,
    dp_ptr, dfw_ptr, du_ptr, df_ptr, dsf_ptr, dsb_ptr, dcy_ptr, dq_ptr, dscale_ptr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    bt = tl.program_id(1)
    batch = bt // 16
    q0 = bt * 4096 + tl.program_id(0) * BLOCK_Q
    i = q0 + tl.arange(0, BLOCK_Q)
    qd = _descriptors(q_ptr, 131072, BLOCK_Q)
    fd = _descriptors(dfw_ptr, 131072, BLOCK_Q)
    kd = _descriptors(k_ptr, 8192, BLOCK_K)
    q = qd[0].load([q0, 0]), qd[1].load([q0, 128])
    df = fd[0].load([q0, 0]), fd[1].load([q0, 128])
    scale = tl.load(scale_ptr)
    hf = tl.load(hfg_u8_ptr + batch) != 0
    hb = tl.load(hbg_u8_ptr + batch) != 0
    dq0 = tl.full((BLOCK_Q, 128), 0., tl.float32)
    dq1 = tl.full((BLOCK_Q, 64), 0., tl.float32)
    partial = 0.
    for start in range(0, 4096, BLOCK_K):
        base = batch * 4096 + start
        k = kd[0].load([base, 0]), kd[1].load([base, 128])
        s = _product(q, k)
        da = _product(df, k)
        j = start + tl.arange(0, BLOCK_K)
        ds, grad, _ = _replay(
            s, da, i, j, batch, bt, scale, m0_ptr, fg_u8_ptr, coords_ptr,
            lse_ptr, lf_ptr, col_ptr, fi_idx_ptr, bi_idx_ptr, row_ptr, fr_ptr, dc_ptr,
            dp_ptr, du_ptr, df_ptr, dsf_ptr, dsb_ptr, dcy_ptr, hf, hb, False,
        )
        # Reproduce the four-warp f32x2 tree on eight warps. Fold even
        # and odd products within each half-row, then the halves, then
        # the four groups of sixteen rows. A flat reduction drifts.
        v = tl.reshape(_mul(grad, s), (64, 2, 16, 2))
        r = tl.sum(tl.sum(tl.sum(v, 2), 2), 1)
        partial += tl.sum(tl.sum(tl.reshape(r, (4, 16)), 1), 0)
        dq0 = tl.dot(ds, k[0], acc=dq0)
        dq1 = tl.dot(ds, k[1], acc=dq1)
    _write(dq_ptr, i, dq0, dq1)
    tl.store(dscale_ptr + bt * (4096 // BLOCK_Q) + tl.program_id(0), partial)


@triton.jit
def _g45_dk_kernel(
    q_ptr, k_ptr, m0_ptr, fg_u8_ptr, hfg_u8_ptr, hbg_u8_ptr, coords_ptr, scale_ptr,
    lse_ptr, lf_ptr, col_ptr, fi_idx_ptr, bi_idx_ptr, row_ptr, fr_ptr, dc_ptr,
    dp_ptr, dfw_ptr, du_ptr, df_ptr, dsf_ptr, dsb_ptr, dcy_ptr, dk_bt_ptr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    bt = tl.program_id(1)
    batch = bt // 16
    start = tl.program_id(0) * BLOCK_K
    base = batch * 4096 + start
    j = start + tl.arange(0, BLOCK_K)
    qd = _descriptors(q_ptr, 131072, BLOCK_Q)
    fd = _descriptors(dfw_ptr, 131072, BLOCK_Q)
    kd = _descriptors(k_ptr, 8192, BLOCK_K)
    k = kd[0].load([base, 0]), kd[1].load([base, 128])
    scale = tl.load(scale_ptr)
    hf = tl.load(hfg_u8_ptr + batch) != 0
    hb = tl.load(hbg_u8_ptr + batch) != 0
    dk0 = tl.full((BLOCK_K, 128), 0., tl.float32)
    dk1 = tl.full((BLOCK_K, 64), 0., tl.float32)
    for offset in range(0, 4096, BLOCK_Q):
        q0 = bt * 4096 + offset
        i = q0 + tl.arange(0, BLOCK_Q)
        q = qd[0].load([q0, 0]), qd[1].load([q0, 128])
        df = fd[0].load([q0, 0]), fd[1].load([q0, 128])
        # Put the 128 keys on the M axis so both score products use
        # tcgen05. Keep the two updates interleaved per 32 queries.
        s = tl.trans(_product(k, q))
        da = tl.trans(_product(k, df))
        ds, _, a = _replay(
            s, da, i, j, batch, bt, scale, m0_ptr, fg_u8_ptr, coords_ptr,
            lse_ptr, lf_ptr, col_ptr, fi_idx_ptr, bi_idx_ptr, row_ptr, fr_ptr, dc_ptr,
            dp_ptr, du_ptr, df_ptr, dsf_ptr, dsb_ptr, dcy_ptr, hf, hb, True,
        )
        at = tl.trans(a).to(tl.bfloat16)
        dk0 = tl.dot(at, df[0], acc=dk0)
        dk1 = tl.dot(at, df[1], acc=dk1)
        dk0 = tl.dot(tl.trans(ds), q[0], acc=dk0)
        dk1 = tl.dot(tl.trans(ds), q[1], acc=dk1)
    _write(dk_bt_ptr, bt * 4096 + j, dk0, dk1)


# The original functions have already made contiguous copies, resolved dtypes
# and selected the tile. Guard the actual kernel ABI, including output buffers.
_SHAPE = (2, 16, 4096, 192)
_ROW = _SHAPE[:-1]
_PAIR = (*_ROW, 2)
_B, _F, _I, _U = torch.bfloat16, torch.float32, torch.int32, torch.uint8
_R, _P, _S, _IDX = (_ROW, _F), (_PAIR, _F), ((1,), _F), (_ROW, _I)
_Q, _K = (_SHAPE, _B), ((2, 4096, 192), _B)
_INPUTS = (_Q, _K, ((2, 4096, 2), _F), ((2, 4096), _U), ((2,), _U),
           ((2,), _U), ((4096, 2), _F))
_REPLAY = (*_INPUTS, _S, _R, _R, _R, _IDX, _IDX, _R, _R, _R, _P, _Q, _P, _P, _R, _R, _R)
_LAYOUTS = {
    "fwd": (*_INPUTS, _S, _S, _R, _P, _Q, _P, _P, _R, _R, _R, _R, _R, _R, _IDX, _IDX),
    "dq": (*_REPLAY, _Q, ((32, 64), _F)),
    "dk": (*_REPLAY, (_SHAPE, _F)),
    "lse_col": (_Q, _K, _S, _R),
    "dcol_pre": (_Q, _K, _S, _R, _R, _R, _R),
}
_DIMS = (2, 32, 16, 4096, 192)
_SLOTS = dict(fwd="_acv_q2_fwd_kernel", dq="_acv_q2_bwd_dq_kernel",
              dk="_acv_q2_bwd_dk_tsplit_kernel", lse_col="_acv_q2_lse_col_kernel",
              dcol_pre="_acv_q2_dcol_pre_kernel")
_NATIVE = {k: getattr(ck, slot, None) for k, slot in _SLOTS.items()}
_FAST = dict(fwd=_g45_fwd_kernel, dq=_g45_dq_kernel, dk=_g45_dk_kernel)
_SCHEDULE = dict(fwd=(64, 64, 4, 1), dq=(64, 64, 8, 2), dk=(32, 128, 4, 3))
_lock = threading.RLock()
_installed = {}


def _launch(key, fast):
    if fast:
        q, k, warps, stages = _SCHEDULE[key]
        return dict(BLOCK_Q=q, BLOCK_K=k), dict(num_warps=warps, num_stages=stages)
    tile = dict(BLOCK_Q=32 if key == "dk" else 64, BLOCK_K=64,
                C0=128, C1=64, USE_TMA=True, PREC="tf32")
    if key in _FAST:
        tile.update(COMPUTE_F_WARP=True, USE_CYCLE=True)
    if key == "fwd":
        tile.update(HAS_DUSTBIN=True)
    return tile, dict(num_warps=4, num_stages=1 if key in ("dq", "dk") else 2)


def _eligible(key, args):
    layout = _LAYOUTS[key]
    if len(args) != len(layout) + 5 or type(args[0]) not in (torch.Tensor, torch.nn.Parameter):
        return False
    device = args[0].device
    if (device.type != "cuda" or not triton.knobs.language.default_fp_fusion
            or any(type(i) is not int for i in args[-5:])
            or args[-5:] != _DIMS or torch.cuda.get_device_capability(device) != (10, 3)):
        return False
    for t, (shape, dtype) in zip(args, layout):
        if (type(t) not in (torch.Tensor, torch.nn.Parameter) or t.device != device
                or t.dtype != dtype or t.layout != torch.strided or t.shape != shape
                or not t.is_contiguous() or t.is_neg() or t.is_conj() or t._is_zerotensor()
                or not t.data_ptr() or t.data_ptr() % 16):
            return False
    return True


class _Dispatch:
    def __init__(self, key):
        self.key = key
        self.original = _NATIVE[key]
        params, native_opts = _launch(key, False)
        self.expected = dict(params, **native_opts)
        tile, opts = _launch(key, True)
        self.opts = dict(tile, **opts)
        extent = tile["BLOCK_K" if key == "dk" else "BLOCK_Q"]
        self.launch = _FAST[key][4096 // extent, 32]
        self.hits = 0
        self.ptx = None

    def __getitem__(self, grid):
        original = self.original[grid]

        def run(*args, **kwargs):
            if (_installed.get(self.key) is not self or grid != (64, 32)
                    or kwargs != self.expected or not _eligible(self.key, args)):
                return original(*args, **kwargs)
            with torch.cuda.device(args[0].device):
                result = self.launch(*args[:-5], **self.opts)
            if self.ptx is None:
                self.ptx = _ptx_hash(result)
            self.hits += 1
            return result

        return run


def g45_status():
    with _lock:
        counts = {k: _installed[k].hits if k in _installed else 0 for k in _FAST}
        active = bool(_installed) and all(getattr(ck, _SLOTS[k], None) is disp
                                          for k, disp in _installed.items())
        return dict(wave=_WAVE, version=_VERSION, installed=bool(_installed),
                    active=active, hits=sum(counts.values()), kernel_hits=counts)


def install_g45_pr2e_acv_1024_nospill_sm103(model=None):
    """Install just the three ACV launchers, leaving the loss/corr pack in place."""
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("expected nn.Module or None")
    with _lock:
        if _installed:
            if not g45_status()["active"]:
                raise RuntimeError("ACV provider changed during G45 installation")
            return g45_status()
        if any(_NATIVE[k] is None for k in _FAST):
            return dict(g45_status(), reason="ACV Q2 unavailable")
        for k in _FAST:
            native = _NATIVE[k]
            if (getattr(ck, _SLOTS[k], None) is not native
                    or getattr(native, "__name__", None) != _SLOTS[k]
                    or getattr(native, "__module__", None) != ck.__name__):
                raise RuntimeError(f"unexpected ACV provider for {k}")
        launchers = {k: _Dispatch(k) for k in _FAST}
        for k, disp in launchers.items():
            setattr(ck, _SLOTS[k], disp)
        _installed.update(launchers)
        return g45_status()


def uninstall_g45_pr2e_acv_1024_nospill_sm103():
    with _lock:
        for k, disp in _installed.items():
            if getattr(ck, _SLOTS[k], None) is disp:
                setattr(ck, _SLOTS[k], disp.original)
        _installed.clear()
        return g45_status()


install_g45 = install_g45_pr2e_acv_1024_nospill_sm103
uninstall_g45 = uninstall_g45_pr2e_acv_1024_nospill_sm103
_MODES = g42._MODES
_ARMS = g42._ARMS


def _audit_ptx(ptx, name, *, native=False):
    """Fail closed on non-SM103a, unsafe PTX or any replacement spill."""
    patterns = dict(atomics=r"\b(?:atom|red)\.", div64=r"\b(?:div|rem)\.(?:\w+\.)*[us]64\b",
                    pred_barriers=r"@!?%p\d+\s+(?:bar|barrier)\.")
    counts = {key: len(re.findall(regex, ptx)) for key, regex in patterns.items()}
    if not re.search(r"\.target\s+sm_103a\b", ptx) or any(counts.values()) or ptx_barrier_scan.scan(ptx):
        raise RuntimeError(f"unsafe PTX for {name} {counts}")
    stats = {}
    for mode, flags in _MODES.items():
        reg, stack, stores, loads = ptx_barrier_scan.ptxas_stats(
            ptx, (flags,), arch="sm_103a", tmp_dir=str(_WORK),
        )
        if not reg or (not native and (stack or stores or loads)):
            raise RuntimeError(f"ptxas failed for {name} {mode} {reg, stack, stores, loads}")
        stats[mode] = dict(registers=reg, stack=stack, spill_stores=stores, spill_loads=loads)
    return dict(kernel=name, target="sm_103a", by_mode=stats,
                registers_by_mode={k: v["registers"] for k, v in stats.items()},
                spill_bytes_by_mode={k: v["spill_stores"] + v["spill_loads"] for k, v in stats.items()},
                **{k: max(v[k] for v in stats.values()) for k in ("stack", "spill_stores", "spill_loads")},
                mma_sync=ptx.count("mma.sync"), tcgen05_mma=ptx.count("tcgen05.mma"),
                ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(), **counts)


def _audit(key, fast, **schedule):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    fn = (_FAST if fast else _NATIVE)[key]
    types = {_B: "*bf16", _F: "*fp32", _U: "*u8", _I: "*i32"}
    args = [types[t] for _, t in _LAYOUTS[key]]
    aligned = list(range(len(args)))
    if not fast:
        aligned.extend(len(args) + i for i, n in enumerate(_DIMS) if n % 16 == 0)
        args.extend(["i32"] * len(_DIMS))
    tile, opts = _launch(key, fast)
    opts.update(schedule)
    sig = dict(zip(fn.arg_names, args + ["constexpr"] * len(tile), strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i in aligned}
    source = ASTSource(fn, signature=sig, constexprs=tile, attrs=attrs)
    binary = triton.compile(source, target=GPUTarget("cuda", 103, 32),
                            options=dict(opts, enable_fp_fusion=True))
    return dict(_audit_ptx(binary.asm["ptx"], fn.__name__, native=not fast),
                role=key, shared_bytes=binary.metadata.shared, signature=" ".join(args),
                **tile, **opts)


def audit_sm103a(*, native=False):
    _WORK.mkdir(exist_ok=True, parents=True)
    return [_audit(k, not native) for k in (_NATIVE if native else _FAST)]


def _pressure_probes():
    """Offline only. Vary one schedule parameter at a time on the native PTX source."""
    return [_audit("fwd", False, num_stages=1), _audit("fwd", False, num_warps=8),
            _audit("dq", False, num_warps=8), _audit("dk", False, num_stages=2)]


def _providers():
    return *g42._providers(), g42


def files_sha256():
    upstream = g42.files_sha256()
    upstream["g42"] = upstream.pop("module")
    upstream["g42_tests"] = upstream.pop("tests")
    return dict(module=g42._sha(_MODULE), tests=g42._sha(_TESTS), **upstream)


def _verify():
    prior = g42._verify()
    if prior["module"] != "8e182ce1b1f917dc6099408562dfbdb8261a84b0e1bfbf9c47c455b8e8779ef3":
        raise RuntimeError("expected G42 v1 at fff1f65")
    if not _MODULE.stat().st_mtime_ns < _TESTS.stat().st_mtime_ns:
        raise RuntimeError("G45 tests predate the module")
    return files_sha256()


def _stack(stack, model, enabled):
    g42._stack(stack, model, True)
    if enabled:
        borrowed = g45_status()["installed"]
        status = install_g45(model)
        if not borrowed:
            stack.callback(uninstall_g45)
        if not status["active"]:
            raise RuntimeError("inactive provider G45")


def _inputs():
    q = torch.nn.functional.normalize(torch.randn(_SHAPE, device="cuda"), dim=-1).bfloat16()
    k = q[:, 0].detach()
    m = torch.rand(2, 4096, 2, device="cuda")
    fg = (m[..., 1] > 0.6).byte()
    coords = torch.rand(4096, 2, device="cuda") * 2 - 1
    dust = torch.tensor([-0.7], device="cuda", requires_grad=True)
    scale = torch.tensor([12.25], device="cuda", requires_grad=True)
    return (q.requires_grad_(), k.requires_grad_(), m, fg, fg.amax(1), 1 - fg.amin(1),
            coords, dust, scale, True, True, True, True)


def _backward_args(x, y, dy):
    return (*x[:7], x[8], *y[:4], *y[6:], *dy, *x[9:12])


def _exact(a, b):
    deltas = []
    for i, (v, ref) in enumerate(zip(a, b, strict=True)):
        if v.dtype != ref.dtype or v.shape != ref.shape or not torch.isfinite(v).all():
            raise RuntimeError(f"invalid tensor {i}")
        delta = (v.float() - ref.float()).abs().max().item()
        if not torch.equal(v.contiguous().view(_U), ref.contiguous().view(_U)):
            raise RuntimeError(f"tensor {i} failed bitwise parity, max diff {delta}")
        deltas.append(delta)
    return deltas


class _Capture:
    """Record the native launch after PR-2E has prepared the real buffers."""
    def __init__(self, key):
        self.key = key

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            self.args = args
            self.native = lambda: _NATIVE[self.key][grid](*args, **kwargs)
            self.binary = self.native()
            return self.binary
        return run


def _timed_pair(base, fast, *, switch=False):
    # Switch outside the event interval. Include the installed dispatcher
    # in end-to-end times. Reverse the order on every other pair.
    samples = [[], []]
    for rep in range(22):
        for index in ((1, 0) if rep % 2 else (0, 1)):
            if switch:
                (install_g45 if index else uninstall_g45)()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            (base, fast)[index]()
            end.record()
            samples[index].append((begin, end))
    torch.cuda.synchronize()
    if switch:
        uninstall_g45()
    b, f = ([a.elapsed_time(z) for a, z in pairs[6:]] for pairs in samples)
    bm, fm = statistics.median(b), statistics.median(f)
    if not 0 < fm < bm:
        raise RuntimeError(f"isolated speed gate failed {bm} -> {fm}")
    return dict(baseline_ms=b, g45_ms=f, median_baseline_ms=bm, median_g45_ms=fm,
                speedup=bm / fm, delta_ms=fm - bm)


def _ptx_hash(kernel):
    return hashlib.sha256(kernel.asm["ptx"].encode()).hexdigest()


@torch.no_grad()
def _pilot(audits, upstream):
    from second_opt.vos.sm103_speedups import acv_q2_sm103 as acv

    g42._gpu()
    if g45_status()["installed"]:
        raise RuntimeError("pilot requires an unmodified baseline")
    torch.manual_seed(452)
    x = _inputs()
    result = dict(shape=list(_SHAPE), seed=452, warmup=6, pairs=16,
                  method="Alternating AB/BA CUDA events per call. All 13 outputs and four gradients checked bytewise.",
                  kernels={})
    captures = {k: _Capture(k) for k in _NATIVE}
    with ExitStack() as stack:
        if acv.patch_acv_q2_sm103():
            stack.callback(acv.unpatch_acv_q2_sm103)
        stack.callback(uninstall_g45)
        with ExitStack() as capture:
            for key, recorder in captures.items():
                capture.enter_context(patch.object(ck, _SLOTS[key], recorder))
            y = ck._acv_q2_fwd_impl(*x)
            dy = [torch.randn_like(a) for a in y[:8]]
            b = _backward_args(x, y, dy)
            ref = ck._acv_q2_bwd_impl(*b)
        for row in upstream:
            if _ptx_hash(captures[row["role"]].binary) != row["ptx_sha256"]:
                raise RuntimeError(f"native PTX mismatch {row['kernel']}")
        install_g45()
        z = ck._acv_q2_fwd_impl(*x)
        got = ck._acv_q2_bwd_impl(*_backward_args(x, z, dy))
        result["fwd_delta"] = _exact(z, y)
        result["bwd_delta"] = _exact(got, ref)
        if g45_status()["kernel_hits"] != dict.fromkeys(_FAST, 1):
            raise RuntimeError("pilot did not exercise each kernel")
        for row in audits:
            key = row["role"]
            cap = captures[key]
            native = cap.native
            args = cap.args[:-5]
            n = dict(fwd=10, dq=23, dk=23)[key]
            expected = args[n:]
            out = [torch.empty_like(v) for v in expected]
            launch = _installed[key]
            def optimized():
                return launch.launch(*args[:n], *out, **launch.opts)
            binary = optimized()
            if _ptx_hash(binary) != row["ptx_sha256"] or binary.n_spills:
                raise RuntimeError(f"unaudited runtime kernel {key}")
            evidence = dict(ptx_sha256=_ptx_hash(binary), native_ptx_sha256=_ptx_hash(cap.binary),
                            output_delta=_exact(out, expected), registers=binary.n_regs,
                            **_timed_pair(native, optimized))
            result["kernels"][key] = evidence
            print(key, evidence["median_baseline_ms"], evidence["median_g45_ms"], flush=True)
        def forward():
            return ck._acv_q2_fwd_impl(*x)

        def backward():
            return ck._acv_q2_bwd_impl(*b)

        def both():
            return ck._acv_q2_bwd_impl(*_backward_args(x, forward(), dy))

        for fn in (forward, backward, both):
            row = _timed_pair(fn, fn, switch=True)
            result[fn.__name__] = row
            print(fn.__name__, row["median_baseline_ms"], row["median_g45_ms"], flush=True)
    return result


def _expected_hits(warmup, iters):
    # Two ACV sites per microbatch and two gradient accumulations per step.
    return 2 * 2 * (warmup + iters) * len(_FAST)


def _check_launches(args):
    """Untimed default a2 run. Compare both kernels on each identical live input."""
    pilot = json.loads((_WORK / "pilot.json").read_text())
    if pilot["files_sha256"] != _verify() or args.worker != _ARMS[2] or args.variant != "g45":
        raise RuntimeError("live audit requires a current pilot and the G45 decoder arm")
    hashes = pilot["isolated_pilot"]["kernels"]
    diffs = {k: [] for k in _FAST}
    getitem = _Dispatch.__getitem__

    def instrument(dispatch, grid):
        key = dispatch.key
        launch = getitem(dispatch, grid)

        def checked(*inputs, **kw):
            hits = dispatch.hits
            binary = launch(*inputs, **kw)
            if dispatch.hits > hits:
                n = 10 if key == "fwd" else 23
                result = inputs[n:-5]
                ref = [torch.empty_like(t) for t in result]
                native = dispatch.original[grid](*inputs[:n], *ref, *inputs[-5:], **kw)
                if (_ptx_hash(native) != hashes[key]["native_ptx_sha256"]
                        or _ptx_hash(binary) != hashes[key]["ptx_sha256"]):
                    raise RuntimeError(f"unrecognized live PTX for {key}")
                diffs[key].append(torch.stack([
                    torch.count_nonzero(x.view(_U) != y.view(_U))
                    for x, y in zip(result, ref, strict=True)
                ]))
            return binary
        return checked

    with patch.object(_Dispatch, "__getitem__", instrument):
        result = _worker(args)
    return dict(arm=args.worker, deterministic_algorithms=result["deterministic_algorithms"],
                calls={k: len(v) for k, v in diffs.items()},
                nonidentical_bytes_by_output={k: torch.stack(v).sum(0).tolist() for k, v in diffs.items()})


def _worker(args):
    # Only in the isolated benchmark subprocesses. The ordinary a2 training
    # loss can vary even between baseline replicas with the same seed.
    if args.worker == _ARMS[2] and not args.check_launches:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.utils.deterministic.fill_uninitialized_memory = False

    from second_opt.vos.sm103_speedups import acv_q2_sm103 as acv
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._functorch import config

    g42._gpu()
    hashes = _verify()
    g35, g37, g36, _ = _providers()
    h = g36._load_harness(g36._HARNESS)
    h.WORK, h.PROFILE_ARM, h.WARMUP, h.ITERS = _WORK, None, args.warmup, args.iters
    enabled = args.variant == "g45"
    apply = walnut.apply_walnut_fast_stack_v1
    with ExitStack() as stack:
        def install(model, *a, **kw):
            handle = apply(model, *a, **kw)
            _stack(stack, model, enabled)
            if len(g37.g37_status()["patches"]) != 6:
                raise RuntimeError("missing G37 model patches")
            return handle

        with patch.object(walnut, "apply_walnut_fast_stack_v1", install), config.patch(
            backward_pass_autocast="off"
        ):
            result = h.run_arm(args.worker, False)
        if not all(s()["active"] for s in (g35.g35_status, g37.g37_status, g36.g36_status, g42.g42_status)):
            raise RuntimeError("incomplete baseline stack")
        patched = all(acv.is_patched_acv_q2_sm103(fn)
                      for fn in (ck._acv_q2_fwd_impl, ck._acv_q2_bwd_impl))
        status = g45_status()
        if status["active"] != enabled or not patched or _verify() != hashes:
            raise RuntimeError(f"incorrect G45 state or sources changed {status}")
        waves = [*g37.g37_status()["stack"], g36._WAVE, g42._WAVE]
        if enabled:
            waves.append(_WAVE)
        result.update(waves=waves, hits=status["hits"], kernel_hits=status["kernel_hits"],
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      g42_hits=g42.g42_status()["hits"], upstream_acv_installed=patched,
                      ptx_sha256={k: d.ptx for k, d in _installed.items()})
        return result


def _compare(arm, base, fast, warmup, iters):
    if arm not in _ARMS:
        raise ValueError(arm)
    g35, g37, g36, _ = _providers()
    stats = g35._compare(arm, base, fast)
    for key in ("preset", "fast_stack", "optimizer", "model_ref_img_size", "writer_aux_weight"):
        if base[key] != fast[key]:
            raise RuntimeError(f"mismatched {key}")
    if (base["waves"][-4:] != [g35._WAVE, g37._WAVE, g36._WAVE, g42._WAVE]
            or fast["waves"] != [*base["waves"], _WAVE]):
        raise RuntimeError("incorrect stack order")
    count = warmup + iters
    losses = "warmup_and_measured_losses"
    for row, expected in ((base, 0), (fast, _expected_hits(warmup, iters))):
        if (row["deterministic_algorithms"] is not (arm == _ARMS[2])
                or type(row["hits"]) is not int or row["hits"] != expected
                or row["kernel_hits"] != dict.fromkeys(_FAST, expected // len(_FAST))
                or row["g42_hits"] != 2 * count or row["upstream_acv_installed"] is not True):
            raise RuntimeError(f"incorrect dispatch for {arm} {row['kernel_hits']} expected {expected}")
        if (len(row[losses]) != count or len(row["step_ms"]) != iters
                or not all(math.isfinite(v) for v in row[losses])
                or not all(math.isfinite(v) and v > 0 for v in row["step_ms"])
                or statistics.median(row["step_ms"]) != row["median_ms_per_step"]):
            raise RuntimeError("invalid training trace")
    delta = max(abs(a - b) for a, b in zip(base[losses], fast[losses], strict=True))
    if delta > 1e-4:
        raise RuntimeError(f"{arm} loss delta {delta} exceeds 1e-4")
    return dict(baseline=base, g45=fast, max_abs_loss_delta=delta,
                **{k: stats[k] for k in ("delta_ms_median", "speedup", "saved_GiB")})


def _run(arm, variant, args, *, check_launches=False):
    cmd = [sys.executable, "-B", str(_MODULE), "--worker", arm, "--variant", variant,
           "--warmup", str(args.warmup), "--iters", str(args.iters)]
    env = os.environ.copy()
    if check_launches:
        cmd.append("--check-launches")
    elif arm == _ARMS[2]:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    print(f"Running {arm} {variant}" + (" live audit" if check_launches else ""), flush=True)
    rows = []
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if line.startswith("G45_RESULT "):
                rows.append(json.loads(line.split(" ", 1)[1]))
            else:
                print(line, end="", flush=True)
        if proc.wait() or len(rows) != 1:
            raise RuntimeError(f"worker failed for {arm} {variant}")
    if check_launches:
        print("Live a2 parity", rows[0], flush=True)
    else:
        print(arm, variant, rows[0]["hits"], rows[0]["kernel_hits"], flush=True)
    return rows[0]


def _pytest(label, tree, *, gpu=False, regression=None):
    """Run each source tree in a fresh interpreter with no bytecode or pytest cache."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(_MODULE.parents[2]), str(tree), str(tree.parent))))
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    args = ["-q", "-p", "no:cacheprovider", "--basetemp", str(_WORK / ("pytest_" + label))]
    cmd = [sys.executable, "-B"]
    if regression is None:
        cmd.extend(["-m", "pytest", *args, str(_TESTS)])
    else:
        # Avoid the Grace AArch64 oneDNN JIT crash in the CPU carry tests.
        program = "import sys, torch, pytest; torch.backends.mkldnn.enabled = False; "
        if regression:
            program += ("from gb300_speedup_lab.walnut_h4k4_lab import "
                        "g45_pr2e_acv_1024_nospill_sm103 as g; assert g.install_g45()['active']; ")
        paths = sorted((tree.parent / "tests").glob("test_pr2[cde]_*.py"))
        if len(paths) != 3:
            raise RuntimeError("missing PR-2E regression suites")
        cmd.extend(["-c", program + "sys.exit(pytest.main(sys.argv[1:]))", *args, *map(str, paths)])
    log = _WORK / (label + ".log")
    with log.open("w") as stream:
        rc = subprocess.call(cmd, cwd=_WORK, env=env, stdout=stream, stderr=subprocess.STDOUT)
    output = log.read_text()
    count = re.search(r"^(\d+ passed(?:, \d+ skipped)?) in ", output, re.M)
    if rc or not count or (gpu and "skipped" in count[1]) or (regression is not None and count[1] != "140 passed"):
        raise RuntimeError(f"{label} failed, see {log}\n{output[-2000:]}")
    print(label, count[1], flush=True)
    return count[1]


def _cpu_gates():
    trees = {k: _ROOT / f"cache/walnut_{k}_src/src" for k in ("pr2e", "pr2d", "pr2c", "pr2b")}
    trees.update(fv3=_ROOT / "cache/walnut_fv3_src", b300=_MODULE.parents[2] / "b300_400m_scratch/src")
    runs = {f"pytest_cpu_{k}": _pytest("cpu_" + k, tree) for k, tree in trees.items()}
    runs["pytest_cpu_pr2e_native"] = _pytest("native", _SRC, regression=False)
    runs["pytest_cpu_pr2e_ufv3"] = _pytest("ufv3", _SRC, regression=True)
    return runs


def _validate(report):
    if (report["files_sha256"] != _verify() or report["stale_sections"] != []
            or report["source"] != str(_SRC) or report["baseline_commit"] != "fff1f65"
            or (report["gpu_index"], report["hw"], report["mbs"], report["frames"], report["ga"]) != (1, 1024, 2, 16, 2)
            or report["version"] != _VERSION or report["wave"] != _WAVE
            or (report["warmup"], report["iters"]) != (6, 6)):
        raise RuntimeError("stale G45 report")
    if (report["expected_hits"] != _expected_hits(6, 6)
            or report["pytest_cpu_pr2e_ufv3"] != "140 passed"
            or report["pytest_cpu_pr2e_native"] != "140 passed"
            or not re.fullmatch(r"[1-9]\d* passed", report["pytest_gpu1_pr2e"])):
        raise RuntimeError("incomplete regression gates")
    for tree in ("pr2e", "pr2d", "pr2c", "pr2b", "fv3", "b300"):
        if not re.fullmatch(r"[1-9]\d* passed(?:, \d+ skipped)?", report["pytest_cpu_" + tree]):
            raise RuntimeError(f"missing CPU tests for {tree}")
    if report["a2_live_parity"] != dict(
        arm=_ARMS[2], deterministic_algorithms=False, calls=dict.fromkeys(_FAST, 48),
        nonidentical_bytes_by_output=dict(fwd=[0] * 12, dq=[0, 0], dk=[0]),
    ):
        raise RuntimeError("live parity check failed")
    hashes = {}
    for row in report["audit_sm103a"]:
        if (row["target"] != "sm_103a" or row["spill_bytes_by_mode"] != dict.fromkeys(_MODES, 0)
                or any(row["by_mode"][m][k] for m in _MODES for k in ("stack", "spill_stores", "spill_loads"))
                or any(row[k] for k in ("stack", "spill_stores", "spill_loads", "atomics", "div64", "pred_barriers"))):
            raise RuntimeError("failed PTX gate")
        hashes[row["role"]] = row["ptx_sha256"]
    pilot = report["isolated_pilot"]
    native = {r["role"]: r["ptx_sha256"] for r in report["upstream_ptx"]}
    if (set(native) != set(_NATIVE) or set(hashes) != set(_FAST) or pilot["fwd_delta"] != [0.] * 13
            or pilot["bwd_delta"] != [0.] * 4 or set(pilot["kernels"]) != set(hashes)):
        raise RuntimeError("incomplete isolated pilot")
    for key, r in pilot["kernels"].items():
        if (hashes[key] != r["ptx_sha256"] or native[key] != r["native_ptx_sha256"]
                or len(r["output_delta"]) != {"fwd": 12, "dq": 2, "dk": 1}[key] or any(r["output_delta"])):
            raise RuntimeError("pilot kernel mismatch")
    for sample in (*pilot["kernels"].values(), pilot["forward"], pilot["backward"], pilot["both"]):
        if not (len(sample["g45_ms"]) == len(sample["baseline_ms"]) == 16
                and 0 < sample["median_g45_ms"] == statistics.median(sample["g45_ms"])
                < sample["median_baseline_ms"] == statistics.median(sample["baseline_ms"])):
            raise RuntimeError("invalid pilot timing")
    deltas = []
    for section, order in (("arms", ["baseline", "g45"]), ("reverse_order_checks", ["g45", "baseline"])):
        if set(report[section]) != set(_ARMS):
            raise RuntimeError("incomplete bench")
        for arm, pair in report[section].items():
            b, f = pair["baseline"], pair["g45"]
            if (pair != dict(order=order, **_compare(arm, b, f, 6, 6))
                    or f["ptx_sha256"] != hashes or b["ptx_sha256"]):
                raise RuntimeError("pair provenance mismatch")
            deltas.append(pair["max_abs_loss_delta"])
    if max(deltas) != report["max_abs_loss_delta"]:
        raise RuntimeError("incorrect loss summary")


def _write_json(path, data):
    stage = _WORK / ("new_" + path.name)
    stage.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    stage.replace(path)


def _bench(args):
    hashes = _verify()
    gpu = g42._gpu()
    audits = audit_sm103a()
    upstream = audit_sm103a(native=True)
    probes = _pressure_probes()
    pilot = _pilot(audits, upstream)
    evidence = dict(files_sha256=hashes, audit_sm103a=audits, upstream_ptx=upstream,
                    isolated_pilot=pilot, offline_native_schedule_probes=probes)
    _write_json(_WORK / "pilot.json", evidence)
    if args.pilot:
        return
    torch.cuda.empty_cache()
    report = dict(
        wave=_WAVE, version=_VERSION, source=str(_SRC), source_commit="81d66ac",
        baseline="G35 v2 + G37 v1 + G36 v6 + G42 v1", baseline_commit="fff1f65",
        g36_module_version=_providers()[2]._VERSION, gpu=gpu, gpu_index=1, hw=1024,
        frames=16, mbs=2, ga=2, chunk_carry_len=3, warmup=args.warmup, iters=args.iters,
        expected_hits=_expected_hits(args.warmup, args.iters), arms={}, reverse_order_checks={},
        stale_sections=[], **evidence,
        verification=dict(
            python=sys.executable + " -B", torch=torch.__version__, triton=triton.__version__,
            scratch=str(_WORK), ptxas=_MODES, max_abs_loss_delta_limit=1e-4,
            gpu_guard=("flock -E 98 -w 3600 /tmp/gb300_gpu1.lock "
                       "/home/catid/hnet/video/safe_run_guarded.sh --mem-max 160G --mem-high 128G "
                       "--oom-adj 500 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "
                       "TRITON_DEFAULT_FP_FUSION=1 PYTHONDONTWRITEBYTECODE=1"),
            method="v270 synthetic training in fresh processes. Six synchronized timed steps after six warmups. Loss gate covers all twelve steps.",
            dispatch="Two ACV sites per microbatch, two microbatches per step. One hit per replaced launch.",
            a2="Default a2 exhibited baseline-to-baseline variation. Both timed decoder variants request deterministic algorithms with warn_only=True, fill_uninitialized_memory=False and CUBLAS_WORKSPACE_CONFIG=:4096:8. The separate bytewise replay runs under ordinary settings and contributes no timing samples.",
            cpu="PR-2C, PR-2D and PR-2E regression suites on PR-2E with oneDNN disabled on Grace.",
            gpu_tests=dict(forward_opcheck="PASS", backward_opcheck="PASS", fullgraph=True,
                           compiler="inductor", static_graph=True, ddp_world_size=1,
                           ddp_backend="gloo", ddp_iterations=3),
            g36="G36 v6 declares v4 internally. The G42 source check pins its exact SHA-256.",
            shutdown="Workers can emit nanobind reference-count diagnostics at interpreter shutdown. A nonzero exit or missing result fails the run.",
        ),
        findings=dict(
            fwd="A 64x64 score tile shares registers with two argmax reductions, online row statistics, mask and coordinate gathers and feature rescaling. Stage contiguous metadata with TMA and limit live tiles to one.",
            dq="Four warps hold 32 scores per lane alongside dA, reverse and foreground terms. Eight warps halve that width. Explicit tree reductions preserve the original FP32 scale partials.",
            dk="The pinned 32x64 single-stage dK already has zero spills. Its score and dA products use mma.sync. Reversing the operands enables tcgen05 on 128 keys with three stages. Retain the 96 MiB FP32 frame buffer and ordered sum.",
            columns="Both native column passes are spill free. Leave their reductions unchanged.",
        ),
    )
    report["pytest_gpu1_pr2e"] = _pytest("gpu", _SRC, gpu=True)
    for section, order in (("arms", ["baseline", "g45"]), ("reverse_order_checks", ["g45", "baseline"])):
        for arm in _ARMS:
            runs = {name: _run(arm, name, args) for name in order}
            _write_json(_WORK / f"{section}_{arm}.json", dict(files_sha256=hashes, **runs))
            row = _compare(arm, runs["baseline"], runs["g45"], args.warmup, args.iters)
            report[section][arm] = dict(order=order, **row)
            print(section, arm, row["delta_ms_median"], row["max_abs_loss_delta"], flush=True)
            _write_json(_WORK / "progress.json", report)
    report["max_abs_loss_delta"] = max(row["max_abs_loss_delta"]
                                       for key in ("arms", "reverse_order_checks")
                                       for row in report[key].values())
    _write_json(_WORK / "timings.json", report)
    report["a2_live_parity"] = _run(_ARMS[2], "g45", args, check_launches=True)
    _write_json(_WORK / "gpu_results.json", report)
    report.update(_cpu_gates())
    _validate(report)
    _write_json(_OUTPUT, report)
    if _OUTPUT.stat().st_mtime_ns <= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("stale G45 timestamp")
    _validate(json.loads(_OUTPUT.read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--pilot", action="store_true")
    modes.add_argument("--bench", action="store_true")
    modes.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=("baseline", "g45"))
    parser.add_argument("--check-launches", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, default=6, choices=[6])
    parser.add_argument("--iters", type=int, default=6, choices=[6])
    args = parser.parse_args()
    _WORK.mkdir(exist_ok=True, parents=True)
    for name, sub in (("TMPDIR", ""), ("TEMP", ""), ("TMP", ""), ("TRITON_HOME", ""),
                      ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("TORCH_EXTENSIONS_DIR", "extensions"), ("XDG_CACHE_HOME", "xdg"),
                      ("CUDA_CACHE_PATH", "cuda")):
        os.environ[name] = str(_WORK / sub)
    if args.audit:
        print(json.dumps(dict(native=audit_sm103a(native=True), g45=audit_sm103a(),
                              offline_native_schedule_probes=_pressure_probes()), indent=2))
    elif args.worker:
        if not args.variant:
            parser.error("--worker requires --variant")
        result = _check_launches(args) if args.check_launches else _worker(args)
        print("G45_RESULT " + json.dumps(result, allow_nan=False), flush=True)
    else:
        _bench(args)


if __name__ == "__main__":
    main()
