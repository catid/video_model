"""G53-PR2G-T24-T32-LongHorizon-And-G24A1-SM103 v2.

Use install_g53 after Walnut and before regional compilation. Keep the
context alive through backward. Run --bench under the outer GPU1 lock
and safe_run_guarded.sh. Each training arm gets a fresh interpreter.
Set G53_DONOR_DIR to a local copy of the v294 test fork if needed. If the
external donor is unavailable, record the external failure separately
and run all local checks with an eight-rank Gloo checkpoint fixture.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from types import MethodType
from unittest.mock import patch

_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_WORK = _ROOT / "cache/tmp_g53"
_SRC = _ROOT / "cache/walnut_pr2g_src/src"
_COMMIT = "b79454a4af5d32d8a9e78f698e3ef5d7fd179474"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g53_pr2g_t24_t32_g24a1_gb300_bench.json"
_WAVE = "G53-PR2G-T24-T32-LongHorizon-And-G24A1-SM103"
_VERSION = "v2"
_ARM = "pr2g_screen4k_v302_a0_control"
_SPEC = _SRC.parent / "results_vos/specs" / (_ARM + ".json")
_FRAMES = (16, 24, 32)
_FFT_SHAPES = ((2, 16), (1, 24), (1, 32))
_LIMIT = 1e-4
_LOSSES = "warmup_and_measured_losses"
_DEFAULT_G24A1 = False


def _environment():
    _WORK.mkdir(exist_ok=True, parents=True)
    sys.dont_write_bytecode = True
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", TRITON_DEFAULT_FP_FUSION="1",
                      PYTHONPATH=os.pathsep.join(map(str, (_SRC, _SRC.parent, _REPO, _TESTS.parent))))
    for key, subdir in (("TMPDIR", ""), ("TEMP", ""), ("TMP", ""), ("TRITON_HOME", ""),
                        ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                        ("TORCH_EXTENSIONS_DIR", "extensions"), ("XDG_CACHE_HOME", "xdg"),
                        ("CUDA_CACHE_PATH", "cuda")):
        os.environ[key] = str(_WORK / subdir)
    tempfile.tempdir = str(_WORK)


if __name__ == "__main__":
    _environment()
    sys.path[:0] = [str(_SRC), str(_REPO)]

import torch
import triton
import triton.language as tl

from gb300_speedup_lab.walnut_h4k4_lab import g46_pr2f_g24_g26_trunk_stack_sm103 as g46
from gb300_speedup_lab.walnut_h4k4_lab import g52_pr2g_stage3_live_kd_sm103 as g52

g37, g42, g45, g49 = g46.g37, g46.g42, g46.g45, g46.g49
g24, g26a, g26b, g30 = g46.g24, g46.g26a, g46.g26b, g46.g30
ck = g45.ck
_sha = g49._sha


def _check_source():
    if (ck is None or g46.bank is None or (_SRC.parent / ".mirrored_commit").read_text().strip() != _COMMIT
            or (g49._VERSION, g46._VERSION) != ("v2", "v3")
            or g26a.FlashAttention3D is not g46.attn.FlashAttention3D
            or g26a.VOSHybridBlock is not g46.models.VOSHybridBlock
            or _sha(g49._HARNESS) != g46._PINNED["harness"]):
        raise RuntimeError("expected PR-2G b79454a, G49 v2, G46 v3 and the G31 harness")
    for name, mod in tuple(sys.modules.items()):
        if name.startswith("second_opt.") and getattr(mod, "__file__", None):
            if not Path(mod.__file__).resolve().is_relative_to(_SRC):
                raise RuntimeError(f"mixed source tree at {name}")


def _spec(arm):
    spec = json.loads(_SPEC.read_text())
    run, = spec["runs"]
    cfg = {**spec["defaults"], **run}
    args = cfg["extra_args"]
    for i, opt in enumerate(args):
        if opt.startswith("--"):
            has_value = i + 1 < len(args) and not args[i + 1].startswith("--")
            cfg[opt[2:].replace("-", "_")] = args[i + 1] if has_value else True
    if (arm != _ARM or spec["generation"] != arm or cfg["run_name"] != arm
            or cfg["seed"] != 1414 or cfg["objbank_mode"] != "none"
            or cfg["model_kwargs"]["objbank_mode"] != "none"
            or (cfg["micro_batch_size"], cfg["grad_accum"]) != (2, 2)
            or not cfg["compile_conv_heads"] or not cfg["walnut_fast_stack_v1"]
            or not cfg["fp8_sdpa"] or cfg["fp8_linear"] or int(cfg["chunk_carry_len"]) != 3):
        raise RuntimeError("unexpected PR-2G control spec")
    return cfg


def _harness(t, warmup, iters):
    _check_source()
    if t not in _FRAMES:
        raise ValueError(t)
    # Preserve the paired G49/G46 training loop, losses, optimizer and inputs.
    spec = importlib.util.spec_from_file_location("g53_harness", g49._HARNESS)
    h = importlib.util.module_from_spec(spec)
    before = sys.path.copy()
    try:
        spec.loader.exec_module(h)
    finally:
        sys.path[:] = before
    h.ROOT, h.SRC, h.BANK = _SRC.parent, _SRC, _SRC / "second_opt/vos/object_bank_v1.py"
    h.WORK, h.PROFILE_ARM, h.WARMUP, h.ITERS = _WORK, None, warmup, iters
    h.T, h.MBS, h.GA = (t, 2, 2) if t == 16 else (t, 1, 4)
    h.spec = lambda arm: dict(_spec(arm), micro_batch_size=h.MBS, grad_accum=h.GA)
    return h


def _reject_bank_providers():
    if g46.g35.g35_status()["installed"] or g46.g36.g36_status()["installed"]:
        raise RuntimeError("G35 or G36 already installed")


@contextmanager
def _trunk(model=None, optimizer=None, *, enable_g24a1=False, long=False):
    # Use the v3 provider's real installation and teardown. Its public
    # PR-2F entry point pins a different mirror, so check PR-2G here.
    _check_source()
    with g46._LOCK:
        _reject_bank_providers()
        g46._reject_preinstalled_trunk_levers(model)
        if g46._current is not None:
            raise RuntimeError("G46 already installed")
        cls = _LongTrunk if long else g46._Installation
        owner = cls(model, optimizer, False, g46._LEVERS if enable_g24a1 else g46._DEFAULT)
        try:
            owner.install()
            g46._current = owner
            if not g46.g46_status()["active"]:
                raise RuntimeError("G46 provider inactive")
        except BaseException:
            if g46._current is owner:
                g46._current = None
            owner.stack.close()
            raise
    try:
        yield owner
    finally:
        with g46._LOCK:
            if g46._current is owner:
                g46.uninstall_g46()


def _worker(t, variant, warmup, iters):
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._dynamo.utils import counters, graph_break_reasons
    from torch._functorch import config

    gpu = g42._gpu()
    h = _harness(t, warmup, iters)
    apply, build, create = walnut.apply_walnut_fast_stack_v1, h.build, h.optimizer
    state = {}

    def build_model(cfg, device):
        model, partition = build(cfg, device)
        state.update(cfg=cfg, partition=partition)
        return model, partition

    with ExitStack() as stack:
        def install(model, *args, **kw):
            handle = apply(model, *args, **kw)
            opt = state["opt"] = create(state["cfg"], state["partition"])
            if t == 16:
                stack.enter_context(g49.install_pr2f_master_stack(model, opt, False))
                stack.enter_context(_trunk(model, opt, enable_g24a1=variant == "g24a1"))
            elif variant == "g53":
                stack.enter_context(install_g53(model, opt))
            return handle

        h.build = build_model
        h.optimizer = lambda cfg, partition: state["opt"]
        counters.clear()
        graph_break_reasons.clear()
        with patch.object(walnut, "apply_walnut_fast_stack_v1", install), config.patch(
                backward_pass_autocast="off"):
            row = h.run_arm(_ARM, False)
        _check_source()
        row.update(arm=_ARM, variant=variant, gpu=gpu, frames=t, hw=h.HW, mbs=h.MBS, ga=h.GA,
                   warmup=warmup, iters=iters, enable_g24a1=variant == "g24a1",
                   graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
                   unique_graphs=counters["stats"]["unique_graphs"],
                   g49=g49.g49_status(), g46=g46.g46_status(),
                   g42_hits=g42.g42_status()["hits"], g45_hits=g45.g45_status()["kernel_hits"],
                   g53=g53_status() if t != 16 else None)
        return row


# Keep G45's arithmetic and replay helpers. All descriptor bounds refer to
# the real storage, including the B=1 key bank. Only the frame grid changes.
_LOG2E = g45._LOG2E
_descriptors, _product, _write = g45._descriptors, g45._product, g45._write
_mul, _winner, _replay = g45._mul, g45._winner, g45._replay


@triton.jit
def _g53_fwd_kernel(
    q_ptr, k_ptr, m0_ptr, fg_u8_ptr, hfg_u8_ptr, hbg_u8_ptr, coords_ptr,
    dust_ptr, scale_ptr, col_ptr, pw_ptr, fw_ptr, raw_ptr, ufg_ptr, sf_ptr,
    sb_ptr, pd_ptr, pc_ptr, lse_ptr, lf_ptr, fi_idx_ptr, bi_idx_ptr,
    B: tl.constexpr, T: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    bt = tl.program_id(1)
    batch = bt // T
    q0 = bt * 4096 + tl.program_id(0) * BLOCK_Q
    qd = _descriptors(q_ptr, B * T * 4096, BLOCK_Q)
    kd = _descriptors(k_ptr, B * 4096, BLOCK_K)
    q = qd[0].load([q0, 0]), qd[1].load([q0, 128])
    scale = tl.load(scale_ptr) * _LOG2E
    dust = tl.load(dust_ptr) * _LOG2E

    # Contiguous metadata tiles stage through shared memory. Holding the
    # strided global gathers across the two argmax reductions spills even
    # with a one-stage K loop. Each descriptor row covers exactly 64 keys.
    coords_d = tl.make_tensor_descriptor(coords_ptr, [64, 128], [128, 1], [1, 128])
    mask_d = tl.make_tensor_descriptor(m0_ptr, [B * 64, 128], [128, 1], [1, 128])
    fg_d = tl.make_tensor_descriptor(fg_u8_ptr, [B * 64, 64], [64, 1], [1, 64])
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
def _g53_dq_kernel(
    q_ptr, k_ptr, m0_ptr, fg_u8_ptr, hfg_u8_ptr, hbg_u8_ptr, coords_ptr, scale_ptr,
    lse_ptr, lf_ptr, col_ptr, fi_idx_ptr, bi_idx_ptr, row_ptr, fr_ptr, dc_ptr,
    dp_ptr, dfw_ptr, du_ptr, df_ptr, dsf_ptr, dsb_ptr, dcy_ptr, dq_ptr, dscale_ptr,
    B: tl.constexpr, T: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    bt = tl.program_id(1)
    batch = bt // T
    q0 = bt * 4096 + tl.program_id(0) * BLOCK_Q
    i = q0 + tl.arange(0, BLOCK_Q)
    qd = _descriptors(q_ptr, B * T * 4096, BLOCK_Q)
    fd = _descriptors(dfw_ptr, B * T * 4096, BLOCK_Q)
    kd = _descriptors(k_ptr, B * 4096, BLOCK_K)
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
def _g53_dk_kernel(
    q_ptr, k_ptr, m0_ptr, fg_u8_ptr, hfg_u8_ptr, hbg_u8_ptr, coords_ptr, scale_ptr,
    lse_ptr, lf_ptr, col_ptr, fi_idx_ptr, bi_idx_ptr, row_ptr, fr_ptr, dc_ptr,
    dp_ptr, dfw_ptr, du_ptr, df_ptr, dsf_ptr, dsb_ptr, dcy_ptr, dk_bt_ptr,
    B: tl.constexpr, T: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    bt = tl.program_id(1)
    batch = bt // T
    start = tl.program_id(0) * BLOCK_K
    base = batch * 4096 + start
    j = start + tl.arange(0, BLOCK_K)
    qd = _descriptors(q_ptr, B * T * 4096, BLOCK_Q)
    fd = _descriptors(dfw_ptr, B * T * 4096, BLOCK_Q)
    kd = _descriptors(k_ptr, B * 4096, BLOCK_K)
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


_ACV = dict(fwd=_g53_fwd_kernel, dq=_g53_dq_kernel, dk=_g53_dk_kernel)
_MF = ("drow", "dq", "dk", "scatter")
_ROLES = tuple("mf_" + k for k in _MF) + tuple("acv_" + k for k in _ACV)
_ACTIVE = None


def _layout(key, b, t):
    # Specialize the pinned G42/G45 ABI, preserving trailing channel and
    # spatial dimensions. The only flattened leading extent is dscale.
    source = g42._LAYOUT if key == "mf" else g45._LAYOUTS[key]
    for shape, dtype in source:
        if shape[:2] == (2, 16):
            shape = (b, t, *shape[2:])
        elif shape[0] == 2:
            shape = (b, *shape[1:])
        elif shape == (32, 64):
            shape = (b * t, 64)
        yield shape, dtype


def _geometry(key, args):
    if not args or type(args[0]) not in (torch.Tensor, torch.nn.Parameter) or args[0].ndim != 4:
        return None
    dev = args[0].device
    b, t = args[0].shape[:2]
    if (b not in (1, 2) or t not in _FRAMES or dev.type != "cuda"
            or not triton.knobs.language.default_fp_fusion
            or torch.cuda.get_device_capability(dev) != (10, 3)):
        return None
    if key != "mf":
        if (any(type(i) is not int for i in args[-5:]) or args[-5:] != (b, b*t, t, 4096, 192)):
            return None
        args = args[:-5]
    layout = tuple(_layout(key, b, t))
    if len(layout) != len(args):
        return None
    for x, (shape, dtype) in zip(args, layout):
        if (type(x) not in (torch.Tensor, torch.nn.Parameter) or x.device != dev
                or x.dtype != dtype or x.shape != shape or x.layout != torch.strided
                or x.is_neg() or x.is_conj() or x._is_zerotensor()):
            return None
        if x.is_contiguous():
            if not x.data_ptr() or x.data_ptr() % 16:
                return None
        elif key != "mf":
            return None
    return b, t


def _mf_backward(record, phi, mem, tp, tb, scale, pw_prev, pw_best, fw, dust, lse, fg, bg,
                 dp, db, df, dsf, dsb, dd):
    """G42's drow/dQ schedules with the native grid, dK and scatter order."""
    b, t, n, c = phi.shape
    bt = b * t
    ck._ensure_tma_allocator()
    phi, mem, tp, tb, scale, dust, lse, fg, bg, dp, db, df, dsf, dsb, dd = (
        x.contiguous() for x in
        (phi, mem, tp, tb, scale, dust, lse, fg, bg, dp, db, df, dsf, dsb, dd)
    )
    row = phi.new_empty((b, t, n), dtype=torch.float32)
    dq = row.new_empty(phi.shape)
    dscale = row.new_empty(bt * 128)
    dz = torch.empty_like(dscale)
    common = (phi, mem, tp, tb, scale)
    dims = (bt, t, n, c)
    record("mf_drow", ck._mf_bank_q2_bwd_drow_kernel[(128, bt)](
        *common, dust, lse, dp, db, df, dd, row, dz, *dims, 128, **g42._TILE, **g42._DROW))
    replay = (*common, lse, row, fg, bg, dp, db, df, dsf, dsb)
    record("mf_dq", ck._mf_bank_q2_bwd_dq_kernel[(128, bt)](
        *replay, dq, dscale, *dims, 128, **g42._TILE, **g42._DQ))
    dk_prev, dk_best = torch.empty_like(dq), torch.empty_like(dq)
    record("mf_dk", ck._mf_bank_q2_bwd_dk_kernel[(64, 2, bt)](
        *replay, dk_prev, dk_best, *dims, **dict(g42._TILE, BLOCK_K=64),
        num_warps=4, num_stages=3))
    grad = torch.empty_like(phi)
    record("mf_scatter", ck._mf_bank_scatter_reduce_kernel[(512, bt)](
        dq, dk_prev, dk_best, tp, tb, grad, t, n * c, BLOCK_E=1024, num_warps=4))
    return grad, dscale.sum().reshape(1), dz.sum().reshape(1)


class _Dispatch:
    def __init__(self, owner, key):
        self.owner, self.key = owner, key
        self.native = g45._NATIVE[key]
        native_tile, native_opts = g45._launch(key, False)
        self.expected = dict(**native_tile, **native_opts)
        tile, opts = g45._launch(key, True)
        self.opts = dict(**tile, **opts)
        self.extent = 4096 // tile["BLOCK_K" if key == "dk" else "BLOCK_Q"]

    def __getitem__(self, grid):
        original = self.native[grid]

        def launch(*args, **kwargs):
            if self.owner.owns_trunk() and kwargs == self.expected:
                shape = _geometry(self.key, args)
                if shape and grid == (64, shape[0] * shape[1]):
                    b, t = shape
                    with torch.cuda.device(args[0].device):
                        binary = _ACV[self.key][self.extent, b*t](*args[:-5], B=b, T=t, **self.opts)
                    self.owner.record("acv_" + self.key, binary)
                    return binary
            return original(*args, **kwargs)
        return launch


def _adapt_bridge(bridge):
    """Keep PR-2G adapters on the G39 lease, including when it outlives G53."""
    if not bridge.fast or bridge._closed or getattr(bridge, "_g53_adapted", False):
        return
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    raw = bridge.student
    if isinstance(raw, torch.nn.parallel.DistributedDataParallel):
        raw = raw.module
    with ExitStack() as adapters:
        adapters.enter_context(g52._decoder_scope())
        for module in bridge.teacher.modules():
            if isinstance(module, g46.attn.FlashAttention3D):
                g52._adapt_teacher_qkv(module, adapters)
        for block in raw.blocks:
            if isinstance(block.mixer, g46.attn.FlashAttention3D):
                g52._adapt_student_attention(block.mixer, adapters, g29)
        bridge._g53_adapted = True
        adapters.callback(delattr, bridge, "_g53_adapted")
        bridge._stack.enter_context(adapters.pop_all())


class _State:
    def __init__(self):
        self.hits = dict.fromkeys(_ROLES, 0)
        self.binaries = {}
        self.owned = []
        self.checkpoints = []

    def owns_trunk(self):
        return self is _ACTIVE and g46._current is self.trunk

    def record(self, key, binary):
        self.hits[key] += 1
        self.binaries[key] = binary

    def bind(self, stack, owner, slot, new):
        self.owned.append((owner, slot, new))
        g49._swap(stack, owner, slot, new)

    def corr(self, stack):
        original = getattr(ck, g42._SLOT)
        if (original.__module__ != ck.__name__ or original.__name__ != g42._SLOT
                or hasattr(original, "__wrapped__") or any(
                    getattr(ck, g45._SLOTS[k]) is not g45._NATIVE[k] for k in _ACV)):
            raise RuntimeError("unexpected correlation provider")

        def backward(*args, **kwargs):
            if self.owns_trunk() and not kwargs and _geometry("mf", args):
                with torch.cuda.device(args[0].device):
                    return _mf_backward(self.record, *args)
            return original(*args, **kwargs)

        self.bind(stack, ck, g42._SLOT, backward)
        for key in _ACV:
            self.bind(stack, ck, g45._SLOTS[key], _Dispatch(self, key))

    def _scoped(self, original, factory):
        fast = factory(original)

        @wraps(original)
        def call(*args, **kwargs):
            return (fast if self.owns_trunk() else original)(*args, **kwargs)
        return call

    def decoder(self, stack, model):
        # Mirror the bank-free G37 policy of G49 v2. Avoid also installing
        # its T=16-only G42 and G45 dispatchers over the same kernel slots.
        from second_opt.vos.gmoe.layers import VideoGroupedMoE

        models = g46.models
        self.bind(stack, models, "_drop_path", self._scoped(models._drop_path, g37._drop_path))
        self.bind(stack, VideoGroupedMoE, "forward", self._scoped(VideoGroupedMoE.forward, g37._moe_forward))
        if model is not None:
            for path, leaf in g37._regions(model, True):
                if path in g49._BANK_FREE_CHECKPOINTS:
                    method = MethodType(self._scoped(leaf.forward.__func__, g37._checkpoint_method), leaf)
                    self.bind(stack, leaf, "forward", method)
                    self.checkpoints.append(path)

    def bridges(self, stack):
        stack.enter_context(g52._decoder_scope())
        cls = g52.g39.LiveKDBridge
        init, read_write = cls.__init__, cls._read_write

        @wraps(init)
        def acquire(bridge, *args, **kwargs):
            try:
                init(bridge, *args, **kwargs)
            finally:
                # Even a failed G29 acquisition can re-register the torch op.
                with g46._LOCK:
                    if self.owns_trunk():
                        self.trunk.bind_lab_g1()
            if self.owns_trunk():
                try:
                    _adapt_bridge(bridge)
                except BaseException:
                    bridge.close()
                    raise

        @wraps(read_write)
        def read(bridge, *args, **kwargs):
            # Both teacher_chunk and __call__ enter here under the bridge
            # lock. This also covers bridges constructed before G53.
            if self.owns_trunk():
                _adapt_bridge(bridge)
            return read_write(bridge, *args, **kwargs)

        self.bind(stack, cls, "__init__", acquire)
        self.bind(stack, cls, "_read_write", read)


def g53_status():
    with g46._LOCK:
        s = _ACTIVE
        return dict(wave=_WAVE, version=_VERSION, installed=s is not None,
                    active=s is not None and all(getattr(o, k, None) is v for o, k, v in s.owned)
                    and s.trunk is g46._current and s.trunk.lab_bound() and g46.g46_status()["active"],
                    kernel_hits=s.hits.copy() if s else {}, checkpoints=list(s.checkpoints) if s else [],
                    ptx_sha256={k: g45._ptx_hash(v) for k, v in s.binaries.items()} if s else {})


@contextmanager
def install_g53(model=None, optimizer=None, *, enable_g24a1=_DEFAULT_G24A1):
    """Acquire the PR-2G control stack. G39 and G53 can close independently."""
    global _ACTIVE
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("expected nn.Module or None")
    if type(enable_g24a1) is not bool:
        raise TypeError("enable_g24a1 must be a bool")
    if getattr(getattr(model, "config", None), "objbank_mode", "none") != "none":
        raise ValueError("G53 requires objbank_mode=none")
    with g46._LOCK, ExitStack() as stack:
        _check_source()
        _reject_bank_providers()
        if _ACTIVE or g37.g37_status()["installed"] or g49.g49_status()["installed"]:
            raise RuntimeError("incompatible provider already installed")
        g49._reject_preinstalled_levers(model, optimizer)
        s = _State()
        stack.callback(s.owned.clear)
        s.corr(stack)
        s.decoder(stack, model)
        s.trunk = stack.enter_context(_trunk(model, optimizer, enable_g24a1=enable_g24a1, long=True))
        s.bridges(stack)
        _ACTIVE = s
        lease = stack.pop_all()
    try:
        yield s
    finally:
        with g46._LOCK:
            _ACTIVE = None
            lease.close()


def _attention_eligible(q, k, v, o, do, stats, qs, bs, sm, dtype):
    if q.ndim != 4:
        return False
    b, _, nq, _ = q.shape
    t = (nq - 8) // 4096
    if (b not in (1, 2) or t not in _FRAMES or q.shape != (b, 16, 8 + t * 4096, 128)
            or k.shape != (b, 16, 4104 + (t - 1) * 1024, 128)):
        return False
    if (v.shape != k.shape or o.shape != q.shape
            or do.shape != q.shape or stats.shape != (*q.shape[:3], 1)
            or qs.shape != (4,) or bs.shape != (3,) or dtype != g30._BF or o.dtype != g30._BF
            or not 0 < abs(sm) <= 1 or not g30._sm103(q)):
        return False
    blhd = not q.is_contiguous()
    return (all(t.dtype == g30._FP8 for t in (q, k, v, do))
            and all(t.dtype == torch.float32 and t.is_contiguous() for t in (stats, qs, bs))
            and all(g30._physical(t, blhd).is_contiguous() for t in (q, k, v, o, do))
            and all(t.device == q.device and g30._valid_raw_tensor(t) and t.data_ptr() % 16 == 0
                    for t in (q, k, v, o, do, stats, qs, bs)))


def _attention(state, original, *args, **kw):
    ds_amax_ptr = kw.get("ds_amax_ptr", 0)
    if kw.keys() <= {"ds_amax_ptr"} and len(args) == 10 and _attention_eligible(*args):
        dev = args[0].device
        slot = g46._ds_slot(dev, ds_amax_ptr) if ds_amax_ptr else None
        if not ds_amax_ptr or slot is not None:
            # G46 launches 960 guard and 256 KV CTAs. Its loops stop at
            # B*H, so excess CTAs at B=1 contribute zero to the max.
            with torch.cuda.device(dev), g30._no_amp():
                result = g46._bwd_pad128(original, args, slot)
            state.hit("bwd_pad128")
            return result
    return original(*args, **kw)


def _norm(state, original, block, x_base, pending_res, *, thw, n_prefix_tokens,
          return_y, attn_mask=None, salience_map=None):
    mx = block.mixer
    b = x_base.shape[0]
    t = thw[0] if thw else 0
    nq, nk = 8 + 4096 * t, 4104 + (t - 1) * 1024
    if (block.kind == "A" and b in (1, 2) and t in _FRAMES and thw == (t, 64, 64) and n_prefix_tokens == 8
            and not return_y and attn_mask is None and salience_map is None
            and x_base.shape == (b, nq, 2048) and g30._sm103(x_base)
            and x_base.dtype in (torch.bfloat16, torch.float32)
            and isinstance(mx, g46.attn.FlashAttention3D) and mx.asym_kv_pool
            and mx.asym_kv_stride == 2 and mx.asym_kv_min_hw <= 64 and not mx.asym_kv_topk_k
            and not mx.is_causal and not getattr(block, "_nvfp4_qkv_enabled", False)
            and not getattr(mx, "_skip_fused_shared_qkv", False) and not g26a._has_any_hooks(mx)
            and g26a._is_5b_rmsnorm_only(block.norm1)
            and all(type(lin) is torch.nn.Linear and g26a._is_standard_linear(lin)
                    for lin in (mx.wq, mx.wk, mx.wv))):
        block._nvfp4_qkv_ring_rotated_this_step = False
        # G29 can redirect the Python helper. Select the audited op by schema.
        x = x_base.reshape(-1, 2048)
        res = pending_res.reshape_as(x) if pending_res is not None else x.new_empty(0)
        code = g26a._current_autocast_lin_code(x.device)
        with g26a._disable_all_autocast():
            total, _, _, _, q, k, v = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
                x, res, block.norm1.weight, mx.wq.weight, mx.wk.weight, mx.wv.weight,
                b, nq, 8, t, 64, 64, 2, float(block.norm1.eps), pending_res is not None, code,
            )
        return (total.view_as(x_base) if pending_res is not None else x_base,
                None, q.view(b, nq, -1), k.view(b, nk, -1), v.view(b, nk, -1), True)
    return original(block, x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens,
                    return_y=return_y, attn_mask=attn_mask, salience_map=salience_map)


def _prefft(state, original, *args, **kw):
    if (not kw and len(args) == 17 and args[0].is_cuda and args[0].ndim == 5
            and args[0].shape[0] in (1, 2) and args[0].shape[1] in _FRAMES
            and args[0].shape[2:] == (64, 64, 2048)):
        return g26b.g26_pre_fft_btchw_saved_bwd(original, *args)
    return original(*args, **kw)


def _fft(state, original, z, kern_hw, shortcut, crop_h, crop_w, fft_size):
    if (z.ndim == 5 and z.shape[0] in (1, 2) and z.shape[1] in _FRAMES
            and z.shape[2:] == (2048, 64, 64) and g30._sm103(z)
            and g24.eligible(z, kern_hw, shortcut, crop_h, crop_w, fft_size)):
        return g24.g24_hyena64_conv(z, kern_hw, shortcut, crop_h, crop_w)
    return original(z, kern_hw, shortcut, crop_h, crop_w, fft_size)


class _LongTrunk(g46._Installation):
    """Use G46's binding and ownership logic with PR-2G geometry gates."""
    def install(self):
        # Run last on both normal release and partial installation failure.
        self.stack.callback(self._retire)
        super().install()

    def _retire(self):
        self.model = self.optimizer = None
        self.patches.clear()

    def lab_bound(self):
        lab = sys.modules.get(g45.__package__ + ".hyena_a_to_h_and_seam_fusions")
        return lab is None or any(owner is lab and key == "_impl_pre_fft_btchw_saved_bwd"
                                  for owner, key, _ in self.patches)

    def bind_lab_g1(self):
        if not self.lab_bound():
            lab = sys.modules[g45.__package__ + ".hyena_a_to_h_and_seam_fusions"]
            self.bind(lab, "_impl_pre_fft_btchw_saved_bwd", g46._prefft)

    def _wrapper(self, original, dispatch):
        adapted = {g46._norm: _norm, g46._attention: _attention, g46._prefft: _prefft, g46._fft: _fft}
        return super()._wrapper(original, adapted.get(dispatch, dispatch))


def _audit_ptx(ptx, name):
    with patch.object(g45, "_WORK", _WORK):
        row = g45._audit_ptx(ptx, name)
    if name.startswith("_g53_") and not row["tcgen05_mma"]:
        raise RuntimeError(f"missing tcgen05.mma in {name}")
    return row


def _cases(b, t):
    for key, (fn, sig, tile, opts) in zip(_MF, g42._audit_cases(), strict=True):
        # Triton specializes i32 arguments on divisibility by 16. At T=24
        # neither T nor (for B=1) BT carries that alignment guarantee.
        dims = [t, 4096 * 128] if key == "scatter" else [b*t, t, 4096, 128]
        if key in ("drow", "dq"):
            dims.append(128)
        args = sig.split()
        yield "mf_" + key, fn, args, [16] * (len(args) - len(dims)) + dims, tile, opts
    types = {torch.bfloat16: "*bf16", torch.float32: "*fp32", torch.uint8: "*u8", torch.int32: "*i32"}
    for key, fn in _ACV.items():
        args = [types[dt] for _, dt in _layout(key, b, t)]
        tile, opts = g45._launch(key, True)
        yield "acv_" + key, fn, args, [16] * len(args), dict(B=b, T=t, **tile), opts


def audit_sm103a():
    """Assemble each distinct specialization and retain a mapping for all six shapes."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    _WORK.mkdir(parents=True, exist_ok=True)
    rows = {}
    for b in (1, 2):
        for t in _FRAMES:
            for key, fn, args, dims, tile, opts in _cases(b, t):
                sig = dict(zip(fn.arg_names, args + ["constexpr"] * len(tile), strict=True))
                attrs = {(i,): [["tt.divisibility", 16]] for i, v in enumerate(dims) if v % 16 == 0}
                src = ASTSource(fn, signature=sig, constexprs=tile, attrs=attrs)
                binary = triton.compile(src, target=GPUTarget("cuda", 103, 32),
                                        options=dict(opts, enable_fp_fusion=True))
                digest = g45._ptx_hash(binary)
                if digest not in rows:
                    rows[digest] = dict(_audit_ptx(binary.asm["ptx"], fn.__name__),
                                        role=key, shapes=[], shared_bytes=binary.metadata.shared,
                                        **tile, **opts)
                rows[digest]["shapes"].append([b, t])
    return list(rows.values())


_DECODER_KERNELS = ("_batch_scale_kernel", "_square_kernel", "_cap_scale_kernel", "_cap_muladd_kernel")
_PREFFT_KERNELS = dict(qk_bwd="_g26_dw1d_qk_bwd_kernel", v_bwd="_g26_dw1d_v_bwd_kernel",
                       dw2d="_g26_dw2d_bwd_fused_kernel")


def _trunk_inventory(variant):
    if variant == "bare":
        return {}
    # The pilot runs both temporal shifts and one residual layout. Training
    # uses the noncausal shift with and without a pending residual.
    counts = dict.fromkeys(g46._KERNELS, 1)
    if variant == "isolated":
        counts.update(_g26_dw1d_qk_bwd_kernel=2, _g26_dw1d_v_bwd_kernel=2)
    else:
        counts.update(dict.fromkeys(_DECODER_KERNELS, 1))
        counts.update(_g26_add_rmsnorm_fwd_kernel=2, _g26_rmsnorm_asymkv_unpool_dsum_bwd_kernel=2)
    if variant in ("isolated", "g24a1"):
        counts["_g24_conv_kernel"] = 2
    else:
        del counts["_g24_conv_kernel"], counts["_g24_dk_kernel"]
    return counts


def _trunk_audit(*, training=False):
    """Inspect the device cache after real calls, including B=1 and T=24."""
    g42._gpu()
    kernels = list(g46._KERNELS)
    if training:
        kernels.extend(_DECODER_KERNELS)
    rows = {}
    for name in kernels:
        provider = next(p for p in (g26a, g26b, g24, g46.hyena_nd, g37) if hasattr(p, name))
        cache = getattr(provider, name).device_caches[torch.cuda.current_device()][0]
        for binary in cache.values():
            if name == "_q3_crms_bhl_kernel" and binary.src.signature["z_ptr"] != "*bf16":
                continue
            if binary.n_spills:
                raise RuntimeError(f"runtime spills in {name}")
            digest = g45._ptx_hash(binary)
            rows[digest] = _audit_ptx(binary.asm["ptx"], name)
    if not training and {r["kernel"] for r in rows.values()} != set(kernels):
        missing = set(kernels) - {r["kernel"] for r in rows.values()}
        raise RuntimeError(f"incomplete G46 and G24-A1 launches {sorted(missing)}")
    return list(rows.values())


def _paths():
    vos = _SRC / "second_opt/vos"
    paths = dict(module=_MODULE, tests=_TESTS, spec=_SPEC, harness=g49._HARNESS,
                 g1_lab=_MODULE.with_name("hyena_a_to_h_and_seam_fusions.py"),
                 g29_student=_MODULE.with_name("g29_128m_fp8_staircase_and_fast_teacher_v2_sm103.py"),
                 mirror=_SRC.parent / ".mirrored_commit",
                 acv_q2_sm103=vos / "sm103_speedups/acv_q2_sm103.py",
                 walnut=vos / "sm103_speedups/g13_walnut_fast_stack_v1.py",
                 train_vos=vos / "train_vos.py", graft_harness=vos / "graft_harness.py")
    providers = dict(g24=g24, g26a=g26a, g26b=g26b, g30=g30, g35=g46.g35, g36=g46.g36,
                     g37=g37, g42=g42, g45=g45, g46=g46, g49=g49, g52=g52, g39=g52.g39, g34=g52.g34,
                     ptx_barrier_scan=g45.ptx_barrier_scan, **g46._UPSTREAM)
    paths.update({key: Path(m.__file__).resolve() for key, m in providers.items()})
    paths.update({p.stem: p for p in sorted((_SRC.parent / "tests").glob("test_pr2[bcdefg]_*.py"))})
    return paths


def files_sha256():
    return {name: _sha(path) for name, path in _paths().items()}


def _verify():
    _check_source()
    hashes = files_sha256()
    pins = dict(g46._PINNED, g46="bc472b955e03bdb22202699ded70496667e5807d3a8138c3c4a4127744f68e93",
                spec="1d59fe3128d71c92f3af2a02d90b92698baa75b87f5204411a2ea52c27f64215")
    for key in ("g24", "g26a", "g26b", "g30", "g37", "g42", "g45", "g46", "g49",
                "corr_kernels", "g1", "g1_lab", "g29_student", "hyena_nd", "ptx_barrier_scan", "spec"):
        if hashes[key] != pins[key]:
            raise RuntimeError(f"source changed for {key}")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_REPO):
        raise RuntimeError("tracked edits present")
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("test file predates G53")
    return hashes


def _variants(t):
    return ("g46", "g24a1") if t == 16 else ("bare", "g53")


def _check_row(row, t, variant, warmup, iters):
    cfg = _spec(_ARM)
    ga = 2 if t == 16 else 4
    expected = dict(hw=1024, frames=t, variant=variant, arm=_ARM, mbs=4//ga, ga=ga, seed=1414,
                    mode="none", chunk_carry_len=3, writer_aux_weight=0.0, model_ref_img_size=512,
                    preset=cfg["model_preset"], optimizer=cfg["optimizer"], graph_breaks=0,
                    enable_g24a1=variant == "g24a1", warmup=warmup, iters=iters)
    for name, value in expected.items():
        if row.get(name) != value or type(row[name]) is not type(value):
            raise ValueError(f"{variant} T={t} incorrect {name}: {row.get(name)}")
    samples, losses = row["step_ms"], row[_LOSSES]
    if (len(samples) != iters or len(losses) != warmup + iters
            or not all(g46._finite(x) for x in losses)
            or not all(g46._finite(x) and x > 0 for x in (*samples, row["peak_alloc_GiB"]))
            or statistics.mean(samples) != row["ms_per_step"] or row["unique_graphs"] < 1
            or statistics.median(samples) != row["median_ms_per_step"]
            or "GB300" not in row["gpu"] or not row["fast_stack"]):
        raise ValueError(f"invalid samples or graphs for {variant} T={t}")
    calls = (warmup + iters) * ga
    trunk = row["g46"]
    expected = {k: 4 * calls if variant != "bare" and (k != "tc_fft128" or variant == "g24a1") else 0
                for k in g46._counters()}
    if trunk["active"] != (variant != "bare") or trunk["kernel_hits"] != expected:
        raise ValueError(f"trunk launches {trunk['kernel_hits']} expected {expected}")
    if t == 16:
        if (not row["g49"]["active"] or row["g49"]["enable_bank"] or row["g42_hits"] != calls
                or row["g45_hits"] != dict.fromkeys(_ACV, 2 * calls)):
            raise ValueError("missing G49 v2 baseline")
    elif variant == "g53":
        status = row["g53"]
        expected = {**{"mf_" + k: calls for k in _MF}, **{"acv_" + k: 2*calls for k in _ACV}}
        if (not status["active"] or not status["installed"] or status["version"] != _VERSION
                or status["kernel_hits"] != expected
                or status["checkpoints"] != list(g49._BANK_FREE_CHECKPOINTS)):
            raise ValueError(f"incorrect G53 launches {status}")
    elif row["g53"]["installed"] or row["g49"]["installed"] or row["g42_hits"] or any(row["g45_hits"].values()):
        raise ValueError("bare PR-2G contains lab overrides")


def _compare(base, fast, t, warmup=6, iters=6):
    for variant, row in zip(_variants(t), (base, fast), strict=True):
        _check_row(row, t, variant, warmup, iters)
    for key in ("gpu", "parameters", "graft_tensors", "fast_stack", "files_sha256"):
        if base[key] != fast[key]:
            raise ValueError(f"unpaired {key}")
    delta = [abs(x - y) for x, y in zip(base[_LOSSES], fast[_LOSSES], strict=True)]
    passed = delta[0] <= (_LIMIT if t == 16 else 0.) and delta[1] <= _LIMIT
    saved = base["ms_per_step"] - fast["ms_per_step"]
    return dict(baseline=base["variant"], candidate=fast["variant"], baseline_ms=base["ms_per_step"],
                candidate_ms=fast["ms_per_step"], ms_saved_per_step=saved, delta_ms_per_step=-saved,
                peak_alloc_GiB=[base["peak_alloc_GiB"], fast["peak_alloc_GiB"]],
                graph_breaks=[base["graph_breaks"], fast["graph_breaks"]],
                step0=delta[0], step1=delta[1], loss_abs_deltas=delta, loss_gate_pass=passed,
                delta_ms_median=fast["median_ms_per_step"] - base["median_ms_per_step"])


def _pair(rows, t, warmup, iters):
    a, b = _variants(t)
    return dict(order=list(rows), results=rows, comparison=_compare(rows[a], rows[b], t, warmup, iters))


def _summarize(pairs):
    comps = [p["comparison"] for p in pairs]
    return dict(ms_saved_per_step=statistics.mean(c["ms_saved_per_step"] for c in comps),
                baseline_ms=statistics.mean(c["baseline_ms"] for c in comps),
                candidate_ms=statistics.mean(c["candidate_ms"] for c in comps),
                peak_alloc_GiB=[max(c["peak_alloc_GiB"][i] for c in comps) for i in range(2)],
                step0=max(c["step0"] for c in comps), step1=max(c["step1"] for c in comps),
                loss_gate_pass=all(c["loss_gate_pass"] for c in comps))


def _save(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=_WORK, delete=False) as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write("\n")
    os.replace(fp.name, path)


def _run_cmd(label, args, **env):
    log = _WORK / (label + ".log")
    with log.open("w") as stream:
        proc = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=_WORK,
                              env=dict(os.environ, **env), stdout=stream, stderr=subprocess.STDOUT)
    output = log.read_text()
    if proc.returncode:
        raise RuntimeError(f"{label} failed, see {log}\n{output[-4000:]}")
    return output


def _pytest(label, *, regression=False, gpu=False, local=False):
    env = {} if gpu else {"CUDA_VISIBLE_DEVICES": ""}
    if regression:
        args = ["-c", f"from {_TESTS.stem} import _regression; raise SystemExit(_regression(local={local}))"]
    else:
        # A prior report may refer to older sources. Only verify the new
        # report once all workers have finished and it has been published.
        args = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=",
                "-k", "not test_saved_report_if_present", _TESTS]
    if gpu:
        (_WORK / "isolated.json").unlink(missing_ok=True)
        env["G53_EVIDENCE"] = str(_WORK / "isolated.json")
    out = _run_cmd(label, args, **env)
    match = re.search(r"^(\d+ passed(?:, \d+ skipped)?(?:, \d+ deselected)?)", out, re.M)
    if (not match or (gpu and "skipped" in match[1])
            or not match[1].endswith(", 1 deselected")
            or (regression and match[1] != "318 passed, 1 deselected")):
        raise RuntimeError(f"incomplete {label} tests")
    print(label, match[1], flush=True)
    return match[1]


def _run(t, variant, order, warmup, iters):
    stem = f"{order}_{t}_{variant}"
    print("Running", stem, flush=True)
    path = _WORK / (stem + ".json")
    _run_cmd(stem, [_MODULE, "--worker", variant, "--frames", t, "--order", order,
                    "--warmup", warmup, "--iters", iters])
    row = json.loads(path.read_text())
    if row["files_sha256"] != _verify():
        raise RuntimeError("training inputs changed")
    print(stem, row["ms_per_step"], row["peak_alloc_GiB"], row["graph_breaks"],
          row[_LOSSES][:2], row["g46"]["kernel_hits"], flush=True)
    return row


def _training_pair(t, order, warmup, iters):
    names = _variants(t)
    if order == "reverse":
        names = names[::-1]
    pair = _pair({k: _run(t, k, order, warmup, iters) for k in names}, t, warmup, iters)
    print(order, t, pair["comparison"], flush=True)
    return pair


def _validate_ptx(rows, inventory=None):
    if not isinstance(rows, list) or (not rows and inventory != {}):
        raise ValueError("missing PTX audit")
    digests = {}
    for r in rows:
        digest, modes = r.get("ptx_sha256"), r.get("by_mode")
        zero = ("stack", "spill_stores", "spill_loads")
        if (r.get("target") != "sm_103a" or not isinstance(digest, str)
                or not re.fullmatch("[0-9a-f]{64}", digest) or digest in digests
                or any(type(r.get(k)) is not int or r[k] for k in (*zero, "atomics", "div64", "pred_barriers"))
                or not isinstance(modes, dict) or modes.keys() != g42._MODES.keys()
                or r["spill_bytes_by_mode"] != dict.fromkeys(g42._MODES, 0)
                or any(type(v.get("registers")) is not int or not 0 < v["registers"] <= 255
                       or any(type(v.get(k)) is not int or v[k] for k in zero) for v in modes.values())
                or r.get("registers_by_mode") != {k: v["registers"] for k, v in modes.items()}):
            raise ValueError(f"unsafe binary {r['kernel']}")
        digests[digest] = r["kernel"]
    if inventory is not None and Counter(digests.values()) != inventory:
        raise ValueError(f"incorrect kernel inventory {Counter(digests.values())}")
    return digests


def _validate_long_clip(data, t, trunk):
    key = str(t)
    ddp = data["ddp"].get(key, {})
    checks = ("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic")
    ops = ("mf_fwd", "mf_bwd", "acv_fwd", "acv_bwd")
    if data["opcheck"].get(key) != {op: dict.fromkeys(checks, "SUCCESS") for op in ops}:
        raise ValueError(f"incomplete opcheck T={t}")
    if (ddp.get("backend") != "gloo" or type(ddp.get("world_size")) is not int or ddp["world_size"] != 1
            or ddp.get("static_graph") is not True or ddp.get("fullgraph") is not True
            or ddp.get("graph_breaks") != 0 or ddp.get("iterations") != 3
            or ddp.get("hits") != dict.fromkeys(_ROLES, 3)):
        raise ValueError(f"incomplete fullgraph DDP launches T={t}")
    causal = data.get("causality", {}).get(key, {})
    if (causal.get("shape") != [1, t, 64, 64, 2048] or causal.get("cutoff") != t // 2
            or causal.get("prefft_bwd") != 2 or causal.get("bwd_ts2") != 2
            or any(not g46._finite(causal.get(k)) or causal[k] != 0
                   for k in ("future_grad_max_abs", "prefix_delta_max_abs"))):
        raise ValueError(f"missing or leaking causal pre-FFT T={t}")
    prefft = {"z", "v", "dx_q", "dx_k", "dx_v", "dw_spatial", "dw_temporal", "dw_norm"}
    norms = {"total", "q", "k", "v", "dx", "dres", "dnorm", "dwq", "dwk", "dwv"}
    hashes = []
    for name, names, limit in (("norm_qkv", norms, .02), ("pad128", {"out", "dq", "dk", "dv"}, .08),
                               ("prefft", prefft, .025), ("prefft_causal", prefft, .025)):
        row = data["g46"][f"{name}_{t}"]
        errors = row["fp32_rel_l2"]
        if set(errors) != names or not all(g46._finite(x) and 0 <= x < limit for x in errors.values()):
            raise ValueError(f"invalid G46 {name} evidence")
        if name.startswith("prefft"):
            native, ptx = row["native_rel_l2"], row["ptx_sha256"]
            if (set(native) != prefft or not all(g46._finite(x) and 0 <= x < 1e-4 for x in native.values())
                    or {k: trunk.get(v) for k, v in ptx.items()} != _PREFFT_KERNELS):
                raise ValueError(f"invalid {name} comparison or PTX T={t}")
            hashes.append(ptx)
    if any(hashes[0][k] == hashes[1][k] for k in ("qk_bwd", "v_bwd")):
        raise ValueError(f"causal and noncausal temporal kernels must differ T={t}")


def _validate_pilots(report):
    rows = report["audit_sm103a"]
    data = report["isolated"]
    trunk = _validate_ptx(data["trunk_ptx"], _trunk_inventory("isolated"))
    shapes = [[b, t] for b in (1, 2) for t in _FRAMES]
    kernels = {k: fn.__name__ for k, fn, *_ in _cases(1, 16)}
    corr = _validate_ptx(rows, {fn: 1 if k.startswith("mf_") else len(shapes) for k, fn in kernels.items()})
    if (corr.keys() & trunk.keys() or any(r["kernel"] != kernels.get(r["role"])
            or (r["shapes"] != shapes if r["role"].startswith("mf_") else len(r["shapes"]) != 1)
            for r in rows)):
        raise ValueError("invalid correlation specializations")
    for b in (1, 2):
        for t in _FRAMES:
            row = data["corr"][f"{b}x{t}"]
            expected = {k for k, *_ in _cases(b, t)}
            selected = [r for r in rows if [b, t] in r["shapes"]]
            audited = {r["role"]: r["ptx_sha256"] for r in selected}
            if (set(audited) != expected or len(selected) != len(expected)
                    or any(not r["tcgen05_mma"] for r in selected if r["role"].startswith("acv_"))):
                raise ValueError("incomplete G53 PTX coverage")
            for role, counts in (("mf", (9, 3)), ("acv", (13, 4))):
                run = row[role]
                hashes = {k: v for k, v in audited.items() if k.startswith(role + "_")}
                if (run["ptx_sha256"] != hashes or run["hits"] != dict.fromkeys(hashes, 1)
                        or set(run["fwd_bwd_ms"]) != {"pr2g", "g53"}):
                    raise ValueError(f"unaudited {role} binary B={b} T={t}")
                for samples in run["fwd_bwd_ms"].values():
                    if len(samples) != 6 or not all(g46._finite(x) and x > 0 for x in samples):
                        raise ValueError("invalid isolated timings")
                for phase, n in zip(("fwd", "bwd"), counts, strict=True):
                    check = run[phase]
                    if (check["tensors"] != n or check["compared_bytes"] <= 0
                            or check["differing_bytes"] or check["max_abs"]):
                        raise ValueError(f"drift in {role} {phase}")
    for t in (24, 32):
        _validate_long_clip(data, t, trunk)
    fft = data["g24a1"]
    by_shape = fft.get("by_shape", {})
    if set(by_shape) != {f"{b}x{t}" for b, t in _FFT_SHAPES}:
        raise ValueError("incomplete FFT coverage")
    for shape, row in by_shape.items():
        errors = row.get("fp32_rel_l2", {})
        if (row.get("tc_fft128") != 1 or set(errors) != {"out", "dx", "dk", "dshortcut"}
                or not all(g46._finite(x) and 0 <= x < .02 for x in errors.values())
                or (shape == "2x16" and errors != fft.get("fp32_rel_l2"))):
            raise ValueError(f"invalid FFT evidence for {shape}")
    return {**corr, **trunk}


def _validate(report):
    if (report["version"] != _VERSION or report["wave"] != _WAVE or report["stale_sections"] != []
            or report["source"] != str(_SRC) or report["commit"] != _COMMIT
            or report["files_sha256"] != _verify() or report["warmup"] != 6 or report["iters"] != 6
            or report["file_paths"] != {k: str(v) for k, v in _paths().items()}
            or report["gpu_index"] != 1 or report["cuda_device_order"] != "PCI_BUS_ID"
            or report["cuda_visible_devices"] != "1" or "GB300" not in report["gpu"]
            or report["tests"]["regression"] != "318 passed, 1 deselected"
            or not re.fullmatch(r"[1-9]\d* passed, 1 deselected", report["tests"]["gpu1"])):
        raise ValueError("stale or incomplete G53 evidence")
    combined = _validate_pilots(report)
    for t in _FRAMES:
        bench = report["benchmarks"][str(t)]
        pairs = [bench[order] for order in ("forward", "reverse")]
        by_variant = {}
        for names, pair in zip((_variants(t), _variants(t)[::-1]), pairs, strict=True):
            if (tuple(pair["order"]) != names or tuple(pair["results"]) != names
                    or _pair(pair["results"], t, 6, 6) != pair):
                raise ValueError("unpaired runs")
            for row in pair["results"].values():
                if row["files_sha256"] != report["files_sha256"] or row["gpu"] != report["gpu"]:
                    raise ValueError("worker provenance mismatch")
                variant = row["variant"]
                runtime = _validate_ptx(row["runtime_audit"], _trunk_inventory(variant))
                if (by_variant.setdefault(variant, runtime) != runtime
                        or any(combined.setdefault(digest, name) != name for digest, name in runtime.items())):
                    raise ValueError("inconsistent runtime PTX specializations")
                if row["variant"] == "g53":
                    op = report["isolated"]["corr"][f"1x{t}"]
                    if row["g53"]["ptx_sha256"] != {**op["mf"]["ptx_sha256"], **op["acv"]["ptx_sha256"]}:
                        raise ValueError("training did not run the audited PTX")
        if bench["summary"] != _summarize(pairs):
            raise ValueError("summary mismatch")
        if t != 16 and not bench["summary"]["loss_gate_pass"]:
            raise ValueError(f"loss gate failed at T={t}")
    # V1's 44 specializations plus causal QK and V temporal backward.
    if len(combined) != 46:
        raise ValueError(f"expected 46 distinct G53 PTX digests, got {len(combined)}")
    fft = report["benchmarks"]["16"]["summary"]
    if report["enable_g24a1_default"] != fft["loss_gate_pass"] or _DEFAULT_G24A1 != fft["loss_gate_pass"]:
        raise ValueError("G24-A1 default does not match both orders")


def _pilot():
    g42._gpu()
    hashes = _verify()
    gpu = _pytest("gpu1", gpu=True)
    data = json.loads((_WORK / "isolated.json").read_text())
    report = dict(wave=_WAVE, version=_VERSION, stale_sections=[], commit=_COMMIT, source=str(_SRC),
                  files_sha256=hashes, file_paths={k: str(p) for k, p in _paths().items()},
                  source_commit=_COMMIT[:7], source_revision=_COMMIT,
                  gpu_guard="flock -E 98 -w 3600 /tmp/gb300_gpu1.lock /home/catid/hnet/video/safe_run_guarded.sh",
                  cuda_device_order=os.environ["CUDA_DEVICE_ORDER"],
                  cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                  arm=_ARM, gpu=g42._gpu(), gpu_index=1, torch=torch.__version__, triton=triton.__version__,
                  ptxas_modes=g42._MODES, audit_sm103a=audit_sm103a(), isolated=data,
                  tests=dict(gpu1=gpu))
    _validate_pilots(report)
    return report


def _cpu_gates():
    hashes = _verify()
    cpu = _pytest("cpu")
    donor = Path(_spec(_ARM)["resume_from_fork"])
    try:
        raw = _pytest("regression", regression=True)
    except RuntimeError:
        log = (_WORK / "regression.log").read_text()
        missing = "test_pr2g_matched_4k_v294_screen_specs_parity"
        if (donor.exists() or "1 failed, 317 passed, 1 deselected" not in log
                or f"::{missing}" not in log or f"Fork directory does not exist: {donor}" not in log):
            raise
        raw = "1 failed, 317 passed, 1 deselected"
        print("External v294 fork missing, running local regression", flush=True)
        regression = _pytest("regression_local", regression=True, local=True)
        path = Path(os.environ.get("G53_DONOR_DIR", _WORK / "regression_fixture"))
    else:
        regression, path = raw, donor
    manifest = path / "fork_manifest.json"
    meta = json.loads((path / json.loads(manifest.read_text())["meta_file"]).read_text())
    return dict(files_sha256=hashes, cpu=cpu, regression=regression, original_donor_path=str(donor),
                regression_original_path=raw, regression_filter="test_pr2[bcdefg]_*.py -k 'not test_v269_specs'",
                regression_fork=dict(path=str(path), fixture=bool(meta.get("fixture", False)),
                                     manifest_sha256=_sha(manifest)))


def _bench(warmup, iters):
    from concurrent.futures import ThreadPoolExecutor

    if (warmup, iters) != (6, 6):
        raise ValueError("paired G53 evidence requires --warmup 6 --iters 6")
    with ThreadPoolExecutor(max_workers=1) as pool:
        gates = pool.submit(_cpu_gates)
        report = _pilot()
        cpu = gates.result()
    if cpu.pop("files_sha256") != report["files_sha256"]:
        raise RuntimeError("stale CPU gates")
    report["tests"].update(cpu)
    report.update(warmup=warmup, iters=iters, hw=1024, benchmarks={},
                  workload="PR-2G v302 A0, fresh weights, synthetic resident K=1 clips, fixed LR, "
                           "BF16 autocast, FP8 SDPA, regional fullgraph, single GPU. No EMA or data loading.",
                  measurement="Synchronized wall time per optimizer step after warmup. Positive savings "
                              "mean baseline minus candidate. Peak allocated GiB after warmup. "
                              "Each order uses fresh processes. Summaries average both order means, "
                              "taking maxima for VRAM and absolute loss deltas.")
    # Measure the gate for the independent FFT option before the long clips.
    for t in _FRAMES:
        result = report["benchmarks"][str(t)] = {}
        for order in ("forward", "reverse"):
            result[order] = _training_pair(t, order, warmup, iters)
            _save(_WORK / "progress.json", report)
        result["summary"] = _summarize([result["forward"], result["reverse"]])
    report["enable_g24a1_default"] = report["benchmarks"]["16"]["summary"]["loss_gate_pass"]
    _validate(report)
    _save(_OUTPUT, report)
    _verify_report()


def _verify_report():
    report = json.loads(_OUTPUT.read_text())
    _validate(report)
    if not _MODULE.stat().st_mtime_ns < _TESTS.stat().st_mtime_ns < _OUTPUT.stat().st_mtime_ns:
        raise RuntimeError("stale G53 timestamps")
    for root in (_MODULE.parent, _SRC.parent, _WORK):
        if next(root.rglob("*.pyc"), None):
            raise RuntimeError(f"bytecode under {root}")
    print({t: row["summary"] for t, row in report["benchmarks"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("audit", "pilot", "bench", "verify"):
        action.add_argument("--" + name, action="store_true")
    action.add_argument("--worker", choices=("bare", "g53", "g46", "g24a1"), help=argparse.SUPPRESS)
    parser.add_argument("--frames", choices=_FRAMES, type=int)
    parser.add_argument("--order", choices=("forward", "reverse"))
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=6)
    args = parser.parse_args()
    if args.worker:
        if args.frames is None or args.order is None or args.worker not in _variants(args.frames):
            parser.error("invalid benchmark worker")
        hashes = _verify()
        row = _worker(args.frames, args.worker, args.warmup, args.iters)
        row.update(files_sha256=hashes, runtime_audit=_trunk_audit(training=True) if args.worker != "bare" else [])
        if _verify() != hashes:
            raise RuntimeError("source changed while training")
        _save(_WORK / f"{args.order}_{args.frames}_{args.worker}.json", row)
    elif args.verify:
        _verify_report()
    elif args.audit:
        print(json.dumps(audit_sm103a(), indent=2))
    elif args.pilot:
        report = _pilot()
        report["fft_pair"] = _training_pair(16, "forward", args.warmup, args.iters)
        _save(_WORK / "pilot.json", report)
    else:
        _bench(args.warmup, args.iters)


if __name__ == "__main__":
    main()
