#!/usr/bin/env python3
"""Tests + acceptance gate for G14-A `g14_det_ddp_cpp_and_okls_sm103.py`.

Modes:
  python test_g14_det_ddp_cpp_and_okls_sm103.py cpu      patcher semantics (refcount / buried-safe / layering over G13)
  python test_g14_det_ddp_cpp_and_okls_sm103.py gpu      kernel parity vs the A5-cpp pack/unpack, single-rank NCCL DDP
                                                         grads bitwise == A5-cpp, deterministic ZClip norm (14 and
                                                         96 buckets, overflow fold), verify-gate accept/reject, hook
                                                         overhead vs A5-cpp / G13-py, OKLS staging NaN fix (lab +
                                                         launched bg mode, cg path, zero_init helper, parity)
  python test_g14_det_ddp_cpp_and_okls_sm103.py ptxas    0/0/0 B spills (-O3 & RA2), 0 barriers, 0 atomics (CPU only)
  python test_g14_det_ddp_cpp_and_okls_sm103.py ddp2node --g13 {0,1,2} --g14 {0,1} --steps 50   (run_2node.sh)
  python test_g14_det_ddp_cpp_and_okls_sm103.py ddp2node_overhead     cross-node interleaved hook overhead (run_2node.sh)
JSON: --json OUT (cpu / gpu / ptxas sections); ddp2node writes --json from rank 0 under ddp2node_g13{X}_g14{Y}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as G13  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g14_det_ddp_cpp_and_okls_sm103 as D  # noqa: E402
import test_g13_det_muon_zclip_sm103 as T13  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

HAS_CUDA = torch.cuda.is_available()
RESULTS: dict[str, Any] = {}
SCRATCH = Path(os.environ.get("G14_SCRATCH", "/home/catid/gb300_runs/alf_128m/cache/tmp_g14"))
_skip = T13._skip
_Skip = T13._Skip
bitwise_equal = T13.bitwise_equal


def _need_cuda() -> None:
    if not HAS_CUDA:
        _skip("CUDA not available")


# ---------------------------------------------------------------------------------------------------------------
# CPU: patcher semantics
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_patcher_refcount_buried_layering():
    from second_opt.optimizers import okls
    from second_opt.vos import ema_clip as ec
    o_reg = ec.register_bf16_zclip_comm_hook
    o_ens = okls.OKLSOptimizer.__dict__["_ensure_stag_bg_buffers_"]
    o_sl = okls.OKLSOptimizer.__dict__["_refresh_it_cancels_slice_"]
    assert D.install_g14_det_ddp_cpp_and_okls() == 1 and D.install_g14_det_ddp_cpp_and_okls() == 2
    st = D.g14_status()
    assert st["active"] and st["refs"] == 2
    assert {("second_opt.vos.ema_clip", "register_bf16_zclip_comm_hook"), ("OKLSOptimizer", "_ensure_stag_bg_buffers_"),
            ("OKLSOptimizer", "_refresh_it_cancels_slice_")} <= set(st["patched"]), st["patched"]
    assert ec.register_bf16_zclip_comm_hook is D.register_g14_det_cpp_bf16_zclip_comm_hook
    assert okls.OKLSOptimizer._ensure_stag_bg_buffers_.__wrapped__ is o_ens
    assert okls.OKLSOptimizer._refresh_it_cancels_slice_.__wrapped__ is o_sl
    assert D.uninstall_g14_det_ddp_cpp_and_okls() == 1 and D.g14_status()["active"]
    assert D.uninstall_g14_det_ddp_cpp_and_okls() == 0 and D.uninstall_g14_det_ddp_cpp_and_okls() == 0
    assert ec.register_bf16_zclip_comm_hook is o_reg
    assert okls.OKLSOptimizer.__dict__["_ensure_stag_bg_buffers_"] is o_ens
    assert okls.OKLSOptimizer.__dict__["_refresh_it_cancels_slice_"] is o_sl
    # layering: G13 (deterministic Python registrar) then G14 (C++) -> uninstall G14 restores G13's registrar
    G13.install_g13_det_muon_zclip()
    try:
        g13_reg = ec.register_bf16_zclip_comm_hook
        assert g13_reg is G13.g13_register_det_bf16_zclip_comm_hook
        with D.g14_det_ddp_cpp_and_okls() as s:
            assert s["active"] and ec.register_bf16_zclip_comm_hook is D.register_g14_det_cpp_bf16_zclip_comm_hook
            assert D._REPLACED[("second_opt.vos.ema_clip", "register_bf16_zclip_comm_hook")] is o_reg   # true original
        assert ec.register_bf16_zclip_comm_hook is g13_reg
        assert D._inactive_target() is g13_reg             # inactive G14 pass-through defers to the active G13 registrar
    finally:
        G13.uninstall_g13_det_muon_zclip()
    assert ec.register_bf16_zclip_comm_hook is o_reg
    # buried: a later wrapper around our OKLS wrapper survives uninstall; ours becomes a pass-through
    D.install_g14_det_ddp_cpp_and_okls()
    ours = okls.OKLSOptimizer._ensure_stag_bg_buffers_

    def later(self, db, *, M_sl, q_cnt):
        return ours(self, db, M_sl=M_sl, q_cnt=q_cnt)

    okls.OKLSOptimizer._ensure_stag_bg_buffers_ = later
    try:
        D.uninstall_g14_det_ddp_cpp_and_okls()
        st = D.g14_status()
        assert st["buried"] and not st["active"] and okls.OKLSOptimizer._ensure_stag_bg_buffers_ is later
        assert okls.OKLSOptimizer.__dict__["_refresh_it_cancels_slice_"] is o_sl and ec.register_bf16_zclip_comm_hook is o_reg
        # re-install while buried: no double wrap of the foreign wrapper's inner, and the recorded original is `later`
        D.install_g14_det_ddp_cpp_and_okls()
        assert okls.OKLSOptimizer._ensure_stag_bg_buffers_.__wrapped__ is later
        D.uninstall_g14_det_ddp_cpp_and_okls()
        assert okls.OKLSOptimizer._ensure_stag_bg_buffers_ is later
    finally:
        okls.OKLSOptimizer._ensure_stag_bg_buffers_ = o_ens
    # inactive registrar delegates to the function it replaced
    assert D._REPLACED[("second_opt.vos.ema_clip", "register_bf16_zclip_comm_hook")] is o_reg
    RESULTS["cpu_patcher"] = {"ok": True, "status": D.g14_status()}


def test_cpu_registrar_fuzz_minimal_cycle_repro():
    """#2472 minimal fuzzer repro: g14i, xpush, g14u, xpop, g14i, xpush, g14u, g14i, g14u -> calling the registrar must
    terminate (inactive G14 delegates to the true original, recorded once)."""
    from second_opt.vos import ema_clip as ec
    o_reg = ec.register_bf16_zclip_comm_hook
    stack: list[Any] = []
    sentinel = object()

    def xpush():
        prev = ec.register_bf16_zclip_comm_hook

        def X(*a, **k):
            return prev(*a, **k)

        stack.append((X, prev))
        ec.register_bf16_zclip_comm_hook = X

    def xpop():
        X, prev = stack.pop()
        if ec.register_bf16_zclip_comm_hook is X:
            ec.register_bf16_zclip_comm_hook = prev

    ops = {"g14i": D.install_g14_det_ddp_cpp_and_okls, "g14u": D.uninstall_g14_det_ddp_cpp_and_okls, "xpush": xpush, "xpop": xpop}
    seq = ["g14i", "xpush", "g14u", "xpop", "g14i", "xpush", "g14u", "g14i", "g14u"]
    try:
        for op in seq:
            ops[op]()
            assert D._REPLACED[D._REG_KEY] is o_reg, op
        D._REPLACED[D._REG_KEY] = lambda *a, **k: sentinel          # stub the true original (no real DDP)
        try:
            assert ec.register_bf16_zclip_comm_hook(None, expected_trainable_numel=1) is sentinel   # no RecursionError
        finally:
            D._REPLACED[D._REG_KEY] = o_reg
    finally:
        while D.g14_status()["refs"]:
            D.uninstall_g14_det_ddp_cpp_and_okls()
        ec.register_bf16_zclip_comm_hook = o_reg
        D._BURIED_KEYS.discard(D._REG_KEY)


def test_cpu_registrar_buried_reinstall_no_cycle():
    """#2465 P2: install -> foreign wrapper W over the registrar -> uninstall (buried) -> re-install -> uninstall must
    never record W as the original (W -> ours -> W ... recursion); aliases that went back to the original re-bind."""
    import types
    from second_opt.vos import ema_clip as ec
    o_reg = ec.register_bf16_zclip_comm_hook
    alias_mod = types.ModuleType("g14_test_alias_mod")
    alias_mod.register_bf16_zclip_comm_hook = o_reg
    sys.modules[alias_mod.__name__] = alias_mod
    calls: list[str] = []
    try:
        D.install_g14_det_ddp_cpp_and_okls()
        ours = ec.register_bf16_zclip_comm_hook
        assert ours is D.register_g14_det_cpp_bf16_zclip_comm_hook and alias_mod.register_bf16_zclip_comm_hook is ours

        def W(*a, **k):                                   # foreign wrapper that delegates to whatever it wrapped
            calls.append("W")
            return ours(*a, **k)

        ec.register_bf16_zclip_comm_hook = W
        D.uninstall_g14_det_ddp_cpp_and_okls()
        assert D.g14_status()["buried"] and ec.register_bf16_zclip_comm_hook is W
        assert alias_mod.register_bf16_zclip_comm_hook is o_reg
        for _cycle in range(3):                           # repeated re-installs while W is still on top
            D.install_g14_det_ddp_cpp_and_okls()
            assert D._REPLACED[D._REG_KEY] is o_reg, "the foreign wrapper must never be recorded as the original"
            assert ec.register_bf16_zclip_comm_hook is W and alias_mod.register_bf16_zclip_comm_hook is ours
            D.uninstall_g14_det_ddp_cpp_and_okls()
            assert ec.register_bf16_zclip_comm_hook is W and alias_mod.register_bf16_zclip_comm_hook is o_reg
            assert D._REG_KEY in D._BURIED_KEYS
        # inactive chain terminates: W -> ours (inactive) -> recorded original (stubbed to avoid a real DDP)
        sentinel = object()
        D._REPLACED[D._REG_KEY] = lambda *a, **k: sentinel
        try:
            assert W(None, expected_trainable_numel=1) is sentinel and calls == ["W"]
        finally:
            D._REPLACED[D._REG_KEY] = o_reg
        # the foreign wrapper is removed -> the next install is a normal (un-buried) one
        ec.register_bf16_zclip_comm_hook = o_reg
        D.install_g14_det_ddp_cpp_and_okls()
        assert ec.register_bf16_zclip_comm_hook is ours and D._REG_KEY not in D._BURIED_KEYS
        D.uninstall_g14_det_ddp_cpp_and_okls()
        assert ec.register_bf16_zclip_comm_hook is o_reg and alias_mod.register_bf16_zclip_comm_hook is o_reg
        # G13's own module global is never rebound (only its public aliases)
        G13.install_g13_det_muon_zclip()
        g13_def = G13.__dict__["g13_register_det_bf16_zclip_comm_hook"]
        with D.g14_det_ddp_cpp_and_okls():
            assert G13.__dict__["g13_register_det_bf16_zclip_comm_hook"] is g13_def
            assert ec.register_bf16_zclip_comm_hook is ours
        G13.uninstall_g13_det_muon_zclip()
        assert ec.register_bf16_zclip_comm_hook is o_reg
        # non-LIFO: G14 then G13 (G13's alias walk also rebinds G14's module global), uninstall G14 first, then G13
        D.install_g14_det_ddp_cpp_and_okls()
        G13.install_g13_det_muon_zclip()
        assert ec.register_bf16_zclip_comm_hook in (G13.g13_register_det_bf16_zclip_comm_hook, D._SELF["registrar"])
        D.uninstall_g14_det_ddp_cpp_and_okls()
        G13.uninstall_g13_det_muon_zclip()
        assert D._REPLACED[D._REG_KEY] is o_reg and D._SELF["registrar"].__g14_registrar__
        assert ec.register_bf16_zclip_comm_hook in (o_reg, D._SELF["registrar"])     # inactive pass-through at worst
        D.install_g14_det_ddp_cpp_and_okls()                  # identity check uses the private reference
        assert ec.register_bf16_zclip_comm_hook is D._SELF["registrar"] and D.g14_status()["active"]
        assert D._REPLACED[D._REG_KEY] is o_reg
        D.uninstall_g14_det_ddp_cpp_and_okls()
        assert D._REPLACED[D._REG_KEY] is o_reg
    finally:
        ec.register_bf16_zclip_comm_hook = o_reg
        sys.modules.pop(alias_mod.__name__, None)
        D._BURIED_KEYS.discard(D._REG_KEY)


def _fake_okls_with_buckets(dbs: list[Any]) -> Any:
    """A bare `OKLSOptimizer` instance (no __init__) whose single plan owns `dbs` (iter_okls_* only walk plans)."""
    import types
    from second_opt.optimizers import okls
    o = okls.OKLSOptimizer.__new__(okls.OKLSOptimizer)
    o._group_plans = {0: types.SimpleNamespace(dim_buckets=list(dbs), matrix_buckets=[])}
    return o


def _fake_db(seed: int, pending: Any) -> Any:
    import types
    g = torch.Generator().manual_seed(seed)
    db = types.SimpleNamespace(stag_bg_pending=pending)
    for n in D.STAG_BG_NAMES + D.STAG_CG_NAMES:
        setattr(db, n, torch.randn(3, 4, 4, generator=g) + 5.0)          # never zero anywhere
    db.stag_bg_P_bf16_buf = db.stag_bg_P_bf16_buf.to(torch.bfloat16)
    return db


def test_cpu_zero_init_skips_pending_unlaunched_and_launched():
    """G17-A1 #2: `zero_init_okls_staging_buffers` must NEVER erase queued / in-flight background-refresh state:
    launched (bg stream may still write) and launched+discard (`wait_bg_refresh` keeps the pending object) buckets are
    untouched; a queued-but-unlaunched bucket keeps `stag_bg_S_buf` (the queued covariance snapshot
    `launch_pending_bg_refresh` will read) bit-identical while its never-read-before-written bg outputs and `stag_cg_*`
    are zeroed; buckets with no pending refresh are fully zeroed. The return value counts exactly the zeroed buffers."""
    from second_opt.optimizers import okls
    P = okls._PendingBgRefresh
    cases = {
        "none": None,
        "queued_unlaunched": P(sl=slice(0, 3), eps=1e-6, target_step=5, materialize_q=True, launched=False, discard=False),
        "launched": P(sl=slice(0, 3), eps=1e-6, target_step=5, materialize_q=True, launched=True, discard=False),
        "launched_discard": P(sl=slice(0, 3), eps=1e-6, target_step=5, materialize_q=True, launched=True, discard=True),
        "unlaunched_discard": P(sl=slice(0, 3), eps=1e-6, target_step=5, materialize_q=True, launched=False, discard=True),
    }
    dbs = {k: _fake_db(i, pend) for i, (k, pend) in enumerate(cases.items())}
    names = D.STAG_BG_NAMES + D.STAG_CG_NAMES
    snap = {k: {n: getattr(db, n).clone() for n in names} for k, db in dbs.items()}
    opt = _fake_okls_with_buckets(list(dbs.values()))
    # reachable through a Hybrid-like wrapper too (dedup: the same OKLS twice)
    import types
    wrapper = types.SimpleNamespace(subs=[opt, {"again": opt}])
    n = D.zero_init_okls_staging_buffers(wrapper)
    assert n == len(names) + 2 * (len(names) - 1), n             # none: all; 2 queued buckets: all but S_buf
    for k in cases:
        for nm in names:
            t, z = getattr(dbs[k], nm), float(getattr(dbs[k], nm).float().abs().sum()) == 0.0
            if k == "none" or (k in ("queued_unlaunched", "unlaunched_discard") and nm != "stag_bg_S_buf"):
                assert z, (k, nm, "free / never-read-before-written staging must be zeroed")
            else:
                assert bitwise_equal(t, snap[k][nm]), (k, nm, "queued covariance / in-flight staging was modified")
        assert dbs[k].stag_bg_pending is cases[k]                 # ownership untouched
    # the pending slot clears (consumed / dropped) -> the buffers are free scratch -> now fully zeroed
    dbs["queued_unlaunched"].stag_bg_pending = None
    assert D.zero_init_okls_staging_buffers(opt) == 2 * len(names) + (len(names) - 1)
    assert float(dbs["queued_unlaunched"].stag_bg_S_buf.abs().sum()) == 0.0
    assert float(dbs["launched"].stag_bg_S_buf.abs().sum()) > 0.0 and float(dbs["unlaunched_discard"].stag_bg_S_buf.abs().sum()) > 0.0
    # None tensors / empty tensors are tolerated and not counted
    db_e = _fake_db(99, None)
    db_e.stag_cg_Q_bf16_buf = None
    db_e.stag_bg_Q_bf16_buf = torch.empty(0)
    assert D.zero_init_okls_staging_buffers(_fake_okls_with_buckets([db_e])) == len(names) - 2
    RESULTS["cpu_zero_init_pending"] = {"ok": True}


def test_cpu_host_src_module_local_and_reset_step_unconditional():
    """Static guards on the C++ host source (the GPU tests exercise them for real): `G14State` is registered
    `py::module_local()`, and `reset_step` clears `bsq` OUTSIDE the `dirty_gpu_accum` branch and resets
    `max_bucket_idx` to -1 unconditionally. The CUDA kernel source is unchanged by G17-A1 (byte-identical)."""
    src = D.HOST_SRC
    assert re.search(r'py::class_<G14State,\s*std::shared_ptr<G14State>>\(m,\s*"G14State",\s*py::module_local\(\)\)', src), \
        "G14State must be py::module_local()"
    body = src[src.index("void reset_step() {"):src.index("// Consumption-time fold")]
    dirty_blk = body[body.index("if (dirty_gpu_accum.exchange"):]
    dirty_blk = dirty_blk[:dirty_blk.index("}") + 1]
    assert "bsq" not in dirty_blk, dirty_blk
    rest = body.replace(dirty_blk, "")
    assert re.search(r"\n\s*if \(bsq\.defined\(\)\) bsq\.zero_\(\);", rest), rest
    assert re.search(r"\n\s*max_bucket_idx\.store\(-1,", rest), rest
    assert hashlib.sha256(D.KERNELS_SRC.encode()).hexdigest() == G17A1_KERNELS_SRC_SHA256, "kernel source changed"
    RESULTS["cpu_host_src_guards"] = {"ok": True, "kernels_src_sha256": G17A1_KERNELS_SRC_SHA256}


# sha256 of `KERNELS_SRC` before AND after G17-A1 (host-only change: the audited kernels are byte-identical)
G17A1_KERNELS_SRC_SHA256 = "24c7fa44b8f47fab51dd14530206edd521274b05afb5f11cb7640635fcf1f4fc"


# ---------------------------------------------------------------------------------------------------------------
# GPU: kernel parity vs A5-cpp
# ---------------------------------------------------------------------------------------------------------------


def _special_vec(n: int, dev: Any, seed: int) -> torch.Tensor:
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, device=dev, generator=g) * torch.exp2(torch.randint(-40, 40, (n,), device=dev, generator=g).float())
    if n >= 16:
        sp = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1e-45, -1e-40, 3.4e38, -3.4e38,
                           1.0 + 2 ** -8, 1.0 + 3 * 2 ** -9, 2 ** -126, 65504.0, 1e-30, -7.0, 0.5], device=dev)
        x[: sp.numel()] = sp
    return x


def test_gpu_kernel_parity_vs_a5():
    """G14 pack == A5-cpp pack == torch `(x*inv).to(bf16)` bitwise (incl. NaN/Inf/denormal/overflow); unpack exact;
    per-bucket FP64 fixed-order sum bitwise repeatable and close to FP64."""
    _need_cuda()
    from second_opt.vos import ema_clip as ec
    ext, a5 = D.load_g14_ext(), ec._load_ddp_bf16_zclip_cpp_ext()
    assert a5 is not None, "A5-cpp ext must build for the parity reference"
    dev = torch.device("cuda")
    rows = []
    for n in (1, 7, 255, 2048, 2049, 4096 * 37 + 5, 1_000_003, 6_553_600):
        for inv in (1.0, 0.5, 1.0 / 3.0):
            x = _special_vec(n, dev, n)
            out = torch.empty(n, device=dev, dtype=torch.bfloat16)
            ext.t_pack(x, out, inv)
            ref_t = (x * torch.tensor(inv, dtype=torch.float32, device=dev)).to(torch.bfloat16)
            a5_buf, a5_scr = x.clone(), torch.empty(n, device=dev, dtype=torch.bfloat16)
            a5.bench_pack_unpack_step(a5_buf, a5_scr, torch.zeros(64 * 32, device=dev), 0, float(inv), False)
            assert bitwise_equal(out, a5_scr), ("pack != A5-cpp", n, inv)
            assert bitwise_equal(out, ref_t), ("pack != torch", n, inv)
            # unpack + finish (finite payload for the norm part)
            v = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
            ctas = ext.t_grid_ctas(n)
            sums = []
            for _rep in range(3):
                buf = torch.full((n,), 123.0, device=dev)
                part = torch.full((ctas,), float("nan"), device=dev)
                bsq = torch.zeros(4096, device=dev)
                slot = torch.zeros(1, device=dev)
                ext.t_unpack_finish(v, buf, part, bsq, 5, slot)
                assert bitwise_equal(buf, v.float()), "unpack must be the exact BF16->FP32 widening"
                assert bitwise_equal(bsq[5:6], slot) and float(bsq[:5].abs().sum() + bsq[6:].abs().sum()) == 0.0
                sums.append(slot.clone())
            assert all(bitwise_equal(sums[0], s) for s in sums[1:]), "per-bucket sum must repeat bitwise"
            ref = float((v.double() ** 2).sum())
            got = float(sums[0])
            rel = abs(got - ref) / max(ref, 1e-300) if math.isfinite(ref) and ref < 3e38 else 0.0
            assert (not math.isfinite(ref) or ref >= 3.4e38) or rel < 1e-6, (n, inv, got, ref)
            rows.append({"n": n, "inv_ws": round(inv, 6), "ctas": ctas, "rel_vs_fp64": rel})
    # A5's unpack (bench helper widens the scratch back into buf): identical to ours
    x = torch.randn(1_000_003, device=dev)
    a5_buf, a5_scr = x.clone(), torch.empty(x.numel(), device=dev, dtype=torch.bfloat16)
    a5.bench_pack_unpack_step(a5_buf, a5_scr, torch.zeros(64 * 32, device=dev), 0, 0.5, True)
    ours = torch.empty_like(x)
    ext.t_unpack_finish(a5_scr, ours, torch.empty(ext.t_grid_ctas(x.numel()), device=dev), torch.zeros(4096, device=dev), 0, None)
    assert bitwise_equal(ours, a5_buf), "unpack != A5-cpp unpack"
    assert ext.t_grid_ctas(1) == 1 and ext.t_grid_ctas(2048) == 1 and ext.t_grid_ctas(2049) == 2 and ext.t_grid_ctas(10 ** 9) == 1184
    RESULTS["kernel_parity"] = {"cases": len(rows), "max_rel_vs_fp64": max(r["rel_vs_fp64"] for r in rows),
                                "pack_bitwise_vs_a5_and_torch": True, "unpack_bitwise_vs_a5": True}


# ---------------------------------------------------------------------------------------------------------------
# GPU: single-rank NCCL DDP
# ---------------------------------------------------------------------------------------------------------------


class _PG:
    def __init__(self) -> None:
        self.own = False

    def __enter__(self) -> "_PG":
        import torch.distributed as dist
        if not dist.is_initialized():
            s_ = socket.socket()
            s_.bind(("127.0.0.1", 0))
            port = s_.getsockname()[1]
            s_.close()
            dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
            self.own = True
        return self

    def __exit__(self, *exc: Any) -> None:
        import torch.distributed as dist
        if self.own:
            dist.destroy_process_group()


def _ddp_arm(arm: str, n_layers: int, width: int, cap_mb: float, dev: Any) -> tuple:
    from second_opt.vos import ema_clip as ec
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(width, width, bias=False) for _ in range(n_layers)]).to(dev)
    with torch.no_grad():                                 # norm-preserving init: no vanishing grads through the stack
        for m in model:
            nn.init.orthogonal_(m.weight)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index or 0], bucket_cap_mb=cap_mb,
                                              gradient_as_bucket_view=True)
    zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    n_train = sum(p.numel() for p in model.parameters())
    if arm.startswith("g14"):
        with D.g14_det_ddp_cpp_and_okls():
            st = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, prefer_cpp=True)
    elif arm == "g13":
        with G13.g13_det_muon_zclip():
            st = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, prefer_cpp=True)
    else:
        st = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, prefer_cpp=True)
    st.zclip = zc
    return ddp, zc, st, list(model.parameters())


def test_gpu_single_rank_ddp_parity_determinism_fold():
    """1-rank NCCL DDP: G14 grads == A5-cpp grads bitwise; G14 ZClip norm deterministic across replicas + steps and
    close to FP64; 14 buckets and 96 buckets (>63: consumption-time overflow fold, across DDP's bucket rebuild);
    `g13_verify_ddp_deterministic` accepts G14 and rejects A5-cpp."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    out: dict[str, Any] = {}
    with _PG():
        for tag, (nl, w, cap, rows) in {"b14": (28, 2048, 25, 512), "b96": (96, 512, 1, 256)}.items():
            arms = {k: _ddp_arm(k, nl, w, cap, dev) for k in ("cpp", "g14", "g14r")}
            assert type(arms["g14"][2]).__name__ == type(arms["g14r"][2]).__name__ == "G14DetBF16ZClipCppHookState"
            assert type(arms["cpp"][2]).__name__ == "DDPBF16ZClipCppHookState"
            assert G13.g13_verify_ddp_deterministic(arms["g14"][0])["g13_hook"]
            try:
                G13.g13_verify_ddp_deterministic(arms["cpp"][0])
            except RuntimeError as exc:
                assert "non-deterministic" in str(exc)
            else:
                raise AssertionError("A5-cpp hook not rejected")
            g = torch.Generator(device=dev).manual_seed(7)
            xs = [torch.randn(rows, w, device=dev, generator=g) for _ in range(4)]
            norms: dict[str, list] = {k: [] for k in arms}
            for step, x in enumerate(xs):
                grads = {}
                for k, (ddp, zc, st, params) in arms.items():
                    st.reset_step()
                    ddp(x).float().square().mean().backward()
                    norms[k].append(zc.clip(params, hook_state=st).clone())
                    if k.startswith("g14"):            # repeated getter read after finalize: must not re-dirty slot 63
                        assert st.uses_bucket_sq_buf
                        torch.cuda.synchronize()
                        assert float(zc._bucket_sq_buf.abs().sum()) == 0.0, "ZClip slots must stay zero after finalize"
                    torch.cuda.synchronize()
                    assert st.buckets_accumulated > 0 and not st.fallback_required, (k, step)
                    assert st.accum_numel == sum(p.numel() for p in params)
                    grads[k] = [p.grad.clone() for p in params]
                    for p in params:
                        p.grad = None
                for a, b in zip(grads["cpp"], grads["g14"]):
                    assert bitwise_equal(a, b), "G14 unpacked grads must equal A5-cpp bitwise"
                ref = math.sqrt(sum(float((gg.double() ** 2).sum()) for gg in grads["g14"]))
                rel = abs(float(norms["g14"][-1]) - ref) / ref
                rel_a5 = abs(float(norms["cpp"][-1]) - ref) / ref
                assert rel < 1e-5 and rel_a5 < 1e-4, (tag, step, rel, rel_a5)
                assert bitwise_equal(norms["g14"][-1], norms["g14r"][-1]), "replica norms must be bitwise equal"
            st = arms["g14"][2]
            out[tag] = {"buckets": int(st.buckets_accumulated), "max_bucket_idx": int(st.max_bucket_idx),
                        "rel_vs_fp64_last": rel, "a5_rel_vs_fp64_last": rel_a5,
                        "comm_hook_name": G13.g13_verify_ddp_deterministic(arms["g14"][0])["comm_hook"]}
            if tag == "b96":
                assert st.max_bucket_idx >= 63, out[tag]
            del arms
            torch.cuda.empty_cache()
    RESULTS["single_rank_ddp"] = out
    print("single-rank ddp", out)


def test_gpu_comm_hook_overhead_vs_a5():
    """Backward + comm hook + ZClip finalize: A5-cpp vs G14-cpp vs G13-py (1-rank NCCL DDP, 28x Linear(2048) /
    25 MB buckets), interleaved medians; gate G14 - A5 <= +0.2 ms on the light (host-bound) and heavy loads."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    with _PG():
        arms = {k: _ddp_arm(k, 28, 2048, 25, dev) for k in ("cpp", "g14", "g13")}
        out: dict[str, Any] = {}
        for load, rows in (("light", 4096), ("heavy", 65536)):
            x = torch.randn(rows, 2048, device=dev)

            def one(k: str) -> float:
                ddp, zc, st, params = arms[k]
                st.reset_step()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                ddp(x).float().square().mean().backward()
                zc.clip(params, hook_state=st)
                e1.record()
                e1.synchronize()
                for p in params:
                    p.grad = None
                return e0.elapsed_time(e1)

            for _ in range(3):
                for k in arms:
                    one(k)
            times: dict[str, list] = {k: [] for k in arms}
            order = list(arms)
            for r in range(30):
                for k in (order if r % 2 == 0 else order[::-1]):
                    times[k].append(one(k))
            med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
            used = {k: bool(arms[k][2].buckets_accumulated > 0 and not arms[k][2].fallback_required) for k in arms}
            assert all(used.values()), used
            out[load] = {"rows": rows, "a5_cpp_median": round(med["cpp"], 4), "g14_median": round(med["g14"], 4),
                         "g13_py_median": round(med["g13"], 4), "g14_minus_a5": round(med["g14"] - med["cpp"], 4),
                         "g13_minus_a5": round(med["g13"] - med["cpp"], 4)}
        out["buckets"] = int(arms["g14"][2].buckets_accumulated)
    RESULTS["comm_hook_overhead_ms"] = out
    print("comm hook overhead", out)
    assert out["light"]["g14_minus_a5"] <= 0.2 and out["heavy"]["g14_minus_a5"] <= 0.2, out


# ---------------------------------------------------------------------------------------------------------------
# GPU: OKLS staging NaN fix
# ---------------------------------------------------------------------------------------------------------------


def _poison_allocator(dev: Any, gib: float = 6.0) -> None:
    """Fill a large caching-allocator block with NaN bytes and free it: later `torch.empty` calls then receive NaN
    payloads (deterministic reproduction of the uninitialised-staging symptom)."""
    torch.cuda.empty_cache()
    x = torch.empty(int(gib * 2 ** 30) // 4, device=dev)
    x.fill_(float("nan"))
    del x


def _staging_nan(opt: Any) -> dict[str, int]:
    rep = D.okls_staging_nan_report(opt)
    stag = {k: v for k, v in rep.items() if ".stag_" in k}
    persistent = {k: v for k, v in rep.items() if ".stag_" not in k}
    return {"staging_tensors": len(stag), "staging_nan": int(sum(stag.values())),
            "staging_nan_tensors": sum(1 for v in stag.values() if v),
            "bg_tensors": sum(1 for k in stag if ".stag_bg_" in k), "cg_tensors": sum(1 for k in stag if ".stag_cg_" in k),
            "persistent_nan": int(sum(persistent.values()))}


def _okls_arm(*, patched: bool, launch: bool, cg: bool, zero_init_at: int | None, steps: int, dev: Any) -> dict:
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    G13.install_g13_det_muon_zclip()       # deterministic optimizer kernels (A/B replicas must be bitwise comparable)
    if patched:
        D.install_g14_det_ddp_cpp_and_okls()
    try:
        with p7.tf32_enabled():
            _poison_allocator(dev)
            stu, opt, zc = T13._build_real(0, dev)
            leaves = D.iter_okls_optimizers(opt)
            assert leaves, "walnut optimizer must contain OKLS"
            if cg:                                     # fork-join CUDA-graph slice refresh (stag_cg_* staging set)
                for o in leaves:
                    o.bg_staggered_refresh = False
                    o.split_pole_streams = True
                    o.use_cudagraph = True
                    o.stag_max_chunks = 1 << 16        # 1-factor slices (M_sl == 1) -> `can_fork_join_cg`
            params = [p for p in stu.parameters() if p.requires_grad]
            mid = None
            for s in range(steps):
                T13._fill_grads(stu, s, dev)
                zc.clip(params)
                opt.step()
                if launch:                             # train_vos production mode: background Cholesky slices
                    for o in leaves:
                        o.launch_pending_bg_refresh()
                if zero_init_at is not None and s == zero_init_at:
                    torch.cuda.synchronize()
                    mid = {"before": _staging_nan(opt), "zeroed": D.zero_init_okls_staging_buffers(opt)}
                    mid["after"] = _staging_nan(opt)
            torch.cuda.synchronize()
            state = {k: v.clone() for k, v in T13.collect_state(stu, opt, zc).items()}
            rep = _staging_nan(opt)
            del stu, opt, zc, leaves, params
            torch.cuda.empty_cache()
        return {"state": state, "nan": rep, "mid": mid}
    finally:
        if patched:
            D.uninstall_g14_det_ddp_cpp_and_okls()
        G13.uninstall_g13_det_muon_zclip()


def _cmp_excl_staging(a: dict, b: dict) -> dict:
    keys = sorted(set(a) & set(b))
    stag = [k for k in keys if "stag_" in k]
    rest = [k for k in keys if "stag_" not in k]
    bad = [k for k in rest if a[k].shape == b[k].shape and not bitwise_equal(a[k], b[k])]
    return {"compared": len(rest), "params": sum(k.startswith("param/") for k in rest), "mismatch": len(bad),
            "examples": bad[:6], "staging_keys_excluded": len(stag), "only_in_one": len(set(a) ^ set(b))}


def test_gpu_okls_staging_nan_fix():
    """Root-cause reproduction + fix: with a NaN-poisoned allocator the unpatched OKLS leaves NaN payloads in the
    staging buffers (lab mode never launches the bg body); patched -> 0 NaN; every param / non-staging optimizer
    tensor stays bitwise identical (lab mode, launched-bg mode, fork-join cg path); the staging payloads are never
    consumed (NaN-poisoned vs zeroed staging give identical step outputs); `zero_init_okls_staging_buffers` zeroes
    an existing optimizer mid-run with identical outputs."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    steps = 10
    out: dict[str, Any] = {}
    for mode, kw in (("lab", dict(launch=False, cg=False)), ("launched_bg", dict(launch=True, cg=False)),
                     ("cg_path", dict(launch=False, cg=True))):
        un = _okls_arm(patched=False, zero_init_at=None, steps=steps, dev=dev, **kw)
        pa = _okls_arm(patched=True, zero_init_at=None, steps=steps, dev=dev, **kw)
        cmp = _cmp_excl_staging(un["state"], pa["state"])
        out[mode] = {"unpatched": un["nan"], "patched": pa["nan"], "parity_excl_staging": cmp}
        assert cmp["mismatch"] == 0 and cmp["only_in_one"] == 0 and cmp["params"] > 300, (mode, cmp)
        assert pa["nan"]["staging_nan"] == 0 and pa["nan"]["persistent_nan"] == 0, (mode, pa["nan"])
        assert un["nan"]["persistent_nan"] == 0, (mode, un["nan"])
        assert pa["nan"]["staging_tensors"] > 0, (mode, pa["nan"])
        if mode == "cg_path":
            assert pa["nan"]["cg_tensors"] > 0, ("cg staging set not exercised", pa["nan"])
        else:
            assert pa["nan"]["bg_tensors"] > 0, (mode, pa["nan"])
        if mode == "lab":
            assert un["nan"]["staging_nan"] > 0, ("poisoned allocator did not reproduce the NaN payloads", un["nan"])
        del un, pa
    zi = _okls_arm(patched=False, launch=False, cg=False, zero_init_at=steps // 2, steps=steps, dev=dev)
    ref = _okls_arm(patched=False, launch=False, cg=False, zero_init_at=None, steps=steps, dev=dev)
    cmp = _cmp_excl_staging(ref["state"], zi["state"])
    out["zero_init_helper"] = {"mid": zi["mid"], "final": zi["nan"], "parity_excl_staging": cmp}
    assert zi["mid"]["zeroed"] > 0 and zi["mid"]["after"]["staging_nan"] == 0 and zi["nan"]["staging_nan"] == 0, zi["mid"]
    assert cmp["mismatch"] == 0 and cmp["only_in_one"] == 0, cmp
    out["consumed"] = False   # NaN-poisoned (unpatched) and zeroed (patched) staging -> bitwise identical step outputs
    out["stats"] = D.g14_status()["stats"]
    RESULTS["okls_staging"] = out
    print("okls", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "parity_excl_staging"} if isinstance(v, dict) else v
                              for k, v in out.items()}, default=str))


@torch.no_grad()
def _legacy_zero_init(optimizer: Any) -> int:
    """Pre-G17-A1 `zero_init_okls_staging_buffers` (skipped LAUNCHED pendings only): negative control."""
    n = 0
    for db in D.iter_okls_dim_buckets(optimizer):
        pend = getattr(db, "stag_bg_pending", None)
        if pend is not None and getattr(pend, "launched", False):
            continue
        for name in D.STAG_BG_NAMES + D.STAG_CG_NAMES:
            t = getattr(db, name, None)
            if isinstance(t, torch.Tensor) and t.numel():
                t.zero_()
                n += 1
    return n


def _okls_queued_arm(*, zero_fn: Any, steps: int, dev: Any) -> dict:
    """train_vos production bg mode: step -> [zero_fn while the next slice is QUEUED, not yet launched] -> launch."""
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    G13.install_g13_det_muon_zclip()
    try:
        with p7.tf32_enabled():
            stu, opt, zc = T13._build_real(0, dev)
            leaves = D.iter_okls_optimizers(opt)
            assert leaves, "walnut optimizer must contain OKLS"
            params = [p for p in stu.parameters() if p.requires_grad]
            queued = erased = preserved = outputs_zeroed = 0
            for s in range(steps):
                T13._fill_grads(stu, s, dev)
                zc.clip(params)
                opt.step()
                if zero_fn is not None:
                    torch.cuda.synchronize()
                    pend = [db for db in D.iter_okls_dim_buckets(opt) if db.stag_bg_pending is not None
                            and not db.stag_bg_pending.launched and isinstance(db.stag_bg_S_buf, torch.Tensor)]
                    snap = [(db, db.stag_bg_S_buf.clone()) for db in pend]
                    assert all(float(sv.abs().sum()) > 0.0 for _db, sv in snap), "queued covariance snapshot is empty"
                    zero_fn(opt)
                    torch.cuda.synchronize()
                    queued += len(pend)
                    for db, sv in snap:
                        assert db.stag_bg_pending is not None and not db.stag_bg_pending.launched
                        if bitwise_equal(db.stag_bg_S_buf, sv):
                            preserved += 1
                        else:
                            erased += 1
                        outs = [getattr(db, nm) for nm in D.STAG_BG_NAMES[1:] if isinstance(getattr(db, nm, None), torch.Tensor)]
                        outputs_zeroed += int(bool(outs) and all(float(t.float().abs().sum()) == 0.0 for t in outs))
                for o in leaves:
                    o.launch_pending_bg_refresh()
            torch.cuda.synchronize()
            state = {k: v.clone() for k, v in T13.collect_state(stu, opt, zc).items()}
            del stu, opt, zc, leaves, params
            torch.cuda.empty_cache()
        return {"state": state, "queued": queued, "erased": erased, "preserved": preserved, "outputs_zeroed": outputs_zeroed}
    finally:
        G13.uninstall_g13_det_muon_zclip()


def test_gpu_okls_zero_init_preserves_queued_bg_refresh():
    """G17-A1 #2 regression (real Walnut OKLS, launched-bg production mode): calling `zero_init_okls_staging_buffers`
    between `opt.step()` (which QUEUES the next background slice: `stag_bg_S_buf = S[sl]`, launched=False) and
    `launch_pending_bg_refresh()` must leave every queued covariance snapshot bit-identical (its never-read-before-
    written bg outputs are zeroed, ordered via `s_ready_ev` before the launch), and the whole run
    (params + every non-staging optimizer tensor) bitwise identical to a run that never calls it. Negative control:
    the pre-fix helper erases the queued snapshots and the committed preconditioners diverge."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    steps = 12
    ref = _okls_queued_arm(zero_fn=None, steps=steps, dev=dev)
    fix = _okls_queued_arm(zero_fn=D.zero_init_okls_staging_buffers, steps=steps, dev=dev)
    leg = _okls_queued_arm(zero_fn=_legacy_zero_init, steps=steps, dev=dev)
    c_fix = _cmp_excl_staging(ref["state"], fix["state"])
    c_leg = _cmp_excl_staging(ref["state"], leg["state"])
    out = {"fixed": {k: fix[k] for k in ("queued", "erased", "preserved", "outputs_zeroed")}, "fixed_parity_excl_staging": c_fix,
           "legacy": {k: leg[k] for k in ("queued", "erased", "preserved", "outputs_zeroed")},
           "legacy_parity_excl_staging": {k: c_leg[k] for k in ("compared", "params", "mismatch", "examples")}}
    RESULTS["okls_zero_init_queued_bg"] = out
    print("okls queued bg", json.dumps(out, default=str))
    assert fix["queued"] > 0, ("no queued-but-unlaunched bg slice was exercised", out)
    assert fix["erased"] == 0 and fix["preserved"] == fix["queued"] and fix["outputs_zeroed"] == fix["queued"], out
    assert c_fix["mismatch"] == 0 and c_fix["only_in_one"] == 0 and c_fix["params"] > 300, c_fix
    assert leg["queued"] == fix["queued"] and leg["erased"] == leg["queued"], ("negative control did not erase", out)
    assert c_leg["mismatch"] > 0, ("negative control: erasing the queued covariance must change the run", out)


def test_gpu_reset_step_clears_bsq_after_successful_step():
    """G17-A1 #2: `G14State::reset_step` clears the private per-bucket sums `bsq` and resets `max_bucket_idx = -1`
    UNCONDITIONALLY -- in particular after a successful ZClip finalize (which already cleared `_dirty_gpu_accum`).
    96 buckets (> 63: overflow fold) on 1-rank NCCL DDP; a stale planted entry beyond the live range is cleared too;
    the next step stays bitwise equal to a lock-step replica."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    with _PG():
        arms = {k: _ddp_arm(k, 96, 512, 1, dev) for k in ("g14", "g14r")}
        g = torch.Generator(device=dev).manual_seed(11)
        xs = [torch.randn(256, 512, device=dev, generator=g) for _ in range(4)]
        rows = []
        for step, x in enumerate(xs):
            norms = {}
            for k, (ddp, zc, st, params) in arms.items():
                st.reset_step()
                torch.cuda.synchronize()
                assert float(st._cpp_state.bsq.abs().sum()) == 0.0, (k, step, "bsq not cleared by reset_step")
                assert st.max_bucket_idx == -1 and st.buckets_accumulated == 0 and st.accum_numel == 0, (k, step)
                ddp(x).float().square().mean().backward()
                norms[k] = zc.clip(params, hook_state=st).clone()            # successful hook finalize
                torch.cuda.synchronize()
                assert not st._dirty_gpu_accum and not st.fallback_required and st.buckets_accumulated > 0, (k, step)
                mx = st.max_bucket_idx
                bsq = st._cpp_state.bsq
                live = float(bsq[: mx + 1].abs().sum())
                assert live > 0.0 and (step == 0 or mx >= 63), (k, step, mx, live)   # >= 63 after DDP's bucket rebuild
                if k == "g14":                                             # adversarial stale entry past the live range
                    bsq[mx + 7] = 12345.0
                for p in params:
                    p.grad = None
                rows.append({"arm": k, "step": step, "max_bucket_idx": mx, "bsq_live_sum": live})
            assert bitwise_equal(norms["g14"], norms["g14r"]), (step, "replica norms must be bitwise equal")
        for k, (_ddp, _zc, st, _params) in arms.items():                    # final reset after a successful step
            st.reset_step()
            torch.cuda.synchronize()
            assert float(st._cpp_state.bsq.abs().sum()) == 0.0 and st.max_bucket_idx == -1, k
            assert st.uses_bucket_sq_buf                                     # fold with max_bucket_idx = -1: no-op
            torch.cuda.synchronize()
            assert float(arms[k][1]._bucket_sq_buf.abs().sum()) == 0.0, k
        del arms
        torch.cuda.empty_cache()
    RESULTS["reset_step_bsq"] = {"steps": len(xs), "rows": rows}
    print("reset_step bsq", rows[-2:])


def test_gpu_module_local_two_builds_coexist():
    """G17-A1 #2: `G14State` is `py::module_local()`, so a second build of the extension (different src hash / arch,
    e.g. a stale multi-arch `.so` in the same process) imports next to the live one instead of failing with pybind11's
    'generic_type: type "G14State" is already registered!'; each module keeps its own distinct type."""
    _need_cuda()
    import fcntl

    from torch.utils.cpp_extension import load_inline
    ext = D.load_g14_ext()
    src = D.KERNELS_SRC + D.HOST_SRC + "\n// g17a1 module_local coexistence probe\n"
    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    bdir = D.G14_EXT_DIR / f"g14_det_ddp_probe_{h}"
    bdir.mkdir(parents=True, exist_ok=True)
    prev = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "10.3a"
    try:
        with open(bdir / ".build.lock", "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                probe = load_inline(name=f"g14_det_ddp_probe_{h}", cpp_sources=[""], cuda_sources=[src],
                                    build_directory=str(bdir), extra_cflags=["-O3", "-std=c++20"],
                                    extra_cuda_cflags=["-O3", "-std=c++20"], with_cuda=True, verbose=False)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    finally:
        if prev is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev
    assert probe is not ext and probe.G14State is not ext.G14State
    assert probe.G14State.__name__ == ext.G14State.__name__ == "G14State"
    assert callable(probe.G14State.reset_step) and callable(ext.G14State.reset_step)
    assert int(probe.MAX_BUCKETS) == int(ext.MAX_BUCKETS) == 4096
    RESULTS["module_local"] = {"ok": True, "probe": probe.__name__, "live": ext.__name__}


# ---------------------------------------------------------------------------------------------------------------
# ptxas / barriers / atomics (CPU only)
# ---------------------------------------------------------------------------------------------------------------


def _cuda_bin(tool: str) -> str:
    from torch.utils.cpp_extension import CUDA_HOME
    return str(Path(CUDA_HOME or "/usr/local/cuda") / "bin" / tool)


def test_ptxas_spills_barriers_atomics():
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan
    d = SCRATCH / "ptx_audit"
    d.mkdir(parents=True, exist_ok=True)
    cu = d / "g14_kernels.cu"
    cu.write_text(D.KERNELS_SRC)
    ptx = d / "g14_kernels.ptx"
    subprocess.run([_cuda_bin("nvcc"), "-ptx", "-arch=sm_103a", "-O3", "-std=c++17", str(cu), "-o", str(ptx)], check=True,
                   timeout=300)
    txt = ptx.read_text()
    entries = re.findall(r"\.entry\s+(\w+)", txt)
    assert sorted(entries) == ["g14_fixed_sum_kernel", "g14_pack_kernel", "g14_unpack_partial_kernel"], entries
    st = {tag: ptxas_stats(str(ptx), flag_sets=(f,), arch="sm_103a", tmp_dir=str(d))
          for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
    # `scan` is a single-function taint analysis (register names are per function): scan each .entry separately
    starts = [m.start() for m in re.finditer(r"\.visible\s+\.entry\s+\w+", txt)] + [len(txt)]
    bars = [f for a_, b_ in zip(starts[:-1], starts[1:]) for f in scan(txt[a_:b_])]
    atom = re.findall(r"\batom\.|\bred\.", txt)
    smem = [int(x) for x in re.findall(r"\.shared\s+\.align\s+\d+\s+\.b8\s+\w+\[(\d+)\]", txt)]
    # the built extension's actual SASS (all kernels in the .so): stack / spill-free
    so = sorted(Path(D.G14_EXT_DIR).glob(f"g14_det_ddp_{D.g14_src_hash()}/*.so"))
    sass = {}
    if so:
        r = subprocess.run([_cuda_bin("cuobjdump"), "-res-usage", str(so[0])], capture_output=True, text=True, timeout=120)
        for m in re.finditer(r"Function (\w+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+)", r.stdout):
            sass[m.group(1)] = {"regs": int(m.group(2)), "stack": int(m.group(3)), "shared": int(m.group(4))}
    res = {"kernels": entries, "ptxas": {k: {"regs": v[0], "stack": v[1], "spill_st": v[2], "spill_ld": v[3]} for k, v in st.items()},
           "divergent_barriers": len(bars), "atomics": len(atom), "smem_bytes": smem, "so_sass": sass}
    RESULTS["ptx_audit"] = res
    print("ptx audit", res)
    assert all(v[1] == 0 and v[2] == 0 and v[3] == 0 for v in st.values()), st
    assert not bars and not atom and max(smem or [0]) <= 99 * 1024, res
    assert so and sass and all(v["stack"] == 0 for v in sass.values()) and all(v["shared"] <= 99 * 1024 for v in sass.values()), sass


# ---------------------------------------------------------------------------------------------------------------
# 2-node acceptance gate (launched by run_2node.sh)
# ---------------------------------------------------------------------------------------------------------------


def ddp2node(a: argparse.Namespace) -> dict[str, Any]:
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    from second_opt.vos import ema_clip as ec

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lr)
    dev = torch.device("cuda", lr)
    torch._dynamo.config.cache_size_limit = max(32, torch._dynamo.config.cache_size_limit)
    if a.g13 == 2:                                        # G13 optimizer shims only (no G13 comm hook)
        G13._COVER_COMM_HOOK = False
    if a.g13:
        G13.install_g13_det_muon_zclip()
    if a.g14:                                             # after G13: G14's C++ registrar layers over G13's
        D.install_g14_det_ddp_cpp_and_okls()
    S, B = int(a.img), int(a.mbs)
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "g13": int(a.g13), "g14": int(a.g14),
                           "img": S, "mbs": B, "steps": int(a.steps)}
    with p7.tf32_enabled():
        torch.manual_seed(0)
        te = p7.build_phase7_teacher_400m_h4k4(dev, img_size=S, t_len=8)
        stu = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True, sm103_stack=a.student_stack)
        h = p7.build_phase7_distill_harness(stu, te, device=dev, ddp=True)
        unit = h.student
        for p in unit.parameters():
            dist.broadcast(p.data, 0)
        zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        for o in h.optimizer.opts:
            if not ec.attach_clip_scale_to_optimizer(o, zc):
                raise RuntimeError("attach_clip_scale_to_optimizer(ema_clip zclip) failed")
        h.zclip = None
        n_train = sum(p.numel() for p in h.student.parameters() if p.requires_grad)
        st = ec.register_bf16_zclip_comm_hook(h.student, expected_trainable_numel=n_train, prefer_cpp=True)  # production path
        st.zclip = zc
        res["hook_state_type"] = type(st).__name__
        res["hook_is_cpp"] = bool(getattr(st, "is_cpp_hook", False))
        try:
            res["verify"] = G13.g13_verify_ddp_deterministic(h.student)
        except RuntimeError as exc:
            res["verify"] = {"rejected": str(exc)[:160]}
        if a.g14:
            res["okls_zero_init_count"] = D.zero_init_okls_staging_buffers(h.optimizer)
        g = torch.Generator(device=dev).manual_seed(1000 + rank)
        frames = torch.rand(B, 8, 3, S, S, device=dev, generator=g)
        pm = (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float()
        tg = (torch.rand(B, 8, 1, S, S, device=dev, generator=g) > 0.7).float()
        times = []
        for s in range(int(a.steps)):
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            st.reset_step()
            h.forward_backward(frames, pm, tg)
            zc.clip([p for p in h.student.parameters() if p.requires_grad], hook_state=st)
            h.clip_and_step()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        res["step_ms_median_last20"] = round(sorted(times[-20:])[10], 2)
        res["hook_used"] = bool(st.buckets_accumulated > 0 and not st.fallback_required)
        res["hook_buckets"] = int(st.buckets_accumulated)
        res["max_bucket_idx"] = int(getattr(st, "max_bucket_idx", -1))
        res["okls_optimizers"] = len(D.iter_okls_optimizers(h.optimizer))
        res["okls_staging"] = _staging_nan(h.optimizer) if res["okls_optimizers"] else None
        state = T13.collect_state(unit, h.optimizer, zc)
        names = sorted(state)
        res["n_tensors"] = len(names)
        res["n_params"] = sum(n.startswith("param/") for n in names)
        res["n_opt_state_tensors"] = sum(n.startswith("opt") for n in names)
        res["n_zclip_tensors"] = sum(n.startswith("zclip") for n in names)
        allnames: list[Any] = [None] * ws
        dist.all_gather_object(allnames, names)
        res["same_tensor_set"] = all(x == names for x in allnames)
        bad_p, bad_s, bad_z, maxdiff = [], [], [], 0.0
        for n in names:
            t = state[n].detach()
            ref = t.clone()
            dist.broadcast(ref, 0)
            if not bitwise_equal(ref, t):
                (bad_p if n.startswith("param/") else bad_z if n.startswith("zclip") else bad_s).append(n)
                if t.is_floating_point():
                    dd = (ref.double() - t.double()).abs()
                    maxdiff = max(maxdiff, float(torch.nan_to_num(dd, nan=float("inf")).max()))
            if t.is_floating_point() and bool(torch.isnan(t).any()):
                res.setdefault("tensors_with_nan", []).append(n)
        res["param_mismatch"] = len(bad_p)
        res["opt_state_mismatch"] = len(bad_s)
        res["zclip_mismatch"] = len(bad_z)
        res["mismatch_examples"] = (bad_p + bad_s + bad_z)[:12]
        res["max_abs_diff"] = maxdiff
        res["clip_scale"] = float(zc.clip_scale)
        res["g14_status"] = D.g14_status() if a.g14 else None
    dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    dist.destroy_process_group()
    if rank == 0:
        print("G14_2NODE " + json.dumps(gathered, default=str))
    return {"ranks": gathered}


def ddp2node_overhead(a: argparse.Namespace) -> dict[str, Any]:
    """Cross-node (RoCE) version of `test_gpu_comm_hook_overhead_vs_a5`: same interleaved A5-cpp / G14 / G13-py arms."""
    import torch.distributed as dist
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname()}
    try:
        test_gpu_comm_hook_overhead_vs_a5()
        res["gate_pass"] = True
    except AssertionError as exc:
        res["gate_pass"] = False
        res["gate_msg"] = str(exc)[:300]
    res["comm_hook_overhead_ms"] = RESULTS.get("comm_hook_overhead_ms")
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print("G14_2NODE_OVERHEAD " + json.dumps(gathered, default=str))
    return {"ranks": gathered}


# ---------------------------------------------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------------------------------------------

if pytest is not None:
    for _n, _f in list(globals().items()):
        if _n.startswith("test_gpu_") and callable(_f):
            globals()[_n] = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")(_f)


def _run(mode: str, out_json: str | None) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    names = [n for n in globals() if n.startswith(f"test_{mode}_") and callable(globals()[n])]
    results, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except _Skip as e:
            st = f"skip: {e}"
        except BaseException as e:  # noqa: BLE001
            if pytest is not None and type(e).__name__ == "Skipped":
                st = f"skip: {e}"
            else:
                st = "FAIL"
                fails += 1
                traceback.print_exc()
        results[n] = {"status": st, "sec": round(time.perf_counter() - t0, 3)}
        print(f"{st:6s} {results[n]['sec']:8.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        _write(out_json, mode, {"mode": mode, "results": results, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    files = [Path(D.__file__).resolve(), Path(__file__).resolve()]
    rec = {**rec, "device": torch.cuda.get_device_name(0) if HAS_CUDA else "cpu", "torch": torch.__version__,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "g14_src_hash": D.g14_src_hash(),
           "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "ptxas", "ddp2node", "ddp2node_overhead"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--g13", type=int, default=1)
    ap.add_argument("--g14", type=int, default=1)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--img", type=int, default=384)
    ap.add_argument("--mbs", type=int, default=4)
    ap.add_argument("--student-stack", type=str, default="nvfp4")
    a = ap.parse_args()
    if a.mode == "ddp2node":
        r = ddp2node(a)
        if a.json and int(os.environ.get("RANK", "0")) == 0:
            _write(a.json, f"ddp2node_g13{int(a.g13)}_g14{int(a.g14)}", {"result": r})
        sys.exit(0)
    if a.mode == "ddp2node_overhead":
        r = ddp2node_overhead(a)
        if a.json and int(os.environ.get("RANK", "0")) == 0:
            _write(a.json, "ddp2node_overhead", {"result": r})
        sys.exit(0)
    sys.exit(_run(a.mode, a.json))
