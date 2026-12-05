#!/usr/bin/env python3
"""Tests + acceptance gate for G13-A `g13_det_muon_zclip_sm103.py`.

Modes:
  python test_g13_det_muon_zclip_sm103.py cpu        patcher semantics (refcount / alias / buried-safe / ctx manager)
  python test_g13_det_muon_zclip_sm103.py gpu        kernel parity vs the original atomic kernels, determinism,
                                                     real-optimizer replica determinism (+ negative control),
                                                     0/0/0 B spills -O3 & RA2, 0 barriers, 0 atomics, step overhead
  python test_g13_det_muon_zclip_sm103.py ddp2node --det {0,1} --steps 50     (launched by run_2node.sh on 2 nodes)
JSON: --json OUT (cpu / gpu sections); ddp2node writes --json from rank 0 under key ddp2node_det{0,1}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as D  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

HAS_CUDA = torch.cuda.is_available()
RESULTS: dict[str, Any] = {}


class _Skip(Exception):
    pass


def _skip(msg: str) -> None:
    if pytest is not None:
        pytest.skip(msg)
    raise _Skip(msg)


def _need_cuda() -> None:
    if not HAS_CUDA:
        _skip("CUDA not available")


def _mods() -> tuple[Any, Any, Any]:
    from second_opt.optimizers import common, muon
    from gb300_speedup_lab.opt_ema import fused_zclip
    return muon, common, fused_zclip


# ---------------------------------------------------------------------------------------------------------------
# CPU: patcher semantics
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_patcher_refcount_alias_buried():
    muon, common, fz = _mods()
    from gb300_speedup_lab.opt_ema import unified_aux_conv_normuon as uac
    o_mu, o_fz, o_uac = muon._sb_mom_normsq_kernel, fz._sb_mom_normsq_scaled_kernel, uac._sb_mom_normsq_scaled_kernel
    assert o_fz is o_uac and not isinstance(o_mu, D._DetShim)
    assert D.install_g13_det_muon_zclip() == 1 and D.install_g13_det_muon_zclip() == 2        # idempotent refcount
    st = D.g13_det_muon_zclip_status()
    need = {("second_opt.optimizers.muon", "_sb_mom_normsq_kernel"), ("second_opt.optimizers.muon", "_muon_cautious_count_contig_kernel"),
            ("second_opt.optimizers.muon", "_muon_cautious_count_trans_kernel"), ("second_opt.optimizers.common", "_cadamw_batched_pass1_kernel"),
            ("second_opt.optimizers.common", "_cadamw_caut_pass1_flat_block_kernel"),
            ("gb300_speedup_lab.opt_ema.fused_zclip", "_sb_mom_normsq_scaled_kernel"),
            ("gb300_speedup_lab.opt_ema.fused_zclip", "_cadamw_batched_pass1_scaled_kernel"),
            ("gb300_speedup_lab.opt_ema.unified_aux_conv_normuon", "_sb_mom_normsq_scaled_kernel"),
            ("second_opt.vos.ema_clip", "register_bf16_zclip_comm_hook")}
    assert st["active"] and st["refs"] == 2 and need <= set(st["patched"]), st["patched"]
    from second_opt.vos import ema_clip as ec
    assert ec.register_bf16_zclip_comm_hook is D.g13_register_det_bf16_zclip_comm_hook
    assert isinstance(muon._sb_mom_normsq_kernel, D._DetShim) and isinstance(uac._sb_mom_normsq_scaled_kernel, D._DetShim)
    assert fz._sb_mom_normsq_scaled_kernel is uac._sb_mom_normsq_scaled_kernel                 # alias got the same shim
    assert D.uninstall_g13_det_muon_zclip() == 1 and isinstance(muon._sb_mom_normsq_kernel, D._DetShim)
    assert D.uninstall_g13_det_muon_zclip() == 0
    assert muon._sb_mom_normsq_kernel is o_mu and fz._sb_mom_normsq_scaled_kernel is o_fz and uac._sb_mom_normsq_scaled_kernel is o_uac
    assert ec.register_bf16_zclip_comm_hook is D._TRUE_ORIG_PY[("second_opt.vos.ema_clip", "register_bf16_zclip_comm_hook")]
    assert D.uninstall_g13_det_muon_zclip() == 0                                                # extra uninstall: no-op
    # buried: a later patch wraps our shim -> uninstall leaves the wrapper; the shim becomes a pass-through
    D.install_g13_det_muon_zclip()
    shim = muon._sb_mom_normsq_kernel

    class Later:
        def __init__(self, inner):
            self.inner = inner

        def __getitem__(self, g):
            return self.inner[g]

    muon._sb_mom_normsq_kernel = Later(shim)
    try:
        D.uninstall_g13_det_muon_zclip()
        st = D.g13_det_muon_zclip_status()
        assert st["buried"] and not st["active"] and isinstance(muon._sb_mom_normsq_kernel, Later)
        assert fz._sb_mom_normsq_scaled_kernel is o_fz                                         # others restored
        # re-install while buried: originals are never re-recorded from the foreign wrapper
        D.install_g13_det_muon_zclip()
        assert D._TRUE_ORIG[("second_opt.optimizers.muon", "_sb_mom_normsq_kernel")] is o_mu
        assert D.g13_det_muon_zclip_status()["active"]
        D.uninstall_g13_det_muon_zclip()
    finally:
        muon._sb_mom_normsq_kernel = o_mu
    with D.g13_det_muon_zclip() as s:
        assert s["active"] and isinstance(common._cadamw_batched_pass1_kernel, D._DetShim)
    assert not D.g13_det_muon_zclip_status()["active"] and not isinstance(common._cadamw_batched_pass1_kernel, D._DetShim)


def test_cpu_hook_state_reset_step_unconditional():
    """G17-A1 #3: `G13DetBF16ZClipHookState.reset_step()` clears `_bsq` and resets `max_bucket_idx = -1` EVERY call,
    in particular after a successful ZClip finalize already cleared `_dirty_gpu_accum`; the ZClip slot zeroing stays
    gated on the dirty flag (unchanged), `_bsq` is zeroed IN PLACE (fast-path records keep its pointer)."""
    import types
    cls = D.g13_det_state_class()
    zc = types.SimpleNamespace(_bucket_sq_buf=torch.full((64, 32), 3.0))
    st = cls(None, zc, expected_trainable_numel=10)
    assert st.max_bucket_idx == -1 and st._bsq is None
    st.reset_step()                                                    # _bsq None: no-op, no error
    # (a) after a SUCCESSFUL step: dirty already False, 70 buckets accumulated (overflow fold range)
    st._bsq = torch.full((4096,), 7.0)
    bsq_ptr = st._bsq.data_ptr()
    st.max_bucket_idx, st.buckets_accumulated, st.accum_numel, st.fallback_required = 69, 70, 10, True
    st._dirty_gpu_accum = False
    st.reset_step()
    assert float(st._bsq.abs().sum()) == 0.0 and st._bsq.data_ptr() == bsq_ptr, "bsq must be zeroed in place"
    assert st.max_bucket_idx == -1 and st.buckets_accumulated == 0 and st.accum_numel == 0 and not st.fallback_required
    assert float(zc._bucket_sq_buf.sum()) == 64 * 32 * 3.0, "ZClip slots are only zeroed when dirty (unchanged)"
    # (b) failed / fallback step: dirty -> slots + bsq zeroed, dirty cleared
    st._bsq.fill_(1.0)
    st.max_bucket_idx, st._dirty_gpu_accum = 5, True
    st.reset_step()
    assert float(zc._bucket_sq_buf.abs().sum()) == 0.0 and float(st._bsq.abs().sum()) == 0.0
    assert not st._dirty_gpu_accum and st.max_bucket_idx == -1
    # (c) no zclip attached + dirty: bsq / max index still reset; dirty stays set (slots unknown, unchanged semantics)
    st2 = cls(None, None, expected_trainable_numel=1)
    st2._bsq, st2.max_bucket_idx, st2._dirty_gpu_accum = torch.ones(4096), 3, True
    st2.reset_step()
    assert float(st2._bsq.abs().sum()) == 0.0 and st2.max_bucket_idx == -1 and st2._dirty_gpu_accum
    # (d) the fold reads only [63, max_bucket_idx]: after reset the fold is a no-op even with a stale planted entry
    st._bsq[100] = 1e30
    st.reset_step()
    assert float(st._bsq.abs().sum()) == 0.0
    st._fold_overflow()                                                # max_bucket_idx = -1 -> returns before launch
    RESULTS["cpu_reset_step"] = {"ok": True}


def _fake_graph_plans(muon: Any, common: Any) -> tuple[Any, Any, Any, Any]:
    """One CPU MuonOptimizer + one CautiousAdamW with every audited graph-cache field set to sentinel values."""
    import types
    pm = [nn.Parameter(torch.randn(8, 8)) for _ in range(2)]
    mo = muon.MuonOptimizer(pm, lr=0.01)
    ca = common.CautiousAdamW([nn.Parameter(torch.randn(8, 8))], lr=1e-3)
    return mo, ca, pm, types


def _plant_graph_state(mo: Any, ca: Any, muon: Any, types: Any) -> dict[str, Any]:
    g1, g2, g3 = object(), object(), object()
    pl = muon._GroupPlan(param_keys=())
    pl.cg_graph, pl.cg_phase_graphs = g1, (g1, g2, g3)
    pl.cg_key = pl.cg_phase_key = pl.cg_last_key = ("k",)
    pl.cg_capture_count, pl.cg_mono_capture_count, pl.cg_phase_capture_count = 3, 2, 1
    pl.cg_warmup_done = True
    pl.cg_warmed_streams.add(11)
    pl._canon_warmed_streams = {12}
    pl._sb_warmed_streams = {13}
    mo._group_plans = {0: pl}
    ca._fast_plan = types.SimpleNamespace(cg_graph=g2, cg_key=(1,), cg_capture_count=2, warmed_streams={14})
    ca._wave2_cadamw_plan = types.SimpleNamespace(cg_graph=g3, cg_key=(2,), cg_capture_count=4, warmed_streams=None)
    return {"muon_plan": pl, "fast": ca._fast_plan, "wave2": ca._wave2_cadamw_plan}


def _assert_dropped(p: dict[str, Any]) -> None:
    pl = p["muon_plan"]
    assert pl.cg_graph is None and pl.cg_phase_graphs is None and pl.cg_key is None and pl.cg_phase_key is None
    assert pl.cg_last_key is None and pl.cg_capture_count == pl.cg_mono_capture_count == pl.cg_phase_capture_count == 0
    assert not pl.cg_warmup_done and not pl.cg_warmed_streams and not pl._canon_warmed_streams and not pl._sb_warmed_streams
    for k in ("fast", "wave2"):
        assert p[k].cg_graph is None and p[k].cg_key is None and p[k].cg_capture_count == 0, k
    assert p["fast"].warmed_streams == set() and p["wave2"].warmed_streams is None


def _assert_intact(p: dict[str, Any]) -> None:
    assert p["muon_plan"].cg_graph is not None and p["muon_plan"].cg_warmup_done and p["muon_plan"].cg_warmed_streams
    assert p["fast"].cg_graph is not None and p["wave2"].cg_graph is not None and p["fast"].warmed_streams


def test_cpu_final_uninstall_invalidates_graphs_before_bufs_clear():
    """G17-A1 #3: only the FINAL uninstall invalidates the CUDA-graph caches of live MuonOptimizer AND CautiousAdamW
    instances (Muon `_group_plans[*]`: cg_graph / cg_phase_graphs / keys / capture caps / warm-up gates incl. the lab
    `_canon_` / `_sb_warmed_streams`; C-AdamW `_fast_plan` + opt_wave2 `_wave2_cadamw_plan`), and it does so BEFORE
    `_BUFS.clear()`. Registry path (step pre-hook, gc sweep disabled) and gc-sweep path (never-stepped instances);
    the registry is weak and the global hook is removed afterwards."""
    import gc
    from torch.optim import optimizer as topt
    muon, common, _fz = _mods()
    mo, ca, pm, types = _fake_graph_plans(muon, common)
    order: list[str] = []
    orig_inv = D.invalidate_optimizer_cudagraphs

    def spy(o: Any) -> int:
        order.append(f"inv:{type(o).__name__}:bufs={'y' if D._BUFS else 'n'}")
        return orig_inv(o)

    D.invalidate_optimizer_cudagraphs = spy
    try:
        # ---- registry path: instances register through the global step pre-hook while active ----
        D._GC_SWEEP_ON_UNINSTALL = False
        assert D.install_g13_det_muon_zclip() == 1 and D.install_g13_det_muon_zclip() == 2
        assert len(D._STEP_HOOK) == 1 and D._STEP_HOOK[0].id in topt._global_optimizer_pre_hooks
        for p in pm:
            p.grad = torch.randn_like(p)
        mo.step()
        ca.step()                                                      # no grads: pre-hook still fires
        assert mo in D._OPT_REGISTRY and ca in D._OPT_REGISTRY
        planted = _plant_graph_state(mo, ca, muon, types)
        D._BUFS[(None, 0, 1, 1)] = torch.zeros(1, 1)                   # a CPU stand-in scratch (no device sync)
        assert D.uninstall_g13_det_muon_zclip() == 1                   # NOT final: nothing invalidated / released
        _assert_intact(planted)
        assert order == [] and len(D._BUFS) >= 1
        assert D.uninstall_g13_det_muon_zclip() == 0                   # final
        _assert_dropped(planted)
        assert sorted(order) == ["inv:CautiousAdamW:bufs=y", "inv:MuonOptimizer:bufs=y"], order   # before the clear
        assert D._BUFS == {} and len(D._OPT_REGISTRY) == 0 and D._STEP_HOOK == []
        assert all(h is not D._registry_step_pre_hook for h in topt._global_optimizer_pre_hooks.values())
        # ---- not registered + gc sweep disabled: left alone (proves the sweep is what finds unregistered ones) ----
        order.clear()
        planted = _plant_graph_state(mo, ca, muon, types)
        with D.g13_det_muon_zclip():
            pass
        _assert_intact(planted)
        assert order == []
        # ---- gc sweep path: never-stepped live instances are found and invalidated ----
        D._GC_SWEEP_ON_UNINSTALL = True
        with D.g13_det_muon_zclip():
            D._BUFS[(None, 0, 2, 2)] = torch.zeros(2, 2)
        _assert_dropped(planted)
        assert {"inv:CautiousAdamW:bufs=y", "inv:MuonOptimizer:bufs=y"} <= set(order) and D._BUFS == {}, order
        # ---- weak registry: never keeps an optimizer alive ----
        D.install_g13_det_muon_zclip()
        tmp = common.CautiousAdamW([nn.Parameter(torch.randn(4, 4))], lr=1e-3)
        tmp.step()
        assert tmp in D._OPT_REGISTRY
        n0 = len(D._OPT_REGISTRY)
        del tmp
        gc.collect()
        assert len(D._OPT_REGISTRY) == n0 - 1
        D.uninstall_g13_det_muon_zclip()
        # inactive: the hook is gone, stepping registers nothing
        fresh = common.CautiousAdamW([nn.Parameter(torch.randn(4, 4))], lr=1e-3)
        fresh.step()
        assert len(D._OPT_REGISTRY) == 0
        # direct helper on unrelated objects is a no-op
        assert D.invalidate_optimizer_cudagraphs(object()) == 0
    finally:
        D.invalidate_optimizer_cudagraphs = orig_inv
        D._GC_SWEEP_ON_UNINSTALL = True
        while D.g13_det_muon_zclip_status()["refs"]:
            D.uninstall_g13_det_muon_zclip()
    st = D.g13_det_muon_zclip_status()["launches"]
    RESULTS["cpu_uninstall_graph_invalidation"] = {"ok": True, "graph_invalidated_optimizers": st.get("graph_invalidated_optimizers"),
                                                   "graph_invalidated_plans": st.get("graph_invalidated_plans")}


# ---------------------------------------------------------------------------------------------------------------
# GPU: kernel parity vs the original atomic kernels
# ---------------------------------------------------------------------------------------------------------------


def _clone_all(xs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in xs.items()}


def _sb_case(seed: int, sizes: list[int], dev: Any) -> dict[str, Any]:
    g = torch.Generator(device=dev).manual_seed(seed)
    grads = [torch.randn(n, device=dev, generator=g) for n in sizes]
    tot = sum(sizes)
    offs = [0]
    for n in sizes[:-1]:
        offs.append(offs[-1] + n)
    return {"grads": grads, "M": torch.randn(tot, device=dev, generator=g), "U": torch.zeros(tot, device=dev),
            "g_ptrs": torch.tensor([x.data_ptr() for x in grads], device=dev, dtype=torch.int64),
            "offs": torch.tensor(offs, device=dev, dtype=torch.int64), "mn": torch.tensor(sizes, device=dev, dtype=torch.int64),
            "max_mn": max(sizes)}


def test_gpu_parity_sb_mom_normsq():
    _need_cuda()
    muon, _common, fz = _mods()
    import triton
    dev = torch.device("cuda")
    worst = 0.0
    for scaled in (False, True):
        for seed, sizes in ((0, [1000, 70000, 4096, 1]), (1, [2048 * 2048, 333, 8 * 1024 * 1024]), (2, [17])):
            for nest in (False, True):
                for cs_val in (0.7, 0.0, 1.0):
                    for block in (1024, 2048):
                        c = _sb_case(seed, sizes, dev)
                        cs = torch.full((1,), cs_val, device=dev)
                        K = len(sizes)
                        grid = (triton.cdiv(c["max_mn"], block), K)
                        outs = []
                        for use in ("orig", "det", "det2"):
                            M, U, ns = c["M"].clone(), c["U"].clone(), torch.zeros(K, device=dev)
                            if use == "orig":
                                k = D._TRUE_ORIG.get(("gb300_speedup_lab.opt_ema.fused_zclip" if scaled else "second_opt.optimizers.muon",
                                                      "_sb_mom_normsq_scaled_kernel" if scaled else "_sb_mom_normsq_kernel"))
                                k = k or (fz._sb_mom_normsq_scaled_kernel if scaled else muon._sb_mom_normsq_kernel)
                            else:
                                D.install_g13_det_muon_zclip()
                                k = fz._sb_mom_normsq_scaled_kernel if scaled else muon._sb_mom_normsq_kernel
                                assert isinstance(k, D._DetShim)
                            args = (c["g_ptrs"], M, U, c["offs"], c["mn"], ns, cs, 0.95, 0.05)
                            kw = dict(NESTEROV=nest, BLOCK=block, num_warps=8)
                            if not scaled:
                                kw["HAS_CLIP_SCALE"] = cs_val != 1.0
                            k[grid](*args, **kw)
                            if use != "orig":
                                D.uninstall_g13_det_muon_zclip()
                            outs.append((M, U, ns))
                        (Mo, Uo, no), (Md, Ud, nd), (Md2, Ud2, nd2) = outs
                        assert torch.equal(Mo, Md) and torch.equal(Uo, Ud), "element-wise state must be bit-identical"
                        assert torch.equal(nd, nd2), "deterministic NormSq must repeat bitwise"
                        ref = torch.stack([((c["U"] if False else (Ud if nest else Md))[o:o + n].double() ** 2).sum()
                                           for o, n in zip(c["offs"].tolist(), sizes)]).float()
                        rel = float(((nd - ref).abs() / ref.abs().clamp_min(1e-30)).max())
                        worst = max(worst, rel)
                        assert rel < 2e-5, (scaled, seed, rel)
                        torch.testing.assert_close(nd, no, rtol=2e-5, atol=0)
    RESULTS["parity_sb_mom_normsq_worst_rel_vs_fp64"] = worst


def test_gpu_fast_path_equivalence_and_launch_cost():
    """Cached CompiledKernel fast path == slow JIT path bitwise; host launch cost vs the original atomic kernel."""
    _need_cuda()
    muon, _c, _f = _mods()
    import triton
    dev = torch.device("cuda")
    c = _sb_case(3, [4096, 70000, 1000, 2048 * 2048], dev)
    cs = torch.full((1,), 0.8, device=dev)
    grid = (triton.cdiv(c["max_mn"], 1024), 4)
    outs = {}
    for fp in (False, True):
        D._FAST_PATH = fp
        for sh in D._SHIMS.values():
            sh._fast.clear()
        with D.g13_det_muon_zclip():
            k = muon._sb_mom_normsq_kernel
            M, U = c["M"].clone(), c["U"].clone()
            res = []
            for _ in range(4):                                                  # 1st = slow path, then fast
                ns = torch.zeros(4, device=dev)
                k[grid](c["g_ptrs"], M, U, c["offs"], c["mn"], ns, cs, 0.95, 0.05, NESTEROV=True, HAS_CLIP_SCALE=True,
                        BLOCK=1024, num_warps=8)
                res.append((M.clone(), U.clone(), ns))
            outs[fp] = res
    D._FAST_PATH = True
    for (a, b, x), (a2, b2, x2) in zip(outs[False], outs[True]):
        assert torch.equal(a, a2) and torch.equal(b, b2) and torch.equal(x, x2)
    assert D.g13_det_muon_zclip_status()["launches"].get("fast_launches", 0) >= 3
    # host launch cost
    ns = torch.zeros(4, device=dev)

    def call(kern):
        kern[grid](c["g_ptrs"], c["M"], c["U"], c["offs"], c["mn"], ns, cs, 0.95, 0.05, NESTEROV=True, HAS_CLIP_SCALE=True,
                   BLOCK=1024, num_warps=8)

    cost = {}
    for name in ("orig", "det"):
        if name == "det":
            D.install_g13_det_muon_zclip()
        kern = muon._sb_mom_normsq_kernel
        for _ in range(20):
            call(kern)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(400):
            call(kern)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        cost[name] = round((t1 - t0) / 400 * 1e6, 2)
        if name == "det":
            D.uninstall_g13_det_muon_zclip()
    RESULTS["launch_host_us"] = cost
    print("launch host us", cost)


def test_gpu_parity_counts_and_cadamw():
    """Count / C-AdamW shims with the exact-count pass-through DISABLED (forces the 2-pass kernels on every size)."""
    _need_cuda()
    saved = D._EXACT_F32_INT
    D._EXACT_F32_INT = -1
    try:
        _parity_counts_and_cadamw()
    finally:
        D._EXACT_F32_INT = saved


def test_gpu_count_beyond_2pow24_exact():
    """A real > 2^24-element cautious count: auto 2-pass path (no pass-through), exact integer count."""
    _need_cuda()
    muon, _c, _f = _mods()
    import triton
    dev = torch.device("cuda")
    m, n = 4096, 4200                                                           # 17.2M > 2^24
    g = torch.Generator(device=dev).manual_seed(9)
    gr = torch.randn(m, n, device=dev, generator=g)
    gp = torch.tensor([gr.data_ptr()], device=dev, dtype=torch.int64)
    U = torch.randn(1, m, n, device=dev, generator=g)
    ref = int(((U[0] * gr) > 0).sum())
    before = D.g13_det_muon_zclip_status()["launches"]["det_launches"]
    outs = []
    with D.g13_det_muon_zclip():
        for _ in range(3):
            out = torch.zeros(1, device=dev)
            muon._muon_cautious_count_contig_kernel[(triton.cdiv(m * n, 1024), 1)](U, gp, out, m * n, BLOCK=1024, num_warps=8)
            outs.append(out)
    assert D.g13_det_muon_zclip_status()["launches"]["det_launches"] == before + 3
    assert all(torch.equal(outs[0], o) for o in outs) and int(outs[0].item()) == ref == float(outs[0].item())
    RESULTS["count_beyond_2pow24"] = {"elements": m * n, "count": ref}


def _parity_counts_and_cadamw():
    muon, common, fz = _mods()
    import triton
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(5)
    n_checked = 0

    def run(fn_get, launch):
        res = []
        for use in ("orig", "det", "det2"):
            if use != "orig":
                D.install_g13_det_muon_zclip()
            k = fn_get(use)
            res.append(launch(k))
            if use != "orig":
                D.uninstall_g13_det_muon_zclip()
        return res

    def orig_or(mod_name, attr, mod):
        return lambda use: (D._TRUE_ORIG.get((mod_name, attr)) or getattr(mod, attr)) if use == "orig" else getattr(mod, attr)

    # muon cautious counts (contig + trans)
    for K, m, n, udt in ((3, 640, 512, torch.bfloat16), (2, 2048, 4096, torch.float32), (1, 17, 33, torch.float32)):
        mn = m * n
        grads = [torch.randn(m, n, device=dev, generator=g) for _ in range(K)]
        gp = torch.tensor([x.data_ptr() for x in grads], device=dev, dtype=torch.int64)
        Uc = torch.randn(K, m, n, device=dev, generator=g).to(udt)
        Ut = torch.randn(K, n, m, device=dev, generator=g).to(udt)

        def lc(k):
            out = torch.zeros(K, device=dev)
            k[(triton.cdiv(mn, 1024), K)](Uc, gp, out, mn, BLOCK=1024, num_warps=8)
            return out

        def lt(k):
            out = torch.zeros(K, device=dev)
            k[(triton.cdiv(m, 64), triton.cdiv(n, 64), K)](Ut, gp, out, m, n, mn, BLOCK_M=64, BLOCK_N=64, num_warps=8)
            return out

        a, b, c2 = run(orig_or("second_opt.optimizers.muon", "_muon_cautious_count_contig_kernel", muon), lc)
        assert torch.equal(a, b) and torch.equal(b, c2)
        ref = torch.stack([((Uc[i].float() * grads[i]) > 0).sum() for i in range(K)]).float()
        assert torch.equal(b, ref)
        a, b, c2 = run(orig_or("second_opt.optimizers.muon", "_muon_cautious_count_trans_kernel", muon), lt)
        assert torch.equal(a, b) and torch.equal(b, c2)
        ref = torch.stack([((Ut[i].float().t() * grads[i]) > 0).sum() for i in range(K)]).float()
        assert torch.equal(b, ref)
        n_checked += 2
    # C-AdamW batched pass 1 (plain + scaled)
    for sizes in ([1000, 5000, 3, 70000], [1 << 20, 4097]):
        T = len(sizes)
        for variant in ("plain_cs", "plain_nocs", "scaled"):
            P = [torch.randn(s, device=dev, generator=g) for s in sizes]
            G_ = [torch.randn(s, device=dev, generator=g) for s in sizes]
            M0 = [torch.randn(s, device=dev, generator=g) * 0.1 for s in sizes]
            V0 = [torch.rand(s, device=dev, generator=g) * 0.01 for s in sizes]
            sz = torch.tensor(sizes, device=dev, dtype=torch.int64)
            cs = torch.full((1,), 0.6, device=dev)

            def lb(k, variant=variant):
                M = [x.clone() for x in M0]
                V = [x.clone() for x in V0]
                ptrs = torch.tensor([[x.data_ptr() for x in L] for L in (P, G_, M, V)], device=dev, dtype=torch.int64)
                cnt = torch.zeros(T, device=dev)
                grid = (triton.cdiv(max(sizes), 1024), T)
                if variant == "scaled":
                    k[grid](ptrs, sz, cnt, cs, T, 0.9, 0.99, 1.1, 1.05, 1e-8, BLOCK=1024, num_warps=8)
                else:
                    k[grid](ptrs, sz, cnt, cs, T, 0.9, 0.99, 1.1, 1.05, 1e-8, HAS_CLIP_SCALE=variant == "plain_cs", BLOCK=1024,
                            num_warps=8)
                return cnt, M, V

            get = (orig_or("gb300_speedup_lab.opt_ema.fused_zclip", "_cadamw_batched_pass1_scaled_kernel", fz) if variant == "scaled"
                   else orig_or("second_opt.optimizers.common", "_cadamw_batched_pass1_kernel", common))
            (ca, Ma, Va), (cb, Mb, Vb), (cc, _Mc, _Vc) = run(get, lb)
            assert torch.equal(ca, cb) and torch.equal(cb, cc)
            assert all(torch.equal(x, y) for x, y in zip(Ma, Mb)) and all(torch.equal(x, y) for x, y in zip(Va, Vb))
            n_checked += 1
    # C-AdamW cautious flat-block pass 1
    for sizes in ([1000, 5000, 3, 70000, 1024], [1 << 20, 1, 2049]):
        N = len(sizes)
        sizes_dev, btidx, boff, tot = common._build_flat_block_schedule(sizes, common._CADAMW_FLAT_BLOCK, dev)
        G_ = [torch.randn(s, device=dev, generator=g) for s in sizes]
        M0 = [torch.randn(s, device=dev, generator=g) * 0.1 for s in sizes]
        V0 = [torch.rand(s, device=dev, generator=g) * 0.01 for s in sizes]
        grp = torch.tensor([i % 2 for i in range(N)], device=dev, dtype=torch.int32)
        scal = torch.tensor([[0, 0, 0.9, 0.99, 1.1, 1.05, 1e-8, 0, 0, 0], [0, 0, 0.8, 0.999, 1.2, 1.01, 1e-6, 0, 0, 0]],
                            device=dev, dtype=torch.float32)
        cs = torch.full((), 0.75, device=dev)

        def lf(k):
            M = [x.clone() for x in M0]
            V = [x.clone() for x in V0]
            gp = torch.tensor([x.data_ptr() for x in G_], device=dev, dtype=torch.int64)
            mp = torch.tensor([x.data_ptr() for x in M], device=dev, dtype=torch.int64)
            vp = torch.tensor([x.data_ptr() for x in V], device=dev, dtype=torch.int64)
            cnt = torch.zeros(N, device=dev)
            k[(tot,)](gp, mp, vp, sizes_dev, grp, btidx, boff, cnt, scal, cs, BLOCK=common._CADAMW_FLAT_BLOCK, num_warps=8)
            return cnt, M, V

        (ca, Ma, Va), (cb, Mb, Vb), (cc, _M, _V) = run(orig_or("second_opt.optimizers.common", "_cadamw_caut_pass1_flat_block_kernel",
                                                               common), lf)
        assert torch.equal(ca, cb) and torch.equal(cb, cc), (ca, cb)
        assert all(torch.equal(x, y) for x, y in zip(Ma, Mb)) and all(torch.equal(x, y) for x, y in zip(Va, Vb))
        n_checked += 1
    RESULTS["parity_counts_cadamw_cases"] = n_checked


# ---------------------------------------------------------------------------------------------------------------
# real Walnut optimizer (hyb_norokls_normuon_v3 + C-AdamW + FusedGPUZClip)
# ---------------------------------------------------------------------------------------------------------------


def _build_real(seed: int, dev: Any) -> tuple[nn.Module, Any, Any]:
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import build_walnut_h4k4_g3_optimizer

    torch.manual_seed(seed)
    stu = p7.build_phase7_student_128m(dev, img_size=256, t_len=4, with_qm=True)
    opt = build_walnut_h4k4_g3_optimizer(stu)
    zc = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    if not attach_clip_scale_to_optimizer(opt, zc):
        raise RuntimeError("zclip attach failed")
    return stu, opt, zc


def _fill_grads(model: nn.Module, step: int, dev: Any) -> None:
    g = torch.Generator(device=dev).manual_seed(10_000 + step)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn(p.shape, device=dev, generator=g, dtype=p.dtype) * 1e-2


def collect_state(model: nn.Module, opt: Any, zclip: Any) -> dict[str, torch.Tensor]:
    """name -> tensor for every parameter and every floating / non-pointer optimizer + zclip tensor (stable paths)."""
    pid = {id(p): n for n, p in model.named_parameters()}
    out: dict[str, torch.Tensor] = {f"param/{n}": p.data for n, p in model.named_parameters()}
    seen: set[int] = set(id(p) for p in model.parameters())

    def walk(x: Any, path: str, depth: int) -> None:
        if depth > 14 or id(x) in seen:
            return
        if isinstance(x, torch.Tensor):
            seen.add(id(x))
            low = path.lower()
            if x.is_floating_point() or ("ptr" not in low and "addr" not in low):
                if not (x.dtype == torch.int64 and ("ptr" in low or "off" in low and x.numel() == 0)):
                    out[path] = x
            return
        if isinstance(x, (nn.Module, type)) or callable(x) and not hasattr(x, "__dict__"):
            return
        seen.add(id(x))
        if isinstance(x, dict):
            for k, v in x.items():
                kk = pid.get(id(k), None) if isinstance(k, torch.Tensor) else str(k)
                walk(v, f"{path}/{kk}", depth + 1)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}", depth + 1)
        elif hasattr(x, "__dict__") and not isinstance(x, (str, bytes, int, float, bool)):
            for k, v in vars(x).items():
                if k in ("param_groups_ref", "_model", "model"):
                    continue
                walk(v, f"{path}.{k}", depth + 1)

    walk(opt, "opt", 0)
    walk(zclip, "zclip", 0)
    # drop raw device-pointer tables (addresses differ across replicas / ranks by construction), host-side pinned
    # launch rings (CPU staging of pointers / scalars) and zclip's CUDA-graph capture snapshot slab (scratch that is
    # never initialised outside a capture, so it holds arbitrary bytes)
    def keep(k: str, v: torch.Tensor) -> bool:
        if v.dtype == torch.int64 and "ptr" in k.lower():
            return False
        if v.device.type == "cpu" and not k.startswith("param/"):
            return False
        return "_capture_norm_snapshot" not in k

    return {k: v for k, v in out.items() if keep(k, v)}


def bitwise_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    """Bit-pattern equality (NaN-safe: identical NaN payloads compare equal, unlike `torch.equal`)."""
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.is_floating_point():
        iv = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.int8}[x.element_size()]
        return torch.equal(x.contiguous().view(iv), y.contiguous().view(iv))
    return torch.equal(x, y)


def _compare_states(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    bad_p = [k for k in keys if k.startswith("param/") and not bitwise_equal(a[k], b[k])]
    bad_s = [k for k in keys if not k.startswith("param/") and a[k].shape == b[k].shape and not bitwise_equal(a[k], b[k])]
    return {"n_compared": len(keys), "n_params": sum(k.startswith("param/") for k in keys), "param_mismatch": len(bad_p),
            "state_mismatch": len(bad_s), "examples": (bad_p + bad_s)[:8], "only_in_one": len(set(a) ^ set(b))}


class _MockBucket:
    def __init__(self, buf: torch.Tensor, idx: int) -> None:
        self._b, self._i = buf, idx

    def buffer(self) -> torch.Tensor:
        return self._b

    def index(self) -> int:
        return self._i


def _mock_allreduce(t: torch.Tensor, _group: Any) -> Any:
    """2 identical ranks: bf16 a + a (what NCCL returns for a 2-rank sum of identical inputs)."""
    fut = torch.futures.Future()
    fut.set_result([t.add_(t)])
    return fut


def _run_hook(hook: Any, state: Any, bufs: list[torch.Tensor]) -> None:
    for i, b in enumerate(bufs):
        hook(state, _MockBucket(b, i)).wait()


def test_gpu_det_comm_hook_vs_production():
    """Deterministic comm hook vs ema_clip's production Python hook: bit-identical unpacked grads, bucket norm via
    per-bucket private slots (+ overflow fold > 63 buckets), deterministic ZClip, close to FP64."""
    _need_cuda()
    from second_opt.vos import ema_clip as ec
    dev = torch.device("cuda")
    out = {}
    for n_buckets in (5, 70):
        g = torch.Generator(device=dev).manual_seed(n_buckets)
        sizes = [int(x) for x in torch.randint(1000, 300_000, (n_buckets,), generator=g, device=dev).tolist()]
        src = [torch.randn(n, device=dev, generator=g) * 0.01 for n in sizes]
        res = {}
        for arm in ("prod", "det", "det2"):
            zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
            bufs = [x.clone() for x in src]
            n_el = sum(sizes)
            if arm == "prod":
                st = ec.DDPBF16ZClipHookState(process_group=object(), zclip=zc, expected_trainable_numel=n_el, world_size=2,
                                              all_reduce_fn=_mock_allreduce)
                _run_hook(ec.bf16_zclip_comm_hook, st, bufs)
            else:
                st = D.g13_det_state_class()(object(), zc, expected_trainable_numel=n_el, world_size=2, all_reduce_fn=_mock_allreduce)
                if arm == "det2":                                # warm step (slow path records), then the fast path
                    warm = [x.clone() for x in src]
                    _run_hook(D.g13_det_bf16_zclip_comm_hook, st, warm)
                    zc.clip([nn.Parameter(torch.zeros(1, device=dev))], hook_state=st)
                    st.reset_step()
                    for wb, b in zip(warm, bufs):               # same buffers as the bucket views would be
                        wb.copy_(b)
                    bufs = warm
                    f0 = D.g13_det_muon_zclip_status()["launches"].get("det_hook_fast", 0)
                _run_hook(D.g13_det_bf16_zclip_comm_hook, st, bufs)
                if arm == "det2":
                    assert D.g13_det_muon_zclip_status()["launches"].get("det_hook_fast", 0) == f0 + n_buckets
            params = [nn.Parameter(torch.zeros(1, device=dev))]                 # hook path never reads params
            norm = zc.clip(params, hook_state=st).clone()
            torch.cuda.synchronize()
            res[arm] = (bufs, norm, zc.clip_scale.clone(), st)
        pb, pn, _pc, _ = res["prod"]
        db, dn, dc, dst = res["det"]
        db2, dn2, dc2, _ = res["det2"]
        assert all(bitwise_equal(a, b) for a, b in zip(pb, db)), "unpacked grads must equal the production hook bitwise"
        assert bitwise_equal(dn, dn2) and bitwise_equal(dc, dc2), "deterministic hook norm must repeat bitwise"
        ref = math.sqrt(sum(float((b.double() ** 2).sum()) for b in db))
        rel = abs(float(dn) - ref) / ref
        assert rel < 1e-5 and abs(float(pn) - ref) / ref < 1e-4, (rel, float(pn), ref)
        assert dst.accum_numel == sum(sizes) and dst.buckets_accumulated == n_buckets and not dst.fallback_required
        out[n_buckets] = {"rel_vs_fp64": rel, "max_bucket_idx": dst.max_bucket_idx}
    RESULTS["det_comm_hook"] = out
    # the patcher swaps ema_clip.register_bf16_zclip_comm_hook (and restores it)
    o = ec.register_bf16_zclip_comm_hook
    with D.g13_det_muon_zclip():
        assert ec.register_bf16_zclip_comm_hook is D.g13_register_det_bf16_zclip_comm_hook
    assert ec.register_bf16_zclip_comm_hook is o


def test_gpu_comm_hook_overhead_single_rank_ddp():
    """Backward + comm hook + ZClip finalize time: production A5-cpp hook vs the G13 deterministic hook (1-rank NCCL
    DDP, 18x ~25 MB buckets like the 128M student), interleaved."""
    _need_cuda()
    import socket as _so
    import torch.distributed as dist
    from second_opt.vos import ema_clip as ec
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True                        # production numerics (TF32 on)
    own_pg = False
    if not dist.is_initialized():
        s_ = _so.socket()
        s_.bind(("127.0.0.1", 0))
        port = s_.getsockname()[1]
        s_.close()
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        own_pg = True
    try:
        arms = {}
        for arm in ("cpp", "g13"):
            torch.manual_seed(0)
            model = nn.Sequential(*[nn.Linear(2048, 2048, bias=False) for _ in range(28)]).to(dev)
            ddp = nn.parallel.DistributedDataParallel(model, device_ids=[0], bucket_cap_mb=25, gradient_as_bucket_view=True)
            zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
            n_train = sum(p.numel() for p in model.parameters())
            if arm == "g13":
                with D.g13_det_muon_zclip():
                    st = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, prefer_cpp=True)
            else:
                st = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, prefer_cpp=True)
            st.zclip = zc
            arms[arm] = (ddp, zc, st, list(model.parameters()))
        assert arms["g13"][2].__class__.__name__ == "G13DetBF16ZClipHookState"
        # install-order guard: the A5-cpp hook (registered without G13) must be rejected, G13 / no hook accepted
        assert D.g13_verify_ddp_deterministic(arms["g13"][0])["g13_hook"]
        try:
            D.g13_verify_ddp_deterministic(arms["cpp"][0])
        except RuntimeError as exc:
            assert "non-deterministic" in str(exc)
        else:
            raise AssertionError("A5-cpp ZClip hook not rejected")
        plain = nn.parallel.DistributedDataParallel(nn.Linear(8, 8).to(dev), device_ids=[0])
        assert not D.g13_verify_ddp_deterministic(plain)["g13_hook"]                # default all-reduce: deterministic
        rows = {"light": 4096, "heavy": 65536}
        xs = {k: torch.randn(r, 2048, device=dev) for k, r in rows.items()}
        out = {}
        for load, x in xs.items():
            times = {k: [] for k in arms}
            med = _hook_ab(arms, x, times)
            used = {k: bool(arms[k][2].buckets_accumulated > 0 and not arms[k][2].fallback_required) for k in arms}
            out[load] = {"rows": rows[load], "cpp_median": round(med["cpp"], 4), "g13_median": round(med["g13"], 4),
                         "delta": round(med["g13"] - med["cpp"], 4), "hook_used": used}
            assert all(used.values())
        out["buckets"] = int(arms["g13"][2].buckets_accumulated)
        out["cpp_is_cpp"] = bool(getattr(arms["cpp"][2], "is_cpp_hook", False))
        RESULTS["comm_hook_overhead_ms"] = out
        print("comm hook overhead", out)
        assert out["heavy"]["delta"] <= 0.2, out
    finally:
        if own_pg:
            dist.destroy_process_group()


def _hook_ab(arms: dict, x: torch.Tensor, times: dict) -> dict:
    if True:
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
        for r in range(20):
            for k in (("cpp", "g13") if r % 2 == 0 else ("g13", "cpp")):
                times[k].append(one(k))
        return {k: sorted(v)[len(v) // 2] for k, v in times.items()}


def test_gpu_real_optimizer_replica_determinism():
    _need_cuda()
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    dev = torch.device("cuda")
    res = {}
    with p7.tf32_enabled():
        for det in (True, False):
            if det:
                D.install_g13_det_muon_zclip()
            try:
                reps = []
                for r in range(2):
                    stu, opt, zc = _build_real(0, dev)
                    for s in range(6):
                        _fill_grads(stu, s, dev)
                        zc.clip([p for p in stu.parameters() if p.requires_grad])
                        opt.step()
                    torch.cuda.synchronize()
                    reps.append(collect_state(stu, opt, zc))
                    del opt, zc
                cmp = _compare_states(reps[0], reps[1])
                res["det" if det else "no_det_negative_control"] = cmp
                del reps, stu
                torch.cuda.empty_cache()
            finally:
                if det:
                    D.uninstall_g13_det_muon_zclip()
    RESULTS["real_optimizer_replicas"] = res
    print("replicas", res)
    d = res["det"]
    assert d["param_mismatch"] == 0 and d["state_mismatch"] == 0 and d["only_in_one"] == 0 and d["n_params"] > 300, d
    assert D.g13_det_muon_zclip_status()["launches"]["det_launches"] > 0


def _graph_subs(opt: Any) -> list[Any]:
    """Every MuonOptimizer / CautiousAdamW reachable from `opt` (Hybrid trees), discovery order, deduplicated."""
    muon, common, _fz = _mods()
    found: list[Any] = []
    seen: set[int] = set()

    def walk(o: Any, depth: int) -> None:
        if depth > 8 or id(o) in seen or isinstance(o, (torch.Tensor, str, bytes, int, float, bool, type(None))):
            return
        seen.add(id(o))
        if isinstance(o, (muon.MuonOptimizer, common.CautiousAdamW)):
            found.append(o)
            return
        if isinstance(o, (list, tuple)):
            for x in o:
                walk(x, depth + 1)
        elif isinstance(o, dict):
            for x in o.values():
                walk(x, depth + 1)
        elif hasattr(o, "__dict__") and not isinstance(o, nn.Module):
            for x in vars(o).values():
                walk(x, depth + 1)

    walk(opt, 0)
    return found


def _graph_plans(subs: list[Any]) -> list[tuple[str, Any]]:
    muon, _common, _fz = _mods()
    out = []
    for o in subs:
        if isinstance(o, muon.MuonOptimizer):
            out += [(f"{type(o).__name__}.plan", pl) for pl in o._group_plans.values()]
        else:
            out += [(f"CautiousAdamW.{a}", getattr(o, a)) for a in D._CADAMW_PLAN_ATTRS if getattr(o, a, None) is not None]
    return out


def _plan_graphs(pl: Any) -> list[Any]:
    gs = [getattr(pl, "cg_graph", None)] + list(getattr(pl, "cg_phase_graphs", None) or ())
    return [g for g in gs if g is not None]


def _uninstall_graph_arm(*, use_cg: bool, dev: Any, pre: int = 6, post: int = 4) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    rec: dict[str, Any] = {}
    D.install_g13_det_muon_zclip()
    try:
        with p7.tf32_enabled():
            stu, opt, zc = _build_real(0, dev)
            subs = _graph_subs(opt)
            muon, common, _fz = _mods()
            assert any(isinstance(o, muon.MuonOptimizer) for o in subs) and any(isinstance(o, common.CautiousAdamW) for o in subs)
            for o in subs:
                o.use_cudagraph = bool(use_cg)
            params = [p for p in stu.parameters() if p.requires_grad]
            for s in range(pre):
                _fill_grads(stu, s, dev)
                zc.clip(params)
                opt.step()
            torch.cuda.synchronize()
            rec["pre_state"] = {k: v.clone() for k, v in collect_state(stu, opt, zc).items()}
            plans = _graph_plans(subs)
            old = {id(pl): _plan_graphs(pl) for _n, pl in plans}
            rec["captured_before"] = sorted(n for n, pl in plans if old[id(pl)])
            rec["registered"] = all(o in D._OPT_REGISTRY for o in subs)
            rec["bufs_before"] = len(D._BUFS)
            det0 = D.g13_det_muon_zclip_status()["launches"]["det_launches"]
        assert D.uninstall_g13_det_muon_zclip() == 0
        rec["bufs_after"] = len(D._BUFS)
        bad = []
        for n, pl in plans:
            if _plan_graphs(pl) or getattr(pl, "cg_key", None) is not None or getattr(pl, "cg_capture_count", 0) != 0:
                bad.append(n)
            if getattr(pl, "cg_warmup_done", False) or any(getattr(pl, a, None) for a in D._WARM_SET_ATTRS):
                bad.append(n + ".warm")
        rec["not_invalidated"] = bad
        with p7.tf32_enabled():
            for s in range(pre, pre + post):                       # original kernels: eager warm-up, then recapture
                _fill_grads(stu, s, dev)
                zc.clip(params)
                opt.step()
            torch.cuda.synchronize()
            new = {id(pl): _plan_graphs(pl) for _n, pl in plans}
            rec["recaptured"] = sorted(n for n, pl in plans if new[id(pl)])
            rec["reused_old_graph"] = sorted(n for n, pl in plans if any(any(g is o for o in old[id(pl)]) for g in new[id(pl)]))
            rec["det_launches_after_uninstall"] = D.g13_det_muon_zclip_status()["launches"]["det_launches"] - det0
            rec["post_state"] = {k: v.clone() for k, v in collect_state(stu, opt, zc).items()}
            rec["post_finite"] = all(bool(torch.isfinite(v).all()) for k, v in rec["post_state"].items()
                                     if k.startswith("param/") and v.is_floating_point())
        del stu, opt, zc, subs, plans, old, new, params
        torch.cuda.empty_cache()
        return rec
    finally:
        while D.g13_det_muon_zclip_status()["refs"]:
            D.uninstall_g13_det_muon_zclip()


def _param_rel_l2(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    keys = sorted(k for k in set(a) & set(b) if k.startswith("param/"))
    num = sum(float((a[k].double() - b[k].double()).square().sum()) for k in keys)
    den = sum(float(b[k].double().square().sum()) for k in keys)
    return math.sqrt(num / max(den, 1e-300))


def test_gpu_final_uninstall_invalidates_real_optimizer_graphs():
    """G17-A1 #3 on the REAL Walnut optimizer (NorMuon mono + phase graphs, C-AdamW `_fast_plan` graph): while G13 is
    active the graphs capture the deterministic shims + `_BUFS` scratch; the final uninstall drops every one of them
    (graphs, keys, capture caps, warm-up gates) and only then releases `_BUFS`; the next steps run the restored
    original kernels eagerly and RECAPTURE fresh graphs (never replay a stale one), 0 shim launches after uninstall.
    Two graph replicas are bitwise equal before the uninstall (deterministic mode) and close (float-atomic order only)
    after it; an eager (no-graph) arm is a numerical sanity reference (upstream graph vs eager paths are not bitwise)."""
    _need_cuda()
    dev = torch.device("cuda")
    cg = _uninstall_graph_arm(use_cg=True, dev=dev)
    cg2 = _uninstall_graph_arm(use_cg=True, dev=dev)
    eg = _uninstall_graph_arm(use_cg=False, dev=dev)
    pre = _compare_states(cg["pre_state"], cg2["pre_state"])
    out = {k: v for k, v in cg.items() if not k.endswith("_state")}
    out.update({"replica_recaptured": cg2["recaptured"], "eager_captured_before": eg["captured_before"],
                "pre_uninstall_graph_replicas": pre,
                "post_uninstall_param_rel_l2_graph_replicas": _param_rel_l2(cg["post_state"], cg2["post_state"]),
                "pre_uninstall_param_rel_l2_graph_vs_eager": _param_rel_l2(cg["pre_state"], eg["pre_state"]),
                "post_uninstall_param_rel_l2_graph_vs_eager": _param_rel_l2(cg["post_state"], eg["post_state"])})
    RESULTS["final_uninstall_graph_invalidation"] = out
    print("uninstall graphs", json.dumps(out, default=str))
    names = cg["captured_before"]
    assert any(n.startswith("NorMuonOptimizer") or n.startswith("MuonOptimizer") for n in names), names
    assert any(n.startswith("CautiousAdamW") for n in names), names
    for r in (cg, cg2):
        assert r["registered"] and r["bufs_before"] > 0 and r["bufs_after"] == 0, out
        assert r["not_invalidated"] == [], out
        assert set(r["recaptured"]) >= set(r["captured_before"]) and r["reused_old_graph"] == [], out
        assert r["det_launches_after_uninstall"] == 0 and r["post_finite"], out
    assert eg["captured_before"] == [] and eg["post_finite"], eg["captured_before"]
    assert pre["param_mismatch"] == 0 and pre["state_mismatch"] == 0 and pre["only_in_one"] == 0 and pre["n_params"] > 300, pre
    assert out["post_uninstall_param_rel_l2_graph_replicas"] < 1e-4, out
    assert out["pre_uninstall_param_rel_l2_graph_vs_eager"] < 1e-4 and out["post_uninstall_param_rel_l2_graph_vs_eager"] < 1e-4, out


def test_gpu_step_overhead():
    _need_cuda()
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    dev = torch.device("cuda")
    with p7.tf32_enabled():
        stu, opt, zc = _build_real(0, dev)
        params = [p for p in stu.parameters() if p.requires_grad]
        _fill_grads(stu, 0, dev)
        times = {"base": [], "det": []}

        def one() -> float:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            e0.record()
            zc.clip(params)
            opt.step()
            e1.record()
            e1.synchronize()
            return e0.elapsed_time(e1)

        for _ in range(3):
            one()
            with D.g13_det_muon_zclip():
                one()
        deltas = []
        for r in range(60):                                       # paired, alternating order (host-noise robust)
            if r % 2 == 0:
                tb = one()
                with D.g13_det_muon_zclip():
                    td = one()
            else:
                with D.g13_det_muon_zclip():
                    td = one()
                tb = one()
            times["base"].append(tb)
            times["det"].append(td)
            deltas.append(td - tb)
    med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
    d_sorted = sorted(deltas)
    RESULTS["step_overhead_ms"] = {"base_median": round(med["base"], 4), "det_median": round(med["det"], 4),
                                   "paired_delta_median": round(d_sorted[len(d_sorted) // 2], 4),
                                   "paired_delta_p25": round(d_sorted[len(d_sorted) // 4], 4),
                                   "base_min": round(min(times["base"]), 4), "det_min": round(min(times["det"]), 4),
                                   "pairs": len(deltas)}
    print("overhead", RESULTS["step_overhead_ms"])
    assert RESULTS["step_overhead_ms"]["paired_delta_median"] <= 0.2, RESULTS["step_overhead_ms"]


# ---------------------------------------------------------------------------------------------------------------
# spills / barriers / atomics
# ---------------------------------------------------------------------------------------------------------------


SPILL_DIR = Path(os.environ.get("G13_SPILL_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g13/spill_ptx"))


def compile_for_spills() -> int:
    """GPU part (under the GPU lock): JIT every accepted `_g13_` specialization into a fresh cache dir."""
    import shutil
    import subprocess

    shutil.rmtree(SPILL_DIR, ignore_errors=True)
    (SPILL_DIR / "triton").mkdir(parents=True)
    env = dict(os.environ, TRITON_CACHE_DIR=str(SPILL_DIR / "triton"))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "spills_inner"], env=env, check=True, timeout=900)
    import glob
    return len(glob.glob(os.path.join(str(SPILL_DIR / "triton"), "**", "*.ptx"), recursive=True))


def analyze_spills() -> dict[str, Any]:
    """CPU-only part (NO GPU lock): ptxas -O3 and -O3 -lineinfo --regAllocOptLevel=2, barrier scan, atomics."""
    import glob
    import re
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    ptxs = sorted(glob.glob(os.path.join(str(SPILL_DIR / "triton"), "**", "*.ptx"), recursive=True))
    tmp = SPILL_DIR / "ptxas_tmp"
    tmp.mkdir(exist_ok=True)

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g13_"):
            return None
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(tmp))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        meta = Path(ptx).with_suffix(".json")
        smem = json.loads(meta.read_text()).get("shared", 0) if meta.exists() else 0
        return {"kernel": name, "regs": max(v[0] for v in st.values()), "worst_bytes": max(max(v[1:]) for v in st.values()),
                "barriers": len(scan(txt)), "atomics": len(re.findall(r"\batom\.|\bred\.", txt)), "smem": smem}

    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    assert rows, "no _g13_ PTX emitted"
    bad = [r for r in rows if r["worst_bytes"] or r["barriers"] or r["atomics"] or r["smem"] > 99 * 1024]
    assert not bad, sorted({(r["kernel"], r["worst_bytes"], r["barriers"], r["atomics"]) for r in bad})
    return {"specializations": len(rows), "kernels": sorted({r["kernel"] for r in rows}), "max_regs": max(r["regs"] for r in rows),
            "max_smem": max(r["smem"] for r in rows), "worst_spill_bytes": 0, "divergent_barriers": 0, "atomics": 0}


def test_gpu_compile_for_spills():
    _need_cuda()
    RESULTS["spill_ptx_files"] = compile_for_spills()


def test_ptxas_spills_barriers_atomics():
    if not (SPILL_DIR / "triton").exists():
        _skip("run the gpu mode first (compile_for_spills)")
    RESULTS["spills"] = r = analyze_spills()
    print("spills", r)


def _spills_inner() -> None:
    for fn in (test_gpu_parity_sb_mom_normsq, test_gpu_parity_counts_and_cadamw, test_gpu_count_beyond_2pow24_exact,
               test_gpu_det_comm_hook_vs_production):
        fn()
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------------------------------------------
# 2-node acceptance gate (launched by run_2node.sh)
# ---------------------------------------------------------------------------------------------------------------


def _fingerprint(t: torch.Tensor) -> torch.Tensor:
    x = t.detach().contiguous().reshape(-1)
    if x.dtype in (torch.float32, torch.int32):
        iv = x.view(torch.int32).long()
    elif x.dtype in (torch.bfloat16, torch.float16, torch.int16):
        iv = x.view(torch.int16).long()
    elif x.dtype in (torch.float64, torch.int64):
        iv = x.view(torch.int64)
    else:
        iv = x.to(torch.int64)
    w = (torch.arange(iv.numel(), device=iv.device, dtype=torch.int64) % 1000003) + 1
    return torch.stack([iv.sum(), (iv * w).sum(), torch.tensor(iv.numel(), device=iv.device)])


def ddp2node(a: argparse.Namespace) -> dict[str, Any]:
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lr)
    dev = torch.device("cuda", lr)
    torch._dynamo.config.cache_size_limit = max(32, torch._dynamo.config.cache_size_limit)
    if a.det == 2:                                                       # optimizer shims only (hook negative control)
        D._COVER_COMM_HOOK = False
    if a.det:
        D.install_g13_det_muon_zclip()
    S, B = int(a.img), int(a.mbs)
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "det": bool(a.det), "img": S, "mbs": B,
                           "steps": int(a.steps)}
    with p7.tf32_enabled():
        torch.manual_seed(0)
        te = p7.build_phase7_teacher_400m_h4k4(dev, img_size=S, t_len=8)
        stu = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True, sm103_stack=a.student_stack)
        h = p7.build_phase7_distill_harness(stu, te, device=dev, ddp=True)
        unit = h.student
        for p in unit.parameters():                                    # identical start on every rank
            dist.broadcast(p.data, 0)
        hook_state = None
        zc_hook = None
        if a.hook:                                                      # Walnut train_vos production DDP path
            from second_opt.vos import ema_clip as ec
            zc_hook = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
            for o in h.optimizer.opts:
                if not ec.attach_clip_scale_to_optimizer(o, zc_hook):
                    raise RuntimeError("attach_clip_scale_to_optimizer(ema_clip zclip) failed")
            h.zclip = None
            n_train = sum(p.numel() for p in h.student.parameters() if p.requires_grad)
            hook_state = ec.register_bf16_zclip_comm_hook(h.student, expected_trainable_numel=n_train, prefer_cpp=True)
            hook_state.zclip = zc_hook
            res["hook_state_type"] = type(hook_state).__name__
            res["hook_is_cpp"] = bool(getattr(hook_state, "is_cpp_hook", False))
        g = torch.Generator(device=dev).manual_seed(1000 + rank)        # each rank: different data
        frames = torch.rand(B, 8, 3, S, S, device=dev, generator=g)
        pm = (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float()
        tg = (torch.rand(B, 8, 1, S, S, device=dev, generator=g) > 0.7).float()
        times = []
        for s in range(int(a.steps)):
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            if hook_state is not None:
                hook_state.reset_step()
                h.forward_backward(frames, pm, tg)
                zc_hook.clip([p for p in h.student.parameters() if p.requires_grad], hook_state=hook_state)
                h.clip_and_step()
            else:
                h.step(frames, pm, tg)
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        res["step_ms_median_last20"] = round(sorted(times[-20:])[10], 2)
        if hook_state is not None:
            res["hook_used"] = bool(hook_state.buckets_accumulated > 0 and not hook_state.fallback_required)
            res["hook_buckets"] = int(hook_state.buckets_accumulated)
        state = collect_state(unit, h.optimizer, zc_hook if zc_hook is not None else h.zclip)
        names = sorted(state)
        res["n_tensors"] = len(names)
        res["n_params"] = sum(n.startswith("param/") for n in names)
        res["n_opt_state_tensors"] = sum(n.startswith("opt") for n in names)
        res["n_zclip_tensors"] = sum(n.startswith("zclip") for n in names)
        res["opt_state_numel"] = int(sum(state[n].numel() for n in names if n.startswith("opt")))
        # 1) every rank has the same tensor set
        allnames: list[Any] = [None] * ws
        dist.all_gather_object(allnames, names)
        res["same_tensor_set"] = all(x == names for x in allnames)
        # 2) exact per-tensor compare: broadcast rank 0's copy, torch.equal + max |diff|
        bad_p, bad_s, maxdiff = [], [], 0.0
        for n in names:
            t = state[n].detach()
            ref = t.clone()
            dist.broadcast(ref, 0)
            if not bitwise_equal(ref, t):
                (bad_p if n.startswith("param/") else bad_s).append(n)
                if t.is_floating_point():
                    d = (ref.double() - t.double()).abs()
                    maxdiff = max(maxdiff, float(torch.nan_to_num(d, nan=float("inf")).max()))
            if t.is_floating_point() and bool(torch.isnan(t).any()):
                res.setdefault("tensors_with_nan", []).append(n)
        res["param_mismatch"] = len(bad_p)
        res["state_mismatch"] = len(bad_s)
        res["mismatch_examples"] = (bad_p + bad_s)[:12]
        res["max_abs_diff"] = maxdiff
        zz = zc_hook if zc_hook is not None else h.zclip
        res["clip_scale"] = float(zz.clip_scale) if getattr(zz, "clip_scale", None) is not None else None
        res["g13_status"] = D.g13_det_muon_zclip_status()["launches"] if a.det else None
    dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    dist.destroy_process_group()
    if rank == 0:
        print("G13_2NODE " + json.dumps(gathered))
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
    names = [n for n in globals() if n.startswith(f"test_{mode}_") and callable(globals()[n])] if mode in ("cpu", "gpu", "ptxas") else \
        [n for n in globals() if n.startswith("test_") and callable(globals()[n])]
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
           "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "ptxas", "all", "spills_inner", "ddp2node"), nargs="?", default="all")
    ap.add_argument("--json", default=None)
    ap.add_argument("--det", type=int, default=1)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--img", type=int, default=384)
    ap.add_argument("--mbs", type=int, default=4)
    ap.add_argument("--student-stack", type=str, default="nvfp4")
    ap.add_argument("--hook", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "spills_inner":
        _spills_inner()
        sys.exit(0)
    if a.mode == "ddp2node":
        r = ddp2node(a)
        if a.json and int(os.environ.get("RANK", "0")) == 0:
            _write(a.json, f"ddp2node{'_hook' if a.hook else ''}_det{int(a.det)}", {"result": r})
        sys.exit(0)
    sys.exit(_run(a.mode, a.json))
