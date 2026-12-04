#!/usr/bin/env python3
"""Standalone runner for Task G8 B-1 (`g8_rmsnorm_sm103.py`, and `g8_gn_sm103.py` when present).

  --mode gpu      bit-exactness vs the replaced kernels (5b fast paths / upstream / eager), autograd, fullgraph,
                  swap/unswap reversibility, mini-model DDP(static_graph) step
  --mode spills   ptxas 0/0/0 B (-O3 and RA2 gates) + 0 divergent barriers over every launched specialization
  --mode bench    microbench (CUDA-graph timed) old vs new kernels -> JSON
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from gb300_speedup_lab.walnut_h4k4_lab import g8_rmsnorm_sm103 as g8  # noqa: E402

if __name__ != "__main__" and not torch.cuda.is_available():  # standalone GPU runner; keep pytest CPU collection clean
    import pytest

    pytest.skip("test_g8_rmsnorm_sm103 is a CUDA-only standalone runner", allow_module_level=True)

DEV = torch.device("cuda")
SHAPES = [(131072, 2048), (65600, 2048), (16400, 2048), (4095, 2048), (3000, 1024), (257, 256), (7, 384), (1, 2048),
          (65536, 1024), (100, 3072), (33, 4096), (5, 8192)]


def _f5b():
    from gb300_speedup_lab.compile_stem import fused_resid_add_and_memset_sm103 as f5b

    return f5b


def test_exact_vs_5b_fast_paths() -> dict[str, Any]:
    """New kernels == the 5b fast paths they replace (`torch.equal` on y/s/rstd/dx/dw) across shapes & dtypes."""
    f5b = _f5b()
    torch.manual_seed(0)
    n = 0
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        for N, D in SHAPES:
            x = torch.randn(N, D, device=DEV, dtype=dt) * 3
            r = torch.randn(N, D, device=DEV, dtype=dt)
            w = (1 + 0.2 * torch.randn(D, device=DEV)).float()
            dy = torch.randn(N, D, device=DEV, dtype=dt)
            ds = torch.randn(N, D, device=DEV, dtype=dt)
            a = f5b._fast_rmsnorm_fwd_cuda(x, w, 1e-6)
            b = g8.g8_rmsnorm_fwd_raw(x, w, 1e-6)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), ("fwd", dt, N, D)
            a2 = f5b._fast_rmsnorm_bwd_cuda(x, w, dy, a[1])
            b2 = g8.g8_rmsnorm_bwd_raw(x, w, dy, a[1])
            assert torch.equal(a2[0], b2[0]) and torch.equal(a2[1], b2[1]), ("bwd", dt, N, D)
            a3 = f5b._fast_add_rmsnorm_fwd_cuda(x, r, w, 1e-6)
            b3 = g8.g8_rmsnorm_fwd_raw(x, w, 1e-6, r, inv_d_mul=True)
            assert all(torch.equal(u, v) for u, v in zip(a3, b3)), ("add_fwd", dt, N, D)
            a4 = f5b._fast_add_rmsnorm_bwd_cuda(a3[0], w, ds, dy, a3[2])
            b4 = g8.g8_rmsnorm_bwd_raw(a3[0], w, dy, a3[2], ds, dres_mode=1)
            assert torch.equal(a4[0], b4[0]) and torch.equal(a4[1], b4[1]), ("add_bwd", dt, N, D)
            n += 4
    print(f"  [exact vs 5b] {n} (op x dtype x shape) cases: torch.equal on every output")
    return {"cases": n}


def test_eager_exact_ops_autograd() -> dict[str, Any]:
    """`g8_rmsnorm` == upstream RMSNorm (fwd+bwd); `g8_add_rmsnorm` == eager `s = x + r; rmsnorm(s)` grads."""
    from second_opt.model import RMSNorm

    torch.manual_seed(1)
    out = {}
    for N, D in ((65536, 2048), (16400, 2048), (77, 1024)):
        for dt in (torch.bfloat16, torch.float16):  # fp32 takes the guarded eager fallback (test_input_guards)
            x0 = torch.randn(N, D, device=DEV, dtype=dt)
            r0 = torch.randn(N, D, device=DEV, dtype=dt)
            dy = torch.randn(N, D, device=DEV, dtype=dt)
            dsx = torch.randn(N, D, device=DEV, dtype=dt)
            mod = RMSNorm(D).to(DEV)
            with torch.no_grad():
                mod.weight.normal_(1.0, 0.2)
            # eager reference: s = x + r ; y = norm(s) ; loss = <y, dy> + <s, dsx>
            x1, r1 = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
            s1 = x1 + r1
            y1 = mod(s1)
            torch.autograd.backward((y1, s1), (dy, dsx))
            gx_ref, gr_ref, gw_ref = x1.grad, r1.grad, mod.weight.grad.clone()
            mod.weight.grad = None
            x2, r2 = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
            s2, y2 = g8.g8_add_rmsnorm(x2, r2, mod.weight, mod.eps)
            torch.autograd.backward((y2, s2), (dy, dsx))
            assert torch.equal(s1, s2) and torch.equal(y1, y2), ("add fwd", N, D, dt)
            assert torch.equal(gx_ref, x2.grad) and torch.equal(gr_ref, r2.grad), ("add dx", N, D, dt)
            gw_g8 = mod.weight.grad.clone()
            mod.weight.grad = None
            # plain op vs upstream module
            x3 = x0.clone().requires_grad_(True)
            y3 = mod(x3)
            y3.backward(dy)
            gw3 = mod.weight.grad.clone()
            mod.weight.grad = None
            x4 = x0.clone().requires_grad_(True)
            y4 = g8.g8_rmsnorm(x4, mod.weight, mod.eps)
            y4.backward(dy)
            assert torch.equal(y3, y4) and torch.equal(x3.grad, x4.grad) and torch.equal(gw3, mod.weight.grad), ("plain", N, D, dt)
            mod.weight.grad = None
            out[f"{N}x{D}_{str(dt)[6:]}"] = {
                "dw_add_vs_eager_rel": float((gw_g8 - gw_ref).abs().max() / gw_ref.abs().max().clamp_min(1e-30)),
            }
    print(f"  [eager-exact ops] g8_rmsnorm == upstream RMSNorm (y/dx/dw torch.equal); g8_add_rmsnorm == eager add+norm "
          f"(s/y/dx/dres torch.equal; dw {max(v['dw_add_vs_eager_rel'] for v in out.values()):.1e} rel: fp32 partial order)")
    return out


def test_input_guards() -> dict[str, Any]:
    """G9 #4: shape/dtype/D guards -> clean fallback (public API, 5b swap) or ValueError (raw launchers); no OOB."""
    f5b = _f5b()
    F = torch.nn.functional
    torch.manual_seed(5)
    N, D = 64, 512
    x = torch.randn(N, D, device=DEV, dtype=torch.bfloat16)
    w = (1 + 0.1 * torch.randn(D, device=DEV)).float()
    rb = torch.randn(1, D, device=DEV, dtype=torch.bfloat16)          # broadcast residual
    rs = torch.randn(N, D, device=DEV, dtype=torch.bfloat16)
    checks = 0
    # (1) broadcast residual: g8_add_rmsnorm == eager x + r (broadcast) then norm; no kernel launch on a short row set
    s1, y1 = g8.g8_add_rmsnorm(x, rb, w, 1e-6)
    s_ref = x + rb
    assert torch.equal(s1, s_ref) and torch.equal(y1, g8.g8_rmsnorm(s_ref, w, 1e-6)); checks += 1
    # (2) mismatched / broadcast weight -> aten semantics (aten raises for a wrong-length w; we must too, not read OOB)
    for bad_w in (torch.ones(D + 1, device=DEV), torch.ones(1, D, device=DEV)):
        try:
            ref = F.rms_norm(x, (D,), bad_w.to(x.dtype), 1e-6)
        except RuntimeError:
            ref = None
        if ref is None:
            raised = False
            try:
                g8.g8_rmsnorm(x, bad_w, 1e-6)
            except RuntimeError:
                raised = True
            assert raised, ("bad w accepted", tuple(bad_w.shape))
        else:
            assert torch.equal(g8.g8_rmsnorm(x, bad_w, 1e-6), ref)
        checks += 1
    # (3) D == 0 and unsupported dtypes -> aten fallback, bit-equal to F.rms_norm
    z = torch.empty(4, 0, device=DEV, dtype=torch.bfloat16)
    assert g8.g8_rmsnorm(z, torch.ones(0, device=DEV), 1e-6).shape == (4, 0); checks += 1
    for dt in (torch.float32, torch.float64):
        xd = x.to(dt)
        assert torch.equal(g8.g8_rmsnorm(xd, w, 1e-6), F.rms_norm(xd, (D,), w.to(dt), 1e-6)), dt
        sd, yd = g8.g8_add_rmsnorm(xd, rs.to(dt), w, 1e-6)
        assert torch.equal(sd, xd + rs.to(dt)) and torch.equal(yd, F.rms_norm(xd + rs.to(dt), (D,), w.to(dt), 1e-6)); checks += 2
    # (4) raw launchers reject (ValueError) instead of reading out of bounds
    bad_calls = [
        lambda: g8.g8_rmsnorm_fwd_raw(x, torch.ones(D + 1, device=DEV), 1e-6),
        lambda: g8.g8_rmsnorm_fwd_raw(x, w, 1e-6, rb),
        lambda: g8.g8_rmsnorm_fwd_raw(z, torch.ones(0, device=DEV), 1e-6),
        lambda: g8.g8_rmsnorm_fwd_raw(x.double(), w, 1e-6),
        lambda: g8.g8_rmsnorm_bwd_raw(x, w, x[:1], torch.ones(N, device=DEV)),
        lambda: g8.g8_rmsnorm_bwd_raw(x, w, x, torch.ones(N - 1, device=DEV)),
        lambda: g8.g8_rmsnorm_bwd_raw(x, w, x, torch.ones(N, device=DEV), rb, dres_mode=1),
        lambda: g8.g8_rmsnorm_bwd_raw(x, w, x, torch.ones(N, device=DEV), rs.float(), dres_mode=2),
    ]
    for i, call in enumerate(bad_calls):
        try:
            call()
        except ValueError:
            checks += 1
            continue
        raise AssertionError(f"raw launcher accepted bad input #{i}")
    # (5) 5b swap: guarded inputs go to the original fast path (results == _ORIG), valid ones to g8
    orig = {k: getattr(f5b, a) for k, (a, _) in g8._SWAPS.items()}
    g8.patch_walnut_h4k4_g8_rmsnorm()
    try:
        xf = x.float()
        for args, key in (((xf, w, 1e-6), "fwd"), ((xf, rs.float(), w, 1e-6), "add_fwd")):  # fp32 -> original
            a = getattr(f5b, g8._SWAPS[key][0])(*args)
            b = orig[key](*args)
            assert all(torch.equal(u, v) for u, v in zip(a, b)), key
            checks += 1
        _y, rstd_f = orig["fwd"](xf, w, 1e-6)
        a = f5b._fast_rmsnorm_bwd_cuda(xf, w, xf, rstd_f)                  # fp32 bwd -> original
        b = orig["bwd"](xf, w, xf, rstd_f)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]); checks += 1
        assert not g8._fast_ok(x, w, rb) and not g8._fast_ok(x, torch.ones(D + 1, device=DEV)) and g8._fast_ok(x, w, rs)
        assert not g8._rstd_ok(torch.ones(N - 1, device=DEV), x) and g8._rstd_ok(torch.ones(N, device=DEV), x)
        checks += 2
    finally:
        g8.unpatch_walnut_h4k4_g8_rmsnorm()
    print(f"  [input guards] {checks} checks: broadcast res / bad w / D=0 / fp32+fp64 -> eager-equal fallback; "
          f"raw launchers raise ValueError; 5b swap falls back to the original fast path")
    return {"checks": checks}


def test_fullgraph_and_swap() -> dict[str, Any]:
    f5b = _f5b()
    torch.manual_seed(2)
    x = torch.randn(4, 64, 2048, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn(4, 64, 2048, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.ones(2048, device=DEV))

    def f(x, r, w):
        s, y = g8.g8_add_rmsnorm(x, r, w, 1e-6)
        return (g8.g8_rmsnorm(y, w, 1e-6).float().square().sum() + s.float().sum())

    torch._dynamo.reset()
    cf = torch.compile(f, fullgraph=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l1 = f(x, r, w)
        g1 = torch.autograd.grad(l1, (x, r, w))
        l2 = cf(x, r, w)
        g2 = torch.autograd.grad(l2, (x, r, w))
    assert torch.equal(l1, l2) and all(torch.equal(a, b) for a, b in zip(g1, g2))
    orig = {k: getattr(f5b, a) for k, (a, _) in g8._SWAPS.items()}
    rep1 = g8.patch_walnut_h4k4_g8_rmsnorm()
    rep2 = g8.patch_walnut_h4k4_g8_rmsnorm()
    assert rep2["refcount"] == 2 and f5b._fast_rmsnorm_fwd_cuda is g8._g8_fast_rmsnorm_fwd_cuda
    g8.unpatch_walnut_h4k4_g8_rmsnorm()
    assert f5b._fast_rmsnorm_fwd_cuda is g8._g8_fast_rmsnorm_fwd_cuda
    g8.unpatch_walnut_h4k4_g8_rmsnorm()
    assert all(getattr(f5b, a) is orig[k] for k, (a, _) in g8._SWAPS.items()), "unpatch did not restore"
    # buried case (#2233 P2-b): a later patcher wraps g8, g8 is unpatched first -> g8 stays a working link
    g8.patch_walnut_h4k4_g8_rmsnorm()
    inner = f5b._fast_rmsnorm_fwd_cuda
    outer = lambda x_, w_, e_: inner(x_, w_, e_)  # noqa: E731
    f5b._fast_rmsnorm_fwd_cuda = outer
    g8.unpatch_walnut_h4k4_g8_rmsnorm()
    assert f5b._fast_rmsnorm_fwd_cuda is outer and "fwd" in g8._ORIG and "bwd" not in g8._ORIG
    xe = torch.randn(3, 9000, device=DEV, dtype=torch.bfloat16)  # D > 8192 -> g8 fallback through _ORIG["fwd"]
    ya, ra = f5b._fast_rmsnorm_fwd_cuda(xe, torch.ones(9000, device=DEV), 1e-6)
    yb, rb = orig["fwd"](xe, torch.ones(9000, device=DEV), 1e-6)
    assert torch.equal(ya, yb) and torch.equal(ra, rb)
    g8.patch_walnut_h4k4_g8_rmsnorm()  # re-install while buried: must not wrap `outer` (would recurse)
    assert f5b._fast_rmsnorm_fwd_cuda is outer and g8._ORIG["fwd"] is orig["fwd"]
    f5b._fast_rmsnorm_fwd_cuda = inner  # outer patcher leaves
    g8.unpatch_walnut_h4k4_g8_rmsnorm()
    assert all(getattr(f5b, a) is orig[k] for k, (a, _) in g8._SWAPS.items()) and not g8._ORIG
    print(f"  [fullgraph + swap] compiled fullgraph == eager (loss & grads torch.equal); swap refcount/restore + buried-unpatch OK {rep1['swapped']}")
    return {"fullgraph_exact": True, "swap_refcount_ok": True}


def test_mini_model_ddp_static_graph() -> dict[str, Any]:
    """Patched 5b fast paths inside a real 5b-patched mini H4-K4 step under DDP(static_graph=True): grads == unpatched."""
    import copy

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
        FusedResidMemsetConfig,
        patch_fused_resid_add_and_memset_sm103,
    )
    from gb300_speedup_lab.walnut_h4k4_lab import test_stateful_streaming_128m as h  # noqa: F401  (restores CVD below)

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29581")
    if not dist.is_initialized():
        dist.init_process_group("nccl", rank=0, world_size=1)
    torch.manual_seed(3)
    m = h._build_mini_corrgdn2(img_size=64, t_len=4, use_mf_bank=False, seed=31)
    h._activate_zero_init_weights(m, activate_mf_occ=False, activate_ic2=True, seed=31)
    m = m.to(DEV).train()
    rep = patch_fused_resid_add_and_memset_sm103(m, FusedResidMemsetConfig(enable_rmsnorm_zero_memset=True))
    frames = torch.rand(2, 4, 3, 64, 64, device=DEV)
    pm = h._make_prompt_mask(2, 64, 64, seed=32).to(DEV)

    def grads(model):
        dm = DDP(model, device_ids=[DEV.index or 0], static_graph=True, broadcast_buffers=False)
        out = None
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dm(frames, pm)
                loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
            loss.backward()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}, out["mask_logits"].detach()

    m2 = copy.deepcopy(m)
    g_ref, y_ref = grads(m)
    g8.patch_walnut_h4k4_g8_rmsnorm()
    try:
        g_new, y_new = grads(m2)
    finally:
        g8.unpatch_walnut_h4k4_g8_rmsnorm()
    diff = max(float((g_ref[k] - g_new[k]).abs().max()) for k in g_ref)
    assert torch.equal(y_ref, y_new) and diff == 0.0, f"patched mini-model step differs: {diff}"
    print(f"  [mini model DDP static_graph] 5b ({rep.patched_rmsnorms} rmsnorms) step with g8 swap: outputs & "
          f"{len(g_ref)} grads torch.equal")
    return {"patched_rmsnorms": int(rep.patched_rmsnorms), "grads_compared": len(g_ref)}


def run_gpu() -> dict[str, Any]:
    res = {}
    for fn in (test_exact_vs_5b_fast_paths, test_eager_exact_ops_autograd, test_input_guards, test_fullgraph_and_swap,
               test_mini_model_ddp_static_graph):
        t0 = time.time()
        print(f"[gpu] {fn.__name__} ...", flush=True)
        res[fn.__name__] = fn()
        print(f"[gpu] {fn.__name__} PASS ({time.time() - t0:.1f}s)", flush=True)
    return res


def _cg_bench(fn, iters: int = 30, inner: int = 10) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / inner)
    return sorted(ts)[len(ts) // 2]


def run_bench() -> dict[str, Any]:
    f5b = _f5b()
    res = {}
    for N, D in ((131136, 2048), (131072, 2048), (65600, 2048), (16400, 2048), (65536, 1024)):
        x = torch.randn(N, D, device=DEV, dtype=torch.bfloat16)
        r = torch.randn_like(x); dy = torch.randn_like(x); ds = torch.randn_like(x)
        w = torch.randn(D, device=DEV).float()
        _y, rs = f5b._fast_rmsnorm_fwd_cuda(x, w, 1e-6)
        s, _y2, rs2 = f5b._fast_add_rmsnorm_fwd_cuda(x, r, w, 1e-6)
        GB = N * D * 2 / 1e9
        row = {}
        for name, old, new, gb in (
            ("rmsnorm_fwd", lambda: f5b._fast_rmsnorm_fwd_cuda(x, w, 1e-6), lambda: g8.g8_rmsnorm_fwd_raw(x, w, 1e-6), 2 * GB),
            ("rmsnorm_bwd", lambda: f5b._fast_rmsnorm_bwd_cuda(x, w, dy, rs), lambda: g8.g8_rmsnorm_bwd_raw(x, w, dy, rs), 3 * GB),
            ("add_rmsnorm_fwd", lambda: f5b._fast_add_rmsnorm_fwd_cuda(x, r, w, 1e-6),
             lambda: g8.g8_rmsnorm_fwd_raw(x, w, 1e-6, r, inv_d_mul=True), 4 * GB),
            ("add_rmsnorm_bwd", lambda: f5b._fast_add_rmsnorm_bwd_cuda(s, w, ds, dy, rs2),
             lambda: g8.g8_rmsnorm_bwd_raw(s, w, dy, rs2, ds, dres_mode=1), 4 * GB),
            ("aten_rms_fwd_vs_g8", lambda: torch.nn.functional.rms_norm(x, (D,), w.to(x.dtype), 1e-6),
             lambda: g8.g8_rmsnorm_fwd_raw(x, w, 1e-6), 2 * GB),
        ):
            to, tn = _cg_bench(old), _cg_bench(new)
            row[name] = {"old_ms": round(to, 4), "new_ms": round(tn, 4), "old_TBps": round(gb / to, 2),
                         "new_TBps": round(gb / tn, 2), "speedup": round(to / tn, 3)}
        res[f"{N}x{D}"] = row
        print(f"  {N}x{D}: " + "  ".join(f"{k} {v['old_ms']:.4f}->{v['new_ms']:.4f} ms ({v['new_TBps']} TB/s)" for k, v in row.items()), flush=True)
    return res


def run_spills() -> dict[str, Any]:
    import glob
    import re
    import subprocess

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = Path(os.environ.get("G8_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g8")) / f"spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir), TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", "spills_inner"], env=env, check=True, timeout=1800)
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))
    assert ptxs, "no PTX emitted"
    from concurrent.futures import ThreadPoolExecutor

    def one(ptx: str) -> dict[str, Any]:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        bars = scan(txt)
        return {"kernel": name, "regs": max(v[0] for v in st.values()), "worst_bytes": max(max(v[1:]) for v in st.values()),
                "barriers": len(bars), "bars": bars}

    with ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(one, ptxs))
    worst = max(r["worst_bytes"] for r in rows)
    for r in rows:
        assert not r.pop("bars"), r
    bad = [r for r in rows if r["worst_bytes"]]
    assert worst == 0, f"spills: {bad[:5]}"
    print(f"  [spills] {len(ptxs)} launched specializations x (-O3, RA2+lineinfo): 0/0/0 B, 0 divergent barriers; "
          f"max regs {max(r['regs'] for r in rows)}")
    return {"specializations": len(ptxs), "worst_bytes": worst, "max_regs": max(r["regs"] for r in rows)}


def run_spills_inner() -> None:
    """Launch every static config the patcher can pick (dtypes x D x N-regime x res/dres modes)."""
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        for D in (256, 384, 512, 1000, 1024, 2048, 3072, 4096, 8192):
            for N in (7, 5000, 70000):
                if N * D > 70000 * 2048:
                    continue
                x = torch.randn(N, D, device=DEV, dtype=dt)
                w = torch.ones(D, device=DEV)
                y, rs = g8.g8_rmsnorm_fwd_raw(x, w, 1e-6)
                s, y2, rs2 = g8.g8_rmsnorm_fwd_raw(x, w, 1e-6, x, inv_d_mul=True)
                g8.g8_rmsnorm_fwd_raw(x, w, 1e-6, x, inv_d_mul=False)
                for mode in (0, 1, 2):
                    g8.g8_rmsnorm_bwd_raw(x, w, x, rs, (x if mode else None), dres_mode=mode)
    torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gpu", "bench", "spills", "spills_inner"), required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--key", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if a.mode == "spills_inner":
        run_spills_inner()
        return
    res = {"gpu": run_gpu, "bench": run_bench, "spills": run_spills}[a.mode]()
    if a.out:
        p = Path(a.out)
        blob = json.loads(p.read_text()) if p.exists() else {}
        blob[a.key or a.mode] = {"result": res, "gpu": torch.cuda.get_device_name(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        p.write_text(json.dumps(blob, indent=2, default=str))
    print(f"[{a.mode}] ALL PASS")


if __name__ == "__main__":
    main()
