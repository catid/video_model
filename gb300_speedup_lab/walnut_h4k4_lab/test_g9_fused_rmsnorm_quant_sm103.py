#!/usr/bin/env python3
"""Standalone runner for Task G9-B #1 (`g9_fused_rmsnorm_quant_sm103.py`).

  --mode gpu      torch.equal vs the original RMSNorm-backward kernels / launchers (dtypes x flags x shapes), launch
                  proof, fullgraph compile through the custom op, refcounted + buried-safe swap, DDP(static_graph)
  --mode spills   ptxas 0/0/0 B (-O3 and RA2) + 0 divergent barriers over every launched g9 specialization
  --mode bench    CUDA-graph timed A/B at the 400M H4-K4 shapes ([131072, 2048] bf16)
  --mode profile  production-config top-15 kernel hotspot tables (8x8x512, 8x16x512)
  --mode ab400m   same-process interleaved 400M A/B (G9 patch on top of the G8 B-1 patches)
"""

from __future__ import annotations

import argparse
import contextlib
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

if __name__ != "__main__" and not torch.cuda.is_available():  # standalone GPU runner; keep pytest CPU collection clean
    import pytest

    pytest.skip("test_g9_fused_rmsnorm_quant_sm103 is a CUDA-only standalone runner", allow_module_level=True)

import triton  # noqa: E402

from gb300_speedup_lab.walnut_h4k4_lab import g9_fused_rmsnorm_quant_sm103 as g9  # noqa: E402
from second_opt.vos import fp8_fused as f8  # noqa: E402
from second_opt.vos import nvfp4_qkv as nq  # noqa: E402

DEV = torch.device("cuda")


@contextlib.contextmanager
def patched():
    g9.patch_walnut_h4k4_g9_rmsnorm_quant()
    try:
        yield
    finally:
        g9.unpatch_walnut_h4k4_g9_rmsnorm_quant()


def _mk(shape, dt, seed, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(shape, device=DEV, generator=g) * scale).to(dt)


MULTI_SHAPES = [(131072, 2048), (16384, 2048), (4095, 2048), (300, 1024), (77, 512), (5, 4096), (33, 8192), (2048, 96)]
FLAGS = [(False, False, False, False), (False, False, False, True), (True, False, False, True), (True, True, False, True),
         (True, True, True, True), (True, True, True, False)]


def _multi_case(N, D, dt, flags, seed):
    x = _mk((N, D), dt, seed, 2.0)
    w = (1 + 0.2 * torch.randn(D, device=DEV)).float()
    dys = [_mk((N, D), dt, seed + 1 + i) for i in range(4)]
    ds = _mk((N, D), dt, seed + 9)
    rstd = torch.rand(N, device=DEV) + 0.5
    return x, w, dys, ds, rstd


def test_multi_exact() -> dict[str, Any]:
    """`_exec_rmsnorm_bwd_multi` and the `rmsnorm_bwd_multi_v1` op: patched == original (dx, dw torch.equal)."""
    n = 0
    for (N, D) in MULTI_SHAPES:
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            if dt != torch.bfloat16 and N * D > 16384 * 2048:
                continue
            for flags in FLAGS:
                x, w, dys, ds, rstd = _multi_case(N, D, dt, flags, 10 + n)
                args = (x, w, dys[0], dys[1], dys[2], dys[3], ds, rstd, *flags)
                r1 = nq._exec_rmsnorm_bwd_multi(*args)
                r2 = f8._rmsnorm_bwd_multi_v1(*args)
                with patched():
                    p1 = nq._exec_rmsnorm_bwd_multi(*args)
                    p2 = f8._rmsnorm_bwd_multi_v1(*args)
                for a, b, tag in ((r1, p1, "exec"), (r2, p2, "op")):
                    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), (tag, N, D, dt, flags)
                n += 1
    # mixed streams (#2286): bf16 x with fp32 dy/dsum must route to the ORIGINAL kernel (exact by construction)
    from triton.runtime import jit as _jit

    names: list[str] = []
    orig_run = _jit.JITFunction.run

    def run(self, *a, grid, warmup, **kw):
        names.append(self.fn.__name__)
        return orig_run(self, *a, grid=grid, warmup=warmup, **kw)

    hook = triton.knobs.runtime.launch_enter_hook
    for (N, D) in ((131072, 2048), (8192, 4096)):
        x, w, dys, ds, rstd = _multi_case(N, D, torch.bfloat16, None, 77)
        dyf = [d.float() for d in dys]
        args = (x, w, dyf[0], dyf[1], dyf[2], dyf[3], ds.float(), rstd, True, True, True, True)
        r1 = nq._exec_rmsnorm_bwd_multi(*args)
        r2 = f8._rmsnorm_bwd_multi_v1(*args)
        _jit.JITFunction.run = run
        triton.knobs.runtime.launch_enter_hook = lambda *a_, **k_: None
        try:
            with patched():
                p1 = nq._exec_rmsnorm_bwd_multi(*args)
                p2 = f8._rmsnorm_bwd_multi_v1(*args)
        finally:
            _jit.JITFunction.run = orig_run
            triton.knobs.runtime.launch_enter_hook = hook
        assert all(torch.equal(a[i], b[i]) for a, b in ((r1, p1), (r2, p2)) for i in (0, 1)), ("mixed", N, D)
        assert "_g9_rmsnorm_bwd_multi_kernel" not in names and names.count("_rmsnorm_bwd_multi_kernel") == 2, names
        names.clear()
        n += 1
    print(f"  [bwd_multi] {n} (shape x dtype x flags) configs x (_exec launcher, custom op): dx & dw torch.equal "
          f"(mixed bf16-x / fp32-dy streams route to the original kernel)")
    return {"configs": n}


def test_asym_untouched() -> dict[str, Any]:
    """The AsymKV bwd kernel is NOT swapped (pipelining it measured slower): the global is identical under the patch."""
    k = nq._wave7_rmsnorm_bwd_asym_kv_dsum_kernel
    with patched():
        assert nq._wave7_rmsnorm_bwd_asym_kv_dsum_kernel is k
    print("  [asym_kv_dsum] left untouched by the patch (pipelined copy measured 0.512 -> 0.639 ms)")
    return {"ok": True}


def test_launch_proof() -> dict[str, Any]:
    from triton.runtime import jit as _jit

    names: list[str] = []
    orig_run = _jit.JITFunction.run

    def run(self, *a, grid, warmup, **kw):
        names.append(self.fn.__name__)
        return orig_run(self, *a, grid=grid, warmup=warmup, **kw)

    x, w, dys, ds, rstd = _multi_case(4096, 2048, torch.bfloat16, None, 7)

    def step():
        nq._exec_rmsnorm_bwd_multi(x, w, dys[0], dys[1], dys[2], dys[3], ds, rstd, True, True, False, True)
        f8._rmsnorm_bwd_multi_v1(x, w, dys[0], dys[1], dys[2], dys[3], ds, rstd, False, False, False, True)
        torch.cuda.synchronize()

    import triton as _t

    hook = _t.knobs.runtime.launch_enter_hook
    _jit.JITFunction.run = run
    _t.knobs.runtime.launch_enter_hook = lambda *a_, **k_: None  # bypass fast-launch caches -> every launch visible
    try:
        step()
        base = list(names)
        names.clear()
        with patched():
            step()
        new = list(names)
    finally:
        _jit.JITFunction.run = orig_run
        _t.knobs.runtime.launch_enter_hook = hook
    old_k = {"_rmsnorm_bwd_multi_kernel"}
    new_k = {"_g9_rmsnorm_bwd_multi_kernel"}
    assert old_k <= set(base) and not (set(base) & new_k), base
    assert new_k <= set(new) and not (set(new) & old_k), new
    assert base.count("_rmsnorm_bwd_multi_kernel") == 2 and new.count("_g9_rmsnorm_bwd_multi_kernel") == 2
    print(f"  [launch proof] unpatched {base} -> patched {new}")
    return {"base": base, "new": new}


def test_compile_swap_buried() -> dict[str, Any]:
    """fullgraph compile through the custom op (patched == unpatched), refcount, identity restore, buried case."""
    import torch._dynamo as dynamo

    x, w, dys, ds, rstd = _multi_case(8192, 2048, torch.bfloat16, None, 3)

    def f(x, w, d1, d2, ds, rstd):
        dx, dw = f8._rmsnorm_bwd_multi_v1(x, w, d1, d2, d1, d1, ds, rstd, True, False, False, True)
        return dx.float().square().sum() + dw.sum()

    dynamo.reset()
    cf = torch.compile(f, fullgraph=True)
    a = cf(x, w, dys[0], dys[1], ds, rstd)
    with patched():
        b = cf(x, w, dys[0], dys[1], ds, rstd)
    assert torch.equal(a, b), "compiled patched != unpatched"
    orig = (f8._rmsnorm_bwd_multi_kernel, nq._exec_rmsnorm_bwd_multi)
    r1 = g9.patch_walnut_h4k4_g9_rmsnorm_quant()
    r2 = g9.patch_walnut_h4k4_g9_rmsnorm_quant()
    assert r1["refs"] == 1 and r2["refs"] == 2 and len(r1["swapped"]) == 2
    assert nq._exec_rmsnorm_bwd_multi is g9.g9_exec_rmsnorm_bwd_multi
    assert g9.unpatch_walnut_h4k4_g9_rmsnorm_quant() == 1 and nq._exec_rmsnorm_bwd_multi is g9.g9_exec_rmsnorm_bwd_multi
    assert g9.unpatch_walnut_h4k4_g9_rmsnorm_quant() == 0
    assert (f8._rmsnorm_bwd_multi_kernel, nq._exec_rmsnorm_bwd_multi) == orig
    assert g9.unpatch_walnut_h4k4_g9_rmsnorm_quant() == 0
    # buried: a later patcher wraps our launcher, we are unpatched first
    g9.patch_walnut_h4k4_g9_rmsnorm_quant()
    outer = lambda *a_, **k_: g9.g9_exec_rmsnorm_bwd_multi(*a_, **k_)  # noqa: E731
    nq._exec_rmsnorm_bwd_multi = outer
    g9.unpatch_walnut_h4k4_g9_rmsnorm_quant()
    assert nq._exec_rmsnorm_bwd_multi is outer and f8._rmsnorm_bwd_multi_kernel is orig[0]
    r = outer(x, w, dys[0], dys[1], dys[2], dys[3], ds, rstd, True, False, False, True)  # still a working link
    ref = orig[1](x, w, dys[0], dys[1], dys[2], dys[3], ds, rstd, True, False, False, True)
    assert torch.equal(r[0], ref[0]) and torch.equal(r[1], ref[1])
    g9.patch_walnut_h4k4_g9_rmsnorm_quant()  # re-patch while buried must not wrap `outer`
    assert nq._exec_rmsnorm_bwd_multi is outer and f8._rmsnorm_bwd_multi_kernel is g9._MULTI_SHIM
    nq._exec_rmsnorm_bwd_multi = g9.g9_exec_rmsnorm_bwd_multi  # outer patcher leaves
    g9.unpatch_walnut_h4k4_g9_rmsnorm_quant()
    assert (f8._rmsnorm_bwd_multi_kernel, nq._exec_rmsnorm_bwd_multi) == orig
    assert not g9._STATE["buried"]
    print("  [compile/swap] torch.compile(fullgraph=True) through rmsnorm_bwd_multi_v1: patched == unpatched; "
          "refcount/identity restore + buried unpatch/re-patch OK")
    return {"ok": True}


def test_ddp_static_graph() -> dict[str, Any]:
    """A DDP(static_graph=True) step whose backward runs `_exec_rmsnorm_bwd_multi`: grads torch.equal patched vs not."""
    import copy

    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29587")
    if not dist.is_initialized():
        dist.init_process_group("nccl", rank=0, world_size=1)

    class _NormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            rstd = torch.rsqrt(x.float().square().mean(-1) + 1e-6)
            ctx.save_for_backward(x, w, rstd)
            return (x.float() * rstd[:, None] * w.float()).to(x.dtype)

        @staticmethod
        def backward(ctx, dy):
            x, w, rstd = ctx.saved_tensors
            dyc = dy.contiguous()
            dx, dw = nq._exec_rmsnorm_bwd_multi(x, w, dyc, dyc, dyc, dyc, dyc, rstd, False, False, False, False)
            return dx, dw

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(256, 2048, bias=False)
            self.w = nn.Parameter(1 + 0.1 * torch.randn(2048))
            self.out = nn.Linear(2048, 64)

        def forward(self, x):
            h = self.lin(x).to(torch.bfloat16)
            return self.out(_NormFn.apply(h, self.w).float())

    torch.manual_seed(5)
    m = M().to(DEV)
    m2 = copy.deepcopy(m)
    x = torch.randn(4096, 256, device=DEV)

    def run(model):
        dm = DDP(model, device_ids=[DEV.index or 0], static_graph=True, broadcast_buffers=False)
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            dm(x).square().mean().backward()
        return {k: p.grad.clone() for k, p in model.named_parameters()}

    g0 = run(m)
    with patched():
        g1 = run(m2)
    assert all(torch.equal(g0[k], g1[k]) for k in g0), "DDP grads differ"
    print(f"  [DDP static_graph] 2 steps through _exec_rmsnorm_bwd_multi: {len(g0)} grads torch.equal")
    return {"grads": len(g0)}


GPU_TESTS = ("test_launch_proof", "test_multi_exact", "test_asym_untouched", "test_compile_swap_buried", "test_ddp_static_graph")


def run_gpu() -> dict[str, Any]:
    res = {}
    sel = [t for t in os.environ.get("G9_NQ_TESTS", ",".join(GPU_TESTS)).split(",") if t]
    for name in sel:
        t0 = time.time()
        print(f"[gpu] {name} ...", flush=True)
        res[name] = globals()[name]()
        print(f"[gpu] {name} PASS ({time.time() - t0:.1f}s)", flush=True)
    return res


# ----------------------------------------------------------------------------- bench


def _cg_bench(fn, iters: int = 20, inner: int = 4) -> float:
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
    del g
    return sorted(ts)[len(ts) // 2]


def run_bench() -> dict[str, Any]:
    res: dict[str, Any] = {}
    N, D = 131072, 2048
    x, w, dys, ds, rstd = _multi_case(N, D, torch.bfloat16, None, 1)
    for flags in FLAGS[1:5]:
        fn = lambda: nq._exec_rmsnorm_bwd_multi(x, w, dys[0], dys[1], dys[2], dys[3], ds, rstd, *flags)  # noqa: E731
        old = _cg_bench(fn)
        with patched():
            new = _cg_bench(fn)
        res[f"multi_{''.join('1' if f else '0' for f in flags)}"] = [round(old, 4), round(new, 4)]
        print(f"  bwd_multi flags={flags}: {old:.4f} -> {new:.4f} ms", flush=True)
    return res


# ----------------------------------------------------------------------------- spills


def run_spills() -> dict[str, Any]:
    import glob
    import re
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = Path(os.environ.get("G9_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g9nq")) / f"spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir), TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", "spills_inner"], env=env, check=True, timeout=1800)
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g9_"):
            return None
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        smem = json.loads(Path(ptx).with_suffix(".json").read_text()).get("shared", 0)
        return {"kernel": name, "regs": max(v[0] for v in st.values()), "worst_bytes": max(max(v[1:]) for v in st.values()),
                "barriers": len(scan(txt)), "smem": smem}

    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    assert rows, "no g9 PTX emitted"
    bad = [r for r in rows if r["worst_bytes"] or r["barriers"] or r["smem"] > 99 * 1024]
    assert not bad, bad[:5]
    print(f"  [spills] {len(rows)} launched g9 specializations x (-O3, RA2+lineinfo): 0/0/0 B, 0 divergent barriers, "
          f"max SMEM {max(r['smem'] for r in rows)} B, max regs {max(r['regs'] for r in rows)}")
    return {"specializations": len(rows), "max_regs": max(r["regs"] for r in rows), "max_smem": max(r["smem"] for r in rows)}


def run_spills_inner() -> None:
    with patched():
        for dt in (torch.bfloat16, torch.float16):
            for (N, D) in ((4096, 2048), (65536, 1024), (40000, 512), (8192, 4096), (4096, 96), (64, 8192), (131072, 2048)):
                x, w, dys, ds, rstd = _multi_case(N, D, dt, None, 1)
                for flags in FLAGS:
                    nq._exec_rmsnorm_bwd_multi(x, w, dys[0], dys[1], dys[2], dys[3], ds, rstd, *flags)
                    f8._rmsnorm_bwd_multi_v1(x, w, dys[0], dys[1], dys[2], dys[3], ds, rstd, *flags)
    torch.cuda.synchronize()


# ----------------------------------------------------------------------------- production profile + 400M A/B


def _build_prod(cfg: str, t_len: int):
    from gb300_speedup_lab.walnut_h4k4_lab import g7_t16_fullstack_audit as aud

    a = argparse.Namespace(pattern=os.environ.get("G9_AB_PATTERN", "HHAAHHAA"), config=cfg)
    return aud._build(a, aud.LADDER[cfg], t_len), aud


def _step_fns(model, opt, crit, zclip, gmoe_layers, B, T, S):
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3

    g = torch.Generator(device=DEV).manual_seed(123)
    frames = torch.randn(B, T, 3, S, S, device=DEV, dtype=torch.bfloat16, generator=g)
    prompt = (torch.rand(B, 1, S, S, device=DEV, generator=g) > 0.7).float()
    targets = (torch.rand(B, T, 1, S, S, device=DEV, generator=g) > 0.7).float()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = model(frames, prompt, return_aux=True)
            loss_vos, _ = crit(out["mask_logits"], targets, occ_logits=out.get("occ_logits"),
                               aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                               pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), unc_logits=out.get("unc_logits"),
                               return_metrics=False, **g3.qm_aux_loss_kwargs(out))
            loss = loss_vos + aux_acc.value(device=DEV) / float(max(1, aux_acc.count))
        loss.backward()
        zclip.clip(model.parameters())
        opt.step()
        for gl in gmoe_layers:
            gl.update_route_biases()
        return loss

    return step


def _base_patches(on: bool, model: Any) -> list[str]:
    """Shipped production lab stack the G9 delta is measured on top of: G8-A/G9-A GMoE (FP32 dW), G8-B2 trunk
    fusions, G8-B1 RMSNorm + GN (G5-B is part of the LADDER config build)."""
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8a
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gn_sm103 as g8g
    from gb300_speedup_lab.walnut_h4k4_lab import g8_rmsnorm_sm103 as g8r
    from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as g8b2

    if on:
        g8r.patch_walnut_h4k4_g8_rmsnorm()
        g8g.patch_walnut_h4k4_g8_gn()
        g8a.patch_walnut_h4k4_g8_gmoe(model)
        g8b2.patch_walnut_h4k4_g8_trunk_bw(model)
    else:
        g8b2.unpatch_walnut_h4k4_g8_trunk_bw(model)
        g8a.unpatch_walnut_h4k4_g8_gmoe(model)
        g8g.unpatch_walnut_h4k4_g8_gn()
        g8r.unpatch_walnut_h4k4_g8_rmsnorm()
    return ["g5b(LADDER)", "g8a_gmoe(fp32_wgrad)", "g8b2_trunk_bw", "g8b1_rmsnorm", "g8b1_gn"]


def run_profile() -> dict[str, Any]:
    import collections

    from torch.profiler import ProfilerActivity, profile

    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3

    cfg = os.environ.get("G9_AB_CONFIG", "PATHA")
    shapes = [tuple(int(v) for v in s.split("x")) for s in os.environ.get("G9_PROF_SHAPES", "8x8x512,8x16x512").split(",")]
    g3._set_train_vos_tf32()
    torch.manual_seed(0)
    (model, opt, crit, zclip, gmoe_layers, _pinfo, _rep), aud = _build_prod(cfg, max(T for _b, T, _s in shapes))
    base = _base_patches(True, model)
    g9.patch_walnut_h4k4_g9_rmsnorm_quant()
    res: dict[str, Any] = {"config": cfg, "patches": base + ["g9_rmsnorm_quant"]}
    for (B, T, S) in shapes:
        step = _step_fns(model, opt, crit, zclip, gmoe_layers, B, T, S)
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(2):
                step()
            torch.cuda.synchronize()
        agg: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
        for e in prof.events():
            if e.device_type.name == "CUDA":
                agg[e.name[:120]][0] += (e.time_range.end - e.time_range.start) / 2000.0
                agg[e.name[:120]][1] += 0.5
        total = sum(v[0] for v in agg.values())
        subs: dict[str, float] = collections.defaultdict(float)
        for nm, (ms, _c) in agg.items():
            subs[aud._subsystem(nm)] += ms
        top = sorted(agg.items(), key=lambda kv: -kv[1][0])[:15]
        tag = f"{B}x{T}x{S}"
        res[tag] = {"kernel_ms_per_step": round(total, 2),
                    "subsystems_ms": {k: round(v, 2) for k, v in sorted(subs.items(), key=lambda kv: -kv[1])},
                    "top15": [{"kernel": nm, "ms": round(ms, 3), "calls": c, "pct": round(100 * ms / total, 2),
                               "subsystem": aud._subsystem(nm)} for nm, (ms, c) in top]}
        print(f"[profile] {cfg} {tag}: {total:.1f} ms kernels/step", flush=True)
        for r in res[tag]["top15"]:
            print(f"   {r['ms']:8.3f} ms {r['pct']:5.2f}% x{r['calls']:5.1f} [{r['subsystem']}] {r['kernel'][:90]}", flush=True)
    g9.unpatch_walnut_h4k4_g9_rmsnorm_quant()
    _base_patches(False, model)
    return res


def run_ab400m() -> dict[str, Any]:
    import gc

    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3

    cfg = os.environ.get("G9_AB_CONFIG", "PATHA")
    shapes = [tuple(int(v) for v in s.split("x")) for s in os.environ.get("G9_AB_SHAPES", "8x8x512,4x16x512,8x16x512").split(",")]
    rounds = int(os.environ.get("G9_AB_ROUNDS", "4"))
    steps = int(os.environ.get("G9_AB_STEPS", "5"))
    g3._set_train_vos_tf32()
    torch.manual_seed(0)
    (model, opt, crit, zclip, gmoe_layers, _pinfo, _rep), _aud = _build_prod(cfg, max(T for _b, T, _s in shapes))
    base = _base_patches(True, model)
    res: dict[str, Any] = {"config": cfg, "baseline_patches": base, "rounds": rounds, "steps": steps}
    try:
        for (B, T, S) in shapes:
            torch.cuda.empty_cache()
            step = _step_fns(model, opt, crit, zclip, gmoe_layers, B, T, S)
            for mode in (0, 1, 0, 1):
                if mode:
                    g9.patch_walnut_h4k4_g9_rmsnorm_quant()
                step()
                if mode:
                    g9.unpatch_walnut_h4k4_g9_rmsnorm_quant()
            times: dict[str, list[float]] = {"base": [], "g9": []}
            peaks: dict[str, float] = {"base": 0.0, "g9": 0.0}
            for r in range(rounds):
                for mode in ((0, 1) if r % 2 == 0 else (1, 0)):
                    key = "g9" if mode else "base"
                    if mode:
                        g9.patch_walnut_h4k4_g9_rmsnorm_quant()
                    try:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        for _ in range(steps):
                            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            e0.record(); step(); e1.record(); torch.cuda.synchronize()
                            times[key].append(e0.elapsed_time(e1))
                        peaks[key] = max(peaks[key], torch.cuda.max_memory_allocated() / 2**30)
                    finally:
                        if mode:
                            g9.unpatch_walnut_h4k4_g9_rmsnorm_quant()

            def med(v):
                v = sorted(v)
                return v[len(v) // 2]

            tag = f"{B}x{T}x{S}"
            res[tag] = {"base_ms": round(med(times["base"]), 3), "g9_ms": round(med(times["g9"]), 3),
                        "delta_ms": round(med(times["g9"]) - med(times["base"]), 3),
                        "peak_gib": {k: round(v, 3) for k, v in peaks.items()}}
            print(f"[ab400m] {cfg} {tag}: base {res[tag]['base_ms']:.2f} -> G9 {res[tag]['g9_ms']:.2f} ms "
                  f"({res[tag]['delta_ms']:+.2f}); peak {res[tag]['peak_gib']}", flush=True)
            gc.collect()
    finally:
        _base_patches(False, model)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gpu", "bench", "spills", "spills_inner", "profile", "ab400m"), required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--key", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if a.mode == "spills_inner":
        run_spills_inner()
        return
    res = {"gpu": run_gpu, "bench": run_bench, "spills": run_spills, "profile": run_profile, "ab400m": run_ab400m}[a.mode]()
    if a.out:
        p = Path(a.out)
        blob = json.loads(p.read_text()) if p.exists() else {}
        blob[a.key or a.mode] = {"result": res, "gpu": torch.cuda.get_device_name(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        p.write_text(json.dumps(blob, indent=2, default=str))
    print(f"[{a.mode}] ALL PASS")


if __name__ == "__main__":
    main()
