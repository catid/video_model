#!/usr/bin/env python3
"""Standalone runner for Task G8 B-1 GroupNorm half (`g8_gn_sm103.py`).

  --mode gpu      torch.equal vs the replaced s19 cores / upstream fused_gn_gelu ops (fwd + bwd, every dtype / GELU
                  mode / layout / affine / tail regime), launch proof, autograd through the public APIs,
                  fullgraph compile, refcounted swap/unswap, DDP(static_graph) step
  --mode spills   ptxas 0/0/0 B (-O3 and RA2 gates) + 0 divergent barriers over every launched specialization
  --mode bench    CUDA-graph-timed op-level A/B at the FULL-stack 8x16x512 shapes -> JSON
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
import torch.nn as nn  # noqa: E402

from gb300_speedup_lab.loss_corr import s19_2tap_vosloss_fast as s19  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g8_gn_sm103 as g8  # noqa: E402
from second_opt.vos import fused_gn_gelu as fgg  # noqa: E402

if __name__ != "__main__" and not torch.cuda.is_available():  # standalone GPU runner; keep pytest CPU collection clean
    import pytest

    pytest.skip("test_g8_gn_sm103 is a CUDA-only standalone runner", allow_module_level=True)

DEV = torch.device("cuda")
GELU_STR = {0: None, 1: "none", 2: "tanh"}


@contextlib.contextmanager
def patched():
    g8.patch_walnut_h4k4_g8_gn()
    try:
        yield
    finally:
        g8.unpatch_walnut_h4k4_g8_gn()


@contextlib.contextmanager
def launch_log():
    """Record every Triton kernel name launched (disables s19's zero-overhead cache via an enter hook)."""
    import triton
    from triton.runtime import jit as _jit

    names: list[str] = []
    orig_run = _jit.JITFunction.run
    orig_hook = triton.knobs.runtime.launch_enter_hook

    def run(self, *a, grid, warmup, **kw):
        names.append(self.fn.__name__)
        return orig_run(self, *a, grid=grid, warmup=warmup, **kw)

    _jit.JITFunction.run = run
    triton.knobs.runtime.launch_enter_hook = lambda *a_, **k_: None
    try:
        yield names
    finally:
        _jit.JITFunction.run = orig_run
        triton.knobs.runtime.launch_enter_hook = orig_hook


def _eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride() and torch.equal(a, b)


def _mk(shape, dt, cl, seed, scale=1.0, offset=0.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    t = torch.randn(shape, device=DEV, dtype=torch.float32, generator=g) * scale + offset
    t = t.to(dt)
    return t.contiguous(memory_format=torch.channels_last) if cl else t.contiguous()


# ----------------------------------------------------------------------------- (A) s19 cores


S19_CASES = [  # (N, C, H, W, G)
    (2, 128, 128, 128, 32), (2, 64, 256, 256, 32), (3, 32, 128, 128, 32), (2, 256, 64, 64, 32), (2, 256, 32, 32, 32),
    (2, 64, 64, 64, 32), (2, 64, 40, 40, 8), (3, 128, 7, 9, 4), (1, 32, 1, 1, 1), (2, 256, 33, 31, 64), (5, 64, 3, 50, 2),
]


def test_s19_cores_exact() -> dict[str, Any]:
    n = 0
    for ci, (N, C, H, W, G) in enumerate(S19_CASES):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            for gm in (0, 1, 2):
                for cl in (False, True):
                    # full affine matrix on bf16 GELU-exact (the FULL-stack config); (w, b) elsewhere
                    for aff in ((True, True), (True, False), (False, False)) if (dt == torch.bfloat16 and gm == 1) else ((True, True),):
                        if dt != torch.bfloat16 and (H * W > 16384 or (ci % 2 == 1 and cl)):
                            continue
                        x = _mk((N, C, H, W), dt, cl, 7 + n, 1.5, 0.3)
                        w = _mk((C,), torch.float32, False, 11 + n, 0.5, 1.0) if aff[0] else None
                        b = _mk((C,), torch.float32, False, 13 + n, 0.2) if aff[1] else None
                        dy = _mk((N, C, H, W), dt, cl, 17 + n)
                        ref_f = s19._s19_gn_fwd_core(x, w, b, G, 1e-5, gm)
                        new_f = g8.g8_s19_gn_fwd_core(x, w, b, G, 1e-5, gm)
                        assert all(_eq(r, q) for r, q in zip(ref_f, new_f)), ("s19 fwd", N, C, H, W, G, dt, gm, cl, aff)
                        mean, rstd = ref_f[1], ref_f[2]
                        for need in ((True, True, True), (False, True, True), (True, False, False)):
                            ref_b = s19._s19_gn_bwd_core(dy, x, w, b, mean, rstd, G, 1e-5, gm, *need)
                            new_b = g8.g8_s19_gn_bwd_core(dy, x, w, b, mean, rstd, G, 1e-5, gm, *need)
                            assert all(_eq(r, q) for r, q in zip(ref_b, new_b)), ("s19 bwd", N, C, H, W, G, dt, gm, cl, aff, need)
                        n += 1
    print(f"  [s19 cores] {n} configs (shape x dtype x gelu x layout x affine) x fwd + 3 bwd need-sets: torch.equal")
    return {"configs": n}


# ----------------------------------------------------------------------------- (B) upstream ops


ADD_CASES = [  # (N, C, H, W, G)
    (64, 48, 256, 256, 16), (2, 128, 128, 128, 32), (2, 64, 128, 128, 32), (2, 256, 32, 32, 32), (3, 20, 30, 50, 5),
    (2, 48, 5, 7, 16), (1, 32, 1, 1, 1), (2, 64, 64, 64, 32),
]
PS2_CASES = [  # (N, C, H4, W4, G, skip)
    (64, 48, 128, 128, 16, True), (2, 128, 64, 64, 32, True), (2, 256, 32, 32, 32, False), (3, 32, 15, 22, 8, True),
    (2, 48, 3, 5, 16, False), (1, 32, 1, 1, 1, True),
]


def _code(dt):
    return fgg._DTYPE_TO_CODE[dt]


def _add_case(N, C, H, W, G, dt, gm, cl, aff, seed):
    a = _mk((N, C, H, W), dt, cl, seed, 1.2, 0.4)
    bb = _mk((N, C, H, W), dt, cl, seed + 1, 0.8)
    w = _mk((C,), torch.float32, False, seed + 2, 0.5, 1.0) if aff else None
    b = _mk((C,), torch.float32, False, seed + 3, 0.2) if aff else None
    dy = _mk((N, C, H, W), dt, cl, seed + 4)
    y, m, r = fgg._fused_add_gn_gelu_fwd_op(a, bb, w, b, G, 1e-5, gm, _code(dt), cl)
    outs = [y, m, r]
    for need in ((True, True, True), (True, False, False), (False, True, True)):
        outs += list(fgg._fused_add_gn_gelu_bwd_op(dy, a, bb, w, b, m, r, G, gm, *need, cl))
    return outs


def _ps2_case(N, C, H4, W4, G, skip, dt, gm, cl, aff, seed):
    up = _mk((N, 4 * C, H4, W4), dt, cl, seed, 1.2, 0.4)
    sk = _mk((N, C, 2 * H4, 2 * W4), dt, cl, seed + 1, 0.8) if skip else None
    w = _mk((C,), torch.float32, False, seed + 2, 0.5, 1.0) if aff else None
    b = _mk((C,), torch.float32, False, seed + 3, 0.2) if aff else None
    dy = _mk((N, C, 2 * H4, 2 * W4), dt, cl, seed + 4)
    y, m, r = fgg._fused_ps2_add_gn_gelu_fwd_op(up, sk, w, b, G, 1e-5, gm, _code(dt), cl)
    outs = [y, m, r]
    for need in ((True, True, True, True), (True, False, False, False), (False, True, True, True)):
        outs += list(fgg._fused_ps2_add_gn_gelu_bwd_op(dy, up, sk, w, b, m, r, G, gm, *need, cl, cl))
    return outs


def test_upstream_ops_exact() -> dict[str, Any]:
    n = 0
    for (N, C, H, W, G) in ADD_CASES:
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            for gm in (0, 1, 2):
                for cl in (False, True):
                    if N * H * W >= 64 * 65536 and (dt != torch.bfloat16 or gm == 2 or not cl):
                        continue
                    for aff in (True, False):
                        ref = _add_case(N, C, H, W, G, dt, gm, cl, aff, 100 + n)
                        with patched():
                            new = _add_case(N, C, H, W, G, dt, gm, cl, aff, 100 + n)
                        assert all(_eq(r, q) for r, q in zip(ref, new)), ("add", N, C, H, W, G, dt, gm, cl, aff)
                        n += 1
    m = 0
    for (N, C, H4, W4, G, skip) in PS2_CASES:
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            for gm in (0, 1, 2):
                for cl in (False, True):
                    if N * H4 * W4 >= 64 * 16384 and (dt != torch.bfloat16 or gm == 2 or not cl):
                        continue
                    for aff in (True, False):
                        ref = _ps2_case(N, C, H4, W4, G, skip, dt, gm, cl, aff, 300 + m)
                        with patched():
                            new = _ps2_case(N, C, H4, W4, G, skip, dt, gm, cl, aff, 300 + m)
                        assert all(_eq(r, q) for r, q in zip(ref, new)), ("ps2", N, C, H4, W4, G, skip, dt, gm, cl, aff)
                        m += 1
    print(f"  [upstream ops] fused_add_gn_gelu {n} + fused_ps2_add_gn_gelu {m} configs x fwd + 3 bwd need-sets "
          f"(incl. the N=64 L2-chunked FULL shapes): torch.equal")
    return {"add_configs": n, "ps2_configs": m}


def test_launch_proof() -> dict[str, Any]:
    """The patched path really launches the g8 kernels (and only them) for every swapped stage."""
    x = _mk((2, 64, 64, 64), torch.bfloat16, True, 1)
    a = _mk((2, 48, 64, 64), torch.bfloat16, True, 2)
    up = _mk((2, 4 * 48, 32, 32), torch.bfloat16, True, 3)
    w = torch.ones(64, device=DEV)
    w48 = torch.ones(48, device=DEV)

    def step():
        y, m, r = s19._s19_gn_gelu_fast_fwd_op(x, w, w, 32, 1e-5, 1)
        s19._s19_gn_gelu_fast_bwd_op(y, x, w, w, m, r, 32, 1e-5, 1, True, True, True)
        y2, m2, r2 = fgg._fused_add_gn_gelu_fwd_op(a, a, w48, w48, 16, 1e-5, 1, _code(torch.bfloat16), True)
        fgg._fused_add_gn_gelu_bwd_op(y2, a, a, w48, w48, m2, r2, 16, 1, True, True, True, True)
        y3, m3, r3 = fgg._fused_ps2_add_gn_gelu_fwd_op(up, a, w48, w48, 16, 1e-5, 1, _code(torch.bfloat16), True)
        fgg._fused_ps2_add_gn_gelu_bwd_op(y3, up, a, w48, w48, m3, r3, 16, 1, True, True, True, True, True, True)
        torch.cuda.synchronize()

    with launch_log() as base:
        step()
    with patched(), launch_log() as new:
        step()
    swapped_old = {"_s17_gn_stats_pass1_kernel", "_s19_gn_fwd_pass2_vec_kernel", "_s19_gn_bwd_pass1_vec_kernel",
                   "_s19_gn_bwd_pass2_vec_kernel", "_nhwc_add_gn_stats_pass1_kernel", "_nhwc_add_gn_bwd_pass1_kernel",
                   "_nhwc_ps2_add_gn_stats_pass1_kernel", "_nhwc_ps2_add_gn_bwd_pass1_kernel",
                   "_nhwc_add_gn_fwd_pass2_kernel", "_nhwc_add_gn_bwd_pass2_dx_kernel",
                   "_nhwc_ps2_add_gn_fwd_pass2_kernel", "_nhwc_ps2_add_gn_bwd_pass2_dx_kernel"}
    g8_names = {"_g8_gn_stats_p1_kernel", "_g8_gn_fwd_p2_kernel", "_g8_gn_bwd_p1_kernel", "_g8_gn_bwd_p2_kernel",
                "_g8_nhwc_add_gn_stats_pass1_kernel", "_g8_nhwc_add_gn_bwd_pass1_kernel",
                "_g8_nhwc_ps2_add_gn_stats_pass1_kernel", "_g8_nhwc_ps2_add_gn_bwd_pass1_kernel",
                "_g8_nhwc_add_gn_fwd_pass2_kernel", "_g8_nhwc_add_gn_bwd_pass2_dx_kernel",
                "_g8_nhwc_ps2_add_gn_fwd_pass2_kernel", "_g8_nhwc_ps2_add_gn_bwd_pass2_dx_kernel"}
    assert swapped_old <= set(base) and not (set(base) & g8_names), base
    assert g8_names <= set(new) and not (set(new) & swapped_old), new
    assert len(base) == len(new), (len(base), len(new))
    assert not g8.g8_gn_patched() and s19._s19_gn_fwd_core is not g8.g8_s19_gn_fwd_core
    print(f"  [launch proof] unpatched {len(base)} launches -> patched {len(new)}: all 12 swapped stages run g8 kernels")
    return {"launches": len(new)}


def _ref_model(C=64):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(3, C, 3, padding=1)
            self.w1 = nn.Parameter(torch.rand(C) + 0.5)
            self.b1 = nn.Parameter(torch.randn(C) * 0.1)
            self.c2 = nn.Conv2d(C, 48, 1)
            self.w2 = nn.Parameter(torch.rand(48) + 0.5)
            self.b2 = nn.Parameter(torch.randn(48) * 0.1)
            self.up = nn.Conv2d(48, 4 * 48, 1)
            self.w3 = nn.Parameter(torch.rand(48) + 0.5)
            self.b3 = nn.Parameter(torch.randn(48) * 0.1)

        def forward(self, x):
            h = s19.s19_fused_groupnorm_gelu(self.c1(x), self.w1, self.b1, num_groups=32)
            h2 = self.c2(h)
            h3 = fgg.fused_add_groupnorm_gelu(h2, h2 * 0.5, self.w2, self.b2, num_groups=16)
            sk = torch.nn.functional.interpolate(h3, scale_factor=2.0, mode="nearest")
            return fgg.fused_ps2_add_gn_gelu(self.up(h3), sk, self.w3, self.b3, num_groups=16)

    return M


def _grads(model, x, compiled=None):
    fn = compiled if compiled is not None else model
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = fn(x)
        loss = y.float().square().mean()
    loss.backward()
    return y.detach(), {k: p.grad.clone() for k, p in model.named_parameters()}


def test_autograd_fullgraph_swap() -> dict[str, Any]:
    torch.manual_seed(0)
    model = _ref_model()().to(DEV).to(memory_format=torch.channels_last)
    x = torch.randn(4, 3, 48, 48, device=DEV).contiguous(memory_format=torch.channels_last)
    y0, g0 = _grads(model, x)
    with patched():
        y1, g1 = _grads(model, x)
    assert torch.equal(y0, y1) and all(torch.equal(g0[k], g1[k]) for k in g0), "eager autograd differs"
    import torch._dynamo as dynamo

    dynamo.reset()
    comp = torch.compile(model, fullgraph=True, dynamic=False)
    y2, g2 = _grads(model, x, comp)
    with patched():
        y3, g3 = _grads(model, x, comp)
    assert torch.equal(y2, y3) and all(torch.equal(g2[k], g3[k]) for k in g2), "compiled patched != compiled unpatched"
    # refcount + identity-guarded restore
    orig = (s19._s19_gn_fwd_core, s19._s19_gn_bwd_core, fgg._nhwc_add_gn_bwd_pass1_kernel)
    r1 = g8.patch_walnut_h4k4_g8_gn()
    r2 = g8.patch_walnut_h4k4_g8_gn()
    assert r1["refs"] == 1 and r2["refs"] == 2 and len(r1["swapped"]) == 10
    assert s19._s19_gn_fwd_core is g8.g8_s19_gn_fwd_core and fgg._nhwc_add_gn_bwd_pass1_kernel is g8._UP_ADD_BWD_P1
    assert g8.unpatch_walnut_h4k4_g8_gn() == 1 and s19._s19_gn_fwd_core is g8.g8_s19_gn_fwd_core
    assert g8.unpatch_walnut_h4k4_g8_gn() == 0
    assert (s19._s19_gn_fwd_core, s19._s19_gn_bwd_core, fgg._nhwc_add_gn_bwd_pass1_kernel) == orig
    assert g8.unpatch_walnut_h4k4_g8_gn() == 0  # extra unpatch is a no-op
    # buried case: a later patcher wraps one of our globals and we are unpatched first
    g8.patch_walnut_h4k4_g8_gn()
    outer = lambda *a_, **k_: g8.g8_s19_gn_fwd_core(*a_, **k_)  # noqa: E731
    s19._s19_gn_fwd_core = outer
    g8.unpatch_walnut_h4k4_g8_gn()
    assert s19._s19_gn_fwd_core is outer and s19._s19_gn_bwd_core is orig[1] and "_s19_gn_fwd_core" in g8._STATE["buried"]
    g8.patch_walnut_h4k4_g8_gn()  # re-install while buried: must not wrap `outer`
    assert s19._s19_gn_fwd_core is outer and s19._s19_gn_bwd_core is g8.g8_s19_gn_bwd_core
    s19._s19_gn_fwd_core = g8.g8_s19_gn_fwd_core  # outer patcher leaves
    g8.unpatch_walnut_h4k4_g8_gn()
    assert (s19._s19_gn_fwd_core, s19._s19_gn_bwd_core, fgg._nhwc_add_gn_bwd_pass1_kernel) == orig and not g8._STATE["buried"]
    print(f"  [autograd/fullgraph/swap] eager + torch.compile(fullgraph=True) s19 GN-GELU -> add-GN -> ps2-add-GN "
          f"chain: y & {len(g0)} grads torch.equal patched vs unpatched; refcount/restore + buried-unpatch OK")
    return {"grads": len(g0)}


def test_ddp_static_graph() -> dict[str, Any]:
    import copy

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29583")
    if not dist.is_initialized():
        dist.init_process_group("nccl", rank=0, world_size=1)
    torch.manual_seed(1)
    m = _ref_model()().to(DEV).to(memory_format=torch.channels_last)
    m2 = copy.deepcopy(m)
    x = torch.randn(4, 3, 64, 64, device=DEV).contiguous(memory_format=torch.channels_last)

    def run(model):
        dm = DDP(model, device_ids=[DEV.index or 0], static_graph=True, broadcast_buffers=False)
        out = None
        for _ in range(2):
            out, g = _grads(model, x, dm)
        return out, g

    y0, g0 = run(m)
    with patched():
        y1, g1 = run(m2)
    assert torch.equal(y0, y1) and all(torch.equal(g0[k], g1[k]) for k in g0), "DDP static_graph step differs"
    print(f"  [DDP static_graph] 2 steps: outputs & {len(g0)} grads torch.equal patched vs unpatched")
    return {"grads": len(g0)}


GPU_TESTS = ("test_launch_proof", "test_s19_cores_exact", "test_upstream_ops_exact", "test_autograd_fullgraph_swap",
             "test_ddp_static_graph")


def run_gpu() -> dict[str, Any]:
    res = {}
    sel = [t for t in os.environ.get("G8_GN_TESTS", ",".join(GPU_TESTS)).split(",") if t]
    for fn in (globals()[t] for t in sel):
        t0 = time.time()
        print(f"[gpu] {fn.__name__} ...", flush=True)
        res[fn.__name__] = fn()
        print(f"[gpu] {fn.__name__} PASS ({time.time() - t0:.1f}s)", flush=True)
    return res


# ----------------------------------------------------------------------------- bench


def _cg_bench(fn, iters: int = 20, inner: int = 5) -> float:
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


def _ab(fn) -> tuple[float, float]:
    old = _cg_bench(fn)
    with patched():
        new = _cg_bench(fn)
    return old, new


def run_bench() -> dict[str, Any]:
    """Op-level A/B at the FULL-stack 8x16x512 shapes (N = B*T = 128 frames), bf16 channels_last, GELU exact."""
    N = int(os.environ.get("G8_GN_BENCH_N", "128"))
    bf = torch.bfloat16
    res: dict[str, Any] = {}
    tot_old = tot_new = 0.0
    # s19 gn_gelu_fast (fwd = stats p1 + merge + fwd p2; bwd = bwd p1 + c1c2 + bwd p2 + dwdb), (C, H, W, calls/step)
    for (C, H, W, calls) in ((128, 128, 128, 4), (64, 256, 256, 2), (32, 128, 128, 1), (256, 64, 64, 1), (256, 32, 32, 2), (64, 64, 64, 1)):
        x = _mk((N, C, H, W), bf, True, 1)
        w = torch.ones(C, device=DEV)
        y, m, r = s19._s19_gn_gelu_fast_fwd_op(x, w, w, 32, 1e-5, 1)
        fo, fn_ = _ab(lambda: s19._s19_gn_gelu_fast_fwd_op(x, w, w, 32, 1e-5, 1))
        bo, bn = _ab(lambda: s19._s19_gn_gelu_fast_bwd_op(y, x, w, w, m, r, 32, 1e-5, 1, True, True, True))
        k = f"s19_C{C}_{H}x{W}"
        res[k] = {"calls_per_step_8x8": calls, "fwd_ms": [round(fo, 4), round(fn_, 4)], "bwd_ms": [round(bo, 4), round(bn, 4)]}
        tot_old += calls * (fo + bo)
        tot_new += calls * (fn_ + bn)
        print(f"  {k}: fwd {fo:.4f}->{fn_:.4f}  bwd {bo:.4f}->{bn:.4f} ms", flush=True)
        del x, y
    # upstream add-GN-GELU, (C, H, W, G, calls/step)
    for (C, H, W, G, calls) in ((48, 256, 256, 16, 4), (128, 128, 128, 32, 1), (64, 128, 128, 32, 1)):
        a = _mk((N, C, H, W), bf, True, 2)
        w = torch.ones(C, device=DEV)
        y, m, r = fgg._fused_add_gn_gelu_fwd_op(a, a, w, w, G, 1e-5, 1, _code(bf), True)
        fo, fn_ = _ab(lambda: fgg._fused_add_gn_gelu_fwd_op(a, a, w, w, G, 1e-5, 1, _code(bf), True))
        bo, bn = _ab(lambda: fgg._fused_add_gn_gelu_bwd_op(y, a, a, w, w, m, r, G, 1, True, True, True, True))
        k = f"add_C{C}_{H}x{W}"
        res[k] = {"calls_per_step_8x8": calls, "fwd_ms": [round(fo, 4), round(fn_, 4)], "bwd_ms": [round(bo, 4), round(bn, 4)]}
        tot_old += calls * (fo + bo)
        tot_new += calls * (fn_ + bn)
        print(f"  {k}: fwd {fo:.4f}->{fn_:.4f}  bwd {bo:.4f}->{bn:.4f} ms", flush=True)
        del a, y
    # upstream ps2-add-GN-GELU, (C, H4, W4, G, skip, calls/step)
    for (C, H4, W4, G, skip, calls) in ((48, 128, 128, 16, True, 4), (128, 64, 64, 32, True, 1), (256, 32, 32, 32, False, 1)):
        up = _mk((N, 4 * C, H4, W4), bf, True, 3)
        sk = _mk((N, C, 2 * H4, 2 * W4), bf, True, 4) if skip else None
        w = torch.ones(C, device=DEV)
        y, m, r = fgg._fused_ps2_add_gn_gelu_fwd_op(up, sk, w, w, G, 1e-5, 1, _code(bf), True)
        fo, fn_ = _ab(lambda: fgg._fused_ps2_add_gn_gelu_fwd_op(up, sk, w, w, G, 1e-5, 1, _code(bf), True))
        bo, bn = _ab(lambda: fgg._fused_ps2_add_gn_gelu_bwd_op(y, up, sk, w, w, m, r, G, 1, True, skip, True, True, True, True))
        k = f"ps2_C{C}_{H4}x{W4}" + ("_skip" if skip else "")
        res[k] = {"calls_per_step_8x8": calls, "fwd_ms": [round(fo, 4), round(fn_, 4)], "bwd_ms": [round(bo, 4), round(bn, 4)]}
        tot_old += calls * (fo + bo)
        tot_new += calls * (fn_ + bn)
        print(f"  {k}: fwd {fo:.4f}->{fn_:.4f}  bwd {bo:.4f}->{bn:.4f} ms", flush=True)
        del up, sk, y
    res["weighted_total_ms"] = {"N": N, "old": round(tot_old, 3), "new": round(tot_new, 3), "delta": round(tot_new - tot_old, 3)}
    print(f"  weighted (8x8 call counts) total at N={N}: {tot_old:.3f} -> {tot_new:.3f} ms ({tot_new - tot_old:+.3f})")
    return res


# ----------------------------------------------------------------------------- spills


def run_spills() -> dict[str, Any]:
    import glob
    import re
    import subprocess

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = Path(os.environ.get("G8_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g8")) / f"gn_spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir), TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"))
    nparts = int(os.environ.get("G8_GN_SPILL_PARTS", "12"))
    procs = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--mode", "spills_inner"],
                              env=dict(env, G8_GN_SPILL_PART=f"{i}/{nparts}")) for i in range(nparts)]
    assert all(pr.wait(timeout=1800) == 0 for pr in procs), "spills_inner failed"
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))
    from concurrent.futures import ThreadPoolExecutor

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g8_"):
            return None  # unchanged upstream helper kernels (merge / c1c2 / dwdb) are not ours
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        bars = scan(txt)
        return {"kernel": name, "regs": max(v[0] for v in st.values()), "worst_bytes": max(max(v[1:]) for v in st.values()),
                "barriers": len(bars), "bars": bars}

    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    worst = max((r["worst_bytes"] for r in rows), default=0)
    for r in rows:
        assert not r.pop("bars"), r
    assert rows, "no g8 PTX emitted"
    bad = [r for r in rows if r["worst_bytes"]]
    assert worst == 0, f"spills: {bad[:5]}"
    kinds = sorted({r["kernel"] for r in rows})
    print(f"  [spills] {len(rows)} launched g8 specializations ({len(kinds)} kernels) x (-O3, RA2+lineinfo): 0/0/0 B, "
          f"0 divergent barriers; max regs {max(r['regs'] for r in rows)}")
    return {"specializations": len(rows), "kernels": kinds, "worst_bytes": worst, "max_regs": max(r["regs"] for r in rows)}


def run_spills_inner() -> None:
    """Launch every g8 specialization reachable from the patched ops (dtype x C x gelu x affine x skip x tile regime).

    Sharded over parallel processes (`G8_GN_SPILL_PART=i/n`, round-robin over the combos) sharing one Triton cache.
    """
    part, nparts = (int(v) for v in os.environ.get("G8_GN_SPILL_PART", "0/1").split("/"))
    combo = [-1]

    def mine() -> bool:
        combo[0] += 1
        return combo[0] % nparts == part

    with patched():
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            for C in (32, 64, 128, 256):
                for (H, W) in ((64, 64), (7, 9), (45, 47), (129, 129), (128, 128)):
                    x = _mk((2, C, H, W), dt, True, 1)
                    for gm in (0, 1, 2):
                        for aff in ((True, True), (False, False), (True, False), (False, True)):
                            if not mine():
                                continue
                            w = torch.ones(C, device=DEV) if aff[0] else None
                            b = torch.ones(C, device=DEV) if aff[1] else None
                            for G in ((32, C // 2) if C >= 64 else (32,)):
                                y, m, r = g8.g8_s19_gn_fwd_core(x, w, b, G, 1e-5, gm)
                                for need in ((True, True, True), (False, True, True)):
                                    g8.g8_s19_gn_bwd_core(y, x, w, b, m, r, G, 1e-5, gm, *need)
            for C in (20, 48, 64, 128, 256):
                G = 4 if C == 20 else 16
                for (H4, W4) in ((20, 20), (21, 19), (128, 128)):
                  a = _mk((2, C, 2 * H4, 2 * W4), dt, True, 2)
                  up = _mk((2, 4 * C, H4, W4), dt, True, 3)
                  for gm in (0, 1, 2):
                    for aff in (True, False):
                        if not mine():
                            continue
                        w = torch.ones(C, device=DEV) if aff else None
                        y, m, r = fgg._fused_add_gn_gelu_fwd_op(a, a, w, w, G, 1e-5, gm, _code(dt), True)
                        fgg._fused_add_gn_gelu_bwd_op(y, a, a, w, w, m, r, G, gm, True, True, True, True)
                        for sk in (a, None):
                            y, m, r = fgg._fused_ps2_add_gn_gelu_fwd_op(up, sk, w, w, G, 1e-5, gm, _code(dt), True)
                            fgg._fused_ps2_add_gn_gelu_bwd_op(y, up, sk, w, w, m, r, G, gm, True, sk is not None, True, True, True, True)
    torch.cuda.synchronize()


# ----------------------------------------------------------------------------- 400M A/B


def run_ab400m() -> dict[str, Any]:
    """Same-process interleaved A/B on the 400M H4-K4 stack: B-1 (RMSNorm swap + GN swap) vs unpatched.

    Env: G8_AB_CONFIG (FULL), G8_AB_PATTERN (HHAAHHAA), G8_AB_SHAPES (8x8x512,4x16x512,8x16x512), G8_AB_ROUNDS (4),
    G8_AB_STEPS (6 per round), G8_AB_PARTS (rms,gn). Before timing, a grad-parity check at the first shape: two
    unpatched fwd+bwd passes give the deterministic-parameter set; the patched pass must be bit-identical there.
    """
    import gc

    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3
    from gb300_speedup_lab.walnut_h4k4_lab import g7_t16_fullstack_audit as aud
    from gb300_speedup_lab.walnut_h4k4_lab import g8_rmsnorm_sm103 as g8r

    cfg = os.environ.get("G8_AB_CONFIG", "FULL")
    pattern = os.environ.get("G8_AB_PATTERN", "HHAAHHAA")
    specs = [tuple(int(v) for v in s.split("x")) for s in os.environ.get("G8_AB_SHAPES", "8x8x512,4x16x512,8x16x512").split(",")]
    rounds = int(os.environ.get("G8_AB_ROUNDS", "4"))
    steps = int(os.environ.get("G8_AB_STEPS", "6"))
    parts = set(os.environ.get("G8_AB_PARTS", "rms,gn").split(","))

    def patch():
        if "rms" in parts:
            g8r.patch_walnut_h4k4_g8_rmsnorm()
        if "gn" in parts:
            g8.patch_walnut_h4k4_g8_gn()

    def unpatch():
        if "gn" in parts:
            g8.unpatch_walnut_h4k4_g8_gn()
        if "rms" in parts:
            g8r.unpatch_walnut_h4k4_g8_rmsnorm()

    g3._set_train_vos_tf32()
    torch.manual_seed(0)
    a = argparse.Namespace(pattern=pattern, config=cfg)
    model, opt, crit, zclip, gmoe_layers, pinfo, rep = aud._build(a, aud.LADDER[cfg], max(T for _B, T, _S in specs))
    print(f"[ab400m] {pattern} {cfg} built; parts={sorted(parts)}", flush=True)
    res: dict[str, Any] = {"config": cfg, "pattern": pattern, "parts": sorted(parts), "rounds": rounds, "steps": steps}

    def batch(B, T, S):
        g = torch.Generator(device=DEV).manual_seed(123)
        frames = torch.randn(B, T, 3, S, S, device=DEV, dtype=torch.bfloat16, generator=g)
        prompt = (torch.rand(B, 1, S, S, device=DEV, generator=g) > 0.7).float()
        targets = (torch.rand(B, T, 1, S, S, device=DEV, generator=g) > 0.7).float()
        return frames, prompt, targets

    def fwd_bwd(frames, prompt, targets):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = model(frames, prompt, return_aux=True)
            loss_vos, _ = crit(out["mask_logits"], targets, occ_logits=out.get("occ_logits"),
                               aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                               pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), unc_logits=out.get("unc_logits"),
                               return_metrics=False, **g3.qm_aux_loss_kwargs(out))
            loss = loss_vos + aux_acc.value(device=DEV) / float(max(1, aux_acc.count))
        loss.backward()
        return loss

    # --- grad parity (no optimizer step between the three passes) ---
    if os.environ.get("G8_AB_PARITY", "1") == "0":
        specs_parity: list[tuple[int, int, int]] = []
    else:
        specs_parity = [specs[0]]
    for (B, T, S) in specs_parity:
        res["parity"] = _ab_parity(model, fwd_bwd, patch, unpatch, batch, B, T, S)
    gc.collect()
    return _ab_timing(res, specs, rounds, steps, batch, fwd_bwd, patch, unpatch, zclip, opt, gmoe_layers, model)


def _ab_parity(model, fwd_bwd, patch, unpatch, batch, B, T, S) -> dict[str, Any]:
    import gc

    fr, pr, tg = batch(B, T, S)
    for _ in range(2):  # warm compile / autotune in both modes
        fwd_bwd(fr, pr, tg)
        patch(); fwd_bwd(fr, pr, tg); unpatch()

    def snap():
        torch.cuda.synchronize()
        return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    l0 = float(fwd_bwd(fr, pr, tg)); g0 = snap()
    l1 = float(fwd_bwd(fr, pr, tg)); g1 = snap()
    patch()
    try:
        l2 = float(fwd_bwd(fr, pr, tg)); g2 = snap()
    finally:
        unpatch()
    det = [k for k in g0 if torch.equal(g0[k], g1[k])]
    same = [k for k in det if torch.equal(g0[k], g2[k])]
    bad = [k for k in det if k not in same]
    nondet_maxrel = max((float((g0[k] - g2[k]).abs().max() / (g0[k].abs().max() + 1e-30)) for k in g0 if k not in det), default=0.0)
    base_maxrel = max((float((g0[k] - g1[k]).abs().max() / (g0[k].abs().max() + 1e-30)) for k in g0 if k not in det), default=0.0)
    out = {"shape": f"{B}x{T}x{S}", "params_with_grad": len(g0), "deterministic": len(det),
                     "patched_bit_identical_on_deterministic": len(same), "mismatch": bad[:10],
                     "loss_unpatched": [l0, l1], "loss_patched": l2,
                     "nondet_params_maxrel_patched_vs_base": nondet_maxrel, "nondet_params_maxrel_base_vs_base": base_maxrel}
    print(f"[ab400m] parity {B}x{T}x{S}: {len(same)}/{len(det)} deterministic grads bit-identical "
          f"(of {len(g0)}); loss {l0:.6f} {l1:.6f} | patched {l2:.6f}; nondet maxrel patched {nondet_maxrel:.2e} "
          f"vs base-base {base_maxrel:.2e}", flush=True)
    del g0, g1, g2, fr, pr, tg
    gc.collect()
    return out



def _ab_timing(res, specs, rounds, steps, batch, fwd_bwd, patch, unpatch, zclip, opt, gmoe_layers, model) -> dict[str, Any]:
    import gc

    def step(frames, prompt, targets):
        loss = fwd_bwd(frames, prompt, targets)
        zclip.clip(model.parameters())
        opt.step()
        for gl in gmoe_layers:
            gl.update_route_biases()
        return loss

    for (B, T, S) in specs:
        tag = f"{B}x{T}x{S}"
        torch.cuda.empty_cache()
        fr, pr, tg = batch(B, T, S)
        for mode in (0, 1, 0, 1):  # warmup both
            if mode:
                patch()
            step(fr, pr, tg)
            if mode:
                unpatch()
        times: dict[str, list[float]] = {"base": [], "b1": []}
        peaks: dict[str, float] = {"base": 0.0, "b1": 0.0}
        for r in range(rounds):
            for mode in ((0, 1) if r % 2 == 0 else (1, 0)):
                key = "b1" if mode else "base"
                if mode:
                    patch()
                try:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    for _ in range(steps):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        step(fr, pr, tg)
                        e1.record()
                        torch.cuda.synchronize()
                        times[key].append(e0.elapsed_time(e1))
                    peaks[key] = max(peaks[key], torch.cuda.max_memory_allocated() / 2**30)
                finally:
                    if mode:
                        unpatch()

        def med(v):
            v = sorted(v)
            return v[len(v) // 2]

        row = {"base_ms": round(med(times["base"]), 3), "b1_ms": round(med(times["b1"]), 3),
               "delta_ms": round(med(times["b1"]) - med(times["base"]), 3),
               "base_min_ms": round(min(times["base"]), 3), "b1_min_ms": round(min(times["b1"]), 3),
               "peak_gib": {k: round(v, 3) for k, v in peaks.items()}}
        res[tag] = row
        print(f"[ab400m] {tag}: base {row['base_ms']:.2f} ms -> B-1 {row['b1_ms']:.2f} ms ({row['delta_ms']:+.2f}); "
              f"min {row['base_min_ms']:.2f} -> {row['b1_min_ms']:.2f}; peak {row['peak_gib']}", flush=True)
        del fr, pr, tg
        gc.collect()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gpu", "bench", "spills", "spills_inner", "ab400m"), required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--key", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if a.mode == "spills_inner":
        run_spills_inner()
        return
    res = {"gpu": run_gpu, "bench": run_bench, "spills": run_spills, "ab400m": run_ab400m}[a.mode]()
    if a.out:
        p = Path(a.out)
        blob = json.loads(p.read_text()) if p.exists() else {}
        blob[a.key or ("gn_" + a.mode)] = {"result": res, "gpu": torch.cuda.get_device_name(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        p.write_text(json.dumps(blob, indent=2, default=str))
    print(f"[{a.mode}] ALL PASS")


if __name__ == "__main__":
    main()
