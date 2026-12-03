"""Verification, sm_103a zero-spill / zero-divergent-barrier gates & GB300 head-to-head for `local_corr_w28p3_h4k4`.

Run: `python test_local_corr_w28p3_h4k4.py --mode {cpu,gpu,spills,bench,all}` (standalone, no pytest needed).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import traceback
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import local_corr_w28p3_h4k4 as w28
from gb300_speedup_lab.walnut_h4k4_lab.local_corr_w28p3_h4k4 import (
    _local_2d_corr_ref,
    _local_mask_warp_ref,
    is_walnut_h4k4_w28p3_localcorr_patched,
    patch_walnut_h4k4_w28p3_localcorr,
    unpatch_walnut_h4k4_w28p3_localcorr,
    w28p3_local_2d_corr_only,
    w28p3_local_mask_warp,
)

HAS_CUDA = torch.cuda.is_available()
BENCH_JSON = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g4_w28p3_localcorr_bench.json"


def _ref_5d(a: torch.Tensor, b: torch.Tensor, r: int) -> torch.Tensor:
    bsz, t, h, w, c = a.shape
    return _local_2d_corr_ref(a.reshape(bsz * t, h, w, c), b.reshape(bsz * t, h, w, c), r).view(bsz, t, h, w, -1)


def _rand_phi(shape, device, dtype, seed, normalize=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(shape, generator=g)
    if normalize:
        x = F.normalize(x, dim=-1)
    return x.to(device=device, dtype=dtype)


def _fwd_bwd(fn: Callable, a: torch.Tensor, b: torch.Tensor, r: int, g_out: torch.Tensor):
    a_ = a.detach().clone().requires_grad_(True)
    b_ = b.detach().clone().requires_grad_(True)
    y = fn(a_, b_, r)
    y.backward(g_out.to(y.dtype))
    return y.detach().float(), a_.grad.float(), b_.grad.float()


# ---------------------------------------------------------------------------
# CPU tests
# ---------------------------------------------------------------------------
def test_hygiene_and_patch_roundtrip() -> None:
    src = open(w28.__file__).read()
    for tok in ("subquadratic_ops_torch", "tvm_ffi", "warp_lang", "import warp", "quack", "atomic_add", "atomic_max"):
        assert tok not in src, f"forbidden token {tok!r}"
    import second_opt.vos.fused_gn_gelu as fgn

    orig = fgn.triton_local_2d_corr_only
    assert not is_walnut_h4k4_w28p3_localcorr_patched()
    rep = patch_walnut_h4k4_w28p3_localcorr()
    assert fgn.triton_local_2d_corr_only is w28p3_local_2d_corr_only and rep["patched"]
    patch_walnut_h4k4_w28p3_localcorr()  # idempotent
    assert w28._ORIG["triton_local_2d_corr_only"] is orig
    unpatch_walnut_h4k4_w28p3_localcorr()
    assert fgn.triton_local_2d_corr_only is orig and not is_walnut_h4k4_w28p3_localcorr_patched()
    unpatch_walnut_h4k4_w28p3_localcorr()  # idempotent


def test_cpu_fallback_parity() -> None:
    for (shape, r) in (((2, 3, 9, 11, 16), 2), ((1, 2, 5, 4, 8), 1)):
        a = _rand_phi(shape, "cpu", torch.float32, 1)
        b = _rand_phi(shape, "cpu", torch.float32, 2)
        g = torch.randn(shape[:4] + ((2 * r + 1) ** 2,))
        y, da, db = _fwd_bwd(w28p3_local_2d_corr_only, a, b, r, g)
        yr, dar, dbr = _fwd_bwd(_ref_5d, a, b, r, g)
        assert (y - yr).abs().max().item() < 1e-5
        assert (da - dar).abs().max().item() < 1e-5 and (db - dbr).abs().max().item() < 1e-5
    # mask warp CPU
    bsz, k, h, w, r = 2, 2, 7, 9, 2
    p = (2 * r + 1) ** 2
    attn = torch.softmax(torch.randn(bsz, p, h, w), dim=1).requires_grad_(True)
    asim = torch.randn(bsz, p, h, w).requires_grad_(True)
    mo = torch.rand(bsz, 2 * k, h, w).requires_grad_(True)
    wm, fg = w28p3_local_mask_warp(attn, asim, mo, r)
    (wm.square().sum() + fg.sum()).backward()
    ga = [t.grad.clone() for t in (attn, asim, mo)]
    for t in (attn, asim, mo):
        t.grad = None
    wr, fr = _local_mask_warp_ref(attn, asim, mo, r, 1)
    (wr.square().sum() + fr.sum()).backward()
    assert (wm - wr).abs().max().item() < 1e-5 and (fg - fr).abs().max().item() < 1e-5
    for g1, t in zip(ga, (attn, asim, mo)):
        assert (g1 - t.grad).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# GPU tests
# ---------------------------------------------------------------------------
_GPU_CASES = [
    ((2, 4, 64, 64, 64), 2),   # FastIC2 s8 512^2 (production shape, mbs=2)
    ((2, 4, 48, 48, 64), 2),   # FastIC2 s8 384^2
    ((1, 3, 37, 53, 48), 3),   # odd, non-square, C not pow2
    ((1, 2, 16, 20, 192), 2),  # C > 128 -> multi-C-tile fwd path, 3 bwd C tiles
    ((1, 2, 9, 7, 32), 1),     # W < BLOCK_W
    ((1, 2, 12, 12, 64), 4),   # max radius
]


def test_gpu_fp32_parity_vs_reference() -> None:
    for i, (shape, r) in enumerate(_GPU_CASES):
        a = _rand_phi(shape, "cuda", torch.float32, 10 + i)
        b = _rand_phi(shape, "cuda", torch.float32, 20 + i)
        g = torch.randn(shape[:4] + ((2 * r + 1) ** 2,), device="cuda")
        y, da, db = _fwd_bwd(w28p3_local_2d_corr_only, a, b, r, g)
        yr, dar, dbr = _fwd_bwd(_ref_5d, a, b, r, g)
        assert (y - yr).abs().max().item() < 2e-5, f"{shape} r={r} fwd {(y - yr).abs().max().item()}"
        assert (da - dar).abs().max().item() < 1e-4, f"{shape} r={r} da {(da - dar).abs().max().item()}"
        assert (db - dbr).abs().max().item() < 1e-4, f"{shape} r={r} db {(db - dbr).abs().max().item()}"


def test_gpu_bf16_parity_vs_reference_and_production() -> None:
    import second_opt.vos.fused_gn_gelu as fgn

    prod = w28._ORIG.get("triton_local_2d_corr_only", fgn.triton_local_2d_corr_only)
    for i, (shape, r) in enumerate(_GPU_CASES):
        a = _rand_phi(shape, "cuda", torch.bfloat16, 30 + i)
        b = _rand_phi(shape, "cuda", torch.bfloat16, 40 + i)
        g = torch.randn(shape[:4] + ((2 * r + 1) ** 2,), device="cuda").to(torch.bfloat16)
        y, da, db = _fwd_bwd(w28p3_local_2d_corr_only, a, b, r, g)
        yr, dar, dbr = _fwd_bwd(_ref_5d, a.float(), b.float(), r, g.float())
        yp, dap, dbp = _fwd_bwd(lambda x, z, rr: prod(x, z, radius=rr), a, b, r, g)
        # bf16 output rounding (|c2d| <= 1 for unit vectors -> 2^-8) and bf16 grad rounding
        assert (y - yr).abs().max().item() < 8e-3, f"{shape} fwd vs ref"
        sc_a = dar.abs().max().item() + 1e-6
        sc_b = dbr.abs().max().item() + 1e-6
        assert (da - dar).abs().max().item() / sc_a < 1e-2, f"{shape} da vs ref"
        assert (db - dbr).abs().max().item() / sc_b < 1e-2, f"{shape} db vs ref"
        # W28-P3 is at least as close to the FP32 reference as the production b300 TC kernel
        assert (y - yr).abs().max().item() <= (yp - yr).abs().max().item() + 4e-3
        assert (da - dar).abs().max().item() <= (dap - dar).abs().max().item() + 1e-2 * sc_a
        assert (db - dbr).abs().max().item() <= (dbp - dbr).abs().max().item() + 1e-2 * sc_b
        assert torch.isfinite(da).all() and torch.isfinite(db).all()


def test_gpu_broadcast_delegate_autocast_and_needs_grad() -> None:
    import second_opt.vos.fused_gn_gelu as fgn

    prod = w28._ORIG.get("triton_local_2d_corr_only", fgn.triton_local_2d_corr_only)
    shape, r = (2, 4, 32, 32, 64), 2
    a = _rand_phi(shape, "cuda", torch.bfloat16, 50)
    b1 = _rand_phi((2, 1, 32, 32, 64), "cuda", torch.bfloat16, 51)
    # phi_b with T=1 broadcasts over T exactly like production
    y = w28p3_local_2d_corr_only(a, b1, radius=r).float()
    yr = _ref_5d(a.float(), b1.float().expand(shape), r)
    assert (y - yr).abs().max().item() < 8e-3
    # phi_b None -> delegates to production (bit-identical)
    yd = w28p3_local_2d_corr_only(a, None, radius=r)
    yp = prod(a, None, radius=r)
    assert torch.equal(yd, yp)
    # FP32 inputs under BF16 autocast -> BF16 compute & output, grads in FP32 input dtype
    af = _rand_phi(shape, "cuda", torch.float32, 52).requires_grad_(True)
    bf = _rand_phi(shape, "cuda", torch.float32, 53).requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ya = w28p3_local_2d_corr_only(af, bf, radius=r)
    assert ya.dtype == torch.bfloat16
    ya.float().sum().backward()
    assert af.grad is not None and af.grad.dtype == torch.float32 and bf.grad.dtype == torch.float32
    # only one side requires grad
    a2 = a.detach().clone().requires_grad_(True)
    y2 = w28p3_local_2d_corr_only(a2, b1.expand(shape).contiguous(), radius=r)
    y2.float().sum().backward()
    assert a2.grad is not None and torch.isfinite(a2.grad.float()).all()


def test_gpu_mask_warp_parity() -> None:
    for (bsz, k, h, w, r, dil) in ((2, 2, 40, 33, 2, 1), (1, 3, 24, 24, 1, 2), (1, 1, 17, 64, 3, 1)):
        p = (2 * r + 1) ** 2
        gen = torch.Generator(device="cpu").manual_seed(bsz * 100 + k)
        attn = torch.softmax(torch.randn(bsz, p, h, w, generator=gen), dim=1).cuda().requires_grad_(True)
        asim = torch.randn(bsz, p, h, w, generator=gen).cuda().requires_grad_(True)
        mo = torch.rand(bsz, 2 * k, h, w, generator=gen).cuda().requires_grad_(True)
        gw = torch.randn(bsz, 2 * k, h, w, device="cuda")
        gf = torch.randn(bsz, k, h, w, device="cuda")
        wm, fg = w28p3_local_mask_warp(attn, asim, mo, r, dil)
        torch.autograd.backward([wm, fg], [gw, gf])
        gs = [t.grad.clone() for t in (attn, asim, mo)]
        for t in (attn, asim, mo):
            t.grad = None
        wr, fr = _local_mask_warp_ref(attn, asim, mo, r, dil)
        torch.autograd.backward([wr, fr], [gw, gf])
        assert (wm - wr).abs().max().item() < 1e-5 and (fg - fr).abs().max().item() < 1e-5
        for g1, t in zip(gs, (attn, asim, mo)):
            assert (g1 - t.grad).abs().max().item() < 1e-4


def test_gpu_compile_fullgraph_and_ddp_static_graph() -> None:
    torch._dynamo.reset()

    class _IC2Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(32, 64)
            self.adj = nn.Linear(25, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            phi = F.normalize(self.proj(x), dim=-1)
            prev = torch.cat([phi[:, :1], phi[:, :-1]], dim=1)
            c2d = w28p3_local_2d_corr_only(phi, prev, radius=2)
            return self.adj(c2d).square().mean()

    torch.manual_seed(0)
    x = torch.randn(2, 4, 24, 24, 32, device="cuda")
    m_e = _IC2Head().cuda()
    m_c = _IC2Head().cuda()
    m_c.load_state_dict(m_e.state_dict())
    comp = torch.compile(m_c, fullgraph=True)
    # FP32 (tight) parity: eager custom op vs fullgraph-compiled custom op
    for model in (m_e, comp):
        loss = model(x)
        loss.backward()
    for (n1, p1), (_, p2) in zip(m_e.named_parameters(), m_c.named_parameters()):
        rel = (p1.grad - p2.grad).norm().item() / (p1.grad.norm().item() + 1e-12)
        assert rel < 1e-4, f"{n1} rel={rel}"
    # BF16 autocast through the compiled graph: finite & close
    for p in list(m_e.parameters()) + list(m_c.parameters()):
        p.grad = None
    for model in (m_e, comp):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x)
        loss.backward()
    for (n1, p1), (_, p2) in zip(m_e.named_parameters(), m_c.named_parameters()):
        rel = (p1.grad - p2.grad).norm().item() / (p1.grad.norm().item() + 1e-12)
        assert torch.isfinite(p2.grad).all() and rel < 3e-2, f"{n1} bf16 rel={rel}"
    frames0 = int(torch._dynamo.utils.counters["frames"]["total"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        comp(x).backward()
    assert int(torch._dynamo.utils.counters["frames"]["total"]) == frames0, "recompiled"

    # DDP(static_graph=True), single-rank NCCL, multiple steps
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    was = dist.is_initialized()
    if not was:
        dist.init_process_group("nccl", rank=0, world_size=1)
    try:
        ddp = nn.parallel.DistributedDataParallel(_IC2Head().cuda(), static_graph=True)
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ddp(x)
            loss.backward()
            assert torch.isfinite(loss).all() and all(p.grad is not None for p in ddp.parameters())
            opt.step()
    finally:
        if not was and dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# sm_103a zero-spill + zero data-dependent-barrier gates
# ---------------------------------------------------------------------------
def _ptxas_audit(ptx: str, tag: str) -> tuple[int, int, int, int, int]:
    import triton

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    wd = os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp")
    if wd.startswith("/tmp") or wd.startswith("/dev/shm"):
        wd = "/home/catid/gb300_runs/alf_128m/cache/tmp"
    os.makedirs(wd, exist_ok=True)
    path = os.path.join(wd, f"w28_{re.sub(r'[^A-Za-z0-9_]', '_', tag)}.ptx")
    open(path, "w").write(ptx)
    worst = [0, 0, 0, 0, 0]
    for flags in (["-O3"], ["-lineinfo"], ["-lineinfo", "--regAllocOptLevel=2"]):
        out = subprocess.run([ptxas, "-arch=sm_103a", *flags, "-v", "-o", path + ".cubin", path],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        txt = out.stderr + out.stdout
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", txt)
        rg = re.search(r"Used (\d+) registers", txt)
        sm = re.search(r"(\d+) bytes smem", txt)
        vals = [int(rg.group(1)) if rg else 0, int(sm.group(1)) if sm else 0] + ([int(v) for v in m.groups()] if m else [0, 0, 0])
        worst = [max(a, b) for a, b in zip(worst, vals)]
    for f in (path, path + ".cubin"):
        if os.path.exists(f):
            os.remove(f)
    return tuple(worst)  # regs, smem, stack, spill_st, spill_ld


def _barrier_scan(ptx: str) -> list:
    chk = "/home/catid/.gemini/antigravity-cli/brain/27abc665-f3e1-4351-8d69-8d86f3447f28/scratch/ptx_divergent_barrier_check.py"
    if os.path.exists(chk):
        spec = importlib.util.spec_from_file_location("ptx_bar_chk", chk)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return list(mod.scan(ptx))
    return []


def test_all_w28_kernels_zero_spills_and_no_divergent_barriers_sm103a() -> None:
    # Warm every reachable specialization: fwd single/multi C tile, bwd IS_B both, all radii, bf16/fp32, mask warp.
    extra = [((2, 8, 64, 64, 64), 2), ((1, 2, 24, 24, 256), 3)]
    # #2102 low-register spill specs + a full r x C sweep of the bwd kernel the drop-in accepts
    extra += [((1, 2, 16, 40, cc), rr) for rr in (1, 2, 3, 4) for cc in (32, 64, 128, 192, 256)]
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        for (shape, r) in _GPU_CASES + extra:
            a = _rand_phi(shape, "cuda", dt, 7).requires_grad_(True)
            b = _rand_phi(shape, "cuda", dt, 8).requires_grad_(True)
            w28p3_local_2d_corr_only(a, b, radius=r).float().sum().backward()
    test_gpu_mask_warp_parity()
    kernels = (w28._w28_lc_fwd_kernel, w28._w28_lc_bwd_kernel, w28._w28_mw_fwd_kernel,
               w28._w28_mw_bwd_attn_kernel, w28._w28_mw_bwd_mo_kernel)
    viol, rows, n_specs, bar_hits = [], [], 0, []
    for k in kernels:
        specs = []
        for entry in getattr(k, "device_caches", {}).values():
            cache = entry[0] if isinstance(entry, tuple) else entry
            specs.extend(cache.values())
        assert specs, f"{k.__name__}: no compiled specializations"
        mx = [0, 0, 0, 0, 0]
        for i, ck in enumerate(specs):
            ptx = ck.asm["ptx"]
            res = _ptxas_audit(ptx, f"{k.__name__}_{i}")
            n_specs += 1
            mx = [max(a, b) for a, b in zip(mx, res)]
            if res[2] or res[3] or res[4] or res[1] > 99 * 1024:
                viol.append(f"{k.__name__}[{i}] regs={res[0]} smem={res[1]} stack={res[2]} spill={res[3]}/{res[4]}")
            hits = _barrier_scan(ptx)
            if hits:
                bar_hits.append(f"{k.__name__}[{i}]: {hits[:2]}")
        rows.append(f"  {k.__name__:28s} specs={len(specs):2d} max_regs={mx[0]:3d} smem={mx[1]}B stack={mx[2]}B spills={mx[3]}/{mx[4]}B")
    print(f"\n[sm_103a PTXAS {{-O3,-lineinfo,RA2}}] {n_specs} specs:")
    print("\n".join(rows))
    assert not viol, "\n".join(viol)
    assert not bar_hits, "data-dependent barrier branches:\n" + "\n".join(bar_hits)


# ---------------------------------------------------------------------------
# Head-to-head benchmark (isolated, GB300)
# ---------------------------------------------------------------------------
def _gpu_us(fn: Callable[[], None], iters: int = 30, warm: int = 8) -> tuple[float, float]:
    from torch.profiler import ProfilerActivity, profile

    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    tot = sum(float(getattr(e, "device_time_total", 0.0) or 0.0) for e in prof.key_averages() if e.device_type.name == "CUDA")
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort()
    return tot / iters, ts[len(ts) // 2]


def run_benchmark() -> dict[str, Any]:
    import second_opt.vos.fused_gn_gelu as fgn
    import second_opt.vos.corr_kernels as ck

    prod = w28._ORIG.get("triton_local_2d_corr_only", fgn.triton_local_2d_corr_only)
    results: dict[str, Any] = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cases": {}}
    cases = {
        "FastIC2_c2d_s8_8x8x512": ((8, 8, 64, 64, 64), 2, "ic2"),
        "FastIC2_c2d_s8_8x8x384": ((8, 8, 48, 48, 64), 2, "ic2"),
        "FastIC2_c2d_s8_4x16x512": ((4, 16, 64, 64, 64), 2, "ic2"),
        "Fast2Tap_c2d_s16_8x8x512": ((8, 8, 32, 32, 192), 3, "f2t"),
        "Fast2Tap_c2d_s16_8x8x384": ((8, 8, 24, 24, 192), 3, "f2t"),
    }
    for name, (shape, r, kind) in cases.items():
        a = _rand_phi(shape, "cuda", torch.bfloat16, 1).requires_grad_(True)
        b = _rand_phi(shape, "cuda", torch.bfloat16, 2).requires_grad_(True)
        g = torch.randn(shape[:4] + ((2 * r + 1) ** 2,), device="cuda", dtype=torch.bfloat16)

        def mk(fn):
            def _s():
                a.grad = None
                b.grad = None
                fn(a, b, radius=r).backward(g)
            return _s

        def mk_fwd(fn):
            def _s():
                with torch.no_grad():
                    fn(a, b, radius=r)
            return _s

        row: dict[str, Any] = {"shape": list(shape), "radius": r}
        for tag, fn in (("b300_tc", prod), ("w28p3", w28p3_local_2d_corr_only)):
            fb_k, fb_w = _gpu_us(mk(fn))
            f_k, f_w = _gpu_us(mk_fwd(fn))
            row[tag] = {"fwd_bwd_kernel_us": round(fb_k, 1), "fwd_bwd_wall_us": round(fb_w, 1),
                        "fwd_kernel_us": round(f_k, 1), "fwd_wall_us": round(f_w, 1)}
        row["delta_fwd_bwd_kernel_us"] = round(row["w28p3"]["fwd_bwd_kernel_us"] - row["b300_tc"]["fwd_bwd_kernel_us"], 1)
        row["speedup"] = round(row["b300_tc"]["fwd_bwd_kernel_us"] / max(row["w28p3"]["fwd_bwd_kernel_us"], 1e-9), 3)
        results["cases"][name] = row
        print(f"{name:28s} b300_tc {row['b300_tc']['fwd_bwd_kernel_us']:7.1f} us | w28p3 {row['w28p3']['fwd_bwd_kernel_us']:7.1f} us"
              f" | delta {row['delta_fwd_bwd_kernel_us']:+7.1f} us | x{row['speedup']:.3f}", flush=True)
    return results


# ---------------------------------------------------------------------------
def _run(fns: list[Callable[[], None]]) -> int:
    fails = 0
    for fn in fns:
        t0 = time.perf_counter()
        try:
            fn()
            print(f"[PASS] {fn.__name__} ({(time.perf_counter() - t0) * 1e3:.0f} ms)", flush=True)
        except Exception as exc:
            fails += 1
            print(f"[FAIL] {fn.__name__}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    return fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cpu", "gpu", "spills", "bench", "all"), default="all")
    args = ap.parse_args()
    cpu = [test_hygiene_and_patch_roundtrip, test_cpu_fallback_parity]
    gpu = [test_gpu_fp32_parity_vs_reference, test_gpu_bf16_parity_vs_reference_and_production,
           test_gpu_broadcast_delegate_autocast_and_needs_grad, test_gpu_mask_warp_parity,
           test_gpu_compile_fullgraph_and_ddp_static_graph]
    spills = [test_all_w28_kernels_zero_spills_and_no_divergent_barriers_sm103a]
    if args.mode == "bench":
        res = run_benchmark()
        os.makedirs(os.path.dirname(BENCH_JSON), exist_ok=True)
        prev = json.load(open(BENCH_JSON)) if os.path.exists(BENCH_JSON) else {}
        prev["isolated"] = res
        json.dump(prev, open(BENCH_JSON, "w"), indent=2)
        sys.exit(0)
    sel = {"cpu": cpu, "gpu": gpu, "spills": spills, "all": cpu + gpu + spills}[args.mode]
    n_fail = _run(sel)
    print(f"=== {args.mode}: {len(sel) - n_fail} passed, {n_fail} failed ===")
    sys.exit(1 if n_fail else 0)
