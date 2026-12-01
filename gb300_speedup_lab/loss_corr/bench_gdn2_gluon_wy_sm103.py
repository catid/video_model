"""Walnut CUPTI Priority 5a benchmark & profiler: Blackwell sm_103 Gluon WY core vs Wave-6 & upstream Gluon.

Compares (read-only upstream, bb0530a / b6a1e0c) for FrameChunkGatedDeltaNet2(d=2048, H=16, D=128) fwd+bwd:
  - ``wy``          : Priority 5a fused-prologue Gluon tcgen05 core (zero cached q_f / k_w / v_w / o_mem)
  - ``w6``          : ``cache_fwd_intermediates=False`` (Wave-6 recompute, lab zero-cache baseline)
  - ``gluon_cache`` : upstream Gluon tcgen05 core (caches q_f / k_w / o_mem across fwd->bwd)
at walnut shapes 512^2 (32x32 tokens/frame), R=8 prefix tokens, T in {8, 16}, mbs in {4, 8}.

Usage (GPU, always under gpu_lock.sh):
  $GB300_PYTHON -m gb300_speedup_lab.loss_corr.bench_gdn2_gluon_wy_sm103 --mode bwd_pilot --out /home/catid/gb300_runs/gdn2_wy/bwd_pilot.json
  $GB300_PYTHON -m gb300_speedup_lab.loss_corr.bench_gdn2_gluon_wy_sm103 --mode module_bench --out /home/catid/gb300_runs/gdn2_wy/module_bench.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from collections import defaultdict

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

from second_opt.vos import gdn2 as g
from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2


def _median_ms(fn, n_warm: int = 3, n_iter: int = 10) -> float:
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(n_iter):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return round(float(statistics.median(ts)), 3)


def _run(m, x, dy, kw):
    for p in m.parameters():
        p.grad = None
    x.grad = None
    y = m(x, **kw)
    y.backward(dy)
    return y


def _peak_mib(m, x, dy, kw) -> float:
    for p in m.parameters():
        p.grad = None
    x.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    _run(m, x, dy, kw)
    torch.cuda.synchronize()
    return round((torch.cuda.max_memory_allocated() - base) / 2**20, 1)


def _kernel_table(m, x, dy, kw, n_prof: int = 3, top: int = 14) -> list[dict]:
    _run(m, x, dy, kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n_prof):
            _run(m, x, dy, kw)
        torch.cuda.synchronize()
    agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA:
            name = ev.name if len(ev.name) <= 90 else ev.name[:87] + "..."
            agg[name][0] += ev.device_time_total / 1000.0
            agg[name][1] += 1
    rows = sorted(agg.items(), key=lambda kv: -kv[1][0])
    tot = sum(v[0] for _, v in rows) / n_prof
    out = [
        {
            "kernel": k,
            "ms_per_step": round(v[0] / n_prof, 4),
            "calls": v[1] // n_prof,
            "pct": round(100.0 * (v[0] / n_prof) / max(tot, 1e-9), 1),
        }
        for k, v in rows[:top]
    ]
    out.append({"kernel": "__TOTAL_GPU__", "ms_per_step": round(tot, 4), "calls": 0, "pct": 100.0})
    return out


def run_fwd_pilot(shapes: str) -> dict:
    """Core-only forward: fused-prologue WY vs upstream Gluon (cache on/off) vs upstream W6. GPU ms + peak MiB."""
    from gb300_speedup_lab.loss_corr import gdn2_gluon_wy_sm103 as wy
    from gb300_speedup_lab.tests.test_gdn2_gluon_wy_sm103 import _core_inputs
    from second_opt.vos.gdn2 import _gdn2_core_w6_fwd_impl
    from second_opt.vos.gdn2_gluon_sm103 import _gdn2_gluon_core_fwd_impl

    out: dict = {}
    prev_impl = wy.WY_FWD_IMPL
    try:
        for spec in shapes.split(","):
            B, T = (int(v) for v in spec.split("x"))
            N, H, R = 1024, 16, 8
            nf = H // 2 if T > 1 else H
            q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, _ = _core_inputs(B, T, N, H, R)
            e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
            base = (q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin)

            def _wy(impl):
                def f():
                    wy.WY_FWD_IMPL = impl
                    return wy.gdn2_wy_core_fwd(*base, None, False, R, T, N, nf, True, 1e-6)

                return f

            fns = {
                "wy_reg": _wy("reg"),
                "wy_tma": _wy("tma"),
                "gluon_nocache": lambda: _gdn2_gluon_core_fwd_impl(
                    *base, e1, False, R, T, N, nf, True, 1e-6, cache_for_bwd=False
                ),
                "gluon_cache": lambda: _gdn2_gluon_core_fwd_impl(
                    *base, e1, False, R, T, N, nf, True, 1e-6, cache_for_bwd=True
                ),
                "w6": lambda: _gdn2_core_w6_fwd_impl(*base, e1, False, R, T, N, nf, True, 1e-6),
            }
            row: dict = {}
            with torch.no_grad():
                for name, fn in fns.items():
                    ms = _median_ms(fn, n_warm=3, n_iter=20)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    b0 = torch.cuda.memory_allocated()
                    res = fn()
                    torch.cuda.synchronize()
                    pk = (torch.cuda.max_memory_allocated() - b0) / 2**20
                    held = sum(t.numel() * t.element_size() for t in res if isinstance(t, torch.Tensor)) / 2**20
                    row[name] = {"ms": ms, "peak_mib": round(pk, 1), "returned_mib": round(held, 1)}
                    del res
            tag = f"B{B}_T{T}_N{N}_H{H}_R{R}"
            out[tag] = row
            print(
                tag
                + " | "
                + " | ".join(
                    f"{k_}: {v_['ms']:.3f} ms peak={v_['peak_mib']:.0f} MiB ret={v_['returned_mib']:.0f} MiB"
                    for k_, v_ in row.items()
                ),
                flush=True,
            )
            del q, k, v
            torch.cuda.empty_cache()
    finally:
        wy.WY_FWD_IMPL = prev_impl
    return out


def run_fwd_profile(shapes: str) -> dict:
    """Per-kernel CUDA time of the core forward: fused WY vs upstream Gluon (no cache) vs W6."""
    from gb300_speedup_lab.loss_corr import gdn2_gluon_wy_sm103 as wy
    from gb300_speedup_lab.tests.test_gdn2_gluon_wy_sm103 import _core_inputs
    from second_opt.vos.gdn2 import _gdn2_core_w6_fwd_impl
    from second_opt.vos.gdn2_gluon_sm103 import _gdn2_gluon_core_fwd_impl

    out: dict = {}
    prev_impl = wy.WY_FWD_IMPL
    try:
        for spec in shapes.split(","):
            B, T = (int(v) for v in spec.split("x"))
            N, H, R = 1024, 16, 8
            nf = H // 2 if T > 1 else H
            q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, _ = _core_inputs(B, T, N, H, R)
            e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
            base = (q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin)

            def _wy(impl):
                def f():
                    wy.WY_FWD_IMPL = impl
                    return wy.gdn2_wy_core_fwd(*base, None, False, R, T, N, nf, True, 1e-6)

                return f

            fns = {
                "wy_reg": _wy("reg"),
                "wy_tma": _wy("tma"),
                "gluon_nocache": lambda: _gdn2_gluon_core_fwd_impl(
                    *base, e1, False, R, T, N, nf, True, 1e-6, cache_for_bwd=False
                ),
                "w6": lambda: _gdn2_core_w6_fwd_impl(*base, e1, False, R, T, N, nf, True, 1e-6),
            }
            tag = f"B{B}_T{T}"
            out[tag] = {}
            with torch.no_grad():
                for name, fn in fns.items():
                    for _ in range(3):
                        fn()
                    torch.cuda.synchronize()
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        for _ in range(5):
                            fn()
                        torch.cuda.synchronize()
                    agg: dict[str, float] = defaultdict(float)
                    for ev in prof.events():
                        if ev.device_type == torch.autograd.DeviceType.CUDA:
                            agg[ev.name[:70]] += ev.device_time_total / 1000.0 / 5
                    rows = sorted(agg.items(), key=lambda kv: -kv[1])
                    out[tag][name] = rows
                    print(f"{tag} {name}: total {sum(v_ for _, v_ in rows):.4f} ms", flush=True)
                    for k_, v_ in rows[:8]:
                        print(f"    {v_:.4f} ms  {k_}", flush=True)
            del q, k, v
            torch.cuda.empty_cache()
    finally:
        wy.WY_FWD_IMPL = prev_impl
    return out


def _measure_autograd_variants(fns: dict, clear_grads, run_bwd, n_warm: int = 3, n_iter: int = 12) -> dict:
    row: dict = {}
    for name, fn in fns.items():
        for _ in range(n_warm):
            clear_grads()
            y = fn()
            run_bwd(y)
        torch.cuda.synchronize()
        tot, bwd, wall = [], [], []
        for _ in range(n_iter):
            e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            clear_grads()
            t0 = time.perf_counter()
            e0.record()
            y = fn()
            e1.record()
            run_bwd(y)
            e2.record()
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - t0) * 1e3)
            tot.append(e0.elapsed_time(e2))
            bwd.append(e1.elapsed_time(e2))
            del y
        med = lambda xs: round(float(statistics.median(xs)), 3)  # noqa: E731
        clear_grads()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        b0 = torch.cuda.memory_allocated()
        y = fn()
        torch.cuda.synchronize()
        post_fwd = (torch.cuda.memory_allocated() - b0) / 2**20
        if isinstance(y, torch.Tensor):
            y_mib = y.numel() * y.element_size() / 2**20
        elif isinstance(y, (tuple, list)):
            y_mib = sum(t.numel() * t.element_size() for t in y if isinstance(t, torch.Tensor)) / 2**20
        else:
            y_mib = 0.0
        saved = max(0.0, post_fwd - y_mib)
        run_bwd(y)
        torch.cuda.synchronize()
        pk = (torch.cuda.max_memory_allocated() - b0) / 2**20
        del y
        row[name] = {
            "fwd_bwd_ms": med(tot),
            "bwd_ms": med(bwd),
            "wall_ms": med(wall),
            "saved_mib": round(saved, 1),
            "live_after_fwd_mib": round(post_fwd, 1),
            "peak_mib": round(pk, 1),
        }
    return row


def _assert_clean_backend_labels(wy_mod, q_probe: torch.Tensor, T: int, N: int) -> None:
    from second_opt.vos import gdn2_gluon_sm103 as ggm

    resolved_ggm = g._get_gdn2_gluon_sm103()
    assert resolved_ggm is ggm and not isinstance(g._GDN2_GLUON_SM103_MOD, wy_mod._WyGluonModuleShim), (
        "Global _GDN2_GLUON_SM103_MOD shim active during head-to-head bench; gluon_cache/w6 labels would be polluted"
    )
    assert wy_mod.is_gdn2_wy_available(q_probe.device) and wy_mod.can_use_gdn2_wy(q_probe, N, T=T)
    assert ggm.is_gdn2_gluon_sm103_available(q_probe.device) and ggm._can_use_gluon_gdn2_core(q_probe, N, 128)


def run_bwd_pilot(shapes: str) -> dict:
    """Core-level autograd fwd+bwd: fused-prologue WY (`gdn2_wy_core`) vs upstream Gluon (cache) vs upstream W6."""
    from gb300_speedup_lab.loss_corr import gdn2_gluon_wy_sm103 as wy
    from gb300_speedup_lab.tests.test_gdn2_gluon_wy_sm103 import _core_inputs
    from second_opt.vos.gdn2 import _GDN2CoreWave6Fn
    from second_opt.vos.gdn2_gluon_sm103 import gdn2_gluon_core

    out: dict = {}
    for spec in shapes.split(","):
        B, T = (int(v) for v in spec.split("x"))
        N, H, R = 1024, 16, 8
        raw = _core_inputs(B, T, N, H, R)
        _assert_clean_backend_labels(wy, raw[0], T, N)
        grad_idx = (0, 1, 2, 3, 4, 5, 6, 7, 8)
        leaves = [
            t.detach().clone().requires_grad_(i in grad_idx) if isinstance(t, torch.Tensor) else t
            for i, t in enumerate(raw[:11])
        ]
        e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
        g0 = torch.Generator(device="cpu").manual_seed(0)
        dy = torch.randn(B, R + T * N, H, 128, generator=g0).to("cuda", torch.bfloat16)
        nf = H // 2 if T > 1 else H
        kw = dict(R=R, T=T, N=N, n_fwd_heads=nf, use_rope=True, rms_norm_eps=1e-6)
        fns = {
            "wy": lambda: wy.gdn2_wy_core(*leaves, None, **kw)[0],
            "gluon_cache": lambda: gdn2_gluon_core(*leaves, None, cache_fwd_intermediates=True, **kw)[0],
            "w6": lambda: _GDN2CoreWave6Fn.apply(*leaves, e1, False, R, T, N, nf, True, 1e-6, False)[0],
        }

        def _clear():
            for t in leaves:
                if isinstance(t, torch.Tensor):
                    t.grad = None

        row = _measure_autograd_variants(fns, _clear, lambda y: y.backward(dy), n_warm=3, n_iter=15)
        tag = f"B{B}_T{T}_N{N}_H{H}_R{R}"
        out[tag] = row
        print(
            tag
            + " | "
            + " | ".join(
                f"{k_}: fb={v_['fwd_bwd_ms']:.3f} bwd={v_['bwd_ms']:.3f} wall={v_['wall_ms']:.3f} ms "
                f"saved={v_['saved_mib']:.0f} peak={v_['peak_mib']:.0f} MiB"
                for k_, v_ in row.items()
            ),
            flush=True,
        )
        del leaves, raw, dy
        torch.cuda.empty_cache()
    return out


class _GDN2ResidualStack(nn.Module):
    def __init__(self, blocks: list[FrameChunkGatedDeltaNet2]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, **kw) -> torch.Tensor:
        for blk in self.blocks:
            x = x + blk(x, **kw)
        return x


def run_module_bench(shapes: str) -> dict:
    """End-to-end FrameChunkGatedDeltaNet2 (1-block & 6-block trunk stack): WY vs W6 vs upstream Gluon cached."""
    from gb300_speedup_lab.loss_corr import gdn2_gluon_wy_sm103 as wy

    out: dict = {"single_block": {}, "six_block_stack": {}}
    Hs = Ws = 32
    R = 8
    torch.manual_seed(0)
    base_blk = FrameChunkGatedDeltaNet2(d_model=2048, n_heads=16, head_dim=128).to("cuda", torch.bfloat16)
    with torch.no_grad():
        base_blk.gate_up.weight.normal_(0.0, 0.05)

    m_w6 = copy.deepcopy(base_blk)
    m_w6.cache_fwd_intermediates = False
    m_gl = copy.deepcopy(base_blk)
    m_wy = copy.deepcopy(base_blk)
    rep1 = wy.patch_gdn2_gluon_wy(m_wy)
    assert rep1.patched_modules == 1

    for spec in shapes.split(","):
        B, T = (int(v) for v in spec.split("x"))
        L = R + T * Hs * Ws
        x = torch.randn(B, L, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(B, L, 2048, device="cuda", dtype=torch.bfloat16)
        _assert_clean_backend_labels(wy, x.detach().view(B, L, 16, 128), T, Hs * Ws)
        assert m_wy._gdn2_wy_patched is True and m_w6.cache_fwd_intermediates is False and m_gl.cache_fwd_intermediates is True
        kw = dict(grid_thw=(T, Hs, Ws), n_prefix_tokens=R)
        mods = {"wy": m_wy, "w6": m_w6, "gluon_cache": m_gl}

        def _clear_1():
            x.grad = None
            for mv in mods.values():
                for p in mv.parameters():
                    p.grad = None

        row = _measure_autograd_variants(
            {k_: (lambda mv=mv: mv(x, **kw)) for k_, mv in mods.items()},
            _clear_1,
            lambda y: y.backward(dy),
            n_warm=3,
            n_iter=12,
        )
        tag = f"B{B}_T{T}_{Hs}x{Ws}_R{R}"
        out["single_block"][tag] = row
        print(
            f"[1-block] {tag} | "
            + " | ".join(
                f"{k_}: fb={v_['fwd_bwd_ms']:.3f} bwd={v_['bwd_ms']:.3f} "
                f"saved={v_['saved_mib']:.0f} peak={v_['peak_mib']:.0f} MiB"
                for k_, v_ in row.items()
            ),
            flush=True,
        )
        del x, dy
        torch.cuda.empty_cache()

    del m_w6, m_gl, m_wy
    s_w6 = _GDN2ResidualStack([copy.deepcopy(base_blk) for _ in range(6)])
    for blk in s_w6.blocks:
        blk.cache_fwd_intermediates = False
    s_gl = _GDN2ResidualStack([copy.deepcopy(base_blk) for _ in range(6)])
    s_wy = _GDN2ResidualStack([copy.deepcopy(base_blk) for _ in range(6)])
    rep6 = wy.patch_gdn2_gluon_wy(s_wy)
    assert rep6.patched_modules == 6
    del base_blk

    stack_specs = [s for s in shapes.split(",") if s in ("4x16", "8x16")] or [shapes.split(",")[-1]]
    for spec in stack_specs:
        B, T = (int(v) for v in spec.split("x"))
        L = R + T * Hs * Ws
        x = torch.randn(B, L, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(B, L, 2048, device="cuda", dtype=torch.bfloat16)
        _assert_clean_backend_labels(wy, x.detach().view(B, L, 16, 128), T, Hs * Ws)
        assert all(blk._gdn2_wy_patched for blk in s_wy.blocks)
        assert all(blk.cache_fwd_intermediates is False for blk in s_w6.blocks)
        assert all(blk.cache_fwd_intermediates is True for blk in s_gl.blocks)
        kw = dict(grid_thw=(T, Hs, Ws), n_prefix_tokens=R)
        stacks = {"wy": s_wy, "w6": s_w6, "gluon_cache": s_gl}

        def _clear_6():
            x.grad = None
            for sv in stacks.values():
                for p in sv.parameters():
                    p.grad = None

        row = _measure_autograd_variants(
            {k_: (lambda sv=sv: sv(x, **kw)) for k_, sv in stacks.items()},
            _clear_6,
            lambda y: y.backward(dy),
            n_warm=2,
            n_iter=8,
        )
        tag = f"6blk_B{B}_T{T}_{Hs}x{Ws}_R{R}"
        out["six_block_stack"][tag] = row
        print(
            f"[6-block] {tag} | "
            + " | ".join(
                f"{k_}: fb={v_['fwd_bwd_ms']:.3f} bwd={v_['bwd_ms']:.3f} "
                f"saved={v_['saved_mib']:.0f} peak={v_['peak_mib']:.0f} MiB"
                for k_, v_ in row.items()
            ),
            flush=True,
        )
        del x, dy
        torch.cuda.empty_cache()

    del s_w6, s_gl, s_wy
    torch.cuda.empty_cache()
    return out


def run_bwd_profile(shapes: str) -> dict:
    """Per-kernel CUDA time of autograd fwd+bwd: WY vs upstream Gluon (cache) vs W6."""
    from gb300_speedup_lab.loss_corr import gdn2_gluon_wy_sm103 as wy
    from gb300_speedup_lab.tests.test_gdn2_gluon_wy_sm103 import _core_inputs
    from second_opt.vos.gdn2 import _GDN2CoreWave6Fn
    from second_opt.vos.gdn2_gluon_sm103 import gdn2_gluon_core

    out: dict = {}
    for spec in shapes.split(","):
        B, T = (int(v) for v in spec.split("x"))
        N, H, R = 1024, 16, 8
        raw = _core_inputs(B, T, N, H, R)
        _assert_clean_backend_labels(wy, raw[0], T, N)
        leaves = [t.detach().clone().requires_grad_(i < 9) for i, t in enumerate(raw[:11])]
        e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
        dy = torch.randn(B, R + T * N, H, 128, device="cuda").to(torch.bfloat16)
        nf = H // 2 if T > 1 else H
        kw = dict(R=R, T=T, N=N, n_fwd_heads=nf, use_rope=True, rms_norm_eps=1e-6)
        fns = {
            "wy": lambda: wy.gdn2_wy_core(*leaves, None, **kw),
            "gluon_cache": lambda: gdn2_gluon_core(*leaves, None, cache_fwd_intermediates=True, **kw),
            "w6": lambda: _GDN2CoreWave6Fn.apply(*leaves, e1, False, R, T, N, nf, True, 1e-6, False),
        }
        tag = f"B{B}_T{T}"
        out[tag] = {}
        for name, fn in fns.items():

            def step():
                for t in leaves:
                    t.grad = None
                y, _ = fn()
                y.backward(dy)

            for _ in range(3):
                step()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(5):
                    step()
                torch.cuda.synchronize()
            agg: dict[str, float] = defaultdict(float)
            for ev in prof.events():
                if ev.device_type == torch.autograd.DeviceType.CUDA:
                    agg[ev.name[:70]] += ev.device_time_total / 1000.0 / 5
            rows = sorted(agg.items(), key=lambda kv: -kv[1])
            out[tag][name] = rows
            print(f"{tag} {name}: total {sum(v_ for _, v_ in rows):.4f} ms", flush=True)
            for k_, v_ in rows[:12]:
                print(f"    {v_:.4f} ms  {k_}", flush=True)
        del leaves, raw, dy
        torch.cuda.empty_cache()
    return out


def main() -> None:
    from gb300_speedup_lab.loss_corr import gdn2_gluon_wy_sm103 as wy

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["scout", "fwd_pilot", "fwd_profile", "bwd_pilot", "bwd_profile", "module_bench"],
        default="scout",
    )
    ap.add_argument("--out", default="/home/catid/gb300_runs/gdn2_wy/scout.json")
    ap.add_argument("--shapes", default="4x8,8x8,4x16,8x16", help="comma list of BxT (512^2 = 32x32, R=8)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.mode in ("fwd_profile", "bwd_profile"):
        res = (run_fwd_profile if args.mode == "fwd_profile" else run_bwd_profile)(args.shapes)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        return
    if args.mode in ("fwd_pilot", "bwd_pilot", "module_bench"):
        fn_map = {"fwd_pilot": run_fwd_pilot, "bwd_pilot": run_bwd_pilot, "module_bench": run_module_bench}
        res = fn_map[args.mode](args.shapes)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"saved {args.out}", flush=True)
        return

    res = {"gluon_available": g._get_gdn2_gluon_sm103() is not None, "shapes": {}}
    print(f"gluon_available={res['gluon_available']}", flush=True)
    for spec in args.shapes.split(","):
        B, T = (int(v) for v in spec.split("x"))
        Hs = Ws = 32
        R = 8
        tag = f"B{B}_T{T}_{Hs}x{Ws}_R{R}"
        torch.manual_seed(0)
        base = FrameChunkGatedDeltaNet2(d_model=2048, n_heads=16, head_dim=128).to("cuda", torch.bfloat16)
        with torch.no_grad():
            base.gate_up.weight.normal_(0.0, 0.05)
        L = R + T * Hs * Ws
        x = torch.randn(B, L, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(B, L, 2048, device="cuda", dtype=torch.bfloat16)
        _assert_clean_backend_labels(wy, x.detach().view(B, L, 16, 128), T, Hs * Ws)
        kw = dict(grid_thw=(T, Hs, Ws), n_prefix_tokens=R)
        variants = {}
        m_wy = copy.deepcopy(base)
        wy.patch_gdn2_gluon_wy(m_wy)
        variants["wy"] = m_wy
        m = copy.deepcopy(base)
        m.cache_fwd_intermediates = False
        variants["w6"] = m
        variants["gluon"] = copy.deepcopy(base)
        r: dict = {}
        for name, mv in variants.items():
            r[name] = {
                "ms": _median_ms(lambda mv=mv: _run(mv, x, dy, kw)),
                "peak_mib": _peak_mib(mv, x, dy, kw),
                "kernels": _kernel_table(mv, x, dy, kw),
            }
            print(f"{tag} {name:6s} ms={r[name]['ms']:.3f} peak={r[name]['peak_mib']:.0f} MiB", flush=True)
            for row in r[name]["kernels"]:
                print(f"    {row['ms_per_step']:8.4f} ms {row['pct']:5.1f}% x{row['calls']:<3d} {row['kernel']}", flush=True)
        res["shapes"][tag] = r
        del variants, base, x, dy
        torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
