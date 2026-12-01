"""GB300 benchmark: upstream `AllPairsAnchorCostVolumeV2` (`ACV Q2`) vs `acv_q2_sm103` (`512^2 T=8` & `640^2 T=4`).

Reports both summed GPU kernel time (`_gpu_kernel_ms`, governing GPU-bound `512^2` step time) and
CUDA-event wall time (`_cuda_ms`, eager + `torch.compile(fullgraph=True)`) across the 2 ACV Q2 sites
(`anchor_cv_in` + `mid_corr_block.anchor_cv_mid`).

Usage (always under `gpu_lock.sh`):
    source gb300_speedup_lab/infra/env.sh
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 gb300_speedup_lab/infra/gpu_lock.sh -- \\
        "$GB300_PYTHON" -m gb300_speedup_lab.loss_corr.bench_acv_q2_sm103 --out /home/catid/gb300_runs/acv_q2_sm103/bench.json
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from typing import Any, Callable

import torch

import second_opt
import second_opt.vos.corr_kernels as ck
from second_opt.vos.models import AllPairsAnchorCostVolumeV2
from gb300_speedup_lab.loss_corr import acv_q2_sm103 as acv

# (label, B, T, H, W, C, sites_per_step)
BENCH_SHAPES: list[tuple[str, int, int, int, int, int, int]] = [
    ("512sq_T8_mbs4", 4, 8, 32, 32, 192, 2),
    ("512sq_T8_mbs8", 8, 8, 32, 32, 192, 2),
    ("640sq_T4_mbs2", 2, 4, 40, 40, 192, 2),
]


def _cuda_ms(fn: Callable[[], Any], iters: int, warm: int) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(3):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) / iters)
    return float(sorted(times)[1])


def _cg_ms(fn: Callable[[], Any], iters: int) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=s):
        fn()
    for _ in range(5):
        cg.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(3):
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(iters):
            cg.replay()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) / iters)
    return float(sorted(times)[1])


def _gpu_kernel_ms(fn: Callable[[], Any], iters: int, warm: int) -> float:
    from torch.profiler import ProfilerActivity, profile

    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    tot_us = sum(float(e.self_device_time_total) for e in prof.key_averages())
    return tot_us / iters / 1000.0


def _build_shape_workload(B: int, T: int, H: int, W: int, C: int) -> dict[str, Any]:
    dev = torch.device("cuda")
    N = H * W
    g = torch.Generator(device=dev).manual_seed(2026 + B * 100 + N)
    q = torch.nn.functional.normalize(torch.randn(B, T, N, C, generator=g, device=dev), dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(B, N, C, generator=g, device=dev), dim=-1).to(torch.bfloat16)
    m0 = torch.rand(B, N, 2, generator=g, device=dev, dtype=torch.float32)
    fg = (m0[..., 1] > 0.5).to(torch.uint8)
    hfg = (fg.sum(-1) > 0).to(torch.uint8)
    hbg = ((1 - fg).sum(-1) > 0).to(torch.uint8)
    coords = torch.randn(N, 2, generator=g, device=dev, dtype=torch.float32)
    zd = torch.tensor([0.35], device=dev, dtype=torch.float32)
    sc = torch.tensor([14.0], device=dev, dtype=torch.float32)

    acv.unpatch_acv_q2_sm103()
    up_f, up_b = ck._acv_q2_fwd_impl, ck._acv_q2_bwd_impl

    o_up = up_f(q, k, m0, fg, hfg, hbg, coords, zd, sc, True, True, True, True)
    o_sm = acv.acv_q2_fwd_sm103(q, k, m0, fg, hfg, hbg, coords, zd, sc, True, True, True, True)
    pw, fw, uraw, ufg, sfg, sbg, pdust, pcyc, lse2, lsefg2, lsecol2, fgi, bgi = o_up
    pw2, fw2, uraw2, ufg2, _sfg2, _sbg2, pdust2, pcyc2, lse22, lsefg22, lsecol22, fgi2, bgi2 = o_sm
    gouts = [torch.randn(t.shape, generator=g, device=dev, dtype=t.dtype) * 1e-2 for t in (pw, fw, uraw, ufg, sfg, sbg, pdust, pcyc)]
    dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc = gouts

    f_up = lambda: up_f(q, k, m0, fg, hfg, hbg, coords, zd, sc, True, True, True, True)
    f_sm = lambda: acv.acv_q2_fwd_sm103(q, k, m0, fg, hfg, hbg, coords, zd, sc, True, True, True, True)
    b_up = lambda: up_b(q, k, m0, fg, hfg, hbg, coords, sc, pw, fw, uraw, ufg, pdust, pcyc, lse2, lsefg2, lsecol2, fgi, bgi,
                        dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, True, True, True)
    b_sm = lambda: acv.acv_q2_bwd_sm103(q, k, m0, fg, hfg, hbg, coords, sc, pw2, fw2, uraw2, ufg2, pdust2, pcyc2, lse22, lsefg22, lsecol22, fgi2, bgi2,
                                        dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, True, True, True)

    base_mod = AllPairsAnchorCostVolumeV2(feat_dim=C, use_dustbin=True, use_dual_softmax_cycle=True).to(dev)
    phi = torch.randn(B, T, H, W, C, generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
    pm = (torch.rand(B, 1, H * 4, W * 4, generator=g, device=dev) > 0.5).to(torch.bfloat16)
    with torch.no_grad():
        dense_c = int(base_mod(phi.detach(), pm, compute_f_warp=True)["dense"].shape[-1])
    dy_d = torch.randn(B, T, H, W, dense_c, generator=g, device=dev, dtype=torch.bfloat16) * 1e-2

    return {
        "f_up": f_up,
        "f_sm": f_sm,
        "b_up": b_up,
        "b_sm": b_sm,
        "base_mod": base_mod,
        "phi": phi,
        "pm": pm,
        "dy_d": dy_d,
    }


def main(out_path: str = "") -> dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=out_path)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--warm", type=int, default=5)
    args = ap.parse_args([] if out_path else None)

    summary: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "second_opt_file": second_opt.__file__,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shapes": {},
    }
    print(f"[bench_acv_q2_sm103] device={summary['device']} second_opt={second_opt.__file__}")

    # Phase 1: Measure all CUDA-event wall times & CUDAGraph stream times BEFORE CUPTI profiler hooks activate.
    workloads: dict[str, tuple[int, dict[str, Any]]] = {}
    for name, B, T, H, W, C, sites in BENCH_SHAPES:
        wl = _build_shape_workload(B, T, H, W, C)
        workloads[name] = (sites, wl)
        f_up, f_sm, b_up, b_sm = wl["f_up"], wl["f_sm"], wl["b_up"], wl["b_sm"]
        res: dict[str, float] = {
            "sites": float(sites),
            "up_fwd_wall_ms": _cuda_ms(f_up, args.iters, args.warm) * sites,
            "sm103_fwd_wall_ms": _cuda_ms(f_sm, args.iters, args.warm) * sites,
            "up_bwd_wall_ms": _cuda_ms(b_up, args.iters, args.warm) * sites,
            "sm103_bwd_wall_ms": _cuda_ms(b_sm, args.iters, args.warm) * sites,
            "up_fwdbwd_cg_ms": (_cg_ms(f_up, args.iters) + _cg_ms(b_up, args.iters)) * sites,
            "sm103_fwdbwd_cg_ms": (_cg_ms(f_sm, args.iters) + _cg_ms(b_sm, args.iters)) * sites,
        }
        res["up_fwdbwd_wall_ms"] = res["up_fwd_wall_ms"] + res["up_bwd_wall_ms"]
        res["sm103_fwdbwd_wall_ms"] = res["sm103_fwd_wall_ms"] + res["sm103_bwd_wall_ms"]
        res["saved_wall_ms"] = res["up_fwdbwd_wall_ms"] - res["sm103_fwdbwd_wall_ms"]
        res["saved_cg_ms"] = res["up_fwdbwd_cg_ms"] - res["sm103_fwdbwd_cg_ms"]
        summary["shapes"][name] = res

    # Phase 2: Measure summed GPU kernel time (op + fullgraph-compiled AllPairsAnchorCostVolumeV2 module).
    for name, _B, _T, _H, _W, _C, sites in BENCH_SHAPES:
        _s, wl = workloads[name]
        f_up, f_sm, b_up, b_sm = wl["f_up"], wl["f_sm"], wl["b_up"], wl["b_sm"]
        res = summary["shapes"][name]
        res["up_fwd_gpu_ms"] = _gpu_kernel_ms(f_up, 8, 3) * sites
        res["sm103_fwd_gpu_ms"] = _gpu_kernel_ms(f_sm, 8, 3) * sites
        res["up_bwd_gpu_ms"] = _gpu_kernel_ms(b_up, 8, 3) * sites
        res["sm103_bwd_gpu_ms"] = _gpu_kernel_ms(b_sm, 8, 3) * sites
        res["up_fwdbwd_gpu_ms"] = res["up_fwd_gpu_ms"] + res["up_bwd_gpu_ms"]
        res["sm103_fwdbwd_gpu_ms"] = res["sm103_fwd_gpu_ms"] + res["sm103_bwd_gpu_ms"]
        res["saved_gpu_ms"] = res["up_fwdbwd_gpu_ms"] - res["sm103_fwdbwd_gpu_ms"]

        phi, pm, dy_d = wl["phi"], wl["pm"], wl["dy_d"]

        acv.unpatch_acv_q2_sm103()
        torch._dynamo.reset()
        c_mod_up = torch.compile(copy.deepcopy(wl["base_mod"]), mode="default", dynamic=False, fullgraph=True)

        def run_compiled_up() -> None:
            c_mod_up.zero_grad(set_to_none=True)
            phi.grad = None
            out = c_mod_up(phi, pm, compute_f_warp=True)
            out["dense"].backward(dy_d)

        res["compiled_mod_up_gpu_ms"] = _gpu_kernel_ms(run_compiled_up, 8, 3) * sites
        del c_mod_up

        acv.patch_acv_q2_sm103()
        try:
            torch._dynamo.reset()
            c_mod_sm = torch.compile(copy.deepcopy(wl["base_mod"]), mode="default", dynamic=False, fullgraph=True)

            def run_compiled_sm() -> None:
                c_mod_sm.zero_grad(set_to_none=True)
                phi.grad = None
                out = c_mod_sm(phi, pm, compute_f_warp=True)
                out["dense"].backward(dy_d)

            res["compiled_mod_sm103_gpu_ms"] = _gpu_kernel_ms(run_compiled_sm, 8, 3) * sites
            del c_mod_sm
        finally:
            acv.unpatch_acv_q2_sm103()
        res["compiled_mod_saved_gpu_ms"] = res["compiled_mod_up_gpu_ms"] - res["compiled_mod_sm103_gpu_ms"]

        summary["shapes"][name] = {k_: round(v, 4) for k_, v in res.items()}
        r = summary["shapes"][name]
        print(
            f"  {name:16s} ({sites} sites): "
            f"op_GPU {r['up_fwdbwd_gpu_ms']:.3f} -> {r['sm103_fwdbwd_gpu_ms']:.3f} ms (saved {r['saved_gpu_ms']:+.3f} ms) | "
            f"compiled_GPU {r['compiled_mod_up_gpu_ms']:.3f} -> {r['compiled_mod_sm103_gpu_ms']:.3f} ms (saved {r['compiled_mod_saved_gpu_ms']:+.3f} ms) | "
            f"cg_wall {r['up_fwdbwd_cg_ms']:.3f} -> {r['sm103_fwdbwd_cg_ms']:.3f} ms (saved {r['saved_cg_ms']:+.3f} ms) | "
            f"eager_wall {r['up_fwdbwd_wall_ms']:.3f} -> {r['sm103_fwdbwd_wall_ms']:.3f} ms (saved {r['saved_wall_ms']:+.3f} ms)"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    main()
