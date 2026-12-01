"""GB300 benchmark: upstream `fused_dw3x3_gn` vs recompute-fused `stem_dw3x3_gn` (walnut 512^2 T=8 shapes).

Usage (always under the GPU lock):
    source gb300_speedup_lab/infra/env.sh
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 gb300_speedup_lab/infra/gpu_lock.sh -- \
        "$GB300_PYTHON" -m gb300_speedup_lab.loss_corr.bench_stem_tma_dw3x3_gn_sm103 --out /home/catid/gb300_runs/stem_dw3x3/bench.json
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from typing import Any, Callable

import torch

# (name, C, H, W, count per walnut model at 512^2)
WALNUT_SHAPES: list[tuple[str, int, int, int, int]] = [
    ("stem.s2_blk+fuse_s2.1 C64@256", 64, 256, 256, 2),
    ("stem.s4_blk+fuse_s4.1+iter_fb_s4.1 C128@128", 128, 128, 128, 3),
    ("corr_enc.1 C192@64", 192, 64, 64, 1),
    ("up16_8.1 C256@64", 256, 64, 64, 1),
    ("tap_fuse.1 C256@32", 256, 32, 32, 1),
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
    return float(sorted(times)[1])  # median of 3 repeats


def _gpu_kernel_ms(fn: Callable[[], Any], iters: int, warm: int) -> float:
    """Summed CUDA kernel/memcpy/memset time per call (torch.profiler). Unlike wall time this is not inflated by
    host launch overhead, which dominates small shapes in an isolated microbench but is hidden in GPU-bound
    512^2 training (<2% idle, b300_power_utilization_profile.md)."""
    from torch.profiler import ProfilerActivity, profile

    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    tot_us = 0.0
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            tot_us += e.time_range.elapsed_us()
    return tot_us / iters / 1000.0


def bench_op(N: int, C: int, H: int, W: int, iters: int, warm: int) -> dict[str, float]:
    import second_opt.vos.fused_gn_gelu as up

    from gb300_speedup_lab.loss_corr.stem_tma_dw3x3_gn_sm103 import stem_dw3x3_gn

    x = torch.randn(N, C, H, W, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    dw = (torch.randn(C, 1, 3, 3, device="cuda") * 0.2).requires_grad_(True)
    gw = (1 + 0.1 * torch.randn(C, device="cuda")).requires_grad_(True)
    gb = (0.1 * torch.randn(C, device="cuda")).requires_grad_(True)
    dy = torch.randn(N, C, H, W, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    out: dict[str, float] = {}
    for tag, fn in (("upstream", up.fused_dw3x3_gn), ("exact", stem_dw3x3_gn)):
        def f() -> None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                fn(x, dw, gw, gb, num_groups=32)

        def fb() -> None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = fn(x, dw, gw, gb, num_groups=32)
            y.backward(dy)

        out[f"{tag}_fwd_ms"] = _cuda_ms(f, iters, warm)
        out[f"{tag}_fwdbwd_ms"] = _cuda_ms(fb, iters, warm)
        torch.cuda.reset_peak_memory_stats()
        m0 = torch.cuda.memory_allocated()
        fb()
        torch.cuda.synchronize()
        out[f"{tag}_peak_mib"] = (torch.cuda.max_memory_allocated() - m0) / 2**20
    return out


def bench_block(N: int, C: int, H: int, W: int, iters: int, warm: int, *, compiled: bool = False) -> dict[str, float]:
    """Full `ConvNeXtBlock2D` fwd+bwd: upstream native vs `patch_stem_dw3x3_gn` (+ Gen 9 shim for C=64)."""
    from second_opt.vos.models import ConvNeXtBlock2D

    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import patch_gen9_decoder_2tap_ic2_fast
    from gb300_speedup_lab.loss_corr.stem_tma_dw3x3_gn_sm103 import patch_stem_dw3x3_gn

    base = ConvNeXtBlock2D(C, expand=2).cuda().to(memory_format=torch.channels_last)
    for m in base.modules():
        if isinstance(m, torch.nn.Conv2d) and m.weight.ndim == 4:
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    variants: dict[str, torch.nn.Module] = {"upstream": copy.deepcopy(base)}
    for mode in ("auto", "d3", "cudnn", "exact"):
        v = copy.deepcopy(base)
        patch_stem_dw3x3_gn(v, mode=mode)
        variants[mode] = v
    v_nopw = copy.deepcopy(base)
    patch_stem_dw3x3_gn(v_nopw, mode="cudnn", fast_pw_wide=False)
    variants["cudnn_nopw"] = v_nopw
    if C == 64:
        g9 = copy.deepcopy(base)
        patch_gen9_decoder_2tap_ic2_fast(g9, patch_fpn_bilinear=False, patch_devos=False, patch_ic2=False, patch_sobel_up2x=False)
        variants["g9_shim"] = g9
    if compiled:
        from second_opt.vos.regional_compile import configure_dynamo_for_regional_compile

        configure_dynamo_for_regional_compile()
        for m in variants.values():
            m.compile(mode="default", dynamic=False, fullgraph=True)
    x = torch.randn(N, C, H, W, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    dy = torch.randn(N, C, H, W, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    out: dict[str, float] = {}
    for tag, m in variants.items():
        def fb(m: torch.nn.Module = m) -> None:
            m.zero_grad(set_to_none=True)
            x.grad = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = m(x)
            y.backward(dy)

        out[f"block_{tag}_fwdbwd_ms"] = _cuda_ms(fb, iters, warm)
        out[f"block_{tag}_gpu_ms"] = _gpu_kernel_ms(fb, iters, warm)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--mbs", type=str, default="4,8")
    ap.add_argument("--no-block", action="store_true")
    ap.add_argument("--no-op", action="store_true")
    ap.add_argument("--compiled", action="store_true")
    args = ap.parse_args()
    res: dict[str, Any] = {"device": torch.cuda.get_device_name(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "compiled": bool(args.compiled)}
    for mbs in [int(v) for v in args.mbs.split(",")]:
        N = mbs * 8
        tot: dict[str, float] = {}
        tot_wide: dict[str, float] = {}
        for name, C, H, W, cnt in WALNUT_SHAPES:
            r: dict[str, Any] = {} if args.no_op else bench_op(N, C, H, W, args.iters, args.warm)
            if not args.no_block:
                r.update(bench_block(N, C, H, W, args.iters, args.warm, compiled=bool(args.compiled)))
            r["count"] = cnt
            res[f"mbs{mbs}/{name}"] = r
            for k, v in r.items():
                if k.endswith("_ms"):
                    tot[k] = tot.get(k, 0.0) + v * cnt
                    if C > 64:
                        tot_wide[k] = tot_wide.get(k, 0.0) + v * cnt
            op_str = (
                "" if args.no_op else
                f" op upstream/exact fwd {r['upstream_fwd_ms']:.3f}/{r['exact_fwd_ms']:.3f} ms | "
                f"fwd+bwd {r['upstream_fwdbwd_ms']:.3f}/{r['exact_fwdbwd_ms']:.3f} ms | "
                f"peak {r['upstream_peak_mib']:.0f}/{r['exact_peak_mib']:.0f} MiB"
            )
            print(
                f"mbs={mbs} {name:44s}{op_str}"
                + ("" if args.no_block else " | block wall " + " ".join(f"{k[6:-10]}={v:.3f}" for k, v in r.items() if k.startswith("block_") and k.endswith("_fwdbwd_ms"))
                   + " | block GPU " + " ".join(f"{k[6:-7]}={v:.3f}" for k, v in r.items() if k.startswith("block_") and k.endswith("_gpu_ms"))),
                flush=True,
            )
            torch.cuda.empty_cache()
        res[f"mbs{mbs}/TOTAL_weighted"] = tot
        res[f"mbs{mbs}/TOTAL_wide_Cgt64"] = tot_wide
        if not args.no_block:
            pw_wide_delta = tot_wide.get("block_cudnn_nopw_gpu_ms", 0.0) - tot_wide.get("block_auto_gpu_ms", 0.0)
            print(
                f"mbs={mbs} TOTAL blocks (x count): upstream {tot['block_upstream_fwdbwd_ms']:.3f} | "
                f"auto {tot['block_auto_fwdbwd_ms']:.3f} (saved {tot['block_upstream_fwdbwd_ms'] - tot['block_auto_fwdbwd_ms']:.3f} ms/step) | "
                f"cudnn_nopw {tot['block_cudnn_nopw_fwdbwd_ms']:.3f} | cudnn {tot['block_cudnn_fwdbwd_ms']:.3f} | exact {tot['block_exact_fwdbwd_ms']:.3f}",
                flush=True,
            )
            print(
                f"mbs={mbs} TOTAL blocks GPU-kernel ms (x count): upstream {tot['block_upstream_gpu_ms']:.3f} | "
                f"auto {tot['block_auto_gpu_ms']:.3f} (saved {tot['block_upstream_gpu_ms'] - tot['block_auto_gpu_ms']:.3f} ms/step; "
                f"pw_wide C>64 delta {pw_wide_delta:.3f} ms/step) | "
                f"d3 {tot['block_d3_gpu_ms']:.3f} | cudnn_nopw {tot['block_cudnn_nopw_gpu_ms']:.3f} | exact {tot['block_exact_gpu_ms']:.3f}",
                flush=True,
            )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
