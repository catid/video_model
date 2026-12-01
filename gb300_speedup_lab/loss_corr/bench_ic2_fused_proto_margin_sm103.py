"""GB300 bench + CUPTI profile for the fused IC2 prototype-pool + cosine-margin section (and IC2 / ConvNeXt headroom).

Usage (always under the GPU lock, short runs):
  source gb300_speedup_lab/infra/env.sh
  gb300_speedup_lab/infra/gpu_lock.sh -- "$GB300_PYTHON" gb300_speedup_lab/loss_corr/bench_ic2_fused_proto_margin_sm103.py \
      --mode all --out /home/catid/gb300_runs/ic2_proto/bench.json

Modes:
  section : upstream `sem_s8 -> (phi_bhwc, proto_aff_6)` (verbatim extraction) vs fused op, fwd+bwd.
  module  : whole `DecoderIterCorr2Pass(fast_v2=True)` fwd+bwd, upstream vs `patch_ic2_fused_proto_margin`,
            with per-kernel CUPTI breakdown (top kernels + proto-section share).
  persist : `_convnext_pw_mlp_resid_persist_bwd_kernel` (ConvNeXtBlock2D C=64, M_mid=128 at s=2 256x256)
            achieved time vs HBM/TC roofline -> fusion headroom.
All at 512^2, T=8, mbs in {4, 8} (B = mbs, N = B*T frames), BF16 autocast.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import gb300_speedup_lab.loss_corr.ic2_fused_proto_margin_sm103 as pm  # noqa: E402

DEV = "cuda"
HBM_TBPS = 7.7  # GB300 HBM3e nominal (TB/s)
BF16_TC_TFLOPS = 2250.0  # GB300 dense BF16 (TFLOP/s)


def _cuda_ms(fn, iters: int, warmup: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts), min(ts)


def _kernel_profile(fn, steps: int = 5, top: int = 30) -> dict:
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            fn()
        torch.cuda.synchronize()
    rows = []
    total = 0.0
    n_k = 0
    for ev in prof.key_averages():
        dt = getattr(ev, "device_time_total", None)
        if dt is None:
            dt = getattr(ev, "cuda_time_total", 0.0)
        if dt <= 0 or ev.key.startswith("ProfilerStep"):
            continue
        # keep only real kernels / memcpy / memset (device-side leaves)
        if getattr(ev, "device_type", None) is not None and str(ev.device_type) != "DeviceType.CUDA":
            continue
        rows.append((ev.key, dt / steps / 1e3, ev.count // steps))
    # de-duplicate operator-level rows: CUDA-activity keys are kernels; sum all device leaves
    kern = [r for r in rows if not r[0].startswith(("aten::", "gb300_", "second_opt::", "cuda", "Profiler"))]
    for _, ms, c in kern:
        total += ms
        n_k += c
    kern.sort(key=lambda r: -r[1])
    return {
        "gpu_kernel_ms_per_step": total,
        "kernels_per_step": n_k,
        "top": [{"name": k[:140], "ms": round(ms, 5), "count": c} for k, ms, c in kern[:top]],
    }


def _section_inputs(B: int, T: int, C: int = 64, H: int = 64, W: int = 64):
    from second_opt.vos.models import _extract_s4_fg_bg_masks

    g = torch.Generator(device="cpu").manual_seed(0)
    sem = torch.randn(B * T, C, H, W, generator=g).to(DEV, torch.bfloat16).to(memory_format=torch.channels_last)
    prompt = torch.zeros(B, 1, 512, 512, device=DEV)
    prompt[:, :, 180:330, 150:360] = 1.0
    m_fg, m_bg = _extract_s4_fg_bg_masks(prompt, H, W)
    p1 = torch.rand(B, T, 1, H, W, generator=g).to(DEV)
    u1 = (torch.rand(B, T, 1, H, W, generator=g) * 0.5).to(DEV)
    occ = torch.rand(B, T, 1, 1, 1, generator=g).to(DEV)
    occ[:, 0] = 1.0
    return sem, m_fg, m_bg, p1, u1, occ


def bench_section(mbs: int, iters: int, warmup: int) -> dict:
    B, T = mbs, 8
    sem, mf, mb, p1, u1, occ = _section_inputs(B, T)
    gphi = torch.randn(B, T, 64, 64, 64, device=DEV, dtype=torch.bfloat16)
    gaff = torch.randn(B * T, 6, 64, 64, device=DEV, dtype=torch.bfloat16)
    variant = pm.ic2_upstream_variant()
    res = {"upstream_variant": variant}
    for name, fn in (("upstream", pm.ic2_proto_margin_upstream_reference), ("fused", pm.ic2_fused_proto_margin)):
        s = sem.detach().clone().requires_grad_(True)

        def fwd():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return fn(s, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.bfloat16, variant=variant)

        def fwd_bwd():
            a, b = fwd()
            torch.autograd.backward((a, b), (gphi, gaff))
            s.grad = None

        def fwd_only():
            with torch.no_grad():
                fwd()

        f_med, f_min = _cuda_ms(fwd_only, iters, warmup)
        fb_med, fb_min = _cuda_ms(fwd_bwd, iters, warmup)
        prof = _kernel_profile(fwd_bwd, top=25)
        res[name] = {
            "fwd_ms_median": f_med,
            "fwd_ms_min": f_min,
            "fwd_bwd_ms_median": fb_med,
            "fwd_bwd_ms_min": fb_min,
            **prof,
        }
    res["saved_fwd_bwd_ms_median"] = res["upstream"]["fwd_bwd_ms_median"] - res["fused"]["fwd_bwd_ms_median"]
    res["saved_gpu_kernel_ms"] = res["upstream"]["gpu_kernel_ms_per_step"] - res["fused"]["gpu_kernel_ms_per_step"]
    # parity snapshot at bench shape
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        r = pm.ic2_proto_margin_upstream_reference(
            sem, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.bfloat16, variant=variant
        )
        f = pm.ic2_fused_proto_margin(sem, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.bfloat16, variant=variant)
    res["parity"] = {
        "phi_mismatch_frac": (r[0] != f[0]).float().mean().item(),
        "phi_max_abs": (r[0].float() - f[0].float()).abs().max().item(),
        "aff_mismatch_frac": (r[1] != f[1]).float().mean().item(),
        "aff_max_abs": (r[1].float() - f[1].float()).abs().max().item(),
    }
    # bytes moved by the fused path (ideal): sem read x2 (fwd + bwd), phi write + re-read x2, aff write/read, dphi read, dsem write
    N, P, C = B * T, 64 * 64, 64
    by = N * P * C * 2 * (1 + 1 + 1 + 1 + 1 + 1 + 1) + N * P * 6 * 2 * 3 + N * P * 4 * 4 * 2
    res["fused_ideal_hbm_ms"] = by / (HBM_TBPS * 1e12) * 1e3
    return res


def _ic2_module(seed: int = 0):
    from second_opt.vos.models import DecoderIterCorr2Pass

    torch.manual_seed(seed)
    m = DecoderIterCorr2Pass(d4=128, c_corr=64, radius=2, norm_type="gn", fast_v2=True).to(DEV)
    m = m.to(memory_format=torch.channels_last)
    nn.init.normal_(m.iter_fb_s4[2].weight, std=0.02)
    return m


def bench_module(mbs: int, iters: int, warmup: int) -> dict:
    B, T = mbs, 8
    N = B * T
    m_ref = _ic2_module()
    m_got = copy.deepcopy(m_ref)
    assert pm.patch_ic2_fused_proto_margin(m_got).patched == 1
    g = torch.Generator(device="cpu").manual_seed(1)
    f4 = torch.randn(N, 128, 128, 128, generator=g).to(DEV, torch.bfloat16).to(memory_format=torch.channels_last)
    prompt = torch.zeros(B, 1, 512, 512, device=DEV)
    prompt[:, :, 180:330, 150:360] = 1.0
    occ = torch.randn(N, generator=g).to(DEV)
    gy = torch.randn(N, 128, 128, 128, generator=g).to(DEV, torch.bfloat16).to(memory_format=torch.channels_last)
    res = {"upstream_variant": pm.ic2_upstream_variant()}
    for name, mod in (("upstream", m_ref), ("fused", m_got)):
        f = f4.detach().clone().requires_grad_(True)

        def step():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y, l1, u1 = mod(f, prompt, occ, B=B, T=T)
            torch.autograd.backward((y, l1, u1), (gy, torch.ones_like(l1), torch.ones_like(u1)))
            f.grad = None
            for p in mod.parameters():
                p.grad = None

        def fwd_only():
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mod(f, prompt, occ, B=B, T=T)

        fm, _ = _cuda_ms(fwd_only, iters, warmup)
        sm, smin = _cuda_ms(step, iters, warmup)
        prof = _kernel_profile(step, top=40)
        res[name] = {"fwd_ms_median": fm, "fwd_bwd_ms_median": sm, "fwd_bwd_ms_min": smin, **prof}
    res["saved_fwd_bwd_ms_median"] = res["upstream"]["fwd_bwd_ms_median"] - res["fused"]["fwd_bwd_ms_median"]
    res["saved_gpu_kernel_ms"] = res["upstream"]["gpu_kernel_ms_per_step"] - res["fused"]["gpu_kernel_ms_per_step"]
    return res


def bench_persist(mbs: int, iters: int, warmup: int) -> dict:
    """ConvNeXtBlock2D(64, expand=2) pointwise MLP + resid at s=2 (256x256): persist bwd vs roofline."""
    from second_opt.vos import fused_gn_gelu as fgn

    N = mbs * 8
    C, MID, H, W = 64, 128, 256, 256
    g = torch.Generator(device="cpu").manual_seed(2)
    h = torch.randn(N, C, H, W, generator=g).to(DEV, torch.bfloat16).to(memory_format=torch.channels_last)
    x = torch.randn(N, C, H, W, generator=g).to(DEV, torch.bfloat16).to(memory_format=torch.channels_last)
    w1 = (torch.randn(MID, C, 1, 1, generator=g) * 0.05).to(DEV).requires_grad_(True)
    w2 = (torch.randn(C, MID, 1, 1, generator=g) * 0.05).to(DEV).requires_grad_(True)
    hh = h.clone().requires_grad_(True)
    xx = x.clone().requires_grad_(True)
    dy = torch.randn_like(h)

    def step():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = fgn.fused_convnext_pw_mlp_resid(hh, xx, w1, w2, gelu_approximate="none")
        y.backward(dy)
        hh.grad = xx.grad = w1.grad = w2.grad = None

    def fwd_only():
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fgn.fused_convnext_pw_mlp_resid(hh, xx, w1, w2, gelu_approximate="none")

    fm, _ = _cuda_ms(fwd_only, iters, warmup)
    sm, _ = _cuda_ms(step, iters, warmup)
    prof = _kernel_profile(step, top=12)
    M = N * H * W
    bwd_k = sum(r["ms"] for r in prof["top"] if "persist_bwd" in r["name"])
    red_k = sum(r["ms"] for r in prof["top"] if "reduce_part" in r["name"])
    fwd_k = sum(r["ms"] for r in prof["top"] if "persist_fwd" in r["name"])
    bwd_bytes = M * C * 2 * 3  # read h, dy; write dh
    bwd_flops = M * 2 * C * MID * 5  # z recompute, dW2, dA, dW1, dH
    fwd_bytes = M * C * 2 * 3
    fwd_flops = M * 2 * C * MID * 2
    roof_bwd = max(bwd_bytes / (HBM_TBPS * 1e12), bwd_flops / (BF16_TC_TFLOPS * 1e12)) * 1e3
    roof_fwd = max(fwd_bytes / (HBM_TBPS * 1e12), fwd_flops / (BF16_TC_TFLOPS * 1e12)) * 1e3
    return {
        "shape": [N, C, H, W, MID],
        "fwd_ms_median": fm,
        "fwd_bwd_ms_median": sm,
        "persist_fwd_kernel_ms": fwd_k,
        "persist_bwd_kernel_ms": bwd_k,
        "reduce_part_kernel_ms": red_k,
        "bwd_achieved_TBps": bwd_bytes / max(bwd_k, 1e-9) / 1e9,
        "bwd_achieved_TFLOPs": bwd_flops / max(bwd_k, 1e-9) / 1e9,
        "roofline_bwd_ms": roof_bwd,
        "roofline_fwd_ms": roof_fwd,
        "bwd_headroom_ms": bwd_k + red_k - roof_bwd,
        "fwd_headroom_ms": fwd_k - roof_fwd,
        **prof,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "section", "module", "persist"])
    ap.add_argument("--mbs", default="4,8")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--out", default="/home/catid/gb300_runs/ic2_proto/bench.json")
    args = ap.parse_args()
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark = True
    out = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": {},
    }
    for mbs in [int(v) for v in args.mbs.split(",")]:
        r = {}
        if args.mode in ("all", "section"):
            r["section"] = bench_section(mbs, args.iters, args.warmup)
        if args.mode in ("all", "module"):
            r["module"] = bench_module(mbs, args.iters, args.warmup)
        if args.mode in ("all", "persist"):
            r["persist"] = bench_persist(mbs, args.iters, args.warmup)
        out["results"][f"mbs{mbs}"] = r
        for k, v in r.items():
            if k == "persist":
                print(f"[mbs={mbs}] persist: bwd_kernel={v['persist_bwd_kernel_ms']:.4f} ms (+reduce {v['reduce_part_kernel_ms']:.4f}) "
                      f"roofline={v['roofline_bwd_ms']:.4f} ms headroom={v['bwd_headroom_ms']:.4f} ms "
                      f"({v['bwd_achieved_TBps']:.2f} TB/s, {v['bwd_achieved_TFLOPs']:.1f} TFLOP/s); fwd kernel={v['persist_fwd_kernel_ms']:.4f} "
                      f"roof={v['roofline_fwd_ms']:.4f}", flush=True)
            else:
                print(f"[mbs={mbs}] {k}: upstream fwd+bwd={v['upstream']['fwd_bwd_ms_median']:.4f} ms "
                      f"(gpu {v['upstream']['gpu_kernel_ms_per_step']:.4f} ms, {v['upstream']['kernels_per_step']} kern) | "
                      f"fused={v['fused']['fwd_bwd_ms_median']:.4f} ms (gpu {v['fused']['gpu_kernel_ms_per_step']:.4f} ms, "
                      f"{v['fused']['kernels_per_step']} kern) | saved wall={v['saved_fwd_bwd_ms_median']:.4f} ms "
                      f"gpu={v['saved_gpu_kernel_ms']:.4f} ms", flush=True)
                if "parity" in v:
                    print(f"   parity {v['parity']}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
