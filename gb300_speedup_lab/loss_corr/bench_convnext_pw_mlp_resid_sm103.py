"""GB300 pilot sweep + bench for `convnext_pw_mlp_resid_sm103.py` vs upstream `_convnext_pw_mlp_resid_persist_*`.

  source gb300_speedup_lab/infra/env.sh
  gb300_speedup_lab/infra/gpu_lock.sh -- "$GB300_PYTHON" gb300_speedup_lab/loss_corr/bench_convnext_pw_mlp_resid_sm103.py \
      --mode sweep --mbs 4 --out /home/catid/gb300_runs/cnx103/sweep.json
Modes:
  sweep : launch-config sweep (BM / warps / stages / CTAs-per-SM) for fwd and bwd at ConvNeXtBlock2D(64, expand=2)
          s=2 shape (N=8*mbs, 64, 256, 256), each checked against the upstream kernels.
  bench : upstream vs sm_103 fwd, bwd and autograd fwd+bwd at mbs=4 and mbs=8 with CUPTI kernel totals.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import gb300_speedup_lab.loss_corr.convnext_pw_mlp_resid_sm103 as cnx  # noqa: E402

DEV = "cuda"
HBM_TBPS = 7.7
BF16_TC_TFLOPS = 2250.0


def _ms(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def _gpu_ms(fn, steps=5):
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            fn()
        torch.cuda.synchronize()
    tot = 0.0
    rows = []
    for ev in prof.key_averages():
        dt = getattr(ev, "device_time_total", 0.0) or 0.0
        if dt <= 0 or ev.key.startswith(("aten::", "Profiler", "cuda")):
            continue
        tot += dt
        rows.append((ev.key[:100], round(dt / steps / 1e3, 4), ev.count // steps))
    rows.sort(key=lambda r: -r[1])
    return tot / steps / 1e3, rows[:10]


def _inputs(mbs: int, C: int = 64, MID: int = 128, H: int = 256, W: int = 256, seed: int = 0):
    N = 8 * mbs
    g = torch.Generator(device="cpu").manual_seed(seed)
    h = torch.randn(N, C, H, W, generator=g).to(DEV, torch.bfloat16).to(memory_format=torch.channels_last)
    x = torch.randn(N, C, H, W, generator=g).to(DEV, torch.bfloat16).to(memory_format=torch.channels_last)
    dy = torch.randn(N, C, H, W, generator=g).to(DEV, torch.bfloat16).to(memory_format=torch.channels_last)
    w1 = (torch.randn(MID, C, 1, 1, generator=g) * (C ** -0.5)).to(DEV)
    w2 = (torch.randn(C, MID, 1, 1, generator=g) * (MID ** -0.5)).to(DEV)
    return h, x, dy, w1, w2


def _upstream_ops():
    from second_opt.vos import fused_gn_gelu as fgn

    return fgn


def _rel(a, b):
    a = a.float()
    b = b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item(), (a - b).abs().max().item()


# Candidates that pass the offline sm_103a gate (0/0 B spills, SMEM <= 99 KiB): (bm, warps, stages, cps, prefetch[, split])
FWD_CANDS = [(64, 8, 1, 2, 1), (64, 8, 1, 4, 1), (64, 8, 1, 6, 1), (64, 4, 1, 4, 1)]
BWD_CANDS = [(64, 4, 1, 2, 1, 1), (64, 4, 1, 3, 1, 1), (64, 8, 1, 3, 1, 1), (64, 4, 1, 2, 0, 1), (64, 8, 1, 2, 1, 1),
             (64, 8, 1, 2, 1, 0)]


def sweep2(mbs: int) -> dict:
    fgn = _upstream_ops()
    h, x, dy, w1, w2 = _inputs(mbs)
    code = 1
    y_ref = fgn._convnext_pw_mlp_resid_fwd_op(h, x, w1, w2, 1, code, True)
    dh_ref, dw1_ref, dw2_ref = fgn._convnext_pw_mlp_resid_bwd_op(dy, h, w1, w2, 1, code, True, True, True, True, False, False)
    t_up_fwd = _ms(lambda: fgn._convnext_pw_mlp_resid_fwd_op(h, x, w1, w2, 1, code, True))
    t_up_bwd = _ms(lambda: fgn._convnext_pw_mlp_resid_bwd_op(dy, h, w1, w2, 1, code, True, True, True, True, False, False))
    res = {"mbs": mbs, "upstream_fwd_ms": t_up_fwd, "upstream_bwd_ms": t_up_bwd, "fwd": [], "bwd": []}
    print(f"[mbs={mbs}] upstream fwd {t_up_fwd:.4f} ms  bwd {t_up_bwd:.4f} ms", flush=True)
    base = dict(cnx.CFG)
    for bm, nw, st, cps, pf in FWD_CANDS:
        cnx.CFG.update(base)
        cnx.CFG.update({"fwd_bm": bm, "fwd_warps": nw, "fwd_stages": st, "fwd_ctas_per_sm": cps, "fwd_prefetch": pf})
        try:
            y = cnx._cnx_fwd_op(h, x, w1, w2, 1, code, True)
            torch.cuda.synchronize()
            e = {"cfg": [bm, nw, st, cps, pf], "ms": _ms(lambda: cnx._cnx_fwd_op(h, x, w1, w2, 1, code, True)),
                 "bitwise": bool(torch.equal(y, y_ref)), "rel": _rel(y, y_ref)}
        except Exception as ex:  # noqa: BLE001
            e = {"cfg": [bm, nw, st, cps, pf], "error": repr(ex)[:300]}
        res["fwd"].append(e)
        print("  fwd", e, flush=True)
    for bm, nw, st, cps, pf, sp in BWD_CANDS:
        cnx.CFG.update(base)
        if not sp:
            res["bwd"].append({"cfg": [bm, nw, st, cps, pf, sp], "error": "unsplit bwd kernel removed (#1514)"})
            continue
        cnx.CFG.update({"bwd_bm": bm, "bwd_warps": nw, "bwd_stages": st, "bwd_ctas_per_sm": cps, "bwd_prefetch": pf})
        try:
            dh, dw1, dw2 = cnx._cnx_bwd_op(dy, h, w1, w2, 1, code, True, True, True, True, False, False)
            torch.cuda.synchronize()
            t = _ms(lambda: cnx._cnx_bwd_op(dy, h, w1, w2, 1, code, True, True, True, True, False, False))
            e = {"cfg": [bm, nw, st, cps, pf, sp], "ms": t, "dh_bitwise": bool(torch.equal(dh, dh_ref)),
                 "dh": _rel(dh, dh_ref), "dw1": _rel(dw1, dw1_ref), "dw2": _rel(dw2, dw2_ref)}
        except Exception as ex:  # noqa: BLE001
            e = {"cfg": [bm, nw, st, cps, pf, sp], "error": repr(ex)[:300]}
        res["bwd"].append(e)
        print("  bwd", e, flush=True)
    cnx.CFG.update(base)
    okf = [e for e in res["fwd"] if "ms" in e and e["rel"][0] < 1e-2]
    okb = [e for e in res["bwd"] if "ms" in e and e["dh"][0] < 1e-2 and e["dw1"][0] < 1e-2 and e["dw2"][0] < 1e-2]
    res["best_fwd"] = min(okf, key=lambda e: e["ms"]) if okf else None
    res["best_bwd"] = min(okb, key=lambda e: e["ms"]) if okb else None
    print("BEST fwd", res["best_fwd"], "\nBEST bwd", res["best_bwd"], flush=True)
    return res


def sweep(mbs: int) -> dict:
    fgn = _upstream_ops()
    h, x, dy, w1, w2 = _inputs(mbs)
    N, C, H, W = h.shape
    MID = int(w1.shape[0])
    code = 1
    # upstream references
    y_ref = fgn._convnext_pw_mlp_resid_fwd_op(h, x, w1, w2, 1, code, True)
    dh_ref, dw1_ref, dw2_ref = fgn._convnext_pw_mlp_resid_bwd_op(dy, h, w1, w2, 1, code, True, True, True, True, False, False)
    t_up_fwd = _ms(lambda: fgn._convnext_pw_mlp_resid_fwd_op(h, x, w1, w2, 1, code, True))
    t_up_bwd = _ms(lambda: fgn._convnext_pw_mlp_resid_bwd_op(dy, h, w1, w2, 1, code, True, True, True, True, False, False))
    res = {"mbs": mbs, "shape": [N, C, H, W, MID], "upstream_fwd_ms": t_up_fwd, "upstream_bwd_ms": t_up_bwd, "fwd": [], "bwd": []}
    print(f"[mbs={mbs}] upstream fwd {t_up_fwd:.4f} ms  bwd {t_up_bwd:.4f} ms", flush=True)
    base = dict(cnx.CFG)
    for bm, nw, st, cps in itertools.product((64, 128), (4, 8), (1, 2, 3), (1, 2)):
        cnx.CFG.update(base)
        cnx.CFG.update({"fwd_bm": bm, "fwd_warps": nw, "fwd_stages": st, "fwd_ctas_per_sm": cps})
        try:
            y = cnx._cnx_fwd_op(h, x, w1, w2, 1, code, True)
            torch.cuda.synchronize()
            rel, mx = _rel(y, y_ref)
            t = _ms(lambda: cnx._cnx_fwd_op(h, x, w1, w2, 1, code, True))
            e = {"bm": bm, "warps": nw, "stages": st, "cps": cps, "ms": t, "rel": rel, "max": mx}
        except Exception as ex:  # noqa: BLE001
            e = {"bm": bm, "warps": nw, "stages": st, "cps": cps, "error": repr(ex)[:300]}
        res["fwd"].append(e)
        print("  fwd", e, flush=True)
    for bm, nw, st, cps in itertools.product((64, 128), (4, 8), (1, 2, 3), (1, 2)):
        cnx.CFG.update(base)
        cnx.CFG.update({"bwd_bm": bm, "bwd_warps": nw, "bwd_stages": st, "bwd_ctas_per_sm": cps})
        try:
            dh, dw1, dw2 = cnx._cnx_bwd_op(dy, h, w1, w2, 1, code, True, True, True, True, False, False)
            torch.cuda.synchronize()
            r_dh = _rel(dh, dh_ref)
            r_w1 = _rel(dw1, dw1_ref)
            r_w2 = _rel(dw2, dw2_ref)
            t = _ms(lambda: cnx._cnx_bwd_op(dy, h, w1, w2, 1, code, True, True, True, True, False, False))
            e = {"bm": bm, "warps": nw, "stages": st, "cps": cps, "ms": t, "dh": r_dh, "dw1": r_w1, "dw2": r_w2}
        except Exception as ex:  # noqa: BLE001
            e = {"bm": bm, "warps": nw, "stages": st, "cps": cps, "error": repr(ex)[:300]}
        res["bwd"].append(e)
        print("  bwd", e, flush=True)
    cnx.CFG.update(base)
    ok_f = [e for e in res["fwd"] if "ms" in e and e["rel"] < 1e-2]
    ok_b = [e for e in res["bwd"] if "ms" in e and e["dh"][0] < 1e-2 and e["dw1"][0] < 1e-2 and e["dw2"][0] < 1e-2]
    res["best_fwd"] = min(ok_f, key=lambda e: e["ms"]) if ok_f else None
    res["best_bwd"] = min(ok_b, key=lambda e: e["ms"]) if ok_b else None
    print("BEST fwd", res["best_fwd"], "\nBEST bwd", res["best_bwd"], flush=True)
    return res


def bench(mbs: int) -> dict:
    fgn = _upstream_ops()
    h, x, dy, w1, w2 = _inputs(mbs)
    N, C, H, W = h.shape
    MID = int(w1.shape[0])
    M = N * H * W
    out = {"shape": [N, C, H, W, MID]}
    up_fn = cnx._unwrap_orig_fused(fgn.fused_convnext_pw_mlp_resid)
    variants = [("upstream", up_fn), ("sm103", cnx.fused_convnext_pw_mlp_resid_sm103)]
    try:  # the Gen 9 lab kernel walnut's `_g9_convnext_s2_forward` uses on its C=64 blocks
        import gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast as g9mod

        g9fn = cnx._unwrap_orig_gen9(g9mod.triton_convnext_pw_mlp_resid)
        variants.append(("gen9", lambda h_, x_, a_, b_, gelu_approximate="none": g9fn(h_, x_, a_, b_)))
    except Exception as ex:  # noqa: BLE001
        print("gen9 kernel unavailable:", repr(ex)[:200])
    for name, fn in variants:
        hh = h.clone().requires_grad_(True)
        xx = x.clone().requires_grad_(True)
        a1 = w1.clone().requires_grad_(True)
        a2 = w2.clone().requires_grad_(True)

        def step():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = fn(hh, xx, a1, a2, gelu_approximate="none")
            y.backward(dy)
            hh.grad = xx.grad = a1.grad = a2.grad = None

        def fwd():
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fn(hh, xx, a1, a2, gelu_approximate="none")

        gpu_step, rows = _gpu_ms(step)
        gpu_fwd, _ = _gpu_ms(fwd)
        out[name] = {"fwd_ms": _ms(fwd), "fwd_bwd_ms": _ms(step), "gpu_fwd_ms": gpu_fwd, "gpu_fwd_bwd_ms": gpu_step, "top": rows}
    roof_bwd = max(M * C * 2 * 3 / (HBM_TBPS * 1e12), M * 2 * C * MID * 5 / (BF16_TC_TFLOPS * 1e12)) * 1e3
    roof_fwd = max(M * C * 2 * 3 / (HBM_TBPS * 1e12), M * 2 * C * MID * 2 / (BF16_TC_TFLOPS * 1e12)) * 1e3
    out["roofline_fwd_ms"] = roof_fwd
    out["roofline_bwd_ms"] = roof_bwd
    out["saved_gpu_fwd_bwd_ms"] = out["upstream"]["gpu_fwd_bwd_ms"] - out["sm103"]["gpu_fwd_bwd_ms"]
    out["saved_gpu_fwd_ms"] = out["upstream"]["gpu_fwd_ms"] - out["sm103"]["gpu_fwd_ms"]
    if "gen9" in out:
        out["saved_vs_gen9_gpu_fwd_bwd_ms"] = out["gen9"]["gpu_fwd_bwd_ms"] - out["sm103"]["gpu_fwd_bwd_ms"]
        print(f"[mbs={mbs}] gen9 gpu fwd {out['gen9']['gpu_fwd_ms']:.4f} fwd+bwd {out['gen9']['gpu_fwd_bwd_ms']:.4f} | "
              f"sm103 saves {out['saved_vs_gen9_gpu_fwd_bwd_ms']:.4f} ms vs gen9", flush=True)
    print(f"[mbs={mbs}] upstream gpu fwd {out['upstream']['gpu_fwd_ms']:.4f} fwd+bwd {out['upstream']['gpu_fwd_bwd_ms']:.4f} | "
          f"sm103 gpu fwd {out['sm103']['gpu_fwd_ms']:.4f} fwd+bwd {out['sm103']['gpu_fwd_bwd_ms']:.4f} | "
          f"saved fwd+bwd {out['saved_gpu_fwd_bwd_ms']:.4f} ms (roof fwd {roof_fwd:.4f} bwd {roof_bwd:.4f})", flush=True)
    for nm in ("upstream", "sm103", "gen9"):
        if nm in out:
            print("   ", nm, out[nm]["top"][:6], flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="bench", choices=["sweep", "sweep2", "bench"])
    ap.add_argument("--mbs", default="4,8")
    ap.add_argument("--out", default="/home/catid/gb300_runs/cnx103/bench.json")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    res = {"device": torch.cuda.get_device_name(0), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "cfg": dict(cnx.CFG), "results": {}}
    for mbs in [int(v) for v in args.mbs.split(",")]:
        fn = {"sweep": sweep, "sweep2": sweep2, "bench": bench}[args.mode]
        res["results"][f"mbs{mbs}"] = fn(mbs)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
