"""Task G7 Part B-2: full Phase 6/7 stack `T=16` audit + profiler for Walnut `H4-K4` (`4H:4A`, 400M active).

Cumulative ablation ladder (one `(pattern, config)` per process, compiled, TF32 = `train_vos.py`, 12-step median):
  B0      09c78bd/06c0111 Hyena FFT + 129f9da G1 ALL + 4d453a2 G4 exact + 39a1c59 VOSLossQ4Gen20D (canonical chain)
  G5B     + d4b1b13 G5-B bit-identical elementwise / memcpy fusions
  PATHA   + G7 B-1 Path-A unlock (`g7_path_a_unlock.patch_walnut_h4k4_path_a_unlock`, when present)
  QM      + G3 Query/Mask K=2 (fullgraph CUDA-graph `qm_refiner` region, coarse + iter-1 aux loss)
  FULL    + G5-A SLIM7 tail-only ALF-Win4-Sink (`l_start=7`)
Shapes default to `4x16x512,8x16x512` with a `t_len=16` model.  `--profile` adds a `torch.profiler` pass (2 steps per
shape): top-20 CUDA kernels + subsystem attribution.  Appends one JSON line per process; `aggregate` merges the
JSON lines into `g7_t16_fullstack_audit.json` with per-step deltas.  Zero edits to `b300_400m_scratch/`.

  python -m gb300_speedup_lab.walnut_h4k4_lab.g7_t16_fullstack_audit bench --pattern HHAAHHAA --config FULL \
      --profile --out runs.jsonl
  python -m gb300_speedup_lab.walnut_h4k4_lab.g7_t16_fullstack_audit aggregate --inp runs.jsonl --out audit.json
"""

from __future__ import annotations

import argparse
import collections
import gc
import importlib
import json
import re
import time
from typing import Any

import torch
import torch.nn as nn

LADDER: dict[str, dict[str, bool]] = {
    "B0": dict(g5b=False, patha=False, qm=False, slim7=False),
    "G5B": dict(g5b=True, patha=False, qm=False, slim7=False),
    "PATHA": dict(g5b=True, patha=True, qm=False, slim7=False),
    "QM": dict(g5b=True, patha=True, qm=True, slim7=False),
    "FULL": dict(g5b=True, patha=True, qm=True, slim7=True),
    # same as QM / FULL without Path-A (usable before / independent of G7 B-1)
    "QM_NOPA": dict(g5b=True, patha=False, qm=True, slim7=False),
    "FULL_NOPA": dict(g5b=True, patha=False, qm=True, slim7=True),
}

# Ordered (first match wins) kernel-name -> subsystem buckets for the T=16 breakdown.
SUBSYSTEMS: list[tuple[str, re.Pattern[str]]] = [
    ("ALF", re.compile(r"alf_")),
    ("GMoE", re.compile(r"_wgrad_kernel|grouped|GroupProblem|gather_fc1|gather_dau|_combine_kernel|_g4_|swiglu|zero_empty|_router|topk|routing", re.I)),
    ("HyenaND", re.compile(r"fft|_q3_|nvsubq|hyena|_g1_s2|_g1_|dw1d|dw2d|conv1d", re.I)),
    ("FlashAttn/SDPA", re.compile(r"sdpa|fmha|flash|attention", re.I)),
    ("NVFP4/MXFP8 quant", re.compile(r"nvfp4|mxfp8|quant|amax|e2m1|fp8", re.I)),
    ("GEMM", re.compile(r"nvjet|gemm|cutlass|cublas|sm100_xmma|sm90_xmma", re.I)),
    ("Optimizer", re.compile(r"cadamw|okls|muon|adamw|ns_poly|syrk|polar|nesterov|ortho|rademacher|zclip", re.I)),
    ("Loss (Gen20D)", re.compile(r"g20d|_q4_|lovasz|vos_q4|ohem", re.I)),
    ("Norm", re.compile(r"rmsnorm|layernorm|groupnorm|_gn_|norm_", re.I)),
    ("Memcpy/Memset", re.compile(r"memcpy|memset|direct_copy|copy_kernel|Memcpy|Memset", re.I)),
    ("Inductor", re.compile(r"^triton_")),
    ("Eager elementwise", re.compile(r"elementwise|vectorized|reduce_kernel|unrolled|index_|scatter|gather|cat_", re.I)),
]


def _subsystem(name: str) -> str:
    for label, pat in SUBSYSTEMS:
        if pat.search(name):
            return label
    return "Other"


def _build(a: argparse.Namespace, flags: dict[str, bool], t_len: int) -> tuple[Any, ...]:
    from second_opt.vos.gmoe import collect_gmoe_layers

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3
    from gb300_speedup_lab.walnut_h4k4_lab import alf_slim_h4k4 as slim
    from gb300_speedup_lab.walnut_h4k4_lab.gmoe_bf16_align128_bwd_dw import patch_gmoe_bf16_bwd_dw
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        WalnutH4K4Config,
        apply_walnut_h4k4_dense_trunk_stack,
        build_walnut_h4k4_model,
        count_h4k4_params,
    )

    dev = torch.device("cuda")
    model = build_walnut_h4k4_model(
        WalnutH4K4Config(img_size=512, t_len=t_len), device=dev, extra_kwargs={"layer_pattern": tuple(a.pattern)}
    )
    rep: dict[str, Any] = {}
    if flags["slim7"]:
        rep["slim7"] = slim.patch_walnut_h4k4_alf_slim(model, slim.ALFSlimConfig(l_start=7))
    if flags["qm"]:
        rep["qm"] = g3.patch_walnut_h4k4_query_mask_k2(model, iter1_aux=True)
    pinfo = count_h4k4_params(model)
    opt = g3.build_walnut_h4k4_g3_optimizer(model, lr=0.025, aux_lr=0.0011, weight_decay=0.004, mlp_lr=0.00105, mlp_wd=0.043, seed=42)
    rep["opt_groups"] = g3.verify_g3_optimizer_groups(opt, model, aux_lr=0.0011)
    crit: nn.Module = g3.build_walnut_h4k4_gen20d_criterion(dev)
    if flags["qm"]:
        crit = g3.VOSLossQ4Gen20DWithQMAux(crit, coarse_weight=0.15, iter1_weight=0.075)
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zclip)
    apply_walnut_h4k4_dense_trunk_stack(
        model, H4K4DenseTrunkStackConfig(enable_regional_compile=False), criterion=None, optimizer=opt, zclip=zclip
    )
    rep["g1"] = {k: str(v)[:160] for k, v in g3.apply_g1_fusions_preserving_g3_order(model).items()}
    rep["g4_exact"] = str(patch_gmoe_bf16_bwd_dw(model, dau_mode="exact"))[:200]
    if flags["g5b"]:
        from gb300_speedup_lab.walnut_h4k4_lab.g5_elem_memcpy_fusions import patch_walnut_h4k4_g5_elem_fusions

        rep["g5b"] = str(patch_walnut_h4k4_g5_elem_fusions(model))[:300]
    if flags["patha"]:
        mod = importlib.import_module("gb300_speedup_lab.walnut_h4k4_lab.g7_path_a_unlock")
        rep["patha"] = str(mod.patch_walnut_h4k4_path_a_unlock(model))[:300]
    rep["canonicalized"] = g3.canonicalize_walnut_h4k4_forward_chain(model)
    apply_regional_compile(
        model, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True, patch_1x1_channels_last=False
    )
    if flags["qm"]:
        rep["g3_regions"] = g3.compile_walnut_h4k4_g3_regions(model, fullgraph=True, cudagraphs=True)
        # neon #2186 P3: never silently bench QM without its CUDA-graph region
        if rep["g3_regions"] != ["qm_refiner"] or getattr(model.qm_refiner, "_g3_compile_mode", "") != "reduce-overhead":
            raise RuntimeError(f"QM CUDA-graph region not installed: {rep['g3_regions']}")
    rep["validate"] = g3.validate_walnut_h4k4_g3_stack(model)
    return model, opt, crit, zclip, collect_gmoe_layers(model), pinfo, rep


def _bench_main(a: argparse.Namespace) -> None:
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3

    flags = LADDER[a.config]
    g3._set_train_vos_tf32()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    specs = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    t_len = max(T for _B, T, _S in specs)
    model, opt, crit, zclip, gmoe_layers, pinfo, rep = _build(a, flags, t_len)
    print(f'[{time.strftime("%H:%M:%S")}] {a.pattern} {a.config} ready: {json.dumps(rep["validate"])}', flush=True)

    results: dict[str, Any] = {}
    for B, T, S in specs:
        tag = f"mbs{B}_T{T}_{S}"
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        g = torch.Generator(device=dev).manual_seed(123)
        frames = torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g)
        prompt = (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float()
        targets = (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()

        def _one_step() -> tuple[float, float, float, float, float]:
            evs = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            opt.zero_grad(set_to_none=True)
            evs[0].record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                out = model(frames, prompt, return_aux=True)
                loss_vos, _ = crit(
                    out["mask_logits"], targets, occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                    pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), unc_logits=out.get("unc_logits"),
                    return_metrics=False, **g3.qm_aux_loss_kwargs(out),
                )
                loss = loss_vos + aux_acc.value(device=dev) / float(max(1, aux_acc.count))
            evs[1].record()
            loss.backward()
            evs[2].record()
            zclip.clip(model.parameters())
            opt.step()
            for gl in gmoe_layers:
                gl.update_route_biases()
            evs[3].record()
            torch.cuda.synchronize(dev)
            lv = float(loss.detach())
            assert lv == lv and abs(lv) < 1e6, f"non-finite loss {lv}"
            return (evs[0].elapsed_time(evs[1]), evs[1].elapsed_time(evs[2]), evs[2].elapsed_time(evs[3]),
                    evs[0].elapsed_time(evs[3]), lv)

        t0 = time.time()
        for _ in range(a.warmup):
            _one_step()
        warm_s = time.time() - t0
        rows = [_one_step() for _ in range(a.steps)]

        def med(i: int) -> float:
            return round(sorted(r[i] for r in rows)[len(rows) // 2], 3)

        tots = sorted(r[3] for r in rows)
        res: dict[str, Any] = {
            "fwd_ms": med(0), "bwd_ms": med(1), "opt_ms": med(2), "total_ms": med(3),
            "total_min_ms": round(tots[0], 3), "total_max_ms": round(tots[-1], 3),
            "peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
            "loss_last": round(rows[-1][4], 5), "warmup_s": round(warm_s, 1),
        }
        print(f"[{a.pattern} {a.config:9s}] {tag:14s} total={res['total_ms']:8.2f} ms (fwd={res['fwd_ms']:7.2f} "
              f"bwd={res['bwd_ms']:7.2f} opt={res['opt_ms']:6.2f}) peak={res['peak_gib']:.2f} GiB", flush=True)
        if a.profile:
            from torch.profiler import ProfilerActivity, profile

            n_prof = 2
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(n_prof):
                    _one_step()
                torch.cuda.synchronize(dev)
            agg: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
            for e in prof.events():
                if e.device_type.name == "CUDA":
                    nm = e.name[:140]
                    agg[nm][0] += (e.time_range.end - e.time_range.start) / 1000.0 / n_prof
                    agg[nm][1] += 1.0 / n_prof
            total = sum(v[0] for v in agg.values())
            subs: dict[str, float] = collections.defaultdict(float)
            for nm, (ms, _c) in agg.items():
                subs[_subsystem(nm)] += ms
            top = sorted(agg.items(), key=lambda kv: -kv[1][0])[:20]
            other = sorted(((nm, v) for nm, v in agg.items() if _subsystem(nm) == "Other"), key=lambda kv: -kv[1][0])[:12]
            res["profile"] = {
                "gpu_kernel_ms_per_step": round(total, 2),
                "subsystems_ms": {k: round(v, 2) for k, v in sorted(subs.items(), key=lambda kv: -kv[1])},
                "top20": [{"kernel": nm, "ms": round(ms, 3), "calls": round(c, 1), "subsystem": _subsystem(nm)} for nm, (ms, c) in top],
                "other_top12": [{"kernel": nm, "ms": round(ms, 3), "calls": round(c, 1)} for nm, (ms, c) in other],
            }
            print(f"  profile {tag}: kernel sum {total:.1f} ms; " + ", ".join(
                f"{k} {v:.1f}" for k, v in list(res["profile"]["subsystems_ms"].items())[:8]), flush=True)
        results[tag] = res
        del frames, prompt, targets
        gc.collect()
    rec = {
        "pattern": a.pattern, "config": a.config, "flags": flags, "t_len": t_len, "params": pinfo,
        "warmup": a.warmup, "steps": a.steps, "shapes": results, "report": json.loads(json.dumps(rep, default=str)),
        "gpu": torch.cuda.get_device_name(dev), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _aggregate_main(a: argparse.Namespace) -> None:
    runs = [json.loads(line) for line in open(a.inp) if line.strip()]
    latest = {(r["pattern"], r["config"]): r for r in runs}
    order = list(LADDER)
    ladder_deltas: dict[str, Any] = {}
    for pat in sorted({p for p, _ in latest}):
        b0 = latest.get((pat, "B0"))
        prev: dict[str, Any] | None = None
        for cfg in order:
            r = latest.get((pat, cfg))
            if r is None:
                continue
            for tag, s in r["shapes"].items():
                row: dict[str, Any] = {"total_ms": s["total_ms"], "peak_gib": s["peak_gib"]}
                if b0 is not None and tag in b0["shapes"]:
                    sb = b0["shapes"][tag]
                    row["d_vs_B0_ms"] = round(s["total_ms"] - sb["total_ms"], 2)
                    row["d_vs_B0_pct"] = round(100.0 * (s["total_ms"] / sb["total_ms"] - 1.0), 2)
                    row["d_vs_B0_gib"] = round(s["peak_gib"] - sb["peak_gib"], 2)
                if prev is not None and tag in prev["shapes"] and cfg not in ("QM_NOPA", "FULL_NOPA"):
                    row["d_step_ms"] = round(s["total_ms"] - prev["shapes"][tag]["total_ms"], 2)
                ladder_deltas.setdefault(pat, {}).setdefault(cfg, {})[tag] = row
            if cfg not in ("QM_NOPA", "FULL_NOPA"):
                prev = r
    doc = {
        "task": "G7 Part B-2: full Phase 6/7 stack T=16 audit + profiler (400M H4-K4 4H:4A)",
        "ladder": {k: v for k, v in LADDER.items()},
        "b0": "06c0111 Hyena FFT + 129f9da G1 ALL + 4d453a2 G4 exact + 39a1c59 VOSLossQ4Gen20D (canonical [5B]->QM->ALF->G1)",
        "compiled": "apply_regional_compile(fullgraph=True); QM region reduce-overhead CUDA graphs",
        "tf32": "train_vos.py-matched",
        "metric": "median of 12 steps after warmup; fwd=forward+loss, bwd=backward, opt=zclip+opt.step+route bias",
        "runs": [latest[k] for k in sorted(latest)],
        "ladder_deltas": ladder_deltas,
    }
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(ladder_deltas, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--pattern", required=True, choices=["HHAAHHAA", "HAHAHAHA"])
    b.add_argument("--config", required=True, choices=list(LADDER))
    b.add_argument("--shapes", default="4x16x512,8x16x512")
    b.add_argument("--warmup", type=int, default=5)
    b.add_argument("--steps", type=int, default=12)
    b.add_argument("--profile", action="store_true")
    b.add_argument("--out", required=True)
    g = sub.add_parser("aggregate")
    g.add_argument("--inp", required=True)
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    _bench_main(a) if a.cmd == "bench" else _aggregate_main(a)


__all__ = ["LADDER", "SUBSYSTEMS", "main"]


if __name__ == "__main__":
    main()
