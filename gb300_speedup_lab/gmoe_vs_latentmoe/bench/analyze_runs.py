"""Summarize T128 pilot runs: iso-step / iso-FLOP / iso-time tables + mermaid learning curves.

  python bench/analyze_runs.py /dev/shm/moe_2611_36205/runs > report_tables.md
"""
import glob
import re
import json
import math
import os
import sys
from collections import defaultdict

ATTN_FLOP_PER_TOKEN_FWD = 0.0377e9  # T128 @ ctx 2048 (tools/tier128.json); identical across arms


def load(run_dir):
    ev, final, start = [], None, None
    with open(os.path.join(run_dir, "log.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            if d.get("event") == "eval":
                ev.append(d)
            elif d.get("event") == "final":
                final = d
            elif d.get("event") == "start":
                start = d
    return start, ev, final


CANON = re.compile(r"(t128_.+)_s(\d+)")
ISOTIME = re.compile(r"(t128_.+)_s(\d+)_isotime(\d+)")


def arm_of(name):
    m = CANON.fullmatch(name)
    return m.group(1) if m else None


def mean_std(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, float("nan")
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main(root):
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "log.jsonl")):
            st, ev, fin = load(d)
            if fin is not None:
                runs[os.path.basename(d)] = (st, ev, fin)
    groups = defaultdict(list)
    iso = {}
    for name, r in runs.items():
        if ISOTIME.fullmatch(name):
            iso[name] = r
            continue
        arm = arm_of(name)  # only canonical 200M-token <arm>_s<seed> runs enter the main tables
        if arm is not None:
            groups[arm].append((name, r))
    print("## Final validation loss (iso-step = iso-token; all arms ~iso-active-FLOP)\n")
    print("| Arm | seeds | val loss (mean ± sd) | tokens | active params | total params | fwd GFLOP/tok "
          "| step ms | tok/s | train s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for arm, lst in sorted(groups.items()):
        vls = [r[2]["val_loss"] for _, r in lst]
        m, sd = mean_std(vls)
        st, ev, fin = lst[0][1]
        p = fin["params"]
        fl = 2 * p["active_nonemb"] / 1e9 + 2 * 50304 * 768 / 1e9 + ATTN_FLOP_PER_TOKEN_FWD / 1e9
        step = fin["mean_step_time"] * 1e3
        tps = fin["tokens"] / fin["steps"] / fin["mean_step_time"]
        rows.append((arm, m, sd, len(vls)))
        print(f"| {arm} | {len(vls)} | {m:.4f} ± {sd:.4f} | {fin['tokens'] / 1e6:.0f}M | {p['active'] / 1e6:.1f}M | "
              f"{p['total'] / 1e6:.0f}M | {fl:.3f} | {step:.1f} | {tps / 1e3:.0f}k | {fin['train_time']:.0f} |")
    # pairwise vs gmoe
    ref = [r for r in rows if r[0].startswith("t128_gmoe_g4") and "noscale" not in r[0]]
    if ref:
        g = ref[0]
        print("\n## Δ val loss vs GMoE-G4 (positive = GMoE better)\n")
        print("| Arm | Δ | combined sd/√n |")
        print("|---|---|---|")
        for arm, m, sd, n in rows:
            if arm == g[0]:
                continue
            se = math.sqrt(sd ** 2 / n + g[2] ** 2 / g[3]) if min(n, g[3]) >= 2 else math.nan  # n=1 -> unknown
            print(f"| {arm} | {m - g[1]:+.4f} | {se:.4f} |")
    # learning curves (seed 0) as mermaid xychart
    curves = {}
    for arm, lst in groups.items():
        lst = sorted(lst)
        st, ev, fin = lst[0][1]
        curves[arm] = [(e["tokens"] / 1e6, e["val_loss"], e["train_time"]) for e in ev]
    if curves:
        xs = sorted({round(t) for c in curves.values() for t, _, _ in c})
        print("\n## Validation-loss curves vs tokens (seed 0)\n")
        print("```mermaid\nxychart-beta\n    title \"val loss vs tokens (M)\"")
        print("    x-axis [" + ", ".join(str(x) for x in xs) + "]")
        lo = min(v for c in curves.values() for _, v, _ in c)
        hi = max(v for c in curves.values() for _, v, _ in c if _ > xs[0] or True)
        print(f"    y-axis \"val loss\" {math.floor(lo * 10) / 10} --> {min(hi, lo + 3):.1f}")
        for arm, c in sorted(curves.items()):
            m = {round(t): v for t, v, _ in c}
            print("    line [" + ", ".join(f"{m.get(x, float('nan')):.3f}" for x in xs) + "]")
        print("```\n")
        print("Line order: " + ", ".join(sorted(curves)))
        print("\n## Iso-wall-clock: val loss at matched training time (seed 0, linear interpolation)\n")
        tmax = min(c[-1][2] for c in curves.values())
        print(f"Common budget = {tmax:.0f} s (shortest run).  NOTE: WSD decay makes mid-run points pessimistic for "
              "longer runs; matched-time runs (`--time-budget-s`) are the definitive iso-time test.\n")
        print("| Arm | val loss @ common time |")
        print("|---|---|")
        for arm, c in sorted(curves.items()):
            pts = [(tt, v) for _, v, tt in c]
            val = None
            if pts and pts[0][0] <= tmax <= pts[-1][0]:
                if tmax == pts[0][0]:
                    val = pts[0][1]
                for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
                    if t0 <= tmax <= t1:
                        val = v0 + (v1 - v0) * (tmax - t0) / max(t1 - t0, 1e-9)
                        break
            print(f"| {arm} | {'N/A (no bracketing evals)' if val is None else f'{val:.4f}'} |")
    if iso:
        print("\n## Matched wall-clock (`--time-budget-s`) runs\n\n| run | tokens | train s | val loss |\n|---|---|---|---|")
        for n, r in sorted(iso.items()):
            print(f"| {n} | {r[2]['tokens'] / 1e6:.0f}M | {r[2]['train_time']:.0f} | {r[2]['val_loss']:.4f} |")
    sweeps = {n: r for n, r in runs.items() if n.startswith("bias_") or n.startswith("u1e-3")}
    if sweeps:
        print("\n## Bias-rate sweep (50M tokens unless noted)\n\n| run | val loss |\n|---|---|")
        for n, r in sorted(sweeps.items()):
            print(f"| {n} | {r[2]['val_loss']:.4f} |")
    lr = {n: r for n, r in runs.items() if n.startswith("lr_")}
    if lr:
        print("\n## FG LR sweep\n\n| run | val loss |\n|---|---|")
        for n, r in sorted(lr.items()):
            print(f"| {n} | {r[2]['val_loss']:.4f} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/moe_2611_36205/runs")
