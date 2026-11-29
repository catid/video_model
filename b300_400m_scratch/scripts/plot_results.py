#!/usr/bin/env python3
"""Generate publication-quality benchmark figures and Markdown comparison tables.

Scans `<results-dir>/*/summary.json`, `metrics.jsonl`, and optional `ablation_dim_scaling.json`
and produces:
  - `<results-dir>/figures/val_loss_vs_steps.png` (Raw + EMA, loss & perplexity)
  - `<results-dir>/figures/val_loss_vs_wallclock.png` (Raw + EMA, vs training wall-clock s)
  - `<results-dir>/figures/step_timing_breakdown.png` (True step_total_ms stacked breakdown)
  - `<results-dir>/figures/decomp_speedup_and_throughput.png` (Decomp speedup + M tok/s)
  - `<results-dir>/figures/step_time_jitter_p50_p95.png` (p50 vs p95 tail-latency & jitter)
  - `<results-dir>/figures/ablation_dim_scaling.png` (if ablation_dim_scaling.json exists)
  - `<results-dir>/figures/ablation_staleness.png` (if ablation_stale_* runs exist)
  - `<results-dir>/figures/ablation_pareto_q_k_qref.png` (if ablation_pareto_* runs exist)
  - `<results-dir>/comparison_table.md` (Main + Timing + Downstream/Context tables)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RESULTS_DIR = Path("/home/catid/second/results")

# Okabe-Ito colorblind-friendly palette
FAMILY_COLORS = {
    "adamw": "#222222",
    "muon": "#CC79A7",
    "shampoo": "#0072B2",
    "okls": "#D55E00",
    "kfac": "#009E73",
}

TIMING_COLORS = {
    "data_ms": "#BDBDBD",
    "fwd_ms": "#4C72B0",
    "bwd_allreduce_ms": "#7DA7D9",
    "opt_stats_ms": "#E69F00",
    "opt_decomp_ms": "#D55E00",
    "opt_apply_ms": "#8172B3",
    "opt_sync_ms": "#009E73",
    "opt_aux_ms": "#999933",
    "t_ema_ms": "#CC79A7",
}

TIMING_LABELS = {
    "data_ms": "Data + H2D",
    "fwd_ms": "Forward",
    "bwd_allreduce_ms": "Backward + AllReduce",
    "opt_stats_ms": "Opt: Stats/Sketch",
    "opt_decomp_ms": "Opt: Decomp / Update",
    "opt_apply_ms": "Opt: Apply/Step",
    "opt_sync_ms": "Opt: 8-GPU Sync",
    "opt_aux_ms": "Opt: Aux AdamW",
    "t_ema_ms": "Weight EMA",
}

DISPLAY_ORDER = [
    "adamw",
    "muon",
    "shampoo_eigh",
    "shampoo_fast",
    "okls_eigh",
    "okls_cans",
    "okls_fast",
    "kfac_eigh",
    "kfac_fast",
]

DISPLAY_LABELS = {
    "adamw": "AdamW (Baseline)",
    "muon": "Muon (NS-5)",
    "shampoo_eigh": "Shampoo (eigh, T=10)",
    "shampoo_eigh_t1": "Shampoo (eigh, T=1)",
    "shampoo_fast": "Shampoo (It Cancels, T=1)",
    "okls_eigh": "OKLS (eigh, T=10)",
    "okls_eigh_t1": "OKLS (eigh, T=1)",
    "okls_cans": "OKLS (CANS, T=1)",
    "okls_fast": "OKLS (It Cancels, T=1)",
    "kfac_eigh": "K-FAC (eigh, T=10)",
    "kfac_eigh_t1": "K-FAC (eigh, T=1)",
    "kfac_fast": "K-FAC (It Cancels, T=1)",
}


@dataclass
class RunData:
    run_name: str
    key: str
    family: str
    optimizer: str
    is_profile_t1: bool
    summary: dict[str, Any]
    eval_points: list[dict[str, float]]  # step, wall_clock_s, val_loss, val_ppl, optional ema_val_loss/ppl

    @property
    def label(self) -> str:
        return DISPLAY_LABELS.get(self.key, self.run_name)

    def timing_stat(self, field: str, stat: str = "mean", default: float = 0.0) -> float:
        ts = self.summary.get("timing_summary", {})
        if field in ts and ts[field].get(stat) is not None:
            val = float(ts[field][stat])
            return val if math.isfinite(val) else default
        return default

    def mean_timing(self, field: str, default: float = 0.0) -> float:
        return self.timing_stat(field, "mean", default)

    def true_tokens_per_sec(self) -> float:
        """Harmonic steady-state throughput = tokens_per_step / (mean_step_ms / 1000).

        Avoids Jensen's-inequality inflation on periodic-spike runs (e.g. eigh T=10),
        where averaging per-step `tokens_per_sec` overstates throughput by >20%.
        """
        step_ms = self.mean_timing("step_total_ms")
        tc = self.summary.get("training_config", {})
        tok_per_step = tc.get("tokens_per_step")
        if tok_per_step is not None and float(tok_per_step) > 0 and step_ms > 0:
            return float(tok_per_step) / (step_ms / 1000.0)
        return self.mean_timing("tokens_per_sec")

    def true_tflops_per_gpu(self) -> float:
        """Steady-state TFLOP/s/GPU scaled consistently with harmonic throughput."""
        raw_tflops = self.mean_timing("tflops_per_gpu")
        raw_tok_s = self.mean_timing("tokens_per_sec")
        true_tok_s = self.true_tokens_per_sec()
        if raw_tflops > 0 and raw_tok_s > 0 and true_tok_s > 0:
            return raw_tflops * (true_tok_s / raw_tok_s)
        return raw_tflops

    def has_ema(self) -> bool:
        return any(
            p.get("ema_val_loss") is not None and math.isfinite(p["ema_val_loss"])
            for p in self.eval_points
        )

    def final_raw_val_loss(self) -> float | None:
        v = self.summary.get("results", {}).get("final_val_loss")
        if v is not None and math.isfinite(float(v)):
            return float(v)
        return self.eval_points[-1]["val_loss"] if self.eval_points else None

    def final_ema_val_loss(self) -> float | None:
        res = self.summary.get("results", {})
        v = res.get("final_ema_val_loss")
        if v is not None and math.isfinite(float(v)):
            return float(v)
        for p in reversed(self.eval_points):
            ev = p.get("ema_val_loss")
            if ev is not None and math.isfinite(ev):
                return float(ev)
        return None

    def primary_final_val_loss(self) -> float | None:
        ema = self.final_ema_val_loss()
        return ema if ema is not None else self.final_raw_val_loss()


def classify_family(optimizer: str) -> str:
    opt = optimizer.lower()
    if "shampoo" in opt:
        return "shampoo"
    if "okls" in opt:
        return "okls"
    if "kfac" in opt:
        return "kfac"
    if "muon" in opt:
        return "muon"
    if "adam" in opt:
        return "adamw"
    return opt


def canonical_key(run_name: str, summary: dict[str, Any]) -> tuple[str, bool]:
    opt = str(summary.get("optimizer", run_name)).lower()
    if opt == "kfac_std":
        opt = "kfac_eigh"
    opt_kwargs = summary.get("optimizer_kwargs", {}) or {}
    rn = run_name.lower()
    is_t1_prof = rn.startswith("profile_t1_") or (
        opt.endswith("_eigh")
        and int(opt_kwargs.get("update_freq", 10)) == 1
        and not rn.startswith(("sweep_", "refine_", "ablation_"))
    )
    if is_t1_prof and not opt.endswith("_t1"):
        return f"{opt}_t1", True
    return opt, False


def _parse_eval_point(p: dict[str, Any]) -> dict[str, float] | None:
    vl = p.get("val_loss")
    if vl is None:
        return None
    vl_f = float(vl)
    if not math.isfinite(vl_f):
        return None
    step_f = float(p.get("step", 0.0))
    wall_f = float(p.get("wall_clock_s", 0.0))
    if not (math.isfinite(step_f) and math.isfinite(wall_f)):
        return None
    ppl_raw = p.get("val_ppl")
    ppl_f = float(ppl_raw) if (ppl_raw is not None and math.isfinite(float(ppl_raw))) else math.exp(min(vl_f, 20.0))
    out: dict[str, float] = {
        "step": step_f,
        "wall_clock_s": wall_f,
        "val_loss": vl_f,
        "val_ppl": ppl_f,
    }
    ema_vl = p.get("ema_val_loss")
    if ema_vl is not None and math.isfinite(float(ema_vl)):
        ef = float(ema_vl)
        out["ema_val_loss"] = ef
        ema_ppl = p.get("ema_val_ppl")
        out["ema_val_ppl"] = (
            float(ema_ppl)
            if (ema_ppl is not None and math.isfinite(float(ema_ppl)))
            else math.exp(min(ef, 20.0))
        )
    return out


def _load_eval_points(run_dir: Path, summary: dict[str, Any]) -> list[dict[str, float]]:
    val_hist = summary.get("results", {}).get("val_history")
    if isinstance(val_hist, list) and val_hist:
        pts = [pt for raw in val_hist if (pt := _parse_eval_point(raw)) is not None]
        if pts:
            return sorted(pts, key=lambda x: x["step"])

    metrics_path = run_dir / "metrics.jsonl"
    pts = []
    if metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") == "eval":
                pt = _parse_eval_point(rec)
                if pt is not None:
                    pts.append(pt)
    return sorted(pts, key=lambda x: x["step"])


def load_benchmark_runs(
    results_dir: Path,
    include_prefix: str | None = None,
) -> tuple[dict[str, RunData], dict[str, RunData], dict[str, RunData]]:
    """Load full benchmark runs, profile_t1 runs, and ablation runs (skipping corrupt JSON safely)."""
    full_runs: dict[str, RunData] = {}
    t1_runs: dict[str, RunData] = {}
    ablation_runs: dict[str, RunData] = {}

    for summary_path in sorted(results_dir.glob("*/summary.json")):
        run_dir = summary_path.parent
        run_name = run_dir.name
        if run_name.startswith(("sweep_", "refine_")):
            continue
        try:
            summary = json.loads(summary_path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[warn] Skipping corrupt/unreadable {summary_path}: {exc}", file=sys.stderr)
            continue

        if run_name.startswith("ablation_"):
            opt = str(summary.get("optimizer", run_name)).lower()
            ablation_runs[run_name] = RunData(
                run_name=run_name,
                key=run_name,
                family=classify_family(opt),
                optimizer=opt,
                is_profile_t1=False,
                summary=summary,
                eval_points=_load_eval_points(run_dir, summary),
            )
            continue

        key, is_t1 = canonical_key(run_name, summary)
        if include_prefix and not is_t1 and not run_name.startswith(include_prefix):
            continue

        run = RunData(
            run_name=run_name,
            key=key,
            family=classify_family(summary.get("optimizer", key)),
            optimizer=str(summary.get("optimizer", key)).lower(),
            is_profile_t1=is_t1,
            summary=summary,
            eval_points=_load_eval_points(run_dir, summary),
        )
        target_dict = t1_runs if is_t1 else full_runs
        prev = target_dict.get(key)
        if prev is None:
            target_dict[key] = run
        else:
            prev_steps = int(prev.summary.get("training_config", {}).get("steps", 0))
            cur_steps = int(summary.get("training_config", {}).get("steps", 0))
            if cur_steps > prev_steps or (cur_steps == prev_steps and run_name.startswith("full_")):
                target_dict[key] = run

    return full_runs, t1_runs, ablation_runs


def interpolate_to_target(
    eval_points: list[dict[str, float]],
    target_loss: float | None,
    x_key: str,
    loss_key: str = "val_loss",
) -> float | None:
    """Linearly interpolate x_key where finite `loss_key` first reaches <= target_loss."""
    if target_loss is None or not math.isfinite(target_loss) or not eval_points:
        return None
    valid = [
        p
        for p in eval_points
        if p.get(loss_key) is not None
        and math.isfinite(p[loss_key])
        and p.get(x_key) is not None
        and math.isfinite(p[x_key])
    ]
    if not valid:
        return None
    pts = sorted(valid, key=lambda p: p[x_key])
    if pts[0][loss_key] <= target_loss:
        return float(pts[0][x_key])
    for prev, cur in zip(pts[:-1], pts[1:]):
        l0, l1 = prev[loss_key], cur[loss_key]
        if l1 <= target_loss < l0:
            if abs(l0 - l1) < 1e-12:
                return float(cur[x_key])
            frac = (l0 - target_loss) / (l0 - l1)
            return float(prev[x_key] + frac * (cur[x_key] - prev[x_key]))
    return None


def interpolate_loss_at_x(
    eval_points: list[dict[str, float]],
    target_x: float | None,
    x_key: str = "wall_clock_s",
    loss_key: str = "val_loss",
) -> float | None:
    """Linearly interpolate `loss_key` at a fixed milestone `target_x` (e.g. T_AdamW)."""
    if target_x is None or not math.isfinite(target_x) or not eval_points:
        return None
    valid = [
        p
        for p in eval_points
        if p.get(loss_key) is not None
        and math.isfinite(p[loss_key])
        and p.get(x_key) is not None
        and math.isfinite(p[x_key])
    ]
    if not valid:
        return None
    pts = sorted(valid, key=lambda p: p[x_key])
    if target_x < pts[0][x_key]:
        return None
    if target_x >= pts[-1][x_key]:
        # Already finished before or at target_x -> report final achieved loss
        return float(pts[-1][loss_key])
    for prev, cur in zip(pts[:-1], pts[1:]):
        x0, x1 = prev[x_key], cur[x_key]
        if x0 <= target_x <= x1:
            if abs(x1 - x0) < 1e-12:
                return float(cur[loss_key])
            frac = (target_x - x0) / (x1 - x0)
            return float(prev[loss_key] + frac * (cur[loss_key] - prev[loss_key]))
    return None


def _line_style(run: RunData) -> dict[str, Any]:
    color = FAMILY_COLORS.get(run.family, "#555555")
    if run.key == "adamw":
        return {"color": color, "linestyle": "-", "linewidth": 2.2, "marker": "D", "markersize": 4}
    if run.key == "muon":
        return {"color": color, "linestyle": "-", "linewidth": 2.3, "marker": "v", "markersize": 4.5}
    if run.key.endswith("_fast"):
        return {"color": color, "linestyle": "-", "linewidth": 2.5, "marker": "o", "markersize": 4.5}
    if run.key.endswith("_cans"):
        return {"color": color, "linestyle": ":", "linewidth": 2.2, "marker": "^", "markersize": 4.5}
    return {"color": color, "linestyle": "--", "linewidth": 1.9, "marker": "s", "markersize": 4}


def _ordered_runs(runs: dict[str, RunData]) -> list[RunData]:
    ordered = [runs[k] for k in DISPLAY_ORDER if k in runs]
    extras = [runs[k] for k in sorted(runs) if k not in DISPLAY_ORDER]
    return ordered + extras


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.4,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def plot_val_loss_vs_steps(full_runs: dict[str, RunData], fig_path: Path) -> None:
    runs = _ordered_runs(full_runs)
    fig, (ax_loss, ax_ppl) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)
    any_ema = any(r.has_ema() for r in runs)

    for run in runs:
        pts = [p for p in run.eval_points if p["step"] > 0] or run.eval_points
        if not pts:
            continue
        st = _line_style(run)
        if run.has_ema():
            ema_pts = [p for p in pts if "ema_val_loss" in p]
            xs = [p["step"] for p in ema_pts]
            ax_loss.plot(xs, [p["ema_val_loss"] for p in ema_pts], label=f"{run.label} (EMA)", **st)
            ax_ppl.plot(xs, [p["ema_val_ppl"] for p in ema_pts], label=f"{run.label} (EMA)", **st)
            # Overlay raw curve faintly for full transparency
            ax_loss.plot(
                [p["step"] for p in pts],
                [p["val_loss"] for p in pts],
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=0.9,
                alpha=0.28,
            )
            ax_ppl.plot(
                [p["step"] for p in pts],
                [p["val_ppl"] for p in pts],
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=0.9,
                alpha=0.28,
            )
        else:
            xs = [p["step"] for p in pts]
            ax_loss.plot(xs, [p["val_loss"] for p in pts], label=run.label, **st)
            ax_ppl.plot(xs, [p["val_ppl"] for p in pts], label=run.label, **st)

    for base_key, base_name, col in (("adamw", "AdamW", "#222222"), ("muon", "Muon", "#CC79A7")):
        if base_key in full_runs:
            tgt = full_runs[base_key].primary_final_val_loss()
            if tgt is not None and math.isfinite(tgt):
                ax_loss.axhline(tgt, color=col, linestyle=":", linewidth=1.2, alpha=0.7)
                ax_ppl.axhline(math.exp(min(tgt, 20.0)), color=col, linestyle=":", linewidth=1.2, alpha=0.7)

    suffix = " (Solid=EMA, Faint=Raw)" if any_ema else ""
    ax_loss.set_title(f"Validation Loss vs. Steps{suffix}")
    ax_loss.set_xlabel("Optimization Step")
    ax_loss.set_ylabel("Held-Out Cross-Entropy Loss (nats)")
    if runs:
        ax_loss.legend(frameon=True, facecolor="white", framealpha=0.92)

    ax_ppl.set_title(f"Validation Perplexity vs. Steps{suffix}")
    ax_ppl.set_xlabel("Optimization Step")
    ax_ppl.set_ylabel("Held-Out Perplexity")
    ax_ppl.set_yscale("log")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_val_loss_vs_wallclock(full_runs: dict[str, RunData], fig_path: Path) -> None:
    runs = _ordered_runs(full_runs)
    fig, ax = plt.subplots(figsize=(9.2, 5.6), dpi=300)
    any_ema = any(r.has_ema() for r in runs)

    for run in runs:
        pts = [p for p in run.eval_points if p["step"] > 0] or run.eval_points
        if not pts:
            continue
        st = _line_style(run)
        if run.has_ema():
            ema_pts = [p for p in pts if "ema_val_loss" in p]
            ax.plot(
                [p["wall_clock_s"] for p in ema_pts],
                [p["ema_val_loss"] for p in ema_pts],
                label=f"{run.label} (EMA)",
                **st,
            )
            ax.plot(
                [p["wall_clock_s"] for p in pts],
                [p["val_loss"] for p in pts],
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=0.9,
                alpha=0.28,
            )
        else:
            ax.plot(
                [p["wall_clock_s"] for p in pts],
                [p["val_loss"] for p in pts],
                label=run.label,
                **st,
            )

    if "adamw" in full_runs:
        tgt = full_runs["adamw"].primary_final_val_loss()
        t_adamw = full_runs["adamw"].summary.get("results", {}).get("train_wall_clock_s")
        if tgt is not None and math.isfinite(tgt):
            ax.axhline(
                tgt, color="#222222", linestyle=":", linewidth=1.2, alpha=0.75, label=f"AdamW final ({tgt:.3f})"
            )
        if t_adamw is not None and math.isfinite(float(t_adamw)) and float(t_adamw) > 0:
            ax.axvline(float(t_adamw), color="#222222", linestyle="-.", linewidth=1.0, alpha=0.45)

    if "muon" in full_runs:
        tgt_m = full_runs["muon"].primary_final_val_loss()
        if tgt_m is not None and math.isfinite(tgt_m):
            ax.axhline(
                tgt_m, color="#CC79A7", linestyle=":", linewidth=1.2, alpha=0.75, label=f"Muon final ({tgt_m:.3f})"
            )

    suffix = " (Solid=EMA, Faint=Raw)" if any_ema else ""
    ax.set_title(f"Validation Loss vs. Training Wall-Clock Time (8x B300){suffix}")
    ax.set_xlabel("Cumulative Training Wall-Clock Time (seconds, eval excluded)")
    ax.set_ylabel("Held-Out Cross-Entropy Loss (nats)")
    if runs:
        ax.legend(frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_step_timing_breakdown(
    full_runs: dict[str, RunData],
    t1_runs: dict[str, RunData],
    fig_path: Path,
) -> None:
    bar_order = [
        "adamw",
        "muon",
        "shampoo_eigh_t1",
        "shampoo_eigh",
        "shampoo_fast",
        "okls_eigh_t1",
        "okls_eigh",
        "okls_cans",
        "okls_fast",
        "kfac_eigh_t1",
        "kfac_eigh",
        "kfac_fast",
    ]
    combined = {**full_runs, **t1_runs}
    entries = [combined[k] for k in bar_order if k in combined]
    for k in sorted(combined):
        if k not in bar_order:
            entries.append(combined[k])
    if not entries:
        return

    fig_h = max(5.0, 0.54 * len(entries) + 1.6)
    fig, ax = plt.subplots(figsize=(12.2, fig_h), dpi=300)

    components = [
        "data_ms",
        "fwd_ms",
        "bwd_allreduce_ms",
        "opt_stats_ms",
        "opt_decomp_ms",
        "opt_apply_ms",
        "opt_sync_ms",
        "opt_aux_ms",
        "t_ema_ms",
    ]
    raw_matrix = np.array(
        [[max(0.0, e.mean_timing(c)) for c in components] for e in entries], dtype=np.float64
    )
    true_totals = np.array([max(0.0, e.mean_timing("step_total_ms")) for e in entries], dtype=np.float64)

    # Fix #49-P0: ALWAYS use true step_total_ms for labels & speedup denominators;
    # if stacked components ever exceed step_total_ms due to overlap/legacy hooks,
    # scale visual segments cleanly to true step_total_ms so bar length matches label.
    row_sums = raw_matrix.sum(axis=1)
    plot_matrix = raw_matrix.copy()
    for i in range(len(entries)):
        if true_totals[i] > 0 and row_sums[i] > true_totals[i]:
            plot_matrix[i] *= true_totals[i] / row_sums[i]
        elif true_totals[i] <= 0:
            true_totals[i] = row_sums[i]

    y_pos = np.arange(len(entries))
    left = np.zeros(len(entries), dtype=np.float64)
    for ci, comp in enumerate(components):
        vals = plot_matrix[:, ci]
        if float(vals.max()) <= 0.0 and comp == "t_ema_ms":
            continue
        ax.barh(
            y_pos,
            vals,
            left=left,
            height=0.62,
            color=TIMING_COLORS[comp],
            label=TIMING_LABELS[comp],
            edgecolor="white",
            linewidth=0.4,
        )
        left += vals

    xmax = float(true_totals.max()) if true_totals.size and float(true_totals.max()) > 0 else 100.0
    for idx, (e, tot) in enumerate(zip(entries, true_totals)):
        note = f"{tot:.1f} ms"
        if e.key.endswith("_fast") and tot > 0:
            t1_key = f"{e.family}_eigh_t1"
            t10_key = f"{e.family}_eigh"
            parts = []
            if t1_key in combined:
                t1_tot = combined[t1_key].mean_timing("step_total_ms")
                if t1_tot > 0:
                    parts.append(f"{t1_tot / tot:.2f}x vs T=1")
            if t10_key in combined:
                t10_tot = combined[t10_key].mean_timing("step_total_ms")
                if t10_tot > 0:
                    parts.append(f"{t10_tot / tot:.2f}x vs T=10")
            if parts:
                note += f"  ({', '.join(parts)})"
        ax.text(
            max(tot, left[idx]) + xmax * 0.015,
            idx,
            note,
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if e.key.endswith("_fast") else "normal",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([e.label for e in entries])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.40)
    ax.set_xlabel("Steady-State Time per Step (ms)")
    ax.set_title("8-GPU B300 Step Timing Breakdown: Exact eigh (T=1, T=10) vs. It Cancels (T=1)")
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_decomp_speedup_and_throughput(
    full_runs: dict[str, RunData],
    t1_runs: dict[str, RunData],
    fig_path: Path,
) -> None:
    combined = {**full_runs, **t1_runs}
    fig, (ax_dec, ax_thr) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)

    families = [f for f in ("shampoo", "okls", "kfac") if any(r.family == f for r in combined.values())]
    variant_slots = [
        ("eigh_t1", "Exact eigh (T=1)", "#B2182B"),
        ("eigh_t10", "Exact eigh (T=10)", "#EF8A62"),
        ("cans", "Official CANS (T=1)", "#9970AB"),
        ("fast", "Fast It Cancels (T=1)", "#1B7837"),
    ]
    x = np.arange(len(families))
    width = 0.19
    plotted_vals: list[float] = []

    for slot_i, (slot_code, slot_label, color) in enumerate(variant_slots):
        xs_slot, vs_slot = [], []
        for fi, fam in enumerate(families):
            k = (
                f"{fam}_eigh_t1"
                if slot_code == "eigh_t1"
                else (f"{fam}_eigh" if slot_code == "eigh_t10" else f"{fam}_{slot_code}")
            )
            if k in combined:
                v = combined[k].mean_timing("opt_decomp_ms")
                if v > 0:
                    xs_slot.append(fi + (slot_i - 1.5) * width)
                    vs_slot.append(v)
                    plotted_vals.append(v)
        if not xs_slot:
            continue
        bars = ax_dec.bar(xs_slot, vs_slot, width=width * 0.9, color=color, label=slot_label)
        for bar, v in zip(bars, vs_slot):
            ax_dec.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.12,
                f"{v:.1f}ms",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    for fi, fam in enumerate(families):
        fk = f"{fam}_fast"
        t1k = f"{fam}_eigh_t1"
        t10k = f"{fam}_eigh"
        if fk in combined:
            fd = combined[fk].mean_timing("opt_decomp_ms")
            if fd > 0:
                parts = []
                if t1k in combined and combined[t1k].mean_timing("opt_decomp_ms") > 0:
                    parts.append(f"{combined[t1k].mean_timing('opt_decomp_ms') / fd:.1f}x vs T=1")
                if t10k in combined and combined[t10k].mean_timing("opt_decomp_ms") > 0:
                    parts.append(f"{combined[t10k].mean_timing('opt_decomp_ms') / fd:.1f}x vs T=10")
                if parts:
                    ymax_fam = max(
                        combined[k].mean_timing("opt_decomp_ms")
                        for k in (t1k, t10k, f"{fam}_cans", fk)
                        if k in combined
                    )
                    if ymax_fam > 0:
                        ax_dec.text(
                            fi,
                            ymax_fam * 1.65,
                            "\n".join(parts),
                            ha="center",
                            va="bottom",
                            fontsize=8.0,
                            fontweight="bold",
                            color="#1B7837",
                        )

    if plotted_vals:
        ax_dec.set_yscale("log")
        ymin = min(plotted_vals) * 0.5
        ymax = max(plotted_vals) * 14.0
        ax_dec.set_ylim(ymin, ymax)
        ax_dec.legend(
            loc="upper center",
            ncol=2,
            frameon=True,
            facecolor="white",
            framealpha=0.94,
            fontsize=8.1,
        )
    ax_dec.set_xticks(x)
    ax_dec.set_xticklabels([f.upper() for f in families])
    ax_dec.set_ylabel("Optimizer Decomp / Update Time (ms/step, log)")
    ax_dec.set_title("Matrix Decomposition Cost & Speedup")

    # Right panel: End-to-end 8-GPU throughput (M tok/s, harmonic from mean step time)
    thr_runs = _ordered_runs(full_runs)
    y_pos = np.arange(len(thr_runs))
    thr_vals = [max(0.0, r.true_tokens_per_sec() / 1e6) for r in thr_runs]
    bar_colors = [FAMILY_COLORS.get(r.family, "#555555") for r in thr_runs]
    hatches = ["//" if r.key.endswith("_eigh") else (".." if r.key.endswith("_cans") else "") for r in thr_runs]

    bars = ax_thr.barh(y_pos, thr_vals, height=0.62, color=bar_colors, edgecolor="white", linewidth=0.5)
    for bar, h in zip(bars, hatches):
        if h:
            bar.set_hatch(h)

    adamw_thr = full_runs["adamw"].true_tokens_per_sec() / 1e6 if "adamw" in full_runs else 0.0
    if adamw_thr > 0:
        ax_thr.axvline(adamw_thr, color="#222222", linestyle=":", linewidth=1.3, alpha=0.8)

    max_thr = max(thr_vals) if thr_vals and max(thr_vals) > 0 else 1.0
    for idx, (r, v) in enumerate(zip(thr_runs, thr_vals)):
        pct = f" ({100.0 * v / adamw_thr:.0f}%)" if adamw_thr > 0 else ""
        ax_thr.text(
            v + max_thr * 0.015,
            idx,
            f"{v:.2f}M{pct}",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if r.key.endswith("_fast") else "normal",
        )

    ax_thr.set_yticks(y_pos)
    ax_thr.set_yticklabels([r.label for r in thr_runs])
    ax_thr.invert_yaxis()
    ax_thr.set_xlim(0, max_thr * 1.32)
    ax_thr.set_xlabel("Aggregate 8-GPU Throughput (M tokens / sec)")
    ax_thr.set_title("End-to-End 8-GPU Training Throughput")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_step_time_jitter(
    full_runs: dict[str, RunData],
    t1_runs: dict[str, RunData],
    fig_path: Path,
) -> None:
    """Plot p50 vs p95 (and p99) step latency with p95/p50 tail-jitter annotations."""
    ordered = _ordered_runs(full_runs)
    if not ordered:
        return

    fig_h = max(4.6, 0.52 * len(ordered) + 1.5)
    fig, ax = plt.subplots(figsize=(10.6, fig_h), dpi=300)

    y = np.arange(len(ordered))
    p50s = np.array([r.timing_stat("step_total_ms", "p50", r.mean_timing("step_total_ms")) for r in ordered])
    p95s = np.array([r.timing_stat("step_total_ms", "p95", r.mean_timing("step_total_ms")) for r in ordered])
    p99s = np.array([r.timing_stat("step_total_ms", "p99", 0.0) for r in ordered])

    h = 0.34
    ax.barh(y - h / 2, p50s, height=h, color="#4C72B0", label="p50 (median step)")
    ax.barh(y + h / 2, p95s, height=h, color="#D55E00", alpha=0.88, label="p95 (tail step)")
    if float(p99s.max()) > 0:
        ax.scatter(p99s, y + h / 2, color="#222222", marker="|", s=90, linewidths=1.8, label="p99", zorder=4)

    xmax = max(float(p95s.max()), float(p99s.max()), 1.0)
    for idx, (r, med, tail) in enumerate(zip(ordered, p50s, p95s)):
        jitter = (tail / med) if med > 0 else 1.0
        ax.text(
            max(med, tail, p99s[idx]) + xmax * 0.015,
            idx,
            f"p50={med:.1f}ms, p95={tail:.1f}ms  (p95/p50 = {jitter:.2f}x)",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if r.key.endswith("_fast") else "normal",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r.label for r in ordered])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.48)
    ax.set_xlabel("Step Wall-Clock Time (ms)")
    ax.set_title("Step-Time Tail Latency & Periodic-Refresh Jitter (p50 vs. p95)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_dim_scaling(scaling_json: Path, fig_path: Path) -> bool:
    if not scaling_json.exists():
        return False
    try:
        data = json.loads(scaling_json.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    records = data.get("records", [])
    if not records:
        return False

    dims = [r["d"] for r in records]
    slopes = data.get("power_law_slopes", {})

    fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=300)
    series_spec = [
        ("eigh_ms", "Exact eigh (O(d^3))", "#B2182B", "--", "s"),
        ("fresh_chol_q4_ms", "Fresh Cholesky q=4 (O(d^3))", "#E69F00", "-.", "d"),
        ("cans_ms", "Scaled-CANS 10-step (O(d^3))", "#9970AB", ":", "^"),
        ("muon_ns_ms", "Muon BF16 NS-5 (O(d^3))", "#CC79A7", ":", "v"),
        ("it_cancels_k1_amort_ms", "It Cancels K1 amort (O(d^2))", "#0072B2", "-", "o"),
        ("it_cancels_k1_steady_ms", "It Cancels K1 steady (O(d^2))", "#56B4E9", "--", "o"),
        ("it_cancels_k2_amort_ms", "It Cancels K2 amort (O(d^2))", "#009E73", "-", "P"),
    ]
    for key, label, col, ls, mk in series_spec:
        ys = [r.get(key) for r in records]
        if not all(y is not None and y > 0 for y in ys):
            continue
        alpha = slopes.get(key)
        lbl = f"{label}  (α={alpha:.2f})" if alpha is not None else label
        ax.loglog(dims, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=5)

    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Matrix Dimension d (log scale)")
    ax.set_ylabel("Batched Op Latency (ms, log scale)")
    gpu = data.get("config", {}).get("gpu_name", "B300")
    ax.set_title(f"Ablation 1: Empirical O(d^2) vs. O(d^3) Scaling on {gpu}")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_ablation_staleness(ablation_runs: dict[str, RunData], fig_path: Path) -> bool:
    stale = {k: v for k, v in ablation_runs.items() if k.startswith("ablation_stale_")}
    if not stale:
        return False

    fig, (ax_s, ax_w) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=300)
    styles = [
        ("eigh_t1", "Exact eigh (T=1, zero staleness)", "#B2182B", "--", "s"),
        ("eigh_t10", "Exact eigh (T=10)", "#E69F00", "-.", "^"),
        ("eigh_t50", "Exact eigh (T=50, stale)", "#7570B3", ":", "d"),
        ("fast", "Fast It Cancels (T=1, zero staleness)", "#009E73", "-", "o"),
    ]
    plotted = 0
    for suffix, label, col, ls, mk in styles:
        match = next((r for k, r in stale.items() if k.endswith(suffix)), None)
        if match is None:
            continue
        pts = [p for p in match.eval_points if p["step"] > 0] or match.eval_points
        if not pts:
            continue
        lkey = "ema_val_loss" if match.has_ema() else "val_loss"
        pts = [p for p in pts if lkey in p]
        ax_s.plot([p["step"] for p in pts], [p[lkey] for p in pts], label=label, color=col, linestyle=ls, marker=mk, linewidth=2.2)
        ax_w.plot([p["wall_clock_s"] for p in pts], [p[lkey] for p in pts], label=label, color=col, linestyle=ls, marker=mk, linewidth=2.2)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return False

    ax_s.set_title("Ablation 2: Zero-Staleness Convergence vs. Steps")
    ax_s.set_xlabel("Optimization Step")
    ax_s.set_ylabel("Validation Loss (nats)")
    ax_s.legend(frameon=True, facecolor="white", framealpha=0.92)

    ax_w.set_title("Ablation 2: Pareto Dominance vs. Wall-Clock Time")
    ax_w.set_xlabel("Cumulative Training Wall-Clock Time (s)")
    ax_w.set_ylabel("Validation Loss (nats)")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_ablation_pareto(ablation_runs: dict[str, RunData], fig_path: Path) -> bool:
    pareto = {k: v for k, v in ablation_runs.items() if k.startswith("ablation_pareto_")}
    if not pareto:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5), dpi=300)
    panels = [
        (
            "Pole Count q (k=4, q_ref=25)",
            [("q=2", "q2_k4_r25"), ("q=3", "q3_k4_r25"), ("q=4*", "q4_k4_r25"), ("q=6", "q6_k4_r25")],
        ),
        ("Sketch Rank k (q=4, q_ref=25)", [("k=1", "q4_k1_r25"), ("k=2", "q4_k2_r25"), ("k=4*", "q4_k4_r25"), ("k=8", "q4_k8_r25")]),
        ("Refresh q_ref (q=4, k=4)", [("10", "q4_k4_r10"), ("25*", "q4_k4_r25"), ("50", "q4_k4_r50"), ("100", "q4_k4_r100")]),
    ]
    any_plotted = False
    for ax, (title, tags) in zip(axes, panels):
        xs, losses, lbls = [], [], []
        for lbl, suf in tags:
            match = next((r for k, r in pareto.items() if k.endswith(suf)), None)
            if match is None:
                continue
            vl = match.primary_final_val_loss()
            ms = match.mean_timing("step_total_ms")
            if vl is not None and ms > 0:
                xs.append(ms)
                losses.append(vl)
                lbls.append(lbl)
        if xs:
            any_plotted = True
            ax.plot(xs, losses, color="#0072B2", marker="o", linewidth=2.0, markersize=6)
            for x0, y0, lbl in zip(xs, losses, lbls):
                is_default = lbl.endswith("*")
                ax.annotate(
                    lbl,
                    (x0, y0),
                    textcoords="offset points",
                    xytext=(5, 6),
                    fontsize=8.5,
                    fontweight="bold" if is_default else "normal",
                    color="#D55E00" if is_default else "#222222",
                )
        ax.set_title(title)
        ax.set_xlabel("Mean Step Time (ms)")
        ax.set_ylabel("Final Val Loss (nats)")

    if not any_plotted:
        plt.close(fig)
        return False

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def _fmt(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:{spec}}{suffix}"


def build_comparison_markdown(
    full_runs: dict[str, RunData],
    t1_runs: dict[str, RunData],
) -> tuple[str, list[dict[str, Any]]]:
    ordered = _ordered_runs(full_runs)
    use_ema_target = any(r.has_ema() for r in ordered)

    adamw_run = full_runs.get("adamw")
    muon_run = full_runs.get("muon")

    adamw_target = adamw_run.primary_final_val_loss() if adamw_run else None
    muon_target = muon_run.primary_final_val_loss() if muon_run else None
    t_adamw = (
        float(adamw_run.summary["results"]["train_wall_clock_s"])
        if adamw_run and adamw_run.summary.get("results", {}).get("train_wall_clock_s") is not None
        else None
    )

    rows: list[dict[str, Any]] = []
    for run in ordered:
        res = run.summary.get("results", {})
        raw_vl = run.final_raw_val_loss()
        raw_ppl = math.exp(min(raw_vl, 20.0)) if raw_vl is not None else None
        ema_vl = run.final_ema_val_loss()
        ema_ppl = math.exp(min(ema_vl, 20.0)) if ema_vl is not None else None
        lkey = "ema_val_loss" if run.has_ema() else "val_loss"

        step_ms = run.mean_timing("step_total_ms")
        p50_ms = run.timing_stat("step_total_ms", "p50", step_ms)
        p95_ms = run.timing_stat("step_total_ms", "p95", step_ms)
        jitter = (p95_ms / p50_ms) if p50_ms > 0 else None
        decomp_ms = run.mean_timing("opt_decomp_ms")
        tok_s = run.true_tokens_per_sec()
        tflops = run.true_tflops_per_gpu()
        vram = res.get("peak_vram_allocated_gb")

        loss_at_t_adamw = interpolate_loss_at_x(run.eval_points, t_adamw, "wall_clock_s", loss_key=lkey)
        steps_to_adamw = interpolate_to_target(run.eval_points, adamw_target, "step", loss_key=lkey)
        wall_to_adamw = interpolate_to_target(run.eval_points, adamw_target, "wall_clock_s", loss_key=lkey)
        steps_to_muon = interpolate_to_target(run.eval_points, muon_target, "step", loss_key=lkey)
        wall_to_muon = interpolate_to_target(run.eval_points, muon_target, "wall_clock_s", loss_key=lkey)

        sp_t10 = None
        sp_t1 = None
        if run.family in ("shampoo", "okls", "kfac") and decomp_ms > 0:
            t10_run = full_runs.get(f"{run.family}_eigh")
            if t10_run is not None and t10_run.mean_timing("opt_decomp_ms") > 0:
                sp_t10 = t10_run.mean_timing("opt_decomp_ms") / decomp_ms
            t1_run = t1_runs.get(f"{run.family}_eigh_t1")
            if t1_run is not None and t1_run.mean_timing("opt_decomp_ms") > 0:
                sp_t1 = t1_run.mean_timing("opt_decomp_ms") / decomp_ms

        rows.append(
            {
                "key": run.key,
                "label": run.label,
                "family": run.family,
                "final_val_loss": raw_vl,
                "final_val_ppl": raw_ppl,
                "final_ema_val_loss": ema_vl,
                "final_ema_val_ppl": ema_ppl,
                "ema_loss_at_t_adamw": loss_at_t_adamw,
                "steps_to_adamw_target": steps_to_adamw,
                "wallclock_s_to_adamw_target": wall_to_adamw,
                "steps_to_muon_target": steps_to_muon,
                "wallclock_s_to_muon_target": wall_to_muon,
                "mean_step_ms": step_ms,
                "p50_step_ms": p50_ms,
                "p95_step_ms": p95_ms,
                "jitter_p95_p50": jitter,
                "opt_total_ms": run.mean_timing("opt_total_ms"),
                "opt_decomp_ms": decomp_ms,
                "decomp_speedup_vs_eigh_t10": sp_t10,
                "decomp_speedup_vs_eigh_t1": sp_t1,
                "tokens_per_sec": tok_s,
                "tflops_per_gpu": tflops,
                "peak_vram_gib": float(vram) if vram is not None else None,
                "train_wall_clock_s": float(res.get("train_wall_clock_s", 0.0)),
                "downstream": res.get("downstream") or {},
                "val_pos_buckets": res.get("val_pos_buckets") or {},
            }
        )

    lines: list[str] = ["# 8-GPU B300 5-Way Optimizer Benchmark Comparison", ""]
    metric_tag = "EMA" if use_ema_target else "Raw"
    if adamw_target is not None:
        lines.append(
            f"- **AdamW Target ({metric_tag} Val Loss):** `{adamw_target:.4f}` "
            f"(PPL `{math.exp(min(adamw_target, 20.0)):.2f}`, wall-clock `T_AdamW = {_fmt(t_adamw, '.1f', 's')}`)"
        )
    if muon_target is not None:
        lines.append(
            f"- **Muon Target ({metric_tag} Val Loss):** `{muon_target:.4f}` "
            f"(PPL `{math.exp(min(muon_target, 20.0)):.2f}`)"
        )
    lines.append("")

    # Table 1: Main Convergence & Speed Comparison
    lines.extend(
        [
            "## Main Convergence & Speed Comparison",
            "",
            "| Optimizer | Raw Val Loss (PPL) | EMA Val Loss (PPL) | Loss @ T_AdamW | Steps / Wall(s) to AdamW | Steps / Wall(s) to Muon | Mean Step (ms) | p50 / p95 (Jitter) | Opt Decomp (ms) | vs eigh T=10 | vs eigh T=1 | Throughput (M tok/s) | TF/GPU | Peak VRAM (GiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        raw_str = (
            f"{r['final_val_loss']:.4f} ({r['final_val_ppl']:.2f})"
            if r["final_val_loss"] is not None
            else "—"
        )
        ema_str = (
            f"{r['final_ema_val_loss']:.4f} ({r['final_ema_val_ppl']:.2f})"
            if r["final_ema_val_loss"] is not None
            else "—"
        )
        to_adamw = (
            f"{r['steps_to_adamw_target']:.0f} / {r['wallclock_s_to_adamw_target']:.1f}s"
            if (r["steps_to_adamw_target"] is not None and r["wallclock_s_to_adamw_target"] is not None)
            else "—"
        )
        to_muon = (
            f"{r['steps_to_muon_target']:.0f} / {r['wallclock_s_to_muon_target']:.1f}s"
            if (r["steps_to_muon_target"] is not None and r["wallclock_s_to_muon_target"] is not None)
            else "—"
        )
        jit_str = (
            f"{r['p50_step_ms']:.1f} / {r['p95_step_ms']:.1f} ({r['jitter_p95_p50']:.2f}x)"
            if r["jitter_p95_p50"] is not None
            else "—"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    r["label"],
                    raw_str,
                    ema_str,
                    _fmt(r["ema_loss_at_t_adamw"], ".4f"),
                    to_adamw,
                    to_muon,
                    _fmt(r["mean_step_ms"], ".1f"),
                    jit_str,
                    _fmt(r["opt_decomp_ms"], ".2f"),
                    _fmt(r["decomp_speedup_vs_eigh_t10"], ".2f", "x"),
                    _fmt(r["decomp_speedup_vs_eigh_t1"], ".2f", "x"),
                    _fmt(r["tokens_per_sec"] / 1e6 if r["tokens_per_sec"] else None, ".2f"),
                    _fmt(r["tflops_per_gpu"], ".0f"),
                    _fmt(r["peak_vram_gib"], ".1f"),
                ]
            )
            + " |"
        )

    # Table 2: Steady-State Step Timing Breakdown
    lines.extend(
        [
            "",
            "## Steady-State Step Timing Breakdown (ms/step)",
            "",
            "| Optimizer | Data | Forward | Bwd+AR | AR (Standalone) | Opt Stats | Opt Decomp | Opt Apply | Opt Sync | Opt Aux | EMA | Total Step |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    combined_for_timing = _ordered_runs(full_runs) + [t1_runs[k] for k in sorted(t1_runs)]
    for run in combined_for_timing:
        ar_sa = run.mean_timing("allreduce_standalone_ms", default=float("nan"))
        lines.append(
            "| "
            + " | ".join(
                [
                    run.label,
                    _fmt(run.mean_timing("data_ms"), ".2f"),
                    _fmt(run.mean_timing("fwd_ms"), ".1f"),
                    _fmt(run.mean_timing("bwd_allreduce_ms"), ".1f"),
                    _fmt(ar_sa if math.isfinite(ar_sa) else None, ".2f"),
                    _fmt(run.mean_timing("opt_stats_ms"), ".2f"),
                    _fmt(run.mean_timing("opt_decomp_ms"), ".2f"),
                    _fmt(run.mean_timing("opt_apply_ms"), ".2f"),
                    _fmt(run.mean_timing("opt_sync_ms"), ".2f"),
                    _fmt(run.mean_timing("opt_aux_ms"), ".2f"),
                    _fmt(run.mean_timing("t_ema_ms"), ".2f"),
                    _fmt(run.mean_timing("step_total_ms"), ".1f"),
                ]
            )
            + " |"
        )

    # Table 3: Downstream Evaluations & Position-Bucketed Context Loss (when present)
    has_downstream = any(r["downstream"] or r["val_pos_buckets"] for r in rows)
    if has_downstream:
        lines.extend(
            [
                "",
                "## Downstream Evaluations & Long-Context Loss Breakdown",
                "",
                "| Optimizer | WikiText-103 PPL | LAMBADA Acc | LAMBADA PPL | HellaSwag Acc (Norm) | HellaSwag Acc | Pos [0:256] | Pos [256:512] | Pos [512:1024] | Δ_long |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            ds = r["downstream"]
            pb = r["val_pos_buckets"]
            p0 = pb.get("0:256") if pb.get("0:256") is not None else pb.get("pos_0_256")
            p1 = pb.get("256:512") if pb.get("256:512") is not None else pb.get("pos_256_512")
            p2 = pb.get("512:1024") if pb.get("512:1024") is not None else pb.get("pos_512_1024")
            dlong = pb.get("delta_long")
            if dlong is None and p0 is not None and p2 is not None:
                dlong = float(p0) - float(p2)
            lines.append(
                "| "
                + " | ".join(
                    [
                        r["label"],
                        _fmt(ds.get("wikitext103_ppl"), ".2f"),
                        _fmt(100.0 * ds["lambada_acc"], ".2f", "%") if ds.get("lambada_acc") is not None else "—",
                        _fmt(ds.get("lambada_ppl"), ".2f"),
                        _fmt(100.0 * ds["hellaswag_acc_norm"], ".2f", "%")
                        if ds.get("hellaswag_acc_norm") is not None
                        else "—",
                        _fmt(100.0 * ds["hellaswag_acc"], ".2f", "%")
                        if ds.get("hellaswag_acc") is not None
                        else "—",
                        _fmt(p0, ".4f"),
                        _fmt(p1, ".4f"),
                        _fmt(p2, ".4f"),
                        _fmt(dlong, ".4f"),
                    ]
                )
                + " |"
            )

    lines.append("")
    return "\n".join(lines), rows


def generate_all_reports(
    results_dir: Path,
    include_prefix: str | None = None,
) -> dict[str, Any]:
    _configure_matplotlib()
    full_runs, t1_runs, ablation_runs = load_benchmark_runs(results_dir, include_prefix=include_prefix)
    scaling_json = results_dir / "ablation_dim_scaling.json"
    if not full_runs and not t1_runs and not ablation_runs and not scaling_json.exists():
        raise FileNotFoundError(f"No benchmark summary.json files found under {results_dir}")

    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    if full_runs:
        p1 = fig_dir / "val_loss_vs_steps.png"
        plot_val_loss_vs_steps(full_runs, p1)
        outputs["val_loss_vs_steps"] = p1

        p2 = fig_dir / "val_loss_vs_wallclock.png"
        plot_val_loss_vs_wallclock(full_runs, p2)
        outputs["val_loss_vs_wallclock"] = p2

        p5 = fig_dir / "step_time_jitter_p50_p95.png"
        plot_step_time_jitter(full_runs, t1_runs, p5)
        outputs["step_time_jitter_p50_p95"] = p5

    if full_runs or t1_runs:
        p3 = fig_dir / "step_timing_breakdown.png"
        plot_step_timing_breakdown(full_runs, t1_runs, p3)
        outputs["step_timing_breakdown"] = p3

        p4 = fig_dir / "decomp_speedup_and_throughput.png"
        plot_decomp_speedup_and_throughput(full_runs, t1_runs, p4)
        outputs["decomp_speedup_and_throughput"] = p4

    p6 = fig_dir / "ablation_dim_scaling.png"
    if plot_ablation_dim_scaling(scaling_json, p6):
        outputs["ablation_dim_scaling"] = p6

    p7 = fig_dir / "ablation_staleness.png"
    if plot_ablation_staleness(ablation_runs, p7):
        outputs["ablation_staleness"] = p7

    p8 = fig_dir / "ablation_pareto_q_k_qref.png"
    if plot_ablation_pareto(ablation_runs, p8):
        outputs["ablation_pareto_q_k_qref"] = p8

    md_text, rows = build_comparison_markdown(full_runs, t1_runs)
    md_path = results_dir / "comparison_table.md"
    md_path.write_text(md_text)
    outputs["comparison_table"] = md_path

    return {
        "outputs": {k: str(v) for k, v in outputs.items()},
        "full_run_keys": sorted(full_runs.keys()),
        "profile_t1_keys": sorted(t1_runs.keys()),
        "ablation_keys": sorted(ablation_runs.keys()),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot 8-GPU optimizer benchmark results")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--include-prefix", type=str, default=None)
    args = parser.parse_args(argv)
    report = generate_all_reports(args.results_dir, include_prefix=args.include_prefix)
    print(
        f"Loaded {len(report['full_run_keys'])} full runs, {len(report['profile_t1_keys'])} T=1 profiles, "
        f"and {len(report['ablation_keys'])} ablation runs."
    )
    for name, path in report["outputs"].items():
        print(f"  wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
