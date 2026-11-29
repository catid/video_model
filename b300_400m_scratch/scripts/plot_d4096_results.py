#!/usr/bin/env python3
"""Generate publication-quality d=4096 vs. d=1536 iso-param/iso-time tables and 300-DPI figures.

Reads `<results-dir>/*/summary.json`, `metrics.jsonl`, `arch_summary.json`, `tune_summary.json`,
and the `d=1536` reference runs under `<ref-results-dir>` (default `/home/catid/second/results`:
`full_okls_cans`, `full_muon`, `full_adamw`, `full_okls_fast`, `full_shampoo_fast`, `full_kfac_fast`).

Produces:
  - `<results-dir>/d4096_comparison_table.md`
      Main iso-param (`608M`) & iso-time (`521.8 s`) showdown with direct `Δ vs d=1536 Leader`
      column, Stage-1 `120 s` arch/batch bake-off table, step timing breakdown, and downstream
      generalization table (WikiText-103 PPL, LAMBADA Acc/PPL, HellaSwag Norm, Long-Context Δ).
  - `<results-dir>/figures/d4096_arch_bakeoff.png` (Stage-1 6-preset + batch-size bake-off)
  - `<results-dir>/figures/d4096_val_loss_vs_wallclock.png` (d=4096 vs d=1536 trajectories to 521.8s)
  - `<results-dir>/figures/d4096_vs_d1536_leader.png` (Headline EMA val loss Δ + downstream bars)
  - `<results-dir>/figures/d4096_timing_and_throughput.png` (Stacked step breakdown + harmonic M tok/s)

Uses strict harmonic steady-state throughput (`tokens_per_step / mean_step_s`), avoiding
Jensen's-inequality inflation on periodic-refresh runs.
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

DEFAULT_RESULTS_DIR = Path("/home/catid/second/results_d4096")
DEFAULT_REF_RESULTS_DIR = Path("/home/catid/second/results")
LEADER_WALL_BUDGET_S = 521.8

# Okabe-Ito colorblind-friendly palette
FAMILY_COLORS: dict[str, str] = {
    "adamw": "#222222",
    "muon": "#CC79A7",
    "shampoo": "#0072B2",
    "okls": "#D55E00",
    "kfac": "#009E73",
}

TIMING_COLORS: dict[str, str] = {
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

TIMING_LABELS: dict[str, str] = {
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

PRESET_SHORT_LABELS: dict[str, str] = {
    "530m": "d=1536 L=16 ff=4096",
    "d4096_l4_ff4608_gqa": "A: L=4 GQA ff=4608 (Tied)",
    "d4096_l4_ff5632_gqa_f1536": "B: L=4 GQA ff=5632 (f1536)",
    "d4096_l6_ff2560_gqa_f1536": "C: L=6 GQA ff=2560 (f1536)",
    "d4096_l8_ff2816_ba2048_f1536": "D: L=8 BA2048 ff=2816 (f1536)",
    "d4096_l8_ff2432_ba2048_tied": "D-tied: L=8 BA2048 ff=2432",
    "d4096_l8_ff3584_ba2048_ft1536": "E: L=8 BA2048 ff=3584 (ft1536)",
}

OPT_DISPLAY_LABELS: dict[str, str] = {
    "adamw": "AdamW",
    "muon": "Muon (NS-5)",
    "shampoo_fast": "Shampoo (It Cancels)",
    "shampoo_eigh": "Shampoo (eigh)",
    "okls_fast": "OKLS (It Cancels)",
    "okls_cans": "OKLS (CANS)",
    "okls_eigh": "OKLS (eigh)",
    "kfac_fast": "K-FAC (It Cancels)",
    "kfac_eigh": "K-FAC (eigh)",
}

SHOWDOWN_OPT_ORDER = [
    "adamw",
    "muon",
    "shampoo_fast",
    "okls_cans",
    "okls_fast",
    "kfac_fast",
]

REF_RUN_NAMES = [
    "full_okls_cans",
    "full_muon",
    "full_adamw",
    "full_okls_fast",
    "full_shampoo_fast",
    "full_kfac_fast",
]


@dataclass
class RunData:
    run_name: str
    group: str  # "ref_d1536", "d4096_full", "d4096_alt", "d4096_arch", "d4096_tune"
    family: str
    optimizer: str
    arch_label: str
    summary: dict[str, Any]
    eval_points: list[dict[str, float]]

    @property
    def opt_label(self) -> str:
        return OPT_DISPLAY_LABELS.get(self.optimizer, self.optimizer)

    @property
    def label(self) -> str:
        if self.group == "ref_d1536":
            tag = " [Leader]" if self.run_name == "full_okls_cans" else ""
            return f"Ref d=1536: {self.opt_label}{tag}"
        if self.group == "d4096_alt":
            return f"d=4096 Alt ({self.arch_short}): {self.opt_label}"
        if self.group == "d4096_full":
            return f"d=4096 ({self.arch_short}): {self.opt_label}"
        return f"{self.arch_short} [{self.opt_label}]"

    @property
    def arch_short(self) -> str:
        mc = self.summary.get("model_config", {})
        if self.arch_label in PRESET_SHORT_LABELS:
            return PRESET_SHORT_LABELS[self.arch_label]
        d = mc.get("d_model")
        nl = mc.get("n_layers")
        ff = mc.get("d_ff")
        if d and nl and ff:
            return f"d={d} L={nl} ff={ff}"
        return self.arch_label

    def total_params(self) -> int | None:
        mp = self.summary.get("model_params", {})
        val = mp.get("total")
        return int(val) if val is not None else None

    def non_emb_params(self) -> int | None:
        mp = self.summary.get("model_params", {})
        val = mp.get("non_embedding")
        return int(val) if val is not None else None

    def steps(self) -> int:
        tc = self.summary.get("training_config", {})
        return int(tc.get("steps", 0) or 0)

    def tokens_per_step(self) -> int:
        tc = self.summary.get("training_config", {})
        val = tc.get("tokens_per_step")
        if val is not None and int(val) > 0:
            return int(val)
        mbs = int(tc.get("micro_batch_size", 64) or 64)
        ga = int(tc.get("grad_accum", 1) or 1)
        sl = int(tc.get("seq_len", 1024) or 1024)
        ws = int(self.summary.get("env", {}).get("world_size", 8) or 8)
        return mbs * ga * sl * ws

    def total_tokens(self) -> int:
        tc = self.summary.get("training_config", {})
        if tc.get("total_tokens") is not None:
            return int(tc["total_tokens"])
        return self.steps() * self.tokens_per_step()

    def train_wall_clock_s(self) -> float:
        res = self.summary.get("results", {})
        val = res.get("train_wall_clock_s")
        return float(val) if (val is not None and math.isfinite(float(val))) else 0.0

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

        Avoids Jensen's-inequality inflation on periodic-refresh/spike runs.
        """
        step_ms = self.mean_timing("step_total_ms")
        tps = self.tokens_per_step()
        if tps > 0 and step_ms > 0:
            return float(tps) / (step_ms / 1000.0)
        return self.mean_timing("tokens_per_sec")

    def true_tflops_per_gpu(self) -> float:
        """Steady-state TFLOP/s/GPU scaled consistently with harmonic throughput."""
        raw_tflops = self.mean_timing("tflops_per_gpu")
        raw_tok_s = self.mean_timing("tokens_per_sec")
        true_tok_s = self.true_tokens_per_sec()
        if raw_tflops > 0 and raw_tok_s > 0 and true_tok_s > 0:
            return raw_tflops * (true_tok_s / raw_tok_s)
        # Fallback analytical formula matching train.py
        ne = self.non_emb_params()
        ws = int(self.summary.get("env", {}).get("world_size", 8) or 8)
        if ne and true_tok_s > 0 and ws > 0:
            return (6.0 * float(ne) * true_tok_s / float(ws)) / 1e12
        return raw_tflops

    def has_ema(self) -> bool:
        if self.final_ema_val_loss() is not None:
            return True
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

    def primary_val_loss(self) -> float | None:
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


def _infer_arch_preset(run_name: str, summary: dict[str, Any]) -> str:
    mc = summary.get("model_config", {})
    if isinstance(mc, dict) and mc.get("preset"):
        return str(mc["preset"])
    for preset in PRESET_SHORT_LABELS:
        if preset != "530m" and preset in run_name:
            return preset
    d = mc.get("d_model")
    nl = mc.get("n_layers")
    ff = mc.get("d_ff")
    tied = mc.get("tie_embeddings")
    d_emb = mc.get("d_emb")
    if d == 1536 and nl == 16 and ff == 4096:
        return "530m"
    if d == 4096:
        if nl == 4 and ff == 4608:
            return "d4096_l4_ff4608_gqa"
        if nl == 4 and ff == 5632:
            return "d4096_l4_ff5632_gqa_f1536"
        if nl == 6 and ff == 2560:
            return "d4096_l6_ff2560_gqa_f1536"
        if nl == 8 and ff == 2816:
            return "d4096_l8_ff2816_ba2048_f1536"
        if nl == 8 and ff == 2432:
            return "d4096_l8_ff2432_ba2048_tied"
        if nl == 8 and ff == 3584 and d_emb == 1536 and tied:
            return "d4096_l8_ff3584_ba2048_ft1536"
        if nl and ff:
            return f"d4096_l{nl}_ff{ff}"
    return "unknown"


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
    ppl_f = (
        float(ppl_raw)
        if (ppl_raw is not None and math.isfinite(float(ppl_raw)))
        else math.exp(min(vl_f, 20.0))
    )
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


def _load_run_dir(run_dir: Path, group: str) -> RunData | None:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[warn] Skipping corrupt/unreadable {summary_path}: {exc}", file=sys.stderr)
        return None
    opt = str(summary.get("optimizer", run_dir.name)).lower()
    return RunData(
        run_name=run_dir.name,
        group=group,
        family=classify_family(opt),
        optimizer=opt,
        arch_label=_infer_arch_preset(run_dir.name, summary),
        summary=summary,
        eval_points=_load_eval_points(run_dir, summary),
    )


def load_study_runs(
    results_dir: Path,
    ref_results_dir: Path | None = DEFAULT_REF_RESULTS_DIR,
) -> dict[str, list[RunData]]:
    """Load d=4096 study runs (arch, tune, full, alt) and d=1536 reference baselines."""
    groups: dict[str, list[RunData]] = {
        "ref_d1536": [],
        "d4096_arch": [],
        "d4096_tune": [],
        "d4096_full": [],
        "d4096_alt": [],
    }

    if ref_results_dir is not None and ref_results_dir.exists():
        for rname in REF_RUN_NAMES:
            run = _load_run_dir(ref_results_dir / rname, "ref_d1536")
            if run is not None:
                groups["ref_d1536"].append(run)

    if results_dir.exists():
        for summary_path in sorted(results_dir.glob("*/summary.json")):
            rdir = summary_path.parent
            rn = rdir.name
            if rn.startswith("calib_"):
                continue
            if rn.startswith("d4096_full_"):
                grp = "d4096_full"
            elif rn.startswith("d4096_alt_"):
                grp = "d4096_alt"
            elif rn.startswith("arch_"):
                grp = "d4096_arch"
            elif rn.startswith(("tune_", "tune2c_", "sweep_")):
                grp = "d4096_tune"
            else:
                grp = "d4096_full"
            run = _load_run_dir(rdir, grp)
            if run is not None:
                groups[grp].append(run)

    return groups


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.2,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def _fmt(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:{spec}}{suffix}"


def _sort_showdown_runs(runs: list[RunData]) -> list[RunData]:
    def _key(r: RunData) -> tuple[int, str]:
        idx = SHOWDOWN_OPT_ORDER.index(r.optimizer) if r.optimizer in SHOWDOWN_OPT_ORDER else 99
        return (idx, r.run_name)

    return sorted(runs, key=_key)


def _get_leader_run(ref_runs: list[RunData]) -> RunData | None:
    for r in ref_runs:
        if r.run_name == "full_okls_cans":
            return r
    scored = [(r.primary_val_loss(), r) for r in ref_runs if r.primary_val_loss() is not None]
    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    return scored[0][1]


def plot_arch_bakeoff(arch_runs: list[RunData], fig_path: Path) -> bool:
    """Plot Stage-1 120s iso-time architecture & batch-size bake-off."""
    if not arch_runs:
        return False

    bs64_muon = [r for r in arch_runs if r.optimizer == "muon" and r.tokens_per_step() >= 400_000]
    bs64_okls = [r for r in arch_runs if r.optimizer == "okls_fast" and r.tokens_per_step() >= 400_000]
    bs32_runs = [r for r in arch_runs if r.tokens_per_step() < 400_000]

    # Sort Stage 1A architectures by best loss (lowest at top)
    if not bs64_muon:
        bs64_muon = [r for r in arch_runs if r.tokens_per_step() >= 400_000] or arch_runs
    bs64_muon = sorted(
        bs64_muon,
        key=lambda r: r.primary_val_loss() if r.primary_val_loss() is not None else 1e9,
    )

    has_right = bool(bs32_runs)
    if has_right:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    else:
        fig, ax_l = plt.subplots(figsize=(9.6, 5.2), dpi=300)
        ax_r = None

    okls_by_arch = {r.arch_label: r for r in bs64_okls}
    y = np.arange(len(bs64_muon))
    h = 0.35 if okls_by_arch else 0.56

    muon_losses = [r.primary_val_loss() or float("nan") for r in bs64_muon]
    valid_vals = [v for v in muon_losses if math.isfinite(v)]

    bars_m = ax_l.barh(
        y - (h / 2 if okls_by_arch else 0.0),
        muon_losses,
        height=h,
        color=FAMILY_COLORS["muon"],
        label="Muon (524K tok/step, 120s)",
        edgecolor="white",
    )
    for idx, (r, v) in enumerate(zip(bs64_muon, muon_losses)):
        if math.isfinite(v):
            pm = f"{r.total_params() / 1e6:.0f}M" if r.total_params() else "?"
            ax_l.text(
                v + 0.008,
                idx - (h / 2 if okls_by_arch else 0.0),
                f"{v:.4f} ({pm}, {r.total_tokens()/1e6:.0f}M tok)",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold" if idx == 0 else "normal",
            )

    if okls_by_arch:
        okls_ys, okls_vs = [], []
        for idx, r in enumerate(bs64_muon):
            match = okls_by_arch.get(r.arch_label)
            if match is not None and match.primary_val_loss() is not None:
                v = float(match.primary_val_loss())
                okls_ys.append(idx + h / 2)
                okls_vs.append(v)
                valid_vals.append(v)
        if okls_ys:
            ax_l.barh(
                okls_ys,
                okls_vs,
                height=h,
                color=FAMILY_COLORS["okls"],
                label="OKLS It Cancels (524K, 120s)",
                edgecolor="white",
            )
            for y0, v in zip(okls_ys, okls_vs):
                ax_l.text(v + 0.008, y0, f"{v:.4f}", va="center", ha="left", fontsize=8.2, color="#A84300")

    ax_l.set_yticks(y)
    ax_l.set_yticklabels([r.arch_short for r in bs64_muon])
    ax_l.invert_yaxis()
    if valid_vals:
        lo = min(valid_vals)
        hi = max(valid_vals)
        span = max(0.08, hi - lo)
        ax_l.set_xlim(max(0.0, lo - span * 0.25), hi + span * 0.95)
    ax_l.set_xlabel("120 s Iso-Time Validation Loss (EMA, lower is better)")
    ax_l.set_title("Stage 1A/1B: 608M d=4096 Architecture Bake-Off (120 s)")
    ax_l.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    if ax_r is not None:
        # Compare Winner #1 at bs=64 (524K) vs bs=32 (262K) per optimizer
        target_arch = bs32_runs[0].arch_label
        opts = sorted({r.optimizer for r in bs32_runs})
        bs64_map = {
            r.optimizer: r
            for r in arch_runs
            if r.arch_label == target_arch and r.tokens_per_step() >= 400_000
        }
        bs32_map = {r.optimizer: r for r in bs32_runs}
        x = np.arange(len(opts))
        w = 0.34
        v64 = [bs64_map[o].primary_val_loss() if o in bs64_map else float("nan") for o in opts]
        v32 = [bs32_map[o].primary_val_loss() if o in bs32_map else float("nan") for o in opts]
        ax_r.bar(x - w / 2, v64, width=w, color="#4C72B0", label="bs=64 (524K tok/step)")
        ax_r.bar(x + w / 2, v32, width=w, color="#009E73", label="bs=32 (262K tok/step)")
        rvals = [v for v in v64 + v32 if v is not None and math.isfinite(v)]
        for xi, (a, b) in enumerate(zip(v64, v32)):
            if a is not None and math.isfinite(a):
                ax_r.text(xi - w / 2, a + 0.004, f"{a:.4f}", ha="center", va="bottom", fontsize=8.3)
            if b is not None and math.isfinite(b):
                ax_r.text(xi + w / 2, b + 0.004, f"{b:.4f}", ha="center", va="bottom", fontsize=8.3)
        if rvals:
            rlo, rhi = min(rvals), max(rvals)
            rspan = max(0.06, rhi - rlo)
            ax_r.set_ylim(max(0.0, rlo - rspan * 0.4), rhi + rspan * 0.55)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels([OPT_DISPLAY_LABELS.get(o, o) for o in opts])
        ax_r.set_ylabel("120 s Iso-Time Validation Loss (EMA)")
        arch_disp = PRESET_SHORT_LABELS.get(target_arch, target_arch)
        ax_r.set_title(f"Stage 1C: Batch-Size Bake-Off\n({arch_disp})")
        ax_r.legend(frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_val_loss_vs_wallclock(
    d4096_full: list[RunData],
    d4096_alt: list[RunData],
    ref_runs: list[RunData],
    fig_path: Path,
) -> bool:
    """Plot validation loss trajectories vs. training wall-clock time (0 -> 521.8s)."""
    if not d4096_full and not d4096_alt:
        return False

    fig, ax = plt.subplots(figsize=(10.6, 5.8), dpi=300)

    # Plot d=1536 reference baselines as clean dashed/dotted reference curves
    ref_highlight = {"full_okls_cans", "full_muon", "full_adamw"}
    for r in ref_runs:
        if r.run_name not in ref_highlight:
            continue
        pts = [p for p in r.eval_points if p["step"] > 0]
        if not pts:
            continue
        lkey = "ema_val_loss" if r.has_ema() else "val_loss"
        epts = [p for p in pts if lkey in p]
        if not epts:
            continue
        col = FAMILY_COLORS.get(r.family, "#666666")
        ls = "--" if r.run_name == "full_okls_cans" else ":"
        lw = 2.2 if r.run_name == "full_okls_cans" else 1.6
        ax.plot(
            [p["wall_clock_s"] for p in epts],
            [p[lkey] for p in epts],
            label=r.label,
            color=col,
            linestyle=ls,
            linewidth=lw,
            alpha=0.72,
        )

    # Plot d=4096 Stage-3 full runs as solid curves
    for r in _sort_showdown_runs(d4096_full):
        pts = [p for p in r.eval_points if p["step"] > 0]
        if not pts:
            continue
        lkey = "ema_val_loss" if r.has_ema() else "val_loss"
        epts = [p for p in pts if lkey in p]
        if not epts:
            continue
        col = FAMILY_COLORS.get(r.family, "#333333")
        mk = "^" if r.optimizer == "okls_cans" else "o"
        ls = "-." if r.optimizer == "okls_cans" else "-"
        ax.plot(
            [p["wall_clock_s"] for p in epts],
            [p[lkey] for p in epts],
            label=r.label,
            color=col,
            linestyle=ls,
            linewidth=2.4,
            marker=mk,
            markersize=4.2,
        )

    for r in _sort_showdown_runs(d4096_alt):
        pts = [p for p in r.eval_points if p["step"] > 0]
        if not pts:
            continue
        lkey = "ema_val_loss" if r.has_ema() else "val_loss"
        epts = [p for p in pts if lkey in p]
        if not epts:
            continue
        col = FAMILY_COLORS.get(r.family, "#333333")
        mk = "d" if r.optimizer == "okls_cans" else "s"
        ls = (0, (2, 1, 1, 1)) if r.optimizer == "okls_cans" else (0, (5, 2, 1, 2))
        ax.plot(
            [p["wall_clock_s"] for p in epts],
            [p[lkey] for p in epts],
            label=r.label,
            color=col,
            linestyle=ls,
            linewidth=1.9,
            marker=mk,
            markersize=3.8,
            alpha=0.88,
        )

    leader = _get_leader_run(ref_runs)
    if leader is not None and leader.primary_val_loss() is not None:
        lv = float(leader.primary_val_loss())
        lw_s = leader.train_wall_clock_s() or LEADER_WALL_BUDGET_S
        ax.axhline(
            lv,
            color="#B2182B",
            linestyle=":",
            linewidth=1.3,
            alpha=0.8,
            label=f"d=1536 Leader target ({lv:.4f})",
        )
        ax.axvline(
            lw_s,
            color="#444444",
            linestyle="-.",
            linewidth=1.1,
            alpha=0.55,
        )

    ax.set_title("Iso-Param (608M) & Iso-Time (521.8 s): d=4096 vs. d=1536 Validation Loss")
    ax.set_xlabel("Cumulative Training Wall-Clock Time (seconds, eval excluded)")
    ax.set_ylabel("Held-Out Cross-Entropy Loss (EMA, nats)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_vs_d1536_leader(
    d4096_full: list[RunData],
    d4096_alt: list[RunData],
    ref_runs: list[RunData],
    fig_path: Path,
) -> bool:
    """2-panel headline comparison: Final EMA Val Loss (Δ vs 3.0725) + Downstream metrics."""
    leader = _get_leader_run(ref_runs)
    entries = []
    if leader is not None:
        entries.append(leader)
    for r in ref_runs:
        if r.run_name in ("full_muon", "full_adamw") and r is not leader:
            entries.append(r)
    entries.extend(_sort_showdown_runs(d4096_full))
    entries.extend(_sort_showdown_runs(d4096_alt))
    entries = [r for r in entries if r.primary_val_loss() is not None]
    if not entries:
        return False

    has_ds = any(bool(r.summary.get("results", {}).get("downstream")) for r in entries)
    if has_ds:
        fig, (ax_l, ax_r) = plt.subplots(
            1, 2, figsize=(14.4, max(5.2, 0.50 * len(entries) + 1.8)), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]}
        )
    else:
        fig, ax_l = plt.subplots(figsize=(10.2, max(4.8, 0.50 * len(entries) + 1.6)), dpi=300)
        ax_r = None

    leader_loss = leader.primary_val_loss() if leader is not None else None
    y = np.arange(len(entries))
    vals = [float(r.primary_val_loss()) for r in entries]
    colors = []
    hatches = []
    for r in entries:
        colors.append(FAMILY_COLORS.get(r.family, "#555555"))
        hatches.append("//" if r.group == "ref_d1536" else (".." if r.group == "d4096_alt" else ""))

    bars = ax_l.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=0.5)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)

    if leader_loss is not None:
        ax_l.axvline(leader_loss, color="#B2182B", linestyle="--", linewidth=1.3, alpha=0.8)

    lo, hi = min(vals), max(vals)
    span = max(0.08, hi - lo)
    for idx, (r, v) in enumerate(zip(entries, vals)):
        if leader_loss is not None and r is not leader:
            delta = v - leader_loss
            d_str = f" ({delta:+.4f})"
            tcol = "#1B7837" if delta < 0 else "#444444"
        else:
            d_str = " (Leader)" if r is leader else ""
            tcol = "#B2182B" if r is leader else "#222222"
        ax_l.text(
            v + span * 0.03,
            idx,
            f"{v:.4f}{d_str}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if (leader_loss is not None and v <= leader_loss) else "normal",
            color=tcol,
        )

    ax_l.set_yticks(y)
    ax_l.set_yticklabels([r.label for r in entries])
    ax_l.invert_yaxis()
    ax_l.set_xlim(max(0.0, lo - span * 0.25), hi + span * 0.72)
    ax_l.set_xlabel("Final Validation Loss (EMA, nats — lower is better)")
    ax_l.set_title("Iso-Param (608M) & Iso-Time (521.8 s): Loss vs. d=1536 Leader")

    if ax_r is not None:
        ds_entries = [r for r in entries if r.summary.get("results", {}).get("downstream")]
        y2 = np.arange(len(ds_entries))
        lam = [100.0 * float(r.summary["results"]["downstream"].get("lambada_acc", 0.0)) for r in ds_entries]
        hs = [100.0 * float(r.summary["results"]["downstream"].get("hellaswag_acc_norm", 0.0)) for r in ds_entries]
        wt = [float(r.summary["results"]["downstream"].get("wikitext103_ppl", float("nan"))) for r in ds_entries]

        h2 = 0.36
        ax_r.barh(y2 - h2 / 2, lam, height=h2, color="#0072B2", label="LAMBADA Acc (%)")
        ax_r.barh(y2 + h2 / 2, hs, height=h2, color="#009E73", label="HellaSwag Norm (%)")
        xmax2 = max(max(lam, default=30.0), max(hs, default=30.0), 10.0)
        for idx, (la, hn, wp) in enumerate(zip(lam, hs, wt)):
            wt_s = f" | WT103={wp:.1f}" if math.isfinite(wp) else ""
            ax_r.text(
                max(la, hn) + xmax2 * 0.02,
                idx,
                f"LAM={la:.1f}%, HS={hn:.1f}%{wt_s}",
                va="center",
                ha="left",
                fontsize=7.9,
            )
        ax_r.set_yticks(y2)
        ax_r.set_yticklabels([r.label for r in ds_entries])
        ax_r.invert_yaxis()
        ax_r.set_xlim(0.0, xmax2 * 1.80)
        ax_r.set_xlabel("Zero-Shot Accuracy (%, higher is better)")
        ax_r.set_title("Downstream Generalization (LAMBADA, HellaSwag & WikiText-103)")
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=2,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
        )

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_timing_and_throughput(
    d4096_full: list[RunData],
    d4096_alt: list[RunData],
    ref_runs: list[RunData],
    fig_path: Path,
) -> bool:
    """2-panel systems chart: stacked step_total_ms breakdown + harmonic M tok/s & total B tokens."""
    leader = _get_leader_run(ref_runs)
    entries = []
    if leader is not None:
        entries.append(leader)
    for r in ref_runs:
        if r.run_name in ("full_muon", "full_adamw") and r is not leader:
            entries.append(r)
    entries.extend(_sort_showdown_runs(d4096_full))
    entries.extend(_sort_showdown_runs(d4096_alt))
    if not entries:
        return False

    fig_h = max(5.2, 0.52 * len(entries) + 1.8)
    fig, (ax_t, ax_thr) = plt.subplots(1, 2, figsize=(14.6, fig_h), dpi=300)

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
    raw_mat = np.array([[max(0.0, e.mean_timing(c)) for c in components] for e in entries], dtype=np.float64)
    true_tot = np.array([max(0.0, e.mean_timing("step_total_ms")) for e in entries], dtype=np.float64)
    row_sums = raw_mat.sum(axis=1)
    plot_mat = raw_mat.copy()
    for i in range(len(entries)):
        if true_tot[i] > 0 and row_sums[i] > true_tot[i]:
            plot_mat[i] *= true_tot[i] / row_sums[i]
        elif true_tot[i] <= 0:
            true_tot[i] = row_sums[i]

    y = np.arange(len(entries))
    left = np.zeros(len(entries), dtype=np.float64)
    for ci, comp in enumerate(components):
        vals = plot_mat[:, ci]
        ax_t.barh(
            y,
            vals,
            left=left,
            height=0.60,
            color=TIMING_COLORS[comp],
            label=TIMING_LABELS[comp],
            edgecolor="white",
            linewidth=0.35,
        )
        left += vals

    xmax_t = max(float(true_tot.max()), 1.0)
    for idx, (e, tot) in enumerate(zip(entries, true_tot)):
        dec = e.mean_timing("opt_decomp_ms")
        ax_t.text(
            max(tot, left[idx]) + xmax_t * 0.015,
            idx,
            f"{tot:.1f}ms (dec={dec:.1f})",
            va="center",
            ha="left",
            fontsize=8.1,
        )
    ax_t.set_yticks(y)
    ax_t.set_yticklabels([e.label for e in entries])
    ax_t.invert_yaxis()
    ax_t.set_xlim(0.0, xmax_t * 1.44)
    ax_t.set_xlabel("Steady-State Step Time (ms)")
    ax_t.set_title("8-GPU B300 Step Timing Breakdown")
    ax_t.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.6,
    )

    # Right panel: True harmonic 8-GPU throughput (M tok/s) + total B tokens delivered in 521.8s
    thr_vals = [max(0.0, e.true_tokens_per_sec() / 1e6) for e in entries]
    bar_cols = [FAMILY_COLORS.get(e.family, "#555555") for e in entries]
    hatches = ["//" if e.group == "ref_d1536" else (".." if e.group == "d4096_alt" else "") for e in entries]
    bars = ax_thr.barh(y, thr_vals, height=0.60, color=bar_cols, edgecolor="white", linewidth=0.5)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)

    ref_thr = leader.true_tokens_per_sec() / 1e6 if leader is not None else 0.0
    if ref_thr > 0:
        ax_thr.axvline(ref_thr, color="#B2182B", linestyle="--", linewidth=1.2, alpha=0.8)

    xmax_thr = max(thr_vals, default=1.0) or 1.0
    for idx, (e, v) in enumerate(zip(entries, thr_vals)):
        btok = e.total_tokens() / 1e9
        ratio = f" [{v / ref_thr:.2f}x]" if ref_thr > 0 else ""
        ax_thr.text(
            v + xmax_thr * 0.015,
            idx,
            f"{v:.2f}M/s ({btok:.2f}B tok){ratio}",
            va="center",
            ha="left",
            fontsize=8.1,
            fontweight="bold" if (e.group != "ref_d1536" and v > ref_thr) else "normal",
        )
    ax_thr.set_yticks(y)
    ax_thr.set_yticklabels(["" for _ in entries])
    ax_thr.invert_yaxis()
    ax_thr.set_xlim(0.0, xmax_thr * 1.56)
    ax_thr.set_xlabel("Harmonic 8-GPU Throughput (M tokens / sec)")
    ax_thr.set_title("True Steady-State Throughput & Tokens Delivered in 521.8 s")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def build_comparison_markdown(
    groups: dict[str, list[RunData]],
    arch_summary: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    ref_runs = groups["ref_d1536"]
    d4096_full = _sort_showdown_runs(groups["d4096_full"])
    d4096_alt = _sort_showdown_runs(groups["d4096_alt"])
    d4096_arch = groups["d4096_arch"]

    leader = _get_leader_run(ref_runs)
    leader_ema = leader.primary_val_loss() if leader is not None else None
    leader_wall = leader.train_wall_clock_s() if leader is not None else LEADER_WALL_BUDGET_S

    showdown_runs: list[RunData] = []
    if leader is not None:
        showdown_runs.append(leader)
    for r in ref_runs:
        if r is not leader:
            showdown_runs.append(r)
    showdown_runs.extend(d4096_full)
    showdown_runs.extend(d4096_alt)

    best_d4096 = None
    best_d4096_loss = float("inf")
    for r in d4096_full + d4096_alt:
        v = r.primary_val_loss()
        if v is not None and v < best_d4096_loss:
            best_d4096_loss = v
            best_d4096 = r

    lines: list[str] = [
        "# 8× B300 `d=4096` vs. `d=1536` Iso-Parameter (`608M`) & Iso-Time (`521.8 s`) Comparison",
        "",
    ]
    if leader is not None and leader_ema is not None:
        lp = leader.total_params()
        lp_s = f"{lp / 1e6:.1f}M" if lp else "607.6M"
        lines.append(
            f"- **Current `d=1536` Leader (`{leader.run_name}`):** EMA Val Loss **`{leader_ema:.4f}`** "
            f"(PPL `{math.exp(min(leader_ema, 20.0)):.2f}`), `{lp_s}` params, "
            f"`{leader.steps():,}` steps = `{leader.total_tokens()/1e9:.3f}B` tokens in **`{leader_wall:.1f}s`**"
        )
    if best_d4096 is not None and best_d4096.primary_val_loss() is not None:
        bv = float(best_d4096.primary_val_loss())
        bp = best_d4096.total_params()
        bp_s = f"{bp / 1e6:.1f}M" if bp else "~608M"
        delta_s = (
            f" (**`{bv - leader_ema:+.4f}` nats vs. Leader**)"
            if leader_ema is not None
            else ""
        )
        lines.append(
            f"- **Best `d=4096` Contender (`{best_d4096.run_name}`):** EMA Val Loss **`{bv:.4f}`** "
            f"(PPL `{math.exp(min(bv, 20.0)):.2f}`){delta_s}, `{bp_s}` params, "
            f"`{best_d4096.steps():,}` steps = `{best_d4096.total_tokens()/1e9:.3f}B` tokens in **`{best_d4096.train_wall_clock_s():.1f}s`**"
        )
    if arch_summary and arch_summary.get("winner_arch"):
        lines.append(
            f"- **Stage-1 Winners:** Winner #1 = `{arch_summary['winner_arch']}`, "
            f"Runner-Up #2 = `{arch_summary.get('runner_up_arch', '—')}`, "
            f"Winning Micro-Batch = `{arch_summary.get('winning_micro_batch_size', 64)}/GPU`"
        )
    lines.append("")

    # Table 1: Main Iso-Param & Iso-Time Showdown
    lines.extend(
        [
            "## Main Iso-Parameter (`608M`) & Iso-Time (`521.8 s`) Showdown",
            "",
            "| Run / Architecture | Params (M) | Batch (K tok) | Steps / Tokens (B) | Wall (s) | Raw Val Loss (PPL) | EMA Val Loss (PPL) | Δ vs d=1536 Leader | Mean Step (ms) | p50 / p95 (Jitter) | Opt Decomp (ms) | Throughput (M tok/s) | TF/GPU | Peak VRAM (GiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    rows: list[dict[str, Any]] = []
    for r in showdown_runs:
        res = r.summary.get("results", {})
        raw_vl = r.final_raw_val_loss()
        raw_ppl = math.exp(min(raw_vl, 20.0)) if raw_vl is not None else None
        ema_vl = r.final_ema_val_loss()
        ema_ppl = math.exp(min(ema_vl, 20.0)) if ema_vl is not None else None
        prim = r.primary_val_loss()
        delta = (prim - leader_ema) if (prim is not None and leader_ema is not None) else None

        step_ms = r.mean_timing("step_total_ms")
        p50_ms = r.timing_stat("step_total_ms", "p50", step_ms)
        p95_ms = r.timing_stat("step_total_ms", "p95", step_ms)
        jitter = (p95_ms / p50_ms) if p50_ms > 0 else None
        decomp_ms = r.mean_timing("opt_decomp_ms")
        tok_s = r.true_tokens_per_sec()
        tflops = r.true_tflops_per_gpu()
        vram = res.get("peak_vram_allocated_gb")
        params_m = (r.total_params() / 1e6) if r.total_params() is not None else None

        rows.append(
            {
                "run_name": r.run_name,
                "group": r.group,
                "label": r.label,
                "optimizer": r.optimizer,
                "arch": r.arch_label,
                "params_m": params_m,
                "steps": r.steps(),
                "total_tokens": r.total_tokens(),
                "wall_s": r.train_wall_clock_s(),
                "final_val_loss": raw_vl,
                "final_ema_val_loss": ema_vl,
                "delta_vs_leader": delta,
                "mean_step_ms": step_ms,
                "opt_decomp_ms": decomp_ms,
                "tokens_per_sec": tok_s,
                "tflops_per_gpu": tflops,
                "peak_vram_gib": float(vram) if vram is not None else None,
                "downstream": res.get("downstream") or {},
                "val_pos_buckets": res.get("val_pos_buckets") or {},
            }
        )

        raw_str = f"{raw_vl:.4f} ({raw_ppl:.2f})" if (raw_vl is not None and raw_ppl is not None) else "—"
        ema_str = f"{ema_vl:.4f} ({ema_ppl:.2f})" if (ema_vl is not None and ema_ppl is not None) else "—"
        delta_str = f"{delta:+.4f}" if (delta is not None and math.isfinite(delta)) else "—"
        jit_str = f"{p50_ms:.1f} / {p95_ms:.1f} ({jitter:.2f}x)" if jitter is not None else "—"
        st_tok_str = f"{r.steps():,} / {r.total_tokens() / 1e9:.3f}B"
        lines.append(
            "| "
            + " | ".join(
                [
                    r.label,
                    _fmt(params_m, ".1f"),
                    f"{r.tokens_per_step() / 1024:.0f}K",
                    st_tok_str,
                    _fmt(r.train_wall_clock_s(), ".1f"),
                    raw_str,
                    ema_str,
                    delta_str,
                    _fmt(step_ms, ".1f"),
                    jit_str,
                    _fmt(decomp_ms, ".2f"),
                    _fmt(tok_s / 1e6 if tok_s > 0 else None, ".2f"),
                    _fmt(tflops if tflops > 0 else None, ".0f"),
                    _fmt(float(vram) if vram is not None else None, ".1f"),
                ]
            )
            + " |"
        )

    # Table 2: Stage-1 Architecture & Batch-Size Bake-Off
    if d4096_arch:
        lines.extend(
            [
                "",
                "## Stage 1: `120 s` Iso-Time Architecture & Batch-Size Bake-Off",
                "",
                "| Run | Architecture | Optimizer | Params (M) | Batch | Steps / Tokens (M) | Wall (s) | Raw Val Loss | EMA Val Loss | Mean Step (ms) | Throughput (M tok/s) | Peak VRAM (GiB) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        arch_sorted = sorted(
            d4096_arch,
            key=lambda r: r.primary_val_loss() if r.primary_val_loss() is not None else 1e9,
        )
        for r in arch_sorted:
            res = r.summary.get("results", {})
            vram = res.get("peak_vram_allocated_gb")
            pm = (r.total_params() / 1e6) if r.total_params() is not None else None
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{r.run_name}`",
                        r.arch_short,
                        r.opt_label,
                        _fmt(pm, ".1f"),
                        f"{r.tokens_per_step() / 1024:.0f}K",
                        f"{r.steps():,} / {r.total_tokens()/1e6:.1f}M",
                        _fmt(r.train_wall_clock_s(), ".1f"),
                        _fmt(r.final_raw_val_loss(), ".4f"),
                        _fmt(r.final_ema_val_loss(), ".4f"),
                        _fmt(r.mean_timing("step_total_ms"), ".1f"),
                        _fmt(r.true_tokens_per_sec() / 1e6, ".2f"),
                        _fmt(float(vram) if vram is not None else None, ".1f"),
                    ]
                )
                + " |"
            )

    # Table 3: Step Timing Breakdown
    if showdown_runs:
        lines.extend(
            [
                "",
                "## Steady-State Step Timing Breakdown (ms/step)",
                "",
                "| Run / Architecture | Data | Forward | Bwd+AR | AR (Standalone) | Opt Stats | Opt Decomp | Opt Apply | Opt Sync | Opt Aux | EMA | Total Step |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in showdown_runs:
            ar_sa = r.mean_timing("allreduce_standalone_ms", default=float("nan"))
            lines.append(
                "| "
                + " | ".join(
                    [
                        r.label,
                        _fmt(r.mean_timing("data_ms"), ".2f"),
                        _fmt(r.mean_timing("fwd_ms"), ".1f"),
                        _fmt(r.mean_timing("bwd_allreduce_ms"), ".1f"),
                        _fmt(ar_sa if math.isfinite(ar_sa) else None, ".2f"),
                        _fmt(r.mean_timing("opt_stats_ms"), ".2f"),
                        _fmt(r.mean_timing("opt_decomp_ms"), ".2f"),
                        _fmt(r.mean_timing("opt_apply_ms"), ".2f"),
                        _fmt(r.mean_timing("opt_sync_ms"), ".2f"),
                        _fmt(r.mean_timing("opt_aux_ms"), ".2f"),
                        _fmt(r.mean_timing("t_ema_ms"), ".2f"),
                        _fmt(r.mean_timing("step_total_ms"), ".1f"),
                    ]
                )
                + " |"
            )

    # Table 4: Downstream Evaluations & Long-Context Loss Breakdown
    has_ds = any(r["downstream"] or r["val_pos_buckets"] for r in rows)
    if has_ds:
        lines.extend(
            [
                "",
                "## Downstream Evaluations & Long-Context Loss Breakdown",
                "",
                "| Run / Architecture | WikiText-103 PPL | LAMBADA Acc | LAMBADA PPL | HellaSwag Acc (Norm) | HellaSwag Acc | Pos [0:256] | Pos [256:512] | Pos [512:1024] | Δ_long |",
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
    ref_results_dir: Path | None = DEFAULT_REF_RESULTS_DIR,
) -> dict[str, Any]:
    _configure_matplotlib()
    groups = load_study_runs(results_dir, ref_results_dir=ref_results_dir)
    total_d4096 = sum(len(groups[k]) for k in ("d4096_arch", "d4096_tune", "d4096_full", "d4096_alt"))
    if total_d4096 == 0 and not groups["ref_d1536"]:
        raise FileNotFoundError(
            f"No summary.json runs found under {results_dir} (or reference dir {ref_results_dir})"
        )

    arch_summary: dict[str, Any] | None = None
    arch_sum_path = results_dir / "arch_summary.json"
    if arch_sum_path.exists():
        try:
            arch_summary = json.loads(arch_sum_path.read_text())
        except (json.JSONDecodeError, OSError):
            arch_summary = None

    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    p_arch = fig_dir / "d4096_arch_bakeoff.png"
    if plot_arch_bakeoff(groups["d4096_arch"], p_arch):
        outputs["d4096_arch_bakeoff"] = p_arch

    p_wall = fig_dir / "d4096_val_loss_vs_wallclock.png"
    if plot_val_loss_vs_wallclock(groups["d4096_full"], groups["d4096_alt"], groups["ref_d1536"], p_wall):
        outputs["d4096_val_loss_vs_wallclock"] = p_wall

    p_lead = fig_dir / "d4096_vs_d1536_leader.png"
    if plot_vs_d1536_leader(groups["d4096_full"], groups["d4096_alt"], groups["ref_d1536"], p_lead):
        outputs["d4096_vs_d1536_leader"] = p_lead

    p_time = fig_dir / "d4096_timing_and_throughput.png"
    if plot_timing_and_throughput(groups["d4096_full"], groups["d4096_alt"], groups["ref_d1536"], p_time):
        outputs["d4096_timing_and_throughput"] = p_time

    md_text, rows = build_comparison_markdown(groups, arch_summary=arch_summary)
    md_path = results_dir / "d4096_comparison_table.md"
    md_path.write_text(md_text)
    outputs["d4096_comparison_table"] = md_path

    return {
        "outputs": {k: str(v) for k, v in outputs.items()},
        "counts": {k: len(v) for k, v in groups.items()},
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot 8-GPU d=4096 vs. d=1536 iso-parameter/iso-time benchmark results"
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--ref-results-dir", type=Path, default=DEFAULT_REF_RESULTS_DIR)
    args = parser.parse_args(argv)

    report = generate_all_reports(args.results_dir, ref_results_dir=args.ref_results_dir)
    print(f"Loaded runs: {json.dumps(report['counts'])}")
    for name, path in report["outputs"].items():
        print(f"  wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
