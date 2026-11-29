#!/usr/bin/env python3
"""Generate VOS campaign Markdown leaderboard and 300-DPI diagnostic figures under `results_vos/`.

Reads `<results-dir>/*/summary.json` (and optional `metrics.jsonl`), computing strict
harmonic steady-state throughput (`clips_per_step / mean_step_s`, avoiding Jensen's
inequality inflation) and auditing step-breakdown `sum_ratio <= 1.05`.

Outputs (strictly isolated under `<results-dir>/`, default `/home/catid/second/results_vos/`):
  - `<results-dir>/vos_leaderboard.md`
      Grouped by `(phase, dataset_version)` and sorted descending by best EMA Val Macro J&F,
      plus step-timing breakdown & integrity verification table.
  - `<results-dir>/figures/vos_gen1_pareto.png`
      Throughput (Harmonic clips/s) vs Best EMA Val Macro J&F Pareto frontier across shapes.
  - `<results-dir>/figures/vos_gen2_shape_opt_heatmap.png`
      Shape x Optimizer annotated heatmap of Best EMA Val Macro J&F.
  - `<results-dir>/figures/vos_jf_vs_wallclock.png`
      Val Macro J&F vs active training wall-clock time (solid=EMA, dashed=Raw, 600s mark).
  - `<results-dir>/figures/vos_breakdown_and_timing.png`
      2-panel breakdown: per-dataset (`DAVIS17`, `SA-V`, `LVOS_v2`) + `J`/`F` bars alongside
      stacked per-step timing (`ms`) and harmonic `clips/s`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RESULTS_DIR = Path("/home/catid/second/results_vos")

# Okabe-Ito colorblind-safe palette (+ distinct Gen 3 & Gen 4 optimizer hues)
OPT_COLORS: dict[str, str] = {
    "adamw": "#222222",
    "muon": "#CC79A7",
    "normuon": "#882255",
    "normuon_v2": "#551133",
    "normuon_v25": "#AA3377",
    "normuon_v3": "#9933CC",
    "okls_fast": "#D55E00",
    "nor_okls": "#AA4400",
    "hyb_norokls_normuon": "#B55D60",
    "hyb_norokls_normuon_v2": "#CC3311",
    "hyb_norokls_normuon_v3": "#EE3377",
    "hyb_norokls_v3_1s": "#FF6600",
    "okls_cans": "#E69F00",
    "shampoo_fast": "#0072B2",
    "nor_shampoo": "#004488",
    "kfac_fast": "#009E73",
    "sqrt_kfac": "#117733",
    "nor_sqrt_kfac": "#44AA99",
    "psgd_kron": "#332288",
}

FAMILY_MARKERS: dict[str, str] = {
    "iso_fpn": "o",
    "IsoHyena-FPN": "o",
    "pyra_unetr": "s",
    "PyraHyena-UNETR": "s",
    "stream_mem": "^",
    "StreamHyena-Mem": "^",
    "hyena_eomt": "D",
    "HyenaEoMT": "D",
    "delta_grid": "P",
    "DeltaGridHyena": "P",
    "delta_grid_v2": "X",
    "DeltaGridHyena v2": "X",
    "hymba_parallel": "*",
    "HymbaVOS-Parallel": "*",
    "dual_scale": "v",
    "DualScale-HyenaFA": "v",
    "corr_4d": "H",
    "CorrHyena-4D": "H",
    "corr_4d_v2": "h",
    "CorrHyena-4D v2": "h",
    "corr_hymba_4d": "p",
    "CorrHymba-4D": "p",
    "corr_delta_v3": "d",
    "CorrDeltaGrid v3": "d",
    "corr_4d_v3": "8",
    "CorrHyena-4D v3": "8",
    "corr_gdn2_v3": "<",
    "CorrGDN2-2048x8": "<",
    "corr_delta_v4": ">",
    "CorrDeltaGrid v4": ">",
}

FAMILY_LABELS: dict[str, str] = {
    "iso_fpn": "IsoHyena-FPN",
    "IsoHyena-FPN": "IsoHyena-FPN",
    "pyra_unetr": "PyraHyena-UNETR",
    "PyraHyena-UNETR": "PyraHyena-UNETR",
    "stream_mem": "StreamHyena-Mem",
    "StreamHyena-Mem": "StreamHyena-Mem",
    "hyena_eomt": "HyenaEoMT",
    "HyenaEoMT": "HyenaEoMT",
    "delta_grid": "DeltaGridHyena",
    "DeltaGridHyena": "DeltaGridHyena",
    "delta_grid_v2": "DeltaGridHyena v2",
    "DeltaGridHyena v2": "DeltaGridHyena v2",
    "hymba_parallel": "HymbaVOS-Parallel",
    "HymbaVOS-Parallel": "HymbaVOS-Parallel",
    "dual_scale": "DualScale-HyenaFA",
    "DualScale-HyenaFA": "DualScale-HyenaFA",
    "corr_4d": "CorrHyena-4D",
    "CorrHyena-4D": "CorrHyena-4D",
    "corr_4d_v2": "CorrHyena-4D v2",
    "CorrHyena-4D v2": "CorrHyena-4D v2",
    "corr_hymba_4d": "CorrHymba-4D",
    "CorrHymba-4D": "CorrHymba-4D",
    "corr_delta_v3": "CorrDeltaGrid v3",
    "CorrDeltaGrid v3": "CorrDeltaGrid v3",
    "corr_4d_v3": "CorrHyena-4D v3",
    "CorrHyena-4D v3": "CorrHyena-4D v3",
    "corr_gdn2_v3": "CorrGDN2-2048x8",
    "CorrGDN2-2048x8": "CorrGDN2-2048x8",
    "corr_delta_v4": "CorrDeltaGrid v4",
    "CorrDeltaGrid v4": "CorrDeltaGrid v4",
}

TIMING_KEYS: tuple[tuple[str, str, str], ...] = (
    ("data_ms", "Data + H2D", "#BDBDBD"),
    ("fwd_ms", "Forward", "#4C72B0"),
    ("bwd_allreduce_ms", "Bwd + AllReduce", "#7DA7D9"),
    ("opt_stats_ms", "Opt: Stats", "#E69F00"),
    ("opt_decomp_ms", "Opt: Decomp", "#D55E00"),
    ("opt_apply_ms", "Opt: Apply", "#8172B3"),
    ("opt_sync_ms", "Opt: 8-GPU Sync", "#009E73"),
    ("opt_aux_ms", "Opt: Aux AdamW", "#999933"),
    ("t_ema_ms", "Weight EMA", "#CC79A7"),
)

OPT_LABELS: dict[str, str] = {
    "adamw": "AdamW",
    "muon": "Muon",
    "normuon": "NorMuon",
    "normuon_v2": "NorMuon v2",
    "normuon_v25": "NorMuon v2.5",
    "normuon_v3": "NorMuon v3 (AOL)",
    "okls_fast": "OKLS (It Cancels)",
    "nor_okls": "NorOKLS",
    "hyb_norokls_normuon": "Hyb NorOKLS+NorMuon",
    "hyb_norokls_normuon_v2": "HybOpt v2",
    "hyb_norokls_normuon_v3": "HybOpt v3",
    "hyb_norokls_v3_1s": "HybOpt v3-1S",
    "okls_cans": "OKLS (CANS)",
    "shampoo_fast": "Shampoo (It Cancels)",
    "nor_shampoo": "NorShampoo",
    "kfac_fast": "K-FAC (It Cancels)",
    "sqrt_kfac": "SqrtKFAC",
    "nor_sqrt_kfac": "NorSqrtKFAC",
    "psgd_kron": "NorPSGD-QUAD",
}


def infer_phase(run_name: str, summary: dict[str, Any]) -> str:
    if summary.get("phase"):
        return str(summary["phase"])
    if run_name.startswith("_calib_"):
        return "calib"
    if run_name.startswith("bench_"):
        return "bench_shapes"
    if run_name.startswith("gen1_"):
        return "gen1_arch"
    if run_name.startswith("tune_"):
        return "gen2_tune"
    if run_name.startswith("full_"):
        return "gen2_full"
    if run_name.startswith("gen3_"):
        return "gen3"
    if run_name.startswith("gen4_"):
        return "gen4"
    if run_name.startswith("gen5_"):
        return "gen5"
    if run_name.startswith("gen6_") or run_name.startswith("g6"):
        return "gen6"
    return "custom"


@dataclass
class VOSRunRecord:
    run_name: str
    phase: str
    dataset_version: str
    model_preset: str
    model_family: str
    optimizer: str
    film_mode: str
    params_m: float
    train_wall_s: float
    completed_steps: int
    total_clips_seen: int
    step_ms: float
    harmonic_clips_s: float
    harmonic_frames_s: float
    peak_vram_gb: float
    loss_spikes: int
    raw_jf: float | None
    ema_jf: float | None
    occ_gated_raw_jf: float | None
    occ_gated_ema_jf: float | None
    best_jf: float | None
    max_jf: float | None
    best_j: float | None
    best_f: float | None
    davis17_jf: float | None
    sav_jf: float | None
    lvos_v2_jf: float | None
    occ_f1: float | None
    occ_acc: float | None
    best_ema_decay: float | None
    custom_val_raw_jf: float | None
    custom_val_ema_jf: float | None
    timing_ms: dict[str, float]
    sum_ratio: float
    val_history: list[dict[str, Any]]
    train_sha: str | None
    val_sha: str | None


def _timing_mean(ts: dict[str, Any], key: str) -> float:
    v = ts.get(key)
    if isinstance(v, dict):
        return float(v.get("mean", 0.0))
    return float(v or 0.0)


def parse_vos_summary(run_dir: Path) -> VOSRunRecord | None:
    sp = run_dir / "summary.json"
    if not sp.is_file():
        return None
    try:
        s = json.loads(sp.read_text())
    except Exception:
        return None

    run_name = str(s.get("run_name", run_dir.name))
    phase = infer_phase(run_name, s)
    if phase == "calib":
        return None

    tc = s.get("training_config", {})
    res = s.get("results", {})
    ts = s.get("timing_summary", {})
    ds = s.get("dataset", {})
    mp = s.get("model_params", {})

    step_ms = _timing_mean(ts, "step_total_ms")
    cps_step = int(tc.get("clips_per_step", 0))
    fps_step = int(tc.get("frames_per_step", 0))
    if step_ms > 1e-6 and cps_step > 0:
        harm_clips = cps_step / (step_ms / 1000.0)
        harm_frames = fps_step / (step_ms / 1000.0)
    else:
        harm_clips = _timing_mean(ts, "clips_per_sec")
        harm_frames = _timing_mean(ts, "frames_per_sec")

    tmap = {k: _timing_mean(ts, k) for k, _, _ in TIMING_KEYS}
    opt_total = _timing_mean(ts, "opt_total_ms")
    parts_sum = tmap["data_ms"] + tmap["fwd_ms"] + tmap["bwd_allreduce_ms"] + opt_total + tmap["t_ema_ms"]
    sum_ratio = (parts_sum / step_ms) if step_ms > 1e-6 else 1.0

    raw_val = res.get("final_val_raw") or {}
    ema_val = res.get("final_val_ema") or {}
    raw_jf = res.get("final_val_jf", raw_val.get("J_and_F", raw_val.get("macro_JF")))
    ema_jf = res.get("final_ema_val_jf", ema_val.get("J_and_F", ema_val.get("macro_JF")))
    occ_gated_raw_jf = res.get("final_val_occ_gated_jf", raw_val.get("occ_gated_jf"))
    occ_gated_ema_jf = res.get("final_ema_occ_gated_jf", ema_val.get("occ_gated_jf"))
    best_jf = ema_jf if ema_jf is not None else raw_jf
    jf_cands = [float(v) for v in (raw_jf, ema_jf) if v is not None]
    max_jf = max(jf_cands) if jf_cands else None
    # On short screens (gen1_arch) if raw_jf > ema_jf, pick matching detail dict for J/F/per-dataset display
    use_raw_detail = (phase == "gen1_arch") and (raw_jf is not None) and (ema_jf is None or float(raw_jf) > float(ema_jf))
    bdict = raw_val if (use_raw_detail and raw_val) else (ema_val if ema_val else raw_val)
    per_ds = bdict.get("per_dataset") or {}

    def _get_ds(pk: str, rk: str) -> float | None:
        if pk in bdict and bdict[pk] is not None:
            return float(bdict[pk])
        if rk in per_ds and isinstance(per_ds[rk], dict) and per_ds[rk].get("JF") is not None:
            return float(per_ds[rk]["JF"])
        return None

    extra_raw = res.get("extra_val_raw") or {}
    extra_ema = res.get("extra_val_ema") or {}
    custom_raw_jf = res.get("extra_val_raw_jf", extra_raw.get("J_and_F") if isinstance(extra_raw, dict) else None)
    custom_ema_jf = res.get("extra_val_ema_jf", extra_ema.get("J_and_F") if isinstance(extra_ema, dict) else None)

    return VOSRunRecord(
        run_name=run_name,
        phase=phase,
        dataset_version=str(ds.get("dataset_version", "unknown")),
        model_preset=str(s.get("model_preset", "unknown")),
        model_family=str(s.get("model_family", "unknown")),
        optimizer=str(s.get("optimizer", "unknown")),
        film_mode=str(
            s.get("film_mode")
            or (s.get("model_config") or {}).get("film_mode")
            or ("none" if "_fnone" in run_name else "auto")
        ),
        params_m=float(mp.get("total", 0)) / 1e6,
        train_wall_s=float(res.get("train_wall_clock_s", 0.0)),
        completed_steps=int(res.get("completed_steps", tc.get("completed_steps", 0))),
        total_clips_seen=int(tc.get("total_clips_seen", 0)),
        step_ms=step_ms,
        harmonic_clips_s=harm_clips,
        harmonic_frames_s=harm_frames,
        peak_vram_gb=float(res.get("peak_vram_allocated_gb", 0.0)),
        loss_spikes=int(res.get("loss_spike_count", 0)),
        raw_jf=float(raw_jf) if raw_jf is not None else None,
        ema_jf=float(ema_jf) if ema_jf is not None else None,
        occ_gated_raw_jf=float(occ_gated_raw_jf) if occ_gated_raw_jf is not None else None,
        occ_gated_ema_jf=float(occ_gated_ema_jf) if occ_gated_ema_jf is not None else None,
        best_jf=float(best_jf) if best_jf is not None else None,
        max_jf=float(max_jf) if max_jf is not None else None,
        best_j=float(bdict.get("J", res.get("final_ema_val_j", res.get("final_val_j"))))
        if (bdict.get("J") is not None or res.get("final_ema_val_j") is not None or res.get("final_val_j") is not None)
        else None,
        best_f=float(bdict.get("F", res.get("final_ema_val_f", res.get("final_val_f"))))
        if (bdict.get("F") is not None or res.get("final_ema_val_f") is not None or res.get("final_val_f") is not None)
        else None,
        davis17_jf=_get_ds("DAVIS17", "davis2017"),
        sav_jf=_get_ds("SA-V", "sav"),
        lvos_v2_jf=_get_ds("LVOS_v2", "lvos_v2"),
        occ_f1=float(bdict["occ_f1"]) if bdict.get("occ_f1") is not None else None,
        occ_acc=float(bdict["occ_acc"]) if bdict.get("occ_acc") is not None else None,
        best_ema_decay=(
            float(res["best_ema_decay"])
            if (res.get("best_ema_decay") is not None and not isinstance(res.get("best_ema_decay"), str))
            else None
        ),
        custom_val_raw_jf=float(custom_raw_jf) if custom_raw_jf is not None else None,
        custom_val_ema_jf=float(custom_ema_jf) if custom_ema_jf is not None else None,
        timing_ms=tmap,
        sum_ratio=sum_ratio,
        val_history=list(res.get("val_history") or []),
        train_sha=ds.get("train_manifest_sha256"),
        val_sha=ds.get("val_manifest_sha256"),
    )


def discover_vos_runs(results_dir: Path) -> list[VOSRunRecord]:
    if not results_dir.is_dir():
        return []
    recs: list[VOSRunRecord] = []
    seen: set[Path] = set()
    skip_names = {"figures", "specs", "calib", "_calib"}
    for sub in sorted(results_dir.iterdir()):
        if not sub.is_dir() or sub.name in skip_names or sub.name.startswith("_"):
            continue
        r = parse_vos_summary(sub)
        if r is not None:
            recs.append(r)
            seen.add(sub.resolve())
            continue
        # Also scan one level deeper for campaign subdirectories (e.g. gen6e_full/, gen7a_screen/)
        for child in sorted(sub.iterdir()):
            if not child.is_dir() or child.name in skip_names or child.name.startswith("_"):
                continue
            rc = parse_vos_summary(child)
            if rc is not None and child.resolve() not in seen:
                recs.append(rc)
                seen.add(child.resolve())
    return recs


def _fmt_pct(v: float | None) -> str:
    return f"{100.0 * v:.2f}%" if v is not None and math.isfinite(v) else "—"


def _fmt_num(v: float | None, dec: int = 1) -> str:
    return f"{v:.{dec}f}" if v is not None and math.isfinite(v) else "—"


def _is_full_budget_record(r: VOSRunRecord) -> bool:
    """Return True for full-horizon (~600s) showdown runs across Gen 2..7 (incl. custom/gen6/gen7 full runs)."""
    if r.best_jf is None:
        return False
    if r.phase in ("gen2_full", "gen3", "gen4", "gen5", "gen6", "gen7") or r.phase.endswith("_full"):
        return True
    if r.train_wall_s >= 300.0:
        return True
    return False


def generate_markdown_leaderboard(records: list[VOSRunRecord], out_path: Path) -> str:
    lines: list[str] = [
        "# ~400M Hybrid HyenaND+FA Video Object Segmentation (sVOS) Campaign Leaderboard",
        "",
        "All throughput metrics use **strict harmonic steady-state rates** (`clips_per_step / mean_step_s`). "
        "All tables are grouped by `(phase, dataset_version)` and display both **Raw** and **EMA** Val Macro J&F "
        "(`gen1_arch`/`gen2_tune` ranked by **`max(Raw, EMA) J&F`**; `gen2_full`+ ranked by **Best EMA Val Macro J&F**).",
        "",
    ]

    eval_records = [r for r in records if r.max_jf is not None or r.best_jf is not None]
    if eval_records:
        full_records = [r for r in eval_records if _is_full_budget_record(r)]
        if full_records:
            champ = max(full_records, key=lambda r: float(r.best_jf or -1.0))
        else:
            champ = max(eval_records, key=lambda r: float(r.max_jf if r.max_jf is not None else (r.best_jf or -1.0)))
        val_shas = sorted({r.val_sha[:12] for r in eval_records if r.val_sha})
        bad_ratio = [r.run_name for r in records if r.sum_ratio > 1.05]
        champ_occ = (
            f" | **Occ-Gated EMA J&F:** **`{_fmt_pct(champ.occ_gated_ema_jf)}`**"
            if champ.occ_gated_ema_jf is not None
            else ""
        )
        champ_custom = (
            f" | **Custom Val EMA J&F:** **`{_fmt_pct(champ.custom_val_ema_jf)}`**"
            if champ.custom_val_ema_jf is not None
            else ""
        )
        lines.extend(
            [
                "## Headline Summary",
                f"- **Overall Leader:** `{champ.run_name}` (`{champ.model_preset}` / `{OPT_LABELS.get(champ.optimizer, champ.optimizer)}`, `{champ.params_m:.1f}M` params, dataset `{champ.dataset_version}`)",
                f"  - **EMA Macro J&F:** **`{_fmt_pct(champ.ema_jf)}`**{champ_occ} | **Raw Macro J&F:** **`{_fmt_pct(champ.raw_jf)}`** (J=`{_fmt_pct(champ.best_j)}`, F=`{_fmt_pct(champ.best_f)}`){champ_custom}",
                f"  - **Per-Dataset J&F:** `DAVIS17={_fmt_pct(champ.davis17_jf)}` | `SA-V={_fmt_pct(champ.sav_jf)}` | `LVOS v2={_fmt_pct(champ.lvos_v2_jf)}` | `Occ F1={_fmt_pct(champ.occ_f1)}`",
                f"  - **Efficiency:** `wall={champ.train_wall_s:.1f}s` (`{champ.completed_steps:,}` steps), `{champ.harmonic_clips_s:.1f} clips/s` (`{champ.harmonic_frames_s:.0f} fr/s`), `{champ.peak_vram_gb:.1f} GiB` VRAM, `{champ.loss_spikes}` spikes",
                f"- **Integrity:** Total runs=`{len(records)}` | Frozen Val SHA-256(s)=`{val_shas or ['n/a']}` | Timing `sum_ratio <= 1.05`: **{'PASS (0 violations)' if not bad_ratio else f'WARN ({bad_ratio})'}**",
                "",
            ]
        )

    phase_order = {"gen2_full": 0, "gen4": 1, "gen3": 2, "gen1_arch": 3, "gen2_tune": 4, "bench_shapes": 5, "custom": 6}
    grouped: dict[tuple[str, str], list[VOSRunRecord]] = defaultdict(list)
    for r in records:
        grouped[(r.phase, r.dataset_version)].append(r)

    for (phase, ds_ver) in sorted(grouped.keys(), key=lambda k: (phase_order.get(k[0], 99), k[0], k[1])):
        is_short_screen = phase in ("gen1_arch", "gen2_tune")
        grp = sorted(
            grouped[(phase, ds_ver)],
            key=lambda r: (
                float(r.max_jf if (is_short_screen and r.max_jf is not None) else (r.best_jf if r.best_jf is not None else -1.0)),
                r.harmonic_clips_s,
            ),
            reverse=True,
        )
        rank_note = "sorted by `max(Raw, EMA) J&F`" if is_short_screen else "sorted by `EMA J&F`"
        has_occ_gated = any(r.occ_gated_ema_jf is not None or r.occ_gated_raw_jf is not None for r in grp)
        has_custom = any(r.custom_val_ema_jf is not None for r in grp)
        og_hdr = " **Occ-Gated EMA J&F** |" if has_occ_gated else ""
        og_sep = "---:|" if has_occ_gated else ""
        c_hdr = " Custom EMA J&F |" if has_custom else ""
        c_sep = "---:|" if has_custom else ""
        max_hdr = " **Max(R,E)** |" if is_short_screen else ""
        max_sep = "---:|" if is_short_screen else ""
        lines.extend(
            [
                f"## Phase `{phase}` — Dataset `{ds_ver}` ({len(grp)} runs, {rank_note})",
                "",
                f"| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps |{max_hdr} **EMA J&F** |{og_hdr} Raw J&F |{c_hdr} J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |",
                f"|---:|---|---|---|---:|---:|{max_sep}---:|{og_sep}---:|{c_sep}---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for rank_i, r in enumerate(grp, 1):
            og_val = r.occ_gated_ema_jf if r.occ_gated_ema_jf is not None else r.occ_gated_raw_jf
            og_cell = f" **{_fmt_pct(og_val)}** |" if has_occ_gated else ""
            c_cell = f" **{_fmt_pct(r.custom_val_ema_jf)}** |" if has_custom else ""
            max_cell = f" **{_fmt_pct(r.max_jf)}** |" if is_short_screen else ""
            ema_cell = f"**{_fmt_pct(r.ema_jf)}**" if not is_short_screen else _fmt_pct(r.ema_jf)
            raw_cell = (
                f"**{_fmt_pct(r.raw_jf)}**"
                if (is_short_screen and r.raw_jf is not None and (r.ema_jf is None or r.raw_jf >= r.ema_jf))
                else _fmt_pct(r.raw_jf)
            )
            lines.append(
                f"| {rank_i} | `{r.run_name}` | `{r.model_preset}` (`{r.params_m:.1f}M`) | {OPT_LABELS.get(r.optimizer, r.optimizer)} "
                f"| {r.train_wall_s:.1f} | {r.completed_steps:,} |{max_cell} {ema_cell} |{og_cell} {raw_cell} |{c_cell} "
                f"{_fmt_pct(r.best_j)} | {_fmt_pct(r.best_f)} | {_fmt_pct(r.davis17_jf)} | {_fmt_pct(r.sav_jf)} "
                f"| {_fmt_pct(r.lvos_v2_jf)} | {_fmt_pct(r.occ_f1)} | {r.harmonic_clips_s:.1f} | {r.step_ms:.1f} "
                f"| {r.peak_vram_gb:.1f} | {r.loss_spikes} |"
            )
        lines.append("")

    # Step Timing Breakdown & Accounting Audit Table
    if records:
        lines.extend(
            [
                "## Step Timing Breakdown & Hook-Accounting Audit (`sum_ratio <= 1.05`)",
                "",
                "| Run | Step (ms) | Data | Fwd | Bwd+AR | Opt Stats | Opt Decomp | Opt Apply | Opt Sync | Opt Aux | EMA | `sum_ratio` | Clips/s | Frames/s |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in sorted(records, key=lambda x: (phase_order.get(x.phase, 99), -(x.best_jf or -1.0))):
            tm = r.timing_ms
            flag = "OK" if r.sum_ratio <= 1.05 else "WARN"
            lines.append(
                f"| `{r.run_name}` | {r.step_ms:.2f} | {tm['data_ms']:.2f} | {tm['fwd_ms']:.2f} "
                f"| {tm['bwd_allreduce_ms']:.2f} | {tm['opt_stats_ms']:.2f} | {tm['opt_decomp_ms']:.2f} "
                f"| {tm['opt_apply_ms']:.2f} | {tm['opt_sync_ms']:.2f} | {tm['opt_aux_ms']:.2f} "
                f"| {tm['t_ema_ms']:.2f} | {r.sum_ratio:.4f} ({flag}) | {r.harmonic_clips_s:.1f} | {r.harmonic_frames_s:.0f} |"
            )
        lines.append("")

    md = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return md


# ---------------------------------------------------------------------------
# 300-DPI Publication Figures
# ---------------------------------------------------------------------------


def _setup_plt_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )


def plot_gen1_pareto(records: list[VOSRunRecord], out_path: Path) -> bool:
    cand = [r for r in records if r.phase == "gen1_arch" and (r.max_jf is not None or r.best_jf is not None)]
    is_gen1 = bool(cand)
    if not cand:
        cand = [r for r in records if r.best_jf is not None]
    if not cand:
        return False

    def _y(r: VOSRunRecord) -> float:
        v = r.max_jf if (is_gen1 and r.max_jf is not None) else r.best_jf
        return 100.0 * float(v or 0.0)

    _setup_plt_style()
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=300)

    seen_fams: set[str] = set()
    for r in cand:
        color = OPT_COLORS.get(r.optimizer, "#4C72B0")
        marker = FAMILY_MARKERS.get(r.model_family, "o")
        fam_label = FAMILY_LABELS.get(r.model_family, r.model_family)
        lbl = fam_label if fam_label not in seen_fams else None
        seen_fams.add(fam_label)
        yv = _y(r)
        ax.scatter(
            r.harmonic_clips_s,
            yv,
            c=color,
            marker=marker,
            s=95,
            edgecolors="black",
            linewidths=0.8,
            label=lbl,
            zorder=4,
        )
        pt_lbl = f"{r.model_preset} ({r.film_mode})" if r.film_mode not in ("auto", "") else r.model_preset
        ax.annotate(
            pt_lbl,
            (r.harmonic_clips_s, yv),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )

    # Pareto frontier (maximize harmonic_clips_s and maximize score)
    pts = sorted(cand, key=lambda r: r.harmonic_clips_s, reverse=True)
    frontier: list[VOSRunRecord] = []
    best_y = -1.0
    for r in pts:
        y = _y(r)
        if y > best_y:
            frontier.append(r)
            best_y = y
    if len(frontier) >= 2:
        frontier.sort(key=lambda r: r.harmonic_clips_s)
        ax.plot(
            [r.harmonic_clips_s for r in frontier],
            [_y(r) for r in frontier],
            linestyle="--",
            color="#D55E00",
            linewidth=1.6,
            alpha=0.85,
            label="Pareto Frontier",
            zorder=3,
        )

    ax.set_xlabel("Steady-State Harmonic Throughput (clips / sec, 8× B300)")
    ax.set_ylabel("Frozen-Val Macro J&F — max(Raw, EMA) (%)" if is_gen1 else "Frozen-Val Best EMA Macro J&F (%)")
    ax.set_title("~400M Hybrid HyenaND+FA VOS: Throughput vs. Validation J&F Pareto")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def plot_shape_optimizer_heatmap(records: list[VOSRunRecord], out_path: Path) -> bool:
    cand = [r for r in records if (_is_full_budget_record(r) or r.phase == "gen2_tune") and r.best_jf is not None]
    if not cand:
        cand = [r for r in records if r.best_jf is not None]
    if not cand:
        return False

    # Prefer full-budget runs over short tune screens if both exist for the same (shape, optimizer)
    best_cell: dict[tuple[str, str], VOSRunRecord] = {}
    for r in cand:
        k = (r.model_preset, r.optimizer)
        cur = best_cell.get(k)
        if cur is None:
            best_cell[k] = r
        elif _is_full_budget_record(r) and not _is_full_budget_record(cur):
            best_cell[k] = r
        elif _is_full_budget_record(r) == _is_full_budget_record(cur) and float(r.best_jf or -1.0) > float(cur.best_jf or -1.0):
            best_cell[k] = r

    shapes = sorted({k[0] for k in best_cell})
    opt_pref = [
        "adamw",
        "muon",
        "normuon",
        "normuon_v2",
        "normuon_v25",
        "okls_fast",
        "nor_okls",
        "hyb_norokls_normuon",
        "hyb_norokls_normuon_v2",
        "okls_cans",
        "shampoo_fast",
        "nor_shampoo",
        "kfac_fast",
        "sqrt_kfac",
        "nor_sqrt_kfac",
        "psgd_kron",
    ]
    opts = [o for o in opt_pref if any(k[1] == o for k in best_cell)] + sorted(
        {k[1] for k in best_cell} - set(opt_pref)
    )

    mat = np.full((len(shapes), len(opts)), np.nan, dtype=np.float64)
    for i, sh in enumerate(shapes):
        for j, op in enumerate(opts):
            rec = best_cell.get((sh, op))
            if rec is not None and rec.best_jf is not None:
                mat[i, j] = 100.0 * float(rec.best_jf)

    _setup_plt_style()
    fig, ax = plt.subplots(figsize=(max(7.5, 1.3 * len(opts) + 2.5), max(4.2, 0.9 * len(shapes) + 2.0)), dpi=300)
    valid_vals = mat[np.isfinite(mat)]
    vmin = float(np.min(valid_vals)) if valid_vals.size else 0.0
    vmax = float(np.max(valid_vals)) if valid_vals.size else 100.0
    if abs(vmax - vmin) < 1e-3:
        vmin, vmax = max(0.0, vmin - 1.0), min(100.0, vmax + 1.0)

    im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(opts)))
    ax.set_xticklabels([OPT_LABELS.get(o, o) for o in opts], rotation=20, ha="right")
    ax.set_yticks(range(len(shapes)))
    ax.set_yticklabels(shapes)
    ax.grid(False)

    global_best = float(np.nanmax(mat)) if valid_vals.size else -1.0
    for i in range(len(shapes)):
        row_max = float(np.nanmax(mat[i])) if np.any(np.isfinite(mat[i])) else -1.0
        for j in range(len(opts)):
            v = mat[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "—", ha="center", va="center", color="#888888", fontsize=9)
                continue
            norm = (v - vmin) / max(1e-6, vmax - vmin)
            txt_c = "black" if norm > 0.62 else "white"
            star = " ★" if abs(v - global_best) < 1e-6 else (" *" if abs(v - row_max) < 1e-6 else "")
            ax.text(j, i, f"{v:.2f}%{star}", ha="center", va="center", color=txt_c, fontweight="bold", fontsize=9)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Best EMA Val Macro J&F (%)")
    ax.set_title("Shape × Optimizer VOS Tournament Matrix (★ = Global Best, * = Shape Best)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def plot_jf_vs_wallclock(records: list[VOSRunRecord], out_path: Path, budget_s: float = 600.0) -> bool:
    with_hist = [r for r in records if r.val_history]
    if not with_hist:
        return False

    # Show top 8 runs by best_jf (prioritizing full-budget 600s runs)
    with_hist.sort(key=lambda r: (_is_full_budget_record(r), float(r.best_jf or -1.0)), reverse=True)
    selected = with_hist[:8]

    _setup_plt_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=300)
    palette = plt.cm.tab10(np.linspace(0, 0.9, max(len(selected), 1)))

    for idx, r in enumerate(selected):
        color = OPT_COLORS.get(r.optimizer, palette[idx]) if len({x.model_preset for x in selected}) == 1 else palette[idx]
        xs = [float(h.get("wall_clock_s", 0.0)) for h in r.val_history]
        ema_ys = [100.0 * float(h["ema_val_jf"]) for h in r.val_history if h.get("ema_val_jf") is not None]
        raw_ys = [100.0 * float(h["val_jf"]) for h in r.val_history if h.get("val_jf") is not None]
        lbl = f"{r.model_preset} / {OPT_LABELS.get(r.optimizer, r.optimizer)}"
        if len(ema_ys) == len(xs) and ema_ys:
            ax.plot(xs, ema_ys, color=color, linewidth=2.2, marker="o", markersize=4, label=f"{lbl} (EMA)")
        if len(raw_ys) == len(xs) and raw_ys:
            ax.plot(xs, raw_ys, color=color, linewidth=1.2, linestyle="--", alpha=0.6)

    ax.axvline(budget_s, color="#CC3311", linestyle=":", linewidth=1.6, label=f"Budget ({budget_s:.0f}s)")
    ax.set_xlabel("Active 8× B300 Training Wall-Clock Time (seconds, excl. validation)")
    ax.set_ylabel("Frozen-Val Macro J&F (%)")
    ax.set_title("VOS Validation Macro J&F vs. Active Wall-Clock Time (Solid = EMA, Dashed = Raw)")
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def plot_breakdown_and_timing(records: list[VOSRunRecord], out_path: Path) -> bool:
    ranked = sorted(
        [r for r in records if r.step_ms > 0.0],
        key=lambda r: (_is_full_budget_record(r), float(r.best_jf or -1.0)),
        reverse=True,
    )[:8]
    if not ranked:
        return False

    _setup_plt_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, max(5.2, 0.65 * len(ranked) + 2.2)), dpi=300)
    y = np.arange(len(ranked))
    labels = [f"{r.model_preset}\n[{OPT_LABELS.get(r.optimizer, r.optimizer)}]" for r in ranked]

    # Left panel: Per-dataset J&F (`DAVIS17`, `SA-V`, `LVOS v2`) + overall J & F markers/annotations
    bar_h = 0.22
    davis = [100.0 * (r.davis17_jf or 0.0) for r in ranked]
    sav = [100.0 * (r.sav_jf or 0.0) for r in ranked]
    lvos = [100.0 * (r.lvos_v2_jf or 0.0) for r in ranked]
    j_vals = [100.0 * (r.best_j or 0.0) for r in ranked]
    f_vals = [100.0 * (r.best_f or 0.0) for r in ranked]
    ax_l.barh(y - bar_h, davis, height=bar_h, label="DAVIS17 J&F", color="#0072B2")
    ax_l.barh(y, sav, height=bar_h, label="SA-V J&F", color="#D55E00")
    ax_l.barh(y + bar_h, lvos, height=bar_h, label="LVOS v2 J&F", color="#009E73")
    ax_l.scatter(j_vals, y, marker="D", s=34, color="#222222", zorder=5, label="Macro J")
    ax_l.scatter(f_vals, y, marker="^", s=38, color="#CC79A7", edgecolors="#222222", linewidths=0.5, zorder=5, label="Macro F")

    max_l = max([max(davis), max(sav), max(lvos), max(j_vals), max(f_vals), 10.0])
    ax_l.set_xlim(0.0, min(118.0, max_l * 1.28))
    for i, r in enumerate(ranked):
        if r.best_j is not None and r.best_f is not None:
            row_max = max(davis[i], sav[i], lvos[i], j_vals[i], f_vals[i])
            ax_l.text(
                row_max + max_l * 0.02,
                i,
                f"J={100.0 * r.best_j:.1f} / F={100.0 * r.best_f:.1f}",
                va="center",
                fontsize=7.5,
                color="#222222",
            )
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(labels, fontsize=8.5)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("Frozen-Val J / F / J&F (%)")
    ax_l.set_title("Per-Dataset J&F & Macro J/F Breakdown (Top Runs)")
    ax_l.legend(loc="lower right", ncol=2, frameon=True, fontsize=7.5)

    # Right panel: Stacked step-time breakdown (ms) + harmonic clips/s
    left_acc = np.zeros(len(ranked), dtype=np.float64)
    for k, lbl, col in TIMING_KEYS:
        vals = np.array([r.timing_ms.get(k, 0.0) for r in ranked], dtype=np.float64)
        if float(vals.sum()) <= 1e-4:
            continue
        ax_r.barh(y, vals, left=left_acc, height=0.58, label=lbl, color=col)
        left_acc += vals

    max_x = max(float(np.max(left_acc)), max(r.step_ms for r in ranked)) * 1.28
    ax_r.set_xlim(0.0, max(10.0, max_x))
    for i, r in enumerate(ranked):
        x_pos = max(left_acc[i], r.step_ms) + max_x * 0.012
        ax_r.text(
            x_pos,
            i,
            f"{r.step_ms:.1f}ms ({r.harmonic_clips_s:.1f} cl/s)",
            va="center",
            fontsize=8,
            fontweight="bold",
        )
    ax_r.set_yticks(y)
    ax_r.set_yticklabels([""] * len(ranked))
    ax_r.invert_yaxis()
    ax_r.set_xlabel("Steady-State Step Time Breakdown (ms)")
    ax_r.set_title("8× B300 Step Timing & Harmonic Throughput")
    ax_r.legend(loc="lower right", ncol=2, frameon=True, fontsize=7.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def generate_all_outputs(
    results_dir: Path,
    *,
    budget_s: float = 600.0,
    figures_only: bool = False,
) -> dict[str, Any]:
    records = discover_vos_runs(results_dir)
    md_path = results_dir / "vos_leaderboard.md"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not figures_only:
        generate_markdown_leaderboard(records, md_path)
    written_figs: list[str] = []
    for fn, fname in (
        (lambda p: plot_gen1_pareto(records, p), "vos_gen1_pareto.png"),
        (lambda p: plot_shape_optimizer_heatmap(records, p), "vos_gen2_shape_opt_heatmap.png"),
        (lambda p: plot_jf_vs_wallclock(records, p, budget_s=budget_s), "vos_jf_vs_wallclock.png"),
        (lambda p: plot_breakdown_and_timing(records, p), "vos_breakdown_and_timing.png"),
    ):
        fpath = fig_dir / fname
        if fn(fpath):
            written_figs.append(str(fpath))

    return {
        "results_dir": str(results_dir),
        "num_runs": len(records),
        "leaderboard_md": None if figures_only else str(md_path),
        "figures": written_figs,
    }


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--budget-seconds", type=float, default=600.0)
    p.add_argument("--figures-only", action="store_true", default=False)
    args = p.parse_args(argv)
    out = generate_all_outputs(
        args.results_dir, budget_s=args.budget_seconds, figures_only=bool(args.figures_only)
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
