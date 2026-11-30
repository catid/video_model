"""Multi-host Pareto & distillation recipe leaderboard generator (/home/catid/distill_vos/reports/DISTILL_REPORT.md)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DISTILL_ROOT = Path("/home/catid/distill_vos")
if str(_DISTILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DISTILL_ROOT))

from orchestrator.env_distill import (  # noqa: E402
    CLUSTER_DISTILL_YAML,
    DISTILL_REPO_ROOT,
    atomic_write_json,
    atomic_write_text,
    load_distill_config,
)
from orchestrator.status_distill import probe_distill_host, summarize_distill_run  # noqa: E402


DATA_LEAK_WARNING = [
    "> [!WARNING]",
    "> **DATA-LEAK WARNING (2026-11-30, FINAL COMPLETE AUDIT — `reports/LEAKAGE_AUDIT_REPORT.md`): R<=21 `MOSE-dev` (`111/150` tainted) and `YTVOS-19-dev` (`37/200` same-video) are affected by train/val footage overlap.**",
    "> - **Full 100%-frame forensic audit (`763,764` train × `49,719` eval frames via SHA-256 + perceptual SSIM/L1/p95/grad-NCC + color-histogram + visual verification):**",
    ">   - **`val_mose_dev` (`111 / 150` = `74.0%` tainted; ONLY `39 / 150` strictly unseen [`37` unique sources])**: `104/150` exact byte-identical JPEG frames (`537` pairs across `329` `mose` train videos), `+2/150` perceptual overlaps (`SSIM=0.949–0.995`), `+5/150` same-source cuts, PLUS `20` `autolabel_v2` (`mosev2`) & `3` `autolabel_4k` (`exp4k__mosev2`) cross-dataset train hits (`SSIM=0.996–0.9995`), and `27` intra-val duplicate pairs.",
    ">   - **`val_ytvos19_dev` (`37 / 200` = `18.5%` same-YouTube-video split leak; `0` exact frame overlap; `163 / 200` strictly unseen)**: non-overlapping segments from the same YouTube videos as `53` `ytvos19` train videos.",
    ">   - **`val_autolabel` (`97 / 100` clean)** (`1` cross-dataset `pvsg<->vidor` + `2` SA-V sessions) & **`val_autolabel_v2` (`148 / 150` clean)** (`0` exact/overlapping, `2` SA-V sessions).",
    ">   - **CONFIRMED 100% CLEAN (`0` leaks):** **`val_davis17` (`30 / 30`)** and **`val_select_proxy` (`64 / 64`)**!",
    "> - **Consequences for R<=21:** do NOT compare R<=21 `MOSE-dev` scores to SAM-2.1 (`78.38%`) or treat `>58/59/60%` MOSE records as valid; treat R<=21 `MOSE-dev`, `YTVOS-19-dev`, `5-ds`, and `3-std` numbers as leaked/caveated until re-scored on `val_mose_dev_unseen.json` (`39`) & `val_ytvos19_dev_unseen.json` (`163`). Only `DAVIS-17` is 100% leak-free across R1–R21.",
    "> - **Remediation & Peer Sharing (B300 / GB300):** strict 0-leak `train_distill_v3_clean_clips.json` (`29,035` clips = `v2` minus `425` quarantined [`1.44%`], verified `0` exact & `0` perceptual leaks) is rolled out for Round 22+. Full forensic report (`reports/LEAKAGE_AUDIT_REPORT.md`) and complete `2,474`-clip MOSE/MOSEv2 cluster map (`reports/mose_duplicate_clusters.json`, `1,398` unique components) are published alongside this report.",
]


def _run_sort_key(r: dict[str, Any]) -> tuple[int, float, int]:
    return (
        1 if r.get("status") == "done" else 0,
        float(r.get("elapsed_sec") or 0.0),
        int(r.get("step") or 0),
    )


def collect_distill_runs(
    cluster_path: str | Path = CLUSTER_DISTILL_YAML,
    *,
    hosts_filter: list[str] | None = None,
    timeout: int = 12,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Pull and summarize distillation runs across all reachable cluster hosts."""
    cfg = load_distill_config(cluster_path)
    defaults = cfg["defaults"]
    hosts = cfg["hosts"]
    selected = hosts_filter or list(hosts.keys())

    merged: dict[str, dict[str, Any]] = {}
    reachable: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(selected))) as pool:
        futs = {pool.submit(probe_distill_host, h, hosts[h], defaults, timeout=timeout): h for h in selected if h in hosts}
        for fut in concurrent.futures.as_completed(futs):
            rep = fut.result()
            if not rep.get("reachable"):
                continue
            hname = str(rep["host"])
            reachable.append(hname)
            tmux_set = set(rep.get("tmux", []))
            for rinfo in rep.get("runs", []):
                s = summarize_distill_run(
                    hname,
                    rinfo,
                    tmux_set,
                    tmux_prefix=str(defaults.get("tmux_prefix", "dv_")),
                    stale_minutes=float(defaults.get("stale_heartbeat_minutes", 15)),
                    now_ts=rep.get("now_ts"),
                )
                rid = s["run_id"]
                if rid not in merged or _run_sort_key(s) > _run_sort_key(merged[rid]):
                    merged[rid] = s
    return merged, sorted(reachable)


def _load_teacher_ceiling(repo_root: Path = DISTILL_REPO_ROOT) -> dict[str, Any]:
    """Load 4-dataset SAM 2.1 teacher ceiling metrics from src/teacher/results/*.json or TEACHER_REPORT.md."""
    results_dir = repo_root / "src" / "teacher" / "results"
    if results_dir.is_dir():
        info: dict[str, Any] = {"source": str(results_dir)}
        mapping = {
            "davis17_jf": "eval_davis17_1024.json",
            "mose_dev_jf": "eval_mose_1024.json",
            "ytvos19_dev_jf": "eval_ytvos19_1024.json",
            "autolabel_jf": "eval_autolabel_1024.json",
        }
        for key, fname in mapping.items():
            fp = results_dir / fname
            if fp.is_file():
                try:
                    summ = json.loads(fp.read_text(encoding="utf-8")).get("summary") or {}
                    if isinstance(summ.get("JF_mean"), (int, float)):
                        info[key] = float(summ["JF_mean"])
                except Exception:
                    pass
        if any(k in info for k in mapping):
            return info

    for cand in (
        repo_root / "benchmarks" / "teacher_metrics.json",
        repo_root / "src" / "teacher" / "teacher_metrics.json",
        repo_root / "teacher_metrics.json",
    ):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                pass
    md_path = repo_root / "TEACHER_REPORT.md"
    if md_path.is_file():
        text = md_path.read_text(encoding="utf-8", errors="ignore")
        info = {"source": str(md_path)}
        m = re.search(r"DAVIS[- ]?17[^\n]*?(\d{2}\.\d{1,2})\s*%", text, flags=re.IGNORECASE)
        if m:
            info["davis17_jf"] = float(m.group(1)) / 100.0
        m2 = re.search(r"MOSE[^\n]*?(\d{2}\.\d{1,2})\s*%", text, flags=re.IGNORECASE)
        if m2:
            info["mose_dev_jf"] = float(m2.group(1)) / 100.0
        return info
    return {}


def _load_arch_benchmarks(repo_root: Path = DISTILL_REPO_ROOT) -> dict[str, dict[str, Any]]:
    """Index static ~128M model benchmark JSONs by architecture name."""
    by_arch: dict[str, dict[str, Any]] = {}
    cand_files: list[Path] = []
    models_dir = repo_root / "src" / "models"
    if models_dir.is_dir():
        primary = models_dir / "bench_models_128m.json"
        if primary.is_file():
            cand_files.append(primary)
        for jp in sorted(models_dir.glob("bench_models*.json")):
            if jp != primary:
                cand_files.append(jp)
    bench_dir = repo_root / "benchmarks"
    if bench_dir.is_dir():
        cand_files.extend(p for p in sorted(bench_dir.glob("*.json")) if "teacher" not in p.name.lower())
    for jp in cand_files:
        try:
            raw = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        models = raw.get("models") if isinstance(raw, dict) else None
        if isinstance(models, dict):
            for arch, entry in models.items():
                if isinstance(entry, dict) and str(arch) not in by_arch:
                    by_arch[str(arch)] = entry
        elif isinstance(raw, dict) and (
            isinstance(raw.get("ddp_384x640"), dict)
            or isinstance(raw.get("inference"), dict)
            or isinstance(raw.get("inference_comb"), dict)
        ):
            ddp_map = raw.get("ddp_384x640") if isinstance(raw.get("ddp_384x640"), dict) else {}
            inf_map = (
                raw.get("inference_comb")
                if isinstance(raw.get("inference_comb"), dict)
                else (raw.get("inference") if isinstance(raw.get("inference"), dict) else {})
            )
            for arch in sorted(set(ddp_map.keys()) | set(inf_map.keys())):
                if str(arch) in by_arch:
                    continue
                d_entry = ddp_map.get(arch) if isinstance(ddp_map.get(arch), dict) else {}
                i_entry = inf_map.get(arch) if isinstance(inf_map.get(arch), dict) else {}
                i_scen = i_entry.get("scenarios") if isinstance(i_entry.get("scenarios"), dict) else i_entry
                r384 = {}
                r1080 = {}
                i384 = i_scen.get("384x640_k1") or i_scen.get("stream_384x640_k1") or {}
                i1080 = i_scen.get("1080p_k1") or i_scen.get("stream_1080p_k1") or {}
                if isinstance(i384, dict) and isinstance(i384.get("fps"), (int, float)):
                    r384["stream_fps"] = float(i384["fps"])
                if isinstance(i1080, dict) and isinstance(i1080.get("fps"), (int, float)):
                    r1080["stream_fps"] = float(i1080["fps"])
                params_m = d_entry.get("params_m")
                if params_m is None and isinstance(i_entry.get("params_total"), (int, float)):
                    params_m = round(float(i_entry["params_total"]) / 1e6, 2)
                by_arch[str(arch)] = {
                    "params_m": params_m,
                    "resolutions": {"384x640": r384, "1080x1920": r1080},
                }
    return by_arch


def _fmt_pct(val: float | None) -> str:
    if not isinstance(val, (int, float)):
        return "—"
    return f"{val * 100:.2f}%"


def _fmt_min(sec: float | None) -> str:
    if not isinstance(sec, (int, float)) or sec < 0:
        return "—"
    return f"{sec / 60.0:.1f}m"


def generate_distill_report(
    cfg: dict[str, Any],
    live_runs: dict[str, dict[str, Any]],
    *,
    teacher_info: dict[str, Any] | None = None,
    bench_by_arch: dict[str, dict[str, Any]] | None = None,
    reachable_hosts: list[str] | None = None,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    teacher_info = teacher_info or {}
    bench_by_arch = bench_by_arch or {}
    teacher_davis = teacher_info.get("davis17_jf") or (teacher_info.get("davis17") or {}).get("JF_mean")

    lines: list[str] = [
        "# Fixed-Budget ~128M HyenaND + Full Attention VOS Distillation Report",
        "",
        f"_Generated: {now}_",
        "",
        *DATA_LEAK_WARNING,
    ]
    if reachable_hosts is not None:
        lines.append(f"_Hosts queried ({len(reachable_hosts)}): {', '.join(reachable_hosts)}_")
    if isinstance(teacher_davis, (int, float)):
        ceil_parts = [f"DAVIS-17 **{teacher_davis * 100:.2f}%**"]
        for key, lbl in (
            ("mose_dev_jf", "MOSE"),
            ("ytvos19_dev_jf", "YTVOS-19"),
            ("autolabel_jf", "AutoLabel"),
        ):
            tv = teacher_info.get(key)
            if isinstance(tv, (int, float)):
                ceil_parts.append(f"{lbl} **{tv * 100:.2f}%**")
        lines.append(f"_Teacher Ceilings (`facebook/sam2.1-hiera-large`, `1024×1024`): {' | '.join(ceil_parts)}_")
    lines.append("")

    # Group runs by (group, tier) for zero-confounder apples-to-apples tables
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in live_runs.values():
        groups.setdefault((str(r.get("group", "default")), str(r.get("tier", "-"))), []).append(r)

    lines.append("## 1. Fixed-Budget Distillation Leaderboard (Grouped by Comparison Group & Hardware Tier)")
    lines.append("")
    if not groups:
        lines.append("_No distillation runs recorded yet under `/home/catid/distill_vos_env/runs`._")
        lines.append("")
    else:
        for (grp, tier), rows in sorted(groups.items()):
            lines.append(f"### Group `{grp}` — Hardware Tier `{tier}`")
            lines.append("")
            lines.append(
                "| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | "
                "% Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |"
            )
            lines.append("|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|")
            rows_sorted = sorted(
                rows,
                key=lambda x: (-(float(x["best_jf"]) if isinstance(x.get("best_jf"), (int, float)) else -1.0), x["run_id"]),
            )
            for r in rows_sorted:
                pure_s = _fmt_min(r.get("elapsed_sec") or r.get("time_budget_sec"))
                tot_s = _fmt_min(r.get("total_wall_sec")) if r.get("total_wall_sec") else _fmt_min(r.get("time_budget_sec"))
                time_col = f"{pure_s} / {tot_s}"
                best_jf = r.get("best_jf")
                ema_tag = f" `{r['best_ema']}`" if r.get("best_ema") else ""
                best_col = f"**{_fmt_pct(best_jf)}**{ema_tag}" if isinstance(best_jf, (int, float)) else "—"
                if isinstance(best_jf, (int, float)) and isinstance(teacher_davis, (int, float)) and teacher_davis > 0:
                    rec_col = f"{(best_jf / teacher_davis) * 100:.1f}%"
                else:
                    rec_col = "—"
                final_evals = (r.get("summary") or {}).get("final_evals") or {}
                d_val = (final_evals.get("davis17") or {}).get("JF_mean")
                m_val = (final_evals.get("mose_dev") or {}).get("JF_mean")
                y_val = (final_evals.get("ytvos19_dev") or {}).get("JF_mean")
                a1_val = (
                    (final_evals.get("autolabel") or final_evals.get("autolabel_val") or final_evals.get("val_autolabel"))
                    or {}
                ).get("JF_mean")
                a2_val = (final_evals.get("autolabel_v2") or {}).get("JF_mean")
                num_vals = [float(v) for v in (d_val, m_val, y_val, a1_val, a2_val) if isinstance(v, (int, float))]
                mean5_col = f"**{_fmt_pct(sum(num_vals) / len(num_vals))}**" if len(num_vals) == 5 else "—"
                d_fin = _fmt_pct(d_val)
                m_fin = _fmt_pct(m_val)
                y_fin = _fmt_pct(y_val)
                a1_fin = _fmt_pct(a1_val)
                a2_fin = _fmt_pct(a2_val)
                fin_col = (
                    f"{d_fin} / {m_fin} / {y_fin} / {a1_fin} / {a2_fin}"
                    if any(x != "—" for x in (d_fin, m_fin, y_fin, a1_fin, a2_fin))
                    else "—"
                )

                ref_d = final_evals.get("davis17") or r.get("best_val") or r.get("last_val") or {}
                flk = (
                    f"{ref_d['flicker_abs_err']:.4f}"
                    if isinstance(ref_d.get("flicker_abs_err"), (int, float))
                    else "—"
                )
                vram_s = f"{r['peak_vram_gb']:.1f}G" if isinstance(r.get("peak_vram_gb"), (int, float)) else "—"
                status_s = r["status"] + (f" ({','.join(r['flags'])})" if r.get("flags") else "")
                lines.append(
                    f"| `{r['run_id']}` | `{r['arch']}` | `{r['slot']}` | {time_col} | {r['step']} | "
                    f"{best_col} | {rec_col} | {mean5_col} | {fin_col} | {flk} | {vram_s} | {status_s} |"
                )
            lines.append("")

    # Section 2: Multi-EMA Shadow Breakdown (when parallel EMA tracking data exists)
    ema_rows: list[tuple[str, dict[str, Any]]] = []
    for rid, r in sorted(live_runs.items()):
        ema_summary = (r.get("summary") or {}).get("ema_evals") or (r.get("last_val") or {}).get("ema_results") or {}
        if isinstance(ema_summary, dict) and ema_summary:
            ema_rows.append((rid, ema_summary))
    if ema_rows:
        lines.append("## 2. Multi-EMA Shadow Comparison (DAVIS-17 J&F)")
        lines.append("")
        lines.append("| Run ID | Shadow Evaluations (`name: J&F`) |")
        lines.append("|---|---|")
        for rid, emap in ema_rows:
            parts = []
            for ename, val in sorted(emap.items()):
                jf = val.get("JF_mean") if isinstance(val, dict) else val
                if isinstance(jf, (int, float)):
                    parts.append(f"`{ename}`: {jf * 100:.2f}%")
            if parts:
                lines.append(f"| `{rid}` | {', '.join(parts)} |")
        lines.append("")

    # Section 3: Architecture Pareto Profile (from static benchmarks + best achieved DAVIS-17)
    archs_cfg = cfg.get("architectures") or {}
    if archs_cfg or bench_by_arch:
        best_by_arch: dict[str, float] = {}
        for r in live_runs.values():
            a = r.get("arch")
            jf = r.get("best_jf")
            if a and isinstance(jf, (int, float)):
                best_by_arch[a] = max(best_by_arch.get(a, -1.0), float(jf))

        lines.append("## 3. ~128M Architecture Matrix & Speed-Accuracy Pareto Profile")
        lines.append("")
        lines.append("| Arch | Family | Params (M) | `384×640` Clip / Stream FPS | `1080p` Stream FPS | Best DAVIS-17 J&F |")
        lines.append("|---|---|---:|---:|---:|---:|")
        all_archs = list(archs_cfg.keys()) + sorted(a for a in bench_by_arch.keys() if a not in archs_cfg)
        for arch in all_archs:
            fam = (archs_cfg.get(arch) or {}).get("family", "—")
            b = bench_by_arch.get(arch) or {}
            pm = (b.get("params") or {}).get("total_m") or b.get("params_m")
            r384 = (b.get("resolutions") or {}).get("384x640") or {}
            r1080 = (b.get("resolutions") or {}).get("1080x1920") or {}
            c384 = r384.get("clip_fps")
            f384 = r384.get("stream_fps")
            f1080 = r1080.get("stream_fps") or r1080.get("clip_fps")
            if isinstance(c384, (int, float)) and isinstance(f384, (int, float)):
                fps384_s = f"{c384:.1f} / {f384:.1f}"
            elif isinstance(c384, (int, float)):
                fps384_s = f"{c384:.1f} / win"
            elif isinstance(f384, (int, float)):
                fps384_s = f"— / {f384:.1f}"
            else:
                fps384_s = "—"
            lines.append(
                f"| `{arch}` | {fam} | {f'{pm:.2f}' if isinstance(pm, (int, float)) else '—'} | "
                f"{fps384_s} | "
                f"{f'{f1080:.2f}' if isinstance(f1080, (int, float)) else '—'} | "
                f"{_fmt_pct(best_by_arch.get(arch))} |"
            )
        lines.append("")

    # Section 4: Validation Trajectories
    val_runs = [(rid, r) for rid, r in sorted(live_runs.items()) if r.get("val_history")]
    if val_runs:
        lines.append("## 4. DAVIS-17 Validation Trajectories")
        lines.append("")
        for rid, r in val_runs:
            pts = []
            for v in r["val_history"]:
                jf = v.get("JF_mean") if isinstance(v.get("JF_mean"), (int, float)) else v.get("best_jf")
                if isinstance(jf, (int, float)):
                    t_el = v.get("elapsed_train_sec") or v.get("elapsed_sec")
                    lbl = f"{t_el/60.0:.1f}m/s{v.get('step', '?')}" if isinstance(t_el, (int, float)) else f"s{v.get('step', '?')}"
                    pts.append(f"`{lbl}`: {jf * 100:.2f}%")
            if pts:
                lines.append(f"- **`{rid}`** (`{r['arch']}`, `{r['slot']}`): {', '.join(pts)}")
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate VOS distillation Pareto & recipe leaderboard")
    parser.add_argument("--cluster", type=str, default=str(CLUSTER_DISTILL_YAML))
    parser.add_argument("--all-hosts", action="store_true", help="Pull live run metrics from all 6 hosts via SSH")
    parser.add_argument("--hosts", nargs="*", default=None)
    parser.add_argument("--timeout", type=int, default=12)
    parser.add_argument("--out", type=str, default=str(DISTILL_REPO_ROOT / "reports" / "DISTILL_REPORT.md"))
    parser.add_argument("--json-out", type=str, default=None, help="Optional atomic JSON dump of collected runs")
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_distill_config(args.cluster)
    hosts_filter = args.hosts
    if not args.all_hosts and not hosts_filter:
        hosts_filter = [h for h, hc in cfg["hosts"].items() if hc.get("local", False)]

    live_runs, reachable = collect_distill_runs(args.cluster, hosts_filter=hosts_filter, timeout=args.timeout)
    teacher_info = _load_teacher_ceiling()
    bench = _load_arch_benchmarks()
    md = generate_distill_report(
        cfg,
        live_runs,
        teacher_info=teacher_info,
        bench_by_arch=bench,
        reachable_hosts=reachable,
    )

    if args.json_out:
        atomic_write_json(
            args.json_out,
            {"hosts": reachable, "teacher": teacher_info, "runs": live_runs},
        )
    if args.stdout:
        print(md)
    else:
        atomic_write_text(args.out, md)
        print(f"[report_distill] Wrote {args.out} ({len(live_runs)} runs across {len(reachable)} host(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
