"""Live 6-host slot-centric & run-centric status monitor for fixed-budget VOS distillation."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

_DISTILL_ROOT = Path("/home/catid/distill_vos")
if str(_DISTILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DISTILL_ROOT))

from orchestrator.env_distill import (  # noqa: E402
    CLUSTER_DISTILL_YAML,
    build_ssh_cmd,
    is_local_host,
    load_distill_config,
    parse_gpu_list,
    ssh_env,
)


_REMOTE_PROBE_SCRIPT = r"""
import json, os, shutil, subprocess, time

out = {
    "gpus": [],
    "gpu_apps": {},
    "tmux": [],
    "runs": [],
    "home_free_gb": None,
    "home_used_pct": None,
    "now_ts": time.time(),
}
try:
    st = shutil.disk_usage("/home")
    out["home_free_gb"] = round(st.free / (1024**3), 1)
    out["home_used_pct"] = round(100.0 * st.used / max(st.total, 1), 1)
except Exception:
    pass

uuid_to_idx = {}
try:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=8,
    )
    if r.returncode == 0:
        for ln in r.stdout.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 6:
                idx = int(parts[0])
                uuid_to_idx[parts[1]] = idx
                out["gpus"].append({
                    "index": idx,
                    "util_pct": int(float(parts[2])),
                    "mem_used_mb": int(float(parts[3])),
                    "mem_total_mb": int(float(parts[4])),
                    "temp_c": int(float(parts[5])),
                })
    ra = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=8,
    )
    if ra.returncode == 0:
        for ln in ra.stdout.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 2 and parts[0] in uuid_to_idx:
                idx = str(uuid_to_idx[parts[0]])
                out["gpu_apps"].setdefault(idx, []).append(int(parts[1]))
except Exception as exc:
    out["gpu_error"] = str(exc)

try:
    r = subprocess.run(["tmux", "list-sessions", "-F", "#{session_name}"], capture_output=True, text=True, timeout=5)
    if r.returncode == 0:
        out["tmux"] = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
except Exception:
    pass

runs_dir = os.environ.get("DISTILL_RUNS_DIR", "/home/catid/distill_vos_env/runs")
if os.path.isdir(runs_dir):
    for entry in sorted(os.listdir(runs_dir)):
        if entry.startswith("_") or entry.startswith("."):
            continue
        rdir = os.path.join(runs_dir, entry)
        if not os.path.isdir(rdir):
            continue
        info = {
            "run_id": entry,
            "run_dir": rdir,
            "has_last_ckpt": os.path.isfile(os.path.join(rdir, "last.ckpt")),
            "has_best_ckpt": os.path.isfile(os.path.join(rdir, "best.ckpt")),
            "exit_code": None,
            "slot_meta": None,
            "resolved_config": None,
            "summary": None,
            "last_train": None,
            "last_val": None,
            "val_history": [],
            "metrics_mtime": None,
        }
        for key, fname, is_int in (
            ("exit_code", "exit_code", True),
            ("slot_meta", "slot_meta.json", False),
            ("resolved_config", "resolved_config.json", False),
            ("summary", "summary.json", False),
        ):
            p = os.path.join(rdir, fname)
            if os.path.isfile(p):
                try:
                    if is_int:
                        info[key] = int(open(p).read().strip())
                    else:
                        info[key] = json.load(open(p))
                except Exception:
                    pass

        m_p = os.path.join(rdir, "metrics.jsonl")
        if os.path.isfile(m_p):
            try:
                info["metrics_mtime"] = os.path.getmtime(m_p)
                with open(m_p, "r", encoding="utf-8") as fh:
                    for ln in fh:
                        ln = ln.strip()
                        if not ln:
                            continue
                        rec = json.loads(ln)
                        rtype = rec.get("type") or rec.get("event")
                        if rtype == "train":
                            info["last_train"] = rec
                        elif rtype in ("val_davis17", "val"):
                            info["last_val"] = rec
                            info["val_history"].append(rec)
            except Exception as exc:
                info["metrics_error"] = str(exc)
        out["runs"].append(info)

print(json.dumps(out))
"""


def probe_distill_host(
    host_name: str,
    host_cfg: dict[str, Any],
    defaults: dict[str, Any],
    *,
    timeout: int = 12,
) -> dict[str, Any]:
    """Collect GPU, per-GPU compute apps, tmux, and distillation run metrics from one host."""
    py = defaults["venv_python"]
    runs_dir = defaults["runs_dir"]
    cmd = (
        f"PY={shlex.quote(py)}; [ -x \"$PY\" ] || PY=python3; "
        f"DISTILL_RUNS_DIR={shlex.quote(runs_dir)} \"$PY\" -c {shlex.quote(_REMOTE_PROBE_SCRIPT)}"
    )
    try:
        if is_local_host(host_name, host_cfg):
            res = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        else:
            ssh_cmd = build_ssh_cmd(host_cfg["ssh_host"], cmd, timeout=min(timeout, 8))
            res = subprocess.run(ssh_cmd, capture_output=True, text=True, env=ssh_env(), timeout=timeout)
        if res.returncode != 0:
            return {"host": host_name, "reachable": False, "error": res.stderr.strip() or f"rc={res.returncode}"}
        data = json.loads(res.stdout.strip())
        data["host"] = host_name
        data["reachable"] = True
        return data
    except Exception as exc:
        return {"host": host_name, "reachable": False, "error": str(exc)}


def _fmt_dur(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


def _extract_best_val(summary: dict[str, Any] | None, val_history: list[dict[str, Any]], last_val: dict[str, Any]) -> tuple[float | None, str | None, dict[str, Any]]:
    """Return (best_jf, best_ema_name, best_val_rec) robustly across single-EMA & multi-EMA schemas."""
    best_jf: float | None = None
    best_ema: str | None = None
    best_rec: dict[str, Any] = {}

    if val_history:
        for rec in val_history:
            jf = rec.get("JF_mean")
            if jf is None:
                jf = rec.get("best_jf")
            if isinstance(jf, (int, float)) and (best_jf is None or float(jf) > best_jf):
                best_jf = float(jf)
                best_ema = rec.get("best_ema") or rec.get("ema_name")
                best_rec = rec
            # Also inspect per-EMA dict if present (e.g. ema_scores: {"raw": ..., "ema_0.995": ...})
            ema_map = rec.get("ema_results") or rec.get("ema_scores") or {}
            if isinstance(ema_map, dict):
                for ename, eval_obj in ema_map.items():
                    ejf = eval_obj.get("JF_mean") if isinstance(eval_obj, dict) else eval_obj
                    if isinstance(ejf, (int, float)) and (best_jf is None or float(ejf) > best_jf):
                        best_jf = float(ejf)
                        best_ema = str(ename)
                        best_rec = eval_obj if isinstance(eval_obj, dict) else {"JF_mean": float(ejf), "step": rec.get("step")}

    if summary:
        for k in ("best_davis17_jf", "best_jf"):
            v = summary.get(k)
            if isinstance(v, (int, float)) and v >= 0 and (best_jf is None or float(v) >= best_jf):
                best_jf = float(v)
        if summary.get("best_ema"):
            best_ema = str(summary["best_ema"])

    if best_jf is None and isinstance(last_val.get("best_jf"), (int, float)) and last_val["best_jf"] >= 0:
        best_jf = float(last_val["best_jf"])
    return best_jf, best_ema, best_rec


def summarize_distill_run(
    host_name: str,
    run_info: dict[str, Any],
    tmux_sessions: set[str],
    *,
    tmux_prefix: str = "dv_",
    stale_minutes: float = 15.0,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Compute status, wall-clock budget progress, EMA metrics, and anomaly flags for one distillation run."""
    rid = str(run_info["run_id"])
    sess = f"{tmux_prefix}{rid}"
    tmux_alive = sess in tmux_sessions
    summary = run_info.get("summary")
    slot_meta = run_info.get("slot_meta") or {}
    last_train = run_info.get("last_train") or {}
    last_val = run_info.get("last_val") or {}
    val_history = run_info.get("val_history") or []
    rcfg = run_info.get("resolved_config") or {}
    exit_code = run_info.get("exit_code")

    step = int(last_train.get("step", 0) or (summary or {}).get("steps_completed", 0) or 0)
    total_steps = int(
        last_train.get("total_steps")
        or (summary or {}).get("total_steps")
        or (rcfg.get("train") or {}).get("total_steps")
        or slot_meta.get("total_steps")
        or 0
    )

    budget_sec = (
        (summary or {}).get("time_budget_sec")
        or last_train.get("time_budget_sec")
        or (rcfg.get("train") or {}).get("time_budget_sec")
        or slot_meta.get("time_budget_sec")
    )
    elapsed_sec = (
        (summary or {}).get("train_elapsed_sec")
        or (summary or {}).get("pure_train_sec")
        or last_train.get("elapsed_train_sec")
        or last_train.get("elapsed_sec")
    )
    total_wall_sec = (summary or {}).get("total_wall_sec") or last_train.get("total_wall_sec")
    compile_sec = (summary or {}).get("compile_sec") or last_train.get("compile_sec")

    it_s = last_train.get("it_s")
    clips_s = last_train.get("clips_s")
    eta_sec = None
    if summary is None:
        if isinstance(budget_sec, (int, float)) and budget_sec > 0 and isinstance(elapsed_sec, (int, float)):
            eta_sec = max(0.0, float(budget_sec) - float(elapsed_sec))
        elif total_steps > step and isinstance(it_s, (int, float)) and it_s > 0:
            eta_sec = (total_steps - step) / float(it_s)

    best_jf, best_ema, best_val_rec = _extract_best_val(summary, val_history, last_val)
    nan_skips = int((summary or {}).get("nan_skips", last_train.get("nan_skips", 0)) or 0)
    stage = last_train.get("stage") or (summary or {}).get("stage") or "-"

    flags: list[str] = []
    if summary is not None and (exit_code in (None, 0)):
        status = "done"
    elif exit_code is not None and exit_code != 0:
        status = "failed"
        flags.append(f"RC={exit_code}")
    elif tmux_alive:
        status = "running"
        mtime = run_info.get("metrics_mtime")
        if mtime is not None and now_ts is not None:
            age_min = (now_ts - float(mtime)) / 60.0
            if age_min > stale_minutes:
                flags.append(f"STALE({age_min:.0f}m)")
        if (
            isinstance(budget_sec, (int, float))
            and budget_sec > 0
            and isinstance(elapsed_sec, (int, float))
            and elapsed_sec > float(budget_sec) * 1.25 + 120.0
        ):
            flags.append("BUDGET_OVERRUN")
    else:
        status = "stopped"
        if summary is None:
            flags.append("DEAD_TMUX")

    if nan_skips > 0:
        flags.append(f"NAN_SKIPS({nan_skips})")

    return {
        "run_id": rid,
        "host": host_name,
        "slot": slot_meta.get("slot") or (summary or {}).get("slot") or host_name,
        "tier": slot_meta.get("tier") or (summary or {}).get("tier") or "-",
        "gpus": slot_meta.get("gpus") or [],
        "group": slot_meta.get("group") or (summary or {}).get("group") or "default",
        "arch": (summary or {}).get("arch") or (rcfg.get("model") or {}).get("arch") or slot_meta.get("arch") or "-",
        "status": status,
        "stage": str(stage),
        "step": step,
        "total_steps": total_steps,
        "time_budget_sec": float(budget_sec) if isinstance(budget_sec, (int, float)) else None,
        "elapsed_sec": float(elapsed_sec) if isinstance(elapsed_sec, (int, float)) else None,
        "total_wall_sec": float(total_wall_sec) if isinstance(total_wall_sec, (int, float)) else None,
        "compile_sec": float(compile_sec) if isinstance(compile_sec, (int, float)) else None,
        "clips_seen": (summary or {}).get("total_clips_seen") or (summary or {}).get("clips_seen") or last_train.get("clips_seen"),
        "loss": last_train.get("loss"),
        "loss_gt": last_train.get("loss_gt"),
        "loss_feat": last_train.get("loss_feat"),
        "loss_logit": last_train.get("loss_logit"),
        "best_jf": best_jf,
        "best_ema": best_ema,
        "best_val": best_val_rec,
        "it_s": it_s if isinstance(it_s, (int, float)) else (summary or {}).get("steady_state_it_s"),
        "clips_s": clips_s if isinstance(clips_s, (int, float)) else (summary or {}).get("steady_state_clips_s"),
        "peak_vram_gb": (summary or {}).get("peak_vram_gb") or last_train.get("peak_vram_gb"),
        "nan_skips": nan_skips,
        "eta_sec": eta_sec,
        "flags": flags,
        "has_last_ckpt": bool(run_info.get("has_last_ckpt")),
        "has_best_ckpt": bool(run_info.get("has_best_ckpt")),
        "summary": summary,
        "last_val": last_val,
        "val_history": val_history,
        "slot_meta": slot_meta,
    }


def render_distill_status(
    cfg: dict[str, Any],
    host_reports: list[dict[str, Any]],
    *,
    tier_filter: str | None = None,
    idle_only: bool = False,
) -> str:
    defaults = cfg["defaults"]
    hosts = cfg["hosts"]
    slots = cfg["slots"]
    tmux_prefix = str(defaults.get("tmux_prefix", "dv_"))
    stale_min = float(defaults.get("stale_heartbeat_minutes", 15))
    idle_mem_mb = int(defaults.get("gpu_idle_mem_mb_threshold", 500))

    rep_by_host = {r["host"]: r for r in host_reports}
    all_runs: list[dict[str, Any]] = []
    running_by_slot: dict[str, list[str]] = {}

    for rep in host_reports:
        if not rep.get("reachable"):
            continue
        tmux_set = set(rep.get("tmux", []))
        for rinfo in rep.get("runs", []):
            s = summarize_distill_run(
                rep["host"],
                rinfo,
                tmux_set,
                tmux_prefix=tmux_prefix,
                stale_minutes=stale_min,
                now_ts=rep.get("now_ts"),
            )
            all_runs.append(s)
            if s["status"] == "running":
                running_by_slot.setdefault(s["slot"], []).append(s["run_id"])

    lines: list[str] = []
    lines.append("=== DISTILL VOS HARDWARE-MATCHED 2-GPU SLOT STATUS ===")
    lines.append(
        f"{'Slot':<12s} {'Tier':<10s} {'Host':<9s} {'GPUs':<6s} {'Port':<6s} {'State':<8s} "
        f"{'Slot GPUs (util/VRAM/temp)':<36s} {'/home':<8s} {'Active Run / Foreign Apps'}"
    )
    lines.append("-" * 124)

    idle_by_tier: dict[str, list[str]] = {}
    for sname, scfg in slots.items():
        if not scfg.get("canonical_2g", False):
            continue
        if tier_filter and scfg["tier"] != tier_filter:
            continue
        h = scfg["host"]
        if h not in rep_by_host:
            continue
        rep = rep_by_host[h]
        gids = parse_gpu_list(scfg["gpus"], int(hosts[h]["gpus"]))
        if not rep.get("reachable"):
            if not idle_only:
                lines.append(
                    f"{sname:<12s} {scfg['tier']:<10s} {h:<9s} {str(scfg['gpus']):<6s} "
                    f"{int(scfg['master_port']):<6d} {'OFFLINE':<8s} {rep.get('error', '')[:36]:<36s} {'-':<8s} -"
                )
            continue

        gpu_by_idx = {g["index"]: g for g in rep.get("gpus", [])}
        apps_by_idx = rep.get("gpu_apps") or {}
        slot_gpu_strs: list[str] = []
        busy_hw = False
        app_pids: list[int] = []
        for g in gids:
            gi = gpu_by_idx.get(g)
            if gi:
                slot_gpu_strs.append(f"G{g}:{gi['util_pct']:>3d}%/{gi['mem_used_mb']/1024:.1f}G/{gi['temp_c']}C")
                if gi["mem_used_mb"] > idle_mem_mb:
                    busy_hw = True
            pids = apps_by_idx.get(str(g), [])
            if pids:
                busy_hw = True
                app_pids.extend(pids)

        active_runs = running_by_slot.get(sname, [])
        if active_runs:
            state = "BUSY"
            detail = ", ".join(active_runs)
        elif busy_hw:
            state = "OCCUPIED"
            # Check if another non-dv tmux session (e.g. evos_*) is running on this host
            other_tmux = [t for t in rep.get("tmux", []) if t.startswith("evos_") or t.startswith("dv_")]
            detail = f"pids={len(set(app_pids))}" + (f" ({','.join(other_tmux[:2])})" if other_tmux else "")
        else:
            state = "IDLE"
            detail = "-"
            idle_by_tier.setdefault(scfg["tier"], []).append(sname)

        if idle_only and state != "IDLE":
            continue
        free_gb = rep.get("home_free_gb")
        free_col = f"{free_gb:.0f}G" if free_gb is not None else "-"
        lines.append(
            f"{sname:<12s} {scfg['tier']:<10s} {h:<9s} {str(scfg['gpus']):<6s} {int(scfg['master_port']):<6d} "
            f"{state:<8s} {' '.join(slot_gpu_strs):<36s} {free_col:<8s} {detail}"
        )

    lines.append("")
    if idle_by_tier:
        summary_idle = " | ".join(f"{t}: {', '.join(sl)}" for t, sl in sorted(idle_by_tier.items()))
        lines.append(f"Idle 2-GPU Slots by Tier -> {summary_idle}")
    else:
        lines.append("Idle 2-GPU Slots by Tier -> (none)")

    lines.append("")
    lines.append("=== DISTILL VOS RUNS ===")
    if not all_runs:
        lines.append("(no distillation runs found under /home/catid/distill_vos_env/runs)")
        return "\n".join(lines)

    lines.append(
        f"{'Run ID':<28s} {'Arch':<22s} {'Slot(Tier)':<19s} {'State':<8s} {'Budget':<13s} "
        f"{'Step':<7s} {'Loss':<7s} {'Best J&F(EMA)':<16s} {'it/s':<5s} {'VRAM':<6s} {'Flags'}"
    )
    lines.append("-" * 144)
    for r in sorted(all_runs, key=lambda x: (x["status"], x["group"], x["run_id"])):
        slot_col = f"{r['slot']}({r['tier']})"
        if r["time_budget_sec"]:
            el = _fmt_dur(r["elapsed_sec"]) if r["elapsed_sec"] is not None else "0s"
            bud_col = f"{el}/{_fmt_dur(r['time_budget_sec'])}"
        elif r["total_steps"]:
            bud_col = f"{r['step']}/{r['total_steps']}"
        else:
            bud_col = "-"
        loss_s = f"{r['loss']:.3f}" if isinstance(r["loss"], (int, float)) else "-"
        if isinstance(r["best_jf"], (int, float)):
            ema_tag = f"({r['best_ema'][:6]})" if r.get("best_ema") else ""
            jf_s = f"{r['best_jf']*100:.2f}%{ema_tag}"
        else:
            jf_s = "-"
        its_s = f"{r['it_s']:.2f}" if isinstance(r["it_s"], (int, float)) else "-"
        vram_s = f"{r['peak_vram_gb']:.1f}G" if isinstance(r["peak_vram_gb"], (int, float)) else "-"
        lines.append(
            f"{r['run_id'][:28]:<28s} {r['arch'][:22]:<22s} {slot_col[:19]:<19s} {r['status']:<8s} "
            f"{bud_col[:13]:<13s} {str(r['step']):<7s} {loss_s:<7s} {jf_s[:16]:<16s} "
            f"{its_s:<5s} {vram_s:<6s} {','.join(r['flags']) or '-'}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live 6-host slot & run monitor for VOS distillation")
    parser.add_argument("--cluster", type=str, default=str(CLUSTER_DISTILL_YAML))
    parser.add_argument("--hosts", nargs="*", default=None)
    parser.add_argument("--tier", type=str, default=None)
    parser.add_argument("--idle-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--timeout", type=int, default=12)
    args = parser.parse_args(argv)

    cfg = load_distill_config(args.cluster)
    defaults = cfg["defaults"]
    hosts = cfg["hosts"]
    selected = args.hosts or list(hosts.keys())
    for h in selected:
        if h not in hosts:
            raise SystemExit(f"Unknown host {h!r}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(selected))) as pool:
        futs = {pool.submit(probe_distill_host, h, hosts[h], defaults, timeout=args.timeout): h for h in selected}
        by_host = {rep["host"]: rep for rep in (f.result() for f in futs)}
    reports = [by_host[h] for h in selected]

    if args.json:
        print(json.dumps({"hosts": reports}, indent=2, sort_keys=True))
    else:
        print(render_distill_status(cfg, reports, tier_filter=args.tier, idle_only=bool(args.idle_only)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
