"""Multi-host hardware-matched 2-GPU slot launcher, topology-aware teacher sync, and wave dispatcher for VOS distillation."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

_DISTILL_ROOT = Path(__file__).resolve().parents[1]
if str(_DISTILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DISTILL_ROOT))

from orchestrator.env_distill import (  # noqa: E402
    CLUSTER_DISTILL_YAML,
    atomic_write_json,
    build_distill_env,
    build_ssh_cmd,
    format_env_exports,
    is_local_host,
    load_distill_config,
    parse_gpu_list,
    resolve_slot,
    sanitize_run_id,
    ssh_env,
)
from src.security import resolve_pinned_hf_revision  # noqa: E402


RSYNC_EXCLUDES = (
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    "runs/",
    "logs/",
    ".git/",
)


def run_host_cmd(
    host_name: str,
    host_cfg: dict[str, Any],
    cmd: str,
    *,
    timeout: int = 30,
    input_text: str | None = None,
) -> subprocess.CompletedProcess:
    """Execute a shell command locally or remotely via non-interactive SSH."""
    if is_local_host(host_name, host_cfg):
        return subprocess.run(
            ["bash", "-lc", cmd],
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    ssh_cmd = build_ssh_cmd(host_cfg["ssh_host"], cmd, timeout=min(timeout, 12))
    return subprocess.run(
        ssh_cmd,
        input=input_text,
        capture_output=True,
        text=True,
        env=ssh_env(),
        timeout=timeout,
    )


def _write_remote_file_atomic(
    host_name: str,
    host_cfg: dict[str, Any],
    target_path: str,
    content: str,
    *,
    mode: int = 0o700,
    timeout: int = 15,
) -> None:
    """Atomically write ``content`` to ``target_path`` on local or remote host via stdin."""
    if is_local_host(host_name, host_cfg):
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
        tmp.write_text(content, encoding="utf-8")
        os.chmod(tmp, mode)
        os.replace(tmp, dst)
        return
    py_script = (
        "import os, pathlib, sys; "
        "p = pathlib.Path(sys.argv[1]); "
        "p.parent.mkdir(parents=True, exist_ok=True); "
        "t = p.parent / f'.{p.name}.tmp.{os.getpid()}'; "
        "t.write_text(sys.stdin.read(), encoding='utf-8'); "
        f"os.chmod(t, {int(mode)}); "
        "os.replace(t, p)"
    )
    cmd = f"python3 -c {shlex.quote(py_script)} {shlex.quote(target_path)}"
    res = run_host_cmd(host_name, host_cfg, cmd, timeout=timeout, input_text=content)
    if res.returncode != 0:
        raise SystemExit(
            f"Failed to stage launch script {target_path!r} on {host_name!r}: {res.stderr.strip()}"
        )


def build_rsync_cmd(
    host_cfg: dict[str, Any],
    defaults: dict[str, Any],
    *,
    src_dir: str | None = None,
    dst_dir: str | None = None,
    delete: bool = True,
) -> list[str]:
    """Construct an rsync command from controller to ``host_cfg``."""
    repo_root = defaults["repo_root"].rstrip("/")
    src = (src_dir or repo_root).rstrip("/") + "/"
    dst = f"{host_cfg['ssh_host']}:{(dst_dir or repo_root).rstrip('/')}/"
    timeout = int(defaults.get("ssh_connect_timeout", 8))
    ssh_transport = f"ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout={timeout}"
    cmd = ["rsync", "-az"]
    if delete:
        cmd.append("--delete")
    cmd.extend(["-e", ssh_transport])
    for exc in RSYNC_EXCLUDES:
        cmd.extend(["--exclude", exc])
    cmd.extend([src, dst])
    return cmd


def check_gpus_idle(
    host_name: str,
    host_cfg: dict[str, Any],
    gpu_ids: list[int],
    mem_threshold_mb: int,
) -> tuple[bool, list[str]]:
    """Verify ONLY the requested slot GPU indices on ``host_name`` are idle (enables dual-slot coexistence)."""
    probe = (
        "nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits && "
        "echo '---APPS---' && "
        "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits"
    )
    res = run_host_cmd(host_name, host_cfg, probe, timeout=15)
    if res.returncode != 0:
        return False, [f"nvidia-smi probe failed on {host_name}: {res.stderr.strip()}"]

    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if "---APPS---" in lines:
        sep = lines.index("---APPS---")
        gpu_lines, app_lines = lines[:sep], lines[sep + 1 :]
    else:
        gpu_lines, app_lines = lines, []

    uuid_to_idx: dict[str, int] = {}
    mem_by_idx: dict[int, int] = {}
    for ln in gpu_lines:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            idx = int(parts[0])
            uuid_to_idx[parts[1]] = idx
            mem_by_idx[idx] = int(float(parts[2]))

    apps_by_idx: dict[int, list[str]] = {g: [] for g in gpu_ids}
    for ln in app_lines:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 2 and parts[0] in uuid_to_idx:
            idx = uuid_to_idx[parts[0]]
            if idx in apps_by_idx:
                apps_by_idx[idx].append(f"pid={parts[1]}")

    issues: list[str] = []
    for g in gpu_ids:
        mem = mem_by_idx.get(g)
        if mem is None:
            issues.append(f"{host_name}:GPU{g} not found in nvidia-smi")
            continue
        if mem > mem_threshold_mb:
            issues.append(f"{host_name}:GPU{g} has {mem} MiB used (> {mem_threshold_mb} MiB)")
        if apps_by_idx[g]:
            issues.append(f"{host_name}:GPU{g} has active compute processes: {', '.join(apps_by_idx[g])}")
    return len(issues) == 0, issues


def check_port_free(
    host_name: str,
    host_cfg: dict[str, Any],
    port: int,
    *,
    python_bin: str,
) -> tuple[bool, str]:
    """Verify localhost TCP ``port`` is unbound on ``host_name`` before starting DDP."""
    py = (
        f"import socket; s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); "
        f"s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); "
        f"s.bind(('127.0.0.1', {int(port)})); s.close(); print('PORT_OK')"
    )
    cmd = f"PY={shlex.quote(python_bin)}; [ -x \"$PY\" ] || PY=python3; \"$PY\" -c {shlex.quote(py)}"
    res = run_host_cmd(host_name, host_cfg, cmd, timeout=12)
    if res.returncode == 0 and "PORT_OK" in res.stdout:
        return True, "ok"
    return False, (res.stderr.strip() or res.stdout.strip() or f"port {port} in use")


def _tmux_session_exists(host_name: str, host_cfg: dict[str, Any], session_name: str) -> bool:
    res = run_host_cmd(host_name, host_cfg, f"tmux has-session -t {shlex.quote(session_name)} 2>/dev/null")
    return res.returncode == 0


def parse_dot_overrides(items: list[str] | None) -> dict[str, Any]:
    """Parse ``key.subkey=yaml_value`` strings into a nested dictionary."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}; expected key.subkey=value")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Empty key in --set override {item!r}")
        val = yaml.safe_load(raw_val)
        cur = out
        for p in parts[:-1]:
            nxt = cur.get(p)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[p] = nxt
            cur = nxt
        cur[parts[-1]] = val
    return out


def deep_merge_dict(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def build_derived_yaml_overlay(
    *,
    base_config_abs: str | None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build a minimal derived YAML overlay referencing ``base_config_abs`` when overrides are provided."""
    if not overrides:
        return None
    overlay: dict[str, Any] = {}
    if base_config_abs:
        overlay["base_config"] = base_config_abs
    return deep_merge_dict(overlay, overrides)


def _atomic_py_write_snippet(target_path: str, raw_bytes: bytes, python_bin: str) -> str:
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    py_write = (
        "import base64, os, pathlib; "
        f"p = pathlib.Path({target_path!r}); "
        "p.parent.mkdir(parents=True, exist_ok=True); "
        "tmp = p.with_suffix(p.suffix + f'.tmp.{os.getpid()}'); "
        f"tmp.write_bytes(base64.b64decode({b64!r})); "
        "os.replace(tmp, p)"
    )
    return f"{shlex.quote(python_bin)} -c {shlex.quote(py_write)}"


def build_distill_runner_command(
    *,
    run_id: str,
    slot_name: str,
    tier: str,
    host_name: str,
    gpu_ids: list[int],
    master_port: int,
    defaults: dict[str, Any],
    host_cfg: dict[str, Any],
    config_rel_or_abs: str | None = None,
    train_module: str | None = None,
    arch: str | None = None,
    teacher_model: str | None = None,
    time_budget_sec: int | None = None,
    total_steps: int | None = None,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    lr: float | None = None,
    seed: int | None = None,
    stage1_frac: float | None = None,
    val_every_sec: int | None = None,
    val_every_steps: int | None = None,
    ema_mode: str | None = None,
    compile_mode: str | None = None,
    train_manifest: str | None = None,
    val_autolabel_manifest: str | None = None,
    init_from: str | None = None,
    group: str | None = None,
    config_overrides: dict[str, Any] | None = None,
    extra_args: list[str] | None = None,
    extra_env: dict[str, Any] | None = None,
    no_resume: bool = False,
    final_full_eval: bool = True,
) -> tuple[str, dict[str, str], str, str, dict[str, Any] | None, dict[str, Any]]:
    """Build inner bash command, env dict, run_dir, log_path, optional YAML overlay, and slot_meta."""
    safe_id = sanitize_run_id(run_id)
    repo_root = defaults["repo_root"].rstrip("/")
    run_dir = f"{defaults['runs_dir'].rstrip('/')}/{safe_id}"
    logs_dir = defaults["logs_dir"].rstrip("/")
    log_path = f"{logs_dir}/{safe_id}.log"
    run_log_path = f"{run_dir}/train.log"

    cfg_rel = config_rel_or_abs or str(defaults.get("default_config", "configs/base_distill.yaml"))
    cfg_path_abs: str | None = (
        cfg_rel if str(cfg_rel).startswith("/") else f"{repo_root}/{cfg_rel.lstrip('./')}"
    )

    overlay = build_derived_yaml_overlay(base_config_abs=cfg_path_abs, overrides=config_overrides)
    effective_cfg_path = f"{run_dir}/effective_config.yaml" if overlay is not None else cfg_path_abs

    cuda_str = ",".join(str(g) for g in gpu_ids)
    merged_extra: dict[str, str] = {}
    if host_cfg.get("nccl_env"):
        merged_extra.update({str(k): str(v) for k, v in host_cfg["nccl_env"].items()})
    if extra_env:
        merged_extra.update({str(k): str(v) for k, v in extra_env.items()})
    env = build_distill_env(
        safe_id,
        env_root=defaults["env_root"],
        repo_root=repo_root,
        edge_video_root=defaults.get("edge_video_root", "/home/catid/edge_video"),
        data_root=defaults.get("data_root", "/home/catid/edge_video_env/data"),
        multidim_root=defaults["multidim_root"],
        nvsubq_dir=defaults["nvsubq_dir"],
        cuda_visible_devices=cuda_str,
        cuda_home=host_cfg.get("cuda_home", defaults.get("cuda_home")),
        cuda_cache_path=defaults["cuda_cache_path"],
        cuda_cache_maxsize=str(defaults.get("cuda_cache_maxsize", "4294967296")),
        master_port=master_port,
        omp_num_threads=int(defaults.get("omp_num_threads", 4)),
        extra=merged_extra or None,
    )

    module_name = train_module or str(defaults.get("train_module", "src.train_distill"))
    train_args: list[str] = ["-m", module_name, "--run-dir", run_dir]
    if effective_cfg_path:
        train_args.extend(["--config", effective_cfg_path])
    if arch:
        train_args.extend(["--arch", str(arch)])
    if teacher_model:
        train_args.extend(["--teacher", str(teacher_model)])
    if time_budget_sec is not None:
        train_args.extend(["--time-budget-sec", str(int(time_budget_sec))])
    if total_steps is not None:
        train_args.extend(["--total-steps", str(int(total_steps))])
    if batch_size is not None:
        train_args.extend(["--batch-size", str(int(batch_size))])
    if grad_accum is not None:
        train_args.extend(["--grad-accum", str(int(grad_accum))])
    if lr is not None:
        train_args.extend(["--lr", str(lr)])
    if seed is not None:
        train_args.extend(["--seed", str(int(seed))])
    if stage1_frac is not None:
        train_args.extend(["--stage1-frac", str(float(stage1_frac))])
    if val_every_sec is not None:
        train_args.extend(["--val-every-sec", str(int(val_every_sec))])
    if val_every_steps is not None:
        train_args.extend(["--val-every", str(int(val_every_steps))])
    if ema_mode:
        train_args.extend(["--ema-mode", str(ema_mode)])
    if compile_mode:
        train_args.extend(["--compile-mode", str(compile_mode)])
    if train_manifest:
        train_args.extend(["--train-manifest", str(train_manifest)])
    if val_autolabel_manifest:
        train_args.extend(["--val-autolabel-manifest", str(val_autolabel_manifest)])
    if init_from:
        train_args.extend(["--init-from", str(init_from)])
    if no_resume:
        train_args.append("--no-resume")
    if final_full_eval:
        train_args.append("--final-full-eval")
    if extra_args:
        train_args.extend(str(tok) for tok in extra_args)

    # IMPORTANT: Do NOT use --standalone because PyTorch ignores explicit --master_port under --standalone.
    # Static rendezvous with per-slot master_port guarantees dual 2-GPU jobs coexist cleanly on foureyes & ripper.
    if len(gpu_ids) == 1:
        exec_argv = [defaults["venv_python"], *train_args]
    else:
        exec_argv = [
            defaults["venv_torchrun"],
            "--nnodes=1",
            f"--nproc_per_node={len(gpu_ids)}",
            "--rdzv_backend=static",
            "--master_addr=127.0.0.1",
            f"--master_port={int(master_port)}",
            *train_args,
        ]

    slot_meta: dict[str, Any] = {
        "run_id": safe_id,
        "slot": slot_name,
        "tier": tier,
        "host": host_name,
        "ssh_host": host_cfg["ssh_host"],
        "gpu_model": host_cfg.get("gpu_model", ""),
        "gpus": gpu_ids,
        "master_port": int(master_port),
        "arch": arch,
        "group": group or "default",
        "time_budget_sec": int(time_budget_sec) if time_budget_sec is not None else None,
        "total_steps": int(total_steps) if total_steps is not None else None,
        "config": config_rel_or_abs,
        "derived_overlay": overlay,
        "run_dir": run_dir,
        "log_path": log_path,
        "launched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    cache_dirs = [
        run_dir,
        logs_dir,
        env["TMPDIR"],
        env["HF_HOME"],
        env["TORCH_HOME"],
        env["CUDA_CACHE_PATH"],
        str(Path(env["TRITON_CACHE_DIR"]).parent),
        str(Path(env["TORCHINDUCTOR_CACHE_DIR"]).parent),
    ]
    mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in cache_dirs)

    multidim_env_sh = defaults.get("multidim_env_sh", "/home/catid/multidim_env/env.sh")
    source_step = f"([ -f {shlex.quote(multidim_env_sh)} ] && source {shlex.quote(multidim_env_sh)} || true)"
    env_exports = format_env_exports(env) + f" && export PATH={shlex.quote(env['CUDA_HOME'] + '/bin')}:$PATH"

    write_steps: list[str] = [
        _atomic_py_write_snippet(
            f"{run_dir}/slot_meta.json",
            (json.dumps(slot_meta, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            defaults["venv_python"],
        )
    ]
    if overlay is not None and effective_cfg_path is not None:
        write_steps.append(
            _atomic_py_write_snippet(
                effective_cfg_path,
                yaml.safe_dump(overlay, sort_keys=False).encode("utf-8"),
                defaults["venv_python"],
            )
        )
    write_chain = " && ".join(write_steps) + " && "

    quoted_exec = " ".join(shlex.quote(tok) for tok in exec_argv)
    pid_path = shlex.quote(f"{run_dir}/launcher.pid")
    rc_path = shlex.quote(f"{run_dir}/exit_code")
    q_log = shlex.quote(log_path)
    q_run_log = shlex.quote(run_log_path)
    repo_cd = shlex.quote(repo_root)

    inner_cmd = (
        f"set -o pipefail && "
        f"{mkdir_cmd} && "
        f"{source_step} && "
        f"{env_exports} && "
        f"{write_chain}"
        f"cd {repo_cd} && "
        f"echo $$ > {pid_path} && "
        f"({quoted_exec}) 2>&1 | tee -a {q_log} {q_run_log}; "
        f"RC=${{PIPESTATUS[0]}}; echo $RC > {rc_path}; exit $RC"
    )
    return inner_cmd, env, run_dir, log_path, overlay, slot_meta


def validate_wave_fairness(
    cfg: dict[str, Any],
    wave_runs: list[dict[str, Any]],
    *,
    allow_mixed_tier: bool = False,
) -> list[dict[str, Any]]:
    """Validate slot non-overlap, port uniqueness, and strict per-group hardware-tier fairness."""
    resolved_items: list[dict[str, Any]] = []
    used_host_gpus: dict[str, set[int]] = {}
    used_host_ports: dict[str, set[int]] = {}
    seen_run_ids: set[str] = set()
    tiers_by_group: dict[str, set[str]] = {}

    for item in wave_runs:
        rid = sanitize_run_id(str(item["run_id"]))
        if rid in seen_run_ids:
            raise ValueError(f"Duplicate run_id in wave: {rid!r}")
        seen_run_ids.add(rid)

        slot_info = resolve_slot(cfg, str(item["slot"]))
        h = slot_info["host"]
        gset = used_host_gpus.setdefault(h, set())
        overlap = gset.intersection(slot_info["gpu_ids"])
        if overlap:
            raise ValueError(
                f"Wave GPU collision on host {h!r} for run {rid!r} (slot {slot_info['slot']!r}): "
                f"GPUs {sorted(overlap)} already claimed"
            )
        gset.update(slot_info["gpu_ids"])

        pset = used_host_ports.setdefault(h, set())
        port = int(item.get("master_port", slot_info["master_port"]))
        if port in pset:
            raise ValueError(f"Wave MASTER_PORT collision on host {h!r}: port {port} already claimed")
        pset.add(port)

        grp = str(item.get("group", "default"))
        tiers_by_group.setdefault(grp, set()).add(slot_info["tier"])
        resolved_items.append({**item, "_resolved_slot": slot_info, "_master_port": port, "_run_id": rid})

    if not allow_mixed_tier:
        for grp, tiers in sorted(tiers_by_group.items()):
            if len(tiers) > 1:
                raise ValueError(
                    f"Hardware-tier fairness violation in comparison group {grp!r}: "
                    f"mixed tiers {sorted(tiers)}. Assign all runs in a group to identical hardware tiers "
                    f"(e.g. maxq_2g or server_2g), or pass --allow-mixed-tier to override."
                )
    return resolved_items


def cmd_slots(args: argparse.Namespace) -> int:
    cfg = load_distill_config(args.cluster)
    defaults = cfg["defaults"]
    hosts = cfg["hosts"]
    slots = cfg["slots"]

    live_busy: dict[tuple[str, int], bool] = {}
    if args.live:
        host_names = sorted({str(s["host"]) for s in slots.values()})
        for h in host_names:
            hc = hosts[h]
            all_g = list(range(int(hc["gpus"])))
            for g in all_g:
                idle, _ = check_gpus_idle(h, hc, [g], int(defaults.get("gpu_idle_mem_mb_threshold", 500)))
                live_busy[(h, g)] = not idle

    print(f"{'Slot':<14s} {'Tier':<11s} {'Host':<10s} {'GPUs':<9s} {'Port':<7s} {'2G?':<5s} {'Live':<8s} {'GPU Model'}")
    print("-" * 104)
    for sname, s in slots.items():
        if args.tier and s["tier"] != args.tier:
            continue
        if args.only_2g and not s.get("canonical_2g", False):
            continue
        h = s["host"]
        hc = hosts[h]
        gids = parse_gpu_list(s["gpus"], int(hc["gpus"]))
        if args.live:
            is_busy = any(live_busy.get((h, g), True) for g in gids)
            live_s = "BUSY" if is_busy else "IDLE"
        else:
            live_s = "-"
        print(
            f"{sname:<14s} {s['tier']:<11s} {h:<10s} {str(s['gpus']):<9s} {int(s['master_port']):<7d} "
            f"{'yes' if s.get('canonical_2g') else 'no':<5s} {live_s:<8s} {hc.get('gpu_model', '')}"
        )
    return 0


def sync_code_to_hosts(
    cfg: dict[str, Any],
    target_hosts: list[str],
    *,
    dry_run: bool = False,
) -> None:
    defaults = cfg["defaults"]
    hosts = cfg["hosts"]
    remotes = [h for h in target_hosts if h in hosts and not is_local_host(h, hosts[h])]
    if not remotes:
        return

    def _one(h: str) -> tuple[str, bool, str]:
        hc = hosts[h]
        cmd = build_rsync_cmd(hc, defaults)
        if dry_run:
            return h, True, "[dry-run] " + " ".join(shlex.quote(x) for x in cmd)
        mk = run_host_cmd(h, hc, f"mkdir -p {shlex.quote(defaults['repo_root'])}", timeout=15)
        if mk.returncode != 0:
            return h, False, f"mkdir failed: {mk.stderr.strip()}"
        res = subprocess.run(cmd, capture_output=True, text=True, env=ssh_env(), timeout=120)
        if res.returncode != 0:
            return h, False, f"rsync failed: {res.stderr.strip()}"
        return h, True, f"synced {defaults['repo_root']} -> {h}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(remotes)) as pool:
        futs = {pool.submit(_one, h): h for h in remotes}
        for fut in concurrent.futures.as_completed(futs):
            h, ok, msg = fut.result()
            if not ok:
                raise SystemExit(f"[sync-code] FAIL on {h}: {msg}")
            print(f"[sync-code] {msg}")


def cmd_sync_code(args: argparse.Namespace) -> int:
    cfg = load_distill_config(args.cluster)
    hosts = cfg["hosts"]
    targets = args.hosts or [h for h, hc in hosts.items() if not is_local_host(h, hc)]
    for h in targets:
        if h not in hosts:
            raise SystemExit(f"Unknown host {h!r}")
    sync_code_to_hosts(cfg, targets, dry_run=bool(args.dry_run))
    return 0


def cmd_sync_teacher(args: argparse.Namespace) -> int:
    """Topology-aware HF teacher cache distribution across all 6 hosts.

    - Direct HF downloads on direct hosts (foureyes, ripper, work, loki, acorn) — avoids
      slow 100 Mbps ripper NIC & 0.9 MB/s foureyes->acorn WAN!
    - 444 MB/s LAN rsync acorn -> cashew for cashew (with automatic fallback to direct HF download).
    """
    cfg = load_distill_config(args.cluster)
    defaults = cfg["defaults"]
    hosts = cfg["hosts"]
    targets = args.hosts or list(hosts.keys())
    for h in targets:
        if h not in hosts:
            raise SystemExit(f"Unknown host {h!r}")

    repo_id = args.repo_id
    pinned_rev = resolve_pinned_hf_revision(
        repo_id,
        revision=getattr(args, "revision", None),
        require_pin_for_remote=True,
    )
    hf_dir = f"{defaults['env_root'].rstrip('/')}/cache/hf"
    tmp_dir = f"{defaults['env_root'].rstrip('/')}/tmp"
    py_bin = defaults["venv_python"]

    def _direct_download_cmd() -> str:
        py = (
            "import os; from huggingface_hub import snapshot_download; "
            f"p = snapshot_download(repo_id={repo_id!r}, revision={pinned_rev!r}, cache_dir=os.path.join(os.environ['HF_HOME'], 'hub')); "
            "print('TEACHER_SYNC_OK:', p)"
        )
        return (
            f"mkdir -p {shlex.quote(hf_dir)} {shlex.quote(tmp_dir)} && "
            f"export HF_HOME={shlex.quote(hf_dir)} TMPDIR={shlex.quote(tmp_dir)} "
            f"TEMP={shlex.quote(tmp_dir)} TMP={shlex.quote(tmp_dir)} && "
            f"{shlex.quote(py_bin)} -c {shlex.quote(py)}"
        )

    direct_hosts = [h for h in targets if hosts[h].get("hf_sync_mode", "direct") == "direct"]
    lan_hosts = [h for h in targets if hosts[h].get("hf_sync_mode") == "lan_from"]

    # Ensure LAN source host (e.g. acorn) runs before LAN target (e.g. cashew)
    for lh in lan_hosts:
        src_h = str(hosts[lh].get("hf_sync_source_host", ""))
        if src_h and src_h not in direct_hosts and src_h in hosts and src_h in targets:
            direct_hosts.append(src_h)

    def _run_direct(h: str) -> tuple[str, bool, str]:
        cmd = _direct_download_cmd()
        if args.dry_run:
            return h, True, f"[dry-run] direct HF download {repo_id} on {h}"
        res = run_host_cmd(h, hosts[h], cmd, timeout=600)
        if res.returncode == 0 and "TEACHER_SYNC_OK:" in res.stdout:
            line = [ln for ln in res.stdout.splitlines() if "TEACHER_SYNC_OK:" in ln][-1]
            return h, True, line
        return h, False, (res.stderr.strip() or res.stdout.strip() or f"rc={res.returncode}")

    if direct_hosts:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(direct_hosts)) as pool:
            futs = [pool.submit(_run_direct, h) for h in direct_hosts]
            for fut in concurrent.futures.as_completed(futs):
                h, ok, msg = fut.result()
                if not ok:
                    raise SystemExit(f"[sync-teacher] FAIL on {h}: {msg}")
                print(f"[sync-teacher] {h:<10s} {msg}")

    for lh in lan_hosts:
        hc = hosts[lh]
        src_h = str(hc.get("hf_sync_source_host", "acorn"))
        lan_target = str(hc.get("hf_sync_lan_target", lh))
        repo_cache_dir = f"{hf_dir}/hub/models--{repo_id.replace('/', '--')}"
        lan_cmd = (
            f"test -d {shlex.quote(repo_cache_dir)} && "
            f"ssh -o BatchMode=yes -o ConnectTimeout=8 {shlex.quote(lan_target)} "
            f"{shlex.quote(f'mkdir -p {hf_dir} {tmp_dir}')} && "
            f"rsync -az -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=8' "
            f"{shlex.quote(hf_dir + '/')} {shlex.quote(lan_target + ':' + hf_dir + '/')} && "
            f"echo 'TEACHER_LAN_RSYNC_OK: {src_h}->{lan_target}'"
        )
        if args.dry_run:
            print(f"[sync-teacher] [dry-run] LAN rsync {src_h} -> {lan_target}: {hf_dir}")
            continue
        res = run_host_cmd(src_h, hosts[src_h], lan_cmd, timeout=300)
        if res.returncode == 0 and "TEACHER_LAN_RSYNC_OK:" in res.stdout:
            print(f"[sync-teacher] {lh:<10s} LAN rsync OK ({src_h} -> {lan_target})")
        else:
            print(f"[sync-teacher] {lh:<10s} LAN rsync failed ({res.stderr.strip()}); falling back to direct HF download")
            _, ok, msg = _run_direct(lh)
            if not ok:
                raise SystemExit(f"[sync-teacher] FAIL fallback on {lh}: {msg}")
            print(f"[sync-teacher] {lh:<10s} {msg}")

    if not args.dry_run:
        # Strict offline HF_HUB_OFFLINE=1 verification across all targets
        def _verify_offline(h: str) -> tuple[str, bool, str]:
            py = (
                "import os; from huggingface_hub import snapshot_download; "
                f"p = snapshot_download(repo_id={repo_id!r}, revision={pinned_rev!r}, cache_dir=os.path.join(os.environ['HF_HOME'], 'hub'), local_files_only=True); "
                "print('OFFLINE_OK:', p)"
            )
            cmd = (
                f"export HF_HOME={shlex.quote(hf_dir)} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR={shlex.quote(tmp_dir)} && "
                f"{shlex.quote(py_bin)} -c {shlex.quote(py)}"
            )
            res = run_host_cmd(h, hosts[h], cmd, timeout=30)
            if res.returncode == 0 and "OFFLINE_OK:" in res.stdout:
                line = [ln for ln in res.stdout.splitlines() if "OFFLINE_OK:" in ln][-1]
                return h, True, line
            return h, False, (res.stderr.strip() or res.stdout.strip() or f"rc={res.returncode}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
            for h, ok, msg in (f.result() for f in [pool.submit(_verify_offline, t) for t in targets]):
                if not ok:
                    raise SystemExit(f"[sync-teacher] OFFLINE VERIFY FAIL on {h}: {msg}")
                print(f"[sync-teacher] [verify] {h:<10s} {msg}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    cfg = load_distill_config(args.cluster)
    defaults = cfg["defaults"]
    hosts = cfg["hosts"]
    targets = args.hosts or list(hosts.keys())

    def _check_one(h: str) -> tuple[str, bool, str]:
        hc = hosts[h]
        teacher_repos: list[str] = []
        if isinstance(args.teacher_repo, list):
            teacher_repos = [str(r) for r in args.teacher_repo if r]
        elif args.teacher_repo:
            teacher_repos = [str(args.teacher_repo)]
        extra_env = dict(hc.get("nccl_env") or {})
        if teacher_repos:
            extra_env["HF_HUB_OFFLINE"] = "1"
        env = build_distill_env(
            "verify",
            env_root=defaults["env_root"],
            repo_root=defaults["repo_root"],
            edge_video_root=defaults.get("edge_video_root", "/home/catid/edge_video"),
            data_root=defaults.get("data_root", "/home/catid/edge_video_env/data"),
            multidim_root=defaults["multidim_root"],
            nvsubq_dir=defaults["nvsubq_dir"],
            cuda_home=hc.get("cuda_home", defaults.get("cuda_home")),
            cuda_cache_path=defaults["cuda_cache_path"],
            extra=extra_env,
        )
        teacher_check = ""
        if teacher_repos:
            pinned_pairs = [
                (
                    _tr,
                    resolve_pinned_hf_revision(_tr, require_pin_for_remote=False),
                )
                for _tr in teacher_repos
            ]
            teacher_check = (
                "assert os.environ.get('HF_HUB_OFFLINE') == '1', 'HF_HUB_OFFLINE not enforced'; "
                "from huggingface_hub import snapshot_download; "
                f"[snapshot_download(repo_id=_tr, revision=_rev, cache_dir=os.path.join(os.environ['HF_HOME'], 'hub'), local_files_only=True) for _tr, _rev in {pinned_pairs!r}]; "
                f"msg += ' teachers_offline=ok({len(teacher_repos)})';"
            )
        autolabel_check = ""
        if args.check_autolabel:
            autolabel_check = (
                "aroot = pathlib.Path(os.environ['AUTOLABEL_DATA_ROOT']); "
                "assert (aroot / 'manifests' / 'val_autolabel.json').is_file(), 'missing val_autolabel.json'; "
                "msg += ' autolabel=ok';"
            )
        py_code = (
            "import os, pathlib, torch, subquadratic_ops_torch, transformers, timm; "
            "assert '13.5' not in os.environ.get('CUDA_HOME', ''); "
            "droot = pathlib.Path(os.environ['EDGE_VIDEO_DATA_ROOT']); "
            "missing = [mf for mf in ('train_clips.json', 'val_davis17.json', 'val_mose_dev.json', 'val_ytvos19_dev.json') if not (droot / 'manifests' / mf).is_file()]; "
            "assert not missing, f'missing {missing}'; "
            "msg = f'torch={torch.__version__} gpus={torch.cuda.device_count()} cuda_home={os.environ[\"CUDA_HOME\"]} data=ok'; "
            + autolabel_check
            + teacher_check
            + "print('DISTILL_VERIFY_OK:', msg)"
        )
        cmd = (
            f"mkdir -p {shlex.quote(env['TMPDIR'])} {shlex.quote(env['HF_HOME'])} "
            f"{shlex.quote(env['TORCH_HOME'])} {shlex.quote(defaults['runs_dir'])} {shlex.quote(defaults['logs_dir'])} && "
            f"{format_env_exports(env)} && "
            f"{shlex.quote(defaults['venv_python'])} -c {shlex.quote(py_code)}"
        )
        res = run_host_cmd(h, hc, cmd, timeout=60)
        if res.returncode == 0 and "DISTILL_VERIFY_OK:" in res.stdout:
            line = [ln for ln in res.stdout.splitlines() if "DISTILL_VERIFY_OK:" in ln][-1]
            return h, True, line
        return h, False, (res.stderr.strip() or res.stdout.strip() or f"rc={res.returncode}")

    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        results = {h: (ok, msg) for h, ok, msg in (f.result() for f in [pool.submit(_check_one, h) for h in targets])}

    for h in targets:
        ok, msg = results[h]
        print(f"[{'PASS' if ok else 'FAIL'}] {h:<10s} {msg}")
        if not ok:
            failed += 1
    return 1 if failed else 0


def _execute_single_launch(
    cfg: dict[str, Any],
    *,
    run_id: str,
    slot_info: dict[str, Any],
    master_port: int,
    config_path: str | None = None,
    train_module: str | None = None,
    arch: str | None = None,
    teacher_model: str | None = None,
    time_budget_sec: int | None = None,
    total_steps: int | None = None,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    lr: float | None = None,
    seed: int | None = None,
    stage1_frac: float | None = None,
    val_every_sec: int | None = None,
    val_every_steps: int | None = None,
    ema_mode: str | None = None,
    compile_mode: str | None = None,
    train_manifest: str | None = None,
    val_autolabel_manifest: str | None = None,
    init_from: str | None = None,
    group: str | None = None,
    config_overrides: dict[str, Any] | None = None,
    extra_args: list[str] | None = None,
    extra_env: dict[str, Any] | None = None,
    no_resume: bool = False,
    final_full_eval: bool = True,
    no_sync: bool = False,
    replace: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    defaults = cfg["defaults"]
    host_name = slot_info["host"]
    host_cfg = slot_info["host_cfg"]
    gpu_ids = slot_info["gpu_ids"]
    slot_name = slot_info["slot"]
    tier = slot_info["tier"]
    safe_id = sanitize_run_id(run_id)
    session_name = f"{defaults.get('tmux_prefix', 'dv_')}{safe_id}"

    inner_cmd, env, run_dir, log_path, overlay, slot_meta = build_distill_runner_command(
        run_id=safe_id,
        slot_name=slot_name,
        tier=tier,
        host_name=host_name,
        gpu_ids=gpu_ids,
        master_port=master_port,
        defaults=defaults,
        host_cfg=host_cfg,
        config_rel_or_abs=config_path,
        train_module=train_module,
        arch=arch,
        teacher_model=teacher_model,
        time_budget_sec=time_budget_sec,
        total_steps=total_steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        seed=seed,
        stage1_frac=stage1_frac,
        val_every_sec=val_every_sec,
        val_every_steps=val_every_steps,
        ema_mode=ema_mode,
        compile_mode=compile_mode,
        train_manifest=train_manifest,
        val_autolabel_manifest=val_autolabel_manifest,
        init_from=init_from,
        group=group,
        config_overrides=config_overrides,
        extra_args=extra_args,
        extra_env=extra_env,
        no_resume=no_resume,
        final_full_eval=final_full_eval,
    )
    launch_script_path = f"{run_dir}/launch_cmd.sh"
    launch_script_body = "#!/usr/bin/env bash\n" + inner_cmd + "\n"
    tmux_cmd = (
        f"tmux new-session -d -s {shlex.quote(session_name)} "
        f"{shlex.quote('bash -l ' + shlex.quote(launch_script_path))}"
    )

    rsync_cmd = None
    if not is_local_host(host_name, host_cfg) and not no_sync:
        rsync_cmd = build_rsync_cmd(host_cfg, defaults)

    plan = {
        "dry_run": bool(dry_run),
        "run_id": safe_id,
        "slot": slot_name,
        "tier": tier,
        "host": host_name,
        "ssh_host": host_cfg["ssh_host"],
        "gpus": gpu_ids,
        "master_port": int(master_port),
        "group": group or "default",
        "arch": arch,
        "teacher_model": teacher_model,
        "time_budget_sec": time_budget_sec,
        "total_steps": total_steps,
        "config": config_path,
        "derived_overlay": overlay,
        "tmux_session": session_name,
        "run_dir": run_dir,
        "log_path": log_path,
        "launch_script": launch_script_path,
        "rsync_command": " ".join(shlex.quote(x) for x in rsync_cmd) if rsync_cmd else None,
        "tmux_command": tmux_cmd,
        "inner_command": inner_cmd,
        "env": env,
    }
    if dry_run:
        return plan

    if init_from:
        chk = run_host_cmd(
            host_name,
            host_cfg,
            f"test -f {shlex.quote(str(init_from))} || test -f {shlex.quote(f'{run_dir}/last.ckpt')}",
            timeout=15,
        )
        if chk.returncode != 0:
            raise SystemExit(f"--init-from checkpoint not found on {host_name}: {init_from}")

    if _tmux_session_exists(host_name, host_cfg, session_name):
        if replace:
            run_host_cmd(host_name, host_cfg, f"tmux kill-session -t {shlex.quote(session_name)}")
        elif not force:
            raise SystemExit(
                f"tmux session {session_name!r} already exists on {host_name!r}. Use --replace or --force."
            )

    if not force:
        idle, issues = check_gpus_idle(
            host_name, host_cfg, gpu_ids, int(defaults.get("gpu_idle_mem_mb_threshold", 500))
        )
        if not idle:
            raise SystemExit(f"Slot {slot_name!r} GPU idle pre-check failed:\n  - " + "\n  - ".join(issues))
        if len(gpu_ids) > 1:
            p_ok, p_err = check_port_free(host_name, host_cfg, master_port, python_bin=defaults["venv_python"])
            if not p_ok:
                raise SystemExit(f"Slot {slot_name!r} MASTER_PORT {master_port} pre-check failed on {host_name}: {p_err}")

    if rsync_cmd is not None:
        run_host_cmd(host_name, host_cfg, f"mkdir -p {shlex.quote(defaults['repo_root'])}", timeout=15)
        res = subprocess.run(rsync_cmd, capture_output=True, text=True, env=ssh_env(), timeout=120)
        if res.returncode != 0:
            raise SystemExit(f"rsync failed on {host_name}: {res.stderr.strip()}")

    _write_remote_file_atomic(host_name, host_cfg, launch_script_path, launch_script_body)

    res = run_host_cmd(host_name, host_cfg, tmux_cmd, timeout=30)
    if res.returncode != 0:
        raise SystemExit(f"Failed to launch tmux {session_name!r} on {host_name!r}: {res.stderr.strip()}")

    atomic_write_json(Path(defaults["runs_dir"]) / "_launched" / f"{safe_id}.json", slot_meta)
    print(
        f"[launch_distill] Started {safe_id} on slot={slot_name} ({tier}) host={host_name} "
        f"GPUs={gpu_ids} port={master_port} budget={time_budget_sec}s tmux={session_name} log={log_path}"
    )
    return plan


def cmd_launch(args: argparse.Namespace) -> int:
    cfg = load_distill_config(args.cluster)
    hosts = cfg["hosts"]

    if args.slot:
        slot_info = resolve_slot(cfg, args.slot)
    else:
        if not (args.host and args.gpus):
            raise SystemExit("Provide either --slot <slot_name> or (--host <host> --gpus <ids>).")
        if args.host not in hosts:
            raise SystemExit(f"Unknown host {args.host!r}")
        hc = hosts[args.host]
        gids = parse_gpu_list(args.gpus, int(hc["gpus"]))
        slot_info = {
            "slot": f"{args.host}_custom_{'_'.join(str(g) for g in gids)}",
            "host": args.host,
            "host_cfg": hc,
            "gpu_ids": gids,
            "gpus_str": ",".join(str(g) for g in gids),
            "tier": args.tier or "custom",
            "master_port": int(args.master_port or 29540),
            "canonical_2g": len(gids) == 2,
        }

    master_port = int(args.master_port if args.master_port is not None else slot_info["master_port"])
    run_id = args.run_id or (
        f"{args.arch}_{slot_info['slot']}" if args.arch else Path(args.config or "distill_run").stem
    )
    overrides = parse_dot_overrides(args.set_override)
    extra = list(args.extra_args or [])
    if extra and extra[0] == "--":
        extra = extra[1:]

    plan = _execute_single_launch(
        cfg,
        run_id=run_id,
        slot_info=slot_info,
        master_port=master_port,
        config_path=args.config,
        train_module=args.train_module,
        arch=args.arch,
        teacher_model=args.teacher,
        time_budget_sec=args.time_budget_sec,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        seed=args.seed,
        stage1_frac=args.stage1_frac,
        val_every_sec=args.val_every_sec,
        val_every_steps=args.val_every,
        ema_mode=args.ema_mode,
        compile_mode=args.compile_mode,
        train_manifest=args.train_manifest,
        val_autolabel_manifest=args.val_autolabel_manifest,
        init_from=args.init_from,
        group=args.group,
        config_overrides=overrides or None,
        extra_args=extra or None,
        no_resume=bool(args.no_resume),
        final_full_eval=not args.no_final_full_eval,
        no_sync=bool(args.no_sync),
        replace=bool(args.replace),
        force=bool(args.force),
        dry_run=bool(args.dry_run),
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


def cmd_launch_wave(args: argparse.Namespace) -> int:
    cfg = load_distill_config(args.cluster)
    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as fh:
            manifest = yaml.safe_load(fh) or {}
        if args.wave:
            waves = manifest.get("waves") or {}
            if args.wave not in waves:
                raise SystemExit(f"Wave {args.wave!r} not found in {args.manifest}")
            wave_runs = waves[args.wave]
        else:
            wave_runs = manifest.get("runs") or manifest.get("wave") or []
    else:
        waves = cfg.get("waves") or {}
        if not args.wave or args.wave not in waves:
            raise SystemExit(f"Specify --manifest <yaml> or valid --wave in cluster_distill.yaml (found: {list(waves)})")
        wave_runs = waves[args.wave]

    if not isinstance(wave_runs, list) or not wave_runs:
        raise SystemExit("Wave manifest contains no runs.")

    validated = validate_wave_fairness(cfg, wave_runs, allow_mixed_tier=bool(args.allow_mixed_tier))

    # Sync code once across unique remote hosts before launching all slots in the wave
    if not args.no_sync:
        unique_hosts = sorted({item["_resolved_slot"]["host"] for item in validated})
        sync_code_to_hosts(cfg, unique_hosts, dry_run=bool(args.dry_run))

    plans: list[dict[str, Any]] = []
    for item in validated:
        ov = dict(item.get("overrides") or {})
        plans.append(
            _execute_single_launch(
                cfg,
                run_id=item["_run_id"],
                slot_info=item["_resolved_slot"],
                master_port=item["_master_port"],
                config_path=item.get("config"),
                train_module=item.get("train_module"),
                arch=item.get("arch"),
                teacher_model=item.get("teacher"),
                time_budget_sec=item.get("time_budget_sec", args.time_budget_sec),
                total_steps=item.get("total_steps"),
                batch_size=item.get("batch_size"),
                grad_accum=item.get("grad_accum"),
                lr=item.get("lr"),
                seed=item.get("seed"),
                stage1_frac=item.get("stage1_frac"),
                val_every_sec=item.get("val_every_sec"),
                val_every_steps=item.get("val_every"),
                ema_mode=item.get("ema_mode"),
                compile_mode=item.get("compile_mode"),
                train_manifest=item.get("train_manifest"),
                val_autolabel_manifest=item.get("val_autolabel_manifest"),
                init_from=item.get("init_from"),
                group=item.get("group"),
                config_overrides=ov or None,
                extra_args=item.get("extra_args"),
                extra_env=item.get("env"),
                no_resume=bool(item.get("no_resume", args.no_resume)),
                final_full_eval=bool(item.get("final_full_eval", not args.no_final_full_eval)),
                no_sync=True,  # already synced once above
                replace=bool(args.replace),
                force=bool(args.force),
                dry_run=bool(args.dry_run),
            )
        )

    if args.dry_run:
        print(json.dumps({"wave_runs": plans}, indent=2, sort_keys=True))
    return 0


def cmd_kill(args: argparse.Namespace) -> int:
    cfg = load_distill_config(args.cluster)
    defaults = cfg["defaults"]
    hosts = cfg["hosts"]
    if args.slot:
        host_name = resolve_slot(cfg, args.slot)["host"]
    else:
        host_name = args.host
    if not host_name or host_name not in hosts:
        raise SystemExit(f"Provide valid --host or --slot (unknown host {host_name!r})")
    host_cfg = hosts[host_name]
    session_name = f"{defaults.get('tmux_prefix', 'dv_')}{sanitize_run_id(args.run_id)}"
    if args.dry_run:
        print(f"[dry-run] Would kill tmux session {session_name!r} on {host_name!r}")
        return 0
    res = run_host_cmd(host_name, host_cfg, f"tmux kill-session -t {shlex.quote(session_name)}")
    if res.returncode != 0:
        raise SystemExit(f"Failed to kill {session_name!r} on {host_name!r}: {res.stderr.strip()}")
    print(f"[kill] Terminated {session_name} on {host_name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hardware-matched 2-GPU slot launcher for VOS distillation")
    p.add_argument("--cluster", type=str, default=str(CLUSTER_DISTILL_YAML))
    sub = p.add_subparsers(dest="subcmd", required=True)

    psl = sub.add_parser("slots", help="List hardware-matched 2-GPU / 4-GPU slots")
    psl.add_argument("--tier", type=str, default=None)
    psl.add_argument("--only-2g", action="store_true")
    psl.add_argument("--live", action="store_true", help="Probe live GPU idle status for each slot")
    psl.set_defaults(func=cmd_slots)

    psc = sub.add_parser("sync-code", help="Rsync /home/catid/distill_vos/ to remote hosts")
    psc.add_argument("--hosts", nargs="*", default=None)
    psc.add_argument("--dry-run", action="store_true")
    psc.set_defaults(func=cmd_sync_code)

    pst = sub.add_parser(
        "sync-teacher",
        help="Topology-aware HF teacher cache sync (direct on WAN/100M hosts + 444 MB/s acorn->cashew LAN)",
    )
    pst.add_argument(
        "--repo-id",
        "--teacher-repo",
        dest="repo_id",
        required=True,
        help="HuggingFace model repo ID (e.g. facebook/sam2.1-hiera-large or facebook/dinov2-with-registers-large)",
    )
    pst.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Immutable 40-char HF commit SHA (auto-resolved from hf_models_lock.json for known teachers)",
    )
    pst.add_argument("--hosts", nargs="*", default=None)
    pst.add_argument("--dry-run", action="store_true")
    pst.set_defaults(func=cmd_sync_teacher)

    pv = sub.add_parser("verify", help="Verify /home env, CUDA non-13.5, data manifests, & optional offline teacher(s)")
    pv.add_argument("--hosts", nargs="*", default=None)
    pv.add_argument(
        "--teacher-repo",
        action="append",
        default=[],
        help="HF teacher repo ID to verify with HF_HUB_OFFLINE=1 (repeatable for multi-teacher)",
    )
    pv.add_argument("--check-autolabel", action="store_true", help="Also verify val_autolabel.json under distill_vos_env/data")
    pv.set_defaults(func=cmd_verify)

    pl = sub.add_parser("launch", help="Launch a single fixed-budget distillation run onto a slot")
    pl.add_argument("--slot", type=str, default=None, help="Named slot from cluster_distill.yaml (e.g. foureyes_a)")
    pl.add_argument("--host", type=str, default=None)
    pl.add_argument("--gpus", type=str, default=None)
    pl.add_argument("--tier", type=str, default=None)
    pl.add_argument("--master-port", type=int, default=None)
    pl.add_argument("--run-id", type=str, default=None)
    pl.add_argument("--group", type=str, default="default", help="Comparison group name for fair reporting")
    pl.add_argument("--config", type=str, default=None, help="YAML config path")
    pl.add_argument("--train-module", type=str, default=None, help="Override Python module (default: src.train_distill)")
    pl.add_argument("--arch", type=str, default=None)
    pl.add_argument("--teacher", type=str, default=None)
    pl.add_argument("--time-budget-sec", type=int, default=None, help="Strict synchronized DDP wall-clock budget (sec)")
    pl.add_argument("--total-steps", type=int, default=None)
    pl.add_argument("--batch-size", type=int, default=None)
    pl.add_argument("--grad-accum", type=int, default=None)
    pl.add_argument("--lr", type=float, default=None)
    pl.add_argument("--seed", type=int, default=None)
    pl.add_argument("--stage1-frac", type=float, default=None)
    pl.add_argument("--val-every-sec", type=int, default=None)
    pl.add_argument("--val-every", type=int, default=None)
    pl.add_argument("--ema-mode", type=str, default=None)
    pl.add_argument("--compile-mode", type=str, default=None)
    pl.add_argument("--train-manifest", type=str, default=None)
    pl.add_argument("--val-autolabel-manifest", type=str, default=None)
    pl.add_argument("--init-from", type=str, default=None)
    pl.add_argument(
        "--set",
        "--override",
        dest="set_override",
        action="append",
        default=[],
        help="Overlay override key.subkey=val (YAML value)",
    )
    pl.add_argument("--no-resume", action="store_true")
    pl.add_argument("--no-final-full-eval", action="store_true")
    pl.add_argument("--no-sync", action="store_true")
    pl.add_argument("--replace", action="store_true")
    pl.add_argument("--force", action="store_true")
    pl.add_argument("--dry-run", action="store_true")
    pl.add_argument("extra_args", nargs=argparse.REMAINDER, help="Optional extra CLI args passed after --")
    pl.set_defaults(func=cmd_launch)

    pw = sub.add_parser("launch-wave", help="Launch a hardware-tier-matched wave of runs from YAML manifest")
    pw.add_argument("--manifest", type=str, default=None, help="Path to wave YAML manifest")
    pw.add_argument("--wave", type=str, default=None, help="Named wave key inside manifest or cluster_distill.yaml")
    pw.add_argument("--time-budget-sec", type=int, default=None, help="Default wall-clock budget for wave runs")
    pw.add_argument("--allow-mixed-tier", action="store_true", help="Override zero-confounder same-tier group guard")
    pw.add_argument("--no-resume", action="store_true")
    pw.add_argument("--no-final-full-eval", action="store_true")
    pw.add_argument("--no-sync", action="store_true")
    pw.add_argument("--replace", action="store_true")
    pw.add_argument("--force", action="store_true")
    pw.add_argument("--dry-run", action="store_true")
    pw.set_defaults(func=cmd_launch_wave)

    pk = sub.add_parser("kill", help="Terminate a dv_<run_id> tmux session")
    pk.add_argument("--slot", type=str, default=None)
    pk.add_argument("--host", type=str, default=None)
    pk.add_argument("--run-id", required=True)
    pk.add_argument("--dry-run", action="store_true")
    pk.set_defaults(func=cmd_kill)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
