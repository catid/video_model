#!/usr/bin/env python3
"""Hourly Read-Only Update Checker & Safe Multi-Host Syncer for `autolabel_video`.

Strictly READ-ONLY on `/home/catid/distill_vos_env/data/autolabel_video`:
  - ONLY executes read-only `git status`, `git rev-parse`, `git fetch`, `git pull --ff-only`,
    and `git lfs pull`. Never edits, commits to, creates files inside, or pushes to the repo.
  - Auto-discovers the active forwarded laptop SSH agent socket from live `tmux` sessions on
    `foureyes` (`tmux show-environment -t <session> SSH_AUTH_SOCK`), verifying ownership and
    `ssh-add -l` without ever modifying or deleting `/tmp/ssh-*` or `/tmp/tmux-*`.
  - Exits 0 cleanly (logging `AGENT_OFFLINE`) if the laptop SSH agent is temporarily offline.
  - Refreshes manifests atomically (`PID+UUID tmp + fsync + os.replace`) and syncs updated
    `autolabel_vos/` + `manifests/` to all 5 remote hosts (`loki`, `work`, `ripper`, `acorn`,
    `cashew` via 444 MB/s `acorn -> cashew` LAN) using non-destructive `--delay-updates` so
    active training runs are NEVER disrupted.

Recommended user crontab entry on `foureyes` (hourly check per #177):
  0 * * * * TMPDIR=/home/catid/distill_vos_env/tmp /home/catid/multidim_env/venv/bin/python \
    /home/catid/distill_vos/src/data/check_autolabel_updates.py --once \
    >> /home/catid/distill_vos_env/logs/autolabel_update_cron.log 2>&1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import shlex
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_DISTILL_ROOT = Path("/home/catid/distill_vos")
if str(_DISTILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DISTILL_ROOT))

from src.data.build_autolabel_manifests import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_EDGE_DATA_ROOT,
    DEFAULT_REPO_DIR,
    DEFAULT_TMP_ROOT,
    assert_home_path,
    atomic_write_json,
    build_manifests,
    sha256_file,
    verify_manifests,
)
from src.data.leakage_audit import audit_manifests as _audit_leakage_gate  # noqa: E402

DEFAULT_QUARANTINE_JSON = Path("/home/catid/distill_vos_env/leakage_audit/train_quarantine_ids.json")
DEFAULT_LOG_PATH = Path("/home/catid/distill_vos_env/logs/autolabel_update.log")
DEFAULT_LOCK_PATH = DEFAULT_TMP_ROOT / "autolabel_update.lock"
DEFAULT_CLUSTER_YAML = _DISTILL_ROOT / "orchestrator" / "cluster_distill.yaml"

# Fallback cluster host table matching orchestrator/cluster_distill.yaml
DEFAULT_HOSTS: Dict[str, Dict[str, Any]] = {
    "foureyes": {"ssh_host": "foureyes", "local": True, "sync_mode": "local", "parallel_streams": 1},
    "loki": {"ssh_host": "loki", "local": False, "sync_mode": "direct", "parallel_streams": 1},
    "work": {"ssh_host": "work", "local": False, "sync_mode": "direct", "parallel_streams": 1},
    "ripper": {"ssh_host": "ripper", "local": False, "sync_mode": "direct", "parallel_streams": 1},
    "acorn": {"ssh_host": "acorn.stratabaremetal.com", "local": False, "sync_mode": "direct", "parallel_streams": 4},
    "cashew": {
        "ssh_host": "cashew.stratabaremetal.com",
        "local": False,
        "sync_mode": "lan_from",
        "sync_source_host": "acorn",
        "sync_lan_target": "cashew",
        "parallel_streams": 1,
    },
}

MANIFEST_FILES = (
    "val_autolabel.json",
    "train_autolabel.json",
    "train_distill_clips.json",
    "manifest_stats.json",
)

V2_MANIFEST_FILES = (
    "train_autolabel_v2.json",
    "val_autolabel_v2.json",
    "val_autolabel_v2_full.json",
    "train_distill_v2_clips.json",
    "manifest_stats_v2.json",
)

V2_ANNOTATION_JSONLS = (
    "train_v2/annotations/train.jsonl",
    "train_v2/annotations/val_internal.jsonl",
)

EXP4K_ANNOTATION_JSONLS = (
    "exp_4k_v1/annotations/train.jsonl",
    "exp_4k_v1/annotations/val_internal.jsonl",
)

ACTIVE_TRAINING_TMUX_PREFIXES = ("dv_", "distill_", "evos_")

FOUREYES_MIN_FREE_BYTES = 75 * (1024**3)  # Strictly retain >= 75 GiB free on foureyes (#185)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _append_log(log_path: Path, line: str) -> None:
    assert_home_path(log_path, "log_path")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"[{_utc_now()}] {line}\n")


def _cluster_ssh_env() -> Dict[str, str]:
    """Env with cleared SSH_AUTH_SOCK so intra-cluster ~/.ssh/config keys work non-interactively."""
    env = os.environ.copy()
    env["SSH_AUTH_SOCK"] = ""
    env["TMPDIR"] = str(DEFAULT_TMP_ROOT)
    return env


def _is_valid_agent_socket(sock_path: str) -> bool:
    """Verify sock_path is a live UNIX socket owned by current UID with >=1 loaded key."""
    if not sock_path:
        return False
    p = Path(sock_path)
    try:
        st = p.stat()
    except OSError:
        return False
    if not stat.S_ISSOCK(st.st_mode):
        return False
    if st.st_uid != os.getuid():
        return False
    env = os.environ.copy()
    env["SSH_AUTH_SOCK"] = sock_path
    try:
        res = subprocess.run(["ssh-add", "-l"], env=env, capture_output=True, text=True, timeout=5)
    except Exception:
        return False
    return res.returncode == 0 and bool(res.stdout.strip())


def discover_live_tmux_ssh_agent() -> Optional[str]:
    """Discover a live forwarded SSH_AUTH_SOCK from active tmux sessions (strictly read-only)."""
    candidates: List[str] = []
    seen: set[str] = set()

    def _add(val: Optional[str]) -> None:
        if not val:
            return
        v = val.strip()
        if v.startswith("SSH_AUTH_SOCK="):
            v = v.split("=", 1)[1].strip()
        if v and not v.startswith("-") and v not in seen:
            seen.add(v)
            candidates.append(v)

    # 1. Check active tmux sessions first (attached sessions prioritized)
    try:
        ls_proc = subprocess.run(
            ["tmux", "ls", "-F", "#{session_attached}\t#{session_name}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if ls_proc.returncode == 0:
            sessions: List[Tuple[int, str]] = []
            for ln in ls_proc.stdout.splitlines():
                parts = ln.split("\t", 1)
                if len(parts) == 2:
                    sessions.append((int(parts[0] or 0), parts[1].strip()))
            # Attached sessions first, then session '0', then others
            sessions.sort(key=lambda item: (-item[0], 0 if item[1] == "0" else 1, item[1]))
            for _att, sname in sessions:
                se = subprocess.run(
                    ["tmux", "show-environment", "-t", sname, "SSH_AUTH_SOCK"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if se.returncode == 0:
                    _add(se.stdout)
    except Exception:
        pass

    # 2. Global tmux environment
    try:
        ge = subprocess.run(
            ["tmux", "show-environment", "-g", "SSH_AUTH_SOCK"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if ge.returncode == 0:
            _add(ge.stdout)
    except Exception:
        pass

    # 3. Current process environment
    _add(os.environ.get("SSH_AUTH_SOCK"))

    for cand in candidates:
        if _is_valid_agent_socket(cand):
            return cand
    return None


def load_cluster_hosts(cluster_yaml: Path = DEFAULT_CLUSTER_YAML) -> Dict[str, Dict[str, Any]]:
    """Load cluster host topology from cluster_distill.yaml (fallback to DEFAULT_HOSTS)."""
    if not cluster_yaml.is_file():
        return dict(DEFAULT_HOSTS)
    try:
        import yaml

        cfg = yaml.safe_load(cluster_yaml.read_text(encoding="utf-8"))
        out: Dict[str, Dict[str, Any]] = {}
        for name, hcfg in (cfg.get("hosts") or {}).items():
            sync_mode = "local" if hcfg.get("local") else hcfg.get("hf_sync_mode", "direct")
            out[name] = {
                "ssh_host": hcfg.get("ssh_host", name),
                "local": bool(hcfg.get("local", False)),
                "sync_mode": sync_mode,
                "sync_source_host": hcfg.get("hf_sync_source_host", "acorn"),
                "sync_lan_target": hcfg.get("hf_sync_lan_target", name),
                "parallel_streams": 4 if hcfg.get("wan_from_controller_mbps") else 1,
            }
        return out or dict(DEFAULT_HOSTS)
    except Exception:
        return dict(DEFAULT_HOSTS)


def _ssh_run(ssh_host: str, remote_cmd: str, *, timeout: int = 300) -> subprocess.CompletedProcess:
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=10",
        ssh_host,
        remote_cmd,
    ]
    return subprocess.run(cmd, env=_cluster_ssh_env(), capture_output=True, text=True, timeout=timeout)


def _run_on_host(host_name: str, host_cfg: Mapping[str, Any], cmd: str, *, timeout: int = 60) -> subprocess.CompletedProcess:
    if host_cfg.get("local"):
        return subprocess.run(["bash", "-lc", cmd], env=_cluster_ssh_env(), capture_output=True, text=True, timeout=timeout)
    return _ssh_run(str(host_cfg["ssh_host"]), cmd, timeout=timeout)


def detect_active_training_hosts(
    all_hosts: Mapping[str, Mapping[str, Any]],
    target_names: Optional[Sequence[str]] = None,
    *,
    tmux_prefixes: Sequence[str] = ACTIVE_TRAINING_TMUX_PREFIXES,
) -> Dict[str, List[str]]:
    """Detect active distillation/VOS training tmux sessions or train_distill processes on hosts.

    Returns ``{host_name: [reasons...]}`` for every host that currently has active training.
    If a host is unreachable, conservatively treats it as unknown/skipped only on timeout? No:
    we check cleanly with short timeout and return exact session names / process matches.
    """
    names = list(target_names) if target_names else list(all_hosts.keys())
    probe_py = (
        "import json, subprocess; "
        "out={'tmux': [], 'procs': []}; "
        "r=subprocess.run(['tmux','list-sessions','-F','#{session_name}'], capture_output=True, text=True, timeout=5); "
        "out['tmux']=[ln.strip() for ln in r.stdout.splitlines() if ln.strip()] if r.returncode==0 else []; "
        "p=subprocess.run(['ps','-eo','pid=,args='], capture_output=True, text=True, timeout=5); "
        "out['procs']=[ln.strip() for ln in p.stdout.splitlines() if ('src.train_distill' in ln or 'train_distill.py' in ln or 'src.train ' in ln) and 'check_autolabel_updates' not in ln and 'ps -eo' not in ln and not (ln.split(None, 1)[1].lstrip().startswith(('ssh ', 'bash -c ssh ')) if len(ln.split(None, 1)) > 1 else False)] if p.returncode==0 else []; "
        "print(json.dumps(out))"
    )
    cmd = f"python3 -c {shlex.quote(probe_py)}"

    def _probe_one(h: str) -> Tuple[str, List[str]]:
        hc = all_hosts[h]
        try:
            res = _run_on_host(h, hc, cmd, timeout=15)
            if res.returncode != 0 or not res.stdout.strip():
                return h, []
            data = json.loads(res.stdout.strip().splitlines()[-1])
        except Exception:
            return h, []
        reasons: List[str] = []
        for sname in data.get("tmux") or []:
            if any(str(sname).startswith(pfx) for pfx in tmux_prefixes):
                reasons.append(f"tmux:{sname}")
        for pline in data.get("procs") or []:
            pid = str(pline).split(None, 1)[0]
            reasons.append(f"proc:pid={pid}")
        return h, reasons

    active: Dict[str, List[str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(names))) as pool:
        for h, reasons in pool.map(_probe_one, names):
            if reasons:
                active[h] = reasons
    return active


def probe_v2_release_fingerprint(
    host_name: str,
    host_cfg: Mapping[str, Any],
    rel_dir: Path,
    *,
    include_exp4k: bool = True,
) -> Dict[str, Any]:
    """Read dataset.json tag + annotations_sha256 + exact SHA256 of every .jsonl file on ``host_name``."""
    req_jsonls = list(V2_ANNOTATION_JSONLS) + (list(EXP4K_ANNOTATION_JSONLS) if include_exp4k else [])
    py = (
        "import hashlib, json, pathlib; "
        f"root = pathlib.Path({str(rel_dir)!r}); "
        "ds_p = root / 'dataset.json'; "
        "out = {'ok': False, 'tag': None, 'annotations_sha256': None, 'media_sha256': None, 'jsonl_sha256': {}, 'missing': []}; "
        "d = json.loads(ds_p.read_text(encoding='utf-8')) if ds_p.is_file() else None; "
        "(out.__setitem__('tag', d.get('tag')), out.__setitem__('annotations_sha256', d.get('annotations_sha256')), out.__setitem__('media_sha256', d.get('media_sha256'))) if isinstance(d, dict) else out['missing'].append('dataset.json'); "
        f"req = {req_jsonls!r}; "
        "[out['jsonl_sha256'].__setitem__(rf, hashlib.sha256((root / rf).read_bytes()).hexdigest()) if (root / rf).is_file() else out['missing'].append(rf) for rf in req]; "
        "out['ok'] = bool(out['tag']) and (not out['missing']); "
        "print(json.dumps(out))"
    )
    res = _run_on_host(host_name, host_cfg, f"python3 -c {shlex.quote(py)}", timeout=60)
    if res.returncode != 0 or not res.stdout.strip():
        return {"ok": False, "error": (res.stderr.strip() or res.stdout.strip() or f"rc={res.returncode}")[:200]}
    try:
        return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"ok": False, "error": f"json parse failed: {exc}"}


def fingerprints_match(ref_fp: Mapping[str, Any], dst_fp: Mapping[str, Any]) -> Tuple[bool, str]:
    """Verify destination release tag, annotations_sha256, and every .jsonl SHA256 match reference."""
    if not ref_fp.get("ok"):
        return False, f"reference fingerprint invalid: {ref_fp.get('error') or ref_fp.get('missing')}"
    if not dst_fp.get("ok"):
        return False, f"target fingerprint invalid: {dst_fp.get('error') or dst_fp.get('missing')}"
    if ref_fp.get("tag") != dst_fp.get("tag"):
        return False, f"tag mismatch: ref={ref_fp.get('tag')} dst={dst_fp.get('tag')}"
    if ref_fp.get("annotations_sha256") != dst_fp.get("annotations_sha256"):
        return (
            False,
            f"annotations_sha256 mismatch: ref={str(ref_fp.get('annotations_sha256'))[:12]} "
            f"dst={str(dst_fp.get('annotations_sha256'))[:12]}",
        )
    ref_j = ref_fp.get("jsonl_sha256") or {}
    dst_j = dst_fp.get("jsonl_sha256") or {}
    mismatches = [k for k, v in ref_j.items() if dst_j.get(k) != v]
    if mismatches:
        return False, f"jsonl sha256 mismatch on {mismatches}"
    return True, f"tag={dst_fp.get('tag')} jsonl_match({len(ref_j)}/{len(ref_j)})"


def _rsync_dir(
    src_dir: Path,
    ssh_host: str,
    dst_dir: str,
    *,
    dry_run: bool = False,
    parallel_streams: int = 1,
    timeout: int = 1800,
) -> Tuple[bool, str]:
    """Non-destructive atomic-ish rsync (`--delay-updates`, NO `--delete`) safe during live training.

    Supports multi-stream parallel shard rsync (`parallel_streams > 1`) for high-latency WAN links
    like `foureyes -> acorn` (observed ~14.5 MB/s with 4 streams vs ~2.4 MB/s single-stream).
    """
    if dry_run:
        return True, f"[dry-run] rsync (streams={parallel_streams}) {src_dir}/ -> {ssh_host}:{dst_dir}/"
    ssh_opts = "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -T -c aes128-gcm@openssh.com"
    base_cmd = [
        "rsync",
        "-a",
        "--delay-updates",
        "--partial-dir=.rsync-partial",
        "--exclude=.*.tmp.*",
        "--exclude=.rsync-partial",
        "-e",
        ssh_opts,
    ]

    if parallel_streams > 1 and (src_dir / "JPEGImages").is_dir() and (src_dir / "Annotations").is_dir():
        rel_items: List[str] = []
        for sub in ("JPEGImages", "Annotations"):
            for clip_d in sorted((src_dir / sub).iterdir()):
                if clip_d.is_dir():
                    rel_items.append(f"{sub}/{clip_d.name}")
        if len(rel_items) >= parallel_streams:
            shards = [rel_items[i::parallel_streams] for i in range(parallel_streams)]

            def _run_shard(items: List[str]) -> Tuple[bool, str]:
                cmd = base_cmd + [
                    "--files-from=-",
                    "--recursive",
                    f"{str(src_dir).rstrip('/')}/",
                    f"{ssh_host}:{dst_dir.rstrip('/')}/",
                ]
                res = subprocess.run(
                    cmd,
                    input="\n".join(items) + "\n",
                    env=_cluster_ssh_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if res.returncode != 0:
                    return False, (res.stderr.strip() or res.stdout.strip() or f"rsync rc={res.returncode}")
                return True, "ok"

            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_streams) as pool:
                shard_results = list(pool.map(_run_shard, shards))
            errs = [m for ok, m in shard_results if not ok]
            if errs:
                return False, "; ".join(errs[:2])
            return True, f"ok({parallel_streams}-stream)"

    cmd = base_cmd + [
        f"{str(src_dir).rstrip('/')}/",
        f"{ssh_host}:{dst_dir.rstrip('/')}/",
    ]
    res = subprocess.run(cmd, env=_cluster_ssh_env(), capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        return False, (res.stderr.strip() or res.stdout.strip() or f"rsync rc={res.returncode}")
    return True, "ok"


def _ensure_remote_symlinks_cmd(data_root: Path, edge_data_root: Path) -> str:
    droot = shlex.quote(str(data_root))
    eroot = shlex.quote(str(edge_data_root))
    parts = [
        f"mkdir -p {droot}/autolabel_vos {droot}/manifests /home/catid/distill_vos_env/tmp /home/catid/distill_vos_env/logs",
        f"for ds in davis17 mose ytvos19; do if [ -d {eroot}/$ds ]; then ln -sfn {eroot}/$ds {droot}/$ds; fi; done",
    ]
    return " && ".join(parts)


def sync_autolabel_to_cluster(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    edge_data_root: Path = DEFAULT_EDGE_DATA_ROOT,
    hosts: Optional[Sequence[str]] = None,
    cluster_yaml: Path = DEFAULT_CLUSTER_YAML,
    dry_run: bool = False,
    verify_sha256: bool = True,
    allow_during_training: bool = False,
) -> Dict[str, Any]:
    """Safely mirror autolabel_vos/ + manifests/ across all cluster hosts (acorn -> cashew LAN)."""
    all_hosts = load_cluster_hosts(cluster_yaml)
    target_names = list(hosts) if hosts else list(all_hosts.keys())
    for h in target_names:
        if h not in all_hosts:
            raise ValueError(f"Unknown host {h!r}; valid: {sorted(all_hosts.keys())}")

    active_training: Dict[str, List[str]] = {}
    if not dry_run and not allow_during_training:
        active_training = detect_active_training_hosts(all_hosts, target_names)

    vos_dir = data_root / "autolabel_vos"
    m_dir = data_root / "manifests"
    if not dry_run:
        if not vos_dir.is_dir():
            raise FileNotFoundError(f"Missing materialized autolabel_vos dir: {vos_dir}")
        for mf in MANIFEST_FILES:
            if not (m_dir / mf).is_file():
                raise FileNotFoundError(f"Missing manifest: {m_dir / mf}")

    local_shas = {mf: sha256_file(m_dir / mf) for mf in MANIFEST_FILES if (m_dir / mf).is_file()}

    remote_direct = [
        h
        for h in target_names
        if not all_hosts[h]["local"] and all_hosts[h].get("sync_mode") != "lan_from" and h not in active_training
    ]
    remote_lan = [
        h
        for h in target_names
        if not all_hosts[h]["local"] and all_hosts[h].get("sync_mode") == "lan_from" and h not in active_training
    ]

    # Ensure LAN source host (e.g. acorn) is synced before LAN target (e.g. cashew)
    for lh in remote_lan:
        src_h = str(all_hosts[lh].get("sync_source_host", "acorn"))
        if src_h in all_hosts and not all_hosts[src_h]["local"] and src_h not in remote_direct and src_h in target_names and src_h not in active_training:
            remote_direct.append(src_h)

    results: Dict[str, Dict[str, Any]] = {}
    for h in target_names:
        if h in active_training:
            results[h] = {
                "ok": True,
                "deferred": True,
                "deferred_active_training": True,
                "mode": "deferred_active_training",
                "detail": f"active training detected: {active_training[h]}",
            }
        elif all_hosts[h]["local"]:
            results[h] = {"ok": True, "mode": "local", "detail": "controller_source"}

    def _sync_direct_host(h: str) -> Tuple[str, Dict[str, Any]]:
        t0 = time.perf_counter()
        ssh_host = str(all_hosts[h]["ssh_host"])
        if dry_run:
            return h, {"ok": True, "mode": "direct", "detail": f"[dry-run] sync -> {ssh_host}:{data_root}"}
        prep = _ssh_run(ssh_host, _ensure_remote_symlinks_cmd(data_root, edge_data_root), timeout=30)
        if prep.returncode != 0:
            return h, {"ok": False, "mode": "direct", "detail": f"mkdir/symlink failed: {prep.stderr.strip()}"}

        # Sync image/mask files FIRST so manifests never reference unsynced files!
        n_streams = int(all_hosts[h].get("parallel_streams", 1))
        ok_vos, msg_vos = _rsync_dir(
            vos_dir, ssh_host, str(vos_dir), dry_run=False, parallel_streams=n_streams, timeout=3600
        )
        if not ok_vos:
            return h, {"ok": False, "mode": "direct", "detail": f"autolabel_vos rsync failed: {msg_vos}"}

        # Sync manifests SECOND with --delay-updates (atomic rename per file!)
        ok_m, msg_m = _rsync_dir(m_dir, ssh_host, str(m_dir), dry_run=False, timeout=180)
        if not ok_m:
            return h, {"ok": False, "mode": "direct", "detail": f"manifests rsync failed: {msg_m}"}

        return h, {"ok": True, "mode": "direct", "elapsed_s": round(time.perf_counter() - t0, 2), "detail": "ok"}

    if remote_direct:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(remote_direct)) as pool:
            for h, res in pool.map(_sync_direct_host, remote_direct):
                results[h] = res

    # LAN relay (acorn -> cashew at 444 MB/s!)
    for lh in remote_lan:
        t0 = time.perf_counter()
        hc = all_hosts[lh]
        src_h = str(hc.get("sync_source_host", "acorn"))
        lan_target = str(hc.get("sync_lan_target", lh))
        src_ssh = str(all_hosts[src_h]["ssh_host"])
        if dry_run:
            results[lh] = {
                "ok": True,
                "mode": f"lan_from:{src_h}",
                "detail": f"[dry-run] LAN rsync {src_h} -> {lan_target}:{data_root}",
            }
            continue
        if src_h in results and not results[src_h].get("ok"):
            results[lh] = {"ok": False, "mode": f"lan_from:{src_h}", "detail": f"source {src_h} failed"}
            continue
        prep_cmd = _ensure_remote_symlinks_cmd(data_root, edge_data_root)
        rsync_ssh = "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -T -c aes128-gcm@openssh.com"
        lan_cmd = (
            f"ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 {shlex.quote(lan_target)} "
            f"{shlex.quote(prep_cmd)} && "
            f"rsync -a --delay-updates --partial-dir=.rsync-partial --exclude='.*.tmp.*' --exclude='.rsync-partial' -e {shlex.quote(rsync_ssh)} "
            f"{shlex.quote(str(vos_dir) + '/')} {shlex.quote(lan_target + ':' + str(vos_dir) + '/')} && "
            f"rsync -a --delay-updates --partial-dir=.rsync-partial --exclude='.*.tmp.*' --exclude='.rsync-partial' -e {shlex.quote(rsync_ssh)} "
            f"{shlex.quote(str(m_dir) + '/')} {shlex.quote(lan_target + ':' + str(m_dir) + '/')} && "
            f"echo LAN_SYNC_OK"
        )
        res = _ssh_run(src_ssh, lan_cmd, timeout=600)
        if res.returncode == 0 and "LAN_SYNC_OK" in res.stdout:
            results[lh] = {
                "ok": True,
                "mode": f"lan_from:{src_h}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "detail": f"LAN rsync {src_h}->{lan_target} ok",
            }
        else:
            results[lh] = {
                "ok": False,
                "mode": f"lan_from:{src_h}",
                "detail": (res.stderr.strip() or res.stdout.strip() or f"rc={res.returncode}"),
            }

    # Verify exact SHA256 parity across all synced hosts
    if verify_sha256 and not dry_run:
        def _check_sha(h: str) -> Tuple[str, bool, str]:
            if all_hosts[h]["local"]:
                return h, True, "sha256_match(4/4)"
            if not results.get(h, {}).get("ok"):
                return h, False, "skipped_failed_sync"
            if results.get(h, {}).get("deferred"):
                return h, True, "deferred_background_sync"
            ssh_host = str(all_hosts[h]["ssh_host"])
            files_arg = " ".join(shlex.quote(str(m_dir / mf)) for mf in MANIFEST_FILES)
            chk = _ssh_run(ssh_host, f"sha256sum {files_arg}", timeout=30)
            if chk.returncode != 0:
                return h, False, f"sha256sum failed: {chk.stderr.strip()}"
            remote_shas: Dict[str, str] = {}
            for ln in chk.stdout.splitlines():
                parts = ln.split()
                if len(parts) >= 2:
                    remote_shas[Path(parts[1]).name] = parts[0]
            mismatches = [mf for mf in MANIFEST_FILES if remote_shas.get(mf) != local_shas.get(mf)]
            if mismatches:
                return h, False, f"sha256 mismatch on {mismatches}"
            return h, True, f"sha256_match({len(MANIFEST_FILES)}/{len(MANIFEST_FILES)})"

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_names)) as pool:
            for h, ok, detail in pool.map(_check_sha, target_names):
                results[h]["sha256_ok"] = ok
                results[h]["sha256_detail"] = detail
                if not ok:
                    results[h]["ok"] = False

    return {
        "all_ok": all(r.get("ok", False) for r in results.values()),
        "local_manifest_sha256": local_shas,
        "hosts": results,
    }


def _host_free_bytes(host_name: str, host_cfg: Mapping[str, Any], path: Path = Path("/home/catid")) -> int:
    if host_cfg.get("local"):
        st = os.statvfs(path)
        return int(st.f_bavail * st.f_frsize)
    res = _ssh_run(str(host_cfg["ssh_host"]), f"df -B1 --output=avail {shlex.quote(str(path))} | tail -n 1", timeout=20)
    if res.returncode != 0:
        raise RuntimeError(f"df failed on {host_name}: {res.stderr.strip()}")
    return int(res.stdout.strip())


def sync_v2_release_from_loki(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    release_subdir: str = "labeled_video_release",
    hosts: Optional[Sequence[str]] = None,
    cluster_yaml: Path = DEFAULT_CLUSTER_YAML,
    include_exp4k: bool = True,
    dry_run: bool = False,
    min_foureyes_free_bytes: int = FOUREYES_MIN_FREE_BYTES,
    allow_during_training: bool = False,
) -> Dict[str, Any]:
    """Mirror restored `labeled_video_release` TARs + `*_v2*.json` manifests across the 6-host cluster.

    Hardened safety invariants (#208):
      - Defers any host with active training unless ``allow_during_training=True``.
      - Uses ``--checksum`` for small annotation/metadata files so `.jsonl` updates are never missed.
      - Enforces exact ``dataset.json`` ``tag`` + ``annotations_sha256`` + all ``.jsonl`` SHA256 match
        against ``loki`` BEFORE and AFTER pushing ``V2_MANIFEST_FILES`` to any host so a slow/stale
        host can NEVER receive mismatched manifest byte offsets.
    """
    all_hosts = load_cluster_hosts(cluster_yaml)
    target_names = list(hosts) if hosts else list(all_hosts.keys())
    rel_dir = data_root / release_subdir
    m_dir = data_root / "manifests"

    active_training: Dict[str, List[str]] = {}
    if not dry_run and not allow_during_training:
        active_training = detect_active_training_hosts(all_hosts, target_names)

    # Probe loki's reference release fingerprint BEFORE doing any sync
    ref_fp: Dict[str, Any] = {}
    if not dry_run:
        ref_fp = probe_v2_release_fingerprint("loki", all_hosts["loki"], rel_dir, include_exp4k=include_exp4k)
        if not ref_fp.get("ok"):
            raise RuntimeError(f"Reference release on loki invalid: {ref_fp}")

    # Measure exact size of train_v2 (+ exp_4k_v1) on loki
    sub_list = ["train_v2", "dataset.json", "annotation_manifest.json", "notices"]
    if include_exp4k:
        sub_list.append("exp_4k_v1")
    meta_sub_list = ["dataset.json", "annotation_manifest.json", "notices", "train_v2/annotations"]
    if include_exp4k:
        meta_sub_list.append("exp_4k_v1/annotations")
    size_cmd = (
        f"cd {shlex.quote(str(rel_dir))} && du -sb {' '.join(shlex.quote(s) for s in sub_list if s)} 2>/dev/null "
        "| awk '{sum += $1} END {print sum+0}'"
    )
    sz_res = _ssh_run(str(all_hosts["loki"]["ssh_host"]), size_cmd, timeout=30)
    if sz_res.returncode != 0 or not sz_res.stdout.strip().isdigit():
        raise RuntimeError(f"Could not measure {rel_dir} on loki: {sz_res.stderr.strip()}")
    payload_bytes = int(sz_res.stdout.strip())

    # Check foureyes disk budget strictly BEFORE copying!
    foureyes_free_before = _host_free_bytes("foureyes", all_hosts["foureyes"])
    existing_local_bytes = 0
    if rel_dir.is_dir():
        existing_local_bytes = int(
            subprocess.check_output(["du", "-sb", str(rel_dir)], text=True).split()[0]
        )
    projected_delta = max(0, payload_bytes - existing_local_bytes)
    foureyes_free_after = foureyes_free_before - projected_delta

    results: Dict[str, Dict[str, Any]] = {}
    for h in target_names:
        if h in active_training:
            results[h] = {
                "ok": True,
                "deferred": True,
                "deferred_active_training": True,
                "mode": "deferred_active_training",
                "detail": f"active training detected: {active_training[h]}",
            }

    ssh_fast = "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -T -c aes128-gcm@openssh.com"

    def _verify_pre_manifest_gate(dst_host: str) -> Tuple[bool, str]:
        dst_fp = probe_v2_release_fingerprint(dst_host, all_hosts[dst_host], rel_dir, include_exp4k=include_exp4k)
        return fingerprints_match(ref_fp, dst_fp)

    def _rsync_from_loki(dst_host: str, dst_is_local: bool) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if dst_host in active_training:
            return results[dst_host]
        if dry_run:
            return {"ok": True, "mode": "loki_lan", "detail": f"[dry-run] loki -> {dst_host} ({payload_bytes/1e9:.2f} GB)"}
        loki_ssh = str(all_hosts["loki"]["ssh_host"])
        if dst_is_local:
            if foureyes_free_after < min_foureyes_free_bytes:
                return {
                    "ok": False,
                    "skipped_disk_guard": True,
                    "mode": "loki_lan",
                    "detail": (
                        f"Disk guard: foureyes free_after={foureyes_free_after/(1024**3):.1f} GiB "
                        f"< {min_foureyes_free_bytes/(1024**3):.1f} GiB"
                    ),
                }
            rel_dir.mkdir(parents=True, exist_ok=True)
            m_dir.mkdir(parents=True, exist_ok=True)
            # Pull directly from loki onto foureyes over 10 GbE!
            for sub in sub_list:
                src_spec = f"{loki_ssh}:{rel_dir}/{sub}"
                cmd = [
                    "rsync",
                    "-a",
                    "--delay-updates",
                    "--partial-dir=.rsync-partial",
                    "--exclude=.*.tmp.*",
                    "-e",
                    ssh_fast,
                    src_spec,
                    f"{str(rel_dir)}/",
                ]
                proc = subprocess.run(cmd, env=_cluster_ssh_env(), capture_output=True, text=True, timeout=1800)
                if proc.returncode != 0:
                    return {"ok": False, "mode": "loki_lan", "detail": proc.stderr.strip()[:300]}
            # Checksum-verify annotations/metadata before pushing manifests
            for msub in meta_sub_list:
                dst_parent = str((rel_dir / msub).parent) + "/"
                proc_c = subprocess.run(
                    ["rsync", "-a", "--checksum", "--delay-updates", "-e", ssh_fast, f"{loki_ssh}:{rel_dir}/{msub}", dst_parent],
                    env=_cluster_ssh_env(),
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                if proc_c.returncode != 0:
                    return {"ok": False, "mode": "loki_lan", "detail": proc_c.stderr.strip()[:300]}
            fp_ok, fp_msg = _verify_pre_manifest_gate("foureyes")
            if not fp_ok:
                return {"ok": False, "mode": "loki_lan", "detail": f"pre-manifest gate failed: {fp_msg}"}
            # Pull v2 manifests ONLY after dataset.json tag + .jsonl SHA256 gate passes!
            for mf in V2_MANIFEST_FILES:
                cmd = [
                    "rsync",
                    "-a",
                    "--delay-updates",
                    "-e",
                    ssh_fast,
                    f"{loki_ssh}:{m_dir}/{mf}",
                    f"{str(m_dir)}/{mf}",
                ]
                proc = subprocess.run(cmd, env=_cluster_ssh_env(), capture_output=True, text=True, timeout=120)
                if proc.returncode != 0:
                    return {"ok": False, "mode": "loki_lan", "detail": proc.stderr.strip()[:300]}
            return {"ok": True, "mode": "loki_lan_10g", "elapsed_s": round(time.perf_counter() - t0, 2), "detail": fp_msg}

        # Remote LAN host (`work` or `ripper`): push from local foureyes (which holds cluster SSH keys)
        # ONLY if foureyes matches loki's reference fingerprint!
        dst_ssh = str(all_hosts[dst_host]["ssh_host"])
        local_has_release = all((rel_dir / s).exists() for s in sub_list) and all(
            (m_dir / mf).is_file() for mf in V2_MANIFEST_FILES
        )
        if local_has_release:
            loc_fp_ok, _ = _verify_pre_manifest_gate("foureyes")
            local_has_release = loc_fp_ok
        if local_has_release:
            # Avoid contending with an active background ripper 100 Mbps sync
            ripper_lock_fh = None
            if dst_host == "ripper":
                rlock_path = DEFAULT_TMP_ROOT / "sync_v2_ripper.lock"
                rlock_path.parent.mkdir(parents=True, exist_ok=True)
                ripper_lock_fh = rlock_path.open("a+", encoding="utf-8")
                try:
                    fcntl.flock(ripper_lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    ripper_lock_fh.close()
                    return {
                        "ok": True,
                        "mode": "foureyes_lan_deferred",
                        "deferred": True,
                        "detail": "background ripper sync already in progress (flock held)",
                    }
            try:
                prep = _ssh_run(dst_ssh, f"mkdir -p {shlex.quote(str(rel_dir))} {shlex.quote(str(m_dir))}", timeout=20)
                if prep.returncode != 0:
                    return {"ok": False, "mode": "foureyes_lan", "detail": f"mkdir failed: {prep.stderr.strip()[:200]}"}
                # 1. Sync TARs & tree (fast size/mtime)
                cmd_data = [
                    "rsync",
                    "-a",
                    "--delay-updates",
                    "--partial-dir=.rsync-partial",
                    "--exclude=.*.tmp.*",
                    "--exclude=.rsync-partial",
                    "-e",
                    ssh_fast,
                    *[str(rel_dir / s) for s in sub_list],
                    f"{dst_ssh}:{str(rel_dir)}/",
                ]
                proc_d = subprocess.run(cmd_data, env=_cluster_ssh_env(), capture_output=True, text=True, timeout=10800)
                if proc_d.returncode != 0:
                    return {"ok": False, "mode": "foureyes_lan", "detail": proc_d.stderr.strip()[:300]}
                # 2. Checksum-sync annotations + dataset.json so byte offsets can never stay stale!
                for msub in meta_sub_list:
                    dst_parent = str((rel_dir / msub).parent) + "/"
                    proc_c = subprocess.run(
                        [
                            "rsync",
                            "-a",
                            "--checksum",
                            "--delay-updates",
                            "-e",
                            ssh_fast,
                            str(rel_dir / msub),
                            f"{dst_ssh}:{dst_parent}",
                        ],
                        env=_cluster_ssh_env(),
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    if proc_c.returncode != 0:
                        return {"ok": False, "mode": "foureyes_lan", "detail": proc_c.stderr.strip()[:300]}
                # 3. Strict pre-manifest tag + .jsonl SHA256 gate!
                fp_ok, fp_msg = _verify_pre_manifest_gate(dst_host)
                if not fp_ok:
                    return {"ok": False, "mode": "foureyes_lan", "detail": f"pre-manifest gate failed: {fp_msg}"}
                # 4. Push manifests LAST only after pre-manifest gate succeeds
                cmd_mf = [
                    "rsync",
                    "-a",
                    "--delay-updates",
                    "-e",
                    ssh_fast,
                    *[str(m_dir / mf) for mf in V2_MANIFEST_FILES],
                    f"{dst_ssh}:{str(m_dir)}/",
                ]
                proc_m = subprocess.run(cmd_mf, env=_cluster_ssh_env(), capture_output=True, text=True, timeout=300)
                if proc_m.returncode != 0:
                    return {"ok": False, "mode": "foureyes_lan", "detail": proc_m.stderr.strip()[:300]}
                return {"ok": True, "mode": "foureyes_lan", "elapsed_s": round(time.perf_counter() - t0, 2), "detail": fp_msg}
            finally:
                if ripper_lock_fh is not None:
                    ripper_lock_fh.close()

        sub_args = " ".join(shlex.quote(f"{rel_dir}/{s}") for s in sub_list)
        remote_cmd = (
            f"ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 {shlex.quote(dst_ssh)} "
            f"{shlex.quote(f'mkdir -p {rel_dir} {m_dir}')} && "
            f"rsync -a --delay-updates --partial-dir=.rsync-partial --exclude='.*.tmp.*' --exclude='.rsync-partial' -e {shlex.quote(ssh_fast)} "
            f"{sub_args} {shlex.quote(f'{dst_ssh}:{rel_dir}/')} && echo V2_DATA_OK"
        )
        proc = _ssh_run(loki_ssh, remote_cmd, timeout=10800)
        if proc.returncode != 0 or "V2_DATA_OK" not in proc.stdout:
            return {"ok": False, "mode": "loki_lan", "detail": (proc.stderr.strip() or proc.stdout.strip())[:300]}
        fp_ok, fp_msg = _verify_pre_manifest_gate(dst_host)
        if not fp_ok:
            return {"ok": False, "mode": "loki_lan", "detail": f"pre-manifest gate failed: {fp_msg}"}
        mf_args = " ".join(shlex.quote(f"{m_dir}/{mf}") for mf in V2_MANIFEST_FILES)
        proc_mf = _ssh_run(
            loki_ssh,
            f"rsync -a --delay-updates -e {shlex.quote(ssh_fast)} {mf_args} {shlex.quote(f'{dst_ssh}:{m_dir}/')} && echo V2_MF_OK",
            timeout=300,
        )
        if proc_mf.returncode == 0 and "V2_MF_OK" in proc_mf.stdout:
            return {"ok": True, "mode": "loki_lan", "elapsed_s": round(time.perf_counter() - t0, 2), "detail": fp_msg}
        return {"ok": False, "mode": "loki_lan", "detail": (proc_mf.stderr.strip() or proc_mf.stdout.strip())[:300]}

    # Execute syncs: foureyes FIRST (pulls 10 GbE from loki so work/ripper can push using foureyes SSH keys!)
    for h in target_names:
        if h == "loki" and h not in active_training:
            results[h] = {"ok": True, "mode": "primary_source", "detail": f"loki_restored tag={ref_fp.get('tag')}"}

    if "foureyes" in target_names and "foureyes" not in active_training:
        results["foureyes"] = _rsync_from_loki("foureyes", True)

    lan_push_targets = [h for h in target_names if h in ("work", "ripper") and h not in active_training]
    if lan_push_targets:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(lan_push_targets)) as pool:
            futs = {pool.submit(_rsync_from_loki, h, False): h for h in lan_push_targets}
            for fut, h in futs.items():
                results[h] = fut.result()

    # Sync v2 manifests to acorn ONLY after verifying acorn's restored release matches loki's tag + .jsonl SHA256!
    if "acorn" in target_names and "acorn" not in active_training:
        t0 = time.perf_counter()
        if dry_run:
            results["acorn"] = {"ok": True, "mode": "direct_lfs+manifests", "detail": "[dry-run] manifests -> acorn"}
        else:
            fp_ok, fp_msg = _verify_pre_manifest_gate("acorn")
            if not fp_ok:
                results["acorn"] = {
                    "ok": False,
                    "mode": "direct_lfs+manifests",
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "detail": f"pre-manifest gate failed (refusing mismatched manifest push): {fp_msg}",
                }
            else:
                acorn_ssh = str(all_hosts["acorn"]["ssh_host"])
                prep = _ssh_run(acorn_ssh, f"mkdir -p {shlex.quote(str(m_dir))}", timeout=20)
                if prep.returncode != 0:
                    results["acorn"] = {
                        "ok": False,
                        "mode": "direct_lfs+manifests",
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "detail": f"mkdir failed: {prep.stderr.strip()[:200]}",
                    }
                else:
                    # Always ensure foureyes has loki's exact latest V2_MANIFEST_FILES before pushing to acorn!
                    loki_ssh = str(all_hosts["loki"]["ssh_host"])
                    if "foureyes" not in results or not results["foureyes"].get("ok") or results["foureyes"].get("deferred"):
                        acorn_stage_dir = DEFAULT_TMP_ROOT / "v2_manifests_stage"
                        acorn_stage_dir.mkdir(parents=True, exist_ok=True)
                        for mf in V2_MANIFEST_FILES:
                            subprocess.run(
                                ["rsync", "-a", "--delay-updates", "-e", ssh_fast, f"{loki_ssh}:{m_dir}/{mf}", f"{str(acorn_stage_dir)}/{mf}"],
                                env=_cluster_ssh_env(),
                                capture_output=True,
                                text=True,
                                timeout=120,
                                check=True,
                            )
                        src_mf_dir = acorn_stage_dir
                    else:
                        src_mf_dir = m_dir
                    cmd = [
                        "rsync",
                        "-az",
                        "--delay-updates",
                        "-e",
                        ssh_fast,
                        *[str(src_mf_dir / mf) for mf in V2_MANIFEST_FILES],
                        f"{acorn_ssh}:{str(m_dir)}/",
                    ]
                    proc = subprocess.run(cmd, env=_cluster_ssh_env(), capture_output=True, text=True, timeout=300)
                    ok_all = proc.returncode == 0
                    err_msg = proc.stderr.strip()[:200]
                    results["acorn"] = {
                        "ok": ok_all,
                        "mode": "direct_lfs+manifests",
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "detail": fp_msg if ok_all else err_msg,
                    }

    if "cashew" in target_names and "cashew" not in active_training:
        t0 = time.perf_counter()
        if dry_run:
            results["cashew"] = {"ok": True, "mode": "lan_from:acorn", "detail": "[dry-run] acorn -> cashew LAN"}
        else:
            acorn_ok, acorn_msg = _verify_pre_manifest_gate("acorn")
            if not acorn_ok:
                results["cashew"] = {
                    "ok": False,
                    "mode": "lan_from:acorn",
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "detail": f"source acorn failed fingerprint gate: {acorn_msg}",
                }
            else:
                acorn_ssh = str(all_hosts["acorn"]["ssh_host"])
                lan_target = str(all_hosts["cashew"].get("sync_lan_target", "cashew"))
                sub_args = " ".join(shlex.quote(f"{rel_dir}/{s}") for s in sub_list)
                mf_args = " ".join(shlex.quote(f"{m_dir}/{mf}") for mf in V2_MANIFEST_FILES)
                lan_data_cmd = (
                    f"ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 {shlex.quote(lan_target)} "
                    f"{shlex.quote(f'mkdir -p {rel_dir} {m_dir}')} && "
                    f"rsync -a --delay-updates --partial-dir=.rsync-partial --exclude='.*.tmp.*' --exclude='.rsync-partial' -e {shlex.quote(ssh_fast)} "
                    f"{sub_args} {shlex.quote(f'{lan_target}:{rel_dir}/')} && echo CASHEW_DATA_OK"
                )
                proc = _ssh_run(acorn_ssh, lan_data_cmd, timeout=1800)
                if proc.returncode != 0 or "CASHEW_DATA_OK" not in proc.stdout:
                    results["cashew"] = {
                        "ok": False,
                        "mode": "lan_from:acorn",
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "detail": (proc.stderr.strip() or proc.stdout.strip())[:300],
                    }
                else:
                    c_ok, c_msg = _verify_pre_manifest_gate("cashew")
                    if not c_ok:
                        results["cashew"] = {
                            "ok": False,
                            "mode": "lan_from:acorn",
                            "elapsed_s": round(time.perf_counter() - t0, 2),
                            "detail": f"pre-manifest gate failed on cashew: {c_msg}",
                        }
                    else:
                        proc_mf = _ssh_run(
                            acorn_ssh,
                            f"rsync -a --delay-updates -e {shlex.quote(ssh_fast)} {mf_args} {shlex.quote(f'{lan_target}:{m_dir}/')} && echo CASHEW_V2_OK",
                            timeout=300,
                        )
                        results["cashew"] = {
                            "ok": (proc_mf.returncode == 0 and "CASHEW_V2_OK" in proc_mf.stdout),
                            "mode": "lan_from:acorn",
                            "elapsed_s": round(time.perf_counter() - t0, 2),
                            "detail": c_msg if proc_mf.returncode == 0 else (proc_mf.stderr.strip() or proc_mf.stdout.strip())[:300],
                        }

    # Post-sync verification: exact SHA256 parity of ALL 5 V2_MANIFEST_FILES + dataset.json tag + .jsonl SHA256!
    v2_shas: Dict[str, str] = {}
    if not dry_run:
        loki_ssh = str(all_hosts["loki"]["ssh_host"])
        files_arg = " ".join(shlex.quote(str(m_dir / mf)) for mf in V2_MANIFEST_FILES)
        ref_chk = _ssh_run(loki_ssh, f"sha256sum {files_arg}", timeout=30)
        if ref_chk.returncode == 0:
            for ln in ref_chk.stdout.splitlines():
                parts = ln.split()
                if len(parts) >= 2:
                    v2_shas[Path(parts[1]).name] = parts[0]

        def _check_v2_post(h: str) -> Tuple[str, bool, str]:
            if not results.get(h, {}).get("ok"):
                return h, False, "skipped_failed_sync"
            if results.get(h, {}).get("deferred"):
                return h, True, str(results[h].get("detail", "deferred"))
            fp_ok, fp_msg = _verify_pre_manifest_gate(h)
            if not fp_ok:
                return h, False, f"post-sync fingerprint mismatch: {fp_msg}"
            if h == "loki":
                return h, len(v2_shas) == len(V2_MANIFEST_FILES), f"sha256_ref({len(v2_shas)}/{len(V2_MANIFEST_FILES)}) {fp_msg}"
            if all_hosts[h]["local"]:
                local_v2 = {mf: sha256_file(m_dir / mf) for mf in V2_MANIFEST_FILES if (m_dir / mf).is_file()}
                mismatches = [mf for mf in V2_MANIFEST_FILES if local_v2.get(mf) != v2_shas.get(mf)]
                return h, (not mismatches), f"sha256_match({len(V2_MANIFEST_FILES)}/{len(V2_MANIFEST_FILES)}) {fp_msg}" if not mismatches else f"mismatch:{mismatches}"
            chk = _ssh_run(str(all_hosts[h]["ssh_host"]), f"sha256sum {files_arg}", timeout=30)
            if chk.returncode != 0:
                return h, False, f"sha256sum failed: {chk.stderr.strip()[:120]}"
            rem: Dict[str, str] = {}
            for ln in chk.stdout.splitlines():
                parts = ln.split()
                if len(parts) >= 2:
                    rem[Path(parts[1]).name] = parts[0]
            mismatches = [mf for mf in V2_MANIFEST_FILES if rem.get(mf) != v2_shas.get(mf)]
            return h, (not mismatches), f"sha256_match({len(V2_MANIFEST_FILES)}/{len(V2_MANIFEST_FILES)}) {fp_msg}" if not mismatches else f"mismatch:{mismatches}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(target_names))) as pool:
            for h, ok, detail in pool.map(_check_v2_post, target_names):
                results[h]["v2_sha256_ok"] = ok
                results[h]["v2_sha256_detail"] = detail
                if not ok:
                    results[h]["ok"] = False

    return {
        "all_ok": all(r.get("ok", False) for r in results.values()),
        "reference_tag": ref_fp.get("tag"),
        "reference_annotations_sha256": ref_fp.get("annotations_sha256"),
        "active_training_deferred": active_training,
        "payload_gb": round(payload_bytes / (1024**3), 2),
        "foureyes_free_before_gib": round(foureyes_free_before / (1024**3), 2),
        "foureyes_free_after_est_gib": round(foureyes_free_after / (1024**3), 2),
        "v2_manifest_sha256": v2_shas,
        "hosts": results,
    }


def check_and_update_once(
    *,
    repo_dir: Path = DEFAULT_REPO_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    edge_data_root: Path = DEFAULT_EDGE_DATA_ROOT,
    log_path: Path = DEFAULT_LOG_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    hosts: Optional[Sequence[str]] = None,
    force_rebuild: bool = False,
    force_sync: bool = False,
    no_sync: bool = False,
    dry_run: bool = False,
    workers: int = 24,
    allow_during_training: bool = False,
) -> Dict[str, Any]:
    """Run one read-only hourly check cycle on autolabel_video without disrupting running jobs."""
    assert_home_path(repo_dir, "repo_dir")
    assert_home_path(data_root, "data_root")
    assert_home_path(lock_path, "lock_path")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    state_path = data_root / "manifests" / "update_state.json"

    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            msg = "LOCKED_SKIP: another check_autolabel_updates instance is already running"
            _append_log(log_path, msg)
            return {"status": "LOCKED_SKIP", "checked_at_utc": _utc_now()}

        # Verify repo exists and is strictly clean (read-only invariant)
        if not (repo_dir / ".git").exists():
            raise FileNotFoundError(f"autolabel_video repo not found at {repo_dir}")
        dirty = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True).strip()
        if dirty:
            raise RuntimeError(f"Refusing to pull into dirty autolabel_video repo:\n{dirty[:300]}")

        local_head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip()

        agent_sock = discover_live_tmux_ssh_agent()
        if not agent_sock:
            state = {
                "status": "AGENT_OFFLINE",
                "checked_at_utc": _utc_now(),
                "local_head": local_head,
                "branch": branch,
                "host": socket.gethostname(),
                "note": "No live forwarded tmux SSH_AUTH_SOCK found; skipping fetch gracefully.",
            }
            if not dry_run:
                atomic_write_json(state_path, state)
                _append_log(log_path, f"AGENT_OFFLINE local_head={local_head[:12]}")
            return state

        git_env = os.environ.copy()
        git_env["SSH_AUTH_SOCK"] = agent_sock
        git_env["TMPDIR"] = str(DEFAULT_TMP_ROOT)
        git_env["GIT_TERMINAL_PROMPT"] = "0"

        # Strictly read-only fetch (all branches + dataset release tags)
        fetch_proc = subprocess.run(
            ["git", "-C", str(repo_dir), "fetch", "--prune", "--tags", "origin"],
            env=git_env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if fetch_proc.returncode != 0:
            err = (fetch_proc.stderr or fetch_proc.stdout).strip()[:300]
            # Treat temporary auth/network hiccup gracefully when agent key isn't authorized or laptop disconnected
            status = "FETCH_OFFLINE_SKIP" if any(
                tok in err.lower() for tok in ("permission denied", "could not resolve", "connection timed out", "connection refused")
            ) else "FETCH_ERROR"
            state = {
                "status": status,
                "checked_at_utc": _utc_now(),
                "local_head": local_head,
                "agent_sock": agent_sock,
                "error": err,
            }
            if not dry_run:
                atomic_write_json(state_path, state)
                _append_log(log_path, f"{status} local_head={local_head[:12]} err={err}")
            return state

        remote_ref = f"origin/{branch}" if branch != "HEAD" else "origin/main"
        remote_head = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", remote_ref],
            env=git_env,
            text=True,
        ).strip()

        # Also monitor `origin/datasets` branch & latest `dataset-*` release tag (read-only!)
        datasets_head: Optional[str] = None
        latest_dataset_tag: Optional[str] = None
        ds_probe = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", "origin/datasets"],
            env=git_env,
            capture_output=True,
            text=True,
        )
        if ds_probe.returncode == 0:
            datasets_head = ds_probe.stdout.strip()
        tag_probe = subprocess.run(
            ["git", "-C", str(repo_dir), "tag", "-l", "dataset-*", "--sort=-v:refname"],
            env=git_env,
            capture_output=True,
            text=True,
        )
        if tag_probe.returncode == 0 and tag_probe.stdout.strip():
            latest_dataset_tag = tag_probe.stdout.splitlines()[0].strip()

        # Also check whether origin/datasets has a newer tag than what is currently restored on loki
        datasets_update_available = False
        loki_restored_tag: Optional[str] = None
        if datasets_head:
            all_hosts_ds = load_cluster_hosts()
            probe = _ssh_run(
                str(all_hosts_ds["loki"]["ssh_host"]),
                f"cat {shlex.quote(str(data_root / 'labeled_video_release' / 'dataset.json'))} 2>/dev/null || true",
                timeout=15,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                try:
                    loki_restored_tag = str(json.loads(probe.stdout).get("tag") or "")
                except Exception:
                    loki_restored_tag = None
            if latest_dataset_tag and loki_restored_tag and latest_dataset_tag != loki_restored_tag:
                datasets_update_available = True

        head_changed = remote_head != local_head
        if not head_changed and not datasets_update_available and not force_rebuild and not force_sync:
            state = {
                "status": "UP_TO_DATE",
                "checked_at_utc": _utc_now(),
                "local_head": local_head,
                "remote_head": remote_head,
                "branch": branch,
                "datasets_branch_head": datasets_head,
                "latest_dataset_tag": latest_dataset_tag,
                "loki_restored_dataset_tag": loki_restored_tag,
                "agent_sock": agent_sock,
            }
            if not dry_run:
                atomic_write_json(state_path, state)
                _append_log(
                    log_path,
                    f"UP_TO_DATE head={local_head[:12]} datasets_tag={latest_dataset_tag or 'none'} "
                    f"restored={loki_restored_tag or 'none'}",
                )
            return state

        if dry_run:
            return {
                "status": "DRY_RUN_UPDATE_AVAILABLE" if (head_changed or datasets_update_available) else "DRY_RUN_FORCED",
                "checked_at_utc": _utc_now(),
                "local_head": local_head,
                "remote_head": remote_head,
                "datasets_branch_head": datasets_head,
                "latest_dataset_tag": latest_dataset_tag,
                "loki_restored_dataset_tag": loki_restored_tag,
                "would_pull": head_changed,
                "would_update_datasets": datasets_update_available,
                "would_rebuild": head_changed or force_rebuild,
                "would_sync": (not no_sync) and (head_changed or datasets_update_available or force_rebuild or force_sync),
                "agent_sock": agent_sock,
            }

        # Active-training deferral guard (#208): NEVER mutate live labeled_video_release/ or manifests/
        # while any dv_*/distill_*/evos_* tmux session or train_distill process is running on the cluster!
        if not allow_during_training:
            all_hosts_chk = load_cluster_hosts()
            active_training = detect_active_training_hosts(all_hosts_chk, hosts)
            if active_training:
                state = {
                    "status": "DEFERRED_ACTIVE_TRAINING",
                    "checked_at_utc": _utc_now(),
                    "local_head": local_head,
                    "pending_main_head": remote_head if head_changed else None,
                    "datasets_branch_head": datasets_head,
                    "pending_dataset_tag": latest_dataset_tag if datasets_update_available else None,
                    "loki_restored_dataset_tag": loki_restored_tag,
                    "active_training_hosts": active_training,
                    "note": "Upstream update available; deferred cleanly until active training waves complete.",
                }
                atomic_write_json(state_path, state)
                _append_log(
                    log_path,
                    f"DEFERRED_ACTIVE_TRAINING pending_tag={latest_dataset_tag} restored={loki_restored_tag} "
                    f"active_hosts={sorted(active_training.keys())}",
                )
                return state

        new_head = local_head
        data_changed = False
        if head_changed:
            changed_files = subprocess.check_output(
                ["git", "-C", str(repo_dir), "diff", "--name-only", f"{local_head}..{remote_head}"],
                env=git_env,
                text=True,
            ).splitlines()
            data_prefixes = ("handoff/archives/", "annotations/", "media/", "dataset.json")
            data_changed = any(
                cf.startswith(data_prefixes) or cf in data_prefixes for cf in changed_files
            )
            _append_log(
                log_path,
                f"HEAD_CHANGED {local_head[:12]} -> {remote_head[:12]} "
                f"(files={len(changed_files)}, data_changed={data_changed}); running ff-only pull",
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "pull", "--ff-only", "origin", branch],
                env=git_env,
                check=True,
                timeout=300,
            )
            if data_changed:
                subprocess.run(
                    ["git", "-C", str(repo_dir), "lfs", "pull"],
                    env=git_env,
                    check=True,
                    timeout=1800,
                )
            new_head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()

        need_rebuild = data_changed or force_rebuild
        need_sync = (not no_sync) and (need_rebuild or force_sync)

        build_stats: Optional[Dict[str, Any]] = None
        verify_stats: Optional[Dict[str, Any]] = None
        leakage_gate_stats: Optional[Dict[str, Any]] = None
        if need_rebuild:
            build_stats = build_manifests(
                repo_dir=repo_dir,
                data_root=data_root,
                edge_data_root=edge_data_root,
                workers=workers,
                skip_existing_rgb=True,
                cleanup_temp_unpack=True,
            )
            verify_stats = verify_manifests(
                data_root=data_root,
                edge_data_root=edge_data_root,
                full_verify=False,
                workers=workers,
            )
            # Zero-leakage media + metadata gate before syncing updated autolabel manifests!
            eval_gate_paths = {
                name: p
                for name, p in (
                    ("val_davis17", edge_data_root / "manifests" / "val_davis17.json"),
                    ("val_mose_dev", edge_data_root / "manifests" / "val_mose_dev.json"),
                    ("val_ytvos19_dev", edge_data_root / "manifests" / "val_ytvos19_dev.json"),
                    ("val_autolabel", data_root / "manifests" / "val_autolabel.json"),
                    ("val_autolabel_v2", data_root / "manifests" / "val_autolabel_v2.json"),
                    ("val_select_proxy", data_root / "manifests" / "val_select_proxy.json"),
                )
                if p.is_file()
            }
            q_uids = None
            if DEFAULT_QUARANTINE_JSON.is_file():
                q_uids = set(json.loads(DEFAULT_QUARANTINE_JSON.read_text(encoding="utf-8")).get("quarantine_uids") or [])
            leakage_gate_stats = _audit_leakage_gate(
                {"train_autolabel": data_root / "manifests" / "train_autolabel.json"},
                eval_gate_paths,
                check_media=True,
                check_perceptual=False,
                max_frames_per_clip=3,
                quarantine_uids=q_uids,
            )
            if not leakage_gate_stats["passed"]:
                raise RuntimeError(f"AutoLabel update blocked by zero-leakage gate: {leakage_gate_stats['counts']}")

        sync_stats: Optional[Dict[str, Any]] = None
        if need_sync:
            sync_stats = sync_autolabel_to_cluster(
                data_root=data_root,
                edge_data_root=edge_data_root,
                hosts=hosts,
                dry_run=False,
                verify_sha256=True,
                allow_during_training=allow_during_training,
            )

        datasets_sync_stats: Optional[Dict[str, Any]] = None
        if datasets_update_available:
            _append_log(
                log_path,
                f"DATASETS_TAG_CHANGED {loki_restored_tag} -> {latest_dataset_tag}; "
                "running incremental read-only pull + restore on loki & acorn",
            )
            all_hosts_ds = load_cluster_hosts()
            fwd_env = os.environ.copy()
            fwd_env["SSH_AUTH_SOCK"] = agent_sock
            fwd_env["TMPDIR"] = str(DEFAULT_TMP_ROOT)
            fetch_cmd = (
                f"git fetch --depth 1 origin {shlex.quote('refs/tags/' + latest_dataset_tag)} "
                f"&& git reset --hard FETCH_HEAD && "
                if latest_dataset_tag
                else "git fetch --depth 1 --tags origin datasets && git reset --hard FETCH_HEAD && "
            )
            update_script = (
                "set -euo pipefail; "
                "export TMPDIR=/home/catid/distill_vos_env/tmp TEMP=/home/catid/distill_vos_env/tmp TMP=/home/catid/distill_vos_env/tmp; "
                "export PYTHONPATH=/home/catid/distill_vos PYTHONDONTWRITEBYTECODE=1; "
                "REPO=/home/catid/distill_vos_env/data/autolabel_datasets; "
                "OUT=/home/catid/distill_vos_env/data/labeled_video_release; "
                "test -d \"$REPO/.git\" && cd \"$REPO\" && test -z \"$(git status --porcelain)\" && "
                + fetch_cmd
                + "GIT_LFS_CONCURRENT_TRANSFERS=16 git lfs pull && "
                "rm -rf \"${OUT}.staging\" && "
                "/home/catid/multidim_env/venv/bin/python -B restore.py --checkout \"$REPO\" --out \"${OUT}.staging\" --workers 16 && "
                "/home/catid/multidim_env/venv/bin/python -B /home/catid/distill_vos/src/data/build_trainv2_manifests.py "
                "--release-root \"$OUT\" --swap-stage \"${OUT}.staging\" && "
                "echo DS_UPDATE_OK"
            )
            ds_ok_hosts: Dict[str, bool] = {}
            ds_errors: Dict[str, str] = {}
            for d_host in ("loki", "acorn"):
                ssh_h = str(all_hosts_ds[d_host]["ssh_host"])
                proc = subprocess.run(
                    [
                        "ssh",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ForwardAgent=yes",
                        "-o",
                        "StrictHostKeyChecking=accept-new",
                        "-o",
                        "ConnectTimeout=10",
                        ssh_h,
                        update_script,
                    ],
                    env=fwd_env,
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
                ok_d = (proc.returncode == 0 and "DS_UPDATE_OK" in proc.stdout)
                ds_ok_hosts[d_host] = ok_d
                if not ok_d:
                    ds_errors[d_host] = (proc.stderr.strip() or proc.stdout.strip())[-300:]
            if ds_ok_hosts.get("loki"):
                # Rebuild v2 TAR+RLE manifests on loki, run zero-leakage gate, then mirror across cluster
                loki_ssh = str(all_hosts_ds["loki"]["ssh_host"])
                q_path_q = shlex.quote(str(DEFAULT_QUARANTINE_JSON))
                rb_cmd = (
                    "set -euo pipefail; "
                    "export TMPDIR=/home/catid/distill_vos_env/tmp PYTHONPATH=/home/catid/distill_vos; "
                    f"QFLAG=\"\"; test -f {q_path_q} && QFLAG=\"--quarantine-json {q_path_q}\"; "
                    "PFLAG=\"\"; test -f /home/catid/distill_vos_env/data/manifests/val_select_proxy.json "
                    "&& PFLAG=\"--eval /home/catid/distill_vos_env/data/manifests/val_select_proxy.json\"; "
                    "/home/catid/multidim_env/venv/bin/python /home/catid/distill_vos/src/data/build_trainv2_manifests.py "
                    "--build --sample-verify 16 --workers 24 $QFLAG && "
                    "/home/catid/multidim_env/venv/bin/python -m src.data.leakage_audit "
                    "--train /home/catid/distill_vos_env/data/manifests/train_autolabel_v2.json "
                    "--eval /home/catid/edge_video_env/data/manifests/val_davis17.json "
                    "--eval /home/catid/edge_video_env/data/manifests/val_mose_dev.json "
                    "--eval /home/catid/edge_video_env/data/manifests/val_ytvos19_dev.json "
                    "--eval /home/catid/distill_vos_env/data/manifests/val_autolabel.json "
                    "--eval /home/catid/distill_vos_env/data/manifests/val_autolabel_v2.json "
                    "$PFLAG --no-perceptual --max-frames 3 $QFLAG"
                )
                rb_proc = _ssh_run(loki_ssh, rb_cmd, timeout=900)
                if rb_proc.returncode == 0 and not no_sync:
                    datasets_sync_stats = sync_v2_release_from_loki(
                        data_root=data_root,
                        hosts=hosts,
                        dry_run=False,
                        allow_during_training=allow_during_training,
                    )
                    datasets_sync_stats["pull_hosts"] = ds_ok_hosts
                else:
                    datasets_sync_stats = {
                        "loki_rebuild_ok": rb_proc.returncode == 0,
                        "pull_hosts": ds_ok_hosts,
                        "errors": ds_errors,
                    }
            else:
                datasets_sync_stats = {"pull_hosts": ds_ok_hosts, "errors": ds_errors}

        if head_changed and not data_changed and not datasets_update_available and not force_rebuild and not force_sync:
            status = "CODE_ONLY_PULL"
        elif head_changed or datasets_update_available:
            status = "UPDATED"
        elif force_rebuild:
            status = "REBUILT"
        else:
            status = "SYNCED"
        state = {
            "status": status,
            "checked_at_utc": _utc_now(),
            "previous_head": local_head,
            "local_head": new_head,
            "remote_head": remote_head,
            "branch": branch,
            "data_changed": data_changed,
            "datasets_branch_head": datasets_head,
            "latest_dataset_tag": latest_dataset_tag,
            "previous_dataset_tag": loki_restored_tag,
            "datasets_updated": datasets_update_available,
            "datasets_sync_summary": datasets_sync_stats,
            "verify_ok": bool(verify_stats.get("zero_leakage_passed")) if verify_stats else None,
            "sync_all_ok": bool(sync_stats.get("all_ok")) if sync_stats else None,
            "sync_summary": sync_stats,
        }
        atomic_write_json(state_path, state)
        _append_log(
            log_path,
            f"{status} prev={local_head[:12]} head={new_head[:12]} "
            f"sync_ok={state['sync_all_ok']}",
        )
        return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Hourly read-only autolabel_video update checker & cluster syncer")
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--edge-data-root", type=Path, default=DEFAULT_EDGE_DATA_ROOT)
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--once", action="store_true", help="Run one check cycle (default)")
    parser.add_argument("--sync-only", action="store_true", help="Sync already-built round-2 data/manifests to all hosts")
    parser.add_argument("--sync-v2-release", action="store_true", help="Sync restored labeled_video_release TARs + v2 manifests across hosts")
    parser.add_argument("--no-exp4k", action="store_true", help="When syncing v2 release, exclude exp_4k_v1 (saves ~12 GB)")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild manifests even if HEAD is unchanged")
    parser.add_argument("--force-sync", action="store_true", help="Sync to remotes even if HEAD is unchanged")
    parser.add_argument("--no-sync", action="store_true", help="Skip remote host mirroring")
    parser.add_argument("--dry-run", action="store_true", help="Check status without modifying any files")
    parser.add_argument(
        "--allow-during-training",
        action="store_true",
        help="Override active-training deferral guard (NOT recommended during live fixed-budget waves)",
    )
    parser.add_argument("--hosts", nargs="*", default=None, help="Optional subset of host names to sync")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--print-cron", action="store_true", help="Print recommended hourly crontab entry and exit")
    args = parser.parse_args()

    if args.print_cron:
        print(
            "0 * * * * TMPDIR=/home/catid/distill_vos_env/tmp "
            "/home/catid/multidim_env/venv/bin/python "
            "/home/catid/distill_vos/src/data/check_autolabel_updates.py --once "
            ">> /home/catid/distill_vos_env/logs/autolabel_update_cron.log 2>&1"
        )
        return

    if args.sync_only:
        res = sync_autolabel_to_cluster(
            data_root=args.data_root,
            edge_data_root=args.edge_data_root,
            hosts=args.hosts,
            dry_run=args.dry_run,
            verify_sha256=True,
            allow_during_training=args.allow_during_training,
        )
        print(json.dumps(res, indent=2))
        if not res["all_ok"]:
            sys.exit(1)
        return

    if args.sync_v2_release:
        res = sync_v2_release_from_loki(
            data_root=args.data_root,
            hosts=args.hosts,
            include_exp4k=not args.no_exp4k,
            dry_run=args.dry_run,
            allow_during_training=args.allow_during_training,
        )
        print(json.dumps(res, indent=2))
        if not res["all_ok"]:
            sys.exit(1)
        return

    res = check_and_update_once(
        repo_dir=args.repo_dir,
        data_root=args.data_root,
        edge_data_root=args.edge_data_root,
        log_path=args.log_path,
        hosts=args.hosts,
        force_rebuild=args.force_rebuild,
        force_sync=args.force_sync,
        no_sync=args.no_sync,
        dry_run=args.dry_run,
        workers=args.workers,
        allow_during_training=args.allow_during_training,
    )
    print(json.dumps(res, indent=2))
    if res.get("status") == "FETCH_ERROR" or res.get("sync_all_ok") is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
