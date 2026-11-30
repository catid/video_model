"""Strict /home-only environment, slot resolution, atomic I/O, and SSH helpers for VOS distillation."""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


DISTILL_REPO_ROOT = Path("/home/catid/distill_vos")
DISTILL_ENV_ROOT = Path("/home/catid/distill_vos_env")
EDGE_VIDEO_ROOT = Path("/home/catid/edge_video")
EDGE_VIDEO_DATA_ROOT = Path("/home/catid/edge_video_env/data")
MULTIDIM_ROOT = Path("/home/catid/multidim")
NVSUBQ_DIR = MULTIDIM_ROOT / "nvSubquadratic"
CLUSTER_DISTILL_YAML = DISTILL_REPO_ROOT / "orchestrator" / "cluster_distill.yaml"

_FORBIDDEN_PREFIXES = ("/tmp", "/var/tmp", "/scratch")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_PREFERRED_CUDA_HOMES = (
    "/usr/local/cuda-13.4",
    "/usr/local/cuda-13.3",
    "/usr/local/cuda-13.2",
)
DEFAULT_CUDA_CACHE_PATH = "/home/catid/multidim_env/cache/nv_compute"
DEFAULT_CUDA_CACHE_MAXSIZE = "4294967296"  # 4 GiB pre-warmed Blackwell sm_120 PTX cache


def sanitize_run_id(run_id: str) -> str:
    """Return a filesystem- and tmux-safe run identifier."""
    cleaned = _SAFE_ID_RE.sub("_", run_id.strip()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid empty run_id: {run_id!r}")
    return cleaned


def assert_home_path(path: str | Path, label: str = "path") -> str:
    """Reject /tmp, /var/tmp, or /scratch storage paths."""
    s = str(path)
    for bad in _FORBIDDEN_PREFIXES:
        if s == bad or s.startswith(bad + "/"):
            raise ValueError(
                f"Forbidden storage path for {label}: {s!r}. "
                "All caches, tmp, data, logs, and runs must stay strictly under /home."
            )
    return s


def pick_safe_cuda_home(explicit: str | None = None) -> str:
    """Return a non-13.5 CUDA toolkit directory (avoids cuDNN NVRTC CCCL 3.x regression)."""
    if explicit:
        if "13.5" in explicit:
            raise ValueError(f"CUDA 13.5 is forbidden due to cuDNN NVRTC regression: {explicit!r}")
        return explicit
    existing = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if existing and "13.5" not in existing and Path(existing).is_dir():
        return existing
    for cand in _PREFERRED_CUDA_HOMES:
        if Path(cand).is_dir():
            return cand
    return _PREFERRED_CUDA_HOMES[0]


def parse_gpu_list(gpus_str: str | Sequence[int], max_gpus: int) -> list[int]:
    """Parse and bounds-check GPU indices (e.g. '0,1' or [2, 3])."""
    if isinstance(gpus_str, str):
        raw_parts = [p.strip() for p in gpus_str.split(",") if p.strip()]
    else:
        raw_parts = [str(p).strip() for p in gpus_str]
    if not raw_parts:
        raise ValueError("Empty GPU list; specify e.g. '0,1' or '2,3'")
    gpu_ids: list[int] = []
    for p in raw_parts:
        idx = int(p)
        if idx < 0 or idx >= max_gpus:
            raise ValueError(f"GPU index {idx} out of range [0, {max_gpus - 1}]")
        if idx in gpu_ids:
            raise ValueError(f"Duplicate GPU index {idx} in {gpus_str!r}")
        gpu_ids.append(idx)
    return gpu_ids


def build_distill_env(
    run_id: str,
    *,
    env_root: str | Path = DISTILL_ENV_ROOT,
    repo_root: str | Path = DISTILL_REPO_ROOT,
    edge_video_root: str | Path = EDGE_VIDEO_ROOT,
    data_root: str | Path = EDGE_VIDEO_DATA_ROOT,
    multidim_root: str | Path = MULTIDIM_ROOT,
    nvsubq_dir: str | Path = NVSUBQ_DIR,
    cuda_visible_devices: str | None = None,
    cuda_home: str | None = None,
    cuda_cache_path: str = DEFAULT_CUDA_CACHE_PATH,
    cuda_cache_maxsize: str = DEFAULT_CUDA_CACHE_MAXSIZE,
    master_port: int | None = None,
    omp_num_threads: int = 4,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build strict /home-only environment variables for a VOS distillation slot job.

    Per-job ``TRITON_CACHE_DIR`` and ``TORCHINDUCTOR_CACHE_DIR`` live under
    ``/home/catid/distill_vos_env/cache/{triton,inductor}/job_<run_id>`` (and
    ``train_distill.py`` may additionally suffix ``_r{LOCAL_RANK}`` per rank).
    """
    safe_id = sanitize_run_id(run_id)
    eroot = Path(assert_home_path(env_root, "env_root"))
    rroot = Path(assert_home_path(repo_root, "repo_root"))
    evroot = Path(assert_home_path(edge_video_root, "edge_video_root"))
    droot = Path(assert_home_path(data_root, "data_root"))
    mroot = Path(assert_home_path(multidim_root, "multidim_root"))
    ndir = Path(assert_home_path(nvsubq_dir, "nvsubq_dir"))
    nv_cache = assert_home_path(cuda_cache_path, "cuda_cache_path")
    safe_cuda = pick_safe_cuda_home(cuda_home)

    cache_root = eroot / "cache"
    env: dict[str, str] = {
        "DISTILL_VOS_ENV_ROOT": str(eroot),
        "EDGE_VIDEO_DATA_ROOT": str(droot),
        "AUTOLABEL_DATA_ROOT": str(eroot / "data"),
        "TMPDIR": str(eroot / "tmp"),
        "TEMP": str(eroot / "tmp"),
        "TMP": str(eroot / "tmp"),
        "XDG_CACHE_HOME": str(cache_root),
        "HF_HOME": str(cache_root / "hf"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_DISABLED": "true",
        "PYTHONNOUSERSITE": "1",
        "TORCH_HOME": str(cache_root / "torch"),
        "TRITON_CACHE_DIR": str(cache_root / "triton" / f"job_{safe_id}"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "inductor" / f"job_{safe_id}"),
        "TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS": "ATEN",
        "CUDA_CACHE_PATH": nv_cache,
        "CUDA_CACHE_MAXSIZE": str(cuda_cache_maxsize),
        "CUDA_CACHE_DISABLE": "0",
        "CUDA_MODULE_LOADING": "LAZY",
        "CUDA_HOME": safe_cuda,
        "CUDA_PATH": safe_cuda,
        "PYTHONPATH": f"{rroot}:{evroot}:{mroot}:{ndir}",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": str(max(1, int(omp_num_threads))),
        "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if master_port is not None:
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(int(master_port))
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)

    for key in (
        "DISTILL_VOS_ENV_ROOT",
        "EDGE_VIDEO_DATA_ROOT",
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_CACHE_HOME",
        "HF_HOME",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH",
    ):
        assert_home_path(env[key], key)

    return env


def format_env_exports(env: Mapping[str, str]) -> str:
    """Format environment variables as POSIX-safe ``export K=V`` statements."""
    return " && ".join(f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items()))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, set):
        return sorted(obj)
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return list(obj)
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Write text atomically using a PID+UUID temp file + fsync + os.replace."""
    target = Path(assert_home_path(path, "output_path"))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Write JSON atomically via PID+UUID temp file + os.replace."""
    text = json.dumps(payload, indent=indent, sort_keys=True, default=_json_default) + "\n"
    return atomic_write_text(path, text)


def load_distill_config(path: str | Path = CLUSTER_DISTILL_YAML) -> dict[str, Any]:
    """Load cluster_distill.yaml and validate top-level host & slot sections."""
    cfg_path = Path(path)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "hosts" not in data or "defaults" not in data or "slots" not in data:
        raise ValueError(f"Malformed cluster_distill.yaml: {cfg_path}")
    return data


def resolve_slot(cfg: Mapping[str, Any], slot_name: str) -> dict[str, Any]:
    """Resolve a named slot into validated host, GPU IDs, hardware tier, and master_port."""
    slots = cfg.get("slots") or {}
    if slot_name not in slots:
        raise ValueError(f"Unknown slot {slot_name!r}. Available: {', '.join(sorted(slots.keys()))}")
    slot = dict(slots[slot_name])
    host_name = str(slot["host"])
    hosts = cfg["hosts"]
    if host_name not in hosts:
        raise ValueError(f"Slot {slot_name!r} references unknown host {host_name!r}")
    host_cfg = hosts[host_name]
    gpu_ids = parse_gpu_list(slot["gpus"], int(host_cfg["gpus"]))
    return {
        "slot": slot_name,
        "host": host_name,
        "host_cfg": host_cfg,
        "gpu_ids": gpu_ids,
        "gpus_str": ",".join(str(g) for g in gpu_ids),
        "tier": str(slot["tier"]),
        "master_port": int(slot["master_port"]),
        "canonical_2g": bool(slot.get("canonical_2g", len(gpu_ids) == 2)),
    }


def is_local_host(host_name: str, host_cfg: Mapping[str, Any]) -> bool:
    """Return True if ``host_name`` refers to the current machine."""
    if host_cfg.get("local", False):
        return True
    short_local = socket.gethostname().split(".")[0].lower()
    ssh_host = str(host_cfg.get("ssh_host", host_name)).lower()
    return short_local in (host_name.lower(), ssh_host.split(".")[0])


def ssh_env() -> dict[str, str]:
    """Subprocess env clearing SSH_AUTH_SOCK so ~/.ssh/config keys work non-interactively."""
    env = os.environ.copy()
    env["SSH_AUTH_SOCK"] = ""
    return env


def build_ssh_cmd(ssh_host: str, remote_cmd: str, *, timeout: int = 8) -> list[str]:
    """Construct a non-interactive BatchMode SSH command."""
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"ConnectTimeout={timeout}",
        ssh_host,
        remote_cmd,
    ]
