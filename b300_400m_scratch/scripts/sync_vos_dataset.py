#!/usr/bin/env python3
"""Idempotent hourly VOS dataset refresh, Git LFS `datasets`-branch sync & versioned manifest builder.

Workflow (safe to run via cron / schedule every hour on CPU without touching GPUs):
  1. Verifies frozen `val_videos.json` against `val_videos.sha256` (aborts if tampered).
  2. Optionally pulls latest code metadata on `external/autolabel_video` (`--git-pull`) and/or
     incrementally syncs `git@github.com:catid/autolabel_video.git` branch `datasets` via Git LFS
     (`--sync-lfs-datasets`) into `/home/catid/second/data/autolabel_datasets/` + runs `restore.py`.
  3. Extends `manifests/val_blocklist.json` FIRST with every canonical recording-family key,
     exact pair, non-numeric basename, and `flight_scene_id` from all held-out custom val splits
     (`train_v2/val_internal`, `exp_4k_v1/val_internal`, `synth_prototype_100/eval_airborne`).
     Optionally freezes a separate `manifests/custom_val_videos.json` (`chmod 444` + `.sha256`).
  4. Scans configured release/drop roots (`--sync-lfs-datasets` restored tag, `data/incoming/`,
     `/home/catid/video_data/releases/`) for packaged releases (`train_v2`, `exp_4k_v1`,
     `synth_prototype_100`) and raw `autolabel_video track` outputs.
  5. Hard-rejects any forbidden source (SAM 2.1, Ego4D, EPIC, AVA, HACS, etc.) and any clip
     colliding with `val_blocklist.json` (recording-family key, exact pair, basename, or flight ID).
  6. Decodes clips in parallel via `mp.get_context("spawn")` (`<= 32` workers, `OMP_NUM_THREADS=1`,
     `cv2.setNumThreads(1)`), honoring:
       - `positive_supervision_gaps` (`interval`, `start_frame`/`end_frame`, or `[s, e]`) -> `valid=0`
       - `mask_supervision_weights <= 0` / box-only placeholder masks -> `valid=0`
       - `synthetic_3d_exact_modal_amodal` true full-occlusion frames -> `valid=1, present=0`
       - `tier == "ignore"` tracks & `mask_ignore_rings` -> `ignore_masks.bin`
     Streaming shards directly to disk (`vos_cache/train_v{N+1}_delta/shard_XXXX/`) keeps RAM bounded.
  7. Atomically writes `train_manifest_v{N+1}.json` + `.sha256`, updates `latest_train_manifest.json`,
     and appends an audit record to `manifests/sync_audit.jsonl`, leaving `val_videos.json` and
     `train_manifest_v0.json` 100% untouched/immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import stat
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from pycocotools import mask as mask_util

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
EXTERNAL_HNET = REPO_ROOT / "external" / "autolabel_video" / "hnet_video"
for _p in (SCRIPTS_ROOT, SRC_ROOT, EXTERNAL_HNET):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_vos_cache import (  # noqa: E402
    _atomic_symlink,
    _atomic_write_json,
    _resize_rgb_and_mask,
    canonical_recording_key,
    is_blocked_by_val,
    is_forbidden_source,
    load_blocklist_sets,
    record_blocklist_keys,
    write_vos_shard,
)
from second_opt.vos.data import (  # noqa: E402
    SHARD_FORMAT_VERSION,
    compute_file_sha256,
    pack_bitmasks,
    verify_manifest_sha256,
)

try:
    import common_reader  # type: ignore
except Exception:
    common_reader = None

DEFAULT_DATASETS_REMOTE = "git@github.com:catid/autolabel_video.git"
DEFAULT_LFS_DATASETS_DIR = REPO_ROOT / "data" / "autolabel_datasets"

# Verified SHA256 allowlist for remote `datasets`-branch restore scripts before execution.
# Audit any upstream diff to these files before updating these digests.
ALLOWED_RESTORE_SCRIPTS_SHA256: dict[str, str] = {
    "restore.py": "66c6f6a09d7bb9f9f26d943c534651fe6a5e24c8ec9b006c294db8999a64f81f",
    "release_annotations.py": "e0f073297a7efab5a1e2acbea07decc47cb07bbb35122d2eba37f7f5c8d7a0c0",
    "release_media.py": "0b85be432311e09cb544b9a3b8894a8216bed7306a50657a2d47f09d40c51989",
}


def _verify_restore_scripts(repo_dir: Path, *, allowlist: dict[str, str] | None = None) -> None:
    """Verify remote `restore.py` and its core helper modules match pinned SHA256 digests."""
    for bad_hook in ("sitecustomize.py", "usercustomize.py"):
        if (repo_dir / bad_hook).exists():
            raise RuntimeError(f"Refusing to execute restore.py: unexpected {bad_hook} in {repo_dir}")
    expected_map = ALLOWED_RESTORE_SCRIPTS_SHA256 if allowlist is None else allowlist
    for fname, expected_sha in expected_map.items():
        fpath = repo_dir / fname
        if fpath.is_symlink() or not fpath.is_file():
            raise RuntimeError(f"Refusing to execute restore.py: {fpath} is missing or is a symlink")
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Refusing to execute unverified {fname} in {repo_dir}: "
                f"got sha256:{actual_sha}, expected sha256:{expected_sha}. "
                "Audit upstream diff before updating ALLOWED_RESTORE_SCRIPTS_SHA256."
            )


def _make_restore_subprocess_env() -> dict[str, str]:
    """Return hardened offline environment for executing verified restore.py."""
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if env.get("LD_LIBRARY_PATH"):
        clean_ld = ":".join(p for p in env["LD_LIBRARY_PATH"].split(":") if p and p.startswith("/"))
        if clean_ld:
            env["LD_LIBRARY_PATH"] = clean_ld
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


def _find_live_tmux_ssh_sock() -> str | None:
    for cmd in (["tmux", "show-environment", "SSH_AUTH_SOCK"], ["tmux", "show-environment", "-g", "SSH_AUTH_SOCK"]):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            if proc.returncode == 0:
                line = proc.stdout.strip()
                if line.startswith("SSH_AUTH_SOCK="):
                    cand = line.split("=", 1)[1]
                    if cand and os.path.exists(cand):
                        return cand
        except Exception:
            pass
    return None


def _make_git_ssh_env(*, skip_smudge: bool = True) -> dict[str, str]:
    env = dict(os.environ)
    if skip_smudge:
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
    else:
        env.pop("GIT_LFS_SKIP_SMUDGE", None)
    sock = _find_live_tmux_ssh_sock()
    if sock:
        env["SSH_AUTH_SOCK"] = sock
    return env


def _try_git_pull_autolabel(repo_dir: Path, dry_run: bool) -> dict[str, Any]:
    if not (repo_dir / ".git").is_dir():
        return {"status": "missing", "repo": str(repo_dir)}
    before = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    if dry_run:
        return {"status": "dry_run_skipped", "head": before}

    env = _make_git_ssh_env(skip_smudge=True)
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "pull", "--ff-only"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        after = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return {
            "status": "updated" if (proc.returncode == 0 and after != before) else ("up_to_date" if proc.returncode == 0 else "error"),
            "before": before,
            "after": after,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[:240] if proc.returncode != 0 else "",
        }
    except Exception as exc:
        return {"status": "error", "before": before, "error": str(exc)[:240]}


def sync_lfs_datasets_repo(
    lfs_datasets_dir: Path,
    *,
    remote_url: str = DEFAULT_DATASETS_REMOTE,
    branch: str = "datasets",
    expected_commit: str | None = None,
    dry_run: bool = False,
    restore_workers: int = 16,
    lfs_transfers: int = 8,
) -> dict[str, Any]:
    """Incrementally pull `autolabel_video` `datasets` branch via Git LFS & restore into `restored/<tag>`."""
    repo_dir = lfs_datasets_dir / "repo"
    restored_base = lfs_datasets_dir / "restored"
    env_nosmudge = _make_git_ssh_env(skip_smudge=True)

    # 1. Inspect / fetch git tree metadata (tiny, no media smudge yet)
    if dry_run:
        tag = None
        restored_dir = None
        ds_json = repo_dir / "dataset.json"
        if ds_json.is_file():
            meta = json.loads(ds_json.read_text())
            tag = meta.get("tag")
            if tag and (restored_base / str(tag) / "dataset.json").is_file():
                restored_dir = str(restored_base / str(tag))
        return {
            "status": "dry_run",
            "repo_dir": str(repo_dir),
            "local_tag": tag,
            "restored_dir": restored_dir,
        }

    lfs_datasets_dir.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / ".git").is_dir():
        proc = subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "--branch",
                branch,
                remote_url,
                str(repo_dir),
            ],
            env=env_nosmudge,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            return {"status": "error", "step": "clone", "stderr": proc.stderr.strip()[:300]}
    else:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "fetch", "origin", branch, "--tags", "--depth=1"],
            env=env_nosmudge,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            return {"status": "error", "step": "fetch", "stderr": proc.stderr.strip()[:300]}
        proc2 = subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "-f", "FETCH_HEAD"],
            env=env_nosmudge,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc2.returncode != 0:
            return {"status": "error", "step": "checkout", "stderr": proc2.stderr.strip()[:300]}

    if expected_commit is not None:
        exp_sha = expected_commit.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40}", exp_sha):
            raise ValueError(f"expected_commit must be a 40-char git SHA, got {expected_commit!r}")
        head_proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        actual_head = head_proc.stdout.strip().lower()
        if head_proc.returncode != 0 or actual_head != exp_sha:
            raise RuntimeError(
                f"Refusing LFS sync: checked out HEAD {actual_head!r} != expected_commit {exp_sha!r}"
            )

    ds_meta_path = repo_dir / "dataset.json"
    if not ds_meta_path.is_file():
        return {"status": "error", "step": "dataset.json_missing"}
    ds_meta = json.loads(ds_meta_path.read_text())
    tag = str(ds_meta["tag"])
    ann_sha = str(ds_meta.get("annotations_sha256", ""))
    med_sha = str(ds_meta.get("media_sha256", ""))
    code_commit = str(ds_meta.get("code_commit", ""))

    restored_dir = restored_base / tag
    marker = restored_dir / ".restore_complete.json"
    if (
        (restored_dir / "dataset.json").is_file()
        and (restored_dir / "train_v2" / "annotations" / "train.jsonl").is_file()
    ):
        existing_meta = json.loads((restored_dir / "dataset.json").read_text())
        if (
            existing_meta.get("tag") == tag
            and existing_meta.get("annotations_sha256") == ann_sha
            and existing_meta.get("media_sha256") == med_sha
        ):
            if not marker.is_file():
                _atomic_write_json(
                    marker,
                    {
                        "tag": tag,
                        "annotations_sha256": ann_sha,
                        "media_sha256": med_sha,
                        "code_commit": code_commit,
                        "verified_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
            return {
                "status": "already_restored",
                "tag": tag,
                "annotations_sha256": ann_sha,
                "media_sha256": med_sha,
                "code_commit": code_commit,
                "restored_dir": str(restored_dir),
            }

    # 2. Pull incremental LFS objects (content-addressed: unchanged shards are reused locally!)
    env_lfs = _make_git_ssh_env(skip_smudge=False)
    proc_lfs = subprocess.run(
        ["git", "-C", str(repo_dir), "-c", f"lfs.concurrenttransfers={int(lfs_transfers)}", "lfs", "pull"],
        env=env_lfs,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    if proc_lfs.returncode != 0:
        return {"status": "error", "step": "lfs_pull", "tag": tag, "stderr": proc_lfs.stderr.strip()[:300]}

    # 3. Verify restore scripts against pinned SHA256 allowlist, then restore & SHA-verify release tree
    _verify_restore_scripts(repo_dir)
    if restored_dir.exists():
        import shutil

        shutil.rmtree(restored_dir)
    proc_rest = subprocess.run(
        [
            sys.executable,
            str(repo_dir / "restore.py"),
            "--out",
            str(restored_dir),
            "--workers",
            str(max(1, min(16, int(restore_workers)))),
        ],
        env=_make_restore_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if proc_rest.returncode != 0:
        return {"status": "error", "step": "restore", "tag": tag, "stderr": proc_rest.stderr.strip()[:300]}

    _atomic_write_json(
        marker,
        {
            "tag": tag,
            "annotations_sha256": ann_sha,
            "media_sha256": med_sha,
            "code_commit": code_commit,
            "verified_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return {
        "status": "restored",
        "tag": tag,
        "annotations_sha256": ann_sha,
        "media_sha256": med_sha,
        "code_commit": code_commit,
        "restored_dir": str(restored_dir),
    }


def _find_latest_train_manifest(manifests_dir: Path) -> tuple[int, Path | None]:
    pat = re.compile(r"^train_manifest_v(\d+)\.json$")
    best_v = -1
    best_p: Path | None = None
    if manifests_dir.is_dir():
        for p in manifests_dir.iterdir():
            m = pat.match(p.name)
            if m:
                v = int(m.group(1))
                if v > best_v:
                    best_v = v
                    best_p = p
    return best_v, best_p


def _load_existing_clip_ids(manifest_path: Path) -> tuple[dict[str, Any], set[str]]:
    data = json.loads(manifest_path.read_text())
    cache_root = Path(data.get("cache_root", manifest_path.parent))
    existing: set[str] = set()
    for s_entry in data.get("shards", ()):
        rel = Path(s_entry["path"])
        s_dir = rel if rel.is_absolute() else (cache_root / rel)
        meta_p = s_dir / "meta.json"
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text())
            for c in meta.get("clips", ()):
                existing.add(str(c["clip_id"]))
    return data, existing


def _is_staging_dir_ready(release_dir: Path) -> bool:
    """Skip directories containing active `.tmp`/`.part` transfers."""
    for p in release_dir.iterdir():
        if p.name.endswith((".tmp", ".part", ".incomplete")):
            return False
    ann = release_dir / "annotations"
    if ann.is_dir():
        for p in ann.iterdir():
            if p.name.endswith((".tmp", ".part", ".incomplete")):
                return False
    return True


def extend_val_blocklist_from_release(
    release_root: Path,
    blocklist_path: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Add held-out custom val recording-family keys (`val_internal`, `eval_airborne`) to `val_blocklist.json`."""
    data = json.loads(blocklist_path.read_text())
    rkeys = set(data.get("recording_keys", ()))
    exact = set(data.get("exact_pairs", ()))
    bnames = set(data.get("non_numeric_basenames", ()))
    flights = set(data.get("flight_scene_ids", ()))

    before_counts = (len(rkeys), len(exact), len(bnames), len(flights))
    # Auto-discover ALL held-out val/eval JSONLs under release_root (train_v2/val_internal,
    # exp_4k_v1/val_internal, synth_prototype_100/eval_airborne, synth_tabletop/eval_tabletop,
    # synth_flight/eval_airborne, and any future held-out splits!).
    val_candidates: list[tuple[str, str, Path]] = []
    if release_root.is_dir():
        for sub in sorted(release_root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            ann_dir = sub / "annotations"
            if not ann_dir.is_dir():
                continue
            for jp in sorted(ann_dir.glob("*.jsonl")):
                stem = jp.stem
                if stem.startswith(("val_", "eval_")) or stem in ("val", "eval", "test"):
                    val_candidates.append((sub.name, stem, jp))
    scanned_rows = 0
    splits_added: list[str] = []

    for rel, sp, jp in val_candidates:
        splits_added.append(f"{rel}/{sp}")
        with open(jp, "rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                scanned_rows += 1
                ds = str(rec.get("dataset") or rel)
                vid = str(rec.get("video") or rec.get("clip_id") or "")
                rk, ex, bn = record_blocklist_keys(ds, vid)
                rkeys.add(rk)
                exact.add(ex)
                if bn:
                    bnames.add(bn)
                fs = rec.get("flight_scene_id")
                if fs:
                    flights.add(f"{ds}:{fs}")

    added_rkeys = len(rkeys) - before_counts[0]
    added_flights = len(flights) - before_counts[3]
    if not dry_run and (
        len(rkeys) != before_counts[0]
        or len(exact) != before_counts[1]
        or len(bnames) != before_counts[2]
        or len(flights) != before_counts[3]
    ):
        data["recording_keys"] = sorted(rkeys)
        data["exact_pairs"] = sorted(exact)
        data["non_numeric_basenames"] = sorted(bnames)
        data["flight_scene_ids"] = sorted(flights)
        data["updated_utc"] = datetime.now(timezone.utc).isoformat()
        src_list = list(data.get("custom_val_sources", ()))
        for s in splits_added:
            if s not in src_list:
                src_list.append(s)
        data["custom_val_sources"] = src_list
        _atomic_write_json(blocklist_path, data)

    return {
        "scanned_val_rows": scanned_rows,
        "splits": splits_added,
        "added_recording_keys": added_rkeys,
        "added_flight_scene_ids": added_flights,
        "total_recording_keys": len(rkeys),
        "total_flight_scene_ids": len(flights),
    }


def _load_extended_blocklist_sets(blocklist_path: Path) -> dict[str, set[str]]:
    sets = load_blocklist_sets(blocklist_path)
    data = json.loads(blocklist_path.read_text())
    sets["flight_scene_ids"] = set(data.get("flight_scene_ids", ()))
    return sets


def _is_record_blocked(rec: dict[str, Any], release_name: str, blocklist_sets: dict[str, set[str]]) -> bool:
    ds = str(rec.get("dataset") or release_name)
    vid = str(rec.get("video") or rec.get("clip_id") or "")
    if is_forbidden_source(ds) or is_blocked_by_val(ds, vid, blocklist_sets):
        return True
    fs = rec.get("flight_scene_id")
    if fs and f"{ds}:{fs}" in blocklist_sets.get("flight_scene_ids", ()):
        return True
    return False


def discover_incoming_packaged_releases(
    roots: Sequence[Path],
    *,
    split_filename: str = "train.jsonl",
) -> list[dict[str, Any]]:
    """Find complete packaged `autolabel_video` releases (`train_v2`, `exp_4k_v1`, `synth_prototype_100`)."""
    found: list[dict[str, Any]] = []
    seen_real: set[str] = set()

    for root in roots:
        if not root.is_dir():
            continue
        cands = [root]
        for c1 in sorted(root.iterdir()):
            if c1.is_dir() and not c1.name.startswith("."):
                cands.append(c1)
                for c2 in sorted(c1.iterdir()):
                    if c2.is_dir() and not c2.name.startswith("."):
                        cands.append(c2)

        for cand in cands:
            if is_forbidden_source(cand.name):
                continue
            ann = cand / "annotations" / split_filename
            frames_dir = cand / "frames"
            videos_dir = cand / "videos"
            if not ann.is_file() or ann.stat().st_size == 0:
                continue
            if not (frames_dir.is_dir() or videos_dir.is_dir()):
                continue
            if not _is_staging_dir_ready(cand):
                continue
            rp = os.path.realpath(cand)
            if rp in seen_real:
                continue
            seen_real.add(rp)
            track_sc = None
            for sc_cand in (
                cand / "tracks.sqlite",
                cand.parent / "tracks.sqlite",
                cand.parent.parent / "tracks" / "full-v1" / "tracks.sqlite",
            ):
                if sc_cand.is_file():
                    track_sc = sc_cand
                    break
            found.append(
                {
                    "kind": "packaged_release",
                    "name": cand.name,
                    "root": cand,
                    "jsonl": ann,
                    "media_dir": frames_dir if frames_dir.is_dir() else videos_dir,
                    "track_sidecar": track_sc,
                }
            )

    # Deduplicate superseded synthetic splits (e.g. `synth_prototype_100_steered` supersedes `synth_prototype_100`
    # within the same release root — keeping both would duplicate 82 unchanged scenes + include 9 uncorrected clips!).
    by_parent_names: dict[Path, set[str]] = {}
    for item in found:
        by_parent_names.setdefault(Path(item["root"]).parent.resolve(), set()).add(str(item["name"]))
    filtered: list[dict[str, Any]] = []
    for item in found:
        p_names = by_parent_names.get(Path(item["root"]).parent.resolve(), set())
        if str(item["name"]) == "synth_prototype_100" and "synth_prototype_100_steered" in p_names:
            continue
        filtered.append(item)
    return filtered


def discover_incoming_autolabel_runs(roots: Sequence[Path]) -> list[dict[str, Any]]:
    """Find completed `autolabel_video track` output runs (`tracks/*.jsonl` + `frames/`)."""
    found: list[dict[str, Any]] = []
    seen_real: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        cands = [root] + [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
        for cand in cands:
            if is_forbidden_source(cand.name):
                continue
            tracks_dir = cand / "tracks"
            frames_dir = cand / "frames"
            if not (tracks_dir.is_dir() and frames_dir.is_dir()):
                continue
            if not _is_staging_dir_ready(cand):
                continue
            jfiles = sorted(p for p in tracks_dir.glob("*.jsonl") if not p.name.endswith(".steps.jsonl"))
            if not jfiles:
                continue
            rp = os.path.realpath(cand)
            if rp in seen_real:
                continue
            seen_real.add(rp)
            found.append({"kind": "autolabel_tracks", "name": cand.name, "root": cand, "track_files": jfiles})
    return found


def _parse_gap_frames(gaps: Any) -> set[int]:
    """Parse `positive_supervision_gaps` across all formats (`interval`, `start_frame`/`end_frame`, `[s, e]`)."""
    out: set[int] = set()
    if not gaps:
        return out
    for g in gaps:
        if isinstance(g, dict):
            if "interval" in g and isinstance(g["interval"], (list, tuple)) and len(g["interval"]) >= 2:
                s, e = int(g["interval"][0]), int(g["interval"][1])
            elif "start_frame" in g or "start" in g:
                s = int(g.get("start_frame", g.get("start", 1)))
                e = int(g.get("end_frame", g.get("end", -1)))
            else:
                continue
        elif isinstance(g, (list, tuple)) and len(g) >= 2:
            s, e = int(g[0]), int(g[1])
        else:
            continue
        for fi in range(s, e + 1):
            out.add(fi)
    return out


def _decode_any_rle(rle: Any, orig_h: int, orig_w: int) -> np.ndarray:
    if rle is None:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)
    if isinstance(rle, str):
        return mask_util.decode({"size": [orig_h, orig_w], "counts": rle.encode("ascii")}).astype(np.uint8)
    if isinstance(rle, bytes):
        return mask_util.decode({"size": [orig_h, orig_w], "counts": rle}).astype(np.uint8)
    if isinstance(rle, dict):
        return mask_util.decode(rle).astype(np.uint8)
    if common_reader is not None and hasattr(common_reader, "decode_rle_counts"):
        return common_reader.decode_rle_counts(rle, orig_h, orig_w)
    return np.zeros((orig_h, orig_w), dtype=np.uint8)


def _decode_merged_rles(rles: Sequence[Any], orig_h: int, orig_w: int) -> np.ndarray:
    """Fast C-level union of multiple COCO RLEs on the same frame via `mask_util.merge`."""
    if not rles:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)
    if len(rles) == 1:
        return _decode_any_rle(rles[0], orig_h, orig_w)
    objs: list[dict[str, Any]] = []
    fallback: list[Any] = []
    for r in rles:
        if isinstance(r, str):
            objs.append({"size": [orig_h, orig_w], "counts": r.encode("ascii")})
        elif isinstance(r, bytes):
            objs.append({"size": [orig_h, orig_w], "counts": r})
        elif isinstance(r, dict) and "size" in r and "counts" in r:
            c = r["counts"]
            if isinstance(c, str):
                objs.append({"size": r["size"], "counts": c.encode("ascii")})
            elif isinstance(c, bytes):
                objs.append(r)
            else:
                fallback.append(r)
        else:
            fallback.append(r)
    if objs and not fallback:
        merged = mask_util.merge(objs, intersect=False)
        return mask_util.decode(merged).astype(np.uint8)
    out = mask_util.decode(mask_util.merge(objs, intersect=False)).astype(np.uint8) if objs else np.zeros((orig_h, orig_w), dtype=np.uint8)
    for r in fallback:
        out |= _decode_any_rle(r, orig_h, orig_w)
    return out


def _resize_mask_only(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    if mask.shape[0] == height and mask.shape[1] == width:
        return (mask > 0).astype(np.uint8)
    res = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return (res > 0).astype(np.uint8)


def _decode_packaged_clip_candidate(
    rec: dict[str, Any],
    *,
    release_name: str,
    media_dir: Path,
    pool: Any,
    t_len: int,
    height: int,
    width: int,
    max_tracks_per_clip: int = 2,
    split_label: str = "train",
    min_prompt_pixels: int = 16,
) -> list[dict[str, Any]]:
    """Convert one `train_v2` / `exp_4k_v1` / `synth_prototype_100` clip record into sVOS clips."""
    ds = str(rec.get("dataset") or release_name)
    vid = str(rec.get("video") or rec.get("clip_id") or "")
    cid = str(rec.get("clip_id") or vid)
    n_frames = int(rec.get("frames", 0))
    orig_h, orig_w = int(rec["height"]), int(rec["width"])
    if n_frames < 2:
        return []

    is_synth_exact = rec.get("supervision_kind") == "synthetic_3d_exact_modal_amodal"
    rkey = canonical_recording_key(ds, vid)
    tracks = rec.get("tracks") or []

    # Collect positive masked tracks and ignore regions per frame
    pos_candidates: list[tuple[tuple[int, int, float], dict[str, Any]]] = []
    ignore_by_frame: dict[int, list[Any]] = {}

    for tr in tracks:
        tiers = [str(t) for t in (tr.get("tiers") or ())]
        t_frames = [int(f) for f in (tr.get("frames") or ())]
        t_masks = tr.get("masks") or []
        t_rings = tr.get("mask_ignore_rings") or []
        msw = tr.get("mask_supervision_weights")
        is_pos = any(t in ("hard_positive", "soft_positive") for t in tiers) or (not tiers and bool(t_masks))

        for pos_i, fidx in enumerate(t_frames):
            tier_i = tiers[pos_i] if pos_i < len(tiers) else ("hard_positive" if is_pos else "ignore")
            m_rle = t_masks[pos_i] if pos_i < len(t_masks) else None
            if tier_i == "ignore" and m_rle:
                ignore_by_frame.setdefault(fidx, []).append(m_rle)
            if pos_i < len(t_rings) and t_rings[pos_i]:
                ignore_by_frame.setdefault(fidx, []).append(t_rings[pos_i])

        if not is_pos or len(t_frames) < 2:
            continue

        # Count observations with genuine positive mask supervision
        n_pos_masked = 0
        for pos_i in range(len(t_frames)):
            tier_i = tiers[pos_i] if pos_i < len(tiers) else "hard_positive"
            if tier_i not in ("hard_positive", "soft_positive"):
                continue
            if msw is not None and pos_i < len(msw) and float(msw[pos_i] or 0.0) <= 0.0:
                continue
            if pos_i < len(t_masks) and bool(t_masks[pos_i]):
                n_pos_masked += 1

        if n_pos_masked < 2:
            continue

        # Rank tracks deterministically: prefer full coverage, reappearance richness, and larger objects
        reapp = int(tr.get("reappearance_count") or 0)
        med_area = float(tr.get("median_box_eq_px") or 0.0)
        if med_area <= 0.0 and tr.get("boxes"):
            b0 = tr["boxes"][0]
            if b0 is not None and len(b0) >= 4:
                med_area = float(b0[2] or 0.0) * float(b0[3] or 0.0)
        pos_candidates.append(((n_pos_masked, min(reapp, 2), med_area), tr))

    if not pos_candidates:
        return []

    pos_candidates.sort(key=lambda item: item[0], reverse=True)
    chosen_tracks = [tr for _, tr in pos_candidates[: max(1, int(max_tracks_per_clip))]]
    plans: list[tuple[dict[str, Any], list[int], list[bool], float]] = []
    needed: set[int] = set()

    for tr in chosen_tracks:
        t_frames = [int(f) for f in (tr.get("frames") or ())]
        t_masks = tr.get("masks") or []
        tiers = [str(t) for t in (tr.get("tiers") or ())]
        weights = [float(w or 0.0) for w in (tr.get("weights") or ())]
        msw = tr.get("mask_supervision_weights")

        # Anchor t=0 strictly on a frame with genuine positive mask supervision
        pos_f = [
            f
            for i, f in enumerate(t_frames)
            if (i >= len(tiers) or tiers[i] in ("hard_positive", "soft_positive"))
            and (i < len(t_masks) and bool(t_masks[i]))
            and (msw is None or i >= len(msw) or float(msw[i] or 0.0) > 0.0)
        ]
        if not pos_f:
            continue
        f0 = pos_f[0]
        # Span from first positive mask frame to last annotated frame (or clip end for exact synth occlusion)
        last_f = (n_frames - 1) if is_synth_exact else max(pos_f[-1], min(n_frames - 1, t_frames[-1]))
        span = list(range(f0, max(f0 + 1, last_f + 1)))
        if len(span) >= t_len:
            idxs = np.round(np.linspace(0, len(span) - 1, t_len)).astype(int).tolist()
            f_seq = [span[i] for i in idxs]
            v_flags = [True] * t_len
        else:
            f_seq = span + [span[-1]] * (t_len - len(span))
            v_flags = [True] * len(span) + [False] * (t_len - len(span))

        # Mark frames inside `positive_supervision_gaps` as invalid (`valid=0`)!
        gap_frames = _parse_gap_frames(tr.get("positive_supervision_gaps"))
        for ti, fi in enumerate(f_seq):
            if ti > 0 and fi in gap_frames:
                v_flags[ti] = False

        w_track = float(np.mean([w for w in weights if w > 0])) if any(w > 0 for w in weights) else 1.0
        plans.append((tr, f_seq, v_flags, w_track))
        needed.update(f_seq)

    if not plans:
        return []

    sorted_needed = sorted(needed)
    decoded_imgs = pool.decode_rec_frames_rgb(rec, media_dir, sorted_needed)
    resized_rgb = {f: _resize_rgb_and_mask(img, None, height, width)[0] for f, img in zip(sorted_needed, decoded_imgs)}

    # Decode & resize union of all ignore masks ONCE per unique needed frame (C-level RLE merge!)
    resized_ignore: dict[int, np.ndarray | None] = {}
    for fi in sorted_needed:
        ign_list = ignore_by_frame.get(fi)
        if ign_list:
            iraw = _decode_merged_rles(ign_list, orig_h, orig_w)
            ires = _resize_mask_only(iraw, height, width)
            resized_ignore[fi] = ires if bool(ires.any()) else None
        else:
            resized_ignore[fi] = None

    out: list[dict[str, Any]] = []
    for tr, f_seq, v_flags, w_track in plans:
        t_frames = [int(f) for f in (tr.get("frames") or ())]
        t_masks = tr.get("masks") or []
        tiers = [str(t) for t in (tr.get("tiers") or ())]
        msw = tr.get("mask_supervision_weights")
        amodal_dense = tr.get("amodal_masks") if is_synth_exact else None
        modal_dense = tr.get("modal_masks") if is_synth_exact else None
        f_to_pos = {f: i for i, f in enumerate(t_frames)}

        rgb_arr = np.empty((t_len, height, width, 3), dtype=np.uint8)
        masks_u8 = np.zeros((t_len, height, width), dtype=np.uint8)
        ign_u8 = np.zeros((t_len, height, width), dtype=np.uint8)
        valid_arr = np.asarray(v_flags, dtype=np.uint8)
        present_arr = np.zeros((t_len,), dtype=np.uint8)
        has_ign = False

        for ti, fi in enumerate(f_seq):
            rgb_arr[ti] = resized_rgb[fi]
            pos = f_to_pos.get(fi)
            if v_flags[ti]:
                if pos is not None:
                    tier_i = tiers[pos] if pos < len(tiers) else "hard_positive"
                    msw_i = float(msw[pos]) if (msw is not None and pos < len(msw) and msw[pos] is not None) else 1.0
                    m_rle = t_masks[pos] if pos < len(t_masks) else None
                    if tier_i == "ignore" or msw_i <= 0.0:
                        valid_arr[ti] = 0
                    elif m_rle:
                        m_raw = _decode_any_rle(m_rle, orig_h, orig_w)
                        m_res = _resize_mask_only(m_raw, height, width)
                        masks_u8[ti] = m_res
                        if bool(m_res.any()):
                            present_arr[ti] = 1
                        elif not is_synth_exact:
                            # Box-only positive with an all-zero placeholder mask MUST NOT be treated as empty bg!
                            valid_arr[ti] = 0
                    elif not is_synth_exact:
                        valid_arr[ti] = 0
                elif is_synth_exact:
                    # Exact 3D synthetic: if amodal exists and modal is empty -> true 100%-occluded negative!
                    has_am = isinstance(amodal_dense, list) and fi < len(amodal_dense) and bool(amodal_dense[fi])
                    mod_rle = modal_dense[fi] if (isinstance(modal_dense, list) and fi < len(modal_dense)) else None
                    if mod_rle:
                        m_raw = _decode_any_rle(mod_rle, orig_h, orig_w)
                        m_res = _resize_mask_only(m_raw, height, width)
                        masks_u8[ti] = m_res
                        if bool(m_res.any()):
                            present_arr[ti] = 1
                    elif not has_am:
                        pass
                else:
                    if tr.get("occlusion_supervision_valid") is False:
                        valid_arr[ti] = 0

            ires = resized_ignore.get(fi)
            if ires is not None:
                ign_u8[ti] = ires
                has_ign = True

        if int(masks_u8[0].sum()) < min_prompt_pixels or int(valid_arr[0]) == 0:
            continue

        tid = int(tr.get("id") if tr.get("id") is not None else (tr.get("track_id") or 0))
        out.append(
            {
                "rgb": rgb_arr,
                "masks_packed": pack_bitmasks(masks_u8),
                "valid": valid_arr,
                "present": present_arr,
                "ignore_packed": pack_bitmasks(ign_u8) if has_ign else None,
                "meta": {
                    "clip_id": f"{release_name}:{cid}:tr{tid}:f{f_seq[0]}",
                    "dataset": ds,
                    "split": split_label,
                    "video": vid,
                    "recording_key": rkey,
                    "track_id": tid,
                    "frame_indices": [int(f) for f in f_seq],
                    "orig_h": orig_h,
                    "orig_w": orig_w,
                    "scale_mode": "resize_square",
                    "is_manual": False,
                    "has_ignore": has_ign,
                    "weight": round(float(w_track), 4),
                    "release": release_name,
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# Multiprocess Spawn Worker for Fast, Low-RAM Streaming Ingestion
# ---------------------------------------------------------------------------


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        os.nice(10)
    except OSError:
        pass
    cv2.setNumThreads(1)


def _build_shard_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Decode one shard's `(offset, size)` JSONL spans and write the memmap shard directly to disk (zero RGB IPC)."""
    jsonl_path = Path(task["jsonl"])
    media_dir = Path(task["media_dir"])
    release_name = str(task["release_name"])
    shard_dir = Path(task["shard_dir"])
    spans: list[tuple[int, int]] = task["spans"]
    t_len = int(task["t_len"])
    height = int(task["height"])
    width = int(task["width"])
    max_tracks = int(task["max_tracks_per_clip"])
    split_label = str(task["split_label"])
    blocklist_sets: dict[str, set[str]] | None = task["blocklist_sets"]
    track_sidecar = task.get("track_sidecar")
    max_clips_limit = int(task.get("max_clips_limit", 0))

    track_overlay = None
    if track_sidecar is not None:
        try:
            from dataset_quality.track_integrity import TrackIntegrityOverlay  # type: ignore

            track_overlay = TrackIntegrityOverlay(Path(track_sidecar))
        except Exception:
            track_overlay = None

    clips: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    scanned = 0
    rejected_leak = 0
    decode_errors = 0

    assert common_reader is not None
    pool = common_reader.PreadDatasetPool()
    try:
        with open(jsonl_path, "rb", buffering=0) as fh:
            for offset, size in spans:
                raw = os.pread(fh.fileno(), size, offset)
                rec = track_overlay.apply(raw) if track_overlay is not None else json.loads(raw)
                scanned += 1
                if blocklist_sets is not None and _is_record_blocked(rec, release_name, blocklist_sets):
                    rejected_leak += 1
                    continue
                try:
                    decoded = _decode_packaged_clip_candidate(
                        rec,
                        release_name=release_name,
                        media_dir=media_dir,
                        pool=pool,
                        t_len=t_len,
                        height=height,
                        width=width,
                        max_tracks_per_clip=max_tracks,
                        split_label=split_label,
                    )
                    for clip in decoded:
                        cid_k = clip["meta"]["clip_id"]
                        if cid_k in seen_cids:
                            continue
                        seen_cids.add(cid_k)
                        clips.append(clip)
                        if max_clips_limit > 0 and len(clips) >= max_clips_limit:
                            break
                except Exception:
                    decode_errors += 1
                if max_clips_limit > 0 and len(clips) >= max_clips_limit:
                    break
    finally:
        pool.close()
        if track_overlay is not None:
            track_overlay.close()

    if not clips:
        return {
            "release_name": release_name,
            "shard_dir": None,
            "num_clips": 0,
            "dataset_counts": {},
            "scanned": scanned,
            "rejected_leak": rejected_leak,
            "decode_errors": decode_errors,
        }

    info = write_vos_shard(shard_dir, clips, t_len=t_len, height=height, width=width)
    return {
        "release_name": release_name,
        "shard_dir": str(shard_dir),
        "num_clips": int(info["num_clips"]),
        "dataset_counts": info["dataset_counts"],
        "scanned": scanned,
        "rejected_leak": rejected_leak,
        "decode_errors": decode_errors,
    }


def _stream_ingest_packaged_releases(
    releases: Sequence[dict[str, Any]],
    *,
    out_shards_root: Path,
    cache_dir: Path,
    blocklist_sets: dict[str, set[str]] | None,
    existing_clip_ids: set[str],
    t_len: int,
    height: int,
    width: int,
    shard_size: int = 256,
    workers: int = 24,
    max_tracks_by_release: dict[str, int] | None = None,
    default_max_tracks: int = 2,
    split_label: str = "train",
    dry_run: bool = False,
    max_clips: int = 0,
) -> tuple[list[dict[str, Any]], Counter[str], list[dict[str, Any]], int, int]:
    """Decode & write packaged releases directly from `<= 32` workers to disk shards (zero RGB IPC)."""
    if common_reader is None:
        return [], Counter(), [{"error_no_common_reader": 1}], 0, 0

    eff_workers = max(1, min(32, int(workers)))
    shard_entries: list[dict[str, Any]] = []
    ds_counts: Counter[str] = Counter()
    source_reports: list[dict[str, Any]] = []
    total_rejected = 0
    total_written = 0
    shard_idx = 0

    # Build ALL shard tasks across ALL releases upfront so a single Pool(eff_workers) stays 100% utilized!
    all_tasks: list[dict[str, Any]] = []
    stats_by_rel: dict[str, dict[str, Any]] = {}

    for rel in releases:
        jsonl_path: Path = rel["jsonl"]
        spans = common_reader.load_jsonl_spans(jsonl_path)
        rname = str(rel["name"])
        mt = (max_tracks_by_release or {}).get(rname, default_max_tracks)
        st = {
            "source": str(rel["root"]),
            "kind": rel["kind"],
            "release": rname,
            "scanned_records": 0,
            "rejected_leak": 0,
            "skipped_existing": 0,
            "decode_errors": 0,
            "new_clips": 0,
        }
        stats_by_rel[rname] = st

        if dry_run:
            with open(jsonl_path, "rb", buffering=0) as fh:
                for offset, size in spans:
                    raw = os.pread(fh.fileno(), size, offset)
                    rec = json.loads(raw)
                    st["scanned_records"] += 1
                    if blocklist_sets is not None and _is_record_blocked(rec, rname, blocklist_sets):
                        st["rejected_leak"] += 1
                        continue
                    cid = str(rec.get("clip_id") or rec.get("video") or "")
                    prefix = f"{rname}:{cid}:"
                    if any(eid.startswith(prefix) for eid in existing_clip_ids):
                        st["skipped_existing"] += 1
                        continue
                    st["new_clips"] += 1
                    if max_clips > 0 and (total_written + st["new_clips"]) >= max_clips:
                        break
            total_rejected += st["rejected_leak"]
            total_written += st["new_clips"]
            source_reports.append(st)
            continue

        filtered_spans = spans
        if existing_clip_ids:
            existing_prefixes = {
                ":".join(eid.split(":")[:2]) + ":"
                for eid in existing_clip_ids
                if eid.startswith(f"{rname}:")
            }
            if existing_prefixes:
                filtered_spans = []
                with open(jsonl_path, "rb", buffering=0) as fh:
                    for offset, size in spans:
                        head = os.pread(fh.fileno(), min(size, 2048), offset)
                        m = re.search(rb'"clip_id"\s*:\s*"([^"]+)"', head)
                        if m:
                            cid = m.group(1).decode("utf-8", errors="ignore")
                            if f"{rname}:{cid}:" in existing_prefixes:
                                st["scanned_records"] += 1
                                st["skipped_existing"] += 1
                                continue
                        filtered_spans.append((offset, size))

        if not filtered_spans:
            source_reports.append(st)
            continue

        # Smaller chunks for 4K / MP4 releases so all workers share heavy clips evenly!
        if rname in ("exp_4k_v1", "synth_prototype_100", "synth_prototype_100_steered", "synth_tabletop", "synth_flight"):
            recs_per_shard = max(6, min(32, int(shard_size) // max(1, int(mt))))
        else:
            recs_per_shard = max(1, int(shard_size) // max(1, int(mt)))

        if max_clips > 0:
            all_tasks.append(
                {
                    "jsonl": str(jsonl_path),
                    "media_dir": str(rel["media_dir"]),
                    "release_name": rname,
                    "shard_dir": str(out_shards_root / f"shard_{shard_idx:04d}"),
                    "spans": filtered_spans,
                    "t_len": t_len,
                    "height": height,
                    "width": width,
                    "max_tracks_per_clip": mt,
                    "split_label": split_label,
                    "blocklist_sets": blocklist_sets,
                    "track_sidecar": str(rel["track_sidecar"]) if rel.get("track_sidecar") else None,
                    "max_clips_limit": max_clips,
                }
            )
            shard_idx += 1
            break
        else:
            for i in range(0, len(filtered_spans), recs_per_shard):
                all_tasks.append(
                    {
                        "jsonl": str(jsonl_path),
                        "media_dir": str(rel["media_dir"]),
                        "release_name": rname,
                        "shard_dir": str(out_shards_root / f"shard_{shard_idx:04d}"),
                        "spans": filtered_spans[i : i + recs_per_shard],
                        "t_len": t_len,
                        "height": height,
                        "width": width,
                        "max_tracks_per_clip": mt,
                        "split_label": split_label,
                        "blocklist_sets": blocklist_sets,
                        "track_sidecar": str(rel["track_sidecar"]) if rel.get("track_sidecar") else None,
                        "max_clips_limit": 0,
                    }
                )
                shard_idx += 1

    if dry_run or not all_tasks:
        return shard_entries, ds_counts, source_reports, total_rejected, total_written

    use_mp = eff_workers > 1 and len(all_tasks) > 1
    results: list[dict[str, Any]] = []
    if use_mp:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(eff_workers, len(all_tasks)), initializer=_worker_init) as pool:
            for res in pool.imap_unordered(_build_shard_worker, all_tasks, chunksize=1):
                results.append(res)
    else:
        for t_item in all_tasks:
            results.append(_build_shard_worker(t_item))

    results.sort(key=lambda r: str(r.get("shard_dir") or ""))
    for res in results:
        rname = str(res["release_name"])
        st = stats_by_rel[rname]
        st["scanned_records"] += int(res["scanned"])
        st["rejected_leak"] += int(res["rejected_leak"])
        st["decode_errors"] += int(res["decode_errors"])
        total_rejected += int(res["rejected_leak"])
        n_c = int(res["num_clips"])
        if n_c > 0 and res.get("shard_dir"):
            s_dir = Path(res["shard_dir"])
            rel_path = os.path.relpath(s_dir.resolve(), cache_dir.resolve())
            shard_entries.append(
                {
                    "path": rel_path,
                    "release": rname,
                    "num_clips": n_c,
                    "dataset_counts": res["dataset_counts"],
                }
            )
            for k, v in res["dataset_counts"].items():
                ds_counts[k] += int(v)
            st["new_clips"] += n_c
            total_written += n_c

    for rel in releases:
        st = stats_by_rel[str(rel["name"])]
        if st not in source_reports:
            source_reports.append(st)

    shard_entries.sort(key=lambda s: s["path"])
    return shard_entries, ds_counts, source_reports, total_rejected, total_written


def build_custom_val_cache(
    release_root: Path,
    *,
    manifests_dir: Path,
    cache_dir: Path,
    t_len: int = 8,
    height: int = 512,
    width: int = 512,
    workers: int = 24,
    shard_size: int = 128,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build immutable frozen `manifests/custom_val_videos.json` (`chmod 444`) from custom val splits."""
    out_manifest = manifests_dir / "custom_val_videos.json"
    if out_manifest.is_file():
        sha = verify_manifest_sha256(out_manifest)
        meta = json.loads(out_manifest.read_text())
        return {
            "status": "already_frozen",
            "manifest": str(out_manifest),
            "sha256": sha,
            "num_clips": int(meta.get("num_clips", 0)),
        }

    val_releases: list[dict[str, Any]] = []
    for rel, sp, msub in (
        ("train_v2", "val_internal", "frames"),
        ("exp_4k_v1", "val_internal", "frames"),
        ("synth_prototype_100", "eval_airborne", "videos"),
    ):
        jp = release_root / rel / "annotations" / f"{sp}.jsonl"
        md = release_root / rel / msub
        if jp.is_file() and md.is_dir():
            val_releases.append(
                {
                    "kind": "packaged_release",
                    "name": f"{rel}_{sp}",
                    "root": release_root / rel,
                    "jsonl": jp,
                    "media_dir": md,
                    "track_sidecar": None,
                }
            )

    if dry_run or not val_releases:
        return {"status": "dry_run" if dry_run else "no_val_splits", "val_releases": len(val_releases)}

    out_shards = cache_dir / "custom_val_frozen"
    out_shards.mkdir(parents=True, exist_ok=True)
    shard_entries, ds_counts, reports, _, n_written = _stream_ingest_packaged_releases(
        val_releases,
        out_shards_root=out_shards,
        cache_dir=cache_dir,
        blocklist_sets=None,  # These ARE the held-out custom val clips!
        existing_clip_ids=set(),
        t_len=t_len,
        height=height,
        width=width,
        shard_size=shard_size,
        workers=workers,
        max_tracks_by_release={"train_v2_val_internal": 1, "exp_4k_v1_val_internal": 1, "synth_prototype_100_eval_airborne": 3},
        default_max_tracks=1,
        split_label="val",
        dry_run=False,
    )

    ds_meta = json.loads((release_root / "dataset.json").read_text()) if (release_root / "dataset.json").is_file() else {}
    payload = {
        "format_version": SHARD_FORMAT_VERSION,
        "version": f"custom_val_{ds_meta.get('tag', 'v1')}",
        "lfs_release_tag": ds_meta.get("tag"),
        "split": "val",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_root": str(cache_dir.resolve()),
        "T": t_len,
        "H": height,
        "W": width,
        "num_clips": n_written,
        "dataset_counts": dict(sorted(ds_counts.items())),
        "shards": shard_entries,
    }
    _atomic_write_json(out_manifest, payload)
    sha = compute_file_sha256(out_manifest)
    sha_p = out_manifest.with_suffix(".sha256")
    sha_p.write_text(f"{sha}  {out_manifest.name}\n")
    # Freeze read-only (`chmod 444`) just like `val_videos.json`!
    os.chmod(out_manifest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(sha_p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return {
        "status": "frozen",
        "manifest": str(out_manifest),
        "sha256": sha,
        "num_clips": n_written,
        "dataset_counts": dict(sorted(ds_counts.items())),
        "sources": reports,
    }


def sync_dataset(
    *,
    manifests_dir: Path,
    cache_dir: Path,
    incoming_dir: Path,
    video_data_dir: Path,
    autolabel_repo_dir: Path,
    git_pull: bool = False,
    sync_lfs_datasets: bool = False,
    lfs_datasets_dir: Path = DEFAULT_LFS_DATASETS_DIR,
    lfs_restored_dir: Path | None = None,
    expected_lfs_commit: str | None = None,
    build_custom_val: bool = False,
    authoritative_lfs_manifest: bool = True,
    dry_run: bool = False,
    max_new_clips: int = 0,
    shard_size: int = 256,
    workers: int = 24,
    max_tracks_per_clip: int = 2,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Verify immutable frozen validation manifest SHA-256!
    val_manifest_path = manifests_dir / "val_videos.json"
    val_sha = verify_manifest_sha256(val_manifest_path) if val_manifest_path.is_file() else None
    blocklist_path = manifests_dir / "val_blocklist.json"
    if not blocklist_path.is_file():
        raise FileNotFoundError(
            f"Missing {blocklist_path}; run scripts/build_vos_cache.py first to freeze val & blocklist."
        )

    # 2. Optional git pull on external/autolabel_video & incremental LFS `datasets`-branch sync
    git_info = _try_git_pull_autolabel(autolabel_repo_dir, dry_run=dry_run) if git_pull else {"status": "disabled"}
    lfs_info: dict[str, Any] = {"status": "disabled"}
    active_lfs_root: Path | None = lfs_restored_dir
    if sync_lfs_datasets:
        lfs_info = sync_lfs_datasets_repo(
            lfs_datasets_dir,
            expected_commit=expected_lfs_commit,
            dry_run=dry_run,
            restore_workers=min(16, max(1, workers)),
        )
        if lfs_info.get("restored_dir"):
            active_lfs_root = Path(lfs_info["restored_dir"])

    # 3. Load current latest train manifest version
    cur_v, cur_manifest_path = _find_latest_train_manifest(manifests_dir)
    if cur_manifest_path is None:
        raise FileNotFoundError(
            f"No train_manifest_vN.json found in {manifests_dir}; run scripts/build_vos_cache.py first."
        )
    cur_data, existing_clip_ids = _load_existing_clip_ids(cur_manifest_path)
    t_len = int(cur_data["T"])
    height = int(cur_data["H"])
    width = int(cur_data["W"])

    # 4. If an LFS restored release is active, extend val_blocklist FIRST (before touching train clips!)
    blocklist_ext_info: dict[str, Any] | None = None
    custom_val_info: dict[str, Any] | None = None
    lfs_meta: dict[str, Any] = {}

    if active_lfs_root is not None and active_lfs_root.is_dir():
        if (active_lfs_root / "dataset.json").is_file():
            lfs_meta = json.loads((active_lfs_root / "dataset.json").read_text())
        # Short-circuit idempotently if this exact LFS tag + annotations_sha256 is ALREADY published
        if (
            not dry_run
            and lfs_meta.get("tag")
            and cur_data.get("lfs_release_tag") == lfs_meta.get("tag")
            and cur_data.get("lfs_annotations_sha256") == lfs_meta.get("annotations_sha256")
            and not build_custom_val
        ):
            return {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": "up_to_date",
                "dry_run": False,
                "current_version": f"v{cur_v}",
                "current_clips": int(cur_data["num_clips"]),
                "lfs_release_tag": lfs_meta.get("tag"),
                "val_manifest_sha256": val_sha,
                "git_pull": git_info,
                "lfs_sync": lfs_info,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        blocklist_ext_info = extend_val_blocklist_from_release(active_lfs_root, blocklist_path, dry_run=dry_run)
        if build_custom_val:
            custom_val_info = build_custom_val_cache(
                active_lfs_root,
                manifests_dir=manifests_dir,
                cache_dir=cache_dir,
                t_len=t_len,
                height=height,
                width=width,
                workers=workers,
                dry_run=dry_run,
            )

    blocklist_sets = _load_extended_blocklist_sets(blocklist_path)

    # 5. Discover incoming packaged releases & autolabel runs
    is_auth_lfs = bool(
        authoritative_lfs_manifest
        and active_lfs_root is not None
        and active_lfs_root.is_dir()
    )
    if is_auth_lfs:
        scan_roots = [active_lfs_root]
        # Clean authoritative release manifest: 0 overlap with custom_val_videos.json and 0 stale v0 shards!
        # If parent manifest was ALSO an authoritative LFS release, reuse non-changed clips only when same tag.
        dedup_ids: set[str] = set()
    else:
        scan_roots = [incoming_dir, video_data_dir / "releases"]
        if active_lfs_root is not None and active_lfs_root.is_dir():
            scan_roots.insert(0, active_lfs_root)
        dedup_ids = set(existing_clip_ids)

    packaged = discover_incoming_packaged_releases(scan_roots)
    autolabel_runs = discover_incoming_autolabel_runs([incoming_dir, video_data_dir / "releases"])

    # Incremental per-release shard reuse across consecutive authoritative LFS releases!
    reused_shards: list[dict[str, Any]] = []
    reused_ds_counts: Counter[str] = Counter()
    reused_releases: list[dict[str, Any]] = []
    current_release_shas: dict[str, str] = {}

    if is_auth_lfs and cur_data.get("authoritative_release"):
        # Resolve parent manifest's shards by release & parent train.jsonl SHA-256s
        parent_rel_shas: dict[str, str] = dict(cur_data.get("release_jsonl_sha256") or {})
        parent_tag = cur_data.get("lfs_release_tag")
        parent_restored = (lfs_datasets_dir / "restored" / str(parent_tag)) if parent_tag else None
        parent_cache_root = Path(cur_data.get("cache_root", cache_dir))

        parent_shards_by_rel: dict[str, list[dict[str, Any]]] = {}
        for s_entry in cur_data.get("shards", ()):
            s_rel = s_entry.get("release")
            if not s_rel:
                meta_p = parent_cache_root / s_entry["path"] / "meta.json"
                if meta_p.is_file():
                    meta = json.loads(meta_p.read_text())
                    rels = {str(c.get("release")) for c in meta.get("clips", ()) if c.get("release")}
                    if len(rels) == 1:
                        s_rel = next(iter(rels))
            if s_rel:
                parent_shards_by_rel.setdefault(str(s_rel), []).append({**s_entry, "release": str(s_rel)})

        remaining_packaged: list[dict[str, Any]] = []
        for rel in packaged:
            rname = str(rel["name"])
            rsha = compute_file_sha256(rel["jsonl"])
            current_release_shas[rname] = rsha
            prev_sha = parent_rel_shas.get(rname)
            if prev_sha is None and parent_restored is not None:
                prev_jp = parent_restored / rname / "annotations" / "train.jsonl"
                if prev_jp.is_file():
                    prev_sha = compute_file_sha256(prev_jp)
            prev_shards = parent_shards_by_rel.get(rname, [])
            # Reuse zero-copy if train.jsonl SHA-256 is identical and all shard dirs exist!
            if (
                prev_sha == rsha
                and prev_shards
                and all((parent_cache_root / s["path"] / "rgb.bin").is_file() for s in prev_shards)
            ):
                n_reused = sum(int(s["num_clips"]) for s in prev_shards)
                reused_shards.extend(prev_shards)
                for s in prev_shards:
                    for k, v in (s.get("dataset_counts") or {}).items():
                        reused_ds_counts[k] += int(v)
                reused_releases.append(
                    {
                        "source": str(rel["root"]),
                        "kind": "reused_unchanged_release",
                        "release": rname,
                        "reused_shards": len(prev_shards),
                        "reused_clips": n_reused,
                        "jsonl_sha256": rsha[:16],
                    }
                )
            else:
                remaining_packaged.append(rel)
        packaged = remaining_packaged
    else:
        for rel in packaged:
            current_release_shas[str(rel["name"])] = compute_file_sha256(rel["jsonl"])

    next_v = cur_v + 1
    delta_root = cache_dir / f"train_v{next_v}_delta"
    if not dry_run and packaged:
        delta_root.mkdir(parents=True, exist_ok=True)

    max_tracks_map = {
        "train_v2": int(max_tracks_per_clip),
        "exp_4k_v1": max(3, int(max_tracks_per_clip)),
        "synth_prototype_100": max(3, int(max_tracks_per_clip)),
        "synth_prototype_100_steered": max(3, int(max_tracks_per_clip)),
        "synth_tabletop": max(3, int(max_tracks_per_clip)),
        "synth_flight": max(3, int(max_tracks_per_clip)),
    }

    new_shard_entries, delta_ds_counts, source_reports, total_rejected_leak, total_new_found = (
        _stream_ingest_packaged_releases(
            packaged,
            out_shards_root=delta_root,
            cache_dir=cache_dir,
            blocklist_sets=blocklist_sets,
            existing_clip_ids=dedup_ids,
            t_len=t_len,
            height=height,
            width=width,
            shard_size=shard_size,
            workers=workers,
            max_tracks_by_release=max_tracks_map,
            default_max_tracks=max_tracks_per_clip,
            split_label="train",
            dry_run=dry_run,
            max_clips=max_new_clips,
        )
    )

    for run in autolabel_runs:
        source_reports.append(
            {
                "source": str(run["root"]),
                "kind": run["kind"],
                "track_files": len(run["track_files"]),
                "status": "detected_raw_track_run",
            }
        )

    # 6. If nothing new or dry-run, exit cleanly without mutating train manifests!
    if total_new_found == 0 or dry_run:
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "dry_run" if dry_run else "up_to_date",
            "dry_run": dry_run,
            "current_version": f"v{cur_v}",
            "current_clips": int(cur_data["num_clips"]),
            "val_manifest_sha256": val_sha,
            "git_pull": git_info,
            "lfs_sync": lfs_info,
            "blocklist_extension": blocklist_ext_info,
            "custom_val": custom_val_info,
            "incoming_sources_scanned": len(source_reports),
            "new_clips_detected": total_new_found,
            "rejected_leak_clips": total_rejected_leak,
            "sources": source_reports,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    # 7. Atomically write `train_manifest_v{N+1}.json` + `.sha256` & update `latest_train_manifest.json`
    if is_auth_lfs:
        combined_shards = reused_shards + new_shard_entries
        ds_counts = Counter(reused_ds_counts)
        for k, v in delta_ds_counts.items():
            ds_counts[k] += int(v)
        total_clips = sum(int(s["num_clips"]) for s in combined_shards)
    else:
        combined_shards = list(cur_data["shards"]) + new_shard_entries
        ds_counts = Counter(cur_data.get("dataset_counts", {}))
        for k, v in delta_ds_counts.items():
            ds_counts[k] += int(v)
        total_clips = int(cur_data["num_clips"]) + total_new_found

    source_reports = reused_releases + source_reports

    next_manifest_path = manifests_dir / f"train_manifest_v{next_v}.json"
    next_payload: dict[str, Any] = {
        "format_version": SHARD_FORMAT_VERSION,
        "version": f"v{next_v}",
        "parent_version": f"v{cur_v}",
        "authoritative_release": is_auth_lfs,
        "split": "train",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_root": str(cache_dir.resolve()),
        "T": t_len,
        "H": height,
        "W": width,
        "num_clips": total_clips,
        "dataset_counts": dict(sorted(ds_counts.items())),
        "release_jsonl_sha256": dict(sorted(current_release_shas.items())),
        "shards": combined_shards,
    }
    if lfs_meta:
        next_payload["lfs_release_tag"] = lfs_meta.get("tag")
        next_payload["lfs_annotations_sha256"] = lfs_meta.get("annotations_sha256")
        next_payload["lfs_media_sha256"] = lfs_meta.get("media_sha256")
        next_payload["lfs_code_commit"] = lfs_meta.get("code_commit")

    _atomic_write_json(next_manifest_path, next_payload)
    next_sha = compute_file_sha256(next_manifest_path)
    next_manifest_path.with_suffix(".sha256").write_text(f"{next_sha}  {next_manifest_path.name}\n")
    _atomic_symlink(manifests_dir / "latest_train_manifest.json", next_manifest_path.name)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "updated",
        "dry_run": False,
        "previous_version": f"v{cur_v}",
        "new_version": f"v{next_v}",
        "authoritative_release": is_auth_lfs,
        "lfs_release_tag": lfs_meta.get("tag"),
        "new_manifest": str(next_manifest_path),
        "new_manifest_sha256": next_sha,
        "val_manifest_sha256": val_sha,
        "added_clips": total_new_found,
        "total_clips": total_clips,
        "dataset_counts": dict(sorted(ds_counts.items())),
        "rejected_leak_clips": total_rejected_leak,
        "git_pull": git_info,
        "lfs_sync": lfs_info,
        "blocklist_extension": blocklist_ext_info,
        "custom_val": custom_val_info,
        "sources": source_reports,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    with open(manifests_dir / "sync_audit.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "data" / "manifests")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "vos_cache")
    parser.add_argument("--incoming-dir", type=Path, default=REPO_ROOT / "data" / "incoming")
    parser.add_argument("--video-data-dir", type=Path, default=Path("/home/catid/video_data"))
    parser.add_argument("--autolabel-repo-dir", type=Path, default=REPO_ROOT / "external" / "autolabel_video")
    parser.add_argument("--lfs-datasets-dir", type=Path, default=DEFAULT_LFS_DATASETS_DIR)
    parser.add_argument("--lfs-restored-dir", type=Path, default=None, help="Optional pre-restored release directory")
    parser.add_argument("--expected-lfs-commit", type=str, default=None, help="Optional pinned 40-char git SHA for LFS datasets checkout")
    parser.add_argument("--git-pull", action="store_true", help="Pull latest metadata on external/autolabel_video")
    parser.add_argument("--sync-lfs-datasets", action="store_true", help="Pull & restore latest Git LFS datasets branch")
    parser.add_argument("--build-custom-val", action="store_true", help="Freeze custom_val_videos.json from release val splits")
    parser.add_argument("--union-parent", action="store_true", help="Union with parent shards instead of clean authoritative release")
    parser.add_argument("--dry-run", action="store_true", help="Inspect sources without writing shards/manifests")
    parser.add_argument("--max-new-clips", type=int, default=0, help="Optional cap on newly ingested clips")
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=24, help="Max CPU decode workers (capped at 32)")
    parser.add_argument("--max-tracks-per-clip", type=int, default=2)
    args = parser.parse_args(argv)

    result = sync_dataset(
        manifests_dir=args.manifests_dir,
        cache_dir=args.cache_dir,
        incoming_dir=args.incoming_dir,
        video_data_dir=args.video_data_dir,
        autolabel_repo_dir=args.autolabel_repo_dir,
        git_pull=args.git_pull,
        sync_lfs_datasets=args.sync_lfs_datasets,
        lfs_datasets_dir=args.lfs_datasets_dir,
        lfs_restored_dir=args.lfs_restored_dir,
        expected_lfs_commit=args.expected_lfs_commit,
        build_custom_val=args.build_custom_val,
        authoritative_lfs_manifest=not args.union_parent,
        dry_run=args.dry_run,
        max_new_clips=args.max_new_clips,
        shard_size=args.shard_size,
        workers=args.workers,
        max_tracks_per_clip=args.max_tracks_per_clip,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
