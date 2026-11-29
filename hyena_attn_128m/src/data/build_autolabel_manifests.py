#!/usr/bin/env python3
"""Read-Only AutoLabel Video -> `edge_vos_v1` Converter, Manifest Builder & Full Auditor.

Strictly READ-ONLY on `/home/catid/distill_vos_env/data/autolabel_video`:
  - Never edits, commits to, creates files inside, or pushes to the git repo.
  - All unpacked staging, materialized RGB/mask files, and manifests live strictly under
    `/home/catid/distill_vos_env/data/` and `/home/catid/distill_vos_env/tmp/` (never `/tmp` or `/scratch`).

Outputs under `/home/catid/distill_vos_env/data/`:
  - `autolabel_vos/JPEGImages/<clip_id>/%05d.jpg`
  - `autolabel_vos/Annotations/<clip_id>/%05d.png` (single-channel uint8: 0=bg, 1..K=obj, 255=void)
  - `manifests/val_autolabel.json`         (100 held-out autolabel_video clips, 0 overlap with train/other vals)
  - `manifests/train_autolabel.json`       (autolabel_video train + disjoint unified human-GT VOS clips)
  - `manifests/train_distill_clips.json`   (combined DAVIS-17 + MOSE + YTVOS-19 + autolabel train)
  - `manifests/manifest_stats.json`        (full audit summary, split provenance, git HEAD, SHA256s)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

_DISTILL_ROOT = Path("/home/catid/distill_vos")
if str(_DISTILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DISTILL_ROOT))

from src.data.rle import decode_coco_rle  # noqa: E402
from src.data.vos_dataset import DEFAULT_DISTILL_DATASET_WEIGHTS  # noqa: E402

SCHEMA_VERSION = "edge_vos_v1"
DEFAULT_SPLIT_SEED = 20260401
DEFAULT_REPO_DIR = Path("/home/catid/distill_vos_env/data/autolabel_video")
DEFAULT_DATA_ROOT = Path("/home/catid/distill_vos_env/data")
DEFAULT_EDGE_DATA_ROOT = Path("/home/catid/edge_video_env/data")
DEFAULT_TMP_ROOT = Path("/home/catid/distill_vos_env/tmp")

_FORBIDDEN_PREFIXES = ("/tmp", "/var/tmp", "/scratch")


def assert_home_path(path: Path, label: str = "path") -> Path:
    s = str(path.resolve()) if path.is_absolute() else str(path)
    for bad in _FORBIDDEN_PREFIXES:
        if s == bad or s.startswith(bad + "/"):
            raise ValueError(f"Forbidden non-/home path for {label}: {s}")
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
    """Atomically write JSON with PID+UUID temp file + fsync + os.replace; return SHA256."""
    assert_home_path(path, "manifest_output")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    encoded = (json.dumps(payload, indent=2, sort_keys=False) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return hashlib.sha256(encoded).hexdigest()


def deterministic_hash(seed: int, namespace: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{namespace}:{key}".encode("utf-8")).hexdigest()


def verify_repo_readonly_and_lfs(repo_dir: Path, verify_sha256: bool = False) -> Dict[str, Any]:
    """Verify git repo is clean, read-only, and all Git LFS files are materialized."""
    if not (repo_dir / ".git").exists():
        raise FileNotFoundError(f"Git repo not found at {repo_dir}")

    head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True).strip()
    if dirty:
        raise RuntimeError(f"autolabel_video repo is dirty (must stay strictly clean/read-only):\n{dirty[:500]}")

    lfs_out = subprocess.check_output(["git", "-C", str(repo_dir), "lfs", "ls-files"], text=True)
    lfs_lines = [ln for ln in lfs_out.splitlines() if ln.strip()]
    unmaterialized = [ln for ln in lfs_lines if " - " in ln]
    if unmaterialized:
        raise RuntimeError(
            f"{len(unmaterialized)} Git LFS files are still unmaterialized pointers (run git lfs pull): "
            f"{unmaterialized[:3]}"
        )

    arch_dir = repo_dir / "handoff" / "archives"
    pointer_files: List[str] = []
    archive_sizes: Dict[str, int] = {}
    if arch_dir.is_dir():
        for p in sorted(arch_dir.iterdir()):
            if not p.is_file():
                continue
            sz = p.stat().st_size
            archive_sizes[p.name] = sz
            if sz < 1024:
                head_txt = p.read_bytes()[:64]
                if b"git-lfs.github.com/spec" in head_txt:
                    pointer_files.append(p.name)
    if pointer_files:
        raise RuntimeError(f"Found raw Git LFS pointer files in {arch_dir}: {pointer_files}")

    if verify_sha256 and (repo_dir / "handoff" / "SHA256SUMS").is_file():
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "../SHA256SUMS"],
            cwd=str(arch_dir),
            check=True,
        )

    return {
        "git_head": head,
        "git_branch": branch,
        "lfs_file_count": len(lfs_lines),
        "archives_total_bytes": sum(archive_sizes.values()),
    }


def _resolve_unified_frame_path(unpacked_video_data: Path, media: Mapping[str, Any], frame_idx: int) -> Path:
    rel_dir = str(media["dir"]).split("video_data/")[-1]
    base = unpacked_video_data / rel_dir
    if "files" in media:
        files = media["files"]
        if not (0 <= frame_idx < len(files)):
            raise IndexError(f"frame_idx {frame_idx} out of bounds for {len(files)} files in {base}")
        return base / files[frame_idx]
    first = int(media.get("first", 0))
    step = int(media.get("step", 1))
    pattern = str(media["pattern"])
    return base / (pattern % (first + frame_idx * step))


def _decode_mp4_frames_ffmpeg(
    mp4_path: Path,
    frame_indices: Sequence[int],
    target_wh: Tuple[int, int],
) -> Dict[int, np.ndarray]:
    """Decode exact presentation-order MP4 frames via ffmpeg rawvideo pipe (0 disk temp files)."""
    wanted = sorted(set(int(i) for i in frame_indices))
    if not wanted:
        return {}
    w, h = int(target_wh[0]), int(target_wh[1])
    expr = "+".join(f"eq(n\\,{n})" for n in wanted)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(mp4_path),
        "-vf",
        f"select='{expr}',scale={w}:{h}:flags=area",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {mp4_path}: {proc.stderr.decode('utf-8', 'replace')[:400]}")
    buf = proc.stdout
    frame_bytes = w * h * 3
    expected_bytes = len(wanted) * frame_bytes
    if len(buf) != expected_bytes:
        raise RuntimeError(
            f"ffmpeg decoded {len(buf)} bytes (expected {expected_bytes} for {len(wanted)} frames at {w}x{h}) "
            f"from {mp4_path}"
        )
    out: Dict[int, np.ndarray] = {}
    for idx, fn in enumerate(wanted):
        arr = np.frombuffer(buf, dtype=np.uint8, count=frame_bytes, offset=idx * frame_bytes).reshape(h, w, 3)
        out[fn] = arr.copy()
    return out


def composite_track_masks(
    height: int,
    width: int,
    frame_clean_masks: Sequence[Tuple[int, np.ndarray]],
    frame_carried_masks: Sequence[Tuple[int, np.ndarray]] = (),
    *,
    mark_carried_void: bool = False,
) -> np.ndarray:
    """Composite binary object masks into a single-channel uint8 mask using descending-area painter's order.

    Larger objects are painted first so smaller foreground/nested objects naturally sit on top.
    Optional carried observations of kept tracks can mark otherwise-background pixels as void (255).
    """
    canvas = np.zeros((height, width), dtype=np.uint8)
    # Sort descending by area, tie-break by track ID for strict determinism
    ordered = sorted(
        ((int(m.sum()), int(oid), m) for oid, m in frame_clean_masks),
        key=lambda item: (-item[0], item[1]),
    )
    for area, oid, mask in ordered:
        if area <= 0:
            continue
        canvas[mask] = oid

    if mark_carried_void and frame_carried_masks:
        for _oid, cmask in frame_carried_masks:
            canvas[(canvas == 0) & cmask] = 255

    return canvas


def _save_jpeg_atomic(img: Image.Image, path: Path, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    img.save(tmp, format="JPEG", quality=quality, subsampling=2, optimize=True)
    os.replace(tmp, path)


def _save_mask_png_atomic(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    Image.fromarray(mask, mode="L").save(tmp, format="PNG", compress_level=6)
    os.replace(tmp, path)


def _process_final3_clip(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: convert one tracktool/runs/final3 clip into edge_vos_v1 JPGs + uint8 PNGs."""
    clip_id: str = task["clip_id"]
    dataset: str = task["dataset"]
    source_subset: str = task["source_subset"]
    source_dataset: str = task["source_dataset"]
    source_video: str = task["source_video"]
    split: str = task["split"]
    jsonl_path = Path(task["jsonl_path"])
    unpacked_vd = Path(task["unpacked_vd"])
    media: Dict[str, Any] = task["media"]
    data_root = Path(task["data_root"])
    vos_rel_dir: str = task["vos_rel_dir"]
    max_objects: int = int(task["max_objects"])
    allow_void_carried: bool = bool(task["allow_void_carried"])
    min_track_pixels: int = int(task.get("min_track_pixels", 16))
    min_track_frames: int = int(task.get("min_track_frames", 2))
    skip_existing: bool = bool(task.get("skip_existing", False))

    rows = [json.loads(ln) for ln in jsonl_path.open("r", encoding="utf-8") if ln.strip()]
    rows.sort(key=lambda r: int(r["frame"]))
    if len(rows) < 2:
        return {"ok": False, "clip_id": clip_id, "reason": f"too_few_rows({len(rows)})"}

    height = int(rows[0]["height"])
    width = int(rows[0]["width"])
    for r in rows:
        if int(r["height"]) != height or int(r["width"]) != width:
            return {"ok": False, "clip_id": clip_id, "reason": "inconsistent_frame_dimensions"}

    # 1. Rank & select clean tracks (prefer dual-vote consensus; fallback to single-vote only if 0 dual-vote)
    track_stats: Dict[int, Dict[str, Any]] = {}
    for fi, row in enumerate(rows):
        for o in row.get("objects", []):
            if not o.get("mask"):
                continue
            if o.get("iscrowd", False):
                continue
            tid = int(o["track"])
            st = track_stats.setdefault(
                tid,
                {
                    "clean_frames": set(),
                    "areas": [],
                    "max_votes": 0,
                    "label": str(o.get("label", "")),
                    "category": str(o.get("category", "")),
                },
            )
            votes = int(o.get("votes", 0) or 0)
            if votes > st["max_votes"]:
                st["max_votes"] = votes
            is_carried = bool(o.get("missed"))
            area = int(o.get("mask_area", 0) or 0)
            if (not is_carried) and area >= max(min_track_pixels, 32):
                st["clean_frames"].add(fi)
                st["areas"].append(area)

    dual_candidates = [
        (len(st["clean_frames"]), float(np.median(st["areas"])), tid)
        for tid, st in track_stats.items()
        if len(st["clean_frames"]) >= min_track_frames and st["max_votes"] >= 2
    ]
    if dual_candidates:
        candidates = dual_candidates
        selection_tier = "votes>=2"
    else:
        candidates = [
            (len(st["clean_frames"]), float(np.median(st["areas"])), tid)
            for tid, st in track_stats.items()
            if len(st["clean_frames"]) >= min_track_frames
        ]
        selection_tier = "votes>=1_fallback"

    if not candidates:
        return {"ok": False, "clip_id": clip_id, "reason": "no_multiframe_tracks"}

    # Sort descending by (num_clean_frames, median_area), ascending tid for determinism
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    selected_tids = [tid for _, _, tid in candidates[: min(max_objects, 254)]]
    temp_oid_map = {tid: idx + 1 for idx, tid in enumerate(selected_tids)}

    # 2. Decode RLEs and composite each frame using descending-area painter's order
    raw_composited: List[np.ndarray] = []
    for row in rows:
        clean_pairs: List[Tuple[int, np.ndarray]] = []
        carried_pairs: List[Tuple[int, np.ndarray]] = []
        for o in row.get("objects", []):
            tid = int(o["track"])
            temp_oid = temp_oid_map.get(tid)
            if temp_oid is None or not o.get("mask"):
                continue
            m = decode_coco_rle(o["mask"])
            if m.shape != (height, width):
                return {
                    "ok": False,
                    "clip_id": clip_id,
                    "reason": f"rle_shape_mismatch({m.shape}!={(height, width)})",
                }
            if o.get("missed"):
                if allow_void_carried:
                    carried_pairs.append((temp_oid, m))
            else:
                if int(m.sum()) >= min_track_pixels:
                    clean_pairs.append((temp_oid, m))
        canvas = composite_track_masks(
            height,
            width,
            clean_pairs,
            carried_pairs,
            mark_carried_void=allow_void_carried,
        )
        raw_composited.append(canvas)

    # 3. Post-compositing visibility verification (drop tracks completely occluded by smaller objects)
    num_frames = len(raw_composited)
    visible_frames: Dict[int, List[int]] = collections.defaultdict(list)
    for fi, canvas in enumerate(raw_composited):
        vals, counts = np.unique(canvas, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            if 0 < v < 255 and c >= min_track_pixels:
                visible_frames[v].append(fi)

    surviving_temp_oids: List[int] = []
    for temp_oid in range(1, len(selected_tids) + 1):
        vis = visible_frames.get(temp_oid, [])
        if len(vis) < min_track_frames:
            continue
        if split == "val" and vis[0] >= num_frames - 1:
            continue
        surviving_temp_oids.append(temp_oid)

    if not surviving_temp_oids:
        return {"ok": False, "clip_id": clip_id, "reason": "no_surviving_tracks_after_compositing"}

    # Remap surviving temp IDs contiguously -> 1..K_final, preserve 255 void (never present in val)
    lut = np.zeros(256, dtype=np.uint8)
    for new_oid, old_oid in enumerate(surviving_temp_oids, start=1):
        lut[old_oid] = new_oid
    if allow_void_carried:
        lut[255] = 255

    final_masks = [lut[canvas] for canvas in raw_composited]
    # Remove tiny residual occlusion slivers (< min_track_pixels) so every present/prompt mask is crisp
    for fm in final_masks:
        vals, counts = np.unique(fm, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            if 0 < v < 255 and c < min_track_pixels:
                fm[fm == v] = 0
    if split == "val":
        for fm in final_masks:
            if (fm == 255).any():
                return {"ok": False, "clip_id": clip_id, "reason": "unexpected_void_in_val"}

    # 4. Extract RGB frames matching exact (width, height) and save JPG + PNG atomically
    jpg_dir = data_root / vos_rel_dir / "JPEGImages" / clip_id
    png_dir = data_root / vos_rel_dir / "Annotations" / clip_id
    jpg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    source_frame_nums = [int(r["frame"]) for r in rows]
    need_decode_rgb = not (
        skip_existing
        and all((jpg_dir / f"{fi:05d}.jpg").is_file() for fi in range(num_frames))
    )

    if need_decode_rgb:
        if media["kind"] == "video":
            mp4_rel = str(media["path"]).split("video_data/")[-1]
            mp4_path = unpacked_vd / mp4_rel
            decoded = _decode_mp4_frames_ffmpeg(mp4_path, source_frame_nums, (width, height))
            for fi, fn in enumerate(source_frame_nums):
                img = Image.fromarray(decoded[fn], mode="RGB")
                _save_jpeg_atomic(img, jpg_dir / f"{fi:05d}.jpg", quality=92)
        else:
            for fi, fn in enumerate(source_frame_nums):
                src_p = _resolve_unified_frame_path(unpacked_vd, media, fn)
                with Image.open(src_p) as im:
                    rgb = im.convert("RGB")
                    if rgb.size != (width, height):
                        rgb = rgb.resize((width, height), Image.BILINEAR)
                    _save_jpeg_atomic(rgb, jpg_dir / f"{fi:05d}.jpg", quality=92)

    frames_meta: List[Dict[str, Any]] = []
    obj_first_idx: Dict[int, int] = {}
    obj_frame_counts: Dict[int, int] = collections.defaultdict(int)
    has_void = False

    for fi, fm in enumerate(final_masks):
        png_path = png_dir / f"{fi:05d}.png"
        _save_mask_png_atomic(fm, png_path)
        uniq = np.unique(fm)
        if 255 in uniq:
            has_void = True
        present = [int(x) for x in uniq.tolist() if 0 < int(x) < 255]
        for oid in present:
            if oid not in obj_first_idx:
                obj_first_idx[oid] = fi
            obj_frame_counts[oid] += 1
        frames_meta.append(
            {
                "frame_id": f"{fi:05d}",
                "source_frame": int(source_frame_nums[fi]),
                "image_rel": f"{vos_rel_dir}/JPEGImages/{clip_id}/{fi:05d}.jpg",
                "mask_rel": f"{vos_rel_dir}/Annotations/{clip_id}/{fi:05d}.png",
                "present_objects": present,
            }
        )

    object_ids = sorted(obj_first_idx.keys())
    if not object_ids:
        return {"ok": False, "clip_id": clip_id, "reason": "empty_object_ids"}

    entry = {
        "uid": f"{dataset}/{clip_id}",
        "dataset": dataset,
        "video_id": clip_id,
        "split": split,
        "data_root": str(data_root),
        "source_subset": source_subset,
        "source_dataset": source_dataset,
        "source_video": source_video,
        "selection_tier": selection_tier,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "num_objects": len(object_ids),
        "object_ids": object_ids,
        "has_void_pixels": has_void,
        "object_first_frame_idx": {str(k): int(obj_first_idx[k]) for k in object_ids},
        "object_frame_counts": {str(k): int(obj_frame_counts[k]) for k in object_ids},
        "frames": frames_meta,
    }
    return {"ok": True, "entry": entry}


def _process_unified_video(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: convert one disjoint unified human-GT VOS video into edge_vos_v1 JPGs + uint8 PNGs."""
    clip_id: str = task["clip_id"]
    dataset: str = task["dataset"]
    source_subset: str = task["source_subset"]
    source_dataset: str = task["source_dataset"]
    source_video: str = task["source_video"]
    split: str = task["split"]
    rec: Dict[str, Any] = task["record"]
    unpacked_vd = Path(task["unpacked_vd"])
    data_root = Path(task["data_root"])
    vos_rel_dir: str = task["vos_rel_dir"]
    max_objects: int = int(task["max_objects"])
    max_side: int = int(task.get("max_side", 1280))
    min_track_pixels: int = int(task.get("min_track_pixels", 16))
    min_track_frames: int = int(task.get("min_track_frames", 2))
    skip_existing: bool = bool(task.get("skip_existing", False))

    media = rec["media"]
    orig_h = int(rec["height"])
    orig_w = int(rec["width"])
    scale = min(1.0, float(max_side) / float(max(orig_h, orig_w))) if max_side > 0 else 1.0
    target_h = max(1, int(round(orig_h * scale)))
    target_w = max(1, int(round(orig_w * scale)))

    # Collect tracks that have >= min_track_frames masked frames with available media
    avail_frame_cache: Dict[int, bool] = {}

    def _has_media(fn: int) -> bool:
        if fn in avail_frame_cache:
            return avail_frame_cache[fn]
        if media["kind"] == "video":
            mp4_rel = str(media["path"]).split("video_data/")[-1]
            ok = (unpacked_vd / mp4_rel).is_file()
        else:
            try:
                p = _resolve_unified_frame_path(unpacked_vd, media, fn)
                ok = p.is_file()
            except Exception:
                ok = False
        avail_frame_cache[fn] = ok
        return ok

    # Map frame_num -> list of (track_idx, rle_str)
    track_obs: List[Tuple[int, int, Dict[int, str]]] = []
    for t_idx, tr in enumerate(rec.get("tracks", [])):
        masks = tr.get("masks")
        if not masks:
            continue
        obs: Dict[int, str] = {}
        for fn, m_str in zip(tr.get("frames", []), masks):
            if m_str and _has_media(int(fn)):
                obs[int(fn)] = m_str
        if len(obs) >= min_track_frames:
            track_obs.append((len(obs), t_idx, obs))

    if not track_obs:
        return {"ok": False, "clip_id": clip_id, "reason": "no_multiframe_unified_tracks"}

    track_obs.sort(key=lambda item: (-item[0], item[1]))
    kept_tracks = track_obs[: min(max_objects, 254)]

    frame_nums = sorted({fn for _, _, obs in kept_tracks for fn in obs.keys()})
    if len(frame_nums) < 2:
        return {"ok": False, "clip_id": clip_id, "reason": f"too_few_avail_frames({len(frame_nums)})"}

    # Decode and composite masks at native resolution, then NEAREST resize if scaled
    raw_composited: List[np.ndarray] = []
    for fn in frame_nums:
        pairs: List[Tuple[int, np.ndarray]] = []
        for temp_oid, (_, _, obs) in enumerate(kept_tracks, start=1):
            m_str = obs.get(fn)
            if not m_str:
                continue
            m = decode_coco_rle(m_str, height=orig_h, width=orig_w)
            if int(m.sum()) >= min_track_pixels:
                pairs.append((temp_oid, m))
        canvas = composite_track_masks(orig_h, orig_w, pairs)
        if (target_h, target_w) != (orig_h, orig_w):
            canvas = np.array(
                Image.fromarray(canvas, mode="L").resize((target_w, target_h), Image.NEAREST),
                dtype=np.uint8,
                copy=True,
            )
        raw_composited.append(canvas)

    # Verify visibility post-resize & post-compositing
    visible_frames: Dict[int, List[int]] = collections.defaultdict(list)
    for fi, canvas in enumerate(raw_composited):
        vals, counts = np.unique(canvas, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            if 0 < v < 255 and c >= min_track_pixels:
                visible_frames[v].append(fi)

    surviving = [oid for oid in range(1, len(kept_tracks) + 1) if len(visible_frames.get(oid, [])) >= min_track_frames]
    if not surviving:
        return {"ok": False, "clip_id": clip_id, "reason": "no_surviving_unified_tracks"}

    lut = np.zeros(256, dtype=np.uint8)
    for new_oid, old_oid in enumerate(surviving, start=1):
        lut[old_oid] = new_oid
    final_masks = [lut[c] for c in raw_composited]
    for fm in final_masks:
        vals, counts = np.unique(fm, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            if 0 < v < 255 and c < min_track_pixels:
                fm[fm == v] = 0

    # Save RGB + PNG
    jpg_dir = data_root / vos_rel_dir / "JPEGImages" / clip_id
    png_dir = data_root / vos_rel_dir / "Annotations" / clip_id
    jpg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    num_frames = len(frame_nums)
    need_decode_rgb = not (
        skip_existing and all((jpg_dir / f"{fi:05d}.jpg").is_file() for fi in range(num_frames))
    )
    if need_decode_rgb:
        if media["kind"] == "video":
            mp4_rel = str(media["path"]).split("video_data/")[-1]
            decoded = _decode_mp4_frames_ffmpeg(unpacked_vd / mp4_rel, frame_nums, (target_w, target_h))
            for fi, fn in enumerate(frame_nums):
                _save_jpeg_atomic(Image.fromarray(decoded[fn], mode="RGB"), jpg_dir / f"{fi:05d}.jpg", quality=92)
        else:
            for fi, fn in enumerate(frame_nums):
                src_p = _resolve_unified_frame_path(unpacked_vd, media, fn)
                with Image.open(src_p) as im:
                    rgb = im.convert("RGB")
                    if rgb.size != (target_w, target_h):
                        rgb = rgb.resize((target_w, target_h), Image.BILINEAR)
                    _save_jpeg_atomic(rgb, jpg_dir / f"{fi:05d}.jpg", quality=92)

    frames_meta: List[Dict[str, Any]] = []
    obj_first_idx: Dict[int, int] = {}
    obj_frame_counts: Dict[int, int] = collections.defaultdict(int)
    for fi, fm in enumerate(final_masks):
        _save_mask_png_atomic(fm, png_dir / f"{fi:05d}.png")
        present = [int(x) for x in np.unique(fm).tolist() if 0 < int(x) < 255]
        for oid in present:
            if oid not in obj_first_idx:
                obj_first_idx[oid] = fi
            obj_frame_counts[oid] += 1
        frames_meta.append(
            {
                "frame_id": f"{fi:05d}",
                "source_frame": int(frame_nums[fi]),
                "image_rel": f"{vos_rel_dir}/JPEGImages/{clip_id}/{fi:05d}.jpg",
                "mask_rel": f"{vos_rel_dir}/Annotations/{clip_id}/{fi:05d}.png",
                "present_objects": present,
            }
        )

    object_ids = sorted(obj_first_idx.keys())
    if not object_ids:
        return {"ok": False, "clip_id": clip_id, "reason": "empty_unified_object_ids"}

    entry = {
        "uid": f"{dataset}/{clip_id}",
        "dataset": dataset,
        "video_id": clip_id,
        "split": split,
        "data_root": str(data_root),
        "source_subset": source_subset,
        "source_dataset": source_dataset,
        "source_video": source_video,
        "selection_tier": "human_gt_unified",
        "height": target_h,
        "width": target_w,
        "num_frames": num_frames,
        "num_objects": len(object_ids),
        "object_ids": object_ids,
        "has_void_pixels": False,
        "object_first_frame_idx": {str(k): int(obj_first_idx[k]) for k in object_ids},
        "object_frame_counts": {str(k): int(obj_frame_counts[k]) for k in object_ids},
        "frames": frames_meta,
    }
    return {"ok": True, "entry": entry}


def _dispatch_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    if task["kind"] == "final3":
        return _process_final3_clip(task)
    if task["kind"] == "unified":
        return _process_unified_video(task)
    raise ValueError(f"Unknown task kind: {task['kind']}")


def _select_stratified_val_sources(
    clips: Sequence[Dict[str, Any]],
    *,
    target_val_clips: int,
    seed: int,
) -> set[Tuple[str, str, str]]:
    """Deterministically select ~target_val_clips grouped by source_key from the 'test' half, stratified by domain."""
    # Group clips by canonical source_key = (source_dataset, source_split, source_video)
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in clips:
        groups[c["source_key"]].append(c)

    # Prefer groups whose clips fall in autolabel_video's canonical 'test' half (crc32(clip) % 2 == 1)
    by_domain: Dict[str, List[Tuple[str, str, str]]] = collections.defaultdict(list)
    for sk, members in groups.items():
        domain = f"{members[0]['source_subset']}:{members[0]['source_dataset']}"
        by_domain[domain].append(sk)

    # Sort each domain's source keys: 'test'-half groups first, then deterministic SHA256 hash
    for domain, sk_list in by_domain.items():
        sk_list.sort(
            key=lambda sk: (
                0 if all((zlib.crc32(m["raw_clip_name"].encode()) % 2) == 1 for m in groups[sk]) else 1,
                deterministic_hash(seed, "autolabel_val", "|".join(sk)),
            )
        )

    total_clips = len(clips)
    val_sources: set[Tuple[str, str, str]] = set()
    val_count = 0

    # Allocate proportional quota per domain (at least 1 per domain with >=4 clips)
    quotas: Dict[str, int] = {}
    for domain, sk_list in sorted(by_domain.items()):
        dom_clips = sum(len(groups[sk]) for sk in sk_list)
        q = int(round(target_val_clips * dom_clips / max(total_clips, 1)))
        if dom_clips >= 4 and q == 0:
            q = 1
        quotas[domain] = min(q, max(0, len(sk_list) - 1))

    for domain in sorted(by_domain.keys()):
        q = quotas[domain]
        taken = 0
        for sk in by_domain[domain]:
            if taken >= q:
                break
            val_sources.add(sk)
            taken += len(groups[sk])
            val_count += len(groups[sk])

    # Top up or trim deterministically to hit exact target_val_clips where possible
    if val_count < target_val_clips:
        remaining = [
            sk
            for domain in sorted(by_domain.keys())
            for sk in by_domain[domain]
            if sk not in val_sources and len(by_domain[domain]) > 1
        ]
        remaining.sort(
            key=lambda sk: (
                0 if all((zlib.crc32(m["raw_clip_name"].encode()) % 2) == 1 for m in groups[sk]) else 1,
                deterministic_hash(seed, "autolabel_val_topup", "|".join(sk)),
            )
        )
        for sk in remaining:
            if val_count >= target_val_clips:
                break
            if val_count + len(groups[sk]) <= target_val_clips:
                val_sources.add(sk)
                val_count += len(groups[sk])

    return val_sources


def unpack_needed_archives(repo_dir: Path, unpacked_root: Path) -> Path:
    """Unpack needed read-only LFS archives into unpacked_root (strictly outside git repo)."""
    assert_home_path(unpacked_root, "unpacked_root")
    arch_dir = repo_dir / "handoff" / "archives"
    vd = unpacked_root / "video_data"
    vd.mkdir(parents=True, exist_ok=True)

    # Check if already unpacked
    if (vd / "autolabel_runs" / "tracktool" / "runs" / "final3").is_dir() and (vd / "unified").is_dir() and (vd / "extracted").is_dir():
        return vd

    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise FileNotFoundError("Required binary 'zstd' not found in PATH")
    tar_bin = shutil.which("tar")
    if not tar_bin:
        raise FileNotFoundError("Required binary 'tar' not found in PATH")

    for zst_name in ("home_tracktool_runs.tar.zst", "home_autolabel_runs.tar.zst", "home_unified_subset.tar.zst"):
        src = arch_dir / zst_name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required LFS archive: {src}")
        with subprocess.Popen([zstd_bin, "-dc", str(src)], stdout=subprocess.PIPE) as p_zst:
            assert p_zst.stdout is not None
            p_tar = subprocess.run([tar_bin, "-x", "-C", str(unpacked_root)], stdin=p_zst.stdout, check=True)
            p_zst.stdout.close()
            if p_zst.wait() != 0:
                raise RuntimeError(f"zstd decompression failed for {src}")
            _ = p_tar

    for media_tar in sorted(arch_dir.glob("media_*.tar")):
        subprocess.run(["tar", "-xf", str(media_tar), "-C", str(vd)], check=True)

    return vd


def _ensure_edge_symlinks(data_root: Path, edge_data_root: Path) -> None:
    """Create read-only zero-copy symlinks for davis17/mose/ytvos19 under distill_vos_env/data."""
    for ds in ("davis17", "mose", "ytvos19"):
        src = edge_data_root / ds
        dst = data_root / ds
        if src.is_dir():
            if dst.is_symlink():
                if dst.resolve() != src.resolve():
                    dst.unlink()
                    dst.symlink_to(src)
            elif not dst.exists():
                dst.symlink_to(src)


def _load_edge_video_id_sets(edge_data_root: Path) -> Tuple[set[str], set[str], List[Dict[str, Any]]]:
    """Load edge_video val IDs, train IDs, and train video records for leakage checks & merging."""
    m_dir = edge_data_root / "manifests"
    ev_val_ids: set[str] = set()
    for mf in ("val_davis17.json", "val_mose_dev.json", "val_ytvos19_dev.json"):
        p = m_dir / mf
        if not p.is_file():
            raise FileNotFoundError(f"Missing edge_video validation manifest: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        for v in data["videos"]:
            ev_val_ids.add(str(v["video_id"]))

    train_p = m_dir / "train_clips.json"
    if not train_p.is_file():
        raise FileNotFoundError(f"Missing edge_video train manifest: {train_p}")
    ev_train_data = json.loads(train_p.read_text(encoding="utf-8"))
    ev_train_videos = list(ev_train_data["videos"])
    ev_train_ids = {str(v["video_id"]) for v in ev_train_videos}
    return ev_val_ids, ev_train_ids, ev_train_videos


def _audit_single_video_full(args: Tuple[Dict[str, Any], str, bool]) -> Dict[str, Any]:
    """Worker for --full-verify: decode every RGB JPEG and uint8 PNG mask and verify all invariants."""
    video, default_root_str, is_val = args
    root = Path(video.get("data_root") or default_root_str)
    uid = str(video["uid"])
    exp_h = int(video["height"])
    exp_w = int(video["width"])
    declared_oids = set(int(x) for x in video["object_ids"])
    first_map = {int(k): int(v) for k, v in video["object_first_frame_idx"].items()}

    if not declared_oids:
        return {"ok": False, "uid": uid, "reason": "no_declared_object_ids"}
    if any(oid <= 0 or oid >= 255 for oid in declared_oids):
        return {"ok": False, "uid": uid, "reason": f"invalid_object_id:{sorted(declared_oids)}"}

    frames = video["frames"]
    if len(frames) != int(video["num_frames"]) or len(frames) < 2:
        return {"ok": False, "uid": uid, "reason": f"bad_num_frames({len(frames)} vs {video['num_frames']})"}

    seen_first: Dict[int, int] = {}
    has_void_actual = False
    for fi, fr in enumerate(frames):
        img_p = root / fr["image_rel"]
        msk_p = root / fr["mask_rel"]
        if not img_p.is_file() or not msk_p.is_file():
            return {"ok": False, "uid": uid, "reason": f"missing_file_at_frame_{fi}"}
        with Image.open(img_p) as im:
            im.load()
            if im.size != (exp_w, exp_h):
                return {"ok": False, "uid": uid, "reason": f"rgb_size_mismatch_f{fi}:{im.size}!={(exp_w, exp_h)}"}
        with Image.open(msk_p) as mim:
            if mim.mode not in ("L", "P"):
                return {"ok": False, "uid": uid, "reason": f"bad_mask_mode_f{fi}:{mim.mode}"}
            arr = np.asarray(mim, dtype=np.uint8)
        if arr.shape != (exp_h, exp_w):
            return {"ok": False, "uid": uid, "reason": f"mask_shape_mismatch_f{fi}:{arr.shape}!={(exp_h, exp_w)}"}
        uniq = np.unique(arr).tolist()
        if 255 in uniq:
            has_void_actual = True
            if is_val:
                return {"ok": False, "uid": uid, "reason": f"void_255_in_val_f{fi}"}
        present = sorted(int(x) for x in uniq if 0 < int(x) < 255)
        if present != sorted(int(x) for x in fr["present_objects"]):
            return {"ok": False, "uid": uid, "reason": f"present_objects_mismatch_f{fi}"}
        for oid in present:
            if oid not in seen_first:
                seen_first[oid] = fi

    if set(seen_first.keys()) != declared_oids:
        return {"ok": False, "uid": uid, "reason": "declared_vs_seen_oids_mismatch"}
    if seen_first != first_map:
        return {"ok": False, "uid": uid, "reason": "first_frame_idx_mismatch"}
    if is_val and any(ft >= len(frames) - 1 for ft in seen_first.values()):
        return {"ok": False, "uid": uid, "reason": "val_object_starts_on_last_frame"}
    if bool(video.get("has_void_pixels", False)) != has_void_actual:
        return {"ok": False, "uid": uid, "reason": "has_void_pixels_flag_mismatch"}

    return {"ok": True, "uid": uid, "frames": len(frames), "objects": len(declared_oids)}


def verify_manifests(
    data_root: Path,
    edge_data_root: Path,
    *,
    full_verify: bool = False,
    workers: int = 16,
) -> Dict[str, Any]:
    """Audit all manifests for strict zero-leakage, schema invariants, and optional 100% pixel decode."""
    m_dir = data_root / "manifests"
    val_auto = json.loads((m_dir / "val_autolabel.json").read_text(encoding="utf-8"))
    tr_auto = json.loads((m_dir / "train_autolabel.json").read_text(encoding="utf-8"))
    tr_comb = json.loads((m_dir / "train_distill_clips.json").read_text(encoding="utf-8"))

    for name, payload in (
        ("val_autolabel.json", val_auto),
        ("train_autolabel.json", tr_auto),
        ("train_distill_clips.json", tr_comb),
    ):
        assert payload.get("schema_version") == SCHEMA_VERSION, f"{name}: wrong schema_version"
        assert len(payload["videos"]) == int(payload["num_videos"]), f"{name}: num_videos mismatch"

    # 1. Strict zero-leakage checks across ALL splits & source videos
    val_auto_uids = {v["uid"] for v in val_auto["videos"]}
    tr_auto_uids = {v["uid"] for v in tr_auto["videos"]}
    tr_comb_uids = {v["uid"] for v in tr_comb["videos"]}
    assert len(val_auto_uids) == len(val_auto["videos"]), "duplicate uids in val_autolabel"
    assert len(tr_auto_uids) == len(tr_auto["videos"]), "duplicate uids in train_autolabel"
    assert len(tr_comb_uids) == len(tr_comb["videos"]), "duplicate uids in train_distill_clips"
    assert not (val_auto_uids & tr_auto_uids), "UID overlap between train_autolabel and val_autolabel!"
    assert not (val_auto_uids & tr_comb_uids), "UID overlap between train_distill_clips and val_autolabel!"

    val_src = {(v.get("source_dataset"), v.get("source_video")) for v in val_auto["videos"] if v.get("source_video")}
    tr_src = {(v.get("source_dataset"), v.get("source_video")) for v in tr_auto["videos"] if v.get("source_video")}
    src_overlap = val_src & tr_src
    assert not src_overlap, f"Source-video overlap between train_autolabel and val_autolabel: {list(src_overlap)[:5]}"

    val_stems = {str(v.get("source_video", v["video_id"])).split("/")[-1] for v in val_auto["videos"]}
    tr_auto_stems = {str(v.get("source_video", v["video_id"])).split("/")[-1] for v in tr_auto["videos"]}
    assert not (val_stems & tr_auto_stems), f"Source stem overlap train/val autolabel: {list(val_stems & tr_auto_stems)[:5]}"

    # Zero overlap with DAVIS-17 / MOSE-dev / YTVOS-19-dev val sets
    ev_val_ids, ev_train_ids, _ = _load_edge_video_id_sets(edge_data_root)
    assert not (val_stems & ev_val_ids), f"val_autolabel overlaps edge_video val: {val_stems & ev_val_ids}"
    assert not (tr_auto_stems & ev_val_ids), f"train_autolabel overlaps edge_video val: {tr_auto_stems & ev_val_ids}"
    assert not (tr_auto_stems & ev_train_ids), f"train_autolabel overlaps edge_video train: {tr_auto_stems & ev_train_ids}"

    # Zero image/mask path overlap between train_distill_clips and val_autolabel
    val_imgs = {fr["image_rel"] for v in val_auto["videos"] for fr in v["frames"]}
    tr_imgs = {fr["image_rel"] for v in tr_comb["videos"] for fr in v["frames"]}
    assert not (val_imgs & tr_imgs), "image_rel overlap between train_distill_clips and val_autolabel!"

    # Check every frame file exists for autolabel manifests (fast stat check)
    for split_name, payload in (("val_autolabel", val_auto), ("train_autolabel", tr_auto)):
        for v in payload["videos"]:
            vroot = Path(v.get("data_root") or payload["data_root"])
            for fr in v["frames"]:
                if not (vroot / fr["image_rel"]).is_file():
                    raise FileNotFoundError(f"[{split_name}] missing image: {vroot / fr['image_rel']}")
                if not (vroot / fr["mask_rel"]).is_file():
                    raise FileNotFoundError(f"[{split_name}] missing mask: {vroot / fr['mask_rel']}")

    full_stats: Dict[str, Any] = {}
    if full_verify:
        ctx = mp.get_context("spawn")
        for split_name, payload, is_val in (
            ("val_autolabel", val_auto, True),
            ("train_autolabel", tr_auto, False),
        ):
            jobs = [(v, str(payload["data_root"]), is_val) for v in payload["videos"]]
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                results = list(ex.map(_audit_single_video_full, jobs, chunksize=4))
            bad = [r for r in results if not r["ok"]]
            if bad:
                raise RuntimeError(f"[{split_name}] full-verify failed on {len(bad)} videos: {bad[:5]}")
            full_stats[split_name] = {
                "videos_verified": len(results),
                "frames_verified": sum(r["frames"] for r in results),
                "objects_verified": sum(r["objects"] for r in results),
            }

    return {
        "val_autolabel_videos": len(val_auto["videos"]),
        "train_autolabel_videos": len(tr_auto["videos"]),
        "train_distill_clips_videos": len(tr_comb["videos"]),
        "zero_leakage_passed": True,
        "full_verify": full_stats,
    }


def build_manifests(
    *,
    repo_dir: Path,
    data_root: Path,
    edge_data_root: Path,
    unpacked_dir: Optional[Path] = None,
    split_seed: int = DEFAULT_SPLIT_SEED,
    target_val_clips: int = 100,
    max_objects_val: int = 16,
    max_objects_train: int = 32,
    include_unified_gt: bool = True,
    workers: int = 24,
    pilot_limit: int = 0,
    skip_existing_rgb: bool = False,
    verify_sha256: bool = False,
    cleanup_temp_unpack: bool = False,
) -> Dict[str, Any]:
    """Convert autolabel_video repo (read-only) into materialized edge_vos_v1 dataset + atomic manifests."""
    assert_home_path(data_root, "data_root")
    t0 = time.perf_counter()

    repo_info = verify_repo_readonly_and_lfs(repo_dir, verify_sha256=verify_sha256)
    ev_val_ids, ev_train_ids, ev_train_videos = _load_edge_video_id_sets(edge_data_root)

    created_temp_unpack = False
    if unpacked_dir is not None and (unpacked_dir / "video_data").is_dir():
        unpacked_vd = unpacked_dir / "video_data"
    elif unpacked_dir is not None and (unpacked_dir / "extracted").is_dir():
        unpacked_vd = unpacked_dir
    else:
        staging_unpack = DEFAULT_TMP_ROOT / f"autolabel_unpack_{os.getpid()}"
        unpacked_vd = unpack_needed_archives(repo_dir, staging_unpack)
        created_temp_unpack = True

    try:
        # 1. Load unified records map: (dataset, split, video) -> record
        unified_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        unified_by_file: Dict[str, List[Dict[str, Any]]] = {}
        for ds_dir in sorted((unpacked_vd / "unified").iterdir()):
            if not ds_dir.is_dir():
                continue
            for jl in sorted(ds_dir.glob("*.jsonl")):
                rel_key = f"{ds_dir.name}/{jl.name}"
                recs: List[Dict[str, Any]] = []
                with jl.open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        rec = json.loads(ln)
                        unified_map[(rec["dataset"], rec["split"], rec["video"])] = rec
                        recs.append(rec)
                unified_by_file[rel_key] = recs

        # 2. Discover all tracktool/runs/final3 clips (clips4x + pilot)
        c4_manifest = json.loads((unpacked_vd / "autolabel_runs/clips4x/manifest.json").read_text(encoding="utf-8"))
        with tarfile.open(repo_dir / "handoff/archives/home_pilot.tar", "r") as tf:
            pm_member = next(m for m in tf.getmembers() if m.name.endswith("vlm20/manifest.json"))
            pilot_manifest = json.load(tf.extractfile(pm_member))

        final3_specs: List[Dict[str, Any]] = []
        final3_source_keys: set[Tuple[str, str]] = set()
        final3_source_stems: set[str] = set()

        for subset_name, manifest_list in (("clips4x", c4_manifest), ("pilot", pilot_manifest)):
            for entry in manifest_list:
                raw_clip = str(entry["clip"])
                jl_path = unpacked_vd / "autolabel_runs/tracktool/runs/final3" / subset_name / f"{raw_clip}.jsonl"
                if not jl_path.is_file():
                    continue
                src_ds = str(entry["dataset"])
                src_sp = str(entry["split"])
                src_vid = str(entry["video"])
                stem = src_vid.split("/")[-1]
                if stem in ev_val_ids or stem in ev_train_ids:
                    continue
                urec = unified_map.get((src_ds, src_sp, src_vid))
                if urec is None:
                    continue
                clip_id = f"al_{subset_name}_{raw_clip}"
                final3_specs.append(
                    {
                        "kind": "final3",
                        "clip_id": clip_id,
                        "raw_clip_name": raw_clip,
                        "dataset": "autolabel_video",
                        "source_subset": f"final3_{subset_name}",
                        "source_dataset": src_ds,
                        "source_split": src_sp,
                        "source_video": src_vid,
                        "source_key": (src_ds, src_sp, src_vid),
                        "jsonl_path": str(jl_path),
                        "media": urec["media"],
                    }
                )
                final3_source_keys.add((src_ds, src_vid))
                final3_source_stems.add(stem)

        # Deterministic source-video-grouped split for final3
        val_sources = _select_stratified_val_sources(
            final3_specs,
            target_val_clips=target_val_clips,
            seed=split_seed,
        )

        tasks: List[Dict[str, Any]] = []
        vos_rel_dir = "autolabel_vos"
        for spec in final3_specs:
            split = "val" if spec["source_key"] in val_sources else "train"
            tasks.append(
                {
                    "kind": "final3",
                    "clip_id": spec["clip_id"],
                    "dataset": spec["dataset"],
                    "source_subset": spec["source_subset"],
                    "source_dataset": spec["source_dataset"],
                    "source_video": spec["source_video"],
                    "split": split,
                    "jsonl_path": spec["jsonl_path"],
                    "unpacked_vd": str(unpacked_vd),
                    "media": spec["media"],
                    "data_root": str(data_root),
                    "vos_rel_dir": vos_rel_dir,
                    "max_objects": max_objects_val if split == "val" else max_objects_train,
                    "allow_void_carried": (split == "train"),
                    "skip_existing": skip_existing_rgb,
                }
            )

        # 3. Optional disjoint human-GT VOS subsets in unified/ (train-only, 0 overlap everywhere!)
        if include_unified_gt:
            unified_train_files = (
                ("sav/val.jsonl", "unified_sav_val"),
                ("sav/test.jsonl", "unified_sav_test"),
                ("lvos_v2/val.jsonl", "unified_lvos_v2"),
                ("mosev2/train.jsonl", "unified_mosev2"),
                ("burst/val.jsonl", "unified_burst"),
            )
            for rel_file, subset_tag in unified_train_files:
                for rec in unified_by_file.get(rel_file, []):
                    src_ds = str(rec["dataset"])
                    src_vid = str(rec["video"])
                    stem = src_vid.split("/")[-1]
                    if (
                        src_ds == "davis2017"
                        or stem in ev_val_ids
                        or stem in ev_train_ids
                        or (src_ds, src_vid) in final3_source_keys
                        or stem in final3_source_stems
                    ):
                        continue
                    safe_vid = src_vid.replace("/", "_")
                    clip_id = f"alu_{subset_tag}_{safe_vid}"
                    tasks.append(
                        {
                            "kind": "unified",
                            "clip_id": clip_id,
                            "dataset": "autolabel_unified",
                            "source_subset": subset_tag,
                            "source_dataset": src_ds,
                            "source_video": src_vid,
                            "split": "train",
                            "record": rec,
                            "unpacked_vd": str(unpacked_vd),
                            "data_root": str(data_root),
                            "vos_rel_dir": vos_rel_dir,
                            "max_objects": max_objects_train,
                            "max_side": 1280,
                            "skip_existing": skip_existing_rgb,
                        }
                    )

        if pilot_limit > 0:
            val_tasks = [t for t in tasks if t["split"] == "val"][: max(2, pilot_limit // 4)]
            tr_f3 = [t for t in tasks if t["split"] == "train" and t["kind"] == "final3"][: max(2, pilot_limit // 2)]
            tr_uni = [t for t in tasks if t["kind"] == "unified"][: max(2, pilot_limit - len(val_tasks) - len(tr_f3))]
            tasks = val_tasks + tr_f3 + tr_uni

        print(
            f"[build_autolabel_manifests] Converting {len(tasks)} clips "
            f"(val={sum(1 for t in tasks if t['split']=='val')}, "
            f"train_final3={sum(1 for t in tasks if t['split']=='train' and t['kind']=='final3')}, "
            f"train_unified={sum(1 for t in tasks if t['kind']=='unified')}) with {workers} spawn workers..."
        )

        ctx = mp.get_context("spawn")
        ok_entries: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for idx, res in enumerate(ex.map(_dispatch_worker, tasks, chunksize=2), start=1):
                if res["ok"]:
                    ok_entries.append(res["entry"])
                else:
                    skipped.append(res)
                if idx % 100 == 0 or idx == len(tasks):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  progress: {idx}/{len(tasks)} ({len(ok_entries)} ok, {len(skipped)} skipped) "
                        f"in {elapsed:.1f}s ({idx / max(elapsed, 1e-3):.1f} clips/s)",
                        flush=True,
                    )

        val_entries = sorted([e for e in ok_entries if e["split"] == "val"], key=lambda e: e["uid"])
        train_auto_entries = sorted([e for e in ok_entries if e["split"] == "train"], key=lambda e: e["uid"])

        if not val_entries or not train_auto_entries:
            raise RuntimeError(f"Empty split produced: val={len(val_entries)}, train={len(train_auto_entries)}")

        # Attach explicit data_root to edge_video train entries for clean multi-root merging
        ev_train_tagged: List[Dict[str, Any]] = []
        for v in ev_train_videos:
            vc = dict(v)
            vc["data_root"] = str(edge_data_root)
            ev_train_tagged.append(vc)

        combined_train_entries = sorted(ev_train_tagged + train_auto_entries, key=lambda e: e["uid"])

        def _make_manifest(
            split: str,
            subset: str,
            videos: List[Dict[str, Any]],
            *,
            dataset_roots: Optional[Dict[str, str]] = None,
            recommended_weights: Optional[Dict[str, int]] = None,
        ) -> Dict[str, Any]:
            payload: Dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "split": split,
                "subset": subset,
                "data_root": str(data_root),
                "split_seed": int(split_seed),
                "autolabel_git_head": repo_info["git_head"],
                "num_videos": len(videos),
                "total_frames": sum(int(v["num_frames"]) for v in videos),
                "total_objects": sum(int(v["num_objects"]) for v in videos),
            }
            if dataset_roots:
                payload["dataset_roots"] = dataset_roots
            if recommended_weights:
                payload["recommended_dataset_weights"] = recommended_weights
            payload["videos"] = videos
            return payload

        dataset_roots_all = {
            "davis17": str(edge_data_root),
            "mose": str(edge_data_root),
            "ytvos19": str(edge_data_root),
            "autolabel_video": str(data_root),
            "autolabel_unified": str(data_root),
        }

        _ensure_edge_symlinks(data_root, edge_data_root)

        m_dir = data_root / "manifests"
        sha_map: Dict[str, str] = {}
        val_payload = _make_manifest(
            "val",
            "autolabel_video",
            val_entries,
            dataset_roots={"autolabel_video": str(data_root)},
        )
        tr_auto_payload = _make_manifest(
            "train",
            "autolabel",
            train_auto_entries,
            dataset_roots={"autolabel_video": str(data_root), "autolabel_unified": str(data_root)},
            recommended_weights={"autolabel_video": 3, "autolabel_unified": 2},
        )
        tr_comb_payload = _make_manifest(
            "train",
            "distill_all",
            combined_train_entries,
            dataset_roots=dataset_roots_all,
            recommended_weights=dict(DEFAULT_DISTILL_DATASET_WEIGHTS),
        )

        sha_map["val_autolabel.json"] = atomic_write_json(m_dir / "val_autolabel.json", val_payload)
        sha_map["train_autolabel.json"] = atomic_write_json(m_dir / "train_autolabel.json", tr_auto_payload)
        sha_map["train_distill_clips.json"] = atomic_write_json(m_dir / "train_distill_clips.json", tr_comb_payload)

        # Compute summary stats by dataset & source_subset
        def _breakdown(videos: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            by_ds: Dict[str, Dict[str, int]] = {}
            by_sub: Dict[str, Dict[str, int]] = {}
            for v in videos:
                for bucket, key in ((by_ds, str(v["dataset"])), (by_sub, str(v.get("source_subset", v["dataset"])))):
                    b = bucket.setdefault(key, {"videos": 0, "frames": 0, "objects": 0, "void_videos": 0})
                    b["videos"] += 1
                    b["frames"] += int(v["num_frames"])
                    b["objects"] += int(v["num_objects"])
                    if v.get("has_void_pixels"):
                        b["void_videos"] += 1
            return {"by_dataset": by_ds, "by_source_subset": by_sub}

        stats = {
            "schema_version": SCHEMA_VERSION,
            "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "split_seed": split_seed,
            "pilot_limit": pilot_limit,
            "repo": repo_info,
            "skipped_count": len(skipped),
            "skipped_reasons": dict(collections.Counter(s.get("reason", "unknown") for s in skipped)),
            "manifests": {
                "val_autolabel.json": {
                    "videos": val_payload["num_videos"],
                    "frames": val_payload["total_frames"],
                    "objects": val_payload["total_objects"],
                    "sha256": sha_map["val_autolabel.json"],
                    **_breakdown(val_entries),
                },
                "train_autolabel.json": {
                    "videos": tr_auto_payload["num_videos"],
                    "frames": tr_auto_payload["total_frames"],
                    "objects": tr_auto_payload["total_objects"],
                    "sha256": sha_map["train_autolabel.json"],
                    **_breakdown(train_auto_entries),
                },
                "train_distill_clips.json": {
                    "videos": tr_comb_payload["num_videos"],
                    "frames": tr_comb_payload["total_frames"],
                    "objects": tr_comb_payload["total_objects"],
                    "sha256": sha_map["train_distill_clips.json"],
                    "recommended_dataset_weights": dict(DEFAULT_DISTILL_DATASET_WEIGHTS),
                    **_breakdown(combined_train_entries),
                },
            },
        }
        atomic_write_json(m_dir / "manifest_stats.json", stats)
        return stats
    finally:
        if created_temp_unpack and cleanup_temp_unpack:
            shutil.rmtree(unpacked_vd.parent, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify edge_vos_v1 manifests for autolabel_video")
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--edge-data-root", type=Path, default=DEFAULT_EDGE_DATA_ROOT)
    parser.add_argument("--unpacked-dir", type=Path, default=None)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--target-val-clips", type=int, default=100)
    parser.add_argument("--max-objects-val", type=int, default=16)
    parser.add_argument("--max-objects-train", type=int, default=32)
    parser.add_argument("--no-unified-gt", action="store_true")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--pilot", type=int, default=0, help="Convert only N pilot clips for smoke benchmarking")
    parser.add_argument("--skip-existing-rgb", action="store_true")
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--cleanup-temp-unpack", action="store_true")
    parser.add_argument("--build", action="store_true", help="Convert media/masks and build manifests")
    parser.add_argument("--verify", action="store_true", help="Run zero-leakage & manifest integrity checks")
    parser.add_argument("--full-verify", action="store_true", help="Decode 100% of JPGs and PNGs for audit")
    args = parser.parse_args()

    if not (args.build or args.verify or args.full_verify):
        args.build = True
        args.verify = True

    if args.build:
        stats = build_manifests(
            repo_dir=args.repo_dir,
            data_root=args.data_root,
            edge_data_root=args.edge_data_root,
            unpacked_dir=args.unpacked_dir,
            split_seed=args.split_seed,
            target_val_clips=args.target_val_clips,
            max_objects_val=args.max_objects_val,
            max_objects_train=args.max_objects_train,
            include_unified_gt=not args.no_unified_gt,
            workers=args.workers,
            pilot_limit=args.pilot,
            skip_existing_rgb=args.skip_existing_rgb,
            verify_sha256=args.verify_sha256,
            cleanup_temp_unpack=args.cleanup_temp_unpack,
        )
        print(json.dumps(stats, indent=2))

    if args.verify or args.full_verify:
        v_res = verify_manifests(
            data_root=args.data_root,
            edge_data_root=args.edge_data_root,
            full_verify=args.full_verify,
            workers=args.workers,
        )
        print("VERIFY_OK:", json.dumps(v_res, indent=2))


if __name__ == "__main__":
    main()
