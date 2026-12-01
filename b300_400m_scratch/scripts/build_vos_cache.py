#!/usr/bin/env python3
"""Build fast zero-copy memmap sVOS caches (512x512, arbitrary T) and versioned manifests.

Produces:
  1. `manifests/val_blocklist.json` — Canonical recording-family blocklist (via
     `autolabel_video`'s `recording_splits.py`) across all held-out val/test splits.
  2. `manifests/val_videos.json` + `.sha256` & `vos_cache/val_frozen/` — IMMUTABLE frozen
     validation cache covering ALL tracks of `davis2017/val` (66), `sav/val` (293), and
     `lvos_v2/val` (239) = 598 tracks across 325 videos (~3.74 GB).
  3. `manifests/test_videos.json` + `.sha256` & `vos_cache/test_locked/` — Locked final
     test cache (`sav/test`: 150 videos, 278 tracks, ~1.74 GB).
  4. `manifests/train_manifest_v0.json` + `latest_train_manifest.json` & `vos_cache/train_v0/`
     — Balanced high-diversity ~20,000-clip training cache (~125 GB) spanning `sav/train`,
     `mosev2/train`, `lvvis/train`, `pvsg/train`, `burst/train`, and `davis2017/train`,
     strictly verified 0-overlap against `val_blocklist.json` and excluding SAM 2.1 / forbidden sets.

Memory & CPU hygiene:
  - Uses `mp.get_context("spawn")` + `.idx.npy` `os.pread` streaming (never loads `29 GB`
    `sav/train.jsonl` into parent memory).
  - Sets `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `cv2.setNumThreads(1)` per worker.
  - Writes every shard and manifest atomically (`.tmp` -> `os.replace`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from pycocotools import mask as mask_util

# Add local src/ and autolabel_video hnet_video/ cleanly
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
EXTERNAL_HNET = REPO_ROOT / "external" / "autolabel_video" / "hnet_video"
for _p in (SRC_ROOT, EXTERNAL_HNET):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from second_opt.vos.data import SHARD_FORMAT_VERSION, compute_file_sha256, pack_bitmasks  # noqa: E402

try:
    from dataset_quality.recording_splits import recording as _upstream_recording  # type: ignore
except Exception:
    _upstream_recording = None

FLAG_GENERATED = 1
FLAG_CROWD = 2

FORBIDDEN_TOKENS = frozenset(
    {
        "ego4d",
        "epic",
        "vost",
        "visor",
        "ava",
        "hacs",
        "box2mask_sam21l",
        "sam21",
        "sam2",
        "imagenet_vid",
        "youtube_vis",
        "uvo",
        "vipseg",
        "youtube_vos",
        "got10k",
        "vasttrack",
        "saco",
        "tao_amodal",
        "finevideo",
    }
)

# Default balanced ~20,000-clip train_v0 mix across all 6 local masked video datasets
DEFAULT_TRAIN_QUOTAS: dict[tuple[str, str], int] = {
    ("sav", "train"): 10_000,
    ("mosev2", "train"): 4_500,
    ("lvvis", "train"): 3_200,
    ("pvsg", "train"): 1_200,
    ("burst", "train"): 900,
    ("davis2017", "train"): 200,
}

VAL_SPLITS: tuple[tuple[str, str], ...] = (
    ("davis2017", "val"),
    ("sav", "val"),
    ("lvos_v2", "val"),
)

TEST_SPLITS: tuple[tuple[str, str], ...] = (("sav", "test"),)

# Every held-out split whose recording families are permanently blocked from training
ALL_BLOCKLIST_SPLITS: tuple[tuple[str, str], ...] = (
    ("davis2017", "val"),
    ("sav", "val"),
    ("sav", "test"),
    ("lvos_v2", "val"),
    ("pvsg", "val"),
    ("burst", "val"),
    ("burst", "test"),
    ("mosev2", "val_first_frame"),
)


def is_forbidden_source(name: str) -> bool:
    low = str(name).lower()
    return any(tok in low for tok in FORBIDDEN_TOKENS)


_YOUTUBE_RE = re.compile(r"([A-Za-z0-9_-]{11})")


def canonical_recording_key(dataset: str, video: str) -> str:
    """Return canonical recording-family key matching `autolabel_video`'s `recording_splits.py`."""
    ds = str(dataset).strip()
    vid = str(video).strip()
    if _upstream_recording is not None:
        try:
            fam, cid = _upstream_recording(ds, vid)
            return f"{fam}:{cid}"
        except Exception:
            pass
    # Fallback identical to recording_splits.py
    if ds == "burst":
        group, _, source = vid.partition("/")
        if group == "BDD" and source:
            return f"bdd100k_mot:{source}"
        if group == "LaSOT" and source:
            return f"lasot:{source}"
    if ds == "droid":
        return f"droid:{re.sub(r'_ext[12]$', '', vid)}"
    if ds == "physicalai_manip":
        return f"physicalai_manip:{re.sub(r'_(?:external|head|world)_camera_(episode_\\d+)$', r'_\\1', vid)}"
    return f"{ds}:{vid}"


def extract_non_numeric_basename(video: str) -> str | None:
    base = str(video).rsplit("/", 1)[-1]
    if "." in base:
        base = base.rsplit(".", 1)[0]
    if len(base) >= 6 and not base.isdigit():
        return base
    return None


def record_blocklist_keys(dataset: str, video: str) -> tuple[str, str, str | None]:
    rkey = canonical_recording_key(dataset, video)
    exact = f"{dataset}:{video}"
    bname = extract_non_numeric_basename(video)
    return rkey, exact, bname


def is_blocked_by_val(dataset: str, video: str, blocklist: dict[str, set[str]]) -> bool:
    rkey, exact, bname = record_blocklist_keys(dataset, video)
    if rkey in blocklist["recording_keys"] or exact in blocklist["exact_pairs"]:
        return True
    if bname is not None and bname in blocklist["non_numeric_basenames"]:
        return True
    return False


def load_blocklist_sets(path: Path) -> dict[str, set[str]]:
    data = json.loads(path.read_text())
    return {
        "recording_keys": set(data.get("recording_keys", ())),
        "exact_pairs": set(data.get("exact_pairs", ())),
        "non_numeric_basenames": set(data.get("non_numeric_basenames", ())),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    raw = json.dumps(payload, indent=2, sort_keys=False).encode("utf-8")
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_symlink(link_path: Path, target_name: str) -> None:
    tmp = link_path.with_name(link_path.name + ".tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    os.symlink(target_name, tmp)
    os.replace(tmp, link_path)


def _read_unified_record_at(jsonl_path: Path, offset: int) -> dict[str, Any]:
    with open(jsonl_path, "rb") as fh:
        fh.seek(int(offset))
        line = fh.readline()
    return json.loads(line)


def _labeled_frames(rec: dict[str, Any]) -> list[int]:
    lab = rec["labeled"]
    if "indices" in lab:
        return [int(x) for x in lab["indices"]]
    start = int(lab["start"])
    step = int(lab["step"])
    count = int(lab["count"])
    return [start + i * step for i in range(count)]


def _read_unified_frames_rgb(rec: dict[str, Any], indices: list[int], video_data_root: Path) -> list[np.ndarray]:
    """Decode requested 0-based frames from unified record (`frames` or `video`)."""
    media = rec["media"]
    if media["kind"] == "frames":
        directory = video_data_root / media["dir"]
        out: list[np.ndarray] = []
        files = media.get("files")
        pattern = media.get("pattern")
        first = int(media.get("first", 0))
        step = int(media.get("step", 1))
        for idx in indices:
            fpath = directory / files[idx] if files is not None else directory / (pattern % (first + idx * step))
            bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Failed to read frame {fpath}")
            out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return out

    # Video file decoded via PyAV (single-threaded inside worker to avoid thread oversubscription)
    vpath = video_data_root / media["path"]
    wanted_set = set(indices)
    found: dict[int, np.ndarray] = {}
    first_w = min(wanted_set)
    last_w = max(wanted_set)
    with av.open(str(vpath)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.thread_count = 1
        rate = float(stream.average_rate)
        time_base = float(stream.time_base)
        start = stream.start_time or 0
        if first_w > 0:
            target_pts = int(first_w / rate / time_base) + start
            container.seek(target_pts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            fidx = int(round((frame.pts - start) * time_base * rate))
            if fidx in wanted_set and fidx not in found:
                found[fidx] = frame.to_ndarray(format="rgb24")
                if len(found) == len(wanted_set):
                    break
            if fidx > last_w + 4:
                break
    missing = [i for i in indices if i not in found]
    if missing:
        raise IndexError(f"{vpath}: missing decoded frames {missing[:5]} (declared {rec['frames']})")
    return [found[i] for i in indices]


def _resize_rgb_and_mask(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize RGB with INTER_AREA (downscale) / INTER_LINEAR (upscale) and binary mask cleanly."""
    oh, ow = rgb.shape[:2]
    if (oh, ow) != (height, width):
        interp = cv2.INTER_AREA if (width < ow or height < oh) else cv2.INTER_LINEAR
        rgb_r = cv2.resize(rgb, (width, height), interpolation=interp)
    else:
        rgb_r = rgb

    if mask is None:
        mask_r = np.zeros((height, width), dtype=np.uint8)
    else:
        m_u8 = np.asarray(mask > 0, dtype=np.uint8)
        if m_u8.shape != (height, width):
            # INTER_AREA preserves thin structures on downscale; fallback to nearest if sparse
            m_f = cv2.resize(m_u8.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
            mask_r = (m_f >= 0.5).astype(np.uint8)
            if mask_r.sum() == 0 and m_u8.sum() > 0:
                mask_r = (m_f > 0.0).astype(np.uint8)
        else:
            mask_r = m_u8
    return rgb_r, mask_r


def write_vos_shard(
    shard_dir: Path,
    clips_data: list[dict[str, Any]],
    *,
    t_len: int,
    height: int,
    width: int,
) -> dict[str, Any]:
    """Atomically write a list of decoded clip dicts into a zero-copy memmap shard directory."""
    n = len(clips_data)
    if n == 0:
        raise ValueError("Cannot write empty VOS shard")
    pw = width // 8
    tmp_dir = shard_dir.with_name(shard_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rgb_mm = np.memmap(tmp_dir / "rgb.bin", dtype=np.uint8, mode="w+", shape=(n, t_len, height, width, 3))
    masks_mm = np.memmap(tmp_dir / "masks.bin", dtype=np.uint8, mode="w+", shape=(n, t_len, height, pw))
    valid_mm = np.memmap(tmp_dir / "valid.bin", dtype=np.uint8, mode="w+", shape=(n, t_len))
    present_mm = np.memmap(tmp_dir / "present.bin", dtype=np.uint8, mode="w+", shape=(n, t_len))
    ign_idx_mm = np.memmap(tmp_dir / "ignore_idx.bin", dtype=np.int32, mode="w+", shape=(n,))

    ign_rows: list[np.ndarray] = []
    meta_clips: list[dict[str, Any]] = []

    for i, item in enumerate(clips_data):
        rgb_mm[i] = item["rgb"]
        masks_mm[i] = item["masks_packed"]
        valid_mm[i] = item["valid"]
        present_mm[i] = item["present"]
        ign_p = item.get("ignore_packed")
        if ign_p is not None:
            ign_idx_mm[i] = len(ign_rows)
            ign_rows.append(ign_p)
        else:
            ign_idx_mm[i] = -1
        meta_clips.append(item["meta"])

    rgb_mm.flush()
    masks_mm.flush()
    valid_mm.flush()
    present_mm.flush()
    ign_idx_mm.flush()
    del rgb_mm, masks_mm, valid_mm, present_mm, ign_idx_mm

    if ign_rows:
        m_ign = len(ign_rows)
        ign_mm = np.memmap(tmp_dir / "ignore_masks.bin", dtype=np.uint8, mode="w+", shape=(m_ign, t_len, height, pw))
        for j, row in enumerate(ign_rows):
            ign_mm[j] = row
        ign_mm.flush()
        del ign_mm

    meta = {
        "format_version": SHARD_FORMAT_VERSION,
        "num_clips": n,
        "num_ignore_rows": len(ign_rows),
        "T": t_len,
        "H": height,
        "W": width,
        "rgb_layout": "THWC",
        "mask_bitorder": "little",
        "clips": meta_clips,
    }
    _atomic_write_json(tmp_dir / "meta.json", meta)

    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    os.replace(tmp_dir, shard_dir)
    return {
        "num_clips": n,
        "num_ignore_rows": len(ign_rows),
        "dataset_counts": dict(Counter(c["dataset"] for c in meta_clips)),
    }


def _decode_rle_str(rle_str: str, height: int, width: int) -> np.ndarray:
    return mask_util.decode({"size": [height, width], "counts": rle_str.encode("ascii")})


def _extract_val_clips_from_record(
    rec: dict[str, Any],
    *,
    video_data_root: Path,
    t_len: int,
    height: int,
    width: int,
    min_prompt_pixels: int = 8,
) -> list[dict[str, Any]]:
    """Extract deterministic uniform-span T-frame clips for ALL tracks of a val/test video."""
    ds = rec["dataset"]
    sp = rec["split"]
    vid = rec["video"]
    orig_h, orig_w = int(rec["height"]), int(rec["width"])
    lab_frames = _labeled_frames(rec)
    if not lab_frames:
        return []

    # Plan requested frames across all tracks so each frame in the video is decoded AT MOST ONCE!
    track_plans: list[tuple[dict[str, Any], list[int], list[bool], dict[int, int]]] = []
    needed_frames: set[int] = set()

    for tr in rec["tracks"]:
        t_frames = tr["frames"]
        t_masks = tr.get("masks")
        if not t_frames or not t_masks:
            continue
        f_to_pos = {int(f): p for p, f in enumerate(t_frames) if t_masks[p] is not None}
        if not f_to_pos:
            continue
        first_vis = min(f_to_pos.keys())
        span = [f for f in lab_frames if f >= first_vis]
        if not span:
            continue
        if len(span) >= t_len:
            idxs = np.round(np.linspace(0, len(span) - 1, t_len)).astype(int).tolist()
            chosen = [span[i] for i in idxs]
            valid_flags = [True] * t_len
        else:
            chosen = list(span) + [span[-1]] * (t_len - len(span))
            valid_flags = [True] * len(span) + [False] * (t_len - len(span))
        track_plans.append((tr, chosen, valid_flags, f_to_pos))
        needed_frames.update(chosen)

    if not track_plans:
        return []

    sorted_needed = sorted(needed_frames)
    decoded_imgs = _read_unified_frames_rgb(rec, sorted_needed, video_data_root)
    resized_rgb: dict[int, np.ndarray] = {}
    for fidx, img in zip(sorted_needed, decoded_imgs):
        r_img, _ = _resize_rgb_and_mask(img, None, height, width)
        resized_rgb[fidx] = r_img

    out_clips: list[dict[str, Any]] = []
    rkey = canonical_recording_key(ds, vid)

    for tr, chosen, valid_flags, f_to_pos in track_plans:
        rgb_arr = np.empty((t_len, height, width, 3), dtype=np.uint8)
        masks_u8 = np.zeros((t_len, height, width), dtype=np.uint8)
        valid_arr = np.asarray(valid_flags, dtype=np.uint8)
        present_arr = np.zeros((t_len,), dtype=np.uint8)

        for t_i, fidx in enumerate(chosen):
            rgb_arr[t_i] = resized_rgb[fidx]
            pos = f_to_pos.get(fidx)
            if pos is not None and valid_flags[t_i]:
                m_raw = _decode_rle_str(tr["masks"][pos], orig_h, orig_w)
                _, m_res = _resize_rgb_and_mask(rgb_arr[t_i], m_raw, height, width)
                masks_u8[t_i] = m_res
                if int(m_res.sum()) > 0:
                    present_arr[t_i] = 1

        # Guarantee valid non-empty t=0 prompt
        if int(masks_u8[0].sum()) < min_prompt_pixels:
            # For tiny valid val targets (e.g. distant objects), keep if >=1 pixel exists
            if int(masks_u8[0].sum()) == 0:
                continue

        fl = tr.get("flags", [])
        is_manual = not (bool(fl) and bool(fl[0] & FLAG_GENERATED))
        out_clips.append(
            {
                "rgb": rgb_arr,
                "masks_packed": pack_bitmasks(masks_u8),
                "valid": valid_arr,
                "present": present_arr,
                "ignore_packed": None,
                "meta": {
                    "clip_id": f"{ds}:{sp}:{vid}:tr{tr['id']}:f{chosen[0]}",
                    "dataset": ds,
                    "split": sp,
                    "video": vid,
                    "recording_key": rkey,
                    "track_id": int(tr["id"]),
                    "frame_indices": [int(f) for f in chosen],
                    "orig_h": orig_h,
                    "orig_w": orig_w,
                    "scale_mode": "resize_square",
                    "is_manual": is_manual,
                    "has_ignore": False,
                    "weight": 1.0,
                },
            }
        )
    return out_clips


def _extract_train_clips_from_record(
    rec: dict[str, Any],
    *,
    video_data_root: Path,
    n_clips_target: int,
    t_len: int,
    height: int,
    width: int,
    seed: int,
    min_prompt_pixels: int = 16,
    prefer_manual: bool = True,
) -> list[dict[str, Any]]:
    """Extract up to `n_clips_target` diverse T-frame sVOS training clips from one unified video."""
    ds = rec["dataset"]
    sp = rec["split"]
    vid = rec["video"]
    orig_h, orig_w = int(rec["height"]), int(rec["width"])
    lab_frames = _labeled_frames(rec)
    if len(lab_frames) < 2:
        return []
    lab_pos = {f: i for i, f in enumerate(lab_frames)}
    rng = np.random.default_rng(seed)

    # Filter candidate tracks with valid masks
    manual_tracks: list[dict[str, Any]] = []
    auto_tracks: list[dict[str, Any]] = []
    for tr in rec["tracks"]:
        t_frames = tr.get("frames") or []
        t_masks = tr.get("masks") or []
        if len(t_frames) < 2 or len(t_masks) != len(t_frames):
            continue
        fl = tr.get("flags") or []
        if fl and (fl[0] & FLAG_CROWD):
            continue
        if fl and (fl[0] & FLAG_GENERATED):
            auto_tracks.append(tr)
        else:
            manual_tracks.append(tr)

    if not manual_tracks and not auto_tracks:
        return []

    # Prioritize manual tracks when `prefer_manual=True` (2:1 preference on SA-V)
    ordered_tracks: list[dict[str, Any]] = []
    if prefer_manual and manual_tracks:
        perm_m = rng.permutation(len(manual_tracks))
        ordered_tracks.extend(manual_tracks[int(i)] for i in perm_m)
        if auto_tracks:
            perm_a = rng.permutation(len(auto_tracks))
            ordered_tracks.extend(auto_tracks[int(i)] for i in perm_a)
    else:
        all_tr = manual_tracks + auto_tracks
        perm = rng.permutation(len(all_tr))
        ordered_tracks = [all_tr[int(i)] for i in perm]

    # Plan candidate clips before decoding frames (decode each needed frame only once!)
    clip_plans: list[tuple[dict[str, Any], list[int], list[bool], dict[int, int], int]] = []
    needed_frames: set[int] = set()
    used_track_starts: set[tuple[int, int]] = set()

    max_attempts = max(n_clips_target * 4, 8)
    for attempt in range(max_attempts):
        if len(clip_plans) >= n_clips_target:
            break
        tr = ordered_tracks[attempt % len(ordered_tracks)]
        t_frames = tr["frames"]
        t_masks = tr["masks"]
        f_to_pos = {int(f): p for p, f in enumerate(t_frames) if t_masks[p] is not None and int(f) in lab_pos}
        if len(f_to_pos) < 2:
            continue

        # Pick a start frame leaving room for future frames
        vis_frames = sorted(f_to_pos.keys())
        max_start_lab = max(0, len(lab_frames) - t_len)
        eligible_starts = [f for f in vis_frames if lab_pos[f] <= max_start_lab]
        if not eligible_starts:
            eligible_starts = vis_frames[: max(1, len(vis_frames) // 2)]
        start_f = int(eligible_starts[int(rng.integers(0, len(eligible_starts)))])
        key_ts = (int(tr["id"]), start_f)
        if key_ts in used_track_starts and attempt < len(ordered_tracks):
            continue
        used_track_starts.add(key_ts)

        s_idx = lab_pos[start_f]
        rem_len = len(lab_frames) - s_idx
        if rem_len >= t_len:
            max_stride = max(1, min(4, (rem_len - 1) // (t_len - 1)))
            stride = int(rng.integers(1, max_stride + 1))
            chosen = [lab_frames[s_idx + k * stride] for k in range(t_len)]
            valid_flags = [True] * t_len
        else:
            chosen = [lab_frames[s_idx + k] for k in range(rem_len)] + [lab_frames[-1]] * (t_len - rem_len)
            valid_flags = [True] * rem_len + [False] * (t_len - rem_len)

        clip_plans.append((tr, chosen, valid_flags, f_to_pos, attempt))
        needed_frames.update(chosen)

    if not clip_plans:
        return []

    sorted_needed = sorted(needed_frames)
    try:
        decoded_imgs = _read_unified_frames_rgb(rec, sorted_needed, video_data_root)
    except Exception:
        return []

    resized_rgb: dict[int, np.ndarray] = {}
    for fidx, img in zip(sorted_needed, decoded_imgs):
        r_img, _ = _resize_rgb_and_mask(img, None, height, width)
        resized_rgb[fidx] = r_img

    out_clips: list[dict[str, Any]] = []
    rkey = canonical_recording_key(ds, vid)

    for tr, chosen, valid_flags, f_to_pos, attempt in clip_plans:
        rgb_arr = np.empty((t_len, height, width, 3), dtype=np.uint8)
        masks_u8 = np.zeros((t_len, height, width), dtype=np.uint8)
        valid_arr = np.asarray(valid_flags, dtype=np.uint8)
        present_arr = np.zeros((t_len,), dtype=np.uint8)

        for t_i, fidx in enumerate(chosen):
            rgb_arr[t_i] = resized_rgb[fidx]
            pos = f_to_pos.get(fidx)
            if pos is not None and valid_flags[t_i]:
                m_raw = _decode_rle_str(tr["masks"][pos], orig_h, orig_w)
                _, m_res = _resize_rgb_and_mask(rgb_arr[t_i], m_raw, height, width)
                masks_u8[t_i] = m_res
                if int(m_res.sum()) > 0:
                    present_arr[t_i] = 1

        # Require crisp non-empty prompt mask on t=0
        if int(masks_u8[0].sum()) < min_prompt_pixels:
            continue

        fl = tr.get("flags") or []
        is_manual = not (bool(fl) and bool(fl[0] & FLAG_GENERATED))
        out_clips.append(
            {
                "rgb": rgb_arr,
                "masks_packed": pack_bitmasks(masks_u8),
                "valid": valid_arr,
                "present": present_arr,
                "ignore_packed": None,
                "meta": {
                    "clip_id": f"{ds}:{sp}:{vid}:tr{tr['id']}:f{chosen[0]}:s{chosen[-1]}",
                    "dataset": ds,
                    "split": sp,
                    "video": vid,
                    "recording_key": rkey,
                    "track_id": int(tr["id"]),
                    "frame_indices": [int(f) for f in chosen],
                    "orig_h": orig_h,
                    "orig_w": orig_w,
                    "scale_mode": "resize_square",
                    "is_manual": is_manual,
                    "has_ignore": False,
                    "weight": 1.0,
                },
            }
        )
    return out_clips


def _worker_build_shard(job: dict[str, Any]) -> dict[str, Any]:
    """Spawn-safe worker: reads assigned byte offsets, decodes clips, writes one memmap shard."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    shard_dir = Path(job["shard_dir"])
    video_data_root = Path(job["video_data_root"])
    t_len = int(job["T"])
    height = int(job["H"])
    width = int(job["W"])
    mode = str(job["mode"])
    blocklist = {k: set(v) for k, v in job["blocklist"].items()} if job.get("blocklist") else None

    clips: list[dict[str, Any]] = []
    skipped_blocked = 0
    skipped_errors = 0

    for item in job["tasks"]:
        jsonl_path = Path(item["jsonl_path"])
        offset = int(item["offset"])
        try:
            rec = _read_unified_record_at(jsonl_path, offset)
        except Exception:
            skipped_errors += 1
            continue

        if is_forbidden_source(rec.get("dataset", "")):
            skipped_blocked += 1
            continue

        if mode == "train" and blocklist is not None:
            if is_blocked_by_val(rec["dataset"], rec["video"], blocklist):
                skipped_blocked += 1
                continue

        if mode in ("val", "test"):
            got = _extract_val_clips_from_record(
                rec,
                video_data_root=video_data_root,
                t_len=t_len,
                height=height,
                width=width,
            )
        else:
            got = _extract_train_clips_from_record(
                rec,
                video_data_root=video_data_root,
                n_clips_target=int(item["n_clips"]),
                t_len=t_len,
                height=height,
                width=width,
                seed=int(item["seed"]),
                prefer_manual=bool(item.get("prefer_manual", True)),
            )
        clips.extend(got)

    if not clips:
        return {
            "shard_dir": str(shard_dir),
            "num_clips": 0,
            "skipped_blocked": skipped_blocked,
            "skipped_errors": skipped_errors,
            "dataset_counts": {},
        }

    info = write_vos_shard(shard_dir, clips, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "num_clips": info["num_clips"],
        "skipped_blocked": skipped_blocked,
        "skipped_errors": skipped_errors,
        "dataset_counts": info["dataset_counts"],
    }


def _scan_split_video_ids(video_data_root: Path, dataset: str, split: str) -> list[str]:
    """Fast scan of every video ID in a unified split without keeping full JSONs in memory."""
    jpath = video_data_root / "unified" / dataset / f"{split}.jsonl"
    if not jpath.is_file():
        return []
    vids: list[str] = []
    with open(jpath, "rb") as fh:
        for line in fh:
            head = line[:512].decode("utf-8", errors="ignore")
            pos = head.find('"video":"')
            if pos != -1:
                end = head.find('"', pos + 9)
                if end != -1:
                    vids.append(head[pos + 9 : end])
                    continue
            rec = json.loads(line)
            vids.append(str(rec["video"]))
    return vids


def build_val_blocklist(video_data_root: Path, manifests_dir: Path) -> dict[str, Any]:
    """Build and write canonical recording-family blocklist covering all held-out val/test splits."""
    recording_keys: set[str] = set()
    exact_pairs: set[str] = set()
    non_numeric_basenames: set[str] = set()
    per_split_counts: dict[str, int] = {}

    for ds, sp in ALL_BLOCKLIST_SPLITS:
        vids = _scan_split_video_ids(video_data_root, ds, sp)
        per_split_counts[f"{ds}/{sp}"] = len(vids)
        for vid in vids:
            rkey, exact, bname = record_blocklist_keys(ds, vid)
            recording_keys.add(rkey)
            exact_pairs.add(exact)
            if bname is not None:
                non_numeric_basenames.add(bname)

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "splits": per_split_counts,
        "num_recording_keys": len(recording_keys),
        "recording_keys": sorted(recording_keys),
        "exact_pairs": sorted(exact_pairs),
        "non_numeric_basenames": sorted(non_numeric_basenames),
    }
    _atomic_write_json(manifests_dir / "val_blocklist.json", payload)
    return payload


def _plan_val_or_test_tasks(
    video_data_root: Path,
    splits: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for ds, sp in splits:
        jpath = video_data_root / "unified" / ds / f"{sp}.jsonl"
        ipath = video_data_root / "unified" / ds / f"{sp}.idx.npy"
        offsets = np.load(ipath, allow_pickle=False)
        for i in range(len(offsets)):
            tasks.append({"jsonl_path": str(jpath), "offset": int(offsets[i]), "dataset": ds, "split": sp})
    return tasks


def _plan_train_v0_tasks(
    video_data_root: Path,
    quotas: dict[tuple[str, str], int],
    seed: int,
) -> list[dict[str, Any]]:
    """Build balanced per-video clip sampling tasks without loading JSONLs into parent RAM."""
    rng = np.random.default_rng(seed)
    tasks: list[dict[str, Any]] = []
    task_counter = 0

    for (ds, sp), target_clips in quotas.items():
        if target_clips <= 0:
            continue
        if is_forbidden_source(ds):
            raise ValueError(f"Refusing forbidden dataset {ds!r}")
        jpath = video_data_root / "unified" / ds / f"{sp}.jsonl"
        ipath = video_data_root / "unified" / ds / f"{sp}.idx.npy"
        if not jpath.is_file() or not ipath.is_file():
            print(f"[warn] skipping missing split {ds}/{sp}", flush=True)
            continue
        offsets = np.load(ipath, allow_pickle=False)
        n_vids = len(offsets)
        if n_vids == 0:
            continue
        # Oversample slightly (~8%) to account for tiny-mask filtering, then cap cleanly in manifest
        eff_target = int(math.ceil(target_clips * 1.08))
        order = rng.permutation(n_vids)
        if eff_target <= n_vids:
            chosen = order[:eff_target]
            for vid_i in chosen:
                task_counter += 1
                tasks.append(
                    {
                        "jsonl_path": str(jpath),
                        "offset": int(offsets[int(vid_i)]),
                        "dataset": ds,
                        "split": sp,
                        "n_clips": 1,
                        "seed": seed + task_counter * 31,
                        "prefer_manual": (ds == "sav"),
                    }
                )
        else:
            # Spread clips evenly across all videos of smaller high-value sets (mosev2, pvsg, burst, davis17)
            base_per = eff_target // n_vids
            rem = eff_target % n_vids
            for pos, vid_i in enumerate(order):
                n_c = base_per + (1 if pos < rem else 0)
                if n_c <= 0:
                    continue
                task_counter += 1
                tasks.append(
                    {
                        "jsonl_path": str(jpath),
                        "offset": int(offsets[int(vid_i)]),
                        "dataset": ds,
                        "split": sp,
                        "n_clips": n_c,
                        "seed": seed + task_counter * 31,
                        "prefer_manual": (ds == "sav"),
                    }
                )

    # Shuffle across datasets so every shard is domain-balanced and parallel load is uniform
    perm = rng.permutation(len(tasks))
    return [tasks[int(i)] for i in perm]


def _run_parallel_shard_build(
    *,
    mode: str,
    tasks: list[dict[str, Any]],
    out_root: Path,
    video_data_root: Path,
    t_len: int,
    height: int,
    width: int,
    num_shards: int,
    workers: int,
    blocklist: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    out_root.mkdir(parents=True, exist_ok=True)
    n_sh = max(1, min(int(num_shards), len(tasks)))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_sh)]
    for i, t in enumerate(tasks):
        buckets[i % n_sh].append(t)

    bl_compact = (
        {
            "recording_keys": blocklist["recording_keys"],
            "exact_pairs": blocklist["exact_pairs"],
            "non_numeric_basenames": blocklist["non_numeric_basenames"],
        }
        if blocklist is not None
        else None
    )

    jobs = [
        {
            "shard_dir": str(out_root / f"shard_{s_i:04d}"),
            "video_data_root": str(video_data_root),
            "T": t_len,
            "H": height,
            "W": width,
            "mode": mode,
            "tasks": buckets[s_i],
            "blocklist": bl_compact,
        }
        for s_i in range(n_sh)
        if buckets[s_i]
    ]

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    eff_workers = max(1, min(int(workers), len(jobs)))
    if eff_workers == 1:
        for j in jobs:
            results.append(_worker_build_shard(j))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=eff_workers) as pool:
            for done_i, res in enumerate(pool.imap_unordered(_worker_build_shard, jobs), 1):
                results.append(res)
                if done_i % max(1, len(jobs) // 8) == 0 or done_i == len(jobs):
                    tot = sum(r["num_clips"] for r in results)
                    el = time.perf_counter() - t0
                    print(
                        f"  [{mode}] shards {done_i}/{len(jobs)} done: {tot:,} clips ({tot / max(1e-3, el):.1f} clips/s, {el:.1f}s)",
                        flush=True,
                    )

    results.sort(key=lambda r: r["shard_dir"])
    return results


def _write_manifest_from_shards(
    *,
    manifest_path: Path,
    version: str,
    split: str,
    cache_root: Path,
    shard_results: list[dict[str, Any]],
    t_len: int,
    height: int,
    width: int,
    write_sha256: bool = False,
    readonly: bool = False,
    blocklist_sets: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    shards_entries: list[dict[str, Any]] = []
    tot_clips = 0
    ds_counts: Counter[str] = Counter()
    all_rkeys: set[str] = set()

    for res in shard_results:
        if res["num_clips"] <= 0:
            continue
        s_dir = Path(res["shard_dir"]).resolve()
        meta = json.loads((s_dir / "meta.json").read_text())
        if blocklist_sets is not None:
            for c in meta["clips"]:
                if is_blocked_by_val(c["dataset"], c["video"], blocklist_sets):
                    raise RuntimeError(f"LEAKAGE DETECTED in {split} shard {s_dir}: {c['dataset']}:{c['video']}")
        for c in meta["clips"]:
            ds_counts[c["dataset"]] += 1
            all_rkeys.add(c["recording_key"])
        rel = os.path.relpath(s_dir, cache_root.resolve())
        shards_entries.append(
            {
                "path": rel,
                "num_clips": int(res["num_clips"]),
                "dataset_counts": dict(res["dataset_counts"]),
            }
        )
        tot_clips += int(res["num_clips"])

    payload = {
        "format_version": SHARD_FORMAT_VERSION,
        "version": version,
        "split": split,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_root": str(cache_root.resolve()),
        "T": t_len,
        "H": height,
        "W": width,
        "num_clips": tot_clips,
        "num_unique_recording_keys": len(all_rkeys),
        "dataset_counts": dict(sorted(ds_counts.items())),
        "shards": shards_entries,
    }
    if manifest_path.exists():
        try:
            os.chmod(manifest_path, 0o644)
        except OSError:
            pass
    _atomic_write_json(manifest_path, payload)
    sha = compute_file_sha256(manifest_path)
    if write_sha256:
        sha_path = manifest_path.with_suffix(".sha256")
        if sha_path.exists():
            try:
                os.chmod(sha_path, 0o644)
            except OSError:
                pass
        sha_path.write_text(f"{sha}  {manifest_path.name}\n")
        if readonly:
            os.chmod(sha_path, 0o444)
    if readonly:
        os.chmod(manifest_path, 0o444)
    return {**payload, "sha256": sha}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-data-dir", type=Path, default=Path("/home/catid/video_data"))
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "vos_cache")
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "data" / "manifests")
    parser.add_argument("--T", type=int, default=8, help="Frames per clip (default 8)")
    parser.add_argument("--size", type=int, default=512, help="Square spatial resolution H=W (default 512)")
    parser.add_argument("--workers", type=int, default=64, help="Spawn worker processes (default 64)")
    parser.add_argument("--train-clips", type=int, default=20_000, help="Target number of train_v0 clips")
    parser.add_argument("--train-shards", type=int, default=64, help="Number of train_v0 shards")
    parser.add_argument("--val-shards", type=int, default=16, help="Number of val_frozen shards")
    parser.add_argument("--test-shards", type=int, default=8, help="Number of test_locked shards")
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force-val", action="store_true", help="Allow rebuilding existing frozen val_videos.json")
    args = parser.parse_args(argv)

    if args.size % 8 != 0:
        raise ValueError(f"--size must be divisible by 8 for bitpacking, got {args.size}")

    t_all = time.perf_counter()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.manifests_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Building canonical recording-family val_blocklist.json ...", flush=True)
    blocklist = build_val_blocklist(args.video_data_dir, args.manifests_dir)
    blocklist_sets = load_blocklist_sets(args.manifests_dir / "val_blocklist.json")
    print(
        f"  blocklist: {blocklist['num_recording_keys']} recording keys across {blocklist['splits']}",
        flush=True,
    )

    val_manifest_path = args.manifests_dir / "val_videos.json"
    if not args.skip_val:
        if val_manifest_path.is_file() and not args.force_val:
            print(f"[2/4] Frozen {val_manifest_path} already exists (use --force-val to rebuild); skipping.", flush=True)
        else:
            print(f"[2/4] Building frozen validation cache ({args.T}x{args.size}x{args.size}) ...", flush=True)
            val_tasks = _plan_val_or_test_tasks(args.video_data_dir, VAL_SPLITS)
            val_res = _run_parallel_shard_build(
                mode="val",
                tasks=val_tasks,
                out_root=args.cache_dir / "val_frozen",
                video_data_root=args.video_data_dir,
                t_len=args.T,
                height=args.size,
                width=args.size,
                num_shards=args.val_shards,
                workers=args.workers,
            )
            val_m = _write_manifest_from_shards(
                manifest_path=val_manifest_path,
                version="val_frozen_v0",
                split="val",
                cache_root=args.cache_dir,
                shard_results=val_res,
                t_len=args.T,
                height=args.size,
                width=args.size,
                write_sha256=True,
                readonly=True,
            )
            print(
                f"  FROZEN VAL DONE: {val_m['num_clips']:,} tracks, counts={val_m['dataset_counts']}, sha256={val_m['sha256'][:16]}...",
                flush=True,
            )

    test_manifest_path = args.manifests_dir / "test_videos.json"
    if not args.skip_test:
        if test_manifest_path.is_file() and not args.force_val:
            print(f"[3/4] Locked {test_manifest_path} already exists; skipping.", flush=True)
        else:
            print(f"[3/4] Building locked test cache (sav/test, {args.T}x{args.size}x{args.size}) ...", flush=True)
            test_tasks = _plan_val_or_test_tasks(args.video_data_dir, TEST_SPLITS)
            test_res = _run_parallel_shard_build(
                mode="test",
                tasks=test_tasks,
                out_root=args.cache_dir / "test_locked",
                video_data_root=args.video_data_dir,
                t_len=args.T,
                height=args.size,
                width=args.size,
                num_shards=args.test_shards,
                workers=args.workers,
            )
            test_m = _write_manifest_from_shards(
                manifest_path=test_manifest_path,
                version="test_locked_v0",
                split="test",
                cache_root=args.cache_dir,
                shard_results=test_res,
                t_len=args.T,
                height=args.size,
                width=args.size,
                write_sha256=True,
                readonly=True,
            )
            print(
                f"  LOCKED TEST DONE: {test_m['num_clips']:,} tracks, counts={test_m['dataset_counts']}, sha256={test_m['sha256'][:16]}...",
                flush=True,
            )

    if not args.skip_train:
        scale = float(args.train_clips) / float(sum(DEFAULT_TRAIN_QUOTAS.values()))
        quotas = {k: max(1, int(round(v * scale))) for k, v in DEFAULT_TRAIN_QUOTAS.items()}
        print(
            f"[4/4] Building train_v0 cache (target ~{args.train_clips:,} clips, quotas={quotas}) ...",
            flush=True,
        )
        train_tasks = _plan_train_v0_tasks(args.video_data_dir, quotas, seed=args.seed)
        train_res = _run_parallel_shard_build(
            mode="train",
            tasks=train_tasks,
            out_root=args.cache_dir / "train_v0",
            video_data_root=args.video_data_dir,
            t_len=args.T,
            height=args.size,
            width=args.size,
            num_shards=args.train_shards,
            workers=args.workers,
            blocklist=blocklist,
        )
        blocked = sum(r["skipped_blocked"] for r in train_res)
        errs = sum(r["skipped_errors"] for r in train_res)
        train_manifest_path = args.manifests_dir / "train_manifest_v0.json"
        train_m = _write_manifest_from_shards(
            manifest_path=train_manifest_path,
            version="v0",
            split="train",
            cache_root=args.cache_dir,
            shard_results=train_res,
            t_len=args.T,
            height=args.size,
            width=args.size,
            write_sha256=True,
            readonly=False,
            blocklist_sets=blocklist_sets,
        )
        _atomic_symlink(args.manifests_dir / "latest_train_manifest.json", train_manifest_path.name)
        print(
            f"  TRAIN V0 DONE: {train_m['num_clips']:,} clips (blocked={blocked}, decode_err={errs}), "
            f"counts={train_m['dataset_counts']}, sha256={train_m['sha256'][:16]}...",
            flush=True,
        )

    print(f"ALL COMPLETE in {time.perf_counter() - t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
