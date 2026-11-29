#!/usr/bin/env python3
"""Build leak-free, zero-PVSG `train_manifest_v8_clean.json` (+ `.sha256`) on CPU.

Combines three strictly from-scratch, compliance-verified steps without mutating any
existing shard or locked manifest (`train_manifest_v6b_lvos.json` & `train_v0_clean/` stay
100% immutable!):
  1. **Purge legacy `pvsg` (`945` clips across `63` `train_v0_clean` shards):** copies ONLY
     the `19,420` clean non-`pvsg` rows (`sav`, `mosev2`, `lvvis`, `burst`, `davis2017`)
     into `/home/catid/video_data/memmap_v8_extra_t8/v0_nopvsg/shard_XXXX/` (bit-exact
     memmap slice copy), referencing all other `216` clean `v6b_lvos` shards in-place.
  2. **Pack `mots20` (`raw/mots20_labels/MOTSLabels.zip` + `extracted/mot17/MOT17/train`):**
     `4` crowded pedestrian sequences (`MOT17-{02,05,09,11}`, `2,862` frames, `228` dense
     human pixel-mask pedestrian tracks, `class_id == 2`), strictly routing `class_id == 10`
     crowd-ignore regions into `ignore_masks.bin` (NEVER positive targets!), using strictly
     monotonic Multi-Stride `{1, 2, 3, 4}` (+ long-motion & real occlusion/reappear windows)
     with **shared temporal windows across `2–4` simultaneous sibling pedestrians** so
     `~100%` of clips carry bit-exact identical-RGB siblings for Gen 8 `L_dist`.
  3. **Pack `vkitti2` (`raw/vkitti2/vkitti_2.0.3_{rgb,instanceSegmentation}.tar`):**
     `5` scenes × `3` diverse weather/viewpoint variants (`clone`, `rain`, `30-deg-left`,
     `Camera_0` only to avoid stereo duplication = `15` sequences), exact Unity modal RGB
     pixel instance IDs (`(R<<16)|(G<<8)|B`, `0 = bg`), Multi-Stride `{1..4}` + genuine
     full-occlusion/reappearance episodes, shared across `2–4` simultaneous vehicles per
     window for `L_dist`, streaming directly from `.tar` (zero loose disk extraction!).

Compliance invariants (`external/autolabel_video/AGENTS.md`):
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), `mp.get_context("spawn")`, `OMP=1`.
  - Filters every clip against the UNION of `val_blocklist.json`, `val_videos.json`,
    `custom_val_videos.json`, and `test_videos.json` (`0` eval leaks).
  - Hard-rejects `pvsg` and all forbidden source tokens (`ego4d`, `epic`, `vost`, `visor`,
    `ava`, `hacs`, `sam2`, etc.).
  - Atomic shard & manifest writes + full `VOSMemmapDataset(verify_sha256=True)` read-back
    and bit-exact sibling RGB/IoU verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_util

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_vos_cache import (  # noqa: E402
    canonical_recording_key,
    is_blocked_by_val,
    is_forbidden_source,
    load_blocklist_sets,
    pack_bitmasks,
    record_blocklist_keys,
    write_vos_shard,
)

DEFAULT_BASE_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v6b_lvos.json"
DEFAULT_OUT_MEMMAP_DIR = Path("/home/catid/video_data/memmap_v8_extra_t8")
DEFAULT_OUT_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v8_clean.json"
DEFAULT_BLOCKLIST = REPO_ROOT / "data/manifests/val_blocklist.json"

DEFAULT_MOTS20_ZIP = Path("/home/catid/video_data/raw/mots20_labels/MOTSLabels.zip")
DEFAULT_MOT17_TRAIN_DIR = Path("/home/catid/video_data/extracted/mot17/MOT17/train")
DEFAULT_VKITTI2_DIR = Path("/home/catid/video_data/raw/vkitti2")

MOTS20_SEQS: tuple[str, ...] = ("02", "05", "09", "11")
VKITTI2_SCENES: tuple[str, ...] = ("Scene01", "Scene02", "Scene06", "Scene18", "Scene20")
VKITTI2_VARIANTS: tuple[str, ...] = ("clone", "rain", "30-deg-left")

FROZEN_EVAL_MANIFESTS = (
    REPO_ROOT / "data/manifests/val_videos.json",
    REPO_ROOT / "data/manifests/custom_val_videos.json",
    REPO_ROOT / "data/manifests/test_videos.json",
)
EXTRA_FORBIDDEN_SUBSTR = ("ego4d", "epic", "vost", "visor", "ava", "hacs", "pvsg", "sam2")
TR_SUFFIX_RE = re.compile(r":tr\d+(?::.*)?$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def build_strict_eval_blocklist(blocklist_path: Path) -> tuple[dict[str, set[str]], set[str]]:
    """Load `val_blocklist.json` AND union every clip video/recording key from frozen eval manifests."""
    bl = load_blocklist_sets(blocklist_path)
    eval_raw_vids: set[str] = set()
    for mpath in FROZEN_EVAL_MANIFESTS:
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing frozen eval manifest: {mpath}")
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        croot = Path(mdata.get("cache_root", mpath.parent))
        for sh in mdata["shards"]:
            sp = Path(sh["path"])
            sdir = sp if sp.is_absolute() else (croot / sp)
            smeta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
            for c in smeta["clips"]:
                ds = str(c.get("dataset", ""))
                vid = str(c.get("video", ""))
                rk = str(c.get("recording_key", ""))
                if vid:
                    eval_raw_vids.add(vid.lower())
                    rkey, exact, bname = record_blocklist_keys(ds, vid)
                    bl["recording_keys"].add(rkey)
                    bl["exact_pairs"].add(exact)
                    if bname:
                        bl["non_numeric_basenames"].add(bname)
                if rk:
                    bl["recording_keys"].add(rk.lower())
                    eval_raw_vids.add(rk.split(":")[-1].lower())
    return bl, eval_raw_vids


def is_clip_blocked_or_forbidden(
    dataset: str,
    video: str,
    clip_id: str,
    bl: dict[str, set[str]],
    eval_raw_vids: set[str],
) -> bool:
    ds_low = str(dataset).strip().lower()
    vid_low = str(video).strip().lower()
    if ds_low == "pvsg":
        return True
    # Check canonical dataset source against FORBIDDEN_TOKENS (matches build_vos_cache.py:681)
    if is_forbidden_source(ds_low):
        return True
    # Also guard multi-source video paths against forbidden dataset prefixes (e.g. Ego4D/, EpicKitchen/, AVA/, HACS/)
    vid_parts = [p for p in re.split(r"[/:\s]+", vid_low) if p]
    if any(p in ("ego4d", "epic", "epickitchen", "epic_kitchens", "vost", "ava", "hacs", "pvsg", "sam2", "sam21") for p in vid_parts):
        return True
    if any(tok in ds_low for tok in EXTRA_FORBIDDEN_SUBSTR):
        return True
    if vid_low in eval_raw_vids:
        return True
    if is_blocked_by_val(dataset, video, bl):
        return True
    # Also check MOT17 <-> MOTS20 alias
    if ds_low == "mots20":
        mot17_alias = vid_low.replace("mots20-", "mot17-")
        if mot17_alias in eval_raw_vids or is_blocked_by_val("mot17", mot17_alias.upper(), bl):
            return True
    return False


def _resize_rgb(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    oh, ow = rgb.shape[:2]
    if (oh, ow) == (height, width):
        return rgb
    interp = cv2.INTER_AREA if (width < ow or height < oh) else cv2.INTER_LINEAR
    return cv2.resize(rgb, (width, height), interpolation=interp)


def _resize_mask_u8(mask_bool: np.ndarray, height: int, width: int) -> np.ndarray:
    m_u8 = np.asarray(mask_bool > 0, dtype=np.uint8)
    if m_u8.shape == (height, width):
        return m_u8
    m_f = cv2.resize(m_u8.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    m_r = (m_f >= 0.5).astype(np.uint8)
    if int(m_r.sum()) == 0 and int(m_u8.sum()) > 0:
        m_r = (m_f > 0.0).astype(np.uint8)
    return m_r


def _find_reappear_gaps(present_flags: list[bool]) -> list[tuple[int, int]]:
    """Return `(gap_start, gap_end_excl)` for genuine `1 -> 0+ -> 1` disappear->reappear episodes."""
    n = len(present_flags)
    gaps: list[tuple[int, int]] = []
    seen_vis = False
    i = 0
    while i < n:
        if present_flags[i]:
            seen_vis = True
            i += 1
        elif seen_vis:
            j = i
            while j < n and not present_flags[j]:
                j += 1
            if j < n and present_flags[j]:
                gaps.append((i, j))
            i = j
        else:
            i += 1
    return gaps


def _sample_reappear_window_uniform(
    gap: tuple[int, int],
    n_frames: int,
    t_len: int,
    present_flags: list[bool],
    rng: np.random.Generator,
) -> list[int] | None:
    """Build a strictly monotonic uniform-stride `T`-frame window straddling a real occlusion gap."""
    g_start, g_end = gap
    gap_len = g_end - g_start
    # Choose smallest clean uniform stride s in {1..12} that spans the gap cleanly inside T frames
    cand_strides: list[int] = []
    for s in (1, 2, 3, 4, 6, 8, 10, 12):
        # Need at least 1 pre-gap visible frame, >=1 absent frame inside [g_start, g_end), >=1 post-gap visible frame
        if s * (t_len - 2) < gap_len + 1:
            continue
        cand_strides.append(s)
    if not cand_strides:
        return None
    rng.shuffle(cand_strides)
    for s in cand_strides:
        # Try placing t=0 at 1..3 steps before g_start
        for k_pre in (1, 2, 3):
            start = g_start - k_pre * s
            # Nudge start by small offset so it lands on a visible frame and frames land in gap + post-gap
            for off in range(0, s):
                p0 = start + off
                if p0 < 0 or p0 >= g_start or not present_flags[p0]:
                    continue
                if p0 + (t_len - 1) * s >= n_frames:
                    continue
                seq = [p0 + k * s for k in range(t_len)]
                if not any(not present_flags[p] for p in seq[1:]):
                    continue
                seen_abs = False
                has_reap = False
                for p in seq[1:]:
                    if not present_flags[p]:
                        seen_abs = True
                    elif seen_abs:
                        has_reap = True
                        break
                if has_reap:
                    return seq
    return None


def _plan_shared_multistride_windows(
    n_frames: int,
    vis_tracks_per_pos: list[list[int]],
    track_presence: dict[int, list[bool]],
    *,
    t_len: int,
    target_windows: int,
    max_tracks_per_window: int,
    stride_choices: tuple[int, ...],
    reap_quota: int,
    rng: np.random.Generator,
) -> list[tuple[list[int], list[int]]]:
    """Plan strictly monotonic uniform-stride windows shared across `2..max_tracks_per_window` siblings!

    Returns list of `(pos_indices, chosen_track_ids)` where every `tid` in `chosen_track_ids`
    is visible at `pos_indices[0]` and visible on `>= 2` frames of `pos_indices`.
    """
    windows: list[tuple[list[int], list[int]]] = []
    used_sigs: set[tuple[int, ...]] = set()
    track_use_cnt: Counter[int] = Counter()

    def _eligible_tracks_for_seq(seq: list[int], anchor_tid: int | None = None) -> list[int]:
        p0 = seq[0]
        cands: list[int] = []
        for tid in vis_tracks_per_pos[p0]:
            pf = track_presence[tid]
            if sum(1 for p in seq if pf[p]) >= 2:
                cands.append(tid)
        if not cands:
            return []
        # Sort by least-used first (+ slight random tie-break) so ALL tracks get balanced coverage
        cands.sort(key=lambda t: (0 if t == anchor_tid else 1, track_use_cnt[t], float(rng.random())))
        return cands[:max_tracks_per_window]

    # Phase 1: Genuine disappear->reappear uniform-stride windows (maximizes occlusion/reappear signal!)
    if reap_quota > 0:
        reap_cands: list[tuple[int, tuple[int, int]]] = []
        for tid, pf in track_presence.items():
            for gap in _find_reappear_gaps(pf):
                if (gap[1] - gap[0]) >= 2:
                    reap_cands.append((tid, gap))
        rng.shuffle(reap_cands)
        reap_added = 0
        for tid, gap in reap_cands:
            if reap_added >= reap_quota or len(windows) >= target_windows:
                break
            seq = _sample_reappear_window_uniform(gap, n_frames, t_len, track_presence[tid], rng)
            if seq is None:
                continue
            sig = tuple(seq)
            if sig in used_sigs:
                continue
            tids = _eligible_tracks_for_seq(seq, anchor_tid=tid)
            if not tids:
                continue
            used_sigs.add(sig)
            for t in tids:
                track_use_cnt[t] += 1
            windows.append((seq, tids))
            reap_added += 1

    # Phase 2: Uniform Multi-Stride {1, 2, 3, 4[, 6, 8]} across the full sequence timeline
    # Stratify start positions across the video so windows span early/mid/late evenly with zero tail clamps!
    span_steps = t_len - 1
    rem_windows = max(0, target_windows - len(windows))
    if rem_windows == 0:
        return windows

    # Precompute valid start positions for each stride (preferring positions with >=2 simultaneously visible tracks!)
    eligible_by_stride: list[tuple[int, list[int], list[int]]] = []
    for s in stride_choices:
        req = s * span_steps
        max_start = n_frames - 1 - req
        if max_start < 0:
            continue
        multi_starts = [p for p in range(0, max_start + 1) if len(vis_tracks_per_pos[p]) >= 2]
        any_starts = [p for p in range(0, max_start + 1) if len(vis_tracks_per_pos[p]) >= 1]
        if any_starts:
            eligible_by_stride.append((s, multi_starts, any_starts))

    if not eligible_by_stride:
        return windows

    attempts = rem_windows * 25
    s_cursor = 0
    for _ in range(attempts):
        if len(windows) >= target_windows:
            break
        s, multi_starts, any_starts = eligible_by_stride[s_cursor % len(eligible_by_stride)]
        s_cursor += 1
        pool = multi_starts if multi_starts else any_starts
        start = int(pool[int(rng.integers(0, len(pool)))])
        seq = [start + k * s for k in range(t_len)]
        sig = tuple(seq)
        if sig in used_sigs:
            continue
        tids = _eligible_tracks_for_seq(seq)
        if not tids:
            continue
        # Prefer windows with >=2 siblings whenever available
        if len(tids) < 2 and multi_starts and len(windows) < int(target_windows * 0.9):
            continue
        used_sigs.add(sig)
        for t in tids:
            track_use_cnt[t] += 1
        windows.append((seq, tids))

    return windows


# ---------------------------------------------------------------------------
# Step 1: Purge `pvsg` from `train_v0_clean` shards (bit-exact slice copy!)
# ---------------------------------------------------------------------------


def _worker_strip_pvsg_shard(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    src_dir = Path(job["src_dir"])
    dst_dir = Path(job["dst_dir"])
    t_len = int(job["T"])
    height = int(job["H"])
    width = int(job["W"])
    pw = width // 8

    meta = json.loads((src_dir / "meta.json").read_text(encoding="utf-8"))
    clips = meta["clips"]
    n_src = int(meta["num_clips"])
    assert len(clips) == n_src

    keep_indices = [i for i, c in enumerate(clips) if str(c.get("dataset", "")).lower() != "pvsg"]
    n_drop = n_src - len(keep_indices)
    n_keep = len(keep_indices)
    if n_keep == 0:
        return {"dst_dir": str(dst_dir), "num_clips": 0, "dropped_pvsg": n_drop, "dataset_counts": {}}

    tmp_dir = dst_dir.with_name(dst_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    src_rgb = np.memmap(src_dir / "rgb.bin", dtype=np.uint8, mode="r", shape=(n_src, t_len, height, width, 3))
    src_masks = np.memmap(src_dir / "masks.bin", dtype=np.uint8, mode="r", shape=(n_src, t_len, height, pw))
    src_valid = np.memmap(src_dir / "valid.bin", dtype=np.uint8, mode="r", shape=(n_src, t_len))
    src_present = np.memmap(src_dir / "present.bin", dtype=np.uint8, mode="r", shape=(n_src, t_len))
    src_ign_idx = np.memmap(src_dir / "ignore_idx.bin", dtype=np.int32, mode="r", shape=(n_src,))
    src_ign_path = src_dir / "ignore_masks.bin"
    has_src_ign = src_ign_path.is_file() and src_ign_path.stat().st_size > 0
    if has_src_ign:
        n_src_ign = src_ign_path.stat().st_size // (t_len * height * pw)
        src_ign = np.memmap(src_ign_path, dtype=np.uint8, mode="r", shape=(n_src_ign, t_len, height, pw))
    else:
        src_ign = None

    dst_rgb = np.memmap(tmp_dir / "rgb.bin", dtype=np.uint8, mode="w+", shape=(n_keep, t_len, height, width, 3))
    dst_masks = np.memmap(tmp_dir / "masks.bin", dtype=np.uint8, mode="w+", shape=(n_keep, t_len, height, pw))
    dst_valid = np.memmap(tmp_dir / "valid.bin", dtype=np.uint8, mode="w+", shape=(n_keep, t_len))
    dst_present = np.memmap(tmp_dir / "present.bin", dtype=np.uint8, mode="w+", shape=(n_keep, t_len))
    dst_ign_idx = np.memmap(tmp_dir / "ignore_idx.bin", dtype=np.int32, mode="w+", shape=(n_keep,))

    keep_ign_rows: list[int] = []
    kept_meta_clips: list[dict[str, Any]] = []
    for out_i, src_i in enumerate(keep_indices):
        dst_rgb[out_i] = src_rgb[src_i]
        dst_masks[out_i] = src_masks[src_i]
        dst_valid[out_i] = src_valid[src_i]
        dst_present[out_i] = src_present[src_i]
        ii = int(src_ign_idx[src_i])
        if ii >= 0 and src_ign is not None:
            dst_ign_idx[out_i] = len(keep_ign_rows)
            keep_ign_rows.append(ii)
        else:
            dst_ign_idx[out_i] = -1
        kept_meta_clips.append(clips[src_i])

    dst_rgb.flush()
    dst_masks.flush()
    dst_valid.flush()
    dst_present.flush()
    dst_ign_idx.flush()
    del dst_rgb, dst_masks, dst_valid, dst_present, dst_ign_idx

    if keep_ign_rows and src_ign is not None:
        dst_ign = np.memmap(
            tmp_dir / "ignore_masks.bin", dtype=np.uint8, mode="w+", shape=(len(keep_ign_rows), t_len, height, pw)
        )
        for j, s_ii in enumerate(keep_ign_rows):
            dst_ign[j] = src_ign[s_ii]
        dst_ign.flush()
        del dst_ign

    new_meta = dict(meta)
    new_meta["num_clips"] = n_keep
    new_meta["num_ignore_rows"] = len(keep_ign_rows)
    new_meta["clips"] = kept_meta_clips
    new_meta["stripped_pvsg_from"] = str(src_dir)
    _atomic_write_json(tmp_dir / "meta.json", new_meta)

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    os.replace(tmp_dir, dst_dir)

    return {
        "dst_dir": str(dst_dir),
        "num_clips": n_keep,
        "dropped_pvsg": n_drop,
        "num_ignore_rows": len(keep_ign_rows),
        "dataset_counts": dict(Counter(c["dataset"] for c in kept_meta_clips)),
    }


# ---------------------------------------------------------------------------
# Step 2: Pack `MOTS20` (`MOTSLabels.zip` + `extracted/mot17/MOT17/train`)
# ---------------------------------------------------------------------------


def _worker_build_mots20_seq(job: dict[str, Any]) -> dict[str, Any]:
    """Pack one crowded pedestrian MOTS20 sequence (`02`, `05`, `09`, or `11`) into one shard."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    seq = str(job["seq"])
    mots_zip = Path(job["mots_zip"])
    mot17_dir = Path(job["mot17_dir"])
    shard_dir = Path(job["shard_dir"])
    t_len = int(job["T"])
    height = int(job["H"])
    width = int(job["W"])
    target_windows = int(job["target_windows"])
    max_tracks_per_window = int(job["max_tracks_per_window"])
    min_prompt_pixels = int(job["min_prompt_pixels"])
    seed = int(job["seed"])
    dry_run = bool(job["dry_run"])

    rng = np.random.default_rng(seed)
    vid = f"MOTS20-{seq}"
    img_dir = mot17_dir / f"MOT17-{seq}-FRCNN" / "img1"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing MOT17 RGB dir: {img_dir}")

    # Parse gt.txt: `<frame> <track_id> <class_id> <img_h> <img_w> <rle>`
    # CRITICAL: class_id == 2 (pedestrian) -> positive track; class_id == 10 -> ignore region!
    pos_rles: dict[int, dict[int, str]] = defaultdict(dict)  # frame_1based -> {tid: rle}
    ign_rles: dict[int, list[str]] = defaultdict(list)       # frame_1based -> [rle, ...]
    orig_h = orig_w = 0
    max_frame = 0

    with zipfile.ZipFile(mots_zip, "r") as zf:
        gt_txt = zf.read(f"MOTSLabels/train/MOTS20-{seq}/gt/gt.txt").decode("utf-8", errors="ignore")
    for ln in gt_txt.splitlines():
        parts = ln.split()
        if len(parts) < 6:
            continue
        fr = int(parts[0])
        tid = int(parts[1])
        cid = int(parts[2])
        ih, iw = int(parts[3]), int(parts[4])
        rle = parts[5]
        if orig_h == 0:
            orig_h, orig_w = ih, iw
        if fr > max_frame:
            max_frame = fr
        if cid == 10:
            ign_rles[fr].append(rle)
        elif cid == 2:
            pos_rles[fr][tid] = rle

    # Verify 1-based frames exist on disk
    all_frames = [f for f in range(1, max_frame + 1) if (img_dir / f"{f:06d}.jpg").is_file()]
    n_frames = len(all_frames)
    if n_frames < t_len:
        raise RuntimeError(f"{vid}: insufficient frames {n_frames}")

    # Build fast presence lattice using RLE area (mask_util.area is pure C, ~2 ms for 8,000 RLEs!)
    all_tids: set[int] = set()
    for fr in all_frames:
        all_tids.update(pos_rles.get(fr, {}).keys())
    sorted_tids = sorted(all_tids)
    # Require >= 64 raw pixels before resize (clean crisp pedestrians, avoids 1-pixel distant slivers)
    min_raw_area = max(32, int(round(min_prompt_pixels * (orig_h * orig_w) / float(height * width))))

    track_presence: dict[int, list[bool]] = {tid: [False] * n_frames for tid in sorted_tids}
    vis_tracks_per_pos: list[list[int]] = [[] for _ in range(n_frames)]
    for pos, fr in enumerate(all_frames):
        for tid, rle in pos_rles.get(fr, {}).items():
            area = int(mask_util.area({"size": [orig_h, orig_w], "counts": rle.encode("ascii")}))
            if area >= min_raw_area:
                track_presence[tid][pos] = True
                vis_tracks_per_pos[pos].append(tid)

    windows = _plan_shared_multistride_windows(
        n_frames=n_frames,
        vis_tracks_per_pos=vis_tracks_per_pos,
        track_presence=track_presence,
        t_len=t_len,
        target_windows=target_windows,
        max_tracks_per_window=max_tracks_per_window,
        stride_choices=(1, 2, 3, 4, 6, 8),
        reap_quota=max(8, target_windows // 4),
        rng=rng,
    )

    if dry_run:
        # Decode 1 real window to verify RGB+mask+ignore shape alignment & pixel counts
        sample_seq, sample_tids = windows[0]
        f0 = all_frames[sample_seq[0]]
        bgr0 = cv2.imread(str(img_dir / f"{f0:06d}.jpg"), cv2.IMREAD_COLOR)
        assert bgr0 is not None and bgr0.shape[:2] == (orig_h, orig_w), f"Shape mismatch {bgr0.shape} vs {(orig_h, orig_w)}"
        m0 = mask_util.decode({"size": [orig_h, orig_w], "counts": pos_rles[f0][sample_tids[0]].encode("ascii")})
        assert int(m0.sum()) >= min_raw_area
        return {
            "seq": seq,
            "vid": vid,
            "n_frames": n_frames,
            "n_tracks": len(sorted_tids),
            "planned_windows": len(windows),
            "planned_clips": sum(len(ts) for _, ts in windows),
            "sample_rgb_shape": list(bgr0.shape),
            "sample_mask0_px": int(m0.sum()),
            "ignore_frames": len(ign_rles),
        }

    # Decode ONLY needed unique frames & ignore masks ONCE!
    needed_pos: set[int] = set()
    for pos_seq, _ in windows:
        needed_pos.update(pos_seq)

    resized_rgb: dict[int, np.ndarray] = {}
    resized_ign: dict[int, np.ndarray | None] = {}
    for pos in sorted(needed_pos):
        fr = all_frames[pos]
        bgr = cv2.imread(str(img_dir / f"{fr:06d}.jpg"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read {img_dir / f'{fr:06d}.jpg'}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized_rgb[pos] = _resize_rgb(rgb, height, width)

        irles = ign_rles.get(fr)
        if irles:
            rle_objs = [{"size": [orig_h, orig_w], "counts": r.encode("ascii")} for r in irles]
            merged = mask_util.merge(rle_objs, intersect=False)
            im_raw = mask_util.decode(merged)
            im_res = _resize_mask_u8(im_raw, height, width)
            resized_ign[pos] = im_res if bool(im_res.any()) else None
        else:
            resized_ign[pos] = None

    rkey = canonical_recording_key("mots20", vid)
    clips_data: list[dict[str, Any]] = []
    reap_clips = 0
    valid_abs_frames = 0
    valid_tot_frames = 0

    for win_idx, (pos_seq, tids) in enumerate(windows):
        f_seq = [all_frames[p] for p in pos_seq]
        rgb_arr = np.stack([resized_rgb[p] for p in pos_seq], axis=0)  # (T, H, W, 3)

        ign_arr = np.zeros((t_len, height, width), dtype=np.uint8)
        has_ign = False
        for ti, p in enumerate(pos_seq):
            if resized_ign[p] is not None:
                ign_arr[ti] = resized_ign[p]
                has_ign = True
        ign_packed = pack_bitmasks(ign_arr) if has_ign else None

        for tid in tids:
            masks_u8 = np.zeros((t_len, height, width), dtype=np.uint8)
            valid_arr = np.ones((t_len,), dtype=np.uint8)
            present_arr = np.zeros((t_len,), dtype=np.uint8)
            for ti, p in enumerate(pos_seq):
                fr = all_frames[p]
                rle = pos_rles.get(fr, {}).get(tid)
                if rle is not None:
                    m_raw = mask_util.decode({"size": [orig_h, orig_w], "counts": rle.encode("ascii")})
                    m_res = _resize_mask_u8(m_raw, height, width)
                    masks_u8[ti] = m_res
                    if int(m_res.sum()) > 0:
                        present_arr[ti] = 1

            if int(masks_u8[0].sum()) < min_prompt_pixels:
                continue
            if int(present_arr[1:].sum()) < 1:
                continue

            # Ensure ignore pixels never overlap positive target mask on any frame
            if ign_packed is not None:
                ign_clean = ign_arr & (1 - masks_u8)
                clip_ign_p = pack_bitmasks(ign_clean) if bool(ign_clean.any()) else None
            else:
                clip_ign_p = None

            # Track occlusion/reappear stats
            seen_abs = False
            is_reap = False
            for ti in range(1, t_len):
                valid_tot_frames += 1
                if present_arr[ti] == 0:
                    valid_abs_frames += 1
                    seen_abs = True
                elif seen_abs:
                    is_reap = True
            if is_reap:
                reap_clips += 1

            clips_data.append(
                {
                    "rgb": rgb_arr,
                    "masks_packed": pack_bitmasks(masks_u8),
                    "valid": valid_arr,
                    "present": present_arr,
                    "ignore_packed": clip_ign_p,
                    "meta": {
                        "clip_id": f"mots20:train:{vid}:w{win_idx:04d}:tr{tid}:f{f_seq[0]}:s{f_seq[-1]}",
                        "dataset": "mots20",
                        "split": "train",
                        "video": vid,
                        "recording_key": rkey,
                        "track_id": int(tid),
                        "frame_indices": [int(f) for f in f_seq],
                        "orig_h": orig_h,
                        "orig_w": orig_w,
                        "scale_mode": "resize_square",
                        "is_manual": True,
                        "has_ignore": clip_ign_p is not None,
                        "occlusion_supervision_valid": True,
                        "weight": 1.0,
                    },
                }
            )

    info = write_vos_shard(shard_dir, clips_data, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "vid": vid,
        "num_clips": info["num_clips"],
        "num_ignore_rows": info["num_ignore_rows"],
        "reap_clips": reap_clips,
        "valid_abs_frames": valid_abs_frames,
        "valid_tot_frames": valid_tot_frames,
        "dataset_counts": info["dataset_counts"],
    }


# ---------------------------------------------------------------------------
# Step 3: Pack `vKITTI2` (5 scenes × 3 diverse weather/angle variants, Camera_0)
# ---------------------------------------------------------------------------


def _worker_build_vkitti2_seq(job: dict[str, Any]) -> dict[str, Any]:
    """Stream one `(scene, variant)` of vKITTI2 (`Camera_0`) directly from tar into one shard."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    scene = str(job["scene"])
    variant = str(job["variant"])
    inst_tar = Path(job["inst_tar"])
    rgb_tar = Path(job["rgb_tar"])
    shard_dir = Path(job["shard_dir"])
    t_len = int(job["T"])
    height = int(job["H"])
    width = int(job["W"])
    target_windows = int(job["target_windows"])
    max_tracks_per_window = int(job["max_tracks_per_window"])
    min_prompt_pixels = int(job["min_prompt_pixels"])
    seed = int(job["seed"])
    dry_run = bool(job["dry_run"])

    rng = np.random.default_rng(seed)
    vid = f"{scene}_{variant}"
    inst_prefix = f"{scene}/{variant}/frames/instanceSegmentation/Camera_0/"
    rgb_prefix = f"{scene}/{variant}/frames/rgb/Camera_0/"

    # Pass 1: Read all Camera_0 instanceSegmentation PNGs for this (scene, variant) from tar (164 MB tar -> <0.3 s!)
    inst_by_frame: dict[int, np.ndarray] = {}
    orig_h = orig_w = 0
    with tarfile.open(inst_tar, "r") as tf:
        for mem in tf:
            if not mem.name.startswith(inst_prefix) or not mem.name.endswith(".png"):
                continue
            stem = Path(mem.name).stem  # instancegt_00000
            fidx = int(stem.rsplit("_", 1)[-1])
            buf = np.frombuffer(tf.extractfile(mem).read(), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if bgr is None or bgr.ndim != 3:
                continue
            if orig_h == 0:
                orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
            # Pack exact RGB color key (BGR -> RGB packed uint32, 0 == background)
            packed = (
                (bgr[:, :, 2].astype(np.int32) << 16)
                | (bgr[:, :, 1].astype(np.int32) << 8)
                | bgr[:, :, 0].astype(np.int32)
            )
            inst_by_frame[fidx] = packed

    all_frames = sorted(inst_by_frame.keys())
    n_frames = len(all_frames)
    if n_frames < t_len:
        raise RuntimeError(f"vkitti2 {vid}: only {n_frames} frames")

    # Build deterministic integer track_id (1..K) mapped 1-to-1 from exact RGB color keys
    min_raw_area = max(48, int(round(min_prompt_pixels * (orig_h * orig_w) / float(height * width))))
    color_to_tid: dict[int, int] = {}
    vis_tracks_per_pos: list[list[int]] = [[] for _ in range(n_frames)]
    per_pos_colors: list[list[tuple[int, int]]] = [[] for _ in range(n_frames)]

    for pos, fr in enumerate(all_frames):
        packed = inst_by_frame[fr]
        nz = packed[packed != 0]
        if nz.size == 0:
            continue
        uniq, cnts = np.unique(nz, return_counts=True)
        for col, cnt in zip(uniq.tolist(), cnts.tolist()):
            if cnt < min_raw_area:
                continue
            tid = color_to_tid.get(col)
            if tid is None:
                tid = len(color_to_tid) + 1
                color_to_tid[col] = tid
            vis_tracks_per_pos[pos].append(tid)
            per_pos_colors[pos].append((tid, col))

    tid_to_color = {tid: col for col, tid in color_to_tid.items()}
    track_presence: dict[int, list[bool]] = {tid: [False] * n_frames for tid in tid_to_color}
    for pos, tids in enumerate(vis_tracks_per_pos):
        for tid in tids:
            track_presence[tid][pos] = True

    windows = _plan_shared_multistride_windows(
        n_frames=n_frames,
        vis_tracks_per_pos=vis_tracks_per_pos,
        track_presence=track_presence,
        t_len=t_len,
        target_windows=target_windows,
        max_tracks_per_window=max_tracks_per_window,
        stride_choices=(1, 2, 3, 4, 6),
        reap_quota=max(6, target_windows // 3),
        rng=rng,
    )

    if dry_run:
        sample_seq, sample_tids = windows[0]
        f0 = all_frames[sample_seq[0]]
        col0 = tid_to_color[sample_tids[0]]
        px0 = int((inst_by_frame[f0] == col0).sum())
        return {
            "vid": vid,
            "n_frames": n_frames,
            "n_unique_colors": len(color_to_tid),
            "planned_windows": len(windows),
            "planned_clips": sum(len(ts) for _, ts in windows),
            "orig_hw": [orig_h, orig_w],
            "sample_mask0_px": px0,
        }

    # Pass 2: Stream ONLY needed RGB frames for this (scene, variant) from rgb.tar!
    needed_frames = {all_frames[p] for seq, _ in windows for p in seq}
    wanted_names = {f"{rgb_prefix}rgb_{fr:05d}.jpg": fr for fr in needed_frames}
    resized_rgb: dict[int, np.ndarray] = {}
    with tarfile.open(rgb_tar, "r") as tf:
        for mem in tf:
            fr = wanted_names.get(mem.name)
            if fr is None:
                continue
            buf = np.frombuffer(tf.extractfile(mem).read(), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to decode {mem.name} from {rgb_tar}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized_rgb[fr] = _resize_rgb(rgb, height, width)
            if len(resized_rgb) == len(wanted_names):
                break

    missing_rgb = needed_frames - set(resized_rgb.keys())
    if missing_rgb:
        raise FileNotFoundError(f"vkitti2 {vid}: missing {len(missing_rgb)} RGB frames (e.g. {sorted(missing_rgb)[:5]})")

    rkey = canonical_recording_key("vkitti2", vid)
    clips_data: list[dict[str, Any]] = []
    reap_clips = 0
    valid_abs_frames = 0
    valid_tot_frames = 0

    for win_idx, (pos_seq, tids) in enumerate(windows):
        f_seq = [all_frames[p] for p in pos_seq]
        rgb_arr = np.stack([resized_rgb[f] for f in f_seq], axis=0)  # (T, H, W, 3)

        for tid in tids:
            col = tid_to_color[tid]
            masks_u8 = np.zeros((t_len, height, width), dtype=np.uint8)
            valid_arr = np.ones((t_len,), dtype=np.uint8)
            present_arr = np.zeros((t_len,), dtype=np.uint8)

            for ti, fr in enumerate(f_seq):
                m_raw = inst_by_frame[fr] == col
                if bool(m_raw.any()):
                    m_res = _resize_mask_u8(m_raw, height, width)
                    masks_u8[ti] = m_res
                    if int(m_res.sum()) > 0:
                        present_arr[ti] = 1

            if int(masks_u8[0].sum()) < min_prompt_pixels:
                continue
            if int(present_arr[1:].sum()) < 1:
                continue

            seen_abs = False
            is_reap = False
            for ti in range(1, t_len):
                valid_tot_frames += 1
                if present_arr[ti] == 0:
                    valid_abs_frames += 1
                    seen_abs = True
                elif seen_abs:
                    is_reap = True
            if is_reap:
                reap_clips += 1

            clips_data.append(
                {
                    "rgb": rgb_arr,
                    "masks_packed": pack_bitmasks(masks_u8),
                    "valid": valid_arr,
                    "present": present_arr,
                    "ignore_packed": None,
                    "meta": {
                        "clip_id": f"vkitti2:train:{vid}:w{win_idx:04d}:tr{tid}:f{f_seq[0]}:s{f_seq[-1]}",
                        "dataset": "vkitti2",
                        "split": "train",
                        "video": vid,
                        "recording_key": rkey,
                        "track_id": int(tid),
                        "frame_indices": [int(f) for f in f_seq],
                        "orig_h": orig_h,
                        "orig_w": orig_w,
                        "scale_mode": "resize_square",
                        "is_manual": True,
                        "has_ignore": False,
                        "occlusion_supervision_valid": True,
                        "weight": 1.0,
                    },
                }
            )

    info = write_vos_shard(shard_dir, clips_data, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "vid": vid,
        "num_clips": info["num_clips"],
        "num_ignore_rows": info["num_ignore_rows"],
        "reap_clips": reap_clips,
        "valid_abs_frames": valid_abs_frames,
        "valid_tot_frames": valid_tot_frames,
        "dataset_counts": info["dataset_counts"],
    }


# ---------------------------------------------------------------------------
# Verification Suite (Zero-Leak, Zero-PVSG, SHA-256, Sibling RGB/IoU Check)
# ---------------------------------------------------------------------------


def verify_manifest_readback(
    manifest_path: Path,
    bl: dict[str, set[str]],
    eval_raw_vids: set[str],
) -> dict[str, Any]:
    """Full `VOSMemmapDataset(verify_sha256=True)` audit + bit-exact sibling & sample read-back."""
    from second_opt.vos.data import VOSMemmapDataset, unpack_bitmasks_np

    ds = VOSMemmapDataset(manifest_path, verify_sha256=True, eager_open_mmaps=False)
    ds_counts = ds.dataset_counts()

    # 1. Zero pvsg, zero forbidden, zero eval leakage across EVERY clip!
    mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
    croot = Path(mdata.get("cache_root", manifest_path.parent))
    n_leaks = 0
    n_forbidden = 0
    new_ds_groups: dict[tuple[str, str, str, tuple[int, ...]], list[tuple[int, int, int]]] = defaultdict(list)

    flat_idx = 0
    new_ds_indices: dict[str, list[int]] = defaultdict(list)
    for sh_i, sh in enumerate(mdata["shards"]):
        sp = Path(sh["path"])
        sdir = sp if sp.is_absolute() else (croot / sp)
        smeta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        for loc_i, c in enumerate(smeta["clips"]):
            dname = str(c["dataset"])
            vid = str(c.get("video", ""))
            cid = str(c.get("clip_id", ""))
            if dname.lower() == "pvsg" or is_forbidden_source(dname):
                n_forbidden += 1
            if is_clip_blocked_or_forbidden(dname, vid, cid, bl, eval_raw_vids):
                n_leaks += 1
            if dname in ("mots20", "vkitti2"):
                new_ds_indices[dname].append(flat_idx)
                pref = TR_SUFFIX_RE.sub("", cid)
                fidx = tuple(c.get("frame_indices") or ())
                new_ds_groups[(dname, vid, pref, fidx)].append((flat_idx, sh_i, int(c["track_id"])))
            flat_idx += 1

    if n_forbidden > 0 or n_leaks > 0:
        raise RuntimeError(f"AUDIT FAILED: n_forbidden={n_forbidden}, n_leaks={n_leaks}")

    # 2. Sample real clip decode checks via `ds[idx]` across mots20, vkitti2, and v0_nopvsg
    sample_ok = 0
    for dname in ("mots20", "vkitti2"):
        idxs = new_ds_indices[dname]
        if not idxs:
            raise RuntimeError(f"Missing clips for {dname}")
        step = max(1, len(idxs) // 16)
        for idx in idxs[::step][:16]:
            item = ds[idx]
            m_u8 = unpack_bitmasks_np(item["masks_packed"], width=ds.width)
            assert item["rgb"].shape == (ds.t_len, ds.height, ds.width, 3)
            assert int(m_u8[0].sum()) >= 8, f"Empty t=0 mask on {item['clip_id']}"
            assert int(item["valid"][0]) == 1
            sample_ok += 1

    # 3. Verify same-window sibling coverage, 100% bit-exact RGB match, and 0% IoU overlap on mots20 & vkitti2!
    sib_stats: dict[str, dict[str, Any]] = {}
    for dname in ("mots20", "vkitti2"):
        grps = [g for k, g in new_ds_groups.items() if k[0] == dname and len({x[2] for x in g}) >= 2]
        n_sib_clips = sum(len(g) for g in grps)
        tot_d = len(new_ds_indices[dname])
        rgb_exact = 0
        pairs_chk = 0
        hi_iou = 0
        for g in grps[:25]:
            it0 = ds[g[0][0]]
            m0 = unpack_bitmasks_np(it0["masks_packed"], width=ds.width)
            for oi, _, tid_o in g[1:]:
                if tid_o == g[0][2]:
                    continue
                ito = ds[oi]
                mo = unpack_bitmasks_np(ito["masks_packed"], width=ds.width)
                pairs_chk += 1
                if np.array_equal(it0["rgb"], ito["rgb"]):
                    rgb_exact += 1
                iou = int((m0 & mo).sum()) / max(1, int((m0 | mo).sum()))
                if iou > 0.05:
                    hi_iou += 1
        sib_stats[dname] = {
            "sib_clips": n_sib_clips,
            "total_clips": tot_d,
            "sib_pct": round(100.0 * n_sib_clips / max(1, tot_d), 2),
            "rgb_exact": f"{rgb_exact}/{pairs_chk}",
            "hi_iou_gt_0.05": f"{hi_iou}/{pairs_chk}",
        }
        if rgb_exact != pairs_chk or hi_iou != 0:
            raise RuntimeError(f"Sibling invariant failed for {dname}: {sib_stats[dname]}")

    return {
        "total_clips": len(ds),
        "num_shards": len(ds.shards),
        "manifest_sha256": ds.manifest_sha256,
        "dataset_counts": ds_counts,
        "n_forbidden": n_forbidden,
        "n_leaks": n_leaks,
        "sample_decodes_ok": sample_ok,
        "new_ds_sibling_audit": sib_stats,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build leak-free, zero-PVSG train_manifest_v8_clean.json")
    p.add_argument("--base-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
    p.add_argument("--out-memmap-dir", type=Path, default=DEFAULT_OUT_MEMMAP_DIR)
    p.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    p.add_argument("--blocklist", type=Path, default=DEFAULT_BLOCKLIST)
    p.add_argument("--mots20-zip", type=Path, default=DEFAULT_MOTS20_ZIP)
    p.add_argument("--mot17-train-dir", type=Path, default=DEFAULT_MOT17_TRAIN_DIR)
    p.add_argument("--vkitti2-dir", type=Path, default=DEFAULT_VKITTI2_DIR)
    p.add_argument("--mots20-windows-per-seq", type=int, default=60)
    p.add_argument("--mots20-max-tracks", type=int, default=4)
    p.add_argument("--vkitti2-windows-per-seq", type=int, default=26)
    p.add_argument("--vkitti2-max-tracks", type=int, default=3)
    p.add_argument("--min-prompt-pixels", type=int, default=16)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    bl, eval_raw_vids = build_strict_eval_blocklist(args.blocklist)
    print(
        f"[v8_clean] Strict eval blocklist loaded: {len(bl['recording_keys'])} rkeys, "
        f"{len(bl['exact_pairs'])} exact, {len(bl['non_numeric_basenames'])} basenames, "
        f"{len(eval_raw_vids)} raw eval vids."
    )

    if args.verify_only:
        print(f"[v8_clean] Running --verify-only full read-back audit on {args.out_manifest}...")
        audit = verify_manifest_readback(args.out_manifest, bl, eval_raw_vids)
        print("[v8_clean] AUDIT PASSED 100%:")
        print(json.dumps(audit, indent=2))
        print(f"[v8_clean] Verify wall time: {time.monotonic() - t0:.1f}s")
        return

    # Pre-check every MOTS20 and vKITTI2 sequence against strict blocklist BEFORE touching disk!
    for seq in MOTS20_SEQS:
        vid = f"MOTS20-{seq}"
        if is_clip_blocked_or_forbidden("mots20", vid, f"mots20:train:{vid}", bl, eval_raw_vids):
            raise RuntimeError(f"MOTS20 sequence blocked by eval blocklist: {vid}")
    for sc in VKITTI2_SCENES:
        for var in VKITTI2_VARIANTS:
            vid = f"{sc}_{var}"
            if is_clip_blocked_or_forbidden("vkitti2", vid, f"vkitti2:train:{vid}", bl, eval_raw_vids):
                raise RuntimeError(f"vKITTI2 sequence blocked by eval blocklist: {vid}")
    print("[v8_clean] Pre-flight compliance & leak check PASSED: 0/4 MOTS20 and 0/15 vKITTI2 sequences blocked.")

    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    base_root = Path(base.get("cache_root", args.base_manifest.parent))
    t_len = int(base["T"])
    height = int(base["H"])
    width = int(base["W"])
    assert (t_len, height, width) == (8, 512, 512), f"Unexpected base dims {(t_len, height, width)}"

    # Identify clean vs pvsg-bearing shards in base manifest
    clean_base_shards: list[dict[str, Any]] = []
    pvsg_strip_jobs: list[dict[str, Any]] = []
    total_base_pvsg = 0
    total_base_clean = 0

    for sh in base["shards"]:
        sp = Path(sh["path"])
        sdir = sp if sp.is_absolute() else (base_root / sp)
        smeta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        n_pvsg = sum(1 for c in smeta["clips"] if str(c.get("dataset", "")).lower() == "pvsg")
        if n_pvsg > 0:
            total_base_pvsg += n_pvsg
            total_base_clean += len(smeta["clips"]) - n_pvsg
            dst_sdir = args.out_memmap_dir / "v0_nopvsg" / sdir.name
            pvsg_strip_jobs.append(
                {
                    "src_dir": str(sdir),
                    "dst_dir": str(dst_sdir),
                    "T": t_len,
                    "H": height,
                    "W": width,
                }
            )
        else:
            total_base_clean += len(smeta["clips"])
            clean_base_shards.append(
                {
                    "path": str(sdir.resolve()),
                    "num_clips": int(smeta["num_clips"]),
                    "dataset_counts": dict(Counter(c["dataset"] for c in smeta["clips"])),
                }
            )

    print(
        f"[v8_clean] Base manifest audit: {len(base['shards'])} shards | "
        f"{len(clean_base_shards)} pure-clean (in-place) + {len(pvsg_strip_jobs)} pvsg-bearing "
        f"(stripping {total_base_pvsg} pvsg clips, preserving {total_base_clean} clean clips)."
    )

    # Plan MOTS20 jobs (4 seqs)
    mots_jobs: list[dict[str, Any]] = []
    for idx, seq in enumerate(MOTS20_SEQS):
        mots_jobs.append(
            {
                "seq": seq,
                "mots_zip": str(args.mots20_zip),
                "mot17_dir": str(args.mot17_train_dir),
                "shard_dir": str(args.out_memmap_dir / "mots20" / f"shard_{idx:04d}"),
                "T": t_len,
                "H": height,
                "W": width,
                "target_windows": args.mots20_windows_per_seq,
                "max_tracks_per_window": args.mots20_max_tracks,
                "min_prompt_pixels": args.min_prompt_pixels,
                "seed": args.seed + 100 + idx,
                "dry_run": args.dry_run,
            }
        )

    # Plan vKITTI2 jobs (5 scenes × 3 variants = 15 seqs)
    # Scale windows slightly by scene length (Scene01/20 have 426–837 fr & 82–127 tracks; Scene02/06/18 have 233–301 fr & 15–21 tracks)
    vk_scene_win_mult = {"Scene01": 1.35, "Scene02": 0.70, "Scene06": 0.70, "Scene18": 0.85, "Scene20": 1.55}
    vk_jobs: list[dict[str, Any]] = []
    vk_idx = 0
    for sc in VKITTI2_SCENES:
        for var in VKITTI2_VARIANTS:
            n_win = max(12, int(round(args.vkitti2_windows_per_seq * vk_scene_win_mult[sc])))
            vk_jobs.append(
                {
                    "scene": sc,
                    "variant": var,
                    "inst_tar": str(args.vkitti2_dir / "vkitti_2.0.3_instanceSegmentation.tar"),
                    "rgb_tar": str(args.vkitti2_dir / "vkitti_2.0.3_rgb.tar"),
                    "shard_dir": str(args.out_memmap_dir / "vkitti2" / f"shard_{vk_idx:04d}"),
                    "T": t_len,
                    "H": height,
                    "W": width,
                    "target_windows": n_win,
                    "max_tracks_per_window": args.vkitti2_max_tracks,
                    "min_prompt_pixels": args.min_prompt_pixels,
                    "seed": args.seed + 500 + vk_idx,
                    "dry_run": args.dry_run,
                }
            )
            vk_idx += 1

    ctx = mp.get_context("spawn")
    if args.dry_run:
        print("[v8_clean] Running DRY-RUN validation (0 shards written)...")
        with ProcessPoolExecutor(max_workers=min(args.workers, 15), mp_context=ctx) as ex:
            mots_res = list(ex.map(_worker_build_mots20_seq, mots_jobs))
            vk_res = list(ex.map(_worker_build_vkitti2_seq, vk_jobs))
        print("  MOTS20 dry-run:", json.dumps(mots_res, indent=2))
        print(f"  MOTS20 total planned clips: {sum(r['planned_clips'] for r in mots_res)}")
        print("  vKITTI2 dry-run (first 5):", json.dumps(vk_res[:5], indent=2))
        print(f"  vKITTI2 total planned clips: {sum(r['planned_clips'] for r in vk_res)}")
        print(f"[v8_clean] DRY-RUN PASSED cleanly in {time.monotonic() - t0:.1f}s!")
        return

    args.out_memmap_dir.mkdir(parents=True, exist_ok=True)
    new_shards: list[dict[str, Any]] = []

    # Execute Step 1 (strip pvsg), Step 2 (MOTS20), Step 3 (vKITTI2) in parallel spawn pools!
    print(f"[v8_clean] Step 1/3: Copying {len(pvsg_strip_jobs)} non-PVSG v0 shards ({args.workers} workers)...")
    t_s1 = time.monotonic()
    v0_clean_shards: list[dict[str, Any]] = []
    dropped_total = 0
    with ProcessPoolExecutor(max_workers=min(args.workers, 16), mp_context=ctx) as ex:
        futs = [ex.submit(_worker_strip_pvsg_shard, j) for j in pvsg_strip_jobs]
        for fut in as_completed(futs):
            res = fut.result()
            dropped_total += int(res["dropped_pvsg"])
            if res["num_clips"] > 0:
                v0_clean_shards.append(
                    {
                        "path": str(Path(res["dst_dir"]).resolve()),
                        "num_clips": int(res["num_clips"]),
                        "dataset_counts": res["dataset_counts"],
                    }
                )
    v0_clean_shards.sort(key=lambda x: x["path"])
    print(
        f"[v8_clean] Step 1/3 done in {time.monotonic() - t_s1:.1f}s: "
        f"stripped {dropped_total} pvsg clips, wrote {len(v0_clean_shards)} clean v0_nopvsg shards."
    )

    print(f"[v8_clean] Step 2/3: Packing 4 MOTS20 crowded pedestrian shards...")
    t_s2 = time.monotonic()
    mots_shards: list[dict[str, Any]] = []
    mots_stats = Counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, 4), mp_context=ctx) as ex:
        for res in ex.map(_worker_build_mots20_seq, mots_jobs):
            mots_stats["clips"] += res["num_clips"]
            mots_stats["reap"] += res["reap_clips"]
            mots_stats["abs_fr"] += res["valid_abs_frames"]
            mots_stats["tot_fr"] += res["valid_tot_frames"]
            mots_stats["ign_rows"] += res["num_ignore_rows"]
            mots_shards.append(
                {
                    "path": str(Path(res["shard_dir"]).resolve()),
                    "num_clips": int(res["num_clips"]),
                    "dataset_counts": res["dataset_counts"],
                }
            )
    print(
        f"[v8_clean] Step 2/3 done in {time.monotonic() - t_s2:.1f}s: "
        f"mots20={mots_stats['clips']} clips ({mots_stats['reap']} reap, "
        f"{mots_stats['abs_fr']}/{mots_stats['tot_fr']} valid absent fr, {mots_stats['ign_rows']} ignore rows)."
    )

    print(f"[v8_clean] Step 3/3: Packing 15 vKITTI2 weather/angle exact-occlusion shards ({min(args.workers, 15)} workers)...")
    t_s3 = time.monotonic()
    vk_shards: list[dict[str, Any]] = []
    vk_stats = Counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, 15), mp_context=ctx) as ex:
        for res in ex.map(_worker_build_vkitti2_seq, vk_jobs):
            vk_stats["clips"] += res["num_clips"]
            vk_stats["reap"] += res["reap_clips"]
            vk_stats["abs_fr"] += res["valid_abs_frames"]
            vk_stats["tot_fr"] += res["valid_tot_frames"]
            vk_shards.append(
                {
                    "path": str(Path(res["shard_dir"]).resolve()),
                    "num_clips": int(res["num_clips"]),
                    "dataset_counts": res["dataset_counts"],
                }
            )
    print(
        f"[v8_clean] Step 3/3 done in {time.monotonic() - t_s3:.1f}s: "
        f"vkitti2={vk_stats['clips']} clips ({vk_stats['reap']} reap, "
        f"{vk_stats['abs_fr']}/{vk_stats['tot_fr']} valid absent fr)."
    )

    all_shards = v0_clean_shards + clean_base_shards + mots_shards + vk_shards
    total_clips = sum(int(s["num_clips"]) for s in all_shards)
    ds_totals: Counter[str] = Counter()
    for s in all_shards:
        for k, v in s["dataset_counts"].items():
            ds_totals[k] += int(v)

    assert ds_totals.get("pvsg", 0) == 0, f"PVSG leaked into v8_clean: {ds_totals['pvsg']}"

    manifest = {
        "version": "v8_clean",
        "split": "train",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "T": t_len,
        "H": height,
        "W": width,
        "cache_root": str(args.out_memmap_dir.resolve()),
        "base_manifest": str(args.base_manifest.resolve()),
        "base_manifest_sha256": _sha256_file(args.base_manifest),
        "stripped_pvsg_clips": int(dropped_total),
        "new_sources": {
            "mots20": {
                "seqs": list(MOTS20_SEQS),
                "clips": int(mots_stats["clips"]),
                "reap_clips": int(mots_stats["reap"]),
                "valid_absent_frames": int(mots_stats["abs_fr"]),
                "valid_total_frames": int(mots_stats["tot_fr"]),
                "ignore_rows": int(mots_stats["ign_rows"]),
            },
            "vkitti2": {
                "scenes": list(VKITTI2_SCENES),
                "variants": list(VKITTI2_VARIANTS),
                "camera": "Camera_0",
                "clips": int(vk_stats["clips"]),
                "reap_clips": int(vk_stats["reap"]),
                "valid_absent_frames": int(vk_stats["abs_fr"]),
                "valid_total_frames": int(vk_stats["tot_fr"]),
            },
        },
        "num_shards": len(all_shards),
        "num_clips": int(total_clips),
        "dataset_counts": dict(sorted(ds_totals.items(), key=lambda kv: (-kv[1], kv[0]))),
        "shards": all_shards,
    }

    _atomic_write_json(args.out_manifest, manifest)
    sha = _sha256_file(args.out_manifest)
    sha_path = args.out_manifest.with_suffix(".sha256")
    _atomic_write_text(sha_path, f"{sha}  {args.out_manifest.name}\n")
    print(f"[v8_clean] Wrote {args.out_manifest} ({total_clips} clips, {len(all_shards)} shards) SHA-256={sha}")

    print("[v8_clean] Running full VOSMemmapDataset(verify_sha256=True) + sibling & leak read-back audit...")
    audit = verify_manifest_readback(args.out_manifest, bl, eval_raw_vids)
    print("[v8_clean] AUDIT PASSED 100%:")
    print(json.dumps(audit, indent=2))
    print(f"[v8_clean] Total wall time: {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
