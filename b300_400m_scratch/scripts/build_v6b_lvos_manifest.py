#!/usr/bin/env python3
"""Build leak-free, compliance-verified `train_manifest_v6b_lvos.json` from `raw/lvos_v2/train.zip`.

Unpacks the 414 leak-free human-annotated `LVOS_v2` training videos (594 tracks, 174–2,279 frames)
directly from `/home/catid/video_data/raw/lvos_v2/train.zip` (zero loose extraction!) into ~2,200–2,400
multi-stride + real disappear->reappear `T=8, 512x512` VOS memmap clips under
`/home/catid/video_data/memmap_lvos_v2_train_t8/`, and merges cleanly onto
`data/manifests/train_manifest_v6_natocc.json` (`SHA 7fde4a37`) to create
`data/manifests/train_manifest_v6b_lvos.json` (+ `.sha256`).

Strictly CPU-only, 100% from-scratch compliant:
  - Filters against the UNION of `val_blocklist.json`, `val_videos.json`, `custom_val_videos.json`,
    and `test_videos.json` (recording keys, exact pairs, non-numeric basenames, raw video IDs).
  - Hard-rejects any forbidden source tokens (`ego4d`, `epic`, `ava`, `hacs`, `pvsg`, `sam2`).
  - Sets `valid=1` on ALL labeled frames (true physical occlusion supervision: `occlusion_supervision_valid=True`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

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

DEFAULT_LVOS_ZIP = Path("/home/catid/video_data/raw/lvos_v2/train.zip")
DEFAULT_OUT_MEMMAP_DIR = Path("/home/catid/video_data/memmap_lvos_v2_train_t8")
DEFAULT_BASE_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v6_natocc.json"
DEFAULT_OUT_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v6b_lvos.json"
DEFAULT_BLOCKLIST = REPO_ROOT / "data/manifests/val_blocklist.json"
FROZEN_EVAL_MANIFESTS = (
    REPO_ROOT / "data/manifests/val_videos.json",
    REPO_ROOT / "data/manifests/custom_val_videos.json",
    REPO_ROOT / "data/manifests/test_videos.json",
)
EXTRA_FORBIDDEN_SUBSTR = ("ego4d", "epic", "ava", "hacs", "pvsg", "sam2")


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
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_strict_eval_blocklist(blocklist_path: Path) -> tuple[dict[str, set[str]], set[str]]:
    """Load `val_blocklist.json` AND union every video/recording key from frozen val/custom/test manifests."""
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


def _is_lvos_video_blocked(vid: str, bl: dict[str, set[str]], eval_raw_vids: set[str]) -> bool:
    low = str(vid).strip().lower()
    if low in eval_raw_vids:
        return True
    if is_blocked_by_val("lvos_v2", vid, bl) or is_blocked_by_val("lvos", vid, bl):
        return True
    if is_forbidden_source(f"lvos_v2 {vid}") or any(tok in low for tok in EXTRA_FORBIDDEN_SUBSTR):
        return True
    return False


def _resize_rgb(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    oh, ow = rgb.shape[:2]
    if (oh, ow) == (height, width):
        return rgb
    interp = cv2.INTER_AREA if (width < ow or height < oh) else cv2.INTER_LINEAR
    return cv2.resize(rgb, (width, height), interpolation=interp)


def _resize_mask_u8(mask_bool: np.ndarray, height: int, width: int) -> np.ndarray:
    m_u8 = np.asarray(mask_bool, dtype=np.uint8)
    if m_u8.shape == (height, width):
        return m_u8
    m_f = cv2.resize(m_u8.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    m_r = (m_f >= 0.5).astype(np.uint8)
    if int(m_r.sum()) == 0 and int(m_u8.sum()) > 0:
        m_r = (m_f > 0.0).astype(np.uint8)
    return m_r


def _find_reappear_gaps(present_flags: list[bool]) -> list[tuple[int, int]]:
    """Return list of `(gap_start_pos, gap_end_pos_exclusive)` for genuine `1 -> 0+ -> 1` gaps."""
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


def _sample_gap_window(
    gap: tuple[int, int],
    present_flags: list[bool],
    t_len: int,
    rng: np.random.Generator,
) -> list[int] | None:
    """Build a `T=8` window straddling a genuine `1 -> 0+ -> 1` disappearance->reappearance episode."""
    g_start, g_end = gap
    n = len(present_flags)
    gap_len = g_end - g_start
    # Target 1..3 absent frames inside the 8-frame clip, with t=0 visible before gap and >=1 visible after gap!
    n_abs_want = int(rng.integers(1, min(4, gap_len) + 1))
    stride = max(1, int(round(gap_len / float(n_abs_want))))
    # Place 1..3 visible pre-gap frames (guaranteed t=0 visible)
    n_pre = int(rng.integers(1, min(3, max(1, t_len - n_abs_want - 1)) + 1))
    # Search for a valid visible start position before g_start
    start_cand = max(0, g_start - n_pre * stride)
    # Snap start_cand to a visible frame <= g_start - 1
    vis_pre = [p for p in range(max(0, start_cand - stride), g_start) if present_flags[p]]
    if not vis_pre:
        vis_pre = [p for p in range(0, g_start) if present_flags[p]]
    if not vis_pre:
        return None
    p0 = vis_pre[0]
    # Build window: t=0 at p0, then stride across gap into post-gap visible frames
    chosen = [p0]
    # Pick exact absent indices inside [g_start, g_end)
    abs_picks = np.round(np.linspace(g_start, g_end - 1, n_abs_want)).astype(int).tolist()
    # Pre-gap intermediate frames (between p0 and g_start)
    n_mid_pre = max(0, n_pre - 1)
    if n_mid_pre > 0 and (g_start - 1) > p0:
        pre_picks = np.round(np.linspace(p0 + 1, g_start - 1, n_mid_pre)).astype(int).tolist()
    else:
        pre_picks = []
    # Post-gap frames starting at g_end (guaranteed visible reappearance!)
    n_post = t_len - 1 - len(pre_picks) - len(abs_picks)
    if n_post < 1:
        # Trim pre_picks or abs_picks so >=1 post-gap visible frame is guaranteed
        while n_post < 1 and pre_picks:
            pre_picks.pop()
            n_post += 1
        while n_post < 1 and len(abs_picks) > 1:
            abs_picks.pop()
            n_post += 1
    if n_post < 1:
        return None
    post_end = min(n - 1, g_end + max(n_post - 1, (n_post - 1) * stride))
    post_picks = np.round(np.linspace(g_end, post_end, n_post)).astype(int).tolist()
    chosen = [p0] + pre_picks + abs_picks + post_picks
    # Ensure strictly non-decreasing length == t_len and t=0 visible and >=1 absent and >=1 post visible
    if len(chosen) != t_len:
        return None
    chosen = sorted(chosen)
    if not present_flags[chosen[0]]:
        return None
    has_abs = any(not present_flags[p] for p in chosen[1:])
    if not has_abs:
        return None
    # Verify at least one visible frame strictly after an absent frame
    seen_a = False
    has_reap = False
    for p in chosen[1:]:
        if not present_flags[p]:
            seen_a = True
        elif seen_a:
            has_reap = True
            break
    if not has_reap:
        return None
    return chosen


def _process_one_lvos_video(
    args_tuple: tuple[str, str, list[str], list[str], list[int], int, int, int, int],
) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
    """Worker: scan PNG presence lattice & decode ONLY needed JPEGs for one clean LVOS_v2 train video."""
    zip_path_str, vid, jpg_names, png_names, obj_ids, t_len, height, width, seed = args_tuple
    rng = np.random.default_rng(seed)

    # Map frame stem -> zip path so JPEG and PNG pair 1:1
    jpg_by_stem = {Path(n).stem: n for n in jpg_names}
    png_by_stem = {Path(n).stem: n for n in png_names}
    common_stems = sorted(set(jpg_by_stem.keys()) & set(png_by_stem.keys()))
    if len(common_stems) < t_len:
        return vid, [], {"skipped_short": 1}

    n_frames = len(common_stems)
    frame_ints = [int(s) if s.isdigit() else idx for idx, s in enumerate(common_stems)]

    # Pass 1: Fast palette-PNG scan to measure per-object presence (pixels >= 8) across ALL labeled frames
    present_by_obj: dict[int, list[bool]] = {oid: [False] * n_frames for oid in obj_ids}
    orig_h = orig_w = 0
    with zipfile.ZipFile(zip_path_str, "r") as zf:
        for f_i, stem in enumerate(common_stems):
            raw_png = zf.read(png_by_stem[stem])
            im = Image.open(io.BytesIO(raw_png))
            arr = np.asarray(im)
            if orig_h == 0:
                orig_h, orig_w = int(arr.shape[0]), int(arr.shape[1])
            # Fast bincount on uint8 palette indices
            bc = np.bincount(arr.ravel(), minlength=max(obj_ids) + 1)
            for oid in obj_ids:
                if int(bc[oid]) >= 8:
                    present_by_obj[oid][f_i] = True

        # Plan 4-5 diverse T=8 clips per valid track
        # Each plan: (oid, clip_tag, pos_indices)
        clip_plans: list[tuple[int, str, list[int]]] = []
        needed_pos: set[int] = set()
        reap_clips_planned = 0

        for oid in obj_ids:
            pflags = present_by_obj[oid]
            vis_positions = [i for i, v in enumerate(pflags) if v]
            if len(vis_positions) < 2:
                continue
            first_v = vis_positions[0]
            span_len = n_frames - first_v
            if span_len < t_len:
                continue

            seen_signatures: set[tuple[int, ...]] = set()

            def _try_add(tag: str, idxs: list[int] | None) -> bool:
                if idxs is None or len(idxs) != t_len:
                    return False
                if not pflags[idxs[0]]:
                    return False
                sig = tuple(idxs)
                if sig in seen_signatures:
                    return False
                seen_signatures.add(sig)
                clip_plans.append((oid, tag, idxs))
                needed_pos.update(idxs)
                return True

            # Clip 1: Full-span uniform (exact val_videos.json distribution!)
            full_idxs = np.round(np.linspace(first_v, n_frames - 1, t_len)).astype(int).tolist()
            _try_add("fullspan", full_idxs)

            # Clip 2 (and optional Clip 5): Real disappear->reappear episodes!
            gaps = _find_reappear_gaps(pflags)
            if gaps:
                order = rng.permutation(len(gaps)).tolist()
                added_gaps = 0
                max_gaps = 2 if (len(gaps) >= 2 and n_frames >= 220) else 1
                for gi in order:
                    if added_gaps >= max_gaps:
                        break
                    w_gap = _sample_gap_window(gaps[gi], pflags, t_len, rng)
                    if _try_add(f"reap{added_gaps}", w_gap):
                        added_gaps += 1
                        reap_clips_planned += 1

            # Clip 3: Medium-stride propagation (20..72 labeled frames) starting from a mid/early visible frame
            valid_med_starts = [p for p in vis_positions if (n_frames - p) >= 16]
            if valid_med_starts:
                s_med = int(valid_med_starts[int(rng.integers(0, len(valid_med_starts)))])
                rem = n_frames - s_med
                hi_m = min(75, rem - 1)
                lo_m = min(18, hi_m)
                span_med = int(rng.integers(lo_m, hi_m + 1)) if hi_m > lo_m else hi_m
                med_idxs = np.round(np.linspace(s_med, s_med + span_med, t_len)).astype(int).tolist()
                _try_add("med", med_idxs)

            # Clip 4: Short-stride crisp motion (8..24 labeled frames) from a distinct visible frame
            valid_sh_starts = [p for p in vis_positions if (n_frames - p) >= t_len]
            if valid_sh_starts:
                s_sh = int(valid_sh_starts[int(rng.integers(0, len(valid_sh_starts)))])
                rem = n_frames - s_sh
                hi_s = min(25, rem - 1)
                lo_s = min(t_len - 1, hi_s)
                span_sh = int(rng.integers(lo_s, hi_s + 1)) if hi_s > lo_s else hi_s
                sh_idxs = np.round(np.linspace(s_sh, s_sh + span_sh, t_len)).astype(int).tolist()
                _try_add("short", sh_idxs)

            # Fallback Clip 2b if no gaps existed: second distinct medium-stride window from another region
            if not gaps and len(valid_med_starts) >= 2:
                # Pick from the opposite half of the video
                half_idx = len(valid_med_starts) // 2
                s_alt = int(valid_med_starts[int(rng.integers(half_idx, len(valid_med_starts)))])
                rem = n_frames - s_alt
                hi_a = min(60, rem - 1)
                lo_a = min(14, hi_a)
                span_alt = int(rng.integers(lo_a, hi_a + 1)) if hi_a > lo_a else hi_a
                alt_idxs = np.round(np.linspace(s_alt, s_alt + span_alt, t_len)).astype(int).tolist()
                _try_add("med2", alt_idxs)

        if not clip_plans:
            return vid, [], {"skipped_empty": 1}

        # Pass 2: Decode ONLY the selected JPEG + PNG frames once per video!
        rgb_cache: dict[int, np.ndarray] = {}
        png_cache: dict[int, np.ndarray] = {}
        for pos in sorted(needed_pos):
            stem = common_stems[pos]
            raw_jpg = zf.read(jpg_by_stem[stem])
            bgr = cv2.imdecode(np.frombuffer(raw_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                im_j = Image.open(io.BytesIO(raw_jpg)).convert("RGB")
                rgb = np.asarray(im_j, dtype=np.uint8)
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb_cache[pos] = _resize_rgb(rgb, height, width)

            raw_png = zf.read(png_by_stem[stem])
            png_cache[pos] = np.asarray(Image.open(io.BytesIO(raw_png)))

    rkey = canonical_recording_key("lvos_v2", vid)
    out_clips: list[dict[str, Any]] = []
    n_abs_frames = 0
    n_prop_frames = 0
    n_reap_clips_actual = 0

    for oid, tag, pos_idxs in clip_plans:
        rgb_arr = np.empty((t_len, height, width, 3), dtype=np.uint8)
        masks_u8 = np.zeros((t_len, height, width), dtype=np.uint8)
        valid_arr = np.ones((t_len,), dtype=np.uint8)
        present_arr = np.zeros((t_len,), dtype=np.uint8)

        for t_i, pos in enumerate(pos_idxs):
            rgb_arr[t_i] = rgb_cache[pos]
            m_raw = png_cache[pos] == oid
            if bool(m_raw.any()):
                m_res = _resize_mask_u8(m_raw, height, width)
                masks_u8[t_i] = m_res
                if int(m_res.sum()) > 0:
                    present_arr[t_i] = 1

        # Strict non-empty t=0 prompt guard
        if int(masks_u8[0].sum()) == 0:
            continue

        # Track stats on t=1..T-1
        seen_a = False
        has_r = False
        for t_i in range(1, t_len):
            n_prop_frames += 1
            if present_arr[t_i] == 0:
                n_abs_frames += 1
                seen_a = True
            elif seen_a:
                has_r = True
        if has_r:
            n_reap_clips_actual += 1

        f_idxs = [frame_ints[p] for p in pos_idxs]
        out_clips.append(
            {
                "rgb": rgb_arr,
                "masks_packed": pack_bitmasks(masks_u8),
                "valid": valid_arr,
                "present": present_arr,
                "ignore_packed": None,
                "meta": {
                    "clip_id": f"lvos_v2:train_raw:{vid}:tr{oid}:{tag}:f{f_idxs[0]}",
                    "dataset": "lvos_v2",
                    "split": "train",
                    "video": vid,
                    "recording_key": rkey,
                    "track_id": int(oid),
                    "frame_indices": f_idxs,
                    "orig_h": orig_h,
                    "orig_w": orig_w,
                    "scale_mode": "resize_square",
                    "is_manual": True,
                    "has_ignore": False,
                    "occlusion_supervision_valid": True,
                    "weight": 1.0,
                    "release": "lvos_v2_train_raw_t8",
                },
            }
        )

    stats = {
        "clips": len(out_clips),
        "abs_frames": n_abs_frames,
        "prop_frames": n_prop_frames,
        "reap_clips": n_reap_clips_actual,
    }
    return vid, out_clips, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free train_manifest_v6b_lvos.json from raw/lvos_v2/train.zip")
    parser.add_argument("--lvos-zip", type=Path, default=DEFAULT_LVOS_ZIP)
    parser.add_argument("--out-memmap-dir", type=Path, default=DEFAULT_OUT_MEMMAP_DIR)
    parser.add_argument("--base-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    parser.add_argument("--blocklist", type=Path, default=DEFAULT_BLOCKLIST)
    parser.add_argument("--t-len", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--clips-per-shard", type=int, default=300)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[v6b_lvos] Loading strict eval blocklist ({args.blocklist} + 3 frozen eval manifests)...", flush=True)
    bl, eval_raw_vids = build_strict_eval_blocklist(args.blocklist)
    print(
        f"[v6b_lvos] Blocklist loaded: recording_keys={len(bl['recording_keys'])}, "
        f"exact_pairs={len(bl['exact_pairs'])}, basenames={len(bl['non_numeric_basenames'])}, "
        f"eval_raw_vids={len(eval_raw_vids)}",
        flush=True,
    )

    # Inspect train.zip once on main thread to index per-video JPEG/PNG paths
    print(f"[v6b_lvos] Indexing {args.lvos_zip}...", flush=True)
    with zipfile.ZipFile(args.lvos_zip, "r") as zf:
        meta_raw = json.loads(zf.read("train/meta.json"))
        videos_meta = meta_raw["videos"]
        jpgs_by_vid: dict[str, list[str]] = {}
        pngs_by_vid: dict[str, list[str]] = {}
        for name in zf.namelist():
            if name.startswith("train/JPEGImages/") and name.endswith(".jpg"):
                parts = name.split("/")
                if len(parts) == 4:
                    jpgs_by_vid.setdefault(parts[2], []).append(name)
            elif name.startswith("train/Annotations/") and name.endswith(".png"):
                parts = name.split("/")
                if len(parts) == 4:
                    pngs_by_vid.setdefault(parts[2], []).append(name)

    tasks: list[tuple[str, str, list[str], list[str], list[int], int, int, int, int]] = []
    blocked_vids: list[str] = []
    for idx, vid in enumerate(sorted(videos_meta.keys())):
        if _is_lvos_video_blocked(vid, bl, eval_raw_vids):
            blocked_vids.append(vid)
            continue
        objs = videos_meta[vid].get("objects", {})
        obj_ids = sorted(int(k) for k in objs.keys() if str(k).isdigit() and int(k) > 0)
        if not obj_ids:
            continue
        jlist = jpgs_by_vid.get(vid, [])
        plist = pngs_by_vid.get(vid, [])
        if len(jlist) < args.t_len or len(plist) < args.t_len:
            continue
        tasks.append(
            (
                str(args.lvos_zip),
                vid,
                jlist,
                plist,
                obj_ids,
                int(args.t_len),
                int(args.img_size),
                int(args.img_size),
                int(args.seed) + idx * 997,
            )
        )

    print(
        f"[v6b_lvos] Videos indexed: total={len(videos_meta)}, blocked/excluded={len(blocked_vids)} "
        f"({blocked_vids}), clean_tasks={len(tasks)} -> launching {args.workers} CPU workers...",
        flush=True,
    )

    if args.out_memmap_dir.exists():
        shutil.rmtree(args.out_memmap_dir)
    args.out_memmap_dir.mkdir(parents=True, exist_ok=True)

    # Collect clips in deterministic video order and write shards incrementally to keep RAM lean!
    results_by_vid: dict[str, tuple[list[dict[str, Any]], dict[str, int]]] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_process_one_lvos_video, t) for t in tasks]
        for fut in as_completed(futs):
            vid, clips, st = fut.result()
            results_by_vid[vid] = (clips, st)
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(
                    f"[v6b_lvos] Decoded {done}/{len(tasks)} clean videos ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    # Deterministic flush into ~300-clip memmap shards
    new_shard_entries: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    shard_idx = 0
    tot_new_clips = 0
    tot_abs_frames = 0
    tot_prop_frames = 0
    tot_reap_clips = 0
    new_rkeys: set[str] = set()
    new_clip_ids: set[str] = set()

    def _flush_shard(items: list[dict[str, Any]], s_i: int) -> dict[str, Any]:
        sdir = args.out_memmap_dir / f"shard_{s_i:04d}"
        info = write_vos_shard(sdir, items, t_len=int(args.t_len), height=int(args.img_size), width=int(args.img_size))
        return {
            "path": str(sdir.resolve()),
            "release": "lvos_v2_train_raw_t8",
            "num_clips": int(info["num_clips"]),
            "dataset_counts": info["dataset_counts"],
        }

    for t in tasks:
        vid = t[1]
        clips, st = results_by_vid[vid]
        tot_abs_frames += st.get("abs_frames", 0)
        tot_prop_frames += st.get("prop_frames", 0)
        tot_reap_clips += st.get("reap_clips", 0)
        for c in clips:
            cid = c["meta"]["clip_id"]
            rk = c["meta"]["recording_key"]
            assert cid not in new_clip_ids, f"Duplicate clip_id: {cid}"
            assert not _is_lvos_video_blocked(vid, bl, eval_raw_vids), f"Leak detected: {vid}"
            new_clip_ids.add(cid)
            new_rkeys.add(rk)
            buf.append(c)
            tot_new_clips += 1
            if len(buf) >= int(args.clips_per_shard):
                new_shard_entries.append(_flush_shard(buf, shard_idx))
                shard_idx += 1
                buf = []
    if buf:
        new_shard_entries.append(_flush_shard(buf, shard_idx))
        shard_idx += 1

    # Merge onto train_manifest_v6_natocc.json (strictly preserving all 270 existing shards!)
    base_sha = _sha256_file(args.base_manifest)
    base_data = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    assert int(base_data["T"]) == int(args.t_len)
    assert int(base_data["H"]) == int(args.img_size)
    assert int(base_data["W"]) == int(args.img_size)

    merged_counts = Counter(base_data["dataset_counts"])
    merged_counts["lvos_v2"] += tot_new_clips

    # Count exact unique recording_keys across merged shards
    base_rkeys: set[str] = set()
    croot = Path(base_data["cache_root"])
    for sh in base_data["shards"]:
        sp = Path(sh["path"])
        sdir = sp if sp.is_absolute() else (croot / sp)
        sm = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        for c in sm["clips"]:
            rk = str(c.get("recording_key", ""))
            if rk:
                base_rkeys.add(rk)
    all_rkeys = base_rkeys | new_rkeys

    source_manifests = dict(base_data.get("source_manifests", {}))
    source_manifests["train_manifest_v6_natocc"] = {
        "sha256": base_sha,
        "num_clips": int(base_data["num_clips"]),
        "num_shards": len(base_data["shards"]),
    }
    source_manifests["lvos_v2_train_raw_t8"] = {
        "source_zip": str(args.lvos_zip),
        "memmap_dir": str(args.out_memmap_dir.resolve()),
        "clean_videos": len(tasks),
        "blocked_videos": sorted(blocked_vids),
        "num_clips": tot_new_clips,
        "num_shards": len(new_shard_entries),
        "occlusion_supervision_valid": True,
        "absent_prop_frames": tot_abs_frames,
        "total_prop_frames": tot_prop_frames,
        "absent_prop_rate": round(tot_abs_frames / max(1, tot_prop_frames), 6),
        "reappear_clips": tot_reap_clips,
        "reappear_clip_rate": round(tot_reap_clips / max(1, tot_new_clips), 6),
    }

    out_manifest = {
        "format_version": int(base_data.get("format_version", 1)),
        "version": "v6b_lvos",
        "parent_version": str(base_data.get("version", "v6_natocc")),
        "authoritative_release": True,
        "split": "train",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_root": str(base_data["cache_root"]),
        "T": int(args.t_len),
        "H": int(args.img_size),
        "W": int(args.img_size),
        "num_clips": int(base_data["num_clips"]) + tot_new_clips,
        "num_unique_recording_keys": len(all_rkeys),
        "dataset_counts": dict(sorted(merged_counts.items())),
        "source_manifests": source_manifests,
        "shards": list(base_data["shards"]) + new_shard_entries,
    }

    _atomic_write_json(args.out_manifest, out_manifest)
    out_sha = _sha256_file(args.out_manifest)
    sha_path = args.out_manifest.with_suffix(".sha256")
    sha_path.write_text(f"{out_sha}  {args.out_manifest.name}\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print("\n=== BUILD COMPLETE ===", flush=True)
    print(f"  Out manifest : {args.out_manifest}", flush=True)
    print(f"  SHA-256      : {out_sha}", flush=True)
    print(f"  Total clips  : {out_manifest['num_clips']} (base {base_data['num_clips']} + {tot_new_clips} new lvos_v2)", flush=True)
    print(f"  Total shards : {len(out_manifest['shards'])} ({len(base_data['shards'])} base + {len(new_shard_entries)} new)", flush=True)
    print(f"  lvos_v2 total: {merged_counts['lvos_v2']} (was {base_data['dataset_counts'].get('lvos_v2', 0)})", flush=True)
    print(
        f"  New lvos_v2  : {tot_new_clips} clips across {len(tasks)} clean vids ({len(blocked_vids)} blocked), "
        f"abs_fr={tot_abs_frames}/{tot_prop_frames} ({tot_abs_frames/max(1,tot_prop_frames)*100:.2f}%), "
        f"reap_clips={tot_reap_clips} ({tot_reap_clips/max(1,tot_new_clips)*100:.1f}%)",
        flush=True,
    )
    print(f"  Elapsed      : {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
