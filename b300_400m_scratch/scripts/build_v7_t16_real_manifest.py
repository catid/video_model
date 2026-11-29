#!/usr/bin/env python3
"""Build leak-free, compliance-verified `train_manifest_v7_t16_real.json` (~12,000 native forward-only T=16 clips).

Addresses `#646` + `#674` Rule #1 + `#676` Item 5:
  - 100% NATIVE FORWARD-ONLY `T=16, H=512, W=512` clips (`frame_indices[0] < ... < frame_indices[15]`,
    zero reversed/ping-pong frames, zero short-clip tail padding!).
  - Zero `pvsg`, zero `ego4d`/`epic`/`ava`/`hacs`/`sam2` (strict compliance deny-list on every record).
  - Zero val/custom_val/test leaks (strict union of `val_blocklist.json` + `val_videos.json` +
    `custom_val_videos.json` + `test_videos.json`).
  - Covers ALL 9 requested sources with ~12,000 clips (~164 GB = 0.56% of free disk):
      Tier-1 true physical occlusion (`valid=1` on absent frames):
        * `sav` (~3,600), `lvos_v2` (~1,200 from 414 clean `raw/lvos_v2/train.zip` videos),
        * `mosev2` (~1,050), `lvvis` (~950), `burst` (~420), `davis2017` (~180)
      Tier-2 4K/tiny + 26-domain Custom breadth (`valid=0` on unobserved `train_v2` gaps):
        * `exp_4k_v1` (~900: `aot`, `fred`, `xsvid_v2`, `youtube_ugc_4k`, `imageomics_4k_drones`, etc.),
        * `synth_prototype_100_steered` + `synth_tabletop` (~260),
        * `train_v2` (~3,440 across non-Tier-1 custom domains: `vidor`, `bdd100k_mot`, `trackingnet`,
          `dancetrack`, `smartspaces`, `uco3d`, `openvid_hd`, `personpath22`, `objectron`, `droid`, etc.).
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
from collections import Counter, defaultdict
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
    _extract_train_clips_from_record,
    canonical_recording_key,
    is_blocked_by_val,
    is_forbidden_source,
    load_blocklist_sets,
    pack_bitmasks,
    record_blocklist_keys,
    write_vos_shard,
)
import sync_vos_dataset as svd  # noqa: E402

DEFAULT_VIDEO_DATA_ROOT = Path("/home/catid/video_data")
DEFAULT_UNIFIED_ROOT = DEFAULT_VIDEO_DATA_ROOT / "unified"
DEFAULT_LVOS_ZIP = DEFAULT_VIDEO_DATA_ROOT / "raw/lvos_v2/train.zip"
DEFAULT_AUTOLABEL_ROOT = REPO_ROOT / "data/autolabel_datasets/restored/dataset-2026.11.27.71"
DEFAULT_OUT_MEMMAP_DIR = DEFAULT_VIDEO_DATA_ROOT / "memmap_v7_t16_real"
DEFAULT_OUT_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v7_t16_real.json"
DEFAULT_BLOCKLIST = REPO_ROOT / "data/manifests/val_blocklist.json"

FROZEN_EVAL_MANIFESTS = (
    REPO_ROOT / "data/manifests/val_videos.json",
    REPO_ROOT / "data/manifests/custom_val_videos.json",
    REPO_ROOT / "data/manifests/test_videos.json",
)
FORBIDDEN_SUBSTR = ("ego4d", "epic", "ava", "hacs", "pvsg", "sam2")
TIER1_DATASETS = frozenset({"sav", "lvos_v2", "mosev2", "lvvis", "burst", "davis2017"})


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


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        os.nice(10)
    except OSError:
        pass
    cv2.setNumThreads(1)


def build_strict_eval_blocklist(blocklist_path: Path) -> tuple[dict[str, set[str]], set[str]]:
    """Load `val_blocklist.json` AND union every video/recording key from all 3 frozen eval manifests."""
    bl = load_blocklist_sets(blocklist_path)
    # Also ensure flight_scene_ids is loaded from val_blocklist.json
    raw_bl = json.loads(blocklist_path.read_text(encoding="utf-8"))
    bl["flight_scene_ids"] = set(str(x).lower() for x in raw_bl.get("flight_scene_ids", []))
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


def _is_forbidden_text(text: str) -> bool:
    low = text.lower()
    if is_forbidden_source(low):
        return True
    return any(tok in low for tok in FORBIDDEN_SUBSTR)


def _is_blocked_any(ds: str, vid: str, extra_text: str, bl: dict[str, set[str]], eval_raw_vids: set[str]) -> bool:
    if _is_forbidden_text(f"{ds} {vid} {extra_text}"):
        return True
    if vid and vid.strip().lower() in eval_raw_vids:
        return True
    if is_blocked_by_val(ds, vid, bl):
        return True
    if ds == "lvos_v2" and is_blocked_by_val("lvos", vid, bl):
        return True
    return False


def _is_strictly_forward_t(clip: dict[str, Any], t_len: int) -> bool:
    """Enforce native forward-only T-frame clip: f[0] < f[1] < ... < f[T-1] and non-empty valid t=0."""
    fidxs = clip["meta"].get("frame_indices") or []
    if len(fidxs) != t_len:
        return False
    for i in range(1, t_len):
        if int(fidxs[i]) <= int(fidxs[i - 1]):
            return False
    if int(clip["valid"][0]) != 1 or int(clip["present"][0]) != 1:
        return False
    return True


def _clip_occ_stats(clip: dict[str, Any], t_len: int) -> tuple[int, int, int]:
    """Return `(valid_prop_frames, valid_abs_frames, is_reappear_clip)`."""
    valid = clip["valid"]
    pres = clip["present"]
    vp = va = 0
    seen_a = False
    has_r = False
    for t in range(1, t_len):
        if int(valid[t]) == 0:
            continue
        vp += 1
        if int(pres[t]) == 0:
            va += 1
            seen_a = True
        elif seen_a:
            has_r = True
    return vp, va, (1 if has_r else 0)


def _scan_jsonl_spans(jsonl_path: Path) -> list[tuple[int, int]]:
    """Fast byte-offset scan of a JSONL file."""
    spans: list[tuple[int, int]] = []
    off = 0
    with jsonl_path.open("rb") as fh:
        for line in fh:
            n = len(line)
            if n > 2:
                spans.append((off, n))
            off += n
    return spans


# =============================================================================
# Worker 1: Unified Tier-1 Sources (sav, mosev2, lvvis, burst, davis2017)
# =============================================================================


def _worker_unified_shard(task: dict[str, Any]) -> dict[str, Any]:
    ds_name = str(task["dataset"])
    jsonl_path = Path(task["jsonl"])
    video_data_root = Path(task["video_data_root"])
    shard_dir = Path(task["shard_dir"])
    spans: list[tuple[int, int]] = task["spans"]
    clips_per_vid = int(task["clips_per_vid"])
    max_clips = int(task["max_clips"])
    t_len = int(task["t_len"])
    height = int(task["height"])
    width = int(task["width"])
    seed = int(task["seed"])
    bl = task["blocklist"]
    eval_raw_vids = task["eval_raw_vids"]

    clips: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    rej_blk = 0
    rej_short = 0
    vp_tot = va_tot = reap_tot = 0

    with open(jsonl_path, "rb", buffering=0) as fh:
        for i, (off, sz) in enumerate(spans):
            if len(clips) >= max_clips:
                break
            rec = json.loads(os.pread(fh.fileno(), sz, off))
            vid = str(rec.get("video", ""))
            media_str = json.dumps(rec.get("media", ""))
            if _is_blocked_any(ds_name, vid, media_str, bl, eval_raw_vids):
                rej_blk += 1
                continue
            # Require at least t_len labeled frames so native forward-only T=16 is guaranteed!
            lab = rec.get("labeled")
            if isinstance(lab, list) and len(lab) < t_len:
                rej_short += 1
                continue
            want = min(clips_per_vid, max_clips - len(clips))
            extracted = _extract_train_clips_from_record(
                rec,
                video_data_root=video_data_root,
                n_clips_target=want,
                t_len=t_len,
                height=height,
                width=width,
                seed=seed + i * 131,
                min_prompt_pixels=12,
                prefer_manual=True,
            )
            for c in extracted:
                if not _is_strictly_forward_t(c, t_len):
                    rej_short += 1
                    continue
                c["meta"]["release"] = f"v7_t16_unified_{ds_name}"
                c["meta"]["occlusion_supervision_valid"] = True
                cid = c["meta"]["clip_id"]
                if cid in seen_cids:
                    continue
                seen_cids.add(cid)
                vp, va, rp = _clip_occ_stats(c, t_len)
                vp_tot += vp
                va_tot += va
                reap_tot += rp
                clips.append(c)
                if len(clips) >= max_clips:
                    break

    if not clips:
        return {"shard_dir": None, "num_clips": 0, "dataset_counts": {}, "rej_blk": rej_blk, "rej_short": rej_short}

    info = write_vos_shard(shard_dir, clips, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "release": f"v7_t16_unified_{ds_name}",
        "num_clips": int(info["num_clips"]),
        "dataset_counts": info["dataset_counts"],
        "rej_blk": rej_blk,
        "rej_short": rej_short,
        "valid_prop": vp_tot,
        "valid_abs": va_tot,
        "reap_clips": reap_tot,
    }


# =============================================================================
# Worker 2: Raw LVOS_v2 train.zip (414 Clean Long Videos -> ~1,200 T=16 Clips)
# =============================================================================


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


def _sample_lvos_t16_gap_window(
    gap: tuple[int, int],
    present_flags: list[bool],
    t_len: int,
    rng: np.random.Generator,
) -> list[int] | None:
    """Strictly increasing forward-only `T=16` window straddling a real `1->0+->1` LVOS_v2 reappearance."""
    g_start, g_end = gap
    n = len(present_flags)
    gap_len = g_end - g_start
    n_abs_want = int(rng.integers(1, min(5, gap_len) + 1))
    stride = max(1, int(round(gap_len / float(n_abs_want))))
    n_pre = int(rng.integers(2, min(6, max(2, t_len - n_abs_want - 2)) + 1))
    # Pick visible start p0 before g_start with enough pre-gap frames
    start_lo = max(0, g_start - n_pre * stride)
    vis_pre = [p for p in range(start_lo, g_start) if present_flags[p]]
    if not vis_pre:
        vis_pre = [p for p in range(0, g_start) if present_flags[p]]
    if not vis_pre:
        return None
    p0 = vis_pre[0]
    if (n - p0) < t_len:
        # Slide p0 left to earliest visible frame leaving >= t_len frames
        cand_early = [p for p in range(0, min(g_start, n - t_len + 1)) if present_flags[p]]
        if not cand_early:
            return None
        p0 = cand_early[-1]

    # Pick strictly increasing frame positions from p0 spanning past g_end
    span_end = min(n - 1, max(p0 + t_len - 1, g_end + max(3, (t_len // 2) * stride)))
    if (span_end - p0 + 1) < t_len:
        return None
    idxs = np.round(np.linspace(p0, span_end, t_len)).astype(int).tolist()
    if len(set(idxs)) != t_len or not present_flags[idxs[0]]:
        return None
    # Verify real absence + reappearance inside this strictly forward window
    seen_a = False
    has_r = False
    for p in idxs[1:]:
        if not present_flags[p]:
            seen_a = True
        elif seen_a:
            has_r = True
            break
    return idxs if has_r else None


def _worker_lvos_t16_shard(task: dict[str, Any]) -> dict[str, Any]:
    zip_path_str = str(task["lvos_zip"])
    shard_dir = Path(task["shard_dir"])
    vid_entries: list[tuple[str, list[str], list[str], list[int], int]] = task["vid_entries"]
    t_len = int(task["t_len"])
    height = int(task["height"])
    width = int(task["width"])

    clips: list[dict[str, Any]] = []
    vp_tot = va_tot = reap_tot = 0

    with zipfile.ZipFile(zip_path_str, "r") as zf:
        for vid, jpg_names, png_names, obj_ids, seed in vid_entries:
            rng = np.random.default_rng(seed)
            jpg_by_stem = {Path(n).stem: n for n in jpg_names}
            png_by_stem = {Path(n).stem: n for n in png_names}
            common_stems = sorted(set(jpg_by_stem.keys()) & set(png_by_stem.keys()))
            if len(common_stems) < t_len:
                continue
            n_frames = len(common_stems)
            frame_ints = [int(s) if s.isdigit() else idx for idx, s in enumerate(common_stems)]

            present_by_obj: dict[int, list[bool]] = {oid: [False] * n_frames for oid in obj_ids}
            orig_h = orig_w = 0
            for f_i, stem in enumerate(common_stems):
                arr = np.asarray(Image.open(io.BytesIO(zf.read(png_by_stem[stem]))))
                if orig_h == 0:
                    orig_h, orig_w = int(arr.shape[0]), int(arr.shape[1])
                bc = np.bincount(arr.ravel(), minlength=max(obj_ids) + 1)
                for oid in obj_ids:
                    if int(bc[oid]) >= 8:
                        present_by_obj[oid][f_i] = True

            clip_plans: list[tuple[int, str, list[int]]] = []
            needed_pos: set[int] = set()
            for oid in obj_ids:
                pflags = present_by_obj[oid]
                vis_pos = [i for i, v in enumerate(pflags) if v]
                if len(vis_pos) < 2:
                    continue
                first_v = vis_pos[0]
                if (n_frames - first_v) < t_len:
                    continue
                seen_sigs: set[tuple[int, ...]] = set()

                def _add(tag: str, idxs: list[int] | None) -> bool:
                    if idxs is None or len(idxs) != t_len or len(set(idxs)) != t_len:
                        return False
                    if not all(idxs[k] > idxs[k - 1] for k in range(1, t_len)):
                        return False
                    if not pflags[idxs[0]]:
                        return False
                    sig = tuple(idxs)
                    if sig in seen_sigs:
                        return False
                    seen_sigs.add(sig)
                    clip_plans.append((oid, tag, idxs))
                    needed_pos.update(idxs)
                    return True

                # 1. Full-span uniform T=16 (long-horizon LVOS distribution!)
                _add("full16", np.round(np.linspace(first_v, n_frames - 1, t_len)).astype(int).tolist())

                # 2. Real disappear->reappear focused T=16 window (if any gap exists)
                gaps = _find_reappear_gaps(pflags)
                added_gap = False
                if gaps:
                    for gi in rng.permutation(len(gaps)).tolist():
                        w_g = _sample_lvos_t16_gap_window(gaps[gi], pflags, t_len, rng)
                        if _add("reap16", w_g):
                            added_gap = True
                            break

                # 3. Medium-stride forward T=16 window (span 24..96 labeled frames) from a random visible frame
                elig = [p for p in vis_pos if (n_frames - p) >= t_len]
                if elig and (not added_gap or len(elig) >= 40):
                    s0 = int(elig[int(rng.integers(0, len(elig)))])
                    rem = n_frames - s0
                    hi = min(96, rem - 1)
                    lo = min(max(t_len - 1, 24), hi)
                    span = int(rng.integers(lo, hi + 1)) if hi > lo else hi
                    _add("med16", np.round(np.linspace(s0, s0 + span, t_len)).astype(int).tolist())

            if not clip_plans:
                continue

            rgb_cache: dict[int, np.ndarray] = {}
            png_cache: dict[int, np.ndarray] = {}
            for pos in sorted(needed_pos):
                stem = common_stems[pos]
                raw_jpg = zf.read(jpg_by_stem[stem])
                bgr = cv2.imdecode(np.frombuffer(raw_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.asarray(Image.open(io.BytesIO(raw_jpg)).convert("RGB"), dtype=np.uint8)
                rgb_cache[pos] = _resize_rgb(rgb, height, width)
                png_cache[pos] = np.asarray(Image.open(io.BytesIO(zf.read(png_by_stem[stem]))))

            rkey = canonical_recording_key("lvos_v2", vid)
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
                if int(masks_u8[0].sum()) == 0:
                    continue
                f_idxs = [frame_ints[p] for p in pos_idxs]
                c = {
                    "rgb": rgb_arr,
                    "masks_packed": pack_bitmasks(masks_u8),
                    "valid": valid_arr,
                    "present": present_arr,
                    "ignore_packed": None,
                    "meta": {
                        "clip_id": f"lvos_v2:train_raw_t16:{vid}:tr{oid}:{tag}:f{f_idxs[0]}",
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
                        "release": "v7_t16_lvos_raw",
                    },
                }
                if not _is_strictly_forward_t(c, t_len):
                    continue
                vp, va, rp = _clip_occ_stats(c, t_len)
                vp_tot += vp
                va_tot += va
                reap_tot += rp
                clips.append(c)

    if not clips:
        return {"shard_dir": None, "num_clips": 0, "dataset_counts": {}}
    info = write_vos_shard(shard_dir, clips, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "release": "v7_t16_lvos_raw",
        "num_clips": int(info["num_clips"]),
        "dataset_counts": info["dataset_counts"],
        "valid_prop": vp_tot,
        "valid_abs": va_tot,
        "reap_clips": reap_tot,
    }


# =============================================================================
# Worker 3: Packaged Autolabel Releases (`exp_4k_v1`, `synth_*`, `train_v2`)
# =============================================================================


def _worker_packaged_shard(task: dict[str, Any]) -> dict[str, Any]:
    jsonl_path = Path(task["jsonl"])
    media_dir = Path(task["media_dir"])
    release_name = str(task["release_name"])
    shard_dir = Path(task["shard_dir"])
    spans: list[tuple[int, int]] = task["spans"]
    t_len = int(task["t_len"])
    height = int(task["height"])
    width = int(task["width"])
    max_tracks = int(task["max_tracks_per_clip"])
    max_clips = int(task["max_clips"])
    skip_datasets = set(task.get("skip_datasets") or ())
    bl = task["blocklist"]
    eval_raw_vids = task["eval_raw_vids"]

    clips: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    rej_blk = rej_short = decode_errs = 0
    vp_tot = va_tot = reap_tot = 0

    assert svd.common_reader is not None
    pool = svd.common_reader.PreadDatasetPool()
    try:
        with open(jsonl_path, "rb", buffering=0) as fh:
            for off, sz in spans:
                if len(clips) >= max_clips:
                    break
                rec = json.loads(os.pread(fh.fileno(), sz, off))
                ds = str(rec.get("dataset") or release_name)
                vid = str(rec.get("video") or rec.get("clip_id") or "")
                if ds in skip_datasets:
                    continue
                if svd._is_record_blocked(rec, release_name, bl) or _is_blocked_any(
                    ds, vid, str(rec.get("source", "")), bl, eval_raw_vids
                ):
                    rej_blk += 1
                    continue
                if int(rec.get("frames", 0)) < t_len:
                    rej_short += 1
                    continue
                try:
                    decoded = svd._decode_packaged_clip_candidate(
                        rec,
                        release_name=release_name,
                        media_dir=media_dir,
                        pool=pool,
                        t_len=t_len,
                        height=height,
                        width=width,
                        max_tracks_per_clip=max_tracks,
                        split_label="train",
                        min_prompt_pixels=12,
                    )
                    for c in decoded:
                        if not _is_strictly_forward_t(c, t_len):
                            rej_short += 1
                            continue
                        cid = c["meta"]["clip_id"]
                        if cid in seen_cids:
                            continue
                        seen_cids.add(cid)
                        vp, va, rp = _clip_occ_stats(c, t_len)
                        vp_tot += vp
                        va_tot += va
                        reap_tot += rp
                        clips.append(c)
                        if len(clips) >= max_clips:
                            break
                except Exception:
                    decode_errs += 1
    finally:
        pool.close()

    if not clips:
        return {
            "shard_dir": None,
            "num_clips": 0,
            "dataset_counts": {},
            "rej_blk": rej_blk,
            "rej_short": rej_short,
            "decode_errs": decode_errs,
        }
    info = write_vos_shard(shard_dir, clips, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "release": f"v7_t16_{release_name}",
        "num_clips": int(info["num_clips"]),
        "dataset_counts": info["dataset_counts"],
        "rej_blk": rej_blk,
        "rej_short": rej_short,
        "decode_errs": decode_errs,
        "valid_prop": vp_tot,
        "valid_abs": va_tot,
        "reap_clips": reap_tot,
    }


def _chunk_list(items: list[Any], n_chunks: int) -> list[list[Any]]:
    n_chunks = max(1, min(n_chunks, len(items)))
    out: list[list[Any]] = [[] for _ in range(n_chunks)]
    for i, it in enumerate(items):
        out[i % n_chunks].append(it)
    return [c for c in out if c]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free ~12,000-clip native forward-only T=16 train manifest")
    parser.add_argument("--out-memmap-dir", type=Path, default=DEFAULT_OUT_MEMMAP_DIR)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    parser.add_argument("--blocklist", type=Path, default=DEFAULT_BLOCKLIST)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=202611297)
    args = parser.parse_args()

    t0 = time.perf_counter()
    t_len, height, width = 16, 512, 512
    rng = np.random.default_rng(int(args.seed))

    print("[v7_t16] Loading strict eval blocklist (val_blocklist + 3 frozen eval manifests)...", flush=True)
    bl, eval_raw_vids = build_strict_eval_blocklist(args.blocklist)
    print(
        f"[v7_t16] Blocklist loaded: recording_keys={len(bl['recording_keys'])}, "
        f"exact_pairs={len(bl['exact_pairs'])}, basenames={len(bl['non_numeric_basenames'])}, "
        f"eval_raw_vids={len(eval_raw_vids)}",
        flush=True,
    )

    if args.out_memmap_dir.exists():
        shutil.rmtree(args.out_memmap_dir)
    args.out_memmap_dir.mkdir(parents=True, exist_ok=True)

    # Plan all shard jobs across the 3 worker types (all strictly shard-disjoint, zero RGB IPC!)
    shard_id = 0
    unified_jobs: list[dict[str, Any]] = []
    lvos_jobs: list[dict[str, Any]] = []
    packaged_jobs: list[dict[str, Any]] = []

    # --- A. Tier-1 Unified Real-Occlusion Sources (0 PVSG!) ---
    unified_specs = [
        # (dataset, target_clips, n_shards, clips_per_vid, sample_vids_cap)
        ("sav", 3600, 18, 2, 2400),
        ("mosev2", 1050, 5, 1, 2000),
        ("lvvis", 950, 5, 1, 1800),
        ("burst", 420, 2, 2, 329),
        ("davis2017", 180, 1, 3, 60),
    ]
    for ds_name, target_c, n_sh, cpv, vid_cap in unified_specs:
        jp = DEFAULT_UNIFIED_ROOT / ds_name / "train.jsonl"
        spans = _scan_jsonl_spans(jp)
        perm = rng.permutation(len(spans))
        take_n = min(len(spans), vid_cap)
        chosen_spans = [spans[int(i)] for i in perm[:take_n]]
        chunks = _chunk_list(chosen_spans, n_sh)
        per_sh_cap = (target_c + len(chunks) - 1) // len(chunks)
        for ch_i, ch in enumerate(chunks):
            unified_jobs.append(
                {
                    "dataset": ds_name,
                    "jsonl": str(jp),
                    "video_data_root": str(DEFAULT_VIDEO_DATA_ROOT),
                    "shard_dir": str(args.out_memmap_dir / f"shard_{shard_id:04d}"),
                    "spans": ch,
                    "clips_per_vid": cpv,
                    "max_clips": per_sh_cap,
                    "t_len": t_len,
                    "height": height,
                    "width": width,
                    "seed": int(args.seed) + shard_id * 1009,
                    "blocklist": bl,
                    "eval_raw_vids": eval_raw_vids,
                }
            )
            shard_id += 1

    # --- B. Raw LVOS_v2 train.zip (414 clean long videos -> ~1,200 T=16 clips across 6 shards) ---
    print(f"[v7_t16] Indexing {DEFAULT_LVOS_ZIP}...", flush=True)
    lvos_blocked: list[str] = []
    lvos_entries: list[tuple[str, list[str], list[str], list[int], int]] = []
    with zipfile.ZipFile(DEFAULT_LVOS_ZIP, "r") as zf:
        vmeta = json.loads(zf.read("train/meta.json"))["videos"]
        jpgs_by_v: dict[str, list[str]] = defaultdict(list)
        pngs_by_v: dict[str, list[str]] = defaultdict(list)
        for nm in zf.namelist():
            if nm.startswith("train/JPEGImages/") and nm.endswith(".jpg"):
                p = nm.split("/")
                if len(p) == 4:
                    jpgs_by_v[p[2]].append(nm)
            elif nm.startswith("train/Annotations/") and nm.endswith(".png"):
                p = nm.split("/")
                if len(p) == 4:
                    pngs_by_v[p[2]].append(nm)
        for idx, vid in enumerate(sorted(vmeta.keys())):
            if _is_blocked_any("lvos_v2", vid, "", bl, eval_raw_vids):
                lvos_blocked.append(vid)
                continue
            oids = sorted(int(k) for k in vmeta[vid].get("objects", {}).keys() if str(k).isdigit() and int(k) > 0)
            if oids and len(jpgs_by_v[vid]) >= t_len and len(pngs_by_v[vid]) >= t_len:
                lvos_entries.append((vid, jpgs_by_v[vid], pngs_by_v[vid], oids, int(args.seed) + idx * 773))
    print(f"[v7_t16] LVOS_v2 train.zip: {len(lvos_entries)} clean videos ({len(lvos_blocked)} blocked: {lvos_blocked})", flush=True)
    for ch in _chunk_list(lvos_entries, 6):
        lvos_jobs.append(
            {
                "lvos_zip": str(DEFAULT_LVOS_ZIP),
                "shard_dir": str(args.out_memmap_dir / f"shard_{shard_id:04d}"),
                "vid_entries": ch,
                "t_len": t_len,
                "height": height,
                "width": width,
            }
        )
        shard_id += 1

    # --- C. Packaged Autolabel Releases (`exp_4k_v1`, `synth_prototype_100_steered`, `synth_tabletop`, `train_v2`) ---
    rels = {r["name"]: r for r in svd.discover_incoming_packaged_releases([DEFAULT_AUTOLABEL_ROOT])}
    packaged_specs = [
        # (rel_name, target_clips, n_shards, max_tracks, sample_lines_cap, skip_datasets)
        ("exp_4k_v1", 1150, 4, 2, 565, set()),
        ("synth_prototype_100_steered", 260, 2, 3, 91, set()),
        ("synth_tabletop", 36, 1, 2, 18, set()),
        # For train_v2, skip the 6 Tier-1 datasets so Tier-1 provides 100% real-occlusion clips for them,
        # while train_v2 provides all ~20 remaining Custom domains (vidor, bdd100k_mot, trackingnet, dancetrack, etc.)!
        ("train_v2", 3440, 16, 1, 16000, set(TIER1_DATASETS)),
    ]
    for rname, target_c, n_sh, max_tr, line_cap, skip_ds in packaged_specs:
        rinfo = rels[rname]
        spans = _scan_jsonl_spans(rinfo["jsonl"])
        perm = rng.permutation(len(spans))
        take_n = min(len(spans), line_cap)
        chosen = [spans[int(i)] for i in perm[:take_n]]
        chunks = _chunk_list(chosen, n_sh)
        per_sh_cap = (target_c + len(chunks) - 1) // len(chunks)
        for ch in chunks:
            packaged_jobs.append(
                {
                    "release_name": rname,
                    "jsonl": str(rinfo["jsonl"]),
                    "media_dir": str(rinfo["media_dir"]),
                    "shard_dir": str(args.out_memmap_dir / f"shard_{shard_id:04d}"),
                    "spans": ch,
                    "t_len": t_len,
                    "height": height,
                    "width": width,
                    "max_tracks_per_clip": max_tr,
                    "max_clips": per_sh_cap,
                    "skip_datasets": sorted(skip_ds),
                    "blocklist": bl,
                    "eval_raw_vids": eval_raw_vids,
                }
            )
            shard_id += 1

    total_jobs = len(unified_jobs) + len(lvos_jobs) + len(packaged_jobs)
    print(
        f"[v7_t16] Dispatching {total_jobs} shard jobs "
        f"(unified={len(unified_jobs)}, lvos={len(lvos_jobs)}, packaged={len(packaged_jobs)}) "
        f"across {args.workers} CPU workers...",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=int(args.workers), initializer=_worker_init) as ex:
        futs = []
        for j in unified_jobs:
            futs.append(ex.submit(_worker_unified_shard, j))
        for j in lvos_jobs:
            futs.append(ex.submit(_worker_lvos_t16_shard, j))
        for j in packaged_jobs:
            futs.append(ex.submit(_worker_packaged_shard, j))
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 10 == 0 or done == total_jobs:
                n_so_far = sum(r.get("num_clips", 0) for r in results)
                print(
                    f"[v7_t16] Completed {done}/{total_jobs} shards | clips={n_so_far:,} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    # Sort shards deterministically by shard_dir name and assemble manifest
    valid_res = sorted([r for r in results if r.get("shard_dir") and r.get("num_clips", 0) > 0], key=lambda x: x["shard_dir"])
    manifest_shards: list[dict[str, Any]] = []
    ds_counts: Counter[str] = Counter()
    all_rkeys: set[str] = set()
    tot_clips = 0
    tot_vp = tot_va = tot_reap = 0

    for r in valid_res:
        sdir = Path(r["shard_dir"])
        rel_path = sdir.relative_to(args.out_memmap_dir)
        manifest_shards.append(
            {
                "path": str(rel_path),
                "release": str(r.get("release", "v7_t16_real")),
                "num_clips": int(r["num_clips"]),
                "dataset_counts": dict(sorted(r["dataset_counts"].items())),
            }
        )
        ds_counts.update(r["dataset_counts"])
        tot_clips += int(r["num_clips"])
        tot_vp += int(r.get("valid_prop", 0))
        tot_va += int(r.get("valid_abs", 0))
        tot_reap += int(r.get("reap_clips", 0))
        sm = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        for c in sm["clips"]:
            if c.get("recording_key"):
                all_rkeys.add(str(c["recording_key"]))

    assert ds_counts.get("pvsg", 0) == 0, f"Compliance failure: pvsg={ds_counts['pvsg']} != 0"

    out_manifest = {
        "format_version": 1,
        "version": "v7_t16_real",
        "parent_version": "v6b_lvos",
        "authoritative_release": True,
        "split": "train",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_root": str(args.out_memmap_dir.resolve()),
        "T": t_len,
        "H": height,
        "W": width,
        "native_forward_only": True,
        "num_clips": tot_clips,
        "num_unique_recording_keys": len(all_rkeys),
        "dataset_counts": dict(sorted(ds_counts.items())),
        "occlusion_stats": {
            "valid_prop_frames": tot_vp,
            "valid_absent_frames": tot_va,
            "valid_absent_rate": round(tot_va / max(1, tot_vp), 6),
            "reappear_clips": tot_reap,
            "reappear_clip_rate": round(tot_reap / max(1, tot_clips), 6),
        },
        "compliance": {
            "pvsg_clips": 0,
            "forbidden_tokens_checked": list(FORBIDDEN_SUBSTR),
            "lvos_blocked_videos": sorted(lvos_blocked),
            "eval_manifests_checked": [p.name for p in FROZEN_EVAL_MANIFESTS],
        },
        "shards": manifest_shards,
    }

    _atomic_write_json(args.out_manifest, out_manifest)
    out_sha = _sha256_file(args.out_manifest)
    sha_path = args.out_manifest.with_suffix(".sha256")
    sha_path.write_text(f"{out_sha}  {args.out_manifest.name}\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print("\n=== train_manifest_v7_t16_real.json BUILD COMPLETE ===", flush=True)
    print(f"  Manifest     : {args.out_manifest}", flush=True)
    print(f"  SHA-256      : {out_sha}", flush=True)
    print(f"  Total clips  : {tot_clips:,} across {len(manifest_shards)} shards ({len(all_rkeys):,} unique recording_keys)", flush=True)
    print(f"  Occlusion    : valid_abs={tot_va:,}/{tot_vp:,} ({tot_va/max(1,tot_vp)*100:.2f}%), reap_clips={tot_reap:,} ({tot_reap/max(1,tot_clips)*100:.1f}%)", flush=True)
    print(f"  Datasets ({len(ds_counts)}): {dict(ds_counts.most_common(15))}", flush=True)
    print(f"  Elapsed      : {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
