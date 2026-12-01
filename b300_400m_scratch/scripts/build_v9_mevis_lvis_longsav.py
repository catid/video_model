#!/usr/bin/env python3
"""Build leak-free, zero-PVSG `train_manifest_v9_mevis_lvis_longsav.json` (+ `.sha256`) on CPU.

Executes our Gen 9 data blueprint (`docs/gen9_mevis_lvis_ready_plan.md` +
`docs/gen9_sav_longstride_and_b1_aug_spec.md`) strictly on CPU (`CUDA_VISIBLE_DEVICES=""`,
`16` `spawn` workers, `OMP_NUM_THREADS=1`, `cv2.setNumThreads(1)`) without mutating any
existing shard or locked manifest:

  1. **Stage 1 — Classical 4-Feature Perceptual Dedup Firewall on `raw/mevisv2/train`:**
     100% from-scratch DSP descriptors (`dHash` 64-bit, `pHash` 63-bit DCT, `t16` 768-D
     zero-mean unit-L2 RGB, `hsv` 128-bin `8x4x4` hist; ZERO neural weights!) against the
     full eval bank (`val_videos`, `custom_val_videos`, `test_videos`,
     `mosev2/val_first_frame`, `mose/valid`, `mevisv2/{valid,valid_u}`). Writes audit report
     to `docs/mevisv2_firewall_report.json` and verifies live eval leak `6aafe54040d5` is
     quarantined. Tags surviving videos `mevis_unique` vs `mevis_mose_reann`.
  2. **Stage 2 — Pack Clean `mevisv2` (`~4,800` clips -> `memmap_v9_mevis_lvis_t8/mevisv2`):**
     Direct `os.pread` from `JPEGImages.tar` (zero loose extraction!), 85% monotonic
     Multi-Stride `{1..4}` + 15% full-video long-span (`s >= 5`) + real disappear->reappear
     episodes, shared non-overlapping (`IoU <= 0.05`) sibling windows (`~98%+` `L_dist`).
  3. **Stage 3 — Pack Hole-Free `lvis_pseudo` (`3,000`) + `coco_pseudo` (`1,000`):**
     Strictly `train2017` images (`0` `val2017`, `0` `lvis_val`, `0` duplicate base images),
     Hermite-eased continuous camera trajectory + 60% cross-image sweeping occluder
     (`35%` partial / `25%` full disappear->reappear on `t=3..4`), `2` non-overlapping
     siblings per shared window (`100%` `rgb_exact` `L_dist`!).
  4. **Stage 4 — Pack `12,000` Clean Long-Stride `sav_long` (`memmap_v9_sav_long_t8/sav_long`):**
     Strict blocklist filtering of `50,583` local `SA-V` train MP4s -> `50,215` clean videos
     (prioritizing `34,336` unseen clean videos + manual tracks 3:1), 4-tier long-stride
     quota (`15%` `56..96+` full-video `linspace`, `30%` `40..52`, `30%` `28..36`,
     `25%` `16..24`), single-pass sequential PyAV decode amortized across `2-3` non-overlapping
     (`IoU <= 0.05`) sibling tracks (`~98%` `L_dist`, `100%` `occlusion_supervision_valid`).
  5. **Stage 5 — Atomic Merge onto `train_manifest_v8_clean.json` & Full Integrity Audit:**
     Writes `data/manifests/train_manifest_v9_mevis_lvis_longsav.json` (+ `.sha256`),
     verifies `VOSMemmapDataset(verify_sha256=True)`, `n_forbidden=0`, `n_leaks=0`,
     `pvsg=0`, `100%` `rgb_exact` / `0%` `IoU > 0.05` siblings, and 9/9 locked manifest SHAs!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import tarfile
import time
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

from build_v8_extra_tracks import (  # noqa: E402
    _atomic_write_json,
    _atomic_write_text,
    _find_reappear_gaps,
    _resize_mask_u8,
    _resize_rgb,
    _sha256_file,
    build_strict_eval_blocklist,
    is_clip_blocked_or_forbidden,
)
from build_vos_cache import (  # noqa: E402
    FLAG_CROWD,
    FLAG_GENERATED,
    _decode_rle_str,
    _labeled_frames,
    _read_unified_frames_rgb,
    canonical_recording_key,
    is_forbidden_source,
    pack_bitmasks,
    write_vos_shard,
)

# Paths
VIDEO_DATA_ROOT = Path("/home/catid/video_data")
DEFAULT_BASE_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v8_clean.json"
DEFAULT_OUT_MEVIS_LVIS_DIR = VIDEO_DATA_ROOT / "memmap_v9_mevis_lvis_t8"
DEFAULT_OUT_SAV_LONG_DIR = VIDEO_DATA_ROOT / "memmap_v9_sav_long_t8"
DEFAULT_OUT_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v9_mevis_lvis_longsav.json"
DEFAULT_FIREWALL_REPORT = REPO_ROOT / "docs/mevisv2_firewall_report.json"
DEFAULT_BLOCKLIST = REPO_ROOT / "data/manifests/val_blocklist.json"

MEVIS_RAW_ROOT = VIDEO_DATA_ROOT / "raw/mevisv2"
COCO_UNIFIED_ROOT = VIDEO_DATA_ROOT / "unified/coco"
COCO_TRAIN2017_DIR = VIDEO_DATA_ROOT / "extracted/coco/train2017"
MOSEV2_VAL_JSONL = VIDEO_DATA_ROOT / "unified/mosev2/val_first_frame.jsonl"
MOSE_VALID_DIR = VIDEO_DATA_ROOT / "extracted/mose/valid/JPEGImages"
MOSE_TRAIN_DIR = VIDEO_DATA_ROOT / "extracted/mose/train/JPEGImages"
SAV_UNIFIED_DIR = VIDEO_DATA_ROOT / "unified/sav"

FROZEN_EVAL_MANIFESTS = (
    REPO_ROOT / "data/manifests/val_videos.json",
    REPO_ROOT / "data/manifests/custom_val_videos.json",
    REPO_ROOT / "data/manifests/test_videos.json",
)
ALL_LOCKED_MANIFESTS = (
    REPO_ROOT / "data/manifests/val_videos.json",
    REPO_ROOT / "data/manifests/custom_val_videos.json",
    REPO_ROOT / "data/manifests/test_videos.json",
    REPO_ROOT / "data/manifests/train_manifest_v4.json",
    REPO_ROOT / "data/manifests/train_manifest_v5.json",
    REPO_ROOT / "data/manifests/train_manifest_v6_natocc.json",
    REPO_ROOT / "data/manifests/train_manifest_v6b_lvos.json",
    REPO_ROOT / "data/manifests/train_manifest_v7_t16_real.json",
    REPO_ROOT / "data/manifests/train_manifest_v8_clean.json",
)
TR_SUFFIX_RE = re.compile(r":tr\d+(?::.*)?$")
KNOWN_MEVIS_EVAL_LEAK_VID = "6aafe54040d5"

# Precomputed 8-bit popcount LUT for fast uint64 Hamming distance
_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_BIT_WEIGHTS_64 = (np.uint64(1) << np.arange(64, dtype=np.uint64))
_BIT_WEIGHTS_63 = (np.uint64(1) << np.arange(63, dtype=np.uint64))


def _set_single_thread_env() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)


# ---------------------------------------------------------------------------
# Stage 1: 100% Classical 4-Feature Perceptual Firewall (ZERO Neural Weights!)
# ---------------------------------------------------------------------------


def _compute_classical_sig(rgb: np.ndarray) -> tuple[np.uint64, np.uint64, np.ndarray, np.ndarray]:
    """Compute `(dHash_u64, pHash_u64, t16_f32[768], hsv_f32[128])` with pure OpenCV/NumPy."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # 1. dHash (64-bit) on square 9x8 INTER_AREA
    g9x8 = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    d_bits = (g9x8[:, 1:] > g9x8[:, :-1]).ravel()
    dh = np.uint64(int(np.sum(_BIT_WEIGHTS_64[d_bits], dtype=np.uint64)))

    # 2. pHash (63-bit DCT AC) on square 32x32 INTER_AREA
    g32 = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    ac = cv2.dct(g32)[:8, :8].ravel()[1:]
    p_bits = ac > float(np.median(ac))
    ph = np.uint64(int(np.sum(_BIT_WEIGHTS_63[p_bits], dtype=np.uint64)))

    # 3. t16 (768-D zero-mean unit-L2 RGB)
    t16 = cv2.resize(rgb, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t16 -= float(t16.mean())
    nrm = float(np.linalg.norm(t16))
    t16 /= max(nrm, 1e-6)

    # 4. hsv (128-bin 8x4x4 L1-normalized) on square 64x64 INTER_AREA
    s64 = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
    hsv_im = cv2.cvtColor(s64, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv_im], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel().astype(np.float32)
    hist /= max(float(hist.sum()), 1e-6)
    return dh, ph, t16, hist


def _hamming_u64_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact pairwise popcount matrix `(len(a), len(b))` for `uint64` arrays."""
    xor = np.bitwise_xor(a[:, None], b[None, :])  # (M, N) uint64
    xor_bytes = xor.view(np.uint8).reshape(a.shape[0], b.shape[0], 8)
    return _POPCNT_LUT[xor_bytes].sum(axis=-1, dtype=np.uint8)


def _index_mevis_tar(tar_path: Path) -> dict[str, list[tuple[str, int, int]]]:
    """Single-pass scan of `JPEGImages.tar` returning `vid -> sorted[(stem, offset, size)]`."""
    by_vid: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name
            if not name.endswith(".jpg"):
                continue
            parts = name.split("/")
            if len(parts) < 2:
                continue
            vid = parts[-2]
            stem = parts[-1][:-4]
            by_vid[vid].append((stem, int(member.offset_data), int(member.size)))
    for vid in by_vid:
        by_vid[vid].sort(key=lambda x: x[0])
    return dict(by_vid)


def _worker_sig_memmap_shard(job: tuple[str, str, int, int, int]) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _set_single_thread_env()
    src_tag, shard_dir_str, t_len, height, width = job
    sdir = Path(shard_dir_str)
    smeta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    clips = smeta["clips"]
    n = len(clips)
    rgb_mm = np.memmap(sdir / "rgb.bin", dtype=np.uint8, mode="r", shape=(n, t_len, height, width, 3))

    meta_out: list[tuple[str, str]] = []
    dhs: list[np.uint64] = []
    phs: list[np.uint64] = []
    t16s: list[np.ndarray] = []
    hsvs: list[np.ndarray] = []

    for i, c in enumerate(clips):
        ds = str(c.get("dataset", ""))
        vid = str(c.get("video", c.get("recording_key", f"clip{i}")))
        ekey = f"{src_tag}:{ds}:{vid}"
        arr = rgb_mm[i]
        for ti in range(t_len):
            dh, ph, t16, hsv = _compute_classical_sig(arr[ti])
            meta_out.append((src_tag, ekey))
            dhs.append(dh)
            phs.append(ph)
            t16s.append(t16)
            hsvs.append(hsv)

    return (
        meta_out,
        np.asarray(dhs, dtype=np.uint64),
        np.asarray(phs, dtype=np.uint64),
        np.stack(t16s, axis=0) if t16s else np.empty((0, 768), dtype=np.float32),
        np.stack(hsvs, axis=0) if hsvs else np.empty((0, 128), dtype=np.float32),
    )


def _worker_sig_jpeg_list(job: tuple[str, list[tuple[str, str]]]) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _set_single_thread_env()
    src_tag, items = job
    meta_out: list[tuple[str, str]] = []
    dhs: list[np.uint64] = []
    phs: list[np.uint64] = []
    t16s: list[np.ndarray] = []
    hsvs: list[np.ndarray] = []
    for ekey, fpath in items:
        bgr = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dh, ph, t16, hsv = _compute_classical_sig(rgb)
        meta_out.append((src_tag, ekey))
        dhs.append(dh)
        phs.append(ph)
        t16s.append(t16)
        hsvs.append(hsv)
    return (
        meta_out,
        np.asarray(dhs, dtype=np.uint64),
        np.asarray(phs, dtype=np.uint64),
        np.stack(t16s, axis=0) if t16s else np.empty((0, 768), dtype=np.float32),
        np.stack(hsvs, axis=0) if hsvs else np.empty((0, 128), dtype=np.float32),
    )


def _worker_sig_tar_chunk(
    job: tuple[str, str, list[tuple[str, list[tuple[str, int, int]]]], int, bool],
) -> tuple[list[tuple[str, int, bool]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream K uniform frames per video via `os.pread` from `JPEGImages.tar` (+ optional H-flip)."""
    _set_single_thread_env()
    src_tag, tar_path_str, vid_items, k_frames, include_hflip = job
    meta_out: list[tuple[str, int, bool]] = []
    dhs: list[np.uint64] = []
    phs: list[np.uint64] = []
    t16s: list[np.ndarray] = []
    hsvs: list[np.ndarray] = []

    fd = os.open(tar_path_str, os.O_RDONLY)
    try:
        for vid, flist in vid_items:
            nf = len(flist)
            if nf == 0:
                continue
            k_eff = min(k_frames, nf)
            picks = np.unique(np.round(np.linspace(0, nf - 1, k_eff)).astype(int)).tolist()
            for slot_i, p in enumerate(picks):
                _, off, sz = flist[p]
                raw = os.pread(fd, sz, off)
                buf = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                dh, ph, t16, hsv = _compute_classical_sig(rgb)
                meta_out.append((vid, slot_i, False))
                dhs.append(dh)
                phs.append(ph)
                t16s.append(t16)
                hsvs.append(hsv)
                if include_hflip:
                    rgb_f = cv2.flip(rgb, 1)
                    dhf, phf, t16f, hsvf = _compute_classical_sig(rgb_f)
                    meta_out.append((vid, slot_i, True))
                    dhs.append(dhf)
                    phs.append(phf)
                    t16s.append(t16f)
                    hsvs.append(hsvf)
    finally:
        os.close(fd)

    return (
        meta_out,
        np.asarray(dhs, dtype=np.uint64),
        np.asarray(phs, dtype=np.uint64),
        np.stack(t16s, axis=0) if t16s else np.empty((0, 768), dtype=np.float32),
        np.stack(hsvs, axis=0) if hsvs else np.empty((0, 128), dtype=np.float32),
    )


def run_classical_mevis_firewall(
    train_tar_index: dict[str, list[tuple[str, int, int]]],
    *,
    workers: int,
    report_path: Path,
) -> tuple[set[str], set[str], set[str], dict[str, Any]]:
    """Run the 100% classical 4-feature firewall & MOSE-train diversity tagging.

    Returns `(quarantined_vids, mevis_unique_vids, mevis_mose_reann_vids, report_dict)`.
    """
    t0 = time.monotonic()
    ctx = mp.get_context("spawn")

    # 1. Build Eval Bank jobs across ALL frozen eval splits + mosev2/val + mose/valid + mevisv2/{valid,valid_u}
    memmap_jobs: list[tuple[str, str, int, int, int]] = []
    for mpath in FROZEN_EVAL_MANIFESTS:
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        croot = Path(mdata.get("cache_root", mpath.parent))
        tag = mpath.stem
        for sh in mdata["shards"]:
            sp = Path(sh["path"])
            sdir = sp if sp.is_absolute() else (croot / sp)
            memmap_jobs.append((tag, str(sdir), int(mdata["T"]), int(mdata["H"]), int(mdata["W"])))

    jpeg_items_mosev2: list[tuple[str, str]] = []
    if MOSEV2_VAL_JSONL.is_file():
        with MOSEV2_VAL_JSONL.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                vid = str(r["video"])
                mdir = VIDEO_DATA_ROOT / r["media"]["dir"]
                if mdir.is_dir():
                    jpgs = sorted(p for p in mdir.iterdir() if p.suffix.lower() == ".jpg")
                    if jpgs:
                        picks = np.unique(np.round(np.linspace(0, len(jpgs) - 1, min(3, len(jpgs)))).astype(int))
                        for pi in picks:
                            jpeg_items_mosev2.append((f"mosev2_val:{vid}", str(jpgs[int(pi)])))

    jpeg_items_mose_val: list[tuple[str, str]] = []
    if MOSE_VALID_DIR.is_dir():
        for vdir in sorted(MOSE_VALID_DIR.iterdir()):
            if not vdir.is_dir():
                continue
            jpgs = sorted(p for p in vdir.iterdir() if p.suffix.lower() == ".jpg")
            if jpgs:
                picks = np.unique(np.round(np.linspace(0, len(jpgs) - 1, min(5, len(jpgs)))).astype(int))
                for pi in picks:
                    jpeg_items_mose_val.append((f"mose_valid:{vdir.name}", str(jpgs[int(pi)])))

    def _chunk_list(lst: list[Any], n_chunks: int) -> list[list[Any]]:
        if not lst:
            return []
        k = max(1, min(n_chunks, len(lst)))
        return [lst[i::k] for i in range(k)]

    eval_meta: list[tuple[str, str]] = []
    eval_dhs: list[np.ndarray] = []
    eval_phs: list[np.ndarray] = []
    eval_t16s: list[np.ndarray] = []
    eval_hsvs: list[np.ndarray] = []

    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for res in ex.map(_worker_sig_memmap_shard, memmap_jobs):
            eval_meta.extend(res[0])
            eval_dhs.append(res[1])
            eval_phs.append(res[2])
            eval_t16s.append(res[3])
            eval_hsvs.append(res[4])

        jpg_jobs = [("mosev2_val", ch) for ch in _chunk_list(jpeg_items_mosev2, workers)] + [
            ("mose_valid", ch) for ch in _chunk_list(jpeg_items_mose_val, workers)
        ]
        for res in ex.map(_worker_sig_jpeg_list, jpg_jobs):
            eval_meta.extend(res[0])
            eval_dhs.append(res[1])
            eval_phs.append(res[2])
            eval_t16s.append(res[3])
            eval_hsvs.append(res[4])

        # Internal MeViS v2 valid & valid_u tar frames (4 uniform frames/vid)
        for sp_name in ("valid", "valid_u"):
            tp = MEVIS_RAW_ROOT / sp_name / "JPEGImages.tar"
            if not tp.is_file():
                continue
            idx_sp = _index_mevis_tar(tp)
            chunks = _chunk_list(sorted(idx_sp.items()), max(1, workers // 2))
            tjobs = [(f"mevis_{sp_name}", str(tp), ch, 4, False) for ch in chunks]
            for res in ex.map(_worker_sig_tar_chunk, tjobs):
                for vid_s, _, _ in res[0]:
                    eval_meta.append((f"mevis_{sp_name}", f"mevis_{sp_name}:{vid_s}"))
                eval_dhs.append(res[1])
                eval_phs.append(res[2])
                eval_t16s.append(res[3])
                eval_hsvs.append(res[4])

    B_dH = np.concatenate(eval_dhs, axis=0)
    B_pH = np.concatenate(eval_phs, axis=0)
    B_t16 = np.concatenate(eval_t16s, axis=0)
    B_hsv = np.concatenate(eval_hsvs, axis=0)
    eval_src_counts = Counter(s for s, _ in eval_meta)
    t_bank = time.monotonic() - t0
    print(
        f"[firewall] Eval bank built in {t_bank:.1f}s: {len(eval_meta):,} frames across {dict(eval_src_counts)}",
        flush=True,
    )

    # 2. Extract Query Signatures on all 1,662 mevisv2/train videos (K=8 uniform frames + H-flip!)
    t_q0 = time.monotonic()
    train_tar_path = MEVIS_RAW_ROOT / "train/JPEGImages.tar"
    q_chunks = _chunk_list(sorted(train_tar_index.items()), workers)
    q_jobs = [("mevis_train", str(train_tar_path), ch, 8, True) for ch in q_chunks]
    q_meta: list[tuple[str, int, bool]] = []
    q_dhs: list[np.ndarray] = []
    q_phs: list[np.ndarray] = []
    q_t16s: list[np.ndarray] = []
    q_hsvs: list[np.ndarray] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for res in ex.map(_worker_sig_tar_chunk, q_jobs):
            q_meta.extend(res[0])
            q_dhs.append(res[1])
            q_phs.append(res[2])
            q_t16s.append(res[3])
            q_hsvs.append(res[4])

    Q_dH = np.concatenate(q_dhs, axis=0)
    Q_pH = np.concatenate(q_phs, axis=0)
    Q_t16 = np.concatenate(q_t16s, axis=0)
    Q_hsv = np.concatenate(q_hsvs, axis=0)
    print(
        f"[firewall] Query sigs extracted in {time.monotonic() - t_q0:.1f}s: "
        f"{len(q_meta):,} frames ({len(train_tar_index)} vids x 8 x 2 orig/hflip)",
        flush=True,
    )

    # 3. Exact 2-Tier Matching against Full Eval Bank
    t_m0 = time.monotonic()
    tier1_hits: dict[str, dict[str, Any]] = {}
    # vid -> eval_video_key -> set of distinct candidate frame slot indices passing Tier-2
    tier2_corrob: dict[str, dict[str, dict[int, tuple[float, int, int, float]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    # Track best match score for every video (for top-25 borderline survivor audit!)
    best_per_vid: dict[str, dict[str, Any]] = {}

    chunk_q = 512
    n_q = len(q_meta)
    for s in range(0, n_q, chunk_q):
        e = min(n_q, s + chunk_q)
        cos_mat = Q_t16[s:e] @ B_t16.T  # (chunk, n_eval) FP32 GEMM
        dh_mat = _hamming_u64_matrix(Q_dH[s:e], B_dH)  # (chunk, n_eval) uint8

        # Also record top-1 cos16 per query row for survivor audit
        top_b_idx = np.argmax(cos_mat, axis=1)
        for loc_i in range(e - s):
            gi = s + loc_i
            vid, slot_i, is_fl = q_meta[gi]
            bj = int(top_b_idx[loc_i])
            c_top = float(cos_mat[loc_i, bj])
            cur_best = best_per_vid.get(vid)
            if cur_best is None or c_top > cur_best["cos16"]:
                hsv_top = float(np.minimum(Q_hsv[gi], B_hsv[bj]).sum())
                dh_top = int(dh_mat[loc_i, bj])
                ph_top = int(Q_pH[gi] ^ B_pH[bj]).bit_count()
                best_per_vid[vid] = {
                    "video": vid,
                    "matched_eval_source": eval_meta[bj][0],
                    "matched_eval_video": eval_meta[bj][1],
                    "cos16": round(c_top, 4),
                    "dH": dh_top,
                    "pH": ph_top,
                    "hsv": round(hsv_top, 4),
                    "hflip": bool(is_fl),
                }

        # Candidate pairs passing Tier-1 or Tier-2 pre-screen
        cand_rows, cand_cols = np.where((cos_mat >= 0.76) | (dh_mat <= 14))
        for r_i, c_j in zip(cand_rows.tolist(), cand_cols.tolist()):
            gi = s + r_i
            vid, slot_i, is_fl = q_meta[gi]
            cos_v = float(cos_mat[r_i, c_j])
            dh_v = int(dh_mat[r_i, c_j])
            hsv_v = float(np.minimum(Q_hsv[gi], B_hsv[c_j]).sum())
            ph_v = int(Q_pH[gi] ^ B_pH[c_j]).bit_count()
            esrc, ekey = eval_meta[c_j]

            is_t1 = (
                (cos_v >= 0.86 and hsv_v >= 0.70)
                or (dh_v <= 10 and ph_v <= 12 and hsv_v >= 0.65)
                or (cos_v >= 0.93)
            )
            if is_t1:
                prev = tier1_hits.get(vid)
                if prev is None or cos_v > prev["cos16"]:
                    tier1_hits[vid] = {
                        "video": vid,
                        "tier": "tier1_single_frame",
                        "matched_eval_source": esrc,
                        "matched_eval_video": ekey,
                        "cos16": round(cos_v, 4),
                        "dH": dh_v,
                        "pH": ph_v,
                        "hsv": round(hsv_v, 4),
                        "hflip": bool(is_fl),
                    }
            elif (cos_v >= 0.76 and hsv_v >= 0.75) or (dh_v <= 14 and hsv_v >= 0.80):
                prev_slot = tier2_corrob[vid][ekey].get(slot_i)
                if prev_slot is None or cos_v > prev_slot[0]:
                    tier2_corrob[vid][ekey][slot_i] = (cos_v, dh_v, ph_v, hsv_v)

    quarantined_records: dict[str, dict[str, Any]] = dict(tier1_hits)
    for vid, by_eval in tier2_corrob.items():
        if vid in quarantined_records:
            continue
        best_t2: dict[str, Any] | None = None
        for ekey, slot_map in by_eval.items():
            if len(slot_map) >= 2:
                vals = list(slot_map.values())
                max_cos = max(v[0] for v in vals)
                min_dh = min(v[1] for v in vals)
                min_ph = min(v[2] for v in vals)
                max_hsv = max(v[3] for v in vals)
                if best_t2 is None or max_cos > best_t2["cos16"]:
                    best_t2 = {
                        "video": vid,
                        "tier": "tier2_multiframe_corrob",
                        "n_matching_slots": len(slot_map),
                        "matched_eval_source": ekey.split(":", 1)[0],
                        "matched_eval_video": ekey,
                        "cos16": round(max_cos, 4),
                        "dH": int(min_dh),
                        "pH": int(min_ph),
                        "hsv": round(max_hsv, 4),
                    }
        if best_t2 is not None:
            quarantined_records[vid] = best_t2

    quarantined_vids = set(quarantined_records.keys())
    if KNOWN_MEVIS_EVAL_LEAK_VID not in quarantined_vids:
        raise RuntimeError(
            f"FIREWALL CALIBRATION FAILURE: known eval leak {KNOWN_MEVIS_EVAL_LEAK_VID} was NOT quarantined!"
        )
    print(
        f"[firewall] Eval matching done in {time.monotonic() - t_m0:.1f}s: "
        f"quarantined={len(quarantined_vids)}/{len(train_tar_index)} "
        f"(known leak {KNOWN_MEVIS_EVAL_LEAK_VID} CAUGHT -> {quarantined_records[KNOWN_MEVIS_EVAL_LEAK_VID]['matched_eval_video']}!)",
        flush=True,
    )

    # 4. MOSE-Train Diversity Tagging on Surviving Clean Videos (mevis_unique vs mevis_mose_reann)
    surviving_vids = set(train_tar_index.keys()) - quarantined_vids
    mevis_mose_reann: set[str] = set()
    if MOSE_TRAIN_DIR.is_dir():
        t_mt0 = time.monotonic()
        mtr_items: list[tuple[str, str]] = []
        for vdir in sorted(MOSE_TRAIN_DIR.iterdir()):
            if not vdir.is_dir():
                continue
            jpgs = sorted(p for p in vdir.iterdir() if p.suffix.lower() == ".jpg")
            if jpgs:
                picks = np.unique(np.round(np.linspace(0, len(jpgs) - 1, min(3, len(jpgs)))).astype(int))
                for pi in picks:
                    mtr_items.append((vdir.name, str(jpgs[int(pi)])))
        mtr_t16s: list[np.ndarray] = []
        mtr_hsvs: list[np.ndarray] = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for res in ex.map(_worker_sig_jpeg_list, [("mose_train", ch) for ch in _chunk_list(mtr_items, workers)]):
                mtr_t16s.append(res[3])
                mtr_hsvs.append(res[4])
        M_t16 = np.concatenate(mtr_t16s, axis=0)
        M_hsv = np.concatenate(mtr_hsvs, axis=0)

        # Match surviving non-flipped query frames against M_t16
        surv_idx = [i for i, (v, _, fl) in enumerate(q_meta) if (v in surviving_vids and not fl)]
        for s in range(0, len(surv_idx), 512):
            sub_idx = surv_idx[s : s + 512]
            cos_m = Q_t16[sub_idx] @ M_t16.T
            rr, cc = np.where(cos_m >= 0.86)
            for ri, cj in zip(rr.tolist(), cc.tolist()):
                gi = sub_idx[ri]
                vid = q_meta[gi][0]
                if vid in mevis_mose_reann:
                    continue
                hsv_v = float(np.minimum(Q_hsv[gi], M_hsv[cj]).sum())
                if hsv_v >= 0.70 or float(cos_m[ri, cj]) >= 0.93:
                    mevis_mose_reann.add(vid)
        print(
            f"[firewall] MOSE-train diversity tagging done in {time.monotonic() - t_mt0:.1f}s: "
            f"mevis_unique={len(surviving_vids - mevis_mose_reann)}, mevis_mose_reann={len(mevis_mose_reann)}",
            flush=True,
        )

    mevis_unique = surviving_vids - mevis_mose_reann
    borderline_survivors = sorted(
        [best_per_vid[v] for v in surviving_vids if v in best_per_vid],
        key=lambda x: (-x["cos16"], x["dH"]),
    )[:25]

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "100% classical DSP 4-feature firewall (dHash-64 + pHash-63 + t16-768D + HSV-128D; ZERO pretrained neural weights)",
        "eval_bank_total_frames": len(eval_meta),
        "eval_bank_sources": dict(eval_src_counts),
        "mevis_train_total_videos": len(train_tar_index),
        "quarantined_count": len(quarantined_vids),
        "surviving_clean_count": len(surviving_vids),
        "mevis_unique_count": len(mevis_unique),
        "mevis_mose_reann_count": len(mevis_mose_reann),
        "known_eval_leak_verified_caught": KNOWN_MEVIS_EVAL_LEAK_VID,
        "known_eval_leak_match": quarantined_records[KNOWN_MEVIS_EVAL_LEAK_VID],
        "quarantined_by_eval_source": dict(Counter(r["matched_eval_source"] for r in quarantined_records.values())),
        "quarantined_by_tier": dict(Counter(r["tier"] for r in quarantined_records.values())),
        "quarantined_videos": sorted(quarantined_records.values(), key=lambda x: (-x["cos16"], x["video"])),
        "top_25_borderline_survivors": borderline_survivors,
        "wall_time_s": round(time.monotonic() - t0, 2),
    }
    _atomic_write_json(report_path, report)
    print(f"[firewall] Wrote audit report -> {report_path} (total {time.monotonic() - t0:.1f}s)", flush=True)
    return quarantined_vids, mevis_unique, mevis_mose_reann, report


# ---------------------------------------------------------------------------
# Stage 2: Pack Clean `mevisv2` (~4,800 Clips, Shared Non-Overlapping Siblings!)
# ---------------------------------------------------------------------------


def _select_non_overlapping_tracks(
    cand_masks_t0: dict[int, np.ndarray],
    ordered_tids: list[int],
    max_tracks: int,
    max_iou: float = 0.05,
) -> list[int]:
    """Greedily pick up to `max_tracks` tracks whose `t=0` masks have pairwise `IoU <= max_iou`."""
    chosen: list[int] = []
    chosen_masks: list[np.ndarray] = []
    for tid in ordered_tids:
        m = cand_masks_t0.get(tid)
        if m is None:
            continue
        ok = True
        for cm in chosen_masks:
            inter = int((m & cm).sum())
            if inter > 0:
                uni = int((m | cm).sum())
                if inter / max(1, uni) > max_iou:
                    ok = False
                    break
        if ok:
            chosen.append(tid)
            chosen_masks.append(m)
            if len(chosen) >= max_tracks:
                break
    return chosen


def _worker_build_mevis_shard(job: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread_env()
    tar_path = str(job["tar_path"])
    shard_dir = Path(job["shard_dir"])
    t_len = int(job["T"])
    height = int(job["H"])
    width = int(job["W"])
    min_prompt_px = int(job["min_prompt_pixels"])
    target_clips = int(job.get("target_clips", 10_000_000))
    rng = np.random.default_rng(int(job["seed"]))

    clips_data: list[dict[str, Any]] = []
    reap_clips = 0
    valid_abs_fr = 0
    valid_tot_fr = 0
    long_span_clips = 0

    fd = os.open(tar_path, os.O_RDONLY)
    try:
        for vspec in job["videos"]:
            if len(clips_data) >= target_clips:
                break
            vid = str(vspec["vid"])
            frames_meta: list[tuple[str, int, int]] = vspec["tar_frames"]
            # anno_map: obj_id -> list of (rle_dict or None) aligned 1:1 with meta frames
            obj_rles: dict[int, list[Any]] = vspec["obj_rles"]
            target_windows = int(vspec["target_windows"])
            max_tr_win = int(vspec["max_tracks_per_window"])
            is_unique = bool(vspec["is_unique"])
            nf = len(frames_meta)
            if nf < t_len or not obj_rles:
                continue

            # Build presence matrix without decoding RGB (fast RLE non-None / area check!)
            track_ids = sorted(obj_rles.keys())
            track_pres: dict[int, list[bool]] = {}
            vis_per_pos: list[list[int]] = [[] for _ in range(nf)]
            for oid in track_ids:
                rlist = obj_rles[oid]
                if len(rlist) != nf:
                    continue
                pf = [False] * nf
                for fi, rle in enumerate(rlist):
                    if rle is not None and isinstance(rle, dict) and rle.get("counts"):
                        pf[fi] = True
                        vis_per_pos[fi].append(oid)
                if sum(pf) >= 2:
                    track_pres[oid] = pf
            if not track_pres:
                continue

            # Plan windows: (a) genuine reappear gap windows, (b) 15% full-video long-span, (c) multi-stride {1..4}
            planned_seqs: list[tuple[list[int], bool]] = []
            used_sigs: set[tuple[int, ...]] = set()

            # (a) Reappear window if any track has a real 1 -> 0+ -> 1 gap
            reap_cands: list[tuple[int, tuple[int, int]]] = []
            for oid, pf in track_pres.items():
                for g in _find_reappear_gaps(pf):
                    if (g[1] - g[0]) >= 2:
                        reap_cands.append((oid, g))
            rng.shuffle(reap_cands)
            for oid, (gs, ge) in reap_cands[:4]:
                if len(planned_seqs) >= max(1, target_windows // 2):
                    break
                pf = track_pres[oid]
                # Try uniform stride straddling gap
                gap_len = ge - gs
                for s in (1, 2, 3, 4, 6, 8, 12):
                    if s * (t_len - 2) < gap_len + 1:
                        continue
                    p0 = gs - s
                    if p0 < 0 or not pf[p0] or p0 + (t_len - 1) * s >= nf:
                        continue
                    seq = [p0 + k * s for k in range(t_len)]
                    if tuple(seq) in used_sigs:
                        continue
                    if any(not pf[p] for p in seq[1:]) and pf[seq[-1]]:
                        planned_seqs.append((seq, s >= 5))
                        used_sigs.add(tuple(seq))
                        break

            # (b) Full-video uniform long-span window (`s_long >= 5`, ~15-20% of windows on long vids)
            if len(planned_seqs) < target_windows and nf >= 36 and float(rng.random()) < (0.35 if is_unique else 0.20):
                # Find earliest frame with >=2 tracks (or >=1)
                p0_cands = [i for i in range(0, max(1, nf // 5)) if len(vis_per_pos[i]) >= 2]
                if not p0_cands:
                    p0_cands = [i for i in range(0, max(1, nf // 4)) if len(vis_per_pos[i]) >= 1]
                if p0_cands:
                    p0 = int(p0_cands[int(rng.integers(0, len(p0_cands)))])
                    seq = np.round(np.linspace(p0, nf - 1, t_len)).astype(int).tolist()
                    if len(set(seq)) == t_len and tuple(seq) not in used_sigs:
                        planned_seqs.append((seq, True))
                        used_sigs.add(tuple(seq))

            # (c) Fill remaining quota with strictly monotonic multi-stride {1, 2, 3, 4} prioritizing >=2 siblings at p0
            attempts = 0
            while len(planned_seqs) < target_windows and attempts < 40:
                attempts += 1
                max_s = min(4, (nf - 1) // (t_len - 1))
                if max_s < 1:
                    break
                s = int(rng.integers(1, max_s + 1))
                max_p0 = nf - 1 - (t_len - 1) * s
                if max_p0 < 0:
                    continue
                multi_starts = [p for p in range(0, max_p0 + 1) if len(vis_per_pos[p]) >= 2]
                if multi_starts:
                    p0 = int(multi_starts[int(rng.integers(0, len(multi_starts)))])
                else:
                    any_starts = [p for p in range(0, max_p0 + 1) if len(vis_per_pos[p]) >= 1]
                    if not any_starts:
                        break
                    p0 = int(any_starts[int(rng.integers(0, len(any_starts)))])
                seq = [p0 + k * s for k in range(t_len)]
                if tuple(seq) not in used_sigs:
                    planned_seqs.append((seq, False))
                    used_sigs.add(tuple(seq))

            if not planned_seqs:
                continue

            # Decode ONLY needed frames for this video via os.pread
            needed_pos = sorted({p for seq, _ in planned_seqs for p in seq})
            rgb_cache: dict[int, np.ndarray] = {}
            orig_h = orig_w = 0
            ok_vid = True
            for p in needed_pos:
                _, off, sz = frames_meta[p]
                raw = os.pread(fd, sz, off)
                bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    ok_vid = False
                    break
                if orig_h == 0:
                    orig_h, orig_w = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb_cache[p] = _resize_rgb(rgb, height, width)
            if not ok_vid or orig_h == 0:
                continue

            rkey = canonical_recording_key("mevisv2", vid)
            for win_idx, (seq, is_long) in enumerate(planned_seqs):
                p0 = seq[0]
                cands = [oid for oid in vis_per_pos[p0] if oid in track_pres and sum(1 for p in seq if track_pres[oid][p]) >= 2]
                if not cands:
                    continue
                rng.shuffle(cands)
                # Decode full T-frame masks for candidate tracks and enforce non-overlapping sibling IoU <= 0.05
                cand_full_masks: dict[int, np.ndarray] = {}
                cand_t0_masks: dict[int, np.ndarray] = {}
                for oid in cands:
                    rlist = obj_rles[oid]
                    m_seq = np.zeros((t_len, height, width), dtype=np.uint8)
                    for ti, p in enumerate(seq):
                        rle = rlist[p]
                        if rle is not None and isinstance(rle, dict) and rle.get("counts"):
                            m_raw = mask_util.decode(rle)
                            if m_raw.ndim == 3:
                                m_raw = m_raw[:, :, 0]
                            m_seq[ti] = _resize_mask_u8(m_raw > 0, height, width)
                    if int(m_seq[0].sum()) >= min_prompt_px and int(m_seq[1:].sum()) > 0:
                        cand_full_masks[oid] = m_seq
                        cand_t0_masks[oid] = m_seq[0]

                if not cand_full_masks:
                    continue
                # Greedily select siblings whose ENTIRE T-frame mask unions have pairwise IoU <= 0.05
                selected_oids: list[int] = []
                for oid in cands:
                    if oid not in cand_full_masks:
                        continue
                    ms = cand_full_masks[oid]
                    ok_sib = True
                    for prev_oid in selected_oids:
                        pm = cand_full_masks[prev_oid]
                        inter = int((ms & pm).sum())
                        if inter > 0:
                            uni = int((ms | pm).sum())
                            if inter / max(1, uni) > 0.05:
                                ok_sib = False
                                break
                    if ok_sib:
                        selected_oids.append(oid)
                        if len(selected_oids) >= max_tr_win:
                            break
                if not selected_oids:
                    continue

                rgb_arr = np.stack([rgb_cache[p] for p in seq], axis=0)
                valid_arr = np.ones((t_len,), dtype=np.uint8)
                frame_ints = [int(frames_meta[p][0]) if frames_meta[p][0].isdigit() else int(p) for p in seq]

                for oid in selected_oids:
                    m_seq = cand_full_masks[oid]
                    pres_arr = (m_seq.reshape(t_len, -1).sum(axis=1) > 0).astype(np.uint8)
                    seen_a = False
                    is_reap = False
                    for ti in range(1, t_len):
                        valid_tot_fr += 1
                        if pres_arr[ti] == 0:
                            valid_abs_fr += 1
                            seen_a = True
                        elif seen_a:
                            is_reap = True
                    if is_reap:
                        reap_clips += 1
                    if is_long:
                        long_span_clips += 1

                    clips_data.append(
                        {
                            "rgb": rgb_arr,
                            "masks_packed": pack_bitmasks(m_seq),
                            "valid": valid_arr,
                            "present": pres_arr,
                            "ignore_packed": None,
                            "meta": {
                                "clip_id": f"mevisv2:train:{vid}:w{win_idx:04d}:tr{oid}:f{frame_ints[0]}:s{frame_ints[-1]}",
                                "dataset": "mevisv2",
                                "split": "train",
                                "video": vid,
                                "recording_key": rkey,
                                "track_id": int(oid),
                                "frame_indices": frame_ints,
                                "orig_h": int(orig_h),
                                "orig_w": int(orig_w),
                                "scale_mode": "resize_square",
                                "is_manual": True,
                                "has_ignore": False,
                                "occlusion_supervision_valid": True,
                                "mevis_unique": is_unique,
                                "weight": 1.0,
                            },
                        }
                    )
    finally:
        os.close(fd)

    if not clips_data:
        return {"shard_dir": str(shard_dir), "num_clips": 0, "dataset_counts": {}}
    info = write_vos_shard(shard_dir, clips_data, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "num_clips": info["num_clips"],
        "dataset_counts": info["dataset_counts"],
        "reap_clips": reap_clips,
        "long_span_clips": long_span_clips,
        "valid_abs_frames": valid_abs_fr,
        "valid_tot_frames": valid_tot_fr,
    }


# ---------------------------------------------------------------------------
# Stage 3: Hole-Free `lvis_pseudo` (3k) + `coco_pseudo` (1k) Pseudo-Videos
# ---------------------------------------------------------------------------


def _build_affine_2x3(
    cx_src: float,
    cy_src: float,
    scale: float,
    angle_deg: float,
    out_w: int,
    out_h: int,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> np.ndarray:
    """2x3 OpenCV affine matrix mapping source `(cx_src, cy_src)` to `(out_w/2 + shift_x, out_h/2 + shift_y)`."""
    rad = math.radians(angle_deg)
    ca = math.cos(rad) * scale
    sa = math.sin(rad) * scale
    ox = 0.5 * out_w + shift_x
    oy = 0.5 * out_h + shift_y
    tx = ox - (ca * cx_src - sa * cy_src)
    ty = oy - (sa * cx_src + ca * cy_src)
    return np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float32)


def _worker_build_pseudo_shard(job: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread_env()
    ds_name = str(job["dataset"])
    shard_dir = Path(job["shard_dir"])
    t_len = int(job["T"])
    height = int(job["H"])
    width = int(job["W"])
    min_prompt_px = int(job["min_prompt_pixels"])
    target_clips = int(job.get("target_clips", 10_000_000))
    rng = np.random.default_rng(int(job["seed"]))
    occluder_pool: list[dict[str, Any]] = job["occluder_pool"]

    clips_data: list[dict[str, Any]] = []
    reap_clips = 0
    partial_occ_clips = 0
    valid_abs_fr = 0
    valid_tot_fr = 0

    for w_idx, item in enumerate(job["items"]):
        if len(clips_data) >= target_clips:
            break
        img_id = str(item["video"])
        img_path = COCO_TRAIN2017_DIR / f"{img_id}.jpg"
        if not img_path.is_file():
            continue
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb_src = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        oh, ow = rgb_src.shape[:2]

        # Decode candidate object masks and pick 2 non-overlapping siblings
        cand_objs = list(item["objects"])
        rng.shuffle(cand_objs)
        decoded_objs: list[tuple[int, np.ndarray]] = []
        for obj in cand_objs:
            m = _decode_rle_str(obj["rle"], oh, ow)
            if int(m.sum()) < 128:
                continue
            ok = True
            for _, pm in decoded_objs:
                inter = int((m & pm).sum())
                if inter > 0 and (inter / max(1, int((m | pm).sum()))) > 0.05:
                    ok = False
                    break
            if ok:
                decoded_objs.append((int(obj["id"]), m))
                if len(decoded_objs) >= 2:
                    break
        if len(decoded_objs) < 2:
            continue

        # Layer 1: Smooth Hermite-eased continuous camera trajectory (zero border holes!)
        # Base scale ensures viewport sits comfortably inside source image
        base_fit = max(width / float(ow), height / float(oh))
        s0 = base_fit * float(rng.uniform(1.14, 1.32))
        r_s = float(rng.uniform(0.84, 1.22))
        # Ensure minimum scale across trajectory stays >= 1.04 * base_fit so zero black edges appear!
        s_end = max(base_fit * 1.05, s0 * r_s)
        r_s_eff = s_end / s0

        # Compute midpoint of the two siblings so both appear cleanly at t=0
        union_m = (decoded_objs[0][1] | decoded_objs[1][1])
        ys_u, xs_u = np.where(union_m > 0)
        cx0 = float(xs_u.mean()) if len(xs_u) else 0.5 * ow
        cy0 = float(ys_u.mean()) if len(ys_u) else 0.5 * oh
        # Clamp (cx0, cy0) so viewport fits inside image
        half_w0 = 0.5 * width / min(s0, s_end)
        half_h0 = 0.5 * height / min(s0, s_end)
        lo_x, hi_x = min(0.5 * ow, half_w0), max(0.5 * ow, ow - half_w0)
        lo_y, hi_y = min(0.5 * oh, half_h0), max(0.5 * oh, oh - half_h0)
        cx0 = float(np.clip(cx0, lo_x, hi_x))
        cy0 = float(np.clip(cy0, lo_y, hi_y))

        # Pan delta (clamped to <= 24 px/fr output displacement & inside image bounds)
        max_pan_x = min(0.5 * (hi_x - lo_x), (22.0 * (t_len - 1)) / max(s0, 1e-4))
        max_pan_y = min(0.5 * (hi_y - lo_y), (22.0 * (t_len - 1)) / max(s0, 1e-4))
        dx_tot = float(rng.uniform(-max_pan_x, max_pan_x))
        dy_tot = float(rng.uniform(-max_pan_y, max_pan_y))
        cx1 = float(np.clip(cx0 + dx_tot, lo_x, hi_x))
        cy1 = float(np.clip(cy0 + dy_tot, lo_y, hi_y))
        ang0 = float(rng.uniform(-3.0, 3.0))
        d_ang = float(rng.uniform(-5.0, 5.0))
        exp_drift = float(rng.uniform(-0.04, 0.04))

        rgb_arr = np.empty((t_len, height, width, 3), dtype=np.uint8)
        sib_masks = [np.zeros((t_len, height, width), dtype=np.uint8) for _ in range(2)]
        for ti in range(t_len):
            u = float(ti) / float(max(1, t_len - 1))
            # Smooth Hermite ease
            h_u = 3.0 * u * u - 2.0 * u * u * u
            st = s0 * math.exp(h_u * math.log(max(0.5, r_s_eff)))
            cxt = cx0 + h_u * (cx1 - cx0)
            cyt = cy0 + h_u * (cy1 - cy0)
            at = ang0 + h_u * d_ang
            M = _build_affine_2x3(cxt, cyt, st, at, width, height)
            f_w = cv2.warpAffine(rgb_src, M, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            if abs(exp_drift) > 1e-4:
                gain = 1.0 + exp_drift * (u - 0.5)
                f_w = np.clip(f_w.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
            rgb_arr[ti] = f_w
            for si in range(2):
                m_w = cv2.warpAffine(decoded_objs[si][1], M, (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                sib_masks[si][ti] = (m_w > 0).astype(np.uint8)

        # Require both siblings crisp & visible at t=0
        if int(sib_masks[0][0].sum()) < min_prompt_px or int(sib_masks[1][0].sum()) < min_prompt_px:
            continue

        # Layer 2: 60% Cross-Image Sweeping Real-Object Occluder (35% partial / 25% full disappear->reappear!)
        occ_roll = float(rng.random())
        if occ_roll < 0.60 and occluder_pool:
            is_full_occ = occ_roll < 0.25
            # Pick a donor from a strictly distinct image
            donor = None
            for _ in range(5):
                cand_d = occluder_pool[int(rng.integers(0, len(occluder_pool)))]
                if cand_d["video"] != img_id:
                    donor = cand_d
                    break
            if donor is not None:
                d_path = COCO_TRAIN2017_DIR / f"{donor['video']}.jpg"
                d_bgr = cv2.imread(str(d_path), cv2.IMREAD_COLOR) if d_path.is_file() else None
                if d_bgr is not None:
                    d_rgb = cv2.cvtColor(d_bgr, cv2.COLOR_BGR2RGB)
                    dh_o, dw_o = d_rgb.shape[:2]
                    d_m = _decode_rle_str(donor["rle"], dh_o, dw_o)
                    ys_d, xs_d = np.where(d_m > 0)
                    if len(ys_d) >= 128:
                        y0d, y1d = int(ys_d.min()), int(ys_d.max()) + 1
                        x0d, x1d = int(xs_d.min()), int(xs_d.max()) + 1
                        crop_rgb = d_rgb[y0d:y1d, x0d:x1d].astype(np.float32)
                        crop_m = d_m[y0d:y1d, x0d:x1d].astype(np.uint8)
                        # Mild luminance match (50% toward base frame luminance)
                        base_lum = float(rgb_arr[0].mean()) + 1e-3
                        don_lum = float(crop_rgb[crop_m > 0].mean()) + 1e-3
                        lum_gain = 1.0 + 0.5 * (base_lum / don_lum - 1.0)
                        lum_gain = float(np.clip(lum_gain, 0.72, 1.35))
                        crop_rgb = np.clip(crop_rgb * lum_gain, 0.0, 255.0)

                        # Target sibling 0 at t=3..4
                        t_mid_m = sib_masks[0][3] | sib_masks[0][4]
                        ys_t, xs_t = np.where(t_mid_m > 0)
                        if len(ys_t) >= min_prompt_px:
                            ty0, ty1 = int(ys_t.min()), int(ys_t.max()) + 1
                            tx0, tx1 = int(xs_t.min()), int(xs_t.max()) + 1
                            th_t = max(16, ty1 - ty0)
                            tw_t = max(16, tx1 - tx0)
                            tcx = 0.5 * (tx0 + tx1)
                            tcy = 0.5 * (ty0 + ty1)

                            # Scale donor to cover target completely (full occ) or ~0.65x (partial)
                            ch_d, cw_d = crop_m.shape[:2]
                            mult = float(rng.uniform(1.35, 1.85)) if is_full_occ else float(rng.uniform(0.65, 1.05))
                            sc_d = max((tw_t * mult) / max(1, cw_d), (th_t * mult) / max(1, ch_d))
                            nw = int(np.clip(round(cw_d * sc_d), 24, int(width * 0.80)))
                            nh = int(np.clip(round(ch_d * sc_d), 24, int(height * 0.80)))
                            occ_rgb_r = cv2.resize(crop_rgb, (nw, nh), interpolation=cv2.INTER_AREA if sc_d < 1.0 else cv2.INTER_LINEAR)
                            occ_m_r = (cv2.resize(crop_m, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
                            # If full_occ, make sure solid core covers target cleanly when centered at t=3..4
                            if is_full_occ and int(occ_m_r.sum()) < 0.65 * nw * nh:
                                occ_m_r = cv2.morphologyEx(occ_m_r, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

                            # Linear sweep direction crossing (tcx, tcy) at t=3.5, strictly outside at t=0 and t=6..7!
                            ang_sw = float(rng.uniform(0.0, 2.0 * math.pi))
                            sweep_dist = max(nw, nh) + max(tw_t, th_t) + 40.0
                            vx = math.cos(ang_sw) * (sweep_dist / 3.0)
                            vy = math.sin(ang_sw) * (sweep_dist / 3.0)

                            # Only apply on t=1..7 (t=0 strictly untouched so BOTH sibling prompts are 100% crisp!)
                            for ti in range(1, t_len):
                                dt = float(ti) - 3.5
                                if is_full_occ and ti in (3, 4):
                                    # Center directly on target frame ti for crisp full occlusion!
                                    ys_i, xs_i = np.where(sib_masks[0][ti] > 0)
                                    ocx = float(xs_i.mean()) if len(xs_i) else tcx
                                    ocy = float(ys_i.mean()) if len(ys_i) else tcy
                                else:
                                    ocx = tcx + vx * dt
                                    ocy = tcy + vy * dt
                                px0 = int(round(ocx - 0.5 * nw))
                                py0 = int(round(ocy - 0.5 * nh))
                                sx0 = max(0, -px0)
                                sy0 = max(0, -py0)
                                dx0 = max(0, px0)
                                dy0 = max(0, py0)
                                rw = min(nw - sx0, width - dx0)
                                rh = min(nh - sy0, height - dy0)
                                if rw <= 0 or rh <= 0:
                                    continue
                                patch_m = occ_m_r[sy0 : sy0 + rh, sx0 : sx0 + rw]
                                if int(patch_m.sum()) == 0:
                                    continue
                                patch_rgb = occ_rgb_r[sy0 : sy0 + rh, sx0 : sx0 + rw]
                                alpha = cv2.blur(patch_m.astype(np.float32), (3, 3))[:, :, None]
                                dst_patch = rgb_arr[ti, dy0 : dy0 + rh, dx0 : dx0 + rw].astype(np.float32)
                                blended = dst_patch * (1.0 - alpha) + patch_rgb * alpha
                                rgb_arr[ti, dy0 : dy0 + rh, dx0 : dx0 + rw] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
                                # Subtract occluder from BOTH siblings' modal masks on t>=1!
                                for si in range(2):
                                    sib_masks[si][ti, dy0 : dy0 + rh, dx0 : dx0 + rw] &= (1 - patch_m)
                            if is_full_occ:
                                partial_occ_clips += 0
                            else:
                                partial_occ_clips += 1

        # Verify both siblings still have >= 1 visible frame on t>=1 and non-overlapping IoU <= 0.05
        if int(sib_masks[0][1:].sum()) == 0 or int(sib_masks[1][1:].sum()) == 0:
            continue
        inter_all = int((sib_masks[0] & sib_masks[1]).sum())
        if inter_all > 0 and (inter_all / max(1, int((sib_masks[0] | sib_masks[1]).sum()))) > 0.05:
            continue

        valid_arr = np.ones((t_len,), dtype=np.uint8)
        rkey = canonical_recording_key(ds_name, img_id)
        f_ints = list(range(t_len))
        for si in range(2):
            oid = decoded_objs[si][0]
            m_seq = sib_masks[si]
            pres_arr = (m_seq.reshape(t_len, -1).sum(axis=1) > 0).astype(np.uint8)
            seen_a = False
            is_reap = False
            for ti in range(1, t_len):
                valid_tot_fr += 1
                if pres_arr[ti] == 0:
                    valid_abs_fr += 1
                    seen_a = True
                elif seen_a:
                    is_reap = True
            if is_reap:
                reap_clips += 1
            clips_data.append(
                {
                    "rgb": rgb_arr,
                    "masks_packed": pack_bitmasks(m_seq),
                    "valid": valid_arr,
                    "present": pres_arr,
                    "ignore_packed": None,
                    "meta": {
                        "clip_id": f"{ds_name}:train:{img_id}:w{w_idx:04d}:tr{oid}:f0:s{t_len - 1}",
                        "dataset": ds_name,
                        "split": "train",
                        "video": img_id,
                        "recording_key": rkey,
                        "track_id": int(oid),
                        "frame_indices": f_ints,
                        "orig_h": int(oh),
                        "orig_w": int(ow),
                        "scale_mode": "pseudo_camera_hermite",
                        "is_manual": True,
                        "has_ignore": False,
                        "occlusion_supervision_valid": True,
                        "weight": 1.0,
                    },
                }
            )

    if not clips_data:
        return {"shard_dir": str(shard_dir), "num_clips": 0, "dataset_counts": {}}
    info = write_vos_shard(shard_dir, clips_data, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "num_clips": info["num_clips"],
        "dataset_counts": info["dataset_counts"],
        "reap_clips": reap_clips,
        "partial_occ_clips": partial_occ_clips,
        "valid_abs_frames": valid_abs_fr,
        "valid_tot_frames": valid_tot_fr,
    }


# ---------------------------------------------------------------------------
# Stage 4: Pack `12,000` Clean Long-Stride `sav_long` Clips (stride 16..96+)
# ---------------------------------------------------------------------------


def _worker_prescan_sav_offsets(
    job: tuple[str, list[tuple[int, int, int]], set[str], set[str], set[str]],
) -> list[tuple[int, int, int, int, int, bool]]:
    """Fast metadata-only os.pread scan returning `(idx, start, length, labeled_span, n_manual, is_unseen)`."""
    jsonl_path_str, slice_entries, blocked_rkeys, blocked_bnames, v8_sav_vids = job
    out: list[tuple[int, int, int, int, int, bool]] = []
    fd = os.open(jsonl_path_str, os.O_RDONLY)
    try:
        for idx, start, length in slice_entries:
            rec = json.loads(os.pread(fd, length, start))
            vid = str(rec["video"])
            rkey = f"sav:{vid}".lower()
            bname = vid.split("/")[-1].lower()
            if rkey in blocked_rkeys or bname in blocked_bnames:
                continue
            lab = _labeled_frames(rec)
            if len(lab) < 29:  # need at least span >= 112 (stride 16 raw)
                continue
            span = int(lab[-1] - lab[0])
            n_man = 0
            n_ok = 0
            for tr in rec.get("tracks") or ():
                fl = tr.get("flags") or ()
                if fl and (fl[0] & FLAG_CROWD):
                    continue
                if len(tr.get("frames") or ()) < 2:
                    continue
                n_ok += 1
                is_m = (tr.get("source") == "manual") if tr.get("source") is not None else not (bool(fl) and bool(fl[0] & FLAG_GENERATED))
                if is_m:
                    n_man += 1
            if n_ok < 1:
                continue
            out.append((idx, start, length, span, n_man, vid not in v8_sav_vids))
    finally:
        os.close(fd)
    return out


def _plan_sav_long_window(
    rec: dict[str, Any],
    tier: int,
    t_len: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[dict[str, Any]]] | None:
    """Plan ONE long-stride shared window `(chosen_raw_frames, ordered_candidate_tracks)` for `sav_long`.

    Tiers:
      1: ultra-long full-video uniform `linspace` (`stride 56..96+`, `span >= 392`)
      2: Primary SA-V matched `stride 40..52` (`s_lab in {10, 11, 12, 13}`, `span 280..364`)
      3: mid-long `stride 28..36` (`s_lab in {7, 8, 9}`, `span 196..252`)
      4: bridge long `stride 16..24` (`s_lab in {4, 5, 6}`, `span 112..168`)
    """
    lab = _labeled_frames(rec)
    n_lab = len(lab)
    lab_pos = {f: i for i, f in enumerate(lab)}

    # Gather non-crowd tracks with labeled presence maps; prioritize manual 3:1
    cand_tracks: list[tuple[bool, dict[str, Any], dict[int, int]]] = []
    f_score: Counter[int] = Counter()
    for tr in rec.get("tracks") or ():
        fl = tr.get("flags") or ()
        if fl and (fl[0] & FLAG_CROWD):
            continue
        t_fr = tr.get("frames") or ()
        t_mk = tr.get("masks") or ()
        if len(t_fr) < 2 or len(t_fr) != len(t_mk):
            continue
        f_to_pos = {int(f): p for p, f in enumerate(t_fr) if t_mk[p] is not None and int(f) in lab_pos}
        if len(f_to_pos) < 2:
            continue
        is_man = (tr.get("source") == "manual") if tr.get("source") is not None else not (bool(fl) and bool(fl[0] & FLAG_GENERATED))
        cand_tracks.append((is_man, tr, f_to_pos))
        w_sc = 3 if is_man else 1
        for f in f_to_pos:
            f_score[f] += w_sc

    if not cand_tracks:
        return None

    # Pick window according to tier
    chosen: list[int] | None = None
    if tier == 1:
        # Full-video linspace snapped to 6 FPS labeled frames (matching val_videos.json!)
        max_p0 = max(0, min(n_lab - 99, n_lab // 5))
        cand_p0 = [p for p in range(0, max_p0 + 1) if f_score.get(lab[p], 0) > 0]
        if not cand_p0:
            cand_p0 = [p for p in range(0, max(1, n_lab - 70)) if f_score.get(lab[p], 0) > 0]
        if not cand_p0:
            return None
        # Prefer start frames with highest manual+sibling richness
        cand_p0.sort(key=lambda p: (-f_score[lab[p]], float(rng.random())))
        p0 = int(cand_p0[int(rng.integers(0, min(5, len(cand_p0))))])
        idxs = np.round(np.linspace(p0, n_lab - 1, t_len)).astype(int).tolist()
        if len(set(idxs)) == t_len and (lab[idxs[-1]] - lab[idxs[0]]) >= 7 * 48:
            chosen = [lab[i] for i in idxs]
    else:
        s_choices = {2: [10, 11, 12, 13], 3: [7, 8, 9], 4: [4, 5, 6]}[tier]
        rng.shuffle(s_choices)
        for s_lab in s_choices:
            req = (t_len - 1) * s_lab
            if n_lab - 1 < req:
                continue
            max_p0 = n_lab - 1 - req
            cand_p0 = [p for p in range(0, max_p0 + 1) if f_score.get(lab[p], 0) > 0]
            if not cand_p0:
                continue
            # Score candidate start frames by manual+sibling richness + bonus for genuine reappearance!
            best_p0 = None
            best_val = -1.0
            sample_p0 = cand_p0 if len(cand_p0) <= 12 else [cand_p0[int(i)] for i in rng.choice(len(cand_p0), 12, replace=False)]
            for p0 in sample_p0:
                win = [lab[p0 + k * s_lab] for k in range(t_len)]
                sc = float(f_score[win[0]])
                n_reap_w = 0
                n_vis2 = 0
                for is_m, _, f2p in cand_tracks:
                    if win[0] not in f2p:
                        continue
                    pres = [1 if w in f2p else 0 for w in win]
                    if sum(pres[1:]) >= 1:
                        n_vis2 += 1
                    seen0 = False
                    for pv in pres[1:]:
                        if pv == 0:
                            seen0 = True
                        elif seen0 and pv == 1:
                            n_reap_w += (2 if is_m else 1)
                            break
                if n_vis2 == 0:
                    continue
                val = sc + 4.0 * n_reap_w + float(rng.random()) * 0.5
                if val > best_val:
                    best_val = val
                    best_p0 = p0
            if best_p0 is not None:
                chosen = [lab[best_p0 + k * s_lab] for k in range(t_len)]
                break

    if chosen is None:
        return None

    # Order tracks visible at chosen[0] with >=1 visible frame in chosen[1:]: manual first!
    win_tracks: list[tuple[int, float, dict[str, Any], dict[int, int]]] = []
    for is_m, tr, f2p in cand_tracks:
        if chosen[0] not in f2p:
            continue
        pres = [1 if w in f2p else 0 for w in chosen]
        if sum(pres[1:]) < 1:
            continue
        # Small bonus for tracks with genuine disappear->reappear
        seen0 = False
        reap = 0
        for pv in pres[1:]:
            if pv == 0:
                seen0 = True
            elif seen0 and pv == 1:
                reap = 1
                break
        win_tracks.append((0 if is_m else 1, -float(reap) + float(rng.random()) * 0.25, tr, f2p))
    if not win_tracks:
        return None
    win_tracks.sort(key=lambda x: (x[0], x[1]))
    return chosen, [(tr, f2p) for _, _, tr, f2p in win_tracks]


def _worker_build_sav_long_shard(job: dict[str, Any]) -> dict[str, Any]:
    _set_single_thread_env()
    jsonl_path = str(job["jsonl_path"])
    shard_dir = Path(job["shard_dir"])
    t_len = int(job["T"])
    height = int(job["H"])
    width = int(job["W"])
    min_prompt_px = int(job["min_prompt_pixels"])
    max_tracks_per_win = int(job["max_tracks_per_window"])
    target_clips = int(job["target_clips"])
    rng = np.random.default_rng(int(job["seed"]))

    clips_data: list[dict[str, Any]] = []
    reap_clips = 0
    manual_clips = 0
    valid_abs_fr = 0
    valid_tot_fr = 0
    tier_counts: Counter[int] = Counter()
    stride_meds: list[float] = []

    fd = os.open(jsonl_path, os.O_RDONLY)
    try:
        for vid_i, (start_off, length, tier) in enumerate(job["video_tasks"]):
            if len(clips_data) >= target_clips:
                break
            rec = json.loads(os.pread(fd, length, start_off))
            planned = _plan_sav_long_window(rec, int(tier), t_len, rng)
            if planned is None:
                continue
            chosen, cand_tr_list = planned
            orig_h, orig_w = int(rec["height"]), int(rec["width"])
            vid = str(rec["video"])

            # Single-pass sequential PyAV decode (2.05x faster than per-frame seeking!)
            try:
                decoded_imgs = _read_unified_frames_rgb(rec, chosen, VIDEO_DATA_ROOT)
            except Exception:
                continue
            rgb_arr = np.stack([_resize_rgb(img, height, width) for img in decoded_imgs], axis=0)

            # Decode candidate masks & greedily pick up to `max_tracks_per_win` non-overlapping siblings (IoU <= 0.05!)
            selected: list[tuple[dict[str, Any], np.ndarray]] = []
            for tr, f2p in cand_tr_list:
                m_seq = np.zeros((t_len, height, width), dtype=np.uint8)
                for ti, fidx in enumerate(chosen):
                    pos = f2p.get(fidx)
                    if pos is not None:
                        m_raw = _decode_rle_str(tr["masks"][pos], orig_h, orig_w)
                        m_seq[ti] = _resize_mask_u8(m_raw > 0, height, width)
                if int(m_seq[0].sum()) < min_prompt_px or int(m_seq[1:].sum()) == 0:
                    continue
                ok_sib = True
                for _, pm in selected:
                    inter = int((m_seq & pm).sum())
                    if inter > 0 and (inter / max(1, int((m_seq | pm).sum()))) > 0.05:
                        ok_sib = False
                        break
                if ok_sib:
                    selected.append((tr, m_seq))
                    if len(selected) >= max_tracks_per_win:
                        break
            if not selected:
                continue

            valid_arr = np.ones((t_len,), dtype=np.uint8)
            rkey = canonical_recording_key("sav", vid)
            s_med = float(np.median(np.diff(chosen)))

            for tr, m_seq in selected:
                pres_arr = (m_seq.reshape(t_len, -1).sum(axis=1) > 0).astype(np.uint8)
                fl = tr.get("flags") or ()
                is_man = (tr.get("source") == "manual") if tr.get("source") is not None else not (bool(fl) and bool(fl[0] & FLAG_GENERATED))
                if is_man:
                    manual_clips += 1
                seen0 = False
                is_reap = False
                for ti in range(1, t_len):
                    valid_tot_fr += 1
                    if pres_arr[ti] == 0:
                        valid_abs_fr += 1
                        seen0 = True
                    elif seen0:
                        is_reap = True
                if is_reap:
                    reap_clips += 1
                tier_counts[int(tier)] += 1
                stride_meds.append(s_med)

                clips_data.append(
                    {
                        "rgb": rgb_arr,
                        "masks_packed": pack_bitmasks(m_seq),
                        "valid": valid_arr,
                        "present": pres_arr,
                        "ignore_packed": None,
                        "meta": {
                            "clip_id": f"sav_long:train:{vid}:w{vid_i:04d}:tr{tr['id']}:f{chosen[0]}:s{chosen[-1]}",
                            "dataset": "sav_long",
                            "split": "train",
                            "video": vid,
                            "recording_key": rkey,
                            "track_id": int(tr["id"]),
                            "frame_indices": [int(f) for f in chosen],
                            "orig_h": orig_h,
                            "orig_w": orig_w,
                            "scale_mode": "resize_square",
                            "is_manual": bool(is_man),
                            "has_ignore": False,
                            "occlusion_supervision_valid": True,
                            "long_stride_tier": int(tier),
                            "weight": 1.0,
                        },
                    }
                )
    finally:
        os.close(fd)

    if not clips_data:
        return {"shard_dir": str(shard_dir), "num_clips": 0, "dataset_counts": {}}
    info = write_vos_shard(shard_dir, clips_data, t_len=t_len, height=height, width=width)
    return {
        "shard_dir": str(shard_dir),
        "num_clips": info["num_clips"],
        "dataset_counts": info["dataset_counts"],
        "manual_clips": manual_clips,
        "reap_clips": reap_clips,
        "valid_abs_frames": valid_abs_fr,
        "valid_tot_frames": valid_tot_fr,
        "tier_counts": dict(tier_counts),
        "stride_min": float(min(stride_meds)) if stride_meds else 0.0,
        "stride_med": float(np.median(stride_meds)) if stride_meds else 0.0,
    }


# ---------------------------------------------------------------------------
# Stage 5: Full VOSMemmapDataset(verify_sha256=True) + Sibling/Leak/SHA Audit
# ---------------------------------------------------------------------------


def verify_v9_manifest_readback(
    manifest_path: Path,
    bl: dict[str, set[str]],
    eval_raw_vids: set[str],
    quarantined_mevis_vids: set[str],
    lvis_val_ids: set[str],
    pre_locked_shas: dict[str, str],
) -> dict[str, Any]:
    from second_opt.vos.data import VOSMemmapDataset, unpack_bitmasks_np

    ds = VOSMemmapDataset(manifest_path, verify_sha256=True, eager_open_mmaps=False)
    ds_counts = ds.dataset_counts()

    mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
    croot = Path(mdata.get("cache_root", manifest_path.parent))

    n_forbidden = 0
    n_leaks = 0
    n_mevis_quarantined = 0
    n_lvis_val_leak = 0
    sav_long_strides: list[float] = []
    sav_long_manual = 0
    new_ds_names = ("mevisv2", "lvis_pseudo", "coco_pseudo", "sav_long")
    new_ds_indices: dict[str, list[int]] = defaultdict(list)
    new_ds_groups: dict[tuple[str, str, str, tuple[int, ...]], list[tuple[int, int, int]]] = defaultdict(list)

    flat_idx = 0
    for sh_i, sh in enumerate(mdata["shards"]):
        sp = Path(sh["path"])
        sdir = sp if sp.is_absolute() else (croot / sp)
        smeta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        for c in smeta["clips"]:
            dname = str(c["dataset"])
            vid = str(c.get("video", ""))
            cid = str(c.get("clip_id", ""))
            if dname.lower() == "pvsg" or is_forbidden_source(dname):
                n_forbidden += 1
            # For sav_long, also check against canonical `sav` blocklist keys!
            chk_ds = "sav" if dname == "sav_long" else dname
            if is_clip_blocked_or_forbidden(chk_ds, vid, cid, bl, eval_raw_vids):
                n_leaks += 1
            if dname == "mevisv2" and vid in quarantined_mevis_vids:
                n_mevis_quarantined += 1
            if dname in ("lvis_pseudo", "coco_pseudo") and vid in lvis_val_ids:
                n_lvis_val_leak += 1
            if dname == "sav_long":
                fi = c.get("frame_indices") or []
                if len(fi) >= 2:
                    sav_long_strides.append(float(np.median(np.diff(fi))))
                if c.get("is_manual", False):
                    sav_long_manual += 1
            if dname in new_ds_names:
                new_ds_indices[dname].append(flat_idx)
                pref = TR_SUFFIX_RE.sub("", cid)
                fidx = tuple(c.get("frame_indices") or ())
                new_ds_groups[(dname, vid, pref, fidx)].append((flat_idx, sh_i, int(c["track_id"])))
            flat_idx += 1

    if n_forbidden or n_leaks or n_mevis_quarantined or n_lvis_val_leak:
        raise RuntimeError(
            f"AUDIT FAILED: n_forbidden={n_forbidden}, n_leaks={n_leaks}, "
            f"n_mevis_quarantined={n_mevis_quarantined}, n_lvis_val_leak={n_lvis_val_leak}"
        )

    # Sample clip decodes across all 4 new datasets
    sample_ok = 0
    for dname in new_ds_names:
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

    # Verify sibling coverage, 100% rgb_exact, and 0% IoU > 0.05 on all 4 new datasets!
    sib_stats: dict[str, dict[str, Any]] = {}
    for dname in new_ds_names:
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

    # Verify all 9 locked prior manifest SHAs remained bit-exact unchanged!
    locked_ok = 0
    for name, expected_sha in pre_locked_shas.items():
        cur_sha = _sha256_file(Path(name))
        if cur_sha != expected_sha:
            raise RuntimeError(f"LOCKED MANIFEST MUTATED: {name} ({expected_sha} -> {cur_sha})")
        locked_ok += 1

    sl_arr = np.asarray(sav_long_strides, dtype=np.float32) if sav_long_strides else np.zeros((1,), dtype=np.float32)
    return {
        "total_clips": len(ds),
        "num_shards": len(ds.shards),
        "num_datasets": len(ds_counts),
        "manifest_sha256": ds.manifest_sha256,
        "pvsg_clips": int(ds_counts.get("pvsg", 0)),
        "n_forbidden": n_forbidden,
        "n_leaks": n_leaks,
        "n_mevis_quarantined": n_mevis_quarantined,
        "n_lvis_val_leak": n_lvis_val_leak,
        "sample_decodes_ok": sample_ok,
        "locked_manifests_verified": f"{locked_ok}/{len(pre_locked_shas)}",
        "sav_long_audit": {
            "clips": len(sav_long_strides),
            "manual_pct": round(100.0 * sav_long_manual / max(1, len(sav_long_strides)), 2),
            "stride_min": float(sl_arr.min()),
            "stride_p25": float(np.percentile(sl_arr, 25)),
            "stride_med": float(np.median(sl_arr)),
            "stride_p75": float(np.percentile(sl_arr, 75)),
            "stride_p90": float(np.percentile(sl_arr, 90)),
            "stride_max": float(sl_arr.max()),
            "pct_ge_16": round(100.0 * float((sl_arr >= 16.0).mean()), 2),
            "pct_ge_28": round(100.0 * float((sl_arr >= 28.0).mean()), 2),
        },
        "new_ds_sibling_audit": sib_stats,
        "new_ds_counts": {k: int(ds_counts.get(k, 0)) for k in new_ds_names},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build leak-free train_manifest_v9_mevis_lvis_longsav.json")
    p.add_argument("--base-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
    p.add_argument("--out-mevis-lvis-dir", type=Path, default=DEFAULT_OUT_MEVIS_LVIS_DIR)
    p.add_argument("--out-sav-long-dir", type=Path, default=DEFAULT_OUT_SAV_LONG_DIR)
    p.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    p.add_argument("--firewall-report", type=Path, default=DEFAULT_FIREWALL_REPORT)
    p.add_argument("--blocklist", type=Path, default=DEFAULT_BLOCKLIST)
    p.add_argument("--mevis-target-clips", type=int, default=4800)
    p.add_argument("--lvis-clips", type=int, default=3000)
    p.add_argument("--coco-clips", type=int, default=1000)
    p.add_argument("--sav-long-clips", type=int, default=12000)
    p.add_argument("--min-prompt-pixels", type=int, default=16)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    _set_single_thread_env()
    t0 = time.monotonic()
    rng = np.random.default_rng(args.seed)

    # Snapshot SHA-256 of all 9 locked prior manifests BEFORE touching anything!
    pre_locked_shas = {str(mp): _sha256_file(mp) for mp in ALL_LOCKED_MANIFESTS if mp.is_file()}
    bl, eval_raw_vids = build_strict_eval_blocklist(args.blocklist)
    # Also union unified/sav/{val,test}.jsonl basenames defensively
    for sp in ("val", "test"):
        sp_p = SAV_UNIFIED_DIR / f"{sp}.jsonl"
        if sp_p.is_file():
            with sp_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    v = str(json.loads(line)["video"])
                    bl["non_numeric_basenames"].add(v.split("/")[-1].lower())
                    eval_raw_vids.add(v.lower())

    # Collect lvis_val image IDs (contains val2017 + 15,000 train2017 IDs!)
    lvis_val_ids: set[str] = set()
    lvis_val_p = COCO_UNIFIED_ROOT / "lvis_val.jsonl"
    with lvis_val_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            lvis_val_ids.add(str(json.loads(line)["video"]))
    print(
        f"[v9] Blocklist loaded ({len(bl['recording_keys'])} rkeys, {len(eval_raw_vids)} eval vids, "
        f"{len(lvis_val_ids)} lvis_val IDs, {len(pre_locked_shas)} locked manifests snapshotted).",
        flush=True,
    )

    if args.verify_only:
        fw_rep = json.loads(args.firewall_report.read_text(encoding="utf-8"))
        q_vids = {r["video"] for r in fw_rep.get("quarantined_videos", [])}
        audit = verify_v9_manifest_readback(
            args.out_manifest, bl, eval_raw_vids, q_vids, lvis_val_ids, pre_locked_shas
        )
        print("[v9] VERIFY-ONLY AUDIT PASSED 100%:")
        print(json.dumps(audit, indent=2))
        return

    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    base_root = Path(base.get("cache_root", args.base_manifest.parent))
    t_len, height, width = int(base["T"]), int(base["H"]), int(base["W"])
    assert (t_len, height, width) == (8, 512, 512)

    # Collect existing v8_clean shards + seen sav videos (so sav_long prioritizes unseen scenes!)
    base_shards: list[dict[str, Any]] = []
    v8_sav_vids: set[str] = set()
    for sh in base["shards"]:
        sp = Path(sh["path"])
        sdir = sp if sp.is_absolute() else (base_root / sp)
        dc = sh.get("dataset_counts") or {}
        if "sav" in dc:
            smeta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
            for c in smeta["clips"]:
                if c.get("dataset") == "sav":
                    v8_sav_vids.add(str(c["video"]))
        base_shards.append(
            {
                "path": str(sdir.resolve()),
                "num_clips": int(sh["num_clips"]),
                "dataset_counts": dict(dc),
            }
        )
    print(
        f"[v9] Base manifest v8_clean: {len(base_shards)} shards, {base['num_clips']:,} clips "
        f"({len(v8_sav_vids):,} seen sav videos).",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 1: Classical 4-Feature Perceptual Firewall on MeViS v2 Train
    # -----------------------------------------------------------------------
    train_tar_path = MEVIS_RAW_ROOT / "train/JPEGImages.tar"
    t_idx0 = time.monotonic()
    mevis_tar_index = _index_mevis_tar(train_tar_path)
    print(f"[v9] Indexed MeViS v2 train tar ({len(mevis_tar_index)} vids) in {time.monotonic() - t_idx0:.1f}s", flush=True)

    quarantined_vids, mevis_unique, mevis_mose_reann, fw_report = run_classical_mevis_firewall(
        mevis_tar_index, workers=args.workers, report_path=args.firewall_report
    )

    # -----------------------------------------------------------------------
    # Pre-Plan Stage 3 (LVIS + COCO Pseudo-Video) & Stage 4 (SAV Long-Stride)
    # -----------------------------------------------------------------------
    # Stage 3 candidate scan (strictly train2017, 0 lvis_val, 0 duplicate base images!)
    t_c0 = time.monotonic()
    lvis_cands: list[dict[str, Any]] = []
    occluder_pool: list[dict[str, Any]] = []
    lvis_used_ids: set[str] = set()
    with (COCO_UNIFIED_ROOT / "lvis_train.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["media"].get("dir") != "extracted/coco/train2017":
                continue
            vid = str(rec["video"])
            if vid in lvis_val_ids:
                continue
            oh, ow = int(rec["height"]), int(rec["width"])
            img_area = float(max(1, oh * ow))
            clean_objs: list[dict[str, Any]] = []
            for tr in rec.get("tracks") or ():
                fl = tr.get("flags") or ()
                if fl and (fl[0] & FLAG_CROWD):
                    continue
                bx = (tr.get("boxes") or [None])[0]
                mk = (tr.get("masks") or [None])[0]
                if bx is None or mk is None:
                    continue
                ba = float(bx[2] * bx[3])
                frac = ba / img_area
                if ba >= 128.0 and 0.001 <= frac <= 0.45:
                    clean_objs.append({"id": int(tr["id"]), "rle": mk, "area": ba})
            if len(clean_objs) >= 2:
                lvis_cands.append({"video": vid, "objects": clean_objs})

    rng.shuffle(lvis_cands)
    n_lvis_imgs = int(math.ceil(args.lvis_clips / 2.0 * 1.15))  # 15% buffer for strict IoU/prompt filters
    lvis_selected = lvis_cands[:n_lvis_imgs]
    lvis_used_ids = {x["video"] for x in lvis_selected}
    # Build clean occluder donor pool from UNUSED lvis_train images
    for cand in lvis_cands[n_lvis_imgs : n_lvis_imgs + 2500]:
        # Pick 1 medium-sized donor object per unused image
        best_o = max(cand["objects"], key=lambda o: o["area"])
        occluder_pool.append({"video": cand["video"], "rle": best_o["rle"]})

    # COCO pseudo strictly from non-lvis_val AND non-lvis_used train2017 images!
    coco_cands: list[dict[str, Any]] = []
    with (COCO_UNIFIED_ROOT / "coco_train.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["media"].get("dir") != "extracted/coco/train2017":
                continue
            vid = str(rec["video"])
            if vid in lvis_val_ids or vid in lvis_used_ids:
                continue
            oh, ow = int(rec["height"]), int(rec["width"])
            img_area = float(max(1, oh * ow))
            clean_objs = []
            for tr in rec.get("tracks") or ():
                fl = tr.get("flags") or ()
                if fl and (fl[0] & FLAG_CROWD):
                    continue
                bx = (tr.get("boxes") or [None])[0]
                mk = (tr.get("masks") or [None])[0]
                if bx is None or mk is None:
                    continue
                ba = float(bx[2] * bx[3])
                frac = ba / img_area
                if ba >= 256.0 and 0.008 <= frac <= 0.40:
                    clean_objs.append({"id": int(tr["id"]), "rle": mk, "area": ba})
            if len(clean_objs) >= 2:
                coco_cands.append({"video": vid, "objects": clean_objs})
    rng.shuffle(coco_cands)
    n_coco_imgs = int(math.ceil(args.coco_clips / 2.0 * 1.20))
    coco_selected = coco_cands[:n_coco_imgs]
    assert not ({x["video"] for x in lvis_selected} & {x["video"] for x in coco_selected})
    assert not ({x["video"] for x in lvis_selected} & lvis_val_ids)
    assert not ({x["video"] for x in coco_selected} & lvis_val_ids)
    print(
        f"[v9] LVIS/COCO pre-scan ({time.monotonic() - t_c0:.1f}s): "
        f"lvis_cands={len(lvis_cands):,} (sel={len(lvis_selected)}), "
        f"coco_cands={len(coco_cands):,} (sel={len(coco_selected)}), occluder_pool={len(occluder_pool)}",
        flush=True,
    )

    # Stage 4 SAV long-stride fast pre-scan via train.idx.npy os.pread (~18k shuffled videos -> plenty for all 4 tiers!)
    t_s0 = time.monotonic()
    sav_jsonl = SAV_UNIFIED_DIR / "train.jsonl"
    sav_offsets = np.load(SAV_UNIFIED_DIR / "train.idx.npy", allow_pickle=False)
    sav_fsize = os.path.getsize(sav_jsonl)
    n_sav = len(sav_offsets)
    perm_sav = rng.permutation(n_sav)
    # Scan up to 22,000 videos (~44% of corpus -> guarantees >= 1,600 Tier-1 ultra-long videos!)
    scan_n = min(n_sav, 22000)
    scan_entries = [
        (int(i), int(sav_offsets[i]), int((sav_offsets[i + 1] if i + 1 < n_sav else sav_fsize) - sav_offsets[i]))
        for i in perm_sav[:scan_n]
    ]
    ctx = mp.get_context("spawn")
    sav_chunks = [scan_entries[k :: args.workers] for k in range(args.workers)]
    sav_scan_jobs = [
        (str(sav_jsonl), ch, bl["recording_keys"], bl["non_numeric_basenames"], v8_sav_vids) for ch in sav_chunks
    ]
    sav_meta_rows: list[tuple[int, int, int, int, int, bool]] = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for res in ex.map(_worker_prescan_sav_offsets, sav_scan_jobs):
            sav_meta_rows.extend(res)

    # Sort unseen videos first, then by manual track richness
    sav_meta_rows.sort(key=lambda r: (0 if r[5] else 1, -min(r[4], 4), float(rng.random())))

    # Allocate videos across 4 strict long-stride tiers (each video assigned to at most ONE tier!)
    # Target clips: T1=15% (1800), T2=30% (3600), T3=30% (3600), T4=25% (3000)
    # At ~2.6 clips/video avg, provide ~1.4x video headroom per shard so shard hits exact clip target cleanly
    tier_clip_targets = {
        1: int(round(args.sav_long_clips * 0.15)),
        2: int(round(args.sav_long_clips * 0.30)),
        3: int(round(args.sav_long_clips * 0.30)),
        4: args.sav_long_clips - int(round(args.sav_long_clips * 0.15)) - 2 * int(round(args.sav_long_clips * 0.30)),
    }
    tier_min_span = {1: 392, 2: 280, 3: 196, 4: 112}
    tier_vids_need = {t: int(math.ceil(c / 2.2)) for t, c in tier_clip_targets.items()}
    used_sav_idx: set[int] = set()
    tier_assigned: dict[int, list[tuple[int, int, int]]] = {1: [], 2: [], 3: [], 4: []}
    for tier in (1, 2, 3, 4):
        need = tier_vids_need[tier]
        mspan = tier_min_span[tier]
        for idx, start, length, span, n_man, is_unseen in sav_meta_rows:
            if idx in used_sav_idx or span < mspan:
                continue
            tier_assigned[tier].append((start, length, tier))
            used_sav_idx.add(idx)
            if len(tier_assigned[tier]) >= need:
                break
    print(
        f"[v9] SAV long-stride pre-scan ({time.monotonic() - t_s0:.1f}s): scanned={scan_n:,}, "
        f"clean_elig={len(sav_meta_rows):,}, assigned per tier="
        + str({t: len(v) for t, v in tier_assigned.items()})
        + f" (targets={tier_clip_targets})",
        flush=True,
    )

    if args.dry_run:
        print(
            f"[v9] DRY-RUN PASSED in {time.monotonic() - t0:.1f}s! "
            f"Firewall report saved to {args.firewall_report}. Zero shards written.",
            flush=True,
        )
        return

    # -----------------------------------------------------------------------
    # Execute Stage 2: Pack Clean `mevisv2` (~4,800 Clips, 16 Shards)
    # -----------------------------------------------------------------------
    t_m2 = time.monotonic()
    print("[v9] Stage 2/4: Loading MeViS v2 annotations & pre-slicing clean shard packets...", flush=True)
    meta_exp = json.loads((MEVIS_RAW_ROOT / "train/meta_expressions_v2.json").read_text(encoding="utf-8"))
    mask_dict = json.loads((MEVIS_RAW_ROOT / "train/mask_dict.json").read_text(encoding="utf-8"))

    clean_mevis_vids = sorted(v for v in meta_exp["videos"] if v not in quarantined_vids and v in mevis_tar_index)
    # Build per-video object RLE dicts strictly for clean videos
    mevis_vspecs: list[dict[str, Any]] = []
    for vid in clean_mevis_vids:
        vinfo = meta_exp["videos"][vid]
        meta_frames = vinfo["frames"]
        tar_map = {stem: (stem, off, sz) for stem, off, sz in mevis_tar_index[vid]}
        aligned_tar = [tar_map[s] for s in meta_frames if s in tar_map]
        if len(aligned_tar) != len(meta_frames) or len(meta_frames) < t_len:
            continue
        obj_to_anno: dict[int, int] = {}
        for exp in vinfo["expressions"].values():
            for oid, aid in zip(exp["obj_id"], exp["anno_id"]):
                obj_to_anno.setdefault(int(oid), int(aid))
        obj_rles: dict[int, list[Any]] = {}
        for oid, aid in obj_to_anno.items():
            rlist = mask_dict.get(str(aid))
            if isinstance(rlist, list) and len(rlist) == len(meta_frames):
                obj_rles[oid] = rlist
        if not obj_rles:
            continue
        is_u = vid in mevis_unique
        # Target ~4,800 clips total across ~1,580 clean videos: unique gets 2 windows (up to 3 sibs), reann gets 1 window (up to 3 sibs)
        mevis_vspecs.append(
            {
                "vid": vid,
                "tar_frames": aligned_tar,
                "obj_rles": obj_rles,
                "target_windows": 2 if is_u else 1,
                "max_tracks_per_window": 3,
                "is_unique": is_u,
            }
        )
    del meta_exp, mask_dict
    gc.collect()

    rng.shuffle(mevis_vspecs)
    n_mevis_shards = 16
    mevis_target_per_sh = int(math.ceil(args.mevis_target_clips / float(n_mevis_shards)))
    mevis_jobs: list[dict[str, Any]] = []
    for si in range(n_mevis_shards):
        mevis_jobs.append(
            {
                "tar_path": str(train_tar_path),
                "shard_dir": str(args.out_mevis_lvis_dir / "mevisv2" / f"shard_{si:04d}"),
                "T": t_len,
                "H": height,
                "W": width,
                "min_prompt_pixels": args.min_prompt_pixels,
                "target_clips": mevis_target_per_sh,
                "seed": args.seed + 1000 + si,
                "videos": mevis_vspecs[si::n_mevis_shards],
            }
        )
    del mevis_vspecs
    gc.collect()

    args.out_mevis_lvis_dir.mkdir(parents=True, exist_ok=True)
    mevis_shards: list[dict[str, Any]] = []
    mevis_stats: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for res in ex.map(_worker_build_mevis_shard, mevis_jobs):
            if res["num_clips"] > 0:
                mevis_stats["clips"] += res["num_clips"]
                mevis_stats["reap"] += res.get("reap_clips", 0)
                mevis_stats["long_span"] += res.get("long_span_clips", 0)
                mevis_stats["abs_fr"] += res.get("valid_abs_frames", 0)
                mevis_stats["tot_fr"] += res.get("valid_tot_frames", 0)
                mevis_shards.append(
                    {
                        "path": str(Path(res["shard_dir"]).resolve()),
                        "num_clips": int(res["num_clips"]),
                        "dataset_counts": res["dataset_counts"],
                    }
                )
    del mevis_jobs
    gc.collect()
    print(
        f"[v9] Stage 2/4 done in {time.monotonic() - t_m2:.1f}s: mevisv2={mevis_stats['clips']:,} clips "
        f"({mevis_stats['reap']} reap, {mevis_stats['long_span']} long-span, "
        f"{mevis_stats['abs_fr']}/{mevis_stats['tot_fr']} absent fr, {len(mevis_shards)} shards).",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Execute Stage 3: Pack `lvis_pseudo` (3k) + `coco_pseudo` (1k)
    # -----------------------------------------------------------------------
    t_p3 = time.monotonic()
    print("[v9] Stage 3/4: Packing hole-free lvis_pseudo (3k) + coco_pseudo (1k)...", flush=True)
    pseudo_jobs: list[dict[str, Any]] = []
    n_lvis_shards = 10
    lvis_target_per_sh = int(math.ceil(args.lvis_clips / float(n_lvis_shards)))
    lvis_chunks = [lvis_selected[i::n_lvis_shards] for i in range(n_lvis_shards)]
    for si, ch in enumerate(lvis_chunks):
        pseudo_jobs.append(
            {
                "dataset": "lvis_pseudo",
                "shard_dir": str(args.out_mevis_lvis_dir / "lvis_pseudo" / f"shard_{si:04d}"),
                "T": t_len,
                "H": height,
                "W": width,
                "min_prompt_pixels": args.min_prompt_pixels,
                "target_clips": lvis_target_per_sh,
                "seed": args.seed + 2000 + si,
                "items": ch,
                "occluder_pool": occluder_pool,
            }
        )
    n_coco_shards = 4
    coco_target_per_sh = int(math.ceil(args.coco_clips / float(n_coco_shards)))
    coco_chunks = [coco_selected[i::n_coco_shards] for i in range(n_coco_shards)]
    for si, ch in enumerate(coco_chunks):
        pseudo_jobs.append(
            {
                "dataset": "coco_pseudo",
                "shard_dir": str(args.out_mevis_lvis_dir / "coco_pseudo" / f"shard_{si:04d}"),
                "T": t_len,
                "H": height,
                "W": width,
                "min_prompt_pixels": args.min_prompt_pixels,
                "target_clips": coco_target_per_sh,
                "seed": args.seed + 3000 + si,
                "items": ch,
                "occluder_pool": occluder_pool,
            }
        )

    pseudo_shards: list[dict[str, Any]] = []
    pseudo_stats: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(pseudo_jobs)), mp_context=ctx) as ex:
        for res in ex.map(_worker_build_pseudo_shard, pseudo_jobs):
            if res["num_clips"] > 0:
                d_k = next(iter(res["dataset_counts"].keys()))
                pseudo_stats[d_k] += res["num_clips"]
                pseudo_stats["reap"] += res.get("reap_clips", 0)
                pseudo_stats["abs_fr"] += res.get("valid_abs_frames", 0)
                pseudo_stats["tot_fr"] += res.get("valid_tot_frames", 0)
                pseudo_shards.append(
                    {
                        "path": str(Path(res["shard_dir"]).resolve()),
                        "num_clips": int(res["num_clips"]),
                        "dataset_counts": res["dataset_counts"],
                    }
                )
    del pseudo_jobs, lvis_cands, coco_cands, occluder_pool
    gc.collect()
    print(
        f"[v9] Stage 3/4 done in {time.monotonic() - t_p3:.1f}s: "
        f"lvis_pseudo={pseudo_stats['lvis_pseudo']:,}, coco_pseudo={pseudo_stats['coco_pseudo']:,} "
        f"({pseudo_stats['reap']} reap, {pseudo_stats['abs_fr']}/{pseudo_stats['tot_fr']} absent fr).",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Execute Stage 4: Pack `12,000` Clean Long-Stride `sav_long` (40 Shards)
    # -----------------------------------------------------------------------
    t_s4 = time.monotonic()
    args.out_sav_long_dir.mkdir(parents=True, exist_ok=True)
    n_sav_shards = 40
    # Interleave all 4 tiers evenly across the 40 shards so each shard mixes tiers 1..4 cleanly!
    all_tier_tasks: list[tuple[int, int, int]] = []
    max_tlen = max(len(v) for v in tier_assigned.values())
    for k in range(max_tlen):
        for t in (1, 2, 3, 4):
            if k < len(tier_assigned[t]):
                all_tier_tasks.append(tier_assigned[t][k])

    target_per_shard = int(math.ceil(args.sav_long_clips / float(n_sav_shards)))
    sav_jobs: list[dict[str, Any]] = []
    for si in range(n_sav_shards):
        sav_jobs.append(
            {
                "jsonl_path": str(sav_jsonl),
                "shard_dir": str(args.out_sav_long_dir / "sav_long" / f"shard_{si:04d}"),
                "T": t_len,
                "H": height,
                "W": width,
                "min_prompt_pixels": args.min_prompt_pixels,
                "max_tracks_per_window": 3,
                "target_clips": target_per_shard,
                "seed": args.seed + 4000 + si,
                "video_tasks": all_tier_tasks[si::n_sav_shards],
            }
        )
    print(
        f"[v9] Stage 4/4: Packing {args.sav_long_clips:,} clean long-stride sav_long clips "
        f"across {n_sav_shards} shards ({args.workers} spawn workers, sequential PyAV)...",
        flush=True,
    )
    sav_shards: list[dict[str, Any]] = []
    sav_stats: Counter[str] = Counter()
    sav_tier_totals: Counter[int] = Counter()
    done_sh = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_worker_build_sav_long_shard, j) for j in sav_jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done_sh += 1
            if res["num_clips"] > 0:
                sav_stats["clips"] += res["num_clips"]
                sav_stats["manual"] += res.get("manual_clips", 0)
                sav_stats["reap"] += res.get("reap_clips", 0)
                sav_stats["abs_fr"] += res.get("valid_abs_frames", 0)
                sav_stats["tot_fr"] += res.get("valid_tot_frames", 0)
                for tk, tv in (res.get("tier_counts") or {}).items():
                    sav_tier_totals[int(tk)] += int(tv)
                sav_shards.append(
                    {
                        "path": str(Path(res["shard_dir"]).resolve()),
                        "num_clips": int(res["num_clips"]),
                        "dataset_counts": res["dataset_counts"],
                    }
                )
            if done_sh % 8 == 0 or done_sh == n_sav_shards:
                print(
                    f"  [sav_long] {done_sh}/{n_sav_shards} shards done ({time.monotonic() - t_s4:.1f}s) | "
                    f"clips={sav_stats['clips']:,} manual={sav_stats['manual']:,} reap={sav_stats['reap']:,}",
                    flush=True,
                )
    sav_shards.sort(key=lambda x: x["path"])
    print(
        f"[v9] Stage 4/4 done in {time.monotonic() - t_s4:.1f}s: sav_long={sav_stats['clips']:,} clips "
        f"(manual={100.0 * sav_stats['manual'] / max(1, sav_stats['clips']):.1f}%, "
        f"reap={sav_stats['reap']:,}, absent={100.0 * sav_stats['abs_fr'] / max(1, sav_stats['tot_fr']):.1f}%, "
        f"tiers={dict(sorted(sav_tier_totals.items()))}).",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 5: Atomic Merge onto `v8_clean` & Full SHA-256 Read-Back Audit
    # -----------------------------------------------------------------------
    all_shards = base_shards + mevis_shards + pseudo_shards + sav_shards
    total_clips = sum(int(s["num_clips"]) for s in all_shards)
    ds_totals: Counter[str] = Counter()
    for s in all_shards:
        for k, v in s["dataset_counts"].items():
            ds_totals[k] += int(v)
    assert ds_totals.get("pvsg", 0) == 0, f"PVSG leaked: {ds_totals['pvsg']}"

    manifest = {
        "version": "v9_mevis_lvis_longsav",
        "split": "train",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "T": t_len,
        "H": height,
        "W": width,
        "cache_root": str(args.out_mevis_lvis_dir.resolve()),
        "base_manifest": str(args.base_manifest.resolve()),
        "base_manifest_sha256": _sha256_file(args.base_manifest),
        "firewall_report": str(args.firewall_report.resolve()),
        "new_sources": {
            "mevisv2": {
                "memmap_dir": str((args.out_mevis_lvis_dir / "mevisv2").resolve()),
                "clips": int(mevis_stats["clips"]),
                "reap_clips": int(mevis_stats["reap"]),
                "long_span_clips": int(mevis_stats["long_span"]),
                "quarantined_eval_overlap_vids": len(quarantined_vids),
            },
            "lvis_pseudo": {
                "memmap_dir": str((args.out_mevis_lvis_dir / "lvis_pseudo").resolve()),
                "clips": int(pseudo_stats["lvis_pseudo"]),
            },
            "coco_pseudo": {
                "memmap_dir": str((args.out_mevis_lvis_dir / "coco_pseudo").resolve()),
                "clips": int(pseudo_stats["coco_pseudo"]),
            },
            "sav_long": {
                "memmap_dir": str((args.out_sav_long_dir / "sav_long").resolve()),
                "clips": int(sav_stats["clips"]),
                "manual_clips": int(sav_stats["manual"]),
                "reap_clips": int(sav_stats["reap"]),
                "valid_absent_frames": int(sav_stats["abs_fr"]),
                "valid_total_frames": int(sav_stats["tot_fr"]),
                "tier_counts": {str(k): int(v) for k, v in sorted(sav_tier_totals.items())},
            },
        },
        "num_shards": len(all_shards),
        "num_clips": int(total_clips),
        "dataset_counts": dict(sorted(ds_totals.items(), key=lambda kv: (-kv[1], kv[0]))),
        "shards": all_shards,
    }

    _atomic_write_json(args.out_manifest, manifest)
    sha = _sha256_file(args.out_manifest)
    sha_path = args.out_manifest.with_suffix(".json.sha256")
    # Write both .sha256 (matching v8_clean) and .json.sha256 cleanly? Check v8_clean convention:
    # v8_clean wrote `out_manifest.with_suffix(".sha256")` = `train_manifest_v8_clean.sha256`!
    sha_path = args.out_manifest.with_suffix(".sha256")
    _atomic_write_text(sha_path, f"{sha}  {args.out_manifest.name}\n")
    print(
        f"[v9] Wrote {args.out_manifest} ({total_clips:,} clips, {len(all_shards)} shards, "
        f"{len(ds_totals)} datasets) SHA-256={sha}",
        flush=True,
    )

    print("[v9] Running full VOSMemmapDataset(verify_sha256=True) + sibling/leak/locked-SHA audit...", flush=True)
    audit = verify_v9_manifest_readback(
        args.out_manifest, bl, eval_raw_vids, quarantined_vids, lvis_val_ids, pre_locked_shas
    )
    print("[v9] FULL AUDIT PASSED 100%:")
    print(json.dumps(audit, indent=2))
    print(f"[v9] Total wall time: {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
