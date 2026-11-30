#!/usr/bin/env python3
"""Zero-Extraction TAR+RLE Manifest Builder & Strict Zero-Leakage Firewall for `labeled_video_release`.

Scans a restored `origin/datasets` release directory (e.g. `dataset-2026.11.26.5` containing
`train_v2/` 23,687 train + 1,223 val_internal and `exp_4k_v1/` 570 train + 53 val_internal)
via parallel `os.pread` streaming (`mp.get_context("spawn")`, zero full-file parent heap load).

Writes compact `storage: "ustar_tar"` manifests atomically under `/home/catid/distill_vos_env/data/manifests/`
WITHOUT modifying Wave 1 manifests (`val_autolabel.json`, `train_autolabel.json`, `train_distill_clips.json`):
  - `train_autolabel_v2.json`       : Zero-leakage `train_v2` + `exp_4k_v1` train clips
  - `val_autolabel_v2.json`         : Stratified 150-clip held-out subset of `train_v2/val_internal`
                                      (strictly disjoint from ALL train sets incl. DAVIS/MOSE/YTVOS!)
  - `val_autolabel_v2_full.json`    : All leak-free `train_v2/val_internal` + `exp_4k_v1/val_internal`
  - `train_distill_v2_clips.json`   : Combined DAVIS-17 + MOSE + YTVOS-19 + `autolabel_v2` + `autolabel_4k`
                                      + `autolabel_video` + `autolabel_unified`
  - `manifest_stats_v2.json`        : Full audit stats, exclusions, release tag, and SHA256s
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

_DISTILL_ROOT = Path("/home/catid/distill_vos")
if str(_DISTILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DISTILL_ROOT))

from src.data.build_autolabel_manifests import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_EDGE_DATA_ROOT,
    DEFAULT_SPLIT_SEED,
    SCHEMA_VERSION,
    assert_home_path,
    atomic_write_json,
    deterministic_hash,
)
from src.data.leakage_audit import (  # noqa: E402
    audit_manifests as _audit_manifests_gate,
    canonical_video_keys as _canonical_video_keys,
    norm_ds as _leak_norm_ds,
)
from src.data.tar_vos_reader import (  # noqa: E402
    PreadFilePool,
    _is_positive_mask_obs,
    load_jsonl_spans,
)
from src.data.vos_dataset import (  # noqa: E402
    DEFAULT_LABELED_RELEASE_ROOT,
    VOSTrainClipDataset,
    VOSValVideoDataset,
)

# Balanced resampling weights when combining 23k+ train_v2 clips with DAVIS-17 / MOSE / YTVOS-19
DISTILL_V2_RECOMMENDED_WEIGHTS: Dict[str, int] = {
    "davis17": 12,
    "mose": 4,
    "ytvos19": 2,
    "autolabel_v2": 1,
    "autolabel_4k": 2,
    "autolabel_video": 1,
    "autolabel_unified": 2,
}


def _norm_ds(name: str) -> str:
    return _leak_norm_ds(name)


def _extract_id_tokens(dataset: str, raw_id: str) -> Tuple[Set[Tuple[str, str]], Set[str]]:
    """Return `(typed_keys, long_global_stems)` via `leakage_audit.canonical_video_keys`.

    Fixes alias gaps (`trackingnet_b2`, `sav4k`, `pvsg -> vidor`) and avoids the `split('__', 1)[0]`
    bug that injected generic dataset prefixes (`mosev2`, `exp4k`, `sav_000`) into global stems.
    """
    if not raw_id:
        return set(), set()
    return _canonical_video_keys({"source_dataset": dataset, "source_video": str(raw_id)})


def _build_blocklist_from_manifests(
    manifest_paths: Sequence[Tuple[str, Path]],
) -> Tuple[Dict[Tuple[str, str], str], Dict[str, str]]:
    """Build `(typed_key -> source_tag, long_stem -> source_tag)` blocklists from existing manifests."""
    typed_map: Dict[Tuple[str, str], str] = {}
    stem_map: Dict[str, str] = {}
    for tag, mp_path in manifest_paths:
        if not mp_path.is_file():
            continue
        data = json.loads(mp_path.read_text(encoding="utf-8"))
        for v in data.get("videos", []):
            ds_candidates = [str(v.get("dataset", "")), str(v.get("source_dataset", ""))]
            id_candidates = [str(v.get("video_id", "")), str(v.get("source_video", ""))]
            for ds in ds_candidates:
                if not ds:
                    continue
                for raw_id in id_candidates:
                    if not raw_id:
                        continue
                    t_set, s_set = _extract_id_tokens(ds, raw_id)
                    for tk in t_set:
                        typed_map.setdefault(tk, tag)
                    for sk in s_set:
                        stem_map.setdefault(sk, tag)
    return typed_map, stem_map


def _check_blocklist(
    dataset: str,
    video: str,
    clip_id: str,
    typed_map: Mapping[Tuple[str, str], str],
    stem_map: Mapping[str, str],
) -> Optional[str]:
    for raw_id in (video, clip_id):
        t_set, s_set = _extract_id_tokens(dataset, raw_id)
        for tk in t_set:
            if tk in typed_map:
                return typed_map[tk]
        for sk in s_set:
            if sk in stem_map:
                return stem_map[sk]
    return None


def _scan_jsonl_chunk(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: stream a chunk of `.jsonl` spans via `os.pread` and validate TAR offsets & mask tracks."""
    release_root = Path(task["release_root"])
    jsonl_rel: str = task["jsonl_rel"]
    frames_dir_rel: str = task["frames_dir_rel"]
    dataset_label: str = task["dataset_label"]
    source_subset: str = task["source_subset"]
    split_name: str = task["split_name"]
    spans: List[Tuple[int, int]] = task["spans"]
    tar_sizes: Dict[str, int] = task["tar_sizes"]
    is_val: bool = bool(task["is_val"])

    jsonl_path = release_root / jsonl_rel
    fd = os.open(str(jsonl_path), os.O_RDONLY)
    entries: List[Dict[str, Any]] = []
    skipped: Dict[str, int] = collections.Counter()

    try:
        for off, sz in spans:
            raw = os.pread(fd, int(sz), int(off))
            rec = json.loads(raw)
            clip_id = str(rec.get("clip_id") or "")
            n_frames = int(rec.get("frames", 0))
            if n_frames < 2:
                skipped["too_few_frames"] += 1
                continue

            tar_shard = str(rec.get("tar_shard") or "")
            tar_sz = tar_sizes.get(tar_shard, -1)
            if tar_sz <= 0:
                skipped["missing_tar_shard"] += 1
                continue

            is_4k = bool(rec.get("tile_streams"))
            bidx = rec.get("ctx_byte_index") if is_4k else rec.get("frame_byte_index")
            if not bidx or len(bidx) < n_frames:
                skipped["missing_byte_index"] += 1
                continue

            bad_offset = False
            for fi in range(n_frames):
                foff, fsz = int(bidx[fi][0]), int(bidx[fi][1])
                if foff < 0 or fsz <= 0 or (foff + fsz) > tar_sz:
                    bad_offset = True
                    break
            if bad_offset:
                skipped["tar_offset_oob"] += 1
                continue

            # Scan tracks for positive masked frames (no RLE decode needed yet)
            non_empty_set: Set[int] = set()
            n_multiframe_pos = 0
            has_ignore = False
            for tr in rec.get("tracks") or ():
                frames_l = tr.get("frames") or ()
                pos_fs: List[int] = []
                for pos_i, fn in enumerate(frames_l):
                    f_int = int(fn)
                    if not (0 <= f_int < n_frames):
                        continue
                    if _is_positive_mask_obs(tr, pos_i):
                        pos_fs.append(f_int)
                    else:
                        tiers = tr.get("tiers") or ()
                        if pos_i < len(tiers) and str(tiers[pos_i]) == "ignore":
                            has_ignore = True
                if len(pos_fs) >= 2:
                    if not (is_val and min(pos_fs) >= n_frames - 1):
                        n_multiframe_pos += 1
                        non_empty_set.update(pos_fs)

            if n_multiframe_pos == 0 or not non_empty_set:
                skipped["no_multiframe_pos_masks"] += 1
                continue

            # For 4K Scheme D1 context frames, store context dims (960x540 typically) alongside native 4K dims
            full_h = int(rec.get("height", 0))
            full_w = int(rec.get("width", 0))
            if is_4k:
                ctx_h = int(rec.get("ctx_height", 540))
                ctx_w = int(rec.get("ctx_width", 960))
            else:
                ctx_h, ctx_w = full_h, full_w

            entries.append(
                {
                    "uid": f"{dataset_label}/{clip_id}",
                    "dataset": dataset_label,
                    "video_id": clip_id,
                    "split": split_name,
                    "storage": "ustar_tar",
                    "layout": "scheme_d1_4k" if is_4k else "ustar_tar",
                    "data_root": str(release_root),
                    "jsonl_rel": jsonl_rel,
                    "jsonl_offset": int(off),
                    "jsonl_size": int(sz),
                    "frames_dir_rel": frames_dir_rel,
                    "tar_shard": tar_shard,
                    "source_subset": source_subset,
                    "source_dataset": str(rec.get("dataset") or ""),
                    "source_video": str(rec.get("video") or clip_id),
                    "height": ctx_h,
                    "width": ctx_w,
                    "native_height": full_h,
                    "native_width": full_w,
                    "num_frames": n_frames,
                    "num_objects": min(n_multiframe_pos, 16 if is_val else 32),
                    "total_positive_tracks": n_multiframe_pos,
                    "max_eval_objects": 16 if is_val else 32,
                    "has_void_pixels": (has_ignore and not is_val),
                    "non_empty_frames": sorted(non_empty_set),
                }
            )
    finally:
        os.close(fd)

    return {"entries": entries, "skipped": dict(skipped)}


def _scan_partition(
    release_root: Path,
    *,
    release_name: str,
    physical_split: str,
    dataset_label: str,
    split_name: str,
    workers: int,
    chunk_size: int = 512,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    jsonl_rel = f"{release_name}/annotations/{physical_split}.jsonl"
    frames_dir_rel = f"{release_name}/frames"
    jsonl_path = release_root / jsonl_rel
    frames_dir = release_root / frames_dir_rel
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Missing partition JSONL: {jsonl_path}")

    tar_sizes = {p.name: p.stat().st_size for p in frames_dir.glob("*.tar") if p.is_file()}
    spans = load_jsonl_spans(jsonl_path)
    chunks = [spans[i : i + chunk_size] for i in range(0, len(spans), chunk_size)]
    tasks = [
        {
            "release_root": str(release_root),
            "jsonl_rel": jsonl_rel,
            "frames_dir_rel": frames_dir_rel,
            "dataset_label": dataset_label,
            "source_subset": f"{release_name}_{physical_split}",
            "split_name": split_name,
            "spans": ch,
            "tar_sizes": tar_sizes,
            "is_val": (split_name == "val"),
        }
        for ch in chunks
    ]

    ctx = mp.get_context("spawn")
    all_entries: List[Dict[str, Any]] = []
    tot_skipped: Dict[str, int] = collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, max(1, len(tasks))), mp_context=ctx) as ex:
        for res in ex.map(_scan_jsonl_chunk, tasks):
            all_entries.extend(res["entries"])
            for k, v in res["skipped"].items():
                tot_skipped[k] += v
    return all_entries, dict(tot_skipped)


def _select_stratified_subset(
    videos: Sequence[Dict[str, Any]],
    *,
    target_n: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Deterministically pick `target_n` clips stratified proportionally by `source_dataset`."""
    if len(videos) <= target_n:
        return list(videos)
    by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for v in videos:
        by_src[str(v.get("source_dataset", "unknown"))].append(v)
    for ds, lst in by_src.items():
        lst.sort(key=lambda v: deterministic_hash(seed, "val_v2_strat", str(v["uid"])))

    chosen: List[Dict[str, Any]] = []
    chosen_uids: Set[str] = set()
    total = len(videos)
    for ds in sorted(by_src.keys()):
        lst = by_src[ds]
        q = max(1, int(round(target_n * len(lst) / max(total, 1))))
        for v in lst[:q]:
            if len(chosen) < target_n and v["uid"] not in chosen_uids:
                chosen.append(v)
                chosen_uids.add(v["uid"])
    if len(chosen) < target_n:
        rem = [v for v in videos if v["uid"] not in chosen_uids]
        rem.sort(key=lambda v: deterministic_hash(seed, "val_v2_topup", str(v["uid"])))
        chosen.extend(rem[: target_n - len(chosen)])
    chosen.sort(key=lambda v: str(v["uid"]))
    return chosen


def build_trainv2_manifests(
    *,
    release_root: Path = DEFAULT_LABELED_RELEASE_ROOT,
    data_root: Path = DEFAULT_DATA_ROOT,
    edge_data_root: Path = DEFAULT_EDGE_DATA_ROOT,
    split_seed: int = DEFAULT_SPLIT_SEED,
    val_subset_size: int = 150,
    workers: int = 24,
    include_exp4k: bool = True,
    quarantine_json: Optional[Path] = None,
) -> Dict[str, Any]:
    assert_home_path(release_root, "release_root")
    assert_home_path(data_root, "data_root")
    t0 = time.perf_counter()

    ds_json_path = release_root / "dataset.json"
    if not ds_json_path.is_file():
        raise FileNotFoundError(f"Restored release missing dataset.json: {ds_json_path}")
    release_meta = json.loads(ds_json_path.read_text(encoding="utf-8"))
    release_tag = str(release_meta.get("tag", "unknown"))

    quarantine_uids: Set[str] = set()
    if quarantine_json is not None and Path(quarantine_json).is_file():
        q_obj = json.loads(Path(quarantine_json).read_text(encoding="utf-8"))
        quarantine_uids = set(q_obj.get("quarantine_uids") or q_obj.get("all_quarantine_uids") or [])

    # 1. Build strict cross-benchmark blocklists (incl. val_select_proxy.json if present!)
    val_manifest_specs: List[Tuple[str, Path]] = [
        ("val_davis17", edge_data_root / "manifests" / "val_davis17.json"),
        ("val_mose_dev", edge_data_root / "manifests" / "val_mose_dev.json"),
        ("val_ytvos19_dev", edge_data_root / "manifests" / "val_ytvos19_dev.json"),
        ("val_autolabel", data_root / "manifests" / "val_autolabel.json"),
        ("val_select_proxy", data_root / "manifests" / "val_select_proxy.json"),
    ]
    val_typed, val_stems = _build_blocklist_from_manifests(val_manifest_specs)
    existing_train_typed, existing_train_stems = _build_blocklist_from_manifests(
        [
            ("train_edge_vos", edge_data_root / "manifests" / "train_clips.json"),
            ("train_autolabel_r2", data_root / "manifests" / "train_autolabel.json"),
        ]
    )

    # 2. Scan train_v2 and exp_4k_v1 partitions in parallel via os.pread
    tv2_train_raw, sk_tv2_tr = _scan_partition(
        release_root,
        release_name="train_v2",
        physical_split="train",
        dataset_label="autolabel_v2",
        split_name="train",
        workers=workers,
    )
    tv2_val_raw, sk_tv2_va = _scan_partition(
        release_root,
        release_name="train_v2",
        physical_split="val_internal",
        dataset_label="autolabel_v2",
        split_name="val",
        workers=workers,
    )

    e4k_train_raw: List[Dict[str, Any]] = []
    e4k_val_raw: List[Dict[str, Any]] = []
    sk_e4k_tr: Dict[str, int] = {}
    sk_e4k_va: Dict[str, int] = {}
    if include_exp4k and (release_root / "exp_4k_v1" / "annotations" / "train.jsonl").is_file():
        e4k_train_raw, sk_e4k_tr = _scan_partition(
            release_root,
            release_name="exp_4k_v1",
            physical_split="train",
            dataset_label="autolabel_4k",
            split_name="train",
            workers=workers,
        )
        e4k_val_raw, sk_e4k_va = _scan_partition(
            release_root,
            release_name="exp_4k_v1",
            physical_split="val_internal",
            dataset_label="autolabel_4k",
            split_name="val",
            workers=workers,
        )

    # 3. Also block any train_v2/exp_4k_v1 train clip matching val_internal clips (defense-in-depth!)
    val_internal_typed: Dict[Tuple[str, str], str] = {}
    val_internal_stems: Dict[str, str] = {}
    for v in tv2_val_raw + e4k_val_raw:
        t_set, s_set = _extract_id_tokens(v["source_dataset"], v["source_video"])
        for tk in t_set:
            val_internal_typed.setdefault(tk, "val_internal")
        for sk in s_set:
            val_internal_stems.setdefault(sk, "val_internal")

    merged_val_typed = {**val_internal_typed, **val_typed}
    merged_val_stems = {**val_internal_stems, **val_stems}

    # Filter train clips strictly against ALL val sets + optional quarantine list!
    train_v2_clean: List[Dict[str, Any]] = []
    excluded_train_by_reason: Dict[str, int] = collections.Counter()
    for v in tv2_train_raw + e4k_train_raw:
        if quarantine_uids and str(v["uid"]) in quarantine_uids:
            excluded_train_by_reason["quarantine_list"] += 1
            continue
        hit = _check_blocklist(v["source_dataset"], v["source_video"], v["video_id"], merged_val_typed, merged_val_stems)
        if hit is not None:
            excluded_train_by_reason[hit] += 1
            continue
        train_v2_clean.append(v)

    # Filter val_internal clips against ALL existing train sets AND existing val sets (two-way zero leakage!)
    val_v2_clean: List[Dict[str, Any]] = []
    val_v2_all_clean: List[Dict[str, Any]] = []
    excluded_val_by_reason: Dict[str, int] = collections.Counter()
    for v in tv2_val_raw + e4k_val_raw:
        hit_tr = _check_blocklist(
            v["source_dataset"], v["source_video"], v["video_id"], existing_train_typed, existing_train_stems
        )
        if hit_tr is not None:
            excluded_val_by_reason[hit_tr] += 1
            continue
        hit_va = _check_blocklist(v["source_dataset"], v["source_video"], v["video_id"], val_typed, val_stems)
        if hit_va is not None:
            excluded_val_by_reason[hit_va] += 1
            continue
        val_v2_all_clean.append(v)
        if v["dataset"] == "autolabel_v2":
            val_v2_clean.append(v)

    val_v2_subset = _select_stratified_subset(val_v2_clean, target_n=val_subset_size, seed=split_seed)
    train_v2_clean.sort(key=lambda v: str(v["uid"]))
    val_v2_all_clean.sort(key=lambda v: str(v["uid"]))

    # 4. Merge into train_distill_v2_clips.json (DAVIS-17 + MOSE + YTVOS-19 + autolabel_v2 + autolabel_4k + round2 autolabel)
    edge_train = json.loads((edge_data_root / "manifests" / "train_clips.json").read_text(encoding="utf-8"))["videos"]
    edge_train_tagged = [{**v, "data_root": str(edge_data_root)} for v in edge_train]
    r2_train_path = data_root / "manifests" / "train_autolabel.json"
    r2_train = json.loads(r2_train_path.read_text(encoding="utf-8"))["videos"] if r2_train_path.is_file() else []

    combined_raw = sorted(edge_train_tagged + r2_train + train_v2_clean, key=lambda v: str(v["uid"]))
    quarantine_dropped = 0
    if quarantine_uids:
        combined_v2 = [v for v in combined_raw if str(v["uid"]) not in quarantine_uids]
        quarantine_dropped = len(combined_raw) - len(combined_v2)
        if quarantine_dropped:
            excluded_train_by_reason["quarantine_list"] += quarantine_dropped
    else:
        combined_v2 = combined_raw

    # Assert strict UID uniqueness and 0 train/val overlap (metadata + canonical-ID + quarantine gate)
    tr_uids = {v["uid"] for v in combined_v2}
    va_uids = {v["uid"] for v in val_v2_all_clean}
    assert len(tr_uids) == len(combined_v2), "Duplicate UIDs in train_distill_v2_clips!"
    assert not (tr_uids & va_uids), "UID overlap between train_distill_v2_clips and val_autolabel_v2!"

    eval_gate_map: Dict[str, Any] = {
        tag: mp_p for tag, mp_p in val_manifest_specs if mp_p.is_file()
    }
    eval_gate_map["val_autolabel_v2_full"] = {"videos": val_v2_all_clean}
    gate_rep = _audit_manifests_gate(
        {"combined_train": {"videos": combined_v2}},
        eval_gate_map,
        check_media=False,
        quarantine_uids=quarantine_uids or None,
    )
    if not gate_rep["passed"]:
        raise RuntimeError(f"Pre-write leakage gate FAILED: {gate_rep['counts']}")

    dataset_roots = {
        "davis17": str(edge_data_root),
        "mose": str(edge_data_root),
        "ytvos19": str(edge_data_root),
        "autolabel_video": str(data_root),
        "autolabel_unified": str(data_root),
        "autolabel_v2": str(release_root),
        "autolabel_4k": str(release_root),
    }

    def _make_manifest(
        split: str,
        subset: str,
        videos: List[Dict[str, Any]],
        *,
        rec_weights: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "split": split,
            "subset": subset,
            "data_root": str(release_root),
            "dataset_roots": dataset_roots,
            "split_seed": int(split_seed),
            "release_tag": release_tag,
            "num_videos": len(videos),
            "total_frames": sum(int(v["num_frames"]) for v in videos),
            "total_objects": sum(int(v["num_objects"]) for v in videos),
        }
        if rec_weights:
            payload["recommended_dataset_weights"] = rec_weights
        payload["videos"] = videos
        return payload

    m_dir = data_root / "manifests"
    tr_v2_payload = _make_manifest("train", "autolabel_v2", train_v2_clean, rec_weights={"autolabel_v2": 1, "autolabel_4k": 2})
    va_v2_payload = _make_manifest("val", "autolabel_v2_150", val_v2_subset)
    va_v2_full_payload = _make_manifest("val", "autolabel_v2_full", val_v2_all_clean)
    comb_v2_payload = _make_manifest(
        "train", "distill_v2_all", combined_v2, rec_weights=dict(DISTILL_V2_RECOMMENDED_WEIGHTS)
    )

    shas = {
        "train_autolabel_v2.json": atomic_write_json(m_dir / "train_autolabel_v2.json", tr_v2_payload),
        "val_autolabel_v2.json": atomic_write_json(m_dir / "val_autolabel_v2.json", va_v2_payload),
        "val_autolabel_v2_full.json": atomic_write_json(m_dir / "val_autolabel_v2_full.json", va_v2_full_payload),
        "train_distill_v2_clips.json": atomic_write_json(m_dir / "train_distill_v2_clips.json", comb_v2_payload),
    }

    def _by_ds(videos: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for v in videos:
            b = out.setdefault(str(v["dataset"]), {"videos": 0, "frames": 0, "objects": 0})
            b["videos"] += 1
            b["frames"] += int(v["num_frames"])
            b["objects"] += int(v["num_objects"])
        return out

    stats = {
        "schema_version": SCHEMA_VERSION,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "release_tag": release_tag,
        "release_root": str(release_root),
        "split_seed": int(split_seed),
        "raw_partition_counts": {
            "train_v2_train": len(tv2_train_raw),
            "train_v2_val_internal": len(tv2_val_raw),
            "exp_4k_v1_train": len(e4k_train_raw),
            "exp_4k_v1_val_internal": len(e4k_val_raw),
        },
        "scanner_skipped": {
            "train_v2_train": sk_tv2_tr,
            "train_v2_val_internal": sk_tv2_va,
            "exp_4k_v1_train": sk_e4k_tr,
            "exp_4k_v1_val_internal": sk_e4k_va,
        },
        "leakage_firewall_exclusions": {
            "train_excluded_vs_vals": dict(excluded_train_by_reason),
            "val_internal_excluded_vs_existing_splits": dict(excluded_val_by_reason),
        },
        "manifests": {
            "train_autolabel_v2.json": {
                "videos": tr_v2_payload["num_videos"],
                "frames": tr_v2_payload["total_frames"],
                "objects": tr_v2_payload["total_objects"],
                "sha256": shas["train_autolabel_v2.json"],
                "by_dataset": _by_ds(train_v2_clean),
            },
            "val_autolabel_v2.json": {
                "videos": va_v2_payload["num_videos"],
                "frames": va_v2_payload["total_frames"],
                "objects": va_v2_payload["total_objects"],
                "sha256": shas["val_autolabel_v2.json"],
                "by_dataset": _by_ds(val_v2_subset),
            },
            "val_autolabel_v2_full.json": {
                "videos": va_v2_full_payload["num_videos"],
                "frames": va_v2_full_payload["total_frames"],
                "objects": va_v2_full_payload["total_objects"],
                "sha256": shas["val_autolabel_v2_full.json"],
                "by_dataset": _by_ds(val_v2_all_clean),
            },
            "train_distill_v2_clips.json": {
                "videos": comb_v2_payload["num_videos"],
                "frames": comb_v2_payload["total_frames"],
                "objects": comb_v2_payload["total_objects"],
                "sha256": shas["train_distill_v2_clips.json"],
                "recommended_dataset_weights": dict(DISTILL_V2_RECOMMENDED_WEIGHTS),
                "by_dataset": _by_ds(combined_v2),
            },
        },
    }
    atomic_write_json(m_dir / "manifest_stats_v2.json", stats)
    return stats


def sample_verify_v2_manifests(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    edge_data_root: Path = DEFAULT_EDGE_DATA_ROOT,
    release_root: Path = DEFAULT_LABELED_RELEASE_ROOT,
    n_train_samples: int = 32,
    n_val_samples: int = 12,
) -> Dict[str, Any]:
    """Decode real clips end-to-end through VOSTrainClipDataset & VOSValVideoDataset across all shards."""
    import torch

    m_dir = data_root / "manifests"
    ds_tr = VOSTrainClipDataset(
        manifest_path=m_dir / "train_distill_v2_clips.json",
        data_root=edge_data_root,
        clip_len=8,
        crop_hw=(384, 640),
        max_objects=3,
        max_stride=5,
        dataset_roots={"autolabel_v2": release_root, "autolabel_4k": release_root},
    )

    # Sample evenly across every dataset present in train_distill_v2_clips.json
    by_ds: Dict[str, List[int]] = collections.defaultdict(list)
    for pool_idx, vid_idx in enumerate(ds_tr.index_pool):
        by_ds[str(ds_tr.videos[vid_idx]["dataset"])].append(pool_idx)

    per_ds_checked: Dict[str, int] = {}
    t0 = time.perf_counter()
    for ds_name, idxs in sorted(by_ds.items()):
        step = max(1, len(idxs) // max(1, n_train_samples // max(1, len(by_ds))))
        picks = idxs[::step][: max(2, n_train_samples // max(1, len(by_ds)))]
        for p_idx in picks:
            item = ds_tr[p_idx]
            assert item["frames"].shape == (8, 3, 384, 640)
            assert item["masks"].shape == (8, 384, 640)
            assert item["prompt_masks"].shape == (8, 3, 384, 640)
            assert torch.isfinite(item["frames"]).all()
            assert item["valid_objects"].any()
            assert set(item["masks"].unique().tolist()).issubset({0, 1, 2, 3, 255})
            per_ds_checked[ds_name] = per_ds_checked.get(ds_name, 0) + 1
    tr_dt = time.perf_counter() - t0

    ds_va = VOSValVideoDataset(
        manifest_path=m_dir / "val_autolabel_v2.json",
        data_root=release_root,
        max_short_side=480,
        max_long_side=960,
    )
    t1 = time.perf_counter()
    val_checked = 0
    step_v = max(1, len(ds_va) // max(1, n_val_samples))
    for i in range(0, len(ds_va), step_v):
        if val_checked >= n_val_samples:
            break
        item = ds_va[i]
        assert item["frames"].ndim == 4 and item["frames"].shape[1] == 3
        assert item["gt_masks_native"].dtype == np.uint8
        assert not (item["gt_masks_native"] == 255).any(), f"Unexpected void-255 in val_autolabel_v2 {item['uid']}"
        assert len(item["object_ids"]) >= 1 and len(item["object_ids"]) <= 16
        assert item["has_prompt"].any()
        val_checked += 1
    va_dt = time.perf_counter() - t1

    return {
        "train_samples_checked": per_ds_checked,
        "train_decode_seconds": round(tr_dt, 2),
        "train_clips_per_sec_1w": round(sum(per_ds_checked.values()) / max(tr_dt, 1e-6), 2),
        "val_samples_checked": val_checked,
        "val_decode_seconds": round(va_dt, 2),
        "pool_counts": ds_tr.dataset_pool_counts(),
    }


def atomic_swap_release(out_dir: Path, stage_dir: Path) -> Dict[str, Any]:
    """Atomically promote a restored `labeled_video_release` staging tree.

    If `media_sha256` and every frame TAR shard (name + exact byte size) match `out_dir`,
    replaces only annotations, metadata, and companions in-place so existing TAR mtimes are
    preserved (allowing cluster-wide `rsync -a` to skip all 71 GiB of identical TARs!).
    Otherwise atomically swaps the entire directory.
    """
    import shutil

    assert_home_path(out_dir, "out_dir")
    assert_home_path(stage_dir, "stage_dir")
    pid = os.getpid()

    same_media = False
    old_tag: Optional[str] = None
    new_tag: Optional[str] = None
    try:
        new_idx = json.loads((stage_dir / "dataset.json").read_text(encoding="utf-8"))
        new_tag = str(new_idx.get("tag") or "")
        if (out_dir / "dataset.json").is_file():
            old_idx = json.loads((out_dir / "dataset.json").read_text(encoding="utf-8"))
            old_tag = str(old_idx.get("tag") or "")
            if old_idx.get("media_sha256") and old_idx.get("media_sha256") == new_idx.get("media_sha256"):
                same_media = all(
                    {p.name: p.stat().st_size for p in (out_dir / rel / "frames").glob("*.tar")}
                    == {p.name: p.stat().st_size for p in (stage_dir / rel / "frames").glob("*.tar")}
                    for rel in ("train_v2", "exp_4k_v1")
                )
    except Exception:
        same_media = False

    if same_media:
        for rel in ("train_v2", "exp_4k_v1"):
            dst_ann = out_dir / rel / "annotations"
            new_ann = stage_dir / rel / "annotations"
            bak_ann = out_dir / rel / f".annotations.old.{pid}"
            if dst_ann.exists():
                dst_ann.rename(bak_ann)
            new_ann.rename(dst_ann)
            if bak_ann.exists():
                shutil.rmtree(bak_ann)
        overlay_items = (
            "dataset.json",
            "annotation_manifest.json",
            "notices",
            "bdd_visibility",
            "mask_identity",
            "training_evidence",
            "mose_masks",
            "synthetic_reader",
            "synth_prototype_100",
        )
        for item in overlay_items:
            src = stage_dir / item
            if not src.exists():
                continue
            dst = out_dir / item
            bak = out_dir / f".{item}.old.{pid}"
            if dst.exists():
                dst.rename(bak)
            src.rename(dst)
            if bak.exists():
                if bak.is_dir():
                    shutil.rmtree(bak)
                else:
                    bak.unlink()
        shutil.rmtree(stage_dir)
    else:
        bak = out_dir.with_name(f"{out_dir.name}.old.{pid}")
        if out_dir.exists():
            out_dir.rename(bak)
        stage_dir.rename(out_dir)
        if bak.exists():
            shutil.rmtree(bak)

    return {"ok": True, "media_reused": same_media, "old_tag": old_tag, "new_tag": new_tag}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify zero-extraction TAR+RLE manifests for labeled_video_release")
    parser.add_argument("--release-root", type=Path, default=DEFAULT_LABELED_RELEASE_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--edge-data-root", type=Path, default=DEFAULT_EDGE_DATA_ROOT)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--val-subset-size", type=int, default=150)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--no-exp4k", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--sample-verify", type=int, default=0, help="Decode N clips end-to-end to verify TAR+RLE reader")
    parser.add_argument("--swap-stage", type=Path, default=None, help="Atomically swap a restored staging dir into --release-root")
    parser.add_argument("--quarantine-json", type=Path, default=None, help="Optional quarantine JSON (`quarantine_uids`) to drop across all train sources")
    args = parser.parse_args()

    if args.swap_stage is not None:
        res = atomic_swap_release(args.release_root, args.swap_stage)
        print(json.dumps(res))
        return

    if not args.build and args.sample_verify <= 0:
        args.build = True
        args.sample_verify = 32

    if args.build:
        stats = build_trainv2_manifests(
            release_root=args.release_root,
            data_root=args.data_root,
            edge_data_root=args.edge_data_root,
            split_seed=args.split_seed,
            val_subset_size=args.val_subset_size,
            workers=args.workers,
            include_exp4k=not args.no_exp4k,
            quarantine_json=args.quarantine_json,
        )
        print(json.dumps(stats, indent=2))

    if args.sample_verify > 0:
        vres = sample_verify_v2_manifests(
            data_root=args.data_root,
            edge_data_root=args.edge_data_root,
            release_root=args.release_root,
            n_train_samples=args.sample_verify,
        )
        print("SAMPLE_VERIFY_V2_OK:", json.dumps(vres, indent=2))


if __name__ == "__main__":
    main()
