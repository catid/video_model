#!/usr/bin/env python3
"""Deterministic, GT-only, SHA-256-locked `Probe48` stratified validation manifest builder.

Selects exactly 48 videos from the frozen 325-video validation cohort:
  - 6 DAVIS-2017 videos (out of 30)
  - 21 LVOS v2 videos (out of 140)
  - 21 SA-V videos (out of 155)

ZERO checkpoint predictions or scores are ever read or used. Stratification relies
exclusively on frozen ground-truth structural metadata:
  - `length_bucket`: "short" (< dataset median n_frames) vs "long" (>= dataset median)
  - `obj_bucket`: "single" (n_objects == 1) vs "multi" (n_objects >= 2)
  - `reapp_bucket`:
      * DAVIS-2017: "reapp_0" (0 GT reappearances) vs "reapp_1plus" (>= 1)
      * LVOS v2 & SA-V: "reapp_0" (0), "reapp_1" (1), "reapp_2plus" (>= 2)

Within each dataset, cell quotas are assigned by deterministic Hamilton largest-remainder
proportional allocation (guaranteeing >= 1 video in every represented reappearance class),
and picks within each cell use midpoint quantile spacing over videos sorted deterministically
by `(n_scored_frames, n_reapp_events, n_frames, n_objects, recording_key)`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Sequence

# Resolve `eval_vos_streaming.py` from sibling staged/ or repo results_vos/
_SCRIPT_DIR = Path(__file__).resolve().parent
_CANDIDATE_EVAL_DIRS = [
    _SCRIPT_DIR.parent / "staged" / "results_vos",
    _SCRIPT_DIR.parent / "results_vos",
]
for _d in _CANDIDATE_EVAL_DIRS:
    if (_d / "eval_vos_streaming.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
        break

import eval_vos_streaming as evs  # type: ignore[import-not-found]

TARGET_COUNTS: dict[str, int] = {
    "davis2017": 6,
    "lvos_v2": 21,
    "sav": 21,
}


def _collect_gt_stats_from_jsonl(
    jsonl_path: Path,
    tasks: Sequence[evs.VideoTask],
) -> dict[str, dict[str, int]]:
    """Read ONLY ground-truth visibility (`gt_visible`) from an archived `per_frame.jsonl` (zero predictions!)."""
    by_track: dict[tuple[str, str, int], list[tuple[int, bool]]] = defaultdict(list)
    with jsonl_path.open("r") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            row = json.loads(s)
            # Strictly read ONLY structural GT fields — NEVER j/f/jf/occ_prob/pred_area!
            by_track[(str(row["dataset"]), str(row["video_id"]), int(row["object_id"]))].append(
                (int(row["frame_idx"]), bool(row["gt_visible"]))
            )

    tracks = {(t.dataset, t.video_id, int(oid)) for t in tasks for oid in t.object_ids}
    if set(by_track) != tracks:
        raise RuntimeError("Archived object tracks differ from the frozen validation cohort")
    stats: dict[str, dict[str, int]] = {}
    for t in tasks:
        n_abs = 0
        n_reapp = 0
        n_seen_frames = 0
        for oid in t.object_ids:
            seq = by_track.get((t.dataset, t.video_id, int(oid)))
            if seq is None:
                raise KeyError(f"Missing GT rows in {jsonl_path} for {t.recording_key} oid={oid}")
            seq.sort(key=lambda kv: kv[0])
            if len({i for i, _ in seq}) != len(seq) or not (0 < seq[0][0] <= seq[-1][0] < t.n_frames):
                raise RuntimeError(f"Duplicate or invalid GT frame in {t.recording_key} oid={oid}")
            n_seen_frames += len(seq)
            prev_vis = True  # Prompt frame p is always GT-visible by construction
            for _fi, vis in seq:
                if not vis:
                    n_abs += 1
                elif not prev_vis:
                    n_reapp += 1
                prev_vis = vis
        if n_seen_frames != int(t.expected_scored_object_frames):
            raise RuntimeError(
                f"GT frame count mismatch for {t.recording_key}: "
                f"jsonl={n_seen_frames} != discovered={t.expected_scored_object_frames}"
            )
        stats[t.recording_key] = {
            "n_absent_frames": n_abs,
            "n_reapp_events": n_reapp,
        }
    return stats


def _collect_gt_stats_from_disk(tasks: Sequence[evs.VideoTask]) -> dict[str, dict[str, int]]:
    """Compute exact GT absence and reappearance counts directly from disk GT masks (zero JSONL needed)."""
    stats: dict[str, dict[str, int]] = {}
    for t in tasks:
        vin, gt_loader = t.build_inputs()
        n_abs = 0
        n_reapp = 0
        for obj in vin.objects:
            oid = int(obj.object_id)
            p_idx = int(obj.prompt_frame_idx)
            prev_vis = True
            for fi in vin.eval_frame_indices:
                if fi <= p_idx:
                    continue
                vis = bool(gt_loader.load_frame_gt(fi, oid).any())
                if not vis:
                    n_abs += 1
                elif not prev_vis:
                    n_reapp += 1
                prev_vis = vis
        gt_loader._palette_cache.clear()
        stats[t.recording_key] = {
            "n_absent_frames": n_abs,
            "n_reapp_events": n_reapp,
        }
    return stats


def _reapp_bucket(dataset: str, n_reapp_events: int) -> str:
    if dataset == "davis2017":
        return "reapp_1plus" if n_reapp_events >= 1 else "reapp_0"
    if n_reapp_events <= 0:
        return "reapp_0"
    if n_reapp_events == 1:
        return "reapp_1"
    return "reapp_2plus"


def _hamilton_quotas(
    cell_counts: Mapping[tuple[str, str, str], int],
    target_k: int,
    *,
    min_one_reapp_classes: bool = True,
) -> dict[tuple[str, str, str], int]:
    """Deterministic Hamilton largest-remainder proportional allocation across cells."""
    total = sum(cell_counts.values())
    if target_k > total:
        raise ValueError(f"target_k={target_k} exceeds population={total}")
    cells = sorted(cell_counts.keys())
    exact = {c: (float(target_k) * float(cell_counts[c]) / float(total)) for c in cells}
    quotas = {c: int(math.floor(exact[c])) for c in cells}
    rem_budget = target_k - sum(quotas.values())

    # Deterministic largest-remainder order (tie-break by cell tuple)
    remainders = sorted(
        cells,
        key=lambda c: (-(exact[c] - quotas[c]), -cell_counts[c], c),
    )
    for c in remainders:
        if rem_budget <= 0:
            break
        if quotas[c] < cell_counts[c]:
            quotas[c] += 1
            rem_budget -= 1

    # Guarantee every represented reappearance class has >= 1 selected video (e.g. DAVIS reapp_1plus)
    if min_one_reapp_classes:
        by_reapp: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for c in cells:
            by_reapp[c[2]].append(c)
        for rb, r_cells in sorted(by_reapp.items()):
            if sum(quotas[c] for c in r_cells) == 0:
                # Pick largest cell in this reappearance class
                add_c = sorted(r_cells, key=lambda c: (-cell_counts[c], c))[0]
                # Borrow 1 slot from the cell with largest excess above exact quota (and quota >= 2)
                donors = [c for c in cells if quotas[c] >= 2 and c[2] != rb]
                if not donors:
                    donors = [c for c in cells if quotas[c] >= 2]
                donor_c = sorted(donors, key=lambda c: (-(quotas[c] - exact[c]), -quotas[c], c))[0]
                quotas[donor_c] -= 1
                quotas[add_c] += 1

    assert sum(quotas.values()) == target_k
    for c in cells:
        assert 0 <= quotas[c] <= cell_counts[c]
    return quotas


def _midpoint_quantile_pick(items: Sequence[dict[str, Any]], m: int) -> list[dict[str, Any]]:
    """Deterministically pick `m` items from `len(items)` sorted items at midpoint quantiles."""
    c = len(items)
    if m <= 0:
        return []
    if m >= c:
        return list(items)
    chosen_idx: list[int] = []
    used: set[int] = set()
    for j in range(m):
        idx = int(math.floor(((j + 0.5) * float(c)) / float(m)))
        idx = max(0, min(c - 1, idx))
        while idx in used and idx + 1 < c:
            idx += 1
        while idx in used and idx - 1 >= 0:
            idx -= 1
        used.add(idx)
        chosen_idx.append(idx)
    return [items[i] for i in sorted(chosen_idx)]


def build_probe48_manifest(
    *,
    data_root: Path,
    val_manifest: Path,
    val_blocklist: Path,
    gt_per_frame_jsonl: Path | None = None,
) -> dict[str, Any]:
    tasks, firewall = evs.discover_val_videos(
        evs.ALL_DATASETS,
        data_root=data_root,
        val_manifest_path=val_manifest,
        val_blocklist_path=val_blocklist,
        protocol="official",
        sav_fps=6,
    )
    population = {ds: sum(t.dataset == ds for t in tasks) for ds in TARGET_COUNTS}
    if population != {"davis2017": 30, "lvos_v2": 140, "sav": 155}:
        raise RuntimeError(f"Expected the complete frozen 325-video cohort, got {population}")
    gt_stats = (
        _collect_gt_stats_from_jsonl(gt_per_frame_jsonl, tasks)
        if gt_per_frame_jsonl is not None
        else _collect_gt_stats_from_disk(tasks)
    )

    by_ds: dict[str, list[evs.VideoTask]] = defaultdict(list)
    for t in tasks:
        by_ds[t.dataset].append(t)

    selected_videos: list[dict[str, Any]] = []
    strata_summary: dict[str, Any] = {}

    for ds in ("davis2017", "lvos_v2", "sav"):
        ds_tasks = sorted(by_ds[ds], key=lambda t: t.recording_key)
        med_len = float(statistics.median([t.n_frames for t in ds_tasks]))
        cells: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for t in ds_tasks:
            st = gt_stats[t.recording_key]
            lb = "short" if float(t.n_frames) < med_len else "long"
            ob = "single" if int(t.n_objects) == 1 else "multi"
            rb = _reapp_bucket(ds, int(st["n_reapp_events"]))
            cell_key = (lb, ob, rb)
            cells[cell_key].append(
                {
                    "dataset": t.dataset,
                    "video_id": t.video_id,
                    "recording_key": t.recording_key,
                    "n_frames": int(t.n_frames),
                    "n_objects": int(t.n_objects),
                    "n_scored_frames": int(t.expected_scored_object_frames),
                    "n_absent_frames": int(st["n_absent_frames"]),
                    "n_reapp_events": int(st["n_reapp_events"]),
                    "stratum": {
                        "length": lb,
                        "objects": ob,
                        "reappearance": rb,
                    },
                }
            )

        cell_counts = {ck: len(v) for ck, v in cells.items()}
        quotas = _hamilton_quotas(cell_counts, TARGET_COUNTS[ds], min_one_reapp_classes=True)

        ds_selected: list[dict[str, Any]] = []
        cell_report: dict[str, dict[str, int]] = {}
        for ck in sorted(cells.keys()):
            ordered = sorted(
                cells[ck],
                key=lambda d: (
                    int(d["n_scored_frames"]),
                    int(d["n_reapp_events"]),
                    int(d["n_frames"]),
                    int(d["n_objects"]),
                    str(d["recording_key"]),
                ),
            )
            picked = _midpoint_quantile_pick(ordered, quotas[ck])
            ds_selected.extend(picked)
            cell_report["/".join(ck)] = {
                "population": len(ordered),
                "selected": len(picked),
            }

        ds_selected.sort(key=lambda d: str(d["recording_key"]))
        selected_videos.extend(ds_selected)
        strata_summary[ds] = {
            "median_n_frames": med_len,
            "population_videos": len(ds_tasks),
            "selected_videos": len(ds_selected),
            "selected_objects": sum(int(d["n_objects"]) for d in ds_selected),
            "selected_scored_frames": sum(int(d["n_scored_frames"]) for d in ds_selected),
            "selected_reapp_events": sum(int(d["n_reapp_events"]) for d in ds_selected),
            "selected_absent_frames": sum(int(d["n_absent_frames"]) for d in ds_selected),
            "cells": cell_report,
        }

    selected_videos.sort(key=lambda d: str(d["recording_key"]))
    per_ds_counts: dict[str, dict[str, int]] = {}
    for ds in ("davis2017", "lvos_v2", "sav"):
        sub = [v for v in selected_videos if v["dataset"] == ds]
        per_ds_counts[ds] = {
            "n_videos": len(sub),
            "n_objects": sum(int(v["n_objects"]) for v in sub),
            "n_scored_frames": sum(int(v["n_scored_frames"]) for v in sub),
        }

    canon_sha = evs.compute_subset_manifest_sha256(selected_videos)
    manifest = {
        "schema_version": 1,
        "subset_name": "probe48_v1",
        "description": (
            "Canonical deterministic 48-video stratified validation probe (6 DAVIS-17 + 21 LVOS v2 + 21 SA-V) "
            "built strictly from frozen GT structural metadata (length, object count, reappearance count) with "
            "ZERO fitting to any checkpoint. Use paired video-level bootstrap vs control; full 325-video eval "
            "is still required for final promotion decisions."
        ),
        "protocol": "official",
        "sav_fps": 6,
        "source_val_manifest_sha256": firewall.val_manifest_sha256,
        "canonical_subset_sha256": canon_sha,
        "expected_counts": {
            "n_videos": len(selected_videos),
            "n_objects": sum(int(v["n_objects"]) for v in selected_videos),
            "n_scored_frames": sum(int(v["n_scored_frames"]) for v in selected_videos),
            "per_dataset": per_ds_counts,
        },
        "selection_rule": {
            "method": "hamilton_largest_remainder_plus_midpoint_quantile",
            "zero_checkpoint_fitting": True,
            "target_per_dataset": dict(TARGET_COUNTS),
            "axes": [
                "length_bucket (short < median_n_frames, long >= median_n_frames)",
                "obj_bucket (single == 1, multi >= 2)",
                "reapp_bucket (davis: 0 vs 1+; lvos/sav: 0 vs 1 vs 2+)",
            ],
            "within_cell_sort_key": [
                "n_scored_frames",
                "n_reapp_events",
                "n_frames",
                "n_objects",
                "recording_key",
            ],
        },
        "strata_summary": strata_summary,
        "videos": selected_videos,
    }
    if canon_sha != "c316865a4f9ef1d93dad44caf428a1681c5238002d8dadbcf16a7891d8037e73":
        raise RuntimeError(f"Probe48 v1 differs from the frozen canonical selection: {canon_sha}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build canonical SHA-256-locked Probe48 manifest")
    ap.add_argument("--data-root", type=Path, default=evs.DEFAULT_DATA_ROOT)
    ap.add_argument("--val-manifest", type=Path, default=Path("/home/catid/second/data/manifests/val_videos.json"))
    ap.add_argument("--val-blocklist", type=Path, default=Path("/home/catid/second/data/manifests/val_blocklist.json"))
    ap.add_argument(
        "--gt-per-frame-jsonl",
        type=Path,
        default=None,
        help="Optional archived per_frame.jsonl to read ONLY GT visibility (`gt_visible`) faster than decoding all PNGs",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output probe48_manifest.json path")
    args = ap.parse_args()

    manifest = build_probe48_manifest(
        data_root=args.data_root,
        val_manifest=args.val_manifest,
        val_blocklist=args.val_blocklist,
        gt_per_frame_jsonl=args.gt_per_frame_jsonl,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "canonical_subset_sha256": manifest["canonical_subset_sha256"],
                "expected_counts": manifest["expected_counts"],
                "strata_summary": {
                    ds: {k: v for k, v in info.items() if k != "cells"}
                    for ds, info in manifest["strata_summary"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
