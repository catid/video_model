#!/usr/bin/env python3
"""Deterministic Stratified Paired Video-Level Bootstrap Comparator for `Probe48` (and full 325-video evals).

Implements Astra-6.3 §4.15 statistically sound paired comparison between a `treatment` run
and a fixed `control` run:
  - Resampling unit = **video** (keeping all objects & frames within a video clustered together).
  - Resamples videos WITH replacement *within each dataset* (`davis2017`, `lvos_v2`, `sav`)
    using a deterministic NumPy PCG64 RNG (`--seed`), evaluating both `treatment` and `control`
    on the exact same resampled video multiset.
  - Computes exact DAVIS-style object-averaged `J&F` (primary protocol view: `merged` for
    DAVIS/LVOS, `independent` for SA-V; or `--view independent`), `absent_FP`, `reapp_J`,
    and event-weighted `JF_reappear@{1,5,10}` per dataset & equal-weighted 3-dataset macro!
  - Optionally validates strict cohort completeness & canonical SHA-256 against `--subset-manifest`
    (e.g. `probe48_manifest.json`).

Note: `Probe48` paired bootstrap is a fast screening tool; final promotion decisions still
require full 325-video evaluation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MULTI_OBJECT_MERGE_DATASETS: frozenset[str] = frozenset({"davis2017", "lvos_v2"})
REAPPEAR_WINDOWS: tuple[int, ...] = (1, 5, 10)


def _resolve_jsonl_path(path: Path) -> Path:
    p = Path(path)
    if p.is_dir():
        cand = p / "per_frame.jsonl"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Directory {p} does not contain per_frame.jsonl")
    if not p.is_file():
        raise FileNotFoundError(f"per_frame.jsonl not found: {p}")
    return p


def _load_video_stats_from_jsonl(
    jsonl_path: Path,
    *,
    view: str = "primary",
    allowed_rks: set[str] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate per-frame JSONL rows into per-video sufficient statistics (zero loss of exactness!)."""
    by_track: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    with jsonl_path.open("r") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            row = json.loads(s)
            ds = str(row["dataset"])
            vid = str(row["video_id"])
            rk = f"{ds}:{vid}"
            if allowed_rks is not None and rk not in allowed_rks:
                continue
            by_track[(ds, vid, int(row["object_id"]))].append(row)

    by_video_tracks: dict[tuple[str, str], list[tuple[int, list[dict[str, Any]]]]] = defaultdict(list)
    for (ds, vid, oid), rows in by_track.items():
        rows.sort(key=lambda r: int(r["frame_idx"]))
        by_video_tracks[(ds, vid)].append((oid, rows))

    video_stats: dict[tuple[str, str], dict[str, Any]] = {}
    for (ds, vid), tracks in sorted(by_video_tracks.items()):
        use_merged = (view == "primary") and (ds in MULTI_OBJECT_MERGE_DATASETS)
        obj_j_sum = 0.0
        obj_f_sum = 0.0
        n_objects = 0
        n_scored_frames = 0
        absent_fp_sum = 0
        absent_n = 0
        reapp_j_sum = 0.0
        reapp_n = 0
        reapp_events: dict[int, list[float]] = {w: [] for w in REAPPEAR_WINDOWS}
        obj_keys: list[int] = []
        alignment = hashlib.sha256()

        for oid, rows in sorted(tracks, key=lambda kv: kv[0]):
            if not rows:
                continue
            n_f = len(rows)
            indices = [int(r["frame_idx"]) for r in rows]
            if len(set(indices)) != n_f:
                raise RuntimeError(f"Duplicate frame in {ds}:{vid} object {oid}")
            alignment.update(json.dumps([oid, indices, [bool(r["gt_visible"]) for r in rows]]).encode())
            n_objects += 1
            n_scored_frames += n_f
            obj_keys.append(int(oid))

            has_m = use_merged and ("j_merged" in rows[0]) and ("f_merged" in rows[0])
            j_key = "j_merged" if has_m else "j"
            f_key = "f_merged" if has_m else "f"
            jf_key = "jf_merged" if (has_m and "jf_merged" in rows[0]) else "jf"

            j_arr = np.array([float(r[j_key]) for r in rows], dtype=np.float64)
            f_arr = np.array([float(r[f_key]) for r in rows], dtype=np.float64)
            jf_arr = (
                np.array([float(r[jf_key]) for r in rows], dtype=np.float64)
                if jf_key in rows[0]
                else 0.5 * (j_arr + f_arr)
            )
            gt_vis = np.array([bool(r["gt_visible"]) for r in rows], dtype=bool)
            pred_area = np.array([int(r.get("pred_area", 0)) for r in rows], dtype=np.int64)

            obj_j_sum += float(j_arr.mean())
            obj_f_sum += float(f_arr.mean())

            abs_mask = ~gt_vis
            absent_n += int(abs_mask.sum())
            absent_fp_sum += int((abs_mask & (pred_area > 0)).sum())

            # Reappearance frames (after first absence) + exact Pro6k event-weighted JF_reappear@{1,5,10}
            seen_abs = False
            for idx in range(n_f):
                if not gt_vis[idx]:
                    seen_abs = True
                elif seen_abs:
                    reapp_j_sum += float(j_arr[idx])
                    reapp_n += 1

            prev_vis = np.concatenate([[True], gt_vis[:-1]])
            ev_indices = np.nonzero(gt_vis & ~prev_vis)[0]
            for e in ev_indices.tolist():
                for w in REAPPEAR_WINDOWS:
                    seg = jf_arr[e : min(e + w, n_f)]
                    if seg.size > 0:
                        reapp_events[w].append(float(seg.mean()))

        video_stats[(ds, vid)] = {
            "dataset": ds,
            "video_id": vid,
            "recording_key": f"{ds}:{vid}",
            "object_ids": tuple(obj_keys),
            "alignment": alignment.hexdigest(),
            "n_objects": n_objects,
            "n_scored_frames": n_scored_frames,
            "obj_j_sum": obj_j_sum,
            "obj_f_sum": obj_f_sum,
            "obj_jf_sum": 0.5 * (obj_j_sum + obj_f_sum),
            "absent_fp_sum": absent_fp_sum,
            "absent_n": absent_n,
            "reapp_j_sum": reapp_j_sum,
            "reapp_n": reapp_n,
            "reapp_ev_sum": {w: float(sum(reapp_events[w])) for w in REAPPEAR_WINDOWS},
            "reapp_ev_n": {w: len(reapp_events[w]) for w in REAPPEAR_WINDOWS},
        }
    return video_stats


def _summarize_bootstrap_deltas(
    ctrl_val: float | None,
    treat_val: float | None,
    deltas: np.ndarray,
) -> dict[str, Any]:
    finite = deltas[np.isfinite(deltas)]
    if ctrl_val is None or treat_val is None or finite.size == 0:
        return {
            "control": ctrl_val,
            "treatment": treat_val,
            "delta": None,
            "delta_pp": None,
            "ci95_low_pp": None,
            "ci95_high_pp": None,
            "se_pp": None,
            "p_treat_gt_ctrl": None,
            "p_two_sided": None,
        }
    point = float(treat_val - ctrl_val)
    lo, hi = np.percentile(finite, [2.5, 97.5])
    se = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    p_gt = float(np.mean(finite > 0.0))
    # Ties belong to both tails, so an identical pair gives p=1.
    p_two = float(min(1.0, 2.0 * min(np.mean(finite >= 0.0), np.mean(finite <= 0.0))))
    return {
        "control": round(float(ctrl_val), 6),
        "treatment": round(float(treat_val), 6),
        "delta": round(point, 6),
        "delta_pp": round(100.0 * point, 4),
        "ci95_low_pp": round(100.0 * float(lo), 4),
        "ci95_high_pp": round(100.0 * float(hi), 4),
        "se_pp": round(100.0 * se, 4),
        "p_treat_gt_ctrl": round(p_gt, 5),
        "p_two_sided": round(p_two, 5),
    }


def _safe_ratio(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray:
    num_a = np.asarray(num, dtype=np.float64)
    den_a = np.asarray(den, dtype=np.float64)
    out = np.full(np.broadcast_shapes(num_a.shape, den_a.shape), np.nan, dtype=np.float64)
    mask = den_a > 0.0
    out[mask] = np.broadcast_to(num_a, out.shape)[mask] / np.broadcast_to(den_a, out.shape)[mask]
    return out


def run_paired_video_bootstrap(
    control_jsonl: Path,
    treatment_jsonl: Path,
    *,
    subset_manifest: Path | None = None,
    view: str = "primary",
    n_bootstrap: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run stratified paired video-level bootstrap comparing `treatment_jsonl` vs `control_jsonl`."""
    ctrl_p = _resolve_jsonl_path(control_jsonl)
    treat_p = _resolve_jsonl_path(treatment_jsonl)

    allowed_rks: set[str] | None = None
    manifest_info: dict[str, Any] | None = None
    manifest_videos: dict[str, Mapping[str, Any]] = {}
    if subset_manifest is not None:
        mp = Path(subset_manifest).resolve()
        mdata = json.loads(mp.read_text())
        allowed_rks = {str(v["recording_key"]) for v in mdata["videos"]}
        manifest_videos = {str(v["recording_key"]): v for v in mdata["videos"]}
        canonical = [
            {k: entry[k] for k in ("recording_key", "n_objects", "n_scored_frames")}
            for _, entry in sorted(manifest_videos.items())
        ]
        digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if len(canonical) != len(mdata["videos"]) or digest != mdata.get("canonical_subset_sha256"):
            raise RuntimeError("Subset manifest canonical_subset_sha256 mismatch or duplicate video")
        manifest_info = {
            "path": str(mp),
            "subset_name": mdata.get("subset_name", mp.stem),
            "canonical_subset_sha256": mdata.get("canonical_subset_sha256"),
            "expected_counts": mdata.get("expected_counts"),
        }

    ctrl_stats = _load_video_stats_from_jsonl(ctrl_p, view=view, allowed_rks=allowed_rks)
    treat_stats = _load_video_stats_from_jsonl(treat_p, view=view, allowed_rks=allowed_rks)

    ctrl_keys = set(ctrl_stats.keys())
    treat_keys = set(treat_stats.keys())
    if ctrl_keys != treat_keys:
        only_c = sorted(ctrl_keys - treat_keys)[:5]
        only_t = sorted(treat_keys - ctrl_keys)[:5]
        raise RuntimeError(
            f"Unmatched video sets between control ({len(ctrl_keys)}) and treatment ({len(treat_keys)}): "
            f"only_control={only_c}, only_treatment={only_t}"
        )
    if not ctrl_keys:
        raise RuntimeError("No matching videos found between control and treatment inputs")

    if allowed_rks is not None:
        actual_rks = {f"{ds}:{vid}" for ds, vid in ctrl_keys}
        if actual_rks != allowed_rks:
            missing_m = sorted(allowed_rks - actual_rks)[:10]
            raise RuntimeError(
                f"Subset manifest coverage mismatch: actual={len(actual_rks)} != expected={len(allowed_rks)} "
                f"(missing={missing_m})"
            )

    for k in sorted(ctrl_keys):
        cs, ts = ctrl_stats[k], treat_stats[k]
        if cs["alignment"] != ts["alignment"]:
            raise RuntimeError(
                f"Video {k} object/frame alignment mismatch between control and treatment: "
                f"ctrl=({cs['object_ids']}, {cs['n_scored_frames']}) vs "
                f"treat=({ts['object_ids']}, {ts['n_scored_frames']})"
            )
        rk = cs["recording_key"]
        if rk in manifest_videos:
            mv = manifest_videos[rk]
            if int(cs["n_objects"]) != int(mv["n_objects"]) or int(cs["n_scored_frames"]) != int(mv["n_scored_frames"]):
                raise RuntimeError(
                    f"Subset manifest count mismatch on {rk}: "
                    f"actual=({cs['n_objects']}obj, {cs['n_scored_frames']}f) != "
                    f"manifest=({mv['n_objects']}obj, {mv['n_scored_frames']}f)"
                )

    by_ds: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for ds, vid in sorted(ctrl_keys):
        by_ds[ds].append((ds, vid))
    datasets = sorted(by_ds.keys())

    rng = np.random.default_rng(int(seed))
    b_cnt = max(1, int(n_bootstrap))

    per_dataset_out: dict[str, Any] = {}
    macro_ctrl_jf_list: list[float] = []
    macro_treat_jf_list: list[float] = []
    macro_boot_jf_deltas: list[np.ndarray] = []
    macro_ctrl_abs_list: list[float] = []
    macro_treat_abs_list: list[float] = []
    macro_boot_abs_deltas: list[np.ndarray] = []
    macro_ctrl_r5_list: list[float] = []
    macro_treat_r5_list: list[float] = []
    macro_boot_r5_deltas: list[np.ndarray] = []
    per_video_deltas: list[dict[str, Any]] = []

    for ds in datasets:
        vkeys = by_ds[ds]
        nv = len(vkeys)

        def _vec(stats_map: Mapping[tuple[str, str], dict[str, Any]], key: str) -> np.ndarray:
            return np.array([float(stats_map[vk][key]) for vk in vkeys], dtype=np.float64)

        def _vec_ev(stats_map: Mapping[tuple[str, str], dict[str, Any]], key: str, w: int) -> np.ndarray:
            return np.array([float(stats_map[vk][key][w]) for vk in vkeys], dtype=np.float64)

        n_obj = _vec(ctrl_stats, "n_objects")
        c_jf_sum, t_jf_sum = _vec(ctrl_stats, "obj_jf_sum"), _vec(treat_stats, "obj_jf_sum")
        c_j_sum, t_j_sum = _vec(ctrl_stats, "obj_j_sum"), _vec(treat_stats, "obj_j_sum")
        c_f_sum, t_f_sum = _vec(ctrl_stats, "obj_f_sum"), _vec(treat_stats, "obj_f_sum")
        c_abs_fp, t_abs_fp = _vec(ctrl_stats, "absent_fp_sum"), _vec(treat_stats, "absent_fp_sum")
        abs_n = _vec(ctrl_stats, "absent_n")
        c_rj_sum, t_rj_sum = _vec(ctrl_stats, "reapp_j_sum"), _vec(treat_stats, "reapp_j_sum")
        reapp_n = _vec(ctrl_stats, "reapp_n")

        for i, vk in enumerate(vkeys):
            cjf_v = float(c_jf_sum[i] / max(1.0, n_obj[i]))
            tjf_v = float(t_jf_sum[i] / max(1.0, n_obj[i]))
            per_video_deltas.append(
                {
                    "recording_key": f"{vk[0]}:{vk[1]}",
                    "dataset": vk[0],
                    "video_id": vk[1],
                    "n_objects": int(n_obj[i]),
                    "n_scored_frames": int(ctrl_stats[vk]["n_scored_frames"]),
                    "ctrl_jf": round(cjf_v, 6),
                    "treat_jf": round(tjf_v, 6),
                    "delta_jf_pp": round(100.0 * (tjf_v - cjf_v), 4),
                }
            )

        # Multinomial video counts per bootstrap draw: shape (B, nv), exact O(B * nv) vectorized!
        weights = rng.multinomial(nv, np.full(nv, 1.0 / float(nv), dtype=np.float64), size=b_cnt).astype(np.float64)

        b_n_obj = weights @ n_obj
        b_c_jf = _safe_ratio(weights @ c_jf_sum, b_n_obj)
        b_t_jf = _safe_ratio(weights @ t_jf_sum, b_n_obj)
        b_d_jf = b_t_jf - b_c_jf

        b_c_j = _safe_ratio(weights @ c_j_sum, b_n_obj)
        b_t_j = _safe_ratio(weights @ t_j_sum, b_n_obj)
        b_c_f = _safe_ratio(weights @ c_f_sum, b_n_obj)
        b_t_f = _safe_ratio(weights @ t_f_sum, b_n_obj)

        b_abs_n = weights @ abs_n
        b_d_abs = _safe_ratio(weights @ t_abs_fp, b_abs_n) - _safe_ratio(weights @ c_abs_fp, b_abs_n)

        b_reapp_n = weights @ reapp_n
        b_d_rj = _safe_ratio(weights @ t_rj_sum, b_reapp_n) - _safe_ratio(weights @ c_rj_sum, b_reapp_n)

        pt_c_jf = float(c_jf_sum.sum() / n_obj.sum())
        pt_t_jf = float(t_jf_sum.sum() / n_obj.sum())
        pt_c_j = float(c_j_sum.sum() / n_obj.sum())
        pt_t_j = float(t_j_sum.sum() / n_obj.sum())
        pt_c_f = float(c_f_sum.sum() / n_obj.sum())
        pt_t_f = float(t_f_sum.sum() / n_obj.sum())
        pt_c_abs = float(c_abs_fp.sum() / abs_n.sum()) if abs_n.sum() > 0 else None
        pt_t_abs = float(t_abs_fp.sum() / abs_n.sum()) if abs_n.sum() > 0 else None
        pt_c_rj = float(c_rj_sum.sum() / reapp_n.sum()) if reapp_n.sum() > 0 else None
        pt_t_rj = float(t_rj_sum.sum() / reapp_n.sum()) if reapp_n.sum() > 0 else None

        ds_metrics: dict[str, Any] = {
            "n_videos": nv,
            "n_objects": int(n_obj.sum()),
            "n_scored_frames": int(sum(ctrl_stats[vk]["n_scored_frames"] for vk in vkeys)),
            "J_and_F": _summarize_bootstrap_deltas(pt_c_jf, pt_t_jf, b_d_jf),
            "J": _summarize_bootstrap_deltas(pt_c_j, pt_t_j, b_t_j - b_c_j),
            "F": _summarize_bootstrap_deltas(pt_c_f, pt_t_f, b_t_f - b_c_f),
            "absent_FP": _summarize_bootstrap_deltas(pt_c_abs, pt_t_abs, b_d_abs),
            "reapp_J": _summarize_bootstrap_deltas(pt_c_rj, pt_t_rj, b_d_rj),
        }

        for w in REAPPEAR_WINDOWS:
            c_es = _vec_ev(ctrl_stats, "reapp_ev_sum", w)
            t_es = _vec_ev(treat_stats, "reapp_ev_sum", w)
            en = _vec_ev(ctrl_stats, "reapp_ev_n", w)
            b_en = weights @ en
            b_d_ev = _safe_ratio(weights @ t_es, b_en) - _safe_ratio(weights @ c_es, b_en)
            pt_c_ev = float(c_es.sum() / en.sum()) if en.sum() > 0 else None
            pt_t_ev = float(t_es.sum() / en.sum()) if en.sum() > 0 else None
            ds_metrics[f"JF_reappear@{w}"] = _summarize_bootstrap_deltas(pt_c_ev, pt_t_ev, b_d_ev)
            if w == 5 and pt_c_ev is not None and pt_t_ev is not None:
                macro_ctrl_r5_list.append(pt_c_ev)
                macro_treat_r5_list.append(pt_t_ev)
                macro_boot_r5_deltas.append(b_d_ev)

        per_dataset_out[ds] = ds_metrics
        macro_ctrl_jf_list.append(pt_c_jf)
        macro_treat_jf_list.append(pt_t_jf)
        macro_boot_jf_deltas.append(b_d_jf)
        if pt_c_abs is not None and pt_t_abs is not None:
            macro_ctrl_abs_list.append(pt_c_abs)
            macro_treat_abs_list.append(pt_t_abs)
            macro_boot_abs_deltas.append(b_d_abs)

    macro_d_jf = np.mean(np.stack(macro_boot_jf_deltas, axis=0), axis=0)
    macro_out: dict[str, Any] = {
        "datasets": datasets,
        "n_videos": len(ctrl_keys),
        "n_objects": int(sum(s["n_objects"] for s in ctrl_stats.values())),
        "n_scored_frames": int(sum(s["n_scored_frames"] for s in ctrl_stats.values())),
        "J_and_F": _summarize_bootstrap_deltas(
            float(np.mean(macro_ctrl_jf_list)),
            float(np.mean(macro_treat_jf_list)),
            macro_d_jf,
        ),
    }
    if macro_boot_abs_deltas:
        macro_d_abs = np.nanmean(np.stack(macro_boot_abs_deltas, axis=0), axis=0)
        macro_out["absent_FP"] = _summarize_bootstrap_deltas(
            float(np.mean(macro_ctrl_abs_list)),
            float(np.mean(macro_treat_abs_list)),
            macro_d_abs,
        )
    if macro_boot_r5_deltas:
        macro_d_r5 = np.nanmean(np.stack(macro_boot_r5_deltas, axis=0), axis=0)
        macro_out["JF_reappear@5"] = _summarize_bootstrap_deltas(
            float(np.mean(macro_ctrl_r5_list)),
            float(np.mean(macro_treat_r5_list)),
            macro_d_r5,
        )

    per_video_deltas.sort(key=lambda d: d["delta_jf_pp"])
    n_improved = sum(1 for d in per_video_deltas if d["delta_jf_pp"] > 1e-6)
    n_regressed = sum(1 for d in per_video_deltas if d["delta_jf_pp"] < -1e-6)
    n_tied = len(per_video_deltas) - n_improved - n_regressed

    return {
        "schema_version": 1,
        "method": "stratified_paired_video_bootstrap",
        "promotion_note": (
            "Probe48 paired video-level bootstrap is for rapid screening/triage only; "
            "final promotion decisions require full 325-video evaluation."
        ),
        "control": str(ctrl_p),
        "treatment": str(treat_p),
        "view": view,
        "n_bootstrap": b_cnt,
        "seed": int(seed),
        "subset_manifest": manifest_info,
        "macro": macro_out,
        "datasets": per_dataset_out,
        "video_win_loss": {
            "n_improved": n_improved,
            "n_tied": n_tied,
            "n_regressed": n_regressed,
            "top5_gains": list(reversed(per_video_deltas[-5:])),
            "top5_drops": per_video_deltas[:5],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stratified paired video-level bootstrap for Probe48 / streaming VOS")
    ap.add_argument("--control", type=Path, required=True, help="Control per_frame.jsonl or output dir")
    ap.add_argument("--treatment", type=Path, required=True, help="Treatment per_frame.jsonl or output dir")
    ap.add_argument("--subset-manifest", type=Path, default=None, help="Optional probe48_manifest.json for strict filtering/validation")
    ap.add_argument("--view", choices=("primary", "independent"), default="primary")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    rep = run_paired_video_bootstrap(
        args.control,
        args.treatment,
        subset_manifest=args.subset_manifest,
        view=args.view,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    txt = json.dumps(rep, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
