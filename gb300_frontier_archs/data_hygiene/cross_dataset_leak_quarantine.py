#!/usr/bin/env python3
"""Drop-in quarantine for cross-dataset train/val duplicates (read-only on manifests; never edits val).

Usage (works identically on gemini1/gemini2 /dev/shm caches and on walnut `$HOME/second/data/vos_cache`):
    python cross_dataset_leak_quarantine.py --manifest <train_manifest.json> [--write-exclusions out.txt]

In code:
    from cross_dataset_leak_quarantine import load_blocklist, blocked_clip_ids, zero_weight_blocked
    bl = load_blocklist()
    ids = blocked_clip_ids(manifest_path, bl)            # exact manifest clip_ids to exclude
    n = zero_weight_blocked(train_ds, bl)                 # VOSMemmapDataset stop-gap: sample_weights[idx] = 0

Matching (any hit => blocked): clip window id in `blocked_train_windows`, OR (dataset, video) in
`blocked_train_videos`, OR upstream recording_key in `blocked_train_videos[*].recording_key`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_BLOCKLIST = Path(__file__).resolve().parent / "cross_dataset_leak_blocklist.json"


def load_blocklist(path: str | Path = DEFAULT_BLOCKLIST) -> dict:
    bl = json.loads(Path(path).read_text())
    if bl.get("schema") != "cross_dataset_leak_blocklist.v1":
        raise ValueError(f"unexpected blocklist schema {bl.get('schema')}")
    bl["_videos"] = {(v["dataset"], v["video"]) for v in bl["blocked_train_videos"]}
    bl["_recs"] = {v["recording_key"] for v in bl["blocked_train_videos"]}
    bl["_wins"] = {w.split(":", 1)[1] for w in bl["blocked_train_windows"]}  # strip release prefix
    return bl


def window_of_clip_id(clip_id: str) -> str:
    """`train_v2:vidor__x__f1_n19:tr3:f0` -> `vidor__x__f1_n19` (also handles ids containing ':')."""
    parts = str(clip_id).split(":")
    if len(parts) >= 4 and parts[-2].startswith("tr") and parts[-1].startswith("f"):
        return ":".join(parts[1:-2])
    return str(clip_id)


def is_blocked(bl: dict, dataset: str, video: str, recording_key: str, clip_id: str) -> bool:
    return (
        window_of_clip_id(clip_id) in bl["_wins"]
        or (dataset, video) in bl["_videos"]
        or (recording_key in bl["_recs"])
    )


def blocked_clip_ids(manifest_path: str | Path, bl: dict, cache_root: str | Path | None = None) -> list[str]:
    mp = Path(manifest_path)
    m = json.loads(mp.read_text())
    root = Path(cache_root) if cache_root else Path(m.get("cache_root", mp.parent))
    out = []
    for s in m["shards"]:
        rel = Path(s["path"])
        meta = json.loads(((rel if rel.is_absolute() else root / rel) / "meta.json").read_text())
        for c in meta["clips"]:
            if is_blocked(bl, c["dataset"], c["video"], c.get("recording_key", ""), c["clip_id"]):
                out.append(c["clip_id"])
    return out


def zero_weight_blocked(ds, bl: dict) -> int:
    """Stop-gap for `VOSMemmapDataset`: zero the loss weight of blocked clips (exposes clip_ids/recording_keys).

    NOTE: they are still *sampled*; the proper fix is dropping them from the manifest/sampler.
    """
    n = 0
    for i, (cid, rk) in enumerate(zip(ds.clip_ids, ds.recording_keys)):
        if window_of_clip_id(cid) in bl["_wins"] or rk in bl["_recs"]:
            ds.sample_weights[i] = 0.0
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--blocklist", default=str(DEFAULT_BLOCKLIST))
    ap.add_argument("--write-exclusions", default=None)
    ap.add_argument("--cache-root", default=None, help="override manifest cache_root (e.g. /dev/shm/gb300_vos/vos_cache)")
    a = ap.parse_args()
    bl = load_blocklist(a.blocklist)
    ids = blocked_clip_ids(a.manifest, bl, a.cache_root)
    print(json.dumps({"manifest": a.manifest, "blocked_clips": len(ids), "examples": ids[:5]}, indent=1))
    if a.write_exclusions:
        Path(a.write_exclusions).write_text("\n".join(ids) + "\n")


if __name__ == "__main__":
    main()
