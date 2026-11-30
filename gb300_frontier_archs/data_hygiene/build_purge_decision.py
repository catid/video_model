#!/usr/bin/env python3
"""Build the `physical.train.exclusions.v1` decision that removes the cross-dataset val-duplicate windows
from the packed annotation release, then dry-run the dataset team's own `filter_annotations.build`
into /dev/shm (NEVER writes into the release/source dirs, NEVER pushes).

    python build_purge_decision.py --source <packed annotations dir (manifest.json + chunks/)> \
        --out-dir /dev/shm/leakage_audit/purge [--run-filter]

Provenance of every excluded row: `cross_dataset_leak_blocklist.json` (`blocked_train_windows`, tier-1/1b pixel-identical
footage vs Primary val LVOS-v2 videos). Rows are bound by full row SHA-256 + parent manifest SHA-256 exactly like the
LaSOT-test purge (`evidence/lasot_test_overlap/physical-exclusions.json`, release dataset-2026.11.26.25).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET_QUALITY = Path("/home/catid/video/autolabel_video/hnet_video")
REASON = ("Visually confirmed same-source-video/sibling footage overlap with frozen validation split "
          "({splits}: {val}); train video {ds}:{video}")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _scan_chunk(job):
    path, wanted, rows_expected = job
    out, n = {}, 0
    with gzip.open(path, "rb") as fh:
        for raw in fh:
            n += 1
            i = raw.find(b'"clip_id":')
            # clip_id is the first key written by the packer, but parse robustly
            row = json.loads(raw) if i < 0 or i > 64 else None
            cid = row["clip_id"] if row else json.loads(b"{" + raw[i:i + 200].split(b",", 1)[0] + b"}")["clip_id"]
            if cid in wanted:
                row = row or json.loads(raw)
                out[cid] = {"row_sha256": sha(raw), "tracks": len(row.get("tracks", [])), "dataset": row.get("dataset"),
                            "video": row.get("video")}
    if n != rows_expected:
        raise RuntimeError(f"{path}: expected {rows_expected} rows, read {n}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--blocklist", type=Path, default=HERE / "cross_dataset_leak_blocklist.json")
    ap.add_argument("--out-dir", type=Path, default=Path("/dev/shm/leakage_audit/purge"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--run-filter", action="store_true")
    a = ap.parse_args()
    if str(a.out_dir).startswith(("/home", "/models")):
        raise SystemExit("keep scratch in /dev/shm (disks are full)")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    bl = json.loads(a.blocklist.read_text())
    win2key = {w.split(":", 1)[1]: (w.split(":", 1)[0], vk) for w, vk in bl["blocked_train_window_video"].items()}
    vid_info = {f'{v["dataset"]}:{v["video"]}': v for v in bl["blocked_train_videos"]}
    parent_raw = (a.source / "manifest.json").read_bytes()
    parent_sha = sha(parent_raw)
    parent = json.loads(parent_raw)

    wanted = {rel: {w for w, (r, _) in win2key.items() if r == rel} for rel in ("train_v2", "exp_4k_v1")}
    jobs, keys = [], []
    for key, part in parent["partitions"].items():
        rel, split = key.split("/")
        if split != "train" or not wanted[rel]:
            continue
        for c in part["chunks"]:
            jobs.append((str(a.source / "chunks" / (c["sha256"] + ".jsonl.gz")), wanted[rel], c["rows"]))
            keys.append(rel)
    ctx = mp.get_context("spawn")
    found = defaultdict(dict)
    with ctx.Pool(min(a.workers, 16, len(jobs))) as pool:
        for rel, res in zip(keys, pool.map(_scan_chunk, jobs, chunksize=4)):
            found[rel].update(res)
    missing = {rel: sorted(wanted[rel] - set(found[rel])) for rel in wanted if wanted[rel] - set(found[rel])}
    if missing:
        raise SystemExit(f"windows from the blocklist absent in this packed release (already removed or wrong parent): {missing}")

    # evidence fingerprints = sha256 of the uncompressed content of the evidence files shipped with this audit
    ev_files = [HERE / "cross_dataset_leak_blocklist.json", *sorted((HERE / "contact_sheets").glob("*.jpg"))]  # (report excluded: it quotes this decision's sha)
    evidence = sorted({sha(f.read_bytes()) for f in ev_files if f.exists()})
    exclude = []
    for rel in ("train_v2", "exp_4k_v1"):
        for w, info in sorted(found[rel].items()):
            _, vk = win2key[w]
            v = vid_info[vk]
            val = ",".join(v["matched_eval_videos"]) if v else "see evidence"
            splits = ",".join(
                "val_videos.json" if sp == "val" else "custom_val_videos.json"
                for sp in v.get("eval_splits", ["val"])
            )
            exclude.append({"release": rel, "split": "train", "clip_id": w, "row_sha256": info["row_sha256"],
                            "reasons": [REASON.format(splits=splits, val=val, ds=info["dataset"], video=info["video"])]})
    decision = {"version": "physical.train.exclusions.v1", "parent_manifest_sha256": parent_sha,
                "evidence_sha256": evidence, "exclude": exclude}
    dpath = a.out_dir / "physical-exclusions.json"
    raw = (json.dumps(decision, indent=1, sort_keys=True) + "\n").encode()
    dpath.write_bytes(raw)
    dsha = sha(raw)
    summary = {"parent_manifest_sha256": parent_sha, "decision": str(dpath), "decision_sha256": dsha,
               "rows_excluded": len(exclude), "tracks_in_excluded_rows": sum(i["tracks"] for r in found.values() for i in r.values()),
               "by_release": {r: len(v) for r, v in found.items()}, "evidence_files": len(evidence),
               "parent_partitions": {k: v["rows"] for k, v in parent["partitions"].items()}}
    print(json.dumps(summary, indent=1))
    (a.out_dir / "decision_summary.json").write_text(json.dumps(summary, indent=1))
    if a.run_filter:
        sys.path.insert(0, str(DATASET_QUALITY))
        from dataset_quality import filter_annotations as fa  # the dataset team's own sanctioned tool
        dest = a.out_dir / "annotations"
        if dest.exists():
            raise SystemExit(f"{dest} exists; remove it first (scratch only)")
        res = fa.build(a.source, dpath, dest, parent_sha=parent_sha, decision_sha=dsha, workers=min(a.workers, 16))
        print(json.dumps(res, indent=1))
        (a.out_dir / "filter_result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
