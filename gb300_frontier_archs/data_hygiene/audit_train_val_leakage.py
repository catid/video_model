#!/usr/bin/env python3
"""Train/val/test leakage auditor (READ-ONLY on every dataset / manifest).

Subcommands
-----------
  meta     sVOS metadata / ID / alias / blocklist / forbidden-source audit
  pixels   sVOS decoded-frame exact-hash + perceptual (dHash + 16x16 cosine, flip-invariant) audit
  fineweb  FineWeb-10B shard disjointness + exact 32/64-token n-gram val-vs-train overlap

All scratch goes to /dev/shm/leakage_audit/. Never writes to dataset dirs.
Memory hygiene: streaming / pread / np.memmap only; worker pools use spawn and <=16 procs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCRATCH = Path("/dev/shm/leakage_audit")
VOS_ROOT = Path("/dev/shm/gb300_vos")
RELEASE_ROOT = Path("/models/video_scaleup/dataset_quality_readback")
EVAL_BLOCKLIST = Path("/models/video_scaleup/manifests/eval_blocklist.json")
RECORDING_SPLITS_DIR = Path("/home/catid/video/autolabel_video/hnet_video")

FORBIDDEN_DATASET_TOKENS = (
    "ego4d", "epic", "vost", "visor", "ava_videos", "hacs", "imagenet_vid", "youtube_vis",
    "ytvis", "uvo", "vipseg", "youtube_vos", "ytvos", "got10k", "got-10k", "vasttrack",
    "saco", "sa_co", "tao_amodal", "finevideo",
)
# Path components (case-insensitive, exact component match) that identify forbidden upstream sources
FORBIDDEN_PATH_COMPONENTS = {"ava", "hacs", "ego4d", "epic-kitchens", "epic_kitchens", "visor", "vost",
                             "uvo", "vipseg", "got-10k", "got10k", "vasttrack", "imagenet_vid",
                             "youtube-vis", "youtube-vos", "ytvis", "ytvos", "finevideo", "tao_amodal"}

_SAV_RE = re.compile(r"sav_(\d{6})(?!\d)")
_YT_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_STRIP_SUFFIX_RES = [
    re.compile(p)
    for p in (
        r"\.(mp4|avi|mov|mkv|webm|jpg|png)$",
        r"_ext[12]$",
        r"-seg\d+_\d+$", r"_seg\d+(_\d+)?$",
        r"_source_\d+$",
        r"_\d+_\d+to\d+$",
        r"_c\d{3}$",
        r"_(clip|obj|t|tr|track|f)\d+$",
        r"_trimmed$",
    )
]


# ----------------------------------------------------------------------------------------------
# Normalisation helpers (pure; unit-tested in test_leakage_audit.py)
# ----------------------------------------------------------------------------------------------
def norm_stem(video: str) -> str:
    """Lower-case basename with clip/segment/object/track/extension suffixes stripped."""
    base = str(video).strip().rstrip("/").rsplit("/", 1)[-1].lower()
    changed = True
    while changed:
        changed = False
        for rx in _STRIP_SUFFIX_RES:
            nb = rx.sub("", base)
            if nb != base and nb:
                base, changed = nb, True
    return base


def sav_id(video: str) -> str | None:
    m = _SAV_RE.search(str(video))
    return f"sav_{m.group(1)}" if m else None


def parse_cache_clip_id(clip_id: str) -> tuple[str, str]:
    """`train_v2:vidor__1011__...:tr1:f0` -> (release, record_clip_id)."""
    parts = str(clip_id).split(":")
    if len(parts) >= 4 and parts[-2].startswith("tr") and parts[-1].startswith("f"):
        return parts[0], ":".join(parts[1:-2])
    return "", str(clip_id)


def _recording_fn():
    sys.path.insert(0, str(RECORDING_SPLITS_DIR))
    sys.path.insert(0, str(RECORDING_SPLITS_DIR / "dataset_quality"))
    try:
        from dataset_quality.recording_splits import recording  # type: ignore
        return recording
    except Exception as exc:  # pragma: no cover
        print(f"[warn] upstream recording() unavailable ({exc}); using dataset:video", flush=True)
        return lambda ds, v: (ds, v)


def alias_keys(dataset: str, video: str, recording=None) -> dict[str, str]:
    """All identity aliases used for overlap matching."""
    ds, vid = str(dataset), str(video)
    out = {"exact": f"{ds}:{vid}"}
    if recording is not None:
        try:
            fam, cid = recording(ds, vid)
            out["recording"] = f"{fam}:{cid}"
        except Exception:
            out["recording"] = f"{ds}:{vid}"
    st = norm_stem(vid)
    out["ds_stem"] = f"{ds}:{st}"
    # cross-dataset stem only when it is distinctive (>=8 chars, not purely numeric)
    if len(st) >= 8 and not st.isdigit():
        out["xstem"] = st
    s = sav_id(vid)
    if s:
        out["sav"] = s
    return out


# ----------------------------------------------------------------------------------------------
# META
# ----------------------------------------------------------------------------------------------
_KEY_RES = {k: re.compile(rb'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % k.encode()) for k in ("clip_id", "dataset", "video")}


def _parse_prefix(buf: bytes) -> dict | None:
    out = {}
    for k, rx in _KEY_RES.items():
        m = rx.search(buf)
        if not m:
            return None
        out[k] = json.loads(b'"' + m.group(1) + b'"')
    return out


def iter_release_records(jsonl: Path):
    """Yield {clip_id,dataset,video} for each line, reading only a prefix via pread."""
    idx_path = jsonl.with_suffix(".idx.npy")
    if not idx_path.exists():
        idx_path = Path(str(jsonl) + ".idx.npy")
    size = jsonl.stat().st_size
    if idx_path.exists():
        idx = np.load(idx_path)
        if idx.dtype.names and "offset" in idx.dtype.names:
            spans = [(int(o), int(o) + int(s)) for o, s in zip(idx["offset"], idx["size"])]
        else:
            offs = idx.astype(np.int64).ravel()
            if offs[-1] != size:
                offs = np.append(offs, size)
            spans = [(int(offs[i]), int(offs[i + 1])) for i in range(len(offs) - 1)]
        fd = os.open(jsonl, os.O_RDONLY)
        try:
            for a, b in spans:
                assert 0 <= a < b <= size, (jsonl, a, b, size)
                buf = os.pread(fd, min(16384, b - a), a)
                rec = _parse_prefix(buf.split(b'"tracks"', 1)[0]) or _parse_prefix(buf)
                if rec is None:
                    rec = json.loads(os.pread(fd, b - a, a))
                    rec = {k: rec.get(k) for k in ("clip_id", "dataset", "video")}
                yield rec
        finally:
            os.close(fd)
    else:
        with open(jsonl, "rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                yield {k: rec.get(k) for k in ("clip_id", "dataset", "video")}


def load_cache_split(manifest: Path):
    m = json.loads(manifest.read_text())
    clips, missing = [], []
    for s in m["shards"]:
        meta = VOS_ROOT / "vos_cache" / s["path"] / "meta.json"
        if not meta.exists():
            missing.append(s["path"])
            continue
        for i, c in enumerate(json.loads(meta.read_text())["clips"]):
            c["_shard"], c["_row"] = s["path"], i
            clips.append(c)
    return m, clips, missing


def cmd_meta(args):
    t0 = time.time()
    recording = _recording_fn()
    man = VOS_ROOT / "manifests"
    train_m, train_local, train_missing = load_cache_split(man / "train_manifest_v4.json")
    val_m, val_clips, val_missing = load_cache_split(man / "val_videos.json")
    cval_m, cval_clips, cval_missing = load_cache_split(man / "custom_val_videos.json")
    rel_tag = train_m.get("lfs_release_tag", "dataset-2026.11.26.27")
    rel_dir = RELEASE_ROOT / rel_tag
    report: dict = {"release_tag": rel_tag, "release_dir": str(rel_dir)}

    # ---- full train record universe from the release JSONLs the manifest was built from
    train_records = []
    sha_check = {}
    for rel, want in train_m["release_jsonl_sha256"].items():
        p = rel_dir / rel / "annotations" / "train.jsonl"
        sha_check[rel] = {"path": str(p), "expected": want, "exists": p.exists()}
        if not p.exists():
            continue
        if args.verify_sha:
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            sha_check[rel]["actual"] = h.hexdigest()
            sha_check[rel]["match"] = h.hexdigest() == want
        n = 0
        for r in iter_release_records(p):
            r["release"] = rel
            train_records.append(r)
            n += 1
        sha_check[rel]["records"] = n
    report["release_jsonls"] = sha_check
    rel_ids = {(r["release"], r["clip_id"]) for r in train_records}
    # local train cache clips must all map to a release record (proves the JSONL universe is the source)
    unmapped = [c["clip_id"] for c in train_local if parse_cache_clip_id(c["clip_id"]) not in rel_ids]
    report["train_local_cache_clips"] = len(train_local)
    report["train_local_unmapped_to_release"] = len(unmapped)
    report["train_local_unmapped_examples"] = unmapped[:10]
    report["train_manifest_num_clips"] = train_m["num_clips"]
    report["train_missing_local_shards"] = len(train_missing)
    report["train_release_records"] = len(train_records)
    report["train_release_dataset_counts"] = dict(Counter(r["dataset"] for r in train_records))

    # ---- build alias index for train
    train_alias: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in train_records:
        for kind, key in alias_keys(r["dataset"], r["video"], recording).items():
            lst = train_alias[kind][key]
            if len(lst) < 3:
                lst.append(f'{r["release"]}:{r["clip_id"]}')
    for c in train_local:  # cache-side recording keys as well (converter's own canonicalisation)
        train_alias["cache_recording_key"][c["recording_key"]].append(c["clip_id"])

    def overlap(clips, name):
        res = {}
        hits_by_kind = defaultdict(list)
        for c in clips:
            ak = alias_keys(c["dataset"], c["video"], recording)
            ak["cache_recording_key"] = c["recording_key"]
            for kind, key in ak.items():
                if key in train_alias.get(kind, {}):
                    hits_by_kind[kind].append(
                        {"val_clip": c["clip_id"], "dataset": c["dataset"], "video": c["video"], "key": key,
                         "train_examples": train_alias[kind][key][:3]})
        for kind, hits in hits_by_kind.items():
            res[kind] = {"n_val_clips": len(hits), "n_keys": len({h["key"] for h in hits}), "examples": hits[:25]}
        report[f"overlap_{name}"] = res
        return res

    ov_val = overlap(val_clips, "val_primary")
    ov_cval = overlap(cval_clips, "custom_val")
    # val vs custom-val overlap (eval-set double counting, informational)
    vk = {alias_keys(c["dataset"], c["video"], recording)["recording"] for c in val_clips}
    report["val_vs_customval_recording_overlap"] = sorted(
        {alias_keys(c["dataset"], c["video"], recording)["recording"] for c in cval_clips} & vk)[:50]

    # ---- shard path / byte-range disjointness
    tr_paths = {s["path"] for s in train_m["shards"]}
    va_paths = {s["path"] for s in val_m["shards"]} | {s["path"] for s in cval_m["shards"]}
    report["shard_path_overlap"] = sorted(tr_paths & va_paths)
    report["shard_dir_prefixes"] = {
        "train": sorted({p.split("/")[0] for p in tr_paths}),
        "val": sorted({s["path"].split("/")[0] for s in val_m["shards"]}),
        "custom_val": sorted({s["path"].split("/")[0] for s in cval_m["shards"]}),
    }
    real = {}
    for p in sorted(tr_paths | va_paths):
        d = VOS_ROOT / "vos_cache" / p / "rgb.bin"
        if d.exists():
            st = d.stat()
            real[p] = (st.st_dev, st.st_ino)
    inode_groups = defaultdict(list)
    for p, k in real.items():
        inode_groups[k].append(p)
    report["shared_inode_rgb_bins"] = [v for v in inode_groups.values() if len(v) > 1]

    # ---- eval_blocklist.json (autolabel 2,093-pair eval firewall)
    bl = json.loads(EVAL_BLOCKLIST.read_text())
    bl_pairs = set()
    for ds, vids in bl.get("blocked_videos", {}).items():
        for v in vids:
            bl_pairs.add(f"{ds}:{v}")
            bl_pairs.add(f"{ds}:{norm_stem(v)}")
    bl_stems = set()
    for _k, vals in bl.get("blocked_stems", {}).items():
        for v in vals:
            bl_stems.add(str(v).lower())
    bl_hits = []
    for r in train_records:
        ak = alias_keys(r["dataset"], r["video"], recording)
        vid_low = str(r["video"]).lower()
        hit = None
        if ak["exact"] in bl_pairs or ak["ds_stem"] in bl_pairs or ak.get("recording") in bl_pairs:
            hit = "pair"
        elif ak.get("xstem") in bl_stems or norm_stem(r["video"]) in bl_stems:
            hit = "stem"
        else:
            for tok in re.split(r"[/_]", vid_low):
                if len(tok) >= 30 and tok in bl_stems:  # argoverse UUIDs etc.
                    hit = "uuid"
                    break
        if hit:
            bl_hits.append({"train": f'{r["release"]}:{r["clip_id"]}', "dataset": r["dataset"], "video": r["video"],
                            "hit": hit})
    report["eval_blocklist"] = {"path": str(EVAL_BLOCKLIST), "n_pairs": len(bl_pairs) // 2 if bl_pairs else 0,
                                "n_stems": len(bl_stems), "train_hits": len(bl_hits),
                                "train_hit_examples": bl_hits[:40],
                                "train_hit_by_dataset": dict(Counter(h["dataset"] for h in bl_hits))}

    # ---- forbidden sources
    forb = []
    for r in train_records:
        ds_low = str(r["dataset"]).lower()
        comps = {x.lower() for x in re.split(r"[/]", str(r["video"]))}
        bad = [t for t in FORBIDDEN_DATASET_TOKENS if t in ds_low] + sorted(comps & FORBIDDEN_PATH_COMPONENTS)
        if bad:
            forb.append({"train": f'{r["release"]}:{r["clip_id"]}', "dataset": r["dataset"], "video": r["video"],
                         "tokens": bad})
    report["forbidden_sources"] = {"n_hits": len(forb), "examples": forb[:40],
                                   "by_token": dict(Counter(t for f in forb for t in f["tokens"]))}
    burst_groups = Counter(str(r["video"]).split("/")[0] for r in train_records if r["dataset"] == "burst")
    report["burst_train_source_groups"] = dict(burst_groups)
    tn = Counter(str(r["video"]).split("/")[0] for r in train_records if r["dataset"].startswith("trackingnet"))
    report["trackingnet_train_partitions"] = dict(tn)
    report["elapsed_s"] = round(time.time() - t0, 2)

    out = SCRATCH / "meta_report.json"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    # concise stdout
    short = {k: v for k, v in report.items() if not k.startswith("overlap_") and k not in ("eval_blocklist", "forbidden_sources")}
    print(json.dumps(short, indent=1, default=str)[:6000])
    for name in ("overlap_val_primary", "overlap_custom_val"):
        print(name, {k: (v["n_val_clips"], v["n_keys"]) for k, v in report[name].items()})
    print("eval_blocklist", {k: v for k, v in report["eval_blocklist"].items() if k != "train_hit_examples"})
    print("forbidden", {k: v for k, v in report["forbidden_sources"].items() if k != "examples"})
    print("wrote", out)


# ----------------------------------------------------------------------------------------------
# FINEWEB
# ----------------------------------------------------------------------------------------------
FW_DIR = Path("/home/catid/b300-training-data/b300bench-fineweb-gpt2-10b")
FW_SCRATCH = SCRATCH / "fw"
FW_MAGIC = 20240520
FW_HDR = 1024
EOS = 50256
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_C0 = np.uint64(0x9E3779B97F4A7C15)
_LEVEL_CONSTS = [(np.uint64(a), np.uint64(b)) for a, b in (
    (0xBF58476D1CE4E5B9, 0x94D049BB133111EB), (0xD6E8FEB86659FD93, 0xA0761D6478BD642F),
    (0xE7037ED1A0B428DB, 0x8EBC6AF09C88C6E3), (0x589965CC75374CC3, 0x1D8E4E27C47D124F),
    (0xCA5A826395121157, 0xFF51AFD7ED558CCD), (0xC4CEB9FE1A85EC53, 0x2545F4914F6CDD1D))]


def fw_read_header(path):
    h = np.fromfile(path, dtype="<i4", count=256)
    return int(h[0]), int(h[1]), int(h[2])


def fw_tokens(path):
    magic, ver, n = fw_read_header(path)
    if magic != FW_MAGIC:
        raise ValueError(f"bad magic {magic} in {path}")
    if os.path.getsize(path) != FW_HDR + 2 * n:
        raise ValueError(f"size/header mismatch {path}: size={os.path.getsize(path)} n={n}")
    return np.memmap(path, dtype="<u2", mode="r", offset=FW_HDR, shape=(n,))


def window_hashes(tok: np.ndarray, levels: int):
    """Order-sensitive 64-bit hash of every length-2**levels window (stride 1) via vectorised doubling.

    Returns list h[k] for k in 0..levels where h[k][i] hashes tok[i:i+2**k]; len(h[k]) = N-2**k+1.
    """
    with np.errstate(over="ignore"):
        h = (tok.astype(np.uint64) + np.uint64(1)) * _C0
        h ^= h >> np.uint64(29)
        out = [h]
        n = 1
        for k in range(levels):
            a, b = _LEVEL_CONSTS[k]
            m = len(h) - n
            nh = h[:m] * a + h[n:n + m] * b
            nh ^= nh >> np.uint64(31)
            nh *= _C0
            nh ^= nh >> np.uint64(29)
            h, n = nh, n * 2
            out.append(h)
    return out


FW_BITS = 34  # prefilter bitmap = 2**34 bits = 2 GiB (page-cache shared across workers)


def _bm_idx(h):
    return h >> np.uint64(64 - FW_BITS)


def _bm_test(bm, h):
    idx = _bm_idx(h)
    return ((bm[(idx >> np.uint64(3)).astype(np.int64)] >> (idx & np.uint64(7)).astype(np.uint8)) & np.uint8(1)).astype(bool)


def fw_build_index(index_file: Path, tag: str):
    """Hash all 32- and 64-token windows of the index split; write sorted unique hashes + bitmaps."""
    FW_SCRATCH.mkdir(parents=True, exist_ok=True)
    tok = np.asarray(fw_tokens(index_file))
    info = {"index_file": str(index_file), "tokens": int(len(tok))}
    for n, lv in ((32, 5), (64, 6)):
        hs = window_hashes(tok, lv)[lv]
        # windows spanning an EOS other than at position 0 contain a doc boundary
        eos_cum = np.concatenate([[0], np.cumsum(tok == EOS, dtype=np.int64)])
        in_doc = (eos_cum[n + np.arange(len(hs)) - 0] - eos_cum[1 + np.arange(len(hs))]) == 0  # EOS only allowed at window start
        order = np.argsort(hs, kind="stable")
        hs_sorted = hs[order]
        first = np.concatenate([[True], hs_sorted[1:] != hs_sorted[:-1]])
        U = hs_sorted[first]
        first_pos = order[first].astype(np.int64)
        inv = np.cumsum(first) - 1  # sorted-order -> U index
        pos_to_u = np.empty(len(hs), dtype=np.int64)
        pos_to_u[order] = inv
        bm = np.zeros(1 << (FW_BITS - 3), dtype=np.uint8)
        idx = _bm_idx(U)
        np.bitwise_or.at(bm, (idx >> np.uint64(3)).astype(np.int64), (np.uint8(1) << (idx & np.uint64(7)).astype(np.uint8)))
        np.save(FW_SCRATCH / f"{tag}_U{n}.npy", U)
        np.save(FW_SCRATCH / f"{tag}_first_pos{n}.npy", first_pos)
        np.save(FW_SCRATCH / f"{tag}_pos_to_u{n}.npy", pos_to_u.astype(np.uint32))
        np.save(FW_SCRATCH / f"{tag}_in_doc{n}.npy", np.packbits(in_doc))
        bm.tofile(FW_SCRATCH / f"{tag}_bm{n}.bin")
        np.zeros(len(U), dtype=np.uint8).tofile(FW_SCRATCH / f"{tag}_seen{n}.bin")
        info[f"n{n}"] = {"windows": int(len(hs)), "unique": int(len(U))}
        del hs, order, hs_sorted, bm, pos_to_u
    (FW_SCRATCH / f"{tag}_info.json").write_text(json.dumps(info))
    return info


def _fw_scan_shard(job):
    tag, shard_path, blk = job
    t0 = time.time()
    tok_mm = fw_tokens(Path(shard_path))
    N = len(tok_mm)
    res = {"shard": Path(shard_path).name, "tokens": int(N)}
    for n, lv in ((32, 5), (64, 6)):
        U = np.load(FW_SCRATCH / f"{tag}_U{n}.npy", mmap_mode="r")
        bm = np.fromfile(FW_SCRATCH / f"{tag}_bm{n}.bin", dtype=np.uint8) if False else np.memmap(FW_SCRATCH / f"{tag}_bm{n}.bin", dtype=np.uint8, mode="r")
        seen = np.memmap(FW_SCRATCH / f"{tag}_seen{n}.bin", dtype=np.uint8, mode="r+")
        n_pre = n_hit = 0
        samples = []
        for s in range(0, N - n + 1, blk):
            e = min(N, s + blk + n - 1)
            hs = window_hashes(np.asarray(tok_mm[s:e]), lv)[lv]
            cand = np.flatnonzero(_bm_test(bm, hs))
            n_pre += len(cand)
            if len(cand):
                hc = hs[cand]
                ui = np.searchsorted(U, hc)
                ui[ui >= len(U)] = len(U) - 1
                ok = np.asarray(U[ui]) == hc
                ui, cand = ui[ok], cand[ok]
                n_hit += len(ui)
                if len(ui):
                    seen[ui] = 1
                    k = max(1, len(ui) // 8) if len(samples) < 64 else len(ui) + 1
                    for j in range(0, len(ui), k):
                        if len(samples) < 64:
                            samples.append((int(ui[j]), int(s + cand[j])))
        seen.flush()
        res[f"n{n}"] = {"prefilter_cands": int(n_pre), "hash_hits": int(n_hit), "samples": samples}
    res["sec"] = round(time.time() - t0, 1)
    return res


def cmd_fineweb(args):
    import multiprocessing as mp_
    t0 = time.time()
    FW_SCRATCH.mkdir(parents=True, exist_ok=True)
    val_path = FW_DIR / "fineweb_validation_000000.bin"
    train = sorted(FW_DIR.glob("fineweb_train_*.bin"))
    report = {"n_train_shards": len(train)}
    # A. headers / bounds / disjointness
    man = json.loads((FW_DIR / "manifest.json").read_text())
    shard_rows = []
    hdr_ok = True
    for p in [val_path] + train:
        magic, ver, n = fw_read_header(p)
        ok = magic == FW_MAGIC and os.path.getsize(p) == FW_HDR + 2 * n
        hdr_ok &= ok
        shard_rows.append((p.name, n, ok))
    report["headers_ok"] = bool(hdr_ok)
    report["val_tokens"] = shard_rows[0][1]
    report["train_tokens"] = int(sum(r[1] for r in shard_rows[1:]))
    report["manifest_train_tokens_match"] = bool(
        sum(r[1] for r in shard_rows[1:]) + 0 == sum(s["num_tokens"] for s in man["splits"]["train"]["shards"]))
    vsha = [s for s in man["splits"]["validation"]["shards"]][0]
    report["val_manifest_path"] = vsha["path"]
    report["name_overlap"] = sorted({r[0] for r in shard_rows[1:]} & {shard_rows[0][0]})
    tok_val = fw_tokens(val_path)
    report["val_eos_count"] = int((np.asarray(tok_val) == EOS).sum())
    report["val_first_token_is_eos"] = bool(tok_val[0] == EOS)
    if args.pilot:
        train = train[: args.pilot]
    tag = args.tag
    index_file = val_path if args.control_shard is None else FW_DIR / f"fineweb_train_{args.control_shard:06d}.bin"
    if args.control_shard is not None:
        train = [p for p in train if p != index_file]
    info = fw_build_index(index_file, tag)
    report["index"] = info
    report["build_index_sec"] = round(time.time() - t0, 1)
    ctx = mp_.get_context("spawn")
    jobs = [(tag, str(p), 1 << 24) for p in train]
    results = []
    with ctx.Pool(min(args.workers, 16)) as pool:
        for r in pool.imap_unordered(_fw_scan_shard, jobs):
            results.append(r)
            print(f"[fw] {r['shard']} {r['sec']}s hits32={r['n32']['hash_hits']} hits64={r['n64']['hash_hits']}", flush=True)
    results.sort(key=lambda r: r["shard"])
    report["scan_sec"] = round(time.time() - t0, 1)
    # verification of hash hits against raw tokens + collision estimate
    first_pos = {n: np.load(FW_SCRATCH / f"{tag}_first_pos{n}.npy") for n in (32, 64)}
    itok = np.asarray(fw_tokens(index_file))
    ver = {}
    for n in (32, 64):
        tested = bad = 0
        for r in results:
            tm = fw_tokens(FW_DIR / r["shard"])
            for ui, pos in r[f"n{n}"]["samples"]:
                a = itok[first_pos[n][ui]:first_pos[n][ui] + n]
                b = np.asarray(tm[pos:pos + n])
                tested += 1
                bad += int(not np.array_equal(a, b))
        ver[f"n{n}"] = {"samples_verified": tested, "false_hash_matches": bad}
    report["verification"] = ver
    # doc-level stats on the index split
    stats = {}
    for n in (32, 64):
        seen = np.fromfile(FW_SCRATCH / f"{tag}_seen{n}.bin", dtype=np.uint8)
        p2u = np.load(FW_SCRATCH / f"{tag}_pos_to_u{n}.npy")
        in_doc = np.unpackbits(np.load(FW_SCRATCH / f"{tag}_in_doc{n}.npy"))[: len(p2u)].astype(bool)
        contam = seen[p2u].astype(bool)
        eos_pos = np.flatnonzero(itok == EOS)
        ends = np.append(eos_pos[1:], len(itok))
        starts = eos_pos
        # docs = [eos_i, eos_{i+1}) ; windows fully inside the doc body start at s+1 .. e-n
        c = np.concatenate([[0], np.cumsum(contam & in_doc, dtype=np.int64)])
        w = np.concatenate([[0], np.cumsum(in_doc, dtype=np.int64)])
        lo = np.minimum(starts + 1, len(p2u))
        hi = np.clip(ends - n + 1, lo, len(p2u))
        cw, tw = c[hi] - c[lo], w[hi] - w[lo]
        doclen = ends - starts - 1
        has = tw > 0
        frac = np.where(has, cw / np.maximum(tw, 1), 0.0)
        stats[f"n{n}"] = {
            "windows_total": int(len(p2u)), "windows_in_doc": int(in_doc.sum()),
            "windows_contaminated": int((contam & in_doc).sum()),
            "windows_contaminated_pct": round(100 * float((contam & in_doc).sum()) / max(1, int(in_doc.sum())), 4),
            "unique_hashes": int(len(seen)), "unique_contaminated": int(seen.sum()),
            "docs_total": int(len(starts)), "docs_with_windows": int(has.sum()),
            "docs_ge_1pct": int((frac >= 0.01).sum()), "docs_ge_10pct": int((frac >= 0.10).sum()),
            "docs_ge_50pct": int((frac >= 0.50).sum()), "docs_ge_90pct": int((frac >= 0.90).sum()),
            "docs_eq_100pct": int((has & (cw == tw)).sum()),
            "docs_eq_100pct_len_ge_256": int((has & (cw == tw) & (doclen >= 256)).sum()),
            "docs_ge_90pct_len_ge_256": int(((frac >= 0.90) & (doclen >= 256)).sum()),
        }
        order = np.argsort(-(frac * (doclen >= 128)))[:20]
        stats[f"n{n}"]["top_doc_examples"] = [
            {"start_pos": int(starts[i]), "len": int(doclen[i]), "contam_frac": round(float(frac[i]), 4)} for i in order]
        np.save(FW_SCRATCH / f"{tag}_doc_frac{n}.npy", frac.astype(np.float32))
    report["doc_overlap"] = stats
    report["total_sec"] = round(time.time() - t0, 1)
    report["scanned_shards"] = len(results)
    report["per_shard"] = [{"shard": r["shard"], "sec": r["sec"], "hits32": r["n32"]["hash_hits"],
                            "hits64": r["n64"]["hash_hits"]} for r in results]
    out = FW_SCRATCH / f"fineweb_report_{tag}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_shard"}, indent=1)[:5000])
    print("wrote", out)


# ----------------------------------------------------------------------------------------------
# PIXELS
# ----------------------------------------------------------------------------------------------
PX_DIR = SCRATCH / "px"
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash_from_gray9x8(g: np.ndarray) -> int:
    """g: (8 rows, 9 cols) float/uint8 -> 64-bit dHash (row-major, left<right)."""
    bits = (g[:, 1:] > g[:, :-1]).astype(np.uint8).ravel()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def frame_fingerprint(frame: np.ndarray):
    """frame: (H,W,3) uint8 RGB. Returns (sha256 bytes, dhash, dhash_flip, rgb16 uint8 (16,16,3))."""
    import cv2
    sha = hashlib.sha256(np.ascontiguousarray(frame).data).digest()
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    g98 = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dh = dhash_from_gray9x8(g98)
    dhf = dhash_from_gray9x8(g98[:, ::-1])
    t = cv2.resize(frame, (16, 16), interpolation=cv2.INTER_AREA)
    return sha, dh, dhf, t


def descriptor(rgb16: np.ndarray, flip: bool = False) -> np.ndarray:
    """(...,16,16,3) uint8 -> (...,1024) float32 L2-normalised mean-centred RGB(768)+luma(256) descriptor."""
    x = rgb16.astype(np.float32)
    if flip:
        x = x[..., ::-1, :]
    luma = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    d = np.concatenate([x.reshape(*x.shape[:-3], -1), luma.reshape(*luma.shape[:-2], -1)], axis=-1)
    d = d - d.mean(axis=-1, keepdims=True)
    nrm = np.linalg.norm(d, axis=-1, keepdims=True)
    return d / np.maximum(nrm, 1e-6)


def hamming64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a:(n,) b:(m,) uint64 -> (n,m) uint8 Hamming distances."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    return _POP8[x.view(np.uint8).reshape(x.shape + (8,))].sum(axis=-1, dtype=np.uint8) if False else \
        _POP8[x.view(np.uint8).reshape(*x.shape, 8)].sum(axis=-1).astype(np.uint8)


def _px_scan_shard(job):
    split, shard = job
    import cv2
    cv2.setNumThreads(1)
    sdir = VOS_ROOT / "vos_cache" / shard
    meta = json.loads((sdir / "meta.json").read_text())
    n, T, H, W = int(meta["num_clips"]), int(meta["T"]), int(meta["H"]), int(meta["W"])
    rgb = np.memmap(sdir / "rgb.bin", dtype=np.uint8, mode="r", shape=(n, T, H, W, 3))
    sha = np.zeros((n, T, 32), np.uint8)
    dh = np.zeros((n, T), np.uint64)
    dhf = np.zeros((n, T), np.uint64)
    thumbs = np.zeros((n, T, 16, 16, 3), np.uint8)
    for i in range(n):
        for t in range(T):
            s_, a, b, th = frame_fingerprint(np.asarray(rgb[i, t]))
            sha[i, t] = np.frombuffer(s_, np.uint8)
            dh[i, t], dhf[i, t], thumbs[i, t] = a, b, th
    out = PX_DIR / split / (shard.replace("/", "__") + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, sha=sha, dh=dh, dhf=dhf, thumbs=thumbs,
             clip_ids=np.array([c["clip_id"] for c in meta["clips"]]),
             datasets=np.array([c["dataset"] for c in meta["clips"]]),
             videos=np.array([c["video"] for c in meta["clips"]]),
             frame_indices=np.array([c["frame_indices"] for c in meta["clips"]], dtype=np.int32))
    return split, shard, n


def _load_px(split):
    parts = [np.load(f) for f in sorted((PX_DIR / split).glob("*.npz"))]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    return {k: cat(k) for k in ("sha", "dh", "dhf", "thumbs", "clip_ids", "datasets", "videos", "frame_indices")}


def cmd_pixels(args):
    import multiprocessing as mp_
    t0 = time.time()
    PX_DIR.mkdir(parents=True, exist_ok=True)
    man = VOS_ROOT / "manifests"
    jobs = []
    splits = {"train": args.train_manifest, "val": "val_videos.json", "custom_val": "custom_val_videos.json"}
    for split, mf in splits.items():
        m = json.loads((man / mf).read_text())
        for s in m["shards"]:
            jobs.append((split, s["path"]))
    if args.pilot:
        jobs = [j for sp in splits for j in [j for j in jobs if j[0] == sp][: args.pilot]]
    ctx = mp_.get_context("spawn")
    if not args.skip_scan:
        with ctx.Pool(min(args.workers, 16)) as pool:
            for split, shard, n in pool.imap_unordered(_px_scan_shard, jobs):
                print(f"[px] {split} {shard} clips={n} t={time.time()-t0:.0f}s", flush=True)
    scan_sec = time.time() - t0
    D = {s: _load_px(s) for s in splits if (PX_DIR / s).exists()}
    report = {"scan_sec": round(scan_sec, 1), "train_manifest": args.train_manifest}
    for s, d in D.items():
        report[f"{s}_clips"] = int(len(d["clip_ids"]))
        report[f"{s}_frames"] = int(d["sha"].shape[0] * d["sha"].shape[1])
    if "train" not in D or "val" not in D:
        print(json.dumps(report, indent=1))
        return
    # unique frames per split (sibling tracks share identical frames)
    def uniq(d):
        n, T = d["dh"].shape
        shas = d["sha"].reshape(n * T, 32)
        shas_v = shas.view(np.dtype((np.void, 32))).ravel()
        _, first = np.unique(shas_v, return_index=True)
        first = np.sort(first)
        return first, shas_v
    cmp = {}
    UF = {}
    for s, d in D.items():
        first, shas_v = uniq(d)
        UF[s] = (first, shas_v)
        report[f"{s}_unique_frames"] = int(len(first))
    # A. exact pixel duplicates
    ex = {}
    tr_set = {bytes(v): i for i, v in zip(UF["train"][0], UF["train"][1][UF["train"][0]])}
    for s in ("val", "custom_val"):
        if s not in D:
            continue
        hits = []
        for i in UF[s][0]:
            key = bytes(UF[s][1][i])
            if key in tr_set:
                hits.append((int(i), tr_set[key]))
        ex[s] = {"n_exact_frame_matches": len(hits), "examples": [
            {"eval_clip": str(D[s]["clip_ids"][i // 8]), "frame": int(i % 8),
             "train_clip": str(D["train"]["clip_ids"][j // 8]), "train_frame": int(j % 8)} for i, j in hits[:20]]}
    report["exact_pixel_matches"] = ex
    # B. perceptual
    tr_idx = UF["train"][0]
    trd = descriptor(D["train"]["thumbs"].reshape(-1, 16, 16, 3)[tr_idx])
    trdh = D["train"]["dh"].reshape(-1)[tr_idx]
    cands_all = {}
    for s in ("val", "custom_val"):
        if s not in D:
            continue
        ev_idx = UF[s][0]
        thumbs = D[s]["thumbs"].reshape(-1, 16, 16, 3)[ev_idx]
        evd, evdf = descriptor(thumbs), descriptor(thumbs, flip=True)
        evdh, evdhf = D[s]["dh"].reshape(-1)[ev_idx], D[s]["dhf"].reshape(-1)[ev_idx]
        cos = np.maximum(evd @ trd.T, evdf @ trd.T)  # (n_ev, n_tr); flip-invariant
        ham = np.empty(cos.shape, np.uint8)
        for a in range(0, len(evdh), 512):
            h1 = hamming64(evdh[a:a + 512], trdh)
            h2 = hamming64(evdhf[a:a + 512], trdh)
            ham[a:a + 512] = np.minimum(h1, h2)
        sel = (cos >= args.cos_thr) | (ham <= args.ham_thr)
        ei, tj = np.nonzero(sel)
        pairs = {}
        for e, t in zip(ei, tj):
            eg, tg = int(ev_idx[e]), int(tr_idx[t])
            key = (eg // 8, tg // 8)  # clip-level pair
            c, h = float(cos[e, t]), int(ham[e, t])
            if key not in pairs or c > pairs[key][0]:
                pairs[key] = (c, h, eg % 8, tg % 8)
        rows = []
        for (ec, tc), (c, h, ef, tf) in pairs.items():
            rows.append({"eval_clip": str(D[s]["clip_ids"][ec]), "eval_ds": str(D[s]["datasets"][ec]),
                         "eval_video": str(D[s]["videos"][ec]), "eval_frame": ef,
                         "train_clip": str(D["train"]["clip_ids"][tc]), "train_ds": str(D["train"]["datasets"][tc]),
                         "train_video": str(D["train"]["videos"][tc]), "train_frame": tf, "cos": round(c, 4), "ham": h,
                         "_ec": int(ec), "_tc": int(tc)})
        rows.sort(key=lambda r: -r["cos"])
        # collapse to unique (eval video, train video) pairs
        vp = {}
        for r in rows:
            k = (r["eval_ds"], r["eval_video"], r["train_ds"], r["train_video"])
            if k not in vp:
                vp[k] = r
        cands_all[s] = list(vp.values())
        cmp[s] = {"unique_eval_frames": int(len(ev_idx)), "unique_train_frames": int(len(tr_idx)),
                  "frame_pairs_flagged": int(sel.sum()), "clip_pairs_flagged": len(rows),
                  "video_pairs_flagged": len(vp),
                  "max_cos": round(float(cos.max()), 4), "min_ham": int(ham.min()),
                  "cos_hist_top": {f">={t}": int((cos >= t).sum()) for t in (0.90, 0.94, 0.97, 0.99, 0.999)},
                  "ham_le": {f"<={t}": int((ham <= t).sum()) for t in (0, 2, 4, 6, 8)}}
    report["perceptual"] = cmp
    # C. refine flagged pairs on full-res decoded frames: 128x128 gray NCC (also flipped)
    refined = {}
    for s, vps in cands_all.items():
        refined[s] = []
        for r in vps[: args.refine_max]:
            nc, hp, flip = refine_pair(r, s, args.train_manifest)
            r["ncc128"], r["hp_ncc128"], r["ncc_flip"] = round(nc, 4), round(hp, 4), bool(flip)
            refined[s].append({k: v for k, v in r.items() if not k.startswith("_")})
        refined[s].sort(key=lambda r: -r["hp_ncc128"])
    report["refined_top"] = {s: v[:40] for s, v in refined.items()}
    report["confirmed_near_duplicates"] = {
        s: [r for r in v if r["ncc128"] >= 0.97 and r["hp_ncc128"] >= args.hp_thr] for s, v in refined.items()}
    report["total_sec"] = round(time.time() - t0, 1)
    out = PX_DIR / "pixel_report.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    short = {k: v for k, v in report.items() if k not in ("refined_top",)}
    print(json.dumps(short, indent=1, default=str)[:7000])
    print("top refined (val):")
    for s, v in report["refined_top"].items():
        for r in v[:8]:
            print(s, r["cos"], r["ham"], r["ncc128"], r["hp_ncc128"], r["eval_ds"], r["eval_video"], "<->", r["train_ds"], r["train_video"])
    print("wrote", out)


_SHARD_META_CACHE: dict = {}


def _load_frame(clip_id: str, frame: int, split: str, train_manifest: str):
    """Decode one 512x512x3 frame by clip_id (looks up shard/row through manifest meta)."""
    key = (split, train_manifest)
    if key not in _SHARD_META_CACHE:
        mf = {"train": train_manifest, "val": "val_videos.json", "custom_val": "custom_val_videos.json"}[split]
        m = json.loads((VOS_ROOT / "manifests" / mf).read_text())
        idx = {}
        for s in m["shards"]:
            meta = json.loads((VOS_ROOT / "vos_cache" / s["path"] / "meta.json").read_text())
            for i, c in enumerate(meta["clips"]):
                idx[c["clip_id"]] = (s["path"], i, meta["num_clips"], meta["T"])
        _SHARD_META_CACHE[key] = idx
    path, row, n, T = _SHARD_META_CACHE[key][clip_id]
    rgb = np.memmap(VOS_ROOT / "vos_cache" / path / "rgb.bin", dtype=np.uint8, mode="r", shape=(n, T, 512, 512, 3))
    return np.asarray(rgb[row, frame])


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel(); b = b.astype(np.float32).ravel()
    a -= a.mean(); b -= b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 1e-6 else 0.0


def highpass(g: np.ndarray) -> np.ndarray:
    import cv2
    g = g.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 3.0)


def refine_pair(r: dict, eval_split: str, train_manifest: str):
    """Best (hp-NCC, NCC) over all 8x8 frame pairs of the two clips (+ h-flip) at 128x128 gray.

    Thumbnail cosine / plain NCC fires on scenes sharing only coarse layout (sky over dark ground);
    the high-pass NCC (gray minus Gaussian blur sigma=3) only fires when fine structure matches too.
    """
    import cv2
    def grays(split, cid):
        out = []
        for t in range(8):
            f = _load_frame(cid, t, split, train_manifest)
            out.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (128, 128), interpolation=cv2.INTER_AREA))
        return out
    ge, gt = grays(eval_split, r["eval_clip"]), grays("train", r["train_clip"])
    he, ht = [highpass(g) for g in ge], [highpass(g) for g in gt]
    best_hp, best_ncc, flip = -1.0, -1.0, False
    for ia, a in enumerate(ge):
        for ib, b in enumerate(gt):
            for fl in (False, True):
                hp = ncc(he[ia], ht[ib][:, ::-1] if fl else ht[ib])
                if hp > best_hp:
                    best_hp, flip = hp, fl
                    best_ncc = ncc(a, b[:, ::-1] if fl else b)
    return best_ncc, best_hp, flip


# ----------------------------------------------------------------------------------------------
# TARSCAN: full-release train windows (JPEG tars) vs all val frames
# ----------------------------------------------------------------------------------------------
TX_DIR = SCRATCH / "tx"
RELEASE_FRAMES = {
    "train_v2": RELEASE_ROOT / "dataset-2026.11.26.27" / "train_v2" / "frames",
    "exp_4k_v1": RELEASE_ROOT / "dataset-2026.11.26.27" / "exp_4k_v1" / "frames",
}


def read_idx_rows(idx_path: Path):
    a = np.load(idx_path)
    names = a.dtype.names or ()
    if not {"clip_idx", "frame_idx", "offset", "size"} <= set(names):
        raise ValueError(f"unexpected idx dtype {a.dtype} in {idx_path}")
    return a


def tar_member_names(tar_path: Path) -> dict[int, tuple[str, int]]:
    """offset_data -> (member name, size) via tarfile (handles USTAR prefix + PAX long names)."""
    import tarfile
    out = {}
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf:
            if m.isfile():
                out[m.offset_data] = (m.name, m.size)
    return out


def decode_reduced_rgb(buf: bytes):
    import cv2
    flag = cv2.IMREAD_REDUCED_COLOR_8 if len(buf) > 400_000 else (
        cv2.IMREAD_REDUCED_COLOR_4 if len(buf) > 100_000 else cv2.IMREAD_REDUCED_COLOR_2)
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), flag)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def thumb_fingerprint(rgb: np.ndarray):
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g98 = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    t = cv2.resize(rgb, (16, 16), interpolation=cv2.INTER_AREA)
    return dhash_from_gray9x8(g98), dhash_from_gray9x8(g98[:, ::-1]), t, float(gray.std())


def _tx_scan_shard(job):
    release, tar_path, idx_path, ids_file, max_windows, stride = job
    import cv2
    cv2.setNumThreads(1)
    allowed = set(Path(ids_file).read_text().split("\n"))
    rows = read_idx_rows(Path(idx_path))
    names = tar_member_names(Path(tar_path))
    # alignment check: every idx row must land exactly on a tar member data offset with equal size
    bad = [(int(r["offset"]), int(r["size"])) for r in rows if names.get(int(r["offset"]), (None, -1))[1] != int(r["size"])]
    if bad:
        raise RuntimeError(f"{tar_path}: {len(bad)} idx rows misaligned with tar members, e.g. {bad[:3]}")
    keep = []
    seen_windows = {}
    for i, r in enumerate(rows):
        nm = names[int(r["offset"])][0]
        clip = nm.rsplit("/", 1)[0]
        if clip not in allowed:
            continue
        if clip not in seen_windows:
            if max_windows and len(seen_windows) >= max_windows:
                continue
            seen_windows[clip] = len(seen_windows)
        if int(r["frame_idx"]) % stride == 0:
            keep.append((i, seen_windows[clip]))
    fd = os.open(tar_path, os.O_RDONLY)
    n = len(keep)
    dh = np.zeros(n, np.uint64); dhf = np.zeros(n, np.uint64)
    th = np.zeros((n, 16, 16, 3), np.uint8); sd = np.zeros(n, np.float32)
    off = np.zeros(n, np.int64); sz = np.zeros(n, np.int32); fi = np.zeros(n, np.int32); wi = np.zeros(n, np.int32)
    fail = 0
    try:
        for k, (i, w) in enumerate(keep):
            r = rows[i]
            buf = os.pread(fd, int(r["size"]), int(r["offset"]))
            rgb = decode_reduced_rgb(buf)
            off[k], sz[k], fi[k], wi[k] = int(r["offset"]), int(r["size"]), int(r["frame_idx"]), w
            if rgb is None:
                fail += 1
                continue
            dh[k], dhf[k], th[k], sd[k] = thumb_fingerprint(rgb)
    finally:
        os.close(fd)
    win_names = np.array(sorted(seen_windows, key=seen_windows.get))
    out = TX_DIR / f"{release}__{Path(tar_path).stem}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, dh=dh, dhf=dhf, thumbs=th, std=sd, offset=off, size=sz, frame_idx=fi, win=wi, win_names=win_names,
             tar=np.array(str(tar_path)))
    return release, Path(tar_path).name, len(win_names), n, fail


def _load_tx():
    parts = sorted(TX_DIR.glob("*.npz"))
    cols = {k: [] for k in ("dh", "dhf", "thumbs", "std", "offset", "size", "frame_idx", "win")}
    meta = []  # per frame: (window name, tar path)
    win_all, tar_of_win, base = [], [], 0
    for f in parts:
        z = np.load(f)
        for k in cols:
            cols[k].append(z[k] + (base if k == "win" else 0))
        names = z["win_names"]
        win_all.extend(str(x) for x in names)
        tar_of_win.extend([str(z["tar"])] * len(names))
        base += len(names)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["win_names"], out["tar_of_win"] = win_all, tar_of_win
    return out


def _tx_scan_exp4k_shard(job):
    """exp_4k_v1: frames are addressed by train.jsonl `ctx_byte_index` [(offset,size)] inside `tar_shard`."""
    tar_path, recs_file, stride = job
    import cv2
    cv2.setNumThreads(1)
    recs = json.loads(Path(recs_file).read_text())  # [(clip_id, [[off,size],...])] for this shard only
    fd = os.open(tar_path, os.O_RDONLY)
    cols = {k: [] for k in ("dh", "dhf", "thumbs", "std", "offset", "size", "frame_idx", "win")}
    fail = 0
    try:
        for w, (cid, byte_index) in enumerate(recs):
            for fidx, (off, sz) in enumerate(byte_index):
                if fidx % stride:
                    continue
                buf = os.pread(fd, int(sz), int(off))
                if buf[:2] != b"\xff\xd8":
                    raise RuntimeError(f"{tar_path}: ctx frame at {off} is not a JPEG (clip {cid})")
                rgb = decode_reduced_rgb(buf)
                if rgb is None:
                    fail += 1
                    continue
                a, b, t, sd = thumb_fingerprint(rgb)
                for k, v in (("dh", a), ("dhf", b), ("thumbs", t), ("std", sd), ("offset", int(off)), ("size", int(sz)),
                             ("frame_idx", fidx), ("win", w)):
                    cols[k].append(v)
    finally:
        os.close(fd)
    out = TX_DIR / f"exp_4k_v1__{Path(tar_path).stem}.npz"
    np.savez(out, dh=np.array(cols["dh"], np.uint64), dhf=np.array(cols["dhf"], np.uint64),
             thumbs=np.array(cols["thumbs"], np.uint8).reshape(-1, 16, 16, 3), std=np.array(cols["std"], np.float32),
             offset=np.array(cols["offset"], np.int64), size=np.array(cols["size"], np.int32),
             frame_idx=np.array(cols["frame_idx"], np.int32), win=np.array(cols["win"], np.int32),
             win_names=np.array([r[0] for r in recs]), tar=np.array(str(tar_path)))
    return "exp_4k_v1", Path(tar_path).name, len(recs), len(cols["dh"]), fail


def cmd_tarscan_exp4k(args):
    import multiprocessing as mp_
    t0 = time.time()
    TX_DIR.mkdir(parents=True, exist_ok=True)
    root = RELEASE_ROOT / "dataset-2026.11.26.27" / "exp_4k_v1"
    by_shard = defaultdict(list)
    with open(root / "annotations" / "train.jsonl", "rb") as fh:
        for line in fh:
            r = json.loads(line)
            by_shard[r["tar_shard"]].append((r["clip_id"], r["ctx_byte_index"]))
    jobs = []
    for shard, recs in by_shard.items():
        rf = SCRATCH / f"exp4k_recs_{shard}.json"
        rf.write_text(json.dumps(recs))
        jobs.append((str(root / "frames" / shard), str(rf), args.stride))
    ctx = mp_.get_context("spawn")
    with ctx.Pool(min(args.workers, len(jobs))) as pool:
        for rel, name, nw, nf, fail in pool.imap_unordered(_tx_scan_exp4k_shard, jobs):
            print(f"[tx] {rel}/{name} windows={nw} frames={nf} decode_fail={fail} t={time.time()-t0:.0f}s", flush=True)


def cmd_tarscan(args):
    import multiprocessing as mp_
    t0 = time.time()
    TX_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    rel_tag = "dataset-2026.11.26.27"
    for rel, fdir in RELEASE_FRAMES.items():
        if rel == "exp_4k_v1":
            continue  # different tar layout -> `tarscan-exp4k`
        ids_file = SCRATCH / f"train_ids_{rel}.txt"
        ids = [r["clip_id"] for r in iter_release_records(RELEASE_ROOT / rel_tag / rel / "annotations" / "train.jsonl")]
        ids_file.write_text("\n".join(ids))
        for tar in sorted(fdir.glob("shard_*.tar")):
            jobs.append((rel, str(tar), str(tar.with_suffix(".idx.npy")), str(ids_file), args.max_windows, args.stride))
    if args.pilot_shards:
        jobs = jobs[: args.pilot_shards]
    ctx = mp_.get_context("spawn")
    tot_w = tot_f = tot_fail = 0
    with ctx.Pool(min(args.workers, 16)) as pool:
        for rel, name, nw, nf, fail in pool.imap_unordered(_tx_scan_shard, jobs):
            tot_w += nw; tot_f += nf; tot_fail += fail
            print(f"[tx] {rel}/{name} windows={nw} frames={nf} decode_fail={fail} t={time.time()-t0:.0f}s", flush=True)
    sec = time.time() - t0
    print(json.dumps({"windows": tot_w, "frames": tot_f, "decode_fail": tot_fail, "sec": round(sec, 1),
                      "frames_per_sec": round(tot_f / max(sec, 1e-9), 1)}))


def _refine_tx_job(job):
    """job: (eval_split, eval_clip, tar_path, [(offset,size)...], train_manifest)."""
    import cv2
    cv2.setNumThreads(1)
    eval_split, eval_clip, tar_path, frames, train_manifest = job
    ge = [cv2.resize(cv2.cvtColor(_load_frame(eval_clip, t, eval_split, train_manifest), cv2.COLOR_RGB2GRAY),
                     (128, 128), interpolation=cv2.INTER_AREA) for t in range(8)]
    fd = os.open(tar_path, os.O_RDONLY)
    gt = []
    try:
        for off, sz in frames:
            img = cv2.imdecode(np.frombuffer(os.pread(fd, sz, off), np.uint8), cv2.IMREAD_GRAYSCALE)
            gt.append(cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA))
    finally:
        os.close(fd)
    he, ht = [highpass(g) for g in ge], [highpass(g) for g in gt]
    best_hp, best_ncc, flip, bi = -1.0, -1.0, False, (0, 0)
    for ia, a in enumerate(ge):
        for ib, b in enumerate(gt):
            for fl in (False, True):
                hp = ncc(he[ia], ht[ib][:, ::-1] if fl else ht[ib])
                if hp > best_hp:
                    best_hp, flip, bi = hp, fl, (ia, ib)
                    best_ncc = ncc(a, b[:, ::-1] if fl else b)
    return best_ncc, best_hp, flip, bi


def cmd_tarcompare(args):
    """Compare every release-train JPEG frame against every (unique) val / custom-val frame."""
    import multiprocessing as mp_
    t0 = time.time()
    TX = _load_tx()
    PXV = {s: _load_px(s) for s in ("val", "custom_val")}
    PXT = _load_px("train")
    report = {"train_frames": int(len(TX["dh"])), "train_windows": len(TX["win_names"])}
    ok = TX["std"] >= args.min_std
    report["train_flat_frames_skipped"] = int((~ok).sum())
    tr_idx = np.flatnonzero(ok)
    trd = descriptor(TX["thumbs"][tr_idx])
    trdh = TX["dh"][tr_idx]
    # calibration: JPEG-tar thumbs vs sVOS-cache thumbs of the same local windows
    name_to_win = {n: i for i, n in enumerate(TX["win_names"])}
    first_of = {}
    for i in range(len(TX["win"])):
        first_of.setdefault((int(TX["win"][i]), int(TX["frame_idx"][i])), i)
    cal = []
    for ci, cid in enumerate(PXT["clip_ids"][:4000]):
        rel, rec = parse_cache_clip_id(str(cid))
        w = name_to_win.get(rec)
        if w is None:
            continue
        for t, fidx in enumerate(PXT["frame_indices"][ci]):
            j = first_of.get((w, int(fidx)))
            if j is not None and TX["std"][j] >= args.min_std:
                a = descriptor(PXT["thumbs"][ci, t]); b = descriptor(TX["thumbs"][j])
                cal.append(float(a @ b))
        if len(cal) > 4000:
            break
    cal = np.array(cal)
    report["calibration_cos_cache_vs_jpeg"] = {"n": int(len(cal)), "mean": round(float(cal.mean()), 4) if len(cal) else None,
                                              "p01": round(float(np.percentile(cal, 1)), 4) if len(cal) else None}
    cands = {}
    for s, d in PXV.items():
        n, T = d["dh"].shape
        shas = d["sha"].reshape(n * T, 32).view(np.dtype((np.void, 32))).ravel()
        _, first = np.unique(shas, return_index=True)
        ev_idx = np.sort(first)
        thumbs = d["thumbs"].reshape(-1, 16, 16, 3)[ev_idx]
        gray_std = (thumbs.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)).reshape(len(ev_idx), -1).std(axis=1)
        keep = gray_std >= args.min_std * 0.5  # 16x16 thumb std is smaller than full-res std
        ev_idx, thumbs = ev_idx[keep], thumbs[keep]
        evd, evdf = descriptor(thumbs), descriptor(thumbs, flip=True)
        evdh, evdhf = d["dh"].reshape(-1)[ev_idx], d["dhf"].reshape(-1)[ev_idx]
        pairs = {}
        n_pairs = 0
        CH = 40000
        for a in range(0, len(tr_idx), CH):
            sl = slice(a, a + CH)
            cos = np.maximum(evd @ trd[sl].T, evdf @ trd[sl].T)
            ham = np.minimum(np.bitwise_count(evdh[:, None] ^ trdh[None, sl]), np.bitwise_count(evdhf[:, None] ^ trdh[None, sl]))
            sel = (cos >= args.cos_thr) | (ham <= args.ham_thr)
            ei, tj = np.nonzero(sel)
            n_pairs += len(ei)
            for e, t in zip(ei, tj):
                g = int(tr_idx[a + t])
                eg = int(ev_idx[e])
                key = (eg // 8, int(TX["win"][g]))
                c = float(cos[e, t])
                if key not in pairs or c > pairs[key][0]:
                    pairs[key] = (c, int(ham[e, t]), eg % 8, g)
        cands[s] = pairs
        report[f"{s}_frame_pairs_flagged"] = int(n_pairs)
        report[f"{s}_clip_window_pairs"] = len(pairs)
        print(f"[cmp] {s}: {n_pairs} frame pairs, {len(pairs)} (val-clip,train-window) pairs t={time.time()-t0:.0f}s", flush=True)
    # collapse to unique (eval video, train window) and refine on decoded frames
    jobs, meta = [], []
    win_frames = defaultdict(list)
    for i in range(len(TX["win"])):
        win_frames[int(TX["win"][i])].append(i)
    for s, pairs in cands.items():
        best = {}
        for (ec, w), (c, h, ef, g) in pairs.items():
            k = (str(PXV[s]["datasets"][ec]), str(PXV[s]["videos"][ec]), w)
            if k not in best or c > best[k][0]:
                best[k] = (c, h, ef, g, ec)
        order = sorted(best.items(), key=lambda kv: -kv[1][0])[: args.refine_max]
        for (ds_, vid, w), (c, h, ef, g, ec) in order:
            frs = [(int(TX["offset"][i]), int(TX["size"][i])) for i in win_frames[w]]
            jobs.append((s, str(PXV[s]["clip_ids"][ec]), TX["tar_of_win"][w], frs, "train_manifest_v4_local_subset.json"))
            meta.append({"eval_split": s, "eval_clip": str(PXV[s]["clip_ids"][ec]), "eval_ds": ds_, "eval_video": vid,
                         "train_window": TX["win_names"][w], "cos": round(c, 4), "ham": h})
    report["refine_jobs"] = len(jobs)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # workers inherit env: avoid 16x16 oversubscription
        os.environ[v] = "1"
    ctx = mp_.get_context("spawn")
    with ctx.Pool(min(args.workers, 16)) as pool:
        res = pool.map(_refine_tx_job, jobs, chunksize=4)
    rows = []
    for m, (nc, hp, fl, bi) in zip(meta, res):
        m.update({"ncc128": round(nc, 4), "hp_ncc128": round(hp, 4), "flip": bool(fl), "best_eval_frame": bi[0], "best_train_frame": bi[1]})
        rows.append(m)
    rows.sort(key=lambda r: -r["hp_ncc128"])
    (TX_DIR / "tarcompare_all_rows.json").write_text(json.dumps(rows))
    conf = [r for r in rows if r["ncc128"] >= 0.97 and r["hp_ncc128"] >= args.hp_thr]
    report["needs_review_cos_ge_0.985_not_confirmed"] = [r for r in rows if r["cos"] >= 0.985 and r not in conf][:80]
    report["confirmed_near_duplicates"] = conf
    report["borderline_hp_0.5_to_0.8"] = [r for r in rows if 0.5 <= r["hp_ncc128"] < args.hp_thr][:60]
    report["refined_top30"] = rows[:30]
    report["hp_histogram"] = {f">={t}": int(sum(r["hp_ncc128"] >= t for r in rows)) for t in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)}
    report["sec"] = round(time.time() - t0, 1)
    out = TX_DIR / "tarcompare_report.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k not in ("refined_top30", "borderline_hp_0.5_to_0.8")}, indent=1, default=str)[:6000])
    print("wrote", out)


def cmd_viz(args):
    """Contact sheets for every confirmed (and high-cos borderline) hit of `tarcompare`.

    Rows: (1) the 8 eval frames, (2) 8 evenly spaced train-window frames, (3) best-matching eval|train frame + |diff|.
    """
    import cv2
    rep = json.loads((TX_DIR / "tarcompare_report.json").read_text())
    TX = _load_tx()
    name_to_win = {n: i for i, n in enumerate(TX["win_names"])}
    win_frames = defaultdict(list)
    for i in range(len(TX["win"])):
        win_frames[int(TX["win"][i])].append(i)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [("confirmed", r) for r in rep["confirmed_near_duplicates"]] + [
        ("borderline", r) for r in rep["borderline_hp_0.5_to_0.8"] if r["cos"] >= args.border_cos]
    have = {(r["eval_clip"], r["train_window"]) for _, r in items}
    allp = TX_DIR / "tarcompare_all_rows.json"
    if allp.exists():  # any refined pair with high-pass NCC >= --hp-min or cos >= --border-cos (covers temporally shifted dupes)
        for r in json.loads(allp.read_text()):
            if (r["hp_ncc128"] >= args.hp_min or r["cos"] >= 0.985) and (r["eval_clip"], r["train_window"]) not in have:
                items.append(("review", r)); have.add((r["eval_clip"], r["train_window"]))
    S = 160
    written = []
    for k, (kind, r) in enumerate(items):
        w = name_to_win[r["train_window"]]
        fr = sorted(win_frames[w], key=lambda i: int(TX["frame_idx"][i]))
        tar = TX["tar_of_win"][w]
        fd = os.open(tar, os.O_RDONLY)
        def tj(i):
            img = cv2.imdecode(np.frombuffer(os.pread(fd, int(TX["size"][i]), int(TX["offset"][i])), np.uint8), cv2.IMREAD_COLOR)
            return cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
        pick = [fr[int(round(j))] for j in np.linspace(0, len(fr) - 1, 8)]
        trow = np.concatenate([tj(i) for i in pick], 1)
        erow = np.concatenate([cv2.cvtColor(cv2.resize(_load_frame(r["eval_clip"], t, r["eval_split"], "train_manifest_v4_local_subset.json"), (S, S), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR) for t in range(8)], 1)
        be = cv2.cvtColor(cv2.resize(_load_frame(r["eval_clip"], r["best_eval_frame"], r["eval_split"], "train_manifest_v4_local_subset.json"), (2 * S, 2 * S), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        bt = tj(fr[min(r["best_train_frame"], len(fr) - 1)])
        bt = cv2.resize(cv2.imdecode(np.frombuffer(os.pread(fd, int(TX["size"][fr[min(r["best_train_frame"], len(fr) - 1)]]), int(TX["offset"][fr[min(r["best_train_frame"], len(fr) - 1)]])), np.uint8), cv2.IMREAD_COLOR), (2 * S, 2 * S), interpolation=cv2.INTER_AREA)
        if r["flip"]:
            bt = bt[:, ::-1]
        diff = cv2.absdiff(be, bt)
        os.close(fd)
        third = np.concatenate([be, bt, diff] + [np.zeros_like(be)] * 1, 1)[:, : 8 * S]
        third = np.pad(third, ((0, 0), (0, max(0, 8 * S - third.shape[1])), (0, 0)))
        sheet = np.concatenate([erow, trow, third], 0)
        cv2.putText(sheet, f"{kind} EVAL {r['eval_split']} {r['eval_ds']}:{r['eval_video'][:40]}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(sheet, f"TRAIN {r['train_window'][:70]} cos={r['cos']} hp={r['hp_ncc128']}", (4, S + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(sheet, "best eval | best train | |diff|", (4, 2 * S + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        fn = out_dir / f"{kind}_{k:02d}_{r['eval_ds']}_{re.sub(r'[^A-Za-z0-9]+', '_', r['eval_video'])[:30]}__{re.sub(r'[^A-Za-z0-9]+', '_', r['train_window'])[:40]}.jpg"
        cv2.imwrite(str(fn), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        written.append(str(fn))
    print(json.dumps(written, indent=1))


MANUAL_TIER1B = {
    ("lvos_v2:oumJeR9i", "burst__Charades__YXQWH__f000390_n19"),  # same Charades video, ~0.1s offset
    ("lvos_v2:rUaDdVmD", "burst__LaSOT__boat-9__f000178_n19"),    # same LaSOT boat-9 video (also pixel-identical at f000660)
}

# Round-2 visually-verified Tier-1 leaks present in autolabel_video v72 / dataset-2026.11.26.27:
# (eval_split, eval_ds, eval_video, train_ds, train_video, source_tag, siglip2_cos, visual_note)
ROUND2_VISUALLY_CONFIRMED = [
    # --- Primary val (val_videos.json): 2 from walnut fcb2eff + 5 brand-new SigLIP2-giant ---
    ("val", "lvos_v2", "fPXVkKyC", "burst", "Charades/7P0JX", "walnut_fcb2eff+siglip2", 0.9499,
     "exact same woman in brown vest w/ medicine bottle in same room (viz_walnut_5.jpg)"),
    ("val", "lvos_v2", "Q7jVRHO5", "dancetrack", "dancetrack0072", "walnut_fcb2eff+siglip2", 0.9349,
     "same 13th Aerobic Gymnastics Cancun 2014 fixed broadcast camera/arena (viz_walnut_5.jpg)"),
    ("val", "lvos_v2", "yIss9B20", "dancetrack", "dancetrack0016", "siglip2_visual", 0.9893,
     "exact same BTS dance studio video w/ Big Hit logo & 7 dancers (viz_pri_hires.jpg)"),
    ("val", "lvos_v2", "raql9H7f", "lvos_v2", "26Q5crVV", "siglip2_visual", 0.9365,
     "exact same beach gazebo & X-boardwalk drone video (viz_pri_hires.jpg)"),
    ("val", "lvos_v2", "P7Ql6wAB", "mosev2", "8d0d641a", "siglip2_visual", 0.9488,
     "exact same geese/ducks feeding at round bowl & concrete curb (pri_00 #04)"),
    ("val", "lvos_v2", "P7Ql6wAB", "mosev2", "2f477d05", "siglip2_visual", 0.9352,
     "exact same geese/ducks feeding at round bowl & woven rim (pri_01 #15)"),
    ("val", "sav", "sav_018487", "sav", "sav_004/sav_004050", "siglip2_visual", 0.9550,
     "FIRST SA-V Primary Val leak: exact same orange-white + black-white cats in same weed patch (viz_pri_hires.jpg)"),
    # --- Custom val (custom_val_videos.json): 5 from walnut fcb2eff + 22 brand-new SigLIP2-giant ---
    ("custom_val", "burst", "LaSOT/skateboard-1", "lvos_v2", "yWPaUTDz", "walnut_fcb2eff+siglip2", 0.9670,
     "exact same skateboarder on sunset desert highway (siglip_01_skateboard_lvos.jpg)"),
    ("custom_val", "mosev2", "e65ntk3s", "mosev2", "evecyhjz", "walnut_fcb2eff+pixel", 0.9966,
     "exact same fixed street camera & black SUV (confirmed_19)"),
    ("custom_val", "sav", "sav_003/sav_003653", "sav", "sav_009/sav_009696", "walnut_fcb2eff+siglip2", 0.9723,
     "exact same mall arcade & orange motorcycle (viz_walnut_5.jpg)"),
    ("custom_val", "sav", "sav_004/sav_004268", "sav", "sav_003/sav_003414", "walnut_fcb2eff+siglip2", 0.9718,
     "exact same youth soccer match w/ magenta/blue bibs (viz_walnut_5.jpg)"),
    ("custom_val", "sav", "sav_010/sav_010604", "sav", "sav_001/sav_001941", "walnut_fcb2eff", 0.9400,
     "exact same car dashboard A-pillar/vent & drive (viz_walnut_5.jpg)"),
    ("custom_val", "mosev2", "e53611da", "mosev2", "03692b14", "siglip2_visual", 0.9654,
     "exact same flock of ducks + white car + Chinese doorway (siglip_02_mose_e536.jpg)"),
    ("custom_val", "mosev2", "e53611da", "mosev2", "b826d642", "siglip2_visual", 0.9450,
     "3rd MOSEv2 slice of same ducks + doorway recording (grid_0 m02)"),
    ("custom_val", "mosev2", "7ogb2ntv", "mosev2", "c0k0eajg", "siglip2_visual", 0.9546,
     "exact same night street festival w/ blue-lit stairs & white booths (siglip_04_mose_7ogb.jpg)"),
    ("custom_val", "mosev2", "enlil56y", "mosev2", "leu252hn", "siglip2_visual", 0.9700,
     "exact same university cafeteria/canteen w/ square columns & bench tables (viz_cval_hires.jpg)"),
    ("custom_val", "mosev2", "enlil56y", "mosev2", "ocw3fc39", "siglip2_visual", 0.9542,
     "3rd MOSEv2 slice of same university canteen (cval_02 #22)"),
    ("custom_val", "mosev2", "ubklxxh0", "mosev2", "cdhyb1sm", "siglip2_visual", 0.9607,
     "exact same lit pedestrian night boulevard & storefronts (viz_cval_hires.jpg)"),
    ("custom_val", "lvos_v2", "9fAADSRD", "lvos_v2", "AZCzuD65", "siglip2_visual", 0.9394,
     "exact same overhead shot of man in black suit & white helmet on courtyard (grid_0 m03)"),
    ("custom_val", "lvvis", "02340", "lvvis", "00021", "siglip2_visual", 0.9604,
     "exact same yellow excavator digging same gravel pit (cval_01 #14)"),
    ("custom_val", "lvvis", "00692", "lvvis", "01205", "siglip2_visual", 0.9560,
     "exact same Goodyear N3A blimp over same green field & treeline (cval_02 #19)"),
    ("custom_val", "lvvis", "02248", "lvvis", "00456", "siglip2_visual", 0.9599,
     "exact same overhead chess tournament stream w/ identical logo (cval_01 #15)"),
    ("custom_val", "lvvis", "02248", "lvvis", "01175", "siglip2_visual", 0.9591,
     "exact same overhead chess tournament stream w/ identical logo (cval_02 #16)"),
    ("custom_val", "sav", "sav_004/sav_004268", "sav", "sav_004/sav_004307", "siglip2_visual", 0.9613,
     "exact same youth soccer match & terracotta houses (viz_cval_hires.jpg)"),
    ("custom_val", "sav", "sav_001/sav_001452", "sav", "sav_008/sav_008680", "siglip2_visual", 0.9657,
     "exact same gym red-fan dance performance from balcony (cval_00 #06)"),
    ("custom_val", "sav", "sav_006/sav_006397", "sav", "sav_009/sav_009551", "siglip2_visual", 0.9707,
     "exact same supermarket bollards entrance & red ceiling banners (cval_00 #01)"),
    ("custom_val", "sav", "sav_000/sav_000742", "sav", "sav_005/sav_005208", "siglip2_visual", 0.9645,
     "exact same roundabout, station wagon, skyline billboards & power lines (viz_cval_hires.jpg)"),
    ("custom_val", "sav", "sav_005/sav_005056", "sav", "sav_007/sav_007554", "siglip2_visual", 0.9650,
     "exact same auditorium w/ maroon metal chairs & patterned ceiling (viz_cval_hires.jpg)"),
    ("custom_val", "sav", "sav_008/sav_008993", "sav", "sav_003/sav_003946", "siglip2_visual", 0.9750,
     "exact same indoor mall hallway w/ green floor arrows & clothing stalls (viz_cval_hires.jpg)"),
    ("custom_val", "sav", "sav_008/sav_008993", "sav", "sav_001/sav_001453", "siglip2_visual", 0.9655,
     "exact same indoor mall hallway w/ green floor arrows (cval_00 #07)"),
    ("custom_val", "vidor", "1015/8552588607", "vidor", "1105/8552604535", "siglip2_visual", 0.9679,
     "same snow hill & girls in purple jacket sledding, consecutive Flickr IDs (siglip_03_vidor_8552.jpg)"),
    ("custom_val", "vidor", "0009/5839525425", "vidor", "0029/5839594215", "siglip2_visual", 0.9470,
     "same mountain biker in B&W jersey on same trail, consecutive Flickr IDs (grid_1 m11)"),
    ("custom_val", "ua_detrac", "MVI_40161", "ua_detrac", "MVI_40172", "siglip2_visual", 0.9572,
     "exact same UA-DETRAC fixed overpass traffic camera (cval_02 #18)"),
    ("custom_val", "ua_detrac", "MVI_40161", "ua_detrac", "MVI_40171", "siglip2_visual", 0.9539,
     "exact same UA-DETRAC fixed overpass traffic camera (cval_03 #24)"),
]

# Tier-B advisory: same Charades actor/house or same concert venue in Primary val, distinct scripts/songs
ROUND2_TIER_B_SAME_ACTOR_VENUE = [
    ("val", "lvos_v2:cdzAjcuN", "burst", "Charades/HSKVH", 0.9539, "same woman in green hoodie & stairway"),
    ("val", "lvos_v2:cdzAjcuN", "burst", "Charades/JMPKP", 0.9354, "same woman in green hoodie & stairway"),
    ("val", "lvos_v2:cdzAjcuN", "burst", "Charades/LHTSI", 0.9220, "same woman in green hoodie & house"),
    ("val", "lvos_v2:xQZlxhxV", "burst", "Charades/GL2JW", 0.9487, "same Charades kitchen & actor"),
    ("val", "lvos_v2:xQZlxhxV", "burst", "Charades/BI6Y4", 0.9369, "same Charades kitchen & actor"),
    ("val", "lvos_v2:xQZlxhxV", "burst", "Charades/PJUM0", 0.9321, "same Charades kitchen, actor & outfit"),
    ("val", "lvos_v2:xQZlxhxV", "burst", "Charades/3N1I2", 0.9234, "same Charades kitchen"),
    ("val", "lvos_v2:fPXVkKyC", "burst", "Charades/E8468", 0.9471, "same woman in brown vest & pink room"),
    ("val", "lvos_v2:fPXVkKyC", "burst", "Charades/O8DER", 0.9358, "same woman & pink room"),
    ("val", "lvos_v2:fPXVkKyC", "burst", "Charades/KPHP5", 0.9345, "same woman & room"),
    ("val", "lvos_v2:fPXVkKyC", "burst", "Charades/CYLQ0", 0.9288, "same woman in brown vest & room"),
    ("val", "lvos_v2:fPXVkKyC", "burst", "Charades/Z6HEA", 0.9270, "same woman & room"),
    ("val", "lvos_v2:fPXVkKyC", "burst", "Charades/MZ9X7", 0.9248, "same woman & room"),
    ("val", "lvos_v2:K3OUeINk", "burst", "LaSOT/microphone-12", 0.9382, "same Tony Bennett & Lady Gaga concert/stage"),
]


def cmd_blocklist(args):
    """Build the machine-readable leak blocklist uniting Phase-2 pixel/hp-NCC + Round-2 SigLIP2 & walnut fcb2eff.

    Tier-1 = pixel-identical footage (hp-NCC >= 0.95) OR visually-verified same-source-video/sibling recordings
    (ROUND2_VISUALLY_CONFIRMED). Train side is expanded to EVERY release window of the same (dataset, video)
    and of the same upstream recording family.
    Tier-2 = same-actor/venue/rig sessions (advisory, NOT blocked in Tier-1).
    """
    recording = _recording_fn()
    rel_dir = RELEASE_ROOT / "dataset-2026.11.26.27"
    win2rec = {}
    by_video = defaultdict(list)
    by_family = defaultdict(list)
    for rel in ("train_v2", "exp_4k_v1"):
        for r in iter_release_records(rel_dir / rel / "annotations" / "train.jsonl"):
            win2rec[r["clip_id"]] = (rel, r["dataset"], r["video"])
            by_video[(r["dataset"], r["video"])].append((rel, r["clip_id"]))
            try:
                fam, cid = recording(r["dataset"], r["video"])
            except Exception:
                fam, cid = r["dataset"], r["video"]
            by_family[f"{fam}:{cid}"].append((rel, r["clip_id"]))
    allrows = json.loads((TX_DIR / "tarcompare_all_rows.json").read_text())
    tier1 = [r for r in allrows if r["hp_ncc128"] >= args.tier1_hp and r["ncc128"] >= 0.99]
    t1b = [r for r in allrows if (f'{r["eval_ds"]}:{r["eval_video"]}', r["train_window"]) in MANUAL_TIER1B]
    for r in t1b:
        r["tier"] = "1b-manual-visual"
    tier1 = tier1 + [r for r in t1b if r not in tier1]
    tier2 = [r for r in allrows if r not in tier1 and (r["cos"] >= 0.985 or r["hp_ncc128"] >= 0.8)]
    blocked_videos, blocked_windows, evidence = {}, {}, []
    eval_videos = defaultdict(set)

    def _add_blocked(eval_split, eval_ds, eval_video, ds, vid, ev_entry):
        try:
            fam, cid = recording(ds, vid)
        except Exception:
            fam, cid = ds, vid
        wins = set(by_video[(ds, vid)]) | set(by_family[f"{fam}:{cid}"])
        if not wins:
            raise RuntimeError(f"Blocked video {ds}:{vid} has 0 windows in release {rel_dir}")
        key = f"{ds}:{vid}"
        blocked_videos.setdefault(
            key,
            {"dataset": ds, "video": vid, "recording_key": f"{fam}:{cid}",
             "matched_eval_videos": set(), "eval_splits": set()},
        )
        blocked_videos[key]["matched_eval_videos"].add(f"{eval_ds}:{eval_video}")
        blocked_videos[key]["eval_splits"].add(eval_split)
        for rl, w in wins:
            blocked_windows[f"{rl}:{w}"] = key
        eval_videos[eval_split].add(f"{eval_ds}:{eval_video}")
        evidence.append(ev_entry)

    for r in tier1:
        rel, ds, vid = win2rec[r["train_window"]]
        _add_blocked(
            r["eval_split"], r["eval_ds"], r["eval_video"], ds, vid,
            {k: r[k] for k in ("eval_split", "eval_clip", "eval_ds", "eval_video", "train_window", "cos", "ham", "ncc128", "hp_ncc128", "flip")}
            | {"train_dataset": ds, "train_video": vid, "source": r.get("tier", "phase2_pixel_hpncc")},
        )

    for eval_split, eds, evid, tds, tvid, src_tag, scos, note in ROUND2_VISUALLY_CONFIRMED:
        wins = sorted(by_video[(tds, tvid)])
        _add_blocked(
            eval_split, eds, evid, tds, tvid,
            {"eval_split": eval_split, "eval_ds": eds, "eval_video": evid,
             "train_dataset": tds, "train_video": tvid,
             "train_window": wins[0][1] if wins else "",
             "siglip2_cos": scos, "source": src_tag, "visual_note": note},
        )

    for v in blocked_videos.values():
        v["matched_eval_videos"] = sorted(v["matched_eval_videos"])
        v["eval_splits"] = sorted(v["eval_splits"])

    # Remove promoted Round-2 videos from informational tier2 list
    tier2 = [r for r in tier2 if f'{win2rec[r["train_window"]][1]}:{win2rec[r["train_window"]][2]}' not in blocked_videos]

    tier_b_advisory = []
    for esp, ev, tds, tvid, scos, note in ROUND2_TIER_B_SAME_ACTOR_VENUE:
        if not by_video[(tds, tvid)]:
            raise RuntimeError(f"Tier-B video {tds}:{tvid} has 0 windows in release {rel_dir}")
        try:
            fam, cid = recording(tds, tvid)
        except Exception:
            fam, cid = tds, tvid
        tier_b_advisory.append({
            "eval_split": esp, "eval_video": ev, "train_dataset": tds, "train_video": tvid,
            "recording_key": f"{fam}:{cid}", "siglip2_cos": scos, "note": note,
            "n_release_windows": len(by_video[(tds, tvid)]),
        })

    out = {
        "schema": "cross_dataset_leak_blocklist.v1",
        "release_tag": "dataset-2026.11.26.27",
        "criteria": (
            "tier1: (a) decoded 128x128 gray NCC>=0.99 AND high-pass NCC>=%.2f (identical footage, all 8 val x all train frames, "
            "flip-invariant), (b) MANUAL_TIER1B temporally-offset identical video, and (c) ROUND2_VISUALLY_CONFIRMED "
            "(SigLIP 2-giant 1536-d full-corpus sweep + walnut fcb2eff cross-diff, 100%% visually verified at high-res)" % args.tier1_hp
        ),
        "eval_manifests": ["val_videos.json", "custom_val_videos.json"],
        "tier1_eval_videos": {k: sorted(v) for k, v in eval_videos.items()},
        "blocked_train_videos": sorted(blocked_videos.values(), key=lambda d: (d["dataset"], d["video"])),
        "blocked_train_windows": sorted(blocked_windows),
        "blocked_train_window_video": dict(sorted(blocked_windows.items())),  # "release:window" -> "dataset:video"
        "evidence": evidence,
        "tier2_informational_same_scene_not_blocked": [
            {k: r[k] for k in ("eval_split", "eval_ds", "eval_video", "train_window", "cos", "ncc128", "hp_ncc128")} for r in tier2],
        "tier_b_same_actor_venue_advisory": tier_b_advisory,
    }
    outp = Path(args.out)
    outp.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in out.items()}, indent=1))
    print("wrote", outp, outp.stat().st_size, "bytes")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("meta")
    p.add_argument("--verify-sha", action="store_true")
    p.set_defaults(fn=cmd_meta)
    p = sub.add_parser("fineweb")
    p.add_argument("--tag", default="val")
    p.add_argument("--pilot", type=int, default=0, help="scan only the first N train shards")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--control-shard", type=int, default=None,
                   help="use train shard K as the pseudo-val index (negative control for baseline overlap)")
    p.set_defaults(fn=cmd_fineweb)
    p = sub.add_parser("pixels")
    p.add_argument("--train-manifest", default="train_manifest_v4_local_subset.json")
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--skip-scan", action="store_true")
    p.add_argument("--cos-thr", type=float, default=0.94)
    p.add_argument("--ham-thr", type=int, default=6)
    p.add_argument("--refine-max", type=int, default=400)
    p.add_argument("--hp-thr", type=float, default=0.80)
    p.set_defaults(fn=cmd_pixels)
    p = sub.add_parser("tarscan")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--pilot-shards", type=int, default=0)
    p.add_argument("--max-windows", type=int, default=0, help="cap windows per shard (pilot)")
    p.add_argument("--stride", type=int, default=1, help="use every Nth frame of each window")
    p.set_defaults(fn=cmd_tarscan)
    p = sub.add_parser("tarscan-exp4k")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stride", type=int, default=1)
    p.set_defaults(fn=cmd_tarscan_exp4k)
    p = sub.add_parser("viz")
    p.add_argument("--out-dir", default=str(SCRATCH / "viz_conf"))
    p.add_argument("--border-cos", type=float, default=0.97)
    p.add_argument("--hp-min", type=float, default=0.8)
    p.set_defaults(fn=cmd_viz)
    p = sub.add_parser("blocklist")
    p.add_argument("--tier1-hp", type=float, default=0.95)
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "cross_dataset_leak_blocklist.json"))
    p.set_defaults(fn=cmd_blocklist)
    p = sub.add_parser("tarcompare")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--cos-thr", type=float, default=0.94)
    p.add_argument("--ham-thr", type=int, default=6)
    p.add_argument("--hp-thr", type=float, default=0.80)
    p.add_argument("--min-std", type=float, default=6.0)
    p.add_argument("--refine-max", type=int, default=6000)
    p.set_defaults(fn=cmd_tarcompare)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
