#!/usr/bin/env python
"""Read-only train / val / custom_val / test overlap & leakage auditor (CPU ONLY).

Never touches a GPU, never writes inside data/, src/, scripts/, tests/. Output goes to
``--out-dir`` (default: /tmp/audit_data_overlap) and stdout only. Uses JSON/NPZ (zero pickle).

Sub-commands
------------
  meta     Layer 1/2: SHA256 locks, val_blocklist integrity, manifest/shard/recording-key/
           video/cross-dataset-alias/source-group overlap across all train manifests vs
           val / custom_val / test AND eval vs eval.
  sigs     Layer 3a: extract per-frame CPU signatures for every shard in scope
           (blake2b-64 raw frame bytes, 16x16 RGB area thumbnail, dHash + hflip dHash,
           aHash + hflip aHash).
  match    Layer 3b: match every shard frame against all eval frames (+hflip) via:
           (1) exact raw-byte hash, (2) 16x16 RGB cosine >= --cos-thr,
           (3) 16x16 Grayscale cosine >= --gray-cos-thr,
           (4) 4-band 16-bit pigeonhole dHash (Hamming <= 3) and aHash (Hamming <= 2).
  report   Aggregate match results into clip-pair tiers and save JSON summary.
  verify   Layer 3c: full-resolution 512x512 verification (interior-cropped 64x64 RGB/gray cos,
           Sobel edge cos, 512x512 L1 MAE, black-border detection, ORB+RANSAC homography).
  check    Fast (<3s) pre-training / CI gate: verifies frozen eval SHA256 locks, Option-A
           shard/row-count alignment, top-level exclude_recording_keys filtering, zero overlap
           with val/custom_val/test/val_blocklist, zero Tier-A leaks, and (when --enforce-rec-tier-b
           or exclude_policy=='tier_a_plus_rec_tier_b' / '*noleak*') zero recommended Tier-B leaks.
  all      meta + sigs + match + report + verify.

Only metadata + pixel signatures of test_locked are read (for overlap detection); NO model is run.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import hashlib
import json
import multiprocessing as mp
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path("/home/catid/second")
MAN_DIR = REPO / "data" / "manifests"
EVAL_MANIFESTS = {
    "val": MAN_DIR / "val_videos.json",
    "custom_val": MAN_DIR / "custom_val_videos.json",
    "test": MAN_DIR / "test_videos.json",
}
ACTIVE_TRAIN = [
    "train_manifest_v8_clean.json",
    "train_manifest_v9_mevis_lvis_longsav.json",
    "train_manifest_v10_t16_longsav.json",
]
DEFAULT_QUARANTINE = REPO / "results_vos" / "leak_quarantine_keys.json"
DEFAULT_OUT = REPO / ".cache" / "audit_data_overlap"

GENERIC_STEMS = {
    "train", "val", "test", "video", "clip", "camera_0", "camera_1",
    "0000", "0001", "0002", "0003", "0004", "0005", "0006", "0007",
}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve_shard(cache_root: str, s) -> str:
    p = s["path"] if isinstance(s, dict) else s
    return os.path.realpath(p if os.path.isabs(p) else os.path.join(cache_root, p))


def _load_manifest_detailed(path: Path, apply_excludes: bool = True):
    """-> (manifest dict, shard dirs (realpath), active clip dicts with _shard/_idx, stats dict)."""
    m = json.loads(Path(path).read_text())
    cr = m.get("cache_root", str(REPO / "data" / "vos_cache"))
    raw_excl = m.get("exclude_recording_keys")
    exclude_type_ok = raw_excl is None or (
        isinstance(raw_excl, list) and all(isinstance(x, str) for x in raw_excl)
    )
    exclude_rks = set(raw_excl) if (apply_excludes and exclude_type_ok and raw_excl) else set()

    shards, clips = [], []
    disk_clips = 0
    excluded_clips = 0
    matched_exclude_rks: set[str] = set()
    misaligned_shards: list[tuple[str, int, int, int]] = []

    for s in m.get("shards", []):
        sp = resolve_shard(cr, s)
        shards.append(sp)
        meta = json.loads((Path(sp) / "meta.json").read_text())
        meta_clips = meta["clips"]
        lc = len(meta_clips)
        mc = int(meta.get("num_clips", lc))
        sc = int(s["num_clips"]) if (isinstance(s, dict) and "num_clips" in s) else lc
        if not (lc == mc == sc):
            misaligned_shards.append((sp, sc, mc, lc))
        disk_clips += lc
        for i, c in enumerate(meta_clips):
            rk = str(c.get("recording_key", f"{c.get('dataset', '')}:{c.get('video', '')}"))
            if exclude_rks and rk in exclude_rks:
                excluded_clips += 1
                matched_exclude_rks.add(rk)
                continue
            c = dict(c)
            c["_shard"], c["_idx"] = sp, i
            clips.append(c)

    stats = {
        "disk_clips": disk_clips,
        "excluded_clips": excluded_clips,
        "exclude_keys_declared": len(exclude_rks),
        "exclude_keys_matched": len(matched_exclude_rks),
        "misaligned_shards": misaligned_shards,
        "exclude_type_ok": exclude_type_ok,
    }
    return m, shards, clips, stats


def load_manifest(path: Path, apply_excludes: bool = True):
    """-> (manifest dict, list of shard dirs (realpath), list of active clip dicts with _shard/_idx)."""
    m, shards, clips, _ = _load_manifest_detailed(path, apply_excludes=apply_excludes)
    return m, shards, clips


def split_of_shard(sp: str) -> str | None:
    s = sp + "/"
    if "/val_frozen/" in s:
        return "val"
    if "/custom_val_frozen/" in s:
        return "custom_val"
    if "/test_locked/" in s:
        return "test"
    return None


def popcount64(arr: np.ndarray) -> np.ndarray:
    return np.bitwise_count(arr).astype(np.int32)


# --------------------------------------------------------------------------------------
# Layer 1/2 : metadata / key / alias / source-group overlap
# --------------------------------------------------------------------------------------
def canon_ids(c: dict) -> dict[str, set]:
    """Identifier families for one clip.

    'exact*' families indicate same-recording / cross-dataset-alias evidence;
    'group*' families indicate same-source-session / camera-rig / ride / flight-folder evidence.
    """
    ds = str(c.get("dataset", "")).lower()
    rk = str(c.get("recording_key", ""))
    vid = str(c.get("video", ""))
    out: dict[str, set] = defaultdict(set)
    body = rk.split(":", 1)[1] if ":" in rk else rk
    out["exact_rk"].add(rk.lower())
    out["exact_video"].add(vid.lower())
    out["exact_body"].add(body.lower())

    base = vid.rsplit("/", 1)[-1].lower()
    base = re.sub(r"\.(mp4|avi|mkv|mov|webm)$", "", base)
    if len(base) >= 5 and base not in GENERIC_STEMS:
        if not (base.isdigit() and len(base) <= 6):
            out["exact_basename"].add(base)

    for m in re.finditer(r"sav_\d{6}", (vid + " " + rk).lower()):
        out["exact_sav6"].add(m.group(0))

    m = re.match(r"youtube:(.+)", rk)
    if m:
        out["exact_youtube"].add(m.group(1))
    if ds == "openvid_hd":
        yt = base.split("_")[0]
        if len(yt) == 11:
            out["exact_youtube"].add(yt)
    if ds in ("trackingnet", "trackingnet_b2"):
        yt = base.rsplit("_", 1)[0]
        if len(yt) == 11:
            out["exact_youtube"].add(yt)

    if ds == "burst" and "/" in vid:
        _, sub_vid = vid.split("/", 1)
        sub_l = sub_vid.lower()
        out["exact_cross_subid"].add(sub_l)
        if sub_l.startswith("v_"):
            out["exact_cross_subid"].add(sub_l[2:])
    if ds in ("bdd100k_mot", "argoverse_hd", "vidor", "davis2017", "lvos_v2", "mosev2", "mevisv2"):
        out["exact_cross_subid"].add(base)

    # ---- Source-group (same session / ride / rig / flight-folder) IDs ----
    if ds == "bdd100k_mot":
        out["group_bdd_ride"].add(vid.split("-")[0].lower())
    if ds == "droid":
        out["group_droid_session"].add(re.sub(r"_ext\d+$", "", vid).lower())
        out["group_droid_lab_rig_day"].add(re.sub(r"[-_]\d{2}h-\d{2}m-\d{2}s(_ext\d+)?$", "", vid).lower())
        out["group_droid_lab_rig"].add(
            re.sub(r"_\d{4}-\d{2}-\d{2}[-_]\d{2}h-\d{2}m-\d{2}s(_ext\d+)?$", "", vid).lower()
        )
    if ds == "imageomics_4k_drones":
        out["group_drone_folder"].add(os.path.dirname(vid).lower())
    if ds == "smartspaces":
        out["group_smartspaces_scene"].add(vid.split("/")[0].lower())
    if ds == "physicalai_manip":
        out["group_phys_episode"].add(
            re.sub(r"_(head|world|wrist|external|left|right)_camera", "", vid).lower()
        )
        out["group_phys_task"].add(re.sub(r"_episode_\d+$", "", body).lower())
        out["group_phys_scene"].add(body.split("/")[0].lower())
    if ds == "xsvid_v2":
        stem = re.sub(r"(_source_\d+|part\d+.*|-seg\d+.*|_\d+)$", "", vid, flags=re.I).rstrip("-_")
        out["group_xsvid_video"].add(stem.lower())
    if ds in ("trackingnet", "trackingnet_b2"):
        out["group_tn_youtube"].add(base.rsplit("_", 1)[0].lower())
    if ds == "aot":
        parts = vid.split("/")
        if len(parts) >= 2:
            out["group_aot_scene"].add(parts[1].lower())
    if ds == "openvid_hd":
        out["group_openvid_yt"].add(base.split("_")[0].lower())
    if ds == "bop_industrial":
        out["group_bop_obj"].add(re.sub(r"_(up|down|left|right)$", "", vid).lower())
    return out


EXACT_FAMS = (
    "exact_rk",
    "exact_video",
    "exact_basename",
    "exact_sav6",
    "exact_youtube",
    "exact_body",
    "exact_cross_subid",
)


def run_meta(out_dir: Path) -> dict:
    res: dict = {"sha_locks": {}}
    for shaf in sorted(MAN_DIR.glob("*.sha256")):
        line = shaf.read_text().split()
        want, name = line[0], line[1]
        have = sha256_file(MAN_DIR / name)
        res["sha_locks"][name] = {"expected": want, "actual": have, "ok": want == have}

    ev = {k: load_manifest(v) for k, v in EVAL_MANIFESTS.items()}
    ev_ids = {k: defaultdict(lambda: defaultdict(set)) for k in ev}
    for k, (_, _, clips) in ev.items():
        for c in clips:
            for fam, vals in canon_ids(c).items():
                for v in vals:
                    ev_ids[k][fam][v].add(c["recording_key"])
    ev_cids = {k: {c["clip_id"] for c in clips} for k, (_, _, clips) in ev.items()}
    ev_rk = {k: {c["recording_key"] for c in clips} for k, (_, _, clips) in ev.items()}
    ev_shards = {k: set(s) for k, (_, s, _) in ev.items()}
    res["eval"] = {
        k: {"clips": len(c), "shards": len(s), "recording_keys": len(ev_rk[k])}
        for k, (_, s, c) in ev.items()
    }

    bl = json.loads((MAN_DIR / "val_blocklist.json").read_text())
    bl_keys = set(bl["recording_keys"])
    bl_pairs = {tuple(x) for x in bl.get("exact_pairs", [])}
    bl_non_num = set(bl.get("non_numeric_basenames", []))
    res["blocklist"] = {
        "recording_keys": len(bl_keys),
        "exact_pairs": len(bl_pairs),
        "non_numeric_basenames": len(bl_non_num),
        "flight_scene_ids": len(bl.get("flight_scene_ids", [])),
    }
    res["eval_not_in_blocklist"] = {k: sorted(ev_rk[k] - bl_keys) for k in ev}

    res["eval_vs_eval"] = {}
    ks = list(ev)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = ks[i], ks[j]
            row = {
                "shard_overlap": len(ev_shards[a] & ev_shards[b]),
                "clip_id_overlap": len(ev_cids[a] & ev_cids[b]),
                "recording_key_overlap": len(ev_rk[a] & ev_rk[b]),
            }
            for fam in EXACT_FAMS:
                ov = set(ev_ids[a][fam]) & set(ev_ids[b][fam])
                row[fam] = len(ov)
                if ov:
                    row[fam + "_examples"] = sorted(ov)[:10]
            groups = {}
            for fam in sorted(f for f in set(ev_ids[a]) | set(ev_ids[b]) if f.startswith("group_")):
                ov = set(ev_ids[a][fam]) & set(ev_ids[b][fam])
                if ov:
                    groups[fam] = {
                        "n_groups": len(ov),
                        "examples": [
                            (g, sorted(ev_ids[a][fam][g])[:2], sorted(ev_ids[b][fam][g])[:2])
                            for g in sorted(ov)[:5]
                        ],
                    }
            row["same_source_group"] = groups
            res["eval_vs_eval"][f"{a}~{b}"] = row

    trains = sorted(p for p in MAN_DIR.glob("train_manifest_*.json"))
    res["train"] = {}
    for tp in trains:
        m_tr, shards, clips, st = _load_manifest_detailed(tp, apply_excludes=True)
        tr_ids = defaultdict(lambda: defaultdict(set))
        tr_rk = set()
        tr_pairs = set()
        for c in clips:
            tr_rk.add(c["recording_key"])
            tr_pairs.add((c["dataset"], c["video"]))
            for fam, vals in canon_ids(c).items():
                for v in vals:
                    tr_ids[fam][v].add(c["recording_key"])
        cids = {c["clip_id"] for c in clips}
        bl_ov = sorted(tr_rk & bl_keys)
        pair_ov = sorted(tr_pairs & bl_pairs)
        row = {
            "clips": len(clips),
            "disk_clips": st["disk_clips"],
            "excluded_clips": st["excluded_clips"],
            "exclude_recording_keys_n": st["exclude_keys_declared"],
            "exclude_policy": m_tr.get("exclude_policy"),
            "misaligned_shards_n": len(st["misaligned_shards"]),
            "shards": len(shards),
            "recording_keys": len(tr_rk),
            "active": tp.name in ACTIVE_TRAIN,
            "blocklist_overlap_n": len(bl_ov),
            "blocklist_overlap": bl_ov[:25],
            "blocklist_exact_pair_overlap_n": len(pair_ov),
        }
        for k in ev:
            r = {
                "shard_dir_overlap": len(set(shards) & ev_shards[k]),
                "clip_id_overlap": len(cids & ev_cids[k]),
                "recording_key_overlap": len(tr_rk & ev_rk[k]),
            }
            for fam in EXACT_FAMS:
                ov = set(tr_ids[fam]) & set(ev_ids[k][fam])
                r[fam] = len(ov)
                if ov:
                    r[fam + "_examples"] = [
                        (g, sorted(tr_ids[fam][g])[:2], sorted(ev_ids[k][fam][g])[:2])
                        for g in sorted(ov)[:10]
                    ]
            groups = {}
            for fam in sorted(f for f in tr_ids if f.startswith("group_")):
                ov = set(tr_ids[fam]) & set(ev_ids[k][fam])
                if ov:
                    groups[fam] = {
                        "n_groups": len(ov),
                        "examples": [
                            (g, sorted(tr_ids[fam][g])[:2], sorted(ev_ids[k][fam][g])[:2])
                            for g in sorted(ov)[:5]
                        ],
                    }
            r["same_source_group"] = groups
            row[k] = r
        res["train"][tp.name] = row
    (out_dir / "meta.json").write_text(json.dumps(res, indent=1, default=str))
    return res


# --------------------------------------------------------------------------------------
# Fast CI / Pre-Training Cleanliness Gate (`check`)
# --------------------------------------------------------------------------------------
def run_check(
    manifests: list[Path],
    quarantine_path: Path,
    enforce_tier_b: bool = False,
    enforce_rec_tier_b: bool = False,
) -> int:
    """Fast (<3s) pre-training CI gate: returns 0 if clean, 1 on any violation."""
    ok = True
    # 1. Verify frozen eval SHA256 locks
    for split, mpath in EVAL_MANIFESTS.items():
        shaf = mpath.with_suffix(".sha256")
        want = shaf.read_text().split()[0]
        have = sha256_file(mpath)
        if want != have:
            print(f"[FAIL] SHA256 mismatch on frozen {mpath.name}: expected={want} actual={have}", file=sys.stderr)
            ok = False

    # 2. Load eval keys + val_blocklist + quarantine list
    ev_rk: dict[str, set[str]] = {}
    ev_shards: dict[str, set[str]] = {}
    ev_sav6: dict[str, set[str]] = {}
    for split, mpath in EVAL_MANIFESTS.items():
        _, shards, clips = load_manifest(mpath)
        ev_shards[split] = set(shards)
        ev_rk[split] = {c["recording_key"] for c in clips}
        ev_sav6[split] = {
            m.group(0)
            for c in clips
            for m in re.finditer(r"sav_\d{6}", (c.get("video", "") + " " + c["recording_key"]).lower())
        }

    bl = json.loads((MAN_DIR / "val_blocklist.json").read_text())
    bl_keys = set(bl["recording_keys"])

    tier_a_keys: set[str] = set()
    tier_b_rec_keys: set[str] = set()
    tier_b_keys: set[str] = set()
    if quarantine_path.is_file():
        q = json.loads(quarantine_path.read_text())
        tier_a_keys = set(q.get("tier_a_recording_keys", []))
        tier_b_rec_keys = set(q.get("tier_b_recommended_recording_keys", []))
        tier_b_keys = set(q.get("tier_b_recording_keys", []))
    else:
        print(f"[FAIL] Missing quarantine file: {quarantine_path}", file=sys.stderr)
        ok = False

    for mp_ in manifests:
        mpath = Path(mp_).resolve()
        errs = []
        sha_note = "no-sha256"
        # Check manifest .sha256 if present
        shaf = mpath.with_suffix(".sha256")
        if shaf.is_file():
            want = shaf.read_text().split()[0]
            have = sha256_file(mpath)
            if want != have:
                errs.append(f"sha256_mismatch(expected={want[:12]}, actual={have[:12]})")
                sha_note = "sha256=FAIL"
            else:
                sha_note = "sha256=ok"

        m, shards, clips, st = _load_manifest_detailed(mpath, apply_excludes=True)
        if not st["exclude_type_ok"]:
            errs.append("exclude_recording_keys_invalid_type")
        if st["misaligned_shards"]:
            errs.append(
                f"shard_row_alignment_mismatch={len(st['misaligned_shards'])} "
                f"(e.g. {st['misaligned_shards'][:2]})"
            )
        if "num_clips" in m and int(m["num_clips"]) != len(clips):
            errs.append(f"top_num_clips_mismatch(manifest={m['num_clips']}, active={len(clips)})")
        if "num_clips_raw" in m and int(m["num_clips_raw"]) != st["disk_clips"]:
            errs.append(f"top_num_clips_raw_mismatch(manifest={m['num_clips_raw']}, disk={st['disk_clips']})")
        if "num_clips_excluded" in m and int(m["num_clips_excluded"]) != st["excluded_clips"]:
            errs.append(
                f"top_num_clips_excluded_mismatch(manifest={m['num_clips_excluded']}, actual={st['excluded_clips']})"
            )

        sh_set = set(shards)
        tr_rk = {c["recording_key"] for c in clips}
        tr_sav6 = {
            m_.group(0)
            for c in clips
            for m_ in re.finditer(r"sav_\d{6}", (c.get("video", "") + " " + c["recording_key"]).lower())
        }

        for split in EVAL_MANIFESTS:
            if sh_set & ev_shards[split]:
                errs.append(f"shard_overlap({split})={len(sh_set & ev_shards[split])}")
            if tr_rk & ev_rk[split]:
                errs.append(f"rk_overlap({split})={len(tr_rk & ev_rk[split])}")
            if tr_sav6 & ev_sav6[split]:
                errs.append(f"sav6_overlap({split})={len(tr_sav6 & ev_sav6[split])}")
        if tr_rk & bl_keys:
            errs.append(f"val_blocklist_overlap={len(tr_rk & bl_keys)}")

        qa = sorted(tr_rk & tier_a_keys)
        qb_rec = sorted(tr_rk & tier_b_rec_keys)
        qb_all = sorted(tr_rk & tier_b_keys)
        qb_other = sorted(set(qb_all) - set(qb_rec))

        policy = m.get("exclude_policy")
        must_enforce_rec_b = (
            enforce_rec_tier_b
            or enforce_tier_b
            or (policy == "tier_a_plus_rec_tier_b")
            or ("noleak" in mpath.name)
        )
        if qa:
            errs.append(f"tier_a_pixel_leak_keys={len(qa)} (e.g. {qa[:5]})")
        if must_enforce_rec_b and qb_rec:
            errs.append(f"tier_b_rec_leak_keys={len(qb_rec)} (e.g. {qb_rec[:5]})")
        if enforce_tier_b and qb_other:
            errs.append(f"tier_b_other_keys={len(qb_other)} (e.g. {qb_other[:5]})")

        excl_info = (
            f", excluded={st['excluded_clips']}/{st['disk_clips']} via {st['exclude_keys_matched']}/{st['exclude_keys_declared']} excl_rks"
            if st["exclude_keys_declared"]
            else ""
        )
        if errs:
            ok = False
            print(f"[FAIL] {mpath.name} ({len(clips)} active clips{excl_info}, {sha_note}): " + "; ".join(errs))
        else:
            adv_parts = []
            if qb_rec:
                adv_parts.append(f"tier_b_rec_advisory={len(qb_rec)}")
            if qb_other:
                adv_parts.append(f"tier_b_physicalai_advisory={len(qb_other)}")
            note = f" ({', '.join(adv_parts)})" if adv_parts else ""
            rec_str = "0 rec-tier-B" if len(qb_rec) == 0 else f"{len(qb_rec)} rec-tier-B"
            print(
                f"[PASS] {mpath.name} ({len(clips)} active clips{excl_info}, {len(tr_rk)} rks, {sha_note}): "
                f"0 eval/blocklist/tier-A, {rec_str} leaks{note}"
            )

    return 0 if ok else 1


# --------------------------------------------------------------------------------------
# Layer 3a : signature extraction
# --------------------------------------------------------------------------------------
def sig_path(out_dir: Path, sp: str) -> Path:
    return out_dir / "sigs" / (hashlib.md5(sp.encode()).hexdigest() + ".npz")


def extract_one(args):
    sp, out_dir, drop_cache = args
    import cv2

    cv2.setNumThreads(1)
    out = sig_path(Path(out_dir), sp)
    if out.exists():
        try:
            with np.load(out, allow_pickle=False) as z:
                if "ah" in z and "ahf" in z:
                    return sp, "cached", 0.0
        except Exception:
            pass
    t0 = time.time()
    meta = json.loads((Path(sp) / "meta.json").read_text())
    n, T, H, W = int(meta["num_clips"]), int(meta["T"]), int(meta["H"]), int(meta["W"])
    rgb = Path(sp) / "rgb.bin"
    mm = np.memmap(rgb, dtype=np.uint8, mode="r", shape=(n, T, H, W, 3))
    nf = n * T
    h = np.empty(nf, np.uint64)
    e16 = np.empty((nf, 16, 16, 3), np.uint8)
    dh = np.empty(nf, np.uint64)
    dhf = np.empty(nf, np.uint64)
    ah = np.empty(nf, np.uint64)
    ahf = np.empty(nf, np.uint64)
    pw = np.uint64(1) << np.arange(64, dtype=np.uint64)
    k = 0
    for i in range(n):
        for t in range(T):
            fr = np.ascontiguousarray(mm[i, t])
            h[k] = int.from_bytes(hashlib.blake2b(fr.data, digest_size=8).digest(), "little")
            e16[k] = cv2.resize(fr, (16, 16), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
            a = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
            b = cv2.resize(np.ascontiguousarray(g[:, ::-1]), (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
            dh[k] = ((a[:, 1:] > a[:, :-1]).reshape(-1).astype(np.uint64) * pw).sum()
            dhf[k] = ((b[:, 1:] > b[:, :-1]).reshape(-1).astype(np.uint64) * pw).sum()
            g8 = cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
            m8 = float(g8.mean())
            ah[k] = ((g8 > m8).reshape(-1).astype(np.uint64) * pw).sum()
            ahf[k] = ((g8[:, ::-1] > m8).reshape(-1).astype(np.uint64) * pw).sum()
            k += 1
    del mm
    if drop_cache:
        try:
            fd = os.open(rgb, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, h=h, e16=e16, dh=dh, dhf=dhf, ah=ah, ahf=ahf, n=n, T=T)
    os.replace(tmp, out)
    return sp, "ok", time.time() - t0


def all_shards() -> dict[str, dict]:
    """realpath shard -> {'manifests': [...]}"""
    info: dict[str, dict] = {}
    for mp_ in sorted(MAN_DIR.glob("*.json")):
        if "blocklist" in mp_.name or mp_.name == "latest_train_manifest.json":
            continue
        m = json.loads(mp_.read_text())
        cr = m.get("cache_root", str(REPO / "data" / "vos_cache"))
        for s in m.get("shards", []):
            sp = resolve_shard(cr, s)
            info.setdefault(sp, {"manifests": []})["manifests"].append(mp_.name)
    return info


def select_shards(scope: str) -> list[str]:
    info = all_shards()
    ev = [sp for sp, d in info.items() if split_of_shard(sp)]
    act = [
        sp
        for sp, d in info.items()
        if any(m in ACTIVE_TRAIN for m in d["manifests"]) and not split_of_shard(sp)
    ]
    leg = [sp for sp, d in info.items() if sp not in set(ev) | set(act)]
    if scope == "eval":
        return sorted(ev)
    if scope == "active":
        return sorted(ev) + sorted(act)
    return sorted(ev) + sorted(act) + sorted(leg)


def run_sigs(out_dir: Path, scope: str, workers: int):
    info = all_shards()
    shards = select_shards(scope)
    active = {sp for sp, d in info.items() if any(m in ACTIVE_TRAIN for m in d["manifests"])}
    jobs = [(sp, str(out_dir), sp not in active and not split_of_shard(sp)) for sp in shards]
    t0 = time.time()
    done = 0
    with mp.Pool(workers) as pool:
        for sp, st, dt in pool.imap_unordered(extract_one, jobs, chunksize=1):
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"[sigs:{scope}] {done}/{len(jobs)} elapsed={time.time()-t0:.1f}s", flush=True)


# --------------------------------------------------------------------------------------
# Layer 3b : matching (exact hash + RGB cos + Gray cos + dHash/aHash 4-band pigeonhole)
# --------------------------------------------------------------------------------------
_E = {}


def _norm_rows(e16: np.ndarray, flat_std: float = 3.0):
    x = e16.reshape(len(e16), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    nrm = np.linalg.norm(x, axis=1)
    flat = nrm / np.sqrt(x.shape[1]) < flat_std
    x /= np.maximum(nrm, 1e-6)[:, None]
    x[flat] = 0.0
    return x, flat


def _rgb16_to_gray16(e16: np.ndarray) -> np.ndarray:
    ef = e16.astype(np.float32)
    return 0.299 * ef[..., 0] + 0.587 * ef[..., 1] + 0.114 * ef[..., 2]


def _build_4band_index(vals_orig: np.ndarray, vals_flip: np.ndarray, flat: np.ndarray):
    tables = [defaultdict(list) for _ in range(4)]
    all_v = np.concatenate([vals_orig, vals_flip])
    all_flat = np.concatenate([flat, flat])
    pc = popcount64(all_v)
    good = (~all_flat) & (pc >= 6) & (pc <= 58)
    idxs = np.nonzero(good)[0]
    vgood = all_v[idxs]
    for b in range(4):
        keys = ((vgood >> np.uint64(16 * b)) & np.uint64(0xFFFF)).tolist()
        tb = tables[b]
        for k, idx in zip(keys, idxs.tolist()):
            tb[k].append(idx)
    return [{k: np.array(v, dtype=np.int32) for k, v in tb.items()} for tb in tables], all_v


def load_eval_bank(out_dir: Path):
    H, E16, DH, DHF, AH, AHF = [], [], [], [], [], []
    clip_tab = []
    for split, mpath in EVAL_MANIFESTS.items():
        _, shards, clips = load_manifest(mpath)
        by_shard = defaultdict(list)
        for c in clips:
            by_shard[c["_shard"]].append(c)
        for sp in shards:
            with np.load(sig_path(out_dir, sp), allow_pickle=False) as z:
                cl = by_shard[sp]
                for c in cl:
                    clip_tab.append((split, c["clip_id"], c["recording_key"], c["dataset"], sp, c["_idx"]))
                H.append(z["h"])
                E16.append(z["e16"])
                DH.append(z["dh"])
                DHF.append(z["dhf"])
                AH.append(z["ah"])
                AHF.append(z["ahf"])
    H = np.concatenate(H)
    E16 = np.concatenate(E16)
    DH = np.concatenate(DH)
    DHF = np.concatenate(DHF)
    AH = np.concatenate(AH)
    AHF = np.concatenate(AHF)
    T = 8
    assert len(H) == len(clip_tab) * T, (len(H), len(clip_tab))
    x, flat = _norm_rows(E16)
    xf, _ = _norm_rows(E16[:, :, ::-1, :].copy())
    g16 = _rgb16_to_gray16(E16)
    xg, gflat = _norm_rows(g16)
    xgf, _ = _norm_rows(g16[:, :, ::-1].copy())
    dh_idx, dh_all = _build_4band_index(DH, DHF, flat)
    ah_idx, ah_all = _build_4band_index(AH, AHF, flat)
    return {
        "H": H,
        "DH": DH,
        "DHF": DHF,
        "AH": AH,
        "AHF": AHF,
        "X": np.concatenate([x, xf]),
        "XG": np.concatenate([xg, xgf]),
        "flat": flat,
        "gflat": gflat,
        "dh_idx": dh_idx,
        "dh_all": dh_all,
        "ah_idx": ah_idx,
        "ah_all": ah_all,
        "clip_tab": clip_tab,
        "T": T,
        "M": len(H),
    }


def _init_match(out_dir, cos_thr, gray_cos_thr):
    global _E
    _E = load_eval_bank(Path(out_dir))
    _E["thr"] = cos_thr
    _E["gthr"] = gray_cos_thr
    _E["Xt"] = np.ascontiguousarray(_E["X"].T)
    _E["XGt"] = np.ascontiguousarray(_E["XG"].T)
    _E["hash2idx"] = defaultdict(list)
    for i, hv in enumerate(_E["H"].tolist()):
        _E["hash2idx"][hv].append(i)
    _E["ev_split_of_clip"] = [r[0] for r in _E["clip_tab"]]


def match_one(args):
    sp, out_dir = args
    mo = Path(out_dir) / "match" / (hashlib.md5(sp.encode()).hexdigest() + ".json")
    if mo.exists():
        return sp, "cached", 0.0
    t0 = time.time()
    with np.load(sig_path(Path(out_dir), sp), allow_pickle=False) as z:
        T = int(z["T"])
        n = int(z["n"])
        h, dh, ah = z["h"], z["dh"], z["ah"]
        e16 = z["e16"]
    x, flat = _norm_rows(e16)
    xg, _ = _norm_rows(_rgb16_to_gray16(e16))
    M = _E["M"]
    Tev = _E["T"]
    thr = _E["thr"]
    gthr = _E["gthr"]
    my_split = split_of_shard(sp)
    ev_split_of_clip = _E["ev_split_of_clip"]

    agg: dict = {}

    def record(tc, ec, flip, tf, ef, cosv, gcosv, dhd, ahd, exact):
        if my_split is not None and ev_split_of_clip[ec] == my_split:
            return
        key = (int(tc), int(ec), int(flip))
        r = agg.get(key)
        if r is None:
            r = agg[key] = [0, -1.0, -1.0, 64, 64, 0, 0, 0, 0, int(tf), int(ef), -2.0]
        r[0] += 1
        if cosv > r[1]:
            r[1] = float(cosv)
        if gcosv > r[2]:
            r[2] = float(gcosv)
        if dhd < r[3]:
            r[3] = int(dhd)
        if ahd < r[4]:
            r[4] = int(ahd)
        is_strict = (
            exact
            or (cosv >= 0.985 and dhd <= 8)
            or (cosv >= 0.995 and dhd <= 12)
            or (gcosv >= 0.990 and dhd <= 6)
            or (dhd <= 3 and ahd <= 4)
        )
        if is_strict:
            r[5] += 1
        r[6] += int(exact)
        r[7] |= 1 << int(tf)
        r[8] |= 1 << int(ef)
        score = (10.0 if exact else 0.0) + max(cosv, gcosv) - 0.02 * dhd
        if score > r[11]:
            r[9], r[10], r[11] = int(tf), int(ef), float(score)

    ex = 0
    for i, hv in enumerate(h.tolist()):
        js = _E["hash2idx"].get(hv)
        if js:
            tc, tf = divmod(i, T)
            for j in js:
                ec, ef = divmod(j, Tev)
                if my_split is not None and ev_split_of_clip[ec] == my_split:
                    continue
                record(tc, ec, 0, tf, ef, 1.0, 1.0, 0, 0, 1)
                ex += 1

    CH = 1024
    for a in range(0, len(x), CH):
        xs = x[a : a + CH]
        xgs = xg[a : a + CH]
        S = xs @ _E["Xt"]
        SG = xgs @ _E["XGt"]
        mask = (S >= thr) | (SG >= gthr)
        r_, c_ = np.nonzero(mask)
        if len(r_) == 0:
            continue
        cv = S[r_, c_]
        gcv = SG[r_, c_]
        flip = c_ >= M
        ej = np.where(flip, c_ - M, c_)
        tr = r_ + a
        dtrain = dh[tr]
        dev = np.where(flip, _E["DHF"][ej], _E["DH"][ej])
        dd = popcount64(dtrain ^ dev)
        atrain = ah[tr]
        aev = np.where(flip, _E["AHF"][ej], _E["AH"][ej])
        ad = popcount64(atrain ^ aev)
        tc_arr = tr // T
        tf_arr = tr % T
        ec_arr = ej // Tev
        ef_arr = ej % Tev
        for tc, tf, ec, ef, fl, cosv, gcosv, dhd, ahd in zip(
            tc_arr.tolist(),
            tf_arr.tolist(),
            ec_arr.tolist(),
            ef_arr.tolist(),
            flip.tolist(),
            cv.tolist(),
            gcv.tolist(),
            dd.tolist(),
            ad.tolist(),
        ):
            record(tc, ec, int(fl), tf, ef, cosv, gcosv, dhd, ahd, 0)

    dh_pc = popcount64(dh)
    ah_pc = popcount64(ah)
    dh_idx, dh_all = _E["dh_idx"], _E["dh_all"]
    ah_idx, ah_all = _E["ah_idx"], _E["ah_all"]
    X_ev, XG_ev = _E["X"], _E["XG"]

    for i in range(len(dh)):
        if flat[i]:
            continue
        tc, tf = divmod(i, T)
        if 6 <= dh_pc[i] <= 58:
            v = int(dh[i])
            cands = []
            for b in range(4):
                arr = dh_idx[b].get((v >> (16 * b)) & 0xFFFF)
                if arr is not None:
                    cands.append(arr)
            if cands:
                u = np.unique(np.concatenate(cands))
                dhd_arr = popcount64(np.uint64(v) ^ dh_all[u])
                hit = u[dhd_arr <= 3]
                if len(hit):
                    for col, dhd in zip(hit.tolist(), dhd_arr[dhd_arr <= 3].tolist()):
                        fl = int(col >= M)
                        ej = col - M if fl else col
                        ec, ef = divmod(ej, Tev)
                        if my_split is not None and ev_split_of_clip[ec] == my_split:
                            continue
                        cosv = float(np.dot(x[i], X_ev[col]))
                        gcosv = float(np.dot(xg[i], XG_ev[col]))
                        ahd = int(popcount64(np.uint64(ah[i]) ^ ah_all[col]))
                        record(tc, ec, fl, tf, ef, cosv, gcosv, dhd, ahd, 0)
        if 6 <= ah_pc[i] <= 58:
            v = int(ah[i])
            cands = []
            for b in range(4):
                arr = ah_idx[b].get((v >> (16 * b)) & 0xFFFF)
                if arr is not None:
                    cands.append(arr)
            if cands:
                u = np.unique(np.concatenate(cands))
                ahd_arr = popcount64(np.uint64(v) ^ ah_all[u])
                hit = u[ahd_arr <= 2]
                if len(hit):
                    for col, ahd in zip(hit.tolist(), ahd_arr[ahd_arr <= 2].tolist()):
                        fl = int(col >= M)
                        ej = col - M if fl else col
                        ec, ef = divmod(ej, Tev)
                        if my_split is not None and ev_split_of_clip[ec] == my_split:
                            continue
                        dhd = int(popcount64(np.uint64(dh[i]) ^ dh_all[col]))
                        cosv = float(np.dot(x[i], X_ev[col]))
                        gcosv = float(np.dot(xg[i], XG_ev[col]))
                        if dhd <= 14 or cosv >= 0.85 or gcosv >= 0.88:
                            record(tc, ec, fl, tf, ef, cosv, gcosv, dhd, ahd, 0)

    rows = [
        [
            k[0], k[1], k[2],
            v[0], round(v[1], 5), round(v[2], 5), v[3], v[4], v[5], v[6],
            bin(v[7]).count("1"), bin(v[8]).count("1"), v[9], v[10],
        ]
        for k, v in agg.items()
    ]
    mo.parent.mkdir(parents=True, exist_ok=True)
    tmp = mo.with_suffix(".tmp.json")
    tmp.write_text(
        json.dumps(
            {
                "shard": sp,
                "T": T,
                "n": n,
                "rows": rows,
                "flat_frames": int(flat.sum()),
                "frames": int(len(h)),
                "exact_frame_hits": ex,
            }
        )
    )
    os.replace(tmp, mo)
    return sp, "ok", time.time() - t0


def run_match(out_dir: Path, scope: str, workers: int, cos_thr: float, gray_cos_thr: float):
    shards = select_shards(scope)
    jobs = [(sp, str(out_dir)) for sp in shards]
    t0 = time.time()
    done = 0
    with mp.Pool(workers, initializer=_init_match, initargs=(str(out_dir), cos_thr, gray_cos_thr)) as pool:
        for sp, st, dt in pool.imap_unordered(match_one, jobs, chunksize=1):
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"[match:{scope}] {done}/{len(jobs)} elapsed={time.time()-t0:.1f}s", flush=True)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def build_eval_tab():
    ev_tab = []
    for split, mpath in EVAL_MANIFESTS.items():
        _, _, clips = load_manifest(mpath)
        for c in clips:
            ev_tab.append((split, c["clip_id"], c["recording_key"], c["dataset"], c["_shard"], c["_idx"]))
    return ev_tab


def run_report(out_dir: Path, scope: str, cos_thr: float, gray_cos_thr: float):
    info = all_shards()
    shards = select_shards(scope)
    ev_tab = build_eval_tab()
    rows_all = []
    tot_frames = tot_flat = tot_ex = 0
    for sp in shards:
        mo = Path(out_dir) / "match" / (hashlib.md5(sp.encode()).hexdigest() + ".json")
        if not mo.exists():
            continue
        d = json.loads(mo.read_text())
        tot_frames += d["frames"]
        tot_flat += d["flat_frames"]
        tot_ex += d["exact_frame_hits"]
        meta = json.loads((Path(sp) / "meta.json").read_text())
        for (tc, ec, fl, nf, mx, mgx, mdh, mah, nstrict, nex, ndtf, ndef, btf, bef) in d["rows"]:
            c = meta["clips"][tc]
            ev = ev_tab[ec]
            rows_all.append(
                {
                    "train_shard": sp,
                    "train_clip_idx": tc,
                    "train_clip": c["clip_id"],
                    "train_rk": c["recording_key"],
                    "train_video": c.get("video", ""),
                    "train_ds": c["dataset"],
                    "train_split": split_of_shard(sp) or "train",
                    "train_manifests": info[sp]["manifests"],
                    "eval_split": ev[0],
                    "eval_clip": ev[1],
                    "eval_rk": ev[2],
                    "eval_ds": ev[3],
                    "eval_shard": ev[4],
                    "eval_clip_idx": ev[5],
                    "flip": fl,
                    "n_pairs": nf,
                    "n_distinct_tf": ndtf,
                    "n_distinct_ef": ndef,
                    "max_cos": mx,
                    "max_gcos": mgx,
                    "min_dh": mdh,
                    "min_ah": mah,
                    "n_strict": nstrict,
                    "n_exact": nex,
                    "best_tf": btf,
                    "best_ef": bef,
                    "T": d["T"],
                }
            )
    out = {
        "scope": scope,
        "cos_thr": cos_thr,
        "gray_cos_thr": gray_cos_thr,
        "shards_matched": len(shards),
        "frames_scanned": tot_frames,
        "flat_frames_skipped": tot_flat,
        "exact_frame_hash_hits": tot_ex,
        "pairs": len(rows_all),
    }
    (Path(out_dir) / "pairs.json").write_text(json.dumps(rows_all))

    def tier(r):
        if r["n_exact"] > 0:
            return "T0_exact_frame_bytes"
        if r["n_strict"] >= 1:
            return "T1_near_identical_frame"
        if r["max_cos"] >= 0.96 or r["min_dh"] <= 6 or (r["n_distinct_tf"] >= 2 and r["max_cos"] >= 0.94):
            return "T2_high_similarity"
        return "T3_moderate_similarity"

    summ = defaultdict(lambda: Counter())
    for r in rows_all:
        t = tier(r)
        same_rk = r["train_rk"] == r["eval_rk"]
        summ[(r["train_split"], r["eval_split"])][t + ("|same_rk" if same_rk else "")] += 1
    out["tier_counts"] = {f"{a}->{b}": dict(v) for (a, b), v in summ.items()}
    (Path(out_dir) / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------------------
# Layer 3c : Full-resolution 512x512 interior + Sobel + ORB-RANSAC verification
# --------------------------------------------------------------------------------------
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).ravel()
    bf = b.astype(np.float32).ravel()
    af -= af.mean()
    bf -= bf.mean()
    da = float(np.linalg.norm(af))
    db = float(np.linalg.norm(bf))
    if da < 1e-6 or db < 1e-6:
        return 0.0
    return float(np.dot(af, bf) / (da * db))


def _black_border_frac(img: np.ndarray) -> float:
    return float(max((img.max(axis=(1, 2)) < 12).mean(), (img.max(axis=(0, 2)) < 12).mean()))


def _verify_one_pair(r: dict) -> dict:
    import cv2

    cv2.setNumThreads(1)
    sp_tr, tc, T_tr = r["train_shard"], r["train_clip_idx"], r["T"]
    sp_ev, ec = r["eval_shard"], r["eval_clip_idx"]
    meta_tr = json.loads((Path(sp_tr) / "meta.json").read_text())
    meta_ev = json.loads((Path(sp_ev) / "meta.json").read_text())
    n_tr, n_ev = int(meta_tr["num_clips"]), int(meta_ev["num_clips"])
    mm_tr = np.memmap(Path(sp_tr) / "rgb.bin", dtype=np.uint8, mode="r", shape=(n_tr, T_tr, 512, 512, 3))
    mm_ev = np.memmap(Path(sp_ev) / "rgb.bin", dtype=np.uint8, mode="r", shape=(n_ev, 8, 512, 512, 3))

    tf, ef, fl = r["best_tf"], r["best_ef"], r["flip"]
    f_tr = np.array(mm_tr[tc, tf], copy=True)
    f_ev = np.array(mm_ev[ec, ef], copy=True)
    if fl:
        f_ev = f_ev[:, ::-1, :].copy()
    del mm_tr, mm_ev

    c0, c1 = 102, 410
    it_tr, it_ev = f_tr[c0:c1, c0:c1], f_ev[c0:c1, c0:c1]

    t64 = cv2.resize(f_tr, (64, 64), interpolation=cv2.INTER_AREA)
    e64 = cv2.resize(f_ev, (64, 64), interpolation=cv2.INTER_AREA)
    tg = cv2.cvtColor(t64, cv2.COLOR_RGB2GRAY).astype(np.float32)
    eg = cv2.cvtColor(e64, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sob = _pearson(
        np.hypot(cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3)),
        np.hypot(cv2.Sobel(eg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(eg, cv2.CV_32F, 0, 1, ksize=3)),
    )

    t64_in = cv2.resize(it_tr, (64, 64), interpolation=cv2.INTER_AREA)
    e64_in = cv2.resize(it_ev, (64, 64), interpolation=cv2.INTER_AREA)
    tg_in = cv2.cvtColor(t64_in, cv2.COLOR_RGB2GRAY).astype(np.float32)
    eg_in = cv2.cvtColor(e64_in, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sob_in = _pearson(
        np.hypot(cv2.Sobel(tg_in, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(tg_in, cv2.CV_32F, 0, 1, ksize=3)),
        np.hypot(cv2.Sobel(eg_in, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(eg_in, cv2.CV_32F, 0, 1, ksize=3)),
    )

    # ORB+RANSAC homography verification
    g1 = cv2.resize(cv2.cvtColor(f_tr, cv2.COLOR_RGB2GRAY), (384, 384), interpolation=cv2.INTER_AREA)
    g2 = cv2.resize(cv2.cvtColor(f_ev, cv2.COLOR_RGB2GRAY), (384, 384), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=500)
    kp1, d1 = orb.detectAndCompute(g1, None)
    kp2, d2 = orb.detectAndCompute(g2, None)
    orb_inliers = 0
    if d1 is not None and d2 is not None and len(d1) >= 12 and len(d2) >= 12:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        ms = bf.knnMatch(d1, d2, k=2)
        good = [m for pair in ms if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
        if len(good) >= 10:
            p1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            p2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
            if mask is not None:
                orb_inliers = int(mask.sum())

    out = dict(r)
    out.update(
        {
            "tr_blk": round(_black_border_frac(f_tr), 2),
            "ev_blk": round(_black_border_frac(f_ev), 2),
            "tr_in_std": round(float(it_tr.astype(np.float32).std()), 2),
            "ev_in_std": round(float(it_ev.astype(np.float32).std()), 2),
            "mae512": round(float(np.abs(f_tr.astype(np.float32) - f_ev.astype(np.float32)).mean()), 2),
            "mae512_in": round(float(np.abs(it_tr.astype(np.float32) - it_ev.astype(np.float32)).mean()), 2),
            "cos512": round(_pearson(f_tr, f_ev), 4),
            "cos512_in": round(_pearson(it_tr, it_ev), 4),
            "cos64": round(_pearson(t64, e64), 4),
            "cos64_in": round(_pearson(t64_in, e64_in), 4),
            "sobel64": round(sob, 4),
            "sobel64_in": round(sob_in, 4),
            "orb_inliers": orb_inliers,
        }
    )
    return out


def run_verify(out_dir: Path, workers: int, active_only: bool = True, max_pairs: int = 6000):
    rows = json.loads((Path(out_dir) / "pairs.json").read_text())
    # Deduplicate by unique (train_split, train_ds, train_rk, eval_split, eval_ds, eval_rk) FIRST
    by_rk = {}
    rk_mans = defaultdict(set)
    for r in rows:
        if active_only and r["train_split"] == "train":
            if not any(m in ACTIVE_TRAIN for m in r["train_manifests"]):
                continue
        k = (r["train_split"], r["train_ds"], r["train_rk"], r["eval_split"], r["eval_ds"], r["eval_rk"])
        rk_mans[k].update(r["train_manifests"])
        sc = (r["n_exact"], r["n_strict"], r["max_cos"], -r["min_dh"], r["max_gcos"])
        prev = by_rk.get(k)
        if prev is None or sc > prev[0]:
            by_rk[k] = (sc, r)

    cands = []
    for k, (_, r) in by_rk.items():
        if (
            r["n_exact"] > 0
            or r["n_strict"] >= 1
            or r["max_cos"] >= 0.945
            or r["max_gcos"] >= 0.96
            or r["min_dh"] <= 8
        ):
            rc = dict(r)
            rc["all_train_manifests"] = sorted(rk_mans[k])
            cands.append(rc)
    cands.sort(key=lambda r: (r["n_exact"], r["n_strict"], r["max_cos"], -r["min_dh"]), reverse=True)
    if len(cands) > max_pairs:
        cands = cands[:max_pairs]

    print(f"[verify] checking {len(cands)} unique recording pairs at 512x512...", flush=True)
    with mp.Pool(min(workers, max(1, len(cands)))) as pool:
        verified = list(pool.imap_unordered(_verify_one_pair, cands, chunksize=16))
    verified.sort(key=lambda r: (r["n_exact"], r["orb_inliers"], r["sobel64_in"], r["cos512_in"]), reverse=True)
    out_p = Path(out_dir) / ("verified_active.json" if active_only else "verified_all.json")
    out_p.write_text(json.dumps(verified, indent=1))
    strong = [
        v
        for v in verified
        if max(v["tr_blk"], v["ev_blk"]) < 0.40
        and min(v["tr_in_std"], v["ev_in_std"]) >= 8.0
        and (
            v["n_exact"] > 0
            or v["orb_inliers"] >= 18
            or (v["sobel64_in"] >= 0.55 and v["cos512_in"] >= 0.80)
        )
    ]
    print(f"[verify] total verified={len(verified)}, strong_non_letterbox_hits={len(strong)}")
    for v in strong[:50]:
        print(
            f"  [{v['train_split']}->{v['eval_split']}] {v['train_ds']}:{v['train_rk']} vs {v['eval_ds']}:{v['eval_rk']} "
            f"| ex={v['n_exact']} inl={v['orb_inliers']} c512in={v['cos512_in']:.4f} sobin={v['sobel64_in']:.3f} "
            f"mae={v['mae512']:.1f} dh={v['min_dh']} fl={v['flip']}"
        )
    return verified


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["meta", "sigs", "match", "report", "verify", "check", "all"])
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--scope", choices=["eval", "active", "all"], default="active")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--cos-thr", type=float, default=0.92)
    ap.add_argument("--gray-cos-thr", type=float, default=0.94)
    ap.add_argument("--verify-all", action="store_true")
    ap.add_argument("--manifests", nargs="*", default=None, help="Manifests for `check` subcommand (default: active)")
    ap.add_argument("--quarantine-json", default=str(DEFAULT_QUARANTINE))
    ap.add_argument(
        "--enforce-rec-tier-b",
        action="store_true",
        help="Fail if any recommended Tier-B keys (drone/droid/bdd100k) remain active (auto-enabled on tier_a_plus_rec_tier_b / *noleak*)",
    )
    ap.add_argument(
        "--enforce-tier-b",
        action="store_true",
        help="Fail if ANY Tier-B keys (including physicalai_manip kitchen) remain active",
    )
    a = ap.parse_args()

    if a.cmd == "check":
        mpaths = [Path(x) for x in a.manifests] if a.manifests else [MAN_DIR / m for m in ACTIVE_TRAIN]
        sys.exit(
            run_check(
                mpaths,
                Path(a.quarantine_json),
                enforce_tier_b=a.enforce_tier_b,
                enforce_rec_tier_b=a.enforce_rec_tier_b,
            )
        )

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("meta", "all"):
        r = run_meta(out_dir)
        print(json.dumps(r, indent=1, default=str)[:15000])
    if a.cmd in ("sigs", "all"):
        run_sigs(out_dir, "eval", a.workers)
        run_sigs(out_dir, a.scope, a.workers)
    if a.cmd in ("match", "all"):
        run_match(out_dir, a.scope, a.workers, a.cos_thr, a.gray_cos_thr)
    if a.cmd in ("report", "all"):
        run_report(out_dir, a.scope, a.cos_thr, a.gray_cos_thr)
    if a.cmd in ("verify", "all"):
        run_verify(out_dir, a.workers, active_only=not a.verify_all)


if __name__ == "__main__":
    main()
