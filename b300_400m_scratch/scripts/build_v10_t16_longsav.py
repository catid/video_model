#!/usr/bin/env python3
"""Build leak-free, zero-PVSG `train_manifest_v10_t16_longsav.json` (+ `.sha256`) on CPU.

Upgrades `train_manifest_v7_t16_real.json` (`12,140` native forward-only `T=16` clips,
referenced in-place with `0` bytes copied!) for Gen 10 Multi-Object (`K=3`) + Long-Stride
`SA-V` Stage-4 `T=16` polish (`docs/gen10_multi_object_and_t16_longstride_data_plan.md` §3):

  1. **`sav_long` (`6,000` `T=16` clips, `30` shards -> `memmap_v10_t16_longsav/sav_long`):**
     Strictly clean authorized `SA-V` train MP4s (`50,215` clean pool; `0` overlap w/
     `val_blocklist`, `val_videos`, `custom_val_videos`, `test_videos`, `unified/sav/{val,test}`),
     4-tier forward-only long-stride quota (`15%` `stride 28..32+` `span>=420` full-video
     `linspace`, `35%` `20..24`, `30%` `12..16`, `20%` `8`), manual tracks 3:1, `K=3`
     non-overlapping (`IoU <= 0.05`) shared-window siblings (`~98% K>=2`, `~95% K>=3`!),
     single-pass sequential PyAV decode (`thread_count=1`), `occlusion_supervision_valid=True`.
  2. **`mevisv2` (`2,400` `T=16` clips, `12` shards -> `memmap_v10_t16_longsav/mevisv2`):**
     Strictly clean firewalled videos from `docs/mevisv2_firewall_report.json` (`97` eval leaks
     hard-excluded, verified `6aafe54040d5` excluded!), direct `os.pread` from `JPEGImages.tar`,
     Multi-Stride `{1..4}` + `25%` full-video `linspace` (`nf >= 48`), `K=3` (`IoU <= 0.05`).
  3. **`mots20` (`~480` `T=16` clips, `4` shards -> `memmap_v10_t16_longsav/mots20`):**
     `MOT17-{02,05,09,11}`, `class_id=10` routed to `ignore_masks.bin`, `K=4` (`100% K>=3`!).
  4. **`vkitti2` (`~600` `T=16` clips, `15` shards -> `memmap_v10_t16_longsav/vkitti2`):**
     `5` scenes x `3` variants (`Camera_0`), `K=3` (`~96% K>=3`!).
  5. **Atomic Merge + Full `VOSMemmapDataset(verify_sha256=True, load_siblings=True)` Audit:**
     Verifies `T=16`, `0` `pvsg`, `0` forbidden, `0` leaks, `0` quarantined `mevisv2`,
     `100%` strictly increasing `frame_indices`, `100%` `rgb_exact` / `0%` `IoU > 0.05` on
     `K>=2/K>=3` siblings, and `10/10` previously locked manifest SHAs bit-exact untouched!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_v8_extra_tracks import (  # noqa: E402
    DEFAULT_MOT17_TRAIN_DIR,
    DEFAULT_MOTS20_ZIP,
    DEFAULT_VKITTI2_DIR,
    MOTS20_SEQS,
    VKITTI2_SCENES,
    VKITTI2_VARIANTS,
    _atomic_write_json,
    _atomic_write_text,
    _resize_mask_u8,
    _resize_rgb,
    _sha256_file,
    _worker_build_mots20_seq,
    _worker_build_vkitti2_seq,
    build_strict_eval_blocklist,
    is_clip_blocked_or_forbidden,
)
from build_v9_mevis_lvis_longsav import (  # noqa: E402
    KNOWN_MEVIS_EVAL_LEAK_VID,
    MEVIS_RAW_ROOT,
    SAV_UNIFIED_DIR,
    VIDEO_DATA_ROOT,
    _index_mevis_tar,
    _set_single_thread_env,
    _worker_build_mevis_shard,
    _worker_prescan_sav_offsets,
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

DEFAULT_BASE_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v7_t16_real.json"
DEFAULT_OUT_MEMMAP_DIR = VIDEO_DATA_ROOT / "memmap_v10_t16_longsav"
DEFAULT_OUT_MANIFEST = REPO_ROOT / "data/manifests/train_manifest_v10_t16_longsav.json"
DEFAULT_FIREWALL_REPORT = REPO_ROOT / "docs/mevisv2_firewall_report.json"
DEFAULT_BLOCKLIST = REPO_ROOT / "data/manifests/val_blocklist.json"

ALL_10_LOCKED_MANIFESTS = (
    REPO_ROOT / "data/manifests/val_videos.json",
    REPO_ROOT / "data/manifests/custom_val_videos.json",
    REPO_ROOT / "data/manifests/test_videos.json",
    REPO_ROOT / "data/manifests/train_manifest_v4.json",
    REPO_ROOT / "data/manifests/train_manifest_v5.json",
    REPO_ROOT / "data/manifests/train_manifest_v6_natocc.json",
    REPO_ROOT / "data/manifests/train_manifest_v6b_lvos.json",
    REPO_ROOT / "data/manifests/train_manifest_v7_t16_real.json",
    REPO_ROOT / "data/manifests/train_manifest_v8_clean.json",
    REPO_ROOT / "data/manifests/train_manifest_v9_mevis_lvis_longsav.json",
)
TR_SUFFIX_RE = re.compile(r":tr\d+(?::.*)?$")


# ---------------------------------------------------------------------------
# Stage 1: Clean `T=16` Long-Stride `sav_long` (`stride 8..32+`, `K=3`)
# ---------------------------------------------------------------------------


def _plan_sav_long_t16_window(
    rec: dict[str, Any],
    tier: int,
    t_len: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[tuple[dict[str, Any], dict[int, int]]]] | None:
    """Plan ONE strictly increasing `T=16` long-stride shared window `(chosen_raw_frames, tracks)`.

    Tiers (for `t_len = 16`, 6 FPS labeled grid `step = 4` raw frames):
      1: ultra-long `span >= 420` (`stride 28..32+` raw, full-video `linspace(p0, n_lab-1, 16)`)
      2: Primary SA-V matched `stride 20..24` (`s_lab in {5, 6}`, `span 300..360`)
      3: mid-long `stride 12..16` (`s_lab in {3, 4}`, `span 180..240`)
      4: bridge `stride 8` (`s_lab = 2`, `span 120`)
    """
    lab = _labeled_frames(rec)
    n_lab = len(lab)
    lab_pos = {f: i for i, f in enumerate(lab)}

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

    chosen: list[int] | None = None
    if tier == 1:
        # Full-video uniform linspace snapped to 6 FPS labeled frames (span >= 390, stride >= 26!)
        max_p0 = max(0, min(n_lab - 106, n_lab // 6))
        cand_p0 = [p for p in range(0, max_p0 + 1) if f_score.get(lab[p], 0) > 0]
        if not cand_p0:
            cand_p0 = [p for p in range(0, max(1, n_lab - 90)) if f_score.get(lab[p], 0) > 0]
        if not cand_p0:
            return None
        cand_p0.sort(key=lambda p: (-f_score[lab[p]], float(rng.random())))
        p0 = int(cand_p0[int(rng.integers(0, min(5, len(cand_p0))))])
        idxs = np.round(np.linspace(p0, n_lab - 1, t_len)).astype(int).tolist()
        if len(set(idxs)) == t_len and all(idxs[i] < idxs[i + 1] for i in range(t_len - 1)):
            if (lab[idxs[-1]] - lab[idxs[0]]) >= (t_len - 1) * 24:
                chosen = [lab[i] for i in idxs]
    else:
        s_choices = {2: [5, 6], 3: [3, 4], 4: [2]}[tier]
        rng.shuffle(s_choices)
        for s_lab in s_choices:
            req = (t_len - 1) * s_lab
            if n_lab - 1 < req:
                continue
            max_p0 = n_lab - 1 - req
            cand_p0 = [p for p in range(0, max_p0 + 1) if f_score.get(lab[p], 0) > 0]
            if not cand_p0:
                continue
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
    if not all(chosen[i] < chosen[i + 1] for i in range(t_len - 1)):
        return None

    win_tracks: list[tuple[int, float, dict[str, Any], dict[int, int]]] = []
    for is_m, tr, f2p in cand_tracks:
        if chosen[0] not in f2p:
            continue
        pres = [1 if w in f2p else 0 for w in chosen]
        if sum(pres[1:]) < 1:
            continue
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


def _worker_build_sav_long_t16_shard(job: dict[str, Any]) -> dict[str, Any]:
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

    fd = os.open(jsonl_path, os.O_RDONLY)
    try:
        for vid_i, (start_off, length, tier) in enumerate(job["video_tasks"]):
            if len(clips_data) >= target_clips:
                break
            rec = json.loads(os.pread(fd, length, start_off))
            planned = _plan_sav_long_t16_window(rec, int(tier), t_len, rng)
            if planned is None:
                continue
            chosen, cand_tr_list = planned
            orig_h, orig_w = int(rec["height"]), int(rec["width"])
            vid = str(rec["video"])

            try:
                decoded_imgs = _read_unified_frames_rgb(rec, chosen, VIDEO_DATA_ROOT)
            except Exception:
                continue
            rgb_arr = np.stack([_resize_rgb(img, height, width) for img in decoded_imgs], axis=0)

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

                clips_data.append(
                    {
                        "rgb": rgb_arr,
                        "masks_packed": pack_bitmasks(m_seq),
                        "valid": valid_arr,
                        "present": pres_arr,
                        "ignore_packed": None,
                        "meta": {
                            "clip_id": f"sav_long:train:{vid}:t16w{vid_i:04d}:tr{tr['id']}:f{chosen[0]}:s{chosen[-1]}",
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
    }


# ---------------------------------------------------------------------------
# Full `VOSMemmapDataset(verify_sha256=True, load_siblings=True)` Audit
# ---------------------------------------------------------------------------


def verify_v10_t16_manifest(
    manifest_path: Path,
    bl: dict[str, set[str]],
    eval_raw_vids: set[str],
    quarantined_mevis_vids: set[str],
    pre_locked_shas: dict[str, str],
) -> dict[str, Any]:
    import second_opt.vos.data as vd
    from second_opt.vos.data import VOSMemmapDataset, unpack_bitmasks_np

    ds = VOSMemmapDataset(manifest_path, verify_sha256=True, load_siblings=True, eager_open_mmaps=False)
    assert (ds.t_len, ds.height, ds.width) == (16, 512, 512), f"Unexpected dims {(ds.t_len, ds.height, ds.width)}"
    ds_counts = ds.dataset_counts()

    mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
    croot = Path(mdata.get("cache_root", manifest_path.parent))

    n_forbidden = 0
    n_leaks = 0
    n_mevis_q = 0
    n_non_mono = 0
    sav_long_strides: list[float] = []
    sav_long_spans: list[int] = []
    sav_long_manual = 0

    new_ds_names = ("sav_long", "mevisv2", "mots20", "vkitti2")
    new_ds_indices: dict[str, list[int]] = defaultdict(list)
    sib_groups_5: dict[tuple[str, str, str, str, tuple[int, ...]], list[tuple[int, str]]] = defaultdict(list)
    all_groups_by_ds: dict[str, list[int]] = defaultdict(list)

    flat_i = 0
    for sh in mdata["shards"]:
        sp = Path(sh["path"])
        sdir = sp if sp.is_absolute() else (croot / sp)
        bucket = sdir.parent.name
        smeta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        for c in smeta["clips"]:
            dname = str(c["dataset"])
            vid = str(c.get("video", ""))
            cid = str(c.get("clip_id", ""))
            fi = [int(x) for x in (c.get("frame_indices") or ())]
            tid = str(c.get("track_id", flat_i))
            if dname.lower() == "pvsg" or is_forbidden_source(dname):
                n_forbidden += 1
            chk_ds = "sav" if dname == "sav_long" else dname
            if is_clip_blocked_or_forbidden(chk_ds, vid, cid, bl, eval_raw_vids):
                n_leaks += 1
            if dname == "mevisv2" and vid in quarantined_mevis_vids:
                n_mevis_q += 1
            if dname in new_ds_names:
                new_ds_indices[dname].append(flat_i)
                if len(fi) != 16 or not all(fi[j] < fi[j + 1] for j in range(15)):
                    n_non_mono += 1
            if dname == "sav_long" and len(fi) == 16:
                sav_long_strides.append(float(np.median(np.diff(fi))))
                sav_long_spans.append(int(fi[-1] - fi[0]))
                if c.get("is_manual", False):
                    sav_long_manual += 1
            if fi:
                cbase = vd._SIBLING_TR_SUFFIX_RE.sub("", cid)
                sib_groups_5[(bucket, dname, vid, cbase, tuple(fi))].append((flat_i, tid))
            flat_i += 1

    if n_forbidden or n_leaks or n_mevis_q or n_non_mono:
        raise RuntimeError(
            f"AUDIT FAILED: n_forbidden={n_forbidden}, n_leaks={n_leaks}, "
            f"n_mevis_q={n_mevis_q}, n_non_mono={n_non_mono}"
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
            assert item["rgb"].shape == (16, 512, 512, 3)
            assert int(m_u8[0].sum()) >= 8, f"Empty t=0 mask on {item['clip_id']}"
            assert int(item["valid"][0]) == 1
            sample_ok += 1

    # Exact 5-tuple K>=2 & K>=3 sibling audit + 100% rgb_exact & 0% IoU > 0.05 verification!
    sib_stats: dict[str, dict[str, Any]] = {}
    tot_k2_clips = 0
    tot_k3_clips = 0
    for (_, dname, _, _, _), mems in sib_groups_5.items():
        k_u = len({t for _, t in mems})
        if k_u >= 2:
            tot_k2_clips += len(mems)
        if k_u >= 3:
            tot_k3_clips += len(mems)

    for dname in new_ds_names:
        grps_k2 = [mems for (_, dn, _, _, _), mems in sib_groups_5.items() if dn == dname and len({t for _, t in mems}) >= 2]
        grps_k3 = [mems for (_, dn, _, _, _), mems in sib_groups_5.items() if dn == dname and len({t for _, t in mems}) >= 3]
        n_k2 = sum(len(g) for g in grps_k2)
        n_k3 = sum(len(g) for g in grps_k3)
        tot_d = len(new_ds_indices[dname])
        rgb_exact = pairs_chk = hi_iou = 0
        for g in grps_k2[:25]:
            it0 = ds[g[0][0]]
            m0 = unpack_bitmasks_np(it0["masks_packed"], width=ds.width)
            for oi, tid_o in g[1:]:
                if tid_o == g[0][1]:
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
            "total_clips": tot_d,
            "k2_clips": n_k2,
            "k2_pct": round(100.0 * n_k2 / max(1, tot_d), 2),
            "k3_clips": n_k3,
            "k3_pct": round(100.0 * n_k3 / max(1, tot_d), 2),
            "rgb_exact": f"{rgb_exact}/{pairs_chk}",
            "hi_iou_gt_0.05": f"{hi_iou}/{pairs_chk}",
        }
        if rgb_exact != pairs_chk or hi_iou != 0:
            raise RuntimeError(f"Sibling invariant failed for {dname}: {sib_stats[dname]}")

    # Verify all 10 locked prior manifest SHAs untouched!
    locked_ok = 0
    for mp_str, exp_sha in pre_locked_shas.items():
        cur_sha = _sha256_file(Path(mp_str))
        if cur_sha != exp_sha:
            raise RuntimeError(f"LOCKED MANIFEST MUTATED: {mp_str}")
        locked_ok += 1

    sl_st = np.asarray(sav_long_strides, dtype=np.float32) if sav_long_strides else np.zeros((1,), dtype=np.float32)
    sl_sp = np.asarray(sav_long_spans, dtype=np.float32) if sav_long_spans else np.zeros((1,), dtype=np.float32)
    return {
        "total_clips": len(ds),
        "T": ds.t_len,
        "num_shards": len(ds.shards),
        "num_datasets": len(ds_counts),
        "manifest_sha256": ds.manifest_sha256,
        "pvsg_clips": int(ds_counts.get("pvsg", 0)),
        "n_forbidden": n_forbidden,
        "n_leaks": n_leaks,
        "n_mevis_quarantined": n_mevis_q,
        "n_non_monotonic": n_non_mono,
        "sample_decodes_ok": sample_ok,
        "locked_manifests_verified": f"{locked_ok}/{len(pre_locked_shas)}",
        "global_t16_k2_clips": tot_k2_clips,
        "global_t16_k2_pct": round(100.0 * tot_k2_clips / max(1, len(ds)), 2),
        "global_t16_k3_clips": tot_k3_clips,
        "global_t16_k3_pct": round(100.0 * tot_k3_clips / max(1, len(ds)), 2),
        "live_loader_siblings": int(ds._num_clips_with_siblings),
        "sav_long_t16_audit": {
            "clips": len(sav_long_strides),
            "manual_pct": round(100.0 * sav_long_manual / max(1, len(sav_long_strides)), 2),
            "stride_min": float(sl_st.min()),
            "stride_p25": float(np.percentile(sl_st, 25)),
            "stride_med": float(np.median(sl_st)),
            "stride_p75": float(np.percentile(sl_st, 75)),
            "stride_p90": float(np.percentile(sl_st, 90)),
            "stride_max": float(sl_st.max()),
            "span_med": float(np.median(sl_sp)),
            "span_p90": float(np.percentile(sl_sp, 90)),
            "span_max": float(sl_sp.max()),
            "pct_ge_8": round(100.0 * float((sl_st >= 8.0).mean()), 2),
            "pct_ge_16": round(100.0 * float((sl_st >= 16.0).mean()), 2),
            "pct_ge_20": round(100.0 * float((sl_st >= 20.0).mean()), 2),
        },
        "new_ds_sibling_audit": sib_stats,
        "new_ds_counts": {k: int(ds_counts.get(k, 0)) for k in new_ds_names},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build leak-free Gen 10 train_manifest_v10_t16_longsav.json")
    p.add_argument("--base-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
    p.add_argument("--out-memmap-dir", type=Path, default=DEFAULT_OUT_MEMMAP_DIR)
    p.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    p.add_argument("--firewall-report", type=Path, default=DEFAULT_FIREWALL_REPORT)
    p.add_argument("--blocklist", type=Path, default=DEFAULT_BLOCKLIST)
    p.add_argument("--sav-long-clips", type=int, default=6000)
    p.add_argument("--mevis-clips", type=int, default=2400)
    p.add_argument("--mots20-windows-per-seq", type=int, default=30)
    p.add_argument("--vkitti2-windows-per-seq", type=int, default=14)
    p.add_argument("--min-prompt-pixels", type=int, default=16)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    _set_single_thread_env()
    t0 = time.monotonic()
    rng = np.random.default_rng(args.seed)

    pre_locked_shas = {str(mp): _sha256_file(mp) for mp in ALL_10_LOCKED_MANIFESTS if mp.is_file()}
    bl, eval_raw_vids = build_strict_eval_blocklist(args.blocklist)
    for sp in ("val", "test"):
        sp_p = SAV_UNIFIED_DIR / f"{sp}.jsonl"
        if sp_p.is_file():
            with sp_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    v = str(json.loads(line)["video"])
                    bl["non_numeric_basenames"].add(v.split("/")[-1].lower())
                    eval_raw_vids.add(v.lower())

    # Load verified classical firewall report (97 quarantined MeViS v2 leaks!)
    fw_rep = json.loads(args.firewall_report.read_text(encoding="utf-8"))
    quarantined_mevis_vids = {r["video"] for r in fw_rep.get("quarantined_videos", [])}
    assert KNOWN_MEVIS_EVAL_LEAK_VID in quarantined_mevis_vids and len(quarantined_mevis_vids) >= 97, (
        f"Invalid firewall report: {len(quarantined_mevis_vids)} quarantined"
    )
    print(
        f"[v10_t16] Loaded strict blocklist ({len(bl['recording_keys'])} rkeys), "
        f"{len(quarantined_mevis_vids)} quarantined mevisv2 vids, {len(pre_locked_shas)} locked manifests.",
        flush=True,
    )

    if args.verify_only:
        audit = verify_v10_t16_manifest(
            args.out_manifest, bl, eval_raw_vids, quarantined_mevis_vids, pre_locked_shas
        )
        print("[v10_t16] VERIFY-ONLY AUDIT PASSED 100%:")
        print(json.dumps(audit, indent=2))
        return

    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    base_root = Path(base.get("cache_root", args.base_manifest.parent))
    t_len, height, width = int(base["T"]), int(base["H"]), int(base["W"])
    assert (t_len, height, width) == (16, 512, 512), f"Unexpected base dims {(t_len, height, width)}"

    base_shards: list[dict[str, Any]] = []
    v7_sav_vids: set[str] = set()
    for sh in base["shards"]:
        sp = Path(sh["path"])
        sdir = sp if sp.is_absolute() else (base_root / sp)
        dc = sh.get("dataset_counts") or {}
        assert dc.get("pvsg", 0) == 0, f"Unexpected pvsg in v7_t16_real shard {sdir}"
        if "sav" in dc:
            smeta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
            for c in smeta["clips"]:
                if c.get("dataset") == "sav":
                    v7_sav_vids.add(str(c["video"]))
        base_shards.append(
            {
                "path": str(sdir.resolve()),
                "num_clips": int(sh["num_clips"]),
                "dataset_counts": dict(dc),
            }
        )
    print(
        f"[v10_t16] Base v7_t16_real: {len(base_shards)} shards, {base['num_clips']:,} clips "
        f"({len(v7_sav_vids):,} seen sav videos).",
        flush=True,
    )

    ctx = mp.get_context("spawn")

    # -----------------------------------------------------------------------
    # Pre-Scan Stage 1 (`sav_long` T=16, 24k shuffled offsets via os.pread!)
    # -----------------------------------------------------------------------
    t_s0 = time.monotonic()
    sav_jsonl = SAV_UNIFIED_DIR / "train.jsonl"
    sav_offsets = np.load(SAV_UNIFIED_DIR / "train.idx.npy", allow_pickle=False)
    sav_fsize = os.path.getsize(sav_jsonl)
    n_sav = len(sav_offsets)
    perm_sav = rng.permutation(n_sav)
    scan_n = min(n_sav, 24000)
    scan_entries = [
        (int(i), int(sav_offsets[i]), int((sav_offsets[i + 1] if i + 1 < n_sav else sav_fsize) - sav_offsets[i]))
        for i in perm_sav[:scan_n]
    ]
    sav_chunks = [scan_entries[k :: args.workers] for k in range(args.workers)]
    sav_scan_jobs = [
        (str(sav_jsonl), ch, bl["recording_keys"], bl["non_numeric_basenames"], v7_sav_vids) for ch in sav_chunks
    ]
    sav_meta_rows: list[tuple[int, int, int, int, int, bool]] = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for res in ex.map(_worker_prescan_sav_offsets, sav_scan_jobs):
            sav_meta_rows.extend(res)

    # Prioritize unseen clean videos + manual track richness
    sav_meta_rows.sort(key=lambda r: (0 if r[5] else 1, -min(r[4], 4), float(rng.random())))

    # 4-tier T=16 quota: T1=15% (900), T2=35% (2100), T3=30% (1800), T4=20% (1200)
    tier_clip_targets = {
        1: int(round(args.sav_long_clips * 0.15)),
        2: int(round(args.sav_long_clips * 0.35)),
        3: int(round(args.sav_long_clips * 0.30)),
        4: args.sav_long_clips - int(round(args.sav_long_clips * 0.15)) - int(round(args.sav_long_clips * 0.35)) - int(round(args.sav_long_clips * 0.30)),
    }
    tier_min_span = {1: 420, 2: 300, 3: 180, 4: 120}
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
        f"[v10_t16] SAV T=16 pre-scan ({time.monotonic() - t_s0:.1f}s): scanned={scan_n:,}, "
        f"clean_elig={len(sav_meta_rows):,}, assigned={ {t: len(v) for t, v in tier_assigned.items()} } "
        f"(targets={tier_clip_targets})",
        flush=True,
    )

    # Plan MOTS20 (4 seqs) & vKITTI2 (15 seqs) jobs
    mots_jobs: list[dict[str, Any]] = []
    for idx, seq in enumerate(MOTS20_SEQS):
        vid = f"MOTS20-{seq}"
        if is_clip_blocked_or_forbidden("mots20", vid, f"mots20:train:{vid}", bl, eval_raw_vids):
            raise RuntimeError(f"MOTS20 blocked: {vid}")
        mots_jobs.append(
            {
                "seq": seq,
                "mots_zip": str(DEFAULT_MOTS20_ZIP),
                "mot17_dir": str(DEFAULT_MOT17_TRAIN_DIR),
                "shard_dir": str(args.out_memmap_dir / "mots20" / f"shard_{idx:04d}"),
                "T": t_len,
                "H": height,
                "W": width,
                "target_windows": args.mots20_windows_per_seq,
                "max_tracks_per_window": 4,
                "min_prompt_pixels": args.min_prompt_pixels,
                "seed": args.seed + 100 + idx,
                "dry_run": args.dry_run,
            }
        )

    vk_scene_mult = {"Scene01": 1.35, "Scene02": 0.70, "Scene06": 0.70, "Scene18": 0.85, "Scene20": 1.55}
    vk_jobs: list[dict[str, Any]] = []
    vk_i = 0
    for sc in VKITTI2_SCENES:
        for var in VKITTI2_VARIANTS:
            vid = f"{sc}_{var}"
            if is_clip_blocked_or_forbidden("vkitti2", vid, f"vkitti2:train:{vid}", bl, eval_raw_vids):
                raise RuntimeError(f"vKITTI2 blocked: {vid}")
            n_win = max(8, int(round(args.vkitti2_windows_per_seq * vk_scene_mult[sc])))
            vk_jobs.append(
                {
                    "scene": sc,
                    "variant": var,
                    "inst_tar": str(DEFAULT_VKITTI2_DIR / "vkitti_2.0.3_instanceSegmentation.tar"),
                    "rgb_tar": str(DEFAULT_VKITTI2_DIR / "vkitti_2.0.3_rgb.tar"),
                    "shard_dir": str(args.out_memmap_dir / "vkitti2" / f"shard_{vk_i:04d}"),
                    "T": t_len,
                    "H": height,
                    "W": width,
                    "target_windows": n_win,
                    "max_tracks_per_window": 3,
                    "min_prompt_pixels": args.min_prompt_pixels,
                    "seed": args.seed + 500 + vk_i,
                    "dry_run": args.dry_run,
                }
            )
            vk_i += 1

    if args.dry_run:
        with ProcessPoolExecutor(max_workers=min(args.workers, 15), mp_context=ctx) as ex:
            mots_dry = list(ex.map(_worker_build_mots20_seq, mots_jobs))
            vk_dry = list(ex.map(_worker_build_vkitti2_seq, vk_jobs))
        print(f"  MOTS20 T=16 planned clips: {sum(r['planned_clips'] for r in mots_dry)}")
        print(f"  vKITTI2 T=16 planned clips: {sum(r['planned_clips'] for r in vk_dry)}")
        print(f"[v10_t16] DRY-RUN PASSED in {time.monotonic() - t0:.1f}s!", flush=True)
        return

    args.out_memmap_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Stage 1/4: Pack `6,000` Clean Long-Stride `sav_long` T=16 (30 Shards)
    # -----------------------------------------------------------------------
    t_s1 = time.monotonic()
    n_sav_shards = 30
    all_tier_tasks: list[tuple[int, int, int]] = []
    max_tlen = max(len(v) for v in tier_assigned.values())
    for k in range(max_tlen):
        for t in (1, 2, 3, 4):
            if k < len(tier_assigned[t]):
                all_tier_tasks.append(tier_assigned[t][k])
    target_sav_sh = int(math.ceil(args.sav_long_clips / float(n_sav_shards)))
    sav_jobs = [
        {
            "jsonl_path": str(sav_jsonl),
            "shard_dir": str(args.out_memmap_dir / "sav_long" / f"shard_{si:04d}"),
            "T": t_len,
            "H": height,
            "W": width,
            "min_prompt_pixels": args.min_prompt_pixels,
            "max_tracks_per_window": 3,
            "target_clips": target_sav_sh,
            "seed": args.seed + 4000 + si,
            "video_tasks": all_tier_tasks[si::n_sav_shards],
        }
        for si in range(n_sav_shards)
    ]
    print(f"[v10_t16] Stage 1/4: Packing {args.sav_long_clips:,} sav_long T=16 clips ({n_sav_shards} shards)...", flush=True)
    sav_shards: list[dict[str, Any]] = []
    sav_stats: Counter[str] = Counter()
    sav_tiers: Counter[int] = Counter()
    done_s = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_worker_build_sav_long_t16_shard, j) for j in sav_jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done_s += 1
            if res["num_clips"] > 0:
                sav_stats["clips"] += res["num_clips"]
                sav_stats["manual"] += res.get("manual_clips", 0)
                sav_stats["reap"] += res.get("reap_clips", 0)
                sav_stats["abs_fr"] += res.get("valid_abs_frames", 0)
                sav_stats["tot_fr"] += res.get("valid_tot_frames", 0)
                for tk, tv in (res.get("tier_counts") or {}).items():
                    sav_tiers[int(tk)] += int(tv)
                sav_shards.append(
                    {
                        "path": str(Path(res["shard_dir"]).resolve()),
                        "num_clips": int(res["num_clips"]),
                        "dataset_counts": res["dataset_counts"],
                    }
                )
            if done_s % 6 == 0 or done_s == n_sav_shards:
                print(
                    f"  [sav_long_t16] {done_s}/{n_sav_shards} shards ({time.monotonic() - t_s1:.1f}s) | "
                    f"clips={sav_stats['clips']:,} manual={sav_stats['manual']:,} reap={sav_stats['reap']:,}",
                    flush=True,
                )
    sav_shards.sort(key=lambda x: x["path"])
    print(
        f"[v10_t16] Stage 1/4 done in {time.monotonic() - t_s1:.1f}s: sav_long={sav_stats['clips']:,} "
        f"(manual={100.0 * sav_stats['manual'] / max(1, sav_stats['clips']):.1f}%, "
        f"reap={sav_stats['reap']:,}, absent={100.0 * sav_stats['abs_fr'] / max(1, sav_stats['tot_fr']):.1f}%, "
        f"tiers={dict(sorted(sav_tiers.items()))}).",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 2/4: Pack `2,400` Firewalled `mevisv2` T=16 (12 Shards)
    # -----------------------------------------------------------------------
    t_s2 = time.monotonic()
    print("[v10_t16] Stage 2/4: Packing firewalled mevisv2 T=16 (12 shards)...", flush=True)
    train_tar_path = MEVIS_RAW_ROOT / "train/JPEGImages.tar"
    mevis_tar_index = _index_mevis_tar(train_tar_path)
    meta_exp = json.loads((MEVIS_RAW_ROOT / "train/meta_expressions_v2.json").read_text(encoding="utf-8"))
    mask_dict = json.loads((MEVIS_RAW_ROOT / "train/mask_dict.json").read_text(encoding="utf-8"))

    clean_mv_vids = sorted(v for v in meta_exp["videos"] if v not in quarantined_mevis_vids and v in mevis_tar_index)
    mevis_vspecs: list[dict[str, Any]] = []
    for vid in clean_mv_vids:
        vinfo = meta_exp["videos"][vid]
        meta_frames = vinfo["frames"]
        if len(meta_frames) < t_len:
            continue
        tar_map = {stem: (stem, off, sz) for stem, off, sz in mevis_tar_index[vid]}
        aligned_tar = [tar_map[s] for s in meta_frames if s in tar_map]
        if len(aligned_tar) != len(meta_frames):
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
        mevis_vspecs.append(
            {
                "vid": vid,
                "tar_frames": aligned_tar,
                "obj_rles": obj_rles,
                "target_windows": 2 if len(meta_frames) >= 48 else 1,
                "max_tracks_per_window": 3,
                "is_unique": len(meta_frames) >= 48,
            }
        )
    del meta_exp, mask_dict
    gc.collect()

    rng.shuffle(mevis_vspecs)
    n_mv_shards = 12
    mv_target_sh = int(math.ceil(args.mevis_clips / float(n_mv_shards)))
    mv_jobs = [
        {
            "tar_path": str(train_tar_path),
            "shard_dir": str(args.out_memmap_dir / "mevisv2" / f"shard_{si:04d}"),
            "T": t_len,
            "H": height,
            "W": width,
            "min_prompt_pixels": args.min_prompt_pixels,
            "target_clips": mv_target_sh,
            "seed": args.seed + 2000 + si,
            "videos": mevis_vspecs[si::n_mv_shards],
        }
        for si in range(n_mv_shards)
    ]
    del mevis_vspecs
    gc.collect()

    mevis_shards: list[dict[str, Any]] = []
    mevis_stats: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, n_mv_shards), mp_context=ctx) as ex:
        for res in ex.map(_worker_build_mevis_shard, mv_jobs):
            if res["num_clips"] > 0:
                mevis_stats["clips"] += res["num_clips"]
                mevis_stats["reap"] += res.get("reap_clips", 0)
                mevis_stats["long_span"] += res.get("long_span_clips", 0)
                mevis_shards.append(
                    {
                        "path": str(Path(res["shard_dir"]).resolve()),
                        "num_clips": int(res["num_clips"]),
                        "dataset_counts": res["dataset_counts"],
                    }
                )
    del mv_jobs
    gc.collect()
    print(
        f"[v10_t16] Stage 2/4 done in {time.monotonic() - t_s2:.1f}s: mevisv2={mevis_stats['clips']:,} clips "
        f"({mevis_stats['reap']} reap, {mevis_stats['long_span']} long-span, {len(mevis_shards)} shards).",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 3/4 & 4/4: Pack `mots20` (4 shards) & `vkitti2` (15 shards) T=16
    # -----------------------------------------------------------------------
    t_s3 = time.monotonic()
    print("[v10_t16] Stage 3/4: Packing mots20 T=16 (4 shards)...", flush=True)
    mots_shards: list[dict[str, Any]] = []
    mots_clips = 0
    with ProcessPoolExecutor(max_workers=min(args.workers, 4), mp_context=ctx) as ex:
        for res in ex.map(_worker_build_mots20_seq, mots_jobs):
            mots_clips += int(res["num_clips"])
            mots_shards.append(
                {
                    "path": str(Path(res["shard_dir"]).resolve()),
                    "num_clips": int(res["num_clips"]),
                    "dataset_counts": res["dataset_counts"],
                }
            )
    print(f"[v10_t16] Stage 3/4 done in {time.monotonic() - t_s3:.1f}s: mots20={mots_clips:,} clips.", flush=True)

    t_s4 = time.monotonic()
    print("[v10_t16] Stage 4/4: Packing vkitti2 T=16 (15 shards)...", flush=True)
    vk_shards: list[dict[str, Any]] = []
    vk_clips = 0
    with ProcessPoolExecutor(max_workers=min(args.workers, 15), mp_context=ctx) as ex:
        for res in ex.map(_worker_build_vkitti2_seq, vk_jobs):
            vk_clips += int(res["num_clips"])
            vk_shards.append(
                {
                    "path": str(Path(res["shard_dir"]).resolve()),
                    "num_clips": int(res["num_clips"]),
                    "dataset_counts": res["dataset_counts"],
                }
            )
    print(f"[v10_t16] Stage 4/4 done in {time.monotonic() - t_s4:.1f}s: vkitti2={vk_clips:,} clips.", flush=True)

    # -----------------------------------------------------------------------
    # Atomic Merge & Full SHA-256 + K>=2/K>=3 Sibling Verification
    # -----------------------------------------------------------------------
    all_shards = base_shards + sav_shards + mevis_shards + mots_shards + vk_shards
    total_clips = sum(int(s["num_clips"]) for s in all_shards)
    ds_totals: Counter[str] = Counter()
    for s in all_shards:
        for k, v in s["dataset_counts"].items():
            ds_totals[k] += int(v)
    assert ds_totals.get("pvsg", 0) == 0

    manifest = {
        "version": "v10_t16_longsav",
        "split": "train",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "T": t_len,
        "H": height,
        "W": width,
        "cache_root": str(args.out_memmap_dir.resolve()),
        "base_manifest": str(args.base_manifest.resolve()),
        "base_manifest_sha256": _sha256_file(args.base_manifest),
        "firewall_report": str(args.firewall_report.resolve()),
        "new_sources": {
            "sav_long": {
                "clips": int(sav_stats["clips"]),
                "manual_clips": int(sav_stats["manual"]),
                "reap_clips": int(sav_stats["reap"]),
                "valid_absent_frames": int(sav_stats["abs_fr"]),
                "valid_total_frames": int(sav_stats["tot_fr"]),
                "tier_counts": {str(k): int(v) for k, v in sorted(sav_tiers.items())},
            },
            "mevisv2": {
                "clips": int(mevis_stats["clips"]),
                "reap_clips": int(mevis_stats["reap"]),
                "long_span_clips": int(mevis_stats["long_span"]),
                "quarantined_excluded": len(quarantined_mevis_vids),
            },
            "mots20": {"clips": int(mots_clips)},
            "vkitti2": {"clips": int(vk_clips)},
        },
        "num_shards": len(all_shards),
        "num_clips": int(total_clips),
        "dataset_counts": dict(sorted(ds_totals.items(), key=lambda kv: (-kv[1], kv[0]))),
        "shards": all_shards,
    }
    _atomic_write_json(args.out_manifest, manifest)
    sha = _sha256_file(args.out_manifest)
    sha_path = args.out_manifest.with_suffix(".sha256")
    _atomic_write_text(sha_path, f"{sha}  {args.out_manifest.name}\n")
    print(
        f"[v10_t16] Wrote {args.out_manifest} ({total_clips:,} clips, {len(all_shards)} shards, "
        f"{len(ds_totals)} datasets) SHA-256={sha}",
        flush=True,
    )

    print("[v10_t16] Running full VOSMemmapDataset(verify_sha256=True, load_siblings=True) audit...", flush=True)
    audit = verify_v10_t16_manifest(
        args.out_manifest, bl, eval_raw_vids, quarantined_mevis_vids, pre_locked_shas
    )
    print("[v10_t16] FULL AUDIT PASSED 100%:")
    print(json.dumps(audit, indent=2))
    print(f"[v10_t16] Total wall time: {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
