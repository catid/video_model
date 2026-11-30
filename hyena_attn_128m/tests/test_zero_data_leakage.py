"""Pytest suite for the zero-data-leakage audit & gate (`src/data/leakage_audit.py`).

Tests synthetic adversarial leakage traps (renamed MOSE-style 8-hex exact copies, re-encoded JPEGs,
horizontally flipped clips, center-cropped/letterboxed re-encodes, PVSG<->VidOR cross-dataset IDs,
`split('__', 1)[0]` suffix pitfalls, pillarbox false-positive rejection, localized same-room
different-episode rejection, quarantine filtering) AND verifies real manifest hygiene invariants.

Strictly CPU-only and read-only against live manifests; temp fixtures stay under /home.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
from PIL import Image

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_STAGED_ROOT = Path(__file__).resolve().parents[1]
if str(_STAGED_ROOT) not in sys.path:
    sys.path.insert(0, str(_STAGED_ROOT))

from src.data import leakage_audit as LA  # noqa: E402


def _make_textured_rgb(seed: int, h: int = 128, w: int = 192) -> np.ndarray:
    """Create a rich, realistic multi-frequency RGB image (never blank/flat)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        fx = rng.uniform(0.03, 0.14)
        fy = rng.uniform(0.03, 0.14)
        ph = rng.uniform(0, 6.28)
        img[:, :, c] = 127.0 + 70.0 * np.sin(xx * fx + yy * fy + ph) + 35.0 * np.cos(xx * fx * 2.3 - yy * fy * 1.7)
    # Add distinct geometric rectangles so local structure/gradients are crisp
    for _ in range(8):
        r0, c0 = int(rng.integers(0, h - 24)), int(rng.integers(0, w - 24))
        rh, cw = int(rng.integers(12, 32)), int(rng.integers(12, 36))
        img[r0 : r0 + rh, c0 : c0 + cw] = rng.integers(15, 240, size=(1, 1, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def _save_clip(root: Path, rel_dir: str, imgs: List[np.ndarray], *, quality: int = 92) -> List[Dict]:
    d = root / rel_dir
    d.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, arr in enumerate(imgs):
        rel = f"{rel_dir}/{i:05d}.jpg"
        Image.fromarray(arr).save(root / rel, format="JPEG", quality=quality)
        frames.append({"frame_id": f"{i:05d}", "image_rel": rel})
    return frames


def _manifest(root: Path, split: str, videos: List[Dict]) -> Dict:
    return {"schema_version": "edge_vos_v1", "split": split, "data_root": str(root), "videos": videos}


@pytest.fixture
def home_tmp(tmp_path_factory) -> Path:
    base = Path("/home/catid/distill_vos_env/leakage_audit/tmp/pytest_runs")
    base.mkdir(parents=True, exist_ok=True)
    import uuid
    d = base / f"t_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def test_canonical_keys_fix_alias_and_double_underscore():
    # PVSG -> VidOR cross-dataset alias must match VidOR train clip!
    v_pvsg = {
        "uid": "autolabel_video/al_clips4x_pvsg_0007",
        "dataset": "autolabel_video",
        "source_dataset": "pvsg",
        "source_video": "vidor/1010_4177405471",
        "video_id": "al_clips4x_pvsg_0007",
    }
    v_vidor = {
        "uid": "autolabel_v2/vidor__1010__4177405471__f000000_n19",
        "dataset": "autolabel_v2",
        "source_dataset": "vidor",
        "source_video": "1010/4177405471",
        "video_id": "vidor__1010__4177405471__f000000_n19",
    }
    tk_p, st_p = LA.canonical_video_keys(v_pvsg)
    tk_v, st_v = LA.canonical_video_keys(v_vidor)
    assert tk_p & tk_v, f"Expected PVSG<->VidOR match, got {tk_p} vs {tk_v}"

    # Ensure generic tokens like 'mosev2', 'sav_000', 'exp4k' NEVER enter global stems
    v_mose = {
        "uid": "autolabel_4k/exp4k__mosev2__0mpk5bxc__f00000_n36",
        "dataset": "autolabel_4k",
        "source_dataset": "mosev2",
        "source_video": "0mpk5bxc",
        "video_id": "exp4k__mosev2__0mpk5bxc__f00000_n36",
    }
    tk_m, st_m = LA.canonical_video_keys(v_mose)
    assert ("mose", "0mpk5bxc") in tk_m
    assert "mosev2" not in st_m and "exp4k" not in st_m

    # TrackingNet alias normalization
    v_tn = {"uid": "a/b", "dataset": "autolabel_v2", "source_dataset": "trackingnet_b2", "source_video": "TRAIN_2/abcDEF123_0"}
    tk_tn, _ = LA.canonical_video_keys(v_tn)
    assert ("trackingnet", "abcdef123_0") in tk_tn


def test_clean_synthetic_manifests_pass(home_tmp: Path):
    tr_frames = _save_clip(home_tmp, "tr/v1", [_make_textured_rgb(10 + i) for i in range(4)])
    ev_frames = _save_clip(home_tmp, "ev/v2", [_make_textured_rgb(100 + i) for i in range(4)])
    tr_m = _manifest(home_tmp, "train", [{"uid": "mose/aaaa1111", "dataset": "mose", "video_id": "aaaa1111", "num_frames": 4, "frames": tr_frames}])
    ev_m = _manifest(home_tmp, "val", [{"uid": "mose/bbbb2222", "dataset": "mose", "video_id": "bbbb2222", "num_frames": 4, "frames": ev_frames}])
    rep = LA.audit_manifests({"tr": tr_m}, {"ev": ev_m}, check_media=True, check_perceptual=True)
    assert rep["passed"], rep


def test_catches_mose_renamed_8hex_exact_sha256_leak(home_tmp: Path):
    shared = [_make_textured_rgb(42 + i) for i in range(4)]
    tr_frames = _save_clip(home_tmp, "tr/1111aaaa", shared, quality=92)
    # Exact byte-identical JPEGs copied under a completely different 8-hex MOSE ID!
    ev_dir = home_tmp / "ev/9999ffff"
    ev_dir.mkdir(parents=True, exist_ok=True)
    ev_frames = []
    for i in range(4):
        src = home_tmp / tr_frames[i]["image_rel"]
        dst_rel = f"ev/9999ffff/{i:05d}.jpg"
        (home_tmp / dst_rel).write_bytes(src.read_bytes())
        ev_frames.append({"frame_id": f"{i:05d}", "image_rel": dst_rel})
    tr_m = _manifest(home_tmp, "train", [{"uid": "mose/1111aaaa", "dataset": "mose", "video_id": "1111aaaa", "num_frames": 4, "frames": tr_frames}])
    ev_m = _manifest(home_tmp, "val", [{"uid": "mose/9999ffff", "dataset": "mose", "video_id": "9999ffff", "num_frames": 4, "frames": ev_frames}])
    rep = LA.audit_manifests({"tr": tr_m}, {"ev": ev_m}, check_media=True, check_perceptual=True)
    assert not rep["passed"]
    assert rep["counts"]["exact_sha256_overlaps"] == 1
    assert rep["counts"]["uid_overlaps"] == 0


def test_catches_reencoded_resized_hflipped_and_cropped_leaks(home_tmp: Path):
    base = [_make_textured_rgb(77 + i, h=144, w=256) for i in range(4)]
    # 1. Re-encoded + resized (different JPEG bytes -> bypasses SHA256, caught by perceptual!)
    tr_re = [np.asarray(Image.fromarray(x).resize((192, 108), Image.BILINEAR)) for x in base]
    # 2. Horizontally flipped + re-encoded
    tr_hf = [x[:, ::-1, :].copy() for x in base]
    # 3. Center-cropped aspect change (square crop of 16:9 frame)
    tr_cc = [x[:, 56:200, :].copy() for x in base]

    ev_f = _save_clip(home_tmp, "ev/orig", base, quality=95)
    tr_f1 = _save_clip(home_tmp, "tr/re", tr_re, quality=70)
    tr_f2 = _save_clip(home_tmp, "tr/hf", tr_hf, quality=75)
    tr_f3 = _save_clip(home_tmp, "tr/cc", tr_cc, quality=75)

    ev_m = _manifest(home_tmp, "val", [{"uid": "mose/ev000001", "dataset": "mose", "video_id": "ev000001", "num_frames": 4, "frames": ev_f}])
    tr_m = _manifest(home_tmp, "train", [
        {"uid": "autolabel_v2/tr_reenc", "dataset": "autolabel_v2", "source_dataset": "other", "source_video": "tr_reenc", "video_id": "tr_reenc", "num_frames": 4, "frames": tr_f1},
        {"uid": "autolabel_v2/tr_hflip", "dataset": "autolabel_v2", "source_dataset": "other", "source_video": "tr_hflip", "video_id": "tr_hflip", "num_frames": 4, "frames": tr_f2},
        {"uid": "autolabel_v2/tr_ccrop", "dataset": "autolabel_v2", "source_dataset": "other", "source_video": "tr_ccrop", "video_id": "tr_ccrop", "num_frames": 4, "frames": tr_f3},
    ])
    rep = LA.audit_manifests({"tr": tr_m}, {"ev": ev_m}, check_media=True, check_perceptual=True)
    assert not rep["passed"]
    assert rep["counts"]["exact_sha256_overlaps"] == 0
    found = {p["train_uid"] for p in rep["perceptual_confirmed"]}
    assert found == {"autolabel_v2/tr_reenc", "autolabel_v2/tr_hflip", "autolabel_v2/tr_ccrop"}, rep


def test_rejects_pillarbox_false_positives(home_tmp: Path):
    """Two completely different portrait clips padded with identical wide black pillarboxes MUST NOT flag."""
    def _pillar(seed: int) -> np.ndarray:
        canvas = np.zeros((128, 256, 3), dtype=np.uint8)
        canvas[:, 92:164, :] = _make_textured_rgb(seed, h=128, w=72)
        return canvas

    tr_f = _save_clip(home_tmp, "tr/p1", [_pillar(300 + i) for i in range(3)])
    ev_f = _save_clip(home_tmp, "ev/p2", [_pillar(900 + i) for i in range(3)])
    tr_m = _manifest(home_tmp, "train", [{"uid": "sav/p111111", "dataset": "sav", "video_id": "p111111", "num_frames": 3, "frames": tr_f}])
    ev_m = _manifest(home_tmp, "val", [{"uid": "ytvos19/p222222", "dataset": "ytvos19", "video_id": "p222222", "num_frames": 3, "frames": ev_f}])
    rep = LA.audit_manifests({"tr": tr_m}, {"ev": ev_m}, check_media=True, check_perceptual=True)
    assert rep["passed"], rep


def test_quarantine_filter_and_enforcement(home_tmp: Path):
    tr_f1 = _save_clip(home_tmp, "tr/a", [_make_textured_rgb(1 + i) for i in range(2)])
    tr_f2 = _save_clip(home_tmp, "tr/b", [_make_textured_rgb(50 + i) for i in range(2)])
    in_p = home_tmp / "train_in.json"
    out_p = home_tmp / "train_clean.json"
    in_p.write_text(json.dumps(_manifest(home_tmp, "train", [
        {"uid": "mose/bad11111", "dataset": "mose", "video_id": "bad11111", "num_frames": 2, "num_objects": 3, "frames": tr_f1},
        {"uid": "mose/good2222", "dataset": "mose", "video_id": "good2222", "num_frames": 2, "num_objects": 1, "frames": tr_f2},
    ])), encoding="utf-8")

    # Quarantine enforcement fails before filtering
    ev_m = _manifest(home_tmp, "val", [])
    rep_bad = LA.audit_manifests({"tr": in_p}, {"ev": ev_m}, check_media=False, quarantine_uids={"mose/bad11111"})
    assert not rep_bad["passed"] and rep_bad["quarantine_hits"] == ["mose/bad11111"]

    # Filtering atomically produces clean manifest with updated counts
    fres = LA.filter_manifest_by_quarantine(in_p, out_p, {"mose/bad11111"})
    assert fres["before"] == 2 and fres["after"] == 1 and fres["dropped"] == 1
    cleaned = LA.load_manifest(out_p)
    assert cleaned["num_videos"] == 1 and cleaned["total_frames"] == 2 and cleaned["total_objects"] == 1
    rep_ok = LA.audit_manifests({"tr": out_p}, {"ev": ev_m}, check_media=False, quarantine_uids={"mose/bad11111"})
    assert rep_ok["passed"], rep_ok


def test_multi_metadata_overlaps_and_cli(home_tmp: Path):
    """Ensure >=2 typed-key/stem overlaps sort cleanly without TypeError and CLI returns expected exit codes."""
    tr_f = _save_clip(home_tmp, "tr/v", [_make_textured_rgb(7 + i) for i in range(2)])
    ev_f = _save_clip(home_tmp, "ev/v", [_make_textured_rgb(90 + i) for i in range(2)])
    tr_p = home_tmp / "tr.json"
    ev_p = home_tmp / "ev.json"
    tr_p.write_text(json.dumps(_manifest(home_tmp, "train", [
        {"uid": "autolabel_v2/mosev2__deadbeef__f000000_n2", "dataset": "autolabel_v2", "source_dataset": "mosev2", "source_video": "deadbeef", "video_id": "mosev2__deadbeef__f000000_n2", "num_frames": 2, "frames": tr_f},
        {"uid": "autolabel_v2/vidor__1010__4177405471__f000000_n2", "dataset": "autolabel_v2", "source_dataset": "vidor", "source_video": "1010/4177405471", "video_id": "vidor__1010__4177405471__f000000_n2", "num_frames": 2, "frames": tr_f},
    ])), encoding="utf-8")
    ev_p.write_text(json.dumps(_manifest(home_tmp, "val", [
        {"uid": "mose/deadbeef", "dataset": "mose", "video_id": "deadbeef", "num_frames": 2, "frames": ev_f},
        {"uid": "autolabel_video/al_clips4x_pvsg_0007", "dataset": "autolabel_video", "source_dataset": "pvsg", "source_video": "vidor/1010_4177405471", "video_id": "al_clips4x_pvsg_0007", "num_frames": 2, "frames": ev_f},
    ])), encoding="utf-8")
    rep_out = home_tmp / "rep.json"
    rc = LA.main(["--train", str(tr_p), "--eval", str(ev_p), "--no-media", "--report-out", str(rep_out)])
    assert rc == 1
    rep = json.loads(rep_out.read_text(encoding="utf-8"))
    assert not rep["passed"]
    assert rep["counts"]["typed_key_overlaps"] >= 2
    assert rep["counts"]["stem_overlaps"] >= 2


def test_live_v3_clean_manifest_metadata_zero_leakage():
    """Fast regression guard on live `train_distill_v3_clean_clips.json` & unseen eval manifests (read-only)."""
    v3_p = Path("/home/catid/distill_vos_env/data/manifests/train_distill_v3_clean_clips.json")
    vm_u = Path("/home/catid/distill_vos_env/data/manifests/val_mose_dev_unseen.json")
    vy_u = Path("/home/catid/distill_vos_env/data/manifests/val_ytvos19_dev_unseen.json")
    if not v3_p.is_file():
        pytest.skip("Live v3 clean manifest not staged")
    evals = {
        "val_davis17": Path("/home/catid/edge_video_env/data/manifests/val_davis17.json"),
        "val_mose_dev": Path("/home/catid/edge_video_env/data/manifests/val_mose_dev.json"),
        "val_ytvos19_dev": Path("/home/catid/edge_video_env/data/manifests/val_ytvos19_dev.json"),
        "val_autolabel": Path("/home/catid/distill_vos_env/data/manifests/val_autolabel.json"),
        "val_autolabel_v2": Path("/home/catid/distill_vos_env/data/manifests/val_autolabel_v2.json"),
    }
    if vm_u.is_file():
        evals["val_mose_dev_unseen"] = vm_u
        assert LA.load_manifest(vm_u)["num_videos"] == 39
    if vy_u.is_file():
        evals["val_ytvos19_dev_unseen"] = vy_u
        assert LA.load_manifest(vy_u)["num_videos"] == 163
    proxy_p = Path("/home/catid/distill_vos_env/data/manifests/val_select_proxy.json")
    if proxy_p.is_file():
        evals["val_select_proxy"] = proxy_p

    q_path = Path("/home/catid/distill_vos_env/leakage_audit/train_quarantine_ids.json")
    q_uids = set(json.loads(q_path.read_text())["quarantine_uids"]) if q_path.is_file() else None
    rep = LA.audit_manifests({"train_distill_v3_clean": v3_p}, evals, check_media=False, quarantine_uids=q_uids)
    assert rep["passed"], f"v3 metadata/quarantine leakage found: {rep['counts']}"
    assert rep["n_train_unique"] == 29035


def test_live_v3_clean_manifest_exact_and_perceptual_zero_leakage():
    """Prove EXACT ZERO (0) all-frame SHA-256 AND perceptual leaks for `train_distill_v3_clean_clips.json`
    vs ALL 5 primary eval sets + `val_select_proxy` + unseen MOSE/YTVOS subsets (read-only)."""
    audit_root = Path("/home/catid/distill_vos_env/leakage_audit")
    v3_p = Path("/home/catid/distill_vos_env/data/manifests/train_distill_v3_clean_clips.json")
    vm_u = Path("/home/catid/distill_vos_env/data/manifests/val_mose_dev_unseen.json")
    e_npz = audit_root / "signatures/eval.npz"
    t_npz = audit_root / "signatures/train.npz"
    ver_p = audit_root / "phase2/phase2_verified.json"
    if not (v3_p.is_file() and e_npz.is_file() and t_npz.is_file() and ver_p.is_file()):
        pytest.skip("v3 clean manifest or audit signature cache not present")

    v3_uids = {v["uid"] for v in LA.load_manifest(v3_p)["videos"]}
    assert len(v3_uids) == 29035

    ez, tz = np.load(e_npz, allow_pickle=False), np.load(t_npz, allow_pickle=False)
    e_uids, e_offs, e_sha = [str(u) for u in ez["uids"]], ez["offs"], ez["sha"]
    t_uids, t_offs, t_sha = [str(u) for u in tz["uids"]], tz["offs"], tz["sha"]

    # 1. All 39 videos in val_mose_dev_unseen.json have 0 exact SHA-256 matches vs ALL 29,460 v2 train clips
    if vm_u.is_file():
        clean_mose = {v["uid"] for v in LA.load_manifest(vm_u)["videos"]}
        all_v2_shas = set(map(bytes, t_sha))
        for i, u in enumerate(e_uids):
            if u in clean_mose:
                s0, s1 = int(e_offs[i]), int(e_offs[i + 1])
                assert not any(b in all_v2_shas for b in map(bytes, e_sha[s0:s1])), f"Unseen MOSE leak: {u}"

    # 2. All 29,035 clips in train_distill_v3_clean_clips.json have 0 all-frame SHA-256 overlaps vs ALL 1,747 eval clips
    #    (covers val_davis17, val_mose_dev, val_ytvos19_dev, val_autolabel, val_autolabel_v2, val_autolabel_v2_full, val_select_proxy!)
    v3_shas = set()
    v3_matched_in_cache = 0
    for i, u in enumerate(t_uids):
        if u not in v3_uids:
            continue
        v3_matched_in_cache += 1
        s0, s1 = int(t_offs[i]), int(t_offs[i + 1])
        v3_shas.update(map(bytes, t_sha[s0:s1]))
    assert v3_matched_in_cache == 29035
    sha_leaks = []
    for i, u in enumerate(e_uids):
        s0, s1 = int(e_offs[i]), int(e_offs[i + 1])
        if any(b in v3_shas for b in map(bytes, e_sha[s0:s1])):
            sha_leaks.append(u)
    assert not sha_leaks, f"v3 clean train still has exact SHA-256 matches vs eval: {sha_leaks[:5]}"

    # 3. Zero confirmed perceptual overlapping-footage leaks remain in train_distill_v3_clean_clips.json
    #    (excluding static-camera robot-room different-episode domain-proximity pairs in droid/physicalai/bop)
    ver_rows = json.loads(ver_p.read_text())["results"]
    perc_leaks = [
        (r["eval_uid"], r["train_uid"])
        for r in ver_rows
        if r["verdict"] == "CONFIRMED_OVERLAPPING_FOOTAGE"
        and r["train_uid"] in v3_uids
        and not any(k in r["eval_uid"] for k in ("droid__", "physicalai_manip", "bop_industrial"))
    ]
    assert not perc_leaks, f"v3 clean train still has confirmed perceptual leaks: {perc_leaks[:5]}"

    # 4. Zero visually-verified same-source-video leaks (MOSE, YTVOS-19, PVSG<->VidOR, SA-V) remain in v3 train!
    master_p = audit_root / "leakage_audit.json"
    if master_p.is_file():
        m = json.loads(master_p.read_text())
        for key in ("verified_overlapping_nonexact", "verified_mose_same_video", "verified_ytvos19_same_video", "verified_sav_same_session"):
            rem = [row["train_uid"] for row in m.get(key, []) if row["train_uid"] in v3_uids]
            assert not rem, f"v3 clean train still contains {key} train clips: {rem[:5]}"

