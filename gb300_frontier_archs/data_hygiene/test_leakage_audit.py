"""CPU unit + adversarial tests for audit_train_val_leakage.py (no dataset access needed).

Positive controls prove the perceptual detector would have caught a renamed / re-encoded / flipped /
re-scaled copy of a val frame, and negative controls prove it does not fire on layout-only look-alikes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_train_val_leakage as A  # noqa: E402

cv2 = pytest.importorskip("cv2")


def _scene(seed: int, h=512, w=512):
    """Natural-photo-like: strong low-frequency content + a few large shapes (photos are blur-dominated)."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (h // 32, w // 32, 3), dtype=np.uint8), (0, 0), 0.7)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(12):  # structure: random rectangles / circles
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        col = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 60)), y + int(rng.integers(10, 60))), col, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(5, 30)), col, -1)
    return img


def _desc(img):
    _, _, _, t = A.frame_fingerprint(img)
    return A.descriptor(t), A.descriptor(t, flip=True), A.frame_fingerprint(img)


def test_norm_stem_and_sav_id():
    assert A.norm_stem("sav_009/sav_009421") == "sav_009421"
    assert A.norm_stem("DJI_0035-seg4_1") == "dji_0035"
    assert A.norm_stem("video-10803_source_0") == "video-10803"
    assert A.norm_stem("W0qYeAq0NIg_28_116to276") == "w0qyeaq0nig"
    assert A.norm_stem("thewilds_drones/x/VID_002_trimmed.mp4") == "vid_002"
    assert A.sav_id("sav_009/sav_009421") == "sav_009421"
    assert A.sav_id("sav_0094212") is None  # 7 digits is not an sav id
    assert A.sav_id("vidor/1011/2415127881") is None


def test_parse_cache_clip_id_handles_colons_in_ids():
    assert A.parse_cache_clip_id("train_v2:vidor__1011__2415127881__f000152_n19:tr1:f0") == (
        "train_v2", "vidor__1011__2415127881__f000152_n19")
    assert A.parse_cache_clip_id("davis2017:val:bike-packing:tr1:f0") == ("davis2017", "val:bike-packing")
    assert A.parse_cache_clip_id("train_v2:trackingnet__TRAIN_0__x__f0_n25:tr3:f0")[1].startswith("trackingnet__")


def test_alias_keys_cross_dataset_stem_requires_distinctive_stem():
    k = A.alias_keys("smartspaces", "MTMC_Tracking_2026_Warehouse_017/Camera_0000")
    assert k["xstem"] == "camera_0000"  # generic stems are reported but flagged as 'xstem' for manual review
    k2 = A.alias_keys("davis2017", "cat")
    assert "xstem" not in k2  # <8 chars: never used for cross-dataset matching


def test_hamming64_and_dhash_properties():
    a = np.array([0, 2**64 - 1, 5], dtype=np.uint64)
    b = np.array([0, 1], dtype=np.uint64)
    h = A.hamming64(a, b)
    assert h.shape == (3, 2)
    assert h[0, 0] == 0 and h[1, 0] == 64 and h[1, 1] == 63 and h[2, 0] == 2


def test_exact_copy_is_found_by_sha_and_cosine():
    img = _scene(1)
    s1, d1, _, t1 = A.frame_fingerprint(img)
    s2, d2, _, t2 = A.frame_fingerprint(img.copy())
    assert s1 == s2 and d1 == d2
    assert float(A.descriptor(t1) @ A.descriptor(t2)) > 0.9999


@pytest.mark.parametrize("name", ["jpeg_q40", "resize_half_up", "flip", "brightness", "crop_2pct", "shift_8px"])
def test_renamed_reencoded_variants_are_detected(name):
    img = _scene(2)
    if name == "jpeg_q40":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 40])
        var = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif name == "resize_half_up":
        var = cv2.resize(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA), (512, 512), interpolation=cv2.INTER_LINEAR)
    elif name == "flip":
        var = img[:, ::-1].copy()
    elif name == "brightness":
        var = np.clip(img.astype(np.int16) * 1.15 + 12, 0, 255).astype(np.uint8)
    elif name == "crop_2pct":
        c = int(512 * 0.02)  # NOTE: thumbnail descriptor is robust to ~2% zoom-crop, NOT to large crops (see report limits)
        var = cv2.resize(img[c:-c, c:-c], (512, 512), interpolation=cv2.INTER_AREA)
    else:
        var = np.roll(img, 8, axis=1)
    sha_a, dh_a, dhf_a, t_a = A.frame_fingerprint(img)
    sha_b, dh_b, dhf_b, t_b = A.frame_fingerprint(var)
    cos = max(float(A.descriptor(t_a) @ A.descriptor(t_b)), float(A.descriptor(t_a) @ A.descriptor(t_b, flip=True)))
    ham = min(int(A.hamming64(np.array([dh_a], np.uint64), np.array([dh_b], np.uint64))[0, 0]),
              int(A.hamming64(np.array([dh_a], np.uint64), np.array([dhf_b], np.uint64))[0, 0]))
    assert cos >= 0.94 or ham <= 6, (name, cos, ham)
    if name != "jpeg_q40":
        assert sha_a != sha_b  # exact-hash alone would have missed it


def test_distinct_scenes_do_not_match_and_highpass_separates_layout_lookalikes():
    a, b = _scene(3), _scene(4)
    _, _, _, ta = A.frame_fingerprint(a)
    _, _, _, tb = A.frame_fingerprint(b)
    assert float(A.descriptor(ta) @ A.descriptor(tb)) < 0.9
    # layout look-alike: same sky/ground gradient, different fine structure -> plain NCC high, high-pass NCC low
    base = np.repeat(np.linspace(220, 30, 128, dtype=np.float32)[:, None], 128, axis=1)  # smooth sky->ground ramp
    rng = np.random.default_rng(0)
    x = base + cv2.GaussianBlur(rng.normal(0, 20, (128, 128)).astype(np.float32), (0, 0), 1.5)
    y = base + cv2.GaussianBlur(rng.normal(0, 20, (128, 128)).astype(np.float32), (0, 0), 1.5)
    assert A.ncc(x, y) > 0.8
    assert A.ncc(A.highpass(x), A.highpass(y)) < 0.3
    assert A.ncc(A.highpass(x), A.highpass(x)) > 0.999


def test_flat_frame_descriptor_is_finite():
    d = A.descriptor(np.zeros((16, 16, 3), np.uint8))
    assert np.isfinite(d).all()


def test_window_hashes_match_naive_and_are_order_sensitive():
    rng = np.random.default_rng(0)
    tok = rng.integers(0, 50257, 5000, dtype=np.uint16)
    h = A.window_hashes(tok, 5)
    assert len(h[5]) == len(tok) - 31
    # identical windows hash identically anywhere in the stream
    tok2 = np.concatenate([tok[100:140], rng.integers(0, 50257, 1000, dtype=np.uint16), tok[100:140]])
    h2 = A.window_hashes(tok2, 5)[5]
    assert h2[0] == h2[40 + 1000]
    assert h2[0] == h[5][100]
    # order sensitivity
    sw = tok[100:132].copy()
    sw[[0, 1]] = sw[[1, 0]]
    if sw[0] != sw[1]:
        assert A.window_hashes(sw, 5)[5][0] != h[5][100]
    # no collisions among 5k random windows
    assert len(np.unique(h[5])) == len(h[5])


def test_bitmap_prefilter_has_no_false_negatives():
    rng = np.random.default_rng(1)
    U = np.sort(rng.integers(0, 2**63, 20000, dtype=np.uint64) * np.uint64(2) + np.uint64(1))
    bm = np.zeros(1 << (A.FW_BITS - 3), dtype=np.uint8)
    idx = A._bm_idx(U)
    np.bitwise_or.at(bm, (idx >> np.uint64(3)).astype(np.int64), (np.uint8(1) << (idx & np.uint64(7)).astype(np.uint8)))
    assert A._bm_test(bm, U).all()
    others = rng.integers(0, 2**63, 20000, dtype=np.uint64) * np.uint64(2)
    assert A._bm_test(bm, others).mean() < 0.01


def test_idx_reader_structured_and_flat(tmp_path):
    jl = tmp_path / "t.jsonl"
    lines = [b'{"clip_id":"a","dataset":"d","video":"v/1","tracks":[{"x":1}]}\n',
             b'{"clip_id":"b","dataset":"d","video":"v/2","tracks":[]}\n']
    jl.write_bytes(b"".join(lines))
    offs = np.cumsum([0] + [len(x) for x in lines])
    np.save(tmp_path / "t.idx.npy", offs[:-1].astype(np.int64))
    recs = list(A.iter_release_records(jl))
    assert [r["clip_id"] for r in recs] == ["a", "b"] and recs[1]["video"] == "v/2"
    st = np.zeros(2, dtype=[("offset", "<i8"), ("size", "<i4")])
    st["offset"], st["size"] = offs[:-1], [len(x) for x in lines]
    (tmp_path / "t.idx.npy").unlink()
    np.save(tmp_path / "t.jsonl.idx.npy", st)
    recs = list(A.iter_release_records(jl))
    assert [r["clip_id"] for r in recs] == ["a", "b"]


def test_tar_member_alignment_with_long_names(tmp_path):
    import tarfile, io
    tp = tmp_path / "s.tar"
    long = "x" * 130
    with tarfile.open(tp, "w", format=tarfile.PAX_FORMAT) as tf:
        for nm in (f"{long}/0000.jpg", "short/0000.jpg"):
            data = b"abc" * 10
            ti = tarfile.TarInfo(nm); ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    names = A.tar_member_names(tp)
    assert sorted(v[0] for v in names.values()) == sorted([f"{long}/0000.jpg", "short/0000.jpg"])
    raw = tp.read_bytes()
    for off, (nm, sz) in names.items():
        assert raw[off:off + sz] == b"abc" * 10


def test_jpeg_tar_decode_matches_cache_orientation():
    """RGB/BGR consistency: JPEG decode path must give the same descriptor as the in-memory RGB frame."""
    img = _scene(5)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    rgb = A.decode_reduced_rgb(buf.tobytes())
    _, _, t, _ = A.thumb_fingerprint(rgb)
    _, _, _, t0 = A.frame_fingerprint(img)
    assert float(A.descriptor(t) @ A.descriptor(t0)) > 0.99


# ---------------------------------------------------------------------------------------------
# quarantine helper
# ---------------------------------------------------------------------------------------------
import json  # noqa: E402

import cross_dataset_leak_quarantine as Q  # noqa: E402


def _toy_blocklist(tmp_path):
    bl = {"schema": "cross_dataset_leak_blocklist.v1",
          "blocked_train_videos": [{"dataset": "mosev2", "video": "359003f8", "recording_key": "mosev2:359003f8"},
                                   {"dataset": "burst", "video": "LaSOT/boat-9", "recording_key": "lasot:boat-9"}],
          "blocked_train_windows": ["train_v2:vidor__1__2__f0_n19"]}
    p = tmp_path / "bl.json"
    p.write_text(json.dumps(bl))
    return Q.load_blocklist(p)


def test_quarantine_matching_rules(tmp_path):
    bl = _toy_blocklist(tmp_path)
    assert Q.window_of_clip_id("train_v2:mosev2__359003f8__f000000_n25:tr2:f0") == "mosev2__359003f8__f000000_n25"
    assert Q.is_blocked(bl, "mosev2", "359003f8", "mosev2:359003f8", "train_v2:mosev2__359003f8__f0_n25:tr1:f0")
    assert Q.is_blocked(bl, "burst", "LaSOT/boat-9", "lasot:boat-9", "train_v2:burst__LaSOT__boat-9__f0_n19:tr1:f0")
    assert Q.is_blocked(bl, "vidor", "1/2", "vidor:1/2", "train_v2:vidor__1__2__f0_n19:tr9:f0")  # window id only
    assert not Q.is_blocked(bl, "mosev2", "359003f9", "mosev2:359003f9", "train_v2:mosev2__359003f9__f0_n25:tr1:f0")
    assert not Q.is_blocked(bl, "burst", "LaSOT/boat-10", "lasot:boat-10", "train_v2:burst__LaSOT__boat-10__f0_n19:tr1:f0")


def test_quarantine_manifest_scan_and_zero_weight(tmp_path):
    bl = _toy_blocklist(tmp_path)
    sd = tmp_path / "cache" / "shard_0000"
    sd.mkdir(parents=True)
    clips = [{"clip_id": "train_v2:mosev2__359003f8__f0_n25:tr1:f0", "dataset": "mosev2", "video": "359003f8", "recording_key": "mosev2:359003f8"},
             {"clip_id": "train_v2:mosev2__aaaaaaaa__f0_n25:tr1:f0", "dataset": "mosev2", "video": "aaaaaaaa", "recording_key": "mosev2:aaaaaaaa"}]
    (sd / "meta.json").write_text(json.dumps({"clips": clips}))
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"cache_root": str(tmp_path / "cache"), "shards": [{"path": "shard_0000"}]}))
    assert Q.blocked_clip_ids(man, bl) == [clips[0]["clip_id"]]

    class DS:  # minimal VOSMemmapDataset surface
        clip_ids = [c["clip_id"] for c in clips]
        recording_keys = [c["recording_key"] for c in clips]
        sample_weights = np.ones(2, np.float32)

    assert Q.zero_weight_blocked(DS, bl) == 1 and DS.sample_weights.tolist() == [0.0, 1.0]


def test_shipped_blocklist_is_consistent_and_val_untouched():
    import hashlib
    here = Path(__file__).resolve().parent
    bl_path = here / "cross_dataset_leak_blocklist.json"
    if not bl_path.exists():
        pytest.skip("blocklist not generated")
    bl = Q.load_blocklist(bl_path)
    assert len(bl["blocked_train_videos"]) >= 1
    # no val/eval video may itself appear as a blocked *train* video of the same dataset (we only ever purge train)
    ev = {x for v in bl["tier1_eval_videos"].values() for x in v}
    assert all(f'{v["dataset"]}:{v["video"]}' not in ev for v in bl["blocked_train_videos"])
    assert all(w.split(":", 1)[0] in ("train_v2", "exp_4k_v1") for w in bl["blocked_train_windows"])
    assert len(bl["blocked_train_windows"]) >= len(bl["blocked_train_videos"])
    assert len(bl["blocked_train_window_video"]) == len(bl["blocked_train_windows"])
    assert all(x["n_release_windows"] > 0 for x in bl.get("tier_b_same_actor_venue_advisory", []))

    # Cross-check physical-exclusions.json & purge_dryrun_result.json bit-exact consistency
    pe_path = here / "physical-exclusions.json"
    dr_path = here / "purge_dryrun_result.json"
    if pe_path.exists() and dr_path.exists():
        pe_raw = pe_path.read_bytes()
        pe = json.loads(pe_raw)
        dr = json.loads(dr_path.read_text())
        assert pe["version"] == "physical.train.exclusions.v1"
        assert all(r["split"] == "train" and len(r["row_sha256"]) == 64 for r in pe["exclude"])
        pe_ids = {f'{r["release"]}:{r["clip_id"]}' for r in pe["exclude"]}
        assert pe_ids == set(bl["blocked_train_windows"])
        assert hashlib.sha256(pe_raw).hexdigest() == dr["decision_sha256"]
        assert dr["removed"]["train_v2"] + dr["removed"]["exp_4k_v1"] == len(pe["exclude"])
        assert dr["partitions"]["train_v2/val_internal"] == 1223
        assert dr["partitions"]["exp_4k_v1/val_internal"] == 53
        # Every shipped evidence file (blocklist + contact_sheets/*.jpg) is pinned in evidence_sha256
        want_ev = sorted({hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in [bl_path, *sorted((here / "contact_sheets").glob("*.jpg"))]})
        assert pe["evidence_sha256"] == want_ev
