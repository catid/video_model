"""Unit, edge-case, zero-leakage, and DataLoader tests for `distill_vos/src/data`."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

_DISTILL_ROOT = Path("/home/catid/distill_vos")
if str(_DISTILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DISTILL_ROOT))

from src.data import (  # noqa: E402
    PreadFilePool,
    VOSTrainClipDataset,
    VOSValVideoDataset,
    decode_coco_rle,
    decode_coco_rle_roi,
    encode_coco_rle,
    vos_worker_init_fn,
)
from src.data.build_trainv2_manifests import (  # noqa: E402
    _check_blocklist,
    _extract_id_tokens,
    build_trainv2_manifests,
)
from src.data.build_autolabel_manifests import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_EDGE_DATA_ROOT,
    DEFAULT_REPO_DIR,
    composite_track_masks,
    verify_manifests,
    verify_repo_readonly_and_lfs,
)
from src.data.check_autolabel_updates import (  # noqa: E402
    check_and_update_once,
    detect_active_training_hosts,
    discover_live_tmux_ssh_agent,
    fingerprints_match,
    probe_v2_release_fingerprint,
    sync_autolabel_to_cluster,
)


def _home_tmp_dir(name: str) -> Path:
    d = Path("/home/catid/distill_vos_env/tmp") / f"pytest_data_{name}_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_coco_rle_roundtrip_and_autolabel_parity() -> None:
    """Verify decode_coco_rle/encode_coco_rle match autolabel_video.masks byte-for-byte on edge shapes."""
    repo_src = DEFAULT_REPO_DIR / "src"
    ref_decode = ref_encode = None
    if repo_src.is_dir():
        sys.path.insert(0, str(repo_src))
        from autolabel_video.masks import decode_rle as ref_decode  # type: ignore
        from autolabel_video.masks import encode_rle as ref_encode  # type: ignore

    rng = np.random.default_rng(12345)
    shapes = [(1, 1), (7, 13), (37, 53), (128, 256), (480, 854)]
    for h, w in shapes:
        cases = [
            np.zeros((h, w), dtype=bool),
            np.ones((h, w), dtype=bool),
            (rng.random((h, w)) > 0.7),
        ]
        # Checkerboard & corner pixels
        cb = np.zeros((h, w), dtype=bool)
        cb[::2, ::2] = True
        cb[0, 0] = True
        cb[-1, -1] = True
        cases.append(cb)

        for mask in cases:
            rle = encode_coco_rle(mask)
            dec = decode_coco_rle(rle)
            assert dec.dtype == np.bool_ and dec.shape == (h, w)
            assert np.array_equal(dec, mask)
            # Raw counts string path (as stored in unified/*.jsonl)
            dec_raw = decode_coco_rle(rle["counts"], height=h, width=w)
            assert np.array_equal(dec_raw, mask)
            # Bytes counts path
            dec_bytes = decode_coco_rle({"size": [h, w], "counts": rle["counts"].encode("ascii")})
            assert np.array_equal(dec_bytes, mask)
            if ref_encode is not None and ref_decode is not None:
                ref_rle = ref_encode(mask)
                assert rle == ref_rle
                assert np.array_equal(ref_decode(rle), mask)


def test_painters_order_compositing_and_void_carried() -> None:
    """Larger objects sit behind smaller foreground objects; carried observations mark only unclaimed pixels 255."""
    h, w = 64, 64
    big = np.zeros((h, w), dtype=bool)
    big[10:50, 10:50] = True
    small = np.zeros((h, w), dtype=bool)
    small[20:35, 20:35] = True
    carried = np.zeros((h, w), dtype=bool)
    carried[40:60, 40:60] = True  # overlaps big on [40:50, 40:50] and bg on [50:60, 40:60]

    # Passing small first must still put small ON TOP of big (area-sorted)
    out = composite_track_masks(h, w, [(2, small), (1, big)], [(3, carried)], mark_carried_void=True)
    assert out[25, 25] == 2  # small foreground wins over big
    assert out[15, 15] == 1  # big visible outside small
    assert out[45, 45] == 1  # clean big pixel is NOT overwritten by carried void
    assert out[55, 55] == 255  # unclaimed carried pixel marked void 255
    assert out[0, 0] == 0  # background remains 0

    # Val mode (mark_carried_void=False) must leave zero 255 pixels
    out_val = composite_track_masks(h, w, [(2, small), (1, big)], [(3, carried)], mark_carried_void=False)
    assert not (out_val == 255).any()
    assert out_val[55, 55] == 0


def test_synthetic_void255_and_mid_video_entry_dataloader() -> None:
    """Verify void-255 safety, mid-video object entry, NEAREST mask integrity, and multi-root loading."""
    tmp = _home_tmp_dir("synth_ds")
    try:
        root_a = tmp / "root_a"
        root_b = tmp / "root_b"
        for sub in (root_a / "vid1/img", root_a / "vid1/msk", root_b / "vid2/img", root_b / "vid2/msk"):
            sub.mkdir(parents=True, exist_ok=True)

        # Video 1 (in root_a): 6 frames, obj 1 on frames 0..5, obj 3 enters at frame 2, void=255 on frames 1..3
        h, w = 97, 131  # prime/non-divisible dimensions!
        frames_v1 = []
        for t in range(6):
            rgb = np.full((h, w, 3), 40 * t, dtype=np.uint8)
            Image.fromarray(rgb, mode="RGB").save(root_a / f"vid1/img/{t:05d}.jpg")
            m = np.zeros((h, w), dtype=np.uint8)
            m[10:40, 10:40] = 1
            if t >= 2:
                m[50:80, 60:100] = 3  # non-contiguous ID 3 entering mid-video
            if 1 <= t <= 3:
                m[0:8, 0:12] = 255  # void pixels
            Image.fromarray(m, mode="L").save(root_a / f"vid1/msk/{t:05d}.png")
            present = [1, 3] if t >= 2 else [1]
            frames_v1.append(
                {
                    "frame_id": f"{t:05d}",
                    "image_rel": f"vid1/img/{t:05d}.jpg",
                    "mask_rel": f"vid1/msk/{t:05d}.png",
                    "present_objects": present,
                }
            )

        # Video 2 (in root_b): tiny object (2x2 px) testing NEAREST downsampling prompt guard
        frames_v2 = []
        for t in range(4):
            rgb = np.full((h, w, 3), 100, dtype=np.uint8)
            Image.fromarray(rgb, mode="RGB").save(root_b / f"vid2/img/{t:05d}.jpg")
            m = np.zeros((h, w), dtype=np.uint8)
            m[20:22, 30:32] = 2
            Image.fromarray(m, mode="L").save(root_b / f"vid2/msk/{t:05d}.png")
            frames_v2.append(
                {
                    "frame_id": f"{t:05d}",
                    "image_rel": f"vid2/img/{t:05d}.jpg",
                    "mask_rel": f"vid2/msk/{t:05d}.png",
                    "present_objects": [2],
                }
            )

        manifest = {
            "schema_version": "edge_vos_v1",
            "split": "train",
            "subset": "unit_test",
            "data_root": str(root_a),
            "dataset_roots": {"ds_a": str(root_a), "ds_b": str(root_b)},
            "num_videos": 2,
            "videos": [
                {
                    "uid": "ds_a/vid1",
                    "dataset": "ds_a",
                    "video_id": "vid1",
                    "split": "train",
                    "data_root": str(root_a),
                    "height": h,
                    "width": w,
                    "num_frames": 6,
                    "num_objects": 2,
                    "object_ids": [1, 3],
                    "has_void_pixels": True,
                    "object_first_frame_idx": {"1": 0, "3": 2},
                    "object_frame_counts": {"1": 6, "3": 4},
                    "frames": frames_v1,
                },
                {
                    "uid": "ds_b/vid2",
                    "dataset": "ds_b",
                    "video_id": "vid2",
                    "split": "train",
                    "data_root": str(root_b),
                    "height": h,
                    "width": w,
                    "num_frames": 4,
                    "num_objects": 1,
                    "object_ids": [2],
                    "has_void_pixels": False,
                    "object_first_frame_idx": {"2": 0},
                    "object_frame_counts": {"2": 4},
                    "frames": frames_v2,
                },
            ],
        }
        mpath = tmp / "manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")

        # Training clip dataset (clip_len=4, multi-root resolution even when data_root points elsewhere!)
        ds_tr = VOSTrainClipDataset(
            manifest_path=mpath,
            data_root=tmp,  # intentionally NOT root_a or root_b -> resolves via video["data_root"]!
            clip_len=4,
            crop_hw=(64, 80),
            max_objects=3,
            max_stride=1,
            reverse_prob=0.0,
            dataset_weights={"ds_a": 1, "ds_b": 1},
        )
        assert len(ds_tr) == 2
        for i in range(2):
            item = ds_tr[i]
            assert item["frames"].shape == (4, 3, 64, 80)
            assert item["masks"].shape == (4, 64, 80)
            assert item["prompt_masks"].shape == (4, 3, 64, 80)
            assert item["has_prompt"].shape == (4, 3)
            assert item["valid_objects"].shape == (3,)
            assert torch.isfinite(item["frames"]).all()
            # Only allowed values in masks: 0..3 or 255
            uniq = set(item["masks"].unique().tolist())
            assert uniq.issubset({0, 1, 2, 3, 255})
            # Void 255 must NEVER appear in prompt_masks
            void_pix = item["masks"] == 255
            if void_pix.any():
                assert (item["prompt_masks"].sum(dim=1)[void_pix] == 0).all()

        # Validation dataset with heavy downsampling (testing tiny-object prompt survival + mid-video entry)
        ds_val = VOSValVideoDataset(manifest_path=mpath, data_root=tmp, infer_hw=(32, 48))
        v1 = ds_val[0]
        assert v1["gt_masks_native"].shape == (6, h, w)
        assert v1["frames"].shape == (6, 3, 32, 48)
        assert v1["object_ids"] == [1, 3]
        assert v1["has_prompt"][0, 0].item() is True
        assert v1["has_prompt"][2, 1].item() is True  # mid-video object 3 prompted at frame 2!
        assert v1["prompt_masks"][2, 1].sum().item() > 0

        v2 = ds_val[1]
        assert v2["has_prompt"][0, 0].item() is True
        assert v2["prompt_masks"][0, 0].sum().item() >= 1.0  # tiny 2x2 object survived downsampling!

        # Video-native enforcement (clip_len < 2 rejected)
        with pytest.raises(ValueError, match="clip_len >= 2"):
            VOSTrainClipDataset(manifest_path=mpath, data_root=tmp, clip_len=1)
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.skipif(
    not (DEFAULT_DATA_ROOT / "manifests" / "val_autolabel.json").is_file(),
    reason="Production autolabel manifests not built yet",
)
def test_production_manifests_zero_leakage_and_dataloader_speed() -> None:
    """Verify production manifests pass zero-leakage, multi-root DataLoader, and multi-worker speed."""
    if (DEFAULT_REPO_DIR / ".git").exists():
        repo_info = verify_repo_readonly_and_lfs(DEFAULT_REPO_DIR, verify_sha256=False)
        assert repo_info["lfs_file_count"] >= 27

    v_res = verify_manifests(
        data_root=DEFAULT_DATA_ROOT,
        edge_data_root=DEFAULT_EDGE_DATA_ROOT,
        full_verify=False,
    )
    assert v_res["zero_leakage_passed"] is True
    assert v_res["val_autolabel_videos"] >= 90
    assert v_res["train_autolabel_videos"] >= 500
    assert v_res["train_distill_clips_videos"] > 5000

    # Test VOSTrainClipDataset loading combined train_distill_clips.json EVEN when caller passes edge_video data_root!
    ds_comb = VOSTrainClipDataset(
        manifest_path=DEFAULT_DATA_ROOT / "manifests" / "train_distill_clips.json",
        data_root=DEFAULT_EDGE_DATA_ROOT,
        clip_len=8,
        crop_hw=(384, 640),
        max_objects=3,
        max_stride=5,
    )
    pool_counts = ds_comb.dataset_pool_counts()
    for expected_ds in ("davis17", "mose", "ytvos19", "autolabel_video"):
        assert pool_counts.get(expected_ds, 0) > 0, f"Missing {expected_ds} in combined training pool"

    # Spot-check 1 sample from EVERY dataset present in train_distill_clips.json
    seen_ds: set[str] = set()
    for idx, v in enumerate(ds_comb.videos):
        ds_name = v["dataset"]
        if ds_name in seen_ds:
            continue
        # Find first pool index pointing to this video
        pool_idx = ds_comb.index_pool.index(idx)
        item = ds_comb[pool_idx]
        assert item["frames"].shape == (8, 3, 384, 640)
        assert item["masks"].shape == (8, 384, 640)
        assert item["prompt_masks"].shape == (8, 3, 384, 640)
        assert torch.isfinite(item["frames"]).all()
        assert item["valid_objects"].any()
        assert set(item["masks"].unique().tolist()).issubset({0, 1, 2, 3, 255})
        seen_ds.add(ds_name)
    assert {"davis17", "mose", "ytvos19", "autolabel_video"}.issubset(seen_ds)

    # Test VOSValVideoDataset on val_autolabel.json (even when data_root defaults to edge_video_env/data!)
    ds_val = VOSValVideoDataset(
        manifest_path=DEFAULT_DATA_ROOT / "manifests" / "val_autolabel.json",
        data_root=DEFAULT_EDGE_DATA_ROOT,
        max_short_side=480,
        max_long_side=960,
    )
    assert len(ds_val) == v_res["val_autolabel_videos"]
    v0 = ds_val[0]
    assert v0["frames"].ndim == 4 and v0["frames"].shape[1] == 3
    assert v0["gt_masks_native"].dtype == np.uint8
    assert not (v0["gt_masks_native"] == 255).any()
    assert len(v0["object_ids"]) >= 1 and len(v0["object_ids"]) <= 16
    assert v0["has_prompt"].any()

    # Multi-worker DataLoader speed benchmark (4 workers, 8 batches = 32 clips = 256 frames)
    dl = DataLoader(
        ds_comb,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        drop_last=True,
        worker_init_fn=vos_worker_init_fn,
    )
    t0 = time.perf_counter()
    n_batches = 0
    for batch in dl:
        assert batch["frames"].shape == (4, 8, 3, 384, 640)
        assert batch["masks"].shape == (4, 8, 384, 640)
        n_batches += 1
        if n_batches >= 8:
            break
    elapsed = time.perf_counter() - t0
    assert n_batches == 8
    assert elapsed < 30.0, f"Multi-worker DataLoader unexpectedly slow: {elapsed:.2f}s for 8 batches"


@pytest.mark.skipif(
    not (DEFAULT_REPO_DIR / ".git").exists(),
    reason="Controller-only autolabel_video git checkout",
)
def test_update_checker_dry_run_and_offline_graceful(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify check_autolabel_updates.py exits gracefully when SSH agent is offline and passes dry-run."""
    tmp_lock = Path("/home/catid/distill_vos_env/tmp") / f"pytest_update_lock_{os.getpid()}.lock"
    try:
        # 1. Offline agent simulation -> must return AGENT_OFFLINE cleanly without raising
        monkeypatch.setattr("src.data.check_autolabel_updates.discover_live_tmux_ssh_agent", lambda: None)
        res_off = check_and_update_once(dry_run=True, lock_path=tmp_lock)
        assert res_off["status"] == "AGENT_OFFLINE"

        # 2. Live tmux agent discovery smoke (does not fail if offline; returns valid socket path if online)
        sock = discover_live_tmux_ssh_agent()
        if sock is not None:
            assert Path(sock).exists()
    finally:
        tmp_lock.unlink(missing_ok=True)


def test_decode_coco_rle_roi_exact_parity() -> None:
    """Verify decode_coco_rle_roi matches slicing full decode_coco_rle across edge/clipped boxes."""
    rng = np.random.default_rng(999)
    h, w = 137, 211  # prime dims
    mask = rng.random((h, w)) > 0.72
    rle = encode_coco_rle(mask)
    boxes = [
        (0, 0, w, h),
        (10, 15, 90, 80),
        (0, 0, 1, 1),
        (w - 5, h - 7, w + 20, h + 15),  # clipped beyond bounds
        (-10, -5, 25, 30),  # negative start clamped to 0
        (50, 50, 50, 50),  # empty ROI
    ]
    for x0, y0, x1, y1 in boxes:
        roi = decode_coco_rle_roi(rle, h, w, x0, y0, x1, y1)
        cx0, cy0 = max(0, min(w, x0)), max(0, min(h, y0))
        cx1, cy1 = max(cx0, min(w, x1)), max(cy0, min(h, y1))
        expected = mask[cy0:cy1, cx0:cx1]
        assert roi.shape == expected.shape
        assert np.array_equal(roi, expected)


def test_zero_extraction_tar_rle_reader_and_v2_leakage_firewall() -> None:
    """End-to-end test of USTAR TAR + JSONL + .idx.npy os.pread reader (train_v2 + exp_4k_v1 + firewall)."""
    import io
    import shutil
    import tarfile

    tmp = _home_tmp_dir("tar_v2")
    try:
        rel_root = tmp / "release"
        tv2_ann = rel_root / "train_v2" / "annotations"
        tv2_frm = rel_root / "train_v2" / "frames"
        e4k_ann = rel_root / "exp_4k_v1" / "annotations"
        e4k_frm = rel_root / "exp_4k_v1" / "frames"
        for d in (tv2_ann, tv2_frm, e4k_ann, e4k_frm):
            d.mkdir(parents=True, exist_ok=True)
        (rel_root / "dataset.json").write_text(json.dumps({"tag": "dataset-test.1"}), encoding="utf-8")

        def _make_jpeg_bytes(h: int, w: int, val: int) -> bytes:
            bio = io.BytesIO()
            Image.fromarray(np.full((h, w, 3), val, dtype=np.uint8), mode="RGB").save(bio, format="JPEG", quality=90)
            return bio.getvalue()

        # Write a real USTAR TAR shard with 6 frames for train_v2 and record exact byte offsets
        h, w = 120, 160
        tar_path = tv2_frm / "shard_0000.tar"
        fbi: list[list[int]] = []
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
            for fi in range(6):
                jb = _make_jpeg_bytes(h, w, 30 * fi)
                ti = tarfile.TarInfo(name=f"clip_a/{fi:05d}.jpg")
                ti.size = len(jb)
                tf.addfile(ti, io.BytesIO(jb))
        with tarfile.open(tar_path, "r") as tf:
            for m in tf.getmembers():
                fbi.append([m.offset_data, m.size])

        # Build 2 tracks: track 1 positive frames 0..5, ignore on frame 3; track 2 enters at frame 2
        m1 = np.zeros((h, w), dtype=bool)
        m1[20:70, 20:70] = True
        m1_rle = encode_coco_rle(m1)["counts"]
        m_ign = np.zeros((h, w), dtype=bool)
        m_ign[80:110, 100:140] = True
        m_ign_rle = encode_coco_rle(m_ign)["counts"]
        m2 = np.zeros((h, w), dtype=bool)
        m2[30:60, 30:60] = True  # nested inside m1 (tests painter's order!)
        m2_rle = encode_coco_rle(m2)["counts"]

        rec_ok = {
            "clip_id": "sav_clean_clip_001",
            "dataset": "sav",
            "video": "sav_clean_video_001",
            "width": w,
            "height": h,
            "frames": 6,
            "tar_shard": "shard_0000.tar",
            "frame_byte_index": fbi,
            "tracks": [
                {
                    "id": 1,
                    "frames": [0, 1, 2, 3, 4, 5],
                    "boxes": [[20, 20, 50, 50]] * 6,
                    "masks": [m1_rle, m1_rle, m1_rle, m_ign_rle, m1_rle, m1_rle],
                    "tiers": ["hard_positive", "hard_positive", "hard_positive", "ignore", "hard_positive", "hard_positive"],
                },
                {
                    "id": 2,
                    "frames": [2, 3, 4, 5],
                    "boxes": [[30, 30, 30, 30]] * 4,
                    "masks": [m2_rle] * 4,
                    "tiers": ["soft_positive"] * 4,
                },
            ],
        }
        # Second record intentionally colliding with DAVIS-17 val (`bike-packing`) -> MUST be excluded!
        rec_leak = {**rec_ok, "clip_id": "davis_leak_clip", "dataset": "davis2017", "video": "bike-packing"}
        rec_val = {**rec_ok, "clip_id": "sav_val_clip_999", "video": "sav_val_video_999"}

        # Write train.jsonl + .idx.npy and val_internal.jsonl + .idx.npy
        def _write_jsonl_with_idx(path: Path, recs: list[dict]) -> None:
            offsets = []
            pos = 0
            with path.open("wb") as fh:
                for r in recs:
                    line = (json.dumps(r) + "\n").encode("utf-8")
                    offsets.append(pos)
                    fh.write(line)
                    pos += len(line)
            np.save(path.with_suffix(".idx.npy"), np.asarray(offsets, dtype=np.int64))

        _write_jsonl_with_idx(tv2_ann / "train.jsonl", [rec_ok, rec_leak])
        _write_jsonl_with_idx(tv2_ann / "val_internal.jsonl", [rec_val])

        # Also test Scheme D1 4K context + ROI mask projection
        ctx_h, ctx_w = 90, 160
        full4k_h, full4k_w = 360, 640
        tar4k = e4k_frm / "shard_0000.tar"
        ctx_bidx: list[list[int]] = []
        with tarfile.open(tar4k, "w", format=tarfile.USTAR_FORMAT) as tf:
            for fi in range(4):
                jb = _make_jpeg_bytes(ctx_h, ctx_w, 50 + 20 * fi)
                ti = tarfile.TarInfo(name=f"k4/{fi:05d}.jpg")
                ti.size = len(jb)
                tf.addfile(ti, io.BytesIO(jb))
        with tarfile.open(tar4k, "r") as tf:
            for m in tf.getmembers():
                ctx_bidx.append([m.offset_data, m.size])
        m4k = np.zeros((full4k_h, full4k_w), dtype=bool)
        m4k[80:200, 120:280] = True
        m4k_rle = encode_coco_rle(m4k)["counts"]
        rec_4k = {
            "clip_id": "k4_clean_001",
            "dataset": "visdrone",
            "video": "visdrone_clean_999",
            "width": full4k_w,
            "height": full4k_h,
            "ctx_width": ctx_w,
            "ctx_height": ctx_h,
            "frames": 4,
            "tar_shard": "shard_0000.tar",
            "ctx_byte_index": ctx_bidx,
            "tile_streams": [{"stream_id": 1, "tile_w": 160, "tile_h": 160, "tile_origins": [[0, 0]] * 4, "byte_index": ctx_bidx}],
            "tracks": [{"id": 1, "frames": [0, 1, 2, 3], "boxes": [[120, 80, 160, 120]] * 4, "masks": [m4k_rle] * 4, "tiers": ["hard_positive"] * 4}],
        }
        _write_jsonl_with_idx(e4k_ann / "train.jsonl", [rec_4k])
        _write_jsonl_with_idx(e4k_ann / "val_internal.jsonl", [])

        # Mock edge_video + autolabel manifests dir inside tmp
        mock_edge = tmp / "edge_data"
        mock_auto = tmp / "auto_data"
        (mock_edge / "manifests").mkdir(parents=True, exist_ok=True)
        (mock_auto / "manifests").mkdir(parents=True, exist_ok=True)
        (mock_edge / "manifests" / "val_davis17.json").write_text(
            json.dumps({"videos": [{"uid": "davis17/bike-packing", "dataset": "davis17", "video_id": "bike-packing"}]}),
            encoding="utf-8",
        )
        for empty_mf in ("val_mose_dev.json", "val_ytvos19_dev.json", "train_clips.json"):
            (mock_edge / "manifests" / empty_mf).write_text(json.dumps({"videos": []}), encoding="utf-8")
        (mock_auto / "manifests" / "val_autolabel.json").write_text(json.dumps({"videos": []}), encoding="utf-8")

        stats = build_trainv2_manifests(
            release_root=rel_root,
            data_root=mock_auto,
            edge_data_root=mock_edge,
            workers=2,
            val_subset_size=10,
            include_exp4k=True,
        )
        # Verify bike-packing leak was strictly blocked!
        assert stats["leakage_firewall_exclusions"]["train_excluded_vs_vals"].get("val_davis17") == 1
        assert stats["manifests"]["train_autolabel_v2.json"]["videos"] == 2  # sav_clean_clip_001 + k4_clean_001
        assert stats["manifests"]["val_autolabel_v2.json"]["videos"] == 1

        # Load through VOSTrainClipDataset (testing both ustar_tar and scheme_d1_4k + void-255!)
        ds_tr = VOSTrainClipDataset(
            manifest_path=mock_auto / "manifests" / "train_autolabel_v2.json",
            data_root=mock_edge,  # intentionally wrong root -> resolves via video["data_root"]!
            clip_len=4,
            crop_hw=(64, 96),
            max_objects=3,
            max_stride=1,
            reverse_prob=0.0,
            dataset_weights={"autolabel_v2": 1, "autolabel_4k": 1},
        )
        assert len(ds_tr) == 2
        for i in range(2):
            item = ds_tr[i]
            assert item["frames"].shape == (4, 3, 64, 96)
            assert item["masks"].shape == (4, 64, 96)
            assert torch.isfinite(item["frames"]).all()
            assert set(item["masks"].unique().tolist()).issubset({0, 1, 2, 3, 255})
            assert item["valid_objects"].any()

        # Test spawn DataLoader worker pool safety (no open-FD pickling failure!)
        dl = DataLoader(ds_tr, batch_size=2, num_workers=2, multiprocessing_context="spawn", worker_init_fn=vos_worker_init_fn)
        batch = next(iter(dl))
        assert batch["frames"].shape == (2, 4, 3, 64, 96)

        # Load through VOSValVideoDataset (0 void pixels, nested painter's order, mid-video obj 2 at t=2!)
        ds_va = VOSValVideoDataset(
            manifest_path=mock_auto / "manifests" / "val_autolabel_v2.json",
            data_root=mock_edge,
            infer_hw=(64, 96),
        )
        v_item = ds_va[0]
        assert v_item["gt_masks_native"].shape == (6, h, w)
        assert not (v_item["gt_masks_native"] == 255).any()  # 0 void pixels in val!
        assert v_item["object_ids"] == [1, 2]
        assert v_item["object_first_frame_idx"] == {1: 0, 2: 2}
        # Painter's order check: smaller nested obj 2 sits ON TOP of larger obj 1 at (45, 45) on frame 2!
        assert int(v_item["gt_masks_native"][2, 45, 45]) == 2
        assert int(v_item["gt_masks_native"][2, 25, 25]) == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_production_v2_manifests_zero_leakage_and_real_tar_decode():
    """Verify the materialized production `dataset-2026.11.26.5` manifests and TAR+RLE decoding."""
    m_dir = Path("/home/catid/distill_vos_env/data/manifests")
    edge_m = Path("/home/catid/edge_video_env/data/manifests")
    tr_v2_path = m_dir / "train_distill_v2_clips.json"
    va_v2_path = m_dir / "val_autolabel_v2.json"
    va_v2_full_path = m_dir / "val_autolabel_v2_full.json"
    if not (tr_v2_path.is_file() and va_v2_path.is_file() and va_v2_full_path.is_file()):
        pytest.skip("Production v2 manifests not staged on this host")

    def _tokens(v: dict) -> set[str]:
        out: set[str] = set()
        for field in ("video_id", "source_video", "uid"):
            val = str(v.get(field, "") or "").strip()
            if not val:
                continue
            low = val.lower()
            out.add(low)
            tail = low.split("/")[-1]
            out.add(tail)
            for ext in (".mp4", ".webm", ".mkv", ".mov"):
                if tail.endswith(ext):
                    out.add(tail[: -len(ext)])
        return {t for t in out if len(t) >= 3}

    tr_v2 = json.loads((m_dir / "train_autolabel_v2.json").read_text(encoding="utf-8"))["videos"]
    va_v2_full = json.loads(va_v2_full_path.read_text(encoding="utf-8"))["videos"]
    assert len(tr_v2) >= 23000
    assert len(va_v2_full) >= 1200

    # Strict zero exact-token overlap (all lengths >= 3) against ALL 5 validation sets!
    val_paths = [
        edge_m / "val_davis17.json",
        edge_m / "val_mose_dev.json",
        edge_m / "val_ytvos19_dev.json",
        m_dir / "val_autolabel.json",
        va_v2_full_path,
    ]
    for vp in val_paths:
        if not vp.is_file():
            continue
        vtoks = set()
        for v in json.loads(vp.read_text(encoding="utf-8"))["videos"]:
            vtoks.update(_tokens(v))
        for tr in tr_v2:
            assert not (_tokens(tr) & vtoks), f"Leakage between train_autolabel_v2 ({tr['uid']}) and {vp.name}"

    # Two-way check: val_autolabel_v2_full must NOT overlap Phase 1 train_distill_clips!
    p1_tr = m_dir / "train_distill_clips.json"
    if p1_tr.is_file():
        p1_toks = set()
        for v in json.loads(p1_tr.read_text(encoding="utf-8"))["videos"]:
            p1_toks.update(_tokens(v))
        for va in va_v2_full:
            assert not (_tokens(va) & p1_toks), f"Leakage between val_autolabel_v2_full ({va['uid']}) and train_distill_clips"

    # End-to-end real TAR+RLE decode via VOSTrainClipDataset (autolabel_v2 + autolabel_4k) & VOSValVideoDataset
    ds_tr = VOSTrainClipDataset(
        manifest_path=tr_v2_path,
        data_root="/home/catid/edge_video_env/data",
        clip_len=8,
        crop_hw=(256, 384),
        max_objects=3,
        max_stride=3,
        seed=42,
    )
    # Find one real clip from each of the 7 datasets and verify clean decoding
    by_ds_idx: dict[str, int] = {}
    for pool_idx, vid_idx in enumerate(ds_tr.index_pool):
        ds_name = str(ds_tr.videos[vid_idx]["dataset"])
        if ds_name not in by_ds_idx:
            by_ds_idx[ds_name] = pool_idx
        if len(by_ds_idx) == 7:
            break
    assert {"autolabel_v2", "autolabel_4k", "autolabel_video", "autolabel_unified", "davis17", "mose", "ytvos19"}.issubset(
        set(by_ds_idx.keys())
    )
    for ds_name, idx in by_ds_idx.items():
        item = ds_tr[idx]
        assert item["frames"].shape == (8, 3, 256, 384), ds_name
        assert item["masks"].shape == (8, 256, 384), ds_name
        assert torch.isfinite(item["frames"]).all(), ds_name
        assert set(item["masks"].unique().tolist()).issubset({0, 1, 2, 3, 255}), ds_name
        assert item["valid_objects"].any(), ds_name

    ds_va = VOSValVideoDataset(
        manifest_path=va_v2_path,
        data_root="/home/catid/edge_video_env/data",
        infer_hw=(256, 384),
    )
    assert len(ds_va) == 150
    for idx in (0, 75, 149):
        vitem = ds_va[idx]
        assert vitem["frames"].ndim == 4 and vitem["frames"].shape[1:] == (3, 256, 384)
        assert not (vitem["gt_masks_native"] == 255).any(), f"void pixel in val_autolabel_v2[{idx}]"
        assert len(vitem["object_ids"]) >= 1


def test_v2_release_fingerprint_mismatch_guard() -> None:
    """Verify dataset.json tag + annotations_sha256 + .jsonl SHA256 guard prevents stale-host desync (#206/#208)."""
    ref = {
        "ok": True,
        "tag": "dataset-2026.11.26.17",
        "annotations_sha256": "aaa111",
        "jsonl_sha256": {
            "train_v2/annotations/train.jsonl": "h1",
            "exp_4k_v1/annotations/train.jsonl": "h2",
        },
    }
    ok, msg = fingerprints_match(ref, dict(ref))
    assert ok and "dataset-2026.11.26.17" in msg

    bad_tag = {**ref, "tag": "dataset-2026.11.26.6"}
    ok_t, msg_t = fingerprints_match(ref, bad_tag)
    assert not ok_t and "tag mismatch" in msg_t

    bad_ann = {**ref, "annotations_sha256": "bbb222"}
    ok_a, msg_a = fingerprints_match(ref, bad_ann)
    assert not ok_a and "annotations_sha256 mismatch" in msg_a

    bad_jsonl = {
        **ref,
        "jsonl_sha256": {
            "train_v2/annotations/train.jsonl": "h1",
            "exp_4k_v1/annotations/train.jsonl": "WRONG",
        },
    }
    ok_j, msg_j = fingerprints_match(ref, bad_jsonl)
    assert not ok_j and "exp_4k_v1/annotations/train.jsonl" in msg_j

    rel_dir = DEFAULT_DATA_ROOT / "labeled_video_release"
    if (rel_dir / "dataset.json").is_file():
        fp = probe_v2_release_fingerprint("foureyes", {"local": True, "ssh_host": "foureyes"}, rel_dir, include_exp4k=True)
        assert fp["ok"] is True
        assert str(fp["tag"]).startswith("dataset-")
        assert len(fp["jsonl_sha256"]) == 4


def test_active_training_deferral_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify active training hosts are deferred cleanly without mutating live manifests/annotations (#208)."""
    import src.data.check_autolabel_updates as cau

    # 1. sync_autolabel_to_cluster defers active hosts without calling rsync
    monkeypatch.setattr(cau, "detect_active_training_hosts", lambda all_h, targets=None: {"ripper": ["tmux:dv_arch1"]})
    monkeypatch.setattr(
        cau,
        "_rsync_dir",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("rsync must NOT run on deferred host!")),
    )
    if (DEFAULT_DATA_ROOT / "autolabel_vos").is_dir():
        res = sync_autolabel_to_cluster(hosts=["ripper"], dry_run=False, verify_sha256=False, allow_during_training=False)
        assert res["all_ok"] is True
        assert res["hosts"]["ripper"]["deferred_active_training"] is True

    # 2. detect_active_training_hosts returns empty dict cleanly on mock idle host
    fake_hosts = {"local_idle": {"local": True, "ssh_host": "localhost"}}
    monkeypatch.setattr(
        cau,
        "_run_on_host",
        lambda h, hc, cmd, timeout=60: type("P", (), {"returncode": 0, "stdout": '{"tmux":["0"],"procs":[]}', "stderr": ""})(),
    )
    assert detect_active_training_hosts(fake_hosts) == {}

    monkeypatch.setattr(
        cau,
        "_run_on_host",
        lambda h, hc, cmd, timeout=60: type(
            "P", (), {"returncode": 0, "stdout": '{"tmux":["distill_wave1"],"procs":["123 python -m src.train_distill"]}', "stderr": ""}
        )(),
    )
    act = detect_active_training_hosts(fake_hosts)
    assert "local_idle" in act and any("distill_wave1" in r for r in act["local_idle"])



