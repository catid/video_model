"""Regression tests for Gen 10B Pass-2 Data, No-Leak Quarantine & Synthetic-T16 Fixes (#1041 Lane 7).

Covers:
  1. [ASTRA-P0-1 / #1028] `VOSMemmapDataset` Option-A `exclude_recording_keys` filtering:
     - Exact kept counts on real `train_manifest_v9_noleak.json` (91,314), `v8_noleak` (70,804),
       `v10_t16_noleak` (21,564) with 0 excluded keys (incl. `Charades/7P0JX`) and 0 sibling leaks.
     - Bit-exact `rgb.bin` byte alignment between kept dataset indices and physical shard memmaps.
     - Strict `ValueError` when `manifest["num_clips"]` mismatches filtered clip count.
  2. [ASTRA-P1-10] `read_multi_object_into` & `read_multi_object_strided_into` intersect `valid_frames[T]`
     across all active sibling tracks so unannotated sibling frames are never supervised as absent.
  3. [ASTRA-P2-18 & CARBON-P2-3] `AsyncVOSBatchPrefetcher`:
     - Per-slot pinned probability ring (`len >= gpu_queue_depth + 2`) with copy-done CUDA events.
     - Clean `multi_obj_k > 1` CPU unaugmented fallback (`*_k` / `valid_objects` shapes) and explicit
       error when `multi_obj_k > 1` requests unsupported non-Triton augmented path.
     - Zero unsafe `torch.load` calls in `data.py`.
  4. [ASTRA-P1-12 & ASTRA-P2-15] `synthetic_t16.py` (both PyTorch CPU reference and Triton CUDA):
     - Pan-out (`op == 3` / `p_pan_out=1.0`) warps `target_mask`, `ignore_mask`, and `distractor_mask`
       with the exact same affine coordinates as RGB and derives `present_mask` honestly from
       `post_area > 0.5` (never zeros masks over visible target pixels!).
     - Local patch occluder (`op == 4` / `p_patch=1.0`) preserves `ignore_mask` & `distractor_mask`
       everywhere outside the patch box and clears them inside.
     - `distractor_mask` is carried through all 4 modes on both CPU and Triton CUDA (0 register spills).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from second_opt.vos.data import (
    AsyncVOSBatchPrefetcher,
    DistributedVOSLoader,
    VOSBatch,
    VOSMemmapDataset,
    VOSShardHandle,
)
from second_opt.vos.synthetic_t16 import (
    MODE_CLEAN_LONG,
    MODE_CUT_REENTRY,
    MODE_DOUBLE_OCC_REAPPEAR,
    MODE_PINGPONG_CROSSING,
    SyntheticT16Config,
    synthesize_long_horizon_clip_gpu,
)


def _write_custom_shard(
    shard_dir: Path,
    *,
    rgb: np.ndarray,           # (N, T, H, W, 3) uint8
    masks: np.ndarray,         # (N, T, H, W) uint8 {0, 1}
    valid: np.ndarray,         # (N, T) uint8 {0, 1}
    present: np.ndarray,       # (N, T) uint8 {0, 1}
    clips_meta: list[dict],
) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    n, t, h, w, _ = rgb.shape
    packed = np.packbits((masks != 0).astype(np.uint8), axis=-1, bitorder="little")
    rgb.astype(np.uint8, copy=False).tofile(shard_dir / "rgb.bin")
    packed.astype(np.uint8, copy=False).tofile(shard_dir / "masks.bin")
    valid.astype(np.uint8, copy=False).tofile(shard_dir / "valid.bin")
    present.astype(np.uint8, copy=False).tofile(shard_dir / "present.bin")
    np.full((n,), -1, dtype=np.int32).tofile(shard_dir / "ignore_idx.bin")
    (shard_dir / "ignore_masks.bin").write_bytes(b"")
    meta = {
        "num_clips": n,
        "t_len": t,
        "height": h,
        "width": w,
        "clips": clips_meta,
    }
    (shard_dir / "meta.json").write_text(json.dumps(meta))


# ---------------------------------------------------------------------------
# 1. [ASTRA-P0-1 / #1028] Option-A `exclude_recording_keys` Quarantine Filter
# ---------------------------------------------------------------------------


def test_astra_p0_1_noleak_synthetic_exclude_alignment_and_mismatch(tmp_path: Path) -> None:
    """Verify synthetic shard with excluded middle clip preserves exact `rgb.bin` row offsets & catches count mismatch."""
    n, t, h, w = 5, 4, 32, 32
    rgb = np.zeros((n, t, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, t, h, w), dtype=np.uint8)
    for i in range(n):
        rgb[i] = np.uint8(20 + i * 37)
        masks[i, :, 4 + i : 12 + i, 4 + i : 12 + i] = 1
    valid = np.ones((n, t), dtype=np.uint8)
    present = np.ones((n, t), dtype=np.uint8)

    # Clips 0 and 1 share recording_key 'leak_ds:bad_vid' (siblings of each other).
    # Clips 2 and 3 share recording_key 'clean_ds:good_vid' (siblings of each other).
    # Clip 4 is a singleton in 'clean_ds:other_vid'.
    clips_meta = [
        {"clip_id": "leak_ds:bad_vid:tr1:f0", "dataset": "leak_ds", "video": "bad_vid", "track_id": "1",
         "recording_key": "leak_ds:bad_vid", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
        {"clip_id": "leak_ds:bad_vid:tr2:f0", "dataset": "leak_ds", "video": "bad_vid", "track_id": "2",
         "recording_key": "leak_ds:bad_vid", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
        {"clip_id": "clean_ds:good_vid:tr1:f0", "dataset": "clean_ds", "video": "good_vid", "track_id": "1",
         "recording_key": "clean_ds:good_vid", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
        {"clip_id": "clean_ds:good_vid:tr2:f0", "dataset": "clean_ds", "video": "good_vid", "track_id": "2",
         "recording_key": "clean_ds:good_vid", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
        {"clip_id": "clean_ds:other_vid:tr1:f0", "dataset": "clean_ds", "video": "other_vid", "track_id": "1",
         "recording_key": "clean_ds:other_vid", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
    ]
    shard_dir = tmp_path / "bucket" / "shard_000"
    _write_custom_shard(shard_dir, rgb=rgb, masks=masks, valid=valid, present=present, clips_meta=clips_meta)

    manifest = {
        "T": t,
        "H": h,
        "W": w,
        "cache_root": str(tmp_path),
        "num_clips": 3,
        "exclude_recording_keys": ["leak_ds:bad_vid"],
        "shards": [{"path": "bucket/shard_000", "num_clips": n}],
    }
    mpath = tmp_path / "manifest_noleak.json"
    mpath.write_text(json.dumps(manifest))

    ds = VOSMemmapDataset(mpath, load_siblings=True, eager_open_mmaps=True)
    assert len(ds) == 3
    assert ds.num_clips_raw == 5
    assert ds.num_clips_excluded == 2
    assert "leak_ds:bad_vid" not in set(ds.recording_keys)
    assert ds.dataset_counts() == {"clean_ds": 3}
    # Physical shard handle MUST remain at full on-disk num_clips=5 for exact rgb.bin row alignment!
    assert ds.shards[0].n_clips == 5
    assert ds.local_ids.tolist() == [2, 3, 4]

    # Exact rgb.bin byte verification on every kept clip
    rgb_buf = np.empty((t, h, w, 3), dtype=np.uint8)
    mk_buf = np.empty((t, h, w // 8), dtype=np.uint8)
    val_buf = np.empty((t,), dtype=np.uint8)
    pres_buf = np.empty((t,), dtype=np.uint8)
    ign_buf = np.empty((t, h, w // 8), dtype=np.uint8)
    for g_idx, phys_row in enumerate([2, 3, 4]):
        ds.read_clip_into(g_idx, rgb_buf, mk_buf, val_buf, pres_buf, ign_buf)
        assert np.array_equal(rgb_buf, rgb[phys_row])

    # Sibling CSR must link kept indices 0 <-> 1 (physical rows 2 <-> 3) and NEVER touch excluded rows
    assert ds._sib_indices.tolist() == [1, 0]
    assert ds.sibling_group_sizes().tolist() == [2, 2, 1]

    # Count mismatch must raise ValueError immediately
    bad_manifest = dict(manifest, num_clips=5)
    bad_path = tmp_path / "manifest_bad.json"
    bad_path.write_text(json.dumps(bad_manifest))
    with pytest.raises(ValueError, match="filtered clip count 3 != manifest\\['num_clips'\\] 5"):
        VOSMemmapDataset(bad_path, load_siblings=False, eager_open_mmaps=False)


def test_astra_p0_1_real_noleak_manifests_zero_leaks_and_rgb_byte_alignment() -> None:
    """Verify real v9/v8/v10_t16 noleak manifests enforce exact kept counts, 0 excluded keys, and bit-exact rgb.bin rows."""
    repo_root = Path(__file__).resolve().parents[1]
    expected_manifests = [
        ("train_manifest_v9_noleak.json", 91314, 818),
        ("train_manifest_v8_noleak.json", 70804, 807),
        ("train_manifest_v10_t16_noleak.json", 21564, 140),
    ]
    for fname, exp_kept, exp_excl in expected_manifests:
        mpath = repo_root / "data" / "manifests" / fname
        if not mpath.is_file():
            pytest.skip(f"Real manifest not present: {mpath}")
        ds = VOSMemmapDataset(mpath, load_siblings=True, eager_open_mmaps=False)
        assert len(ds) == exp_kept
        assert ds.num_clips_excluded == exp_excl
        rk_set = set(ds.recording_keys)
        assert rk_set.isdisjoint(ds.exclude_recording_keys)
        # Specific audited SHA-256 leak recording MUST be absent everywhere
        assert all("Charades/7P0JX" not in rk for rk in ds.recording_keys)
        assert all("Charades/7P0JX" not in cid for cid in ds.clip_ids)
        # Every sibling CSR entry must point strictly to valid kept indices
        if len(ds._sib_indices) > 0:
            assert int(ds._sib_indices.min()) >= 0
            assert int(ds._sib_indices.max()) < len(ds)

        # Spot-check exact `rgb.bin` byte equality on kept clips whose shard had excluded rows before them!
        if fname == "train_manifest_v9_noleak.json":
            checked = 0
            rgb_buf = np.empty((ds.t_len, ds.height, ds.width, 3), dtype=np.uint8)
            mk_buf = np.empty((ds.t_len, ds.height, ds.width // 8), dtype=np.uint8)
            val_buf = np.empty((ds.t_len,), dtype=np.uint8)
            pres_buf = np.empty((ds.t_len,), dtype=np.uint8)
            ign_buf = np.empty((ds.t_len, ds.height, ds.width // 8), dtype=np.uint8)
            # Find kept indices where global offset within shard != physical local_id (proving skipped rows preceded it)
            for s_idx, sh in enumerate(ds.shards):
                in_sh = np.flatnonzero(ds.shard_ids == s_idx)
                if len(in_sh) == sh.n_clips or len(in_sh) == 0:
                    continue
                # Pick a clip AFTER the first excluded row in this shard
                locs = ds.local_ids[in_sh]
                shifted = np.flatnonzero(locs != np.arange(len(in_sh)))
                if len(shifted) == 0:
                    continue
                g_idx = int(in_sh[int(shifted[0])])
                phys_loc = int(ds.local_ids[g_idx])
                ds.read_clip_into(g_idx, rgb_buf, mk_buf, val_buf, pres_buf, ign_buf)
                raw_mm = np.memmap(
                    sh.shard_dir / "rgb.bin",
                    dtype=np.uint8,
                    mode="r",
                    shape=(sh.n_clips, ds.t_len, ds.height, ds.width, 3),
                )
                assert np.array_equal(rgb_buf, raw_mm[phys_loc])
                checked += 1
                if checked >= 3:
                    break
            assert checked >= 1, "Expected at least one shard with excluded rows to verify post-skip rgb alignment"


# ---------------------------------------------------------------------------
# 2. [ASTRA-P1-10] Multi-Object `valid_out` Intersection Across Active Tracks
# ---------------------------------------------------------------------------


def test_astra_p1_10_multi_object_valid_frames_intersection(tmp_path: Path) -> None:
    """Verify `read_multi_object_into` & `read_multi_object_strided_into` bitwise-AND `valid_frames` across tracks."""
    n, t, h, w = 3, 6, 32, 32
    rgb = np.full((n, t, h, w, 3), 100, dtype=np.uint8)
    masks = np.zeros((n, t, h, w), dtype=np.uint8)
    masks[0, :, 2:10, 2:10] = 1
    masks[1, :, 12:20, 12:20] = 1
    masks[2, :, 22:30, 22:30] = 1

    # Sibling tracks with differing valid_frames[T]:
    # Track 0: [1, 1, 1, 1, 1, 1]
    # Track 1: [1, 1, 0, 1, 1, 0]
    # Track 2: [1, 0, 1, 1, 1, 1]
    # Exact intersection for K=3 (tracks 0,1,2): [1, 0, 0, 1, 1, 0]
    # Exact intersection for K=2 starting at track 0 with permute_slot0=False (tracks 0,1): [1, 1, 0, 1, 1, 0]
    valid = np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1, 0],
            [1, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    present = valid.copy()
    clips_meta = [
        {"clip_id": "ds:v1:tr1:f0", "dataset": "ds", "video": "v1", "track_id": "1",
         "recording_key": "ds:v1", "frame_indices": [0, 1, 2, 3, 4, 5], "weight": 1.0},
        {"clip_id": "ds:v1:tr2:f0", "dataset": "ds", "video": "v1", "track_id": "2",
         "recording_key": "ds:v1", "frame_indices": [0, 1, 2, 3, 4, 5], "weight": 1.0},
        {"clip_id": "ds:v1:tr3:f0", "dataset": "ds", "video": "v1", "track_id": "3",
         "recording_key": "ds:v1", "frame_indices": [0, 1, 2, 3, 4, 5], "weight": 1.0},
    ]
    shard_dir = tmp_path / "b" / "shard_000"
    _write_custom_shard(shard_dir, rgb=rgb, masks=masks, valid=valid, present=present, clips_meta=clips_meta)
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps({
        "T": t, "H": h, "W": w, "cache_root": str(tmp_path), "num_clips": n,
        "shards": [{"path": "b/shard_000", "num_clips": n}],
    }))
    ds = VOSMemmapDataset(mpath, load_siblings=True, eager_open_mmaps=True)

    # Full-T K=3 intersection MUST be permutation-invariant!
    for idx in (0, 1, 2):
        for seed in (0, 1, 2, 7, 42):
            rgb_out = np.empty((t, h, w, 3), dtype=np.uint8)
            mk_out = np.empty((3, t, h, w // 8), dtype=np.uint8)
            val_out = np.empty((t,), dtype=np.uint8)
            pres_out = np.empty((3, t), dtype=np.uint8)
            ov_out = np.empty((3,), dtype=np.uint8)
            ign_out = np.empty((t, h, w // 8), dtype=np.uint8)
            ds.read_multi_object_into(
                idx, 3, rgb_out, mk_out, val_out, pres_out, ov_out, ign_out,
                permute_slot0=True, rng=np.random.default_rng(seed),
            )
            assert ov_out.tolist() == [1, 1, 1]
            assert val_out.tolist() == [1, 0, 0, 1, 1, 0]

    # K=2 deterministic (tracks 0 & 1 only, track 2 excluded -> frame 1 remains valid!)
    rgb_out = np.empty((t, h, w, 3), dtype=np.uint8)
    mk_out2 = np.empty((2, t, h, w // 8), dtype=np.uint8)
    val_out2 = np.empty((t,), dtype=np.uint8)
    pres_out2 = np.empty((2, t), dtype=np.uint8)
    ov_out2 = np.empty((2,), dtype=np.uint8)
    ign_out2 = np.empty((t, h, w // 8), dtype=np.uint8)
    ds.read_multi_object_into(
        0, 2, rgb_out, mk_out2, val_out2, pres_out2, ov_out2, ign_out2, permute_slot0=False
    )
    assert val_out2.tolist() == [1, 1, 0, 1, 1, 0]

    # Strided K=3 intersection on frames [0, 1, 2, 4, 5] -> [1, 0, 0, 1, 0]
    fidx = np.array([0, 1, 2, 4, 5], dtype=np.int64)
    rgb_s = np.empty((5, h, w, 3), dtype=np.uint8)
    mk_s = np.empty((3, 5, h, w // 8), dtype=np.uint8)
    val_s = np.empty((5,), dtype=np.uint8)
    pres_s = np.empty((3, 5), dtype=np.uint8)
    ov_s = np.empty((3,), dtype=np.uint8)
    ign_s = np.empty((5, h, w // 8), dtype=np.uint8)
    ds.read_multi_object_strided_into(
        0, fidx, 3, rgb_s, mk_s, val_s, pres_s, ov_s, ign_s, permute_slot0=True, rng=np.random.default_rng(13)
    )
    assert ov_s.tolist() == [1, 1, 1]
    assert val_s.tolist() == [1, 0, 0, 1, 0]


# ---------------------------------------------------------------------------
# 3. [ASTRA-P2-18 & CARBON-P2-3] Prefetcher Pinned Prob Ring & K>1 Fallback
# ---------------------------------------------------------------------------


def test_astra_p2_18_and_carbon_p2_3_prefetcher_prob_ring_and_multiobj_fallback(tmp_path: Path) -> None:
    """Verify per-slot pinned probability ring, K>1 CPU fallback/guard, and zero unsafe torch.load in data.py."""
    # Check 0 unsafe torch.load calls in data.py
    data_src = (Path(__file__).resolve().parents[1] / "src" / "second_opt" / "vos" / "data.py").read_text()
    assert "torch.load(" not in data_src

    n, t, h, w = 4, 4, 32, 32
    rgb = np.full((n, t, h, w, 3), 128, dtype=np.uint8)
    masks = np.zeros((n, t, h, w), dtype=np.uint8)
    masks[0, :, 2:10, 2:10] = 1
    masks[1, :, 12:20, 12:20] = 1
    masks[2, :, 4:12, 16:24] = 1
    masks[3, :, 16:24, 4:12] = 1
    valid = np.ones((n, t), dtype=np.uint8)
    present = np.ones((n, t), dtype=np.uint8)
    clips_meta = [
        {"clip_id": "ds:v1:tr1:f0", "dataset": "ds", "video": "v1", "track_id": "1",
         "recording_key": "ds:v1", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
        {"clip_id": "ds:v1:tr2:f0", "dataset": "ds", "video": "v1", "track_id": "2",
         "recording_key": "ds:v1", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
        {"clip_id": "ds:v2:tr1:f0", "dataset": "ds", "video": "v2", "track_id": "1",
         "recording_key": "ds:v2", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
        {"clip_id": "ds:v3:tr1:f0", "dataset": "ds", "video": "v3", "track_id": "1",
         "recording_key": "ds:v3", "frame_indices": [0, 1, 2, 3], "weight": 1.0},
    ]
    shard_dir = tmp_path / "b" / "shard_000"
    _write_custom_shard(shard_dir, rgb=rgb, masks=masks, valid=valid, present=present, clips_meta=clips_meta)
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps({
        "T": t, "H": h, "W": w, "cache_root": str(tmp_path), "num_clips": n,
        "shards": [{"path": "b/shard_000", "num_clips": n}],
    }))
    ds = VOSMemmapDataset(mpath, load_siblings=True, eager_open_mmaps=True)

    # (a) CPU unaugmented K=3 cleanly populates `*_k` and `valid_objects`
    loader_cpu_eval = DistributedVOSLoader(ds, batch_size=2, rank=0, world_size=1, seed=7, multi_obj_k=3)
    with AsyncVOSBatchPrefetcher(
        loader_cpu_eval,
        device="cpu",
        dtype=torch.float32,
        training=False,
        augment=False,
        n_slots=2,
        multi_obj_k=3,
    ) as pref_eval:
        b = pref_eval.next_batch()
        assert b.frames.shape == (2, t, 3, h, w)
        assert b.target_masks_k is not None and b.target_masks_k.shape == (2, t, 3, h, w)
        assert b.prompt_masks_k is not None and b.prompt_masks_k.shape == (2, 3, h, w)
        assert b.valid_objects is not None and b.valid_objects.shape == (2, 3)
        assert b.present_masks_k is not None and b.present_masks_k.shape == (2, t, 3)
        assert torch.equal(b.target_masks, b.target_masks_k[:, :, :1])
        assert torch.equal(b.prompt_mask, b.prompt_masks_k[:, :1])
        assert torch.equal(b.present_mask, b.present_masks_k[:, :, 0])

    # (b) CPU augmented K=3 raises explicit NotImplementedError instead of crashing inside 4D gpu_vos_augment
    loader_cpu_aug = DistributedVOSLoader(ds, batch_size=2, rank=0, world_size=1, seed=7, multi_obj_k=3)
    with AsyncVOSBatchPrefetcher(
        loader_cpu_aug,
        device="cpu",
        dtype=torch.float32,
        training=True,
        augment=True,
        n_slots=2,
        multi_obj_k=3,
    ) as pref_aug:
        with pytest.raises(NotImplementedError, match="multi_obj_k=3 > 1"):
            pref_aug.next_batch()

    # (c) CUDA per-slot pinned probability ring rotation & event tracking
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        loader_gpu = DistributedVOSLoader(ds, batch_size=2, rank=0, world_size=1, seed=11, multi_obj_k=3)
        with AsyncVOSBatchPrefetcher(
            loader_gpu,
            device=dev,
            dtype=torch.bfloat16,
            training=True,
            augment=True,
            n_slots=4,
            gpu_queue_depth=3,
            gpu_aug_backend="triton",
            multi_obj_k=3,
        ) as pref_gpu:
            assert len(pref_gpu._probs_host_ring) >= 5  # >= gpu_queue_depth + 2
            assert len(pref_gpu._probs_host_np_ring) == len(pref_gpu._probs_host_ring)
            assert all(t_pin.is_pinned() for t_pin in pref_gpu._probs_host_ring)
            # Distinct pinned storage pointers per ring slot!
            ptrs = {int(t_pin.data_ptr()) for t_pin in pref_gpu._probs_host_ring}
            assert len(ptrs) == len(pref_gpu._probs_host_ring)
            gpu_ptr_before = int(pref_gpu._probs_gpu.data_ptr())
            for step_i in range(len(pref_gpu._probs_host_ring) + 2):
                pref_gpu.set_aug_probs(hflip_prob=0.1 * (step_i % 5))
                batch = pref_gpu.next_batch()
                assert batch.frames.is_cuda
                assert batch.target_masks_k is not None and batch.target_masks_k.shape == (2, t, 3, h, w)
            # `_probs_gpu` pointer stayed stable across all ring rotations (0 torch.compile invalidation!)
            assert int(pref_gpu._probs_gpu.data_ptr()) == gpu_ptr_before
            # Every ring slot recorded a copy-complete CUDA event
            assert all(ev is not None for ev in pref_gpu._probs_copy_events)
        torch.cuda.synchronize(dev)


# ---------------------------------------------------------------------------
# 4. [ASTRA-P1-12 & ASTRA-P2-15] Synthetic-T16 Pan-Out, Patch Ignore & Distractor
# ---------------------------------------------------------------------------


def _make_color_coded_t8_batch(
    dev: torch.device,
    *,
    b: int = 2,
    h: int = 64,
    w: int = 64,
    box: tuple[int, int, int, int] = (20, 44, 20, 44),
) -> VOSBatch:
    """Create a synthetic T=8 batch where R=target, G=ignore (far corner), B=distractor (opposite corner)."""
    y0, y1, x0, x1 = box
    fr = torch.zeros((b, 8, 3, h, w), dtype=torch.float32, device=dev)
    mk = torch.zeros((b, 8, 1, h, w), dtype=torch.float32, device=dev)
    ign = torch.zeros((b, 8, 1, h, w), dtype=torch.bool, device=dev)
    dist = torch.zeros((b, 8, 1, h, w), dtype=torch.bool, device=dev)

    # Target box encoded cleanly in Red channel (1.0 inside target, 0.0 outside)
    mk[:, :, 0, y0:y1, x0:x1] = 1.0
    fr[:, :, 0, y0:y1, x0:x1] = 1.0

    # Ignore pixels: (a) far outside target patch [0:8, 0:8] AND (b) inside target patch [y0+2:y0+6, x0+2:x0+6]
    ign[:, :, 0, 0:8, 0:8] = True
    ign[:, :, 0, y0 + 2 : y0 + 6, x0 + 2 : x0 + 6] = True
    fr[:, :, 1, 0:8, 0:8] = 1.0

    # Distractor pixels: (a) far outside target patch [h-8:h, w-8:w] AND (b) inside target patch
    dist[:, :, 0, h - 8 : h, w - 8 : w] = True
    dist[:, :, 0, y0 + 2 : y0 + 6, x0 + 2 : x0 + 6] = True
    fr[:, :, 2, h - 8 : h, w - 8 : w] = 1.0

    return VOSBatch(
        frames=fr,
        prompt_mask=mk[:, 0].clone(),
        target_masks=mk,
        valid_frame_mask=torch.ones((b, 8), dtype=torch.bool, device=dev),
        present_mask=torch.ones((b, 8), dtype=torch.bool, device=dev),
        ignore_pixel_mask=ign,
        sample_weights=torch.ones((b,), dtype=torch.float32, device=dev),
        dataset_ids=torch.zeros((b,), dtype=torch.int64, device=dev),
        is_pad=None,
        distractor_mask=dist,
    )


@pytest.mark.parametrize("use_cuda", [False, True])
def test_astra_p1_12_pan_out_honest_warped_masks_and_present(use_cuda: bool) -> None:
    """[ASTRA-P1-12] Pan-out MUST warp target/ignore/distractor with RGB and never zero visible targets."""
    if use_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda:0" if use_cuda else "cpu")

    # Case A: Centered 24x24 target on 64x64 -> pan_tx=±0.92 (~29 px shift) leaves visible target pixels!
    # Every visible Red target pixel (> 0.5) MUST be labeled target_mask == 1 and present_mask == True!
    batch_mid = _make_color_coded_t8_batch(dev, b=2, h=64, w=64, box=(20, 44, 20, 44))
    cfg_pan = SyntheticT16Config(
        force_mode=MODE_DOUBLE_OCC_REAPPEAR,
        p_gap_cutaway=0.0,
        p_gap_pan_out=1.0,
        p_gap_sweeping_occ=0.0,
    )
    out, meta = synthesize_long_horizon_clip_gpu(
        batch_mid,
        config=cfg_pan,
        target_t=16,
        return_metadata=True,
        use_triton=use_cuda,
        generator=torch.Generator(device=dev).manual_seed(42),
    )
    assert out.distractor_mask is not None
    assert out.ignore_pixel_mask is not None
    assert torch.equal(out.present_mask, out.target_masks.sum(dim=(2, 3, 4)) > 0.5)
    assert torch.all(out.present_mask[meta.is_occluded_frame] == False)  # noqa: E712

    gap_frames = [4, 5, 6, 11, 12]
    for bi in range(2):
        for t_idx in gap_frames:
            vis_red = out.frames[bi, t_idx, 0] > 0.75
            vis_px = int(vis_red.sum().item())
            m_px = int((out.target_masks[bi, t_idx, 0] > 0.5).sum().item())
            assert vis_px > 50, f"Expected visible panned target pixels on b={bi}, t={t_idx}, got {vis_px}"
            # Every interior visible target pixel MUST have target_mask == 1 (never falsely zeroed!)
            overlap = int((vis_red & (out.target_masks[bi, t_idx, 0] > 0.5)).sum().item())
            assert overlap >= int(0.90 * vis_px), f"b={bi}, t={t_idx}: overlap={overlap} vs vis_px={vis_px}, m_px={m_px}"
            assert bool(out.present_mask[bi, t_idx].item()) is True
            assert bool(meta.is_occluded_frame[bi, t_idx].item()) is False
            assert 0.0 <= float(meta.occlusion_coverage[bi, t_idx].item()) < 1.0

    # Case B: Small target placed at far edge [28:36, 0:6] -> when pan shifts off-screen, mask == 0 & present == False!
    # Also verify border-replicated RGB does NOT accidentally create bogus mask pixels outside [0, W) (padding_mode="zeros").
    batch_edge = _make_color_coded_t8_batch(dev, b=4, h=64, w=64, box=(28, 36, 0, 6))
    out_e, meta_e = synthesize_long_horizon_clip_gpu(
        batch_edge,
        config=cfg_pan,
        target_t=16,
        return_metadata=True,
        use_triton=use_cuda,
        generator=torch.Generator(device=dev).manual_seed(123),
    )
    assert torch.equal(out_e.present_mask, out_e.target_masks.sum(dim=(2, 3, 4)) > 0.5)
    assert torch.all(out_e.present_mask[meta_e.is_occluded_frame] == False)  # noqa: E712
    # At least one clip in B=4 pans right (+0.92), sending x in [0,6) completely off-screen -> present==False, is_occ==True!
    off_screen_gaps = ~out_e.present_mask[:, gap_frames]
    assert bool(off_screen_gaps.any().item()), "Expected at least one off-screen pan clip"
    assert torch.all(meta_e.is_occluded_frame[:, gap_frames][off_screen_gaps])


@pytest.mark.parametrize("use_cuda", [False, True])
def test_astra_p2_15_patch_preserves_outside_ignore_and_carries_distractor_all_modes(use_cuda: bool) -> None:
    """[ASTRA-P2-15] Local patch preserves outside ignore/distractor; distractor_mask carried across all 4 modes."""
    if use_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda:0" if use_cuda else "cpu")

    batch = _make_color_coded_t8_batch(dev, b=2, h=64, w=64, box=(22, 42, 22, 42))

    # 1. Local patch occluder (`p_gap_scene_patch=1.0`):
    #    - Target mask is zeroed (patch covers target bbox + pad).
    #    - Ignore & distractor OUTSIDE patch ([0:8, 0:8] and [56:64, 56:64]) MUST be 100% preserved!
    #    - Ignore & distractor INSIDE patch ([24:28, 24:28]) MUST be cleared!
    cfg_patch = SyntheticT16Config(
        force_mode=MODE_DOUBLE_OCC_REAPPEAR,
        p_gap_cutaway=0.0,
        p_gap_pan_out=0.0,
        p_gap_sweeping_occ=1.0,
    )
    out_p, meta_p = synthesize_long_horizon_clip_gpu(
        batch,
        config=cfg_patch,
        target_t=16,
        return_metadata=True,
        use_triton=use_cuda,
        generator=torch.Generator(device=dev).manual_seed(77),
    )
    assert out_p.ignore_pixel_mask is not None
    assert out_p.distractor_mask is not None
    for t_idx in (4, 5, 6, 11, 12):
        assert float(out_p.target_masks[:, t_idx].sum().item()) == 0.0
        assert bool(out_p.present_mask[:, t_idx].any().item()) is False
        assert bool(meta_p.is_occluded_frame[:, t_idx].all().item()) is True
        # Outside patch preserved 100%
        assert bool(out_p.ignore_pixel_mask[:, t_idx, 0, 0:8, 0:8].all().item()) is True
        assert bool(out_p.distractor_mask[:, t_idx, 0, 56:64, 56:64].all().item()) is True
        # Inside patch cleared 100%
        assert bool(out_p.ignore_pixel_mask[:, t_idx, 0, 24:28, 24:28].any().item()) is False
        assert bool(out_p.distractor_mask[:, t_idx, 0, 24:28, 24:28].any().item()) is False

    # 2. All 4 modes preserve distractor_mask & ignore_pixel_mask with exact t=0 copy and cutaway zeroing
    for mode in (MODE_DOUBLE_OCC_REAPPEAR, MODE_PINGPONG_CROSSING, MODE_CUT_REENTRY, MODE_CLEAN_LONG):
        out_m = synthesize_long_horizon_clip_gpu(
            batch,
            config=SyntheticT16Config(force_mode=mode),
            target_t=16,
            return_metadata=False,
            use_triton=use_cuda,
            generator=torch.Generator(device=dev).manual_seed(300 + mode),
        )
        assert isinstance(out_m, VOSBatch)
        assert out_m.distractor_mask is not None
        assert out_m.distractor_mask.shape == (2, 16, 1, 64, 64)
        assert out_m.distractor_mask.dtype == torch.bool
        # Frame 0 is ALWAYS bit-exact copy of A[0]
        assert torch.equal(out_m.distractor_mask[:, 0], batch.distractor_mask[:, 0])
        assert out_m.ignore_pixel_mask is not None
        assert torch.equal(out_m.ignore_pixel_mask[:, 0], batch.ignore_pixel_mask[:, 0])
        # Cutaway frames in MODE_CUT_REENTRY (t=8..11) MUST zero both ignore & distractor!
        if mode == MODE_CUT_REENTRY:
            assert bool(out_m.distractor_mask[:, 8:12].any().item()) is False
            assert bool(out_m.ignore_pixel_mask[:, 8:12].any().item()) is False
            # Re-entered drifted frames (t=12..15) carry warped distractor pixels!
            assert int(out_m.distractor_mask[:, 12:16].sum().item()) > 0
        # Clean long carries warped distractor pixels across all 16 frames!
        if mode == MODE_CLEAN_LONG:
            assert int(out_m.distractor_mask[:, 8:16].sum().item()) > 0


def test_triton_synth_t16_zero_register_spills_with_ignore_and_distractor() -> None:
    """Verify updated `_synth_t16_fused_pixel_kernel` compiles with 0 register spills on GPU."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from second_opt.vos.synthetic_t16 import _synth_t16_fused_pixel_kernel

    dev = torch.device("cuda:0")
    batch = _make_color_coded_t8_batch(dev, b=2, h=64, w=64)
    _ = synthesize_long_horizon_clip_gpu(
        batch,
        config="gen7_safe",
        target_t=16,
        return_metadata=True,
        use_triton=True,
        generator=torch.Generator(device=dev).manual_seed(55),
    )
    torch.cuda.synchronize(dev)
    cache = getattr(_synth_t16_fused_pixel_kernel, "cache", None)
    if isinstance(cache, dict):
        checked = 0
        for bucket in cache.values():
            entries = bucket.values() if isinstance(bucket, dict) else [bucket]
            for compiled in entries:
                spills = getattr(compiled, "n_spills", None)
                if spills is None and hasattr(compiled, "metadata"):
                    spills = getattr(compiled.metadata, "n_spills", None)
                if spills is not None:
                    assert int(spills) == 0, f"Expected 0 register spills, got {spills}"
                    checked += 1
        assert checked >= 1
