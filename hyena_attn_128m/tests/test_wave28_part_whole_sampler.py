"""Adversarial unit, parity, and integration tests for Wave-28 W28-D1 Part-Whole Sampler & P0-3 Void Tracks.

Covers:
  1. Multi-parent transitive DAG closure (`parent_track_id`, `parent_track_ids`, `all_parent_track_ids`),
     including 3-level/4-level chains, absent/ignore intermediate nodes, non-nested siblings & aunt/niece
     preservation, dangling parents, self-loops, cycle termination, and mixed int/str/track_id aliasing.
  2. Never co-sampling ancestor/descendant tracks in `load_tar_clip_rgb_and_masks` & `VOSTrainClipDataset`,
     plus overflow-pool (`+4`) painter's-order Swiss-cheese hole regression and graceful `< K` padding.
  3. `distractor_masks` & lookalike-paste exclusion: strictly excluding ancestors/descendants at all
     depths while preserving non-nested peers & non-nested sibling parts at full competitive pressure,
     including geometric alignment under `hflip`, `scale_jitter`/`zoom_out`, `camera_affine`, and occluders.
  4. P0-3 `void_region=True` ignore tracks (1-frame orphans, box-only ignore regions, static HUDs):
     painted onto `fm == 0` as `255` in training (never overwriting FG, never foreground slots, never
     copy-paste donors, never in `distractor_masks`, 0 void pixels in `val_mode` / `allow_void_ignore=False`).
  5. 100% bit-exact legacy compatibility (`frames`, `masks`, `prompt_masks`, `has_prompt`, `valid_objects`,
     `occ_uncertain`, dict keys, and `random.getstate()`) against live Wave-27 code on legacy TAR & file clips.
  6. End-to-end CPU `DataLoader` + `HardVOSLoss` finite forward/backward smoke test.
"""

from __future__ import annotations

import importlib.util
import io
import json
import random
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.rle import encode_coco_rle
from src.data.tar_vos_reader import (
    PreadFilePool,
    _extract_parent_track_ids,
    _extract_track_id,
    _normalize_track_id,
    build_part_whole_ancestry_maps,
    build_part_whole_lineage_map,
    has_part_whole_hierarchy,
    load_tar_clip_rgb_and_masks,
    load_tar_clip_rgb_masks_and_occ_uncertain,
)
from src.data.vos_dataset import VOSTrainClipDataset
from src.losses.distill_loss import HardVOSLoss


# ---------------------------------------------------------------------------
# Synthetic USTAR TAR + JSONL & File-Based Manifest Helpers
# ---------------------------------------------------------------------------


def _make_rect_mask(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.bool_)
    m[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = True
    return m


def _build_synthetic_ustar_clip(
    root: Path,
    *,
    uid: str,
    tracks_spec: Sequence[Mapping[str, Any]],
    num_frames: int = 4,
    h: int = 96,
    w: int = 128,
    rgb_seed: int = 7,
    non_empty_frames: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Create a real USTAR TAR shard + JSONL record + manifest entry under `root`."""
    frames_dir = root / "frames"
    ann_dir = root / "annotations"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    tar_name = f"{uid}.tar"
    tar_path = frames_dir / tar_name
    rng_np = np.random.default_rng(rgb_seed)

    frame_byte_index: List[List[int]] = []
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for fi in range(num_frames):
            img_arr = rng_np.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
            # Encode deterministic per-frame tint for easy pixel verification
            img_arr[:, :, 0] = np.clip(img_arr[:, :, 0].astype(np.int32) + fi * 10, 0, 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img_arr, mode="RGB").save(buf, format="JPEG", quality=92)
            jpeg_bytes = buf.getvalue()
            info = tarfile.TarInfo(name=f"{uid}/{fi:05d}.jpg")
            info.size = len(jpeg_bytes)
            tf.addfile(info, io.BytesIO(jpeg_bytes))

    # Record exact TAR payload offsets/sizes
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if member.isfile():
                frame_byte_index.append([int(member.offset_data), int(member.size)])
    assert len(frame_byte_index) == num_frames

    rec = {
        "uid": uid,
        "tar_shard": tar_name,
        "height": h,
        "width": w,
        "num_frames": num_frames,
        "frame_byte_index": frame_byte_index,
        "tracks": list(tracks_spec),
    }

    jsonl_rel = f"annotations/{uid}.jsonl"
    jsonl_path = root / jsonl_rel
    line_bytes = (json.dumps(rec) + "\n").encode("utf-8")
    jsonl_path.write_bytes(line_bytes)

    return {
        "uid": uid,
        "dataset": "pillar_b_part_whole_test",
        "storage": "ustar_tar",
        "jsonl_rel": jsonl_rel,
        "jsonl_offset": 0,
        "jsonl_size": len(line_bytes),
        "frames_dir_rel": "frames",
        "num_frames": num_frames,
        "height": h,
        "width": w,
        "non_empty_frames": list(non_empty_frames) if non_empty_frames is not None else list(range(num_frames)),
    }


def _make_track_dict(
    tid: Any,
    frames: Sequence[int],
    masks_bool: Sequence[Optional[np.ndarray]],
    *,
    boxes: Optional[Sequence[Optional[List[float]]]] = None,
    tiers: Optional[Sequence[str]] = None,
    parent_track_id: Any = None,
    parent_track_ids: Any = None,
    all_parent_track_ids: Any = None,
    use_track_id_key: bool = False,
    void_region: Optional[bool] = None,
    tier_top: Optional[str] = None,
    msw: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    enc_masks: List[Optional[Dict[str, Any]]] = []
    auto_boxes: List[Optional[List[float]]] = []
    for idx, mb in enumerate(masks_bool):
        if mb is not None and mb.any():
            enc_masks.append(encode_coco_rle(mb))
            ys, xs = np.nonzero(mb)
            auto_boxes.append(
                [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
            )
        else:
            enc_masks.append(None)
            auto_boxes.append(None)

    tr: Dict[str, Any] = {
        "frames": [int(f) for f in frames],
        "masks": enc_masks,
        "boxes": list(boxes) if boxes is not None else auto_boxes,
        "tiers": list(tiers) if tiers is not None else ["hard_positive"] * len(frames),
    }
    if use_track_id_key:
        tr["track_id"] = tid
    else:
        tr["id"] = tid
    if parent_track_id is not None:
        tr["parent_track_id"] = parent_track_id
    if parent_track_ids is not None:
        tr["parent_track_ids"] = parent_track_ids
    if all_parent_track_ids is not None:
        tr["all_parent_track_ids"] = all_parent_track_ids
    if void_region is not None:
        tr["void_region"] = bool(void_region)
    if tier_top is not None:
        tr["tier"] = tier_top
    if msw is not None:
        tr["mask_supervision_weights"] = list(msw)
    return tr


def _write_manifest(path: Path, videos: Sequence[Mapping[str, Any]]) -> Path:
    path.write_text(json.dumps({"videos": list(videos)}), encoding="utf-8")
    return path


def _build_file_based_clip(
    root: Path,
    *,
    uid: str,
    masks_per_frame: Sequence[np.ndarray],
    parent_track_id_map: Optional[Mapping[Any, Any]] = None,
    rgb_seed: int = 19,
) -> Dict[str, Any]:
    img_dir = root / "JPEGImages" / uid
    msk_dir = root / "Annotations" / uid
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    rng_np = np.random.default_rng(rgb_seed)

    h, w = int(masks_per_frame[0].shape[0]), int(masks_per_frame[0].shape[1])
    frames_meta: List[Dict[str, Any]] = []
    for fi, m_arr in enumerate(masks_per_frame):
        img_rel = f"JPEGImages/{uid}/{fi:05d}.jpg"
        msk_rel = f"Annotations/{uid}/{fi:05d}.png"
        rgb = rng_np.integers(40, 215, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(rgb, mode="RGB").save(root / img_rel, format="JPEG", quality=92)
        Image.fromarray(m_arr.astype(np.uint8), mode="L").save(root / msk_rel, format="PNG")
        pres = sorted(int(x) for x in np.unique(m_arr) if 0 < int(x) < 255)
        frames_meta.append({"image_rel": img_rel, "mask_rel": msk_rel, "present_objects": pres})

    entry: Dict[str, Any] = {
        "uid": uid,
        "dataset": "file_part_whole_test",
        "height": h,
        "width": w,
        "frames": frames_meta,
    }
    if parent_track_id_map is not None:
        entry["parent_track_id_map"] = dict(parent_track_id_map)
    return entry


# ---------------------------------------------------------------------------
# 1. Pure DAG & Transitive Closure Unit Tests
# ---------------------------------------------------------------------------


def test_normalize_and_extract_track_ids_and_parents() -> None:
    assert _normalize_track_id(0) == "0"
    assert _normalize_track_id(42) == "42"
    assert _normalize_track_id(np.int64(7)) == "7"
    assert _normalize_track_id(3.0) == "3"
    assert _normalize_track_id("  obj_1 ") == "obj_1"
    assert _normalize_track_id(True) is None
    assert _normalize_track_id(False) is None
    assert _normalize_track_id(None) is None
    assert _normalize_track_id("") is None
    assert _normalize_track_id("none") is None
    assert _normalize_track_id("null") is None
    assert _normalize_track_id(float("nan")) is None
    assert _normalize_track_id(3.5) is None

    assert _extract_track_id({"id": 5, "track_id": None}, 0) == "5"
    assert _extract_track_id({"id": 5, "track_id": "t_5"}, 0) == "t_5"
    assert _extract_track_id({}, 3) == "4"
    assert _extract_track_id({"id": 0}, 9) == "0"

    assert _extract_parent_track_ids({"parent_track_id": 2, "parent_track_ids": [2, "1"], "all_parent_track_ids": [1, 9]}) == (
        "2",
        "1",
        "9",
    )


def test_dag_transitive_closure_multiparent_siblings_dangling_and_cycles() -> None:
    # Legacy tracks -> fast-path False
    legacy_tracks = [{"id": 1}, {"id": 2, "parent_track_id": None}, {"id": 3, "parent_track_id": ""}]
    assert not has_part_whole_hierarchy(legacy_tracks)

    # Self-loop only -> fast-path False
    self_only = [{"id": 1, "parent_track_id": 1}]
    assert not has_part_whole_hierarchy(self_only)

    # 4-level chain + siblings + aunt/niece + multi-parent + dangling parent + track_id/id alias
    tracks = [
        {"track_id": "gp", "id": 100},                                          # GP (alias 100)
        {"track_id": "person", "id": 1, "parent_track_id": 100},                # P1 -> GP via alias `100`
        {"id": 2},                                                              # jacket (non-nested with person)
        {"id": 3, "parent_track_id": 2, "parent_track_ids": [2, "person"]},     # pocket -> [jacket, person]
        {"id": 4, "all_parent_track_ids": [3]},                                 # zipper -> pocket -> [jacket, person] -> gp
        {"id": 5, "parent_track_id": "person"},                                 # hat (sibling of pocket, aunt of zipper)
        {"id": 6, "parent_track_id": 999},                                      # dangling parent sibling A
        {"id": 7, "parent_track_id": 999},                                      # dangling parent sibling B
        {"id": 8},                                                              # unrelated peer
    ]
    assert has_part_whole_hierarchy(tracks)
    ancs, descs, rel = build_part_whole_ancestry_maps(tracks)

    assert ancs["4"] == {"3", "2", "person", "gp"}
    assert ancs["3"] == {"2", "person", "gp"}
    assert ancs["5"] == {"person", "gp"}
    assert descs["gp"] == {"person", "3", "4", "5"}
    assert descs["2"] == {"3", "4"}
    assert rel["4"] == {"3", "2", "person", "gp"}
    assert rel["gp"] == {"person", "3", "4", "5"}

    # Non-nested siblings & aunt/niece MUST NOT conflict!
    assert "5" not in rel["3"] and "3" not in rel["5"]  # hat vs pocket (siblings under person)
    assert "5" not in rel["4"] and "4" not in rel["5"]  # hat vs zipper (aunt vs niece)
    assert "2" not in rel["person"] and "person" not in rel["2"]  # jacket vs person (untagged)
    assert "6" not in rel["7"] and "7" not in rel["6"]  # dangling siblings NEVER conflict
    assert rel["8"] == set()

    # Corrupted 2-cycle & 3-cycle MUST terminate in O(V+E) and mutually exclude without self-conflict
    cyc_tracks = [
        {"id": 1, "parent_track_id": 2},
        {"id": 2, "parent_track_id": 1},
        {"id": 10, "parent_track_id": 11},
        {"id": 11, "parent_track_id": 12},
        {"id": 12, "parent_track_id": 10},
        {"id": 20, "parent_track_id": 20},  # self-loop
    ]
    cyc_rel = build_part_whole_lineage_map(cyc_tracks)
    assert cyc_rel["1"] == {"2"} and cyc_rel["2"] == {"1"}
    assert cyc_rel["10"] == {"11", "12"}
    assert cyc_rel["11"] == {"10", "12"}
    assert cyc_rel["12"] == {"10", "11"}
    assert cyc_rel["20"] == set()


# ---------------------------------------------------------------------------
# 2. TAR Reader Non-Nested Sampling, Absent/Ignore Mid-Node, & Overflow Hole Guard
# ---------------------------------------------------------------------------


def test_tar_reader_never_cosamples_3level_even_when_mid_absent_or_ignore(tmp_path: Path) -> None:
    h, w = 96, 128
    m_gp = _make_rect_mask(h, w, 10, 86, 10, 70)
    m_mid = _make_rect_mask(h, w, 20, 76, 18, 62)
    m_leaf = _make_rect_mask(h, w, 30, 56, 26, 50)
    m_peer = _make_rect_mask(h, w, 15, 75, 82, 118)

    for mid_mode in ("visible", "absent_on_sampled", "ignore_tier"):
        root = tmp_path / mid_mode
        if mid_mode == "visible":
            mid_tr = _make_track_dict(2, [0, 1, 2, 3], [m_mid] * 4, parent_track_id=1)
        elif mid_mode == "absent_on_sampled":
            # Mid node ONLY exists on frame 5 (outside sampled [0, 1, 2, 3])!
            mid_tr = _make_track_dict(2, [5], [m_mid], parent_track_id=1)
        else:
            # Mid node is tier="ignore" on all sampled frames!
            mid_tr = _make_track_dict(2, [0, 1, 2, 3], [m_mid] * 4, tiers=["ignore"] * 4, parent_track_id=1)

        tracks = [
            _make_track_dict(1, [0, 1, 2, 3], [m_gp] * 4),
            mid_tr,
            _make_track_dict(3, [0, 1, 2, 3], [m_leaf] * 4, parent_track_id=2),
            _make_track_dict(4, [0, 1, 2, 3], [m_peer] * 4),
        ]
        vmeta = _build_synthetic_ustar_clip(root, uid=f"clip_{mid_mode}", tracks_spec=tracks, num_frames=6, h=h, w=w)
        pool = PreadFilePool()
        seen_chain_tids = set()
        try:
            for seed in range(60):
                tids_buf: List[List[str]] = []
                _, masks, oids, _ = load_tar_clip_rgb_and_masks(
                    pool,
                    vmeta,
                    root,
                    [0, 1, 2, 3],
                    max_objects=3,
                    rng=random.Random(seed),
                    out_selected_track_ids=tids_buf,
                )
                sel = set(tids_buf[0])
                chain_picked = sel & {"1", "2", "3"}
                assert len(chain_picked) == 1, f"{mid_mode} seed={seed}: nested co-sampled {sel}"
                assert "4" in sel, f"{mid_mode} seed={seed}: non-nested peer must still be co-sampled ({sel})"
                seen_chain_tids |= chain_picked
                # If GP ("1") was picked, its mask MUST stay 100% solid (0 Swiss-cheese hole from child/mid!)
                if "1" in sel:
                    gp_oid = tids_buf[0].index("1") + 1
                    for fm in masks:
                        assert int(np.count_nonzero(fm == gp_oid)) == int(m_gp.sum())
        finally:
            pool.close()

        if mid_mode == "visible":
            assert seen_chain_tids == {"1", "2", "3"}, f"Expected all 3 chain levels sampled across seeds: {seen_chain_tids}"
        else:
            assert seen_chain_tids == {"1", "3"}, f"Expected GP & leaf both sampled across seeds: {seen_chain_tids}"


def test_tar_reader_multiparent_dag_and_overflow_pool_hole_guard(tmp_path: Path) -> None:
    """Verify multi-parent `pocket -> [jacket, person]` AND K=1 overflow-pool (`+4`) zero-hole guard."""
    h, w = 96, 128
    m_person = _make_rect_mask(h, w, 6, 90, 6, 66)
    m_jacket = _make_rect_mask(h, w, 20, 74, 14, 58)
    m_pocket = _make_rect_mask(h, w, 34, 54, 24, 44)
    m_hat = _make_rect_mask(h, w, 8, 20, 22, 46)
    m_peer1 = _make_rect_mask(h, w, 10, 40, 76, 96)
    m_peer2 = _make_rect_mask(h, w, 50, 84, 76, 96)
    m_peer3 = _make_rect_mask(h, w, 10, 40, 102, 122)

    # pocket has multi-parent [jacket(2), person(1)]; hat has parent person(1) (sibling of pocket!)
    tracks = [
        _make_track_dict(1, [0, 1, 2, 3], [m_person] * 4),
        _make_track_dict(2, [0, 1, 2, 3], [m_jacket] * 4),
        _make_track_dict(3, [0, 1, 2, 3], [m_pocket] * 4, parent_track_id=2, parent_track_ids=[2, 1]),
        _make_track_dict(4, [0, 1, 2, 3], [m_hat] * 4, parent_track_id=1),
        _make_track_dict(5, [0, 1, 2, 3], [m_peer1] * 4),
        _make_track_dict(6, [0, 1, 2, 3], [m_peer2] * 4),
        _make_track_dict(7, [0, 1, 2, 3], [m_peer3] * 4),
    ]
    vmeta = _build_synthetic_ustar_clip(tmp_path, uid="mp_overflow", tracks_spec=tracks, num_frames=4, h=h, w=w)
    pool = PreadFilePool()
    saw_person_k1 = False
    saw_siblings_pocket_hat = False
    try:
        # 1. K=1 overflow pool test (pool_limit = 1 + 4 = 5!): when person is selected, NEITHER pocket
        #    NOR hat may enter the +4 overflow pool and carve a Swiss-cheese hole into person!
        for seed in range(80):
            tids_buf: List[List[str]] = []
            _, masks, oids, _ = load_tar_clip_rgb_and_masks(
                pool, vmeta, tmp_path, [0, 1, 2, 3], max_objects=1, rng=random.Random(seed), out_selected_track_ids=tids_buf
            )
            assert len(oids) == 1
            if tids_buf[0] == ["1"]:
                saw_person_k1 = True
                for fm in masks:
                    assert np.array_equal(fm == 1, m_person), "Overflow child carved a Swiss-cheese hole into parent!"

        # 2. K=4 multi-parent exclusion & sibling co-sampling test
        for seed in range(100):
            tids_buf = []
            load_tar_clip_rgb_and_masks(
                pool, vmeta, tmp_path, [0, 1, 2, 3], max_objects=4, rng=random.Random(seed), out_selected_track_ids=tids_buf
            )
            sel = set(tids_buf[0])
            assert not ({"3", "2"} <= sel), f"pocket & jacket co-sampled: {sel}"
            assert not ({"3", "1"} <= sel), f"pocket & person co-sampled: {sel}"
            assert not ({"4", "1"} <= sel), f"hat & person co-sampled: {sel}"
            if {"3", "4"} <= sel:
                saw_siblings_pocket_hat = True
    finally:
        pool.close()

    assert saw_person_k1, "Expected person to be selected in K=1 sweep"
    assert saw_siblings_pocket_hat, "Expected non-nested siblings (pocket & hat) to co-sample across seeds"


# ---------------------------------------------------------------------------
# 3. distractor_masks & Lookalike-Paste Exclusion Tests
# ---------------------------------------------------------------------------


def test_distractor_masks_and_excluded_lineage_exact_partition(tmp_path: Path) -> None:
    """Verify `distractor_masks` strictly excludes ancestors/descendants while keeping peers & siblings."""
    h, w = 96, 128
    m_person = _make_rect_mask(h, w, 6, 90, 6, 62)
    m_backpack = _make_rect_mask(h, w, 30, 66, 14, 42)
    m_logo = _make_rect_mask(h, w, 40, 56, 20, 34)
    m_hat = _make_rect_mask(h, w, 8, 22, 20, 44)       # sibling of backpack, aunt of logo
    m_peer = _make_rect_mask(h, w, 12, 82, 80, 118)    # unrelated peer person

    # Test with backpack visible AND also with backpack ABSENT on sampled frames!
    for mid_absent in (False, True):
        root = tmp_path / ("mid_absent" if mid_absent else "all_vis")
        bp_tr = (
            _make_track_dict(2, [5], [m_backpack], parent_track_id=1)
            if mid_absent
            else _make_track_dict(2, [0, 1, 2, 3], [m_backpack] * 4, parent_track_id=1)
        )
        tracks = [
            _make_track_dict(1, [0, 1, 2, 3], [m_person] * 4),
            bp_tr,
            _make_track_dict(3, [0, 1, 2, 3], [m_logo] * 4, parent_track_id=2),
            _make_track_dict(4, [0, 1, 2, 3], [m_hat] * 4, parent_track_id=1),
            _make_track_dict(5, [0, 1, 2, 3], [m_peer] * 4),
        ]
        vmeta = _build_synthetic_ustar_clip(root, uid="dist_part", tracks_spec=tracks, num_frames=6, h=h, w=w)
        pool = PreadFilePool()
        saw_person = False
        saw_logo = False
        saw_backpack = False
        try:
            for seed in range(120):
                tids_buf: List[List[str]] = []
                dist_buf: List[np.ndarray] = []
                excl_buf: List[np.ndarray] = []
                _, masks, _, _ = load_tar_clip_rgb_and_masks(
                    pool,
                    vmeta,
                    root,
                    [0, 1, 2, 3],
                    max_objects=1,
                    rng=random.Random(seed),
                    out_distractor_masks=dist_buf,
                    out_excluded_lineage_masks=excl_buf,
                    out_selected_track_ids=tids_buf,
                )
                sel = tids_buf[0]
                dist_m = dist_buf[0]
                excl_m = excl_buf[0]
                assert dist_m.shape == (4, h, w) and dist_m.dtype == np.bool_
                assert excl_m.shape == (4, h, w) and excl_m.dtype == np.bool_
                for ti in range(4):
                    # Strict disjointness from selected FG & void
                    assert not (dist_m[ti] & (masks[ti] != 0)).any()
                    assert not (excl_m[ti] & (masks[ti] != 0)).any()

                if sel == ["1"]:
                    saw_person = True
                    # Person selected -> descendants (backpack, logo, hat) EXCLUDED from dist_m; peer INCLUDED!
                    for ti in range(4):
                        assert np.array_equal(dist_m[ti], m_peer)
                elif sel == ["2"]:
                    saw_backpack = True
                    # Backpack selected -> ancestor (person) & descendant (logo) EXCLUDED; sibling (hat) & peer INCLUDED!
                    expected_dist = (m_hat | m_peer) & (~m_backpack)
                    expected_excl = m_person & (~m_backpack)
                    for ti in range(4):
                        assert np.array_equal(dist_m[ti], expected_dist)
                        assert np.array_equal(excl_m[ti], expected_excl)
                elif sel == ["3"]:
                    saw_logo = True
                    # Logo selected -> GP (person) & P (backpack) EXCLUDED even when mid_absent=True!
                    # Aunt on disjoint branch (hat) & peer INCLUDED!
                    expected_dist = (m_hat | m_peer) & (~m_logo)
                    expected_excl = m_person & (~m_logo)
                    for ti in range(4):
                        assert np.array_equal(dist_m[ti], expected_dist)
                        assert np.array_equal(excl_m[ti], expected_excl)
        finally:
            pool.close()

        assert saw_person and saw_logo
        if not mid_absent:
            assert saw_backpack


def test_lookalike_paste_respects_excluded_paste_masks_and_excluded_target_oids(tmp_path: Path) -> None:
    """Lookalike-paste must NEVER paint onto excluded ancestor/descendant pixels across t=0..T-1."""
    h, w, t_len = 80, 160, 4
    # Create a dummy dataset instance just to invoke `_apply_lookalike_distractor_paste`
    dummy_m = _make_rect_mask(h, w, 20, 50, 20, 50)
    fclip = _build_file_based_clip(tmp_path, uid="lk_dummy", masks_per_frame=[dummy_m.astype(np.uint8)] * t_len)
    mpath = _write_manifest(tmp_path / "m.json", [fclip])
    ds = VOSTrainClipDataset(mpath, data_root=tmp_path, clip_len=t_len, crop_hw=(h, w), lookalike_paste_prob=1.0)

    # Target OID=1 (small backpack at x=40..60), OID=2 (excluded target OID at x=10..30)
    raw_masks = np.zeros((t_len, h, w), dtype=np.uint8)
    raw_masks[:, 25:55, 40:60] = 1
    raw_masks[:, 25:55, 10:28] = 2

    # Build RGB with distinct values per region: target 1 = 220, bg = 40
    rgbs = [np.full((h, w, 3), 40, dtype=np.uint8) for _ in range(t_len)]
    for t in range(t_len):
        rgbs[t][raw_masks[t] == 1] = 220
        rgbs[t][raw_masks[t] == 2] = 150

    # Excluded ancestor mask covers ALL left/immediate-right region around target 1 (x=0..95) at t=0,
    # and drifts further right (x=0..120) at t=2..3; far right x=120..160 stays clean background!
    excl_masks = np.zeros((t_len, h, w), dtype=np.bool_)
    excl_masks[0, :, :95] = True
    excl_masks[1, :, :95] = True
    excl_masks[2, :, :125] = True
    excl_masks[3, :, :125] = True
    excl_masks &= raw_masks == 0

    for seed in range(25):
        out_rgbs, prio = ds._apply_lookalike_distractor_paste(
            cropped_rgbs_np=rgbs,
            raw_masks=raw_masks,
            priority_oid=2,  # Deliberately pass excluded OID as priority_oid!
            rng=random.Random(seed),
            eff_prob=1.0,
            excluded_paste_masks=excl_masks,
            excluded_target_oids={2},
        )
        # Must NEVER overwrite ANY excluded ancestor pixel on ANY frame t=0..T-1!
        for t in range(t_len):
            changed = (out_rgbs[t] != rgbs[t]).any(axis=-1)
            assert not (changed & excl_masks[t]).any(), f"seed={seed} t={t}: lookalike painted over excluded lineage!"
            assert not (changed & (raw_masks[t] != 0)).any()
            # Must NOT have cloned excluded OID=2 (RGB 150)!
            if changed.any():
                assert not np.any(out_rgbs[t][changed][:, 0] == 150), "Cloned excluded_target_oid=2!"
        # At t=0, far-right mirror placement IS clean background -> clone should paint there cleanly!
        assert (out_rgbs[0][:, 95:] != rgbs[0][:, 95:]).any()

    # Full-exclusion case: if excluded_paste_masks covers ALL background pixels, must skip cleanly with 0 changes
    full_excl = raw_masks == 0
    out_none, _ = ds._apply_lookalike_distractor_paste(
        cropped_rgbs_np=rgbs,
        raw_masks=raw_masks,
        priority_oid=1,
        rng=random.Random(0),
        eff_prob=1.0,
        excluded_paste_masks=full_excl,
    )
    for t in range(t_len):
        assert np.array_equal(out_none[t], rgbs[t])


def test_dataset_end_to_end_distractor_masks_and_lookalike_under_camera_affine_and_zoom(tmp_path: Path) -> None:
    """Verify `return_distractor_masks=True` alignment + lookalike exclusion through full aug stack."""
    h, w = 96, 128
    # Person covers left half (x=6..66), backpack child inside person (x=22..42), peer on right half (x=88..118)
    m_person = _make_rect_mask(h, w, 6, 90, 6, 66)
    m_backpack = _make_rect_mask(h, w, 30, 62, 22, 42)
    m_peer = _make_rect_mask(h, w, 20, 76, 88, 118)

    tracks = [
        _make_track_dict(1, [0, 1, 2, 3], [m_person] * 4),
        _make_track_dict(2, [0, 1, 2, 3], [m_backpack] * 4, parent_track_id=1),
        _make_track_dict(3, [0, 1, 2, 3], [m_peer] * 4),
    ]
    vmeta = _build_synthetic_ustar_clip(tmp_path, uid="full_aug", tracks_spec=tracks, num_frames=4, h=h, w=w)
    mpath = _write_manifest(tmp_path / "manifest.json", [vmeta])

    for use_cam_aff in (False, True):
        ds = VOSTrainClipDataset(
            mpath,
            data_root=tmp_path,
            clip_len=4,
            crop_hw=(64, 96),
            max_objects=1,  # Force 1 object selected so peer is unselected -> distractor_masks!
            max_stride=1,
            reverse_prob=0.0,
            scale_jitter_prob=1.0,
            scale_jitter_range=(0.75, 1.25),
            camera_affine_prob=1.0 if use_cam_aff else 0.0,
            lookalike_paste_prob=1.0,
            synth_occlusion_prob=0.5,
            occluder_sweep_prob=0.5,
            return_distractor_masks=True,
        )
        saw_nonempty_dist = False
        for seed in range(25):
            random.seed(seed)
            s = ds[0]
            assert "distractor_masks" in s
            dm = s["distractor_masks"]
            tm = s["masks"]
            assert dm.shape == (4, 64, 96) and dm.dtype == torch.bool
            # Strictly disjoint from foreground (1..K) AND void (255)!
            assert not (dm & (tm != 0)).any()
            assert torch.isfinite(s["frames"]).all()
            if dm.any():
                saw_nonempty_dist = True
        assert saw_nonempty_dist, f"Expected non-empty distractor_masks for peer (use_cam_aff={use_cam_aff})"


# ---------------------------------------------------------------------------
# 4. Graceful < K Padding & File-Based Multi-Parent Support
# ---------------------------------------------------------------------------


def test_graceful_lt_k_padding_on_single_3level_chain(tmp_path: Path) -> None:
    """A clip with only ONE 3-level chain (`GP->P->C`) and `K=3` must yield `valid_objects=[T, F, F]`."""
    h, w = 80, 96
    m_gp = _make_rect_mask(h, w, 8, 72, 10, 86)
    m_p = _make_rect_mask(h, w, 18, 62, 22, 74)
    m_c = _make_rect_mask(h, w, 28, 52, 34, 62)

    tracks = [
        _make_track_dict(1, [0, 1, 2, 3], [m_gp] * 4),
        _make_track_dict(2, [0, 1, 2, 3], [m_p] * 4, parent_track_id=1),
        _make_track_dict(3, [0, 1, 2, 3], [m_c] * 4, parent_track_id=2),
    ]
    vmeta = _build_synthetic_ustar_clip(tmp_path, uid="single_chain", tracks_spec=tracks, num_frames=4, h=h, w=w)
    mpath = _write_manifest(tmp_path / "manifest.json", [vmeta])

    ds = VOSTrainClipDataset(
        mpath,
        data_root=tmp_path,
        clip_len=4,
        crop_hw=(64, 80),
        max_objects=3,
        max_stride=1,
        reverse_prob=0.0,
        return_distractor_masks=True,
    )
    distinct_areas = set()
    for seed in range(45):
        random.seed(seed)
        s = ds[0]
        assert s["valid_objects"].tolist() == [True, False, False]
        assert not s["has_prompt"][:, 1:].any()
        assert (s["prompt_masks"][:, 1:] == 0.0).all()
        assert not s["occ_uncertain"][:, 1:].any()
        assert int(s["masks"].max().item()) <= 1
        # Zero peers in clip -> distractor_masks MUST be all-False!
        assert not s["distractor_masks"].any()
        area0 = int((s["masks"][0] == 1).sum().item())
        assert area0 > 0
        distinct_areas.add(round(area0, -2))
    # Over 45 seeds, multiple distinct levels (large GP, medium P, small C) must be sampled
    assert len(distinct_areas) >= 3, f"Expected all 3 chain sizes sampled across seeds: {distinct_areas}"


def test_file_based_clip_multiparent_exclusion_and_distractor_masks(tmp_path: Path) -> None:
    """File-based clips with `parent_track_id_map` enforce non-nested co-sampling & distractor exclusion."""
    h, w, t_len = 64, 80, 4
    # Non-overlapping pixel footprints in uint8 PNG: 1=parent ring, 2=child, 3=grandchild, 4=peer
    base = np.zeros((h, w), dtype=np.uint8)
    base[6:58, 6:38] = 1
    base[16:48, 12:32] = 2
    base[24:40, 16:28] = 3
    base[12:52, 48:74] = 4

    vmeta = _build_file_based_clip(
        tmp_path,
        uid="file_hier",
        masks_per_frame=[base.copy() for _ in range(t_len)],
        parent_track_id_map={"2": 1, "3": [2, 1]},  # multi-parent!
    )
    mpath = _write_manifest(tmp_path / "manifest.json", [vmeta])
    ds = VOSTrainClipDataset(
        mpath,
        data_root=tmp_path,
        clip_len=t_len,
        crop_hw=(64, 80),
        max_objects=3,
        max_stride=1,
        reverse_prob=0.0,
        lookalike_paste_prob=0.5,
        return_distractor_masks=True,
    )
    for seed in range(40):
        random.seed(seed)
        s = ds[0]
        # Only 2 independent families: {1,2,3} (at most 1!) + {4} (peer) -> max 2 valid objects!
        assert s["valid_objects"].tolist() == [True, True, False], f"seed={seed}: {s['valid_objects']}"
        # Ancestors/descendants dropped from {1,2,3} MUST NOT leak into distractor_masks!
        assert not s["distractor_masks"].any(), "Dropped ancestor/descendant leaked into file-based distractor_masks!"


# ---------------------------------------------------------------------------
# 5. P0-3 `void_region=True` Ignore Track Support (`#1276`)
# ---------------------------------------------------------------------------


def test_p03_void_region_ignore_tracks_rle_and_box_and_val_and_donor_safety(tmp_path: Path) -> None:
    """Verify P0-3 `void_region=True` tracks paint `255` onto `fm==0` only, never FG/val/distractor/donor."""
    h, w = 80, 96
    m_fg = _make_rect_mask(h, w, 10, 50, 10, 45)
    # 1-frame orphan on frame 1 overlapping FG slightly on x=35..45, extending into bg x=45..70
    m_orphan = _make_rect_mask(h, w, 20, 45, 35, 70)
    # Box-only ignore region on frame 2 at [60, 50, 20, 20]
    tr_fg = _make_track_dict(1, [0, 1, 2, 3], [m_fg] * 4)
    tr_orphan = _make_track_dict(
        2,
        [1],
        [m_orphan],
        tiers=["ignore"],
        void_region=True,
        tier_top="ignore",
    )
    tr_box_void = _make_track_dict(
        3,
        [2],
        [None],
        boxes=[[60.0, 50.0, 20.0, 20.0]],
        tiers=["ignore"],
        void_region=True,
        tier_top="ignore",
    )
    vmeta = _build_synthetic_ustar_clip(
        tmp_path, uid="p03_void", tracks_spec=[tr_fg, tr_orphan, tr_box_void], num_frames=4, h=h, w=w
    )
    pool = PreadFilePool()
    try:
        dist_buf: List[np.ndarray] = []
        _, masks, oids, _, occ = load_tar_clip_rgb_masks_and_occ_uncertain(
            pool,
            vmeta,
            tmp_path,
            [0, 1, 2, 3],
            max_objects=3,
            rng=random.Random(0),
            allow_void_ignore=True,
            val_mode=False,
            out_distractor_masks=dist_buf,
        )
        # Only tr_fg is a foreground target slot!
        assert oids == [1]
        assert occ.shape == (4, 1) and not occ.any()
        assert not dist_buf[0].any()

        # Frame 0 & 3: zero void pixels; FG intact
        assert not (masks[0] == 255).any()
        assert not (masks[3] == 255).any()
        # Frame 1: FG completely intact (never eroded by overlapping orphan!), non-overlapping orphan == 255
        assert np.array_equal(masks[1] == 1, m_fg)
        assert np.array_equal(masks[1] == 255, m_orphan & (~m_fg))
        # Frame 2: box-only void region painted == 255 on fm == 0
        expected_box = _make_rect_mask(h, w, 50, 70, 60, 80)
        assert np.array_equal(masks[2] == 1, m_fg)
        assert np.array_equal(masks[2] == 255, expected_box)

        # Validation mode & allow_void_ignore=False -> strictly 0 void pixels and still 0 orphan FG slots!
        _, masks_val, oids_val, _ = load_tar_clip_rgb_and_masks(
            pool, vmeta, tmp_path, [0, 1, 2, 3], max_objects=3, rng=None, allow_void_ignore=True, val_mode=True
        )
        assert oids_val == [1]
        assert all(not (fm == 255).any() for fm in masks_val)

        _, masks_nv, oids_nv, _ = load_tar_clip_rgb_and_masks(
            pool, vmeta, tmp_path, [0, 1, 2, 3], max_objects=3, rng=random.Random(0), allow_void_ignore=False, val_mode=False
        )
        assert oids_nv == [1]
        assert all(not (fm == 255).any() for fm in masks_nv)
    finally:
        pool.close()

    # Cross-video copy-paste donor reader must NEVER select a void_region=True track!
    only_void_vmeta = _build_synthetic_ustar_clip(
        tmp_path / "donor_void_only",
        uid="donor_void_only",
        tracks_spec=[
            _make_track_dict(10, [0, 1, 2, 3], [m_fg] * 4, tiers=["hard_positive"] * 4, void_region=True, tier_top="ignore")
        ],
        num_frames=4,
        h=h,
        w=w,
    )
    mpath = _write_manifest(tmp_path / "cp_manifest.json", [vmeta, only_void_vmeta])
    # Resolve second video root properly by placing both under tmp_path
    only_void_vmeta2 = _build_synthetic_ustar_clip(
        tmp_path,
        uid="donor_void_only2",
        tracks_spec=[
            _make_track_dict(10, [0, 1, 2, 3], [m_fg] * 4, tiers=["hard_positive"] * 4, void_region=True, tier_top="ignore")
        ],
        num_frames=4,
        h=h,
        w=w,
    )
    mpath = _write_manifest(tmp_path / "cp_manifest.json", [vmeta, only_void_vmeta2])
    ds_cp = VOSTrainClipDataset(mpath, data_root=tmp_path, clip_len=4, crop_hw=(64, 80), copy_paste_prob=1.0)
    assert ds_cp._read_donor_object_track_with_idx(exclude_vid_idx=0, t_len=4, rng=random.Random(0)) is None


# ---------------------------------------------------------------------------
# 6. 100% Bit-Exact Legacy Compatibility vs Live Wave-27
# ---------------------------------------------------------------------------


def _load_module_from_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bit_exact_legacy_parity_against_live_wave27(tmp_path: Path) -> None:
    """Zero diff in tensors, dict keys, AND `random.getstate()` vs live Wave-27 on legacy TAR & file clips."""
    live_root = Path("/home/catid/distill_vos")
    live_tar_mod = _load_module_from_path("_live_w27_tar_vos_reader", live_root / "src/data/tar_vos_reader.py")
    live_ds_mod = _load_module_from_path("_live_w27_vos_dataset", live_root / "src/data/vos_dataset.py")
    # Ensure live_ds_mod calls live_tar_mod's reader (not sys.modules patched src.data.tar_vos_reader)
    live_ds_mod.load_tar_clip_rgb_and_masks = live_tar_mod.load_tar_clip_rgb_and_masks

    h, w = 96, 128
    m1 = _make_rect_mask(h, w, 10, 44, 12, 46)
    m2 = _make_rect_mask(h, w, 46, 82, 20, 56)
    m3 = _make_rect_mask(h, w, 18, 66, 74, 114)
    m4 = _make_rect_mask(h, w, 68, 90, 80, 116)

    tar_clips = [
        _build_synthetic_ustar_clip(
            tmp_path / "tar_legacy",
            uid=f"leg_tar_{i}",
            tracks_spec=[
                _make_track_dict(1, [0, 1, 2, 3, 4, 5], [m1] * 6),
                _make_track_dict(2, [0, 1, 2, 3, 4, 5], [m2] * 6),
                _make_track_dict(3, [0, 1, 2, 3, 4, 5], [m3] * 6),
                _make_track_dict(4, [1, 2, 3, 4, 5], [m4] * 5),
            ],
            num_frames=6,
            h=h,
            w=w,
            rgb_seed=100 + i,
        )
        for i in range(2)
    ]
    tar_manifest = _write_manifest(tmp_path / "tar_legacy" / "manifest.json", tar_clips)

    f_arr = np.zeros((h, w), dtype=np.uint8)
    f_arr[m1] = 1
    f_arr[m2] = 2
    f_arr[m3] = 3
    file_clips = [
        _build_file_based_clip(
            tmp_path / "file_legacy",
            uid=f"leg_file_{i}",
            masks_per_frame=[f_arr.copy() for _ in range(6)],
            rgb_seed=200 + i,
        )
        for i in range(2)
    ]
    file_manifest = _write_manifest(tmp_path / "file_legacy" / "manifest.json", file_clips)

    aug_kwargs = dict(
        clip_len=4,
        crop_hw=(64, 96),
        max_objects=3,
        max_stride=2,
        reverse_prob=0.5,
        tiny_zoom_prob=0.3,
        scale_jitter_prob=0.5,
        lookalike_paste_prob=0.8,
        camera_affine_prob=0.5,
        copy_paste_prob=0.5,
        synth_occlusion_prob=0.0,
        occluder_sweep_prob=0.5,
        var_stride_prob=0.5,
        prompt_mask_jitter_prob=0.5,
        temporal_stride_mix=True,
    )

    for m_path, d_root in ((tar_manifest, tmp_path / "tar_legacy"), (file_manifest, tmp_path / "file_legacy")):
        ds_live = live_ds_mod.VOSTrainClipDataset(m_path, data_root=d_root, **aug_kwargs)
        ds_new = VOSTrainClipDataset(m_path, data_root=d_root, **aug_kwargs)
        for seed in range(20):
            random.seed(seed)
            s_live = ds_live[seed % len(ds_live)]
            st_live = random.getstate()

            random.seed(seed)
            s_new = ds_new[seed % len(ds_new)]
            st_new = random.getstate()

            assert set(s_live.keys()) <= set(s_new.keys())
            assert (set(s_new.keys()) - set(s_live.keys())) <= {"slot_mask_ignore"}
            if "slot_mask_ignore" in s_new:
                assert not s_new["slot_mask_ignore"].any()
            assert st_live == st_new, f"RNG state diverged on legacy clip ({m_path.parent.name}, seed={seed})!"
            for k in ("frames", "masks", "prompt_masks", "has_prompt", "valid_objects", "occ_uncertain"):
                assert torch.equal(s_live[k], s_new[k]), f"Tensor {k!r} differed on legacy clip (seed={seed})!"


# ---------------------------------------------------------------------------
# 7. End-to-End CPU DataLoader + HardVOSLoss Smoke Test
# ---------------------------------------------------------------------------


def test_dataloader_and_hard_vos_loss_cpu_smoke(tmp_path: Path) -> None:
    """Batch mixed K_eff=1 (< K=3) hierarchical clip + K_eff=3 peer clip + P0-3 void orphan through HardVOSLoss."""
    h, w = 64, 80
    # Clip A: single 3-level chain (K_eff=1 < K=3) + P0-3 void_region orphan
    c_a = _build_synthetic_ustar_clip(
        tmp_path,
        uid="smoke_chain",
        tracks_spec=[
            _make_track_dict(1, [0, 1, 2, 3], [_make_rect_mask(h, w, 6, 58, 6, 46)] * 4),
            _make_track_dict(2, [0, 1, 2, 3], [_make_rect_mask(h, w, 14, 50, 12, 40)] * 4, parent_track_id=1),
            _make_track_dict(3, [0, 1, 2, 3], [_make_rect_mask(h, w, 22, 42, 18, 34)] * 4, parent_track_id=2),
            _make_track_dict(4, [1], [_make_rect_mask(h, w, 10, 30, 56, 74)], tiers=["ignore"], void_region=True, tier_top="ignore"),
        ],
        num_frames=4,
        h=h,
        w=w,
        rgb_seed=301,
    )
    # Clip B: 3 independent peers + 1 child
    c_b = _build_synthetic_ustar_clip(
        tmp_path,
        uid="smoke_peers",
        tracks_spec=[
            _make_track_dict(1, [0, 1, 2, 3], [_make_rect_mask(h, w, 6, 30, 6, 30)] * 4),
            _make_track_dict(2, [0, 1, 2, 3], [_make_rect_mask(h, w, 12, 24, 12, 24)] * 4, parent_track_id=1),
            _make_track_dict(3, [0, 1, 2, 3], [_make_rect_mask(h, w, 34, 58, 6, 30)] * 4),
            _make_track_dict(4, [0, 1, 2, 3], [_make_rect_mask(h, w, 10, 54, 46, 74)] * 4),
        ],
        num_frames=4,
        h=h,
        w=w,
        rgb_seed=302,
    )
    mpath = _write_manifest(tmp_path / "smoke.json", [c_a, c_b])
    ds = VOSTrainClipDataset(
        mpath,
        data_root=tmp_path,
        clip_len=4,
        crop_hw=(64, 80),
        max_objects=3,
        max_stride=1,
        reverse_prob=0.0,
        lookalike_paste_prob=1.0,
        return_distractor_masks=True,
    )
    random.seed(42)
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    assert batch["frames"].shape == (2, 4, 3, 64, 80)
    assert batch["masks"].shape == (2, 4, 64, 80)
    assert batch["valid_objects"].shape == (2, 3)
    assert batch["valid_objects"][0].tolist() == [True, False, False]
    assert batch["valid_objects"][1].tolist() == [True, True, True]
    assert batch["distractor_masks"].shape == (2, 4, 64, 80)
    assert not (batch["distractor_masks"] & (batch["masks"] != 0)).any()

    # Forward + backward through HardVOSLoss on CPU
    logits = torch.randn((2, 4, 3, 64, 80), dtype=torch.float32, requires_grad=True)
    loss_fn = HardVOSLoss()
    loss_dict = loss_fn(
        {"obj_logits": logits},
        batch["masks"],
        batch["has_prompt"],
        valid_objects=batch["valid_objects"],
        occ_uncertain=batch["occ_uncertain"],
    )
    loss = loss_dict["loss"] if isinstance(loss_dict, dict) else loss_dict
    assert torch.isfinite(loss).all()
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_part_whole_composes_cleanly_with_wave27_occ_uncertain_and_empty_rle_fallback(tmp_path: Path) -> None:
    """Verify overflow-free hierarchical compositing preserves Wave-27 `occ_uncertain` & empty-RLE promotion."""
    h, w = 80, 96
    m_parent = _make_rect_mask(h, w, 10, 70, 8, 52)
    m_child = _make_rect_mask(h, w, 24, 54, 18, 42)
    m_peer = _make_rect_mask(h, w, 12, 68, 60, 88)
    m_empty = np.zeros((h, w), dtype=np.bool_)

    # Track 1 (parent): visible on t=0,2,3, tier="ignore" with box on t=1 -> occ_uncertain[1] MUST be True!
    # Track 2 (child of 1): visible on all 4 frames -> excluded whenever Track 1 is chosen!
    # Track 3 (corrupted empty-RLE peer): 0 decoded px -> lazy fallback must cleanly promote Track 4 (peer)!
    tr_parent = _make_track_dict(
        1,
        [0, 1, 2, 3],
        [m_parent, None, m_parent, m_parent],
        boxes=[[8.0, 10.0, 44.0, 60.0]] * 4,
        tiers=["hard_positive", "ignore", "hard_positive", "hard_positive"],
    )
    tr_child = _make_track_dict(2, [0, 1, 2, 3], [m_child] * 4, parent_track_id=1)
    tr_empty = {
        "id": 3,
        "frames": [0, 1, 2, 3],
        "masks": [encode_coco_rle(m_empty)] * 4,
        "boxes": [[60.0, 12.0, 20.0, 20.0]] * 4,
        "tiers": ["hard_positive"] * 4,
    }
    tr_peer = _make_track_dict(4, [0, 1, 2, 3], [m_peer] * 4)

    vmeta = _build_synthetic_ustar_clip(
        tmp_path, uid="occ_pw", tracks_spec=[tr_parent, tr_child, tr_empty, tr_peer], num_frames=4, h=h, w=w
    )
    pool = PreadFilePool()
    saw_parent = False
    try:
        for seed in range(40):
            tids_buf: List[List[str]] = []
            _, masks, oids, _, occ = load_tar_clip_rgb_masks_and_occ_uncertain(
                pool,
                vmeta,
                tmp_path,
                [0, 1, 2, 3],
                max_objects=2,
                rng=random.Random(seed),
                allow_void_ignore=True,
                val_mode=False,
                out_selected_track_ids=tids_buf,
            )
            sel = tids_buf[0]
            assert len(oids) == 2 and "4" in sel and not ({"1", "2"} <= set(sel))
            if "1" in sel:
                saw_parent = True
                p_idx = sel.index("1")
                assert occ[:, p_idx].tolist() == [False, True, False, False]
                assert (masks[1] == 255).any()
                # Peer slot has 0 uncertain frames
                peer_idx = sel.index("4")
                assert not occ[:, peer_idx].any()
    finally:
        pool.close()
    assert saw_parent


def test_end_to_end_dataset_tar_lookalike_never_paints_onto_excluded_parent_rgb(tmp_path: Path) -> None:
    """End-to-end TAR `VOSTrainClipDataset` check: lookalike clone of child NEVER paints onto excluded parent RGB."""
    h, w, t_len = 80, 160, 4
    # Part A: Full-frame parent (gray RGB=100) containing bright-red child (RGB=[245, 15, 15]).
    # Under ANY random scale/crop/hflip/camera_affine inside `ds[0]`, EVERY background pixel (`masks == 0`)
    # belongs to `parent \ child`, so lookalike_paste_prob=1.0 MUST paint ZERO red pixels onto `masks == 0`!
    m_parent_full = np.ones((h, w), dtype=np.bool_)
    m_child = _make_rect_mask(h, w, 24, 56, 68, 92)

    def _build_color_tar(sub_root: Path, uid: str, m_p: np.ndarray, m_c: np.ndarray) -> Dict[str, Any]:
        frames_dir = sub_root / "frames"
        ann_dir = sub_root / "annotations"
        frames_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        tar_path = frames_dir / f"{uid}.tar"
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
            for fi in range(t_len):
                img = np.zeros((h, w, 3), dtype=np.uint8)
                img[:, :, :] = (20, 25, 120)
                img[m_p] = (100, 100, 100)
                img[m_c] = (245, 15, 15)
                buf = io.BytesIO()
                Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=98)
                jb = buf.getvalue()
                info = tarfile.TarInfo(name=f"{uid}/{fi:05d}.jpg")
                info.size = len(jb)
                tf.addfile(info, io.BytesIO(jb))
        fbi = []
        with tarfile.open(tar_path, "r") as tf:
            for mem in tf.getmembers():
                if mem.isfile():
                    fbi.append([int(mem.offset_data), int(mem.size)])
        rec = {
            "uid": uid,
            "tar_shard": f"{uid}.tar",
            "height": h,
            "width": w,
            "num_frames": t_len,
            "frame_byte_index": fbi,
            "tracks": [
                _make_track_dict(1, [0, 1, 2, 3], [m_p] * t_len),
                _make_track_dict(2, [0, 1, 2, 3], [m_c] * t_len, parent_track_id=1),
            ],
        }
        jsonl_rel = f"annotations/{uid}.jsonl"
        line_b = (json.dumps(rec) + "\n").encode("utf-8")
        (sub_root / jsonl_rel).write_bytes(line_b)
        return {
            "uid": uid,
            "dataset": "lk_pw_e2e",
            "storage": "ustar_tar",
            "jsonl_rel": jsonl_rel,
            "jsonl_offset": 0,
            "jsonl_size": len(line_b),
            "frames_dir_rel": "frames",
            "num_frames": t_len,
            "height": h,
            "width": w,
            "non_empty_frames": [0, 1, 2, 3],
        }

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    vmeta_full = _build_color_tar(tmp_path / "full_p", "lk_full_p", m_parent_full, m_child)
    mpath_full = _write_manifest(tmp_path / "full_p" / "manifest.json", [vmeta_full])
    ds_full = VOSTrainClipDataset(
        mpath_full,
        data_root=tmp_path / "full_p",
        clip_len=t_len,
        crop_hw=(h, w),
        max_objects=2,
        max_stride=1,
        reverse_prob=0.0,
        lookalike_paste_prob=1.0,
        camera_affine_prob=0.5,
    )
    saw_child = False
    for seed in range(30):
        random.seed(seed)
        s = ds_full[0]
        assert s["valid_objects"].tolist() == [True, False]
        area0 = int((s["masks"][0] == 1).sum().item())
        if area0 < 2000:
            saw_child = True
            rgb01 = (s["frames"] * std + mean).clamp(0.0, 1.0).numpy()
            for t in range(t_len):
                # Outside child (+ 4px halo for BILINEAR/JPEG border), every bg pixel is parent gray -> R-G << 0.25!
                fg_t = s["masks"][t].numpy() == 1
                bg_t = s["masks"][t].numpy() == 0
                if fg_t.any():
                    ys, xs = np.nonzero(fg_t)
                    bg_t[
                        max(0, int(ys.min()) - 4) : min(h, int(ys.max()) + 5),
                        max(0, int(xs.min()) - 4) : min(w, int(xs.max()) + 5),
                    ] = False
                if bg_t.any():
                    r_minus_g = rgb01[t, 0][bg_t] - rgb01[t, 1][bg_t]
                    assert float(r_minus_g.max()) < 0.25, (
                        f"seed={seed} t={t}: red lookalike clone leaked onto excluded parent! max(R-G)={float(r_minus_g.max()):.3f}"
                    )
    assert saw_child

    # Part B: Half-frame parent (x=4..96) + non-parent background (x=96..160) -> verify ZERO red bleed inside
    # exact warped `excluded_lineage` AND positive red lookalike paste onto clean background outside parent!
    m_parent_half = _make_rect_mask(h, w, 4, 76, 4, 96)
    m_child_left = _make_rect_mask(h, w, 24, 56, 36, 58)
    vmeta_half = _build_color_tar(tmp_path / "half_p", "lk_half_p", m_parent_half, m_child_left)
    mpath_half = _write_manifest(tmp_path / "half_p" / "manifest.json", [vmeta_half])
    ds_half = VOSTrainClipDataset(
        mpath_half,
        data_root=tmp_path / "half_p",
        clip_len=t_len,
        crop_hw=(h, w),
        max_objects=2,
        max_stride=1,
        reverse_prob=0.0,
        lookalike_paste_prob=1.0,
    )
    pool = PreadFilePool()
    saw_pasted_outside_parent = False
    try:
        for seed in range(30):
            rng = random.Random(seed)
            tids_buf: List[List[str]] = []
            excl_buf: List[np.ndarray] = []
            rgbs, masks, _, _ = load_tar_clip_rgb_and_masks(
                pool,
                vmeta_half,
                tmp_path / "half_p",
                [0, 1, 2, 3],
                max_objects=2,
                rng=rng,
                out_excluded_lineage_masks=excl_buf,
                out_selected_track_ids=tids_buf,
            )
            if tids_buf[0] != ["2"]:
                continue
            warped_out: Dict[str, np.ndarray] = {}
            frames_t, raw_m, _ = ds_half._apply_paired_augmentations(
                rgbs,
                masks,
                rng,
                extra_bool_masks={"excluded_lineage": excl_buf[0]},
                out_extra_bool_masks=warped_out,
            )
            excl_w = warped_out["excluded_lineage"]
            rgb01 = (frames_t * std + mean).clamp(0.0, 1.0).numpy()
            for t in range(t_len):
                # Erode 4px around child mask so BILINEAR/JPEG border ringing isn't counted
                excl_clean = excl_w[t] & (raw_m[t] == 0)
                ys, xs = np.nonzero(raw_m[t] == 1)
                if ys.size > 0:
                    excl_clean[
                        max(0, int(ys.min()) - 4) : min(h, int(ys.max()) + 5),
                        max(0, int(xs.min()) - 4) : min(w, int(xs.max()) + 5),
                    ] = False
                if excl_clean.any():
                    rg_excl = rgb01[t, 0][excl_clean] - rgb01[t, 1][excl_clean]
                    assert float(rg_excl.max()) < 0.25, f"seed={seed} t={t}: leaked into warped excluded_lineage!"
                outside_clean = (raw_m[t] == 0) & (~excl_w[t])
                if outside_clean.any() and float((rgb01[t, 0][outside_clean] - rgb01[t, 1][outside_clean]).max()) > 0.45:
                    saw_pasted_outside_parent = True
    finally:
        pool.close()
    assert saw_pasted_outside_parent, "Expected lookalike clone to paste cleanly onto non-parent background!"


# ---------------------------------------------------------------------------
# 8. Regression Tests for #1293 W28-D1-1..4 Fixes
# ---------------------------------------------------------------------------


def test_w28_d1_1_empty_or_last_frame_parent_never_starves_valid_children(tmp_path: Path) -> None:
    """W28-D1-1: empty-RLE (or >4 empty prefix / last-frame-only) parent must NEVER starve valid children."""
    h, w, t_len = 64, 64, 4
    empty_rle = encode_coco_rle(np.zeros((h, w), dtype=np.bool_))
    hat_m = _make_rect_mask(h, w, 4, 20, 4, 20)
    shoe_m = _make_rect_mask(h, w, 40, 56, 40, 56)

    # 5 empty-RLE tracks ahead of valid children (including parent id=1 + 4 empty peers!)
    tracks = [
        {
            "track_id": 1,
            "frames": [0, 1, 2, 3],
            "boxes": [[0.0, 0.0, 60.0, 60.0]] * 4,
            "masks": [empty_rle] * 4,
            "tiers": ["hard_positive"] * 4,
        },
        *[
            {
                "track_id": 100 + i,
                "frames": [0, 1, 2, 3],
                "boxes": [[0.0, 0.0, 55.0, 55.0]] * 4,
                "masks": [empty_rle] * 4,
                "tiers": ["hard_positive"] * 4,
            }
            for i in range(4)
        ],
        _make_track_dict(2, [0, 1, 2, 3], [hat_m] * 4, parent_track_id=1, use_track_id_key=True),
        _make_track_dict(3, [0, 1, 2, 3], [shoe_m] * 4, parent_track_id=1, use_track_id_key=True),
    ]
    vmeta = _build_synthetic_ustar_clip(tmp_path, uid="empty_parent_no_starve", tracks_spec=tracks, num_frames=t_len, h=h, w=w)
    pool = PreadFilePool()
    try:
        tids_buf: List[List[str]] = []
        _, masks, oids, _ = load_tar_clip_rgb_and_masks(
            pool,
            vmeta,
            tmp_path,
            [0, 1, 2, 3],
            max_objects=3,
            rng=None,  # deterministic largest-box-first puts empty parent (60x60) & 4 empty peers first!
            exclude_nested_part_whole=True,
            out_selected_track_ids=tids_buf,
        )
        assert oids == [1, 2], f"Empty parent starved valid children: oids={oids}, tids={tids_buf}"
        assert set(tids_buf[0]) == {"2", "3"}
        for fm in masks:
            assert int(np.count_nonzero(fm == 1)) == int(hat_m.sum())
            assert int(np.count_nonzero(fm == 2)) == int(shoe_m.sum())
    finally:
        pool.close()


def test_w28_d1_2_file_last_frame_only_parent_never_starves_valid_child(tmp_path: Path) -> None:
    """W28-D1-2: unusable last-frame-only parent in file-based clip must NEVER starve valid multi-frame child."""
    h, w, t_len = 64, 64, 4
    frames_m = []
    for t in range(t_len):
        m = np.zeros((h, w), dtype=np.uint8)
        if t >= 1:
            m[10:30, 10:30] = 2  # valid child across t=1,2,3 (first_t=1 < T-1)
        if t == 3:
            m[35:55, 35:55] = 1  # unusable last-frame-only parent (first_t=3 >= T-1)
        frames_m.append(m)
    vmeta = _build_file_based_clip(
        tmp_path, uid="file_last_frame", masks_per_frame=frames_m, parent_track_id_map={"2": "1"}
    )
    mpath = _write_manifest(tmp_path / "manifest.json", [vmeta])
    ds = VOSTrainClipDataset(
        mpath,
        data_root=tmp_path,
        clip_len=t_len,
        crop_hw=(h, w),
        max_objects=3,
        max_stride=1,
        reverse_prob=0.0,
        exclude_nested_part_whole=True,
    )
    for seed in range(25):
        random.seed(seed)
        s = ds[0]
        assert s["valid_objects"].tolist() == [True, False, False]
        assert int((s["masks"] == 1).sum().item()) > 0, f"seed={seed}: last-frame-only parent starved valid child!"


def test_w28_d1_3_exclude_nested_false_cleanly_disables_all_lineage_filtering(tmp_path: Path) -> None:
    """W28-D1-3: `exclude_nested_part_whole=False` cleanly disables lineage filtering in distractor & lookalike."""
    h, w, t_len = 64, 64, 4
    m_p = _make_rect_mask(h, w, 4, 44, 4, 44)
    m_c = _make_rect_mask(h, w, 10, 26, 40, 60)  # extends outside parent so unselected pixels exist
    tracks = [
        _make_track_dict(1, [0, 1, 2, 3], [m_p] * 4, use_track_id_key=True),
        _make_track_dict(2, [0, 1, 2, 3], [m_c] * 4, parent_track_id=1, use_track_id_key=True),
    ]
    vmeta = _build_synthetic_ustar_clip(tmp_path / "tar_off", uid="flag_off_tar", tracks_spec=tracks, num_frames=4, h=h, w=w)
    pool = PreadFilePool()
    try:
        dist_buf: List[np.ndarray] = []
        excl_buf: List[np.ndarray] = []
        _, _, oids, _ = load_tar_clip_rgb_and_masks(
            pool,
            vmeta,
            tmp_path / "tar_off",
            [0, 1, 2, 3],
            max_objects=1,
            rng=None,
            exclude_nested_part_whole=False,
            out_distractor_masks=dist_buf,
            out_excluded_lineage_masks=excl_buf,
        )
        assert oids == [1]
        assert int(dist_buf[0].sum()) > 0, "exclude_nested_part_whole=False must NOT exclude unselected tracks from distractor_masks!"
        assert int(excl_buf[0].sum()) == 0, "exclude_nested_part_whole=False must leave excluded_lineage_masks empty!"
    finally:
        pool.close()

    # File-based clip with exclude_nested_part_whole=False, max_objects=1, return_distractor_masks=True
    base = np.zeros((h, w), dtype=np.uint8)
    base[4:24, 4:24] = 1
    base[36:56, 36:56] = 2
    fmeta = _build_file_based_clip(
        tmp_path / "file_off", uid="flag_off_file", masks_per_frame=[base.copy() for _ in range(t_len)], parent_track_id_map={"2": "1"}
    )
    mpath = _write_manifest(tmp_path / "file_off" / "manifest.json", [fmeta])
    ds = VOSTrainClipDataset(
        mpath,
        data_root=tmp_path / "file_off",
        clip_len=t_len,
        crop_hw=(h, w),
        max_objects=1,
        max_stride=1,
        reverse_prob=0.0,
        exclude_nested_part_whole=False,
        return_distractor_masks=True,
    )
    random.seed(0)
    s = ds[0]
    assert int(s["distractor_masks"].sum().item()) > 0


def test_w28_d1_4_zero_indexed_scalar_parent_track_ids() -> None:
    """W28-D1-4: scalar `0` in `parent_track_id` / `parent_track_ids` / `all_parent_track_ids` must be detected."""
    assert has_part_whole_hierarchy([{"id": 0}, {"id": 1, "parent_track_id": 0}]) is True
    assert has_part_whole_hierarchy([{"id": 0}, {"id": 1, "parent_track_ids": 0}]) is True
    assert has_part_whole_hierarchy([{"id": 0}, {"id": 1, "all_parent_track_ids": 0}]) is True
    assert has_part_whole_hierarchy([{"id": 0}, {"id": 1, "parent_track_ids": np.int64(0)}]) is True
    assert has_part_whole_hierarchy([{"id": 0, "parent_track_ids": 0}]) is False  # self-loop still ignored
    rel = build_part_whole_lineage_map([{"id": 0}, {"id": 1, "parent_track_ids": 0}])
    assert rel["0"] == {"1"} and rel["1"] == {"0"}
