#!/usr/bin/env python3
"""Zero-Leak Day-1 Full-Length Streaming VOS Evaluator (Mode A: Sliding-Window W=8 / W=16).

Implements the exact protocol designed in:
  - `docs/streaming_full_video_eval_design.md`
  - `docs/gen11_sota_scaling_and_longvideo_plan.md` (§3)

Core invariants enforced by construction:
  1. **Zero-Leak Evaluation Firewall:** Verifies `data/manifests/val_videos.json` against
     `data/manifests/val_videos.sha256`, NEVER opens `test_videos.json`, asserts every
     evaluated video belongs to the locked `325`-video val whitelist (`DAVIS-17` 30,
     `LVOS v2` 140, `SA-V` 155), and rejects any key appearing in a test split.
  2. **Strict Inference / GT Separation:** `infer_video()` receives ONLY RGB frame paths
     and each object's prompt mask at its first annotated frame `p`. Ground-truth masks
     for frames `> p` live solely inside `VideoGTLoader` and are passed ONLY to
     `score_video()` after `infer_video()` completes.
  3. **Strict Causality (`--mode strict`, N=1 headline):** Every decision affecting frame `t`
     (window composition, quality-ranked memory selection `M(t)` from `s < t`, optional
     forward-only HMM-v3b state) depends strictly on frames `<= t`. Semi-online `--mode chunk4`
     (`N=4`, lookahead `<= 3` frames) is labeled separately and never mixed with `strict`.
     SAM2Long is forbidden (uses future frames).
  4. **Strict Checkpoint Loading:** Uses `torch.load(..., weights_only=True)` +
     `second_opt.vos.model_soup.load_checkpoint_state_dict(..., which=which)` +
     `model.load_state_dict(..., strict=True)` (never silently falls back between EMA and raw).
  5. **Metrics (`second_opt.vos.metrics.compute_vos_frame_jf_torch`, native res, `bound_th=0.008`):**
     Reports both `independent` (per-object K=1) and `merged` (multi-object argmax palette
     for DAVIS-17 & LVOS v2; SA-V objects may overlap and are scored independently):
     `J`, `F`, `J&F`, `reapp_J`, `reapp_J@5`, `absent_FP`, `flicker`, `flicker_gt`,
     frame-offset decay buckets `[1..30]`, `[31..100]`, `[101+]`, and time-in-seconds buckets.
  6. **Multi-GPU Balanced Sharding:** `--shard r/N` LPT-packs videos by frame-object load across
     ranks `0..N-1`; `--merge-shards <out_dir>` merges shard outputs into one exact `summary.json`.

Usage (single GPU / sharded 8-GPU):
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python results_vos/eval_vos_streaming.py \\
        --ckpt results_vos/gen10b_full/g10b_1_slimb_v9/checkpoint.pt --which ema \\
        --datasets davis2017,lvos_v2,sav --mode strict --window 8 \\
        --mem-recent 2 --mem-min-gap 4 --mem-policy quality \\
        --tta none --sav-fps 6 --protocol official \\
        --shard 0/8 --out results_vos/streaming/g10b_1/

    # Merge all 8 shards:
    CUDA_VISIBLE_DEVICES="" .venv/bin/python results_vos/eval_vos_streaming.py \\
        --merge-shards results_vos/streaming/g10b_1/

    # CPU-only self-test (firewall, real val_videos counts, causality, zero-GT, merge, shards):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python results_vos/eval_vos_streaming.py --self-test
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# Prevent OpenCV from spawning 192+ internal threads inside ThreadPoolExecutor workers across multi-GPU shards!
cv2.setNumThreads(1)
if hasattr(cv2, "ocl"):
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass

# Ensure local `src/` is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from second_opt.vos.data import verify_manifest_sha256
from second_opt.vos.metrics import compute_vos_frame_jf_torch, seg2bmap_torch
from second_opt.vos.model_soup import STATE_DICT_KEYS, load_checkpoint_state_dict
from second_opt.vos.regional_compile import eval_eager_guard

DEFAULT_DATA_ROOT = Path("/home/catid/video_data/extracted")
DEFAULT_VAL_MANIFEST = _REPO_ROOT / "data" / "manifests" / "val_videos.json"
DEFAULT_VAL_BLOCKLIST = _REPO_ROOT / "data" / "manifests" / "val_blocklist.json"

ALL_DATASETS: tuple[str, ...] = ("davis2017", "lvos_v2", "sav")
MULTI_OBJECT_MERGE_DATASETS: frozenset[str] = frozenset({"davis2017", "lvos_v2"})

FRAME_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1_30", 1, 30),
    ("31_100", 31, 100),
    ("101_plus", 101, None),
)

TIME_BUCKETS_SEC: tuple[tuple[str, float, float | None], ...] = (
    ("0_5s", 0.0, 5.0),
    ("5_15s", 5.0, 15.0),
    ("15_60s", 15.0, 60.0),
    ("60s_plus", 60.0, None),
)

PRO6K_REAPPEAR_WINDOWS: tuple[int, ...] = (1, 5, 10)
PRO6K_AGE_BINS: tuple[tuple[int, int | None], ...] = (
    (1, 25),
    (26, 50),
    (51, 100),
    (101, 200),
    (201, None),
)
MEM_POLICIES: tuple[str, ...] = ("quality", "spread", "recent2", "spread_r1", "recent_fifo", "two_timescale")
TTA_FUSION_MODES: tuple[str, ...] = ("mean", "conf_clamped")


# =============================================================================
# 1. Bitmask Packing Helpers (Compact RAM for 2,140-Frame HD Videos)
# =============================================================================

_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_PACK_WEIGHTS_CACHE: dict[str, torch.Tensor] = {}


def pack_bool_mask(mask_hw: np.ndarray) -> np.ndarray:
    """Pack `(H, W)` bool/uint8 binary mask into compact `uint8` via `np.packbits`."""
    flat = np.ascontiguousarray(mask_hw.reshape(-1) != 0, dtype=np.uint8)
    return np.packbits(flat, bitorder="little")


def pack_bool_masks_tensor(masks_bhw: torch.Tensor) -> list[np.ndarray]:
    """Pack `(O, H, W)` bool tensor on-device to little-endian `np.packbits`-identical `uint8` arrays.

    Shrinks GPU->CPU transfer 8x and avoids serial CPU `np.packbits` on 4K/HD frames.
    """
    o = int(masks_bhw.shape[0])
    if o == 0:
        return []
    n = int(masks_bhw.shape[1]) * int(masks_bhw.shape[2])
    flat = masks_bhw.reshape(o, n).to(dtype=torch.uint8)
    rem = n & 7
    if rem:
        flat = F.pad(flat, (0, 8 - rem), value=0)
    dev_key = str(flat.device)
    weights = _PACK_WEIGHTS_CACHE.get(dev_key)
    if weights is None:
        weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=flat.device, dtype=torch.uint8)
        _PACK_WEIGHTS_CACHE[dev_key] = weights
    packed = (flat.view(o, -1, 8) * weights).sum(dim=-1, dtype=torch.int16).to(dtype=torch.uint8)
    packed_np = packed.to(device="cpu").numpy()
    return [np.ascontiguousarray(packed_np[i]) for i in range(o)]


def unpack_bool_mask(packed: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Unpack `pack_bool_mask` output back to `(H, W)` bool."""
    h, w = int(hw[0]), int(hw[1])
    n = h * w
    bits = np.unpackbits(packed, bitorder="little")[:n]
    return bits.reshape(h, w).astype(bool, copy=False)


def _packed_binary_iou(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    """Bit-exact binary IoU directly on little-endian `pack_bool_mask` arrays (trailing bits are 0)."""
    inter = int(_POPCNT_LUT[a_u8 & b_u8].sum(dtype=np.int64))
    union = int(_POPCNT_LUT[a_u8 | b_u8].sum(dtype=np.int64))
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def load_rgb_image_u8(path: Path) -> np.ndarray:
    """Load RGB JPEG/PNG image as writable `(H, W, 3)` uint8."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)


def resize_rgb_u8_to_square(rgb_hwc: np.ndarray, img_size: int) -> torch.Tensor:
    """Resize `(H, W, 3)` uint8 RGB image to `(3, img_size, img_size)` uint8 tensor via bilinear."""
    if rgb_hwc.shape[0] != img_size or rgb_hwc.shape[1] != img_size:
        rgb_hwc = cv2.resize(rgb_hwc, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(np.ascontiguousarray(rgb_hwc)).permute(2, 0, 1).contiguous()


def preload_video_frames_u8(frame_paths: Sequence[Path], img_size: int, *, max_workers: int = 16) -> list[torch.Tensor]:
    """Decode and resize all frames of one video ONCE in parallel using OpenCV (GIL-free, ~35x faster on 4K)."""
    n = len(frame_paths)
    if n == 0:
        return []
    if n <= 4 or max_workers <= 1:
        return [resize_rgb_u8_to_square(load_rgb_image_u8(p), img_size) for p in frame_paths]

    def _load_one(p: Path) -> torch.Tensor:
        return resize_rgb_u8_to_square(load_rgb_image_u8(p), img_size)

    with ThreadPoolExecutor(max_workers=min(max_workers, n)) as pool:
        return list(pool.map(_load_one, frame_paths))


def resize_mask_bool_to_square(mask_hw: np.ndarray, img_size: int) -> torch.Tensor:
    """Resize `(H, W)` bool mask to `(1, img_size, img_size)` float32 `{0, 1}` via nearest."""
    m = torch.from_numpy(mask_hw.astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(0)
    if m.shape[2] == img_size and m.shape[3] == img_size:
        return (m[0] > 0.5).to(dtype=torch.float32)
    r = F.interpolate(m, size=(img_size, img_size), mode="nearest")[0]
    return (r > 0.5).to(dtype=torch.float32)


def load_mask_array(path: Path) -> np.ndarray:
    """Load a DAVIS/LVOS palette PNG (`uint8` IDs) or SA-V binary PNG (`0/1` or `0/255`)."""
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


# =============================================================================
# 2. Zero-Leak Firewall & Full-Length Validation Dataset Discovery
# =============================================================================


@dataclass(frozen=True)
class EvalFirewallInfo:
    val_manifest_path: str
    val_manifest_sha256: str
    allowed_recording_keys: frozenset[str]
    test_recording_keys: frozenset[str]
    dataset_video_counts: dict[str, int]


def verify_eval_firewall(
    val_manifest_path: Path = DEFAULT_VAL_MANIFEST,
    val_blocklist_path: Path = DEFAULT_VAL_BLOCKLIST,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> EvalFirewallInfo:
    """Verify frozen `val_videos.json` SHA-256 and build strict recording-key whitelist.

    NEVER opens `test_videos.json`. Rejects any video appearing in a test split.
    """
    mpath = Path(val_manifest_path).resolve()
    if "test_videos" in mpath.name:
        raise RuntimeError(f"Refusing to evaluate on test manifest: {mpath}")
    actual_sha = verify_manifest_sha256(mpath)
    data = json.loads(mpath.read_text())
    base_root = Path(data.get("cache_root", mpath.parent)).resolve()

    allowed: set[str] = set()
    by_ds: dict[str, set[str]] = defaultdict(set)
    for s_entry in data["shards"]:
        s_dir = Path(s_entry["path"])
        if not s_dir.is_absolute():
            s_dir = base_root / s_dir
        meta = json.loads((s_dir / "meta.json").read_text())
        for c in meta["clips"]:
            rk = str(c["recording_key"])
            ds = str(c["dataset"])
            allowed.add(rk)
            by_ds[ds].add(rk)

    # Collect explicit test-split recording keys from disk (sav_test) & val_blocklist metadata
    test_keys: set[str] = set()
    sav_test_txt = Path(data_root) / "sav" / "sav_test" / "sav_test.txt"
    if sav_test_txt.is_file():
        for ln in sav_test_txt.read_text().splitlines():
            v = ln.strip()
            if v:
                test_keys.add(f"sav:{v}")

    if val_blocklist_path is not None and Path(val_blocklist_path).is_file():
        bl = json.loads(Path(val_blocklist_path).read_text())
        # Any `sav:sav_...` in blocklist NOT in `val_videos.json` may belong to `sav/test`
        for rk in bl.get("recording_keys", ()):
            rk_s = str(rk)
            if rk_s.startswith("sav:") and rk_s not in allowed:
                test_keys.add(rk_s)
            elif ":test:" in rk_s or "/test/" in rk_s:
                test_keys.add(rk_s)

    overlap = allowed & test_keys
    if overlap:
        raise RuntimeError(f"Eval firewall violation: {len(overlap)} val keys overlap test keys: {sorted(overlap)[:5]}")

    return EvalFirewallInfo(
        val_manifest_path=str(mpath),
        val_manifest_sha256=actual_sha,
        allowed_recording_keys=frozenset(allowed),
        test_recording_keys=frozenset(test_keys),
        dataset_video_counts={k: len(v) for k, v in sorted(by_ds.items())},
    )


@dataclass(frozen=True)
class ObjectInferencePrompt:
    """Strictly prompt-only object descriptor passed into `infer_video()`."""

    object_id: int
    prompt_frame_idx: int
    prompt_mask: np.ndarray  # (orig_h, orig_w) bool


@dataclass(frozen=True)
class VideoInferenceInput:
    """Strictly zero-GT-leak inference input: RGB paths + frame-p prompt masks ONLY."""

    dataset: str
    video_id: str
    recording_key: str
    frame_paths: tuple[Path, ...]
    frame_stems: tuple[str, ...]
    orig_hw: tuple[int, int]
    eval_frame_indices: tuple[int, ...]
    fps: float
    objects: tuple[ObjectInferencePrompt, ...]
    allow_multi_object_merge: bool


class VideoGTLoader:
    """Ground-truth mask loader passed EXCLUSIVELY to `score_video()`, NEVER to `infer_video()`."""

    def __init__(
        self,
        *,
        dataset: str,
        video_id: str,
        orig_hw: tuple[int, int],
        palette_paths: Mapping[int, Path] | None = None,
        per_obj_paths: Mapping[int, Mapping[int, Path]] | None = None,
    ) -> None:
        self.dataset = dataset
        self.video_id = video_id
        self.orig_hw = orig_hw
        self._palette_paths = dict(palette_paths) if palette_paths is not None else None
        self._per_obj_paths = (
            {int(oid): dict(fmap) for oid, fmap in per_obj_paths.items()}
            if per_obj_paths is not None
            else None
        )
        self._palette_cache: dict[int, np.ndarray] = {}
        self.read_count: int = 0

    def load_frame_gt(self, frame_idx: int, object_id: int) -> np.ndarray:
        """Return `(orig_h, orig_w)` bool GT mask for `(frame_idx, object_id)`."""
        self.read_count += 1
        if self._palette_paths is not None:
            arr = self._palette_cache.get(frame_idx)
            if arr is None:
                p = self._palette_paths.get(frame_idx)
                if p is None or not p.is_file():
                    return np.zeros(self.orig_hw, dtype=bool)
                arr = load_mask_array(p)
                # Keep palette PNGs cached across multi-object passes of a single video (cleared after score_video)
                if len(self._palette_cache) >= 256:
                    self._palette_cache.clear()
                self._palette_cache[frame_idx] = arr
            return arr == int(object_id)

        assert self._per_obj_paths is not None
        p = self._per_obj_paths.get(int(object_id), {}).get(int(frame_idx))
        if p is None or not p.is_file():
            return np.zeros(self.orig_hw, dtype=bool)
        arr = load_mask_array(p)
        return arr > 0


@dataclass(frozen=True)
class VideoTask:
    """Pairs an isolated `VideoInferenceInput` with a separate `VideoGTLoader`."""

    dataset: str
    video_id: str
    recording_key: str
    n_frames: int
    n_eval_frames: int
    n_objects: int
    object_ids: tuple[int, ...]
    estimated_work: int
    build_inputs: Callable[[], tuple[VideoInferenceInput, VideoGTLoader]]


def _discover_davis2017(
    data_root: Path,
    firewall: EvalFirewallInfo,
    *,
    protocol: Literal["official", "internal"],
) -> list[VideoTask]:
    d_root = data_root / "davis2017" / "DAVIS"
    val_txt = d_root / "ImageSets" / "2017" / "val.txt"
    img_root = d_root / "JPEGImages" / "Full-Resolution"
    ann_root = (
        d_root / "Annotations" / "Full-Resolution"
        if protocol == "official"
        else d_root / "Annotations_unsupervised" / "Full-Resolution"
    )
    vids = [ln.strip() for ln in val_txt.read_text().splitlines() if ln.strip()]
    tasks: list[VideoTask] = []
    for vid in vids:
        rk = f"davis2017:{vid}"
        if rk not in firewall.allowed_recording_keys or rk in firewall.test_recording_keys:
            raise RuntimeError(f"Firewall blocked DAVIS video {rk!r}")
        v_img_dir = img_root / vid
        v_ann_dir = ann_root / vid
        if not v_ann_dir.is_dir():
            v_ann_dir = d_root / "Annotations" / "Full-Resolution" / vid
        jpegs = sorted(v_img_dir.glob("*.jpg"))
        anns = sorted(v_ann_dir.glob("*.png"))
        if not jpegs or len(jpegs) != len(anns):
            raise RuntimeError(f"DAVIS {vid}: jpeg count {len(jpegs)} != ann count {len(anns)}")
        ann0 = load_mask_array(anns[0])
        orig_hw = (int(ann0.shape[0]), int(ann0.shape[1]))
        obj_ids = tuple(sorted(int(x) for x in np.unique(ann0) if int(x) > 0))
        stems = tuple(p.stem for p in jpegs)
        eval_indices = tuple(range(len(jpegs)))

        def _make_builder(
            _vid: str = vid,
            _rk: str = rk,
            _jpegs: tuple[Path, ...] = tuple(jpegs),
            _anns: tuple[Path, ...] = tuple(anns),
            _stems: tuple[str, ...] = stems,
            _hw: tuple[int, int] = orig_hw,
            _oids: tuple[int, ...] = obj_ids,
            _eval_idx: tuple[int, ...] = eval_indices,
        ) -> Callable[[], tuple[VideoInferenceInput, VideoGTLoader]]:
            def _build() -> tuple[VideoInferenceInput, VideoGTLoader]:
                a0 = load_mask_array(_anns[0])
                objs = tuple(
                    ObjectInferencePrompt(
                        object_id=oid,
                        prompt_frame_idx=0,
                        prompt_mask=(a0 == oid),
                    )
                    for oid in _oids
                )
                vin = VideoInferenceInput(
                    dataset="davis2017",
                    video_id=_vid,
                    recording_key=_rk,
                    frame_paths=_jpegs,
                    frame_stems=_stems,
                    orig_hw=_hw,
                    eval_frame_indices=_eval_idx,
                    fps=24.0,
                    objects=objs,
                    allow_multi_object_merge=True,
                )
                gt = VideoGTLoader(
                    dataset="davis2017",
                    video_id=_vid,
                    orig_hw=_hw,
                    palette_paths={i: p for i, p in enumerate(_anns)},
                )
                return vin, gt

            return _build

        tasks.append(
            VideoTask(
                dataset="davis2017",
                video_id=vid,
                recording_key=rk,
                n_frames=len(jpegs),
                n_eval_frames=len(jpegs),
                n_objects=len(obj_ids),
                object_ids=obj_ids,
                estimated_work=max(1, (len(jpegs) - 1) * len(obj_ids)),
                build_inputs=_make_builder(),
            )
        )
    return tasks


def _discover_lvos_v2(data_root: Path, firewall: EvalFirewallInfo) -> list[VideoTask]:
    l_root = data_root / "lvos_v2" / "valid" / "valid"
    meta = json.loads((l_root / "meta.json").read_text())["videos"]
    tasks: list[VideoTask] = []
    for vid in sorted(meta.keys()):
        rk = f"lvos_v2:{vid}"
        if rk not in firewall.allowed_recording_keys or rk in firewall.test_recording_keys:
            raise RuntimeError(f"Firewall blocked LVOS video {rk!r}")
        jpegs = sorted((l_root / "JPEGImages" / vid).glob("*.jpg"))
        ann_dir = l_root / "Annotations" / vid
        if not jpegs:
            raise RuntimeError(f"LVOS {vid}: no JPEGs found")
        stems = tuple(p.stem for p in jpegs)
        stem_to_idx = {s: i for i, s in enumerate(stems)}
        ann_by_idx: dict[int, Path] = {}
        for i, s in enumerate(stems):
            ap = ann_dir / f"{s}.png"
            if ap.is_file():
                ann_by_idx[i] = ap
        with Image.open(jpegs[0]) as im0:
            w0, h0 = im0.size
        orig_hw = (int(h0), int(w0))

        obj_entries: list[tuple[int, int]] = []
        for oid_s, oinfo in sorted(meta[vid]["objects"].items(), key=lambda kv: int(kv[0])):
            oid = int(oid_s)
            start_stem = str(oinfo["frame_range"]["start"])
            if start_stem not in stem_to_idx:
                raise RuntimeError(f"LVOS {vid} obj {oid}: start stem {start_stem!r} not in JPEGs")
            obj_entries.append((oid, stem_to_idx[start_stem]))
        eval_indices = tuple(sorted(ann_by_idx.keys()))
        est_work = sum(max(0, len(jpegs) - 1 - p_idx) for _, p_idx in obj_entries)

        def _make_builder(
            _vid: str = vid,
            _rk: str = rk,
            _jpegs: tuple[Path, ...] = tuple(jpegs),
            _stems: tuple[str, ...] = stems,
            _hw: tuple[int, int] = orig_hw,
            _ann_map: dict[int, Path] = ann_by_idx,
            _obj_entries: tuple[tuple[int, int], ...] = tuple(obj_entries),
            _eval_idx: tuple[int, ...] = eval_indices,
        ) -> Callable[[], tuple[VideoInferenceInput, VideoGTLoader]]:
            def _build() -> tuple[VideoInferenceInput, VideoGTLoader]:
                prompt_cache: dict[int, np.ndarray] = {}
                objs: list[ObjectInferencePrompt] = []
                for oid, p_idx in _obj_entries:
                    arr = prompt_cache.get(p_idx)
                    if arr is None:
                        arr = load_mask_array(_ann_map[p_idx])
                        prompt_cache[p_idx] = arr
                    pm = arr == oid
                    if not np.any(pm):
                        raise RuntimeError(f"LVOS {_vid} obj {oid}: empty prompt mask at frame {p_idx}")
                    objs.append(
                        ObjectInferencePrompt(
                            object_id=oid,
                            prompt_frame_idx=p_idx,
                            prompt_mask=pm,
                        )
                    )
                vin = VideoInferenceInput(
                    dataset="lvos_v2",
                    video_id=_vid,
                    recording_key=_rk,
                    frame_paths=_jpegs,
                    frame_stems=_stems,
                    orig_hw=_hw,
                    eval_frame_indices=_eval_idx,
                    fps=6.0,
                    objects=tuple(objs),
                    allow_multi_object_merge=True,
                )
                gt = VideoGTLoader(
                    dataset="lvos_v2",
                    video_id=_vid,
                    orig_hw=_hw,
                    palette_paths=_ann_map,
                )
                return vin, gt

            return _build

        tasks.append(
            VideoTask(
                dataset="lvos_v2",
                video_id=vid,
                recording_key=rk,
                n_frames=len(jpegs),
                n_eval_frames=len(eval_indices),
                n_objects=len(obj_entries),
                object_ids=tuple(oid for oid, _ in obj_entries),
                estimated_work=max(1, est_work),
                build_inputs=_make_builder(),
            )
        )
    return tasks


def _discover_sav(
    data_root: Path,
    firewall: EvalFirewallInfo,
    *,
    sav_fps: Literal[6, 24] = 6,
) -> list[VideoTask]:
    s_root = data_root / "sav" / "sav_val"
    vids = [ln.strip() for ln in (s_root / "sav_val.txt").read_text().splitlines() if ln.strip()]
    tasks: list[VideoTask] = []
    for vid in vids:
        rk = f"sav:{vid}"
        if rk not in firewall.allowed_recording_keys or rk in firewall.test_recording_keys:
            raise RuntimeError(f"Firewall blocked SA-V video {rk!r}")
        jpeg_dir = s_root / "JPEGImages_24fps" / vid
        ann_vid_dir = s_root / "Annotations_6fps" / vid
        all_jpegs = sorted(jpeg_dir.glob("*.jpg"))
        if not all_jpegs:
            raise RuntimeError(f"SA-V {vid}: no JPEGs in {jpeg_dir}")
        jpeg_by_stem = {p.stem: p for p in all_jpegs}
        obj_dirs = sorted(d for d in ann_vid_dir.iterdir() if d.is_dir())
        if not obj_dirs:
            raise RuntimeError(f"SA-V {vid}: no object annotation dirs in {ann_vid_dir}")

        ann_stems_union: set[str] = set()
        raw_obj_anns: dict[int, dict[str, Path]] = {}
        for odir in obj_dirs:
            oid = int(odir.name)
            omap: dict[str, Path] = {}
            for ap in sorted(odir.glob("*.png")):
                if ap.stem in jpeg_by_stem:
                    omap[ap.stem] = ap
                    ann_stems_union.add(ap.stem)
            if not omap:
                raise RuntimeError(f"SA-V {vid} obj {oid}: no matched annotations")
            raw_obj_anns[oid] = omap

        if sav_fps == 6:
            fed_stems = tuple(sorted(ann_stems_union))
            fed_jpegs = tuple(jpeg_by_stem[s] for s in fed_stems)
            eval_indices = tuple(range(len(fed_stems)))
            fps_val = 6.0
        else:
            fed_jpegs = tuple(all_jpegs)
            fed_stems = tuple(p.stem for p in all_jpegs)
            eval_indices = tuple(i for i, s in enumerate(fed_stems) if s in ann_stems_union)
            fps_val = 24.0

        stem_to_idx = {s: i for i, s in enumerate(fed_stems)}
        with Image.open(fed_jpegs[0]) as im0:
            w0, h0 = im0.size
        orig_hw = (int(h0), int(w0))

        per_obj_idx_paths: dict[int, dict[int, Path]] = {}
        obj_prompt_info: list[tuple[int, int, Path]] = []
        for oid in sorted(raw_obj_anns.keys()):
            idx_map = {stem_to_idx[s]: p for s, p in raw_obj_anns[oid].items() if s in stem_to_idx}
            p_idx = min(idx_map.keys())
            per_obj_idx_paths[oid] = idx_map
            obj_prompt_info.append((oid, p_idx, idx_map[p_idx]))

        est_work = sum(max(0, len(fed_jpegs) - 1 - p_idx) for _, p_idx, _ in obj_prompt_info)

        def _make_builder(
            _vid: str = vid,
            _rk: str = rk,
            _jpegs: tuple[Path, ...] = fed_jpegs,
            _stems: tuple[str, ...] = fed_stems,
            _hw: tuple[int, int] = orig_hw,
            _eval_idx: tuple[int, ...] = eval_indices,
            _fps: float = fps_val,
            _prompt_info: tuple[tuple[int, int, Path], ...] = tuple(obj_prompt_info),
            _per_obj_paths: dict[int, dict[int, Path]] = per_obj_idx_paths,
        ) -> Callable[[], tuple[VideoInferenceInput, VideoGTLoader]]:
            def _build() -> tuple[VideoInferenceInput, VideoGTLoader]:
                objs: list[ObjectInferencePrompt] = []
                for oid, p_idx, p_path in _prompt_info:
                    pm = load_mask_array(p_path) > 0
                    if not np.any(pm):
                        raise RuntimeError(f"SA-V {_vid} obj {oid}: empty prompt mask at {p_path}")
                    objs.append(
                        ObjectInferencePrompt(
                            object_id=oid,
                            prompt_frame_idx=p_idx,
                            prompt_mask=pm,
                        )
                    )
                vin = VideoInferenceInput(
                    dataset="sav",
                    video_id=_vid,
                    recording_key=_rk,
                    frame_paths=_jpegs,
                    frame_stems=_stems,
                    orig_hw=_hw,
                    eval_frame_indices=_eval_idx,
                    fps=_fps,
                    objects=tuple(objs),
                    allow_multi_object_merge=False,  # SA-V objects may overlap; official protocol scores independently
                )
                gt = VideoGTLoader(
                    dataset="sav",
                    video_id=_vid,
                    orig_hw=_hw,
                    per_obj_paths=_per_obj_paths,
                )
                return vin, gt

            return _build

        tasks.append(
            VideoTask(
                dataset="sav",
                video_id=vid,
                recording_key=rk,
                n_frames=len(fed_jpegs),
                n_eval_frames=len(eval_indices),
                n_objects=len(obj_prompt_info),
                object_ids=tuple(oid for oid, _, _ in obj_prompt_info),
                estimated_work=max(1, est_work),
                build_inputs=_make_builder(),
            )
        )
    return tasks


def discover_val_videos(
    datasets: Sequence[str],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    val_manifest_path: Path = DEFAULT_VAL_MANIFEST,
    val_blocklist_path: Path = DEFAULT_VAL_BLOCKLIST,
    protocol: Literal["official", "internal"] = "official",
    sav_fps: Literal[6, 24] = 6,
) -> tuple[list[VideoTask], EvalFirewallInfo]:
    """Discover full-length validation videos after enforcing the SHA-256 zero-leak firewall."""
    firewall = verify_eval_firewall(
        val_manifest_path=val_manifest_path,
        val_blocklist_path=val_blocklist_path,
        data_root=data_root,
    )
    tasks: list[VideoTask] = []
    seen_ds: set[str] = set()
    for ds in datasets:
        ds_k = ds.strip().lower()
        if not ds_k or ds_k in seen_ds:
            continue
        seen_ds.add(ds_k)
        if ds_k == "davis2017":
            tasks.extend(_discover_davis2017(data_root, firewall, protocol=protocol))
        elif ds_k == "lvos_v2":
            tasks.extend(_discover_lvos_v2(data_root, firewall))
        elif ds_k == "sav":
            tasks.extend(_discover_sav(data_root, firewall, sav_fps=sav_fps))
        else:
            raise ValueError(f"Unsupported dataset {ds!r}; expected subset of {ALL_DATASETS}")
    return tasks, firewall


def partition_tasks_lpt(tasks: Sequence[VideoTask], shard_idx: int, num_shards: int) -> list[VideoTask]:
    """Deterministic LPT bin-packing across `num_shards` so 8 GPUs finish evenly (~same wall-clock)."""
    if num_shards <= 1:
        return list(tasks)
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard {shard_idx}/{num_shards}")
    ordered = sorted(tasks, key=lambda t: (-int(t.estimated_work), t.dataset, t.video_id))
    loads = [0] * num_shards
    buckets: list[list[VideoTask]] = [[] for _ in range(num_shards)]
    for t in ordered:
        best = min(range(num_shards), key=lambda r: (loads[r], r))
        buckets[best].append(t)
        loads[best] += int(t.estimated_work)
    return sorted(buckets[shard_idx], key=lambda t: (t.dataset, t.video_id))


# =============================================================================
# 3. Strict Checkpoint Loading (`weights_only=True`, `strict=True`, EMA-safe)
# =============================================================================


def load_streaming_model(
    ckpt_path: str | Path,
    *,
    which: Literal["ema", "raw"] = "ema",
    device: torch.device | str = "cpu",
    hyena_backend: Literal["auto", "triton", "pytorch"] = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load VOS model checkpoint strictly (`weights_only=True`, `strict=True`, no silent EMA fallback)."""
    from second_opt.vos.models import VOSModelConfig, build_vos_model

    p = Path(ckpt_path).resolve()
    ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    sd = load_checkpoint_state_dict(ck, which=which)

    preset = ck.get("model_preset")
    raw_cfg = ck.get("model_config")
    valid_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}

    if preset is None and isinstance(raw_cfg, Mapping):
        preset = raw_cfg.get("preset_name")
    if not preset:
        raise KeyError(f"Checkpoint {p} missing 'model_preset' / 'model_config.preset_name'")

    overrides: dict[str, Any] = {}
    if isinstance(raw_cfg, Mapping):
        for k, v in raw_cfg.items():
            if k in valid_fields and k not in ("preset_name", "hyena_backend", "grad_checkpoint"):
                overrides[k] = v

    model = build_vos_model(
        str(preset),
        hyena_backend=hyena_backend,
        grad_checkpoint=False,
        **overrides,
    )
    model.load_state_dict(sd, strict=True)
    dev = torch.device(device)
    model = model.to(device=dev)
    model.eval()
    if dev.type == "cuda":
        with torch.no_grad():
            for mod in model.modules():
                refresh = getattr(mod, "refresh_bf16_shadows_from_weights", None)
                if callable(refresh):
                    refresh()
    model_cfg = getattr(model, "config", None) or getattr(model, "cfg", None)
    ckpt_rgb_norm = str(
        ck.get("rgb_norm")
        or (raw_cfg.get("rgb_norm") if isinstance(raw_cfg, Mapping) else None)
        or "imagenet"
    ).strip().lower()
    meta = {
        "ckpt_path": str(p),
        "which": which,
        "model_preset": str(preset),
        "step": ck.get("step"),
        "best_ema_decay": ck.get("best_ema_decay"),
        "img_size": int(getattr(model_cfg, "img_size", 512)),
        "train_t_len": int(getattr(model_cfg, "t_len", 8)),
        "ckpt_rgb_norm": ckpt_rgb_norm,
    }
    return model, meta


# =============================================================================
# 4. Unified `StreamingVOSAdapter` Interface & Mode A Sliding-Window Engine
# =============================================================================


@dataclass(frozen=True)
class PastFrameRecord:
    """One past frame stored causally by `SlidingWindowStreamingAdapter` (`s < t`)."""

    frame_idx: int             # Original video frame index
    fed_pos: int               # 1-based fed frame index after prompt (`p` is 0)
    frame_u8: torch.Tensor     # (3, H_in, W_in) uint8 on CPU (RGB-only memory)
    q_score: float             # Deterministic causal quality `q_s >= 0`
    occ_prob: float
    pred_area_in: int


def _evenly_spread_indices(n_items: int, cap: int) -> list[int]:
    if cap <= 0 or n_items <= 0:
        return []
    if n_items <= cap:
        return list(range(n_items))
    if cap == 1:
        return [n_items - 1]
    raw = np.linspace(0, n_items - 1, cap)
    chosen: list[int] = []
    used: set[int] = set()
    for val in raw:
        idx = max(0, min(n_items - 1, int(round(float(val)))))
        if idx not in used:
            used.add(idx)
            chosen.append(idx)
    return sorted(chosen)


def _select_two_timescale_indices(
    history: Sequence[PastFrameRecord],
    *,
    cap: int,
    mem_min_gap: int = 4,
    mem_num_key: int = 0,
) -> list[int]:
    """Wave-28 P2 Anchor-Pinned 2-Timescale causal eviction state machine (`mem_policy.py` port).

    Splits `cap` historical slots (in addition to permanent slot-0 `t_prompt`) into:
      - `slots[:m_key]`: pinned top-quality spaced keyframes (`>= min_gap`, occlusion-proof).
      - `slots[m_key:]`: continuous recent sliding window (`cap - m_key` slots; never evicted early).
    When the oldest sliding slot `slots[m_key]` exits, it is promoted into `slots[:m_key]` iff it
    beats the closest crowded keyframe (`gap < eff_gap`) or the weakest well-spaced keyframe
    (with bounded `0.05 * (1 - exp(-age / 32))` freshness decay). Strictly causal & ascending.
    """
    n_hist = len(history)
    if cap <= 0 or n_hist == 0:
        return []
    if n_hist <= cap:
        return list(range(n_hist))
    if cap == 1:
        return [n_hist - 1]

    default_m_key = max(2, int(round(0.4 * cap)))
    m_key = int(mem_num_key) if int(mem_num_key) > 0 else default_m_key
    m_key = min(max(m_key, 1), cap - 1)
    eff_gap = max(1, int(mem_min_gap))

    slots: list[int] = list(range(cap))
    for t_idx in range(cap, n_hist):
        cand_hidx = slots[m_key]
        cand_step = int(history[cand_hidx].fed_pos)
        cand_qual = float(history[cand_hidx].q_score)

        closest_i = 0
        min_gap_found = max(0, cand_step - int(history[slots[0]].fed_pos))
        worst_i = 0
        worst_eff_q = float(history[slots[0]].q_score) - 0.05 * (1.0 - math.exp(-float(min_gap_found) / 32.0))

        for i in range(1, m_key):
            gap_i = max(0, cand_step - int(history[slots[i]].fed_pos))
            if gap_i < min_gap_found:
                min_gap_found = gap_i
                closest_i = i
            eff_q_i = float(history[slots[i]].q_score) - 0.05 * (1.0 - math.exp(-float(gap_i) / 32.0))
            if eff_q_i < worst_eff_q - 1e-15:
                worst_eff_q = eff_q_i
                worst_i = i

        if min_gap_found < eff_gap:
            do_promote = cand_qual > float(history[slots[closest_i]].q_score) + 1e-12
            evict_pos = closest_i if do_promote else m_key
        else:
            do_promote = cand_qual > worst_eff_q + 1e-12
            evict_pos = worst_i if do_promote else m_key

        del slots[evict_pos]
        slots.append(t_idx)
    return slots


def select_memory_indices(
    history: Sequence[PastFrameRecord],
    *,
    max_mem: int,
    mem_recent: int = 2,
    mem_min_gap: int = 4,
    policy: Literal["quality", "spread", "recent2", "spread_r1", "recent_fifo", "two_timescale"] = "quality",
    mem_num_key: int = 0,
) -> list[int]:
    """Deterministic, strictly causal selection of past indices into `history`.

    - Never duplicates frames; returns `<= max_mem` indices in strictly ascending time order.
    - When `len(history) <= max_mem`, returns all past frames `0 .. len(history) - 1`.
    - Policies:
        * `quality` (default): `r = mem_recent` most recent + remaining slots by highest `q_score`
          (ties toward recency) subject to `|fed_pos_a - fed_pos_b| >= mem_min_gap`.
        * `spread`: evenly spaced across `0 .. n_hist - 1` (no forced adjacent frames).
        * `recent2`: `r = mem_recent` most recent + remaining slots evenly spaced across older frames.
        * `spread_r1`: `1` most recent + remaining slots evenly spaced across older frames.
        * `recent_fifo`: pure last `max_mem` most recent frames `[n_hist - cap .. n_hist - 1]`.
        * `two_timescale`: W28-P2 anchor-pinned 2-timescale (`m_key` quality keyframes + `cap - m_key` sliding).
    """
    n_hist = len(history)
    cap = max(0, int(max_mem))
    if cap == 0 or n_hist == 0:
        return []
    if n_hist <= cap:
        return list(range(n_hist))

    if policy == "spread":
        return _evenly_spread_indices(n_hist, cap)

    if policy == "recent_fifo":
        return list(range(n_hist - cap, n_hist))

    if policy == "two_timescale":
        return _select_two_timescale_indices(
            history,
            cap=cap,
            mem_min_gap=mem_min_gap,
            mem_num_key=mem_num_key,
        )

    if policy in ("recent2", "spread_r1"):
        r = 1 if policy == "spread_r1" else max(0, min(int(mem_recent), cap, n_hist))
        r = min(r, cap, n_hist)
        recent_ids = list(range(n_hist - r, n_hist)) if r > 0 else []
        rem = cap - len(recent_ids)
        older_ids = _evenly_spread_indices(n_hist - r, rem) if rem > 0 else []
        return sorted(older_ids + recent_ids)

    if policy != "quality":
        raise ValueError(f"Unsupported mem_policy={policy!r}; expected one of {MEM_POLICIES}")

    r = max(0, min(int(mem_recent), cap, n_hist))
    chosen: list[int] = list(range(n_hist - r, n_hist)) if r > 0 else []
    min_gap = max(1, int(mem_min_gap))
    if len(chosen) < cap:
        older_end = n_hist - r
        candidates = list(range(older_end))
        # Sort by highest q_score, tie-break toward more recent frame (`-fed_pos`)
        candidates.sort(key=lambda idx: (-float(history[idx].q_score), -int(history[idx].fed_pos)))
        for cand in candidates:
            if len(chosen) >= cap:
                break
            c_pos = int(history[cand].fed_pos)
            if all(abs(c_pos - int(history[sel].fed_pos)) >= min_gap for sel in chosen):
                chosen.append(cand)
    chosen.sort()
    return chosen


def compute_frame_quality(
    mask_logit_in: torch.Tensor,
    occ_logit: float,
    prompt_area_in: int,
    *,
    pred_iou: float | None = None,
    quality_source: Literal["fg_conf", "pred_iou"] = "fg_conf",
) -> tuple[float, float, int]:
    """Compute causal frame quality `q_s` (`docs/streaming_full_video_eval_design.md` §3.3).

    Returns `(q_score, occ_prob, pred_area_in)`.
    """
    occ_prob = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(occ_logit))))))
    prob = torch.sigmoid(mask_logit_in.float())
    fg = prob >= 0.5
    area = int(fg.sum().item())
    if area < 4:
        return 0.0, occ_prob, area
    if prompt_area_in > 0:
        if area < 0.25 * prompt_area_in or area > 4.0 * prompt_area_in:
            return 0.0, occ_prob, area
    if quality_source == "pred_iou" and pred_iou is not None and math.isfinite(pred_iou):
        conf = max(0.0, min(1.0, float(pred_iou)))
    else:
        conf = float(prob[fg].mean().item())
    return float(occ_prob * conf), occ_prob, area


def compute_causal_pair_corr(prev_frame_u8: torch.Tensor, cur_frame_u8: torch.Tensor) -> float:
    """Mean-centered Pearson correlation in `[-1, 1]` between two `(3, H, W)` uint8 frames (strictly causal)."""
    a = prev_frame_u8.to(dtype=torch.float64).reshape(-1)
    b = cur_frame_u8.to(dtype=torch.float64).reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(torch.linalg.vector_norm(a).item() * torch.linalg.vector_norm(b).item())
    if denom <= 1e-12:
        return 1.0 if float(torch.linalg.vector_norm(a - b).item()) <= 1e-12 else 0.0
    return max(-1.0, min(1.0, float(torch.dot(a, b).item() / denom)))


@dataclass
class OnlineHMMv3bState:
    """O(1)-memory strictly causal online implementation of `eval_v4.hmm_filter_occ_v3b` + gate."""

    p_prev: float = 1.0
    gamma: float = 0.35
    threshold: float = 0.5
    reapp_prev_thresh: float = 0.45
    reapp_occ_hi: float = 0.52
    reapp_occ_lo: float = 0.40
    reapp_peak: float = 0.72
    reapp_min_area: float = 16.0
    reapp_prior_floor: float = 0.50
    peak_protect: float = 0.78

    def step(
        self,
        occ_logit: float,
        mask_logit_in: torch.Tensor,
        c_adj: float,
    ) -> tuple[float, float, bool]:
        """Advance HMM by 1 causal step; returns `(p_hmm, knee_scale, is_hard_empty)`."""
        e_t = max(1e-5, min(1.0 - 1e-5, 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(occ_logit)))))))
        p_in = torch.sigmoid(mask_logit_in.float())
        k_pk = min(16, max(1, int(p_in.numel())))
        p_peak = float(p_in.reshape(-1).topk(k_pk).values.mean().item())
        fg_area = float((p_in >= 0.5).sum().item())

        u = max(0.0, min(1.0, (float(c_adj) - 0.55) / 0.35))
        stay_vis = 0.50 + 0.38 * u
        stay_abs = 0.50 + 0.25 * u
        prior_v = self.p_prev * stay_vis + (1.0 - self.p_prev) * (1.0 - stay_abs)

        evidence = (e_t >= self.reapp_occ_hi) or (
            e_t >= self.reapp_occ_lo and p_peak >= self.reapp_peak and fg_area >= self.reapp_min_area
        )
        is_reapp = (self.p_prev < self.reapp_prev_thresh) and evidence
        if is_reapp:
            prior_v = max(prior_v, self.reapp_prior_floor)

        num = prior_v * e_t
        den = max(1e-12, num + (1.0 - prior_v) * (1.0 - e_t))
        p_hmm = max(0.0, min(1.0, num / den))
        self.p_prev = p_hmm

        is_jump = u < 0.55
        tau_vis = (0.85 - 0.15 * u) if is_jump else 0.70
        tau_hard = 0.52 - 0.14 * u
        empty_v2 = is_jump and ((p_hmm < tau_hard) or (p_hmm < 0.58 and p_peak < 0.82))
        is_empty = empty_v2 and (not is_reapp) and (not (p_peak >= self.peak_protect))
        knee = (max(0.0, min(1.0, p_hmm / max(1e-6, tau_vis)))) ** self.gamma
        return p_hmm, float(knee), bool(is_empty)


class StreamingVOSAdapter(Protocol):
    """Unified streaming adapter interface (`docs/gen11_sota_scaling_and_longvideo_plan.md` §3.1)."""

    def reset(self, frame_p_u8: torch.Tensor, prompt_mask_p_f32: torch.Tensor, prompt_frame_idx: int) -> None: ...

    def step_strict(
        self, frame_t_u8: torch.Tensor, frame_idx: int
    ) -> tuple[torch.Tensor, float, dict[str, Any]]: ...

    def step_chunk(
        self, frames_chunk_u8: Sequence[torch.Tensor], frame_indices: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]: ...


def _fuse_hflip_conf_clamped(
    z1: torch.Tensor,
    z2_unflipped: torch.Tensor,
    *,
    clamp_val: float = 5.0,
    conf_beta: float = 2.0,
) -> torch.Tensor:
    """Gen 9 Eval-v3 confidence-weighted clamped-logit H-flip TTA fusion."""
    z1f = z1.float()
    z2f = z2_unflipped.float()
    z1c = z1f.clamp(min=-clamp_val, max=clamp_val)
    z2c = z2f.clamp(min=-clamp_val, max=clamp_val)
    w1 = 1.0 + conf_beta * (torch.sigmoid(z1f) - 0.5).abs()
    w2 = 1.0 + conf_beta * (torch.sigmoid(z2f) - 0.5).abs()
    return (w1 * z1c + w2 * z2c) / (w1 + w2).clamp_min(1e-6)


@dataclass(frozen=True)
class SlidingWindowConfig:
    window_size: int = 8
    mem_recent: int = 2
    mem_min_gap: int = 4
    mem_policy: Literal["quality", "spread", "recent2", "spread_r1", "recent_fifo", "two_timescale"] = "quality"
    mem_num_key: int = 0
    quality_source: Literal["fg_conf", "pred_iou"] = "fg_conf"
    img_size: int = 512
    tta: Literal["none", "hflip", "ms640", "hflip_ms640"] = "none"
    tta_fusion: Literal["mean", "conf_clamped"] = "mean"
    ms640_weight: float = 0.5
    dtype: str = "bfloat16"
    imagenet_norm: bool = True
    rgb_norm: Literal["imagenet", "minus1_1", "none"] = "imagenet"


class SlidingWindowStreamingAdapter:
    """Mode A Day-1 sliding-window adapter for live Gen 9B / Gen 10B checkpoints (`W=8` or `W=16`).

    Window layout (strictly increasing time order, pinned slot-0 GT prompt, RGB-only memory):
        `[frame_p (slot 0, prompt mask), M(t) (|M| <= W - 1 - N), new_frames (N)]`
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: SlidingWindowConfig,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device)
        self._amp_dtype = torch.bfloat16 if (cfg.dtype == "bfloat16" and self.device.type == "cuda") else torch.float32
        self._use_amp = bool(self.device.type == "cuda" and self._amp_dtype == torch.bfloat16)
        self._rgb_norm_mode = "none" if (not cfg.imagenet_norm or cfg.rgb_norm == "none") else str(cfg.rgb_norm)
        if self._rgb_norm_mode == "minus1_1":
            m_vals = (0.5, 0.5, 0.5)
            is_vals = (2.0, 2.0, 2.0)
        else:
            m_vals = (0.485, 0.456, 0.406)
            is_vals = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)
        self._im_mean = torch.tensor(m_vals, device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        self._im_inv_std = torch.tensor(is_vals, device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)

        self._prompt_frame_u8: torch.Tensor | None = None
        self._prompt_mask_f32: torch.Tensor | None = None
        self._prompt_frame_idx: int = 0
        self._prompt_area_in: int = 0
        self._history: list[PastFrameRecord] = []
        self._fed_counter: int = 0

    def reset(
        self,
        frame_p_u8: torch.Tensor,
        prompt_mask_p_f32: torch.Tensor,
        prompt_frame_idx: int = 0,
    ) -> None:
        self._prompt_frame_u8 = frame_p_u8.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        pm = prompt_mask_p_f32.detach().to(device="cpu", dtype=torch.float32)
        if pm.ndim == 2:
            pm = pm.unsqueeze(0)
        self._prompt_mask_f32 = (pm > 0.5).to(dtype=torch.float32).contiguous()
        self._prompt_frame_idx = int(prompt_frame_idx)
        self._prompt_area_in = int((self._prompt_mask_f32 > 0.5).sum().item())
        self._history = []
        self._fed_counter = 0

    def _run_model_batch(
        self,
        frames_btchw: torch.Tensor,  # (B, T', 3, H, W) float32 on device
        prompt_b1hw: torch.Tensor,   # (B, 1, H, W) float32 on device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Execute one batched model forward returning `(mask_logits [B, T', H, W], occ_logits [B, T'], pred_iou [B, T'] | None)`."""
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp
        ):
            out = self.model(frames_btchw, prompt_b1hw, return_aux=False)
        ml = out["mask_logits"][:, :, 0].float()  # (B, T', H, W)
        ol_raw = out.get("occ_logits")
        if ol_raw is None:
            ol = torch.full((ml.shape[0], ml.shape[1]), 6.0, device=ml.device, dtype=torch.float32)
        elif ol_raw.ndim == 3:
            ol = ol_raw[:, :, 0].float()
        else:
            ol = ol_raw.float()
        piou_raw = out.get("pred_iou")
        if piou_raw is None and isinstance(out.get("mem_quality"), Mapping):
            piou_raw = out["mem_quality"].get("pred_iou")
        piou: torch.Tensor | None = None
        if isinstance(piou_raw, torch.Tensor):
            piou = piou_raw[:, :, 0].float() if piou_raw.ndim == 3 else piou_raw.float()
        return ml, ol, piou

    def _forward_windows_tta_batch(
        self,
        windows_u8: Sequence[list[torch.Tensor]],  # B lists of T' (3, H_in, W_in) uint8
        prompts_f32: Sequence[torch.Tensor],       # B tensors of (1, H_in, W_in) float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run batched TTA forward across `B` independent object windows sharing identical `T'`."""
        h_in = int(self.cfg.img_size)
        bsz = len(windows_u8)
        frames = (
            torch.stack([torch.stack(w, dim=0) for w in windows_u8], dim=0)
            .to(device=self.device, dtype=torch.float32, non_blocking=self.device.type == "cuda")
            .mul_(1.0 / 255.0)
        )
        if self._rgb_norm_mode != "none":
            frames.sub_(self._im_mean).mul_(self._im_inv_std)
        prompt = torch.stack(list(prompts_f32), dim=0).to(
            device=self.device, dtype=torch.float32, non_blocking=self.device.type == "cuda"
        )

        ml_512, ol_512, piou_512 = self._run_model_batch(frames, prompt)
        use_conf = (self.cfg.tta_fusion == "conf_clamped")
        w_ms = max(0.0, min(1.0, float(self.cfg.ms640_weight)))

        if not use_conf and abs(w_ms - 0.5) < 1e-12:
            ml_acc, ol_acc, piou_acc = ml_512, ol_512, piou_512
            n_views = 1
            n_piou = 1 if piou_acc is not None else 0

            if self.cfg.tta in ("hflip", "hflip_ms640"):
                ml_f, ol_f, piou_f = self._run_model_batch(frames.flip(-1), prompt.flip(-1))
                ml_acc = ml_acc + ml_f.flip(-1)
                ol_acc = ol_acc + ol_f
                n_views += 1
                if piou_f is not None:
                    piou_acc = piou_f if piou_acc is None else (piou_acc + piou_f)
                    n_piou += 1

            if self.cfg.tta in ("ms640", "hflip_ms640"):
                sz640 = 640
                t_len = int(frames.shape[1])
                fr_640 = F.interpolate(
                    frames.reshape(bsz * t_len, 3, h_in, h_in),
                    size=(sz640, sz640),
                    mode="bilinear",
                    align_corners=False,
                ).reshape(bsz, t_len, 3, sz640, sz640)
                pm_640 = (
                    F.interpolate(prompt, size=(sz640, sz640), mode="nearest") > 0.5
                ).to(dtype=torch.float32)

                ml_640, ol_640, piou_640 = self._run_model_batch(fr_640, pm_640)
                ml_640_r = F.interpolate(
                    ml_640.reshape(bsz * t_len, 1, sz640, sz640), size=(h_in, h_in), mode="bilinear", align_corners=False
                ).reshape(bsz, t_len, h_in, h_in)
                ml_acc = ml_acc + ml_640_r
                ol_acc = ol_acc + ol_640
                n_views += 1
                if piou_640 is not None:
                    piou_acc = piou_640 if piou_acc is None else (piou_acc + piou_640)
                    n_piou += 1

                if self.cfg.tta == "hflip_ms640":
                    ml_640f, ol_640f, piou_640f = self._run_model_batch(fr_640.flip(-1), pm_640.flip(-1))
                    ml_640f_r = F.interpolate(
                        ml_640f.flip(-1).reshape(bsz * t_len, 1, sz640, sz640),
                        size=(h_in, h_in),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(bsz, t_len, h_in, h_in)
                    ml_acc = ml_acc + ml_640f_r
                    ol_acc = ol_acc + ol_640f
                    n_views += 1
                    if piou_640f is not None:
                        piou_acc = piou_640f if piou_acc is None else (piou_acc + piou_640f)
                        n_piou += 1

            ml_avg = ml_acc * (1.0 / float(n_views))
            ol_avg = ol_acc * (1.0 / float(n_views))
            piou_avg = (piou_acc * (1.0 / float(n_piou))) if (piou_acc is not None and n_piou > 0) else None
            return ml_avg, ol_avg, piou_avg

        # Scale-aware fusion (`conf_clamped` within each scale + weighted `(1 - w_ms) * 512 + w_ms * 640`)
        if self.cfg.tta in ("hflip", "hflip_ms640"):
            ml_f, ol_f, piou_f = self._run_model_batch(frames.flip(-1), prompt.flip(-1))
            ml_512 = _fuse_hflip_conf_clamped(ml_512, ml_f.flip(-1)) if use_conf else 0.5 * (ml_512 + ml_f.flip(-1))
            ol_512 = 0.5 * (ol_512 + ol_f)
            if piou_512 is not None and piou_f is not None:
                piou_512 = 0.5 * (piou_512 + piou_f)
            elif piou_f is not None:
                piou_512 = piou_f

        if self.cfg.tta in ("ms640", "hflip_ms640"):
            sz640 = 640
            t_len = int(frames.shape[1])
            fr_640 = F.interpolate(
                frames.reshape(bsz * t_len, 3, h_in, h_in),
                size=(sz640, sz640),
                mode="bilinear",
                align_corners=False,
            ).reshape(bsz, t_len, 3, sz640, sz640)
            pm_640 = (
                F.interpolate(prompt, size=(sz640, sz640), mode="nearest") > 0.5
            ).to(dtype=torch.float32)

            ml_640, ol_640, piou_640 = self._run_model_batch(fr_640, pm_640)
            if self.cfg.tta == "hflip_ms640":
                ml_640f, ol_640f, piou_640f = self._run_model_batch(fr_640.flip(-1), pm_640.flip(-1))
                ml_640 = _fuse_hflip_conf_clamped(ml_640, ml_640f.flip(-1)) if use_conf else 0.5 * (ml_640 + ml_640f.flip(-1))
                ol_640 = 0.5 * (ol_640 + ol_640f)
                if piou_640 is not None and piou_640f is not None:
                    piou_640 = 0.5 * (piou_640 + piou_640f)
                elif piou_640f is not None:
                    piou_640 = piou_640f

            ml_640_r = F.interpolate(
                ml_640.reshape(bsz * t_len, 1, sz640, sz640),
                size=(h_in, h_in),
                mode="bilinear",
                align_corners=False,
            ).reshape(bsz, t_len, h_in, h_in)
            ml_512 = (1.0 - w_ms) * ml_512 + w_ms * ml_640_r
            ol_512 = (1.0 - w_ms) * ol_512 + w_ms * ol_640
            if piou_512 is not None and piou_640 is not None:
                piou_512 = (1.0 - w_ms) * piou_512 + w_ms * piou_640
            elif piou_640 is not None:
                piou_512 = piou_640

        return ml_512, ol_512, piou_512

    def _prepare_window(
        self, frames_chunk_u8: Sequence[torch.Tensor], frame_indices: Sequence[int]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
        assert self._prompt_frame_u8 is not None, "Adapter must be reset() before stepping"
        n_new = len(frames_chunk_u8)
        if n_new == 0:
            raise ValueError("frames_chunk_u8 must be non-empty")
        if len(frame_indices) != n_new:
            raise ValueError("frame_indices length must match frames_chunk_u8")
        if 1 + n_new > self.cfg.window_size:
            raise ValueError(f"Chunk size N={n_new} too large for window_size W={self.cfg.window_size}")
        max_mem = self.cfg.window_size - 1 - n_new
        mem_sel = select_memory_indices(
            self._history,
            max_mem=max_mem,
            mem_recent=self.cfg.mem_recent,
            mem_min_gap=self.cfg.mem_min_gap,
            policy=self.cfg.mem_policy,
            mem_num_key=self.cfg.mem_num_key,
        )
        mem_frame_ids = [self._history[i].frame_idx for i in mem_sel]
        window_frames: list[torch.Tensor] = [self._prompt_frame_u8]
        for idx in mem_sel:
            window_frames.append(self._history[idx].frame_u8)
        cpu_chunk = [f.detach().to(device="cpu", dtype=torch.uint8).contiguous() for f in frames_chunk_u8]
        window_frames.extend(cpu_chunk)
        return window_frames, cpu_chunk, mem_frame_ids

    def _commit_chunk_outputs(
        self,
        cpu_chunk: Sequence[torch.Tensor],
        frame_indices: Sequence[int],
        mem_frame_ids: list[int],
        window_len: int,
        ml_new: torch.Tensor,         # (N, H_in, W_in) float32 (on device or cpu)
        ol_new: torch.Tensor,         # (N,) float32
        piou_new: torch.Tensor | None,
    ) -> list[dict[str, Any]]:
        n_new = len(cpu_chunk)
        ol_cpu = ol_new.detach().cpu()
        piou_cpu = piou_new.detach().cpu() if piou_new is not None else None
        infos: list[dict[str, Any]] = []
        for k in range(n_new):
            self._fed_counter += 1
            f_idx = int(frame_indices[k])
            occ_l = float(ol_cpu[k].item())
            p_iou = float(piou_cpu[k].item()) if piou_cpu is not None else None
            q_s, occ_p, area_in = compute_frame_quality(
                ml_new[k],
                occ_l,
                self._prompt_area_in,
                pred_iou=p_iou,
                quality_source=self.cfg.quality_source,
            )
            self._history.append(
                PastFrameRecord(
                    frame_idx=f_idx,
                    fed_pos=self._fed_counter,
                    frame_u8=cpu_chunk[k],
                    q_score=q_s,
                    occ_prob=occ_p,
                    pred_area_in=area_in,
                )
            )
            infos.append(
                {
                    "q_score": q_s,
                    "occ_prob": occ_p,
                    "pred_iou": p_iou,
                    "pred_area_in": area_in,
                    "window_len": int(window_len),
                    "mem_indices": list(mem_frame_ids),
                }
            )
        return infos

    def step_chunk(
        self,
        frames_chunk_u8: Sequence[torch.Tensor],
        frame_indices: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        """Predict `N = len(frames_chunk_u8)` new frames using pinned prompt + selected past memory `M(t)`."""
        assert self._prompt_mask_f32 is not None
        window_frames, cpu_chunk, mem_frame_ids = self._prepare_window(frames_chunk_u8, frame_indices)
        n_new = len(cpu_chunk)
        ml_all, ol_all, piou_all = self._forward_windows_tta_batch([window_frames], [self._prompt_mask_f32])
        ml_new = ml_all[0, -n_new:].detach()
        ol_new = ol_all[0, -n_new:].detach()
        piou_new = piou_all[0, -n_new:].detach() if piou_all is not None else None
        infos = self._commit_chunk_outputs(
            cpu_chunk, frame_indices, mem_frame_ids, len(window_frames), ml_new, ol_new, piou_new
        )
        return ml_new.cpu(), ol_new.cpu(), infos

    @staticmethod
    def step_chunk_group(
        items: Sequence[tuple["SlidingWindowStreamingAdapter", Sequence[torch.Tensor], Sequence[int]]],
    ) -> list[tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]]:
        """Run multiple independent object adapters with identical window length in ONE batched GPU forward!"""
        if not items:
            return []
        prepared = [ad._prepare_window(fr, fi) for ad, fr, fi in items]
        windows = [p[0] for p in prepared]
        prompts = [ad._prompt_mask_f32 for ad, _, _ in items]
        assert all(p is not None for p in prompts)
        lead = items[0][0]
        ml_b, ol_b, piou_b = lead._forward_windows_tta_batch(windows, prompts)  # type: ignore[arg-type]
        results: list[tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]] = []
        for bi, ((ad, _fr, fi), (win, cpu_ch, mem_ids)) in enumerate(zip(items, prepared)):
            n_new = len(cpu_ch)
            ml_new = ml_b[bi, -n_new:].detach()
            ol_new = ol_b[bi, -n_new:].detach()
            piou_new = piou_b[bi, -n_new:].detach() if piou_b is not None else None
            infos = ad._commit_chunk_outputs(cpu_ch, fi, mem_ids, len(win), ml_new, ol_new, piou_new)
            results.append((ml_new, ol_new.cpu(), infos))
        return results

    def step_strict(
        self, frame_t_u8: torch.Tensor, frame_idx: int
    ) -> tuple[torch.Tensor, float, dict[str, Any]]:
        """Strictly causal `N=1` step seeing ONLY `[frame_p, M(t) (< t), frame_t]`."""
        ml, ol, infos = self.step_chunk([frame_t_u8], [int(frame_idx)])
        return ml[0], float(ol[0].item()), infos[0]


# =============================================================================
# 5. Multi-Object Merging & Isolated `infer_video()` (Zero GT Access!)
# =============================================================================


def merge_object_probs_palette(
    obj_probs: Mapping[int, np.ndarray],
    *,
    threshold: float = 0.5,
) -> np.ndarray:
    """Merge per-object `(H, W)` probability maps into official DAVIS/LVOS palette mask (`uint8`).

    Per pixel: `label = argmax_k p_k` if `max_k p_k >= threshold` else `0` (background).
    Ties break deterministically by lowest `object_id`.
    """
    if not obj_probs:
        raise ValueError("obj_probs must be non-empty")
    oids = sorted(obj_probs.keys())
    first = obj_probs[oids[0]]
    hw = first.shape
    best_p = np.full(hw, -1.0, dtype=np.float32)
    palette = np.zeros(hw, dtype=np.uint8)
    for oid in oids:
        p = np.asarray(obj_probs[oid], dtype=np.float32)
        better = (p >= float(threshold)) & (p > best_p)
        best_p = np.where(better, p, best_p)
        palette = np.where(better, np.uint8(oid), palette)
    return palette


@dataclass
class FramePredMeta:
    occ_prob: float
    q_score: float
    pred_iou: float | None
    window_len: int
    mem_indices: list[int]
    hmm_v3b_p: float | None = None


@dataclass
class VideoInferenceResult:
    """Compact inference output produced exclusively by `infer_video()` (bitpacked masks)."""

    dataset: str
    video_id: str
    recording_key: str
    orig_hw: tuple[int, int]
    frame_stems: tuple[str, ...]
    eval_frame_indices: tuple[int, ...]
    fps: float
    allow_multi_object_merge: bool
    object_prompts: dict[int, int]                              # oid -> prompt_frame_idx
    # Compact bitpacked binary masks ONLY for scored frames `t in eval_frame_indices` & `t > prompt_frame_idx`
    indep_masks_packed: dict[int, dict[int, np.ndarray]]        # oid -> {frame_idx: packed_u8}
    merged_masks_packed: dict[int, dict[int, np.ndarray]] | None
    hmm_indep_masks_packed: dict[int, dict[int, np.ndarray]] | None
    hmm_merged_masks_packed: dict[int, dict[int, np.ndarray]] | None
    frame_meta: dict[int, dict[int, FramePredMeta]]             # oid -> {frame_idx: meta}
    wall_s: float
    n_forwards: int


class _StreamingVideoRunner:
    """Strictly GT-isolated online streaming state for a single video (supports single or cross-video batching)."""

    def __init__(
        self,
        video_input: VideoInferenceInput,
        adapter_factory: Callable[[], StreamingVOSAdapter],
        *,
        mode: Literal["strict", "chunk4"] = "strict",
        img_size: int = 512,
        enable_hmm_v3b: bool = False,
        save_png_dir: Path | None = None,
        io_workers: int = 8,
    ) -> None:
        self.t0 = time.perf_counter()
        self.video_input = video_input
        self.adapter_factory = adapter_factory
        self.mode = mode
        self.img_size = int(img_size)
        self.enable_hmm_v3b = bool(enable_hmm_v3b)
        self.save_png_dir = save_png_dir

        self.orig_h, self.orig_w = video_input.orig_hw
        self.n_frames = len(video_input.frame_paths)
        self.eval_set = set(video_input.eval_frame_indices)
        self.chunk_n = 1 if mode == "strict" else 4

        self.obj_by_id = {o.object_id: o for o in video_input.objects}
        self.obj_ids_sorted = sorted(self.obj_by_id.keys())
        self.prompt_idx_by_oid = {o.object_id: int(o.prompt_frame_idx) for o in video_input.objects}

        self.adapters: dict[int, StreamingVOSAdapter] = {}
        self.hmm_states: dict[int, OnlineHMMv3bState] = {}
        self.prev_frame_u8_by_oid: dict[int, torch.Tensor] = {}

        self.indep_packed: dict[int, dict[int, np.ndarray]] = {oid: {} for oid in self.obj_ids_sorted}
        self.merged_packed: dict[int, dict[int, np.ndarray]] | None = (
            {oid: {} for oid in self.obj_ids_sorted} if video_input.allow_multi_object_merge else None
        )
        self.hmm_indep_packed: dict[int, dict[int, np.ndarray]] | None = (
            {oid: {} for oid in self.obj_ids_sorted} if enable_hmm_v3b else None
        )
        self.hmm_merged_packed: dict[int, dict[int, np.ndarray]] | None = (
            {oid: {} for oid in self.obj_ids_sorted}
            if (enable_hmm_v3b and video_input.allow_multi_object_merge)
            else None
        )
        self.frame_meta: dict[int, dict[int, FramePredMeta]] = {oid: {} for oid in self.obj_ids_sorted}
        self.n_forwards = 0

        # Preload & resize all frames ONCE in parallel using OpenCV (cv2.setNumThreads(1) -> zero thread contention!)
        self.all_frames_u8 = preload_video_frames_u8(video_input.frame_paths, self.img_size, max_workers=io_workers)
        self.t_cur = 0
        self._cur_t_end = 0
        self._cur_chunk_indices: list[int] = []
        self._cur_newly_started: set[int] = set()

    @property
    def is_done(self) -> bool:
        return self.t_cur >= self.n_frames

    def _maybe_save_png(self, frame_idx: int, palette_or_masks: np.ndarray | dict[int, np.ndarray]) -> None:
        if self.save_png_dir is None:
            return
        stem = self.video_input.frame_stems[frame_idx]
        if self.video_input.allow_multi_object_merge and isinstance(palette_or_masks, np.ndarray):
            out_dir = self.save_png_dir / self.video_input.dataset / self.video_input.video_id
            out_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(palette_or_masks.astype(np.uint8), mode="L").save(out_dir / f"{stem}.png")
        elif isinstance(palette_or_masks, dict):
            for oid, m_bool in palette_or_masks.items():
                out_dir = self.save_png_dir / self.video_input.dataset / self.video_input.video_id / f"{oid:03d}"
                out_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray((m_bool.astype(np.uint8) * 255), mode="L").save(out_dir / f"{stem}.png")

    def _upsample_and_pack_frame_objects(
        self,
        raw_logits_by_oid: Mapping[int, torch.Tensor],
        hmm_params_by_oid: Mapping[int, tuple[float, bool]],
        prompt_masks_by_oid: Mapping[int, np.ndarray],
        frame_idx: int,
    ) -> None:
        """Upsample 512^2 logits -> native `(orig_h, orig_w)` & bitpack on GPU (8x less PCIe, zero CPU packbits!)."""
        oids = sorted(raw_logits_by_oid.keys())
        if not oids:
            return
        dev = raw_logits_by_oid[oids[0]].device
        logits_stack = torch.stack([raw_logits_by_oid[oid].float() for oid in oids], dim=0)  # (O, H_in, W_in)
        if logits_stack.shape[-2] != self.orig_h or logits_stack.shape[-1] != self.orig_w:
            logits_nat = F.interpolate(
                logits_stack.unsqueeze(1),
                size=(self.orig_h, self.orig_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
        else:
            logits_nat = logits_stack
        probs_nat = torch.sigmoid(logits_nat)  # (O, H, W) on GPU/CPU
        indep_bool_t = probs_nat >= 0.5
        indep_packed_list = pack_bool_masks_tensor(indep_bool_t)
        for oi, oid in enumerate(oids):
            self.indep_packed[oid][frame_idx] = indep_packed_list[oi]

        # Multi-object merge (DAVIS / LVOS)
        if self.video_input.allow_multi_object_merge:
            assert self.merged_packed is not None
            if len(oids) == 1 and not prompt_masks_by_oid:
                oid0 = oids[0]
                self.merged_packed[oid0][frame_idx] = indep_packed_list[0]
                if self.save_png_dir is not None:
                    indep_b0 = indep_bool_t[0].to(device="cpu").numpy()
                    self._maybe_save_png(frame_idx, (indep_b0.astype(np.uint8) * np.uint8(oid0)))
            else:
                all_merge_oids = list(oids)
                all_merge_probs = [probs_nat[oi] for oi in range(len(oids))]
                for p_oid, pm_np in sorted(prompt_masks_by_oid.items()):
                    all_merge_oids.append(p_oid)
                    all_merge_probs.append(torch.from_numpy(pm_np.astype(np.float32, copy=False)).to(device=dev))
                order = sorted(range(len(all_merge_oids)), key=lambda i: all_merge_oids[i])
                sorted_oids = [all_merge_oids[i] for i in order]
                p_stack = torch.stack([all_merge_probs[i] for i in order], dim=0)  # (M, H, W)
                max_p, arg_idx = p_stack.max(dim=0)  # ties break to lowest index -> lowest oid!
                oid_lut = torch.tensor(sorted_oids, device=dev, dtype=torch.uint8)
                pal_t = torch.where(max_p >= 0.5, oid_lut[arg_idx], torch.zeros_like(arg_idx, dtype=torch.uint8))
                oids_t = torch.tensor(oids, device=dev, dtype=torch.uint8).view(len(oids), 1, 1)
                merged_packed_list = pack_bool_masks_tensor(pal_t.unsqueeze(0) == oids_t)
                for oi, oid in enumerate(oids):
                    self.merged_packed[oid][frame_idx] = merged_packed_list[oi]
                if self.save_png_dir is not None:
                    self._maybe_save_png(frame_idx, pal_t.to(device="cpu").numpy())
        elif self.save_png_dir is not None:
            indep_b_cpu = indep_bool_t.to(device="cpu").numpy()
            self._maybe_save_png(frame_idx, {oid: indep_b_cpu[oi] for oi, oid in enumerate(oids)})

        # Optional online causal HMM-v3b
        if self.enable_hmm_v3b:
            assert self.hmm_indep_packed is not None
            scales = torch.tensor(
                [0.0 if hmm_params_by_oid[oid][1] else float(hmm_params_by_oid[oid][0]) for oid in oids],
                device=dev,
                dtype=torch.float32,
            ).view(len(oids), 1, 1)
            probs_hmm = probs_nat * scales
            hmm_packed_list = pack_bool_masks_tensor(probs_hmm >= 0.5)
            for oi, oid in enumerate(oids):
                self.hmm_indep_packed[oid][frame_idx] = hmm_packed_list[oi]
            if self.video_input.allow_multi_object_merge:
                assert self.hmm_merged_packed is not None
                if len(oids) == 1 and not prompt_masks_by_oid:
                    oid0 = oids[0]
                    self.hmm_merged_packed[oid0][frame_idx] = hmm_packed_list[0]
                else:
                    all_h_oids = list(oids)
                    all_h_probs = [probs_hmm[oi] for oi in range(len(oids))]
                    for p_oid, pm_np in sorted(prompt_masks_by_oid.items()):
                        all_h_oids.append(p_oid)
                        all_h_probs.append(torch.from_numpy(pm_np.astype(np.float32, copy=False)).to(device=dev))
                    order = sorted(range(len(all_h_oids)), key=lambda i: all_h_oids[i])
                    sorted_oids = [all_h_oids[i] for i in order]
                    p_stack = torch.stack([all_h_probs[i] for i in order], dim=0)
                    max_p, arg_idx = p_stack.max(dim=0)
                    oid_lut = torch.tensor(sorted_oids, device=dev, dtype=torch.uint8)
                    pal_h = torch.where(max_p >= 0.5, oid_lut[arg_idx], torch.zeros_like(arg_idx, dtype=torch.uint8))
                    oids_t = torch.tensor(oids, device=dev, dtype=torch.uint8).view(len(oids), 1, 1)
                    hmm_merged_list = pack_bool_masks_tensor(pal_h.unsqueeze(0) == oids_t)
                    for oi, oid in enumerate(oids):
                        self.hmm_merged_packed[oid][frame_idx] = hmm_merged_list[oi]

    def prepare_next_step(self) -> list[tuple[int, StreamingVOSAdapter, list[torch.Tensor], list[int]]]:
        """Initialize any object prompted at `t_cur` and return pending object step tasks for this chunk."""
        t_end = min(self.n_frames, self.t_cur + self.chunk_n)
        for oid, p_idx in self.prompt_idx_by_oid.items():
            if oid not in self.adapters and self.t_cur < p_idx < t_end:
                t_end = p_idx

        chunk_indices = list(range(self.t_cur, t_end))
        chunk_frames_u8 = [self.all_frames_u8[i] for i in chunk_indices]

        newly_started: set[int] = set()
        for oid in self.obj_ids_sorted:
            if oid not in self.adapters and self.prompt_idx_by_oid[oid] == self.t_cur:
                ad = self.adapter_factory()
                pm_in = resize_mask_bool_to_square(self.obj_by_id[oid].prompt_mask, self.img_size)
                ad.reset(chunk_frames_u8[0], pm_in, prompt_frame_idx=self.t_cur)
                self.adapters[oid] = ad
                self.prev_frame_u8_by_oid[oid] = chunk_frames_u8[0]
                if self.enable_hmm_v3b:
                    self.hmm_states[oid] = OnlineHMMv3bState()
                newly_started.add(oid)

        self._cur_t_end = t_end
        self._cur_chunk_indices = chunk_indices
        self._cur_newly_started = newly_started

        step_tasks: list[tuple[int, StreamingVOSAdapter, list[torch.Tensor], list[int]]] = []
        for oid in self.obj_ids_sorted:
            if oid not in self.adapters:
                continue
            start_off = 1 if oid in newly_started else 0
            sub_indices = chunk_indices[start_off:]
            if not sub_indices:
                continue
            step_tasks.append((oid, self.adapters[oid], chunk_frames_u8[start_off:], sub_indices))
        return step_tasks

    def commit_step_outputs(
        self,
        step_outputs: Sequence[tuple[int, list[torch.Tensor], list[int], torch.Tensor, torch.Tensor, list[dict[str, Any]]]],
    ) -> None:
        """Consume model outputs for this chunk, run online GPU upsample/merge/bitpack, and advance `t_cur`."""
        per_frame_raw_logits: dict[int, dict[int, torch.Tensor]] = defaultdict(dict)
        per_frame_hmm_params: dict[int, dict[int, tuple[float, bool]]] = defaultdict(dict)

        for oid, sub_frames, sub_indices, ml_chunk, ol_chunk, infos in step_outputs:
            for k, f_idx in enumerate(sub_indices):
                cur_f_u8 = sub_frames[k]
                ml_k = ml_chunk[k]
                ol_k = float(ol_chunk[k].item())
                info_k = infos[k]

                hmm_p: float | None = None
                hmm_knee = 1.0
                hmm_empty = False
                if self.enable_hmm_v3b:
                    c_adj = compute_causal_pair_corr(self.prev_frame_u8_by_oid[oid], cur_f_u8)
                    hmm_p, hmm_knee, hmm_empty = self.hmm_states[oid].step(ol_k, ml_k, c_adj)
                self.prev_frame_u8_by_oid[oid] = cur_f_u8

                if f_idx in self.eval_set and f_idx > self.prompt_idx_by_oid[oid]:
                    per_frame_raw_logits[f_idx][oid] = ml_k
                    if self.enable_hmm_v3b:
                        per_frame_hmm_params[f_idx][oid] = (hmm_knee, hmm_empty)
                    self.frame_meta[oid][f_idx] = FramePredMeta(
                        occ_prob=float(info_k["occ_prob"]),
                        q_score=float(info_k["q_score"]),
                        pred_iou=info_k.get("pred_iou"),
                        window_len=int(info_k["window_len"]),
                        mem_indices=list(info_k["mem_indices"]),
                        hmm_v3b_p=hmm_p,
                    )

        for f_idx in self._cur_chunk_indices:
            if f_idx not in self.eval_set or f_idx not in per_frame_raw_logits:
                continue
            prompt_masks_here = (
                {oid: self.obj_by_id[oid].prompt_mask for oid in self._cur_newly_started}
                if f_idx == self.t_cur and self._cur_newly_started
                else {}
            )
            self._upsample_and_pack_frame_objects(
                per_frame_raw_logits[f_idx],
                per_frame_hmm_params.get(f_idx, {}),
                prompt_masks_here,
                f_idx,
            )

        self.t_cur = self._cur_t_end

    def finalize(self) -> VideoInferenceResult:
        """Build final `VideoInferenceResult` and immediately release preloaded RGB frames & adapter histories."""
        self.all_frames_u8.clear()
        self.adapters.clear()
        self.prev_frame_u8_by_oid.clear()
        return VideoInferenceResult(
            dataset=self.video_input.dataset,
            video_id=self.video_input.video_id,
            recording_key=self.video_input.recording_key,
            orig_hw=self.video_input.orig_hw,
            frame_stems=self.video_input.frame_stems,
            eval_frame_indices=self.video_input.eval_frame_indices,
            fps=self.video_input.fps,
            allow_multi_object_merge=self.video_input.allow_multi_object_merge,
            object_prompts=self.prompt_idx_by_oid,
            indep_masks_packed=self.indep_packed,
            merged_masks_packed=self.merged_packed,
            hmm_indep_masks_packed=self.hmm_indep_packed,
            hmm_merged_masks_packed=self.hmm_merged_packed,
            frame_meta=self.frame_meta,
            wall_s=time.perf_counter() - self.t0,
            n_forwards=self.n_forwards,
        )


def iter_infer_videos_batched(
    video_inputs: Sequence[VideoInferenceInput],
    adapter_factory: Callable[[], StreamingVOSAdapter],
    *,
    mode: Literal["strict", "chunk4"] = "strict",
    img_size: int = 512,
    enable_hmm_v3b: bool = False,
    save_png_dir: Path | None = None,
    video_batch: int = 4,
    max_batch_objs: int = 8,
    io_workers: int = 8,
) -> Any:
    """Run strictly GT-isolated streaming inference over a sequence of videos using a rolling multi-video batch pool.

    Yields `(input_idx, VideoInferenceResult)` as each video finishes, batching independent
    `SlidingWindowStreamingAdapter` objects sharing identical `(model, cfg, window_len, n_new)`
    into unified GPU forwards of size `<= max_batch_objs` (~2.15x faster on 1-object videos, 0 cross-video leakage).
    """
    v_cap = max(1, int(video_batch))
    b_cap = max(1, int(max_batch_objs))
    next_q = 0
    n_total = len(video_inputs)
    active: list[tuple[int, _StreamingVideoRunner]] = []

    def _refill() -> None:
        nonlocal next_q
        while len(active) < v_cap and next_q < n_total:
            idx = next_q
            next_q += 1
            runner = _StreamingVideoRunner(
                video_inputs[idx],
                adapter_factory,
                mode=mode,
                img_size=img_size,
                enable_hmm_v3b=enable_hmm_v3b,
                save_png_dir=save_png_dir,
                io_workers=io_workers,
            )
            active.append((idx, runner))

    _refill()
    while active:
        batch_groups: dict[
            tuple[Any, ...],
            list[tuple[int, int, SlidingWindowStreamingAdapter, list[torch.Tensor], list[int]]],
        ] = defaultdict(list)
        single_tasks: list[tuple[int, int, StreamingVOSAdapter, list[torch.Tensor], list[int]]] = []
        outputs_by_slot: list[
            list[tuple[int, list[torch.Tensor], list[int], torch.Tensor, torch.Tensor, list[dict[str, Any]]]]
        ] = [[] for _ in range(len(active))]

        for slot_i, (_v_idx, runner) in enumerate(active):
            step_tasks = runner.prepare_next_step()
            for oid, ad, sub_fr, sub_idx in step_tasks:
                if isinstance(ad, SlidingWindowStreamingAdapter):
                    max_mem = ad.cfg.window_size - 1 - len(sub_fr)
                    mem_len = len(
                        select_memory_indices(
                            ad._history,
                            max_mem=max_mem,
                            mem_recent=ad.cfg.mem_recent,
                            mem_min_gap=ad.cfg.mem_min_gap,
                            policy=ad.cfg.mem_policy,
                            mem_num_key=ad.cfg.mem_num_key,
                        )
                    )
                    gkey = (id(ad.model), ad.cfg, 1 + mem_len + len(sub_fr), len(sub_fr))
                    batch_groups[gkey].append((slot_i, oid, ad, sub_fr, sub_idx))
                else:
                    single_tasks.append((slot_i, oid, ad, sub_fr, sub_idx))

        for grp in batch_groups.values():
            for off in range(0, len(grp), b_cap):
                sub_grp = grp[off : off + b_cap]
                grp_res = SlidingWindowStreamingAdapter.step_chunk_group(
                    [(ad, sfr, sidx) for _, _, ad, sfr, sidx in sub_grp]
                )
                for (slot_i, oid, _ad, sfr, sidx), (ml_ch, ol_ch, infos) in zip(sub_grp, grp_res):
                    active[slot_i][1].n_forwards += 1
                    outputs_by_slot[slot_i].append((oid, sfr, sidx, ml_ch, ol_ch, infos))

        for slot_i, oid, ad, sub_frames, sub_indices in single_tasks:
            if mode == "strict" and len(sub_frames) == 1:
                ml_1, ol_1, info_1 = ad.step_strict(sub_frames[0], sub_indices[0])
                ml_chunk = ml_1.unsqueeze(0)
                ol_chunk = torch.tensor([ol_1], dtype=torch.float32)
                infos = [info_1]
            else:
                ml_chunk, ol_chunk, infos = ad.step_chunk(sub_frames, sub_indices)
            active[slot_i][1].n_forwards += 1
            outputs_by_slot[slot_i].append((oid, sub_frames, sub_indices, ml_chunk, ol_chunk, infos))

        finished: list[tuple[int, VideoInferenceResult]] = []
        still_active: list[tuple[int, _StreamingVideoRunner]] = []
        for slot_i, (v_idx, runner) in enumerate(active):
            runner.commit_step_outputs(outputs_by_slot[slot_i])
            if runner.is_done:
                finished.append((v_idx, runner.finalize()))
            else:
                still_active.append((v_idx, runner))
        active = still_active
        for item in finished:
            yield item
        _refill()


def infer_video(
    video_input: VideoInferenceInput,
    adapter_factory: Callable[[], StreamingVOSAdapter],
    *,
    mode: Literal["strict", "chunk4"] = "strict",
    img_size: int = 512,
    enable_hmm_v3b: bool = False,
    save_png_dir: Path | None = None,
    max_batch_objs: int = 8,
    io_workers: int = 8,
) -> VideoInferenceResult:
    """Run strictly GT-isolated streaming inference for ALL objects of one video.

    Steps active objects in lockstep per frame/chunk so native-resolution multi-object
    probability merging happens online in O(1) RAM (even on 2,140-frame HD LVOS videos!).
    """
    for _idx, res in iter_infer_videos_batched(
        [video_input],
        adapter_factory,
        mode=mode,
        img_size=img_size,
        enable_hmm_v3b=enable_hmm_v3b,
        save_png_dir=save_png_dir,
        video_batch=1,
        max_batch_objs=max_batch_objs,
        io_workers=io_workers,
    ):
        return res
    raise RuntimeError("Unreachable: empty iter_infer_videos_batched result")


# =============================================================================
# 6. Native-Resolution Scoring Engine (`score_video` & Aggregation)
# =============================================================================


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    a_b = a != 0
    b_b = b != 0
    inter = int(np.count_nonzero(a_b & b_b))
    union = int(np.count_nonzero(a_b | b_b))
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def _seg2bmap_np(seg: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy DAVIS `seg2bmap` matching `second_opt.vos.metrics.seg2bmap_torch`."""
    h, w = seg.shape
    if h == 0 or w == 0:
        return np.zeros_like(seg, dtype=bool)
    e = np.empty((h + 1, w + 1), dtype=bool)
    e[:h, :w] = seg
    e[h, :w] = seg[h - 1, :]
    e[:h, w] = seg[:, w - 1]
    e[h, w] = seg[h - 1, w - 1]
    return (seg ^ e[1:, :w]) | (seg ^ e[:h, 1:]) | (seg ^ e[1:, 1:])


def _dilate_bmap_exact_disk(bmap: np.ndarray, bound_pix: int) -> np.ndarray:
    """Exact circular-disk dilation `dx^2 + dy^2 <= bound_pix^2` via O(HW) Euclidean distance transform.

    Bit-exact with `compute_vos_frame_jf_torch` (`F.conv2d` circular disk) while running ~130x faster
    on 4K Full-Resolution DAVIS videos (`bound_pix=35`, 71x71 kernel) across threads!
    """
    if not np.any(bmap):
        return np.zeros_like(bmap, dtype=bool)
    dist = cv2.distanceTransform((~bmap).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dist <= (float(bound_pix) + 1e-4)


@dataclass
class _GTFrameEntry:
    gt_b: np.ndarray
    gt_sum: int
    gt_bmap: np.ndarray
    gt_b_sum: int
    gt_dil: np.ndarray
    gt_prev_iou: float = -1.0


def _build_fast_gt_cache(
    scored_frame_indices: Sequence[int],
    gt_masks: Mapping[int, np.ndarray],
    bound_pix: int,
    *,
    max_workers: int = 16,
) -> list[_GTFrameEntry]:
    """Precompute GT boundary, exact disk dilation, and consecutive-frame GT IoU ONCE per object in parallel."""
    n = len(scored_frame_indices)

    def _one(pos: int) -> _GTFrameEntry:
        f_idx = int(scored_frame_indices[pos])
        gb = np.asarray(gt_masks[f_idx], dtype=bool)
        g_sum = int(np.count_nonzero(gb))
        prev_iou = -1.0
        if pos > 0 and g_sum > 0:
            prev_gb = np.asarray(gt_masks[int(scored_frame_indices[pos - 1])], dtype=bool)
            prev_sum = int(np.count_nonzero(prev_gb))
            if prev_sum > 0:
                inter = int(np.count_nonzero(prev_gb & gb))
                union = prev_sum + g_sum - inter
                prev_iou = float(inter) / float(max(1, union))
        if g_sum == 0:
            z = np.zeros_like(gb, dtype=bool)
            return _GTFrameEntry(gb, 0, z, 0, z, prev_iou)
        g_bmap = _seg2bmap_np(gb)
        g_bsum = int(np.count_nonzero(g_bmap))
        g_dil = _dilate_bmap_exact_disk(g_bmap, bound_pix) if g_bsum > 0 else np.zeros_like(gb, dtype=bool)
        return _GTFrameEntry(gb, g_sum, g_bmap, g_bsum, g_dil, prev_iou)

    if n <= 4 or max_workers <= 1:
        return [_one(pos) for pos in range(n)]
    with ThreadPoolExecutor(max_workers=min(max_workers, n)) as pool:
        return list(pool.map(_one, range(n)))


def _score_one_frame_exact(
    pm: np.ndarray,
    gt_e: _GTFrameEntry,
    bound_pix: int,
) -> tuple[float, float, int]:
    """Compute bit-exact DAVIS `(J, F, pred_area)` matching `compute_vos_frame_jf_torch` to <1e-12."""
    p_sum = int(np.count_nonzero(pm))
    g_sum = gt_e.gt_sum
    if g_sum == 0 and p_sum == 0:
        return 1.0, 1.0, 0
    if (g_sum == 0) ^ (p_sum == 0):
        return 0.0, 0.0, p_sum

    inter = int(np.count_nonzero(pm & gt_e.gt_b))
    union = p_sum + g_sum - inter
    j_val = float(inter) / float(max(1, union))

    fg_bmap = _seg2bmap_np(pm)
    fg_bsum = int(np.count_nonzero(fg_bmap))
    gt_bsum = gt_e.gt_b_sum
    if fg_bsum == 0 and gt_bsum == 0:
        return j_val, 1.0, p_sum
    if (fg_bsum == 0) ^ (gt_bsum == 0):
        return j_val, 0.0, p_sum

    fg_dil = _dilate_bmap_exact_disk(fg_bmap, bound_pix)
    fg_match = int(np.count_nonzero(fg_bmap & gt_e.gt_dil))
    gt_match = int(np.count_nonzero(gt_e.gt_bmap & fg_dil))
    prec = float(fg_match) / float(fg_bsum)
    rec = float(gt_match) / float(gt_bsum)
    denom = prec + rec
    f_val = (2.0 * prec * rec / denom) if denom > 0.0 else 0.0
    return j_val, f_val, p_sum


def _score_mask_track(
    *,
    scored_frame_indices: Sequence[int],
    prompt_frame_idx: int,
    fps: float,
    orig_hw: tuple[int, int],
    pred_packed: Mapping[int, np.ndarray],
    gt_masks: Mapping[int, np.ndarray],
    bound_th: float = 0.008,
    score_device: torch.device | str = "cpu",
    batch_chunk: int = 32,
    gt_cache: Sequence[_GTFrameEntry] | None = None,
    ref_packed: Mapping[int, np.ndarray] | None = None,
    ref_jf_area: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    max_workers: int = 16,
) -> tuple[dict[str, Any], list[dict[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Score one object's predicted mask sequence against native-res GT (bit-exact w/ `compute_vos_frame_jf_torch`)."""
    del score_device, batch_chunk  # Exact multi-threaded O(HW) Euclidean distanceTransform runs 130x faster on 4K!
    n = len(scored_frame_indices)
    if n == 0:
        empty_f = np.empty((0,), dtype=np.float64)
        empty_i = np.empty((0,), dtype=np.int64)
        return (
            {
                "n_scored": 0,
                "J": float("nan"),
                "F": float("nan"),
                "J_and_F": float("nan"),
                "reapp_j_sum": 0.0,
                "reapp_n": 0,
                "reapp5_j_sum": 0.0,
                "reapp5_n": 0,
                "absent_fp_sum": 0,
                "absent_n": 0,
                "flicker_sum": 0.0,
                "flicker_gt_sum": 0.0,
                "flicker_n": 0,
                "frame_buckets": {name: [0.0, 0.0, 0] for name, _, _ in FRAME_BUCKETS},
                "time_buckets": {name: [0.0, 0.0, 0] for name, _, _ in TIME_BUCKETS_SEC},
                "num_reappear_events": 0,
                "reappear_jf_scores": {f"JF_reappear@{w}": [] for w in PRO6K_REAPPEAR_WINDOWS},
                "ols_stats": [0, 0.0, 0.0, 0.0, 0.0],
                "ols_eval_stats": [0, 0.0, 0.0, 0.0, 0.0],
                "absent_fp_0p1pct_sum": 0,
                "jf_by_age": {f"{lo}-{hi if hi is not None else 'inf'}": None for lo, hi in PRO6K_AGE_BINS},
            },
            [],
            (empty_f, empty_f, empty_i),
        )

    h, w = int(orig_hw[0]), int(orig_hw[1])
    bound_pix = max(1, int(bound_th) if bound_th >= 1.0 else int(math.ceil(bound_th * math.hypot(h, w))))
    if gt_cache is None:
        gt_cache = _build_fast_gt_cache(scored_frame_indices, gt_masks, bound_pix, max_workers=max_workers)

    j_all = np.empty((n,), dtype=np.float64)
    f_all = np.empty((n,), dtype=np.float64)
    pred_areas = np.empty((n,), dtype=np.int64)
    gt_vis = np.array([e.gt_sum > 0 for e in gt_cache], dtype=bool)

    # Exact delta-skip when `ref_packed` matches bit-for-bit (0.0 ULP identical!)
    need_pos: list[int] = []
    for pos, f_idx in enumerate(scored_frame_indices):
        fi = int(f_idx)
        if (
            ref_packed is not None
            and ref_jf_area is not None
            and fi in ref_packed
            and np.array_equal(pred_packed[fi], ref_packed[fi])
        ):
            j_all[pos] = ref_jf_area[0][pos]
            f_all[pos] = ref_jf_area[1][pos]
            pred_areas[pos] = ref_jf_area[2][pos]
        else:
            need_pos.append(pos)

    if need_pos:
        def _eval_pos(pos: int) -> tuple[int, float, float, int]:
            fi = int(scored_frame_indices[pos])
            pm = unpack_bool_mask(pred_packed[fi], orig_hw)
            jv, fv, pa = _score_one_frame_exact(pm, gt_cache[pos], bound_pix)
            return pos, jv, fv, pa

        if len(need_pos) <= 4 or max_workers <= 1:
            results_jf = [_eval_pos(p) for p in need_pos]
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(need_pos))) as pool:
                results_jf = list(pool.map(_eval_pos, need_pos))
        for pos, jv, fv, pa in results_jf:
            j_all[pos] = jv
            f_all[pos] = fv
            pred_areas[pos] = pa

    # Exact `VOSMetricAccumulator` reappearance + reapp@5 + absent_FP + flicker + decay buckets
    seen_absent = False
    consec_vis_after_abs = 0
    reapp_j_sum = 0.0
    reapp_n = 0
    reapp5_j_sum = 0.0
    reapp5_n = 0
    absent_fp_sum = 0
    absent_n = 0
    flicker_sum = 0.0
    flicker_gt_sum = 0.0
    flicker_n = 0
    frame_buckets: dict[str, list[float | int]] = {name: [0.0, 0.0, 0] for name, _, _ in FRAME_BUCKETS}
    time_buckets: dict[str, list[float | int]] = {name: [0.0, 0.0, 0] for name, _, _ in TIME_BUCKETS_SEC}

    prev_vis = False
    per_frame_rows: list[dict[str, Any]] = []

    for pos, f_idx in enumerate(scored_frame_indices):
        scored_off = pos + 1
        dt_s = float(int(f_idx) - int(prompt_frame_idx)) / max(1e-6, float(fps))
        jv = float(j_all[pos])
        fv = float(f_all[pos])
        jfv = 0.5 * (jv + fv)
        vis = bool(gt_vis[pos])
        p_area = int(pred_areas[pos])

        is_reapp = False
        is_reapp5 = False
        if not vis:
            seen_absent = True
            consec_vis_after_abs = 0
            absent_n += 1
            if p_area > 0:
                absent_fp_sum += 1
        elif seen_absent:
            is_reapp = True
            reapp_j_sum += jv
            reapp_n += 1
            consec_vis_after_abs += 1
            if consec_vis_after_abs <= 5:
                is_reapp5 = True
                reapp5_j_sum += jv
                reapp5_n += 1

        # Flicker over consecutive scored frames where GT visible in both and IoU(gt_{t-1}, gt_t) >= 0.9
        # Uses precomputed `gt_prev_iou` + bit-exact `_packed_binary_iou` (zero mask unpacking, ~20x faster!).
        if pos > 0 and prev_vis and vis:
            gt_iou = gt_cache[pos].gt_prev_iou
            if gt_iou < 0.0:
                gt_iou = _binary_iou(gt_cache[pos - 1].gt_b, gt_cache[pos].gt_b)
            if gt_iou >= 0.9:
                pred_iou = _packed_binary_iou(
                    pred_packed[int(scored_frame_indices[pos - 1])],
                    pred_packed[int(f_idx)],
                )
                flicker_sum += 1.0 - pred_iou
                flicker_gt_sum += 1.0 - gt_iou
                flicker_n += 1
        prev_vis = vis

        for bname, lo, hi in FRAME_BUCKETS:
            if scored_off >= lo and (hi is None or scored_off <= hi):
                frame_buckets[bname][0] = float(frame_buckets[bname][0]) + jv
                frame_buckets[bname][1] = float(frame_buckets[bname][1]) + fv
                frame_buckets[bname][2] = int(frame_buckets[bname][2]) + 1
                break

        for tname, tlo, thi in TIME_BUCKETS_SEC:
            if (dt_s >= tlo and (tlo == 0.0 or dt_s > tlo)) and (thi is None or dt_s <= thi):
                time_buckets[tname][0] = float(time_buckets[tname][0]) + jv
                time_buckets[tname][1] = float(time_buckets[tname][1]) + fv
                time_buckets[tname][2] = int(time_buckets[tname][2]) + 1
                break

        per_frame_rows.append(
            {
                "frame_idx": int(f_idx),
                "scored_offset": scored_off,
                "dt_s": round(dt_s, 4),
                "j": jv,
                "f": fv,
                "jf": jfv,
                "gt_visible": vis,
                "pred_area": p_area,
                "is_reapp": is_reapp,
                "is_reapp5": is_reapp5,
            }
        )

    # --- Pro6k streaming_vos_eval_v1 exact parity metrics (zero extra mask decoding, <0.1 ms CPU) ---
    jf_all = 0.5 * (j_all.astype(np.float64) + f_all.astype(np.float64))
    present = np.asarray(gt_vis, dtype=bool)
    ages = np.asarray(scored_frame_indices, dtype=np.float64) - float(prompt_frame_idx)
    eval_ages = np.arange(1, n + 1, dtype=np.float64)

    # 1) Event-weighted JF_reappear@{1,5,10} (exact match to Pro6k streaming_vos_eval.py:L260-267)
    prev_present = np.concatenate([[True], present[:-1]])
    reappear_events = np.nonzero(present & ~prev_present)[0]
    reappear_jf_scores: dict[str, list[float]] = {f"JF_reappear@{w}": [] for w in PRO6K_REAPPEAR_WINDOWS}
    for e in reappear_events.tolist():
        for w_win in PRO6K_REAPPEAR_WINDOWS:
            seg = jf_all[e : min(e + int(w_win), n)]
            if seg.size > 0:
                reappear_jf_scores[f"JF_reappear@{w_win}"].append(float(seg.mean()))

    # 2) Chan's numerically exact 5-scalar OLS sufficient stats for pooled decay_slope_per_100f
    #    (dense frame age) AND decay_slope_per_100_evalf (scored-frame offset) — bit-exact to np.polyfit!
    ols_mx = float(ages.mean())
    ols_my = float(jf_all.mean())
    dx_ols = ages - ols_mx
    dy_ols = jf_all - ols_my
    ols_m2x = float(np.dot(dx_ols, dx_ols))
    ols_cxy = float(np.dot(dx_ols, dy_ols))

    eval_mx = float(eval_ages.mean())
    dx_ev = eval_ages - eval_mx
    eval_m2x = float(np.dot(dx_ev, dx_ev))
    eval_cxy = float(np.dot(dx_ev, dy_ols))

    # 3) Pro6k absent_fp_rate (0.1% image-area threshold) & per-object JF_by_age bins
    hw_f = float(max(1, int(orig_hw[0]) * int(orig_hw[1])))
    absent_fp_0p1pct_sum = int(((~present) & ((pred_areas.astype(np.float64) / hw_f) >= 0.001)).sum())
    pro6k_age_bins: dict[str, float | None] = {}
    for lo, hi in PRO6K_AGE_BINS:
        key = f"{lo}-{hi if hi is not None else 'inf'}"
        m_age = (ages >= lo) & ((ages <= hi) if hi is not None else True)
        pro6k_age_bins[key] = float(jf_all[m_age].mean()) if m_age.any() else None

    j_mean = float(j_all.mean())
    f_mean = float(f_all.mean())
    summary = {
        "n_scored": n,
        "J": j_mean,
        "F": f_mean,
        "J_and_F": 0.5 * (j_mean + f_mean),
        "reapp_j_sum": reapp_j_sum,
        "reapp_n": reapp_n,
        "reapp5_j_sum": reapp5_j_sum,
        "reapp5_n": reapp5_n,
        "absent_fp_sum": absent_fp_sum,
        "absent_n": absent_n,
        "flicker_sum": flicker_sum,
        "flicker_gt_sum": flicker_gt_sum,
        "flicker_n": flicker_n,
        "frame_buckets": frame_buckets,
        "time_buckets": time_buckets,
        "num_reappear_events": int(reappear_events.size),
        "reappear_jf_scores": reappear_jf_scores,
        "ols_stats": [n, ols_mx, ols_my, ols_m2x, ols_cxy],
        "ols_eval_stats": [n, eval_mx, ols_my, eval_m2x, eval_cxy],
        "absent_fp_0p1pct_sum": absent_fp_0p1pct_sum,
        "jf_by_age": pro6k_age_bins,
    }
    return summary, per_frame_rows, (j_all, f_all, pred_areas)


def score_video(
    result: VideoInferenceResult,
    gt_loader: VideoGTLoader,
    *,
    bound_th: float = 0.008,
    score_device: torch.device | str = "cpu",
    max_workers: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score all objects of one video strictly AFTER `infer_video()` completes.

    Returns `(object_records, per_frame_jsonl_rows)`.
    """
    obj_records: list[dict[str, Any]] = []
    jsonl_rows: list[dict[str, Any]] = []
    h, w = int(result.orig_hw[0]), int(result.orig_hw[1])
    bound_pix = max(1, int(bound_th) if bound_th >= 1.0 else int(math.ceil(bound_th * math.hypot(h, w))))

    for oid in sorted(result.object_prompts.keys()):
        p_idx = int(result.object_prompts[oid])
        scored_indices = [i for i in result.eval_frame_indices if i > p_idx and i in result.indep_masks_packed[oid]]
        gt_masks = {i: gt_loader.load_frame_gt(i, oid) for i in scored_indices}
        gt_cache = _build_fast_gt_cache(scored_indices, gt_masks, bound_pix, max_workers=max_workers)

        indep_s, indep_rows, indep_jfa = _score_mask_track(
            scored_frame_indices=scored_indices,
            prompt_frame_idx=p_idx,
            fps=result.fps,
            orig_hw=result.orig_hw,
            pred_packed=result.indep_masks_packed[oid],
            gt_masks=gt_masks,
            bound_th=bound_th,
            score_device=score_device,
            gt_cache=gt_cache,
            max_workers=max_workers,
        )

        merged_s: dict[str, Any] | None = None
        merged_rows: list[dict[str, Any]] | None = None
        if result.allow_multi_object_merge and result.merged_masks_packed is not None:
            merged_s, merged_rows, _ = _score_mask_track(
                scored_frame_indices=scored_indices,
                prompt_frame_idx=p_idx,
                fps=result.fps,
                orig_hw=result.orig_hw,
                pred_packed=result.merged_masks_packed[oid],
                gt_masks=gt_masks,
                bound_th=bound_th,
                score_device=score_device,
                gt_cache=gt_cache,
                ref_packed=result.indep_masks_packed[oid],
                ref_jf_area=indep_jfa,
                max_workers=max_workers,
            )

        hmm_indep_s: dict[str, Any] | None = None
        hmm_merged_s: dict[str, Any] | None = None
        if result.hmm_indep_masks_packed is not None:
            hmm_indep_s, _, hmm_indep_jfa = _score_mask_track(
                scored_frame_indices=scored_indices,
                prompt_frame_idx=p_idx,
                fps=result.fps,
                orig_hw=result.orig_hw,
                pred_packed=result.hmm_indep_masks_packed[oid],
                gt_masks=gt_masks,
                bound_th=bound_th,
                score_device=score_device,
                gt_cache=gt_cache,
                ref_packed=result.indep_masks_packed[oid],
                ref_jf_area=indep_jfa,
                max_workers=max_workers,
            )
            if result.allow_multi_object_merge and result.hmm_merged_masks_packed is not None:
                hmm_merged_s, _, _ = _score_mask_track(
                    scored_frame_indices=scored_indices,
                    prompt_frame_idx=p_idx,
                    fps=result.fps,
                    orig_hw=result.orig_hw,
                    pred_packed=result.hmm_merged_masks_packed[oid],
                    gt_masks=gt_masks,
                    bound_th=bound_th,
                    score_device=score_device,
                    gt_cache=gt_cache,
                    ref_packed=result.hmm_indep_masks_packed[oid],
                    ref_jf_area=hmm_indep_jfa,
                    max_workers=max_workers,
                )

        rec: dict[str, Any] = {
            "dataset": result.dataset,
            "video_id": result.video_id,
            "recording_key": result.recording_key,
            "object_id": int(oid),
            "prompt_frame_idx": p_idx,
            "independent": indep_s,
            "merged": merged_s,
        }
        if hmm_indep_s is not None:
            rec["hmm_v3b_independent"] = hmm_indep_s
            rec["hmm_v3b_merged"] = hmm_merged_s
        obj_records.append(rec)

        for pos, row in enumerate(indep_rows):
            f_idx = int(row["frame_idx"])
            meta = result.frame_meta[oid][f_idx]
            full_row: dict[str, Any] = {
                "dataset": result.dataset,
                "video_id": result.video_id,
                "object_id": int(oid),
                "frame_idx": f_idx,
                "frame_stem": result.frame_stems[f_idx],
                "scored_offset": row["scored_offset"],
                "dt_s": row["dt_s"],
                "j": round(row["j"], 6),
                "f": round(row["f"], 6),
                "jf": round(row["jf"], 6),
                "gt_visible": row["gt_visible"],
                "pred_area": row["pred_area"],
                "is_reapp": row["is_reapp"],
                "is_reapp5": row["is_reapp5"],
                "occ_prob": round(meta.occ_prob, 6),
                "q_score": round(meta.q_score, 6),
                "pred_iou": round(meta.pred_iou, 6) if meta.pred_iou is not None else None,
                "window_len": meta.window_len,
                "mem_indices": meta.mem_indices,
            }
            if merged_rows is not None:
                mr = merged_rows[pos]
                full_row["j_merged"] = round(mr["j"], 6)
                full_row["f_merged"] = round(mr["f"], 6)
                full_row["jf_merged"] = round(mr["jf"], 6)
            if meta.hmm_v3b_p is not None:
                full_row["hmm_v3b_p"] = round(meta.hmm_v3b_p, 6)
            jsonl_rows.append(full_row)

    gt_loader._palette_cache.clear()
    return obj_records, jsonl_rows


def _chan_merge_ols_slope_per_100(valid: Sequence[Mapping[str, Any]], stats_key: str) -> float | None:
    """Exact parallel Chan merge of 5-scalar OLS stats -> `slope * 100.0` (exact to <1e-13 vs `np.polyfit`)."""
    tot_n, mx, my, m2x, cxy = 0, 0.0, 0.0, 0.0, 0.0
    for t in valid:
        st = t.get(stats_key)
        if not st or int(st[0]) <= 0:
            continue
        nb, mxb, myb, m2xb, cxyb = int(st[0]), float(st[1]), float(st[2]), float(st[3]), float(st[4])
        if tot_n == 0:
            tot_n, mx, my, m2x, cxy = nb, mxb, myb, m2xb, cxyb
        else:
            n_new = tot_n + nb
            dx = mxb - mx
            dy = myb - my
            w_ab = (float(tot_n) * float(nb)) / float(n_new)
            mx = mx + dx * (float(nb) / float(n_new))
            my = my + dy * (float(nb) / float(n_new))
            m2x = m2x + m2xb + dx * dx * w_ab
            cxy = cxy + cxyb + dx * dy * w_ab
            tot_n = n_new
    return (100.0 * (cxy / m2x)) if (tot_n >= 2 and m2x > 0.0) else None


def _aggregate_track_group(track_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-object summaries into dataset-level DAVIS-style averages + pooled rates/buckets."""
    valid = [t for t in track_summaries if int(t.get("n_scored", 0)) > 0]
    if not valid:
        return {"n_objects": 0, "n_scored_frames": 0}

    j_mean = float(np.mean([float(t["J"]) for t in valid]))
    f_mean = float(np.mean([float(t["F"]) for t in valid]))
    jf_mean = 0.5 * (j_mean + f_mean)
    n_scored = int(sum(int(t["n_scored"]) for t in valid))

    reapp_j_sum = float(sum(float(t["reapp_j_sum"]) for t in valid))
    reapp_n = int(sum(int(t["reapp_n"]) for t in valid))
    reapp5_j_sum = float(sum(float(t["reapp5_j_sum"]) for t in valid))
    reapp5_n = int(sum(int(t["reapp5_n"]) for t in valid))
    absent_fp_sum = int(sum(int(t["absent_fp_sum"]) for t in valid))
    absent_n = int(sum(int(t["absent_n"]) for t in valid))
    flicker_sum = float(sum(float(t["flicker_sum"]) for t in valid))
    flicker_gt_sum = float(sum(float(t["flicker_gt_sum"]) for t in valid))
    flicker_n = int(sum(int(t["flicker_n"]) for t in valid))

    fb_out: dict[str, dict[str, Any]] = {}
    for bname, _, _ in FRAME_BUCKETS:
        js = sum(float(t["frame_buckets"][bname][0]) for t in valid)
        fs = sum(float(t["frame_buckets"][bname][1]) for t in valid)
        cnt = sum(int(t["frame_buckets"][bname][2]) for t in valid)
        fb_out[bname] = {
            "n_frames": int(cnt),
            "J": (js / cnt) if cnt > 0 else None,
            "F": (fs / cnt) if cnt > 0 else None,
            "J_and_F": (0.5 * (js + fs) / cnt) if cnt > 0 else None,
        }

    tb_out: dict[str, dict[str, Any]] = {}
    for tname, _, _ in TIME_BUCKETS_SEC:
        js = sum(float(t["time_buckets"][tname][0]) for t in valid)
        fs = sum(float(t["time_buckets"][tname][1]) for t in valid)
        cnt = sum(int(t["time_buckets"][tname][2]) for t in valid)
        tb_out[tname] = {
            "n_frames": int(cnt),
            "J": (js / cnt) if cnt > 0 else None,
            "F": (fs / cnt) if cnt > 0 else None,
            "J_and_F": (0.5 * (js + fs) / cnt) if cnt > 0 else None,
        }

    # --- Pro6k exact parity aggregates (shard-merge exact!) ---
    num_reappear_events = int(sum(int(t.get("num_reappear_events", 0)) for t in valid))
    num_reappearing_objects = int(sum(1 for t in valid if int(t.get("num_reappear_events", 0)) > 0))
    jf_reapp_out: dict[str, float | None] = {}
    for w_win in PRO6K_REAPPEAR_WINDOWS:
        key = f"JF_reappear@{w_win}"
        vals = [float(v) for t in valid for v in t.get("reappear_jf_scores", {}).get(key, [])]
        jf_reapp_out[key] = float(np.mean(vals)) if vals else None

    decay_slope_per_100f = _chan_merge_ols_slope_per_100(valid, "ols_stats")
    decay_slope_per_100_evalf = _chan_merge_ols_slope_per_100(valid, "ols_eval_stats")

    abs_fp_0p1_sum = int(sum(int(t.get("absent_fp_0p1pct_sum", 0)) for t in valid))
    absent_fp_rate_0p1pct = (float(abs_fp_0p1_sum) / float(absent_n)) if absent_n > 0 else None
    jf_by_age: dict[str, float | None] = {}
    jf_by_age_n_objs: dict[str, int] = {}
    for lo, hi in PRO6K_AGE_BINS:
        ak = f"{lo}-{hi if hi is not None else 'inf'}"
        vals = [float(t["jf_by_age"][ak]) for t in valid if t.get("jf_by_age", {}).get(ak) is not None]
        jf_by_age[ak] = float(np.mean(vals)) if vals else None
        jf_by_age_n_objs[ak] = len(vals)

    return {
        "n_objects": len(valid),
        "n_scored_frames": n_scored,
        "J": j_mean,
        "F": f_mean,
        "J_and_F": jf_mean,
        "reapp_J": (reapp_j_sum / reapp_n) if reapp_n > 0 else None,
        "reapp_n": reapp_n,
        "reapp_J_at_5": (reapp5_j_sum / reapp5_n) if reapp5_n > 0 else None,
        "reapp_at_5_n": reapp5_n,
        "absent_FP": (float(absent_fp_sum) / float(absent_n)) if absent_n > 0 else None,
        "absent_n": absent_n,
        "flicker": (flicker_sum / flicker_n) if flicker_n > 0 else None,
        "flicker_gt": (flicker_gt_sum / flicker_n) if flicker_n > 0 else None,
        "flicker_pairs": flicker_n,
        "decay_frame_buckets": fb_out,
        "decay_time_buckets_s": tb_out,
        "JF_reappear@1": jf_reapp_out["JF_reappear@1"],
        "JF_reappear@5": jf_reapp_out["JF_reappear@5"],
        "JF_reappear@10": jf_reapp_out["JF_reappear@10"],
        "num_reappear_events": num_reappear_events,
        "num_reappearing_objects": num_reappearing_objects,
        "decay_slope_per_100f": decay_slope_per_100f,
        "decay_slope_per_100_evalf": decay_slope_per_100_evalf,
        "absent_fp_rate_0p1pct": absent_fp_rate_0p1pct,
        "JF_by_age": jf_by_age,
        "JF_by_age_num_objects": jf_by_age_n_objs,
    }


def aggregate_streaming_metrics(
    object_records: Sequence[dict[str, Any]],
    *,
    config_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Aggregate all scored object records into per-dataset and macro-average `summary.json`."""
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in object_records:
        by_ds[str(rec["dataset"])].append(rec)

    per_dataset: dict[str, Any] = {}
    macro_indep_jf: list[float] = []
    macro_indep_j: list[float] = []
    macro_indep_f: list[float] = []
    macro_official_jf: list[float] = []
    macro_hmm_jf: list[float] = []

    for ds in sorted(by_ds.keys()):
        recs = by_ds[ds]
        vids = {r["video_id"] for r in recs}
        indep_agg = _aggregate_track_group([r["independent"] for r in recs])
        merged_list = [r["merged"] for r in recs if r.get("merged") is not None]
        merged_agg = _aggregate_track_group(merged_list) if merged_list else None

        ds_entry: dict[str, Any] = {
            "n_videos": len(vids),
            "n_objects": len(recs),
            "independent": indep_agg,
            "merged": merged_agg,
            # Official-style primary metric per dataset: merged palette for DAVIS/LVOS, independent for SA-V
            "primary_protocol_view": "merged" if (ds in MULTI_OBJECT_MERGE_DATASETS and merged_agg is not None) else "independent",
        }
        primary_view = merged_agg if (ds in MULTI_OBJECT_MERGE_DATASETS and merged_agg is not None) else indep_agg
        if indep_agg.get("n_objects", 0) > 0:
            macro_indep_jf.append(float(indep_agg["J_and_F"]))
            macro_indep_j.append(float(indep_agg["J"]))
            macro_indep_f.append(float(indep_agg["F"]))
        if primary_view.get("n_objects", 0) > 0:
            macro_official_jf.append(float(primary_view["J_and_F"]))

        # Optional secondary causal HMM-v3b keys (never overwrite raw headline!)
        hmm_indep = [r["hmm_v3b_independent"] for r in recs if r.get("hmm_v3b_independent") is not None]
        if hmm_indep:
            hmm_i_agg = _aggregate_track_group(hmm_indep)
            hmm_m_list = [r["hmm_v3b_merged"] for r in recs if r.get("hmm_v3b_merged") is not None]
            hmm_m_agg = _aggregate_track_group(hmm_m_list) if hmm_m_list else None
            ds_entry["hmm_v3b_independent"] = hmm_i_agg
            ds_entry["hmm_v3b_merged"] = hmm_m_agg
            hmm_pv = hmm_m_agg if (ds in MULTI_OBJECT_MERGE_DATASETS and hmm_m_agg is not None) else hmm_i_agg
            if hmm_pv.get("n_objects", 0) > 0:
                macro_hmm_jf.append(float(hmm_pv["J_and_F"]))

        per_dataset[ds] = ds_entry

    macro: dict[str, Any] = {
        "datasets": sorted(by_ds.keys()),
        "independent_J": float(np.mean(macro_indep_j)) if macro_indep_j else None,
        "independent_F": float(np.mean(macro_indep_f)) if macro_indep_f else None,
        "independent_J_and_F": float(np.mean(macro_indep_jf)) if macro_indep_jf else None,
        "protocol_primary_J_and_F": float(np.mean(macro_official_jf)) if macro_official_jf else None,
    }
    if macro_hmm_jf:
        macro["hmm_v3b_protocol_primary_J_and_F"] = float(np.mean(macro_hmm_jf))

    return {
        "schema_version": 1,
        "note": (
            "Internal full-length streaming benchmark (100% from-scratch, 512^2 square input, "
            "Full-Resolution DAVIS/LVOS/SA-V). Do not mix `chunk4` (semi-online) with `strict` "
            "(strictly causal N=1). External comparisons require official toolkits and DAVIS 480p."
        ),
        "config": dict(config_meta),
        "macro": macro,
        "datasets": per_dataset,
    }


def compute_config_hash(cfg_dict: Mapping[str, Any]) -> str:
    payload = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def merge_shard_outputs(out_dir: Path) -> dict[str, Any]:
    """Merge `shard_*_of_*.objects.json` files produced by ranks `0..N-1` into unified `summary.json`."""
    shard_files = sorted(out_dir.glob("shard_*_of_*.objects.json"))
    if not shard_files:
        raise FileNotFoundError(f"No shard_*_of_*.objects.json files found in {out_dir}")

    payloads = [json.loads(p.read_text()) for p in shard_files]
    num_shards = int(payloads[0]["num_shards"])
    cfg_hash = str(payloads[0]["config"]["config_hash"])
    seen_shards: set[int] = set()
    all_records: list[dict[str, Any]] = []
    seen_vid_objs: set[tuple[str, str, int]] = set()
    total_wall_s = 0.0
    max_shard_wall_s = 0.0
    total_forwards = 0

    for p, pl in zip(shard_files, payloads):
        if int(pl["num_shards"]) != num_shards:
            raise ValueError(f"Shard count mismatch in {p}: {pl['num_shards']} != {num_shards}")
        if str(pl["config"]["config_hash"]) != cfg_hash:
            raise ValueError(f"Config hash mismatch in {p}: {pl['config']['config_hash']} != {cfg_hash}")
        s_idx = int(pl["shard_idx"])
        if s_idx in seen_shards:
            raise ValueError(f"Duplicate shard index {s_idx} in {out_dir}")
        seen_shards.add(s_idx)
        total_wall_s += float(pl.get("wall_s", 0.0))
        max_shard_wall_s = max(max_shard_wall_s, float(pl.get("wall_s", 0.0)))
        total_forwards += int(pl.get("total_forwards", 0))
        for rec in pl["object_records"]:
            key = (str(rec["dataset"]), str(rec["video_id"]), int(rec["object_id"]))
            if key in seen_vid_objs:
                raise ValueError(f"Duplicate video/object {key} across shards")
            seen_vid_objs.add(key)
            all_records.append(rec)

    missing = sorted(set(range(num_shards)) - seen_shards)
    if missing:
        raise RuntimeError(f"Missing shards in {out_dir}: {missing} (expected 0..{num_shards - 1})")

    merged_cfg = dict(payloads[0]["config"])
    merged_cfg["merged_from_shards"] = num_shards
    merged_cfg["total_shard_wall_s"] = round(total_wall_s, 3)
    merged_cfg["max_shard_wall_s"] = round(max_shard_wall_s, 3)
    merged_cfg["total_forwards"] = total_forwards
    summary = aggregate_streaming_metrics(all_records, config_meta=merged_cfg)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Concatenate per-frame JSONL shards in deterministic shard order if present
    jsonl_shards = sorted(out_dir.glob("per_frame.shard_*_of_*.jsonl"))
    if len(jsonl_shards) == num_shards:
        with (out_dir / "per_frame.jsonl").open("w") as dst:
            for jp in jsonl_shards:
                with jp.open("r") as src:
                    for line in src:
                        dst.write(line)
    return summary


# =============================================================================
# 7. Built-In Comprehensive CPU-Only Self-Test (`--self-test`)
# =============================================================================


class _BidirectionalDummyVOSModel(nn.Module):
    """Non-trivial deterministic bidirectional dummy model (mixes ALL frames in the input window!).

    Used in `--self-test` to prove bitwise causality: because the model mixes EVERY frame
    inside its input window (just like `CorrHyena4DV3`'s bidirectional trunk), ANY future-frame
    leak into `window(t)` would immediately corrupt predictions at `<= t`!
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(4, 1, kernel_size=3, padding=1)
        self.occ_head = nn.Linear(3, 1)
        self.iou_head = nn.Linear(3, 1)
        with torch.no_grad():
            self.proj.weight.fill_(0.0)
            self.proj.weight[0, 0, 1, 1] = 6.0   # Red channel carries synthetic target signal
            self.proj.weight[0, 1, 1, 1] = -2.0  # Green channel carries distractor signal
            self.proj.weight[0, 3, 1, 1] = 0.5   # Prompt spatial prior
            self.proj.bias.fill_(-2.5)
            self.occ_head.weight.copy_(torch.tensor([[4.0, -1.0, 0.5]]))
            self.occ_head.bias.copy_(torch.tensor([-0.5]))
            self.iou_head.weight.copy_(torch.tensor([[2.0, 0.0, 0.0]]))
            self.iou_head.bias.copy_(torch.tensor([0.2]))

    def forward(
        self,
        frames: torch.Tensor,         # (B, T, 3, H, W)
        prompt_mask: torch.Tensor,    # (B, 1, H, W)
        *,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, T, _, H, W = frames.shape
        # Deliberately mix ALL frames in the window (bidirectional mean!) so any future frame
        # leaked into window(t) changes logits at t!
        win_ctx = frames.mean(dim=1, keepdim=True)  # (B, 1, 3, H, W)
        mixed = 0.90 * frames + 0.10 * win_ctx
        pm_exp = prompt_mask.unsqueeze(1).expand(B, T, 1, H, W)
        x = torch.cat([mixed, pm_exp], dim=2).reshape(B * T, 4, H, W)
        logits = self.proj(x).reshape(B, T, 1, H, W)
        pooled = mixed.mean(dim=(-2, -1))  # (B, T, 3)
        occ = self.occ_head(pooled)        # (B, T, 1)
        piou = torch.sigmoid(self.iou_head(pooled))
        return {"mask_logits": logits, "occ_logits": occ, "pred_iou": piou}


def run_self_test(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    val_manifest_path: Path = DEFAULT_VAL_MANIFEST,
    val_blocklist_path: Path = DEFAULT_VAL_BLOCKLIST,
) -> dict[str, Any]:
    """Run exhaustive CPU-only verification of firewall, real val counts, causality, zero-GT, merge & shards."""
    report: dict[str, Any] = {}

    # 1. Frozen `val_videos.json` SHA-256 firewall + real full-length disk dataset counts
    tasks_off, fw = discover_val_videos(
        ALL_DATASETS,
        data_root=data_root,
        val_manifest_path=val_manifest_path,
        val_blocklist_path=val_blocklist_path,
        protocol="official",
        sav_fps=6,
    )
    tasks_int, _ = discover_val_videos(
        ("davis2017",),
        data_root=data_root,
        val_manifest_path=val_manifest_path,
        val_blocklist_path=val_blocklist_path,
        protocol="internal",
        sav_fps=6,
    )
    by_ds_vids: dict[str, int] = defaultdict(int)
    by_ds_objs: dict[str, int] = defaultdict(int)
    by_ds_frames: dict[str, int] = defaultdict(int)
    by_ds_max_f: dict[str, int] = defaultdict(int)
    for t in tasks_off:
        by_ds_vids[t.dataset] += 1
        by_ds_objs[t.dataset] += t.n_objects
        by_ds_frames[t.dataset] += t.n_frames
        by_ds_max_f[t.dataset] = max(by_ds_max_f[t.dataset], t.n_frames)

    assert by_ds_vids == {"davis2017": 30, "lvos_v2": 140, "sav": 155}, f"Unexpected video counts: {dict(by_ds_vids)}"
    assert by_ds_objs == {"davis2017": 61, "lvos_v2": 239, "sav": 293}, f"Unexpected object counts: {dict(by_ds_objs)}"
    assert by_ds_frames["davis2017"] == 1999
    assert by_ds_frames["lvos_v2"] == 66056 and by_ds_max_f["lvos_v2"] == 2140
    davis_int_objs = sum(t.n_objects for t in tasks_int)
    assert len(tasks_int) == 30 and davis_int_objs == 66, f"Expected DAVIS internal 30/66, got {len(tasks_int)}/{davis_int_objs}"
    india_off = [t for t in tasks_off if t.dataset == "davis2017" and t.video_id == "india"][0]
    india_int = [t for t in tasks_int if t.video_id == "india"][0]
    assert india_off.object_ids == (1, 2, 3) and india_int.object_ids == (1, 2, 3, 4, 5, 6, 7, 8)
    report["dataset_audit"] = {
        "val_manifest_sha256": fw.val_manifest_sha256[:16],
        "videos": dict(by_ds_vids),
        "objects_official": dict(by_ds_objs),
        "davis_objects_internal": davis_int_objs,
        "lvos_max_frames": by_ds_max_f["lvos_v2"],
    }

    # 2. Deterministic memory selection (W=8, W=16, min_gap=4, tie-break recency, spread, T'<W no-pad)
    hist = [
        PastFrameRecord(frame_idx=i, fed_pos=i, frame_u8=torch.zeros((3, 8, 8), dtype=torch.uint8), q_score=q, occ_prob=q, pred_area_in=50)
        for i, q in enumerate(
            [0.95, 0.90, 0.20, 0.99, 0.99, 0.10, 0.85, 0.80, 0.99, 0.50, 0.60, 0.70], start=1
        )
    ]
    sel_w8 = select_memory_indices(hist, max_mem=6, mem_recent=2, mem_min_gap=4, policy="quality")
    assert sel_w8 == sorted(sel_w8) and len(sel_w8) <= 6
    assert sel_w8[-2:] == [10, 11]  # r=2 most recent always included
    # All older chosen indices must have >= 4 fed_pos gap from every other chosen index
    for a in range(len(sel_w8)):
        for b in range(a + 1, len(sel_w8)):
            if not (sel_w8[a] >= 10 and sel_w8[b] >= 10):
                assert abs(hist[sel_w8[a]].fed_pos - hist[sel_w8[b]].fed_pos) >= 4
    # T' < W startup returns exact len(history) with zero duplicate padding
    assert select_memory_indices(hist[:3], max_mem=6, mem_recent=2, mem_min_gap=4, policy="quality") == [0, 1, 2]
    sel_spread = select_memory_indices(hist, max_mem=6, mem_recent=2, mem_min_gap=4, policy="spread")
    assert sel_spread == sorted(sel_spread) and len(sel_spread) == 6 and len(set(sel_spread)) == 6
    report["memory_selection"] = {"w8_quality": sel_w8, "w8_spread": sel_spread}

    # 3. Bitwise causality check (W=8 AND W=16) with bidirectional dummy model + HMM-v3b!
    model = _BidirectionalDummyVOSModel().eval()
    h_syn, w_syn, t_syn = 32, 32, 24
    rng = np.random.default_rng(2026)
    base_frames = []
    gt_seq: dict[int, np.ndarray] = {}
    for ti in range(t_syn):
        arr = np.zeros((h_syn, w_syn, 3), dtype=np.uint8)
        arr[:, :, 2] = np.uint8(20 + (ti * 5) % 100)
        # Absence gap on frames 8..11, reappearance on 12..23!
        if not (8 <= ti <= 11):
            y0 = 6 + (ti % 5)
            x0 = 6 + (ti % 5)
            arr[y0 : y0 + 12, x0 : x0 + 12, 0] = 240
            m = np.zeros((h_syn, w_syn), dtype=bool)
            m[y0 : y0 + 12, x0 : x0 + 12] = True
        else:
            m = np.zeros((h_syn, w_syn), dtype=bool)
        base_frames.append(arr)
        gt_seq[ti] = m

    t_cut = 14
    corrupt_frames = list(base_frames)
    for ti in range(t_cut + 1, t_syn):
        corrupt_frames[ti] = rng.integers(0, 256, size=(h_syn, w_syn, 3), dtype=np.uint8)

    causality_diffs: dict[str, float] = {}
    for win_w in (8, 16):
        cfg_w = SlidingWindowConfig(window_size=win_w, mem_recent=2, mem_min_gap=4, img_size=32, dtype="float32")
        ad_clean = SlidingWindowStreamingAdapter(model, cfg_w, device="cpu")
        ad_corr = SlidingWindowStreamingAdapter(model, cfg_w, device="cpu")
        pm_in = resize_mask_bool_to_square(gt_seq[0], 32)
        ad_clean.reset(resize_rgb_u8_to_square(base_frames[0], 32), pm_in, 0)
        ad_corr.reset(resize_rgb_u8_to_square(corrupt_frames[0], 32), pm_in, 0)
        max_diff_le_cut = 0.0
        for ti in range(1, t_syn):
            l1, o1, inf1 = ad_clean.step_strict(resize_rgb_u8_to_square(base_frames[ti], 32), ti)
            l2, o2, inf2 = ad_corr.step_strict(resize_rgb_u8_to_square(corrupt_frames[ti], 32), ti)
            if ti <= t_cut:
                d = max(
                    float((l1 - l2).abs().max().item()),
                    abs(o1 - o2),
                    abs(inf1["q_score"] - inf2["q_score"]),
                )
                max_diff_le_cut = max(max_diff_le_cut, d)
                assert inf1["mem_indices"] == inf2["mem_indices"]
                assert all(mi < ti for mi in inf1["mem_indices"])
        assert max_diff_le_cut == 0.0, f"Causality leak at W={win_w}: diff={max_diff_le_cut}"
        causality_diffs[f"W{win_w}_max_diff_le_tcut"] = max_diff_le_cut
    report["causality"] = causality_diffs

    # 4. Zero-GT firewall during `infer_video()` + exact metric scoring (`reapp_J`, `@5`, `absent_FP`, `flicker`, buckets, Pro6k parity)
    tmp_home_root = _REPO_ROOT / ".cache" / "eval_vos_streaming_tmp"
    tmp_home_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vos_stream_selftest_", dir=tmp_home_root) as td:
        td_p = Path(td)
        fpaths = []
        for ti, arr in enumerate(base_frames):
            fp = td_p / f"{ti:05d}.png"
            Image.fromarray(arr, mode="RGB").save(fp)
            fpaths.append(fp)

        class _PoisonGTLoader(VideoGTLoader):
            def __init__(self) -> None:
                super().__init__(dataset="synthetic", video_id="syn0", orig_hw=(h_syn, w_syn), palette_paths={})
                self.armed = True

            def load_frame_gt(self, frame_idx: int, object_id: int) -> np.ndarray:
                if self.armed:
                    raise AssertionError("GT accessed during infer_video!")
                self.read_count += 1
                return gt_seq[frame_idx]

        poison_gt = _PoisonGTLoader()
        vin = VideoInferenceInput(
            dataset="davis2017",
            video_id="syn0",
            recording_key="davis2017:syn0",
            frame_paths=tuple(fpaths),
            frame_stems=tuple(f"{i:05d}" for i in range(t_syn)),
            orig_hw=(h_syn, w_syn),
            eval_frame_indices=tuple(range(t_syn)),
            fps=6.0,
            objects=(ObjectInferencePrompt(object_id=1, prompt_frame_idx=0, prompt_mask=gt_seq[0]),),
            allow_multi_object_merge=True,
        )
        cfg_syn = SlidingWindowConfig(window_size=8, mem_recent=2, mem_min_gap=4, img_size=32, dtype="float32")
        res = infer_video(
            vin,
            lambda: SlidingWindowStreamingAdapter(model, cfg_syn, device="cpu"),
            mode="strict",
            img_size=32,
            enable_hmm_v3b=True,
        )
        assert poison_gt.read_count == 0, "GT loader was touched during infer_video!"
        poison_gt.armed = False
        obj_recs, rows = score_video(res, poison_gt, score_device="cpu")
        assert poison_gt.read_count == t_syn - 1
        assert len(rows) == t_syn - 1
        agg = aggregate_streaming_metrics(obj_recs, config_meta={"mode": "strict", "config_hash": "selftest"})
        ds_ind = agg["datasets"]["davis2017"]["independent"]
        assert ds_ind["reapp_n"] == 12 and ds_ind["reapp_at_5_n"] == 5 and ds_ind["absent_n"] == 4
        assert ds_ind["J_and_F"] > 0.85
        report["zero_gt_and_metrics"] = {
            "gt_reads_during_infer": 0,
            "gt_reads_during_score": poison_gt.read_count,
            "J_and_F": round(ds_ind["J_and_F"], 4),
            "reapp_J": round(ds_ind["reapp_J"], 4),
            "reapp_J_at_5": round(ds_ind["reapp_J_at_5"], 4),
            "absent_FP": round(ds_ind["absent_FP"], 4),
        }

        # 5. Multi-object palette merge round-trip + GPU/tensor bitpacking & packed POPCNT IoU + rolling batch parity
        p1 = np.zeros((16, 16), dtype=np.float32)
        p2 = np.zeros((16, 16), dtype=np.float32)
        p1[2:8, 2:8] = 0.9
        p2[6:12, 6:12] = 0.7
        p2[10:14, 10:14] = 0.85
        pal = merge_object_probs_palette({1: p1, 2: p2}, threshold=0.5)
        assert np.all(pal[2:8, 2:8] == 1)      # Obj 1 wins overlap (0.9 > 0.7)
        assert np.all(pal[10:14, 10:14] == 2)  # Disjoint obj 2 preserved
        assert np.all(pal[0:2, 0:2] == 0)      # Background preserved

        for odd_hw in ((17, 19), (32, 32), (63, 129)):
            m_a = rng.random(odd_hw) > 0.45
            m_b = rng.random(odd_hw) > 0.45
            pa_np = pack_bool_mask(m_a)
            pb_np = pack_bool_mask(m_b)
            pa_t, pb_t = pack_bool_masks_tensor(torch.from_numpy(np.stack([m_a, m_b], axis=0)))
            assert np.array_equal(pa_np, pa_t) and np.array_equal(pb_np, pb_t), f"Bitpack mismatch on {odd_hw}"
            assert _packed_binary_iou(pa_t, pb_t) == _binary_iou(m_a, m_b), f"Packed IoU mismatch on {odd_hw}"

        # Rolling multi-video batch (`video_batch=2`) bit-exact match vs single `infer_video` on mixed-length videos
        vin_short16 = dataclasses.replace(
            vin,
            video_id="syn16",
            recording_key="davis2017:syn16",
            frame_paths=vin.frame_paths[:16],
            frame_stems=vin.frame_stems[:16],
            eval_frame_indices=tuple(range(16)),
        )
        res_single16 = infer_video(
            vin_short16,
            lambda: SlidingWindowStreamingAdapter(model, cfg_syn, device="cpu"),
            mode="strict",
            img_size=32,
            enable_hmm_v3b=True,
        )
        batched_out = dict(
            iter_infer_videos_batched(
                [vin, vin_short16],
                lambda: SlidingWindowStreamingAdapter(model, cfg_syn, device="cpu"),
                mode="strict",
                img_size=32,
                enable_hmm_v3b=True,
                video_batch=2,
                max_batch_objs=4,
            )
        )
        assert set(batched_out.keys()) == {0, 1}
        for fi, pk in res.indep_masks_packed[1].items():
            assert np.array_equal(pk, batched_out[0].indep_masks_packed[1][fi])
        for fi, pk in res_single16.indep_masks_packed[1].items():
            assert np.array_equal(pk, batched_out[1].indep_masks_packed[1][fi])

        # 6. Strict `weights_only=True` EMA checkpoint loader (refuses fallback + catches missing keys)
        ckpt_p = td_p / "dummy.pt"
        torch.save({"ema_state_dict": model.state_dict(), "step": 42}, ckpt_p)
        sd_ema = load_checkpoint_state_dict(ckpt_p, which="ema")
        assert len(sd_ema) == len(model.state_dict())
        try:
            load_checkpoint_state_dict(ckpt_p, which="raw")
            raise AssertionError("Expected KeyError when raw model_state_dict missing")
        except KeyError:
            pass

        # 7. Multi-GPU 8-shard LPT partition covers 100% of 325 val videos with 0 duplicates + merge exactness
        sharded_keys: list[str] = []
        shard_loads: list[int] = []
        for r in range(8):
            st = partition_tasks_lpt(tasks_off, r, 8)
            sharded_keys.extend(t.recording_key for t in st)
            shard_loads.append(sum(t.estimated_work for t in st))
        assert len(sharded_keys) == 325 and len(set(sharded_keys)) == 325
        # Verify merge_shard_outputs round-trip
        m_dir = td_p / "merge_test"
        m_dir.mkdir()
        for r in range(2):
            rec_r = dict(obj_recs[0])
            rec_r["video_id"] = f"syn_{r}"
            rec_r["recording_key"] = f"davis2017:syn_{r}"
            (m_dir / f"shard_{r}_of_2.objects.json").write_text(
                json.dumps(
                    {
                        "shard_idx": r,
                        "num_shards": 2,
                        "config": {"config_hash": "abc123", "mode": "strict"},
                        "wall_s": 1.5,
                        "total_forwards": 23,
                        "object_records": [rec_r],
                    }
                )
            )
        merged_sum = merge_shard_outputs(m_dir)
        assert merged_sum["datasets"]["davis2017"]["n_videos"] == 2
        assert abs(merged_sum["datasets"]["davis2017"]["independent"]["J_and_F"] - ds_ind["J_and_F"]) < 1e-12
        report["sharding_8gpu"] = {
            "total_videos": len(sharded_keys),
            "min_load": min(shard_loads),
            "max_load": max(shard_loads),
            "imbalance_ratio": round(max(shard_loads) / max(1, min(shard_loads)), 4),
        }

        # 7b. Exact <1e-12 Pro6k metric parity (edge cases: 0 disappear, end-of-video 1f reapp, multi-disappear <10f, 1f const age, Chan OLS vs np.polyfit)
        def _mk_track_case(
            gt_vis_seq: list[bool], pred_match_seq: list[bool], *, prompt_idx: int = 0, hw_c: tuple[int, int] = (32, 32)
        ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
            t_len_c = len(gt_vis_seq)
            gt_arr = np.zeros((t_len_c + 1, hw_c[0], hw_c[1]), dtype=np.uint8)
            pr_arr = np.zeros((t_len_c + 1, hw_c[0], hw_c[1]), dtype=np.uint8)
            gt_arr[0, 4:20, 4:20] = 1
            pr_arr[0, 4:20, 4:20] = 1
            gt_d: dict[int, np.ndarray] = {}
            pr_d: dict[int, np.ndarray] = {}
            for k_i, (gv, pm) in enumerate(zip(gt_vis_seq, pred_match_seq), start=1):
                if gv:
                    gt_arr[k_i, 4:20, 4:20] = 1
                if pm:
                    pr_arr[k_i, 4:20, 4:20] = 1 if gv else 1
                elif gv:
                    # Partial overlap when mismatch on visible frame (gives J&F strictly in (0, 1))
                    pr_arr[k_i, 4:14, 4:20] = 1
                gt_d[k_i + prompt_idx] = gt_arr[k_i] == 1
                pr_d[k_i + prompt_idx] = pack_bool_mask(pr_arr[k_i] == 1)
            s_idx = [k_i + prompt_idx for k_i in range(1, t_len_c + 1)]
            summ, _, _ = _score_mask_track(
                scored_frame_indices=s_idx,
                prompt_frame_idx=prompt_idx,
                fps=6.0,
                orig_hw=hw_c,
                pred_packed=pr_d,
                gt_masks=gt_d,
                bound_th=0.008,
                max_workers=1,
            )
            return summ, gt_arr, pr_arr

        # (a) 0 disappearances
        s_a, _, _ = _mk_track_case([True] * 12, [True, False] * 6)
        agg_a = _aggregate_track_group([s_a])
        assert agg_a["num_reappear_events"] == 0 and agg_a["JF_reappear@1"] is None and agg_a["JF_reappear@10"] is None
        # (b) single-frame disappearance + 1-frame reappearance at video end -> @1 == @5 == @10
        s_b, _, _ = _mk_track_case([True, True, False, True], [True, True, False, False])
        agg_b = _aggregate_track_group([s_b])
        assert agg_b["num_reappear_events"] == 1
        assert agg_b["JF_reappear@1"] == agg_b["JF_reappear@5"] == agg_b["JF_reappear@10"]
        # (c) multiple disappearances within 10 frames + absent FP (>0.1% area = 256/1024 = 25%)
        s_c, _, _ = _mk_track_case(
            [True, False, True, True, False, True, False, True, True, True, True, True],
            [True, True, False, True, False, True, True, False, True, True, False, True],
        )
        # (d) 1-frame constant-age edge case -> decay_slope_per_100f is None
        s_d, _, _ = _mk_track_case([True], [True])
        assert _aggregate_track_group([s_d])["decay_slope_per_100f"] is None

        # Compare multi-object Chan OLS merge & Pro6k metrics directly against np.polyfit + Pro6k reference formulas
        agg_abc = _aggregate_track_group([s_a, s_b, s_c])
        # Direct Pro6k reference over (s_a, s_b, s_c)
        pro6k_path = _REPO_ROOT / ".cache/video_model_repo/hyena_attn_128m/src/optim/streaming_vos_eval.py"
        max_pro6k_err = 0.0
        if pro6k_path.is_file():
            import importlib.util
            spec_p = importlib.util.spec_from_file_location("_pro6k_stream_ref", str(pro6k_path))
            assert spec_p is not None and spec_p.loader is not None
            mod_p = importlib.util.module_from_spec(spec_p)
            sys.modules["_pro6k_stream_ref"] = mod_p
            spec_p.loader.exec_module(mod_p)
            from second_opt.vos.metrics import compute_boundary_f1, compute_jaccard
            fns_p = mod_p.MetricFns(
                evaluate_video=None,
                aggregate=None,
                jaccard=lambda g, p: compute_jaccard(p, g),
                contour_f=lambda g, p, bound_th=0.008: compute_boundary_f1(p, g, bound_th=bound_th),
                sequence_jf_gpu=None,
            )
            ref_rows = []
            for gt_v, pr_m in (
                ([True] * 12, [True, False] * 6),
                ([True, True, False, True], [True, True, False, False]),
                (
                    [True, False, True, True, False, True, False, True, True, True, True, True],
                    [True, True, False, True, False, True, True, False, True, True, False, True],
                ),
            ):
                _, g_arr, p_arr = _mk_track_case(gt_v, pr_m)
                ref_rows.extend(
                    mod_p.compute_extended_object_metrics(
                        g_arr, p_arr, [1], {1: 0}, exclude_last_frame=False, fns=fns_p
                    )
                )
            ref_agg = mod_p.aggregate_extended_metrics(ref_rows)
            for k_w, k_p in (
                ("JF_reappear@1", "JF_reappear@1"),
                ("JF_reappear@5", "JF_reappear@5"),
                ("JF_reappear@10", "JF_reappear@10"),
                ("decay_slope_per_100f", "decay_slope_per_100f"),
                ("absent_fp_rate_0p1pct", "absent_fp_rate"),
            ):
                err = abs(float(agg_abc[k_w]) - float(ref_agg[k_p]))
                max_pro6k_err = max(max_pro6k_err, err)
                assert err < 1e-12, f"Pro6k parity mismatch on {k_w}: walnut={agg_abc[k_w]} vs pro6k={ref_agg[k_p]}"
            for ak in ("1-25", "26-50", "51-100", "101-200", "201-inf"):
                vw, vp = agg_abc["JF_by_age"][ak], ref_agg["JF_by_age"][ak]
                assert (vw is None) == (vp is None)
                if vw is not None and vp is not None:
                    err = abs(float(vw) - float(vp))
                    max_pro6k_err = max(max_pro6k_err, err)
                    assert err < 1e-12
        report["pro6k_metric_parity"] = {
            "max_abs_err": max_pro6k_err,
            "reappear_events": agg_abc["num_reappear_events"],
            "decay_slope_per_100f": round(float(agg_abc["decay_slope_per_100f"]), 6),
            "absent_fp_rate_0p1pct": round(float(agg_abc["absent_fp_rate_0p1pct"]), 6),
        }

    # 8. Real DAVIS `india` short smoke (first 6 frames) in BOTH `official` (3 objs) & `internal` (8 objs), `strict` & `chunk4`
    for proto_name, task_obj, exp_objs, run_mode in (
        ("official_strict", india_off, 3, "strict"),
        ("internal_chunk4", india_int, 8, "chunk4"),
    ):
        vin_full, gt_full = task_obj.build_inputs()
        vin_short = dataclasses.replace(
            vin_full,
            frame_paths=vin_full.frame_paths[:6],
            frame_stems=vin_full.frame_stems[:6],
            eval_frame_indices=tuple(range(6)),
        )
        cfg_d = SlidingWindowConfig(window_size=8, mem_recent=2, mem_min_gap=4, img_size=64, dtype="float32")
        res_d = infer_video(
            vin_short,
            lambda: SlidingWindowStreamingAdapter(model, cfg_d, device="cpu"),
            mode=run_mode,  # type: ignore[arg-type]
            img_size=64,
        )
        recs_d, rows_d = score_video(res_d, gt_full, score_device="cpu")
        assert len(recs_d) == exp_objs and len(rows_d) == 5 * exp_objs
        report[f"real_davis_india_{proto_name}"] = {
            "n_objects": len(recs_d),
            "n_scored_rows": len(rows_d),
            "n_forwards": res_d.n_forwards,
        }

    report["status"] = "ALL_SELF_TESTS_PASSED"
    return report


# =============================================================================
# 8. CLI Entrypoint
# =============================================================================


def _parse_shard(spec: str) -> tuple[int, int]:
    parts = spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Expected --shard r/N (e.g. 0/8), got {spec!r}")
    r, n = int(parts[0]), int(parts[1])
    if n <= 0 or not (0 <= r < n):
        raise ValueError(f"Invalid shard {spec!r}: require 0 <= r < N")
    return r, n


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Zero-leak full-length streaming VOS evaluator (Mode A: W=8 / W=16)")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only self-test suite and exit")
    ap.add_argument("--merge-shards", type=Path, default=None, help="Merge shard_*_of_*.objects.json in this dir")
    ap.add_argument("--ckpt", type=Path, default=None, help="Checkpoint path (.pt)")
    ap.add_argument("--which", choices=sorted(STATE_DICT_KEYS), default="ema")
    ap.add_argument("--datasets", type=str, default="davis2017,lvos_v2,sav", help="Comma-separated dataset subset")
    ap.add_argument("--mode", choices=("strict", "chunk4"), default="strict")
    ap.add_argument("--window", type=int, default=8, help="Sliding window size W (8 for T=8 arms, 16 for T=16 arms)")
    ap.add_argument("--mem-recent", type=int, default=2, help="Recent predicted frames pinned in memory M(t)")
    ap.add_argument("--mem-min-gap", type=int, default=4, help="Minimum fed-frame gap between selected memory frames")
    ap.add_argument("--mem-policy", choices=MEM_POLICIES, default="quality")
    ap.add_argument(
        "--mem-num-key",
        type=int,
        default=0,
        help="Number of pinned keyframe slots for --mem-policy two_timescale (0 = auto max(2, round(0.4*cap)))",
    )
    ap.add_argument("--quality-source", choices=("fg_conf", "pred_iou"), default="fg_conf")
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--tta", choices=("none", "hflip", "ms640", "hflip_ms640"), default="none")
    ap.add_argument(
        "--tta-fusion",
        choices=TTA_FUSION_MODES,
        default="mean",
        help="TTA H-flip fusion mode ('mean' legacy equal avg, 'conf_clamped' Gen 9 Eval-v3 confidence-clamped)",
    )
    ap.add_argument(
        "--ms640-weight",
        type=float,
        default=0.5,
        help="Blend weight on 640x640 view for ms640/hflip_ms640 TTA (0.5 legacy equal avg, 0.65 Eval-v3)",
    )
    ap.add_argument("--hmm", choices=("none", "v3b"), default="none", help="Optional causal online HMM-v3b secondary keys")
    ap.add_argument("--sav-fps", type=int, choices=(6, 24), default=6)
    ap.add_argument("--protocol", choices=("official", "internal", "both"), default="official")
    ap.add_argument("--bound-th", type=float, default=0.008)
    ap.add_argument("--shard", type=str, default="0/1", help="Shard spec r/N (e.g. 0/8 .. 7/8)")
    ap.add_argument("--max-videos", type=int, default=0, help="Optional cap per shard for quick smoke tests (0 = all)")
    ap.add_argument("--save-png", action="store_true", help="Save native-resolution predicted PNG masks")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument(
        "--rgb-norm",
        choices=("auto", "imagenet", "minus1_1", "none"),
        default="auto",
        help="Input RGB standardization ('auto' reads checkpoint metadata, defaulting to 'imagenet')",
    )
    ap.add_argument(
        "--no-imagenet-norm",
        dest="imagenet_norm",
        action="store_false",
        default=True,
        help="Disable RGB standardization (legacy [0,1] A/B comparison; overrides --rgb-norm auto)",
    )
    ap.add_argument("--device", type=str, default="auto", help="'auto', 'cuda:0', or 'cpu'")
    ap.add_argument("--hyena-backend", choices=("auto", "triton", "pytorch"), default="auto")
    ap.add_argument(
        "--video-batch",
        type=int,
        default=0,
        help="Concurrent videos batched per GPU forward (0=auto: 4 on CUDA, 1 on CPU)",
    )
    ap.add_argument("--max-batch-objs", type=int, default=8, help="Max objects per batched GPU forward call")
    ap.add_argument(
        "--score-workers",
        type=int,
        default=0,
        help="CPU threads for OpenCV distanceTransform & image decode (0=auto: 16 single-shard, 8 multi-shard)",
    )
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    ap.add_argument("--val-blocklist", type=Path, default=DEFAULT_VAL_BLOCKLIST)
    ap.add_argument("--out", type=Path, default=None, help="Output directory for summary.json & per_frame.jsonl")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    if args.self_test:
        rep = run_self_test(
            data_root=args.data_root,
            val_manifest_path=args.val_manifest,
            val_blocklist_path=args.val_blocklist,
        )
        print(json.dumps(rep, indent=2))
        return

    if args.merge_shards is not None:
        summary = merge_shard_outputs(args.merge_shards)
        print(json.dumps(summary["macro"], indent=2))
        return

    if args.ckpt is None or args.out is None:
        raise SystemExit("Both --ckpt and --out are required unless using --self-test or --merge-shards")

    shard_idx, num_shards = _parse_shard(args.shard)
    if args.device == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    video_batch = int(args.video_batch) if int(args.video_batch) > 0 else (4 if dev.type == "cuda" else 1)
    max_batch_objs = max(1, int(args.max_batch_objs))
    score_workers = int(args.score_workers) if int(args.score_workers) > 0 else (8 if num_shards > 1 else 16)
    torch.set_num_threads(min(4, max(1, (os.cpu_count() or 8) // max(1, num_shards))))

    ds_list = [s.strip() for s in args.datasets.split(",") if s.strip()]
    if args.protocol == "both" and num_shards > 1:
        raise ValueError("--protocol both is only supported for single-shard (--shard 0/1) runs")
    primary_proto: Literal["official", "internal"] = "official" if args.protocol == "both" else args.protocol
    all_tasks, firewall = discover_val_videos(
        ds_list,
        data_root=args.data_root,
        val_manifest_path=args.val_manifest,
        val_blocklist_path=args.val_blocklist,
        protocol=primary_proto,
        sav_fps=args.sav_fps,
    )
    my_tasks = partition_tasks_lpt(all_tasks, shard_idx, num_shards)
    if int(args.max_videos) > 0:
        my_tasks = my_tasks[: int(args.max_videos)]

    model, ckpt_meta = load_streaming_model(
        args.ckpt,
        which=args.which,
        device=dev,
        hyena_backend=args.hyena_backend,
    )
    eff_rgb_norm: Literal["imagenet", "minus1_1", "none"]
    if not bool(args.imagenet_norm):
        eff_rgb_norm = "none"
    elif args.rgb_norm == "auto":
        c_rn = str(ckpt_meta.get("ckpt_rgb_norm", "imagenet")).strip().lower()
        eff_rgb_norm = "minus1_1" if c_rn == "minus1_1" else "imagenet"
    else:
        eff_rgb_norm = args.rgb_norm  # type: ignore[assignment]
    sw_cfg = SlidingWindowConfig(
        window_size=int(args.window),
        mem_recent=int(args.mem_recent),
        mem_min_gap=int(args.mem_min_gap),
        mem_policy=args.mem_policy,
        mem_num_key=int(args.mem_num_key),
        quality_source=args.quality_source,
        img_size=int(args.img_size),
        tta=args.tta,
        tta_fusion=args.tta_fusion,
        ms640_weight=float(args.ms640_weight),
        dtype=args.dtype,
        imagenet_norm=(eff_rgb_norm != "none"),
        rgb_norm=eff_rgb_norm,
    )

    def _make_cfg_meta(proto_label: str) -> dict[str, Any]:
        cm: dict[str, Any] = {
            **ckpt_meta,
            "datasets": ds_list,
            "mode": args.mode,
            "causality": "strict_causal_n1" if args.mode == "strict" else "semi_online_chunk4",
            "window_size": sw_cfg.window_size,
            "mem_recent": sw_cfg.mem_recent,
            "mem_min_gap": sw_cfg.mem_min_gap,
            "mem_policy": sw_cfg.mem_policy,
            "quality_source": sw_cfg.quality_source,
            "img_size": sw_cfg.img_size,
            "tta": sw_cfg.tta,
            "dtype": sw_cfg.dtype,
            "imagenet_norm": bool(sw_cfg.imagenet_norm),
            "rgb_norm": str(sw_cfg.rgb_norm),
            "max_videos": int(args.max_videos),
            "hmm": args.hmm,
            "sav_fps": int(args.sav_fps),
            "protocol": proto_label,
            "bound_th": float(args.bound_th),
            "val_manifest_sha256": firewall.val_manifest_sha256,
        }
        if sw_cfg.mem_policy == "two_timescale" or sw_cfg.mem_num_key != 0:
            cm["mem_num_key"] = int(sw_cfg.mem_num_key)
        if sw_cfg.tta_fusion != "mean":
            cm["tta_fusion"] = str(sw_cfg.tta_fusion)
        if abs(float(sw_cfg.ms640_weight) - 0.5) > 1e-12:
            cm["ms640_weight"] = float(sw_cfg.ms640_weight)
        cm["config_hash"] = compute_config_hash(cm)
        return cm

    cfg_meta = _make_cfg_meta(primary_proto)

    primary_out = (args.out / "official") if args.protocol == "both" else args.out
    primary_out.mkdir(parents=True, exist_ok=True)
    png_dir = (primary_out / "preds_png") if args.save_png else None
    jsonl_path = (
        primary_out / f"per_frame.shard_{shard_idx}_of_{num_shards}.jsonl"
        if num_shards > 1
        else primary_out / "per_frame.jsonl"
    )

    t_start = time.perf_counter()
    all_obj_records: list[dict[str, Any]] = []
    rows_by_video: dict[tuple[str, str], list[dict[str, Any]]] = {}
    recs_by_video: dict[tuple[str, str], list[dict[str, Any]]] = {}
    fwds_by_video: dict[tuple[str, str], int] = {}
    oids_by_video: dict[tuple[str, str], tuple[int, ...]] = {}
    total_forwards = 0

    with eval_eager_guard(model):
        with jsonl_path.open("w") as jf:
            # Build strictly GT-isolated inputs lazily per rolling window? Building metadata/prompt masks for
            # <= 70 videos per shard is tiny (~50 MB) and guarantees `gt_loader` is NEVER passed to inference!
            built_pairs = [task.build_inputs() for task in my_tasks]
            all_vins = [p[0] for p in built_pairs]
            all_gts = [p[1] for p in built_pairs]
            completed_count = 0

            # Overlap CPU `score_video()` (1 video at a time) with GPU `iter_infer_videos_batched()`!
            with ThreadPoolExecutor(max_workers=1) as score_pool:
                pending_scores: list[tuple[int, VideoTask, Any]] = []

                def _drain_one(t_idx: int, task_d: VideoTask, fut: Any) -> None:
                    nonlocal completed_count
                    obj_recs, rows = fut.result()
                    all_obj_records.extend(obj_recs)
                    if args.protocol == "both":
                        vkey = (task_d.dataset, task_d.video_id)
                        recs_by_video[vkey] = obj_recs
                        rows_by_video[vkey] = rows
                        oids_by_video[vkey] = task_d.object_ids
                    for row in rows:
                        jf.write(json.dumps(row, separators=(",", ":")) + "\n")
                    completed_count += 1
                    if completed_count == 1 or completed_count % 10 == 0 or completed_count == len(my_tasks):
                        elapsed = time.perf_counter() - t_start
                        print(
                            f"[shard {shard_idx}/{num_shards}] {completed_count}/{len(my_tasks)} "
                            f"{task_d.dataset}:{task_d.video_id} ({task_d.n_frames}f x {task_d.n_objects}obj) "
                            f"fwds={total_forwards} elapsed={elapsed:.1f}s",
                            flush=True,
                        )

                for v_idx, res in iter_infer_videos_batched(
                    all_vins,
                    lambda: SlidingWindowStreamingAdapter(model, sw_cfg, device=dev),
                    mode=args.mode,
                    img_size=sw_cfg.img_size,
                    enable_hmm_v3b=(args.hmm == "v3b"),
                    save_png_dir=png_dir,
                    video_batch=video_batch,
                    max_batch_objs=max_batch_objs,
                    io_workers=score_workers,
                ):
                    gt_loader = all_gts[v_idx]
                    task = my_tasks[v_idx]
                    assert gt_loader.read_count == 0, "Zero-leak invariant violated: GT read during infer_video!"
                    total_forwards += res.n_forwards
                    if args.protocol == "both":
                        fwds_by_video[(task.dataset, task.video_id)] = res.n_forwards
                    # Keep at most 2 completed results queued for CPU scoring so RAM stays tightly bounded
                    while len(pending_scores) >= 2:
                        old_i, old_t, old_f = pending_scores.pop(0)
                        _drain_one(old_i, old_t, old_f)
                    fut = score_pool.submit(
                        score_video,
                        res,
                        gt_loader,
                        bound_th=float(args.bound_th),
                        score_device="cpu",
                        max_workers=score_workers,
                    )
                    pending_scores.append((v_idx, task, fut))

                for old_i, old_t, old_f in pending_scores:
                    _drain_one(old_i, old_t, old_f)

            # Deterministic ordering of object records regardless of rolling-pool finish order
            all_obj_records.sort(key=lambda r: (str(r["dataset"]), str(r["video_id"]), int(r["object_id"])))

        wall_s = time.perf_counter() - t_start
        if num_shards > 1:
            shard_payload = {
                "shard_idx": shard_idx,
                "num_shards": num_shards,
                "config": cfg_meta,
                "wall_s": round(wall_s, 3),
                "total_forwards": total_forwards,
                "object_records": all_obj_records,
            }
            shard_path = primary_out / f"shard_{shard_idx}_of_{num_shards}.objects.json"
            shard_path.write_text(json.dumps(shard_payload, indent=2) + "\n")
            print(f"Wrote {shard_path} ({len(all_obj_records)} objects, {wall_s:.1f}s)", flush=True)
        else:
            cfg_meta["wall_s"] = round(wall_s, 3)
            cfg_meta["total_forwards"] = total_forwards
            summary = aggregate_streaming_metrics(all_obj_records, config_meta=cfg_meta)
            (primary_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"[{primary_proto}] " + json.dumps(summary["macro"]), flush=True)

        # In `--protocol both`, reuse bit-identical videos and evaluate ONLY differing videos (e.g., DAVIS `india` 8-obj)!
        if args.protocol == "both":
            t_int0 = time.perf_counter()
            int_tasks, _ = discover_val_videos(
                ds_list,
                data_root=args.data_root,
                val_manifest_path=args.val_manifest,
                val_blocklist_path=args.val_blocklist,
                protocol="internal",
                sav_fps=args.sav_fps,
            )
            if int(args.max_videos) > 0:
                int_tasks = int_tasks[: int(args.max_videos)]
            int_out = args.out / "internal"
            int_out.mkdir(parents=True, exist_ok=True)
            int_png_dir = (int_out / "preds_png") if args.save_png else None
            int_recs: list[dict[str, Any]] = []
            int_fwds = 0
            reused = 0
            rerun = 0
            with (int_out / "per_frame.jsonl").open("w") as jf_int:
                for task in int_tasks:
                    vkey = (task.dataset, task.video_id)
                    if (
                        task.dataset != "davis2017"
                        and vkey in recs_by_video
                        and oids_by_video[vkey] == task.object_ids
                    ):
                        int_recs.extend(recs_by_video[vkey])
                        int_fwds += fwds_by_video[vkey]
                        for row in rows_by_video[vkey]:
                            jf_int.write(json.dumps(row, separators=(",", ":")) + "\n")
                        reused += 1
                    else:
                        vin, gt_loader = task.build_inputs()
                        res = infer_video(
                            vin,
                            lambda: SlidingWindowStreamingAdapter(model, sw_cfg, device=dev),
                            mode=args.mode,
                            img_size=sw_cfg.img_size,
                            enable_hmm_v3b=(args.hmm == "v3b"),
                            save_png_dir=int_png_dir,
                            max_batch_objs=max_batch_objs,
                            io_workers=score_workers,
                        )
                        assert gt_loader.read_count == 0
                        int_fwds += res.n_forwards
                        obj_recs, rows = score_video(
                            res, gt_loader, bound_th=float(args.bound_th), score_device="cpu", max_workers=score_workers
                        )
                        int_recs.extend(obj_recs)
                        for row in rows:
                            jf_int.write(json.dumps(row, separators=(",", ":")) + "\n")
                        rerun += 1
            int_meta = _make_cfg_meta("internal")
            int_meta["wall_s"] = round(wall_s + (time.perf_counter() - t_int0), 3)
            int_meta["incremental_wall_s"] = round(time.perf_counter() - t_int0, 3)
            int_meta["reused_identical_videos"] = reused
            int_meta["rerun_differing_videos"] = rerun
            int_meta["total_forwards"] = int_fwds
            int_summary = aggregate_streaming_metrics(int_recs, config_meta=int_meta)
            (int_out / "summary.json").write_text(json.dumps(int_summary, indent=2) + "\n")
            print(f"[internal reused={reused} rerun={rerun}] " + json.dumps(int_summary["macro"]), flush=True)


if __name__ == "__main__":
    main()
