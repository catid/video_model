"""Video-Native Multi-Root VOS Dataset & Paired Augmentation Pipeline (`edge_vos_v1` schema).

Seamlessly loads BOTH:
  1. Standard file-based `edge_vos_v1` manifests (DAVIS-17, MOSE, YTVOS-19, `autolabel_vos`), AND
  2. Zero-extraction `os.pread` USTAR TAR + on-the-fly COCO RLE manifests (`storage: "ustar_tar"`
     for `labeled_video_release`: `train_v2` 23.7k clips + `exp_4k_v1` 623 native-4K clips).

Key guarantees:
  - Pure PIL + NumPy + PyTorch (zero OpenCV/pycocotools dependency).
  - Multi-root path resolution cached ONCE per video in `__init__` (zero per-frame `stat()`).
  - Strict video-native clip sampling (`clip_len >= 2`), NEAREST-only mask interpolation,
    official DAVIS/autolabel void-255 safety, mid-video entering object support, and
    native-resolution ground-truth validation.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
import torchvision.transforms.functional as TF

from src.data.rle import decode_coco_rle
from src.data.tar_vos_reader import (
    PreadFilePool,
    _is_positive_mask_obs,
    _is_void_region_ignore_track,
    _normalize_track_id,
    _track_frame_pos_map,
    build_part_whole_lineage_map,
    decode_coco_rle_roi,
    has_part_whole_hierarchy,
    load_tar_clip_rgb_and_masks,
)


def _extract_file_video_lineage_map(video: Mapping[str, Any]) -> Dict[str, Set[str]]:
    """Extract transitive part-whole lineage map from optional file-based video metadata (O(1) when absent)."""
    raw_tracks = video.get("tracks")
    raw_map = video.get("parent_track_id_map")
    if raw_map is None:
        raw_map = video.get("track_parents")
    if not raw_tracks and not raw_map:
        return {}

    synth_tracks: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    if isinstance(raw_tracks, Sequence) and not isinstance(raw_tracks, (str, bytes)):
        track_dicts = [tr for tr in raw_tracks if isinstance(tr, Mapping)]
        if track_dicts and has_part_whole_hierarchy(track_dicts):
            return build_part_whole_lineage_map(track_dicts)

    if isinstance(raw_map, Mapping) and raw_map:
        referenced_parents: Set[str] = set()
        for child_raw, parent_raw in raw_map.items():
            cid = _normalize_track_id(child_raw)
            if cid is None:
                continue
            seen_ids.add(cid)
            if isinstance(parent_raw, (list, tuple, set, frozenset)):
                p_list = [p for p in (_normalize_track_id(x) for x in parent_raw) if p is not None and p != cid]
                referenced_parents.update(p_list)
                synth_tracks.append({"id": cid, "parent_track_ids": p_list})
            else:
                pid = _normalize_track_id(parent_raw)
                if pid is not None and pid != cid:
                    referenced_parents.add(pid)
                    synth_tracks.append({"id": cid, "parent_track_id": pid})
                else:
                    synth_tracks.append({"id": cid, "parent_track_id": None})
        for pid in sorted(referenced_parents - seen_ids):
            synth_tracks.append({"id": pid, "parent_track_id": None})
        if synth_tracks and has_part_whole_hierarchy(synth_tracks):
            return build_part_whole_lineage_map(synth_tracks)
    return {}


def _validate_prob(name: str, value: float) -> float:
    val = float(value)
    if (not math.isfinite(val)) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {value}")
    return val

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_MEAN_4D = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
_STD_4D = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

DEFAULT_EDGE_DATA_ROOT = Path(os.environ.get("EDGE_VIDEO_DATA_ROOT", "/home/catid/edge_video_env/data"))
DEFAULT_AUTOLABEL_DATA_ROOT = Path(os.environ.get("AUTOLABEL_DATA_ROOT", "/home/catid/distill_vos_env/data"))
DEFAULT_LABELED_RELEASE_ROOT = Path(
    os.environ.get("AUTOLABEL_RELEASE_ROOT", "/home/catid/distill_vos_env/data/labeled_video_release")
)

# Balanced multi-dataset resampling weights for Wave 1 (DAVIS-17 + MOSE + YTVOS-19 + autolabel_vos).
# Note: `train_distill_v2_clips.json` embeds its own `recommended_dataset_weights` for the 23.7k-clip corpus.
DEFAULT_DISTILL_DATASET_WEIGHTS: Dict[str, int] = {
    "davis17": 5,
    "mose": 2,
    "ytvos19": 1,
    "autolabel_video": 3,
    "autolabel_unified": 2,
    "autolabel_v2": 1,
    "autolabel_4k": 2,
}


def load_manifest_with_meta(manifest_path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load an `edge_vos_v1` manifest JSON and return ``(videos, metadata_dict)``."""
    with open(manifest_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and "videos" in data:
        meta = {k: v for k, v in data.items() if k != "videos"}
        return list(data["videos"]), meta
    if isinstance(data, list):
        return list(data), {}
    raise ValueError(f"Unrecognized manifest format in {manifest_path}")


def load_manifest(manifest_path: str | Path) -> List[Dict[str, Any]]:
    """Load `edge_vos_v1` manifest JSON and return list of video metadata dicts."""
    videos, _ = load_manifest_with_meta(manifest_path)
    return videos


def resolve_video_data_root(
    video: Mapping[str, Any],
    *,
    primary_root: Path,
    manifest_meta: Mapping[str, Any],
    extra_dataset_roots: Optional[Mapping[str, str | Path]] = None,
    autolabel_root: Optional[Path] = None,
    edge_root: Optional[Path] = None,
    verify_exists: bool = True,
) -> Path:
    """Resolve the filesystem root for one video entry once at dataset initialization.

    Supports both standard file-based entries (`frames[0]["image_rel"]`) and zero-extraction
    `storage == "ustar_tar"` entries (`jsonl_rel`).
    """
    is_tar = video.get("storage") == "ustar_tar"
    if is_tar:
        probe_rel = str(video.get("jsonl_rel", ""))
        if not probe_rel:
            return primary_root
    else:
        frames = video.get("frames") or []
        if not frames:
            return primary_root
        probe_rel = str(frames[0]["image_rel"])

    if Path(probe_rel).is_absolute():
        return Path("/")

    ds_name = str(video.get("dataset", ""))
    candidates: List[Path] = []
    seen: set[str] = set()

    def _add(root_val: Any) -> None:
        if not root_val:
            return
        p = Path(str(root_val))
        key = str(p)
        if key not in seen:
            seen.add(key)
            candidates.append(p)

    _add(primary_root)
    _add(video.get("data_root"))
    if extra_dataset_roots and ds_name in extra_dataset_roots:
        _add(extra_dataset_roots[ds_name])
    m_ds_roots = manifest_meta.get("dataset_roots")
    if isinstance(m_ds_roots, Mapping) and ds_name in m_ds_roots:
        _add(m_ds_roots[ds_name])
    _add(manifest_meta.get("data_root"))
    if is_tar:
        _add(DEFAULT_LABELED_RELEASE_ROOT)
    _add(autolabel_root or DEFAULT_AUTOLABEL_DATA_ROOT)
    _add(edge_root or DEFAULT_EDGE_DATA_ROOT)

    if not verify_exists:
        return candidates[0] if candidates else primary_root

    for cand in candidates:
        if (cand / probe_rel).is_file():
            return cand

    tried = ", ".join(str(c / probe_rel) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate media for video {video.get('uid', '<unknown>')} "
        f"(dataset={ds_name!r}, storage={video.get('storage', 'files')!r}, probe={probe_rel!r}). Tried: {tried}"
    )


def resolve_frame_file(root: Path, rel_path: str | Path) -> Path:
    """Join ``root`` and ``rel_path``, handling absolute paths cleanly."""
    p = Path(rel_path)
    return p if p.is_absolute() else (root / p)


def _read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def _read_mask_uint8(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if not arr.flags.writeable:
        arr = arr.copy()
    return arr


def _normalize_rgb_clip(rgb_uint8_thwc: np.ndarray) -> torch.Tensor:
    """Convert uint8 ``[T, H, W, 3]`` -> ImageNet-normalized float32 ``[T, 3, H, W]`` in one vectorized op."""
    t = torch.from_numpy(rgb_uint8_thwc).permute(0, 3, 1, 2).to(dtype=torch.float32)
    t.div_(255.0)
    t.sub_(_MEAN_4D)
    t.div_(_STD_4D)
    return t


def _normalize_rgb_tensor(rgb_uint8_hwc: np.ndarray) -> torch.Tensor:
    """Convert uint8 ``[H, W, 3]`` -> ImageNet-normalized float32 ``[3, H, W]``."""
    t = torch.from_numpy(rgb_uint8_hwc).permute(2, 0, 1).to(dtype=torch.float32)
    t.div_(255.0)
    t.sub_(_MEAN_4D[0])
    t.div_(_STD_4D[0])
    return t


def vos_worker_init_fn(worker_id: int) -> None:
    """Deterministic per-worker RNG seeding for Python ``random`` and NumPy."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


_SOURCE_FAMILY_PREFIXES: Tuple[str, ...] = ("davis", "mose", "ytvos", "autolabel")


def parse_source_weights(
    spec: Optional[Union[str, Mapping[str, Any]]],
) -> Dict[str, float]:
    """Parse ``--source-weights`` CLI string or YAML mapping into ``{source: float_multiplier}``.

    Examples:
      - ``""`` / ``None`` -> ``{}`` (disabled; exact legacy sampling with 0 extra RNG draws)
      - ``"mose:2.5,davis:1.5,autolabel:1.5"`` -> ``{"mose": 2.5, "davis": 1.5, "autolabel": 1.5}``
      - ``{"mose": 2.5, "davis17": 1.5}`` -> ``{"mose": 2.5, "davis17": 1.5}``
    """
    if spec is None:
        return {}
    out: Dict[str, float] = {}
    if isinstance(spec, Mapping):
        for raw_k, raw_v in spec.items():
            k = str(raw_k).strip().lower()
            if not k:
                raise ValueError(f"Empty source name in source_weights mapping: {spec!r}")
            if k in out:
                raise ValueError(f"Duplicate source key {k!r} in source_weights: {spec!r}")
            try:
                val = float(raw_v)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric weight for source {k!r} in source_weights: {raw_v!r}"
                ) from exc
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"source_weights[{k!r}] must be finite and >= 0.0, got {val!r}"
                )
            out[k] = val
        return out

    raw = str(spec).strip()
    if not raw or raw.lower() in ("none", "null", "off"):
        return {}
    for item in raw.split(","):
        tok = item.strip()
        if not tok:
            raise ValueError(f"Empty entry in --source-weights={spec!r}")
        if ":" not in tok:
            raise ValueError(
                f"Malformed --source-weights entry {tok!r}; expected 'source:multiplier' (e.g. 'mose:2.5')"
            )
        raw_k, raw_v = tok.split(":", 1)
        k = raw_k.strip().lower()
        if not k:
            raise ValueError(f"Empty source key in --source-weights entry {tok!r}")
        if k in out:
            raise ValueError(f"Duplicate source key {k!r} in --source-weights={spec!r}")
        try:
            val = float(raw_v.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid float multiplier in --source-weights entry {tok!r}"
            ) from exc
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"source_weights[{k!r}] must be finite and >= 0.0, got {val!r}"
            )
        out[k] = val
    return out


def resolve_source_weight_multiplier(
    dataset_name: str,
    source_weights: Mapping[str, float],
) -> Tuple[float, Optional[str]]:
    """Resolve floating-point sampling multiplier for ``dataset_name``.

    Precedence:
      1. Exact lowercase match (e.g. ``autolabel_4k`` overrides ``autolabel``).
      2. Longest family/prefix match (e.g. ``davis`` matches ``davis17``, ``ytvos`` matches
         ``ytvos19``, ``autolabel`` matches ``autolabel_v2``/``autolabel_4k``/``autolabel_video``/
         ``autolabel_unified``, or generic ``<key>_*`` prefix).
      3. Default ``(1.0, None)``.
    """
    if not source_weights:
        return 1.0, None
    ds_low = str(dataset_name).strip().lower()
    if ds_low in source_weights:
        return float(source_weights[ds_low]), ds_low

    best_key: Optional[str] = None
    best_len = -1
    for k in source_weights:
        k_low = str(k).strip().lower()
        matched = ds_low.startswith(k_low + "_") or (
            k_low in _SOURCE_FAMILY_PREFIXES and ds_low.startswith(k_low)
        )
        if matched and len(k_low) > best_len:
            best_key = k_low
            best_len = len(k_low)
    if best_key is not None:
        return float(source_weights[best_key]), best_key
    return 1.0, None


# Wave-23 Candidate 3a: Source-adaptive per-augmentation probability multipliers (clamped to [0, 1]).
# Strictly multiplicative: a disabled knob (base_prob == 0.0) ALWAYS stays 0.0!
DEFAULT_ADAPTIVE_SOURCE_AUG_SCALES: Dict[str, Dict[str, float]] = {
    "davis": {
        "camera_affine_prob": 1.25,
        "copy_paste_prob": 1.15,
        "occluder_sweep_prob": 1.15,
        "video_photo_aug_prob": 1.25,
        "grayscale_prob": 1.25,
        "temporal_color_drift_prob": 1.25,
        "video_degrade_prob": 1.25,
    },
    "mose": {
        "copy_paste_prob": 1.25,
        "occluder_sweep_prob": 1.25,
        "lookalike_paste_prob": 1.25,
        "temporal_boomerang_prob": 1.15,
    },
    "ytvos": {
        "copy_paste_prob": 1.15,
        "occluder_sweep_prob": 1.15,
        "var_stride_prob": 1.15,
    },
    "autolabel": {
        "video_degrade_prob": 0.65,
        "prompt_mask_jitter_prob": 0.65,
        "var_stride_prob": 1.25,
        "temporal_boomerang_prob": 1.25,
    },
}


class DistributedWeightedSampler(Sampler[int]):
    """Deterministic DDP-sharded weighted sampler strictly for training splits.

    Draws a globally synchronized float64 inverse-CDF sequence seeded exclusively by
    ``seed + epoch`` (never mutating global RNG) and shards indices identically to
    ``DistributedSampler`` (`global_indices[rank : total_size : num_replicas]`).
    Zero-weight items are excluded prior to CDF construction so they have mathematically
    exact ``0.0`` sampling probability.
    """

    def __init__(
        self,
        weights: Union[Sequence[float], torch.Tensor],
        num_samples: Optional[int] = None,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
        drop_last: bool = True,
    ) -> None:
        super().__init__()
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        if self.num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0 <= self.rank < self.num_replicas):
            raise ValueError(f"Invalid rank {rank} for num_replicas={num_replicas}")

        w = torch.as_tensor(weights, dtype=torch.float64, device="cpu")
        if w.ndim != 1 or w.numel() == 0:
            raise ValueError(f"weights must be a non-empty 1D sequence, got shape {tuple(w.shape)}")
        if not bool(torch.isfinite(w).all().item()):
            raise ValueError("weights must contain only finite values")
        if bool((w < 0.0).any().item()):
            raise ValueError("weights must be non-negative")

        nz = torch.nonzero(w > 0.0, as_tuple=False).squeeze(1).to(dtype=torch.long)
        if nz.numel() == 0:
            raise ValueError("At least one sample weight must be strictly > 0.0")
        nz_w = w[nz]
        cdf = torch.cumsum(nz_w, dim=0) / nz_w.sum()
        cdf[-1] = 1.0

        self._nonzero_indices: torch.Tensor = nz
        self._cdf: torch.Tensor = cdf
        self.dataset_len: int = int(w.numel())

        n_total = self.dataset_len if num_samples is None else int(num_samples)
        if n_total < 1:
            raise ValueError(f"num_samples must be >= 1, got {n_total}")

        if self.drop_last and n_total % self.num_replicas != 0:
            self.num_samples = max(1, n_total // self.num_replicas)
        else:
            self.num_samples = int(math.ceil(n_total / float(self.num_replicas)))
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + self.epoch)
        u = torch.rand((self.total_size,), generator=g, dtype=torch.float64)
        pos = torch.searchsorted(self._cdf, u, right=True).clamp_(max=self._nonzero_indices.numel() - 1)
        global_indices = self._nonzero_indices[pos]
        rank_indices = global_indices[self.rank : self.total_size : self.num_replicas]
        return iter(rank_indices.tolist())


class VOSTrainClipDataset(Dataset):
    """Multi-dataset video-native training clip sampler for semi-supervised VOS & distillation.

    Seamlessly mixes file-based (`DAVIS-17`, `MOSE`, `YTVOS-19`, `autolabel_vos`) and
    zero-extraction `os.pread` TAR+RLE (`train_v2`, `exp_4k_v1`) videos in the same DataLoader.

    Each item returns a fixed-shape clip dict:
      - ``frames``: float32 ``[T, 3, crop_h, crop_w]`` (ImageNet-normalized)
      - ``masks``: long ``[T, crop_h, crop_w]`` (contiguous object IDs ``0..K``, void=``255``)
      - ``prompt_masks``: float32 ``[T, max_objects, crop_h, crop_w]`` (binary GT on prompt frame, 0 elsewhere)
      - ``has_prompt``: bool ``[T, max_objects]`` (True at each object's first visible frame in clip)
      - ``valid_objects``: bool ``[max_objects]``
      - ``uid``: str
      - ``dataset``: str
    """

    # Wave-22 opt-in defaults on class so `object.__new__(VOSTrainClipDataset)` test stubs stay 100% compatible.
    camera_affine_prob: float = 0.0
    camera_affine_max_deg: float = 15.0
    camera_affine_max_shear: float = 6.0
    camera_affine_aspect_range: Tuple[float, float] = (0.90, 1.11)
    camera_affine_pan_frac: float = 0.10
    camera_affine_zoom_drift: float = 0.14
    camera_affine_roll_drift_deg: float = 6.0
    copy_paste_prob: float = 0.0
    copy_paste_distractor_prob: float = 0.25
    copy_paste_occlude_prob: float = 0.55
    copy_paste_scale_range: Tuple[float, float] = (0.65, 1.35)
    copy_paste_feather_px: int = 1
    video_photo_aug_prob: float = 0.0
    grayscale_prob: float = 0.0
    temporal_color_drift_prob: float = 0.0
    video_degrade_prob: float = 0.0
    _has_video_photo_aug: bool = False
    var_stride_prob: float = 0.0
    var_stride_max_jump: int = 8
    prompt_mask_jitter_prob: float = 0.0
    prompt_mask_jitter_max_radius: int = 3
    # Wave-23 opt-in defaults on class so `object.__new__(VOSTrainClipDataset)` test stubs stay 100% compatible.
    occluder_sweep_prob: float = 0.0
    occluder_sweep_width_range: Tuple[float, float] = (0.45, 1.15)
    occluder_sweep_max_tilt_deg: float = 18.0
    occluder_sweep_feather_px: int = 1
    copy_paste_max_pastes: int = 1
    copy_paste_peer_scale_prob: float = 0.0
    adaptive_source_aug: bool = False
    adaptive_source_aug_scales: Optional[Dict[str, Dict[str, float]]] = None
    temporal_boomerang_prob: float = 0.0
    # Wave-27 long-horizon 6 fps defaults on class so `object.__new__(VOSTrainClipDataset)` stays compatible.
    long_horizon_min_frames: int = 60
    long_horizon_max_stride: int = 20
    long_horizon_short_prob: float = 0.25

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path = DEFAULT_EDGE_DATA_ROOT,
        clip_len: int = 8,
        crop_hw: Tuple[int, int] = (384, 640),
        max_objects: int = 3,
        max_stride: int = 5,
        reverse_prob: float = 0.25,
        dataset_weights: Optional[Mapping[str, int]] = None,
        samples_per_epoch: Optional[int] = None,
        seed: int = 42,
        *,
        tiny_zoom_prob: float = 0.0,
        tiny_zoom_scale_range: Tuple[float, float] = (1.35, 1.80),
        tiny_zoom_area_range: Tuple[float, float] = (2.0e-4, 2.5e-2),
        scale_jitter_prob: float = 0.0,
        scale_jitter_range: Tuple[float, float] = (0.70, 1.65),
        prompt_part_drop_prob: float = 0.0,
        prompt_part_drop_min_area_px: int = 512,
        prompt_part_drop_min_out_pixels: int = 64,
        prompt_part_drop_cut_range: Tuple[float, float] = (0.72, 0.88),
        synth_occlusion_prob: float = 0.0,
        synth_occlusion_len_range: Tuple[int, int] = (1, 3),
        synth_occlusion_full_prob: float = 0.65,
        synth_occlusion_cross_video_prob: float = 0.50,
        lookalike_paste_prob: float = 0.0,
        camera_affine_prob: float = 0.0,
        camera_affine_max_deg: float = 15.0,
        camera_affine_max_shear: float = 6.0,
        camera_affine_aspect_range: Tuple[float, float] = (0.90, 1.11),
        camera_affine_pan_frac: float = 0.10,
        camera_affine_zoom_drift: float = 0.14,
        camera_affine_roll_drift_deg: float = 6.0,
        copy_paste_prob: float = 0.0,
        copy_paste_distractor_prob: float = 0.25,
        copy_paste_occlude_prob: float = 0.55,
        copy_paste_scale_range: Tuple[float, float] = (0.65, 1.35),
        copy_paste_feather_px: int = 1,
        copy_paste_max_pastes: int = 1,
        copy_paste_peer_scale_prob: float = 0.0,
        video_photo_aug_prob: float = 0.0,
        grayscale_prob: float = 0.0,
        temporal_color_drift_prob: float = 0.0,
        video_degrade_prob: float = 0.0,
        var_stride_prob: float = 0.0,
        var_stride_max_jump: int = 8,
        prompt_mask_jitter_prob: float = 0.0,
        prompt_mask_jitter_max_radius: int = 3,
        occluder_sweep_prob: float = 0.0,
        occluder_sweep_width_range: Tuple[float, float] = (0.45, 1.15),
        occluder_sweep_max_tilt_deg: float = 18.0,
        occluder_sweep_feather_px: int = 1,
        adaptive_source_aug: bool = False,
        adaptive_source_aug_scales: Optional[Mapping[str, Mapping[str, float]]] = None,
        temporal_boomerang_prob: float = 0.0,
        temporal_stride_mix: bool = False,
        temporal_stride_choices: Tuple[int, ...] = (1, 2, 3, 4),
        long_horizon_min_frames: int = 60,
        long_horizon_max_stride: int = 20,
        long_horizon_short_prob: float = 0.25,
        exclude_nested_part_whole: bool = True,
        return_distractor_masks: bool = False,
        autolabel_data_root: Optional[str | Path] = None,
        dataset_roots: Optional[Mapping[str, str | Path]] = None,
        verify_roots: bool = True,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.autolabel_data_root = Path(autolabel_data_root) if autolabel_data_root else DEFAULT_AUTOLABEL_DATA_ROOT
        self.clip_len = int(clip_len)
        if self.clip_len < 2:
            raise ValueError(f"VOSTrainClipDataset is strictly video-native and requires clip_len >= 2, got {clip_len}")
        self.crop_h, self.crop_w = int(crop_hw[0]), int(crop_hw[1])
        if self.crop_h <= 0 or self.crop_w <= 0:
            raise ValueError(f"Invalid crop_hw: {crop_hw}")
        self.max_objects = max(int(max_objects), 1)
        self.max_stride = max(int(max_stride), 1)
        self.reverse_prob = float(reverse_prob)
        self.tiny_zoom_prob = float(tiny_zoom_prob)
        if not (0.0 <= self.tiny_zoom_prob <= 1.0):
            raise ValueError(f"tiny_zoom_prob must be in [0, 1], got {tiny_zoom_prob}")
        tz_s_lo, tz_s_hi = float(tiny_zoom_scale_range[0]), float(tiny_zoom_scale_range[1])
        if tz_s_lo < 1.0 or tz_s_hi < tz_s_lo:
            raise ValueError(
                f"tiny_zoom_scale_range must satisfy 1.0 <= lo <= hi, got {tiny_zoom_scale_range}"
            )
        self.tiny_zoom_scale_range = (tz_s_lo, tz_s_hi)
        tz_a_lo, tz_a_hi = float(tiny_zoom_area_range[0]), float(tiny_zoom_area_range[1])
        if tz_a_lo <= 0.0 or tz_a_hi < tz_a_lo or tz_a_hi > 1.0:
            raise ValueError(
                f"tiny_zoom_area_range must satisfy 0 < lo <= hi <= 1, got {tiny_zoom_area_range}"
            )
        self.tiny_zoom_area_range = (tz_a_lo, tz_a_hi)
        self.scale_jitter_prob = float(scale_jitter_prob)
        if not (0.0 <= self.scale_jitter_prob <= 1.0):
            raise ValueError(f"scale_jitter_prob must be in [0, 1], got {scale_jitter_prob}")
        sj_lo, sj_hi = float(scale_jitter_range[0]), float(scale_jitter_range[1])
        if sj_lo <= 0.1 or sj_hi < sj_lo:
            raise ValueError(
                f"scale_jitter_range must satisfy 0.1 < lo <= hi, got {scale_jitter_range}"
            )
        self.scale_jitter_range = (sj_lo, sj_hi)
        self.prompt_part_drop_prob = float(prompt_part_drop_prob)
        if not (0.0 <= self.prompt_part_drop_prob <= 1.0):
            raise ValueError(
                f"prompt_part_drop_prob must be in [0, 1], got {prompt_part_drop_prob}"
            )
        self.prompt_part_drop_min_area_px = max(int(prompt_part_drop_min_area_px), 1)
        self.prompt_part_drop_min_out_pixels = max(int(prompt_part_drop_min_out_pixels), 1)
        pp_lo, pp_hi = float(prompt_part_drop_cut_range[0]), float(prompt_part_drop_cut_range[1])
        if not (0.0 < pp_lo <= pp_hi < 1.0):
            raise ValueError(
                f"prompt_part_drop_cut_range must satisfy 0 < lo <= hi < 1, got {prompt_part_drop_cut_range}"
            )
        self.prompt_part_drop_cut_range = (pp_lo, pp_hi)
        self.synth_occlusion_prob = float(synth_occlusion_prob)
        if not (0.0 <= self.synth_occlusion_prob <= 1.0):
            raise ValueError(
                f"synth_occlusion_prob must be in [0, 1], got {synth_occlusion_prob}"
            )
        occ_lo, occ_hi = int(synth_occlusion_len_range[0]), int(synth_occlusion_len_range[1])
        if occ_lo < 1 or occ_hi < occ_lo:
            raise ValueError(
                f"synth_occlusion_len_range must satisfy 1 <= lo <= hi, got {synth_occlusion_len_range}"
            )
        self.synth_occlusion_len_range = (occ_lo, occ_hi)
        self.synth_occlusion_full_prob = float(synth_occlusion_full_prob)
        if not (0.0 <= self.synth_occlusion_full_prob <= 1.0):
            raise ValueError(
                f"synth_occlusion_full_prob must be in [0, 1], got {synth_occlusion_full_prob}"
            )
        self.synth_occlusion_cross_video_prob = float(synth_occlusion_cross_video_prob)
        if not (0.0 <= self.synth_occlusion_cross_video_prob <= 1.0):
            raise ValueError(
                f"synth_occlusion_cross_video_prob must be in [0, 1], got {synth_occlusion_cross_video_prob}"
            )
        self.lookalike_paste_prob = _validate_prob("lookalike_paste_prob", lookalike_paste_prob)
        # Wave-22 Pillar 1: Smooth Temporal Camera-Trajectory Affine
        self.camera_affine_prob = _validate_prob("camera_affine_prob", camera_affine_prob)
        self.camera_affine_max_deg = float(camera_affine_max_deg)
        if (not math.isfinite(self.camera_affine_max_deg)) or not (0.0 <= self.camera_affine_max_deg <= 45.0):
            raise ValueError(
                f"camera_affine_max_deg must be finite and in [0, 45], got {camera_affine_max_deg}"
            )
        self.camera_affine_max_shear = float(camera_affine_max_shear)
        if (not math.isfinite(self.camera_affine_max_shear)) or not (0.0 <= self.camera_affine_max_shear <= 20.0):
            raise ValueError(
                f"camera_affine_max_shear must be finite and in [0, 20], got {camera_affine_max_shear}"
            )
        ca_lo, ca_hi = float(camera_affine_aspect_range[0]), float(camera_affine_aspect_range[1])
        if (not math.isfinite(ca_lo)) or (not math.isfinite(ca_hi)) or not (0.5 <= ca_lo <= 1.0 <= ca_hi <= 2.0):
            raise ValueError(
                f"camera_affine_aspect_range must satisfy 0.5 <= lo <= 1.0 <= hi <= 2.0, got {camera_affine_aspect_range}"
            )
        self.camera_affine_aspect_range = (ca_lo, ca_hi)
        self.camera_affine_pan_frac = float(camera_affine_pan_frac)
        if (not math.isfinite(self.camera_affine_pan_frac)) or not (0.0 <= self.camera_affine_pan_frac <= 0.5):
            raise ValueError(
                f"camera_affine_pan_frac must be finite and in [0, 0.5], got {camera_affine_pan_frac}"
            )
        self.camera_affine_zoom_drift = float(camera_affine_zoom_drift)
        if (not math.isfinite(self.camera_affine_zoom_drift)) or not (0.0 <= self.camera_affine_zoom_drift <= 0.5):
            raise ValueError(
                f"camera_affine_zoom_drift must be finite and in [0, 0.5], got {camera_affine_zoom_drift}"
            )
        self.camera_affine_roll_drift_deg = float(camera_affine_roll_drift_deg)
        if (not math.isfinite(self.camera_affine_roll_drift_deg)) or not (
            0.0 <= self.camera_affine_roll_drift_deg <= 45.0
        ):
            raise ValueError(
                f"camera_affine_roll_drift_deg must be finite and in [0, 45], got {camera_affine_roll_drift_deg}"
            )
        # Wave-22 Pillar 2: Temporally-Coherent Cross-Video Multi-Object Copy-Paste / Crowd Synthesis
        self.copy_paste_prob = _validate_prob("copy_paste_prob", copy_paste_prob)
        self.copy_paste_distractor_prob = _validate_prob("copy_paste_distractor_prob", copy_paste_distractor_prob)
        self.copy_paste_occlude_prob = _validate_prob("copy_paste_occlude_prob", copy_paste_occlude_prob)
        cp_lo, cp_hi = float(copy_paste_scale_range[0]), float(copy_paste_scale_range[1])
        if (not math.isfinite(cp_lo)) or (not math.isfinite(cp_hi)) or not (0.2 <= cp_lo <= cp_hi <= 3.0):
            raise ValueError(
                f"copy_paste_scale_range must satisfy 0.2 <= lo <= hi <= 3.0, got {copy_paste_scale_range}"
            )
        self.copy_paste_scale_range = (cp_lo, cp_hi)
        self.copy_paste_feather_px = int(copy_paste_feather_px)
        if not (0 <= self.copy_paste_feather_px <= 3):
            raise ValueError(
                f"copy_paste_feather_px must be in [0, 3], got {copy_paste_feather_px}"
            )
        # Wave-23 Candidate 2: Multi-Paste Crowd Boost & Peer-Scale Crossing Dynamics
        self.copy_paste_max_pastes = int(copy_paste_max_pastes)
        if not (1 <= self.copy_paste_max_pastes <= 4):
            raise ValueError(
                f"copy_paste_max_pastes must be in [1, 4], got {copy_paste_max_pastes}"
            )
        self.copy_paste_peer_scale_prob = _validate_prob(
            "copy_paste_peer_scale_prob", copy_paste_peer_scale_prob
        )
        # Wave-22 Pillar 3: Video Photometric Drift, Grayscale & Sensor/Motion Degradation
        self.video_photo_aug_prob = _validate_prob("video_photo_aug_prob", video_photo_aug_prob)
        self.grayscale_prob = _validate_prob("grayscale_prob", grayscale_prob)
        self.temporal_color_drift_prob = _validate_prob("temporal_color_drift_prob", temporal_color_drift_prob)
        self.video_degrade_prob = _validate_prob("video_degrade_prob", video_degrade_prob)
        self._has_video_photo_aug = (
            self.video_photo_aug_prob > 0.0
            or self.grayscale_prob > 0.0
            or self.temporal_color_drift_prob > 0.0
            or self.video_degrade_prob > 0.0
        )
        # Wave-22 Pillar 4: Non-Uniform Variable Temporal Jumps & Prompt-Mask Boundary Jitter
        self.var_stride_prob = _validate_prob("var_stride_prob", var_stride_prob)
        self.var_stride_max_jump = int(var_stride_max_jump)
        if self.var_stride_max_jump < 2:
            raise ValueError(f"var_stride_max_jump must be >= 2, got {var_stride_max_jump}")
        self.prompt_mask_jitter_prob = _validate_prob("prompt_mask_jitter_prob", prompt_mask_jitter_prob)
        self.prompt_mask_jitter_max_radius = int(prompt_mask_jitter_max_radius)
        if not (1 <= self.prompt_mask_jitter_max_radius <= 4):
            raise ValueError(
                f"prompt_mask_jitter_max_radius must be in [1, 4], got {prompt_mask_jitter_max_radius}"
            )
        # Wave-23 Candidate 1: Moving Same-Clip Sweeping Partial-Occluder Strip
        self.occluder_sweep_prob = _validate_prob("occluder_sweep_prob", occluder_sweep_prob)
        osw_lo, osw_hi = float(occluder_sweep_width_range[0]), float(occluder_sweep_width_range[1])
        if (not math.isfinite(osw_lo)) or (not math.isfinite(osw_hi)) or not (0.15 <= osw_lo <= osw_hi <= 2.5):
            raise ValueError(
                f"occluder_sweep_width_range must satisfy 0.15 <= lo <= hi <= 2.5, got {occluder_sweep_width_range}"
            )
        self.occluder_sweep_width_range = (osw_lo, osw_hi)
        self.occluder_sweep_max_tilt_deg = float(occluder_sweep_max_tilt_deg)
        if (not math.isfinite(self.occluder_sweep_max_tilt_deg)) or not (
            0.0 <= self.occluder_sweep_max_tilt_deg <= 45.0
        ):
            raise ValueError(
                f"occluder_sweep_max_tilt_deg must be finite and in [0, 45], got {occluder_sweep_max_tilt_deg}"
            )
        self.occluder_sweep_feather_px = int(occluder_sweep_feather_px)
        if not (0 <= self.occluder_sweep_feather_px <= 3):
            raise ValueError(
                f"occluder_sweep_feather_px must be in [0, 3], got {occluder_sweep_feather_px}"
            )
        # Wave-23 Candidate 3: Adaptive Per-Source Augmentation Scaling & Long-Horizon Boomerang Sampling
        self.adaptive_source_aug = bool(adaptive_source_aug)
        if adaptive_source_aug_scales is not None:
            parsed_scales: Dict[str, Dict[str, float]] = {
                k: dict(v) for k, v in DEFAULT_ADAPTIVE_SOURCE_AUG_SCALES.items()
            }
            for src_k, knob_map in adaptive_source_aug_scales.items():
                sk = str(src_k).strip().lower()
                if not sk:
                    raise ValueError(f"Empty source key in adaptive_source_aug_scales: {adaptive_source_aug_scales!r}")
                entry = parsed_scales.get(sk, {})
                for knob_k, mult_v in knob_map.items():
                    mv = float(mult_v)
                    if (not math.isfinite(mv)) or mv < 0.0:
                        raise ValueError(
                            f"adaptive_source_aug_scales[{sk!r}][{knob_k!r}] must be finite and >= 0.0, got {mult_v!r}"
                        )
                    entry[str(knob_k)] = mv
                parsed_scales[sk] = entry
            self.adaptive_source_aug_scales = parsed_scales
        else:
            self.adaptive_source_aug_scales = None
        self.temporal_boomerang_prob = _validate_prob("temporal_boomerang_prob", temporal_boomerang_prob)
        self.temporal_stride_mix = bool(temporal_stride_mix)
        parsed_strides = tuple(sorted({int(s) for s in temporal_stride_choices}))
        if not parsed_strides or parsed_strides[0] < 1:
            raise ValueError(
                f"temporal_stride_choices must contain positive ints, got {temporal_stride_choices}"
            )
        self.temporal_stride_choices: Tuple[int, ...] = parsed_strides
        self.long_horizon_min_frames = int(long_horizon_min_frames)
        if self.long_horizon_min_frames < 2:
            raise ValueError(
                f"long_horizon_min_frames must be >= 2, got {long_horizon_min_frames}"
            )
        self.long_horizon_max_stride = int(long_horizon_max_stride)
        if self.long_horizon_max_stride < 0:
            raise ValueError(
                f"long_horizon_max_stride must be >= 0, got {long_horizon_max_stride}"
            )
        self.long_horizon_short_prob = _validate_prob(
            "long_horizon_short_prob", long_horizon_short_prob
        )
        self.exclude_nested_part_whole = bool(exclude_nested_part_whole)
        self.return_distractor_masks = bool(return_distractor_masks)
        self.base_seed = int(seed)
        self._pread_pool = PreadFilePool(max_open_fds=64)

        raw_videos, manifest_meta = load_manifest_with_meta(self.manifest_path)
        self.manifest_meta = manifest_meta

        # Determine dataset resampling weights (module defaults -> manifest recommendations -> caller overrides)
        merged_weights: Dict[str, int] = dict(DEFAULT_DISTILL_DATASET_WEIGHTS)
        rec_w = manifest_meta.get("recommended_dataset_weights")
        if isinstance(rec_w, Mapping):
            for k, v in rec_w.items():
                merged_weights[str(k)] = int(v)
        if dataset_weights is not None:
            for k, v in dataset_weights.items():
                merged_weights[str(k)] = int(v)
        self.dataset_weights = merged_weights

        # Cache resolved roots by (dataset, data_root, storage, jsonl_rel) to keep __init__ < 0.2s on 30k videos!
        root_cache: Dict[Tuple[str, str, str, str], Path] = {}

        self.videos: List[Dict[str, Any]] = []
        self.index_pool: List[int] = []
        for v in raw_videos:
            ds_name = str(v.get("dataset", ""))
            rep = int(self.dataset_weights.get(ds_name, 1))
            if rep <= 0:
                continue

            is_tar = v.get("storage") == "ustar_tar"
            if is_tar:
                n_frames = int(v.get("num_frames", 0))
                if n_frames < 2:
                    continue
                non_empty = [int(i) for i in (v.get("non_empty_frames") or ())]
                if not non_empty:
                    non_empty = list(range(n_frames))
            else:
                frames = v.get("frames", [])
                n_frames = len(frames)
                if n_frames < 2:
                    continue
                non_empty = [
                    idx
                    for idx, fr in enumerate(frames)
                    if any(0 < int(oid) < 255 for oid in fr.get("present_objects", []))
                ]
                if not non_empty:
                    continue

            cache_key = (
                ds_name,
                str(v.get("data_root", "")),
                str(v.get("storage", "files")),
                str(v.get("jsonl_rel", "")) if is_tar else "",
            )
            if is_tar and cache_key in root_cache:
                resolved_root = root_cache[cache_key]
            else:
                resolved_root = resolve_video_data_root(
                    v,
                    primary_root=self.data_root,
                    manifest_meta=manifest_meta,
                    extra_dataset_roots=dataset_roots,
                    autolabel_root=self.autolabel_data_root,
                    edge_root=DEFAULT_EDGE_DATA_ROOT,
                    verify_exists=verify_roots,
                )
                if is_tar:
                    root_cache[cache_key] = resolved_root

            v_copy = dict(v)
            v_copy["_num_frames"] = n_frames
            v_copy["_non_empty_indices"] = non_empty
            v_copy["_resolved_root"] = resolved_root
            vid_idx = len(self.videos)
            self.videos.append(v_copy)
            self.index_pool.extend([vid_idx] * rep)

        if not self.videos or not self.index_pool:
            raise ValueError(f"No valid training videos found in {manifest_path}")

        self.samples_per_epoch = int(samples_per_epoch) if samples_per_epoch is not None else len(self.index_pool)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def dataset_pool_counts(self) -> Dict[str, int]:
        """Return effective per-epoch video slot count by dataset name."""
        counts: Dict[str, int] = {}
        for vid_idx in self.index_pool:
            ds = str(self.videos[vid_idx].get("dataset", "unknown"))
            counts[ds] = counts.get(ds, 0) + 1
        return counts

    def compute_sample_weights(
        self,
        source_weights: Optional[Union[str, Mapping[str, Any]]],
        *,
        allow_unmatched: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, float]]:
        """Compute per-index float64 sampling weights for training-split source reweighting.

        Multiplies each slot in ``self.index_pool`` (which already reflects manifest
        ``recommended_dataset_weights``) by the resolved floating-point source multiplier so
        fractional values (e.g. ``mose:2.5,davis:1.5,autolabel:1.5``) are realized exactly
        without integer rounding and without modifying baseline relative ratios of untouched
        datasets.

        Returns:
          - ``weights``: ``torch.float64`` tensor of shape ``[len(self)]``
          - ``resolved_multipliers``: ``{dataset_name: multiplier}``
          - ``effective_shares``: ``{dataset_name: analytical_sampling_probability}``
        """
        parsed = parse_source_weights(source_weights)
        n_items = len(self)
        pool_len = len(self.index_pool)

        present_ds = sorted({str(self.videos[v_idx].get("dataset", "unknown")) for v_idx in self.index_pool})
        matched_keys: set[str] = set()
        resolved_mult: Dict[str, float] = {}
        for ds_name in present_ds:
            mult, mkey = resolve_source_weight_multiplier(ds_name, parsed)
            resolved_mult[ds_name] = mult
            if mkey is not None:
                matched_keys.add(mkey)

        if parsed and not allow_unmatched:
            unmatched = sorted(k for k in parsed if k not in matched_keys)
            if unmatched:
                raise ValueError(
                    f"source_weights key(s) {unmatched} matched no dataset in training manifest "
                    f"(available datasets: {present_ds})"
                )

        # Build per-slot weights aligned 1:1 with __getitem__(idx) -> index_pool[idx % pool_len]
        per_pool_w = [
            resolved_mult[str(self.videos[v_idx].get("dataset", "unknown"))]
            for v_idx in self.index_pool
        ]
        if n_items == pool_len:
            weights = torch.tensor(per_pool_w, dtype=torch.float64)
        else:
            weights = torch.tensor(
                [per_pool_w[i % pool_len] for i in range(n_items)],
                dtype=torch.float64,
            )

        total_w = float(weights.sum().item())
        if not math.isfinite(total_w) or total_w <= 0.0:
            raise ValueError(
                f"source_weights={parsed!r} produced zero total sampling weight across {present_ds}"
            )

        weight_by_ds: Dict[str, float] = {ds_name: 0.0 for ds_name in present_ds}
        for i in range(n_items):
            ds_name = str(self.videos[self.index_pool[i % pool_len]].get("dataset", "unknown"))
            weight_by_ds[ds_name] += resolved_mult[ds_name]
        effective_shares = {ds_name: weight_by_ds[ds_name] / total_w for ds_name in present_ds}
        return weights, resolved_mult, effective_shares

    @staticmethod
    def _extract_video_fps(video: Mapping[str, Any]) -> Optional[float]:
        """Return explicit finite clip FPS if provided in manifest metadata, else None."""
        for key in ("fps", "effective_fps", "sample_fps"):
            raw = video.get(key)
            if raw is not None:
                try:
                    val = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val) and val > 0.0:
                    return val
        return None

    def _resolve_long_horizon_max_stride(self, video: Mapping[str, Any], n: int, t: int) -> int:
        """Wave-27: Compute expanded long-horizon stride cap for long high-FPS clips (`n >= 60`).

        Returns `0` (exact legacy behavior, zero extra RNG draws) whenever:
          - Long-horizon scaling is disabled (`long_horizon_max_stride <= 0`), OR
          - `n < long_horizon_min_frames` (default 60: all `<=32f` `v3_clean` clips stay bit-exact!), OR
          - Clip is low-FPS (`<= 2.5 fps`, via explicit `fps` metadata or legacy `1.5 fps`
            `reid__*` `v3_clean` naming when `fps` is omitted).
        Otherwise returns `min(cap, (n - 1) // max(1, t - 1))` (with `cap <= 20`, proportionally
        scaled if explicit intermediate FPS is present, defaulting to `20` at `>= 6 fps`).
        """
        lh_cap = int(self.long_horizon_max_stride)
        if lh_cap <= 0 or n < int(self.long_horizon_min_frames) or t <= 1:
            return 0
        fps = self._extract_video_fps(video)
        if fps is not None:
            if fps <= 2.5:
                return 0
            fps_cap = max(5, int(round(5.0 * (fps / 1.5))))
            lh_cap = min(lh_cap, fps_cap)
        else:
            vid_id = str(video.get("video_id") or "")
            uid = str(video.get("uid") or "")
            if vid_id.startswith("reid__") or uid.startswith("reid__") or "/reid__" in uid:
                return 0
        fit_cap = (n - 1) // max(1, t - 1)
        return min(lh_cap, fit_cap)

    def _sample_var_stride_indices(
        self,
        n: int,
        t: int,
        non_empty: List[int],
        rng: random.Random,
        long_horizon_max_stride: int = 0,
    ) -> List[int]:
        """Wave-22 Pillar 4a (+ Wave-27 long-horizon 6 fps scaling): Non-uniform temporal jump sampling.

        Preserves strict invariants:
          - ``len(indices) == t``
          - ``indices[0] in non_empty`` (guaranteed visible frame-0 prompt)
          - Monotonic order (strictly increasing forward or strictly decreasing backward when a
            valid anchor has ``>= t - 1`` available span, with zero duplicate frames)
          - Supports two complementary patterns (50/50):
              * Pattern A: Mixed per-step deltas ``d_i`` dynamically fit to available span.
              * Pattern B: Burst-Jump-Reappearance (fine tracking steps interrupted by 1-2 large
                leaps up to ``var_stride_max_jump``, scaled for long high-FPS clips).
        """
        if not non_empty:
            non_empty = list(range(n))
        if t <= 1:
            return [int(rng.choice(non_empty))]

        reverse = rng.random() < self.reverse_prob
        m = t - 1

        def _anchors(rev: bool) -> List[int]:
            if not rev:
                return [i for i in non_empty if (n - 1 - i) >= m]
            return [i for i in non_empty if i >= m]

        valid_anchors = _anchors(reverse)
        if not valid_anchors:
            rev_alt = not reverse
            alt_anchors = _anchors(rev_alt)
            if alt_anchors:
                reverse = rev_alt
                valid_anchors = alt_anchors

        if not valid_anchors:
            # Short-video fallback (n < t or mid-clip-only anchors): preserve frame-0 visibility
            # and monotonic ordering while choosing the direction with maximum real frame coverage.
            anchor = int(rng.choice(non_empty))
            fwd_avail = (n - 1) - anchor
            rev_avail = anchor
            if (not reverse and rev_avail > fwd_avail) or (reverse and fwd_avail > rev_avail):
                reverse = not reverse
            if not reverse:
                return [min(anchor + i, n - 1) for i in range(t)]
            return [max(anchor - i, 0) for i in range(t)]

        base_max_j = max(2, int(self.var_stride_max_jump))
        lh_max = int(long_horizon_max_stride)
        use_lh = (lh_max > 5) and (rng.random() >= float(self.long_horizon_short_prob))
        if use_lh:
            min_lh_avail = min((n - 1) // 2, max(m, (lh_max * m) // 2))
            lh_anchors = [
                i for i in valid_anchors if (((n - 1 - i) if not reverse else i) >= min_lh_avail)
            ]
            start = int(rng.choice(lh_anchors if lh_anchors else valid_anchors))
        else:
            start = int(rng.choice(valid_anchors))
        avail = (n - 1 - start) if not reverse else start
        max_j = max(base_max_j, min(56, lh_max * 3)) if use_lh else base_max_j

        if avail == m:
            deltas = [1] * m
        elif rng.random() < 0.5:
            # Pattern A: Non-uniform mixed step deltas fit cleanly within `avail`.
            if use_lh:
                mid1 = max(5, lh_max // 2)
                mid2 = min(lh_max, max(mid1 + 1, (3 * lh_max) // 4))
                choices = tuple(min(d, max_j) for d in (1, 2, 3, 4, mid1, mid2, lh_max))
            else:
                choices = tuple(min(d, max_j) for d in (1, 1, 2, 2, 3, 4, 5))
            deltas = [int(rng.choice(choices)) for _ in range(m)]
            excess = sum(deltas) - avail
            while excess > 0:
                reducible = [k for k, d in enumerate(deltas) if d > 1]
                if not reducible:
                    break
                pick = rng.choice(reducible)
                deltas[pick] -= 1
                excess -= 1
        else:
            # Pattern B: Burst-Jump-Reappearance (slow tracking -> sudden large leap -> re-acquire).
            base_steps = (1, 2, 3, 4) if use_lh else (1, 1, 2)
            deltas = [int(rng.choice(base_steps)) for _ in range(m)]
            excess = sum(deltas) - avail
            while excess > 0:
                reducible = [k for k, d in enumerate(deltas) if d > 1]
                if not reducible:
                    break
                pick = rng.choice(reducible)
                deltas[pick] -= 1
                excess -= 1
            slack = avail - sum(deltas)
            if slack >= 2:
                n_jumps = 2 if (m >= 5 and slack >= 6 and rng.random() < 0.45) else 1
                cand_pos = list(range(1, m)) if m >= 2 else [0]
                rng.shuffle(cand_pos)
                for j_pos in cand_pos[:n_jumps]:
                    room = min(max_j - deltas[j_pos], slack)
                    if room >= 2:
                        lo_j = max(2, room // 4) if use_lh else 2
                        add_j = rng.randint(lo_j, room)
                        deltas[j_pos] += add_j
                        slack -= add_j

        indices = [start]
        cur = start
        step_sign = -1 if reverse else 1
        for d in deltas:
            cur += step_sign * d
            indices.append(cur)
        return indices

    def _resolve_adaptive_source_scales(self, dataset_name: Optional[str]) -> Optional[Mapping[str, float]]:
        """Resolve per-knob adaptive probability multipliers for ``dataset_name`` (exact -> family prefix)."""
        if (not self.adaptive_source_aug) or (not dataset_name):
            return None
        table = (
            self.adaptive_source_aug_scales
            if self.adaptive_source_aug_scales is not None
            else DEFAULT_ADAPTIVE_SOURCE_AUG_SCALES
        )
        ds_low = str(dataset_name).strip().lower()
        if ds_low in table:
            return table[ds_low]
        best_key: Optional[str] = None
        best_len = -1
        for k in table:
            k_low = str(k).strip().lower()
            matched = ds_low.startswith(k_low + "_") or (
                k_low in _SOURCE_FAMILY_PREFIXES and ds_low.startswith(k_low)
            )
            if matched and len(k_low) > best_len:
                best_key = k_low
                best_len = len(k_low)
        return table[best_key] if best_key is not None else None

    def _eff_aug_prob(
        self,
        knob_name: str,
        base_prob: float,
        dataset_name: Optional[str],
        *,
        fallback_knob: Optional[str] = None,
    ) -> float:
        """Compute effective augmentation probability with optional Wave-23 source-adaptive scaling.

        Strictly multiplicative: a disabled knob (``base_prob <= 0.0``) ALWAYS stays ``0.0``.
        When ``adaptive_source_aug`` is False, returns ``base_prob`` immediately (zero overhead).
        """
        if base_prob <= 0.0 or (not self.adaptive_source_aug) or (not dataset_name):
            return float(base_prob)
        scales = self._resolve_adaptive_source_scales(dataset_name)
        if not scales:
            return float(base_prob)
        mult = scales.get(knob_name)
        if mult is None and fallback_knob is not None:
            mult = scales.get(fallback_knob)
        if mult is None:
            return float(base_prob)
        return min(1.0, max(0.0, float(base_prob) * float(mult)))

    def _sample_boomerang_indices(
        self,
        n: int,
        t: int,
        non_empty: List[int],
        rng: random.Random,
    ) -> List[int]:
        """Wave-23 Candidate 3b: Smooth non-repeating boomerang turnaround sampling (forward<->reverse).

        Eliminates frozen tail-clamping duplicates on short clips (e.g. median 19-frame ``autolabel_v2``
        under ``T=16`` Chunk-Carry TBPTT) while creating natural long-horizon pose reversal & re-entry:
          - ``len(indices) == t``
          - ``indices[0] in non_empty`` (guaranteed visible frame-0 prompt)
          - When ``n >= 2``: strictly ZERO consecutive duplicate frames (``indices[k] != indices[k-1]``)
          - Smooth turnaround near ``t // 3 .. 2*t // 3`` with optional interleaved return stride
        """
        if n <= 1:
            return [0] * t
        if not non_empty:
            non_empty = list(range(n))
        start = int(rng.choice(non_empty))
        if t <= 1:
            return [start]
        if t == 2:
            nxt = start + 1 if start < n - 1 else start - 1
            return [start, nxt]

        dir_sign = -1 if (rng.random() < self.reverse_prob) else 1
        if dir_sign > 0 and start >= n - 1:
            dir_sign = -1
        elif dir_sign < 0 and start <= 0:
            dir_sign = 1

        max_s = min(3, max(1, (n - 1) // 2))
        stride_pool = tuple(d for d in (1, 1, 2, 2, 3) if d <= max_s)
        stride = int(rng.choice(stride_pool)) if stride_pool else 1
        pivot_k = rng.randint(max(2, t // 3), min(t - 2, (2 * t) // 3)) if t >= 6 else rng.randint(1, t - 2)

        indices = [start]
        cur = start
        flipped_mid = False
        just_flipped_pivot = False
        for k in range(1, t):
            if (not flipped_mid) and k == pivot_k + 1:
                dir_sign = -dir_sign
                flipped_mid = True
                just_flipped_pivot = True
            step = stride
            if just_flipped_pivot:
                just_flipped_pivot = False
                if stride >= 2 and rng.random() < 0.5:
                    step = stride - 1
            nxt = cur + dir_sign * step
            if nxt < 0 or nxt >= n:
                boundary = (n - 1) if dir_sign > 0 else 0
                if cur != boundary:
                    nxt = boundary
                    dir_sign = -dir_sign
                    if k >= 2:
                        flipped_mid = True
                else:
                    dir_sign = -dir_sign
                    if k >= 2:
                        flipped_mid = True
                    nxt = cur + dir_sign * step
                    if nxt < 0:
                        nxt = 0
                    elif nxt >= n:
                        nxt = n - 1
            indices.append(nxt)
            cur = nxt
        return indices

    def _sample_frame_indices(self, video: Dict[str, Any], rng: random.Random) -> List[int]:
        n = int(video["_num_frames"])
        t = self.clip_len
        non_empty: List[int] = video["_non_empty_indices"]

        if n <= 1:
            return [0] * t

        ds_name = str(video.get("dataset", "")) if self.adaptive_source_aug else None
        eff_boom = self._eff_aug_prob("temporal_boomerang_prob", self.temporal_boomerang_prob, ds_name)
        if eff_boom > 0.0 and rng.random() < eff_boom:
            return self._sample_boomerang_indices(n, t, non_empty, rng)

        lh_max = self._resolve_long_horizon_max_stride(video, n, t)

        eff_var_stride = self._eff_aug_prob("var_stride_prob", self.var_stride_prob, ds_name)
        if eff_var_stride > 0.0 and rng.random() < eff_var_stride:
            return self._sample_var_stride_indices(n, t, non_empty, rng, long_horizon_max_stride=lh_max)

        if self.temporal_stride_mix:
            # Multi-stride mixture over `temporal_stride_choices` (default {1, 2, 3, 4}),
            # automatically expanded on long high-FPS clips (`n >= 60`, e.g. 6 fps F3/SA-V/LVOS/Pillar B)
            # to cover BOTH smooth short motion (1..4) AND long-horizon occlusion spans (5..lh_max),
            # while staying bit-for-bit identical on `<60f` and `1.5 fps` (`reid__*`) `v3_clean` clips.
            if not non_empty:
                non_empty = list(range(n))
            reverse = rng.random() < self.reverse_prob
            span_steps = max(t - 1, 0)

            def _anchors_for(s: int, rev: bool) -> List[int]:
                req = s * span_steps
                if not rev:
                    return [i for i in non_empty if i + req <= n - 1]
                return [i for i in non_empty if i - req >= 0]

            base_max = self.temporal_stride_choices[-1]
            if base_max > 1 and lh_max > base_max:
                long_strides = range(base_max + 1, lh_max + 1)
                short_elig: List[Tuple[int, List[int]]] = []
                long_elig: List[Tuple[int, List[int]]] = []
                for s in self.temporal_stride_choices:
                    anc = _anchors_for(s, reverse)
                    if anc:
                        short_elig.append((s, anc))
                for s in long_strides:
                    anc = _anchors_for(s, reverse)
                    if anc:
                        long_elig.append((s, anc))
                if not short_elig and not long_elig:
                    rev_alt = not reverse
                    for s in self.temporal_stride_choices:
                        anc = _anchors_for(s, rev_alt)
                        if anc:
                            short_elig.append((s, anc))
                    for s in long_strides:
                        anc = _anchors_for(s, rev_alt)
                        if anc:
                            long_elig.append((s, anc))
                    if short_elig or long_elig:
                        reverse = rev_alt

                if short_elig or long_elig:
                    if short_elig and long_elig:
                        sp_f = float(self.long_horizon_short_prob)
                        eff_sp = (
                            sp_f
                            if (sp_f <= 0.0 or sp_f >= 1.0)
                            else max(sp_f, len(short_elig) / (len(short_elig) + 3.0 * len(long_elig)))
                        )
                        pool = short_elig if (rng.random() < eff_sp) else long_elig
                    else:
                        pool = long_elig if long_elig else short_elig
                    stride, valid_anchors = rng.choice(pool)
                    start = rng.choice(valid_anchors)
                    if not reverse:
                        return [start + i * stride for i in range(t)]
                    return [start - i * stride for i in range(t)]
            else:
                eligible: List[Tuple[int, List[int]]] = []
                for s in self.temporal_stride_choices:
                    anc = _anchors_for(s, reverse)
                    if anc:
                        eligible.append((s, anc))
                if not eligible:
                    rev_alt = not reverse
                    for s in self.temporal_stride_choices:
                        anc = _anchors_for(s, rev_alt)
                        if anc:
                            eligible.append((s, anc))
                    if eligible:
                        reverse = rev_alt

                if eligible:
                    stride, valid_anchors = rng.choice(eligible)
                    start = rng.choice(valid_anchors)
                    if not reverse:
                        return [start + i * stride for i in range(t)]
                    return [start - i * stride for i in range(t)]

            # Short-video fallback (n < t or all visible frames mid-clip): preserve frame-0 visibility
            # and monotonic ordering while choosing the direction with maximum real frame coverage.
            anchor = rng.choice(non_empty)
            fwd_avail = (n - 1) - anchor
            rev_avail = anchor
            if (not reverse and rev_avail > fwd_avail) or (reverse and fwd_avail > rev_avail):
                reverse = not reverse
            if not reverse:
                return [min(anchor + i, n - 1) for i in range(t)]
            return [max(anchor - i, 0) for i in range(t)]

        if self.max_stride > 1 and lh_max > self.max_stride:
            if not non_empty:
                non_empty = list(range(n))
            reverse = rng.random() < self.reverse_prob
            span_steps = max(t - 1, 0)

            def _anchors_lh(s: int, rev: bool) -> List[int]:
                req = s * span_steps
                if not rev:
                    return [i for i in non_empty if i + req <= n - 1]
                return [i for i in non_empty if i - req >= 0]

            short_elig = [(s, anc) for s in range(1, self.max_stride + 1) if (anc := _anchors_lh(s, reverse))]
            long_elig = [(s, anc) for s in range(self.max_stride + 1, lh_max + 1) if (anc := _anchors_lh(s, reverse))]
            if not short_elig and not long_elig:
                rev_alt = not reverse
                short_elig = [(s, anc) for s in range(1, self.max_stride + 1) if (anc := _anchors_lh(s, rev_alt))]
                long_elig = [(s, anc) for s in range(self.max_stride + 1, lh_max + 1) if (anc := _anchors_lh(s, rev_alt))]
                if short_elig or long_elig:
                    reverse = rev_alt
            if short_elig or long_elig:
                if short_elig and long_elig:
                    sp_f = float(self.long_horizon_short_prob)
                    eff_sp = (
                        sp_f
                        if (sp_f <= 0.0 or sp_f >= 1.0)
                        else max(sp_f, len(short_elig) / (len(short_elig) + 3.0 * len(long_elig)))
                    )
                    pool = short_elig if (rng.random() < eff_sp) else long_elig
                else:
                    pool = long_elig if long_elig else short_elig
                stride, valid_anchors = rng.choice(pool)
                start = rng.choice(valid_anchors)
                if not reverse:
                    return [start + i * stride for i in range(t)]
                return [start - i * stride for i in range(t)]

        max_useful_stride = max(1, (n - 1) // max(t - 1, 1) + 1)
        stride = rng.randint(1, min(self.max_stride, max_useful_stride))
        reverse = rng.random() < self.reverse_prob

        anchor = rng.choice(non_empty)
        if not reverse:
            max_start = max(0, n - 1 - stride * (t - 1))
            if anchor <= max_start:
                start = anchor
            else:
                candidates = [i for i in non_empty if i <= max_start]
                start = rng.choice(candidates) if candidates else max_start
            indices = [min(start + i * stride, n - 1) for i in range(t)]
        else:
            min_start = min(n - 1, stride * (t - 1))
            if anchor >= min_start:
                start = anchor
            else:
                candidates = [i for i in non_empty if i >= min_start]
                start = rng.choice(candidates) if candidates else min_start
            indices = [max(start - i * stride, 0) for i in range(t)]

        return indices

    def _select_tiny_zoom_target(self, mask0: np.ndarray, rng: random.Random) -> Optional[int]:
        """Return a frame-0 small object ID eligible for target-centered zoom-in, or None."""
        if self.tiny_zoom_prob <= 0.0:
            return None
        h0, w0 = int(mask0.shape[0]), int(mask0.shape[1])
        total_px = float(max(h0 * w0, 1))
        a_lo, a_hi = self.tiny_zoom_area_range
        oids = [int(x) for x in np.unique(mask0) if 0 < int(x) < 255]
        if not oids:
            return None
        tiny_oids: List[int] = []
        for oid in oids:
            area_frac = float(np.count_nonzero(mask0 == oid)) / total_px
            if a_lo <= area_frac <= a_hi:
                tiny_oids.append(oid)
        if not tiny_oids:
            return None
        if rng.random() >= self.tiny_zoom_prob:
            return None
        return int(rng.choice(tiny_oids))

    @staticmethod
    def _affine_in_bounds_frac(
        coeffs: Tuple[float, float, float, float, float, float],
        crop_h: int,
        crop_w: int,
        orig_h: int,
        orig_w: int,
    ) -> float:
        """Estimate fraction of output crop inside ``[0, orig_w) x [0, orig_h)`` on a 5x5 grid."""
        a, b, c, d, e, f = coeffs
        inside = 0
        # 5x5 interior grid covering [0.05..0.95] of width & height
        for iy in range(5):
            yd = (0.05 + 0.225 * iy) * crop_h
            for ix in range(5):
                xd = (0.05 + 0.225 * ix) * crop_w
                xs = a * xd + b * yd + c
                ys = d * xd + e * yd + f
                if 0.0 <= xs < orig_w and 0.0 <= ys < orig_h:
                    inside += 1
        return inside / 25.0

    def _apply_camera_trajectory_affine(
        self,
        *,
        rgb_list: List[Image.Image],
        mask_list: List[np.ndarray],
        base_scale: float,
        min_scale: float,
        do_hflip: bool,
        do_zoom_out: bool,
        roi_oid: Optional[int],
        tiny_oid: Optional[int],
        rng: random.Random,
        extra_bool_masks: Optional[Mapping[str, np.ndarray]] = None,
        out_extra_bool_masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> Optional[Tuple[List[Image.Image], List[np.ndarray], bool, Optional[float]]]:
        """Wave-22 Pillar 1: Single-pass smooth temporal camera-trajectory affine warp.

        Composes clip-level rotation, shear, aspect jitter, optional H-flip, scale, AND smooth
        frame-to-frame pan/zoom/roll drift across ``t=0..T-1`` into a single exact inverse affine
        matrix per frame (``PIL.Image.transform`` BILINEAR RGB with ImageNet-mean fill, NEAREST
        mask with void-255 fill). Guarantees strict frame-0 target & ``roi_oid`` survival and
        high real-pixel coverage (zero black-border collapse).
        """
        t_len = len(rgb_list)
        if t_len < 1:
            return None
        orig_w, orig_h = rgb_list[0].size
        if orig_w < 2 or orig_h < 2:
            return None

        m0 = mask_list[0]
        orig_fg0 = (m0 > 0) & (m0 < 255)
        orig_fg_px = int(np.count_nonzero(orig_fg0))
        orig_roi_px = int(np.count_nonzero(m0 == roi_oid)) if roi_oid is not None else 0

        if roi_oid is not None and orig_roi_px > 0:
            ys, xs = np.nonzero(m0 == roi_oid)
            anchor_x, anchor_y = float(xs.mean()), float(ys.mean())
        elif orig_fg_px > 0:
            ys, xs = np.nonzero(orig_fg0)
            anchor_x, anchor_y = float(xs.mean()), float(ys.mean())
        else:
            anchor_x, anchor_y = 0.5 * orig_w, 0.5 * orig_h

        cx_d = 0.5 * self.crop_w
        cy_d = 0.5 * self.crop_h
        h_sign = -1.0 if do_hflip else 1.0
        denom_t = float(max(t_len - 1, 1))
        crop_ar = max(self.crop_w / max(self.crop_h, 1), self.crop_h / max(self.crop_w, 1))
        m0_pil = Image.fromarray(m0, mode="L")

        for attempt in range(4):
            amp = (1.0, 0.65, 0.35, 0.15)[attempt]
            theta0 = math.radians(rng.uniform(-self.camera_affine_max_deg, self.camera_affine_max_deg) * amp)
            shear_x = math.radians(rng.uniform(-self.camera_affine_max_shear, self.camera_affine_max_shear) * amp)
            shear_y = math.radians(rng.uniform(-self.camera_affine_max_shear, self.camera_affine_max_shear) * amp)
            raw_aspect = rng.uniform(self.camera_affine_aspect_range[0], self.camera_affine_aspect_range[1])
            aspect = 1.0 + (raw_aspect - 1.0) * amp
            sqrt_a = math.sqrt(max(aspect, 0.25))

            pan_x = rng.uniform(-self.camera_affine_pan_frac, self.camera_affine_pan_frac) * amp
            pan_y = rng.uniform(-self.camera_affine_pan_frac, self.camera_affine_pan_frac) * amp
            zoom_drift = rng.uniform(-self.camera_affine_zoom_drift, self.camera_affine_zoom_drift) * amp
            roll_drift = math.radians(
                rng.uniform(-self.camera_affine_roll_drift_deg, self.camera_affine_roll_drift_deg) * amp
            )
            curve = rng.uniform(-0.35, 0.35)

            if not do_zoom_out:
                max_sin = max(abs(math.sin(theta0)), abs(math.sin(theta0 + roll_drift)))
                rot_margin = math.sqrt(max(1.0 - max_sin * max_sin, 0.01)) + max_sin * crop_ar
                pan_margin = 1.0 + 0.55 * (abs(pan_x) + abs(pan_y))
                zoom_comp = 1.0 / max(1.0 + min(0.0, zoom_drift), 0.65)
                aspect_comp = max(sqrt_a, 1.0 / sqrt_a)
                needed_mult = min(1.65, rot_margin * pan_margin * zoom_comp * aspect_comp * 0.92)
                eff_scale = max(base_scale, min_scale * needed_mult)
            else:
                eff_scale = base_scale

            half_sw = 0.5 * self.crop_w / max(eff_scale * sqrt_a, 1e-4)
            half_sh = 0.5 * self.crop_h / max(eff_scale / sqrt_a, 1e-4)
            jit = (0.10 if tiny_oid is not None else 0.15) * (amp if attempt < 2 else 0.15)
            if not do_zoom_out:
                cx_s = anchor_x + rng.uniform(-jit, jit) * (self.crop_w / max(eff_scale, 1e-4))
                cy_s = anchor_y + rng.uniform(-jit, jit) * (self.crop_h / max(eff_scale, 1e-4))
                lo_cx = min(half_sw, 0.5 * orig_w)
                hi_cx = max(orig_w - half_sw, 0.5 * orig_w)
                lo_cy = min(half_sh, 0.5 * orig_h)
                hi_cy = max(orig_h - half_sh, 0.5 * orig_h)
                if attempt < 2:
                    cx_s = float(np.clip(cx_s, lo_cx, hi_cx))
                    cy_s = float(np.clip(cy_s, lo_cy, hi_cy))
                else:
                    # On late retries, favor keeping ROI strictly centered if it was near a border
                    cx_s = float(np.clip(anchor_x, 0.15 * orig_w, 0.85 * orig_w))
                    cy_s = float(np.clip(anchor_y, 0.15 * orig_h, 0.85 * orig_h))
            else:
                cx_s = 0.5 * orig_w + rng.uniform(-0.12, 0.12) * orig_w * amp
                cy_s = 0.5 * orig_h + rng.uniform(-0.12, 0.12) * orig_h * amp

            kx = math.tan(shear_x)
            ky = math.tan(shear_y)
            coeffs_list: List[Tuple[float, float, float, float, float, float]] = []
            singular = False
            for ti in range(t_len):
                u_t = float(ti) / denom_t if t_len > 1 else 0.0
                tau_t = u_t + curve * u_t * (1.0 - u_t)
                s_t = max(eff_scale * (1.0 + zoom_drift * tau_t), 1e-3)
                sx_t = s_t * sqrt_a * h_sign
                sy_t = s_t / sqrt_a
                th_t = theta0 + roll_drift * tau_t
                ct, st = math.cos(th_t), math.sin(th_t)

                # Forward linear matrix A_t = R_t @ K @ S_t @ H
                # K @ (S_t @ H) = [[sx_t, kx * sy_t], [ky * sx_t, sy_t]]
                ks00 = sx_t
                ks01 = kx * sy_t
                ks10 = ky * sx_t
                ks11 = sy_t
                a00 = ct * ks00 - st * ks10
                a01 = ct * ks01 - st * ks11
                a10 = st * ks00 + ct * ks10
                a11 = st * ks01 + ct * ks11
                det = a00 * a11 - a01 * a10
                if abs(det) < 1e-8:
                    singular = True
                    break
                inv_det = 1.0 / det
                m00 = a11 * inv_det
                m01 = -a01 * inv_det
                m10 = -a10 * inv_det
                m11 = a00 * inv_det

                px_t = cx_d + pan_x * self.crop_w * tau_t
                py_t = cy_d + pan_y * self.crop_h * tau_t
                c_val = cx_s - m00 * px_t - m01 * py_t
                f_val = cy_s - m10 * px_t - m11 * py_t
                coeffs_list.append((m00, m01, c_val, m10, m11, f_val))

            if singular or len(coeffs_list) != t_len:
                continue

            if not do_zoom_out:
                cov0 = self._affine_in_bounds_frac(coeffs_list[0], self.crop_h, self.crop_w, orig_h, orig_w)
                cov_last = self._affine_in_bounds_frac(coeffs_list[-1], self.crop_h, self.crop_w, orig_h, orig_w)
                if cov0 < 0.72 or cov_last < 0.64:
                    continue

            # Warp frame-0 mask FIRST and enforce strict target / ROI survival guard
            m0_w = np.asarray(
                m0_pil.transform(
                    (self.crop_w, self.crop_h),
                    Image.Transform.AFFINE,
                    coeffs_list[0],
                    resample=Image.NEAREST,
                    fillcolor=255,
                ),
                dtype=np.uint8,
            )
            if roi_oid is not None and orig_roi_px > 0:
                min_roi_req = min(16, max(1, orig_roi_px // 3))
                if int(np.count_nonzero(m0_w == roi_oid)) < min_roi_req:
                    continue
            if orig_fg_px > 0:
                min_fg_req = min(32, max(1, orig_fg_px // 3))
                if int(np.count_nonzero((m0_w > 0) & (m0_w < 255))) < min_fg_req:
                    continue

            # Guard passed! Warp all T RGB frames (antialiased pre-resize when downscaling > 1.15x,
            # followed by residual ~1:1 BILINEAR affine to prevent Moire aliasing vs eval/legacy resize)
            # and remaining T-1 masks directly from native resolution with strict NEAREST + void-255 fill.
            axis_max = max(sqrt_a, 1.0 / sqrt_a)
            s_clip_min = (eff_scale * min(1.0, 1.0 + zoom_drift)) / axis_max
            s_clip_max = (eff_scale * max(1.0, 1.0 + zoom_drift)) * axis_max
            pre_w, pre_h = orig_w, orig_h
            use_aa_preresize = False
            if s_clip_min < (1.0 / 1.15):
                s_pre = min(1.0, s_clip_max)
                cand_w = max(2, int(round(orig_w * s_pre)))
                cand_h = max(2, int(round(orig_h * s_pre)))
                if cand_w < orig_w or cand_h < orig_h:
                    pre_w, pre_h = cand_w, cand_h
                    use_aa_preresize = True
            rx_pre = float(pre_w) / float(orig_w)
            ry_pre = float(pre_h) / float(orig_h)

            mean_rgb = (124, 116, 104)
            out_rgbs: List[Image.Image] = []
            out_masks: List[np.ndarray] = [m0_w]
            for ti in range(t_len):
                cf = coeffs_list[ti]
                if use_aa_preresize:
                    rgb_src = rgb_list[ti].resize((pre_w, pre_h), Image.BILINEAR)
                    cf_rgb = (
                        cf[0] * rx_pre,
                        cf[1] * rx_pre,
                        cf[2] * rx_pre,
                        cf[3] * ry_pre,
                        cf[4] * ry_pre,
                        cf[5] * ry_pre,
                    )
                else:
                    rgb_src = rgb_list[ti]
                    cf_rgb = cf
                out_rgbs.append(
                    rgb_src.transform(
                        (self.crop_w, self.crop_h),
                        Image.Transform.AFFINE,
                        cf_rgb,
                        resample=Image.BILINEAR,
                        fillcolor=mean_rgb,
                    )
                )
                if ti > 0:
                    mt_w = np.asarray(
                        Image.fromarray(mask_list[ti], mode="L").transform(
                            (self.crop_w, self.crop_h),
                            Image.Transform.AFFINE,
                            cf,
                            resample=Image.NEAREST,
                            fillcolor=255,
                        ),
                        dtype=np.uint8,
                    )
                    out_masks.append(mt_w)

            if extra_bool_masks and out_extra_bool_masks is not None:
                for ek, earr in extra_bool_masks.items():
                    warped_e = np.zeros((t_len, self.crop_h, self.crop_w), dtype=np.bool_)
                    if earr.any():
                        for ti in range(t_len):
                            if not earr[ti].any():
                                continue
                            warped_e[ti] = (
                                np.asarray(
                                    Image.fromarray(earr[ti].astype(np.uint8) * 255, mode="L").transform(
                                        (self.crop_w, self.crop_h),
                                        Image.Transform.AFFINE,
                                        coeffs_list[ti],
                                        resample=Image.NEAREST,
                                        fillcolor=0,
                                    ),
                                    dtype=np.uint8,
                                )
                                > 0
                            )
                    out_extra_bool_masks[ek] = warped_e

            dx_step = (pan_x * self.crop_w) / denom_t
            dy_step = (pan_y * self.crop_h) / denom_t
            pan_angle = math.atan2(dy_step, dx_step) if math.hypot(dx_step, dy_step) >= 1.5 else None
            placed_roi = bool(roi_oid is not None and orig_roi_px > 0)
            return out_rgbs, out_masks, placed_roi, pan_angle

        return None

    def _apply_paired_augmentations(
        self,
        rgb_list: List[Image.Image],
        mask_list: List[np.ndarray],
        rng: random.Random,
        vid_idx: Optional[int] = None,
        dataset_name: Optional[str] = None,
        out_synthetic_oids: Optional[set[int]] = None,
        extra_bool_masks: Optional[Mapping[str, np.ndarray]] = None,
        out_extra_bool_masks: Optional[Dict[str, np.ndarray]] = None,
        lookalike_excluded_target_oids: Optional[Sequence[int] | Set[int]] = None,
        file_lineage_map: Optional[Mapping[str, Set[str]]] = None,
    ) -> Tuple[torch.Tensor, np.ndarray, Optional[int]]:
        """Clip-consistent geometric + photometric augmentations with strict NEAREST mask resizing.

        When `self.tiny_zoom_prob > 0` and a frame-0 small target (`area_frac in tiny_zoom_area_range`)
        is selected, zooms in (`1.35-1.80x`) centered on that target with jitter clamped so the
        target is strictly preserved inside the crop (zero border padding, zero target drop).
        When all Wave-22/23 probabilities are `0.0`, executes zero extra RNG calls (100% bit-exact legacy parity).
        """
        if dataset_name is None and self.adaptive_source_aug and vid_idx is not None:
            vids = getattr(self, "videos", None)
            if vids is not None and 0 <= vid_idx < len(vids):
                dataset_name = str(vids[vid_idx].get("dataset", ""))

        orig_w, orig_h = rgb_list[0].size

        min_scale = max(self.crop_h / max(orig_h, 1), self.crop_w / max(orig_w, 1))
        tiny_oid = self._select_tiny_zoom_target(mask_list[0], rng)
        roi_oid: Optional[int] = None
        do_zoom_out = False
        if tiny_oid is not None:
            tz_lo, tz_hi = self.tiny_zoom_scale_range
            scale = min_scale * rng.uniform(tz_lo, tz_hi)
            roi_oid = tiny_oid
        elif self.scale_jitter_prob > 0.0 and rng.random() < self.scale_jitter_prob:
            # Causal ROI-Zoom / Scale-Jitter: strictly frame-0 conditioned (zero future leakage!).
            # Guards tiny frame-0 targets from zoom-out disappearance (`eff_lo >= 1.0`).
            m0 = mask_list[0]
            f0_oids = [int(x) for x in np.unique(m0) if 0 < int(x) < 255]
            sj_lo, sj_hi = self.scale_jitter_range
            eff_lo = sj_lo
            if f0_oids:
                tot0 = float(max(int(m0.shape[0]) * int(m0.shape[1]), 1))
                min_px = min(int(np.count_nonzero(m0 == oid)) for oid in f0_oids)
                if min_px < 256 or (float(min_px) / tot0) < 0.005:
                    eff_lo = max(1.0, sj_lo)
            sj_factor = rng.uniform(eff_lo, max(eff_lo, sj_hi))
            scale = min_scale * sj_factor
            if sj_factor < 1.0:
                do_zoom_out = True
            elif f0_oids:
                roi_oid = int(rng.choice(f0_oids))
        else:
            scale = min_scale * rng.uniform(1.0, 1.35)

        if do_zoom_out:
            new_h = max(int(round(orig_h * scale)), 16)
            new_w = max(int(round(orig_w * scale)), 16)
        else:
            new_h = max(int(round(orig_h * scale)), self.crop_h)
            new_w = max(int(round(orig_w * scale)), self.crop_w)

        do_hflip = rng.random() < 0.5

        cam_pan_angle: Optional[float] = None
        cam_affine_rgbs: Optional[List[Image.Image]] = None
        cam_affine_masks: Optional[List[np.ndarray]] = None
        warped_extra: Dict[str, np.ndarray] = {}
        placed_roi = False
        eff_cam_affine = self._eff_aug_prob("camera_affine_prob", self.camera_affine_prob, dataset_name)
        if eff_cam_affine > 0.0 and rng.random() < eff_cam_affine:
            aff_res = self._apply_camera_trajectory_affine(
                rgb_list=rgb_list,
                mask_list=mask_list,
                base_scale=scale,
                min_scale=min_scale,
                do_hflip=do_hflip,
                do_zoom_out=do_zoom_out,
                roi_oid=roi_oid,
                tiny_oid=tiny_oid,
                rng=rng,
                extra_bool_masks=extra_bool_masks,
                out_extra_bool_masks=warped_extra if extra_bool_masks else None,
            )
            if aff_res is not None:
                cam_affine_rgbs, cam_affine_masks, placed_roi, cam_pan_angle = aff_res

        if cam_affine_rgbs is None:
            resized_rgbs: List[Image.Image] = []
            resized_masks: List[np.ndarray] = []
            for img, m in zip(rgb_list, mask_list):
                if img.size != (new_w, new_h):
                    img_r = img.resize((new_w, new_h), Image.BILINEAR)
                else:
                    img_r = img
                if m.shape != (new_h, new_w):
                    m_pil = Image.fromarray(m, mode="L").resize((new_w, new_h), Image.NEAREST)
                else:
                    m_pil = Image.fromarray(m, mode="L")
                if do_hflip:
                    img_r = TF.hflip(img_r)
                    m_pil = TF.hflip(m_pil)
                resized_rgbs.append(img_r)
                resized_masks.append(np.asarray(m_pil, dtype=np.uint8))

            did_zoom_pad = False
            pad_y = 0
            pad_x = 0
            inner_h, inner_w = new_h, new_w
            if do_zoom_out and (new_h < self.crop_h or new_w < self.crop_w):
                # Guard: if zoom-out eliminated all frame-0 foreground, re-resize at min_scale safely.
                fg0_chk = (resized_masks[0] > 0) & (resized_masks[0] < 255)
                if not fg0_chk.any() and ((mask_list[0] > 0) & (mask_list[0] < 255)).any():
                    new_h = max(int(round(orig_h * min_scale)), self.crop_h)
                    new_w = max(int(round(orig_w * min_scale)), self.crop_w)
                    inner_h, inner_w = new_h, new_w
                    resized_rgbs = []
                    resized_masks = []
                    for img, m in zip(rgb_list, mask_list):
                        img_r = img.resize((new_w, new_h), Image.BILINEAR) if img.size != (new_w, new_h) else img
                        m_pil = Image.fromarray(m, mode="L")
                        if m.shape != (new_h, new_w):
                            m_pil = m_pil.resize((new_w, new_h), Image.NEAREST)
                        if do_hflip:
                            img_r = TF.hflip(img_r)
                            m_pil = TF.hflip(m_pil)
                        resized_rgbs.append(img_r)
                        resized_masks.append(np.asarray(m_pil, dtype=np.uint8))
                else:
                    canv_h = max(new_h, self.crop_h)
                    canv_w = max(new_w, self.crop_w)
                    pad_y = rng.randint(0, canv_h - new_h) if canv_h > new_h else 0
                    pad_x = rng.randint(0, canv_w - new_w) if canv_w > new_w else 0
                    did_zoom_pad = True
                    mean_rgb = (124, 116, 104)
                    padded_rgbs: List[Image.Image] = []
                    padded_masks: List[np.ndarray] = []
                    for img_r, m_r in zip(resized_rgbs, resized_masks):
                        rgb_c = Image.new("RGB", (canv_w, canv_h), mean_rgb)
                        rgb_c.paste(img_r, (pad_x, pad_y))
                        m_c = np.full((canv_h, canv_w), 255, dtype=np.uint8)
                        m_c[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = m_r
                        padded_rgbs.append(rgb_c)
                        padded_masks.append(m_c)
                    resized_rgbs = padded_rgbs
                    resized_masks = padded_masks
                    new_h, new_w = canv_h, canv_w

            max_y = new_h - self.crop_h
            max_x = new_w - self.crop_w
            best_y = rng.randint(0, max_y) if max_y > 0 else 0
            best_x = rng.randint(0, max_x) if max_x > 0 else 0

            if roi_oid is not None:
                t_mask0 = resized_masks[0] == roi_oid
                if t_mask0.any():
                    ys, xs = np.nonzero(t_mask0)
                    y_min, y_max = int(ys.min()), int(ys.max())
                    x_min, x_max = int(xs.min()), int(xs.max())
                    cy = float(ys.mean())
                    cx = float(xs.mean())
                    jitter = 0.10 if tiny_oid is not None else 0.15
                    cand_y = int(round(cy + rng.uniform(-jitter, jitter) * self.crop_h)) - self.crop_h // 2
                    cand_x = int(round(cx + rng.uniform(-jitter, jitter) * self.crop_w)) - self.crop_w // 2
                    # Clamp crop so the entire ROI target bounding box stays strictly inside the crop
                    # whenever it fits (zero target clipping / zero dropping); fall back to centroid guard.
                    lo_y = max(0, y_max - self.crop_h + 1)
                    hi_y = min(max_y, y_min)
                    lo_x = max(0, x_max - self.crop_w + 1)
                    hi_x = min(max_x, x_min)
                    if lo_y <= hi_y:
                        best_y = int(np.clip(cand_y, lo_y, hi_y))
                    else:
                        best_y = int(np.clip(cand_y, 0, max_y))
                    if lo_x <= hi_x:
                        best_x = int(np.clip(cand_x, lo_x, hi_x))
                    else:
                        best_x = int(np.clip(cand_x, 0, max_x))
                    if not t_mask0[best_y : best_y + self.crop_h, best_x : best_x + self.crop_w].any():
                        pick = len(ys) // 2
                        best_y = int(np.clip(int(ys[pick]) - self.crop_h // 2, 0, max_y))
                        best_x = int(np.clip(int(xs[pick]) - self.crop_w // 2, 0, max_x))
                    placed_roi = True

            if not placed_roi:
                fg0 = (resized_masks[0] > 0) & (resized_masks[0] < 255)
                if fg0.any() and (max_y > 0 or max_x > 0):
                    for _ in range(6):
                        cy = rng.randint(0, max_y) if max_y > 0 else 0
                        cx = rng.randint(0, max_x) if max_x > 0 else 0
                        if int(fg0[cy : cy + self.crop_h, cx : cx + self.crop_w].sum()) >= 32:
                            best_y, best_x = cy, cx
                            break
                    else:
                        ys, xs = np.nonzero(fg0)
                        pick = rng.randrange(len(ys))
                        best_y = int(np.clip(int(ys[pick]) - self.crop_h // 2, 0, max_y))
                        best_x = int(np.clip(int(xs[pick]) - self.crop_w // 2, 0, max_x))

        clip_bright = rng.uniform(0.85, 1.15)
        clip_contrast = rng.uniform(0.85, 1.15)
        clip_sat = rng.uniform(0.85, 1.15)
        clip_hue = rng.uniform(-0.04, 0.04)

        cropped_rgbs_np: List[np.ndarray] = []
        cropped_masks_np: List[np.ndarray] = []
        if cam_affine_rgbs is not None:
            assert cam_affine_masks is not None
            for img_c, m_c in zip(cam_affine_rgbs, cam_affine_masks):
                img_c = TF.adjust_brightness(img_c, clip_bright * rng.uniform(0.95, 1.05))
                img_c = TF.adjust_contrast(img_c, clip_contrast * rng.uniform(0.95, 1.05))
                img_c = TF.adjust_saturation(img_c, clip_sat)
                img_c = TF.adjust_hue(img_c, clip_hue)
                cropped_rgbs_np.append(np.asarray(img_c, dtype=np.uint8))
                cropped_masks_np.append(m_c)
        else:
            for img_r, m_r in zip(resized_rgbs, resized_masks):
                img_c = TF.crop(img_r, best_y, best_x, self.crop_h, self.crop_w)
                m_c = m_r[best_y : best_y + self.crop_h, best_x : best_x + self.crop_w]

                img_c = TF.adjust_brightness(img_c, clip_bright * rng.uniform(0.95, 1.05))
                img_c = TF.adjust_contrast(img_c, clip_contrast * rng.uniform(0.95, 1.05))
                img_c = TF.adjust_saturation(img_c, clip_sat)
                img_c = TF.adjust_hue(img_c, clip_hue)

                cropped_rgbs_np.append(np.asarray(img_c, dtype=np.uint8))
                cropped_masks_np.append(m_c)
            if extra_bool_masks:
                t_extra = len(resized_masks)
                for ek, earr in extra_bool_masks.items():
                    out_e = np.zeros((t_extra, self.crop_h, self.crop_w), dtype=np.bool_)
                    if earr.any():
                        for ti in range(t_extra):
                            src_ti = earr[ti]
                            if not src_ti.any():
                                continue
                            if src_ti.shape != (inner_h, inner_w):
                                r_ti = (
                                    np.asarray(
                                        Image.fromarray(src_ti.astype(np.uint8) * 255, mode="L").resize(
                                            (inner_w, inner_h), Image.NEAREST
                                        ),
                                        dtype=np.uint8,
                                    )
                                    > 0
                                )
                            else:
                                r_ti = src_ti
                            if do_hflip:
                                r_ti = r_ti[:, ::-1]
                            if did_zoom_pad:
                                p_ti = np.zeros((new_h, new_w), dtype=np.bool_)
                                p_ti[pad_y : pad_y + inner_h, pad_x : pad_x + inner_w] = r_ti
                                r_ti = p_ti
                            out_e[ti] = r_ti[best_y : best_y + self.crop_h, best_x : best_x + self.crop_w]
                    warped_extra[ek] = out_e

        raw_masks = np.stack(cropped_masks_np, axis=0)                          # [T, H, W]
        eff_priority_oid = roi_oid if placed_roi else None
        has_dist_extra = "distractor" in warped_extra and bool(warped_extra["distractor"].any())

        def _clear_distractor_on_rgb_change(prev_list: List[np.ndarray], cur_list: List[np.ndarray]) -> None:
            dist_m = warped_extra.get("distractor")
            if dist_m is None or not dist_m.any():
                return
            for ti_c, (p_rgb, c_rgb) in enumerate(zip(prev_list, cur_list)):
                if p_rgb is not c_rgb and dist_m[ti_c].any():
                    dist_m[ti_c] &= ~(p_rgb != c_rgb).any(axis=-1)

        eff_copy_paste = self._eff_aug_prob("copy_paste_prob", self.copy_paste_prob, dataset_name)
        if eff_copy_paste > 0.0:
            pre_cp_rgbs = list(cropped_rgbs_np) if has_dist_extra else None
            pre_cp_present: Optional[np.ndarray] = None
            if out_synthetic_oids is not None:
                pre_cp_present = np.bincount(raw_masks.ravel(), minlength=256) > 0
            cropped_rgbs_np, raw_masks, eff_priority_oid = self._apply_cross_video_copy_paste(
                cropped_rgbs_np=cropped_rgbs_np,
                raw_masks=raw_masks,
                priority_oid=eff_priority_oid,
                vid_idx=vid_idx,
                rng=rng,
                eff_prob=eff_copy_paste,
            )
            if pre_cp_present is not None and out_synthetic_oids is not None:
                post_cp_present = np.bincount(raw_masks.ravel(), minlength=256) > 0
                for oid_cand in range(1, 255):
                    if post_cp_present[oid_cand] and not pre_cp_present[oid_cand]:
                        out_synthetic_oids.add(oid_cand)
            if pre_cp_rgbs is not None:
                _clear_distractor_on_rgb_change(pre_cp_rgbs, cropped_rgbs_np)
        if self.synth_occlusion_prob > 0.0:
            pre_occ_rgbs = list(cropped_rgbs_np) if has_dist_extra else None
            cropped_rgbs_np, raw_masks, eff_priority_oid = self._apply_synthetic_midclip_occlusion(
                cropped_rgbs_np=cropped_rgbs_np,
                raw_masks=raw_masks,
                priority_oid=eff_priority_oid,
                vid_idx=vid_idx,
                clip_color=(clip_bright, clip_contrast, clip_sat, clip_hue),
                rng=rng,
            )
            if pre_occ_rgbs is not None:
                _clear_distractor_on_rgb_change(pre_occ_rgbs, cropped_rgbs_np)
        eff_occ_sweep = self._eff_aug_prob("occluder_sweep_prob", self.occluder_sweep_prob, dataset_name)
        if eff_occ_sweep > 0.0:
            pre_swp_rgbs = list(cropped_rgbs_np) if has_dist_extra else None
            cropped_rgbs_np, raw_masks, eff_priority_oid = self._apply_moving_occluder_sweep(
                cropped_rgbs_np=cropped_rgbs_np,
                raw_masks=raw_masks,
                priority_oid=eff_priority_oid,
                rng=rng,
                eff_prob=eff_occ_sweep,
            )
            if pre_swp_rgbs is not None:
                _clear_distractor_on_rgb_change(pre_swp_rgbs, cropped_rgbs_np)
        eff_lookalike = self._eff_aug_prob("lookalike_paste_prob", self.lookalike_paste_prob, dataset_name)
        if eff_lookalike > 0.0:
            excl_paste = warped_extra.get("excluded_lineage")
            if excl_paste is not None and not excl_paste.any():
                excl_paste = None
            excl_oids: Optional[Set[int]] = None
            if lookalike_excluded_target_oids:
                excl_oids = {int(o) for o in lookalike_excluded_target_oids}
            if (
                file_lineage_map
                and eff_priority_oid is not None
                and (out_synthetic_oids is None or eff_priority_oid not in out_synthetic_oids)
            ):
                rel_tids = file_lineage_map.get(str(int(eff_priority_oid)))
                if rel_tids:
                    if excl_oids is None:
                        excl_oids = set()
                    for r_tid in rel_tids:
                        if r_tid.isdigit():
                            r_int = int(r_tid)
                            if out_synthetic_oids is None or r_int not in out_synthetic_oids:
                                excl_oids.add(r_int)
            cropped_rgbs_np, eff_priority_oid = self._apply_lookalike_distractor_paste(
                cropped_rgbs_np=cropped_rgbs_np,
                raw_masks=raw_masks,
                priority_oid=eff_priority_oid,
                rng=rng,
                eff_prob=eff_lookalike,
                excluded_paste_masks=excl_paste,
                excluded_target_oids=excl_oids,
            )
        if out_extra_bool_masks is not None and warped_extra:
            if "distractor" in warped_extra and warped_extra["distractor"].any():
                warped_extra["distractor"] &= raw_masks == 0
            out_extra_bool_masks.update(warped_extra)
        if self._has_video_photo_aug:
            frames_tensor = self._apply_video_photometric_and_degradation(
                cropped_rgbs_np=cropped_rgbs_np,
                cam_pan_angle=cam_pan_angle,
                rng=rng,
                dataset_name=dataset_name,
            )
        else:
            frames_tensor = _normalize_rgb_clip(np.stack(cropped_rgbs_np, axis=0))  # [T, 3, H, W]
        return frames_tensor, raw_masks, eff_priority_oid

    def _read_random_donor_frame(
        self,
        exclude_vid_idx: Optional[int],
        rng: random.Random,
    ) -> Optional[Image.Image]:
        """Read one random RGB frame from a different video in `self.videos` (file or TAR)."""
        n_vids = len(self.videos)
        if n_vids < 2:
            return None
        for _ in range(4):
            cand_idx = rng.randrange(n_vids)
            if exclude_vid_idx is not None and cand_idx == exclude_vid_idx:
                continue
            dvid = self.videos[cand_idx]
            droot: Path = dvid["_resolved_root"]
            try:
                if dvid.get("storage") == "ustar_tar":
                    jsonl_path = droot / str(dvid["jsonl_rel"])
                    frames_dir = droot / str(dvid["frames_dir_rel"])
                    rec = self._pread_pool.read_jsonl_record(
                        jsonl_path, int(dvid["jsonl_offset"]), int(dvid["jsonl_size"])
                    )
                    tar_path = frames_dir / str(rec["tar_shard"])
                    bidx = rec["ctx_byte_index"] if rec.get("tile_streams") else rec["frame_byte_index"]
                    if not bidx:
                        continue
                    off, sz = bidx[rng.randrange(len(bidx))]
                    return self._pread_pool.read_jpeg_pil(tar_path, int(off), int(sz))
                frames_meta = dvid.get("frames") or ()
                if not frames_meta:
                    continue
                f_meta = frames_meta[rng.randrange(len(frames_meta))]
                return _read_rgb(resolve_frame_file(droot, f_meta["image_rel"]))
            except Exception:
                continue
        return None

    def _sample_distractor_patch(
        self,
        *,
        cropped_rgbs_np: List[np.ndarray],
        raw_masks: np.ndarray,
        target_oid: int,
        patch_hw: Tuple[int, int],
        vid_idx: Optional[int],
        clip_color: Tuple[float, float, float, float],
        rng: random.Random,
    ) -> np.ndarray:
        """Sample a realistic `[ph, pw, 3]` uint8 RGB distractor patch (never a black/solid box)."""
        ph, pw = int(patch_hw[0]), int(patch_hw[1])
        h, w = int(raw_masks.shape[1]), int(raw_masks.shape[2])

        # Source A: Cross-video real RGB patch with matched clip color jitter
        if len(self.videos) > 1 and rng.random() < self.synth_occlusion_cross_video_prob:
            donor_img = self._read_random_donor_frame(vid_idx, rng)
            if donor_img is not None:
                dw, dh = donor_img.size
                if dh < ph or dw < pw:
                    scale_up = max(float(ph) / max(dh, 1), float(pw) / max(dw, 1))
                    new_dw = max(int(math.ceil(dw * scale_up)), pw)
                    new_dh = max(int(math.ceil(dh * scale_up)), ph)
                    donor_img = donor_img.resize((new_dw, new_dh), Image.BILINEAR)
                    dw, dh = new_dw, new_dh
                cy = rng.randint(0, max(dh - ph, 0))
                cx = rng.randint(0, max(dw - pw, 0))
                patch_pil = TF.crop(donor_img, cy, cx, ph, pw)
                if rng.random() < 0.5:
                    patch_pil = TF.hflip(patch_pil)
                c_b, c_c, c_s, c_h = clip_color
                patch_pil = TF.adjust_brightness(patch_pil, c_b)
                patch_pil = TF.adjust_contrast(patch_pil, c_c)
                patch_pil = TF.adjust_saturation(patch_pil, c_s)
                patch_pil = TF.adjust_hue(patch_pil, c_h)
                return np.asarray(patch_pil, dtype=np.uint8)

        # Source B: Same-clip non-target RGB patch (minimizing overlap with target_oid!)
        t_src = rng.randrange(len(cropped_rgbs_np))
        src_rgb = cropped_rgbs_np[t_src]
        src_tgt = raw_masks[t_src] == target_oid
        max_y = max(h - ph, 0)
        max_x = max(w - pw, 0)
        candidates: List[Tuple[int, int]] = [
            (0, 0),
            (0, max_x),
            (max_y, 0),
            (max_y, max_x),
        ]
        for _ in range(8):
            candidates.append(
                (rng.randint(0, max_y) if max_y > 0 else 0, rng.randint(0, max_x) if max_x > 0 else 0)
            )
        best_pos = candidates[0]
        best_ov = ph * pw + 1
        for cy, cx in candidates:
            ov = int(src_tgt[cy : cy + ph, cx : cx + pw].sum())
            if ov < best_ov:
                best_ov = ov
                best_pos = (cy, cx)
                if ov == 0:
                    break
        by, bx = best_pos
        patch = src_rgb[by : by + ph, bx : bx + pw].copy()
        if rng.random() < 0.5:
            patch = patch[:, ::-1, :].copy()
        if rng.random() < 0.35:
            patch = patch[::-1, :, :].copy()
        return patch

    def _apply_synthetic_midclip_occlusion(
        self,
        *,
        cropped_rgbs_np: List[np.ndarray],
        raw_masks: np.ndarray,
        priority_oid: Optional[int],
        vid_idx: Optional[int],
        clip_color: Tuple[float, float, float, float],
        rng: random.Random,
    ) -> Tuple[List[np.ndarray], np.ndarray, Optional[int]]:
        """Realistic synthetic mid-clip occlusion & re-entry augmentation (`T >= 6`).

        Pastes a real image distractor patch (from another video or a non-target region of the
        same clip — never a black box) over a target object for `1-3` consecutive mid-clip
        frames (`t in [2, T-2]`), cleanly zeroing GT on occluded non-void pixels while strictly
        preserving `t=0..1` prompts/tracking, DAVIS void-255 pixels, and late-frame re-entry.
        """
        if self.synth_occlusion_prob <= 0.0:
            return cropped_rgbs_np, raw_masks, priority_oid
        t_len, h, w = raw_masks.shape
        if t_len < 6:
            return cropped_rgbs_np, raw_masks, priority_oid
        if rng.random() >= self.synth_occlusion_prob:
            return cropped_rgbs_np, raw_masks, priority_oid

        frame_area = float(max(h * w, 1))
        min_occ_len, max_occ_len_cfg = self.synth_occlusion_len_range

        # Find objects first visible at t <= 1 so t=0..1 remain strictly untouched
        cand_oids: List[int] = sorted(
            int(x) for x in np.unique(raw_masks[:2]) if 0 < int(x) < 255
        )
        if not cand_oids:
            return cropped_rgbs_np, raw_masks, priority_oid
        rng.shuffle(cand_oids)
        if priority_oid is not None and priority_oid in cand_oids:
            cand_oids = [priority_oid] + [o for o in cand_oids if o != priority_oid]

        chosen_target: Optional[Tuple[int, int, int, float]] = None
        for oid in cand_oids:
            obj_bin = raw_masks == oid  # [T, H, W]
            areas = obj_bin.reshape(t_len, -1).sum(axis=1)
            vis_ts = np.nonzero(areas > 0)[0]
            if len(vis_ts) < 3:
                continue
            first_t = int(vis_ts[0])
            if first_t > 1:
                continue
            t_lo = max(2, first_t + 2)
            t_hi_end = t_len - 2
            max_occ_len = min(max_occ_len_cfg, t_hi_end - t_lo + 1)
            if max_occ_len < min_occ_len:
                continue
            valid_windows: List[Tuple[int, int, float]] = []
            for occ_len in range(min_occ_len, max_occ_len + 1):
                for t_s in range(t_lo, t_hi_end - occ_len + 2):
                    t_e = t_s + occ_len - 1
                    win_areas = areas[t_s : t_e + 1]
                    if int(win_areas.max()) < 8:
                        continue
                    # Guarantee genuine post-occlusion re-appearance on >= 1 frame t > t_e!
                    if int(areas[t_e + 1 :].max()) < 8:
                        continue
                    max_frac = float(win_areas.max()) / frame_area
                    if max_frac > 0.85:
                        continue
                    valid_windows.append((t_s, t_e, max_frac))
            if valid_windows:
                t_s, t_e, max_frac = rng.choice(valid_windows)
                chosen_target = (oid, t_s, t_e, max_frac)
                break

        if chosen_target is None:
            return cropped_rgbs_np, raw_masks, priority_oid

        target_oid, t_s, t_e, max_frac = chosen_target
        is_full = (max_frac <= 0.60) and (rng.random() < self.synth_occlusion_full_prob)

        # Compute per-frame bboxes across [t_s, t_e] (reusing nearest visible bbox if already absent)
        frame_bboxes: Dict[int, Tuple[int, int, int, int]] = {}
        for t in range(t_s, t_e + 1):
            ys, xs = np.nonzero(raw_masks[t] == target_oid)
            if ys.size > 0:
                frame_bboxes[t] = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
        if not frame_bboxes:
            return cropped_rgbs_np, raw_masks, priority_oid
        vis_win_ts = sorted(frame_bboxes.keys())
        for t in range(t_s, t_e + 1):
            if t not in frame_bboxes:
                nearest_t = min(vis_win_ts, key=lambda vt: abs(vt - t))
                frame_bboxes[t] = frame_bboxes[nearest_t]

        margin_y = rng.randint(4, 12)
        margin_x = rng.randint(4, 12)
        partial_side = rng.choice(("left", "right", "top", "bottom"))
        partial_frac = rng.uniform(0.55, 0.85)
        yy_grid, xx_grid = np.ogrid[:h, :w]

        paste_masks_by_t: Dict[int, np.ndarray] = {}
        max_bh_m = 16
        max_bw_m = 16
        for t in range(t_s, t_e + 1):
            y0, x0, y1, x1 = frame_bboxes[t]
            bh = max(y1 - y0, 1)
            bw = max(x1 - x0, 1)
            tgt_t = raw_masks[t] == target_oid
            if is_full:
                cy = 0.5 * (y0 + y1 - 1)
                cx = 0.5 * (x0 + x1 - 1)
                # Semi-axes 0.72 * dim + margin mathematically inscribe the full rectangle bh x bw!
                ry = max(8.0, 0.72 * bh + float(margin_y))
                rx = max(8.0, 0.72 * bw + float(margin_x))
                pm = (((yy_grid - cy) / ry) ** 2 + ((xx_grid - cx) / rx) ** 2) <= 1.0
                pm = pm | tgt_t
            else:
                py0, px0, py1, px1 = y0, x0, y1, x1
                if partial_side == "left":
                    px1 = max(x0 + 1, min(x1, x0 + int(round(bw * partial_frac))))
                    px0 = max(0, x0 - margin_x)
                    py0 = max(0, y0 - margin_y // 2)
                    py1 = min(h, y1 + margin_y // 2)
                elif partial_side == "right":
                    px0 = min(x1 - 1, max(x0, x1 - int(round(bw * partial_frac))))
                    px1 = min(w, x1 + margin_x)
                    py0 = max(0, y0 - margin_y // 2)
                    py1 = min(h, y1 + margin_y // 2)
                elif partial_side == "top":
                    py1 = max(y0 + 1, min(y1, y0 + int(round(bh * partial_frac))))
                    py0 = max(0, y0 - margin_y)
                    px0 = max(0, x0 - margin_x // 2)
                    px1 = min(w, x1 + margin_x // 2)
                else:
                    py0 = min(y1 - 1, max(y0, y1 - int(round(bh * partial_frac))))
                    py1 = min(h, y1 + margin_y)
                    px0 = max(0, x0 - margin_x // 2)
                    px1 = min(w, x1 + margin_x // 2)
                cy = 0.5 * (py0 + py1 - 1)
                cx = 0.5 * (px0 + px1 - 1)
                ry = max(6.0, 0.60 * max(py1 - py0, 1))
                rx = max(6.0, 0.60 * max(px1 - px0, 1))
                pm = (((yy_grid - cy) / ry) ** 2 + ((xx_grid - cx) / rx) ** 2) <= 1.0
                rect_clip = np.zeros((h, w), dtype=bool)
                rect_clip[py0:py1, px0:px1] = True
                pm = pm & rect_clip

            # Strictly preserve DAVIS void-255 pixels!
            pm = pm & (raw_masks[t] != 255)
            if not pm.any():
                continue
            paste_masks_by_t[t] = pm
            pys, pxs = np.nonzero(pm)
            max_bh_m = max(max_bh_m, int(pys.max()) - int(pys.min()) + 1)
            max_bw_m = max(max_bw_m, int(pxs.max()) - int(pxs.min()) + 1)

        if not paste_masks_by_t:
            return cropped_rgbs_np, raw_masks, priority_oid

        # Reserve small extra margin (up to 6 px) for smooth +/-3 px/frame occluder motion drift
        ph = min(h, max_bh_m + 6)
        pw = min(w, max_bw_m + 6)
        donor_patch = self._sample_distractor_patch(
            cropped_rgbs_np=cropped_rgbs_np,
            raw_masks=raw_masks,
            target_oid=target_oid,
            patch_hw=(ph, pw),
            vid_idx=vid_idx,
            clip_color=clip_color,
            rng=rng,
        )

        out_masks = raw_masks.copy()
        out_rgbs = list(cropped_rgbs_np)
        for t, pm in paste_masks_by_t.items():
            pys, pxs = np.nonzero(pm)
            y0_m, y1_m = int(pys.min()), int(pys.max()) + 1
            x0_m, x1_m = int(pxs.min()), int(pxs.max()) + 1
            bh_m = y1_m - y0_m
            bw_m = x1_m - x0_m
            off_y = rng.randint(0, max(ph - bh_m, 0)) if ph >= bh_m else 0
            off_x = rng.randint(0, max(pw - bw_m, 0)) if pw >= bw_m else 0
            if ph >= bh_m and pw >= bw_m:
                patch_slice = donor_patch[off_y : off_y + bh_m, off_x : off_x + bw_m]
            else:
                patch_slice = np.asarray(
                    Image.fromarray(donor_patch, mode="RGB").resize((bw_m, bh_m), Image.BILINEAR),
                    dtype=np.uint8,
                )
            local_pm = pm[y0_m:y1_m, x0_m:x1_m]
            rgb_t = out_rgbs[t].copy()
            sub_rgb = rgb_t[y0_m:y1_m, x0_m:x1_m]
            sub_rgb[local_pm] = patch_slice[local_pm]
            out_rgbs[t] = rgb_t
            sub_m = out_masks[t, y0_m:y1_m, x0_m:x1_m]
            sub_m[local_pm] = 0

        eff_prio = priority_oid if priority_oid is not None else target_oid
        return out_rgbs, out_masks, eff_prio

    @staticmethod
    def _tile_mirror_to_hw(patch: np.ndarray, h: int, w: int) -> np.ndarray:
        """Seamlessly mirror-tile an ``[ph, pw, 3]`` uint8 patch to ``[h, w, 3]`` (zero hard tile edges)."""
        ph, pw = int(patch.shape[0]), int(patch.shape[1])
        if ph >= h and pw >= w:
            return patch[:h, :w].copy()
        row_2 = np.concatenate((patch, patch[:, ::-1, :]), axis=1)
        tile_2x2 = np.concatenate((row_2, row_2[::-1, :, :]), axis=0)
        rep_y = (h + tile_2x2.shape[0] - 1) // max(tile_2x2.shape[0], 1)
        rep_x = (w + tile_2x2.shape[1] - 1) // max(tile_2x2.shape[1], 1)
        return np.tile(tile_2x2, (rep_y, rep_x, 1))[:h, :w].copy()

    def _apply_moving_occluder_sweep(
        self,
        *,
        cropped_rgbs_np: List[np.ndarray],
        raw_masks: np.ndarray,
        priority_oid: Optional[int],
        rng: random.Random,
        eff_prob: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], np.ndarray, Optional[int]]:
        """Wave-23 Candidate 1: Moving Same-Clip Sweeping Partial-Occluder Strip.

        Synthesizes a physically realistic same-scene foreground bar/ribbon (textured strictly
        from same-clip non-target pixels so there is zero color/focus domain shift) that sweeps
        at exact constant velocity across a frame-0 target over ``t_s..t_e`` (``1 <= t_s < t_e <= T-2``).

        Guarantees:
          - Zero RNG draws when effective prob <= 0.0.
          - Frame 0 (``t=0``) RGB and masks are 100% untouched.
          - Strictly preserves all ``255`` void pixels (RGB and mask).
          - Guarantees >= 1 clean post-sweep reappearance frame (``t > t_e``) for the swept target.
          - On long ``T >= 12`` clips (e.g. ``T=16`` Chunk-Carry TBPTT), preferentially places
            sweeps straddling the chunk boundary ``T // 2`` to train cross-chunk re-acquisition.
          - Surface texture shifts rigidly with the bar for physically consistent local optical flow.
        """
        p = self.occluder_sweep_prob if eff_prob is None else float(eff_prob)
        if p <= 0.0:
            return cropped_rgbs_np, raw_masks, priority_oid
        t_len, h, w = raw_masks.shape
        if t_len < 4 or h < 16 or w < 16:
            return cropped_rgbs_np, raw_masks, priority_oid
        if rng.random() >= p:
            return cropped_rgbs_np, raw_masks, priority_oid

        m0_counts = np.bincount(raw_masks[0].ravel(), minlength=256)
        max_tgt_px = int(0.55 * float(h * w))
        cand_oids = [int(oid) for oid in range(1, 255) if 24 <= int(m0_counts[oid]) <= max_tgt_px]
        if not cand_oids:
            return cropped_rgbs_np, raw_masks, priority_oid
        rng.shuffle(cand_oids)
        if priority_oid is not None and priority_oid in cand_oids:
            cand_oids = [int(priority_oid)] + [o for o in cand_oids if o != priority_oid]

        win_lo = 2 if t_len < 12 else 3
        win_hi = min(4, t_len - 2) if t_len < 12 else min(6, t_len - 3)
        if win_hi < win_lo:
            return cropped_rgbs_np, raw_masks, priority_oid

        chosen: Optional[Tuple[int, int, int]] = None
        half_t = t_len // 2
        for oid in cand_oids:
            obj_bin = raw_masks == oid
            areas = obj_bin.reshape(t_len, -1).sum(axis=1)
            if int(areas[0]) < 24:
                continue
            valid_wins: List[Tuple[int, int]] = []
            cross_wins: List[Tuple[int, int]] = []
            for L in range(win_lo, win_hi + 1):
                for t_s in range(1, t_len - L):
                    t_e = t_s + L - 1
                    # Strict target presence during sweep AND post-sweep reappearance on t > t_e
                    if int(areas[t_s : t_e + 1].max()) < 16:
                        continue
                    if int(areas[t_e + 1 :].max()) < 12:
                        continue
                    valid_wins.append((t_s, t_e))
                    if t_len >= 12 and t_s < half_t <= t_e:
                        cross_wins.append((t_s, t_e))
            if valid_wins:
                if cross_wins and rng.random() < 0.55:
                    t_s, t_e = rng.choice(cross_wins)
                else:
                    t_s, t_e = rng.choice(valid_wins)
                chosen = (oid, t_s, t_e)
                break

        if chosen is None:
            return cropped_rgbs_np, raw_masks, priority_oid

        target_oid, t_s, t_e = chosen
        # Collect per-frame target centroid & bbox size across [t_s, t_e]
        bboxes: Dict[int, Tuple[float, float, float, float]] = {}
        for t in range(t_s, t_e + 1):
            ys, xs = np.nonzero(raw_masks[t] == target_oid)
            if ys.size >= 4:
                cy_t = float(ys.mean())
                cx_t = float(xs.mean())
                bh_t = float(int(ys.max()) - int(ys.min()) + 1)
                bw_t = float(int(xs.max()) - int(xs.min()) + 1)
                bboxes[t] = (cy_t, cx_t, bh_t, bw_t)
        if not bboxes:
            return cropped_rgbs_np, raw_masks, priority_oid
        vis_ts = sorted(bboxes.keys())
        for t in range(t_s, t_e + 1):
            if t not in bboxes:
                nearest_t = min(vis_ts, key=lambda vt: abs(vt - t))
                bboxes[t] = bboxes[nearest_t]

        horiz_sweep = rng.random() < 0.75
        tilt_rad = math.radians(rng.uniform(-self.occluder_sweep_max_tilt_deg, self.occluder_sweep_max_tilt_deg))
        if horiz_sweep:
            nx = math.cos(tilt_rad)
            ny = math.sin(tilt_rad)
            axis_len = float(w)
            tgt_spans = [bboxes[t][3] for t in range(t_s, t_e + 1)]
            ortho_spans = [bboxes[t][2] for t in range(t_s, t_e + 1)]
        else:
            nx = -math.sin(tilt_rad)
            ny = math.cos(tilt_rad)
            axis_len = float(h)
            tgt_spans = [bboxes[t][2] for t in range(t_s, t_e + 1)]
            ortho_spans = [bboxes[t][3] for t in range(t_s, t_e + 1)]

        tgt_spans.sort()
        ortho_spans.sort()
        med_tgt_span = float(tgt_spans[len(tgt_spans) // 2])
        med_ortho_span = float(ortho_spans[len(ortho_spans) // 2])

        sw_lo, sw_hi = self.occluder_sweep_width_range
        raw_strip_w = med_tgt_span * rng.uniform(sw_lo, sw_hi)
        min_sw = max(8.0, 0.04 * axis_len)
        max_sw = max(min_sw, min(0.38 * axis_len, max(16.0, 1.35 * med_tgt_span)))
        strip_w = min(max(raw_strip_w, min_sw), max_sw)
        half_w = 0.5 * strip_w

        finite_len = rng.random() < 0.35
        half_len = max(24.0, rng.uniform(0.75, 1.45) * med_ortho_span) if finite_len else 0.0

        cy_s, cx_s = bboxes[t_s][0], bboxes[t_s][1]
        cy_e, cx_e = bboxes[t_e][0], bboxes[t_e][1]
        dir_sign = -1.0 if rng.random() < 0.5 else 1.0
        sweep_amp = rng.uniform(0.38, 0.72) * (0.5 * med_tgt_span + half_w)
        tgt_dn = (cx_e - cx_s) * nx + (cy_e - cy_s) * ny
        if abs(tgt_dn + 2.0 * dir_sign * sweep_amp) < 1.1 * sweep_amp:
            dir_sign = -dir_sign
        s_start = -dir_sign * sweep_amp
        s_end = dir_sign * sweep_amp

        yy = np.arange(h, dtype=np.float32)[:, None]
        xx = np.arange(w, dtype=np.float32)[None, :]
        nx_f = np.float32(nx)
        ny_f = np.float32(ny)
        denom = float(max(t_e - t_s, 1))

        occ_by_t: Dict[int, Tuple[np.ndarray, float, float]] = {}
        total_tgt_occ = 0
        for t in range(t_s, t_e + 1):
            u = float(t - t_s) / denom
            s_t = s_start + u * (s_end - s_start)
            bcx = cx_s + u * (cx_e - cx_s) + s_t * nx
            bcy = cy_s + u * (cy_e - cy_s) + s_t * ny
            dx_g = xx - np.float32(bcx)
            dy_g = yy - np.float32(bcy)
            d_n = dx_g * nx_f + dy_g * ny_f
            occ = np.abs(d_n) <= half_w
            if finite_len:
                d_t = -dx_g * ny_f + dy_g * nx_f
                occ &= np.abs(d_t) <= half_len
            # Strictly preserve void-255 pixels!
            occ &= raw_masks[t] != 255
            if occ.any():
                occ_by_t[t] = (occ, bcy, bcx)
                total_tgt_occ += int(np.count_nonzero(occ & (raw_masks[t] == target_oid)))

        if total_tgt_occ < 8 or not occ_by_t:
            return cropped_rgbs_np, raw_masks, priority_oid

        # Sample same-clip non-target background texture (zero cross-video color/focus domain shift!)
        t_tex = 0 if rng.random() < 0.5 else t_s
        src_rgb = cropped_rgbs_np[t_tex]
        src_fg = (raw_masks[t_tex] > 0) & (raw_masks[t_tex] < 255)
        tex_h = min(h, max(32, h // 2))
        tex_w = min(w, max(32, w // 2))
        max_ty = max(h - tex_h, 0)
        max_tx = max(w - tex_w, 0)
        tex_cands: List[Tuple[int, int]] = [(0, 0), (0, max_tx), (max_ty, 0), (max_ty, max_tx)]
        for _ in range(8):
            tex_cands.append(
                (rng.randint(0, max_ty) if max_ty > 0 else 0, rng.randint(0, max_tx) if max_tx > 0 else 0)
            )
        best_ty, best_tx = tex_cands[0]
        best_ov = tex_h * tex_w + 1
        for cy_c, cx_c in tex_cands:
            ov = int(src_fg[cy_c : cy_c + tex_h, cx_c : cx_c + tex_w].sum())
            if ov < best_ov:
                best_ov = ov
                best_ty, best_tx = cy_c, cx_c
                if ov == 0:
                    break
        patch = src_rgb[best_ty : best_ty + tex_h, best_tx : best_tx + tex_w].copy()
        if rng.random() < 0.5:
            patch = patch[:, ::-1, :]
        if rng.random() < 0.5:
            patch = patch[::-1, :, :]
        # Subtle tone offset via uint8 LUT so foreground occluder has natural depth separation
        tone_gain = rng.uniform(0.84, 1.16)
        tone_bias = rng.uniform(-12.0, 12.0)
        tone_lut = np.clip(np.rint(np.arange(256, dtype=np.float32) * tone_gain + tone_bias), 0.0, 255.0).astype(
            np.uint8
        )
        patch = tone_lut[patch]
        bg_tex = self._tile_mirror_to_hw(patch, h, w)

        first_occ_t = min(occ_by_t.keys())
        _, ref_bcy, ref_bcx = occ_by_t[first_occ_t]
        feather_px = self.occluder_sweep_feather_px
        out_rgbs = list(cropped_rgbs_np)
        out_masks = raw_masks.copy()

        for t, (occ, bcy, bcx) in occ_by_t.items():
            oys, oxs = np.nonzero(occ)
            y0_o, y1_o = int(oys.min()), int(oys.max()) + 1
            x0_o, x1_o = int(oxs.min()), int(oxs.max()) + 1
            local_occ = occ[y0_o:y1_o, x0_o:x1_o]
            shift_y = int(round(bcy - ref_bcy))
            shift_x = int(round(bcx - ref_bcx))
            tex_ys = (np.arange(y0_o, y1_o) - shift_y) % h
            tex_xs = (np.arange(x0_o, x1_o) - shift_x) % w
            tex_sub = bg_tex[tex_ys[:, None], tex_xs[None, :]]

            rgb_t = out_rgbs[t].copy()
            sub_rgb = rgb_t[y0_o:y1_o, x0_o:x1_o]
            if feather_px <= 0:
                sub_rgb[local_occ] = tex_sub[local_occ]
            else:
                inner = self._erode_bool_4n(local_occ, steps=feather_px)
                rim = local_occ & (~inner)
                if inner.any():
                    sub_rgb[inner] = tex_sub[inner]
                if rim.any():
                    blended = 0.65 * tex_sub[rim].astype(np.float32) + 0.35 * sub_rgb[rim].astype(np.float32)
                    sub_rgb[rim] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
            out_rgbs[t] = rgb_t
            out_masks[t, y0_o:y1_o, x0_o:x1_o][local_occ] = 0

        eff_prio = priority_oid if priority_oid is not None else target_oid
        return out_rgbs, out_masks, eff_prio

    def _apply_lookalike_distractor_paste(
        self,
        *,
        cropped_rgbs_np: List[np.ndarray],
        raw_masks: np.ndarray,
        priority_oid: Optional[int],
        rng: random.Random,
        eff_prob: Optional[float] = None,
        excluded_paste_masks: Optional[np.ndarray] = None,
        excluded_target_oids: Optional[Sequence[int] | Set[int]] = None,
    ) -> Tuple[List[np.ndarray], Optional[int]]:
        """Wave-20 Identical-Lookalike Distractor Copy-Paste Augmentation (with Wave-28 lineage exclusion).

        On `lookalike_paste_prob` fraction of clips, pastes a horizontally-flipped, laterally-shifted
        clone of an active frame-0 target object across the clip strictly onto pure background pixels
        (`raw_masks[t] == 0` and not in `excluded_paste_masks[t]`) as an explicit hard-negative MOSE
        lookalike distractor.

        Guarantees:
        - Zero RNG calls & exact bit-for-bit legacy parity when `lookalike_paste_prob <= 0.0` (and when
          `excluded_paste_masks` and `excluded_target_oids` are unset/empty).
        - NEVER overwrites ANY real foreground object (`0 < raw_masks[t] < 255`), void-255 pixel, or
          excluded ancestor/descendant lineage pixel (`excluded_paste_masks[t] == True`).
        - `raw_masks` (and therefore `t=0` prompts & all GT targets) are 100% unmodified.
        - Preserves/returns `eff_priority_oid` (matching `_apply_synthetic_midclip_occlusion`) so
          the cloned object is guaranteed to be tracked in `chosen[:max_objects]` on crowded MOSE clips.
        """
        p = self.lookalike_paste_prob if eff_prob is None else float(eff_prob)
        if p <= 0.0:
            return cropped_rgbs_np, priority_oid
        t_len, h, w = raw_masks.shape
        if t_len < 1 or h < 8 or w < 8:
            return cropped_rgbs_np, priority_oid
        if rng.random() >= p:
            return cropped_rgbs_np, priority_oid

        excl_mask: Optional[np.ndarray] = None
        if excluded_paste_masks is not None:
            if tuple(excluded_paste_masks.shape) != (t_len, h, w):
                raise ValueError(
                    f"excluded_paste_masks must have shape {(t_len, h, w)}, got {tuple(excluded_paste_masks.shape)}"
                )
            excl_b = np.asarray(excluded_paste_masks, dtype=np.bool_)
            if excl_b.any():
                excl_mask = excl_b
        excl_oids: Optional[Set[int]] = {int(o) for o in excluded_target_oids} if excluded_target_oids else None

        m0 = raw_masks[0]
        m0_excl = excl_mask[0] if excl_mask is not None else None
        frame_area = float(max(h * w, 1))
        cand_oids: List[int] = []
        for x in np.unique(m0):
            oid = int(x)
            if not (0 < oid < 255):
                continue
            if excl_oids is not None and oid in excl_oids:
                continue
            px = int(np.count_nonzero(m0 == oid))
            if px >= 16 and (float(px) / frame_area) <= 0.35:
                cand_oids.append(oid)
        if not cand_oids:
            return cropped_rgbs_np, priority_oid

        if priority_oid is not None and priority_oid in cand_oids:
            target_oid = int(priority_oid)
        else:
            target_oid = int(rng.choice(cand_oids))

        ys0, xs0 = np.nonzero(m0 == target_oid)
        if ys0.size < 16:
            return cropped_rgbs_np, priority_oid
        y0_0, y1_0 = int(ys0.min()), int(ys0.max()) + 1
        x0_0, x1_0 = int(xs0.min()), int(xs0.max()) + 1
        bh0 = max(y1_0 - y0_0, 1)
        bw0 = max(x1_0 - x0_0, 1)
        obj0_flip = (m0[y0_0:y1_0, x0_0:x1_0] == target_oid)[:, ::-1]

        def _count_clean_paste_pixels(dy_c: int, dx_c: int) -> int:
            dst_y0 = y0_0 + dy_c
            dst_x0 = x0_0 + dx_c
            dst_y1 = dst_y0 + bh0
            dst_x1 = dst_x0 + bw0
            cy0 = max(0, dst_y0)
            cx0 = max(0, dst_x0)
            cy1 = min(h, dst_y1)
            cx1 = min(w, dst_x1)
            if cy1 <= cy0 or cx1 <= cx0:
                return 0
            sy0 = cy0 - dst_y0
            sx0 = cx0 - dst_x0
            sy1 = sy0 + (cy1 - cy0)
            sx1 = sx0 + (cx1 - cx0)
            bg_ok = m0[cy0:cy1, cx0:cx1] == 0
            if m0_excl is not None:
                bg_ok = bg_ok & (~m0_excl[cy0:cy1, cx0:cx1])
            return int(np.count_nonzero(obj0_flip[sy0:sy1, sx0:sx1] & bg_ok))

        # Evaluate laterally-shifted candidate placements (right, left, mirror-x + small vertical jitter)
        gap_min = max(4, bw0 // 8)
        gap_max = max(gap_min + 4, min(w // 3, bw0 // 2 + 24))
        dy_lim = min(max(bh0 // 3, 4), max(h // 6, 4))
        cand_shifts: List[Tuple[int, int]] = []
        for _ in range(3):
            gap = rng.randint(gap_min, gap_max)
            dy_j = rng.randint(-dy_lim, dy_lim)
            cand_shifts.append((dy_j, bw0 + gap))
            cand_shifts.append((dy_j, -(bw0 + gap)))
        # Mirror horizontally across frame center as a clean fallback
        mirror_dx = (w - x1_0) - x0_0
        if abs(mirror_dx) >= max(8, bw0 // 2):
            cand_shifts.append((0, mirror_dx))
            cand_shifts.append((rng.randint(-dy_lim, dy_lim), mirror_dx))

        rng.shuffle(cand_shifts)
        best_shift: Optional[Tuple[int, int]] = None
        best_clean = 0
        for dy_c, dx_c in cand_shifts:
            clean_px = _count_clean_paste_pixels(dy_c, dx_c)
            if clean_px > best_clean:
                best_clean = clean_px
                best_shift = (dy_c, dx_c)
        if best_shift is None or best_clean < 16:
            return cropped_rgbs_np, priority_oid

        base_dy, base_dx = best_shift
        # Subtle clip-consistent drift so the lookalike moves realistically without locking rigidly
        vx = rng.uniform(-1.5, 1.5)
        vy = rng.uniform(-0.75, 0.75)

        out_rgbs = list(cropped_rgbs_np)
        last_vis_crop: Optional[Tuple[np.ndarray, np.ndarray, int, int]] = None
        pasted_any = False
        for t in range(t_len):
            mt = raw_masks[t]
            yst, xst = np.nonzero(mt == target_oid)
            if yst.size >= 8:
                y0_t, y1_t = int(yst.min()), int(yst.max()) + 1
                x0_t, x1_t = int(xst.min()), int(xst.max()) + 1
                obj_flip_t = (mt[y0_t:y1_t, x0_t:x1_t] == target_oid)[:, ::-1]
                rgb_flip_t = cropped_rgbs_np[t][y0_t:y1_t, x0_t:x1_t][:, ::-1, :].copy()
                last_vis_crop = (obj_flip_t, rgb_flip_t, y0_t, x0_t)
            elif last_vis_crop is None:
                continue

            assert last_vis_crop is not None
            obj_flip_t, rgb_flip_t, ref_y0, ref_x0 = last_vis_crop
            bh_t, bw_t = obj_flip_t.shape
            dst_y0 = ref_y0 + base_dy + int(round(vy * t))
            dst_x0 = ref_x0 + base_dx + int(round(vx * t))
            dst_y1 = dst_y0 + bh_t
            dst_x1 = dst_x0 + bw_t

            cy0 = max(0, dst_y0)
            cx0 = max(0, dst_x0)
            cy1 = min(h, dst_y1)
            cx1 = min(w, dst_x1)
            if cy1 <= cy0 or cx1 <= cx0:
                continue

            sy0 = cy0 - dst_y0
            sx0 = cx0 - dst_x0
            sy1 = sy0 + (cy1 - cy0)
            sx1 = sx0 + (cx1 - cx0)

            # Strictly paint ONLY onto pure non-lineage background pixels (`mt == 0` & `~excl_mask[t]`);
            # never touch FG, void-255, or excluded ancestor/descendant lineage regions!
            paste_valid = obj_flip_t[sy0:sy1, sx0:sx1] & (mt[cy0:cy1, cx0:cx1] == 0)
            if excl_mask is not None:
                paste_valid = paste_valid & (~excl_mask[t, cy0:cy1, cx0:cx1])
            if not paste_valid.any():
                continue
            rgb_t = out_rgbs[t].copy()
            sub_rgb = rgb_t[cy0:cy1, cx0:cx1]
            sub_rgb[paste_valid] = rgb_flip_t[sy0:sy1, sx0:sx1][paste_valid]
            out_rgbs[t] = rgb_t
            pasted_any = True

        eff_prio = priority_oid if priority_oid is not None else (target_oid if pasted_any else None)
        return out_rgbs, eff_prio

    @staticmethod
    def _erode_bool_4n(mask: np.ndarray, steps: int = 1) -> np.ndarray:
        """Fast pure-NumPy 4-neighbor binary erosion with zero-padded borders."""
        cur = mask
        for _ in range(max(int(steps), 0)):
            if cur.shape[0] < 3 or cur.shape[1] < 3:
                return np.zeros_like(cur, dtype=bool)
            p = np.pad(cur, 1, mode="constant", constant_values=False)
            cur = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        return cur

    @staticmethod
    def _sample_donor_frame_indices(dvid: Dict[str, Any], t_len: int, rng: random.Random) -> List[int]:
        """Sample ``t_len`` smooth monotonic frame indices for a cross-video Copy-Paste donor."""
        n = int(dvid["_num_frames"])
        if n <= 1:
            return [0] * t_len
        non_empty: List[int] = dvid["_non_empty_indices"] or list(range(n))
        reverse = rng.random() < 0.25
        span = max(t_len - 1, 0)
        for stride in (rng.choice((1, 2)), 1):
            req = stride * span
            anc = [i for i in non_empty if (i - req >= 0 if reverse else i + req <= n - 1)]
            if not anc:
                reverse = not reverse
                anc = [i for i in non_empty if (i - req >= 0 if reverse else i + req <= n - 1)]
            if anc:
                start = int(rng.choice(anc))
                step = -stride if reverse else stride
                return [start + i * step for i in range(t_len)]
        anchor = int(rng.choice(non_empty))
        fwd = (n - 1) - anchor
        if (not reverse and anchor > fwd) or (reverse and fwd > anchor):
            reverse = not reverse
        if not reverse:
            return [min(anchor + i, n - 1) for i in range(t_len)]
        return [max(anchor - i, 0) for i in range(t_len)]

    def _read_donor_object_track_with_idx(
        self,
        *,
        exclude_vid_idx: Optional[int],
        t_len: int,
        rng: random.Random,
        exclude_vid_idxs: Optional[set[int]] = None,
    ) -> Optional[
        Tuple[List[Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]]], Tuple[int, int], int]
    ]:
        """Load ONE complete moving ``t_len``-frame foreground object track plus its donor ``vid_idx``."""
        n_vids = len(self.videos)
        if n_vids < 2:
            return None
        min_vis = min(2, t_len)
        draft_sz = (max(self.crop_w, 64), max(self.crop_h, 64))
        use_extra_excl = bool(exclude_vid_idxs) and (
            len(exclude_vid_idxs | ({exclude_vid_idx} if exclude_vid_idx is not None else set())) < n_vids
        )

        for _ in range(4):
            cand_idx = rng.randrange(n_vids)
            if exclude_vid_idx is not None and cand_idx == exclude_vid_idx:
                continue
            if use_extra_excl and exclude_vid_idxs is not None and cand_idx in exclude_vid_idxs:
                continue
            dvid = self.videos[cand_idx]
            droot: Path = dvid["_resolved_root"]
            f_indices = self._sample_donor_frame_indices(dvid, t_len, rng)
            try:
                if dvid.get("storage") == "ustar_tar":
                    jsonl_path = droot / str(dvid["jsonl_rel"])
                    frames_dir = droot / str(dvid["frames_dir_rel"])
                    rec = self._pread_pool.read_jsonl_record(
                        jsonl_path, int(dvid["jsonl_offset"]), int(dvid["jsonl_size"])
                    )
                    tar_path = frames_dir / str(rec["tar_shard"])
                    bidx = rec["ctx_byte_index"] if rec.get("tile_streams") else rec["frame_byte_index"]
                    if not bidx:
                        continue
                    full_h, full_w = int(rec["height"]), int(rec["width"])
                    full_area = float(max(full_h * full_w, 1))
                    f0 = int(f_indices[0])
                    cand_tracks: List[Tuple[Mapping[str, Any], Dict[int, int]]] = []
                    for tr in rec.get("tracks") or ():
                        if _is_void_region_ignore_track(tr):
                            continue
                        fmap = _track_frame_pos_map(tr)
                        if f0 not in fmap or not _is_positive_mask_obs(tr, fmap[f0]):
                            continue
                        vis_cnt = sum(1 for fn in f_indices if fn in fmap and _is_positive_mask_obs(tr, fmap[fn]))
                        if vis_cnt < min_vis:
                            continue
                        boxes = tr.get("boxes") or ()
                        pos0 = fmap[f0]
                        if pos0 < len(boxes) and len(boxes[pos0]) >= 4:
                            ba = max(0.0, float(boxes[pos0][2])) * max(0.0, float(boxes[pos0][3])) / full_area
                            if ba < 0.002 or ba > 0.45:
                                continue
                        cand_tracks.append((tr, fmap))
                    if not cand_tracks:
                        continue
                    tr, fmap = rng.choice(cand_tracks)

                    def _decode_tar_rgb(fn_i: int, expect_wh: Optional[Tuple[int, int]]) -> Image.Image:
                        off, sz = int(bidx[fn_i][0]), int(bidx[fn_i][1])
                        jb = self._pread_pool.pread_bytes(tar_path, off, sz)
                        with Image.open(io.BytesIO(jb)) as im:
                            im.draft("RGB", draft_sz)
                            rgb = im.convert("RGB")
                        if expect_wh is not None and rgb.size != expect_wh:
                            rgb = rgb.resize(expect_wh, Image.BILINEAR)
                        return rgb

                    def _decode_tar_mask_crop(
                        pos_i: int, out_h: int, out_w: int
                    ) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
                        rle_val = tr["masks"][pos_i]
                        boxes = tr.get("boxes") or ()
                        box_xywh = boxes[pos_i] if pos_i < len(boxes) else None
                        if box_xywh and len(box_xywh) >= 4 and float(box_xywh[2]) > 0 and float(box_xywh[3]) > 0:
                            bx0 = max(0, int(math.floor(float(box_xywh[0]))) - 2)
                            by0 = max(0, int(math.floor(float(box_xywh[1]))) - 2)
                            bx1 = min(full_w, int(math.ceil(float(box_xywh[0]) + float(box_xywh[2]))) + 2)
                            by1 = min(full_h, int(math.ceil(float(box_xywh[1]) + float(box_xywh[3]))) + 2)
                            roi_m = decode_coco_rle_roi(rle_val, full_h, full_w, bx0, by0, bx1, by1)
                            if not roi_m.any():
                                return None
                            if (full_h, full_w) == (out_h, out_w):
                                res_roi = roi_m
                                dx0, dy0, dx1, dy1 = bx0, by0, bx1, by1
                            else:
                                sx = float(out_w) / float(max(full_w, 1))
                                sy = float(out_h) / float(max(full_h, 1))
                                dx0 = max(0, min(out_w - 1, int(round(bx0 * sx))))
                                dy0 = max(0, min(out_h - 1, int(round(by0 * sy))))
                                dx1 = max(dx0 + 1, min(out_w, int(round(bx1 * sx))))
                                dy1 = max(dy0 + 1, min(out_h, int(round(by1 * sy))))
                                res_roi = (
                                    np.asarray(
                                        Image.fromarray(roi_m.astype(np.uint8) * 255, mode="L").resize(
                                            (dx1 - dx0, dy1 - dy0), Image.NEAREST
                                        ),
                                        dtype=np.uint8,
                                    )
                                    > 0
                                )
                            ys_r, xs_r = np.nonzero(res_roi)
                            if ys_r.size == 0:
                                return None
                            ry0, ry1 = int(ys_r.min()), int(ys_r.max()) + 1
                            rx0, rx1 = int(xs_r.min()), int(xs_r.max()) + 1
                            return res_roi[ry0:ry1, rx0:rx1].copy(), (dy0 + ry0, dx0 + rx0, dy0 + ry1, dx0 + rx1)

                        full_m = decode_coco_rle(rle_val, height=full_h, width=full_w)
                        if not full_m.any():
                            return None
                        if (full_h, full_w) != (out_h, out_w):
                            full_m = (
                                np.asarray(
                                    Image.fromarray(full_m.astype(np.uint8) * 255, mode="L").resize(
                                        (out_w, out_h), Image.NEAREST
                                    ),
                                    dtype=np.uint8,
                                )
                                > 0
                            )
                        ys_f, xs_f = np.nonzero(full_m)
                        if ys_f.size == 0:
                            return None
                        fy0, fy1 = int(ys_f.min()), int(ys_f.max()) + 1
                        fx0, fx1 = int(xs_f.min()), int(xs_f.max()) + 1
                        return full_m[fy0:fy1, fx0:fx1].copy(), (fy0, fx0, fy1, fx1)

                    rgb0 = _decode_tar_rgb(f0, None)
                    dw0, dh0 = rgb0.size
                    dec0 = _decode_tar_mask_crop(fmap[f0], dh0, dw0)
                    if dec0 is None:
                        continue
                    m0_crop, b0 = dec0
                    px0 = int(np.count_nonzero(m0_crop))
                    if px0 < 32 or (float(px0) / float(max(dh0 * dw0, 1))) > 0.42:
                        continue
                    rgb0_np = np.asarray(rgb0, dtype=np.uint8)
                    crops: List[Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]]] = [
                        (rgb0_np[b0[0] : b0[2], b0[1] : b0[3]].copy(), m0_crop, b0)
                    ]
                    vis_ok = 1
                    for fn in f_indices[1:]:
                        if fn not in fmap or not _is_positive_mask_obs(tr, fmap[fn]):
                            crops.append(None)
                            continue
                        dect = _decode_tar_mask_crop(fmap[fn], dh0, dw0)
                        if dect is None:
                            crops.append(None)
                            continue
                        mt_crop, bt = dect
                        if int(np.count_nonzero(mt_crop)) < 8:
                            crops.append(None)
                            continue
                        rgbt_np = np.asarray(_decode_tar_rgb(fn, (dw0, dh0)), dtype=np.uint8)
                        crops.append((rgbt_np[bt[0] : bt[2], bt[1] : bt[3]].copy(), mt_crop, bt))
                        vis_ok += 1
                    if vis_ok >= min_vis:
                        return crops, (dh0, dw0), cand_idx
                    continue

                # File-based donor video (DAVIS / MOSE / YTVOS / autolabel_video)
                frames_meta = dvid.get("frames") or ()
                if not frames_meta:
                    continue
                m0_raw = _read_mask_uint8(resolve_frame_file(droot, frames_meta[f_indices[0]]["mask_rel"]))
                mh0, mw0 = int(m0_raw.shape[0]), int(m0_raw.shape[1])
                m0_area = float(max(mh0 * mw0, 1))
                cand_oids: List[int] = []
                for x in np.unique(m0_raw):
                    oid = int(x)
                    if not (0 < oid < 255):
                        continue
                    px = int(np.count_nonzero(m0_raw == oid))
                    if px >= 32 and (float(px) / m0_area) <= 0.42:
                        cand_oids.append(oid)
                if not cand_oids:
                    continue
                donor_oid = int(rng.choice(cand_oids))

                def _read_file_rgb(fn_i: int, expect_wh: Optional[Tuple[int, int]]) -> Image.Image:
                    with Image.open(resolve_frame_file(droot, frames_meta[fn_i]["image_rel"])) as im:
                        im.draft("RGB", draft_sz)
                        rgb = im.convert("RGB")
                    if expect_wh is not None and rgb.size != expect_wh:
                        rgb = rgb.resize(expect_wh, Image.BILINEAR)
                    return rgb

                rgb0 = _read_file_rgb(f_indices[0], None)
                dw0, dh0 = rgb0.size
                m0_bin = m0_raw == donor_oid
                if (mh0, mw0) != (dh0, dw0):
                    m0_bin = (
                        np.asarray(
                            Image.fromarray(m0_bin.astype(np.uint8) * 255, mode="L").resize((dw0, dh0), Image.NEAREST),
                            dtype=np.uint8,
                        )
                        > 0
                    )
                if int(np.count_nonzero(m0_bin)) < 24:
                    continue
                ys0, xs0 = np.nonzero(m0_bin)
                b0 = (int(ys0.min()), int(xs0.min()), int(ys0.max()) + 1, int(xs0.max()) + 1)
                rgb0_np = np.asarray(rgb0, dtype=np.uint8)
                crops = [
                    (rgb0_np[b0[0] : b0[2], b0[1] : b0[3]].copy(), m0_bin[b0[0] : b0[2], b0[1] : b0[3]].copy(), b0)
                ]
                vis_ok = 1
                for fn in f_indices[1:]:
                    mt_raw = _read_mask_uint8(resolve_frame_file(droot, frames_meta[fn]["mask_rel"]))
                    mt_bin = mt_raw == donor_oid
                    if not mt_bin.any():
                        crops.append(None)
                        continue
                    if mt_bin.shape != (dh0, dw0):
                        mt_bin = (
                            np.asarray(
                                Image.fromarray(mt_bin.astype(np.uint8) * 255, mode="L").resize(
                                    (dw0, dh0), Image.NEAREST
                                ),
                                dtype=np.uint8,
                            )
                            > 0
                        )
                    if int(np.count_nonzero(mt_bin)) < 8:
                        crops.append(None)
                        continue
                    rgbt_np = np.asarray(_read_file_rgb(fn, (dw0, dh0)), dtype=np.uint8)
                    yst, xst = np.nonzero(mt_bin)
                    bt = (int(yst.min()), int(xst.min()), int(yst.max()) + 1, int(xst.max()) + 1)
                    crops.append(
                        (rgbt_np[bt[0] : bt[2], bt[1] : bt[3]].copy(), mt_bin[bt[0] : bt[2], bt[1] : bt[3]].copy(), bt)
                    )
                    vis_ok += 1
                if vis_ok >= min_vis:
                    return crops, (dh0, dw0), cand_idx
            except Exception:
                continue
        return None

    def _read_donor_object_track(
        self,
        *,
        exclude_vid_idx: Optional[int],
        t_len: int,
        rng: random.Random,
    ) -> Optional[Tuple[List[Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]]], Tuple[int, int]]]:
        """Load ONE complete moving ``t_len``-frame foreground object track from a donor video.

        Uses fast libjpeg ``Image.draft()`` + single-track selective RLE ROI decoding (TAR) or
        frame-0 pre-filtering (file-based) so amortized CPU cost stays minimal.
        Returns ``(per_frame_crops, (donor_h, donor_w))`` where each entry is ``None`` (absent on
        frame ``t``) or ``(rgb_crop_u8, mask_crop_bool, (y0, x0, y1, x1))``.
        """
        res = self._read_donor_object_track_with_idx(exclude_vid_idx=exclude_vid_idx, t_len=t_len, rng=rng)
        if res is None:
            return None
        return res[0], res[1]

    def _apply_cross_video_copy_paste(
        self,
        *,
        cropped_rgbs_np: List[np.ndarray],
        raw_masks: np.ndarray,
        priority_oid: Optional[int],
        vid_idx: Optional[int],
        rng: random.Random,
        eff_prob: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], np.ndarray, Optional[int]]:
        """Wave-22 Pillar 2 + Wave-23 Candidate 2: Temporally-Coherent Cross-Video Multi-Object Copy-Paste.

        Pastes 1..``copy_paste_max_pastes`` complete moving ``T``-frame foreground object tracks from
        donor videos onto the clip across all ``T`` frames with realistic Z-ordering (occluding
        existing targets with exact GT updates OR placed behind existing targets), gentle clip-matched
        lighting adaptation, 1px RGB boundary feathering (strictly binary GT mask), and optional
        Wave-23 peer-scale + crossing trajectory dynamics (``copy_paste_peer_scale_prob``).

        Guarantees:
          - Zero RNG draws when effective ``copy_paste_prob <= 0.0``.
          - 100% bit-exact Wave-22 parity when ``copy_paste_max_pastes == 1`` and
            ``copy_paste_peer_scale_prob == 0.0`` (zero extra RNG calls).
          - Strictly preserves all DAVIS/autolabel ``255`` void pixels (both RGB and mask).
          - When ``K_f0 < max_objects`` (and not distractor mode), assigns fresh unused IDs in
            ``1..254`` so ``__getitem__`` tracks pasted donors (boosting MOSE crowd density ``K``).
          - Strict frame-0 survival guard prevents occluding placements from wiping out any host
            (or earlier pasted) frame-0 target while allowing genuine dynamic mid-clip occlusions!
        """
        p = self.copy_paste_prob if eff_prob is None else float(eff_prob)
        if p <= 0.0:
            return cropped_rgbs_np, raw_masks, priority_oid
        t_len, h, w = raw_masks.shape
        if t_len < 1 or h < 16 or w < 16 or len(self.videos) < 2:
            return cropped_rgbs_np, raw_masks, priority_oid
        if rng.random() >= p:
            return cropped_rgbs_np, raw_masks, priority_oid

        max_pastes = max(1, int(self.copy_paste_max_pastes))
        host_area = float(h * w)
        min_area_px = max(48.0, 0.005 * host_area)
        max_area_px = max(min_area_px * 2.0, 0.28 * host_area)
        feather_px = self.copy_paste_feather_px
        base_vals = np.arange(256, dtype=np.float32)

        cur_rgbs = cropped_rgbs_np
        cur_masks = raw_masks
        cur_prio = priority_oid
        used_donor_vids: Optional[set[int]] = set() if max_pastes > 1 else None
        orig_m0_counts = np.bincount(raw_masks[0].ravel(), minlength=256)
        orig_host_f0_oids = [int(oid) for oid in range(1, 255) if orig_m0_counts[oid] > 0]

        for paste_idx in range(max_pastes):
            if paste_idx > 0:
                cur_m0_c = np.bincount(cur_masks[0].ravel(), minlength=256)
                cur_f0_n = sum(1 for oid in range(1, 255) if cur_m0_c[oid] > 0)
                if cur_f0_n >= self.max_objects:
                    break
                if rng.random() >= max(0.65, p):
                    break

            donor_res = self._read_donor_object_track_with_idx(
                exclude_vid_idx=vid_idx,
                t_len=t_len,
                rng=rng,
                exclude_vid_idxs=used_donor_vids if paste_idx > 0 else None,
            )
            if donor_res is None:
                break
            donor_crops, (dh, dw), donor_vid_idx = donor_res
            if used_donor_vids is not None:
                used_donor_vids.add(donor_vid_idx)
            if donor_crops[0] is None:
                continue

            rgb0_d, m0_d, b0_d = donor_crops[0]
            raw_area0 = int(np.count_nonzero(m0_d))
            if raw_area0 < 16:
                continue

            m0_host = cur_masks[0]
            m0_counts = np.bincount(m0_host.ravel(), minlength=256)
            host_f0_oids = [int(oid) for oid in range(1, 255) if m0_counts[oid] > 0]
            host_f0_areas = {oid: int(m0_counts[oid]) for oid in host_f0_oids}

            # Wave-23 Candidate 2b: Optional peer-scale matching & crossing trajectory synthesis
            # Short-circuits with ZERO RNG draws when copy_paste_peer_scale_prob == 0.0!
            peer_scale_active = (
                self.copy_paste_peer_scale_prob > 0.0
                and bool(host_f0_oids)
                and rng.random() < self.copy_paste_peer_scale_prob
            )
            peer_oid: Optional[int] = None
            bh0_raw = max(b0_d[2] - b0_d[0], 1)
            bw0_raw = max(b0_d[3] - b0_d[1], 1)
            if peer_scale_active:
                peer_pool = [o for o in orig_host_f0_oids if o in host_f0_areas] or host_f0_oids
                peer_oid = cur_prio if (cur_prio in peer_pool) else int(rng.choice(peer_pool))
                peer_area0 = float(host_f0_areas[peer_oid])
                target_area = min(max(peer_area0 * rng.uniform(0.75, 1.30), min_area_px), max_area_px)
                s_d = math.sqrt(target_area / float(max(raw_area0, 1)))
                s_d = min(s_d, 0.85 * float(h) / float(bh0_raw), 0.85 * float(w) / float(bw0_raw))
            else:
                # Exact Wave-22 Pillar 2 scaling
                base_s = min(float(h) / float(max(dh, 1)), float(w) / float(max(dw, 1)))
                s_d = base_s * rng.uniform(self.copy_paste_scale_range[0], self.copy_paste_scale_range[1])
                est_area0 = float(raw_area0) * s_d * s_d
                if est_area0 < min_area_px:
                    s_d *= math.sqrt(min_area_px / max(est_area0, 1.0))
                elif est_area0 > max_area_px:
                    s_d *= math.sqrt(max_area_px / max(est_area0, 1.0))
                s_d = min(s_d, 0.85 * float(h) / float(bh0_raw), 0.85 * float(w) / float(bw0_raw))
            if s_d <= 0.05:
                continue

            do_dflip = rng.random() < 0.5

            def _scale_crop(
                crop_tuple: Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]],
            ) -> Tuple[np.ndarray, np.ndarray, int, int]:
                c_rgb, c_m, (cy0_d, cx0_d, cy1_d, cx1_d) = crop_tuple
                if do_dflip:
                    c_rgb = c_rgb[:, ::-1, :]
                    c_m = c_m[:, ::-1]
                nh_c = max(1, int(round((cy1_d - cy0_d) * s_d)))
                nw_c = max(1, int(round((cx1_d - cx0_d) * s_d)))
                if c_rgb.shape[0] != nh_c or c_rgb.shape[1] != nw_c:
                    s_rgb = np.asarray(
                        Image.fromarray(c_rgb, mode="RGB").resize((nw_c, nh_c), Image.BILINEAR),
                        dtype=np.uint8,
                    )
                    s_m = (
                        np.asarray(
                            Image.fromarray(c_m.astype(np.uint8) * 255, mode="L").resize((nw_c, nh_c), Image.NEAREST),
                            dtype=np.uint8,
                        )
                        > 0
                    )
                else:
                    s_rgb = c_rgb.copy()
                    s_m = c_m.copy()
                ref_y = cy0_d
                ref_x = (dw - cx1_d) if do_dflip else cx0_d
                return s_rgb, s_m, ref_y, ref_x

            scaled_0 = _scale_crop(donor_crops[0])
            s_rgb0, s_m0, ref_y0_d, ref_x0_d = scaled_0
            bh0, bw0 = int(s_m0.shape[0]), int(s_m0.shape[1])
            if int(np.count_nonzero(s_m0)) < 24:
                continue

            as_tracked = (len(host_f0_oids) < self.max_objects) and (rng.random() >= self.copy_paste_distractor_prob)
            new_oid: Optional[int] = None
            if as_tracked:
                all_counts = np.bincount(cur_masks.ravel(), minlength=256)
                new_oid = next((oid for oid in range(1, 255) if all_counts[oid] == 0), None)
                if new_oid is None:
                    as_tracked = False

            want_occlude = rng.random() < self.copy_paste_occlude_prob
            min_donor_px0 = 48 if as_tracked else 24

            max_off_y = max(h - bh0, 0)
            max_off_x = max(w - bw0, 0)
            candidates: List[Tuple[int, int]] = []
            peer_hcy0, peer_hcx0 = 0.5 * h, 0.5 * w
            if peer_scale_active and peer_oid is not None:
                hys, hxs = np.nonzero(m0_host == peer_oid)
                if hys.size > 0:
                    peer_hcy0, peer_hcx0 = float(hys.mean()), float(hxs.mean())
                    # Start donor separated at t=0 so frame-0 prompt is clean, then glide across peer mid-clip!
                    for _ in range(6):
                        ang = rng.uniform(0.0, 2.0 * math.pi)
                        dist_x = rng.uniform(0.18, 0.38) * w
                        dist_y = rng.uniform(0.16, 0.34) * h
                        oy = int(np.clip(round(peer_hcy0 + math.sin(ang) * dist_y - 0.5 * bh0), 0, max_off_y))
                        ox = int(np.clip(round(peer_hcx0 + math.cos(ang) * dist_x - 0.5 * bw0), 0, max_off_x))
                        candidates.append((oy, ox))
                for _ in range(6):
                    oy = rng.randint(0, max_off_y) if max_off_y > 0 else 0
                    ox = rng.randint(0, max_off_x) if max_off_x > 0 else 0
                    candidates.append((oy, ox))
            else:
                if host_f0_oids:
                    anchor_oid = cur_prio if (cur_prio in host_f0_oids) else rng.choice(host_f0_oids)
                    hys, hxs = np.nonzero(m0_host == anchor_oid)
                    if hys.size > 0:
                        hcy, hcx = float(hys.mean()), float(hxs.mean())
                        for _ in range(4):
                            jy = rng.uniform(-0.35, 0.35) * h
                            jx = rng.uniform(-0.35, 0.35) * w
                            oy = int(np.clip(round(hcy + jy - 0.5 * bh0), 0, max_off_y))
                            ox = int(np.clip(round(hcx + jx - 0.5 * bw0), 0, max_off_x))
                            candidates.append((oy, ox))
                for _ in range(8):
                    oy = rng.randint(0, max_off_y) if max_off_y > 0 else 0
                    ox = rng.randint(0, max_off_x) if max_off_x > 0 else 0
                    candidates.append((oy, ox))

            def _find_valid_placement(occlude_flag: bool) -> Optional[Tuple[int, int]]:
                best_cand: Optional[Tuple[int, int]] = None
                best_score = -1
                for oy, ox in candidates:
                    cy1 = min(h, oy + bh0)
                    cx1 = min(w, ox + bw0)
                    dm = s_m0[: cy1 - oy, : cx1 - ox]
                    hm = m0_host[oy:cy1, ox:cx1]
                    if occlude_flag:
                        paint0 = dm & (hm != 255)
                    else:
                        paint0 = dm & (hm == 0)
                    vis_px = int(np.count_nonzero(paint0))
                    if vis_px < min_donor_px0:
                        continue
                    if occlude_flag and host_f0_oids:
                        # Strict frame-0 survival guard for EVERY existing host / previously pasted object!
                        surv_ok = True
                        for oid in host_f0_oids:
                            orig_a = host_f0_areas[oid]
                            cov_a = int(np.count_nonzero((hm == oid) & paint0))
                            rem_a = orig_a - cov_a
                            if orig_a >= 64:
                                keep_frac = 0.50 if oid == cur_prio else 0.35
                                req_a = max(32, int(keep_frac * orig_a))
                            else:
                                req_a = max(1, int(0.75 * orig_a))
                            if rem_a < req_a:
                                surv_ok = False
                                break
                        if not surv_ok:
                            continue
                    if vis_px > best_score:
                        best_score = vis_px
                        best_cand = (oy, ox)
                return best_cand

            occlude_host = want_occlude
            chosen_pos = _find_valid_placement(occlude_host)
            if chosen_pos is None and occlude_host:
                occlude_host = False
                chosen_pos = _find_valid_placement(False)
            if chosen_pos is None:
                continue
            off_y, off_x = chosen_pos

            # Compute smooth linear crossing drift velocity (vx_cross, vy_cross) ONLY when peer_scale_active
            vy_cross = 0.0
            vx_cross = 0.0
            if peer_scale_active and peer_oid is not None and t_len >= 3:
                tc_lo = max(1, t_len // 4)
                tc_hi = max(tc_lo, (3 * t_len) // 4)
                t_cross = rng.randint(tc_lo, min(tc_hi, t_len - 1))
                # Locate peer target centroid near t_cross
                hcy_mid, hcx_mid = peer_hcy0, peer_hcx0
                search_order = sorted(range(1, t_len), key=lambda tt: abs(tt - t_cross))
                for tt in search_order:
                    py_t, px_t = np.nonzero(cur_masks[tt] == peer_oid)
                    if py_t.size >= 8:
                        hcy_mid, hcx_mid = float(py_t.mean()), float(px_t.mean())
                        break
                # Estimate donor's un-drifted center at t_cross
                dc_tc = donor_crops[t_cross] if t_cross < len(donor_crops) else None
                if dc_tc is not None:
                    bt_y0, bt_x0, bt_y1, bt_x1 = dc_tc[2]
                    ry_tc = bt_y0
                    rx_tc = (dw - bt_x1) if do_dflip else bt_x0
                    nat_cy_tc = float(off_y) + (ry_tc - ref_y0_d) * s_d + 0.5 * float(bt_y1 - bt_y0) * s_d
                    nat_cx_tc = float(off_x) + (rx_tc - ref_x0_d) * s_d + 0.5 * float(bt_x1 - bt_x0) * s_d
                else:
                    nat_cy_tc = float(off_y) + 0.5 * float(bh0)
                    nat_cx_tc = float(off_x) + 0.5 * float(bw0)
                jy_c = rng.uniform(-0.04, 0.04) * float(h)
                jx_c = rng.uniform(-0.04, 0.04) * float(w)
                max_vy = 0.08 * float(h)
                max_vx = 0.08 * float(w)
                vy_cross = float(np.clip((hcy_mid + jy_c - nat_cy_tc) / float(t_cross), -max_vy, max_vy))
                vx_cross = float(np.clip((hcx_mid + jx_c - nat_cx_tc) / float(t_cross), -max_vx, max_vx))

            # Gentle clip-level lighting adaptation computed once from frame 0 (clamped to +/-45 RGB, uint8 LUT)
            host_mu = cur_rgbs[0][::4, ::4].reshape(-1, 3).mean(axis=0).astype(np.float32)
            donor_mu = s_rgb0[s_m0].mean(axis=0).astype(np.float32)
            color_shift = np.clip(0.35 * (host_mu - donor_mu), -45.0, 45.0)
            lut_r = np.clip(np.rint(base_vals + color_shift[0]), 0.0, 255.0).astype(np.uint8)
            lut_g = np.clip(np.rint(base_vals + color_shift[1]), 0.0, 255.0).astype(np.uint8)
            lut_b = np.clip(np.rint(base_vals + color_shift[2]), 0.0, 255.0).astype(np.uint8)

            out_rgbs = list(cur_rgbs)
            out_masks = cur_masks.copy()

            for t in range(t_len):
                if t == 0:
                    s_rgbt, s_mt, ry_t, rx_t = scaled_0
                else:
                    dc = donor_crops[t]
                    if dc is None:
                        continue
                    s_rgbt, s_mt, ry_t, rx_t = _scale_crop(dc)

                bh_t, bw_t = int(s_mt.shape[0]), int(s_mt.shape[1])
                dst_y0 = off_y + int(round((ry_t - ref_y0_d) * s_d + vy_cross * t))
                dst_x0 = off_x + int(round((rx_t - ref_x0_d) * s_d + vx_cross * t))
                cy0 = max(0, dst_y0)
                cx0 = max(0, dst_x0)
                cy1 = min(h, dst_y0 + bh_t)
                cx1 = min(w, dst_x0 + bw_t)
                if cy1 <= cy0 or cx1 <= cx0:
                    continue

                sy0 = cy0 - dst_y0
                sx0 = cx0 - dst_x0
                sy1 = sy0 + (cy1 - cy0)
                sx1 = sx0 + (cx1 - cx0)

                dm_sub = s_mt[sy0:sy1, sx0:sx1]
                hm_sub = out_masks[t, cy0:cy1, cx0:cx1]
                if occlude_host:
                    paint = dm_sub & (hm_sub != 255)
                else:
                    paint = dm_sub & (hm_sub == 0)
                if not paint.any():
                    continue

                src_sub = s_rgbt[sy0:sy1, sx0:sx1]
                rgb_t = out_rgbs[t].copy()
                h_rgb_sub = rgb_t[cy0:cy1, cx0:cx1]
                if feather_px <= 0:
                    sp = src_sub[paint]
                    h_rgb_sub[paint] = np.stack((lut_r[sp[:, 0]], lut_g[sp[:, 1]], lut_b[sp[:, 2]]), axis=-1)
                else:
                    inner = self._erode_bool_4n(paint, steps=feather_px)
                    rim = paint & (~inner)
                    if inner.any():
                        sp_in = src_sub[inner]
                        h_rgb_sub[inner] = np.stack(
                            (lut_r[sp_in[:, 0]], lut_g[sp_in[:, 1]], lut_b[sp_in[:, 2]]), axis=-1
                        )
                    if rim.any():
                        sp_rm = src_sub[rim]
                        d_rm = np.stack((lut_r[sp_rm[:, 0]], lut_g[sp_rm[:, 1]], lut_b[sp_rm[:, 2]]), axis=-1).astype(
                            np.float32
                        )
                        blended = 0.65 * d_rm + 0.35 * h_rgb_sub[rim].astype(np.float32)
                        h_rgb_sub[rim] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
                out_rgbs[t] = rgb_t

                if as_tracked and new_oid is not None:
                    hm_sub[paint] = new_oid
                elif occlude_host:
                    hm_sub[paint] = 0

            cur_rgbs = out_rgbs
            cur_masks = out_masks
            if cur_prio is None and as_tracked and new_oid is not None:
                cur_prio = new_oid

        return cur_rgbs, cur_masks, cur_prio

    @staticmethod
    def _build_directional_blur_kernel(length: int, angle_rad: float) -> torch.Tensor:
        """Build a normalized ``[3, 1, k, k]`` depthwise directional motion blur kernel."""
        k = int(length) | 1
        k = max(3, min(k, 9))
        kern = np.zeros((k, k), dtype=np.float32)
        c = 0.5 * (k - 1)
        dx = math.cos(angle_rad)
        dy = math.sin(angle_rad)
        n_samp = k * 2 + 1
        for i in range(n_samp):
            s = (float(i) / float(n_samp - 1) - 0.5) * float(k - 1)
            x = c + s * dx
            y = c + s * dy
            x0 = int(math.floor(x))
            y0 = int(math.floor(y))
            fx = x - x0
            fy = y - y0
            for oy, wy in ((0, 1.0 - fy), (1, fy)):
                yy = y0 + oy
                if 0 <= yy < k:
                    for ox, wx in ((0, 1.0 - fx), (1, fx)):
                        xx = x0 + ox
                        if 0 <= xx < k:
                            kern[yy, xx] += wy * wx
        ksum = float(kern.sum())
        if ksum > 1e-8:
            kern /= ksum
        else:
            kern[k // 2, k // 2] = 1.0
        return torch.from_numpy(kern).view(1, 1, k, k).repeat(3, 1, 1, 1).contiguous()

    def _apply_video_photometric_and_degradation(
        self,
        *,
        cropped_rgbs_np: List[np.ndarray],
        cam_pan_angle: Optional[float],
        rng: random.Random,
        dataset_name: Optional[str] = None,
    ) -> torch.Tensor:
        """Wave-22 Pillar 3: Clip grayscale, smooth temporal lighting drift, and ``t>=1`` video degradation.

        Operates vectorized in float32 ``[T, 3, H, W]`` before ImageNet normalization (zero masks
        modified, ``t=0`` prompt frame NEVER blurred/compressed, strictly finite & deterministic).
        """
        base_gray = self.grayscale_prob if self.grayscale_prob > 0.0 else 0.15 * self.video_photo_aug_prob
        base_drift = (
            self.temporal_color_drift_prob if self.temporal_color_drift_prob > 0.0 else 0.70 * self.video_photo_aug_prob
        )
        base_degrade = self.video_degrade_prob if self.video_degrade_prob > 0.0 else 0.50 * self.video_photo_aug_prob
        eff_gray = self._eff_aug_prob("grayscale_prob", base_gray, dataset_name, fallback_knob="video_photo_aug_prob")
        eff_drift = self._eff_aug_prob(
            "temporal_color_drift_prob", base_drift, dataset_name, fallback_knob="video_photo_aug_prob"
        )
        eff_degrade = self._eff_aug_prob(
            "video_degrade_prob", base_degrade, dataset_name, fallback_knob="video_photo_aug_prob"
        )

        do_gray = eff_gray > 0.0 and rng.random() < eff_gray
        do_drift = eff_drift > 0.0 and rng.random() < eff_drift
        t_len = len(cropped_rgbs_np)
        do_degrade = eff_degrade > 0.0 and t_len >= 2 and rng.random() < eff_degrade

        deg_mode: Optional[str] = None
        deg_ts: List[int] = []
        if do_degrade:
            # Select non-prompt frames strictly from t >= 1 (NEVER touch frame 0!)
            non_prompt = list(range(1, t_len))
            max_burst = min(4, len(non_prompt))
            if rng.random() < 0.65:
                burst_len = rng.randint(1, max_burst)
                b_start = rng.randint(1, t_len - burst_len)
                deg_ts = list(range(b_start, b_start + burst_len))
            else:
                k_pick = rng.randint(1, max(1, (t_len + 1) // 2))
                k_pick = min(k_pick, len(non_prompt))
                deg_ts = sorted(rng.sample(non_prompt, k_pick))
            r_mode = rng.random()
            if r_mode < 0.45:
                deg_mode = "motion_blur"
            elif r_mode < 0.75:
                deg_mode = "defocus"
            else:
                deg_mode = "jpeg_noise"

        # Mode C (JPEG) operates cleanly on selected uint8 t>=1 frames BEFORE float conversion
        work_rgbs = cropped_rgbs_np
        if deg_mode == "jpeg_noise" and deg_ts:
            work_rgbs = list(cropped_rgbs_np)
            jpeg_q = rng.randint(42, 72)
            for ti in deg_ts:
                buf = io.BytesIO()
                Image.fromarray(work_rgbs[ti], mode="RGB").save(buf, format="JPEG", quality=jpeg_q)
                buf.seek(0)
                with Image.open(buf) as j_im:
                    work_rgbs[ti] = np.asarray(j_im.convert("RGB"), dtype=np.uint8)

        x = torch.from_numpy(np.stack(work_rgbs, axis=0)).permute(0, 3, 1, 2).to(dtype=torch.float32)
        x.div_(255.0)

        # 1. Clip-consistent SAM-2-style random grayscale
        if do_gray:
            lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            x = lum.expand_as(x).clone()

        # 2. Smooth temporal exposure / contrast / AWB / gamma drift across t=0..T-1
        if do_drift and t_len >= 2:
            lin_u = torch.linspace(0.0, 1.0, steps=t_len, dtype=torch.float32)
            if rng.random() < 0.5:
                u = lin_u
            else:
                u = torch.sin(lin_u * math.pi)
            g_end = rng.uniform(0.80, 1.22)
            c_end = rng.uniform(0.84, 1.18)
            gamma_end = rng.uniform(0.86, 1.16)
            wb = 0.0 if do_gray else rng.uniform(-0.10, 0.10)

            gains = (1.0 + (g_end - 1.0) * u).view(t_len, 1, 1, 1)
            contr = (1.0 + (c_end - 1.0) * u).view(t_len, 1, 1, 1)
            x.sub_(0.5).mul_(contr).add_(0.5)
            if abs(wb) > 1e-4:
                awb = torch.stack([1.0 + wb * u, torch.ones_like(u), 1.0 - wb * u], dim=1).view(t_len, 3, 1, 1)
                x.mul_(gains * awb)
            else:
                x.mul_(gains)
            if abs(gamma_end - 1.0) > 0.02:
                gam = (1.0 + (gamma_end - 1.0) * u).view(t_len, 1, 1, 1)
                x.clamp_(1e-5, 1.0).pow_(gam)
            x.clamp_(0.0, 1.0)

        # 3. Mild t>=1 directional motion blur / defocus / light sensor noise
        if deg_mode is not None and deg_ts:
            idx_t = torch.tensor(deg_ts, dtype=torch.long)
            sub = x.index_select(0, idx_t)
            if deg_mode == "motion_blur":
                k_len = rng.choice((3, 5, 7))
                if cam_pan_angle is not None and rng.random() < 0.5:
                    ang = cam_pan_angle + rng.uniform(-0.20, 0.20)
                else:
                    ang = rng.uniform(0.0, math.pi)
                kern = self._build_directional_blur_kernel(k_len, ang)
                pad = k_len // 2
                sub_b = F.conv2d(F.pad(sub, (pad, pad, pad, pad), mode="replicate"), kern, groups=3)
                x[idx_t] = sub_b.clamp_(0.0, 1.0)
            elif deg_mode == "defocus":
                sigma = rng.uniform(0.55, 1.25)
                rad = 2
                coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
                g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
                g1d = g1d / g1d.sum()
                kh = g1d.view(1, 1, 1, -1).repeat(3, 1, 1, 1).contiguous()
                kv = g1d.view(1, 1, -1, 1).repeat(3, 1, 1, 1).contiguous()
                sub_b = F.conv2d(F.pad(sub, (rad, rad, 0, 0), mode="replicate"), kh, groups=3)
                sub_b = F.conv2d(F.pad(sub_b, (0, 0, rad, rad), mode="replicate"), kv, groups=3)
                x[idx_t] = sub_b.clamp_(0.0, 1.0)
            else:
                noise_std = rng.uniform(0.005, 0.020)
                local_np_rng = np.random.default_rng(rng.randrange(2**32))
                noise = torch.from_numpy(
                    local_np_rng.normal(0.0, noise_std, size=tuple(sub.shape)).astype(np.float32)
                )
                x[idx_t] = (sub + noise).clamp_(0.0, 1.0)

        x.sub_(_MEAN_4D)
        x.div_(_STD_4D)
        return x

    @staticmethod
    def _apply_prompt_mask_jitter(
        mask_2d: np.ndarray,
        *,
        prob: float,
        max_radius: int,
        rng: random.Random,
        allowed_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Wave-22 Pillar 4b: Mild 1-3px boundary perturbation strictly on input prompt masks.

        NEVER mutates input ``mask_2d`` or any ``t >= 1`` supervision target masks. Uses fast
        tight-bbox ``F.max_pool2d`` with 100% ``rng``-driven randomness (zero global Torch/NumPy
        RNG side effects) and strict tiny-object survival guards.

        When ``allowed_mask`` is supplied (e.g. ``((raw_mask == 0) & ~claimed) | obj_bin``),
        output is strictly confined to ``allowed_mask`` (including the 1px dilation fallback),
        enforcing exact multi-object mutual exclusion and zero ``255``-void boundary bleed.
        """
        if prob <= 0.0:
            return mask_2d
        h, w = int(mask_2d.shape[0]), int(mask_2d.shape[1])
        ys, xs = np.nonzero(mask_2d)
        orig_area = int(ys.size)
        if orig_area < 16 or h < 4 or w < 4:
            return mask_2d
        if rng.random() >= prob:
            return mask_2d

        cap_r = max(1, min(int(max_radius), 4))
        if orig_area < 128:
            eff_max_r = 1
        elif orig_area < 1024:
            eff_max_r = min(2, cap_r)
        else:
            eff_max_r = cap_r
        r = rng.randint(1, eff_max_r)
        pad = r + 1
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)

        sub = torch.from_numpy(mask_2d[y0:y1, x0:x1].astype(np.float32)).unsqueeze(0).unsqueeze(0)
        k_sz = 2 * r + 1
        mode_u = rng.random()
        if orig_area < 64:
            mode = "dilate" if mode_u < 0.55 else "elastic"
        elif mode_u < 0.30:
            mode = "dilate"
        elif mode_u < 0.60:
            mode = "erode"
        else:
            mode = "elastic"

        if mode == "dilate":
            sub_out = F.max_pool2d(sub, kernel_size=k_sz, stride=1, padding=r) > 0.5
        elif mode == "erode":
            sub_out = (-F.max_pool2d(-sub, kernel_size=k_sz, stride=1, padding=r)) > 0.5
        else:
            dil = F.max_pool2d(sub, kernel_size=k_sz, stride=1, padding=r) > 0.5
            ero = (-F.max_pool2d(-sub, kernel_size=k_sz, stride=1, padding=r)) > 0.5
            band = dil ^ ero
            gh = rng.randint(4, 8)
            gw = rng.randint(4, 8)
            coarse = torch.tensor(
                [[rng.random() for _ in range(gw)] for _ in range(gh)],
                dtype=torch.float32,
            ).view(1, 1, gh, gw)
            field = F.interpolate(coarse, size=sub.shape[-2:], mode="bilinear", align_corners=False)
            thresh = rng.uniform(0.38, 0.62)
            sub_out = torch.where(band, field > thresh, sub > 0.5)

        sub_np = sub_out[0, 0].numpy()
        allow_sub = allowed_mask[y0:y1, x0:x1] if allowed_mask is not None else None
        if allow_sub is not None:
            sub_np = sub_np & allow_sub
        out_area = int(np.count_nonzero(sub_np))
        min_keep = max(8, orig_area // 2)
        if out_area < min_keep:
            # Safe fallback to 1px dilation (still strictly confined to `allowed_mask`)
            sub_fb = (F.max_pool2d(sub, kernel_size=3, stride=1, padding=1) > 0.5)[0, 0].numpy()
            if allow_sub is not None:
                sub_fb = sub_fb & allow_sub
            if int(np.count_nonzero(sub_fb)) < min_keep:
                return mask_2d
            sub_np = sub_fb

        out = np.zeros_like(mask_2d, dtype=bool)
        out[y0:y1, x0:x1] = sub_np
        return out

    @staticmethod
    def _apply_prompt_part_drop(
        mask_2d: np.ndarray,
        *,
        prob: float,
        min_area_px: int,
        min_out_pixels: int,
        cut_frac_range: Tuple[float, float],
        rng: random.Random,
    ) -> np.ndarray:
        """Tiny-guarded outer-slice part-drop applied strictly to the prompt mask (never GT targets).

        Guarantees 0% mutation when `prob <= 0.0` or `area < min_area_px` (default 512 px), always
        retains `>= min_out_pixels` (default 64 px), and outputs a strict subset of `mask_2d`.
        """
        if prob <= 0.0:
            return mask_2d
        ys, xs = np.nonzero(mask_2d)
        src_area = int(ys.size)
        if src_area < min_area_px:
            return mask_2d
        if rng.random() >= prob:
            return mask_2d
        ang = rng.uniform(0.0, 2.0 * math.pi)
        proj = xs.astype(np.float32) * math.cos(ang) + ys.astype(np.float32) * math.sin(ang)
        p_min = float(proj.min())
        p_max = float(proj.max())
        if p_max <= p_min + 1e-6:
            return mask_2d
        cut_frac = rng.uniform(float(cut_frac_range[0]), float(cut_frac_range[1]))
        p_cut = p_min + cut_frac * (p_max - p_min)
        keep = proj <= p_cut
        n_keep = int(keep.sum())
        if n_keep < min_out_pixels or n_keep >= src_area:
            return mask_2d
        out = np.zeros_like(mask_2d, dtype=bool)
        out[ys[keep], xs[keep]] = True
        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = random
        vid_idx = self.index_pool[idx % len(self.index_pool)]
        video = self.videos[vid_idx]
        vroot: Path = video["_resolved_root"]

        frame_indices = self._sample_frame_indices(video, rng)
        ds_name = str(video.get("dataset", "unknown"))
        tar_occ_unc: Optional[np.ndarray] = None
        tar_slot_ign: Optional[np.ndarray] = None
        extra_bool_masks: Dict[str, np.ndarray] = {}
        file_lineage_map: Dict[str, Set[str]] = {}
        if video.get("storage") == "ustar_tar":
            tar_occ_buf: List[np.ndarray] = []
            tar_slot_ign_buf: List[np.ndarray] = []
            tar_dist_buf: Optional[List[np.ndarray]] = [] if self.return_distractor_masks else None
            eff_lk_pre = self._eff_aug_prob("lookalike_paste_prob", self.lookalike_paste_prob, ds_name)
            tar_excl_buf: Optional[List[np.ndarray]] = (
                [] if (eff_lk_pre > 0.0 and self.exclude_nested_part_whole) else None
            )
            rgb_list, mask_list, _, _ = load_tar_clip_rgb_and_masks(
                self._pread_pool,
                video,
                vroot,
                frame_indices,
                max_objects=self.max_objects,
                rng=rng,
                allow_void_ignore=True,
                val_mode=False,
                out_occ_uncertain=tar_occ_buf,
                out_slot_mask_ignore=tar_slot_ign_buf,
                exclude_nested_part_whole=self.exclude_nested_part_whole,
                out_distractor_masks=tar_dist_buf,
                out_excluded_lineage_masks=tar_excl_buf,
            )
            if tar_occ_buf:
                tar_occ_unc = tar_occ_buf[0]
            if tar_slot_ign_buf:
                tar_slot_ign = tar_slot_ign_buf[0]
            if tar_dist_buf:
                extra_bool_masks["distractor"] = tar_dist_buf[0]
            if tar_excl_buf and tar_excl_buf[0].any():
                extra_bool_masks["excluded_lineage"] = tar_excl_buf[0]
        else:
            rgb_list = []
            mask_list = []
            for f_idx in frame_indices:
                f_meta = video["frames"][f_idx]
                rgb_list.append(_read_rgb(resolve_frame_file(vroot, f_meta["image_rel"])))
                mask_list.append(_read_mask_uint8(resolve_frame_file(vroot, f_meta["mask_rel"])))
            file_lineage_map = _extract_file_video_lineage_map(video) if self.exclude_nested_part_whole else {}

        synthetic_oids: set[int] = set()
        warped_extra_masks: Optional[Dict[str, np.ndarray]] = {} if self.return_distractor_masks else None
        frames_tensor, raw_masks, priority_oid = self._apply_paired_augmentations(
            rgb_list,
            mask_list,
            rng,
            vid_idx=vid_idx,
            dataset_name=ds_name,
            out_synthetic_oids=synthetic_oids,
            extra_bool_masks=extra_bool_masks if extra_bool_masks else None,
            out_extra_bool_masks=warped_extra_masks,
            file_lineage_map=file_lineage_map if (file_lineage_map and self.exclude_nested_part_whole) else None,
        )

        # Select up to max_objects present in the cropped clip (strictly excluding void label 255!)
        present_f0 = sorted(int(x) for x in np.unique(raw_masks[0]) if 0 < int(x) < 255)
        present_all = sorted(int(x) for x in np.unique(raw_masks) if 0 < int(x) < 255)
        later_only = [oid for oid in present_all if oid not in present_f0]

        rng.shuffle(present_f0)
        rng.shuffle(later_only)
        if priority_oid is not None and priority_oid in present_f0:
            present_f0 = [priority_oid] + [oid for oid in present_f0 if oid != priority_oid]
        if file_lineage_map and self.exclude_nested_part_whole:
            chosen = []
            chosen_tids: Set[str] = set()
            forbidden_tids: Set[str] = set()
            present_f0_set = set(present_f0)
            for oid in present_f0 + later_only:
                if len(chosen) >= self.max_objects:
                    break
                # Skip unusable last-frame-only tracks (`first_t >= T-1`) BEFORE committing
                # `forbidden_tids` so they never starve valid multi-frame relatives!
                if self.clip_len > 1 and oid not in present_f0_set and not bool((raw_masks[:-1] == oid).any()):
                    continue
                tid = str(oid)
                if oid not in synthetic_oids:
                    rel = file_lineage_map.get(tid)
                    if tid in chosen_tids or tid in forbidden_tids or (rel and not rel.isdisjoint(chosen_tids)):
                        continue
                    chosen_tids.add(tid)
                    if rel:
                        forbidden_tids.update(rel)
                chosen.append(oid)
        else:
            chosen = present_f0[: self.max_objects]
            if len(chosen) < self.max_objects and later_only:
                chosen.extend(later_only[: self.max_objects - len(chosen)])

        t_len = self.clip_len
        h, w = self.crop_h, self.crop_w
        k_max = self.max_objects

        target_masks = torch.zeros((t_len, h, w), dtype=torch.long)
        prompt_masks = torch.zeros((t_len, k_max, h, w), dtype=torch.float32)
        has_prompt = torch.zeros((t_len, k_max), dtype=torch.bool)
        valid_objects = torch.zeros((k_max,), dtype=torch.bool)
        occ_uncertain = torch.zeros((t_len, k_max), dtype=torch.bool)
        slot_mask_ignore = torch.zeros((t_len, k_max), dtype=torch.bool)

        claimed_prompt: Optional[np.ndarray] = None
        placed_oids: Set[int] = set()
        slot_idx = 0
        for raw_oid in chosen:
            if slot_idx >= k_max:
                break
            obj_bin = raw_masks == raw_oid  # [T, H, W]
            per_frame_area = obj_bin.reshape(t_len, -1).sum(axis=1)
            vis_frames = np.nonzero(per_frame_area > 0)[0]
            if len(vis_frames) == 0:
                continue
            first_t = int(vis_frames[0])
            if t_len > 1 and first_t >= t_len - 1:
                continue
            valid_objects[slot_idx] = True
            has_prompt[first_t, slot_idx] = True
            prompt_bin = obj_bin[first_t]
            if self.prompt_part_drop_prob > 0.0:
                prompt_bin = self._apply_prompt_part_drop(
                    prompt_bin,
                    prob=self.prompt_part_drop_prob,
                    min_area_px=self.prompt_part_drop_min_area_px,
                    min_out_pixels=self.prompt_part_drop_min_out_pixels,
                    cut_frac_range=self.prompt_part_drop_cut_range,
                    rng=rng,
                )
            eff_pmj = self._eff_aug_prob("prompt_mask_jitter_prob", self.prompt_mask_jitter_prob, ds_name)
            if eff_pmj > 0.0:
                if claimed_prompt is None:
                    claimed_prompt = np.zeros((t_len, h, w), dtype=bool)
                allowed = ((raw_masks[first_t] == 0) & (~claimed_prompt[first_t])) | obj_bin[first_t]
                prompt_bin = self._apply_prompt_mask_jitter(
                    prompt_bin,
                    prob=eff_pmj,
                    max_radius=self.prompt_mask_jitter_max_radius,
                    rng=rng,
                    allowed_mask=allowed,
                )
                claimed_prompt[first_t] |= prompt_bin
            prompt_masks[first_t, slot_idx] = torch.from_numpy(prompt_bin.astype(np.float32))
            target_masks[torch.from_numpy(obj_bin)] = slot_idx + 1
            placed_oids.add(raw_oid)
            if (
                tar_occ_unc is not None
                and raw_oid not in synthetic_oids
                and 1 <= raw_oid <= tar_occ_unc.shape[1]
            ):
                occ_uncertain[:, slot_idx] = torch.from_numpy(
                    tar_occ_unc[:, raw_oid - 1] & (per_frame_area == 0)
                )
            if (
                tar_slot_ign is not None
                and raw_oid not in synthetic_oids
                and 1 <= raw_oid <= tar_slot_ign.shape[1]
            ):
                slot_mask_ignore[:, slot_idx] = torch.from_numpy(
                    tar_slot_ign[:, raw_oid - 1] & (per_frame_area == 0)
                )
            slot_idx += 1

        void_mask = raw_masks == 255
        if void_mask.any():
            target_masks[torch.from_numpy(void_mask)] = 255

        if not valid_objects.any():
            valid_objects[0] = True
            has_prompt[0, 0] = True

        sample: Dict[str, Any] = {
            "frames": frames_tensor,
            "masks": target_masks,
            "prompt_masks": prompt_masks,
            "has_prompt": has_prompt,
            "valid_objects": valid_objects,
            "occ_uncertain": occ_uncertain,
            "slot_mask_ignore": slot_mask_ignore,
            "uid": str(video.get("uid", f"vid_{vid_idx}")),
            "dataset": str(video.get("dataset", "unknown")),
        }
        if self.return_distractor_masks:
            dist_np = (
                warped_extra_masks["distractor"].copy()
                if (warped_extra_masks is not None and "distractor" in warped_extra_masks)
                else np.zeros((t_len, h, w), dtype=np.bool_)
            )
            placed_forbidden_tids: Set[str] = set()
            if file_lineage_map and self.exclude_nested_part_whole:
                for p_oid in placed_oids:
                    if p_oid not in synthetic_oids:
                        placed_forbidden_tids.update(file_lineage_map.get(str(p_oid), ()))
            for u_oid in present_all:
                if u_oid in placed_oids:
                    continue
                if u_oid not in synthetic_oids and str(u_oid) in placed_forbidden_tids:
                    continue
                dist_np |= raw_masks == u_oid
            dist_np &= target_masks.numpy() == 0
            sample["distractor_masks"] = torch.from_numpy(dist_np)
        return sample


class VOSValVideoDataset(Dataset):
    """Full-video deterministic validation dataset (DAVIS-17 / MOSE / YTVOS-19 / AutoLabel / AutoLabel-v2).

    Supports both standard file-based manifests and zero-extraction `storage == "ustar_tar"` manifests.
    Loads every frame at exact native resolution for GT masks (zero GT resampling!).
    """

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path = DEFAULT_EDGE_DATA_ROOT,
        infer_hw: Optional[Tuple[int, int]] = None,
        max_short_side: Optional[int] = 480,
        max_long_side: Optional[int] = 960,
        max_videos: Optional[int] = None,
        *,
        autolabel_data_root: Optional[str | Path] = None,
        dataset_roots: Optional[Mapping[str, str | Path]] = None,
        verify_roots: bool = True,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.autolabel_data_root = Path(autolabel_data_root) if autolabel_data_root else DEFAULT_AUTOLABEL_DATA_ROOT
        self.infer_hw = infer_hw
        self.max_short_side = max_short_side
        self.max_long_side = max_long_side
        self._pread_pool = PreadFilePool(max_open_fds=64)

        videos, manifest_meta = load_manifest_with_meta(self.manifest_path)
        self.manifest_meta = manifest_meta
        if max_videos is not None and max_videos > 0:
            videos = videos[: int(max_videos)]

        self.videos: List[Dict[str, Any]] = []
        for v in videos:
            v_copy = dict(v)
            v_copy["_resolved_root"] = resolve_video_data_root(
                v_copy,
                primary_root=self.data_root,
                manifest_meta=manifest_meta,
                extra_dataset_roots=dataset_roots,
                autolabel_root=self.autolabel_data_root,
                edge_root=DEFAULT_EDGE_DATA_ROOT,
                verify_exists=verify_roots,
            )
            self.videos.append(v_copy)

    def _resolve_infer_hw(self, orig_h: int, orig_w: int) -> Tuple[int, int]:
        if self.infer_hw is not None:
            return int(self.infer_hw[0]), int(self.infer_hw[1])
        scale = 1.0
        if self.max_short_side is not None and min(orig_h, orig_w) > self.max_short_side:
            scale = min(scale, float(self.max_short_side) / float(min(orig_h, orig_w)))
        if self.max_long_side is not None and max(orig_h, orig_w) > self.max_long_side:
            scale = min(scale, float(self.max_long_side) / float(max(orig_h, orig_w)))
        if scale >= 0.9999:
            return orig_h, orig_w
        in_h = max(32, int(round(orig_h * scale)))
        in_w = max(32, int(round(orig_w * scale)))
        return in_h, in_w

    def __len__(self) -> int:
        return len(self.videos)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        video = self.videos[idx]
        vroot: Path = video["_resolved_root"]

        if video.get("storage") == "ustar_tar":
            t_len = int(video["num_frames"])
            max_eval_k = int(video.get("max_eval_objects", 16))
            rgb_list, gt_masks_native, object_ids, first_frame_map = load_tar_clip_rgb_and_masks(
                self._pread_pool,
                video,
                vroot,
                list(range(t_len)),
                max_objects=max_eval_k,
                rng=None,
                allow_void_ignore=False,
                val_mode=True,
            )
            orig_h, orig_w = int(gt_masks_native[0].shape[0]), int(gt_masks_native[0].shape[1])
            in_h, in_w = self._resolve_infer_hw(orig_h, orig_w)
            k = len(object_ids)
            frames_in_np: List[np.ndarray] = []
            prompt_masks_in = torch.zeros((t_len, max(k, 1), in_h, in_w), dtype=torch.float32)
            has_prompt = torch.zeros((t_len, max(k, 1)), dtype=torch.bool)
            for t_idx in range(t_len):
                rgb = rgb_list[t_idx]
                gt_m = gt_masks_native[t_idx]
                rgb_in = rgb.resize((in_w, in_h), Image.BILINEAR) if rgb.size != (in_w, in_h) else rgb
                frames_in_np.append(np.asarray(rgb_in, dtype=np.uint8))
                for slot_idx, oid in enumerate(object_ids):
                    if t_idx == first_frame_map.get(oid, 0):
                        has_prompt[t_idx, slot_idx] = True
                        bin_m = (gt_m == oid).astype(np.uint8)
                        if (orig_h, orig_w) != (in_h, in_w):
                            bin_m_in = np.array(
                                Image.fromarray(bin_m, mode="L").resize((in_w, in_h), Image.NEAREST),
                                dtype=np.float32,
                                copy=True,
                            )
                            if bin_m.any() and not bin_m_in.any():
                                ys, xs = np.nonzero(bin_m)
                                cy = int(np.clip(round(float(ys.mean()) * in_h / max(orig_h, 1)), 0, in_h - 1))
                                cx = int(np.clip(round(float(xs.mean()) * in_w / max(orig_w, 1)), 0, in_w - 1))
                                bin_m_in[cy, cx] = 1.0
                        else:
                            bin_m_in = bin_m.astype(np.float32, copy=True)
                        prompt_masks_in[t_idx, slot_idx] = torch.from_numpy(bin_m_in)
            return {
                "uid": str(video["uid"]),
                "dataset": str(video.get("dataset", "autolabel_v2")),
                "frames": _normalize_rgb_clip(np.stack(frames_in_np, axis=0)),
                "prompt_masks": prompt_masks_in,
                "has_prompt": has_prompt,
                "gt_masks_native": np.stack(gt_masks_native, axis=0),
                "object_ids": object_ids,
                "object_first_frame_idx": first_frame_map,
                "orig_hw": (orig_h, orig_w),
            }

        frames_meta = video["frames"]
        t_len = len(frames_meta)

        orig_h = int(video["height"])
        orig_w = int(video["width"])
        in_h, in_w = self._resolve_infer_hw(orig_h, orig_w)

        object_ids = [int(oid) for oid in video["object_ids"] if 0 < int(oid) < 255]
        k = len(object_ids)
        first_frame_map = {
            int(k_str): int(v_idx)
            for k_str, v_idx in video.get("object_first_frame_idx", {}).items()
            if 0 < int(k_str) < 255
        }

        frames_in_np = []
        gt_masks_native = []
        prompt_masks_in = torch.zeros((t_len, max(k, 1), in_h, in_w), dtype=torch.float32)
        has_prompt = torch.zeros((t_len, max(k, 1)), dtype=torch.bool)

        for t_idx, f_meta in enumerate(frames_meta):
            rgb = _read_rgb(resolve_frame_file(vroot, f_meta["image_rel"]))
            gt_m = _read_mask_uint8(resolve_frame_file(vroot, f_meta["mask_rel"]))
            if gt_m.shape != (orig_h, orig_w):
                raise ValueError(
                    f"GT mask shape mismatch in {video['uid']} frame {t_idx}: "
                    f"expected {(orig_h, orig_w)}, got {gt_m.shape}"
                )
            gt_masks_native.append(gt_m)

            if rgb.size != (in_w, in_h):
                rgb_in = rgb.resize((in_w, in_h), Image.BILINEAR)
            else:
                rgb_in = rgb
            frames_in_np.append(np.asarray(rgb_in, dtype=np.uint8))

            for slot_idx, oid in enumerate(object_ids):
                first_t = first_frame_map.get(oid, 0)
                if t_idx == first_t:
                    has_prompt[t_idx, slot_idx] = True
                    bin_m = (gt_m == oid).astype(np.uint8)
                    if (orig_h, orig_w) != (in_h, in_w):
                        bin_m_in = np.array(
                            Image.fromarray(bin_m, mode="L").resize((in_w, in_h), Image.NEAREST),
                            dtype=np.float32,
                            copy=True,
                        )
                        if bin_m.any() and not bin_m_in.any():
                            ys, xs = np.nonzero(bin_m)
                            cy = int(np.clip(round(float(ys.mean()) * in_h / max(orig_h, 1)), 0, in_h - 1))
                            cx = int(np.clip(round(float(xs.mean()) * in_w / max(orig_w, 1)), 0, in_w - 1))
                            bin_m_in[cy, cx] = 1.0
                    else:
                        bin_m_in = bin_m.astype(np.float32, copy=True)
                    prompt_masks_in[t_idx, slot_idx] = torch.from_numpy(bin_m_in)

        return {
            "uid": str(video["uid"]),
            "dataset": str(video.get("dataset", "davis17")),
            "frames": _normalize_rgb_clip(np.stack(frames_in_np, axis=0)),  # [T, 3, in_h, in_w]
            "prompt_masks": prompt_masks_in,                               # [T, K, in_h, in_w]
            "has_prompt": has_prompt,                                      # [T, K]
            "gt_masks_native": np.stack(gt_masks_native, axis=0),          # [T, orig_h, orig_w] uint8
            "object_ids": object_ids,                                      # List[int] length K
            "object_first_frame_idx": first_frame_map,                     # Dict[int, int]
            "orig_hw": (orig_h, orig_w),
        }


def build_train_dataloader(
    manifest_path: str | Path,
    *,
    data_root: str | Path = DEFAULT_AUTOLABEL_DATA_ROOT,
    clip_len: int = 8,
    crop_hw: Tuple[int, int] = (384, 640),
    max_objects: int = 3,
    max_stride: int = 5,
    reverse_prob: float = 0.25,
    dataset_weights: Optional[Mapping[str, int]] = None,
    source_weights: Optional[Union[str, Mapping[str, Any]]] = None,
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
    drop_last: bool = True,
    seed: int = 42,
) -> DataLoader:
    """Convenience helper to construct a multi-worker VOS training DataLoader."""
    ds = VOSTrainClipDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        clip_len=clip_len,
        crop_hw=crop_hw,
        max_objects=max_objects,
        max_stride=max_stride,
        reverse_prob=reverse_prob,
        dataset_weights=dataset_weights,
        seed=seed,
    )
    parsed_sw = parse_source_weights(source_weights)
    if parsed_sw:
        w, _, _ = ds.compute_sample_weights(parsed_sw)
        samp = DistributedWeightedSampler(
            w,
            num_samples=len(ds),
            num_replicas=1,
            rank=0,
            seed=int(seed),
            drop_last=bool(drop_last),
        )
        return DataLoader(
            ds,
            batch_size=int(batch_size),
            shuffle=False,
            sampler=samp,
            num_workers=int(num_workers),
            pin_memory=bool(pin_memory),
            drop_last=bool(drop_last),
            persistent_workers=(int(num_workers) > 0),
            worker_init_fn=vos_worker_init_fn,
        )
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=bool(drop_last),
        persistent_workers=(int(num_workers) > 0),
        worker_init_fn=vos_worker_init_fn,
        generator=gen,
    )
