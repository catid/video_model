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

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
import torchvision.transforms.functional as TF

from src.data.tar_vos_reader import PreadFilePool, load_tar_clip_rgb_and_masks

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
        temporal_stride_mix: bool = False,
        temporal_stride_choices: Tuple[int, ...] = (1, 2, 3, 4),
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
        self.lookalike_paste_prob = float(lookalike_paste_prob)
        if (not math.isfinite(self.lookalike_paste_prob)) or not (0.0 <= self.lookalike_paste_prob <= 1.0):
            raise ValueError(
                f"lookalike_paste_prob must be finite and in [0, 1], got {lookalike_paste_prob}"
            )
        self.temporal_stride_mix = bool(temporal_stride_mix)
        parsed_strides = tuple(sorted({int(s) for s in temporal_stride_choices}))
        if not parsed_strides or parsed_strides[0] < 1:
            raise ValueError(
                f"temporal_stride_choices must contain positive ints, got {temporal_stride_choices}"
            )
        self.temporal_stride_choices: Tuple[int, ...] = parsed_strides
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

    def _sample_frame_indices(self, video: Dict[str, Any], rng: random.Random) -> List[int]:
        n = int(video["_num_frames"])
        t = self.clip_len
        non_empty: List[int] = video["_non_empty_indices"]

        if n <= 1:
            return [0] * t

        if self.temporal_stride_mix:
            # Multi-stride mixture strictly over `temporal_stride_choices` (default {1, 2, 3, 4}),
            # capped to video length `n`, preserving monotonic ordering & strict frame-0 visibility
            # (indices[0] is ALWAYS in `non_empty` and avoids tail-clamping duplicates when n >= t).
            if not non_empty:
                non_empty = list(range(n))
            reverse = rng.random() < self.reverse_prob
            span_steps = max(t - 1, 0)

            def _anchors_for(s: int, rev: bool) -> List[int]:
                req = s * span_steps
                if not rev:
                    return [i for i in non_empty if i + req <= n - 1]
                return [i for i in non_empty if i - req >= 0]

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

    def _apply_paired_augmentations(
        self,
        rgb_list: List[Image.Image],
        mask_list: List[np.ndarray],
        rng: random.Random,
        vid_idx: Optional[int] = None,
    ) -> Tuple[torch.Tensor, np.ndarray, Optional[int]]:
        """Clip-consistent geometric + photometric augmentations with strict NEAREST mask resizing.

        When `self.tiny_zoom_prob > 0` and a frame-0 small target (`area_frac in tiny_zoom_area_range`)
        is selected, zooms in (`1.35-1.80x`) centered on that target with jitter clamped so the
        target is strictly preserved inside the crop (zero border padding, zero target drop).
        When `self.tiny_zoom_prob == 0.0`, executes zero extra RNG calls (100% bit-exact legacy parity).
        """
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

        if do_zoom_out and (new_h < self.crop_h or new_w < self.crop_w):
            # Guard: if zoom-out eliminated all frame-0 foreground, re-resize at min_scale safely.
            fg0_chk = (resized_masks[0] > 0) & (resized_masks[0] < 255)
            if not fg0_chk.any() and ((mask_list[0] > 0) & (mask_list[0] < 255)).any():
                new_h = max(int(round(orig_h * min_scale)), self.crop_h)
                new_w = max(int(round(orig_w * min_scale)), self.crop_w)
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

        placed_roi = False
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
        for img_r, m_r in zip(resized_rgbs, resized_masks):
            img_c = TF.crop(img_r, best_y, best_x, self.crop_h, self.crop_w)
            m_c = m_r[best_y : best_y + self.crop_h, best_x : best_x + self.crop_w]

            img_c = TF.adjust_brightness(img_c, clip_bright * rng.uniform(0.95, 1.05))
            img_c = TF.adjust_contrast(img_c, clip_contrast * rng.uniform(0.95, 1.05))
            img_c = TF.adjust_saturation(img_c, clip_sat)
            img_c = TF.adjust_hue(img_c, clip_hue)

            cropped_rgbs_np.append(np.asarray(img_c, dtype=np.uint8))
            cropped_masks_np.append(m_c)

        raw_masks = np.stack(cropped_masks_np, axis=0)                          # [T, H, W]
        eff_priority_oid = roi_oid if placed_roi else None
        if self.synth_occlusion_prob > 0.0:
            cropped_rgbs_np, raw_masks, eff_priority_oid = self._apply_synthetic_midclip_occlusion(
                cropped_rgbs_np=cropped_rgbs_np,
                raw_masks=raw_masks,
                priority_oid=eff_priority_oid,
                vid_idx=vid_idx,
                clip_color=(clip_bright, clip_contrast, clip_sat, clip_hue),
                rng=rng,
            )
        if self.lookalike_paste_prob > 0.0:
            cropped_rgbs_np, eff_priority_oid = self._apply_lookalike_distractor_paste(
                cropped_rgbs_np=cropped_rgbs_np,
                raw_masks=raw_masks,
                priority_oid=eff_priority_oid,
                rng=rng,
            )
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

    def _apply_lookalike_distractor_paste(
        self,
        *,
        cropped_rgbs_np: List[np.ndarray],
        raw_masks: np.ndarray,
        priority_oid: Optional[int],
        rng: random.Random,
    ) -> Tuple[List[np.ndarray], Optional[int]]:
        """Wave-20 Identical-Lookalike Distractor Copy-Paste Augmentation.

        On `lookalike_paste_prob` fraction of clips, pastes a horizontally-flipped, laterally-shifted
        clone of an active frame-0 target object across the clip strictly onto pure background pixels
        (`raw_masks[t] == 0`) as an explicit hard-negative MOSE lookalike distractor.

        Guarantees:
        - Zero RNG calls & exact bit-for-bit legacy parity when `lookalike_paste_prob <= 0.0`.
        - NEVER overwrites ANY real foreground object (`0 < raw_masks[t] < 255`) or void-255 pixel.
        - `raw_masks` (and therefore `t=0` prompts & all GT targets) are 100% unmodified.
        - Preserves/returns `eff_priority_oid` (matching `_apply_synthetic_midclip_occlusion`) so
          the cloned object is guaranteed to be tracked in `chosen[:max_objects]` on crowded MOSE clips.
        """
        if self.lookalike_paste_prob <= 0.0:
            return cropped_rgbs_np, priority_oid
        t_len, h, w = raw_masks.shape
        if t_len < 1 or h < 8 or w < 8:
            return cropped_rgbs_np, priority_oid
        if rng.random() >= self.lookalike_paste_prob:
            return cropped_rgbs_np, priority_oid

        m0 = raw_masks[0]
        frame_area = float(max(h * w, 1))
        cand_oids: List[int] = []
        for x in np.unique(m0):
            oid = int(x)
            if not (0 < oid < 255):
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
            return int(np.count_nonzero(obj0_flip[sy0:sy1, sx0:sx1] & (m0[cy0:cy1, cx0:cx1] == 0)))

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

            # Strictly paint ONLY onto pure background pixels (`mt == 0`); never touch FG or void-255!
            paste_valid = obj_flip_t[sy0:sy1, sx0:sx1] & (mt[cy0:cy1, cx0:cx1] == 0)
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
        if video.get("storage") == "ustar_tar":
            rgb_list, mask_list, _, _ = load_tar_clip_rgb_and_masks(
                self._pread_pool,
                video,
                vroot,
                frame_indices,
                max_objects=self.max_objects,
                rng=rng,
                allow_void_ignore=True,
                val_mode=False,
            )
        else:
            rgb_list = []
            mask_list = []
            for f_idx in frame_indices:
                f_meta = video["frames"][f_idx]
                rgb_list.append(_read_rgb(resolve_frame_file(vroot, f_meta["image_rel"])))
                mask_list.append(_read_mask_uint8(resolve_frame_file(vroot, f_meta["mask_rel"])))

        frames_tensor, raw_masks, priority_oid = self._apply_paired_augmentations(
            rgb_list, mask_list, rng, vid_idx=vid_idx
        )

        # Select up to max_objects present in the cropped clip (strictly excluding void label 255!)
        present_f0 = sorted(int(x) for x in np.unique(raw_masks[0]) if 0 < int(x) < 255)
        present_all = sorted(int(x) for x in np.unique(raw_masks) if 0 < int(x) < 255)
        later_only = [oid for oid in present_all if oid not in present_f0]

        rng.shuffle(present_f0)
        rng.shuffle(later_only)
        if priority_oid is not None and priority_oid in present_f0:
            present_f0 = [priority_oid] + [oid for oid in present_f0 if oid != priority_oid]
        chosen: List[int] = present_f0[: self.max_objects]
        if len(chosen) < self.max_objects and later_only:
            chosen.extend(later_only[: self.max_objects - len(chosen)])

        t_len = self.clip_len
        h, w = self.crop_h, self.crop_w
        k_max = self.max_objects

        target_masks = torch.zeros((t_len, h, w), dtype=torch.long)
        prompt_masks = torch.zeros((t_len, k_max, h, w), dtype=torch.float32)
        has_prompt = torch.zeros((t_len, k_max), dtype=torch.bool)
        valid_objects = torch.zeros((k_max,), dtype=torch.bool)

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
            prompt_masks[first_t, slot_idx] = torch.from_numpy(prompt_bin.astype(np.float32))
            target_masks[torch.from_numpy(obj_bin)] = slot_idx + 1
            slot_idx += 1

        void_mask = raw_masks == 255
        if void_mask.any():
            target_masks[torch.from_numpy(void_mask)] = 255

        if not valid_objects.any():
            valid_objects[0] = True
            has_prompt[0, 0] = True

        return {
            "frames": frames_tensor,
            "masks": target_masks,
            "prompt_masks": prompt_masks,
            "has_prompt": has_prompt,
            "valid_objects": valid_objects,
            "uid": str(video.get("uid", f"vid_{vid_idx}")),
            "dataset": str(video.get("dataset", "unknown")),
        }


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
