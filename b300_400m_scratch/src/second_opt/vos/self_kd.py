"""100% Zero-SAM Cleanroom Born-Again Online Frozen-Teacher Self-KD (Flagship v3 WS3).

Distills Walnut's own 100% from-scratch Cleanroom Zero-SAM checkpoints (e.g., ``A5_1024``,
``A6_1024_native_v205``, or FP64 ``Soup A5+A6``) into a student model during training with:

- **Hard Cleanroom Tier-1 Zero-SAM Provenance Firewall:** rejects any checkpoint path or
  metadata referencing forbidden SAM / VLM / non-cleanroom datasets while safely permitting
  cleanroom Walnut identifiers (``zero_sam``, ``eval_sam2long``, ``lvos_v2``, ``mosev2``, ``v205``).
- **Zero Teacher Pollution:** frozen teacher stays permanently ``.eval()`` + ``requires_grad_(False)``,
  never enters DDP / optimizer / EMA / ZClip / ``gmoe_aux_z_loss_scope()`` / ``overlap_trunk_opt``,
  runs **before** student forward under ``torch.no_grad()`` so transient teacher activations free
  before the student builds its backward graph, and short-circuits completely (0 ms) whenever
  the annealed weight is 0.0, resolution is below ``min_hw``, or step is off-cadence.
- **Strict Two-Stage GT-Agreement Confidence Gate (Carbon #1700 + Astra #1699):**
  1. *Mask KD (``gt_vis == 1`` only):* smooth soft-IoU ramp ``clamp((iou_t - 0.35)/0.35, 0, 1)``
     multiplied by ``(sigmoid(occ_t) >= 0.50)``, pixel agreement ``c_agree >= 0.25``, and 50/50
     band-balanced weighting between active ROI ``(y == 1) | (0.15 < p_t < 0.85)`` and far-BG.
     Zeroed identically on GT-absent frames so soft teacher tails never fight ``empty_max_logit``.
  2. *Occlusion KD (non-void ``t >= 1``):* asymmetric GT-agreement gate (``sigmoid(occ_t) >= 0.50``
     on visible frames; ``sigmoid(occ_t) <= 0.35`` AND ``teacher_fg_area_frac < 0.002`` on absent
     frames) with ``T_occ^2`` temperature-scaled binary KL.
  3. *Optional Bottleneck Feature Cosine KD (default 0.0):* captured via a Dynamo-safe fixed
     1-slot pre-hook on the outer ``decoder`` (``taps[-1]``), zero edits to ``models.py``.
- **FP32/FP64 Numerics & Deadlock-Free DDP Normalization:** computed strictly outside autocast
  with FP64 denominators, NaN-safe ``torch.where`` masking, and a single unconditional batched
  ``dist.all_reduce`` across all ranks under ``sync_ddp_denoms=True``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.model_soup import (
    load_checkpoint_state_dict,
    normalize_weights,
    validate_soup_donor_configs,
    weighted_soup,
)
from second_opt.vos.phase6_hygiene import nan_safe_zero_anchor
from second_opt.vos.pre_mem_vis import unknown_void_to_flags

# Boundary-safe Cleanroom Tier-1 Zero-SAM forbidden source regexes.
# Carefully crafted so valid Walnut cleanroom tokens (`zero_sam`, `eval_sam2long`,
# `lvos_v2`, `mosev2`, `fast2tap_v2`, `occ_head_v2`, `v205`, `sav_manual`, `sav_long`)
# are NEVER falsely rejected while every forbidden SAM/VLM/non-cleanroom token is blocked.
_FORBIDDEN_CLEANROOM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sam2_or_sam3", re.compile(r"(?<![a-z0-9])sam[_\-.]?[23](?:\.[0-9]+)?(?![a-z0-9])", re.IGNORECASE)),
    ("sam", re.compile(r"(?<!zero_)(?<!zero-)(?<![a-z0-9])sam(?:[_\-.]?[0-9]+(?:\.[0-9]+)?)?(?![a-z0-9])", re.IGNORECASE)),
    ("segment_anything", re.compile(r"(?<![a-z0-9])segment[_\-\s]?anything(?![a-z0-9])", re.IGNORECASE)),
    ("xmem", re.compile(r"(?<![a-z0-9])xmem(?:[_\-.]?v?[0-9]+)?(?![a-z0-9])", re.IGNORECASE)),
    ("cutie", re.compile(r"(?<![a-z0-9])cutie(?:[_\-.]?v?[0-9]+)?(?![a-z0-9])", re.IGNORECASE)),
    ("dino", re.compile(r"(?<![a-z0-9])dino(?:v[0-9]+|[_\-.]?[0-9]+)?(?![a-z0-9])", re.IGNORECASE)),
    (
        "clip",
        re.compile(
            r"(?<![a-z0-9])(?:open[_\-]?clip|openai[_\-]?clip|eva[_\-]?clip|siglip|"
            r"clip[_\-.]?(?:vit(?:[_\-.]?[blhg](?:[_\-.]?[0-9]+)?)?|rn[0-9]*|"
            r"b[0-9]+|l[0-9]+|h[0-9]+|g[0-9]+|teacher|pseudo|backbone|encoder|"
            r"model|weights|ckpt|base|large|huge|giant))(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    ("pillar_b", re.compile(r"(?<![a-z0-9])pillar[_\-]?b(?![a-z0-9])", re.IGNORECASE)),
    ("eval_only", re.compile(r"(?<![a-z0-9])eval[_\-]?only(?![a-z0-9])", re.IGNORECASE)),
    ("sav_val_or_test", re.compile(r"(?<![a-z0-9])sav[_\-]?(?:val|test)(?![a-z0-9])", re.IGNORECASE)),
    ("sav_auto", re.compile(r"(?<![a-z0-9])sav[_\-]?auto(?![a-z0-9])", re.IGNORECASE)),
    ("train_v2", re.compile(r"(?<![a-z0-9])train[_\-]?v2(?![a-z0-9])", re.IGNORECASE)),
    ("exp_4k_v1", re.compile(r"(?<![a-z0-9])exp[_\-]?4k[_\-]?v1(?![a-z0-9])", re.IGNORECASE)),
    ("pvsg", re.compile(r"(?<![a-z0-9])pvsg(?![a-z0-9])", re.IGNORECASE)),
    ("visor", re.compile(r"(?<![a-z0-9])visor(?![a-z0-9])", re.IGNORECASE)),
    ("youtube_vos", re.compile(r"(?<![a-z0-9])(?:youtube[_\-]?vos|yt[_\-]?vos|ytvos)(?![a-z0-9])", re.IGNORECASE)),
    ("vlm", re.compile(r"(?<![a-z0-9])vlm(?:[_\-]?(?:mask|masks|teacher|pseudo))?(?![a-z0-9])", re.IGNORECASE)),
)
# Lookbehind-free C-level superset pre-filter: every match of `_FORBIDDEN_CLEANROOM_PATTERNS`
# is guaranteed to match this fast pattern, accelerating 200k-clip manifest scans by >10x.
_FORBIDDEN_CLEANROOM_FAST_RE: re.Pattern[str] = re.compile(
    r"sam|segment|xmem|cutie|dino|clip|siglip|pillar[_\-]?b|eval[_\-]?only|"
    r"sav[_\-]?(?:val|test|auto)|train[_\-]?v2|exp[_\-]?4k|pvsg|visor|"
    r"youtube|yt[_\-]?vos|ytvos|vlm",
    re.IGNORECASE,
)
_FORBIDDEN_DATASET_VERSIONS: frozenset[str] = frozenset(
    {"v2", "train_v2", "exp_4k_v1", "sav_auto", "sav_val", "sav_test", "eval_only", "pillar_b"}
)
_FORBIDDEN_TRAINING_SPLITS: frozenset[str] = frozenset(
    {"val", "validation", "test", "eval", "eval_only", "sav_val", "sav_test", "heldout", "held_out"}
)
_CLEANROOM_MAX_RECURSION_DEPTH: int = 16
_STATE_DICT_SKIP_KEYS: frozenset[str] = frozenset({"model_state_dict", "ema_state_dict", "optimizer", "ema"})
_SOURCE_KEY_CONTAINERS: frozenset[str] = frozenset({
    "sources",
    "dataset_weights",
    "datasets",
    "donors",
    "parents",
    "manifests",
    "source_weights",
    "weights_by_source",
    "teacher_weights",
})


@dataclass
class SelfKDConfig:
    """Configuration for 100% Zero-SAM Cleanroom Born-Again Online Frozen-Teacher Self-KD."""

    weight: float = 0.0
    teacher_ckpt: str = ""
    teacher_soup_weights: str = ""
    teacher_which: str = "ema"
    teacher_dtype: str = "fp32"
    teacher_fp8_sdpa: bool | None = None
    temp: float = 2.0
    occ_temp: float = 1.5
    mask_weight: float = 1.0
    occ_weight: float = 0.5
    feat_weight: float = 0.0
    start_frac: float = 0.0
    anneal_start_frac: float | None = None
    anneal_end_frac: float = 0.85
    min_weight: float = 0.0
    anneal_mode: str = "cosine"
    schedule_basis: str = "global"
    min_hw: int = 0
    every_n: int = 1
    iou_ramp_lo: float = 0.35
    iou_ramp_hi: float = 0.70
    pix_agree_min: float = 0.25
    occ_vis_min: float = 0.50
    occ_abs_max: float = 0.12
    occ_absent_one_sided: bool = True
    abs_fg_area_max: float = 0.002
    band_balance: bool = True
    roi_unc_lo: float = 0.15
    roi_unc_hi: float = 0.85

    @property
    def enabled(self) -> bool:
        return bool(float(self.weight) > 0.0)

    def validate(self) -> None:
        if (not math.isfinite(self.weight)) or self.weight < 0.0:
            raise ValueError(f"--self-kd-weight must be finite and >= 0.0, got {self.weight!r}")
        if (not math.isfinite(self.min_weight)) or self.min_weight < 0.0:
            raise ValueError(f"--self-kd-min-weight must be finite and >= 0.0, got {self.min_weight!r}")
        if self.weight > 0.0 and self.min_weight > self.weight + 1e-12:
            raise ValueError(
                f"--self-kd-min-weight ({self.min_weight}) must be <= --self-kd-weight ({self.weight})"
            )
        if (not math.isfinite(self.temp)) or self.temp <= 0.0:
            raise ValueError(f"--self-kd-temp must be finite and > 0.0, got {self.temp!r}")
        if (not math.isfinite(self.occ_temp)) or self.occ_temp <= 0.0:
            raise ValueError(f"--self-kd-occ-temp must be finite and > 0.0, got {self.occ_temp!r}")
        for name, val in (
            ("mask_weight", self.mask_weight),
            ("occ_weight", self.occ_weight),
            ("feat_weight", self.feat_weight),
        ):
            if (not math.isfinite(val)) or val < 0.0:
                raise ValueError(f"--self-kd-{name.replace('_', '-')} must be finite and >= 0.0, got {val!r}")
        if str(self.teacher_which).strip().lower() not in ("ema", "raw"):
            raise ValueError(f"--self-kd-teacher-which must be 'ema' or 'raw', got {self.teacher_which!r}")
        if str(self.teacher_dtype).strip().lower() not in ("fp32", "bf16"):
            raise ValueError(f"--self-kd-teacher-dtype must be 'fp32' or 'bf16', got {self.teacher_dtype!r}")
        if str(self.anneal_mode).strip().lower() not in ("cosine", "linear", "constant"):
            raise ValueError(
                f"--self-kd-anneal-mode must be 'cosine', 'linear', or 'constant', got {self.anneal_mode!r}"
            )
        if str(self.schedule_basis).strip().lower() not in ("global", "run"):
            raise ValueError(
                f"--self-kd-schedule-basis must be 'global' or 'run', got {self.schedule_basis!r}"
            )
        for name, val in (("start_frac", self.start_frac), ("anneal_end_frac", self.anneal_end_frac)):
            if (not math.isfinite(val)) or val < 0.0 or val > 1.0:
                raise ValueError(f"--self-kd-{name.replace('_', '-')} must be in [0, 1], got {val!r}")
        if self.anneal_start_frac is not None:
            if (not math.isfinite(self.anneal_start_frac)) or self.anneal_start_frac < 0.0 or self.anneal_start_frac > 1.0:
                raise ValueError(
                    f"--self-kd-anneal-start-frac must be in [0, 1], got {self.anneal_start_frac!r}"
                )
        if int(self.min_hw) < 0:
            raise ValueError(f"--self-kd-min-hw must be >= 0, got {self.min_hw!r}")
        if int(self.every_n) < 1:
            raise ValueError(f"--self-kd-every-n must be >= 1, got {self.every_n!r}")
        if (
            (not math.isfinite(self.iou_ramp_lo))
            or (not math.isfinite(self.iou_ramp_hi))
            or not (0.0 <= self.iou_ramp_lo < self.iou_ramp_hi <= 1.0)
        ):
            raise ValueError(
                f"Self-KD IoU ramp bounds must satisfy 0 <= lo < hi <= 1, got [{self.iou_ramp_lo}, {self.iou_ramp_hi}]"
            )
        for name, val in (
            ("pix_agree_min", self.pix_agree_min),
            ("occ_vis_min", self.occ_vis_min),
            ("occ_abs_max", self.occ_abs_max),
            ("abs_fg_area_max", self.abs_fg_area_max),
        ):
            if (not math.isfinite(val)) or val < 0.0 or val > 1.0:
                raise ValueError(f"Self-KD {name} must be in [0, 1], got {val!r}")
        if not (0.0 <= self.roi_unc_lo < self.roi_unc_hi <= 1.0):
            raise ValueError(
                f"Self-KD ROI uncertainty band must satisfy 0 <= lo < hi <= 1, got [{self.roi_unc_lo}, {self.roi_unc_hi}]"
            )
        if self.enabled and not str(self.teacher_ckpt or "").strip():
            raise ValueError("--self-kd-weight > 0 requires --self-kd-teacher-ckpt")
        if self.enabled and (self.mask_weight + self.occ_weight + self.feat_weight) <= 0.0:
            raise ValueError(
                "--self-kd-weight > 0 requires at least one of mask_weight / occ_weight / feat_weight > 0"
            )

    @classmethod
    def from_args(cls, args: Any) -> SelfKDConfig:
        raw_as = getattr(args, "self_kd_anneal_start_frac", None)
        raw_w = getattr(args, "self_kd_weight", 0.0)
        raw_mh = getattr(args, "self_kd_min_hw", 0)
        raw_en = getattr(args, "self_kd_every_n", 1)
        cfg = cls(
            weight=(0.0 if raw_w is None else float(raw_w)),
            teacher_ckpt=str(getattr(args, "self_kd_teacher_ckpt", "") or "").strip(),
            teacher_soup_weights=str(getattr(args, "self_kd_teacher_soup_weights", "") or "").strip(),
            teacher_which=str(getattr(args, "self_kd_teacher_which", "ema") or "ema").strip().lower(),
            teacher_dtype=str(getattr(args, "self_kd_teacher_dtype", "fp32") or "fp32").strip().lower(),
            teacher_fp8_sdpa=getattr(args, "self_kd_teacher_fp8_sdpa", None),
            temp=float(getattr(args, "self_kd_temp", 2.0)),
            occ_temp=float(getattr(args, "self_kd_occ_temp", 1.5)),
            mask_weight=float(getattr(args, "self_kd_mask_weight", 1.0)),
            occ_weight=float(getattr(args, "self_kd_occ_weight", 0.5)),
            feat_weight=float(getattr(args, "self_kd_feat_weight", 0.0)),
            start_frac=float(getattr(args, "self_kd_start_frac", 0.0)),
            anneal_start_frac=(None if raw_as is None else float(raw_as)),
            anneal_end_frac=float(getattr(args, "self_kd_anneal_end_frac", 0.85)),
            min_weight=float(getattr(args, "self_kd_min_weight", 0.0)),
            anneal_mode=str(getattr(args, "self_kd_anneal_mode", "cosine") or "cosine").strip().lower(),
            schedule_basis=str(getattr(args, "self_kd_schedule_basis", "global") or "global").strip().lower(),
            min_hw=(0 if raw_mh is None else int(raw_mh)),
            every_n=(1 if raw_en is None else int(raw_en)),
            iou_ramp_lo=float(getattr(args, "self_kd_iou_ramp_lo", 0.35)),
            iou_ramp_hi=float(getattr(args, "self_kd_iou_ramp_hi", 0.70)),
            pix_agree_min=float(getattr(args, "self_kd_pix_agree_min", 0.25)),
            occ_vis_min=float(getattr(args, "self_kd_occ_vis_min", 0.50)),
            occ_abs_max=float(getattr(args, "self_kd_occ_abs_max", 0.12)),
            occ_absent_one_sided=bool(getattr(args, "self_kd_occ_absent_one_sided", True)),
            abs_fg_area_max=float(getattr(args, "self_kd_abs_fg_area_max", 0.002)),
            roi_unc_lo=float(getattr(args, "self_kd_roi_unc_lo", 0.15)),
            roi_unc_hi=float(getattr(args, "self_kd_roi_unc_hi", 0.85)),
            band_balance=bool(getattr(args, "self_kd_band_balance", True)),
        )
        cfg.validate()
        return cfg


def _scan_text_for_forbidden_cleanroom(text: str, *, context: str) -> None:
    if not text or _FORBIDDEN_CLEANROOM_FAST_RE.search(text) is None:
        return
    for label, pat in _FORBIDDEN_CLEANROOM_PATTERNS:
        m = pat.search(text)
        if m is not None:
            raise ValueError(
                f"Cleanroom Tier-1 Zero-SAM violation in {context}: matched forbidden token "
                f"{label!r} ({m.group(0)!r}). Only Walnut's 100% from-scratch Cleanroom Zero-SAM "
                f"checkpoints (e.g. A5_1024, A6_1024_native_v205, Soup A5+A6) are permitted."
            )


def _is_tensor_payload_mapping(obj: Any) -> bool:
    """Return True only when `obj` is a non-empty state-dict mapping whose values are tensors."""
    if not isinstance(obj, Mapping) or len(obj) == 0:
        return False
    return all(isinstance(v, torch.Tensor) for v in obj.values())


def _validate_cleanroom_split(split_val: str | None, *, context: str) -> None:
    if not split_val:
        return
    sp = str(split_val).strip().lower()
    if not sp or sp == "unknown":
        return
    if sp in _FORBIDDEN_TRAINING_SPLITS:
        raise ValueError(
            f"Cleanroom Tier-1 Zero-SAM violation in {context}.split={split_val!r}: "
            f"non-training/eval split is forbidden for training."
        )
    _scan_text_for_forbidden_cleanroom(str(split_val), context=f"{context}.split")


def _validate_cleanroom_dataset_version(ver_val: str | None, *, context: str) -> None:
    if not ver_val:
        return
    dv = str(ver_val).strip().lower()
    if dv in _FORBIDDEN_DATASET_VERSIONS:
        raise ValueError(
            f"Cleanroom Tier-1 Zero-SAM violation in {context}.dataset_version={ver_val!r}: "
            f"forbidden non-cleanroom dataset version."
        )
    _scan_text_for_forbidden_cleanroom(str(ver_val), context=f"{context}.dataset_version")


def _scan_metadata_recursive(
    obj: Any,
    *,
    context: str,
    depth: int = 0,
    parent_key: str = "",
    in_source_ctx: bool = False,
    seen: set[int] | None = None,
) -> None:
    if obj is None or isinstance(obj, (torch.Tensor, int, float, bool)):
        return
    if depth > _CLEANROOM_MAX_RECURSION_DEPTH:
        raise ValueError(
            f"Cleanroom Tier-1 Zero-SAM violation in {context}: metadata lineage depth "
            f"exceeded maximum allowed depth ({_CLEANROOM_MAX_RECURSION_DEPTH})."
        )
    if isinstance(obj, str):
        _scan_text_for_forbidden_cleanroom(obj, context=context)
        return
    if isinstance(obj, Path):
        _scan_text_for_forbidden_cleanroom(str(obj), context=context)
        return
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return
    if isinstance(obj, Mapping):
        if parent_key in _STATE_DICT_SKIP_KEYS and _is_tensor_payload_mapping(obj):
            return
        seen.add(obj_id)
        try:
            cur_in_source = bool(in_source_ctx or (parent_key in _SOURCE_KEY_CONTAINERS))
            for k, v in obj.items():
                ks = str(k)
                if ks in _STATE_DICT_SKIP_KEYS and _is_tensor_payload_mapping(v):
                    continue
                if cur_in_source or (
                    "/" in ks
                    or "\\" in ks
                    or ks.lower().endswith((".pt", ".pth", ".ckpt", ".json", ".safetensors"))
                ):
                    _scan_text_for_forbidden_cleanroom(ks, context=f"{context}.key[{ks!r}]")
                if ks == "dataset_version" and isinstance(v, str):
                    _validate_cleanroom_dataset_version(v, context=context)
                _scan_metadata_recursive(
                    v,
                    context=f"{context}.{ks}",
                    depth=depth + 1,
                    parent_key=ks.lower(),
                    in_source_ctx=cur_in_source,
                    seen=seen,
                )
        finally:
            seen.discard(obj_id)
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        seen.add(obj_id)
        try:
            for i, item in enumerate(obj):
                _scan_metadata_recursive(
                    item,
                    context=f"{context}[{i}]",
                    depth=depth + 1,
                    parent_key=parent_key,
                    in_source_ctx=in_source_ctx,
                    seen=seen,
                )
        finally:
            seen.discard(obj_id)


def validate_cleanroom_source(
    source_path: str | Path,
    metadata: Mapping[str, Any] | None = None,
    *,
    context: str = "source",
) -> None:
    """Centralized Tier-1 Zero-SAM Cleanroom validator for checkpoints, soups, and training manifests."""
    raw_str = str(source_path)
    _scan_text_for_forbidden_cleanroom(raw_str, context=f"{context} path")
    try:
        resolved_str = str(Path(source_path).expanduser().resolve())
    except OSError:
        resolved_str = raw_str
    if resolved_str != raw_str:
        _scan_text_for_forbidden_cleanroom(resolved_str, context=f"{context} resolved path")
    if metadata is not None:
        _scan_metadata_recursive(metadata, context=context)


def validate_cleanroom_training_manifest(
    manifest_path: str | Path,
    *,
    manifest_data: Mapping[str, Any] | None = None,
    cache_root: str | Path | None = None,
    exclude_recording_keys: Iterable[str] | None = None,
    context: str = "train_manifest",
) -> None:
    """Validate training manifest split, cache_root, resolved shard paths & included clips before opening shards."""
    mp = Path(manifest_path).expanduser()
    validate_cleanroom_source(mp, None, context=context)
    if cache_root is not None:
        validate_cleanroom_source(Path(cache_root).expanduser(), None, context=f"{context}.cache_root")
    if manifest_data is None:
        if not mp.is_file():
            return
        manifest_data = json.loads(mp.read_text(encoding="utf-8"))
    _validate_cleanroom_dataset_version(
        str(manifest_data.get("version", "")) if manifest_data.get("version") is not None else None,
        context=context,
    )
    _validate_cleanroom_split(
        str(manifest_data.get("split", "")) if manifest_data.get("split") is not None else None,
        context=context,
    )
    if manifest_data.get("dataset_version"):
        _validate_cleanroom_dataset_version(str(manifest_data["dataset_version"]), context=context)
    for top_f in ("source", "annotation_source", "dataset"):
        if manifest_data.get(top_f):
            _scan_text_for_forbidden_cleanroom(str(manifest_data[top_f]), context=f"{context}.{top_f}")
    raw_cr = manifest_data.get("cache_root")
    if cache_root is not None:
        base_root = Path(cache_root).expanduser().resolve()
    elif raw_cr:
        cr_p = Path(str(raw_cr)).expanduser()
        base_root = cr_p.resolve() if cr_p.is_absolute() else (mp.resolve().parent / cr_p).resolve()
    else:
        base_root = mp.resolve().parent
    _scan_text_for_forbidden_cleanroom(str(base_root), context=f"{context}.cache_root")

    ex_set: set[str] = set()
    for meta_key in ("exclude_recording_keys", "quarantine_recording_keys", "heldout_recording_keys"):
        raw_vals = manifest_data.get(meta_key)
        if raw_vals:
            ex_set.update(str(k) for k in raw_vals)
    if exclude_recording_keys is not None:
        ex_set.update(str(k) for k in exclude_recording_keys)

    checked_ok: set[str] = set()

    def _check_str(val: Any, ctx: str) -> None:
        if not val:
            return
        s = str(val)
        if s in checked_ok:
            return
        _scan_text_for_forbidden_cleanroom(s, context=ctx)
        checked_ok.add(s)

    for s_idx, s_entry in enumerate(manifest_data.get("shards") or ()):
        if not isinstance(s_entry, Mapping):
            continue
        n_c = int(s_entry.get("num_clips", 0))
        if n_c <= 0:
            continue
        raw_rel = str(s_entry.get("path", ""))
        rel = Path(raw_rel)
        s_dir = rel if rel.is_absolute() else (base_root / rel)
        meta_clips = s_entry.get("clips")
        if meta_clips is None:
            meta_file = s_dir / "meta.json"
            if meta_file.is_file():
                meta_clips = json.loads(meta_file.read_text(encoding="utf-8")).get("clips", ())
            else:
                meta_clips = ()
        shard_included = False
        shard_clip_ids: list[str] = []
        for cinfo in meta_clips:
            if not isinstance(cinfo, Mapping):
                continue
            ds_name = str(cinfo.get("dataset", ""))
            rk = str(cinfo.get("recording_key", f"{ds_name}:{cinfo.get('video', '')}"))
            if ex_set and rk in ex_set:
                continue
            shard_included = True
            _check_str(ds_name, f"{context}.shards[{s_idx}].dataset")
            _check_str(rk, f"{context}.shards[{s_idx}].recording_key")
            cid_v = cinfo.get("clip_id")
            if cid_v:
                shard_clip_ids.append(str(cid_v))
            for cfield in ("video", "source", "annotation_source"):
                if cinfo.get(cfield):
                    _check_str(cinfo[cfield], f"{context}.shards[{s_idx}].{cfield}")
            if cinfo.get("split"):
                _validate_cleanroom_split(str(cinfo["split"]), context=f"{context}.shards[{s_idx}]")
            if cinfo.get("dataset_version"):
                _validate_cleanroom_dataset_version(
                    str(cinfo["dataset_version"]), context=f"{context}.shards[{s_idx}]"
                )
        if shard_clip_ids and _FORBIDDEN_CLEANROOM_FAST_RE.search("\n".join(shard_clip_ids)) is not None:
            for cid_s in shard_clip_ids:
                _scan_text_for_forbidden_cleanroom(cid_s, context=f"{context}.shards[{s_idx}].clip_id")
        if shard_included or not meta_clips:
            _check_str(raw_rel, f"{context}.shards[{s_idx}].path")
            _check_str(str(s_dir), f"{context}.shards[{s_idx}].dir")
            try:
                _check_str(str(s_dir.resolve()), f"{context}.shards[{s_idx}].resolved_dir")
            except OSError:
                pass
            for sfield in ("dataset", "source", "annotation_source"):
                if s_entry.get(sfield):
                    _check_str(s_entry[sfield], f"{context}.shards[{s_idx}].{sfield}")
            if s_entry.get("split"):
                _validate_cleanroom_split(str(s_entry["split"]), context=f"{context}.shards[{s_idx}]")


def validate_cleanroom_teacher_source(
    ckpt_path: str | Path,
    ckpt_obj: Mapping[str, Any] | None = None,
) -> None:
    """Enforce strict 100% Tier-1 Zero-SAM Cleanroom provenance on a teacher checkpoint path & metadata."""
    validate_cleanroom_source(ckpt_path, ckpt_obj, context="teacher_ckpt")


def _strip_state_dict_prefixes(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip ``_orig_mod.`` and ``module.`` wrappers from checkpoint state dict keys safely."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = str(k)
        changed = True
        while changed:
            changed = False
            for pref in ("module.", "_orig_mod."):
                if nk.startswith(pref):
                    nk = nk[len(pref) :]
                    changed = True
            if "._orig_mod." in nk:
                nk = nk.replace("._orig_mod.", ".")
                changed = True
        if nk in out:
            raise KeyError(f"Duplicate key {nk!r} after stripping module/_orig_mod prefixes from teacher state_dict")
        out[nk] = v
    return out


def _parse_teacher_paths_and_weights(
    teacher_ckpt: str,
    soup_weights_str: str,
) -> tuple[list[Path], list[float] | None]:
    raw_parts = [s.strip() for s in str(teacher_ckpt or "").split(",")]
    if not raw_parts or any(not p for p in raw_parts):
        raise ValueError(f"--self-kd-teacher-ckpt contains empty path entry: {teacher_ckpt!r}")
    paths = [Path(p).expanduser() for p in raw_parts]
    weights: list[float] | None = None
    if str(soup_weights_str or "").strip():
        w_parts = [s.strip() for s in str(soup_weights_str).split(",")]
        try:
            raw_w = [float(x) for x in w_parts]
        except ValueError as exc:
            raise ValueError(f"Invalid --self-kd-teacher-soup-weights {soup_weights_str!r}") from exc
        weights = normalize_weights(raw_w, len(paths))
    return paths, weights


def _ddp_sync_error(local_err: str | None, phase: str) -> None:
    """Gather rank-local errors across all DDP ranks and raise identically on every rank if any failed."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        if local_err is not None:
            raise RuntimeError(local_err)
        return
    ws = dist.get_world_size()
    gathered: list[str | None] = [None] * ws
    dist.all_gather_object(gathered, local_err)
    bad = [(r, msg) for r, msg in enumerate(gathered) if msg is not None]
    if bad:
        summary = "; ".join(f"rank{r}: {msg}" for r, msg in bad[:4])
        raise RuntimeError(f"[self-kd] DDP lockstep failure during {phase}: {summary}")


def _extract_ckpt_rgb_norm(ck: Mapping[str, Any]) -> str | None:
    raw = ck.get("rgb_norm")
    if raw is None and isinstance(ck.get("meta"), Mapping):
        raw = ck["meta"].get("rgb_norm")
    if raw is None and isinstance(ck.get("training_config"), Mapping):
        raw = ck["training_config"].get("rgb_norm")
    if raw is None:
        return None
    s = str(raw).strip().lower()
    return s if s else None


class _DecoderTapCapture:
    """Dynamo-safe fixed 1-slot pre-hook capturing ``taps[-1]`` on the outer ``decoder`` module.

    Registered strictly AFTER ``apply_regional_compile`` and ONLY when ``feat_weight > 0.0``.
    Resetting ``holder[0] = None`` before every forward guarantees Dynamo sees an invariant
    ``None`` slot on entry across microbatches (0 recompiles), and clearing in ``finally``
    prevents retaining activation graphs across steps.
    """

    def __init__(self, model: nn.Module, *, require_grad_enabled: bool) -> None:
        dec = getattr(model, "decoder", None)
        if not isinstance(dec, nn.Module):
            raise ValueError(
                f"Self-KD feat_weight > 0 requires model.decoder nn.Module, got {type(dec).__name__}"
            )
        self.holder: list[torch.Tensor | None] = [None]
        self._require_grad_enabled = bool(require_grad_enabled)
        self._active: bool = False

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            if not self._active:
                return
            if self._require_grad_enabled and (not torch.is_grad_enabled()):
                return
            if args and isinstance(args[0], (list, tuple)) and len(args[0]) > 0:
                t_last = args[0][-1]
                if isinstance(t_last, torch.Tensor):
                    self.holder[0] = t_last

        self._handle = dec.register_forward_pre_hook(_pre_hook)

    def activate(self) -> None:
        self.holder[0] = None
        self._active = True

    def reset(self) -> None:
        self._active = False
        self.holder[0] = None

    def pop(self) -> torch.Tensor | None:
        feat = self.holder[0]
        self._active = False
        self.holder[0] = None
        return feat

    def close(self) -> None:
        self._active = False
        self.holder[0] = None
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


@dataclass
class SelfKDTeacherHandle:
    """Loaded, permanently frozen Cleanroom teacher model + metadata + optional tap hooks."""

    cfg: SelfKDConfig
    model: nn.Module | None
    meta: dict[str, Any]
    teacher_tap_capture: _DecoderTapCapture | None = None
    student_tap_capture: _DecoderTapCapture | None = None
    retired: bool = False

    def attach_student_hook(self, raw_student: nn.Module) -> None:
        """Install student outer-decoder pre-hook ONLY when ``feat_weight > 0`` (call after compile)."""
        if self.cfg.feat_weight <= 0.0:
            return
        if self.student_tap_capture is not None:
            self.student_tap_capture.close()
        self.student_tap_capture = _DecoderTapCapture(raw_student, require_grad_enabled=True)

    @contextlib.contextmanager
    def capture_student_feat(self) -> Iterator[list[torch.Tensor | None]]:
        """Context manager activating & resetting the 1-slot holder before/after student forward."""
        cap = self.student_tap_capture
        if cap is None:
            yield [None]
            return
        cap.activate()
        try:
            yield cap.holder
        finally:
            cap.reset()

    @torch.no_grad()
    def forward_teacher(
        self,
        frames: torch.Tensor,
        prompt_in: torch.Tensor,
        *,
        amp_ctx_factory: Any,
        valid_objects: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        """Run frozen teacher under ``torch.no_grad()`` OUTSIDE ``gmoe_aux_z_loss_scope()``.

        Must be invoked BEFORE student forward so transient teacher activations free before the
        student builds its backward graph. Returns strictly detached outputs.
        """
        if self.model is None or self.retired:
            raise RuntimeError("SelfKDTeacherHandle has been retired and cannot execute forward_teacher()")
        if self.model.training:
            self.model.eval()
        t_cap = self.teacher_tap_capture
        if t_cap is not None:
            t_cap.activate()
        t_extra: dict[str, Any] = {}
        if valid_objects is not None and bool(self.meta.get("accepts_valid_objects", False)):
            t_extra["valid_objects"] = valid_objects
        try:
            with torch.no_grad():
                with amp_ctx_factory():
                    t_frames = frames
                    t_prompt = prompt_in
                    if self.cfg.teacher_dtype == "bf16":
                        t_frames = frames.to(dtype=torch.bfloat16)
                        t_prompt = prompt_in.to(dtype=torch.bfloat16)
                    t_out_raw = self.model(t_frames, t_prompt, return_aux=False, **t_extra)
                t_feat = t_cap.pop() if t_cap is not None else None
                t_out: dict[str, Any] = {
                    "mask_logits": t_out_raw["mask_logits"].detach(),
                }
                if t_out_raw.get("occ_logits") is not None:
                    t_out["occ_logits"] = t_out_raw["occ_logits"].detach()
                t_feat_det = t_feat.detach() if isinstance(t_feat, torch.Tensor) else None
                return t_out, t_feat_det
        finally:
            if t_cap is not None:
                t_cap.reset()

    def close(self) -> None:
        if self.teacher_tap_capture is not None:
            self.teacher_tap_capture.close()
            self.teacher_tap_capture = None
        if self.student_tap_capture is not None:
            self.student_tap_capture.close()
            self.student_tap_capture = None

    def retire(self) -> bool:
        """Permanently drop the frozen teacher model and release its VRAM/RAM (idempotent)."""
        self.close()
        if self.model is None:
            self.retired = True
            self.meta["retired"] = True
            return False
        had_cuda = False
        try:
            had_cuda = any(p.is_cuda for p in self.model.parameters())
        except Exception:
            had_cuda = False
        self.model = None
        self.retired = True
        self.meta["retired"] = True
        gc.collect()
        if had_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True


def load_self_kd_teacher(
    cfg: SelfKDConfig,
    *,
    device: torch.device | str,
    hyena_backend: str = "auto",
    expected_rgb_norm: str | None = None,
    use_fp8_sdpa: bool = False,
    fp8_sdpa_allow_asym_t8: bool = False,
    is_main: bool = True,
) -> SelfKDTeacherHandle:
    """Load, validate, freeze, and place a 100% Zero-SAM Cleanroom Walnut teacher checkpoint/soup.

    Uses ``mmap=True`` CPU loading so DDP ranks share OS page cache and synchronizes any
    missing-path / cleanroom / schema error across all ranks before raising.
    """
    import inspect

    from second_opt.vos.models import DEBUG_VOS_PRESETS, VOS_PRESETS, VOSModelConfig, build_vos_model

    cfg.validate()
    if not cfg.enabled:
        raise ValueError("load_self_kd_teacher called with disabled SelfKDConfig (weight <= 0)")

    dev = torch.device(device)
    eff_hyena = hyena_backend
    if eff_hyena == "auto":
        eff_hyena = "triton" if dev.type == "cuda" else "pytorch"

    local_err: str | None = None
    teacher_model: nn.Module | None = None
    meta: dict[str, Any] = {}
    paths: list[Path] = []
    soup_weights: list[float] | None = None
    sds: list[dict[str, torch.Tensor]] = []
    ref_preset: str | None = None
    ref_raw_cfg: Mapping[str, Any] | None = None
    ref_rgb_norm: str | None = None
    ref_g3_qm: Any = None
    ref_g5_alf: Any = None
    ref_steps: list[int] = []
    eff_soup_w: list[float] = [1.0]

    # Phase A: Validate paths, Cleanroom provenance, rgb_norm, and soup donor config equality across all ranks
    # BEFORE any rank-serialized soup barrier so an error on any rank can never deadlock collectives.
    try:
        paths, soup_weights = _parse_teacher_paths_and_weights(cfg.teacher_ckpt, cfg.teacher_soup_weights)
        for idx, p in enumerate(paths):
            validate_cleanroom_teacher_source(p, None)
            if not p.is_file():
                raise FileNotFoundError(f"--self-kd-teacher-ckpt file not found: {p}")
            ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
            if not isinstance(ck, Mapping):
                raise TypeError(f"Teacher checkpoint {p} must be a dict, got {type(ck).__name__}")
            validate_cleanroom_teacher_source(p, ck)

            preset = ck.get("model_preset")
            raw_cfg = ck.get("model_config")
            if preset is None and isinstance(raw_cfg, Mapping):
                preset = raw_cfg.get("preset_name")
            if not preset or (str(preset) not in VOS_PRESETS and str(preset) not in DEBUG_VOS_PRESETS):
                raise ValueError(
                    f"Teacher checkpoint {p} has unknown/missing Walnut VOS preset {preset!r}; "
                    "only native Cleanroom Walnut VOS checkpoints are permitted."
                )
            preset_s = str(preset)

            ck_rgb = _extract_ckpt_rgb_norm(ck)
            if ref_rgb_norm is None:
                ref_rgb_norm = ck_rgb
            if expected_rgb_norm is not None and ck_rgb is not None:
                if ck_rgb != str(expected_rgb_norm).strip().lower():
                    raise ValueError(
                        f"Teacher checkpoint {p} rgb_norm={ck_rgb!r} mismatches student "
                        f"rgb_norm={expected_rgb_norm!r}"
                    )

            sd_raw = load_checkpoint_state_dict(ck, which=cfg.teacher_which)
            sd_clean = _strip_state_dict_prefixes(sd_raw)
            if idx == 0:
                ref_preset = preset_s
                ref_raw_cfg = raw_cfg if isinstance(raw_cfg, Mapping) else None
                ref_g3_qm = ck.get("g3_qm_cfg")
                ref_g5_alf = ck.get("g5_alf_slim_cfg")
            else:
                if preset_s != ref_preset:
                    raise ValueError(f"Soup teacher preset mismatch: {ref_preset!r} vs {preset_s!r} ({p})")
                if ck_rgb is not None and ref_rgb_norm is not None and ck_rgb != ref_rgb_norm:
                    raise ValueError(f"Soup teacher rgb_norm mismatch: {ref_rgb_norm!r} vs {ck_rgb!r} ({p})")
                if ck.get("g3_qm_cfg") != ref_g3_qm:
                    raise ValueError(f"Soup teacher g3_qm_cfg mismatch at {p}")
                if ck.get("g5_alf_slim_cfg") != ref_g5_alf:
                    raise ValueError(f"Soup teacher g5_alf_slim_cfg mismatch at {p}")
                validate_soup_donor_configs(
                    ref_raw_cfg,
                    raw_cfg if isinstance(raw_cfg, Mapping) else None,
                    donor_label=str(p),
                )
            ref_steps.append(int(ck.get("step", 0) or 0))
            sds.append(sd_clean)
        eff_soup_w = [1.0] if len(sds) == 1 else normalize_weights(soup_weights, len(sds))
    except Exception as exc:  # noqa: BLE001
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            raise
        local_err = f"{type(exc).__name__}: {exc}"

    _ddp_sync_error(local_err, "teacher validate")
    assert ref_preset is not None

    # Phase B: Build teacher & move to device. Under DDP with multi-donor FP64 soup, serialize rank-by-rank
    # so host RAM peaks at 1x (~7.7 GB) instead of 8x (~62 GB) simultaneously across ranks!
    is_ddp = bool(dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)
    fp8_sdpa_requested = bool(use_fp8_sdpa if cfg.teacher_fp8_sdpa is None else cfg.teacher_fp8_sdpa)

    def _build_and_place_teacher() -> tuple[nn.Module, dict[str, Any]]:
        if len(sds) == 1:
            final_sd = sds.pop()
        else:
            final_sd = weighted_soup(sds, eff_soup_w, device="cpu")
            sds.clear()

        valid_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}
        overrides: dict[str, Any] = {}
        if ref_raw_cfg is not None:
            for k, v in ref_raw_cfg.items():
                if k in valid_fields and k not in ("preset_name", "hyena_backend", "grad_checkpoint"):
                    overrides[k] = v
        if "use_fp8_sdpa" in valid_fields:
            overrides["use_fp8_sdpa"] = False
        if "drop_path_rate" in valid_fields:
            overrides["drop_path_rate"] = 0.0
        if "mem_corrupt_prob" in valid_fields:
            overrides["mem_corrupt_prob"] = 0.0

        # Isolate CPU RNG during teacher construction so enabling Self-KD never perturbs student/data RNG.
        with torch.random.fork_rng(devices=[]):
            t_mod = build_vos_model(
                ref_preset,
                hyena_backend=eff_hyena,
                grad_checkpoint=False,
                **overrides,
            )
        if hasattr(t_mod, "set_mem_corrupt_prob") and callable(t_mod.set_mem_corrupt_prob):
            t_mod.set_mem_corrupt_prob(0.0)
        # Mirror eval_vos_streaming.py G3/G5 optional module mounting.
        has_qm_keys = any(k.startswith("qm_refiner.") for k in final_sd.keys())
        if ref_g3_qm is not None or has_qm_keys:
            from second_opt.vos.sm103_speedups.query_mask_k2_sm103 import (
                QueryMaskRefinerConfig,
                make_walnut_h4k4_qm_k2_config,
                patch_walnut_h4k4_query_mask_k2,
            )

            qm_cfg = (
                QueryMaskRefinerConfig(**ref_g3_qm)
                if isinstance(ref_g3_qm, Mapping)
                else make_walnut_h4k4_qm_k2_config()
            )
            patch_walnut_h4k4_query_mask_k2(
                t_mod,
                cfg=qm_cfg,
                iter1_aux=False,
                compile_refiner=False,
                strict_pattern=False,
            )
        has_alf_keys = any(k.startswith("alf.") for k in final_sd.keys())
        if ref_g5_alf is not None or has_alf_keys:
            from second_opt.vos.sm103_speedups.alf_slim_h4k4 import (
                ALFSlimConfig,
                make_walnut_h4k4_alf_slim_config,
                patch_walnut_h4k4_alf_slim,
            )

            alf_cfg = (
                ALFSlimConfig(**{**dict(ref_g5_alf), "active": True})
                if isinstance(ref_g5_alf, Mapping)
                else make_walnut_h4k4_alf_slim_config(l_start=7, active=True)
            )
            patch_walnut_h4k4_alf_slim(
                t_mod,
                cfg=alf_cfg,
                strict_pattern=False,
            )

        t_mod.load_state_dict(final_sd, strict=True)

        # Verify GMoE route_bias buffers are present (and record magnitude).
        rb_keys = [k for k in final_sd.keys() if k.endswith(".route_bias")]
        rb_max_abs = max((float(final_sd[k].detach().float().abs().max().item()) for k in rb_keys), default=0.0)
        del final_sd

        # Freeze permanently and ensure zero overlap_trunk_opt wait hook.
        t_mod.requires_grad_(False)
        t_mod.eval()
        if hasattr(t_mod, "_pre_trunk_wait_fn"):
            t_mod._pre_trunk_wait_fn = None

        accepts_vo = "valid_objects" in inspect.signature(t_mod.forward).parameters
        n_params = sum(p.numel() for p in t_mod.parameters())
        t_meta = {
            "paths": [str(p) for p in paths],
            "soup_weights": eff_soup_w,
            "which": cfg.teacher_which,
            "dtype": cfg.teacher_dtype,
            "preset": ref_preset,
            "rgb_norm": ref_rgb_norm,
            "steps": ref_steps,
            "params": int(n_params),
            "gmoe_route_bias_keys": len(rb_keys),
            "gmoe_route_bias_max_abs": round(rb_max_abs, 6),
            "accepts_valid_objects": bool(accepts_vo),
            "retired": False,
        }
        if cfg.teacher_dtype == "bf16":
            t_mod = t_mod.to(device=dev, dtype=torch.bfloat16)
        else:
            t_mod = t_mod.to(device=dev)
        t_mod.requires_grad_(False)
        t_mod.eval()
        return t_mod, t_meta

    local_load_err: str | None = None
    if is_ddp and len(sds) > 1:
        my_rank = int(dist.get_rank())
        ws = int(dist.get_world_size())
        for r in range(ws):
            try:
                if r == my_rank:
                    teacher_model, meta = _build_and_place_teacher()
                    gc.collect()
            except Exception as exc:  # noqa: BLE001
                local_load_err = f"{type(exc).__name__}: {exc}"
            finally:
                dist.barrier()
    else:
        try:
            teacher_model, meta = _build_and_place_teacher()
        except Exception as exc:  # noqa: BLE001
            if not is_ddp:
                raise
            local_load_err = f"{type(exc).__name__}: {exc}"

    _ddp_sync_error(local_load_err, "teacher load")
    assert teacher_model is not None

    if dev.type == "cuda":
        with torch.no_grad():
            for mod in teacher_model.modules():
                refresh = getattr(mod, "refresh_bf16_shadows_from_weights", None)
                if callable(refresh):
                    refresh()
    from second_opt.vos import attention_3d as a3d

    # Keep eval mode and avoid training-only S15 state. Dispatch still checks shape, dtype and masks.
    available = fp8_sdpa_requested and dev.type == "cuda" and a3d.is_cudnn_fp8_sdpa_available(dev)
    count = a3d.enable_cudnn_fp8_sdpa(
        teacher_model, available, allow_asym_t8=bool(fp8_sdpa_allow_asym_t8), use_s15=False,
    )
    for mod in teacher_model.modules():
        if isinstance(mod, a3d.FlashAttention3D):
            mod._frozen_teacher_fp8_eval = bool(available)
    meta["fp8_sdpa"] = bool(available and count)
    meta["fp8_sdpa_requested"] = fp8_sdpa_requested
    meta["fp8_sdpa_reason"] = (
        "off" if not fp8_sdpa_requested else "unavailable" if not available
        else "guarded_eval" if count else "no_attention_modules"
    )
    if fp8_sdpa_requested and not meta["fp8_sdpa"] and is_main:
        print(f"[self-kd] FP8 SDPA disabled ({meta['fp8_sdpa_reason']})", flush=True)

    if is_main and meta.get("gmoe_route_bias_keys", 0) > 0 and meta.get("gmoe_route_bias_max_abs", 0.0) == 0.0:
        if any(s > 0 for s in meta.get("steps", [])):
            print(
                "[self-kd] WARNING: trained GMoE teacher checkpoint has all-zero route_bias buffers "
                "(check --ema-keep-live-route-bias export).",
                flush=True,
            )

    t_cap = _DecoderTapCapture(teacher_model, require_grad_enabled=False) if cfg.feat_weight > 0.0 else None
    return SelfKDTeacherHandle(cfg=cfg, model=teacher_model, meta=meta, teacher_tap_capture=t_cap)


def compute_self_kd_weight(
    cfg: SelfKDConfig,
    *,
    step: int,
    total_steps: int,
    start_step: int = 0,
    cur_hw: int = 0,
) -> tuple[float, bool]:
    """Compute effective annealed Self-KD weight and whether teacher forward should execute on ``step``.

    Enforces step-level ``every_n`` cadence (all microbatches & ranks in lockstep), ``min_hw``
    resolution guard, ``schedule_basis`` (``global`` vs ``run`` for forked branches), and smooth
    annealing down to ``min_weight``. Returns ``(0.0, False)`` whenever inactive so callers
    can completely short-circuit the teacher forward pass.
    """
    if not cfg.enabled:
        return 0.0, False
    if cfg.min_hw > 0 and cur_hw > 0 and int(cur_hw) < int(cfg.min_hw):
        return 0.0, False
    rel_step = max(1, int(step) - int(start_step))
    if int(cfg.every_n) > 1 and ((rel_step - 1) % int(cfg.every_n) != 0):
        return 0.0, False

    if cfg.schedule_basis == "run":
        denom = max(1, int(total_steps) - int(start_step))
        prog = float(max(0, (int(step) - 1) - int(start_step))) / float(denom)
    else:
        prog = float(max(0, int(step) - 1)) / float(max(1, int(total_steps)))
    prog = min(1.0, max(0.0, prog))

    if prog < cfg.start_frac:
        return 0.0, False

    a_start = cfg.start_frac if cfg.anneal_start_frac is None else max(cfg.start_frac, float(cfg.anneal_start_frac))
    a_end = float(cfg.anneal_end_frac)
    w_max = float(cfg.weight)
    w_min = float(cfg.min_weight)

    if cfg.anneal_mode == "constant":
        w = w_max if prog <= a_end else w_min
    elif prog >= a_end:
        w = w_min
    elif prog <= a_start:
        w = w_max
    else:
        u = (prog - a_start) / (a_end - a_start)
        if cfg.anneal_mode == "cosine":
            decay = 0.5 * (1.0 + math.cos(math.pi * u))
        else:
            decay = 1.0 - u
        w = w_min + (w_max - w_min) * decay

    if w <= 0.0:
        return 0.0, False
    return float(w), True


def is_self_kd_permanently_finished(
    cfg: SelfKDConfig,
    *,
    step: int,
    total_steps: int,
    start_step: int = 0,
) -> bool:
    """Return True iff Self-KD weight is permanently 0.0 for `step` and all subsequent steps.

    Used by `train_vos.py` to call `self_kd_handle.retire()` as soon as `anneal_end_frac` is
    passed (when `min_weight <= 0.0` and `total_steps` is settled), freeing `~5.8 GB`/GPU before
    late-stage `1024:16` training and final EDM2 validation.
    """
    if (not cfg.enabled) or float(cfg.min_weight) > 0.0:
        return False
    if cfg.schedule_basis == "run":
        denom = max(1, int(total_steps) - int(start_step))
        prog = float(max(0, (int(step) - 1) - int(start_step))) / float(denom)
    else:
        prog = float(max(0, int(step) - 1)) / float(max(1, int(total_steps)))
    prog = min(1.0, max(0.0, prog))
    if prog < cfg.start_frac:
        return False
    a_end = float(cfg.anneal_end_frac)
    if cfg.anneal_mode == "constant":
        return bool(prog > a_end)
    return bool(prog >= a_end)


def _bt_valid_bool(v: torch.Tensor | None, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    if v is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    f = v.to(device=device, dtype=torch.float32).reshape(shape)
    return torch.isfinite(f) & (f > 0.5)


def compute_self_kd_loss(
    student_mask_logits: torch.Tensor,
    teacher_mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    cfg: SelfKDConfig,
    student_occ_logits: torch.Tensor | None = None,
    teacher_occ_logits: torch.Tensor | None = None,
    student_feat: torch.Tensor | None = None,
    teacher_feat: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    supervise_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    unknown_void_frames: Any = None,
    sample_weights: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    sync_ddp_denoms: bool = True,
    world_size: int | None = None,
    den_global: torch.Tensor | None = None,
    den_floor: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute GT-gated FP32/FP64 Self-KD loss (``mask_kd + occ_kd + optional feat_kd``).

    Returns ``(total_unscaled_kd_loss, metrics_dict)`` where callers multiply by annealed
    ``eff_kd_weight`` before adding to the student loss. All metrics are detached device tensors
    (zero ``.item()`` syncs).
    """
    dev = student_mask_logits.device
    s_mask_5d = student_mask_logits.unsqueeze(2) if student_mask_logits.ndim == 4 else student_mask_logits
    t_mask_5d = teacher_mask_logits.detach()
    t_mask_5d = t_mask_5d.unsqueeze(2) if t_mask_5d.ndim == 4 else t_mask_5d
    y_5d = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks

    B, T, K, H, W = (int(x) for x in s_mask_5d.shape)
    for name, mask in (("teacher", t_mask_5d), ("target", y_5d)):
        if mask.ndim != 5 or mask.shape[:3] != (B, T, K):
            raise ValueError(f"Self-KD {name} mask must match (B, T, K)={(B, T, K)}, got {tuple(mask.shape)}")

    with torch.autocast(device_type=dev.type, enabled=False):
        anchor = nan_safe_zero_anchor(s_mask_5d).to(torch.float64)
        if student_occ_logits is not None and cfg.occ_weight > 0.0:
            anchor = anchor + nan_safe_zero_anchor(student_occ_logits).to(torch.float64)
        if student_feat is not None and cfg.feat_weight > 0.0:
            anchor = anchor + nan_safe_zero_anchor(student_feat).to(torch.float64)

        zero_f64 = torch.zeros((), device=dev, dtype=torch.float64)
        if T <= 1:
            # Still execute unconditional collective on rank parity if sync_ddp_denoms is active.
            local_dens = torch.zeros(3, device=dev, dtype=torch.float64)
            if (
                den_global is None
                and world_size is None
                and sync_ddp_denoms
                and torch.is_grad_enabled()
                and dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            ):
                dist.all_reduce(local_dens)
            z32 = anchor.to(torch.float32)
            z0 = torch.zeros((), device=dev, dtype=torch.float32)
            return z32, {
                "kd_total": z32.detach(),
                "kd_mask": z0,
                "kd_occ": z0,
                "kd_feat": z0,
                "kd_mask_gate_frac": z0,
                "kd_occ_gate_frac": z0,
                "kd_denoms": local_dens.detach(),
            }

        # Slice strictly to t >= 1 (prompt frame t = 0 is ALWAYS excluded from KD).
        s_sub = s_mask_5d[:, 1:]  # (B, T-1, K, H, W)
        t_sub_raw = t_mask_5d[:, 1:]
        y_sub = y_5d[:, 1:]
        T1 = T - 1

        if t_sub_raw.shape[-2:] != (H, W):
            t_sub_f = F.interpolate(
                t_sub_raw.float().reshape(B * T1 * K, 1, t_sub_raw.shape[-2], t_sub_raw.shape[-1]),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            ).reshape(B, T1, K, H, W)
        else:
            t_sub_f = t_sub_raw.float()

        with torch.no_grad():
            y_f = y_sub.float()
            if y_f.shape[-2:] != (H, W):
                y_f = F.interpolate(
                    y_f.reshape(B * T1 * K, 1, y_f.shape[-2], y_f.shape[-1]),
                    size=(H, W),
                    mode="nearest",
                ).reshape(B, T1, K, H, W)
            pix_ok = torch.isfinite(y_f) & (y_f >= -0.5) & (y_f <= 1.5)
            if ignore_pixel_mask is not None:
                ig = ignore_pixel_mask.float()
                ig = ig if ig.ndim == 5 else ig.unsqueeze(2)
                ig_sub = ig[:, 1:]
                if ig_sub.shape[-2:] != (H, W):
                    ig_c = int(ig_sub.shape[2])
                    ig_sub = F.interpolate(
                        ig_sub.reshape(B * T1 * ig_c, 1, ig_sub.shape[-2], ig_sub.shape[-1]),
                        size=(H, W),
                        mode="nearest",
                    ).reshape(B, T1, ig_c, H, W)
                pix_ok = pix_ok & torch.isfinite(ig_sub) & (ig_sub <= 0.5)

            y_bin = (pix_ok & (y_f > 0.5)).float()
            gt_vis = (pix_ok & (y_f > 0.5)).flatten(3).any(dim=-1)  # (B, T-1, K)
            all_pix_ok = pix_ok.flatten(3).all(dim=-1)
            not_void_unknown = gt_vis | all_pix_ok

            vf_ok = _bt_valid_bool(valid_frame_mask, (B, T), dev)[:, 1:]
            sf_ok = _bt_valid_bool(supervise_frame_mask, (B, T), dev)[:, 1:]
            frame_ok = (vf_ok & sf_ok).unsqueeze(-1).expand(B, T1, K)

            uv_flags = unknown_void_to_flags(unknown_void_frames, B, T, dev)
            if uv_flags is not None:
                uv_f = uv_flags.to(device=dev, dtype=torch.float32).reshape(B, T)[:, 1:]
                uv_bad = (~torch.isfinite(uv_f)) | (uv_f > 0.5)
                frame_ok = frame_ok & (~uv_bad).unsqueeze(-1)

            vo_ok = _bt_valid_bool(valid_objects, (B, K), dev).unsqueeze(1)
            frame_ok = frame_ok & vo_ok

            if sample_weights is not None:
                sw_in = sample_weights.to(device=dev, dtype=torch.float64)
                sw_clean = torch.where(torch.isfinite(sw_in) & (sw_in > 0.0), sw_in, torch.zeros_like(sw_in))
                sw_btk = (
                    sw_clean.reshape(B, 1, 1).expand(B, T1, K)
                    if sw_clean.numel() == B
                    else sw_clean.reshape(B, 1, K).expand(B, T1, K)
                )
            else:
                sw_btk = torch.ones((B, T1, K), device=dev, dtype=torch.float64)
            frame_ok = frame_ok & (sw_btk > 0.0)

            # Teacher mask probability & soft IoU / fg-area agreement metrics (strictly no_grad).
            # [P2-4] Require 100% finite teacher coverage over valid pixels AND keep all valid GT pixels in
            # the IoU union so nonfinite teacher pixels can never erase GT foreground or slip past absent gates.
            t_mask_fin = torch.isfinite(t_sub_f)
            teacher_coverage_ok = (t_mask_fin | (~pix_ok)).flatten(3).all(dim=-1)  # (B, T-1, K)
            t_mask_safe = torch.where(t_mask_fin, t_sub_f, torch.zeros_like(t_sub_f))
            p_t1 = torch.sigmoid(t_mask_safe)
            pix_ok_t = pix_ok & t_mask_fin
            p_t_v = torch.where(pix_ok_t, p_t1, torch.zeros_like(p_t1))
            y_v = torch.where(pix_ok, y_bin, torch.zeros_like(y_bin))
            inter = (p_t_v * y_v).flatten(3).sum(dim=-1, dtype=torch.float64)
            union = (p_t_v + y_v - p_t_v * y_v).flatten(3).sum(dim=-1, dtype=torch.float64)
            iou_t = (inter / union.clamp_min(1e-6)).float()

            n_pix_ok_t = pix_ok_t.flatten(3).sum(dim=-1, dtype=torch.float64)
            t_fg_area_frac = (
                (p_t_v > 0.5).to(torch.float64).flatten(3).sum(dim=-1) / n_pix_ok_t.clamp_min(1.0)
            ).float()

            # Teacher occlusion agreement gates (Carbon #1700 + P2-4 teacher_coverage_ok).
            has_occ = (student_occ_logits is not None) and (teacher_occ_logits is not None)
            if teacher_occ_logits is not None:
                t_occ_sub = teacher_occ_logits.detach().float().reshape(B, T, K)[:, 1:]
                t_occ_fin = torch.isfinite(t_occ_sub)
                t_occ_safe = torch.where(t_occ_fin, t_occ_sub, torch.zeros_like(t_occ_sub))
                p_occ_t1 = torch.sigmoid(t_occ_safe)
                occ_t_agrees_vis = t_occ_fin & (p_occ_t1 >= float(cfg.occ_vis_min))
                occ_t_agrees_abs = (
                    t_occ_fin
                    & teacher_coverage_ok
                    & (n_pix_ok_t > 0.0)
                    & (p_occ_t1 <= float(cfg.occ_abs_max))
                    & (t_fg_area_frac < float(cfg.abs_fg_area_max))
                )
            else:
                t_occ_safe = None
                occ_t_agrees_vis = torch.ones((B, T1, K), dtype=torch.bool, device=dev)
                occ_t_agrees_abs = torch.zeros((B, T1, K), dtype=torch.bool, device=dev)

            # Frame gate for mask_kd & feat_kd: GT-visible ONLY, smooth IoU ramp, teacher occ agrees visible.
            iou_span = float(cfg.iou_ramp_hi) - float(cfg.iou_ramp_lo)
            iou_ramp = ((iou_t - float(cfg.iou_ramp_lo)) / iou_span).clamp(0.0, 1.0)
            vis_gate_mask = frame_ok & gt_vis & teacher_coverage_ok & occ_t_agrees_vis & (iou_ramp > 0.0)
            w_vis_frame = torch.where(
                vis_gate_mask,
                iou_ramp.to(torch.float64) * sw_btk,
                torch.zeros((B, T1, K), device=dev, dtype=torch.float64),
            )

            # Frame gate for occ_kd: asymmetric vis / abs GT-agreement on non-void frames.
            occ_eligible = frame_ok & not_void_unknown
            occ_vis_pass = occ_eligible & gt_vis & occ_t_agrees_vis
            occ_abs_pass = occ_eligible & (~gt_vis) & occ_t_agrees_abs
            occ_gate_mask = occ_vis_pass | occ_abs_pass
            w_occ_frame = torch.where(
                occ_gate_mask,
                sw_btk,
                torch.zeros((B, T1, K), device=dev, dtype=torch.float64),
            )

            vis_elig_cnt = (frame_ok & gt_vis).to(torch.float64).sum()
            vis_acc_cnt = vis_gate_mask.to(torch.float64).sum()
            abs_elig_cnt = (occ_eligible & (~gt_vis)).to(torch.float64).sum()
            abs_acc_cnt = occ_abs_pass.to(torch.float64).sum()
            occ_elig_cnt = occ_eligible.to(torch.float64).sum()
            teacher_nonfin_cnt = (frame_ok & (~teacher_coverage_ok)).to(torch.float64).sum()
            mask_gate_frac = (vis_acc_cnt / vis_elig_cnt.clamp_min(1.0)).to(torch.float32)
            occ_gate_frac = (occ_gate_mask.to(torch.float64).sum() / occ_elig_cnt.clamp_min(1.0)).to(torch.float32)

        # ---- Term 1: GT-Gated Band-Balanced Soft Mask Logit KL ----
        mask_num = zero_f64
        mask_den = zero_f64
        if cfg.mask_weight > 0.0:
            z_s_all = s_sub.float()
            with torch.no_grad():
                c_agree = y_bin * p_t1 + (1.0 - y_bin) * (1.0 - p_t1)
                pix_gate = (
                    pix_ok_t
                    & torch.isfinite(z_s_all.detach())
                    & (c_agree >= float(cfg.pix_agree_min))
                    & vis_gate_mask[:, :, :, None, None]
                )
                roi_mask = pix_gate & (
                    (y_bin > 0.5)
                    | ((p_t1 > float(cfg.roi_unc_lo)) & (p_t1 < float(cfg.roi_unc_hi)))
                )
                bg_mask = pix_gate & (~roi_mask)
                n_roi = roi_mask.flatten(3).sum(dim=-1, dtype=torch.float64)
                n_bg = bg_mask.flatten(3).sum(dim=-1, dtype=torch.float64)
                n_tot = n_roi + n_bg
                has_roi = n_roi > 0.0
                has_bg = n_bg > 0.0
                has_any_pix = n_tot > 0.0

                T_m = float(cfg.temp)
                inv_T_m = 1.0 / T_m
                z_t_T = t_mask_safe * inv_T_m
                p_t_T = torch.sigmoid(z_t_T)
                h_t = F.binary_cross_entropy_with_logits(z_t_T, p_t_T, reduction="none")

            z_s_safe = torch.where(pix_gate, z_s_all, torch.zeros_like(z_s_all))
            bce_s = F.binary_cross_entropy_with_logits(z_s_safe * inv_T_m, p_t_T, reduction="none")
            kl_pix = (T_m * T_m) * (bce_s - h_t)

            if cfg.band_balance:
                kl_roi = (
                    torch.where(roi_mask, kl_pix, torch.zeros_like(kl_pix))
                    .flatten(3)
                    .sum(dim=-1, dtype=torch.float64)
                    / n_roi.clamp_min(1.0)
                )
                kl_bg = (
                    torch.where(bg_mask, kl_pix, torch.zeros_like(kl_pix))
                    .flatten(3)
                    .sum(dim=-1, dtype=torch.float64)
                    / n_bg.clamp_min(1.0)
                )
                kl_frame = torch.where(
                    has_roi & has_bg,
                    0.5 * (kl_roi + kl_bg),
                    torch.where(has_roi, kl_roi, torch.where(has_bg, kl_bg, torch.zeros_like(kl_roi))),
                )
            else:
                kl_frame = (
                    torch.where(pix_gate, kl_pix, torch.zeros_like(kl_pix))
                    .flatten(3)
                    .sum(dim=-1, dtype=torch.float64)
                    / n_tot.clamp_min(1.0)
                )
            w_mask_eff = torch.where(has_any_pix, w_vis_frame, torch.zeros_like(w_vis_frame))
            mask_num = (kl_frame * w_mask_eff).sum()
            mask_den = w_mask_eff.sum()

        # ---- Term 2: Asymmetric GT-Gated Calibrated Occlusion KL ----
        occ_num = zero_f64
        occ_den = zero_f64
        occ_acc_cnt = occ_gate_mask.to(torch.float64).sum()
        abs_occ_down_cnt = zero_f64
        abs_occ_up_suppressed_cnt = zero_f64
        if cfg.occ_weight > 0.0 and has_occ and t_occ_safe is not None:
            assert student_occ_logits is not None
            T_o = float(cfg.occ_temp)
            inv_T_o = 1.0 / T_o
            with torch.no_grad():
                z_to_T = t_occ_safe * inv_T_o
                p_to_T = torch.sigmoid(z_to_T)
                h_to = F.binary_cross_entropy_with_logits(z_to_T, p_to_T, reduction="none")
            z_so_all = student_occ_logits.float().reshape(B, T, K)[:, 1:]
            z_so_det = z_so_all.detach()
            z_so_fin = torch.isfinite(z_so_det)
            occ_frame_gate = occ_gate_mask & z_so_fin
            with torch.no_grad():
                abs_fin = occ_abs_pass & z_so_fin
                abs_down = abs_fin & (z_so_det > t_occ_safe.detach())
                abs_up = abs_fin & (~abs_down)
                abs_occ_down_cnt = abs_down.to(torch.float64).sum()
                abs_occ_up_suppressed_cnt = abs_up.to(torch.float64).sum()
            # [CF-3] One-sided absent occ_kd: on GT-absent frames (`~gt_vis`), only penalize student when
            # `z_so_all > t_occ_safe` (strictly downward push; NEVER pull a sharper student UP toward teacher!).
            if bool(cfg.occ_absent_one_sided):
                occ_term_gate = occ_frame_gate & (gt_vis | (z_so_det > t_occ_safe.detach()))
            else:
                occ_term_gate = occ_frame_gate
            occ_acc_cnt = occ_term_gate.to(torch.float64).sum()
            occ_gate_frac = (occ_acc_cnt / occ_elig_cnt.clamp_min(1.0)).to(torch.float32)
            z_so_safe = torch.where(occ_term_gate, z_so_all, torch.zeros_like(z_so_all))
            bce_so = F.binary_cross_entropy_with_logits(z_so_safe * inv_T_o, p_to_T, reduction="none")
            kl_occ = (T_o * T_o) * (bce_so - h_to)
            w_occ_eff = torch.where(occ_term_gate, w_occ_frame, torch.zeros_like(w_occ_frame))
            occ_num = (
                torch.where(occ_term_gate, kl_occ.to(torch.float64), torch.zeros_like(w_occ_frame))
                * w_occ_eff
            ).sum()
            occ_den = w_occ_eff.sum()

        # ---- Term 3: Optional Bottleneck Feature Cosine KD (taps[-1]) ----
        feat_num = zero_f64
        feat_den = zero_f64
        if cfg.feat_weight > 0.0 and student_feat is not None and teacher_feat is not None:
            if student_feat.shape != teacher_feat.shape:
                raise ValueError(
                    f"Self-KD feat shape mismatch: student={tuple(student_feat.shape)} vs "
                    f"teacher={tuple(teacher_feat.shape)}"
                )
            hs = student_feat[:, 1:].float()  # (B, T-1, Hp, Wp, D)
            ht = teacher_feat[:, 1:].detach().float()
            w_feat_bt = w_vis_frame.sum(dim=-1) / vo_ok.sum(dim=-1).clamp_min(1)  # (B, T-1) FP64
            with torch.no_grad():
                ht_fin = torch.isfinite(ht).all(dim=-1)  # (B, T-1, Hp, Wp)
                tok_ok = (w_feat_bt > 0.0)[:, :, None, None] & ht_fin
                ht_safe = torch.where(tok_ok.unsqueeze(-1), ht, torch.zeros_like(ht))
                ht_nsq = ht_safe.square().sum(dim=-1, keepdim=True)
                ht_nz = tok_ok & torch.isfinite(ht_nsq).squeeze(-1) & (ht_nsq.squeeze(-1) > 1e-8)
                ht_clean = torch.where(ht_nz.unsqueeze(-1), ht_safe, torch.zeros_like(ht_safe))
                ht_nsq_clean = torch.where(ht_nz.unsqueeze(-1), ht_nsq.clamp_min(1e-8), torch.ones_like(ht_nsq))
                ht_n = torch.where(
                    ht_nz.unsqueeze(-1),
                    ht_clean * torch.rsqrt(ht_nsq_clean),
                    torch.zeros_like(ht_clean),
                )
            hs_ok = ht_nz & torch.isfinite(hs.detach()).all(dim=-1)
            hs_safe = torch.where(hs_ok.unsqueeze(-1), hs, torch.zeros_like(hs))
            hs_nsq = hs_safe.square().sum(dim=-1, keepdim=True)
            hs_ok2 = hs_ok & torch.isfinite(hs_nsq.detach()).squeeze(-1)
            both_nz = hs_ok2 & (hs_nsq.detach().squeeze(-1) > 1e-8)
            hs_clean = torch.where(both_nz.unsqueeze(-1), hs_safe, torch.zeros_like(hs_safe))
            hs_nsq_clean = torch.where(both_nz.unsqueeze(-1), hs_nsq.clamp_min(1e-8), torch.ones_like(hs_nsq))
            hs_n = torch.where(
                both_nz.unsqueeze(-1),
                hs_clean * torch.rsqrt(hs_nsq_clean),
                torch.zeros_like(hs_clean),
            )
            cos_err = torch.where(
                both_nz,
                1.0 - (hs_n * ht_n).sum(dim=-1),
                torch.zeros_like(ht_nz, dtype=torch.float32),
            )
            n_tok = both_nz.flatten(2).sum(dim=-1, dtype=torch.float64)
            has_tok = n_tok > 0.0
            w_feat_eff = torch.where(has_tok, w_feat_bt, torch.zeros_like(w_feat_bt))
            feat_frame = cos_err.flatten(2).sum(dim=-1, dtype=torch.float64) / n_tok.clamp_min(1.0)
            feat_num = (feat_frame * w_feat_eff).sum()
            feat_den = w_feat_eff.sum()

        # ---- Single Unconditional Batched DDP Denominator Sync (Astra #1699 Catch #2) ----
        local_dens = torch.stack([mask_den.detach(), occ_den.detach(), feat_den.detach()])
        if den_global is not None:
            global_dens = den_global.to(device=dev, dtype=torch.float64).detach().reshape(3)
            ws = int(world_size or 1)
        elif world_size is not None:
            if int(world_size) != 1:
                raise ValueError(
                    "compute_self_kd_loss: world_size > 1 requires den_global (or initialized dist process group)"
                )
            global_dens, ws = local_dens, 1
        elif (
            sync_ddp_denoms
            and torch.is_grad_enabled()
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            ws = dist.get_world_size()
            global_dens = local_dens.clone()
            dist.all_reduce(global_dens)
        else:
            global_dens, ws = local_dens, 1

        floor_f = float(den_floor)
        ws_f = float(ws)

        def _norm_term(num_t: torch.Tensor, g_den: torch.Tensor) -> torch.Tensor:
            eff_den = g_den.clamp_min(floor_f) / ws_f
            return torch.where(g_den > 0.0, num_t / eff_den, anchor)

        loss_mask = _norm_term(mask_num, global_dens[0]) if cfg.mask_weight > 0.0 else anchor
        loss_occ = _norm_term(occ_num, global_dens[1]) if (cfg.occ_weight > 0.0 and has_occ) else anchor
        loss_feat = (
            _norm_term(feat_num, global_dens[2])
            if (cfg.feat_weight > 0.0 and student_feat is not None and teacher_feat is not None)
            else anchor
        )

        total_f64 = (
            float(cfg.mask_weight) * loss_mask
            + float(cfg.occ_weight) * loss_occ
            + float(cfg.feat_weight) * loss_feat
            + anchor
        )
        total_f32 = total_f64.to(dtype=torch.float32)

        raw_counts = torch.stack(
            [
                vis_elig_cnt.detach(),
                vis_acc_cnt.detach(),
                abs_elig_cnt.detach(),
                abs_acc_cnt.detach(),
                occ_elig_cnt.detach(),
                occ_acc_cnt.detach(),
                teacher_nonfin_cnt.detach(),
                abs_occ_down_cnt.detach(),
                abs_occ_up_suppressed_cnt.detach(),
            ]
        )
        metrics = {
            "kd_total": total_f32.detach(),
            "kd_mask": loss_mask.detach().to(torch.float32),
            "kd_occ": loss_occ.detach().to(torch.float32),
            "kd_feat": loss_feat.detach().to(torch.float32),
            "kd_mask_gate_frac": mask_gate_frac.detach(),
            "kd_occ_gate_frac": occ_gate_frac.detach(),
            "kd_denoms": global_dens.detach(),
            "kd_raw_counts": raw_counts,
            "kd_vis_elig_cnt": vis_elig_cnt.detach(),
            "kd_vis_acc_cnt": vis_acc_cnt.detach(),
            "kd_abs_elig_cnt": abs_elig_cnt.detach(),
            "kd_abs_acc_cnt": abs_acc_cnt.detach(),
            "kd_occ_elig_cnt": occ_elig_cnt.detach(),
            "kd_occ_acc_cnt": occ_acc_cnt.detach(),
            "kd_teacher_nonfinite_cnt": teacher_nonfin_cnt.detach(),
            "kd_abs_occ_downward_cnt": abs_occ_down_cnt.detach(),
            "kd_abs_occ_upward_suppressed_cnt": abs_occ_up_suppressed_cnt.detach(),
        }
        return total_f32, metrics


class SelfKDTelemetryAccumulator:
    """[P2-5] Cadence-unaliased raw-count Self-KD telemetry window with single-collective DDP reduction.

    Accumulates raw microbatch frame counts (`vis_elig`, `vis_acc`, `abs_elig`, `abs_acc`, `occ_elig`,
    `occ_acc`, `teacher_nonfinite`, `abs_occ_downward`, `abs_occ_upward_suppressed`) plus step/call counts
    across the full logging window instead of averaging cadence-aliased per-microbatch ratios.
    """

    _N_RAW = 9

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self._counts = torch.zeros((self._N_RAW,), dtype=torch.float64, device=self.device)
        self.teacher_calls: int = 0
        self.kd_enabled_steps: int = 0
        self.total_steps: int = 0

    def record_step(self, *, kd_enabled: bool) -> None:
        self.total_steps += 1
        if kd_enabled:
            self.kd_enabled_steps += 1

    def record_microbatch(self, metrics: Mapping[str, torch.Tensor]) -> None:
        self.teacher_calls += 1
        rc = metrics.get("kd_raw_counts")
        if rc is not None:
            if rc.device != self._counts.device:
                self._counts = self._counts.to(device=rc.device)
                self.device = rc.device
            self._counts.add_(rc.detach().to(device=self._counts.device, dtype=torch.float64).reshape(self._N_RAW))

    def finalize_and_reset(self, *, sync_ddp: bool = False, group: Any = None) -> dict[str, float]:
        vec = self._counts.clone()
        if (
            sync_ddp
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(group) > 1
        ):
            dist.all_reduce(vec, group=group)
        vals = vec.detach().to(device="cpu", dtype=torch.float64).tolist()
        vis_e, vis_a, abs_e, abs_a, occ_e, occ_a, nonfin, abs_dn, abs_up = vals
        out = {
            "kd_total_steps": float(self.total_steps),
            "kd_enabled_steps": float(self.kd_enabled_steps),
            "kd_teacher_calls": float(self.teacher_calls),
            "kd_vis_elig_cnt": float(vis_e),
            "kd_vis_acc_cnt": float(vis_a),
            "kd_abs_elig_cnt": float(abs_e),
            "kd_abs_acc_cnt": float(abs_a),
            "kd_occ_elig_cnt": float(occ_e),
            "kd_occ_acc_cnt": float(occ_a),
            "kd_teacher_nonfinite_cnt": float(nonfin),
            "kd_abs_occ_downward_cnt": float(abs_dn),
            "kd_abs_occ_upward_suppressed_cnt": float(abs_up),
            "kd_global_mask_gate_frac": float(vis_a / vis_e) if vis_e > 0.0 else 0.0,
            "kd_global_abs_gate_frac": float(abs_a / abs_e) if abs_e > 0.0 else 0.0,
            "kd_global_occ_gate_frac": float(occ_a / occ_e) if occ_e > 0.0 else 0.0,
        }
        self._counts.zero_()
        self.teacher_calls = 0
        self.kd_enabled_steps = 0
        self.total_steps = 0
        return out


def add_self_kd_cli_args(parser: Any) -> None:
    """Register WS3 Cleanroom Born-Again Self-KD CLI arguments on ``train_vos.py`` parser (all default OFF)."""
    g = parser.add_argument_group("WS3 Cleanroom Born-Again Self-KD (default OFF)")
    g.add_argument(
        "--self-kd-weight",
        type=float,
        default=0.0,
        help="WS3: Master Born-Again Self-KD loss weight (default: 0.0 = OFF, zero teacher allocation/compute)",
    )
    g.add_argument(
        "--self-kd-teacher-ckpt",
        type=str,
        default="",
        help=(
            "WS3: Path (or comma-separated paths for FP64 soup) to 100%% Cleanroom Zero-SAM Walnut checkpoint(s) "
            "(e.g. A5_1024, A6_1024_native_v205)"
        ),
    )
    g.add_argument(
        "--self-kd-teacher-soup-weights",
        type=str,
        default="",
        help="WS3: Optional comma-separated weights for multi-ckpt teacher soup (empty = uniform)",
    )
    g.add_argument(
        "--self-kd-teacher-which",
        type=str,
        default="ema",
        choices=["ema", "raw"],
        help="WS3: State dict key to load from teacher checkpoint(s) (default: ema)",
    )
    g.add_argument(
        "--self-kd-teacher-dtype",
        type=str,
        default="fp32",
        choices=["fp32", "bf16"],
        help="WS3: Frozen teacher weight storage dtype (default: fp32 under bf16 autocast for eval_vos_streaming parity)",
    )
    g.add_argument(
        "--self-kd-teacher-fp8-sdpa",
        action="store_true",
        default=None,
        help="WS3: Request cuDNN FP8 SDPA on supported frozen CUDA teacher shapes (default: inherit --fp8-sdpa)",
    )
    g.add_argument(
        "--no-self-kd-teacher-fp8-sdpa",
        dest="self_kd_teacher_fp8_sdpa",
        action="store_false",
        help="WS3: Force-disable cuDNN FP8 SDPA on frozen teacher",
    )
    g.add_argument("--self-kd-temp", type=float, default=2.0, help="WS3: Soft mask logit KD temperature (default: 2.0)")
    g.add_argument("--self-kd-occ-temp", type=float, default=1.5, help="WS3: Occlusion logit KD temperature (default: 1.5)")
    g.add_argument("--self-kd-mask-weight", type=float, default=1.0, help="WS3: Relative mask_kd multiplier (default: 1.0)")
    g.add_argument("--self-kd-occ-weight", type=float, default=0.5, help="WS3: Relative occ_kd multiplier (default: 0.5)")
    g.add_argument(
        "--self-kd-feat-weight",
        type=float,
        default=0.0,
        help="WS3: Optional relative bottleneck taps[-1] cosine KD multiplier (default: 0.0 = OFF)",
    )
    g.add_argument("--self-kd-start-frac", type=float, default=0.0, help="WS3: Progress fraction to activate Self-KD")
    g.add_argument(
        "--self-kd-anneal-start-frac",
        type=float,
        default=None,
        help="WS3: Progress fraction where annealing starts (default: None = --self-kd-start-frac)",
    )
    g.add_argument(
        "--self-kd-anneal-end-frac",
        type=float,
        default=0.85,
        help="WS3: Progress fraction where Self-KD reaches --self-kd-min-weight (default: 0.85; skips teacher fwd when 0)",
    )
    g.add_argument("--self-kd-min-weight", type=float, default=0.0, help="WS3: Floor Self-KD weight after annealing (default: 0.0)")
    g.add_argument(
        "--self-kd-anneal-mode",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "constant"],
        help="WS3: Self-KD annealing curve (default: cosine)",
    )
    g.add_argument(
        "--self-kd-schedule-basis",
        type=str,
        default="global",
        choices=["global", "run"],
        help="WS3: Progress basis: global (step/total_steps) or run ((step-start_step)/(total_steps-start_step) for forks)",
    )
    g.add_argument(
        "--self-kd-min-hw",
        type=int,
        default=0,
        help="WS3: Skip Self-KD below this spatial resolution (e.g. 512 to skip 256/384 warmup; default: 0)",
    )
    g.add_argument(
        "--self-kd-every-n",
        type=int,
        default=1,
        help="WS3: Run Self-KD every N optimizer steps (step-level rank-synced cadence; default: 1)",
    )
    g.add_argument("--self-kd-roi-unc-lo", type=float, default=0.15, help="Lower bound of teacher uncertainty band")
    g.add_argument("--self-kd-roi-unc-hi", type=float, default=0.85, help="Upper bound of teacher uncertainty band")
    g.add_argument("--self-kd-iou-ramp-lo", type=float, default=0.35, help="WS3: Lower teacher soft-IoU ramp cutoff (default: 0.35)")
    g.add_argument("--self-kd-iou-ramp-hi", type=float, default=0.70, help="WS3: Upper teacher soft-IoU ramp cutoff (default: 0.70)")
    g.add_argument("--self-kd-pix-agree-min", type=float, default=0.25, help="WS3: Minimum pixel GT-agreement prob (default: 0.25)")
    g.add_argument("--self-kd-occ-vis-min", type=float, default=0.50, help="WS3: Min teacher occ prob on GT-visible frames (default: 0.50)")
    g.add_argument("--self-kd-occ-abs-max", type=float, default=0.12, help="WS3: Max teacher occ prob on GT-absent frames (default: 0.12)")
    g.add_argument(
        "--self-kd-occ-absent-one-sided",
        action="store_true",
        default=True,
        help="WS3 [CF-3]: One-sided downward-only absent occ_kd (never pulls sharper student UP toward teacher; default: True)",
    )
    g.add_argument(
        "--no-self-kd-occ-absent-one-sided",
        dest="self_kd_occ_absent_one_sided",
        action="store_false",
        help="WS3: Disable one-sided absent occ_kd (restore legacy two-sided absent occ KL)",
    )
    g.add_argument(
        "--self-kd-abs-fg-area-max",
        type=float,
        default=0.002,
        help="WS3: Max teacher FG mask area frac on GT-absent frames for occ_kd split-brain guard (default: 0.002)",
    )
    g.add_argument(
        "--self-kd-band-balance",
        action="store_true",
        default=True,
        help="WS3: 50/50 band-balanced mask_kd between active ROI and far-BG (default: True)",
    )
    g.add_argument(
        "--no-self-kd-band-balance",
        dest="self_kd_band_balance",
        action="store_false",
        help="WS3: Disable 50/50 ROI/BG band balancing (use uniform valid-pixel mean)",
    )


__all__ = [
    "SelfKDConfig",
    "SelfKDTeacherHandle",
    "SelfKDTelemetryAccumulator",
    "add_self_kd_cli_args",
    "compute_self_kd_loss",
    "compute_self_kd_weight",
    "load_self_kd_teacher",
    "validate_cleanroom_source",
    "validate_cleanroom_teacher_source",
]
