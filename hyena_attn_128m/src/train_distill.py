"""Fixed-Wall-Clock Synchronized DDP Video Distillation Trainer (`src.train_distill`).

Features:
- Strictly `/home`-only caches (`DISTILL_VOS_ENV_ROOT`, per-rank `_r{LOCAL_RANK}` Triton &
  Inductor dirs, shared Blackwell `CUDA_CACHE_PATH`, `TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS=ATEN`,
  explicit rejection of `/tmp`, `/var/tmp`, `/scratch`, and `cuda-13.5`).
- Video-native end-to-end clip training (`T >= 4` enforced from step 0 across all stages).
- Synchronized DDP wall-clock budget (`--time-budget-sec`): rank 0 broadcasts elapsed pure
  training seconds, stop flag, and periodic val/save triggers so ALL ranks stop on the exact
  same step with zero NCCL deadlock, finish full cosine LR decay cleanly at budget end, and
  report BOTH pure training time AND total wall-clock time including compile warmup.
- Modular Distillation Loss Suite (`HardVOSLoss` + `MultiScaleFeatureKDLoss` w/ learnable
  projectors kept outside student weights + `MaskLogitKDLoss` + `SpatialAffinityKDLoss`).
- Parallel Multi-EMA Shadow Tracking (Karras EDM2 Power-EMA + standard warmup EMA) scored
  simultaneously at validation checkpoints on uncompiled `raw_model`.
- Full 4-dataset final evaluation (DAVIS-17, MOSE-dev, YTVOS-19-dev, AutoLabel-val) via LPT
  DDP sharding and 0-pixel-diff GPU `F.conv2d` contour-F metrics.
- Full systems optimization stack: fused AdamW, `channels_last`, DDP bucket/view/static_graph/
  `no_sync`, `torch.compile` (`default`, `max-autotune-no-cudagraphs`, `reduce-overhead`) for
  student and teacher independently, zero-recompile counter tracking, and 60-min NCCL timeout.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import dataclasses
import datetime
import gc
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import yaml

from src.data.vos_dataset import DistributedWeightedSampler, parse_source_weights
from src.losses import DistillVOSLoss, FeatureProjectorBank, ScaleFeatureProjector
from src.losses.consistency import (
    EMATeacherRefresher,
    TemporalConsistencyLoss,
    build_sample_mask,
    consistency_ramp,
    hflip_last_dim,
    parse_consistency_teacher,
)
from src.optim.ema import EMAConfig, MultiEMATracker, build_multi_ema_from_config
from src.optim.eval_utils import (
    evaluate_manifest_distill,
    evaluate_multi_ema_manifest,
    get_vos_dataset_classes,
    parse_eval_tta_scales,
)
from src.optim.model_soup import select_diverse_ema_soup_shadows
from src.optim.selection_proxy import (
    SELECT_METRICS,
    combine_selection_scores,
    resolve_selection_weights,
)
from src.optim.muon import CautiousAdamW, build_muon_optimizer, resolve_new_module_param_ids
from src.security import safe_torch_load

_FORBIDDEN_PREFIXES = ("/tmp", "/var/tmp", "/scratch")
# Opt-in Wave-22 `aug-lab` 4-pillar video augmentation suite (data.* == ctor kwarg == --kebab-case CLI)
WAVE22_AUG_PROB_KEYS: Tuple[str, ...] = (
    "camera_affine_prob",
    "copy_paste_prob",
    "video_photo_aug_prob",
    "grayscale_prob",
    "temporal_color_drift_prob",
    "video_degrade_prob",
    "var_stride_prob",
    "prompt_mask_jitter_prob",
)
WAVE22_AUG_FLOAT_KNOBS: Tuple[str, ...] = (
    "camera_affine_max_deg",
    "camera_affine_max_shear",
    "camera_affine_pan_frac",
    "camera_affine_zoom_drift",
    "camera_affine_roll_drift_deg",
    "copy_paste_distractor_prob",
    "copy_paste_occlude_prob",
)
WAVE22_AUG_INT_KNOBS: Tuple[str, ...] = ("copy_paste_feather_px", "var_stride_max_jump", "prompt_mask_jitter_max_radius")
WAVE22_AUG_PAIR_KNOBS: Tuple[str, ...] = ("camera_affine_aspect_range", "copy_paste_scale_range")
# Opt-in Wave-23 `aug-lab` next-gen video augmentation suite (PLUMBING_SPEC_WAVE23.md; all defaults OFF)
WAVE23_AUG_PROB_KEYS: Tuple[str, ...] = (
    "occluder_sweep_prob",
    "copy_paste_peer_scale_prob",
    "temporal_boomerang_prob",
)


def _ensure_home_caches() -> None:
    """Enforce strictly /home-only caches, per-rank Triton/Inductor dirs, and non-13.5 CUDA."""
    env_root = os.environ.get("DISTILL_VOS_ENV_ROOT", "/home/catid/distill_vos_env")
    for bad in _FORBIDDEN_PREFIXES:
        if env_root == bad or env_root.startswith(bad + "/"):
            raise ValueError(f"DISTILL_VOS_ENV_ROOT must live under /home, got {env_root!r}")

    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or ""
    if "13.5" in cuda_home:
        raise ValueError(f"CUDA 13.5 is forbidden due to cuDNN NVRTC CCCL regression: {cuda_home!r}")

    local_rank = os.environ.get("LOCAL_RANK", "0")
    defaults = {
        "DISTILL_VOS_ENV_ROOT": env_root,
        "TMPDIR": f"{env_root}/tmp",
        "TEMP": f"{env_root}/tmp",
        "TMP": f"{env_root}/tmp",
        "XDG_CACHE_HOME": f"{env_root}/cache",
        "HF_HOME": f"{env_root}/cache/hf",
        "TORCH_HOME": f"{env_root}/cache/torch",
        "TRITON_CACHE_DIR": f"{env_root}/cache/triton_r{local_rank}",
        "TORCHINDUCTOR_CACHE_DIR": f"{env_root}/cache/inductor_r{local_rank}",
        "CUDA_CACHE_PATH": "/home/catid/multidim_env/cache/nv_compute",
        "TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS": "ATEN",
    }
    for k, v in defaults.items():
        cur = os.environ.get(k, "")
        if not cur or any(cur == bad or cur.startswith(bad + "/") for bad in _FORBIDDEN_PREFIXES):
            os.environ[k] = v
        elif k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR") and "LOCAL_RANK" in os.environ:
            if not cur.endswith(f"_r{local_rank}"):
                os.environ[k] = f"{cur}_r{local_rank}"
        if k != "TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS":
            Path(os.environ[k]).mkdir(parents=True, exist_ok=True)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def _atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _load_yaml_with_base(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_ref = cfg.pop("base_config", None)
    if base_ref:
        base_path = (config_path.parent / base_ref).resolve()
        base_cfg = _load_yaml_with_base(base_path)
        return _deep_merge(base_cfg, cfg)
    return cfg


def _get_dynamo_frame_count() -> int:
    try:
        import torch._dynamo.utils as dynamo_utils

        return int(dynamo_utils.counters["frames"]["total"])
    except Exception:
        return 0


def _clean_state_dict(sd: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k.replace("_orig_mod.", "").replace("module.", ""): v.detach().cpu()
        for k, v in sd.items()
    }


def _parse_bool_arg(val: str) -> bool:
    """Parse flexible CLI boolean flag values (`true|false|1|0|yes|no`)."""
    s = str(val).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value (true/false/1/0), got {val!r}")


def _reconcile_aliased_state_dict(
    model: nn.Module,
    cleaned_sd: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Ensure duplicate/aliased keys (e.g. `feature_encoder.backbone.*` -> `backbone.*`)
    inherit their canonical parameter's tensor before `load_state_dict`."""
    out = dict(cleaned_sd)
    canon_name_by_id: Dict[int, str] = {}
    for name, p in model.named_parameters():
        clean_n = name.replace("_orig_mod.", "").replace("module.", "")
        canon_name_by_id[id(p)] = clean_n
    for alias_name, p in model.named_parameters(remove_duplicate=False):
        clean_a = alias_name.replace("_orig_mod.", "").replace("module.", "")
        canon_n = canon_name_by_id.get(id(p))
        if canon_n is not None and canon_n != clean_a and canon_n in out:
            out[clean_a] = out[canon_n]
    return out


def _extract_hw_from_cfg_dict(cfg_src: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(cfg_src, Mapping):
        return None
    m_src = cfg_src.get("model")
    if isinstance(m_src, Mapping) and m_src.get("ref_hw") is not None:
        raw = m_src["ref_hw"]
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            rh, rw = int(raw[0]), int(raw[1])
            if rh >= 32 and rw >= 32:
                return (rh, rw)
    d_src = cfg_src.get("data")
    if isinstance(d_src, Mapping) and d_src.get("crop_h") is not None and d_src.get("crop_w") is not None:
        rh, rw = int(d_src["crop_h"]), int(d_src["crop_w"])
        if rh >= 32 and rw >= 32:
            return (rh, rw)
    return None


def _infer_warmstart_ref_hw(
    init_ckpt: Any,
    ckpt_path: Optional[Path] = None,
) -> Optional[Tuple[int, int]]:
    """Extract source training `ref_hw` from checkpoint metadata or sibling run config/summary.

    Preserving `ref_hw` across resolution step-up warm-starts (e.g. `384x640 -> 448x768` or
    `512x896`) keeps HyenaND SIREN `omega_0` exact (`0.00e+00` Step-0 drift vs `1.09-1.67` logit shift).
    """
    if isinstance(init_ckpt, Mapping):
        raw_top = init_ckpt.get("ref_hw")
        if isinstance(raw_top, (list, tuple)) and len(raw_top) == 2:
            rh, rw = int(raw_top[0]), int(raw_top[1])
            if rh >= 32 and rw >= 32:
                return (rh, rw)
        from_cfg = _extract_hw_from_cfg_dict(init_ckpt.get("config"))
        if from_cfg is not None:
            return from_cfg

    if ckpt_path is not None:
        rc_path = ckpt_path.parent / "resolved_config.json"
        if rc_path.is_file():
            try:
                rc = json.loads(rc_path.read_text(encoding="utf-8"))
                from_rc = _extract_hw_from_cfg_dict(rc)
                if from_rc is not None:
                    return from_rc
            except Exception:
                pass
        sum_path = ckpt_path.parent / "summary.json"
        if sum_path.is_file():
            try:
                sm = json.loads(sum_path.read_text(encoding="utf-8"))
                for key in ("ref_hw", "crop_hw"):
                    raw = sm.get(key)
                    if isinstance(raw, (list, tuple)) and len(raw) == 2:
                        rh, rw = int(raw[0]), int(raw[1])
                        if rh >= 32 and rw >= 32:
                            return (rh, rw)
            except Exception:
                pass
    return None


def _load_warmstart_state_dict(
    model: nn.Module,
    ckpt_path: Path,
    *,
    strict: bool = True,
    preloaded_ckpt: Optional[Any] = None,
) -> Dict[str, Any]:
    """Load warm-start weights into `model` with aliased-key reconciliation and optional `strict=False`.

    Prefers `ema_model` -> `model` -> raw `state_dict`, clears stale static filter caches after load,
    and when `strict=False` cleanly filters shape-mismatched keys (e.g. cross-architecture warm-start
    such as `corr16 -> itercorr/mfcorr16`) while asserting `loaded_keys > 0`.
    """
    if preloaded_ckpt is not None:
        init_ckpt = preloaded_ckpt
    else:
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"--init-from checkpoint not found: {ckpt_path}")
        init_ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    if isinstance(init_ckpt, dict) and init_ckpt.get("ema_model") is not None:
        init_sd = init_ckpt["ema_model"]
        init_src = "ema_model"
    elif isinstance(init_ckpt, dict) and init_ckpt.get("model") is not None:
        init_sd = init_ckpt["model"]
        init_src = "model"
    else:
        init_sd = init_ckpt
        init_src = "state_dict"

    cleaned_sd = _reconcile_aliased_state_dict(
        model,
        {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in init_sd.items()},
    )

    if strict:
        model.load_state_dict(cleaned_sd, strict=True)
        missing_keys: List[str] = []
        unexpected_keys: List[str] = []
        shape_mismatched: List[str] = []
        loaded_keys = len(cleaned_sd)
    else:
        target_sd = model.state_dict()
        shape_mismatched = []
        filtered_sd: Dict[str, torch.Tensor] = {}
        for k, v in cleaned_sd.items():
            if k in target_sd and tuple(v.shape) != tuple(target_sd[k].shape):
                shape_mismatched.append(k)
            else:
                filtered_sd[k] = v
        incomp = model.load_state_dict(filtered_sd, strict=False)
        missing_keys = list(incomp.missing_keys)
        unexpected_keys = list(incomp.unexpected_keys)
        loaded_keys = sum(1 for k in filtered_sd if k in target_sd)
        if loaded_keys == 0:
            raise RuntimeError(
                f"--init-from {ckpt_path} with strict=False matched 0 keys in target model "
                f"(shape_mismatched={len(shape_mismatched)}, unexpected={len(unexpected_keys)})"
            )

    clear_fn = getattr(model, "clear_static_filter_cache", None)
    if callable(clear_fn):
        clear_fn()

    return {
        "path": str(ckpt_path),
        "source": init_src,
        "strict": bool(strict),
        "loaded_keys": int(loaded_keys),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "shape_mismatched_keys": shape_mismatched,
    }


def _apply_channels_last_conv2d(module: nn.Module) -> None:
    """Convert 4D Conv2d weights in-place to channels_last without touching 3D/5D/Linear params."""
    for mod in module.modules():
        if isinstance(mod, nn.Conv2d) and mod.weight.ndim == 4:
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last)


def _model_supports_carry(model: nn.Module) -> bool:
    """Return True if a student-family VOS model supports Wave-23 Chunk-Carry TBPTT kwargs."""
    base = getattr(model, "_orig_mod", model)
    if bool(getattr(base, "supports_carry_state", False)):
        return True
    for fn_name in ("forward", "forward_clip"):
        fn = getattr(base, fn_name, None)
        if callable(fn):
            try:
                params = inspect.signature(fn).parameters
                if "carry_state" in params and "return_carry" in params:
                    return True
            except (TypeError, ValueError):
                pass
    return False


def _detach_carry_state(carry: Any) -> Any:
    """Recursively detach every tensor inside an opaque Wave-23 carry_state object."""
    if carry is None:
        return None
    detach_fn = getattr(carry, "detach", None)
    if callable(detach_fn):
        return detach_fn()
    if isinstance(carry, torch.Tensor):
        return carry.detach()
    if isinstance(carry, dict):
        return {k: _detach_carry_state(v) for k, v in carry.items()}
    if isinstance(carry, tuple):
        if hasattr(carry, "_fields"):
            return type(carry)(*(_detach_carry_state(v) for v in carry))
        return tuple(_detach_carry_state(v) for v in carry)
    if isinstance(carry, list):
        return [_detach_carry_state(v) for v in carry]
    if dataclasses.is_dataclass(carry) and not isinstance(carry, type):
        return dataclasses.replace(
            carry,
            **{f.name: _detach_carry_state(getattr(carry, f.name)) for f in dataclasses.fields(carry)},
        )
    return carry


def _slice_time_dict(
    out: Optional[Mapping[str, torch.Tensor]],
    start: int,
    end: int,
    total_t: int,
) -> Optional[Dict[str, torch.Tensor]]:
    """Slice all `[B, T, ...]` tensors in a teacher output dict along dim=1 to `[start:end]`."""
    if out is None:
        return None
    sliced: Dict[str, torch.Tensor] = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 2 and int(v.shape[1]) == total_t:
            sliced[k] = v[:, start:end].contiguous()
        else:
            sliced[k] = v
    return sliced


class DistillTrainWrapper(nn.Module):
    """Wraps pure student model + training-only FeatureProjectorBank(s) into one compile/DDP unit.

    Keeping primary & auxiliary projectors in this wrapper guarantees `raw_model` remains the exact
    ~128M student with zero training-only weights polluting `EMA` shadows, `best.ckpt["model"]`, or inference.
    """

    def __init__(
        self,
        student: nn.Module,
        projectors: Optional[FeatureProjectorBank] = None,
        mem_update_stride: int = 1,
        aux_projectors: Optional[FeatureProjectorBank] = None,
        s8_projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.student = student
        self.projectors = projectors
        self.aux_projectors = aux_projectors
        self.s8_projector = s8_projector
        self.mem_update_stride = max(int(mem_update_stride), 1)
        self._has_mem_stride = "mem_update_stride" in inspect.signature(student.forward).parameters
        self._has_return_features = "return_features" in inspect.signature(student.forward).parameters
        self._has_carry_state = _model_supports_carry(student)

    def forward(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        return_features: bool = True,
        backbone_only: bool = False,
        run_projectors: Optional[bool] = None,
        carry_state: Optional[Any] = None,
        return_carry: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, torch.Tensor]]]:
        if backbone_only:
            student_out = self.student.forward_features_only(frames)
        else:
            kwargs: Dict[str, Any] = {
                "frames": frames,
                "prompt_masks": prompt_masks,
                "has_prompt": has_prompt,
                "valid_objects": valid_objects,
                "return_aux": return_aux,
            }
            if self._has_return_features:
                kwargs["return_features"] = return_features
            if self._has_mem_stride and self.mem_update_stride > 1:
                kwargs["mem_update_stride"] = self.mem_update_stride
            if carry_state is not None or return_carry:
                if not self._has_carry_state:
                    raise TypeError(
                        f"Model {type(self.student).__name__} does not support Wave-23 carry_state/return_carry"
                    )
                kwargs["carry_state"] = carry_state
                kwargs["return_carry"] = bool(return_carry)
            student_out = self.student(**kwargs)

        do_projectors = return_features if run_projectors is None else bool(run_projectors)
        projected: Optional[Dict[str, torch.Tensor]] = None
        if (
            self.projectors is not None
            or self.aux_projectors is not None
            or self.s8_projector is not None
        ):
            if do_projectors:
                projected = {}
                if self.projectors is not None:
                    projected.update(self.projectors(student_out))
                if self.aux_projectors is not None:
                    for k_aux, v_aux in self.aux_projectors(student_out).items():
                        projected[f"aux_{k_aux}"] = v_aux
                if self.s8_projector is not None and student_out.get("feat_8") is not None:
                    projected["high_res_s8"] = self.s8_projector(student_out["feat_8"])
            else:
                # Zero-cost autograd touch keeps DDP(static_graph=True) bucket hooks
                # satisfied after `teacher_stop_frac` without running projector ops.
                proj_params: List[nn.Parameter] = []
                if self.projectors is not None:
                    proj_params.extend(p for p in self.projectors.parameters() if p.requires_grad)
                if self.aux_projectors is not None:
                    proj_params.extend(p for p in self.aux_projectors.parameters() if p.requires_grad)
                if self.s8_projector is not None:
                    proj_params.extend(p for p in self.s8_projector.parameters() if p.requires_grad)
                if proj_params:
                    projected = {"_ddp_zero": sum(p.float().sum() for p in proj_params) * 0.0}
        return student_out, projected


class _ToyVideoVOSForTests(nn.Module):
    """Lightweight deterministic spatio-temporal video VOS model strictly for unit/smoke tests."""

    supports_streaming: bool = True
    supports_carry_state: bool = True
    arch_name: str = "toy_video_vos"
    student_feature_dims: Tuple[int, int, int] = (32, 64, 96)

    def __init__(self, **_: Any) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=4),
            nn.GELU(),
        )
        self.s8 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=2, stride=2), nn.GELU())
        self.s16 = nn.Sequential(nn.Conv2d(64, 96, kernel_size=2, stride=2), nn.GELU())
        # Causal 1D temporal conv along T on feat_16
        self.temp_conv = nn.Conv1d(96, 96, kernel_size=3, padding=0, groups=96)
        self.mask_enc = nn.Conv2d(1, 96, kernel_size=16, stride=16)
        self.head = nn.Conv2d(96, 1, kernel_size=1)
        self.aux_head = nn.Conv2d(64, 1, kernel_size=1)

    def forward_features_only(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, t, c, h, w = frames.shape
        x = frames.reshape(b * t, c, h, w)
        f4 = self.stem(x)
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        _, c16, h16, w16 = f16.shape
        # Causal 1D temporal mixing along T
        seq = f16.reshape(b, t, c16, h16 * w16).permute(0, 3, 2, 1).reshape(b * h16 * w16, c16, t)
        seq_pad = torch.nn.functional.pad(seq, (2, 0))
        seq_t = self.temp_conv(seq_pad) + seq
        f16_t = seq_t.reshape(b, h16 * w16, c16, t).permute(0, 3, 2, 1).reshape(b, t, c16, h16, w16)
        return {
            "feat_4": f4.reshape(b, t, 32, f4.shape[-2], f4.shape[-1]),
            "feat_8": f8.reshape(b, t, 64, f8.shape[-2], f8.shape[-1]),
            "feat_16": f16_t,
        }

    def forward(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        return_features: bool = True,
        carry_state: Optional[Mapping[str, torch.Tensor]] = None,
        return_carry: bool = False,
    ) -> Dict[str, Any]:
        b, t, _, h, w = frames.shape
        k = prompt_masks.shape[2]
        feats = self.forward_features_only(frames)
        f16 = feats["feat_16"]  # [B, T, 96, H16, W16]
        f8 = feats["feat_8"]

        obj_logits_list = []
        aux_obj_list = []
        if carry_state is not None:
            mem = carry_state["mem"].to(device=frames.device, dtype=f16.dtype)
            if tuple(mem.shape) != (b, k, 96, f16.shape[-2], f16.shape[-1]):
                raise ValueError(
                    f"carry_state['mem'] shape mismatch: got {tuple(mem.shape)}, "
                    f"expected {(b, k, 96, f16.shape[-2], f16.shape[-1])}"
                )
            seen_prev = carry_state["seen"].to(device=frames.device, dtype=torch.bool)
            if tuple(seen_prev.shape) != (b, k):
                raise ValueError(
                    f"carry_state['seen'] shape mismatch: got {tuple(seen_prev.shape)}, expected {(b, k)}"
                )
        else:
            mem = torch.zeros((b, k, 96, f16.shape[-2], f16.shape[-1]), device=frames.device, dtype=f16.dtype)
            seen_prev = None
        for ti in range(t):
            pm = prompt_masks[:, ti].reshape(b * k, 1, h, w)
            pm_emb = self.mask_enc(pm).reshape(b, k, 96, f16.shape[-2], f16.shape[-1])
            hp = has_prompt[:, ti].view(b, k, 1, 1, 1).to(dtype=f16.dtype)
            mem = mem * (1.0 - hp) + pm_emb * hp
            fused = f16[:, ti].unsqueeze(1) + 0.25 * mem
            lo16 = self.head(fused.reshape(b * k, 96, f16.shape[-2], f16.shape[-1])).reshape(b, k, f16.shape[-2], f16.shape[-1])
            lo_full = torch.nn.functional.interpolate(lo16, size=(h, w), mode="bilinear", align_corners=False)
            obj_logits_list.append(lo_full)
            if return_aux:
                a8 = self.aux_head(f8[:, ti]).expand(b, k, f8.shape[-2], f8.shape[-1]) + 0.1 * torch.nn.functional.interpolate(lo16, size=(f8.shape[-2], f8.shape[-1]), mode="bilinear", align_corners=False)
                aux_obj_list.append(a8)

        obj_logits = torch.stack(obj_logits_list, dim=1)
        from src.losses import soft_aggregate_logits

        hp_b = has_prompt.bool()
        if valid_objects is not None:
            hp_b = hp_b & valid_objects[:, None, :].bool()
        seen = hp_b.long().cumsum(dim=1) > 0
        if seen_prev is not None:
            seen = seen | seen_prev[:, None, :]
            if valid_objects is not None:
                seen = seen & valid_objects[:, None, :].bool()
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=seen)
        out: Dict[str, Any] = {"logits": logits, "obj_logits": obj_logits}
        if return_aux:
            aux_obj = torch.stack(aux_obj_list, dim=1)
            out["aux_logits_8"] = soft_aggregate_logits(aux_obj, valid_objects=valid_objects, seen_objects=seen)
        if return_features:
            out.update(feats)
        if return_carry:
            out["carry_state"] = {"mem": mem.detach(), "seen": seen[:, -1].detach()}
        return out

    @torch.no_grad()
    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        window_size: int = 8,
    ) -> torch.Tensor:
        return self.forward(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            return_aux=False,
            return_features=False,
        )["logits"]


class _ToyWave17VideoVOSForTests(_ToyVideoVOSForTests):
    """Toy video VOS model emitting Wave-17 `pred_iou`, `pred_occ`, `disc_s16_feats` + eval hooks."""

    arch_name: str = "toy_video_vos_w17"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.disc_proj = nn.Conv2d(96, 64, kernel_size=1)
        self.iou_head = nn.Linear(96, 1)
        self.occ_head = nn.Linear(96, 1)
        self._last_predict_occ: Optional[torch.Tensor] = None
        self._last_predict_iou: Optional[torch.Tensor] = None

    def forward(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        return_features: bool = True,
        carry_state: Optional[Mapping[str, torch.Tensor]] = None,
        return_carry: bool = False,
    ) -> Dict[str, Any]:
        out = super().forward(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            return_aux=return_aux,
            return_features=True,
            carry_state=carry_state,
            return_carry=return_carry,
        )
        f16 = out["feat_16"]  # [B, T, 96, H16, W16]
        b, t, c16, h16, w16 = f16.shape
        k = prompt_masks.shape[2]
        disc_raw = self.disc_proj(f16.reshape(b * t, c16, h16, w16)).reshape(b, t, 64, h16, w16)
        disc_norm = torch.nn.functional.normalize(disc_raw, dim=2, eps=1e-6)
        pooled = f16.mean(dim=(-2, -1))  # [B, T, 96]
        obj_probs = torch.sigmoid(
            torch.nn.functional.interpolate(
                out["obj_logits"].reshape(b * t, k, out["obj_logits"].shape[-2], out["obj_logits"].shape[-1]),
                size=(h16, w16),
                mode="bilinear",
                align_corners=False,
            ).reshape(b, t, k, h16, w16)
        )
        obj_scale = obj_probs.mean(dim=(-2, -1)).unsqueeze(-1)  # [B, T, K, 1]
        obj_feat = pooled.unsqueeze(2) * (0.5 + obj_scale)  # [B, T, K, 96]
        pred_iou = torch.sigmoid(self.iou_head(obj_feat).squeeze(-1))  # [B, T, K] in (0, 1)
        pred_occ = self.occ_head(obj_feat).squeeze(-1)  # [B, T, K] raw visibility logit
        out["disc_s16_feats"] = disc_norm
        out["pred_iou"] = pred_iou
        out["pred_occ"] = pred_occ
        if not return_features:
            for fk in ("feat_4", "feat_8", "feat_16"):
                out.pop(fk, None)
        return out

    @torch.no_grad()
    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        window_size: int = 8,
    ) -> torch.Tensor:
        out = self.forward(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            return_aux=False,
            return_features=False,
        )
        self._last_predict_occ = out["pred_occ"].detach().float()
        self._last_predict_iou = out["pred_iou"].detach().float()
        return out["logits"]


class _ToyWave18VideoVOSForTests(_ToyWave17VideoVOSForTests):
    """Toy video VOS model emitting Wave-18 `multimask_logits`, `multimask_iou` & `train_fifo_size`."""

    arch_name: str = "toy_video_vos_w18"

    def __init__(self, train_fifo_size: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.train_fifo_size = int(train_fifo_size)
        self.mm_delta = nn.Conv2d(96, 2, kernel_size=1)
        nn.init.normal_(self.mm_delta.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.mm_delta.bias.copy_(torch.tensor([-0.25, 0.25]))
        self.mm_iou_head = nn.Linear(96, 3)

    def set_train_fifo_size(self, n: int) -> None:
        self.train_fifo_size = int(n)

    def forward(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        return_features: bool = True,
        carry_state: Optional[Mapping[str, torch.Tensor]] = None,
        return_carry: bool = False,
    ) -> Dict[str, Any]:
        out = super().forward(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            return_aux=return_aux,
            return_features=True,
            carry_state=carry_state,
            return_carry=return_carry,
        )
        if return_aux:
            f16 = out["feat_16"]  # [B, T, 96, H16, W16]
            b, t, c16, h16, w16 = f16.shape
            k = prompt_masks.shape[2]
            h4, w4 = max(1, frames.shape[-2] // 4), max(1, frames.shape[-1] // 4)
            base_4 = torch.nn.functional.interpolate(
                out["obj_logits"].reshape(b * t, k, frames.shape[-2], frames.shape[-1]),
                size=(h4, w4),
                mode="bilinear",
                align_corners=False,
            ).reshape(b, t, k, 1, h4, w4)
            d16 = self.mm_delta(f16.reshape(b * t, c16, h16, w16))
            d4 = torch.nn.functional.interpolate(
                d16, size=(h4, w4), mode="bilinear", align_corners=False
            ).reshape(b, t, 1, 2, h4, w4).expand(b, t, k, 2, h4, w4)
            out["multimask_logits"] = torch.cat([base_4, base_4 + d4], dim=3)  # [B, T, K, 3, H4, W4]
            pooled = f16.mean(dim=(-2, -1)).unsqueeze(2).expand(b, t, k, c16)
            out["multimask_iou"] = torch.sigmoid(self.mm_iou_head(pooled))     # [B, T, K, 3] in (0, 1)
        if not return_features:
            for fk in ("feat_4", "feat_8", "feat_16"):
                out.pop(fk, None)
        return out


class _MockVideoTeacher(nn.Module):
    """Deterministic frozen mock video teacher for fast unit/smoke/CI tests without HF weights."""

    def __init__(
        self,
        feature_dims: Tuple[int, int, int] = (256, 256, 256),
        *,
        return_high_res_s8: bool = False,
        s8_feature_dim: int = 64,
    ) -> None:
        super().__init__()
        c4, c8, c16 = feature_dims
        self.feature_dims = {"feat_4": c4, "feat_8": c8, "feat_16": c16}
        self.return_high_res_s8 = bool(return_high_res_s8)
        self.s8_feature_dim = int(s8_feature_dim)
        self.p4 = nn.Conv2d(3, c4, kernel_size=4, stride=4)
        self.p8 = nn.Conv2d(c4, c8, kernel_size=2, stride=2)
        self.p16 = nn.Conv2d(c8, c16, kernel_size=2, stride=2)
        self.conv_s1 = nn.Conv2d(c8, self.s8_feature_dim, kernel_size=1)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward_features_only(
        self,
        frames: torch.Tensor,
        *,
        return_high_res_s8: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t, c, h, w = frames.shape
        x = frames.reshape(b * t, c, h, w)
        f4 = self.p4(x)
        f8 = self.p8(f4)
        f16 = self.p16(f8)
        out: Dict[str, torch.Tensor] = {
            "feat_4": f4.reshape(b, t, f4.shape[1], f4.shape[-2], f4.shape[-1]),
            "feat_8": f8.reshape(b, t, f8.shape[1], f8.shape[-2], f8.shape[-1]),
            "feat_16": f16.reshape(b, t, f16.shape[1], f16.shape[-2], f16.shape[-1]),
        }
        emit_s8 = self.return_high_res_s8 if return_high_res_s8 is None else bool(return_high_res_s8)
        if emit_s8:
            s1 = self.conv_s1(f8)
            out["high_res_s8"] = s1.reshape(b, t, self.s8_feature_dim, f8.shape[-2], f8.shape[-1])
        return out

    extract_features = forward_features_only

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        valid_obj: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        del valid_objects, valid_obj
        feats = self.forward_features_only(images)
        b, t, k, h, w = prompt_masks.shape
        # Propagate prompt mask cleanly forward (zero GT leakage from non-prompt frames!)
        cur = torch.zeros((b, k, h, w), device=images.device, dtype=images.dtype)
        logits_t = []
        for ti in range(t):
            hp = has_prompt[:, ti].view(b, k, 1, 1).to(dtype=images.dtype)
            cur = cur * (1.0 - hp) + prompt_masks[:, ti].to(dtype=images.dtype) * hp
            logits_t.append((cur * 2.0 - 1.0) * 3.0)
        # Emit memory-conditioned `scene_mem_feat_16` distinct from raw `feat_16` for 3-stage tests
        scene_mem_feat_16 = feats["feat_16"] * 0.8 + 0.2
        return {
            **feats,
            "scene_mem_feat_16": scene_mem_feat_16,
            "mask_logits": torch.stack(logits_t, dim=1),
            "obj_logits": torch.stack(logits_t, dim=1),
        }


class _MockAuxTeacher(nn.Module):
    """Deterministic frozen mock semantic teacher (e.g. DINOv2-L stand-in) for unit/CI tests."""

    def __init__(self, feat_dim: int = 1024) -> None:
        super().__init__()
        self.hidden_dim = int(feat_dim)
        self.feature_dims = {"feat_16": self.hidden_dim}
        self.proj16 = nn.Conv2d(3, self.hidden_dim, kernel_size=16, stride=16)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract_features(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, t, c, h, w = frames.shape
        x = frames.reshape(b * t, c, h, w)
        f16 = self.proj16(x)
        return {"feat_16": f16.reshape(b, t, self.hidden_dim, f16.shape[-2], f16.shape[-1])}

    forward_features_only = extract_features
    forward = extract_features


def build_student_model(m_cfg: Mapping[str, Any], crop_hw: Tuple[int, int], clip_len: int) -> nn.Module:
    """Build student model from `src.models` (supporting `@arch-designer`'s factory or toy test arch)."""
    arch = str(m_cfg["arch"])
    train_fifo_size = int(m_cfg.get("train_fifo_size", 0) or 0)
    if train_fifo_size < 0:
        raise ValueError(f"model.train_fifo_size must be >= 0, got {train_fifo_size}")
    if bool(m_cfg.get("reentry_wakeup", False)):
        if arch == "vid_vit5_s8_sprint_compic2_128m":
            arch = "vid_vit5_s8_sprint_compic2_reentry_128m"
        elif arch == "vid_vit5_s8_sprint_compic2_orthrope_128m":
            arch = "vid_vit5_s8_sprint_compic2_reentry_orthrope_128m"
        elif arch not in (
            "vid_vit5_s8_sprint_compic2_reentry_128m",
            "vid_vit5_s8_sprint_compic2_reentry_orthrope_128m",
        ):
            raise ValueError(
                f"model.reentry_wakeup=true requires a CompIC2 arch, got model.arch={arch!r}"
            )
    if arch == "toy_video_vos":
        return _ToyVideoVOSForTests()
    if arch == "toy_video_vos_w17":
        return _ToyWave17VideoVOSForTests()
    if arch == "toy_video_vos_w18":
        return _ToyWave18VideoVOSForTests(train_fifo_size=train_fifo_size)

    import src.models as models_pkg  # type: ignore

    factory = (
        getattr(models_pkg, "build_distill_vos_model", None)
        or getattr(models_pkg, "build_vos_model", None)
        or getattr(models_pkg, "build_model", None)
    )
    if factory is None:
        raise ImportError(
            "src.models must export build_distill_vos_model or build_vos_model"
        )

    raw_ref_hw = m_cfg.get("ref_hw")
    eff_ref_hw: Tuple[int, int] = (
        (int(raw_ref_hw[0]), int(raw_ref_hw[1]))
        if isinstance(raw_ref_hw, (list, tuple)) and len(raw_ref_hw) == 2
        else crop_hw
    )
    raw_win_t = m_cfg.get("window_t")
    eff_window_t: int = int(raw_win_t) if raw_win_t is not None else 8

    sig = inspect.signature(factory)
    candidate_kwargs: Dict[str, Any] = {
        "arch_name": arch,
        "drop_path_rate": float(m_cfg.get("drop_path_rate", 0.15)),
        "grad_checkpointing": bool(m_cfg.get("grad_checkpointing", False)),
        "fft_backend": str(m_cfg.get("fft_backend", "subq_ops_auto")),
        "ref_hw": eff_ref_hw,
        "ref_t": clip_len,
        "window_t": eff_window_t,
        "max_recent_frames": int(m_cfg.get("max_recent_frames", 5)),
        "train_fifo_size": train_fifo_size,
        "pretrained": bool(m_cfg.get("pretrained", False)),
        "use_chunked_3d_fft": bool(m_cfg.get("use_chunked_3d_fft", True)),
        "rope_orthogonal": bool(m_cfg.get("rope_orthogonal", False)),
        "mem_retention_policy": str(m_cfg.get("mem_retention_policy", "fifo") or "fifo"),
        "mem_retention_num_key": (
            2 if m_cfg.get("mem_retention_num_key") is None else int(m_cfg["mem_retention_num_key"])
        ),
        "mem_retention_min_gap": (
            4 if m_cfg.get("mem_retention_min_gap") is None else int(m_cfg["mem_retention_min_gap"])
        ),
        "asym_kv_pinned_slots": (
            0 if m_cfg.get("asym_kv_pinned_slots") is None else int(m_cfg["asym_kv_pinned_slots"])
        ),
        "asym_kv_pin_min_gap": (
            4 if m_cfg.get("asym_kv_pin_min_gap") is None else int(m_cfg["asym_kv_pin_min_gap"])
        ),
    }
    if m_cfg.get("mem_num_layers") is not None:
        candidate_kwargs["mem_num_layers"] = int(m_cfg["mem_num_layers"])
    if m_cfg.get("backbone_ckpt") is not None:
        candidate_kwargs["backbone_ckpt"] = m_cfg["backbone_ckpt"]

    accepted = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    if "arch_name" not in sig.parameters and "arch" in sig.parameters:
        accepted["arch"] = arch
    model = factory(**accepted)
    if train_fifo_size > 0 and "train_fifo_size" not in sig.parameters:
        setter = getattr(model, "set_train_fifo_size", None)
        if callable(setter):
            setter(train_fifo_size)
    return model


def _extract_feature_dims_dict(raw_dims: Any) -> Dict[str, int]:
    if isinstance(raw_dims, Mapping):
        return {str(k): int(v) for k, v in raw_dims.items()}
    if isinstance(raw_dims, (tuple, list)) and len(raw_dims) == 3:
        return {"feat_4": int(raw_dims[0]), "feat_8": int(raw_dims[1]), "feat_16": int(raw_dims[2])}
    raise ValueError(f"Unrecognized feature_dims specification: {raw_dims!r}")


@torch.no_grad()
def infer_student_feature_dims(
    student: nn.Module,
    crop_hw: Tuple[int, int],
    clip_len: int,
    device: torch.device,
) -> Dict[str, int]:
    """Read `student.student_feature_dims` or infer exact `(feat_4, feat_8, feat_16)` dims."""
    for attr in ("student_feature_dims", "feature_dims"):
        val = getattr(student, attr, None)
        if val is not None:
            return _extract_feature_dims_dict(val)

    was_training = student.training
    student.eval()
    dummy = torch.zeros((1, max(2, min(clip_len, 4)), 3, crop_hw[0], crop_hw[1]), device=device)
    feats = student.forward_features_only(dummy)
    dims = {k: int(v.shape[2] if v.ndim == 5 else v.shape[1]) for k, v in feats.items() if k in ("feat_4", "feat_8", "feat_16")}
    if was_training:
        student.train()
    return dims


def build_teacher_module(
    teacher_cfg: Mapping[str, Any],
    device: torch.device,
    use_bf16: bool,
    *,
    return_high_res_s8: bool = False,
) -> Tuple[Optional[nn.Module], Optional[Dict[str, int]]]:
    """Instantiate frozen video teacher (or None for GT-only / Mock for unit tests)."""
    if not teacher_cfg or not bool(teacher_cfg.get("enabled", True)):
        return None, None
    model_id = str(teacher_cfg.get("model_id", "none")).strip()
    if not model_id or model_id.lower() in ("none", "off", "disabled"):
        return None, None

    if model_id.lower() == "mock":
        mock_dims = teacher_cfg.get("mock_dims", [256, 256, 256])
        teacher = _MockVideoTeacher(
            tuple(int(x) for x in mock_dims),
            return_high_res_s8=bool(return_high_res_s8),
        ).to(device)
        return teacher, dict(teacher.feature_dims)

    import src.teacher as teacher_pkg  # type: ignore

    factory = (
        getattr(teacher_pkg, "build_teacher", None)
        or getattr(teacher_pkg, "load_teacher", None)
        or getattr(teacher_pkg, "SAM2VideoTeacher", None)
        or getattr(teacher_pkg, "VideoTeacherWrapper", None)
    )
    if factory is None:
        raise ImportError(
            "src.teacher must export build_teacher, load_teacher, SAM2VideoTeacher, or VideoTeacherWrapper"
        )

    sig = inspect.signature(factory)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    raw_cmode = str(teacher_cfg.get("compile_mode", "none") or "none").strip().lower()
    resolved_cmode: Optional[str] = (
        None if raw_cmode in ("none", "off", "eager", "false", "0", "") else raw_cmode
    )
    raw_thw = teacher_cfg.get("teacher_hw", "__default__")
    cand_kwargs: Dict[str, Any] = {
        "model_id": model_id,
        "model_name": model_id,
        "checkpoint": model_id,
        "device": device,
        "dtype": dtype,
        "bf16": use_bf16,
        "compile_mode": resolved_cmode,
        "compile_full_video_modules": bool(teacher_cfg.get("compile_full_video_modules", False)),
        "local_files_only": bool(teacher_cfg.get("local_files_only", True)),
        "revision": teacher_cfg.get("revision"),
        "use_safetensors": bool(teacher_cfg.get("use_safetensors", True)),
        "cache_dir": os.environ.get("HF_HOME"),
        "return_high_res_s8": bool(return_high_res_s8),
    }
    if raw_thw != "__default__":
        cand_kwargs["teacher_hw"] = None if raw_thw is None else (int(raw_thw[0]), int(raw_thw[1]))
    if teacher_cfg.get("vision_chunk_size") is not None:
        cand_kwargs["vision_chunk_size"] = int(teacher_cfg["vision_chunk_size"])
    if teacher_cfg.get("non_overlap_masks") is not None:
        cand_kwargs["non_overlap_masks"] = bool(teacher_cfg["non_overlap_masks"])

    accepted = {k: v for k, v in cand_kwargs.items() if k in sig.parameters}
    teacher = factory(**accepted)
    if isinstance(teacher, nn.Module):
        teacher = teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    # Extract teacher feature dims
    raw_dims = (
        getattr(teacher, "feature_dims", None)
        or getattr(teacher, "teacher_feature_dims", None)
        or getattr(teacher_pkg, "TEACHER_FEATURE_DIMS", None)
        or teacher_cfg.get("feature_dims")
    )
    if raw_dims is None and getattr(teacher, "hidden_dim", None) is not None:
        hd = int(teacher.hidden_dim)
        raw_dims = (hd, hd, hd)
    if raw_dims is None:
        raise ValueError("Teacher must expose `.feature_dims` or config must set `teacher.feature_dims`")
    return teacher, _extract_feature_dims_dict(raw_dims)


def _call_teacher(
    teacher: nn.Module,
    frames: torch.Tensor,
    prompt_masks: torch.Tensor,
    has_prompt: torch.Tensor,
    valid_objects: torch.Tensor,
    features_only: bool = False,
    return_mem_features: bool = True,
) -> Dict[str, torch.Tensor]:
    """Call frozen video teacher cleanly across `Sam2VideoTeacher` and mock/custom wrappers."""
    orig_teacher = getattr(teacher, "_orig_mod", teacher)
    if features_only:
        fn = (
            getattr(teacher, "extract_features", None)
            or getattr(teacher, "forward_features_only", None)
            or getattr(teacher, "encode_video_features", None)
            or getattr(orig_teacher, "extract_features", None)
            or getattr(orig_teacher, "forward_features_only", None)
            or getattr(orig_teacher, "encode_video_features", None)
        )
        if callable(fn):
            return fn(frames)
    fn = getattr(teacher, "forward_clip", None)
    if callable(fn):
        return fn(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
        )
    params = inspect.signature(orig_teacher.forward).parameters
    if "images" in params:
        kwargs: Dict[str, Any] = {
            "images": frames,
            "prompt_masks": prompt_masks,
            "has_prompt": has_prompt,
        }
        if "valid_objects" in params:
            kwargs["valid_objects"] = valid_objects
        elif "valid_obj" in params:
            kwargs["valid_obj"] = valid_objects
        if "return_mem_features" in params:
            kwargs["return_mem_features"] = bool(return_mem_features)
        return teacher(**kwargs)
    return teacher(
        frames=frames,
        prompt_masks=prompt_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
    )


def build_aux_teacher_module(
    aux_cfg: Mapping[str, Any],
    device: torch.device,
    use_bf16: bool,
) -> Tuple[Optional[nn.Module], Optional[Dict[str, int]]]:
    """Instantiate optional frozen auxiliary semantic teacher (e.g. DINOv2-Large with Registers)."""
    if not aux_cfg or not bool(aux_cfg.get("enabled", False)):
        return None, None
    model_id = str(aux_cfg.get("model_id", "none")).strip()
    if not model_id or model_id.lower() in ("none", "off", "disabled"):
        return None, None

    if model_id.lower() == "mock":
        mock_dim = int(aux_cfg.get("mock_dim", 1024))
        aux_t = _MockAuxTeacher(feat_dim=mock_dim).to(device)
        return aux_t, dict(aux_t.feature_dims)

    from src.teacher import build_dinov2_teacher

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    raw_cmode = str(aux_cfg.get("compile_mode", "none") or "none").strip().lower()
    resolved_cmode: Optional[str] = (
        None if raw_cmode in ("none", "off", "eager", "false", "0", "") else raw_cmode
    )
    raw_thw = aux_cfg.get("teacher_hw", "__default__")
    kwargs: Dict[str, Any] = {
        "model_id": model_id,
        "device": device,
        "dtype": dtype,
        "compile_mode": resolved_cmode,
        "vision_chunk_size": int(aux_cfg.get("vision_chunk_size", 32)),
        "local_files_only": bool(aux_cfg.get("local_files_only", True)),
        "revision": aux_cfg.get("revision"),
        "use_safetensors": bool(aux_cfg.get("use_safetensors", True)),
        "cache_dir": os.environ.get("HF_HOME"),
    }
    if raw_thw != "__default__":
        kwargs["teacher_hw"] = None if raw_thw is None else (int(raw_thw[0]), int(raw_thw[1]))

    aux_t = build_dinov2_teacher(**kwargs)
    aux_t.eval()
    for p in aux_t.parameters():
        p.requires_grad_(False)
    return aux_t, dict(aux_t.feature_dims)


def _call_aux_teacher(aux_teacher: nn.Module, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Call frozen auxiliary semantic teacher strictly on RGB `frames` (zero GT/prompt leakage)."""
    orig = getattr(aux_teacher, "_orig_mod", aux_teacher)
    fn = (
        getattr(aux_teacher, "extract_features", None)
        or getattr(aux_teacher, "forward_features_only", None)
        or getattr(orig, "extract_features", None)
        or getattr(orig, "forward_features_only", None)
    )
    if callable(fn):
        return fn(frames)
    return aux_teacher(frames)


def build_self_kd_teacher_module(
    self_kd_cfg: Mapping[str, Any],
    student_m_cfg: Mapping[str, Any],
    crop_hw: Tuple[int, int],
    clip_len: int,
    device: torch.device,
    *,
    ckpt_key: str = "ckpt",
    arch_key: str = "arch",
    required: bool = True,
) -> Tuple[Optional[nn.Module], Optional[Dict[str, Any]]]:
    """Load an optional frozen 128M champion checkpoint for Born-Again / Cross-Family logit self-KD.

    Auto-preserves the checkpoint's `ref_hw` and `window_t` (preventing SIREN `omega_0` drift),
    reconciles aliased state_dict keys strictly, freezes all parameters in `eval()` mode, and
    returns `(model, metadata_dict)` (or `(None, None)` when disabled).
    """
    if not self_kd_cfg:
        return None, None
    ckpt_str = str(self_kd_cfg.get(ckpt_key, "") or "").strip()
    w_skd = float(self_kd_cfg.get("logit_weight", 0.0))
    if w_skd < 0.0:
        raise ValueError(f"self_kd.logit_weight must be >= 0.0, got {w_skd}")
    if w_skd == 0.0:
        return None, None
    if not ckpt_str:
        if required:
            raise ValueError(
                f"self_kd.logit_weight={w_skd} > 0 requires a valid --self-kd-{ckpt_key.replace('_', '-')} path"
            )
        return None, None

    ckpt_path = Path(ckpt_str)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"--self-kd-{ckpt_key} checkpoint not found: {ckpt_path}")

    ckpt_obj = safe_torch_load(ckpt_path, map_location="cpu")
    arch = str(self_kd_cfg.get(arch_key, "") or "").strip()
    if not arch and isinstance(ckpt_obj, dict):
        arch = str(ckpt_obj.get("arch", "") or "").strip()
    if not arch:
        raise ValueError(
            f"Cannot infer self-KD teacher arch from {ckpt_path}; pass --self-kd-{arch_key} explicitly."
        )

    inferred_ref = _infer_warmstart_ref_hw(ckpt_obj, ckpt_path=ckpt_path)
    eff_ref_hw = inferred_ref if inferred_ref is not None else crop_hw
    eff_win_t = int(ckpt_obj.get("window_t", 8)) if isinstance(ckpt_obj, dict) else 8
    from src.optim.model_soup import extract_w28_retention_config, is_w28_retention_active

    skd_ret_cfg = extract_w28_retention_config(ckpt_obj, ckpt_path=ckpt_path)

    skd_m_cfg: Dict[str, Any] = {
        "arch": arch,
        "drop_path_rate": 0.0,
        "grad_checkpointing": False,
        "fft_backend": str(student_m_cfg.get("fft_backend", "subq_ops_auto")),
        "ref_hw": [eff_ref_hw[0], eff_ref_hw[1]],
        "window_t": eff_win_t,
        "max_recent_frames": int(student_m_cfg.get("max_recent_frames", 5)),
        "train_fifo_size": 0,
        "use_chunked_3d_fft": bool(student_m_cfg.get("use_chunked_3d_fft", True)),
        **skd_ret_cfg,
    }
    skd_model = build_student_model(skd_m_cfg, crop_hw=crop_hw, clip_len=clip_len)
    load_info = _load_warmstart_state_dict(
        skd_model,
        ckpt_path,
        strict=True,
        preloaded_ckpt=ckpt_obj,
    )
    skd_model = skd_model.to(device=device)
    skd_model.eval()
    for p in skd_model.parameters():
        p.requires_grad_(False)
    enable_cache_fn = getattr(skd_model, "enable_static_filter_cache", None)
    if callable(enable_cache_fn):
        enable_cache_fn()

    info = {
        "ckpt": str(ckpt_path),
        "arch": arch,
        "source": load_info["source"],
        "ref_hw": [eff_ref_hw[0], eff_ref_hw[1]],
        "window_t": eff_win_t,
        "params_m": round(sum(p.numel() for p in skd_model.parameters()) / 1e6, 3),
    }
    if is_w28_retention_active(skd_ret_cfg):
        info.update(skd_ret_cfg)
    return skd_model, info


def build_self_kd_teacher_pair(
    self_kd_cfg: Mapping[str, Any],
    student_m_cfg: Mapping[str, Any],
    crop_hw: Tuple[int, int],
    clip_len: int,
    device: torch.device,
) -> Tuple[
    Optional[nn.Module],
    Optional[Dict[str, Any]],
    Optional[nn.Module],
    Optional[Dict[str, Any]],
]:
    """Load 1 or 2 frozen heterogeneous champions for single or Wave-19 Dual-Champion Ensemble Self-KD."""
    if not self_kd_cfg:
        return None, None, None, None
    ens_alpha = float(self_kd_cfg.get("ens_alpha", 0.5))
    if (not math.isfinite(ens_alpha)) or not (0.0 <= ens_alpha <= 1.0):
        raise ValueError(f"self_kd.ens_alpha must be finite and in [0, 1], got {ens_alpha}")

    t1, info1 = build_self_kd_teacher_module(
        self_kd_cfg=self_kd_cfg,
        student_m_cfg=student_m_cfg,
        crop_hw=crop_hw,
        clip_len=clip_len,
        device=device,
        ckpt_key="ckpt",
        arch_key="arch",
        required=True,
    )
    if t1 is None:
        return None, None, None, None

    t2, info2 = build_self_kd_teacher_module(
        self_kd_cfg=self_kd_cfg,
        student_m_cfg=student_m_cfg,
        crop_hw=crop_hw,
        clip_len=clip_len,
        device=device,
        ckpt_key="ckpt2",
        arch_key="arch2",
        required=False,
    )
    return t1, info1, t2, info2


@torch.no_grad()
def _call_self_kd_teacher(
    self_kd_teacher: nn.Module,
    frames: torch.Tensor,
    prompt_masks: torch.Tensor,
    has_prompt: torch.Tensor,
    valid_objects: torch.Tensor,
    *,
    carry_state: Optional[Any] = None,
    return_carry: bool = False,
) -> Dict[str, Any]:
    """Run frozen champion self-KD teacher eagerly under `no_grad` (0 Dynamo impact, 0 GT leakage)."""
    eager_ctx = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else nullcontext()
    )
    kwargs: Dict[str, Any] = {
        "frames": frames,
        "prompt_masks": prompt_masks,
        "has_prompt": has_prompt,
        "valid_objects": valid_objects,
        "return_aux": False,
        "return_features": False,
    }
    if carry_state is not None or return_carry:
        kwargs["carry_state"] = carry_state
        kwargs["return_carry"] = bool(return_carry)
    with eager_ctx:
        return self_kd_teacher(**kwargs)


def _call_teacher_hflip_unflipped(
    teacher_module: nn.Module,
    frames: torch.Tensor,
    prompt_masks: torch.Tensor,
    has_prompt: torch.Tensor,
    valid_objects: torch.Tensor,
    logit_key: str,
) -> Optional[torch.Tensor]:
    """Wave-22: run a frozen eager student-family teacher on the H-flipped clip, return logits flipped back.

    Frames `[B, T, 3, H, W]` and prompt masks `[..., H, W]` are flipped along W; the returned
    `[B, T, K, H', W']` per-object logits are flipped back so they align pixel-for-pixel with the
    original orientation (identical convention to streaming eval H-flip TTA).
    """
    z, _ = _call_teacher_hflip_unflipped_carry(
        teacher_module=teacher_module,
        frames=frames,
        prompt_masks=prompt_masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        logit_key=logit_key,
        carry_state=None,
        return_carry=False,
    )
    return z


def _call_teacher_hflip_unflipped_carry(
    teacher_module: nn.Module,
    frames: torch.Tensor,
    prompt_masks: torch.Tensor,
    has_prompt: torch.Tensor,
    valid_objects: torch.Tensor,
    logit_key: str,
    *,
    carry_state: Optional[Any] = None,
    return_carry: bool = False,
) -> Tuple[Optional[torch.Tensor], Any]:
    """Wave-23 carry-aware H-flip TTA teacher helper returning `(unflipped_logits, next_carry)`."""
    out = _call_self_kd_teacher(
        self_kd_teacher=teacher_module,
        frames=hflip_last_dim(frames).contiguous(),
        prompt_masks=hflip_last_dim(prompt_masks).contiguous(),
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        carry_state=carry_state,
        return_carry=return_carry,
    )
    next_carry = _detach_carry_state(out.pop("carry_state", None)) if return_carry else None
    z = out.get(logit_key)
    if z is None:
        return None, next_carry
    return hflip_last_dim(z).contiguous(), next_carry


def _extract_teacher_logits(out: Mapping[str, torch.Tensor]) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    """Return (`obj_logits`|`mask_logits`, tensor) from a student-family forward output."""
    for key in ("obj_logits", "mask_logits"):
        if key in out:
            return key, out[key]
    return None, None


@torch.no_grad()
def _reconstruct_clean_prompt_masks(
    masks: torch.Tensor,
    has_prompt: torch.Tensor,
    valid_objects: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Zero-IPC GPU reconstruction of clean disjoint GT prompt masks ``[B, T, K, H, W]``.

    Used when ``prompt_mask_jitter_prob > 0`` so frozen teachers (SAM-2.1, self-KD, EMA consistency)
    always receive clean unjittered, mutually exclusive, void-free GT prompts while the student sees
    perturbed prompts.
    """
    k_pm = int(has_prompt.shape[2])
    slot_ids = torch.arange(1, k_pm + 1, device=masks.device, dtype=masks.dtype).view(1, 1, k_pm, 1, 1)
    return (
        (masks.unsqueeze(2) == slot_ids)
        & has_prompt.to(dtype=torch.bool).unsqueeze(-1).unsqueeze(-1)
        & valid_objects.to(dtype=torch.bool)[:, None, :, None, None]
    ).to(dtype=dtype)


@torch.no_grad()
def apply_gpu_random_occlusion(
    frames: torch.Tensor,
    has_prompt: torch.Tensor,
    valid_objects: Optional[torch.Tensor] = None,
    *,
    prob: float = 0.0,
    min_area_frac: float = 0.04,
    max_area_frac: float = 0.25,
    min_aspect: float = 0.4,
    max_aspect: float = 2.5,
    max_boxes: int = 1,
    fill_mode: str = "mixed",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fast pure-GPU random box occlusion strictly restricted to non-prompt frames.

    Guarantees:
    - Frame `t == 0` AND any frame `(b, t)` where any valid object has `has_prompt[b, t, k] == True`
      are NEVER modified (exact `0.0` bit-for-bit diff).
    - Zero CPU-GPU synchronizations (no `.item()` calls), zero DataLoader overhead, static tensor shapes.
    - Non-destructive: never mutates the input `frames` tensor in-place (preserving clean teacher inputs).
    """
    p = float(prob)
    n_boxes = int(max_boxes)
    if p <= 0.0 or n_boxes <= 0:
        return frames
    if frames.ndim != 5:
        raise ValueError(f"Expected 5D frames [B, T, 3, H, W], got shape {tuple(frames.shape)}")

    b, t, c, h, w = frames.shape
    if t <= 1 or h < 2 or w < 2:
        return frames

    dev = frames.device
    dt = frames.dtype
    hp = has_prompt.to(device=dev, dtype=torch.bool)
    if valid_objects is not None:
        hp = hp & valid_objects.to(device=dev, dtype=torch.bool)[:, None, :]
    is_prompt_frame = hp.any(dim=-1)  # [B, T]
    is_prompt_frame[:, 0] = True      # Strictly protect initial reference frame t == 0
    eligible = ~is_prompt_frame       # [B, T]

    min_a = max(1e-4, min(float(min_area_frac), 0.9))
    max_a = max(min_a, min(float(max_area_frac), 0.9))
    log_min_asp = math.log(max(float(min_aspect), 0.1))
    log_max_asp = math.log(max(float(max_aspect), float(min_aspect)))
    hw_area = float(h * w)
    mode = str(fill_mode).lower().strip()

    ys = torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h, 1)
    xs = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, 1, w)
    out = frames

    for _ in range(n_boxes):
        do_occ = (torch.rand((b, t), device=dev, generator=generator) < p) & eligible  # [B, T]
        area = (min_a + (max_a - min_a) * torch.rand((b, t), device=dev, generator=generator)) * hw_area
        aspect = torch.exp(
            log_min_asp + (log_max_asp - log_min_asp) * torch.rand((b, t), device=dev, generator=generator)
        )
        bh = torch.sqrt(area / aspect).clamp(min=1.0, max=float(h))
        bw = torch.sqrt(area * aspect).clamp(min=1.0, max=float(w))
        y0 = torch.rand((b, t), device=dev, generator=generator) * (float(h) - bh).clamp_min(0.0)
        x0 = torch.rand((b, t), device=dev, generator=generator) * (float(w) - bw).clamp_min(0.0)
        y1 = y0 + bh
        x1 = x0 + bw

        box_mask = (
            (ys >= y0.view(b, t, 1, 1))
            & (ys < y1.view(b, t, 1, 1))
            & (xs >= x0.view(b, t, 1, 1))
            & (xs < x1.view(b, t, 1, 1))
            & do_occ.view(b, t, 1, 1)
        ).unsqueeze(2)  # [B, T, 1, H, W]

        if mode == "zero":
            fill_vals = torch.zeros((1, 1, c, 1, 1), device=dev, dtype=dt)
        elif mode == "random_color":
            fill_vals = (
                torch.rand((b, t, c, 1, 1), device=dev, generator=generator) * 4.0 - 2.0
            ).to(dtype=dt)
        elif mode == "noise":
            fill_vals = torch.randn(frames.shape, device=dev, generator=generator, dtype=torch.float32).to(dtype=dt)
        elif mode == "mixed":
            rand_col = (
                torch.rand((b, t, c, 1, 1), device=dev, generator=generator) * 4.0 - 2.0
            ).to(dtype=dt)
            use_mean = (torch.rand((b, t, 1, 1, 1), device=dev, generator=generator) < 0.5)
            fill_vals = torch.where(use_mean, torch.zeros_like(rand_col), rand_col)
        else:
            raise ValueError(f"Unsupported random_occlude_fill={fill_mode!r}; expected 'mixed', 'zero', 'random_color', or 'noise'")

        out = torch.where(box_mask, fill_vals, out)

    return out


def _build_optimizer(
    student: nn.Module,
    projectors: Optional[nn.Module],
    lr: float,
    weight_decay: float,
    backbone_lr_scale: float = 1.0,
    projector_lr_scale: float = 1.0,
    new_module_param_ids: Optional[set[int]] = None,
    new_module_lr_scale: float = 1.0,
    fused: bool = True,
    device: torch.device = torch.device("cuda"),
    aux_projectors: Optional[nn.Module] = None,
    s8_projector: Optional[nn.Module] = None,
    optimizer_name: str = "adamw",
    muon_lr: Optional[float] = None,
    muon_weight_decay: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_nesterov_alpha: float = 1.0,
    muon_ns_steps: int = 5,
    muon_precond: str = "none",
    muon_rms_scale: float = 0.2,
    muon_scale_mode: str = "spectral",
    muon_mup_d_ref: int = 768,
    muon_include_conv1x1: bool = False,
    muon_include_siren_kernels: bool = False,
    adamw_cautious: bool = False,
    separate_backbone_groups: bool = False,
) -> torch.optim.Optimizer:
    """Create Fused/Cautious AdamW or Muon+AuxAdamW with strict no-WD grouping and optional LR scales."""
    eff_bb_scale = float(backbone_lr_scale)
    if (not math.isfinite(eff_bb_scale)) or eff_bb_scale <= 0.0:
        raise ValueError(f"backbone_lr_scale must be finite and > 0.0, got {backbone_lr_scale}")
    eff_new_scale = float(new_module_lr_scale)
    if (not math.isfinite(eff_new_scale)) or eff_new_scale <= 0.0:
        raise ValueError(f"new_module_lr_scale must be finite and > 0.0, got {new_module_lr_scale}")
    opt_kind = str(optimizer_name or "adamw").lower().strip()
    if opt_kind == "muon":
        return build_muon_optimizer(
            student=student,
            projectors=projectors,
            aux_projectors=aux_projectors,
            s8_projector=s8_projector,
            lr=lr,
            muon_lr=muon_lr,
            weight_decay=weight_decay,
            muon_weight_decay=muon_weight_decay,
            backbone_lr_scale=eff_bb_scale,
            projector_lr_scale=projector_lr_scale,
            new_module_param_ids=new_module_param_ids,
            new_module_lr_scale=eff_new_scale,
            include_conv1x1=muon_include_conv1x1,
            include_siren_kernels=muon_include_siren_kernels,
            muon_momentum=muon_momentum,
            muon_nesterov=muon_nesterov,
            muon_nesterov_alpha=muon_nesterov_alpha,
            muon_ns_steps=muon_ns_steps,
            muon_precond=muon_precond,
            muon_rms_scale=muon_rms_scale,
            muon_scale_mode=muon_scale_mode,
            muon_mup_d_ref=muon_mup_d_ref,
            fused_adamw=bool(fused) and (device.type == "cuda"),
            adamw_cautious=bool(adamw_cautious),
            separate_backbone_groups=bool(separate_backbone_groups),
        )
    if opt_kind != "adamw":
        raise ValueError(f"Unsupported train.optimizer={optimizer_name!r}; expected 'adamw' or 'muon'")

    active_new_ids: set[int] = set(new_module_param_ids) if (new_module_param_ids and eff_new_scale != 1.0) else set()
    groups: Dict[Tuple[float, float, bool, bool, bool], List[nn.Parameter]] = {}
    split_bb = bool(separate_backbone_groups)

    def _add_module(mod: nn.Module, prefix: str, scale_override: Optional[float] = None, is_proj: bool = False) -> None:
        for name, param in mod.named_parameters():
            if not param.requires_grad:
                continue
            full_name = f"{prefix}{name}"
            no_wd = (
                param.ndim <= 1
                or full_name.endswith(".bias")
                or getattr(param, "_no_weight_decay", False)
                or any(
                    tok in full_name
                    for tok in (
                        "norm",
                        "A_log",
                        "dt_bias",
                        ".D",
                        "gamma",
                        "ls1",
                        "ls2",
                        "_ls",
                        "_emb",
                        "queries",
                        "pos_embed",
                        "register",
                        "freq",
                        "omega",
                    )
                )
            )
            wd = 0.0 if no_wd else weight_decay
            is_new = (not is_proj) and (id(param) in active_new_ids)
            is_backbone = (not is_proj) and (not is_new) and name.startswith(("backbone.", "feature_encoder.backbone."))
            bb_key = is_backbone if split_bb else False
            if scale_override is not None:
                eff_lr = lr * scale_override
            elif is_new:
                eff_lr = lr * eff_new_scale
            else:
                eff_lr = lr * (eff_bb_scale if is_backbone else 1.0)
            groups.setdefault((eff_lr, wd, is_proj, bb_key, is_new), []).append(param)

    _add_module(student, "", is_proj=False)
    if projectors is not None:
        _add_module(projectors, "projectors.", scale_override=projector_lr_scale, is_proj=True)
    if aux_projectors is not None:
        _add_module(aux_projectors, "aux_projectors.", scale_override=projector_lr_scale, is_proj=True)
    if s8_projector is not None:
        _add_module(s8_projector, "s8_projector.", scale_override=projector_lr_scale, is_proj=True)

    param_groups = [
        {
            "params": params,
            "lr": g_lr,
            "weight_decay": g_wd,
            "base_lr": g_lr,
            "is_projector": is_proj,
            "is_backbone": bool(is_bb),
            "is_new_module": bool(is_new),
        }
        for (g_lr, g_wd, is_proj, is_bb, is_new), params in groups.items()
    ]
    if adamw_cautious:
        return CautiousAdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    use_fused = bool(fused) and (device.type == "cuda")
    try:
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8, fused=use_fused)
    except Exception:
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


def _set_lr_by_progress(
    optimizer: torch.optim.Optimizer,
    progress: float,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.01,
    step: int = 0,
    warmup_steps: int = 0,
    lr_schedule: str = "cosine",
    wsd_decay_frac: float = 0.35,
    wsd_decay_type: str = "cosine",
    freeze_backbone_frac: float = 0.0,
) -> float:
    """Wall-clock LR schedule supporting both standard `cosine` and `wsd` (Warmup-Stable-Decay).

    In `wsd` mode:
      - `[0, warmup_frac)`: linear warmup to `1.0`
      - `[warmup_frac, 1 - wsd_decay_frac]`: flat peak LR (`1.0`, ideal for Stage-1 teacher imprint)
      - `(1 - wsd_decay_frac, 1.0]`: clean `cosine` / `sqrt` (`1 - sqrt(u)`) / `linear` decay to `min_lr_ratio`
    """
    sched = str(lr_schedule or "cosine").lower().strip()
    if sched not in ("cosine", "wsd"):
        raise ValueError(f"Unsupported train.lr_schedule={lr_schedule!r}; expected 'cosine' or 'wsd'")
    decay_kind = str(wsd_decay_type or "cosine").lower().strip()
    if decay_kind not in ("cosine", "sqrt", "linear"):
        raise ValueError(
            f"Unsupported train.wsd_decay_type={wsd_decay_type!r}; expected 'cosine', 'sqrt', or 'linear'"
        )
    w_decay_frac = float(wsd_decay_frac)
    if not (0.0 <= w_decay_frac <= 1.0):
        raise ValueError(f"train.wsd_decay_frac must be in [0, 1], got {wsd_decay_frac}")

    p = max(0.0, min(1.0, float(progress)))
    if warmup_steps > 0 and step < warmup_steps:
        mult = float(step + 1) / float(warmup_steps)
    elif warmup_frac > 0.0 and p < warmup_frac:
        # True linear warmup over [0, warmup_frac) with non-zero floor at p==0.0 (compile warmup)
        mult = max(float(min_lr_ratio), p / warmup_frac)
        mult = min(1.0, mult)
    elif sched == "cosine":
        decay_p = (p - warmup_frac) / max(1.0 - warmup_frac, 1e-6)
        decay_p = max(0.0, min(1.0, decay_p))
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * decay_p))
    else:
        decay_start = max(float(warmup_frac), 1.0 - w_decay_frac)
        if p <= decay_start or w_decay_frac <= 0.0:
            mult = 1.0
        else:
            decay_p = (p - decay_start) / max(1.0 - decay_start, 1e-6)
            decay_p = max(0.0, min(1.0, decay_p))
            if decay_kind == "cosine":
                mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * decay_p))
            elif decay_kind == "sqrt":
                mult = min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - math.sqrt(decay_p))
            else:
                mult = min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - decay_p)

    bb_freeze = float(freeze_backbone_frac)
    if not (0.0 <= bb_freeze <= 1.0):
        raise ValueError(f"train.freeze_backbone_frac must be in [0, 1], got {freeze_backbone_frac}")
    bb_mult = mult
    if bb_freeze > 0.0:
        if p < bb_freeze:
            bb_mult = 0.0
        else:
            unfreeze_span = min(max(float(warmup_frac), 0.02), max(1.0 - bb_freeze, 1e-6))
            ramp = min(1.0, max(float(min_lr_ratio), (p - bb_freeze) / max(unfreeze_span, 1e-6)))
            bb_mult = mult * ramp

    student_lr = 0.0
    any_student_lr = 0.0
    max_lr = 0.0
    for pg in optimizer.param_groups:
        is_bb_frozen = bb_freeze > 0.0 and pg.get("is_backbone", False) and (not pg.get("is_new_module", False))
        g_mult = bb_mult if is_bb_frozen else mult
        pg["lr"] = pg["base_lr"] * g_mult
        max_lr = max(max_lr, pg["lr"])
        if not pg.get("is_projector", False):
            any_student_lr = max(any_student_lr, pg["lr"])
            if not pg.get("is_new_module", False):
                student_lr = max(student_lr, pg["lr"])
    return student_lr if student_lr > 0.0 else (any_student_lr if any_student_lr > 0.0 else max_lr)


def _set_cosine_lr_by_progress(
    optimizer: torch.optim.Optimizer,
    progress: float,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.01,
    step: int = 0,
    warmup_steps: int = 0,
) -> float:
    """Backward-compatible Cosine LR helper delegating to `_set_lr_by_progress`."""
    return _set_lr_by_progress(
        optimizer=optimizer,
        progress=progress,
        warmup_frac=warmup_frac,
        min_lr_ratio=min_lr_ratio,
        step=step,
        warmup_steps=warmup_steps,
        lr_schedule="cosine",
    )


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _setup_distributed() -> Tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dev = torch.device(f"cuda:{local_rank}")
            init_kwargs: Dict[str, Any] = {
                "backend": "nccl",
                "init_method": "env://",
                "timeout": datetime.timedelta(minutes=60),
            }
            if "device_id" in inspect.signature(dist.init_process_group).parameters:
                init_kwargs["device_id"] = dev
            dist.init_process_group(**init_kwargs)
            return True, rank, world_size, local_rank, dev
        dev = torch.device("cpu")
        dist.init_process_group(
            backend="gloo",
            init_method="env://",
            timeout=datetime.timedelta(minutes=60),
        )
        return True, rank, world_size, local_rank, dev
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, 0, device


def _ensure_regional_dynamo_limits(min_limit: int = 64, min_accum: int = 512) -> None:
    """Raise TorchDynamo cache/recompile limits for regional compilation across heterogeneous blocks.

    When `drop_path_rate > 0`, up to 22 blocks of the same class (`CausalSTAttentionBlock` or
    `CausalSTHyena2D1DBlock`) share one `forward_clip.__code__` object with distinct scalar
    `drop_path_prob` guards (up to 44 entries in 2-stage `T=4 -> T=8`). Raising the default limit
    of 8 prevents silent eager fallback on deeper blocks while keeping Inductor kernel reuse intact.
    """
    dyn = getattr(torch, "_dynamo", None)
    cfg = getattr(dyn, "config", None)
    if cfg is None:
        return
    if hasattr(cfg, "recompile_limit"):
        cfg.recompile_limit = max(int(cfg.recompile_limit), int(min_limit))
    if hasattr(cfg, "cache_size_limit"):
        cfg.cache_size_limit = max(int(cfg.cache_size_limit), int(min_limit))
    if hasattr(cfg, "accumulated_cache_size_limit"):
        cfg.accumulated_cache_size_limit = max(int(cfg.accumulated_cache_size_limit), int(min_accum))


def _apply_regional_compile(
    wrapper: DistillTrainWrapper,
    mode: str,
    fullgraph: bool = False,
    dynamo_min_limit: int = 64,
    dynamo_min_accum: int = 512,
) -> int:
    """Apply PyTorch Regional Compilation in-place to repeated student & projector submodules.

    Compiling each repeated Transformer/Hyena block, FPN neck, mask encoder/decoder, fixed-shape
    propagator projections, and feature projectors individually avoids unrolling the 8-frame
    growing-memory VOS loop into a 10,000-node monolithic graph (cutting compile time >10x while
    fusing >85% of training FLOPs with zero state_dict key mutation). Variable-res validation runs
    under `torch.compiler.set_stance("force_eager")` with training cache preservation so it
    triggers 0 steady-state recompiles.
    """
    _ensure_regional_dynamo_limits(min_limit=dynamo_min_limit, min_accum=dynamo_min_accum)
    compiled_count = 0
    student = wrapper.student

    def _compile_sub(mod: Optional[nn.Module], dynamic: bool = False) -> None:
        nonlocal compiled_count
        if mod is None:
            return
        # `CausalSTHyena2D1DBlock` & `CausalSTAttentionBlock` are invoked via `.forward_clip(...)`
        # directly (without overriding `nn.Module.forward`), so compile `.forward_clip` in that case!
        if type(mod).forward is nn.Module.forward and hasattr(mod, "forward_clip"):
            mod.forward_clip = torch.compile(  # type: ignore[method-assign]
                mod.forward_clip,
                mode=mode,
                fullgraph=fullgraph,
                dynamic=dynamic,
            )
        else:
            mod.compile(mode=mode, fullgraph=fullgraph, dynamic=dynamic)
        compiled_count += 1

    backbone = getattr(student, "backbone", None)
    if backbone is not None:
        blocks = getattr(backbone, "blocks", None)
        if isinstance(blocks, nn.ModuleList):
            for blk in blocks:
                _compile_sub(blk)
        stages = getattr(backbone, "stages", None)
        if isinstance(stages, nn.ModuleList):
            for stg in stages:
                if isinstance(stg, (nn.ModuleList, nn.Sequential)):
                    for blk in stg:
                        _compile_sub(blk)
                else:
                    _compile_sub(stg)
        downsamples = getattr(backbone, "downsamples", None)
        if isinstance(downsamples, nn.ModuleList):
            for ds in downsamples:
                _compile_sub(ds)

    for attr in ("neck", "mask_encoder", "mask_decoder"):
        _compile_sub(getattr(student, attr, None))

    propagator = getattr(student, "propagator", None)
    if propagator is not None:
        for attr in ("key_enc", "query_enc", "sensory_gru", "sensory_fuse"):
            _compile_sub(getattr(propagator, attr, None))

    if wrapper.projectors is not None:
        _compile_sub(wrapper.projectors)
    if wrapper.aux_projectors is not None:
        _compile_sub(wrapper.aux_projectors)
    if wrapper.s8_projector is not None:
        _compile_sub(wrapper.s8_projector)

    return compiled_count


def _compile_module(
    mod: nn.Module,
    compile_mode: str,
    fullgraph: bool = False,
    compile_scope: str = "regional",
    dynamo_min_limit: int = 64,
    dynamo_min_accum: int = 512,
) -> nn.Module:
    mode = str(compile_mode or "none").lower().strip()
    if mode in ("none", "off", "eager", "false", "0", ""):
        return mod
    if mode == "true":
        mode = "default"
    scope = str(compile_scope or "regional").lower().strip()
    if scope == "regional" and isinstance(mod, DistillTrainWrapper):
        n_comp = _apply_regional_compile(
            mod,
            mode=mode,
            fullgraph=fullgraph,
            dynamo_min_limit=dynamo_min_limit,
            dynamo_min_accum=dynamo_min_accum,
        )
        if n_comp > 0:
            return mod
    return torch.compile(mod, mode=mode, fullgraph=fullgraph)


def _wrap_ddp_and_compile(
    wrapper: DistillTrainWrapper,
    compile_mode: str,
    compile_fullgraph: bool,
    distributed: bool,
    local_rank: int,
    ddp_cfg: Mapping[str, Any],
    force_find_unused: bool = False,
    will_use_no_sync: bool = False,
    compile_scope: str = "regional",
    dynamo_min_limit: int = 64,
    dynamo_min_accum: int = 512,
) -> nn.Module:
    """Wrap `DistillTrainWrapper` with optional `torch.compile` (regional or full) and tuned `DDP`.

    Note: PyTorch DDP `static_graph=True` conflicts with `no_sync()` during gradient
    accumulation (`reducer.cpp: expect_autograd_hooks_`), so `static_graph` is enabled
    only when `not will_use_no_sync` and `not find_unused_parameters`.
    """
    mod: nn.Module = _compile_module(
        wrapper,
        compile_mode=compile_mode,
        fullgraph=compile_fullgraph,
        compile_scope=compile_scope,
        dynamo_min_limit=dynamo_min_limit,
        dynamo_min_accum=dynamo_min_accum,
    )
    if not distributed:
        return mod
    find_unused = bool(force_find_unused or ddp_cfg.get("find_unused_parameters", False))
    static_graph = (
        bool(ddp_cfg.get("static_graph", False))
        and (not find_unused)
        and (not will_use_no_sync)
    )
    first_param = next(mod.parameters(), None)
    is_cuda_mod = (first_param is not None) and (first_param.device.type == "cuda")
    ddp_kwargs: Dict[str, Any] = {
        "bucket_cap_mb": int(ddp_cfg.get("bucket_cap_mb", 50)),
        "gradient_as_bucket_view": bool(ddp_cfg.get("gradient_as_bucket_view", True)),
        "find_unused_parameters": find_unused,
        "static_graph": static_graph,
    }
    if is_cuda_mod:
        ddp_kwargs["device_ids"] = [local_rank]
        ddp_kwargs["output_device"] = local_rank
    return DDP(mod, **ddp_kwargs)


def _build_and_restore_ema_tracker(
    raw_model: nn.Module,
    ema_cfg: Optional[Mapping[str, Any]],
    resume_ema_state: Optional[Mapping[str, Any]] = None,
) -> Optional[MultiEMATracker]:
    """Construct `MultiEMATracker` AFTER checkpoint load & DDP broadcast sync (`128M-P1-11` fix).

    When `resume_ema_state` is supplied, restores saved shadow weights cleanly on top of the
    DDP-synchronized tracker so all ranks start bit-identically even under per-rank RNG seeds.
    """
    tracker = build_multi_ema_from_config(raw_model, ema_cfg)
    if tracker is not None and resume_ema_state is not None:
        tracker.load_state_dict(resume_ema_state)
    return tracker


def _release_teacher_module(mod: Optional[nn.Module]) -> None:
    """Clear any static FFT caches on a dropped teacher inside an isolated stack frame (`128M-P1-17` fix)."""
    if mod is None:
        return
    orig = getattr(mod, "_orig_mod", mod)
    clr = getattr(orig, "clear_static_filter_cache", None)
    if callable(clr):
        clr()
    clr_outer = getattr(mod, "clear_static_filter_cache", None)
    if callable(clr_outer) and clr_outer is not clr:
        clr_outer()


def _resolve_resume_epochs(
    ckpt: Mapping[str, Any],
    *,
    resume_progress: float,
    teacher_stop_frac: float,
) -> Tuple[int, int]:
    """Resolve `(resume_epoch, resume_epoch_post_drop)` on resume (`W23-RESUME-1` fix).

    Advances `resume_epoch_post_drop` by `+1` whenever resuming at or past `teacher_stop_frac`
    so mid-Stage-2 `stage2_stepup` runs never replay Stage-2 epoch 0 from batch 0.
    """
    r_epoch = int(ckpt.get("epoch", 0)) + 1
    raw_post = ckpt.get("epoch_post_drop")
    if raw_post is None:
        r_post = r_epoch
    else:
        r_post = int(raw_post)
        if float(teacher_stop_frac) <= 0.0 or float(resume_progress) >= float(teacher_stop_frac):
            r_post += 1
    return r_epoch, r_post


def _load_existing_periodic_full_eval_records(
    run_dir: Path,
    *,
    max_step: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Reload pre-resume `periodic_full_eval/step*.json` summaries sorted by step (`W23-RESUME-2` fix)."""
    pfe_dir = run_dir / "periodic_full_eval"
    if not pfe_dir.is_dir():
        return []
    by_step: Dict[int, Dict[str, Any]] = {}
    for p in sorted(pfe_dir.glob("step*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict) or "step" not in raw:
            continue
        try:
            step_val = int(raw["step"])
        except (TypeError, ValueError):
            continue
        if max_step is not None and step_val > int(max_step):
            continue
        by_step[step_val] = {k: v for k, v in raw.items() if k != "results"}
    return [by_step[s] for s in sorted(by_step)]


def _resolve_stage2_stepup_config(
    d_cfg: Mapping[str, Any],
    t_cfg: Mapping[str, Any],
    *,
    crop_hw: Tuple[int, int],
    clip_len: int,
    batch_size: int,
    grad_accum: int,
    teacher_stop_frac: float,
) -> Dict[str, Any]:
    """Validate and resolve optional Stage-2 post-teacher resolution / clip-length step-up."""
    raw_s2_hw = d_cfg.get("stage2_img_size")
    if raw_s2_hw is not None:
        if not isinstance(raw_s2_hw, (list, tuple)) or len(raw_s2_hw) != 2:
            raise ValueError(f"data.stage2_img_size must be a 2-element [H, W] sequence, got {raw_s2_hw!r}")
        s2_h, s2_w = int(raw_s2_hw[0]), int(raw_s2_hw[1])
        if s2_h < 32 or s2_w < 32:
            raise ValueError(f"data.stage2_img_size dims must be >= 32, got {(s2_h, s2_w)}")
        s2_crop_hw = (s2_h, s2_w)
    else:
        s2_crop_hw = crop_hw

    raw_s2_t = d_cfg.get("stage2_num_frames")
    if raw_s2_t is not None:
        s2_clip_len = int(raw_s2_t)
        if s2_clip_len < 4:
            raise ValueError(
                f"Video-native requirement violated: data.stage2_num_frames must be >= 4, got {s2_clip_len}"
            )
    else:
        s2_clip_len = clip_len

    raw_s2_bs = t_cfg.get("stage2_batch_size")
    if raw_s2_bs is not None:
        s2_bs = int(raw_s2_bs)
        if s2_bs < 1:
            raise ValueError(f"train.stage2_batch_size must be >= 1, got {s2_bs}")
    else:
        s2_bs = batch_size

    raw_s2_ga = t_cfg.get("stage2_grad_accum")
    if raw_s2_ga is not None:
        s2_ga = int(raw_s2_ga)
        if s2_ga < 1:
            raise ValueError(f"train.stage2_grad_accum must be >= 1, got {s2_ga}")
    else:
        s2_ga = grad_accum

    requested = (
        s2_crop_hw != crop_hw
        or s2_clip_len != clip_len
        or s2_bs != batch_size
        or s2_ga != grad_accum
    )
    enabled = requested and (float(teacher_stop_frac) < 1.0)
    shape_changed = enabled and (
        s2_crop_hw != crop_hw or s2_clip_len != clip_len or s2_bs != batch_size
    )
    return {
        "requested": requested,
        "enabled": enabled,
        "shape_changed": shape_changed,
        "crop_hw": s2_crop_hw,
        "clip_len": s2_clip_len,
        "batch_size": s2_bs,
        "grad_accum": s2_ga,
    }


@torch.no_grad()
def _prewarm_stage2_caches(
    raw_model: nn.Module,
    stage2_clip_len: int,
    stage2_crop_hw: Tuple[int, int],
    device: torch.device,
    use_bf16: bool,
) -> None:
    """Eagerly pre-extend SIREN grid_cache & RoPE/mask caches to Stage-2 shape before compiled forward.

    Prevents in-graph `grid_cache` / `L_cache_per_axis` mutation during the first compiled Stage-2
    step (eliminating double-recompiles) and frees stale Stage-1 cached mask/filter buffers so
    `_preserve_training_caches` automatically protects the Stage-2 shape during subsequent evals.
    """
    clear_fn = getattr(raw_model, "clear_static_filter_cache", None)
    if callable(clear_fn):
        clear_fn()

    st_blocks_mod = sys.modules.get("src.models.st_blocks")
    if st_blocks_mod is not None:
        mc = getattr(st_blocks_mod, "_BLOCK_CAUSAL_MASK_CACHE", None)
        if isinstance(mc, dict):
            mc.clear()
        rc = getattr(st_blocks_mod, "_SPATIAL_ROPE_ANGLES_CACHE", None)
        if isinstance(rc, dict):
            rc.clear()

    eager_ctx = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else nullcontext()
    )
    was_training = raw_model.training
    raw_model.eval()
    try:
        dummy = torch.zeros(
            (1, int(stage2_clip_len), 3, int(stage2_crop_hw[0]), int(stage2_crop_hw[1])),
            device=device,
            dtype=torch.float32,
        )
        with eager_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _ = raw_model.forward_features_only(dummy)
        del dummy
    finally:
        if callable(clear_fn):
            clear_fn()
        raw_model.train(was_training)
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _resolve_eval_manifests(e_cfg: Mapping[str, Any], default_data_root: str) -> List[Tuple[str, str, str]]:
    """Return list of `(key, manifest_path, data_root)` for all configured & existing eval sets."""
    specs = [
        ("davis17", "val_davis_manifest", "val_davis_data_root"),
        ("mose_dev", "val_mose_manifest", "val_mose_data_root"),
        ("ytvos19_dev", "val_ytvos_manifest", "val_ytvos_data_root"),
        ("autolabel", "val_autolabel_manifest", "val_autolabel_data_root"),
        ("autolabel_v2", "val_autolabel_v2_manifest", "val_autolabel_v2_data_root"),
    ]
    out: List[Tuple[str, str, str]] = []
    for key, m_key, dr_key in specs:
        mpath = e_cfg.get(m_key)
        if mpath and Path(str(mpath)).is_file():
            droot = str(e_cfg.get(dr_key) or default_data_root)
            out.append((key, str(mpath), droot))
    return out


def _apply_ema_mode_override(cfg: Dict[str, Any], ema_mode: str) -> None:
    """Apply `--ema-mode` CLI shortcut cleanly onto `cfg['ema']`."""
    m = ema_mode.strip().lower()
    ema_cfg = cfg.setdefault("ema", {})
    if m in ("none", "off", "disabled"):
        ema_cfg["enabled"] = False
        return
    ema_cfg["enabled"] = True
    if m == "multi":
        ema_cfg.pop("variants", None)
        for k in ("mode", "decay", "gamma", "sigma_rel"):
            ema_cfg.pop(k, None)
        return
    if m in ("fast_multi", "multi_fast"):
        ema_cfg["variants"] = [
            {"name": "power_s02", "mode": "power", "sigma_rel": 0.02},
            {"name": "power_s03", "mode": "power", "sigma_rel": 0.03},
            {"name": "power_s05", "mode": "power", "sigma_rel": 0.05},
            {"name": "warmup_995", "mode": "warmup", "decay": 0.995, "warmup_offset": 10.0},
        ]
        return
    if m in ("fast_multi_swa", "multi_fast_swa"):
        ema_cfg["variants"] = [
            {"name": "power_s015", "mode": "power", "sigma_rel": 0.015},
            {"name": "power_s02", "mode": "power", "sigma_rel": 0.02},
            {"name": "power_s03", "mode": "power", "sigma_rel": 0.03},
            {"name": "power_s05", "mode": "power", "sigma_rel": 0.05},
            {"name": "swa_stage2", "mode": "swa_stage2", "start_frac": 0.65},
        ]
        return
    if m in ("fast_multi_swa85", "multi_fast_swa85"):
        ema_cfg["variants"] = [
            {"name": "power_s015", "mode": "power", "sigma_rel": 0.015},
            {"name": "power_s02", "mode": "power", "sigma_rel": 0.02},
            {"name": "power_s03", "mode": "power", "sigma_rel": 0.03},
            {"name": "swa_85", "mode": "swa_stage2", "start_frac": 0.85},
            {"name": "swa_90", "mode": "swa_stage2", "start_frac": 0.90},
        ]
        return
    if m in ("hexa_swa", "hexa_power_swa"):
        ema_cfg["variants"] = [
            {"name": "power_s010", "mode": "power", "sigma_rel": 0.010},
            {"name": "power_s015", "mode": "power", "sigma_rel": 0.015},
            {"name": "power_s02", "mode": "power", "sigma_rel": 0.02},
            {"name": "power_s03", "mode": "power", "sigma_rel": 0.03},
            {"name": "swa_75", "mode": "swa_stage2", "start_frac": 0.75},
            {"name": "swa_85", "mode": "swa_stage2", "start_frac": 0.85},
            {"name": "swa_90", "mode": "swa_stage2", "start_frac": 0.90},
        ]
        return
    if m == "swa_stage2":
        ema_cfg["variants"] = [{"name": "swa_stage2", "mode": "swa_stage2", "start_frac": 0.65}]
        return
    if m.startswith("swa_stage2:"):
        val = float(m.split(":", 1)[1])
        ema_cfg["variants"] = [{"name": f"swa_s2_{int(round(val * 100)):02d}", "mode": "swa_stage2", "start_frac": val}]
        return
    if m.startswith("power:"):
        val = float(m.split(":", 1)[1])
        ema_cfg["variants"] = [{"name": f"power_{val:g}", "mode": "power", "gamma": val}]
        return
    if m.startswith("sigma:"):
        val = float(m.split(":", 1)[1])
        ema_cfg["variants"] = [{"name": f"power_s{int(round(val * 100)):02d}", "mode": "power", "sigma_rel": val}]
        return
    if m.startswith("warmup:"):
        val = float(m.split(":", 1)[1])
        ema_cfg["variants"] = [{"name": f"warmup_{val:g}", "mode": "warmup", "decay": val}]
        return
    if m.startswith("constant:"):
        val = float(m.split(":", 1)[1])
        ema_cfg["variants"] = [{"name": f"const_{val:g}", "mode": "constant", "decay": val}]
        return
    if m in ("power", "warmup", "constant"):
        ema_cfg["variants"] = [{"name": m, "mode": m}]
        return
    raise ValueError(
        f"Unrecognized --ema-mode={ema_mode!r}; expected 'multi', 'none', 'power:<gamma>', "
        "'sigma:<sigma_rel>', 'warmup:<decay>', or 'constant:<decay>'"
    )


def main() -> None:
    _ensure_home_caches()

    parser = argparse.ArgumentParser(description="Fixed-Wall-Clock DDP Video Distillation Trainer")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--run-dir", type=str, required=True, help="Output directory for logs & checkpoints")
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--teacher", type=str, default=None, help="Teacher model ID, 'mock', or 'none'")
    parser.add_argument("--aux-teacher", type=str, default=None, help="Optional aux semantic teacher ID (e.g. DINOv2-L), 'mock', or 'none'")
    parser.add_argument("--time-budget-sec", type=float, default=None, help="Strict synchronized pure training budget (sec)")
    parser.add_argument("--total-steps", type=int, default=None, help="Optional hard step cap (or budget if time-budget-sec=0)")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-GPU microbatch size")
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--optimizer", type=str, default=None, help="Optimizer: adamw | muon")
    parser.add_argument("--muon-lr", type=float, default=None, help="Optional Muon LR override (defaults to train.lr)")
    parser.add_argument("--muon-wd", type=float, default=None, help="Decoupled Muon weight decay override (defaults to train.weight_decay)")
    parser.add_argument("--adamw-wd", type=float, default=None, help="Aux-AdamW (and AdamW) weight decay override")
    parser.add_argument("--weight-decay", type=float, default=None, help="Alias for --adamw-wd (sets train.weight_decay)")
    parser.add_argument("--muon-momentum", type=float, default=None, help="Muon Nesterov momentum beta (default 0.95)")
    parser.add_argument("--muon-precond", type=str, default=None, help="Muon Step-0 NS preconditioner: none | aol | specnorm")
    parser.add_argument("--muon-nesterov-alpha", type=float, default=None, help="Zero-buffer MARS-alpha lookahead (default 1.0; 0.50 for MARS-alpha)")
    parser.add_argument("--muon-scale-mode", type=str, default=None, help="Muon aspect/width scaling: spectral | mup (default spectral)")
    parser.add_argument("--muon-mup-d-ref", type=int, default=None, help="Dual-width Spectral-muP anchor dim (default 768)")
    parser.add_argument("--adamw-cautious", action="store_true", help="Enable zero-extra-VRAM Cautious-AdamW masking (Liang et al. 2024)")
    parser.add_argument("--muon-include-conv1x1", type=int, default=None, help="Include hidden 1x1 Conv2d in Muon (0|1)")
    parser.add_argument("--lr-schedule", type=str, default=None, help="LR schedule: cosine | wsd")
    parser.add_argument("--wsd-decay-frac", type=float, default=None, help="WSD trailing decay fraction (e.g. 0.35)")
    parser.add_argument("--wsd-decay-type", type=str, default=None, help="WSD decay curve: cosine | sqrt | linear")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stage1-frac", type=float, default=None)
    parser.add_argument("--stage-mem-start", type=float, default=None, help="3-stage progressive mem KD transition frac")
    parser.add_argument("--teacher-stop-frac", type=float, default=None)
    parser.add_argument("--teacher-decay-mode", type=str, choices=["step", "cosine"], default=None, help="Opt-in Wave-20 smooth cosine teacher weight tapering (step | cosine, default step)")
    parser.add_argument("--teacher-taper-start", type=float, default=None, help="Wave-20 progress fraction where cosine teacher tapering begins (default 0.45)")
    parser.add_argument("--teacher-mode", type=str, choices=["features_only", "full_video"], default=None, help="Opt-in Wave-21 explicit teacher mode override (features_only | full_video)")
    parser.add_argument("--teacher-logit-weight", type=float, default=None, help="Opt-in Wave-21 online SAM-2.1 soft-mask logit KD weight (>= 0.0; propagates to stage1/mem_stage when > 0)")
    parser.add_argument("--teacher-features-only", type=int, default=None)
    parser.add_argument("--teacher-hw", nargs=2, type=int, default=None, metavar=("H", "W"), help="Override SAM-2.1 teacher input resolution H W (e.g. 448 768)")
    parser.add_argument("--teacher-s8-weight", type=float, default=None, help="Zero-extra-FLOP SAM-2.1 high-res s8 KD weight (default 0.0)")
    parser.add_argument("--img-size", nargs=2, type=int, default=None, metavar=("H", "W"), help="Override training crop resolution H W (e.g. 448 768 or 512 896)")
    parser.add_argument("--num-frames", type=int, default=None, help="Override training clip length T (e.g. 8, 12, 16; >= 4)")
    parser.add_argument("--ref-hw", nargs=2, type=int, default=None, metavar=("H", "W"), help="Optional explicit model SIREN/RoPE ref_hw H W (auto-preserved from --init-from ckpt when omitted)")
    parser.add_argument("--stage2-img-size", nargs=2, type=int, default=None, metavar=("H", "W"), help="Post-teacher Stage-2 resolution H W (e.g. 448 768)")
    parser.add_argument("--stage2-num-frames", type=int, default=None, help="Post-teacher Stage-2 clip length T (e.g. 12; >= 4)")
    parser.add_argument("--stage2-batch-size", type=int, default=None, help="Optional post-teacher Stage-2 per-GPU microbatch size")
    parser.add_argument("--stage2-grad-accum", type=int, default=None, help="Optional post-teacher Stage-2 grad accum steps")
    parser.add_argument("--logit-schedule", type=str, default=None)
    parser.add_argument("--logit-min-ratio", type=float, default=None)
    parser.add_argument("--drop-path-rate", type=float, default=None)
    parser.add_argument("--max-stride", type=int, default=None, help="Max temporal frame sampling stride")
    parser.add_argument("--temporal-stride-mix", action="store_true", help="Enable opt-in multi-stride mixture {1,2,3,4} preserving frame-0 visibility")
    parser.add_argument("--tiny-zoom-prob", type=float, default=None, help="Opt-in tiny-target 1.35-1.80x zoom-in prob (default 0.0)")
    parser.add_argument("--scale-jitter-prob", type=float, default=None, help="Opt-in Causal ROI-Zoom / wide scale-jitter prob (default 0.0)")
    parser.add_argument("--prompt-part-drop-prob", type=float, default=None, help="Opt-in tiny-guarded frame-0 prompt outer-slice drop prob (default 0.0)")
    parser.add_argument("--synth-occlusion-prob", type=float, default=None, help="Opt-in Wave-15 realistic mid-clip distractor-patch occlusion & re-entry prob (default 0.0)")
    parser.add_argument("--camera-affine-prob", type=float, default=None, help="Opt-in Wave-22 aug-lab video augmentation prob data.camera_affine_prob (default 0.0)")
    parser.add_argument("--copy-paste-prob", type=float, default=None, help="Opt-in Wave-22 aug-lab video augmentation prob data.copy_paste_prob (default 0.0)")
    parser.add_argument("--video-photo-aug-prob", type=float, default=None, help="Opt-in Wave-22 aug-lab video augmentation prob data.video_photo_aug_prob (default 0.0)")
    parser.add_argument("--grayscale-prob", type=float, default=None, help="Opt-in Wave-22 aug-lab video augmentation prob data.grayscale_prob (default 0.0)")
    parser.add_argument("--temporal-color-drift-prob", type=float, default=None, help="Opt-in Wave-22 aug-lab video augmentation prob data.temporal_color_drift_prob (default 0.0)")
    parser.add_argument("--video-degrade-prob", type=float, default=None, help="Opt-in Wave-22 aug-lab video augmentation prob data.video_degrade_prob (default 0.0)")
    parser.add_argument("--var-stride-prob", type=float, default=None, help="Opt-in Wave-22 aug-lab video augmentation prob data.var_stride_prob (default 0.0)")
    parser.add_argument("--prompt-mask-jitter-prob", type=float, default=None, help="Opt-in Wave-22 aug-lab video augmentation prob data.prompt_mask_jitter_prob (default 0.0)")
    parser.add_argument("--occluder-sweep-prob", type=float, default=None, help="Opt-in Wave-23 aug-lab moving partial-occluder sweep prob data.occluder_sweep_prob (default 0.0)")
    parser.add_argument("--copy-paste-max-pastes", type=int, default=None, help="Opt-in Wave-23 aug-lab multi-paste crowd max donor pastes data.copy_paste_max_pastes (default 1)")
    parser.add_argument("--copy-paste-peer-scale-prob", type=float, default=None, help="Opt-in Wave-23 aug-lab peer-scale crossing copy-paste prob data.copy_paste_peer_scale_prob (default 0.0)")
    parser.add_argument("--adaptive-source-aug", action="store_true", help="Opt-in Wave-23 aug-lab source-adaptive per-dataset aug scaling data.adaptive_source_aug (default false)")
    parser.add_argument("--temporal-boomerang-prob", type=float, default=None, help="Opt-in Wave-23 aug-lab non-repeating boomerang turnaround sampling prob data.temporal_boomerang_prob (default 0.0)")
    parser.add_argument("--lookalike-paste-prob", type=float, default=None, help="Opt-in Wave-20 identical-lookalike distractor copy-paste prob onto pure BG pixels (default 0.0)")
    parser.add_argument("--source-weights", type=str, default=None, help="Opt-in Wave-16 training-split source multipliers (e.g. 'mose:2.5,davis:1.5,autolabel:1.5'; '' disables)")
    parser.add_argument("--random-occlude-prob", type=float, default=None, help="GPU non-prompt frame occlusion prob")
    parser.add_argument("--empty-max-logit-weight", type=float, default=None, help="Opt-in empty-frame max-logit calibration weight (default 0.0)")
    parser.add_argument("--empty-max-logit-margin", type=float, default=None, help="Empty-frame max-logit softplus margin (default 1.0)")
    parser.add_argument("--boundary-loss-weight", type=float, default=None, help="Opt-in morphological boundary-band GT loss weight (default 0.0)")
    parser.add_argument("--boundary-kernel", type=int, default=None, help="Morphological boundary-band odd kernel size (default 5)")
    parser.add_argument("--boundary-tversky-beta", type=float, default=None, help="Opt-in Wave-29 P3 boundary-band recall-balanced Tversky beta in (0, 1) (default 0.50 = legacy SoftDice)")
    parser.add_argument("--boundary-focal-gamma", type=float, default=None, help="Opt-in Wave-29 P3 boundary-band Focal-Tversky exponent gamma > 0 (default 1.0 = legacy non-focal)")
    parser.add_argument("--tiny-obj-loss-boost", type=float, default=None, help="Opt-in small-object (<2.5%% area) GT loss boost cap (default 1.0)")
    parser.add_argument("--tiny-obj-area-thresh", type=float, default=None, help="Small-object area threshold for loss boost (default 0.025)")
    parser.add_argument("--aux-pass1-weight", type=float, default=None, help="Opt-in Wave-15 Pass-1 coarse-mask & margin-uncertainty aux loss weight (default 0.0)")
    parser.add_argument("--aux-pass1-unc-boost", type=float, default=None, help="Wave-15 Pass-1 margin-uncertainty BCE focus boost (default 2.0)")
    parser.add_argument("--iou-head-weight", type=float, default=None, help="Opt-in Wave-17 pred_iou SmoothL1 quality head weight (default 0.0)")
    parser.add_argument("--iou-head-beta", type=float, default=None, help="Wave-17 pred_iou SmoothL1 beta (default 0.1)")
    parser.add_argument("--occ-head-weight", type=float, default=None, help="Opt-in Wave-17 pred_occ symmetric Focal-BCE visibility head weight (default 0.0)")
    parser.add_argument("--occ-head-focal-gamma", type=float, default=None, help="Wave-17 pred_occ symmetric focal gamma (default 2.0)")
    parser.add_argument("--occ-head-focal-gamma-neg", type=float, default=None, help="Opt-in Wave-29 asymmetric negative-class focal gamma for pred_occ (None = symmetric occ_head_focal_gamma)")
    parser.add_argument("--occ-iou-alpha", type=float, default=None, help="Opt-in Wave-29 RF-DETR IA-BCE/QFL IoU target blend alpha in [0, 1] for pred_occ (default 0.0)")
    parser.add_argument("--empty-softcap-tau", type=float, default=None, help="Opt-in Wave-29 smooth tanh soft-cap tau for empty-frame max-logit loss (0.0 = legacy unbounded softplus)")
    parser.add_argument("--ohem-visible-only", nargs="?", const=True, type=_parse_bool_arg, default=None, help="Opt-in Wave-29 exclude all-absent frames from full-res OHEM CE (default false)")
    parser.add_argument("--dice-visible-only", nargs="?", const=True, type=_parse_bool_arg, default=None, help="Opt-in Wave-29 exclude absent objects from SoftDice denominator/numerator (default false)")
    parser.add_argument("--ddp-sync-loss-denom", nargs="?", const=True, type=_parse_bool_arg, default=None, help="Opt-in Wave-29 sync valid loss denominators across DDP ranks via fused all_reduce (default false)")
    parser.add_argument("--distractor-margin-weight", type=float, default=None, help="Opt-in Wave-17 hard-distractor cosine margin loss weight (default 0.0)")
    parser.add_argument("--distractor-margin", type=float, default=None, help="Wave-17 hard-distractor cosine margin (default 0.25)")
    parser.add_argument("--distractor-topk", type=int, default=None, help="Wave-17 hardest non-void negative pixels per object (default 32)")
    parser.add_argument("--multimask-oracle-weight", type=float, default=None, help="Opt-in Wave-18 SAM-2.1 Multi-Mask WTA Oracle Loss weight (default 0.0)")
    parser.add_argument("--multimask-iou-weight", type=float, default=None, help="Wave-18 all-M IoU SmoothL1 weight inside multimask loss (default 0.5)")
    parser.add_argument("--multimask-iou-beta", type=float, default=None, help="Wave-18 multimask IoU SmoothL1 beta (default 0.1)")
    parser.add_argument("--hard-frame-mine-alpha", type=float, default=None, help="Opt-in Wave-19 Online Hard-Frame Mining strength alpha (default 0.0; detached per-frame clamp(1+a*(L_f/mean-1), 0.5, 2.5))")
    parser.add_argument("--tversky-beta", type=float, default=None, help="Opt-in Wave-20 recall-balanced Tversky-Dice beta in (0, 1) (default 0.50 = exact standard Soft Dice)")
    parser.add_argument("--reentry-aux-weight", type=float, default=None, help="Opt-in Wave-29 P2 s=16 spatial Focal BCE aux weight on reentry_logits_16 (default 0.0)")
    parser.add_argument("--self-kd-ckpt", type=str, default=None, help="Opt-in Wave-18 frozen 128M champion ckpt path for Born-Again / Cross-Family logit self-KD")
    parser.add_argument("--self-kd-arch", type=str, default=None, help="Optional arch override for --self-kd-ckpt (auto-read from ckpt when omitted)")
    parser.add_argument("--self-kd-ckpt2", type=str, default=None, help="Opt-in Wave-19 2nd frozen heterogeneous champion ckpt path for Dual-Champion soft-prob ensemble self-KD")
    parser.add_argument("--self-kd-arch2", type=str, default=None, help="Optional arch override for --self-kd-ckpt2 (auto-read from ckpt2 when omitted)")
    parser.add_argument("--self-kd-tta-hflip", action="store_true", help="Opt-in Wave-22: distill toward the H-flip TTA average of the frozen self-KD teacher (2 eager teacher passes, orig + unflipped-flip, prob-averaged at alpha=0.5)")
    parser.add_argument("--consistency-weight", type=float, default=None, help="Opt-in Wave-22 persistent EMA-teacher mask-logit consistency weight (default 0.0 = OFF; stays active after teacher_stop_frac)")
    parser.add_argument("--consistency-teacher", type=str, default=None, help="Wave-22 consistency teacher spec 'ema:<shadow>' (default 'ema:power_s02')")
    parser.add_argument("--consistency-hflip", type=_parse_bool_arg, default=None, help="Wave-22: use the EMA teacher's H-flip TTA average as consistency target (true|false, default false)")
    parser.add_argument("--consistency-start-frac", type=float, default=None, help="Wave-22 consistency start progress fraction (default 0.0)")
    parser.add_argument("--consistency-datasets", type=str, default=None, help="Wave-22: comma-separated dataset names to apply consistency to (default: all)")
    parser.add_argument("--self-kd-ens-alpha", type=float, default=None, help="Wave-19 Dual-Champion ensemble blend weight for primary --self-kd-ckpt (default 0.5)")
    parser.add_argument("--self-kd-logit-weight", type=float, default=None, help="Opt-in Wave-18 frozen-champion logit self-KD weight (default 0.0)")
    parser.add_argument("--self-kd-temp", type=float, default=None, help="Wave-18 frozen-champion logit self-KD temperature (default 2.0)")
    parser.add_argument("--train-fifo-size", type=int, default=None, help="Opt-in Wave-18 training-only short spatial FIFO cap (0 = legacy max_recent_frames)")
    parser.add_argument("--eval-hmm-bayes", action="store_true", help="Enable zero-train-cost HMM-Bayes temporal gating at evaluation")
    parser.add_argument(
        "--hmm-mode",
        type=str,
        default=None,
        choices=("causal_v3b", "causal", "offline"),
        help="Wave-25 HMM filtering mode when --eval-hmm-bayes is set (default causal_v3b = strictly forward-only, 0 future leak)",
    )
    parser.add_argument("--hmm-stay-prob", type=float, default=None, help="HMM-Bayes self-transition stay_prob (default 0.80)")
    parser.add_argument("--hmm-gamma", type=float, default=None, help="HMM-Bayes probability-product exponent gamma (default 0.50)")
    parser.add_argument("--hmm-presence-topk", type=int, default=None, help="HMM-Bayes top-k spatial pixels for presence logit (default 16)")
    parser.add_argument("--hmm-thresh", type=float, default=None, help="HMM-Bayes Bayesian gating threshold (default 0.50)")
    parser.add_argument("--hmm-use-learned-occ", type=_parse_bool_arg, default=None, help="Use Wave-17 learned pred_occ visibility logits for HMM-Bayes when available (true|false, default true)")
    parser.add_argument("--eval-tta-hflip", action="store_true", help="Enable zero-train-cost streaming horizontal-flip probability TTA at eval")
    parser.add_argument("--eval-tta-scales", type=str, default=None, help="Opt-in comma-separated streaming multi-scale TTA scales (default '1.0', e.g. '1.0,1.15')")
    parser.add_argument("--eval-roi-zoom-v3", action="store_true", help="Opt-in Wave-25 zero-train-cost causal Pass-1-tracked 3-tier tiny-object (0 < a0 < 1%%) ROI-Zoom-v3")
    parser.add_argument("--eval-pad16", action="store_true", help="Opt-in Wave-25 M-PAD16-1 right/bottom mult-of-16 eval padding & logit crop (default off)")
    parser.add_argument("--val-every-sec", type=float, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--save-every-sec", type=float, default=None)
    parser.add_argument("--save-fork-frac", type=float, default=None, help="Opt-in Wave-25: save a co-basin Fork-After-Rewind checkpoint once progress >= this fraction in (0, 1) (0.0 = off)")
    parser.add_argument("--resume-from-fork", type=str, default=None, help="Opt-in Wave-25: branch a new run from a saved fork checkpoint (keeps this run's seed, augs, and run_dir)")
    parser.add_argument("--eval-max-videos", type=int, default=None)
    parser.add_argument("--ema-mode", type=str, default=None)
    parser.add_argument("--periodic-full-eval-every-sec", type=float, default=None, help="Opt-in Wave-23: run the full multi-dataset (5-ds) eval on the current best variant at the first validation point after every N pure-train seconds (0 = off)")
    parser.add_argument("--tbptt-chunk-len", type=int, default=None, help="Opt-in Wave-23 Chunk-Carry Truncated-BPTT chunk length (0 = off/legacy; e.g. 8 with clip_len=16 runs 8+8 TBPTT with detached carry_state)")
    parser.add_argument("--select-metric", type=str, default=None, choices=list(SELECT_METRICS), help="Opt-in Wave-22 best.ckpt / final multi-EMA selection metric: davis (legacy, default) | proxy (leak-free AL-v2 internal-val proxy) | mix (weighted davis17+proxy)")
    parser.add_argument("--select-proxy-manifest", type=str, default=None, help="Wave-22 leak-free selection proxy manifest (built by `python -m src.optim.selection_proxy build`)")
    parser.add_argument("--save-ema-soup-candidates", action="store_true", help="Opt-in Wave-21: save top-3 diverse in-run EMA/SWA shadow ckpts (swa_75, power_s015, swa_90) under ema_soup_candidates/ for free weight-space souping")
    parser.add_argument("--compile-mode", type=str, default=None)
    parser.add_argument("--compile", action="store_true", help="Alias for --compile-mode default")
    parser.add_argument("--grad-checkpointing", type=int, default=None)
    parser.add_argument("--channels-last", type=int, default=None)
    parser.add_argument("--fft-backend", type=str, default=None)
    parser.add_argument("--train-manifest", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--val-autolabel-manifest", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-strict", type=_parse_bool_arg, default=None, help="Strict state_dict loading for --init-from (true|false, default true)")
    parser.add_argument("--new-module-lr-mult", type=float, default=None, help="Opt-in Wave-21 differential LR multiplier (>0) for warm-start missing_keys (default 1.0 = exact legacy groups)")
    parser.add_argument("--backbone-lr-mult", type=float, default=None, help="Opt-in Wave-21 backbone LR multiplier (>0, overrides train.backbone_lr_scale; default 1.0)")
    parser.add_argument("--freeze-backbone-frac", type=float, default=None, help="Fraction [0,1] of run to keep backbone frozen while warming up decoder/propagator (default 0.0)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--final-full-eval", action="store_true")
    parser.add_argument("--eval-raw-all", action="store_true", help="Also run all 4 final evals on raw weights")
    args = parser.parse_args()

    cfg = _load_yaml_with_base(Path(args.config))
    cfg.setdefault("model", {})
    cfg.setdefault("teacher", {})
    cfg.setdefault("aux_teacher", {})
    cfg.setdefault("self_kd", {})
    cfg.setdefault("consistency", {})
    cfg.setdefault("data", {})
    cfg.setdefault("loss", {})
    cfg.setdefault("train", {})
    cfg.setdefault("ema", {})
    cfg.setdefault("eval", {})
    cfg.setdefault("ddp", {})

    if args.arch is not None:
        cfg["model"]["arch"] = args.arch
    if args.teacher is not None:
        cfg["teacher"]["model_id"] = args.teacher
        cfg["teacher"]["enabled"] = args.teacher.lower() not in ("none", "off", "disabled")
    if args.aux_teacher is not None:
        cfg["aux_teacher"]["model_id"] = args.aux_teacher
        cfg["aux_teacher"]["enabled"] = args.aux_teacher.lower() not in ("none", "off", "disabled")
    if args.time_budget_sec is not None:
        cfg["train"]["time_budget_sec"] = float(args.time_budget_sec)
    if args.total_steps is not None:
        cfg["train"]["total_steps"] = int(args.total_steps)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.grad_accum is not None:
        cfg["train"]["grad_accum"] = int(args.grad_accum)
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.optimizer is not None:
        cfg["train"]["optimizer"] = str(args.optimizer)
    if args.muon_lr is not None:
        cfg["train"]["muon_lr"] = float(args.muon_lr)
    if args.muon_wd is not None:
        cfg["train"]["muon_weight_decay"] = float(args.muon_wd)
    if args.adamw_wd is not None and args.weight_decay is not None and float(args.adamw_wd) != float(args.weight_decay):
        raise ValueError(
            f"Conflicting --adamw-wd ({args.adamw_wd}) and --weight-decay ({args.weight_decay}); pass only one."
        )
    if args.adamw_wd is not None:
        cfg["train"]["weight_decay"] = float(args.adamw_wd)
    elif args.weight_decay is not None:
        cfg["train"]["weight_decay"] = float(args.weight_decay)
    if args.muon_momentum is not None:
        cfg["train"]["muon_momentum"] = float(args.muon_momentum)
    if args.muon_precond is not None:
        cfg["train"]["muon_precond"] = str(args.muon_precond)
    if args.muon_nesterov_alpha is not None:
        cfg["train"]["muon_nesterov_alpha"] = float(args.muon_nesterov_alpha)
    if args.muon_scale_mode is not None:
        cfg["train"]["muon_scale_mode"] = str(args.muon_scale_mode)
    if args.muon_mup_d_ref is not None:
        cfg["train"]["muon_mup_d_ref"] = int(args.muon_mup_d_ref)
    if args.adamw_cautious:
        cfg["train"]["adamw_cautious"] = True
    if args.muon_include_conv1x1 is not None:
        cfg["train"]["muon_include_conv1x1"] = bool(args.muon_include_conv1x1)
    if args.lr_schedule is not None:
        cfg["train"]["lr_schedule"] = str(args.lr_schedule)
    if args.wsd_decay_frac is not None:
        cfg["train"]["wsd_decay_frac"] = float(args.wsd_decay_frac)
    if args.wsd_decay_type is not None:
        cfg["train"]["wsd_decay_type"] = str(args.wsd_decay_type)
    if args.seed is not None:
        cfg["train"]["seed"] = int(args.seed)
    if args.stage1_frac is not None:
        cfg["loss"]["stage1_frac"] = float(args.stage1_frac)
    if args.stage_mem_start is not None:
        cfg["loss"]["stage_mem_start"] = float(args.stage_mem_start)
    if args.teacher_stop_frac is not None:
        cfg["loss"]["teacher_stop_frac"] = float(args.teacher_stop_frac)
    if args.teacher_decay_mode is not None:
        cfg["loss"]["teacher_decay_mode"] = str(args.teacher_decay_mode)
    if args.teacher_taper_start is not None:
        cfg["loss"]["teacher_taper_start"] = float(args.teacher_taper_start)
    if args.teacher_mode is not None and args.teacher_features_only is not None:
        want_fo_mode = (args.teacher_mode == "features_only")
        if want_fo_mode != bool(args.teacher_features_only):
            raise ValueError(
                f"Conflicting --teacher-mode {args.teacher_mode!r} and --teacher-features-only {args.teacher_features_only}"
            )
    if args.teacher_mode is not None:
        cfg["teacher"]["features_only"] = (args.teacher_mode == "features_only")
    elif args.teacher_features_only is not None:
        cfg["teacher"]["features_only"] = bool(args.teacher_features_only)
    if args.teacher_logit_weight is not None:
        w_tl = float(args.teacher_logit_weight)
        if (not math.isfinite(w_tl)) or w_tl < 0.0:
            raise ValueError(f"--teacher-logit-weight must be finite and >= 0.0, got {args.teacher_logit_weight}")
        cfg["loss"]["logit_weight"] = w_tl
        raw_mem_start = cfg["loss"].get("stage_mem_start")
        has_3stage_mem = raw_mem_start is not None and float(raw_mem_start) > 0.0
        if w_tl <= 0.0:
            cfg["loss"]["stage1_logit_weight"] = 0.0
        elif has_3stage_mem:
            cfg["loss"]["mem_stage_logit_weight"] = w_tl
        elif float(cfg["loss"].get("stage1_logit_weight", 0.0)) <= 0.0:
            cfg["loss"]["stage1_logit_weight"] = w_tl
    if args.teacher_hw is not None:
        cfg["teacher"]["teacher_hw"] = [int(args.teacher_hw[0]), int(args.teacher_hw[1])]
    if args.teacher_s8_weight is not None:
        cfg["loss"]["teacher_s8_weight"] = float(args.teacher_s8_weight)
    if args.img_size is not None:
        cfg["data"]["crop_h"] = int(args.img_size[0])
        cfg["data"]["crop_w"] = int(args.img_size[1])
    if args.num_frames is not None:
        cfg["data"]["clip_len"] = int(args.num_frames)
        cfg["data"]["stage1_clip_len"] = int(args.num_frames)
    if args.ref_hw is not None:
        cfg["model"]["ref_hw"] = [int(args.ref_hw[0]), int(args.ref_hw[1])]
    if args.stage2_img_size is not None:
        cfg["data"]["stage2_img_size"] = [int(args.stage2_img_size[0]), int(args.stage2_img_size[1])]
    if args.stage2_num_frames is not None:
        cfg["data"]["stage2_num_frames"] = int(args.stage2_num_frames)
    if args.stage2_batch_size is not None:
        cfg["train"]["stage2_batch_size"] = int(args.stage2_batch_size)
    if args.stage2_grad_accum is not None:
        cfg["train"]["stage2_grad_accum"] = int(args.stage2_grad_accum)
    if args.logit_schedule is not None:
        cfg["loss"]["logit_schedule"] = str(args.logit_schedule)
    if args.logit_min_ratio is not None:
        cfg["loss"]["logit_min_ratio"] = float(args.logit_min_ratio)
    if args.drop_path_rate is not None:
        cfg["model"]["drop_path_rate"] = float(args.drop_path_rate)
    if args.max_stride is not None:
        cfg["data"]["max_stride"] = int(args.max_stride)
    if args.temporal_stride_mix:
        cfg["data"]["temporal_stride_mix"] = True
    if args.tiny_zoom_prob is not None:
        cfg["data"]["tiny_zoom_prob"] = float(args.tiny_zoom_prob)
    if args.scale_jitter_prob is not None:
        cfg["data"]["scale_jitter_prob"] = float(args.scale_jitter_prob)
    if args.prompt_part_drop_prob is not None:
        cfg["data"]["prompt_part_drop_prob"] = float(args.prompt_part_drop_prob)
    if args.synth_occlusion_prob is not None:
        cfg["data"]["synth_occlusion_prob"] = float(args.synth_occlusion_prob)
    if args.lookalike_paste_prob is not None:
        cfg["data"]["lookalike_paste_prob"] = float(args.lookalike_paste_prob)
    for _aug_k in WAVE22_AUG_PROB_KEYS:
        _aug_cli = getattr(args, _aug_k, None)
        if _aug_cli is not None:
            _aug_f = float(_aug_cli)
            if not math.isfinite(_aug_f) or not (0.0 <= _aug_f <= 1.0):
                raise ValueError(f"--{_aug_k.replace('_', '-')} must be in [0, 1], got {_aug_cli}")
            cfg["data"][_aug_k] = _aug_f
    for _aug_k in WAVE23_AUG_PROB_KEYS:
        _aug_cli = getattr(args, _aug_k, None)
        if _aug_cli is not None:
            _aug_f = float(_aug_cli)
            if not math.isfinite(_aug_f) or not (0.0 <= _aug_f <= 1.0):
                raise ValueError(f"--{_aug_k.replace('_', '-')} must be in [0, 1], got {_aug_cli}")
            cfg["data"][_aug_k] = _aug_f
    if args.copy_paste_max_pastes is not None:
        _cpmp = int(args.copy_paste_max_pastes)
        if _cpmp < 1:
            raise ValueError(f"--copy-paste-max-pastes must be >= 1, got {args.copy_paste_max_pastes}")
        cfg["data"]["copy_paste_max_pastes"] = _cpmp
    if args.adaptive_source_aug:
        cfg["data"]["adaptive_source_aug"] = True
    if args.source_weights is not None:
        cfg["data"]["source_weights"] = str(args.source_weights)
    if args.random_occlude_prob is not None:
        cfg["data"]["random_occlude_prob"] = float(args.random_occlude_prob)
    if args.empty_max_logit_weight is not None:
        cfg["loss"]["empty_max_logit_weight"] = float(args.empty_max_logit_weight)
    if args.empty_max_logit_margin is not None:
        cfg["loss"]["empty_max_logit_margin"] = float(args.empty_max_logit_margin)
    if args.boundary_loss_weight is not None:
        cfg["loss"]["boundary_loss_weight"] = float(args.boundary_loss_weight)
    if args.boundary_kernel is not None:
        cfg["loss"]["boundary_kernel"] = int(args.boundary_kernel)
    if args.boundary_tversky_beta is not None:
        cfg["loss"]["boundary_tversky_beta"] = float(args.boundary_tversky_beta)
    if args.boundary_focal_gamma is not None:
        cfg["loss"]["boundary_focal_gamma"] = float(args.boundary_focal_gamma)
    if args.tiny_obj_loss_boost is not None:
        cfg["loss"]["tiny_obj_loss_boost"] = float(args.tiny_obj_loss_boost)
    if args.tiny_obj_area_thresh is not None:
        cfg["loss"]["tiny_obj_area_thresh"] = float(args.tiny_obj_area_thresh)
    if args.aux_pass1_weight is not None:
        cfg["loss"]["aux_pass1_weight"] = float(args.aux_pass1_weight)
    if args.aux_pass1_unc_boost is not None:
        cfg["loss"]["aux_pass1_unc_boost"] = float(args.aux_pass1_unc_boost)
    if args.iou_head_weight is not None:
        cfg["loss"]["iou_head_weight"] = float(args.iou_head_weight)
    if args.iou_head_beta is not None:
        cfg["loss"]["iou_head_beta"] = float(args.iou_head_beta)
    if args.occ_head_weight is not None:
        cfg["loss"]["occ_head_weight"] = float(args.occ_head_weight)
    if args.occ_head_focal_gamma is not None:
        cfg["loss"]["occ_head_focal_gamma"] = float(args.occ_head_focal_gamma)
    if args.occ_head_focal_gamma_neg is not None:
        cfg["loss"]["occ_head_focal_gamma_neg"] = float(args.occ_head_focal_gamma_neg)
    if args.occ_iou_alpha is not None:
        cfg["loss"]["occ_iou_alpha"] = float(args.occ_iou_alpha)
    if args.empty_softcap_tau is not None:
        cfg["loss"]["empty_softcap_tau"] = float(args.empty_softcap_tau)
    if args.ohem_visible_only is not None:
        cfg["loss"]["ohem_visible_only"] = bool(args.ohem_visible_only)
    if args.dice_visible_only is not None:
        cfg["loss"]["dice_visible_only"] = bool(args.dice_visible_only)
    if args.ddp_sync_loss_denom is not None:
        cfg["loss"]["ddp_sync_loss_denom"] = bool(args.ddp_sync_loss_denom)
    if args.distractor_margin_weight is not None:
        cfg["loss"]["distractor_margin_weight"] = float(args.distractor_margin_weight)
    if args.distractor_margin is not None:
        cfg["loss"]["distractor_margin"] = float(args.distractor_margin)
    if args.distractor_topk is not None:
        cfg["loss"]["distractor_topk"] = int(args.distractor_topk)
    if args.multimask_oracle_weight is not None:
        cfg["loss"]["multimask_oracle_weight"] = float(args.multimask_oracle_weight)
    if args.multimask_iou_weight is not None:
        cfg["loss"]["multimask_iou_weight"] = float(args.multimask_iou_weight)
    if args.multimask_iou_beta is not None:
        cfg["loss"]["multimask_iou_beta"] = float(args.multimask_iou_beta)
    if args.hard_frame_mine_alpha is not None:
        cfg["loss"]["hard_frame_mine_alpha"] = float(args.hard_frame_mine_alpha)
    if args.tversky_beta is not None:
        cfg["loss"]["tversky_beta"] = float(args.tversky_beta)
    if args.reentry_aux_weight is not None:
        cfg["loss"]["reentry_aux_weight"] = float(args.reentry_aux_weight)
    if args.self_kd_ckpt is not None:
        cfg["self_kd"]["ckpt"] = str(args.self_kd_ckpt)
    if args.self_kd_arch is not None:
        cfg["self_kd"]["arch"] = str(args.self_kd_arch)
    if args.self_kd_ckpt2 is not None:
        cfg["self_kd"]["ckpt2"] = str(args.self_kd_ckpt2)
    if args.self_kd_arch2 is not None:
        cfg["self_kd"]["arch2"] = str(args.self_kd_arch2)
    if args.self_kd_ens_alpha is not None:
        cfg["self_kd"]["ens_alpha"] = float(args.self_kd_ens_alpha)
    if args.self_kd_tta_hflip:
        cfg["self_kd"]["tta_hflip"] = True
    if (
        args.consistency_weight is not None
        or args.consistency_teacher is not None
        or args.consistency_hflip is not None
        or args.consistency_start_frac is not None
        or args.consistency_datasets is not None
    ):
        cfg["consistency"] = dict(cfg.get("consistency") or {})
    if args.consistency_weight is not None:
        cw = float(args.consistency_weight)
        if not math.isfinite(cw) or cw < 0.0:
            raise ValueError(f"--consistency-weight must be finite and >= 0, got {args.consistency_weight}")
        cfg["consistency"]["weight"] = cw
    if args.consistency_teacher is not None:
        cfg["consistency"]["teacher"] = str(args.consistency_teacher)
    if args.consistency_hflip is not None:
        cfg["consistency"]["hflip"] = bool(args.consistency_hflip)
    if args.consistency_start_frac is not None:
        cfg["consistency"]["start_frac"] = float(args.consistency_start_frac)
    if args.consistency_datasets is not None:
        cfg["consistency"]["datasets"] = [s.strip() for s in str(args.consistency_datasets).split(",") if s.strip()]
    if args.self_kd_logit_weight is not None:
        cfg["self_kd"]["logit_weight"] = float(args.self_kd_logit_weight)
    if args.self_kd_temp is not None:
        cfg["self_kd"]["temperature"] = float(args.self_kd_temp)
    if args.train_fifo_size is not None:
        cfg["model"]["train_fifo_size"] = int(args.train_fifo_size)
    if args.eval_hmm_bayes:
        cfg["eval"]["hmm_bayes"] = True
    if args.hmm_mode is not None:
        cfg["eval"]["hmm_mode"] = str(args.hmm_mode).strip().lower()
    if args.hmm_stay_prob is not None:
        cfg["eval"]["hmm_stay_prob"] = float(args.hmm_stay_prob)
    if args.hmm_gamma is not None:
        cfg["eval"]["hmm_gamma"] = float(args.hmm_gamma)
    if args.hmm_presence_topk is not None:
        cfg["eval"]["hmm_presence_topk"] = int(args.hmm_presence_topk)
    if args.hmm_thresh is not None:
        cfg["eval"]["hmm_thresh"] = float(args.hmm_thresh)
    if args.hmm_use_learned_occ is not None:
        cfg["eval"]["hmm_use_learned_occ"] = bool(args.hmm_use_learned_occ)
    if args.eval_tta_hflip:
        cfg["eval"]["tta_hflip"] = True
    if args.eval_tta_scales is not None:
        cfg["eval"]["tta_scales"] = str(args.eval_tta_scales)
    if args.eval_roi_zoom_v3:
        cfg["eval"]["roi_zoom_v3"] = True
    if args.eval_pad16:
        cfg["eval"]["pad16"] = True
    if args.select_metric is not None:
        cfg["eval"]["select_metric"] = str(args.select_metric).lower()
    if args.periodic_full_eval_every_sec is not None:
        pfe = float(args.periodic_full_eval_every_sec)
        if not math.isfinite(pfe) or pfe < 0.0:
            raise ValueError(f"--periodic-full-eval-every-sec must be finite and >= 0, got {args.periodic_full_eval_every_sec}")
        cfg["eval"]["periodic_full_eval_every_sec"] = pfe
    if args.tbptt_chunk_len is not None:
        tcl = int(args.tbptt_chunk_len)
        if tcl < 0 or (tcl > 0 and tcl < 2):
            raise ValueError(f"--tbptt-chunk-len must be 0 (off) or >= 2, got {args.tbptt_chunk_len}")
        cfg["train"]["tbptt_chunk_len"] = tcl
    if args.select_proxy_manifest is not None:
        cfg["eval"]["select_proxy_manifest"] = str(args.select_proxy_manifest)
    if args.val_every_sec is not None:
        cfg["train"]["val_every_sec"] = float(args.val_every_sec)
    if args.val_every is not None:
        cfg["train"]["val_every"] = int(args.val_every)
    if args.log_every is not None:
        cfg["train"]["log_every"] = int(args.log_every)
    if args.save_every is not None:
        cfg["train"]["save_every"] = int(args.save_every)
    if args.save_every_sec is not None:
        cfg["train"]["save_every_sec"] = float(args.save_every_sec)
    if args.save_fork_frac is not None:
        sff = float(args.save_fork_frac)
        if not math.isfinite(sff) or not (0.0 <= sff < 1.0):
            raise ValueError(f"--save-fork-frac must be finite and in [0.0, 1.0), got {args.save_fork_frac}")
        cfg["train"]["save_fork_frac"] = sff
    if args.resume_from_fork is not None:
        cfg["train"]["resume_from_fork"] = str(args.resume_from_fork)
    if args.eval_max_videos is not None:
        cfg["eval"]["max_videos"] = int(args.eval_max_videos)
    if args.ema_mode is not None:
        _apply_ema_mode_override(cfg, args.ema_mode)
    if args.save_ema_soup_candidates:
        cfg["ema"]["save_soup_candidates"] = True
    if args.compile_mode is not None:
        cfg["train"]["compile_mode"] = args.compile_mode
    elif args.compile:
        cfg["train"]["compile_mode"] = "default"
    if args.grad_checkpointing is not None:
        cfg["model"]["grad_checkpointing"] = bool(args.grad_checkpointing)
    if args.channels_last is not None:
        cfg["train"]["channels_last"] = bool(args.channels_last)
    if args.fft_backend is not None:
        cfg["model"]["fft_backend"] = args.fft_backend
    if args.train_manifest is not None:
        cfg["data"]["train_manifest"] = args.train_manifest
    if args.data_root is not None:
        cfg["data"]["data_root"] = args.data_root
    if args.val_autolabel_manifest is not None:
        cfg["eval"]["val_autolabel_manifest"] = args.val_autolabel_manifest
    if args.init_from is not None:
        cfg["train"]["init_from"] = args.init_from
    if args.init_strict is not None:
        cfg["train"]["init_strict"] = bool(args.init_strict)
    if args.new_module_lr_mult is not None:
        nm_mult = float(args.new_module_lr_mult)
        if (not math.isfinite(nm_mult)) or nm_mult <= 0.0:
            raise ValueError(f"--new-module-lr-mult must be finite and > 0.0, got {args.new_module_lr_mult}")
        cfg["train"]["new_module_lr_mult"] = nm_mult
    if args.backbone_lr_mult is not None:
        bb_mult = float(args.backbone_lr_mult)
        if (not math.isfinite(bb_mult)) or bb_mult <= 0.0:
            raise ValueError(f"--backbone-lr-mult must be finite and > 0.0, got {args.backbone_lr_mult}")
        cfg["train"]["backbone_lr_scale"] = bb_mult
    if args.freeze_backbone_frac is not None:
        cfg["train"]["freeze_backbone_frac"] = float(args.freeze_backbone_frac)

    # Enforce video-native clip requirement (NO still-image T=1 stage!)
    d_cfg = cfg["data"]
    clip_len = int(d_cfg.get("clip_len", 8))
    stage1_clip_len = int(d_cfg.get("stage1_clip_len", clip_len))
    if clip_len < 4:
        raise ValueError(f"Video-native requirement violated: data.clip_len must be >= 4, got {clip_len}")
    if stage1_clip_len < 4:
        raise ValueError(
            f"Video-native requirement violated: data.stage1_clip_len must be >= 4, got {stage1_clip_len}"
        )

    distributed, rank, world_size, local_rank, device = _setup_distributed()
    is_main = rank == 0
    t_wall_script_start = time.perf_counter()

    run_dir = Path(args.run_dir)
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)

    # Independent per-rank RNG seeding
    t_cfg = cfg["train"]
    m_cfg = cfg["model"]
    l_cfg = cfg["loss"]
    e_cfg = cfg["eval"]
    ddp_cfg = cfg["ddp"]
    teacher_cfg = cfg["teacher"]
    aux_teacher_cfg = cfg["aux_teacher"]
    self_kd_cfg = cfg["self_kd"]

    base_seed = int(t_cfg.get("seed", 42))
    rank_seed = base_seed + rank * 1009
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(rank_seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    crop_hw = (int(d_cfg.get("crop_h", 384)), int(d_cfg.get("crop_w", 640)))
    use_bf16 = bool(t_cfg.get("bf16", True)) and (device.type == "cuda")
    amp_dtype = torch.bfloat16 if use_bf16 else None

    # Optional warm-start (--init-from): preload once before model construction so `model.ref_hw`
    # is auto-preserved from the source checkpoint (preventing SIREN `omega_0` frequency drift
    # when warm-starting e.g. 384x640 -> 448x768 or 512x896!).
    last_ckpt = run_dir / "last.ckpt"
    will_resume = (not args.no_resume) and last_ckpt.exists()
    resume_from_fork = t_cfg.get("resume_from_fork")
    will_resume_fork = (not will_resume) and bool(resume_from_fork)
    fork_source_path: Optional[Path] = None
    if will_resume_fork:
        fork_source_path = Path(str(resume_from_fork))
        if not fork_source_path.is_file():
            raise FileNotFoundError(f"--resume-from-fork checkpoint not found: {fork_source_path}")
    init_from = t_cfg.get("init_from")
    init_strict = bool(t_cfg.get("init_strict", True))
    init_warmstart_info: Optional[Dict[str, Any]] = None
    warmstart_missing_keys: List[str] = []
    preloaded_init_ckpt: Optional[Any] = None
    preloaded_resume_ckpt: Optional[Any] = None

    if will_resume:
        try:
            preloaded_resume_ckpt = safe_torch_load(last_ckpt, map_location="cpu")
            if isinstance(preloaded_resume_ckpt, Mapping):
                raw_mk = preloaded_resume_ckpt.get("new_module_missing_keys")
                if isinstance(raw_mk, (list, tuple)):
                    warmstart_missing_keys = [str(k) for k in raw_mk]
        except Exception:
            preloaded_resume_ckpt = None
    elif will_resume_fork:
        assert fork_source_path is not None
        preloaded_resume_ckpt = safe_torch_load(fork_source_path, map_location="cpu")
        if isinstance(preloaded_resume_ckpt, Mapping):
            raw_mk = preloaded_resume_ckpt.get("new_module_missing_keys")
            if isinstance(raw_mk, (list, tuple)):
                warmstart_missing_keys = [str(k) for k in raw_mk]

    if (will_resume or will_resume_fork) and m_cfg.get("ref_hw") is None:
        if will_resume:
            prev_cfg_path = run_dir / "resolved_config.json"
            if prev_cfg_path.is_file():
                try:
                    prev_cfg = json.loads(prev_cfg_path.read_text(encoding="utf-8"))
                    prev_ref = (prev_cfg.get("model") or {}).get("ref_hw")
                    if isinstance(prev_ref, (list, tuple)) and len(prev_ref) == 2:
                        m_cfg["ref_hw"] = [int(prev_ref[0]), int(prev_ref[1])]
                except Exception:
                    pass
        if m_cfg.get("ref_hw") is None and preloaded_resume_ckpt is not None:
            try:
                ref_src_path = last_ckpt if will_resume else fork_source_path
                inferred_resume_ref = _infer_warmstart_ref_hw(preloaded_resume_ckpt, ckpt_path=ref_src_path)
                if inferred_resume_ref is not None:
                    m_cfg["ref_hw"] = [inferred_resume_ref[0], inferred_resume_ref[1]]
            except Exception:
                pass
    elif init_from and not will_resume and not will_resume_fork:
        init_path = Path(str(init_from))
        if not init_path.is_file():
            raise FileNotFoundError(f"--init-from checkpoint not found: {init_path}")
        preloaded_init_ckpt = safe_torch_load(init_path, map_location="cpu")
        if m_cfg.get("ref_hw") is None:
            inferred_ref_hw = _infer_warmstart_ref_hw(preloaded_init_ckpt, ckpt_path=init_path)
            if inferred_ref_hw is not None:
                m_cfg["ref_hw"] = [inferred_ref_hw[0], inferred_ref_hw[1]]
                if is_main and inferred_ref_hw != crop_hw:
                    print(
                        f"[distill] Preserved warm-start model.ref_hw={inferred_ref_hw} "
                        f"for exact SIREN omega_0 parity while training at crop_hw={crop_hw}"
                    )

    if is_main:
        _atomic_write_json(run_dir / "resolved_config.json", cfg)

    resolved_ref_hw: Tuple[int, int] = (
        (int(m_cfg["ref_hw"][0]), int(m_cfg["ref_hw"][1]))
        if isinstance(m_cfg.get("ref_hw"), (list, tuple)) and len(m_cfg["ref_hw"]) == 2
        else crop_hw
    )
    resolved_window_t: int = int(m_cfg["window_t"]) if m_cfg.get("window_t") is not None else 8
    tbptt_chunk_len = int(t_cfg.get("tbptt_chunk_len", 0) or 0)
    if tbptt_chunk_len < 0 or (tbptt_chunk_len > 0 and tbptt_chunk_len < 2):
        raise ValueError(f"train.tbptt_chunk_len must be 0 (off) or >= 2, got {tbptt_chunk_len}")
    if tbptt_chunk_len > 0:
        if clip_len > tbptt_chunk_len and (clip_len % tbptt_chunk_len != 0):
            raise ValueError(
                f"data.clip_len ({clip_len}) must be divisible by train.tbptt_chunk_len ({tbptt_chunk_len})"
            )
        if stage1_clip_len > tbptt_chunk_len and (stage1_clip_len % tbptt_chunk_len != 0):
            raise ValueError(
                f"data.stage1_clip_len ({stage1_clip_len}) must be divisible by train.tbptt_chunk_len ({tbptt_chunk_len})"
            )
    model_ref_t = tbptt_chunk_len if (tbptt_chunk_len > 0 and clip_len > tbptt_chunk_len) else clip_len

    # 1. Build pure student model (~128M)
    raw_model = build_student_model(m_cfg, crop_hw=crop_hw, clip_len=model_ref_t).to(device)
    if bool(m_cfg.get("rope_orthogonal", False)) or bool(m_cfg.get("reentry_wakeup", False)):
        _canon_arch = str(getattr(raw_model, "arch_name", "") or "")
        if _canon_arch and _canon_arch != m_cfg.get("arch"):
            m_cfg["arch"] = _canon_arch
            if is_main:
                _atomic_write_json(run_dir / "resolved_config.json", cfg)
    if tbptt_chunk_len > 0 and not _model_supports_carry(raw_model):
        raise ValueError(
            f"train.tbptt_chunk_len={tbptt_chunk_len} requires a model supporting carry_state/return_carry, "
            f"but {m_cfg['arch']!r} ({type(raw_model).__name__}) does not."
        )
    if bool(t_cfg.get("channels_last", False)):
        _apply_channels_last_conv2d(raw_model)

    student_params = sum(p.numel() for p in raw_model.parameters())

    if init_from and not will_resume and not will_resume_fork:
        init_path = Path(str(init_from))
        init_warmstart_info = _load_warmstart_state_dict(
            raw_model,
            init_path,
            strict=init_strict,
            preloaded_ckpt=preloaded_init_ckpt,
        )
        warmstart_missing_keys = list(init_warmstart_info.get("missing_keys") or [])
        preloaded_init_ckpt = None
        if is_main:
            print(
                f"[distill] Warm-started student from {init_path} "
                f"(source={init_warmstart_info['source']}, strict={init_strict}, "
                f"loaded={init_warmstart_info['loaded_keys']}, "
                f"missing={len(init_warmstart_info['missing_keys'])}, "
                f"unexpected={len(init_warmstart_info['unexpected_keys'])}, "
                f"shape_mismatched={len(init_warmstart_info['shape_mismatched_keys'])})"
            )

    # 2. Build frozen video teacher(s) + learnable multi-scale FeatureProjectorBank(s)
    teacher_stop_frac = float(l_cfg.get("teacher_stop_frac", 1.0))
    teacher_s8_weight = float(l_cfg.get("teacher_s8_weight", 0.0))
    want_teacher_s8 = (
        teacher_s8_weight > 0.0
        or (l_cfg.get("stage1_teacher_s8_weight") is not None and float(l_cfg["stage1_teacher_s8_weight"]) > 0.0)
        or (l_cfg.get("mem_stage_teacher_s8_weight") is not None and float(l_cfg["mem_stage_teacher_s8_weight"]) > 0.0)
    )
    if teacher_stop_frac <= 0.0:
        teacher, teacher_dims = None, None
        aux_teacher, aux_teacher_dims = None, None
        self_kd_teacher, self_kd_info = None, None
        self_kd_teacher2, self_kd_info2 = None, None
    else:
        teacher, teacher_dims = build_teacher_module(
            teacher_cfg,
            device=device,
            use_bf16=use_bf16,
            return_high_res_s8=want_teacher_s8,
        )
        aux_teacher, aux_teacher_dims = build_aux_teacher_module(aux_teacher_cfg, device=device, use_bf16=use_bf16)
        self_kd_teacher, self_kd_info, self_kd_teacher2, self_kd_info2 = build_self_kd_teacher_pair(
            self_kd_cfg=self_kd_cfg,
            student_m_cfg=m_cfg,
            crop_hw=crop_hw,
            clip_len=model_ref_t,
            device=device,
        )
    had_teacher = teacher is not None
    had_aux_teacher = aux_teacher is not None
    had_self_kd_teacher = self_kd_teacher is not None
    had_self_kd_teacher2 = self_kd_teacher2 is not None
    _t_hw_attr = (
        getattr(getattr(teacher, "_orig_mod", teacher), "teacher_hw", None)
        if teacher is not None
        else None
    )
    resolved_teacher_hw: Optional[List[int]] = (
        [int(_t_hw_attr[0]), int(_t_hw_attr[1])]
        if isinstance(_t_hw_attr, (list, tuple)) and len(_t_hw_attr) == 2
        else (
            [int(teacher_cfg["teacher_hw"][0]), int(teacher_cfg["teacher_hw"][1])]
            if isinstance(teacher_cfg.get("teacher_hw"), (list, tuple)) and len(teacher_cfg["teacher_hw"]) == 2
            else None
        )
    )
    del _t_hw_attr
    teacher_model_id_str = str(teacher_cfg.get("model_id", "none")) if had_teacher else "none"
    # Wave-23 `--teacher none` hygiene: flag teacher-only knobs that would silently do nothing (or change shapes)
    teacher_none = not (had_teacher or had_aux_teacher or had_self_kd_teacher)
    teacher_none_warnings: List[str] = []
    if teacher_none:
        if float(l_cfg.get("stage1_frac", 0.0)) > 0.0:
            teacher_none_warnings.append(
                f"loss.stage1_frac={float(l_cfg.get('stage1_frac', 0.0)):g} > 0 without a teacher: Stage-1 still switches "
                f"batch size / clip_len / backbone-only mode (set --stage1-frac 0 for a single-stage pure-GT run)"
            )
        for _k in ("feat_weight", "stage1_feat_weight", "logit_weight", "stage1_logit_weight", "affinity_weight",
                   "teacher_s8_weight", "mem_stage_feat_weight", "mem_stage_logit_weight"):
            _v = l_cfg.get(_k)
            if _v is not None and float(_v) > 0.0:
                teacher_none_warnings.append(f"loss.{_k}={float(_v):g} has no effect without a teacher")
        if is_main:
            for _w in teacher_none_warnings:
                print(f"[distill] WARNING (teacher none): {_w}")
    aux_teacher_model_id_str = str(aux_teacher_cfg.get("model_id", "none")) if had_aux_teacher else "none"
    teacher_compile_mode = str(teacher_cfg.get("compile_mode", "none"))
    if (
        teacher is not None
        and teacher_compile_mode.lower() not in ("none", "off", "eager", "false", "0", "")
        and not hasattr(teacher, "compile_teacher")
        and not getattr(teacher, "_is_compiled", False)
    ):
        teacher = _compile_module(teacher, compile_mode=teacher_compile_mode, fullgraph=False)
    aux_teacher_compile_mode = str(aux_teacher_cfg.get("compile_mode", "none"))
    if (
        aux_teacher is not None
        and aux_teacher_compile_mode.lower() not in ("none", "off", "eager", "false", "0", "")
        and not hasattr(aux_teacher, "compile_teacher")
        and not getattr(aux_teacher, "_is_compiled", False)
    ):
        aux_teacher = _compile_module(aux_teacher, compile_mode=aux_teacher_compile_mode, fullgraph=False)

    stage_mem_start_raw = l_cfg.get("stage_mem_start")
    stage_mem_start: Optional[float] = (
        float(stage_mem_start_raw)
        if stage_mem_start_raw is not None and float(stage_mem_start_raw) > 0.0
        else None
    )
    use_3stage_mem_kd = (stage_mem_start is not None) and (teacher is not None) and (teacher_stop_frac > 0.0)

    teacher_cfg_features_only = bool(teacher_cfg.get("features_only", False))
    uses_mem_feat = (
        use_3stage_mem_kd
        or str(l_cfg.get("teacher_feat16_key", "feat_16")) != "feat_16"
        or float(l_cfg.get("mem_feat_weight", 0.0)) > 0.0
    )
    stage1_frac_preview = float(l_cfg.get("stage1_frac", 0.0))
    static_no_logit_kd = (
        (not use_3stage_mem_kd)
        and float(l_cfg.get("logit_weight", 1.0)) <= 0.0
        and (stage1_frac_preview <= 0.0 or float(l_cfg.get("stage1_logit_weight", 0.0)) <= 0.0)
        and (not uses_mem_feat)
    )
    effective_teacher_features_only = (not use_3stage_mem_kd) and (teacher_cfg_features_only or static_no_logit_kd)

    student_dims: Optional[Dict[str, int]] = None
    projectors: Optional[FeatureProjectorBank] = None
    if teacher is not None and teacher_dims is not None and (
        float(l_cfg.get("feat_weight", 1.0)) > 0.0
        or float(l_cfg.get("stage1_feat_weight", 0.0)) > 0.0
        or (l_cfg.get("mem_stage_feat_weight") is not None and float(l_cfg["mem_stage_feat_weight"]) > 0.0)
    ):
        student_dims = infer_student_feature_dims(raw_model, crop_hw=crop_hw, clip_len=clip_len, device=device)
        projectors = FeatureProjectorBank(
            student_dims=student_dims,
            teacher_dims=teacher_dims,
            scales=tuple(l_cfg.get("feat_scales", ("feat_4", "feat_8", "feat_16"))),
            proj_norm=str(l_cfg.get("proj_norm", "ln")),
            proj_type=str(l_cfg.get("proj_type", "conv1x1")),
        ).to(device)
        if bool(t_cfg.get("channels_last", False)):
            _apply_channels_last_conv2d(projectors)

    aux_projectors: Optional[FeatureProjectorBank] = None
    aux_feat_scale_key = str(l_cfg.get("aux_feat_scale_key", "feat_16"))
    if aux_teacher is not None and aux_teacher_dims is not None and (
        float(l_cfg.get("aux_feat_weight", 0.0)) > 0.0
        or (l_cfg.get("stage1_aux_feat_weight") is not None and float(l_cfg["stage1_aux_feat_weight"]) > 0.0)
        or (l_cfg.get("mem_stage_aux_feat_weight") is not None and float(l_cfg["mem_stage_aux_feat_weight"]) > 0.0)
    ):
        if student_dims is None:
            student_dims = infer_student_feature_dims(raw_model, crop_hw=crop_hw, clip_len=clip_len, device=device)
        aux_projectors = FeatureProjectorBank(
            student_dims=student_dims,
            teacher_dims=aux_teacher_dims,
            scales=(aux_feat_scale_key,),
            proj_norm=str(l_cfg.get("proj_norm", "ln")),
            proj_type=str(l_cfg.get("proj_type", "conv1x1")),
        ).to(device)
        if bool(t_cfg.get("channels_last", False)):
            _apply_channels_last_conv2d(aux_projectors)

    s8_projector: Optional[ScaleFeatureProjector] = None
    if teacher is not None and want_teacher_s8:
        if student_dims is None:
            student_dims = infer_student_feature_dims(raw_model, crop_hw=crop_hw, clip_len=clip_len, device=device)
        # Do NOT keep a lingering local reference to teacher (`128M-P1-17` fix)
        teacher_s8_dim = int(getattr(getattr(teacher, "_orig_mod", teacher), "s8_feature_dim", 64))
        s8_projector = ScaleFeatureProjector(
            in_channels=int(student_dims["feat_8"]),
            out_channels=teacher_s8_dim,
            proj_norm=str(l_cfg.get("proj_norm", "ln")),
            proj_type="conv1x1",
        ).to(device)
        if bool(t_cfg.get("channels_last", False)):
            _apply_channels_last_conv2d(s8_projector)

    projector_params = sum(p.numel() for p in projectors.parameters()) if projectors is not None else 0
    aux_projector_params = sum(p.numel() for p in aux_projectors.parameters()) if aux_projectors is not None else 0
    s8_projector_params = sum(p.numel() for p in s8_projector.parameters()) if s8_projector is not None else 0

    optimizer_name = str(t_cfg.get("optimizer", "adamw")).lower().strip()
    lr_schedule = str(t_cfg.get("lr_schedule", "cosine")).lower().strip()
    wsd_decay_frac = float(t_cfg.get("wsd_decay_frac", 0.35))
    wsd_decay_type = str(t_cfg.get("wsd_decay_type", "cosine")).lower().strip()

    eff_adamw_lr = float(t_cfg.get("lr", 3.0e-4))
    eff_muon_lr = eff_adamw_lr if t_cfg.get("muon_lr") is None else float(t_cfg["muon_lr"])
    eff_adamw_wd = float(t_cfg.get("weight_decay", 0.05))
    eff_muon_wd = eff_adamw_wd if t_cfg.get("muon_weight_decay") is None else float(t_cfg["muon_weight_decay"])
    eff_muon_momentum = float(t_cfg.get("muon_momentum", 0.95))
    eff_muon_precond = str(t_cfg.get("muon_precond", "none")).lower().strip()
    eff_muon_nesterov_alpha = float(t_cfg.get("muon_nesterov_alpha", 1.0))
    eff_muon_scale_mode = str(t_cfg.get("muon_scale_mode", "spectral")).lower().strip()
    eff_muon_mup_d_ref = int(t_cfg.get("muon_mup_d_ref", 768))
    eff_adamw_cautious = bool(t_cfg.get("adamw_cautious", False))
    backbone_lr_scale = float(t_cfg.get("backbone_lr_scale", 1.0))
    if (not math.isfinite(backbone_lr_scale)) or backbone_lr_scale <= 0.0:
        raise ValueError(f"train.backbone_lr_scale must be finite and > 0.0, got {backbone_lr_scale}")
    new_module_lr_mult = float(t_cfg.get("new_module_lr_mult", 1.0))
    if (not math.isfinite(new_module_lr_mult)) or new_module_lr_mult <= 0.0:
        raise ValueError(f"train.new_module_lr_mult must be finite and > 0.0, got {new_module_lr_mult}")
    new_module_param_ids = resolve_new_module_param_ids(raw_model, warmstart_missing_keys)
    new_module_param_count = sum(
        p.numel() for p in raw_model.parameters() if p.requires_grad and id(p) in new_module_param_ids
    )
    save_ema_soup_candidates = bool((cfg.get("ema") or {}).get("save_soup_candidates", False))
    freeze_backbone_frac = float(t_cfg.get("freeze_backbone_frac", 0.0))
    if not (0.0 <= freeze_backbone_frac <= 1.0):
        raise ValueError(f"train.freeze_backbone_frac must be in [0, 1], got {freeze_backbone_frac}")
    temporal_stride_mix = bool(d_cfg.get("temporal_stride_mix", False))
    tiny_zoom_prob = float(d_cfg.get("tiny_zoom_prob", 0.0))
    scale_jitter_prob = float(d_cfg.get("scale_jitter_prob", 0.0))
    prompt_part_drop_prob = float(d_cfg.get("prompt_part_drop_prob", 0.0))
    synth_occlusion_prob = float(d_cfg.get("synth_occlusion_prob", 0.0))
    lookalike_paste_prob = float(d_cfg.get("lookalike_paste_prob", 0.0))
    wave22_aug_probs: Dict[str, float] = {k: float(d_cfg.get(k, 0.0) or 0.0) for k in WAVE22_AUG_PROB_KEYS}
    for _aug_k, _aug_v in wave22_aug_probs.items():
        if not math.isfinite(_aug_v) or not (0.0 <= _aug_v <= 1.0):
            raise ValueError(f"data.{_aug_k} must be in [0, 1], got {_aug_v}")
    wave23_aug_probs: Dict[str, float] = {k: float(d_cfg.get(k, 0.0) or 0.0) for k in WAVE23_AUG_PROB_KEYS}
    for _aug_k, _aug_v in wave23_aug_probs.items():
        if not math.isfinite(_aug_v) or not (0.0 <= _aug_v <= 1.0):
            raise ValueError(f"data.{_aug_k} must be in [0, 1], got {_aug_v}")
    copy_paste_max_pastes = int(d_cfg.get("copy_paste_max_pastes", 1) or 1)
    if copy_paste_max_pastes < 1:
        raise ValueError(f"data.copy_paste_max_pastes must be >= 1, got {copy_paste_max_pastes}")
    adaptive_source_aug = bool(d_cfg.get("adaptive_source_aug", False))
    empty_max_logit_weight = float(l_cfg.get("empty_max_logit_weight", 0.0))
    empty_max_logit_margin = float(l_cfg.get("empty_max_logit_margin", 1.0))
    empty_topk_pixels = int(l_cfg.get("empty_topk_pixels", 1024))
    boundary_loss_weight = float(l_cfg.get("boundary_loss_weight", 0.0))
    boundary_kernel = int(l_cfg.get("boundary_kernel", 5))
    boundary_tversky_beta = float(l_cfg.get("boundary_tversky_beta", 0.5))
    boundary_focal_gamma = float(l_cfg.get("boundary_focal_gamma", 1.0))
    tiny_obj_loss_boost = float(l_cfg.get("tiny_obj_loss_boost", 1.0))
    tiny_obj_area_thresh = float(l_cfg.get("tiny_obj_area_thresh", 0.025))
    aux_pass1_weight = float(l_cfg.get("aux_pass1_weight", 0.0))
    aux_pass1_unc_boost = float(l_cfg.get("aux_pass1_unc_boost", 2.0))
    iou_head_weight = float(l_cfg.get("iou_head_weight", 0.0))
    iou_head_beta = float(l_cfg.get("iou_head_beta", 0.1))
    occ_head_weight = float(l_cfg.get("occ_head_weight", 0.0))
    occ_head_focal_gamma = float(l_cfg.get("occ_head_focal_gamma", 2.0))
    occ_head_pos_weight = float(l_cfg.get("occ_head_pos_weight", 1.0))
    _occ_gneg_raw = l_cfg.get("occ_head_focal_gamma_neg", None)
    occ_head_focal_gamma_neg = None if _occ_gneg_raw is None else float(_occ_gneg_raw)
    occ_iou_alpha = float(l_cfg.get("occ_iou_alpha", 0.0))
    empty_softcap_tau = float(l_cfg.get("empty_softcap_tau", 0.0))
    ohem_visible_only = bool(l_cfg.get("ohem_visible_only", False))
    dice_visible_only = bool(l_cfg.get("dice_visible_only", False))
    ddp_sync_loss_denom = bool(l_cfg.get("ddp_sync_loss_denom", False))
    distractor_margin_weight = float(l_cfg.get("distractor_margin_weight", 0.0))
    distractor_margin = float(l_cfg.get("distractor_margin", 0.25))
    distractor_topk = int(l_cfg.get("distractor_topk", 32))
    multimask_oracle_weight = float(l_cfg.get("multimask_oracle_weight", 0.0))
    multimask_iou_weight = float(l_cfg.get("multimask_iou_weight", 0.5))
    multimask_iou_beta = float(l_cfg.get("multimask_iou_beta", 0.1))
    hard_frame_mine_alpha = float(l_cfg.get("hard_frame_mine_alpha", 0.0))
    tversky_beta = float(l_cfg.get("tversky_beta", 0.5))
    reentry_aux_weight = float(l_cfg.get("reentry_aux_weight", 0.0))
    teacher_decay_mode = str(l_cfg.get("teacher_decay_mode", "step")).strip().lower()
    teacher_taper_start = float(l_cfg.get("teacher_taper_start", 0.45))
    self_kd_logit_weight = float(self_kd_cfg.get("logit_weight", 0.0)) if had_self_kd_teacher else 0.0
    self_kd_temp = float(self_kd_cfg.get("temperature", 2.0))
    self_kd_ens_alpha = float(self_kd_cfg.get("ens_alpha", 0.5))
    # Opt-in Wave-22 H-flip TTA self-KD target (frozen champion run on orig + flipped clip)
    self_kd_tta_hflip = bool(self_kd_cfg.get("tta_hflip", False))
    if self_kd_tta_hflip:
        if not had_self_kd_teacher:
            raise ValueError("self_kd.tta_hflip=true requires a self-KD teacher (self_kd.ckpt + logit_weight > 0)")
        if had_self_kd_teacher2:
            raise ValueError("self_kd.tta_hflip=true is mutually exclusive with self_kd.ckpt2 (teacher2 slot carries the flipped pass)")
        self_kd_ens_alpha = 0.5
    # Opt-in Wave-22 persistent EMA-teacher (optionally H-flip TTA) mask-logit consistency
    cons_cfg: Mapping[str, Any] = cfg.get("consistency") or {}
    consistency_weight = float(cons_cfg.get("weight", 0.0) or 0.0)
    if not math.isfinite(consistency_weight) or consistency_weight < 0.0:
        raise ValueError(f"consistency.weight must be finite and >= 0, got {consistency_weight}")
    consistency_enabled = consistency_weight > 0.0
    consistency_shadow = parse_consistency_teacher(str(cons_cfg.get("teacher", "ema:power_s02"))) if consistency_enabled else ""
    consistency_hflip = bool(cons_cfg.get("hflip", False))
    consistency_refresh_every = int(cons_cfg.get("refresh_every", 50))
    consistency_start_frac = float(cons_cfg.get("start_frac", 0.0))
    consistency_ramp_frac = float(cons_cfg.get("ramp_frac", 0.05))
    consistency_end_frac = float(cons_cfg.get("end_frac", 1.0))
    consistency_datasets = [str(d) for d in (cons_cfg.get("datasets") or [])]
    consistency_datasets_set = set(consistency_datasets)
    if consistency_enabled:
        if not (0.0 <= consistency_start_frac < consistency_end_frac <= 1.0) or consistency_ramp_frac < 0.0:
            raise ValueError(
                f"consistency fractions must satisfy 0 <= start < end <= 1 and ramp >= 0, got "
                f"start={consistency_start_frac} ramp={consistency_ramp_frac} end={consistency_end_frac}"
            )
        if consistency_refresh_every < 1:
            raise ValueError(f"consistency.refresh_every must be >= 1, got {consistency_refresh_every}")
    train_fifo_size = int(m_cfg.get("train_fifo_size", 0) or 0)
    save_fork_frac = float(t_cfg.get("save_fork_frac", 0.0) or 0.0)
    if not math.isfinite(save_fork_frac) or not (0.0 <= save_fork_frac < 1.0):
        raise ValueError(f"train.save_fork_frac must be finite and in [0.0, 1.0), got {save_fork_frac}")
    eval_hmm_bayes = bool(e_cfg.get("hmm_bayes", False))
    eval_hmm_mode = str(e_cfg.get("hmm_mode", "causal_v3b") or "causal_v3b").strip().lower()
    if eval_hmm_mode not in ("causal_v3b", "causal", "offline"):
        raise ValueError(
            f"eval.hmm_mode must be one of ('causal_v3b', 'causal', 'offline'), got {eval_hmm_mode!r}"
        )
    hmm_stay_prob = float(e_cfg.get("hmm_stay_prob", 0.80))
    hmm_gamma = float(e_cfg.get("hmm_gamma", 0.50))
    hmm_presence_topk = int(e_cfg.get("hmm_presence_topk", 16))
    hmm_thresh = float(e_cfg.get("hmm_thresh", 0.50))
    hmm_use_learned_occ = bool(e_cfg.get("hmm_use_learned_occ", True))
    eval_tta_hflip = bool(e_cfg.get("tta_hflip", False))
    eval_tta_scales = parse_eval_tta_scales(e_cfg.get("tta_scales", "1.0"))
    eval_roi_zoom_v3 = bool(e_cfg.get("roi_zoom_v3", False))
    eval_pad16 = bool(e_cfg.get("pad16", False))
    # Opt-in Wave-22 leak-free multi-dataset best.ckpt selection (davis -> exact legacy selection)
    select_metric = str(e_cfg.get("select_metric", "davis") or "davis").lower()
    select_weights = resolve_selection_weights(select_metric, e_cfg.get("select_mix_weights"))
    select_proxy_manifest = str(e_cfg.get("select_proxy_manifest", "") or "")
    select_proxy_data_root = str(
        e_cfg.get("select_proxy_data_root")
        or e_cfg.get("val_autolabel_v2_data_root")
        or d_cfg["data_root"]
    )
    use_select_proxy = "proxy" in select_weights
    # Opt-in Wave-23 periodic full multi-dataset eval (long 12-16h convergence runs; 0 -> off)
    periodic_full_eval_every_sec = float(e_cfg.get("periodic_full_eval_every_sec", 0.0) or 0.0)
    if not math.isfinite(periodic_full_eval_every_sec) or periodic_full_eval_every_sec < 0.0:
        raise ValueError(f"eval.periodic_full_eval_every_sec must be finite and >= 0, got {periodic_full_eval_every_sec}")
    if use_select_proxy and not (select_proxy_manifest and Path(select_proxy_manifest).is_file()):
        raise FileNotFoundError(
            f"eval.select_metric={select_metric!r} needs an existing eval.select_proxy_manifest "
            f"(got {select_proxy_manifest!r}); build it with `python -m src.optim.selection_proxy build`"
        )
    eval_hmm_kwargs = dict(
        eval_hmm_bayes=eval_hmm_bayes,
        hmm_mode=eval_hmm_mode,
        hmm_stay_prob=hmm_stay_prob,
        hmm_gamma=hmm_gamma,
        hmm_presence_topk=hmm_presence_topk,
        hmm_thresh=hmm_thresh,
        hmm_use_learned_occ=hmm_use_learned_occ,
        eval_tta_hflip=eval_tta_hflip,
        eval_tta_scales=eval_tta_scales,
        eval_roi_zoom_v3=eval_roi_zoom_v3,
        eval_pad16=eval_pad16,
    )

    batch_size = int(t_cfg.get("batch_size", 4))
    grad_accum = max(int(t_cfg.get("grad_accum", 1)), 1)
    stage1_batch_size = int(t_cfg.get("stage1_batch_size", batch_size))
    stage1_grad_accum = max(int(t_cfg.get("stage1_grad_accum", grad_accum)), 1)

    s2_stepup = _resolve_stage2_stepup_config(
        d_cfg,
        t_cfg,
        crop_hw=crop_hw,
        clip_len=clip_len,
        batch_size=batch_size,
        grad_accum=grad_accum,
        teacher_stop_frac=teacher_stop_frac,
    )
    need_post_drop_stepup = bool(s2_stepup["enabled"])
    stage2_crop_hw: Tuple[int, int] = s2_stepup["crop_hw"]
    stage2_clip_len: int = int(s2_stepup["clip_len"])
    stage2_batch_size: int = int(s2_stepup["batch_size"])
    stage2_grad_accum: int = int(s2_stepup["grad_accum"])
    if (
        tbptt_chunk_len > 0
        and need_post_drop_stepup
        and stage2_clip_len > tbptt_chunk_len
        and (stage2_clip_len % tbptt_chunk_len != 0)
    ):
        raise ValueError(
            f"data.stage2_clip_len ({stage2_clip_len}) must be divisible by train.tbptt_chunk_len ({tbptt_chunk_len})"
        )

    if is_main:
        if teacher is None:
            t_mode_str = "none"
        elif use_3stage_mem_kd:
            t_mode_str = f"3stage_mem(start={stage_mem_start:.2f},stop={teacher_stop_frac:.2f})"
        elif effective_teacher_features_only:
            t_mode_str = "features_only"
        else:
            t_mode_str = "full_video"
        aux_str = (
            f" aux_teacher={aux_teacher_model_id_str}(proj={aux_projector_params/1e6:.2f}M)"
            if had_aux_teacher
            else ""
        )
        s8_str = (
            f" teacher_s8_w={teacher_s8_weight:g}(proj={s8_projector_params/1e6:.3f}M)"
            if s8_projector is not None
            else ""
        )
        s2_str = (
            f" stage2_stepup=({stage2_clip_len}x{stage2_crop_hw[0]}x{stage2_crop_hw[1]},bs={stage2_batch_size}xga={stage2_grad_accum})"
            if need_post_drop_stepup
            else ""
        )
        w12_parts: List[str] = []
        if tiny_zoom_prob > 0.0:
            w12_parts.append(f"tiny_zoom={tiny_zoom_prob:g}")
        if scale_jitter_prob > 0.0:
            w12_parts.append(f"scale_jitter={scale_jitter_prob:g}")
        if prompt_part_drop_prob > 0.0:
            w12_parts.append(f"prompt_drop={prompt_part_drop_prob:g}")
        if synth_occlusion_prob > 0.0:
            w12_parts.append(f"synth_occ={synth_occlusion_prob:g}")
        if lookalike_paste_prob > 0.0:
            w12_parts.append(f"lkp={lookalike_paste_prob:g}")
        _aug_on = {k: v for k, v in wave22_aug_probs.items() if v > 0.0}
        if _aug_on:
            w12_parts.append("aug22=" + ",".join(f"{k.replace('_prob', '')}:{v:g}" for k, v in _aug_on.items()))
        _aug23_parts: List[str] = [
            f"{k.replace('_prob', '')}:{v:g}" for k, v in wave23_aug_probs.items() if v > 0.0
        ]
        if copy_paste_max_pastes > 1:
            _aug23_parts.append(f"cp_max:{copy_paste_max_pastes}")
        if adaptive_source_aug:
            _aug23_parts.append("adapt_src:1")
        if _aug23_parts:
            w12_parts.append("aug23=" + ",".join(_aug23_parts))
        if temporal_stride_mix:
            w12_parts.append("stride_mix=1")
        if freeze_backbone_frac > 0.0:
            w12_parts.append(f"freeze_bb={freeze_backbone_frac:g}")
        if empty_max_logit_weight > 0.0:
            w12_parts.append(f"empty_w={empty_max_logit_weight:g}(m={empty_max_logit_margin:g})")
        if boundary_loss_weight > 0.0:
            if abs(boundary_tversky_beta - 0.5) > 1e-6 or abs(boundary_focal_gamma - 1.0) > 1e-6:
                w12_parts.append(
                    f"bnd_w={boundary_loss_weight:g}(k={boundary_kernel},b={boundary_tversky_beta:g},g={boundary_focal_gamma:g})"
                )
            else:
                w12_parts.append(f"bnd_w={boundary_loss_weight:g}(k={boundary_kernel})")
        if tiny_obj_loss_boost > 1.0:
            w12_parts.append(f"tiny_boost={tiny_obj_loss_boost:g}")
        if aux_pass1_weight > 0.0:
            w12_parts.append(f"aux_p1={aux_pass1_weight:g}(u={aux_pass1_unc_boost:g})")
        if iou_head_weight > 0.0:
            w12_parts.append(f"iou_w={iou_head_weight:g}")
        if occ_head_weight > 0.0:
            _occ_tags: list[str] = []
            if abs(occ_head_pos_weight - 1.0) > 1e-6:
                _occ_tags.append(f"pw={occ_head_pos_weight:g}")
            if occ_head_focal_gamma_neg is not None:
                _occ_tags.append(f"gneg={occ_head_focal_gamma_neg:g}")
            if occ_iou_alpha > 0.0:
                _occ_tags.append(f"iou_a={occ_iou_alpha:g}")
            if _occ_tags:
                w12_parts.append(f"occ_w={occ_head_weight:g}({','.join(_occ_tags)})")
            else:
                w12_parts.append(f"occ_w={occ_head_weight:g}")
        if empty_softcap_tau > 0.0:
            w12_parts.append(f"empty_tau={empty_softcap_tau:g}")
        if ohem_visible_only:
            w12_parts.append("ohem_vis=1")
        if dice_visible_only:
            w12_parts.append("dice_vis=1")
        if ddp_sync_loss_denom:
            w12_parts.append("ddp_sync_den=1")
        if distractor_margin_weight > 0.0:
            w12_parts.append(f"dist_w={distractor_margin_weight:g}(m={distractor_margin:g},q={distractor_topk})")
        if multimask_oracle_weight > 0.0:
            w12_parts.append(f"mm_w={multimask_oracle_weight:g}(iou={multimask_iou_weight:g})")
        if hard_frame_mine_alpha > 0.0:
            w12_parts.append(f"hfm={hard_frame_mine_alpha:g}")
        if abs(tversky_beta - 0.5) > 1e-6:
            w12_parts.append(f"tversky={tversky_beta:g}")
        if reentry_aux_weight > 0.0:
            w12_parts.append(f"re_aux={reentry_aux_weight:g}")
        if teacher_decay_mode == "cosine" and teacher_stop_frac > 0.0:
            w12_parts.append(f"taper=cos({teacher_taper_start:g}->{teacher_stop_frac:g})")
        if had_self_kd_teacher and self_kd_info is not None:
            if had_self_kd_teacher2 and self_kd_info2 is not None:
                w12_parts.append(
                    f"self_kd={self_kd_info['arch']}+{self_kd_info2['arch']}"
                    f"(a={self_kd_ens_alpha:g},w={self_kd_logit_weight:g},T={self_kd_temp:g})"
                )
            else:
                w12_parts.append(f"self_kd={self_kd_info['arch']}(w={self_kd_logit_weight:g},T={self_kd_temp:g})")
            if self_kd_tta_hflip:
                w12_parts.append("self_kd_tta_hflip=1")
        if consistency_enabled:
            w12_parts.append(
                f"cons=ema:{consistency_shadow}(w={consistency_weight:g},hflip={int(consistency_hflip)},"
                f"start={consistency_start_frac:g},ds={','.join(consistency_datasets) or 'all'})"
            )
        if train_fifo_size > 0:
            w12_parts.append(f"train_fifo={train_fifo_size}")
        _mrp = str(m_cfg.get("mem_retention_policy", "fifo") or "fifo").strip().lower()
        if _mrp != "fifo":
            w12_parts.append(
                f"mem_ret={_mrp}(k={int(m_cfg.get('mem_retention_num_key', 2) or 2)},"
                f"gap={int(m_cfg.get('mem_retention_min_gap', 4) or 4)})"
            )
        _akp = int(m_cfg.get("asym_kv_pinned_slots", 0) or 0)
        if _akp > 0:
            w12_parts.append(
                f"asym_pin={_akp}(gap={int(m_cfg.get('asym_kv_pin_min_gap', 4) or 4)})"
            )
        if eff_adamw_cautious:
            w12_parts.append("cautious_adamw=1")
        if eval_hmm_bayes:
            w12_parts.append(f"hmm_bayes(s={hmm_stay_prob:g},g={hmm_gamma:g},occ={int(hmm_use_learned_occ)})")
        if eval_tta_hflip:
            w12_parts.append("tta_hflip=1")
        if len(eval_tta_scales) > 1 or abs(eval_tta_scales[0] - 1.0) >= 1e-6:
            w12_parts.append("tta_scales=" + ",".join(f"{s:g}" for s in eval_tta_scales))
        if new_module_lr_mult != 1.0:
            w12_parts.append(f"new_lr_x={new_module_lr_mult:g}(n={new_module_param_count})")
        if backbone_lr_scale != 1.0:
            w12_parts.append(f"bb_lr_x={backbone_lr_scale:g}")
        if save_ema_soup_candidates:
            w12_parts.append("ema_soup_cands=on")
        if periodic_full_eval_every_sec > 0.0:
            w12_parts.append(f"periodic_full_eval={periodic_full_eval_every_sec:g}s")
        if tbptt_chunk_len > 0:
            w12_parts.append(f"tbptt_chunk={tbptt_chunk_len}")
        if select_metric != "davis":
            w12_parts.append(
                "select=" + select_metric + "(" + ",".join(f"{k}:{v:.2f}" for k, v in select_weights.items()) + ")"
            )
        w12_str = (" " + " ".join(w12_parts)) if w12_parts else ""
        print(
            f"[distill] arch={m_cfg['arch']} student_params={student_params/1e6:.2f}M "
            f"proj_params={projector_params/1e6:.2f}M teacher={teacher_model_id_str} "
            f"teacher_mode={t_mode_str}{aux_str}{s8_str}{s2_str}{w12_str} teacher_stop_frac={teacher_stop_frac:.2f} "
            f"opt={optimizer_name} sched={lr_schedule} world_size={world_size} device={device}"
        )
        if s2_stepup["requested"] and not need_post_drop_stepup:
            print(
                "[distill] WARNING: Stage-2 step-up requested, but teacher_stop_frac>=1.0 "
                "(teacher never drops); Stage-2 step-up will remain inactive."
            )

    # 3. Optimizer (Fused AdamW or GPU Muon + Fused Aux AdamW)
    # Note (`128M-P1-11` fix): `MultiEMATracker` is constructed AFTER checkpoint load and
    # DDP wrap/broadcast (section 7b below) so every DDP rank initializes its EMA shadows
    # bit-identically from the rank-0-broadcast student weights even with per-rank RNG seeds.
    optimizer = _build_optimizer(
        student=raw_model,
        projectors=projectors,
        aux_projectors=aux_projectors,
        s8_projector=s8_projector,
        lr=eff_adamw_lr,
        weight_decay=eff_adamw_wd,
        backbone_lr_scale=backbone_lr_scale,
        projector_lr_scale=float(t_cfg.get("projector_lr_scale", 1.0)),
        new_module_param_ids=new_module_param_ids,
        new_module_lr_scale=new_module_lr_mult,
        fused=bool(t_cfg.get("adamw_fused", True)),
        device=device,
        optimizer_name=optimizer_name,
        muon_lr=None if t_cfg.get("muon_lr") is None else float(t_cfg["muon_lr"]),
        muon_weight_decay=None if t_cfg.get("muon_weight_decay") is None else float(t_cfg["muon_weight_decay"]),
        muon_momentum=eff_muon_momentum,
        muon_nesterov=bool(t_cfg.get("muon_nesterov", True)),
        muon_nesterov_alpha=eff_muon_nesterov_alpha,
        muon_ns_steps=int(t_cfg.get("muon_ns_steps", 5)),
        muon_precond=eff_muon_precond,
        muon_rms_scale=float(t_cfg.get("muon_rms_scale", 0.2)),
        muon_scale_mode=eff_muon_scale_mode,
        muon_mup_d_ref=eff_muon_mup_d_ref,
        muon_include_conv1x1=bool(t_cfg.get("muon_include_conv1x1", False)),
        muon_include_siren_kernels=bool(t_cfg.get("muon_include_siren_kernels", False)),
        adamw_cautious=eff_adamw_cautious,
        separate_backbone_groups=(freeze_backbone_frac > 0.0),
    )
    if is_main and optimizer_name == "muon" and hasattr(optimizer, "param_count_summary"):
        msum = optimizer.param_count_summary()
        print(
            f"[distill] Muon partition: muon={msum['muon_params']/1e6:.2f}M ({msum['muon_tensors']} tensors, "
            f"muon_lr={eff_muon_lr:.2e}, muon_wd={eff_muon_wd:g}, mom={eff_muon_momentum:g}, "
            f"precond={eff_muon_precond}, alpha={eff_muon_nesterov_alpha:g}, scale={eff_muon_scale_mode}), "
            f"aux_adamw={msum['adamw_params']/1e6:.2f}M ({msum['adamw_tensors']} tensors, "
            f"adamw_lr={eff_adamw_lr:.2e}, adamw_wd={eff_adamw_wd:g}, cautious={eff_adamw_cautious})"
        )

    # 5. Modular Distillation Loss Suite
    criterion = DistillVOSLoss(
        gt_weight=float(l_cfg.get("gt_weight", 1.0)),
        ce_weight=float(l_cfg.get("ce_weight", 1.0)),
        dice_weight=float(l_cfg.get("dice_weight", 1.0)),
        bce_weight=float(l_cfg.get("bce_weight", 0.5)),
        aux_weight=float(l_cfg.get("aux_weight", 0.25)),
        bootstrapped_top_p=float(l_cfg.get("bootstrapped_top_p", 0.15)),
        bootstrapped_warmup_steps=int(l_cfg.get("bootstrapped_warmup_steps", 2000)),
        bootstrapped_warmup_frac=l_cfg.get("bootstrapped_warmup_frac", 0.10),
        empty_max_logit_weight=empty_max_logit_weight,
        empty_max_logit_margin=empty_max_logit_margin,
        empty_topk_pixels=empty_topk_pixels,
        boundary_loss_weight=boundary_loss_weight,
        boundary_kernel=boundary_kernel,
        boundary_tversky_beta=boundary_tversky_beta,
        boundary_focal_gamma=boundary_focal_gamma,
        tiny_obj_loss_boost=tiny_obj_loss_boost,
        tiny_obj_area_thresh=tiny_obj_area_thresh,
        aux_pass1_weight=aux_pass1_weight,
        aux_pass1_unc_boost=aux_pass1_unc_boost,
        iou_head_weight=iou_head_weight,
        iou_head_beta=iou_head_beta,
        occ_head_weight=occ_head_weight,
        occ_head_focal_gamma=occ_head_focal_gamma,
        occ_head_pos_weight=occ_head_pos_weight,
        occ_head_focal_gamma_neg=occ_head_focal_gamma_neg,
        occ_iou_alpha=occ_iou_alpha,
        empty_softcap_tau=empty_softcap_tau,
        ohem_visible_only=ohem_visible_only,
        dice_visible_only=dice_visible_only,
        ddp_sync_loss_denom=ddp_sync_loss_denom,
        distractor_margin_weight=distractor_margin_weight,
        distractor_margin=distractor_margin,
        distractor_topk=distractor_topk,
        multimask_oracle_weight=multimask_oracle_weight,
        multimask_iou_weight=multimask_iou_weight,
        multimask_iou_beta=multimask_iou_beta,
        hard_frame_mine_alpha=hard_frame_mine_alpha,
        tversky_beta=tversky_beta,
        reentry_aux_weight=reentry_aux_weight,
        self_kd_logit_weight=self_kd_logit_weight,
        self_kd_temperature=self_kd_temp,
        self_kd_binary_weight=float(self_kd_cfg.get("binary_weight", 1.0)),
        self_kd_multiclass_weight=float(self_kd_cfg.get("multiclass_weight", 0.5)),
        self_kd_boundary_alpha=float(self_kd_cfg.get("boundary_alpha", 1.0)),
        self_kd_boundary_kernel=int(self_kd_cfg.get("boundary_kernel", 3)),
        self_kd_schedule=str(self_kd_cfg.get("schedule", "constant")),
        self_kd_min_ratio=float(self_kd_cfg.get("min_ratio", 0.0)),
        self_kd_ens_alpha=self_kd_ens_alpha,
        feat_weight=float(l_cfg.get("feat_weight", 1.0)),
        feat_schedule=str(l_cfg.get("feat_schedule", "cosine")),
        feat_min_ratio=float(l_cfg.get("feat_min_ratio", 0.2)),
        feat_scale_weights=l_cfg.get("feat_scale_weights"),
        feat_cosine_weight=float(l_cfg.get("feat_cosine_weight", 1.0)),
        feat_l1_weight=float(l_cfg.get("feat_l1_weight", 1.0)),
        feat_l2_weight=float(l_cfg.get("feat_l2_weight", 0.0)),
        feat_smooth_l1_beta=float(l_cfg.get("feat_smooth_l1_beta", 0.5)),
        feat_normalize_teacher=bool(l_cfg.get("feat_normalize_teacher", True)),
        feat_normalize_student_for_reg=bool(l_cfg.get("feat_normalize_student_for_reg", False)),
        temporal_delta_weight=float(l_cfg.get("temporal_delta_weight", 0.25)),
        logit_weight=float(l_cfg.get("logit_weight", 1.0)),
        logit_schedule=str(l_cfg.get("logit_schedule", "constant")),
        logit_min_ratio=float(l_cfg.get("logit_min_ratio", 0.0)),
        logit_temperature=float(l_cfg.get("logit_temperature", 2.0)),
        logit_binary_weight=float(l_cfg.get("logit_binary_weight", 1.0)),
        logit_multiclass_weight=float(l_cfg.get("logit_multiclass_weight", 0.5)),
        logit_boundary_alpha=float(l_cfg.get("logit_boundary_alpha", 0.0)),
        logit_boundary_kernel=int(l_cfg.get("logit_boundary_kernel", 3)),
        affinity_weight=float(l_cfg.get("affinity_weight", 0.0)),
        affinity_mode=str(l_cfg.get("affinity_mode", "both")),
        affinity_scale_key=str(l_cfg.get("affinity_scale_key", "feat_16")),
        affinity_max_tokens=int(l_cfg.get("affinity_max_tokens", 1024)),
        teacher_feat16_key=str(l_cfg.get("teacher_feat16_key", "feat_16")),
        aux_feat_weight=float(l_cfg.get("aux_feat_weight", 0.0)),
        aux_feat_schedule=str(l_cfg.get("aux_feat_schedule", "cosine")),
        aux_feat_min_ratio=float(l_cfg.get("aux_feat_min_ratio", 0.2)),
        aux_feat_scale_key=aux_feat_scale_key,
        aux_temporal_delta_weight=float(l_cfg.get("aux_temporal_delta_weight", 0.0)),
        aux_affinity_weight=float(l_cfg.get("aux_affinity_weight", 0.0)),
        stage1_aux_feat_weight=l_cfg.get("stage1_aux_feat_weight"),
        teacher_s8_weight=teacher_s8_weight,
        teacher_s8_schedule=str(l_cfg.get("teacher_s8_schedule", "cosine")),
        teacher_s8_min_ratio=float(l_cfg.get("teacher_s8_min_ratio", 0.2)),
        stage1_teacher_s8_weight=l_cfg.get("stage1_teacher_s8_weight"),
        mem_stage_teacher_s8_weight=l_cfg.get("mem_stage_teacher_s8_weight"),
        stage1_frac=float(l_cfg.get("stage1_frac", 0.0)),
        stage1_gt_weight=float(l_cfg.get("stage1_gt_weight", 0.25)),
        stage1_feat_weight=float(l_cfg.get("stage1_feat_weight", 2.0)),
        stage1_logit_weight=float(l_cfg.get("stage1_logit_weight", 0.0)),
        stage1_affinity_weight=l_cfg.get("stage1_affinity_weight"),
        teacher_stop_frac=teacher_stop_frac,
        teacher_decay_mode=teacher_decay_mode,
        teacher_taper_start=teacher_taper_start,
        stage_mem_start=stage_mem_start,
        mem_stage_feat_weight=l_cfg.get("mem_stage_feat_weight"),
        mem_stage_logit_weight=float(l_cfg.get("mem_stage_logit_weight", 0.5)),
        mem_stage_use_scene_mem_feat=bool(l_cfg.get("mem_stage_use_scene_mem_feat", True)),
        mem_stage_affinity_weight=l_cfg.get("mem_stage_affinity_weight"),
        mem_stage_aux_feat_weight=l_cfg.get("mem_stage_aux_feat_weight"),
    ).to(device)

    # 6. Auto-resume from local last.ckpt (or opt-in co-basin --resume-from-fork) BEFORE compile/DDP wrap
    start_step = 0
    best_jf = -1.0
    best_select_score = -1.0
    best_ema_name = "raw"
    resume_epoch = 0
    resume_epoch_post_drop = 0
    nan_skips = 0
    prior_train_elapsed_sec = 0.0
    prior_total_wall_sec = 0.0
    prior_total_clips = 0
    resume_last_full_eval_elapsed_sec = 0.0
    resume_ema_state: Optional[Dict[str, Any]] = None
    fork_saved = False
    fork_ckpt_path: Optional[str] = None
    if will_resume:
        ckpt = preloaded_resume_ckpt if preloaded_resume_ckpt is not None else safe_torch_load(last_ckpt, map_location="cpu")
        preloaded_resume_ckpt = None
        raw_model.load_state_dict(ckpt["model"], strict=True)
        if projectors is not None and ckpt.get("projectors") is not None:
            projectors.load_state_dict(ckpt["projectors"], strict=True)
        if aux_projectors is not None and ckpt.get("aux_projectors") is not None:
            aux_projectors.load_state_dict(ckpt["aux_projectors"], strict=True)
        if s8_projector is not None and ckpt.get("s8_projector") is not None:
            s8_projector.load_state_dict(ckpt["s8_projector"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("ema_tracker") is not None:
            resume_ema_state = ckpt["ema_tracker"]
        start_step = int(ckpt.get("step", 0))
        best_jf = float(ckpt.get("best_jf", -1.0))
        best_ema_name = str(ckpt.get("best_ema", "raw"))
        ckpt_select_metric = str(ckpt.get("select_metric", "davis") or "davis").lower()
        if ckpt_select_metric == select_metric:
            best_select_score = float(ckpt.get("best_select_score", best_jf if select_metric == "davis" else -1.0))
        else:
            # Selection metric changed across resume: restart best tracking so scores stay comparable.
            best_select_score = -1.0
            if is_main:
                print(
                    f"[distill] WARNING: select_metric changed on resume ({ckpt_select_metric} -> {select_metric}); "
                    f"resetting best selection score"
                )
        prior_train_elapsed_sec = float(ckpt.get("train_elapsed_sec", 0.0))
        prior_total_wall_sec = float(ckpt.get("total_wall_sec", prior_train_elapsed_sec))
        prior_total_clips = int(ckpt.get("total_clips_seen", 0))
        resume_last_full_eval_elapsed_sec = float(ckpt.get("last_full_eval_elapsed_sec", prior_train_elapsed_sec))
        _tb_res = float(t_cfg.get("time_budget_sec", 0.0))
        _ts_res = int(t_cfg.get("total_steps", 0))
        _res_prog = (
            max(0.0, min(1.0, prior_train_elapsed_sec / _tb_res))
            if _tb_res > 0.0
            else max(0.0, min(1.0, float(start_step) / float(max(_ts_res, 1))))
        )
        resume_epoch, resume_epoch_post_drop = _resolve_resume_epochs(
            ckpt, resume_progress=_res_prog, teacher_stop_frac=teacher_stop_frac
        )
        nan_skips = int(ckpt.get("nan_skips", 0))
        fork_saved = bool(ckpt.get("fork_saved", False))
        raw_fork_p = ckpt.get("fork_ckpt_path")
        fork_ckpt_path = str(raw_fork_p) if raw_fork_p else None
        del ckpt
        # `W23-RESUME-1` fix: mix `start_step` into RNG seeds on resume so single-GPU & worker/GPU
        # augmentation RNGs never replay Step-0 batches/augmentations identically after restart.
        if start_step > 0:
            _res_rng_seed = (rank_seed + start_step * 7919) & 0x7FFFFFFF
            random.seed(_res_rng_seed)
            np.random.seed(_res_rng_seed)
            torch.manual_seed(_res_rng_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(_res_rng_seed)
        if is_main:
            print(
                f"[distill] Resumed {last_ckpt} step={start_step} elapsed={prior_train_elapsed_sec:.1f}s "
                f"best_jf={best_jf:.4f} ({best_ema_name}) nan_skips={nan_skips}"
            )
    elif will_resume_fork:
        assert fork_source_path is not None
        ckpt = preloaded_resume_ckpt if preloaded_resume_ckpt is not None else safe_torch_load(fork_source_path, map_location="cpu")
        preloaded_resume_ckpt = None
        raw_model.load_state_dict(ckpt["model"], strict=True)
        if projectors is not None and ckpt.get("projectors") is not None:
            projectors.load_state_dict(ckpt["projectors"], strict=True)
        if aux_projectors is not None and ckpt.get("aux_projectors") is not None:
            aux_projectors.load_state_dict(ckpt["aux_projectors"], strict=True)
        if s8_projector is not None and ckpt.get("s8_projector") is not None:
            s8_projector.load_state_dict(ckpt["s8_projector"], strict=True)
        if ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("ema_tracker") is not None:
            resume_ema_state = ckpt["ema_tracker"]
        start_step = int(ckpt.get("step", 0))
        prior_train_elapsed_sec = float(ckpt.get("train_elapsed_sec", 0.0))
        prior_total_clips = int(ckpt.get("total_clips_seen", 0))
        resume_last_full_eval_elapsed_sec = prior_train_elapsed_sec
        _tb_res = float(t_cfg.get("time_budget_sec", 0.0))
        _ts_res = int(t_cfg.get("total_steps", 0))
        _res_prog = (
            max(0.0, min(1.0, prior_train_elapsed_sec / _tb_res))
            if _tb_res > 0.0
            else max(0.0, min(1.0, float(start_step) / float(max(_ts_res, 1))))
        )
        resume_epoch, resume_epoch_post_drop = _resolve_resume_epochs(
            ckpt, resume_progress=_res_prog, teacher_stop_frac=teacher_stop_frac
        )
        src_fork_prog = ckpt.get("fork_progress")
        if save_fork_frac > 0.0 and src_fork_prog is not None and float(src_fork_prog) >= save_fork_frac - 1e-9:
            fork_saved = True
        del ckpt
        if start_step > 0:
            _res_rng_seed = (rank_seed + start_step * 7919) & 0x7FFFFFFF
            random.seed(_res_rng_seed)
            np.random.seed(_res_rng_seed)
            torch.manual_seed(_res_rng_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(_res_rng_seed)
        if is_main:
            print(
                f"[distill] Forked co-basin branch from {fork_source_path} step={start_step} "
                f"elapsed={prior_train_elapsed_sec:.1f}s seed={base_seed} (fresh best tracking)"
            )

    # 7. Compile + DDP Wrap
    stage1_frac = float(l_cfg.get("stage1_frac", 0.0))
    stage1_backbone_only = bool(l_cfg.get("stage1_backbone_only", False)) and (stage1_frac > 0.0)
    if teacher_none and stage1_backbone_only:
        stage1_backbone_only = False
        _w_s1b = (
            "loss.stage1_backbone_only=true without a teacher would produce exact 0.0 loss/grads "
            "during Stage 1 while weight_decay shrinks weights; auto-disabling stage1_backbone_only=false"
        )
        teacher_none_warnings.append(_w_s1b)
        if is_main:
            print(f"[distill] WARNING (teacher none): {_w_s1b}")
    compile_mode = str(t_cfg.get("compile_mode", "none"))
    compile_scope = str(t_cfg.get("compile_scope", "regional"))
    compile_fullgraph = bool(t_cfg.get("compile_fullgraph", False))
    use_no_sync = bool(ddp_cfg.get("use_no_sync", True))
    tbptt_will_split = tbptt_chunk_len > 0 and (
        clip_len > tbptt_chunk_len
        or (stage1_frac > 0.0 and stage1_clip_len > tbptt_chunk_len)
        or (need_post_drop_stepup and stage2_clip_len > tbptt_chunk_len)
    )
    will_use_no_sync_now = use_no_sync and (
        grad_accum > 1
        or (stage1_frac > 0.0 and stage1_grad_accum > 1)
        or (need_post_drop_stepup and stage2_grad_accum > 1)
        or tbptt_will_split
    )
    dynamo_min_limit = 128 if (bool(s2_stepup["shape_changed"]) or tbptt_will_split) else 64
    dynamo_min_accum = 1024 if (bool(s2_stepup["shape_changed"]) or tbptt_will_split) else 512

    train_wrapper = DistillTrainWrapper(
        student=raw_model,
        projectors=projectors,
        mem_update_stride=int(m_cfg.get("mem_update_stride", 1)),
        aux_projectors=aux_projectors,
        s8_projector=s8_projector,
    )
    train_model = _wrap_ddp_and_compile(
        wrapper=train_wrapper,
        compile_mode=compile_mode,
        compile_fullgraph=compile_fullgraph,
        distributed=distributed,
        local_rank=local_rank,
        ddp_cfg=ddp_cfg,
        force_find_unused=stage1_backbone_only,
        will_use_no_sync=will_use_no_sync_now,
        compile_scope=compile_scope,
        dynamo_min_limit=dynamo_min_limit,
        dynamo_min_accum=dynamo_min_accum,
    )

    # 7b. Parallel Multi-EMA Shadow Tracker (built AFTER DDP wrap/broadcast — `128M-P1-11` fix)
    # Tracks pure student weights ONLY; restores saved shadow state cleanly on resume/fork.
    ema_tracker = _build_and_restore_ema_tracker(
        raw_model,
        cfg.get("ema"),
        resume_ema_state=resume_ema_state,
    )
    resume_ema_state = None

    # 7c. Opt-in Wave-22 frozen eager EMA consistency teacher (built after post-DDP EMA init/restore)
    consistency_loss_fn: Optional[TemporalConsistencyLoss] = None
    consistency_refresher: Optional[EMATeacherRefresher] = None
    if consistency_enabled:
        if ema_tracker is None or consistency_shadow not in ema_tracker.names:
            raise ValueError(
                f"consistency.teacher=ema:{consistency_shadow} but that shadow is not tracked "
                f"(ema shadows: {ema_tracker.names if ema_tracker is not None else []})"
            )
        _cons_sh_cfg = ema_tracker.shadows[consistency_shadow].config
        if _cons_sh_cfg.mode == "swa_stage2" and float(_cons_sh_cfg.start_frac) > consistency_start_frac:
            if is_main:
                print(
                    f"[distill] WARNING: consistency.teacher=ema:{consistency_shadow} uses mode='swa_stage2' "
                    f"(start_frac={float(_cons_sh_cfg.start_frac):g} > consistency.start_frac={consistency_start_frac:g}); "
                    f"it is an un-averaged raw student copy until progress >= {float(_cons_sh_cfg.start_frac):g}. "
                    f"Prefer 'ema:power_s02' or set consistency.start_frac >= {float(_cons_sh_cfg.start_frac):g}."
                )
        cons_m_cfg = dict(m_cfg)
        cons_m_cfg["drop_path_rate"] = 0.0
        cons_m_cfg["grad_checkpointing"] = False
        cons_teacher_model = build_student_model(cons_m_cfg, crop_hw=crop_hw, clip_len=model_ref_t).to(device)
        consistency_refresher = EMATeacherRefresher(
            cons_teacher_model,
            shadow_name=consistency_shadow,
            refresh_every=consistency_refresh_every,
        )
        # Frozen eval-mode teacher: cache static FFT filters (cleared on every EMA refresh)
        _cons_cache_fn = getattr(cons_teacher_model, "enable_static_filter_cache", None)
        if callable(_cons_cache_fn):
            _cons_cache_fn()
        consistency_loss_fn = TemporalConsistencyLoss(
            temperature=float(cons_cfg.get("temperature", 1.0)),
            binary_weight=float(cons_cfg.get("binary_weight", 1.0)),
            multiclass_weight=float(cons_cfg.get("multiclass_weight", 0.5)),
            conf_thresh=float(cons_cfg.get("conf_thresh", 0.0)),
            conf_power=float(cons_cfg.get("conf_power", 1.0)),
        ).to(device)

    # 8. DataLoader(s) — supports optional faster Stage-1 clip length, Stage-2 post-teacher step-up
    # (all >= 4!), and opt-in Wave-16 training-split source-weighted sampling (`--source-weights`).
    VOSTrainClipDataset, _ = get_vos_dataset_classes()
    num_workers = int(d_cfg.get("num_workers", 4))
    parsed_source_weights: Dict[str, float] = parse_source_weights(d_cfg.get("source_weights"))
    source_sampling_shares: Optional[Dict[str, float]] = None

    def _build_loader(
        c_len: int,
        bs: int,
        seed_offset: int = 0,
        loader_crop_hw: Optional[Tuple[int, int]] = None,
    ) -> Tuple[DataLoader, Optional[Any]]:
        nonlocal source_sampling_shares
        eff_hw = crop_hw if loader_crop_hw is None else loader_crop_hw
        resume_seed_shift = (start_step * 7919) if ((will_resume or will_resume_fork) and start_step > 0) else 0
        ds_kwargs: Dict[str, Any] = dict(
            manifest_path=d_cfg["train_manifest"],
            data_root=d_cfg["data_root"],
            clip_len=c_len,
            crop_hw=eff_hw,
            max_objects=int(d_cfg.get("max_objects", 3)),
            max_stride=int(d_cfg.get("max_stride", 5)),
            reverse_prob=float(d_cfg.get("reverse_prob", 0.25)),
            dataset_weights=d_cfg.get("dataset_weights"),
            seed=(base_seed + seed_offset + resume_seed_shift) & 0x7FFFFFFF,
        )
        ds_sig = inspect.signature(VOSTrainClipDataset.__init__).parameters
        if "tiny_zoom_prob" in ds_sig:
            ds_kwargs["tiny_zoom_prob"] = tiny_zoom_prob
            if d_cfg.get("tiny_zoom_scale_range") is not None and "tiny_zoom_scale_range" in ds_sig:
                r = d_cfg["tiny_zoom_scale_range"]
                ds_kwargs["tiny_zoom_scale_range"] = (float(r[0]), float(r[1]))
            if d_cfg.get("tiny_zoom_area_range") is not None and "tiny_zoom_area_range" in ds_sig:
                r = d_cfg["tiny_zoom_area_range"]
                ds_kwargs["tiny_zoom_area_range"] = (float(r[0]), float(r[1]))
        elif tiny_zoom_prob > 0.0:
            raise TypeError(
                "data.tiny_zoom_prob > 0 requested, but VOSTrainClipDataset does not support tiny_zoom_prob"
            )
        if "temporal_stride_mix" in ds_sig:
            ds_kwargs["temporal_stride_mix"] = temporal_stride_mix
        elif temporal_stride_mix:
            raise TypeError(
                "data.temporal_stride_mix=True requested, but VOSTrainClipDataset does not support temporal_stride_mix"
            )
        if "scale_jitter_prob" in ds_sig:
            ds_kwargs["scale_jitter_prob"] = scale_jitter_prob
            if d_cfg.get("scale_jitter_range") is not None and "scale_jitter_range" in ds_sig:
                r = d_cfg["scale_jitter_range"]
                ds_kwargs["scale_jitter_range"] = (float(r[0]), float(r[1]))
        elif scale_jitter_prob > 0.0:
            raise TypeError(
                "data.scale_jitter_prob > 0 requested, but VOSTrainClipDataset does not support scale_jitter_prob"
            )
        if "prompt_part_drop_prob" in ds_sig:
            ds_kwargs["prompt_part_drop_prob"] = prompt_part_drop_prob
        elif prompt_part_drop_prob > 0.0:
            raise TypeError(
                "data.prompt_part_drop_prob > 0 requested, but VOSTrainClipDataset does not support prompt_part_drop_prob"
            )
        if "synth_occlusion_prob" in ds_sig:
            ds_kwargs["synth_occlusion_prob"] = synth_occlusion_prob
            if d_cfg.get("synth_occlusion_len_range") is not None and "synth_occlusion_len_range" in ds_sig:
                r = d_cfg["synth_occlusion_len_range"]
                ds_kwargs["synth_occlusion_len_range"] = (int(r[0]), int(r[1]))
            if d_cfg.get("synth_occlusion_full_prob") is not None and "synth_occlusion_full_prob" in ds_sig:
                ds_kwargs["synth_occlusion_full_prob"] = float(d_cfg["synth_occlusion_full_prob"])
            if (
                d_cfg.get("synth_occlusion_cross_video_prob") is not None
                and "synth_occlusion_cross_video_prob" in ds_sig
            ):
                ds_kwargs["synth_occlusion_cross_video_prob"] = float(
                    d_cfg["synth_occlusion_cross_video_prob"]
                )
        elif synth_occlusion_prob > 0.0:
            raise TypeError(
                "data.synth_occlusion_prob > 0 requested, but VOSTrainClipDataset does not support synth_occlusion_prob"
            )
        if "lookalike_paste_prob" in ds_sig:
            ds_kwargs["lookalike_paste_prob"] = lookalike_paste_prob
        elif lookalike_paste_prob > 0.0:
            raise TypeError(
                "data.lookalike_paste_prob > 0 requested, but VOSTrainClipDataset does not support lookalike_paste_prob"
            )
        for _aug_k, _aug_v in wave22_aug_probs.items():
            if _aug_k in ds_sig:
                ds_kwargs[_aug_k] = _aug_v
            elif _aug_v > 0.0:
                raise TypeError(f"data.{_aug_k} > 0 requested, but VOSTrainClipDataset does not support {_aug_k}")
        for _opt_k in WAVE22_AUG_FLOAT_KNOBS:
            if d_cfg.get(_opt_k) is not None and _opt_k in ds_sig:
                ds_kwargs[_opt_k] = float(d_cfg[_opt_k])
        for _opt_k in WAVE22_AUG_INT_KNOBS:
            if d_cfg.get(_opt_k) is not None and _opt_k in ds_sig:
                ds_kwargs[_opt_k] = int(d_cfg[_opt_k])
        for _opt_k in WAVE22_AUG_PAIR_KNOBS:
            if d_cfg.get(_opt_k) is not None and _opt_k in ds_sig:
                _r = d_cfg[_opt_k]
                ds_kwargs[_opt_k] = (float(_r[0]), float(_r[1]))
        # Wave-23 aug-lab next-gen suite forwarding (PLUMBING_SPEC_WAVE23.md)
        for _aug_k, _aug_v in wave23_aug_probs.items():
            if _aug_k in ds_sig:
                ds_kwargs[_aug_k] = _aug_v
            elif _aug_v > 0.0:
                raise TypeError(f"data.{_aug_k} > 0 requested, but VOSTrainClipDataset does not support {_aug_k}")
        if "copy_paste_max_pastes" in ds_sig:
            ds_kwargs["copy_paste_max_pastes"] = copy_paste_max_pastes
        elif copy_paste_max_pastes > 1:
            raise TypeError(
                "data.copy_paste_max_pastes > 1 requested, but VOSTrainClipDataset does not support copy_paste_max_pastes"
            )
        if "adaptive_source_aug" in ds_sig:
            ds_kwargs["adaptive_source_aug"] = adaptive_source_aug
        elif adaptive_source_aug:
            raise TypeError(
                "data.adaptive_source_aug=True requested, but VOSTrainClipDataset does not support adaptive_source_aug"
            )
        if d_cfg.get("occluder_sweep_max_tilt_deg") is not None and "occluder_sweep_max_tilt_deg" in ds_sig:
            ds_kwargs["occluder_sweep_max_tilt_deg"] = float(d_cfg["occluder_sweep_max_tilt_deg"])
        if d_cfg.get("occluder_sweep_feather_px") is not None and "occluder_sweep_feather_px" in ds_sig:
            ds_kwargs["occluder_sweep_feather_px"] = int(d_cfg["occluder_sweep_feather_px"])
        if d_cfg.get("occluder_sweep_width_range") is not None and "occluder_sweep_width_range" in ds_sig:
            _r = d_cfg["occluder_sweep_width_range"]
            ds_kwargs["occluder_sweep_width_range"] = (float(_r[0]), float(_r[1]))
        if d_cfg.get("adaptive_source_aug_scales") is not None and "adaptive_source_aug_scales" in ds_sig:
            ds_kwargs["adaptive_source_aug_scales"] = d_cfg["adaptive_source_aug_scales"]
        ds = VOSTrainClipDataset(**ds_kwargs)
        samp: Optional[Any]
        if parsed_source_weights:
            if not hasattr(ds, "compute_sample_weights"):
                raise TypeError(
                    "data.source_weights requested, but VOSTrainClipDataset does not implement compute_sample_weights"
                )
            sample_w, _, eff_shares = ds.compute_sample_weights(parsed_source_weights)
            if source_sampling_shares is None:
                source_sampling_shares = {k: round(float(v), 6) for k, v in eff_shares.items()}
                if is_main:
                    share_str = ", ".join(f"{k}={v * 100:.1f}%" for k, v in eff_shares.items())
                    print(
                        f"[distill] Training-split source-weighted sampling active "
                        f"({parsed_source_weights}): {share_str}"
                    )
            samp = DistributedWeightedSampler(
                sample_w,
                num_samples=len(ds),
                num_replicas=world_size,
                rank=rank,
                seed=base_seed + seed_offset,
                drop_last=True,
            )
        else:
            samp = (
                DistributedSampler(
                    ds,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=True,
                    seed=base_seed + seed_offset,
                    drop_last=True,
                )
                if distributed
                else None
            )
        dl_gen: Optional[torch.Generator] = None
        if samp is None:
            # `W23-RESUME-1` fix: pass a step-mixed generator to single-GPU `DataLoader(shuffle=True)`
            # so resumed single-GPU runs draw a fresh permutation instead of replaying Step 0.
            dl_gen = torch.Generator()
            dl_gen.manual_seed((rank_seed + seed_offset + resume_seed_shift) & 0x7FFFFFFF)
        dl = DataLoader(
            ds,
            batch_size=bs,
            shuffle=(samp is None),
            sampler=samp,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            persistent_workers=(num_workers > 0),
            worker_init_fn=_worker_init_fn,
            generator=dl_gen,
        )
        return dl, samp

    loader_s2: Optional[DataLoader]
    sampler_s2: Optional[Any]
    loader_s2, sampler_s2 = _build_loader(clip_len, batch_size, seed_offset=0, loader_crop_hw=crop_hw)
    need_separate_s1_loader = (stage1_frac > 0.0) and (
        stage1_clip_len != clip_len or stage1_batch_size != batch_size
    )
    if need_separate_s1_loader:
        loader_s1: Optional[DataLoader]
        sampler_s1: Optional[Any]
        loader_s1, sampler_s1 = _build_loader(
            stage1_clip_len, stage1_batch_size, seed_offset=31337, loader_crop_hw=crop_hw
        )
    else:
        loader_s1, sampler_s1 = loader_s2, sampler_s2

    epoch_s2 = resume_epoch
    epoch_s1 = resume_epoch
    epoch_post_drop = resume_epoch_post_drop
    if sampler_s2 is not None:
        sampler_s2.set_epoch(epoch_s2)
    if sampler_s1 is not None and sampler_s1 is not sampler_s2:
        sampler_s1.set_epoch(epoch_s1)
    iter_s2: Optional[Any] = iter(loader_s2)
    iter_s1: Optional[Any] = iter(loader_s1) if need_separate_s1_loader else iter_s2

    loader_post_drop: Optional[DataLoader] = None
    sampler_post_drop: Optional[Any] = None
    iter_post_drop: Optional[Any] = None

    def _next_batch(in_stage1: bool, in_post_drop: bool = False) -> Dict[str, Any]:
        nonlocal epoch_s1, epoch_s2, epoch_post_drop, iter_s1, iter_s2, iter_post_drop
        if in_post_drop and loader_post_drop is not None:
            assert iter_post_drop is not None
            try:
                return next(iter_post_drop)
            except StopIteration:
                epoch_post_drop += 1
                if sampler_post_drop is not None:
                    sampler_post_drop.set_epoch(epoch_post_drop)
                iter_post_drop = iter(loader_post_drop)
                return next(iter_post_drop)
        if in_stage1 and need_separate_s1_loader:
            assert loader_s1 is not None and iter_s1 is not None
            try:
                return next(iter_s1)
            except StopIteration:
                epoch_s1 += 1
                if sampler_s1 is not None:
                    sampler_s1.set_epoch(epoch_s1)
                iter_s1 = iter(loader_s1)
                return next(iter_s1)
        assert loader_s2 is not None and iter_s2 is not None
        try:
            return next(iter_s2)
        except StopIteration:
            epoch_s2 += 1
            if sampler_s2 is not None:
                sampler_s2.set_epoch(epoch_s2)
            iter_s2 = iter(loader_s2)
            return next(iter_s2)

    # 9. Budget & Schedule Controls
    time_budget_sec = float(t_cfg.get("time_budget_sec", 0.0))
    total_steps_cap = int(t_cfg.get("total_steps", 0))
    if time_budget_sec <= 0.0 and total_steps_cap <= 0:
        raise ValueError("Must configure either positive train.time_budget_sec or positive train.total_steps")

    warmup_frac = float(t_cfg.get("warmup_frac", 0.05))
    warmup_steps = int(t_cfg.get("warmup_steps", 0))
    min_lr_ratio = float(t_cfg.get("min_lr_ratio", 0.01))
    clip_grad = float(t_cfg.get("clip_grad", 1.0))
    log_every = max(int(t_cfg.get("log_every", 25)), 1)
    val_every_sec = float(t_cfg.get("val_every_sec", 0.0))
    val_every_steps = int(t_cfg.get("val_every", 0))
    save_every_sec = float(t_cfg.get("save_every_sec", 0.0))
    save_every_steps = int(t_cfg.get("save_every", 0))
    val_autolabel_periodic = bool(e_cfg.get("val_autolabel_periodic", False))
    include_raw_in_val = bool(e_cfg.get("include_raw_in_val", True))

    _EAGER_MODES = ("none", "off", "eager", "false", "0", "")
    default_warmup_steps = 2 if compile_mode.lower() not in _EAGER_MODES else 1
    compile_warmup_steps = int(t_cfg.get("compile_warmup_steps", default_warmup_steps))
    if total_steps_cap > 0 and compile_warmup_steps >= total_steps_cap:
        compile_warmup_steps = max(0, total_steps_cap - 1)
    if will_resume:
        # On resume, re-measure compile warmup only for freshly compiled runs
        compile_warmup_steps = default_warmup_steps if compile_mode.lower() not in _EAGER_MODES else 0

    trainable_params = (
        list(raw_model.parameters())
        + (list(projectors.parameters()) if projectors is not None else [])
        + (list(aux_projectors.parameters()) if aux_projectors is not None else [])
        + (list(s8_projector.parameters()) if s8_projector is not None else [])
    )
    metrics_jsonl = run_dir / "metrics.jsonl"

    random_occlude_prob = float(d_cfg.get("random_occlude_prob", 0.0))
    random_occlude_min_area = float(d_cfg.get("random_occlude_min_area", 0.04))
    random_occlude_max_area = float(d_cfg.get("random_occlude_max_area", 0.25))
    random_occlude_min_aspect = float(d_cfg.get("random_occlude_min_aspect", 0.4))
    random_occlude_max_aspect = float(d_cfg.get("random_occlude_max_aspect", 2.5))
    random_occlude_max_boxes = int(d_cfg.get("random_occlude_max_boxes", 1))
    random_occlude_fill = str(d_cfg.get("random_occlude_fill", "mixed"))
    random_occlude_apply_to_teacher = bool(d_cfg.get("random_occlude_apply_to_teacher", False))

    def _all_ranks_finite_tensor(ok_tensor: torch.Tensor) -> bool:
        flag = ok_tensor.to(device=device, dtype=torch.int32).reshape(())
        if distributed:
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item() == 1)

    def _broadcast_sync_state(
        elapsed_val: float,
        stop_flag: bool,
        val_flag: bool,
        save_flag: bool,
    ) -> Tuple[float, bool, bool, bool]:
        buf = torch.tensor(
            [
                float(elapsed_val),
                1.0 if stop_flag else 0.0,
                1.0 if val_flag else 0.0,
                1.0 if save_flag else 0.0,
            ],
            device=device,
            dtype=torch.float64,
        )
        if distributed:
            dist.broadcast(buf, src=0)
        return float(buf[0].item()), bool(buf[1].item() > 0.5), bool(buf[2].item() > 0.5), bool(buf[3].item() > 0.5)

    def _save_last_checkpoint(step_num: int, elapsed_s: float, clips_seen: int) -> None:
        if not is_main:
            return
        from src.optim.model_soup import model_w28_retention_metadata

        _w28_ret_meta = model_w28_retention_metadata(raw_model, m_cfg)
        _atomic_torch_save(
            last_ckpt,
            {
                "step": step_num,
                "epoch": epoch_s2,
                "epoch_post_drop": epoch_post_drop,
                "nan_skips": nan_skips,
                "arch": m_cfg["arch"],
                "ref_hw": list(resolved_ref_hw),
                "window_t": resolved_window_t,
                **_w28_ret_meta,
                "best_jf": best_jf,
                "best_ema": best_ema_name,
                "select_metric": select_metric,
                "best_select_score": best_select_score,
                "last_full_eval_elapsed_sec": last_full_eval_elapsed_sec,
                "train_elapsed_sec": elapsed_s,
                "total_wall_sec": prior_total_wall_sec + (time.perf_counter() - t_wall_script_start),
                "total_clips_seen": clips_seen,
                "fork_saved": bool(fork_saved),
                "fork_ckpt_path": fork_ckpt_path,
                "model": _clean_state_dict(raw_model.state_dict()),
                "projectors": _clean_state_dict(projectors.state_dict()) if projectors is not None else None,
                "aux_projectors": _clean_state_dict(aux_projectors.state_dict()) if aux_projectors is not None else None,
                "s8_projector": _clean_state_dict(s8_projector.state_dict()) if s8_projector is not None else None,
                "optimizer": optimizer.state_dict(),
                "ema_tracker": ema_tracker.state_dict() if ema_tracker is not None else None,
                "new_module_missing_keys": list(warmstart_missing_keys),
            },
        )

    def _save_fork_checkpoint(
        step_num: int,
        elapsed_s: float,
        clips_seen: int,
        fork_progress: float,
    ) -> Path:
        out_path = run_dir / f"fork_step{step_num}.ckpt"
        if not is_main:
            return out_path
        primary_ema_sd = (
            ema_tracker.export_state_dict(ema_tracker.names[0], raw_model, cpu=True)
            if (ema_tracker is not None and len(ema_tracker.names) > 0)
            else _clean_state_dict(raw_model.state_dict())
        )
        from src.optim.model_soup import model_w28_retention_metadata

        _w28_fork_ret_meta = model_w28_retention_metadata(raw_model, m_cfg)
        _atomic_torch_save(
            out_path,
            {
                "is_fork": True,
                "fork_frac_target": float(save_fork_frac),
                "fork_progress": float(fork_progress),
                "step": int(step_num),
                "epoch": int(epoch_s2),
                "epoch_post_drop": int(epoch_post_drop),
                "arch": str(m_cfg["arch"]),
                "ref_hw": [int(resolved_ref_hw[0]), int(resolved_ref_hw[1])],
                "window_t": int(resolved_window_t),
                **_w28_fork_ret_meta,
                "train_elapsed_sec": float(elapsed_s),
                "total_clips_seen": int(clips_seen),
                "model": _clean_state_dict(raw_model.state_dict()),
                "ema_model": primary_ema_sd,
                "projectors": _clean_state_dict(projectors.state_dict()) if projectors is not None else None,
                "aux_projectors": _clean_state_dict(aux_projectors.state_dict()) if aux_projectors is not None else None,
                "s8_projector": _clean_state_dict(s8_projector.state_dict()) if s8_projector is not None else None,
                "optimizer": optimizer.state_dict(),
                "ema_tracker": ema_tracker.state_dict() if ema_tracker is not None else None,
                "new_module_missing_keys": list(warmstart_missing_keys),
            },
        )
        _append_jsonl(
            metrics_jsonl,
            {
                "type": "fork_saved",
                "step": int(step_num),
                "elapsed_train_sec": round(float(elapsed_s), 2),
                "fork_frac_target": round(float(save_fork_frac), 4),
                "fork_progress": round(float(fork_progress), 4),
                "fork_ckpt": str(out_path),
            },
        )
        print(
            f"[distill] Saved co-basin fork checkpoint {out_path} at step={step_num} "
            f"(progress={fork_progress:.3f} >= save_fork_frac={save_fork_frac:.2f})"
        )
        return out_path

    # 10. Synchronized Wall-Clock Training Loop
    train_model.train()
    if distributed:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t_loop_enter = time.perf_counter()
    compile_sec = 0.0
    warmup_done = compile_warmup_steps == 0
    dynamo_compiles_after_warmup = _get_dynamo_frame_count()
    train_elapsed_sec = prior_train_elapsed_sec
    t_seg_start = time.perf_counter()
    last_val_elapsed_sec = train_elapsed_sec
    last_save_elapsed_sec = train_elapsed_sec
    last_full_eval_elapsed_sec = float(resume_last_full_eval_elapsed_sec if will_resume else train_elapsed_sec)
    latest_val_variant: Optional[str] = None
    latest_val_davis_variants: Optional[Dict[str, Any]] = None
    periodic_full_eval_records: List[Dict[str, Any]] = (
        _load_existing_periodic_full_eval_records(run_dir, max_step=start_step) if will_resume else []
    )
    backbone_unfrozen_logged = (freeze_backbone_frac <= 0.0)

    running_loss_t = torch.zeros((), device=device, dtype=torch.float64)
    running_gt_t = torch.zeros((), device=device, dtype=torch.float64)
    running_ce_t = torch.zeros((), device=device, dtype=torch.float64)
    running_dice_t = torch.zeros((), device=device, dtype=torch.float64)
    running_bce_t = torch.zeros((), device=device, dtype=torch.float64)
    running_empty_t = torch.zeros((), device=device, dtype=torch.float64)
    running_boundary_t = torch.zeros((), device=device, dtype=torch.float64)
    running_aux_pass1_t = torch.zeros((), device=device, dtype=torch.float64)
    running_iou_t = torch.zeros((), device=device, dtype=torch.float64)
    running_occ_t = torch.zeros((), device=device, dtype=torch.float64)
    running_dist_t = torch.zeros((), device=device, dtype=torch.float64)
    running_mm_t = torch.zeros((), device=device, dtype=torch.float64)
    running_self_kd_t = torch.zeros((), device=device, dtype=torch.float64)
    running_cons_t = torch.zeros((), device=device, dtype=torch.float64)
    running_feat_t = torch.zeros((), device=device, dtype=torch.float64)
    running_aux_feat_t = torch.zeros((), device=device, dtype=torch.float64)
    running_s8_feat_t = torch.zeros((), device=device, dtype=torch.float64)
    running_logit_t = torch.zeros((), device=device, dtype=torch.float64)
    running_aff_t = torch.zeros((), device=device, dtype=torch.float64)
    running_steps = 0
    last_grad_norm_t = torch.zeros((), device=device, dtype=torch.float32)
    t_log = time.perf_counter()

    global_step = start_step
    local_steps_run = 0
    total_clips_seen = prior_total_clips
    steady_steps_run = 0
    steady_clips_seen = 0
    last_stage_logged = 1 if (stage1_frac > 0.0 or teacher_stop_frac < 1.0 or use_3stage_mem_kd) else 0
    transitioned_from_s1_backbone = False
    transitioned_to_post_drop = False
    stage2_transition_step: Optional[int] = None
    stage2_steps_since_transition = 0
    stage2_dynamo_frames_before: Optional[int] = None
    stage2_dynamo_frames_after_settle: Optional[int] = None
    stage2_compile_sec = 0.0
    stage2_first_step_t0: Optional[float] = None
    stage1_steady_clips_snapshot = 0
    stage1_steady_sec_snapshot = 0.0
    stage1_peak_vram_gb = 0.0
    stage2_steady_clips_seen = 0
    stage2_steady_steps_run = 0
    stage2_steady_elapsed_start: Optional[float] = None
    logged_teacher_drop = False
    logged_mem_stage_start = False
    prewarmed_full_video_teacher = False
    any_teacher_present = had_teacher or had_aux_teacher or had_self_kd_teacher

    def _compute_progress(elapsed_s: float, step_idx: int) -> float:
        if time_budget_sec > 0.0:
            return max(0.0, min(1.0, elapsed_s / time_budget_sec))
        return max(0.0, min(1.0, float(step_idx) / float(max(total_steps_cap, 1))))

    cur_elapsed = train_elapsed_sec
    already_completed = (
        (time_budget_sec > 0.0 and cur_elapsed >= time_budget_sec)
        or (total_steps_cap > 0 and global_step >= total_steps_cap)
    )
    if already_completed and is_main:
        print(
            f"[distill] Resumed checkpoint already reached budget "
            f"(step={global_step}, elapsed={cur_elapsed:.1f}s/{time_budget_sec:.0f}s); skipping straight to final eval."
        )
    while not already_completed:
        progress = _compute_progress(cur_elapsed, global_step)
        stage_state = criterion.current_stage_state(progress)
        cur_stage = int(stage_state["stage"])
        teacher_active = (
            any_teacher_present
            and teacher_stop_frac > 0.0
            and (teacher_stop_frac >= 1.0 or progress < teacher_stop_frac)
        )
        if any_teacher_present and not teacher_active and not logged_teacher_drop:
            logged_teacher_drop = True
            # `128M-P1-17` fix: release ALL dropped teachers (primary, aux, self-KD pair) cleanly via
            # `_release_teacher_module` without keeping bound-method locals (`clr_skd`/`clr_skd2`) in `main()`.
            dropped_any_teacher = (
                teacher is not None
                or aux_teacher is not None
                or self_kd_teacher is not None
                or self_kd_teacher2 is not None
            )
            _release_teacher_module(teacher)
            _release_teacher_module(aux_teacher)
            _release_teacher_module(self_kd_teacher)
            _release_teacher_module(self_kd_teacher2)
            teacher = None
            aux_teacher = None
            self_kd_teacher = None
            self_kd_teacher2 = None
            if dropped_any_teacher:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if is_main:
                print(
                    f"[distill] Teacher(s) dropped at step={global_step} elapsed={cur_elapsed:.1f}s "
                    f"(progress={progress:.3f} >= teacher_stop_frac={teacher_stop_frac:.2f}); "
                    f"switching to fast pure-GT VOS sharpening."
                )

        # Optional Stage-2 post-teacher high-res / longer-clip step-up on the EXACT synchronized step!
        in_post_drop_stage = need_post_drop_stepup and (
            teacher_stop_frac <= 0.0 or progress >= teacher_stop_frac
        )
        if in_post_drop_stage and not transitioned_to_post_drop:
            t_trans_start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                stage1_peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            if distributed:
                dist.barrier()
            if warmup_done:
                train_elapsed_sec = cur_elapsed
                stage1_steady_clips_snapshot = steady_clips_seen
                stage1_steady_sec_snapshot = max(cur_elapsed - prior_train_elapsed_sec, 1e-6)
            stage2_transition_step = global_step
            stage2_dynamo_frames_before = _get_dynamo_frame_count()

            # Shut down Stage-1 persistent DataLoader workers & release dropped GPU teacher weights
            iter_s1 = None
            iter_s2 = None
            loader_s1 = None
            loader_s2 = None
            sampler_s1 = None
            sampler_s2 = None
            if teacher_stop_frac < 1.0:
                _release_teacher_module(teacher)
                _release_teacher_module(aux_teacher)
                _release_teacher_module(self_kd_teacher)
                _release_teacher_module(self_kd_teacher2)
                teacher = None
                aux_teacher = None
                self_kd_teacher = None
                self_kd_teacher2 = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Pre-extend SIREN grid_cache & RoPE/mask caches eagerly for Stage-2 shape before compile!
            if bool(s2_stepup["shape_changed"]):
                s2_eff_t = (
                    tbptt_chunk_len
                    if (tbptt_chunk_len > 0 and stage2_clip_len > tbptt_chunk_len)
                    else stage2_clip_len
                )
                _prewarm_stage2_caches(
                    raw_model=raw_model,
                    stage2_clip_len=s2_eff_t,
                    stage2_crop_hw=stage2_crop_hw,
                    device=device,
                    use_bf16=use_bf16,
                )

            loader_post_drop, sampler_post_drop = _build_loader(
                stage2_clip_len,
                stage2_batch_size,
                seed_offset=62674,
                loader_crop_hw=stage2_crop_hw,
            )
            if sampler_post_drop is not None:
                sampler_post_drop.set_epoch(epoch_post_drop)
            iter_post_drop = iter(loader_post_drop)
            train_model.train()
            if distributed:
                dist.barrier()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_seg_start = time.perf_counter()
            t_log += t_seg_start - t_trans_start
            transitioned_to_post_drop = True
            stage2_steps_since_transition = 0
            stage2_first_step_t0 = t_seg_start
            if is_main:
                print(
                    f"[distill] Stage-2 Post-Teacher Step-Up activated at step={global_step} "
                    f"elapsed={cur_elapsed:.1f}s: T={clip_len}->{stage2_clip_len}, "
                    f"HW={crop_hw[0]}x{crop_hw[1]}->{stage2_crop_hw[0]}x{stage2_crop_hw[1]}, "
                    f"bs={batch_size}->{stage2_batch_size}, ga={grad_accum}->{stage2_grad_accum} "
                    f"(prep={t_seg_start - t_trans_start:.2f}s, s1_peak_vram={stage1_peak_vram_gb:.1f}G, "
                    f"dynamo_frames={stage2_dynamo_frames_before})."
                )

        in_stage1 = (stage1_frac > 0.0) and (progress < stage1_frac)
        backbone_only_step = in_stage1 and stage1_backbone_only
        if use_3stage_mem_kd:
            step_teacher_features_only = bool(stage_state["teacher_features_only"])
            if teacher_active and (not step_teacher_features_only) and (not logged_mem_stage_start):
                logged_mem_stage_start = True
                if is_main:
                    print(
                        f"[distill] Stage 2 Progressive Memory KD activated at step={global_step} "
                        f"elapsed={cur_elapsed:.1f}s (progress={progress:.3f} >= stage_mem_start={stage_mem_start:.2f}): "
                        f"full-video SAM-2.1 scene_mem_feat_16={bool(stage_state['use_scene_mem_feat'])} "
                        f"+ soft boundary-logit KD (w_logit={stage_state['w_logit']:.3f})."
                    )
        else:
            step_teacher_features_only = (
                backbone_only_step
                or effective_teacher_features_only
                or (in_stage1 and float(l_cfg.get("stage1_logit_weight", 0.0)) <= 0.0 and not uses_mem_feat)
            )

        # If Stage 1 used backbone-only (find_unused_parameters=True), cleanly transition to
        # Stage 2 static-graph DDP wrapper on the exact synchronized step!
        if stage1_backbone_only and (not in_stage1) and (not transitioned_from_s1_backbone):
            if distributed:
                dist.barrier()
            s2_tbptt_split = tbptt_chunk_len > 0 and (
                clip_len > tbptt_chunk_len
                or (need_post_drop_stepup and stage2_clip_len > tbptt_chunk_len)
            )
            s2_no_sync = use_no_sync and (
                grad_accum > 1
                or (need_post_drop_stepup and stage2_grad_accum > 1)
                or s2_tbptt_split
            )
            train_model = _wrap_ddp_and_compile(
                wrapper=train_wrapper,
                compile_mode="none",  # Regional submodules are already compiled in-place on train_wrapper
                compile_fullgraph=compile_fullgraph,
                distributed=distributed,
                local_rank=local_rank,
                ddp_cfg=ddp_cfg,
                force_find_unused=False,
                will_use_no_sync=s2_no_sync,
                compile_scope=compile_scope,
                dynamo_min_limit=dynamo_min_limit,
                dynamo_min_accum=dynamo_min_accum,
            ) if compile_scope == "regional" else _wrap_ddp_and_compile(
                wrapper=train_wrapper,
                compile_mode=compile_mode,
                compile_fullgraph=compile_fullgraph,
                distributed=distributed,
                local_rank=local_rank,
                ddp_cfg=ddp_cfg,
                force_find_unused=False,
                will_use_no_sync=s2_no_sync,
                compile_scope=compile_scope,
                dynamo_min_limit=dynamo_min_limit,
                dynamo_min_accum=dynamo_min_accum,
            )
            train_model.train()
            transitioned_from_s1_backbone = True
            if is_main:
                print(f"[distill] Transitioned Stage 1 (video backbone) -> Stage 2 (full clip) at step={global_step} elapsed={cur_elapsed:.1f}s")

        freeze_backbone_active = (freeze_backbone_frac > 0.0) and (progress < freeze_backbone_frac)
        if (not freeze_backbone_active) and (not backbone_unfrozen_logged):
            backbone_unfrozen_logged = True
            if is_main:
                print(
                    f"[distill] Backbone unfrozen at step={global_step} elapsed={cur_elapsed:.1f}s "
                    f"(progress={progress:.3f} >= freeze_backbone_frac={freeze_backbone_frac:.2f})"
                )

        cur_lr = _set_lr_by_progress(
            optimizer,
            progress=progress,
            warmup_frac=warmup_frac,
            min_lr_ratio=min_lr_ratio,
            step=global_step,
            warmup_steps=warmup_steps,
            lr_schedule=lr_schedule,
            wsd_decay_frac=wsd_decay_frac,
            wsd_decay_type=wsd_decay_type,
            freeze_backbone_frac=freeze_backbone_frac,
        )
        optimizer.zero_grad(set_to_none=True)

        if in_post_drop_stage and transitioned_to_post_drop:
            active_grad_accum = stage2_grad_accum
            active_bs = stage2_batch_size
        elif in_stage1:
            active_grad_accum = stage1_grad_accum
            active_bs = stage1_batch_size if need_separate_s1_loader else batch_size
        else:
            active_grad_accum = grad_accum
            active_bs = batch_size

        step_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        step_gt_t = torch.zeros((), device=device, dtype=torch.float64)
        step_ce_t = torch.zeros((), device=device, dtype=torch.float64)
        step_dice_t = torch.zeros((), device=device, dtype=torch.float64)
        step_bce_t = torch.zeros((), device=device, dtype=torch.float64)
        step_empty_t = torch.zeros((), device=device, dtype=torch.float64)
        step_boundary_t = torch.zeros((), device=device, dtype=torch.float64)
        step_aux_pass1_t = torch.zeros((), device=device, dtype=torch.float64)
        step_iou_t = torch.zeros((), device=device, dtype=torch.float64)
        step_occ_t = torch.zeros((), device=device, dtype=torch.float64)
        step_dist_t = torch.zeros((), device=device, dtype=torch.float64)
        step_mm_t = torch.zeros((), device=device, dtype=torch.float64)
        step_self_kd_t = torch.zeros((), device=device, dtype=torch.float64)
        step_cons_t = torch.zeros((), device=device, dtype=torch.float64)
        cons_mult = (
            consistency_ramp(progress, consistency_start_frac, consistency_ramp_frac, consistency_end_frac)
            if consistency_enabled
            else 0.0
        )
        if cons_mult > 0.0 and consistency_refresher is not None:
            consistency_refresher.maybe_refresh(global_step, ema_tracker, raw_model)
        step_feat_t = torch.zeros((), device=device, dtype=torch.float64)
        step_aux_feat_t = torch.zeros((), device=device, dtype=torch.float64)
        step_s8_feat_t = torch.zeros((), device=device, dtype=torch.float64)
        step_logit_t = torch.zeros((), device=device, dtype=torch.float64)
        step_aff_t = torch.zeros((), device=device, dtype=torch.float64)

        for micro in range(active_grad_accum):
            batch = _next_batch(in_stage1, in_post_drop=transitioned_to_post_drop)
            frames = batch["frames"].to(device, non_blocking=True)
            masks = batch["masks"].to(device, non_blocking=True)
            prompt_masks = batch["prompt_masks"].to(device, non_blocking=True)
            has_prompt = batch["has_prompt"].to(device, non_blocking=True)
            valid_objects = batch["valid_objects"].to(device, non_blocking=True)
            occ_uncertain_raw = batch.get("occ_uncertain")
            occ_uncertain = (
                occ_uncertain_raw.to(device, dtype=torch.bool, non_blocking=True)
                if occ_uncertain_raw is not None
                else None
            )
            slot_mask_ignore_raw = batch.get("slot_mask_ignore")
            slot_mask_ignore = (
                slot_mask_ignore_raw.to(device, dtype=torch.bool, non_blocking=True)
                if slot_mask_ignore_raw is not None
                else None
            )

            # Fast GPU-side non-prompt frame random occlusion (strictly never modifies prompt frames!)
            frames_student = (
                apply_gpu_random_occlusion(
                    frames=frames,
                    has_prompt=has_prompt,
                    valid_objects=valid_objects,
                    prob=random_occlude_prob,
                    min_area_frac=random_occlude_min_area,
                    max_area_frac=random_occlude_max_area,
                    min_aspect=random_occlude_min_aspect,
                    max_aspect=random_occlude_max_aspect,
                    max_boxes=random_occlude_max_boxes,
                    fill_mode=random_occlude_fill,
                )
                if random_occlude_prob > 0.0
                else frames
            )
            teacher_frames = frames_student if random_occlude_apply_to_teacher else frames
            # Zero-IPC clean GT prompt reconstruction on GPU when prompt_mask_jitter_prob > 0
            # so frozen SAM-2.1 / self_kd / consistency teachers never receive jittered prompts.
            if wave22_aug_probs["prompt_mask_jitter_prob"] > 0.0 and (teacher_active or (cons_mult > 0.0 and consistency_refresher is not None)):
                teacher_prompt_masks = _reconstruct_clean_prompt_masks(
                    masks=masks,
                    has_prompt=has_prompt,
                    valid_objects=valid_objects,
                    dtype=prompt_masks.dtype,
                )
            else:
                teacher_prompt_masks = prompt_masks

            # Wave-23 opt-in Chunk-Carry Truncated-BPTT (tbptt_chunk_len == 0 -> n_chunks == 1, exact legacy)
            total_t = int(frames.shape[1])
            n_chunks = (
                (total_t // tbptt_chunk_len)
                if (tbptt_chunk_len > 0 and total_t > tbptt_chunk_len and not backbone_only_step)
                else 1
            )
            if n_chunks > 1 and (total_t % tbptt_chunk_len != 0):
                raise ValueError(
                    f"Micro-batch clip_len={total_t} is not divisible by train.tbptt_chunk_len={tbptt_chunk_len}"
                )

            # Pre-compute full-clip teachers ONLY when n_chunks > 1 and the teacher needs full-video context
            teacher_full_out: Optional[Dict[str, torch.Tensor]] = None
            skd1_full_out: Optional[Dict[str, torch.Tensor]] = None
            skd2_full_out: Optional[Dict[str, torch.Tensor]] = None
            skd1_uses_carry = (self_kd_teacher is not None) and _model_supports_carry(self_kd_teacher)
            skd2_uses_carry = (self_kd_teacher2 is not None) and _model_supports_carry(self_kd_teacher2)
            if teacher_active:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if teacher is not None:
                        # Pre-warm full-video teacher graph ONCE inside compile warmup so the Stage 1 ->
                        # Stage 2 (`features_only -> full_video`) switch triggers exact 0 steady recompiles!
                        if (
                            (not warmup_done)
                            and (not prewarmed_full_video_teacher)
                            and use_3stage_mem_kd
                            and step_teacher_features_only
                        ):
                            _ = _call_teacher(
                                teacher=teacher,
                                frames=teacher_frames,
                                prompt_masks=teacher_prompt_masks,
                                has_prompt=has_prompt,
                                valid_objects=valid_objects,
                                features_only=False,
                            )
                            prewarmed_full_video_teacher = True
                        if n_chunks > 1 and not step_teacher_features_only:
                            teacher_full_out = _call_teacher(
                                teacher=teacher,
                                frames=teacher_frames,
                                prompt_masks=teacher_prompt_masks,
                                has_prompt=has_prompt,
                                valid_objects=valid_objects,
                                features_only=False,
                                return_mem_features=uses_mem_feat,
                            )
                    if n_chunks > 1 and not backbone_only_step:
                        if self_kd_teacher is not None and not skd1_uses_carry:
                            _skd1_raw = _call_self_kd_teacher(
                                self_kd_teacher=self_kd_teacher,
                                frames=teacher_frames,
                                prompt_masks=teacher_prompt_masks,
                                has_prompt=has_prompt,
                                valid_objects=valid_objects,
                            )
                            _skd1_key = "obj_logits" if "obj_logits" in _skd1_raw else "mask_logits"
                            skd1_full_out = (
                                {_skd1_key: _skd1_raw[_skd1_key]}
                                if _skd1_key in _skd1_raw
                                else _skd1_raw
                            )
                            del _skd1_raw
                            if self_kd_tta_hflip and _skd1_key in skd1_full_out:
                                _skd_flip = _call_teacher_hflip_unflipped(
                                    teacher_module=self_kd_teacher,
                                    frames=teacher_frames,
                                    prompt_masks=teacher_prompt_masks,
                                    has_prompt=has_prompt,
                                    valid_objects=valid_objects,
                                    logit_key=_skd1_key,
                                )
                                if _skd_flip is not None:
                                    skd2_full_out = {_skd1_key: _skd_flip}
                        if self_kd_teacher2 is not None and not skd2_uses_carry:
                            _skd2_raw = _call_self_kd_teacher(
                                self_kd_teacher=self_kd_teacher2,
                                frames=teacher_frames,
                                prompt_masks=teacher_prompt_masks,
                                has_prompt=has_prompt,
                                valid_objects=valid_objects,
                            )
                            _skd2_key = "obj_logits" if "obj_logits" in _skd2_raw else "mask_logits"
                            skd2_full_out = (
                                {_skd2_key: _skd2_raw[_skd2_key]}
                                if _skd2_key in _skd2_raw
                                else _skd2_raw
                            )
                            del _skd2_raw

            # Wave-22 consistency dataset filter evaluated once per micro-batch on CPU (0 GPU-CPU sync)
            cons_active_micro = False
            cons_sample_mask: Optional[torch.Tensor] = None
            if cons_mult > 0.0 and consistency_refresher is not None and not backbone_only_step:
                _batch_ds = batch.get("dataset")
                _cons_has_match = (
                    True
                    if not consistency_datasets_set
                    else (
                        _batch_ds is not None
                        and any(str(d) in consistency_datasets_set for d in _batch_ds)
                    )
                )
                if _cons_has_match:
                    cons_active_micro = True
                    cons_sample_mask = build_sample_mask(
                        _batch_ds, consistency_datasets, int(frames.shape[0]), device
                    )

            student_carry: Any = None
            skd1_carry: Any = None
            skd1_flip_carry: Any = None
            skd2_carry: Any = None
            cons_carry: Any = None
            cons_flip_carry: Any = None
            seen_before: Optional[torch.Tensor] = (
                torch.zeros((int(frames.shape[0]), int(has_prompt.shape[2])), dtype=torch.bool, device=device)
                if n_chunks > 1
                else None
            )
            inv_ga = 1.0 / float(active_grad_accum)
            all_frac = 1.0 / float(n_chunks)
            inv_all_ga = inv_ga * all_frac
            _sup_frames_full: Optional[torch.Tensor] = None
            _n_sup_clip_t: Optional[torch.Tensor] = None
            _gt_sup_frames_full: Optional[torch.Tensor] = None
            _n_gt_sup_clip_t: Optional[torch.Tensor] = None
            _sup_frames_cons: Optional[torch.Tensor] = None
            _n_sup_cons_t: Optional[torch.Tensor] = None
            if n_chunks > 1:
                _hp_v_full = has_prompt.to(dtype=torch.bool) & valid_objects[:, None, :].to(dtype=torch.bool)
                _sup_obj_full = (_hp_v_full.to(dtype=torch.int64).cumsum(dim=1) > 0) & (~_hp_v_full)
                _sup_frames_full = _sup_obj_full.any(dim=-1).float()  # [B, total_t]
                _n_sup_clip_t = _sup_frames_full.sum().clamp_min(1.0)
                if slot_mask_ignore is not None:
                    _gt_sup_frames_full = (
                        _sup_obj_full & (~slot_mask_ignore.to(dtype=torch.bool))
                    ).any(dim=-1).float()
                    _n_gt_sup_clip_t = _gt_sup_frames_full.sum().clamp_min(1.0)
                else:
                    _gt_sup_frames_full = _sup_frames_full
                    _n_gt_sup_clip_t = _n_sup_clip_t
                if cons_sample_mask is not None:
                    _sup_frames_cons = _sup_frames_full * cons_sample_mask.to(dtype=torch.float32)[:, None]
                    _n_sup_cons_t = _sup_frames_cons.sum().clamp_min(1.0)

            for chunk_idx in range(n_chunks):
                want_carry_next = (n_chunks > 1) and (chunk_idx < n_chunks - 1)
                if n_chunks > 1:
                    c0 = chunk_idx * tbptt_chunk_len
                    c1 = c0 + tbptt_chunk_len
                    frames_c = frames[:, c0:c1].contiguous()
                    frames_student_c = frames_student[:, c0:c1].contiguous()
                    teacher_frames_c = teacher_frames[:, c0:c1].contiguous()
                    masks_c = masks[:, c0:c1].contiguous()
                    prompt_masks_c = prompt_masks[:, c0:c1].contiguous()
                    teacher_prompt_masks_c = teacher_prompt_masks[:, c0:c1].contiguous()
                    has_prompt_c = has_prompt[:, c0:c1].contiguous()
                    occ_uncertain_c = (
                        occ_uncertain[:, c0:c1].contiguous() if occ_uncertain is not None else None
                    )
                    slot_mask_ignore_c = (
                        slot_mask_ignore[:, c0:c1].contiguous() if slot_mask_ignore is not None else None
                    )
                else:
                    c0, c1 = 0, total_t
                    frames_c = frames
                    frames_student_c = frames_student
                    teacher_frames_c = teacher_frames
                    masks_c = masks
                    prompt_masks_c = prompt_masks
                    teacher_prompt_masks_c = teacher_prompt_masks
                    has_prompt_c = has_prompt
                    occ_uncertain_c = occ_uncertain
                    slot_mask_ignore_c = slot_mask_ignore

                # Frozen video teacher(s) forward (strictly no_grad, bf16; skipped cleanly after teacher_stop_frac)
                teacher_out: Optional[Dict[str, torch.Tensor]] = None
                aux_teacher_out: Optional[Dict[str, torch.Tensor]] = None
                self_kd_out: Optional[Dict[str, torch.Tensor]] = None
                self_kd_out2: Optional[Dict[str, torch.Tensor]] = None
                if teacher_active:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if teacher is not None:
                            if teacher_full_out is not None:
                                teacher_out = _slice_time_dict(teacher_full_out, c0, c1, total_t)
                            else:
                                teacher_out = _call_teacher(
                                    teacher=teacher,
                                    frames=teacher_frames_c,
                                    prompt_masks=teacher_prompt_masks_c,
                                    has_prompt=has_prompt_c,
                                    valid_objects=valid_objects,
                                    features_only=step_teacher_features_only,
                                    return_mem_features=uses_mem_feat,
                                )
                        if aux_teacher is not None:
                            aux_teacher_out = _call_aux_teacher(aux_teacher, teacher_frames_c)
                        if self_kd_teacher is not None and not backbone_only_step:
                            if skd1_full_out is not None:
                                self_kd_out = _slice_time_dict(skd1_full_out, c0, c1, total_t)
                                if self_kd_tta_hflip and skd2_full_out is not None:
                                    self_kd_out2 = _slice_time_dict(skd2_full_out, c0, c1, total_t)
                            else:
                                _skd1_raw = _call_self_kd_teacher(
                                    self_kd_teacher=self_kd_teacher,
                                    frames=teacher_frames_c,
                                    prompt_masks=teacher_prompt_masks_c,
                                    has_prompt=has_prompt_c,
                                    valid_objects=valid_objects,
                                    carry_state=skd1_carry,
                                    return_carry=want_carry_next and skd1_uses_carry,
                                )
                                if want_carry_next and skd1_uses_carry:
                                    skd1_carry = _detach_carry_state(_skd1_raw.pop("carry_state", None))
                                _skd1_key = "obj_logits" if "obj_logits" in _skd1_raw else "mask_logits"
                                self_kd_out = (
                                    {_skd1_key: _skd1_raw[_skd1_key]}
                                    if _skd1_key in _skd1_raw
                                    else _skd1_raw
                                )
                                del _skd1_raw
                                if self_kd_tta_hflip and _skd1_key in self_kd_out:
                                    _skd_flip, _skd_flip_next = _call_teacher_hflip_unflipped_carry(
                                        teacher_module=self_kd_teacher,
                                        frames=teacher_frames_c,
                                        prompt_masks=teacher_prompt_masks_c,
                                        has_prompt=has_prompt_c,
                                        valid_objects=valid_objects,
                                        logit_key=_skd1_key,
                                        carry_state=skd1_flip_carry,
                                        return_carry=want_carry_next and skd1_uses_carry,
                                    )
                                    if want_carry_next and skd1_uses_carry:
                                        skd1_flip_carry = _skd_flip_next
                                    if _skd_flip is not None:
                                        self_kd_out2 = {_skd1_key: _skd_flip}
                        if self_kd_teacher2 is not None and not backbone_only_step:
                            if skd2_full_out is not None:
                                self_kd_out2 = _slice_time_dict(skd2_full_out, c0, c1, total_t)
                            else:
                                _skd2_raw = _call_self_kd_teacher(
                                    self_kd_teacher=self_kd_teacher2,
                                    frames=teacher_frames_c,
                                    prompt_masks=teacher_prompt_masks_c,
                                    has_prompt=has_prompt_c,
                                    valid_objects=valid_objects,
                                    carry_state=skd2_carry,
                                    return_carry=want_carry_next and skd2_uses_carry,
                                )
                                if want_carry_next and skd2_uses_carry:
                                    skd2_carry = _detach_carry_state(_skd2_raw.pop("carry_state", None))
                                _skd2_key = "obj_logits" if "obj_logits" in _skd2_raw else "mask_logits"
                                self_kd_out2 = (
                                    {_skd2_key: _skd2_raw[_skd2_key]}
                                    if _skd2_key in _skd2_raw
                                    else _skd2_raw
                                )
                                del _skd2_raw

                # Wave-22 persistent EMA-teacher consistency targets (clean frames & clean prompts, eager, no_grad; all stages)
                cons_t1: Optional[torch.Tensor] = None
                cons_t2: Optional[torch.Tensor] = None
                if cons_active_micro and consistency_refresher is not None:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        _c_out = _call_self_kd_teacher(
                            self_kd_teacher=consistency_refresher.teacher,
                            frames=frames_c,
                            prompt_masks=teacher_prompt_masks_c,
                            has_prompt=has_prompt_c,
                            valid_objects=valid_objects,
                            carry_state=cons_carry,
                            return_carry=want_carry_next,
                        )
                        if want_carry_next:
                            cons_carry = _detach_carry_state(_c_out.pop("carry_state", None))
                        _c_key, cons_t1 = _extract_teacher_logits(_c_out)
                        del _c_out
                        if consistency_hflip and _c_key is not None:
                            cons_t2, _cons_flip_next = _call_teacher_hflip_unflipped_carry(
                                teacher_module=consistency_refresher.teacher,
                                frames=frames_c,
                                prompt_masks=teacher_prompt_masks_c,
                                has_prompt=has_prompt_c,
                                valid_objects=valid_objects,
                                logit_key=_c_key,
                                carry_state=cons_flip_carry,
                                return_carry=want_carry_next,
                            )
                            if want_carry_next:
                                cons_flip_carry = _cons_flip_next

                is_last_bwd = (micro == active_grad_accum - 1) and (chunk_idx == n_chunks - 1)
                sync_ctx = (
                    train_model.no_sync()
                    if (distributed and use_no_sync and not is_last_bwd)
                    else torch.enable_grad()
                )
                with sync_ctx:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        student_out, projected_feats = train_model(
                            frames=frames_student_c,
                            prompt_masks=prompt_masks_c,
                            has_prompt=has_prompt_c,
                            valid_objects=valid_objects,
                            return_aux=not backbone_only_step,
                            return_features=teacher_active or (distractor_margin_weight > 0.0),
                            backbone_only=backbone_only_step,
                            run_projectors=teacher_active,
                            carry_state=student_carry,
                            return_carry=want_carry_next,
                        )
                    next_student_carry = (
                        _detach_carry_state(student_out.pop("carry_state", None))
                        if want_carry_next
                        else None
                    )
                    sup_frac_t: Optional[torch.Tensor] = None
                    gt_sup_frac_t: Optional[torch.Tensor] = None
                    cons_sup_frac_t: Optional[torch.Tensor] = None
                    if n_chunks > 1:
                        assert _sup_frames_full is not None and _n_sup_clip_t is not None
                        sup_frac_t = _sup_frames_full[:, c0:c1].sum() / _n_sup_clip_t
                        if _gt_sup_frames_full is not None and _n_gt_sup_clip_t is not None:
                            gt_sup_frac_t = _gt_sup_frames_full[:, c0:c1].sum() / _n_gt_sup_clip_t
                        else:
                            gt_sup_frac_t = sup_frac_t
                        if _sup_frames_cons is not None and _n_sup_cons_t is not None:
                            cons_sup_frac_t = _sup_frames_cons[:, c0:c1].sum() / _n_sup_cons_t
                        else:
                            cons_sup_frac_t = sup_frac_t
                    loss_dict = criterion(
                        student_outputs=student_out,
                        target_masks=masks_c,
                        has_prompt=has_prompt_c,
                        valid_objects=valid_objects,
                        teacher_outputs=teacher_out,
                        projected_student_feats=(projected_feats if teacher_active else None),
                        aux_teacher_outputs=aux_teacher_out,
                        self_kd_teacher_outputs=self_kd_out,
                        self_kd_teacher2_outputs=self_kd_out2,
                        step=global_step,
                        progress=progress,
                        backbone_only_mode=backbone_only_step,
                        seen_before=seen_before,
                        sup_loss_scale=sup_frac_t,
                        gt_sup_loss_scale=gt_sup_frac_t,
                        all_frame_loss_scale=(all_frac if n_chunks > 1 else None),
                        occ_uncertain=occ_uncertain_c,
                        slot_mask_ignore=slot_mask_ignore_c,
                    )
                    loss = loss_dict["loss"] * inv_ga
                    if cons_t1 is not None and consistency_loss_fn is not None and "obj_logits" in student_out:
                        c_res = consistency_loss_fn(
                            student_obj_logits=student_out["obj_logits"],
                            teacher_obj_logits=cons_t1,
                            has_prompt=has_prompt_c,
                            valid_objects=valid_objects,
                            target_masks=masks_c,
                            teacher_flip_unflipped_logits=cons_t2,
                            sample_mask=cons_sample_mask,
                            seen_before=seen_before,
                        )
                        c_term = (consistency_weight * cons_mult) * c_res["loss_consistency"]
                        if cons_sup_frac_t is not None:
                            c_term = c_term * cons_sup_frac_t
                        loss = loss + c_term * inv_ga
                        if cons_sup_frac_t is not None:
                            step_cons_t.add_(
                                c_res["loss_consistency"].detach().double() * cons_sup_frac_t.detach().double(),
                                alpha=inv_ga,
                            )
                        else:
                            step_cons_t.add_(c_res["loss_consistency"].detach().double(), alpha=inv_ga)
                        step_loss_t.add_(c_term.detach().double(), alpha=inv_ga)
                    if projected_feats is not None and "_ddp_zero" in projected_feats:
                        loss = loss + projected_feats["_ddp_zero"]
                    loss.backward()

                step_loss_t.add_(loss_dict["loss"].detach().double(), alpha=inv_ga)
                if sup_frac_t is not None:
                    sup_w_d = sup_frac_t.detach().double() * inv_ga
                    gt_sup_w_d = (
                        gt_sup_frac_t.detach().double() * inv_ga
                        if gt_sup_frac_t is not None
                        else sup_w_d
                    )
                    step_gt_t.add_(loss_dict["loss_gt"].detach().double() * gt_sup_w_d)
                    step_ce_t.add_(loss_dict["loss_ce"].detach().double() * gt_sup_w_d)
                    step_dice_t.add_(loss_dict["loss_dice"].detach().double() * gt_sup_w_d)
                    step_bce_t.add_(loss_dict["loss_bce"].detach().double() * gt_sup_w_d)
                    step_empty_t.add_(loss_dict["loss_empty"].detach().double() * gt_sup_w_d)
                    step_boundary_t.add_(loss_dict["loss_boundary"].detach().double() * gt_sup_w_d)
                    step_aux_pass1_t.add_(loss_dict["loss_aux_pass1"].detach().double() * gt_sup_w_d)
                    step_iou_t.add_(loss_dict["loss_iou"].detach().double() * gt_sup_w_d)
                    step_occ_t.add_(loss_dict["loss_occ"].detach().double() * gt_sup_w_d)
                    step_dist_t.add_(loss_dict["loss_dist"].detach().double() * gt_sup_w_d)
                    step_mm_t.add_(loss_dict["loss_multimask"].detach().double() * gt_sup_w_d)
                    step_self_kd_t.add_(loss_dict["loss_self_kd"].detach().double() * sup_w_d)
                    step_logit_t.add_(loss_dict["loss_logit_kd"].detach().double() * sup_w_d)
                else:
                    step_gt_t.add_(loss_dict["loss_gt"].detach().double(), alpha=inv_ga)
                    step_ce_t.add_(loss_dict["loss_ce"].detach().double(), alpha=inv_ga)
                    step_dice_t.add_(loss_dict["loss_dice"].detach().double(), alpha=inv_ga)
                    step_bce_t.add_(loss_dict["loss_bce"].detach().double(), alpha=inv_ga)
                    step_empty_t.add_(loss_dict["loss_empty"].detach().double(), alpha=inv_ga)
                    step_boundary_t.add_(loss_dict["loss_boundary"].detach().double(), alpha=inv_ga)
                    step_aux_pass1_t.add_(loss_dict["loss_aux_pass1"].detach().double(), alpha=inv_ga)
                    step_iou_t.add_(loss_dict["loss_iou"].detach().double(), alpha=inv_ga)
                    step_occ_t.add_(loss_dict["loss_occ"].detach().double(), alpha=inv_ga)
                    step_dist_t.add_(loss_dict["loss_dist"].detach().double(), alpha=inv_ga)
                    step_mm_t.add_(loss_dict["loss_multimask"].detach().double(), alpha=inv_ga)
                    step_self_kd_t.add_(loss_dict["loss_self_kd"].detach().double(), alpha=inv_ga)
                    step_logit_t.add_(loss_dict["loss_logit_kd"].detach().double(), alpha=inv_ga)
                step_feat_t.add_(loss_dict["loss_feat"].detach().double(), alpha=inv_all_ga)
                step_aux_feat_t.add_(loss_dict["loss_aux_feat"].detach().double(), alpha=inv_all_ga)
                step_s8_feat_t.add_(loss_dict["loss_s8_feat"].detach().double(), alpha=inv_all_ga)
                step_aff_t.add_(loss_dict["loss_affinity"].detach().double(), alpha=inv_all_ga)

                student_carry = next_student_carry
                if seen_before is not None:
                    seen_before = seen_before | (
                        has_prompt_c.to(dtype=torch.bool) & valid_objects[:, None, :].to(dtype=torch.bool)
                    ).any(dim=1)
                del student_out, projected_feats, loss_dict, loss

        # When `--freeze-backbone-frac` is active, clear backbone grads after DDP backward so
        # `DDP(static_graph=True)` & `torch.compile` stay 100% intact with exact 0.0 backbone updates.
        if freeze_backbone_active:
            for pg in optimizer.param_groups:
                if pg.get("is_backbone", False):
                    for p in pg["params"]:
                        p.grad = None

        # Single symmetric DDP finite guard per optimizer step (catches non-finite loss AND grads!)
        grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=clip_grad)
        local_ok_t = torch.isfinite(step_loss_t) & torch.isfinite(grad_norm_t)
        if not _all_ranks_finite_tensor(local_ok_t):
            nan_skips += 1
            optimizer.zero_grad(set_to_none=True)
            if is_main:
                print(
                    f"[distill] WARNING step={global_step + 1}: non-finite loss/grad across rank(s) "
                    f"(skip #{nan_skips})"
                )
        else:
            optimizer.step()
            if ema_tracker is not None:
                ema_tracker.update(raw_model, progress=progress)
            running_loss_t.add_(step_loss_t)
            running_gt_t.add_(step_gt_t)
            running_ce_t.add_(step_ce_t)
            running_dice_t.add_(step_dice_t)
            running_bce_t.add_(step_bce_t)
            running_empty_t.add_(step_empty_t)
            running_boundary_t.add_(step_boundary_t)
            running_aux_pass1_t.add_(step_aux_pass1_t)
            running_iou_t.add_(step_iou_t)
            running_occ_t.add_(step_occ_t)
            running_dist_t.add_(step_dist_t)
            running_mm_t.add_(step_mm_t)
            running_self_kd_t.add_(step_self_kd_t)
            running_cons_t.add_(step_cons_t)
            running_feat_t.add_(step_feat_t)
            running_aux_feat_t.add_(step_aux_feat_t)
            running_s8_feat_t.add_(step_s8_feat_t)
            running_logit_t.add_(step_logit_t)
            running_aff_t.add_(step_aff_t)
            running_steps += 1
            last_grad_norm_t.copy_(grad_norm_t.detach().float())

        global_step += 1
        local_steps_run += 1
        step_clips = active_bs * active_grad_accum * world_size
        total_clips_seen += step_clips
        last_stage_logged = cur_stage

        # Separate compile/warmup timing cleanly from pure steady-state budget clock
        just_finished_warmup = False
        just_settled_stage2 = False
        is_stage2_compile_step = (
            transitioned_to_post_drop
            and (stage2_steps_since_transition == 0)
            and bool(s2_stepup["shape_changed"])
            and (compile_mode.lower() not in _EAGER_MODES)
        )
        if not warmup_done:
            if local_steps_run >= compile_warmup_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if distributed:
                    dist.barrier()
                compile_sec_local = time.perf_counter() - t_loop_enter
                c_buf = torch.tensor([compile_sec_local], device=device, dtype=torch.float64)
                if distributed:
                    dist.broadcast(c_buf, src=0)
                compile_sec = float(c_buf.item())
                warmup_done = True
                just_finished_warmup = True
                dynamo_compiles_after_warmup = _get_dynamo_frame_count()
                t_seg_start = time.perf_counter()
                if is_main:
                    print(
                        f"[distill] Compile/warmup finished ({compile_warmup_steps} steps) in "
                        f"{compile_sec:.2f}s (dynamo_frames={dynamo_compiles_after_warmup}); "
                        f"starting pure training budget timer ({time_budget_sec:.0f}s)."
                    )
            elapsed_candidate = train_elapsed_sec
        elif is_stage2_compile_step:
            # Pause pure training-budget clock across the single Stage-2 shape compile step so
            # WSD LR decay stays smooth (no progress jump at stop_frac) & pure_train_sec stays fair.
            elapsed_candidate = train_elapsed_sec
        else:
            steady_steps_run += 1
            steady_clips_seen += step_clips
            elapsed_candidate = train_elapsed_sec + (time.perf_counter() - t_seg_start)

        # Record single clean Stage-2 compile transition settle point after the first Stage-2 step
        if transitioned_to_post_drop:
            stage2_steps_since_transition += 1
            if stage2_steps_since_transition == 1:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if distributed:
                    dist.barrier()
                stage2_dynamo_frames_after_settle = _get_dynamo_frame_count()
                s2_c_local = (
                    max(time.perf_counter() - stage2_first_step_t0, 0.0)
                    if stage2_first_step_t0 is not None
                    else 0.0
                )
                s2_c_buf = torch.tensor([s2_c_local], device=device, dtype=torch.float64)
                if distributed:
                    dist.broadcast(s2_c_buf, src=0)
                stage2_compile_sec = float(s2_c_buf.item())
                if is_stage2_compile_step:
                    compile_sec += stage2_compile_sec
                    t_seg_start = time.perf_counter()
                just_settled_stage2 = True
                if is_main:
                    s2_trans_frames = max(
                        0,
                        stage2_dynamo_frames_after_settle - (stage2_dynamo_frames_before or 0),
                    )
                    print(
                        f"[distill] Stage-2 transition settled after 1st step in {stage2_compile_sec:.2f}s "
                        f"(transition_dynamo_frames=+{s2_trans_frames}, total={stage2_dynamo_frames_after_settle})."
                    )
            else:
                stage2_steady_steps_run += 1
                stage2_steady_clips_seen += step_clips

        # Rank 0 computes synchronized stop/val/save decisions and broadcasts to ALL ranks
        stop_cand = False
        if warmup_done and time_budget_sec > 0.0 and elapsed_candidate >= time_budget_sec:
            stop_cand = True
        if total_steps_cap > 0 and global_step >= total_steps_cap:
            stop_cand = True

        val_cand = False
        if not stop_cand:
            if val_every_sec > 0.0 and warmup_done and (elapsed_candidate - last_val_elapsed_sec >= val_every_sec):
                val_cand = True
            elif val_every_steps > 0 and (global_step % val_every_steps == 0):
                val_cand = True

        save_cand = False
        if not stop_cand:
            if save_every_sec > 0.0 and warmup_done and (elapsed_candidate - last_save_elapsed_sec >= save_every_sec):
                save_cand = True
            elif save_every_steps > 0 and (global_step % save_every_steps == 0):
                save_cand = True

        cur_elapsed, stop_now, need_val, need_save = _broadcast_sync_state(
            elapsed_candidate, stop_cand, val_cand, save_cand
        )
        progress_after_step = _compute_progress(cur_elapsed, global_step)
        need_fork = (
            save_fork_frac > 0.0
            and (not fork_saved)
            and progress_after_step >= save_fork_frac
        )
        if just_settled_stage2:
            stage2_steady_elapsed_start = cur_elapsed

        if global_step % log_every == 0 or stop_now:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = max(time.perf_counter() - t_log, 1e-6)
            denom = max(running_steps, 1)
            it_s = running_steps / dt
            clips_s = it_s * step_clips
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            total_wall_now = prior_total_wall_sec + (time.perf_counter() - t_wall_script_start)
            last_grad_norm = float(last_grad_norm_t.item())
            rec = {
                "type": "train",
                "step": global_step,
                "total_steps": total_steps_cap,
                "time_budget_sec": time_budget_sec,
                "elapsed_train_sec": round(cur_elapsed, 2),
                "elapsed_sec": round(cur_elapsed, 2),
                "total_wall_sec": round(total_wall_now, 2),
                "compile_sec": round(compile_sec, 2),
                "stage": cur_stage,
                "epoch": epoch_s2,
                "lr": cur_lr,
                "loss": round(float(running_loss_t.item()) / denom, 5),
                "loss_gt": round(float(running_gt_t.item()) / denom, 5),
                "loss_ce": round(float(running_ce_t.item()) / denom, 5),
                "loss_dice": round(float(running_dice_t.item()) / denom, 5),
                "loss_bce": round(float(running_bce_t.item()) / denom, 5),
                "loss_empty": round(float(running_empty_t.item()) / denom, 5),
                "loss_boundary": round(float(running_boundary_t.item()) / denom, 5),
                "loss_aux_pass1": round(float(running_aux_pass1_t.item()) / denom, 5),
                "loss_iou": round(float(running_iou_t.item()) / denom, 5),
                "loss_occ": round(float(running_occ_t.item()) / denom, 5),
                "loss_dist": round(float(running_dist_t.item()) / denom, 5),
                "loss_multimask": round(float(running_mm_t.item()) / denom, 5),
                "loss_self_kd": round(float(running_self_kd_t.item()) / denom, 5),
                "loss_consistency": round(float(running_cons_t.item()) / denom, 5),
                "loss_feat": round(float(running_feat_t.item()) / denom, 5),
                "loss_aux_feat": round(float(running_aux_feat_t.item()) / denom, 5),
                "loss_s8_feat": round(float(running_s8_feat_t.item()) / denom, 5),
                "loss_logit_kd": round(float(running_logit_t.item()) / denom, 5),
                "loss_affinity": round(float(running_aff_t.item()) / denom, 5),
                "grad_norm": round(last_grad_norm, 4),
                "it_s": round(it_s, 3),
                "clips_s": round(clips_s, 2),
                "peak_vram_gb": round(peak_gb, 2),
                "nan_skips": nan_skips,
            }
            if is_main:
                _append_jsonl(metrics_jsonl, rec)
                budget_str = (
                    f"{cur_elapsed:6.1f}/{time_budget_sec:.0f}s"
                    if time_budget_sec > 0
                    else f"step {global_step}/{total_steps_cap}"
                )
                aux_log = f" auxf={rec['loss_aux_feat']:.4f}" if had_aux_teacher else ""
                s8_log = f" s8f={rec['loss_s8_feat']:.4f}" if s8_projector is not None else ""
                emp_log = f" emp={rec['loss_empty']:.4f}" if empty_max_logit_weight > 0.0 else ""
                bnd_log = f" bnd={rec['loss_boundary']:.4f}" if boundary_loss_weight > 0.0 else ""
                p1_log = f" p1={rec['loss_aux_pass1']:.4f}" if aux_pass1_weight > 0.0 else ""
                iou_log = f" iou={rec['loss_iou']:.4f}" if iou_head_weight > 0.0 else ""
                occ_log = f" occ={rec['loss_occ']:.4f}" if occ_head_weight > 0.0 else ""
                dist_log = f" dist={rec['loss_dist']:.4f}" if distractor_margin_weight > 0.0 else ""
                mm_log = f" mm={rec['loss_multimask']:.4f}" if multimask_oracle_weight > 0.0 else ""
                skd_log = f" skd={rec['loss_self_kd']:.4f}" if had_self_kd_teacher else ""
                if consistency_enabled:
                    skd_log += f" cons={rec['loss_consistency']:.4f}"
                print(
                    f"[step {global_step:6d} | {budget_str} | S{cur_stage}] "
                    f"loss={rec['loss']:.4f} (gt={rec['loss_gt']:.4f}{emp_log}{bnd_log}{p1_log}{iou_log}{occ_log}{dist_log}{mm_log} feat={rec['loss_feat']:.4f}{aux_log}{s8_log} "
                    f"lkd={rec['loss_logit_kd']:.4f}{skd_log} aff={rec['loss_affinity']:.4f}) "
                    f"lr={cur_lr:.2e} gn={last_grad_norm:.2f} {it_s:.2f} it/s ({clips_s:.1f} clips/s) "
                    f"vram={peak_gb:.1f}G"
                )
            running_loss_t.zero_()
            running_gt_t.zero_()
            running_ce_t.zero_()
            running_dice_t.zero_()
            running_bce_t.zero_()
            running_empty_t.zero_()
            running_boundary_t.zero_()
            running_aux_pass1_t.zero_()
            running_iou_t.zero_()
            running_occ_t.zero_()
            running_dist_t.zero_()
            running_mm_t.zero_()
            running_self_kd_t.zero_()
            running_cons_t.zero_()
            running_feat_t.zero_()
            running_aux_feat_t.zero_()
            running_s8_feat_t.zero_()
            running_logit_t.zero_()
            running_aff_t.zero_()
            running_steps = 0
            t_log = time.perf_counter()
        elif just_finished_warmup or just_settled_stage2:
            # Start steady-state throughput window cleanly at warmup / Stage-2 compile exit so the
            # first steady-state log interval is neither diluted by compile time nor spiked by an empty dt.
            running_loss_t.zero_()
            running_gt_t.zero_()
            running_ce_t.zero_()
            running_dice_t.zero_()
            running_bce_t.zero_()
            running_empty_t.zero_()
            running_boundary_t.zero_()
            running_aux_pass1_t.zero_()
            running_iou_t.zero_()
            running_occ_t.zero_()
            running_dist_t.zero_()
            running_mm_t.zero_()
            running_self_kd_t.zero_()
            running_cons_t.zero_()
            running_feat_t.zero_()
            running_aux_feat_t.zero_()
            running_s8_feat_t.zero_()
            running_logit_t.zero_()
            running_aff_t.zero_()
            running_steps = 0
            t_log = time.perf_counter() if just_settled_stage2 else t_seg_start

        # Pause pure training-budget timer during periodic validation & checkpointing
        if need_val or need_save or need_fork:
            t_pause = time.perf_counter()
            if warmup_done:
                train_elapsed_sec = cur_elapsed
            if need_fork:
                _fork_out = _save_fork_checkpoint(global_step, cur_elapsed, total_clips_seen, progress_after_step)
                fork_saved = True
                fork_ckpt_path = str(_fork_out)
            has_val_davis = bool(
                e_cfg.get("val_davis_manifest") and Path(str(e_cfg["val_davis_manifest"])).is_file()
            )
            if need_val and (has_val_davis or (use_select_proxy and "davis17" not in select_weights)):
                val_multi: Optional[Dict[str, Any]] = None
                if has_val_davis:
                    val_multi = evaluate_multi_ema_manifest(
                        raw_model=raw_model,
                        ema_tracker=ema_tracker,
                        manifest_path=e_cfg["val_davis_manifest"],
                        data_root=str(e_cfg.get("val_davis_data_root") or d_cfg["data_root"]),
                        device=device,
                        amp_dtype=amp_dtype,
                        max_short_side=int(e_cfg.get("max_short_side", 480)),
                        max_long_side=int(e_cfg.get("max_long_side", 960)),
                        window_size=int(e_cfg.get("window_size", 8)),
                        max_videos=e_cfg.get("max_videos"),
                        distributed=distributed,
                        include_raw=include_raw_in_val,
                        **eval_hmm_kwargs,
                    )
                proxy_multi: Optional[Dict[str, Any]] = None
                v_select: Optional[Dict[str, Any]] = None
                if use_select_proxy:
                    # Wave-22: score every variant on the leak-free proxy, then pick on the weighted score
                    proxy_multi = evaluate_multi_ema_manifest(
                        raw_model=raw_model,
                        ema_tracker=ema_tracker,
                        manifest_path=select_proxy_manifest,
                        data_root=select_proxy_data_root,
                        device=device,
                        amp_dtype=amp_dtype,
                        max_short_side=int(e_cfg.get("max_short_side", 480)),
                        max_long_side=int(e_cfg.get("max_long_side", 960)),
                        window_size=int(e_cfg.get("window_size", 8)),
                        max_videos=None,
                        distributed=distributed,
                        include_raw=include_raw_in_val,
                        **eval_hmm_kwargs,
                    )
                    sel_inputs: Dict[str, Any] = {"proxy": proxy_multi["variants"]}
                    if val_multi is not None:
                        sel_inputs["davis17"] = val_multi["variants"]
                    v_order = (
                        list(val_multi["variants"].keys())
                        if val_multi is not None
                        else list(proxy_multi["variants"].keys())
                    )
                    v_select = combine_selection_scores(
                        sel_inputs,
                        select_weights,
                        variant_order=v_order,
                    )
                    v_best_name = str(v_select["best_variant"])
                    v_best_score = float(v_select["best_score"])
                    if val_multi is not None:
                        v_best_sum = val_multi["variants"][v_best_name]
                        v_best_jf = float(v_best_sum["JF_mean"])
                    else:
                        v_best_sum = proxy_multi["variants"][v_best_name]
                        v_best_jf = float(v_best_sum["JF_mean"])
                else:
                    assert val_multi is not None
                    v_best_name = str(val_multi["best_variant"])
                    v_best_jf = float(val_multi["best_jf"])
                    v_best_sum = val_multi["best_summary"]
                    v_best_score = v_best_jf
                latest_val_variant = v_best_name
                latest_val_davis_variants = (val_multi["variants"] if val_multi is not None else None)
                is_best = v_best_score > best_select_score
                if is_best:
                    best_select_score = v_best_score
                    best_jf = v_best_jf
                    best_ema_name = v_best_name

                if is_main:
                    val_rec = {
                        "type": "val_davis17" if val_multi is not None else "val_select_proxy",
                        "step": global_step,
                        "elapsed_train_sec": round(cur_elapsed, 2),
                        "best_jf": round(best_jf, 5),
                        "best_ema": best_ema_name,
                        "step_best_ema": v_best_name,
                        "ema_results": (val_multi["variants"] if val_multi is not None else proxy_multi["variants"]),
                        **v_best_sum,
                    }
                    if v_select is not None and proxy_multi is not None:
                        val_rec["select_metric"] = select_metric
                        val_rec["select_score"] = round(v_best_score, 5)
                        val_rec["best_select_score"] = round(best_select_score, 5)
                        val_rec["select_scores"] = {k: round(v, 5) for k, v in v_select["scores"].items()}
                        val_rec["select_proxy_results"] = proxy_multi["variants"]
                    _append_jsonl(metrics_jsonl, val_rec)
                    if val_multi is not None:
                        ema_str = ", ".join(
                            f"{k}:{v['JF_mean']*100:.2f}%" for k, v in val_multi["variants"].items()
                        )
                        print(
                            f"[VAL DAVIS-17 @ step {global_step} ({cur_elapsed:.0f}s)] "
                            f"best={v_best_name} J&F={v_best_jf*100:.2f}% "
                            f"(J={v_best_sum['J_mean']*100:.2f}%, F={v_best_sum['F_mean']*100:.2f}%, "
                            f"flk={v_best_sum['flicker_abs_err']:.4f}) [{ema_str}] "
                            f"{'*BEST*' if is_best else ''}"
                        )
                    if v_select is not None and proxy_multi is not None:
                        px_str = ", ".join(
                            f"{k}:{v['JF_mean']*100:.2f}%" for k, v in proxy_multi["variants"].items()
                        )
                        davis_part = (
                            f", davis={v_best_jf*100:.2f}%" if val_multi is not None else ""
                        )
                        print(
                            f"[VAL SELECT-{select_metric.upper()} @ step {global_step}] best={v_best_name} "
                            f"score={v_best_score*100:.2f}% (proxy={v_select['per_manifest_best'].get('proxy', float('nan'))*100:.2f}%"
                            f"{davis_part}) [proxy: {px_str}] {'*BEST*' if (is_best and val_multi is None) else ''}"
                        )
                    if is_best:
                        best_sd = (
                            ema_tracker.export_state_dict(v_best_name, raw_model, cpu=True)
                            if (ema_tracker is not None and v_best_name != "raw")
                            else _clean_state_dict(raw_model.state_dict())
                        )
                        from src.optim.model_soup import model_w28_retention_metadata

                        _atomic_torch_save(
                            run_dir / "best.ckpt",
                            {
                                "step": global_step,
                                "elapsed_train_sec": cur_elapsed,
                                "arch": m_cfg["arch"],
                                "ref_hw": list(resolved_ref_hw),
                                "window_t": resolved_window_t,
                                **model_w28_retention_metadata(raw_model, m_cfg),
                                "best_jf": best_jf,
                                "best_ema": best_ema_name,
                                "select_metric": select_metric,
                                "best_select_score": best_select_score,
                                "model": _clean_state_dict(raw_model.state_dict()),
                                "ema_model": best_sd,
                                "ema_results": (val_multi["variants"] if val_multi is not None else {}),
                                "val_davis17": (v_best_sum if val_multi is not None else None),
                                "val_select_proxy": (
                                    proxy_multi["variants"].get(v_best_name)
                                    if proxy_multi is not None
                                    else None
                                ),
                            },
                        )

                # Optional periodic AutoLabel validation on current best variant
                auto_m = e_cfg.get("val_autolabel_manifest")
                if val_autolabel_periodic and auto_m and Path(str(auto_m)).is_file():
                    auto_root = str(e_cfg.get("val_autolabel_data_root") or d_cfg["data_root"])
                    if ema_tracker is not None and v_best_name != "raw":
                        with ema_tracker.apply_shadow(v_best_name, raw_model):
                            auto_res = evaluate_manifest_distill(
                                model=raw_model,
                                manifest_path=auto_m,
                                data_root=auto_root,
                                device=device,
                                amp_dtype=amp_dtype,
                                max_short_side=int(e_cfg.get("max_short_side", 480)),
                                max_long_side=int(e_cfg.get("max_long_side", 960)),
                                window_size=int(e_cfg.get("window_size", 8)),
                                max_videos=e_cfg.get("max_videos"),
                                distributed=distributed,
                                **eval_hmm_kwargs,
                            )
                    else:
                        auto_res = evaluate_manifest_distill(
                            model=raw_model,
                            manifest_path=auto_m,
                            data_root=auto_root,
                            device=device,
                            amp_dtype=amp_dtype,
                            max_short_side=int(e_cfg.get("max_short_side", 480)),
                            max_long_side=int(e_cfg.get("max_long_side", 960)),
                            window_size=int(e_cfg.get("window_size", 8)),
                            max_videos=e_cfg.get("max_videos"),
                            distributed=distributed,
                            **eval_hmm_kwargs,
                        )
                    if is_main:
                        _append_jsonl(
                            metrics_jsonl,
                            {
                                "type": "val_autolabel",
                                "step": global_step,
                                "elapsed_train_sec": round(cur_elapsed, 2),
                                "ema_name": v_best_name,
                                **auto_res["summary"],
                            },
                        )
                        print(
                            f"[VAL AUTOLABEL @ step {global_step}] ({v_best_name}) "
                            f"J&F={auto_res['summary']['JF_mean']*100:.2f}%"
                        )

                last_val_elapsed_sec = cur_elapsed
                train_model.train()

            # Wave-23: periodic full multi-dataset eval (cur_elapsed is rank-0 broadcast -> identical on all ranks)
            if (
                need_val
                and periodic_full_eval_every_sec > 0.0
                and (cur_elapsed - last_full_eval_elapsed_sec) >= periodic_full_eval_every_sec
            ):
                pfe_variant = latest_val_variant or best_ema_name
                pfe_results: Dict[str, Any] = {}
                for key, mpath, droot in _resolve_eval_manifests(e_cfg, default_data_root=str(d_cfg["data_root"])):
                    if key == "davis17" and latest_val_davis_variants is not None and pfe_variant in latest_val_davis_variants:
                        pfe_results[key] = latest_val_davis_variants[pfe_variant]
                        continue
                    pfe_ctx = (
                        ema_tracker.apply_shadow(pfe_variant, raw_model)
                        if (ema_tracker is not None and pfe_variant != "raw")
                        else nullcontext()
                    )
                    with pfe_ctx:
                        pfe_res = evaluate_manifest_distill(
                            model=raw_model,
                            manifest_path=mpath,
                            data_root=droot,
                            device=device,
                            amp_dtype=amp_dtype,
                            max_short_side=int(e_cfg.get("max_short_side", 480)),
                            max_long_side=int(e_cfg.get("max_long_side", 960)),
                            window_size=int(e_cfg.get("window_size", 8)),
                            max_videos=e_cfg.get("max_videos"),
                            distributed=distributed,
                            **eval_hmm_kwargs,
                        )
                    pfe_results[key] = pfe_res["summary"]
                jf_by_key = {k: float(v["JF_mean"]) for k, v in pfe_results.items()}
                std3 = [jf_by_key[k] for k in ("davis17", "mose_dev", "ytvos19_dev") if k in jf_by_key]
                pfe_rec = {
                    "type": "val_full",
                    "step": global_step,
                    "elapsed_train_sec": round(cur_elapsed, 2),
                    "ema_name": pfe_variant,
                    "jf": {k: round(v, 5) for k, v in jf_by_key.items()},
                    "mean_all": round(float(np.mean(list(jf_by_key.values()))), 5) if jf_by_key else None,
                    "mean_3std": round(float(np.mean(std3)), 5) if len(std3) == 3 else None,
                    "num_datasets": len(jf_by_key),
                }
                periodic_full_eval_records = [
                    r for r in periodic_full_eval_records if r.get("step") != pfe_rec["step"]
                ] + [pfe_rec]
                if is_main:
                    _append_jsonl(metrics_jsonl, pfe_rec)
                    _atomic_write_json(
                        run_dir / "periodic_full_eval" / f"step{global_step:07d}.json",
                        {**pfe_rec, "results": pfe_results},
                    )
                    print(
                        f"[VAL FULL @ step {global_step} ({cur_elapsed:.0f}s)] ({pfe_variant}) mean={pfe_rec['mean_all']} "
                        + " ".join(f"{k}={v*100:.2f}%" for k, v in jf_by_key.items())
                    )
                last_full_eval_elapsed_sec = cur_elapsed
                train_model.train()

            if need_save:
                _save_last_checkpoint(global_step, cur_elapsed, total_clips_seen)
                last_save_elapsed_sec = cur_elapsed

            if distributed:
                dist.barrier()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_seg_start = time.perf_counter()
            t_log += t_seg_start - t_pause

        if stop_now:
            if warmup_done:
                train_elapsed_sec = cur_elapsed
            break

    # Finalize training-loop timing & dynamo recompile audit
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if distributed:
        dist.barrier()

    total_wall_excl_final_eval_sec = prior_total_wall_sec + (time.perf_counter() - t_wall_script_start)
    dynamo_compiles_end = _get_dynamo_frame_count()
    if transitioned_to_post_drop and stage2_dynamo_frames_before is not None:
        stage1_steady_recompiles = max(0, stage2_dynamo_frames_before - dynamo_compiles_after_warmup)
        if stage2_dynamo_frames_after_settle is not None:
            stage2_transition_compiles = max(0, stage2_dynamo_frames_after_settle - stage2_dynamo_frames_before)
            stage2_ongoing_recompiles = max(0, dynamo_compiles_end - stage2_dynamo_frames_after_settle)
        else:
            stage2_transition_compiles = max(0, dynamo_compiles_end - stage2_dynamo_frames_before)
            stage2_ongoing_recompiles = 0
        steady_recompiles = stage1_steady_recompiles + stage2_ongoing_recompiles
    else:
        stage2_transition_compiles = 0
        stage2_ongoing_recompiles = 0
        steady_recompiles = max(0, dynamo_compiles_end - dynamo_compiles_after_warmup)
    if is_main and compile_mode.lower() not in _EAGER_MODES and steady_recompiles > 0:
        print(
            f"[distill] WARNING: detected {steady_recompiles} ongoing steady-state torch.compile recompiles "
            f"(after_warmup={dynamo_compiles_after_warmup}, s2_trans=+{stage2_transition_compiles}, "
            f"s2_ongoing={stage2_ongoing_recompiles}, end={dynamo_compiles_end})"
        )

    _save_last_checkpoint(global_step, train_elapsed_sec, total_clips_seen)

    # 11. Final Multi-EMA DAVIS-17 Selection + Full 4-Dataset Evaluation (Best EMA + Raw)
    final_ema_evals: Dict[str, Any] = {}
    final_evals: Dict[str, Any] = {}
    raw_final_evals: Dict[str, Any] = {}
    final_best_ema = best_ema_name
    final_select_proxy_evals: Dict[str, Any] = {}
    final_select_scores: Dict[str, float] = {}

    eval_manifests = _resolve_eval_manifests(e_cfg, default_data_root=str(d_cfg["data_root"]))
    davis_entry = next(((m, r) for k, m, r in eval_manifests if k == "davis17"), None)

    if davis_entry is not None or (use_select_proxy and "davis17" not in select_weights):
        final_multi: Optional[Dict[str, Any]] = None
        if davis_entry is not None:
            davis_m, davis_r = davis_entry
            final_multi = evaluate_multi_ema_manifest(
                raw_model=raw_model,
                ema_tracker=ema_tracker,
                manifest_path=davis_m,
                data_root=davis_r,
                device=device,
                amp_dtype=amp_dtype,
                max_short_side=int(e_cfg.get("max_short_side", 480)),
                max_long_side=int(e_cfg.get("max_long_side", 960)),
                window_size=int(e_cfg.get("window_size", 8)),
                max_videos=e_cfg.get("max_videos"),
                distributed=distributed,
                include_raw=True,
                **eval_hmm_kwargs,
            )
            final_ema_evals = final_multi["variants"]
        if use_select_proxy:
            final_proxy_multi = evaluate_multi_ema_manifest(
                raw_model=raw_model,
                ema_tracker=ema_tracker,
                manifest_path=select_proxy_manifest,
                data_root=select_proxy_data_root,
                device=device,
                amp_dtype=amp_dtype,
                max_short_side=int(e_cfg.get("max_short_side", 480)),
                max_long_side=int(e_cfg.get("max_long_side", 960)),
                window_size=int(e_cfg.get("window_size", 8)),
                max_videos=None,
                distributed=distributed,
                include_raw=True,
                **eval_hmm_kwargs,
            )
            final_select_proxy_evals = final_proxy_multi["variants"]
            final_sel_inputs: Dict[str, Any] = {"proxy": final_select_proxy_evals}
            if final_ema_evals:
                final_sel_inputs["davis17"] = final_ema_evals
            f_order = (
                list(final_ema_evals.keys())
                if final_ema_evals
                else list(final_select_proxy_evals.keys())
            )
            final_sel = combine_selection_scores(
                final_sel_inputs,
                select_weights,
                variant_order=f_order,
            )
            final_select_scores = dict(final_sel["scores"])
            final_best_ema = str(final_sel["best_variant"])
            final_best_score = float(final_sel["best_score"])
            if final_multi is not None:
                final_best_jf = float(final_ema_evals[final_best_ema]["JF_mean"])
                final_multi = dict(final_multi)
                final_multi["best_variant"] = final_best_ema
                final_multi["best_jf"] = final_best_jf
                final_multi["best_summary"] = final_ema_evals[final_best_ema]
            else:
                final_best_jf = float(final_select_proxy_evals[final_best_ema]["JF_mean"])
        else:
            assert final_multi is not None
            final_best_ema = str(final_multi["best_variant"])
            final_best_jf = float(final_multi["best_jf"])
            final_best_score = final_best_jf
        if final_multi is not None:
            final_evals["davis17"] = final_multi["best_summary"]
            if "raw" in final_ema_evals:
                raw_final_evals["davis17"] = final_ema_evals["raw"]

        if final_best_score > best_select_score:
            best_select_score = final_best_score
            best_jf = final_best_jf
            best_ema_name = final_best_ema
            if is_main:
                best_sd = (
                    ema_tracker.export_state_dict(final_best_ema, raw_model, cpu=True)
                    if (ema_tracker is not None and final_best_ema != "raw")
                    else _clean_state_dict(raw_model.state_dict())
                )
                from src.optim.model_soup import model_w28_retention_metadata

                _atomic_torch_save(
                    run_dir / "best.ckpt",
                    {
                        "step": global_step,
                        "elapsed_train_sec": train_elapsed_sec,
                        "arch": m_cfg["arch"],
                        "ref_hw": list(resolved_ref_hw),
                        "window_t": resolved_window_t,
                        **model_w28_retention_metadata(raw_model, m_cfg),
                        "best_jf": best_jf,
                        "best_ema": best_ema_name,
                        "select_metric": select_metric,
                        "best_select_score": best_select_score,
                        "model": _clean_state_dict(raw_model.state_dict()),
                        "ema_model": best_sd,
                        "ema_results": final_ema_evals,
                        "val_davis17": (final_multi["best_summary"] if final_multi is not None else None),
                        "val_select_proxy": (
                            final_select_proxy_evals.get(final_best_ema) if final_select_proxy_evals else None
                        ),
                    },
                )
        if is_main:
            if final_ema_evals:
                ema_str = ", ".join(f"{k}:{v['JF_mean']*100:.2f}%" for k, v in final_ema_evals.items())
                print(f"[FINAL DAVIS-17 MULTI-EMA] winner={final_best_ema} ({final_best_jf*100:.2f}%) | {ema_str}")
            if final_select_scores:
                sel_str = ", ".join(f"{k}:{v*100:.2f}%" for k, v in final_select_scores.items())
                print(
                    f"[FINAL SELECT-{select_metric.upper()}] winner={final_best_ema} "
                    f"(score={final_best_score*100:.2f}%) | {sel_str}"
                )

    saved_ema_soup_candidates: List[Dict[str, Any]] = []
    if is_main and save_ema_soup_candidates and ema_tracker is not None and len(ema_tracker.names) > 0:
        soup_rank_evals = (
            {k: {"JF_mean": v} for k, v in final_select_scores.items()}
            if final_select_scores
            else (final_ema_evals if final_ema_evals else None)
        )
        cand_names = select_diverse_ema_soup_shadows(
            ema_tracker.names,
            ema_evals=soup_rank_evals,
            max_candidates=3,
        )
        cand_dir = run_dir / "ema_soup_candidates"
        for sname in cand_names:
            cand_sd = _reconcile_aliased_state_dict(
                raw_model,
                ema_tracker.export_state_dict(sname, raw_model, cpu=True),
            )
            cand_path = cand_dir / f"{sname}.ckpt"
            cand_val = final_ema_evals.get(sname) if isinstance(final_ema_evals, Mapping) else None
            from src.optim.model_soup import model_w28_retention_metadata

            _w28_cand_ret_meta = model_w28_retention_metadata(raw_model, m_cfg)
            _atomic_torch_save(
                cand_path,
                {
                    "step": global_step,
                    "elapsed_train_sec": train_elapsed_sec,
                    "arch": m_cfg["arch"],
                    "ref_hw": list(resolved_ref_hw),
                    "window_t": resolved_window_t,
                    **_w28_cand_ret_meta,
                    "ema_name": sname,
                    "best_ema": sname,
                    "ema_model": cand_sd,
                    "val_davis17": cand_val,
                },
            )
            saved_ema_soup_candidates.append(
                {
                    "ema_name": sname,
                    "path": str(cand_path),
                    "davis17_jf": (
                        round(float(cand_val["JF_mean"]), 5)
                        if isinstance(cand_val, Mapping) and "JF_mean" in cand_val
                        else None
                    ),
                    "select_score": (
                        round(float(final_select_scores[sname]), 5)
                        if sname in final_select_scores
                        else None
                    ),
                }
            )
        if saved_ema_soup_candidates:
            from src.optim.model_soup import model_w28_retention_metadata

            _atomic_write_json(
                cand_dir / "manifest.json",
                {
                    "arch": m_cfg["arch"],
                    "ref_hw": list(resolved_ref_hw),
                    "window_t": resolved_window_t,
                    **model_w28_retention_metadata(raw_model, m_cfg),
                    "step": global_step,
                    "select_metric": select_metric,
                    "candidates": saved_ema_soup_candidates,
                },
            )
            print(
                f"[distill] Saved {len(saved_ema_soup_candidates)} diverse EMA soup candidates -> "
                f"{cand_dir} ({[c['ema_name'] for c in saved_ema_soup_candidates]})"
            )

    if args.final_full_eval:
        for key, mpath, droot in eval_manifests:
            if key == "davis17" and "davis17" in final_evals:
                continue
            if ema_tracker is not None and final_best_ema != "raw":
                with ema_tracker.apply_shadow(final_best_ema, raw_model):
                    res = evaluate_manifest_distill(
                        model=raw_model,
                        manifest_path=mpath,
                        data_root=droot,
                        device=device,
                        amp_dtype=amp_dtype,
                        max_short_side=int(e_cfg.get("max_short_side", 480)),
                        max_long_side=int(e_cfg.get("max_long_side", 960)),
                        window_size=int(e_cfg.get("window_size", 8)),
                        max_videos=e_cfg.get("max_videos"),
                        distributed=distributed,
                        **eval_hmm_kwargs,
                    )
            else:
                res = evaluate_manifest_distill(
                    model=raw_model,
                    manifest_path=mpath,
                    data_root=droot,
                    device=device,
                    amp_dtype=amp_dtype,
                    max_short_side=int(e_cfg.get("max_short_side", 480)),
                    max_long_side=int(e_cfg.get("max_long_side", 960)),
                    window_size=int(e_cfg.get("window_size", 8)),
                    max_videos=e_cfg.get("max_videos"),
                    distributed=distributed,
                    **eval_hmm_kwargs,
                )
            final_evals[key] = res["summary"]
            if is_main:
                s = res["summary"]
                print(
                    f"[FINAL {key}] ({final_best_ema}) J&F={s['JF_mean']*100:.2f}% "
                    f"(J={s['J_mean']*100:.2f}%, F={s['F_mean']*100:.2f}%, fps={s['eval_fps']:.1f})"
                )

            if args.eval_raw_all and final_best_ema != "raw":
                raw_res = evaluate_manifest_distill(
                    model=raw_model,
                    manifest_path=mpath,
                    data_root=droot,
                    device=device,
                    amp_dtype=amp_dtype,
                    max_short_side=int(e_cfg.get("max_short_side", 480)),
                    max_long_side=int(e_cfg.get("max_long_side", 960)),
                    window_size=int(e_cfg.get("window_size", 8)),
                    max_videos=e_cfg.get("max_videos"),
                    distributed=distributed,
                    **eval_hmm_kwargs,
                )
                raw_final_evals[key] = raw_res["summary"]

    total_wall_incl_eval_sec = prior_total_wall_sec + (time.perf_counter() - t_wall_script_start)
    pure_steady_sec = max(train_elapsed_sec - prior_train_elapsed_sec, 1e-6)
    steady_it_s = float(steady_steps_run) / pure_steady_sec if steady_steps_run > 0 else 0.0
    steady_clips_s = float(steady_clips_seen) / pure_steady_sec if steady_clips_seen > 0 else 0.0
    stage1_steady_clips_s = (
        float(stage1_steady_clips_snapshot) / max(stage1_steady_sec_snapshot, 1e-6)
        if transitioned_to_post_drop and stage1_steady_clips_snapshot > 0
        else steady_clips_s
    )
    stage2_steady_sec = (
        max(train_elapsed_sec - stage2_steady_elapsed_start, 1e-6)
        if (transitioned_to_post_drop and stage2_steady_elapsed_start is not None)
        else 0.0
    )
    stage2_steady_clips_s = (
        float(stage2_steady_clips_seen) / stage2_steady_sec
        if stage2_steady_clips_seen > 0 and stage2_steady_sec > 0.0
        else None
    )
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

    if is_main:
        summary_payload = {
            "arch": m_cfg["arch"],
            "teacher": teacher_model_id_str,
            "aux_teacher": aux_teacher_model_id_str,
            "teacher_none": bool(teacher_none),
            "teacher_none_warnings": teacher_none_warnings,
            "periodic_full_eval_every_sec": periodic_full_eval_every_sec,
            "periodic_full_evals": periodic_full_eval_records if periodic_full_eval_records else None,
            "params_m": round(student_params / 1e6, 3),
            "projector_params_m": round(projector_params / 1e6, 3),
            "aux_projector_params_m": round(aux_projector_params / 1e6, 3),
            "s8_projector_params_m": round(s8_projector_params / 1e6, 4),
            "teacher_s8_weight": round(teacher_s8_weight, 4),
            "optimizer": optimizer_name,
            "adamw_lr": eff_adamw_lr,
            "muon_lr": None if optimizer_name != "muon" else eff_muon_lr,
            "adamw_wd": eff_adamw_wd,
            "muon_wd": None if optimizer_name != "muon" else eff_muon_wd,
            "muon_momentum": None if optimizer_name != "muon" else eff_muon_momentum,
            "muon_precond": None if optimizer_name != "muon" else eff_muon_precond,
            "muon_nesterov_alpha": None if optimizer_name != "muon" else eff_muon_nesterov_alpha,
            "muon_scale_mode": None if optimizer_name != "muon" else eff_muon_scale_mode,
            "muon_mup_d_ref": None if optimizer_name != "muon" else eff_muon_mup_d_ref,
            "muon_include_conv1x1": None if optimizer_name != "muon" else bool(t_cfg.get("muon_include_conv1x1", False)),
            "adamw_cautious": eff_adamw_cautious,
            "init_from": str(init_from) if init_from else None,
            "init_strict": init_strict,
            "init_warmstart": (
                {
                    "source": init_warmstart_info["source"],
                    "strict": init_warmstart_info["strict"],
                    "loaded_keys": init_warmstart_info["loaded_keys"],
                    "missing_keys": len(init_warmstart_info["missing_keys"]),
                    "unexpected_keys": len(init_warmstart_info["unexpected_keys"]),
                    "shape_mismatched_keys": len(init_warmstart_info["shape_mismatched_keys"]),
                }
                if init_warmstart_info is not None
                else None
            ),
            "freeze_backbone_frac": round(freeze_backbone_frac, 4),
            "backbone_lr_scale": round(backbone_lr_scale, 4),
            "new_module_lr_mult": round(new_module_lr_mult, 4),
            "new_module_param_count": int(new_module_param_count),
            "lr_schedule": lr_schedule,
            "wsd_decay_frac": round(wsd_decay_frac, 4),
            "wsd_decay_type": wsd_decay_type,
            "world_size": world_size,
            "steps_completed": global_step,
            "total_steps": total_steps_cap,
            "time_budget_sec": round(time_budget_sec, 2),
            "train_elapsed_sec": round(train_elapsed_sec, 2),
            "pure_train_sec": round(train_elapsed_sec, 2),
            "compile_sec": round(compile_sec, 2),
            "total_wall_sec": round(total_wall_excl_final_eval_sec, 2),
            "total_wall_incl_eval_sec": round(total_wall_incl_eval_sec, 2),
            "steady_state_it_s": round(steady_it_s, 4),
            "steady_state_clips_s": round(steady_clips_s, 2),
            "stage1_steady_clips_s": round(stage1_steady_clips_s, 2),
            "stage2_steady_clips_s": None if stage2_steady_clips_s is None else round(stage2_steady_clips_s, 2),
            "stage2_stepup_enabled": need_post_drop_stepup,
            "stage2_img_size": list(stage2_crop_hw) if need_post_drop_stepup else None,
            "stage2_num_frames": stage2_clip_len if need_post_drop_stepup else None,
            "stage2_batch_size": stage2_batch_size if need_post_drop_stepup else None,
            "stage2_grad_accum": stage2_grad_accum if need_post_drop_stepup else None,
            "stage2_transition_step": stage2_transition_step,
            "stage2_compile_sec": round(stage2_compile_sec, 2) if transitioned_to_post_drop else 0.0,
            "stage2_transition_compiles": stage2_transition_compiles,
            "stage2_ongoing_recompiles": stage2_ongoing_recompiles,
            "stage1_peak_vram_gb": round(stage1_peak_vram_gb, 2) if transitioned_to_post_drop else round(peak_vram_gb, 2),
            "total_clips_seen": total_clips_seen,
            "peak_vram_gb": round(peak_vram_gb, 2),
            "compile_mode": compile_mode,
            "teacher_compile_mode": teacher_compile_mode,
            "aux_teacher_compile_mode": aux_teacher_compile_mode if had_aux_teacher else "none",
            "teacher_features_only": effective_teacher_features_only,
            "teacher_logit_weight": round(float(l_cfg.get("logit_weight", 1.0)), 4),
            "stage1_logit_weight": round(float(l_cfg.get("stage1_logit_weight", 0.0)), 4),
            "teacher_hw": resolved_teacher_hw,
            "crop_hw": list(crop_hw),
            "clip_len": clip_len,
            "tbptt_chunk_len": tbptt_chunk_len,
            "ref_hw": list(resolved_ref_hw),
            "window_t": resolved_window_t,
            "save_fork_frac": round(save_fork_frac, 4),
            "fork_ckpt": fork_ckpt_path,
            "resume_from_fork": str(resume_from_fork) if resume_from_fork else None,
            "source_weights": parsed_source_weights if parsed_source_weights else None,
            "source_sampling_shares": source_sampling_shares,
            "teacher_stop_frac": round(teacher_stop_frac, 4),
            "teacher_decay_mode": teacher_decay_mode,
            "teacher_taper_start": round(teacher_taper_start, 4),
            "stage_mem_start": None if stage_mem_start is None else round(stage_mem_start, 4),
            "logit_schedule": str(l_cfg.get("logit_schedule", "constant")),
            "logit_min_ratio": float(l_cfg.get("logit_min_ratio", 0.0)),
            "max_stride": int(d_cfg.get("max_stride", 5)),
            "temporal_stride_mix": temporal_stride_mix,
            "tiny_zoom_prob": round(tiny_zoom_prob, 4),
            "scale_jitter_prob": round(scale_jitter_prob, 4),
            "prompt_part_drop_prob": round(prompt_part_drop_prob, 4),
            "synth_occlusion_prob": round(synth_occlusion_prob, 4),
            "lookalike_paste_prob": round(lookalike_paste_prob, 4),
            "wave22_aug_probs": {k: round(v, 4) for k, v in wave22_aug_probs.items()},
            "wave23_aug": {
                **{k: round(v, 4) for k, v in wave23_aug_probs.items()},
                "copy_paste_max_pastes": copy_paste_max_pastes,
                "adaptive_source_aug": adaptive_source_aug,
            },
            "random_occlude_prob": round(random_occlude_prob, 4),
            "empty_max_logit_weight": round(empty_max_logit_weight, 4),
            "empty_max_logit_margin": round(empty_max_logit_margin, 4),
            "boundary_loss_weight": round(boundary_loss_weight, 4),
            "boundary_kernel": boundary_kernel,
            "tiny_obj_loss_boost": round(tiny_obj_loss_boost, 4),
            "tiny_obj_area_thresh": round(tiny_obj_area_thresh, 4),
            "aux_pass1_weight": round(aux_pass1_weight, 4),
            "aux_pass1_unc_boost": round(aux_pass1_unc_boost, 4),
            "iou_head_weight": round(iou_head_weight, 4),
            "iou_head_beta": round(iou_head_beta, 4),
            "occ_head_weight": round(occ_head_weight, 4),
            "occ_head_focal_gamma": round(occ_head_focal_gamma, 4),
            "distractor_margin_weight": round(distractor_margin_weight, 4),
            "distractor_margin": round(distractor_margin, 4),
            "distractor_topk": distractor_topk,
            "multimask_oracle_weight": round(multimask_oracle_weight, 4),
            "multimask_iou_weight": round(multimask_iou_weight, 4),
            "multimask_iou_beta": round(multimask_iou_beta, 4),
            "hard_frame_mine_alpha": round(hard_frame_mine_alpha, 4),
            "tversky_beta": round(tversky_beta, 4),
            "self_kd_ckpt": str(self_kd_cfg.get("ckpt", "") or "") or None,
            "self_kd_arch": (self_kd_info["arch"] if self_kd_info is not None else None),
            "self_kd_ckpt2": str(self_kd_cfg.get("ckpt2", "") or "") or None,
            "self_kd_arch2": (self_kd_info2["arch"] if self_kd_info2 is not None else None),
            "self_kd_ens_alpha": round(self_kd_ens_alpha, 4),
            "self_kd_logit_weight": round(self_kd_logit_weight, 4),
            "self_kd_temp": round(self_kd_temp, 4),
            "self_kd_tta_hflip": bool(self_kd_tta_hflip),
            "consistency": (
                {
                    "weight": round(consistency_weight, 5),
                    "teacher": f"ema:{consistency_shadow}",
                    "hflip": bool(consistency_hflip),
                    "refresh_every": consistency_refresh_every,
                    "start_frac": consistency_start_frac,
                    "ramp_frac": consistency_ramp_frac,
                    "end_frac": consistency_end_frac,
                    "datasets": consistency_datasets,
                    "refresher": consistency_refresher.state_dict() if consistency_refresher is not None else None,
                }
                if consistency_enabled
                else None
            ),
            "self_kd_info": self_kd_info,
            "self_kd_info2": self_kd_info2,
            "train_fifo_size": train_fifo_size,
            "eval_hmm_bayes": eval_hmm_bayes,
            "eval_hmm_mode": eval_hmm_mode,
            "hmm_stay_prob": round(hmm_stay_prob, 4),
            "hmm_gamma": round(hmm_gamma, 4),
            "hmm_use_learned_occ": hmm_use_learned_occ,
            "eval_tta_hflip": eval_tta_hflip,
            "eval_tta_scales": list(eval_tta_scales),
            "eval_roi_zoom_v3": eval_roi_zoom_v3,
            "eval_pad16": eval_pad16,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "dynamo_compile_count": dynamo_compiles_end,
            "steady_state_recompiles": steady_recompiles,
            "stage": last_stage_logged,
            "nan_skips": nan_skips,
            "best_davis17_jf": round(best_jf, 5),
            "best_jf": round(best_jf, 5),
            "best_ema": best_ema_name,
            "select_metric": select_metric,
            "select_weights": select_weights,
            "best_select_score": round(best_select_score, 5),
            "select_proxy_manifest": select_proxy_manifest if use_select_proxy else None,
            "final_select_scores": final_select_scores if final_select_scores else None,
            "final_select_proxy_evals": final_select_proxy_evals if final_select_proxy_evals else None,
            "final_best_ema": final_best_ema,
            "ema_evals": final_ema_evals,
            "save_ema_soup_candidates": bool(save_ema_soup_candidates),
            "ema_soup_candidates": saved_ema_soup_candidates if saved_ema_soup_candidates else None,
            "ema_metadata": ema_tracker.metadata_summary() if ema_tracker is not None else {},
            "final_evals": final_evals,
            "raw_final_evals": raw_final_evals,
        }
        _atomic_write_json(run_dir / "summary.json", summary_payload)
        print(
            f"[distill] DONE arch={m_cfg['arch']} steps={global_step} "
            f"pure_train={train_elapsed_sec:.1f}s compile={compile_sec:.1f}s "
            f"wall={total_wall_excl_final_eval_sec:.1f}s best_davis17={best_jf*100:.2f}% ({best_ema_name})"
        )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
