"""Zero-Train-Cost Cross-Architecture Streaming Ensemble Evaluator (Wave 19).

Evaluates 2+ heterogeneous VOS checkpoints (e.g. `SPRINT` + `H-G-H-A`, each auto-preserving
its own `arch`, persisted `ref_hw`, and `window_t`) by streaming probability-averaging:

1. For each video, runs each member sequentially under `torch.inference_mode()` + `force_eager`,
   immediately offloading each member's `[T, K+1, Hin, Win]` logits to CPU and clearing
   per-resolution static FFT filter caches before the next member runs (strictly OOM-proof even
   on long multi-object MOSE clips or with `--eval-tta-hflip`!).
2. Combines all CPU-offloaded member (and optional H-flip TTA) passes in bounded `<= 128 MB`
   time-chunks via `decode_multiscale_tta_streaming` (optional unflip -> bilinear resize of logits
   to native `(orig_h, orig_w)` -> FP32 softmax -> exact weighted average, matching single-pass
   raw evaluation bit-for-bit on duplicate members).
3. Supports standalone CLI (`python -m src.optim.ensemble_eval`) with both single-GPU and
   multi-GPU `torchrun` LPT DDP sharding, `--all-5ds`, `--eval-tta-hflip`, optional
   `--sequential-offload`, and atomic PID-tagged JSON output.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from src.security import safe_torch_load

from src.optim.eval_utils import (
    ROIZoomV3Config,
    _extract_learned_occ_logits,
    _gather_and_summarize,
    _predict_video_maybe_pad16,
    _preserve_training_caches,
    apply_causal_roi_zoom_v3_to_video,
    assign_videos_lpt,
    decode_multiscale_tta_streaming,
    get_vos_dataset_classes,
    get_vos_metrics_funcs,
)
from src.optim.model_soup import (
    extract_checkpoint_state_dict,
    extract_w28_retention_config,
    is_w28_retention_active,
    reconcile_aliased_state_dict,
    verify_alias_parity,
)

STANDARD_5DS_MANIFESTS: Dict[str, Tuple[str, str]] = {
    "davis17": (
        "/home/catid/edge_video_env/data/manifests/val_davis17.json",
        "/home/catid/edge_video_env/data",
    ),
    "mose_dev": (
        "/home/catid/edge_video_env/data/manifests/val_mose_dev.json",
        "/home/catid/edge_video_env/data",
    ),
    "ytvos19_dev": (
        "/home/catid/edge_video_env/data/manifests/val_ytvos19_dev.json",
        "/home/catid/edge_video_env/data",
    ),
    "autolabel_val": (
        "/home/catid/distill_vos_env/data/manifests/val_autolabel.json",
        "/home/catid/distill_vos_env/data",
    ),
    "autolabel_v2_val": (
        "/home/catid/distill_vos_env/data/manifests/val_autolabel_v2.json",
        "/home/catid/distill_vos_env/data",
    ),
}


@dataclass(frozen=True)
class EnsembleMemberSpec:
    """Specification for a single checkpoint member of a cross-architecture ensemble."""

    ckpt_path: str
    arch: Optional[str] = None
    weight: float = 1.0
    ref_hw: Optional[Tuple[int, int]] = None
    window_t: Optional[int] = None
    prefer_ema: bool = True


def _parse_hw_token(tok: str) -> Optional[Tuple[int, int]]:
    s = str(tok or "").strip().lower()
    if not s or s in ("auto", "none"):
        return None
    sep = "x" if "x" in s else ","
    parts = [p.strip() for p in s.split(sep) if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected HxW or H,W ref_hw token, got {tok!r}")
    h, w = int(parts[0]), int(parts[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"ref_hw dimensions must be positive, got {(h, w)}")
    return (h, w)


def _infer_ckpt_ref_hw(
    ckpt_obj: Any,
    ckpt_path: Optional[Path] = None,
    default_hw: Tuple[int, int] = (384, 640),
) -> Tuple[int, int]:
    """Infer persisted training `ref_hw` from checkpoint metadata or sibling run config."""
    if isinstance(ckpt_obj, Mapping):
        raw_ref = ckpt_obj.get("ref_hw")
        if isinstance(raw_ref, (list, tuple)) and len(raw_ref) == 2:
            h, w = int(raw_ref[0]), int(raw_ref[1])
            if h > 0 and w > 0:
                return (h, w)
        cfg = ckpt_obj.get("config")
        if isinstance(cfg, Mapping):
            m_cfg = cfg.get("model")
            if isinstance(m_cfg, Mapping):
                m_ref = m_cfg.get("ref_hw")
                if isinstance(m_ref, (list, tuple)) and len(m_ref) == 2:
                    h, w = int(m_ref[0]), int(m_ref[1])
                    if h > 0 and w > 0:
                        return (h, w)
            d_cfg = cfg.get("data")
            if isinstance(d_cfg, Mapping):
                ch, cw = d_cfg.get("crop_h"), d_cfg.get("crop_w")
                if ch is not None and cw is not None and int(ch) > 0 and int(cw) > 0:
                    return (int(ch), int(cw))

    if ckpt_path is not None:
        run_dir = ckpt_path.parent
        for meta_name in ("resolved_config.json", "summary.json"):
            meta_path = run_dir / meta_name
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(meta, Mapping):
                continue
            raw_ref = meta.get("ref_hw")
            if isinstance(raw_ref, (list, tuple)) and len(raw_ref) == 2:
                h, w = int(raw_ref[0]), int(raw_ref[1])
                if h > 0 and w > 0:
                    return (h, w)
            m_cfg = meta.get("model")
            if isinstance(m_cfg, Mapping):
                m_ref = m_cfg.get("ref_hw")
                if isinstance(m_ref, (list, tuple)) and len(m_ref) == 2:
                    h, w = int(m_ref[0]), int(m_ref[1])
                    if h > 0 and w > 0:
                        return (h, w)
            d_cfg = meta.get("data")
            if isinstance(d_cfg, Mapping):
                ch, cw = d_cfg.get("crop_h"), d_cfg.get("crop_w")
                if ch is not None and cw is not None and int(ch) > 0 and int(cw) > 0:
                    return (int(ch), int(cw))

    return (int(default_hw[0]), int(default_hw[1]))


def _build_member_model(
    arch: str,
    ref_hw: Tuple[int, int],
    window_t: int,
    fft_backend: str = "subq_ops_auto",
    retention_cfg: Optional[Mapping[str, Any]] = None,
) -> nn.Module:
    ret_kw: Dict[str, Any] = (
        dict(retention_cfg)
        if (retention_cfg is not None and is_w28_retention_active(retention_cfg))
        else {}
    )
    if arch.startswith("toy_video_vos"):
        from src.train_distill import build_student_model

        return build_student_model(
            {
                "arch": arch,
                "ref_hw": [ref_hw[0], ref_hw[1]],
                "window_t": int(window_t),
                "fft_backend": fft_backend,
                **ret_kw,
            },
            crop_hw=ref_hw,
            clip_len=int(window_t),
        )

    from src.models import build_distill_vos_model

    return build_distill_vos_model(
        arch,
        ref_hw=ref_hw,
        ref_t=int(window_t),
        window_t=int(window_t),
        fft_backend=fft_backend,
        **ret_kw,
    )


def load_ensemble_member(
    spec: EnsembleMemberSpec,
    device: torch.device,
    *,
    fft_backend: str = "subq_ops_auto",
    sequential_offload: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load one frozen read-only ensemble member, auto-preserving its `arch`, `ref_hw`, and `window_t`."""
    w_val = float(spec.weight)
    if (not math.isfinite(w_val)) or w_val <= 0.0:
        raise ValueError(f"Ensemble member weight must be finite and > 0, got {spec.weight}")

    ckpt_path = Path(spec.ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Ensemble checkpoint not found: {ckpt_path}")

    ckpt_obj = safe_torch_load(ckpt_path, map_location="cpu")
    arch = str(spec.arch or "").strip()
    if (not arch or arch.lower() == "auto") and isinstance(ckpt_obj, Mapping):
        arch = str(ckpt_obj.get("arch", "") or "").strip()
    if not arch:
        raise ValueError(
            f"Cannot infer arch from checkpoint {ckpt_path}; pass --archs explicitly."
        )

    ref_hw = (
        (int(spec.ref_hw[0]), int(spec.ref_hw[1]))
        if spec.ref_hw is not None
        else _infer_ckpt_ref_hw(ckpt_obj, ckpt_path=ckpt_path)
    )
    window_t = (
        int(spec.window_t)
        if spec.window_t is not None
        else int(ckpt_obj.get("window_t", 8)) if isinstance(ckpt_obj, Mapping) else 8
    )
    retention_cfg = extract_w28_retention_config(ckpt_obj, ckpt_path=ckpt_path)

    model = _build_member_model(
        arch=arch,
        ref_hw=ref_hw,
        window_t=window_t,
        fft_backend=fft_backend,
        retention_cfg=retention_cfg,
    )
    sd, source, _meta = extract_checkpoint_state_dict(
        ckpt_obj, source=("auto" if spec.prefer_ema else "model")
    )
    sd, num_aliases = reconcile_aliased_state_dict(sd, model=model)
    max_alias_diff, _ = verify_alias_parity(sd, model=model)
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    target_dev = torch.device("cpu") if sequential_offload else device
    model = model.to(target_dev)

    info: Dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "arch": arch,
        "source": source,
        "weight": w_val,
        "ref_hw": [int(ref_hw[0]), int(ref_hw[1])],
        "window_t": int(window_t),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "aliases_reconciled": int(num_aliases),
        "max_alias_diff": float(max_alias_diff),
    }
    if is_w28_retention_active(retention_cfg):
        info.update(retention_cfg)
    return model, info


def _normalize_member_weights(
    num_members: int,
    weights: Optional[Sequence[float]] = None,
) -> List[float]:
    if num_members <= 0:
        raise ValueError("Ensemble requires at least 1 model")
    if weights is None:
        return [1.0 / float(num_members)] * num_members
    if len(weights) != num_members:
        raise ValueError(
            f"weights length ({len(weights)}) != num_members ({num_members})"
        )
    raw = [float(w) for w in weights]
    if any((not math.isfinite(w)) or w <= 0.0 for w in raw):
        raise ValueError(f"All ensemble weights must be finite and > 0, got {weights}")
    total = sum(raw)
    return [w / total for w in raw]


@torch.inference_mode()
def evaluate_ensemble_items(
    models: Sequence[nn.Module],
    items: Sequence[Mapping[str, Any]],
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    evaluate_video_predictions,
    *,
    weights: Optional[Sequence[float]] = None,
    window_sizes: Optional[Sequence[int]] = None,
    eval_tta_hflip: bool = False,
    eval_hmm_bayes: bool = False,
    hmm_mode: str = "causal_v3b",
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_thresh: float = 0.50,
    hmm_use_learned_occ: bool = True,
    eval_roi_zoom_v3: bool = False,
    roi_zoom_cfg: Optional[ROIZoomV3Config] = None,
    eval_pad16: bool = False,
    sequential_offload: bool = False,
    chunk_t: int = 16,
) -> Tuple[List[Dict[str, Any]], int]:
    """Run OOM-proof streaming probability-averaging ensemble inference over video items."""
    n_models = len(models)
    norm_weights = _normalize_member_weights(n_models, weights)
    if window_sizes is None:
        win_list = [8] * n_models
    else:
        if len(window_sizes) != n_models:
            raise ValueError(
                f"window_sizes length ({len(window_sizes)}) != num_models ({n_models})"
            )
        win_list = [max(int(w), 1) for w in window_sizes]

    use_amp = (device.type == "cuda") and (amp_dtype is not None)
    eager_ctx = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else nullcontext()
    )

    local_obj_results: List[Dict[str, Any]] = []
    local_frames = 0

    with eager_ctx:
        for item in items:
            object_ids: List[int] = list(item["object_ids"])
            k = len(object_ids)
            if k == 0:
                continue

            frames_dev = item["frames"].unsqueeze(0).to(device=device, non_blocking=True).contiguous()
            prompts_dev = (
                item["prompt_masks"].unsqueeze(0).to(device=device, non_blocking=True).contiguous()
            )
            has_prompt = item["has_prompt"].unsqueeze(0).to(device=device, non_blocking=True)
            valid_objects = torch.ones((1, k), dtype=torch.bool, device=device)
            t_len = int(frames_dev.shape[1])
            orig_h, orig_w = item["orig_hw"]

            frames_flip: Optional[torch.Tensor] = None
            prompts_flip: Optional[torch.Tensor] = None
            if eval_tta_hflip:
                frames_flip = torch.flip(frames_dev, dims=(-1,)).contiguous()
                prompts_flip = torch.flip(prompts_dev, dims=(-1,)).contiguous()

            first_frame_map = item.get("object_first_frame_idx", {})
            obj_first_frames = (
                [int(first_frame_map.get(oid, 0)) for oid in object_ids]
                if (eval_hmm_bayes or eval_roi_zoom_v3)
                else None
            )

            pass_logits_cpu: List[torch.Tensor] = []
            pass_is_flipped: List[bool] = []
            pass_weights: List[float] = []
            pass_occs: List[Optional[torch.Tensor]] = []
            pass_scale = 0.5 if eval_tta_hflip else 1.0

            for m_idx, (model_m, w_m, win_m) in enumerate(zip(models, norm_weights, win_list)):
                moved_to_gpu = False
                if sequential_offload and device.type == "cuda":
                    model_m.to(device)
                    moved_to_gpu = True

                clear_fn = getattr(model_m, "clear_static_filter_cache", None)

                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        logits_orig = _predict_video_maybe_pad16(
                            model_m,
                            frames=frames_dev,
                            prompt_masks=prompts_dev,
                            has_prompt=has_prompt,
                            valid_objects=valid_objects,
                            window_size=win_m,
                            pad16=eval_pad16,
                        )
                    logits_orig_cpu = logits_orig[0].detach().cpu()
                    occ_orig = (
                        _extract_learned_occ_logits(model_m, t_len, k, torch.device("cpu"))
                        if ((eval_hmm_bayes and hmm_use_learned_occ) or eval_roi_zoom_v3)
                        else None
                    )
                    del logits_orig

                    if eval_tta_hflip:
                        assert frames_flip is not None and prompts_flip is not None
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            logits_flip = _predict_video_maybe_pad16(
                                model_m,
                                frames=frames_flip,
                                prompt_masks=prompts_flip,
                                has_prompt=has_prompt,
                                valid_objects=valid_objects,
                                window_size=win_m,
                                pad16=eval_pad16,
                            )
                        logits_flip_cpu = logits_flip[0].detach().cpu()
                        occ_flip = (
                            _extract_learned_occ_logits(model_m, t_len, k, torch.device("cpu"))
                            if ((eval_hmm_bayes and hmm_use_learned_occ) or eval_roi_zoom_v3)
                            else None
                        )
                        del logits_flip
                        if eval_roi_zoom_v3:
                            occ_base_m = (
                                0.5 * (occ_orig + occ_flip)
                                if (occ_orig is not None and occ_flip is not None)
                                else occ_orig
                            )
                            logits_orig_cpu, logits_flip_cpu, occ_m_ref, _ = apply_causal_roi_zoom_v3_to_video(
                                model=model_m,
                                frames_1t3hw=item["frames"].unsqueeze(0),
                                prompt_masks_1tkhw=item["prompt_masks"].unsqueeze(0),
                                has_prompt_1tk=has_prompt,
                                base_logits_tkp1hw=logits_orig_cpu,
                                base_occ_tk=occ_base_m,
                                base_logits_flip_raw=logits_flip_cpu,
                                object_first_frames=obj_first_frames,
                                window_size=win_m,
                                device=device,
                                amp_dtype=amp_dtype,
                                use_amp=use_amp,
                                tta_hflip=True,
                                cfg=roi_zoom_cfg,
                            )
                            if occ_m_ref is not None:
                                occ_orig = occ_m_ref
                                occ_flip = occ_m_ref
                        pass_logits_cpu.append(logits_orig_cpu)
                        pass_is_flipped.append(False)
                        pass_weights.append(w_m * pass_scale)
                        pass_logits_cpu.append(logits_flip_cpu)
                        pass_is_flipped.append(True)
                        pass_weights.append(w_m * pass_scale)
                        if eval_hmm_bayes and hmm_use_learned_occ:
                            pass_occs.append(occ_orig)
                            pass_occs.append(occ_flip)
                    else:
                        if eval_roi_zoom_v3:
                            logits_orig_cpu, _, occ_orig, _ = apply_causal_roi_zoom_v3_to_video(
                                model=model_m,
                                frames_1t3hw=item["frames"].unsqueeze(0),
                                prompt_masks_1tkhw=item["prompt_masks"].unsqueeze(0),
                                has_prompt_1tk=has_prompt,
                                base_logits_tkp1hw=logits_orig_cpu,
                                base_occ_tk=occ_orig,
                                object_first_frames=obj_first_frames,
                                window_size=win_m,
                                device=device,
                                amp_dtype=amp_dtype,
                                use_amp=use_amp,
                                tta_hflip=False,
                                cfg=roi_zoom_cfg,
                            )
                        pass_logits_cpu.append(logits_orig_cpu)
                        pass_is_flipped.append(False)
                        pass_weights.append(w_m * pass_scale)
                        if eval_hmm_bayes and hmm_use_learned_occ:
                            pass_occs.append(occ_orig)
                finally:
                    if callable(clear_fn):
                        clear_fn()
                    if moved_to_gpu:
                        model_m.to(torch.device("cpu"))
                        torch.cuda.empty_cache()

            del frames_dev, prompts_dev, frames_flip, prompts_flip

            occ_avg_tk: Optional[torch.Tensor] = None
            if (
                eval_hmm_bayes
                and hmm_use_learned_occ
                and len(pass_occs) == len(pass_weights)
                and all(o is not None for o in pass_occs)
            ):
                occ_acc: Optional[torch.Tensor] = None
                for o_t, pw in zip(pass_occs, pass_weights):
                    assert o_t is not None
                    if occ_acc is None:
                        occ_acc = o_t.float() * pw
                    else:
                        occ_acc.add_(o_t.float(), alpha=pw)
                occ_avg_tk = occ_acc

            pred_slots = decode_multiscale_tta_streaming(
                pass_logits_cpu=pass_logits_cpu,
                pass_is_flipped=pass_is_flipped,
                orig_hw=(orig_h, orig_w),
                device=device,
                pass_weights=pass_weights,
                eval_hmm_bayes=eval_hmm_bayes,
                occ_logits_tk=occ_avg_tk,
                object_first_frames=obj_first_frames,
                hmm_stay_prob=hmm_stay_prob,
                hmm_gamma=hmm_gamma,
                hmm_thresh=hmm_thresh,
                hmm_presence_topk=hmm_presence_topk,
                hmm_mode=hmm_mode,
                frames_t3hw=item["frames"] if eval_hmm_bayes else None,
                chunk_t=chunk_t,
            )
            del pass_logits_cpu, pass_occs

            pred_masks = np.zeros_like(pred_slots, dtype=np.uint8)
            for slot_idx, oid in enumerate(object_ids):
                pred_masks[pred_slots == (slot_idx + 1)] = oid

            exclude_last = item.get("dataset", "") == "davis17"
            vid_results = evaluate_video_predictions(
                gt_masks=item["gt_masks_native"],
                pred_masks=pred_masks,
                object_ids=object_ids,
                object_first_frame_idx=item["object_first_frame_idx"],
                exclude_last_frame=exclude_last,
                video_uid=item["uid"],
            )
            local_obj_results.extend(vid_results)
            local_frames += t_len

    return local_obj_results, local_frames


@torch.inference_mode()
def evaluate_ensemble_manifest(
    models: Sequence[nn.Module],
    manifest_path: str | Path,
    data_root: str | Path = "/home/catid/edge_video_env/data",
    device: torch.device = torch.device("cuda"),
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
    *,
    weights: Optional[Sequence[float]] = None,
    window_sizes: Optional[Sequence[int]] = None,
    infer_hw: Optional[Tuple[int, int]] = None,
    max_short_side: Optional[int] = 480,
    max_long_side: Optional[int] = 960,
    max_videos: Optional[int] = None,
    distributed: bool = False,
    eval_tta_hflip: bool = False,
    eval_hmm_bayes: bool = False,
    hmm_mode: str = "causal_v3b",
    hmm_stay_prob: float = 0.80,
    hmm_gamma: float = 0.50,
    hmm_presence_topk: int = 16,
    hmm_thresh: float = 0.50,
    hmm_use_learned_occ: bool = True,
    eval_roi_zoom_v3: bool = False,
    roi_zoom_cfg: Optional[ROIZoomV3Config] = None,
    eval_pad16: bool = False,
    sequential_offload: bool = False,
    chunk_t: int = 16,
) -> Dict[str, Any]:
    """Evaluate a heterogeneous VOS ensemble over a manifest JSON with LPT DDP sharding."""
    evaluate_video_predictions, aggregate_dataset_metrics = get_vos_metrics_funcs()
    _, VOSValVideoDataset = get_vos_dataset_classes()

    was_training = [m.training for m in models]
    for m in models:
        m.eval()

    with ExitStack() as stack:
        for m in models:
            stack.enter_context(_preserve_training_caches(m))
            enable_fn = getattr(m, "enable_static_filter_cache", None)
            if callable(enable_fn):
                enable_fn()
        try:
            ds = VOSValVideoDataset(
                manifest_path=manifest_path,
                data_root=data_root,
                infer_hw=infer_hw,
                max_short_side=max_short_side,
                max_long_side=max_long_side,
                max_videos=max_videos,
            )
            if distributed and dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
                world_size = dist.get_world_size()
            else:
                rank = 0
                world_size = 1

            indices = assign_videos_lpt(ds.videos, world_size)[rank]
            t_start = time.perf_counter()

            local_obj_results: List[Dict[str, Any]] = []
            local_frames = 0
            for vid_idx in indices:
                r_obj, r_fr = evaluate_ensemble_items(
                    models=models,
                    items=[ds[vid_idx]],
                    device=device,
                    amp_dtype=amp_dtype,
                    evaluate_video_predictions=evaluate_video_predictions,
                    weights=weights,
                    window_sizes=window_sizes,
                    eval_tta_hflip=eval_tta_hflip,
                    eval_hmm_bayes=eval_hmm_bayes,
                    hmm_mode=hmm_mode,
                    hmm_stay_prob=hmm_stay_prob,
                    hmm_gamma=hmm_gamma,
                    hmm_presence_topk=hmm_presence_topk,
                    hmm_thresh=hmm_thresh,
                    hmm_use_learned_occ=hmm_use_learned_occ,
                    eval_roi_zoom_v3=eval_roi_zoom_v3,
                    roi_zoom_cfg=roi_zoom_cfg,
                    eval_pad16=eval_pad16,
                    sequential_offload=sequential_offload,
                    chunk_t=chunk_t,
                )
                local_obj_results.extend(r_obj)
                local_frames += r_fr

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_s = max(time.perf_counter() - t_start, 1e-6)

            res = _gather_and_summarize(
                local_obj_results=local_obj_results,
                local_frames=local_frames,
                num_videos=len(ds),
                elapsed_s=elapsed_s,
                manifest_path=manifest_path,
                distributed=distributed,
                aggregate_dataset_metrics=aggregate_dataset_metrics,
            )
        finally:
            for m, wt in zip(models, was_training):
                disable_fn = getattr(m, "disable_static_filter_cache", None)
                if callable(disable_fn):
                    disable_fn()
                if wt:
                    m.train()
    return res


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _str2bool(v: str) -> bool:
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y"):
        return True
    if s in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string, got {v!r}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Zero-Train-Cost Cross-Architecture Streaming VOS Ensemble Evaluator"
    )
    p.add_argument("--ckpts", nargs="+", required=True, help="List of 1+ checkpoint paths to ensemble")
    p.add_argument(
        "--archs",
        nargs="+",
        default=None,
        help="Optional per-ckpt arch overrides (use 'auto' or omit to read from ckpt)",
    )
    p.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional positive ensemble weights (uniform when omitted)",
    )
    p.add_argument(
        "--ref-hws",
        nargs="+",
        default=None,
        help="Optional per-ckpt ref_hw overrides as HxW (use 'auto' or omit to auto-preserve)",
    )
    p.add_argument("--fft-backend", type=str, default="subq_ops_auto")
    p.add_argument("--manifest", type=str, default=None, help="Single val manifest JSON path")
    p.add_argument("--data-root", type=str, default="/home/catid/edge_video_env/data")
    p.add_argument(
        "--all-5ds",
        action="store_true",
        help="Evaluate across all 5 standard validation manifests (DAVIS/MOSE/YTVOS/AutoLabel1+2)",
    )
    p.add_argument("--max-short-side", type=int, default=480)
    p.add_argument("--max-long-side", type=int, default=960)
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--eval-tta-hflip", action="store_true", help="Enable streaming H-Flip TTA per member")
    p.add_argument("--eval-hmm-bayes", action="store_true", help="Enable HMM-Bayes post-processing")
    p.add_argument(
        "--hmm-mode",
        type=str,
        default="causal_v3b",
        choices=("causal_v3b", "causal", "offline"),
        help="HMM temporal filtering mode (default causal_v3b = strictly forward-only, 0 future leak)",
    )
    p.add_argument("--hmm-stay-prob", type=float, default=0.80)
    p.add_argument("--hmm-gamma", type=float, default=0.50)
    p.add_argument("--hmm-presence-topk", type=int, default=16)
    p.add_argument("--hmm-thresh", type=float, default=0.50)
    p.add_argument("--hmm-use-learned-occ", type=_str2bool, default=True)
    p.add_argument(
        "--eval-roi-zoom-v3",
        action="store_true",
        help="Opt-in Wave-25 zero-train-cost causal 3-tier tiny-object (0 < a0 < 1%%) ROI-Zoom-v3",
    )
    p.add_argument(
        "--eval-pad16",
        action="store_true",
        help="Opt-in Wave-25 M-PAD16-1 right/bottom mult-of-16 padding & logit crop at inference",
    )
    p.add_argument(
        "--sequential-offload",
        action="store_true",
        help="Keep ensemble models on CPU and load one at a time onto GPU (1x model VRAM)",
    )
    p.add_argument("--chunk-t", type=int, default=16)
    p.add_argument("--prefer-raw", action="store_true", help="Prefer raw `model` weights over `ema_model`")
    p.add_argument("--out-json", type=str, default=None, help="Atomic output JSON report path")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if (not args.all_5ds) and (not args.manifest):
        raise ValueError("Specify either --manifest <path> or --all-5ds")

    n = len(args.ckpts)
    if args.archs is not None and len(args.archs) != n:
        raise ValueError(f"--archs length ({len(args.archs)}) != --ckpts length ({n})")
    if args.weights is not None and len(args.weights) != n:
        raise ValueError(f"--weights length ({len(args.weights)}) != --ckpts length ({n})")
    if args.ref_hws is not None and len(args.ref_hws) != n:
        raise ValueError(f"--ref-hws length ({len(args.ref_hws)}) != --ckpts length ({n})")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        amp_dtype: Optional[torch.dtype] = torch.bfloat16
        if distributed:
            dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
        amp_dtype = None
        if distributed:
            dist.init_process_group("gloo")

    rank = dist.get_rank() if distributed else 0

    try:
        specs: List[EnsembleMemberSpec] = []
        for i, ck_path in enumerate(args.ckpts):
            specs.append(
                EnsembleMemberSpec(
                    ckpt_path=str(ck_path),
                    arch=(None if args.archs is None else args.archs[i]),
                    weight=(1.0 if args.weights is None else float(args.weights[i])),
                    ref_hw=(None if args.ref_hws is None else _parse_hw_token(args.ref_hws[i])),
                    prefer_ema=(not bool(args.prefer_raw)),
                )
            )

        models: List[nn.Module] = []
        member_infos: List[Dict[str, Any]] = []
        for spec in specs:
            mod, info = load_ensemble_member(
                spec=spec,
                device=device,
                fft_backend=str(args.fft_backend),
                sequential_offload=bool(args.sequential_offload),
            )
            models.append(mod)
            member_infos.append(info)

        norm_weights = _normalize_member_weights(n, [s.weight for s in specs])
        win_sizes = [int(info["window_t"]) for info in member_infos]
        for info, nw in zip(member_infos, norm_weights):
            info["norm_weight"] = round(nw, 6)

        if rank == 0:
            desc = " + ".join(
                f"{m['arch']}(w={m['norm_weight']:.2f},ref={m['ref_hw'][0]}x{m['ref_hw'][1]})"
                for m in member_infos
            )
            print(
                f"[ensemble_eval] M={n} ({desc}) hflip={bool(args.eval_tta_hflip)} "
                f"hmm={bool(args.eval_hmm_bayes)} offload={bool(args.sequential_offload)} "
                f"world_size={world_size} device={device}",
                flush=True,
            )

        datasets: Dict[str, Tuple[str, str]]
        if args.all_5ds:
            datasets = dict(STANDARD_5DS_MANIFESTS)
        else:
            ds_name = Path(args.manifest).stem
            datasets = {ds_name: (str(args.manifest), str(args.data_root))}

        results: Dict[str, Dict[str, Any]] = {}
        for ds_key, (mpath, droot) in datasets.items():
            res = evaluate_ensemble_manifest(
                models=models,
                manifest_path=mpath,
                data_root=droot,
                device=device,
                amp_dtype=amp_dtype,
                weights=norm_weights,
                window_sizes=win_sizes,
                max_short_side=args.max_short_side,
                max_long_side=args.max_long_side,
                max_videos=args.max_videos,
                distributed=distributed,
                eval_tta_hflip=bool(args.eval_tta_hflip),
                eval_hmm_bayes=bool(args.eval_hmm_bayes),
                hmm_mode=str(args.hmm_mode),
                hmm_stay_prob=float(args.hmm_stay_prob),
                hmm_gamma=float(args.hmm_gamma),
                hmm_presence_topk=int(args.hmm_presence_topk),
                hmm_thresh=float(args.hmm_thresh),
                hmm_use_learned_occ=bool(args.hmm_use_learned_occ),
                eval_roi_zoom_v3=bool(args.eval_roi_zoom_v3),
                eval_pad16=bool(args.eval_pad16),
                sequential_offload=bool(args.sequential_offload),
                chunk_t=int(args.chunk_t),
            )
            results[ds_key] = res["summary"]
            if rank == 0:
                s = res["summary"]
                print(
                    f"[ensemble_eval] {ds_key}: J&F={s['JF_mean'] * 100:.2f}% "
                    f"(J={s['J_mean'] * 100:.2f}%, F={s['F_mean'] * 100:.2f}%, "
                    f"flk={s['flicker_abs_err']:.4f}, fps={s['eval_fps']:.1f})",
                    flush=True,
                )

        if rank == 0:
            payload: Dict[str, Any] = {
                "members": member_infos,
                "eval_tta_hflip": bool(args.eval_tta_hflip),
                "eval_hmm_bayes": bool(args.eval_hmm_bayes),
                "hmm_mode": str(args.hmm_mode),
                "hmm_use_learned_occ": bool(args.hmm_use_learned_occ),
                "eval_roi_zoom_v3": bool(args.eval_roi_zoom_v3),
                "eval_pad16": bool(args.eval_pad16),
                "sequential_offload": bool(args.sequential_offload),
                "results": results,
            }
            if all(k in results for k in ("davis17", "mose_dev", "ytvos19_dev")):
                m3 = (
                    results["davis17"]["JF_mean"]
                    + results["mose_dev"]["JF_mean"]
                    + results["ytvos19_dev"]["JF_mean"]
                ) / 3.0
                payload["mean_3std"] = round(float(m3), 6)
            if len(results) == 5:
                m5 = sum(v["JF_mean"] for v in results.values()) / 5.0
                payload["mean_5ds"] = round(float(m5), 6)
                print(
                    f"[ensemble_eval] DONE: 5-ds={payload['mean_5ds'] * 100:.2f}% "
                    f"3-std={payload.get('mean_3std', 0.0) * 100:.2f}%",
                    flush=True,
                )
            if args.out_json:
                _write_json_atomic(Path(args.out_json), payload)
                print(f"[ensemble_eval] saved={args.out_json}", flush=True)
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
