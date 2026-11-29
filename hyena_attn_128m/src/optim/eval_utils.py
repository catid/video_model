"""LPT-sharded, uncompiled GPU VOS evaluation & Parallel Multi-EMA scoring utilities.

Reuses the verified 0-pixel-diff GPU `F.conv2d` contour-F and Jaccard metrics from
`/home/catid/edge_video/src/metrics/vos_metrics.py`, and loads validation videos via
`/home/catid/distill_vos/src/data/` (falling back cleanly to `/home/catid/edge_video/src/data/`
if `distill_vos/src/data` is not yet present).
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from src.optim.ema import MultiEMATracker

EDGE_VIDEO_SRC = Path("/home/catid/edge_video/src")


def _load_module_from_path(module_name: str, file_path: Path):
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def get_vos_metrics_funcs():
    """Return `(evaluate_video_predictions, aggregate_dataset_metrics)` from verified VOS metrics."""
    try:
        from src.metrics import aggregate_dataset_metrics, evaluate_video_predictions  # type: ignore

        return evaluate_video_predictions, aggregate_dataset_metrics
    except Exception:
        mod = _load_module_from_path(
            "_edge_video_vos_metrics", EDGE_VIDEO_SRC / "metrics" / "vos_metrics.py"
        )
        return mod.evaluate_video_predictions, mod.aggregate_dataset_metrics


def get_vos_dataset_classes():
    """Return `(VOSTrainClipDataset, VOSValVideoDataset)` preferring `distill_vos/src/data`."""
    try:
        from src.data import VOSTrainClipDataset, VOSValVideoDataset  # type: ignore

        return VOSTrainClipDataset, VOSValVideoDataset
    except Exception:
        mod = _load_module_from_path(
            "_edge_video_vos_dataset", EDGE_VIDEO_SRC / "data" / "vos_dataset.py"
        )
        return mod.VOSTrainClipDataset, mod.VOSValVideoDataset


def assign_videos_lpt(
    videos: Sequence[Mapping[str, Any]],
    world_size: int,
) -> List[List[int]]:
    """Deterministic greedy min-load LPT sharding across DDP ranks by descending `T * K`."""
    if world_size <= 1:
        return [list(range(len(videos)))]

    weighted: List[Tuple[int, int]] = []
    for idx, v in enumerate(videos):
        n_frames = max(int(v.get("num_frames", len(v.get("frames", [])))), 1)
        n_objs = max(int(v.get("num_objects", len(v.get("object_ids", [])))), 1)
        weighted.append((n_frames * n_objs, idx))
    weighted.sort(key=lambda item: (-item[0], item[1]))

    rank_bins: List[List[int]] = [[] for _ in range(world_size)]
    rank_loads = [0] * world_size
    for load, idx in weighted:
        target_rank = min(range(world_size), key=lambda r: (rank_loads[r], r))
        rank_bins[target_rank].append(idx)
        rank_loads[target_rank] += load
    return rank_bins


def _infer_video_items(
    model: nn.Module,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    window_size: int,
    evaluate_video_predictions,
) -> Tuple[List[Dict[str, Any]], int]:
    """Run uncompiled `model.predict_video` over a sequence of preloaded or loaded video items."""
    local_obj_results: List[Dict[str, Any]] = []
    local_frames = 0
    use_amp = (device.type == "cuda") and (amp_dtype is not None)
    eager_ctx = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else nullcontext()
    )

    with eager_ctx:
        for item in items:
            frames = item["frames"].unsqueeze(0).to(device=device, non_blocking=True)
            prompt_masks = item["prompt_masks"].unsqueeze(0).to(device=device, non_blocking=True)
            has_prompt = item["has_prompt"].unsqueeze(0).to(device=device, non_blocking=True)
            object_ids: List[int] = item["object_ids"]
            k = len(object_ids)
            if k == 0:
                continue
            valid_objects = torch.ones((1, k), dtype=torch.bool, device=device)
            orig_h, orig_w = item["orig_hw"]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model.predict_video(
                    frames=frames,
                    prompt_masks=prompt_masks,
                    has_prompt=has_prompt,
                    valid_objects=valid_objects,
                    window_size=window_size,
                )  # [1, T, K+1, Hin, Win]
            clear_fn = getattr(model, "clear_static_filter_cache", None)
            if callable(clear_fn):
                # Free per-resolution cached FFT filters after each video so 200-vid YTVOS eval bounds VRAM
                clear_fn()

            logits_t = logits[0].float()
            t_len = int(logits_t.shape[0])
            if (logits_t.shape[-2], logits_t.shape[-1]) != (orig_h, orig_w):
                # Upsample frame-by-frame to cap peak VRAM on long high-res MOSE clips
                pred_slots_list = []
                for t_i in range(t_len):
                    up = F.interpolate(
                        logits_t[t_i : t_i + 1],
                        size=(orig_h, orig_w),
                        mode="bilinear",
                        align_corners=False,
                    )
                    pred_slots_list.append(up.argmax(dim=1)[0].to(dtype=torch.uint8).cpu().numpy())
                pred_slots = np.stack(pred_slots_list, axis=0)
            else:
                pred_slots = logits_t.argmax(dim=1).to(dtype=torch.uint8).cpu().numpy()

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


def _gather_and_summarize(
    local_obj_results: List[Dict[str, Any]],
    local_frames: int,
    num_videos: int,
    elapsed_s: float,
    manifest_path: str | Path,
    distributed: bool,
    aggregate_dataset_metrics,
) -> Dict[str, Any]:
    if distributed and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        world_size = dist.get_world_size()
        gathered_results: List[List[Dict[str, Any]]] = [None] * world_size  # type: ignore[list-item]
        gathered_frames: List[int] = [0] * world_size
        dist.all_gather_object(gathered_results, local_obj_results)
        dist.all_gather_object(gathered_frames, local_frames)
        all_obj_results = [r for sub in gathered_results for r in sub]
        total_frames = sum(gathered_frames)
    else:
        all_obj_results = local_obj_results
        total_frames = local_frames

    summary = aggregate_dataset_metrics(all_obj_results)
    summary["num_videos"] = int(num_videos)
    summary["total_frames"] = int(total_frames)
    summary["eval_seconds"] = round(elapsed_s, 3)
    summary["eval_fps"] = round(float(total_frames) / max(elapsed_s, 1e-6), 2)
    summary["manifest"] = str(manifest_path)
    return {"summary": summary, "per_object": all_obj_results}


@contextmanager
def _preserve_training_caches(model: nn.Module) -> Iterator[None]:
    """Snapshot and restore training-shape grid/mask/RoPE caches across variable-res validation.

    During variable-resolution validation (e.g., 480x854 DAVIS-17 > 384x640 train),
    `SIRENPositionalEmbeddingND._maybe_extend_grid_cache` enlarges `grid_cache` and updates
    `L_cache_per_axis` in-place, while `st_blocks._BLOCK_CAUSAL_MASK_CACHE` (cap 12) and
    `_SPATIAL_ROPE_ANGLES_CACHE` (cap 32) can evict training-shape keys. Restoring the exact
    pre-validation cache tensors/dicts on exit guarantees 0 post-validation `torch.compile`
    recompilations and immediately frees validation-resolution GPU cache buffers.
    """
    saved_grids: List[Tuple[nn.Module, Optional[torch.Tensor], Any]] = []
    for mod in model.modules():
        if "grid_cache" in mod._buffers:
            saved_grids.append(
                (mod, mod._buffers["grid_cache"], getattr(mod, "L_cache_per_axis", None))
            )

    st_blocks_mod = sys.modules.get("src.models.st_blocks")
    saved_mask_cache = None
    saved_rope_cache = None
    if st_blocks_mod is not None:
        mc = getattr(st_blocks_mod, "_BLOCK_CAUSAL_MASK_CACHE", None)
        rc = getattr(st_blocks_mod, "_SPATIAL_ROPE_ANGLES_CACHE", None)
        if isinstance(mc, dict):
            saved_mask_cache = dict(mc)
        if isinstance(rc, dict):
            saved_rope_cache = dict(rc)

    try:
        yield
    finally:
        for mod, orig_buf, orig_l in saved_grids:
            mod._buffers["grid_cache"] = orig_buf
            if orig_l is not None:
                mod.L_cache_per_axis = orig_l
        if st_blocks_mod is not None:
            mc = getattr(st_blocks_mod, "_BLOCK_CAUSAL_MASK_CACHE", None)
            if isinstance(mc, dict) and saved_mask_cache is not None:
                mc.clear()
                mc.update(saved_mask_cache)
            rc = getattr(st_blocks_mod, "_SPATIAL_ROPE_ANGLES_CACHE", None)
            if isinstance(rc, dict) and saved_rope_cache is not None:
                rc.clear()
                rc.update(saved_rope_cache)


@torch.inference_mode()
def evaluate_manifest_distill(
    model: nn.Module,
    manifest_path: str | Path,
    data_root: str | Path = "/home/catid/edge_video_env/data",
    device: torch.device = torch.device("cuda"),
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
    infer_hw: Optional[Tuple[int, int]] = None,
    max_short_side: Optional[int] = 480,
    max_long_side: Optional[int] = 960,
    window_size: int = 8,
    max_videos: Optional[int] = None,
    distributed: bool = False,
) -> Dict[str, Any]:
    """Evaluate an UNCOMPILED VOS model across a manifest JSON with LPT DDP sharding."""
    evaluate_video_predictions, aggregate_dataset_metrics = get_vos_metrics_funcs()
    _, VOSValVideoDataset = get_vos_dataset_classes()

    was_training = model.training
    model.eval()
    enable_cache_fn = getattr(model, "enable_static_filter_cache", None)
    disable_cache_fn = getattr(model, "disable_static_filter_cache", None)

    with _preserve_training_caches(model):
        if callable(enable_cache_fn):
            enable_cache_fn()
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
                r_obj, r_fr = _infer_video_items(
                    model=model,
                    items=[ds[vid_idx]],
                    device=device,
                    amp_dtype=amp_dtype,
                    window_size=window_size,
                    evaluate_video_predictions=evaluate_video_predictions,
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
            if callable(disable_cache_fn):
                disable_cache_fn()
            if was_training:
                model.train()
    return res


@torch.inference_mode()
def evaluate_multi_ema_manifest(
    raw_model: nn.Module,
    ema_tracker: Optional[MultiEMATracker],
    manifest_path: str | Path,
    data_root: str | Path = "/home/catid/edge_video_env/data",
    device: torch.device = torch.device("cuda"),
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
    infer_hw: Optional[Tuple[int, int]] = None,
    max_short_side: Optional[int] = 480,
    max_long_side: Optional[int] = 960,
    window_size: int = 8,
    max_videos: Optional[int] = None,
    distributed: bool = False,
    include_raw: bool = True,
    preload_max_frames_per_rank: int = 2500,
) -> Dict[str, Any]:
    """Score `raw` + all parallel EMA shadows on one manifest (preloading small sets like DAVIS-17 once)."""
    evaluate_video_predictions, aggregate_dataset_metrics = get_vos_metrics_funcs()
    _, VOSValVideoDataset = get_vos_dataset_classes()

    was_training = raw_model.training
    raw_model.eval()
    enable_cache_fn = getattr(raw_model, "enable_static_filter_cache", None)
    disable_cache_fn = getattr(raw_model, "disable_static_filter_cache", None)

    with _preserve_training_caches(raw_model):
        if callable(enable_cache_fn):
            enable_cache_fn()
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
            est_frames = sum(int(ds.videos[i].get("num_frames", len(ds.videos[i].get("frames", [])))) for i in indices)

            variants: List[str] = []
            if include_raw:
                variants.append("raw")
            if ema_tracker is not None:
                variants.extend(ema_tracker.names)
            if not variants:
                variants = ["raw"]

            preloaded: Optional[List[Dict[str, Any]]] = None
            if len(variants) > 1 and est_frames <= preload_max_frames_per_rank:
                preloaded = [ds[vid_idx] for vid_idx in indices]

            results_by_variant: Dict[str, Dict[str, Any]] = {}
            best_name = variants[0]
            best_jf = -1.0

            for vname in variants:
                t0 = time.perf_counter()
                if vname == "raw" or ema_tracker is None:
                    if preloaded is not None:
                        local_res, local_fr = _infer_video_items(
                            raw_model, preloaded, device, amp_dtype, window_size, evaluate_video_predictions
                        )
                    else:
                        local_res, local_fr = [], 0
                        for vid_idx in indices:
                            r_o, r_f = _infer_video_items(
                                raw_model, [ds[vid_idx]], device, amp_dtype, window_size, evaluate_video_predictions
                            )
                            local_res.extend(r_o)
                            local_fr += r_f
                else:
                    with ema_tracker.apply_shadow(vname, raw_model):
                        if preloaded is not None:
                            local_res, local_fr = _infer_video_items(
                                raw_model, preloaded, device, amp_dtype, window_size, evaluate_video_predictions
                            )
                        else:
                            local_res, local_fr = [], 0
                            for vid_idx in indices:
                                r_o, r_f = _infer_video_items(
                                    raw_model, [ds[vid_idx]], device, amp_dtype, window_size, evaluate_video_predictions
                                )
                                local_res.extend(r_o)
                                local_fr += r_f

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_s = max(time.perf_counter() - t0, 1e-6)
                v_out = _gather_and_summarize(
                    local_obj_results=local_res,
                    local_frames=local_fr,
                    num_videos=len(ds),
                    elapsed_s=elapsed_s,
                    manifest_path=manifest_path,
                    distributed=distributed,
                    aggregate_dataset_metrics=aggregate_dataset_metrics,
                )
                v_sum = v_out["summary"]
                results_by_variant[vname] = v_sum
                jf = float(v_sum["JF_mean"])
                if jf > best_jf:
                    best_jf = jf
                    best_name = vname
        finally:
            if callable(disable_cache_fn):
                disable_cache_fn()
            if was_training:
                raw_model.train()

    return {
        "best_variant": best_name,
        "best_jf": best_jf,
        "best_summary": results_by_variant[best_name],
        "variants": results_by_variant,
    }
