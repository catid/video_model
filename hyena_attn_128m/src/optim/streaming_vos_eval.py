"""Model-agnostic full-video streaming VOS evaluator with long-horizon and reappearance metrics.

Exportable core (``video_model.git/hyena_attn_128m/eval/``). This module has **no** ``src.*`` imports. Any model
plugs in by implementing :class:`StreamingVOSModel`, any dataset by yielding :class:`NativeVideo` records.

Standard metrics (J, F, J&F, recall/decay, flicker) come from the same
``evaluate_video_predictions`` / ``aggregate_dataset_metrics`` implementation the training-time evaluator uses
(``edge_video`` ``src.metrics.vos_metrics``), with the same frame protocol:
* DAVIS-2017 excludes the last frame;
* MOSE / YTVOS / AutoLabel evaluate ``first+1 .. T``.
Given identical per-frame label maps, the numbers are therefore identical.

Extended metrics, per object, using GT presence (``(gt == oid).any()``) on evaluated frames ``t > first``:

* ``JF_reappear@N``: mean J&F over the first ``N`` frames after every GT absent→present transition. Each
  ``(object, event)`` gets equal weight.
* ``absent_fp_rate``: fraction of GT-absent evaluated frames where the prediction covers at least
  ``absent_area_frac`` of the image. Frame-weighted over the dataset.
* ``JF_by_age``: J&F binned by age (frames since the object's prompt). The per-object bin mean is averaged over
  objects.
* ``decay_slope_per_100f``: least-squares slope of per-frame J&F vs age (pooled), times 100.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCHEMA = "streaming_vos_eval_v1"
OUTPUT_KINDS = ("logits_with_bg", "probs_with_bg", "obj_logits")
DEFAULT_AGE_BINS: Tuple[Tuple[int, Optional[int]], ...] = ((1, 25), (26, 50), (51, 100), (101, 200), (201, None))
DEFAULT_REAPPEAR_WINDOWS: Tuple[int, ...] = (1, 5, 10)


# ----------------------------------------------------------------------------------------------
# Protocols
# ----------------------------------------------------------------------------------------------
class StreamingVOSModel(Protocol):
    """Causal frame-by-frame semi-supervised VOS model.

    ``output_kind`` describes what ``step_frame`` returns:
    * ``logits_with_bg``: ``[K+1, h, w]`` multi-class logits, channel 0 = background
    * ``probs_with_bg``: ``[K+1, h, w]`` probabilities, channel 0 = background
    * ``obj_logits``: ``[K, h, w]`` per-object FG-vs-BG log-odds (background is treated as logit 0)
    ``(h, w)`` may be any resolution; the evaluator upsamples bilinearly to native resolution.
    """

    output_kind: str

    def init_state(self, num_objects: int, height: int, width: int) -> Any: ...

    def step_frame(
        self,
        rgb: Any,                                # native-resolution frame (PIL.Image RGB or uint8 [H, W, 3])
        prompt_masks: Optional[np.ndarray],      # [K, H, W] bool; only slots in ``prompt_slots`` are meaningful
        prompt_slots: Sequence[int],             # object slots prompted on THIS frame (may be empty)
        state: Any,
    ) -> Tuple[torch.Tensor, Any]: ...


@dataclass
class NativeVideo:
    """One evaluation video at native resolution."""

    uid: str
    dataset: str
    frames: Sequence[Any]                        # T native frames (PIL RGB or uint8 HxWx3)
    gt_masks: np.ndarray                         # [T, H, W] uint8 label map (0 = bg, 255 = void)
    object_ids: List[int]
    object_first_frame_idx: Dict[int, int]
    meta: Dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------
# Decoding
# ----------------------------------------------------------------------------------------------
def decode_frame_output(out: torch.Tensor, output_kind: str, orig_hw: Tuple[int, int]) -> np.ndarray:
    """Decode one frame's output into ``uint8`` slot indices ``[H, W]`` (0 = bg, k = slot k-1).

    Matches the training-time ``_decode_tensor_to_slots``: FP32 bilinear upsampling
    (``align_corners=False``) to native resolution, then argmax over channels.
    """
    if output_kind not in OUTPUT_KINDS:
        raise ValueError(f"output_kind must be one of {OUTPUT_KINDS}, got {output_kind!r}")
    x = out
    if x.ndim != 3:
        raise ValueError(f"step_frame output must be [C, h, w], got {tuple(x.shape)}")
    if output_kind == "obj_logits":
        x = torch.cat([torch.zeros_like(x[:1]), x], dim=0)
    oh, ow = int(orig_hw[0]), int(orig_hw[1])
    if (int(x.shape[-2]), int(x.shape[-1])) != (oh, ow):
        up = F.interpolate(x.unsqueeze(0).float(), size=(oh, ow), mode="bilinear", align_corners=False)
        return up.argmax(dim=1)[0].to(dtype=torch.uint8).cpu().numpy()
    return x.unsqueeze(0).float().argmax(dim=1)[0].to(dtype=torch.uint8).cpu().numpy()


class HFlipTTAStreamingModel:
    """Generic streaming H-flip TTA wrapper around any ``StreamingVOSModel``.

    Runs the base model on the original frame and on a horizontally flipped copy, with two independent states.
    The flipped output is flipped back and the per-pixel softmax probabilities of the two views are averaged
    (``0.5 * (softmax(a) + softmax(b'))``), as in the training-time ``combine_hflip_tta_probs``. The base model
    must return ``logits_with_bg`` or ``obj_logits``.
    """

    output_kind = "probs_with_bg"

    def __init__(self, base: StreamingVOSModel) -> None:
        if base.output_kind not in ("logits_with_bg", "obj_logits"):
            raise ValueError(f"HFlipTTA requires logits output, got {base.output_kind!r}")
        self.base = base

    def init_state(self, num_objects: int, height: int, width: int) -> Any:
        return (self.base.init_state(num_objects, height, width), self.base.init_state(num_objects, height, width))

    @staticmethod
    def _flip_rgb(rgb: Any) -> Any:
        if hasattr(rgb, "transpose") and hasattr(rgb, "size") and not isinstance(rgb, np.ndarray):
            from PIL import Image  # local import: PIL optional for ndarray inputs

            return rgb.transpose(Image.FLIP_LEFT_RIGHT)
        return np.ascontiguousarray(np.asarray(rgb)[:, ::-1])

    def _to_logits_with_bg(self, x: torch.Tensor) -> torch.Tensor:
        if self.base.output_kind == "obj_logits":
            return torch.cat([torch.zeros_like(x[:1]), x], dim=0)
        return x

    @staticmethod
    def _rgb_hw(rgb: Any) -> Tuple[int, int]:
        if hasattr(rgb, "height") and hasattr(rgb, "width") and not isinstance(rgb, np.ndarray):
            return (int(rgb.height), int(rgb.width))
        arr = np.asarray(rgb)
        return (int(arr.shape[0]), int(arr.shape[1]))

    def step_frame(self, rgb, prompt_masks, prompt_slots, state):
        s_a, s_b = state
        a, s_a = self.base.step_frame(rgb, prompt_masks, prompt_slots, s_a)
        pm_flip = None if prompt_masks is None else np.ascontiguousarray(prompt_masks[..., ::-1])
        b, s_b = self.base.step_frame(self._flip_rgb(rgb), pm_flip, prompt_slots, s_b)
        a = self._to_logits_with_bg(a).float()
        b = torch.flip(self._to_logits_with_bg(b).float(), dims=(-1,))
        # `128M-P1-09` fix: resize logits to native resolution BEFORE softmax so H-flip TTA
        # matches single-pass raw decoding and `eval_utils.decode_hflip_tta_streaming` bit-for-bit.
        oh, ow = self._rgb_hw(rgb)
        if (int(a.shape[-2]), int(a.shape[-1])) != (oh, ow):
            a = F.interpolate(a.unsqueeze(0), size=(oh, ow), mode="bilinear", align_corners=False)[0]
        if (int(b.shape[-2]), int(b.shape[-1])) != (oh, ow):
            b = F.interpolate(b.unsqueeze(0), size=(oh, ow), mode="bilinear", align_corners=False)[0]
        p = 0.5 * (F.softmax(a, dim=0) + F.softmax(b, dim=0))
        return p, (s_a, s_b)


def pad_to_mult16_hw(height: int, width: int) -> Tuple[int, int, int, int]:
    """Return `(run_h, run_w, pad_h, pad_w)` right/bottom-padding `(height, width)` to mult-of-16 (`M-PAD16-1`)."""
    h, w = int(height), int(width)
    pad_h = (16 - (h % 16)) % 16
    pad_w = (16 - (w % 16)) % 16
    return h + pad_h, w + pad_w, pad_h, pad_w


class Pad16StreamingModel:
    """Opt-in ``M-PAD16-1`` right/bottom mult-of-16 padding wrapper for native-resolution ``StreamingVOSModel``s.

    Right/bottom-pads RGB inputs with ImageNet-mean `(124, 116, 104)` (~`0.0` normalized) and binary
    prompt masks with `False` to `(ceil(H/16)*16, ceil(W/16)*16)` before calling `base.step_frame`, then
    crops returned logits/probs back to the unpadded region (exact `[:H, :W]` at native resolution or
    proportional crop if `base` internally resizes).

    Note (`W25-CARBON-D1` / `W25-DISTILL-1`):
    - Must be placed INSIDE `HFlipTTAStreamingModel` (`HFlipTTAStreamingModel(Pad16StreamingModel(base))`),
      never outside, so horizontal flip happens BEFORE right-padding.
    - Adapters with built-in `eval_pad16` (e.g. `DistillVOSStreamingAdapter`) must use `eval_pad16=True`
      directly so padding runs AFTER `infer_hw` resizing.
    """

    def __init__(self, base: StreamingVOSModel) -> None:
        if isinstance(base, HFlipTTAStreamingModel):
            raise ValueError(
                "Pad16StreamingModel must wrap the base model INSIDE HFlipTTAStreamingModel "
                "(use HFlipTTAStreamingModel(Pad16StreamingModel(base))) so H-flip happens before right-padding."
            )
        if hasattr(base, "eval_pad16"):
            raise ValueError(
                f"{type(base).__name__} supports native `eval_pad16=True` after infer_hw resizing; "
                "pass `eval_pad16=True` directly instead of wrapping with Pad16StreamingModel."
            )
        self.base = base
        self.output_kind = base.output_kind

    def init_state(self, num_objects: int, height: int, width: int) -> Any:
        run_h, run_w, pad_h, pad_w = pad_to_mult16_hw(height, width)
        return {
            "base": self.base.init_state(num_objects, run_h, run_w),
            "orig_hw": (int(height), int(width)),
            "run_hw": (run_h, run_w),
            "pad_hw": (pad_h, pad_w),
        }

    def step_frame(self, rgb, prompt_masks, prompt_slots, state):
        orig_h, orig_w = state["orig_hw"]
        run_h, run_w = state["run_hw"]
        pad_h, pad_w = state["pad_hw"]
        if pad_h > 0 or pad_w > 0:
            arr = np.asarray(rgb, dtype=np.uint8)
            rgb_in: Any = np.empty((run_h, run_w, arr.shape[2]), dtype=np.uint8)
            if arr.shape[2] == 3:
                rgb_in[..., 0] = 124
                rgb_in[..., 1] = 116
                rgb_in[..., 2] = 104
            else:
                rgb_in.fill(0)
            rgb_in[:orig_h, :orig_w] = arr
            pm_in = (
                None
                if prompt_masks is None
                else np.pad(
                    np.asarray(prompt_masks, dtype=bool),
                    ((0, 0), (0, pad_h), (0, pad_w)),
                    mode="constant",
                    constant_values=False,
                )
            )
        else:
            rgb_in = rgb
            pm_in = prompt_masks
        out, base_st = self.base.step_frame(rgb_in, pm_in, prompt_slots, state["base"])
        if pad_h > 0 or pad_w > 0:
            oh_out, ow_out = int(out.shape[-2]), int(out.shape[-1])
            if (oh_out, ow_out) == (run_h, run_w):
                out = out[..., :orig_h, :orig_w]
            elif (oh_out, ow_out) != (orig_h, orig_w):
                crop_h = max(1, min(oh_out, int(round(float(oh_out) * float(orig_h) / float(run_h)))))
                crop_w = max(1, min(ow_out, int(round(float(ow_out) * float(orig_w) / float(run_w)))))
                out = out[..., :crop_h, :crop_w]
        new_st = dict(state)
        new_st["base"] = base_st
        return out, new_st


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
@dataclass
class MetricFns:
    """Pluggable metric backend (defaults to edge_video's exact DAVIS-2017 implementation)."""

    evaluate_video: Callable[..., Any]
    aggregate: Callable[..., Any]
    jaccard: Callable[[np.ndarray, np.ndarray], float]
    contour_f: Callable[..., float]
    sequence_jf_gpu: Optional[Callable[..., Any]] = None


EDGE_VIDEO_METRICS_PATH = Path(
    os.environ.get("VOS_METRICS_PATH", "/home/catid/edge_video/src/metrics/vos_metrics.py")
)


def _load_metrics_module() -> Any:
    """Resolve the exact DAVIS-2017 metric module.

    Order: a vendored sibling ``vos_metrics.py`` (export bundle), then ``src.metrics.vos_metrics``, then the
    edge_video file path (``$VOS_METRICS_PATH``). The training-time evaluator loads the same edge_video file.
    """
    import importlib.util

    sibling = Path(__file__).with_name("vos_metrics.py")
    for cand in (sibling, None, EDGE_VIDEO_METRICS_PATH):
        if cand is None:
            try:
                import src.metrics.vos_metrics as vm  # type: ignore

                return vm
            except Exception:
                continue
        if cand.is_file():
            spec = importlib.util.spec_from_file_location(f"_svos_metrics_{abs(hash(str(cand)))}", cand)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("could not locate vos_metrics.py (set VOS_METRICS_PATH)")


def default_metric_fns() -> MetricFns:
    """Exact DAVIS-2017 metric backend (same implementation as the training-time evaluator)."""
    vm = _load_metrics_module()

    return MetricFns(
        evaluate_video=vm.evaluate_video_predictions,
        aggregate=vm.aggregate_dataset_metrics,
        jaccard=vm.compute_jaccard_j,
        contour_f=vm.compute_contour_f,
        sequence_jf_gpu=getattr(vm, "_compute_sequence_j_f_gpu", None),
    )


def per_frame_jf(gt_bin: np.ndarray, pred_bin: np.ndarray, fns: MetricFns, bound_th: float = 0.008) -> np.ndarray:
    """``[N]`` per-frame 0.5*(J+F) for boolean ``[N, H, W]`` stacks (DAVIS conventions: empty/empty -> 1.0).

    Uses the exact GPU sequence path when CUDA is available (same numbers as the standard J&F), else CPU.
    """
    n = int(gt_bin.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if fns.sequence_jf_gpu is not None and torch.cuda.is_available():
        j_s, f_s, _ = fns.sequence_jf_gpu(gt_bin, pred_bin, bound_th=bound_th)
        return 0.5 * (np.asarray(j_s, dtype=np.float64) + np.asarray(f_s, dtype=np.float64))
    out = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        j = float(fns.jaccard(gt_bin[i], pred_bin[i]))
        try:
            f = float(fns.contour_f(gt_bin[i], pred_bin[i], bound_th=bound_th, use_cuda=False))
        except TypeError:  # pragma: no cover - alternate signature
            f = float(fns.contour_f(gt_bin[i], pred_bin[i], bound_th=bound_th))
        out[i] = 0.5 * (j + f)
    return out


def compute_extended_object_metrics(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    object_ids: Sequence[int],
    object_first_frame_idx: Mapping[int, int],
    *,
    exclude_last_frame: bool,
    fns: MetricFns,
    reappear_windows: Sequence[int] = DEFAULT_REAPPEAR_WINDOWS,
    absent_area_frac: float = 0.001,
    age_bins: Sequence[Tuple[int, Optional[int]]] = DEFAULT_AGE_BINS,
    bound_th: float = 0.008,
) -> List[Dict[str, Any]]:
    """Per-object reappearance / absence false-positive / age-binned J&F statistics (same frame range as J&F)."""
    t_len = int(gt_masks.shape[0])
    hw = float(gt_masks.shape[1] * gt_masks.shape[2])
    end_t = t_len - 1 if (exclude_last_frame and t_len > 2) else t_len
    rows: List[Dict[str, Any]] = []
    for oid in object_ids:
        o = int(oid)
        first = int(object_first_frame_idx.get(o, object_first_frame_idx.get(str(o), 0)))  # type: ignore[arg-type]
        start_t = first + 1
        if start_t >= end_t:
            continue
        gt_slice = gt_masks[start_t:end_t]
        gt_bin = gt_slice == o
        valid_pix = gt_slice != 255
        pred_bin = pred_masks[start_t:end_t] == o
        jf = per_frame_jf(gt_bin, pred_bin, fns, bound_th=bound_th)
        present = gt_bin.reshape(gt_bin.shape[0], -1).any(axis=1)
        # `W23-EVAL-1` fix: exclude `gt == 255` void/ignore pixels from absent-frame FP area
        pred_bin_valid = pred_bin & valid_pix
        valid_area = valid_pix.reshape(valid_pix.shape[0], -1).sum(axis=1).astype(np.float64)
        pred_area = (
            pred_bin_valid.reshape(pred_bin_valid.shape[0], -1).sum(axis=1).astype(np.float64)
            / np.maximum(valid_area, 1.0)
        )
        ages = np.arange(start_t, end_t, dtype=np.int64) - first
        # absent -> present transitions (the object was present on its prompt frame by construction)
        prev_present = np.concatenate([[True], present[:-1]])
        events = np.nonzero(present & ~prev_present)[0]
        reappear: Dict[str, List[float]] = {f"JF_reappear@{n}": [] for n in reappear_windows}
        t_lim = int(jf.shape[0])
        for e in events.tolist():
            # `W23-EVAL-1` fix: restrict reappearance window to contiguous present frames from `e`
            # so subsequent absent frames (DAVIS empty/empty == 1.0) never inflate reacquisition scores.
            tail_abs = np.nonzero(~present[e:])[0]
            run_end = e + int(tail_abs[0]) if tail_abs.size > 0 else t_lim
            for n in reappear_windows:
                seg = jf[e : min(e + int(n), run_end)]
                if seg.size:
                    reappear[f"JF_reappear@{n}"].append(float(seg.mean()))
        absent = (~present) & (valid_area > 0)
        n_absent = int(absent.sum())
        n_absent_fp = int((absent & (pred_area >= float(absent_area_frac))).sum())
        bins: Dict[str, Optional[float]] = {}
        bin_counts: Dict[str, int] = {}
        for lo, hi in age_bins:
            key = f"{lo}-{hi if hi is not None else 'inf'}"
            m = (ages >= lo) & ((ages <= hi) if hi is not None else True)
            bin_counts[key] = int(m.sum())
            bins[key] = float(jf[m].mean()) if m.any() else None
        rows.append(
            {
                "object_id": o,
                "num_eval_frames": int(jf.shape[0]),
                "num_reappear_events": int(events.size),
                "reappear_scores": reappear,
                "num_absent_frames": n_absent,
                "num_absent_fp_frames": n_absent_fp,
                "jf_by_age": bins,
                "jf_by_age_counts": bin_counts,
                "_ages": ages,
                "_jf": jf,
            }
        )
    return rows


def aggregate_extended_metrics(rows: Sequence[Mapping[str, Any]],
                               reappear_windows: Sequence[int] = DEFAULT_REAPPEAR_WINDOWS) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    n_events = int(sum(int(r["num_reappear_events"]) for r in rows))
    out["num_reappear_events"] = n_events
    out["num_reappearing_objects"] = int(sum(1 for r in rows if int(r["num_reappear_events"]) > 0))
    for n in reappear_windows:
        key = f"JF_reappear@{n}"
        vals = [v for r in rows for v in r["reappear_scores"].get(key, [])]
        out[key] = float(np.mean(vals)) if vals else None
    tot_abs = int(sum(int(r["num_absent_frames"]) for r in rows))
    tot_fp = int(sum(int(r["num_absent_fp_frames"]) for r in rows))
    out["num_absent_frames"] = tot_abs
    out["absent_fp_rate"] = (float(tot_fp) / float(tot_abs)) if tot_abs > 0 else None
    by_age: Dict[str, Optional[float]] = {}
    by_age_objects: Dict[str, int] = {}
    keys = list(rows[0]["jf_by_age"].keys()) if rows else []
    for k in keys:
        vals = [r["jf_by_age"][k] for r in rows if r["jf_by_age"].get(k) is not None]
        by_age[k] = float(np.mean(vals)) if vals else None
        by_age_objects[k] = len(vals)
    out["JF_by_age"] = by_age
    out["JF_by_age_num_objects"] = by_age_objects
    if rows:
        ages = np.concatenate([np.asarray(r["_ages"], dtype=np.float64) for r in rows])
        jfs = np.concatenate([np.asarray(r["_jf"], dtype=np.float64) for r in rows])
        if ages.size >= 2 and float(np.var(ages)) > 0.0:
            slope = float(np.polyfit(ages, jfs, 1)[0])
            out["decay_slope_per_100f"] = slope * 100.0
        else:
            out["decay_slope_per_100f"] = None
    else:
        out["decay_slope_per_100f"] = None
    return out


# ----------------------------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def predict_native_video(model: StreamingVOSModel, video: NativeVideo) -> np.ndarray:
    """Stream one video through ``model``; return predicted label map ``[T, H, W]`` (object ids)."""
    t_len = len(video.frames)
    h, w = int(video.gt_masks.shape[1]), int(video.gt_masks.shape[2])
    k = len(video.object_ids)
    state = model.init_state(k, h, w)
    pred = np.zeros((t_len, h, w), dtype=np.uint8)
    for t in range(t_len):
        slots = [
            s for s, oid in enumerate(video.object_ids)
            if int(video.object_first_frame_idx.get(int(oid), video.object_first_frame_idx.get(str(oid), 0))) == t
        ]
        pm: Optional[np.ndarray] = None
        if slots:
            pm = np.zeros((k, h, w), dtype=bool)
            for s in slots:
                pm[s] = video.gt_masks[t] == int(video.object_ids[s])
        out, state = model.step_frame(video.frames[t], pm, slots, state)
        slot_map = decode_frame_output(out, model.output_kind, (h, w))
        lab = np.zeros((h, w), dtype=np.uint8)
        for s, oid in enumerate(video.object_ids):
            lab[slot_map == (s + 1)] = int(oid)
        pred[t] = lab
    return pred


def evaluate_streaming_videos(
    model: StreamingVOSModel,
    videos: Iterable[NativeVideo],
    *,
    name: str = "dataset",
    extended: bool = True,
    reappear_windows: Sequence[int] = DEFAULT_REAPPEAR_WINDOWS,
    absent_area_frac: float = 0.001,
    age_bins: Sequence[Tuple[int, Optional[int]]] = DEFAULT_AGE_BINS,
    exclude_last_frame_datasets: Sequence[str] = ("davis17",),
    metric_fns: Optional[MetricFns] = None,
    sync_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Evaluate a stream of native videos; returns ``{summary, extended, per_object}``."""
    fns = metric_fns if metric_fns is not None else default_metric_fns()
    eval_fn, agg_fn = fns.evaluate_video, fns.aggregate
    per_obj: List[Dict[str, Any]] = []
    ext_rows: List[Dict[str, Any]] = []
    total_frames = 0
    num_videos = 0
    t0 = time.perf_counter()
    for video in videos:
        num_videos += 1
        if not video.object_ids:
            continue
        pred = predict_native_video(model, video)
        if sync_fn is not None:
            sync_fn()
        exclude_last = str(video.dataset) in set(exclude_last_frame_datasets)
        res = eval_fn(
            gt_masks=video.gt_masks,
            pred_masks=pred,
            object_ids=video.object_ids,
            object_first_frame_idx=video.object_first_frame_idx,
            exclude_last_frame=exclude_last,
            video_uid=video.uid,
        )
        per_obj.extend(res)
        if extended:
            rows = compute_extended_object_metrics(
                video.gt_masks, pred, video.object_ids, video.object_first_frame_idx,
                exclude_last_frame=exclude_last, fns=fns,
                reappear_windows=reappear_windows, absent_area_frac=absent_area_frac, age_bins=age_bins,
            )
            for r in rows:
                r["video_uid"] = video.uid
            ext_rows.extend(rows)
        total_frames += len(video.frames)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    summary = dict(agg_fn(per_obj))
    summary.update({
        "name": name,
        "num_videos": int(num_videos),
        "total_frames": int(total_frames),
        "eval_seconds": round(elapsed, 3),
        "eval_fps": round(total_frames / elapsed, 2),
    })
    out: Dict[str, Any] = {"schema": SCHEMA, "summary": summary, "per_object": per_obj}
    if extended:
        out["extended"] = aggregate_extended_metrics(ext_rows, reappear_windows)
        out["extended_per_object"] = [
            {k: v for k, v in r.items() if not k.startswith("_")} for r in ext_rows
        ]
    return out


def write_json_atomic(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
