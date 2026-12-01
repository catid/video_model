"""Repo-side adapters for the model-agnostic streaming evaluator (``src.optim.streaming_vos_eval``).

* ``DistillVOSStreamingAdapter`` wraps any of our ``BaseDistillVOS`` students (``init_streaming_state`` /
  ``streaming_step``). Per-frame preprocessing is copied exactly from ``VOSValVideoDataset``:
  - PIL bilinear RGB resize to ``infer_hw``
  - ImageNet normalization
  - nearest-neighbour prompt resize with a centroid fallback for tiny objects
  The model runs eagerly under the same autocast / ``static_filter_cache`` policy as ``evaluate_*_manifest``,
  so J&F matches the training-time evaluator exactly.
* ``DistillManifestVideoSource`` yields ``NativeVideo`` records at native resolution from any ``edge_vos_v1``
  manifest (file or zero-extraction ``ustar_tar``), with optional ``min_frames`` / uid subsets (e.g.
  ``mose_long100``).
* CLI: ``python -m src.optim.streaming_vos_adapters --ckpt best.ckpt --all-5ds --subset mose_long100 --out-json ...``
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.tar_vos_reader import load_tar_clip_rgb_and_masks
from src.data.vos_dataset import (
    VOSValVideoDataset,
    _normalize_rgb_clip,
    _read_mask_uint8,
    _read_rgb,
    resolve_frame_file,
)
from src.optim.streaming_vos_eval import (
    HFlipTTAStreamingModel,
    NativeVideo,
    evaluate_streaming_videos,
    pad_to_mult16_hw,
    write_json_atomic,
)

STANDARD_5DS: Dict[str, Tuple[str, str]] = {
    "davis17": ("/home/catid/edge_video_env/data/manifests/val_davis17.json", "/home/catid/edge_video_env/data"),
    "mose_dev": ("/home/catid/edge_video_env/data/manifests/val_mose_dev.json", "/home/catid/edge_video_env/data"),
    "ytvos19_dev": ("/home/catid/edge_video_env/data/manifests/val_ytvos19_dev.json", "/home/catid/edge_video_env/data"),
    "autolabel_val": ("/home/catid/distill_vos_env/data/manifests/val_autolabel.json", "/home/catid/distill_vos_env/data"),
    "autolabel_v2_val": ("/home/catid/distill_vos_env/data/manifests/val_autolabel_v2.json", "/home/catid/distill_vos_env/data"),
}
UNSEEN_PRESETS: Dict[str, Tuple[str, str]] = {
    "mose_dev_unseen": ("/home/catid/distill_vos_env/data/manifests/val_mose_dev_unseen.json", "/home/catid/edge_video_env/data"),
    "ytvos19_dev_unseen": ("/home/catid/distill_vos_env/data/manifests/val_ytvos19_dev_unseen.json", "/home/catid/edge_video_env/data"),
}
DATASET_PRESETS: Dict[str, Tuple[str, str]] = {**STANDARD_5DS, **UNSEEN_PRESETS}
SUBSETS: Dict[str, Tuple[str, int]] = {
    # name -> (base dataset key, min_frames): uid-filter views over existing manifests (no new data files)
    "mose_long100": ("mose_dev", 100),
    "mose_unseen_long100": ("mose_dev_unseen", 100),
}


def resolve_infer_hw(
    orig_h: int,
    orig_w: int,
    infer_hw: Optional[Tuple[int, int]],
    max_short_side: Optional[int],
    max_long_side: Optional[int],
) -> Tuple[int, int]:
    """Exact copy of ``VOSValVideoDataset._resolve_infer_hw``."""
    if infer_hw is not None:
        return int(infer_hw[0]), int(infer_hw[1])
    scale = 1.0
    if max_short_side is not None and min(orig_h, orig_w) > max_short_side:
        scale = min(scale, float(max_short_side) / float(min(orig_h, orig_w)))
    if max_long_side is not None and max(orig_h, orig_w) > max_long_side:
        scale = min(scale, float(max_long_side) / float(max(orig_h, orig_w)))
    if scale >= 0.9999:
        return orig_h, orig_w
    return max(32, int(round(orig_h * scale))), max(32, int(round(orig_w * scale)))


def prompt_to_input(bin_native: np.ndarray, in_hw: Tuple[int, int]) -> np.ndarray:
    """Exact copy of the ``VOSValVideoDataset`` prompt resize (NEAREST + centroid fallback), float32 ``[h, w]``."""
    bin_m = bin_native.astype(np.uint8)
    orig_h, orig_w = int(bin_m.shape[0]), int(bin_m.shape[1])
    in_h, in_w = int(in_hw[0]), int(in_hw[1])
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
        return bin_m_in
    return bin_m.astype(np.float32, copy=True)


class DistillVOSStreamingAdapter:
    """``StreamingVOSModel`` around a ``BaseDistillVOS`` student (``supports_streaming`` required)."""

    output_kind = "logits_with_bg"

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        *,
        amp_dtype: Optional[torch.dtype] = torch.bfloat16,
        infer_hw: Optional[Tuple[int, int]] = None,
        max_short_side: Optional[int] = 480,
        max_long_side: Optional[int] = 960,
        use_static_filter_cache: bool = True,
        eval_pad16: bool = False,
    ) -> None:
        if not bool(getattr(model, "supports_streaming", False)) or not hasattr(model, "streaming_step"):
            raise TypeError(f"{type(model).__name__} does not support causal streaming (streaming_step)")
        self.model = model.eval()
        self.device = device
        self.use_amp = device.type == "cuda" and amp_dtype is not None
        self.amp_dtype = amp_dtype
        self.infer_hw = infer_hw
        self.max_short_side = max_short_side
        self.max_long_side = max_long_side
        self.eval_pad16 = bool(eval_pad16)
        if use_static_filter_cache:
            fn = getattr(self.model, "enable_static_filter_cache", None)
            if callable(fn):
                fn()

    def _ctx(self):
        eager = (
            torch.compiler.set_stance("force_eager")
            if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
            else nullcontext()
        )
        amp = torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp) if self.use_amp else nullcontext()
        return eager, amp

    @torch.no_grad()
    def init_state(self, num_objects: int, height: int, width: int) -> Dict[str, Any]:
        clear_fn = getattr(self.model, "clear_static_filter_cache", None)
        if callable(clear_fn):
            clear_fn()  # per-resolution FFT filter cache (eval clears after every video)
        in_h, in_w = resolve_infer_hw(height, width, self.infer_hw, self.max_short_side, self.max_long_side)
        if self.eval_pad16:
            run_h, run_w, pad_h, pad_w = pad_to_mult16_hw(in_h, in_w)
        else:
            run_h, run_w, pad_h, pad_w = in_h, in_w, 0, 0
        k = max(int(num_objects), 1)
        state_dtype = self.amp_dtype if self.use_amp else torch.float32
        eager, _ = self._ctx()
        with eager:
            ms = self.model.init_streaming_state(
                batch_size=1, num_objects=k, height=run_h, width=run_w, device=self.device, dtype=state_dtype
            )
        return {
            "model_state": ms,
            "in_hw": (in_h, in_w),
            "run_hw": (run_h, run_w),
            "pad_hw": (pad_h, pad_w),
            "orig_hw": (height, width),
            "k": k,
        }

    @torch.no_grad()
    def step_frame(self, rgb: Any, prompt_masks: Optional[np.ndarray], prompt_slots: Sequence[int], state: Dict[str, Any]):
        in_h, in_w = state["in_hw"]
        pad_h, pad_w = state.get("pad_hw", (0, 0))
        k = int(state["k"])
        img = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
        rgb_in = img.resize((in_w, in_h), Image.BILINEAR) if img.size != (in_w, in_h) else img
        frame = _normalize_rgb_clip(np.asarray(rgb_in, dtype=np.uint8)[None]).to(self.device)  # [1, 3, h, w]
        pm = torch.zeros((1, k, in_h, in_w), dtype=torch.float32)
        hp = torch.zeros((1, k), dtype=torch.bool)
        for s in prompt_slots:
            if prompt_masks is None:
                raise ValueError("prompt_slots given without prompt_masks")
            hp[0, int(s)] = True
            pm[0, int(s)] = torch.from_numpy(prompt_to_input(prompt_masks[int(s)], (in_h, in_w)))
        pm = pm.to(self.device)
        if pad_h > 0 or pad_w > 0:
            frame = F.pad(frame, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
            pm = F.pad(pm, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        frame = frame.contiguous()
        pm = pm.contiguous()
        hp = hp.to(self.device)
        vo = torch.ones((1, k), dtype=torch.bool, device=self.device)
        eager, amp = self._ctx()
        with eager, amp:
            logits_t, _, new_state = self.model.streaming_step(
                frame=frame, prompt_mask=pm, has_prompt=hp, state=state["model_state"], valid_objects=vo
            )
        if pad_h > 0 or pad_w > 0:
            logits_t = logits_t[..., :in_h, :in_w]
        state = dict(state)
        state["model_state"] = new_state
        return logits_t[0], state


class DistillManifestVideoSource:
    """Iterate native-resolution ``NativeVideo`` records from an ``edge_vos_v1`` manifest."""

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        *,
        max_videos: Optional[int] = None,
        min_frames: Optional[int] = None,
        uids: Optional[Sequence[str]] = None,
        verify_roots: bool = True,
    ) -> None:
        self.ds = VOSValVideoDataset(
            manifest_path=manifest_path, data_root=data_root, infer_hw=None,
            max_short_side=None, max_long_side=None, max_videos=None, verify_roots=verify_roots,
        )
        idx = list(range(len(self.ds.videos)))
        if min_frames is not None:
            idx = [i for i in idx if self._num_frames(self.ds.videos[i]) >= int(min_frames)]
        if uids is not None:
            allow = {str(u) for u in uids}
            idx = [i for i in idx if str(self.ds.videos[i].get("uid")) in allow]
        if max_videos is not None and max_videos > 0:
            idx = idx[: int(max_videos)]
        self.indices = idx

    @staticmethod
    def _num_frames(v: Mapping[str, Any]) -> int:
        return int(v.get("num_frames", len(v.get("frames", []) or [])))

    def __len__(self) -> int:
        return len(self.indices)

    def load(self, i: int) -> NativeVideo:
        video = self.ds.videos[i]
        vroot: Path = video["_resolved_root"]
        if video.get("storage") == "ustar_tar":
            t_len = int(video["num_frames"])
            rgb_list, gt_list, object_ids, first_map = load_tar_clip_rgb_and_masks(
                self.ds._pread_pool, video, vroot, list(range(t_len)),
                max_objects=int(video.get("max_eval_objects", 16)), rng=None,
                allow_void_ignore=False, val_mode=True,
            )
            return NativeVideo(
                uid=str(video["uid"]), dataset=str(video.get("dataset", "autolabel_v2")), frames=list(rgb_list),
                gt_masks=np.stack(gt_list, axis=0), object_ids=[int(o) for o in object_ids],
                object_first_frame_idx={int(k): int(v) for k, v in first_map.items()},
            )
        frames_meta = video["frames"]
        orig_h, orig_w = int(video["height"]), int(video["width"])
        object_ids = [int(o) for o in video["object_ids"] if 0 < int(o) < 255]
        first_map = {int(k): int(v) for k, v in video.get("object_first_frame_idx", {}).items() if 0 < int(k) < 255}
        rgbs: List[Image.Image] = []
        gts: List[np.ndarray] = []
        for t_idx, f_meta in enumerate(frames_meta):
            rgbs.append(_read_rgb(resolve_frame_file(vroot, f_meta["image_rel"])))
            gt_m = _read_mask_uint8(resolve_frame_file(vroot, f_meta["mask_rel"]))
            if gt_m.shape != (orig_h, orig_w):
                raise ValueError(f"GT mask shape mismatch in {video['uid']} frame {t_idx}: {gt_m.shape}")
            gts.append(gt_m)
        return NativeVideo(
            uid=str(video["uid"]), dataset=str(video.get("dataset", "davis17")), frames=rgbs,
            gt_masks=np.stack(gts, axis=0), object_ids=object_ids, object_first_frame_idx=first_map,
        )

    def __iter__(self) -> Iterator[NativeVideo]:
        for i in self.indices:
            yield self.load(i)


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    from src.optim.ensemble_eval import EnsembleMemberSpec, load_ensemble_member

    p = argparse.ArgumentParser(description="Wave-23 model-agnostic streaming VOS evaluator (+ reappearance / long-horizon)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--datasets", nargs="+", default=None, help=f"keys from {sorted(DATASET_PRESETS)} or subsets {sorted(SUBSETS)}")
    p.add_argument("--all-5ds", action="store_true")
    p.add_argument("--tta-hflip", action="store_true")
    p.add_argument("--eval-pad16", action="store_true", help="Opt-in M-PAD16-1 right/bottom mult-of-16 pad & crop")
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--max-short-side", type=int, default=480)
    p.add_argument("--max-long-side", type=int, default=960)
    p.add_argument("--no-extended", action="store_true")
    p.add_argument("--fft-backend", default="subq_ops_auto")
    p.add_argument("--out-json", required=True)
    args = p.parse_args(argv)
    keys: List[str] = list(STANDARD_5DS) if args.all_5ds else []
    keys += [k for k in (args.datasets or []) if k not in keys]
    if not keys:
        raise SystemExit("pass --all-5ds and/or --datasets")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_ensemble_member(EnsembleMemberSpec(ckpt_path=args.ckpt), device, fft_backend=args.fft_backend)
    base = DistillVOSStreamingAdapter(
        model,
        device,
        max_short_side=args.max_short_side,
        max_long_side=args.max_long_side,
        eval_pad16=bool(args.eval_pad16),
    )
    runner = HFlipTTAStreamingModel(base) if args.tta_hflip else base
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else None
    results: Dict[str, Any] = {
        "schema": "streaming_vos_eval_v1",
        "member": info,
        "tta_hflip": bool(args.tta_hflip),
        "eval_pad16": bool(args.eval_pad16),
        "results": {},
    }
    for key in keys:
        if key in SUBSETS:
            base_key, min_frames = SUBSETS[key]
            man, root = DATASET_PRESETS[base_key]
        else:
            man, root = DATASET_PRESETS[key]
            min_frames = None
        src = DistillManifestVideoSource(man, root, max_videos=args.max_videos, min_frames=min_frames)
        res = evaluate_streaming_videos(runner, src, name=key, extended=not args.no_extended, sync_fn=sync)
        res.pop("per_object", None)
        results["results"][key] = res
        s = res["summary"]
        ext = res.get("extended", {})
        print(f"[streaming_eval] {key}: J&F={s['JF_mean']*100:.2f}% (n_vid={s['num_videos']}, fps={s['eval_fps']}) "
              f"reappear@5={ext.get('JF_reappear@5')} absent_fp={ext.get('absent_fp_rate')} "
              f"decay/100f={ext.get('decay_slope_per_100f')}")
    write_json_atomic(args.out_json, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
