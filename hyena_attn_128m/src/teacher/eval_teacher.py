"""Zero-shot VOS ceiling evaluation CLI for `Sam2VideoTeacher` (DAVIS-17 / MOSE-dev / YTVOS-19-dev)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/catid/distill_vos")
EDGE_ROOT = Path("/home/catid/edge_video")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.teacher import DEFAULT_TEACHER_REPO, build_teacher


def _load_edge_module(mod_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, EDGE_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if (REPO_ROOT / "src" / "data" / "vos_dataset.py").is_file():
    from src.data.vos_dataset import VOSValVideoDataset
else:
    _vos_dataset_mod = _load_edge_module("edge_vos_dataset", "src/data/vos_dataset.py")
    VOSValVideoDataset = _vos_dataset_mod.VOSValVideoDataset

_vos_metrics_mod = _load_edge_module("edge_vos_metrics", "src/metrics/vos_metrics.py")
aggregate_dataset_metrics = _vos_metrics_mod.aggregate_dataset_metrics
evaluate_video_predictions = _vos_metrics_mod.evaluate_video_predictions


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_teacher_manifest(
    teacher,
    manifest_path: str | Path,
    data_root: str | Path = "/home/catid/edge_video_env/data",
    max_videos: Optional[int] = None,
    log_every: int = 25,
) -> Dict[str, Any]:
    ds = VOSValVideoDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        max_short_side=None,
        max_long_side=None,
        max_videos=max_videos,
    )
    all_obj_results: List[Dict[str, Any]] = []
    total_frames = 0
    device = teacher.teacher_device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for idx in range(len(ds)):
        item = ds[idx]
        frames = item["frames"].unsqueeze(0)              # [1, T, 3, H, W]
        prompt_masks = item["prompt_masks"].unsqueeze(0)  # [1, T, K, H, W]
        has_prompt = item["has_prompt"].unsqueeze(0)      # [1, T, K]
        object_ids: List[int] = item["object_ids"]
        k = len(object_ids)
        if k == 0:
            continue
        orig_h, orig_w = item["orig_hw"]
        valid_obj = torch.ones((1, k), dtype=torch.bool)

        # Keep low-res logits at H_t//4 to avoid huge [T, K, 1080, 1920] buffers on long MOSE clips
        ht, wt = teacher._resolve_teacher_hw(orig_h, orig_w)
        out = teacher(
            images=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_obj=valid_obj,
            return_features=False,
            return_full_res_logits=False,
            return_mem_features=False,
            target_feat_sizes=((ht // 4, wt // 4), (ht // 8, wt // 8), (ht // 16, wt // 16)),
        )
        lr = out["mask_logits_4"][0]  # [T, K, ht//4, wt//4]
        t_len = lr.shape[0]
        pred_masks = np.zeros((t_len, orig_h, orig_w), dtype=np.uint8)

        # Upsample frame-by-frame to exact native (orig_h, orig_w) to bound VRAM on 1080p MOSE
        for ti in range(t_len):
            up = F.interpolate(
                lr[ti : ti + 1].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )[0]  # [K, orig_h, orig_w]
            bg = torch.zeros((1, orig_h, orig_w), device=up.device, dtype=up.dtype)
            slots = torch.cat([bg, up], dim=0).argmax(dim=0).to(torch.uint8).cpu().numpy()
            for si, oid in enumerate(object_ids):
                pred_masks[ti][slots == (si + 1)] = oid

        exclude_last = item["dataset"] == "davis17"
        vid_res = evaluate_video_predictions(
            gt_masks=item["gt_masks_native"],
            pred_masks=pred_masks,
            object_ids=object_ids,
            object_first_frame_idx=item["object_first_frame_idx"],
            exclude_last_frame=exclude_last,
            video_uid=item["uid"],
        )
        all_obj_results.extend(vid_res)
        total_frames += t_len

        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(ds)):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_now = max(time.perf_counter() - t0, 1e-6)
            agg_now = aggregate_dataset_metrics(all_obj_results)
            print(
                f"  [{idx + 1:3d}/{len(ds)}] {item['uid']:28s} | running J&F={agg_now['JF_mean'] * 100:.2f}% "
                f"(J={agg_now['J_mean'] * 100:.2f}%, F={agg_now['F_mean'] * 100:.2f}%) | "
                f"{dt_now:.1f}s ({total_frames / dt_now:.1f} fps)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    summary = aggregate_dataset_metrics(all_obj_results)
    summary.update(
        {
            "model_id": teacher.model_id,
            "teacher_hw": list(teacher.teacher_hw) if teacher.teacher_hw else None,
            "non_overlap_masks": teacher.non_overlap_masks,
            "num_videos": len(ds),
            "total_frames": int(total_frames),
            "eval_seconds": round(elapsed_s, 3),
            "eval_fps": round(float(total_frames) / elapsed_s, 2),
            "manifest": str(manifest_path),
        }
    )
    return {"summary": summary, "per_object": all_obj_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot VOS ceiling evaluation for Sam2VideoTeacher")
    parser.add_argument("--model-id", type=str, default=DEFAULT_TEACHER_REPO)
    parser.add_argument("--manifest", type=str, default="/home/catid/edge_video_env/data/manifests/val_davis17.json")
    parser.add_argument("--data-root", type=str, default="/home/catid/edge_video_env/data")
    parser.add_argument("--teacher-h", type=int, default=1024)
    parser.add_argument("--teacher-w", type=int, default=1024)
    parser.add_argument("--no-non-overlap", action="store_true")
    parser.add_argument("--compile-mode", type=str, default=None)
    parser.add_argument("--vision-chunk-size", type=int, default=16)
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    teacher_hw: Optional[Tuple[int, int]] = (
        (args.teacher_h, args.teacher_w) if (args.teacher_h > 0 and args.teacher_w > 0) else None
    )
    teacher = build_teacher(
        model_id=args.model_id,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        teacher_hw=teacher_hw,
        non_overlap_masks=not args.no_non_overlap,
        vision_chunk_size=args.vision_chunk_size,
        compile_mode=args.compile_mode,
        local_files_only=True,
    )
    res = evaluate_teacher_manifest(
        teacher,
        manifest_path=args.manifest,
        data_root=args.data_root,
        max_videos=args.max_videos if args.max_videos > 0 else None,
    )
    print(json.dumps(res["summary"], indent=2), flush=True)
    if args.out_json:
        _atomic_write_json(Path(args.out_json), res)


if __name__ == "__main__":
    main()
