"""Latency, throughput, and peak VRAM profiler for `Sam2VideoTeacher`.

Profiles BOTH:
  (a) Image-encoder multi-scale feature extraction only (`extract_features`) — `bf16` eager vs `torch.compile`
  (b) Full video memory propagation (features + `mem_feat_16` + mask logits) — `bf16` eager vs `torch.compile`
across batch sizes `B in (2, 4, 8)`, clip length `T=8`, `K=3` objects, student input `384x640`,
and teacher resolutions `(1024x1024, 768x768, 512x512, 384x640)`.
Also computes exact precomputed cache storage / bandwidth footprint vs online teacher on augmented crops.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path("/home/catid/distill_vos")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.teacher import DEFAULT_TEACHER_REPO, build_teacher


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _bench_fn(fn, warmup: int, iters: int, device: torch.device) -> Tuple[float, float, float]:
    """Return (warmup_compile_s, steady_ms_per_iter, peak_vram_gb)."""
    torch.cuda.synchronize(device)
    t_w0 = time.perf_counter()
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize(device)
    warmup_s = time.perf_counter() - t_w0

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn()
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return warmup_s, (dt * 1000.0) / float(iters), peak_gb


def run_benchmark(
    teacher_hws: List[Tuple[int, int]],
    batch_sizes: List[int],
    clip_len: int = 8,
    num_objects: int = 3,
    input_hw: Tuple[int, int] = (384, 640),
    warmup: int = 3,
    iters: int = 12,
) -> Dict[str, Any]:
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    h, w = input_hw
    rows: List[Dict[str, Any]] = []

    for thw in teacher_hws:
        for compile_mode in (None, "default"):
            label_mode = "eager" if compile_mode is None else f"compile_{compile_mode}"
            # Reset inductor/dynamo state cleanly between modes
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

            teacher = build_teacher(
                DEFAULT_TEACHER_REPO,
                device=device,
                dtype=torch.bfloat16,
                teacher_hw=thw,
                non_overlap_masks=True,
                logit_clamp=30.0,
                vision_chunk_size=64,  # Allow full B*T in one shot up to B=8,T=8
                compile_mode=compile_mode,
                compile_full_video_modules=False,
                local_files_only=True,
            )

            for b in batch_sizes:
                images = torch.randn((b, clip_len, 3, h, w), device=device, dtype=torch.bfloat16)
                pm = torch.zeros((b, clip_len, num_objects, h, w), device=device, dtype=torch.bfloat16)
                pm[:, 0, :, 64:192, 96:288] = 1.0
                hp = torch.zeros((b, clip_len, num_objects), device=device, dtype=torch.bool)
                hp[:, 0, :] = True
                vo = torch.ones((b, num_objects), device=device, dtype=torch.bool)

                # (a) Feature-only extraction (batched B*T vision encoder)
                w_feat_s, ms_feat_batch, vram_feat_gb = _bench_fn(
                    lambda: teacher.extract_features(images),
                    warmup=warmup,
                    iters=iters,
                    device=device,
                )
                ms_feat_clip = ms_feat_batch / float(b)
                clips_s_feat = 1000.0 / ms_feat_clip

                # (b) Full video propagation (features + mem_feat_16 + mask logits)
                w_vid_s, ms_vid_batch, vram_vid_gb = _bench_fn(
                    lambda: teacher(
                        images, pm, hp, vo, return_features=True, return_full_res_logits=True, return_mem_features=True
                    ),
                    warmup=warmup,
                    iters=iters,
                    device=device,
                )
                ms_vid_clip = ms_vid_batch / float(b)
                clips_s_vid = 1000.0 / ms_vid_clip

                # (c) Full video propagation with 1/4-res mask logits only (no HxW upsample)
                _, ms_vid4_batch, vram_vid4_gb = _bench_fn(
                    lambda: teacher(
                        images, pm, hp, vo, return_features=True, return_full_res_logits=False, return_mem_features=True
                    ),
                    warmup=1,
                    iters=iters,
                    device=device,
                )
                ms_vid4_clip = ms_vid4_batch / float(b)

                row = {
                    "teacher_hw": f"{thw[0]}x{thw[1]}",
                    "mode": label_mode,
                    "B": b,
                    "T": clip_len,
                    "K": num_objects,
                    "input_hw": f"{h}x{w}",
                    "feat_only_warmup_s": round(w_feat_s, 2),
                    "feat_only_ms_batch": round(ms_feat_batch, 2),
                    "feat_only_ms_clip": round(ms_feat_clip, 2),
                    "feat_only_clips_s": round(clips_s_feat, 2),
                    "feat_only_vram_gb": round(vram_feat_gb, 2),
                    "full_vid_warmup_s": round(w_vid_s, 2),
                    "full_vid_ms_batch": round(ms_vid_batch, 2),
                    "full_vid_ms_clip": round(ms_vid_clip, 2),
                    "full_vid_clips_s": round(clips_s_vid, 2),
                    "full_vid_vram_gb": round(vram_vid_gb, 2),
                    "full_vid_lr4_ms_clip": round(ms_vid4_clip, 2),
                    "full_vid_lr4_vram_gb": round(vram_vid4_gb, 2),
                }
                rows.append(row)
                print(
                    f"[{thw[0]:4d}x{thw[1]:<4d} | {label_mode:15s} | B={b}] "
                    f"FeatOnly: {ms_feat_clip:6.2f} ms/clip ({clips_s_feat:6.1f} clips/s, {vram_feat_gb:4.2f}G) | "
                    f"FullVid: {ms_vid_clip:6.2f} ms/clip ({clips_s_vid:5.1f} clips/s, {vram_vid_gb:4.2f}G) | "
                    f"FullVid(1/4): {ms_vid4_clip:6.2f} ms/clip",
                    flush=True,
                )

            del teacher
            gc.collect()
            torch.cuda.empty_cache()

    # Quantitative storage/bandwidth math for static/clip precomputation vs online teacher
    # Per-frame bf16 bytes for feat_4 (96x160x256) + feat_8 (48x80x256) + feat_16 (24x40x256)
    h4, w4 = h // 4, w // 4
    h8, w8 = h // 8, w // 8
    h16, w16 = h // 16, w // 16
    bf16_bytes_per_frame_feats = 2 * 256 * (h4 * w4 + h8 * w8 + h16 * w16)
    bf16_bytes_per_frame_f16_only = 2 * 256 * (h16 * w16)
    bf16_bytes_per_clip_logits4 = 2 * clip_len * num_objects * (h4 * w4)
    total_train_frames = 177_538  # DAVIS-17 + YTVOS-19 + MOSE train_clips.json
    cache_analysis = {
        "train_frames_3dataset": total_train_frames,
        "bf16_mb_per_frame_all_3_scales": round(bf16_bytes_per_frame_feats / (1024**2), 3),
        "bf16_tb_full_dataset_1_view_all_3_scales": round(
            (bf16_bytes_per_frame_feats * total_train_frames) / (1024**4), 3
        ),
        "bf16_gb_full_dataset_1_view_f16_only": round(
            (bf16_bytes_per_frame_f16_only * total_train_frames) / (1024**3), 2
        ),
        "bf16_mb_per_clip_T8_all_3_scales_plus_lr4_logits": round(
            (clip_len * bf16_bytes_per_frame_feats + bf16_bytes_per_clip_logits4) / (1024**2), 2
        ),
        "io_gb_s_needed_at_20_clips_s": round(
            (20.0 * (clip_len * bf16_bytes_per_frame_feats + bf16_bytes_per_clip_logits4)) / (1024**3), 2
        ),
    }

    return {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "model_id": DEFAULT_TEACHER_REPO,
        "rows": rows,
        "cache_vs_online_analysis": cache_analysis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Sam2VideoTeacher latency/VRAM/compile")
    parser.add_argument("--hws", type=str, default="1024x1024,768x768,512x512,384x640")
    parser.add_argument("--batches", type=str, default="2,4,8")
    parser.add_argument("--clip-len", type=int, default=8)
    parser.add_argument("--num-objects", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    hws = [tuple(int(x) for x in s.split("x")) for s in args.hws.split(",") if s.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    res = run_benchmark(
        teacher_hws=hws,
        batch_sizes=batches,
        clip_len=args.clip_len,
        num_objects=args.num_objects,
        warmup=args.warmup,
        iters=args.iters,
    )
    print("\nCache vs Online Analysis:", json.dumps(res["cache_vs_online_analysis"], indent=2), flush=True)
    if args.out_json:
        _atomic_write_json(Path(args.out_json), res)


if __name__ == "__main__":
    main()
