"""Per-Architecture 2-GPU DDP Systems Optimization & Numerical Parity Benchmark Harness.

Benchmarks EVERY ~128M video-native architecture individually under real 2-GPU DDP distillation
(frozen `facebook/sam2.1-hiera-large` video teacher + student + FeatureProjectorBank +
DistillVOSLoss + 3-way Parallel MultiEMATracker + AdamW) on `cashew` (2x Blackwell Server Ed).

Sweeps per architecture:
- `batch_size x grad_accum` (matched `eff_batch` across 2 GPUs, e.g. 16 clips/step)
- `grad_checkpointing` (`False` vs `True`)
- `channels_last` (`False` vs `True`)
- `adamw_fused` (`False` vs `True`)
- DDP tuning (`bucket_cap_mb`, `gradient_as_bucket_view`, `static_graph`, `no_sync`)
- FFT backend (`subq_ops_auto`, `subq_ops_fused`, `subq_ops`)
- Compiler stack (`none` / eager, `default`, `max-autotune-no-cudagraphs`, `reduce-overhead`)
- Teacher compile (`none` vs `default`)

For EVERY candidate config:
- Verifies strict numerical parity vs eager reference on identical deterministic input & weights
  (`max_logit_diff`, `loss_abs_diff`, `grad_norm_rel_diff`, `nan_count == 0`).
- Verifies `steady_state_recompiles == 0` on fixed-shape training AND `0` recompiles during
  variable-resolution uncompiled validation (`480x854` and `480x720`).
- Reports BOTH steady-state `clips/s` and compile-warmup time so fixed-budget selection is fair.
"""

from __future__ import annotations

from contextlib import nullcontext
import argparse
import datetime
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from src.security import safe_torch_load

_ROOT = Path("/home/catid/distill_vos")
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.losses import DistillVOSLoss, FeatureProjectorBank
from src.optim.ema import MultiEMATracker, default_distill_ema_configs
from src.train_distill import (
    DistillTrainWrapper,
    _apply_channels_last_conv2d,
    _atomic_write_json,
    _build_optimizer,
    _call_teacher,
    _compile_module,
    _ensure_home_caches,
    _get_dynamo_frame_count,
    _setup_distributed,
    _wrap_ddp_and_compile,
    build_student_model,
    build_teacher_module,
    infer_student_feature_dims,
)


def _make_deterministic_batch(
    batch_size: int,
    clip_len: int,
    crop_hw: Tuple[int, int],
    max_objects: int,
    device: torch.device,
    seed: int,
) -> Dict[str, torch.Tensor]:
    """Generate deterministic fixed-shape VOS video clip batch with mid-video prompt & void-255."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    h, w = crop_hw
    frames = torch.randn((batch_size, clip_len, 3, h, w), generator=g, dtype=torch.float32)

    masks = torch.zeros((batch_size, clip_len, h, w), dtype=torch.long)
    masks[:, :, h // 6 : h // 2, w // 6 : w // 2] = 1
    if max_objects >= 2:
        masks[:, 2:, h // 3 : (3 * h) // 4, w // 3 : (3 * w) // 4] = 2
    if max_objects >= 3:
        masks[:, :, h // 2 : (5 * h) // 6, w // 8 : w // 3] = 3
    masks[:, :, :8, :8] = 255  # DAVIS void pixels

    prompt_masks = torch.zeros((batch_size, clip_len, max_objects, h, w), dtype=torch.float32)
    has_prompt = torch.zeros((batch_size, clip_len, max_objects), dtype=torch.bool)
    valid_objects = torch.ones((batch_size, max_objects), dtype=torch.bool)

    has_prompt[:, 0, 0] = True
    prompt_masks[:, 0, 0] = (masks[:, 0] == 1).float()
    if max_objects >= 2:
        has_prompt[:, 2, 1] = True
        prompt_masks[:, 2, 1] = (masks[:, 2] == 2).float()
    if max_objects >= 3:
        has_prompt[:, 0, 2] = True
        prompt_masks[:, 0, 2] = (masks[:, 0] == 3).float()

    return {
        "frames": frames.to(device, non_blocking=True),
        "masks": masks.to(device, non_blocking=True),
        "prompt_masks": prompt_masks.to(device, non_blocking=True),
        "has_prompt": has_prompt.to(device, non_blocking=True),
        "valid_objects": valid_objects.to(device, non_blocking=True),
    }


def _run_worker_case(args: argparse.Namespace) -> None:
    """Execute one isolated benchmark configuration inside a `torchrun` DDP worker."""
    _ensure_home_caches()
    distributed, rank, world_size, local_rank, device = _setup_distributed()
    is_main = rank == 0

    result: Dict[str, Any] = {
        "arch": args.arch,
        "case": args.case_name,
        "status": "ok",
        "world_size": world_size,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "eff_batch": args.batch_size * args.grad_accum * world_size,
        "clip_len": args.clip_len,
        "crop_hw": [args.crop_h, args.crop_w],
        "grad_checkpointing": bool(args.grad_checkpointing),
        "channels_last": bool(args.channels_last),
        "adamw_fused": bool(args.adamw_fused),
        "fft_backend": args.fft_backend,
        "compile_mode": args.compile_mode,
        "teacher_model": args.teacher,
        "teacher_hw": args.teacher_hw,
        "teacher_compile_mode": args.teacher_compile_mode,
        "ddp_bucket_cap_mb": args.bucket_cap_mb,
        "ddp_static_graph": bool(args.static_graph),
        "ddp_grad_as_bucket_view": bool(args.grad_as_bucket_view),
        "ddp_no_sync": bool(args.no_sync),
    }

    try:
        # Strict identical initialization across all cases on the same rank so parity diffs are exact!
        seed = 2026
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.cuda.reset_peak_memory_stats(device)

        crop_hw = (args.crop_h, args.crop_w)
        use_bf16 = device.type == "cuda"

        m_cfg = {
            "arch": args.arch,
            "drop_path_rate": 0.0,  # Zero stochastic drop-path during parity check!
            "grad_checkpointing": bool(args.grad_checkpointing),
            "fft_backend": args.fft_backend,
            "max_recent_frames": 5,
            "use_chunked_3d_fft": True,
        }
        raw_model = build_student_model(m_cfg, crop_hw=crop_hw, clip_len=args.clip_len).to(device)
        if args.channels_last:
            _apply_channels_last_conv2d(raw_model)

        teacher_cfg: Dict[str, Any] = {
            "enabled": args.teacher.lower() not in ("none", "off", "disabled"),
            "model_id": args.teacher,
            "compile_mode": args.teacher_compile_mode,
        }
        if args.teacher_hw:
            if args.teacher_hw.lower() == "none":
                teacher_cfg["teacher_hw"] = None
            else:
                th, tw = (int(x) for x in args.teacher_hw.lower().split("x"))
                teacher_cfg["teacher_hw"] = [th, tw]
        teacher, teacher_dims = build_teacher_module(teacher_cfg, device=device, use_bf16=use_bf16)
        if (
            teacher is not None
            and args.teacher_compile_mode.lower() not in ("none", "off", "eager", "")
            and not hasattr(teacher, "compile_teacher")
            and not getattr(teacher, "_is_compiled", False)
        ):
            teacher = _compile_module(teacher, compile_mode=args.teacher_compile_mode, fullgraph=False)

        projectors: Optional[FeatureProjectorBank] = None
        if teacher is not None and teacher_dims is not None:
            student_dims = infer_student_feature_dims(raw_model, crop_hw=crop_hw, clip_len=args.clip_len, device=device)
            # Re-seed right before projector init for exact parity
            torch.manual_seed(seed + 77)
            projectors = FeatureProjectorBank(
                student_dims=student_dims,
                teacher_dims=teacher_dims,
                proj_norm="ln",
                proj_type="conv1x1",
            ).to(device)
            if args.channels_last:
                _apply_channels_last_conv2d(projectors)

        result["student_params_m"] = round(sum(p.numel() for p in raw_model.parameters()) / 1e6, 3)
        result["projector_params_m"] = round(
            (sum(p.numel() for p in projectors.parameters()) if projectors is not None else 0) / 1e6, 3
        )

        ema_tracker = MultiEMATracker(raw_model, default_distill_ema_configs(storage_dtype="fp32"))
        optimizer = _build_optimizer(
            student=raw_model,
            projectors=projectors,
            lr=3.0e-4,
            weight_decay=0.05,
            fused=bool(args.adamw_fused),
            device=device,
        )
        criterion = DistillVOSLoss(
            gt_weight=1.0,
            feat_weight=1.5,
            logit_weight=1.0,
            affinity_weight=0.25,
            temporal_delta_weight=0.25,
            logit_boundary_alpha=1.0,
        ).to(device)

        ddp_cfg = {
            "bucket_cap_mb": args.bucket_cap_mb,
            "gradient_as_bucket_view": bool(args.grad_as_bucket_view),
            "static_graph": bool(args.static_graph),
            "find_unused_parameters": False,
        }
        train_wrapper = DistillTrainWrapper(student=raw_model, projectors=projectors)
        train_model = _wrap_ddp_and_compile(
            wrapper=train_wrapper,
            compile_mode=args.compile_mode,
            compile_fullgraph=False,
            distributed=distributed,
            local_rank=local_rank,
            ddp_cfg=ddp_cfg,
            will_use_no_sync=(bool(args.no_sync) and args.grad_accum > 1),
        )
        trainable_params = list(raw_model.parameters()) + (
            list(projectors.parameters()) if projectors is not None else []
        )

        # Build ONE deterministic full effective batch (split across rank + grad_accum) so
        # `bs=4x2` and `bs=8x1` process the EXACT SAME clips in step 0 for exact parity check!
        eff_per_rank = args.batch_size * args.grad_accum
        full_rank_batch = _make_deterministic_batch(
            batch_size=eff_per_rank,
            clip_len=args.clip_len,
            crop_hw=crop_hw,
            max_objects=3,
            device=device,
            seed=9000 + rank * 131,
        )

        def _slice_micro(micro_idx: int) -> Dict[str, torch.Tensor]:
            s0 = micro_idx * args.batch_size
            s1 = s0 + args.batch_size
            return {k: v[s0:s1].contiguous() for k, v in full_rank_batch.items()}

        train_model.train()
        if distributed:
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        # ---- Phase 1: Step-0 Numerical Parity Check + Compile Warmup ----
        t_warmup_start = time.perf_counter()
        step0_loss = 0.0
        step0_grad_norm = 0.0
        step0_logits_sample: Optional[torch.Tensor] = None
        nan_count = 0

        for step_idx in range(args.warmup_steps):
            optimizer.zero_grad(set_to_none=True)
            acc_loss = 0.0
            logits_chunks: List[torch.Tensor] = []
            for micro in range(args.grad_accum):
                mb = _slice_micro(micro)
                teacher_out = None
                if teacher is not None:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        teacher_out = _call_teacher(
                            teacher, mb["frames"], mb["prompt_masks"], mb["has_prompt"], mb["valid_objects"]
                        )
                sync_ctx = (
                    train_model.no_sync()
                    if (distributed and args.no_sync and micro < args.grad_accum - 1)
                    else torch.enable_grad()
                )
                with sync_ctx:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        s_out, proj = train_model(
                            frames=mb["frames"],
                            prompt_masks=mb["prompt_masks"],
                            has_prompt=mb["has_prompt"],
                            valid_objects=mb["valid_objects"],
                            return_aux=True,
                            return_features=(teacher is not None),
                        )
                    ld = criterion(
                        student_outputs=s_out,
                        target_masks=mb["masks"],
                        has_prompt=mb["has_prompt"],
                        valid_objects=mb["valid_objects"],
                        teacher_outputs=teacher_out,
                        projected_student_feats=proj,
                        step=step_idx,
                        progress=0.2,
                    )
                    loss = ld["loss"] / float(args.grad_accum)
                    loss.backward()
                acc_loss += float(ld["loss"].detach().item()) / float(args.grad_accum)
                if step_idx == 0 and is_main:
                    # Downsampled logit fingerprint for compact exact diff check across cases
                    lo = s_out["obj_logits"].detach().float()[:, :, :, ::8, ::8].cpu()
                    logits_chunks.append(lo)

            gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            gn_val = float(gn_t.item())
            if (not math.isfinite(acc_loss)) or (not math.isfinite(gn_val)):
                nan_count += 1
            if step_idx == 0:
                step0_loss = acc_loss
                step0_grad_norm = gn_val
                if is_main and logits_chunks:
                    step0_logits_sample = torch.cat(logits_chunks, dim=0)
            optimizer.step()
            ema_tracker.update(raw_model)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if distributed:
            dist.barrier()
        compile_warmup_sec = time.perf_counter() - t_warmup_start
        compiles_after_warmup = _get_dynamo_frame_count()

        # ---- Phase 2: Timed Steady-State Training Steps ----
        step_times_ms: List[float] = []
        for step_idx in range(args.timed_steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            step_loss_t = torch.zeros((), device=device, dtype=torch.float64)
            for micro in range(args.grad_accum):
                mb = _slice_micro(micro)
                teacher_out = None
                if teacher is not None:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        teacher_out = _call_teacher(
                            teacher, mb["frames"], mb["prompt_masks"], mb["has_prompt"], mb["valid_objects"]
                        )
                sync_ctx = (
                    train_model.no_sync()
                    if (distributed and args.no_sync and micro < args.grad_accum - 1)
                    else torch.enable_grad()
                )
                with sync_ctx:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        s_out, proj = train_model(
                            frames=mb["frames"],
                            prompt_masks=mb["prompt_masks"],
                            has_prompt=mb["has_prompt"],
                            valid_objects=mb["valid_objects"],
                            return_aux=True,
                            return_features=(teacher is not None),
                        )
                    ld = criterion(
                        student_outputs=s_out,
                        target_masks=mb["masks"],
                        has_prompt=mb["has_prompt"],
                        valid_objects=mb["valid_objects"],
                        teacher_outputs=teacher_out,
                        projected_student_feats=proj,
                        step=args.warmup_steps + step_idx,
                        progress=0.3,
                    )
                    loss = ld["loss"] / float(args.grad_accum)
                    loss.backward()
                step_loss_t.add_(ld["loss"].detach().double(), alpha=1.0 / float(args.grad_accum))

            gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            ok = torch.isfinite(step_loss_t) & torch.isfinite(gn_t)
            if not bool(ok.item()):
                nan_count += 1
            optimizer.step()
            ema_tracker.update(raw_model)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if distributed:
            dist.barrier()
        compiles_after_steady = _get_dynamo_frame_count()
        steady_recompiles = max(0, compiles_after_steady - compiles_after_warmup)

        # ---- Phase 3: Variable-Res UNCOMPILED Validation Check (0 recompiles!) ----
        raw_model.eval()
        val_finite = True
        eager_ctx = (
            torch.compiler.set_stance("force_eager")
            if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
            else nullcontext()
        )
        with eager_ctx, torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for vh, vw in ((480, 854), (480, 720)):
                vb = _make_deterministic_batch(1, 4, (vh, vw), 2, device=device, seed=777)
                with ema_tracker.apply_shadow("power_s10", raw_model):
                    v_logits = raw_model.predict_video(
                        frames=vb["frames"],
                        prompt_masks=vb["prompt_masks"],
                        has_prompt=vb["has_prompt"],
                        valid_objects=vb["valid_objects"],
                    )
                    if not torch.isfinite(v_logits).all():
                        val_finite = False
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        compiles_after_val = _get_dynamo_frame_count()
        val_recompiles = max(0, compiles_after_val - compiles_after_steady)

        # ---- Phase 4: Exact Reference Comparison ----
        parity_info: Dict[str, Any] = {
            "step0_loss": round(step0_loss, 6),
            "step0_grad_norm": round(step0_grad_norm, 6),
            "nan_count": nan_count,
            "val_finite": val_finite,
        }
        if is_main and args.ref_file:
            ref_path = Path(args.ref_file)
            if args.save_ref:
                ref_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "loss": step0_loss,
                        "grad_norm": step0_grad_norm,
                        "logits": step0_logits_sample,
                    },
                    ref_path,
                )
                parity_info["is_reference"] = True
                parity_info["max_logit_diff"] = 0.0
                parity_info["loss_abs_diff"] = 0.0
                parity_info["grad_norm_rel_diff"] = 0.0
            elif ref_path.is_file():
                ref = safe_torch_load(ref_path, map_location="cpu")
                ref_loss = float(ref["loss"])
                ref_gn = float(ref["grad_norm"])
                ref_lo = ref.get("logits")
                parity_info["loss_abs_diff"] = round(abs(step0_loss - ref_loss), 6)
                parity_info["grad_norm_rel_diff"] = round(
                    abs(step0_grad_norm - ref_gn) / max(abs(ref_gn), 1e-6), 6
                )
                if ref_lo is not None and step0_logits_sample is not None and ref_lo.shape == step0_logits_sample.shape:
                    parity_info["max_logit_diff"] = round(
                        float((step0_logits_sample - ref_lo).abs().max().item()), 6
                    )
                else:
                    parity_info["max_logit_diff"] = None

        med_ms = float(np.median(step_times_ms))
        mean_ms = float(np.mean(step_times_ms))
        eff_batch = args.batch_size * args.grad_accum * world_size
        clips_s = eff_batch / max(med_ms / 1000.0, 1e-6)
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

        result.update(
            {
                "compile_warmup_sec": round(compile_warmup_sec, 3),
                "steady_step_median_ms": round(med_ms, 2),
                "steady_step_mean_ms": round(mean_ms, 2),
                "steady_it_s": round(1000.0 / max(med_ms, 1e-6), 4),
                "steady_clips_s": round(clips_s, 2),
                "net_clips_30m": int(round(clips_s * max(1800.0 - compile_warmup_sec, 0.0))),
                "net_clips_60m": int(round(clips_s * max(3600.0 - compile_warmup_sec, 0.0))),
                "peak_vram_gb": round(peak_vram_gb, 2),
                "dynamo_compiles_after_warmup": compiles_after_warmup,
                "steady_state_recompiles": steady_recompiles,
                "val_recompiles": val_recompiles,
                "parity": parity_info,
            }
        )

    except torch.cuda.OutOfMemoryError as exc:
        result["status"] = "oom"
        result["error"] = str(exc)[:300]
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"[:400]
        result["traceback"] = traceback.format_exc()[-800:]

    if is_main and args.out_json:
        _atomic_write_json(Path(args.out_json), result)
        print(json.dumps(result, indent=2))

    if distributed:
        try:
            dist.barrier()
        except Exception:
            pass
        dist.destroy_process_group()


def _phase_a_cases(eff_batch: int, world_size: int, core_matrix: bool = False) -> List[Dict[str, Any]]:
    """Phase A: Guaranteed non-OOM baseline (`bs=2, ga=4`) + batch/ckpt/DDP discovery."""
    per_rank = max(eff_batch // world_size, 1)
    bs2 = min(2, per_rank)
    ga2 = max(per_rank // bs2, 1)
    bs4 = min(4, per_rank)
    ga4 = max(per_rank // bs4, 1)
    bs8 = min(8, per_rank)
    ga8 = max(per_rank // bs8, 1)

    cases = [
        # 01. Clean eager baseline (bs=2x4, guaranteed non-OOM parity reference on ALL 6 archs!)
        {
            "case_name": "01_eager_ref_bs2x4",
            "batch_size": bs2,
            "grad_accum": ga2,
            "grad_checkpointing": 0,
            "channels_last": 0,
            "adamw_fused": 0,
            "fft_backend": "subq_ops_auto",
            "compile_mode": "none",
            "teacher_compile_mode": "none",
            "bucket_cap_mb": 25,
            "static_graph": 0,
            "grad_as_bucket_view": 0,
            "no_sync": 1,
            "save_ref": True,
        },
        # 02. Fused AdamW + DDP tuning at bs=2, ga=4 (no ckpt)
        {
            "case_name": "02_eager_bs2x4_fused_ddp50",
            "batch_size": bs2,
            "grad_accum": ga2,
            "grad_checkpointing": 0,
            "channels_last": 0,
            "adamw_fused": 1,
            "fft_backend": "subq_ops_auto",
            "compile_mode": "none",
            "teacher_compile_mode": "none",
            "bucket_cap_mb": 50,
            "static_graph": 0,
            "grad_as_bucket_view": 1,
            "no_sync": 1,
        },
        # 03. bs=4, ga=2 without grad checkpointing (fits lighter archs on 96GB Blackwell!)
        {
            "case_name": "03_eager_bs4x2_nockpt",
            "batch_size": bs4,
            "grad_accum": ga4,
            "grad_checkpointing": 0,
            "channels_last": 0,
            "adamw_fused": 1,
            "fft_backend": "subq_ops_auto",
            "compile_mode": "none",
            "teacher_compile_mode": "none",
            "bucket_cap_mb": 50,
            "static_graph": 0,
            "grad_as_bucket_view": 1,
            "no_sync": 1,
        },
        # 04. bs=4, ga=2 WITH grad checkpointing
        {
            "case_name": "04_eager_bs4x2_ckpt",
            "batch_size": bs4,
            "grad_accum": ga4,
            "grad_checkpointing": 1,
            "channels_last": 0,
            "adamw_fused": 1,
            "fft_backend": "subq_ops_auto",
            "compile_mode": "none",
            "teacher_compile_mode": "none",
            "bucket_cap_mb": 50,
            "static_graph": 0,
            "grad_as_bucket_view": 1,
            "no_sync": 1,
        },
    ]
    if not core_matrix:
        # 05. bs=8, ga=1 WITH grad checkpointing (eliminates grad_accum & unlocks static_graph!)
        cases.append(
            {
                "case_name": "05_eager_bs8x1_ckpt_static",
                "batch_size": bs8,
                "grad_accum": ga8,
                "grad_checkpointing": 1,
                "channels_last": 0,
                "adamw_fused": 1,
                "fft_backend": "subq_ops_auto",
                "compile_mode": "none",
                "teacher_compile_mode": "none",
                "bucket_cap_mb": 50,
                "static_graph": 1,
                "grad_as_bucket_view": 1,
                "no_sync": 1,
            }
        )
    return cases


def _phase_b_cases(
    best_bs: int,
    best_ga: int,
    best_ckpt: int,
    alt_candidate: Optional[Tuple[int, int, int]] = None,
    include_slow_fail_probes: bool = False,
    core_matrix: bool = False,
) -> List[Dict[str, Any]]:
    """Phase B: Kernel, layout, DDP bucket, and regional compiler sweep on winning batch/ckpt."""
    use_static = 1 if best_ga == 1 else 0
    base = {
        "batch_size": best_bs,
        "grad_accum": best_ga,
        "grad_checkpointing": best_ckpt,
        "channels_last": 0,
        "adamw_fused": 1,
        "fft_backend": "subq_ops_auto",
        "compile_mode": "none",
        "teacher_compile_mode": "none",
        "bucket_cap_mb": 50,
        "static_graph": use_static,
        "grad_as_bucket_view": 1,
        "no_sync": 1,
    }
    cases: List[Dict[str, Any]] = []
    if not core_matrix:
        cases.append({**base, "case_name": "06_channels_last", "channels_last": 1})
    cases.append({**base, "case_name": "07_fft_subq_ops", "fft_backend": "subq_ops"})
    if include_slow_fail_probes:
        cases.append({**base, "case_name": "08_fft_subq_ops_fused", "fft_backend": "subq_ops_fused"})
    if not core_matrix:
        cases.append({**base, "case_name": "09_ddp_bucket100", "bucket_cap_mb": 100})
    cases.extend(
        [
            {**base, "case_name": "10_eager_student_compile_teacher", "compile_mode": "none", "teacher_compile_mode": "default"},
            {**base, "case_name": "11_regional_default_both", "compile_mode": "default", "teacher_compile_mode": "default"},
        ]
    )
    if include_slow_fail_probes:
        cases.extend(
            [
                {**base, "case_name": "12_regional_max_autotune_nocg", "compile_mode": "max-autotune-no-cudagraphs", "teacher_compile_mode": "default"},
                {**base, "case_name": "13_regional_reduce_overhead", "compile_mode": "reduce-overhead", "teacher_compile_mode": "default"},
            ]
        )
    if alt_candidate is not None and alt_candidate != (best_bs, best_ga, best_ckpt):
        a_bs, a_ga, a_ckpt = alt_candidate
        cases.append(
            {
                **base,
                "case_name": f"14_regional_alt_bs{a_bs}x{a_ga}_ck{a_ckpt}",
                "batch_size": a_bs,
                "grad_accum": a_ga,
                "grad_checkpointing": a_ckpt,
                "static_graph": 1 if a_ga == 1 else 0,
                "compile_mode": "default",
                "teacher_compile_mode": "default",
            }
        )
    cases.append(
        {
            **base,
            "case_name": "15_regional_default_teacher512",
            "compile_mode": "default",
            "teacher_compile_mode": "default",
            "teacher_hw": "512x512",
        }
    )
    return cases


def _run_one_subprocess(
    args: argparse.Namespace,
    arch: str,
    c: Mapping[str, Any],
    ref_file: Path,
    out_dir: Path,
    port: int,
) -> Dict[str, Any]:
    torchrun_bin = args.torchrun_bin or "/home/catid/multidim_env/venv/bin/torchrun"
    env_root = os.environ.get("DISTILL_VOS_ENV_ROOT", "/home/catid/distill_vos_env")
    cname = str(c["case_name"])
    case_json = out_dir / f"{arch}__{cname}.json"
    if getattr(args, "skip_existing", False) and case_json.is_file():
        try:
            row = json.loads(case_json.read_text(encoding="utf-8"))
            if row.get("status") in ("ok", "oom", "error"):
                print(
                    f"[bench] ==CACHED== {arch} :: {cname} -> {row.get('status')} "
                    f"({row.get('steady_clips_s', '-') } clips/s)",
                    flush=True,
                )
                return row
        except Exception:
            pass
    if case_json.exists():
        case_json.unlink()

    is_compiled = (
        str(c["compile_mode"]).lower() not in ("none", "off", "eager", "false", "0", "")
        or str(c["teacher_compile_mode"]).lower() not in ("none", "off", "eager", "false", "0", "")
    )
    eff_warmup = args.warmup_steps if is_compiled else min(args.warmup_steps, 1)
    eff_timed = args.timed_steps if is_compiled else min(args.timed_steps, 4)

    cmd = [
        torchrun_bin,
        "--nnodes=1",
        f"--nproc_per_node={args.nproc}",
        "--rdzv_backend=static",
        "--master_addr=127.0.0.1",
        f"--master_port={port}",
        str(Path(__file__).resolve()),
        "--worker",
        "--arch",
        arch,
        "--case-name",
        cname,
        "--teacher",
        args.teacher,
        "--teacher-hw",
        str(c.get("teacher_hw", args.teacher_hw or "")),
        "--crop-h",
        str(args.crop_h),
        "--crop-w",
        str(args.crop_w),
        "--clip-len",
        str(args.clip_len),
        "--batch-size",
        str(c["batch_size"]),
        "--grad-accum",
        str(c["grad_accum"]),
        "--grad-checkpointing",
        str(c["grad_checkpointing"]),
        "--channels-last",
        str(c["channels_last"]),
        "--adamw-fused",
        str(c["adamw_fused"]),
        "--fft-backend",
        str(c["fft_backend"]),
        "--compile-mode",
        str(c["compile_mode"]),
        "--teacher-compile-mode",
        str(c["teacher_compile_mode"]),
        "--bucket-cap-mb",
        str(c["bucket_cap_mb"]),
        "--static-graph",
        str(c["static_graph"]),
        "--grad-as-bucket-view",
        str(c["grad_as_bucket_view"]),
        "--no-sync",
        str(c["no_sync"]),
        "--warmup-steps",
        str(eff_warmup),
        "--timed-steps",
        str(eff_timed),
        "--ref-file",
        str(ref_file),
        "--out-json",
        str(case_json),
    ]
    if c.get("save_ref"):
        cmd.append("--save-ref")

    env = os.environ.copy()
    # Share per-rank Triton cache and key Inductor cache by (arch, compile_mode, bs, ckpt)
    # so cold compile time is accurately measured on case 11 while teacher512 (case 15) reuses student cache.
    env["TRITON_CACHE_DIR"] = f"{env_root}/cache/triton/bench_shared"
    env["TORCHINDUCTOR_CACHE_DIR"] = (
        f"{env_root}/cache/inductor/bench_{arch}_{c['compile_mode']}_bs{c['batch_size']}_ck{c['grad_checkpointing']}"
    )
    env["TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS"] = "ATEN"
    env["HF_HUB_OFFLINE"] = "1"

    print(
        f"[bench] >>> {arch} :: {cname} "
        f"(bs={c['batch_size']}x{c['grad_accum']} ckpt={c['grad_checkpointing']} "
        f"compile={c['compile_mode']}/{c['teacher_compile_mode']} fft={c['fft_backend']})",
        flush=True,
    )
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    def _reap_case_workers() -> None:
        # torchrun calls setsid() on each rank worker, so explicitly reap matching worker PIDs!
        subprocess.run(
            ["pkill", "-9", "-f", f"--worker --arch {arch} --case-name {cname}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        time.sleep(2.0)

    try:
        stdout_s, stderr_s = proc.communicate(timeout=args.case_timeout_sec)
        if proc.returncode != 0:
            _reap_case_workers()
        if case_json.is_file():
            row = json.loads(case_json.read_text(encoding="utf-8"))
        else:
            row = {
                "arch": arch,
                "case": cname,
                "status": f"subprocess_rc_{proc.returncode}",
                "error": (stderr_s or stdout_s)[-500:],
            }
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        _reap_case_workers()
        try:
            proc.communicate(timeout=10)
        except Exception:
            pass
        row = {"arch": arch, "case": cname, "status": "timeout", "error": f"Exceeded {args.case_timeout_sec}s"}

    status = row.get("status")
    if status == "ok":
        p = row.get("parity", {})
        print(
            f"[bench] <<< {arch} :: {cname} -> {row['steady_clips_s']:.2f} clips/s "
            f"({row['steady_step_median_ms']:.1f} ms/step, compile={row['compile_warmup_sec']:.1f}s, "
            f"vram={row['peak_vram_gb']:.1f}G, recomp={row['steady_state_recompiles']}/{row['val_recompiles']}, "
            f"max_diff={p.get('max_logit_diff')}, loss_diff={p.get('loss_abs_diff')}, gn_rel={p.get('grad_norm_rel_diff')}, nans={p.get('nan_count')})",
            flush=True,
        )
    else:
        print(f"[bench] <<< {arch} :: {cname} -> {status}: {row.get('error', '')[:200]}", flush=True)
    return row


def _run_sweep(args: argparse.Namespace) -> None:
    """Orchestrate 2-phase clean per-case `torchrun` subprocesses on the current host's GPUs."""
    _ensure_home_caches()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_root = os.environ.get("DISTILL_VOS_ENV_ROOT", "/home/catid/distill_vos_env")

    all_results: Dict[str, List[Dict[str, Any]]] = {}
    for arch_idx, arch in enumerate(args.archs):
        ref_file = Path(env_root) / "tmp" / f"bench_ref_{arch}.pt"
        if (not getattr(args, "skip_existing", False)) and ref_file.exists():
            ref_file.unlink()
        arch_rows: List[Dict[str, Any]] = []
        port_cursor = args.master_port + (arch_idx * 25) % 250

        # Phase A: reference + batch/ckpt discovery
        phase_a = _phase_a_cases(eff_batch=args.eff_batch, world_size=args.nproc, core_matrix=bool(args.core_matrix))
        for c in phase_a:
            row = _run_one_subprocess(args, arch, c, ref_file, out_dir, port_cursor)
            port_cursor += 1
            arch_rows.append(row)

        # Pick fastest safe Phase-A candidate (prefer VRAM <= 88 GB & 0 NaNs)
        ok_a = [
            r
            for r in arch_rows[1:]
            if r.get("status") == "ok"
            and r.get("parity", {}).get("nan_count", 1) == 0
            and float(r.get("peak_vram_gb", 999.0)) <= 88.0
        ]
        if not ok_a:
            ok_a = [r for r in arch_rows if r.get("status") == "ok"]
        if ok_a:
            ok_a.sort(key=lambda r: float(r.get("steady_clips_s", 0.0)), reverse=True)
            win = ok_a[0]
            best_bs = int(win["batch_size"])
            best_ga = int(win["grad_accum"])
            best_ckpt = int(bool(win["grad_checkpointing"]))
            # Choose high-value alternate candidate for Regional Compilation crossover test:
            # - If Phase-A winner was bs=2x4 ckpt=0 (because eager bs=4x2 nockpt OOMed or exceeded 88G),
            #   test bs=4x2 ckpt=0 under regional compile (which saves ~8-15 GB VRAM!).
            # - Otherwise test the best opposite-checkpointing candidate or bs=2x4 ckpt=0.
            alt: Optional[Tuple[int, int, int]] = None
            if best_bs == 2 and best_ckpt == 0 and args.eff_batch // args.nproc >= 4:
                alt = (4, max((args.eff_batch // args.nproc) // 4, 1), 0)
            else:
                alt = next(
                    (
                        (int(r["batch_size"]), int(r["grad_accum"]), int(bool(r["grad_checkpointing"])))
                        for r in ok_a[1:]
                        if (int(r["batch_size"]), int(r["grad_accum"]), int(bool(r["grad_checkpointing"])))
                        != (best_bs, best_ga, best_ckpt)
                        and int(bool(r["grad_checkpointing"])) == 0
                    ),
                    None,
                )
            print(
                f"[bench] *** {arch} Phase-A winner: bs={best_bs}x{best_ga} ckpt={best_ckpt} "
                f"({win['steady_clips_s']:.2f} clips/s, {win['peak_vram_gb']:.1f}G), alt={alt}",
                flush=True,
            )
            for c in _phase_b_cases(
                best_bs,
                best_ga,
                best_ckpt,
                alt_candidate=alt,
                include_slow_fail_probes=bool(args.include_slow_fail_probes),
                core_matrix=bool(args.core_matrix),
            ):
                row = _run_one_subprocess(args, arch, c, ref_file, out_dir, port_cursor)
                port_cursor += 1
                arch_rows.append(row)

        all_results[arch] = arch_rows
        _atomic_write_json(out_dir / f"summary_{arch}.json", arch_rows)

    _atomic_write_json(out_dir / "summary_all.json", all_results)
    print(f"[bench] Completed sweep across {len(args.archs)} architecture(s). Saved to {out_dir / 'summary_all.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-architecture 2-GPU DDP systems optimization benchmark")
    parser.add_argument("--worker", action="store_true", help="Internal flag: run single worker case inside torchrun")
    # Sweep driver options
    parser.add_argument("--archs", nargs="+", default=["toy_video_vos"])
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--eff-batch", type=int, default=16)
    parser.add_argument("--out-dir", type=str, default="/home/catid/distill_vos_env/runs/bench_train_opt")
    parser.add_argument("--torchrun-bin", type=str, default=None)
    parser.add_argument("--master-port", type=int, default=29610)
    parser.add_argument("--case-timeout-sec", type=int, default=420)
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing completed case JSONs in out-dir")
    parser.add_argument("--include-slow-fail-probes", action="store_true", help="Also run subq_ops_fused / max-autotune-nocg / reduce-overhead probes")
    parser.add_argument("--core-matrix", action="store_true", help="Skip already-settled bs8_ckpt/channels_last/bucket100 cases")
    # Shared / Worker options
    parser.add_argument("--arch", type=str, default="toy_video_vos")
    parser.add_argument("--case-name", type=str, default="manual")
    parser.add_argument("--teacher", type=str, default="facebook/sam2.1-hiera-large")
    parser.add_argument("--teacher-hw", type=str, default="", help="Optional teacher input HxW (e.g. 512x512, 1024x1024, or 'none' for native)")
    parser.add_argument("--crop-h", type=int, default=384)
    parser.add_argument("--crop-w", type=int, default=640)
    parser.add_argument("--clip-len", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--grad-checkpointing", type=int, default=0)
    parser.add_argument("--channels-last", type=int, default=0)
    parser.add_argument("--adamw-fused", type=int, default=1)
    parser.add_argument("--fft-backend", type=str, default="subq_ops_auto")
    parser.add_argument("--compile-mode", type=str, default="none")
    parser.add_argument("--teacher-compile-mode", type=str, default="none")
    parser.add_argument("--bucket-cap-mb", type=int, default=50)
    parser.add_argument("--static-graph", type=int, default=1)
    parser.add_argument("--grad-as-bucket-view", type=int, default=1)
    parser.add_argument("--no-sync", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--timed-steps", type=int, default=10)
    parser.add_argument("--ref-file", type=str, default=None)
    parser.add_argument("--save-ref", action="store_true")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        _run_worker_case(args)
    else:
        _run_sweep(args)


if __name__ == "__main__":
    main()
