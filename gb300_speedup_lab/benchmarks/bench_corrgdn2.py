#!/usr/bin/env python3
"""Unified, reproducible 1x GB300 benchmark harness for Track 1 (`gb300_speedup_lab/`).

Matches `walnut`'s exact `gen6c_full` (`gen6c_2_gdn2_v2_hybv3_aol_mars`) configuration:
  - Model: `corrgdn2_v2_2048_l8` (396.59M, `H-G-A-A-H-G-A-A`, `d=2048, L=8, d_ff=7680`, `fov_norm_rope=True`)
  - Precision: `48/48` MXFP8 (`fp8_recipe=mxfp8`, `min_m=4096`) + BF16 autocast + `--channels-last-2d`
  - Batch: `B=4, T=8`, `384x384` (Stage 1) and/or `512x512` (Stage 2)
  - Loss: `VOSLoss v2` (`lovasz=0.45`, `ohem=0.35->0.15`, `aux=0.35`, `boundary_tversky=0.10`,
    `corr_aux=0.10`, `occ_focal_gamma=1.5`, `occ_pos_weight=0.50`, `joint_empty=0.15`,
    `empty_max_logit=0.30`) + `_enrich_corr_aux_bwd_warp`
  - Optimizer: `hyb_norokls_normuon_v3` (`lr=0.03, aux_lr=0.0009, wd=0.015`, AOL + MARS `nesterov_alpha=0.5`,
    `mlp_lr=0.00105, mlp_wd=0.043, aux_conv_lr=0.001, aux_conv_wd=0.03, aux_corr_lr_scale=1.5`)
  - ZClip: `GPUZClip(zmax=2.5, alpha=0.97, max_norm=5.0)`
  - EMA: `PowerModelEMA(sigmas=[0.025, 0.060, 0.105], update_every=1)`

Measures warmup + N timed steady-state steps using CUDA events with zero in-loop CPU sync,
reporting median & p90 `total_ms` plus full per-phase breakdown:
  `stem`, `trunk_fwd`, `decoder`, `loss_fwd`, `bwd`, `zclip`, `opt`, `ema`, `peak_vram_gib`.

Supports `--enable <f1,f2,...>` to benchmark standalone OR cumulatively stacked speedups,
plus optional `--data-manifest` for real `train_v4` staged clips under `/dev/shm/gb300_vos`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from gb300_speedup_lab.integration.stacked_speedups import (
    KNOWN_FEATURES,
    SpeedupContext,
    apply_stage,
    parse_enable_features,
    validate_wired_features,
)

GEN6C_OPT_KWARGS: dict[str, Any] = {
    "mlp_lr": 0.00105,
    "mlp_wd": 0.043,
    "mlp_ns_precond": "aol",
    "aux_conv_lr": 0.001,
    "aux_conv_wd": 0.03,
    "aux_conv_ns_precond": "aol",
    "aux_corr_lr_scale": 1.5,
    "nesterov_alpha": 0.5,
    "sketch_seed": 42,
}


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100.0
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _stat_summary(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"med": 0.0, "p90": 0.0, "p10": 0.0, "mean": 0.0}
    return {
        "med": round(statistics.median(vals), 3),
        "p90": round(_pct(vals, 90), 3),
        "p10": round(_pct(vals, 10), 3),
        "mean": round(statistics.fmean(vals), 3),
    }


def _build_synthetic_batches(
    n_batches: int,
    batch_size: int,
    t_len: int,
    img_size: int,
    device: torch.device,
    seed: int = 42,
    empty_frame_frac: float = 0.20,
) -> list[Any]:
    """Pre-build deterministic realistic VOSBatch pool on GPU (zero host/data jitter).

    Injects ~20% empty frames on `t > 0` to mirror `occ_aug_prob=0.40` so
    `_compute_joint_empty_loss` and `empty_max_logit_weight` always execute.
    """
    from second_opt.vos.train_vos import SyntheticVOSPrefetcher

    gen = SyntheticVOSPrefetcher(
        batch_size, t_len, img_size, img_size, device, dtype=torch.bfloat16, seed=seed
    )
    rng = torch.Generator(device=device)
    rng.manual_seed(seed + 999)
    batches: list[Any] = []
    for _ in range(n_batches):
        b = gen.next_batch()
        if empty_frame_frac > 0.0 and t_len > 1:
            drop = torch.rand((batch_size, t_len - 1), device=device, generator=rng) < empty_frame_frac
            # Ensure at least 1 empty frame per batch so empty-frame loss path is active
            if not bool(drop.any()):
                drop[0, -1] = True
            keep = (~drop).view(batch_size, t_len - 1, 1, 1, 1).to(b.target_masks.dtype)
            b.target_masks[:, 1:] = b.target_masks[:, 1:] * keep
            b.present_mask = (b.target_masks.sum(dim=(2, 3, 4)) > 0.5) & b.valid_frame_mask
        batches.append(b)
    return batches


def _build_real_batches(
    manifest_path: str,
    n_batches: int,
    batch_size: int,
    img_size: int,
    device: torch.device,
    seed: int = 42,
) -> list[Any]:
    """Load `n_batches` real `train_v4` clips from local staged manifest onto GPU."""
    from second_opt.vos.data import (
        AsyncVOSBatchPrefetcher,
        DistributedVOSLoader,
        VOSBatch,
        VOSMemmapDataset,
    )
    from second_opt.vos.train_vos import resize_vos_batch_gpu

    ds = VOSMemmapDataset(Path(manifest_path), verify_sha256=False)
    loader = DistributedVOSLoader(
        ds,
        batch_size=batch_size,
        rank=0,
        world_size=1,
        seed=seed,
        shuffle=True,
        dataset_sampling_weights="v4_balanced_hard",
        num_threads=4,
    )
    pref = AsyncVOSBatchPrefetcher(
        loader,
        device,
        dtype=torch.bfloat16,
        training=True,
        augment=False,
        n_slots=2,
        double_buffer=False,
    )
    batches: list[Any] = []
    try:
        for _ in range(n_batches):
            b = pref.next_batch()
            if b.frames.shape[-2] != img_size or b.frames.shape[-1] != img_size:
                b = resize_vos_batch_gpu(b, img_size)
            # Detach & clone so prefetcher slot reuse never aliases pooled batches
            batches.append(
                VOSBatch(
                    frames=b.frames.clone(),
                    prompt_mask=b.prompt_mask.clone(),
                    target_masks=b.target_masks.clone(),
                    valid_frame_mask=b.valid_frame_mask.clone(),
                    present_mask=b.present_mask.clone(),
                    ignore_pixel_mask=b.ignore_pixel_mask.clone(),
                    sample_weights=b.sample_weights.clone(),
                    dataset_ids=b.dataset_ids.clone(),
                    is_pad=b.is_pad.clone() if b.is_pad is not None else None,
                )
            )
    finally:
        pref.close()
    return batches


def _build_stack(
    *,
    preset: str,
    img_size: int,
    features: list[str],
    device: torch.device,
    seed: int = 42,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
    ema_update_every: int = 1,
) -> tuple[SpeedupContext, dict[str, Any]]:
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    ctx = SpeedupContext(enabled=list(features))
    if ctx.has("preset_sprint_2h4g2a") or ctx.has("preset_sprint_2h2g4a"):
        from gb300_speedup_lab.compile_stem.sprint_vos import register_sprint_presets

        register_sprint_presets()
        eff_preset = (
            "corrgdn2_sprint_2h4g2a_2048_l8"
            if ctx.has("preset_sprint_2h4g2a")
            else "corrgdn2_sprint_2048_l8"
        )
    elif ctx.has("preset_2h4g2a"):
        from gb300_speedup_lab.compile_stem.arch_speedups import register_arch_speedup_presets

        register_arch_speedup_presets()
        eff_preset = "corrgdn2_2h4g2a_2048_l8"
    else:
        eff_preset = preset

    # 1. Build base model
    raw_model = build_vos_model(
        eff_preset,
        t_len=8,
        img_size=img_size,
        hyena_backend="triton",
        grad_checkpoint=False,
        fov_norm_rope=True,
    ).to(device)
    ctx.model = raw_model

    # Stage 1: pre_fp8 (arch/norm mutations before MXFP8 conversion)
    apply_stage("pre_fp8", ctx)
    raw_model = ctx.model

    # 2. MXFP8 trunk conversion (48/48 layers on corrgdn2_v2_2048_l8)
    fp8_converted = 0
    if fp8_enabled:
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=int(raw_model.config.min_matrix_dim),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        conv_info = convert_vos_trunk_to_fp8(raw_model, fp8_cfg)
        fp8_converted = int(conv_info.get("converted", 0))

    # Stage 2: fp8 (fused ReLU2+MXFP8, fused RMSNorm+QKV MXFP8, FA3D prep, FP8 FA, NVFP4)
    apply_stage("fp8", ctx)

    # Stage 3: post_fp8_pre_partition (GDN2 fast, Corr/Hyena fast)
    apply_stage("post_fp8_pre_partition", ctx)
    raw_model = ctx.model

    # 3. Partition BEFORE channels_last / compile
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    ctx.partition = partition
    ctx.sharding = sharding

    # 4. Channels-last 2D conv weights
    if channels_last_2d and hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()

    # Stage 4a: post_partition_pre_opt (channels_last_1x1, optimizer kwargs/tweaks)
    apply_stage("post_partition_pre_opt", ctx)

    # 5. Build hyb_norokls_normuon_v3 optimizer (exact gen6c_2 kwargs)
    opt_kwargs = dict(GEN6C_OPT_KWARGS)
    opt_kwargs.update(ctx.meta.get("opt_kwargs_override", {}))
    if ctx.optimizer is None:
        ctx.optimizer = create_vos_optimizer(
            name="hyb_norokls_normuon_v3",
            partition=ctx.partition,
            sharding=ctx.sharding,
            lr=0.03,
            aux_lr=0.0009,
            weight_decay=0.015,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs=opt_kwargs,
        )

    # 6. Build VOSLoss v2 (exact gen6c_2 weights)
    criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    criterion.set_ohem_top_frac(0.35)
    ctx.criterion = criterion

    # 7. GPUZClip + PowerModelEMA
    ctx.zclip = GPUZClip(device, zmax=2.5, alpha=0.97, max_norm=5.0)
    eff_ema_k = 4 if ctx.has("ema_k4") else int(ema_update_every)
    ctx.ema = PowerModelEMA(
        raw_model,
        parse_power_ema_sigmas("0.025,0.060,0.105"),
        update_every=eff_ema_k,
    )

    # Stage 4b: post_opt_pre_compile (fused_vos_loss_v2, fused_zclip, batched_sharded_ema, dual_stream_cg_opt)
    apply_stage("post_opt_pre_compile", ctx)

    # Stage 5: compile (regional_compile — strictly last!)
    t_compile0 = time.perf_counter()
    apply_stage("compile", ctx)
    compile_setup_s = time.perf_counter() - t_compile0

    info = {
        "preset": eff_preset,
        "params_total": sum(p.numel() for p in ctx.model.parameters()),
        "params_m": round(sum(p.numel() for p in ctx.model.parameters()) / 1e6, 2),
        "fp8_converted_layers": fp8_converted,
        "ema_update_every": eff_ema_k,
        "compile_setup_s": round(compile_setup_s, 3),
    }
    return ctx, info


def run_benchmark_for_resolution(
    *,
    preset: str,
    img_size: int,
    features: list[str],
    batch_size: int = 4,
    t_len: int = 8,
    warmup: int = 8,
    steps: int = 20,
    seed: int = 42,
    data_manifest: str | None = None,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
    ema_update_every: int = 1,
) -> dict[str, Any]:
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    ctx, info = _build_stack(
        preset=preset,
        img_size=img_size,
        features=features,
        device=device,
        seed=seed,
        fp8_enabled=fp8_enabled,
        channels_last_2d=channels_last_2d,
        ema_update_every=ema_update_every,
    )
    model = ctx.model
    criterion = ctx.criterion
    optimizer = ctx.optimizer
    zclip = ctx.zclip
    ema = ctx.ema
    model.train()

    n_pool = 4
    if data_manifest:
        batches = _build_real_batches(data_manifest, n_pool, batch_size, img_size, device, seed=seed)
    else:
        batches = _build_synthetic_batches(n_pool, batch_size, t_len, img_size, device, seed=seed)

    # Phase boundary hooks strictly on EAGER modules (blocks[0] pre, norm_f post)
    # so regional torch.compile on stem/decoder/loss NEVER sees an internal hook!
    phase_state: dict[str, Any] = {
        "recording": False,
        "trunk_start": None,
        "trunk_end": None,
    }
    hook_handles: list[Any] = []
    if getattr(model, "_trunk_cg_patched", False) and hasattr(model, "corr_to_trunk"):
        # Avoid registering a forward hook on CUDA-graphed blocks[0]; corr_to_trunk is eager right before blk0!
        def _post_corr_to_trunk(_m, _inp, _out):
            if phase_state["recording"]:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                phase_state["trunk_start"] = ev

        hook_handles.append(model.corr_to_trunk.register_forward_hook(_post_corr_to_trunk))
    elif hasattr(model, "blocks") and len(model.blocks) > 0:
        def _pre_blk0(_m, _inp):
            if phase_state["recording"]:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                phase_state["trunk_start"] = ev

        hook_handles.append(model.blocks[0].register_forward_pre_hook(_pre_blk0))
    if hasattr(model, "norm_f"):
        def _post_normf(_m, _inp, _out):
            if phase_state["recording"]:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                phase_state["trunk_end"] = ev

        hook_handles.append(model.norm_f.register_forward_hook(_post_normf))

    has_step_async = hasattr(optimizer, "step_async")
    criterion_fwd_sig = inspect.signature(criterion.forward).parameters
    accepts_corr_aux = "corr_aux_dict" in criterion_fwd_sig

    resolvers: list[Any] = []

    def _run_one_step(step_idx: int, record_events: bool) -> tuple[dict[str, Any] | None, torch.Tensor]:
        batch = batches[step_idx % len(batches)]
        prompt_in = batch.prompt_mask.contiguous()
        set_lr_scale(optimizer, 1.0)

        evs: dict[str, Any] = {}
        phase_state["recording"] = record_events
        phase_state["trunk_start"] = None
        phase_state["trunk_end"] = None

        if record_events:
            for k in (
                "step_start",
                "model_start",
                "model_end",
                "loss_end",
                "bwd_end",
                "zclip_end",
                "opt_end",
                "ema_end",
            ):
                evs[k] = torch.cuda.Event(enable_timing=True)
            evs["step_start"].record()

        optimizer.zero_grad(set_to_none=True)

        if record_events:
            evs["model_start"].record()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch.frames, prompt_in, return_aux=True)
            if record_events:
                evs["model_end"].record()
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
            extra: dict[str, Any] = {}
            if accepts_corr_aux and corr_aux:
                extra["corr_aux_dict"] = corr_aux
                extra["corr_aux_weight"] = 0.10
            loss, _ = criterion(
                out["mask_logits"],
                batch.target_masks,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=batch.valid_frame_mask,
                ignore_pixel_mask=batch.ignore_pixel_mask,
                sample_weights=batch.sample_weights,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=False,
                **extra,
            )

        if record_events:
            evs["loss_end"].record()
            evs["trunk_start"] = phase_state["trunk_start"]
            evs["trunk_end"] = phase_state["trunk_end"]
        phase_state["recording"] = False

        loss.backward()
        if record_events:
            evs["bwd_end"].record()

        zclip.clip(model.parameters())
        if record_events:
            evs["zclip_end"].record()

        if has_step_async:
            resolvers.append(optimizer.step_async())
        else:
            optimizer.step()
        if record_events:
            evs["opt_end"].record()

        ema.update(step_idx + 1)
        if record_events:
            evs["ema_end"].record()

        return (evs if record_events else None), loss.detach().float()

    # Warmup (includes Triton JIT + SuperBucket/CUDAGraph capture + regional compile)
    t_warm0 = time.perf_counter()
    losses_warm: list[torch.Tensor] = []
    for w_i in range(warmup):
        _, l_t = _run_one_step(w_i, record_events=False)
        losses_warm.append(l_t)
    torch.cuda.synchronize()
    for r_fn in resolvers:
        r_fn()
    resolvers.clear()
    warmup_wall_s = time.perf_counter() - t_warm0

    torch.cuda.reset_peak_memory_stats()
    recorded: list[dict[str, Any]] = []
    losses_timed: list[torch.Tensor] = []
    t_timed0 = time.perf_counter()
    for s_i in range(steps):
        evs, l_t = _run_one_step(warmup + s_i, record_events=True)
        assert evs is not None
        recorded.append(evs)
        losses_timed.append(l_t)
    torch.cuda.synchronize()
    for r_fn in resolvers:
        r_fn()
    resolvers.clear()
    timed_wall_s = time.perf_counter() - t_timed0
    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
    peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024**3)

    for h in hook_handles:
        h.remove()

    # Extract per-phase durations (ms)
    phases: dict[str, list[float]] = {
        "total_ms": [],
        "model_fwd_ms": [],
        "stem_ms": [],
        "trunk_fwd_ms": [],
        "decoder_ms": [],
        "loss_fwd_ms": [],
        "bwd_ms": [],
        "zclip_ms": [],
        "opt_ms": [],
        "ema_ms": [],
    }
    for evs in recorded:
        phases["total_ms"].append(evs["step_start"].elapsed_time(evs["ema_end"]))
        phases["model_fwd_ms"].append(evs["model_start"].elapsed_time(evs["model_end"]))
        if evs["trunk_start"] is not None and evs["trunk_end"] is not None:
            phases["stem_ms"].append(evs["model_start"].elapsed_time(evs["trunk_start"]))
            phases["trunk_fwd_ms"].append(evs["trunk_start"].elapsed_time(evs["trunk_end"]))
            phases["decoder_ms"].append(evs["trunk_end"].elapsed_time(evs["model_end"]))
        phases["loss_fwd_ms"].append(evs["model_end"].elapsed_time(evs["loss_end"]))
        phases["bwd_ms"].append(evs["loss_end"].elapsed_time(evs["bwd_end"]))
        phases["zclip_ms"].append(evs["bwd_end"].elapsed_time(evs["zclip_end"]))
        phases["opt_ms"].append(evs["zclip_end"].elapsed_time(evs["opt_end"]))
        phases["ema_ms"].append(evs["opt_end"].elapsed_time(evs["ema_end"]))

    loss_vals = [float(x.item()) for x in losses_timed]
    finite_all = all(math.isfinite(v) for v in loss_vals)
    med_total = statistics.median(phases["total_ms"])
    clips_per_sec = float(batch_size) / (med_total * 1e-3) if med_total > 0 else 0.0

    summary = {
        "img_size": img_size,
        "batch_size": batch_size,
        "t_len": t_len,
        "warmup_steps": warmup,
        "timed_steps": steps,
        "warmup_wall_s": round(warmup_wall_s, 3),
        "timed_wall_s": round(timed_wall_s, 3),
        "features": list(features),
        "model_info": info,
        "data_source": data_manifest or "synthetic_realistic_occ20",
        "peak_vram_gib": round(peak_vram_gib, 3),
        "peak_reserved_gib": round(peak_reserved_gib, 3),
        "clips_per_sec": round(clips_per_sec, 2),
        "loss_first": round(loss_vals[0], 5) if loss_vals else None,
        "loss_last": round(loss_vals[-1], 5) if loss_vals else None,
        "loss_all_finite": finite_all,
        "phases": {k: _stat_summary(v) for k, v in phases.items()},
    }

    del ctx, model, criterion, optimizer, zclip, ema, batches
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def _print_summary(res: dict[str, Any]) -> None:
    ph = res["phases"]
    sz = res["img_size"]
    feats = ",".join(res["features"]) if res["features"] else "baseline"
    print(
        f"\n[{res['model_info']['preset']} | {sz}x{sz} | {feats}] "
        f"total={ph['total_ms']['med']:.2f}ms (p90={ph['total_ms']['p90']:.2f}ms, "
        f"{res['clips_per_sec']:.2f} clips/s) | peak_vram={res['peak_vram_gib']:.2f} GiB | "
        f"warmup={res['warmup_wall_s']:.1f}s | loss={res['loss_first']}->{res['loss_last']} (finite={res['loss_all_finite']})",
        flush=True,
    )
    print(
        f"  breakdown (med ms): "
        f"stem={ph['stem_ms']['med']:.2f} | trunk_fwd={ph['trunk_fwd_ms']['med']:.2f} | "
        f"decoder={ph['decoder_ms']['med']:.2f} | loss_fwd={ph['loss_fwd_ms']['med']:.2f} | "
        f"bwd={ph['bwd_ms']['med']:.2f} | zclip={ph['zclip_ms']['med']:.2f} | "
        f"opt={ph['opt_ms']['med']:.2f} | ema={ph['ema_ms']['med']:.2f}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="1x GB300 corrgdn2_v2_2048_l8 Benchmark Harness")
    p.add_argument("--preset", type=str, default="corrgdn2_v2_2048_l8")
    p.add_argument("--resolutions", type=str, default="384,512", help="Comma-separated resolutions (e.g. 384,512)")
    p.add_argument("--enable", type=str, default="", help=f"Comma-separated features: {', '.join(KNOWN_FEATURES)}")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--t-len", type=int, default=8)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-manifest", type=str, default=None, help="Optional real local VOS manifest JSON")
    p.add_argument("--no-fp8", action="store_true")
    p.add_argument("--no-channels-last", action="store_true")
    p.add_argument("--ema-update-every", type=int, default=1)
    p.add_argument("--out", type=str, default=None, help="Output JSON path")
    args = p.parse_args()

    features = parse_enable_features(args.enable)
    if features:
        validate_wired_features(features)

    resolutions = [int(x.strip()) for x in args.resolutions.split(",") if x.strip()]
    report: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "features": features,
        "runs": {},
    }
    for sz in resolutions:
        r = run_benchmark_for_resolution(
            preset=args.preset,
            img_size=sz,
            features=features,
            batch_size=args.batch_size,
            t_len=args.t_len,
            warmup=args.warmup,
            steps=args.steps,
            seed=args.seed,
            data_manifest=args.data_manifest,
            fp8_enabled=not args.no_fp8,
            channels_last_2d=not args.no_channels_last,
            ema_update_every=args.ema_update_every,
        )
        _print_summary(r)
        report["runs"][str(sz)] = r

    if "384" in report["runs"] and "512" in report["runs"]:
        m384 = report["runs"]["384"]["phases"]["total_ms"]["med"]
        m512 = report["runs"]["512"]["phases"]["total_ms"]["med"]
        blended = 0.40 * m384 + 0.60 * m512
        report["blended_40_60_ms"] = round(blended, 3)
        print(f"\n[BLENDED 40%@384 + 60%@512] {blended:.2f} ms/step", flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved benchmark JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
