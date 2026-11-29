#!/usr/bin/env python3
"""Track 2 W3B — Iso-Time Stage-3 `Synthetic-T16` A/B Runner (`corrgdn2_v2_2048_l8` & `corryaad_ettt_2048_l8`).

Plugs cleanly into BOTH `corrgdn2_v2_2048_l8` (and `corrgdn2_2h4g2a_2048_l8`) AND
`@compile-stem-worker`'s `corryaad_ettt_2048_l8` (`gb300_frontier_archs.miras_yaad_ettt`),
uniformly accelerated by S7 Pure Lossless (`gb300_speedup_lab`), with:
  - Strict zero-eval-leakage check (`verify_zero_eval_leakage`),
  - Multi-stage `HorizonCurriculum` (`t8_ctrl_3stage` vs `r7_3stage_35_50_15_t16` /
    `r7_4stage_15_25_45_15_t16`) + `G6` `optimizer.on_precision_switch()` at `T=8 -> T=16`
    AND Step-90% `MXFP8 -> BF16` cooldown (`0` Dynamo recompiles!),
  - Automatic `R7-3A` `yaad_vis_override` teacher-forcing warmup when model supports it,
  - Zero checkpoints saved on `/home`,
  - Dual evaluation on BOTH standard Dual-Val (`Primary 598` + `Custom 1,285`) AND
    native `T=16` Long-Horizon `reappear_J` Stress Evaluator (`SA-V / LVOS_v2 / DAVIS17`
    `gap1_reappear_J`, `gap2_reappear_J`, `reappear_first_frame_J`, `crossing_JF`)!

Examples:
    # 1. Zero-GPU dry-run compliance, leakage & MXFP8 geometry check:
    "$GB300_PYTHON" gb300_frontier_archs/synthetic_t16/run_t16_ablation.py --dry-run

    # 2. Fast GPU pilot smoke (~35s under gpu_lock.sh):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/synthetic_t16/run_t16_ablation.py \
      --model corrgdn2_v2_2048_l8 --curriculum r7_4stage_15_25_45_15_t16 --steps 16 --val-max-batches 2
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from gb300_speedup_lab.integration.stacked_speedups import SpeedupContext, apply_stage
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
    HORIZON_PRESETS,
    HorizonCurriculum,
    SyntheticT16BatchAdapter,
    build_model_forward_kwargs,
    compute_calibrated_steps_multistage,
)
from gb300_frontier_archs.synthetic_t16.evaluator import (
    evaluate_long_horizon_t16,
)
from gb300_frontier_archs.synthetic_t16.generator import (
    verify_zero_eval_leakage,
)
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
    S7_LOSSLESS_CORE_NO_EMA,
    audit_model_compliance,
    tag_gdn2_gates_no_wd,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    DualAveragerTracker,
    compute_lr_scale,
)


def _build_model_by_name(
    model_name: str,
    *,
    device: torch.device,
) -> tuple[nn.Module, Any, Any | None]:
    """Instantiate `corrgdn2_v2_2048_l8`, `corrgdn2_2h4g2a_2048_l8`, or `corryaad_ettt_2048_l8`.

    Returns `(raw_model, fp8_converter_fn, yaad_mod_or_none)` BEFORE FP8 conversion so
    `apply_stage("pre_fp8", ctx)` always executes prior to FP8 wrapping!
    """
    from second_opt.vos.fp8_linear import convert_vos_trunk_to_fp8
    from second_opt.vos.models import build_vos_model

    if model_name == "corryaad_ettt_2048_l8":
        import importlib

        yaad_mod = importlib.import_module("gb300_frontier_archs.miras_yaad_ettt")
        builder = getattr(yaad_mod, "build_corryaad_ettt_2048_l8")
        raw_model = builder(t_len=8, img_size=512, grad_checkpoint=False).to(device)
        fp8_conv = getattr(yaad_mod, "convert_corryaad_trunk_to_fp8", convert_vos_trunk_to_fp8)
        return raw_model, fp8_conv, yaad_mod

    if model_name == "corrgdn2_2h4g2a_2048_l8":
        from gb300_speedup_lab.compile_stem.arch_speedups import register_arch_speedup_presets

        register_arch_speedup_presets()
    raw_model = build_vos_model(
        model_name,
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        grad_checkpoint=False,
        fov_norm_rope=True,
    ).to(device)
    return raw_model, convert_vos_trunk_to_fp8, None


def _build_t16_stack(
    model_name: str,
    curriculum: HorizonCurriculum,
    *,
    schedule_name: str = "cos_wsd_30_d2z",
    averager_mode: str = "swa_only",
    total_steps: int = 100,
    device: torch.device,
    seed: int = 42,
    use_s7_lossless: bool = True,
    fp8_enabled: bool = True,
) -> dict[str, Any]:
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import GPUZClip, create_vos_optimizer

    sched = SCHEDULE_PRESETS[schedule_name]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    raw_model, fp8_conv, yaad_mod = _build_model_by_name(model_name, device=device)
    # Apply S7 Pure Lossless (skip GDN2/CorrHyena4DV2-only patches on CorrYaadETTT!)
    features = list(S7_LOSSLESS_CORE_NO_EMA) if use_s7_lossless else []
    if yaad_mod is not None:
        features = [f for f in features if f not in ("gdn2_fast", "gaa_flat_concat")]

    ctx = SpeedupContext(enabled=features, model=raw_model)
    apply_stage("pre_fp8", ctx)
    raw_model = ctx.model

    fp8_converted = 0
    if fp8_enabled:
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=int(getattr(getattr(raw_model, "config", None), "min_matrix_dim", 512)),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        info = fp8_conv(raw_model, fp8_cfg)
        fp8_converted = int(info.get("converted", 0))

    apply_stage("fp8", ctx)
    apply_stage("post_fp8_pre_partition", ctx)
    raw_model = ctx.model

    tag_gdn2_gates_no_wd(raw_model)
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    ctx.partition = partition
    ctx.sharding = sharding

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    apply_stage("post_partition_pre_opt", ctx)

    opt_kwargs: dict[str, Any] = {
        "mlp_lr": 0.00105,
        "mlp_wd": 0.043,
        "mlp_ns_precond": "aol",
        "aux_conv_lr": 0.001,
        "aux_conv_wd": 0.030,
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
    }
    ctx.optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.030,
        aux_lr=0.00135,
        weight_decay=0.008,
        embed_weight_decay=0.020,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    if yaad_mod is not None and hasattr(yaad_mod, "audit_yaad_param_routing"):
        yaad_mod.audit_yaad_param_routing(ctx.optimizer, raw_model)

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
    ctx.zclip = GPUZClip(device, zmax=2.5, alpha=0.97, max_norm=5.0)
    apply_stage("post_opt_pre_compile", ctx)

    averagers = DualAveragerTracker(
        raw_model,
        mode=averager_mode,
        total_steps=int(total_steps),
        ema_sigmas=(0.025, 0.060, 0.105),
        ema_update_every=4,
        swa_presets=("swa_85", "swa_90"),
        sharding=sharding,
        swa_dtype=torch.bfloat16,
    )
    apply_stage("compile", ctx)
    if yaad_mod is not None and "regional_compile" in features and hasattr(yaad_mod, "compile_yaad_inner_steps"):
        yaad_mod.compile_yaad_inner_steps(raw_model, mode="default", fullgraph=True)

    return {
        "model": ctx.model,
        "raw_model": raw_model,
        "criterion": ctx.criterion,
        "optimizer": ctx.optimizer,
        "zclip": ctx.zclip,
        "averagers": averagers,
        "schedule": sched,
        "curriculum": curriculum,
        "compliance": compliance,
        "geometry": geom,
        "fp8_converted": fp8_converted,
    }


def _build_train_prefetcher(
    train_manifest: str | Path,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
    augment: bool = True,
) -> Any:
    from second_opt.vos.data import AsyncVOSBatchPrefetcher, DistributedVOSLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(Path(train_manifest), verify_sha256=False)
    loader = DistributedVOSLoader(
        ds,
        batch_size=int(batch_size),
        rank=0,
        world_size=1,
        seed=int(seed),
        shuffle=True,
        dataset_sampling_weights="v4_balanced_hard",
        num_threads=4,
    )
    return AsyncVOSBatchPrefetcher(
        loader,
        device,
        dtype=torch.bfloat16,
        training=True,
        augment=bool(augment),
        n_slots=4,
        double_buffer=True,
        occ_aug_prob=R6_STAR_BASE_AUG["occ_aug_prob"],
        occ_aug_v2=True,
        copy_paste_prob=R6_STAR_BASE_AUG["copy_paste_prob"],
        tiny_zoom_prob=R6_STAR_BASE_AUG["tiny_zoom_prob"],
        tiny_zoom_in_prob=R6_STAR_BASE_AUG["tiny_zoom_in_prob"],
        aniso_ar_prob=R6_STAR_BASE_AUG["aniso_ar_prob"],
        anchor_swap_prob=R6_STAR_BASE_AUG["anchor_swap_prob"],
        anchor_swap_monotonic=True,
        temporal_stride_prob=R6_STAR_BASE_AUG["temporal_stride_prob"],
        temporal_stride_v2=True,
        prompt_jitter_prob=R6_STAR_BASE_AUG["prompt_jitter_prob"],
        prompt_jitter_radius=2,
        prompt_part_drop_prob=R6_STAR_BASE_AUG["prompt_part_drop_prob"],
    )


def run_t16_ablation(
    *,
    model_name: str = "corrgdn2_v2_2048_l8",
    curriculum_name: str = "r7_4stage_15_25_45_15_t16",
    schedule_name: str = "cos_wsd_30_d2z",
    averager_mode: str = "swa_only",
    steps: int | None = None,
    budget_s: float | None = None,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 8,
    val_max_batches: int | None = None,
    skip_val: bool = False,
) -> dict[str, Any]:
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if curriculum_name not in HORIZON_PRESETS:
        raise ValueError(f"Unknown curriculum {curriculum_name!r}; choices={sorted(HORIZON_PRESETS)}")
    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")

    curriculum = HORIZON_PRESETS[curriculum_name]
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    calib_ms: dict[tuple[int, int], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = _build_t16_stack(
            model_name, curriculum, schedule_name=schedule_name, averager_mode=averager_mode,
            total_steps=100, device=device, seed=seed,
        )
        pref = _build_train_prefetcher(train_manifest, batch_size=4, device=device, seed=seed + 777)
        adapter = SyntheticT16BatchAdapter(pref, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            accepts_corr_aux = "corr_aux_dict" in inspect.signature(probe["criterion"].forward).parameters
            has_step_async = hasattr(probe["optimizer"], "step_async")
            calib_ms = {}
            seen_keys: set[tuple[int, int]] = set()
            for st in curriculum.stages:
                key = (int(st.img_size), int(st.t_len))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                times: list[float] = []
                for it in range(8):
                    batch, meta = adapter.next_stage_batch(
                        st, return_metadata=True, force_synth=bool(st.use_synth_t16)
                    )
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= 3:
                        ev0.record()
                    probe["optimizer"].zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(probe["raw_model"], batch, return_aux=True, progress=0.0, meta=meta)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe["model"](batch.frames, batch.prompt_mask, **fwd_kw)
                        corr_aux = out.get("corr_aux")
                        if corr_aux:
                            corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                        extra: dict[str, Any] = {}
                        if accepts_corr_aux and corr_aux:
                            extra["corr_aux_dict"] = corr_aux
                            extra["corr_aux_weight"] = 0.10
                        loss, _ = probe["criterion"](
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
                    loss.backward()
                    probe["zclip"].clip(probe["raw_model"].parameters())
                    if has_step_async:
                        probe["optimizer"].step_async()
                    else:
                        probe["optimizer"].step()
                    if it >= 3:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                calib_ms[key] = round(statistics.median(times), 3) if times else 180.0
        finally:
            pref.close()
            del probe
            torch.cuda.empty_cache()
            gc.collect()
        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s), calib_ms, curriculum
        )

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()
    stack = _build_t16_stack(
        model_name, curriculum, schedule_name=schedule_name, averager_mode=averager_mode,
        total_steps=total_steps, device=device, seed=seed,
    )
    pref = _build_train_prefetcher(train_manifest, batch_size=4, device=device, seed=seed)
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers = stack["averagers"]
    sched = stack["schedule"]
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    horizon_switches = 0
    synth_t16_steps = 0
    stage3_native_t8_steps = 0
    prev_progress: float | None = None
    losses: list[float] = []
    stage_ms: dict[str, list[float]] = {}

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()
    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            sc = apply_annealed_loss_scalars(criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)
            aug_p = curriculum.stage_aug_params(
                progress, R6_STAR_BASE_AUG, aug_cooldown_frac=sched.aug_cooldown_frac
            )
            if hasattr(criterion, "set_empty_max_logit_weight"):
                criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if hasattr(pref, "set_aug_probs"):
                pref.set_aug_probs(
                    occ_aug_prob=float(aug_p["occ_aug_prob"]),
                    copy_paste_prob=float(aug_p["copy_paste_prob"]),
                    tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                    anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                    temporal_stride_prob=float(aug_p["temporal_stride_prob"]),
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                )

            # G6 Guardrail: flush OKLS curvature cleanly on BOTH T=8->T=16 AND MXFP8->BF16 transitions!
            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1
            if (not in_bf16_cooldown) and step >= cooldown_start:
                set_cooldown_bf16(raw_model, enabled=False, optimizer=optimizer, flush_okls=True)
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = adapter.next_stage_batch(cur_st, return_metadata=True)
            if cur_st.use_synth_t16:
                if meta is not None:
                    synth_t16_steps += 1
                else:
                    stage3_native_t8_steps += 1
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            optimizer.zero_grad(set_to_none=True)
            fwd_kw = build_model_forward_kwargs(raw_model, batch, return_aux=True, progress=progress, meta=meta)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra = {}
                if accepts_corr_aux and corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                    extra["corr_aux_weight"] = float(sc["corr_aux_weight"])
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
            loss.backward()
            zclip.clip(raw_model.parameters())
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            averagers.update(step)
            ev1.record()
            ev1.synchronize()
            skey = f"{cur_st.img_size}_T{int(batch.frames.shape[1])}"
            stage_ms.setdefault(skey, []).append(float(ev0.elapsed_time(ev1)))
            losses.append(float(loss.detach().item()))
    finally:
        pref.close()

    train_s = time.perf_counter() - t_train0
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)

    dual_val_res = None
    t16_eval_res = None
    if not skip_val:
        pri_split = CachedVOSValSplit(primary_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches)
        cust_split = CachedVOSValSplit(custom_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches)
        dual_val_res = evaluate_full_dual_val(
            raw_model,
            criterion=criterion,
            averagers=averagers,
            primary_split=pri_split,
            custom_split=cust_split,
            device=device,
        )
        t16_eval_res = {
            "live": evaluate_long_horizon_t16(
                raw_model,
                val_split=pri_split,
                synth_config="default_r7",
                target_t=16,
                seed=2026,
                device=device,
            )
        }
        best_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
        if best_tag != "live" and best_tag in averagers.active_tags():
            with averagers.swap_in_tag(best_tag) as swapped:
                if swapped:
                    t16_eval_res[best_tag] = evaluate_long_horizon_t16(
                        raw_model,
                        val_split=pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                    )

    return {
        "model_name": model_name,
        "curriculum": curriculum_name,
        "schedule": schedule_name,
        "total_steps": total_steps,
        "train_s": round(train_s, 3),
        "wall_s": round(time.perf_counter() - t_wall0, 3),
        "peak_vram_gib": round(peak_gib, 3),
        "horizon_switches": horizon_switches,
        "synth_t16_steps": synth_t16_steps,
        "stage3_native_t8_steps": stage3_native_t8_steps,
        "fp8_converted": stack["fp8_converted"],
        "compliance": stack["compliance"],
        "zero_leakage": leak_report["zero_leakage_verified"],
        "calib_ms": {f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms else None,
        "blended_calib_ms": blended_calib_ms,
        "stage_median_ms": {k: round(statistics.median(v), 3) for k, v in stage_ms.items() if v},
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last10_mean": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5) if losses else None,
        "dual_val": dual_val_res,
        "long_horizon_t16_eval": t16_eval_res,
    }


def _dry_run() -> None:
    print("=== Track 2 W3B Synthetic-T16 Dry-Run Audit (0 GPU) ===")
    tr_p = Path(DEFAULT_TRAIN_MANIFEST)
    pri_p = Path(DEFAULT_PRIMARY_VAL_MANIFEST)
    cust_p = Path(DEFAULT_CUSTOM_VAL_MANIFEST)
    if tr_p.exists() and pri_p.exists() and cust_p.exists():
        rep = verify_zero_eval_leakage(tr_p, [pri_p, cust_p], raise_on_leak=True)
        print(
            f"[Leakage Audit] PASS: train={rep['train_clips']} clips ({rep['train_recordings']} recs), "
            f"total_leaks={rep['total_leaks']}"
        )
    for cname, cur in HORIZON_PRESETS.items():
        geom = cur.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
        cur.validate_with_schedule(SCHEDULE_PRESETS["cos_wsd_30_d2z"])
        stages_s = " -> ".join(
            f"{r['img_size']}²(T={r['t_len']}, {int(round(r['frac']*100))}%, M={r['M_total']})"
            for r in geom
        )
        print(f"  [Curriculum] {cname:28s}: {stages_s} [MXFP8 M%32=0 OK]")


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 2 W3B Synthetic-T16 A/B Runner")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", type=str, default="corrgdn2_v2_2048_l8")
    ap.add_argument("--curriculum", type=str, default="r7_4stage_15_25_45_15_t16")
    ap.add_argument("--schedule", type=str, default="cos_wsd_30_d2z")
    ap.add_argument("--averager", type=str, default="swa_only")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-s", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch-size", type=int, default=8)
    ap.add_argument("--val-max-batches", type=int, default=None)
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.dry_run:
        _dry_run()
        return

    res = run_t16_ablation(
        model_name=args.model,
        curriculum_name=args.curriculum,
        schedule_name=args.schedule,
        averager_mode=args.averager,
        steps=args.steps,
        budget_s=args.budget_s,
        seed=args.seed,
        val_batch_size=args.val_batch_size,
        val_max_batches=args.val_max_batches,
        skip_val=args.skip_val,
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n")


if __name__ == "__main__":
    main()
