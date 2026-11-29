#!/usr/bin/env python3
"""Track 2 Workstream 1 — Strict Iso-Time Dual-Val Transfer Ablation Runner.

Runs any arm in `TRANSFER_ABLATION_ARMS` uniformly accelerated by S7 Pure Lossless (`1.429x`,
`gb300_speedup_lab`), with full `R6*` GPU augmentations, stage-aware 2-stage or guarded 3-stage
(`256^2 -> 384^2 -> 512^2`) ProgRes, `cosWSD` vs `sqrtWSD`, `NorOKLS attn_wd=0.008` +
`aux_lr=1.35e-3`, paired `ShardedPowerModelEMA` + pure-BF16 `LateTailSWA (swa_85, swa_90)`,
Step-90% BF16 cooldown, and strict Dual-Val (`val_videos_local.json` Primary 598 +
`custom_val_videos_local.json` Custom 1,285 across 26 domains; Raw + Occ@0.50 + HMM-Bayes).

Zero checkpoints saved on `/home` (all transient scratch stays under `/dev/shm/gb300_tmp` and
is cleaned up automatically on exit).

Examples:
    # 1. Zero-GPU dry-run compliance & geometry check across all arms:
    "$GB300_PYTHON" gb300_frontier_archs/transfer_ablations/run_transfer_ablations.py --dry-run

    # 2. Fast fixed-step pilot smoke (~25s under gpu_lock.sh):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/transfer_ablations/run_transfer_ablations.py \
      --arm arm6_stacked_champion --steps 20 --val-max-batches 2

    # 3. Full iso-time run (post bug-hunter & bench-verifier sign-off):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/transfer_ablations/run_transfer_ablations.py \
      --arm arm1_coswsd30 --budget-s 120 --out /dev/shm/gb300_tmp/arm1.json
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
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
    TRANSFER_ABLATION_ARMS,
    TransferAblationArm,
    build_ablation_stack,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    analyze_schedule_integrals,
    compute_lr_scale,
    resize_batch_for_stage,
    validate_progres_geometry,
)

DEFAULT_TMP_DIR = "/dev/shm/gb300_tmp/transfer_ablations"


def _ensure_clean_shm_tmp(tmp_dir: str | Path) -> Path:
    p = Path(tmp_dir)
    if str(p).startswith("/home/"):
        raise ValueError(f"Refusing to place transient scratch under /home: {p}. Use /dev/shm/gb300_tmp!")
    p.mkdir(parents=True, exist_ok=True)
    return p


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


def _calibrate_arm_step_ms(
    bundle: Any,
    prefetcher: Any,
    *,
    warmup_per_stage: int = 4,
    timed_per_stage: int = 6,
) -> dict[int, float]:
    """Measure steady-state per-stage step latency (ms) for exact iso-time step budgeting."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    model = bundle.model
    criterion = bundle.criterion
    optimizer = bundle.optimizer
    zclip = bundle.zclip
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    # Save initial weights/optimizer state? No: calibration runs on a clean disposable probe or
    # we keep calibration strictly lightweight before resetting weights via rebuild!
    stage_ms: dict[int, float] = {}
    unique_sizes = sorted({st.img_size for st in bundle.curriculum.stages})
    model.train()
    set_lr_scale(optimizer, 0.0)  # Zero-LR probe leaves model weights 100% unchanged!

    for sz in unique_sizes:
        times: list[float] = []
        for it in range(warmup_per_stage + timed_per_stage):
            batch = resize_batch_for_stage(prefetcher.next_batch(), sz)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            if it >= warmup_per_stage:
                ev0.record()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, return_aux=True)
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
            loss.backward()
            zclip.clip(bundle.raw_model.parameters())
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            bundle.averagers.update(it + 1)
            if it >= warmup_per_stage:
                ev1.record()
                ev1.synchronize()
                times.append(float(ev0.elapsed_time(ev1)))
        stage_ms[sz] = round(statistics.median(times), 3) if times else 150.0
    return stage_ms


def run_ablation_arm(
    arm_name: str,
    *,
    steps: int | None = None,
    budget_s: float | None = None,
    batch_size: int = 4,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    val_max_batches: int | None = None,
    augment: bool = True,
    use_s7_lossless: bool = True,
    tmp_dir: str | Path = DEFAULT_TMP_DIR,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute one complete Track 2 ablation arm (iso-time OR fixed steps) + strict Dual-Val."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if arm_name not in TRANSFER_ABLATION_ARMS:
        raise ValueError(f"Unknown arm {arm_name!r}. Choices: {sorted(TRANSFER_ABLATION_ARMS)}")
    if steps is None and budget_s is None:
        raise ValueError("Specify either --steps <N> or --budget-s <seconds>")

    arm = TRANSFER_ABLATION_ARMS[arm_name]
    tmp_path = _ensure_clean_shm_tmp(tmp_dir)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    calib_stage_ms: dict[int, float] | None = None
    blended_calib_ms: float | None = None

    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        # Iso-time calibration pass on disposable probe -> compute exact N_total for budget_s
        probe_bundle = build_ablation_stack(
            arm,
            total_steps=100,
            batch_size=batch_size,
            device=device,
            seed=seed,
            use_s7_lossless=use_s7_lossless,
        )
        probe_pref = _build_train_prefetcher(
            train_manifest, batch_size=batch_size, device=device, seed=seed + 777, augment=augment
        )
        try:
            calib_stage_ms = _calibrate_arm_step_ms(probe_bundle, probe_pref)
        finally:
            probe_pref.close()
            del probe_bundle
            torch.cuda.empty_cache()
            gc.collect()

        blended_calib_ms = sum(
            float(st.frac) * float(calib_stage_ms[st.img_size]) for st in arm.progres_cfg().stages
        )
        total_steps = max(20, int(math.floor((float(budget_s) * 1000.0) / max(1.0, blended_calib_ms))))

    # Fresh clean build from exact seed=seed for the real training run
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    bundle = build_ablation_stack(
        arm,
        total_steps=total_steps,
        batch_size=batch_size,
        device=device,
        seed=seed,
        use_s7_lossless=use_s7_lossless,
    )
    prefetcher = _build_train_prefetcher(
        train_manifest, batch_size=batch_size, device=device, seed=seed, augment=augment
    )

    model = bundle.model
    criterion = bundle.criterion
    optimizer = bundle.optimizer
    zclip = bundle.zclip
    averagers = bundle.averagers
    sched = bundle.schedule
    curriculum = bundle.curriculum
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    cooldown_start_step = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    cooldown_info: dict[str, int] | None = None
    c_before_cooldown = 0
    cooldown_recompiles = 0

    stage_step_ms: dict[int, list[float]] = {st.img_size: [] for st in curriculum.stages}
    stage_steady_recompiles: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_seen_steps: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_lock_compile: dict[int, int] = {}

    losses: list[float] = []
    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            lr_scale = compute_lr_scale(sched, step, total_steps)
            set_lr_scale(optimizer, lr_scale)

            # Annealed loss scalars + stage-aware guarded ProgRes aug params
            sc = apply_annealed_loss_scalars(criterion, progress)
            aug_p = curriculum.stage_aug_params(
                progress,
                R6_STAR_BASE_AUG,
                aug_cooldown_frac=sched.aug_cooldown_frac,
                base_empty_max_logit_weight=0.30,
            )
            cur_sz = int(aug_p["img_size"])
            if hasattr(criterion, "set_empty_max_logit_weight"):
                criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if augment and hasattr(prefetcher, "set_aug_probs"):
                prefetcher.set_aug_probs(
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

            # Step-90% BF16 cooldown (MXFP8/NVFP4 -> BF16 + OKLS curvature refresh, 0 recompiles!)
            if (not in_bf16_cooldown) and step >= cooldown_start_step:
                c_before_cooldown = dynamo_compile_count()
                cooldown_info = set_cooldown_bf16(
                    bundle.raw_model, enabled=False, optimizer=optimizer, flush_okls=True
                )
                in_bf16_cooldown = True

            batch = resize_batch_for_stage(prefetcher.next_batch(), cur_sz)

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, return_aux=True)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra: dict[str, Any] = {}
                if accepts_corr_aux and corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                    extra["corr_aux_weight"] = sc["corr_aux_weight"]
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
            zclip.clip(bundle.raw_model.parameters())
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            averagers.update(step)

            ev1.record()
            ev1.synchronize()
            step_ms = float(ev0.elapsed_time(ev1))
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {arm_name} at step {step} ({cur_sz}^2): {loss_f}")
            losses.append(loss_f)

            stage_seen_steps[cur_sz] += 1
            seen = stage_seen_steps[cur_sz]
            if seen == 2:
                stage_lock_compile[cur_sz] = dynamo_compile_count()
            elif seen > 2:
                if cur_sz in stage_lock_compile and not in_bf16_cooldown:
                    stage_steady_recompiles[cur_sz] = max(
                        stage_steady_recompiles[cur_sz],
                        dynamo_compile_count() - stage_lock_compile[cur_sz],
                    )
                if not in_bf16_cooldown:
                    stage_step_ms[cur_sz].append(step_ms)

        if in_bf16_cooldown:
            cooldown_recompiles = dynamo_compile_count() - c_before_cooldown
    finally:
        prefetcher.close()

    torch.cuda.synchronize(device)
    train_wall_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)

    dual_val_res: dict[str, Any] | None = None
    if not skip_val:
        dual_val_res = evaluate_full_dual_val(
            bundle.raw_model,
            criterion=bundle.criterion,
            averagers=averagers,
            primary_manifest=primary_val_manifest,
            custom_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            max_batches=val_max_batches,
            device=device,
        )

    total_wall_s = time.perf_counter() - t_wall0
    # Clean up transient /dev/shm scratch directory cleanly
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": arm_name,
        "description": arm.description,
        "schedule": arm.schedule_name,
        "progres": arm.progres_name,
        "averager_mode": arm.averager_mode,
        "total_steps": total_steps,
        "budget_s": budget_s,
        "batch_size": batch_size,
        "seed": seed,
        "use_s7_lossless": use_s7_lossless,
        "compliance": bundle.compliance,
        "geometry": bundle.geometry,
        "opt_hyperparams": bundle.opt_hyperparams,
        "calib_stage_ms": calib_stage_ms,
        "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
        "stage_median_ms": {
            str(sz): round(statistics.median(vals), 3) if vals else 0.0
            for sz, vals in stage_step_ms.items()
        },
        "stage_steps": {str(sz): int(c) for sz, c in stage_seen_steps.items()},
        "stage_steady_recompiles": {str(sz): int(c) for sz, c in stage_steady_recompiles.items()},
        "cooldown_recompiles": int(cooldown_recompiles),
        "cooldown_info": cooldown_info,
        "train_wall_s": round(train_wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "all_finite": True,
        "loss_step_1": round(losses[0], 6),
        "loss_step_mid": round(losses[len(losses) // 2], 6),
        "loss_last_10_mean": round(statistics.fmean(losses[-min(10, len(losses)) :]), 6),
        "active_averagers": averagers.active_tags(),
        "dual_val": dual_val_res,
    }


def run_dry_run_audit(arm_names: Sequence[str] | None = None) -> dict[str, Any]:
    """$0.00 / zero-GPU config, schedule integral, & ProgRes MXFP8 geometry audit across arms."""
    names = list(arm_names) if arm_names else list(TRANSFER_ABLATION_ARMS.keys())
    ref_e_m2 = analyze_schedule_integrals(TRANSFER_ABLATION_ARMS["arm0_ctrl"].schedule_cfg())["E_m2"]
    report: dict[str, Any] = {}
    for name in names:
        arm = TRANSFER_ABLATION_ARMS[name]
        sched = arm.schedule_cfg()
        curr = arm.progres_cfg()
        curr.validate_with_schedule(sched)
        geom = validate_progres_geometry(curr, batch_size=4, t_len=8, n_prefix=8)
        integrals = analyze_schedule_integrals(sched, ref_e_m2=ref_e_m2)
        report[name] = {
            "description": arm.description,
            "schedule": arm.schedule_name,
            "schedule_integrals": integrals,
            "progres": arm.progres_name,
            "geometry": geom,
            "averager_mode": arm.averager_mode,
            "attn_wd": arm.attn_wd,
            "aux_lr": arm.aux_lr,
            "gdn2_gate_no_wd": arm.gdn2_gate_no_wd,
            "arch_flags": {
                "preset_2h4g2a": arm.use_preset_2h4g2a,
                "asymkv_fa3d": arm.use_asymkv_fa3d,
                "asymkv_min_hw": arm.asymkv_min_hw,
                "rmsnorm2d_stem_decoder": arm.use_rmsnorm2d_stem_decoder,
                "s8_wave3_cg": arm.use_s8_wave3_cg,
            },
        }
    return report


def render_summary_markdown(results: dict[str, dict[str, Any]]) -> str:
    """Render concise iso-time Dual-Val comparison leaderboard across completed arms."""
    lines = [
        "# Track 2 Workstream 1 — Iso-Time Dual-Val Transfer Ablation Results",
        "",
        "| Arm | Steps | Peak VRAM | Best Pri Raw `J&F` (Tag) | Pri `Occ@0.50` | Best Pri `HMM-Bayes` (Tag) | Best Cust Macro `J&F` (26 Dom) | Train Loss (Last-10) | Recompiles |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, r in results.items():
        dv = r.get("dual_val") or {}
        hl = dv.get("headline") or {}
        pri_raw = f"`{hl.get('best_pri_raw_JF', 0.0) * 100:.2f}%` ({hl.get('best_pri_raw_tag', '—')})"
        pri_occ = f"`{hl.get('best_pri_occ50_JF', 0.0) * 100:.2f}%`"
        pri_hmm = f"`{hl.get('best_pri_hmm_JF', 0.0) * 100:.2f}%` ({hl.get('best_pri_hmm_tag', '—')})"
        cust_m = f"`{hl.get('best_cust_macro_JF', 0.0) * 100:.2f}%` ({hl.get('best_cust_raw_tag', '—')})"
        tot_rec = sum(int(v) for v in (r.get("stage_steady_recompiles") or {}).values()) + int(
            r.get("cooldown_recompiles", 0)
        )
        lines.append(
            f"| `{arm_name}` | `{r['total_steps']}` | `{r['peak_vram_gib']:.2f} GiB` | "
            f"{pri_raw} | {pri_occ} | {pri_hmm} | {cust_m} | `{r['loss_last_10_mean']:.4f}` | `{tot_rec}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Track 2 Transfer Schedule/Opt/Arch Dual-Val Runner")
    parser.add_argument("--list-arms", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--arm", type=str, choices=sorted(TRANSFER_ABLATION_ARMS.keys()), default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--budget-s", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--val-max-batches", type=int, default=None)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-s7", action="store_true")
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--tmp-dir", type=str, default=DEFAULT_TMP_DIR)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--inputs", nargs="*", default=[])
    parser.add_argument("--out-md", type=str, default=None)
    args = parser.parse_args(argv)

    if args.list_arms:
        for k, v in TRANSFER_ABLATION_ARMS.items():
            print(f"{k:26s} | {v.description}")
        return

    if args.dry_run:
        rep = run_dry_run_audit([args.arm] if args.arm else None)
        print(json.dumps(rep, indent=2))
        return

    if args.summarize:
        merged: dict[str, dict[str, Any]] = {}
        for p in args.inputs:
            d = json.loads(Path(p).read_text())
            merged[str(d["arm"])] = d
        md = render_summary_markdown(merged)
        if args.out_md:
            Path(args.out_md).write_text(md)
        print(md)
        return

    if not args.arm:
        raise SystemExit("Specify --arm <name>, --dry-run, --list-arms, or --summarize")

    res = run_ablation_arm(
        args.arm,
        steps=args.steps,
        budget_s=args.budget_s,
        batch_size=args.batch_size,
        seed=args.seed,
        val_batch_size=args.val_batch_size,
        val_max_batches=args.val_max_batches,
        augment=not args.no_augment,
        use_s7_lossless=not args.no_s7,
        tmp_dir=args.tmp_dir,
        skip_val=args.skip_val,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
