#!/usr/bin/env python3
"""Ultimate Unified `T=8 + T=16` Dense-Query Flagship Runner (`ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16`, `#273`).

Combines our undisputed #1 ALL-TIME `T=8` champion (**`ult3_s9_nvfp4_cudnn_fp8_dense_asymkv`**,
`f8b5f07`: `40.60%` Pri HMM, `64.48%` Cust Macro, `65.20%` Cust Micro @ `36.26 GiB`, 100% dense query,
zero token dropping, `17/17` intact original `GroupNorm` via `P1-K6` `fused_gn_gelu`, `Fused AsymKV(min_hw=24)`,
`NVFP4[0..6]` (`min_m=10000`, `_FusedAsymKVNorm2NVFP4HybridBlock`), and **`4×` Native `cuDNN 9.26` FP8 SDPA**
firing on BOTH `T=8 (8200, 2824)` AND `T=16 (16392, 4872)`!) WITH our proven Stage-3 **`fwd_interleave50`**
`Synthetic-T16` curriculum (`r7_4stage_15_25_45_15_fwd_interleave50`: `50%` native fwd `T=8` / `50%`
`Synthetic-T16` `p_clean_long=0.15`, zero late OKLS flush), `TrunkCUDAGraph(max_cached_stages=2)`, and
`vos_loss_wave3(max_graph_entries=4)`.

Evaluated side-by-side on BOTH:
  - Full `1,883`-track `T=8` Dual-Val (`598` Primary + `1,285` Custom / `26` domains × `6` EMA+SWA tags), AND
  - Full `598`-clip native `T=16` Long-Horizon Stress Eval (`live` + `best_pri_hmm_tag`).

Zero checkpoints saved on `/home` (all transient scratch strictly under `/dev/shm/gb300_tmp`).

Examples:
    # 1. Zero-GPU dry-run leakage, GroupNorm, NVFP4/AsymKV/FP8-SDPA, & 4-stage T=8/T=16 MXFP8 geometry check:
    "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/ultimate_s9_t16_runner.py --dry-run

    # 2. Fast GPU smoke (~15s under gpu_lock.sh) exercising BOTH T=8 (8200,2824) & T=16 (16392,4872) + CD + eval:
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/ultimate_s9_t16_runner.py --smoke

    # 3. Full 180s iso-time Dual-Val + T=16 Stress Eval run (strictly AFTER pre-audit, 1 hold, zero checkpoints!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/ultimate_s9_t16_runner.py \
      --budget-s 180 --seed 42 \
      --out gb300_frontier_archs/deltatok_v5_active/results/ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    get_trunk_cudagraph_stats,
    patch_trunk_cudagraph,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import set_cudnn_fp8_attn_enabled
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_vos_loss_v2_wave3
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _build_train_prefetcher,
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
    compute_arch_step_loss,
)
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import (
    ULTIMATE_S9_SPECS,
    UltimateStackBundle,
    _cleanup_graphs,
    build_ultimate_s9_stack,
    run_ultimate_dry_run_audit,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
    HORIZON_PRESETS,
    HorizonCurriculum,
    SyntheticT16BatchAdapter,
    build_model_forward_kwargs,
    compute_calibrated_steps_multistage,
)
from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
from gb300_frontier_archs.synthetic_t16.generator import verify_zero_eval_leakage
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    compute_lr_scale,
)

ULT5_ARM_NAME = "ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16"
ULT5_BASE_SPEC_NAME = "ult3_s9_nvfp4_cudnn_fp8_dense_asymkv"
ULT5_CURRICULUM_NAME = "r7_4stage_15_25_45_15_fwd_interleave50"
ULT5_SCHEDULE_NAME = "cos_wsd_30_d2z"
DEFAULT_ULT5_TMP_DIR = "/dev/shm/gb300_tmp/ultimate_s9_t16"


def build_ult5_stack(
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    use_cudagraph: bool = True,
    trunk_cg_max_stages: int = 2,
    loss_cg_max_entries: int = 4,
    fp8_enabled: bool = True,
) -> UltimateStackBundle:
    """Build `ult3` full S9+NVFP4+cuDNN-FP8 stack configured for zero-thrash `T=8 <-> T=16` interleaving."""
    dev = torch.device(device)
    bundle = build_ultimate_s9_stack(
        ULT5_BASE_SPEC_NAME,
        total_steps=int(total_steps),
        batch_size=4,
        t_len=8,
        device=dev,
        seed=int(seed),
        use_cudagraph=False,
        use_loss_cudagraph=False,
        fp8_enabled=bool(fp8_enabled),
    )
    if dev.type == "cuda":
        bundle.criterion = patch_vos_loss_v2_wave3(
            bundle.criterion,
            lovasz_mode="hist_exact",
            use_cudagraph=bool(use_cudagraph),
            max_graph_entries=max(1, int(loss_cg_max_entries)),
            device=dev,
        )
        if use_cudagraph:
            bundle.meta["trunk_cudagraph"] = patch_trunk_cudagraph(
                bundle.raw_model,
                num_warmup_iters=2,
                max_cached_stages=max(2, int(trunk_cg_max_stages)),
                graph_h_blocks=True,
                graph_g_blocks=True,
                graph_a_blocks=True,
                graph_sprint_blocks=False,
                enabled=True,
            )
    return bundle


def run_ult5_dry_run_audit(
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """$0.00 / zero-GPU leakage, GroupNorm, NVFP4/AsymKV/FP8-SDPA, & 4-stage `T=8/T=16` geometry audit."""
    curr: HorizonCurriculum = HORIZON_PRESETS[ULT5_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[ULT5_SCHEDULE_NAME]
    curr.validate_with_schedule(sched)
    geom = curr.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    # Verify exact AsymKV T=8 & T=16 token counts & MXFP8 divisibility!
    asymkv_t_geom = []
    for st in curr.stages:
        hw = st.img_size // 16
        l_q = int(st.t_len) * (hw * hw) + 8
        m_q = int(st.mbs) * l_q
        if hw >= 24:
            l_kv = (hw * hw) + (int(st.t_len) - 1) * ((hw // 2) * (hw // 2)) + 8
        else:
            l_kv = l_q
        m_kv = int(st.mbs) * l_kv
        asymkv_t_geom.append({
            "img_size": int(st.img_size),
            "t_len": int(st.t_len),
            "mbs": int(st.mbs),
            "frac": float(st.frac),
            "use_synth_t16": bool(st.use_synth_t16),
            "synth_interleave_prob": float(st.synth_interleave_prob),
            "L_q": l_q,
            "M_q": m_q,
            "M_q_mod_32": m_q % 32,
            "L_kv": l_kv,
            "M_kv": m_kv,
            "M_kv_mod_32": m_kv % 32,
            "cudnn_fp8_expected": bool(
                l_q in _cudnn_fp8_mod.STATIC_TRAIN_LS
                and l_kv in (_cudnn_fp8_mod.STATIC_ASYM_KV_LS | frozenset({2824}))
            ),
        })

    base_audit = run_ultimate_dry_run_audit((ULT5_BASE_SPEC_NAME,))[ULT5_BASE_SPEC_NAME]
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )
    return {
        "arm": ULT5_ARM_NAME,
        "base_spec": ULT5_BASE_SPEC_NAME,
        "curriculum": ULT5_CURRICULUM_NAME,
        "schedule": ULT5_SCHEDULE_NAME,
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "train_clips": int(leak_report.get("train_clips", 0)),
        "norm_counts": base_audit["norm_counts"],
        "fused_gn_gelu": base_audit["fused_gn_gelu"],
        "compliance": base_audit["compliance"],
        "fp8_conversion": base_audit["fp8_conversion"],
        "asymkv_fused_mxfp8": base_audit["asymkv_fused_mxfp8"],
        "asymkv_nvfp4_blocks_upgraded": base_audit["asymkv_nvfp4_blocks_upgraded"],
        "nvfp4_block_count": base_audit["nvfp4_block_count"],
        "fused_norm2_nvfp4_block_count": base_audit["fused_norm2_nvfp4_block_count"],
        "cudnn_fp8_sdpa": base_audit["cudnn_fp8_sdpa"],
        "cudnn_fp8_static_kv_ls": sorted(_cudnn_fp8_mod.STATIC_ASYM_KV_LS | frozenset({2824})),
        "horizon_geometry": geom,
        "asymkv_t_geometry": asymkv_t_geom,
    }


def run_ult5_gpu_smoke(
    *,
    use_cudagraph: bool = True,
    trunk_cg_max_stages: int = 2,
    loss_cg_max_entries: int = 4,
) -> dict[str, Any]:
    """Fast GPU smoke (<25s) verifying `ult5` across `512^2 T=8` <-> `512^2 T=16` interleaving + BF16 CD."""
    from second_opt.vos.train_vos import set_lr_scale

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(device)

    bundle = build_ult5_stack(
        total_steps=40,
        device=device,
        seed=42,
        use_cudagraph=use_cudagraph,
        trunk_cg_max_stages=trunk_cg_max_stages,
        loss_cg_max_entries=loss_cg_max_entries,
    )
    model = bundle.model
    raw_model = bundle.raw_model
    crit = bundle.criterion
    opt = bundle.optimizer
    zclip = bundle.zclip
    spec = bundle.spec
    has_step_async = hasattr(opt, "step_async")

    class _SynthBatch:
        def __init__(self, sz: int, t_len: int, bs: int = 4) -> None:
            self.frames = torch.randn(bs, t_len, 3, sz, sz, device=device, dtype=torch.bfloat16)
            pm = torch.zeros(bs, 1, sz, sz, device=device, dtype=torch.bfloat16)
            pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
            self.prompt_mask = pm
            self.target_masks = pm.unsqueeze(1).expand(bs, t_len, 1, sz, sz).contiguous()
            self.valid_frame_mask = torch.ones(bs, t_len, device=device, dtype=torch.bool)
            self.ignore_pixel_mask = None
            self.sample_weights = torch.ones(bs, device=device, dtype=torch.float32)

    model.train()
    set_lr_scale(opt, 1.0)
    b512_t8 = _SynthBatch(512, 8, 4)
    b512_t16 = _SynthBatch(512, 16, 4)

    def _run_step(b_in: Any) -> tuple[float, float]:
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(b_in.frames, b_in.prompt_mask, return_aux=True)
            loss, _ = compute_arch_step_loss(
                crit,
                out,
                b_in,
                corr_aux_weight=0.10,
                saliency_loss_weight=0.0,
                pointrend_weight=spec.pointrend_weight,
            )
        loss.backward()
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        ev1.record()
        ev1.synchronize()
        return float(ev0.elapsed_time(ev1)), float(loss.detach().item())

    all_finite = True
    # Warm up both 512^2 T=8 and 512^2 T=16 so both capture into LRU(max_cached_stages=2)
    for _ in range(3):
        _, l8 = _run_step(b512_t8)
        all_finite = all_finite and math.isfinite(l8)
    for _ in range(3):
        _, l16 = _run_step(b512_t16)
        all_finite = all_finite and math.isfinite(l16)

    c_before_interleave = dynamo_compile_count()
    ev_before_interleave = int(get_trunk_cudagraph_stats(raw_model)["total_stage_evictions"])
    t8_ms: list[float] = []
    t16_ms: list[float] = []
    # Interleave 50/50 T=8 <-> T=16 and confirm ZERO evictions & ZERO Dynamo recompiles!
    for _ in range(3):
        ms8, l8 = _run_step(b512_t8)
        ms16, l16 = _run_step(b512_t16)
        t8_ms.append(ms8)
        t16_ms.append(ms16)
        all_finite = all_finite and math.isfinite(l8) and math.isfinite(l16)
    interleave_recompiles = int(dynamo_compile_count() - c_before_interleave)
    interleave_evictions = int(get_trunk_cudagraph_stats(raw_model)["total_stage_evictions"]) - ev_before_interleave

    # Step-90% BF16 cooldown on BOTH T=8 & T=16 (0 Dynamo recompiles!)
    c_before_cd = dynamo_compile_count()
    cooldown_info = set_cooldown_bf16(raw_model, enabled=False, optimizer=opt, flush_okls=True)
    cooldown_info["cudnn_fp8_sdpa_toggled"] = int(set_cudnn_fp8_attn_enabled(raw_model, False))
    for _ in range(2):
        _, l8 = _run_step(b512_t8)
        _, l16 = _run_step(b512_t16)
        all_finite = all_finite and math.isfinite(l8) and math.isfinite(l16)
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})
    cg_stats = {k: v for k, v in get_trunk_cudagraph_stats(raw_model).items() if k != "stage_keys"}
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)

    _cleanup_graphs(raw_model, crit, clear_fp8_sdpa=True)
    del bundle, model, raw_model, crit, opt, zclip, b512_t8, b512_t16
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": ULT5_ARM_NAME,
        "all_finite": bool(all_finite),
        "512_T8_median_ms": round(statistics.median(t8_ms), 3),
        "512_T16_median_ms": round(statistics.median(t16_ms), 3),
        "interleave_recompiles": interleave_recompiles,
        "interleave_stage_evictions": interleave_evictions,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "cudnn_fp8_fwd_plan_lens": cudnn_fp8_fwd_lens,
        "cudnn_fp8_bwd_plan_lens": cudnn_fp8_bwd_lens,
        "cudagraph_stats": cg_stats,
        "peak_vram_gib": peak_vram_gib,
    }


def run_ult5_iso_time(
    *,
    steps: int | None = None,
    budget_s: float | None = None,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 8,
    val_max_batches: int | None = None,
    augment: bool = True,
    use_cudagraph: bool = True,
    trunk_cg_max_stages: int = 2,
    loss_cg_max_entries: int = 4,
    tmp_dir: str | Path = DEFAULT_ULT5_TMP_DIR,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute `ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16` iso-time Dual-Val + native `T=16` Stress Eval."""
    from second_opt.vos.train_vos import set_lr_scale

    if steps is None and budget_s is None:
        raise ValueError("Specify either --steps <N> or --budget-s <seconds>")

    curriculum: HorizonCurriculum = HORIZON_PRESETS[ULT5_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[ULT5_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )

    tmp_path = _ensure_clean_shm_tmp(tmp_dir)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_ult5_stack(
            total_steps=100,
            device=device,
            seed=seed,
            use_cudagraph=use_cudagraph,
            trunk_cg_max_stages=trunk_cg_max_stages,
            loss_cg_max_entries=loss_cg_max_entries,
        )
        pref_p = _build_train_prefetcher(train_manifest, batch_size=4, device=device, seed=seed + 777, augment=augment)
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe.optimizer, 0.0)
            probe.model.train()
            has_step_async_p = hasattr(probe.optimizer, "step_async")

            def _bench_stage_once(st: Any, *, force_synth: bool, n_warm: int = 4, n_timed: int = 5) -> float:
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = adapter_p.next_stage_batch(st, return_metadata=True, force_synth=force_synth)
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= n_warm:
                        ev0.record()
                    probe.optimizer.zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(
                        probe.raw_model, batch, return_aux=True, progress=0.0, meta=meta
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe.model(batch.frames, batch.prompt_mask, **fwd_kw)
                        loss, _ = compute_arch_step_loss(
                            probe.criterion,
                            out,
                            batch,
                            corr_aux_weight=0.10,
                            saliency_loss_weight=0.0,
                            pointrend_weight=probe.spec.pointrend_weight,
                        )
                    loss.backward()
                    probe.zclip.clip(probe.raw_model.parameters())
                    if has_step_async_p:
                        probe.optimizer.step_async()
                    else:
                        probe.optimizer.step()
                    if it >= n_warm:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                return round(statistics.median(times), 3) if times else 180.0

            calib_ms = {}
            seen_k: set[tuple[int, int]] = set()
            for st in curriculum.stages:
                key = (int(st.img_size), int(st.t_len))
                if key not in seen_k:
                    seen_k.add(key)
                    calib_ms[key] = _bench_stage_once(st, force_synth=bool(st.use_synth_t16))
        finally:
            pref_p.close()
            _cleanup_graphs(probe.raw_model, probe.criterion, clear_fp8_sdpa=True)
            del probe
            torch.cuda.empty_cache()
            gc.collect()
        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s),
            calib_ms,
            curriculum,
            sprint_dense_cooldown_frac=0.0,
        )

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    bundle = build_ult5_stack(
        total_steps=total_steps,
        device=device,
        seed=seed,
        use_cudagraph=use_cudagraph,
        trunk_cg_max_stages=trunk_cg_max_stages,
        loss_cg_max_entries=loss_cg_max_entries,
    )
    pref = _build_train_prefetcher(train_manifest, batch_size=4, device=device, seed=seed, augment=augment)
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

    model = bundle.model
    raw_model = bundle.raw_model
    criterion = bundle.criterion
    optimizer = bundle.optimizer
    zclip = bundle.zclip
    averagers = bundle.averagers
    spec = bundle.spec
    has_step_async = hasattr(optimizer, "step_async")

    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    c_before_bf16_cd = 0
    bf16_cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None

    horizon_switches = 0
    synth_t16_steps = 0
    stage3_native_t8_steps = 0
    prev_progress: float | None = None

    stage_step_ms: dict[str, list[float]] = {}
    stage_steady_recompiles: dict[str, int] = {}
    stage_seen_steps: dict[str, int] = {}
    stage_lock_compile: dict[str, int] = {}
    losses: list[float] = []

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
            if augment and hasattr(pref, "set_aug_probs"):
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

            # G6 Guardrail: flush OKLS curvature cleanly on T=8 -> T=16 transition (exactly once at 85%!)
            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            # Step-90% BF16 cooldown (MXFP8 + NVFP4 + 4x cuDNN FP8 SDPA -> 100% BF16 + OKLS refresh!)
            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = set_cooldown_bf16(raw_model, enabled=False, optimizer=optimizer, flush_okls=True)
                cooldown_info["cudnn_fp8_sdpa_toggled"] = int(set_cudnn_fp8_attn_enabled(raw_model, False))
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
                loss, _ = compute_arch_step_loss(
                    criterion,
                    out,
                    batch,
                    corr_aux_weight=float(sc["corr_aux_weight"]),
                    saliency_loss_weight=0.0,
                    pointrend_weight=spec.pointrend_weight,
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
            step_ms = float(ev0.elapsed_time(ev1))
            t_cur = int(batch.frames.shape[1])
            skey = f"{cur_st.img_size}_T{t_cur}"
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {ULT5_ARM_NAME} at step {step} ({skey}): {loss_f}")
            losses.append(loss_f)

            stage_seen_steps[skey] = stage_seen_steps.get(skey, 0) + 1
            seen = stage_seen_steps[skey]
            if seen == 2:
                stage_lock_compile[skey] = dynamo_compile_count()
                stage_steady_recompiles.setdefault(skey, 0)
            elif seen > 2 and not in_bf16_cooldown:
                if (not cur_st.use_synth_t16) or (t_cur == 16):
                    stage_steady_recompiles[skey] = max(
                        stage_steady_recompiles.get(skey, 0),
                        dynamo_compile_count() - stage_lock_compile[skey],
                    )
                stage_step_ms.setdefault(skey, []).append(step_ms)

        if in_bf16_cooldown:
            bf16_cooldown_recompiles = int(dynamo_compile_count() - c_before_bf16_cd)
    finally:
        pref.close()

    torch.cuda.synchronize(device)
    train_wall_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
    cg_stats = {k: v for k, v in get_trunk_cudagraph_stats(raw_model).items() if k != "stage_keys"}
    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean teardown + guaranteed BF16 eval guard before Dual-Val & T=16 Stress Eval!
    set_cudnn_fp8_attn_enabled(raw_model, False)
    _cleanup_graphs(raw_model, criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    dual_val_res: dict[str, Any] | None = None
    t16_eval_res: dict[str, Any] | None = None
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

    total_wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": ULT5_ARM_NAME,
        "base_spec": ULT5_BASE_SPEC_NAME,
        "curriculum": ULT5_CURRICULUM_NAME,
        "schedule": ULT5_SCHEDULE_NAME,
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "total_steps": int(total_steps),
        "budget_s": budget_s,
        "seed": int(seed),
        "use_cudagraph": bool(use_cudagraph),
        "trunk_cg_max_stages": int(trunk_cg_max_stages),
        "loss_cg_max_entries": int(loss_cg_max_entries),
        "compliance": bundle.compliance,
        "norm_counts": bundle.meta["norm_counts"],
        "fp8_conversion": bundle.fp8_conversion,
        "opt_hyperparams": bundle.opt_hyperparams,
        "stack_meta": {k: v for k, v in bundle.meta.items() if k != "trunk_cudagraph"},
        "calib_ms": (
            {f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms else None
        ),
        "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
        "stage_median_ms": {
            k: round(statistics.median(v), 3) if v else 0.0 for k, v in stage_step_ms.items()
        },
        "stage_steps": stage_seen_steps,
        "stage_steady_recompiles": stage_steady_recompiles,
        "horizon_switches": int(horizon_switches),
        "synth_t16_steps": int(synth_t16_steps),
        "stage3_native_t8_steps": int(stage3_native_t8_steps),
        "bf16_cooldown_recompiles": int(bf16_cooldown_recompiles),
        "cooldown_info": cooldown_info,
        "cudnn_fp8_fwd_plan_lens": cudnn_fp8_fwd_lens,
        "cudnn_fp8_bwd_plan_lens": cudnn_fp8_bwd_lens,
        "cudagraph_stats": cg_stats,
        "train_wall_s": round(train_wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "all_finite": True,
        "loss_step_1": round(losses[0], 6) if losses else None,
        "loss_last_10_mean": round(statistics.fmean(losses[-min(10, len(losses)) :]), 6) if losses else None,
        "tiny_object_JF": _extract_tiny_object_summary(dual_val_res),
        "dual_val": dual_val_res,
        "long_horizon_t16_eval": t16_eval_res,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ultimate Unified T=8+T=16 Dense-Query Flagship Runner (ult5)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--budget-s", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-batch-size", type=int, default=8)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-cudagraph", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        rep = run_ult5_dry_run_audit()
    elif args.smoke:
        rep = run_ult5_gpu_smoke(use_cudagraph=(not args.no_cudagraph))
    else:
        rep = run_ult5_iso_time(
            steps=args.steps,
            budget_s=args.budget_s,
            seed=int(args.seed),
            val_batch_size=int(args.val_batch_size),
            val_max_batches=args.val_max_batches,
            use_cudagraph=(not args.no_cudagraph),
            skip_val=bool(args.skip_val),
        )
    txt = json.dumps(rep, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n")
    print(txt)
    return 0


__all__ = [
    "ULT5_ARM_NAME",
    "ULT5_BASE_SPEC_NAME",
    "ULT5_CURRICULUM_NAME",
    "build_ult5_stack",
    "run_ult5_dry_run_audit",
    "run_ult5_gpu_smoke",
    "run_ult5_iso_time",
]

if __name__ == "__main__":
    raise SystemExit(main())
