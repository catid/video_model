#!/usr/bin/env python3
"""Track 2 W2 Wave 2 — Grand Champion `S8` Iso-Time Dual-Val Showdown (`SPRINT-VOS` + `DeltaTok-v5-Active`).

Stacks ALL verified Track 1 Wave-3 pure-lossless speedups (**`S8`** = `S7` + `hyena_loss_wave3` +
`TrunkCUDAGraph` / `DeltaTokCUDAGraph`) WITH ALL three proven Track 2 W1 recipe winners:
  - `cosWSD(0.30, min=0.00)` (`cos_wsd_30_d2z`, `+0.30 pp` HMM-Bayes),
  - `NorOKLS attn_wd=0.008` + `aux_lr=1.35e-3` + `GDN2` gate `no_wd` (`+0.62 pp` HMM-Bayes),
  - Guarded 3-stage `256^2(15%) -> 384^2(30%) -> 512^2(55%)` ProgRes (`three_stage_safe`, `+0.71 pp` HMM),
  - Paired `Power-EMA` + pure-BF16 `LateTailSWA 85/90` side-by-side Dual-Val (`598` Pri + `1,285` Cust).

Three apples-to-apples Grand Champion arms (`seed=42`, `B=4, T=8`, `180s` iso-time):
  1. `champ1_sprint_2h2g4a_cd20`: `corrgdn2_sprint_2h2g4a_2048_l8` + `S8` (`TrunkCUDAGraph` + `hyena_loss_wave3`)
     + W1 winners + **`20%` dense cooldown** (`sprint_dense_cooldown_frac=0.20`).
  2. `champ2_sprint_2h4g2a_cd20`: `corrgdn2_sprint_2h4g2a_2048_l8` (`3:1`) + `S8` (`TrunkCUDAGraph` +
     `hyena_loss_wave3`) + W1 winners + **`20%` dense cooldown**.
  3. `champ3_deltatok_v5_cg_w1`: `deltatok_v5_active_2048_l8` + `S8` (`DeltaTokCUDAGraph` + `hyena_loss_wave3`)
     + `--fp8-min-features 1024` (`48` FP8 / `32` BF16) + `mup_okls_anchored(2048)` + `L_sal(w=0.08)` + W1 winners.

Zero checkpoints saved on `/home` (all transient scratch strictly under `/dev/shm/gb300_tmp`).

Examples:
    # 1. Zero-GPU dry-run compliance & 3-stage MXFP8 geometry audit across all 3 champion arms:
    "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/sprint_champion_showdown.py --dry-run

    # 2. Fast standalone S8 pilot timing & VRAM benchmark (<55s under gpu_lock.sh):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/sprint_champion_showdown.py \
      --pilot-timing --arms champ1_sprint_2h2g4a_cd20,champ2_sprint_2h4g2a_cd20,champ3_deltatok_v5_cg_w1

    # 3. Full 180s iso-time Dual-Val showdown arm (STRICTLY AFTER Pre-Experiment Bug Gate sign-off!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/sprint_champion_showdown.py \
      --arm champ1_sprint_2h2g4a_cd20 --budget-s 180 --seed 42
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

from gb300_speedup_lab.compile_stem.sprint_vos import is_sprint_active, set_sprint_active
from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    clear_trunk_graphs,
    get_trunk_cudagraph_stats,
    patch_trunk_cudagraph,
)
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import (
    patch_hyena_wave3,
    patch_vos_loss_v2_wave3,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
)

from gb300_frontier_archs.deltatok_v5_active.deltatok_cudagraph import (
    clear_deltatok_graphs,
    get_deltatok_cudagraph_stats,
    patch_deltatok_cudagraph,
)
from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    ArchComparisonSpec,
    ArchStackBundle,
    _build_train_prefetcher,
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
    _instantiate_arch_model,
    build_arch_stack,
    compute_arch_step_loss,
)
from gb300_frontier_archs.deltatok_v5_active.model import (
    DeltaTokV5ActiveModel,
    verify_deltatok_mxfp8_geometry,
)
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
    audit_model_compliance,
    tag_gdn2_gates_no_wd,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    PROGRES_PRESETS,
    compute_lr_scale,
    resize_batch_for_stage,
    validate_progres_geometry,
)

DEFAULT_CHAMP_TMP_DIR = "/dev/shm/gb300_tmp/sprint_champion_showdown"


CHAMPION_SHOWDOWN_SPECS: dict[str, ArchComparisonSpec] = {
    "champ1_sprint_2h2g4a_cd20": ArchComparisonSpec(
        name="champ1_sprint_2h2g4a_cd20",
        description=(
            "Grand Champion #1: corrgdn2_sprint_2h2g4a_2048_l8 + S8 (TrunkCUDAGraph + hyena_loss_wave3) "
            "+ W1 winners (cosWSD 0.30, attn_wd=0.008, aux_lr=1.35e-3, GDN2 no_wd, 3-stage ProgRes) "
            "+ 20% dense WSD cooldown"
        ),
        arch_kind="sprint_2h2g4a",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        fp8_min_in_features=1024,
        fp8_min_m=4096,
        sprint_keep_ratio=0.50,
        sprint_salient_frac=0.875,
        sprint_dense_cooldown_frac=0.20,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "champ2_sprint_2h4g2a_cd20": ArchComparisonSpec(
        name="champ2_sprint_2h4g2a_cd20",
        description=(
            "Grand Champion #2: corrgdn2_sprint_2h4g2a_2048_l8 (3:1) + S8 (TrunkCUDAGraph + hyena_loss_wave3) "
            "+ W1 winners (cosWSD 0.30, attn_wd=0.008, aux_lr=1.35e-3, GDN2 no_wd, 3-stage ProgRes) "
            "+ 20% dense WSD cooldown"
        ),
        arch_kind="sprint_2h4g2a",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        fp8_min_in_features=1024,
        fp8_min_m=4096,
        sprint_keep_ratio=0.50,
        sprint_salient_frac=0.875,
        sprint_dense_cooldown_frac=0.20,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "champ3_deltatok_v5_cg_w1": ArchComparisonSpec(
        name="champ3_deltatok_v5_cg_w1",
        description=(
            "Grand Champion #3: deltatok_v5_active_2048_l8 + S8 (DeltaTokCUDAGraph + hyena_loss_wave3) "
            "+ --fp8-min-features 1024 (48 FP8 / 32 BF16) + mup_okls_anchored(2048) + L_sal(w=0.08) "
            "+ W1 winners (cosWSD 0.30, attn_wd=0.008, aux_lr=1.35e-3, GDN2 no_wd, 3-stage ProgRes)"
        ),
        arch_kind="deltatok_v5_active",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        fp8_min_in_features=1024,
        fp8_min_m=2048,
        saliency_loss_weight=0.08,
        saliency_hard_bg_k=32,
        pointrend_weight=0.25,
        mlp_scale_mode="mup_okls_anchored",
        aux_conv_scale_mode="mup_okls_anchored",
        mup_d_ref=2048,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
}


def _clear_active_cudagraphs(raw_model: torch.nn.Module, criterion: Any | None = None) -> int:
    n = (
        clear_deltatok_graphs(raw_model)
        if isinstance(raw_model, DeltaTokV5ActiveModel)
        else clear_trunk_graphs(raw_model)
    )
    if criterion is not None and hasattr(criterion, "clear_graphs") and callable(criterion.clear_graphs):
        criterion.clear_graphs()
    return n


def _compute_blended_stage_ms(
    curr: Any,
    stage_ms: dict[str, float],
    *,
    sprint_dense_cooldown_frac: float = 0.0,
) -> float | None:
    if not all(str(st.img_size) in stage_ms for st in curr.stages):
        return None
    total = 0.0
    last_idx = len(curr.stages) - 1
    for i, st in enumerate(curr.stages):
        frac = float(st.frac)
        ms_sp = float(stage_ms[str(st.img_size)])
        if i == last_idx and sprint_dense_cooldown_frac > 0.0 and f"{st.img_size}_dense" in stage_ms:
            cd_f = min(frac, float(sprint_dense_cooldown_frac))
            total += (frac - cd_f) * ms_sp + cd_f * float(stage_ms[f"{st.img_size}_dense"])
        else:
            total += frac * ms_sp
    return round(total, 3)


def _get_active_cudagraph_stats(raw_model: torch.nn.Module) -> dict[str, Any]:
    if isinstance(raw_model, DeltaTokV5ActiveModel):
        return get_deltatok_cudagraph_stats(raw_model)
    return get_trunk_cudagraph_stats(raw_model)


def build_champion_stack(
    spec_or_name: ArchComparisonSpec | str,
    *,
    total_steps: int,
    batch_size: int = 4,
    t_len: int = 8,
    device: torch.device | str = "cuda",
    seed: int = 42,
    use_s8_wave3: bool = True,
    use_cudagraph: bool = True,
    use_loss_cudagraph: bool = True,
    fp8_enabled: bool = True,
) -> ArchStackBundle:
    """Build one Grand Champion arm accelerated by full **S8** (`S7` + `hyena_loss_wave3` + Trunk/DeltaTok CG)."""
    spec = CHAMPION_SHOWDOWN_SPECS[spec_or_name] if isinstance(spec_or_name, str) else spec_or_name
    dev = torch.device(device)

    bundle = build_arch_stack(
        spec,
        total_steps=int(total_steps),
        batch_size=int(batch_size),
        t_len=int(t_len),
        device=dev,
        seed=int(seed),
        use_s7_lossless=True,
        fp8_enabled=bool(fp8_enabled),
    )

    if use_s8_wave3 and dev.type == "cuda":
        # 1. Wave-3 HyenaND3D Zero-HBM FFTConv2D + 3-stream DWConv2D (order-independent with P0-K3!)
        n_hyena_w3 = patch_hyena_wave3(bundle.raw_model)
        bundle.meta["hyena_wave3_patched"] = int(n_hyena_w3)

        # 2. Wave-3 FastVOSLossV2Wave3 (replaces CompilableVOSLoss with static-pool CUDAGraph loss!)
        bundle.criterion = patch_vos_loss_v2_wave3(
            bundle.criterion,
            use_cudagraph=bool(use_loss_cudagraph),
            max_graph_entries=1,
            device=dev,
        )
        bundle.meta["vos_loss_wave3_cudagraph"] = bool(use_loss_cudagraph)

        # 3. Shared-pool Trunk / DeltaTok CUDA Graphs (bounded LRU max_cached_stages=1!)
        if use_cudagraph:
            if isinstance(bundle.raw_model, DeltaTokV5ActiveModel):
                cg_info = patch_deltatok_cudagraph(
                    bundle.raw_model,
                    num_warmup_iters=2,
                    max_cached_stages=1,
                    graph_hi_blocks=True,
                    graph_lo_blocks=True,
                    graph_bridges=True,
                    enabled=True,
                )
            else:
                cg_info = patch_trunk_cudagraph(
                    bundle.raw_model,
                    num_warmup_iters=2,
                    max_cached_stages=1,
                    graph_h_blocks=True,
                    graph_g_blocks=True,
                    graph_a_blocks=True,
                    graph_sprint_blocks=True,
                    enabled=True,
                )
            bundle.meta["cudagraph_patch"] = cg_info

    return bundle


def run_champion_dry_run_audit(spec_names: Sequence[str] | None = None) -> dict[str, Any]:
    """$0.00 / zero-GPU compliance, FP8 count, 8-GPU sharding, & 3-stage MXFP8 geometry audit."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import partition_vos_model

    names = list(spec_names) if spec_names else list(CHAMPION_SHOWDOWN_SPECS.keys())
    report: dict[str, Any] = {}
    for name in names:
        spec = CHAMPION_SHOWDOWN_SPECS[name]
        sched = spec.schedule_cfg()
        curr = spec.progres_cfg()
        curr.validate_with_schedule(sched)
        with torch.device("meta"):
            m = _instantiate_arch_model(spec, t_len=8, img_size=512, hyena_backend="pytorch")
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=int(spec.fp8_min_m),
            min_dim=int(getattr(m.config, "min_matrix_dim", 512)),
            min_in_features=int(spec.fp8_min_in_features),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        fp8_conv = convert_vos_trunk_to_fp8(m, fp8_cfg)
        if spec.gdn2_gate_no_wd:
            tag_gdn2_gates_no_wd(m)
        part = partition_vos_model(m)
        comp = audit_model_compliance(m, part)
        if spec.arch_kind == "deltatok_v5_active":
            geom = verify_deltatok_mxfp8_geometry(img_sizes=(256, 384, 512), t_lens=(8,), batch_size=4)
        else:
            geom = validate_progres_geometry(curr, batch_size=4, t_len=8, n_prefix=8)
        report[name] = {
            "description": spec.description,
            "arch_kind": spec.arch_kind,
            "schedule": spec.schedule_name,
            "progres": spec.progres_name,
            "attn_wd": spec.attn_wd,
            "aux_lr": spec.aux_lr,
            "sprint_dense_cooldown_frac": spec.sprint_dense_cooldown_frac,
            "saliency_loss_weight": spec.saliency_loss_weight,
            "mlp_scale_mode": spec.mlp_scale_mode,
            "compliance": comp,
            "fp8_conversion": fp8_conv,
            "geometry": geom,
        }
    return report


def run_champion_pilot_timing(
    spec_names: Sequence[str] = (
        "champ1_sprint_2h2g4a_cd20",
        "champ2_sprint_2h4g2a_cd20",
        "champ3_deltatok_v5_cg_w1",
    ),
    *,
    img_sizes: Sequence[int] = (256, 384, 512),
    batch_size: int = 4,
    t_len: int = 8,
    warmup: int = 3,
    timed: int = 5,
    use_s8_wave3: bool = True,
    use_cudagraph: bool = True,
    check_cooldown_recompiles: bool = True,
) -> dict[str, Any]:
    """Fast standalone `S8` 3-stage timing, peak VRAM, & zero-recompile cooldown pilot."""
    from second_opt.vos.train_vos import set_lr_scale

    device = torch.device("cuda")
    results: dict[str, Any] = {}

    for name in spec_names:
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats(device)

        bundle = build_champion_stack(
            name,
            total_steps=100,
            batch_size=int(batch_size),
            t_len=int(t_len),
            device=device,
            seed=42,
            use_s8_wave3=use_s8_wave3,
            use_cudagraph=use_cudagraph,
        )
        model = bundle.model
        raw_model = bundle.raw_model
        opt = bundle.optimizer
        crit = bundle.criterion
        zclip = bundle.zclip
        spec = bundle.spec
        has_step_async = hasattr(opt, "step_async")

        model.train()
        set_lr_scale(opt, 1.0)
        stage_ms: dict[str, float] = {}
        stage_recompiles: dict[str, int] = {}

        class _SynthBatch:
            def __init__(self, sz: int) -> None:
                self.frames = torch.randn(batch_size, t_len, 3, sz, sz, device=device, dtype=torch.bfloat16)
                pm = torch.zeros(batch_size, 1, sz, sz, device=device, dtype=torch.bfloat16)
                pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
                self.prompt_mask = pm
                self.target_masks = pm.unsqueeze(1).expand(batch_size, t_len, 1, sz, sz).contiguous()
                self.valid_frame_mask = torch.ones(batch_size, t_len, device=device, dtype=torch.bool)
                self.ignore_pixel_mask = None
                self.sample_weights = torch.ones(batch_size, device=device, dtype=torch.float32)

        for sz in img_sizes:
            b_in = _SynthBatch(int(sz))
            times: list[float] = []
            c_after_warm = 0
            for it in range(warmup + timed):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                if it >= warmup:
                    ev0.record()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(b_in.frames, b_in.prompt_mask, return_aux=True)
                    loss, _ = compute_arch_step_loss(
                        crit,
                        out,
                        b_in,
                        corr_aux_weight=0.10,
                        saliency_loss_weight=spec.saliency_loss_weight,
                        saliency_hard_bg_k=spec.saliency_hard_bg_k,
                        pointrend_weight=spec.pointrend_weight,
                    )
                loss.backward()
                zclip.clip(raw_model.parameters())
                if has_step_async:
                    opt.step_async()
                else:
                    opt.step()
                if it == warmup - 1:
                    torch.cuda.synchronize(device)
                    c_after_warm = dynamo_compile_count()
                if it >= warmup:
                    ev1.record()
                    ev1.synchronize()
                    times.append(float(ev0.elapsed_time(ev1)))
            stage_ms[str(sz)] = round(statistics.median(times), 3)
            stage_recompiles[str(sz)] = int(dynamo_compile_count() - c_after_warm)

        # Measure dense SPRINT cooldown speed at the final resolution for exact iso-time calibration!
        c0_cd = dynamo_compile_count()
        if spec.sprint_dense_cooldown_frac > 0.0 and is_sprint_active(raw_model):
            b_dn = _SynthBatch(int(img_sizes[-1]))
            set_sprint_active(raw_model, False)
            dn_times: list[float] = []
            dn_warm = max(2, min(warmup, 2))
            dn_timed = max(3, min(timed, 3))
            for it in range(dn_warm + dn_timed):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                if it >= dn_warm:
                    ev0.record()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(b_dn.frames, b_dn.prompt_mask, return_aux=True)
                    loss, _ = compute_arch_step_loss(
                        crit,
                        out,
                        b_dn,
                        corr_aux_weight=0.10,
                        saliency_loss_weight=spec.saliency_loss_weight,
                        saliency_hard_bg_k=spec.saliency_hard_bg_k,
                        pointrend_weight=spec.pointrend_weight,
                    )
                loss.backward()
                zclip.clip(raw_model.parameters())
                if has_step_async:
                    opt.step_async()
                else:
                    opt.step()
                if it >= dn_warm:
                    ev1.record()
                    ev1.synchronize()
                    dn_times.append(float(ev0.elapsed_time(ev1)))
            stage_ms[f"{int(img_sizes[-1])}_dense"] = round(statistics.median(dn_times), 3)

        cooldown_recompiles = 0
        if check_cooldown_recompiles:
            b_cd = _SynthBatch(int(img_sizes[-1]))
            set_cooldown_bf16(raw_model, enabled=False, optimizer=opt, flush_okls=True)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(b_cd.frames, b_cd.prompt_mask, return_aux=True)
                    loss, _ = compute_arch_step_loss(
                        crit,
                        out,
                        b_cd,
                        corr_aux_weight=0.10,
                        saliency_loss_weight=spec.saliency_loss_weight,
                        saliency_hard_bg_k=spec.saliency_hard_bg_k,
                        pointrend_weight=spec.pointrend_weight,
                    )
                loss.backward()
                zclip.clip(raw_model.parameters())
                if has_step_async:
                    opt.step_async()
                else:
                    opt.step()
            torch.cuda.synchronize(device)
            cooldown_recompiles = int(dynamo_compile_count() - c0_cd)

        cg_stats = _get_active_cudagraph_stats(raw_model)
        peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        curr = spec.progres_cfg()
        blended_3st = _compute_blended_stage_ms(
            curr, stage_ms, sprint_dense_cooldown_frac=spec.sprint_dense_cooldown_frac
        )
        results[name] = {
            "compliance": bundle.compliance,
            "fp8_conversion": bundle.fp8_conversion,
            "stage_median_ms": stage_ms,
            "blended_3stage_ms": blended_3st,
            "stage_steady_recompiles": stage_recompiles,
            "cooldown_recompiles": cooldown_recompiles,
            "cudagraph_stats": {
                k: v for k, v in cg_stats.items() if k != "stage_keys"
            },
            "peak_vram_gib": peak_vram_gib,
        }
        _clear_active_cudagraphs(raw_model, crit)
        del bundle, model, raw_model, opt, crit, zclip
        torch.cuda.empty_cache()
        gc.collect()

    return results


def run_champion_iso_time_arm(
    spec_name: str,
    *,
    steps: int | None = None,
    budget_s: float | None = None,
    batch_size: int = 4,
    t_len: int = 8,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    val_max_batches: int | None = None,
    augment: bool = True,
    use_s8_wave3: bool = True,
    use_cudagraph: bool = True,
    tmp_dir: str | Path = DEFAULT_CHAMP_TMP_DIR,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute one Grand Champion `S8` + W1-winners iso-time Dual-Val arm (zero checkpoints)."""
    from second_opt.vos.train_vos import set_lr_scale

    if spec_name not in CHAMPION_SHOWDOWN_SPECS:
        raise ValueError(
            f"Unknown champion arm {spec_name!r}. Choices: {sorted(CHAMPION_SHOWDOWN_SPECS)}"
        )
    if steps is None and budget_s is None:
        raise ValueError("Specify either --steps <N> or --budget-s <seconds>")

    spec = CHAMPION_SHOWDOWN_SPECS[spec_name]
    tmp_path = _ensure_clean_shm_tmp(tmp_dir)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    calib_stage_ms: dict[str, float] | None = None
    blended_calib_ms: float | None = None

    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        curr = spec.progres_cfg()
        unique_sz = tuple(sorted({st.img_size for st in curr.stages}))
        pilot = run_champion_pilot_timing(
            (spec_name,),
            img_sizes=unique_sz,
            batch_size=int(batch_size),
            t_len=int(t_len),
            warmup=3,
            timed=5,
            use_s8_wave3=use_s8_wave3,
            use_cudagraph=use_cudagraph,
            check_cooldown_recompiles=False,
        )[spec_name]
        calib_stage_ms = pilot["stage_median_ms"]
        blended_calib_ms = _compute_blended_stage_ms(
            curr, calib_stage_ms, sprint_dense_cooldown_frac=spec.sprint_dense_cooldown_frac
        )
        assert blended_calib_ms is not None
        total_steps = max(20, int(math.floor((float(budget_s) * 1000.0) / max(1.0, blended_calib_ms))))

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    bundle = build_champion_stack(
        spec,
        total_steps=total_steps,
        batch_size=int(batch_size),
        t_len=int(t_len),
        device=device,
        seed=int(seed),
        use_s8_wave3=use_s8_wave3,
        use_cudagraph=use_cudagraph,
    )
    prefetcher = _build_train_prefetcher(
        train_manifest, batch_size=batch_size, device=device, seed=seed, augment=augment
    )

    model = bundle.model
    raw_model = bundle.raw_model
    criterion = bundle.criterion
    optimizer = bundle.optimizer
    zclip = bundle.zclip
    averagers = bundle.averagers
    sched = bundle.schedule
    curriculum = bundle.curriculum
    has_step_async = hasattr(optimizer, "step_async")

    sprint_dense_start = (
        total_steps - max(1, int(round(spec.sprint_dense_cooldown_frac * total_steps))) + 1
        if spec.sprint_dense_cooldown_frac > 0.0
        else total_steps + 1
    )
    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_sprint_dense_cooldown = False
    in_bf16_cooldown = False
    c_before_sprint_cd = 0
    c_before_bf16_cd = 0
    sprint_cooldown_recompiles = 0
    bf16_cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None

    stage_step_ms: dict[int, list[float]] = {st.img_size: [] for st in curriculum.stages}
    stage_steady_recompiles: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_seen_steps: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_lock_compile: dict[int, int] = {}

    losses: list[float] = []
    sal_losses: list[float] = []
    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            lr_scale = compute_lr_scale(sched, step, total_steps)
            set_lr_scale(optimizer, lr_scale)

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

            # 20% SPRINT dense cooldown (sparse -> 100% dense, 0 Dynamo recompiles!)
            if (not in_sprint_dense_cooldown) and step >= sprint_dense_start and is_sprint_active(raw_model):
                c_before_sprint_cd = dynamo_compile_count()
                set_sprint_active(raw_model, False)
                in_sprint_dense_cooldown = True

            # Step-90% BF16 cooldown (MXFP8 -> BF16 + OKLS refresh, 0 Dynamo recompiles!)
            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                if in_sprint_dense_cooldown:
                    sprint_cooldown_recompiles = dynamo_compile_count() - c_before_sprint_cd
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = set_cooldown_bf16(
                    raw_model, enabled=False, optimizer=optimizer, flush_okls=True
                )
                in_bf16_cooldown = True

            batch = resize_batch_for_stage(prefetcher.next_batch(), cur_sz)

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, return_aux=True)
                loss, extra_m = compute_arch_step_loss(
                    criterion,
                    out,
                    batch,
                    corr_aux_weight=sc["corr_aux_weight"],
                    saliency_loss_weight=spec.saliency_loss_weight,
                    saliency_hard_bg_k=spec.saliency_hard_bg_k,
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
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {spec_name} at step {step} ({cur_sz}^2): {loss_f}")
            losses.append(loss_f)
            if "sal_loss" in extra_m:
                sal_losses.append(float(extra_m["sal_loss"]))

            stage_seen_steps[cur_sz] += 1
            seen = stage_seen_steps[cur_sz]
            if seen == 2:
                stage_lock_compile[cur_sz] = dynamo_compile_count()
            elif seen > 2:
                if cur_sz in stage_lock_compile and not in_bf16_cooldown and not in_sprint_dense_cooldown:
                    stage_steady_recompiles[cur_sz] = max(
                        stage_steady_recompiles[cur_sz],
                        dynamo_compile_count() - stage_lock_compile[cur_sz],
                    )
                if not in_bf16_cooldown and not in_sprint_dense_cooldown:
                    stage_step_ms[cur_sz].append(step_ms)

        if in_sprint_dense_cooldown and not in_bf16_cooldown:
            sprint_cooldown_recompiles = dynamo_compile_count() - c_before_sprint_cd
        if in_bf16_cooldown:
            bf16_cooldown_recompiles = dynamo_compile_count() - c_before_bf16_cd
    finally:
        prefetcher.close()

    torch.cuda.synchronize(device)
    train_wall_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    cg_stats = _get_active_cudagraph_stats(raw_model)

    # Free training CUDA graph pools cleanly before full 1,883-clip Dual-Val!
    _clear_active_cudagraphs(raw_model, criterion)
    torch.cuda.empty_cache()

    dual_val_res: dict[str, Any] | None = None
    if not skip_val:
        dual_val_res = evaluate_full_dual_val(
            raw_model,
            criterion=criterion,
            averagers=averagers,
            primary_manifest=primary_val_manifest,
            custom_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            max_batches=val_max_batches,
            device=device,
        )

    total_wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": spec_name,
        "arch_kind": spec.arch_kind,
        "description": spec.description,
        "schedule": spec.schedule_name,
        "progres": spec.progres_name,
        "sprint_dense_cooldown_frac": spec.sprint_dense_cooldown_frac,
        "total_steps": total_steps,
        "budget_s": budget_s,
        "batch_size": batch_size,
        "t_len": t_len,
        "seed": seed,
        "use_s8_wave3": use_s8_wave3,
        "use_cudagraph": use_cudagraph,
        "compliance": bundle.compliance,
        "fp8_conversion": bundle.fp8_conversion,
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
        "sprint_cooldown_recompiles": int(sprint_cooldown_recompiles),
        "bf16_cooldown_recompiles": int(bf16_cooldown_recompiles),
        "cooldown_info": cooldown_info,
        "cudagraph_stats": {k: v for k, v in cg_stats.items() if k != "stage_keys"},
        "train_wall_s": round(train_wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "all_finite": True,
        "loss_step_1": round(losses[0], 6),
        "loss_last_10_mean": round(statistics.fmean(losses[-min(10, len(losses)) :]), 6),
        "sal_loss_last_10_mean": (
            round(statistics.fmean(sal_losses[-min(10, len(sal_losses)) :]), 6) if sal_losses else None
        ),
        "tiny_object_JF": _extract_tiny_object_summary(dual_val_res),
        "dual_val": dual_val_res,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 2 W2 Wave 2 Grand Champion S8 Iso-Time Showdown")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--pilot-timing", action="store_true")
    p.add_argument(
        "--arms",
        type=str,
        default="champ1_sprint_2h2g4a_cd20,champ2_sprint_2h4g2a_cd20,champ3_deltatok_v5_cg_w1",
    )
    p.add_argument(
        "--arm",
        type=str,
        default="champ1_sprint_2h2g4a_cd20",
        choices=sorted(CHAMPION_SHOWDOWN_SPECS),
    )
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--budget-s", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--t-len", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-cudagraph", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        rep = run_champion_dry_run_audit()
        txt = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(txt + "\n")
        print(txt)
        return 0

    if args.pilot_timing:
        names = [s.strip() for s in args.arms.split(",") if s.strip()]
        rep = run_champion_pilot_timing(
            names,
            img_sizes=(256, 384, 512),
            batch_size=int(args.batch_size),
            t_len=int(args.t_len),
            use_cudagraph=(not args.no_cudagraph),
        )
        txt = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(txt + "\n")
        print(txt)
        return 0

    res = run_champion_iso_time_arm(
        args.arm,
        steps=args.steps,
        budget_s=args.budget_s,
        batch_size=int(args.batch_size),
        t_len=int(args.t_len),
        seed=int(args.seed),
        val_batch_size=int(args.val_batch_size),
        val_max_batches=args.val_max_batches,
        use_cudagraph=(not args.no_cudagraph),
        skip_val=bool(args.skip_val),
    )
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n")
    print(txt)
    return 0


__all__ = [
    "CHAMPION_SHOWDOWN_SPECS",
    "build_champion_stack",
    "run_champion_dry_run_audit",
    "run_champion_iso_time_arm",
    "run_champion_pilot_timing",
]

if __name__ == "__main__":
    raise SystemExit(main())
