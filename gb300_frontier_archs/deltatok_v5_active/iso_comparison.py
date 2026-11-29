#!/usr/bin/env python3
"""Track 2 Workstream 2 — Unified Iso-Time Dual-Val Comparison Adapter (`DeltaTok-v5-Active` & `SPRINT-VOS`).

Wires ALL three frontier architecture candidates + dense anchor into the exact shared Track 2
`S7` Pure Lossless acceleration stack (`gb300_speedup_lab`) and strict `t=0 -> t=1..T-1`
Dual-Val evaluator (`gb300_frontier_archs/transfer_ablations/dual_val.py`):
  1. `deltatok_v5_active_2048_l8`: `~397.25M`, `80` Tier-1 mats (`1.0000x` 8-GPU ZeRO-1),
     `12.5%` active `32x32` tokens, `--fp8-min-features 1024` (`48` FP8 / `32` BF16),
     `scale_mode="mup_okls_anchored"` (`mup_d_ref=2048`), Hard-BG-Aware `L_sal` (`w_sal=0.08`).
  2. `corrgdn2_sprint_2h2g4a_2048_l8`: Prompt-Protected `SPRINT-VOS` (`H-G-A-A-G-A-A-H`,
     `~396.60M`, `48` Tier-1 mats, `1.0000x` 8-GPU ZeRO-1, `keep_ratio=0.5`, `salient_frac=0.875`,
     15% dense WSD cooldown via `set_sprint_active(model, False)` with `0` recompiles).
  3. `corrgdn2_sprint_2h4g2a_2048_l8`: SPRINT `3:1` (`H-G-G-A-G-G-A-H`, `~396.82M`, 15% dense cooldown).
  4. `corrgdn2_v2_2048_l8`: Dense `S7` Pure Lossless anchor (`~396.60M`).

Zero edits to `b300_400m_scratch/`, `gb300_speedup_lab/`, or `transfer_ablations/`.
Zero checkpoints saved on `/home` (all transient scratch strictly in `/dev/shm/gb300_tmp`).

Examples:
    # 1. Zero-GPU dry-run compliance, FP8 count, optimizer routing, & MXFP8 geometry audit:
    "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/iso_comparison.py --dry-run

    # 2. Fast standalone step timing & VRAM pilot (<45s under gpu_lock.sh):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/iso_comparison.py \
      --pilot-timing --arms deltatok_v5_active_2048_l8,corrgdn2_sprint_2h2g4a_2048_l8

    # 3. Full iso-time Dual-Val run (STRICTLY AFTER Pre-Experiment Bug Gate sign-off!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/iso_comparison.py \
      --arm deltatok_v5_active_2048_l8 --budget-s 180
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.sprint_vos import (
    build_corrgdn2_sprint_2048_l8,
    build_corrgdn2_sprint_2h4g2a_2048_l8,
    is_sprint_active,
    set_sprint_active,
)
from gb300_speedup_lab.integration.stacked_speedups import SpeedupContext, apply_stage
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
)

from gb300_frontier_archs.deltatok_v5_active.model import (
    DeltaTokV5ActiveModel,
    build_deltatok_v5_active_2048_l8,
    verify_deltatok_mxfp8_geometry,
)
from gb300_frontier_archs.deltatok_v5_active.saliency_active import compute_saliency_loss
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
    S7_LOSSLESS_CORE_NO_EMA,
    audit_model_compliance,
    inspect_optimizer_hyperparams,
    tag_gdn2_gates_no_wd,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    PROGRES_PRESETS,
    SCHEDULE_PRESETS,
    DualAveragerTracker,
    ProgResCurriculum,
    ScheduleConfig,
    compute_lr_scale,
    resize_batch_for_stage,
    validate_progres_geometry,
)

DEFAULT_TMP_DIR = "/dev/shm/gb300_tmp/deltatok_v5_active"
TINY_OBJECT_BENCHMARKS: tuple[str, ...] = ("SA-V", "sav", "fred", "aot", "AOT", "FRED")


@dataclass(frozen=True)
class ArchComparisonSpec:
    """Declarative specification for one Track 2 W2 iso-time architecture candidate."""

    name: str
    description: str
    arch_kind: str  # "deltatok_v5_active" | "sprint_2h2g4a" | "sprint_2h4g2a" | "corrgdn2_dense"
    schedule_name: str = "sqrt_wsd_22"
    progres_name: str = "two_stage_40_60"
    averager_mode: str = "paired"
    # FP8 & Saliency / SPRINT specifics
    fp8_min_in_features: int = 1024
    fp8_min_m: int = 4096
    saliency_loss_weight: float = 0.0
    saliency_hard_bg_k: int = 32
    pointrend_weight: float = 0.25
    sprint_keep_ratio: float = 0.50
    sprint_salient_frac: float = 0.875
    sprint_dense_cooldown_frac: float = 0.0
    # Optimizer (`gen7_optimizer_spec.md §3.3` + Horizon-Law WD)
    mlp_scale_mode: str = "mup_okls"
    aux_conv_scale_mode: str = "mup_okls"
    mup_d_ref: int = 2048
    attn_lr: float = 0.030
    attn_wd: float = 0.015
    aux_lr: float = 0.0009
    embed_wd: float = 0.020
    mlp_lr: float = 0.00105
    mlp_wd: float = 0.043
    aux_conv_lr: float = 0.001
    aux_conv_wd: float = 0.030
    aux_corr_lr_scale: float = 1.5
    nesterov_alpha: float = 0.5
    gdn2_gate_no_wd: bool = False

    def schedule_cfg(self) -> ScheduleConfig:
        return SCHEDULE_PRESETS[self.schedule_name]

    def progres_cfg(self) -> ProgResCurriculum:
        return PROGRES_PRESETS[self.progres_name]


ARCH_COMPARISON_SPECS: dict[str, ArchComparisonSpec] = {
    "deltatok_v5_active_2048_l8": ArchComparisonSpec(
        name="deltatok_v5_active_2048_l8",
        description=(
            "DeltaTok-v5-Active (~397.3M, 80 Tier-1 mats, 1.0000x 8-GPU ZeRO-1): "
            "8L d_lo=2048 (H-G-A-A x2) + 4L d_hi=512 + 12.5% Hard-BG-Aware active 32x32 tokens "
            "+ L_sal (w=0.08) + --fp8-min-features 1024 (48 FP8 / 32 BF16) + mup_okls_anchored(2048)"
        ),
        arch_kind="deltatok_v5_active",
        fp8_min_in_features=1024,
        fp8_min_m=2048,
        saliency_loss_weight=0.08,
        saliency_hard_bg_k=32,
        pointrend_weight=0.25,
        mlp_scale_mode="mup_okls_anchored",
        aux_conv_scale_mode="mup_okls_anchored",
        mup_d_ref=2048,
        gdn2_gate_no_wd=True,
    ),
    "corrgdn2_sprint_2h2g4a_2048_l8": ArchComparisonSpec(
        name="corrgdn2_sprint_2h2g4a_2048_l8",
        description=(
            "Prompt-Protected SPRINT-VOS H-G-A-A-G-A-A-H (~396.6M, 48 Tier-1 mats, 1.0000x 8-GPU ZeRO-1): "
            "50% static-BG patchout on blocks[1..6] + 100% dense blk0/blk7/prefix/t=0 + 15% dense WSD cooldown"
        ),
        arch_kind="sprint_2h2g4a",
        fp8_min_in_features=1024,
        fp8_min_m=4096,
        sprint_keep_ratio=0.50,
        sprint_salient_frac=0.875,
        sprint_dense_cooldown_frac=0.15,
        gdn2_gate_no_wd=True,
    ),
    "corrgdn2_sprint_2h4g2a_2048_l8": ArchComparisonSpec(
        name="corrgdn2_sprint_2h4g2a_2048_l8",
        description=(
            "Prompt-Protected SPRINT-VOS 3:1 H-G-G-A-G-G-A-H (~396.8M, 48 Tier-1 mats, 1.0000x 8-GPU ZeRO-1): "
            "50% static-BG patchout on blocks[1..6] + 15% dense WSD cooldown"
        ),
        arch_kind="sprint_2h4g2a",
        fp8_min_in_features=1024,
        fp8_min_m=4096,
        sprint_keep_ratio=0.50,
        sprint_salient_frac=0.875,
        sprint_dense_cooldown_frac=0.15,
        gdn2_gate_no_wd=True,
    ),
    "corrgdn2_v2_2048_l8": ArchComparisonSpec(
        name="corrgdn2_v2_2048_l8",
        description="Dense S7 Pure Lossless Baseline Anchor: corrgdn2_v2_2048_l8 (~396.6M, 48 Tier-1 mats)",
        arch_kind="corrgdn2_dense",
        fp8_min_in_features=1024,
        fp8_min_m=4096,
    ),
}


@dataclass
class ArchStackBundle:
    """Complete initialized Track 2 W2 architecture stack ready for training, timing, & Dual-Val."""

    spec: ArchComparisonSpec
    model: nn.Module
    raw_model: nn.Module
    criterion: Any
    optimizer: Any
    zclip: Any
    averagers: DualAveragerTracker
    partition: Any
    sharding: Any
    schedule: ScheduleConfig
    curriculum: ProgResCurriculum
    compliance: dict[str, Any]
    geometry: list[dict[str, Any]]
    opt_hyperparams: dict[str, Any]
    fp8_conversion: dict[str, int]
    features: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _instantiate_arch_model(
    spec: ArchComparisonSpec,
    *,
    t_len: int = 8,
    img_size: int = 512,
    hyena_backend: str = "triton",
) -> nn.Module:
    from second_opt.vos.models import build_vos_model

    if spec.arch_kind == "deltatok_v5_active":
        return build_deltatok_v5_active_2048_l8(
            t_len=int(t_len),
            img_size=int(img_size),
            hyena_backend=hyena_backend,
            grad_checkpoint=False,
            hard_bg_k=int(spec.saliency_hard_bg_k),
        )
    if spec.arch_kind == "sprint_2h2g4a":
        return build_corrgdn2_sprint_2048_l8(
            t_len=int(t_len),
            img_size=int(img_size),
            keep_ratio=float(spec.sprint_keep_ratio),
            salient_frac=float(spec.sprint_salient_frac),
            apply_sprint=True,
            hyena_backend=hyena_backend,
            grad_checkpoint=False,
            fov_norm_rope=True,
        )
    if spec.arch_kind == "sprint_2h4g2a":
        return build_corrgdn2_sprint_2h4g2a_2048_l8(
            t_len=int(t_len),
            img_size=int(img_size),
            keep_ratio=float(spec.sprint_keep_ratio),
            salient_frac=float(spec.sprint_salient_frac),
            apply_sprint=True,
            hyena_backend=hyena_backend,
            grad_checkpoint=False,
            fov_norm_rope=True,
        )
    if spec.arch_kind == "corrgdn2_dense":
        return build_vos_model(
            "corrgdn2_v2_2048_l8",
            t_len=int(t_len),
            img_size=int(img_size),
            hyena_backend=hyena_backend,
            grad_checkpoint=False,
            fov_norm_rope=True,
        )
    raise ValueError(f"Unknown arch_kind={spec.arch_kind!r}")


def _propagate_aux_conv_scale_mode(optimizer: Any, scale_mode: str, mup_d_ref: int) -> int:
    """Propagate `mup_okls_anchored` + `mup_d_ref` to `aux_conv_opt` before `unified_aux_conv_normuon`."""
    aux_opt = getattr(optimizer, "aux_opt", None)
    subs = list(getattr(aux_opt, "sub_optimizers", [aux_opt] if aux_opt is not None else []))
    updated = 0
    for sub in subs:
        if hasattr(sub, "scale_mode") and hasattr(sub, "mup_d_ref"):
            sub.scale_mode = str(scale_mode)
            sub.mup_d_ref = int(mup_d_ref)
            updated += 1
    return updated


def build_arch_stack(
    spec: ArchComparisonSpec | str,
    *,
    total_steps: int,
    batch_size: int = 4,
    t_len: int = 8,
    device: torch.device | str = "cuda",
    seed: int = 42,
    use_s7_lossless: bool = True,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
    schedule_override: str | None = None,
    progres_override: str | None = None,
    averager_override: str | None = None,
) -> ArchStackBundle:
    """Build one Track 2 W2 architecture candidate accelerated uniformly by `S7` Pure Lossless."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import GPUZClip, create_vos_optimizer

    base_spec = ARCH_COMPARISON_SPECS[spec] if isinstance(spec, str) else spec
    eff_sched_name = schedule_override or base_spec.schedule_name
    eff_progres_name = progres_override or base_spec.progres_name
    eff_avg_mode = averager_override or base_spec.averager_mode

    sched = SCHEDULE_PRESETS[eff_sched_name]
    curriculum = PROGRES_PRESETS[eff_progres_name]
    curriculum.validate_with_schedule(sched)

    if base_spec.arch_kind == "deltatok_v5_active":
        geom = verify_deltatok_mxfp8_geometry(
            img_sizes=tuple(sorted({st.img_size for st in curriculum.stages})),
            t_lens=(int(t_len),),
            batch_size=int(batch_size),
            n_prefix=8,
        )
    else:
        geom = validate_progres_geometry(curriculum, batch_size=batch_size, t_len=t_len, n_prefix=8)

    dev = torch.device(device)
    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # Build uniform S7 Pure Lossless feature list
    features: list[str] = []
    if use_s7_lossless:
        for f in S7_LOSSLESS_CORE_NO_EMA:
            # SPRINT-VOS and DeltaTok-v5-Active natively run flat register concat across consecutive G/A blocks
            if f == "gaa_flat_concat" and base_spec.arch_kind != "corrgdn2_dense":
                continue
            features.append(f)

    # 1. Instantiate model (`fov_norm_rope=True`, `n_prefix=8`)
    raw_model = _instantiate_arch_model(
        base_spec,
        t_len=int(t_len),
        img_size=512,
        hyena_backend="triton" if dev.type == "cuda" else "pytorch",
    ).to(dev)

    ctx = SpeedupContext(enabled=features, model=raw_model)

    # 2. Stage pre_fp8
    apply_stage("pre_fp8", ctx)
    raw_model = ctx.model

    # 3. MXFP8 trunk conversion honoring exact `--fp8-min-features 1024` (`48` FP8 / `32` BF16 on DeltaTok!)
    fp8_conv = {"converted": 0, "skipped": 0}
    if fp8_enabled:
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=int(base_spec.fp8_min_m),
            min_dim=int(getattr(raw_model.config, "min_matrix_dim", 512)),
            min_in_features=int(base_spec.fp8_min_in_features),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        fp8_conv = convert_vos_trunk_to_fp8(raw_model, fp8_cfg)

    # 4. Stage fp8 + post_fp8_pre_partition
    apply_stage("fp8", ctx)
    apply_stage("post_fp8_pre_partition", ctx)
    raw_model = ctx.model

    # Optional Transfer Audit §3 GDN2 zero-init gate no_wd tagging BEFORE partition_vos_model
    gdn2_tagged = tag_gdn2_gates_no_wd(raw_model) if base_spec.gdn2_gate_no_wd else 0

    # 5. Partition + Compliance Audit + ShardingPlan
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    ctx.partition = partition
    ctx.sharding = sharding

    if channels_last_2d and hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    apply_stage("post_partition_pre_opt", ctx)

    # 6. Build `hyb_norokls_normuon_v3` with exact `scale_mode` (`mup_okls_anchored`, `mup_d_ref=2048` on DeltaTok!)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(base_spec.mlp_lr),
        "mlp_wd": float(base_spec.mlp_wd),
        "mlp_ns_precond": "aol",
        "mlp_scale_mode": str(base_spec.mlp_scale_mode),
        "mup_d_ref": int(base_spec.mup_d_ref),
        "aux_conv_lr": float(base_spec.aux_conv_lr),
        "aux_conv_wd": float(base_spec.aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": float(base_spec.aux_corr_lr_scale),
        "nesterov_alpha": float(base_spec.nesterov_alpha),
        "sketch_seed": int(seed),
    }
    ctx.optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(base_spec.attn_lr),
        aux_lr=float(base_spec.aux_lr),
        weight_decay=float(base_spec.attn_wd),
        embed_weight_decay=float(base_spec.embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    aux_scale_updated = _propagate_aux_conv_scale_mode(
        ctx.optimizer, base_spec.aux_conv_scale_mode, base_spec.mup_d_ref
    )

    # 7. Locked R6* VOSLoss v2 (with PointRend weight enabled cleanly when model emits point_logits!)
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
        pointrend_weight=float(base_spec.pointrend_weight),
    )
    criterion.set_ohem_top_frac(0.35)
    ctx.criterion = criterion
    ctx.zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)

    # 8. Post-opt S7 speedups (unified_aux_conv_normuon -> dual_stream_cg_opt -> opt_wave2 -> fused_zclip)
    apply_stage("post_opt_pre_compile", ctx)

    # 9. Paired EMA + LateTailSWA tracker
    averagers = DualAveragerTracker(
        raw_model,
        mode=eff_avg_mode,
        total_steps=int(total_steps),
        ema_sigmas=(0.025, 0.060, 0.105),
        ema_update_every=4,
        swa_presets=("swa_85", "swa_90"),
        sharding=sharding,
        swa_dtype=torch.bfloat16,
    )

    # 10. Stage compile (regional_compile — strictly LAST!)
    apply_stage("compile", ctx)

    opt_hp = inspect_optimizer_hyperparams(ctx.optimizer)
    mlp_opt = getattr(getattr(ctx.optimizer, "matrix_opt", None), "mlp_opt", None)
    opt_hp["mlp_scale_mode"] = str(getattr(mlp_opt, "scale_mode", "unknown"))
    opt_hp["mlp_mup_d_ref"] = int(getattr(mlp_opt, "mup_d_ref", 0))
    opt_hp["aux_conv_scale_mode_propagated"] = int(aux_scale_updated)

    ctx.meta["fp8_conversion"] = fp8_conv
    ctx.meta["gdn2_gates_no_wd_tagged"] = gdn2_tagged
    ctx.meta["use_s7_lossless"] = bool(use_s7_lossless)
    ctx.meta["schedule_name"] = eff_sched_name
    ctx.meta["progres_name"] = eff_progres_name

    return ArchStackBundle(
        spec=base_spec,
        model=ctx.model,
        raw_model=raw_model,
        criterion=ctx.criterion,
        optimizer=ctx.optimizer,
        zclip=ctx.zclip,
        averagers=averagers,
        partition=partition,
        sharding=sharding,
        schedule=sched,
        curriculum=curriculum,
        compliance=compliance,
        geometry=geom,
        opt_hyperparams=opt_hp,
        fp8_conversion=fp8_conv,
        features=features,
        meta=ctx.meta,
    )


def compute_arch_step_loss(
    criterion: Any,
    out: dict[str, Any],
    batch: Any,
    *,
    corr_aux_weight: float = 0.10,
    saliency_loss_weight: float = 0.0,
    saliency_hard_bg_k: int = 32,
    pointrend_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified VOS + corr_aux + PointRend + Hard-BG-Aware `L_sal` training loss."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp

    sig = inspect.signature(criterion.forward).parameters
    extra: dict[str, Any] = {}
    corr_aux = out.get("corr_aux")
    if corr_aux:
        corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
        if "corr_aux_dict" in sig:
            extra["corr_aux_dict"] = corr_aux
            extra["corr_aux_weight"] = float(corr_aux_weight)
    if "point_logits" in sig and out.get("point_logits") is not None and out.get("point_coords") is not None:
        extra["point_logits"] = out["point_logits"]
        extra["point_coords"] = out["point_coords"]
        if "point_valid" in sig and out.get("point_valid") is not None:
            extra["point_valid"] = out["point_valid"]
        if "pointrend_weight" in sig:
            extra["pointrend_weight"] = float(pointrend_weight)

    loss, metrics = criterion(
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

    extra_metrics: dict[str, float] = dict(metrics) if isinstance(metrics, dict) else {}
    if float(saliency_loss_weight) > 0.0 and out.get("sal_logits") is not None:
        sal_loss = compute_saliency_loss(
            out["sal_logits"],
            batch.target_masks,
            p_warp_max=out.get("sal_p_warp_max"),
            valid_frame_mask=batch.valid_frame_mask,
            sample_weights=batch.sample_weights,
            hard_bg_k=int(saliency_hard_bg_k),
        )
        loss = loss + float(saliency_loss_weight) * sal_loss
        extra_metrics["sal_loss"] = float(sal_loss.detach().item())
    return loss, extra_metrics


def _extract_tiny_object_summary(dual_val_res: dict[str, Any] | None) -> dict[str, float]:
    """Pull key tiny-object domain J&F slices (`SA-V`, `fred`, `aot`) from Dual-Val summary."""
    if not dual_val_res:
        return {}
    headline = dual_val_res.get("headline", {})
    pri_tag = headline.get("best_pri_raw_tag", "live")
    cust_tag = headline.get("best_cust_raw_tag", "live")
    wsets = dual_val_res.get("weight_sets", {})
    out: dict[str, float] = {}
    for split_key, tag in (("primary", pri_tag), ("custom", cust_tag)):
        per_ds = wsets.get(tag, {}).get(split_key, {}).get("per_dataset_JF", {})
        for k, v in per_ds.items():
            kl = k.lower()
            if any(tok in kl for tok in ("sa-v", "sav", "fred", "aot")):
                out[f"{split_key}:{k}"] = round(float(v), 6)
    return out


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


def run_pilot_timing_benchmark(
    spec_names: Sequence[str] = ("deltatok_v5_active_2048_l8", "corrgdn2_sprint_2h2g4a_2048_l8"),
    *,
    img_sizes: Sequence[int] = (384, 512),
    batch_size: int = 4,
    t_len: int = 8,
    warmup: int = 3,
    timed: int = 5,
    use_s7_lossless: bool = True,
    check_cooldown_recompiles: bool = True,
) -> dict[str, Any]:
    """Fast synthetic-batch step timing, peak VRAM, & zero-recompile cooldown pilot (<45s)."""
    from second_opt.vos.train_vos import set_lr_scale

    device = torch.device("cuda")
    results: dict[str, Any] = {}

    for name in spec_names:
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats(device)

        bundle = build_arch_stack(
            name,
            total_steps=100,
            batch_size=int(batch_size),
            t_len=int(t_len),
            device=device,
            seed=42,
            use_s7_lossless=use_s7_lossless,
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

        # Verify 0 recompiles on SPRINT dense cooldown & FP8 -> BF16 cooldown at max resolution!
        cooldown_recompiles = 0
        if check_cooldown_recompiles:
            b_cd = _SynthBatch(int(img_sizes[-1]))
            c0 = dynamo_compile_count()
            if spec.sprint_dense_cooldown_frac > 0.0 and is_sprint_active(raw_model):
                set_sprint_active(raw_model, False)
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
            cooldown_recompiles = int(dynamo_compile_count() - c0)

        peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        blended = (
            round(0.40 * stage_ms["384"] + 0.60 * stage_ms["512"], 3)
            if ("384" in stage_ms and "512" in stage_ms)
            else None
        )
        results[name] = {
            "compliance": bundle.compliance,
            "fp8_conversion": bundle.fp8_conversion,
            "opt_hyperparams": bundle.opt_hyperparams,
            "stage_median_ms": stage_ms,
            "blended_40_60_ms": blended,
            "stage_steady_recompiles": stage_recompiles,
            "cooldown_recompiles": cooldown_recompiles,
            "peak_vram_gib": peak_vram_gib,
        }
        del bundle, model, raw_model, opt, crit, zclip
        torch.cuda.empty_cache()
        gc.collect()

    return results


def run_iso_time_arch_arm(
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
    use_s7_lossless: bool = True,
    schedule_override: str | None = None,
    progres_override: str | None = None,
    averager_override: str | None = None,
    tmp_dir: str | Path = DEFAULT_TMP_DIR,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Run one iso-time OR fixed-step Track 2 W2 architecture arm + strict Dual-Val evaluation."""
    from second_opt.vos.train_vos import set_lr_scale

    if spec_name not in ARCH_COMPARISON_SPECS:
        raise ValueError(f"Unknown arch spec {spec_name!r}. Choices: {sorted(ARCH_COMPARISON_SPECS)}")
    if steps is None and budget_s is None:
        raise ValueError("Specify either --steps <N> or --budget-s <seconds>")

    spec = ARCH_COMPARISON_SPECS[spec_name]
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
        eff_curr = PROGRES_PRESETS[progres_override or spec.progres_name]
        unique_sz = tuple(sorted({st.img_size for st in eff_curr.stages}))
        pilot = run_pilot_timing_benchmark(
            (spec_name,),
            img_sizes=unique_sz,
            batch_size=int(batch_size),
            t_len=int(t_len),
            warmup=3,
            timed=5,
            use_s7_lossless=use_s7_lossless,
            check_cooldown_recompiles=False,
        )[spec_name]
        calib_stage_ms = pilot["stage_median_ms"]
        blended_calib_ms = sum(
            float(st.frac) * float(calib_stage_ms[str(st.img_size)]) for st in eff_curr.stages
        )
        total_steps = max(20, int(math.floor((float(budget_s) * 1000.0) / max(1.0, blended_calib_ms))))

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    bundle = build_arch_stack(
        spec,
        total_steps=total_steps,
        batch_size=int(batch_size),
        t_len=int(t_len),
        device=device,
        seed=int(seed),
        use_s7_lossless=use_s7_lossless,
        schedule_override=schedule_override,
        progres_override=progres_override,
        averager_override=averager_override,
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

    # 15% SPRINT dense cooldown (step 85% -> 100%) + 10% BF16 cooldown (step 90% -> 100%)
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

            # SPRINT-VOS 15% dense cooldown (sparse -> 100% dense, 0 Dynamo recompiles!)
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
        "schedule": bundle.meta["schedule_name"],
        "progres": bundle.meta["progres_name"],
        "total_steps": total_steps,
        "budget_s": budget_s,
        "batch_size": batch_size,
        "t_len": t_len,
        "seed": seed,
        "use_s7_lossless": use_s7_lossless,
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


def run_dry_run_arch_audit(spec_names: Sequence[str] | None = None) -> dict[str, Any]:
    """$0.00 / zero-GPU compliance, FP8 count, 8-GPU sharding, & MXFP8 geometry audit across specs."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import partition_vos_model

    names = list(spec_names) if spec_names else list(ARCH_COMPARISON_SPECS.keys())
    report: dict[str, Any] = {}
    for name in names:
        spec = ARCH_COMPARISON_SPECS[name]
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
            geom = verify_deltatok_mxfp8_geometry(img_sizes=(256, 384, 512), t_lens=(8, 16), batch_size=4)
        else:
            geom = validate_progres_geometry(spec.progres_cfg(), batch_size=4, t_len=8, n_prefix=8)
        report[name] = {
            "description": spec.description,
            "arch_kind": spec.arch_kind,
            "compliance": comp,
            "fp8_conversion": fp8_conv,
            "mlp_scale_mode": spec.mlp_scale_mode,
            "mup_d_ref": spec.mup_d_ref,
            "saliency_loss_weight": spec.saliency_loss_weight,
            "sprint_dense_cooldown_frac": spec.sprint_dense_cooldown_frac,
            "geometry": geom,
        }
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 2 W2 Iso-Time Dual-Val Comparison Runner")
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU compliance & MXFP8 geometry audit")
    p.add_argument("--pilot-timing", action="store_true", help="Fast synthetic step timing & VRAM pilot")
    p.add_argument("--arms", type=str, default="deltatok_v5_active_2048_l8,corrgdn2_sprint_2h2g4a_2048_l8")
    p.add_argument("--arm", type=str, default="deltatok_v5_active_2048_l8", choices=sorted(ARCH_COMPARISON_SPECS))
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--budget-s", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--t-len", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--schedule", type=str, default=None)
    p.add_argument("--progres", type=str, default=None)
    p.add_argument("--averager", type=str, default=None)
    p.add_argument("--no-s7", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        rep = run_dry_run_arch_audit()
        txt = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(txt + "\n")
        print(txt)
        return 0

    if args.pilot_timing:
        names = [s.strip() for s in args.arms.split(",") if s.strip()]
        rep = run_pilot_timing_benchmark(
            names,
            img_sizes=(384, 512),
            batch_size=int(args.batch_size),
            t_len=int(args.t_len),
            use_s7_lossless=(not args.no_s7),
        )
        txt = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(txt + "\n")
        print(txt)
        return 0

    res = run_iso_time_arch_arm(
        args.arm,
        steps=args.steps,
        budget_s=args.budget_s,
        batch_size=int(args.batch_size),
        t_len=int(args.t_len),
        seed=int(args.seed),
        val_batch_size=int(args.val_batch_size),
        val_max_batches=args.val_max_batches,
        use_s7_lossless=(not args.no_s7),
        schedule_override=args.schedule,
        progres_override=args.progres,
        averager_override=args.averager,
        skip_val=bool(args.skip_val),
    )
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n")
    print(txt)
    return 0


__all__ = [
    "ARCH_COMPARISON_SPECS",
    "ArchComparisonSpec",
    "ArchStackBundle",
    "build_arch_stack",
    "compute_arch_step_loss",
    "run_dry_run_arch_audit",
    "run_iso_time_arch_arm",
    "run_pilot_timing_benchmark",
]

if __name__ == "__main__":
    raise SystemExit(main())
