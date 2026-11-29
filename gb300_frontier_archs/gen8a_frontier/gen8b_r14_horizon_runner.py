#!/usr/bin/env python3
"""Track 2 Gen 8B (`#422`): Controlled `180s` DDP-Native `R14` Scale-Jitter + H-Flip TTA + `6500st` Horizon-Law WD A/B.

Empirically de-risks `walnut`'s Gen 8B `a8378da..e5c9f6a` levers on `gemini1` (`1x NVIDIA GB300 256GB`,
100% DDP-native, `0` CUDAGraphs, `16/16` original `GroupNorm`, `0` `RMSNorm2D`, `S14 Q1` `198.3 ms` `512^2 T=16`!)
ahead of `walnut`'s `8x B300` `600s` mega-showdown:

  - **`g8b_arm1_s14_q1_ctrl`** (Anchor Control):
      `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` + full `S14 Q1` (`nvfp4_qkv=True` on `blocks[1..6]`,
      `nvfp4_skip_last_n=1`, `48/48` MXFP8, `7/8` NVFP4 MLPs, `4x` FusedAsymKV(24) + cuDNN FP8 SDPA,
      `2x` GDN2-W6, `2x` Hyena-Q3, Q2, PS4x-W8, OptW3, OptW4, `regional_compile`, `vos_loss_wave3`),
      Gen 8B base recipe (`temporal_stride_prob=0.0`, `occ_aug_v2=True`), `scale_jitter_prob=0.0`,
      `zoom_out_mean_pad=False`, Gen 8A `120s`-baseline WDs (`0.0095 / 0.033 / 0.024 / 0.016`, `aux_lr=1.25e-3`).
  - **`g8b_arm2_r14_scale_jitter`** (Pure 1-Var `R14` Causal `scale_jitter=0.25` + `zoom_out_mean_pad=True`):
      Identical to `g8b_arm1_s14_q1_ctrl` EXCEPT `scale_jitter_prob=0.25`, `scale_jitter_range=(0.70, 1.65)`,
      `zoom_out_mean_pad=True` (single fused `grid_sample`, 4-way cascade, tiny-t0 guard, `t=0` bbox-preserving
      close-up clamp, ImageNet-mean border fill, WSD cooldown `0.25 -> 0.0`).
  - **`g8b_arm3_r14_horizon6500_wd`** (Pure 1-Var `6500st` Horizon-Law WD + R10 `aux_lr`/`embed_wd`):
      Identical to `g8b_arm2_r14_scale_jitter` EXCEPT `gen8b_6500st_horizon_law_spec.md` Gen 8B Flagship WDs:
      `attn_wd=0.0052` (`-45%`), `mlp_wd=0.019` (`-42%`), `aux_conv_wd=0.0130` (`-46%`),
      `embed_wd=0.026` (`+62.5%`), `aux_lr=1.10e-3` (`-12%`) — with live per-group RMS weight-norm
      trajectories (`start / mid / pre_cd / end`), `zclip` clip fraction, and loss spike tracking.

Every arm runs the exact same training-free non-mutating Dual-Val evaluation on `#1 BestEMA/SWA`:
  - Legacy Dual-Val (`1,883` tracks: `598` Primary + `1,285` Custom),
  - Legacy `Composed S2L+RZ+HMM` vs **`R14` `--eval-tta-hflip` (`mode="base"` AND `mode="full"`)**
    (reporting `Macro26`, `M24` excl. `aot`/`fred`, `M23` multi-clip, `Micro`, and exact `base` vs `full` overhead),
  - `598`-clip native `T=16` Stress Eval (standard AND H-Flip TTA `T=16`).

Zero `/home` checkpoints (scratch strictly under `/dev/shm/gb300_tmp/gen8b_r14_horizon`, deleted on exit).

Examples:
    # 1. Zero-GPU comprehensive Gen 8B R14 + Horizon-Law dry-run:
    "$GB300_PYTHON" gb300_frontier_archs/gen8a_frontier/gen8b_r14_horizon_runner.py --arm all --dry-run

    # 2. Fast GB300 smoke (S14 Q1 + R14 scale_jitter + Horizon-Law WD + Composed & TTA eval parity):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/gen8a_frontier/gen8b_r14_horizon_runner.py --arm r14_h6500 --smoke

    # 3. Controlled 180s iso-time run (strictly 1 arm per gpu_lock.sh hold, AFTER @bug-hunter [audit-pass]!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/gen8a_frontier/gen8b_r14_horizon_runner.py \
      --arm ctrl --budget-s 180 --seed 42 \
      --out gb300_frontier_archs/gen8a_frontier/results/g8b_arm1_s14_q1_ctrl.json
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    STATIC_ASYM_KV_LS,
    STATIC_TRAIN_LS,
    clear_cudnn_fp8_sdpa_cache,
    is_cudnn_fp8_sdpa_available,
    set_cudnn_fp8_attn_enabled,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import set_wave7_nvfp4_qkv_enabled
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_vos_loss_v2_wave3
from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import optimize_hybrid_optimizer_m3
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2
from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3
from gb300_speedup_lab.opt_ema.opt_wave4_okls_tma_syrk import enable_okls_tma_syrk_wave4
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
    patch_hybrid_optimizer_unified_aux_conv,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    snapshot_dynamic_caches,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
)
from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import (
    G8A_L8_NAME,
    GEN8A_ARM_SPECS,
    GEN8A_ASYMKV_MIN_HW,
    GEN8A_CURRICULUM_NAME,
    GEN8A_SCHEDULE_NAME,
    _apply_gen8a_cooldown_bf16,
    _apply_gen8a_s14_model_patches,
    _check_ddp_grad_stride_parity,
    _cleanup_gen8a_runtime,
    _count_trunk_cudagraph_wrappers,
    _reset_gen8a_nvfp4_rings,
    _to_jsonable,
)
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    HFlipTTAModelWrapper,
    R14VOSBatchPrefetcher,
    compute_horizon_law_shrinkage,
    compute_r14_scale_jitter_prob,
    compute_recommended_horizon_wds,
    evaluate_composed_and_tta_manifest,
    measure_optimizer_group_weight_rms,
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
    audit_model_compliance,
    inspect_optimizer_hyperparams,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    DualAveragerTracker,
    SCHEDULE_PRESETS,
    compute_lr_scale,
)

G8B_ARM1_CTRL = "g8b_arm1_s14_q1_ctrl"
G8B_ARM2_R14_SJ = "g8b_arm2_r14_scale_jitter"
G8B_ARM3_R14_H6500 = "g8b_arm3_r14_horizon6500_wd"

DEFAULT_GEN8B_TMP_ROOT = "/dev/shm/gb300_tmp/gen8b_r14_horizon"

# Shared Gen 8B base GPU augmentation defaults (`gen8b_600s_matrix_plan.md` §2 #2 & §5)
# Locked across ALL 3 arms (`temporal_stride_prob=0.0` eliminates non-monotonic teleportation!)
GEN8B_BASE_AUG: dict[str, float] = {
    "occ_aug_prob": 0.20,
    "copy_paste_prob": 0.35,
    "tiny_zoom_prob": 0.20,
    "tiny_zoom_in_prob": 0.20,
    "aniso_ar_prob": 0.15,
    "anchor_swap_prob": 0.30,
    "temporal_stride_prob": 0.0,
    "prompt_jitter_prob": 0.25,
    "prompt_part_drop_prob": 0.10,
}


@dataclass(frozen=True)
class Gen8BArmSpec:
    name: str
    short: str
    description: str
    # R14 causal scale-jitter knobs (`gen8b_r14_scale_jitter_and_tta_spec.md` §2)
    scale_jitter_prob: float = 0.0
    scale_jitter_range: tuple[float, float] = (0.70, 1.65)
    zoom_out_mean_pad: bool = False
    # Optimizer hyperparams (`gen8b_6500st_horizon_law_spec.md` §2)
    lr: float = 0.030
    attn_wd: float = 0.0095
    mlp_lr: float = 1.05e-3
    mlp_wd: float = 0.033
    aux_conv_lr: float = 1.0e-3
    aux_conv_wd: float = 0.024
    aux_lr: float = 1.25e-3
    embed_wd: float = 0.016
    wd_regime_tag: str = "gen8a_120s_baseline"


GEN8B_ARM_SPECS: dict[str, Gen8BArmSpec] = {
    G8B_ARM1_CTRL: Gen8BArmSpec(
        name=G8B_ARM1_CTRL,
        short="ctrl",
        description=(
            "Gen 8B Control: L=8 D=2048 (2H:2G:4A, PS4x, 16/16 orig GN, 0 CUDAGraphs) + S14 Q1 "
            "(blocks[1..6] NVFP4 QKV/O, nvfp4_skip_last_n=1) + tsp=0.0 + scale_jitter=0.0 + "
            "Gen 8A baseline WDs (0.0095 / 0.033 / 0.024 / 0.016, aux_lr=1.25e-3)"
        ),
        scale_jitter_prob=0.0,
        scale_jitter_range=(0.70, 1.65),
        zoom_out_mean_pad=False,
        lr=0.030,
        attn_wd=0.0095,
        mlp_lr=1.05e-3,
        mlp_wd=0.033,
        aux_conv_lr=1.0e-3,
        aux_conv_wd=0.024,
        aux_lr=1.25e-3,
        embed_wd=0.016,
        wd_regime_tag="gen8a_120s_baseline",
    ),
    G8B_ARM2_R14_SJ: Gen8BArmSpec(
        name=G8B_ARM2_R14_SJ,
        short="r14_sj",
        description=(
            "Pure 1-Var R14 Causal scale_jitter=0.25 (0.70..1.65) + zoom_out_mean_pad=True "
            "(single grid_sample, tiny-t0 guard, t=0 bbox-preserving clamp, WSD cooldown 0.25->0.0) "
            "on top of g8b_arm1_s14_q1_ctrl (identical S14 Q1 & baseline WDs!)"
        ),
        scale_jitter_prob=0.25,
        scale_jitter_range=(0.70, 1.65),
        zoom_out_mean_pad=True,
        lr=0.030,
        attn_wd=0.0095,
        mlp_lr=1.05e-3,
        mlp_wd=0.033,
        aux_conv_lr=1.0e-3,
        aux_conv_wd=0.024,
        aux_lr=1.25e-3,
        embed_wd=0.016,
        wd_regime_tag="gen8a_120s_baseline",
    ),
    G8B_ARM3_R14_H6500: Gen8BArmSpec(
        name=G8B_ARM3_R14_H6500,
        short="r14_h6500",
        description=(
            "Pure 1-Var 6500st Gen 8B Flagship Horizon-Law WDs & R10 aux_lr/embed_wd "
            "(attn_wd=0.0052, mlp_wd=0.019, aux_conv_wd=0.0130, embed_wd=0.026, aux_lr=1.10e-3) "
            "on top of g8b_arm2_r14_scale_jitter (identical S14 Q1 + R14 scale_jitter=0.25!)"
        ),
        scale_jitter_prob=0.25,
        scale_jitter_range=(0.70, 1.65),
        zoom_out_mean_pad=True,
        lr=0.030,
        attn_wd=0.0052,
        mlp_lr=1.05e-3,
        mlp_wd=0.019,
        aux_conv_lr=1.0e-3,
        aux_conv_wd=0.0130,
        aux_lr=1.10e-3,
        embed_wd=0.026,
        wd_regime_tag="gen8b_6050_6500st_horizon_law",
    ),
}

GEN8B_ARM_ALIASES: dict[str, str] = {
    "ctrl": G8B_ARM1_CTRL,
    "arm1": G8B_ARM1_CTRL,
    "s14_q1_ctrl": G8B_ARM1_CTRL,
    "g8b_ctrl": G8B_ARM1_CTRL,
    G8B_ARM1_CTRL: G8B_ARM1_CTRL,
    "r14_sj": G8B_ARM2_R14_SJ,
    "arm2": G8B_ARM2_R14_SJ,
    "sj": G8B_ARM2_R14_SJ,
    "scale_jitter": G8B_ARM2_R14_SJ,
    G8B_ARM2_R14_SJ: G8B_ARM2_R14_SJ,
    "r14_h6500": G8B_ARM3_R14_H6500,
    "arm3": G8B_ARM3_R14_H6500,
    "h6500": G8B_ARM3_R14_H6500,
    "horizon6500": G8B_ARM3_R14_H6500,
    G8B_ARM3_R14_H6500: G8B_ARM3_R14_H6500,
}


def resolve_gen8b_arm_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in GEN8B_ARM_ALIASES:
        raise ValueError(f"Unknown Gen 8B arm {name!r}; expected one of {sorted(GEN8B_ARM_ALIASES)}")
    return GEN8B_ARM_ALIASES[key]


def _build_gen8b_r14_prefetcher(
    train_manifest: str | Path,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
    augment: bool,
    scale_jitter_prob: float,
    scale_jitter_range: tuple[float, float],
    zoom_out_mean_pad: bool,
) -> R14VOSBatchPrefetcher:
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=False)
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
    return R14VOSBatchPrefetcher(
        loader,
        device=device,
        dtype=torch.bfloat16,
        training=True,
        augment=bool(augment),
        n_slots=12,
        gpu_queue_depth=3,
        occ_aug_v2=True,
        occ_max_frames=4,
        anchor_swap_monotonic=True,
        temporal_stride_prob=0.0,
        temporal_stride_v2=False,
        scale_jitter_prob=float(scale_jitter_prob),
        scale_jitter_range=scale_jitter_range,
        zoom_out_mean_pad=bool(zoom_out_mean_pad),
    )


def build_gen8b_s14_q1_stack(
    arm_name: str,
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    loss_cg_max_entries: int = 4,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build 100% DDP-native `S14 Q1` stack on `L=8 D=2048 PS4x` with exact Gen 8B arm optimizer hyperparams."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm = resolve_gen8b_arm_name(arm_name)
    spec = GEN8B_ARM_SPECS[arm]
    l8_spec = GEN8A_ARM_SPECS[G8A_L8_NAME]
    dev = torch.device(device)

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native eda7b58 L=8 D=2048 2H:2G:4A PS4x model
    raw_model = build_vos_model(
        l8_spec["preset"],
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    # 2. Apply canonical S14 + Q1 model patches (0 TrunkCUDAGraph, 16/16 original GroupNorm!)
    patch_info = _apply_gen8a_s14_model_patches(
        raw_model,
        arm_name=G8A_L8_NAME,
        crossblock_mode="q1",
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
    )
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # 3. Partition + Compliance + Sharding + channels_last + PS4x-W8 (AFTER channels_last_1x1!)
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != l8_spec["expected_tier1"]
        or abs(float(compliance["zero1_8gpu_imbalance"]) - 1.0) > 1e-6
    ):
        raise RuntimeError(f"Compliance guardrail violated on {arm}: {compliance}")
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    ps4x_w8_rep = patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)
    if ps4x_w8_rep.patched_ps4x_modules != 1:
        raise RuntimeError(f"{arm}: expected 1 ps4x_sobel_wave8 patched module, got {ps4x_w8_rep}")
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 4. Arm-specific `hyb_norokls_normuon_v3` optimizer (Gen 8A baseline vs 6500st Horizon-Law!)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(spec.mlp_lr),
        "mlp_wd": float(spec.mlp_wd),
        "mlp_ns_precond": "aol",
        "aux_conv_lr": float(spec.aux_conv_lr),
        "aux_conv_wd": float(spec.aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
    }
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(spec.lr),
        aux_lr=float(spec.aux_lr),
        weight_decay=float(spec.attn_wd),
        embed_weight_decay=float(spec.embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    opt_hyperparams = inspect_optimizer_hyperparams(optimizer)

    # 5. Full S14 Optimizer Stack (unified_aux_conv + M3 + OptW2 + OptW3 + OptW4 + FusedGPUZClip)
    unified_aux = patch_hybrid_optimizer_unified_aux_conv(optimizer, max_padded_buckets=4)
    optimize_hybrid_optimizer_m3(
        optimizer,
        enable_mlp_cudagraph=(dev.type == "cuda"),
        enable_dual_stream=(dev.type == "cuda"),
        schur_min_block=512,
        staggered_refresh=False,
    )
    opt_w2_info = optimize_hybrid_optimizer_wave2(
        optimizer,
        enable_fast_ns=True,
        enable_aux_conv_cg=(dev.type == "cuda"),
        enable_fast_aux_adamw=True,
        enable_fast_okls=True,
        fast_wy_tf32=True,
        fast_syrk_cublas=True,
        schur_min_block=256,
        staggered_refresh=False,
        exact_cov_every=1,
    )
    opt_w3_info = enable_syrk_ns_wave3(optimizer, mode="auto", include_aux_conv=True)
    opt_w4_info = enable_okls_tma_syrk_wave4(optimizer)

    zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
    attach_clip_scale_to_optimizer(optimizer, zclip)

    # 6. VOSLoss v2 + vos_loss_wave3 (hist_exact, max_graph_entries=4 for 256/384/512-T8/512-T16)
    criterion: Any = VOSLoss(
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
        occ_pos_weight=0.75,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    criterion.set_ohem_top_frac(0.35)
    criterion = patch_vos_loss_v2_wave3(
        criterion,
        lovasz_mode="hist_exact",
        use_cudagraph=(dev.type == "cuda"),
        max_graph_entries=max(1, int(loss_cg_max_entries)),
        device=dev,
    )

    # 7. Paired Power-EMA + SWA tracker
    averagers = DualAveragerTracker(
        raw_model,
        mode="paired",
        total_steps=int(total_steps),
        ema_sigmas=(0.025, 0.060, 0.105),
        ema_update_every=4,
        swa_presets=("swa_85", "swa_90"),
        sharding=sharding,
        swa_dtype=torch.bfloat16,
    )

    # 8. Strictly LAST: Regional Compile + Q2 corr_in compile (ZERO TrunkCUDAGraph!)
    q2_compiled_corr_in = 0
    if dev.type == "cuda" and compile_regions:
        model, criterion = apply_regional_compile(
            raw_model,
            criterion,
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=False,
            patch_1x1_channels_last=False,
        )
        q2_c_rep = patch_mfbank_corr_q2_wave7(raw_model, compile_corr_in=True, compile_mid_corr=False)
        q2_compiled_corr_in = int(q2_c_rep.compiled_corr_in_mods)
    else:
        model = raw_model

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {arm}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{arm}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
    patch_info["optimizer_stack"] = {
        "unified_aux_conv_normuon": bool(unified_aux is not None),
        "opt_wave2": _to_jsonable(opt_w2_info),
        "opt_wave3_syrk_ns": _to_jsonable(opt_w3_info),
        "opt_wave4_okls_tma_syrk": _to_jsonable(opt_w4_info),
        "fused_zclip_apply_scale": False,
    }

    return {
        "arm": arm,
        "spec": spec,
        "preset": l8_spec["preset"],
        "crossblock_mode": "q1",
        "model": model,
        "raw_model": raw_model,
        "criterion": criterion,
        "optimizer": optimizer,
        "zclip": zclip,
        "averagers": averagers,
        "curriculum": curriculum,
        "horizon_geometry": geom,
        "compliance": compliance,
        "fp8_info": patch_info["fp8_info"],
        "norm_counts": patch_info["norm_counts"],
        "opt_hyperparams": opt_hyperparams,
        "s14_info": patch_info,
    }


def run_gen8b_dry_run_audit(
    arm_name: str = "all",
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """$0.00 / zero-GPU comprehensive audit of all 3 Gen 8B R14 + 6500st Horizon-Law arms."""
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )
    key = str(arm_name).strip().lower()
    arms = (
        [G8B_ARM1_CTRL, G8B_ARM2_R14_SJ, G8B_ARM3_R14_H6500]
        if key == "all"
        else [resolve_gen8b_arm_name(arm_name)]
    )

    arm_reports: dict[str, Any] = {}
    for a in arms:
        sp = GEN8B_ARM_SPECS[a]
        with torch.device("meta"):
            stack = build_gen8b_s14_q1_stack(
                a,
                total_steps=1350,
                device="meta",
                seed=42,
                fp8_enabled=True,
                compile_regions=False,
            )
        arm_reports[a] = {
            "arm": a,
            "short": sp.short,
            "description": sp.description,
            "preset": stack["preset"],
            "crossblock_mode": "q1",
            "r14_config": {
                "scale_jitter_prob": float(sp.scale_jitter_prob),
                "scale_jitter_range": list(sp.scale_jitter_range),
                "zoom_out_mean_pad": bool(sp.zoom_out_mean_pad),
                "cooldown_prob_at_75pct": compute_r14_scale_jitter_prob(0.75, sp.scale_jitter_prob),
                "cooldown_prob_at_100pct": compute_r14_scale_jitter_prob(1.00, sp.scale_jitter_prob),
            },
            "wd_regime_tag": sp.wd_regime_tag,
            "norm_counts": stack["norm_counts"],
            "compliance": stack["compliance"],
            "opt_hyperparams": stack["opt_hyperparams"],
            "s14_info": stack["s14_info"],
            "horizon_law_projections": {
                "at_1350st_180s_1gpu": compute_horizon_law_shrinkage(
                    1350,
                    lr=sp.lr,
                    mlp_lr=sp.mlp_lr,
                    aux_conv_lr=sp.aux_conv_lr,
                    aux_lr=sp.aux_lr,
                    attn_wd=sp.attn_wd,
                    mlp_wd=sp.mlp_wd,
                    aux_conv_wd=sp.aux_conv_wd,
                    embed_wd=sp.embed_wd,
                ),
                "at_6050st_g8b1_600s": compute_horizon_law_shrinkage(
                    6050,
                    lr=sp.lr,
                    mlp_lr=sp.mlp_lr,
                    aux_conv_lr=sp.aux_conv_lr,
                    aux_lr=sp.aux_lr,
                    attn_wd=sp.attn_wd,
                    mlp_wd=sp.mlp_wd,
                    aux_conv_wd=sp.aux_conv_wd,
                    embed_wd=sp.embed_wd,
                ),
                "at_6500st_g8b8_600s": compute_horizon_law_shrinkage(
                    6500,
                    lr=sp.lr,
                    mlp_lr=sp.mlp_lr,
                    aux_conv_lr=sp.aux_conv_lr,
                    aux_lr=sp.aux_lr,
                    attn_wd=sp.attn_wd,
                    mlp_wd=sp.mlp_wd,
                    aux_conv_wd=sp.aux_conv_wd,
                    embed_wd=sp.embed_wd,
                ),
            },
        }

    return _to_jsonable(
        {
            "curriculum": GEN8A_CURRICULUM_NAME,
            "schedule": GEN8A_SCHEDULE_NAME,
            "base_aug": dict(GEN8B_BASE_AUG),
            "zero_leakage": bool(leak_report["zero_leakage_verified"]),
            "train_clips": int(leak_report.get("train_clips", 0)),
            "recommended_horizon_wds": {
                "6050st": compute_recommended_horizon_wds(6050),
                "6500st": compute_recommended_horizon_wds(6500),
            },
            "arms": arm_reports,
        }
    )


def run_gen8b_gpu_smoke(
    arm_name: str = G8B_ARM3_R14_H6500,
    *,
    device: torch.device | str = "cuda",
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
) -> dict[str, Any]:
    """Fast GB300 smoke proving S14 Q1 + R14 scale_jitter + 6500st WD + Composed & H-Flip TTA (`base` & `full`)."""
    from second_opt.distributed import DistContext
    from second_opt.vos.data import FixedVOSValidationLoader, VOSMemmapDataset
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.train_vos import (
        _enrich_corr_aux_bwd_warp,
        evaluate_vos_validation,
        set_lr_scale,
    )

    arm = resolve_gen8b_arm_name(arm_name)
    spec = GEN8B_ARM_SPECS[arm]
    dev = torch.device(device)
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_gen8b_s14_q1_stack(
        arm,
        total_steps=40,
        device=dev,
        seed=42,
        loss_cg_max_entries=4,
    )
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(crit.forward).parameters
    has_step_async = hasattr(opt, "step_async")
    set_lr_scale(opt, 1.0)
    model.train()

    rms_start = measure_optimizer_group_weight_rms(opt)

    def _synth(sz: int, t_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fr = torch.randn(4, t_len, 3, sz, sz, device=dev, dtype=torch.bfloat16)
        pm = torch.zeros(4, 1, sz, sz, device=dev, dtype=torch.bfloat16)
        pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
        tm = pm.unsqueeze(1).expand(4, t_len, 1, sz, sz).contiguous()
        vf = torch.ones(4, t_len, device=dev, dtype=torch.bool)
        sw = torch.ones(4, device=dev, dtype=torch.float32)
        return fr, pm, tm, vf, sw

    all_finite = True
    ddp_grad_stride_mismatches: list[str] = []

    def _one_step(
        fr: torch.Tensor,
        pm: torch.Tensor,
        tm: torch.Tensor,
        vf: torch.Tensor,
        sw: torch.Tensor,
        *,
        check_strides: bool = False,
    ) -> float:
        nonlocal all_finite, ddp_grad_stride_mismatches
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(fr, pm, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tm)
            extra: dict[str, Any] = {}
            if accepts_corr_aux and corr_aux:
                extra["corr_aux_dict"] = corr_aux
                extra["corr_aux_weight"] = 0.10
            loss, _ = crit(
                out["mask_logits"],
                tm,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=vf,
                sample_weights=sw,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=False,
                **extra,
            )
        loss.backward()
        if check_strides:
            ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        ev1.record()
        ev1.synchronize()
        if not math.isfinite(float(loss.detach().item())):
            all_finite = False
        return float(ev0.elapsed_time(ev1))

    stage_ms: dict[str, float] = {}
    ring_reset_log: list[dict[str, int]] = []
    prev_sz: int | None = None
    for sz, t_len in ((256, 8), (384, 8), (512, 8), (512, 16)):
        if prev_sz is not None and sz != prev_sz:
            ring_reset_log.append(_reset_gen8a_nvfp4_rings(raw_model))
        prev_sz = sz
        b_in = _synth(sz, t_len)
        ts = [_one_step(*b_in, check_strides=(sz == 512 and t_len == 8 and i == 4)) for i in range(7)]
        stage_ms[f"{sz}_T{t_len}"] = round(statistics.median(ts[4:]), 3)

    # Interleave 512^2 T=8 <-> T=16 + G6 precision-switch -> 0 recompiles!
    if hasattr(opt, "on_precision_switch"):
        opt.on_precision_switch()
    b8 = _synth(512, 8)
    b16 = _synth(512, 16)
    c_before_il = dynamo_compile_count()
    for _ in range(2):
        _one_step(*b8)
        _one_step(*b16)
    interleave_recompiles = int(dynamo_compile_count() - c_before_il)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Step-90% BF16 cooldown
    c_before_cd = dynamo_compile_count()
    cooldown_info = _apply_gen8a_cooldown_bf16(raw_model, opt)
    q1_active_after_cd = [
        i for i, b in enumerate(raw_model.blocks) if bool(getattr(b, "nvfp4_qkv_active", False))
    ]
    _one_step(*b8)
    _one_step(*b16)
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)
    rms_end = measure_optimizer_group_weight_rms(opt)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

    # Eval teardown + 1-batch real validation checking bit-exact parity of Legacy Composed vs upstream + TTA!
    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
    raw_model.eval()

    ds_v = VOSMemmapDataset(primary_val_manifest, verify_sha256=False)
    ldr_v = FixedVOSValidationLoader(
        ds_v,
        batch_size=8,
        rank=0,
        world_size=1,
        device=dev,
        dtype=torch.bfloat16,
        cache_shard=False,
        cache_on_gpu=False,
        num_load_threads=2,
    )
    one_batch = [next(iter(ldr_v))]
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import evaluate_composed_and_tta_batches

    tta_eval_1b = evaluate_composed_and_tta_batches(
        raw_model,
        one_batch,
        dataset_names=list(ds_v.dataset_names),
        device=dev,
        amp_dtype=torch.bfloat16,
        roi_zoom_area_thresh=0.005,
        composed_rz_ultra_thresh=0.0020,
        composed_s2l_min_area=256.0,
        eval_tta_hflip=True,
        eval_tta_mode="both",
    )
    with eval_eager_guard(raw_model):
        up_sum = evaluate_vos_validation(
            raw_model,
            one_batch,  # type: ignore[arg-type]
            VOSLoss(loss_version="v2"),
            DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device=dev),
            torch.bfloat16,
            dataset_names=list(ds_v.dataset_names),
            occ_gate_threshold=0.5,
            eval_hmm_bayes=True,
            hmm_bayes_stay=0.80,
            hmm_bayes_stay_vis=0.85,
            hmm_bayes_stay_abs=0.72,
            hmm_bayes_tau_vis=0.70,
            hmm_bayes_gamma_sweep=(0.25, 0.35, 0.50, 0.75),
            eval_sam2long=False,
            eval_roi_zoom=False,
            roi_zoom_mode="causal_chunked",
            roi_zoom_area_thresh=0.005,
            eval_composed_s2l_rz=True,
            composed_rz_area_thresh=0.005,
            composed_rz_ultra_thresh=0.0020,
            composed_s2l_min_area=256.0,
        )

    legacy_parity = {
        "raw_jf_abs_diff": abs(float(tta_eval_1b["raw_jf"]) - float(up_sum["J_and_F"])),
        "hmm_jf_abs_diff": abs(
            float(tta_eval_1b["hmm_bayes_jf"])
            - float(up_sum.get("hmm_bayes_best_jf", up_sum.get("hmm_bayes_jf", 0.0)))
        ),
        "composed_jf_abs_diff": abs(
            float(tta_eval_1b["composed_s2l_rz_jf"]) - float(up_sum["composed_s2l_rz_jf"])
        ),
        "composed_hmm_jf_abs_diff": abs(
            float(tta_eval_1b["composed_s2l_rz_hmm_bayes_jf"]) - float(up_sum["composed_s2l_rz_hmm_bayes_jf"])
        ),
        "val_loss_abs_diff": abs(float(tta_eval_1b["val_loss"]) - float(up_sum["val_loss"])),
        "val_loss_tta_eval": float(tta_eval_1b["val_loss"]),
        "val_loss_upstream": float(up_sum["val_loss"]),
    }

    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    s14_info = stack["s14_info"]
    opt_hp = stack["opt_hyperparams"]

    del stack, model, raw_model, crit, opt, zclip, b8, b16, one_batch
    torch.cuda.empty_cache()
    gc.collect()

    return _to_jsonable(
        {
            "arm": arm,
            "short": spec.short,
            "wd_regime_tag": spec.wd_regime_tag,
            "r14_config": {
                "scale_jitter_prob": float(spec.scale_jitter_prob),
                "scale_jitter_range": list(spec.scale_jitter_range),
                "zoom_out_mean_pad": bool(spec.zoom_out_mean_pad),
            },
            "all_finite": bool(all_finite),
            "trunk_cudagraph_wrappers": int(n_trunk_cg),
            "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
            "opt_hyperparams": opt_hp,
            "s14_info": s14_info,
            "stage_median_ms": stage_ms,
            "ring_reset_log": ring_reset_log,
            "weight_rms_start": rms_start,
            "weight_rms_end": rms_end,
            "peak_vram_gib": peak_vram_gib,
            "interleave_recompiles": interleave_recompiles,
            "cooldown_recompiles": cooldown_recompiles,
            "cooldown_info": cooldown_info,
            "q1_active_after_cooldown": q1_active_after_cd,
            "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
            "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
            "tta_eval_1batch": tta_eval_1b,
            "legacy_parity_vs_upstream": legacy_parity,
        }
    )


def run_gen8b_iso_time(
    arm_name: str,
    *,
    steps: int | None = None,
    budget_s: float | None = 180.0,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    t16_val_batch_size: int = 8,
    val_max_batches: int | None = None,
    augment: bool = True,
    loss_cg_max_entries: int = 4,
    tmp_dir: str | Path | None = None,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute one 100% DDP-native Gen 8B `S14 Q1` arm on `180s` Dual-Val + Composed + H-Flip TTA (`base` & `full`) + `T=16`."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")

    arm = resolve_gen8b_arm_name(arm_name)
    spec = GEN8B_ARM_SPECS[arm]
    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )

    eff_tmp = tmp_dir if tmp_dir is not None else f"{DEFAULT_GEN8B_TMP_ROOT}/{spec.short}"
    tmp_path = _ensure_clean_shm_tmp(eff_tmp)
    try:
        return _run_gen8b_iso_time_impl(
            arm=arm,
            spec=spec,
            curriculum=curriculum,
            sched=sched,
            leak_report=leak_report,
            steps=steps,
            budget_s=budget_s,
            seed=seed,
            train_manifest=train_manifest,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            augment=augment,
            loss_cg_max_entries=loss_cg_max_entries,
            skip_val=skip_val,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def _run_gen8b_iso_time_impl(
    *,
    arm: str,
    spec: Gen8BArmSpec,
    curriculum: HorizonCurriculum,
    sched: Any,
    leak_report: dict[str, Any],
    steps: int | None,
    budget_s: float | None,
    seed: int,
    train_manifest: str | Path,
    primary_val_manifest: str | Path,
    custom_val_manifest: str | Path,
    val_batch_size: int,
    t16_val_batch_size: int,
    val_max_batches: int | None,
    augment: bool,
    loss_cg_max_entries: int,
    skip_val: bool,
) -> dict[str, Any]:
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    device = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    gc.collect()

    # ---- Phase 1: Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_gen8b_s14_q1_stack(
            arm,
            total_steps=100,
            device=device,
            seed=seed,
            loss_cg_max_entries=loss_cg_max_entries,
        )
        pref_p = _build_gen8b_r14_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed + 777,
            augment=augment,
            scale_jitter_prob=spec.scale_jitter_prob,
            scale_jitter_range=spec.scale_jitter_range,
            zoom_out_mean_pad=spec.zoom_out_mean_pad,
        )
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            accepts_corr_aux_p = "corr_aux_dict" in inspect.signature(probe["criterion"].forward).parameters
            has_step_async_p = hasattr(probe["optimizer"], "step_async")

            def _bench_stage_once(st: Any, *, force_synth: bool, n_warm: int = 4, n_timed: int = 5) -> float:
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = adapter_p.next_stage_batch(st, return_metadata=True, force_synth=force_synth)
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= n_warm:
                        ev0.record()
                    probe["optimizer"].zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(
                        probe["raw_model"], batch, return_aux=True, progress=0.0, meta=meta
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe["model"](batch.frames, batch.prompt_mask, **fwd_kw)
                        corr_aux = out.get("corr_aux")
                        if corr_aux:
                            corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                        extra: dict[str, Any] = {}
                        if accepts_corr_aux_p and corr_aux:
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
                    if has_step_async_p:
                        probe["optimizer"].step_async()
                    else:
                        probe["optimizer"].step()
                    if it >= n_warm:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                return round(statistics.median(times), 3) if times else 180.0

            calib_ms = {}
            seen_k: set[tuple[int, int]] = set()
            prev_calib_sz: int | None = None
            for st in curriculum.stages:
                key = (int(st.img_size), int(st.t_len))
                if key not in seen_k:
                    seen_k.add(key)
                    if prev_calib_sz is not None and int(st.img_size) != prev_calib_sz:
                        _reset_gen8a_nvfp4_rings(probe["raw_model"])
                    prev_calib_sz = int(st.img_size)
                    calib_ms[key] = _bench_stage_once(st, force_synth=bool(st.use_synth_t16))
        finally:
            pref_p.close()
            _cleanup_gen8a_runtime(probe["criterion"], clear_fp8_sdpa=True)
            del probe
            torch.cuda.empty_cache()
            gc.collect()
        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s),
            calib_ms,
            curriculum,
            sprint_dense_cooldown_frac=0.0,
        )

    # ---- Phase 2: Fresh Seed=42 Iso-Time Training Run ----
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack = build_gen8b_s14_q1_stack(
        arm,
        total_steps=total_steps,
        device=device,
        seed=seed,
        loss_cg_max_entries=loss_cg_max_entries,
    )
    pref = _build_gen8b_r14_prefetcher(
        train_manifest,
        batch_size=4,
        device=device,
        seed=seed,
        augment=augment,
        scale_jitter_prob=spec.scale_jitter_prob,
        scale_jitter_range=spec.scale_jitter_range,
        zoom_out_mean_pad=spec.zoom_out_mean_pad,
    )
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers = stack["averagers"]
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    mid_step = max(1, total_steps // 2)
    in_bf16_cooldown = False
    c_before_bf16_cd = 0
    bf16_cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None

    horizon_switches = 0
    ring_reset_events: list[dict[str, int]] = []
    synth_t16_steps = 0
    stage3_native_t8_steps = 0
    prev_progress: float | None = None
    prev_img_size: int | None = None

    stage_step_ms: dict[str, list[float]] = {}
    stage_steady_recompiles: dict[str, int] = {}
    stage_seen_steps: dict[str, int] = {}
    stage_lock_compile: dict[str, int] = {}
    losses: list[float] = []
    loss_spike_count = 0
    zclip_clipped_gpu = torch.zeros((), device=device, dtype=torch.int64)

    weight_rms_start = measure_optimizer_group_weight_rms(optimizer)
    weight_rms_mid: dict[str, float] | None = None
    weight_rms_pre_cd: dict[str, float] | None = None

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            sc = apply_annealed_loss_scalars(criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)

            # Reset BOTH Wave 6A MLP & Wave 7A Q1 amax_rings cleanly on spatial ProgRes switches (256->384->512)
            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                ring_reset_events.append(_reset_gen8a_nvfp4_rings(raw_model))
            prev_img_size = int(cur_st.img_size)

            aug_p = curriculum.stage_aug_params(
                progress,
                GEN8B_BASE_AUG,
                aug_cooldown_frac=sched.aug_cooldown_frac,
                base_empty_max_logit_weight=0.30,
            )
            cur_sj_prob = compute_r14_scale_jitter_prob(
                progress, spec.scale_jitter_prob, aug_cooldown_frac=sched.aug_cooldown_frac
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
                    temporal_stride_prob=0.0,
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                    scale_jitter_prob=cur_sj_prob,
                )

            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                weight_rms_pre_cd = measure_optimizer_group_weight_rms(optimizer)
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = _apply_gen8a_cooldown_bf16(raw_model, optimizer)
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
            fwd_kw = build_model_forward_kwargs(
                raw_model, batch, return_aux=True, progress=progress, meta=meta
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra = {}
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
            zclip.clip(raw_model.parameters())
            zclip_clipped_gpu += (zclip.clip_scale.reshape(()) < 0.999999).to(torch.int64)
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
                raise RuntimeError(f"Non-finite loss on {arm} at step {step} ({skey}): {loss_f}")
            if step > 30 and len(losses) >= 20:
                ref_med = statistics.median(losses[-20:])
                if loss_f > 2.0 * max(ref_med, 0.1):
                    loss_spike_count += 1
            losses.append(loss_f)
            if step == mid_step:
                weight_rms_mid = measure_optimizer_group_weight_rms(optimizer)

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
    train_s = time.perf_counter() - t_train0
    weight_rms_end = measure_optimizer_group_weight_rms(optimizer)
    zclip_clip_count = int(zclip_clipped_gpu.item())
    zclip_clip_frac_pct = round(100.0 * float(zclip_clip_count) / float(max(1, total_steps)), 3)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean pre-eval teardown + guaranteed BF16 eval guard!
    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val + Composed S2L+RZ+HMM vs R14 H-Flip TTA (`base` & `full`) + `T=16` ----
    dual_val_res = None
    composed_and_tta_res = None
    t16_eval_res = None
    t16_tta_eval_res = None
    eval_recompiles = 0
    eval_cache_delta = 0
    if not skip_val:
        c_before_eval = dynamo_compile_count()
        cache_before_eval, _ = snapshot_dynamic_caches(raw_model)

        # 3A. Legacy Dual-Val across all active tags (`live`, `ema_0.025/0.060/0.105`, `swa_85/90`)
        pri_split = CachedVOSValSplit(
            primary_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        cust_split = CachedVOSValSplit(
            custom_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        dual_val_res = evaluate_full_dual_val(
            raw_model,
            criterion=criterion,
            averagers=averagers,
            primary_split=pri_split,
            custom_split=cust_split,
            device=device,
        )
        best_pri_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
        best_cust_tag = str(dual_val_res["headline"]["best_cust_raw_tag"])
        active_tags = set(averagers.active_tags())

        # 3B. Composed S2L+RZ+HMM vs R14 H-Flip TTA (`base` & `full`) on winning Primary & Custom tags!
        def _eval_split_for_tag(tag: str, manifest: str | Path) -> dict[str, Any]:
            if tag != "live" and tag in active_tags:
                with averagers.swap_in_tag(tag) as swapped:
                    if swapped:
                        return evaluate_composed_and_tta_manifest(
                            raw_model,
                            manifest,
                            device=device,
                            batch_size=val_batch_size,
                            max_batches=val_max_batches,
                            eval_tta_hflip=True,
                            eval_tta_mode="both",
                        )
            return evaluate_composed_and_tta_manifest(
                raw_model,
                manifest,
                device=device,
                batch_size=val_batch_size,
                max_batches=val_max_batches,
                eval_tta_hflip=True,
                eval_tta_mode="both",
            )

        composed_and_tta_res = {
            "best_pri_tag": best_pri_tag,
            "best_cust_tag": best_cust_tag,
            "primary": _eval_split_for_tag(best_pri_tag, primary_val_manifest),
            "custom": _eval_split_for_tag(best_cust_tag, custom_val_manifest),
        }

        # 3C. Native `598`-clip `T=16` Stress Eval (standard AND H-Flip TTA!) on `live` + winning Primary tag
        t16_pri_split = (
            pri_split
            if int(t16_val_batch_size) == int(val_batch_size)
            else CachedVOSValSplit(
                primary_val_manifest, batch_size=t16_val_batch_size, max_batches=val_max_batches
            )
        )
        t16_eval_res = {
            "live": evaluate_long_horizon_t16(
                raw_model,
                val_split=t16_pri_split,
                synth_config="default_r7",
                target_t=16,
                seed=2026,
                device=device,
            )
        }
        t16_tta_eval_res = {}
        tta_wrap = HFlipTTAModelWrapper(raw_model)
        tta_wrap.eval()
        if best_pri_tag != "live" and best_pri_tag in active_tags:
            with averagers.swap_in_tag(best_pri_tag) as swapped:
                if swapped:
                    t16_eval_res[best_pri_tag] = evaluate_long_horizon_t16(
                        raw_model,
                        val_split=t16_pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                    )
                    t16_tta_eval_res[best_pri_tag] = evaluate_long_horizon_t16(
                        tta_wrap,
                        val_split=t16_pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                    )
        else:
            t16_tta_eval_res["live"] = evaluate_long_horizon_t16(
                tta_wrap,
                val_split=t16_pri_split,
                synth_config="default_r7",
                target_t=16,
                seed=2026,
                device=device,
            )
        del tta_wrap

        eval_recompiles = int(dynamo_compile_count() - c_before_eval)
        cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache_after_eval - cache_before_eval)

    wall_s = time.perf_counter() - t_wall0
    stage_medians = {k: round(statistics.median(v), 3) for k, v in stage_step_ms.items() if v}

    tiny_summary = _extract_tiny_object_summary(dual_val_res) if dual_val_res is not None else None

    return _to_jsonable(
        {
            "arm": arm,
            "short": spec.short,
            "description": spec.description,
            "preset": stack["preset"],
            "crossblock_mode": "q1",
            "wd_regime_tag": spec.wd_regime_tag,
            "r14_config": {
                "scale_jitter_prob": float(spec.scale_jitter_prob),
                "scale_jitter_range": list(spec.scale_jitter_range),
                "zoom_out_mean_pad": bool(spec.zoom_out_mean_pad),
                "base_aug": dict(GEN8B_BASE_AUG),
            },
            "curriculum": GEN8A_CURRICULUM_NAME,
            "schedule": GEN8A_SCHEDULE_NAME,
            "use_rmsnorm2d_stem_decoder": False,
            "use_trunk_cudagraph": False,
            "trunk_cudagraph_wrappers": int(_count_trunk_cudagraph_wrappers(raw_model)),
            "norm_counts": stack["norm_counts"],
            "s14_info": stack["s14_info"],
            "compliance": stack["compliance"],
            "fp8_info": stack["fp8_info"],
            "opt_hyperparams": stack["opt_hyperparams"],
            "horizon_law": {
                "actual_T": compute_horizon_law_shrinkage(
                    total_steps,
                    lr=spec.lr,
                    mlp_lr=spec.mlp_lr,
                    aux_conv_lr=spec.aux_conv_lr,
                    aux_lr=spec.aux_lr,
                    attn_wd=spec.attn_wd,
                    mlp_wd=spec.mlp_wd,
                    aux_conv_wd=spec.aux_conv_wd,
                    embed_wd=spec.embed_wd,
                ),
                "projected_6050st": compute_horizon_law_shrinkage(
                    6050,
                    lr=spec.lr,
                    mlp_lr=spec.mlp_lr,
                    aux_conv_lr=spec.aux_conv_lr,
                    aux_lr=spec.aux_lr,
                    attn_wd=spec.attn_wd,
                    mlp_wd=spec.mlp_wd,
                    aux_conv_wd=spec.aux_conv_wd,
                    embed_wd=spec.embed_wd,
                ),
                "projected_6500st": compute_horizon_law_shrinkage(
                    6500,
                    lr=spec.lr,
                    mlp_lr=spec.mlp_lr,
                    aux_conv_lr=spec.aux_conv_lr,
                    aux_lr=spec.aux_lr,
                    attn_wd=spec.attn_wd,
                    mlp_wd=spec.mlp_wd,
                    aux_conv_wd=spec.aux_conv_wd,
                    embed_wd=spec.embed_wd,
                ),
            },
            "weight_rms_trajectory": {
                "start": weight_rms_start,
                "mid": weight_rms_mid,
                "pre_cd": weight_rms_pre_cd,
                "end": weight_rms_end,
            },
            "stability": {
                "all_finite": True,
                "loss_spike_count": int(loss_spike_count),
                "zclip_clip_count": int(zclip_clip_count),
                "zclip_clip_frac_pct": float(zclip_clip_frac_pct),
            },
            "zero_leakage": bool(leak_report["zero_leakage_verified"]),
            "total_steps": int(total_steps),
            "budget_s": budget_s,
            "seed": int(seed),
            "train_s": round(train_s, 3),
            "wall_s": round(wall_s, 3),
            "peak_vram_gib": peak_vram_gib,
            "horizon_switches": int(horizon_switches),
            "nvfp4_ring_resets": len(ring_reset_events),
            "nvfp4_ring_reset_events": ring_reset_events,
            "synth_t16_steps": int(synth_t16_steps),
            "stage3_native_t8_steps": int(stage3_native_t8_steps),
            "cooldown_recompiles": int(bf16_cooldown_recompiles),
            "cooldown_info": cooldown_info,
            "eval_recompiles": int(eval_recompiles),
            "eval_cache_delta": int(eval_cache_delta),
            "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
            "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
            "calib_ms": (
                {f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms is not None else None
            ),
            "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
            "stage_median_step_ms": stage_medians,
            "stage_steady_recompiles": stage_steady_recompiles,
            "final_loss": round(losses[-1], 5) if losses else None,
            "tail20_mean_loss": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 5) if losses else None,
            "all_finite": True,
            "dual_val": dual_val_res,
            "composed_and_tta": composed_and_tta_res,
            "tiny_object_summary": tiny_summary,
            "t16_eval": t16_eval_res,
            "t16_tta_eval": t16_tta_eval_res,
        }
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track 2 Gen 8B: Controlled 180s DDP-native R14 Scale-Jitter + H-Flip TTA + 6500st Horizon-Law WD A/B"
    )
    p.add_argument(
        "--arm",
        type=str,
        default="all",
        help="Arm: ctrl|r14_sj|r14_h6500|all (all permitted ONLY with --dry-run!).",
    )
    p.add_argument("--dry-run", action="store_true", help="$0.00 / zero-GPU audit across requested arm(s).")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 smoke (S14 Q1 + R14 + Composed/TTA parity).")
    p.add_argument("--budget-s", type=float, default=180.0, help="Iso-time budget in seconds.")
    p.add_argument("--steps", type=int, default=None, help="Explicit fixed step count (overrides --budget-s).")
    p.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--t16-val-batch-size", type=int, default=8)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        res = run_gen8b_dry_run_audit(args.arm)
    elif args.smoke:
        if str(args.arm).strip().lower() == "all":
            raise ValueError("Strictly 1 arm per gpu_lock.sh hold! Pass --arm ctrl|r14_sj|r14_h6500 with --smoke.")
        res = run_gen8b_gpu_smoke(args.arm)
    else:
        if str(args.arm).strip().lower() == "all":
            raise ValueError("Strictly 1 arm per gpu_lock.sh hold! Pass --arm ctrl|r14_sj|r14_h6500 for full 180s runs.")
        res = run_gen8b_iso_time(
            args.arm,
            steps=args.steps,
            budget_s=(None if args.steps is not None else float(args.budget_s)),
            seed=int(args.seed),
            val_batch_size=int(args.val_batch_size),
            t16_val_batch_size=int(args.t16_val_batch_size),
            val_max_batches=args.val_max_batches,
            augment=(not args.no_augment),
            skip_val=bool(args.skip_val),
        )

    out_s = json.dumps(res, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_s + "\n", encoding="utf-8")
        print(f"Wrote {out_p} ({len(out_s):,} bytes)")
    else:
        print(out_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
