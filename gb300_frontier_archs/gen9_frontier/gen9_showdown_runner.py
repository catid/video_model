#!/usr/bin/env python3
"""Track 2 Gen 9 Frontier Showdown (`#488`): Recipe Cure + `Eval-v3` (Arm 1) & `CausalObjDistQ8 + S8WindowFusion` (Arm 2).

Clean 2-arm `180s` DDP-native (`0` CUDAGraphs, `100%` `nn.GroupNorm`, `0` non-GN 2D norms, `48/48` Tier-1 MXFP8,
`1.0000x` 8-GPU ZeRO-1, `S14 Q1`, `VOSLossQ4`, `PS4x-W8`, `6500st` Horizon-Law WD, `seed=42`) showdown directly
benchmarked against committed `1852dd3` `g8b_arm4_all_pillars_ptrbank_ldist_r14_h6500` & `8c0f96d` `g8b_arm3`:

  1. `g9_arm1_recipe_cure_evalv3`:
     Tests the exact Gen 9 Recipe Cure (`aug_cooldown_end_frac=0.90` stationary final `10%` BF16 CD,
     narrow EDM2 Power-EMA `0.015/0.030/0.060` @ `k=2` + `swa_85/90/95` + `0.5*EMA+0.5*SWA_95` blend,
     restored strictly monotonic zero-teleport long-span `tsp=0.15`, annealed `L_dist 0 -> 0.15 -> 0.06`,
     calibrated `44%` scale-aug balance `SJ=0.20 (0.75..1.55) + tz=0.12 + tzi=0.12`) + `640^2` SIREN
     `coord_step=1/31` fix + full `Eval-v2` & `Eval-v3` (Chunk-1 Share, `2xB` Batched TTA, Clamped
     Conf-Weighted Logit TTA `C=5, beta=2`, `ROI-Guard 4`, Strictly-Causal `512^2 + 640^2` TTA)!

  2. `g9_arm2_causal_objdist_q8_s8win`:
     Pure 1-var architectural stack on top of `g9_arm1`:
       - `CausalObjDistQ8` (`mid_corr_block.obj_dist_q8`, `Q=8`: `4` FG w/ pinned `Q_fg[0]` + `4` Distractor,
         occlusion-gated causal scan, mid-trunk + `s=4` competitive readout, `L_q_aux=0.15 + L_q_dist=0.10`),
       - `S8WindowFusion` (`decoder.s8_win_fusion`, `f_s4->f_s8` zero-cat skip + `(Tx4x4)` 3D & shifted `(8x8)`
         Window FlashAttn, `100%` `nn.GroupNorm`),
       - `640^2` SIREN `coord_step=1/31` fix!

Strict Policy Compliance:
  - 100% from-scratch, zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, or any committed file/JSON.
  - Zero `/home` checkpoints, strictly 1 arm per `gpu_lock.sh` hold, `/dev/shm` scratch cleaned in `try/finally`.
"""

from __future__ import annotations

import argparse
import gc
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
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    STATIC_ASYM_KV_LS,
    STATIC_TRAIN_LS,
    clear_cudnn_fp8_sdpa_cache,
    is_cudnn_fp8_sdpa_available,
    patch_fa3d_cudnn_fp8,
    set_cudnn_fp8_attn_enabled,
)
from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
    DEFAULT_SITE_HEADROOMS,
    Wave6NVFP4ReLU2MLP,
    patch_nvfp4_fused_relu2_wave6,
    seed_nvfp4_sr_rank,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import patch_trunk_fused_nvfp4_rmsnorm
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
    DEFAULT_QKV_HEADROOMS,
    patch_trunk_crossblock_l2_q1,
    set_wave7_nvfp4_qkv_enabled,
)
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
    VOSLossQ4,
    patch_vos_loss_q4_wave7,
    unpatch_vos_loss_q4_wave7,
)
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import patch_gdn2_core_wave6
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3
from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7
from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8
from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import patch_stem_decoder_lossless_wave5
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
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import _count_norm_types
from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import (
    GEN8A_ASYMKV_MIN_HW,
    GEN8A_CURRICULUM_NAME,
    GEN8A_NVFP4_MIN_M,
    GEN8A_SCHEDULE_NAME,
    _apply_gen8a_cooldown_bf16,
    _check_ddp_grad_stride_parity,
    _cleanup_gen8a_runtime,
    _count_trunk_cudagraph_wrappers,
    _reset_gen8a_nvfp4_rings,
    _to_jsonable,
)
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    HFlipTTAModelWrapper,
    compute_horizon_law_shrinkage,
    measure_optimizer_group_weight_rms,
)
from gb300_frontier_archs.gen9_frontier.arch_pillars import (
    attach_causal_obj_dist_q8_runtime_hooks,
    compute_causal_obj_dist_q8_loss,
    patch_causal_obj_dist_q8,
    patch_s8_window_fusion,
    patch_siren_640_coord_step,
    reinstall_gen9_q8_decoder_forward,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
    Gen9AveragerTracker,
    Gen9RecipeCureConfig,
    Gen9VOSBatchPrefetcher,
    compute_gen9_stage_aug_params,
    evaluate_gen9_eval_v3_manifest,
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
    SCHEDULE_PRESETS,
    compute_lr_scale,
)

G9_ARM1_RECIPE_CURE = "g9_arm1_recipe_cure_evalv3"
G9_ARM2_OBJDIST_S8WIN = "g9_arm2_causal_objdist_q8_s8win"

DEFAULT_GEN9_TMP_ROOT = "/dev/shm/gb300_tmp/gen9_frontier"
DEFAULT_G8B_ARM4_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen8a_frontier"
    / "results"
    / "g8b_arm4_all_pillars_ptrbank_ldist_r14_h6500.json"
)
DEFAULT_G8B_ARM3_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen8a_frontier"
    / "results"
    / "g8b_arm3_r14_horizon6500_wd.json"
)


@dataclass(frozen=True)
class Gen9ArmSpec:
    name: str
    short: str
    preset: str
    description: str
    # Gen 9 Arch Pillars
    enable_siren_640: bool = True
    enable_causal_obj_dist_q8: bool = False
    enable_s8_window_fusion: bool = False
    q8_aux_weight: float = 0.15
    q8_dist_weight: float = 0.10
    expected_gn_count: int = 16
    # Shared Gen 9 Recipe Cure & 6500st Horizon-Law optimizer (locked 1:1 to g8b_arm3/4!)
    recipe_cfg: Gen9RecipeCureConfig = Gen9RecipeCureConfig()
    lr: float = 0.030
    attn_wd: float = 0.0052
    mlp_lr: float = 1.05e-3
    mlp_wd: float = 0.019
    aux_conv_lr: float = 1.0e-3
    aux_conv_wd: float = 0.0130
    aux_lr: float = 1.10e-3
    embed_wd: float = 0.026
    wd_regime_tag: str = "gen8b_6050_6500st_horizon_law"


GEN9_ARM_SPECS: dict[str, Gen9ArmSpec] = {
    G9_ARM1_RECIPE_CURE: Gen9ArmSpec(
        name=G9_ARM1_RECIPE_CURE,
        short="g9_arm1_recipe_cure",
        preset="corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
        description=(
            "Gen 9 Arm 1 (Recipe Cure + Eval-v3): 2H:2G:4A MFBank+PS4x (395.73M, 48/48 Tier-1, 1.0000x ZeRO-1, "
            "16/16 orig GN, 0 CG) + 640^2 SIREN coord_step=1/31 + Gen 9 Recipe Cure (aug_cd_end=0.90 stationary "
            "BF16 tail, narrow Power-EMA 0.015/0.030/0.060 @ k=2 + swa_85/90/95 + 0.5*EMA+0.5*SWA_95 blend, "
            "strictly monotonic zero-teleport long-span tsp=0.15, annealed L_dist 0->0.15->0.06, calibrated 44% "
            "scale-aug) + S14 Q1 + VOSLossQ4 + PS4x-W8 + Full Eval-v2 & Eval-v3 (Conf-TTA + ROI-Guard 4 + 512+640 TTA)"
        ),
        enable_siren_640=True,
        enable_causal_obj_dist_q8=False,
        enable_s8_window_fusion=False,
        expected_gn_count=16,
    ),
    G9_ARM2_OBJDIST_S8WIN: Gen9ArmSpec(
        name=G9_ARM2_OBJDIST_S8WIN,
        short="g9_arm2_objdist_s8win",
        preset="corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
        description=(
            "Gen 9 Arm 2 (Frontier Arch Pillars): Pure 1-var stack of CausalObjDistQ8 (mid_corr_block.obj_dist_q8, "
            "Q=8 w/ pinned Q_fg[0] + occlusion-gated causal scan + s=4 competitive readout + L_q_aux=0.15 + L_q_dist=0.10) "
            "+ S8WindowFusion (decoder.s8_win_fusion, f_s4->f_s8 zero-cat skip + (Tx4x4) 3D & shifted (8x8) Window FlashAttn, "
            "18/18 GroupNorm, 0 non-GN 2D norms) + 640^2 SIREN coord_step=1/31 on top of g9_arm1 (48/48 Tier-1, 1.0000x ZeRO-1, 0 CG!)"
        ),
        enable_siren_640=True,
        enable_causal_obj_dist_q8=True,
        enable_s8_window_fusion=True,
        expected_gn_count=18,  # 16 original stem/decoder GroupNorms + 2 new S8WindowFusion GroupNorms (0 non-GN 2D norms!)
    ),
}

GEN9_ARM_ALIASES: dict[str, str] = {
    "arm1": G9_ARM1_RECIPE_CURE,
    "g9_arm1": G9_ARM1_RECIPE_CURE,
    "recipe_cure": G9_ARM1_RECIPE_CURE,
    "evalv3": G9_ARM1_RECIPE_CURE,
    G9_ARM1_RECIPE_CURE: G9_ARM1_RECIPE_CURE,
    "arm2": G9_ARM2_OBJDIST_S8WIN,
    "g9_arm2": G9_ARM2_OBJDIST_S8WIN,
    "objdist_s8win": G9_ARM2_OBJDIST_S8WIN,
    "arch_pillars": G9_ARM2_OBJDIST_S8WIN,
    G9_ARM2_OBJDIST_S8WIN: G9_ARM2_OBJDIST_S8WIN,
}


def resolve_gen9_arm_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in GEN9_ARM_ALIASES:
        raise ValueError(f"Unknown Gen 9 arm {name!r}; expected one of {sorted(GEN9_ARM_ALIASES)}")
    return GEN9_ARM_ALIASES[key]


def _build_gen9_prefetcher(
    train_manifest: str | Path,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
    augment: bool,
    cfg: Gen9RecipeCureConfig,
) -> Gen9VOSBatchPrefetcher:
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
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
    return Gen9VOSBatchPrefetcher(
        loader,
        device=device,
        dtype=torch.bfloat16,
        training=True,
        augment=bool(augment),
        n_slots=12,
        gpu_queue_depth=3,
        load_distractors=True,
        compile_gpu_aug=False,
        occ_aug_v2=True,
        occ_max_frames=4,
        anchor_swap_monotonic=True,
        scale_jitter_prob=float(cfg.scale_jitter_prob),
        scale_jitter_range=cfg.scale_jitter_range,
        zoom_out_mean_pad=bool(cfg.zoom_out_mean_pad),
        monotonic_tsp_prob=float(cfg.monotonic_tsp_prob),
    )


def _apply_gen9_s14_model_patches(
    raw_model: nn.Module,
    *,
    spec: Gen9ArmSpec,
    fp8_enabled: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Attach Gen 9 Arch Pillars + canonical `S14 Q1` model patches (0 CG, 100% GroupNorm, 48/48 MXFP8)."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8

    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})

    # 0. Gen 9 Frontier Arch Pillars (STRICTLY BEFORE fused_gn_gelu, FP8, and partition_vos_model!)
    siren_640_rep = patch_siren_640_coord_step(raw_model) if spec.enable_siren_640 else None
    s8_win_rep = patch_s8_window_fusion(raw_model) if spec.enable_s8_window_fusion else None
    q8_rep = patch_causal_obj_dist_q8(raw_model) if spec.enable_causal_obj_dist_q8 else None

    # 1. Pre-FP8 lossless stem/decoder (100% GroupNorm intact, 0 non-GN 2D norms!)
    gn_gelu_rep = patch_fused_groupnorm_stem_decoder(raw_model)
    stem_w5_rep = patch_stem_decoder_lossless_wave5(raw_model, apply_fused_gn_gelu=False)
    if spec.enable_causal_obj_dist_q8:
        # Wave 5 overwrites `decoder.forward`; re-install our Wave-5-compatible Q8 decoder forward cleanly!
        reinstall_gen9_q8_decoder_forward(raw_model)
    norm_counts = _count_norm_types(raw_model)
    if norm_counts["groupnorm_count"] != spec.expected_gn_count or norm_counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(f"GroupNorm guardrail violated on {spec.name}: {norm_counts} (expected {spec.expected_gn_count})")

    # 2. MXFP8 (48/48) + Wave 6A NVFP4 MLP[0..6] + FusedAsymKV(min_hw=24) + cuDNN FP8 SDPA
    fp8_info: dict[str, Any] = {"converted": 0, "skipped": 0}
    if fp8_enabled:
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=int(getattr(raw_model.config, "min_matrix_dim", 512)),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        fp8_info = dict(convert_vos_trunk_to_fp8(raw_model, fp8_cfg))
        if int(fp8_info.get("converted", 0)) != 48:
            raise RuntimeError(f"Expected 48 MXFP8 on {spec.name}, got {fp8_info}")

    fused_relu2_info = patch_vos_mlp_fused_relu2(raw_model)
    nvfp4_info = patch_vos_mlp_nvfp4(
        raw_model, skip_last_n_blocks=1, use_rht=True, use_bwd_sr=True, min_m=GEN8A_NVFP4_MIN_M, min_dim=512
    )
    rmsnorm_mxfp8_info = patch_trunk_fused_rmsnorm_mxfp8(raw_model, fuse_norm2=True)
    nvfp4_norm2_info = patch_trunk_fused_nvfp4_rmsnorm(raw_model, fuse_norm2=True)
    fa3d_prep_info = patch_fa3d_fused_prep(raw_model, prefer_bhld=False)
    asym_fused_info = patch_asymkv_fused_mxfp8(
        raw_model, min_hw=GEN8A_ASYMKV_MIN_HW, pool_mode="avg", prefer_bhld=False, convert_plain_fa3d=True, fuse_norm2=True
    )
    nvfp4_w6_info = patch_nvfp4_fused_relu2_wave6(
        raw_model, use_delayed_amax=True, headrooms=DEFAULT_SITE_HEADROOMS, fuse_norm2=True
    )
    seed_nvfp4_sr_rank(0, int(seed))
    fp8_sdpa_info = patch_fa3d_cudnn_fp8(
        raw_model, static_train_ls=STATIC_TRAIN_LS, static_kv_ls=eff_kv_ls
    )

    # 3. Post-FP8 S14 mixers & correlation
    gdn2_fast_n = int(patch_gdn2_fast(raw_model))
    gdn2_w6_rep = patch_gdn2_core_wave6(raw_model)
    corr_hyena_info = patch_corr_hyena_fast(raw_model)
    q2_rep = patch_mfbank_corr_q2_wave7(
        raw_model, patch_mf_bank=True, compile_corr_in=False, compile_mid_corr=False
    )
    hyena_w3_n = int(patch_hyena_wave3(raw_model))
    hyena_q3_rep = patch_hyena_q3_wave7(raw_model)
    wave7_info = patch_trunk_crossblock_l2_q1(
        raw_model,
        mode="q1",
        nvfp4_skip_last_n=1,
        nvfp4_min_m=GEN8A_NVFP4_MIN_M,
        use_rht=True,
        use_bwd_sr=True,
        use_delayed_amax=True,
        qkv_headrooms=DEFAULT_QKV_HEADROOMS,
        fuse_mixer_wo=True,
    )

    n_w6_mlp = sum(1 for m in raw_model.modules() if isinstance(m, Wave6NVFP4ReLU2MLP))
    q1_active_indices = [i for i, b in enumerate(raw_model.blocks) if bool(getattr(b, "nvfp4_qkv_active", False))]
    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    if n_w6_mlp != 7 or q1_active_indices != [1, 2, 3, 4, 5, 6] or n_trunk_cg != 0:
        raise RuntimeError(
            f"Precision/CG guardrail violated on {spec.name}: w6={n_w6_mlp}, q1={q1_active_indices}, cg={n_trunk_cg}"
        )

    return {
        "crossblock_mode": "q1",
        "siren_640": siren_640_rep,
        "s8_window_fusion": s8_win_rep,
        "causal_obj_dist_q8": q8_rep,
        "norm_counts": norm_counts,
        "fp8_info": fp8_info,
        "fused_gn_gelu": _to_jsonable(gn_gelu_rep),
        "stem_decoder_wave5": _to_jsonable(stem_w5_rep),
        "fused_relu2_mxfp8": dict(fused_relu2_info),
        "nvfp4_mlp": dict(nvfp4_info),
        "fused_rmsnorm_qkv_mxfp8": dict(rmsnorm_mxfp8_info),
        "nvfp4_norm2_upgrade": dict(nvfp4_norm2_info),
        "fa3d_fused_prep": dict(fa3d_prep_info),
        "asymkv_fused_mxfp8": dict(asym_fused_info),
        "nvfp4_fused_relu2_wave6": dict(nvfp4_w6_info),
        "wave6_nvfp4_mlp_count": int(n_w6_mlp),
        "wave7_crossblock_l2_q1": dict(wave7_info),
        "q1_active_block_indices": q1_active_indices,
        "cudnn_fp8_sdpa": dict(fp8_sdpa_info),
        "gdn2_fast_patched": gdn2_fast_n,
        "gdn2_core_wave6": {
            "patched": int(gdn2_w6_rep.patched_gdn2_modules),
            "skipped_m3": int(gdn2_w6_rep.skipped_m3_modules),
            "skipped_head_dim": int(gdn2_w6_rep.skipped_non_d128_modules),
        },
        "corr_hyena_fast": dict(corr_hyena_info),
        "mfbank_corr_q2_wave7": {
            "patched_mf_bank": int(q2_rep.patched_mf_bank),
            "patched_adj_corr": int(q2_rep.patched_adj_corr),
            "patched_anchor_cv": int(q2_rep.patched_anchor_cv),
            "patched_mid_corr_v3": int(q2_rep.patched_mid_corr_v3),
            "patched_mid_corr_v2": int(q2_rep.patched_mid_corr_v2),
        },
        "hyena_wave3_patched": hyena_w3_n,
        "hyena_q3_wave7": {
            "patched": int(hyena_q3_rep.patched_modules),
            "total": int(hyena_q3_rep.total_hyena_modules),
        },
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
    }


def _audit_gen9_pillar_optimizer_routing(raw_model: nn.Module) -> dict[str, Any]:
    """Verify Gen 9 §3.3 P0 optimizer contract: Phase-2 `aux_conv_normuon` routing & gate no-WD shields."""
    from second_opt.optimizers.common import _is_aux_conv_normuon_eligible, _is_post_trunk_aux_conv

    stats: dict[str, dict[str, int]] = {
        "obj_dist_q8": {"phase2_normuon_params": 0, "phase1_normuon_params": 0, "cadamw_params": 0},
        "s8_win_fusion": {"phase2_normuon_params": 0, "phase1_normuon_params": 0, "cadamw_params": 0},
    }
    for name, p in raw_model.named_parameters():
        bucket = None
        if "obj_dist_q8" in name:
            bucket = "obj_dist_q8"
        elif "s8_win_fusion" in name:
            bucket = "s8_win_fusion"
        if bucket is None:
            continue
        if _is_aux_conv_normuon_eligible(name, p):
            if _is_post_trunk_aux_conv(name):
                stats[bucket]["phase2_normuon_params"] += int(p.numel())
            else:
                stats[bucket]["phase1_normuon_params"] += int(p.numel())
        else:
            stats[bucket]["cadamw_params"] += int(p.numel())
    return stats


def build_gen9_stack(
    arm_name: str,
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build complete 100% DDP-native Gen 9 Frontier stack (`S14 Q1 + VOSLossQ4 + PS4x-W8 + Gen9AveragerTracker`)."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm = resolve_gen9_arm_name(arm_name)
    spec = GEN9_ARM_SPECS[arm]
    dev = torch.device(device)

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    raw_model = build_vos_model(
        spec.preset,
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    patch_info = _apply_gen9_s14_model_patches(raw_model, spec=spec, fp8_enabled=bool(fp8_enabled), seed=int(seed))
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # Partition + Compliance + Optimizer Routing Audit + Sharding + channels_last + PS4x-W8
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    routing_audit = _audit_gen9_pillar_optimizer_routing(raw_model)
    if (
        int(compliance["n_tier1_matrices"]) != 48
        or abs(float(compliance["zero1_8gpu_imbalance"]) - 1.0) > 1e-6
    ):
        raise RuntimeError(f"Compliance guardrail violated on {arm}: {compliance}")
    if routing_audit["obj_dist_q8"]["phase1_normuon_params"] != 0:
        raise RuntimeError(f"CausalObjDistQ8 leaked into Phase-1 NorMuon: {routing_audit}")
    if routing_audit["s8_win_fusion"]["phase1_normuon_params"] != 0:
        raise RuntimeError(f"S8WindowFusion leaked into Phase-1 NorMuon: {routing_audit}")

    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    ps4x_w8_rep = patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)
    if ps4x_w8_rep.patched_ps4x_modules != 1:
        raise RuntimeError(f"{arm}: expected 1 ps4x_sobel_wave8 patched module, got {ps4x_w8_rep}")
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # Exact 6500st Horizon-Law optimizer (locked 1:1 to g8b_arm3/4!)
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

    # Wave 7D-2 Q4 VOSLossQ4 initialized with peak L_dist (>0 -> _enable_distractor=True, dynamically annealed!)
    base_criterion = VOSLoss(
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
        distractor_loss_weight=float(spec.recipe_cfg.ldist_peak_weight),
    )
    base_criterion.set_ohem_top_frac(0.35)
    criterion: VOSLossQ4 = patch_vos_loss_q4_wave7(base_criterion, device=dev, compile_core=False)

    # Gen 9 Narrow Power-EMA (0.015/0.030/0.060 @ k=2) + Tri-SWA (85/90/95) + 0.5*EMA+0.5*SWA_95 blend!
    averagers = Gen9AveragerTracker(
        raw_model,
        total_steps=int(total_steps),
        ema_sigmas=spec.recipe_cfg.ema_sigmas,
        ema_update_every=spec.recipe_cfg.ema_update_every,
        swa_fracs=spec.recipe_cfg.swa_fracs,
        sharding=sharding,
        swa_dtype=torch.bfloat16,
        blend_ema_sigma=0.030,
    )

    # Strictly LAST: Regional Compile (`criterion=None` for Q4!) + Q2 corr_in compile + Q8 runtime hooks!
    q2_compiled_corr_in = 0
    if dev.type == "cuda" and compile_regions:
        model = apply_regional_compile(
            raw_model,
            None,
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=False,
            patch_1x1_channels_last=False,
        )
        q2_c_rep = patch_mfbank_corr_q2_wave7(
            raw_model,
            patch_mf_bank=False,
            patch_adj_corr=False,
            patch_anchor_cv=False,
            patch_mid_corr_block=False,
            compile_corr_in=True,
            compile_mid_corr=False,
        )
        q2_compiled_corr_in = int(q2_c_rep.compiled_corr_in_mods)
    else:
        model = raw_model

    q8_hook_info = (
        attach_causal_obj_dist_q8_runtime_hooks(raw_model, compile_mid=bool(compile_regions))
        if spec.enable_causal_obj_dist_q8
        else None
    )

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {arm}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{arm}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
    patch_info["q8_runtime_hooks"] = q8_hook_info
    patch_info["pillar_optimizer_routing"] = routing_audit
    patch_info["vos_loss_q4_wave7"] = {
        "enabled": True,
        "compile_core": False,
        "use_cudagraph": False,
        "peak_ldist_weight": float(spec.recipe_cfg.ldist_peak_weight),
        "enable_distractor": bool(criterion._enable_distractor),
    }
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
        "preset": spec.preset,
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


def build_comparison_vs_anchor(
    result: dict[str, Any],
    anchor_json_path: str | Path,
) -> dict[str, Any] | None:
    """Compute exact deltas against a committed Gen 8B anchor JSON (`g8b_arm4` or `g8b_arm3`)."""
    p = Path(anchor_json_path)
    if not p.exists():
        return None
    ref = json.loads(p.read_text())

    def _d(cur_v: float | None, ref_v: float | None, *, scale: float = 1.0) -> dict[str, float] | None:
        if cur_v is None or ref_v is None:
            return None
        return {
            "current": round(float(cur_v) * scale, 4),
            "anchor": round(float(ref_v) * scale, 4),
            "delta": round((float(cur_v) - float(ref_v)) * scale, 4),
        }

    cur_hl = (result.get("dual_val") or {}).get("headline") or {}
    ref_hl = (ref.get("dual_val") or {}).get("headline") or {}

    cur_ev3 = result.get("eval_v3") or {}
    cur_pri = cur_ev3.get("primary") or {}
    cur_cust = cur_ev3.get("custom") or {}
    cur_pri_v2 = ((cur_pri.get("eval_v2_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {})
    cur_pri_v3c = ((cur_pri.get("eval_v3_heads") or {}).get("eval_v3_conf_tta_full_hmm_bayes") or {})
    cur_pri_v3c_h2 = ((cur_pri.get("eval_v3_heads") or {}).get("eval_v3_conf_tta_full_hmm_v2") or {})
    cur_pri_v3m = ((cur_pri.get("eval_v3_heads") or {}).get("eval_v3_ms640_tta_full_hmm_bayes") or {})
    cur_pri_v3m_h2 = ((cur_pri.get("eval_v3_heads") or {}).get("eval_v3_ms640_tta_full_hmm_v2") or {})
    cur_cust_v2 = ((cur_cust.get("eval_v2_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {})
    cur_cust_v3c = ((cur_cust.get("eval_v3_heads") or {}).get("eval_v3_conf_tta_full_hmm_bayes") or {})
    cur_cust_v3c_h2 = ((cur_cust.get("eval_v3_heads") or {}).get("eval_v3_conf_tta_full_hmm_v2") or {})
    cur_cust_v3m = ((cur_cust.get("eval_v3_heads") or {}).get("eval_v3_ms640_tta_full_hmm_bayes") or {})
    cur_cust_v3m_h2 = ((cur_cust.get("eval_v3_heads") or {}).get("eval_v3_ms640_tta_full_hmm_v2") or {})

    ref_cat = ref.get("composed_and_tta") or {}
    ref_pri = ref_cat.get("primary") or {}
    ref_cust = ref_cat.get("custom") or {}
    ref_cust_v2 = ((ref_cust.get("tta_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {})

    best_pri_t = str(cur_hl.get("best_pri_hmm_tag", "live"))
    cur_t16_std_map = result.get("t16_eval") or {}
    cur_t16_std = cur_t16_std_map.get(best_pri_t) or cur_t16_std_map.get("live") or {}
    ref_t16_std_map = ref.get("t16_eval") or {}
    ref_pri_t = str(ref_hl.get("best_pri_hmm_tag", "live"))
    ref_t16_std = ref_t16_std_map.get(ref_pri_t) or ref_t16_std_map.get("live") or {}
    cur_t16_tta_map = result.get("t16_tta_eval") or {}
    cur_t16_tta = cur_t16_tta_map.get(best_pri_t) or cur_t16_tta_map.get("live") or next(iter(cur_t16_tta_map.values()), {})
    ref_t16_tta_map = ref.get("t16_tta_eval") or {}
    ref_t16_tta = ref_t16_tta_map.get(ref_pri_t) or ref_t16_tta_map.get("live") or next(iter(ref_t16_tta_map.values()), {})

    return {
        "anchor_arm": str(ref.get("arm", p.stem)),
        "total_steps": _d(result.get("total_steps"), ref.get("total_steps")),
        "peak_vram_gib": _d(result.get("peak_vram_gib"), ref.get("peak_vram_gib")),
        "dual_val_pri_hmm_pp": _d(cur_hl.get("best_pri_hmm_JF"), ref_hl.get("best_pri_hmm_JF"), scale=100.0),
        "dual_val_cust_macro_pp": _d(cur_hl.get("best_cust_macro_JF"), ref_hl.get("best_cust_macro_JF"), scale=100.0),
        "pri_composed_legacy_pp": _d(
            cur_pri.get("composed_s2l_rz_hmm_bayes_jf"),
            ref_pri.get("composed_s2l_rz_hmm_bayes_jf"),
            scale=100.0,
        ),
        "pri_v2_tta_full_pp": _d(
            cur_pri_v2.get("jf"), ref_pri.get("tta_hflip_composed_s2l_rz_hmm_bayes_jf"), scale=100.0
        ),
        "pri_v3_conf_vs_anchor_v2_pp": _d(
            cur_pri_v3c.get("jf"), ref_pri.get("tta_hflip_composed_s2l_rz_hmm_bayes_jf"), scale=100.0
        ),
        "pri_v3_conf_hmm_v2_vs_anchor_v2_pp": _d(
            cur_pri_v3c_h2.get("jf"), ref_pri.get("tta_hflip_composed_s2l_rz_hmm_bayes_jf"), scale=100.0
        ),
        "pri_v3_ms640_vs_anchor_v2_pp": _d(
            cur_pri_v3m.get("jf"), ref_pri.get("tta_hflip_composed_s2l_rz_hmm_bayes_jf"), scale=100.0
        ),
        "pri_v3_ms640_hmm_v2_vs_anchor_v2_pp": _d(
            cur_pri_v3m_h2.get("jf"), ref_pri.get("tta_hflip_composed_s2l_rz_hmm_bayes_jf"), scale=100.0
        ),
        "cust_v2_tta_macro26_pp": _d(cur_cust_v2.get("jf"), ref_cust_v2.get("jf"), scale=100.0),
        "cust_v2_tta_m24_pp": _d(
            cur_cust_v2.get("m24_no_aot_fred_jf"), ref_cust_v2.get("m24_no_aot_fred_jf"), scale=100.0
        ),
        "cust_v3_conf_macro26_vs_anchor_v2_pp": _d(cur_cust_v3c.get("jf"), ref_cust_v2.get("jf"), scale=100.0),
        "cust_v3_conf_m24_vs_anchor_v2_pp": _d(
            cur_cust_v3c.get("m24_no_aot_fred_jf"), ref_cust_v2.get("m24_no_aot_fred_jf"), scale=100.0
        ),
        "cust_v3_conf_hmm_v2_macro26_vs_anchor_v2_pp": _d(cur_cust_v3c_h2.get("jf"), ref_cust_v2.get("jf"), scale=100.0),
        "cust_v3_ms640_macro26_vs_anchor_v2_pp": _d(cur_cust_v3m.get("jf"), ref_cust_v2.get("jf"), scale=100.0),
        "cust_v3_ms640_m24_vs_anchor_v2_pp": _d(
            cur_cust_v3m.get("m24_no_aot_fred_jf"), ref_cust_v2.get("m24_no_aot_fred_jf"), scale=100.0
        ),
        "cust_v3_ms640_hmm_v2_macro26_vs_anchor_v2_pp": _d(cur_cust_v3m_h2.get("jf"), ref_cust_v2.get("jf"), scale=100.0),
        "t16_std_hmm_pp": _d(cur_t16_std.get("hmm_bayes_best_JF"), ref_t16_std.get("hmm_bayes_best_JF"), scale=100.0),
        "t16_tta_hmm_pp": _d(cur_t16_tta.get("hmm_bayes_best_JF"), ref_t16_tta.get("hmm_bayes_best_JF"), scale=100.0),
    }


def run_gen9_dry_run_audit(
    arm_name: str = "all",
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU comprehensive audit of Gen 9 Arm 1 (`Recipe Cure + Eval-v3`) & Arm 2 (`ObjDistQ8 + S8Win`)."""
    from second_opt.vos.data import VOSMemmapDataset
    from second_opt.vos.models import build_vos_model, partition_vos_model

    arms = (
        [G9_ARM1_RECIPE_CURE, G9_ARM2_OBJDIST_S8WIN]
        if str(arm_name).strip().lower() == "all"
        else [resolve_gen9_arm_name(arm_name)]
    )
    arm_audits: dict[str, Any] = {}
    for arm in arms:
        spec = GEN9_ARM_SPECS[arm]
        with torch.device("meta"):
            m = build_vos_model(spec.preset, t_len=8, img_size=512, hyena_backend="pytorch", grad_checkpoint=False)
        p_info = _apply_gen9_s14_model_patches(m, spec=spec, fp8_enabled=True, seed=42)
        part = partition_vos_model(m)
        comp = audit_model_compliance(m, part)
        routing = _audit_gen9_pillar_optimizer_routing(m)
        ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
        # Verify zero duplicate state_dict keys or param objects!
        p_ids = [id(p) for p in m.parameters()]
        assert len(p_ids) == len(set(p_ids)), f"Duplicate nn.Parameter detected on {arm}!"
        arm_audits[arm] = {
            "preset": spec.preset,
            "params_m": comp["params_m"],
            "n_tier1_matrices": comp["n_tier1_matrices"],
            "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
            "norm_counts": p_info["norm_counts"],
            "siren_640": p_info["siren_640"],
            "s8_window_fusion": p_info["s8_window_fusion"],
            "causal_obj_dist_q8": p_info["causal_obj_dist_q8"],
            "pillar_optimizer_routing": routing,
            "ps4x_sobel_wave8": _to_jsonable(ps4x_rep),
            "trunk_cudagraph_wrappers": p_info["trunk_cudagraph_wrappers"],
        }

    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )
    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    sib_stats = dict(ds.sibling_coverage_stats())

    # Static hygiene check across all files in gen9_frontier/
    g9_dir = Path(__file__).resolve().parent
    forbidden = (".amax(", "QuACK", "/home/catid/second", "torch.save(", "TrunkCUDAGraph", "YaadCUDAGraph", "RMSNorm2D")
    hygiene_hits: list[str] = []
    for pyf in sorted(g9_dir.glob("*.py")):
        for lineno, line in enumerate(pyf.read_text().splitlines(), start=1):
            for tok in forbidden:
                if tok in line and f'"{tok}"' not in line and f"'{tok}'" not in line:
                    hygiene_hits.append(f"{pyf.name}:{lineno}:{tok}")
    assert not hygiene_hits, f"Hygiene hits in gen9_frontier/: {hygiene_hits}"

    return {
        "arms": arm_audits,
        "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
        "sibling_coverage_pct": round(float(sib_stats.get("coverage_pct", 0.0)), 2),
        "g8b_arm4_anchor_present": DEFAULT_G8B_ARM4_ANCHOR_JSON.exists(),
        "g8b_arm3_anchor_present": DEFAULT_G8B_ARM3_ANCHOR_JSON.exists(),
        "hygiene_clean": True,
    }


def run_gen9_gpu_smoke(
    arm_name: str = G9_ARM2_OBJDIST_S8WIN,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast GB300 smoke: 256->384->512 T=8/16 + Q4 + Q8 aux/dist loss + interleave + BF16 CD + 640^2 & odd-aspect Eval-v3!"""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    arm = resolve_gen9_arm_name(arm_name)
    spec = GEN9_ARM_SPECS[arm]
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_gen9_stack(arm, total_steps=64, device=dev, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossQ4 = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: Gen9AveragerTracker = stack["averagers"]
    has_step_async = hasattr(opt, "step_async")

    def _synth(sz: int, t_len: int, b: int = 4, *, include_dist: bool = True) -> tuple[Any, ...]:
        frames = torch.randn((b, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        pm = torch.zeros((b, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, sz // 6 : sz // 3, sz // 6 : sz // 3] = 1.0
        tgt = pm.unsqueeze(1).expand(b, t_len, 1, sz, sz).contiguous()
        dist = None
        if include_dist:
            dist = torch.zeros((b, t_len, 1, sz, sz), device=dev, dtype=torch.bool)
            dist[:, :, :, (2 * sz) // 3 : (5 * sz) // 6, (2 * sz) // 3 : (5 * sz) // 6] = True
        vfm = torch.ones((b, t_len), device=dev, dtype=torch.bool)
        sw = torch.ones((b,), device=dev, dtype=torch.float32)
        return frames, pm, tgt, dist, vfm, sw

    set_lr_scale(opt, 1.0)
    model.train()
    all_finite = True
    ddp_grad_stride_mismatches: list[str] = []
    q8_grads_verified = not spec.enable_causal_obj_dist_q8
    s8_grads_verified = not spec.enable_s8_window_fusion
    q8_aux_seen = False

    def _one_step(
        frames: torch.Tensor,
        pm: torch.Tensor,
        tgt: torch.Tensor,
        dist: torch.Tensor | None,
        vfm: torch.Tensor,
        sw: torch.Tensor,
        *,
        step_idx: int,
        progress: float,
        check_grads: bool = False,
    ) -> float:
        nonlocal all_finite, ddp_grad_stride_mismatches, q8_grads_verified, s8_grads_verified, q8_aux_seen
        apply_annealed_loss_scalars(crit, progress)
        aug_p = compute_gen9_stage_aug_params(
            progress, img_size=int(frames.shape[-1]), use_synth_t16=(int(frames.shape[1]) > 8), cfg=spec.recipe_cfg
        )
        crit.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
        crit.set_distractor_loss_weight(float(aug_p["distractor_loss_weight"]))

        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tgt)
            extra: dict[str, Any] = {"distractor_mask": dist}
            if corr_aux:
                extra["corr_aux_dict"] = corr_aux
            loss, _ = crit(
                out["mask_logits"],
                tgt,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=vfm,
                sample_weights=sw,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=False,
                **extra,
            )
            if spec.enable_causal_obj_dist_q8 and "q8_bias_s4" in out and "q8_bg_lse_s4" in out:
                q8_aux_seen = True
                l_q8, _ = compute_causal_obj_dist_q8_loss(
                    out["q8_bias_s4"],
                    out["q8_bg_lse_s4"],
                    tgt,
                    distractor_mask=dist,
                    valid_frame_mask=vfm,
                    aux_weight=spec.q8_aux_weight,
                    dist_weight=spec.q8_dist_weight,
                )
                loss = loss + l_q8
        loss.backward()
        if check_grads:
            ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
            if spec.enable_causal_obj_dist_q8:
                q8_mod = getattr(getattr(raw_model.mid_corr_block, "_orig_mod", raw_model.mid_corr_block), "obj_dist_q8")
                for pn, p in q8_mod.named_parameters():
                    if p.grad is None or not bool(torch.isfinite(p.grad).all().item()):
                        raise RuntimeError(f"Missing/non-finite CausalObjDistQ8 grad on {pn}!")
                q8_grads_verified = True
            if spec.enable_s8_window_fusion:
                s8_mod = getattr(getattr(raw_model.decoder, "_orig_mod", raw_model.decoder), "s8_win_fusion")
                for pn, p in s8_mod.named_parameters():
                    if p.grad is None or not bool(torch.isfinite(p.grad).all().item()):
                        raise RuntimeError(f"Missing/non-finite S8WindowFusion grad on {pn}!")
                s8_grads_verified = True
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        averagers.update(step_idx)
        ev1.record()
        ev1.synchronize()
        lf = float(loss.detach().item())
        if not math.isfinite(lf):
            all_finite = False
        return float(ev0.elapsed_time(ev1))

    stage_ms: dict[str, float] = {}
    prev_sz: int | None = None
    step_ctr = 0
    for sz, t_len in ((256, 8), (384, 8), (512, 8), (512, 16)):
        if prev_sz is not None and sz != prev_sz:
            _reset_gen8a_nvfp4_rings(raw_model)
        prev_sz = sz
        b_in = _synth(sz, t_len, include_dist=(t_len == 8))
        ts = []
        for i in range(6):
            step_ctr += 1
            ts.append(
                _one_step(
                    *b_in,
                    step_idx=step_ctr,
                    progress=0.25 + 0.02 * step_ctr,
                    check_grads=(sz == 512 and t_len == 8 and i == 4),
                )
            )
        stage_ms[f"{sz}_T{t_len}"] = round(statistics.median(ts[3:]), 3)

    if hasattr(opt, "on_precision_switch"):
        opt.on_precision_switch()
    b8 = _synth(512, 8, include_dist=True)
    b16 = _synth(512, 16, include_dist=False)
    c_il = dynamo_compile_count()
    for _ in range(2):
        step_ctr += 1
        _one_step(*b8, step_idx=step_ctr, progress=0.80)
        step_ctr += 1
        _one_step(*b16, step_idx=step_ctr, progress=0.82)
    interleave_recompiles = int(dynamo_compile_count() - c_il)

    # Step-90% BF16 cooldown + populate swa_95
    c_cd = dynamo_compile_count()
    cooldown_info = _apply_gen8a_cooldown_bf16(raw_model, opt)
    _one_step(*b8, step_idx=62, progress=0.95)
    _one_step(*b16, step_idx=63, progress=0.98)
    _one_step(*b8, step_idx=64, progress=0.99)
    cooldown_recompiles = int(dynamo_compile_count() - c_cd)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

    # Verify blend_ema030_swa95 exact 0.0 live-weight restoration!
    ref_p = [p.detach().clone() for p in raw_model.parameters()]
    with averagers.swap_in_tag(averagers.blend_tag) as ok:
        assert ok is True
    max_blend_restore_diff = max(
        float((p - rp).abs().max().item()) for p, rp in zip(raw_model.parameters(), ref_p)
    )
    del ref_p

    # Verify 640^2 (`40x40`!) + odd-aspect (`384x512`) eval under eval_eager_guard (0 recompiles, 0 cache delta!)
    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
    raw_model.eval()
    c_ev = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    f640 = torch.randn((2, 8, 3, 640, 640), device=dev, dtype=torch.bfloat16)
    pm640 = torch.zeros((2, 1, 640, 640), device=dev, dtype=torch.float32)
    pm640[:, :, 120:240, 140:260] = 1.0
    fodd = torch.randn((2, 8, 3, 384, 512), device=dev, dtype=torch.bfloat16)
    pmodd = torch.zeros((2, 1, 384, 512), device=dev, dtype=torch.float32)
    pmodd[:, :, 90:180, 110:210] = 1.0
    with torch.inference_mode(), eval_eager_guard(raw_model), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o640 = raw_model(f640, pm640, return_aux=False)
        oodd = raw_model(fodd, pmodd, return_aux=False)
    eval_recompiles = int(dynamo_compile_count() - c_ev)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after - cache_before)
    eval_640_and_odd_ok = (
        tuple(o640["mask_logits"].shape) == (2, 8, 1, 640, 640)
        and tuple(oodd["mask_logits"].shape) == (2, 8, 1, 384, 512)
        and bool(torch.isfinite(o640["mask_logits"]).all().item())
        and bool(torch.isfinite(oodd["mask_logits"]).all().item())
    )
    q8_state_box_empty = (
        getattr(raw_model, "_gen9_q8_state_box", {}).get("q_state") is None
    )
    s14_info = stack["s14_info"]
    n_cg = _count_trunk_cudagraph_wrappers(raw_model)

    del stack, model, raw_model, crit, opt, zclip, averagers, b8, b16, f640, pm640, fodd, pmodd, o640, oodd
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": arm,
        "all_finite": bool(all_finite),
        "q8_aux_seen": bool(q8_aux_seen or not spec.enable_causal_obj_dist_q8),
        "q8_grads_verified": bool(q8_grads_verified),
        "s8_grads_verified": bool(s8_grads_verified),
        "q8_state_box_empty": bool(q8_state_box_empty),
        "max_blend_restore_diff": max_blend_restore_diff,
        "trunk_cudagraph_wrappers": int(n_cg),
        "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
        "stage_median_ms": stage_ms,
        "peak_vram_gib": peak_vram_gib,
        "interleave_recompiles": interleave_recompiles,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "eval_640_and_odd_ok": bool(eval_640_and_odd_ok),
        "pillar_optimizer_routing": s14_info["pillar_optimizer_routing"],
    }


def run_gen9_iso_time(
    arm_name: str = G9_ARM1_RECIPE_CURE,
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
    tmp_dir: str | Path | None = None,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute one `180s` DDP-native Gen 9 Frontier showdown arm with guaranteed `/dev/shm` cleanup."""
    arm = resolve_gen9_arm_name(arm_name)
    spec = GEN9_ARM_SPECS[arm]
    eff_tmp = tmp_dir if tmp_dir is not None else f"{DEFAULT_GEN9_TMP_ROOT}/{spec.short}"
    tmp_path = _ensure_clean_shm_tmp(eff_tmp)
    try:
        return _run_gen9_iso_time_impl(
            arm=arm,
            spec=spec,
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
            skip_val=skip_val,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
        if tmp_dir is None:
            parent_root = Path(DEFAULT_GEN9_TMP_ROOT)
            try:
                if parent_root.exists() and not any(parent_root.iterdir()):
                    parent_root.rmdir()
            except OSError:
                pass


def _run_gen9_iso_time_impl(
    *,
    arm: str,
    spec: Gen9ArmSpec,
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
    skip_val: bool,
) -> dict[str, Any]:
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    device = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    gc.collect()

    # ---- Phase 1: Multi-Stage Iso-Time Calibration ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_gen9_stack(arm, total_steps=100, device=device, seed=seed)
        pref_p = _build_gen9_prefetcher(
            train_manifest, batch_size=4, device=device, seed=seed + 777, augment=augment, cfg=spec.recipe_cfg
        )
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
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
                        probe["raw_model"], batch, return_aux=True, progress=0.5, meta=meta
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe["model"](batch.frames, batch.prompt_mask, **fwd_kw)
                        corr_aux = out.get("corr_aux")
                        if corr_aux:
                            corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                        dist_m = getattr(batch, "distractor_mask", None)
                        extra: dict[str, Any] = {"distractor_mask": dist_m}
                        if corr_aux:
                            extra["corr_aux_dict"] = corr_aux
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
                        if spec.enable_causal_obj_dist_q8 and "q8_bias_s4" in out and "q8_bg_lse_s4" in out:
                            l_q8, _ = compute_causal_obj_dist_q8_loss(
                                out["q8_bias_s4"],
                                out["q8_bg_lse_s4"],
                                batch.target_masks,
                                distractor_mask=dist_m,
                                valid_frame_mask=batch.valid_frame_mask,
                                ignore_pixel_mask=batch.ignore_pixel_mask,
                                aux_weight=spec.q8_aux_weight,
                                dist_weight=spec.q8_dist_weight,
                            )
                            loss = loss + l_q8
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
            float(budget_s), calib_ms, curriculum, sprint_dense_cooldown_frac=0.0
        )

    # ---- Phase 2: Fresh Seed=42 Iso-Time Training Run ----
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack = build_gen9_stack(arm, total_steps=total_steps, device=device, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion: VOSLossQ4 = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: Gen9AveragerTracker = stack["averagers"]
    has_step_async = hasattr(optimizer, "step_async")

    pref = _build_gen9_prefetcher(
        train_manifest, batch_size=4, device=device, seed=seed, augment=augment, cfg=spec.recipe_cfg
    )
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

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
    ldist_active_steps = 0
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
            apply_annealed_loss_scalars(criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)

            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                ring_reset_events.append(_reset_gen8a_nvfp4_rings(raw_model))
            prev_img_size = int(cur_st.img_size)

            # Gen 9 Stationary Cooldown (`aug_cooldown_end_frac=0.90`) + Annealed L_dist + Monotonic TSP!
            aug_p = compute_gen9_stage_aug_params(
                progress,
                img_size=int(cur_st.img_size),
                use_synth_t16=bool(cur_st.use_synth_t16),
                cfg=spec.recipe_cfg,
            )
            criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            cur_ldist_w = float(aug_p["distractor_loss_weight"])
            criterion.set_distractor_loss_weight(cur_ldist_w)
            if augment and hasattr(pref, "set_aug_probs"):
                pref.set_aug_probs(
                    occ_aug_prob=float(aug_p["occ_aug_prob"]),
                    copy_paste_prob=float(aug_p["copy_paste_prob"]),
                    tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                    anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                    scale_jitter_prob=float(aug_p["scale_jitter_prob"]),
                    monotonic_tsp_prob=float(aug_p["monotonic_tsp_prob"]),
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

            dist_m = getattr(batch, "distractor_mask", None)
            if cur_ldist_w > 0.0 and dist_m is not None:
                ldist_active_steps += 1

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
                extra: dict[str, Any] = {"distractor_mask": dist_m}
                if corr_aux:
                    extra["corr_aux_dict"] = corr_aux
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
                if spec.enable_causal_obj_dist_q8 and "q8_bias_s4" in out and "q8_bg_lse_s4" in out:
                    q8_dist_eff = spec.q8_dist_weight if cur_ldist_w > 0.0 else 0.0
                    l_q8, _ = compute_causal_obj_dist_q8_loss(
                        out["q8_bias_s4"],
                        out["q8_bg_lse_s4"],
                        batch.target_masks,
                        distractor_mask=dist_m,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        aux_weight=spec.q8_aux_weight,
                        dist_weight=q8_dist_eff,
                    )
                    loss = loss + l_q8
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
                        int(dynamo_compile_count() - stage_lock_compile[skey]),
                    )
                if seen > 3:
                    stage_step_ms.setdefault(skey, []).append(step_ms)
    finally:
        pref.close()

    torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t_train0
    if in_bf16_cooldown:
        bf16_cooldown_recompiles = int(dynamo_compile_count() - c_before_bf16_cd)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
    weight_rms_end = measure_optimizer_group_weight_rms(optimizer)
    zclip_clip_count = int(zclip_clipped_gpu.item())
    zclip_clip_frac_pct = round(100.0 * float(zclip_clip_count) / float(max(1, total_steps)), 3)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    eval_criterion = unpatch_vos_loss_q4_wave7(criterion).to(device)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val (ALL 8 Gen 9 Weight Tags!) + Eval-v2 & Eval-v3 (Conf + 512/640) + T=16 ----
    dual_val_res = None
    eval_v3_res = None
    t16_eval_res = None
    t16_tta_eval_res = None
    eval_recompiles = 0
    eval_cache_delta = 0
    if not skip_val:
        c_before_eval = dynamo_compile_count()
        cache_before_eval, _ = snapshot_dynamic_caches(raw_model)

        pri_split = CachedVOSValSplit(
            primary_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        cust_split = CachedVOSValSplit(
            custom_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        dual_val_res = evaluate_full_dual_val(
            raw_model,
            criterion=eval_criterion,
            averagers=averagers,
            primary_split=pri_split,
            custom_split=cust_split,
            device=device,
        )
        best_pri_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
        best_cust_tag = str(dual_val_res["headline"]["best_cust_raw_tag"])
        active_tags = set(averagers.active_tags())

        def _run_eval_v3_for_tag(tag: str, manifest: str | Path) -> dict[str, Any]:
            if tag != "live" and tag in active_tags:
                with averagers.swap_in_tag(tag) as swapped:
                    if swapped:
                        return evaluate_gen9_eval_v3_manifest(
                            raw_model,
                            manifest,
                            device=device,
                            batch_size=val_batch_size,
                            max_batches=val_max_batches,
                            eval_v3_conf_tta=True,
                            eval_v3_ms640_tta=bool(spec.enable_siren_640),
                            enable_roi_guard4=True,
                            enable_chunk1_cache_share=True,
                        )
            return evaluate_gen9_eval_v3_manifest(
                raw_model,
                manifest,
                device=device,
                batch_size=val_batch_size,
                max_batches=val_max_batches,
                eval_v3_conf_tta=True,
                eval_v3_ms640_tta=bool(spec.enable_siren_640),
                enable_roi_guard4=True,
                enable_chunk1_cache_share=True,
            )

        eval_v3_res = {
            "best_pri_tag": best_pri_tag,
            "best_cust_tag": best_cust_tag,
            "primary": _run_eval_v3_for_tag(best_pri_tag, primary_val_manifest),
            "custom": _run_eval_v3_for_tag(best_cust_tag, custom_val_manifest),
        }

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
                        raw_model, val_split=t16_pri_split, synth_config="default_r7", target_t=16, seed=2026, device=device
                    )
                    t16_tta_eval_res[best_pri_tag] = evaluate_long_horizon_t16(
                        tta_wrap, val_split=t16_pri_split, synth_config="default_r7", target_t=16, seed=2026, device=device
                    )
        else:
            t16_tta_eval_res["live"] = evaluate_long_horizon_t16(
                tta_wrap, val_split=t16_pri_split, synth_config="default_r7", target_t=16, seed=2026, device=device
            )
        del tta_wrap

        eval_recompiles = int(dynamo_compile_count() - c_before_eval)
        cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache_after_eval - cache_before_eval)

    wall_s = time.perf_counter() - t_wall0
    stage_medians = {k: round(statistics.median(v), 3) for k, v in stage_step_ms.items() if v}
    tiny_summary = _extract_tiny_object_summary(dual_val_res) if dual_val_res is not None else None

    result: dict[str, Any] = _to_jsonable(
        {
            "arm": arm,
            "short": spec.short,
            "description": spec.description,
            "preset": spec.preset,
            "enable_siren_640": bool(spec.enable_siren_640),
            "enable_causal_obj_dist_q8": bool(spec.enable_causal_obj_dist_q8),
            "enable_s8_window_fusion": bool(spec.enable_s8_window_fusion),
            "recipe_cure_config": _to_jsonable(spec.recipe_cfg),
            "averager_summary": averagers.get_summary(),
            "ldist_active_steps": int(ldist_active_steps),
            "loss_kernel": "vos_loss_q4_wave7",
            "wd_regime_tag": spec.wd_regime_tag,
            "curriculum": GEN8A_CURRICULUM_NAME,
            "schedule": GEN8A_SCHEDULE_NAME,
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
            "eval_v3": eval_v3_res,
            "tiny_object_summary": tiny_summary,
            "t16_eval": t16_eval_res,
            "t16_tta_eval": t16_tta_eval_res,
        }
    )
    result["comparison_vs_g8b_arm4"] = build_comparison_vs_anchor(result, DEFAULT_G8B_ARM4_ANCHOR_JSON)
    result["comparison_vs_g8b_arm3"] = build_comparison_vs_anchor(result, DEFAULT_G8B_ARM3_ANCHOR_JSON)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track 2 Gen 9 Frontier Showdown: Recipe Cure + Eval-v3 (Arm 1) & CausalObjDistQ8 + S8WindowFusion (Arm 2)."
    )
    p.add_argument(
        "--arm",
        type=str,
        default="arm1",
        help="Arm name/alias: arm1 (g9_arm1_recipe_cure_evalv3), arm2 (g9_arm2_causal_objdist_q8_s8win), or all (--dry-run).",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--budget-s", type=float, default=180.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--t16-val-batch-size", type=int, default=8)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--tmp-dir", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        res = run_gen9_dry_run_audit(args.arm)
    elif args.smoke:
        res = run_gen9_gpu_smoke(args.arm, seed=args.seed)
    else:
        if str(args.arm).strip().lower() == "all":
            raise ValueError("Run strictly 1 arm per gpu_lock.sh hold (pass --arm arm1 or --arm arm2)!")
        res = run_gen9_iso_time(
            args.arm,
            steps=args.steps,
            budget_s=None if args.steps is not None else args.budget_s,
            seed=args.seed,
            val_batch_size=args.val_batch_size,
            t16_val_batch_size=args.t16_val_batch_size,
            val_max_batches=args.val_max_batches,
            augment=not args.no_augment,
            tmp_dir=args.tmp_dir,
            skip_val=args.skip_val,
        )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
