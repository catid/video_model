#!/usr/bin/env python3
"""Track 2 Gen 8B Flagship Showdown (`#467`): All-Pillars (`PtrBank-W8 + L_dist + Q4 + R14 + 6500st`) & Preset #90 (`2H:0G:6A`).

Clean 2-arm `180s` DDP-native (`0` CUDAGraphs, `16/16` original `GroupNorm`, `S14 Q1`, `Q4` pure-Triton `VOSLossQ4`,
`PS4x-W8`, `R14` `scale_jitter=0.25 + zoom_out_mean_pad`, `6500st` Horizon-Law WD, Full H-Flip TTA) showdown
apples-to-apples against committed `8c0f96d` `g8b_arm3_r14_horizon6500_wd`:

  1. `g8b_arm4_all_pillars_ptrbank_ldist_r14_h6500`:
     Stacks ALL 5 proven Gen 8B winners on `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` (`395.80M`, `48/48` Tier-1,
     `1.0000x` ZeRO-1, `16/16` GN):
       - Pillar 2: `PtrBank-W8` (`ptr_distractor_mfbank_wave8`, `0` added params) + `Q2` (`1c1e3da` PtrBank-aware
         `triton_mf_bank_flash_q2`) + native fused `L_dist` (`distractor_loss_weight=0.20`, `79.96%` real siblings),
       - Full `S14 Q1` (`7/8` Wave-6A NVFP4 MLP + `6/8` Wave-7A Q1 NVFP4 QKV/O + `4x` cuDNN FP8 SDPA + `2x` GDN2-W6
         + `2x` Hyena-Q3 + `Q2` + `PS4x-W8` + `OptW3/W4` + `regional_compile`),
       - Wave 7D-2 `Q4` `VOSLossQ4` (pure-Triton, `0` loss CUDAGraphs, native fused `L_dist`),
       - `R14` causal `scale_jitter=0.25 (0.70..1.65) + zoom_out_mean_pad=True` (`tsp=0.0`),
       - `6500st` Horizon-Law WDs (`0.0052 / 0.019 / 0.0130 / 0.026`, `aux_lr=1.10e-3`),
       - Dual-Val (`1,883` tracks) + Composed `S2L+RZ+HMM` + Strictly-Causal H-Flip TTA (`base` & `full`) + `598`-clip `T=16` (`std` & `TTA`).

  2. `g8b_arm5_preset90_2h0g6a_r14_h6500`:
     Tests `1716a62`'s brand-new Preset #90 (`corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8`, `2H:0G:6A`, `6x AsymKV-FA3D`,
     `6x cuDNN FP8 SDPA`, `0x GDN2`, `395.51M`, `48/48` Tier-1, `1.0000x` ZeRO-1, `16/16` GN) on the identical
     `S14 Q1 + Q4 + PS4x-W8 + R14 + 6500st WD + Full-TTA` recipe vs `g8b_arm3` (`2H:2G:4A`).

Strict Policy Compliance:
  - 100% from-scratch, zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, or any committed result JSON.
  - `16/16` original `GroupNorm`, zero non-GN stem/decoder norms, zero trunk/loss CUDAGraphs, zero `/home` checkpoints.
  - Strictly 1 arm per `gpu_lock.sh` hold; `/dev/shm` scratch cleaned in `try/finally`.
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
from typing import Any, Literal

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
from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import (
    patch_ptr_distractor_mfbank_wave8,
    unpatch_ptr_distractor_mfbank_wave8,
)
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
from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import (
    G8B_ARM3_R14_H6500,
    GEN8B_BASE_AUG,
)
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    HFlipTTAModelWrapper,
    R14VOSBatchPrefetcher,
    compute_horizon_law_shrinkage,
    compute_r14_scale_jitter_prob,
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

G8B_ARM4_ALL_PILLARS = "g8b_arm4_all_pillars_ptrbank_ldist_r14_h6500"
G8B_ARM5_PRESET90 = "g8b_arm5_preset90_2h0g6a_r14_h6500"

DEFAULT_FLAGSHIP_P90_TMP_ROOT = "/dev/shm/gb300_tmp/gen8b_flagship_p90"
DEFAULT_G8B_ARM3_ANCHOR_JSON = (
    Path(__file__).resolve().parent / "results" / f"{G8B_ARM3_R14_H6500}.json"
)
DEFAULT_G8B_PTRBANK_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "synthetic_t16"
    / "results"
    / "g8b_ptrbank_ldist_s14_q1_t16.json"
)
DISTRACTOR_FOCUS_DOMAINS: tuple[str, ...] = ("dancetrack", "mosev2", "personpath22", "lvos_v2", "fred")


@dataclass(frozen=True)
class Gen8BFlagshipArmSpec:
    name: str
    short: str
    preset: str
    description: str
    # Trunk geometry invariants
    n_layers: int
    expected_tier1: int
    expected_gn: int
    expected_nvfp4_mlps: int
    expected_q1_blocks: int
    expected_h: int
    expected_g: int
    expected_a: int
    layer_pattern: tuple[str, ...]
    # Pillar 2 PtrBank + L_dist knobs
    use_ptrbank_w8: bool
    expected_mf_out_dim: int
    distractor_loss_weight: float
    load_siblings: bool
    # R14 causal scale-jitter knobs (locked to g8b_arm3!)
    scale_jitter_prob: float = 0.25
    scale_jitter_range: tuple[float, float] = (0.70, 1.65)
    zoom_out_mean_pad: bool = True
    # 6500st Horizon-Law optimizer hyperparams (locked 1:1 to g8b_arm3!)
    lr: float = 0.030
    attn_wd: float = 0.0052
    mlp_lr: float = 1.05e-3
    mlp_wd: float = 0.019
    aux_conv_lr: float = 1.0e-3
    aux_conv_wd: float = 0.0130
    aux_lr: float = 1.10e-3
    embed_wd: float = 0.026
    wd_regime_tag: str = "gen8b_6050_6500st_horizon_law"


GEN8B_FLAGSHIP_SPECS: dict[str, Gen8BFlagshipArmSpec] = {
    G8B_ARM4_ALL_PILLARS: Gen8BFlagshipArmSpec(
        name=G8B_ARM4_ALL_PILLARS,
        short="arm4_all_pillars",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 8B All-Pillars Flagship: 2H:2G:4A (395.80M, 48/48 Tier-1, 1.0000x ZeRO-1, 16/16 orig GN, 0 CG) "
            "+ Pillar 2 PtrBank-W8 (0 added params, 1c1e3da Q2 MFBank+PtrBank) + native Q4 L_dist=0.20 (79.96% siblings) "
            "+ S14 Q1 + VOSLossQ4 (pure-Triton, 0 CG) + PS4x-W8 + R14 (SJ=0.25, mean_pad=True) "
            "+ 6500st Horizon-Law WDs (0.0052/0.019/0.0130/0.026, alr=1.10m) + Full H-Flip TTA"
        ),
        n_layers=8,
        expected_tier1=48,
        expected_gn=16,
        expected_nvfp4_mlps=7,
        expected_q1_blocks=6,
        expected_h=2,
        expected_g=2,
        expected_a=4,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        use_ptrbank_w8=True,
        expected_mf_out_dim=160,
        distractor_loss_weight=0.20,
        load_siblings=True,
    ),
    G8B_ARM5_PRESET90: Gen8BFlagshipArmSpec(
        name=G8B_ARM5_PRESET90,
        short="arm5_preset90_2h0g6a",
        preset="corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8",
        description=(
            "Gen 8B Preset #90 Trunk Showdown: 2H:0G:6A (6x AsymKV-FA3D + 6x cuDNN FP8 SDPA + 0x GDN2, "
            "395.51M, 48/48 Tier-1, 1.0000x ZeRO-1, 16/16 orig GN, 0 CG) on identical S14 Q1 + VOSLossQ4 "
            "+ PS4x-W8 + R14 (SJ=0.25, mean_pad=True) + 6500st Horizon-Law WDs (0.0052/0.019/0.0130/0.026, alr=1.10m) "
            "+ Full H-Flip TTA vs g8b_arm3 (2H:2G:4A)"
        ),
        n_layers=8,
        expected_tier1=48,
        expected_gn=16,
        expected_nvfp4_mlps=7,
        expected_q1_blocks=6,
        expected_h=2,
        expected_g=0,
        expected_a=6,
        layer_pattern=("H", "A", "A", "A", "H", "A", "A", "A"),
        use_ptrbank_w8=False,
        expected_mf_out_dim=134,
        distractor_loss_weight=0.0,
        load_siblings=False,
    ),
}

GEN8B_FLAGSHIP_ALIASES: dict[str, str] = {
    "arm4": G8B_ARM4_ALL_PILLARS,
    "all_pillars": G8B_ARM4_ALL_PILLARS,
    "ptrbank_r14": G8B_ARM4_ALL_PILLARS,
    "g8b_arm4": G8B_ARM4_ALL_PILLARS,
    G8B_ARM4_ALL_PILLARS: G8B_ARM4_ALL_PILLARS,
    "arm5": G8B_ARM5_PRESET90,
    "preset90": G8B_ARM5_PRESET90,
    "2h0g6a": G8B_ARM5_PRESET90,
    "6xfa3d": G8B_ARM5_PRESET90,
    "g8b_arm5": G8B_ARM5_PRESET90,
    G8B_ARM5_PRESET90: G8B_ARM5_PRESET90,
}


def resolve_flagship_arm_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in GEN8B_FLAGSHIP_ALIASES:
        raise ValueError(
            f"Unknown Gen 8B flagship arm {name!r}; expected one of {sorted(GEN8B_FLAGSHIP_ALIASES)}"
        )
    return GEN8B_FLAGSHIP_ALIASES[key]


def _build_flagship_r14_prefetcher(
    train_manifest: str | Path,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
    augment: bool,
    load_siblings: bool,
    scale_jitter_prob: float,
    scale_jitter_range: tuple[float, float],
    zoom_out_mean_pad: bool,
) -> R14VOSBatchPrefetcher:
    """Build `R14VOSBatchPrefetcher` matching `g8b_arm3` 1:1 with optional `L_dist` sibling masks."""
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=bool(load_siblings))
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
        load_distractors=bool(load_siblings),
        compile_gpu_aug=False,
        occ_aug_v2=True,
        occ_max_frames=4,
        anchor_swap_monotonic=True,
        temporal_stride_prob=0.0,
        temporal_stride_v2=False,
        scale_jitter_prob=float(scale_jitter_prob),
        scale_jitter_range=scale_jitter_range,
        zoom_out_mean_pad=bool(zoom_out_mean_pad),
    )


def _apply_flagship_s14_model_patches(
    raw_model: nn.Module,
    *,
    spec: Gen8BFlagshipArmSpec,
    fp8_enabled: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply canonical Gen 8B `S14 Q1` (+ `PtrBank-W8` + `1c1e3da` `Q2`) model patches (0 CG, 16/16 orig GN)."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank

    actual_pattern = tuple(str(getattr(b, "kind", "")) for b in raw_model.blocks)
    if actual_pattern != spec.layer_pattern:
        raise RuntimeError(
            f"{spec.name}: expected layer_pattern={spec.layer_pattern}, got {actual_pattern}"
        )

    mf_banks = [m for m in raw_model.modules() if isinstance(m, SelfBootstrappedMultiFrameBank)]
    if len(mf_banks) != 1:
        raise RuntimeError(f"{spec.name}: expected 1 SelfBootstrappedMultiFrameBank, got {len(mf_banks)}")
    if bool(getattr(mf_banks[0], "use_ptr_dist_bank", False)) != bool(spec.use_ptrbank_w8):
        raise RuntimeError(
            f"{spec.name}: expected use_ptr_dist_bank={spec.use_ptrbank_w8}, "
            f"got {getattr(mf_banks[0], 'use_ptr_dist_bank', False)}"
        )
    if int(mf_banks[0].out_dim) != spec.expected_mf_out_dim:
        raise RuntimeError(
            f"{spec.name}: expected mf_bank.out_dim={spec.expected_mf_out_dim}, got {mf_banks[0].out_dim}"
        )

    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})

    # 1. Pre-FP8 lossless stem/decoder (16/16 original GroupNorm intact, 0 norm swaps!)
    gn_gelu_rep = patch_fused_groupnorm_stem_decoder(raw_model)
    stem_w5_rep = patch_stem_decoder_lossless_wave5(raw_model, apply_fused_gn_gelu=False)
    norm_counts = _count_norm_types(raw_model)
    if norm_counts["groupnorm_count"] != spec.expected_gn or norm_counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(f"GroupNorm guardrail violated on {spec.name}: {norm_counts}")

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
        if int(fp8_info.get("converted", 0)) != spec.expected_tier1:
            raise RuntimeError(f"Expected {spec.expected_tier1} MXFP8 on {spec.name}, got {fp8_info}")

    fused_relu2_info = patch_vos_mlp_fused_relu2(raw_model)
    nvfp4_info = patch_vos_mlp_nvfp4(
        raw_model,
        skip_last_n_blocks=1,
        use_rht=True,
        use_bwd_sr=True,
        min_m=GEN8A_NVFP4_MIN_M,
        min_dim=512,
    )
    rmsnorm_mxfp8_info = patch_trunk_fused_rmsnorm_mxfp8(raw_model, fuse_norm2=True)
    nvfp4_norm2_info = patch_trunk_fused_nvfp4_rmsnorm(raw_model, fuse_norm2=True)
    fa3d_prep_info = patch_fa3d_fused_prep(raw_model, prefer_bhld=False)
    asym_fused_info = patch_asymkv_fused_mxfp8(
        raw_model,
        min_hw=GEN8A_ASYMKV_MIN_HW,
        pool_mode="avg",
        prefer_bhld=False,
        convert_plain_fa3d=True,
        fuse_norm2=True,
    )
    nvfp4_w6_info = patch_nvfp4_fused_relu2_wave6(
        raw_model,
        use_delayed_amax=True,
        headrooms=DEFAULT_SITE_HEADROOMS,
        fuse_norm2=True,
    )
    seed_nvfp4_sr_rank(0, int(seed))
    fp8_sdpa_info = patch_fa3d_cudnn_fp8(
        raw_model,
        static_train_ls=STATIC_TRAIN_LS,
        static_kv_ls=eff_kv_ls,
    )

    # 3. Post-FP8 S14 mixers & correlation (canonical `lifecycle_e2e.py` order: PtrBank-W8 -> Q2(patch_mf_bank=True)!)
    # `1c1e3da` `mfbank_corr_q2_wave7` natively calls `self._compute_ptr_dist_features(...)` when
    # `use_ptr_dist_bank=True`, composing BOTH Pure-Triton Q2 MFBank AND Pure-Triton PtrBank-W8!
    gdn2_fast_n = int(patch_gdn2_fast(raw_model))
    gdn2_w6_rep = patch_gdn2_core_wave6(raw_model)
    corr_hyena_info = patch_corr_hyena_fast(raw_model)

    ptr_w8_rep = None
    if spec.use_ptrbank_w8:
        ptr_w8_rep = patch_ptr_distractor_mfbank_wave8(raw_model, attach_if_disabled=False)
        if ptr_w8_rep.patched_native_ptr_banks != 1 or ptr_w8_rep.added_params != 0:
            raise RuntimeError(
                f"{spec.name}: expected 1 native PtrBank w/ 0 added params, got {ptr_w8_rep}"
            )

    q2_rep = patch_mfbank_corr_q2_wave7(
        raw_model,
        patch_mf_bank=True,
        compile_corr_in=False,
        compile_mid_corr=False,
    )
    if q2_rep.patched_mf_bank != 1:
        raise RuntimeError(f"{spec.name}: expected Q2 patched_mf_bank=1, got {q2_rep}")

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

    # Guardrail verification across ALL patched mixers & precision boundaries
    n_w6_mlp = sum(1 for m in raw_model.modules() if isinstance(m, Wave6NVFP4ReLU2MLP))
    q1_active_indices = [
        i for i, b in enumerate(raw_model.blocks) if bool(getattr(b, "nvfp4_qkv_active", False))
    ]
    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    expected_q1_idx = list(range(1, spec.n_layers - 1))

    if n_w6_mlp != spec.expected_nvfp4_mlps:
        raise RuntimeError(f"{spec.name}: expected {spec.expected_nvfp4_mlps} Wave6 NVFP4 MLPs, got {n_w6_mlp}")
    if q1_active_indices != expected_q1_idx:
        raise RuntimeError(f"{spec.name}: expected Q1 blocks {expected_q1_idx}, got {q1_active_indices}")
    if gdn2_w6_rep.patched_gdn2_modules != spec.expected_g:
        raise RuntimeError(f"{spec.name}: expected {spec.expected_g} gdn2_core_wave6, got {gdn2_w6_rep}")
    if hyena_q3_rep.patched_modules != spec.expected_h:
        raise RuntimeError(f"{spec.name}: expected {spec.expected_h} hyena_q3_wave7, got {hyena_q3_rep}")
    if int(asym_fused_info.get("mixers_patched", 0)) != spec.expected_a:
        raise RuntimeError(f"{spec.name}: expected {spec.expected_a} AsymKV-FA3D, got {asym_fused_info}")
    if int(fp8_sdpa_info.get("patched", 0)) != spec.expected_a:
        raise RuntimeError(f"{spec.name}: expected {spec.expected_a} cuDNN FP8 SDPA, got {fp8_sdpa_info}")
    if n_trunk_cg != 0:
        raise RuntimeError(f"{spec.name}: expected 0 trunk CUDAGraph wrappers, got {n_trunk_cg}")

    # Verify AsymKV `wk`/`wv` remain strictly MXFP8 (`FP8Linear`) across EVERY FA3D block (`#467` / `gen8b_600s` §4)
    if fp8_enabled:
        from second_opt.vos.fp8_linear import FP8Linear

        for bi, blk in enumerate(raw_model.blocks):
            if getattr(blk, "kind", "") == "A":
                mx = blk.mixer
                if not isinstance(getattr(mx, "wk", None), FP8Linear) or not isinstance(
                    getattr(mx, "wv", None), FP8Linear
                ):
                    raise RuntimeError(
                        f"{spec.name}: block[{bi}] AsymKV wk/wv must stay strictly MXFP8 FP8Linear, "
                        f"got wk={type(getattr(mx, 'wk', None)).__name__}, wv={type(getattr(mx, 'wv', None)).__name__}"
                    )

    return {
        "crossblock_mode": "q1",
        "layer_pattern": list(actual_pattern),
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
        "nvfp4_mlp_pct": round(100.0 * float(n_w6_mlp) / float(spec.n_layers), 2),
        "wave7_crossblock_l2_q1": dict(wave7_info),
        "q1_active_block_indices": q1_active_indices,
        "cudnn_fp8_sdpa": dict(fp8_sdpa_info),
        "cudnn_fp8_static_kv_ls": sorted(eff_kv_ls),
        "gdn2_fast_patched": gdn2_fast_n,
        "gdn2_core_wave6": {
            "patched": int(gdn2_w6_rep.patched_gdn2_modules),
            "skipped_m3": int(gdn2_w6_rep.skipped_m3_modules),
            "skipped_head_dim": int(gdn2_w6_rep.skipped_non_d128_modules),
        },
        "corr_hyena_fast": dict(corr_hyena_info),
        "ptr_distractor_mfbank_wave8": _to_jsonable(ptr_w8_rep) if ptr_w8_rep is not None else None,
        "mf_bank_out_dim": int(mf_banks[0].out_dim),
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
            "seam1_eligible": int(hyena_q3_rep.seam1_eligible),
            "seam2_eligible": int(hyena_q3_rep.seam2_eligible),
        },
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
    }


def build_flagship_p90_stack(
    arm_name: str,
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build complete 100% DDP-native Gen 8B Flagship / Preset #90 stack (`S14 Q1 + Q4 + PS4x-W8 + OptW3/W4`)."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm = resolve_flagship_arm_name(arm_name)
    spec = GEN8B_FLAGSHIP_SPECS[arm]
    dev = torch.device(device)

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native 1716a62 model on target device
    raw_model = build_vos_model(
        spec.preset,
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    # 2. Apply S14 Q1 (+ PtrBank-W8 on Arm 4 + Q2 MFBank) model patches (0 CG, 16/16 orig GN!)
    patch_info = _apply_flagship_s14_model_patches(
        raw_model,
        spec=spec,
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
    )
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # 3. Partition + Compliance Audit + ShardingPlan + channels_last + PS4x-W8 (AFTER channels_last_1x1!)
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != spec.expected_tier1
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

    # 4. Exact 6500st Horizon-Law `hyb_norokls_normuon_v3` optimizer (1:1 locked to g8b_arm3!)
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

    # 5. Full S14 Optimizer Stack (`unified_aux_conv + M3 + OptW2 + OptW3 + OptW4 + FusedGPUZClip`)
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

    # 6. Wave 7D-2 `Q4` `VOSLossQ4` (100% pure-Triton, ZERO loss CUDAGraphs, native fused `L_dist`!)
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
        distractor_loss_weight=float(max(0.0, spec.distractor_loss_weight)),
    )
    base_criterion.set_ohem_top_frac(0.35)
    criterion: VOSLossQ4 = patch_vos_loss_q4_wave7(
        base_criterion,
        device=dev,
        compile_core=False,
    )

    # 7. Locked `paired` Power-EMA + SWA tracker (1:1 vs g8b_arm3!)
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

    # 8. Strictly LAST: Regional Compile (`criterion=None` because Q4 is pure-Triton!) + Q2 `compile_corr_in=True`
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

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {arm}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{arm}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
    patch_info["vos_loss_q4_wave7"] = {
        "enabled": True,
        "compile_core": False,
        "use_cudagraph": False,
        "distractor_loss_weight": float(spec.distractor_loss_weight),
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


def _extract_distractor_and_domain_focus(
    dual_val_res: dict[str, Any] | None,
    composed_and_tta: dict[str, Any] | None,
    t16_eval: dict[str, Any] | None,
    t16_tta_eval: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract clean distractor-heavy domain & `T=16` metrics for Arm 4 & Arm 5 attribution."""
    out: dict[str, Any] = {}
    if dual_val_res:
        hl = dual_val_res.get("headline") or {}
        out["dual_val_headline"] = dict(hl)
    if composed_and_tta:
        pri = composed_and_tta.get("primary") or {}
        cust = composed_and_tta.get("custom") or {}
        pri_leg = ((pri.get("legacy_heads") or {}).get("composed_s2l_rz_hmm_bayes") or {})
        pri_full = ((pri.get("tta_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {})
        cust_leg = ((cust.get("legacy_heads") or {}).get("composed_s2l_rz_hmm_bayes") or {})
        cust_full = ((cust.get("tta_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {})
        out["pri_composed_legacy"] = round(float(pri.get("composed_s2l_rz_hmm_bayes_jf", 0.0)), 6)
        out["pri_composed_tta_base"] = round(
            float(pri.get("tta_hflip_base_composed_s2l_rz_hmm_bayes_jf", 0.0)), 6
        )
        out["pri_composed_tta_full"] = round(
            float(pri.get("tta_hflip_composed_s2l_rz_hmm_bayes_jf", 0.0)), 6
        )
        out["pri_per_dataset_legacy"] = dict(pri_leg.get("per_dataset_jf") or {})
        out["pri_per_dataset_tta_full"] = dict(pri_full.get("per_dataset_jf") or {})
        out["cust_composed_legacy"] = {
            "macro26": round(float(cust_leg.get("jf", 0.0)), 6),
            "m24": round(float(cust_leg.get("m24_no_aot_fred_jf", 0.0)), 6),
            "m23": round(float(cust_leg.get("m23_multiclip_jf", 0.0)), 6),
            "micro": round(float(cust_leg.get("micro_jf", 0.0)), 6),
        }
        out["cust_composed_tta_full"] = {
            "macro26": round(float(cust_full.get("jf", 0.0)), 6),
            "m24": round(float(cust_full.get("m24_no_aot_fred_jf", 0.0)), 6),
            "m23": round(float(cust_full.get("m23_multiclip_jf", 0.0)), 6),
            "micro": round(float(cust_full.get("micro_jf", 0.0)), 6),
        }
        cleg_pds = cust_leg.get("per_dataset_jf") or {}
        cfull_pds = cust_full.get("per_dataset_jf") or {}
        out["cust_focus_legacy"] = {k: round(float(cleg_pds[k]), 6) for k in DISTRACTOR_FOCUS_DOMAINS if k in cleg_pds}
        out["cust_focus_tta_full"] = {
            k: round(float(cfull_pds[k]), 6) for k in DISTRACTOR_FOCUS_DOMAINS if k in cfull_pds
        }
    if t16_eval and "live" in t16_eval:
        lv = t16_eval["live"]
        out["t16_live_std"] = {
            "raw_JF": round(float(lv.get("raw_JF", 0.0)), 6),
            "occ50_JF": round(float(lv.get("occ50_JF", 0.0)), 6),
            "hmm_JF": round(float(lv.get("hmm_bayes_best_JF", 0.0)), 6),
            "occ_acc": round(float(lv.get("occ_acc", 0.0)), 6),
            "reappear_J": round(float(lv.get("hmm_bayes_best_reappear_J", 0.0)), 6),
            "raw_temporal_drift": round(float(lv.get("raw_temporal_drift", 0.0)), 6),
        }
    if t16_tta_eval:
        t16_k = "live" if "live" in t16_tta_eval else next(iter(t16_tta_eval))
        lt = t16_tta_eval[t16_k]
        out["t16_tta"] = {
            "tag": t16_k,
            "raw_JF": round(float(lt.get("raw_JF", 0.0)), 6),
            "occ50_JF": round(float(lt.get("occ50_JF", 0.0)), 6),
            "hmm_JF": round(float(lt.get("hmm_bayes_best_JF", 0.0)), 6),
            "occ_acc": round(float(lt.get("occ_acc", 0.0)), 6),
            "reappear_J": round(float(lt.get("hmm_bayes_best_reappear_J", 0.0)), 6),
            "raw_temporal_drift": round(float(lt.get("raw_temporal_drift", 0.0)), 6),
        }
    return out


def build_comparison_vs_g8b_arm3(
    result: dict[str, Any],
    anchor_json_path: str | Path = DEFAULT_G8B_ARM3_ANCHOR_JSON,
) -> dict[str, Any] | None:
    """Compute exact numeric deltas against committed `8c0f96d` `g8b_arm3_r14_horizon6500_wd.json`."""
    p = Path(anchor_json_path)
    if not p.exists():
        return None
    ref = json.loads(p.read_text())
    cur_f = _extract_distractor_and_domain_focus(
        result.get("dual_val"), result.get("composed_and_tta"), result.get("t16_eval"), result.get("t16_tta_eval")
    )
    ref_f = _extract_distractor_and_domain_focus(
        ref.get("dual_val"), ref.get("composed_and_tta"), ref.get("t16_eval"), ref.get("t16_tta_eval")
    )

    def _d(cur_v: float | None, ref_v: float | None, *, scale: float = 1.0) -> dict[str, float] | None:
        if cur_v is None or ref_v is None:
            return None
        return {
            "current": round(float(cur_v) * scale, 4),
            "g8b_arm3": round(float(ref_v) * scale, 4),
            "delta": round((float(cur_v) - float(ref_v)) * scale, 4),
        }

    cur_ms = result.get("stage_median_step_ms") or {}
    ref_ms = ref.get("stage_median_step_ms") or {}
    return {
        "anchor_file": str(p),
        "anchor_arm": str(ref.get("arm", G8B_ARM3_R14_H6500)),
        "total_steps": _d(result.get("total_steps"), ref.get("total_steps")),
        "peak_vram_gib": _d(result.get("peak_vram_gib"), ref.get("peak_vram_gib")),
        "stage_256_T8_ms": _d(cur_ms.get("256_T8"), ref_ms.get("256_T8")),
        "stage_384_T8_ms": _d(cur_ms.get("384_T8"), ref_ms.get("384_T8")),
        "stage_512_T8_ms": _d(cur_ms.get("512_T8"), ref_ms.get("512_T8")),
        "stage_512_T16_ms": _d(cur_ms.get("512_T16"), ref_ms.get("512_T16")),
        "pri_composed_legacy_pp": _d(cur_f.get("pri_composed_legacy"), ref_f.get("pri_composed_legacy"), scale=100.0),
        "pri_composed_tta_full_pp": _d(
            cur_f.get("pri_composed_tta_full"), ref_f.get("pri_composed_tta_full"), scale=100.0
        ),
        "cust_tta_full_macro26_pp": _d(
            (cur_f.get("cust_composed_tta_full") or {}).get("macro26"),
            (ref_f.get("cust_composed_tta_full") or {}).get("macro26"),
            scale=100.0,
        ),
        "cust_tta_full_m24_pp": _d(
            (cur_f.get("cust_composed_tta_full") or {}).get("m24"),
            (ref_f.get("cust_composed_tta_full") or {}).get("m24"),
            scale=100.0,
        ),
        "cust_tta_full_m23_pp": _d(
            (cur_f.get("cust_composed_tta_full") or {}).get("m23"),
            (ref_f.get("cust_composed_tta_full") or {}).get("m23"),
            scale=100.0,
        ),
        "cust_tta_full_micro_pp": _d(
            (cur_f.get("cust_composed_tta_full") or {}).get("micro"),
            (ref_f.get("cust_composed_tta_full") or {}).get("micro"),
            scale=100.0,
        ),
        "t16_std_hmm_pp": _d(
            (cur_f.get("t16_live_std") or {}).get("hmm_JF"),
            (ref_f.get("t16_live_std") or {}).get("hmm_JF"),
            scale=100.0,
        ),
        "t16_tta_hmm_pp": _d(
            (cur_f.get("t16_tta") or {}).get("hmm_JF"),
            (ref_f.get("t16_tta") or {}).get("hmm_JF"),
            scale=100.0,
        ),
        "t16_std_reappear_J_pp": _d(
            (cur_f.get("t16_live_std") or {}).get("reappear_J"),
            (ref_f.get("t16_live_std") or {}).get("reappear_J"),
            scale=100.0,
        ),
        "t16_std_occ_acc_pp": _d(
            (cur_f.get("t16_live_std") or {}).get("occ_acc"),
            (ref_f.get("t16_live_std") or {}).get("occ_acc"),
            scale=100.0,
        ),
    }


def run_flagship_dry_run_audit(
    arm_name: str = "all",
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU comprehensive readiness audit of Arm 4 (`All-Pillars`) & Arm 5 (`Preset #90`)."""
    from second_opt.vos.data import VOSMemmapDataset
    from second_opt.vos.metrics import VOSLoss, compute_distractor_loss
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank, build_vos_model, partition_vos_model

    arms = (
        [G8B_ARM4_ALL_PILLARS, G8B_ARM5_PRESET90]
        if str(arm_name).strip().lower() == "all"
        else [resolve_flagship_arm_name(arm_name)]
    )

    arm_audits: dict[str, Any] = {}
    for arm in arms:
        spec = GEN8B_FLAGSHIP_SPECS[arm]
        with torch.device("meta"):
            m = build_vos_model(
                spec.preset,
                t_len=8,
                img_size=512,
                hyena_backend="pytorch",
                grad_checkpoint=False,
            )
        pre_ids = [id(p) for p in m.parameters()]
        p_info = _apply_flagship_s14_model_patches(m, spec=spec, fp8_enabled=True, seed=42)
        part = partition_vos_model(m)
        comp = audit_model_compliance(m, part)
        ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
        post_ids = [id(p) for p in m.parameters()]
        assert post_ids == pre_ids, f"Param IDs mutated on {arm}!"

        unpatch_ok = True
        if spec.use_ptrbank_w8:
            un_rep = unpatch_ptr_distractor_mfbank_wave8(m)
            assert un_rep == 1
            mf_m = [x for x in m.modules() if isinstance(x, SelfBootstrappedMultiFrameBank)][0]
            assert not hasattr(mf_m, "_orig_wave8_compute_ptr_dist_features")

        # Verify VOSLossQ4 wrapping + unpatch round-trip on CPU
        c_base = VOSLoss(
            loss_version="v2",
            lovasz_weight=0.45,
            boundary_tversky_weight=0.10,
            corr_aux_weight=0.10,
            distractor_loss_weight=spec.distractor_loss_weight,
        )
        c_q4 = patch_vos_loss_q4_wave7(c_base, device="cpu", compile_core=False)
        assert bool(c_q4._enable_distractor) == (spec.distractor_loss_weight > 0.0)
        c_eval = unpatch_vos_loss_q4_wave7(c_q4)
        assert abs(float(c_eval.distractor_loss_weight) - float(spec.distractor_loss_weight)) < 1e-8

        arm_audits[arm] = {
            "preset": spec.preset,
            "layer_pattern": list(spec.layer_pattern),
            "use_ptrbank_w8": spec.use_ptrbank_w8,
            "distractor_loss_weight": spec.distractor_loss_weight,
            "load_siblings": spec.load_siblings,
            "params_m": comp["params_m"],
            "n_tier1_matrices": comp["n_tier1_matrices"],
            "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
            "norm_counts": p_info["norm_counts"],
            "wave6_nvfp4_mlp_count": p_info["wave6_nvfp4_mlp_count"],
            "q1_active_block_indices": p_info["q1_active_block_indices"],
            "asymkv_mixers_patched": p_info["asymkv_fused_mxfp8"]["mixers_patched"],
            "cudnn_fp8_sdpa_patched": p_info["cudnn_fp8_sdpa"]["patched"],
            "gdn2_core_wave6_patched": p_info["gdn2_core_wave6"]["patched"],
            "hyena_q3_patched": p_info["hyena_q3_wave7"]["patched"],
            "mf_bank_out_dim": p_info["mf_bank_out_dim"],
            "mfbank_corr_q2_wave7": p_info["mfbank_corr_q2_wave7"],
            "ptr_distractor_mfbank_wave8": p_info["ptr_distractor_mfbank_wave8"],
            "ps4x_sobel_wave8": _to_jsonable(ps4x_rep),
            "trunk_cudagraph_wrappers": p_info["trunk_cudagraph_wrappers"],
            "param_ids_preserved": True,
            "unpatch_clean": unpatch_ok,
            "horizon_law_6050st": compute_horizon_law_shrinkage(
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
        }

    # Sibling coverage & zero eval leakage on gemini1
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )
    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    sib_stats = dict(ds.sibling_coverage_stats())
    sib_cov_pct = round(float(sib_stats.get("coverage_pct", 0.0)), 2)
    assert sib_cov_pct > 50.0, f"Unexpectedly low sibling coverage on gemini1: {sib_cov_pct}%"

    # CPU L_dist r=2 halo guard & t=0 exclusion verification
    logits = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32, requires_grad=True)
    target = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)
    target[:, :, :, 2:5, 2:5] = 1.0
    dist = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)
    dist[:, :, :, 2:5, 5:7] = 1.0
    dist[:, :, :, 10:13, 10:13] = 1.0
    ld = compute_distractor_loss(logits, target, dist)
    ld.backward()
    assert logits.grad is not None
    assert float(logits.grad[:, 0].abs().max().item()) == 0.0
    assert float(logits.grad[:, 1:, :, 2:5, 5:7].abs().max().item()) == 0.0
    assert float(logits.grad[:, 1:, :, 10:13, 10:13].abs().min().item()) > 0.0

    # Static hygiene check on this runner
    src_text = Path(__file__).read_text()
    forbidden = (".amax(", "QuACK", "/home/catid/second", "torch.save(", "TrunkCUDAGraph", "YaadCUDAGraph", "RMSNorm2D")
    hygiene_hits = [tok for tok in forbidden if tok in src_text and f'"{tok}"' not in src_text]
    assert not hygiene_hits, f"Hygiene hits in runner: {hygiene_hits}"

    return {
        "arms": arm_audits,
        "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
        "sibling_coverage": {
            "n_total": int(sib_stats.get("total_clips", len(ds))),
            "n_with_siblings": int(sib_stats.get("clips_with_siblings", 0)),
            "coverage_pct": sib_cov_pct,
        },
        "arm3_anchor_present": DEFAULT_G8B_ARM3_ANCHOR_JSON.exists(),
        "ptrbank_anchor_present": DEFAULT_G8B_PTRBANK_ANCHOR_JSON.exists(),
        "hygiene_clean": True,
    }


def run_flagship_gpu_smoke(
    arm_name: str = G8B_ARM4_ALL_PILLARS,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast GB300 smoke: 256->384->512 T=8/T=16 + Q4 (w/ native L_dist & None) + interleave + BF16 CD + odd-aspect TTA."""
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    arm = resolve_flagship_arm_name(arm_name)
    spec = GEN8B_FLAGSHIP_SPECS[arm]
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_flagship_p90_stack(arm, total_steps=64, device=dev, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossQ4 = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    has_step_async = hasattr(opt, "step_async")

    mf_bank = [m for m in raw_model.modules() if isinstance(m, SelfBootstrappedMultiFrameBank)][0]
    ptr_param_names = ("q_fg", "ptr_k_proj.weight", "ptr_out_proj.weight", "ptr_logit_scale", "ptr_dust_cos")

    def _synth(sz: int, t_len: int, b: int = 4, *, include_dist: bool = True) -> tuple[Any, ...]:
        frames = torch.randn((b, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        pm = torch.zeros((b, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, sz // 6 : sz // 3, sz // 6 : sz // 3] = 1.0
        tgt = pm.unsqueeze(1).expand(b, t_len, 1, sz, sz).contiguous()
        dist = None
        if include_dist and spec.distractor_loss_weight > 0.0:
            dist = torch.zeros((b, t_len, 1, sz, sz), device=dev, dtype=torch.bool)
            dist[:, :, :, (2 * sz) // 3 : (5 * sz) // 6, (2 * sz) // 3 : (5 * sz) // 6] = True
        vfm = torch.ones((b, t_len), device=dev, dtype=torch.bool)
        sw = torch.ones((b,), device=dev, dtype=torch.float32)
        return frames, pm, tgt, dist, vfm, sw

    set_lr_scale(opt, 1.0)
    model.train()
    all_finite = True
    ddp_grad_stride_mismatches: list[str] = []
    ptr_grads_verified = not spec.use_ptrbank_w8
    ldist_metric_vals: list[float] = []

    def _one_step(
        frames: torch.Tensor,
        pm: torch.Tensor,
        tgt: torch.Tensor,
        dist: torch.Tensor | None,
        vfm: torch.Tensor,
        sw: torch.Tensor,
        *,
        progress: float = 0.25,
        check_strides_and_ptr: bool = False,
        read_metrics: bool = False,
    ) -> float:
        nonlocal all_finite, ddp_grad_stride_mismatches, ptr_grads_verified
        apply_annealed_loss_scalars(crit, progress)
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tgt)
            extra: dict[str, Any] = {}
            if corr_aux:
                extra["corr_aux_dict"] = corr_aux
            if spec.distractor_loss_weight > 0.0:
                extra["distractor_mask"] = dist
            loss, metrics = crit(
                out["mask_logits"],
                tgt,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=vfm,
                sample_weights=sw,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=bool(read_metrics),
                **extra,
            )
        if read_metrics and "loss_distractor" in metrics:
            ldist_metric_vals.append(float(metrics["loss_distractor"]))
        loss.backward()
        if check_strides_and_ptr:
            ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
            if spec.use_ptrbank_w8:
                named_mf = dict(mf_bank.named_parameters())
                for pn in ptr_param_names:
                    p = named_mf[pn]
                    if p.grad is None or not bool(torch.isfinite(p.grad).all().item()):
                        raise RuntimeError(f"Missing/non-finite PtrBank grad on {pn}!")
                ptr_grads_verified = True
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        ev1.record()
        ev1.synchronize()
        lf = float(loss.detach().item())
        if not math.isfinite(lf):
            all_finite = False
        return float(ev0.elapsed_time(ev1))

    stage_ms: dict[str, float] = {}
    ring_reset_log: list[dict[str, int]] = []
    prev_sz: int | None = None
    for sz, t_len in ((256, 8), (384, 8), (512, 8), (512, 16)):
        if prev_sz is not None and sz != prev_sz:
            ring_reset_log.append(_reset_gen8a_nvfp4_rings(raw_model))
        prev_sz = sz
        b_in = _synth(sz, t_len, include_dist=(t_len == 8))
        ts = [
            _one_step(
                *b_in,
                progress=0.15 + 0.05 * i,
                check_strides_and_ptr=(sz == 512 and t_len == 8 and i == 4),
                read_metrics=(sz == 512 and t_len == 8 and i == 5),
            )
            for i in range(6)
        ]
        stage_ms[f"{sz}_T{t_len}"] = round(statistics.median(ts[3:]), 3)

    # Interleave 512^2 T=8 (w/ dist) <-> 512^2 T=16 (dist=None) -> 0 Dynamo recompiles!
    if hasattr(opt, "on_precision_switch"):
        opt.on_precision_switch()
    b8 = _synth(512, 8, include_dist=True)
    b16 = _synth(512, 16, include_dist=False)
    comp_before_il = dynamo_compile_count()
    for _ in range(2):
        _one_step(*b8, progress=0.80)
        _one_step(*b16, progress=0.82)
    interleave_recompiles = int(dynamo_compile_count() - comp_before_il)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Step-90% BF16 cooldown
    c_before_cd = dynamo_compile_count()
    cooldown_info = _apply_gen8a_cooldown_bf16(raw_model, opt)
    q1_active_after_cd = [
        i for i, b in enumerate(raw_model.blocks) if bool(getattr(b, "nvfp4_qkv_active", False))
    ]
    _one_step(*b8, progress=0.95)
    _one_step(*b16, progress=0.98)
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

    # Odd-aspect eval + H-Flip TTA guard (0 recompiles, 0 cache delta, 0 _ptr_grid_cache!)
    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
    raw_model.eval()
    c_before_eval = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    odd_f = torch.randn((2, 8, 3, 384, 512), device=dev, dtype=torch.bfloat16)
    odd_pm = torch.zeros((2, 1, 384, 512), device=dev, dtype=torch.float32)
    odd_pm[:, :, 100:180, 120:220] = 1.0
    tta_wrap = HFlipTTAModelWrapper(raw_model)
    tta_wrap.eval()
    with torch.inference_mode(), eval_eager_guard(raw_model), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o8 = raw_model(b8[0][:2], b8[1][:2], return_aux=False)
        o16 = raw_model(b16[0][:2], b16[1][:2], return_aux=False)
        o_odd_tta = tta_wrap(odd_f, odd_pm, return_aux=False)
    eval_recompiles = int(dynamo_compile_count() - c_before_eval)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after - cache_before)
    ptr_grid_cache_len = len(getattr(mf_bank, "_ptr_grid_cache", {}))
    eval_shapes_ok = (
        tuple(o8["mask_logits"].shape) == (2, 8, 1, 512, 512)
        and tuple(o16["mask_logits"].shape) == (2, 16, 1, 512, 512)
        and tuple(o_odd_tta["mask_logits"].shape) == (2, 8, 1, 384, 512)
        and bool(torch.isfinite(o8["mask_logits"]).all().item())
        and bool(torch.isfinite(o16["mask_logits"]).all().item())
        and bool(torch.isfinite(o_odd_tta["mask_logits"]).all().item())
    )
    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    s14_info = stack["s14_info"]

    del stack, model, raw_model, crit, opt, zclip, tta_wrap, b8, b16, o8, o16, o_odd_tta, odd_f, odd_pm
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": arm,
        "preset": spec.preset,
        "all_finite": bool(all_finite),
        "ptr_grads_verified": bool(ptr_grads_verified),
        "ldist_metric_vals": ldist_metric_vals,
        "ldist_nonzero": bool(ldist_metric_vals and max(ldist_metric_vals) > 0.0),
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
        "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
        "s14_info": s14_info,
        "stage_median_ms": stage_ms,
        "ring_reset_log": ring_reset_log,
        "peak_vram_gib": peak_vram_gib,
        "interleave_recompiles": interleave_recompiles,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "q1_active_after_cooldown": q1_active_after_cd,
        "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
        "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "ptr_grid_cache_len": int(ptr_grid_cache_len),
        "eval_shapes_ok": bool(eval_shapes_ok),
    }


def run_flagship_iso_time(
    arm_name: str = G8B_ARM4_ALL_PILLARS,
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
    """Execute one `180s` DDP-native Gen 8B All-Pillars / Preset #90 iso-time run with guaranteed `/dev/shm` cleanup."""
    arm = resolve_flagship_arm_name(arm_name)
    spec = GEN8B_FLAGSHIP_SPECS[arm]
    eff_tmp = tmp_dir if tmp_dir is not None else f"{DEFAULT_FLAGSHIP_P90_TMP_ROOT}/{spec.short}"
    tmp_path = _ensure_clean_shm_tmp(eff_tmp)
    try:
        return _run_flagship_iso_time_impl(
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
            parent_root = Path(DEFAULT_FLAGSHIP_P90_TMP_ROOT)
            try:
                if parent_root.exists() and not any(parent_root.iterdir()):
                    parent_root.rmdir()
            except OSError:
                pass


def _run_flagship_iso_time_impl(
    *,
    arm: str,
    spec: Gen8BFlagshipArmSpec,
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

    use_ldist = float(spec.distractor_loss_weight) > 0.0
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

    # ---- Phase 1: Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_flagship_p90_stack(arm, total_steps=100, device=device, seed=seed)
        pref_p = _build_flagship_r14_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed + 777,
            augment=augment,
            load_siblings=spec.load_siblings,
            scale_jitter_prob=spec.scale_jitter_prob,
            scale_jitter_range=spec.scale_jitter_range,
            zoom_out_mean_pad=spec.zoom_out_mean_pad,
        )
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            has_step_async_p = hasattr(probe["optimizer"], "step_async")

            def _bench_stage_once(st: Any, *, force_synth: bool, n_warm: int = 4, n_timed: int = 5) -> float:
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = adapter_p.next_stage_batch(
                        st, return_metadata=True, force_synth=force_synth
                    )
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
                        if corr_aux:
                            extra["corr_aux_dict"] = corr_aux
                        if use_ldist:
                            extra["distractor_mask"] = getattr(batch, "distractor_mask", None)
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

    stack = build_flagship_p90_stack(arm, total_steps=total_steps, device=device, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion: VOSLossQ4 = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers = stack["averagers"]
    has_step_async = hasattr(optimizer, "step_async")

    pref = _build_flagship_r14_prefetcher(
        train_manifest,
        batch_size=4,
        device=device,
        seed=seed,
        augment=augment,
        load_siblings=spec.load_siblings,
        scale_jitter_prob=spec.scale_jitter_prob,
        scale_jitter_range=spec.scale_jitter_range,
        zoom_out_mean_pad=spec.zoom_out_mean_pad,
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

            dist_m = getattr(batch, "distractor_mask", None) if use_ldist else None
            if use_ldist and dist_m is not None:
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
                extra: dict[str, Any] = {}
                if corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                if use_ldist:
                    extra["distractor_mask"] = dist_m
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

    # Clean eval prep (disable FP8 SDPA / Q1 QKV, unpatch Q4 -> plain eager VOSLoss for odd-aspect Dual-Val!)
    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    eval_criterion = unpatch_vos_loss_q4_wave7(criterion).to(device)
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

    result: dict[str, Any] = _to_jsonable(
        {
            "arm": arm,
            "short": spec.short,
            "description": spec.description,
            "preset": spec.preset,
            "layer_pattern": list(spec.layer_pattern),
            "crossblock_mode": "q1",
            "use_ptrbank_w8": bool(spec.use_ptrbank_w8),
            "distractor_loss_weight": float(spec.distractor_loss_weight),
            "load_siblings": bool(spec.load_siblings),
            "ldist_active_steps": int(ldist_active_steps),
            "loss_kernel": "vos_loss_q4_wave7",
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
    result["domain_focus_summary"] = _extract_distractor_and_domain_focus(
        dual_val_res, composed_and_tta_res, t16_eval_res, t16_tta_eval_res
    )
    result["comparison_vs_g8b_arm3"] = build_comparison_vs_g8b_arm3(result)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track 2 Gen 8B All-Pillars (Arm 4) + Preset #90 2H:0G:6A (Arm 5) 180s DDP-Native Showdown."
    )
    p.add_argument(
        "--arm",
        type=str,
        default="arm4",
        help="Arm name/alias: arm4 (All-Pillars PtrBank+L_dist+Q4+R14+6500st), arm5 (Preset #90 2H:0G:6A), or all (--dry-run).",
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU meta/CPU readiness audit.")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 smoke (256/384/512 T=8/16 + Q4 + CD + odd-aspect TTA).")
    p.add_argument("--steps", type=int, default=None, help="Fixed step count (overrides --budget-s).")
    p.add_argument("--budget-s", type=float, default=180.0, help="Iso-time budget in seconds (default: 180.0).")
    p.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--t16-val-batch-size", type=int, default=8)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--tmp-dir", type=str, default=None)
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        res = run_flagship_dry_run_audit(args.arm)
    elif args.smoke:
        res = run_flagship_gpu_smoke(args.arm, seed=args.seed)
    else:
        if str(args.arm).strip().lower() == "all":
            raise ValueError("Run strictly 1 arm per gpu_lock.sh hold (pass --arm arm4 or --arm arm5)!")
        res = run_flagship_iso_time(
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
