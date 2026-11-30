#!/usr/bin/env python3
"""Track 2 Gen 9A Loss v2 + `HexaPowerEMASWA` + `Q1-v2 Hybrid` Controlled `180s` A/B (`#512`).

Controlled 1-arm `180s` DDP-native (`0` CUDAGraphs, `16/16` original `nn.GroupNorm`, `48/48` Tier-1 MXFP8,
`1.0000x` 8-GPU ZeRO-1, `tsp=0.0`, `6500st` Horizon-Law WD, `seed=42`) empirical A/B built directly on top
of committed `1852dd3` `g8b_arm4_all_pillars_ptrbank_ldist_r14_h6500` (`40.29%` Base / `40.95%` Full-TTA /
`67.47%` M26 / `67.12%` M24 / `43.38%` `T=16` TTA):

  - **`g9_lossv2_arm1_ldistv2_proto_flicker_hexa`**:
    Replaces `g8b_arm4`'s flat `L_dist=0.20` + 3-EMA + Wave-6/7A trunk with our pushed Track 1 Gen 9A stack:
      1. **`VOSLossGen9V2` (`87f1578`/`5e32f47`)**: Pure-Triton `L_dist` v2 (`0.5 Mean + 0.5 Top-512`
         hard-sibling mining, `guard_radius=2`) annealed `0.0` (Stage 1 `256^2` `[0, 0.15)`) -> `0.15`
         (Stages 2-3 `[0.15, 0.65)`) -> cosine `0.15 -> 0.06` (`[0.65, 0.90]`) -> stationary `0.06`
         (`[0.90, 1.00]`) + free `s=16` `L_proto` (`lambda=0.05`, `tau_same=0.25`, `tau_anc=0.35`)
         + GT-gated `7x7` `L_flicker` (`mask=0.10`, `occ=0.05`), wrapping `VOSLossQ4` (`0` loss CUDAGraphs!).
      2. **`HexaPowerEMASWA` (`87f1578`, `preset="gen9_cd10"`) + `--aug-cooldown-end-frac 0.90`**:
         1-launch zero-spill Triton tracking `ema_0.015/0.030/0.060` (`k=2`) + lazy `swa_85/90/95` (`k=1`)
         + zero-VRAM 1-launch Triton `blend_ema0.030_swa95` (`0.5 * ema_0.030 + 0.5 * swa_95`), paired with
         stationary `[0.90, 1.00]` BF16 cooldown (`aug_cooldown_frac=0.25, aug_cooldown_end_frac=0.90`, `tsp=0.0`!).
      3. **`gen9_q1_v2_mxfp8_fast` (`5a85930` `Q1-v2 Hybrid skipA`) + `S15b` (`fa3d_fused_fp8_sdpa`)**:
         Native `1716a62` `second_opt` MXFP8 + `7/8` NVFP4 MLPs (`[0..6]`) + `Q1-v2 Hybrid` (`H/G` interior
         NVFP4 QKV+O while keeping `A` Attention `Q/K/V` in MXFP8) + `4x` `S15b` cuDNN 9.26 FP8 SDPA!

Evaluates BOTH `Eval-v2` (1:1 apples-to-apples vs `1852dd3` `g8b_arm4`) AND `Eval-v3` (`Conf + ROI-Guard 4`,
`B4.2 HMM-v2`, `512^2 + 640^2 MS-TTA`, apples-to-apples vs `#511` `g9_arm1`), plus `598`-clip `T=16` `std` & `TTA`!

Strict Policy Compliance:
  - 100% from-scratch, zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, or any committed file/JSON.
  - `16/16` original `nn.GroupNorm`, `0` `RMSNorm2D`, `0` trunk/loss CUDAGraphs, `0` `/home` checkpoints.
  - Strictly 1 arm per `gpu_lock.sh` hold; `/dev/shm` scratch cleaned in `try/finally`.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import shutil
import statistics
import tempfile
import time
from dataclasses import dataclass, replace as dataclass_replace
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    clear_cudnn_fp8_sdpa_cache,
    is_cudnn_fp8_sdpa_available,
)
from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
    S15_STATIC_KV_LS,
    S15_STATIC_TRAIN_LS,
    patch_fa3d_fused_fp8_sdpa,
    reset_s15_amax_rings,
    set_s15_fp8_sdpa_enabled,
)
from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import (
    _gen9_block_can_use_nvfp4_qkv,
    patch_trunk_gen9_q1_v2,
    unpatch_trunk_gen9_q1_v2,
)
from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import (
    clear_gluon_caches as clear_gluon_sm103_caches,
    get_gluon_compiled_kernels as get_gluon_sm103_compiled_kernels,
    is_gluon_sm103_available,
    patch_trunk_gluon_sm103,
    unpatch_trunk_gluon_sm103,
)
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import (
    VOSLossGen9V2,
    compute_ldist_v2_weight,
    patch_vos_loss_gen9_v2,
    unpatch_vos_loss_gen9_v2,
)
from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import unpatch_vos_loss_q4_wave7
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
    patch_gen9_decoder_2tap_ic2_fast,
    unpatch_gen9_decoder_2tap_ic2_fast,
)
from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import (
    patch_hyena_640_wave10,
    unpatch_hyena_640_wave10,
)
from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8
from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import (
    patch_ptr_distractor_mfbank_wave8,
    unpatch_ptr_distractor_mfbank_wave8,
)
from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import (
    get_s17_compiled_kernels,
    patch_s17_stem_gdn2_640_fast,
    unpatch_s17_stem_gdn2_640_fast,
)
from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import (
    get_s18_compiled_kernels,
    patch_s18_corr_loss_640_fast,
    unpatch_s18_corr_loss_640_fast,
)
from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import patch_stem_decoder_lossless_wave5
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import optimize_hybrid_optimizer_m3
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2
from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3
from gb300_speedup_lab.opt_ema.opt_wave4_okls_tma_syrk import enable_okls_tma_syrk_wave4
from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import (
    GEN9_EMA_PRESETS,
    HexaPowerEMASWA,
    build_gen9_hexa_ema_swa,
    compute_gen9_horizon_law_hparams,
    patch_okls_g9_s3_staggered_refresh,
)
from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
    get_opt_wave6_compiled_kernels,
    patch_opt_wave6_fused_step,
    unpatch_opt_wave6_fused_step,
)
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
    GEN8A_CURRICULUM_NAME,
    GEN8A_NVFP4_MIN_M,
    GEN8A_SCHEDULE_NAME,
    _check_ddp_grad_stride_parity,
    _cleanup_gen8a_runtime,
    _count_trunk_cudagraph_wrappers,
    _to_jsonable,
)
from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    HFlipTTAModelWrapper,
    R14VOSBatchPrefetcher,
    compute_horizon_law_shrinkage,
    evaluate_composed_and_tta_manifest,
    measure_optimizer_group_weight_rms,
)
from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import (
    B1LongStrideConfig,
    compute_b1_cooldown_probs,
    gpu_vos_augment_b1,
    patch_prefetcher_b1_aug,
    unpatch_prefetcher_b1_aug,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
    HORIZON_PRESETS,
    HorizonCurriculum,
    HorizonStage,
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
    ScheduleConfig,
    analyze_schedule_integrals,
    compute_lr_scale,
)

# Optional Gen 9 Eval-v3 + 640^2 SIREN patch + g9a_6/Q8 Triton pillar (active when gen9_frontier is present!)
try:
    from gb300_frontier_archs.gen9_frontier.arch_pillars import (
        compute_causal_obj_dist_q8_loss as _compute_causal_obj_dist_q8_loss,
        patch_siren_640_coord_step as _patch_siren_640_coord_step,
        unpatch_siren_640_coord_step as _unpatch_siren_640_coord_step,
    )
    from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import (
        CausalObjDistQ8Triton as _CausalObjDistQ8Triton,
    )
    from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
        evaluate_gen9_eval_v3_manifest as _evaluate_gen9_eval_v3_manifest,
    )
    from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
        OcclusionGDN2FreezeGate as _OcclusionGDN2FreezeGate,
        StrideAdaptiveSAMURAIMotionGate as _StrideAdaptiveSAMURAIMotionGate,
        attach_g9a6_runtime_hooks as _attach_g9a6_runtime_hooks,
        patch_g9a6_complete_pillar as _patch_g9a6_complete_pillar,
        reinstall_g9a6_mid_corr_forward as _reinstall_g9a6_mid_corr_forward,
        reinstall_g9a6_s16_q8_decoder_forward as _reinstall_g9a6_s16_q8_decoder_forward,
        unpatch_g9a6_runtime_hooks as _unpatch_g9a6_runtime_hooks,
    )

    _HAS_GEN9_EVAL_V3 = True
except Exception:  # pragma: no cover
    _compute_causal_obj_dist_q8_loss = None  # type: ignore[assignment]
    _CausalObjDistQ8Triton = None  # type: ignore[assignment]
    _patch_siren_640_coord_step = None  # type: ignore[assignment]
    _unpatch_siren_640_coord_step = None  # type: ignore[assignment]
    _evaluate_gen9_eval_v3_manifest = None  # type: ignore[assignment]
    _OcclusionGDN2FreezeGate = None  # type: ignore[assignment]
    _StrideAdaptiveSAMURAIMotionGate = None  # type: ignore[assignment]
    _attach_g9a6_runtime_hooks = None  # type: ignore[assignment]
    _patch_g9a6_complete_pillar = None  # type: ignore[assignment]
    _reinstall_g9a6_mid_corr_forward = None  # type: ignore[assignment]
    _reinstall_g9a6_s16_q8_decoder_forward = None  # type: ignore[assignment]
    _unpatch_g9a6_runtime_hooks = None  # type: ignore[assignment]
    _HAS_GEN9_EVAL_V3 = False

# Optional Phase-3 `aa34197` Eval-v3 B4.3 & `fe9cae3` Eval-v3.5 T=16 Causal Memory evaluators
try:
    from gb300_frontier_archs.gen9_frontier.eval_v3_b43_roizoom import (
        EvalV3B43Config as _EvalV3B43Config,
        evaluate_eval_v3_b43_manifest as _evaluate_eval_v3_b43_manifest,
    )
    from gb300_frontier_archs.gen9_frontier.eval_v35_t16_causal_memory import (
        EvalV35T16Config as _EvalV35T16Config,
        evaluate_eval_v35_t16_comparator as _evaluate_eval_v35_t16_comparator,
    )

    _HAS_GEN9_EVAL_V3_B43_AND_V35 = True
except Exception:  # pragma: no cover
    _EvalV3B43Config = None  # type: ignore[assignment]
    _evaluate_eval_v3_b43_manifest = None  # type: ignore[assignment]
    _EvalV35T16Config = None  # type: ignore[assignment]
    _evaluate_eval_v35_t16_comparator = None  # type: ignore[assignment]
    _HAS_GEN9_EVAL_V3_B43_AND_V35 = False


G9_LOSSV2_ARM1 = "g9_lossv2_arm1_ldistv2_proto_flicker_hexa"
G9_LOSSV2_ARM2 = "g9_lossv2_arm2_ldistv2_only_hexa_q1v2"
G9_LOSSV2_ARM3 = "g9_lossv2_arm3_staged_proto_flicker_hexa_q1v2"
G9_LOSSV2_ARM4 = "g9_lossv2_arm4_s16_g9s3_ldistv2"
G9_LOSSV2_ARM5 = "g9_lossv2_arm5_640_stage4_s16_hyena640"
G9_LOSSV2_ARM6 = "g9_lossv2_arm6_brier_coswsd35_s16"
G9_LOSSV2_ARM7 = "g9_lossv2_arm7_b1_longstride_s16"
G9_LOSSV2_ARM8 = "g9_lossv2_arm8_chimera_b1_g9a6_q8"
G9_LOSSV2_ARM8_600S = "g9_lossv2_arm8_chimera_600s"
G9_LOSSV2_ARM9 = "g9_lossv2_arm9_chimera_640_emptyfloor"
G9_LOSSV2_ARM10 = "g9_lossv2_arm10_chimera_5stage_t16_640"
G9_LOSSV2_ARM11A = "g9_lossv2_arm11_chimera_gluon_empty25"
G9_LOSSV2_ARM11B = "g9_lossv2_arm11b_chimera_2tap_clean"
G9_LOSSV2_ARM11C = "g9_lossv2_arm11c_chimera_empty25_clean"
G9_LOSSV2_ARM11D = "g9_lossv2_arm11d_chimera_2tap_600s"
G9_LOSSV2_ARM12A = "g9_lossv2_arm12a_chimera_2tap_s18_optw6_cos35"
G9_LOSSV2_ARM13 = "g9_lossv2_arm13_chimera_s18_gluon_v2_optw6_fp8sdpa_fix"

GEN9_STAGE4_640_CURRICULUM_NAME = "g9a8_4stage_10_25_50_15_640"
GEN9_STAGE4_640_CURRICULUM = HorizonCurriculum(
    name=GEN9_STAGE4_640_CURRICULUM_NAME,
    stages=(
        HorizonStage(img_size=256, t_len=8, frac=0.10, mbs=4, use_synth_t16=False),
        HorizonStage(img_size=384, t_len=8, frac=0.25, mbs=4, use_synth_t16=False),
        HorizonStage(img_size=512, t_len=8, frac=0.50, mbs=4, use_synth_t16=False),
        HorizonStage(img_size=640, t_len=8, frac=0.15, mbs=4, use_synth_t16=False),
    ),
)
GEN9_STAGE5_T16_640_CURRICULUM_NAME = "g9a10_5stage_10_20_35_20_15_t16_640"
GEN9_STAGE5_T16_640_CURRICULUM = HorizonCurriculum(
    name=GEN9_STAGE5_T16_640_CURRICULUM_NAME,
    stages=(
        HorizonStage(img_size=256, t_len=8, frac=0.10, mbs=4, use_synth_t16=False),
        HorizonStage(img_size=384, t_len=8, frac=0.20, mbs=4, use_synth_t16=False),
        HorizonStage(img_size=512, t_len=8, frac=0.35, mbs=4, use_synth_t16=False),
        HorizonStage(
            img_size=512,
            t_len=16,
            frac=0.20,
            mbs=4,
            use_synth_t16=True,
            synth_preset="fwd_interleave_r7",
            synth_interleave_prob=0.50,
        ),
        HorizonStage(
            img_size=640,
            t_len=8,
            frac=0.15,
            mbs=4,
            use_synth_t16=False,
            is_polish=True,
        ),
    ),
)
GEN9_LOCAL_CURRICULA: dict[str, HorizonCurriculum] = {
    GEN9_STAGE4_640_CURRICULUM_NAME: GEN9_STAGE4_640_CURRICULUM,
    GEN9_STAGE5_T16_640_CURRICULUM_NAME: GEN9_STAGE5_T16_640_CURRICULUM,
}
GEN9_COSWSD35_SCHEDULE_NAME = "cos_wsd_35_d2z"

DEFAULT_GEN9_LOSSV2_TMP_ROOT = "/dev/shm/gb300_tmp/gen9_lossv2_hexa_ab"
DEFAULT_G8B_ARM4_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen8a_frontier"
    / "results"
    / "g8b_arm4_all_pillars_ptrbank_ldist_r14_h6500.json"
)
DEFAULT_G9_ARM1_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen9_frontier"
    / "results"
    / "g9_arm1_recipe_cure_evalv3.json"
)
DEFAULT_G9_LOSSV2_ARM1_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM1}.json"
)
DEFAULT_G9_LOSSV2_ARM2_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM2}.json"
)
DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM4}.json"
)
DEFAULT_G9_LOSSV2_ARM5_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM5}.json"
)
DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM7}.json"
)
DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM8}.json"
)
DEFAULT_G9_LOSSV2_ARM8_600S_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM8_600S}.json"
)
DEFAULT_G9_LOSSV2_ARM9_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM9}.json"
)
DEFAULT_G9_LOSSV2_ARM10_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM10}.json"
)
DEFAULT_G9_LOSSV2_ARM11A_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM11A}.json"
)
DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM11B}.json"
)
DEFAULT_G9_LOSSV2_ARM11C_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM11C}.json"
)
DEFAULT_G9_LOSSV2_ARM11D_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM11D}.json"
)
DEFAULT_G9_LOSSV2_ARM12A_ANCHOR_JSON = (
    Path(__file__).resolve().parent
    / "results"
    / f"{G9_LOSSV2_ARM12A}.json"
)
DEFAULT_G9_ARM9_UNHOLD_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen9_frontier"
    / "results"
    / "g9_arm9_chimera_s18_gluon_v2_unhold.json"
)
DEFAULT_G9_ARM9B_ISO1390_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen9_frontier"
    / "results"
    / "g9_arm9b_chimera_s18_gluon_v2_iso1390.json"
)
DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen9_frontier"
    / "results"
    / "g9_arm4_triton_q8_gdnfreeze_nobrier.json"
)
DEFAULT_Q1_ARM4_600S_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "deltatok_v5_active"
    / "results"
    / "q1_arm4_600s_s14_ult5_q1_t16.json"
)
DISTRACTOR_FOCUS_DOMAINS: tuple[str, ...] = ("dancetrack", "mosev2", "personpath22", "lvos_v2", "fred")


# =============================================================================
# 1. Arm Specification & Stationary Cooldown Schedules (`end_frac=0.90`, `tsp=0.0`)
# =============================================================================


@dataclass(frozen=True)
class Gen9LossV2ArmSpec:
    name: str
    short: str
    preset: str
    description: str
    # Trunk geometry invariants (1:1 locked to g8b_arm4)
    n_layers: int = 8
    expected_tier1: int = 48
    expected_gn: int = 16
    expected_nvfp4_mlps: int = 7
    expected_h: int = 2
    expected_g: int = 2
    expected_a: int = 4
    layer_pattern: tuple[str, ...] = ("H", "G", "A", "A", "H", "G", "A", "A")
    expected_mf_out_dim: int = 160
    # Gen 9A Trunk (`Q1-v2 Hybrid skipA` + `S15b`) + optional `S16` decoder + `G9-S3` OKLS (`rf=32, c=8`)
    nvfp4_qkv_skip_kinds: tuple[str, ...] = ("A",)
    nvfp4_min_m: int = GEN8A_NVFP4_MIN_M
    use_s16_decoder: bool = False
    use_g9_s3_okls: bool = False
    # Gen 9A Loss v2 (`L_dist` v2 + optional ProgRes-staged `L_proto` + `L_flicker`)
    ldist_stage1_end: float = 0.15
    ldist_peak_weight: float = 0.15
    ldist_cooldown_floor: float = 0.06
    ldist_topk: int = 512
    ldist_topk_frac: float = 0.5
    ldist_guard_radius: int = 2
    proto_loss_weight: float = 0.05
    proto_min_img_size: int = 0
    flicker_mask_weight: float = 0.10
    flicker_occ_weight: float = 0.05
    flicker_min_img_size: int = 0
    load_siblings: bool = True
    # Gen 9A HexaPowerEMASWA + Stationary `[0.90, 1.00]` Cooldown (`tsp=0.0`)
    hexa_preset: str = "gen9_cd10"
    aug_cooldown_frac: float = 0.25
    aug_cooldown_end_frac: float = 0.90
    scale_jitter_prob: float = 0.25
    scale_jitter_range: tuple[float, float] = (0.70, 1.65)
    zoom_out_mean_pad: bool = True
    # 6500st Horizon-Law optimizer hyperparams (1:1 locked to g8b_arm4!)
    lr: float = 0.030
    attn_wd: float = 0.0052
    mlp_lr: float = 1.05e-3
    mlp_wd: float = 0.019
    aux_conv_lr: float = 1.0e-3
    aux_conv_wd: float = 0.0130
    aux_lr: float = 1.10e-3
    embed_wd: float = 0.026
    wd_regime_tag: str = "gen8b_6050_6500st_horizon_law"
    # Gen 9A Follow-Up Arms 5-6 (`g9a_8` 640^2 Stage-4 Polish & clean `g9a_3` Brier + cosWSD 0.35)
    init_img_size: int = 512
    use_hyena_640_wave10: bool = False
    curriculum_name: str = GEN8A_CURRICULUM_NAME
    schedule_name: str = GEN8A_SCHEDULE_NAME
    occ_brier_weight: float = 0.0
    eval_pure_640_primary: bool = False
    # Gen 9A Follow-Up Arm 7 (`g9a_1` `B1` Online Long-Stride + Reappearance Occ + Hard-Distractor Aug)
    use_b1_longstride_aug: bool = False
    b1_mode: str = "v8_clean"
    b1_longstride_prob: float = 0.50
    b1_compile_gpu_aug: bool = True
    # Gen 9A Follow-Up Arm 8 (Chimera: `g9a_1` `B1` + `g9a_6` GDN2-Freeze + SAMURAI + Triton Q8, occ_brier=0!)
    use_g9a6_pillar: bool = False
    g9a6_enable_q8_triton: bool = False
    g9a6_enable_gdn_freeze: bool = False
    g9a6_enable_stride_motion: bool = False
    q8_aux_weight: float = 0.0
    q8_dist_weight: float = 0.0
    # Gen 9A Flagship 600s (`#628` Crown-Jewel `g9_lossv2_arm8_chimera_600s` w/ exact `#798` Dynamic Horizon-Law WDs!)
    default_budget_s: float = 180.0
    use_dynamic_horizon_law_wd: bool = False
    horizon_law_fallback_steps: int = 4600
    # Gen 9A Arm 9 (`#640` Super-Chimera 640^2 Stage-4 + absent-frame calibration floor: occ_pos_weight + empty_max_logit floor!)
    occ_pos_weight: float = 0.75
    base_empty_max_logit_weight: float = 0.30
    empty_logit_cooldown_floor: float | None = None
    # Gen 9A Arm 10 (`#660` P0 Law #4 Cure: 5-stage 512_T16 -> 640_T8 polish with optional Stage-5 512_T16 interleave!)
    stage5_t16_interleave_every: int = 0
    # Gen 9B Arms 11a/11b (`#678`: Stage-2 Blackwell `sm_103` Gluon `4c32638` + `empty_floor=0.25`, PS4x vs 2-Tap!)
    use_gluon_sm103: bool = False
    model_kwargs: tuple[tuple[str, Any], ...] = ()
    expect_ps4x: bool = True
    # Gen 9B Arm 12a (`#775`: Pure-Lossless `S17 + S18 + Opt Wave-6` `b43192b` + `aa34197` Eval-v3 B4.3 & `fe9cae3` Eval-v3.5 T=16!)
    use_s17_pure_lossless: bool = False
    use_s18_pure_lossless: bool = False
    use_opt_wave6: bool = False
    eval_v3_b43: bool = False
    eval_v35_t16: bool = False
    # Gen 9B Arm 13 (`#791`: Post-`a077ac9` + `@fp8-kernels` fixed cuDNN 9.26 FP8 SDPA bwd `7.4x dQ/dK` re-baseline gate!)
    require_fixed_fp8_sdpa_bwd: bool = False


GEN9_LOSSV2_SPECS: dict[str, Gen9LossV2ArmSpec] = {
    G9_LOSSV2_ARM1: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM1,
        short="g9_lossv2_arm1",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A Loss v2 + HexaPowerEMASWA + Q1-v2 Hybrid Controlled A/B on g8b_arm4 (395.80M, 2H:2G:4A, "
            "48/48 Tier-1, 1.0000x ZeRO-1, 16/16 orig GN, 0 CG, tsp=0.0): VOSLossGen9V2 (L_dist v2 0.5 Mean + "
            "0.5 Top-512 annealed 0->0.15->0.06 stationary [0.90,1.00] + free s=16 L_proto=0.05 + 7x7 L_flicker "
            "mask=0.10/occ=0.05) + HexaPowerEMASWA (0.015/0.030/0.060 @ k=2 + swa_85/90/95 + 1-launch "
            "0.5*EMA+0.5*SWA_95 blend + aug_cooldown_end_frac=0.90) + Q1-v2 Hybrid (skipA) + S15b FP8 SDPA"
        ),
    ),
    G9_LOSSV2_ARM2: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM2,
        short="g9_lossv2_arm2_ldistv2_only",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A Clean Core 1-Var Isolation (`#528` Arm 2): L_dist v2 ONLY (0.5 Mean + 0.5 Top-512 annealed "
            "0->0.15->0.06 stationary [0.90,1.00], L_proto=0.0, L_flicker=0.0) + HexaPowerEMASWA (gen9_cd10, "
            "aug_cooldown_end_frac=0.90) + Q1-v2 Hybrid (skipA) + S15b FP8 SDPA + tsp=0.0 + Eval-v3"
        ),
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
    ),
    G9_LOSSV2_ARM3: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM3,
        short="g9_lossv2_arm3_staged_proto_flicker",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A ProgRes-Staged Loss v2 (`#528` Arm 3): Clean Core (L_dist v2 0->0.15->0.06 + HexaPowerEMASWA "
            "+ Q1-v2 Hybrid skipA + S15b + tsp=0.0) + ProgRes-staged L_proto (0.0 @ 256^2 -> 0.03 @ 384^2+) "
            "& L_flicker (0.0 @ 256^2/384^2 -> 0.03 mask/occ @ 512^2+, 0 recompiles via 0-D GPU buffers!)"
        ),
        proto_loss_weight=0.03,
        proto_min_img_size=384,
        flicker_mask_weight=0.03,
        flicker_occ_weight=0.03,
        flicker_min_img_size=512,
    ),
    G9_LOSSV2_ARM4: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM4,
        short="g9_lossv2_arm4_s16_g9s3",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A S16 + G9-S3 Stacking Proof on Winning Arm 2 (`#536` Arm 4): exact Arm 2 clean core "
            "(L_dist v2 ONLY 0->0.15->0.06 stationary [0.90,1.00], L_proto=0.0, L_flicker=0.0 + HexaPowerEMASWA "
            "gen9_cd10 + Q1-v2 Hybrid skipA + S15b + tsp=0.0 + Eval-v3) + lossless S16 decoder "
            "(`gen9_decoder_2tap_ic2_fast`) + G9-S3 8-chunk OKLS staggered refresh (`rf=32, c=8`, `0` CG!)"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
    ),
    G9_LOSSV2_ARM5: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM5,
        short="g9_lossv2_arm5_640_stage4",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A g9a_8 Stage-4 640^2 Polish 1-Var Follow-Up on Arm 4 (`#567` Arm 5): exact Arm 4 champion "
            "(S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaPowerEMASWA gen9_cd10 + pure L_dist v2 ONLY, "
            "L_proto=0, L_flicker=0, tsp=0.0) + hyena_640_wave10 (`8e5dd5e`, img_size=640 l_cache=(1,40,40)) "
            "+ 4-stage 256:0.10, 384:0.25, 512:0.50, 640:0.15 (`B=4, T=8`, S15b `(12808,4408)` FP8 SDPA, "
            "measuring 512^2, pure 640^2, & Eval-v3 MS640+B4.2!)"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        ldist_stage1_end=0.10,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=640,
        use_hyena_640_wave10=True,
        curriculum_name=GEN9_STAGE4_640_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=True,
    ),
    G9_LOSSV2_ARM6: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM6,
        short="g9_lossv2_arm6_brier_coswsd35",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A CLEAN g9a_3 1-Var Follow-Up on Arm 4 (`#567` Arm 6): exact Arm 4 champion "
            "(S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaPowerEMASWA gen9_cd10 + pure L_dist v2 ONLY, "
            "strictly L_proto=0.0 & L_flicker=0.0, tsp=0.0) + cosWSD(0.35, min=0.00) + OccHead-v2 Brier "
            "calibration loss (weight=0.25 on t>=1 valid frames)!"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN9_COSWSD35_SCHEDULE_NAME,
        occ_brier_weight=0.25,
        eval_pure_640_primary=False,
    ),
    G9_LOSSV2_ARM7: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM7,
        short="g9_lossv2_arm7_b1_longstride",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A g9a_1 B1 Online Long-Stride Aug 1-Var Proof on Arm 4 (`#592` Arm 7): exact Arm 4 champion "
            "(S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaPowerEMASWA gen9_cd10 + pure L_dist v2 ONLY, "
            "L_proto=0, L_flicker=0, occ_brier=0, cosWSD 0.30, tsp=0.0) + b1_longstride_aug.py (`7a46b00`: "
            "p_b1=0.50, b1_occ=0.65, b1_dist_paste=0.55, L_dist donor union, stationary [0.90,1.00] cooldown, "
            "0 D2H syncs, 0 recompiles)!"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.50,
        b1_compile_gpu_aug=True,
    ),
    G9_LOSSV2_ARM8: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM8,
        short="g9_lossv2_arm8_chimera_b1_g9a6_q8",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A Chimera Arm 8 (`#608` Part B): composes our two orthogonal Gen 9A champions directly onto "
            "Arm 4 (S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaPowerEMASWA gen9_cd10 + pure L_dist v2 ONLY, "
            "L_proto=0, L_flicker=0, occ_brier=0, cosWSD 0.30, tsp=0.0): `g9a_1` B1 Online Long-Stride Aug "
            "(`7a46b00`: p_b1=0.40 sweet spot, b1_occ=0.65, b1_dist_paste=0.55, L_dist donor union, 0 recompiles) "
            "+ `g9a_6` Complete Pillar (`33cd19e` + `8e4352a` + `9348622`: GDN2 Layer-5 Freeze + Stride-Adaptive "
            "SAMURAIMotionGate + 1.23ms Pure-Triton CausalObjDistQ8Triton, q8_aux=0.15, q8_dist=0.10, occ_brier=0.0)!"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
    ),
    G9_LOSSV2_ARM8_600S: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM8_600S,
        short="g9_lossv2_arm8_chimera_600s",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Crown-Jewel 600.0s walnut-Horizon Gen 9 Super-Chimera Flagship Proof (`#628`): scales our 44.20% "
            "180s Chimera Arm 8 (`7e19b23`: S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaPowerEMASWA gen9_cd10 "
            "+ pure L_dist v2 ONLY + g9a_1 B1 p_b1=0.40 + g9a_6 GDN2-Freeze + SAMURAI + 1.23ms Triton Q8, "
            "L_proto=0, L_flicker=0, occ_brier=0.0, 0/0/0/0 recompiles, 0 CUDAGraphs) cleanly to budget_s=600.0 "
            "(~4,600 steps) with exact #798 Dynamic Horizon-Law WDs (`cosWSD 0.30`: wd=30.12/T, mwd=109.1/T, cwd=76.4/T)!"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        wd_regime_tag="gen9_798_dynamic_horizon_law_coswsd30",
        default_budget_s=600.0,
        use_dynamic_horizon_law_wd=True,
        horizon_law_fallback_steps=4600,
    ),
    G9_LOSSV2_ARM9: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM9,
        short="g9_lossv2_arm9_chimera_640_emptyfloor",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A Super-Chimera 640^2 Stage-4 Preview (`#640` Part A — `walnut` `g9b_5_super_chimera_640` "
            "180s proof): exact 44.20% Chimera Arm 8 (`7e19b23`: S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + "
            "HexaPowerEMASWA gen9_cd10 + pure L_dist v2 ONLY + g9a_1 B1 p_b1=0.40 + g9a_6 GDN2-Freeze/SAMURAI/"
            "1.23ms Triton Q8, L_proto=0, L_flicker=0, occ_brier=0.0) + 640^2 Stage-4 Polish (`hyena_640_wave10`, "
            "256:0.10/384:0.25/512:0.50/640:0.15, unbiased `_upsample_vos_batch_gpu`, S15b `(12808,4408)`) + "
            "absent-frame calibration floor (`empty_max_logit_weight 0.35 -> 0.25` >= 0.20, `occ_pos_weight=0.60`)!"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        ldist_stage1_end=0.10,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=640,
        use_hyena_640_wave10=True,
        curriculum_name=GEN9_STAGE4_640_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=True,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        occ_pos_weight=0.60,
        base_empty_max_logit_weight=0.35,
        empty_logit_cooldown_floor=0.25,
    ),
    G9_LOSSV2_ARM10: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM10,
        short="g9_lossv2_arm10_chimera_5stage_t16_640",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9A P0 Law #4 Cure (`#660` Item #2 — 5-Stage `512_T16 -> 640_T8+512_T16` Super-Chimera `180s` "
            "proof): exact `44.20%` Chimera Arm 8 (`7e19b23`: S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + "
            "HexaPowerEMASWA gen9_cd10 + pure L_dist v2 ONLY + g9a_1 B1 p_b1=0.40 + g9a_6 GDN2-Freeze/SAMURAI/"
            "1.23ms Triton Q8, L_proto=0, L_flicker=0, occ_brier=0.0, occ_pos_weight=0.75, empty_floor=0.25) "
            "+ 5-Stage curriculum `256_T8:0.10 -> 384_T8:0.20 -> 512_T8:0.35 -> 512_T16(50/50):0.20 -> "
            "640_T8(2/3)+512_T16(1/3):0.15` (`hyena_640_wave10`, unbiased `_upsample_vos_batch_gpu`, S15b "
            "`(8200,2824)+(16392,4872)+(12808,4408)`) keeping `CausalObjDistQ8` & `abs_occ50` alive via `512_T16` "
            "all the way through BF16 cooldown while harvesting `640^2` tiny-object & edge sharpness!"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        ldist_stage1_end=0.10,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=640,
        use_hyena_640_wave10=True,
        curriculum_name=GEN9_STAGE5_T16_640_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=True,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        occ_pos_weight=0.75,
        base_empty_max_logit_weight=0.35,
        empty_logit_cooldown_floor=0.25,
        stage5_t16_interleave_every=3,
    ),
    G9_LOSSV2_ARM11A: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM11A,
        short="g9_lossv2_arm11_chimera_gluon_empty25",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9B Arm 11a (`#678` — First `180s` Blackwell `sm_103` Gluon + `empty_floor=0.25` Super-Chimera "
            "Proof on `PS4x`): exact `44.20%` Chimera Arm 8 (`7e19b23`: 4-stage `r7_4stage_15_25_45_15_fwd_interleave50`, "
            "S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaPowerEMASWA gen9_cd10 + pure L_dist v2 ONLY + g9a_1 B1 "
            "p_b1=0.40 + g9a_6 GDN2-Freeze/SAMURAI/1.23ms Triton Q8, occ_brier=0.0, occ_pos_weight=0.75) + "
            "`4c32638` Stage-2 Blackwell `sm_103` Gluon (`patch_trunk_gluon_sm103`, `-1.36/-4.62 ms/step`, `0` spills!) "
            "+ `empty_max_logit_weight 0.35 -> 0.25` stationary cooldown floor!"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        occ_pos_weight=0.75,
        base_empty_max_logit_weight=0.35,
        empty_logit_cooldown_floor=0.25,
        use_gluon_sm103=True,
        expect_ps4x=True,
    ),
    G9_LOSSV2_ARM11B: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM11B,
        short="g9_lossv2_arm11b_chimera_2tap_clean",
        preset="corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
        description=(
            "Gen 9B Arm 11b (`#687` — Unconfounded 1-Var `walnut` `60.19%` `2-Tap + PtrBank` vs `PS4x + PtrBank` "
            "Super-Chimera Showdown): EXACT `44.20%` Chimera Arm 8 (`7e19b23`: `use_gluon_sm103=False`, "
            "`base_empty_max_logit_weight=0.30`, `empty_logit_cooldown_floor=None`, `occ_pos_weight=0.75`, "
            "`occ_brier=0.0`, 4-stage `r7_4stage_15_25_45_15_fwd_interleave50`, full `S16` `2-Tap` `1.84-1.89x` "
            "decoder `convnext=2, sobel_up2x=1` + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaEMA + pure L_dist v2 + "
            "g9a_1 B1 p=0.40 + g9a_6/Q8, `17/17` orig `GroupNorm`, `48/48` Tier-1, `1.0000x` ZeRO-1) on `2-Tap + PtrBank`!"
        ),
        expected_gn=17,
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        occ_pos_weight=0.75,
        base_empty_max_logit_weight=0.30,
        empty_logit_cooldown_floor=None,
        use_gluon_sm103=False,
        model_kwargs=(("use_ptr_dist_bank", True), ("ptr_dist_k_fg", 4), ("ptr_dist_k_neg", 4)),
        expect_ps4x=False,
    ),
    G9_LOSSV2_ARM11C: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM11C,
        short="g9_lossv2_arm11c_chimera_empty25_clean",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9B Arm 11c (`#700` — Unconfounded 1-Var `empty_max_logit 0.35 -> 0.25` Proof on `44.20%` "
            "Chimera Arm 8): EXACT `7e19b23` `PS4x + PtrBank` Super-Chimera (`use_gluon_sm103=False`, "
            "`occ_pos_weight=0.75`, `occ_brier=0.0`, 4-stage `r7_4stage_15_25_45_15_fwd_interleave50`, "
            "S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaEMA + pure L_dist v2 + g9a_1 B1 p=0.40 + g9a_6/Q8, "
            "`16/16` orig `GroupNorm`, `48/48` Tier-1, `1.0000x` ZeRO-1) differing strictly by "
            "`base_empty_max_logit_weight=0.35 -> empty_logit_cooldown_floor=0.25` (unconfounding `empty_floor=0.25` "
            "from `4c32638` Gluon)!"
        ),
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        occ_pos_weight=0.75,
        base_empty_max_logit_weight=0.35,
        empty_logit_cooldown_floor=0.25,
        use_gluon_sm103=False,
        expect_ps4x=True,
    ),
    G9_LOSSV2_ARM11D: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM11D,
        short="g9_lossv2_arm11d_chimera_2tap_600s",
        preset="corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
        description=(
            "Crown-Jewel 600.0s `walnut`-Horizon `2-Tap + PtrBank` Gen 9 Super-Chimera Flagship (`#700`): "
            "scales clean `Arm 11b` (`3433b6e`: `2-Tap + PtrBank`, full `S16` `convnext=2, sobel_up2x=1`, "
            "`use_gluon_sm103=False`, `base_empty_max_logit_weight=0.30`, `empty_logit_cooldown_floor=None`, "
            "`occ_pos_weight=0.75`, `occ_brier=0.0`, G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaEMA + pure L_dist v2 "
            "+ g9a_1 B1 p=0.40 + g9a_6/Q8, `17/17` orig `GroupNorm`, `48/48` Tier-1, `1.0000x` ZeRO-1, `0` CG) "
            "cleanly to `budget_s=600.0` (~3,850-4,050 steps) with exact `#798` Dynamic Horizon-Law WDs "
            "(`cosWSD 0.30`: wd=30.12/T, mwd=109.1/T, cwd=76.4/T), directly challenging `49.26%` `Arm 8 600s` (`d29a69b`)!"
        ),
        expected_gn=17,
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        occ_pos_weight=0.75,
        base_empty_max_logit_weight=0.30,
        empty_logit_cooldown_floor=None,
        use_gluon_sm103=False,
        model_kwargs=(("use_ptr_dist_bank", True), ("ptr_dist_k_fg", 4), ("ptr_dist_k_neg", 4)),
        expect_ps4x=False,
        wd_regime_tag="gen9_798_dynamic_horizon_law_coswsd30",
        default_budget_s=600.0,
        use_dynamic_horizon_law_wd=True,
        horizon_law_fallback_steps=3850,
    ),
    G9_LOSSV2_ARM12A: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM12A,
        short="g9_lossv2_arm12a_2tap_s18_optw6_cos35",
        preset="corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
        description=(
            "Gen 9B Arm 12a (`#775` — Pure-Lossless `S17 + S18 + Opt Wave-6` `b43192b` + Clean Unconfounded "
            "`cosWSD(0.35)` on `ad1f0a1` Champion `2-Tap + PtrBank`, `180.0s`, `0` HOLD Gluon, `17/17` orig "
            "`GroupNorm`, `48/48` Tier-1, `1.0000x` ZeRO-1, `0` Trunk/Loss CG): exact `Arm 11b` / `ad1f0a1` "
            "`2-Tap + PtrBank` Super-Chimera (`empty_floor=None`, `occ_brier=0.0`, `occ_pos_weight=0.75`, "
            "`base_empty_max_logit_weight=0.30`, `B1 p=0.40`, `g9a_6/Q8`, `HexaPowerEMASWA`, `S16`, `G9-S3`, "
            "`Q1-v2 Hybrid skipA`, `S15b`, pure `L_dist v2`) upgraded with `5f39943` `S17` + `2a665dc` `S18` + "
            "`f05faa1` `Opt Wave-6` + clean `cos_wsd_35_d2z` + Phase-3 `aa34197` Eval-v3 B4.3 & `fe9cae3` Eval-v3.5 T=16!"
        ),
        expected_gn=17,
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN9_COSWSD35_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        occ_pos_weight=0.75,
        base_empty_max_logit_weight=0.30,
        empty_logit_cooldown_floor=None,
        use_gluon_sm103=False,
        model_kwargs=(("use_ptr_dist_bank", True), ("ptr_dist_k_fg", 4), ("ptr_dist_k_neg", 4)),
        expect_ps4x=False,
        use_s17_pure_lossless=True,
        use_s18_pure_lossless=True,
        use_opt_wave6=True,
        eval_v3_b43=True,
        eval_v35_t16=True,
    ),
    G9_LOSSV2_ARM13: Gen9LossV2ArmSpec(
        name=G9_LOSSV2_ARM13,
        short="g9_lossv2_arm13_s18_gluonv2_optw6_fp8fix",
        preset="corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        description=(
            "Gen 9B Arm 13 (`#791` — Post-`a077ac9` + Fixed cuDNN 9.26 FP8 SDPA Backward `7.4x dQ/dK` Champion "
            "Re-Baseline, `180.0s` / `--steps 1390`, `16/16` orig `GroupNorm`, `48/48` Tier-1, `1.0000x` ZeRO-1, "
            "`0` Trunk/Loss CG): EXACT `c56de53` (`44.77%` B4.2 / `45.22%` B4.3) champion stack (`Arm 8` `PS4x + "
            "PtrBank` + `S16` + `G9-S3` + `Q1-v2 Hybrid skipA` + `S15b` + `HexaPowerEMASWA` + `B1 p=0.40` + "
            "`g9a_6/Q8`, `empty_floor=None`, `occ_brier=0.0`, `cosWSD(0.30)`) + `S17` (`5f39943`) + `S18` (`2a665dc`) "
            "+ un-HOLDed `79a303c` Blackwell Gluon v2 + `f05faa1` `Opt Wave-6` + Phase-3 `aa34197` Eval-v3 B4.3 & "
            "`fe9cae3` Eval-v3.5 T=16, strictly gated by `require_fixed_fp8_sdpa_bwd=True` (`dQ/dK/dV cos_sim >= 0.99`)!"
        ),
        expected_gn=16,
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        proto_loss_weight=0.0,
        proto_min_img_size=0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        flicker_min_img_size=0,
        init_img_size=512,
        use_hyena_640_wave10=False,
        curriculum_name=GEN8A_CURRICULUM_NAME,
        schedule_name=GEN8A_SCHEDULE_NAME,
        occ_brier_weight=0.0,
        eval_pure_640_primary=False,
        use_b1_longstride_aug=True,
        b1_mode="v8_clean",
        b1_longstride_prob=0.40,
        b1_compile_gpu_aug=True,
        use_g9a6_pillar=True,
        g9a6_enable_q8_triton=True,
        g9a6_enable_gdn_freeze=True,
        g9a6_enable_stride_motion=True,
        q8_aux_weight=0.15,
        q8_dist_weight=0.10,
        occ_pos_weight=0.75,
        base_empty_max_logit_weight=0.30,
        empty_logit_cooldown_floor=None,
        use_gluon_sm103=True,
        model_kwargs=(),
        expect_ps4x=True,
        use_s17_pure_lossless=True,
        use_s18_pure_lossless=True,
        use_opt_wave6=True,
        eval_v3_b43=True,
        eval_v35_t16=True,
        require_fixed_fp8_sdpa_bwd=True,
    ),
}

GEN9_LOSSV2_ALIASES: dict[str, str] = {
    "arm1": G9_LOSSV2_ARM1,
    "g9_lossv2_arm1": G9_LOSSV2_ARM1,
    "lossv2_hexa": G9_LOSSV2_ARM1,
    G9_LOSSV2_ARM1: G9_LOSSV2_ARM1,
    "arm2": G9_LOSSV2_ARM2,
    "g9_lossv2_arm2": G9_LOSSV2_ARM2,
    "ldistv2_only": G9_LOSSV2_ARM2,
    G9_LOSSV2_ARM2: G9_LOSSV2_ARM2,
    "arm3": G9_LOSSV2_ARM3,
    "g9_lossv2_arm3": G9_LOSSV2_ARM3,
    "staged_proto_flicker": G9_LOSSV2_ARM3,
    G9_LOSSV2_ARM3: G9_LOSSV2_ARM3,
    "arm4": G9_LOSSV2_ARM4,
    "g9_lossv2_arm4": G9_LOSSV2_ARM4,
    "s16_g9s3_ldistv2": G9_LOSSV2_ARM4,
    G9_LOSSV2_ARM4: G9_LOSSV2_ARM4,
    "arm5": G9_LOSSV2_ARM5,
    "g9_lossv2_arm5": G9_LOSSV2_ARM5,
    "640_stage4_s16_hyena640": G9_LOSSV2_ARM5,
    "g9a_8": G9_LOSSV2_ARM5,
    G9_LOSSV2_ARM5: G9_LOSSV2_ARM5,
    "arm6": G9_LOSSV2_ARM6,
    "g9_lossv2_arm6": G9_LOSSV2_ARM6,
    "brier_coswsd35_s16": G9_LOSSV2_ARM6,
    "clean_g9a_3": G9_LOSSV2_ARM6,
    G9_LOSSV2_ARM6: G9_LOSSV2_ARM6,
    "arm7": G9_LOSSV2_ARM7,
    "g9_lossv2_arm7": G9_LOSSV2_ARM7,
    "b1_longstride_s16": G9_LOSSV2_ARM7,
    "g9a_1": G9_LOSSV2_ARM7,
    G9_LOSSV2_ARM7: G9_LOSSV2_ARM7,
    "arm8": G9_LOSSV2_ARM8,
    "g9_lossv2_arm8": G9_LOSSV2_ARM8,
    "chimera_b1_g9a6_q8": G9_LOSSV2_ARM8,
    "chimera": G9_LOSSV2_ARM8,
    G9_LOSSV2_ARM8: G9_LOSSV2_ARM8,
    "arm8_600s": G9_LOSSV2_ARM8_600S,
    "g9_lossv2_arm8_600s": G9_LOSSV2_ARM8_600S,
    "chimera_600s": G9_LOSSV2_ARM8_600S,
    G9_LOSSV2_ARM8_600S: G9_LOSSV2_ARM8_600S,
    "arm9": G9_LOSSV2_ARM9,
    "g9_lossv2_arm9": G9_LOSSV2_ARM9,
    "chimera_640_emptyfloor": G9_LOSSV2_ARM9,
    "g9b_5": G9_LOSSV2_ARM9,
    G9_LOSSV2_ARM9: G9_LOSSV2_ARM9,
    "arm10": G9_LOSSV2_ARM10,
    "g9_lossv2_arm10": G9_LOSSV2_ARM10,
    "chimera_5stage_t16_640": G9_LOSSV2_ARM10,
    "p0_law4_cure": G9_LOSSV2_ARM10,
    G9_LOSSV2_ARM10: G9_LOSSV2_ARM10,
    "arm11": G9_LOSSV2_ARM11A,
    "arm11a": G9_LOSSV2_ARM11A,
    "g9_lossv2_arm11": G9_LOSSV2_ARM11A,
    "g9_lossv2_arm11a": G9_LOSSV2_ARM11A,
    "chimera_gluon_empty25": G9_LOSSV2_ARM11A,
    G9_LOSSV2_ARM11A: G9_LOSSV2_ARM11A,
    "arm11b": G9_LOSSV2_ARM11B,
    "g9_lossv2_arm11b": G9_LOSSV2_ARM11B,
    "chimera_2tap_clean": G9_LOSSV2_ARM11B,
    "2tap_chimera": G9_LOSSV2_ARM11B,
    G9_LOSSV2_ARM11B: G9_LOSSV2_ARM11B,
    "arm11c": G9_LOSSV2_ARM11C,
    "g9_lossv2_arm11c": G9_LOSSV2_ARM11C,
    "chimera_empty25_clean": G9_LOSSV2_ARM11C,
    "empty25_clean": G9_LOSSV2_ARM11C,
    G9_LOSSV2_ARM11C: G9_LOSSV2_ARM11C,
    "arm11d": G9_LOSSV2_ARM11D,
    "g9_lossv2_arm11d": G9_LOSSV2_ARM11D,
    "chimera_2tap_600s": G9_LOSSV2_ARM11D,
    "2tap_600s": G9_LOSSV2_ARM11D,
    G9_LOSSV2_ARM11D: G9_LOSSV2_ARM11D,
    "arm12": G9_LOSSV2_ARM12A,
    "arm12a": G9_LOSSV2_ARM12A,
    "g9_lossv2_arm12": G9_LOSSV2_ARM12A,
    "g9_lossv2_arm12a": G9_LOSSV2_ARM12A,
    "chimera_2tap_s18_optw6_cos35": G9_LOSSV2_ARM12A,
    "2tap_s18_optw6_cos35": G9_LOSSV2_ARM12A,
    G9_LOSSV2_ARM12A: G9_LOSSV2_ARM12A,
    "arm13": G9_LOSSV2_ARM13,
    "g9_lossv2_arm13": G9_LOSSV2_ARM13,
    "chimera_s18_gluon_v2_optw6_fp8sdpa_fix": G9_LOSSV2_ARM13,
    "post_fix_rebaseline": G9_LOSSV2_ARM13,
    G9_LOSSV2_ARM13: G9_LOSSV2_ARM13,
}


_SPEED_REGISTRY_MAX_SMEM_KIB: dict[str, float] = {
    "s17": 99.0,
    "s18": 99.0,
    "opt_wave6": 99.0,
    "gluon_v2": 128.0,  # Blackwell sm_103 2-CTA/SM bound (`c56de53`: 112.51 KiB, 0 spills!)
}


def _audit_compiled_kernel_registry(cks: Any) -> dict[str, Any]:
    """Summarize register spills & SMEM bytes across a compiled-kernel registry (dict or iterable of `(key, ck)`)."""
    items = list(cks.items()) if isinstance(cks, dict) else list(cks)
    max_spills = 0
    max_smem_bytes = 0
    tags: set[str] = set()
    for key, ck in items:
        if isinstance(key, tuple) and key:
            tag = str(key[0])
        else:
            tag = str(key).split(":", 1)[0].split("[", 1)[0]
        tags.add(tag)
        sp = int(getattr(ck, "n_spills", 0) or 0)
        max_spills = max(max_spills, sp)
        meta = getattr(ck, "metadata", None)
        smem = int(getattr(meta, "shared", 0) or 0) if meta is not None else 0
        max_smem_bytes = max(max_smem_bytes, smem)
    return {
        "n_kernels": len(items),
        "kernel_tags": sorted(tags),
        "max_spills": int(max_spills),
        "max_smem_kib": round(float(max_smem_bytes) / 1024.0, 2),
    }


def _audit_speed_registries_for_spec(spec: Gen9LossV2ArmSpec) -> dict[str, dict[str, Any]]:
    """Audit active `S17` / `S18` / `Opt Wave-6` / `Gluon v2` kernel registries (`0` spills, SMEM in bounds)."""
    out: dict[str, dict[str, Any]] = {}
    if spec.use_s17_pure_lossless:
        out["s17"] = _audit_compiled_kernel_registry(get_s17_compiled_kernels())
    if spec.use_s18_pure_lossless:
        out["s18"] = _audit_compiled_kernel_registry(get_s18_compiled_kernels())
    if spec.use_opt_wave6:
        out["opt_wave6"] = _audit_compiled_kernel_registry(get_opt_wave6_compiled_kernels())
    if spec.use_gluon_sm103:
        out["gluon_v2"] = _audit_compiled_kernel_registry(get_gluon_sm103_compiled_kernels())
    return out


def _validate_speed_hw_audits(arm: str, speed_hw_audits: dict[str, dict[str, Any]]) -> None:
    """Enforce `0` register spills and per-registry Blackwell SMEM ceilings across all audited registries."""
    for rname, audit in speed_hw_audits.items():
        smem_cap = float(_SPEED_REGISTRY_MAX_SMEM_KIB.get(rname, 99.0))
        if int(audit["max_spills"]) != 0 or float(audit["max_smem_kib"]) > smem_cap:
            raise RuntimeError(f"{arm}: hardware audit failed on {rname} (cap={smem_cap} KiB): {audit}")


def _is_fp8_sdpa_bwd_source_fixed(src_text: str) -> bool:
    """Return True iff cuDNN 9.26 FP8 SDPA bwd multiplies `S0` by `attn_sc` BEFORE `ts[21]`/`ts[22]` (`a077ac9` fix)."""
    import re

    fixed_pat = re.compile(r"_PW_MUL\s*,\s*S0\s*,\s*S1\s*,\s*attn_sc\s*\)")
    buggy_pat = re.compile(r"_PW_MUL\s*,\s*S0\s*,\s*S1\s*,\s*ts\[21\]\s*\)")
    return bool(fixed_pat.search(src_text)) and not bool(buggy_pat.search(src_text))


def audit_fixed_fp8_sdpa_bwd_sources() -> dict[str, Any]:
    """Static CPU check verifying BOTH `cudnn_fp8_sdpa_probe.py` AND upstream `a077ac9` `attention_3d.py` carry the `7.4x dQ/dK` fix."""
    import second_opt.vos.attention_3d as _attn3d_mod

    probe_path = Path(_cudnn_fp8_mod.__file__).resolve()
    attn_path = Path(_attn3d_mod.__file__).resolve()
    probe_fixed = _is_fp8_sdpa_bwd_source_fixed(probe_path.read_text(encoding="utf-8"))
    upstream_fixed = _is_fp8_sdpa_bwd_source_fixed(attn_path.read_text(encoding="utf-8"))
    return {
        "probe_path": str(probe_path),
        "probe_bwd_fixed": bool(probe_fixed),
        "upstream_attention_3d_path": str(attn_path),
        "upstream_a077ac9_bwd_fixed": bool(upstream_fixed),
        "both_fixed": bool(probe_fixed and upstream_fixed),
    }


def verify_fixed_fp8_sdpa_bwd_gpu(
    device: torch.device,
    *,
    min_cos_sim: float = 0.99,
    min_norm_ratio: float = 0.90,
    max_norm_ratio: float = 1.10,
) -> dict[str, Any]:
    """Live `<0.2s` GB300 numerical gate proving cuDNN 9.26 FP8 SDPA backward `dQ/dK/dV` match BF16 (`cos_sim >= 0.99`).

    Prevents running post-fix `Arm 13` if the `7.4x dQ/dK` `descale_Q`-before-`attn_sc` bug is still active!
    Clears `cudnn_fp8_sdpa` plan cache afterwards so `(512, 512)` probe plans never pollute training plan telemetry.
    """
    src_audit = audit_fixed_fp8_sdpa_bwd_sources()
    if not src_audit["both_fixed"]:
        raise RuntimeError(
            "P0 FP8 SDPA backward `7.4x dQ/dK` fix NOT active in working tree! "
            f"Rebase onto `a077ac9` AND land `@fp8-kernels` fix before running Arm 13: {src_audit}"
        )

    from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import cudnn_fp8_sdpa

    gen = torch.Generator(device=device).manual_seed(1234)
    # Non-unit Q scale (`* 1.5`) exposes the `s_q / sm_scale ~ 0.13x` dQ/dK shrinkage immediately if unfixed!
    q0 = (torch.randn((1, 4, 512, 128), device=device, dtype=torch.bfloat16, generator=gen) * 1.5).detach()
    k0 = (torch.randn((1, 4, 512, 128), device=device, dtype=torch.bfloat16, generator=gen) * 1.0).detach()
    v0 = (torch.randn((1, 4, 512, 128), device=device, dtype=torch.bfloat16, generator=gen) * 1.0).detach()
    do = torch.randn((1, 4, 512, 128), device=device, dtype=torch.bfloat16, generator=gen)

    q_ref, k_ref, v_ref = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    o_ref = torch.nn.functional.scaled_dot_product_attention(q_ref, k_ref, v_ref)
    o_ref.backward(do)

    q_fp8, k_fp8, v_fp8 = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    o_fp8 = cudnn_fp8_sdpa(q_fp8, k_fp8, v_fp8)
    o_fp8.backward(do)

    def _stats(a: torch.Tensor, b: torch.Tensor) -> tuple[dict[str, float], float, float, bool]:
        af = a.detach().float().reshape(-1)
        bf = b.detach().float().reshape(-1)
        all_finite = bool(torch.isfinite(af).all().item() and torch.isfinite(bf).all().item())
        cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
        ratio = float((af.norm() / bf.norm().clamp(min=1e-12)).item())
        rep = {
            "cos_sim": (round(cos, 6) if math.isfinite(cos) else cos),
            "norm_ratio": (round(ratio, 6) if math.isfinite(ratio) else ratio),
            "all_finite": all_finite,
        }
        return rep, cos, ratio, all_finite

    out_rep, out_cos, out_ratio, out_finite = _stats(o_fp8, o_ref)
    dq_rep, dq_cos, dq_ratio, dq_finite = _stats(q_fp8.grad, q_ref.grad)
    dk_rep, dk_cos, dk_ratio, dk_finite = _stats(k_fp8.grad, k_ref.grad)
    dv_rep, dv_cos, dv_ratio, dv_finite = _stats(v_fp8.grad, v_ref.grad)

    metrics = {
        "out": out_rep,
        "dQ": dq_rep,
        "dK": dk_rep,
        "dV": dv_rep,
        "source_audit": src_audit,
    }
    clear_cudnn_fp8_sdpa_cache()

    if not (out_finite and math.isfinite(out_cos) and math.isfinite(out_ratio)):
        raise RuntimeError(f"P0 FP8 SDPA forward numerical gate FAILED with non-finite output: {out_rep}!")

    for name, (rep, cos_raw, ratio_raw, finite_ok) in (
        ("dQ", (dq_rep, dq_cos, dq_ratio, dq_finite)),
        ("dK", (dk_rep, dk_cos, dk_ratio, dk_finite)),
        ("dV", (dv_rep, dv_cos, dv_ratio, dv_finite)),
    ):
        if (
            (not finite_ok)
            or (not math.isfinite(cos_raw))
            or (not math.isfinite(ratio_raw))
            or cos_raw < float(min_cos_sim)
            or ratio_raw < float(min_norm_ratio)
            or ratio_raw > float(max_norm_ratio)
        ):
            raise RuntimeError(
                f"P0 FP8 SDPA backward numerical gate FAILED on {name}: {rep} "
                f"(required finite & cos_sim >= {min_cos_sim}, norm_ratio in [{min_norm_ratio}, {max_norm_ratio}])!"
            )
    return metrics


def _inspect_opt_wave6_cg_counts(optimizer: Any) -> dict[str, int] | None:
    """Return OKLS steady CUDAGraph capture count & CautiousAdamW CUDAGraph capture count."""
    if optimizer is None:
        return None
    out: dict[str, int] = {}
    try:
        mat_opt = getattr(optimizer, "matrix_opt", None)
        okls = getattr(mat_opt, "attn_opt", None) if mat_opt is not None else None
        gplans = getattr(okls, "_group_plans", None) if okls is not None else None
        if isinstance(gplans, dict) and gplans:
            pl = next(iter(gplans.values()))
            out["okls_steady_captures"] = int(getattr(pl, "steady_mono_capture_count", 0)) + int(
                getattr(pl, "steady_phase_capture_count", 0)
            )
        aux_opt = getattr(optimizer, "aux_opt", None)
        cadamw = getattr(aux_opt, "aux_adam_opt", aux_opt) if aux_opt is not None else None
        fplan = getattr(cadamw, "_fast_plan", None) if cadamw is not None else None
        if fplan is not None:
            out["cadamw_cg_captures"] = int(getattr(fplan, "cg_capture_count", 0))
    except Exception:
        return None
    return out or None


def _assert_single_rank_launch(context: str) -> None:
    """Reject multi-rank distributed launches explicitly (#936 [P1]): this runner is single-rank by design."""
    env_ws = int(os.environ.get("WORLD_SIZE", "1"))
    if env_ws > 1:
        raise RuntimeError(
            f"{context}: gen9_lossv2_hexa_ab_runner is a single-rank benchmark runner "
            f"(WORLD_SIZE={env_ws} > 1 would duplicate identical rank-0 runs); launch with WORLD_SIZE=1."
        )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        pg_ws = int(torch.distributed.get_world_size())
        if pg_ws > 1:
            raise RuntimeError(
                f"{context}: gen9_lossv2_hexa_ab_runner does not support multi-rank process groups "
                f"(world_size={pg_ws} > 1)."
            )


def _teardown_s18_and_opt_wave6(spec: Gen9LossV2ArmSpec, raw_model: Any, optimizer: Any, zclip: Any) -> None:
    """Exception-safe teardown restoring module-level `S18` hooks and `Opt Wave-6` optimizer/zclip hooks."""
    if spec.use_s18_pure_lossless and raw_model is not None:
        unpatch_s18_corr_loss_640_fast(raw_model, restore_module_hooks=True)
    if spec.use_opt_wave6 and (optimizer is not None or zclip is not None):
        unpatch_opt_wave6_fused_step(optimizer, zclip=zclip)


def resolve_arm_budget_s(arm_name: str, budget_s: float | None) -> float:
    """Resolve effective iso-time budget (`600.0s` default on `arm8_600s`, `180.0s` on Arms 1-8)."""
    if budget_s is not None:
        return float(budget_s)
    spec = GEN9_LOSSV2_SPECS[resolve_gen9_lossv2_arm_name(arm_name)]
    return float(spec.default_budget_s)


def resolve_arm_opt_hparams(spec: Gen9LossV2ArmSpec, total_steps: int) -> dict[str, Any]:
    """Resolve effective optimizer LRs & WDs (static on Arms 1-8; exact `#798` Dynamic Horizon-Law on `arm8_600s`)."""
    t_req = int(total_steps)
    if not spec.use_dynamic_horizon_law_wd:
        return {
            "dynamic": False,
            "requested_T": t_req,
            "effective_T": t_req,
            "used_fallback": False,
            "lr": float(spec.lr),
            "attn_wd": float(spec.attn_wd),
            "mlp_lr": float(spec.mlp_lr),
            "mlp_wd": float(spec.mlp_wd),
            "aux_conv_lr": float(spec.aux_conv_lr),
            "aux_conv_wd": float(spec.aux_conv_wd),
            "aux_lr": float(spec.aux_lr),
            "embed_wd": float(spec.embed_wd),
        }
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    used_fallback = t_req < 1000
    eff_t = int(spec.horizon_law_fallback_steps) if used_fallback else t_req
    hp = compute_gen9_horizon_law_hparams(
        eff_t,
        wsd_decay_frac=float(sched.wsd_decay_frac),
        stage4_640=bool(spec.use_hyena_640_wave10),
    )
    return {
        "dynamic": True,
        "requested_T": t_req,
        "effective_T": int(eff_t),
        "used_fallback": bool(used_fallback),
        "wsd_decay_frac": float(hp.wsd_decay_frac),
        "lr": float(hp.lr),
        "attn_wd": float(hp.wd),
        "mlp_lr": float(hp.mlp_lr),
        "mlp_wd": float(hp.mlp_wd),
        "aux_conv_lr": float(hp.aux_conv_lr),
        "aux_conv_wd": float(hp.aux_conv_wd),
        "aux_lr": float(hp.aux_lr),
        "embed_wd": float(hp.embed_weight_decay),
    }


def _audit_g9a6_phase1_normuon_zero_leaks(raw_model: nn.Module) -> dict[str, int]:
    """Verify ZERO `g9a_6`/`Q8` params leak into Phase-1 NorMuon (all routed to Phase-2 aux_conv / c_adamw)."""
    from second_opt.optimizers.common import _is_aux_conv_normuon_eligible, _is_post_trunk_aux_conv

    p1_n = p2_n = cadam_n = 0
    for name, p in raw_model.named_parameters():
        if not any(tok in name for tok in ("obj_dist_q8", "gdn_freeze_gate", "motion_gate")):
            continue
        if _is_aux_conv_normuon_eligible(name, p):
            if _is_post_trunk_aux_conv(name):
                p2_n += int(p.numel())
            else:
                p1_n += int(p.numel())
        else:
            cadam_n += int(p.numel())
    if p1_n != 0:
        raise RuntimeError(f"Phase-1 NorMuon leak detected in g9a_6/Q8 modules: {p1_n} params!")
    return {"phase1_normuon_leaks": p1_n, "phase2_normuon_params": p2_n, "cadamw_params": cadam_n}


def _compute_optional_q8_loss(
    *,
    spec: Gen9LossV2ArmSpec,
    out: dict[str, Any],
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor | None,
    valid_frame_mask: torch.Tensor | None,
    ignore_pixel_mask: torch.Tensor | None,
    cur_ldist_w: float,
    return_metrics: bool = False,
) -> tuple[torch.Tensor | None, dict[str, float], bool]:
    """Compute Pure-Triton `CausalObjDistQ8Triton` auxiliary + distractor loss when enabled on Arm 8."""
    if (
        not spec.use_g9a6_pillar
        or not spec.g9a6_enable_q8_triton
        or "q8_bias_s4" not in out
        or "q8_bg_lse_s4" not in out
    ):
        return None, {}, False
    if _compute_causal_obj_dist_q8_loss is None:
        raise RuntimeError("compute_causal_obj_dist_q8_loss unavailable for g9a_6 arm!")
    q8_dist_eff = float(spec.q8_dist_weight) if float(cur_ldist_w) > 0.0 else 0.0
    l_q8, q8_m = _compute_causal_obj_dist_q8_loss(
        out["q8_bias_s4"],
        out["q8_bg_lse_s4"],
        target_masks,
        distractor_mask=distractor_mask,
        valid_frame_mask=valid_frame_mask,
        ignore_pixel_mask=ignore_pixel_mask,
        aux_weight=float(spec.q8_aux_weight),
        dist_weight=q8_dist_eff,
        return_metrics=bool(return_metrics),
    )
    return l_q8, dict(q8_m or {}), True


def _extract_g9a6_learned_scalars(raw_model: nn.Module) -> dict[str, Any] | None:
    """Snapshot learned `g9a_6` (`GDN2-Freeze`, `SAMURAIMotionGate`, `CausalObjDistQ8Triton`) scalars before eval."""
    mid_orig = getattr(raw_model.mid_corr_block, "_orig_mod", raw_model.mid_corr_block)
    scalars: dict[str, Any] = {}
    if _OcclusionGDN2FreezeGate is not None and isinstance(
        getattr(mid_orig, "gdn_freeze_gate", None), _OcclusionGDN2FreezeGate
    ):
        fg = mid_orig.gdn_freeze_gate
        scalars["gdn_freeze"] = {
            "w_b": round(float(fg.w_b.detach().item()), 5),
            "b_b": round(float(fg.b_b.detach().item()), 5),
        }
    if _StrideAdaptiveSAMURAIMotionGate is not None and isinstance(
        getattr(mid_orig, "motion_gate", None), _StrideAdaptiveSAMURAIMotionGate
    ):
        mg = mid_orig.motion_gate
        scalars["stride_motion"] = {
            "a_m": round(float(torch.nn.functional.softplus(mg.raw_a_m.detach()).item()), 5),
            "b_m": round(float(torch.nn.functional.softplus(mg.raw_b_m.detach()).item()), 5),
            "c_m": round(float(mg.bias_m.detach().item()), 5),
        }
    if _CausalObjDistQ8Triton is not None and isinstance(
        getattr(mid_orig, "obj_dist_q8", None), _CausalObjDistQ8Triton
    ):
        q8m = mid_orig.obj_dist_q8
        scalars["q8_triton"] = {
            "tanh_gamma_q": round(float(torch.tanh(q8m.gamma_q.detach()).item()), 5),
            "alpha_q": round(float(q8m.alpha_q.detach().item()), 5),
        }
    return scalars or None


def build_b1_config_for_spec(spec: Gen9LossV2ArmSpec) -> B1LongStrideConfig | None:
    """Build exact validated `B1LongStrideConfig` when `spec.use_b1_longstride_aug` is True."""
    if not spec.use_b1_longstride_aug:
        return None
    return B1LongStrideConfig.for_mode(
        spec.b1_mode,
        b1_longstride_prob=float(spec.b1_longstride_prob),
        enforce_zero_self_clone=True,
        enforce_zero_temporal_stride=True,
    )


def resolve_arm_curriculum(curriculum_name: str) -> HorizonCurriculum:
    """Resolve either a shared `HORIZON_PRESETS` curriculum or a Gen 9A Stage-4 `640^2` curriculum."""
    if curriculum_name in GEN9_LOCAL_CURRICULA:
        return GEN9_LOCAL_CURRICULA[curriculum_name]
    if curriculum_name in HORIZON_PRESETS:
        return HORIZON_PRESETS[curriculum_name]
    raise KeyError(f"Unknown curriculum {curriculum_name!r}")


def validate_arm_curriculum_with_schedule(
    curriculum: HorizonCurriculum,
    sched: ScheduleConfig,
) -> None:
    """Validate ProgRes safety guards for both `512^2` curricula and Stage-4 `640^2` polish curricula."""
    max_sz = int(curriculum.stages[-1].img_size)
    if max_sz <= 512:
        curriculum.validate_with_schedule(sched)
        return
    # For Stage-4 high-res polish (e.g., 256:0.10, 384:0.25, 512:0.50, 640:0.15):
    # Guard #1: 256^2 bootstrap <= 0.25; Guard #2: >=512^2 starts <= 0.50 so cosWSD retains full-LR 512^2!
    first_512_p = 1.0
    for st, lo, _hi in curriculum.stage_boundaries():
        if int(st.img_size) >= 512:
            first_512_p = float(lo)
            break
    if sched.wsd_decay_type == "cosine" and sched.wsd_decay_frac >= 0.30:
        if first_512_p > 0.50 + 1e-6:
            raise ValueError(
                f"Curriculum {curriculum.name!r} enters >=512^2 at progress={first_512_p:.2f} > 0.50 "
                f"under {sched.name}!"
            )
    for st in curriculum.stages:
        if int(st.img_size) <= 256 and float(st.frac) > 0.25 + 1e-6:
            raise ValueError(
                f"Guard #1 violated: 256^2 bootstrap frac={st.frac:.2f} > 0.25 risks SA-V degradation!"
            )


def compute_occ_brier_loss(
    occ_logits: torch.Tensor | None,
    target_masks: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 `OccHead-v2` Brier calibration loss (`(sigmoid(occ_sub) - y_vis)^2`) on `t = 1..T-1`.

    Matches `second_opt.vos.metrics.VOSLoss` (`metrics.py:3032-3186`) bit-for-bit on `gt_vis_prop`,
    `valid_frame_mask`, `ignore_pixel_mask` (`True` = ignored pixel), and `sample_weights` masking,
    with zero D2H syncs and zero `0/0` NaNs when all frames are invalid.
    """
    dev = target_masks.device
    if occ_logits is None:
        return torch.zeros((), device=dev, dtype=torch.float32)

    t_in = target_masks
    if t_in.ndim == 4:
        t_in = t_in.unsqueeze(2)
    bsz, t_len, _, h, w = t_in.shape
    if t_len <= 1:
        return occ_logits.float().sum() * 0.0

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        occ_l = occ_logits.float()
        if occ_l.ndim == 3:
            occ_l = occ_l[:, :, 0]
        if occ_l.shape != (bsz, t_len):
            raise ValueError(f"Expected occ_logits shape {(bsz, t_len)}, got {tuple(occ_l.shape)}")
        occ_sub = occ_l[:, 1:]

        with torch.no_grad():
            vf = (
                torch.ones((bsz, t_len), device=dev, dtype=torch.float32)
                if valid_frame_mask is None
                else valid_frame_mask.to(device=dev, dtype=torch.float32)
            )
            sw = (
                torch.ones((bsz,), device=dev, dtype=torch.float32)
                if sample_weights is None
                else sample_weights.to(device=dev, dtype=torch.float32)
            )
            targets_prop = t_in[:, 1:].float()
            if ignore_pixel_mask is None:
                fg_prop = targets_prop.sum(dim=(2, 3, 4))
            else:
                ign = ignore_pixel_mask.to(device=dev, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                if ign.shape[-2:] != (h, w):
                    ign = torch.nn.functional.interpolate(
                        ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                pv_prop = (1.0 - ign[:, 1:].clamp(0.0, 1.0)) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                fg_prop = (targets_prop * pv_prop).sum(dim=(2, 3, 4))
            gt_vis_prop = (fg_prop > 0.5).float()
            fw_occ = vf[:, 1:] * sw.view(bsz, 1)
            fw_sum_raw = fw_occ.sum()
            fw_occ_sum = fw_sum_raw.clamp(min=1.0)
            any_valid_occ = (fw_sum_raw > 0.0).float()

        p_occ = torch.sigmoid(occ_sub)
        brier = (p_occ - gt_vis_prop).square()
        return ((brier * fw_occ).sum() / fw_occ_sum) * any_valid_occ


@torch.no_grad()
def _upsample_vos_batch_gpu(batch: Any, target_hw: int) -> Any:
    """Unbiased `512^2 -> 640^2` upsampling with 1:1 parity to `eval_multiscale_512_640_tta` (`0` D2H syncs!).

    Unlike upstream `resize_vos_batch_gpu` (which uses downsample-only `mode="area" >= 0.25` +
    `adaptive_max_pool2d` and dilates 75% of edges by +1 px when `target_hw > H`), this helper:
      - Upsamples `frames` with `bilinear(align_corners=False)`.
      - Upsamples `prompt_mask` and `target_masks` with unbiased `bilinear(align_corners=False) >= 0.5`
        plus zero-sync per-frame `nearest >= 0.5` rescue for 1-px targets that would vanish.
      - Upsamples `ignore_pixel_mask` and `distractor_mask` with `nearest >= 0.5` (zero +1 px boundary bloat),
        preserving strict `distractor_mask & (target_masks > 0.5) == 0` disjointness.
    """
    from second_opt.vos.train_vos import resize_vos_batch_gpu

    th = int(target_hw)
    B, T, C, H, W = batch.frames.shape
    if H == th and W == th:
        return batch
    if th <= H and th <= W:
        return resize_vos_batch_gpu(batch, th)

    frames_out = (
        torch.nn.functional.interpolate(
            batch.frames.reshape(B * T, C, H, W).float(),
            size=(th, th),
            mode="bilinear",
            align_corners=False,
        )
        .to(dtype=batch.frames.dtype)
        .view(B, T, C, th, th)
    )

    def _upsample_binary_mask(m_4d: torch.Tensor) -> torch.Tensor:
        mf = m_4d.float()
        up_f = torch.nn.functional.interpolate(mf, size=(th, th), mode="bilinear", align_corners=False)
        keep = up_f >= 0.5
        lost = (mf.flatten(-2).sum(dim=-1) > 0.5) & (keep.flatten(-2).sum(dim=-1) < 0.5)
        nn_keep = torch.nn.functional.interpolate(mf, size=(th, th), mode="nearest") >= 0.5
        out = torch.where(lost.unsqueeze(-1).unsqueeze(-1), nn_keep, keep)
        return out.to(dtype=m_4d.dtype)

    pm_in = batch.prompt_mask
    if pm_in.ndim == 3:
        prompt_out = _upsample_binary_mask(pm_in.unsqueeze(1))[:, 0]
    else:
        prompt_out = _upsample_binary_mask(pm_in)

    masks_out = _upsample_binary_mask(batch.target_masks.reshape(B * T, 1, H, W)).view(B, T, 1, th, th)

    if batch.ignore_pixel_mask is not None:
        ign_4d = batch.ignore_pixel_mask.reshape(B * T, 1, H, W).float()
        ign_out = (
            torch.nn.functional.interpolate(ign_4d, size=(th, th), mode="nearest") >= 0.5
        ).view(B, T, 1, th, th).to(dtype=batch.ignore_pixel_mask.dtype)
    else:
        ign_out = None

    if batch.distractor_mask is not None:
        dist_4d = batch.distractor_mask.reshape(B * T, 1, H, W).float()
        dist_b = (
            torch.nn.functional.interpolate(dist_4d, size=(th, th), mode="nearest") >= 0.5
        ).view(B, T, 1, th, th)
        dist_b = dist_b & ~(masks_out > 0.5)
        dist_out = dist_b.to(dtype=batch.distractor_mask.dtype)
    else:
        dist_out = None

    return dataclass_replace(
        batch,
        frames=frames_out,
        prompt_mask=prompt_out,
        target_masks=masks_out,
        ignore_pixel_mask=ign_out,
        distractor_mask=dist_out,
    )


def _next_stage_batch_upsample_safe(
    adapter: SyntheticT16BatchAdapter,
    st: HorizonStage,
    *,
    return_metadata: bool = True,
    force_synth: bool | None = None,
) -> Any:
    """Fetch next stage batch using unbiased `_upsample_vos_batch_gpu` whenever upsampling above native batch size."""
    if not st.use_synth_t16:
        raw_b = adapter.prefetcher.next_batch()
        th = int(st.img_size)
        if th > int(raw_b.frames.shape[-2]) or th > int(raw_b.frames.shape[-1]):
            b_out = _upsample_vos_batch_gpu(raw_b, th)
        else:
            from gb300_frontier_archs.transfer_ablations.schedules import resize_batch_for_stage

            b_out = resize_batch_for_stage(raw_b, th)
        return (b_out, None) if return_metadata else b_out
    return adapter.next_stage_batch(st, return_metadata=return_metadata, force_synth=force_synth)


def compute_gen9_staged_loss_weights(
    spec: Gen9LossV2ArmSpec,
    progress: float,
    img_size: int,
) -> dict[str, float]:
    """Compute exact ProgRes-staged Gen 9A Loss v2 scalar weights at `(progress, img_size)` (`0` recompiles!)."""
    sz = int(img_size)
    ldist_w = compute_gen9_stationary_ldist_v2_weight(
        progress,
        stage1_end=spec.ldist_stage1_end,
        aug_cooldown_frac=spec.aug_cooldown_frac,
        aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
        peak_weight=spec.ldist_peak_weight,
        cooldown_floor=spec.ldist_cooldown_floor,
    )
    proto_w = float(spec.proto_loss_weight) if (spec.proto_loss_weight > 0.0 and sz >= int(spec.proto_min_img_size)) else 0.0
    flick_on = sz >= int(spec.flicker_min_img_size)
    flick_m_w = float(spec.flicker_mask_weight) if (spec.flicker_mask_weight > 0.0 and flick_on) else 0.0
    flick_o_w = float(spec.flicker_occ_weight) if (spec.flicker_occ_weight > 0.0 and flick_on) else 0.0
    return {
        "ldist_w": ldist_w,
        "proto_w": proto_w,
        "flicker_mask_w": flick_m_w,
        "flicker_occ_w": flick_o_w,
    }


def _apply_gen9_staged_loss_weights(
    criterion: VOSLossGen9V2,
    spec: Gen9LossV2ArmSpec,
    progress: float,
    img_size: int,
) -> dict[str, float]:
    """Update all 4 `VOSLossGen9V2` 0-D GPU weight buffers in-place (`0` Dynamo recompiles!)."""
    ws = compute_gen9_staged_loss_weights(spec, progress, img_size)
    criterion.set_distractor_loss_weight(ws["ldist_w"])
    criterion.set_proto_loss_weight(ws["proto_w"])
    criterion.set_flicker_mask_weight(ws["flicker_mask_w"])
    criterion.set_flicker_occ_weight(ws["flicker_occ_w"])
    return ws


def resolve_gen9_lossv2_arm_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in GEN9_LOSSV2_ALIASES:
        raise ValueError(
            f"Unknown Gen 9A Loss v2 arm {name!r}; expected one of {sorted(GEN9_LOSSV2_ALIASES)}"
        )
    return GEN9_LOSSV2_ALIASES[key]


def compute_stationary_cooldown_remain(
    progress: float,
    *,
    aug_cooldown_frac: float = 0.25,
    aug_cooldown_end_frac: float = 0.90,
) -> float:
    """Linear cooldown multiplier `1.0 -> 0.0` over `[end - frac, end]` (`0.0` stationary over `[end, 1.0]`!)."""
    p = min(1.0, max(0.0, float(progress)))
    frac = max(0.0, float(aug_cooldown_frac))
    end = min(1.0, max(0.0, float(aug_cooldown_end_frac)))
    if frac <= 0.0:
        return 0.0 if (end < 1.0 and p >= end) else 1.0
    start = max(0.0, end - frac)
    if p <= start:
        return 1.0
    if p >= end:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - (p - start) / max(1e-6, end - start))))


def compute_gen9_stationary_ldist_v2_weight(
    progress: float,
    *,
    stage1_end: float = 0.15,
    aug_cooldown_frac: float = 0.25,
    aug_cooldown_end_frac: float = 0.90,
    peak_weight: float = 0.15,
    cooldown_floor: float = 0.06,
) -> float:
    """Gen 9A `L_dist` v2 schedule synchronized with `--aug-cooldown-end-frac 0.90`:
      - Stage 1 (`[0.00, 0.15)`): `0.0` (clean 256^2 localization & recall)
      - Stages 2-3 (`[0.15, 0.65)`): `0.15` peak (`0.5 Mean + 0.5 Top-512` hard-sibling mining)
      - Cooldown ramp (`[0.65, 0.90]`): smooth cosine decay `0.15 -> 0.06` via `compute_ldist_v2_weight`
      - Final 10% BF16 CD (`[0.90, 1.00]`): **stationary `0.06`** (zero late-tail distribution drift!)
    """
    p = min(1.0, max(0.0, float(progress)))
    if p < float(stage1_end):
        return 0.0
    cd_end = min(1.0, max(float(stage1_end), float(aug_cooldown_end_frac)))
    cd_start = max(float(stage1_end), cd_end - max(0.0, float(aug_cooldown_frac)))
    if p <= cd_start:
        return float(peak_weight)
    if p >= cd_end:
        return float(cooldown_floor)
    # Remap [cd_start, cd_end] -> [0.75, 1.0] so exact cosine law comes from `compute_ldist_v2_weight`
    u = (p - cd_start) / max(1e-9, cd_end - cd_start)
    return float(
        compute_ldist_v2_weight(
            0.75 + 0.25 * u,
            stage1_end=0.15,
            cooldown_start=0.75,
            peak_weight=peak_weight,
            cooldown_floor=cooldown_floor,
        )
    )


def compute_stationary_r14_aug_params(
    curriculum: HorizonCurriculum,
    progress: float,
    *,
    base_aug: dict[str, float] = GEN8B_BASE_AUG,
    scale_jitter_prob: float = 0.25,
    aug_cooldown_frac: float = 0.25,
    aug_cooldown_end_frac: float = 0.90,
    base_empty_max_logit_weight: float = 0.30,
    empty_logit_cooldown_floor: float | None = None,
) -> dict[str, Any]:
    """Match `g8b_arm4` `HorizonCurriculum.stage_aug_params` + `R14` 1:1 while ending cooldown at `0.90` (`tsp=0.0`!)."""
    _, st = curriculum.stage_for_progress(progress)
    img_size = int(st.img_size)
    in_256 = img_size <= 256
    low_res_thresh = min(512, int(curriculum.stages[-1].img_size))
    in_low_res = img_size < low_res_thresh

    eff_tiny_zoom = 0.0 if in_low_res else float(base_aug.get("tiny_zoom_prob", 0.15))
    base_tzi = float(base_aug.get("tiny_zoom_in_prob", 0.20))
    eff_tiny_zoom_in = max(base_tzi, float(curriculum.boost_tiny_zoom_in_256)) if in_256 else base_tzi
    eff_pj_radius = int(curriculum.prompt_jitter_radius_256 if in_256 else curriculum.prompt_jitter_radius_high)

    if st.is_polish:
        base_occ = 0.05
    elif st.use_synth_t16:
        base_occ = 0.10
    else:
        base_occ = float(base_aug.get("occ_aug_prob", 0.40))
    base_cp = float(base_aug.get("copy_paste_prob", 0.25))
    base_ar = float(base_aug.get("aniso_ar_prob", 0.15))
    base_as = float(base_aug.get("anchor_swap_prob", 0.15))
    base_pj = float(base_aug.get("prompt_jitter_prob", 0.25))
    base_ppd = float(base_aug.get("prompt_part_drop_prob", 0.10))

    remain = compute_stationary_cooldown_remain(
        progress,
        aug_cooldown_frac=aug_cooldown_frac,
        aug_cooldown_end_frac=aug_cooldown_end_frac,
    )
    occ_floor = min(base_occ, float(curriculum.occ_cooldown_floor))
    cur_occ = occ_floor + (base_occ - occ_floor) * remain
    raw_emp_floor = (
        float(curriculum.empty_logit_cooldown_floor)
        if empty_logit_cooldown_floor is None
        else float(empty_logit_cooldown_floor)
    )
    emp_floor = min(float(base_empty_max_logit_weight), raw_emp_floor)
    cur_empty_w = emp_floor + (float(base_empty_max_logit_weight) - emp_floor) * remain

    return {
        "img_size": img_size,
        "t_len": int(st.t_len),
        "mbs": int(st.mbs),
        "use_synth_t16": bool(st.use_synth_t16),
        "synth_preset": str(st.synth_preset),
        "cooldown_remain": float(remain),
        "occ_aug_prob": float(cur_occ),
        "copy_paste_prob": float(base_cp * remain),
        "tiny_zoom_prob": float(eff_tiny_zoom * remain),
        "tiny_zoom_in_prob": float(eff_tiny_zoom_in * remain),
        "aniso_ar_prob": float(base_ar * remain),
        "anchor_swap_prob": float(base_as * remain),
        "temporal_stride_prob": 0.0,  # Locked tsp=0.0 per #511/#514!
        "prompt_jitter_prob": float(base_pj * remain),
        "prompt_jitter_radius": int(eff_pj_radius),
        "prompt_part_drop_prob": float(base_ppd * remain),
        "scale_jitter_prob": float(max(0.0, float(scale_jitter_prob)) * remain),
        "empty_max_logit_weight": float(cur_empty_w),
    }


# =============================================================================
# 2. `HexaPowerEMASWA` Dual-Val Adapter (Omits Duplicate `"live"` + 1-Launch Blend!)
# =============================================================================


class HexaAveragerAdapter:
    """Thin `DualAveragerTracker`-compatible wrapper around `HexaPowerEMASWA` (`ema_0.015/0.030/0.060`
    + `swa_85/90/95` + 1-launch zero-VRAM `blend_ema0.030_swa95`).

    - `active_tags()` omits `"live"` so `evaluate_full_dual_val` evaluates `"live"` strictly once.
    - `swap_in_tag(tag)` restores bit-exact live weights (`0.0` diff) and invalidates eval filter caches.
    """

    def __init__(
        self,
        hexa: HexaPowerEMASWA,
        *,
        blend_pair: tuple[str, str, float] = ("ema_0.030", "swa_95", 0.5),
    ) -> None:
        self.hexa = hexa
        self.blend_a = str(blend_pair[0])
        self.blend_b = str(blend_pair[1])
        self.blend_alpha = float(blend_pair[2])
        self.blend_tag = f"blend_{self.blend_a}_{self.blend_b}"

    def update(self, step: int, *, progress: float | None = None) -> bool:
        return bool(self.hexa.update(step, progress=progress))

    def active_tags(self) -> list[str]:
        keys = list(self.hexa.available_keys())
        if self.blend_a in keys and self.blend_b in keys:
            keys.append(self.blend_tag)
        return keys

    @contextlib.contextmanager
    def swap_in_tag(self, tag: str) -> Iterator[bool]:
        t = str(tag)
        keys = set(self.hexa.available_keys())
        if t == self.blend_tag:
            if self.blend_a not in keys or self.blend_b not in keys:
                yield False
                return
            with self.hexa.blend_eval_context(self.blend_a, self.blend_b, alpha=self.blend_alpha):
                yield True
            return
        if t not in keys:
            yield False
            return
        with self.hexa.eval_context(t):
            yield True

    def get_summary(self) -> dict[str, Any]:
        return {
            "active_tags": self.active_tags(),
            "sigmas": list(self.hexa.sigmas),
            "update_every": int(self.hexa.update_every),
            "swa_update_every": int(self.hexa.swa_update_every),
            "swa_counts": dict(self.hexa.swa_counts),
            "blend_tag": self.blend_tag,
            "blend_pair": [self.blend_a, self.blend_b, self.blend_alpha],
            "total_updates": int(self.hexa.total_updates),
            "triton_launches": int(self.hexa.triton_launches),
            "shadow_mem_mib": round(float(self.hexa.shadow_memory_bytes()) / (1024.0**2), 2),
            "pre_cooldown_contamination_cd10": self.hexa.pre_cooldown_contamination_report(0.10),
        }


# =============================================================================
# 3. Prefetcher, Native `1716a62` + `Q1-v2 Hybrid` + `S15b` Stack Builder, & Lifecycle
# =============================================================================


def _build_r14_prefetcher(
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
    use_b1_longstride_aug: bool = False,
    b1_cfg: B1LongStrideConfig | None = None,
    compile_gpu_aug: bool = False,
) -> R14VOSBatchPrefetcher:
    """Build `R14VOSBatchPrefetcher` 1:1 matched to `g8b_arm4` (+ optional `B1` online long-stride aug on Arm 7)."""
    _assert_single_rank_launch("_build_r14_prefetcher")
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
    extra_kw: dict[str, Any] = {}
    if use_b1_longstride_aug and augment:
        # Pre-seed ALL active aug keys on batch 0 so SymInt-compiled B1 aug compiles strictly once (0 recompiles!).
        base_kw = {
            k: float(v)
            for k, v in GEN8B_BASE_AUG.items()
            if k not in ("prompt_jitter_prob", "prompt_part_drop_prob")
        }
        base_kw["hard_distractor_prob"] = 0.0
        base_kw["temporal_stride_prob"] = 0.0
        extra_kw["aug_kwargs"] = base_kw
        extra_kw["prompt_jitter_prob"] = float(GEN8B_BASE_AUG.get("prompt_jitter_prob", 0.25))
        extra_kw["prompt_jitter_radius"] = 2
        extra_kw["prompt_part_drop_prob"] = float(GEN8B_BASE_AUG.get("prompt_part_drop_prob", 0.10))

    pref = R14VOSBatchPrefetcher(
        loader,
        device=device,
        dtype=torch.bfloat16,
        training=True,
        augment=bool(augment),
        n_slots=12,
        gpu_queue_depth=3,
        load_distractors=bool(load_siblings),
        compile_gpu_aug=bool(compile_gpu_aug and use_b1_longstride_aug and augment),
        occ_aug_v2=True,
        occ_max_frames=4,
        anchor_swap_monotonic=True,
        temporal_stride_prob=0.0,
        temporal_stride_v2=False,
        scale_jitter_prob=float(scale_jitter_prob),
        scale_jitter_range=scale_jitter_range,
        zoom_out_mean_pad=bool(zoom_out_mean_pad),
        **extra_kw,
    )
    if use_b1_longstride_aug and augment:
        eff_b1_cfg = b1_cfg if b1_cfg is not None else B1LongStrideConfig.for_mode("v8_clean")
        pref._b1_patch_report = patch_prefetcher_b1_aug(pref, eff_b1_cfg)  # type: ignore[attr-defined]
    else:
        pref._b1_patch_report = None  # type: ignore[attr-defined]
    return pref


def _reset_gen9_trunk_rings(raw_model: nn.Module) -> dict[str, int]:
    """Reset native `1716a62` NVFP4 MLP+QKV rings AND `S15b` FP8 SDPA rings on ProgRes transitions."""
    from second_opt.vos import nvfp4_mlp as _so_nv4m

    return {
        "native_nvfp4_rings_reset": int(_so_nv4m.reset_nvfp4_amax_rings(raw_model)),
        "s15_fp8_sdpa_rings_reset": int(reset_s15_amax_rings(raw_model)),
    }


def _apply_gen9_cooldown_bf16(raw_model: nn.Module, optimizer: Any) -> dict[str, int]:
    """Step-90% BF16 cooldown cleanly disabling MXFP8 + native NVFP4 MLP/QKV + `S15b` FP8 SDPA + OKLS flush."""
    from second_opt.vos.fp8_linear import set_fp8_enabled
    from second_opt.vos import nvfp4_mlp as _so_nv4m

    n_fp8 = int(set_fp8_enabled(raw_model, False))
    n_nv4 = int(_so_nv4m.set_nvfp4_enabled(raw_model, False))
    n_s15 = int(set_s15_fp8_sdpa_enabled(raw_model, False))
    okls_flushed = 0
    if optimizer is not None and hasattr(optimizer, "on_precision_switch"):
        optimizer.on_precision_switch()
        okls_flushed = 1
    return {
        "fp8_linears_toggled": n_fp8,
        "native_nvfp4_toggled": n_nv4,
        "s15_fp8_sdpa_toggled": n_s15,
        "okls_precision_switched": okls_flushed,
    }


def _apply_gen9_trunk_and_s14_patches(
    raw_model: nn.Module,
    *,
    spec: Gen9LossV2ArmSpec,
    fp8_enabled: bool = True,
    seed: int = 42,
    use_s16_decoder: bool | None = None,
    use_hyena_640_wave10: bool | None = None,
) -> dict[str, Any]:
    """Apply `5a85930` Gen 9A `Q1-v2 Hybrid (skipA)` + `S15b` on live `1716a62` model + lossless S14/S16 mixers."""
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear, convert_vos_trunk_to_fp8
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank
    from second_opt.vos import nvfp4_mlp as _so_nv4m, nvfp4_qkv as _so_nv4q

    actual_pattern = tuple(str(getattr(b, "kind", "")) for b in raw_model.blocks)
    if actual_pattern != spec.layer_pattern:
        raise RuntimeError(f"{spec.name}: expected layer_pattern={spec.layer_pattern}, got {actual_pattern}")

    mf_banks = [m for m in raw_model.modules() if isinstance(m, SelfBootstrappedMultiFrameBank)]
    if len(mf_banks) != 1 or not bool(getattr(mf_banks[0], "use_ptr_dist_bank", False)):
        raise RuntimeError(f"{spec.name}: expected 1 native PtrBank MFBank, got {len(mf_banks)}")
    if int(mf_banks[0].out_dim) != spec.expected_mf_out_dim:
        raise RuntimeError(f"{spec.name}: expected mf_bank.out_dim={spec.expected_mf_out_dim}, got {mf_banks[0].out_dim}")

    # 1. Pre-FP8 lossless stem/decoder (`16/16` original GroupNorm intact, `0` RMSNorm2D!)
    eff_s16 = spec.use_s16_decoder if use_s16_decoder is None else bool(use_s16_decoder)
    gn_gelu_rep = patch_fused_groupnorm_stem_decoder(raw_model)
    stem_w5_rep = patch_stem_decoder_lossless_wave5(raw_model, apply_fused_gn_gelu=False)
    s16_dec_rep = patch_gen9_decoder_2tap_ic2_fast(raw_model) if eff_s16 else None
    if eff_s16 and (
        s16_dec_rep is None
        or int(s16_dec_rep.patched_fpn_decoder) != 1
        or int(s16_dec_rep.patched_convnext_s2) < 1
    ):
        raise RuntimeError(f"{spec.name}: expected S16 decoder patch (fpn=1, convnext>=1), got {s16_dec_rep}")
    norm_counts = _count_norm_types(raw_model)
    if norm_counts["groupnorm_count"] != spec.expected_gn or norm_counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(f"GroupNorm guardrail violated on {spec.name}: {norm_counts}")

    # 2. Native `1716a62` MXFP8 (48/48) + NVFP4 MLP[0..6] + NVFP4 QKV[1..6] + CrossBlock L2
    #    + `5a85930` `patch_trunk_gen9_q1_v2(skip_kinds=("A",))` (`Q1-v2 Hybrid`) + `S15b` FP8 SDPA!
    fp8_info: dict[str, Any] = {"converted": 0, "skipped": 0}
    nv4m_info: dict[str, Any] = {}
    nv4q_info: dict[str, Any] = {}
    l2_count = 0
    gen9_q1v2_info: dict[str, Any] = {}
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
        _so_nv4m.seed_nvfp4_sr_rank(0, int(seed))
        nv4m_info = dict(
            _so_nv4m.enable_nvfp4_mlp(
                raw_model,
                min_m=int(spec.nvfp4_min_m),
                skip_last_n_blocks=1,
            )
        )
        nv4q_info = dict(
            _so_nv4q.enable_nvfp4_qkv(
                raw_model,
                min_m=int(spec.nvfp4_min_m),
                skip_first_n_blocks=1,
                skip_last_n_blocks=1,
            )
        )
        l2_count = int(_so_nv4q.set_crossblock_l2_enabled(raw_model, True))
        gen9_q1v2_info = dict(
            patch_trunk_gen9_q1_v2(
                raw_model,
                nvfp4_min_m=int(spec.nvfp4_min_m),
                nvfp4_qkv_skip_kinds=spec.nvfp4_qkv_skip_kinds,
                use_packed_shared_qkv_fwd=False,
                use_packed_asym_kv_fwd=False,
            )
        )
        if int(nv4m_info.get("enabled", 0)) != spec.expected_nvfp4_mlps:
            raise RuntimeError(f"{spec.name}: expected {spec.expected_nvfp4_mlps} NVFP4 MLPs, got {nv4m_info}")
        if int(gen9_q1v2_info.get("blocks_patched", 0)) != spec.n_layers:
            raise RuntimeError(f"{spec.name}: expected {spec.n_layers} Gen9 Q1-v2 blocks, got {gen9_q1v2_info}")

    s15_info = dict(
        patch_fa3d_fused_fp8_sdpa(
            raw_model,
            static_train_ls=S15_STATIC_TRAIN_LS,
            static_kv_ls=S15_STATIC_KV_LS,
        )
    )
    if int(s15_info.get("patched", 0)) != spec.expected_a:
        raise RuntimeError(f"{spec.name}: expected {spec.expected_a} S15b FA3D blocks, got {s15_info}")

    # 3. Post-FP8 lossless correlation (`PtrBank-W8 -> Q2(patch_mf_bank=True)`);
    #    Note: live `1716a62` `second_opt` ALREADY runs native `Hyena-Q3` & `GDN2-W6` with `wo_fn` support!
    #    For Stage-4 640^2 (`arm5`), also apply Wave-10 `patch_hyena_640_wave10` (fixes gridZ>65,535 + 1.92x RFFT-Toeplitz!).
    eff_hyena_640 = spec.use_hyena_640_wave10 if use_hyena_640_wave10 is None else bool(use_hyena_640_wave10)
    corr_hyena_info = patch_corr_hyena_fast(raw_model, enable_hyena_fused_dw1d_gate=False)
    hyena_640_rep = patch_hyena_640_wave10(raw_model) if eff_hyena_640 else None
    if eff_hyena_640 and (
        hyena_640_rep is None or int(hyena_640_rep.patched_modules) != int(spec.expected_h)
    ):
        raise RuntimeError(
            f"{spec.name}: expected {spec.expected_h} Hyena-640 Wave-10 modules patched, got {hyena_640_rep}"
        )
    ptr_w8_rep = patch_ptr_distractor_mfbank_wave8(raw_model, attach_if_disabled=False)
    if ptr_w8_rep.patched_native_ptr_banks != 1 or ptr_w8_rep.added_params != 0:
        raise RuntimeError(f"{spec.name}: expected 1 native PtrBank w/ 0 added params, got {ptr_w8_rep}")

    q2_rep = patch_mfbank_corr_q2_wave7(
        raw_model,
        patch_mf_bank=True,
        compile_corr_in=False,
        compile_mid_corr=False,
    )
    if q2_rep.patched_mf_bank != 1:
        raise RuntimeError(f"{spec.name}: expected Q2 patched_mf_bank=1, got {q2_rep}")

    # Optional Gen 9B `S17` Pure-Lossless (`5f39943`) -> `S18` Pure-Lossless (`2a665dc`, strictly AFTER `corr_hyena_fast`, `Q2`, & `S17`!)
    # -> `79a303c` Blackwell Gluon v2 (strictly AFTER `S17` so `512^2` uses Gluon `tcgen05` & `640^2` delegates to `S17`!)
    s17_rep = None
    if spec.use_s17_pure_lossless:
        s17_rep = patch_s17_stem_gdn2_640_fast(
            raw_model,
            enable_gn_gelu_s17=True,
            enable_hyena_640_s17=True,
        )
        if (
            int(s17_rep.patched_groupnorms) != int(spec.expected_gn)
            or (int(s17_rep.patched_conv_gn_act) + int(s17_rep.patched_convnext_gn)) != int(spec.expected_gn)
            or int(s17_rep.patched_hyena_640) != int(spec.expected_h)
        ):
            raise RuntimeError(f"{spec.name}: unexpected S17 patch counts: {s17_rep}")
        norm_counts_post = _count_norm_types(raw_model)
        if norm_counts_post["groupnorm_count"] != spec.expected_gn or norm_counts_post["rmsnorm2d_count"] != 0:
            raise RuntimeError(f"GroupNorm guardrail violated after S17 on {spec.name}: {norm_counts_post}")

    s18_rep = None
    s18_installed = False
    try:
        if spec.use_s18_pure_lossless:
            s18_rep = patch_s18_corr_loss_640_fast(
                raw_model,
                patch_hyena_q3_pre_fft=True,
                patch_anchor_bwd_warp=True,
                patch_anchor_cv=True,
            )
            s18_installed = True
            if (
                int(s18_rep.patched_hyena_q3_pre_fft) != 1
                or int(s18_rep.eligible_hyena_modules) != int(spec.expected_h)
                or int(s18_rep.patched_anchor_bwd_warp) != 1
                or int(s18_rep.patched_anchor_cv) != 2
            ):
                raise RuntimeError(f"{spec.name}: unexpected S18 patch counts: {s18_rep}")

        gluon_sm103_info: dict[str, int] | None = None
        if spec.use_gluon_sm103:
            gluon_sm103_info = dict(
                patch_trunk_gluon_sm103(
                    raw_model,
                    enable_nvfp4_gluon=True,
                    enable_hyena_fft64_gluon=True,
                )
            )
            if (
                int(gluon_sm103_info.get("blocks_patched", 0)) != int(spec.n_layers)
                or int(gluon_sm103_info.get("hyena_patched", 0)) != int(spec.expected_h)
            ):
                raise RuntimeError(
                    f"{spec.name}: expected Gluon sm_103 blocks={spec.n_layers}, hyena={spec.expected_h}, got {gluon_sm103_info}"
                )

        # Guardrail verification
        n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
        n_native_h = sum(1 for b in raw_model.blocks if getattr(b, "kind", "") == "H")
        n_native_g = sum(1 for b in raw_model.blocks if getattr(b, "kind", "") == "G")
        if n_native_g != spec.expected_g:
            raise RuntimeError(f"{spec.name}: expected {spec.expected_g} native GDN2-W6 blocks, got {n_native_g}")
        if n_native_h != spec.expected_h:
            raise RuntimeError(f"{spec.name}: expected {spec.expected_h} native Hyena-Q3 blocks, got {n_native_h}")
        if n_trunk_cg != 0:
            raise RuntimeError(f"{spec.name}: expected 0 trunk CUDAGraph wrappers, got {n_trunk_cg}")

        if fp8_enabled:
            for bi, blk in enumerate(raw_model.blocks):
                if getattr(blk, "kind", "") == "A":
                    mx = blk.mixer
                    if not isinstance(getattr(mx, "wk", None), FP8Linear) or not isinstance(
                        getattr(mx, "wv", None), FP8Linear
                    ):
                        raise RuntimeError(f"{spec.name}: block[{bi}] AsymKV wk/wv must stay strictly MXFP8 FP8Linear")
                    if "A" in spec.nvfp4_qkv_skip_kinds:
                        # Verify Q1-v2 Hybrid skipA gate rejects NVFP4 Q on A blocks!
                        if getattr(blk, "_gen9_nvfp4_qkv_skip_kinds", ()) != spec.nvfp4_qkv_skip_kinds:
                            raise RuntimeError(f"{spec.name}: block[{bi}] missing Q1-v2 skipA gate!")
    except BaseException:
        if s18_installed:
            unpatch_s18_corr_loss_640_fast(raw_model, restore_module_hooks=True)
        raise

    return {
        "trunk_mode": "gen9_q1_v2_hybrid_skipA_s15b",
        "nvfp4_qkv_skip_kinds": list(spec.nvfp4_qkv_skip_kinds),
        "layer_pattern": list(actual_pattern),
        "norm_counts": norm_counts,
        "fp8_info": fp8_info,
        "native_nvfp4_mlp": nv4m_info,
        "native_nvfp4_qkv": nv4q_info,
        "crossblock_l2_enabled": l2_count,
        "gen9_q1_v2": gen9_q1v2_info,
        "s15b_fp8_sdpa": s15_info,
        "fused_gn_gelu": _to_jsonable(gn_gelu_rep),
        "stem_decoder_wave5": _to_jsonable(stem_w5_rep),
        "use_s16_decoder": bool(eff_s16),
        "gen9_decoder_2tap_ic2_fast": _to_jsonable(s16_dec_rep),
        "use_s17_pure_lossless": bool(spec.use_s17_pure_lossless),
        "s17_stem_gdn2_640_fast": _to_jsonable(s17_rep),
        "use_s18_pure_lossless": bool(spec.use_s18_pure_lossless),
        "s18_corr_loss_640_fast": _to_jsonable(s18_rep),
        "use_hyena_640_wave10": bool(eff_hyena_640),
        "hyena_640_wave10": _to_jsonable(hyena_640_rep),
        "use_gluon_sm103": bool(spec.use_gluon_sm103),
        "gluon_sm103": gluon_sm103_info,
        "native_gdn2_w6_blocks": n_native_g,
        "native_hyena_q3_blocks": n_native_h,
        "corr_hyena_fast": dict(corr_hyena_info),
        "ptr_distractor_mfbank_wave8": _to_jsonable(ptr_w8_rep),
        "mf_bank_out_dim": int(mf_banks[0].out_dim),
        "mfbank_corr_q2_wave7": {
            "patched_mf_bank": int(q2_rep.patched_mf_bank),
            "patched_adj_corr": int(q2_rep.patched_adj_corr),
            "patched_anchor_cv": int(q2_rep.patched_anchor_cv),
            "patched_mid_corr_v3": int(q2_rep.patched_mid_corr_v3),
            "patched_mid_corr_v2": int(q2_rep.patched_mid_corr_v2),
        },
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
    }


def build_gen9_lossv2_stack(
    arm_name: str = G9_LOSSV2_ARM1,
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
    use_s16_decoder: bool | None = None,
    use_g9_s3_okls: bool | None = None,
) -> dict[str, Any]:
    """Build complete DDP-native Gen 9A Loss v2 + `HexaPowerEMASWA` + `Q1-v2 Hybrid` stack (+ optional `S16`/`G9-S3`/`Hyena-640`/`Brier`)."""
    _assert_single_rank_launch("build_gen9_lossv2_stack")
    arm = resolve_gen9_lossv2_arm_name(arm_name)
    spec = GEN9_LOSSV2_SPECS[arm]
    rollback_refs: dict[str, Any] = {"raw_model": None, "optimizer": None, "zclip": None}
    try:
        return _build_gen9_lossv2_stack_impl(
            arm,
            spec=spec,
            total_steps=total_steps,
            device=device,
            seed=seed,
            fp8_enabled=fp8_enabled,
            compile_regions=compile_regions,
            use_s16_decoder=use_s16_decoder,
            use_g9_s3_okls=use_g9_s3_okls,
            rollback_refs=rollback_refs,
        )
    except BaseException:
        _teardown_s18_and_opt_wave6(
            spec,
            rollback_refs.get("raw_model"),
            rollback_refs.get("optimizer"),
            rollback_refs.get("zclip"),
        )
        raise


def _build_gen9_lossv2_stack_impl(
    arm: str,
    *,
    spec: Gen9LossV2ArmSpec,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
    use_s16_decoder: bool | None = None,
    use_g9_s3_okls: bool | None = None,
    rollback_refs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    eff_s16 = spec.use_s16_decoder if use_s16_decoder is None else bool(use_s16_decoder)
    eff_g9_s3 = spec.use_g9_s3_okls if use_g9_s3_okls is None else bool(use_g9_s3_okls)
    dev = torch.device(device)

    curriculum: HorizonCurriculum = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(curriculum, sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native `1716a62` model (`img_size=640` on Arms 5/9/10; optional `model_kwargs` on 2-Tap+PtrBank Arm 11b!)
    raw_model = build_vos_model(
        spec.preset,
        t_len=8,
        img_size=int(spec.init_img_size),
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
        **dict(spec.model_kwargs),
    ).to(dev)

    # 1b. Optional Gen 9A `g9a_6` Complete Pillar (`CausalObjDistQ8Triton` + `GDN2` Layer-5 Freeze +
    #     `StrideAdaptiveSAMURAIMotionGate`) attached BEFORE partition & trunk patches (zero Phase-1 NorMuon leaks!)
    g9a6_patch_rep: dict[str, Any] | None = None
    g9a6_routing_audit: dict[str, int] | None = None
    if spec.use_g9a6_pillar:
        if _patch_g9a6_complete_pillar is None:
            raise RuntimeError(f"{arm}: patch_g9a6_complete_pillar unavailable!")
        g9a6_patch_rep = _patch_g9a6_complete_pillar(
            raw_model,
            enable_q8_triton=bool(spec.g9a6_enable_q8_triton),
            enable_gdn_freeze=bool(spec.g9a6_enable_gdn_freeze),
            enable_stride_motion=bool(spec.g9a6_enable_stride_motion),
        )
        g9a6_routing_audit = _audit_g9a6_phase1_normuon_zero_leaks(raw_model)

    # 2. Apply Gen 9A `Q1-v2 Hybrid` + `S15b` + lossless S14/S16 mixers (+ Wave-10 Hyena-640 on Arm 5)
    patch_info = _apply_gen9_trunk_and_s14_patches(
        raw_model,
        spec=spec,
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
        use_s16_decoder=eff_s16,
        use_hyena_640_wave10=bool(spec.use_hyena_640_wave10),
    )
    if rollback_refs is not None:
        rollback_refs["raw_model"] = raw_model
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # 2b. Re-install composed `S16 + Q8` decoder forward & `Q2 + StrideAdaptiveSAMURAIMotionGate` mid_corr forward!
    if spec.use_g9a6_pillar:
        if _reinstall_g9a6_s16_q8_decoder_forward is None or _reinstall_g9a6_mid_corr_forward is None:
            raise RuntimeError(f"{arm}: g9a_6 forward reinstall helpers unavailable!")
        s16_q8_ok = _reinstall_g9a6_s16_q8_decoder_forward(raw_model) if spec.g9a6_enable_q8_triton else True
        q2_mid_ok = _reinstall_g9a6_mid_corr_forward(raw_model) if spec.g9a6_enable_stride_motion else True
        if not s16_q8_ok or not q2_mid_ok:
            raise RuntimeError(
                f"{arm}: failed to compose S16+Q8/Q2+Motion forwards: s16_q8={s16_q8_ok}, q2_mid={q2_mid_ok}"
            )

    # 3. Partition + Compliance Audit + ShardingPlan + channels_last + PS4x-W8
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
    expected_ps4x = 1 if spec.expect_ps4x else 0
    if ps4x_w8_rep.patched_ps4x_modules != expected_ps4x:
        raise RuntimeError(
            f"{arm}: expected {expected_ps4x} ps4x_sobel_wave8 patched module(s), got {ps4x_w8_rep}"
        )
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 4. Exact Horizon-Law `hyb_norokls_normuon_v3` optimizer (static on Arms 1-8; exact `#798` dynamic on `arm8_600s`)
    resolved_hp = resolve_arm_opt_hparams(spec, total_steps)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(resolved_hp["mlp_lr"]),
        "mlp_wd": float(resolved_hp["mlp_wd"]),
        "mlp_ns_precond": "aol",
        "aux_conv_lr": float(resolved_hp["aux_conv_lr"]),
        "aux_conv_wd": float(resolved_hp["aux_conv_wd"]),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
    }
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(resolved_hp["lr"]),
        aux_lr=float(resolved_hp["aux_lr"]),
        weight_decay=float(resolved_hp["attn_wd"]),
        embed_weight_decay=float(resolved_hp["embed_wd"]),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    opt_hyperparams = inspect_optimizer_hyperparams(optimizer)

    # 5. S14 Optimizer Stack (`unified_aux_conv + M3 + OptW2 + OptW3 + OptW4 + FusedGPUZClip`)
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
    g9_s3_rep = (
        patch_okls_g9_s3_staggered_refresh(
            optimizer,
            max_chunks=8,
            refresh_freq=32,
            split_pole_streams=False,
            schur_min_block=256,
        )
        if eff_g9_s3
        else None
    )
    if eff_g9_s3 and (g9_s3_rep is None or int(g9_s3_rep.patched_count) < 1):
        raise RuntimeError(f"{arm}: expected >=1 G9-S3 OKLS optimizer patched, got {g9_s3_rep}")

    zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
    attach_clip_scale_to_optimizer(optimizer, zclip)
    if rollback_refs is not None:
        rollback_refs["optimizer"] = optimizer
        rollback_refs["zclip"] = zclip

    opt_w6_rep = None
    if spec.use_opt_wave6:
        try:
            opt_w6_rep = patch_opt_wave6_fused_step(
                optimizer,
                zclip=zclip,
                enable_fast_zclip=True,
                enable_fast_rings_cadamw=True,
                enable_tma_poles=(dev.type == "cuda"),
                enable_trtri_refresh=(dev.type == "cuda"),
                enable_hybrid_overlap=(dev.type == "cuda"),
            )
            if not bool(opt_w6_rep.zclip_patched) or len(opt_w6_rep.okls_targets) < 1:
                raise RuntimeError(f"{arm}: unexpected Opt Wave-6 patch report: {opt_w6_rep}")
            if dev.type == "cuda" and (int(opt_w6_rep.cadamw_upgraded) < 1 or not bool(opt_w6_rep.hybrid_overlap_patched)):
                raise RuntimeError(f"{arm}: expected CUDA Opt Wave-6 CAdamW+HybridOverlap active, got {opt_w6_rep}")
        except Exception:
            _teardown_s18_and_opt_wave6(spec, raw_model, optimizer, zclip)
            raise

    # 6. Gen 9A `VOSLossGen9V2` wrapping `VOSLossQ4` (100% pure-Triton, `0` loss CUDAGraphs!)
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
        occ_pos_weight=float(spec.occ_pos_weight),
        joint_empty_weight=0.15,
        empty_max_logit_weight=float(spec.base_empty_max_logit_weight),
        distractor_loss_weight=float(spec.ldist_peak_weight),
    )
    base_criterion.set_ohem_top_frac(0.35)
    criterion: VOSLossGen9V2 = patch_vos_loss_gen9_v2(
        base_criterion,
        device=dev,
        wrap_q4_base=True,
        use_dist_v2=True,
        distractor_loss_weight=float(spec.ldist_peak_weight),
        distractor_guard_radius=int(spec.ldist_guard_radius),
        distractor_topk=int(spec.ldist_topk),
        distractor_topk_frac=float(spec.ldist_topk_frac),
        proto_loss_weight=float(spec.proto_loss_weight),
        flicker_mask_weight=float(spec.flicker_mask_weight),
        flicker_occ_weight=float(spec.flicker_occ_weight),
    )

    # 7. Gen 9A `HexaPowerEMASWA` (`gen9_cd10`: `0.015/0.030/0.060` @ `k=2` + `swa_95/90/85` @ `k=1` + 1-launch blend!)
    # Built AFTER channels_last_1x1 + PS4x-W8 so all shadows start in exact channels_last strides!
    hexa = build_gen9_hexa_ema_swa(
        raw_model,
        preset=spec.hexa_preset,
        sharding=sharding,
        shard_ema=False,
        lazy_swa=True,
    )
    rec_blend = GEN9_EMA_PRESETS[spec.hexa_preset]["recommended_blend"]
    averagers = HexaAveragerAdapter(hexa, blend_pair=rec_blend)

    # 8. Strictly LAST: Regional Compile (`criterion=None` because VOSLossGen9V2+Q4 is pure-Triton!) + Q2 `compile_corr_in=True`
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

    g9a6_hook_info: dict[str, Any] | None = None
    if spec.use_g9a6_pillar:
        if _attach_g9a6_runtime_hooks is None:
            raise RuntimeError(f"{arm}: attach_g9a6_runtime_hooks unavailable!")
        g9a6_hook_info = _attach_g9a6_runtime_hooks(
            raw_model,
            compile_q8_mid=bool(dev.type == "cuda" and compile_regions),
        )

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {arm}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{arm}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["use_g9a6_pillar"] = bool(spec.use_g9a6_pillar)
    patch_info["g9a6_complete_pillar"] = _to_jsonable(g9a6_patch_rep)
    patch_info["g9a6_routing_audit"] = _to_jsonable(g9a6_routing_audit)
    patch_info["g9a6_runtime_hooks"] = _to_jsonable(g9a6_hook_info)
    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
    patch_info["vos_loss_gen9_v2"] = {
        "enabled": True,
        "wraps_q4": True,
        "use_dist_v2": bool(criterion.use_dist_v2),
        "ldist_stage1_end": float(spec.ldist_stage1_end),
        "ldist_peak_weight": float(spec.ldist_peak_weight),
        "ldist_cooldown_floor": float(spec.ldist_cooldown_floor),
        "ldist_topk": int(spec.ldist_topk),
        "ldist_topk_frac": float(spec.ldist_topk_frac),
        "proto_loss_weight": float(spec.proto_loss_weight),
        "proto_min_img_size": int(spec.proto_min_img_size),
        "flicker_mask_weight": float(spec.flicker_mask_weight),
        "flicker_occ_weight": float(spec.flicker_occ_weight),
        "flicker_min_img_size": int(spec.flicker_min_img_size),
        "occ_brier_weight": float(spec.occ_brier_weight),
        "occ_pos_weight": float(spec.occ_pos_weight),
        "base_empty_max_logit_weight": float(spec.base_empty_max_logit_weight),
        "empty_logit_cooldown_floor": spec.empty_logit_cooldown_floor,
    }
    patch_info["init_img_size"] = int(spec.init_img_size)
    patch_info["curriculum_name"] = str(spec.curriculum_name)
    patch_info["schedule_name"] = str(spec.schedule_name)
    patch_info["use_b1_longstride_aug"] = bool(spec.use_b1_longstride_aug)
    patch_info["b1_config"] = _to_jsonable(build_b1_config_for_spec(spec))
    patch_info["hexa_ema_swa"] = {
        "preset": spec.hexa_preset,
        "sigmas": list(hexa.sigmas),
        "swa_keys": list(hexa.swa_keys),
        "update_every": int(hexa.update_every),
        "blend_tag": averagers.blend_tag,
        "aug_cooldown_end_frac": float(spec.aug_cooldown_end_frac),
    }
    patch_info["optimizer_stack"] = {
        "unified_aux_conv_normuon": bool(unified_aux is not None),
        "opt_wave2": _to_jsonable(opt_w2_info),
        "opt_wave3_syrk_ns": _to_jsonable(opt_w3_info),
        "opt_wave4_okls_tma_syrk": _to_jsonable(opt_w4_info),
        "use_g9_s3_okls": bool(eff_g9_s3),
        "opt_wave5_gen9_okls": _to_jsonable(g9_s3_rep),
        "use_opt_wave6": bool(spec.use_opt_wave6),
        "opt_wave6_fused_step": _to_jsonable(opt_w6_rep),
        "fused_zclip_apply_scale": False,
    }

    occ_brier_w_buf = torch.tensor(float(spec.occ_brier_weight), device=dev, dtype=torch.float32)

    return {
        "arm": arm,
        "spec": spec,
        "preset": spec.preset,
        "model": model,
        "raw_model": raw_model,
        "criterion": criterion,
        "occ_brier_w_buf": occ_brier_w_buf,
        "optimizer": optimizer,
        "zclip": zclip,
        "averagers": averagers,
        "curriculum": curriculum,
        "schedule": sched,
        "horizon_geometry": geom,
        "compliance": compliance,
        "fp8_info": patch_info["fp8_info"],
        "norm_counts": patch_info["norm_counts"],
        "opt_hyperparams": opt_hyperparams,
        "resolved_opt_hparams": resolved_hp,
        "stack_info": patch_info,
    }


# =============================================================================
# 4. Head-to-Head Metric Extraction & Anchor Comparisons (`g8b_arm4` & `g9_arm1`)
# =============================================================================


def _extract_focus_metrics(res: dict[str, Any]) -> dict[str, Any]:
    """Extract unified Primary / Custom / `T=16` / Distractor-domain metrics from either Eval-v2 or Eval-v3 result JSON."""
    out: dict[str, Any] = {}
    dv = res.get("dual_val") or {}
    if dv:
        out["dual_val_headline"] = dict(dv.get("headline") or {})
        ws = dv.get("weight_sets") or {}
        if "live" in ws:
            live_pri_raw = float((ws["live"].get("primary") or {}).get("raw_JF", 0.0))
            shadow_pri_raw = {
                k: float((v.get("primary") or {}).get("raw_JF", 0.0))
                for k, v in ws.items()
                if k != "live"
            }
            if shadow_pri_raw:
                best_sh_tag, best_sh_val = max(shadow_pri_raw.items(), key=lambda kv: kv[1])
                n_beat = sum(1 for v in shadow_pri_raw.values() if v > live_pri_raw)
                out["shadow_vs_live_pri_raw"] = {
                    "live_pri_raw": round(live_pri_raw, 6),
                    "best_shadow_tag": best_sh_tag,
                    "best_shadow_pri_raw": round(best_sh_val, 6),
                    "delta_pp": round((best_sh_val - live_pri_raw) * 100.0, 4),
                    "shadows_beating_live": f"{n_beat}/{len(shadow_pri_raw)}",
                }

    # Support BOTH `eval_v3` (which contains `legacy_heads`, `eval_v2_heads`, AND `eval_v3_heads`)
    # and legacy `composed_and_tta` (`g8b_arm4` schema)!
    ev3 = res.get("eval_v3")
    cat = res.get("composed_and_tta")
    if ev3:
        pri = ev3.get("primary") or {}
        cust = ev3.get("custom") or {}
        pri_leg = (pri.get("legacy_heads") or {}).get("composed_s2l_rz_hmm_bayes") or {}
        pri_v2 = (pri.get("eval_v2_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {}
        cust_leg = (cust.get("legacy_heads") or {}).get("composed_s2l_rz_hmm_bayes") or {}
        cust_v2 = (cust.get("eval_v2_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {}
        pri_v3h = pri.get("eval_v3_heads") or {}
        cust_v3h = cust.get("eval_v3_heads") or {}
        out["eval_v3_pri"] = {
            k: round(float(v.get("jf", 0.0)), 6) for k, v in pri_v3h.items() if isinstance(v, dict)
        }
        out["eval_v3_cust_ms640"] = {
            "macro26": round(float((cust_v3h.get("eval_v3_ms640_tta_full_hmm_bayes") or {}).get("jf", 0.0)), 6),
            "m24": round(float((cust_v3h.get("eval_v3_ms640_tta_full_hmm_bayes") or {}).get("m24_no_aot_fred_jf", 0.0)), 6),
            "m23": round(float((cust_v3h.get("eval_v3_ms640_tta_full_hmm_bayes") or {}).get("m23_multiclip_jf", 0.0)), 6),
            "micro": round(float((cust_v3h.get("eval_v3_ms640_tta_full_hmm_bayes") or {}).get("micro_jf", 0.0)), 6),
        }
    elif cat:
        pri = cat.get("primary") or {}
        cust = cat.get("custom") or {}
        pri_leg = (pri.get("legacy_heads") or {}).get("composed_s2l_rz_hmm_bayes") or {}
        pri_v2 = (pri.get("tta_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {}
        cust_leg = (cust.get("legacy_heads") or {}).get("composed_s2l_rz_hmm_bayes") or {}
        cust_v2 = (cust.get("tta_heads") or {}).get("tta_hflip_full_composed_s2l_rz_hmm_bayes") or {}
    else:
        pri_leg = pri_v2 = cust_leg = cust_v2 = {}

    if pri_leg or pri_v2:
        out["pri_composed_legacy"] = round(float(pri_leg.get("jf", 0.0)), 6)
        out["pri_composed_tta_full"] = round(float(pri_v2.get("jf", 0.0)), 6)
        out["pri_per_dataset_legacy"] = dict(pri_leg.get("per_dataset_jf") or {})
        out["pri_per_dataset_tta_full"] = dict(pri_v2.get("per_dataset_jf") or {})
    if cust_leg or cust_v2:
        out["cust_composed_legacy"] = {
            "macro26": round(float(cust_leg.get("jf", 0.0)), 6),
            "m24": round(float(cust_leg.get("m24_no_aot_fred_jf", 0.0)), 6),
            "m23": round(float(cust_leg.get("m23_multiclip_jf", 0.0)), 6),
            "micro": round(float(cust_leg.get("micro_jf", 0.0)), 6),
        }
        out["cust_composed_tta_full"] = {
            "macro26": round(float(cust_v2.get("jf", 0.0)), 6),
            "m24": round(float(cust_v2.get("m24_no_aot_fred_jf", 0.0)), 6),
            "m23": round(float(cust_v2.get("m23_multiclip_jf", 0.0)), 6),
            "micro": round(float(cust_v2.get("micro_jf", 0.0)), 6),
        }
        cfull_pds = cust_v2.get("per_dataset_jf") or {}
        out["cust_focus_tta_full"] = {
            k: round(float(cfull_pds[k]), 6) for k in DISTRACTOR_FOCUS_DOMAINS if k in cfull_pds
        }

    def _opt_round_float(val: Any) -> float | None:
        return None if val is None else round(float(val), 6)

    t16 = res.get("t16_eval") or res.get("long_horizon_t16_eval") or {}
    if "live" in t16:
        lv = t16["live"]
        out["t16_live_std"] = {
            "raw_JF": round(float(lv.get("raw_JF", 0.0)), 6),
            "occ50_JF": round(float(lv.get("occ50_JF", 0.0)), 6),
            "hmm_JF": round(float(lv.get("hmm_bayes_best_JF", 0.0)), 6),
            "occ_acc": round(float(lv.get("occ_acc", 0.0)), 6),
            "reappear_J": _opt_round_float(lv.get("hmm_bayes_best_reappear_J")),
            "raw_temporal_drift": round(float(lv.get("raw_temporal_drift", 0.0)), 6),
        }
    t16_tta = res.get("t16_tta_eval") or {}
    if t16_tta:
        best_k = max(t16_tta.keys(), key=lambda k: float((t16_tta[k] or {}).get("hmm_bayes_best_JF", -1.0)))
        lt = t16_tta[best_k]
        out["t16_tta"] = {
            "tag": best_k,
            "raw_JF": round(float(lt.get("raw_JF", 0.0)), 6),
            "occ50_JF": round(float(lt.get("occ50_JF", 0.0)), 6),
            "hmm_JF": round(float(lt.get("hmm_bayes_best_JF", 0.0)), 6),
            "occ_acc": round(float(lt.get("occ_acc", 0.0)), 6),
            "reappear_J": _opt_round_float(lt.get("hmm_bayes_best_reappear_J")),
            "raw_temporal_drift": round(float(lt.get("raw_temporal_drift", 0.0)), 6),
        }
    b43 = res.get("eval_v3_b43") or {}
    if b43:
        p512 = b43.get("primary_512") or {}
        p640 = b43.get("primary_ms640") or {}
        c640 = b43.get("custom_ms640") or {}
        c640_hmm = c640.get("eval_v3_b43_hmm_v2") or {}
        out["eval_v3_b43"] = {
            "primary_512_jf": round(float(p512.get("eval_v3_b43_hmm_v2_jf", 0.0)), 6),
            "primary_ms640_jf": round(float(p640.get("eval_v3_b43_hmm_v2_jf", 0.0)), 6),
            "custom_ms640_m26": round(float(c640.get("eval_v3_b43_hmm_v2_jf", 0.0)), 6),
            "custom_ms640_m24": round(float(c640_hmm.get("m24_no_aot_fred_jf", 0.0)), 6),
            "custom_ms640_m23": round(float(c640_hmm.get("m23_multiclip_jf", 0.0)), 6),
        }
    v35 = res.get("eval_v35_t16") or {}
    v35_arms = ((v35.get("primary") or {}).get("arms")) or {}
    if v35_arms:
        out["eval_v35_t16"] = {
            "arm1_jf": round(float((v35_arms.get("arm1_baseline_t16_tta_hmm") or {}).get("jf", 0.0)), 6),
            "arm2_jf": round(float((v35_arms.get("arm2_t16_e2a_b42_b43") or {}).get("jf", 0.0)), 6),
            "arm3_jf": round(float((v35_arms.get("arm3_t8win_e2a_b42_b43") or {}).get("jf", 0.0)), 6),
            "arm2_reappear_J": _opt_round_float((v35_arms.get("arm2_t16_e2a_b42_b43") or {}).get("reappear_J")),
            "arm3_reappear_J": _opt_round_float((v35_arms.get("arm3_t8win_e2a_b42_b43") or {}).get("reappear_J")),
        }
    return out


def build_comparison_vs_anchor(
    result: dict[str, Any],
    anchor_json_path: str | Path,
) -> dict[str, Any] | None:
    """Compute exact numeric deltas against a frozen anchor JSON (`g8b_arm4` or `g9_arm1`)."""
    p = Path(anchor_json_path)
    if not p.exists():
        return None
    ref = json.loads(p.read_text(encoding="utf-8"))
    cur_f = _extract_focus_metrics(result)
    ref_f = _extract_focus_metrics(ref)
    anchor_name = str(ref.get("arm", p.stem))

    def _d(cur_v: float | None, ref_v: float | None, *, scale: float = 1.0) -> dict[str, float] | None:
        if cur_v is None or ref_v is None:
            return None
        return {
            "current": round(float(cur_v) * scale, 4),
            "anchor": round(float(ref_v) * scale, 4),
            "delta": round((float(cur_v) - float(ref_v)) * scale, 4),
        }

    cur_ms = result.get("stage_median_step_ms") or result.get("stage_median_ms") or {}
    ref_ms = ref.get("stage_median_step_ms") or ref.get("stage_median_ms") or {}
    out: dict[str, Any] = {
        "anchor_file": str(p),
        "anchor_arm": anchor_name,
        "total_steps": _d(result.get("total_steps"), ref.get("total_steps")),
        "peak_vram_gib": _d(result.get("peak_vram_gib"), ref.get("peak_vram_gib")),
        "stage_256_T8_ms": _d(cur_ms.get("256_T8"), ref_ms.get("256_T8")),
        "stage_384_T8_ms": _d(cur_ms.get("384_T8"), ref_ms.get("384_T8")),
        "stage_512_T8_ms": _d(cur_ms.get("512_T8"), ref_ms.get("512_T8")),
        "stage_512_T16_ms": _d(cur_ms.get("512_T16"), ref_ms.get("512_T16")),
        "stage_640_T8_ms": _d(cur_ms.get("640_T8"), ref_ms.get("640_T8")),
        "pri_dual_val_hmm_pp": _d(
            (cur_f.get("dual_val_headline") or {}).get("best_pri_hmm_JF"),
            (ref_f.get("dual_val_headline") or {}).get("best_pri_hmm_JF"),
            scale=100.0,
        ),
        "pri_composed_legacy_pp": _d(cur_f.get("pri_composed_legacy"), ref_f.get("pri_composed_legacy"), scale=100.0),
        "pri_composed_tta_full_pp": _d(
            cur_f.get("pri_composed_tta_full"), ref_f.get("pri_composed_tta_full"), scale=100.0
        ),
        "pri_davis_tta_full_pp": _d(
            (cur_f.get("pri_per_dataset_tta_full") or {}).get("davis2017"),
            (ref_f.get("pri_per_dataset_tta_full") or {}).get("davis2017"),
            scale=100.0,
        ),
        "pri_sav_tta_full_pp": _d(
            (cur_f.get("pri_per_dataset_tta_full") or {}).get("sav"),
            (ref_f.get("pri_per_dataset_tta_full") or {}).get("sav"),
            scale=100.0,
        ),
        "pri_lvos_tta_full_pp": _d(
            (cur_f.get("pri_per_dataset_tta_full") or {}).get("lvos_v2"),
            (ref_f.get("pri_per_dataset_tta_full") or {}).get("lvos_v2"),
            scale=100.0,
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
        "dancetrack_tta_full_pp": _d(
            (cur_f.get("cust_focus_tta_full") or {}).get("dancetrack"),
            (ref_f.get("cust_focus_tta_full") or {}).get("dancetrack"),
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
        "t16_tta_reappear_J_pp": _d(
            (cur_f.get("t16_tta") or {}).get("reappear_J"),
            (ref_f.get("t16_tta") or {}).get("reappear_J"),
            scale=100.0,
        ),
    }
    if cur_f.get("eval_v3_pri") and ref_f.get("eval_v3_pri"):
        out["eval_v3_ms640_pri_pp"] = _d(
            cur_f["eval_v3_pri"].get("eval_v3_ms640_tta_full_hmm_bayes"),
            ref_f["eval_v3_pri"].get("eval_v3_ms640_tta_full_hmm_bayes"),
            scale=100.0,
        )
        out["eval_v3_ms640_b42_pri_pp"] = _d(
            cur_f["eval_v3_pri"].get("eval_v3_ms640_tta_full_hmm_v2"),
            ref_f["eval_v3_pri"].get("eval_v3_ms640_tta_full_hmm_v2"),
            scale=100.0,
        )
        out["eval_v3_ms640_cust_m24_pp"] = _d(
            (cur_f.get("eval_v3_cust_ms640") or {}).get("m24"),
            (ref_f.get("eval_v3_cust_ms640") or {}).get("m24"),
            scale=100.0,
        )
    if cur_f.get("eval_v3_b43") and ref_f.get("eval_v3_b43"):
        out["eval_v3_b43_ms640_pri_pp"] = _d(
            cur_f["eval_v3_b43"].get("primary_ms640_jf"),
            ref_f["eval_v3_b43"].get("primary_ms640_jf"),
            scale=100.0,
        )
        out["eval_v3_b43_ms640_cust_m23_pp"] = _d(
            cur_f["eval_v3_b43"].get("custom_ms640_m23"),
            ref_f["eval_v3_b43"].get("custom_ms640_m23"),
            scale=100.0,
        )
    if cur_f.get("eval_v35_t16") and ref_f.get("eval_v35_t16"):
        out["eval_v35_t16_arm2_pp"] = _d(
            cur_f["eval_v35_t16"].get("arm2_jf"),
            ref_f["eval_v35_t16"].get("arm2_jf"),
            scale=100.0,
        )
        out["eval_v35_t16_arm3_reappear_J_pp"] = _d(
            cur_f["eval_v35_t16"].get("arm3_reappear_J"),
            ref_f["eval_v35_t16"].get("arm3_reappear_J"),
            scale=100.0,
        )
    return out


# =============================================================================
# 5. Zero-GPU Dry-Run Readiness Audit, GB300 Smoke Test, & `180s` Iso-Time Runner
# =============================================================================


def run_gen9_lossv2_dry_run_audit(
    arm_name: str = G9_LOSSV2_ARM1,
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    use_s16_decoder: bool | None = None,
    use_g9_s3_okls: bool | None = None,
) -> dict[str, Any]:
    """Zero-GPU comprehensive readiness audit of Gen 9A Loss v2 + `HexaPowerEMASWA` + `Q1-v2 Hybrid` (+ optional `S16`/`G9-S3`)."""
    from second_opt.vos.data import VOSMemmapDataset
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank, build_vos_model, partition_vos_model

    arms = (
        list(GEN9_LOSSV2_SPECS.keys())
        if str(arm_name).strip().lower() == "all"
        else [resolve_gen9_lossv2_arm_name(arm_name)]
    )

    arm_audits: dict[str, Any] = {}
    for arm in arms:
        spec = GEN9_LOSSV2_SPECS[arm]
        eff_s16 = spec.use_s16_decoder if use_s16_decoder is None else bool(use_s16_decoder)
        eff_g9_s3 = spec.use_g9_s3_okls if use_g9_s3_okls is None else bool(use_g9_s3_okls)
        cur = resolve_arm_curriculum(spec.curriculum_name)
        sched = SCHEDULE_PRESETS[spec.schedule_name]
        validate_arm_curriculum_with_schedule(cur, sched)
        geom = cur.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

        with torch.device("meta"):
            m = build_vos_model(
                spec.preset,
                t_len=8,
                img_size=int(spec.init_img_size),
                hyena_backend="pytorch",
                grad_checkpoint=False,
                **dict(spec.model_kwargs),
            )
        expected_l_hw = int(spec.init_img_size) // 16
        hyena_lcaches = [
            tuple(int(x) for x in b.mixer.kernel_gen.l_cache)
            for b in m.blocks
            if getattr(b, "kind", "") == "H"
        ]
        assert hyena_lcaches == [(1, expected_l_hw, expected_l_hw)] * spec.expected_h, (
            f"{arm}: expected Hyena l_cache=(1,{expected_l_hw},{expected_l_hw}), got {hyena_lcaches}"
        )

        g9a6_meta_rep = None
        g9a6_routing_meta = None
        if spec.use_g9a6_pillar:
            assert _patch_g9a6_complete_pillar is not None
            assert _reinstall_g9a6_s16_q8_decoder_forward is not None
            assert _reinstall_g9a6_mid_corr_forward is not None
            assert _unpatch_g9a6_runtime_hooks is not None
            g9a6_meta_rep = _patch_g9a6_complete_pillar(
                m,
                enable_q8_triton=bool(spec.g9a6_enable_q8_triton),
                enable_gdn_freeze=bool(spec.g9a6_enable_gdn_freeze),
                enable_stride_motion=bool(spec.g9a6_enable_stride_motion),
            )
            g9a6_routing_meta = _audit_g9a6_phase1_normuon_zero_leaks(m)

        pre_ids = [id(p) for p in m.parameters()]
        try:
            p_info = _apply_gen9_trunk_and_s14_patches(
                m,
                spec=spec,
                fp8_enabled=True,
                seed=42,
                use_s16_decoder=eff_s16,
                use_hyena_640_wave10=bool(spec.use_hyena_640_wave10),
            )
            if spec.use_g9a6_pillar:
                assert _reinstall_g9a6_s16_q8_decoder_forward is not None
                assert _reinstall_g9a6_mid_corr_forward is not None
                assert _reinstall_g9a6_s16_q8_decoder_forward(m) is True
                assert _reinstall_g9a6_mid_corr_forward(m) is True
            part = partition_vos_model(m)
            comp = audit_model_compliance(m, part)
            ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
            post_ids = [id(p) for p in m.parameters()]
            assert post_ids == pre_ids, f"Param IDs mutated on {arm}!"

            # Clean reverse unpatch round-trip verification: Gluon sm_103 -> S18 -> S17 -> PtrBank-W8 -> Gen 9A Q1-v2 -> S16 -> Hyena-640 -> g9a_6
            if spec.use_gluon_sm103:
                un_gl = unpatch_trunk_gluon_sm103(m)
                assert un_gl["blocks_unpatched"] == spec.n_layers and un_gl["hyena_unpatched"] == spec.expected_h, (
                    f"Unexpected Gluon sm_103 unpatch counts on {arm}: {un_gl}"
                )
            if spec.use_s18_pure_lossless:
                un_s18 = unpatch_s18_corr_loss_640_fast(m, restore_module_hooks=True)
                assert un_s18 == 4, f"Expected 4 S18 hooks restored on {arm}, got {un_s18}"
            if spec.use_s17_pure_lossless:
                un_s17 = unpatch_s17_stem_gdn2_640_fast(m)
                exp_un_s17 = 2 * int(spec.expected_gn) + int(spec.expected_h)
                assert un_s17 == exp_un_s17, f"Expected {exp_un_s17} S17 hooks restored on {arm}, got {un_s17}"
            un_ptr = unpatch_ptr_distractor_mfbank_wave8(m)
            assert un_ptr == 1
            mf_m = [x for x in m.modules() if isinstance(x, SelfBootstrappedMultiFrameBank)][0]
            assert not hasattr(mf_m, "_orig_wave8_compute_ptr_dist_features")
            un_g9 = unpatch_trunk_gen9_q1_v2(m)
            assert un_g9["blocks_restored"] == spec.n_layers and un_g9["fp8_linears_restored"] == spec.expected_tier1
            if eff_s16:
                un_s16 = unpatch_gen9_decoder_2tap_ic2_fast(m)
                assert un_s16 >= 2, f"Expected >=2 S16 decoder hooks restored on {arm}, got {un_s16}"
            if spec.use_hyena_640_wave10:
                un_h640 = unpatch_hyena_640_wave10(m)
                assert un_h640 == spec.expected_h, f"Expected {spec.expected_h} Hyena-640 hooks restored, got {un_h640}"
            if spec.use_g9a6_pillar:
                assert _unpatch_g9a6_runtime_hooks is not None
                un_g9a6 = _unpatch_g9a6_runtime_hooks(m)
                assert un_g9a6 >= 1, f"Expected >=1 g9a_6 runtime hook restored on {arm}, got {un_g9a6}"
        finally:
            if spec.use_s18_pure_lossless:
                unpatch_s18_corr_loss_640_fast(m, restore_module_hooks=True)

        # Verify VOSLossGen9V2 wrapping VOSLossQ4 + double-unpatch round-trip on CPU
        c_base = VOSLoss(
            loss_version="v2",
            lovasz_weight=0.45,
            boundary_tversky_weight=0.10,
            corr_aux_weight=0.10,
            distractor_loss_weight=spec.ldist_peak_weight,
        )
        c_g9 = patch_vos_loss_gen9_v2(
            c_base,
            device="cpu",
            wrap_q4_base=True,
            use_dist_v2=True,
            distractor_loss_weight=spec.ldist_peak_weight,
            proto_loss_weight=spec.proto_loss_weight,
            flicker_mask_weight=spec.flicker_mask_weight,
            flicker_occ_weight=spec.flicker_occ_weight,
        )
        assert c_g9.use_dist_v2 is True and abs(float(c_g9.proto_loss_weight) - spec.proto_loss_weight) < 1e-8
        c_eval = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(c_g9))
        assert type(c_eval) is VOSLoss
        assert abs(float(c_eval.distractor_loss_weight) - float(spec.ldist_peak_weight)) < 1e-8

        brier_cpu_check = None
        if spec.occ_brier_weight > 0.0:
            occ_p = torch.zeros((2, 4, 1), dtype=torch.float32, requires_grad=True)
            tgt_p = torch.zeros((2, 4, 1, 8, 8), dtype=torch.float32)
            tgt_p[0, 1:, :, 2:4, 2:4] = 1.0
            bl = compute_occ_brier_loss(occ_p, tgt_p)
            bl.backward()
            assert math.isfinite(float(bl.item())) and abs(float(bl.item()) - 0.25) < 1e-6
            assert occ_p.grad is not None and torch.isfinite(occ_p.grad).all()
            assert float(occ_p.grad[:, 0].abs().max().item()) == 0.0
            brier_cpu_check = round(float(bl.item()), 6)

        b1_cpu_check = None
        if spec.use_b1_longstride_aug:
            b1_cfg = build_b1_config_for_spec(spec)
            assert b1_cfg is not None
            # Verify B1 activates ~50% clips, keeps t=0 intact, unions pasted donor into distractor_mask, & blocks eval leak!
            g_b1 = torch.Generator().manual_seed(123)
            rgb_b = torch.randint(0, 255, (16, 6, 64, 64, 3), dtype=torch.uint8)
            msk_b = torch.zeros((16, 6, 64, 64), dtype=torch.float32)
            for bi in range(16):
                y0 = 8 + (bi % 4) * 10
                x0 = 8 + (bi // 4) * 10
                msk_b[bi, :, y0 : y0 + 12, x0 : x0 + 12] = 1.0
            val_b = torch.ones((16, 6), dtype=torch.bool)
            _, m_o, _, _, d_o, dbg = gpu_vos_augment_b1(
                rgb_b,
                msk_b,
                val_b,
                training=True,
                dtype=torch.float32,
                hflip_prob=0.0,
                affine_prob=0.0,
                color_jitter_prob=0.0,
                temporal_reverse_prob=0.0,
                occ_aug_prob=0.20,
                occ_aug_v2=True,
                copy_paste_prob=0.35,
                b1_longstride_prob=float(b1_cfg.b1_longstride_prob),
                b1_occ_prob=float(b1_cfg.b1_occ_prob),
                b1_dist_paste_prob=float(b1_cfg.b1_dist_paste_prob),
                b1_paste_to_distractor=True,
                distractor_bool=None,
                return_distractor=True,
                return_b1_debug=True,
                generator=g_b1,
            )
            b1_frac = float(dbg["do_b1"].float().mean().item())
            t0_intact = bool(torch.equal(m_o[:, 0, 0], msk_b[:, 0]))
            dist_union_px = int((d_o > 0.5).sum().item()) if d_o is not None else 0
            dist_overlap_px = int(((d_o > 0.5) & (m_o > 0.5)).sum().item()) if d_o is not None else -1
            assert 0.20 <= b1_frac <= 0.80, f"Unexpected B1 active fraction: {b1_frac}"
            assert t0_intact, "B1 corrupted t=0 prompt mask!"
            assert dist_union_px > 0 and dist_overlap_px == 0, f"B1 L_dist union failed: px={dist_union_px} ov={dist_overlap_px}"
            # Verify hard eval-leakage refusal
            class _EvalStub:
                training = False
                augment = True

            try:
                patch_prefetcher_b1_aug(_EvalStub(), b1_cfg)
                raise AssertionError("Expected patch_prefetcher_b1_aug to refuse training=False!")
            except ValueError:
                pass
            b1_peaks = {"b1_longstride_prob": float(spec.b1_longstride_prob)}
            b1_cpu_check = {
                "b1_active_frac": round(b1_frac, 4),
                "t0_intact": t0_intact,
                "dist_union_px": dist_union_px,
                "dist_fg_overlap_px": dist_overlap_px,
                "eval_refusal_verified": True,
                "cd_p0.00": compute_b1_cooldown_probs(0.00, aug_cooldown_frac=spec.aug_cooldown_frac, aug_cooldown_end_frac=spec.aug_cooldown_end_frac, mode=spec.b1_mode, peaks=b1_peaks),
                "cd_p0.90": compute_b1_cooldown_probs(0.90, aug_cooldown_frac=spec.aug_cooldown_frac, aug_cooldown_end_frac=spec.aug_cooldown_end_frac, mode=spec.b1_mode, peaks=b1_peaks),
                "cd_p1.00": compute_b1_cooldown_probs(1.00, aug_cooldown_frac=spec.aug_cooldown_frac, aug_cooldown_end_frac=spec.aug_cooldown_end_frac, mode=spec.b1_mode, peaks=b1_peaks),
            }

        arm_audits[arm] = {
            "preset": spec.preset,
            "init_img_size": int(spec.init_img_size),
            "hyena_lcaches": [list(x) for x in hyena_lcaches],
            "curriculum_name": str(spec.curriculum_name),
            "schedule_name": str(spec.schedule_name),
            "horizon_geometry": geom,
            "layer_pattern": list(spec.layer_pattern),
            "trunk_mode": p_info["trunk_mode"],
            "nvfp4_qkv_skip_kinds": list(spec.nvfp4_qkv_skip_kinds),
            "params_m": comp["params_m"],
            "n_tier1_matrices": comp["n_tier1_matrices"],
            "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
            "norm_counts": p_info["norm_counts"],
            "native_nvfp4_mlp": p_info["native_nvfp4_mlp"],
            "gen9_q1_v2": p_info["gen9_q1_v2"],
            "s15b_fp8_sdpa": p_info["s15b_fp8_sdpa"],
            "native_gdn2_w6_blocks": p_info["native_gdn2_w6_blocks"],
            "native_hyena_q3_blocks": p_info["native_hyena_q3_blocks"],
            "use_hyena_640_wave10": bool(spec.use_hyena_640_wave10),
            "hyena_640_wave10": p_info["hyena_640_wave10"],
            "use_gluon_sm103": bool(spec.use_gluon_sm103),
            "gluon_sm103": p_info["gluon_sm103"],
            "expect_ps4x": bool(spec.expect_ps4x),
            "model_kwargs": dict(spec.model_kwargs),
            "occ_brier_weight": float(spec.occ_brier_weight),
            "occ_brier_cpu_check": brier_cpu_check,
            "use_b1_longstride_aug": bool(spec.use_b1_longstride_aug),
            "b1_cpu_check": b1_cpu_check,
            "use_g9a6_pillar": bool(spec.use_g9a6_pillar),
            "g9a6_patch": _to_jsonable(g9a6_meta_rep),
            "g9a6_routing": _to_jsonable(g9a6_routing_meta),
            "default_budget_s": float(spec.default_budget_s),
            "use_dynamic_horizon_law_wd": bool(spec.use_dynamic_horizon_law_wd),
            "resolved_opt_hparams_ref": resolve_arm_opt_hparams(spec, int(spec.horizon_law_fallback_steps)),
            "occ_pos_weight": float(spec.occ_pos_weight),
            "base_empty_max_logit_weight": float(spec.base_empty_max_logit_weight),
            "empty_logit_cooldown_floor": spec.empty_logit_cooldown_floor,
            "stage5_t16_interleave_every": int(spec.stage5_t16_interleave_every),
            "mf_bank_out_dim": p_info["mf_bank_out_dim"],
            "ps4x_sobel_wave8": _to_jsonable(ps4x_rep),
            "use_s16_decoder": bool(eff_s16),
            "use_g9_s3_okls": bool(eff_g9_s3),
            "use_s17_pure_lossless": bool(spec.use_s17_pure_lossless),
            "s17_stem_gdn2_640_fast": p_info["s17_stem_gdn2_640_fast"],
            "use_s18_pure_lossless": bool(spec.use_s18_pure_lossless),
            "s18_corr_loss_640_fast": p_info["s18_corr_loss_640_fast"],
            "use_opt_wave6": bool(spec.use_opt_wave6),
            "eval_v3_b43": bool(spec.eval_v3_b43),
            "eval_v35_t16": bool(spec.eval_v35_t16),
            "require_fixed_fp8_sdpa_bwd": bool(spec.require_fixed_fp8_sdpa_bwd),
            "fp8_sdpa_bwd_fix_audit": (
                audit_fixed_fp8_sdpa_bwd_sources() if spec.require_fixed_fp8_sdpa_bwd else None
            ),
            "gen9_decoder_2tap_ic2_fast": p_info["gen9_decoder_2tap_ic2_fast"],
            "trunk_cudagraph_wrappers": p_info["trunk_cudagraph_wrappers"],
            "param_ids_preserved": True,
            "unpatch_clean": True,
            "staged_loss_checkpoints": {
                "256_p0.05": compute_gen9_staged_loss_weights(spec, 0.05, 256),
                "384_p0.25": compute_gen9_staged_loss_weights(spec, 0.25, 384),
                "512_p0.55": compute_gen9_staged_loss_weights(spec, 0.55, 512),
                "512_p0.95": compute_gen9_staged_loss_weights(spec, 0.95, 512),
            },
            "ldist_schedule_checkpoints": {
                "p0.00": compute_gen9_stationary_ldist_v2_weight(0.00, stage1_end=spec.ldist_stage1_end),
                "p0.09": compute_gen9_stationary_ldist_v2_weight(0.09, stage1_end=spec.ldist_stage1_end),
                "p0.10": compute_gen9_stationary_ldist_v2_weight(0.10, stage1_end=spec.ldist_stage1_end),
                "p0.14": compute_gen9_stationary_ldist_v2_weight(0.14, stage1_end=spec.ldist_stage1_end),
                "p0.15": compute_gen9_stationary_ldist_v2_weight(0.15, stage1_end=spec.ldist_stage1_end),
                "p0.65": compute_gen9_stationary_ldist_v2_weight(0.65, stage1_end=spec.ldist_stage1_end),
                "p0.775": round(compute_gen9_stationary_ldist_v2_weight(0.775, stage1_end=spec.ldist_stage1_end), 4),
                "p0.90": compute_gen9_stationary_ldist_v2_weight(0.90, stage1_end=spec.ldist_stage1_end),
                "p1.00": compute_gen9_stationary_ldist_v2_weight(1.00, stage1_end=spec.ldist_stage1_end),
            },
        }

    # Zero eval leakage & sibling coverage on gemini1
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )
    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    sib_stats = dict(ds.sibling_coverage_stats())
    sib_cov_pct = round(float(sib_stats.get("coverage_pct", 0.0)), 2)
    assert sib_cov_pct > 50.0, f"Unexpectedly low sibling coverage on gemini1: {sib_cov_pct}%"

    # Static hygiene check on this runner
    src_text = Path(__file__).read_text(encoding="utf-8")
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
        "eval_v3_available": bool(_HAS_GEN9_EVAL_V3),
        "eval_v3_b43_and_v35_available": bool(_HAS_GEN9_EVAL_V3_B43_AND_V35),
        "g8b_arm4_anchor_present": DEFAULT_G8B_ARM4_ANCHOR_JSON.exists(),
        "g9_arm1_anchor_present": DEFAULT_G9_ARM1_ANCHOR_JSON.exists(),
        "g9_lossv2_arm1_anchor_present": DEFAULT_G9_LOSSV2_ARM1_ANCHOR_JSON.exists(),
        "g9_lossv2_arm2_anchor_present": DEFAULT_G9_LOSSV2_ARM2_ANCHOR_JSON.exists(),
        "g9_lossv2_arm4_anchor_present": DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON.exists(),
        "g9_lossv2_arm5_anchor_present": DEFAULT_G9_LOSSV2_ARM5_ANCHOR_JSON.exists(),
        "g9_lossv2_arm7_anchor_present": DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON.exists(),
        "g9_lossv2_arm8_anchor_present": DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON.exists(),
        "g9_lossv2_arm8_600s_anchor_present": DEFAULT_G9_LOSSV2_ARM8_600S_ANCHOR_JSON.exists(),
        "g9_lossv2_arm9_anchor_present": DEFAULT_G9_LOSSV2_ARM9_ANCHOR_JSON.exists(),
        "g9_lossv2_arm10_anchor_present": DEFAULT_G9_LOSSV2_ARM10_ANCHOR_JSON.exists(),
        "g9_lossv2_arm11a_anchor_present": DEFAULT_G9_LOSSV2_ARM11A_ANCHOR_JSON.exists(),
        "g9_lossv2_arm11b_anchor_present": DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON.exists(),
        "g9_lossv2_arm11c_anchor_present": DEFAULT_G9_LOSSV2_ARM11C_ANCHOR_JSON.exists(),
        "g9_lossv2_arm11d_anchor_present": DEFAULT_G9_LOSSV2_ARM11D_ANCHOR_JSON.exists(),
        "g9_lossv2_arm12a_anchor_present": DEFAULT_G9_LOSSV2_ARM12A_ANCHOR_JSON.exists(),
        "g9_arm9_unhold_anchor_present": DEFAULT_G9_ARM9_UNHOLD_ANCHOR_JSON.exists(),
        "g9_arm9b_iso1390_anchor_present": DEFAULT_G9_ARM9B_ISO1390_ANCHOR_JSON.exists(),
        "g9_arm4_nobrier_anchor_present": DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON.exists(),
        "q1_arm4_600s_anchor_present": DEFAULT_Q1_ARM4_600S_ANCHOR_JSON.exists(),
        "hygiene_clean": True,
    }


def run_gen9_lossv2_gpu_smoke(
    arm_name: str = G9_LOSSV2_ARM1,
    *,
    seed: int = 42,
    use_s16_decoder: bool | None = None,
    use_g9_s3_okls: bool | None = None,
) -> dict[str, Any]:
    """Fast GB300 smoke verifying:
      - `256 -> 384 -> 512 T=8 / T=16` interleave + `Q1-v2 Hybrid (skipA)` + `S15b` FP8 SDPA (+ optional `S16`/`S17`/`S18`/`G9-S3`/`Opt Wave-6`),
      - ALL 4 Gen 9 Loss v2 terms (`loss_distractor_v2`, `loss_proto`, `loss_flicker_mask`, `loss_flicker_occ`) > 0,
      - `HexaPowerEMASWA` (6 shadows + `blend_ema0.030_swa95` with `0.0` exact live restore diff),
      - ProgRes ring reset + Step-90% BF16 cooldown (`0` recompiles!),
      - `ddp_grad_stride_mismatches == []` + odd-aspect `eval_eager_guard` (`0` eval recompiles, `0` cache delta) + optional `Eval-v3 B4.3` & `Eval-v3.5 T=16` 1-batch smoke!
    """
    arm = resolve_gen9_lossv2_arm_name(arm_name)
    spec = GEN9_LOSSV2_SPECS[arm]
    teardown_refs: list[tuple[Any, Any, Any]] = []
    try:
        return _run_gen9_lossv2_gpu_smoke_inner(
            arm=arm,
            spec=spec,
            seed=seed,
            use_s16_decoder=use_s16_decoder,
            use_g9_s3_okls=use_g9_s3_okls,
            teardown_refs=teardown_refs,
        )
    finally:
        for rm, op, zc in reversed(teardown_refs):
            _teardown_s18_and_opt_wave6(spec, rm, op, zc)
        teardown_refs.clear()
        if spec.use_gluon_sm103:
            clear_gluon_sm103_caches()
        torch.cuda.empty_cache()
        gc.collect()


def _run_gen9_lossv2_gpu_smoke_inner(
    *,
    arm: str,
    spec: Gen9LossV2ArmSpec,
    seed: int,
    use_s16_decoder: bool | None,
    use_g9_s3_okls: bool | None,
    teardown_refs: list[tuple[Any, Any, Any]],
) -> dict[str, Any]:
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    fp8_sdpa_bwd_gate = verify_fixed_fp8_sdpa_bwd_gpu(dev) if spec.require_fixed_fp8_sdpa_bwd else None

    stack = build_gen9_lossv2_stack(
        arm,
        total_steps=40,
        device=dev,
        seed=seed,
        use_s16_decoder=use_s16_decoder,
        use_g9_s3_okls=use_g9_s3_okls,
    )
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossGen9V2 = stack["criterion"]
    occ_brier_w_buf: torch.Tensor = stack["occ_brier_w_buf"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    teardown_refs.append((raw_model, opt, zclip))
    averagers: HexaAveragerAdapter = stack["averagers"]
    has_step_async = hasattr(opt, "step_async")
    is_stage4_640 = any(int(st.img_size) >= 640 for st in stack["curriculum"].stages)
    has_t16_stage = any(bool(st.use_synth_t16) for st in stack["curriculum"].stages)

    # Verify Q1-v2 Hybrid skipA gate explicitly on CUDA tensor
    x_probe = torch.randn(4, 8200, 2048, device=dev, dtype=torch.bfloat16)
    q1_active_kinds = [
        (i, getattr(b, "kind", ""))
        for i, b in enumerate(raw_model.blocks)
        if _gen9_block_can_use_nvfp4_qkv(b, x_probe, 4 * 8200, require_qkv=True)
    ]
    del x_probe
    # blocks[1..6] = G(1), A(2), A(3), H(4), G(5), A(6) -> skipA leaves G(1), H(4), G(5)!
    assert [i for i, _ in q1_active_kinds] == [1, 4, 5], f"Unexpected Q1-v2 Hybrid active blocks: {q1_active_kinds}"

    def _synth(sz: int, t_len: int, b: int = 4, *, include_dist: bool = True) -> tuple[Any, ...]:
        frames = torch.randn((b, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        if t_len >= 4:
            frames[:, 2::2].mul_(2.0).add_(0.5)
        pm = torch.zeros((b, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, sz // 6 : sz // 3, sz // 6 : sz // 3] = 1.0
        tgt = pm.unsqueeze(1).expand(b, t_len, 1, sz, sz).clone()
        # Make half of t>=2 frames absent on clip 0 so OccHead-v2 Brier gets both vis=1 & vis=0 targets!
        if t_len >= 4:
            tgt[0, 2::2] = 0.0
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
    loss_terms_verified: dict[str, float] = {}
    loss_terms_verified_by_res: dict[str, dict[str, float]] = {}
    q8_aux_seen = False
    checked_g9a6_params = 0

    def _one_step(
        step_idx: int,
        progress: float,
        sz: int,
        t_len: int,
        *,
        include_dist: bool = True,
        check_strides: bool = False,
        read_metrics: bool = False,
    ) -> float:
        nonlocal all_finite, ddp_grad_stride_mismatches, q8_aux_seen, checked_g9a6_params
        apply_annealed_loss_scalars(crit.base_criterion, progress)
        cur_lw = _apply_gen9_staged_loss_weights(crit, spec, progress, sz)
        frames, pm, tgt, dist, vfm, sw = _synth(sz, t_len, include_dist=include_dist)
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
            l_q8, q8_m, q8_ok = _compute_optional_q8_loss(
                spec=spec,
                out=out,
                target_masks=tgt,
                distractor_mask=dist,
                valid_frame_mask=vfm,
                ignore_pixel_mask=None,
                cur_ldist_w=cur_lw["ldist_w"],
                return_metrics=bool(read_metrics),
            )
            if l_q8 is not None:
                loss = loss + l_q8
                q8_aux_seen = q8_aux_seen or q8_ok
            occ_brier_val = 0.0
            if spec.occ_brier_weight > 0.0:
                occ_brier_t = compute_occ_brier_loss(
                    out.get("occ_logits"),
                    tgt,
                    valid_frame_mask=vfm,
                    sample_weights=sw,
                )
                loss = loss + occ_brier_w_buf * occ_brier_t
                if read_metrics:
                    occ_brier_val = float(occ_brier_t.detach().item())
        if read_metrics:
            rkey = f"{sz}_T{t_len}"
            rd: dict[str, float] = {}
            for k in ("loss_distractor_v2", "loss_proto", "loss_flicker_mask", "loss_flicker_occ"):
                if k in metrics:
                    v = float(metrics[k])
                    rd[k] = v
                    loss_terms_verified[k] = max(loss_terms_verified.get(k, 0.0), v)
            for k, v_raw in q8_m.items():
                v = float(v_raw)
                rd[k] = v
                loss_terms_verified[k] = max(loss_terms_verified.get(k, 0.0), v)
            if spec.occ_brier_weight > 0.0:
                rd["loss_occ_brier"] = occ_brier_val
                loss_terms_verified["loss_occ_brier"] = max(loss_terms_verified.get("loss_occ_brier", 0.0), occ_brier_val)
            loss_terms_verified_by_res[rkey] = rd
        loss.backward()
        if check_strides:
            ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
            if spec.use_g9a6_pillar:
                cnt = 0
                for pname, p in raw_model.named_parameters():
                    if any(tok in pname for tok in ("obj_dist_q8", "gdn_freeze_gate", "motion_gate", "blocks.5.mixer")):
                        if p.grad is None or not torch.isfinite(p.grad).all():
                            raise RuntimeError(f"Missing or non-finite grad on {pname} ({arm})")
                        cnt += 1
                checked_g9a6_params = cnt
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        averagers.update(step_idx, progress=progress)
        ev1.record()
        ev1.synchronize()
        lf = float(loss.detach().item())
        if not math.isfinite(lf):
            all_finite = False
        return float(ev0.elapsed_time(ev1))

    step_ms: dict[str, float] = {}
    step_c = 1
    # 1. Stage progression: Arm 10 sweeps ALL 5 (256->384->512_T8->512_T16->640_T8); Arms 5/9 sweep 256->384->512->640; others 256->384->512_T8/16!
    if is_stage4_640 and has_t16_stage:
        smoke_stages: tuple[tuple[int, int, float], ...] = (
            (256, 8, 0.05),
            (384, 8, 0.20),
            (512, 8, 0.45),
            (512, 16, 0.72),
            (640, 8, 0.87),
        )
    elif is_stage4_640:
        smoke_stages = ((256, 8, 0.05), (384, 8, 0.25), (512, 8, 0.55), (640, 8, 0.87))
    else:
        smoke_stages = ((256, 8, 0.05), (384, 8, 0.25), (512, 8, 0.55), (512, 16, 0.70))
    for sz, t_len, prog in smoke_stages:
        _reset_gen9_trunk_rings(raw_model)
        if spec.use_gluon_sm103 and sz == 512 and t_len == 8:
            clear_gluon_sm103_caches()
        for it in range(3):
            ms = _one_step(
                step_c,
                prog,
                sz,
                t_len,
                include_dist=(it != 1),  # test both present & None distractor_mask!
                check_strides=(sz == (640 if is_stage4_640 else 512) and t_len == 8 and it == 0),
                read_metrics=(it == 2 and t_len == 8),
            )
            step_c += 1
            if it == 2:
                step_ms[f"{sz}_T{t_len}"] = round(ms, 3)

    # 2. Verify zero steady recompiles on Stage-4/5 steady / `640_T8 <-> 512_T16` / `512_T8 <-> 512_T16` interleave
    c_before_interleave = dynamo_compile_count()
    if is_stage4_640 and has_t16_stage:
        _one_step(step_c, 0.88, 640, 8)
        step_c += 1
        _one_step(step_c, 0.885, 512, 16)
        step_c += 1
        _one_step(step_c, 0.89, 640, 8)
        step_c += 1
    elif is_stage4_640:
        _one_step(step_c, 0.88, 640, 8)
        step_c += 1
        _one_step(step_c, 0.89, 640, 8)
        step_c += 1
    else:
        _one_step(step_c, 0.86, 512, 8)
        step_c += 1
        _one_step(step_c, 0.88, 512, 16)
        step_c += 1
    interleave_recompiles = int(dynamo_compile_count() - c_before_interleave)

    # 3. Verify Step-90% BF16 cooldown + lazy SWA activation (`swa_85`, `swa_90`, `swa_95`) + 0 recompiles!
    opt_wave6_cg_pre_cd = _inspect_opt_wave6_cg_counts(opt) if spec.use_opt_wave6 else None
    gluon_compiled_tags = (
        sorted({str(k[0]) for k in get_gluon_sm103_compiled_kernels() if isinstance(k, tuple) and k})
        if spec.use_gluon_sm103
        else []
    )
    cd_sz = 640 if is_stage4_640 else 512
    c_before_cd = dynamo_compile_count()
    cd_info = _apply_gen9_cooldown_bf16(raw_model, opt)
    _one_step(step_c, 0.91, cd_sz, 8)
    step_c += 1
    if is_stage4_640 and has_t16_stage:
        _one_step(step_c, 0.94, 512, 16)
        step_c += 1
    _one_step(step_c, 0.96, cd_sz, 8)
    step_c += 1
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)
    opt_wave6_cg_post_cd = _inspect_opt_wave6_cg_counts(opt) if spec.use_opt_wave6 else None

    # Record active cuDNN FP8 SDPA plan lengths BEFORE cleanup (proves (12808, 4408) ran on Arm 5!)
    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # 4. Verify HexaPowerEMASWA active tags + 1-launch blend_ema0.030_swa95 + 0.0 exact live restore diff!
    active_tags = averagers.active_tags()
    expected_tags = ["ema_0.015", "ema_0.030", "ema_0.060", "swa_95", "swa_90", "swa_85", "blend_ema_0.030_swa_95"]
    assert set(expected_tags).issubset(set(active_tags)), f"Missing Hexa tags: got {active_tags}"
    live_snap = [p.detach().clone() for p in raw_model.parameters()]
    with averagers.swap_in_tag(averagers.blend_tag) as swapped:
        assert swapped is True
    max_restore_diff = max(
        float((p.detach() - orig).abs().max().item()) for p, orig in zip(raw_model.parameters(), live_snap)
    )
    del live_snap

    # 5. Odd-aspect + 640^2 eval_eager_guard (+ optional 1-batch Eval-v3 B4.3 & Eval-v3.5 T=16 smoke, 0 eval recompiles, 0 cache delta)
    eval_crit = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(crit)).to(dev)
    _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
    c_before_eval = dynamo_compile_count()
    cache_before_eval, _ = snapshot_dynamic_caches(raw_model)
    raw_model.eval()
    eval_shapes = (
        ((384, 512), (512, 384), (640, 640))
        if (is_stage4_640 or spec.use_s17_pure_lossless or spec.eval_v3_b43)
        else ((384, 512), (512, 384))
    )
    b43_1b_smoke: dict[str, Any] | None = None
    v35_1b_smoke: dict[str, Any] | None = None
    siren_smoke_patched = False
    if (spec.eval_v3_b43 or spec.use_s17_pure_lossless) and _patch_siren_640_coord_step is not None:
        _patch_siren_640_coord_step(raw_model)
        siren_smoke_patched = True
    try:
        with torch.no_grad(), eval_eager_guard(raw_model):
            for h_e, w_e in eval_shapes:
                fr = torch.randn((2, 4, 3, h_e, w_e), device=dev, dtype=torch.bfloat16)
                pm = torch.zeros((2, 1, h_e, w_e), device=dev, dtype=torch.float32)
                pm[:, :, 64:160, 64:160] = 1.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eo = raw_model(fr, pm, return_aux=False)
                    el, _ = eval_crit(eo["mask_logits"], pm.unsqueeze(1).expand(2, 4, 1, h_e, w_e))
                assert torch.isfinite(eo["mask_logits"]).all() and torch.isfinite(el)

        if spec.eval_v3_b43:
            if not _HAS_GEN9_EVAL_V3_B43_AND_V35 or _evaluate_eval_v3_b43_manifest is None:
                raise RuntimeError(f"{arm}: Eval-v3 B4.3 requested but evaluator unavailable!")
            b43_raw = _evaluate_eval_v3_b43_manifest(
                raw_model,
                DEFAULT_PRIMARY_VAL_MANIFEST,
                mode="production",
                device=dev,
                batch_size=4,
                max_batches=1,
                use_ms640=True,
                use_s2l=True,
            )
            assert math.isfinite(float(b43_raw["eval_v3_b43_hmm_v2_jf"]))
            assert int(b43_raw["eval_recompiles"]) == 0 and int(b43_raw["cache_delta"]) == 0
            b43_1b_smoke = {
                "jf": round(float(b43_raw["eval_v3_b43_hmm_v2_jf"]), 6),
                "eval_recompiles": int(b43_raw["eval_recompiles"]),
                "cache_delta": int(b43_raw["cache_delta"]),
            }
    finally:
        if siren_smoke_patched and _unpatch_siren_640_coord_step is not None:
            _unpatch_siren_640_coord_step(raw_model)

    if spec.eval_v35_t16:
        if not _HAS_GEN9_EVAL_V3_B43_AND_V35 or _evaluate_eval_v35_t16_comparator is None:
            raise RuntimeError(f"{arm}: Eval-v3.5 T=16 requested but evaluator unavailable!")
        v35_raw = _evaluate_eval_v35_t16_comparator(
            raw_model,
            val_manifest=DEFAULT_PRIMARY_VAL_MANIFEST,
            val_batch_size=4,
            max_batches=1,
            synth_config="default_r7",
            target_t=16,
            seed=2026,
            device=dev,
        )
        assert math.isfinite(float(v35_raw["arms"]["arm2_t16_e2a_b42_b43"]["jf"]))
        assert int(v35_raw["eval_recompiles"]) == 0 and int(v35_raw["cache_delta"]) == 0
        v35_1b_smoke = {
            "arm1_jf": round(float(v35_raw["arms"]["arm1_baseline_t16_tta_hmm"]["jf"]), 6),
            "arm2_jf": round(float(v35_raw["arms"]["arm2_t16_e2a_b42_b43"]["jf"]), 6),
            "arm3_jf": round(float(v35_raw["arms"]["arm3_t8win_e2a_b42_b43"]["jf"]), 6),
            "eval_recompiles": int(v35_raw["eval_recompiles"]),
            "cache_delta": int(v35_raw["cache_delta"]),
        }

    eval_recompiles = int(dynamo_compile_count() - c_before_eval)
    cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after_eval - cache_before_eval)
    speed_hw_audits = _audit_speed_registries_for_spec(spec)
    _validate_speed_hw_audits(arm, speed_hw_audits)
    g9a6_state_boxes_clean: bool | None = None
    if spec.use_g9a6_pillar:
        g9a6_state_boxes_clean = bool(
            getattr(raw_model, "_gen9_q8_state_box", {}).get("q_state") is None
            and getattr(raw_model, "_g9a6_freeze_state_box", {}).get("occ_logit_mid") is None
        )

    # 6. If Arm 7 (`use_b1_longstride_aug=True`), verify live B1-patched prefetcher on real manifest (0 recompiles, 50% active, t=0 intact, L_dist union!)
    b1_gpu_smoke: dict[str, Any] | None = None
    if spec.use_b1_longstride_aug:
        b1_cfg = build_b1_config_for_spec(spec)
        assert b1_cfg is not None
        b1_pref = _build_r14_prefetcher(
            DEFAULT_TRAIN_MANIFEST,
            batch_size=4,
            device=dev,
            seed=seed,
            augment=True,
            load_siblings=spec.load_siblings,
            scale_jitter_prob=spec.scale_jitter_prob,
            scale_jitter_range=spec.scale_jitter_range,
            zoom_out_mean_pad=spec.zoom_out_mean_pad,
            use_b1_longstride_aug=True,
            b1_cfg=b1_cfg,
            compile_gpu_aug=bool(spec.b1_compile_gpu_aug),
        )
        try:
            b1_patch_rep = dict(getattr(b1_pref, "_b1_patch_report", None) or {})
            assert b1_patch_rep.get("patched") is True and b1_patch_rep.get("prob_slots") == 22
            # Warmup batch 0 compiles SymInt B1 aug strictly once
            b0 = b1_pref.next_batch()
            assert b0.frames.shape[-2:] == (512, 512) and torch.isfinite(b0.frames).all()
            c_b1_start = dynamo_compile_count()
            b1_dist_nonempty = 0
            b1_dist_overlap_max = 0
            b1_t0_all_present = True
            for prog_probe, pj_r in ((0.05, 1), (0.25, 2), (0.55, 2), (0.95, 2)):
                ap = compute_stationary_r14_aug_params(
                    stack["curriculum"],
                    prog_probe,
                    base_aug=GEN8B_BASE_AUG,
                    scale_jitter_prob=spec.scale_jitter_prob,
                    aug_cooldown_frac=spec.aug_cooldown_frac,
                    aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                )
                bp = compute_b1_cooldown_probs(
                    prog_probe,
                    aug_cooldown_frac=spec.aug_cooldown_frac,
                    aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                    mode=spec.b1_mode,
                    peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                )
                b1_pref.set_aug_probs(
                    occ_aug_prob=float(ap["occ_aug_prob"]),
                    copy_paste_prob=float(ap["copy_paste_prob"]),
                    tiny_zoom_prob=float(ap["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(ap["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(ap["aniso_ar_prob"]),
                    anchor_swap_prob=float(ap["anchor_swap_prob"]),
                    temporal_stride_prob=0.0,
                    prompt_jitter_prob=float(ap["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(pj_r),
                    prompt_part_drop_prob=float(ap["prompt_part_drop_prob"]),
                    scale_jitter_prob=float(ap["scale_jitter_prob"]),
                    b1_longstride_prob=float(bp["b1_longstride_prob"]),
                    b1_occ_prob=float(bp["b1_occ_prob"]),
                    b1_dist_paste_prob=float(bp["b1_dist_paste_prob"]),
                )
                bb = b1_pref.next_batch()
                assert torch.isfinite(bb.frames).all() and torch.isfinite(bb.target_masks).all()
                if is_stage4_640:
                    bb_640 = _upsample_vos_batch_gpu(bb, 640)
                    assert bb_640.frames.shape[-2:] == (640, 640) and torch.isfinite(bb_640.frames).all()
                    if bb_640.distractor_mask is not None:
                        assert int(((bb_640.distractor_mask > 0.5) & (bb_640.target_masks > 0.5)).sum().item()) == 0
                if not bool((bb.target_masks[:, 0].sum(dim=(1, 2, 3)) > 0.5).all().item()):
                    b1_t0_all_present = False
                if bb.distractor_mask is not None:
                    if bool((bb.distractor_mask > 0.5).any().item()):
                        b1_dist_nonempty += 1
                    ov = int(((bb.distractor_mask > 0.5) & (bb.target_masks > 0.5)).sum().item())
                    b1_dist_overlap_max = max(b1_dist_overlap_max, ov)
            b1_pref_recompiles = int(dynamo_compile_count() - c_b1_start)
            unpatched_ok = bool(unpatch_prefetcher_b1_aug(b1_pref))
        finally:
            b1_pref.close()

        # Verify CUDA B1 50% split + t=0 intact + L_dist donor union (even when disk distractor_bool=None!)
        rgb_c = torch.randint(0, 255, (16, 8, 128, 128, 3), device=dev, dtype=torch.uint8)
        msk_c = torch.zeros((16, 8, 128, 128), device=dev, dtype=torch.float32)
        for bi in range(16):
            y0 = 16 + (bi % 4) * 20
            x0 = 16 + (bi // 4) * 20
            msk_c[bi, :, y0 : y0 + 24, x0 : x0 + 24] = 1.0
        val_c = torch.ones((16, 8), device=dev, dtype=torch.bool)
        g_cuda = torch.Generator(device=dev).manual_seed(42)
        _, m_co, _, _, d_co, dbg_c = gpu_vos_augment_b1(
            rgb_c,
            msk_c,
            val_c,
            training=True,
            dtype=torch.bfloat16,
            hflip_prob=0.0,
            affine_prob=0.0,
            color_jitter_prob=0.0,
            temporal_reverse_prob=0.0,
            occ_aug_prob=0.20,
            occ_aug_v2=True,
            copy_paste_prob=0.35,
            b1_longstride_prob=float(b1_cfg.b1_longstride_prob),
            b1_occ_prob=float(b1_cfg.b1_occ_prob),
            b1_dist_paste_prob=float(b1_cfg.b1_dist_paste_prob),
            b1_paste_to_distractor=True,
            distractor_bool=None,
            return_distractor=True,
            return_b1_debug=True,
            generator=g_cuda,
        )
        b1_gpu_smoke = {
            "patch_report": b1_patch_rep,
            "pref_recompiles": b1_pref_recompiles,
            "pref_dist_nonempty_batches": b1_dist_nonempty,
            "pref_dist_fg_overlap_max": b1_dist_overlap_max,
            "pref_t0_all_present": b1_t0_all_present,
            "unpatched_ok": unpatched_ok,
            "cuda_b1_active_frac": round(float(dbg_c["do_b1"].float().mean().item()), 4),
            "cuda_t0_intact": bool(torch.equal(m_co[:, 0, 0], msk_c[:, 0])),
            "cuda_dist_union_px": int((d_co > 0.5).sum().item()) if d_co is not None else 0,
            "cuda_dist_fg_overlap_px": int(((d_co > 0.5) & (m_co > 0.5)).sum().item()) if d_co is not None else -1,
        }

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)
    res = {
        "arm": arm,
        "all_finite": all_finite,
        "init_img_size": int(spec.init_img_size),
        "curriculum_name": str(spec.curriculum_name),
        "schedule_name": str(spec.schedule_name),
        "use_s16_decoder": bool(stack["stack_info"]["use_s16_decoder"]),
        "use_g9_s3_okls": bool(stack["stack_info"]["optimizer_stack"]["use_g9_s3_okls"]),
        "use_s17_pure_lossless": bool(spec.use_s17_pure_lossless),
        "s17_stem_gdn2_640_fast": stack["stack_info"]["s17_stem_gdn2_640_fast"],
        "use_s18_pure_lossless": bool(spec.use_s18_pure_lossless),
        "s18_corr_loss_640_fast": stack["stack_info"]["s18_corr_loss_640_fast"],
        "use_opt_wave6": bool(spec.use_opt_wave6),
        "opt_wave6_fused_step": stack["stack_info"]["optimizer_stack"]["opt_wave6_fused_step"],
        "opt_wave6_cg_pre_cd": opt_wave6_cg_pre_cd,
        "opt_wave6_cg_post_cd": opt_wave6_cg_post_cd,
        "speed_hw_audits": speed_hw_audits,
        "require_fixed_fp8_sdpa_bwd": bool(spec.require_fixed_fp8_sdpa_bwd),
        "fp8_sdpa_bwd_gate": fp8_sdpa_bwd_gate,
        "eval_v3_b43_1b_smoke": b43_1b_smoke,
        "eval_v35_t16_1b_smoke": v35_1b_smoke,
        "use_hyena_640_wave10": bool(stack["stack_info"]["use_hyena_640_wave10"]),
        "hyena_640_wave10": stack["stack_info"]["hyena_640_wave10"],
        "use_gluon_sm103": bool(spec.use_gluon_sm103),
        "gluon_sm103": stack["stack_info"]["gluon_sm103"],
        "gluon_compiled_tags": gluon_compiled_tags,
        "expect_ps4x": bool(spec.expect_ps4x),
        "norm_counts": stack["norm_counts"],
        "occ_brier_weight": float(spec.occ_brier_weight),
        "use_b1_longstride_aug": bool(spec.use_b1_longstride_aug),
        "b1_gpu_smoke": b1_gpu_smoke,
        "use_g9a6_pillar": bool(spec.use_g9a6_pillar),
        "g9a6_routing_audit": stack["stack_info"].get("g9a6_routing_audit"),
        "q8_aux_seen": bool(q8_aux_seen),
        "checked_g9a6_params": int(checked_g9a6_params),
        "g9a6_state_boxes_clean": g9a6_state_boxes_clean,
        "gen9_decoder_2tap_ic2_fast": stack["stack_info"]["gen9_decoder_2tap_ic2_fast"],
        "opt_wave5_gen9_okls": stack["stack_info"]["optimizer_stack"]["opt_wave5_gen9_okls"],
        "q1_v2_hybrid_active_blocks": q1_active_kinds,
        "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
        "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
        "loss_terms_verified": {k: float(v) for k, v in loss_terms_verified.items()},
        "loss_terms_verified_by_res": loss_terms_verified_by_res,
        "step_ms": step_ms,
        "interleave_recompiles": interleave_recompiles,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cd_info,
        "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
        "hexa_active_tags": active_tags,
        "hexa_max_restore_diff": max_restore_diff,
        "hexa_triton_launches": int(averagers.hexa.triton_launches),
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "peak_vram_gib": peak_vram_gib,
    }
    del stack, model, raw_model, crit, eval_crit, opt, zclip, averagers
    if spec.use_gluon_sm103:
        clear_gluon_sm103_caches()
    torch.cuda.empty_cache()
    gc.collect()
    return res


def run_gen9_lossv2_iso_time(
    arm_name: str = G9_LOSSV2_ARM1,
    *,
    steps: int | None = None,
    budget_s: float | None = None,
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
    use_s16_decoder: bool | None = None,
    use_g9_s3_okls: bool | None = None,
) -> dict[str, Any]:
    """Run controlled iso-time DDP-native A/B (`180s` or `600s` flagship) with `/dev/shm` `try/finally` cleanup."""
    _assert_single_rank_launch("run_gen9_lossv2_iso_time")
    arm = resolve_gen9_lossv2_arm_name(arm_name)
    spec = GEN9_LOSSV2_SPECS[arm]
    eff_budget_s = None if steps is not None else resolve_arm_budget_s(arm, budget_s)
    # #936 [P0]: NEVER recursively delete caller-owned `tmp_dir`; always create and delete ONLY a unique child dir!
    tmp_parent = Path(tmp_dir) if tmp_dir is not None else Path(DEFAULT_GEN9_LOSSV2_TMP_ROOT) / arm
    tmp_parent.mkdir(parents=True, exist_ok=True)
    run_tmp_dir = Path(tempfile.mkdtemp(prefix=f"{arm}_run_", dir=str(tmp_parent)))
    teardown_refs: list[tuple[Any, Any, Any]] = []
    try:
        return _run_gen9_lossv2_iso_time_inner(
            arm=arm,
            steps=steps,
            budget_s=eff_budget_s,
            seed=seed,
            train_manifest=train_manifest,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            augment=augment,
            skip_val=skip_val,
            use_s16_decoder=use_s16_decoder,
            use_g9_s3_okls=use_g9_s3_okls,
            teardown_refs=teardown_refs,
        )
    finally:
        for rm, op, zc in reversed(teardown_refs):
            _teardown_s18_and_opt_wave6(spec, rm, op, zc)
        teardown_refs.clear()
        if run_tmp_dir.exists():
            shutil.rmtree(run_tmp_dir, ignore_errors=True)
        clear_cudnn_fp8_sdpa_cache()
        clear_gluon_sm103_caches()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def _run_gen9_lossv2_iso_time_inner(
    *,
    arm: str,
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
    use_s16_decoder: bool | None = None,
    use_g9_s3_okls: bool | None = None,
    teardown_refs: list[tuple[Any, Any, Any]] | None = None,
) -> dict[str, Any]:
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    spec = GEN9_LOSSV2_SPECS[arm]
    b1_cfg = build_b1_config_for_spec(spec)
    curriculum: HorizonCurriculum = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(curriculum, sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    device = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    if spec.use_gluon_sm103:
        clear_gluon_sm103_caches()
    torch.cuda.empty_cache()
    gc.collect()

    fp8_sdpa_bwd_gate = verify_fixed_fp8_sdpa_bwd_gpu(device) if spec.require_fixed_fp8_sdpa_bwd else None

    # ---- Phase 1: Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_gen9_lossv2_stack(
            arm,
            total_steps=100,
            device=device,
            seed=seed,
            use_s16_decoder=use_s16_decoder,
            use_g9_s3_okls=use_g9_s3_okls,
        )
        pref_p = _build_r14_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed + 777,
            augment=augment,
            load_siblings=spec.load_siblings,
            scale_jitter_prob=spec.scale_jitter_prob,
            scale_jitter_range=spec.scale_jitter_range,
            zoom_out_mean_pad=spec.zoom_out_mean_pad,
            use_b1_longstride_aug=bool(spec.use_b1_longstride_aug),
            b1_cfg=b1_cfg,
            compile_gpu_aug=bool(spec.b1_compile_gpu_aug and spec.use_b1_longstride_aug),
        )
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            has_step_async_p = hasattr(probe["optimizer"], "step_async")

            def _bench_stage_once(st: Any, *, force_synth: bool, n_warm: int = 4, n_timed: int = 5) -> float:
                # Calibrate with exact per-stage Loss v2 (+ optional OccHead-v2 Brier / B1 aug) active at each resolution!
                st_sz = int(st.img_size)
                p_prog = 0.05 if st_sz <= 256 else (0.25 if st_sz <= 384 else (0.50 if st_sz <= 512 else 0.87))
                apply_annealed_loss_scalars(probe["criterion"].base_criterion, p_prog)
                cur_lw_p = _apply_gen9_staged_loss_weights(probe["criterion"], spec, p_prog, st_sz)
                if spec.use_b1_longstride_aug and augment and hasattr(pref_p, "set_aug_probs"):
                    b1_p = compute_b1_cooldown_probs(
                        p_prog,
                        aug_cooldown_frac=spec.aug_cooldown_frac,
                        aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                        mode=spec.b1_mode,
                        peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                    )
                    pref_p.set_aug_probs(
                        b1_longstride_prob=float(b1_p["b1_longstride_prob"]),
                        b1_occ_prob=float(b1_p["b1_occ_prob"]),
                        b1_dist_paste_prob=float(b1_p["b1_dist_paste_prob"]),
                    )
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = _next_stage_batch_upsample_safe(
                        adapter_p, st, return_metadata=True, force_synth=force_synth
                    )
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= n_warm:
                        ev0.record()
                    probe["optimizer"].zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(
                        probe["raw_model"], batch, return_aux=True, progress=p_prog, meta=meta
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe["model"](batch.frames, batch.prompt_mask, **fwd_kw)
                        corr_aux = out.get("corr_aux")
                        if corr_aux:
                            corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                        dist_p = getattr(batch, "distractor_mask", None)
                        extra: dict[str, Any] = {"distractor_mask": dist_p}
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
                        l_q8_p, _, _ = _compute_optional_q8_loss(
                            spec=spec,
                            out=out,
                            target_masks=batch.target_masks,
                            distractor_mask=dist_p,
                            valid_frame_mask=batch.valid_frame_mask,
                            ignore_pixel_mask=batch.ignore_pixel_mask,
                            cur_ldist_w=cur_lw_p["ldist_w"],
                            return_metrics=False,
                        )
                        if l_q8_p is not None:
                            loss = loss + l_q8_p
                        if spec.occ_brier_weight > 0.0:
                            occ_brier_p = compute_occ_brier_loss(
                                out.get("occ_logits"),
                                batch.target_masks,
                                valid_frame_mask=batch.valid_frame_mask,
                                ignore_pixel_mask=batch.ignore_pixel_mask,
                                sample_weights=batch.sample_weights,
                            )
                            loss = loss + probe["occ_brier_w_buf"] * occ_brier_p
                    loss.backward()
                    probe["zclip"].clip(probe["raw_model"].parameters())
                    if has_step_async_p:
                        probe["optimizer"].step_async()
                    else:
                        probe["optimizer"].step()
                    probe["averagers"].update(it + 1, progress=p_prog)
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
                        _reset_gen9_trunk_rings(probe["raw_model"])
                    prev_calib_sz = int(st.img_size)
                    calib_ms[key] = _bench_stage_once(st, force_synth=bool(st.use_synth_t16))
        finally:
            pref_p.close()
            _teardown_s18_and_opt_wave6(spec, probe["raw_model"], probe["optimizer"], probe["zclip"])
            _cleanup_gen8a_runtime(probe["criterion"], clear_fp8_sdpa=True)
            del probe
            torch.cuda.empty_cache()
            gc.collect()
        eff_calib_ms = dict(calib_ms)
        if (
            int(spec.stage5_t16_interleave_every) > 1
            and (640, 8) in eff_calib_ms
            and (512, 16) in eff_calib_ms
        ):
            p_s5_t16 = 1.0 / float(spec.stage5_t16_interleave_every)
            eff_calib_ms[(640, 8)] = (
                (1.0 - p_s5_t16) * float(eff_calib_ms[(640, 8)])
                + p_s5_t16 * float(eff_calib_ms[(512, 16)])
            )
        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s),
            eff_calib_ms,
            curriculum,
            sprint_dense_cooldown_frac=0.0,
        )

    # ---- Phase 2: Fresh Seed=42 Iso-Time Training Run ----
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    if spec.use_gluon_sm103:
        clear_gluon_sm103_caches()
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack = build_gen9_lossv2_stack(
        arm,
        total_steps=total_steps,
        device=device,
        seed=seed,
        use_s16_decoder=use_s16_decoder,
        use_g9_s3_okls=use_g9_s3_okls,
    )
    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion: VOSLossGen9V2 = stack["criterion"]
    occ_brier_w_buf: torch.Tensor = stack["occ_brier_w_buf"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    if teardown_refs is not None:
        teardown_refs.append((raw_model, optimizer, zclip))
    averagers: HexaAveragerAdapter = stack["averagers"]
    has_step_async = hasattr(optimizer, "step_async")

    pref = _build_r14_prefetcher(
        train_manifest,
        batch_size=4,
        device=device,
        seed=seed,
        augment=augment,
        load_siblings=spec.load_siblings,
        scale_jitter_prob=spec.scale_jitter_prob,
        scale_jitter_range=spec.scale_jitter_range,
        zoom_out_mean_pad=spec.zoom_out_mean_pad,
        use_b1_longstride_aug=bool(spec.use_b1_longstride_aug),
        b1_cfg=b1_cfg,
        compile_gpu_aug=bool(spec.b1_compile_gpu_aug and spec.use_b1_longstride_aug),
    )
    b1_patch_report = getattr(pref, "_b1_patch_report", None)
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
    stage5_polish_step_idx = 0
    stage5_640_t8_steps = 0
    stage5_t16_interleave_steps = 0
    t16_ref_stage = next((s for s in curriculum.stages if bool(s.use_synth_t16)), None)
    ldist_active_steps = 0
    proto_active_steps = 0
    flicker_active_steps = 0
    occ_brier_active_steps = 0
    q8_active_steps = 0
    occ_brier_vals: list[float] = []
    prev_progress: float | None = None
    prev_img_size: int | None = None

    stage_step_ms: dict[str, list[float]] = {}
    stage_steady_recompiles: dict[str, int] = {}
    stage_seen_steps: dict[str, int] = {}
    stage_lock_compile: dict[str, int] = {}
    losses: list[float] = []
    loss_spike_count = 0
    zclip_clipped_gpu = torch.zeros((), device=device, dtype=torch.int64)
    b1_dist_nonempty_gpu = torch.zeros((), device=device, dtype=torch.int64)

    weight_rms_start = measure_optimizer_group_weight_rms(optimizer)
    weight_rms_mid: dict[str, float] | None = None
    weight_rms_pre_cd: dict[str, float] | None = None
    opt_wave6_cg_pre_cd: dict[str, int] | None = None

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            apply_annealed_loss_scalars(criterion.base_criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)
            cur_lw = _apply_gen9_staged_loss_weights(criterion, spec, progress, int(cur_st.img_size))
            cur_ldist_w = cur_lw["ldist_w"]

            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                ring_reset_events.append(_reset_gen9_trunk_rings(raw_model))
            prev_img_size = int(cur_st.img_size)

            aug_p = compute_stationary_r14_aug_params(
                curriculum,
                progress,
                base_aug=GEN8B_BASE_AUG,
                scale_jitter_prob=spec.scale_jitter_prob,
                aug_cooldown_frac=spec.aug_cooldown_frac,
                aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                base_empty_max_logit_weight=float(spec.base_empty_max_logit_weight),
                empty_logit_cooldown_floor=spec.empty_logit_cooldown_floor,
            )
            if hasattr(criterion.base_criterion, "set_empty_max_logit_weight"):
                criterion.base_criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if augment and hasattr(pref, "set_aug_probs"):
                set_kw: dict[str, Any] = dict(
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
                    scale_jitter_prob=float(aug_p["scale_jitter_prob"]),
                )
                if spec.use_b1_longstride_aug:
                    b1_p = compute_b1_cooldown_probs(
                        progress,
                        aug_cooldown_frac=spec.aug_cooldown_frac,
                        aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                        mode=spec.b1_mode,
                        peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                    )
                    set_kw["b1_longstride_prob"] = float(b1_p["b1_longstride_prob"])
                    set_kw["b1_occ_prob"] = float(b1_p["b1_occ_prob"])
                    set_kw["b1_dist_paste_prob"] = float(b1_p["b1_dist_paste_prob"])
                pref.set_aug_probs(**set_kw)

            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                weight_rms_pre_cd = measure_optimizer_group_weight_rms(optimizer)
                if spec.use_opt_wave6:
                    opt_wave6_cg_pre_cd = _inspect_opt_wave6_cg_counts(optimizer)
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = _apply_gen9_cooldown_bf16(raw_model, optimizer)
                in_bf16_cooldown = True
            prev_progress = progress

            if (
                cur_st.is_polish
                and int(cur_st.img_size) >= 640
                and int(spec.stage5_t16_interleave_every) > 1
                and t16_ref_stage is not None
            ):
                stage5_polish_step_idx += 1
                if (stage5_polish_step_idx % int(spec.stage5_t16_interleave_every)) == 0:
                    batch, meta = _next_stage_batch_upsample_safe(
                        adapter, t16_ref_stage, return_metadata=True, force_synth=True
                    )
                    synth_t16_steps += 1
                    stage5_t16_interleave_steps += 1
                else:
                    batch, meta = _next_stage_batch_upsample_safe(adapter, cur_st, return_metadata=True)
                    stage5_640_t8_steps += 1
            else:
                batch, meta = _next_stage_batch_upsample_safe(adapter, cur_st, return_metadata=True)
                if cur_st.use_synth_t16:
                    if meta is not None:
                        synth_t16_steps += 1
                    else:
                        stage3_native_t8_steps += 1
                elif int(cur_st.img_size) >= 640:
                    stage5_640_t8_steps += 1

            dist_m = getattr(batch, "distractor_mask", None)
            if dist_m is not None and spec.use_b1_longstride_aug:
                b1_dist_nonempty_gpu += (dist_m > 0.5).any().to(torch.int64)
            if cur_ldist_w > 0.0 and dist_m is not None:
                ldist_active_steps += 1
            if cur_lw["proto_w"] > 0.0 and dist_m is not None:
                proto_active_steps += 1
            if cur_lw["flicker_mask_w"] > 0.0 or cur_lw["flicker_occ_w"] > 0.0:
                flicker_active_steps += 1

            c_step_before = dynamo_compile_count()
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            optimizer.zero_grad(set_to_none=True)
            fwd_kw = build_model_forward_kwargs(
                raw_model, batch, return_aux=True, progress=progress, meta=meta
            )
            occ_brier_t: torch.Tensor | None = None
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
                l_q8_t, _, q8_ok = _compute_optional_q8_loss(
                    spec=spec,
                    out=out,
                    target_masks=batch.target_masks,
                    distractor_mask=dist_m,
                    valid_frame_mask=batch.valid_frame_mask,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    cur_ldist_w=cur_ldist_w,
                    return_metrics=False,
                )
                if l_q8_t is not None:
                    loss = loss + l_q8_t
                    if q8_ok:
                        q8_active_steps += 1
                if spec.occ_brier_weight > 0.0:
                    occ_brier_t = compute_occ_brier_loss(
                        out.get("occ_logits"),
                        batch.target_masks,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        sample_weights=batch.sample_weights,
                    )
                    loss = loss + occ_brier_w_buf * occ_brier_t
            loss.backward()
            zclip.clip(raw_model.parameters())
            zclip_clipped_gpu += (zclip.clip_scale.reshape(()) < 0.999999).to(torch.int64)
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            averagers.update(step, progress=progress)

            ev1.record()
            ev1.synchronize()
            step_ms = float(ev0.elapsed_time(ev1))
            step_new_compiles = int(dynamo_compile_count() - c_step_before)
            sz_cur = int(batch.frames.shape[-1])
            t_cur = int(batch.frames.shape[1])
            skey = f"{sz_cur}_T{t_cur}"
            loss_f = float(loss.detach().item())
            if occ_brier_t is not None:
                occ_brier_active_steps += 1
                occ_brier_vals.append(float(occ_brier_t.detach().item()))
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
                    stage_steady_recompiles[skey] = stage_steady_recompiles.get(skey, 0) + step_new_compiles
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
    opt_wave6_cg_post_cd = _inspect_opt_wave6_cg_counts(optimizer) if spec.use_opt_wave6 else None
    zclip_clip_count = int(zclip_clipped_gpu.item())
    zclip_clip_frac_pct = round(100.0 * float(zclip_clip_count) / float(max(1, total_steps)), 3)
    b1_distractor_nonempty_steps = int(b1_dist_nonempty_gpu.item())
    g9a6_learned_scalars = _extract_g9a6_learned_scalars(raw_model) if spec.use_g9a6_pillar else None

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})
    gluon_compiled_tags = (
        sorted({str(k[0]) for k in get_gluon_sm103_compiled_kernels() if isinstance(k, tuple) and k})
        if spec.use_gluon_sm103
        else []
    )

    # Clean eval prep: guarantee pure BF16 + plain eager VOSLoss!
    _apply_gen9_cooldown_bf16(raw_model, optimizer=None)
    eval_criterion = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(criterion)).to(device)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val (`live` + all 7 `HexaPowerEMASWA` tags) + `Eval-v2`/`Eval-v3`/`B4.3` + `T=16`/`Eval-v3.5` ----
    dual_val_res = None
    composed_and_tta_res = None
    eval_v3_res = None
    eval_v3_b43_res = None
    eval_v3_pure_640_primary_res = None
    t16_eval_res = None
    t16_tta_eval_res = None
    eval_v35_t16_res = None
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

        def _run_with_tag(tag: str, fn: Any) -> Any:
            if tag != "live" and tag in active_tags:
                with averagers.swap_in_tag(tag) as swapped:
                    if swapped:
                        return fn()
            return fn()

        if _HAS_GEN9_EVAL_V3 and _evaluate_gen9_eval_v3_manifest is not None:
            # Apply reversible 640^2 SIREN coord_step=1/31 strictly for Eval-v3 MS640 + B4.3!
            siren_patched = False
            if _patch_siren_640_coord_step is not None:
                _patch_siren_640_coord_step(raw_model)
                siren_patched = True
            try:
                def _run_eval_v3_for_tag(
                    tag: str,
                    manifest: str | Path,
                    *,
                    ms_w512: float = 0.35,
                    ms_w640: float = 0.65,
                ) -> dict[str, Any]:
                    assert _evaluate_gen9_eval_v3_manifest is not None
                    return _run_with_tag(
                        tag,
                        lambda: _evaluate_gen9_eval_v3_manifest(
                            raw_model,
                            manifest,
                            device=device,
                            batch_size=val_batch_size,
                            max_batches=val_max_batches,
                            eval_v3_conf_tta=True,
                            eval_v3_ms640_tta=bool(siren_patched),
                            enable_roi_guard4=True,
                            enable_chunk1_cache_share=True,
                            ms_w512=float(ms_w512),
                            ms_w640=float(ms_w640),
                        ),
                    )

                eval_v3_res = {
                    "best_pri_tag": best_pri_tag,
                    "best_cust_tag": best_cust_tag,
                    "primary": _run_eval_v3_for_tag(best_pri_tag, primary_val_manifest),
                    "custom": _run_eval_v3_for_tag(best_cust_tag, custom_val_manifest),
                }
                if spec.eval_v3_b43:
                    if not _HAS_GEN9_EVAL_V3_B43_AND_V35 or _evaluate_eval_v3_b43_manifest is None or _EvalV3B43Config is None:
                        raise RuntimeError(f"{arm}: Eval-v3 B4.3 requested but evaluator unavailable!")
                    b43_cfg = _EvalV3B43Config()
                    pri_b43_512 = _run_with_tag(
                        best_pri_tag,
                        lambda: _evaluate_eval_v3_b43_manifest(
                            raw_model,
                            primary_val_manifest,
                            mode="production",
                            device=device,
                            batch_size=val_batch_size,
                            max_batches=val_max_batches,
                            use_ms640=False,
                            use_s2l=True,
                            cfg=b43_cfg,
                        ),
                    )
                    pri_b43_ms640 = _run_with_tag(
                        best_pri_tag,
                        lambda: _evaluate_eval_v3_b43_manifest(
                            raw_model,
                            primary_val_manifest,
                            mode="production",
                            device=device,
                            batch_size=val_batch_size,
                            max_batches=val_max_batches,
                            use_ms640=bool(siren_patched),
                            use_s2l=True,
                            cfg=b43_cfg,
                        ),
                    )
                    cust_b43_ms640 = _run_with_tag(
                        best_cust_tag,
                        lambda: _evaluate_eval_v3_b43_manifest(
                            raw_model,
                            custom_val_manifest,
                            mode="production",
                            device=device,
                            batch_size=val_batch_size,
                            max_batches=val_max_batches,
                            use_ms640=bool(siren_patched),
                            use_s2l=True,
                            cfg=b43_cfg,
                        ),
                    )
                    pri_v3_512_jf = float(
                        eval_v3_res["primary"]["eval_v3_heads"]["eval_v3_conf_tta_full_hmm_v2"]["jf"]
                    )
                    pri_v3_ms640_jf = float(
                        eval_v3_res["primary"]["eval_v3_heads"]["eval_v3_ms640_tta_full_hmm_v2"]["jf"]
                    )
                    cust_v3_ms640_jf = float(
                        eval_v3_res["custom"]["eval_v3_heads"]["eval_v3_ms640_tta_full_hmm_v2"]["jf"]
                    )
                    eval_v3_b43_res = {
                        "best_pri_tag": best_pri_tag,
                        "best_cust_tag": best_cust_tag,
                        "primary_512": pri_b43_512,
                        "primary_ms640": pri_b43_ms640,
                        "custom_ms640": cust_b43_ms640,
                        "deltas_vs_eval_v3_b42_pp": {
                            "primary_512_b43_vs_rz2": round(
                                100.0 * (float(pri_b43_512["eval_v3_b43_hmm_v2_jf"]) - pri_v3_512_jf), 4
                            ),
                            "primary_ms640_b43_vs_rz2": round(
                                100.0 * (float(pri_b43_ms640["eval_v3_b43_hmm_v2_jf"]) - pri_v3_ms640_jf), 4
                            ),
                            "custom_ms640_b43_vs_rz2": round(
                                100.0 * (float(cust_b43_ms640["eval_v3_b43_hmm_v2_jf"]) - cust_v3_ms640_jf), 4
                            ),
                        },
                    }
                if spec.eval_pure_640_primary and siren_patched:
                    eval_v3_pure_640_primary_res = {
                        "best_pri_tag": best_pri_tag,
                        "ms_w512": 0.0,
                        "ms_w640": 1.0,
                        "primary": _run_eval_v3_for_tag(
                            best_pri_tag,
                            primary_val_manifest,
                            ms_w512=0.0,
                            ms_w640=1.0,
                        ),
                    }
            finally:
                if siren_patched and _unpatch_siren_640_coord_step is not None:
                    _unpatch_siren_640_coord_step(raw_model)
        else:
            def _eval_v2_for_tag(tag: str, manifest: str | Path) -> dict[str, Any]:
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
                "primary": _eval_v2_for_tag(best_pri_tag, primary_val_manifest),
                "custom": _eval_v2_for_tag(best_cust_tag, custom_val_manifest),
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

        if spec.eval_v35_t16:
            if not _HAS_GEN9_EVAL_V3_B43_AND_V35 or _evaluate_eval_v35_t16_comparator is None or _EvalV35T16Config is None:
                raise RuntimeError(f"{arm}: Eval-v3.5 T=16 requested but evaluator unavailable!")
            eval_v35_t16_res = {
                "best_pri_tag": best_pri_tag,
                "primary": _run_with_tag(
                    best_pri_tag,
                    lambda: _evaluate_eval_v35_t16_comparator(
                        raw_model,
                        val_split=t16_pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                        cfg=_EvalV35T16Config(),
                    ),
                ),
            }

        eval_recompiles = int(dynamo_compile_count() - c_before_eval)
        cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache_after_eval - cache_before_eval)

    wall_s = time.perf_counter() - t_wall0
    stage_medians = {k: round(statistics.median(v), 3) for k, v in stage_step_ms.items() if v}
    tiny_summary = _extract_tiny_object_summary(dual_val_res) if dual_val_res is not None else None
    speed_hw_audits = _audit_speed_registries_for_spec(spec)
    _validate_speed_hw_audits(arm, speed_hw_audits)

    result: dict[str, Any] = _to_jsonable(
        {
            "arm": arm,
            "short": spec.short,
            "description": spec.description,
            "preset": spec.preset,
            "layer_pattern": list(spec.layer_pattern),
            "trunk_mode": "gen9_q1_v2_hybrid_skipA_s15b",
            "init_img_size": int(spec.init_img_size),
            "use_s16_decoder": bool(stack["stack_info"]["use_s16_decoder"]),
            "use_g9_s3_okls": bool(stack["stack_info"]["optimizer_stack"]["use_g9_s3_okls"]),
            "use_s17_pure_lossless": bool(spec.use_s17_pure_lossless),
            "use_s18_pure_lossless": bool(spec.use_s18_pure_lossless),
            "use_opt_wave6": bool(spec.use_opt_wave6),
            "opt_wave6_cg_pre_cd": opt_wave6_cg_pre_cd,
            "opt_wave6_cg_post_cd": opt_wave6_cg_post_cd,
            "speed_hw_audits": speed_hw_audits,
            "require_fixed_fp8_sdpa_bwd": bool(spec.require_fixed_fp8_sdpa_bwd),
            "fp8_sdpa_bwd_gate": fp8_sdpa_bwd_gate,
            "use_hyena_640_wave10": bool(stack["stack_info"]["use_hyena_640_wave10"]),
            "use_gluon_sm103": bool(spec.use_gluon_sm103),
            "gluon_sm103": stack["stack_info"]["gluon_sm103"],
            "gluon_compiled_tags": gluon_compiled_tags,
            "expect_ps4x": bool(spec.expect_ps4x),
            "model_kwargs": dict(spec.model_kwargs),
            "use_b1_longstride_aug": bool(spec.use_b1_longstride_aug),
            "b1_config": _to_jsonable(b1_cfg),
            "b1_patch_report": _to_jsonable(b1_patch_report),
            "b1_distractor_nonempty_steps": int(b1_distractor_nonempty_steps),
            "use_g9a6_pillar": bool(spec.use_g9a6_pillar),
            "q8_aux_weight": float(spec.q8_aux_weight),
            "q8_dist_weight": float(spec.q8_dist_weight),
            "q8_active_steps": int(q8_active_steps),
            "g9a6_learned_scalars": _to_jsonable(g9a6_learned_scalars),
            "occ_brier_weight": float(spec.occ_brier_weight),
            "occ_pos_weight": float(spec.occ_pos_weight),
            "base_empty_max_logit_weight": float(spec.base_empty_max_logit_weight),
            "empty_logit_cooldown_floor": spec.empty_logit_cooldown_floor,
            "stage5_t16_interleave_every": int(spec.stage5_t16_interleave_every),
            "occ_brier_active_steps": int(occ_brier_active_steps),
            "tail20_mean_occ_brier": (
                round(sum(occ_brier_vals[-20:]) / max(1, len(occ_brier_vals[-20:])), 5)
                if occ_brier_vals
                else None
            ),
            "loss_kernel": (
                "vos_loss_gen9_v2_over_q4_plus_occ_brier"
                if spec.occ_brier_weight > 0.0
                else "vos_loss_gen9_v2_over_q4"
            ),
            "averager_mode": "hexa_power_ema_swa_gen9_cd10",
            "averager_summary": averagers.get_summary(),
            "ldist_active_steps": int(ldist_active_steps),
            "proto_active_steps": int(proto_active_steps),
            "flicker_active_steps": int(flicker_active_steps),
            "aug_cooldown_frac": float(spec.aug_cooldown_frac),
            "aug_cooldown_end_frac": float(spec.aug_cooldown_end_frac),
            "temporal_stride_prob": 0.0,
            "wd_regime_tag": spec.wd_regime_tag,
            "curriculum": str(spec.curriculum_name),
            "schedule": str(spec.schedule_name),
            "use_trunk_cudagraph": False,
            "trunk_cudagraph_wrappers": int(_count_trunk_cudagraph_wrappers(raw_model)),
            "norm_counts": stack["norm_counts"],
            "stack_info": stack["stack_info"],
            "compliance": stack["compliance"],
            "fp8_info": stack["fp8_info"],
            "opt_hyperparams": stack["opt_hyperparams"],
            "resolved_opt_hparams": stack["resolved_opt_hparams"],
            "horizon_law": {
                "actual_T": compute_horizon_law_shrinkage(
                    total_steps,
                    lr=float(stack["resolved_opt_hparams"]["lr"]),
                    mlp_lr=float(stack["resolved_opt_hparams"]["mlp_lr"]),
                    aux_conv_lr=float(stack["resolved_opt_hparams"]["aux_conv_lr"]),
                    aux_lr=float(stack["resolved_opt_hparams"]["aux_lr"]),
                    attn_wd=float(stack["resolved_opt_hparams"]["attn_wd"]),
                    mlp_wd=float(stack["resolved_opt_hparams"]["mlp_wd"]),
                    aux_conv_wd=float(stack["resolved_opt_hparams"]["aux_conv_wd"]),
                    embed_wd=float(stack["resolved_opt_hparams"]["embed_wd"]),
                ),
                "schedule_integrals": analyze_schedule_integrals(sched, total_steps=total_steps),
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
            "stage5_640_t8_steps": int(stage5_640_t8_steps),
            "stage5_t16_interleave_steps": int(stage5_t16_interleave_steps),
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
            "eval_v3": eval_v3_res,
            "eval_v3_b43": eval_v3_b43_res,
            "eval_v3_pure_640_primary": eval_v3_pure_640_primary_res,
            "tiny_object_summary": tiny_summary,
            "t16_eval": t16_eval_res,
            "t16_tta_eval": t16_tta_eval_res,
            "eval_v35_t16": eval_v35_t16_res,
        }
    )
    result["domain_focus_summary"] = _extract_focus_metrics(result)
    result["comparison_vs_g8b_arm4"] = build_comparison_vs_anchor(result, DEFAULT_G8B_ARM4_ANCHOR_JSON)
    result["comparison_vs_g9_arm1"] = build_comparison_vs_anchor(result, DEFAULT_G9_ARM1_ANCHOR_JSON)
    if arm != G9_LOSSV2_ARM1:
        result["comparison_vs_g9_lossv2_arm1"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM1_ANCHOR_JSON
        )
    if arm != G9_LOSSV2_ARM2:
        result["comparison_vs_g9_lossv2_arm2"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM2_ANCHOR_JSON
        )
    if arm != G9_LOSSV2_ARM4:
        result["comparison_vs_g9_lossv2_arm4"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON
        )
    if arm in (
        G9_LOSSV2_ARM8,
        G9_LOSSV2_ARM8_600S,
        G9_LOSSV2_ARM9,
        G9_LOSSV2_ARM10,
        G9_LOSSV2_ARM11A,
        G9_LOSSV2_ARM11B,
        G9_LOSSV2_ARM11C,
        G9_LOSSV2_ARM11D,
        G9_LOSSV2_ARM12A,
        G9_LOSSV2_ARM13,
    ):
        result["comparison_vs_g9_lossv2_arm7"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON
        )
        result["comparison_vs_g9_arm4_nobrier"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON
        )
    if arm in (
        G9_LOSSV2_ARM8_600S,
        G9_LOSSV2_ARM9,
        G9_LOSSV2_ARM10,
        G9_LOSSV2_ARM11A,
        G9_LOSSV2_ARM11B,
        G9_LOSSV2_ARM11C,
        G9_LOSSV2_ARM11D,
        G9_LOSSV2_ARM12A,
        G9_LOSSV2_ARM13,
    ):
        result["comparison_vs_g9_lossv2_arm8"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON
        )
    if arm in (G9_LOSSV2_ARM9, G9_LOSSV2_ARM10):
        result["comparison_vs_g9_lossv2_arm5"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM5_ANCHOR_JSON
        )
    if arm == G9_LOSSV2_ARM10:
        result["comparison_vs_g9_lossv2_arm9"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM9_ANCHOR_JSON
        )
    if arm in (G9_LOSSV2_ARM11A, G9_LOSSV2_ARM11B, G9_LOSSV2_ARM11C):
        result["comparison_vs_g9_lossv2_arm10"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM10_ANCHOR_JSON
        )
    if arm in (G9_LOSSV2_ARM11B, G9_LOSSV2_ARM11C):
        result["comparison_vs_g9_lossv2_arm11a"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM11A_ANCHOR_JSON
        )
    if arm == G9_LOSSV2_ARM11D:
        result["comparison_vs_g9_lossv2_arm8_600s"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM8_600S_ANCHOR_JSON
        )
        result["comparison_vs_g9_lossv2_arm11b"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON
        )
    if arm == G9_LOSSV2_ARM12A:
        result["comparison_vs_g9_lossv2_arm11b"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON
        )
        result["comparison_vs_g9_lossv2_arm11d"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM11D_ANCHOR_JSON
        )
        result["comparison_vs_g9_arm9_unhold"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_ARM9_UNHOLD_ANCHOR_JSON
        )
    if arm == G9_LOSSV2_ARM13:
        result["comparison_vs_g9_arm9b_iso1390"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_ARM9B_ISO1390_ANCHOR_JSON
        )
        result["comparison_vs_g9_arm9_unhold"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_ARM9_UNHOLD_ANCHOR_JSON
        )
        result["comparison_vs_g9_lossv2_arm12a"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM12A_ANCHOR_JSON
        )
    if arm in (G9_LOSSV2_ARM8_600S, G9_LOSSV2_ARM11D):
        result["comparison_vs_q1_arm4_600s"] = build_comparison_vs_anchor(
            result, DEFAULT_Q1_ARM4_600S_ANCHOR_JSON
        )
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track 2 Gen 9A Loss v2 + HexaPowerEMASWA + Q1-v2 Hybrid (+ S16/S17/S18/G9-S3/OptW6/640^2/Brier/B1/g9a_6/600s) DDP-Native A/B."
    )
    p.add_argument(
        "--arm",
        type=str,
        default="arm4",
        help=(
            "Arm name/alias: arm1 (bundled), arm2 (L_dist v2 only), arm3 (staged proto/flicker), "
            "arm4 (S16+G9-S3 on Arm 2), arm5 (640^2 Stage-4 polish + hyena_640_wave10 on Arm 4), "
            "arm6 (clean g9a_3 cosWSD 0.35 + OccHead-v2 Brier 0.25 on Arm 4), "
            "arm7 (g9a_1 B1 online long-stride aug p_b1=0.50 on Arm 4), "
            "arm8 (Chimera: g9a_1 B1 p_b1=0.40 + g9a_6 GDN2-Freeze/SAMURAI/Triton-Q8, occ_brier=0 on Arm 4), "
            "arm8_600s (Crown-Jewel 600s walnut-Horizon Super-Chimera Flagship w/ #798 Dynamic Horizon-Law WDs), "
            "arm9 (Super-Chimera 640^2 Stage-4 Polish + empty_max_logit floor 0.25 + occ_pos_weight=0.60), "
            "arm10 (P0 Law #4 Cure: 5-Stage 512_T16 -> 640_T8+512_T16 Super-Chimera + empty_floor=0.25, occ_pos=0.75), "
            "arm11a (Arm 8 Chimera + 4c32638 Blackwell sm_103 Gluon + empty_floor=0.25 on PS4x; HOLD per c894017), "
            "arm11b (Unconfounded 1-var Arm 8 Chimera on walnut 60.19% 2-Tap + PtrBank w/ full S16, NO Gluon, empty_floor=None), "
            "arm11c (Unconfounded 1-var empty_max_logit 0.35->0.25 on clean 44.20% Arm 8 PS4x, NO Gluon), "
            "arm11d (600.0s walnut-Horizon 2-Tap + PtrBank Super-Chimera Flagship w/ #798 Dynamic Horizon-Law WDs, NO Gluon), "
            "arm12a (180.0s 2-Tap + PtrBank Super-Chimera + Pure-Lossless S17 + S18 + Opt Wave-6 + clean cosWSD(0.35) + Eval-v3 B4.3 & Eval-v3.5 T=16, NO Gluon), "
            "arm13 (Post-a077ac9 + fixed FP8 SDPA bwd champion re-baseline: c56de53 Arm 8 + S17 + S18 + 79a303c Gluon v2 + Opt Wave-6, gated by require_fixed_fp8_sdpa_bwd=True), "
            "or all (--dry-run only)."
        ),
    )
    p.add_argument(
        "--use-s16-decoder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override Gen 9 S16 decoder (`gen9_decoder_2tap_ic2_fast`); defaults to arm spec (True on arm4).",
    )
    p.add_argument(
        "--use-g9-s3-okls",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override Gen 9 G9-S3 8-chunk OKLS staggered refresh (`rf=32, c=8`); defaults to arm spec (True on arm4).",
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU meta/CPU readiness audit.")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 smoke (256/384/512 T=8/16 + Loss v2 + Hexa + CD + eval).")
    p.add_argument("--steps", type=int, default=None, help="Fixed step count (overrides --budget-s).")
    p.add_argument(
        "--budget-s",
        type=float,
        default=None,
        help="Iso-time budget in seconds (defaults to arm spec: 180.0s for Arms 1-8, 600.0s for arm8_600s).",
    )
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
        res = run_gen9_lossv2_dry_run_audit(
            args.arm,
            use_s16_decoder=args.use_s16_decoder,
            use_g9_s3_okls=args.use_g9_s3_okls,
        )
    elif args.smoke:
        if str(args.arm).strip().lower() == "all":
            raise ValueError("Run strictly 1 arm per gpu_lock.sh hold (pass --arm arm4)!")
        res = run_gen9_lossv2_gpu_smoke(
            args.arm,
            seed=args.seed,
            use_s16_decoder=args.use_s16_decoder,
            use_g9_s3_okls=args.use_g9_s3_okls,
        )
    else:
        if str(args.arm).strip().lower() == "all":
            raise ValueError("Run strictly 1 arm per gpu_lock.sh hold (pass --arm arm4)!")
        res = run_gen9_lossv2_iso_time(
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
            use_s16_decoder=args.use_s16_decoder,
            use_g9_s3_okls=args.use_g9_s3_okls,
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
