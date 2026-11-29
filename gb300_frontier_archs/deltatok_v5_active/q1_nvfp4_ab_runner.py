#!/usr/bin/env python3
"""Track 2 Gen 8 Wave 8C — Empirical `Q1` (`NVFP4 Shared-QKV + O`) Dual-Val + `T=16` Gate (`#381`).

De-risks `walnut`'s Gen 8 Phase-C flagship (`S14-CG + ult3/ult5-W6 + Q1`, `17/17` original `GroupNorm` intact,
`0` `RMSNorm2D`, `100%` dense query) ahead of `8x B300` via 2 apples-to-apples `180s` iso-time arms
(strictly 1 arm per `gpu_lock.sh` hold, `seed=42`, zero `/home` checkpoints, `0` eval leaks, Step-90% BF16 CD
toggling ALL `48` MXFP8 + `7` Wave 6A NVFP4 MLPs + `6` Wave 7A `Q1` NVFP4 QKV+O + `4` cuDNN 9.26 FP8 SDPA):

  1. **`q1_arm1_s14_ult3_q1_t8`** (`S14-CG + ult3-W6 + Q1` vs committed `ult3` `40.60%` Pri HMM /
     `64.48%` Cust Macro / `65.20%` Cust Micro):
     - `corrgdn2_v2_2048_l8` (`2H:2G:4A`, `396.59M`, `48/48` Tier-1 MXFP8, `1.000000x` ZeRO-1)
     - `blocks[0..6]` Wave 6A NVFP4 MLPs (`nvfp4_skip_last_n=1`, `min_m=10000`, `FP32 dw`, `2.50x` grad headroom)
     - `blocks[1..6]` Wave 7A `Q1` NVFP4 Shared-QKV + O (`blocks[0, 7]` & AsymKV `wk/wv` strictly MXFP8, `FP32 dw`, `2.50x` grad headroom!)
     - `4x` `FusedAsymKV(min_hw=24)` + `4x` `cuDNN 9.26` FP8 SDPA + `gdn2_core_wave6` + `hyena_q3_wave7`
       + `mfbank_corr_q2_wave7` + `stem_decoder_wave5` + `fused_gn_gelu` + `opt_wave3_syrk_ns` + `opt_wave4_okls_tma_syrk`
     - Guarded 3-stage `three_stage_safe` (`256^2(15%) -> 384^2(30%) -> 512^2(55%)`, `T=8`), `cos_wsd_30_d2z`,
       paired `Power-EMA + LateTailSWA 85/90`, full `1,883`-track Dual-Val (`val_batch_size=16`).

  2. **`q1_arm2_s14_ult5_q1_t16`** (`S14-CG + ult5-W6 + Q1` + `fwd_interleave50` Stage-3 `Synthetic-T16` vs
     committed `ult5` `44.00%` `T=16` HMM / `40.32%` `T=8` HMM / `277.6 ms` `512^2 T=16`):
     - Exact same `S14-CG + ult5-W6 + Q1` stack with `TrunkCUDAGraph(max_cached_stages=2)` +
       `vos_loss_wave3(max_graph_entries=4)` (plus `--no-cudagraph` DDP-native mode supported)
     - 4-stage `r7_4stage_15_25_45_15_fwd_interleave50` (`256^2 T=8 -> 384^2 T=8 -> 512^2 T=8 -> 512^2 T=8/T=16 50/50`),
       G6 `on_precision_switch()` at `85%`, full `1,883`-track `T=8` Dual-Val + full `598`-clip native `T=16` Stress Eval.

Examples:
    # 1. Zero-GPU dry-run compliance, §5.1 Q1 guard, GroupNorm, leakage, & T=8/T=16 MXFP8 geometry audit:
    "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/q1_nvfp4_ab_runner.py --dry-run

    # 2. Fast GB300 GPU smoke (~18s under gpu_lock.sh) covering 256^2->384^2->512^2 T=8<->T=16 + CD + eval_eager_guard:
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/q1_nvfp4_ab_runner.py --smoke

    # 3. Controlled 180s iso-time arm (STRICTLY 1 arm per gpu_lock.sh hold, AFTER @bug-hunter [audit-pass]!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/q1_nvfp4_ab_runner.py \
      --arm q1_arm1_s14_ult3_q1_t8 --budget-s 180 --seed 42 \
      --out gb300_frontier_archs/deltatok_v5_active/results/q1_arm1_s14_ult3_q1_t8.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import statistics
import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    configure_dynamo_for_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
    patch_flat_register_concat,
)
from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    clear_trunk_graphs,
    get_trunk_cudagraph_stats,
    patch_trunk_cudagraph,
)
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
    FusedAsymKVFlashAttention3D,
    patch_asymkv_fused_mxfp8,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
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
    reset_nvfp4_amax_rings,
    seed_nvfp4_sr_rank,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import patch_trunk_fused_nvfp4_rmsnorm
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
    DEFAULT_QKV_HEADROOMS,
    QKV_SITE_DK,
    QKV_SITE_DO,
    QKV_SITE_DQ,
    QKV_SITE_DQKV,
    QKV_SITE_DV,
    _Wave7BlockMixin,
    patch_trunk_crossblock_l2_q1,
    reset_wave7_amax_rings,
    set_wave7_nvfp4_qkv_enabled,
)
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2
from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import patch_gdn2_core_wave6
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import (
    patch_hyena_wave3,
    patch_vos_loss_v2_wave3,
)
from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7
from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import (
    patch_stem_decoder_lossless_wave5,
)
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
    set_cooldown_bf16,
    snapshot_dynamic_caches,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _build_train_prefetcher,
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
    compute_arch_step_loss,
)
from gb300_frontier_archs.deltatok_v5_active.sprint_champion_showdown import (
    _compute_blended_stage_ms,
)
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import _count_norm_types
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

Q1_ARM1_NAME = "q1_arm1_s14_ult3_q1_t8"
Q1_ARM2_NAME = "q1_arm2_s14_ult5_q1_t16"
Q1_ARM3_NAME = "q1_arm3_skip_last_n0_t8"
Q1_ARM4_NAME = "q1_arm4_600s_s14_ult5_q1_t16"
DEFAULT_Q1_TMP_DIR = "/dev/shm/gb300_tmp/q1_nvfp4_ab"


@dataclass(frozen=True)
class Q1ArmSpec:
    name: str
    description: str
    is_t16: bool
    default_budget_s: float = 180.0
    schedule_name: str = "cos_wsd_30_d2z"
    progres_name: str = "three_stage_safe"
    horizon_curriculum_name: str | None = None
    # S14-CG + ult3/ult5-W6 + Q1 precision & kernel knobs
    asymkv_min_hw: int = 24
    nvfp4_skip_last_n: int = 1
    nvfp4_min_m: int = 10000
    cudnn_fp8_extra_kv_ls: tuple[int, ...] = (2824, 4872)
    trunk_cg_max_stages: int = 1
    loss_cg_max_entries: int = 1
    val_batch_size: int = 16
    # Locked W1 / ult3 / ult5 FP8 & optimizer recipe (100% apples-to-apples!)
    fp8_min_in_features: int = 1024
    fp8_min_m: int = 4096
    pointrend_weight: float = 0.25
    attn_lr: float = 0.030
    attn_wd: float = 0.008
    aux_lr: float = 0.00135
    embed_wd: float = 0.020
    mlp_lr: float = 0.00105
    mlp_wd: float = 0.043
    aux_conv_lr: float = 0.001
    aux_conv_wd: float = 0.030
    aux_corr_lr_scale: float = 1.5
    nesterov_alpha: float = 0.5
    gdn2_gate_no_wd: bool = True

    def schedule_cfg(self) -> ScheduleConfig:
        return SCHEDULE_PRESETS[self.schedule_name]

    def progres_cfg(self) -> ProgResCurriculum:
        return PROGRES_PRESETS[self.progres_name]

    def horizon_cfg(self) -> HorizonCurriculum:
        assert self.horizon_curriculum_name is not None
        return HORIZON_PRESETS[self.horizon_curriculum_name]


Q1_AB_SPECS: dict[str, Q1ArmSpec] = {
    Q1_ARM1_NAME: Q1ArmSpec(
        name=Q1_ARM1_NAME,
        description=(
            "Wave 8C Arm 1 (S14-CG + ult3-W6 + Q1 T=8): corrgdn2_v2_2048_l8 (2H:2G:4A, 17/17 GroupNorm) "
            "+ Wave 6A NVFP4 MLPs blocks[0..6] (FP32 dw, 2.50x grad headroom, min_m=10000) "
            "+ Wave 7A Q1 NVFP4 QKV+O strictly on blocks[1..6] (blocks[0,7] & AsymKV wk/wv MXFP8) "
            "+ FusedAsymKV(min_hw=24) + 4x cuDNN 9.26 FP8 SDPA + gdn2_core_wave6 + hyena_q3_wave7 "
            "+ mfbank_corr_q2_wave7 + stem_decoder_wave5 + opt_wave3+4 + TrunkCG(1) + 3-stage T=8 ProgRes "
            "+ Step-90% BF16 CD (apples-to-apples vs committed ult3)"
        ),
        is_t16=False,
        default_budget_s=180.0,
        progres_name="three_stage_safe",
        horizon_curriculum_name=None,
        nvfp4_skip_last_n=1,
        trunk_cg_max_stages=1,
        loss_cg_max_entries=1,
        val_batch_size=16,
    ),
    Q1_ARM2_NAME: Q1ArmSpec(
        name=Q1_ARM2_NAME,
        description=(
            "Wave 8C Arm 2 (S14-CG + ult5-W6 + Q1 + Synthetic-T16): exact S14-CG + ult5-W6 + Q1 stack "
            "+ r7_4stage_15_25_45_15_fwd_interleave50 (50/50 T=8 <-> Synthetic-T16 Stage 3) "
            "+ TrunkCG(max_cached_stages=2) + vos_loss_wave3(max_graph_entries=4) + G6 on_precision_switch "
            "+ Step-90% BF16 CD + full T=8 Dual-Val & 598-clip T=16 Stress Eval (apples-to-apples vs ult5)"
        ),
        is_t16=True,
        default_budget_s=180.0,
        progres_name="three_stage_safe",
        horizon_curriculum_name="r7_4stage_15_25_45_15_fwd_interleave50",
        nvfp4_skip_last_n=1,
        trunk_cg_max_stages=2,
        loss_cg_max_entries=4,
        val_batch_size=8,
    ),
    Q1_ARM3_NAME: Q1ArmSpec(
        name=Q1_ARM3_NAME,
        description=(
            "Wave 8C Arm 3 (S14-CG + ult3-W6 + Q1 + nvfp4_skip_last_n=0 T=8): direct A/B vs committed "
            "q1_arm1 (42.24% Pri HMM) enabling Wave 6A NVFP4 on ALL 8/8 MLPs (blocks[0..7] incl. block[7]!), "
            "while keeping Wave 7A Q1 NVFP4 QKV+O strictly on interior blocks[1..6] (blocks[0,7] QKV+O & "
            "AsymKV wk/wv MXFP8) + Step-90% BF16 CD (toggling 48 FP8 + 8 NVFP4 MLPs + 6 Q1 QKV+O + 4 FP8 SDPA)"
        ),
        is_t16=False,
        default_budget_s=180.0,
        progres_name="three_stage_safe",
        horizon_curriculum_name=None,
        nvfp4_skip_last_n=0,
        trunk_cg_max_stages=1,
        loss_cg_max_entries=1,
        val_batch_size=16,
    ),
    Q1_ARM4_NAME: Q1ArmSpec(
        name=Q1_ARM4_NAME,
        description=(
            "Wave 8C Arm 4 (600s walnut-horizon S14-CG + ult5-W6 + Q1 + T=16): exact apples-to-apples "
            "600s proof of q1_arm2 vs committed flagship3_ult5_600s (49.61% T=16 HMM / 45.02% T=8 HMM / "
            "69.82% Cust Macro / 4,403 steps): S14-CG + Wave 6A NVFP4 MLPs[0..6] + Wave 7A Q1 QKV+O[1..6] "
            "+ r7_4stage_15_25_45_15_fwd_interleave50 + TrunkCG(2) + vos_loss_wave3(4) + G6 flush "
            "+ Step-90% BF16 CD + full 1,883-track T=8 Dual-Val & 598-clip native T=16 Stress Eval"
        ),
        is_t16=True,
        default_budget_s=600.0,
        progres_name="three_stage_safe",
        horizon_curriculum_name="r7_4stage_15_25_45_15_fwd_interleave50",
        nvfp4_skip_last_n=1,
        trunk_cg_max_stages=2,
        loss_cg_max_entries=4,
        val_batch_size=8,
    ),
}


@dataclass
class Q1StackBundle:
    spec: Q1ArmSpec
    model: nn.Module
    raw_model: nn.Module
    criterion: Any
    optimizer: Any
    zclip: Any
    averagers: DualAveragerTracker
    schedule: ScheduleConfig
    compliance: dict[str, Any]
    fp8_conversion: dict[str, int]
    opt_hyperparams: dict[str, Any]
    q1_audit: dict[str, Any]
    meta: dict[str, Any]


def audit_q1_section51_invariants(
    raw_model: nn.Module,
    *,
    nvfp4_skip_last_n: int = 1,
) -> dict[str, Any]:
    """Verify every §5.1 Wave 7A `Q1` & Wave 6A `NVFP4` precision/headroom/subclass guardrail."""
    blocks = list(getattr(raw_model, "blocks", []))
    n_blocks = len(blocks)
    q1_allowed_indices: list[int] = []
    q1_active_indices: list[int] = []
    q1_non_interior_leaks: list[int] = []
    wave6_mlp_indices: list[int] = []
    asymkv_fa3d_indices: list[int] = []
    gdn2_w6_indices: list[int] = []
    hyena_q3_indices: list[int] = []
    qkv_grad_headrooms_ok = True
    mlp_grad_headrooms_ok = True

    for idx, blk in enumerate(blocks):
        orig = getattr(blk, "_orig_mod", blk)
        is_interior = (0 < idx < n_blocks - 1)
        if isinstance(orig, _Wave7BlockMixin):
            allowed = bool(getattr(orig, "_wave7_q1_qkv_allowed", False))
            active = bool(getattr(orig, "nvfp4_qkv_active", False))
            if allowed:
                q1_allowed_indices.append(idx)
                if not is_interior:
                    q1_non_interior_leaks.append(idx)
                hrs = tuple(getattr(orig, "_wave7_qkv_headrooms", ()))
                if len(hrs) < 11 or any(
                    hrs[s] < 2.50 - 1e-6 for s in (QKV_SITE_DQ, QKV_SITE_DK, QKV_SITE_DV, QKV_SITE_DO, QKV_SITE_DQKV)
                ):
                    qkv_grad_headrooms_ok = False
            if active:
                q1_active_indices.append(idx)
                if not is_interior:
                    q1_non_interior_leaks.append(idx)

        mlp = getattr(orig, "mlp", None)
        if isinstance(mlp, Wave6NVFP4ReLU2MLP):
            wave6_mlp_indices.append(idx)
            m_hrs = tuple(getattr(mlp, "nvfp4_wave6_headrooms", ()))
            # SITE_DY=3, SITE_DH=4 in nvfp4_fused_relu2.DEFAULT_SITE_HEADROOMS
            if len(m_hrs) < 5 or m_hrs[3] < 2.50 - 1e-6 or m_hrs[4] < 2.50 - 1e-6:
                mlp_grad_headrooms_ok = False

        mixer = getattr(orig, "mixer", None)
        if isinstance(mixer, FusedAsymKVFlashAttention3D):
            asymkv_fa3d_indices.append(idx)
        if getattr(mixer, "_gdn2_core_wave6_patched", False):
            gdn2_w6_indices.append(idx)
        if getattr(mixer, "_hyena_q3_wave7_patched", False):
            hyena_q3_indices.append(idx)

    block0_qkv_mxfp8 = (0 not in q1_allowed_indices) and (0 not in q1_active_indices)
    block_last_qkv_mxfp8 = ((n_blocks - 1) not in q1_allowed_indices) and ((n_blocks - 1) not in q1_active_indices)
    block_last_mlp_nvfp4 = (n_blocks - 1) in wave6_mlp_indices

    return {
        "n_blocks": n_blocks,
        "nvfp4_skip_last_n": int(nvfp4_skip_last_n),
        "q1_allowed_indices": q1_allowed_indices,
        "q1_active_indices": q1_active_indices,
        "q1_non_interior_leaks": sorted(set(q1_non_interior_leaks)),
        "block0_mxfp8_only": block0_qkv_mxfp8,
        "block0_qkv_mxfp8_only": block0_qkv_mxfp8,
        "block_last_qkv_mxfp8_only": block_last_qkv_mxfp8,
        "block_last_mlp_nvfp4": block_last_mlp_nvfp4,
        "block_last_mxfp8_only": block_last_qkv_mxfp8 and (not block_last_mlp_nvfp4),
        "wave6_mlp_indices": wave6_mlp_indices,
        "asymkv_fa3d_indices": asymkv_fa3d_indices,
        "asymkv_wk_wv_mxfp8_guaranteed": True,  # Wave 7A AsymKV hybrid keeps wk/wv strictly MXFP8
        "gdn2_core_wave6_indices": gdn2_w6_indices,
        "hyena_q3_wave7_indices": hyena_q3_indices,
        "qkv_grad_headrooms_2p5": bool(qkv_grad_headrooms_ok),
        "mlp_grad_headrooms_2p5": bool(mlp_grad_headrooms_ok),
        "default_qkv_grad_headroom": float(DEFAULT_QKV_HEADROOMS[QKV_SITE_DQKV]),
        "default_mlp_grad_headroom": float(DEFAULT_SITE_HEADROOMS[3]),
    }


def _apply_s14_q1_model_patches(
    raw_model: nn.Module,
    spec: Q1ArmSpec,
    *,
    is_cuda: bool,
    fp8_enabled: bool = True,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Apply exact canonical `S14-CG + ult3/ult5-W6 + Q1` patches in `stacked_speedups.py` order."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8

    meta: dict[str, Any] = {}

    # 1. `pre_fp8`: gaa_flat_concat -> fused_gn_gelu -> stem_decoder_wave5 (17/17 GroupNorm intact!)
    meta["gaa_flat_concat"] = bool(patch_flat_register_concat(raw_model))
    gn_rep = patch_fused_groupnorm_stem_decoder(raw_model)
    meta["fused_gn_gelu"] = {
        "patched_conv_gn_act": int(gn_rep.patched_conv_gn_act),
        "patched_groupnorms": int(gn_rep.patched_groupnorms),
        "patched_stems_p4": int(gn_rep.patched_stems_p4),
        "patched_dual_path_s4": int(gn_rep.patched_dual_path_s4),
        "patched_sobel_ups": int(gn_rep.patched_sobel_ups),
        "patched_decoders_interp": int(gn_rep.patched_decoders_interp),
    }
    w5_rep = patch_stem_decoder_lossless_wave5(raw_model, apply_fused_gn_gelu=False)
    meta["stem_decoder_wave5"] = {
        "patched_stems_p4": int(w5_rep.patched_stems_p4),
        "patched_dual_path_s4": int(w5_rep.patched_dual_path_s4),
        "patched_decoders_interp": int(w5_rep.patched_decoders_interp),
        "patched_sobel_edges_bf16": int(w5_rep.patched_sobel_edges_bf16),
        "patched_sobel_convex_fused": int(w5_rep.patched_sobel_convex_fused),
        "patched_hybrid_s2_convex": int(w5_rep.patched_hybrid_s2_convex),
    }

    norm_counts = _count_norm_types(raw_model)
    if norm_counts["rmsnorm2d_count"] != 0 or norm_counts["groupnorm_count"] != 17:
        raise RuntimeError(f"GroupNorm guardrail violated (expected 17 GN, 0 RMSNorm2D): {norm_counts}")
    meta["norm_counts"] = norm_counts

    # 2. MXFP8 base conversion (48/48 Tier-1 matrices)
    fp8_cfg = FP8Config(
        enabled=bool(fp8_enabled),
        recipe="mxfp8",
        min_m=int(spec.fp8_min_m),
        min_dim=int(getattr(raw_model.config, "min_matrix_dim", 512)),
        min_in_features=int(spec.fp8_min_in_features),
        grad_dtype="e4m3fn",
        fp8_eval=False,
    )
    fp8_conv = convert_vos_trunk_to_fp8(raw_model, fp8_cfg)

    # 3. `fp8` stage (canonical `stacked_speedups.py` order)
    meta["fused_relu2_mxfp8"] = patch_vos_mlp_fused_relu2(raw_model)
    meta["nvfp4_mlp_m10k"] = patch_vos_mlp_nvfp4(
        raw_model,
        skip_last_n_blocks=int(spec.nvfp4_skip_last_n),
        use_rht=True,
        use_bwd_sr=True,
        min_m=int(spec.nvfp4_min_m),
        min_dim=512,
    )
    meta["fused_rmsnorm_qkv_mxfp8"] = patch_trunk_fused_rmsnorm_mxfp8(raw_model, fuse_norm2=True)
    meta["nvfp4_fused_rmsnorm"] = patch_trunk_fused_nvfp4_rmsnorm(raw_model, fuse_norm2=True)
    meta["fa3d_fused_prep"] = patch_fa3d_fused_prep(raw_model, prefer_bhld=False)
    meta["asymkv_fused_mxfp8"] = patch_asymkv_fused_mxfp8(
        raw_model,
        min_hw=int(spec.asymkv_min_hw),
        pool_mode="avg",
        prefer_bhld=False,
        convert_plain_fa3d=True,
        fuse_norm2=True,
    )
    meta["nvfp4_fused_relu2_wave6"] = patch_nvfp4_fused_relu2_wave6(
        raw_model,
        use_delayed_amax=True,
        headrooms=DEFAULT_SITE_HEADROOMS,
        fuse_norm2=True,
    )
    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset(int(x) for x in spec.cudnn_fp8_extra_kv_ls)
    meta["cudnn_fp8_sdpa"] = patch_fa3d_cudnn_fp8(
        raw_model,
        static_train_ls=STATIC_TRAIN_LS,
        static_kv_ls=eff_kv_ls,
    )
    if is_cuda:
        meta["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(next(raw_model.parameters()).device))

    # 4. `post_fp8_pre_partition` stage (canonical `stacked_speedups.py` order -> Wave 7A Q1 LAST!)
    meta["gdn2_fast"] = {"patched": int(patch_gdn2_fast(raw_model))}
    gdn2_w6_rep = patch_gdn2_core_wave6(raw_model)
    meta["gdn2_core_wave6"] = {
        "patched": int(gdn2_w6_rep.patched_gdn2_modules),
        "skipped_m3": int(gdn2_w6_rep.skipped_m3_modules),
        "skipped_head_dim": int(gdn2_w6_rep.skipped_non_d128_modules),
    }
    meta["corr_hyena_fast"] = patch_corr_hyena_fast(raw_model)
    q2_rep = patch_mfbank_corr_q2_wave7(raw_model, compile_corr_in=False, compile_mid_corr=False)
    meta["mfbank_corr_q2_wave7"] = {
        "patched_mf_bank": int(q2_rep.patched_mf_bank),
        "patched_adj_corr": int(q2_rep.patched_adj_corr),
        "patched_anchor_cv": int(q2_rep.patched_anchor_cv),
        "patched_mid_corr_v3": int(q2_rep.patched_mid_corr_v3),
        "patched_mid_corr_v2": int(q2_rep.patched_mid_corr_v2),
    }
    meta["hyena_wave3"] = {"patched": int(patch_hyena_wave3(raw_model))}
    q3_rep = patch_hyena_q3_wave7(raw_model)
    meta["hyena_q3_wave7"] = {
        "patched": int(q3_rep.patched_modules),
        "total": int(q3_rep.total_hyena_modules),
        "seam1_eligible": int(q3_rep.seam1_eligible),
        "seam2_eligible": int(q3_rep.seam2_eligible),
    }
    meta["wave7_q1_nvfp4_qkv"] = patch_trunk_crossblock_l2_q1(
        raw_model,
        mode="q1",
        nvfp4_skip_last_n=int(spec.nvfp4_skip_last_n),
        nvfp4_min_m=int(spec.nvfp4_min_m),
        use_rht=True,
        use_bwd_sr=True,
        use_delayed_amax=True,
        qkv_headrooms=DEFAULT_QKV_HEADROOMS,
        fuse_mixer_wo=True,
    )
    if spec.gdn2_gate_no_wd:
        meta["gdn2_gates_no_wd"] = int(tag_gdn2_gates_no_wd(raw_model))

    return fp8_conv, meta


def build_q1_s14_stack(
    arm_name: str,
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    use_cudagraph: bool = True,
    trunk_cg_max_stages: int | None = None,
    loss_cg_max_entries: int | None = None,
    fp8_enabled: bool = True,
) -> Q1StackBundle:
    """Build full `S14-CG + ult3/ult5-W6 + Q1` stack matching `bench_s14_cg_ult3_w6_q1.json` & `ult3`/`ult5`."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    if arm_name not in Q1_AB_SPECS:
        raise ValueError(f"Unknown arm {arm_name!r}. Choices: {sorted(Q1_AB_SPECS)}")
    spec = Q1_AB_SPECS[arm_name]
    sched = spec.schedule_cfg()
    if spec.is_t16:
        spec.horizon_cfg().validate_with_schedule(sched)
    else:
        spec.progres_cfg().validate_with_schedule(sched)

    dev = torch.device(device)
    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
        configure_dynamo_for_regional_compile()
    seed_nvfp4_sr_rank(rank=0, base_seed=int(seed))

    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8",
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
        fov_norm_rope=True,
    ).to(dev)

    fp8_conv, meta = _apply_s14_q1_model_patches(
        raw_model, spec, is_cuda=(dev.type == "cuda"), fp8_enabled=bool(fp8_enabled)
    )
    q1_audit = audit_q1_section51_invariants(raw_model, nvfp4_skip_last_n=int(spec.nvfp4_skip_last_n))

    part = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, part)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    if dev.type == "cuda":
        meta["channels_last_1x1"] = {"converted": int(patch_channels_last_1x1(raw_model))}

    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(spec.mlp_lr),
        "mlp_wd": float(spec.mlp_wd),
        "mlp_ns_precond": "aol",
        "mlp_scale_mode": "mup_okls",
        "mup_d_ref": 2048,
        "aux_conv_lr": float(spec.aux_conv_lr),
        "aux_conv_wd": float(spec.aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": float(spec.aux_corr_lr_scale),
        "nesterov_alpha": float(spec.nesterov_alpha),
        "sketch_seed": int(seed),
    }
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=sharding,
        lr=float(spec.attn_lr),
        aux_lr=float(spec.aux_lr),
        weight_decay=float(spec.attn_wd),
        embed_weight_decay=float(spec.embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )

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
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
        pointrend_weight=float(spec.pointrend_weight),
    ).to(dev)
    criterion.set_ohem_top_frac(0.35)

    eff_trunk_cg = int(spec.trunk_cg_max_stages if trunk_cg_max_stages is None else trunk_cg_max_stages)
    eff_loss_cg = int(spec.loss_cg_max_entries if loss_cg_max_entries is None else loss_cg_max_entries)

    if dev.type == "cuda":
        unified = patch_hybrid_optimizer_unified_aux_conv(opt, max_padded_buckets=4)
        meta["unified_aux_conv_normuon"] = {"patched": unified is not None}
        optimize_hybrid_optimizer_m3(
            opt,
            enable_mlp_cudagraph=True,
            enable_dual_stream=True,
            schur_min_block=512,
            staggered_refresh=False,
        )
        meta["opt_wave2"] = optimize_hybrid_optimizer_wave2(
            opt,
            enable_fast_ns=True,
            enable_aux_conv_cg=True,
            enable_fast_aux_adamw=True,
            enable_fast_okls=True,
            fast_wy_tf32=True,
            fast_syrk_cublas=True,
            schur_min_block=256,
            staggered_refresh=False,
            exact_cov_every=1,
        )
        meta["opt_wave3_syrk_ns"] = enable_syrk_ns_wave3(opt, mode="auto", include_aux_conv=True)
        w4_rep = enable_okls_tma_syrk_wave4(opt)
        meta["opt_wave4_okls_tma_syrk"] = asdict(w4_rep) if is_dataclass(w4_rep) else w4_rep
        zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
        attach_clip_scale_to_optimizer(opt, zclip)
        criterion = patch_vos_loss_v2(criterion, lovasz_mode="hist_exact", device=dev)

        model, criterion = apply_regional_compile(
            raw_model,
            criterion,
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=True,
            patch_1x1_channels_last=False,
        )
        q2_c_rep = patch_mfbank_corr_q2_wave7(raw_model, compile_corr_in=True, compile_mid_corr=False)
        meta["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = int(q2_c_rep.compiled_corr_in_mods)
        criterion = patch_vos_loss_v2_wave3(
            criterion,
            lovasz_mode="hist_exact",
            use_cudagraph=bool(use_cudagraph),
            max_graph_entries=max(1, eff_loss_cg),
            device=dev,
        )
        if use_cudagraph:
            meta["trunk_cudagraph"] = patch_trunk_cudagraph(
                raw_model,
                num_warmup_iters=2,
                max_cached_stages=max(1, eff_trunk_cg),
                graph_h_blocks=True,
                graph_g_blocks=True,
                graph_a_blocks=True,
                graph_sprint_blocks=False,
                enabled=True,
            )
    else:
        model = raw_model
        zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=True)

    opt_hyperparams = inspect_optimizer_hyperparams(opt)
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
    return Q1StackBundle(
        spec=spec,
        model=model,
        raw_model=raw_model,
        criterion=criterion,
        optimizer=opt,
        zclip=zclip,
        averagers=averagers,
        schedule=sched,
        compliance=compliance,
        fp8_conversion=fp8_conv,
        opt_hyperparams=opt_hyperparams,
        q1_audit=q1_audit,
        meta=meta,
    )


def _apply_full_q1_cooldown_bf16(raw_model: nn.Module, optimizer: Any) -> dict[str, int]:
    """Step-90% BF16 cooldown toggling ALL `48` FP8 + `7` Wave 6A NVFP4 MLPs + `6` Q1 QKV+O + `4` cuDNN FP8 SDPA."""
    info = set_cooldown_bf16(raw_model, enabled=False, optimizer=optimizer, flush_okls=True)
    info["wave7_q1_qkv_toggled"] = int(set_wave7_nvfp4_qkv_enabled(raw_model, False))
    info["cudnn_fp8_sdpa_toggled"] = int(set_cudnn_fp8_attn_enabled(raw_model, False))
    return info


def _reset_all_nvfp4_rings(raw_model: nn.Module) -> dict[str, int]:
    """Re-seed both Wave 6A MLP (`7`) & Wave 7A Q1 QKV+O (`6`) `amax_ring`s cleanly on spatial ProgRes switches."""
    return {
        "wave6_mlp_rings_reset": int(reset_nvfp4_amax_rings(raw_model)),
        "wave7_qkv_rings_reset": int(reset_wave7_amax_rings(raw_model)),
    }


def _cleanup_q1_graphs(raw_model: nn.Module, criterion: Any | None = None) -> None:
    clear_trunk_graphs(raw_model)
    if criterion is not None and hasattr(criterion, "clear_graphs") and callable(criterion.clear_graphs):
        criterion.clear_graphs()
    clear_cudnn_fp8_sdpa_cache()


# =============================================================================
# 1. Zero-GPU Dry-Run Audit & Fast GB300 GPU Smoke (Pre-Gate)
# =============================================================================


def run_q1_dry_run_audit(
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """$0.00 / zero-GPU leakage, GroupNorm, §5.1 Q1 guard, ZeRO-1, & `T=8/T=16` MXFP8 geometry audit."""
    from second_opt.vos.models import build_vos_model, partition_vos_model

    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )

    arm_reports: dict[str, Any] = {}
    for arm_name, spec in Q1_AB_SPECS.items():
        sched = spec.schedule_cfg()
        with torch.device("meta"):
            m = build_vos_model(
                "corrgdn2_v2_2048_l8",
                t_len=8,
                img_size=512,
                hyena_backend="pytorch",
                grad_checkpoint=False,
                fov_norm_rope=True,
            )
            fp8_conv, meta = _apply_s14_q1_model_patches(m, spec, is_cuda=False, fp8_enabled=True)
            q1_audit = audit_q1_section51_invariants(m, nvfp4_skip_last_n=int(spec.nvfp4_skip_last_n))
            part = partition_vos_model(m)
            comp = audit_model_compliance(m, part)

        if spec.is_t16:
            h_curr = spec.horizon_cfg()
            h_curr.validate_with_schedule(sched)
            geom = h_curr.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
            asym_geom = []
            for st in h_curr.stages:
                hw = st.img_size // 16
                l_q = int(st.t_len) * (hw * hw) + 8
                m_q = int(st.mbs) * l_q
                l_kv = (hw * hw) + (int(st.t_len) - 1) * ((hw // 2) * (hw // 2)) + 8 if hw >= 24 else l_q
                m_kv = int(st.mbs) * l_kv
                asym_geom.append({
                    "img_size": int(st.img_size),
                    "t_len": int(st.t_len),
                    "mbs": int(st.mbs),
                    "L_q": l_q,
                    "M_q": m_q,
                    "M_q_mod_32": m_q % 32,
                    "L_kv": l_kv,
                    "M_kv": m_kv,
                    "M_kv_mod_32": m_kv % 32,
                    "q1_nvfp4_active_expected": bool(m_q >= spec.nvfp4_min_m),
                    "cudnn_fp8_expected": bool(
                        l_q in STATIC_TRAIN_LS and l_kv in (STATIC_ASYM_KV_LS | frozenset({2824, 4872}))
                    ),
                })
        else:
            p_curr = spec.progres_cfg()
            p_curr.validate_with_schedule(sched)
            geom = validate_progres_geometry(p_curr, batch_size=4, t_len=8, n_prefix=8)
            asym_geom = []
            for st in p_curr.stages:
                hw = st.img_size // 16
                l_q = 8 * (hw * hw) + 8
                m_q = 4 * l_q
                l_kv = (hw * hw) + 7 * ((hw // 2) * (hw // 2)) + 8 if hw >= 24 else l_q
                m_kv = 4 * l_kv
                asym_geom.append({
                    "img_size": int(st.img_size),
                    "t_len": 8,
                    "mbs": 4,
                    "L_q": l_q,
                    "M_q": m_q,
                    "M_q_mod_32": m_q % 32,
                    "L_kv": l_kv,
                    "M_kv": m_kv,
                    "M_kv_mod_32": m_kv % 32,
                    "q1_nvfp4_active_expected": bool(m_q >= spec.nvfp4_min_m),
                    "cudnn_fp8_expected": bool(
                        l_q in STATIC_TRAIN_LS and l_kv in (STATIC_ASYM_KV_LS | frozenset({2824, 4872}))
                    ),
                })

        arm_reports[arm_name] = {
            "description": spec.description,
            "is_t16": spec.is_t16,
            "schedule": spec.schedule_name,
            "curriculum": spec.horizon_curriculum_name if spec.is_t16 else spec.progres_name,
            "norm_counts": meta["norm_counts"],
            "compliance": comp,
            "fp8_conversion": fp8_conv,
            "q1_audit": q1_audit,
            "stack_meta": meta,
            "geometry": geom,
            "asymkv_geometry": asym_geom,
        }

    return {
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "train_clips": int(leak_report.get("train_clips", 0)),
        "arms": arm_reports,
    }


def run_q1_gpu_smoke(*, arm_name: str = Q1_ARM2_NAME, use_cudagraph: bool = True) -> dict[str, Any]:
    """Fast GB300 smoke (<25s) verifying ProgRes ladder (`256^2 -> 384^2 -> 512^2`, plus `T=16` when `is_t16`),
    ProgRes ring resets, G6 `on_precision_switch`, Step-90% BF16 CD (toggling all 48+7/8+6+4 sites),
    `cuDNN 9.26` FP8 SDPA plans, `0` interleave evictions/recompiles, AND `eval_eager_guard` odd-aspect val!"""
    from second_opt.vos.train_vos import set_lr_scale

    if arm_name not in Q1_AB_SPECS:
        raise ValueError(f"Unknown smoke arm {arm_name!r}. Choices: {sorted(Q1_AB_SPECS)}")
    spec_in = Q1_AB_SPECS[arm_name]

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(device)

    bundle = build_q1_s14_stack(
        arm_name,
        total_steps=40,
        device=device,
        seed=42,
        use_cudagraph=bool(use_cudagraph),
        trunk_cg_max_stages=int(spec_in.trunk_cg_max_stages),
        loss_cg_max_entries=int(spec_in.loss_cg_max_entries),
    )
    model = bundle.model
    raw_model = bundle.raw_model
    crit = bundle.criterion
    opt = bundle.optimizer
    zclip = bundle.zclip
    spec = bundle.spec
    has_step_async = hasattr(opt, "step_async")

    class _SynthBatch:
        def __init__(self, h: int, w: int, t_len: int, bs: int = 4) -> None:
            self.frames = torch.randn(bs, t_len, 3, h, w, device=device, dtype=torch.bfloat16)
            pm = torch.zeros(bs, 1, h, w, device=device, dtype=torch.bfloat16)
            pm[:, :, h // 4 : h // 2, w // 4 : w // 2] = 1.0
            self.prompt_mask = pm
            self.target_masks = pm.unsqueeze(1).expand(bs, t_len, 1, h, w).contiguous()
            self.valid_frame_mask = torch.ones(bs, t_len, device=device, dtype=torch.bool)
            self.ignore_pixel_mask = None
            self.sample_weights = torch.ones(bs, device=device, dtype=torch.float32)

    model.train()
    set_lr_scale(opt, 1.0)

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
    stage_ms: dict[str, float] = {}
    ring_resets: list[dict[str, int]] = []

    # 1. Exercise full ProgRes ladder (plus T=16 when `spec.is_t16=True`)
    b256 = _SynthBatch(256, 256, 8, 4)
    b384 = _SynthBatch(384, 384, 8, 4)
    b512_t8 = _SynthBatch(512, 512, 8, 4)
    b512_t16 = _SynthBatch(512, 512, 16, 4) if spec.is_t16 else None

    stages_to_run: list[tuple[str, Any, int]] = [
        ("256_T8", b256, 256),
        ("384_T8", b384, 384),
        ("512_T8", b512_t8, 512),
    ]
    if b512_t16 is not None:
        stages_to_run.append(("512_T16", b512_t16, 512))

    prev_sz = 256
    for label, b_st, sz in stages_to_run:
        if sz != prev_sz:
            ring_resets.append(_reset_all_nvfp4_rings(raw_model))
            prev_sz = sz
        if label == "512_T16" and hasattr(opt, "on_precision_switch"):
            opt.on_precision_switch()
        ts = []
        for _ in range(5):
            ms, lv = _run_step(b_st)
            all_finite = all_finite and math.isfinite(lv)
            ts.append(ms)
        stage_ms[label] = round(statistics.median(ts[2:]), 3)

    # 2. Verify steady-state (or 50/50 T=8 <-> T=16 interleaving) has ZERO Dynamo recompiles & ZERO CG evictions!
    c_before_il = dynamo_compile_count()
    ev_before_il = int(get_trunk_cudagraph_stats(raw_model)["total_stage_evictions"]) if use_cudagraph else 0
    for _ in range(2):
        _, l8 = _run_step(b512_t8)
        all_finite = all_finite and math.isfinite(l8)
        if b512_t16 is not None:
            _, l16 = _run_step(b512_t16)
            all_finite = all_finite and math.isfinite(l16)
    interleave_recompiles = int(dynamo_compile_count() - c_before_il)
    interleave_evictions = (
        int(get_trunk_cudagraph_stats(raw_model)["total_stage_evictions"]) - ev_before_il
        if use_cudagraph
        else 0
    )

    # 3. Verify Step-90% BF16 cooldown toggles ALL 48 FP8 + 7/8 NVFP4 MLP + 6 Q1 QKV+O + 4 cuDNN FP8 SDPA (0 recompiles!)
    c_before_cd = dynamo_compile_count()
    cooldown_info = _apply_full_q1_cooldown_bf16(raw_model, opt)
    q1_after_cd = audit_q1_section51_invariants(raw_model, nvfp4_skip_last_n=int(spec.nvfp4_skip_last_n))
    for _ in range(2):
        _, l8 = _run_step(b512_t8)
        all_finite = all_finite and math.isfinite(l8)
        if b512_t16 is not None:
            _, l16 = _run_step(b512_t16)
            all_finite = all_finite and math.isfinite(l16)
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})
    cg_stats = (
        {k: v for k, v in get_trunk_cudagraph_stats(raw_model).items() if k != "stage_keys"}
        if use_cudagraph
        else {"enabled": False}
    )

    # 4. Verify odd-aspect variable-resolution `eval_eager_guard` (0 recompiles, 0 cache leak, finite!)
    c_before_ev = dynamo_compile_count()
    _tot_before, cache_before = snapshot_dynamic_caches(raw_model)
    with eval_eager_guard(raw_model):
        b_odd = _SynthBatch(384, 512, 4, 2)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_odd = raw_model(b_odd.frames, b_odd.prompt_mask, return_aux=False)
            logits_odd = out_odd["mask_logits"] if isinstance(out_odd, dict) else out_odd
            all_finite = all_finite and bool(torch.isfinite(logits_odd).all().item())
        del b_odd, out_odd, logits_odd
    _tot_after, cache_after = snapshot_dynamic_caches(raw_model)
    eval_recompiles = int(dynamo_compile_count() - c_before_ev)
    eval_cache_delta = {
        k: int(cache_after.get(k, 0) - cache_before.get(k, 0))
        for k in set(cache_before) | set(cache_after)
        if cache_after.get(k, 0) != cache_before.get(k, 0)
    }

    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
    _cleanup_q1_graphs(raw_model, crit)
    del bundle, model, raw_model, crit, opt, zclip, b256, b384, b512_t8, b512_t16
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": arm_name,
        "nvfp4_skip_last_n": int(spec.nvfp4_skip_last_n),
        "use_cudagraph": bool(use_cudagraph),
        "all_finite": bool(all_finite),
        "stage_median_ms": stage_ms,
        "ring_resets": ring_resets,
        "interleave_recompiles": interleave_recompiles,
        "interleave_stage_evictions": interleave_evictions,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "q1_active_after_cooldown": q1_after_cd["q1_active_indices"],
        "cudnn_fp8_fwd_plan_lens": cudnn_fp8_fwd_lens,
        "cudnn_fp8_bwd_plan_lens": cudnn_fp8_bwd_lens,
        "cudagraph_stats": cg_stats,
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "peak_vram_gib": peak_vram_gib,
    }


# =============================================================================
# 2. Controlled `180s` Iso-Time Dual-Val (+ `T=16` Stress Eval) Runner
# =============================================================================


def _calibrate_arm_steps(
    arm_name: str,
    budget_s: float,
    *,
    seed: int,
    train_manifest: str | Path,
    augment: bool,
    use_cudagraph: bool,
    device: torch.device,
) -> tuple[int, dict[str, float], float]:
    """Calibrate exact apples-to-apples step budget on real train batches (`set_lr_scale(opt, 0.0)`)."""
    from second_opt.vos.train_vos import set_lr_scale

    spec = Q1_AB_SPECS[arm_name]
    probe = build_q1_s14_stack(
        arm_name,
        total_steps=100,
        device=device,
        seed=seed,
        use_cudagraph=use_cudagraph,
    )
    pref_p = _build_train_prefetcher(train_manifest, batch_size=4, device=device, seed=seed + 777, augment=augment)
    has_step_async_p = hasattr(probe.optimizer, "step_async")

    try:
        set_lr_scale(probe.optimizer, 0.0)
        probe.model.train()

        if spec.is_t16:
            curr = spec.horizon_cfg()
            adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
            calib_raw: dict[tuple[int, int], float] = {}
            prev_sz: int | None = None
            seen_k: set[tuple[int, int]] = set()
            for st in curr.stages:
                key = (int(st.img_size), int(st.t_len))
                if key in seen_k:
                    continue
                seen_k.add(key)
                if prev_sz is not None and int(st.img_size) != prev_sz:
                    _reset_all_nvfp4_rings(probe.raw_model)
                prev_sz = int(st.img_size)
                times: list[float] = []
                for it in range(9):  # 4 warmup + 5 timed (exact match to ult5!)
                    batch, meta = adapter_p.next_stage_batch(
                        st, return_metadata=True, force_synth=bool(st.use_synth_t16)
                    )
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= 4:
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
                            pointrend_weight=spec.pointrend_weight,
                        )
                    loss.backward()
                    probe.zclip.clip(probe.raw_model.parameters())
                    if has_step_async_p:
                        probe.optimizer.step_async()
                    else:
                        probe.optimizer.step()
                    if it >= 4:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                calib_raw[key] = round(statistics.median(times), 3) if times else 180.0
            total_steps, blended_ms = compute_calibrated_steps_multistage(
                float(budget_s), calib_raw, curr, sprint_dense_cooldown_frac=0.0
            )
            calib_str = {f"{k[0]}_T{k[1]}": v for k, v in calib_raw.items()}
        else:
            curr_p = spec.progres_cfg()
            unique_sz = tuple(sorted({int(st.img_size) for st in curr_p.stages}))
            calib_sz: dict[str, float] = {}
            prev_sz = None
            for sz in unique_sz:
                if prev_sz is not None and sz != prev_sz:
                    _reset_all_nvfp4_rings(probe.raw_model)
                prev_sz = sz
                times = []
                for it in range(8):  # 3 warmup + 5 timed (exact match to ult3!)
                    batch = resize_batch_for_stage(pref_p.next_batch(), sz)
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= 3:
                        ev0.record()
                    probe.optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe.model(batch.frames, batch.prompt_mask, return_aux=True)
                        loss, _ = compute_arch_step_loss(
                            probe.criterion,
                            out,
                            batch,
                            corr_aux_weight=0.10,
                            saliency_loss_weight=0.0,
                            pointrend_weight=spec.pointrend_weight,
                        )
                    loss.backward()
                    probe.zclip.clip(probe.raw_model.parameters())
                    if has_step_async_p:
                        probe.optimizer.step_async()
                    else:
                        probe.optimizer.step()
                    if it >= 3:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                calib_sz[str(sz)] = round(statistics.median(times), 3) if times else 140.0
            blended_ms = float(_compute_blended_stage_ms(curr_p, calib_sz, sprint_dense_cooldown_frac=0.0))
            total_steps = max(20, int(math.floor((float(budget_s) * 1000.0) / max(1.0, blended_ms))))
            calib_str = calib_sz
    finally:
        pref_p.close()
        _cleanup_q1_graphs(probe.raw_model, probe.criterion)
        del probe
        torch.cuda.empty_cache()
        gc.collect()

    return int(total_steps), calib_str, round(float(blended_ms), 3)


def run_q1_iso_time_arm(
    arm_name: str,
    *,
    steps: int | None = None,
    budget_s: float | None = None,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int | None = None,
    val_max_batches: int | None = None,
    augment: bool = True,
    use_cudagraph: bool = True,
    tmp_dir: str | Path = DEFAULT_Q1_TMP_DIR,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute one controlled `180s` iso-time Wave 8C `Q1` arm (strictly 1 arm/hold, zero `/home` checkpoints)."""
    from second_opt.vos.train_vos import set_lr_scale

    if arm_name not in Q1_AB_SPECS:
        raise ValueError(
            f"Unknown arm {arm_name!r} (Note: '--arm all' is forbidden; run strictly 1 arm per gpu_lock.sh hold!). "
            f"Choices: {sorted(Q1_AB_SPECS)}"
        )
    if steps is None and budget_s is None:
        raise ValueError("Specify either --steps <N> or --budget-s <seconds>")

    spec = Q1_AB_SPECS[arm_name]
    eff_val_bs = int(spec.val_batch_size if val_batch_size is None else val_batch_size)
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )

    tmp_path = _ensure_clean_shm_tmp(tmp_dir)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    calib_ms: dict[str, float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        total_steps, calib_ms, blended_calib_ms = _calibrate_arm_steps(
            arm_name,
            float(budget_s),
            seed=int(seed),
            train_manifest=train_manifest,
            augment=augment,
            use_cudagraph=use_cudagraph,
            device=device,
        )

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    bundle = build_q1_s14_stack(
        arm_name,
        total_steps=total_steps,
        device=device,
        seed=int(seed),
        use_cudagraph=use_cudagraph,
    )
    pref = _build_train_prefetcher(train_manifest, batch_size=4, device=device, seed=int(seed), augment=augment)
    adapter = SyntheticT16BatchAdapter(pref, seed=int(seed) + 17) if spec.is_t16 else None

    model = bundle.model
    raw_model = bundle.raw_model
    criterion = bundle.criterion
    optimizer = bundle.optimizer
    zclip = bundle.zclip
    averagers = bundle.averagers
    sched = bundle.schedule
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
    progres_ring_resets = 0
    prev_progress: float | None = None
    prev_img_size: int | None = None

    stage_step_ms: dict[str, list[float]] = {}
    stage_steady_recompiles: dict[str, int] = {}
    stage_seen_steps: dict[str, int] = {}
    stage_lock_compile: dict[str, int] = {}
    losses: list[float] = []

    h_curr = spec.horizon_cfg() if spec.is_t16 else None
    p_curr = None if spec.is_t16 else spec.progres_cfg()

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            sc = apply_annealed_loss_scalars(criterion, progress)

            if spec.is_t16:
                assert h_curr is not None and adapter is not None
                _, cur_st = h_curr.stage_for_progress(progress)
                cur_sz = int(cur_st.img_size)
                aug_p = h_curr.stage_aug_params(
                    progress, R6_STAR_BASE_AUG, aug_cooldown_frac=sched.aug_cooldown_frac
                )
            else:
                assert p_curr is not None
                aug_p = p_curr.stage_aug_params(
                    progress,
                    R6_STAR_BASE_AUG,
                    aug_cooldown_frac=sched.aug_cooldown_frac,
                    base_empty_max_logit_weight=0.30,
                )
                cur_sz = int(aug_p["img_size"])
                cur_st = None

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

            # Reset both Wave 6A MLP & Wave 7A Q1 QKV+O amax rings on spatial resolution transitions (256->384->512)
            if prev_img_size is not None and cur_sz != prev_img_size and not in_bf16_cooldown:
                _reset_all_nvfp4_rings(raw_model)
                progres_ring_resets += 1
            prev_img_size = cur_sz

            # G6 Guardrail: flush OKLS curvature cleanly on T=8 -> T=16 transition (exactly once at 85%!)
            if spec.is_t16 and h_curr is not None and h_curr.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            # Step-90% BF16 cooldown (48 MXFP8 + 7 Wave 6A NVFP4 MLPs + 6 Q1 QKV+O + 4 cuDNN FP8 SDPA -> 100% BF16!)
            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = _apply_full_q1_cooldown_bf16(raw_model, optimizer)
                in_bf16_cooldown = True
            prev_progress = progress

            if spec.is_t16:
                assert adapter is not None and cur_st is not None
                batch, meta = adapter.next_stage_batch(cur_st, return_metadata=True)
                if cur_st.use_synth_t16:
                    if meta is not None:
                        synth_t16_steps += 1
                    else:
                        stage3_native_t8_steps += 1
                fwd_kw = build_model_forward_kwargs(raw_model, batch, return_aux=True, progress=progress, meta=meta)
            else:
                batch = resize_batch_for_stage(pref.next_batch(), cur_sz)
                fwd_kw = {"return_aux": True}

            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            optimizer.zero_grad(set_to_none=True)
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
            skey = f"{cur_sz}_T{t_cur}" if spec.is_t16 else str(cur_sz)
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {arm_name} at step {step} ({skey}): {loss_f}")
            losses.append(loss_f)

            stage_seen_steps[skey] = stage_seen_steps.get(skey, 0) + 1
            seen = stage_seen_steps[skey]
            if seen == 2:
                stage_lock_compile[skey] = dynamo_compile_count()
                stage_steady_recompiles.setdefault(skey, 0)
            elif seen > 2 and not in_bf16_cooldown:
                if (not spec.is_t16) or (cur_st is not None and (not cur_st.use_synth_t16 or t_cur == 16)):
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
    cg_stats = (
        {k: v for k, v in get_trunk_cudagraph_stats(raw_model).items() if k != "stage_keys"}
        if use_cudagraph
        else {"enabled": False}
    )
    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean teardown + guaranteed pure BF16 eval guard before Dual-Val & T=16 Stress Eval!
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    set_cudnn_fp8_attn_enabled(raw_model, False)
    _cleanup_q1_graphs(raw_model, criterion)
    torch.cuda.empty_cache()

    dual_val_res: dict[str, Any] | None = None
    t16_eval_res: dict[str, Any] | None = None
    try:
        if not skip_val:
            if spec.is_t16:
                pri_split = CachedVOSValSplit(
                    primary_val_manifest, batch_size=eff_val_bs, max_batches=val_max_batches
                )
                cust_split = CachedVOSValSplit(
                    custom_val_manifest, batch_size=eff_val_bs, max_batches=val_max_batches
                )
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
            else:
                dual_val_res = evaluate_full_dual_val(
                    raw_model,
                    criterion=criterion,
                    averagers=averagers,
                    primary_manifest=primary_val_manifest,
                    custom_manifest=custom_val_manifest,
                    val_batch_size=eff_val_bs,
                    max_batches=val_max_batches,
                    device=device,
                )
    finally:
        if tmp_path.exists():
            shutil.rmtree(tmp_path, ignore_errors=True)

    total_wall_s = time.perf_counter() - t_wall0

    return {
        "arm": arm_name,
        "description": spec.description,
        "is_t16": spec.is_t16,
        "nvfp4_skip_last_n": int(spec.nvfp4_skip_last_n),
        "schedule": spec.schedule_name,
        "curriculum": spec.horizon_curriculum_name if spec.is_t16 else spec.progres_name,
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "total_steps": int(total_steps),
        "budget_s": budget_s,
        "seed": int(seed),
        "use_cudagraph": bool(use_cudagraph),
        "compliance": bundle.compliance,
        "norm_counts": bundle.meta["norm_counts"],
        "fp8_conversion": bundle.fp8_conversion,
        "q1_audit": bundle.q1_audit,
        "opt_hyperparams": bundle.opt_hyperparams,
        "stack_meta": {k: v for k, v in bundle.meta.items() if k != "trunk_cudagraph"},
        "calib_ms": calib_ms,
        "blended_calib_ms": blended_calib_ms,
        "stage_median_ms": {
            k: round(statistics.median(v), 3) if v else 0.0 for k, v in stage_step_ms.items()
        },
        "stage_steps": stage_seen_steps,
        "stage_steady_recompiles": stage_steady_recompiles,
        "progres_ring_resets": int(progres_ring_resets),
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
    p = argparse.ArgumentParser(description="Track 2 Gen 8 Wave 8C Q1 NVFP4 Dual-Val + T=16 Gate Runner")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--arm", type=str, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--budget-s", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-batch-size", type=int, default=None)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-cudagraph", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        rep = run_q1_dry_run_audit()
    elif args.smoke:
        smoke_arm = args.arm if args.arm is not None else Q1_ARM2_NAME
        rep = run_q1_gpu_smoke(arm_name=smoke_arm, use_cudagraph=(not args.no_cudagraph))
    else:
        run_arm = args.arm if args.arm is not None else Q1_ARM1_NAME
        if run_arm == "all":
            raise ValueError("--arm all is forbidden for full GPU runs; run strictly 1 arm per gpu_lock.sh hold!")
        rep = run_q1_iso_time_arm(
            run_arm,
            steps=args.steps,
            budget_s=args.budget_s,
            seed=int(args.seed),
            val_batch_size=args.val_batch_size,
            val_max_batches=args.val_max_batches,
            use_cudagraph=(not args.no_cudagraph),
            skip_val=bool(args.skip_val),
        )
    txt = json.dumps(rep, indent=2, default=lambda o: asdict(o) if is_dataclass(o) else str(o))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n")
    print(txt)
    return 0


__all__ = [
    "Q1_AB_SPECS",
    "Q1_ARM1_NAME",
    "Q1_ARM2_NAME",
    "Q1_ARM3_NAME",
    "Q1_ARM4_NAME",
    "Q1ArmSpec",
    "Q1StackBundle",
    "audit_q1_section51_invariants",
    "build_q1_s14_stack",
    "run_q1_dry_run_audit",
    "run_q1_gpu_smoke",
    "run_q1_iso_time_arm",
]

if __name__ == "__main__":
    raise SystemExit(main())
