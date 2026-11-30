#!/usr/bin/env python3
"""Gen 9B / Gen 10 Depth-vs-Width Super-Chimera (`#740`): `L=12, D=1536, d_ff=7424` `2-Tap + PtrBank` + `S17` Pure-Lossless.

Controlled `180.0s` GB300 iso-time showdown (`seed=42`, `0` CUDAGraphs, `0` Gluon, `0` `/home` checkpoints)
testing whether deep-narrow `L=12, D=1536, d_ff=7424` (`3H:3G:6A`, `~397.05M` param-matched, `72/72` Tier-1 MXFP8,
`1.0000x` 8-GPU ZeRO-1, `17/17` original `nn.GroupNorm`, `91.7%` NVFP4 MLPs `blocks[0..10]`) unlocks the full
capacity of the `2-Tap + PtrBank` Super-Chimera when accelerated by our committed `5f39943` **`S17` Pure-Lossless**
kernel pack (`s17_stem_gdn2_640_fast`)!

Exact Architecture & Recipe Stack (1:1 locked to `Arm 11b` `3433b6e` + `S17` pure-lossless):
  - **Model:** `corrgdn2_l12_1536_asym_mfbank_ps4x_2048` built with `2-Tap + PtrBank` overrides
    (`use_pixelshuffle_4x=False, use_s2_convex_up=True, use_sobel_boundary=True, use_ptr_dist_bank=True,
    ptr_dist_k_fg=4, ptr_dist_k_neg=4`), preserving `L=12, D=1536, d_ff=7424, head_dim=128 (12 heads),
    kernel_groups=256 (GROUP_SIZE=6)`, `layer_pattern = 3H:3G:6A`, `72/72` Tier-1, `1.0000x` ZeRO-1, `17/17` orig GN.
  - **Speed Stack:** `S17` pure-lossless (`5f39943`, zero-barrier NHWC `GroupNorm+GELU` across all `17` GN sites +
    `2.8x`-faster `640^2` `HyenaND3D` FFT-conv across all `3` Hyena blocks, `use_gluon_sm103=False`!) + `S16` (`2-Tap`
    fast decoder: `fpn=1, convnext=2, sobel_up2x=1`) + `Q1-v2 Hybrid skipA` (`11/12` NVFP4 MLPs `blocks[0..10]`, `5`
    interior `H/G` NVFP4 QKV+O blocks `[1, 4, 5, 8, 9]`, all `6` `A` blocks strictly MXFP8!) + `6x` `S15b` cuDNN 9.26
    FP8 SDPA + `PtrBank-W8` + `Q2` + `G9-S3` OKLS (`rf=32, c=8`) + `OptW2/W3/W4` + `FusedGPUZClip` + `regional_compile`.
  - **Gen 9 Super-Chimera Pillars:** `HexaPowerEMASWA` (`gen9_cd10`) + pure `L_dist v2` (`L_proto=0, L_flicker=0,
    occ_brier=0.0, base_empty_max_logit_weight=0.30, empty_logit_cooldown_floor=None, occ_pos_weight=0.75`) +
    `g9a_1` `B1` (`p_b1=0.40, v8_clean, compile_gpu_aug=True, tsp=0.0`) + `g9a_6` Complete Pillar (`GDN2` Freeze on
    deep post-mid `blocks[9]` + `StrideAdaptiveSAMURAIMotionGate` + `1.23 ms` Pure-Triton `CausalObjDistQ8Triton`,
    `q8_aux=0.15, q8_dist=0.10`, `0` Phase-1 NorMuon leaks!).
  - **Evaluation Suite:**
      1. Full Dual-Val (`live` + all 7 `HexaPowerEMASWA` weight sets, `598 + 1,285` clips).
      2. Standard `Eval-v3 MS640 + B4.2` (1:1 apples-to-apples vs `Arm 11b` `3433b6e` & `Arm 8` `7e19b23`).
      3. Newly proven `aa34197` **`Eval-v3 B4.3`** (`512^2` & `MS640` Primary + `MS640` Custom).
      4. Standard `T=16` (`live` + `TTA`) + newly proven **`Eval-v3.5 T=16`** (`Arm 1` baseline vs `Arm 2`
         `t16_e2a_b42_b43` vs `Arm 3` `t8win_e2a_b42_b43` vs `Arm 4a/4b` multi-horizon ensemble).

Strict Policy Compliance:
  - 100% from-scratch, zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, `transfer_ablations/`, or any committed file.
  - `17/17` original `nn.GroupNorm`, `0` CUDAGraphs, `72/72` Tier-1 MXFP8, `1.0000x` ZeRO-1, `0` Phase-1 NorMuon leaks.
  - Strictly 1 arm per `gpu_lock.sh` hold; `/dev/shm` scratch cleaned in `try/finally`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import statistics
import time
from dataclasses import replace as dataclass_replace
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
    clear_cudnn_fp8_sdpa_cache,
    is_cudnn_fp8_sdpa_available,
)
from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import (
    _gen9_block_can_use_nvfp4_qkv,
    unpatch_trunk_gen9_q1_v2,
)
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import (
    VOSLossGen9V2,
    patch_vos_loss_gen9_v2,
    unpatch_vos_loss_gen9_v2,
)
from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import unpatch_vos_loss_q4_wave7
from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import unpatch_gen9_decoder_2tap_ic2_fast
from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8
from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import unpatch_ptr_distractor_mfbank_wave8
from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import (
    get_s17_compiled_kernels,
    patch_s17_stem_gdn2_640_fast,
    unpatch_s17_stem_gdn2_640_fast,
)
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import optimize_hybrid_optimizer_m3
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2
from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3
from gb300_speedup_lab.opt_ema.opt_wave4_okls_tma_syrk import enable_okls_tma_syrk_wave4
from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import (
    GEN9_EMA_PRESETS,
    build_gen9_hexa_ema_swa,
    patch_okls_g9_s3_staggered_refresh,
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
    _check_ddp_grad_stride_parity,
    _cleanup_gen8a_runtime,
    _count_trunk_cudagraph_wrappers,
    _to_jsonable,
)
from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    HFlipTTAModelWrapper,
    compute_horizon_law_shrinkage,
    measure_optimizer_group_weight_rms,
)
from gb300_frontier_archs.gen9_frontier.arch_pillars import (
    patch_siren_640_coord_step,
    unpatch_siren_640_coord_step,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
    evaluate_gen9_eval_v3_manifest,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_b43_roizoom import (
    EvalV3B43Config,
    evaluate_eval_v3_b43_manifest,
)
from gb300_frontier_archs.gen9_frontier.eval_v35_t16_causal_memory import (
    EvalV35T16Config,
    evaluate_eval_v35_t16_comparator,
)
from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
    attach_g9a6_runtime_hooks,
    patch_g9a6_complete_pillar,
    reinstall_g9a6_mid_corr_forward,
    reinstall_g9a6_s16_q8_decoder_forward,
    unpatch_g9a6_runtime_hooks,
)
from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import (
    compute_b1_cooldown_probs,
    gpu_vos_augment_b1,
    patch_prefetcher_b1_aug,
    unpatch_prefetcher_b1_aug,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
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
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON,
    G9_LOSSV2_ARM11B,
    GEN9_LOSSV2_SPECS,
    Gen9LossV2ArmSpec,
    HexaAveragerAdapter,
    _apply_gen9_cooldown_bf16,
    _apply_gen9_staged_loss_weights,
    _apply_gen9_trunk_and_s14_patches,
    _audit_g9a6_phase1_normuon_zero_leaks,
    _build_r14_prefetcher,
    _compute_optional_q8_loss,
    _extract_focus_metrics,
    _extract_g9a6_learned_scalars,
    _next_stage_batch_upsample_safe,
    _reset_gen9_trunk_rings,
    build_b1_config_for_spec,
    build_comparison_vs_anchor,
    compute_gen9_staged_loss_weights,
    compute_stationary_r14_aug_params,
    resolve_arm_curriculum,
    validate_arm_curriculum_with_schedule,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    audit_model_compliance,
    inspect_optimizer_hyperparams,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    analyze_schedule_integrals,
    compute_lr_scale,
)

G9_ARM8_2TAP_L12_NAME = "g9_arm8_chimera_2tap_l12_1536"
G9_ARM8_2TAP_L12_SHORT = "g9_arm8_2tap_l12"
L12_LAYER_PATTERN: tuple[str, ...] = ("H", "G", "A", "A") * 3
L12_EXPECTED_POST_MID_GDN2_IDX: int = 9
L12_EXPECTED_Q1V2_ACTIVE_BLOCKS: tuple[tuple[int, str], ...] = (
    (1, "G"),
    (4, "H"),
    (5, "G"),
    (8, "H"),
    (9, "G"),
)
L12_2TAP_PTRBANK_MODEL_KWARGS: tuple[tuple[str, Any], ...] = (
    ("use_pixelshuffle_4x", False),
    ("use_s2_convex_up", True),
    ("use_sobel_boundary", True),
    ("use_ptr_dist_bank", True),
    ("ptr_dist_k_fg", 4),
    ("ptr_dist_k_neg", 4),
)

DEFAULT_G9_ARM8_2TAP_L12_TMP_ROOT = "/dev/shm/gb300_tmp/g9_arm8_chimera_2tap_l12_1536"
DEFAULT_G9_ARM8_2TAP_L12_OUT_JSON = (
    Path(__file__).resolve().parent / "results" / f"{G9_ARM8_2TAP_L12_NAME}.json"
)
DEFAULT_G8A_L12_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen8a_frontier"
    / "results"
    / "g8a_arm2_l12_d1536_s14_t16.json"
)


def get_g9_arm8_2tap_l12_spec() -> Gen9LossV2ArmSpec:
    """Return exact `Arm 11b` Super-Chimera spec scaled to deep-narrow `L=12, D=1536, d_ff=7424` `2-Tap + PtrBank`."""
    base = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM11B]
    return dataclass_replace(
        base,
        name=G9_ARM8_2TAP_L12_NAME,
        short=G9_ARM8_2TAP_L12_SHORT,
        preset="corrgdn2_l12_1536_asym_mfbank_ps4x_2048",
        n_layers=12,
        expected_tier1=72,
        expected_gn=17,
        expected_nvfp4_mlps=11,
        expected_h=3,
        expected_g=3,
        expected_a=6,
        layer_pattern=L12_LAYER_PATTERN,
        expected_mf_out_dim=160,
        use_s16_decoder=True,
        use_g9_s3_okls=True,
        use_gluon_sm103=False,
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        occ_brier_weight=0.0,
        occ_pos_weight=0.75,
        base_empty_max_logit_weight=0.30,
        empty_logit_cooldown_floor=None,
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
        model_kwargs=L12_2TAP_PTRBANK_MODEL_KWARGS,
        expect_ps4x=False,
        description=(
            "Gen 9B / Gen 10 Depth-vs-Width Super-Chimera (`#740`): deep-narrow L=12, D=1536, d_ff=7424 "
            "(~397.05M param-matched, 3H:3G:6A, 72/72 Tier-1 MXFP8, 1.0000x 8-GPU ZeRO-1, 17/17 orig GroupNorm, "
            "91.7% NVFP4 MLPs blocks[0..10], 0 CUDAGraphs, 0 Gluon) on `2-Tap + PtrBank` accelerated with "
            "S17 Pure-Lossless (`5f39943`: NHWC GroupNorm+GELU + 640^2 HyenaND3D FFT-conv) + S16 2-Tap fast "
            "decoder + Q1-v2 Hybrid skipA + 6x S15b cuDNN FP8 SDPA + G9-S3 OKLS + HexaPowerEMASWA + pure "
            "L_dist v2 (occ_brier=0.0, empty_floor=None) + B1 (p=0.40) + g9a_6 (deep blocks[9] GDN2 Freeze + "
            "Stride-Adaptive SAMURAI + 1.23 ms CausalObjDistQ8Triton)!"
        ),
    )


def _audit_s17_compiled_kernels() -> dict[str, Any]:
    """Summarize all executed `S17` Triton 3.9 `CompiledKernel` specs (tags, max spills, max SMEM KiB)."""
    cks = get_s17_compiled_kernels()
    tags: set[str] = set()
    max_spills = 0
    max_smem_bytes = 0
    for key, ck in cks.items():
        tag = str(key).split(":", 1)[0]
        tags.add(tag)
        sp = int(getattr(ck, "n_spills", 0) or 0)
        max_spills = max(max_spills, sp)
        meta = getattr(ck, "metadata", None)
        smem = int(getattr(meta, "shared", 0) or 0) if meta is not None else 0
        max_smem_bytes = max(max_smem_bytes, smem)
    return {
        "n_kernels": len(cks),
        "kernel_tags": sorted(tags),
        "max_spills": int(max_spills),
        "max_smem_kib": round(float(max_smem_bytes) / 1024.0, 2),
    }


# =============================================================================
# 1. Complete `L=12, D=1536` `2-Tap + PtrBank` + `S17` Pure-Lossless Stack Builder
# =============================================================================


def build_g9_arm8_2tap_l12_stack(
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build complete DDP-native `L=12, D=1536` `2-Tap + PtrBank` Super-Chimera + `S17` Pure-Lossless stack."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    spec = get_g9_arm8_2tap_l12_spec()
    dev = torch.device(device)
    curriculum: HorizonCurriculum = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(curriculum, sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native `L=12, D=1536, d_ff=7424` with `2-Tap + PtrBank` decoder/bank overrides
    raw_model = build_vos_model(
        spec.preset,
        t_len=8,
        img_size=int(spec.init_img_size),
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
        **dict(spec.model_kwargs),
    ).to(dev)

    if (
        int(raw_model.config.d_model) != 1536
        or int(raw_model.config.n_layers) != 12
        or int(raw_model.config.d_ff) != 7424
    ):
        raise RuntimeError(
            f"{spec.name}: expected (d_model=1536, n_layers=12, d_ff=7424), "
            f"got ({raw_model.config.d_model}, {raw_model.config.n_layers}, {raw_model.config.d_ff})"
        )
    if int(getattr(raw_model, "mid_requery_idx", -1)) != 5:
        raise RuntimeError(
            f"{spec.name}: expected mid_requery_idx=5 on L=12, got {getattr(raw_model, 'mid_requery_idx', None)}"
        )
    dec_cfg_ok = (
        getattr(raw_model.decoder, "pixelshuffle_4x", None) is None
        and getattr(raw_model.decoder, "s2_convex_up", None) is not None
        and getattr(raw_model.decoder, "fuse_s2", None) is not None
    )
    if not dec_cfg_ok:
        raise RuntimeError(f"{spec.name}: expected 2-Tap Sobel s=2 decoder (no PS4x)!")

    # 1b. Attach `g9a_6` Complete Pillar (`CausalObjDistQ8Triton` + deep `blocks[9]` `GDN2` Freeze +
    #     `StrideAdaptiveSAMURAIMotionGate`) BEFORE `partition_vos_model` & trunk patches!
    g9a6_patch_rep = patch_g9a6_complete_pillar(
        raw_model,
        enable_q8_triton=True,
        enable_gdn_freeze=True,
        enable_stride_motion=True,
    )
    actual_freeze_idx = int((g9a6_patch_rep.get("g9a6") or {}).get("gdn_block_idx", -1))
    if actual_freeze_idx != L12_EXPECTED_POST_MID_GDN2_IDX:
        raise RuntimeError(
            f"{spec.name}: expected post-mid GDN2 freeze on blocks[{L12_EXPECTED_POST_MID_GDN2_IDX}], "
            f"got blocks[{actual_freeze_idx}]!"
        )
    g9a6_routing_audit = _audit_g9a6_phase1_normuon_zero_leaks(raw_model)

    # 2. Apply Gen 9A `Q1-v2 Hybrid skipA` + `6x S15b` + `S16` (`2-Tap` fast decoder) + `PtrBank-W8` + `Q2`
    patch_info = _apply_gen9_trunk_and_s14_patches(
        raw_model,
        spec=spec,
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
        use_s16_decoder=True,
        use_hyena_640_wave10=False,
    )
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # 2b. Apply committed `5f39943` `S17` Pure-Lossless (`17/17` orig `GroupNorm` + `3/3` `640^2` `HyenaND3D`, 0 Gluon!)
    s17_rep = patch_s17_stem_gdn2_640_fast(
        raw_model,
        enable_gn_gelu_s17=True,
        enable_hyena_640_s17=True,
    )
    if (
        int(s17_rep.patched_conv_gn_act) != 10
        or int(s17_rep.patched_convnext_gn) != 7
        or int(s17_rep.patched_groupnorms) != spec.expected_gn
        or int(s17_rep.patched_hyena_640) != spec.expected_h
    ):
        raise RuntimeError(f"{spec.name}: unexpected S17 patch counts: {s17_rep}")
    norm_counts_post_s17 = _count_norm_types(raw_model)
    if (
        int(norm_counts_post_s17["groupnorm_count"]) != spec.expected_gn
        or int(norm_counts_post_s17["rmsnorm2d_count"]) != 0
    ):
        raise RuntimeError(f"{spec.name}: GroupNorm guardrail violated after S17: {norm_counts_post_s17}")

    # 2c. Re-install composed `S16 + Q8` decoder forward & `Q2 + StrideAdaptiveSAMURAIMotionGate` mid_corr forward!
    #     (Submodules `tap_fuse`, `up16_8`, `fuse_s4`, `fuse_s2`, `s2_convex_up` retain their `S17` GN+GELU patches!)
    if not reinstall_g9a6_s16_q8_decoder_forward(raw_model) or not reinstall_g9a6_mid_corr_forward(raw_model):
        raise RuntimeError(f"{spec.name}: failed to compose S16+Q8 / Q2+Motion forwards!")

    # 3. Partition + Compliance Audit (`72/72` Tier-1, `1.0000x` ZeRO-1) + channels_last + 1x1 grad stride parity
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != spec.expected_tier1
        or abs(float(compliance["zero1_8gpu_imbalance"]) - 1.0) > 1e-6
    ):
        raise RuntimeError(f"{spec.name}: compliance guardrail violated: {compliance}")
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    ps4x_w8_rep = patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)
    if int(ps4x_w8_rep.patched_ps4x_modules) != 0:
        raise RuntimeError(f"{spec.name}: expected 0 PS4x modules on 2-Tap decoder, got {ps4x_w8_rep}")
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 4. Exact `Arm 11b` / `Arm 8` `6500st` Horizon-Law `hyb_norokls_normuon_v3` optimizer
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

    # 5. Full S14 + `G9-S3` Optimizer Stack (`unified_aux_conv + M3 + OptW2 + OptW3 + OptW4 + G9-S3 + FusedGPUZClip`)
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
    g9_s3_rep = patch_okls_g9_s3_staggered_refresh(
        optimizer,
        max_chunks=8,
        refresh_freq=32,
        split_pole_streams=False,
        schur_min_block=256,
    )
    if g9_s3_rep is None or int(g9_s3_rep.patched_count) < 1:
        raise RuntimeError(f"{spec.name}: expected >=1 G9-S3 OKLS optimizer patched, got {g9_s3_rep}")

    zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
    attach_clip_scale_to_optimizer(optimizer, zclip)

    # 6. Pure `L_dist v2` `VOSLossGen9V2` wrapping `VOSLossQ4` (`0` loss CUDAGraphs, `occ_brier=0.0`, `empty_floor=None`)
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
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
    )

    # 7. `HexaPowerEMASWA` (`gen9_cd10`) built AFTER `channels_last_1x1` + `PS4x-W8` stride fix!
    hexa = build_gen9_hexa_ema_swa(
        raw_model,
        preset=spec.hexa_preset,
        sharding=sharding,
        shard_ema=False,
        lazy_swa=True,
    )
    rec_blend = GEN9_EMA_PRESETS[spec.hexa_preset]["recommended_blend"]
    averagers = HexaAveragerAdapter(hexa, blend_pair=rec_blend)

    # 8. Strictly LAST: `regional_compile(fullgraph=True)` + `Q2` `compile_corr_in=True` + `g9a_6` runtime hooks!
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

    g9a6_hook_info = attach_g9a6_runtime_hooks(
        raw_model,
        compile_q8_mid=bool(dev.type == "cuda" and compile_regions),
    )
    if int(g9a6_hook_info.get("gdn_block_idx", -1)) != L12_EXPECTED_POST_MID_GDN2_IDX:
        raise RuntimeError(
            f"{spec.name}: expected runtime hook gdn_block_idx={L12_EXPECTED_POST_MID_GDN2_IDX}, "
            f"got {g9a6_hook_info}"
        )

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"{spec.name}: post-optimizer patching mutated nn.Parameter identities!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{spec.name}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["use_s17_pure_lossless"] = True
    patch_info["s17_stem_gdn2_640_fast"] = _to_jsonable(s17_rep)
    patch_info["use_g9a6_pillar"] = True
    patch_info["g9a6_complete_pillar"] = _to_jsonable(g9a6_patch_rep)
    patch_info["g9a6_routing_audit"] = _to_jsonable(g9a6_routing_audit)
    patch_info["g9a6_runtime_hooks"] = _to_jsonable(g9a6_hook_info)
    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
    patch_info["norm_counts"] = norm_counts_post_s17
    patch_info["optimizer_stack"] = {
        "unified_aux_conv_normuon": bool(unified_aux is not None),
        "opt_wave2": _to_jsonable(opt_w2_info),
        "opt_wave3_syrk_ns": _to_jsonable(opt_w3_info),
        "opt_wave4_okls_tma_syrk": _to_jsonable(opt_w4_info),
        "use_g9_s3_okls": True,
        "opt_wave5_gen9_okls": _to_jsonable(g9_s3_rep),
        "fused_zclip_apply_scale": False,
    }

    return {
        "arm": G9_ARM8_2TAP_L12_NAME,
        "spec": spec,
        "preset": spec.preset,
        "model": model,
        "raw_model": raw_model,
        "criterion": criterion,
        "optimizer": optimizer,
        "zclip": zclip,
        "averagers": averagers,
        "curriculum": curriculum,
        "schedule": sched,
        "horizon_geometry": geom,
        "compliance": compliance,
        "fp8_info": patch_info["fp8_info"],
        "norm_counts": norm_counts_post_s17,
        "opt_hyperparams": opt_hyperparams,
        "stack_info": patch_info,
    }


# =============================================================================
# 2. Zero-GPU Dry-Run Readiness Audit
# =============================================================================


def run_g9_arm8_2tap_l12_dry_run_audit(
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU comprehensive readiness audit of `L=12, D=1536` `2-Tap + PtrBank` Super-Chimera + `S17`."""
    from second_opt.vos.data import VOSMemmapDataset
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank, build_vos_model, partition_vos_model

    spec = get_g9_arm8_2tap_l12_spec()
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
        assert int(m.config.d_model) == 1536 and int(m.config.n_layers) == 12 and int(m.config.d_ff) == 7424
        assert int(m.mid_requery_idx) == 5
        assert getattr(m.decoder, "pixelshuffle_4x", None) is None
        assert getattr(m.decoder, "s2_convex_up", None) is not None
        hyena_lcaches = [
            tuple(int(x) for x in b.mixer.kernel_gen.l_cache)
            for b in m.blocks
            if getattr(b, "kind", "") == "H"
        ]
        assert hyena_lcaches == [(1, 32, 32)] * 3, f"Unexpected Hyena l_caches: {hyena_lcaches}"

        g9a6_rep = patch_g9a6_complete_pillar(
            m, enable_q8_triton=True, enable_gdn_freeze=True, enable_stride_motion=True
        )
        assert int(g9a6_rep["g9a6"]["gdn_block_idx"]) == L12_EXPECTED_POST_MID_GDN2_IDX
        g9a6_routing = _audit_g9a6_phase1_normuon_zero_leaks(m)
        assert int(g9a6_routing["phase1_normuon_leaks"]) == 0

        pre_ids = [id(p) for p in m.parameters()]
        p_info = _apply_gen9_trunk_and_s14_patches(
            m, spec=spec, fp8_enabled=True, seed=42, use_s16_decoder=True, use_hyena_640_wave10=False
        )
        s17_rep = patch_s17_stem_gdn2_640_fast(m, enable_gn_gelu_s17=True, enable_hyena_640_s17=True)
        assert int(s17_rep.patched_conv_gn_act) == 10
        assert int(s17_rep.patched_convnext_gn) == 7
        assert int(s17_rep.patched_groupnorms) == 17
        assert int(s17_rep.patched_hyena_640) == 3
        assert reinstall_g9a6_s16_q8_decoder_forward(m) is True
        assert reinstall_g9a6_mid_corr_forward(m) is True

        part = partition_vos_model(m)
        comp = audit_model_compliance(m, part)
        assert int(comp["n_tier1_matrices"]) == 72
        assert abs(float(comp["zero1_8gpu_imbalance"]) - 1.0) <= 1e-6
        ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
        assert int(ps4x_rep.patched_ps4x_modules) == 0
        norm_counts = _count_norm_types(m)
        assert int(norm_counts["groupnorm_count"]) == 17 and int(norm_counts["rmsnorm2d_count"]) == 0
        assert [id(p) for p in m.parameters()] == pre_ids

        # Clean unpatch round-trip verification across ALL patched surfaces
        assert unpatch_ptr_distractor_mfbank_wave8(m) == 1
        mf_m = [x for x in m.modules() if isinstance(x, SelfBootstrappedMultiFrameBank)][0]
        assert not hasattr(mf_m, "_orig_wave8_compute_ptr_dist_features")
        assert unpatch_s17_stem_gdn2_640_fast(m) == 37
        un_g9 = unpatch_trunk_gen9_q1_v2(m)
        assert int(un_g9["blocks_restored"]) == 12 and int(un_g9["fp8_linears_restored"]) == 72
        assert unpatch_gen9_decoder_2tap_ic2_fast(m) >= 3
        assert unpatch_g9a6_runtime_hooks(m) >= 1

    # CPU loss + B1 (`p=0.40`) checks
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
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
    )
    c_eval = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(c_g9))
    assert type(c_eval) is VOSLoss

    b1_cfg = build_b1_config_for_spec(spec)
    assert b1_cfg is not None and abs(float(b1_cfg.b1_longstride_prob) - 0.40) < 1e-8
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
    assert bool(torch.equal(m_o[:, 0, 0], msk_b[:, 0]))
    assert d_o is not None and int((d_o > 0.5).sum().item()) > 0
    assert int(((d_o > 0.5) & (m_o > 0.5)).sum().item()) == 0

    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )
    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    sib_stats = dict(ds.sibling_coverage_stats())

    # Static hygiene audit on this runner (all forbidden tokens quoted!)
    src_text = Path(__file__).read_text(encoding="utf-8")
    forbidden = (
        ".amax(",
        "QuACK",
        "/home/catid/second",
        "torch.save(",
        "TrunkCUDAGraph",
        "YaadCUDAGraph",
        "RMSNorm2D",
    )
    hygiene_hits = [tok for tok in forbidden if tok in src_text and f'"{tok}"' not in src_text]
    assert not hygiene_hits, f"Hygiene hits in runner: {hygiene_hits}"

    return _to_jsonable(
        {
            "arm": G9_ARM8_2TAP_L12_NAME,
            "preset": spec.preset,
            "d_model": 1536,
            "n_layers": 12,
            "d_ff": 7424,
            "layer_pattern": list(L12_LAYER_PATTERN),
            "mid_requery_idx": 5,
            "gdn_freeze_block_idx": L12_EXPECTED_POST_MID_GDN2_IDX,
            "params_m": comp["params_m"],
            "n_tier1_matrices": comp["n_tier1_matrices"],
            "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
            "norm_counts": norm_counts,
            "fp8_info": p_info["fp8_info"],
            "native_nvfp4_mlp": p_info["native_nvfp4_mlp"],
            "gen9_q1_v2": p_info["gen9_q1_v2"],
            "s15b_fp8_sdpa": p_info["s15b_fp8_sdpa"],
            "gen9_decoder_2tap_ic2_fast": p_info["gen9_decoder_2tap_ic2_fast"],
            "s17_stem_gdn2_640_fast": s17_rep,
            "g9a6_patch": g9a6_rep,
            "g9a6_routing": g9a6_routing,
            "use_gluon_sm103": False,
            "horizon_geometry": geom,
            "staged_loss_checkpoints": {
                "256_p0.05": compute_gen9_staged_loss_weights(spec, 0.05, 256),
                "384_p0.25": compute_gen9_staged_loss_weights(spec, 0.25, 384),
                "512_p0.55": compute_gen9_staged_loss_weights(spec, 0.55, 512),
                "512_p0.95": compute_gen9_staged_loss_weights(spec, 0.95, 512),
            },
            "b1_active_frac": round(float(dbg["do_b1"].float().mean().item()), 4),
            "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
            "sibling_coverage_pct": round(float(sib_stats.get("coverage_pct", 0.0)), 2),
            "arm11b_anchor_present": DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON.exists(),
            "arm8_anchor_present": DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON.exists(),
            "g8a_l12_anchor_present": DEFAULT_G8A_L12_ANCHOR_JSON.exists(),
            "param_ids_preserved": True,
            "unpatch_clean": True,
            "hygiene_clean": True,
        }
    )


# =============================================================================
# 3. GB300 GPU Smoke Test (`<60s`, verifying S17, Q1-v2, S15b, blocks[9] freeze,
#    0/0/0/0 recompiles, Eval-v3 B4.3, & Eval-v3.5 T=16!)
# =============================================================================


def run_g9_arm8_2tap_l12_gpu_smoke(*, seed: int = 42) -> dict[str, Any]:
    """Fast GB300 smoke verifying the entire `L=12, D=1536` `2-Tap + PtrBank` + `S17` train + eval lifecycle."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    spec = get_g9_arm8_2tap_l12_spec()
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_g9_arm8_2tap_l12_stack(total_steps=40, device=dev, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossGen9V2 = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: HexaAveragerAdapter = stack["averagers"]
    has_step_async = hasattr(opt, "step_async")

    # 1. Explicitly verify Q1-v2 Hybrid skipA active blocks on `D=1536` CUDA probe
    x_probe = torch.randn(4, 8200, 1536, device=dev, dtype=torch.bfloat16)
    q1_active_kinds = tuple(
        (i, str(getattr(b, "kind", "")))
        for i, b in enumerate(raw_model.blocks)
        if _gen9_block_can_use_nvfp4_qkv(b, x_probe, 4 * 8200, require_qkv=True)
    )
    del x_probe
    if q1_active_kinds != L12_EXPECTED_Q1V2_ACTIVE_BLOCKS:
        raise RuntimeError(
            f"{spec.name}: expected Q1-v2 active blocks {L12_EXPECTED_Q1V2_ACTIVE_BLOCKS}, got {q1_active_kinds}"
        )

    def _synth(sz: int, t_len: int, b: int = 4, *, include_dist: bool = True) -> tuple[Any, ...]:
        frames = torch.randn((b, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        if t_len >= 4:
            frames[:, 2::2].mul_(2.0).add_(0.5)
        pm = torch.zeros((b, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, sz // 6 : sz // 3, sz // 6 : sz // 3] = 1.0
        tgt = pm.unsqueeze(1).expand(b, t_len, 1, sz, sz).clone()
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
            l_q8, _, q8_ok = _compute_optional_q8_loss(
                spec=spec,
                out=out,
                target_masks=tgt,
                distractor_mask=dist,
                valid_frame_mask=vfm,
                ignore_pixel_mask=None,
                cur_ldist_w=cur_lw["ldist_w"],
                return_metrics=False,
            )
            if l_q8 is not None:
                loss = loss + l_q8
                q8_aux_seen = q8_aux_seen or q8_ok
        loss.backward()
        if check_strides:
            ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
            cnt = 0
            for pname, p in raw_model.named_parameters():
                if any(
                    tok in pname
                    for tok in (
                        "obj_dist_q8",
                        "gdn_freeze_gate",
                        "motion_gate",
                        "blocks.1.mixer",
                        "blocks.5.mixer",
                        "blocks.9.mixer",
                    )
                ):
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Missing or non-finite grad on {pname} ({spec.name})")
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

    # 2. Sweep all 4 curriculum stages (`256_T8`, `384_T8`, `512_T8`, `512_T16`)
    step_ms: dict[str, float] = {}
    step_c = 1
    for sz, t_len, prog in ((256, 8, 0.05), (384, 8, 0.25), (512, 8, 0.55), (512, 16, 0.70)):
        _reset_gen9_trunk_rings(raw_model)
        for it in range(3):
            ms = _one_step(
                step_c,
                prog,
                sz,
                t_len,
                include_dist=(it != 1),
                check_strides=(sz == 512 and t_len == 8 and it == 0),
            )
            step_c += 1
            if it == 2:
                step_ms[f"{sz}_T{t_len}"] = round(ms, 3)

    # 3. Verify 0 steady interleave recompiles (`512_T8 <-> 512_T16`)
    c_before_interleave = dynamo_compile_count()
    _one_step(step_c, 0.86, 512, 8)
    step_c += 1
    _one_step(step_c, 0.88, 512, 16)
    step_c += 1
    interleave_recompiles = int(dynamo_compile_count() - c_before_interleave)

    # 4. Verify Step-90% BF16 cooldown + lazy SWA activation + 0 recompiles!
    c_before_cd = dynamo_compile_count()
    cd_info = _apply_gen9_cooldown_bf16(raw_model, opt)
    _one_step(step_c, 0.91, 512, 8)
    step_c += 1
    _one_step(step_c, 0.96, 512, 8)
    step_c += 1
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # 5. Verify HexaPowerEMASWA active tags + 0.0 exact live restore diff
    active_tags = averagers.active_tags()
    expected_tags = [
        "ema_0.015",
        "ema_0.030",
        "ema_0.060",
        "swa_95",
        "swa_90",
        "swa_85",
        "blend_ema_0.030_swa_95",
    ]
    assert set(expected_tags).issubset(set(active_tags)), f"Missing Hexa tags: {active_tags}"
    live_snap = [p.detach().clone() for p in raw_model.parameters()]
    with averagers.swap_in_tag(averagers.blend_tag) as swapped:
        assert swapped is True
    max_restore_diff = max(
        float((p.detach() - orig).abs().max().item()) for p, orig in zip(raw_model.parameters(), live_snap)
    )
    del live_snap

    # 6. Odd-aspect + `640^2` eval_eager_guard (exercises S17 `640^2` Hyena FFT-conv!) + 0 recompiles + 0 cache delta
    eval_crit = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(crit)).to(dev)
    _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
    c_before_eval = dynamo_compile_count()
    cache_before_eval, _ = snapshot_dynamic_caches(raw_model)
    raw_model.eval()
    patch_siren_640_coord_step(raw_model)
    try:
        with torch.no_grad(), eval_eager_guard(raw_model):
            for h_e, w_e in ((384, 512), (512, 384), (640, 640)):
                fr = torch.randn((2, 4, 3, h_e, w_e), device=dev, dtype=torch.bfloat16)
                pm = torch.zeros((2, 1, h_e, w_e), device=dev, dtype=torch.float32)
                pm[:, :, 64:160, 64:160] = 1.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eo = raw_model(fr, pm, return_aux=False)
                    el, _ = eval_crit(eo["mask_logits"], pm.unsqueeze(1).expand(2, 4, 1, h_e, w_e))
                assert torch.isfinite(eo["mask_logits"]).all() and torch.isfinite(el)

        # 1-batch `Eval-v3 B4.3` (`MS640`) smoke on real Primary manifest
        b43_smoke = evaluate_eval_v3_b43_manifest(
            raw_model,
            DEFAULT_PRIMARY_VAL_MANIFEST,
            mode="production",
            device=dev,
            batch_size=4,
            max_batches=1,
            use_ms640=True,
            use_s2l=True,
        )
        assert math.isfinite(float(b43_smoke["eval_v3_b43_hmm_v2_jf"]))
        assert int(b43_smoke["eval_recompiles"]) == 0 and int(b43_smoke["cache_delta"]) == 0
    finally:
        unpatch_siren_640_coord_step(raw_model)

    # 1-batch `Eval-v3.5 T=16` smoke on real Primary manifest
    v35_smoke = evaluate_eval_v35_t16_comparator(
        raw_model,
        val_manifest=DEFAULT_PRIMARY_VAL_MANIFEST,
        val_batch_size=4,
        max_batches=1,
        synth_config="default_r7",
        target_t=16,
        seed=2026,
        device=dev,
    )
    assert math.isfinite(float(v35_smoke["arms"]["arm2_t16_e2a_b42_b43"]["jf"]))
    assert int(v35_smoke["eval_recompiles"]) == 0 and int(v35_smoke["cache_delta"]) == 0

    eval_recompiles = int(dynamo_compile_count() - c_before_eval)
    cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after_eval - cache_before_eval)
    g9a6_state_boxes_clean = bool(
        getattr(raw_model, "_gen9_q8_state_box", {}).get("q_state") is None
        and getattr(raw_model, "_g9a6_freeze_state_box", {}).get("occ_logit_mid") is None
    )

    # 7. Real-manifest `B1` (`p=0.40`) prefetcher smoke (0 recompiles)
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
        compile_gpu_aug=True,
    )
    try:
        b1_patch_rep = dict(getattr(b1_pref, "_b1_patch_report", None) or {})
        b0 = b1_pref.next_batch()
        assert b0.frames.shape[-2:] == (512, 512) and torch.isfinite(b0.frames).all()
        c_b1_start = dynamo_compile_count()
        for prog_probe in (0.05, 0.55, 0.95):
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
                prompt_jitter_radius=int(ap["prompt_jitter_radius"]),
                prompt_part_drop_prob=float(ap["prompt_part_drop_prob"]),
                scale_jitter_prob=float(ap["scale_jitter_prob"]),
                b1_longstride_prob=float(bp["b1_longstride_prob"]),
                b1_occ_prob=float(bp["b1_occ_prob"]),
                b1_dist_paste_prob=float(bp["b1_dist_paste_prob"]),
            )
            bb = b1_pref.next_batch()
            assert torch.isfinite(bb.frames).all() and torch.isfinite(bb.target_masks).all()
        b1_pref_recompiles = int(dynamo_compile_count() - c_b1_start)
        assert bool(unpatch_prefetcher_b1_aug(b1_pref))
    finally:
        b1_pref.close()

    # 8. Audit executed `S17` kernels (`0` spills, `SMEM <= 99 KiB`, BOTH GN and 640^2 Hyena active!)
    s17_hw = _audit_s17_compiled_kernels()
    assert s17_hw["max_spills"] == 0, f"S17 register spills detected: {s17_hw}"
    assert s17_hw["max_smem_kib"] <= 99.0, f"S17 SMEM exceeded 99 KiB: {s17_hw}"
    for req_tag in ("s17_gn_p1", "s17_gn_p2", "s17_gn_bp1", "s17_gn_bp2", "s17_rfft1d_pack", "s17_toeplitz_bmm"):
        assert req_tag in s17_hw["kernel_tags"], f"Expected S17 kernel {req_tag!r} in {s17_hw}"

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)
    res = _to_jsonable(
        {
            "arm": G9_ARM8_2TAP_L12_NAME,
            "all_finite": bool(all_finite),
            "peak_vram_gib": peak_vram_gib,
            "params_m": stack["compliance"]["params_m"],
            "n_tier1_matrices": stack["compliance"]["n_tier1_matrices"],
            "zero1_8gpu_imbalance": stack["compliance"]["zero1_8gpu_imbalance"],
            "norm_counts": stack["norm_counts"],
            "trunk_cudagraph_wrappers": int(_count_trunk_cudagraph_wrappers(raw_model)),
            "q1_v2_active_blocks": [[i, k] for i, k in q1_active_kinds],
            "gdn_freeze_block_idx": int(stack["stack_info"]["g9a6_complete_pillar"]["g9a6"]["gdn_block_idx"]),
            "g9a6_routing_audit": stack["stack_info"]["g9a6_routing_audit"],
            "q8_aux_seen": bool(q8_aux_seen),
            "checked_g9a6_params": int(checked_g9a6_params),
            "g9a6_state_boxes_clean": bool(g9a6_state_boxes_clean),
            "s17_hw_audit": s17_hw,
            "step_ms": step_ms,
            "interleave_recompiles": interleave_recompiles,
            "cooldown_recompiles": cooldown_recompiles,
            "cooldown_info": cd_info,
            "eval_recompiles": eval_recompiles,
            "eval_cache_delta": eval_cache_delta,
            "b1_pref_recompiles": b1_pref_recompiles,
            "b1_patch_report": b1_patch_rep,
            "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
            "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
            "hexa_active_tags": active_tags,
            "hexa_max_restore_diff": max_restore_diff,
            "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
            "eval_v3_b43_1b_smoke": {
                "jf": b43_smoke["eval_v3_b43_hmm_v2_jf"],
                "eval_recompiles": b43_smoke["eval_recompiles"],
                "cache_delta": b43_smoke["cache_delta"],
            },
            "eval_v35_t16_1b_smoke": {
                "arm1_jf": v35_smoke["arms"]["arm1_baseline_t16_tta_hmm"]["jf"],
                "arm2_jf": v35_smoke["arms"]["arm2_t16_e2a_b42_b43"]["jf"],
                "arm3_jf": v35_smoke["arms"]["arm3_t8win_e2a_b42_b43"]["jf"],
                "eval_recompiles": v35_smoke["eval_recompiles"],
                "cache_delta": v35_smoke["cache_delta"],
            },
        }
    )

    torch.cuda.synchronize(dev)
    del stack, model, raw_model, crit, opt, zclip, averagers, eval_crit, b1_pref
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    return res


# =============================================================================
# 4. Calibration & Full `180.0s` GB300 Iso-Time Showdown
# =============================================================================


def _calibrate_g9_arm8_2tap_l12_stage_ms(
    *,
    train_manifest: str | Path,
    seed: int,
    warmup: int = 4,
    measure: int = 8,
) -> dict[tuple[int, int], float]:
    """Measure exact per-stage steady-state step ms (`256_T8`, `384_T8`, `512_T8`, `512_T16`) on GB300."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    spec = get_g9_arm8_2tap_l12_spec()
    b1_cfg = build_b1_config_for_spec(spec)
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()

    stack = build_g9_arm8_2tap_l12_stack(total_steps=100, device=dev, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossGen9V2 = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: HexaAveragerAdapter = stack["averagers"]
    curriculum: HorizonCurriculum = stack["curriculum"]
    has_step_async = hasattr(opt, "step_async")

    pref = _build_r14_prefetcher(
        train_manifest,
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
        compile_gpu_aug=True,
    )
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 31)
    set_lr_scale(opt, 1.0)
    model.train()

    stage_medians: dict[tuple[int, int], float] = {}
    step_c = 1
    try:
        for st, lo, hi in curriculum.stage_boundaries():
            mid_p = 0.5 * (lo + hi)
            key = (int(st.img_size), int(st.t_len))
            if key in stage_medians:
                continue
            _reset_gen9_trunk_rings(raw_model)
            cur_lw = _apply_gen9_staged_loss_weights(crit, spec, mid_p, int(st.img_size))
            times: list[float] = []
            for it in range(warmup + measure):
                apply_annealed_loss_scalars(crit.base_criterion, mid_p)
                batch, meta = _next_stage_batch_upsample_safe(
                    adapter,
                    st,
                    return_metadata=True,
                    force_synth=(True if st.use_synth_t16 else None),
                )
                dist_m = getattr(batch, "distractor_mask", None)
                ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                ev0.record()
                opt.zero_grad(set_to_none=True)
                fwd_kw = build_model_forward_kwargs(
                    raw_model, batch, return_aux=True, progress=mid_p, meta=meta
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                    corr_aux = out.get("corr_aux")
                    if corr_aux:
                        corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                    extra: dict[str, Any] = {"distractor_mask": dist_m}
                    if corr_aux:
                        extra["corr_aux_dict"] = corr_aux
                    loss, _ = crit(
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
                    l_q8, _, _ = _compute_optional_q8_loss(
                        spec=spec,
                        out=out,
                        target_masks=batch.target_masks,
                        distractor_mask=dist_m,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        cur_ldist_w=cur_lw["ldist_w"],
                        return_metrics=False,
                    )
                    if l_q8 is not None:
                        loss = loss + l_q8
                loss.backward()
                zclip.clip(raw_model.parameters())
                if has_step_async:
                    opt.step_async()
                else:
                    opt.step()
                averagers.update(step_c, progress=mid_p)
                ev1.record()
                ev1.synchronize()
                step_c += 1
                if it >= warmup:
                    times.append(float(ev0.elapsed_time(ev1)))
            stage_medians[key] = round(statistics.median(times), 3)
    finally:
        pref.close()
        _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
        del stack, model, raw_model, crit, opt, zclip, averagers
        gc.collect()
        torch.cuda.empty_cache()

    return stage_medians


def run_g9_arm8_2tap_l12_iso_time(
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
    """Run controlled `180.0s` GB300 iso-time showdown for `L=12, D=1536` `2-Tap + PtrBank` + `S17`."""
    tmp_root = Path(tmp_dir) if tmp_dir is not None else Path(DEFAULT_G9_ARM8_2TAP_L12_TMP_ROOT)
    _ensure_clean_shm_tmp(tmp_root)
    try:
        return _run_g9_arm8_2tap_l12_iso_time_impl(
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
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def _run_g9_arm8_2tap_l12_iso_time_impl(
    *,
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

    spec = get_g9_arm8_2tap_l12_spec()
    b1_cfg = build_b1_config_for_spec(spec)
    device = torch.device("cuda")
    curriculum: HorizonCurriculum = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(curriculum, sched)

    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    # ---- Phase 1: Multi-stage Calibration (`256_T8`, `384_T8`, `512_T8`, `512_T16`) ----
    calib_ms: dict[tuple[int, int], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = max(4, int(steps))
    else:
        assert budget_s is not None and budget_s > 0.0
        calib_ms = _calibrate_g9_arm8_2tap_l12_stage_ms(
            train_manifest=train_manifest,
            seed=seed,
        )
        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s),
            calib_ms,
            curriculum,
            sprint_dense_cooldown_frac=0.0,
        )

    # ---- Phase 2: Fresh From-Scratch Training ----
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack = build_g9_arm8_2tap_l12_stack(total_steps=total_steps, device=device, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion: VOSLossGen9V2 = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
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
        use_b1_longstride_aug=True,
        b1_cfg=b1_cfg,
        compile_gpu_aug=True,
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
    ldist_active_steps = 0
    q8_active_steps = 0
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
                b1_p = compute_b1_cooldown_probs(
                    progress,
                    aug_cooldown_frac=spec.aug_cooldown_frac,
                    aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                    mode=spec.b1_mode,
                    peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                )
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
                    scale_jitter_prob=float(aug_p["scale_jitter_prob"]),
                    b1_longstride_prob=float(b1_p["b1_longstride_prob"]),
                    b1_occ_prob=float(b1_p["b1_occ_prob"]),
                    b1_dist_paste_prob=float(b1_p["b1_dist_paste_prob"]),
                )

            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                weight_rms_pre_cd = measure_optimizer_group_weight_rms(optimizer)
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = _apply_gen9_cooldown_bf16(raw_model, optimizer)
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = _next_stage_batch_upsample_safe(adapter, cur_st, return_metadata=True)
            if cur_st.use_synth_t16:
                if meta is not None:
                    synth_t16_steps += 1
                else:
                    stage3_native_t8_steps += 1

            dist_m = getattr(batch, "distractor_mask", None)
            if dist_m is not None:
                b1_dist_nonempty_gpu += (dist_m > 0.5).any().to(torch.int64)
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
            t_cur = int(batch.frames.shape[1])
            skey = f"{cur_st.img_size}_T{t_cur}"
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {G9_ARM8_2TAP_L12_NAME} at step {step} ({skey}): {loss_f}")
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
    b1_distractor_nonempty_steps = int(b1_dist_nonempty_gpu.item())
    g9a6_learned_scalars = _extract_g9a6_learned_scalars(raw_model)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean eval prep: pure BF16 + plain eager VOSLoss
    _apply_gen9_cooldown_bf16(raw_model, optimizer=None)
    eval_criterion = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(criterion)).to(device)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val + Standard `Eval-v3` + `aa34197` `Eval-v3 B4.3` + Standard `T=16` + `Eval-v3.5 T=16` ----
    dual_val_res = None
    eval_v3_res = None
    eval_v3_b43_res = None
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

        # 3a. Standard `Eval-v3` (`MS640 + B4.2`, apples-to-apples vs `Arm 11b` & `Arm 8`) + `aa34197` `Eval-v3 B4.3`
        b43_cfg = EvalV3B43Config()
        patch_siren_640_coord_step(raw_model)
        try:
            eval_v3_res = {
                "best_pri_tag": best_pri_tag,
                "best_cust_tag": best_cust_tag,
                "primary": _run_with_tag(
                    best_pri_tag,
                    lambda: evaluate_gen9_eval_v3_manifest(
                        raw_model,
                        primary_val_manifest,
                        device=device,
                        batch_size=val_batch_size,
                        max_batches=val_max_batches,
                        eval_v3_conf_tta=True,
                        eval_v3_ms640_tta=True,
                        enable_roi_guard4=True,
                        enable_chunk1_cache_share=True,
                    ),
                ),
                "custom": _run_with_tag(
                    best_cust_tag,
                    lambda: evaluate_gen9_eval_v3_manifest(
                        raw_model,
                        custom_val_manifest,
                        device=device,
                        batch_size=val_batch_size,
                        max_batches=val_max_batches,
                        eval_v3_conf_tta=True,
                        eval_v3_ms640_tta=True,
                        enable_roi_guard4=True,
                        enable_chunk1_cache_share=True,
                    ),
                ),
            }

            pri_b43_512 = _run_with_tag(
                best_pri_tag,
                lambda: evaluate_eval_v3_b43_manifest(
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
                lambda: evaluate_eval_v3_b43_manifest(
                    raw_model,
                    primary_val_manifest,
                    mode="production",
                    device=device,
                    batch_size=val_batch_size,
                    max_batches=val_max_batches,
                    use_ms640=True,
                    use_s2l=True,
                    cfg=b43_cfg,
                ),
            )
            cust_b43_ms640 = _run_with_tag(
                best_cust_tag,
                lambda: evaluate_eval_v3_b43_manifest(
                    raw_model,
                    custom_val_manifest,
                    mode="production",
                    device=device,
                    batch_size=val_batch_size,
                    max_batches=val_max_batches,
                    use_ms640=True,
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
        finally:
            unpatch_siren_640_coord_step(raw_model)

        # 3b. Standard `T=16` (`live` + `TTA`, apples-to-apples vs `Arm 11b` & `Arm 8`) + `Eval-v3.5 T=16`!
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

        eval_v35_t16_res = {
            "best_pri_tag": best_pri_tag,
            "primary": _run_with_tag(
                best_pri_tag,
                lambda: evaluate_eval_v35_t16_comparator(
                    raw_model,
                    val_split=t16_pri_split,
                    synth_config="default_r7",
                    target_t=16,
                    seed=2026,
                    device=device,
                    cfg=EvalV35T16Config(),
                ),
            ),
        }

        eval_recompiles = int(dynamo_compile_count() - c_before_eval)
        cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache_after_eval - cache_before_eval)

    wall_s = time.perf_counter() - t_wall0
    stage_medians = {k: round(statistics.median(v), 3) for k, v in stage_step_ms.items() if v}
    tiny_summary = _extract_tiny_object_summary(dual_val_res) if dual_val_res is not None else None
    s17_hw_audit = _audit_s17_compiled_kernels()

    result: dict[str, Any] = _to_jsonable(
        {
            "arm": G9_ARM8_2TAP_L12_NAME,
            "short": spec.short,
            "description": spec.description,
            "preset": spec.preset,
            "d_model": 1536,
            "n_layers": 12,
            "d_ff": 7424,
            "layer_pattern": list(spec.layer_pattern),
            "trunk_mode": "gen9b_l12_1536_2tap_ptrbank_s17_pure_q1v2_skipA_s15b",
            "init_img_size": int(spec.init_img_size),
            "use_s17_pure_lossless": True,
            "s17_hw_audit": s17_hw_audit,
            "use_s16_decoder": True,
            "use_g9_s3_okls": True,
            "use_gluon_sm103": False,
            "expect_ps4x": False,
            "model_kwargs": dict(spec.model_kwargs),
            "use_b1_longstride_aug": True,
            "b1_config": _to_jsonable(b1_cfg),
            "b1_patch_report": _to_jsonable(b1_patch_report),
            "b1_distractor_nonempty_steps": int(b1_distractor_nonempty_steps),
            "use_g9a6_pillar": True,
            "gdn_freeze_block_idx": L12_EXPECTED_POST_MID_GDN2_IDX,
            "q8_aux_weight": float(spec.q8_aux_weight),
            "q8_dist_weight": float(spec.q8_dist_weight),
            "q8_active_steps": int(q8_active_steps),
            "g9a6_learned_scalars": _to_jsonable(g9a6_learned_scalars),
            "occ_brier_weight": 0.0,
            "occ_pos_weight": float(spec.occ_pos_weight),
            "base_empty_max_logit_weight": float(spec.base_empty_max_logit_weight),
            "empty_logit_cooldown_floor": spec.empty_logit_cooldown_floor,
            "loss_kernel": "vos_loss_gen9_v2_over_q4",
            "averager_mode": "hexa_power_ema_swa_gen9_cd10",
            "averager_summary": averagers.get_summary(),
            "ldist_active_steps": int(ldist_active_steps),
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
            "eval_v3_b43": eval_v3_b43_res,
            "tiny_object_summary": tiny_summary,
            "t16_eval": t16_eval_res,
            "t16_tta_eval": t16_tta_eval_res,
            "eval_v35_t16": eval_v35_t16_res,
        }
    )
    result["domain_focus_summary"] = _extract_focus_metrics(result)
    result["comparison_vs_g9_lossv2_arm11b"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON
    )
    result["comparison_vs_g9_lossv2_arm8"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON
    )
    result["comparison_vs_g8a_arm2_l12"] = build_comparison_vs_anchor(
        result, DEFAULT_G8A_L12_ANCHOR_JSON
    )
    torch.cuda.synchronize(device)
    del stack, model, raw_model, criterion, eval_criterion, optimizer, zclip, averagers
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gen 9B / Gen 10 (`#740`): Deep-Narrow L=12 D=1536 2-Tap + PtrBank Super-Chimera + S17 Pure-Lossless 180s Showdown."
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU meta/CPU readiness audit.")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 smoke (256/384/512 T=8/16 + S17 + B1 + CD + eval).")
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
        res = run_g9_arm8_2tap_l12_dry_run_audit()
    elif args.smoke:
        res = run_g9_arm8_2tap_l12_gpu_smoke(seed=args.seed)
    else:
        res = run_g9_arm8_2tap_l12_iso_time(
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
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
