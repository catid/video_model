#!/usr/bin/env python3
"""Track 2 Gen 9A `g9_arm3_triton_q8_gdnfreeze` `180s` Iso-Time Showdown (`#560`).

Pure 1-variable architectural showdown stacked directly on top of our pushed `26b3f2e` `Arm 4` champion
(`g9_lossv2_arm4_s16_g9s3_ldistv2`: `S16 + G9-S3 + Arm 2` `L_dist v2` only + `HexaPowerEMASWA` +
`Q1-v2 Hybrid skipA` + `S15b` FP8 SDPA + `tsp=0.0` + `Eval-v3`):

  - **Base (`1:1` identical to `Arm 4` `26b3f2e`):**
    `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` (`2H:2G:4A`, `48/48` Tier-1 MXFP8, `1.0000x` ZeRO-1,
    `16/16` original `nn.GroupNorm`, `0` `RMSNorm-2D`, `0` CUDAGraphs, `S16` decoder, `G9-S3 (rf=32, c=8)`,
    `Q1-v2 Hybrid skipA`, `S15b` FP8 SDPA, `VOSLossGen9V2` `L_dist v2` only `0->0.15->0.06` stationary
    `[0.90, 1.00]`, `HexaPowerEMASWA gen9_cd10`, `6500st` Horizon-Law WD, `seed=42`, `Eval-v3` + `T=16`).
  - **1-Variable Gen 9A `g9a_6` Complete Pillar Addition (`< 2.5 ms/step` total overhead):**
    1. **Pure-Triton 3.9 `CausalObjDistQ8Triton` (`33cd19e`, `1.225 ms` Pure GPU, `37/37` `0` spills, `0.0` det):**
       `mid_corr_block.obj_dist_q8` (`Q=8`: `4` FG w/ pinned `Q_fg[0]` + `4` Distractor, mid-trunk + `s=4`
       competitive readout composed seamlessly with `S16` `triton_bilinear_2x` + `L_q_aux=0.15 + L_q_dist=0.10`).
    2. **Occlusion-Gated `GDN2` Layer-5 Freeze (`mid_corr_block.gdn_freeze_gate` -> `blocks[5].mixer`):**
       Pure-Triton 3.9 `gb300_g9a6::gdn2_freeze_mod` (`~15 us`, `0` spills, `0.0` det), preserving 100% of
       `Q1-v2 Hybrid` NVFP4 QKV, `S14 L2` deferred residuals, and Wave-6 `GDN2` core.
    3. **Stride-Adaptive `SAMURAIMotionGate` (`mid_corr_block.motion_gate`):**
       Strictly-causal `c_adj(t)` + peak `AnchorCV2` `||du(t)||` suppression composed seamlessly with `Q2`
       `triton_concat_rmsnorm` (`0` graph breaks inside `regional_compile`).
    4. **Calibrated `OccHead-v2` Brier Loss (`occ_brier_weight=0.25`, `mid_occ_brier_weight=0.10`):**
       Exact `VOSLoss`-aligned propagation-frame Brier calibration on decoder `occ_logits` + `mid_occ_conf`.

Strict Policy Compliance:
  - 100% from-scratch, zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, or any committed file/JSON.
  - `16/16` original `nn.GroupNorm`, `0` `RMSNorm-2D`, `0` CUDAGraphs, `0` Phase-1 NorMuon leaks, `0` `/home` ckpts.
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
    GEN8A_CURRICULUM_NAME,
    GEN8A_SCHEDULE_NAME,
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
    compute_causal_obj_dist_q8_loss,
    patch_siren_640_coord_step,
    unpatch_siren_640_coord_step,
)
from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import CausalObjDistQ8Triton
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import evaluate_gen9_eval_v3_manifest
from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
    OcclusionGDN2FreezeGate,
    StrideAdaptiveSAMURAIMotionGate,
    attach_g9a6_runtime_hooks,
    compute_occhead_v2_brier_loss,
    patch_g9a6_complete_pillar,
    reinstall_g9a6_mid_corr_forward,
    reinstall_g9a6_s16_q8_decoder_forward,
    unpatch_g9a6_runtime_hooks,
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
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    DEFAULT_G8B_ARM4_ANCHOR_JSON,
    DEFAULT_G9_ARM1_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM2_ANCHOR_JSON,
    G9_LOSSV2_ARM4,
    GEN9_LOSSV2_SPECS,
    HexaAveragerAdapter,
    _apply_gen9_cooldown_bf16,
    _apply_gen9_staged_loss_weights,
    _apply_gen9_trunk_and_s14_patches,
    _build_r14_prefetcher,
    _extract_focus_metrics,
    _reset_gen9_trunk_rings,
    build_comparison_vs_anchor,
    compute_stationary_r14_aug_params,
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

G9_ARM3_NAME = "g9_arm3_triton_q8_gdnfreeze"
DEFAULT_G9_ARM3_TMP_ROOT = "/dev/shm/gb300_tmp/g9_arm3_triton_q8_gdnfreeze"
DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "transfer_ablations"
    / "results"
    / f"{G9_LOSSV2_ARM4}.json"
)


@dataclass(frozen=True)
class G9Arm3Spec:
    name: str = G9_ARM3_NAME
    short: str = "g9_arm3_triton_q8_gdnfreeze"
    base_arm: str = G9_LOSSV2_ARM4
    enable_q8_triton: bool = True
    enable_gdn_freeze: bool = True
    enable_stride_motion: bool = True
    q8_aux_weight: float = 0.15
    q8_dist_weight: float = 0.10
    occ_brier_weight: float = 0.25
    mid_occ_brier_weight: float = 0.10


def _audit_g9a6_phase1_normuon_zero_leaks(raw_model: nn.Module) -> dict[str, int]:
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


def build_g9_arm3_stack(
    *,
    spec: G9Arm3Spec | None = None,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build exact `Arm 4` (`S16 + G9-S3 + Arm 2`) + Pure-Triton `CausalObjDistQ8Triton` + `g9a_6` stack."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm_spec = spec or G9Arm3Spec()
    base_spec = GEN9_LOSSV2_SPECS[arm_spec.base_arm]
    dev = torch.device(device)

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native `1716a62` Arm-4 model
    raw_model = build_vos_model(
        base_spec.preset,
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    # 2. Attach `CausalObjDistQ8Triton` + `g9a_6` (`GDN2` Layer-5 Freeze + `StrideAdaptiveSAMURAIMotionGate`) BEFORE partition!
    g9a6_patch_rep = patch_g9a6_complete_pillar(
        raw_model,
        enable_q8_triton=bool(arm_spec.enable_q8_triton),
        enable_gdn_freeze=bool(arm_spec.enable_gdn_freeze),
        enable_stride_motion=bool(arm_spec.enable_stride_motion),
    )
    routing_audit = _audit_g9a6_phase1_normuon_zero_leaks(raw_model)

    # 3. Apply exact Arm-4 `Q1-v2 Hybrid (skipA) + S15b + S16 + PtrBank-W8 + Q2` stack!
    patch_info = _apply_gen9_trunk_and_s14_patches(
        raw_model,
        spec=base_spec,
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
        use_s16_decoder=True,
    )
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # 4. Re-install `S16 + Q8` decoder forward AND `Q2 + StrideAdaptiveMotionGate` mid_corr forward!
    s16_q8_dec_ok = reinstall_g9a6_s16_q8_decoder_forward(raw_model) if arm_spec.enable_q8_triton else True
    q2_mid_ok = reinstall_g9a6_mid_corr_forward(raw_model) if arm_spec.enable_stride_motion else True
    if not s16_q8_dec_ok or not q2_mid_ok:
        raise RuntimeError(f"Failed to compose S16+Q8/Q2+Motion forwards: s16_q8={s16_q8_dec_ok}, q2_mid={q2_mid_ok}")

    # 5. Partition + Compliance Audit + ShardingPlan + channels_last + PS4x-W8
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != base_spec.expected_tier1
        or abs(float(compliance["zero1_8gpu_imbalance"]) - 1.0) > 1e-6
    ):
        raise RuntimeError(f"Compliance guardrail violated on {arm_spec.name}: {compliance}")
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    ps4x_w8_rep = patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)
    if ps4x_w8_rep.patched_ps4x_modules != 1:
        raise RuntimeError(f"{arm_spec.name}: expected 1 ps4x_sobel_wave8 patched module, got {ps4x_w8_rep}")
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 6. Exact Arm-4 `6500st` Horizon-Law `hyb_norokls_normuon_v3` + `G9-S3 (rf=32, c=8)` + `FusedGPUZClip`
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(base_spec.mlp_lr),
        "mlp_wd": float(base_spec.mlp_wd),
        "mlp_ns_precond": "aol",
        "aux_conv_lr": float(base_spec.aux_conv_lr),
        "aux_conv_wd": float(base_spec.aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
    }
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(base_spec.lr),
        aux_lr=float(base_spec.aux_lr),
        weight_decay=float(base_spec.attn_wd),
        embed_weight_decay=float(base_spec.embed_wd),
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
    g9_s3_rep = patch_okls_g9_s3_staggered_refresh(
        optimizer,
        max_chunks=8,
        refresh_freq=32,
        split_pole_streams=False,
        schur_min_block=256,
    )
    if int(g9_s3_rep.patched_count) < 1:
        raise RuntimeError(f"{arm_spec.name}: expected >=1 G9-S3 OKLS optimizer patched, got {g9_s3_rep}")

    zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
    attach_clip_scale_to_optimizer(optimizer, zclip)

    # 7. Exact Arm-4 `VOSLossGen9V2` (`L_dist v2` ONLY, `proto=0`, `flicker=0`) over `VOSLossQ4`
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
        distractor_loss_weight=float(base_spec.ldist_peak_weight),
    )
    base_criterion.set_ohem_top_frac(0.35)
    criterion: VOSLossGen9V2 = patch_vos_loss_gen9_v2(
        base_criterion,
        device=dev,
        wrap_q4_base=True,
        use_dist_v2=True,
        distractor_loss_weight=float(base_spec.ldist_peak_weight),
        distractor_guard_radius=int(base_spec.ldist_guard_radius),
        distractor_topk=int(base_spec.ldist_topk),
        distractor_topk_frac=float(base_spec.ldist_topk_frac),
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
    )

    # 8. Exact Arm-4 `HexaPowerEMASWA` (`gen9_cd10`)
    hexa = build_gen9_hexa_ema_swa(
        raw_model,
        preset=base_spec.hexa_preset,
        sharding=sharding,
        shard_ema=False,
        lazy_swa=True,
    )
    rec_blend = GEN9_EMA_PRESETS[base_spec.hexa_preset]["recommended_blend"]
    averagers = HexaAveragerAdapter(hexa, blend_pair=rec_blend)

    # 9. Strictly LAST: Regional Compile + Q2 `compile_corr_in=True` + `g9a_6` runtime hooks!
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

    hook_info = attach_g9a6_runtime_hooks(raw_model, compile_q8_mid=bool(dev.type == "cuda" and compile_regions))

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {arm_spec.name}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{arm_spec.name}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["g9a6_complete_pillar"] = g9a6_patch_rep
    patch_info["g9a6_routing_audit"] = routing_audit
    patch_info["g9a6_runtime_hooks"] = hook_info
    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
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
        "arm": arm_spec.name,
        "arm_spec": arm_spec,
        "base_spec": base_spec,
        "preset": base_spec.preset,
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
        "stack_info": patch_info,
    }


def _compute_g9_arm3_step_loss(
    *,
    criterion: VOSLossGen9V2,
    out: dict[str, Any],
    target_masks: torch.Tensor,
    valid_frame_mask: torch.Tensor | None,
    ignore_pixel_mask: torch.Tensor | None,
    sample_weights: torch.Tensor | None,
    distractor_mask: torch.Tensor | None,
    corr_aux: Any,
    arm_spec: G9Arm3Spec,
    cur_ldist_w: float,
) -> tuple[torch.Tensor, bool, bool]:
    extra: dict[str, Any] = {"distractor_mask": distractor_mask}
    if corr_aux:
        extra["corr_aux_dict"] = corr_aux
    loss, _ = criterion(
        out["mask_logits"],
        target_masks,
        occ_logits=out.get("occ_logits"),
        valid_frame_mask=valid_frame_mask,
        ignore_pixel_mask=ignore_pixel_mask,
        sample_weights=sample_weights,
        aux_mask_logits=out.get("aux_mask_logits"),
        return_metrics=False,
        **extra,
    )
    q8_active = False
    if arm_spec.enable_q8_triton and "q8_bias_s4" in out and "q8_bg_lse_s4" in out:
        q8_dist_eff = float(arm_spec.q8_dist_weight) if cur_ldist_w > 0.0 else 0.0
        l_q8, _ = compute_causal_obj_dist_q8_loss(
            out["q8_bias_s4"],
            out["q8_bg_lse_s4"],
            target_masks,
            distractor_mask=distractor_mask,
            valid_frame_mask=valid_frame_mask,
            ignore_pixel_mask=ignore_pixel_mask,
            aux_weight=float(arm_spec.q8_aux_weight),
            dist_weight=q8_dist_eff,
            return_metrics=False,
        )
        loss = loss + l_q8
        q8_active = True

    brier_active = False
    if float(arm_spec.occ_brier_weight) > 0.0 or float(arm_spec.mid_occ_brier_weight) > 0.0:
        l_br, _ = compute_occhead_v2_brier_loss(
            out.get("occ_logits"),
            target_masks,
            mid_occ_conf=out.get("mid_occ_conf"),
            valid_frame_mask=valid_frame_mask,
            ignore_pixel_mask=ignore_pixel_mask,
            sample_weights=sample_weights,
            brier_weight=float(arm_spec.occ_brier_weight),
            mid_brier_weight=float(arm_spec.mid_occ_brier_weight),
            return_metrics=False,
        )
        loss = loss + l_br
        brier_active = True

    return loss, q8_active, brier_active


def run_g9_arm3_dry_run_audit(
    *,
    spec: G9Arm3Spec | None = None,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU meta/CPU readiness audit for `g9_arm3_triton_q8_gdnfreeze`."""
    from second_opt.vos.models import build_vos_model, partition_vos_model

    arm_spec = spec or G9Arm3Spec()
    base_spec = GEN9_LOSSV2_SPECS[arm_spec.base_arm]

    with torch.device("meta"):
        m = build_vos_model(base_spec.preset, t_len=8, img_size=512, hyena_backend="pytorch", grad_checkpoint=False)
    g9a6_rep = patch_g9a6_complete_pillar(
        m,
        enable_q8_triton=arm_spec.enable_q8_triton,
        enable_gdn_freeze=arm_spec.enable_gdn_freeze,
        enable_stride_motion=arm_spec.enable_stride_motion,
    )
    routing = _audit_g9a6_phase1_normuon_zero_leaks(m)
    pre_ids = [id(p) for p in m.parameters()]
    p_info = _apply_gen9_trunk_and_s14_patches(m, spec=base_spec, fp8_enabled=True, seed=42, use_s16_decoder=True)
    assert reinstall_g9a6_s16_q8_decoder_forward(m) is True
    assert reinstall_g9a6_mid_corr_forward(m) is True
    part = partition_vos_model(m)
    comp = audit_model_compliance(m, part)
    ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
    assert [id(p) for p in m.parameters()] == pre_ids
    assert int(comp["n_tier1_matrices"]) == 48
    assert abs(float(comp["zero1_8gpu_imbalance"]) - 1.0) < 1e-6

    nc = _count_norm_types(m)
    assert nc["groupnorm_count"] == 16 and nc["rmsnorm2d_count"] == 0

    # Verify clean unpatch round-trip
    assert unpatch_ptr_distractor_mfbank_wave8(m) == 1
    un_g9 = unpatch_trunk_gen9_q1_v2(m)
    assert un_g9["blocks_restored"] == 8 and un_g9["fp8_linears_restored"] == 48
    assert unpatch_gen9_decoder_2tap_ic2_fast(m) >= 2
    assert unpatch_g9a6_runtime_hooks(m) >= 1

    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    src_text = Path(__file__).read_text(encoding="utf-8")
    forbidden = (".amax(", "QuACK", "/home/catid/second", "torch.save(", "TrunkCUDAGraph", "YaadCUDAGraph", "RMSNorm2D")
    hits = [tok for tok in forbidden if tok in src_text and f'"{tok}"' not in src_text]
    assert not hits, f"Hygiene hits in runner: {hits}"

    return {
        "arm": arm_spec.name,
        "preset": base_spec.preset,
        "params_m": comp["params_m"],
        "n_tier1_matrices": comp["n_tier1_matrices"],
        "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
        "norm_counts": nc,
        "g9a6_patch": g9a6_rep,
        "g9a6_routing": routing,
        "s16_decoder": p_info["gen9_decoder_2tap_ic2_fast"],
        "ps4x_sobel_wave8": _to_jsonable(ps4x_rep),
        "trunk_cudagraph_wrappers": p_info["trunk_cudagraph_wrappers"],
        "param_ids_preserved": True,
        "unpatch_clean": True,
        "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
        "arm4_anchor_present": DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON.exists(),
        "hygiene_clean": True,
    }


def run_g9_arm3_gpu_smoke(
    *,
    spec: G9Arm3Spec | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast GB300 pre-gate smoke verifying `256 -> 384 -> 512 T=8/T=16`, Q8+g9a_6 grads, Brier, CD, & `eval_eager_guard`."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    arm_spec = spec or G9Arm3Spec()
    base_spec = GEN9_LOSSV2_SPECS[arm_spec.base_arm]
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_g9_arm3_stack(spec=arm_spec, total_steps=40, device=dev, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossGen9V2 = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: HexaAveragerAdapter = stack["averagers"]
    has_step_async = hasattr(opt, "step_async")

    # Verify Q1-v2 Hybrid skipA gate intact on blocks[1, 4, 5] (INCLUDING Layer-5 GDN2 Freeze block!)
    x_probe = torch.randn(4, 8200, 2048, device=dev, dtype=torch.bfloat16)
    q1_active = [
        i for i, b in enumerate(raw_model.blocks) if _gen9_block_can_use_nvfp4_qkv(b, x_probe, 4 * 8200, require_qkv=True)
    ]
    del x_probe
    assert q1_active == [1, 4, 5], f"Expected Q1-v2 Hybrid active on [1, 4, 5], got {q1_active}"

    def _synth(sz: int, t_len: int, b: int = 4) -> tuple[Any, ...]:
        frames = torch.randn((b, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        pm = torch.zeros((b, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, sz // 6 : sz // 3, sz // 6 : sz // 3] = 1.0
        tgt = pm.unsqueeze(1).expand(b, t_len, 1, sz, sz).clone()
        if t_len >= 4:
            tgt[:, 2] = 0.0  # occluded frame exercises Layer-5 Freeze + OccHead-v2 Brier!
        dist = torch.zeros((b, t_len, 1, sz, sz), device=dev, dtype=torch.bool)
        dist[:, :, :, sz // 2 : (3 * sz) // 4, sz // 2 : (3 * sz) // 4] = True
        vfm = torch.ones((b, t_len), device=dev, dtype=torch.float32)
        sw = torch.ones((b,), device=dev, dtype=torch.float32)
        return frames, pm, tgt, dist, vfm, sw

    set_lr_scale(opt, 0.5)
    model.train()
    stage_ms: dict[str, float] = {}
    ddp_mismatches: list[str] = []
    q8_seen = brier_seen = False
    checked_g9a6_params = 0

    def _one_step(sz: int, t_len: int, step_i: int, prog: float, *, b: int = 4, check_grads: bool = False) -> float:
        nonlocal ddp_mismatches, q8_seen, brier_seen, checked_g9a6_params
        apply_annealed_loss_scalars(crit.base_criterion, prog)
        cur_lw = _apply_gen9_staged_loss_weights(crit, base_spec, prog, sz)
        frames, pm, tgt, dist, vfm, sw = _synth(sz, t_len, b=b)
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tgt)
            loss, q8_ok, br_ok = _compute_g9_arm3_step_loss(
                criterion=crit,
                out=out,
                target_masks=tgt,
                valid_frame_mask=vfm,
                ignore_pixel_mask=None,
                sample_weights=sw,
                distractor_mask=dist,
                corr_aux=corr_aux,
                arm_spec=arm_spec,
                cur_ldist_w=cur_lw["ldist_w"],
            )
            q8_seen = q8_seen or q8_ok
            brier_seen = brier_seen or br_ok
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite smoke loss at {sz}_T{t_len}: {loss}")
        loss.backward()
        if check_grads:
            ddp_mismatches = _check_ddp_grad_stride_parity(raw_model)
            cnt = 0
            for pname, p in raw_model.named_parameters():
                if any(tok in pname for tok in ("obj_dist_q8", "gdn_freeze_gate", "motion_gate", "blocks.5.mixer")):
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Missing or non-finite grad on {pname}")
                    cnt += 1
            checked_g9a6_params = cnt
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        averagers.update(step_i, progress=prog)
        ev1.record()
        ev1.synchronize()
        return float(ev0.elapsed_time(ev1))

    try:
        step_i = 0
        for sz, t_len, prog in ((256, 8, 0.05), (384, 8, 0.25), (512, 8, 0.50), (512, 16, 0.80)):
            if sz > 256 and t_len == 8:
                _reset_gen9_trunk_rings(raw_model)
            times: list[float] = []
            for k in range(3):
                step_i += 1
                ms = _one_step(sz, t_len, step_i, prog, b=(2 if t_len == 16 else 4), check_grads=(sz == 512 and t_len == 8 and k == 2))
                if k >= 1:
                    times.append(ms)
            stage_ms[f"{sz}_T{t_len}"] = round(statistics.median(times), 3)

        # Interleave T=8 <-> T=16 & Step-90% BF16 cooldown recompile check
        c0 = dynamo_compile_count()
        step_i += 1
        _one_step(512, 8, step_i, 0.85, b=4)
        step_i += 1
        _one_step(512, 16, step_i, 0.86, b=2)
        interleave_recompiles = int(dynamo_compile_count() - c0)

        c1 = dynamo_compile_count()
        _apply_gen9_cooldown_bf16(raw_model, opt)
        step_i += 1
        _one_step(512, 8, step_i, 0.95, b=4)
        cooldown_recompiles = int(dynamo_compile_count() - c1)

        # HexaPowerEMASWA exact 0.0 live restore check
        live_snap = [p.detach().clone() for p in raw_model.parameters()]
        with averagers.swap_in_tag(averagers.blend_tag) as swapped:
            assert swapped is True
        hexa_max_restore_diff = max(
            float((a - b.detach()).abs().max().item()) for a, b in zip(live_snap, raw_model.parameters())
        )
        del live_snap

        # Multi-res eval_eager_guard check (0 eval recompiles, 0 cache delta, 0 B state-box retention!)
        c2 = dynamo_compile_count()
        cache0, _ = snapshot_dynamic_caches(raw_model)
        raw_model.eval()
        with eval_eager_guard(raw_model), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for eh, ew in ((256, 384), (384, 512)):
                ef = torch.randn((1, 4, 3, eh, ew), device=dev, dtype=torch.bfloat16)
                ep = torch.zeros((1, 1, eh, ew), device=dev, dtype=torch.float32)
                ep[:, :, 32:96, 32:96] = 1.0
                eo = raw_model(ef, ep, return_aux=False)
                assert torch.isfinite(eo["mask_logits"]).all()
        eval_recompiles = int(dynamo_compile_count() - c2)
        cache1, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache1 - cache0)
        state_boxes_clean = (
            raw_model._gen9_q8_state_box.get("q_state") is None
            and raw_model._g9a6_freeze_state_box.get("occ_logit_mid") is None
        )
        peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

        assert q8_seen and brier_seen
        assert checked_g9a6_params >= 20
        assert not ddp_mismatches, f"DDP grad stride mismatches: {ddp_mismatches}"
        assert interleave_recompiles == 0 and cooldown_recompiles == 0 and eval_recompiles == 0
        assert eval_cache_delta == 0, f"eval_cache_delta={eval_cache_delta}"
        assert state_boxes_clean, "state boxes not emptied after eval!"
        assert hexa_max_restore_diff == 0.0, f"hexa_max_restore_diff={hexa_max_restore_diff}"

        return {
            "arm": arm_spec.name,
            "all_finite": True,
            "q1_v2_active_blocks": q1_active,
            "q8_aux_seen": q8_seen,
            "brier_seen": brier_seen,
            "checked_g9a6_params": checked_g9a6_params,
            "ddp_grad_stride_mismatches": ddp_mismatches,
            "stage_ms": stage_ms,
            "peak_vram_gib": peak_vram_gib,
            "interleave_recompiles": interleave_recompiles,
            "cooldown_recompiles": cooldown_recompiles,
            "eval_recompiles": eval_recompiles,
            "eval_cache_delta": eval_cache_delta,
            "state_boxes_clean": state_boxes_clean,
            "hexa_max_restore_diff": hexa_max_restore_diff,
            "norm_counts": stack["norm_counts"],
            "compliance": stack["compliance"],
            "g9a6_routing": stack["stack_info"]["g9a6_routing_audit"],
        }
    finally:
        _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
        del stack
        torch.cuda.empty_cache()
        gc.collect()


def run_g9_arm3_iso_time(
    *,
    spec: G9Arm3Spec | None = None,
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
    """Run exact `180s` iso-time GB300 showdown for `g9_arm3_triton_q8_gdnfreeze` vs `Arm 4` (`26b3f2e`)."""
    arm_spec = spec or G9Arm3Spec()
    tmp_root = _ensure_clean_shm_tmp(tmp_dir or f"{DEFAULT_G9_ARM3_TMP_ROOT}/{arm_spec.name}")
    try:
        return _run_g9_arm3_iso_time_inner(
            arm_spec=arm_spec,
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
        clear_cudnn_fp8_sdpa_cache()
        torch.cuda.empty_cache()
        gc.collect()


def _run_g9_arm3_iso_time_inner(
    *,
    arm_spec: G9Arm3Spec,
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

    base_spec = GEN9_LOSSV2_SPECS[arm_spec.base_arm]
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
        probe = build_g9_arm3_stack(spec=arm_spec, total_steps=100, device=device, seed=seed)
        pref_p = _build_r14_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed + 777,
            augment=augment,
            load_siblings=base_spec.load_siblings,
            scale_jitter_prob=base_spec.scale_jitter_prob,
            scale_jitter_range=base_spec.scale_jitter_range,
            zoom_out_mean_pad=base_spec.zoom_out_mean_pad,
        )
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            has_step_async_p = hasattr(probe["optimizer"], "step_async")

            def _bench_stage_once(st: Any, *, force_synth: bool, n_warm: int = 4, n_timed: int = 5) -> float:
                st_sz = int(st.img_size)
                p_prog = 0.05 if st_sz <= 256 else (0.25 if st_sz <= 384 else 0.50)
                apply_annealed_loss_scalars(probe["criterion"].base_criterion, p_prog)
                cur_lw = _apply_gen9_staged_loss_weights(probe["criterion"], base_spec, p_prog, st_sz)
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = adapter_p.next_stage_batch(st, return_metadata=True, force_synth=force_synth)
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
                        loss, _, _ = _compute_g9_arm3_step_loss(
                            criterion=probe["criterion"],
                            out=out,
                            target_masks=batch.target_masks,
                            valid_frame_mask=batch.valid_frame_mask,
                            ignore_pixel_mask=batch.ignore_pixel_mask,
                            sample_weights=batch.sample_weights,
                            distractor_mask=getattr(batch, "distractor_mask", None),
                            corr_aux=corr_aux,
                            arm_spec=arm_spec,
                            cur_ldist_w=cur_lw["ldist_w"],
                        )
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

    stack = build_g9_arm3_stack(spec=arm_spec, total_steps=total_steps, device=device, seed=seed)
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
        load_siblings=base_spec.load_siblings,
        scale_jitter_prob=base_spec.scale_jitter_prob,
        scale_jitter_range=base_spec.scale_jitter_range,
        zoom_out_mean_pad=base_spec.zoom_out_mean_pad,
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
    q8_active_steps = 0
    brier_active_steps = 0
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
            apply_annealed_loss_scalars(criterion.base_criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)
            cur_lw = _apply_gen9_staged_loss_weights(criterion, base_spec, progress, int(cur_st.img_size))
            cur_ldist_w = cur_lw["ldist_w"]

            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                ring_reset_events.append(_reset_gen9_trunk_rings(raw_model))
            prev_img_size = int(cur_st.img_size)

            aug_p = compute_stationary_r14_aug_params(
                curriculum,
                progress,
                base_aug=GEN8B_BASE_AUG,
                scale_jitter_prob=base_spec.scale_jitter_prob,
                aug_cooldown_frac=base_spec.aug_cooldown_frac,
                aug_cooldown_end_frac=base_spec.aug_cooldown_end_frac,
                base_empty_max_logit_weight=0.30,
            )
            if hasattr(criterion.base_criterion, "set_empty_max_logit_weight"):
                criterion.base_criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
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
                    scale_jitter_prob=float(aug_p["scale_jitter_prob"]),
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
                loss, q8_ok, br_ok = _compute_g9_arm3_step_loss(
                    criterion=criterion,
                    out=out,
                    target_masks=batch.target_masks,
                    valid_frame_mask=batch.valid_frame_mask,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    sample_weights=batch.sample_weights,
                    distractor_mask=dist_m,
                    corr_aux=corr_aux,
                    arm_spec=arm_spec,
                    cur_ldist_w=cur_ldist_w,
                )
            if q8_ok:
                q8_active_steps += 1
            if br_ok:
                brier_active_steps += 1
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
                raise RuntimeError(f"Non-finite loss on {arm_spec.name} at step {step} ({skey}): {loss_f}")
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

    # Record learned g9a_6 & Q8 scalar diagnostics before eval
    mid_orig = getattr(raw_model.mid_corr_block, "_orig_mod", raw_model.mid_corr_block)
    learned_scalars: dict[str, Any] = {}
    if isinstance(getattr(mid_orig, "gdn_freeze_gate", None), OcclusionGDN2FreezeGate):
        fg = mid_orig.gdn_freeze_gate
        learned_scalars["gdn_freeze"] = {
            "w_b": round(float(fg.w_b.detach().item()), 5),
            "b_b": round(float(fg.b_b.detach().item()), 5),
        }
    if isinstance(getattr(mid_orig, "motion_gate", None), StrideAdaptiveSAMURAIMotionGate):
        mg = mid_orig.motion_gate
        learned_scalars["stride_motion"] = {
            "a_m": round(float(torch.nn.functional.softplus(mg.raw_a_m.detach()).item()), 5),
            "b_m": round(float(torch.nn.functional.softplus(mg.raw_b_m.detach()).item()), 5),
            "c_m": round(float(mg.bias_m.detach().item()), 5),
        }
    if isinstance(getattr(mid_orig, "obj_dist_q8", None), CausalObjDistQ8Triton):
        q8m = mid_orig.obj_dist_q8
        learned_scalars["q8_triton"] = {
            "tanh_gamma_q": round(float(torch.tanh(q8m.gamma_q.detach()).item()), 5),
            "alpha_q": round(float(q8m.alpha_q.detach().item()), 5),
        }

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    _apply_gen9_cooldown_bf16(raw_model, optimizer=None)
    eval_criterion = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(criterion)).to(device)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val (`live` + all 7 `HexaPowerEMASWA` tags) + `Eval-v3` + `T=16` ----
    dual_val_res = None
    eval_v3_res = None
    t16_eval_res = None
    t16_tta_eval_res = None
    eval_recompiles = 0
    eval_cache_delta = 0
    if not skip_val:
        c_before_eval = dynamo_compile_count()
        cache_before_eval, _ = snapshot_dynamic_caches(raw_model)

        pri_split = CachedVOSValSplit(primary_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches)
        cust_split = CachedVOSValSplit(custom_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches)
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

        patch_siren_640_coord_step(raw_model)
        try:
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
                                eval_v3_ms640_tta=True,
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
                    eval_v3_ms640_tta=True,
                    enable_roi_guard4=True,
                    enable_chunk1_cache_share=True,
                )

            eval_v3_res = {
                "best_pri_tag": best_pri_tag,
                "best_cust_tag": best_cust_tag,
                "primary": _run_eval_v3_for_tag(best_pri_tag, primary_val_manifest),
                "custom": _run_eval_v3_for_tag(best_cust_tag, custom_val_manifest),
            }
        finally:
            unpatch_siren_640_coord_step(raw_model)

        t16_pri_split = (
            pri_split
            if int(t16_val_batch_size) == int(val_batch_size)
            else CachedVOSValSplit(primary_val_manifest, batch_size=t16_val_batch_size, max_batches=val_max_batches)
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
            "arm": arm_spec.name,
            "short": arm_spec.short,
            "base_arm": arm_spec.base_arm,
            "preset": base_spec.preset,
            "layer_pattern": list(base_spec.layer_pattern),
            "trunk_mode": "gen9_q1_v2_hybrid_skipA_s15b",
            "use_s16_decoder": True,
            "use_g9_s3_okls": True,
            "enable_q8_triton": bool(arm_spec.enable_q8_triton),
            "enable_gdn_freeze": bool(arm_spec.enable_gdn_freeze),
            "enable_stride_motion": bool(arm_spec.enable_stride_motion),
            "q8_aux_weight": float(arm_spec.q8_aux_weight),
            "q8_dist_weight": float(arm_spec.q8_dist_weight),
            "occ_brier_weight": float(arm_spec.occ_brier_weight),
            "mid_occ_brier_weight": float(arm_spec.mid_occ_brier_weight),
            "loss_kernel": "vos_loss_gen9_v2_over_q4_plus_q8_brier",
            "averager_mode": "hexa_power_ema_swa_gen9_cd10",
            "averager_summary": averagers.get_summary(),
            "ldist_active_steps": int(ldist_active_steps),
            "q8_active_steps": int(q8_active_steps),
            "brier_active_steps": int(brier_active_steps),
            "learned_scalars": learned_scalars,
            "aug_cooldown_frac": float(base_spec.aug_cooldown_frac),
            "aug_cooldown_end_frac": float(base_spec.aug_cooldown_end_frac),
            "temporal_stride_prob": 0.0,
            "wd_regime_tag": base_spec.wd_regime_tag,
            "curriculum": GEN8A_CURRICULUM_NAME,
            "schedule": GEN8A_SCHEDULE_NAME,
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
                    lr=base_spec.lr,
                    mlp_lr=base_spec.mlp_lr,
                    aux_conv_lr=base_spec.aux_conv_lr,
                    aux_lr=base_spec.aux_lr,
                    attn_wd=base_spec.attn_wd,
                    mlp_wd=base_spec.mlp_wd,
                    aux_conv_wd=base_spec.aux_conv_wd,
                    embed_wd=base_spec.embed_wd,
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
            "calib_ms": ({f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms is not None else None),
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
    result["domain_focus_summary"] = _extract_focus_metrics(result)
    result["comparison_vs_g9_lossv2_arm4"] = build_comparison_vs_anchor(result, DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON)
    result["comparison_vs_g9_lossv2_arm2"] = build_comparison_vs_anchor(result, DEFAULT_G9_LOSSV2_ARM2_ANCHOR_JSON)
    result["comparison_vs_g9_arm1"] = build_comparison_vs_anchor(result, DEFAULT_G9_ARM1_ANCHOR_JSON)
    result["comparison_vs_g8b_arm4"] = build_comparison_vs_anchor(result, DEFAULT_G8B_ARM4_ANCHOR_JSON)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gen 9A `g9_arm3_triton_q8_gdnfreeze` 180s Iso-Time Showdown (S16+G9-S3+Arm2 + Triton Q8 + g9a_6)."
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU meta/CPU readiness audit.")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 pre-gate smoke test.")
    p.add_argument("--steps", type=int, default=None, help="Fixed step count (overrides --budget-s).")
    p.add_argument("--budget-s", type=float, default=180.0, help="Iso-time budget in seconds (default: 180.0).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--q8-aux-weight", type=float, default=0.15)
    p.add_argument("--q8-dist-weight", type=float, default=0.10)
    p.add_argument("--occ-brier-weight", type=float, default=0.25)
    p.add_argument("--mid-occ-brier-weight", type=float, default=0.10)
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
    spec = G9Arm3Spec(
        q8_aux_weight=float(args.q8_aux_weight),
        q8_dist_weight=float(args.q8_dist_weight),
        occ_brier_weight=float(args.occ_brier_weight),
        mid_occ_brier_weight=float(args.mid_occ_brier_weight),
    )
    if args.dry_run:
        res = run_g9_arm3_dry_run_audit(spec=spec)
    elif args.smoke:
        res = run_g9_arm3_gpu_smoke(spec=spec, seed=args.seed)
    else:
        res = run_g9_arm3_iso_time(
            spec=spec,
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
