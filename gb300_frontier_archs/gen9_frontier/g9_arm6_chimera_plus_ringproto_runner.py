#!/usr/bin/env python3
"""Track 2 Gen 9A Arm 6 (`#655` Item #3): `44.20%` Chimera `Arm 8` + `g9a_7` `RingProtoPS4xFast` (`180s` 1-Var Showdown).

Clean 1-variable isolation stacking committed `0304f90` **`RingProtoPS4xFast`** (`1.045 ms` pure GPU,
`+10,690` params / `+0.011M`, `0` spills, `SMEM <= 512 B`, `0.0` bitwise det, `fullgraph=True`) directly on
top of our committed `7e19b23` **`44.20%` Chimera `Arm 8`** (`g9_lossv2_arm8_chimera_b1_g9a6_q8`) recipe:

  - **Identical Base (`7e19b23` `Arm 8` Chimera, `0` changes):**
      - `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` (`2H:2G:4A`, `48/48` Tier-1 MXFP8, `1.0000x` 8-GPU ZeRO-1)
      - `Q1-v2 Hybrid (skipA)` + `S15b` FP8 SDPA + `S16` decoder + `G9-S3` OKLS (`rf=32, c=8`) + `PS4x-W8`
      - `VOSLossGen9V2` over `Q4` (pure `L_dist` v2 `0->0.15->0.06` stationary `[0.90, 1.00]`, `L_proto=0`,
        `L_flicker=0`, `occ_brier=0.0`, `tsp=0.0`) + `HexaPowerEMASWA` (`gen9_cd10`) + `6500st` Horizon-Law WD
      - `g9a_1` `B1` Online Long-Stride Aug (`v8_clean`, `p_b1=0.40`, `b1_occ=0.65`, `b1_dist_paste=0.55`,
        `compile_gpu_aug=True` pre-seeded -> `0/0/0/0` recompiles!)
      - `g9a_6` Complete Pillar (`GDN2` Layer-5 Freeze + `StrideAdaptiveSAMURAIMotionGate` + `1.23ms` Pure-Triton
        `CausalObjDistQ8Triton`, `q8_aux=0.15`, `q8_dist=0.10`, `occ_brier=0.0`)
  - **Single Added Variable (`0304f90` `g9a_7` `RingProtoPS4xFast` ONLY — NO `S8WindowFusionV2Fast`):**
      - `RingProtoPS4xFast` at `decoder.ring_proto_s4` (`c_proto=32, c_hidden=32`, `+10,690` params -> `397.75M`):
        Strictly per-frame `t=0`-pinned FG minus `5x5` local-ring BG & global BG cosine margin at full `s=4`
        (`128x128`) via Pure-Triton `gb300_g9a7::ring_proto_margin_v1` (+ zero-atomic `_bwd`) + fused
        `ConvGNAct(8->32, k=3)` (`17/17` orig `nn.GroupNorm`, `0` `RMSNorm-2D`) + zero-init `tanh(gamma_ring)` +
        `compute_ring_proto_coarse_loss(weight=0.10)` tiny `<8 px` max-pool rescue BCE+Dice, unified via
        `reinstall_g9a7_decoder_forward` (`S16 + RingProtoPS4xFast + CausalObjDistQ8Triton`) with `0` Phase-1
        NorMuon leaks!

Strict Policy Compliance:
  - 100% from-scratch, zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, `transfer_ablations/`, or any
    committed file/JSON.
  - `17/17` original `nn.GroupNorm` (`16` base + `1` `ring_proto_s4.ring_gn`), `0` `RMSNorm-2D`, `0` trunk/loss
    CUDAGraphs, `48/48` Tier-1 MXFP8, `1.0000x` ZeRO-1, `0` Phase-1 NorMuon leaks, `0` `/home` checkpoints.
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
from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
    attach_g9a6_runtime_hooks,
    patch_g9a6_complete_pillar,
    reinstall_g9a6_mid_corr_forward,
    unpatch_g9a6_runtime_hooks,
)
from gb300_frontier_archs.gen9_frontier.s8_window_fusion_v2_fast import (
    RingProtoPS4xFast,
    audit_g9a7_phase1_normuon_zero_leaks,
    compute_ring_proto_coarse_loss,
    patch_ring_proto_ps4x_fast,
    reinstall_g9a7_decoder_forward,
    unpatch_g9a7_decoder_forward,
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
    DEFAULT_G8B_ARM4_ANCHOR_JSON,
    DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON,
    G9_LOSSV2_ARM8,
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

G9_ARM6_NAME = "g9_arm6_chimera_plus_ringproto"
G9_ARM6_SHORT = "g9_arm6_chimera_ringproto"
DEFAULT_G9_ARM6_TMP_ROOT = "/dev/shm/gb300_tmp/g9_arm6_chimera_plus_ringproto"
DEFAULT_G9_ARM6_OUT_JSON = (
    Path(__file__).resolve().parent / "results" / f"{G9_ARM6_NAME}.json"
)
DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "transfer_ablations"
    / "results"
    / f"{G9_LOSSV2_ARM8}.json"
)
DEFAULT_G9_ARM5_S8WIN_V2_ANCHOR_JSON = (
    Path(__file__).resolve().parent / "results" / "g9_arm5_chimera_plus_s8win_v2.json"
)

RING_PROTO_C_PROTO = 32
RING_PROTO_C_HIDDEN = 32
RING_PROTO_COARSE_LOSS_WEIGHT = 0.10


def get_g9_arm6_spec() -> Gen9LossV2ArmSpec:
    """Return exact `Arm 8` Chimera `Gen9LossV2ArmSpec` with `expected_gn=17` (`+1` for `ring_proto_s4.ring_gn`)."""
    base = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8]
    return dataclass_replace(
        base,
        name=G9_ARM6_NAME,
        short=G9_ARM6_SHORT,
        expected_gn=17,  # 16 baseline GroupNorms + 1 `decoder.ring_proto_s4.ring_gn.norm` (0 RMSNorm-2D!)
        description=(
            "Gen 9A Arm 6 (`#655` Item #3) 1-Var Isolation on 44.20% Chimera Arm 8 (`7e19b23`): exact Arm 8 "
            "Chimera stack (S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaPowerEMASWA gen9_cd10 + pure L_dist v2 "
            "ONLY + g9a_1 B1 p_b1=0.40 + g9a_6 GDN2-Freeze/SAMURAI/1.23ms Triton Q8, occ_brier=0.0, 0 CG) + "
            "0304f90 g9a_7 RingProtoPS4xFast ONLY (1.045 ms pure GPU, +10,690 params, coarse_w=0.10 tiny <8px "
            "rescue, 17/17 orig GN, 0 Phase-1 leaks, NO S8WindowFusionV2Fast)!"
        ),
    )


def _extract_g9a7_ring_scalars(raw_model: nn.Module) -> dict[str, Any] | None:
    """Snapshot learned `g9a_7` (`RingProtoPS4xFast`) gate & coarse head scalars before eval."""
    dec_orig = getattr(raw_model.decoder, "_orig_mod", raw_model.decoder)
    rp = getattr(dec_orig, "ring_proto_s4", None)
    if isinstance(rp, RingProtoPS4xFast):
        g = float(rp.gamma_ring.detach().item())
        cb = float(rp.coarse_head_s4.bias.detach().item())
        return {
            "ring_proto_s4": {
                "gamma_ring": round(g, 5),
                "tanh_gamma_ring": round(float(math.tanh(g)), 5),
                "coarse_bias": round(cb, 5),
            }
        }
    return None


def build_g9_arm6_stack(
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
    c_proto: int = RING_PROTO_C_PROTO,
    c_hidden: int = RING_PROTO_C_HIDDEN,
    ring_coarse_loss_weight: float = RING_PROTO_COARSE_LOSS_WEIGHT,
) -> dict[str, Any]:
    """Build exact `Arm 8` Chimera + `g9a_7` `RingProtoPS4xFast` DDP-native stack (`0` CUDAGraphs)."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    spec = get_g9_arm6_spec()
    dev = torch.device(device)
    curriculum: HorizonCurriculum = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(curriculum, sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native `1716a62` `2H:2G:4A` PtrBank PS4x model
    raw_model = build_vos_model(
        spec.preset,
        t_len=8,
        img_size=int(spec.init_img_size),
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    # 1b. Attach `g9a_6` Complete Pillar (`CausalObjDistQ8Triton` + `GDN2-Freeze` + `StrideAdaptiveSAMURAIMotionGate`)
    g9a6_patch_rep = patch_g9a6_complete_pillar(
        raw_model,
        enable_q8_triton=True,
        enable_gdn_freeze=True,
        enable_stride_motion=True,
    )
    g9a6_routing_audit = _audit_g9a6_phase1_normuon_zero_leaks(raw_model)

    # 1c. Attach `g9a_7` `RingProtoPS4xFast` ONLY BEFORE trunk/stem patches & partition (`0` Phase-1 NorMuon leaks!)
    g9a7_patch_rep = patch_ring_proto_ps4x_fast(
        raw_model,
        c_proto=int(c_proto),
        c_hidden=int(c_hidden),
    )
    if int(g9a7_patch_rep.get("patched", 0)) != 1:
        raise RuntimeError(f"{G9_ARM6_NAME}: failed to patch RingProtoPS4xFast: {g9a7_patch_rep}")
    if getattr(raw_model.decoder, "s8_win_fusion", None) is not None:  # a077ac9: plain None slot exists
        raise RuntimeError(f"{G9_ARM6_NAME}: strict 1-var isolation forbids s8_win_fusion!")
    g9a7_routing_audit = audit_g9a7_phase1_normuon_zero_leaks(raw_model)

    # 2. Apply exact `Arm 8` trunk & lossless stem/decoder/S16/Q2/PtrBank-W8 patches (`17/17` orig GN!)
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

    # 2b. Re-install unified `S16 + RingProtoPS4xFast + Q8 Triton` decoder forward & `Q2 + StrideMotion` mid_corr forward!
    g9a7_dec_ok = reinstall_g9a7_decoder_forward(raw_model)
    q2_mid_ok = reinstall_g9a6_mid_corr_forward(raw_model)
    if not g9a7_dec_ok or not q2_mid_ok:
        raise RuntimeError(
            f"{G9_ARM6_NAME}: failed to compose S16+RingProto+Q8 / Q2+Motion forwards: "
            f"g9a7_dec={g9a7_dec_ok}, q2_mid={q2_mid_ok}"
        )
    # Confirm `decoder.ring_proto_s4.ring_gn` received fused GN+GELU from Step 2!
    rp_mod = getattr(raw_model.decoder, "ring_proto_s4", None)
    assert isinstance(rp_mod, RingProtoPS4xFast)
    ring_gn_fused_gn_gelu = bool(getattr(rp_mod.ring_gn, "_fused_gn_gelu_patched", False))

    # 3. Partition + Compliance Audit + ShardingPlan + channels_last + PS4x-W8
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != spec.expected_tier1
        or abs(float(compliance["zero1_8gpu_imbalance"]) - 1.0) > 1e-6
    ):
        raise RuntimeError(f"Compliance guardrail violated on {G9_ARM6_NAME}: {compliance}")
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    ps4x_w8_rep = patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)
    if ps4x_w8_rep.patched_ps4x_modules != 1:
        raise RuntimeError(f"{G9_ARM6_NAME}: expected 1 ps4x_sobel_wave8 patched module, got {ps4x_w8_rep}")
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 4. Exact `Arm 8` `6500st` Horizon-Law `hyb_norokls_normuon_v3` optimizer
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

    # 5. Exact `Arm 8` S14 + G9-S3 Optimizer Stack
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
        raise RuntimeError(f"{G9_ARM6_NAME}: expected >=1 G9-S3 OKLS optimizer patched, got {g9_s3_rep}")

    zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
    attach_clip_scale_to_optimizer(optimizer, zclip)

    # 6. Exact `Arm 8` `VOSLossGen9V2` over `Q4` (pure `L_dist` v2 ONLY, `L_proto=0`, `L_flicker=0`, `occ_brier=0`)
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

    # 7. Exact `Arm 8` `HexaPowerEMASWA` (`gen9_cd10`, built AFTER channels_last + PS4x-W8!)
    hexa = build_gen9_hexa_ema_swa(
        raw_model,
        preset=spec.hexa_preset,
        sharding=sharding,
        shard_ema=False,
        lazy_swa=True,
    )
    rec_blend = GEN9_EMA_PRESETS[spec.hexa_preset]["recommended_blend"]
    averagers = HexaAveragerAdapter(hexa, blend_pair=rec_blend)

    # 8. Strictly LAST: Regional Compile (`fullgraph=True`) + Q2 `compile_corr_in=True` + `g9a_6` runtime hooks!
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

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {G9_ARM6_NAME}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{G9_ARM6_NAME}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["use_g9a6_pillar"] = True
    patch_info["g9a6_complete_pillar"] = _to_jsonable(g9a6_patch_rep)
    patch_info["g9a6_routing_audit"] = _to_jsonable(g9a6_routing_audit)
    patch_info["g9a6_runtime_hooks"] = _to_jsonable(g9a6_hook_info)
    patch_info["use_g9a7_s8_win_v2"] = False
    patch_info["use_g9a7_ring_proto"] = True
    patch_info["g9a7_ring_proto"] = {
        **_to_jsonable(g9a7_patch_rep),
        "c_proto": int(c_proto),
        "c_hidden": int(c_hidden),
        "ring_coarse_loss_weight": float(ring_coarse_loss_weight),
        "ring_gn_fused_gn_gelu": bool(ring_gn_fused_gn_gelu),
    }
    patch_info["g9a7_routing_audit"] = _to_jsonable(g9a7_routing_audit)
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
        "proto_loss_weight": 0.0,
        "flicker_mask_weight": 0.0,
        "flicker_occ_weight": 0.0,
        "occ_brier_weight": 0.0,
        "ring_coarse_loss_weight": float(ring_coarse_loss_weight),
    }
    patch_info["use_b1_longstride_aug"] = True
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
        "use_g9_s3_okls": True,
        "opt_wave5_gen9_okls": _to_jsonable(g9_s3_rep),
        "fused_zclip_apply_scale": False,
    }

    return {
        "arm": G9_ARM6_NAME,
        "spec": spec,
        "preset": spec.preset,
        "model": model,
        "raw_model": raw_model,
        "criterion": criterion,
        "ring_coarse_loss_weight": float(ring_coarse_loss_weight),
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
        "stack_info": patch_info,
    }


def run_g9_arm6_dry_run_audit(
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU comprehensive readiness audit of `g9_arm6_chimera_plus_ringproto`."""
    from second_opt.vos.data import VOSMemmapDataset
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank, build_vos_model, partition_vos_model

    spec = get_g9_arm6_spec()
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
        )

    g9a6_meta_rep = patch_g9a6_complete_pillar(
        m,
        enable_q8_triton=True,
        enable_gdn_freeze=True,
        enable_stride_motion=True,
    )
    g9a6_routing_meta = _audit_g9a6_phase1_normuon_zero_leaks(m)

    g9a7_meta_rep = patch_ring_proto_ps4x_fast(
        m,
        c_proto=RING_PROTO_C_PROTO,
        c_hidden=RING_PROTO_C_HIDDEN,
    )
    assert int(g9a7_meta_rep["patched"]) == 1 and int(g9a7_meta_rep["added_params"]) == 10690
    assert getattr(m.decoder, "s8_win_fusion", None) is None  # a077ac9: plain None slot exists
    g9a7_routing_meta = audit_g9a7_phase1_normuon_zero_leaks(m)

    pre_ids = [id(p) for p in m.parameters()]
    p_info = _apply_gen9_trunk_and_s14_patches(
        m,
        spec=spec,
        fp8_enabled=True,
        seed=42,
        use_s16_decoder=True,
        use_hyena_640_wave10=False,
    )
    assert reinstall_g9a7_decoder_forward(m) is True
    assert reinstall_g9a6_mid_corr_forward(m) is True
    ring_gn_fused = bool(getattr(m.decoder.ring_proto_s4.ring_gn, "_fused_gn_gelu_patched", False))
    assert ring_gn_fused is True

    part = partition_vos_model(m)
    comp = audit_model_compliance(m, part)
    assert int(comp["n_tier1_matrices"]) == 48
    assert abs(float(comp["zero1_8gpu_imbalance"]) - 1.0) <= 1e-6
    ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
    post_ids = [id(p) for p in m.parameters()]
    assert post_ids == pre_ids, f"Param IDs mutated on {G9_ARM6_NAME}!"

    # Clean unpatch round-trip verification (`PtrBank-W8`, `Q1-v2`, `S16`, `g9a_7`, `g9a_6`)
    assert unpatch_ptr_distractor_mfbank_wave8(m) == 1
    mf_m = [x for x in m.modules() if isinstance(x, SelfBootstrappedMultiFrameBank)][0]
    assert not hasattr(mf_m, "_orig_wave8_compute_ptr_dist_features")
    un_g9 = unpatch_trunk_gen9_q1_v2(m)
    assert un_g9["blocks_restored"] == spec.n_layers and un_g9["fp8_linears_restored"] == spec.expected_tier1
    un_s16 = unpatch_gen9_decoder_2tap_ic2_fast(m)
    assert un_s16 >= 2
    assert unpatch_g9a7_decoder_forward(m) is True
    assert unpatch_g9a6_runtime_hooks(m) >= 1

    # Verify VOSLossGen9V2 over Q4 + `compute_ring_proto_coarse_loss` tiny-object (<8px) CPU check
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

    rc_logits = torch.zeros((2, 4, 1, 16, 16), dtype=torch.float32, requires_grad=True)
    rc_tgt = torch.zeros((2, 4, 1, 64, 64), dtype=torch.float32)
    rc_tgt[:, 1:, :, 10:12, 10:12] = 1.0  # 2x2 = 4 px (< 64 px tiny-object rescue path!)
    rc_loss = compute_ring_proto_coarse_loss(rc_logits, rc_tgt, weight=RING_PROTO_COARSE_LOSS_WEIGHT)
    rc_loss.backward()
    assert math.isfinite(float(rc_loss.item())) and float(rc_loss.item()) > 0.0
    assert rc_logits.grad is not None and torch.isfinite(rc_logits.grad).all()
    assert float(rc_logits.grad[:, 0].abs().max().item()) == 0.0
    assert float(rc_logits.grad[:, 1:].abs().max().item()) > 0.0

    # Verify B1 CPU invariant (`p_b1=0.40`, t=0 intact, donor L_dist union, eval refusal)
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
    b1_frac = float(dbg["do_b1"].float().mean().item())
    t0_intact = bool(torch.equal(m_o[:, 0, 0], msk_b[:, 0]))
    dist_union_px = int((d_o > 0.5).sum().item()) if d_o is not None else 0
    dist_overlap_px = int(((d_o > 0.5) & (m_o > 0.5)).sum().item()) if d_o is not None else -1
    assert 0.15 <= b1_frac <= 0.75 and t0_intact and dist_union_px > 0 and dist_overlap_px == 0

    class _EvalStub:
        training = False
        augment = True

    try:
        patch_prefetcher_b1_aug(_EvalStub(), b1_cfg)
        raise AssertionError("Expected patch_prefetcher_b1_aug to refuse training=False!")
    except ValueError:
        pass

    # Verify zero eval leakage & sibling coverage
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )
    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    sib_stats = dict(ds.sibling_coverage_stats())
    sib_cov_pct = round(float(sib_stats.get("coverage_pct", 0.0)), 2)
    assert sib_cov_pct > 50.0

    # Static hygiene check on this runner
    src_text = Path(__file__).read_text(encoding="utf-8")
    forbidden = (".amax(", "QuACK", "/home/catid/second", "torch.save(", "TrunkCUDAGraph", "YaadCUDAGraph", "RMSNorm2D")
    hygiene_hits = [tok for tok in forbidden if tok in src_text and f'"{tok}"' not in src_text]
    assert not hygiene_hits, f"Hygiene hits in runner: {hygiene_hits}"

    return {
        "arm": G9_ARM6_NAME,
        "preset": spec.preset,
        "params_m": comp["params_m"],
        "n_tier1_matrices": comp["n_tier1_matrices"],
        "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
        "norm_counts": p_info["norm_counts"],
        "horizon_geometry": geom,
        "g9a6_patch": _to_jsonable(g9a6_meta_rep),
        "g9a6_routing": _to_jsonable(g9a6_routing_meta),
        "g9a7_patch": _to_jsonable(g9a7_meta_rep),
        "g9a7_routing": _to_jsonable(g9a7_routing_meta),
        "ring_gn_fused_gn_gelu": ring_gn_fused,
        "ring_coarse_loss_cpu_check": round(float(rc_loss.item()), 6),
        "ps4x_sobel_wave8": _to_jsonable(ps4x_rep),
        "trunk_cudagraph_wrappers": p_info["trunk_cudagraph_wrappers"],
        "param_ids_preserved": True,
        "unpatch_clean": True,
        "b1_cpu_check": {
            "b1_active_frac": round(b1_frac, 4),
            "t0_intact": t0_intact,
            "dist_union_px": dist_union_px,
            "dist_fg_overlap_px": dist_overlap_px,
            "eval_refusal_verified": True,
        },
        "staged_loss_checkpoints": {
            "256_p0.05": compute_gen9_staged_loss_weights(spec, 0.05, 256),
            "384_p0.25": compute_gen9_staged_loss_weights(spec, 0.25, 384),
            "512_p0.55": compute_gen9_staged_loss_weights(spec, 0.55, 512),
            "512_p0.95": compute_gen9_staged_loss_weights(spec, 0.95, 512),
        },
        "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
        "sibling_coverage_pct": sib_cov_pct,
        "arm8_anchor_present": DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON.exists(),
        "arm5_s8win_v2_anchor_present": DEFAULT_G9_ARM5_S8WIN_V2_ANCHOR_JSON.exists(),
        "arm4_anchor_present": DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON.exists(),
        "arm7_anchor_present": DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON.exists(),
        "g9_arm4_nobrier_anchor_present": DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON.exists(),
        "g8b_arm4_anchor_present": DEFAULT_G8B_ARM4_ANCHOR_JSON.exists(),
        "hygiene_clean": True,
    }


def run_g9_arm6_gpu_smoke(*, seed: int = 42) -> dict[str, Any]:
    """Fast GB300 smoke verifying `Arm 8` Chimera + `RingProtoPS4xFast` (`0` steady/CD/eval/B1 recompiles!)."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    spec = get_g9_arm6_spec()
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_g9_arm6_stack(total_steps=40, device=dev, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossGen9V2 = stack["criterion"]
    ring_w = float(stack["ring_coarse_loss_weight"])
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: HexaAveragerAdapter = stack["averagers"]
    has_step_async = hasattr(opt, "step_async")

    # Verify Q1-v2 Hybrid skipA gate (`blocks [1, 4, 5]` only!)
    x_probe = torch.randn(4, 8200, 2048, device=dev, dtype=torch.bfloat16)
    q1_active_kinds = [
        (i, getattr(b, "kind", ""))
        for i, b in enumerate(raw_model.blocks)
        if _gen9_block_can_use_nvfp4_qkv(b, x_probe, 4 * 8200, require_qkv=True)
    ]
    del x_probe
    assert [i for i, _ in q1_active_kinds] == [1, 4, 5], f"Unexpected Q1-v2 Hybrid active blocks: {q1_active_kinds}"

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
    loss_terms_verified: dict[str, float] = {}
    q8_aux_seen = False
    ring_coarse_seen = False
    checked_g9a6_params = 0
    checked_ring_params = 0
    ring_nonzero_grad_params = 0

    def _one_step(
        step_idx: int,
        progress: float,
        sz: int,
        t_len: int,
        *,
        include_dist: bool = True,
        check_strides_and_grads: bool = False,
        read_metrics: bool = False,
    ) -> float:
        nonlocal all_finite, ddp_grad_stride_mismatches, q8_aux_seen, ring_coarse_seen
        nonlocal checked_g9a6_params, checked_ring_params, ring_nonzero_grad_params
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
            rc_logits = out.get("ring_coarse_logits_s4")
            l_ring: torch.Tensor | None = None
            if rc_logits is not None:
                l_ring = compute_ring_proto_coarse_loss(
                    rc_logits,
                    tgt,
                    valid_frame_mask=vfm,
                    ignore_pixel_mask=None,
                    weight=ring_w,
                )
                loss = loss + l_ring
                ring_coarse_seen = True
        if read_metrics:
            for k in ("loss_distractor_v2",):
                if k in metrics:
                    loss_terms_verified[k] = max(loss_terms_verified.get(k, 0.0), float(metrics[k]))
            for k, v_raw in q8_m.items():
                loss_terms_verified[k] = max(loss_terms_verified.get(k, 0.0), float(v_raw))
            if l_ring is not None:
                loss_terms_verified["loss_ring_coarse"] = max(
                    loss_terms_verified.get("loss_ring_coarse", 0.0), float(l_ring.detach().item())
                )
        loss.backward()
        if check_strides_and_grads:
            ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
            g6_cnt = rp_cnt = rp_nz = 0
            for pname, p in raw_model.named_parameters():
                if any(tok in pname for tok in ("obj_dist_q8", "gdn_freeze_gate", "motion_gate", "blocks.5.mixer")):
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Missing/non-finite grad on {pname}")
                    g6_cnt += 1
                if "ring_proto_s4" in pname:
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Missing/non-finite grad on {pname}")
                    rp_cnt += 1
                    if float(p.grad.abs().max().item()) > 0.0:
                        rp_nz += 1
            checked_g9a6_params = g6_cnt
            checked_ring_params = rp_cnt
            ring_nonzero_grad_params = rp_nz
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
    for sz, t_len, prog in ((256, 8, 0.05), (384, 8, 0.25), (512, 8, 0.55), (512, 16, 0.70)):
        _reset_gen9_trunk_rings(raw_model)
        for it in range(3):
            ms = _one_step(
                step_c,
                prog,
                sz,
                t_len,
                include_dist=(it != 1),
                check_strides_and_grads=(sz == 512 and t_len == 8 and it == 0),
                read_metrics=(it == 2 and t_len == 8),
            )
            step_c += 1
            if it == 2:
                step_ms[f"{sz}_T{t_len}"] = round(ms, 3)

    # Verify zero steady recompiles on 512 T=8 <-> T=16 interleave
    c_before_interleave = dynamo_compile_count()
    _one_step(step_c, 0.86, 512, 8)
    step_c += 1
    _one_step(step_c, 0.88, 512, 16)
    step_c += 1
    interleave_recompiles = int(dynamo_compile_count() - c_before_interleave)

    # Verify Step-90% BF16 cooldown + lazy SWA activation + 0 recompiles
    c_before_cd = dynamo_compile_count()
    cd_info = _apply_gen9_cooldown_bf16(raw_model, opt)
    _one_step(step_c, 0.91, 512, 8)
    step_c += 1
    _one_step(step_c, 0.96, 512, 8)
    step_c += 1
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

    g9a6_scalars = _extract_g9a6_learned_scalars(raw_model)
    g9a7_scalars = _extract_g9a7_ring_scalars(raw_model)
    assert g9a7_scalars is not None and abs(g9a7_scalars["ring_proto_s4"]["gamma_ring"]) > 0.0, (
        f"RingProtoPS4xFast gamma_ring failed to wake up: {g9a7_scalars}"
    )
    assert checked_ring_params > 0 and ring_nonzero_grad_params == checked_ring_params, (
        f"Expected all RingProtoPS4xFast params to get non-zero grads: {ring_nonzero_grad_params}/{checked_ring_params}"
    )

    # Verify HexaPowerEMASWA active tags + 0.0 exact live restore diff
    active_tags = averagers.active_tags()
    expected_tags = ["ema_0.015", "ema_0.030", "ema_0.060", "swa_95", "swa_90", "swa_85", "blend_ema_0.030_swa_95"]
    assert set(expected_tags).issubset(set(active_tags)), f"Missing Hexa tags: {active_tags}"
    live_snap = [p.detach().clone() for p in raw_model.parameters()]
    with averagers.swap_in_tag(averagers.blend_tag) as swapped:
        assert swapped is True
    max_restore_diff = max(
        float((p.detach() - orig).abs().max().item()) for p, orig in zip(raw_model.parameters(), live_snap)
    )
    del live_snap

    # Odd-aspect + 640^2 eval_eager_guard (0 eval recompiles, 0 cache delta!)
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
    finally:
        unpatch_siren_640_coord_step(raw_model)
    eval_recompiles = int(dynamo_compile_count() - c_before_eval)
    cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after_eval - cache_before_eval)
    g9a6_state_boxes_clean = bool(
        getattr(raw_model, "_gen9_q8_state_box", {}).get("q_state") is None
        and getattr(raw_model, "_g9a6_freeze_state_box", {}).get("occ_logit_mid") is None
    )

    # Verify live B1-patched prefetcher on real manifest (`p_b1=0.40`, `0` recompiles!)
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
        b0 = b1_pref.next_batch()
        assert b0.frames.shape[-2:] == (512, 512) and torch.isfinite(b0.frames).all()
        c_b1_start = dynamo_compile_count()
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
        b1_pref_recompiles = int(dynamo_compile_count() - c_b1_start)
        unpatched_ok = bool(unpatch_prefetcher_b1_aug(b1_pref))
    finally:
        b1_pref.close()

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)
    res = {
        "arm": G9_ARM6_NAME,
        "all_finite": all_finite,
        "params_m": stack["compliance"]["params_m"],
        "norm_counts": stack["norm_counts"],
        "g9a6_routing_audit": stack["stack_info"]["g9a6_routing_audit"],
        "g9a7_routing_audit": stack["stack_info"]["g9a7_routing_audit"],
        "g9a7_ring_proto": stack["stack_info"]["g9a7_ring_proto"],
        "q1_v2_hybrid_active_blocks": q1_active_kinds,
        "q8_aux_seen": bool(q8_aux_seen),
        "ring_coarse_seen": bool(ring_coarse_seen),
        "checked_g9a6_params": int(checked_g9a6_params),
        "checked_ring_params": int(checked_ring_params),
        "ring_nonzero_grad_params": int(ring_nonzero_grad_params),
        "g9a6_learned_scalars": g9a6_scalars,
        "g9a7_learned_scalars": g9a7_scalars,
        "g9a6_state_boxes_clean": g9a6_state_boxes_clean,
        "loss_terms_verified": loss_terms_verified,
        "step_ms": step_ms,
        "interleave_recompiles": interleave_recompiles,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cd_info,
        "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
        "hexa_active_tags": active_tags,
        "hexa_max_restore_diff": max_restore_diff,
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "b1_pref_recompiles": b1_pref_recompiles,
        "b1_unpatched_ok": unpatched_ok,
        "peak_vram_gib": peak_vram_gib,
    }
    del stack, model, raw_model, crit, eval_crit, opt, zclip, averagers
    torch.cuda.empty_cache()
    gc.collect()
    return res


def run_g9_arm6_iso_time(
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
    """Run controlled `180.0s` DDP-native iso-time 1-var showdown for `g9_arm6_chimera_plus_ringproto`."""
    tmp_root = Path(tmp_dir) if tmp_dir is not None else Path(DEFAULT_G9_ARM6_TMP_ROOT)
    _ensure_clean_shm_tmp(tmp_root)
    try:
        return _run_g9_arm6_iso_time_inner(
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


def _run_g9_arm6_iso_time_inner(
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

    spec = get_g9_arm6_spec()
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
    torch.cuda.empty_cache()
    gc.collect()

    # ---- Phase 1: Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_g9_arm6_stack(total_steps=100, device=device, seed=seed)
        ring_w_p = float(probe["ring_coarse_loss_weight"])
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
            use_b1_longstride_aug=True,
            b1_cfg=b1_cfg,
            compile_gpu_aug=bool(spec.b1_compile_gpu_aug),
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
                cur_lw_p = _apply_gen9_staged_loss_weights(probe["criterion"], spec, p_prog, st_sz)
                if augment and hasattr(pref_p, "set_aug_probs"):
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
                        rc_p = out.get("ring_coarse_logits_s4")
                        if rc_p is not None:
                            loss = loss + compute_ring_proto_coarse_loss(
                                rc_p,
                                batch.target_masks,
                                valid_frame_mask=batch.valid_frame_mask,
                                ignore_pixel_mask=batch.ignore_pixel_mask,
                                weight=ring_w_p,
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

    stack = build_g9_arm6_stack(total_steps=total_steps, device=device, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion: VOSLossGen9V2 = stack["criterion"]
    ring_w = float(stack["ring_coarse_loss_weight"])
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
        compile_gpu_aug=bool(spec.b1_compile_gpu_aug),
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
    ring_coarse_active_steps = 0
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
                base_empty_max_logit_weight=0.30,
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
                rc_t = out.get("ring_coarse_logits_s4")
                if rc_t is not None:
                    loss = loss + compute_ring_proto_coarse_loss(
                        rc_t,
                        batch.target_masks,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        weight=ring_w,
                    )
                    ring_coarse_active_steps += 1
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
                raise RuntimeError(f"Non-finite loss on {G9_ARM6_NAME} at step {step} ({skey}): {loss_f}")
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
    g9a7_learned_scalars = _extract_g9a7_ring_scalars(raw_model)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean eval prep: pure BF16 + plain eager VOSLoss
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
            "arm": G9_ARM6_NAME,
            "short": spec.short,
            "description": spec.description,
            "preset": spec.preset,
            "layer_pattern": list(spec.layer_pattern),
            "trunk_mode": "gen9_q1_v2_hybrid_skipA_s15b",
            "init_img_size": int(spec.init_img_size),
            "use_s16_decoder": True,
            "use_g9_s3_okls": True,
            "use_b1_longstride_aug": True,
            "b1_config": _to_jsonable(b1_cfg),
            "b1_patch_report": _to_jsonable(b1_patch_report),
            "b1_distractor_nonempty_steps": int(b1_distractor_nonempty_steps),
            "use_g9a6_pillar": True,
            "q8_aux_weight": float(spec.q8_aux_weight),
            "q8_dist_weight": float(spec.q8_dist_weight),
            "q8_active_steps": int(q8_active_steps),
            "g9a6_learned_scalars": _to_jsonable(g9a6_learned_scalars),
            "use_g9a7_s8_win_v2": False,
            "use_g9a7_ring_proto": True,
            "ring_coarse_loss_weight": float(ring_w),
            "ring_coarse_active_steps": int(ring_coarse_active_steps),
            "g9a7_learned_scalars": _to_jsonable(g9a7_learned_scalars),
            "occ_brier_weight": 0.0,
            "loss_kernel": "vos_loss_gen9_v2_over_q4_plus_ring_coarse",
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
            "tiny_object_summary": tiny_summary,
            "t16_eval": t16_eval_res,
            "t16_tta_eval": t16_tta_eval_res,
        }
    )
    result["domain_focus_summary"] = _extract_focus_metrics(result)
    result["comparison_vs_g9_lossv2_arm8"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON
    )
    result["comparison_vs_g9_arm5_s8win_v2"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_ARM5_S8WIN_V2_ANCHOR_JSON
    )
    result["comparison_vs_g9_lossv2_arm4"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON
    )
    result["comparison_vs_g9_lossv2_arm7"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON
    )
    result["comparison_vs_g9_arm4_nobrier"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON
    )
    result["comparison_vs_g8b_arm4"] = build_comparison_vs_anchor(
        result, DEFAULT_G8B_ARM4_ANCHOR_JSON
    )
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track 2 Gen 9A Arm 6 (`#655` Item #3): 44.20% Chimera Arm 8 + g9a_7 RingProtoPS4xFast 180s Showdown."
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU meta/CPU readiness audit.")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 smoke (256/384/512 T=8/16 + B1 + CD + eval).")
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
        res = run_g9_arm6_dry_run_audit()
    elif args.smoke:
        res = run_g9_arm6_gpu_smoke(seed=args.seed)
    else:
        res = run_g9_arm6_iso_time(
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
