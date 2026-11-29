#!/usr/bin/env python3
"""Track 2 Gen 8A Frontier (`#388`): `L=12, D=1536, d_ff=7424` Readiness Audit & `180s` Showdown Runner.

Inspects and validates `eda7b58`'s Gen 8A frontier pillars (`docs/gen8a_screen_matrix.md`) on `gemini1`:
  1. **CPU-First Readiness Audit (`run_gen8a_readiness_audit`):**
     - `corrgdn2_l12_1536_asym_mfbank_ps4x_2048` (`L=12, D=1536, d_ff=7424, kg=256 (GROUP_SIZE=6), H=12x128`,
       `395.34M`, `72/72` Tier-1, `1.000000x` 8-GPU ZeRO-1, `16/16` original `GroupNorm`, `0` `RMSNorm2D`,
       `11/12 = 91.7%` Wave 6A `NVFP4[0..10]`, `10/12 = 83.3%` Wave 7A `Q1` `blocks[1..10]`, `6x` FusedAsymKV +
       `cuDNN 9.26` FP8 SDPA, `3x` `gdn2_core_wave6`, `3x` `hyena_wave3` + `hyena_q3_wave7`, `mfbank_corr_q2_wave7`,
       `ps4x_sobel_wave8`, `opt_wave3_syrk_ns`, `opt_wave4_okls_tma_syrk`, `0` `TrunkCUDAGraph`) vs
       `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`L=8, D=2048, d_ff=7680`, `395.73M`, `48/48` Tier-1, `1.000000x` ZeRO-1).
     - `PtrBank + L_dist` (`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`, `out_dim=160`, `gemini1` `79.96%` sibling
       coverage via `VOSMemmapDataset(load_siblings=True)`, `compute_distractor_loss` `r=2` contour guard verification,
       plus explicit `#392` drift guards for `Q2` skip & `_ptr_grid_cache` eval snapshot).
     - `Y-128` at `D=1536` (`YaadETTTMemoryBlock(d_model=1536, yaad_heads=6, yaad_head_dim=128)`) + native `eda7b58`
       `corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8` (`397.32M`, `48/48` Tier-1 & native MXFP8, `audit_yaad_param_routing`).
     - `Composed S2L+RZ+HMM` (`second_opt.vos.train_vos.evaluate_vos_validation(..., eval_composed_s2l_rz=True)`).
  2. **100% DDP-Native (`0` `TrunkCUDAGraph`, `0` `YaadCUDAGraph`) `180s` Depth-vs-Width Showdown:**
     - `g8a_arm1_l8_d2048_s14_t16` (`L=8, D=2048, d_ff=7680`, `2H:2G:4A`, `48/48` Tier-1, `PS4x`)
     - `g8a_arm2_l12_d1536_s14_t16` (`L=12, D=1536, d_ff=7424`, `3H:3G:6A`, `72/72` Tier-1, `91.7%` NVFP4, `PS4x`)
     - Full Dual-Val (`1,883` tracks) + native `eda7b58` Composed `S2L+RZ+HMM` (`roi_zoom_area_thresh=0.005`) +
       `598`-clip native `T=16` Stress Eval, zero `/home` checkpoints (scratch strictly in `/dev/shm/gb300_tmp`).

Examples:
    # 1. Zero-GPU comprehensive Gen 8A readiness audit:
    "$GB300_PYTHON" gb300_frontier_archs/gen8a_frontier/gen8a_l12_runner.py --arm all --dry-run

    # 2. Fast GB300 smoke on L=12 D=1536 (both L2 & Q1 modes):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/gen8a_frontier/gen8a_l12_runner.py --arm l12 --smoke --crossblock-mode l2

    # 3. Full 180s iso-time run (strictly 1 arm per gpu_lock.sh hold, AFTER @bug-hunter [audit-pass]!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/gen8a_frontier/gen8a_l12_runner.py \
      --arm l12 --budget-s 180 --seed 42 --crossblock-mode l2 \
      --out gb300_frontier_archs/gen8a_frontier/results/g8a_arm2_l12_d1536_s14_t16.json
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
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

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
    reset_nvfp4_amax_rings,
    seed_nvfp4_sr_rank,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import patch_trunk_fused_nvfp4_rmsnorm
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
    DEFAULT_QKV_HEADROOMS,
    patch_trunk_crossblock_l2_q1,
    reset_wave7_amax_rings,
    set_wave7_nvfp4_qkv_enabled,
)
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import patch_gdn2_core_wave6
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3, patch_vos_loss_v2_wave3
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
    set_cooldown_bf16,
    snapshot_dynamic_caches,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _build_train_prefetcher,
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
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
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    DualAveragerTracker,
    SCHEDULE_PRESETS,
    compute_lr_scale,
)

G8A_L8_NAME = "g8a_arm1_l8_d2048_s14_t16"
G8A_L12_NAME = "g8a_arm2_l12_d1536_s14_t16"

GEN8A_ARM_SPECS: dict[str, dict[str, Any]] = {
    G8A_L8_NAME: {
        "short": "l8_d2048",
        "preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
        "d_model": 2048,
        "n_layers": 8,
        "d_ff": 7680,
        "kernel_groups": 256,
        "hyena_group_size": 8,
        "expected_tier1": 48,
        "expected_gn": 16,
        "expected_nvfp4_mlps": 7,
        "expected_q1_blocks": 6,  # blocks[1..6]
        "expected_h": 2,
        "expected_g": 2,
        "expected_a": 4,
        "layer_pattern": ["H", "G", "A", "A", "H", "G", "A", "A"],
        "description": (
            "Gen 8A Anchor L=8 D=2048 d_ff=7680 (2H:2G:4A, PS4x, 48/48 Tier-1, 16/16 GroupNorm, 1.0000x ZeRO-1, "
            "100% DDP-native 0 CUDAGraphs!) + S14 (S10-PS4x + Q2 + Q3 + GDN2-W6 + NVFP4-W6[0..6] + L2[/Q1] "
            "+ FusedAsymKV(24) + 4x cuDNN 9.26 FP8 SDPA + OptW3 + OptW4 + regional_compile + vos_loss_wave3)"
        ),
    },
    G8A_L12_NAME: {
        "short": "l12_d1536",
        "preset": "corrgdn2_l12_1536_asym_mfbank_ps4x_2048",
        "d_model": 1536,
        "n_layers": 12,
        "d_ff": 7424,
        "kernel_groups": 256,
        "hyena_group_size": 6,
        "expected_tier1": 72,
        "expected_gn": 16,
        "expected_nvfp4_mlps": 11,  # blocks[0..10] = 91.7% NVFP4!
        "expected_q1_blocks": 10,   # blocks[1..10] = 83.3% Q1!
        "expected_h": 3,
        "expected_g": 3,
        "expected_a": 6,
        "layer_pattern": ["H", "G", "A", "A", "H", "G", "A", "A", "H", "G", "A", "A"],
        "description": (
            "Gen 8A Deep Pillar L=12 D=1536 d_ff=7424 (3H:3G:6A, PS4x, 72/72 Tier-1, 16/16 GroupNorm, 1.0000x ZeRO-1, "
            "91.7% NVFP4[0..10], 100% DDP-native 0 CUDAGraphs!) + S14 (S10-PS4x + Q2 + Q3(G=6) + GDN2-W6 "
            "+ NVFP4-W6[0..10] + L2[/Q1] + FusedAsymKV(24) + 6x cuDNN 9.26 FP8 SDPA + OptW3 + OptW4 + regional_compile)"
        ),
    },
}

GEN8A_ARM_ALIASES: dict[str, str] = {
    "l8": G8A_L8_NAME,
    "arm1": G8A_L8_NAME,
    "g8a_l8_d2048": G8A_L8_NAME,
    "g8a_0": G8A_L8_NAME,
    G8A_L8_NAME: G8A_L8_NAME,
    "l12": G8A_L12_NAME,
    "arm2": G8A_L12_NAME,
    "g8a_l12_d1536": G8A_L12_NAME,
    "g8a_7": G8A_L12_NAME,
    G8A_L12_NAME: G8A_L12_NAME,
}

GEN8A_CURRICULUM_NAME = "r7_4stage_15_25_45_15_fwd_interleave50"
GEN8A_SCHEDULE_NAME = "cos_wsd_30_d2z"
GEN8A_NVFP4_MIN_M = 10000
GEN8A_ASYMKV_MIN_HW = 24
DEFAULT_GEN8A_TMP_ROOT = "/dev/shm/gb300_tmp/gen8a_frontier"


def resolve_gen8a_arm_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in GEN8A_ARM_ALIASES:
        raise ValueError(f"Unknown Gen 8A arm {name!r}; expected one of {sorted(GEN8A_ARM_ALIASES)}")
    return GEN8A_ARM_ALIASES[key]


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, Paths, sets, and tuples into JSON-serializable primitives."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_to_jsonable(v) for v in sorted(obj, key=str)]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _count_trunk_cudagraph_wrappers(model: nn.Module) -> int:
    """Verify ZERO `TrunkCUDAGraph` / `YaadCUDAGraph` wrappers are attached (100% DDP-native)."""
    cnt = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if "CUDAGraph" in cls_name and "VOSLoss" not in cls_name:
            cnt += 1
        if hasattr(mod, "_trunk_cg_state") or hasattr(mod, "_yaad_cg_state"):
            cnt += 1
    return cnt


def _reset_gen8a_nvfp4_rings(raw_model: nn.Module) -> dict[str, int]:
    """Reset both Wave 6A MLP (`7`/`11`) & Wave 7A Q1 QKV+O (`0`/`6`/`10`) `amax_ring`s on ProgRes switches."""
    return {
        "wave6_mlp_rings_reset": int(reset_nvfp4_amax_rings(raw_model)),
        "wave7_qkv_rings_reset": int(reset_wave7_amax_rings(raw_model)),
    }


def _apply_gen8a_cooldown_bf16(raw_model: nn.Module, optimizer: Any) -> dict[str, int]:
    """Step-90% BF16 cooldown toggling ALL MXFP8 + Wave 6A NVFP4 MLPs + Wave 7A Q1 QKV+O + cuDNN FP8 SDPA + OKLS."""
    info = set_cooldown_bf16(raw_model, enabled=False, optimizer=optimizer, flush_okls=True)
    info["wave7_q1_qkv_toggled"] = int(set_wave7_nvfp4_qkv_enabled(raw_model, False))
    info["cudnn_fp8_sdpa_toggled"] = int(set_cudnn_fp8_attn_enabled(raw_model, False))
    return info


def _cleanup_gen8a_runtime(criterion: Any | None = None, *, clear_fp8_sdpa: bool = True) -> None:
    if criterion is not None and hasattr(criterion, "clear_graphs") and callable(criterion.clear_graphs):
        criterion.clear_graphs()
    if clear_fp8_sdpa:
        clear_cudnn_fp8_sdpa_cache()


def _check_ddp_grad_stride_parity(raw_model: nn.Module) -> list[str]:
    """Return any parameter names with non-trivial stride mismatch (matching PyTorch DDP `reducer.cpp:337`)."""
    mismatches: list[str] = []
    for name, p in raw_model.named_parameters():
        g = p.grad
        if g is None:
            continue
        eff_p = tuple(s for sz, s in zip(p.shape, p.stride()) if sz > 1)
        eff_g = tuple(s for sz, s in zip(g.shape, g.stride()) if sz > 1)
        if eff_p != eff_g:
            mismatches.append(
                f"{name}: shape={tuple(p.shape)} param={tuple(p.stride())} grad={tuple(g.stride())}"
            )
    return mismatches


def _build_gen8a_train_prefetcher(
    train_manifest: str | Path,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
    augment: bool,
    load_siblings: bool = False,
) -> Any:
    """Build AsyncVOSBatchPrefetcher matching `iso_comparison._build_train_prefetcher` with optional `L_dist` siblings."""
    if not load_siblings:
        return _build_train_prefetcher(
            train_manifest, batch_size=batch_size, device=device, seed=seed, augment=augment
        )
    from second_opt.vos.data import AsyncVOSBatchPrefetcher, DistributedVOSLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    loader = DistributedVOSLoader(
        ds,
        batch_size=int(batch_size),
        rank=0,
        world_size=1,
        seed=int(seed),
        drop_last=True,
    )
    return AsyncVOSBatchPrefetcher(
        loader,
        device=device,
        dtype=torch.bfloat16,
        training=True,
        augment=bool(augment),
        n_slots=12,
        gpu_queue_depth=3,
        load_distractors=True,
    )


def _apply_gen8a_s14_model_patches(
    raw_model: nn.Module,
    *,
    arm_name: str,
    crossblock_mode: Literal["l2", "q1"] = "l2",
    fp8_enabled: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply canonical `S14` (`S10-PS4x` + `Q2` + `Q3` + `GDN2-W6` + `NVFP4-W6` + `L2/Q1` + `cuDNN FP8`) in order."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8

    if crossblock_mode not in ("l2", "q1"):
        raise ValueError(f"crossblock_mode must be 'l2' or 'q1', got {crossblock_mode!r}")

    spec = GEN8A_ARM_SPECS[arm_name]
    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})

    # 1. Pre-FP8 lossless stem/decoder (16/16 original GroupNorm intact, 0 RMSNorm2D!)
    gn_gelu_rep = patch_fused_groupnorm_stem_decoder(raw_model)
    stem_w5_rep = patch_stem_decoder_lossless_wave5(raw_model, apply_fused_gn_gelu=False)
    norm_counts = _count_norm_types(raw_model)
    if norm_counts["groupnorm_count"] != spec["expected_gn"] or norm_counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(
            f"GroupNorm-intact guardrail violated on {arm_name}: expected {spec['expected_gn']} GN / 0 RMSNorm2D, got {norm_counts}"
        )

    # 2. MXFP8 + Wave 6A NVFP4[0..L-2] (FP32 dw, 4-step GPU amax_ring, 2.50x headroom) + FusedAsymKV + cuDNN FP8 SDPA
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
        if int(fp8_info.get("converted", 0)) != spec["expected_tier1"]:
            raise RuntimeError(
                f"Expected {spec['expected_tier1']}/{spec['expected_tier1']} MXFP8 on {arm_name}, got {fp8_info}"
            )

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

    # 3. Post-FP8 S14 mixer & correlation kernels -> Wave 7A L2/Q1 LAST so _forward_from_qkv chains cleanly!
    gdn2_fast_n = int(patch_gdn2_fast(raw_model))
    gdn2_w6_rep = patch_gdn2_core_wave6(raw_model)
    corr_hyena_info = patch_corr_hyena_fast(raw_model)
    q2_rep = patch_mfbank_corr_q2_wave7(raw_model, compile_corr_in=False, compile_mid_corr=False)
    hyena_w3_n = int(patch_hyena_wave3(raw_model))
    hyena_q3_rep = patch_hyena_q3_wave7(raw_model)
    wave7_info = patch_trunk_crossblock_l2_q1(
        raw_model,
        mode=str(crossblock_mode),
        nvfp4_skip_last_n=1,
        nvfp4_min_m=GEN8A_NVFP4_MIN_M,
        use_rht=True,
        use_bwd_sr=True,
        use_delayed_amax=True,
        qkv_headrooms=DEFAULT_QKV_HEADROOMS,
        fuse_mixer_wo=True,
    )

    # Strict architectural counts verification
    n_w6_mlp = sum(1 for m in raw_model.modules() if isinstance(m, Wave6NVFP4ReLU2MLP))
    q1_active_indices = [
        i for i, b in enumerate(raw_model.blocks) if bool(getattr(b, "nvfp4_qkv_active", False))
    ]
    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)

    if n_w6_mlp != spec["expected_nvfp4_mlps"]:
        raise RuntimeError(
            f"{arm_name}: expected {spec['expected_nvfp4_mlps']} Wave6NVFP4ReLU2MLP (skip block {spec['n_layers']-1}), got {n_w6_mlp}"
        )
    expected_q1_idx = list(range(1, spec["n_layers"] - 1)) if crossblock_mode == "q1" else []
    if q1_active_indices != expected_q1_idx:
        raise RuntimeError(
            f"{arm_name} ({crossblock_mode}): expected Q1 active blocks {expected_q1_idx}, got {q1_active_indices}"
        )
    if gdn2_w6_rep.patched_gdn2_modules != spec["expected_g"]:
        raise RuntimeError(
            f"{arm_name}: expected {spec['expected_g']} gdn2_core_wave6 modules, got {gdn2_w6_rep.patched_gdn2_modules}"
        )
    if hyena_q3_rep.patched_modules != spec["expected_h"]:
        raise RuntimeError(
            f"{arm_name}: expected {spec['expected_h']} hyena_q3_wave7 modules, got {hyena_q3_rep.patched_modules}"
        )
    if int(fp8_sdpa_info.get("patched", 0)) != spec["expected_a"]:
        raise RuntimeError(
            f"{arm_name}: expected {spec['expected_a']} cuDNN FP8 SDPA modules, got {fp8_sdpa_info}"
        )
    if n_trunk_cg != 0:
        raise RuntimeError(f"{arm_name}: expected 0 trunk CUDAGraph wrappers (DDP-native!), got {n_trunk_cg}")

    return {
        "crossblock_mode": crossblock_mode,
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
        "nvfp4_mlp_pct": round(100.0 * float(n_w6_mlp) / float(spec["n_layers"]), 2),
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


def build_gen8a_s14_stack(
    arm_name: str,
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    crossblock_mode: Literal["l2", "q1"] = "l2",
    loss_cg_max_entries: int = 4,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
    distractor_loss_weight: float = 0.0,
) -> dict[str, Any]:
    """Build complete DDP-native Gen 8A `S14` (`S10-PS4x` + `Q2` + `Q3` + `GDN2-W6` + `NVFP4-W6` + `L2/Q1` + `OptW3/W4`) stack."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm = resolve_gen8a_arm_name(arm_name)
    spec = GEN8A_ARM_SPECS[arm]
    dev = torch.device(device)

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native eda7b58 Gen 8A model on target device
    raw_model = build_vos_model(
        spec["preset"],
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    # 2. Apply S14 model patches (0 TrunkCUDAGraph, 16/16 original GroupNorm intact!)
    patch_info = _apply_gen8a_s14_model_patches(
        raw_model,
        arm_name=arm,
        crossblock_mode=crossblock_mode,
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
    )
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # 3. Partition + Compliance Audit + ShardingPlan + channels_last + S10-PS4x Wave 8 (AFTER channels_last_1x1!)
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != spec["expected_tier1"]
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

    # 4. Locked Gen 8A `docs/gen8a_screen_matrix.md` §2.1 `hyb_norokls_normuon_v3` optimizer hyperparams
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": 1.05e-3,
        "mlp_wd": 0.033,
        "mlp_ns_precond": "aol",
        "aux_conv_lr": 1.0e-3,
        "aux_conv_wd": 0.024,
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
    }
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.00125,
        weight_decay=0.0095,
        embed_weight_decay=0.016,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    opt_hyperparams = inspect_optimizer_hyperparams(optimizer)

    # 5. Full S14 Optimizer Stack (`unified_aux_conv + M3 dual-stream + OptW2 + OptW3 + OptW4 + FusedZClip`)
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

    # 6. Locked VOSLoss v2 + vos_loss_wave3 (hist_exact, max_graph_entries=4 for 256/384/512-T8/512-T16)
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
        distractor_loss_weight=float(max(0.0, distractor_loss_weight)),
    )
    criterion.set_ohem_top_frac(0.35)
    criterion = patch_vos_loss_v2_wave3(
        criterion,
        lovasz_mode="hist_exact",
        use_cudagraph=(dev.type == "cuda"),
        max_graph_entries=max(1, int(loss_cg_max_entries)),
        device=dev,
    )

    # 7. Locked `paired` EMA/SWA tracker (exact apples-to-apples vs ult5 / yaad_arm7..9!)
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

    post_param_ids = [id(p) for p in raw_model.parameters()]
    if post_param_ids != pre_param_ids:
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
        "preset": spec["preset"],
        "crossblock_mode": crossblock_mode,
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


def _audit_single_gen8a_arm_meta(
    arm_name: str,
    *,
    crossblock_mode: Literal["l2", "q1"] = "l2",
) -> dict[str, Any]:
    """Zero-GPU `meta` audit of a Gen 8A depth/width arm across ALL Gen 8 kernels + optimizer stack."""
    arm = resolve_gen8a_arm_name(arm_name)
    spec = GEN8A_ARM_SPECS[arm]
    curr: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curr.validate_with_schedule(sched)
    geom = curr.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})
    asymkv_t_geom = []
    for st in curr.stages:
        hw = st.img_size // 16
        l_q = int(st.t_len) * (hw * hw) + 8
        m_q = int(st.mbs) * l_q
        l_kv = ((hw * hw) + (int(st.t_len) - 1) * ((hw // 2) * (hw // 2)) + 8) if hw >= GEN8A_ASYMKV_MIN_HW else l_q
        m_kv = int(st.mbs) * l_kv
        asymkv_t_geom.append({
            "img_size": int(st.img_size),
            "t_len": int(st.t_len),
            "mbs": int(st.mbs),
            "frac": float(st.frac),
            "use_synth_t16": bool(st.use_synth_t16),
            "synth_interleave_prob": float(st.synth_interleave_prob),
            "L_q": l_q,
            "M_q": m_q,
            "M_q_mod_32": m_q % 32,
            "L_kv": l_kv,
            "M_kv": m_kv,
            "M_kv_mod_32": m_kv % 32,
            "cudnn_fp8_expected": bool(l_q in STATIC_TRAIN_LS and l_kv in eff_kv_ls),
        })

    with torch.device("meta"):
        stack = build_gen8a_s14_stack(
            arm,
            total_steps=100,
            device="meta",
            seed=42,
            crossblock_mode=crossblock_mode,
            fp8_enabled=True,
            compile_regions=False,
        )
        cfg = stack["raw_model"].config
        dim_alignment = {
            "d_model": int(cfg.d_model),
            "d_model_mod_128": int(cfg.d_model) % 128,
            "d_ff": int(cfg.d_ff),
            "d_ff_mod_128": int(cfg.d_ff) % 128,
            "n_layers": int(cfg.n_layers),
            "head_dim": int(cfg.head_dim),
            "n_heads": int(cfg.d_model) // int(cfg.head_dim),
            "kernel_groups": int(cfg.kernel_groups),
            "hyena_group_size": int(cfg.d_model) // int(cfg.kernel_groups),
            "okls_split_half": int(cfg.d_model) // 2,
            "okls_split_half_mod_128": (int(cfg.d_model) // 2) % 128,
        }
        if dim_alignment["d_model_mod_128"] != 0 or dim_alignment["d_ff_mod_128"] != 0:
            raise RuntimeError(f"Blackwell 128-alignment violated on {arm}: {dim_alignment}")

    return {
        "arm": arm,
        "preset": spec["preset"],
        "crossblock_mode": crossblock_mode,
        "layer_pattern": spec["layer_pattern"],
        "dim_alignment": dim_alignment,
        "norm_counts": stack["norm_counts"],
        "compliance": stack["compliance"],
        "opt_hyperparams": stack["opt_hyperparams"],
        "s14_info": stack["s14_info"],
        "horizon_geometry": geom,
        "asymkv_t_geometry": asymkv_t_geom,
    }


def _audit_ptrbank_ldist_y128_composed_cpu(
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU audit of `eda7b58`'s PtrBank, L_dist, Y-128 @ D=1536, & Composed S2L+RZ+HMM APIs."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.data import VOSMemmapDataset
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss, compute_distractor_loss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer, evaluate_vos_validation
    from second_opt.vos.yaad_ettt import YaadETTTMemoryBlock, audit_yaad_param_routing

    # 1. PtrBank preset compliance + `#392` drift guards
    with torch.device("meta"):
        m_ptr = build_vos_model(
            "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch"
        )
        ptr_part = partition_vos_model(m_ptr)
        ptr_comp = audit_model_compliance(m_ptr, ptr_part)
        ptr_norms = _count_norm_types(m_ptr)
        mf_bank = getattr(getattr(m_ptr, "mid_corr_block", None), "mf_bank", None)
        ptr_out_dim = int(getattr(mf_bank, "out_dim", -1))
        ptr_has_cache = hasattr(mf_bank, "_ptr_grid_cache")

    # 2. L_dist sibling coverage on gemini1 + CPU contour-guard exactness (`r=2` zero grad on target boundary!)
    ds_sib = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    sib_stats = dict(ds_sib.sibling_coverage_stats())

    z = torch.zeros((2, 4, 1, 16, 16), dtype=torch.float32, requires_grad=True)
    y = torch.zeros((2, 4, 1, 16, 16), dtype=torch.float32)
    s = torch.zeros((2, 4, 1, 16, 16), dtype=torch.float32)
    y[:, :, :, 4:8, 4:8] = 1.0
    # Sibling overlaps 2px halo (cols 8..10) AND sits clearly outside halo (cols 12..15)
    s[:, :, :, 4:8, 8:15] = 1.0
    loss_dist = compute_distractor_loss(z, y, s, margin=0.5, gamma=1.0, guard_radius=2)
    loss_dist.backward()
    assert z.grad is not None
    # Verify t=0 untouched, r=2 halo (cols 8..9) zero-grad, and far sibling (cols 10..14) strictly positive grad!
    t0_grad_max = float(z.grad[:, 0].abs().max().item())
    halo_grad_max = float(z.grad[:, 1:, :, 4:8, 8:10].abs().max().item())
    far_grad_min = float(z.grad[:, 1:, :, 4:8, 10:15].min().item())
    ldist_check = {
        "loss_finite": bool(math.isfinite(float(loss_dist.detach().item())) and float(loss_dist.detach().item()) > 0.0),
        "t0_grad_max": t0_grad_max,
        "halo_r2_grad_max": halo_grad_max,
        "far_sibling_grad_min": far_grad_min,
        "vos_loss_accepts_distractor_mask": "distractor_mask" in inspect.signature(VOSLoss.forward).parameters,
        "sibling_coverage": sib_stats,
    }
    if not (ldist_check["loss_finite"] and t0_grad_max == 0.0 and halo_grad_max == 0.0 and far_grad_min > 0.0):
        raise RuntimeError(f"L_dist contour-guard check failed: {ldist_check}")

    # 3. Native eda7b58 Y-128 at D=1536 (6+6 heads d_h=128 -> L=12 3H:3Y:6A ready!) + corryaad_2h2y4a preset
    with torch.device("meta"):
        y_1536 = YaadETTTMemoryBlock(d_model=1536, yaad_heads=6, yaad_head_dim=128, ns_steps=3)
        y128_1536_info = {
            "d_model": int(y_1536.d_model),
            "yaad_heads": int(y_1536.yaad_heads),
            "total_heads": int(y_1536.total_heads),
            "head_dim": int(y_1536.head_dim),
            "sram_d128_ready": bool(int(y_1536.head_dim) == 128 and int(y_1536.total_heads) * 128 == 1536),
        }
        m_yaad = build_vos_model(
            "corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch"
        )
        y_fp8 = dict(
            convert_vos_trunk_to_fp8(
                m_yaad, FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn")
            )
        )
        y_part = partition_vos_model(m_yaad)
        y_comp = audit_model_compliance(m_yaad, y_part)
        y_sharding = build_sharding_plan(y_part.matrix_params, rank=0, world_size=1)
        y_opt = create_vos_optimizer(
            name="hyb_norokls_normuon_v3",
            partition=y_part,
            sharding=y_sharding,
            lr=0.03,
            aux_lr=0.00125,
            weight_decay=0.0095,
            embed_weight_decay=0.016,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs={"mlp_lr": 1.05e-3, "mlp_wd": 0.033, "aux_conv_lr": 1.0e-3, "aux_conv_wd": 0.024},
        )
        y_routing = audit_yaad_param_routing(y_opt, m_yaad)
        y_norms = _count_norm_types(m_yaad)

    # 4. Composed S2L+RZ+HMM eval API readiness
    eval_sig = inspect.signature(evaluate_vos_validation).parameters
    composed_api = {
        "eval_composed_s2l_rz": "eval_composed_s2l_rz" in eval_sig,
        "composed_rz_area_thresh": "composed_rz_area_thresh" in eval_sig,
        "composed_rz_ultra_thresh": "composed_rz_ultra_thresh" in eval_sig,
        "composed_s2l_min_area": "composed_s2l_min_area" in eval_sig,
        "eval_sam2long": "eval_sam2long" in eval_sig,
        "eval_roi_zoom": "eval_roi_zoom" in eval_sig,
    }
    if not all(composed_api.values()):
        raise RuntimeError(f"Composed S2L+RZ+HMM eval API incomplete: {composed_api}")

    return {
        "ptrbank": {
            "preset": "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
            "compliance": ptr_comp,
            "norm_counts": ptr_norms,
            "mf_bank_out_dim": ptr_out_dim,
            "has_ptr_grid_cache": ptr_has_cache,
            "known_drift_guards_392": [
                "Skip mfbank_corr_q2_wave7 on SelfBootstrappedMultiFrameBank(use_ptr_dist_bank=True) until ptr_distractor_mfbank_wave8 lands",
                "Snapshot/restore mf_bank._ptr_grid_cache alongside eval_eager_guard during variable-aspect validation",
            ],
        },
        "l_dist": ldist_check,
        "y128_d1536": y128_1536_info,
        "native_corryaad_2h2y4a": {
            "preset": "corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8",
            "compliance": y_comp,
            "norm_counts": y_norms,
            "fp8_native": y_fp8,
            "yaad_routing": y_routing,
        },
        "composed_s2l_rz_hmm_api": composed_api,
    }


def run_gen8a_readiness_audit(
    arm_name: str = "all",
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """$0.00 / zero-GPU comprehensive Gen 8A readiness audit (`L=12 D=1536`, `L=8 D=2048`, `PtrBank`, `L_dist`, `Y-128`, `Composed S2L+RZ+HMM`)."""
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )
    key = str(arm_name).strip().lower()
    arms = [G8A_L8_NAME, G8A_L12_NAME] if key == "all" else [resolve_gen8a_arm_name(arm_name)]

    arm_audits: dict[str, Any] = {}
    for a in arms:
        arm_audits[a] = {
            "mode_l2": _audit_single_gen8a_arm_meta(a, crossblock_mode="l2"),
            "mode_q1": _audit_single_gen8a_arm_meta(a, crossblock_mode="q1"),
        }

    pillars = _audit_ptrbank_ldist_y128_composed_cpu(train_manifest=train_manifest)
    return {
        "curriculum": GEN8A_CURRICULUM_NAME,
        "schedule": GEN8A_SCHEDULE_NAME,
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "train_clips": int(leak_report.get("train_clips", 0)),
        "arms": arm_audits,
        "eda7b58_pillars": pillars,
    }


def run_gen8a_gpu_smoke(
    arm_name: str,
    *,
    crossblock_mode: Literal["l2", "q1"] = "l2",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Fast GB300 smoke proving DDP-native `L=12 D=1536` / `L=8 D=2048` + S14 (`S10-PS4x`, `Q2`, `Q3`, `L2/Q1`, `OptW3/W4`) + CD + eval."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    arm = resolve_gen8a_arm_name(arm_name)
    dev = torch.device(device)
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_gen8a_s14_stack(
        arm,
        total_steps=40,
        device=dev,
        seed=42,
        crossblock_mode=crossblock_mode,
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

    # Interleave 512^2 T=8 <-> 512^2 T=16 + G6 precision-switch -> 0 Dynamo recompiles!
    if hasattr(opt, "on_precision_switch"):
        opt.on_precision_switch()
    b8 = _synth(512, 8)
    b16 = _synth(512, 16)
    comp_before_il = dynamo_compile_count()
    for _ in range(2):
        _one_step(*b8)
        _one_step(*b16)
    interleave_recompiles = int(dynamo_compile_count() - comp_before_il)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Step-90% BF16 cooldown (MXFP8 + Wave 6A MLP + Wave 7A Q1 + cuDNN FP8 SDPA -> 100% BF16 + OKLS refresh!)
    c_before_cd = dynamo_compile_count()
    cooldown_info = _apply_gen8a_cooldown_bf16(raw_model, opt)
    q1_active_after_cd = [
        i for i, b in enumerate(raw_model.blocks) if bool(getattr(b, "nvfp4_qkv_active", False))
    ]
    _one_step(*b8)
    _one_step(*b16)
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

    # Eval eager guard check on BOTH T=8 & T=16 (0 eval recompiles, 0 cache delta!)
    set_cudnn_fp8_attn_enabled(raw_model, False)
    _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
    raw_model.eval()
    c_before_eval = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    with torch.inference_mode(), eval_eager_guard(raw_model), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o8 = raw_model(b8[0][:2], b8[1][:2], return_aux=False)
        o16 = raw_model(b16[0][:2], b16[1][:2], return_aux=False)
    eval_recompiles = int(dynamo_compile_count() - c_before_eval)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after - cache_before)
    eval_shapes_ok = (
        tuple(o8["mask_logits"].shape) == (2, 8, 1, 512, 512)
        and tuple(o16["mask_logits"].shape) == (2, 16, 1, 512, 512)
        and bool(torch.isfinite(o8["mask_logits"]).all().item())
        and bool(torch.isfinite(o16["mask_logits"]).all().item())
    )
    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    s14_info = stack["s14_info"]

    del stack, model, raw_model, crit, opt, zclip, b8, b16, o8, o16
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": arm,
        "crossblock_mode": crossblock_mode,
        "all_finite": bool(all_finite),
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
        "eval_shapes_ok": bool(eval_shapes_ok),
    }


def _evaluate_composed_s2l_rz_hmm_split(
    raw_model: nn.Module,
    manifest_path: str | Path,
    *,
    device: torch.device,
    batch_size: int = 16,
    max_batches: int | None = None,
    roi_zoom_area_thresh: float = 0.005,
    composed_rz_ultra_thresh: float = 0.0020,
    composed_s2l_min_area: float = 256.0,
) -> dict[str, Any]:
    """Run native `eda7b58` `evaluate_vos_validation(..., eval_composed_s2l_rz=True)` cleanly on one manifest."""
    from second_opt.distributed import DistContext
    from second_opt.vos.data import FixedVOSValidationLoader, VOSMemmapDataset
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.train_vos import evaluate_vos_validation

    ds = VOSMemmapDataset(manifest_path, verify_sha256=False)
    loader: Any = FixedVOSValidationLoader(
        ds,
        batch_size=int(batch_size),
        rank=0,
        world_size=1,
        device=device,
        dtype=torch.bfloat16,
        cache_shard=(max_batches is None),
        cache_on_gpu=False,
        num_load_threads=4,
    )
    if max_batches is not None:
        limit = max(1, int(max_batches))

        class _SlicedLoader:
            def __init__(self, inner: Any, n: int) -> None:
                self._inner = inner
                self._n = n

            def __len__(self) -> int:
                return min(len(self._inner), self._n)

            def __iter__(self):
                for i, b in enumerate(self._inner):
                    if i >= self._n:
                        break
                    yield b

        loader = _SlicedLoader(loader, limit)

    crit_eval = VOSLoss(loss_version="v2")
    dist_ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device=device)

    c_before = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    t0 = time.perf_counter()
    with eval_eager_guard(raw_model):
        summary = evaluate_vos_validation(
            raw_model,
            loader,
            crit_eval,
            dist_ctx,
            torch.bfloat16,
            dataset_names=list(ds.dataset_names),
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
            roi_zoom_area_thresh=float(roi_zoom_area_thresh),
            eval_composed_s2l_rz=True,
            composed_rz_area_thresh=float(roi_zoom_area_thresh),
            composed_rz_ultra_thresh=float(composed_rz_ultra_thresh),
            composed_s2l_min_area=float(composed_s2l_min_area),
        )
    elapsed_s = round(time.perf_counter() - t0, 3)
    eval_recompiles = int(dynamo_compile_count() - c_before)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    cache_delta = int(cache_after - cache_before)
    comp_hmm = summary.get("composed_s2l_rz_hmm_bayes") or {}
    comp_raw = summary.get("composed_s2l_rz") or {}
    return {
        "n_clips": len(ds) if max_batches is None else min(len(ds), int(batch_size) * int(max_batches)),
        "eval_s": elapsed_s,
        "eval_recompiles": eval_recompiles,
        "cache_delta": cache_delta,
        "raw_jf": float(summary.get("J_and_F", 0.0)),
        "hmm_bayes_jf": float(summary.get("hmm_bayes_best_jf", summary.get("hmm_bayes_jf", 0.0))),
        "composed_s2l_rz_jf": float(summary.get("composed_s2l_rz_jf", 0.0)),
        "composed_s2l_rz_micro_jf": float(comp_raw.get("micro_JF", 0.0)),
        "composed_s2l_rz_hmm_bayes_jf": float(summary.get("composed_s2l_rz_hmm_bayes_jf", 0.0)),
        "composed_s2l_rz_hmm_bayes_micro_jf": float(comp_hmm.get("micro_JF", 0.0)),
        "composed_s2l_rz_hmm_bayes_best_gamma": summary.get("composed_s2l_rz_hmm_bayes_best_gamma"),
        "composed_s2l_rz_area_thresh": float(roi_zoom_area_thresh),
        "composed_s2l_rz_per_dataset_jf": {
            k: round(float(v.get("JF", 0.0)), 6)
            for k, v in (comp_hmm or comp_raw).get("per_dataset", {}).items()
        },
    }


def run_gen8a_iso_time(
    arm_name: str,
    *,
    steps: int | None = None,
    budget_s: float | None = 180.0,
    seed: int = 42,
    crossblock_mode: Literal["l2", "q1"] = "l2",
    distractor_loss_weight: float = 0.0,
    eval_composed_s2l_rz: bool = True,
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
    """Execute one 100% DDP-native Gen 8A arm (`L=8 D=2048` or `L=12 D=1536`) on `180s` Dual-Val + Composed S2L+RZ+HMM + `T=16`."""
    from second_opt.vos.metrics import compute_distractor_loss
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")

    arm = resolve_gen8a_arm_name(arm_name)
    spec = GEN8A_ARM_SPECS[arm]
    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )

    use_ldist = float(distractor_loss_weight) > 0.0
    eff_tmp = tmp_dir if tmp_dir is not None else f"{DEFAULT_GEN8A_TMP_ROOT}/{spec['short']}"
    tmp_path = _ensure_clean_shm_tmp(eff_tmp)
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
        probe = build_gen8a_s14_stack(
            arm,
            total_steps=100,
            device=device,
            seed=seed,
            crossblock_mode=crossblock_mode,
            loss_cg_max_entries=loss_cg_max_entries,
            distractor_loss_weight=distractor_loss_weight,
        )
        pref_p = _build_gen8a_train_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed + 777,
            augment=augment,
            load_siblings=use_ldist,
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
                    batch, meta = adapter_p.next_stage_batch(
                        st, return_metadata=True, force_synth=force_synth
                    )
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= n_warm:
                        ev0.record()
                    probe["optimizer"].zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(
                        probe["raw_model"],
                        batch,
                        return_aux=True,
                        progress=0.0,
                        meta=meta,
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
                        dist_m = getattr(batch, "distractor_mask", None)
                        if use_ldist and dist_m is not None:
                            loss = loss + float(distractor_loss_weight) * compute_distractor_loss(
                                out["mask_logits"],
                                batch.target_masks,
                                dist_m,
                                valid_frame_mask=batch.valid_frame_mask,
                                ignore_pixel_mask=batch.ignore_pixel_mask,
                                sample_weights=batch.sample_weights,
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

    stack = build_gen8a_s14_stack(
        arm,
        total_steps=total_steps,
        device=device,
        seed=seed,
        crossblock_mode=crossblock_mode,
        loss_cg_max_entries=loss_cg_max_entries,
        distractor_loss_weight=distractor_loss_weight,
    )
    pref = _build_gen8a_train_prefetcher(
        train_manifest,
        batch_size=4,
        device=device,
        seed=seed,
        augment=augment,
        load_siblings=use_ldist,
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

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            sc = apply_annealed_loss_scalars(criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)

            # Reset Wave 6A MLP + Wave 7A Q1 amax_rings cleanly on spatial ProgRes switches (256 -> 384 -> 512)
            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                ring_reset_events.append(_reset_gen8a_nvfp4_rings(raw_model))
            prev_img_size = int(cur_st.img_size)

            aug_p = curriculum.stage_aug_params(
                progress,
                R6_STAR_BASE_AUG,
                aug_cooldown_frac=sched.aug_cooldown_frac,
                base_empty_max_logit_weight=0.30,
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
                    temporal_stride_prob=float(aug_p["temporal_stride_prob"]),
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                )

            # G6 Guardrail: flush OKLS curvature cleanly once at 85% T=8 -> T=16 transition
            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            # Step-90% BF16 cooldown (MXFP8 + Wave 6A MLP + Wave 7A Q1 + cuDNN FP8 SDPA -> 100% BF16 + OKLS!)
            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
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
                raw_model,
                batch,
                return_aux=True,
                progress=progress,
                meta=meta,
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
                dist_m = getattr(batch, "distractor_mask", None)
                if use_ldist and dist_m is not None:
                    loss = loss + float(distractor_loss_weight) * compute_distractor_loss(
                        out["mask_logits"],
                        batch.target_masks,
                        dist_m,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        sample_weights=batch.sample_weights,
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
            skey = f"{cur_st.img_size}_T{t_cur}"
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {arm} at step {step} ({skey}): {loss_f}")
            losses.append(loss_f)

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
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean pre-eval teardown + guaranteed BF16 eval guard!
    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val (`1,883` Tracks) + Composed S2L+RZ+HMM + Native `T=16` Stress Eval ----
    dual_val_res = None
    composed_s2l_rz_res = None
    t16_eval_res = None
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
            criterion=criterion,
            averagers=averagers,
            primary_split=pri_split,
            custom_split=cust_split,
            device=device,
        )

        # Native eda7b58 training-free Composed S2L+RZ+HMM on the winning Primary & Custom tags!
        best_pri_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
        best_cust_tag = str(dual_val_res["headline"]["best_cust_raw_tag"])
        if eval_composed_s2l_rz and val_max_batches is None:
            composed_s2l_rz_res = {}
            if best_pri_tag != "live" and best_pri_tag in averagers.active_tags():
                with averagers.swap_in_tag(best_pri_tag):
                    composed_s2l_rz_res[f"primary:{best_pri_tag}"] = _evaluate_composed_s2l_rz_hmm_split(
                        raw_model, primary_val_manifest, device=device, batch_size=val_batch_size
                    )
            else:
                composed_s2l_rz_res["primary:live"] = _evaluate_composed_s2l_rz_hmm_split(
                    raw_model, primary_val_manifest, device=device, batch_size=val_batch_size
                )
            if best_cust_tag != "live" and best_cust_tag in averagers.active_tags():
                with averagers.swap_in_tag(best_cust_tag):
                    composed_s2l_rz_res[f"custom:{best_cust_tag}"] = _evaluate_composed_s2l_rz_hmm_split(
                        raw_model, custom_val_manifest, device=device, batch_size=val_batch_size
                    )
            else:
                composed_s2l_rz_res["custom:live"] = _evaluate_composed_s2l_rz_hmm_split(
                    raw_model, custom_val_manifest, device=device, batch_size=val_batch_size
                )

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
        if best_pri_tag != "live" and best_pri_tag in averagers.active_tags():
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
        eval_recompiles = int(dynamo_compile_count() - c_before_eval)
        cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache_after_eval - cache_before_eval)

    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    if n_trunk_cg != 0:
        raise RuntimeError(f"{arm}: expected 0 trunk CUDAGraph wrappers, found {n_trunk_cg}")

    wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": arm,
        "description": spec["description"],
        "preset": spec["preset"],
        "crossblock_mode": crossblock_mode,
        "distractor_loss_weight": float(distractor_loss_weight),
        "layer_pattern": spec["layer_pattern"],
        "curriculum": GEN8A_CURRICULUM_NAME,
        "schedule": GEN8A_SCHEDULE_NAME,
        "use_rmsnorm2d_stem_decoder": False,
        "use_trunk_cudagraph": False,
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
        "norm_counts": stack["norm_counts"],
        "s14_info": stack["s14_info"],
        "compliance": stack["compliance"],
        "fp8_info": stack["fp8_info"],
        "opt_hyperparams": stack["opt_hyperparams"],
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
        "calib_ms": ({f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms else None),
        "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
        "stage_steps": stage_seen_steps,
        "stage_steady_recompiles": stage_steady_recompiles,
        "stage_median_ms": {
            k: round(statistics.median(v), 3) if v else 0.0 for k, v in stage_step_ms.items()
        },
        "all_finite": True,
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last10_mean": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5) if losses else None,
        "tiny_object_JF": _extract_tiny_object_summary(dual_val_res),
        "dual_val": dual_val_res,
        "composed_s2l_rz_hmm": composed_s2l_rz_res,
        "long_horizon_t16_eval": t16_eval_res,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track 2 Gen 8A Frontier: L=12 D=1536 Readiness & Iso-Time Showdown")
    ap.add_argument("--arm", type=str, required=True, help="l8 | l12 | all (dry-run/smoke only for 'all')")
    ap.add_argument("--crossblock-mode", type=str, default="l2", choices=["l2", "q1"])
    ap.add_argument("--distractor-loss-weight", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch-size", type=int, default=16)
    ap.add_argument("--t16-val-batch-size", type=int, default=8)
    ap.add_argument("--val-max-batches", type=int, default=None)
    ap.add_argument("--no-composed-s2l-rz", action="store_true")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    arm_arg = str(args.arm).strip().lower()
    cb_mode: Literal["l2", "q1"] = "q1" if str(args.crossblock_mode) == "q1" else "l2"
    if arm_arg == "all":
        if not (args.dry_run or args.smoke):
            raise ValueError(
                "Strictly 1 arm per gpu_lock.sh hold for full 180s iso-time runs (pass --arm l8 or --arm l12)!"
            )
        if args.dry_run:
            rep: Any = run_gen8a_readiness_audit("all")
        else:
            rep = {
                a: run_gen8a_gpu_smoke(a, crossblock_mode=cb_mode)
                for a in (G8A_L8_NAME, G8A_L12_NAME)
            }
    else:
        arm = resolve_gen8a_arm_name(arm_arg)
        if args.dry_run:
            rep = run_gen8a_readiness_audit(arm)
        elif args.smoke:
            rep = run_gen8a_gpu_smoke(arm, crossblock_mode=cb_mode)
        else:
            rep = run_gen8a_iso_time(
                arm,
                steps=args.steps,
                budget_s=(None if args.steps is not None else args.budget_s),
                seed=int(args.seed),
                crossblock_mode=cb_mode,
                distractor_loss_weight=float(args.distractor_loss_weight),
                eval_composed_s2l_rz=(not bool(args.no_composed_s2l_rz)),
                val_batch_size=int(args.val_batch_size),
                t16_val_batch_size=int(args.t16_val_batch_size),
                val_max_batches=args.val_max_batches,
                skip_val=bool(args.skip_val),
            )
    txt = json.dumps(_to_jsonable(rep), indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n")
    print(txt)
    return 0


__all__ = [
    "G8A_L8_NAME",
    "G8A_L12_NAME",
    "GEN8A_ARM_SPECS",
    "GEN8A_CURRICULUM_NAME",
    "GEN8A_SCHEDULE_NAME",
    "build_gen8a_s14_stack",
    "resolve_gen8a_arm_name",
    "run_gen8a_gpu_smoke",
    "run_gen8a_iso_time",
    "run_gen8a_readiness_audit",
]


if __name__ == "__main__":
    raise SystemExit(main())
