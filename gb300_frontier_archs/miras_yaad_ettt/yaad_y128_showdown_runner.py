#!/usr/bin/env python3
"""Track 2 Wave 4B: Gen 8 Persistent-SRAM Triton `Y-128` Dual-Val + `T=16` Iso-Time Showdown Runner (`#374`).

Evaluates two DDP-native (`0` `YaadCUDAGraph`, `0` `TrunkCUDAGraph`) Gen 8 `Y-128` flagship arms on
`180s` iso-time Dual-Val (`1,883` tracks) + `598`-clip native `T=16` Long-Horizon Stress Eval:

  1. **`yaad_arm8_y128_2h2y4a_s13_nvfp4_t16`** (`build_corryaad_y128_2h2y4a`, `H-Y-A-A-H-Y-A-A`,
     `398.19M`, `48/48` Tier-1, `1.000000x` ZeRO-1 — direct 1:1 `ult5` swap `2G -> 2Y-128`!)
  2. **`yaad_arm9_y128_2h2g2y2a_s13_nvfp4_t16`** (`build_corryaad_y128_2h2g2y2a`, `H-G-Y-A-H-G-Y-A`,
     `398.40M`, `48/48` Tier-1, `1.000000x` ZeRO-1 — Gen 8 quad-mixer uniting Hyena + GDN2-W6 + Y-128 + FA3D!)

Full Stacked Architecture (`S13` + Wave 6A `NVFP4[0..6]` + `FusedAsymKV(min_hw=24)` + `cuDNN 9.26` FP8 SDPA):
  - **DDP-Native Persistent-SRAM Triton `Y-128`** (`46e27e9`, `8+8` heads, `d_h=128`, `0` `YaadCUDAGraph`,
    `0` spills, `SMEM <= 72 KiB`, `0.0` determinism, `5.23x` lower saved VRAM);
  - **`S13` Pure Lossless (`17/17` original `nn.GroupNorm` intact, `0` `RMSNorm2D`):**
    `fused_gn_gelu` + `stem_decoder_wave5` + `hyena_wave3` + `hyena_q3_wave7` + `gdn2_fast` + `gdn2_core_wave6`
    + `corr_hyena_fast` + `mfbank_corr_q2_wave7` (`compile_corr_in=True`) + `channels_last_1x1`
    + `unified_aux_conv_normuon` + `dual_stream_cg_opt` + `opt_wave2` + `opt_wave3_syrk_ns`
    + `opt_wave4_okls_tma_syrk` + `fused_zclip` + `vos_loss_wave3(max_graph_entries=4)` + `regional_compile`;
  - **Blackwell Precision Stack:** `48/48` MXFP8 + **Wave 6A `nvfp4_fused_relu2`** (`FP32 dw`, `min_m=10000`,
    RHT+SR, 4-step GPU `amax_ring`, `2.50x` `T=16 <-> T=8` headroom, ProgRes ring reset, unified SR seed,
    blocks `[0..6]` skipping block `7`) + `FusedAsymKV(min_hw=24)` + native `cuDNN 9.26` FP8 SDPA
    (`T=8 (8200,2824)` & `T=16 (16392,4872)`) + Step-90% BF16 Cooldown (`0` recompiles!);
  - **Curriculum & Averaging:** `r7_4stage_15_25_45_15_fwd_interleave50` + `cos_wsd_30_d2z` + `R7-3A`
    smooth visibility TF + `paired` EMA/SWA (apples-to-apples vs `ult5` & `yaad_arm1..7`).

Zero checkpoints saved on `/home` (all transient scratch strictly under `/dev/shm/gb300_tmp`).

Examples:
    # 1. Zero-GPU dry-run audit for both arms:
    "$GB300_PYTHON" gb300_frontier_archs/miras_yaad_ettt/yaad_y128_showdown_runner.py --arm all --dry-run

    # 2. Fast GPU smoke (~25s under gpu_lock.sh) exercising 256/384/512 T=8<->T=16 + CD + eval:
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/miras_yaad_ettt/yaad_y128_showdown_runner.py --arm arm8 --smoke

    # 3. Full 180s iso-time Dual-Val + T=16 Stress Eval run (strictly 1 arm per gpu_lock.sh hold, AFTER @bug-hunter!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/miras_yaad_ettt/yaad_y128_showdown_runner.py \
      --arm arm8 --budget-s 180 --seed 42 \
      --out gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm8_y128_2h2y4a_s13_nvfp4_t16.json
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

from gb300_speedup_lab.compile_stem.arch_speedups import patch_asymkv_fa3d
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
    patch_fa3d_cudnn_fp8,
    set_cudnn_fp8_attn_enabled,
)
from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
    Wave6FusedAsymKVNorm2NVFP4HybridBlock,
    Wave6FusedNorm2NVFP4HybridBlock,
    Wave6NVFP4ReLU2MLP,
    patch_nvfp4_fused_relu2_wave6,
    reset_nvfp4_amax_rings,
    seed_nvfp4_sr_rank,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import patch_trunk_fused_nvfp4_rmsnorm
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import patch_gdn2_core_wave6
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3, patch_vos_loss_v2_wave3
from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7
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
from gb300_frontier_archs.miras_yaad_ettt.model import convert_corryaad_trunk_to_fp8
from gb300_frontier_archs.miras_yaad_ettt.yaad_ettt_memory import audit_yaad_param_routing
from gb300_frontier_archs.miras_yaad_ettt.yaad_triton_y128 import (
    YaadETTTMemoryBlockY128,
    build_corryaad_y128_2h2g2y2a,
    build_corryaad_y128_2h2y4a,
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
    R6_STAR_BASE_AUG,
    audit_model_compliance,
    inspect_optimizer_hyperparams,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    DualAveragerTracker,
    SCHEDULE_PRESETS,
    compute_lr_scale,
)

YAAD_ARM8_NAME = "yaad_arm8_y128_2h2y4a_s13_nvfp4_t16"
YAAD_ARM9_NAME = "yaad_arm9_y128_2h2g2y2a_s13_nvfp4_t16"

Y128_ARM_SPECS: dict[str, dict[str, Any]] = {
    YAAD_ARM8_NAME: {
        "short": "arm8",
        "model_name": "corryaad_y128_2h2y4a_2048_l8",
        "builder": build_corryaad_y128_2h2y4a,
        "layer_pattern": ["H", "Y", "A", "A", "H", "Y", "A", "A"],
        "expected_a_blocks": 4,
        "expected_g_blocks": 0,
        "expected_y_blocks": 2,
        "expected_h_blocks": 2,
        "expected_asymkv_nvfp4_blocks": 3,  # blocks[2, 3, 6]; block[7] is MXFP8!
        "expected_norm2_nvfp4_blocks": 2,   # blocks[0, 4] ('H')
        "description": (
            "Track 2 Wave 4B Gen 8 DDP-native Y-128 (2H:2Y:4A, 8+8 heads d_h=128, ZERO YaadCUDAGraph!) "
            "+ S13 lossless (fused_gn_gelu + stem_decoder_wave5 + hyena_wave3 + hyena_q3_wave7 "
            "+ mfbank_corr_q2_wave7 + opt_wave3_syrk_ns + opt_wave4_okls_tma_syrk + regional_compile) "
            "+ Wave 6A nvfp4_fused_relu2[0..6] (FP32 dw, min_m=10k, RHT+SR, 4-step amax_ring, 2.50x headroom) "
            "+ FusedAsymKV(min_hw=24) + 4x cuDNN 9.26 FP8 SDPA + Step-90% BF16 CD + fwd_interleave50 + R7-3A vis TF"
        ),
    },
    YAAD_ARM9_NAME: {
        "short": "arm9",
        "model_name": "corryaad_y128_2h2g2y2a_2048_l8",
        "builder": build_corryaad_y128_2h2g2y2a,
        "layer_pattern": ["H", "G", "Y", "A", "H", "G", "Y", "A"],
        "expected_a_blocks": 2,
        "expected_g_blocks": 2,
        "expected_y_blocks": 2,
        "expected_h_blocks": 2,
        "expected_asymkv_nvfp4_blocks": 1,  # block[3]; block[7] is MXFP8!
        "expected_norm2_nvfp4_blocks": 4,   # blocks[0, 4] ('H') + blocks[1, 5] ('G')
        "description": (
            "Track 2 Wave 4B Gen 8 DDP-native Quad-Mixer Y-128 (2H:2G:2Y:2A, 8+8 heads d_h=128, ZERO YaadCUDAGraph!) "
            "+ S13 lossless (fused_gn_gelu + stem_decoder_wave5 + gdn2_core_wave6 + hyena_wave3 + hyena_q3_wave7 "
            "+ mfbank_corr_q2_wave7 + opt_wave3_syrk_ns + opt_wave4_okls_tma_syrk + regional_compile) "
            "+ Wave 6A nvfp4_fused_relu2[0..6] (FP32 dw, min_m=10k, RHT+SR, 4-step amax_ring, 2.50x headroom) "
            "+ FusedAsymKV(min_hw=24) + 2x cuDNN 9.26 FP8 SDPA + Step-90% BF16 CD + fwd_interleave50 + R7-3A vis TF"
        ),
    },
}

Y128_ARM_ALIASES: dict[str, str] = {
    "arm8": YAAD_ARM8_NAME,
    "yaad_arm8": YAAD_ARM8_NAME,
    "2h2y4a": YAAD_ARM8_NAME,
    YAAD_ARM8_NAME: YAAD_ARM8_NAME,
    "arm9": YAAD_ARM9_NAME,
    "yaad_arm9": YAAD_ARM9_NAME,
    "2h2g2y2a": YAAD_ARM9_NAME,
    YAAD_ARM9_NAME: YAAD_ARM9_NAME,
}

Y128_CURRICULUM_NAME = "r7_4stage_15_25_45_15_fwd_interleave50"
Y128_SCHEDULE_NAME = "cos_wsd_30_d2z"
Y128_VIS_TF_FRAC = 0.25
Y128_VIS_TF_ALPHA_MAX = 0.70
Y128_NVFP4_MIN_M = 10000
Y128_ASYMKV_MIN_HW = 24
DEFAULT_Y128_TMP_ROOT = "/dev/shm/gb300_tmp/yaad_y128_showdown"


def resolve_y128_arm_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in Y128_ARM_ALIASES:
        raise ValueError(f"Unknown Y-128 arm {name!r}; expected one of {sorted(Y128_ARM_ALIASES)}")
    return Y128_ARM_ALIASES[key]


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
    """Verify ZERO `YaadCUDAGraph` / `TrunkCUDAGraph` wrappers are attached (100% DDP-native)."""
    cnt = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if "CUDAGraph" in cls_name and "VOSLoss" not in cls_name:
            cnt += 1
        if hasattr(mod, "_yaad_cg_state") or hasattr(mod, "_trunk_cg_state"):
            cnt += 1
    return cnt


def _apply_s13_nvfp4_model_patches(
    raw_model: nn.Module,
    *,
    arm_name: str,
    fp8_enabled: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply canonical `S13 + Wave 6A NVFP4[0..6] + FusedAsymKV(min_hw=24) + cuDNN FP8 SDPA` to `raw_model`."""
    from second_opt.vos.fp8_linear import FP8Config

    spec = Y128_ARM_SPECS[arm_name]
    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})

    # 1. Pre-FP8 lossless stem/decoder (17/17 original GroupNorm intact, 0 RMSNorm2D!) + AsymKV arch
    asym_arch_rep = patch_asymkv_fa3d(raw_model, pool_mode="avg")
    gn_gelu_rep = patch_fused_groupnorm_stem_decoder(raw_model)
    stem_w5_rep = patch_stem_decoder_lossless_wave5(raw_model, apply_fused_gn_gelu=False)
    norm_counts = _count_norm_types(raw_model)
    if norm_counts["groupnorm_count"] != 17 or norm_counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(f"GroupNorm-intact guardrail violated on {arm_name}: {norm_counts}")

    # 2. 48/48 MXFP8 + Wave 6A NVFP4[0..6] (FP32 dw, 4-step amax_ring, 2.50x headroom) + FusedAsymKV + cuDNN FP8 SDPA
    fp8_info = {"converted": 0, "skipped": 0, "yaad_converted": 0}
    if fp8_enabled:
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=int(getattr(raw_model.config, "min_matrix_dim", 512)),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        fp8_info = convert_corryaad_trunk_to_fp8(raw_model, fp8_cfg)
        if fp8_info["converted"] != 48 or fp8_info["yaad_converted"] != 8:
            raise RuntimeError(f"Expected 48/48 MXFP8 (8 Yaad) on {arm_name}, got {fp8_info}")

    fused_relu2_info = patch_vos_mlp_fused_relu2(raw_model)
    nvfp4_info = patch_vos_mlp_nvfp4(
        raw_model,
        skip_last_n_blocks=1,
        use_rht=True,
        use_bwd_sr=True,
        min_m=Y128_NVFP4_MIN_M,
        min_dim=512,
    )
    rmsnorm_mxfp8_info = patch_trunk_fused_rmsnorm_mxfp8(raw_model, fuse_norm2=True)
    nvfp4_norm2_info = patch_trunk_fused_nvfp4_rmsnorm(raw_model, fuse_norm2=True)
    fa3d_prep_info = patch_fa3d_fused_prep(raw_model, prefer_bhld=False)
    asym_fused_info = patch_asymkv_fused_mxfp8(
        raw_model,
        min_hw=Y128_ASYMKV_MIN_HW,
        pool_mode="avg",
        prefer_bhld=False,
        convert_plain_fa3d=True,
        fuse_norm2=True,
    )
    nvfp4_w6_info = patch_nvfp4_fused_relu2_wave6(
        raw_model,
        use_delayed_amax=True,
        fuse_norm2=True,
    )
    seed_nvfp4_sr_rank(0, int(seed))
    fp8_sdpa_info = patch_fa3d_cudnn_fp8(
        raw_model,
        static_train_ls=STATIC_TRAIN_LS,
        static_kv_ls=eff_kv_ls,
    )

    # 3. Post-FP8 S13 mixer & correlation drop-ins (GDN2 Wave 6 + Hyena Wave 3 + Q3 Wave 7 + Q2 MFBank/Corr)
    gdn2_fast_n = int(patch_gdn2_fast(raw_model))
    gdn2_w6_rep = patch_gdn2_core_wave6(raw_model)
    corr_hyena_info = patch_corr_hyena_fast(raw_model)
    q2_rep = patch_mfbank_corr_q2_wave7(raw_model, compile_corr_in=False, compile_mid_corr=False)
    hyena_w3_n = int(patch_hyena_wave3(raw_model))
    hyena_q3_rep = patch_hyena_q3_wave7(raw_model)

    # Strict architectural counts verification
    n_y128 = sum(1 for m in raw_model.modules() if isinstance(m, YaadETTTMemoryBlockY128))
    n_w6_mlp = sum(1 for m in raw_model.modules() if isinstance(m, Wave6NVFP4ReLU2MLP))
    n_w6_asym_blk = sum(1 for m in raw_model.modules() if isinstance(m, Wave6FusedAsymKVNorm2NVFP4HybridBlock))
    n_w6_norm2_blk = sum(
        1
        for m in raw_model.modules()
        if isinstance(m, Wave6FusedNorm2NVFP4HybridBlock) and not isinstance(m, Wave6FusedAsymKVNorm2NVFP4HybridBlock)
    )
    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)

    if n_y128 != spec["expected_y_blocks"]:
        raise RuntimeError(f"{arm_name}: expected {spec['expected_y_blocks']} Y-128 mixers, got {n_y128}")
    if n_w6_mlp != 7:
        raise RuntimeError(f"{arm_name}: expected 7 Wave6NVFP4ReLU2MLP (blocks[0..6]), got {n_w6_mlp}")
    if n_w6_asym_blk != spec["expected_asymkv_nvfp4_blocks"]:
        raise RuntimeError(
            f"{arm_name}: expected {spec['expected_asymkv_nvfp4_blocks']} Wave6FusedAsymKVNorm2NVFP4HybridBlock, got {n_w6_asym_blk}"
        )
    if n_w6_norm2_blk != spec["expected_norm2_nvfp4_blocks"]:
        raise RuntimeError(
            f"{arm_name}: expected {spec['expected_norm2_nvfp4_blocks']} Wave6FusedNorm2NVFP4HybridBlock, got {n_w6_norm2_blk}"
        )
    if gdn2_w6_rep.patched_gdn2_modules != spec["expected_g_blocks"]:
        raise RuntimeError(
            f"{arm_name}: expected {spec['expected_g_blocks']} gdn2_core_wave6 blocks, got {gdn2_w6_rep.patched_gdn2_modules}"
        )
    if hyena_q3_rep.patched_modules != spec["expected_h_blocks"]:
        raise RuntimeError(
            f"{arm_name}: expected {spec['expected_h_blocks']} hyena_q3_wave7 blocks, got {hyena_q3_rep.patched_modules}"
        )
    if n_trunk_cg != 0:
        raise RuntimeError(f"{arm_name}: expected 0 trunk/Yaad CUDAGraph wrappers (DDP-native!), got {n_trunk_cg}")

    return {
        "norm_counts": norm_counts,
        "fp8_info": fp8_info,
        "asymkv_arch_replaced": int(asym_arch_rep),
        "fused_gn_gelu": asdict(gn_gelu_rep),
        "stem_decoder_wave5": asdict(stem_w5_rep),
        "fused_relu2_mxfp8": dict(fused_relu2_info),
        "nvfp4_mlp": dict(nvfp4_info),
        "fused_rmsnorm_qkv_mxfp8": dict(rmsnorm_mxfp8_info),
        "nvfp4_norm2_upgrade": dict(nvfp4_norm2_info),
        "fa3d_fused_prep": dict(fa3d_prep_info),
        "asymkv_fused_mxfp8": dict(asym_fused_info),
        "nvfp4_fused_relu2_wave6": dict(nvfp4_w6_info),
        "wave6_nvfp4_mlp_count": int(n_w6_mlp),
        "wave6_asymkv_nvfp4_block_count": int(n_w6_asym_blk),
        "wave6_norm2_nvfp4_block_count": int(n_w6_norm2_blk),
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
        "y128_triton_mixers": int(n_y128),
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
    }


def _cleanup_y128_runtime(criterion: Any | None = None, *, clear_fp8_sdpa: bool = True) -> None:
    if criterion is not None and hasattr(criterion, "clear_graphs") and callable(criterion.clear_graphs):
        criterion.clear_graphs()
    if clear_fp8_sdpa:
        clear_cudnn_fp8_sdpa_cache()


def build_yaad_y128_stack(
    arm_name: str,
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    loss_cg_max_entries: int = 4,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build complete DDP-native `Y-128` + `S13` + Wave 6A `NVFP4[0..6]` + `FusedAsymKV` + `cuDNN FP8` stack."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm = resolve_y128_arm_name(arm_name)
    spec = Y128_ARM_SPECS[arm]
    dev = torch.device(device)

    curriculum: HorizonCurriculum = HORIZON_PRESETS[Y128_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[Y128_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build Gen 8 Y-128 flagship model on target device
    builder = spec["builder"]
    raw_model = builder(
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    # 2. Apply S13 + Wave 6A NVFP4[0..6] + FusedAsymKV(min_hw=24) + cuDNN FP8 SDPA model patches
    patch_info = _apply_s13_nvfp4_model_patches(
        raw_model, arm_name=arm, fp8_enabled=bool(fp8_enabled), seed=int(seed)
    )

    # 3. Partition + Compliance Audit + ShardingPlan + channels_last
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if compliance["n_tier1_matrices"] != 48 or abs(compliance["zero1_8gpu_imbalance"] - 1.0) > 1e-6:
        raise RuntimeError(f"Compliance guardrail violated on {arm}: {compliance}")
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 4. Locked R6* / yaad_arm7 `hyb_norokls_normuon_v3` + strict Yaad routing audit (0 WD/cautious/Muon leaks!)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": 1.05e-3,
        "mlp_wd": 0.043,
        "mlp_ns_precond": "aol",
        "aux_conv_lr": 1.0e-3,
        "aux_conv_wd": 0.03,
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 0.5,
        "nesterov_alpha": 0.10,
        "sketch_seed": int(seed),
    }
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.00135,
        weight_decay=0.008,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    yaad_routing = audit_yaad_param_routing(optimizer, raw_model)
    if not (
        yaad_routing["all_inner_wd_zero"]
        and yaad_routing["all_inner_cautious_false"]
        and yaad_routing["zero_muon_leaks"]
    ):
        raise RuntimeError(f"Yaad optimizer routing violation on {arm}: {yaad_routing}")
    opt_hyperparams = inspect_optimizer_hyperparams(optimizer)

    # 5. Full S13 Optimizer Acceleration (`unified_aux_conv + M3 dual-stream + OptW2 + OptW3 + OptW4 + FusedZClip`)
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

    # 6. Locked R6* VOSLoss v2 + vos_loss_wave3 (hist_exact, max_graph_entries=4 for 256/384/512-T8/512-T16)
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
    )
    criterion.set_ohem_top_frac(0.35)
    criterion = patch_vos_loss_v2_wave3(
        criterion,
        lovasz_mode="hist_exact",
        use_cudagraph=(dev.type == "cuda"),
        max_graph_entries=max(1, int(loss_cg_max_entries)),
        device=dev,
    )

    # 7. Locked `paired` EMA/SWA tracker (exact apples-to-apples vs ult5 & yaad_arm1..7!)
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

    # 8. Strictly LAST: Regional Compile + Q2 corr_in compile (ZERO YaadCUDAGraph, ZERO TrunkCUDAGraph!)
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
        "model_name": spec["model_name"],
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
        "yaad_routing": yaad_routing,
        "opt_hyperparams": opt_hyperparams,
        "s13_nvfp4_info": patch_info,
    }


def run_yaad_y128_dry_run_audit(
    arm_name: str,
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """$0.00 / zero-GPU audit on `meta` device verifying GroupNorm, S13, Wave 6A NVFP4, routing, & 0 eval leaks."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm = resolve_y128_arm_name(arm_name)
    spec = Y128_ARM_SPECS[arm]
    curr: HorizonCurriculum = HORIZON_PRESETS[Y128_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[Y128_SCHEDULE_NAME]
    curr.validate_with_schedule(sched)
    geom = curr.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})
    asymkv_t_geom = []
    for st in curr.stages:
        hw = st.img_size // 16
        l_q = int(st.t_len) * (hw * hw) + 8
        m_q = int(st.mbs) * l_q
        l_kv = ((hw * hw) + (int(st.t_len) - 1) * ((hw // 2) * (hw // 2)) + 8) if hw >= Y128_ASYMKV_MIN_HW else l_q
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
        m = spec["builder"](t_len=8, img_size=512, hyena_backend="pytorch")
        patch_info = _apply_s13_nvfp4_model_patches(m, arm_name=arm, fp8_enabled=True, seed=42)
        part = partition_vos_model(m)
        comp = audit_model_compliance(m, part)
        sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
        opt = create_vos_optimizer(
            name="hyb_norokls_normuon_v3",
            partition=part,
            sharding=sharding,
            lr=0.03,
            aux_lr=0.00135,
            weight_decay=0.008,
            embed_weight_decay=0.0,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs={
                "mlp_lr": 1.05e-3,
                "mlp_wd": 0.043,
                "mlp_ns_precond": "aol",
                "aux_conv_lr": 1.0e-3,
                "aux_conv_wd": 0.03,
                "aux_conv_ns_precond": "aol",
                "aux_corr_lr_scale": 0.5,
                "nesterov_alpha": 0.10,
                "sketch_seed": 42,
            },
        )
        routing = audit_yaad_param_routing(opt, m)

    if not (routing["all_inner_wd_zero"] and routing["all_inner_cautious_false"] and routing["zero_muon_leaks"]):
        raise RuntimeError(f"Dry-run routing violation on {arm}: {routing}")
    if comp["n_tier1_matrices"] != 48 or abs(comp["zero1_8gpu_imbalance"] - 1.0) > 1e-6:
        raise RuntimeError(f"Dry-run compliance violation on {arm}: {comp}")

    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )
    return {
        "arm": arm,
        "model_name": spec["model_name"],
        "layer_pattern": spec["layer_pattern"],
        "curriculum": Y128_CURRICULUM_NAME,
        "schedule": Y128_SCHEDULE_NAME,
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "train_clips": int(leak_report.get("train_clips", 0)),
        "norm_counts": patch_info["norm_counts"],
        "compliance": comp,
        "yaad_routing": routing,
        "s13_nvfp4_info": patch_info,
        "horizon_geometry": geom,
        "asymkv_t_geometry": asymkv_t_geom,
    }


def run_yaad_y128_gpu_smoke(
    arm_name: str,
    *,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """~15s GB300 smoke proving `256^2 -> 384^2 -> 512^2 T=8 <-> T=16` + BF16 CD + eval (`0` recompiles, `0` YaadCG!)."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    arm = resolve_y128_arm_name(arm_name)
    dev = torch.device(device)
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_yaad_y128_stack(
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

    def _synth(sz: int, t_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fr = torch.randn(4, t_len, 3, sz, sz, device=dev, dtype=torch.bfloat16)
        pm = torch.zeros(4, 1, sz, sz, device=dev, dtype=torch.bfloat16)
        pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
        tm = pm.unsqueeze(1).expand(4, t_len, 1, sz, sz).contiguous()
        vf = torch.ones(4, t_len, device=dev, dtype=torch.bool)
        sw = torch.ones(4, device=dev, dtype=torch.float32)
        return fr, pm, tm, vf, sw

    all_finite = True

    def _one_step(fr: torch.Tensor, pm: torch.Tensor, tm: torch.Tensor, vf: torch.Tensor, sw: torch.Tensor) -> float:
        nonlocal all_finite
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
    prev_sz: int | None = None
    for sz, t_len in ((256, 8), (384, 8), (512, 8), (512, 16)):
        if prev_sz is not None and sz != prev_sz:
            reset_nvfp4_amax_rings(raw_model)
        prev_sz = sz
        b_in = _synth(sz, t_len)
        ts = [_one_step(*b_in) for _ in range(7)]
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

    # Step-90% BF16 cooldown (MXFP8 + Wave 6A NVFP4[0..6] + cuDNN FP8 SDPA -> 100% BF16 + OKLS refresh!)
    c_before_cd = dynamo_compile_count()
    cooldown_info = set_cooldown_bf16(raw_model, enabled=False, optimizer=opt, flush_okls=True)
    _one_step(*b8)
    _one_step(*b16)
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

    # Eval eager guard check on BOTH T=8 & T=16 (0 eval recompiles, 0 cache delta!)
    set_cudnn_fp8_attn_enabled(raw_model, False)
    _cleanup_y128_runtime(crit, clear_fp8_sdpa=True)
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

    s13_nvfp4_info = stack["s13_nvfp4_info"]
    del stack, model, raw_model, crit, opt, zclip, b8, b16, o8, o16
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": arm,
        "all_finite": bool(all_finite),
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
        "s13_nvfp4_info": s13_nvfp4_info,
        "stage_median_ms": stage_ms,
        "peak_vram_gib": peak_vram_gib,
        "interleave_recompiles": interleave_recompiles,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
        "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "eval_shapes_ok": bool(eval_shapes_ok),
    }


def run_yaad_y128_iso_time(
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
    """Execute one DDP-native Gen 8 `Y-128` arm on `180s` iso-time Dual-Val + native `T=16` Stress Eval."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")

    arm = resolve_y128_arm_name(arm_name)
    spec = Y128_ARM_SPECS[arm]
    curriculum: HorizonCurriculum = HORIZON_PRESETS[Y128_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[Y128_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )

    eff_tmp = tmp_dir if tmp_dir is not None else f"{DEFAULT_Y128_TMP_ROOT}/{spec['short']}"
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
        probe = build_yaad_y128_stack(
            arm,
            total_steps=100,
            device=device,
            seed=seed,
            loss_cg_max_entries=loss_cg_max_entries,
        )
        pref_p = _build_train_prefetcher(
            train_manifest, batch_size=4, device=device, seed=seed + 777, augment=augment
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
                        yaad_vis_tf_frac=Y128_VIS_TF_FRAC,
                        yaad_vis_tf_alpha_max=Y128_VIS_TF_ALPHA_MAX,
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
                        reset_nvfp4_amax_rings(probe["raw_model"])
                    prev_calib_sz = int(st.img_size)
                    calib_ms[key] = _bench_stage_once(st, force_synth=bool(st.use_synth_t16))
        finally:
            pref_p.close()
            _cleanup_y128_runtime(probe["criterion"], clear_fp8_sdpa=True)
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

    stack = build_yaad_y128_stack(
        arm,
        total_steps=total_steps,
        device=device,
        seed=seed,
        loss_cg_max_entries=loss_cg_max_entries,
    )
    pref = _build_train_prefetcher(
        train_manifest, batch_size=4, device=device, seed=seed, augment=augment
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
    nvfp4_ring_resets = 0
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

            # Reset Wave 6A 4-step NVFP4 amax_ring cleanly on ProgRes resolution transitions (256 -> 384 -> 512)
            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                reset_nvfp4_amax_rings(raw_model)
                nvfp4_ring_resets += 1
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

            # Step-90% BF16 cooldown (MXFP8 + Wave 6A NVFP4[0..6] + cuDNN FP8 SDPA -> 100% BF16 + OKLS refresh!)
            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = set_cooldown_bf16(
                    raw_model, enabled=False, optimizer=optimizer, flush_okls=True
                )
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
                yaad_vis_tf_frac=Y128_VIS_TF_FRAC,
                yaad_vis_tf_alpha_max=Y128_VIS_TF_ALPHA_MAX,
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
    _cleanup_y128_runtime(criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val (`1,883` Tracks) + Native `T=16` Stress Eval (`598` Clips) ----
    dual_val_res = None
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
        best_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
        if best_tag != "live" and best_tag in averagers.active_tags():
            with averagers.swap_in_tag(best_tag) as swapped:
                if swapped:
                    t16_eval_res[best_tag] = evaluate_long_horizon_t16(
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
        raise RuntimeError(f"{arm}: expected 0 trunk/Yaad CUDAGraph wrappers, found {n_trunk_cg}")

    wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": arm,
        "description": spec["description"],
        "model_name": spec["model_name"],
        "layer_pattern": spec["layer_pattern"],
        "curriculum": Y128_CURRICULUM_NAME,
        "schedule": Y128_SCHEDULE_NAME,
        "use_rmsnorm2d_stem_decoder": False,
        "use_yaad_cudagraph": False,
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
        "norm_counts": stack["norm_counts"],
        "s13_nvfp4_info": stack["s13_nvfp4_info"],
        "compliance": stack["compliance"],
        "fp8_info": stack["fp8_info"],
        "yaad_routing": stack["yaad_routing"],
        "opt_hyperparams": stack["opt_hyperparams"],
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "total_steps": int(total_steps),
        "budget_s": budget_s,
        "seed": int(seed),
        "train_s": round(train_s, 3),
        "wall_s": round(wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "horizon_switches": int(horizon_switches),
        "nvfp4_ring_resets": int(nvfp4_ring_resets),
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
        "long_horizon_t16_eval": t16_eval_res,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track 2 Wave 4B: Gen 8 Y-128 Dual-Val + T=16 Iso-Time Showdown Runner")
    ap.add_argument("--arm", type=str, required=True, help="arm8 | arm9 | all (dry-run/smoke only for 'all')")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch-size", type=int, default=16)
    ap.add_argument("--t16-val-batch-size", type=int, default=8)
    ap.add_argument("--val-max-batches", type=int, default=None)
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    arm_arg = str(args.arm).strip().lower()
    if arm_arg == "all":
        if not (args.dry_run or args.smoke):
            raise ValueError("Strictly 1 arm per gpu_lock.sh hold for full 180s iso-time runs (pass --arm arm8 or --arm arm9)!")
        arms = [YAAD_ARM8_NAME, YAAD_ARM9_NAME]
        rep: Any = {
            a: (run_yaad_y128_dry_run_audit(a) if args.dry_run else run_yaad_y128_gpu_smoke(a))
            for a in arms
        }
    else:
        arm = resolve_y128_arm_name(arm_arg)
        if args.dry_run:
            rep = run_yaad_y128_dry_run_audit(arm)
        elif args.smoke:
            rep = run_yaad_y128_gpu_smoke(arm)
        else:
            rep = run_yaad_y128_iso_time(
                arm,
                steps=args.steps,
                budget_s=(None if args.steps is not None else args.budget_s),
                seed=int(args.seed),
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
    "YAAD_ARM8_NAME",
    "YAAD_ARM9_NAME",
    "Y128_ARM_SPECS",
    "Y128_CURRICULUM_NAME",
    "Y128_SCHEDULE_NAME",
    "build_yaad_y128_stack",
    "resolve_y128_arm_name",
    "run_yaad_y128_dry_run_audit",
    "run_yaad_y128_gpu_smoke",
    "run_yaad_y128_iso_time",
]


if __name__ == "__main__":
    raise SystemExit(main())
