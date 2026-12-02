"""1-Call `walnut` Drop-In Speedup Integration & Full `train_vos.py` Lifecycle Verification.

Provides production-ready drop-in integration for the verified GB300 / B300 Gen-7, Gen-8B, & Gen-9 Track-1+2 stacks
— including **Gen 9B `S18 + Opt Wave-6`, `S17 Pure-Lossless`, & `S16` 1-Line Presets (`f05faa1` + `2a665dc` + `5f39943` + `48ef101` + live `1716a62`)**:
  * `s18_pure_gen9_ddp` (**#1 `8× B300` DDP-Native Gen 9B Pure-Lossless `S17 + S18 + Opt Wave-6` Production Flagship**,
    `2a665dc` + `f05faa1`, `0` Trunk/Loss CG, `0` `HOLD` Gluon): full `s17_pure_gen9_ddp` + `s18_corr_loss_640_fast`
    (`-3.48 ms` PS4x / `-2.45 ms` 2-Tap @ `640²`, `0` spills / `SMEM <= 97 KiB`) + `opt_wave6_fused_step`
    (`-4.15 ms` `1× GB300` / `-0.56..0.90 ms` `opt+ema` & `-3.81 ms` full `8× B300`, `0` spills / `SMEM <= 48.05 KiB`),
  * `s18_pure_lossless_ddp` (**#1 `8× B300` DDP-Native Pure Lossless Gen 9B**, `0` NVFP4, `0` FP8 SDPA, `0` Gluon, `0` CG):
    full `s17_pure_lossless_ddp` + `s18_corr_loss_640_fast` + `opt_wave6_fused_step` (`100%` orig `nn.GroupNorm`),
  * `s18_pure_gen9_q1v2_cg` (**#1 `1× GB300` Solo/CG Gen 9B `Q1-v2 Hybrid skipA` Flagship**, `0` Gluon):
    full `s17_pure_gen9_q1v2_cg` + `s18_corr_loss_640_fast` + `opt_wave6_fused_step`,
  * `s17_pure_gen9_ddp` (`8× B300` DDP-Native Gen 9B Pure-Lossless-S17, `5f39943` + `48ef101`,
    `0` Trunk/Loss CG, `0` broken Gluon `4c32638`): full `s16_gen9_full_ddp` + `s17_stem_gdn2_640_fast` (`174/174` kernels
    `0` spills / `SMEM <= 48 KiB`, `100%` original `nn.GroupNorm`, `0.0` bitwise determinism) -> Preset `#90`
    **`129.38 ms` `512²` (FIRST SUB-`130 ms` `0`-CG!) / `173.89 ms` `640²` (`-14.88 ms`, FASTER than unpatched `384²`!)**,
    `v2` `115.97 ms` `512²` (`42.31 GiB`),
  * `s17_pure_lossless_ddp` (**#1 `8× B300` DDP-Native Pure Lossless Gen 9B**, `0` NVFP4, `0` FP8 SDPA, `0` Gluon, `0` CG):
    full `s16_lossless_ddp` + `s17_stem_gdn2_640_fast` (`100%` original `nn.GroupNorm`, fast `640²/768²/1024²` HyenaND),
  * `s17_pure_gen9_q1v2_cg` (**#1 `1× GB300` Solo/CG Gen 9B `Q1-v2 Hybrid skipA` Record**, `48ef101`):
    full `s16_gen9_q1v2_cg` + `s17_stem_gdn2_640_fast` -> **`77.71 / 112.39 / 98.52 ms` (`2.076×` blended, beats
    `113.02 ms` `ult3-Q1` @ `512²`!, `26.58 / 34.34 GiB`, `0` Gluon)**,
  * `s17_gen9_gluon_ddp` (`HOLD` lifted: `79a303c` Gluon v2 direct-`FP32` master-weight fix + `c56de53` iso-1390
    un-HOLD proof): `s16_gen9_full_ddp` + `gluon_nvfp4_hyena_sm103`,
  * `s19_pure_gen9_ddp` / `s19_pure_lossless_ddp` / `s19_pure_gen9_q1v2_cg` (`fad8eae` `S19` Wave-13 pure-lossless
    on top of the matching `s18_*` flagship; `640^2` `-6.59 ms` fwd+bwd / `-7.13 ms` GPU, `512^2` `-4.1..-4.4 ms` GPU),
  * `s19_gen9_gluon_ddp` (`s19_pure_gen9_ddp` + `79a303c` Gluon v2) and `s19_gen9_gluon_opt2_ddp` (+ `e4f7ebb`
    Gluon Option-2 FP8 `h_pos` save, `1df60c4` precision gate),
  * `s16_lossless_ddp` (`8× B300` DDP-Native Pure Lossless Gen 9A, `0` Trunk/Loss CG): live `1716a62`
    native `CrossBlock L2 + Hyena-Q3 + GDN2-W6` + Gen 9 `MXFP8-v2` + `S16` (`gen9_decoder_2tap_ic2_fast`) +
    `Q2/PtrBank-W8` + `PS4x-W8` + `Q4` (`0` Loss CG) + `OptW2/W3/W4` + `G9-S3` (`rf=32, c=8`) +
    `DDP BF16 ZClip` + `ShardedPowerModelEMA(k=4)` (`100%` original `nn.GroupNorm`, `0` NVFP4, `0` FP8 SDPA!),
  * `s16_gen9_full_ddp` (`8× B300` DDP-Native Gen 9A Flagship, `0` Trunk/Loss CG — `115.51 ms` `512²` /
    `131.43 ms` `512²` & `188.77 ms` `640²` Preset `#90` / `7e19b23` `44.20%` `180s` & `d29a69b` `49.26%` `600s`!): `S16` +
    `Q1-v2 Hybrid (skipA, nvfp4_min_m=8000, skip_last_n=1)` + `S15b` FP8 SDPA + `G9-S3` (`rf=32, c=8`) +
    `VOSLossGen9V2` (`L_dist v2` ONLY, `L_proto=0, L_flicker=0`!) + `HexaPowerEMASWA` (`gen9_cd10`) +
    `DDP BF16 ZClip` (`100%` original `nn.GroupNorm`, `0` CG!),
  * `s16_gen9_dense_cg` (**#1 ALL-TIME Solo/CG Sub-`100 ms` Blended 100% Dense-Query Record**, `dca44d8`):
    `S14-CG + ult3-W6 + Q1 + Q4 + S16 + G9-S3` -> **`76.74 / 113.02 / 98.51 ms` (`2.076×` blended, `34.34 GiB`,
    `17/17` orig `GroupNorm`, `0` token drop!)** on `CorrHyena4DV2`,
  * `s16_gen9_q1v2_cg` (Live `1716a62` Solo/CG `Q1-v2 Hybrid skipA + S15b + S16 + Q4 + G9-S3 + TrunkCG` ->
    **`78.99 / 114.73 / 100.44 ms`**, `26.59 / 34.34 GiB`, full `skipA` accuracy protection!),
plus all **Gen 8B 1-Line Presets (`s14_lossless`, `s14_q1_ult3`, `s14_q1_ult5_t16`, `gen8b_ddp_l2_nocg`, `gen8b_ddp_q1_nocg`)**,
Gen-7 Wave-4/5 (`s10_*`, `s9_*`, `a12*`), and legacy (`s6_*`, `a2_*`, `a5_*`) presets — with full compatibility
for live `1716a62` / `eda7b58` / `6c29c46` (`pre/post_aux_conv_opt`, `steady_mono_graphs`, `2-Tap+DeVOS+IC2+PtrBank`,
`PS4x`, `L=12 D=1536`, `kind="Y"`), progressive resolution (`256^2 -> 384^2 -> 512^2 -> 512^2 T=16`),
zero-recompile BF16 & SPRINT cooldowns, variable-aspect `eval_eager_guard`, bit-exact EMA/SWA/Hexa restore,
DDP zero-read BF16 ZClip hook attachment, and 8-GPU `SplitPhaseShardingPlan` BF16 `all_gather`.

Strictly read-only imports from `second_opt` and sibling `gb300_speedup_lab/` modules.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.compile_stem.regional_compile import (
    _collect_instance_caches,
    _collect_module_level_caches,
    eval_eager_guard,
)
from gb300_speedup_lab.integration.stacked_speedups import (
    SpeedupContext,
    apply_stage,
    parse_enable_features,
    validate_wired_features,
)

DEFAULT_TRAIN_MANIFEST = "/dev/shm/gb300_vos/manifests/train_manifest_v4_local_subset.json"
DEFAULT_VAL_MANIFEST = "/dev/shm/gb300_vos/manifests/val_videos_local.json"

# Exact gen6c_2 optimizer kwargs (`walnut` flagship `hyb_norokls_normuon_v3` AOL + MARS)
GEN6C_OPT_KWARGS: dict[str, Any] = {
    "mlp_lr": 0.00105,
    "mlp_wd": 0.043,
    "mlp_ns_precond": "aol",
    "aux_conv_lr": 0.001,
    "aux_conv_wd": 0.03,
    "aux_conv_ns_precond": "aol",
    "aux_corr_lr_scale": 1.5,
    "nesterov_alpha": 0.5,
    "sketch_seed": 42,
}

# Features that alter `nn.Parameter` objects / shapes or select a non-default model architecture
# and MUST run BEFORE `partition_vos_model` / optimizer creation.
# Note: `fused_gn_gelu` and `asymkv_fused_mxfp8` (avg-pool, `min_hw=24`) preserve 100% of
# `nn.Parameter` identities in-place and work as literal 1-line post-optimizer drop-ins!
PRE_OPT_MUTATING_FEATURES: frozenset[str] = frozenset(
    {
        "preset_2h4g2a",
        "preset_sprint_2h2g4a",
        "preset_sprint_2h4g2a",
        "rmsnorm2d_stem_decoder",
        "asymkv_fa3d",
        "pixelshuffle4x",
        "two_tap_decoder",
        "sprint_vos",
    }
)

# Canonical verified presets matching `gb300_speedup_lab/RESULTS.md` (`eb087db`)
_S6_CORE_NO_EMA: tuple[str, ...] = (
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "gdn2_fast",
    "gaa_flat_concat",
    "channels_last_1x1",
    "regional_compile",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
)

# Gen 7 Wave-4 Pure Lossless Core (S9 / S9-CG): keeps 100% original `nn.GroupNorm` math via
# `fused_gn_gelu` (ZERO `RMSNorm2D`!) + Wave-3 `hyena_wave3` + `vos_loss_wave3` + `trunk_cudagraph`.
_S9_CORE_NO_CG_NO_EMA: tuple[str, ...] = (
    "fused_gn_gelu",
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "gdn2_fast",
    "corr_hyena_fast",
    "hyena_wave3",
    "gaa_flat_concat",
    "channels_last_1x1",
    "regional_compile",
    "vos_loss_wave3",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
)
_S9_CORE_NO_EMA: tuple[str, ...] = _S9_CORE_NO_CG_NO_EMA + ("trunk_cudagraph",)

# Gen 7 Wave-5 Pure Lossless Core (S10 / S10-CG): adds `stem_decoder_wave5` (pure-Triton fused
# SobelBoundaryConvexUpsample2x + zero-cat ConvGNAct splits, `17/17` original `GroupNorm` intact,
# ZERO `RMSNorm2D`!) + Wave-5B `opt_wave3_syrk_ns` (Blackwell 2D-TMA upper-tri SYRK & fused A^2+Poly!).
_S10_CORE_NO_CG_NO_EMA: tuple[str, ...] = (
    "fused_gn_gelu",
    "stem_decoder_wave5",
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "gdn2_fast",
    "corr_hyena_fast",
    "hyena_wave3",
    "gaa_flat_concat",
    "channels_last_1x1",
    "regional_compile",
    "vos_loss_wave3",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
    "opt_wave3_syrk_ns",
)
_S10_CORE_NO_EMA: tuple[str, ...] = _S10_CORE_NO_CG_NO_EMA + ("trunk_cudagraph",)

# Wave-8 / Gen-7B / Gen-9 kernel features orchestrated locally inside `walnut_dropin` (no edits to `stacked_speedups.py`)
_WALNUT_LOCAL_FEATURES: frozenset[str] = frozenset(
    {
        "ps4x_sobel_wave8",
        "ptr_distractor_mfbank_wave8",
        "ic2_devos_fast_wave6",
        "vos_loss_gen9_v2",
        "hexa_power_ema_swa",
        "ddp_bf16_zclip_hook",
    }
)

# Gen 9 Live-`1716a62`-Native Core (`S16 + Hyena-640 W10 + Q2/PtrBank-W8 + PS4x-W8 + OptW2/W3/W4 + G9-S3`):
# Synced cleanly to live `1716a62` (`second_opt/vos/` already runs native Hyena-Q3 + GDN2-W6 + CrossBlock L2!),
# 100% original `nn.GroupNorm` intact, ZERO `RMSNorm2D`, ZERO Trunk/Loss CUDAGraphs, `640^2/768^2/1024^2` safe!
_S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA: tuple[str, ...] = (
    "fused_gn_gelu",
    "stem_decoder_wave5",
    "gen9_decoder_2tap_ic2_fast",
    "ptr_distractor_mfbank_wave8",
    "mfbank_corr_q2_wave7",
    "hyena_640_wave10",
    "channels_last_1x1",
    "ps4x_sobel_wave8",
    "regional_compile",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
    "opt_wave3_syrk_ns",
    "opt_wave4_okls_tma_syrk",
    "opt_wave5_gen9_okls",
)

_GEN9_LEGACY_TRUNK_CONFLICTS: tuple[str, ...] = (
    "fused_relu2_mxfp8",
    "nvfp4_mlp",
    "nvfp4_mlp_m10k",
    "fused_rmsnorm_qkv_mxfp8",
    "nvfp4_fused_rmsnorm",
    "fa3d_fused_prep",
    "asymkv_fused_mxfp8",
    "nvfp4_fused_relu2_wave6",
    "wave7_l2_crossblock",
    "wave7_q1_nvfp4_qkv",
    "corr_hyena_fast",
)

# Gen 8B Full Kernel Core (`S10 + S11 + Q2/PtrBank-W8 + Q3 + Q4 + PS4x-W8 + OptW3/W4`):
# 100% pure lossless, ZERO `RMSNorm2D` (`16/16` or `17/17` original `GroupNorm` intact!), ZERO loss CUDAGraphs (`Q4`).
_S14_CORE_NO_CG_NO_EMA: tuple[str, ...] = (
    "fused_gn_gelu",
    "stem_decoder_wave5",
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "gdn2_fast",
    "gdn2_core_wave6",
    "corr_hyena_fast",
    "ptr_distractor_mfbank_wave8",
    "mfbank_corr_q2_wave7",
    "hyena_wave3",
    "hyena_q3_wave7",
    "gaa_flat_concat",
    "channels_last_1x1",
    "ps4x_sobel_wave8",
    "regional_compile",
    "vos_loss_q4_wave7",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
    "opt_wave3_syrk_ns",
    "opt_wave4_okls_tma_syrk",
)

# Presets whose default TrunkCUDAGraph / VOSLoss CG capacity targets interleaved `T=8 <-> T=16`
_T16_INTERLEAVE_PRESETS: frozenset[str] = frozenset(
    {
        "s10_ult5_nvfp4_dense_asymkv_t16",
        "s10_ult5_nvfp4_dense_asymkv_t16_swa",
        "s14_q1_ult5_t16",
    }
)

WALNUT_PRESETS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    # --- Legacy Wave-2 S6 / A2 / A5 presets (preserved for 100% backward compatibility) ---
    "s6_lossless": _S6_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    "s6_lossless_k1": _S6_CORE_NO_EMA + ("batched_sharded_ema",),
    "s6_lossless_swa": _S6_CORE_NO_EMA + ("late_tail_swa",),
    "s6_rmsnorm2d": ("rmsnorm2d_stem_decoder",) + _S6_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    "a2_nvfp4": (
        "rmsnorm2d_stem_decoder",
        "nvfp4_mlp",
    )
    + _S6_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    "a5_tier2_swa": (
        "preset_2h4g2a",
        "rmsnorm2d_stem_decoder",
        "asymkv_fa3d",
        "pixelshuffle4x",
        "nvfp4_mlp",
    )
    + _S6_CORE_NO_EMA
    + ("late_tail_swa",),
    # --- Gen 7 Wave-4 Production Presets (ALL keep original GroupNorm via `fused_gn_gelu`, ZERO `RMSNorm2D`!) ---
    # 1. Pure Lossless S9-CG (1-line drop-in, 105.96 / 168.57 ms, 35.02 GiB `-26.72 GiB` vs S0)
    "s9_lossless": _S9_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 2. Pure Lossless S9 without TrunkCUDAGraph (1-line drop-in, 164.80 ms @ 512^2, 48.56 GiB)
    "s9_lossless_no_cg": _S9_CORE_NO_CG_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 3. Pure Lossless S9-CG + LateTailSWA (1-line drop-in, lazy BF16 Philox-SR tail averaging)
    "s9_lossless_swa": _S9_CORE_NO_EMA + ("late_tail_swa",),
    # 4. Dense-Query Champion S9-CG+AsymKV (`min_hw=24` built-in, 1-line drop-in, 99.58 / 153.06 ms, 1.553x, 34.70 GiB)
    "s9_asymkv_champ": ("asymkv_fused_mxfp8",) + _S9_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 5. Gen 7 `champ1`: SPRINT 2H:2G:4A (4x FA3D, full-res s=2 Sobel decoder + intact GroupNorm + TrunkCG)
    "s9_sprint_2h2g4a": (
        "preset_sprint_2h2g4a",
        "sprint_vos",
    )
    + _S9_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    # 6. Gen 7 `champ2` (#1 Overall HMM / DAVIS / LVOS): SPRINT 2H:4G:2A (full-res s=2 Sobel + intact GroupNorm + TrunkCG)
    "s9_sprint_2h4g2a": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
    )
    + _S9_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    # Alias to the flagship Gen 7 SPRINT 2H:4G:2A champion
    "s9_sprint_champ": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
    )
    + _S9_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    # 7. `eb087db` A12 Production SPRINT 3:1 + PS4x + SWA Frontier (80.56 / 116.66 ms, 2.001x, 29.73 GiB, 0 RMSNorm2D!)
    "a12_sprint_ps4x_swa": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
        "pixelshuffle4x",
    )
    + _S9_CORE_NO_EMA
    + ("late_tail_swa",),
    # 8. `eb087db` A12b Production SPRINT 4xFA + PS4x + SWA Frontier (80.09 / 118.34 ms, 1.985x, 29.73 GiB, 0 RMSNorm2D!)
    "a12b_sprint_ps4x_swa": (
        "preset_sprint_2h2g4a",
        "sprint_vos",
        "pixelshuffle4x",
    )
    + _S9_CORE_NO_EMA
    + ("late_tail_swa",),
    # 9. `ec5f145` Ultimate #2 ALL-TIME OVERALL CHAMPION (40.50% HMM, 65.02% Cust Micro, 36.83 GiB, 1,456 st!):
    #    SPRINT 3:1 + P1-K6 GroupNorm + NVFP4 blocks[0..6] (min_m=10000) + cuDNN 9.26 FP8 SDPA + TrunkCG
    "s9_ult2_nvfp4_cudnn_fp8": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S9_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    "s9_ult2_nvfp4_cudnn_fp8_swa": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S9_CORE_NO_EMA
    + ("late_tail_swa",),
    # --- Gen 7 Wave-5 Production Presets (`S10` + `ult3` + `ult5` + `opt_wave3_syrk_ns` — ALL 1-Line Drop-Ins!) ---
    # 10. `7285e23`+`bba28c3`+`b3e4db7` #1 ALL-TIME Pure Lossless S10-CG+OptW3 (`384^2 97.75 ms / 512^2 155.73 ms`, `1.543x`, `34.65 GiB`, 17/17 GN!)
    "s10_lossless": _S10_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 11. Pure Lossless S10 without TrunkCUDAGraph (`512^2 153.73 ms`, `47.89 GiB`, 8x B300 DDP overlap friendly!)
    "s10_lossless_no_cg": _S10_CORE_NO_CG_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 12. Pure Lossless S10-CG + LateTailSWA
    "s10_lossless_swa": _S10_CORE_NO_EMA + ("late_tail_swa",),
    # 13. `f8b5f07`+`7285e23`+`bba28c3` #1 ALL-TIME 5/5 `T=8` GRAND SLAM (`ult3` + `S10` + `opt_wave3_syrk_ns`):
    #     100% Dense Query (ZERO token drop!), FusedAsymKV(min_hw=24) + NVFP4[0..6] MRO (min_m=10000) +
    #     4x cuDNN 9.26 FP8 SDPA (8200, 2824) + S10 Pure Lossless (17/17 GN!) + opt_wave3_syrk_ns — literal 1-line drop-in!
    "s10_ult3_nvfp4_dense_asymkv": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S10_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    "s10_ult3_nvfp4_dense_asymkv_swa": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S10_CORE_NO_EMA
    + ("late_tail_swa",),
    # 14. `189a65f`+`7285e23`+`bba28c3` #1 ALL-TIME UNIFIED `T=8 + T=16` FLAGSHIP (`44.00%` T=16 HMM / `39.51%` T=8 Raw):
    #     Exact `s10_ult3_nvfp4_dense_asymkv` stack auto-configured with `TrunkCUDAGraph(max_cached_stages=2)` +
    #     `FastVOSLossV2Wave3(max_graph_entries=4)` + cuDNN FP8 SDPA on BOTH `(8200, 2824)` & `(16392, 4872)`!
    "s10_ult5_nvfp4_dense_asymkv_t16": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S10_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    "s10_ult5_nvfp4_dense_asymkv_t16_swa": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S10_CORE_NO_EMA
    + ("late_tail_swa",),
    # --- Gen 8B Production Presets (`S11 + Q2 + Q3 + Q4 + L2/Q1 + PS4x-W8 + PtrBank-W8 + OptW3/W4`, ALL 1-Line!) ---
    # 15. `1c1e3da` #1 ALL-TIME Blended Pure Lossless (`S14-CG + Q4`: `95.24 / 151.13 / 128.78 ms`, `1.588x`, `34.58 GiB`, orig `GN`!)
    "s14_lossless": (
        "wave7_l2_crossblock",
    )
    + _S14_CORE_NO_CG_NO_EMA
    + ("trunk_cudagraph", "batched_sharded_ema", "ema_k4"),
    # 16. `1c1e3da`+`2be8f51` #1 ALL-TIME Sub-110ms 100% Dense-Query `T=8` (`84.88 / 126.60 / 109.91 ms`, `34.34 GiB`, `42.24%` `180s` HMM!):
    #     `S14-CG + Q4 + AsymKV(min_hw=24) + NVFP4-W6 MLP[0..L-2] + Q1 QKV/O[1..L-2] + 4x cuDNN FP8 SDPA` (`nvfp4_skip_last_n=1` locked!)
    "s14_q1_ult3": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "nvfp4_fused_relu2_wave6",
        "cudnn_fp8_sdpa",
        "wave7_q1_nvfp4_qkv",
    )
    + _S14_CORE_NO_CG_NO_EMA
    + ("trunk_cudagraph", "batched_sharded_ema", "ema_k4"),
    # 17. `bbd1c35`+`1c1e3da` #1 ALL-TIME `600s` Unified `T=8 + T=16` Flagship (`50.80%` T=16 HMM / `70.25%` Cust Mac / `71.03%` Mic!):
    #     Exact `s14_q1_ult3` stack auto-configured with `TrunkCUDAGraph(max_cached_stages=2)` + `Q4` (0 loss CG) +
    #     `cuDNN 9.26 FP8 SDPA` on BOTH `(8200, 2824)` & `(16392, 4872)` (`nvfp4_skip_last_n=1` locked!)
    "s14_q1_ult5_t16": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "nvfp4_fused_relu2_wave6",
        "cudnn_fp8_sdpa",
        "wave7_q1_nvfp4_qkv",
    )
    + _S14_CORE_NO_CG_NO_EMA
    + ("trunk_cudagraph", "batched_sharded_ema", "ema_k4"),
    # 18. `1c1e3da`+`1716a62` #1 DDP-Native Pure Lossless (`0` Trunk/Loss CUDAGraphs!, `147.62 ms` `512^2` non-CG on `1x GB300`):
    #     Full cross-block `S14 L2 + S11 + Q2/PtrBank-W8 + Q3 + Q4 + PS4x-W8 (post-CL1x1!) + OptW3/W4`, `16/16` or `17/17` orig `GN`!
    "gen8b_ddp_l2_nocg": (
        "wave7_l2_crossblock",
    )
    + _S14_CORE_NO_CG_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    # 19. `1c1e3da`+`1716a62`+`5e643ae` #1 DDP-Native Gen 8B Flagship (`0` Trunk/Loss CUDAGraphs!, `nvfp4_skip_last_n=1` locked!):
    #     Full cross-block `S14 L2+Q1 + S11 + Q2/PtrBank-W8 + Q3 + Q4 + PS4x-W8 + AsymKV(min_hw=24) + NVFP4-W6 + cuDNN FP8 SDPA + OptW3/W4`!
    "gen8b_ddp_q1_nocg": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "nvfp4_fused_relu2_wave6",
        "cudnn_fp8_sdpa",
        "wave7_q1_nvfp4_qkv",
    )
    + _S14_CORE_NO_CG_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    # --- Gen 9 `S16` Production Presets (`dca44d8` + `5e32f47` + `82a56ea`, live `1716a62`-native, ALL 1-Line!) ---
    # 20. Pure Lossless `8x B300` DDP-Native Gen 9 (`0` CG, `0` NVFP4, `0` FP8 SDPA, `100%` orig GN):
    #     Live `1716a62` CrossBlock L2 + Gen 9 `MXFP8-v2` + `S16` (`Fast2Tap-v2/FastIC2-DeVOS`) + `G9-S3` (`rf=32, c=8`) +
    #     `Q4` (`0` Loss CG) + `DDP BF16 ZClip` + `ShardedPowerModelEMA(k=4)`!
    "s16_lossless_ddp": (
        "gen9_mxfp8_v2",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + ("vos_loss_q4_wave7", "ddp_bf16_zclip_hook", "batched_sharded_ema", "ema_k4"),
    # 21. #1 `8x B300` DDP-Native Gen 9A Flagship (`0` CG — `115.51 ms` `512^2` / `-13.85 ms` Preset `#90` / `82a56ea` Arm 2 `41.30%/42.89%`!):
    #     `S16` + `Q1-v2 Hybrid (skipA, nvfp4_min_m=8000, skip_last_n=1)` + `S15b` FP8 SDPA + `G9-S3` (`rf=32, c=8`) +
    #     `VOSLossGen9V2` (pure `L_dist v2`, `L_proto=0, L_flicker=0`!) + `HexaPowerEMASWA` (`gen9_cd10`) + `DDP BF16 ZClip`!
    "s16_gen9_full_ddp": (
        "native_asym_kv",
        "gen9_q1_v2_hybrid",
        "fa3d_fused_fp8_sdpa",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + ("vos_loss_gen9_v2", "ddp_bf16_zclip_hook", "hexa_power_ema_swa"),
    # 22. #1 ALL-TIME Solo/CG Sub-`100 ms` Blended 100% Dense-Query Record (`dca44d8`: `76.74 / 113.02 / 98.51 ms` `2.076x`, `34.34 GiB`, `17/17` GN!):
    #     `S14-CG + ult3-W6 + Q1 + Q4 + S16 (gen9_decoder_2tap_ic2_fast) + G9-S3 (opt_wave5_gen9_okls)` on `CorrHyena4DV2`!
    "s16_gen9_dense_cg": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "nvfp4_fused_relu2_wave6",
        "cudnn_fp8_sdpa",
        "wave7_q1_nvfp4_qkv",
        "gen9_decoder_2tap_ic2_fast",
    )
    + _S14_CORE_NO_CG_NO_EMA
    + ("opt_wave5_gen9_okls", "trunk_cudagraph", "batched_sharded_ema", "ema_k4"),
    # 23. Live `1716a62` Solo/CG Gen 9 `Q1-v2 Hybrid skipA + S15b + S16 + Q4 + G9-S3 + TrunkCG` (`78.99 / 114.73 / 100.44 ms`, `26.59 / 34.34 GiB`):
    "s16_gen9_q1v2_cg": (
        "native_asym_kv",
        "gen9_q1_v2_hybrid",
        "fa3d_fused_fp8_sdpa",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + ("vos_loss_q4_wave7", "trunk_cudagraph", "batched_sharded_ema", "ema_k4"),
    # 24. Stage-2 Blackwell `sm_103` Gluon over `s16_gen9_full_ddp` (`HOLD` LIFTED: the `c894017` / `56a2c7b` P0 #5
    #     regression is fixed by `79a303c` Gluon v2 (direct-FP32 master-weight quant, `0.000000` FP32 parity) and
    #     cleared by the `c56de53` iso-1390 un-HOLD proof; prefer `s19_gen9_gluon_ddp` for new runs):
    "s17_gen9_gluon_ddp": (
        "native_asym_kv",
        "gen9_q1_v2_hybrid",
        "fa3d_fused_fp8_sdpa",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + ("gluon_nvfp4_hyena_sm103", "vos_loss_gen9_v2", "ddp_bf16_zclip_hook", "hexa_power_ema_swa"),
    # 25. #1 `8x B300` DDP-Native Gen 9B Pure-Lossless-S17 Production Flagship (`5f39943` + `48ef101`, `0` CG, `0` Gluon!):
    #     Full `s16_gen9_full_ddp` + `s17_stem_gdn2_640_fast` (100% orig `GroupNorm`, 174/174 `0` spills / `SMEM <= 48 KiB`,
    #     Preset `#90`: `129.38 ms` `512^2` FIRST SUB-130ms `0`-CG / `173.89 ms` `640^2` FASTER than unpatched `384^2`!).
    "s17_pure_gen9_ddp": (
        "native_asym_kv",
        "gen9_q1_v2_hybrid",
        "fa3d_fused_fp8_sdpa",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + ("s17_stem_gdn2_640_fast", "vos_loss_gen9_v2", "ddp_bf16_zclip_hook", "hexa_power_ema_swa"),
    # 26. #1 `8x B300` DDP-Native Gen 9B Pure Lossless (`5f39943`, `0` NVFP4, `0` FP8 SDPA, `0` Gluon, `0` CG, `100%` orig GN):
    "s17_pure_lossless_ddp": (
        "gen9_mxfp8_v2",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + ("s17_stem_gdn2_640_fast", "vos_loss_q4_wave7", "ddp_bf16_zclip_hook", "batched_sharded_ema", "ema_k4"),
    # 27. #1 `1x GB300` Solo/CG Gen 9B `Q1-v2 Hybrid skipA` Record (`48ef101`: `77.71 / 112.39 / 98.52 ms` `2.076x`, `0` Gluon!):
    "s17_pure_gen9_q1v2_cg": (
        "native_asym_kv",
        "gen9_q1_v2_hybrid",
        "fa3d_fused_fp8_sdpa",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + ("s17_stem_gdn2_640_fast", "vos_loss_q4_wave7", "trunk_cudagraph", "batched_sharded_ema", "ema_k4"),
    # --- Gen 9B `S18 + Opt Wave-6` Pure-Lossless Flagships (`2a665dc` + `f05faa1`, `0` HOLD Gluon, `100%` orig GN!) ---
    # 28. #1 `8x B300` DDP-Native Gen 9B Production Flagship (`0` CG, `0` Gluon):
    #     `s17_pure_gen9_ddp` + `s18_corr_loss_640_fast` + `opt_wave6_fused_step` (`0` spills, `SMEM <= 97 KiB`)!
    "s18_pure_gen9_ddp": (
        "native_asym_kv",
        "gen9_q1_v2_hybrid",
        "fa3d_fused_fp8_sdpa",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + (
        "s17_stem_gdn2_640_fast",
        "s18_corr_loss_640_fast",
        "opt_wave6_fused_step",
        "vos_loss_gen9_v2",
        "ddp_bf16_zclip_hook",
        "hexa_power_ema_swa",
    ),
    # 29. #1 `8x B300` DDP-Native Pure Lossless Gen 9B (`0` NVFP4, `0` FP8 SDPA, `0` Gluon, `0` CG, `100%` orig GN):
    "s18_pure_lossless_ddp": (
        "gen9_mxfp8_v2",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + (
        "s17_stem_gdn2_640_fast",
        "s18_corr_loss_640_fast",
        "opt_wave6_fused_step",
        "vos_loss_q4_wave7",
        "ddp_bf16_zclip_hook",
        "batched_sharded_ema",
        "ema_k4",
    ),
    # 30. #1 `1x GB300` Solo/CG Gen 9B `Q1-v2 Hybrid skipA + S17 + S18 + Opt Wave-6` Flagship (`0` Gluon!):
    "s18_pure_gen9_q1v2_cg": (
        "native_asym_kv",
        "gen9_q1_v2_hybrid",
        "fa3d_fused_fp8_sdpa",
    )
    + _S16_GEN9_CORE_NO_CG_NO_LOSS_NO_EMA
    + (
        "s17_stem_gdn2_640_fast",
        "s18_corr_loss_640_fast",
        "opt_wave6_fused_step",
        "vos_loss_q4_wave7",
        "trunk_cudagraph",
        "batched_sharded_ema",
        "ema_k4",
    ),
}

# --- Gen 9B `S19` Wave-13 Pure-Lossless Flagships (`fad8eae`, `100%` orig GN, `0` RMSNorm2D, `0` added params) ---
# `S19` (`P1` PromptPatchEmbed Patchify-GEMM + `P2a` zero-`c1_k1` 1x1 heads + `P2b` zero-`sm80` `edges16` 3x3 +
# `P4` fast-erf GroupNorm(+GELU)) is applied by `apply_walnut_speedup_stack` strictly AFTER
# `enable_channels_last_conv()` + `channels_last_1x1` + `ps4x_sobel_wave8` + `ic2_devos_fast_wave6`, i.e. in exactly
# the order verified by the live 400M A/B (`640^2`: `-6.59 ms` fwd+bwd pipe / `-7.13 ms` GPU; `512^2`: `-4.1..-4.4 ms` GPU).
# 31-33. `S18` flagships + `S19`:
WALNUT_PRESETS["s19_pure_gen9_ddp"] = WALNUT_PRESETS["s18_pure_gen9_ddp"] + ("s19_2tap_vosloss_fast",)
WALNUT_PRESETS["s19_pure_lossless_ddp"] = WALNUT_PRESETS["s18_pure_lossless_ddp"] + ("s19_2tap_vosloss_fast",)
WALNUT_PRESETS["s19_pure_gen9_q1v2_cg"] = WALNUT_PRESETS["s18_pure_gen9_q1v2_cg"] + ("s19_2tap_vosloss_fast",)
# 34. `79a303c` fixed Stage-2 Blackwell `sm_103` Gluon v2 over `s19_pure_gen9_ddp` (HOLD LIFTED: `79a303c` direct-FP32
#     master-weight fix + `c56de53` iso-1390 `S18 + Gluon v2` un-HOLD proof, `44.77%` B4.2 / `45.22%` B4.3). Gluon is
#     applied AFTER `S17 + S18` so `512^2` uses Gluon `tcgen05` while `640^2` delegates to `S17`.
WALNUT_PRESETS["s19_gen9_gluon_ddp"] = WALNUT_PRESETS["s19_pure_gen9_ddp"] + ("gluon_nvfp4_hyena_sm103",)
# 35. + `e4f7ebb` Gluon Option-2 FP8 E4M3 `max(h_pre, 0)` save (wraps Gluon v2; `1df60c4` iso-1390 precision gate:
#     `44.76%` B4.2 tie; `-1.64 GiB` Arm 8 / `-3.36 GiB` `512^2 T=16` VRAM, `-0.35..-0.56 ms` compiled).
WALNUT_PRESETS["s19_gen9_gluon_opt2_ddp"] = WALNUT_PRESETS["s19_gen9_gluon_ddp"] + ("gluon_nvfp4_fp8_hpre_opt2",)


def _unwrap_model(model: nn.Module) -> nn.Module:
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        if hasattr(cur, "module"):
            cur = getattr(cur, "module")
        elif hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
    return cur


def resolve_preset_features(
    preset: str | None = "s9_lossless",
    features: Sequence[str] | str | None = None,
) -> list[str]:
    """Resolve a preset name and/or explicit feature list into a validated, deduplicated feature list."""
    out: list[str] = []
    if preset is not None and str(preset).strip():
        key = str(preset).strip().lower()
        if key not in WALNUT_PRESETS:
            raise ValueError(
                f"Unknown walnut preset {preset!r}. Expected one of: {sorted(WALNUT_PRESETS)}"
            )
        out.extend(WALNUT_PRESETS[key])

    if features is not None:
        if isinstance(features, str):
            raw_items = [x.strip() for x in features.split(",") if x.strip() and x.strip().lower() != "none"]
            extra: list[str] = []
            for f in raw_items:
                if f not in _WALNUT_LOCAL_FEATURES:
                    parse_enable_features(f)
                if f not in extra:
                    extra.append(f)
        else:
            extra = list(features)
        for f in extra:
            if f not in out:
                out.append(f)

    if out:
        validate_wired_features([f for f in out if f not in _WALNUT_LOCAL_FEATURES])
        if (
            "fused_gn_gelu" in out
            or "stem_decoder_wave5" in out
            or "ps4x_sobel_wave8" in out
            or "gen9_decoder_2tap_ic2_fast" in out
            or "s17_stem_gdn2_640_fast" in out
        ) and "rmsnorm2d_stem_decoder" in out:
            raise ValueError(
                "Cannot combine 'fused_gn_gelu'/'stem_decoder_wave5'/'ps4x_sobel_wave8'/"
                "'gen9_decoder_2tap_ic2_fast'/'s17_stem_gdn2_640_fast' "
                "(lossless GroupNorm) and 'rmsnorm2d_stem_decoder'!"
            )
        if "wave7_l2_crossblock" in out and "wave7_q1_nvfp4_qkv" in out:
            raise ValueError(
                "Cannot combine 'wave7_l2_crossblock' and 'wave7_q1_nvfp4_qkv' ('wave7_q1_nvfp4_qkv' already includes full L2)!"
            )
        if "gen9_mxfp8_v2" in out and "gen9_q1_v2_hybrid" in out:
            raise ValueError(
                "Cannot combine 'gen9_mxfp8_v2' and 'gen9_q1_v2_hybrid' (choose one Gen 9 trunk precision mode)!"
            )
        if (
            "gen9_mxfp8_v2" in out
            or "gen9_q1_v2_hybrid" in out
            or "gluon_nvfp4_hyena_sm103" in out
            or "gluon_nvfp4_fp8_hpre_opt2" in out
        ):
            bad_legacy = [f for f in _GEN9_LEGACY_TRUNK_CONFLICTS if f in out]
            if bad_legacy:
                raise ValueError(
                    "Cannot mix Gen 9 native/Gluon trunk ('gen9_mxfp8_v2'/'gen9_q1_v2_hybrid'/'gluon_nvfp4_hyena_sm103'/"
                    f"'gluon_nvfp4_fp8_hpre_opt2') with legacy trunk patches: {bad_legacy}"
                )
        if "gluon_nvfp4_fp8_hpre_opt2" in out and "gluon_nvfp4_hyena_sm103" not in out:
            # `1df60c4` precision gate validated Option-2 ONLY as a wrapper over `79a303c` Gluon v2.
            raise ValueError(
                "'gluon_nvfp4_fp8_hpre_opt2' requires 'gluon_nvfp4_hyena_sm103' (Option-2 wraps 79a303c Gluon v2)!"
            )
        if "s19_2tap_vosloss_fast" in out and "rmsnorm2d_stem_decoder" in out:
            raise ValueError(
                "Cannot combine 's19_2tap_vosloss_fast' (lossless GroupNorm) and 'rmsnorm2d_stem_decoder'!"
            )
        loss_kernels = [
            f for f in ("vos_loss_wave3", "vos_loss_q4_wave7", "vos_loss_gen9_v2") if f in out
        ]
        if len(loss_kernels) > 1:
            raise ValueError(
                f"Cannot combine mutually exclusive VOSLoss kernels: {loss_kernels} (choose one VOSLoss kernel)!"
            )
        ema_modes = [
            f for f in ("batched_sharded_ema", "late_tail_swa", "hexa_power_ema_swa") if f in out
        ]
        if len(ema_modes) > 1:
            raise ValueError(
                f"Cannot combine mutually exclusive EMA/SWA averagers: {ema_modes}!"
            )
        model_presets = [
            f
            for f in ("preset_2h4g2a", "preset_sprint_2h2g4a", "preset_sprint_2h4g2a")
            if f in out
        ]
        if len(model_presets) > 1:
            raise ValueError(
                f"Cannot combine mutually exclusive model architecture presets: {model_presets}"
            )
    return out


def dynamo_compile_count() -> int:
    """Return total PyTorch Dynamo + AOTAutograd compilations across all regions."""
    c = torch._dynamo.utils.counters
    return int(c["stats"]["unique_graphs"]) + int(c["aot_autograd"]["total"])


def snapshot_dynamic_caches(model: nn.Module | None = None) -> tuple[int, dict[str, int]]:
    """Return `(total_entries, per_cache_sizes)` across all module-level & model-instance dynamic caches."""
    roots: list[nn.Module] = []
    if model is not None:
        roots.append(model)
        raw = _unwrap_model(model)
        if raw is not model:
            roots.append(raw)

    mod_caches = _collect_module_level_caches()
    inst_caches = _collect_instance_caches(roots)
    per_cache: dict[str, int] = {}
    total = 0
    for idx, d in enumerate(mod_caches):
        n = len(d)
        per_cache[f"module_{idx}"] = n
        total += n
    for idx, d in enumerate(inst_caches):
        n = len(d)
        per_cache[f"instance_{idx}"] = n
        total += n
    return total, per_cache


def _flush_optimizer_curvature_on_precision_switch(optimizer: Any) -> int:
    """Mirror `train_vos.py:2988-3006`: flush stale FP8/NVFP4 Kronecker curvature factors cleanly."""
    if optimizer is None:
        return 0
    refreshed = 0
    visited: set[int] = set()
    stack: list[Any] = [optimizer]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        fn = getattr(cur, "on_precision_switch", None) or getattr(cur, "request_refresh", None)
        if callable(fn):
            res = fn()
            refreshed += int(res) if isinstance(res, int) else 1
        for attr in (
            "matrix_opt",
            "aux_opt",
            "attn_opt",
            "mlp_opt",
            "aux_conv_opt",
            "pre_aux_conv_opt",
            "post_aux_conv_opt",
            "inner",
            "optimizer",
            "_optimizer",
        ):
            sub = getattr(cur, attr, None)
            if sub is not None:
                stack.append(sub)
        for list_attr in ("optimizers", "sub_optimizers"):
            subs = getattr(cur, list_attr, None)
            if isinstance(subs, (list, tuple)):
                stack.extend(subs)
    return refreshed


def _iter_modules_by_id(root: nn.Module) -> Iterator[nn.Module]:
    """Yield every reachable submodule via `_modules` using `id()` dedup (safe for unhashable custom `nn.Module`s, `#1804-3b`)."""
    seen: set[int] = set()
    stack: list[Any] = [root]
    while stack:
        m = stack.pop()
        if m is None:
            continue
        mid = id(m)
        if mid in seen:
            continue
        seen.add(mid)
        yield m
        kids = getattr(m, "_modules", None)
        if isinstance(kids, dict):
            for ch in reversed(list(kids.values())):
                if ch is not None and id(ch) not in seen:
                    stack.append(ch)


def _rebind_ring_attr(orig: Any, attr: str, new_r: torch.Tensor) -> None:
    bufs = getattr(orig, "_buffers", None)
    if isinstance(bufs, dict) and attr in bufs:
        bufs[attr] = new_r
    else:
        setattr(orig, attr, new_r)


def _zero_tensor_safe(t: torch.Tensor) -> None:
    """Zero `t` in place without crashing on broadcast/zero-stride, overlapping, `_neg_view()`, or `conj()` views (`#1920-3`)."""
    if t.is_meta or t.numel() == 0:
        return
    with torch.inference_mode(t.is_inference()), torch.no_grad():
        raw = t._neg_view() if t.is_neg() else t
        if raw.is_conj():
            raw = raw.conj()
        try:
            raw.zero_()
        except RuntimeError:
            st = raw.untyped_storage()
            es = raw.element_size()
            base_1d = torch.empty(0, dtype=raw.dtype, device=raw.device).set_(st, 0, (int(st.nbytes()) // es,), (1,))
            idx = torch.tensor([int(raw.storage_offset())], dtype=torch.int64, device=raw.device)
            for sz, sd in zip(raw.shape, raw.stride()):
                if sz == 0:
                    return
                if sd != 0 and sz > 1:
                    idx = (idx.unsqueeze(-1) + torch.arange(sz, dtype=torch.int64, device=raw.device) * sd).reshape(-1)
            base_1d.index_fill_(0, idx.unique(), 0)


def _materialize_non_inference_ring(
    ring: torch.Tensor,
    *,
    orig: Any = None,
    attr: str | None = None,
    zero: bool = True,
) -> torch.Tensor:
    """Materialize a normal non-inference tensor if `ring.is_inference()` and rebind on `orig` (`#1804-3a`)."""
    if ring.is_meta:
        return ring
    if not ring.is_inference():
        if zero:
            _zero_tensor_safe(ring)
        return ring
    if orig is not None and attr is not None:
        with torch.inference_mode(False):
            new_r = ring.detach().clone()
            if zero:
                _zero_tensor_safe(new_r)
        _rebind_ring_attr(orig, attr, new_r)
        return new_r
    if zero:
        with torch.inference_mode():
            _zero_tensor_safe(ring)
    return ring


def _clear_ring_seeded_host_state(ring: torch.Tensor, mod_names: tuple[str, ...]) -> None:
    for _mn in mod_names:
        _m = sys.modules.get(_mn)
        if _m is None:
            continue
        _mask_d = getattr(_m, "_RING_SEEDED_MASK", None)
        _key_fn = getattr(_m, "_ring_key", None)
        if isinstance(_mask_d, dict):
            if callable(_key_fn):
                try:
                    _mask_d.pop(_key_fn(ring), None)
                    continue
                except Exception:
                    pass
            _mask_d.clear()


def reset_nvfp4_amax_rings(model: nn.Module) -> dict[str, int]:
    """Reset ALL NVFP4 delayed-amax rings (Wave 6A MLP, Wave 7A `Q1` QKV+O, & native `1716a62` MLP/QKV+O).

    Call on every ProgRes resolution transition (`256^2 -> 384^2 -> 512^2`) so stale delayed-amax history
    never leaks across spatial scales (`OptimizedModule`-deduplicated; zero double-counting).
    """
    raw = _unwrap_model(model)
    mlp_count = 0
    qkv_count = 0
    seen_rings: set[int] = set()
    seen_mods: set[int] = set()

    lab_reset = None
    try:
        from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import reset_nvfp4_amax_ring as lab_reset
    except Exception:
        lab_reset = None

    native_reset = None
    try:
        from second_opt.vos.nvfp4_mlp import reset_nvfp4_amax_ring as native_reset
    except Exception:
        native_reset = None

    remapped_inf = _InfStorageRemapper()

    def _reset_existing(ring: torch.Tensor, *, was_inf: bool = False) -> None:
        if lab_reset is not None:
            lab_reset(ring)
        if native_reset is not None:
            native_reset(ring)
        if lab_reset is None and native_reset is None and not was_inf and not ring.is_meta:
            _zero_tensor_safe(ring)

    def _do_reset(orig: Any, attr: str, ring: torch.Tensor) -> torch.Tensor:
        old_ring = ring
        was_inf = (not ring.is_meta) and ring.is_inference()
        if was_inf:
            _clear_ring_seeded_host_state(
                ring,
                ("gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2", "second_opt.vos.nvfp4_mlp"),
            )
            ring = _materialize_non_inference_ring(ring, orig=orig, attr=attr, zero=True)
            ring = remapped_inf.register(old_ring, ring, orig=orig, attr=attr, zero=True)
        _reset_existing(ring, was_inf=was_inf)
        return ring

    for mod in _iter_modules_by_id(raw):
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen_mods:
            continue
        seen_mods.add(oid)
        for attr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring"):
            ring = getattr(orig, attr, None)
            if isinstance(ring, torch.Tensor):
                rid = id(ring)
                remapped_r, already_seen = remapped_inf.lookup_with_status(ring)
                if remapped_r is not None:
                    # Preserve shared ring / `.detach()` aliasing across holders without double-counting,
                    # while still resetting distinct slices (`slab[0]` vs `slab[1]`) sharing one storage (`#1872-5b`).
                    _clear_ring_seeded_host_state(
                        ring,
                        ("gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2", "second_opt.vos.nvfp4_mlp"),
                    )
                    _rebind_ring_attr(orig, attr, remapped_r)
                    if not already_seen:
                        seen_rings.add(rid)
                        _reset_existing(remapped_r, was_inf=False)
                        seen_rings.add(id(remapped_r))
                        mlp_count += 1
                elif rid not in seen_rings:
                    seen_rings.add(rid)
                    new_r = _do_reset(orig, attr, ring)
                    seen_rings.add(id(new_r))
                    mlp_count += 1
        for attr in ("_wave7_qkv_amax_ring", "_nvfp4_qkv_amax_ring"):
            ring = getattr(orig, attr, None)
            if isinstance(ring, torch.Tensor):
                rid = id(ring)
                remapped_r, already_seen = remapped_inf.lookup_with_status(ring)
                if remapped_r is not None:
                    _clear_ring_seeded_host_state(
                        ring,
                        ("gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2", "second_opt.vos.nvfp4_mlp"),
                    )
                    _rebind_ring_attr(orig, attr, remapped_r)
                    if not already_seen:
                        seen_rings.add(rid)
                        _reset_existing(remapped_r, was_inf=False)
                        seen_rings.add(id(remapped_r))
                        qkv_count += 1
                elif rid not in seen_rings:
                    seen_rings.add(rid)
                    new_r = _do_reset(orig, attr, ring)
                    seen_rings.add(id(new_r))
                    qkv_count += 1

    # Sanitize any `inference_mode`-constructed S15 rings BEFORE delegating to `_s15_reset_all` (`#1804-3a` / `#1828-5a`),
    # keeping shared S15 ring holders (incl. `.detach()` aliases) aliased to ONE materialized non-inference storage (`#1872-5b`).
    s15_targets: list[tuple[Any, torch.Tensor]] = []
    seen_s15_mods: set[int] = set()
    remapped_s15_inf = _InfStorageRemapper()
    for mod in _iter_modules_by_id(raw):
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen_s15_mods:
            continue
        seen_s15_mods.add(oid)
        ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
        if isinstance(ring, torch.Tensor):
            rid = id(ring)
            remapped_s = remapped_s15_inf.lookup(ring)
            if remapped_s is None:
                remapped_s = remapped_inf.lookup(ring)
            if remapped_s is not None:
                _evict_s15_old_ring_keys(ring)
                _rebind_ring_attr(orig, "_s15_fp8_sdpa_amax_ring", remapped_s)
                ring = remapped_s
            elif rid not in seen_rings:
                if (not ring.is_meta) and ring.is_inference():
                    old_s15_r = ring
                    _clear_s15_ring_state_fallback(ring, orig=orig, attr="_s15_fp8_sdpa_amax_ring")
                    new_r = getattr(orig, "_s15_fp8_sdpa_amax_ring", ring)
                    new_r = remapped_s15_inf.register(
                        old_s15_r, new_r, orig=orig, attr="_s15_fp8_sdpa_amax_ring", zero=True
                    )
                    ring = new_r
            s15_targets.append((orig, ring))
    remapped_inf.clear()
    remapped_s15_inf.clear()

    s15_count = 0
    try:
        from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import reset_s15_amax_rings as _s15_reset_all
    except ImportError:
        _s15_reset_all = None

    use_s15_fallback = _s15_reset_all is None
    if _s15_reset_all is not None:
        try:
            s15_count = int(_s15_reset_all(raw))
        except TypeError as exc:
            if "unhashable" not in str(exc):
                raise
            use_s15_fallback = True
        else:
            if s15_targets:
                unique_s15 = len({id(r) for _, r in s15_targets})
                if s15_count > unique_s15:
                    s15_count = unique_s15
    if use_s15_fallback:
        # Track S15 side-state cleanup separately from NVFP4 `seen_rings` so an unhashable module sharing
        # one ring across NVFP4 & S15 still clears its S15 seeded mask / dS side-ring (`#1845-5b`).
        seen_s15_rings: set[int] = set()
        for orig, ring in s15_targets:
            rid_s15 = id(ring)
            if rid_s15 not in seen_s15_rings:
                seen_s15_rings.add(rid_s15)
                _clear_s15_ring_state_fallback(ring, orig=orig, attr="_s15_fp8_sdpa_amax_ring")
                s15_count += 1

    out = {"mlp_rings_reset": mlp_count, "qkv_rings_reset": qkv_count, "total": mlp_count + qkv_count + s15_count}
    if s15_count > 0:
        out["s15_rings_reset"] = s15_count
    return out


class _InfStorageRemapper:
    """Storage-keyed `inference_mode` ring remapper (`#1853-4b` / `#1872-5b`): preserves aliasing across
    identical tensors, `.detach()` aliases, and sub-views sharing an `untyped_storage()`, while holding
    strong refs to replaced originals and their storages until the full sweep finishes."""

    def __init__(self) -> None:
        self._by_storage: dict[
            tuple[int, int, str],
            tuple[torch.Tensor, dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype, bool, bool], torch.Tensor]],
        ] = {}
        self._kept_olds: list[Any] = []

    @staticmethod
    def _skey(t: torch.Tensor) -> tuple[int, int, str] | None:
        if t.is_meta:
            return None
        st = t.untyped_storage()
        return (int(st.data_ptr()), int(st.nbytes()), str(t.device))

    @staticmethod
    def _vkey(t: torch.Tensor) -> tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype, bool, bool]:
        return (int(t.storage_offset()), tuple(t.shape), tuple(t.stride()), t.dtype, bool(t.is_neg()), bool(t.is_conj()))

    def __bool__(self) -> bool:
        return bool(self._by_storage)

    def contains(self, t: torch.Tensor) -> bool:
        sk = self._skey(t)
        return sk is not None and sk in self._by_storage

    def lookup_with_status(self, t: torch.Tensor) -> tuple[torch.Tensor | None, bool]:
        sk = self._skey(t)
        if sk is None or sk not in self._by_storage:
            return None, False
        dst_u8, vcache = self._by_storage[sk]
        vk = self._vkey(t)
        if vk in vcache:
            return vcache[vk], True
        with torch.inference_mode(False), torch.no_grad():
            if dst_u8.numel() == 0:
                vw = torch.empty(t.shape, dtype=t.dtype, device=t.device)
            else:
                vw = torch.empty(0, dtype=t.dtype, device=t.device).set_(
                    dst_u8.untyped_storage(), t.storage_offset(), t.shape, t.stride()
                )
            if t.is_neg():
                vw = vw._neg_view()
            if t.is_conj():
                vw = vw.conj()
        vcache[vk] = vw
        return vw, False

    def lookup(self, t: torch.Tensor) -> torch.Tensor | None:
        return self.lookup_with_status(t)[0]

    def register(
        self,
        old_t: torch.Tensor,
        new_t: torch.Tensor,
        *,
        orig: Any = None,
        attr: str | None = None,
        zero: bool = False,
    ) -> torch.Tensor:
        sk = self._skey(old_t)
        if sk is None:
            return new_t
        orig_st = old_t.untyped_storage()
        self._kept_olds.append(old_t)
        self._kept_olds.append(orig_st)
        with torch.inference_mode(False), torch.no_grad():
            old_nb = int(orig_st.nbytes())
            new_st = new_t.untyped_storage()
            new_nb = int(new_st.nbytes())
            need_full_st = old_nb > 0 and (
                old_nb > new_nb
                or old_t.is_neg()
                or old_t.is_conj()
                or int(old_t.storage_offset()) != 0
                or not old_t.is_contiguous()
            )
            if need_full_st:
                src_u8 = torch.empty(0, dtype=torch.uint8, device=old_t.device).set_(orig_st, 0, (old_nb,), (1,))
                dst_u8 = src_u8.clone()
                vw = torch.empty(0, dtype=old_t.dtype, device=old_t.device).set_(
                    dst_u8.untyped_storage(), old_t.storage_offset(), old_t.shape, old_t.stride()
                )
                if zero:
                    _zero_tensor_safe(vw)
                if old_t.is_neg():
                    vw = vw._neg_view()
                if old_t.is_conj():
                    vw = vw.conj()
                new_t = vw
                if orig is not None and attr is not None:
                    _rebind_ring_attr(orig, attr, new_t)
            elif new_nb == 0:
                dst_u8 = torch.empty(0, dtype=torch.uint8, device=new_t.device)
            else:
                dst_u8 = torch.empty(0, dtype=torch.uint8, device=new_t.device).set_(new_st, 0, (new_nb,), (1,))
        self._by_storage[sk] = (dst_u8, {self._vkey(old_t): new_t})
        return new_t

    def clear(self) -> None:
        self._kept_olds.clear()


def _evict_s15_old_ring_keys(old_ring: torch.Tensor) -> None:
    """Evict `old_ring`'s S15 side-state keys without touching any other model's rings (`#1853-4a`)."""
    s15_mod = sys.modules.get("gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa")
    if s15_mod is None:
        return
    key_fn = getattr(s15_mod, "_s15_ring_key", None) or getattr(s15_mod, "_ring_key", None)
    if not callable(key_fn):
        return
    try:
        rk_old = key_fn(old_ring)
    except Exception:
        return
    if rk_old is None:
        return
    for dname in ("_S15_RING_SEEDED_MASK", "_S15_RING_SEEDED_VERSION", "_S15_DS_RINGS", "_RING_SEEDED_MASK"):
        d_obj = getattr(s15_mod, dname, None)
        if isinstance(d_obj, dict):
            d_obj.pop(rk_old, None)


def _clear_s15_ring_state_fallback(
    ring: torch.Tensor,
    *,
    orig: Any = None,
    attr: str | None = None,
) -> None:
    """Zero `ring` AND clear `fa3d_fused_fp8_sdpa` seeded bitmask, version table, & `dS` side-ring (`#1700-1` / `#1804-3a`)."""
    old_ring = ring
    ring = _materialize_non_inference_ring(ring, orig=orig, attr=attr, zero=True)
    s15_mod = sys.modules.get("gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa")
    if s15_mod is None:
        return
    clear_fn = getattr(s15_mod, "_s15_clear_overlapping_ring_host_state", None)
    if callable(clear_fn) and not ring.is_meta and not ring.is_inference():
        clear_fn(ring)
        if old_ring is not ring and not old_ring.is_inference():
            clear_fn(old_ring)
        elif old_ring is not ring:
            key_fn_old = getattr(s15_mod, "_s15_ring_key", None) or getattr(s15_mod, "_ring_key", None)
            if callable(key_fn_old):
                try:
                    rk_old = key_fn_old(old_ring)
                    for dname in ("_S15_RING_SEEDED_MASK", "_S15_RING_SEEDED_VERSION", "_S15_DS_RINGS", "_RING_SEEDED_MASK"):
                        d_obj = getattr(s15_mod, dname, None)
                        if isinstance(d_obj, dict):
                            d_obj.pop(rk_old, None)
                except Exception:
                    pass
        return
    key_fn = getattr(s15_mod, "_s15_ring_key", None) or getattr(s15_mod, "_ring_key", None)
    rks: list[Any] = []
    if callable(key_fn):
        for cand in (old_ring, ring):
            try:
                k_c = key_fn(cand)
                if k_c is not None and k_c not in rks:
                    rks.append(k_c)
            except Exception:
                pass
    mask_d = getattr(s15_mod, "_S15_RING_SEEDED_MASK", None)
    ver_d = getattr(s15_mod, "_S15_RING_SEEDED_VERSION", None)
    ds_d = getattr(s15_mod, "_S15_DS_RINGS", None)
    legacy_d = getattr(s15_mod, "_RING_SEEDED_MASK", None)
    cur_ver = 0 if (ring.is_meta or ring.is_inference()) else int(ring._version)
    # Never wipe unrelated models' live S15 state on a key miss (`#1845-5a`): only update entries matching `rks`.
    if isinstance(mask_d, dict):
        for rk in rks:
            if rk in mask_d:
                mask_d[rk] = 0
    if isinstance(ver_d, dict):
        for rk in rks:
            if rk in ver_d:
                ver_d[rk] = cur_ver
    if isinstance(ds_d, dict):
        for dk in rks:
            if dk in ds_d:
                ds = ds_d.get(dk)
                if isinstance(ds, torch.Tensor) and not ds.is_meta:
                    if ds.is_inference():
                        with torch.inference_mode(False):
                            ds_d[dk] = ds.detach().clone().zero_()
                    else:
                        ds.zero_()
    if isinstance(legacy_d, dict):
        for rk in rks:
            legacy_d.pop(rk, None)


def set_cooldown_bf16(
    model: nn.Module,
    *,
    enabled: bool = False,
    optimizer: Any = None,
    flush_okls: bool = True,
) -> dict[str, int]:
    """Toggle MXFP8 (`FP8Linear` / `FusedReLU2MXFP8MLP` / `FusedAsymKVHybridBlock`), NVFP4
    (`NVFP4ReLU2MLP` / `Wave6NVFP4ReLU2MLP` / native `_nvfp4_active`), Wave 7A / native `Q1` NVFP4
    QKV+O (`nvfp4_qkv_active` / `_nvfp4_qkv_active`), and cuDNN FP8 SDPA cleanly.

    Designed for Step-90% BF16 cooldown (`enabled=False`) with **0 Dynamo recompiles**:
      1. Calls `second_opt.vos.fp8_linear.set_fp8_enabled(raw_model, enabled)`.
      2. Performs a single `OptimizedModule`-deduped pass across Wave 6A MLPs, Wave 7A `Q1` QKV+O,
         & native `second_opt` NVFP4 MLP / `1716a62` QKV blocks, plus `set_cudnn_fp8_attn_enabled`
         and `set_s15_fp8_sdpa_enabled`, and synchronizes `.fp8_active` / `.fp8_attn_active` flags.
      3. When `flush_okls=True` and `optimizer is not None` (and transitioning to BF16), invokes
         `on_precision_switch()` / `request_refresh()` across optimizer sub-components (exact
         parity with `train_vos.py:2985-3006` + `6c29c46` `pre/post_aux_conv_opt`).
    """
    from second_opt.vos.fp8_linear import FP8Linear, set_fp8_enabled

    raw = _unwrap_model(model)
    flag = bool(enabled)
    try:
        fp8_toggled = int(set_fp8_enabled(raw, flag))
    except TypeError as exc:
        if "unhashable" not in str(exc):
            raise
        fp8_toggled = 0
        for mod in _iter_modules_by_id(raw):
            if isinstance(mod, FP8Linear):
                mod.fp8_enabled = flag
                fp8_toggled += 1

    nvfp4_toggled = 0
    nvfp4_qkv_toggled = 0

    try:
        from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP as _LabNVFP4MLP
    except ImportError:
        _LabNVFP4MLP = ()  # type: ignore[assignment,misc]
    try:
        from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import _Wave7BlockMixin as _LabW7BlockMixin
    except ImportError:
        _LabW7BlockMixin = ()  # type: ignore[assignment,misc]
    try:
        from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import reset_nvfp4_amax_ring as _lab_ring_reset
    except ImportError:
        _lab_ring_reset = None
    try:
        from second_opt.vos.nvfp4_mlp import reset_nvfp4_amax_ring as _native_ring_reset
    except ImportError:
        _native_ring_reset = None

    remapped_cd_inf = _InfStorageRemapper()

    def _reset_lab_ring(orig: Any, attr: str, ring: torch.Tensor) -> None:
        old_ring = ring
        remapped_r, already_seen = remapped_cd_inf.lookup_with_status(ring)
        if remapped_r is not None:
            _clear_ring_seeded_host_state(ring, ("gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2",))
            _rebind_ring_attr(orig, attr, remapped_r)
            if already_seen:
                return
            ring = remapped_r
            was_inf = False
        else:
            was_inf = (not ring.is_meta) and ring.is_inference()
            if was_inf:
                _clear_ring_seeded_host_state(ring, ("gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2",))
                ring = _materialize_non_inference_ring(ring, orig=orig, attr=attr, zero=True)
                ring = remapped_cd_inf.register(old_ring, ring, orig=orig, attr=attr, zero=True)
        if _lab_ring_reset is not None:
            _lab_ring_reset(ring)
        else:
            if not ring.is_meta and not was_inf:
                _zero_tensor_safe(ring)
            _clear_ring_seeded_host_state(ring, ("gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2",))

    def _reset_native_ring(orig: Any, attr: str, ring: torch.Tensor) -> None:
        old_ring = ring
        remapped_r, already_seen = remapped_cd_inf.lookup_with_status(ring)
        if remapped_r is not None:
            _clear_ring_seeded_host_state(ring, ("second_opt.vos.nvfp4_mlp",))
            _rebind_ring_attr(orig, attr, remapped_r)
            if already_seen:
                return
            ring = remapped_r
            was_inf = False
        else:
            was_inf = (not ring.is_meta) and ring.is_inference()
            if was_inf:
                _clear_ring_seeded_host_state(ring, ("second_opt.vos.nvfp4_mlp",))
                ring = _materialize_non_inference_ring(ring, orig=orig, attr=attr, zero=True)
                ring = remapped_cd_inf.register(old_ring, ring, orig=orig, attr=attr, zero=True)
        if _native_ring_reset is not None:
            _native_ring_reset(ring)
        else:
            if not ring.is_meta and not was_inf:
                _zero_tensor_safe(ring)
            _clear_ring_seeded_host_state(ring, ("second_opt.vos.nvfp4_mlp",))

    seen_nvfp4: set[int] = set()
    nvfp4_mods: list[Any] = []
    for mod in _iter_modules_by_id(raw):
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen_nvfp4:
            continue
        seen_nvfp4.add(oid)
        nvfp4_mods.append(orig)

        orig_d = getattr(orig, "__dict__", {}) or {}
        is_native_mlp = (
            ("_nvfp4_enabled" in orig_d or hasattr(type(orig), "_nvfp4_enabled"))
            and not isinstance(orig, _LabNVFP4MLP)
        )
        if is_native_mlp:
            if bool(getattr(orig, "_nvfp4_enabled", False)):
                was_n_en = bool(getattr(orig, "_nvfp4_active", True))
                if flag and (not was_n_en):
                    w6_n_ring = getattr(orig, "_nvfp4_wave6_amax_ring", None)
                    if isinstance(w6_n_ring, torch.Tensor):
                        _reset_lab_ring(orig, "_nvfp4_wave6_amax_ring", w6_n_ring)
                    n_ring = getattr(orig, "_nvfp4_amax_ring", None)
                    if isinstance(n_ring, torch.Tensor):
                        # Evict BOTH lab & native seeded-mask registries using the ORIGINAL `n_ring` BEFORE rebinding (`#1872-5a`)!
                        if (not n_ring.is_meta) and n_ring.is_inference():
                            _clear_ring_seeded_host_state(n_ring, ("second_opt.vos.nvfp4_mlp",))
                        _reset_lab_ring(orig, "_nvfp4_amax_ring", n_ring)
                        n_ring_now = getattr(orig, "_nvfp4_amax_ring", n_ring)
                        if isinstance(n_ring_now, torch.Tensor):
                            _reset_native_ring(orig, "_nvfp4_amax_ring", n_ring_now)
                # Commit active flag ONLY AFTER ring resets succeed so retries never skip resets (`#1872-5c`).
                orig._nvfp4_active = flag  # type: ignore[attr-defined]
                nvfp4_toggled += 1
        elif (
            isinstance(orig, _LabNVFP4MLP)
            or hasattr(orig, "_nvfp4_wave6_amax_ring")
            or ("nvfp4_active" in orig_d and not isinstance(orig, _LabW7BlockMixin))
        ):
            was_w6_en = bool(getattr(orig, "nvfp4_active", True))
            if flag and (not was_w6_en):
                for _rattr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring"):
                    _r = getattr(orig, _rattr, None)
                    if isinstance(_r, torch.Tensor):
                        _reset_lab_ring(orig, _rattr, _r)
            orig.nvfp4_active = flag  # type: ignore[attr-defined]
            nvfp4_toggled += 1

        if getattr(orig, "_wave7_q1_qkv_allowed", False):
            was_w7_en = bool(getattr(orig, "nvfp4_qkv_active", True))
            if flag and (not was_w7_en):
                w7_ring = getattr(orig, "_wave7_qkv_amax_ring", None)
                if isinstance(w7_ring, torch.Tensor):
                    _reset_lab_ring(orig, "_wave7_qkv_amax_ring", w7_ring)
            orig.nvfp4_qkv_active = flag  # type: ignore[attr-defined]
            nvfp4_qkv_toggled += 1
        elif getattr(orig, "_nvfp4_qkv_enabled", False):
            was_nq_en = bool(getattr(orig, "_nvfp4_qkv_active", True))
            if flag and (not was_nq_en):
                nq_ring = getattr(orig, "_nvfp4_qkv_amax_ring", None)
                if isinstance(nq_ring, torch.Tensor):
                    _reset_native_ring(orig, "_nvfp4_qkv_amax_ring", nq_ring)
            orig._nvfp4_qkv_active = flag  # type: ignore[attr-defined]
            nvfp4_qkv_toggled += 1

    # Pre-sanitize any `inference_mode`-constructed `_cudnn_fp8_ds_coef_state` AND zero normal non-inference
    # `_cudnn_fp8_ds_coef_state` on `False -> True` re-enable across BOTH hashable and unhashable modules (`#1828-5b` / `#1843-3`).
    seen_cdn_pre: set[int] = set()
    cdn_mods: list[Any] = []
    pre_cdn_active: list[tuple[Any, bool]] = []
    for mod in _iter_modules_by_id(raw):
        orig_c = mod
        while hasattr(orig_c, "_orig_mod"):
            orig_c = getattr(orig_c, "_orig_mod")
        if id(orig_c) in seen_cdn_pre:
            continue
        seen_cdn_pre.add(id(orig_c))
        if hasattr(orig_c, "cudnn_fp8_attn_active"):
            cdn_mods.append(orig_c)
            was_c_pre = bool(getattr(orig_c, "cudnn_fp8_attn_active"))
            pre_cdn_active.append((orig_c, was_c_pre))
            st = orig_c.__dict__.get("_cudnn_fp8_ds_coef_state", None)
            if not isinstance(st, torch.Tensor):
                st = getattr(orig_c, "_cudnn_fp8_ds_coef_state", None)
            if isinstance(st, torch.Tensor) and not st.is_meta:
                should_zero_c = bool(flag and (not was_c_pre))
                if st.is_inference():
                    remapped_st, _ = remapped_cd_inf.lookup_with_status(st)
                    if remapped_st is not None:
                        _rebind_ring_attr(orig_c, "_cudnn_fp8_ds_coef_state", remapped_st)
                        if should_zero_c:
                            _zero_tensor_safe(remapped_st)
                    else:
                        new_st = _materialize_non_inference_ring(
                            st, orig=orig_c, attr="_cudnn_fp8_ds_coef_state", zero=should_zero_c
                        )
                        remapped_cd_inf.register(
                            st, new_st, orig=orig_c, attr="_cudnn_fp8_ds_coef_state", zero=should_zero_c
                        )
                elif should_zero_c:
                    _zero_tensor_safe(st)

    cudnn_fp8_toggled = 0
    try:
        from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import set_cudnn_fp8_attn_enabled
    except ImportError:
        set_cudnn_fp8_attn_enabled = None  # type: ignore[assignment]
    if set_cudnn_fp8_attn_enabled is not None:
        try:
            cudnn_fp8_toggled = int(set_cudnn_fp8_attn_enabled(raw, flag))
        except (TypeError, RuntimeError) as exc:
            is_unhash = isinstance(exc, TypeError) and ("unhashable" in str(exc))
            is_overlap = isinstance(exc, RuntimeError) and ("more than one element" in str(exc))
            if not (is_unhash or is_overlap):
                raise
            for orig_c, was_c in pre_cdn_active:
                st = orig_c.__dict__.get("_cudnn_fp8_ds_coef_state", None)
                if not isinstance(st, torch.Tensor):
                    st = getattr(orig_c, "_cudnn_fp8_ds_coef_state", None)
                if flag and not was_c and isinstance(st, torch.Tensor) and not st.is_meta:
                    _materialize_non_inference_ring(st, orig=orig_c, attr="_cudnn_fp8_ds_coef_state", zero=True)
                orig_c.cudnn_fp8_attn_active = flag  # type: ignore[attr-defined]
                cudnn_fp8_toggled += 1

    # Pre-capture S15 module active states BEFORE invoking helper so execution failure never leaves half-flipped stale state (#1700-1).
    pre_s15: list[tuple[nn.Module, bool, bool, bool]] = []
    seen_s15_pre: set[int] = set()
    for mod in _iter_modules_by_id(raw):
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen_s15_pre:
            continue
        seen_s15_pre.add(oid)
        if hasattr(orig, "s15_fp8_sdpa_active"):
            has_use = hasattr(orig, "use_fp8_sdpa")
            pre_s15.append(
                (
                    orig,
                    bool(getattr(orig, "s15_fp8_sdpa_active", True)),
                    has_use,
                    bool(getattr(orig, "use_fp8_sdpa", False)) if has_use else False,
                )
            )
            if flag:
                s15_r_pre = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
                if isinstance(s15_r_pre, torch.Tensor) and (not s15_r_pre.is_meta):
                    remapped_s, already_seen_s = remapped_cd_inf.lookup_with_status(s15_r_pre)
                    if remapped_s is not None:
                        _evict_s15_old_ring_keys(s15_r_pre)
                        _rebind_ring_attr(orig, "_s15_fp8_sdpa_amax_ring", remapped_s)
                        if not already_seen_s and not bool(getattr(orig, "s15_fp8_sdpa_active", True)):
                            _zero_tensor_safe(remapped_s)
                    elif s15_r_pre.is_inference() and not bool(getattr(orig, "s15_fp8_sdpa_active", True)):
                        _clear_s15_ring_state_fallback(s15_r_pre, orig=orig, attr="_s15_fp8_sdpa_amax_ring")
                        new_s15_r = getattr(orig, "_s15_fp8_sdpa_amax_ring", s15_r_pre)
                        remapped_cd_inf.register(
                            s15_r_pre, new_s15_r, orig=orig, attr="_s15_fp8_sdpa_amax_ring", zero=True
                        )

    if remapped_cd_inf:
        # Unified post-materialization rebind sweep across ALL ring holders (`nvfp4_mods` + `cdn_mods` + `pre_s15`),
        # matching by storage identity so `.detach()` and view aliases stay aliased across active/inactive holders (`#1845-5c`/`#1872-5b`).
        for orig in nvfp4_mods:
            for _rattr in ("_nvfp4_wave6_amax_ring", "_nvfp4_amax_ring", "_wave7_qkv_amax_ring", "_nvfp4_qkv_amax_ring"):
                _r = getattr(orig, _rattr, None)
                if isinstance(_r, torch.Tensor):
                    _rm = remapped_cd_inf.lookup(_r)
                    if _rm is not None:
                        _clear_ring_seeded_host_state(
                            _r, ("gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2", "second_opt.vos.nvfp4_mlp")
                        )
                        _rebind_ring_attr(orig, _rattr, _rm)
        for orig_c in cdn_mods:
            _st = orig_c.__dict__.get("_cudnn_fp8_ds_coef_state", None)
            if not isinstance(_st, torch.Tensor):
                _st = getattr(orig_c, "_cudnn_fp8_ds_coef_state", None)
            if isinstance(_st, torch.Tensor):
                _rm_st = remapped_cd_inf.lookup(_st)
                if _rm_st is not None:
                    _rebind_ring_attr(orig_c, "_cudnn_fp8_ds_coef_state", _rm_st)
        for orig, _, _, _ in pre_s15:
            _sr = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
            if isinstance(_sr, torch.Tensor):
                _rm_sr = remapped_cd_inf.lookup(_sr)
                if _rm_sr is not None:
                    _evict_s15_old_ring_keys(_sr)
                    _rebind_ring_attr(orig, "_s15_fp8_sdpa_amax_ring", _rm_sr)
        remapped_cd_inf.clear()

    s15_fp8_sdpa_toggled = 0
    try:
        from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import set_s15_fp8_sdpa_enabled as _s15_set_en
    except ImportError:
        _s15_set_en = None
    use_s15_set_fallback = _s15_set_en is None
    if _s15_set_en is not None:
        try:
            s15_fp8_sdpa_toggled = int(_s15_set_en(raw, flag))
        except TypeError as exc:
            if "unhashable" in str(exc):
                use_s15_set_fallback = True
            else:
                for orig, was_s15, has_use, was_use in pre_s15:
                    orig.s15_fp8_sdpa_active = was_s15  # type: ignore[attr-defined]
                    if has_use:
                        orig.use_fp8_sdpa = was_use  # type: ignore[attr-defined]
                raise
        except Exception:
            for orig, was_s15, has_use, was_use in pre_s15:
                orig.s15_fp8_sdpa_active = was_s15  # type: ignore[attr-defined]
                if has_use:
                    orig.use_fp8_sdpa = was_use  # type: ignore[attr-defined]
            raise
    if use_s15_set_fallback:
        for orig, was_s15, _, _ in pre_s15:
            orig.s15_fp8_sdpa_active = flag  # type: ignore[attr-defined]
            if hasattr(orig, "_orig_s15_use_fp8_sdpa"):
                orig.use_fp8_sdpa = True if flag else bool(orig._orig_s15_use_fp8_sdpa)  # type: ignore[attr-defined]
            if flag and (not was_s15):
                s15_ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
                if isinstance(s15_ring, torch.Tensor):
                    _clear_s15_ring_state_fallback(s15_ring, orig=orig, attr="_s15_fp8_sdpa_amax_ring")
            s15_fp8_sdpa_toggled += 1

    # Ensure `fp8_active` / `fp8_attn_active` flags on patched blocks/MLPs/mixers stay in sync too
    for mod in _iter_modules_by_id(raw):
        if hasattr(mod, "fp8_active"):
            mod.fp8_active = flag
        if hasattr(mod, "fp8_attn_active"):
            mod.fp8_attn_active = flag

    okls_refreshed = 0
    if flush_okls and (not flag) and optimizer is not None:
        okls_refreshed = _flush_optimizer_curvature_on_precision_switch(optimizer)

    return {
        "fp8_toggled": fp8_toggled,
        "nvfp4_toggled": nvfp4_toggled,
        "nvfp4_qkv_toggled": nvfp4_qkv_toggled,
        "cudnn_fp8_toggled": cudnn_fp8_toggled,
        "s15_fp8_sdpa_toggled": s15_fp8_sdpa_toggled,
        "okls_refreshed": okls_refreshed,
    }


@contextlib.contextmanager
def ema_or_swa_eval_context(
    ema: Any,
    sigma: float | str | tuple[str | float, str | float, float] | None = None,
) -> Iterator[bool]:
    """Uniform `swap_in -> eval -> swap_out` context manager across `PowerModelEMA`, `ShardedPowerModelEMA`,
    `LateTailSWA`, and Gen 9 `HexaPowerEMASWA`.

    Yields `True` if shadow weights were swapped in, `False` if `ema is None` or SWA is not yet active.
    Always restores bit-exact live model weights on exit (including on exception).
    """
    if ema is None:
        yield False
        return

    # Gen 9 HexaPowerEMASWA exposes `eval_context(key)` + `blend_eval_context(a, b, alpha=...)`
    if hasattr(ema, "eval_context") and callable(getattr(ema, "eval_context")):
        swa_keys = set(getattr(ema, "swa_keys", ()))
        swa_counts = getattr(ema, "swa_counts", {})

        def _is_unstarted_swa(k: Any) -> bool:
            return isinstance(k, str) and (k in swa_keys) and int(swa_counts.get(k, 0)) == 0

        if isinstance(sigma, tuple) and len(sigma) == 3 and hasattr(ema, "blend_eval_context"):
            if _is_unstarted_swa(sigma[0]) or _is_unstarted_swa(sigma[1]):
                yield False
                return
            with ema.blend_eval_context(sigma[0], sigma[1], alpha=float(sigma[2])) as swapped:
                yield bool(swapped)
            return
        eff_key: Any = sigma
        if eff_key is None:
            avail = list(ema.available_keys()) if hasattr(ema, "available_keys") else []
            sigmas = list(getattr(ema, "sigmas", []))
            if "ema_0.030" in avail:
                eff_key = "ema_0.030"
            elif sigmas:
                eff_key = sigmas[len(sigmas) // 2]
            elif avail:
                eff_key = avail[0]
            else:
                yield False
                return
        if _is_unstarted_swa(eff_key):
            yield False
            return
        with ema.eval_context(eff_key) as swapped:
            yield bool(swapped)
        return

    # LateTailSWA exposes `swap_in() -> bool` + `swap_out()` (not a context manager)
    if hasattr(ema, "swap_out") and callable(getattr(ema, "swap_out")):
        swapped = bool(ema.swap_in())
        try:
            yield swapped
        finally:
            if swapped:
                ema.swap_out()
        return

    # PowerModelEMA / ShardedPowerModelEMA expose contextmanager `swap_in(sigma)`
    if hasattr(ema, "swap_in") and callable(getattr(ema, "swap_in")):
        eff_sigma = sigma
        if eff_sigma is None:
            sigmas = getattr(ema, "sigmas", None)
            if sigmas:
                eff_sigma = sigmas[len(sigmas) // 2]
            else:
                raise ValueError("ema_or_swa_eval_context requires `sigma` when ema.sigmas is empty")
        with ema.swap_in(eff_sigma):
            yield True
        return

    yield False


class NativeTrainVOSEMAAdapter:
    """`train_vos.py`-compatible view of walnut's EMA/SWA averagers (#933-1, #1054, #1148).

    Native `train_vos.py` reads `ema.decays` / `ema.eval_keys`, calls `with ema.swap_in(key[, invalidate_cache_fn=])`,
    `ema.update(step, progress=...)`, and `ema.apply_ema_prox_(w)`:
      - `HexaPowerEMASWA`: `swap_in` returns `None` (not a context manager) -> wrapped.
      - `LateTailSWA`: `swap_in` takes no key -> wrapped.
      - `ShardedPowerModelEMA`: already native-compatible except `apply_ema_prox_`, whose native fallback lerps
        owner shards only (no re-broadcast, stale Hyena eval caches) -> adds a synced `apply_ema_prox_`.
    Every other attribute is forwarded to the wrapped object.
    """

    def __init__(self, ema: Any, model: nn.Module | None = None) -> None:
        object.__setattr__(self, "_ema", ema)
        object.__setattr__(self, "_kind", _native_ema_kind(ema))
        # Only used for Hyena eval-cache invalidation with pre-#1153 sharded averagers lacking `_model`.
        object.__setattr__(self, "_model_ref", model if model is not None else getattr(ema, "_model", None))

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_ema"), name)

    @property
    def wrapped(self) -> Any:
        return self._ema

    @property
    def decays(self) -> list[Any]:
        # Float EMA keys only (native uses `min(ema.decays)` as the fast shadow for prox pulls).
        if self._kind == "hexa":
            return [float(s) for s in self._ema.sigmas]
        if self._kind == "sharded":
            return list(self._ema.decays)
        return []

    @property
    def eval_keys(self) -> list[Any]:
        if self._kind == "hexa":
            keys: list[Any] = [float(s) for s in self._ema.sigmas]
            counts = getattr(self._ema, "swa_counts", {})
            shadows = getattr(self._ema, "swa_shadows", {})
            keys.extend(k for k in self._ema.swa_keys if counts.get(k, 0) > 0 and shadows.get(k) is not None)
            return keys
        if self._kind == "sharded":
            ema = self._ema
            if hasattr(ema, "eval_keys"):
                return list(ema.eval_keys)
            # Pre-#1153 `ShardedPowerModelEMA` (no `eval_keys`): sigmas + the single SWA slot once it has samples.
            keys = [float(s) for s in ema.decays]
            if getattr(ema, "swa_shadow", None) is not None and int(getattr(ema, "_swa_count", 0)) > 0:
                keys.append("swa")
            return keys
        return ["swa"] if bool(getattr(self._ema, "is_active", False)) else []

    def _is_swapped(self) -> bool:
        ema = self._ema
        # `ShardedPowerModelEMA.swap_in` keeps its backup in generator locals (no `_swapped_in`/`_backup`), so the
        # adapter records the sharded swap depth ON THE AVERAGER (shared by every adapter wrapping it) (#1177).
        if int(getattr(ema, _SHARDED_SWAP_DEPTH_ATTR, 0)) > 0:
            return True
        return bool(getattr(ema, "_swapped_in", False)) or getattr(ema, "_backup", None) is not None

    @contextlib.contextmanager
    def swap_in(self, key: Any = None, invalidate_cache_fn: Callable[[], Any] | None = None) -> Iterator[bool]:
        ema = self._ema
        if self._kind == "sharded":
            native_invalidate = _accepts_kwarg(ema.swap_in, "invalidate_cache_fn")
            # Pre-#1153 `swap_in(sigma)` has no `invalidate_cache_fn=`: invalidate around the swap ourselves.
            own_invalidate = invalidate_cache_fn is not None and not native_invalidate
            try:
                cm = ema.swap_in(key, invalidate_cache_fn=invalidate_cache_fn) if native_invalidate else ema.swap_in(key)
                with cm:
                    depth = int(getattr(ema, _SHARDED_SWAP_DEPTH_ATTR, 0))
                    setattr(ema, _SHARDED_SWAP_DEPTH_ATTR, depth + 1)
                    try:
                        if own_invalidate:
                            invalidate_cache_fn()
                        yield True
                    finally:
                        setattr(ema, _SHARDED_SWAP_DEPTH_ATTR, depth)
            finally:
                if own_invalidate:
                    invalidate_cache_fn()
            return
        was_swapped = self._is_swapped()
        try:
            if self._kind == "hexa":
                ema.swap_in(key)
                swapped = True
            else:
                swapped = bool(ema.swap_in())
        except BaseException:
            # Roll back ONLY a partial swap this call installed: a rejected nested swap must never undo the
            # active outer swap (#1148), and a rollback error must not mask the primary failure.
            if not was_swapped and self._is_swapped():
                try:
                    ema.swap_out()
                except BaseException:
                    pass
            raise
        try:
            if invalidate_cache_fn is not None:
                invalidate_cache_fn()
            yield swapped
        finally:
            if swapped:
                ema.swap_out()
            if invalidate_cache_fn is not None:
                invalidate_cache_fn()

    def update(self, step: int, progress: float | None = None) -> Any:
        if self._kind == "hexa" or (self._kind == "sharded" and _accepts_kwarg(self._ema.update, "progress")):
            return self._ema.update(int(step), progress=progress)
        # LateTailSWA and pre-#1153 `ShardedPowerModelEMA.update(step)` take no `progress`.
        return self._ema.update(int(step))

    @torch.no_grad()
    def apply_ema_prox_(self, w_pull: float) -> None:
        """Pull live weights toward the fastest EMA shadow `p <- p + w * (shadow_fast - p)` on EVERY rank.

        Each rank lerps only the params it owns toward its local shadow, then the averager's own sharded
        reconstruction re-broadcasts owner values and Hyena eval caches are invalidated. Owned params are backed
        up first and restored if reconstruction fails, so a comm/validation failure never leaves ranks diverged.
        """
        if self._kind not in ("hexa", "sharded") or not self.decays or float(w_pull) <= 0.0:
            return
        ema = self._ema
        if self._is_swapped():
            raise RuntimeError("apply_ema_prox_ called while an EMA shadow is swapped in")
        ema._refresh_plan_ptrs_if_needed()
        fast = min(self.decays)
        if self._kind == "hexa":
            sh_list = ema._resolve_shadow_list(fast)
        else:
            # Present only in opt_ema bundles newer than #1153; older HEADs
            # lack it and their sharding is always reconstructible.
            validate = getattr(ema, "_validate_reconstructible_sharding", None)
            if callable(validate):
                validate()
            sh_list = ema.shadows[float(fast)]
        local = list(ema._local_params)
        backup = [lp.detach().clone() for lp in local]
        try:
            for lp, sh_t in zip(local, sh_list):
                lp.lerp_(sh_t.to(dtype=lp.dtype), float(w_pull))
            if self._kind == "hexa":
                ema._reconstruct_sharded_matrices_()
                ema._invalidate_model_eval_caches()
            else:
                if getattr(ema, "shard_ema", False):
                    ema._sync_sharded_params_fp32()
                inval = getattr(ema, "_invalidate_model_eval_cache", None)
                if callable(inval):
                    inval(None)
                else:
                    # Pre-#1153 averager has no model handle: invalidate via the tracked params' owner modules.
                    _invalidate_hyena_eval_caches(self.__dict__.get("_model_ref"))
        except BaseException:
            for lp, b in zip(local, backup):
                lp.copy_(b)
            raise


_SHARDED_SWAP_DEPTH_ATTR = "_walnut_native_swap_depth"


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _invalidate_hyena_eval_caches(model: Any) -> None:
    """Mirror of `ShardedPowerModelEMA._invalidate_model_eval_cache(None)` for averagers without a model handle."""
    if model is None:
        return
    try:
        from second_opt.vos.hyena_nd import invalidate_eval_filter_cache
    except ImportError:
        invalidate_eval_filter_cache = None  # type: ignore[assignment]
    if invalidate_eval_filter_cache is not None:
        try:
            invalidate_eval_filter_cache(model)
        except TypeError as exc:
            if "unhashable" not in str(exc):
                raise
    for mod in _iter_modules_by_id(model):
        for attr in ("invalidate_eval_filter_cache", "clear_eval_filter_cache"):
            m_fn = getattr(mod, attr, None)
            if callable(m_fn):
                m_fn()


def _native_ema_kind(ema: Any) -> str:
    if hasattr(ema, "sigmas") and hasattr(ema, "swa_keys") and hasattr(ema, "swap_out"):
        return "hexa"
    if hasattr(ema, "swap_out") and not hasattr(ema, "decays"):
        return "late_tail"
    if hasattr(ema, "shadows") and hasattr(ema, "decays") and hasattr(ema, "_sync_sharded_params_fp32"):
        return "sharded"
    return "native"


def wrap_ema_for_native_train_vos(ema: Any, model: nn.Module | None = None) -> Any:
    """Return an object honoring native `train_vos.py`'s EMA contract (pass-through for native-compatible EMAs)."""
    if ema is None or isinstance(ema, NativeTrainVOSEMAAdapter):
        return ema
    return NativeTrainVOSEMAAdapter(ema, model=model) if _native_ema_kind(ema) != "native" else ema


@dataclass
class WalnutStackHandle:
    """Unified handle returned by `apply_walnut_speedup_stack` and `build_walnut_training_stack`."""

    model: nn.Module
    raw_model: nn.Module
    criterion: Any = None
    optimizer: Any = None
    zclip: Any = None
    ema: Any = None
    partition: Any = None
    sharding: Any = None
    ddp_zclip_hook: Any = None
    preset: str = "custom"
    features: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def native_train_vos_ema(self) -> Any:
        """`self.ema` wrapped for native `train_vos.py` (`.decays`, `.eval_keys`, `with swap_in(key)`, `update`)."""
        return wrap_ema_for_native_train_vos(self.ema, model=self.raw_model)

    def attach_ddp_bf16_zclip_hook(
        self,
        ddp_model: Any,
        *,
        process_group: Any | None = None,
        deterministic_norm: bool = False,
    ) -> Any:
        """Register Gen 9A zero-read DDP BF16 `all_reduce` + ZClip norm comm hook on `ddp_model`."""
        from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
            patch_zclip_with_ddp_hook,
            register_gen9_bf16_zclip_hook,
        )

        state = register_gen9_bf16_zclip_hook(
            ddp_model,
            self.raw_model,
            zclip=self.zclip,
            process_group=process_group,
            deterministic_norm=bool(deterministic_norm),
        )
        if self.zclip is not None:
            patch_zclip_with_ddp_hook(self.zclip, state)
        self.ddp_zclip_hook = state
        self.meta["ddp_bf16_zclip_hook"] = {
            "armed": True,
            "attached": True,
            "expected_trainable_numel": int(state.expected_trainable_numel),
            "deterministic_norm": bool(deterministic_norm),
        }
        return state

    def set_cooldown_bf16(
        self,
        *,
        enabled: bool = False,
        flush_okls: bool = True,
    ) -> dict[str, int]:
        return set_cooldown_bf16(
            self.raw_model,
            enabled=enabled,
            optimizer=self.optimizer,
            flush_okls=flush_okls,
        )

    def reset_nvfp4_amax_rings(self) -> dict[str, int]:
        """Reset all Wave-6A/Wave-7A/native NVFP4 delayed-amax rings (call on ProgRes resolution switch!)."""
        return reset_nvfp4_amax_rings(self.raw_model)

    def set_gluon_sm103_enabled(self, enabled: bool) -> int:
        """Toggle Stage-2 Blackwell `sm_103` Gluon acceleration on patched trunk/Hyena modules (safe no-op if unpatched)."""
        try:
            from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import set_gluon_sm103_enabled

            return int(set_gluon_sm103_enabled(self.raw_model, bool(enabled)))
        except Exception:
            return 0

    def eval_guard(self, *, extra_modules: Sequence[nn.Module] = ()) -> Any:
        return eval_eager_guard(self.raw_model, extra_modules=extra_modules)

    def ema_context(self, sigma: float | str | None = None) -> Any:
        return ema_or_swa_eval_context(self.ema, sigma=sigma)

    def set_sprint_active(self, active: bool = False) -> bool:
        """Toggle `SPRINT-VOS` token dropping (call with `active=False` for final 20% dense cooldown; 0 recompiles)."""
        try:
            from gb300_speedup_lab.compile_stem.sprint_vos import set_sprint_active

            return bool(set_sprint_active(self.raw_model, bool(active)))
        except Exception:
            return False

    def trunk_cg_stats(self) -> dict[str, Any]:
        """Return `TrunkCUDAGraph` capture/replay/eviction telemetry (safe no-op if not enabled)."""
        try:
            from gb300_speedup_lab.compile_stem.trunk_cudagraph import get_trunk_cudagraph_stats

            return dict(get_trunk_cudagraph_stats(self.raw_model))
        except Exception:
            return {"enabled": False, "active_stages": 0, "active_block_graphs": 0}

    def clear_trunk_graphs(self) -> int:
        """Release all captured `TrunkCUDAGraph` pools cleanly (returns freed block graph count)."""
        try:
            from gb300_speedup_lab.compile_stem.trunk_cudagraph import clear_trunk_graphs

            return int(clear_trunk_graphs(self.raw_model))
        except Exception:
            return 0

    def sprint_cudnn_fp8_context(self) -> Any:
        """Scoped context enabling `cuDNN 9.26 FP8 SDPA` inside `SPRINT-VOS` sparse `'A'` blocks."""
        active = ("sprint_vos" in self.features) and ("cudnn_fp8_sdpa" in self.features)
        return sprint_cudnn_fp8_context(enabled=active)


def _model_has_fp8_linears(raw_model: nn.Module) -> bool:
    from second_opt.vos.fp8_linear import FP8Linear

    return any(isinstance(m, FP8Linear) for m in _iter_modules_by_id(raw_model))


def _fa3d_sparse_post_qkv_with_sdpa_override(
    mixer: Any,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L_sub: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
    attn_mask: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_kv: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Mirror `sprint_vos._fa3d_sparse_post_qkv` while honoring `mixer._sdpa_override` (`cuDNN 9.26 FP8 SDPA`)."""
    from gb300_speedup_lab.compile_stem import sprint_vos as _sv_mod

    q = q_flat.view(B, L_sub, mixer.n_heads, mixer.head_dim)
    k = k_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)
    v = v_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)

    use_triton = (mixer.backend != "pytorch") and bool(_sv_mod._HAS_TRITON) and q.is_cuda
    if mixer.use_3d_rope and cos_sub is not None and sin_sub is not None:
        q = _sv_mod.apply_batched_norm_and_rope(
            q, mixer.q_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = _sv_mod.apply_batched_norm_and_rope(
            k, mixer.k_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
    elif mixer.use_qk_norm:
        q = _sv_mod.apply_batched_norm_and_rope(
            q, mixer.q_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = _sv_mod.apply_batched_norm_and_rope(
            k, mixer.k_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )

    used_v_resid_lambda = False
    if v0_resid is not None and v0_resid.shape == v.shape:
        if v_resid_lambda is None:
            v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
        else:
            used_v_resid_lambda = True
            if isinstance(v_resid_lambda, torch.Tensor):
                lam = torch.sigmoid(v_resid_lambda.float())
                if lam.ndim == 0:
                    lam = lam.view(1, 1, 1, 1)
                elif lam.ndim == 1:
                    lam = lam.view(1, 1, mixer.n_kv_heads if lam.shape[0] == mixer.n_kv_heads else 1, 1)
            else:
                lam = torch.sigmoid(
                    torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                ).view(1, 1, 1, 1)
            v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

    q_sdpa = q.transpose(1, 2)
    k_sdpa = k.transpose(1, 2)
    v_sdpa = v.transpose(1, 2)
    causal_flag = bool(mixer.is_causal) and (attn_mask is None)
    sdpa_override = getattr(mixer, "_sdpa_override", None)
    if sdpa_override is not None:
        attn_out = sdpa_override(
            mixer,
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=causal_flag,
            enable_gqa=mixer.enable_gqa,
        )
    else:
        attn_out = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=causal_flag,
            enable_gqa=mixer.enable_gqa,
        )

    attn_out = attn_out.transpose(1, 2).reshape(B, L_sub, mixer.d_attn)
    out = mixer.wo(attn_out) if mixer.wo is not None else attn_out
    if (
        not used_v_resid_lambda
        and isinstance(v_resid_lambda, torch.Tensor)
        and v_resid_lambda.requires_grad
    ):
        out = out + (v_resid_lambda.sum().to(dtype=out.dtype) * 0.0)
    return out, ((k, v) if return_kv else None)


@contextlib.contextmanager
def sprint_cudnn_fp8_context(enabled: bool = True) -> Iterator[None]:
    """Scoped bridge routing `SPRINT-VOS` sparse `'A'` blocks through `mixer._sdpa_override` (`cuDNN 9.26 FP8 SDPA`).

    Guarantees exact restoration of `sprint_vos._fa3d_sparse_post_qkv` and
    `trunk_cudagraph._fa3d_sparse_post_qkv` on exit (zero permanent monkeypatching).
    """
    if not enabled:
        yield
        return
    from gb300_speedup_lab.compile_stem import sprint_vos as _sv_mod
    from gb300_speedup_lab.compile_stem import trunk_cudagraph as _tcg_mod

    orig_sv = _sv_mod._fa3d_sparse_post_qkv
    orig_cg = _tcg_mod._fa3d_sparse_post_qkv
    _sv_mod._fa3d_sparse_post_qkv = _fa3d_sparse_post_qkv_with_sdpa_override  # type: ignore[assignment]
    _tcg_mod._fa3d_sparse_post_qkv = _fa3d_sparse_post_qkv_with_sdpa_override  # type: ignore[assignment]
    try:
        yield
    finally:
        _sv_mod._fa3d_sparse_post_qkv = orig_sv  # type: ignore[assignment]
        _tcg_mod._fa3d_sparse_post_qkv = orig_cg  # type: ignore[assignment]


_FUSED_ASYMKV_NORM2_NVFP4_CLS: type[Any] | None = None


def _get_fused_asymkv_norm2_nvfp4_cls() -> type[Any]:
    """Return the composed `FusedAsymKVHybridBlock + FusedNorm2NVFP4HybridBlock` class (cached singleton)."""
    global _FUSED_ASYMKV_NORM2_NVFP4_CLS
    if _FUSED_ASYMKV_NORM2_NVFP4_CLS is None:
        from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVHybridBlock
        from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import FusedNorm2NVFP4HybridBlock

        class _FusedAsymKVNorm2NVFP4HybridBlock(FusedAsymKVHybridBlock, FusedNorm2NVFP4HybridBlock):
            """Composes `FusedAsymKVHybridBlock` (`norm1+AsymKV MXFP8`) with `FusedNorm2NVFP4HybridBlock` (`norm2->NVFP4`)."""

            _run_norm2_mlp = FusedNorm2NVFP4HybridBlock._run_norm2_mlp

        _FUSED_ASYMKV_NORM2_NVFP4_CLS = _FusedAsymKVNorm2NVFP4HybridBlock
    return _FUSED_ASYMKV_NORM2_NVFP4_CLS


def _upgrade_asymkv_nvfp4_blocks(model: nn.Module) -> int:
    """Restore fused `norm2->NVFP4` on `FusedAsymKVHybridBlock` blocks carrying `NVFP4ReLU2MLP` (idempotent)."""
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVHybridBlock
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP

    target_cls = _get_fused_asymkv_norm2_nvfp4_cls()
    upgraded = 0
    for mod in _iter_modules_by_id(model):
        if isinstance(mod, FusedAsymKVHybridBlock) and isinstance(getattr(mod, "mlp", None), NVFP4ReLU2MLP):
            if not isinstance(mod, target_cls):
                mod.__class__ = target_cls
            upgraded += 1
    return upgraded


def _resolve_nvfp4_min_m(feat_list: Sequence[str], nvfp4_min_m: int | None) -> int:
    if nvfp4_min_m is not None:
        return int(nvfp4_min_m)
    if "gen9_q1_v2_hybrid" in feat_list:
        return 8000
    if (
        ("nvfp4_mlp" in feat_list or "wave7_q1_nvfp4_qkv" in feat_list)
        and ("sprint_vos" in feat_list or "asymkv_fused_mxfp8" in feat_list or "wave7_q1_nvfp4_qkv" in feat_list)
    ):
        return 10000
    return 20000


def _resolve_cg_capacities(
    preset: str | None,
    trunk_cg_max_stages: int | None,
    loss_cg_max_entries: int | None,
    *,
    t_len: int = 8,
) -> tuple[int, int]:
    is_t16 = (str(preset or "").strip().lower() in _T16_INTERLEAVE_PRESETS) or (int(t_len) >= 16)
    eff_trunk = int(trunk_cg_max_stages) if trunk_cg_max_stages is not None else (2 if is_t16 else 1)
    eff_loss = int(loss_cg_max_entries) if loss_cg_max_entries is not None else (4 if is_t16 else 2)
    return max(1, eff_trunk), max(1, eff_loss)


def _apply_nvfp4_with_min_m(
    raw_model: nn.Module,
    *,
    min_m: int = 20000,
    skip_last_n_blocks: int = 1,
) -> dict[str, int]:
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4

    return patch_vos_mlp_nvfp4(
        raw_model,
        skip_last_n_blocks=int(skip_last_n_blocks),
        use_rht=True,
        use_bwd_sr=True,
        min_m=int(min_m),
    )


def _model_has_ptr_dist_bank(raw_model: nn.Module) -> bool:
    for mod in _iter_modules_by_id(raw_model):
        orig = getattr(mod, "_orig_mod", mod)
        if bool(getattr(orig, "use_ptr_dist_bank", False)):
            return True
    return False


def _set_native_crossblock_l2(raw_model: nn.Module, enabled: bool) -> int:
    """Sync live `1716a62` `CorrHyena4DV3._enable_crossblock_l2` with the active preset's trunk blocks."""
    try:
        from second_opt.vos.nvfp4_qkv import set_crossblock_l2_enabled

        return int(set_crossblock_l2_enabled(raw_model, bool(enabled)))
    except Exception:
        count = 0
        for mod in _iter_modules_by_id(raw_model):
            orig = getattr(mod, "_orig_mod", mod)
            if hasattr(orig, "_enable_crossblock_l2"):
                setattr(orig, "_enable_crossblock_l2", bool(enabled))
                count += 1
        return count


def apply_walnut_pre_opt_stack(
    model: nn.Module,
    *,
    preset: str | None = "s9_lossless",
    features: Sequence[str] | str | None = None,
    fp8_enabled: bool = True,
    nvfp4_min_m: int | None = None,
    nvfp4_skip_last_n: int = 1,
) -> dict[str, Any]:
    """Apply pre-partition model patches (`pre_fp8` -> MXFP8 conversion -> `fp8` -> `post_fp8_pre_partition`).

    Call this BEFORE `partition_vos_model` / `create_vos_optimizer` when integrating parameter-mutating
    presets (`s9_ult2_nvfp4_cudnn_fp8`, `s9_sprint_2h2g4a`, `s9_sprint_2h4g2a`, `a12_sprint_ps4x_swa`,
    `a12b_sprint_ps4x_swa`, `s6_rmsnorm2d`, `a2_nvfp4`, `a5_tier2_swa`) into an existing `train_vos.py` setup.
    For ALL Gen 8B (`s14_lossless`, `s14_q1_ult3`, `s14_q1_ult5_t16`, `gen8b_ddp_l2_nocg`, `gen8b_ddp_q1_nocg`),
    Gen 7 Wave-5 (`s10_*`), `s9_lossless`, `s9_asymkv_champ`, and `s6_lossless` presets, this step is
    optional — `apply_walnut_speedup_stack(...)` runs everything in 1 call!
    """
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8

    raw = _unwrap_model(model)
    feat_list = resolve_preset_features(preset=preset, features=features)
    eff_nvfp4_min_m = _resolve_nvfp4_min_m(feat_list, nvfp4_min_m)
    eff_skip_last_n = int(nvfp4_skip_last_n)
    already: set[str] = set(getattr(raw, "_walnut_pre_opt_applied", set()))
    prev_meta: dict[str, Any] = dict(getattr(raw, "_walnut_pre_opt_meta", {}))

    # Only run un-applied pre-opt features (strict idempotency, preserving prior pre-opt metadata!)
    pending = [f for f in feat_list if f not in already]
    pending_wired = [f for f in pending if f not in _WALNUT_LOCAL_FEATURES]
    ctx = SpeedupContext(enabled=pending_wired, model=raw, meta=prev_meta)

    # 1. pre_fp8
    applied_pre = apply_stage("pre_fp8", ctx)
    raw = ctx.model

    # 2. MXFP8 trunk conversion (skip if already converted by caller)
    fp8_converted = 0
    if fp8_enabled and not _model_has_fp8_linears(raw):
        min_dim = int(getattr(getattr(raw, "config", None), "min_matrix_dim", 512))
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=min_dim,
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        conv_info = convert_vos_trunk_to_fp8(raw, fp8_cfg)
        fp8_converted = int(conv_info.get("converted", 0))

    # 3. fp8 stage (honor nvfp4_min_m, nvfp4_skip_last_n, Gen 9 MXFP8-v2 / Q1-v2 Hybrid, Wave-6A NVFP4 ReLU2, AsymKV MRO, & FP8 SDPA!)
    applied_fp8: list[str] = []
    has_asymkv_any = ("asymkv_fused_mxfp8" in feat_list) or ("asymkv_fa3d" in feat_list)
    has_nvfp4_w6 = "nvfp4_fused_relu2_wave6" in feat_list
    for f in (
        "fused_relu2_mxfp8",
        "nvfp4_mlp",
        "nvfp4_mlp_m10k",
        "fused_rmsnorm_qkv_mxfp8",
        "nvfp4_fused_rmsnorm",
        "fa3d_fused_prep",
        "asymkv_fused_mxfp8",
        "nvfp4_fused_relu2_wave6",
        "gen9_mxfp8_v2",
        "gen9_q1_v2_hybrid",
        "cudnn_fp8_sdpa",
        "fa3d_fused_fp8_sdpa",
        "triton_fp8_fa",
    ):
        if f not in pending:
            continue
        if f == "nvfp4_mlp":
            ctx.meta["nvfp4_mlp"] = _apply_nvfp4_with_min_m(
                raw, min_m=eff_nvfp4_min_m, skip_last_n_blocks=eff_skip_last_n
            )
        elif f == "nvfp4_mlp_m10k":
            ctx.meta["nvfp4_mlp_m10k"] = _apply_nvfp4_with_min_m(
                raw, min_m=10000, skip_last_n_blocks=eff_skip_last_n
            )
        elif f == "gen9_mxfp8_v2":
            from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import patch_trunk_gen9_q1_v2

            ctx.meta["gen9_mxfp8_v2"] = patch_trunk_gen9_q1_v2(
                raw,
                patch_nvfp4_mlp_fast=False,
                patch_mxfp8_v2=True,
                patch_fp8_linears=True,
            )
        elif f == "gen9_q1_v2_hybrid":
            from second_opt.vos import nvfp4_mlp as _nvfp4_mlp_mod
            from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp, seed_nvfp4_sr_rank
            from second_opt.vos.nvfp4_qkv import enable_nvfp4_qkv

            from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import patch_trunk_gen9_q1_v2

            # Never overwrite an already-seeded per-rank SR RNG, and honor distributed rank on 8-GPU DDP!
            if not bool(getattr(_nvfp4_mlp_mod, "_SR_RANK_SEEDED", False)):
                sr_rank = (
                    int(torch.distributed.get_rank())
                    if torch.distributed.is_available() and torch.distributed.is_initialized()
                    else 0
                )
                seed_nvfp4_sr_rank(sr_rank, 42)
            mlp_info = enable_nvfp4_mlp(
                raw,
                skip_last_n_blocks=eff_skip_last_n,
                min_m=eff_nvfp4_min_m,
                use_rht=True,
                use_bwd_sr=True,
            )
            qkv_info = enable_nvfp4_qkv(
                raw,
                skip_first_n_blocks=1,
                skip_last_n_blocks=eff_skip_last_n,
                min_m=eff_nvfp4_min_m,
                use_rht=True,
                use_bwd_sr=True,
                use_delayed_amax=True,
            )
            g9_info = patch_trunk_gen9_q1_v2(
                raw,
                nvfp4_min_m=eff_nvfp4_min_m,
                nvfp4_qkv_skip_kinds=("A",),
                patch_nvfp4_mlp_fast=True,
                patch_mxfp8_v2=True,
                patch_fp8_linears=True,
            )
            ctx.meta["gen9_q1_v2_hybrid"] = {
                "nvfp4_mlp": mlp_info,
                "nvfp4_qkv": qkv_info,
                "gen9_q1_v2": g9_info,
            }
        elif f == "cudnn_fp8_sdpa" and has_asymkv_any:
            from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
                STATIC_ASYM_KV_LS,
                STATIC_TRAIN_LS,
                patch_fa3d_cudnn_fp8,
            )

            # Unlock BOTH (8200, 2824) [512^2 T=8 AsymKV] AND (16392, 4872) [512^2 T=16 AsymKV]!
            ctx.meta["cudnn_fp8_sdpa"] = patch_fa3d_cudnn_fp8(
                raw,
                static_train_ls=STATIC_TRAIN_LS,
                static_kv_ls=STATIC_ASYM_KV_LS | frozenset({2824}),
            )
        else:
            sub_ctx = SpeedupContext(enabled=[f], model=raw, meta=ctx.meta)
            apply_stage("fp8", sub_ctx)
        applied_fp8.append(f)

    # Restore Wave-4/5 fused `norm2->NVFP4` MRO ONLY when Wave-6A `nvfp4_fused_relu2_wave6` is NOT active
    # (Wave-6A already upgrades `FusedAsymKVHybridBlock` -> `Wave6FusedAsymKVNorm2NVFP4HybridBlock`!).
    if ("asymkv_fused_mxfp8" in feat_list) and ("nvfp4_fused_rmsnorm" in feat_list) and (not has_nvfp4_w6):
        ctx.meta["asymkv_nvfp4_blocks_upgraded"] = int(_upgrade_asymkv_nvfp4_blocks(raw))

    # 4. post_fp8_pre_partition (canonical Gen 8B/Gen 9 order: GDN2 -> CorrHyena -> PtrBank-W8+Q2 ->
    #    Hyena-Q3 -> Hyena-640 W10 -> S17 Pure-Lossless GN+Hyena640 -> Stage-2 Gluon sm_103 -> S14 L2/Q1!)
    # Note: `s17_stem_gdn2_640_fast` wraps AFTER `hyena_640_wave10` (upgrading all orig `GroupNorm` + `640^2` HyenaND,
    # while cleanly delegating `<= 32x32` and preserving `wo_fn` + order-invariance with `gluon_nvfp4_hyena_sm103`!).
    # `gluon_nvfp4_hyena_sm103` wraps AFTER `hyena_640_wave10` so `512^2` uses Gluon `64x64` `tcgen05` Hyena while
    # `640^2/768^2` cleanly delegates to Wave 10 / S17!
    applied_post_fp8: list[str] = []
    ctx.meta["has_native_ptr_dist_bank"] = _model_has_ptr_dist_bank(raw)

    reapply_gluon_after_w10 = ("hyena_640_wave10" in pending) and ("gluon_nvfp4_hyena_sm103" in already)
    # Option-2 wraps Gluon v2's `_apply_norm2_mlp_pair`, so it must be peeled off first and re-wrapped after.
    reapply_opt2_after_w10 = reapply_gluon_after_w10 and ("gluon_nvfp4_fp8_hpre_opt2" in already)
    if reapply_opt2_after_w10:
        from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_fp8_hpre_opt2 import unpatch_trunk_gluon_opt2_fp8_hpre

        unpatch_trunk_gluon_opt2_fp8_hpre(raw)
    if reapply_gluon_after_w10:
        from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import unpatch_trunk_gluon_sm103

        unpatch_trunk_gluon_sm103(raw)

    for f in (
        "gdn2_fast",
        "gdn2_core_wave6",
        "corr_hyena_fast",
        "ptr_distractor_mfbank_wave8",
        "mfbank_corr_q2_wave7",
        "hyena_wave3",
        "hyena_q3_wave7",
        "hyena_640_wave10",
        "s17_stem_gdn2_640_fast",
        "s18_corr_loss_640_fast",
        "gluon_nvfp4_hyena_sm103",
        "gluon_nvfp4_fp8_hpre_opt2",
        "wave7_l2_crossblock",
        "wave7_q1_nvfp4_qkv",
    ):
        if f not in pending and not (
            (f == "gluon_nvfp4_hyena_sm103" and reapply_gluon_after_w10)
            or (f == "gluon_nvfp4_fp8_hpre_opt2" and reapply_opt2_after_w10)
        ):
            continue
        if f == "ptr_distractor_mfbank_wave8":
            from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import (
                patch_ptr_distractor_mfbank_wave8,
            )

            rep_ptr = patch_ptr_distractor_mfbank_wave8(raw, attach_if_disabled=False)
            ctx.meta["ptr_distractor_mfbank_wave8"] = {
                "patched_mf_banks": int(rep_ptr.patched_mf_banks),
                "patched_native_ptr_banks": int(rep_ptr.patched_native_ptr_banks),
                "attached_residual_adapters": int(rep_ptr.attached_residual_adapters),
                "added_params": int(rep_ptr.added_params),
            }
        elif f == "mfbank_corr_q2_wave7":
            from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import (
                patch_mfbank_corr_q2_wave7,
            )

            rep_q2 = patch_mfbank_corr_q2_wave7(
                raw,
                patch_mf_bank=True,
                compile_corr_in=False,
                compile_mid_corr=False,
            )
            ctx.meta["mfbank_corr_q2_wave7"] = {
                "patched_mf_bank": int(rep_q2.patched_mf_bank),
                "patched_adj_corr": int(rep_q2.patched_adj_corr),
                "patched_anchor_cv": int(rep_q2.patched_anchor_cv),
                "patched_mid_corr_v3": int(rep_q2.patched_mid_corr_v3),
                "skipped_mid_corr_v3_gen10": int(getattr(rep_q2, "skipped_mid_corr_v3_gen10", 0)),
                "patched_mid_corr_v2": int(rep_q2.patched_mid_corr_v2),
            }
        elif f in ("wave7_l2_crossblock", "wave7_q1_nvfp4_qkv"):
            from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
                patch_trunk_crossblock_l2_q1,
            )

            is_q1 = f == "wave7_q1_nvfp4_qkv"
            ctx.meta[f] = patch_trunk_crossblock_l2_q1(
                raw,
                mode=("q1" if is_q1 else "l2"),
                nvfp4_skip_last_n=eff_skip_last_n,
                nvfp4_min_m=eff_nvfp4_min_m,
                use_rht=True,
                use_bwd_sr=True,
                use_delayed_amax=True,
                fuse_mixer_wo=True,
            )
        else:
            sub_ctx = SpeedupContext(enabled=[f], model=raw, meta=ctx.meta)
            apply_stage("post_fp8_pre_partition", sub_ctx)
        applied_post_fp8.append(f)

    # Sync live `1716a62` `CorrHyena4DV3._enable_crossblock_l2`:
    # - ON when `wave7_l2_crossblock` / `wave7_q1_nvfp4_qkv` / `gen9_mxfp8_v2` / `gen9_q1_v2_hybrid` is active
    # - OFF for legacy non-S14 lab trunk subclasses (`s6_*`, `a2_*`, `s9_*`, `s10_*`) so `1716a62` doesn't bypass them!
    has_crossblock_l2 = any(
        f in feat_list
        for f in (
            "wave7_l2_crossblock",
            "wave7_q1_nvfp4_qkv",
            "gen9_mxfp8_v2",
            "gen9_q1_v2_hybrid",
            "gluon_nvfp4_hyena_sm103",
        )
    )
    has_legacy_lab_trunk = any(
        f in feat_list
        for f in (
            "fused_rmsnorm_qkv_mxfp8",
            "asymkv_fused_mxfp8",
            "nvfp4_mlp",
            "nvfp4_mlp_m10k",
            "nvfp4_fused_rmsnorm",
            "nvfp4_fused_relu2_wave6",
        )
    )
    if has_crossblock_l2:
        ctx.meta["native_crossblock_l2_enabled"] = True
        _set_native_crossblock_l2(raw, True)
    elif has_legacy_lab_trunk:
        ctx.meta["native_crossblock_l2_enabled"] = False
        _set_native_crossblock_l2(raw, False)

    done = already | set(applied_pre) | set(applied_fp8) | set(applied_post_fp8)
    raw._walnut_pre_opt_applied = done  # type: ignore[attr-defined]
    if fp8_converted > 0 or "fp8_converted_layers" not in ctx.meta:
        ctx.meta["fp8_converted_layers"] = fp8_converted
    ctx.meta["applied_pre_opt"] = sorted(done)
    raw._walnut_pre_opt_meta = dict(ctx.meta)  # type: ignore[attr-defined]
    return dict(ctx.meta)


def _install_configured_ema_or_swa(
    ctx: SpeedupContext,
    raw_model: nn.Module,
    *,
    ema_mode: str | None,
    ema_update_every: int | None,
    swa_preset: str,
    swa_total_steps: int | None,
    swa_start_step: int | None,
    hexa_preset: str = "gen9_cd10",
) -> None:
    """Install/configure `ShardedPowerModelEMA`, `LateTailSWA`, or Gen 9 `HexaPowerEMASWA` respecting caller step budget."""
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA, build_late_tail_swa

    eff_mode = ema_mode
    if eff_mode is None:
        if ctx.has("hexa_power_ema_swa"):
            eff_mode = "hexa_power_ema_swa"
        elif ctx.has("late_tail_swa"):
            eff_mode = "late_tail_swa"
        elif ctx.has("batched_sharded_ema"):
            eff_mode = "sharded_ema"
        else:
            eff_mode = "keep"

    if eff_mode == "keep":
        if ema_update_every is not None and ctx.ema is not None and hasattr(ctx.ema, "update_every"):
            ctx.ema.update_every = int(ema_update_every)
        return

    if eff_mode == "none":
        old = ctx.ema
        ctx.ema = None
        del old
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ctx.meta["ema_mode"] = "none"
        return

    if eff_mode == "hexa_power_ema_swa":
        from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import build_gen9_hexa_ema_swa

        old = ctx.ema
        ctx.ema = None
        del old
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ctx.ema = build_gen9_hexa_ema_swa(
            raw_model,
            preset=str(hexa_preset),
            sharding=ctx.sharding,
            shard_ema=True,
            update_every=ema_update_every,
            lazy_swa=True,
        )
        if swa_total_steps is not None and int(swa_total_steps) > 0:
            tot_s = int(swa_total_steps)
            for swa_k, start_frac in ctx.ema.swa_start_fracs.items():
                ctx.ema.swa_start_steps[swa_k] = max(1, int(round(float(start_frac) * tot_s)))
        ctx.meta["hexa_power_ema_swa"] = {
            "preset": str(hexa_preset),
            "sigmas": list(ctx.ema.sigmas),
            "swa_keys": list(ctx.ema.swa_keys),
            "swa_start_steps": dict(ctx.ema.swa_start_steps),
            "update_every": int(ctx.ema.update_every),
            "sharded": bool(ctx.ema.is_sharded),
        }
        return

    if eff_mode == "late_tail_swa":
        old = ctx.ema
        ctx.ema = None
        del old
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if swa_start_step is not None:
            ctx.ema = LateTailSWA(
                raw_model,
                start_step=int(swa_start_step),
                dtype=torch.bfloat16,
                use_stochastic_rounding=True,
                update_every=int(ema_update_every or 1),
                sharding=ctx.sharding,
                shard_swa=True,
            )
            ctx.meta["late_tail_swa"] = {
                "start_step": int(swa_start_step),
                "dtype": "bfloat16",
                "sr": True,
                "sharded": bool(ctx.ema.is_sharded),
            }
        else:
            eff_total = int(swa_total_steps if swa_total_steps is not None else 5000)
            ctx.ema = build_late_tail_swa(
                raw_model,
                preset=swa_preset,
                total_steps=eff_total,
                sharding=ctx.sharding,
                shard_swa=True,
                update_every=int(ema_update_every or 1),
            )
            ctx.meta["late_tail_swa"] = {
                "preset": swa_preset,
                "total_steps": eff_total,
                "start_step": int(ctx.ema.start_step),
                "dtype": "bfloat16",
                "sr": True,
                "sharded": bool(ctx.ema.is_sharded),
            }
        return

    if eff_mode == "sharded_ema":
        old = ctx.ema
        sigmas = list(getattr(old, "sigmas", [0.025, 0.060, 0.105]))
        eff_k = (
            int(ema_update_every)
            if ema_update_every is not None
            else (4 if ctx.has("ema_k4") else int(getattr(old, "update_every", 1)))
        )
        ctx.ema = None
        del old
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ctx.ema = ShardedPowerModelEMA(
            raw_model,
            sigmas,
            update_every=eff_k,
            sharding=ctx.sharding,
            shard_ema=True,
        )
        ctx.meta["batched_sharded_ema"] = {
            "sigmas": sigmas,
            "update_every": eff_k,
            "sharded": bool(ctx.ema.shard_ema),
        }
        return

    raise ValueError(
        f"Unknown ema_mode={ema_mode!r}. Expected None, 'keep', 'none', 'sharded_ema', 'late_tail_swa', or 'hexa_power_ema_swa'."
    )


def apply_walnut_speedup_stack(
    model: nn.Module,
    *,
    criterion: Any = None,
    optimizer: Any = None,
    zclip: Any = None,
    ema: Any = None,
    partition: Any = None,
    sharding: Any = None,
    preset: str | None = "s9_lossless",
    features: Sequence[str] | str | None = None,
    ema_mode: str | None = None,
    ema_update_every: int | None = None,
    swa_preset: str = "swa_85",
    swa_total_steps: int | None = None,
    swa_start_step: int | None = None,
    hexa_preset: str = "gen9_cd10",
    gen9_loss_kwargs: dict[str, Any] | None = None,
    enable_pipelined_allgather: bool | None = None,
    comm_dtype: torch.dtype = torch.bfloat16,
    all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
    nvfp4_min_m: int | None = None,
    nvfp4_skip_last_n: int = 1,
    trunk_cg_max_stages: int | None = None,
    loss_cg_max_entries: int | None = None,
) -> WalnutStackHandle:
    """1-Call `walnut` drop-in speedup patcher for existing `train_vos.py` objects.

    Safety guarantees:
      - For ALL Gen 8B presets (`s14_lossless`, `s14_q1_ult3`, `s14_q1_ult5_t16`, `gen8b_ddp_l2_nocg`,
        `gen8b_ddp_q1_nocg`) and Gen 7 presets (`s10_*`, `s9_lossless`, `s9_asymkv_champ`, `s6_lossless`)
        — zero parameter-mutating features; 100% of `nn.Parameter` IDs & `GroupNorm` weights preserved
        in-place! — works as a literal 1-line call right after `create_vos_optimizer` / `PowerModelEMA`
        / `GPUZClip` creation!
      - If a parameter-mutating feature (`preset_2h4g2a`, `preset_sprint_2h2g4a`, `preset_sprint_2h4g2a`,
        `sprint_vos`, `rmsnorm2d_stem_decoder`, `asymkv_fa3d`, `pixelshuffle4x`, `two_tap_decoder`) is
        requested AFTER `optimizer` already exists and wasn't applied via `apply_walnut_pre_opt_stack(...)`,
        raises a clear `ValueError` instead of silently leaving dangling optimizer/EMA parameter references.
      - When `enable_pipelined_allgather=True` (or `None` with `sharding.world_size > 1`),
        wraps `(sharding, optimizer)` in `SplitPhaseShardingPlan` + `PipelinedHybridOptimizer`
        AFTER `unified_aux_conv_normuon` / `dual_stream_cg_opt` / `opt_wave2` / `opt_wave3_syrk_ns` /
        `opt_wave4_okls_tma_syrk` / `fused_zclip`, keeping all CUDAGraph & ZClip hooks 100% intact.
    """
    raw = _unwrap_model(model)
    feat_list = resolve_preset_features(preset=preset, features=features)
    eff_trunk_cg_stages, eff_loss_cg_entries = _resolve_cg_capacities(
        preset, trunk_cg_max_stages, loss_cg_max_entries
    )
    already_pre: set[str] = set(getattr(raw, "_walnut_pre_opt_applied", set()))

    if optimizer is not None:
        unapplied_mut = sorted((set(feat_list) & PRE_OPT_MUTATING_FEATURES) - already_pre)
        if unapplied_mut:
            raise ValueError(
                f"Feature(s) {unapplied_mut} mutate nn.Parameters and MUST be applied BEFORE "
                "partition_vos_model() / create_vos_optimizer(). Call "
                "`apply_walnut_pre_opt_stack(raw_model, preset=...)` before partitioning, "
                "or use `build_walnut_training_stack(preset=...)`!"
            )

    meta: dict[str, Any] = {}
    if feat_list:
        pre_meta = apply_walnut_pre_opt_stack(
            raw,
            preset=None,
            features=feat_list,
            fp8_enabled=fp8_enabled,
            nvfp4_min_m=nvfp4_min_m,
            nvfp4_skip_last_n=nvfp4_skip_last_n,
        )
        meta.update(pre_meta)

    if channels_last_2d and hasattr(raw, "enable_channels_last_conv"):
        raw.enable_channels_last_conv()

    # Build SpeedupContext for post-partition stages (skip EMA hooks & local Wave-8 hooks handled explicitly below)
    post_feats = [
        f
        for f in feat_list
        if f not in ("batched_sharded_ema", "ema_k4", "late_tail_swa") and f not in _WALNUT_LOCAL_FEATURES
    ]
    ctx = SpeedupContext(
        enabled=post_feats,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        meta=meta,
    )

    # Stage 4a: channels_last_1x1 FIRST, then PS4x-W8 (fixes `weight_net[0].conv` DDP grad stride -> 0 reducer warnings!)
    apply_stage("post_partition_pre_opt", ctx)
    if "ps4x_sobel_wave8" in feat_list:
        from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8

        rep_ps4x = patch_ps4x_sobel_wave8(raw, fix_1x1_ddp_grad_stride=True)
        ctx.meta["ps4x_sobel_wave8"] = {
            "patched_ps4x_modules": int(rep_ps4x.patched_ps4x_modules),
            "upgraded_from_wave6": int(rep_ps4x.upgraded_from_wave6),
            "fixed_1x1_grad_stride_weights": int(rep_ps4x.fixed_1x1_grad_stride_weights),
        }
    if "ic2_devos_fast_wave6" in feat_list:
        from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6

        rep_ic2 = patch_ic2_devos_fast_wave6(
            raw,
            apply_fused_gn_gelu=False,
            patch_ps4x_zero_cat=("ps4x_sobel_wave8" not in feat_list),
            patch_decoder_bf16_interp=False,
            patch_sobel_convex_wave5=False,
        )
        ctx.meta["ic2_devos_fast_wave6"] = {
            "patched_devos_skip": int(getattr(rep_ic2, "patched_devos_skip", 0)),
            "patched_iter_corr_2pass": int(getattr(rep_ic2, "patched_iter_corr_2pass", 0)),
            "patched_ps4x_zero_cat": int(getattr(rep_ic2, "patched_ps4x_zero_cat", 0)),
        }
    # Stage 4a (last model patch): `S19` Wave-13 pure-lossless, strictly AFTER `enable_channels_last_conv()`,
    # `channels_last_1x1`, `ps4x_sobel_wave8` & `ic2_devos_fast_wave6` (the exact order of the live 400M A/B).
    # Idempotent: metadata is recorded once, repeat calls are no-ops.
    if "s19_2tap_vosloss_fast" in feat_list:
        if not getattr(raw, "_walnut_s19_applied", False):
            apply_stage(
                "post_fp8_pre_partition",
                SpeedupContext(enabled=["s19_2tap_vosloss_fast"], model=raw, meta=ctx.meta),
            )
            raw._walnut_s19_applied = True  # type: ignore[attr-defined]
            raw._walnut_s19_meta = dict(ctx.meta["s19_2tap_vosloss_fast"])  # type: ignore[attr-defined]
        else:
            ctx.meta["s19_2tap_vosloss_fast"] = dict(getattr(raw, "_walnut_s19_meta", {}))

    # Stage 4b: optimizer, zclip, optional fused_vos_loss_v2 (guard None components cleanly!)
    if ctx.optimizer is None:
        ctx.enabled = [
            f
            for f in ctx.enabled
            if f
            not in (
                "unified_aux_conv_normuon",
                "dual_stream_cg_opt",
                "opt_wave2",
                "opt_wave3_syrk_ns",
                "opt_wave3_syrk_ns_fp8",
                "opt_wave4_okls_tma_syrk",
                "opt_wave5_gen9_okls",
                "fused_zclip",
                "opt_wave6_fused_step",
            )
        ]
    if ctx.criterion is None:
        ctx.enabled = [f for f in ctx.enabled if f != "fused_vos_loss_v2"]
    apply_stage("post_opt_pre_compile", ctx)

    # Gen 9A zero-read DDP BF16 `all_reduce` + ZClip comm hook (auto-attach if `model` is already DDP!)
    ddp_zclip_hook: Any = None
    if "ddp_bf16_zclip_hook" in feat_list:
        if hasattr(model, "register_comm_hook") and callable(getattr(model, "register_comm_hook")):
            from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
                patch_zclip_with_ddp_hook,
                register_gen9_bf16_zclip_hook,
            )

            ddp_zclip_hook = register_gen9_bf16_zclip_hook(
                model,
                raw,
                zclip=ctx.zclip,
            )
            if ctx.zclip is not None:
                patch_zclip_with_ddp_hook(ctx.zclip, ddp_zclip_hook)
            ctx.meta["ddp_bf16_zclip_hook"] = {
                "armed": True,
                "attached": True,
                "expected_trainable_numel": int(ddp_zclip_hook.expected_trainable_numel),
                "deterministic_norm": False,
            }
        else:
            ctx.meta["ddp_bf16_zclip_hook"] = {
                "armed": True,
                "attached": False,
                "hint": "Call handle.attach_ddp_bf16_zclip_hook(ddp_model) after DDP(...) wrapping",
            }

    # Optional 8-GPU Split-Phase Pipelined BF16 `all_gather` wrapper
    use_pipelined = (
        bool(enable_pipelined_allgather)
        if enable_pipelined_allgather is not None
        else bool(ctx.sharding is not None and getattr(ctx.sharding, "world_size", 1) > 1)
    )
    if use_pipelined and ctx.optimizer is not None and ctx.sharding is not None:
        from second_opt.train import HybridOptimizer

        from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
            PipelinedHybridOptimizer,
            SplitPhaseShardingPlan,
        )

        if isinstance(ctx.optimizer, HybridOptimizer) and not isinstance(
            ctx.optimizer, PipelinedHybridOptimizer
        ):
            split_plan = (
                ctx.sharding
                if isinstance(ctx.sharding, SplitPhaseShardingPlan)
                else SplitPhaseShardingPlan(
                    ctx.sharding,
                    default_comm_dtype=comm_dtype,
                    all_gather_op=all_gather_op,
                )
            )
            ctx.sharding = split_plan
            ctx.optimizer = PipelinedHybridOptimizer(
                ctx.optimizer,
                split_sharding=split_plan,
                comm_dtype=comm_dtype,
                fuse_apply_to_sendbuf=(comm_dtype == torch.bfloat16),
                all_gather_op=all_gather_op,
            )
            ctx.meta["pipelined_bf16_allgather"] = {
                "world_size": int(split_plan.world_size),
                "comm_dtype": str(comm_dtype),
                "mlp_sendbuf_fused": bool(ctx.optimizer._mlp_sendbuf_fused),
                "attn_sendbuf_fused": bool(ctx.optimizer._attn_sendbuf_fused),
            }

    # Configure ShardedPowerModelEMA / LateTailSWA / HexaPowerEMASWA with exact sharding & caller step budget
    ema_ctx = SpeedupContext(
        enabled=feat_list,
        model=ctx.model,
        criterion=ctx.criterion,
        optimizer=ctx.optimizer,
        zclip=ctx.zclip,
        ema=ctx.ema,
        partition=ctx.partition,
        sharding=ctx.sharding,
        meta=ctx.meta,
    )
    _install_configured_ema_or_swa(
        ema_ctx,
        raw,
        ema_mode=ema_mode,
        ema_update_every=ema_update_every,
        swa_preset=swa_preset,
        swa_total_steps=swa_total_steps,
        swa_start_step=swa_start_step,
        hexa_preset=hexa_preset,
    )
    ctx.ema = ema_ctx.ema

    # Stage 5: compile (`regional_compile` -> `Q2 corr_in compile` -> `vos_loss_gen9_v2`/`vos_loss_q4_wave7`/`vos_loss_wave3` -> optional `trunk_cudagraph`, strictly LAST!)
    skip_loss_compile = (
        ("vos_loss_gen9_v2" in feat_list)
        or ("vos_loss_q4_wave7" in feat_list)
        or ("vos_loss_wave3" in feat_list)
        or (ctx.criterion is None)
    )
    if "regional_compile" in feat_list:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

        rc_res = apply_regional_compile(
            ctx.model,
            None if skip_loss_compile else ctx.criterion,
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=True,
            patch_1x1_channels_last=False,
        )
        if skip_loss_compile:
            ctx.model = rc_res
        else:
            ctx.model, ctx.criterion = rc_res
        rep_rc = getattr(ctx.model, "_regional_compile_report", None)
        ctx.meta["regional_compile"] = (
            {
                "regions": list(rep_rc.compiled_regions),
                "gdn2_prologues": int(rep_rc.compiled_gdn2_prologues),
                "compiled_criterion": bool(rep_rc.compiled_criterion),
            }
            if rep_rc is not None
            else {}
        )
    if ("mfbank_corr_q2_wave7" in feat_list) and ("regional_compile" in feat_list):
        from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import (
            patch_mfbank_corr_q2_wave7,
        )

        rep_q2_c = patch_mfbank_corr_q2_wave7(
            raw,
            patch_mf_bank=False,
            patch_adj_corr=False,
            patch_anchor_cv=False,
            patch_mid_corr_block=False,
            compile_corr_in=True,
            compile_mid_corr=False,
        )
        ctx.meta.setdefault("mfbank_corr_q2_wave7", {})["compiled_corr_in_mods"] = int(
            rep_q2_c.compiled_corr_in_mods
        )
    if "vos_loss_gen9_v2" in feat_list and ctx.criterion is not None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import patch_vos_loss_gen9_v2

        dev = next(raw.parameters()).device
        base_dw = float(getattr(ctx.criterion, "distractor_loss_weight", 0.0) or 0.0)
        eff_g9_loss_kw: dict[str, Any] = {
            "wrap_q4_base": True,
            "use_dist_v2": True,
            "distractor_loss_weight": (base_dw if base_dw > 0.0 else 0.15),
            "distractor_guard_radius": 2,
            "distractor_topk": 512,
            "distractor_topk_frac": 0.5,
            "proto_loss_weight": 0.0,
            "flicker_mask_weight": 0.0,
            "flicker_occ_weight": 0.0,
        }
        if gen9_loss_kwargs:
            eff_g9_loss_kw.update(gen9_loss_kwargs)
        ctx.criterion = patch_vos_loss_gen9_v2(ctx.criterion, device=dev, **eff_g9_loss_kw)
        ctx.meta["vos_loss_gen9_v2"] = {
            "wrap_q4_base": bool(eff_g9_loss_kw["wrap_q4_base"]),
            "use_dist_v2": bool(eff_g9_loss_kw["use_dist_v2"]),
            "distractor_loss_weight": float(eff_g9_loss_kw["distractor_loss_weight"]),
            "proto_loss_weight": float(eff_g9_loss_kw["proto_loss_weight"]),
            "flicker_mask_weight": float(eff_g9_loss_kw["flicker_mask_weight"]),
            "flicker_occ_weight": float(eff_g9_loss_kw["flicker_occ_weight"]),
            "use_cudagraph": False,
        }
    elif "vos_loss_q4_wave7" in feat_list and ctx.criterion is not None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import patch_vos_loss_q4_wave7

        dev = next(raw.parameters()).device
        ctx.criterion = patch_vos_loss_q4_wave7(
            ctx.criterion,
            device=dev,
            compile_core=False,
        )
        ctx.meta["vos_loss_q4_wave7"] = {"compile_core": False, "use_cudagraph": False}
    elif "vos_loss_wave3" in feat_list and ctx.criterion is not None:
        from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_vos_loss_v2_wave3

        dev = next(raw.parameters()).device
        ctx.criterion = patch_vos_loss_v2_wave3(
            ctx.criterion,
            lovasz_mode="hist_exact",
            use_cudagraph=(dev.type == "cuda"),
            max_graph_entries=eff_loss_cg_entries,
            device=dev,
        )
        ctx.meta["vos_loss_wave3"] = {
            "lovasz_mode": "hist_exact",
            "use_cudagraph": bool(dev.type == "cuda"),
            "max_graph_entries": int(eff_loss_cg_entries),
        }
    if "trunk_cudagraph" in feat_list:
        from gb300_speedup_lab.compile_stem.trunk_cudagraph import patch_trunk_cudagraph

        ctx.meta["trunk_cudagraph"] = patch_trunk_cudagraph(
            ctx.model,
            num_warmup_iters=2,
            max_cached_stages=eff_trunk_cg_stages,
        )

    return WalnutStackHandle(
        model=ctx.model,
        raw_model=raw,
        criterion=ctx.criterion,
        optimizer=ctx.optimizer,
        zclip=ctx.zclip,
        ema=ctx.ema,
        partition=ctx.partition,
        sharding=ctx.sharding,
        ddp_zclip_hook=ddp_zclip_hook,
        preset=str(preset or "custom"),
        features=feat_list,
        meta=ctx.meta,
    )


def build_walnut_training_stack(
    *,
    preset: str = "s9_lossless",
    features: Sequence[str] | str | None = None,
    model_preset: str = "corrgdn2_v2_2048_l8",
    model_kwargs: dict[str, Any] | None = None,
    img_size: int = 512,
    t_len: int = 8,
    device: torch.device | str = "cuda",
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    shard_optimizer: bool | None = None,
    enable_pipelined_allgather: bool | None = None,
    comm_dtype: torch.dtype = torch.bfloat16,
    all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
    ema_mode: str | None = None,
    ema_update_every: int | None = None,
    swa_preset: str = "swa_85",
    swa_total_steps: int | None = None,
    swa_start_step: int | None = None,
    hexa_preset: str = "gen9_cd10",
    gen9_loss_kwargs: dict[str, Any] | None = None,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
    grad_checkpoint: bool = False,
    nvfp4_min_m: int | None = None,
    nvfp4_skip_last_n: int = 1,
    trunk_cg_max_stages: int | None = None,
    loss_cg_max_entries: int | None = None,
    opt_kwargs: dict[str, Any] | None = None,
    lr: float = 0.03,
    aux_lr: float = 0.0009,
    weight_decay: float = 0.015,
    distractor_loss_weight: float = 0.0,
    unc_weight: float = 0.0,
    pass1_aux_weight: float = 0.0,
) -> WalnutStackHandle:
    """Complete 1-call factory matching `walnut`'s exact `gen6c_2` recipe + canonical speedup stack."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    dev = torch.device(device)
    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    feat_list = resolve_preset_features(preset=preset, features=features)
    eff_trunk_cg_stages, eff_loss_cg_entries = _resolve_cg_capacities(
        preset, trunk_cg_max_stages, loss_cg_max_entries, t_len=t_len
    )
    eff_model_preset = model_preset
    if "preset_sprint_2h4g2a" in feat_list or "preset_sprint_2h2g4a" in feat_list:
        from gb300_speedup_lab.compile_stem.sprint_vos import register_sprint_presets

        register_sprint_presets()
        eff_model_preset = (
            "corrgdn2_sprint_2h4g2a_2048_l8"
            if "preset_sprint_2h4g2a" in feat_list
            else "corrgdn2_sprint_2048_l8"
        )
    elif "preset_2h4g2a" in feat_list:
        from gb300_speedup_lab.compile_stem.arch_speedups import register_arch_speedup_presets

        register_arch_speedup_presets()
        eff_model_preset = "corrgdn2_2h4g2a_2048_l8"

    # 1. Build base model on target device
    extra_model_kw: dict[str, Any] = dict(model_kwargs) if model_kwargs else {}
    raw_model = build_vos_model(
        eff_model_preset,
        t_len=int(t_len),
        img_size=int(img_size),
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=bool(grad_checkpoint),
        fov_norm_rope=True,
        **extra_model_kw,
    ).to(dev)

    # 2. Pre-partition mutations + MXFP8 + FP8/NVFP4 + post-FP8 kernels
    apply_walnut_pre_opt_stack(
        raw_model,
        preset=None,
        features=feat_list,
        fp8_enabled=fp8_enabled,
        nvfp4_min_m=nvfp4_min_m,
        nvfp4_skip_last_n=nvfp4_skip_last_n,
    )

    # 3. Partition + ShardingPlan BEFORE channels_last / compile
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(
        partition.matrix_params,
        rank=int(rank),
        world_size=int(world_size),
    )

    if channels_last_2d and hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()

    # 4. Build `hyb_norokls_normuon_v3` optimizer (exact gen6c_2 defaults)
    eff_opt_kwargs = dict(GEN6C_OPT_KWARGS)
    if opt_kwargs:
        eff_opt_kwargs.update(opt_kwargs)
    eff_shard_opt = bool(world_size > 1) if shard_optimizer is None else bool(shard_optimizer)
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(lr),
        aux_lr=float(aux_lr),
        weight_decay=float(weight_decay),
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=eff_shard_opt,
        kwargs=eff_opt_kwargs,
    )

    # 5. Build VOSLoss v2 (exact gen6c_2 / Gen 8B weights)
    loss_extra: dict[str, Any] = {}
    vos_loss_sig = inspect.signature(VOSLoss.__init__).parameters
    if "distractor_loss_weight" in vos_loss_sig and float(distractor_loss_weight) > 0.0:
        loss_extra["distractor_loss_weight"] = float(distractor_loss_weight)
    if "unc_weight" in vos_loss_sig and float(unc_weight) > 0.0:
        loss_extra["unc_weight"] = float(unc_weight)
    if "pass1_aux_weight" in vos_loss_sig and float(pass1_aux_weight) > 0.0:
        loss_extra["pass1_aux_weight"] = float(pass1_aux_weight)
    criterion = VOSLoss(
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
        **loss_extra,
    )
    criterion.set_ohem_top_frac(0.35)

    # 6. Build baseline GPUZClip + PowerModelEMA (upgraded in `apply_walnut_speedup_stack` if enabled)
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    base_ema_k = int(ema_update_every) if ema_update_every is not None else 1
    ema: Any = None
    if (
        ema_mode != "none"
        and "late_tail_swa" not in feat_list
        and "batched_sharded_ema" not in feat_list
        and "hexa_power_ema_swa" not in feat_list
    ):
        ema = PowerModelEMA(
            raw_model,
            parse_power_ema_sigmas("0.025,0.060,0.105"),
            update_every=base_ema_k,
        )

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset=None,
        features=feat_list,
        ema_mode=ema_mode,
        ema_update_every=ema_update_every,
        swa_preset=swa_preset,
        swa_total_steps=swa_total_steps,
        swa_start_step=swa_start_step,
        hexa_preset=hexa_preset,
        gen9_loss_kwargs=gen9_loss_kwargs,
        enable_pipelined_allgather=enable_pipelined_allgather,
        comm_dtype=comm_dtype,
        all_gather_op=all_gather_op,
        fp8_enabled=fp8_enabled,
        channels_last_2d=channels_last_2d,
        nvfp4_min_m=nvfp4_min_m,
        nvfp4_skip_last_n=nvfp4_skip_last_n,
        trunk_cg_max_stages=eff_trunk_cg_stages,
        loss_cg_max_entries=eff_loss_cg_entries,
    )
    handle.preset = str(preset)
    handle.meta["model_preset"] = eff_model_preset
    handle.meta["params_total"] = int(sum(p.numel() for p in handle.raw_model.parameters()))
    handle.meta["params_m"] = round(handle.meta["params_total"] / 1e6, 2)
    return handle


# =============================================================================
# Real-Data Variable-Aspect Validation & Full `train_vos.py` Lifecycle Helpers
# =============================================================================


@torch.no_grad()
def resize_vos_batch_hw(batch: Any, target_h: int, target_w: int) -> Any:
    """Resize a `VOSBatch` to arbitrary `(target_h, target_w)` (square or non-square variable aspect)."""
    from second_opt.vos.data import VOSBatch

    b, t, c, h, w = batch.frames.shape
    th, tw = int(target_h), int(target_w)
    if h == th and w == tw:
        return batch

    frames_r = F.interpolate(
        batch.frames.reshape(b * t, c, h, w).float(),
        size=(th, tw),
        mode="bilinear",
        align_corners=False,
    ).to(dtype=batch.frames.dtype).reshape(b, t, c, th, tw).contiguous()

    prompt_r = F.interpolate(
        batch.prompt_mask.float(),
        size=(th, tw),
        mode="nearest",
    ).to(dtype=batch.prompt_mask.dtype).contiguous()

    targets_r = F.interpolate(
        batch.target_masks.reshape(b * t, 1, h, w).float(),
        size=(th, tw),
        mode="nearest",
    ).to(dtype=batch.target_masks.dtype).reshape(b, t, 1, th, tw).contiguous()

    if batch.ignore_pixel_mask is not None:
        ign_r = (
            F.interpolate(
                batch.ignore_pixel_mask.reshape(b * t, 1, h, w).float(),
                size=(th, tw),
                mode="nearest",
            ).reshape(b, t, 1, th, tw)
            > 0.5
        ).contiguous()
    else:
        ign_r = None

    present_r = (targets_r.sum(dim=(2, 3, 4)) > 0.5) & batch.valid_frame_mask
    out_b = VOSBatch(
        frames=frames_r,
        prompt_mask=prompt_r,
        target_masks=targets_r,
        valid_frame_mask=batch.valid_frame_mask,
        present_mask=present_r,
        ignore_pixel_mask=ign_r,
        sample_weights=batch.sample_weights,
        dataset_ids=batch.dataset_ids,
        is_pad=batch.is_pad,
    )
    # `#724` distractor union (`(B, T, 1, H, W)`) must follow the resize, or the distractor loss silently
    # turns off at every non-native resolution (#933).
    dm = getattr(batch, "distractor_mask", None)
    if dm is not None:
        dm_r = F.interpolate(dm.reshape(b * t, 1, h, w).float(), size=(th, tw), mode="nearest")
        dm_r = dm_r.reshape(b, t, 1, th, tw)
        out_b.distractor_mask = (dm_r > 0.5 if dm.dtype == torch.bool else dm_r.to(dtype=dm.dtype)).contiguous()
    return out_b


def load_stratified_val_batches(
    manifest_path: str | Path = DEFAULT_VAL_MANIFEST,
    *,
    n_batches: int = 24,
    batch_size: int = 4,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[Any], list[str], int]:
    """Load `n_batches` stratified real validation batches spanning ALL datasets in `val_videos_local.json`.

    Returns `(batches, dataset_names, total_real_clips)` with bit-identical ordering across runs.
    """
    from second_opt.vos.data import (
        VOSBatch,
        VOSMemmapDataset,
        gpu_vos_augment,
        unpack_bitmasks_torch,
    )

    dev = torch.device(device)
    ds = VOSMemmapDataset(Path(manifest_path), verify_sha256=False)
    n_total = len(ds)
    n_ds = max(1, len(ds.dataset_names))

    # Group clip indices by dataset name for balanced stratification across DAVIS17 / LVOSv2 / SAV
    by_ds: list[list[int]] = [[] for _ in range(n_ds)]
    for idx in range(n_total):
        d_id = int(ds.dataset_ids[idx])
        by_ds[d_id].append(idx)

    want_clips = min(n_total, int(n_batches) * int(batch_size))
    chosen: list[int] = []
    chosen_set: set[int] = set()
    cursors = [0] * n_ds
    while len(chosen) < want_clips:
        progressed = False
        for d_id in range(n_ds):
            if len(chosen) >= want_clips:
                break
            pool = by_ds[d_id]
            if cursors[d_id] < len(pool):
                # Stride evenly across each dataset instead of taking only the first video
                stride = max(1, len(pool) // max(1, want_clips // n_ds))
                pos = (cursors[d_id] * stride) % len(pool)
                # Ensure unique clip index in O(1) lookup
                while pool[pos] in chosen_set:
                    pos = (pos + 1) % len(pool)
                chosen.append(pool[pos])
                chosen_set.add(pool[pos])
                cursors[d_id] += 1
                progressed = True
        if not progressed:
            break

    bsz = int(batch_size)
    n_full = int(math.ceil(len(chosen) / float(bsz)))
    rgb = np.empty((bsz, ds.t_len, ds.height, ds.width, 3), dtype=np.uint8)
    masks_p = np.empty((bsz, ds.t_len, ds.height, ds.packed_w), dtype=np.uint8)
    valid = np.empty((bsz, ds.t_len), dtype=np.uint8)
    present = np.empty((bsz, ds.t_len), dtype=np.uint8)
    ignore_p = np.empty((bsz, ds.t_len, ds.height, ds.packed_w), dtype=np.uint8)
    weights = np.empty((bsz,), dtype=np.float32)
    ds_ids = np.empty((bsz,), dtype=np.int64)
    is_pad = np.zeros((bsz,), dtype=bool)

    batches: list[Any] = []
    for bi in range(n_full):
        batch_has_ign = False
        for b in range(bsz):
            pos = bi * bsz + b
            if pos < len(chosen):
                clip_i = chosen[pos]
                is_pad[b] = False
            else:
                clip_i = chosen[0]
                is_pad[b] = True
            has_ign, w_val, d_id = ds.read_clip_into(
                clip_i, rgb[b], masks_p[b], valid[b], present[b], ignore_p[b]
            )
            batch_has_ign = batch_has_ign or has_ign
            weights[b] = w_val
            ds_ids[b] = d_id

        rgb_t = torch.from_numpy(rgb).to(dev)
        masks_f32 = unpack_bitmasks_torch(torch.from_numpy(masks_p).to(dev), width=ds.width)
        valid_t = torch.from_numpy(valid).to(dev) > 0
        ignore_t = (
            unpack_bitmasks_torch(torch.from_numpy(ignore_p).to(dev), width=ds.width) > 0.5
            if batch_has_ign
            else None
        )
        frames, masks_out, valid_out, ignore_out = gpu_vos_augment(
            rgb_t,
            masks_f32,
            valid_t,
            ignore_t,
            training=False,
            dtype=dtype,
        )
        if ignore_out is None:
            ignore_out = torch.zeros(
                (bsz, ds.t_len, 1, ds.height, ds.width), dtype=torch.bool, device=dev
            )
        present_out = torch.from_numpy(present).to(dev) > 0
        batches.append(
            VOSBatch(
                frames=frames.clone(),
                prompt_mask=masks_out[:, 0].clone(),
                target_masks=masks_out.clone(),
                valid_frame_mask=valid_out.clone(),
                present_mask=present_out.clone(),
                ignore_pixel_mask=ignore_out.clone(),
                sample_weights=torch.from_numpy(weights.copy()).to(dev),
                dataset_ids=torch.from_numpy(ds_ids.copy()).to(dev),
                is_pad=torch.from_numpy(is_pad.copy()).to(dev),
            )
        )

    return batches, list(ds.dataset_names), len(chosen)


@torch.inference_mode()
def evaluate_val_batches_eager(
    handle: WalnutStackHandle,
    val_batches: Sequence[Any],
    dataset_names: Sequence[str],
    *,
    swap_ema_sigma: float | str | None = None,
    use_ema_or_swa: bool = False,
    threshold: float = 0.5,
    amp_dtype: torch.dtype = torch.bfloat16,
    check_cache_zero_growth: bool = True,
) -> dict[str, Any]:
    """Run real VOS validation under `eval_eager_guard` with zero cache growth and zero recompiles."""
    from second_opt.vos.metrics import VOSMetricAccumulator

    raw = handle.raw_model
    was_training = raw.training
    dev = next(raw.parameters()).device
    cache_before, _ = snapshot_dynamic_caches(raw)
    compiles_before = dynamo_compile_count()

    acc = VOSMetricAccumulator(list(dataset_names), threshold=float(threshold))
    loss_sum = 0.0
    n_batches = 0

    ema_ctx = (
        ema_or_swa_eval_context(handle.ema, sigma=swap_ema_sigma)
        if use_ema_or_swa
        else contextlib.nullcontext(False)
    )

    swapped = False
    try:
        with ema_ctx as did_swap:
            swapped = bool(did_swap)
            raw.eval()
            with eval_eager_guard(raw):
                for batch in val_batches:
                    frames = batch.frames.to(dev, non_blocking=True)
                    prompt = batch.prompt_mask.to(dev, non_blocking=True).contiguous()
                    targets = batch.target_masks.to(dev, non_blocking=True)
                    valid = batch.valid_frame_mask.to(dev, non_blocking=True)
                    ignore = (
                        batch.ignore_pixel_mask.to(dev, non_blocking=True)
                        if batch.ignore_pixel_mask is not None
                        else None
                    )
                    weights = batch.sample_weights.to(dev, non_blocking=True)
                    if batch.is_pad is not None:
                        is_pad_dev = batch.is_pad.to(dev, non_blocking=True)
                        eff_weights = weights * (~is_pad_dev).to(torch.float32)
                    else:
                        eff_weights = weights

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                        out = raw(frames, prompt, return_aux=False)
                        mask_logits = out["mask_logits"]
                        occ_logits = out.get("occ_logits")

                    if handle.criterion is not None:
                        loss, _ = handle.criterion(
                            mask_logits,
                            targets,
                            occ_logits=occ_logits,
                            valid_frame_mask=valid,
                            ignore_pixel_mask=ignore,
                            sample_weights=eff_weights,
                            return_metrics=False,
                        )
                        loss_sum += float(loss.detach().item())
                    n_batches += 1

                    acc.update_batch(
                        mask_logits,
                        targets,
                        batch.dataset_ids,
                        valid_frame_mask=valid,
                        occ_logits=occ_logits,
                        is_pad=batch.is_pad,
                        from_logits=True,
                    )
    finally:
        raw.train(was_training)

    cache_after, _ = snapshot_dynamic_caches(raw)
    compiles_after = dynamo_compile_count()
    summary = acc.summarize()
    summary["JF"] = float(summary.get("J_and_F", summary.get("macro_JF", 0.0)))
    summary["val_loss"] = round(loss_sum / max(1, n_batches), 6)
    summary["n_batches"] = n_batches
    summary["swapped_ema_or_swa"] = swapped
    summary["cache_delta"] = int(cache_after - cache_before)
    summary["eval_recompiles"] = int(compiles_after - compiles_before)

    if check_cache_zero_growth and summary["cache_delta"] != 0:
        raise AssertionError(
            f"Dynamic resolution cache grew during eval_eager_guard: {cache_before} -> {cache_after}"
        )
    if summary["eval_recompiles"] != 0:
        raise AssertionError(
            f"Unexpected Dynamo recompile(s) during eval_eager_guard: {summary['eval_recompiles']}"
        )
    return summary


def run_train_step(
    handle: WalnutStackHandle,
    batch: Any,
    *,
    step: int,
    lr_scale: float = 1.0,
    corr_aux_weight: float = 0.10,
    progress: float | None = None,
) -> float:
    """Execute one full `train_vos.py`-equivalent training step (fwd + loss + bwd + zclip + opt + ema)."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    model = handle.model
    criterion = handle.criterion
    optimizer = handle.optimizer
    zclip = handle.zclip
    ema = handle.ema

    model.train()
    set_lr_scale(optimizer, float(lr_scale))
    optimizer.zero_grad(set_to_none=True)

    crit_params = inspect.signature(criterion.forward).parameters
    accepts_corr_aux = "corr_aux_dict" in crit_params
    prompt_in = batch.prompt_mask.contiguous()

    with handle.sprint_cudnn_fp8_context():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch.frames, prompt_in, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
            extra: dict[str, Any] = {}
            if accepts_corr_aux and corr_aux:
                extra["corr_aux_dict"] = corr_aux
                extra["corr_aux_weight"] = float(corr_aux_weight)
            if "pass1_mask_logits_s4" in crit_params and out.get("pass1_mask_logits_s4") is not None:
                extra["pass1_mask_logits_s4"] = out["pass1_mask_logits_s4"]
            if "unc_logits" in crit_params and out.get("unc_logits") is not None:
                extra["unc_logits"] = out["unc_logits"]
            dist_mask = getattr(batch, "distractor_mask", None)
            if "distractor_mask" in crit_params and dist_mask is not None:
                extra["distractor_mask"] = dist_mask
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
    if zclip is not None:
        zclip.clip(handle.raw_model.parameters())

    def _call_ema_update() -> None:
        if ema is None:
            return
        upd_sig = inspect.signature(ema.update).parameters
        if progress is not None and "progress" in upd_sig:
            ema.update(int(step), progress=float(progress))
        else:
            ema.update(int(step))

    if hasattr(optimizer, "step_async"):
        sig = inspect.signature(optimizer.step_async).parameters
        if "ema" in sig and "ema_step" in sig and progress is None:
            optimizer.step_async(ema=ema, ema_step=int(step))
        else:
            optimizer.step_async()
            _call_ema_update()
    else:
        optimizer.step()
        _call_ema_update()

    return float(loss.detach().item())


def apply_annealed_loss_scalars(criterion: Any, progress: float) -> dict[str, float]:
    """Apply `train_vos.py`-exact annealed VOSLoss v2 scalars at fractional progress `in [0, 1]`."""
    p = min(1.0, max(0.0, float(progress)))
    cos_f = 0.5 * (1.0 + math.cos(math.pi * p))
    cur_ohem = 0.35 + (0.15 - 0.35) * p
    cur_aux = 0.10 + (0.35 - 0.10) * cos_f
    cur_corr_aux = 0.05 + (0.10 - 0.05) * cos_f
    cur_bd_tversky = 0.10 + 0.05 * p
    # Empty-logit anneal during last 15% WSD cooldown (0.30 -> 0.10)
    if p >= 0.85:
        remain = max(0.0, 1.0 - (p - 0.85) / 0.15)
        cur_empty = 0.10 + (0.30 - 0.10) * remain
    else:
        cur_empty = 0.30

    # Unwrap VOSLossGen9V2 -> base_criterion (VOSLossQ4 / VOSLoss) so all 0-D base buffers update cleanly!
    target = getattr(criterion, "base_criterion", criterion)
    if hasattr(target, "set_ohem_top_frac"):
        target.set_ohem_top_frac(cur_ohem)
    if hasattr(target, "set_aux_weight"):
        target.set_aux_weight(cur_aux)
    else:
        target.aux_weight = cur_aux
    if hasattr(target, "set_corr_aux_weight"):
        target.set_corr_aux_weight(cur_corr_aux)
    if hasattr(target, "set_empty_max_logit_weight"):
        target.set_empty_max_logit_weight(cur_empty)
    if hasattr(target, "set_boundary_tversky_weight"):
        target.set_boundary_tversky_weight(cur_bd_tversky)

    return {
        "ohem_top_frac": cur_ohem,
        "aux_weight": cur_aux,
        "corr_aux_weight": cur_corr_aux,
        "empty_max_logit_weight": cur_empty,
        "boundary_tversky_weight": cur_bd_tversky,
    }


def run_full_lifecycle_verification(
    *,
    preset: str = "s9_lossless",
    model_preset: str = "corrgdn2_v2_2048_l8",
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    val_manifest: str | Path = DEFAULT_VAL_MANIFEST,
    batch_size: int = 4,
    stage1_steps: int = 4,
    stage2_pre_eval_steps: int = 4,
    stage2_post_eval_steps: int = 2,
    sprint_dense_cooldown_steps: int = 2,
    cooldown_steps: int = 3,
    ema_mode: str | None = None,
    swa_start_step: int | None = None,
    grad_checkpoint: bool = False,
    distractor_loss_weight: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run complete end-to-end `train_vos.py` lifecycle verification on real staged clips.

    Verifies:
      1. Stage-1 (`384^2`) training + per-step annealed scalars -> `0` steady recompiles.
      2. Stage-1 (`384^2`) -> Stage-2 (`512^2`) ProgRes switch (`reset_nvfp4_amax_rings()` hook!) ->
         single expected `512^2` compile, bounded `TrunkCUDAGraph` LRU eviction (or `0` CG in
         `gen8b_ddp_*_nocg`), then `0` steady recompiles across annealed scalars.
      3. Mid-run variable-aspect real `val_videos_local.json` evaluation under `eval_eager_guard`
         at `(512, 512)`, `(384, 512)`, `(512, 384)`, `(320, 448)` -> `0` dynamic cache growth,
         `0` eval recompiles, `0` post-val recompiles, `0` extra `TrunkCUDAGraph` captures.
      4. Optional `SPRINT -> Dense` 20% cooldown (`set_sprint_active(False)`) -> `0` recompiles,
         followed by Step-90% `FP8 + NVFP4 + NVFP4-QKV + cuDNN-FP8 -> BF16` cooldown (`set_cooldown_bf16`)
         -> `0` recompiles.
      5. `ShardedPowerModelEMA` / `LateTailSWA` `swap_in -> eval -> swap_out` -> bit-exact
         (`max_abs_diff == 0.0`) live weight restore.
    """
    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches

    device = torch.device("cuda")
    feat_preview = resolve_preset_features(preset=preset)
    has_sprint = "sprint_vos" in feat_preview
    eff_sprint_cd_steps = int(sprint_dense_cooldown_steps) if has_sprint else 0
    total_steps = (
        stage1_steps
        + stage2_pre_eval_steps
        + stage2_post_eval_steps
        + eff_sprint_cd_steps
        + cooldown_steps
    )

    # Load real staged train clips (`512^2`) + Stage-1 (`384^2`) resized copies
    train_512 = _build_real_batches(
        str(train_manifest), n_batches=4, batch_size=batch_size, img_size=512, device=device, seed=seed
    )
    train_384 = [resize_vos_batch_hw(b, 384, 384) for b in train_512]

    # Load real staged val clips (`512^2`) and create true variable-aspect copies
    val_512, val_ds_names, _ = load_stratified_val_batches(
        val_manifest, n_batches=3, batch_size=batch_size, device=device
    )
    var_aspect_val = [
        val_512[0],
        resize_vos_batch_hw(val_512[1 % len(val_512)], 384, 512),
        resize_vos_batch_hw(val_512[2 % len(val_512)], 512, 384),
        resize_vos_batch_hw(val_512[0], 320, 448),
    ]

    handle = build_walnut_training_stack(
        preset=preset,
        model_preset=model_preset,
        img_size=512,
        t_len=8,
        device=device,
        seed=seed,
        ema_mode=ema_mode,
        swa_start_step=swa_start_step,
        swa_total_steps=total_steps,
        grad_checkpoint=grad_checkpoint,
        distractor_loss_weight=distractor_loss_weight,
    )

    losses: list[float] = []
    step = 0
    try:
        # --- Phase 1: Stage-1 (384x384) with per-step annealed scalars ---
        c_stage1_after_warmup = 0
        stage1_steady_recompiles = 0
        for i in range(stage1_steps):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / float(total_steps))
            loss_val = run_train_step(
                handle, train_384[i % len(train_384)], step=step, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(loss_val), f"Non-finite Stage-1 loss at step {step}: {loss_val}"
            losses.append(loss_val)
            if i == 1:
                # First step traces 384^2 + step 2 settles any 1-time optimizer warmup; lock counter here
                c_stage1_after_warmup = dynamo_compile_count()
            elif i > 1:
                stage1_steady_recompiles = dynamo_compile_count() - c_stage1_after_warmup

        # --- Phase 2: Stage-1 (384^2) -> Stage-2 (512^2) ProgRes switch ---
        # Reset NVFP4 delayed-amax rings at resolution jump so 384^2 history doesn't clip 512^2 step 1!
        nvfp4_ring_resets = handle.reset_nvfp4_amax_rings()
        c_before_512 = dynamo_compile_count()
        c_after_512_warmup = 0
        stage2_steady_recompiles = 0
        for i in range(stage2_pre_eval_steps):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / float(total_steps))
            loss_val = run_train_step(
                handle, train_512[i % len(train_512)], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(loss_val), f"Non-finite Stage-2 loss at step {step}: {loss_val}"
            losses.append(loss_val)
            if i == 1:
                c_after_512_warmup = dynamo_compile_count()
            elif i > 1:
                stage2_steady_recompiles = dynamo_compile_count() - c_after_512_warmup
        progres_compile_delta = c_after_512_warmup - c_before_512

        # --- Phase 3: Mid-run variable-aspect real validation under eval_eager_guard ---
        cg_before_val = int(handle.trunk_cg_stats().get("total_captures", 0))
        val_var = evaluate_val_batches_eager(
            handle,
            var_aspect_val,
            val_ds_names,
            use_ema_or_swa=False,
            check_cache_zero_growth=True,
        )
        val_eval_cg_captures_delta = int(handle.trunk_cg_stats().get("total_captures", 0)) - cg_before_val

        # Resume 512^2 training immediately after variable-aspect eval -> MUST trigger 0 recompiles!
        c_before_post_val = dynamo_compile_count()
        for i in range(stage2_post_eval_steps):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / float(total_steps))
            loss_val = run_train_step(
                handle, train_512[(i + 1) % len(train_512)], step=step, lr_scale=0.8, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(loss_val), f"Non-finite post-val loss at step {step}: {loss_val}"
            losses.append(loss_val)
        post_val_recompiles = dynamo_compile_count() - c_before_post_val

        # --- Phase 3b (Optional for SPRINT presets): SPRINT -> Dense 20% cooldown -> 0 recompiles! ---
        sprint_cooldown_recompiles = 0
        sprint_was_active = False
        if eff_sprint_cd_steps > 0:
            c_before_sprint_cd = dynamo_compile_count()
            sprint_was_active = handle.set_sprint_active(False)
            for i in range(eff_sprint_cd_steps):
                step += 1
                sc = apply_annealed_loss_scalars(handle.criterion, 0.80 + 0.04 * i)
                loss_val = run_train_step(
                    handle, train_512[i % len(train_512)], step=step, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"]
                )
                assert math.isfinite(loss_val), f"Non-finite SPRINT-dense cooldown loss at step {step}: {loss_val}"
                losses.append(loss_val)
            sprint_cooldown_recompiles = dynamo_compile_count() - c_before_sprint_cd

        # --- Phase 4: Step-90% FP8 -> BF16 AND NVFP4/NVFP4-QKV -> BF16 cooldown -> 0 recompiles! ---
        c_before_cooldown = dynamo_compile_count()
        cooldown_info = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        for i in range(cooldown_steps):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.03 * i)
            loss_val = run_train_step(
                handle, train_512[i % len(train_512)], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(loss_val), f"Non-finite cooldown BF16 loss at step {step}: {loss_val}"
            losses.append(loss_val)
        cooldown_recompiles = dynamo_compile_count() - c_before_cooldown

        # --- Phase 5: EMA / SWA swap_in -> eval -> swap_out (bit-exact live weight restore!) ---
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_val_summary: dict[str, Any] | None = None
        ema_changed_weights = False
        if handle.ema is not None:
            with handle.ema_context() as swapped:
                if swapped:
                    ema_changed_weights = any(
                        not torch.equal(p.detach(), orig)
                        for p, orig in zip(handle.raw_model.parameters(), live_snap)
                    )
            ema_val_summary = evaluate_val_batches_eager(
                handle,
                val_512[:2],
                val_ds_names,
                use_ema_or_swa=True,
                check_cache_zero_growth=True,
            )
        max_restore_diff = max(
            float((p.detach() - orig).abs().max().item())
            for p, orig in zip(handle.raw_model.parameters(), live_snap)
        )
        del live_snap

        trunk_cg_stats = handle.trunk_cg_stats()
        n_groupnorms = sum(1 for m in _iter_modules_by_id(handle.raw_model) if isinstance(m, nn.GroupNorm))
        return {
            "preset": preset,
            "model_preset": handle.meta.get("model_preset"),
            "total_steps": step,
            "all_finite": all(math.isfinite(x) for x in losses),
            "losses": [round(x, 6) for x in losses],
            "n_groupnorms": int(n_groupnorms),
            "nvfp4_ring_resets": nvfp4_ring_resets,
            "stage1_steady_recompiles": int(stage1_steady_recompiles),
            "progres_compile_delta": int(progres_compile_delta),
            "stage2_steady_recompiles": int(stage2_steady_recompiles),
            "val_cache_delta": int(val_var["cache_delta"]),
            "val_eval_recompiles": int(val_var["eval_recompiles"]),
            "val_eval_cg_captures_delta": int(val_eval_cg_captures_delta),
            "val_jf": float(val_var["JF"]),
            "post_val_recompiles": int(post_val_recompiles),
            "sprint_was_active": bool(sprint_was_active),
            "sprint_cooldown_recompiles": int(sprint_cooldown_recompiles),
            "cooldown_info": cooldown_info,
            "cooldown_recompiles": int(cooldown_recompiles),
            "ema_changed_weights": bool(ema_changed_weights),
            "ema_max_restore_diff": float(max_restore_diff),
            "ema_val_jf": float(ema_val_summary["JF"]) if ema_val_summary is not None else None,
            "ema_val_cache_delta": int(ema_val_summary["cache_delta"]) if ema_val_summary is not None else 0,
            "trunk_cg_stats": trunk_cg_stats,
        }
    finally:
        handle.clear_trunk_graphs()


__all__ = [
    "NativeTrainVOSEMAAdapter",
    "wrap_ema_for_native_train_vos",
    "DEFAULT_TRAIN_MANIFEST",
    "DEFAULT_VAL_MANIFEST",
    "GEN6C_OPT_KWARGS",
    "PRE_OPT_MUTATING_FEATURES",
    "WALNUT_PRESETS",
    "WalnutStackHandle",
    "apply_annealed_loss_scalars",
    "apply_walnut_pre_opt_stack",
    "apply_walnut_speedup_stack",
    "build_walnut_training_stack",
    "dynamo_compile_count",
    "ema_or_swa_eval_context",
    "evaluate_val_batches_eager",
    "load_stratified_val_batches",
    "reset_nvfp4_amax_rings",
    "resize_vos_batch_hw",
    "resolve_preset_features",
    "run_full_lifecycle_verification",
    "run_train_step",
    "set_cooldown_bf16",
    "snapshot_dynamic_caches",
    "sprint_cudnn_fp8_context",
]
