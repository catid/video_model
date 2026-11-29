"""1-Call `walnut` Drop-In Speedup Integration, Full Lifecycle Verification, & Real-Data Convergence Parity.

Public entry points:
  - `WALNUT_PRESETS`: Canonical verified presets —
      * Gen 7 Wave-5 Flagships (ALL 1-line drop-ins, `17/17` original `GroupNorm` intact, ZERO `RMSNorm2D`!):
        `s10_lossless` (#1 ALL-TIME pure lossless: `S10-CG + opt_wave3_syrk_ns`, `97.75 / 155.73 ms`, `1.543×`, `34.65 GiB`),
        `s10_lossless_no_cg` (`8× B300` DDP-overlap friendly, `153.73 ms @ 512²`),
        `s10_lossless_swa`,
        `s10_ult3_nvfp4_dense_asymkv` (#1 ALL-TIME 5/5 `T=8` Grand Slam: `100%` dense query, `FusedAsymKV(min_hw=24)` +
        `NVFP4[0..6]` MRO + `4× cuDNN 9.26 FP8 SDPA (8200, 2824)` + `S10` + `opt_wave3_syrk_ns`),
        `s10_ult3_nvfp4_dense_asymkv_swa`,
        `s10_ult5_nvfp4_dense_asymkv_t16` (#1 ALL-TIME Unified `T=8 + T=16` Flagship: `44.00%` `T=16` HMM /
        `39.51%` `T=8` Raw, auto-configured `TrunkCUDAGraph(max_cached_stages=2)` + `FastVOSLossV2Wave3(max_graph_entries=4)`
        + `cuDNN 9.26 FP8 SDPA` on BOTH `(8200, 2824)` & `(16392, 4872)`!),
        `s10_ult5_nvfp4_dense_asymkv_t16_swa`.
      * Gen 7 Wave-4 Presets (ALL `17/17` original `GroupNorm` intact, ZERO `RMSNorm2D`!):
        `s9_lossless`, `s9_lossless_no_cg`, `s9_lossless_swa`, `s9_asymkv_champ`,
        `s9_sprint_2h2g4a`, `s9_sprint_2h4g2a`, `s9_sprint_champ`,
        `a12_sprint_ps4x_swa`, `a12b_sprint_ps4x_swa`,
        `s9_ult2_nvfp4_cudnn_fp8`, `s9_ult2_nvfp4_cudnn_fp8_swa`.
      * Legacy Wave-2 Presets: `baseline`, `s6_lossless`, `s6_lossless_k1`, `s6_lossless_swa`,
        `s6_rmsnorm2d`, `a2_nvfp4`, `a5_tier2_swa`.
  - `WalnutStackHandle`: Unified handle exposing `(model, raw_model, criterion, optimizer, zclip,
    ema, partition, sharding, preset, features, meta)` plus `.set_cooldown_bf16()`,
    `.set_sprint_active()`, `.eval_guard()`, `.ema_context()`, `.trunk_cg_stats()`,
    `.clear_trunk_graphs()`, and `.sprint_cudnn_fp8_context()`.
  - `apply_walnut_pre_opt_stack(...)`: Pre-partition architecture/precision hook (needed only for
    parameter-mutating presets such as `s9_ult2_*` / `s9_sprint_*` / `a12_*` / `a2_*` / `a5_*` when
    wiring into an existing `train_vos.py` setup).
  - `apply_walnut_speedup_stack(...)`: 1-call drop-in patcher for existing `train_vos.py` objects
    (works in a single line for ALL `s10_*` presets — `s10_lossless`, `s10_ult3_nvfp4_dense_asymkv`,
    `s10_ult5_nvfp4_dense_asymkv_t16` — plus `s9_lossless`, `s9_asymkv_champ`, and `s6_lossless`;
    supports `trunk_cg_max_stages`, `loss_cg_max_entries`, and 8-GPU `PipelinedHybridOptimizer` +
    `SplitPhaseShardingPlan` + `ShardedPowerModelEMA` / `LateTailSWA`).
  - `build_walnut_training_stack(...)`: Complete 1-call factory building `corrgdn2_v2_2048_l8`,
    `corrgdn2_sprint_2048_l8`, `corrgdn2_sprint_2h4g2a_2048_l8`, or `corrgdn2_2h4g2a_2048_l8`
    + `VOSLoss v2` + `hyb_norokls_normuon_v3` + ZClip + EMA/SWA with exact canonical stage ordering.
  - `set_cooldown_bf16(...)`: Zero-recompile Step-90% BF16 cooldown toggling MXFP8, NVFP4, &
    cuDNN FP8 SDPA and flushing stale Kronecker curvature factors cleanly (with `6c29c46`
    `pre/post_aux_conv_opt` traversal).
  - `ema_or_swa_eval_context(...)`: Uniform `swap_in -> eval -> swap_out` context manager across
    `PowerModelEMA`, `ShardedPowerModelEMA`, and `LateTailSWA`.
  - `evaluate_val_batches_eager(...)` & `run_full_lifecycle_verification(...)`: Real-data
    `eval_eager_guard` validation and full `train_vos.py` lifecycle verification.
"""

from __future__ import annotations

from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    PRE_OPT_MUTATING_FEATURES,
    WALNUT_PRESETS,
    WalnutStackHandle,
    apply_walnut_pre_opt_stack,
    apply_walnut_speedup_stack,
    build_walnut_training_stack,
    dynamo_compile_count,
    ema_or_swa_eval_context,
    evaluate_val_batches_eager,
    load_stratified_val_batches,
    resize_vos_batch_hw,
    resolve_preset_features,
    run_full_lifecycle_verification,
    set_cooldown_bf16,
    snapshot_dynamic_caches,
    sprint_cudnn_fp8_context,
)

__all__ = [
    "DEFAULT_TRAIN_MANIFEST",
    "DEFAULT_VAL_MANIFEST",
    "PRE_OPT_MUTATING_FEATURES",
    "WALNUT_PRESETS",
    "WalnutStackHandle",
    "apply_walnut_pre_opt_stack",
    "apply_walnut_speedup_stack",
    "build_walnut_training_stack",
    "dynamo_compile_count",
    "ema_or_swa_eval_context",
    "evaluate_val_batches_eager",
    "load_stratified_val_batches",
    "resize_vos_batch_hw",
    "resolve_preset_features",
    "run_full_lifecycle_verification",
    "set_cooldown_bf16",
    "snapshot_dynamic_caches",
    "sprint_cudnn_fp8_context",
]
