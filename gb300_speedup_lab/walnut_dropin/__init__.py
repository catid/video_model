"""1-Call `walnut` Drop-In Speedup Integration, Full Lifecycle Verification, & Real-Data Convergence Parity.

Public entry points:
  - `WALNUT_PRESETS`: Canonical verified presets (`baseline`, `s6_lossless`, `s6_lossless_k1`,
    `s6_lossless_swa`, `s6_rmsnorm2d`, `a2_nvfp4`, `a5_tier2_swa`).
  - `WalnutStackHandle`: Unified handle exposing `(model, raw_model, criterion, optimizer, zclip,
    ema, partition, sharding, preset, features, meta)` plus `.set_cooldown_bf16()`, `.eval_guard()`,
    and `.ema_context()`.
  - `apply_walnut_pre_opt_stack(...)`: Pre-partition architecture/precision hook (needed only for
    parameter-mutating A1–A5 presets when wiring into an existing `train_vos.py` setup).
  - `apply_walnut_speedup_stack(...)`: 1-call drop-in patcher for existing `train_vos.py` objects
    (works in a single line for S6 full lossless; supports 8-GPU `PipelinedHybridOptimizer` +
    `SplitPhaseShardingPlan` + `ShardedPowerModelEMA` / `LateTailSWA`).
  - `build_walnut_training_stack(...)`: Complete 1-call factory building `corrgdn2_v2_2048_l8`
    (or `corrgdn2_2h4g2a_2048_l8`) + `VOSLoss v2` + `hyb_norokls_normuon_v3` + ZClip + EMA/SWA
    with exact canonical stage ordering.
  - `set_cooldown_bf16(...)`: Zero-recompile Step-90% BF16 cooldown toggling BOTH MXFP8 & NVFP4
    and flushing stale Kronecker curvature factors cleanly.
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
]
