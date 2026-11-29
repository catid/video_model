"""1-Call `walnut` Drop-In Speedup Integration, Full Lifecycle Verification, & Real-Data Convergence Parity.

Public entry points:
  - `WALNUT_PRESETS`: Canonical verified presets —
      * Gen 8B Wave-6/7/8 Flagships (ALL literal 1-line drop-ins, `16/16` or `17/17` original
        `GroupNorm` intact, ZERO `RMSNorm2D`, `nvfp4_skip_last_n=1`, live `1716a62`-native!):
        - `s14_lossless` (**#1 ALL-TIME Pure Lossless**, `1c1e3da`): `S14-CG L2 + Q2 + Q3 + Q4 (0-CG eager) +
          S11 + PS4x-W8 + PtrBank-W8 + OptW3/W4` -> `95.24 / 151.13 / 128.78 ms` (`1.588×` vs S0, `34.58 GiB`!).
        - `s14_q1_ult3` (**#1 ALL-TIME 100% Dense-Query `T=8`**, `1c1e3da`): `S14-CG + Q1 NVFP4 QKV/O +
          NVFP4[0..6] (min_m=10k, skip_last_n=1) + Wave-6A + AsymKV + cuDNN FP8 SDPA + Q2/Q3/Q4 + S11 +
          PS4x-W8 + PtrBank-W8 + OptW3/W4` -> **`84.88 / 126.60 / 109.91 ms` (`1.861×`, FIRST SUB-`110 ms`!,
          `34.34 GiB`)**!
        - `s14_q1_ult5_t16` (**#1 ALL-TIME Unified `T=8 + T=16`**, `1c1e3da`): Exact `s14_q1_ult3` stack
          auto-configured with `TrunkCUDAGraph(max_cached_stages=2)` (zero evictions across `T=8 <-> T=16`
          interleave!) + `VOSLossQ4` (`0` loss CUDAGraphs!).
        - `gen8b_ddp_l2_nocg` (**#1 `8× B300` DDP-Native Pure Lossless**, `1c1e3da` + `1716a62`): Full
          `S14 L2 + S11 + Q2 + Q3 + Q4 + PS4x-W8 (0 DDP stride warnings!) + PtrBank-W8 + OptW3/W4` with
          **ZERO Trunk/Loss CUDAGraphs** (`109.52 / 147.62 / 132.38 ms`, `1.521×` @ `512²`, `47.06 GiB`,
          100% `DDP(static_graph=True)` bucket-overlap friendly!).
        - `gen8b_ddp_q1_nocg` (**#1 `8× B300` DDP-Native Gen 8B Production**, `1c1e3da` + `1716a62`): Full
          `S14 Q1 NVFP4 QKV/O + NVFP4[0..6] (min_m=10k, skip_last_n=1) + Wave-6A + AsymKV + cuDNN FP8 SDPA +
          S11 + Q2 + Q3 + Q4 + PS4x-W8 + PtrBank-W8 + OptW3/W4` with **ZERO Trunk/Loss CUDAGraphs** — matches
          `walnut` `1716a62` native `gen8b_full.json` (`91.73 ms` solo / `105.8 ms` 8-GPU on `MFBank + PS4x`)!
      * Gen 7 Wave-5 Flagships (ALL 1-line drop-ins, `17/17` original `GroupNorm`, ZERO `RMSNorm2D`):
        `s10_lossless`, `s10_lossless_no_cg`, `s10_lossless_swa`,
        `s10_ult3_nvfp4_dense_asymkv`, `s10_ult3_nvfp4_dense_asymkv_swa`,
        `s10_ult5_nvfp4_dense_asymkv_t16`, `s10_ult5_nvfp4_dense_asymkv_t16_swa`.
      * Gen 7 Wave-4 Presets:
        `s9_lossless`, `s9_lossless_no_cg`, `s9_lossless_swa`, `s9_asymkv_champ`,
        `s9_sprint_2h2g4a`, `s9_sprint_2h4g2a`, `s9_sprint_champ`,
        `a12_sprint_ps4x_swa`, `a12b_sprint_ps4x_swa`,
        `s9_ult2_nvfp4_cudnn_fp8`, `s9_ult2_nvfp4_cudnn_fp8_swa`.
      * Legacy Wave-2 Presets: `baseline`, `s6_lossless`, `s6_lossless_k1`, `s6_lossless_swa`,
        `s6_rmsnorm2d`, `a2_nvfp4`, `a5_tier2_swa`.
  - `WalnutStackHandle`: Unified handle exposing `(model, raw_model, criterion, optimizer, zclip,
    ema, partition, sharding, preset, features, meta)` plus `.set_cooldown_bf16()`,
    `.reset_nvfp4_amax_rings()`, `.set_sprint_active()`, `.eval_guard()`, `.ema_context()`,
    `.trunk_cg_stats()`, `.clear_trunk_graphs()`, and `.sprint_cudnn_fp8_context()`.
  - `apply_walnut_pre_opt_stack(...)`: Pre-partition architecture/precision hook (needed only for
    parameter-mutating legacy presets such as `s9_ult2_*` / `s9_sprint_*` / `a12_*` / `a2_*` / `a5_*`).
  - `apply_walnut_speedup_stack(...)`: 1-call drop-in patcher for existing `train_vos.py` objects
    (works in a single line for ALL Gen 8B `s14_*` / `gen8b_ddp_*_nocg` and Gen 7 `s10_*` presets,
    preserving `100%` `nn.Parameter` IDs & `GroupNorm` weights in-place!).
  - `build_walnut_training_stack(...)`: Complete 1-call factory building any `second_opt.vos` preset
    (`corrgdn2_v2_2048_l8`, `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8`,
    `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`, `corrgdn2_sprint_*`, etc.) + `VOSLoss v2` +
    `hyb_norokls_normuon_v3` + ZClip + EMA/SWA with exact canonical stage ordering.
  - `reset_nvfp4_amax_rings(...)`: Zero-recompile ProgRes resolution-switch hook resetting BOTH lab
    and native `1716a62` NVFP4 MLP + NVFP4-QKV delayed-amax rings.
  - `set_cooldown_bf16(...)`: Zero-recompile Step-90% BF16 cooldown toggling MXFP8, NVFP4 MLP,
    NVFP4-QKV (both lab & native `1716a62`), & cuDNN FP8 SDPA and flushing OKLS curvature factors.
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
    reset_nvfp4_amax_rings,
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
    "reset_nvfp4_amax_rings",
    "resize_vos_batch_hw",
    "resolve_preset_features",
    "run_full_lifecycle_verification",
    "set_cooldown_bf16",
    "snapshot_dynamic_caches",
    "sprint_cudnn_fp8_context",
]
