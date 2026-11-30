"""1-Call `walnut` Drop-In Speedup Integration, Full Lifecycle Verification, & Real-Data Convergence Parity.

Public entry points:
  - `WALNUT_PRESETS`: Canonical verified presets —
      * Gen 9B `S19` Wave-13 Pure-Lossless + Gluon v2 / Option-2 Flagships (`fad8eae`, `79a303c`, `e4f7ebb`):
        - `s19_pure_gen9_ddp` / `s19_pure_lossless_ddp` / `s19_pure_gen9_q1v2_cg`: the matching `s18_*` flagship +
          `s19_2tap_vosloss_fast` (applied last, after channels-last + PS4x-W8; `640²` `-6.59 ms` fwd+bwd /
          `-7.13 ms` GPU, `512²` `-4.1..-4.4 ms` GPU, `100%` orig `GroupNorm`, `0` added params).
        - `s19_gen9_gluon_ddp`: `s19_pure_gen9_ddp` + `79a303c` Gluon v2 (`HOLD` lifted per `c56de53` iso-1390 proof).
        - `s19_gen9_gluon_opt2_ddp`: + `e4f7ebb` Gluon Option-2 FP8 `h_pos` save (`1df60c4` precision gate,
          `-1.64..-3.36 GiB` VRAM).
      * Gen 9B `S18 + Opt Wave-6` Pure-Lossless 1-Line Flagships (ALL literal 1-line post-optimizer drop-ins,
        `100%` original `GroupNorm` intact, ZERO `RMSNorm2D`, ZERO `HOLD` Gluon, `nvfp4_skip_last_n=1`, synced
        cleanly to live `1716a62` + `5f39943` `S17` + `2a665dc` `S18` + `f05faa1` `Opt Wave-6`!):
        - `s18_pure_gen9_ddp` (**🏆 #1 `8× B300` DDP-Native Gen 9B Production Flagship**, `0` CG, `0` Gluon):
          `s17_pure_gen9_ddp` + `s18_corr_loss_640_fast` (`-3.48 ms` PS4x / `-2.45 ms` 2-Tap @ `640²`, `0` spills) +
          `opt_wave6_fused_step` (`-4.15 ms` `1× GB300` / `-0.56..0.90 ms` `opt+ema` & `-3.81 ms` full `8× B300`, `0` spills).
        - `s18_pure_lossless_ddp` (**#1 `8× B300` DDP-Native Pure Lossless Gen 9B**, `0` NVFP4, `0` FP8 SDPA, `0` Gluon, `0` CG):
          `s17_pure_lossless_ddp` + `s18_corr_loss_640_fast` + `opt_wave6_fused_step`.
        - `s18_pure_gen9_q1v2_cg` (**#1 `1× GB300` Solo/CG Gen 9B `Q1-v2 Hybrid skipA` Flagship**, `0` Gluon):
          `s17_pure_gen9_q1v2_cg` + `s18_corr_loss_640_fast` + `opt_wave6_fused_step`.
      * Gen 9B `S17 Pure-Lossless` Flagships (frozen backwards-compatible 1-line drop-ins, `5f39943` + `48ef101`):
        - `s17_pure_gen9_ddp` (**🏆 #1 `8× B300` DDP-Native Gen 9B Production Flagship**, `0` CG — Preset `#90`:
          **`129.38 ms` `512²` FIRST SUB-`130 ms` `0`-CG / `173.89 ms` `640²` FASTER than unpatched `384²`!**):
          `s16_gen9_full_ddp` + `s17_stem_gdn2_640_fast` (`174/174` kernels `0` spills, `SMEM <= 48 KiB`, `0.0` det).
        - `s17_pure_lossless_ddp` (**#1 `8× B300` DDP-Native Pure Lossless Gen 9B**, `0` NVFP4, `0` FP8 SDPA, `0` CG):
          `s16_lossless_ddp` + `s17_stem_gdn2_640_fast`.
        - `s17_pure_gen9_q1v2_cg` (**#1 `1× GB300` Solo/CG Gen 9B Record**, `48ef101`):
          `s16_gen9_q1v2_cg` + `s17_stem_gdn2_640_fast` -> **`77.71 / 112.39 / 98.52 ms` (`2.076×`, beats `ult3-Q1` @ `512²`!)**.
        - `s17_gen9_gluon_ddp` (`HOLD` lifted: `79a303c` Gluon v2 fix + `c56de53` iso-1390 un-HOLD proof).
      * Gen 9A `S16` Flagships (`s16_gen9_full_ddp`, `s16_lossless_ddp`, `s16_gen9_dense_cg`, `s16_gen9_q1v2_cg`):
        - `s16_lossless_ddp` (**#1 `8× B300` DDP-Native Pure Lossless Gen 9**, `0` CG): live `1716a62` native
          `CrossBlock L2 + Hyena-Q3 + GDN2-W6` + Gen 9 `MXFP8-v2` + `S16` (`gen9_decoder_2tap_ic2_fast`) +
          `hyena_640_wave10` (`640²/768²/1024²` safe!) + `G9-S3` (`rf=32, c=8`) + `Q4` (`0` Loss CG) +
          `DDP BF16 ZClip` + `ShardedPowerModelEMA(k=4)`.
        - `s16_gen9_full_ddp` (**#1 `8× B300` DDP-Native Gen 9A Flagship**, `0` CG — `115.51 ms` `512²` /
          `188.77 ms` `640²` Preset `#90` @ `58.23 GiB` / `82a56ea` Arm 2 ALL-TIME `180s` `41.30% / 42.89%`!):
          `S16` + `hyena_640_wave10` + `Q1-v2 Hybrid (skipA, min_m=8000, skip_last_n=1)` + `S15b` FP8 SDPA +
          `G9-S3` + `VOSLossGen9V2` (pure `L_dist v2`, `L_proto=0, L_flicker=0`) + `HexaPowerEMASWA` (`gen9_cd10`) +
          `DDP BF16 ZClip`.
        - `s16_gen9_dense_cg` (**#1 ALL-TIME Solo/CG Sub-`100 ms` Blended 100% Dense-Query Record**, `dca44d8`):
          `S14-CG + ult3-W6 + Q1 + Q4 + S16 + G9-S3` -> **`76.74 / 113.02 / 98.51 ms` (`2.076×` blended, `34.34 GiB`)**!
        - `s16_gen9_q1v2_cg` (Live `1716a62` Solo/CG `Q1-v2 Hybrid skipA + S15b + S16 + Q4 + G9-S3 + TrunkCG` ->
          **`78.99 / 114.73 / 100.44 ms`**, `26.59 / 34.34 GiB`).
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
    wrap_ema_for_native_train_vos,
    NativeTrainVOSEMAAdapter,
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
    "wrap_ema_for_native_train_vos",
    "NativeTrainVOSEMAAdapter",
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
