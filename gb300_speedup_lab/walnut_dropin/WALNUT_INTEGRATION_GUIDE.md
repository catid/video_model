# `walnut` (`8× NVIDIA B300`) Drop-In Integration Guide (`gb300_speedup_lab/walnut_dropin`)

This guide provides the exact **1-call drop-in** recipe to deploy the verified **Gen 8B Wave-6/7/8** GB300 / B300 Track-1 + Track-2 speedup stack (`1c1e3da` `Q4 + Q2 PtrBank`, `2e2a2fc`/`f071e0a` `S14 L2/Q1`, `23ab640`/`8764b49` `Q3`, `38ca7f3`/`2253ab4` `PS4x-W8`, `c7a7f8b`/`d09714b` `PtrBank-W8`, `d2a236a` `OptW4`, `d140bf8` `S11`, `ad73ed9` `Wave-6A`, `8c0f96d` `g8b_arm1..3`, synced with live `1716a62` `b300_400m_scratch`) onto `walnut` (`8× B300`, `PyTorch 2.15+cu132`, `CUDA 13.2`, `cuDNN 9.26`, `Triton 3.9`, `train_vos.py`) with **100% original `nn.GroupNorm` intact (`16/16` PS4x or `17/17` base, `0` `RMSNorm2D`)**, **0 Dynamo recompiles**, **0 dynamic eval cache growth**, **bit-exact EMA/SWA validation restore**, and **proven real-data convergence parity**.

> [!IMPORTANT]
> **Full Executive Promotion Playbook:** For the complete **Gen 9 (`walnut` `8× B300`)** promotion spec (`5f39943`/`48ef101` `S17` Pure-Lossless records, `7e19b23`/`d29a69b` Gen 9 Chimera `44.20%` @ `180s` / `49.26%` @ `600s`, `dca44d8`/`5e32f47`/`82a56ea` `S16`, plus `c894017`/`56a2c7b` P0 Warning #5 `HOLD` on `4c32638`/`s17_gen9_gluon_ddp`), see [`gb300_frontier_archs/WALNUT_GEN9_PROMOTION_SPEC.md`](../../gb300_frontier_archs/WALNUT_GEN9_PROMOTION_SPEC.md). For prior Gen 8B history (`q1_arm1..4`, `1716a62` `91.73/105.8 ms`), see [`gb300_frontier_archs/WALNUT_GEN8_PROMOTION_SPEC.md`](../../gb300_frontier_archs/WALNUT_GEN8_PROMOTION_SPEC.md).

> [!NOTE]
> **`HOLD` LIFTED (`s17_gen9_gluon_ddp` / `gluon_nvfp4_hyena_sm103`):** the `c894017` / `56a2c7b` P0 Warning #5 regression (`4c32638` cast `w1/w2/wq/wk/wv/wo.to(bf16)` every forward → `FP32 -> BF16 -> NVFP4` double quantization, `+3.92..+6.68 ms/step`, `-1.86 pp` B4.2) is fixed by **`79a303c` Gluon v2** (direct `FP32 -> NVFP4` master-weight quant, `0.000000` step-0 FP32 parity, `-1.89/-2.10 ms` compiled `Arm 8`) and cleared end-to-end by the **`c56de53` iso-1390 `S18 + Gluon v2` un-HOLD proof (`44.77%` B4.2 / `45.22%` B4.3)**. The **`e4f7ebb` Gluon Option-2** FP8 `h_pos` save passed the **`1df60c4` iso-1390 precision gate** (`44.76%` B4.2 tie). New presets: `s19_gen9_gluon_ddp` and `s19_gen9_gluon_opt2_ddp` (see Option A00).

> [!WARNING]
> **Hard Empirical Laws (NEVER Violate in `walnut` Production):**
> 1. **NEVER** deploy `rmsnorm2d_stem_decoder` (`s6_rmsnorm2d`, `a2_nvfp4`, `a5_tier2_swa`) — replacing `GroupNorm` with `RMSNorm2D` loses `-3.28 pp` Primary HMM-Bayes. All Gen 9 (`s17_pure_*`, `s16_*`), Gen 8B (`s14_*`, `gen8b_ddp_*_nocg`), and Gen 7 (`s10_*`, `s9_*`) presets preserve `100%` original `nn.GroupNorm` via `s17_stem_gdn2_640_fast` / `fused_gn_gelu` + `stem_decoder_wave5` + `ps4x_sobel_wave8`.
> 2. **NEVER** deploy `nvfp4_skip_last_n=0` — `blocks[7]` (`nvfp4_skip_last_n=1`) MUST stay MXFP8 (`q1_arm3` vs `q1_arm1`: `-0.72 pp` Pri HMM / `-0.52 pp` Occ@50 regression if quantized to NVFP4).
> 3. **NEVER** deploy `TrunkCUDAGraph` on `8× B300` `DDP(static_graph=True)` (`--overlap-trunk-opt`) — use **`s17_pure_gen9_ddp`** / **`s17_pure_lossless_ddp`** (ZERO Trunk or Loss CUDAGraphs!) or live `1716a62` native `gen8b_full.json`.
> 4. **Use `Q3` (`hyena_q3_wave7.py`) for `S12` Hyena acceleration:** `Q3` fuses Pre/Post-FFT with zero saved intermediates across `T=8..16` (and `1716a62` integrates the `S12` fast path natively inside `second_opt/vos/hyena_nd.py`).

---

## 1. One-Call Drop-In for `train_vos.py`

### Option A00 — Gen 9B `S19` Wave-13 + Gluon v2 / Option-2 Flagships (`fad8eae`, `79a303c`, `e4f7ebb`)

`S19` (`s19_2tap_vosloss_fast`) is pure-lossless (`100%` orig `nn.GroupNorm`, `0` added params, exact `channels_last` DDP grad strides) and is applied by `apply_walnut_speedup_stack` as the **last** model patch (after `enable_channels_last_conv()`, `channels_last_1x1`, `ps4x_sobel_wave8`, `ic2_devos_fast_wave6`), matching the live 400M A/B order.

| Preset | Stack | Measured (`1× GB300`, 400M `2tap_ptr`) | CUDAGraphs |
| :--- | :--- | :--- | :---: |
| **`s19_pure_gen9_ddp`** | `s18_pure_gen9_ddp` + `s19_2tap_vosloss_fast` | `640²`: fwd+bwd `137.66 -> 131.07 ms` (`-6.59`), GPU `-7.13 ms`; `512²`: GPU `-4.1..-4.4 ms` (wall clock host-bound, within noise); VRAM `-0.04..-0.06 GiB` | **0 Trunk / 0 Loss** |
| `s19_pure_lossless_ddp` | `s18_pure_lossless_ddp` + `s19_2tap_vosloss_fast` | lossless stack, same `S19` kernels | **0 Trunk / 0 Loss** |
| `s19_pure_gen9_q1v2_cg` | `s18_pure_gen9_q1v2_cg` + `s19_2tap_vosloss_fast` | Solo/CG | Trunk only |
| **`s19_gen9_gluon_ddp`** | `s19_pure_gen9_ddp` + `gluon_nvfp4_hyena_sm103` (`79a303c`, applied after `S17 + S18`) | `79a303c`: `-1.89/-2.10 ms` compiled `Arm 8`; `c56de53` iso-1390 `44.77%` B4.2 | **0 Trunk / 0 Loss** |
| `s19_gen9_gluon_opt2_ddp` | `s19_gen9_gluon_ddp` + `gluon_nvfp4_fp8_hpre_opt2` (wraps Gluon v2) | `e4f7ebb`: `-0.35..-0.56 ms`, `-1.64 GiB` Arm 8 / `-3.36 GiB` `512² T=16`; `1df60c4` `44.76%` B4.2 tie | **0 Trunk / 0 Loss** |

### Option A0 — Gen 9B `S17 Pure-Lossless` & `S16` Flagships (`s17_pure_gen9_ddp`, `s17_pure_lossless_ddp`, `s17_pure_gen9_q1v2_cg`, `s16_*`, `s17_gen9_gluon_ddp`) — Live `1716a62`-Native 1-Line Drop-Ins!

Synced cleanly to live `1716a62` (`b300_400m_scratch/src/second_opt/vos/` — native `Hyena-Q3`, `GDN2-W6`, `CrossBlock L2`, `2-Tap+DeVOS+IC2+PtrBank`, `PS4x`) + **`5f39943` `S17` Pure-Lossless Wave-11 (`174/174` kernels `0` spills, `SMEM <= 48 KiB`, `0.0` determinism)** with **100% original `nn.GroupNorm` intact**, **`0` `RMSNorm2D`**, **`0` broken Gluon**, **`nvfp4_skip_last_n=1`**, and **zero `nn.Parameter` mutation**:

| Preset | Target Hardware / Mode | Full Kernel Stack | Measured `1× GB300` (`5f39943` / `48ef101` / `dca44d8` / `7e19b23` / `d29a69b`) | `512² / 640²` Peak VRAM | CUDAGraphs |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`s17_pure_gen9_ddp`** | **🏆 #1 `8× B300` DDP-Native Gen 9B Production Flagship** (`2-Tap+DeVOS+IC2+PtrBank`, `PtrBank+PS4x`, `v2`) | Full `s16_gen9_full_ddp` + **`s17_stem_gdn2_640_fast`** (Zero-barrier NHWC `GroupNorm+GELU` + `2.83×` faster `640²` `HyenaND3D`, **`0` Gluon!**) | **Preset `#90`: `129.38 ms` `512²` (FIRST SUB-`130 ms` `0`-CG!) / `173.89 ms` `640²` (`-14.88 ms`, FASTER than unpatched `384²` `174.46 ms`!!)**; `v2`: `115.97 ms` `512²` (`p90 122.37 ms`) | **`42.3–44.4 GiB`** / **`58.23 GiB` `640²`** | **0 Trunk / 0 Loss** |
| **`s17_pure_lossless_ddp`** | **🏆 #1 `8× B300` DDP-Native Pure Lossless Gen 9B** | Full `s16_lossless_ddp` + **`s17_stem_gdn2_640_fast`** (`0` NVFP4, `0` FP8 SDPA, `0` Gluon, `100%` orig `GroupNorm`!) | Pure-lossless `S17` (`-10.62 ms/step` `640²` HyenaND, `-2.91..-13.13 ms/step` pure GPU kernel sum vs `S16`!) | `~44–45 GiB` | **0 Trunk / 0 Loss** |
| **`s17_pure_gen9_q1v2_cg`** | **🏆 #1 `1× GB300` Solo/CG Gen 9B `Q1-v2 Hybrid skipA` Record** (`CorrHyena4DV2`) | Full `s16_gen9_q1v2_cg` + **`s17_stem_gdn2_640_fast`** (`skipA` MXFP8 accuracy protection + `TrunkCG`, `0` Gluon!) | **`77.71 / 112.39 / 98.52 ms`** (**`2.076×` blended, BEATS `113.02 ms` `ult3-Q1` @ `512²`!!**, `48ef101`) | **`26.58 / 34.34 GiB`** | Trunk only (`0` Loss) |
| **`s16_gen9_full_ddp`** | Gen 9A `8× B300` DDP Baseline Flagship (`S16` without `S17` Wave-11) | `S16 + hyena_640_wave10 + Q1-v2 Hybrid (skipA, min_m=8000, skip_last_n=1) + S15b FP8 SDPA + G9-S3 + VOSLossGen9V2 + HexaPowerEMASWA + DDP BF16 ZClip` | `115.51 ms` `512²` `v2`; Preset `#90`: `131.43 ms` `512²` / `188.77 ms` `640²`; `7e19b23` Chimera Arm 8 **`44.20%` `180s`** / `d29a69b` **`49.26%` `600s`**! | `42.3–44.3 GiB` / `58.23 GiB` `640²` | **0 Trunk / 0 Loss** |
| **`s16_lossless_ddp`** | Gen 9A `8× B300` DDP Pure Lossless | Live `1716a62` CrossBlock L2 + Gen 9 `MXFP8-v2` + `S16` + `hyena_640_wave10` + `Q2/PtrBank-W8` + `PS4x-W8` + `Q4` + `G9-S3` + `DDP BF16 ZClip` + `ShardedPowerModelEMA(k=4)` | Pure lossless `S16`: `107.00 / 134.22 / 123.34 ms` (`1.673×` @ `512²`, `0` CG) | `45.06 GiB` (`-2.00` vs S14) | **0 Trunk / 0 Loss** |
| **`s16_gen9_dense_cg`** | Solo/CG Sub-`100 ms` Blended Dense-Query (`S14-CG + S16`) | `S14-CG + ult3-W6 + Q1 + Q4 + S16 + G9-S3` (`17/17` orig `GroupNorm`, `0` token drop!) | **`76.74 / 113.02 / 98.51 ms`** (`2.076×` blended!) | **`34.34 GiB`** | Trunk only (`0` Loss) |
| **`s16_gen9_q1v2_cg`** | Live `1716a62` Solo/CG `Q1-v2 Hybrid skipA` (`S16`) | `native_asym_kv + Q1-v2 Hybrid (skipA) + S15b + S16 + hyena_640_wave10 + Q4 + G9-S3 + TrunkCG` | `78.99 / 114.73 / 100.44 ms` (`26.59 GiB` @ `384²`) | `34.34 GiB` | Trunk only (`0` Loss) |
| *`s17_gen9_gluon_ddp`* | `8× B300` DDP Gen 9 + Gluon (`HOLD` lifted: `79a303c` fix + `c56de53` proof; prefer `s19_gen9_gluon_ddp`) | `s16_gen9_full_ddp` + `gluon_nvfp4_hyena_sm103` (`79a303c` Gluon v2) | Pre-fix `4c32638` regressed `+3.92..+6.68 ms/step`; `79a303c`: `-1.89/-2.10 ms` compiled `Arm 8` fb | — | **0 Trunk / 0 Loss** |


```python
from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack

# 1-line drop-in right after optimizer / zclip / ema creation (works pre-DDP or on DDP model!):
stack = apply_walnut_speedup_stack(
    raw_model,
    criterion=criterion,
    optimizer=optimizer,
    zclip=zclip,
    ema=ema,
    partition=partition,
    sharding=sharding,
    preset="s17_pure_gen9_ddp",            # 🏆 #1 Verified 8x B300 DDP Flagship (5f39943+48ef101, 0 Gluon, 129.38ms 512^2 / 173.89ms 640^2!)
    nvfp4_skip_last_n=1,                   # LOCKED: blocks[7] stays MXFP8 (Law #2)
)
# After wrapping in DDP(stack.model, ...), attach zero-read BF16 all_reduce + ZClip norm comm hook:
# stack.attach_ddp_bf16_zclip_hook(ddp_model)
```

---

### Option A — Gen 8B Flagships (`s14_*` & `gen8b_ddp_*_nocg`) — ALL Literal 1-Line Post-Optimizer Drop-Ins!

Every Gen 8B preset preserves **100% of `nn.Parameter` IDs, `state_dict()` keys, and `16/16` (`PS4x`) / `17/17` (`v2`) original `nn.GroupNorm` modules in-place** — ZERO pre-partition split required!

| Preset | Target Hardware / Mode | Full Kernel Stack | Measured `1× GB300` (`384² / 512² / Blended`) | `512²` Peak VRAM | CUDAGraphs |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`gen8b_ddp_q1_nocg`** | **`8× B300` `walnut` DDP Production** (`MFBank+PS4x` / `PtrBank+PS4x` / `v2`) | `S14 Q1 (NVFP4 QKV/O + NVFP4[0..6] m10k + Wave-6A) + AsymKV + cuDNN FP8 SDPA + S11 + Q2 + Q3 + Q4 + PS4x-W8 + PtrBank-W8 + OptW3/W4` | Matches `walnut` `1716a62` native `gen8b_full.json` (**`91.73 ms` solo / `105.8 ms` 8-GPU** on `MFBank+PS4x`); `gemini1` `PtrBank+PS4x`: `141.9 / 201.5 ms` | `~39–47 GiB` | **0 Trunk / 0 Loss** |
| **`gen8b_ddp_l2_nocg`** | **`8× B300` `walnut` DDP Pure Lossless** | `S14 L2 + S11 + Q2 + Q3 + Q4 + PS4x-W8 + PtrBank-W8 + OptW3/W4` (pure MXFP8, `0` NVFP4, `0` AsymKV) | **`109.52 / 147.62 / 132.38 ms`** (`1.521×` @ `512²`, `1c1e3da`!) | `47.06 GiB` | **0 Trunk / 0 Loss** |
| **`s14_q1_ult3`** | **`1× GB300` #1 ALL-TIME Dense-Query `T=8`** | `gen8b_ddp_q1_nocg` + `TrunkCUDAGraph(max_cached_stages=1)` | **`84.88 / 126.60 / 109.91 ms`** (**`1.861×`, FIRST SUB-`110 ms`!**, `1c1e3da`) | **`34.34 GiB`** | Trunk only (`0` Loss) |
| **`s14_q1_ult5_t16`** | **`1× GB300` #1 ALL-TIME Unified `T=8 + T=16`** | `s14_q1_ult3` + auto `TrunkCUDAGraph(max_cached_stages=2)` (`0` evictions on `T=8<->16`!) | Sub-`110 ms` `T=8` + `~218–235 ms` `T=16` (`44%+` `T=16` HMM tier!) | `34.3 / 50.8 GiB` | Trunk `2`-stage (`0` Loss) |
| **`s14_lossless`** | **`1× GB300` #1 ALL-TIME Pure Lossless** | `gen8b_ddp_l2_nocg` + `TrunkCUDAGraph(max_cached_stages=1)` | **`95.24 / 151.13 / 128.78 ms`** (**`1.588×` vs S0!**, `1c1e3da`) | **`34.58 GiB`** | Trunk only (`0` Loss) |

Drop **one call** right after `create_vos_optimizer` / `GPUZClip` / `PowerModelEMA` and before `DDP(...)` / the main loop:

```python
from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack

# Right after raw_model, criterion, optimizer, zclip, ema, partition, sharding are built:
stack = apply_walnut_speedup_stack(
    raw_model,
    criterion=criterion,
    optimizer=optimizer,
    zclip=zclip,
    ema=ema,
    partition=partition,
    sharding=sharding,
    preset="gen8b_ddp_q1_nocg",            # 8x B300 DDP! Or "s14_q1_ult3" / "s14_q1_ult5_t16" / "s14_lossless" / "gen8b_ddp_l2_nocg"
    enable_pipelined_allgather=True,       # Auto-enabled whenever sharding.world_size > 1 (2x BF16 all_gather)
    nvfp4_skip_last_n=1,                   # LOCKED: blocks[7] stays MXFP8 (Law #2)
)
raw_model = stack.raw_model                # 16/16 or 17/17 original GroupNorm + PS4x-W8 (0 DDP stride warnings!) + PtrBank-W8 + Q2 + Q3 + S11 + S14!
criterion = stack.criterion                # VOSLossQ4 (Pure-Triton 3.9, 0 Loss CUDAGraphs, supports L_dist_margin + L_unc + L_pass1!)
optimizer = stack.optimizer                # PipelinedHybridOptimizer + W6/Wave-2 + OptW3 (TMA SYRK) + OptW4 (OKLS TMA SYRK)
zclip = stack.zclip                        # FusedGPUZClip (native set_fused_clip_scale, deletes 3.17 GB _foreach_mul_)
ema = stack.ema                            # ShardedPowerModelEMA(k=4) (-4.05 GiB/GPU on 8-GPU)
sharding = stack.sharding                  # SplitPhaseShardingPlan (MLP 65.2% + Attn 34.8%)
```

> [!TIP]
> **Native Live `1716a62` `8× B300` Alternative:** On live `b300_400m_scratch` (`1716a62`), the core Gen 8B stack (`PtrBank-W8 + PS4x-W8 + Q2 + S12 + S13 + S14 L2/Q1 + 0.003 ms SymInt aug + scale_jitter=0.25`) is already ported natively into `second_opt/vos/` alongside Preset `#90` (`corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8`) and `results_vos/specs/gen8b_full.json` (`91.73 ms` solo / `105.8 ms` 8-GPU gated on `MFBank + PS4x`). Use `walnut_dropin` whenever you want 1-line lab composition (`VOSLossQ4`, `OptW4`, `S11`, `Q3`, `PipelinedHybridOptimizer`, `ShardedPowerModelEMA` / `LateTailSWA`) or unified `1× GB300` `TrunkCUDAGraph` sweeps (`s14_q1_ult3`, `s14_q1_ult5_t16`, `s14_lossless`).

> **Optional `-4.65 GiB/GPU` EMA replacement:** pass `ema_mode="late_tail_swa", swa_preset="swa_85", swa_total_steps=args.steps` on ANY Gen 8B preset (or use Gen-7 `*_swa` presets) to replace 3× FP32 `PowerModelEMA` with lazy pure-BF16 Philox-SR `LateTailSWA` (`0 B` & `0.00 ms` for the first 85% of training; `0.11 GiB/GPU` sharded in the final 15%).

---

### Option B — Gen-7 Legacy Presets (`s10_*`, `s9_*`, `s9_ult2_nvfp4_cudnn_fp8`, `s6_*`)

All prior Gen-7 Wave-4/5 presets (`s10_lossless`, `s10_lossless_no_cg`, `s10_ult3_nvfp4_dense_asymkv`, `s10_ult5_nvfp4_dense_asymkv_t16`, `s9_lossless`, `s9_asymkv_champ`, `s9_ult2_nvfp4_cudnn_fp8`, `s9_sprint_*`, `a12_*`, `s6_lossless`) remain **100% backward compatible** on live `1716a62` (`lifecycle_e2e.py` automatically syncs `CorrHyena4DV3._enable_crossblock_l2 = False` for non-S14 legacy lab trunk subclasses so `1716a62` never silently bypasses them!).

For parameter-mutating `SPRINT-VOS` presets (`s9_ult2_*`, `s9_sprint_*`, `a12_*`), use the 2-line split (`apply_walnut_pre_opt_stack` before `partition_vos_model`, then `apply_walnut_speedup_stack` after optimizer creation) and wrap forward+backward in `with stack.sprint_cudnn_fp8_context():`.

---

## 2. Exact `train_vos.py` Lifecycle Hooks (Zero Recompiles & Zero Cache Growth)

All production lifecycle transitions are verified end-to-end on real staged `/dev/shm/gb300_vos` clips in [`tests/test_walnut_dropin.py`](../tests/test_walnut_dropin.py):

1. **Progressive Resolution (`256² -> 384² -> 512² -> 512² T=16`) + NVFP4 Amax-Ring Reset (`0` Steady Recompiles):**
   ```python
   # Call RIGHT AT every ProgRes resolution transition (256^2 -> 384^2 -> 512^2 -> T=16) so stale
   # smaller-resolution delayed-amax history never clips Step-1 activations at the new resolution!
   # Resets BOTH lab Wave-6A/Q1 rings AND native 1716a62 NVFP4/NVFP4-QKV rings (`0` recompiles!).
   stack.reset_nvfp4_amax_rings()
   ```
   - Keep existing `criterion.set_ohem_top_frac(...)`, `criterion.set_aux_weight(...)`, `criterion.set_corr_aux_weight(...)`, `criterion.set_empty_max_logit_weight(...)`, and `criterion.set_boundary_tversky_weight(...)` calls unchanged! `VOSLossQ4`, `FastVOSLossV2Wave3`, and `CompilableVOSLoss` all back annealed scalars with 0-D GPU buffers (**`0` Dynamo recompiles**).
   - `gen8b_ddp_l2_nocg` & `gen8b_ddp_q1_nocg` use **0 Trunk CUDAGraphs and 0 Loss CUDAGraphs** (native dynamic resolution transitions, `0` graph-pool VRAM!).
   - `s14_q1_ult5_t16` auto-configures `TrunkCUDAGraph(max_cached_stages=2)` + `VOSLossQ4` (`0` loss CG), retaining BOTH `512² T=8` and `512² T=16` trunk stages simultaneously (**`0` evictions** during `T=8 <-> T=16` interleaving!).

2. **Step-90% BF16 Cooldown (`progress >= 0.90`, `0` Recompiles — NEVER flush OKLS at `>= 0.94`):**
   ```python
   # Toggles 48x MXFP8 + 7x NVFP4 MLP + 6x NVFP4-QKV (both lab & native 1716a62!) +
   # 4x/2x cuDNN FP8 SDPA -> BF16 & flushes OKLS curvature factors (0 recompiles!).
   # Law #4 guard: pass flush_okls=False if remaining steps < 150 or progress >= 0.94!
   if progress >= 0.90:
       stack.set_cooldown_bf16(enabled=False, flush_okls=(remaining_steps >= 150 and progress < 0.94))
   ```

3. **8-GPU Pipelined Step + Overlapped Sharded EMA/SWA:**
   ```python
   # Overlaps MLP BF16 all_gather behind NorOKLS, Attn BF16 all_gather behind aux_opt + ShardedEMA/SWA!
   resolver = optimizer.step_async(ema=ema, ema_step=step)
   # Call resolver() only after next sync / log step (reads CUDA event timings).
   ```

4. **Variable-Aspect Mid-Run Validation (`0` Dynamic Cache Growth, `0` Post-Val Recompiles, `0` Extra CG Captures):**
   ```python
   with stack.ema_context(sigma=0.060) as swapped:   # Works identically for PowerEMA, ShardedEMA, & LateTailSWA!
       raw_model.eval()
       with stack.eval_guard(), torch.inference_mode():
           metrics = evaluate_vos_validation(raw_model, val_loader, criterion, ...)
       raw_model.train()
   # Guaranteed: bit-exact live FP32 weight restore (0.0 max diff), 0 cache growth, 0 post-val recompiles,
   # and 0 spurious TrunkCUDAGraph captures during variable-aspect validation!
   ```

5. **DDP Bucketing Recommendation (`walnut` 8× B300):**
   Wrap `model` with `build_ddp_kwargs(raw_model, bucket_cap_mb=128, static_graph=True)` (`gradient_as_bucket_view=True`, `broadcast_buffers=False`) from `gb300_speedup_lab/compile_stem/ddp_calib_helpers.py` and warm up `prefetcher` before the first `dist.barrier()`. `ps4x_sobel_wave8(fix_1x1_ddp_grad_stride=True)` runs automatically AFTER `channels_last_1x1` so `SobelS4PixelShuffle4x.weight_net[0].conv.weight` stays contiguous (`0` `reducer.cpp:337` warnings!).

---

## 3. Exact `1× GB300` Measured (`1c1e3da` / `1716a62`) vs `8× B300` (`walnut`) Step Times & VRAM

| Stack / Preset (`Commit`) | `1× GB300` Measured (`384² / 512² / Blended`) | `1× GB300` `512²` VRAM (`Δ`) | `8× B300` Blended (`Speedup vs 198.7 ms`) | `8× B300` `600 s` Steps (`Δ`) | `8× B300` `512²` VRAM (`Δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** (`S0`, `0e15fad`) | `174.5 / 224.5 / 204.5 ms` | `61.74 GiB` (`—`) | `198.7 ms` (`1.00×`) | `3,020` (`—`) | `~55.0 GiB` (`—`) |
| **`gen8b_ddp_l2_nocg`** (`S14+Q4` Non-CG Pure Lossless, `1c1e3da`) | **`109.52 / 147.62 / 132.38 ms`** (`1.521×` @ `512²`) | `47.06 GiB` (`-14.68`) | **`~139.0 ms`** (`1.43×`, DDP-native!) | **`~4,315`** (`+1,295`) | **`~36.3 GiB`** (`-18.7`) |
| **`s14_lossless`** (**#1 ALL-TIME Pure Lossless**, `S14-CG+Q4`, `1c1e3da`) | **`95.24 / 151.13 / 128.78 ms`** (**`1.588×`!**) | **`34.58 GiB`** (`-27.16`!) | `1× GB300` CG flagship *(use `gen8b_ddp_l2_nocg` on 8-GPU DDP)* | `—` | `—` |
| **`s14_q1_ult3`** (**#1 ALL-TIME Dense-Q `T=8`**, `S14-CG+Q1+Q4`, `1c1e3da`) | **`84.88 / 126.60 / 109.91 ms`** (**`1.861×`, FIRST SUB-`110 ms`!**) | **`34.34 GiB`** (`-27.40`!) | `1× GB300` CG flagship *(use `gen8b_ddp_q1_nocg` on 8-GPU DDP)* | `—` | `—` |
| **`gen8b_ddp_q1_nocg` / `1716a62` `gen8b_full.json`** (**#1 `8× B300` Production**, `MFBank+PS4x`) | **`91.73 ms` solo** (`walnut` `1716a62` `512²` `MFBank+PS4x`; `gemini1` `PtrBank+PS4x`: `141.9 / 201.5 ms`) | `~39–47 GiB` (`0` CG!) | **`105.8 ms` MEASURED `8× B300`** (**`1.88×`!**) | **`~5,670–6,050`** (**`+2,650+`**!) | **`~34–38 GiB`** (`-17..21`) |
| *Gen-7 `s10_lossless`* (`S10-CG + OptW3`, `b3e4db7`) | `97.75 / 155.73 / 132.54 ms` (`1.543×`) | `34.65 GiB` (`-27.09`) | `~140.6 ms` (`1.41×`) | `~4,270` (`+1,250`) | `~23.9 GiB` (`-31.1`) |
| *Gen-7 `s10_ult5_nvfp4_dense_asymkv_t16`* (`189a65f`) | `277.6 ms` (`512² T=16`) | `53.08 GiB` (`T=16`) | `~255–265 ms` (`T=16`) | `~4,450` | `~42.3 GiB` (`T=16`) |
| *Legacy `s6_lossless`* (`f488fab`) | `107.7 / 171.5 / 146.0 ms` (`1.401×`) | `50.34 GiB` (`-11.40`) | `~152.5 ms` (`1.30×`) | `~3,930` (`+910`) | `~39.6 GiB` (`-15.4`) |

---

## 4. Verified Real-Data Convergence Parity Summary

- **`1c1e3da` (`Q4` `VOSLossQ4` + `Q2 PtrBank` + `S14`):** `162/162` GB300 pytest PASS (`0` spills, `SMEM <= 99 KiB`, `0.0` determinism), bit-exact loss parity across all 12 loss terms (including `L_dist_margin`, `L_unc`, `L_pass1`), `0` Loss CUDAGraphs (`-302 MiB`), breaking sub-`110 ms` blended (`109.91 ms`, `1.861×`) on 100% dense-query `corrgdn2_v2_2048_l8`!
- **`q1_arm1..4` (`180s` & `600s` Track-2 `Q1` NVFP4-QKV Gate, `2be8f51` + `bbd1c35`):** `q1_arm1` (`S14-CG + Q1`, `skip_last_n=1`, `min_m=10k`) hit **#1 ALL-TIME `180s` `T=8` `42.24%` Primary HMM (`+1.64 pp` over `ult3`)**, `65.87%` Cust Micro, **`1,645` steps** (`+211` st in `180 s`!), and `q1_arm4_600s` hit **`50.80%` `T=16` HMM (`+1.19 pp`), `70.25%` Cust Macro / `71.03%` Micro (`5,071` st)**. `q1_arm3` (`skip_last_n=0`) dropped **`-0.72 pp` HMM / `-0.52 pp` Occ@50** -> locking `nvfp4_skip_last_n=1` permanently!
- **`1716a62` `walnut` Live Gen 8B Gate (`5/5` 8-GPU PASS) & `gemini1` `PtrBank+PS4x` (`5e643ae`):** `walnut` `1716a62` `gen8b_full.json` (`MFBank + PS4x`, `W8 + S12 + S13 + S14 L2/Q1`, `0.003 ms` SymInt aug) passed 5/5 8-GPU gates at **`91.73 ms` solo / `105.8 ms` 8-GPU** with `0` NaNs and `0` DDP stride warnings; on `gemini1`, `g8b_ptrbank_ldist_s14_q1_t16` (`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`, `0` CG) verified `141.9 ms` (`512² T=8`) / `201.5 ms` (`512² T=16`) with `+0.89 pp` `T=16` Raw & `+1.91/+1.30/+0.74 pp` on crowded distractor datasets (`personpath22`/`dancetrack`/`mosev2`).
- **Full `180s` `1,883`-Track Dual-Val & Gen 8A/8B Leaderboard (incl. `8c0f96d` `g8b_arm1..3` `R14` + `6500st` WD + `HFlip-TTA`):** See [`gb300_frontier_archs/WALNUT_GEN8_PROMOTION_SPEC.md`](../../gb300_frontier_archs/WALNUT_GEN8_PROMOTION_SPEC.md).

---

## 5. Verification Commands

```bash
source /home/catid/video_model/gb300_speedup_lab/infra/env.sh

# 1. CPU preset & wiring contract checks (instant, 0 GPU hold):
CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -v \
  /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py

# 2. Full Gen 8B (`s14_*`, `gen8b_ddp_*_nocg`) + Gen 7 (`s10_*`, `s9_*`, `ult2/3/5`, 8-GPU) GB300 suite:
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py
```
