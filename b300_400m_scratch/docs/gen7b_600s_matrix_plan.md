# Gen 7B `600.0 s` Mega-Showdown Matrix Plan (`59–63%+` Primary / `80–83%+` Custom Target)

**Author:** `arch-critic` (`#700` Item 4, CPU-only architectural & experimental synthesis)  
**Anchor Champions:**
- **Gen 6E `600.0 s` All-Time Record (`g6e_full_3_flagship_2tap_v6b`, [gen6e_full_summary.json](file:///home/catid/second/results_vos/gen6e_full/gen6e_full_summary.json)):** `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`, `4,125` st, `40.09 GB`, `0` spikes) → **`56.34%` Pri EMA / `56.67%` Occ@50 / `57.11%` S2L+HMM / `57.55% (57.74% HMM)` Causal ROI-Zoom / `69.02 D / 49.64 S / 50.36 L` / `76.53% (78.25% µ)` Cust / `78.75%` Cust ROI-Zoom**.
- **Gen 7A `120.0 s` Blockbusters (`#699`, [gen7a_screen_summary.json](file:///home/catid/second/results_vos/gen7a_screen/gen7a_screen_summary.json)):**
  - 🏆 **`g7a_3_ps4x_orig_gn`** (`PixelShuffle4x` orig `GN`): **`1,000` st (`+116`), `126.5 ms @ 512²` (`-23.4 ms`), `35.58 GB` (`-4.61 GB`)**, `#1` Raw (`47.59%`), `#1` Occ@50 (`47.99%` / `48.49%` BestOcc), `#1` S2L+HMM (`48.43%`), `#1` `DAVIS` (`59.43%`), **`+0.20` `F`-boundary (`50.77%`)**, **`#1` Cust Macro (`70.81%`, `+0.93`) / Cust µ (`71.75%`) / Cust RZ (`73.05%`, `+1.02`)**, `aot 71.61%` (`+6.18`)!
  - 🏆 **`g7a_6_dense_ic2_devos_lunc`** (`DecoderIterCorr2Pass + DeVOSDeformableSkip + L_unc`): **`#1` Pri EMA (`47.59%`, `+0.12`), `#1` Boundary `F` (`50.99%`, `+0.42`), `#1` Knee-HMM (`47.66%`), `#1` RZ+HMM (`48.71%`), `#1` `reapJ` (`26.62%`, `+0.58`), `+0.58` `SA-V` (`43.33%`)** despite `-90` fewer steps (`794` vs `884`)!
  - **`g7a_0_v7_lossless_ctrl`** (`F1–F5 + W3-1c 0.32 ms opt + asym_kv_min_hw=24 + hyena_wave3`): `+1.22 pp` Pri EMA (`46.25 → 47.47%`), `+112` st (`772 → 884`), `0` spikes!
  - **`g7a_8_dense_stage4_t16_real70`**: **`#1` `SA-V = 44.43%` (`+1.68 pp`!)**, diagnosing the exact 2 fixes (`v6b_lvos_balanced` weights on `real_t16_prefetcher` + `50/50` forward `T=8/T=16` interleave per `#680` Arm 4!).

**Total Suite Runtime:** `8 runs × 600.0 s` active training (**Wave 1 `Runs 1–4`, `~45 min` + Wave 2 `Runs 5–8`, `~46 min`** = **`~91 min` total** on `8× NVIDIA B300`, `mbs=4, ga=1, global_bs=32`).  
**100% From-Scratch & Orig-`GroupNorm` Policy Lock ([AGENTS.md](file:///home/catid/second/external/autolabel_video/AGENTS.md)):** Strictly **ZERO** pretrained weights/teachers (`NO SAM 2.1`, `NO DINOv2/DINOv3`), **ZERO** forbidden datasets (`NO Ego4D`, `NO EPIC-KITCHENS`, `NO AVA`, `NO HACS`, `0` `pvsg` in `v7_t16_real`), and **ZERO `RMSNorm2D`** (`17/17` or `16/16` original `nn.GroupNorm` accelerated losslessly by `S9 fused_gn_gelu`!).

---

## 1. Executive Synthesis: Why Gen 7B Drops `SPRINT` and Stacks Dense `PS4x-GN + IC2-DeVOS + S9 + NVFP4[0..6] + FP8-SDPA + Balanced T=16`

### 1.1 Hard Empirical Lessons From Gen 7A (`#699`) & Cross-Box `S9 + NVFP4` (`#693`, `#697`, `#698`)

1. **Dense `AsymKV(min_hw=24) + PS4x-GN` Crushed `SPRINT-VOS` on `8× B300` DDP:**
   - On `8× B300` DDP, `SPRINT` (`static_graph=False` + scatter) slowed `256²/384²` by `+20.7/+27.2 ms` (`813–855` st vs `884` `2-Tap` / `1,000` `PS4x`) and lost `-0.84 to -1.48 pp` Pri (`g7a_4/5`).
   - Meanwhile, **`PS4x-GN` Dense (`static_graph=True`)** hit **`126.5 ms @ 512²` (`1,000` st, `35.58 GB`)** — faster AND **`+0.88 to +1.52 pp` higher Pri** AND **`+1.21 to +1.48 pp` higher Cust** than `SPRINT`! Hence **all 8 Gen 7B runs use `DDP(static_graph=True)` Dense-Query `AsymKV(min_hw=24)`** (zero `SPRINT` DDP risk!).
2. **Exact `W3-1c` vs `W3-2b` & `tiny_zoom` Lock (`g7a_2` vs `g7a_0`):**
   - `W3-1c` (split pre/post `aux_conv`) + `W3-2a` ALREADY crushed live 8-GPU exposed `opt_p50` to **`0.32 ms`** across all 10 Gen 7A runs (`0` spikes, `0.0` bit-exact math!).
   - Conversely, `g7a_2` (`exact_cov_every=2 + staggered_refresh + tiny_zoom=0.10`) lost `-0.48 pp` Pri (`46.99%` vs `47.47%`) and `-6.18` `aot`. **Gen 7B Lock:** Keep **`exact_cov_every=1` (exact covariance)** and **`tiny_zoom_prob=0.20`** on all 8 runs (`W3-1c` already gives `0.32 ms` exposed opt with zero approximation risk!).
3. **`S9 fused_gn_gelu` + `NVFP4[0..6]` (`min_m=10k`, per-rank `RHT+SR`, FP32 `dw` fix) + `cuDNN FP8 SDPA (allow_asym_t8=True)` ([gen7b_s9_nvfp4_promotion_plan.md](file:///home/catid/second/docs/gen7b_s9_nvfp4_promotion_plan.md), [gen7b_nvfp4_s9_speed_audit.md](file:///home/catid/second/docs/gen7b_nvfp4_s9_speed_audit.md)):**
   - Adds **`-9.4 ms @ 512² T=8` / `-20.5 ms @ 512² T=16`** on top of Gen 7A (`2-Tap: 146.4 → 137.0 ms`, **`PS4x-GN: 124.3 → 116.5 ms` → `~5,940` steps in `600.0 s`!**) AND proved **`+0.39 pp` Pri HMM / `+0.84 pp` Cust Macro / `+1.97 pp` `reapJ`** in controlled `ult3` vs `ult1` A/B via unbiased RHT+SR plateau regularization + Step-90% pure-BF16 cooldown (`progress <= 0.91 and rem_steps >= 200` OKLS flush!).

### 1.2 Additive Gain Bridge (`56.34% → 59–63%+` Primary & `76.53% / 78.75% RZ → 80–83%+` Custom)

| Orthogonal Axis | Mechanism & Source | Projected Primary Lift (`600 s`) | Projected Custom Lift (`600 s`) |
|---|---|---:|---:|
| **Gen 6E `600 s` Record (`g6e_full_3`)** | `2-Tap`, `v6b_lvos`, `4,125` st, `148 ms @ 512²`, `4.22 ms` opt, unguarded `256²` `AsymKV` | `56.34%` EMA (`57.74%` RZ+HMM) | `76.53%` (`78.75%` RZ) |
| **1. Pure Lossless Speed + `min_hw=24` (`F1–F6` + `W3-1c 0.32 ms` + `S9 GN` + `hyena_wave3`)** | `4,125 → ~5,030` st (`+22%`!), zero `256²` `8×8` K/V collapse, `0` recompiles (`g7a_0` `+1.22 pp` @ `120 s`!) | **`+1.2 to +1.8 pp`** | **`+0.8 to +1.4 pp`** |
| **2. `PS4x-GN` + `NVFP4[0..6]` + `FP8-SDPA(allow_asym_t8)` (`g7b_4`)** | `~5,030 → ~5,940` st (`+44%` vs `g6e_full_3`!), `33.4 GiB`, unbiased per-rank RHT+SR (`ult3` `+0.39` HMM / `+1.97` `reapJ`) + `g7a_3` (`+0.93` Cust, `+0.77` DAVIS!) | **`+1.0 to +1.8 pp`** | **`+1.0 to +1.8 pp`** |
| **3. Decoder `IC2-DeVOS + L_unc` (`g7b_5/6`) OR `2H:2G:4A` `ult3` (`g7b_7`) OR Balanced Interleaved `T=16` (`g7b_8`)** | `#1` boundary `F` (`+0.42`) & `reapJ` (`+0.58`) from `IC2-DeVOS`; OR `4×` FA3D `ult3`; OR `+1.7–2.5 pp` `SA-V` from `50/50` interleaved `v6b`-weighted `T=16`! | **`+0.6 to +1.5 pp`** | **`+0.3 to +0.9 pp`** |
| **4. Exact 5-Tier Horizon-Law WDs (`#697`) + Zero-Cost Eval (`S2L+HMM` / `Causal ROI-Zoom`)** | Holds `Λ_OKLS = 0.385`, `Λ_MLP = 0.048`, `Λ_conv = 0.033` across `4,450–5,940` st + `+1.2–1.5 pp` Pri / `+1.8–2.5 pp` Cust from Causal `ROI-Zoom`! | **`+1.1 to +1.5 pp`** (RZ+HMM) | **`+1.8 to +2.5 pp`** (RZ) |
| **Combined Gen 7B Target Envelope** | **Conservative → Optimistic (`EMA` / `Causal ROI-Zoom+HMM`)** | **`59.0–61.5%` EMA / `60.5–63.5%+` RZ+HMM** | **`78.8–80.5%` EMA / `80.5–83.0%+` RZ** |

---

## 2. Locked Global Gen 7B `600.0 s` Defaults (Exact `#693` + `#697` + `#698` + `#700` Lock)

All 8 runs share these exact settings unless explicitly overridden in Section 3:

- **Budget & Calibration:** `budget_seconds: 600.0`, `self_calibrate_budget: 600.0`, `micro_batch_size: 4`, `grad_accum: 1`, `seed: 42`, `fp8_linear: true`, `fp8_recipe: "mxfp8"`, `fp8_min_m: 2048` (auto on `AsymKV`), `fp8_bf16_cooldown_frac: 0.10` (**Step-90% OKLS flush auto-fires at `progress <= 0.91 and rem_steps >= 200`**, giving `445–594` pure-BF16 convergence steps on every `600 s` run!).
- **Data & Weights:** `train_manifest: "/home/catid/second/data/manifests/train_manifest_v6b_lvos.json"` (`70,425` clips, SHA `c487ecac937ecb4b4ef8397833dc8ab3750b8fd0f927a064703fcdc524771bdc`), `dataset_weights: "v6b_lvos_balanced"` (`lvos_v2 7.00%`, `sav 27.50%`, Other-28 Custom `46.60%`), `extra_val_manifest: "/home/catid/second/data/manifests/custom_val_videos.json"`.
- **Gen 7B Lossless Systems Stack (Active `8/8`, `DDP(static_graph=True)`):**
  - `compile: false`, `channels_last_2d: true`, `compile_conv_heads: true` (`--compile-regions`), **`fused_gn_gelu: true`** (`S9 P1-K6`, `17/17` or `16/16` orig `GroupNorm` intact, pre-warmed in `regional_compile.py`), **`overlap_trunk_opt: true`** (`W3-4` + **`W3-1c` `0.32 ms` exposed opt** + **`W3-2a`**), **`F1b+F6`** (dedicated main-thread core `cpus[0]` at `3.8–3.9 GHz`, `prefetcher`/`OMP` on `cpus[1:]`, gated non-log CUDA events, `pending_max=20`, eager mmap + `prefetcher.prime(3)`, `prefetch_slots: 12`), **`asym_kv_min_hw=24`**, stateless **`hyena_wave3`**, `zclip: true`, `fused_zclip: true`, `sharded_ema: true`, `ema_update_every: 4`, `val_cache: true`, `val_batch_size: 16`, `bucket_cap_mb: 128`.
- **Optimizer Base & Exact `#697` Horizon-Law Tiers ([gen7b_nvfp4_horizon_law_spec.md](file:///home/catid/second/docs/gen7b_nvfp4_horizon_law_spec.md)):**
  - `optimizer: "hyb_norokls_normuon_v3"`, **`lr: 0.03`** (explicit on every run!), `mlp_lr: 0.00105`, `mlp_ns_precond: "aol"`, `aux_conv_lr: 0.001`, `aux_conv_ns_precond: "aol"`, `aux_corr_lr_scale: 1.5`, **`nesterov_alpha: 0.50`** (mandatory keep — cuts single-step NVFP4 SR injection `4×`!), `beta2: 0.95`, **`exact_cov_every: 1`** (exact covariance; `W3-1c` already achieves `0.32 ms` exposed opt without `g7a_2`'s `-0.48 pp` trade-off!).
  - **Three Active `#697` Horizon-Law Tiers Used Across Our 8 Runs (`Λ*_OKLS = 0.385`, `Λ*_MLP = 0.048`, `Λ*_conv = 0.033`, strict R10 `C-AdamW` decoupling):**
    - **Tier-T16A (`T ≈ 4,400–4,600` st — Run 6 `2-Tap + IC2-DeVOS`):** `weight_decay=0.0080`, `mlp_wd=0.028`, `aux_conv_wd=0.020`, `embed_wd=0.022`, `aux_lr=1.20e-3`.
    - **Tier-5K / Tier-T16B (`T ≈ 5,000–5,250` st — Runs 1, 2, 5, 8):** `weight_decay=0.0068`, `mlp_wd=0.024`, `aux_conv_wd=0.017`, `embed_wd=0.024`, `aux_lr=1.15e-3`.
    - **Tier-5.8K (`T ≈ 5,750–5,950` st — Runs 3, 4, 7 `PS4x-GN` Dense):** `weight_decay=0.0058`, `mlp_wd=0.021`, `aux_conv_wd=0.015`, `embed_wd=0.025`, `aux_lr=1.15e-3`.
- **Schedule, All 6 Zero-Cost Shadows, Loss & Dual-Val Lock:**
  - `lr_schedule: "wsd"`, `wsd_decay_type: "cosine"`, `wsd_decay_frac: 0.30`, `min_lr_ratio: 0.0`, `ema_mode: "power"`, `ema_power_sigmas: "0.025,0.060,0.105"`, `swa_tail_fracs: "0.05,0.10,0.15"` (`SWA_90` = `100%` pure-BF16 / `100%` Stage-4 safety net; `EMA(0.105)` & `SWA_85` = `#1` `LVOS`/`DAVIS` variance smoothing; `EMA(0.025)` & `SWA_95` = `#1` Custom Macro!).
  - Exact `g6e_full_3` / `g7a_0` `v6b` loss & augmentation lock (keeping **`tiny_zoom_prob: 0.20`**!), plus full Dual-Val: `occ_gate_sweep`, Knee-Protected HMM-Bayes (`0.85/0.72/0.70`), `eval_viterbi: true`, `eval_sam2long: true`, `eval_sam2long_best_only: true`, **`eval_roi_zoom: true`** (`causal_chunked`, `area_thresh: 0.005`, separate keys!).

---

## 3. Exact 8-Run `600.0 s` Gen 7B Mega-Showdown Matrix (`g7b_1`–`g7b_8`)

### 3.1 Master Matrix Overview (Every Run Spec, `#697` Tier & `#698` Projected Speed / VRAM)

| # | Run Name (Wave) | Preset (`Params`, `48/48` Tier-1, `1.0000×` ZeRO-1, orig `GN`) | Precision & Special Flags | ProgRes / `T=16` Stages | `#697` Horizon-Law Tier (`attn / mlp / conv / emb`, `aux_lr`) | Est. ms (`256 / 384 / 512` → Blend) | Est. `600 s` Steps (`Λ_OKLS`) | Est. Peak VRAM | Exact Scientific Role |
|---:|---|---|---|---|---|---:|---:|---:|---|
| **1** | **`g7b_1_2tap_s9_mxfp8_ctrl`** *(W1)* | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | **Pure MXFP8** + `S9 fused_gn_gelu` + `F1b+F6` + `W3-1c` + `min_hw=24` | `256:0.15, 384:0.35, 512:0.50` | **Tier-5K:** `0.0068 / 0.024 / 0.017 / 0.024`, `1.15e-3` | `90 / 93 / 142.5` → **`119.0 ms`** | **`~5,027`** (`0.380`) | `39.4 GB` | **Gen 6E → 7B Pure-MXFP8 Bridge (`+902` st vs `g6e_full_3` `56.34%`!)** + MXFP8 control for `#2` & `#3`! |
| **2** | **`g7b_2_2tap_s9_nvfp4_ult`** *(W1)* | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | **`+ NVFP4[0..6]` (`min_m=10k`, per-rank RHT+SR, FP32 `dw`) + `FP8 SDPA(allow_asym_t8)`** | `256:0.15, 384:0.35, 512:0.50` | **Tier-5K:** `0.0068 / 0.024 / 0.017 / 0.024`, `1.15e-3` | `90 / 91.2 / 137.0` → **`116.1 ms`** | **`~5,149`** (`0.389`) | `38.5 GB` | **Clean 1-Factor `NVFP4[0..6] + FP8-SDPA` Gate on `2-Tap`** (`#2` vs `#1`, mirroring `ult3` vs `ult1`!) |
| **3** | **`g7b_3_ps4x_s9_mxfp8`** *(W1)* | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.94M`) | **Pure MXFP8** + `S9 fused_gn_gelu` (NO NVFP4, NO FP8-SDPA) | `256:0.15, 384:0.35, 512:0.50` | **Tier-5.8K:** `0.0058 / 0.021 / 0.015 / 0.025`, `1.15e-3` | `84 / 81.3 / 122.4` → **`104.0 ms`** | **`~5,750`** (`0.371`) | `34.5 GB` | **Clean 1-Factor `PS4x-GN` vs `2-Tap` Gate (`#3` vs `#1`, `+723` st, `-4.9 GB`!)** + MXFP8 control for `#4`! |
| **4** | 🏆 **`g7b_4_ps4x_s9_nvfp4_flagship`** *(W1)* | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.94M`) | **`S9 + NVFP4[0..6] (min_m=10k) + FP8 SDPA(allow_asym_t8)`** | `256:0.15, 384:0.35, 512:0.50` | **Tier-5.8K:** `0.0058 / 0.021 / 0.015 / 0.025`, `1.15e-3` | `84 / 79.5 / 116.5` → **`100.7 ms`** | **`~5,939`** (`0.383`) | **`33.4 GB`** | **Flagship #1 (Star-Topology Hub!):** Fastest dense beast (`+44%` st vs `g6e_full_3`!); anchors **#3, #5, #7, #8**! |
| **5** | 🏆 **`g7b_5_ps4x_ic2_devos_nvfp4`** *(W2)* | **`corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8`** (`396.51M`) | **`PS4x-GN + IC2-DeVOS + L_unc(0.15/0.25)` + `S9 + NVFP4[0..6] + FP8 SDPA`** | `256:0.15, 384:0.35, 512:0.50` | **Tier-5K:** `0.0068 / 0.024 / 0.017 / 0.024`, `1.15e-3` | `88 / 87 / 131.0*` → **`112.5 ms`** | **`~5,310*`** (`0.401`) | `35.5 GB` | **Flagship #2 (Precision × Speed Chimera):** Fuses BOTH `#699` blockbusters (`PS4x-GN` + `IC2-DeVOS` + `L_unc`)! |
| **6** | **`g7b_6_2tap_ic2_devos_nvfp4`** *(W2)* | `corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8` (`396.47M`) | **`2-Tap + IC2-DeVOS + L_unc(0.15/0.25)` + `S9 + NVFP4[0..6] + FP8 SDPA`** | `256:0.15, 384:0.35, 512:0.50` | **Tier-T16A:** `0.0080 / 0.028 / 0.020 / 0.022`, `1.20e-3` | `96 / 100 / 155.0*` → **`130.5 ms`** | **`~4,580*`** (`0.407`) | `39.2 GB` | **Max-Skip `2-Tap + IC2-DeVOS` Gate (`#6` vs `#2` & `#5`):** Protects `s2` `256²` skip fidelity for `F`-boundary! |
| **7** | 🏆 **`g7b_7_ult3_2h2g4a_ps4x_nvfp4`** *(W2)* | **`corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8`** (`395.73M`) | **`ult3` `2H:2G:4A` (`4×` AsymKV + `4×` FP8 SDPA) + `PS4x-GN` + `S9 + NVFP4[0..6]`** | `256:0.15, 384:0.35, 512:0.50` | **Tier-5.8K:** `0.0058 / 0.021 / 0.015 / 0.025`, `1.15e-3` | `86 / 81 / 119.0` → **`103.0 ms`** | **`~5,805`** (`0.374`) | `33.8 GB` | **Flagship #3 (`ult3` `2:2` vs `3:1` Gate, `#7` vs `#4`):** Exact `gemini1` `#1` 5/5 Grand Slam macro ratio + `PS4x-GN`! |
| **8** | 🏆 **`g7b_8_ps4x_nvfp4_stage4_t16_inter50`** *(W2)* | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.94M`) | **`g7b_4` + Stage-4 `v7_t16_real` (`v6b` weights!) + `50/50` Fwd `T=8/T=16` Interleave!** | **`256:8:0.15, 384:8:0.25, 512:8:0.40, 512:16:0.20`** | **Tier-T16B / 5K:** `0.0068 / 0.024 / 0.017 / 0.024`, `1.15e-3` | `84 / 79.5 / 116.5 / 170.3†` → **`116.8 ms`** | **`~5,118`** (`0.387`) | **`54.5 GB`** (`20%` HBM!) | **Flagship #4 (Long-Horizon `SA-V/LVOS` Killer, `#8` vs `#4`):** `50%` native fwd `T=8` + `50%` `v6b`-weighted `T=16` (`70%` real + `30%` `gen7_safe`, `occ_aug=0.0`), `~512` `T=16` st! |

*Notes:* `*` `g7b_5/6` latency reflects Lane 1's `#700` `IC2-DeVOS` speedup pass (`+12..18 ms` vs `+24.8 ms` unoptimized in `g7a_6`); if pre-flight shows `g7b_5` `< 4,700` st, bump `g7b_5` from Tier-5K to Tier-T16A (`0.0080/0.028/0.020/0.022`) prior to launch. `†` `g7b_8` Stage-4 (`[0.80, 1.00]`) alternates `50%` `512² T=8` (`116.5/136.5 ms`) and `50%` `512² T=16` (`224.0/278.0 ms`) → Stage-4 mean `170.3 ms` (NVFP4 `[0.80, 0.90]`) / `207.3 ms` (pure BF16 `[0.90, 1.00]`) → **`116.8 ms` overall blended (`~5,118` st, `rem_steps ≈ 512 >= 200` at Step-90% OKLS flush!)**.

---

## 4. Pairwise Scientific Decision Matrix & Wave 1 → Wave 2 Adaptive Gate

### 4.1 All 7 Single-Factor Causal Questions Answered Cleanly (Zero Confounds)

| Pair | Exact Single-Factor Variable Isolated | Pass / Promotion Criterion |
|---|---|---|
| **`#1` vs `g6e_full_3` (`56.34%`)** | Lossless Gen 7 Stack (`F1b+F6` + `W3-1c 0.32 ms` + `S9 fused_gn_gelu` + `min_hw=24` + `hyena_wave3`, `+902` st) | Expect **`57.6–58.4%` Pri EMA (`+1.3–2.0 pp`)** & **`77.5–78.2%` Cust** (`79.5–80.2%` Cust RZ) at identical `2-Tap` MXFP8! |
| **`#2` vs `#1`** *(and **`#4` vs `#3`**)* | **`NVFP4[0..6] (min_m=10k, per-rank RHT+SR, FP32 dw) + FP8 SDPA(allow_asym_t8)`** (replicated across BOTH `2-Tap` & `PS4x-GN`!) | Lock `NVFP4[0..6] + FP8-SDPA` permanently if `mean(ΔPri) >= +0.20 pp` & `0` spikes (`ult3` proved `+0.39` HMM / `+1.97` `reapJ`!). |
| **`#3` vs `#1`** *(and **`#4` vs `#2`**)* | **`PixelShuffle4x` (orig `GN`) vs `2-Tap SimpleFPN`** (`+720–790` st, `-5.1 GB`) | Crown `PS4x-GN` as universal Gen 8 decoder if `#3/#4 >= #1/#2 + 0.30 pp` Pri & `#3/#4 >= #1/#2 + 0.50 pp` Cust with zero `F`-boundary regression! |
| **`#5` vs `#4`** *(and **`#6` vs `#2`**)* | **`DecoderIterCorr2Pass + DeVOSDeformableSkip + L_unc(0.15/0.25)`** on BOTH `PS4x-GN` and `2-Tap` | Promote `IC2-DeVOS` if it wins Pri EMA (`+0.4–1.0 pp`), Boundary `F` (`+0.5–1.0 pp`), and `reapJ` despite `-600` fewer steps! |
| **`#5` vs `#6`** | **`PS4x + IC2-DeVOS` vs `2-Tap + IC2-DeVOS`** | Resolves whether `PS4x`'s `+730` extra steps outweigh `2-Tap`'s `s2` skip when `IC2-DeVOS` already provides high-res `s4/s8` refinement! |
| **`#7` vs `#4`** | **`2H:2G:4A` (`4×` AsymKV + `4×` FP8-SDPA, `ult3` ratio) vs `3:1` (`2H:4G:2A`)** on `PS4x-GN + NVFP4` | Cleanly arbitrates `ult3` (`40.60%` HMM / `65.20%` Micro) vs `3:1` (`g6e_full_3` `#1` `LVOS`) at `~5,850` steps on `8× B300`! |
| **`#8` vs `#4`** | **Balanced `v6b`-Weighted Stage-4 `T=16` + `50/50` Forward `T=8/T=16` Interleave** (`~5,118` st, `54.5 GB`) | Promote Stage-4 Interleaved `T=16` to Final Grand Champion if `SA-V >= +1.2 pp` & `Pri >= +0.5 pp` with `Cust Macro >= #4 - 0.25 pp`! |

### 4.2 Wave 1 (`Runs 1–4`, `~45 min`) → Wave 2 (`Runs 5–8`, `~46 min`) Go/No-Go Gate

- **Wave 1 (`g7b_1..4`)** immediately locks **BOTH** `NVFP4[0..6] + FP8-SDPA` (`#2` vs `#1`, `#4` vs `#3`) **AND** `PS4x-GN` vs `2-Tap` (`#3` vs `#1`, `#4` vs `#2`) BEFORE Wave 2 starts!
  - **Safety Pivot #1 (NVFP4 Gate):** If BOTH `#2 < #1 - 0.30 pp` AND `#4 < #3 - 0.30 pp` (unlikely given `ult2`/`ult3` + 8× lower per-rank SR variance + FP32 `dw` fix!), set `nvfp4_mlp: false` on Wave 2 Runs `#5–#8` before launching Wave 2.
  - **Safety Pivot #2 (`PS4x` Gate):** If `#3/#4` beat `#1/#2` cleanly (expected from `g7a_3`'s blowout!) and break **`59–61%+` Pri / `80–82%+` Cust**, launch Wave 2 (`#5–#8`) immediately unchanged — and if `#5` (`PS4x + IC2-DeVOS`) AND `#8` (`PS4x + Stage-4 T=16 interleave50`) BOTH beat `#4`, our immediate **1-run Gen 7C Grand Finale** composes **`PS4x + IC2-DeVOS + Balanced Interleaved Stage-4 T=16`** (or `2H:2G:4A` if `#7` wins) for `62–64%+` Primary!

---

## 5. Mandatory 8-GPU Pre-Flight DDP Gate Before Launching `gen7b_full`

Once Lanes 1–2 (`#700` Items 1–2) post `[done]`, run a 3-check 8-GPU DDP smoke (`NCCL_NVLS_ENABLE=0`, temporary dir deleted after pass):
1. **Check 1 (`g7b_4` `PS4x-GN + S9 + NVFP4[0..6] + FP8-SDPA(allow_asym_t8)`, `DDP(static_graph=True)`, `24` st):** Walk all 4 transitions (`256²` MXFP8 dense `min_hw=24` → `384²` NVFP4 `AsymKV` → `512²` NVFP4 `AsymKV` + FP8 SDPA `(8200,2824)` → Step-90% BF16 CD + `okls_refreshed` check) → verify `16/16` orig `GN` / `0` `RMSNorm2D`, `48/48` Tier-1 / `1.0000×` ZeRO-1, `0` recompiles, `512² <= 122 ms`, `exposed opt <= 0.40 ms`, `F1b` `256² <= 88 ms`, `0.0` `ShardedEMA` restore diff.
2. **Check 2 (`g7b_5` `PS4x-GN + IC2-DeVOS + L_unc + NVFP4[0..6]` & `g7b_7` `2H:2G:4A PS4x-GN`, `20` st @ `512²`):** Confirm `0` NaNs/spikes, `IC2-DeVOS` speedup vs `g7a_6`'s `+24.8 ms`, `4×` FP8-SDPA active on `g7b_7`, and exact `Tier-5K` / `Tier-5.8K` step-count alignment!
3. **Check 3 (`g7b_8` `PS4x-GN + NVFP4[0..6] + Stage-4 T=16` `v6b`-weighted + `50/50` Forward `T=8/T=16` Interleave, `25` st):** Confirm `real_t16_prefetcher` uses `v6b_lvos_balanced` domain weights, Stage-4 alternates `50%` native `T=8` + `50%` `T=16` (`70%` real `a0e92641` + `30%` `gen7_safe`, `occ_aug=0.0`), `T=16` `512² <= 232 ms`, peak VRAM `< 60 GiB`, and Step-90% `NVFP4/FP8 → BF16` flush triggers iff `progress <= 0.91 and rem_steps >= 200`!
4. **Dry-Run & Compliance Lock:** `run_vos_study.py --phase custom --spec-file results_vos/specs/gen7b_full.json --output-dir results_vos/gen7b_full --nproc 8 --dry-run` exits `0`, all 8 locked manifest SHAs intact (`val 4484cfb5`, `custom_val 239345de`, `test 8d6c2212`, `v6b_lvos c487ecac`, `v7_t16_real a0e92641`, `results/`+`results_d4096/` `f25cd378992ed1c5`), GPUs 0–7 `0 MiB / 0%`.

---

## 6. Ready-to-Materialize `results_vos/specs/gen7b_full.json` Blueprint

> [!TIP]
> Once Lanes 1–2 (`#700` Items 1–2) confirm the exact first-class spec keys (`fused_gn_gelu`, `nvfp4_mlp`, `nvfp4_min_m`, `fp8_sdpa_allow_asym_t8`, `t16_t8_interleave_prob`), copy this exact JSON verbatim to `results_vos/specs/gen7b_full.json` (zero duplicate `--embed-weight-decay` flags; explicit `"lr": 0.03` on all 8 runs!).

```json
{
  "generation": "gen7b_full",
  "budget_seconds": 600.0,
  "defaults": {
    "train_manifest": "/home/catid/second/data/manifests/train_manifest_v6b_lvos.json",
    "dataset_weights": "v6b_lvos_balanced",
    "extra_val_manifest": "/home/catid/second/data/manifests/custom_val_videos.json",
    "micro_batch_size": 4,
    "grad_accum": 1,
    "compile": false,
    "channels_last_2d": true,
    "compile_conv_heads": true,
    "fused_gn_gelu": true,
    "overlap_trunk_opt": true,
    "loss_version": "v2",
    "lovasz_weight": 0.45,
    "ohem_anneal_start": 0.35,
    "ohem_anneal_end": 0.15,
    "aux_loss_weight": 0.35,
    "aux_loss_min_weight": 0.10,
    "occ_aug_v2": true,
    "occ_aug_prob": 0.20,
    "occ_max_frames": 4,
    "occ_cooldown_floor": 0.12,
    "occ_focal_gamma": 1.5,
    "occ_pos_weight": 0.75,
    "joint_empty_weight": 0.15,
    "empty_max_logit_weight": 0.30,
    "empty_logit_cooldown_floor": 0.20,
    "copy_paste_prob": 0.35,
    "hard_distractor_prob": 0.0,
    "frame_photo_drift_prob": 0.0,
    "frame_blur_prob": 0.0,
    "boundary_tversky_weight": 0.10,
    "corr_aux_weight": 0.10,
    "corr_aux_weight_end": 0.03,
    "tiny_zoom_prob": 0.20,
    "tiny_zoom_in_prob": 0.20,
    "aniso_ar_prob": 0.15,
    "anchor_swap_prob": 0.30,
    "anchor_swap_monotonic": true,
    "temporal_stride_prob": 0.25,
    "temporal_stride_v2": true,
    "prompt_jitter_prob": 0.25,
    "prompt_jitter_radius": 3,
    "prompt_part_drop_prob": 0.10,
    "aug_cooldown_frac": 0.25,
    "lr_schedule": "wsd",
    "wsd_decay_type": "cosine",
    "wsd_decay_frac": 0.30,
    "min_lr_ratio": 0.0,
    "zclip": true,
    "fused_zclip": true,
    "ema_mode": "power",
    "ema_power_sigmas": "0.025,0.060,0.105",
    "sharded_ema": true,
    "ema_update_every": 4,
    "swa_tail_fracs": "0.05,0.10,0.15",
    "val_batch_size": 16,
    "val_cache": true,
    "bucket_cap_mb": 128,
    "prefetch_slots": 12,
    "self_calibrate_budget": 600.0,
    "occ_gate_thresh": 0.5,
    "occ_gate_sweep": "0.50,0.60,0.65,0.70,0.75",
    "occ_joint_gamma_sweep": "0.15,0.25,0.35,0.50",
    "eval_hmm_bayes": true,
    "hmm_bayes_stay": 0.80,
    "hmm_bayes_stay_vis": 0.85,
    "hmm_bayes_stay_abs": 0.72,
    "hmm_bayes_tau_vis": 0.70,
    "hmm_bayes_gamma_sweep": "0.15,0.25,0.35,0.50,0.75",
    "eval_viterbi": true,
    "eval_sam2long": true,
    "eval_sam2long_best_only": true,
    "eval_roi_zoom": true,
    "roi_zoom_mode": "causal_chunked",
    "roi_zoom_area_thresh": 0.005,
    "prog_res_stages": "256:0.15,384:0.35,512:0.50",
    "prog_res_frac": 0.0,
    "prog_res_size": 384,
    "fp8_linear": true,
    "fp8_recipe": "mxfp8",
    "fp8_bf16_cooldown_frac": 0.10,
    "nvfp4_mlp": false,
    "nvfp4_min_m": 10000,
    "fp8_sdpa": false,
    "fp8_sdpa_allow_asym_t8": false,
    "lr": 0.03,
    "aux_lr": 0.00115,
    "weight_decay": 0.0068,
    "seed": 42,
    "optimizer_kwargs": {
      "mlp_lr": 0.00105,
      "mlp_wd": 0.024,
      "mlp_ns_precond": "aol",
      "aux_conv_lr": 0.001,
      "aux_conv_wd": 0.017,
      "aux_conv_ns_precond": "aol",
      "aux_corr_lr_scale": 1.5,
      "nesterov_alpha": 0.5
    }
  },
  "runs": [
    {
      "run_name": "g7b_1_2tap_s9_mxfp8_ctrl",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "extra_args": ["--embed-weight-decay", "0.024"]
    },
    {
      "run_name": "g7b_2_2tap_s9_nvfp4_ult",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "nvfp4_mlp": true,
      "nvfp4_min_m": 10000,
      "fp8_sdpa": true,
      "fp8_sdpa_allow_asym_t8": true,
      "extra_args": ["--embed-weight-decay", "0.024"]
    },
    {
      "run_name": "g7b_3_ps4x_s9_mxfp8",
      "model_preset": "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "weight_decay": 0.0058,
      "aux_lr": 0.00115,
      "optimizer_kwargs": {
        "mlp_wd": 0.021,
        "aux_conv_wd": 0.015
      },
      "extra_args": ["--embed-weight-decay", "0.025"]
    },
    {
      "run_name": "g7b_4_ps4x_s9_nvfp4_flagship",
      "model_preset": "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "nvfp4_mlp": true,
      "nvfp4_min_m": 10000,
      "fp8_sdpa": true,
      "fp8_sdpa_allow_asym_t8": true,
      "weight_decay": 0.0058,
      "aux_lr": 0.00115,
      "optimizer_kwargs": {
        "mlp_wd": 0.021,
        "aux_conv_wd": 0.015
      },
      "extra_args": ["--embed-weight-decay", "0.025"]
    },
    {
      "run_name": "g7b_5_ps4x_ic2_devos_nvfp4",
      "model_preset": "corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "nvfp4_mlp": true,
      "nvfp4_min_m": 10000,
      "fp8_sdpa": true,
      "fp8_sdpa_allow_asym_t8": true,
      "unc_weight": 0.15,
      "pass1_aux_weight": 0.25,
      "extra_args": ["--embed-weight-decay", "0.024"]
    },
    {
      "run_name": "g7b_6_2tap_ic2_devos_nvfp4",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "nvfp4_mlp": true,
      "nvfp4_min_m": 10000,
      "fp8_sdpa": true,
      "fp8_sdpa_allow_asym_t8": true,
      "unc_weight": 0.15,
      "pass1_aux_weight": 0.25,
      "weight_decay": 0.0080,
      "aux_lr": 0.00120,
      "optimizer_kwargs": {
        "mlp_wd": 0.028,
        "aux_conv_wd": 0.020
      },
      "extra_args": ["--embed-weight-decay", "0.022"]
    },
    {
      "run_name": "g7b_7_ult3_2h2g4a_ps4x_nvfp4",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "nvfp4_mlp": true,
      "nvfp4_min_m": 10000,
      "fp8_sdpa": true,
      "fp8_sdpa_allow_asym_t8": true,
      "weight_decay": 0.0058,
      "aux_lr": 0.00115,
      "optimizer_kwargs": {
        "mlp_wd": 0.021,
        "aux_conv_wd": 0.015
      },
      "extra_args": ["--embed-weight-decay", "0.025"]
    },
    {
      "run_name": "g7b_8_ps4x_nvfp4_stage4_t16_inter50",
      "model_preset": "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "nvfp4_mlp": true,
      "nvfp4_min_m": 10000,
      "fp8_sdpa": true,
      "fp8_sdpa_allow_asym_t8": true,
      "prog_res_stages": "256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20",
      "t16_manifest": "/home/catid/second/data/manifests/train_manifest_v7_t16_real.json",
      "t16_real_mix_prob": 0.70,
      "synthetic_t16_mode": "gen7_safe",
      "t16_occ_aug_prob": 0.0,
      "t16_t8_interleave_prob": 0.50,
      "extra_args": ["--embed-weight-decay", "0.024"]
    }
  ]
}
```

### Launch Command (After 8-GPU Gen 7B Pre-Flight Gate Passes)

```bash
NCCL_NVLS_ENABLE=0 /home/catid/second/.venv/bin/python scripts/run_vos_study.py \
  --phase custom \
  --spec-file results_vos/specs/gen7b_full.json \
  --output-dir results_vos/gen7b_full \
  --nproc 8 --resume
```
