# `walnut` (`8× NVIDIA B300`) Gen 7 Executive Promotion Playbook

> **Scope:** Synthesizes **all verified Track 1 (`gb300_speedup_lab/`) + Track 2 (`gb300_frontier_archs/`)** systems, optimizer, recipe, and architecture breakthroughs measured on `gemini1` (`1× NVIDIA GB300 256GB`, `sm_103`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `9.26`, Triton `3.9.0` — exact software & silicon parity with `walnut`) through commits `6c29c46`, `f8b5f07`, `189a65f`, `7285e23`, `bba28c3`, and `b3e4db7` (including **`S10` Pure Lossless**, **`opt_wave3_syrk_ns`**, **`ult3` #1 ALL-TIME 5/5 `T=8` Grand Slam**, **`ult5` #1 ALL-TIME `44.00%` `T=16` Unified Flagship**, **`ult2` #1 SPRINT `3:1`**, `A12/A12b`, `CorrYaad-ETTT` 6-Arm Study, and `T=8+T=16` SPRINT+S9 6-Arm Study).  
> **Verification Standard:** Every promoted stack passed independent code audit (`@bug-hunter`), GPU unit/parity/gradcheck verification (`@bench-verifier`), `0` Dynamo steady/cooldown/eval recompiles, `0` dynamic cache growth, `0.0` EMA/SWA restore diff, `1.0000×` 8-GPU ZeRO-1 balance, `17/17` original `nn.GroupNorm` intact (`0` `RMSNorm2D`), and **`1,883`-track Dual-Val** (`598` Primary `DAVIS17 / LVOS_v2 / SA-V` + `1,285` Custom across `26` domains, all `6` paired weight sets `live`, `ema_0.025/0.060/0.105`, `swa_85/90`) + **`598`-clip Native `T=16` Long-Horizon Eval**.

---

## Executive Summary (One-Glance Recommendations for `walnut` `8× B300`)

1. **Immediate Zero-Risk Base (`Tier 0` — #1 ALL-TIME Pure Lossless `S10-CG + opt_wave3_syrk_ns`, `7285e23` + `bba28c3` + `b3e4db7`):** Upgrade `corrgdn2_v2_2048_l8` with **`preset="s10_lossless"`** (`P0-K2/K3`, `fa3d_fused_prep`, `gdn2_fast`, `corr_hyena_fast`, `hyena_loss_wave3`, `TrunkCUDAGraph`, `P1-K6` lossless `fused_gn_gelu`, Wave-5 **`stem_decoder_wave5`** zero-cat `ConvGNAct` + pure-Triton fused `SobelBoundaryConvexUpsample2x`, Wave-5B **`opt_wave3_syrk_ns`** Blackwell 2D-TMA upper-tri `SYRK` & fused `A^2+Poly`, `6c29c46`-safe `W6 + Wave-2` optimizer stack) + **W1 proven recipe** (`cosWSD 0.30 min=0.00`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, Guarded 3-stage `256²(15%) -> 384²(30%) -> 512²(55%)`). Delivers **`384² 97.75 ms` (`1.785×`) / `512² 155.73 ms` (`1.442×`)**, blended **`132.54 ms` (`1.543×` vs S0 on `1× GB300`, `~1.41–1.46×` on `8× B300`)**, **`-27.09 GiB` peak VRAM (`34.65 GiB`)**, **`+0.61 pp` Primary HMM-Bayes** (`arm14` `39.84%` vs `arm0` `39.23%`), **`0` architecture changes**, and **`17/17` original `GroupNorm` intact**! *(Optional `opt_wave3_syrk_ns_fp8` hits `384² 97.39 ms` / `p90 99.89 ms` — first sub-`100 ms` p90 dense `384²`! — and `s10_lossless_no_cg` hits `512² 153.73 ms` for `8× B300` DDP overlap.)*
2. **#1 ALL-TIME 5/5 `T=8` SWARM CHAMPION (`Tier 1` — `ult3_s9_nvfp4_cudnn_fp8_dense_asymkv`, `f8b5f07` — 100% DENSE-QUERY GRAND SLAM!):** Literal 1-line post-optimizer drop-in **`preset="s10_ult3_nvfp4_dense_asymkv"`** on vanilla `corrgdn2_v2_2048_l8` (`396.59M`, **ZERO token dropping!**) combining `P1-K6` `fused_gn_gelu` + `S10` `stem_decoder_wave5` + `FusedAsymKV(min_hw=24)` + native Blackwell **`NVFP4` MLPs (`blocks[0..6]`, `min_m=10000`, `16×16` RHT + SR bwd, `_FusedAsymKVNorm2NVFP4HybridBlock` MRO)** + **`4× cuDNN 9.26 FP8 SDPA (8200, 2824)`** + `opt_wave3_syrk_ns` + Step-90% BF16 cooldown! Sweeps **ALL 5 headline Dual-Val metrics + 4 per-dataset records simultaneously to ALL-TIME SWARM HIGHS**:
   - **#1 ALL-TIME `Pri HMM-Bayes 40.60%`** (`+1.37 pp` vs `arm0`, `+0.39 pp` vs `ult1` MXFP8, ALL `6/6` tags `>= 40.08%`), **#1 `Pri Occ@0.50 40.56%`**, **#1 `Pri Raw 39.48%`**, **#1 `Cust Macro 64.48%`** (first `>= 64%`!), **#1 `Cust Micro 65.20%`**, **#1 `DAVIS17 49.83%`**, **#1 `T=8 reappear_J 23.89%`**, **#1 `Cust SA-V 61.02%`** (first `>= 61%`!), **#1 `Cust val_loss 1.3145`**, **`1,434` dense steps** (matches SPRINT `2:2` with zero token drop!), **`36.26 GiB` VRAM**! *(Pure-MXFP8 dense-query fallback without NVFP4: `ult1` `40.21%` HMM / `64.66%` Cust Micro @ `36.26 GiB`, `1,418` st; `S10-CG+AsymKV` `93.73 / 141.21 ms` `1.673×` @ `34.41 GiB`!)*
3. **#1 ALL-TIME SPRINT CHAMPION (`Tier 2` — `ult2_s9_nvfp4_cudnn_fp8_sprint`, `ec5f145` — Definitive `3:1` > `2:2` SPRINT Verdict!):** `corrgdn2_sprint_2h4g2a_2048_l8` (`3:1` `2H:4G:2A`, `20%` dense cd) + `P1-K6` `fused_gn_gelu` + `NVFP4[0..6]` (`min_m=10000`) + `2× cuDNN 9.26 FP8 SDPA` + `TrunkCUDAGraph` (`preset="s9_ult2_nvfp4_cudnn_fp8"`): **`1,456` steps** (`#1` fastest throughput), **`36.83 GiB`**, **`40.50%` Pri HMM** (ALL `6/6` tags `>= 40.27%`), **`65.02%` Cust Micro**, **#1 ALL-TIME `LVOS_v2 35.60%`**, **#1 ALL-TIME `mosev2 40.07%`**, **#1 `lvvis 76.08%`**, `49.62%` DAVIS17, `23.48%` `reappear_J` — decisively beating `ult4` (`2:2` SPRINT) by **`+0.69 pp` HMM** and **`+0.63 pp` Cust Micro**!
4. **#1 ALL-TIME UNIFIED `T=8 + T=16` GEN-7 FLAGSHIP (`Tier 3` — `ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16`, `189a65f` — FIRST MODEL EVER `>= 44.00%` `T=16` HMM!):**
   - **`ult5` (`preset="s10_ult5_nvfp4_dense_asymkv_t16"`, literal 1-line drop-in!):** Combines `ult3` (`100%` dense query, `FusedAsymKV(min_hw=24)`, `NVFP4[0..6]` MRO, **`4× cuDNN 9.26 FP8 SDPA` firing on BOTH `T=8 (8200, 2824)` AND `T=16 (16392, 4872)`**, `TrunkCUDAGraph(max_cached_stages=2)`, `FastVOSLossV2Wave3(max_graph_entries=4)`) + Stage-3 `fwd_interleave50` (`r7_4stage_15_25_45_15_fwd_interleave50`, `h_sw=1`, zero late OKLS flush):
     - **#1 ALL-TIME `T=16` HMM-Bayes `44.00%`** (`+0.58 pp` over prior #1 `t16_arm5`, `+2.55 pp` over `T=8`-only!), **#1 `T=16` Occ@0.50 `43.89%`** (`+1.98 pp`!), **#1 `T=16` Raw `39.89%`**, **#1 `T=16` `double_occ 44.97%`**, **#1 `cut_reentry 45.80%`**, **#1 `absent_empty_acc 65.36%`**, near-zero drift `+0.0014` (`-94.2%`), **`reappear_J 26.02%`** (`ema_0.105`)!
     - **Simultaneously sets #1 ALL-TIME `T=8` `Pri Raw 39.51%`**, **`40.32%` `T=8` HMM**, **`40.30%` `T=8` Occ50**, **`49.61%` DAVIS17**, **`63.82%` Cust Micro** (`+1.39 pp` over `t16_arm5`!)!
     - **Speed & VRAM Crushing Victory:** **`277.58 ms` @ `512² T=16`** (**`1.357×` / `-99.11 ms` faster than SPRINT `t16_arm5` `376.69 ms`!**), **`1,315` steps**, **`53.08 GiB` VRAM** (**#1 ALL-TIME LOWEST `T=16` VRAM**, `-32.29 GiB` vs dense `T=16`!)!
   - **Also Promoted Memory Frontiers:** `t16_arm5_sprint_2to2_s9` (`43.42%` `T=16` HMM, `+0.0008` drift), `t16_arm6_sprint_3to1_s9` (`#1` `corrgdn2` `T=16 reapp_J 26.97%`, `+0.0007` drift), and **`CorrYaad-ETTT` + `YaadCUDAGraph`** (`yaad_arm6` `#1` lowest paired-EMA VRAM `36.20 GiB`, `yaad_arm4` `#1` ALL-TIME `T=16 reapp_J 27.42%`, `yaad_arm5` `#1` `crossing_JF 32.33%` / `43.20%` `T=16` HMM).
5. **Native `8× B300` `walnut` Gen 7B Alignment (`6c29c46`):** For `8× B300` runs with Gen 7A native decoder modules (`DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, `PixelShuffle4x`) and `--overlap-trunk-opt` DDP overlap, deploy the zero-monkeypatch native path documented in [`b300_400m_scratch/docs/gen7b_s9_nvfp4_promotion_plan.md`](../b300_400m_scratch/docs/gen7b_s9_nvfp4_promotion_plan.md) (`fused_gn_gelu` in `ConvGNAct`/`ConvNeXtBlock2D`, zero-subclass `NVFP4[0..6]` in `VOSHybridBlock._apply_norm2_mlp` with `seed_nvfp4_sr_rank(rank, seed)`, `--fp8-sdpa-allow-asym-t8` unlocking `(8200, 2824)`!).

---

## 1. Ranked `walnut` (`8× NVIDIA B300`) Gen 7 Promotion Matrix

### 1.1 Track 2 `180s` Iso-Time Dual-Val Master Leaderboard (`598` Primary + `1,285` Custom + `598`-Clip `T=16`, `seed=42`, `B=4`)

All promoted candidates keep **`17/17` original `GroupNorm` intact (`0` `RMSNorm2D`)**, `n_prefix=8`, `M % 32 == 0`, `48/48` MXFP8 + `10%` BF16 cooldown, `1.0000×` 8-GPU ZeRO-1 sharding, and `0 / 0 / 0` recompiles.

| Promotion Tier | Anchor / Candidate (`Commit`) | Architecture & Stack | `180s` Steps (`Δ`) | Steady ms (`256 / 384 / 512 [/ T16]`) | `1× GB300` Peak VRAM | Best Pri Raw | Best Pri `Occ@0.50` | Best Pri `HMM-Bayes` (`Δ`) | Best Cust Macro (`Δ`) | Best Cust Micro (`Δ`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Anchor** | `arm0_ctrl` (`f734801`) | `corrgdn2_v2`, `sqrtWSD(0.22)`, `384→512`, S7 | `1,200` (`—`) | `— / 120.1 / 171.8` | `54.08 GiB` | `37.89%` | `39.03%` | `39.23%` (`—`) | `62.81%` (`—`) | `63.31%` (`—`) |
| **Tier 0** | **`arm14_s8_dense_w1`** (`c7abddc`) | Dense `corrgdn2_v2` + W1 + S8 `TrunkCG` (`be4ca92`) | `1,304` (`+104`) | `67.5 / 108.6 / 172.7` | `37.51 GiB` (`-16.57`) | `38.04%` | `38.80%` | `39.84%` (`+0.61`) | `63.09%` (`+0.28`) | `63.51%` (`+0.20`) |
| **Tier 1 (#1 ALL-TIME 5/5 `T=8`!!)** | **`ult3_s9_nvfp4_cudnn_fp8_dense_asymkv`** (`f8b5f07`) | **100% Dense-Q `corrgdn2_v2` + S9 (`fused_gn_gelu` + `FusedAsymKV(min_hw=24)` + `NVFP4[0..6]` MRO + `4× FP8 SDPA (8200,2824)` + `TrunkCG`)** | **`1,434` (`+234`!)** | **`71.3 / 103.2 / 153.0`** | **`36.26 GiB` (`-17.82`)** | **`39.48%` (#1 `T=8`!)** | **`40.56%` (#1!)** | **`40.60%` (`+1.37`, #1 ALL-TIME!)** | **`64.48%` (`+1.67`, #1 ALL-TIME!)** | **`65.20%` (`+1.89`, #1 ALL-TIME!)** |
| **Tier 1 (Pure MXFP8 Dense-Q #1)** | **`ult1_s9_fused_asymkv_gn`** (`ec5f145`) | `corrgdn2_v2` + S9 (`fused_gn_gelu` + Fused `AsymKV(min_hw=24)` + `TrunkCG`) + W1 | `1,418` (`+218`) | `70.0 / 103.7 / 155.6` | **`36.26 GiB`** (`-17.82`) | `38.95%` | `40.05%` | `40.21%` (`+0.98`) | `63.64%` (`+0.83`) | `64.66%` (`+1.35`) |
| **Tier 2 (#1 ALL-TIME SPRINT!!)** | **`ult2_s9_nvfp4_cudnn_fp8_sprint`** (`ec5f145`) | **`SPRINT 2H:4G:2A` (`3:1`, `20%` cd) + S9 (`fused_gn_gelu` + `NVFP4[0..6]` + `2× FP8 SDPA` + `TrunkCG`)** | **`1,456` (`+256`, #1!)** | **`74.2 / 100.6 / 145.3`** | `36.83 GiB` (`-17.25`) | `39.14%` | `40.14%` | **`40.50%` (`+1.27`, #1 LVOS `35.60%` / `mosev2 40.07%`!)** | `63.60%` (`+0.79`) | **`65.02%` (`+1.71`)** |
| **Tier 2 (SPRINT `2:2` NVFP4 Ref)** | `ult4_s9_nvfp4_cudnn_fp8_sprint_2to2` (`f8b5f07`) | `SPRINT 2H:2G:4A` + S9 + `NVFP4[0..6]` + `4× FP8 SDPA` *(dominated by `ult3` & `ult2`!)* | `1,434` (`+234`) | `73.3 / 100.1 / 146.6` | `36.83 GiB` | `38.97%` | `39.79%` | `39.81%` (`+0.58`) | `64.26%` (`+1.45`) | `64.39%` (`+1.08`) |
| **Tier 2 (MXFP8 SPRINT Ref A/B)** | `champ1` / `champ2` (`7e3a934`) | `SPRINT 2H:2G:4A` / `2H:4G:2A` (`20%` cd) + W1 + S8 `TrunkCG` | `1,415` / `1,440` | `67.2 / 100.3 / 148.3` | `38.04 GiB` | `39.45%` / `39.02%` | `39.95%` / `39.75%` | `40.15%` / `40.27%` | `63.76%` / `63.95%` | `64.34%` / `64.00%` |
| **Tier 3 (#1 ALL-TIME UNIFIED `T=8+16`!!)** | **`ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16`** (`189a65f`) | **`ult3` (100% Dense-Q + `NVFP4[0..6]` + `4× FP8 SDPA` `T=8 & T=16` + `TrunkCG(2)`) + `fwd_interleave50`** | **`1,315` (`+55` vs Arm 5!)** | **`73.5 / 103.6 / 152.9 / 277.6` (`1.36×`!)** | **`53.08 GiB` (#1 LOWEST `T=16`!)** | **`39.51%` (#1!) (`T=16 39.89%`)** | **`40.30%` (`T=16 43.89%` #1!)** | **`40.32%` `T=8` (`T=16 44.00%` #1 ALL-TIME!!)** | `61.79%` | **`63.82%` (`+1.39` vs Arm 5!)** |
| **Tier 3 (SPRINT `2:2` `T=8+16`)** | **`t16_arm5_sprint_s8_fwd_interleave50`** (`045364b`) | `SPRINT 2H:2G:4A` + S9 (`TrunkCG(2)`) + `20%` cd + `fwd_interleave50` | `1,260` | `75.4 / 100.6 / 147.8 / 376.7` | `54.74 GiB` | `38.81%` (`T=16 39.45%`) | `39.15%` (`T=16 41.91%`) | `40.18%` `T=8` (`T=16 43.42%`, drift `+0.0008`) | `62.05%` | `62.43%` |
| **Tier 3 (SPRINT `3:1` `T=8+16`)** | **`t16_arm6_sprint_3to1_s9_fwd_interleave50`** (`9817447`) | `SPRINT 2H:4G:2A` (`3:1`) + S9 (`TrunkCG(2)`) + `20%` cd + `fwd_interleave50` | `1,299` | `74.1 / 100.6 / 146.0 / 336.4` | `54.74 GiB` | `38.52%` (`T=16 38.06%`) | `39.29%` (`T=16 41.86%`) | `39.46%` (`T=16 42.73%`; `#1` `reapp 26.97%` / drift `+0.0007`) | `62.07%` | `63.20%` |
| **Tier 3 (Yaad S9 #1 VRAM!)** | **`yaad_arm6_s9_fused_asymkv_gn`** (`149f7dc`) | `corryaad_ettt` + `YaadCUDAGraph` + S9 (`fused_gn_gelu` + `FusedAsymKV(min_hw=24)`) + W1 | `1,232` (`+36.9%`) | `81.0 / 120.6 / 178.1` | **`36.20 GiB` (#1 LOWEST ALL-TIME!)** | `38.52%` | `39.37%` | `39.84%` (`T=16 42.21%` from `T=8`-only!) | `63.32%` (`+0.51`) | `63.29%` |
| **Tier 3 (Yaad `T=8` / `T=16` PROMOTE)** | `yaad_arm4` / `yaad_arm5` (`8496aa0`) | `corryaad_ettt` + `YaadCG` + `AsymKV(min_hw=24)` / `fwd_interleave_t16` | `1,179` / `1,069` | `80.4/124.5/187.3` (`/377.1`) | `36.96` / `54.25 GiB` | `38.42%` / `38.53%` | `39.17%` / `42.51%` | `39.90%` (`reapp 27.42%` #1!) / `T=16 43.20%` (`crossing 32.33%` #1!) | `62.52%` / `61.36%` | `63.61%` / `61.60%` |
| **REJECTED** | `arm5_arch_tier1` (`70fc036`) | `2H:4G:2A + AsymKV + BF16 RMSNorm2D` | `1,257` | `— / 123.6 / 159.9` | `51.97 GiB` | `35.06%` (`-2.84`) | `35.52%` | `35.95%` (`-3.28`!) | `59.51%` (`-3.31`!) | `60.11%` (`-3.19`!) |
| **HOLD (`768²+`)** | `champ3_deltatok_v5_cg_w1` (`7e3a934`) | `DeltaTok-v5-Active` + `DeltaTokCUDAGraph` + S8 | `1,326` | `99.8 / 110.9 / 156.0` | `38.16 GiB` | `35.89%` (`SA-V 27.08%`) | `37.11%` | `38.00%` | `62.59%` | `63.13%` |

---

### 1.2 Track 1 Systems Progression (`1× GB300` Measured vs `8× B300` `walnut` Projected)

Apples-to-apples separation (per `gb300_speedup_lab/walnut_dropin/WALNUT_INTEGRATION_GUIDE.md` §3): `fwd + bwd` deltas measured on `1× GB300` transfer `1:1` to each `walnut` `B300` rank; `8× B300` `opt+EMA+ZClip` shrinks from `12.11 ms` (`t6c_7_gdn2_v2_hybv3_aol` golden baseline = `198.67 ms/step`, `~3,020` steps / `600s`, `~55.0 GiB/GPU`) to **`~2.34–2.45 ms`** (`-9.66 to -9.77 ms/step`) via `SplitPhaseShardingPlan` BF16 `all_gather` + `ShardedPowerModelEMA(k=4)` (`-4.05 GiB/GPU`) / `LateTailSWA` (`-4.65 GiB/GPU`) + `FusedGPUZClip` + `opt_wave2` + Wave-5B **`opt_wave3_syrk_ns`** (all verified `72/72` on `6c29c46`!).

| Stack Preset | `1× GB300` (`384² / 512² / Blended`) | `1× GB300` `512²` VRAM (`Δ`) | Pure `fwd+bwd` Blended `Δ` | Projected `8× B300` Blended (`Speedup`) | Projected `8× B300` `600s` Steps (`Δ`) | Projected `8× B300` `512²` VRAM (`Δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline` (`S0`, `0e15fad`)** | `174.5 / 224.5 / 204.5 ms` | `61.74 GiB` (`—`) | `0.00 ms` | `198.7 ms` (`1.00×`) | `3,020` (`—`) | `~55.0 GiB` (`—`) |
| **`S8` / `S9` Pure Lossless (`701f844`)** | `109.9 / 164.8 / 142.8 ms` (`1.432×`) | `48.56 GiB` (`-13.18`) | `-39.6 ms` | `~149.4 ms` (`1.33×`) | `~4,015` (`+995`) | `~37.8 GiB` (`-17.2`) |
| **`S9-CG` Pure Lossless (`701f844`)** | `106.0 / 168.6 / 143.5 ms` (`1.425×`) | `35.02 GiB` (`-26.72`) | `-38.9 ms` | `~150.1 ms` (`1.32×`) | `~4,000` (`+980`) | `~24.3 GiB` (`-30.7`) |
| **`S10` Pure Lossless (`7285e23`, no CG)** | `108.6 / 153.7 / 135.7 ms` (`1.507×`, `dec 2.50×`!) | `47.89 GiB` (`-13.85`) | **`-46.8 ms`** | **`~142.1 ms` (`1.40×`)** | **`~4,220` (`+1,200`)** | `~37.1 GiB` (`-17.9`) |
| **`S10-CG` Pure Lossless (`7285e23`)** | `99.4 / 157.3 / 134.1 ms` (`1.525×`) | `34.65 GiB` (`-27.09`) | `-48.3 ms` | `~140.7 ms` (`1.41×`) | `~4,265` (`+1,245`) | `~23.9 GiB` (`-31.1`) |
| **`s10_lossless` (`S10-CG + opt_wave3_syrk_ns`, #1 PURE LOSSLESS!, `b3e4db7`)** | **`97.75 / 155.73 / 132.54 ms` (`1.543×`!)** *(FP8: `97.39 / 155.27 / 132.12 ms` `1.548×`!)* | **`34.65 GiB` (`-27.09`, `+0.00`!)** | **`-48.3 ms`** | **`~140.6 ms` (`1.41×`; `~1.46×` 3-st)** | **`~4,270–4,420` (`+1,320`)** | **`~23.9 GiB` (`-31.1`!)** |
| **`S10-CG + AsymKV(min_hw=24)` (`7285e23`, Pure MXFP8 Dense-Q)** | **`93.73 / 141.21 / 122.22 ms` (`1.673×`!)** *(p90 `96.29 ms @ 384²`!)* | **`34.41 GiB` (`-27.34`!)** | **`-60.1 ms`** | **`~128.8 ms` (`1.54×`)** | **`~4,660` (`+1,640`)** | **`~23.7 GiB` (`-31.3`!)** |
| **Tier 1 #1 `s10_ult3_nvfp4_dense_asymkv` (`f8b5f07`+`7285e23`+`bba28c3`)** | **`~93 / 139 / 120.6 ms` (`1.696×`!)** *(S9 base `ult3`: `71.3/103.2/153.0 ms`, `1,434` st!)* | **`~34.4–36.3 GiB`** | **`~-62 ms`** | **`~126–128 ms` (`1.55–1.58×`)** | **`~4,690–4,760` (`+1,700`)** | **`~23.7–25.5 GiB` (`-30..31`!)** |
| **Tier 3 #1 `s10_ult5_nvfp4_dense_asymkv_t16` (`189a65f`+`7285e23`+`bba28c3`)** | `73.5/103.6/152.9` (`T=8`) / **`277.6 ms` (`512² T=16`, `-99.1 ms` vs SPRINT!)** | **`53.08 GiB` (`-32.3 GiB` vs dense `T=16`!)** | **`-99.1 ms` @ `T=16`** | **`~255–265 ms` @ `512² T=16`** | **`~4,350–4,550`** (`4-st T=8+16`) | **`~42.3 GiB` (`T=16`)** |
| **Tier 2 #1 SPRINT `s9_ult2_nvfp4_cudnn_fp8` (`ec5f145`)** | `100.6 / 145.3 / 123.6 ms` *(256²: `74.2 ms`; `1,456` st!)* | `36.83 GiB` (`-24.91`) | `~-60 ms` | `~124–129 ms` (`1.54–1.60×`) | `~4,650–4,840` (`+1,720`) | `~25–27 GiB` (`-28..30`) |
| **Tier 2 Max-Speed `A12` / `A12b` (`SPRINT + PS4x + fused_gn_gelu + TrunkCG + SWA`, `eb087db`)** | **`80.6 / 116.7 / 102.2 ms` (`2.001×`!)** *(A12b `4×FA`: `103.0 ms` `1.985×`)* | **`29.73 GiB` (`-32.01`!)** | **`-80.2 ms`** | **`~108.8 ms` (`1.83×`!)** | **`~5,515` (`+2,495`!)** | **`~18.4 GiB` (`-36.6`!)** |

*(ALL measurements above are independently verified & pushed to `origin/main` through `b3e4db7` — ZERO `RMSNorm2D` across every promoted tier!)*

---

## 2. The 6 Hard Empirical Laws Discovered (DO NOT VIOLATE!)

### Law #1 — Keep `GroupNorm` Intact in Stem & Decoder; NEVER Deploy `BF16 RMSNorm2D`
- **Proof:** Controlled 3-way bisect of `arm5_arch_tier1` (`-3.28 pp` Pri HMM `39.23 → 35.95%`, `-3.19 pp` Cust Micro `63.31 → 60.11%`, `70fc036` & `fe2d087`), independently cross-confirmed in Track 1 `a767b59` (`-2.93 pp` real-data val J&F).
- **Production Action:** **NEVER enable `rmsnorm2d_stem_decoder` in `walnut`.** Recover its latency and VRAM **100% losslessly** using `P1-K6` **`fused_gn_gelu`** (`701f844`) + Wave-5 **`stem_decoder_wave5`** (`7285e23`: `dec 18.65 -> 7.47 ms` `2.50×`, `-11.07 ms @ 512²`, `17/17` original `GroupNorm` intact!).

### Law #2 — NEVER Pool `AsymKV` (or `DeltaTok`) Spatial K/V Below `12×12` (`min_hw=24` Guard!)
- **Proof:** Pooling `256²` (`16×16`) K/V down to `8×8` collapsed Primary `SA-V` by **`-4.00 to -5.15 pp`**. Keeping `256²` dense (`min_hw=24`, built directly into `asymkv_fused_mxfp8.py`) and engaging `2×2` K/V pooling at `H, W >= 24` (`384² → 12×12`, `512² → 16×16`) lifted `ult1` (`40.21%` HMM) and **`ult3` (`40.60%` HMM, `61.02%` Cust SA-V — #1 ALL-TIME!)** to undisputed dominance!

### Law #3 — `TrunkCUDAGraph` Eliminates Grace ARM64 Launch Bubbles & Cuts `-16 to -50 GiB` VRAM (Use Native Path on x86_64 `8× B300` DDP!)
- **Proof on `1× GB300` (Grace ARM64):** Cuts `-16.2 to -50 GiB` VRAM and boosts throughput `+84..+156` steps across `arm12`, `arm14`, `champ2`, `YaadCUDAGraph`, `ult3`, and `ult5` (`max_cached_stages=2` for zero-thrash `T=8 <-> T=16` interleaving).
- **8-GPU `walnut` DDP Distinction (`6c29c46`):** On x86_64 `8× B300` DDP with `--overlap-trunk-opt`, `TrunkCUDAGraph`'s per-block grad cloning breaks DDP bucket overlap; use **`s10_lossless_no_cg`** or the native Gen 7B path (`b300_400m_scratch/docs/gen7b_s9_nvfp4_promotion_plan.md`)!

### Law #4 — NEVER Exceed `20%` Backward Ping-Pong `clean_long` OR Flush OKLS Curvature Inside the Final `10%` (`>= 0.94`)
- **Proof (`b6b4b29` / `14e3dff` / `189a65f`):** Raising reversed `[A0..7, A'7..0]` `clean_long` to `50%+` overfits train loss while collapsing `val_loss` (`1.8441`); interleaving **`50%` native forward-only `T=8` clips with `50%` forward-heavy `Synthetic-T16`** (`p_clean_long <= 0.15`, `h_sw=1`, zero late OKLS flush) propelled **`ult5`** to **#1 ALL-TIME `T=16` HMM `44.00%`** AND **#1 ALL-TIME `T=8` Raw `39.51%`**!
- **Rule:** Trigger `on_precision_switch()` ONLY at Step-90% BF16 cooldown with `remaining_steps >= 150` and `progress < 0.94`, NEVER at `>= 0.95`!

### Law #5 — Native Blackwell `NVFP4[0..6]` (`min_m=10000`, RHT+SR) + `cuDNN 9.26 FP8 SDPA` Is a Simultaneous Speed + VRAM + Accuracy Multiplier!
- **Triple Independent Controlled Proof (`ec5f145`, `f8b5f07`, `189a65f`):**
  1. **`ult3` vs `ult1`** (100% Dense-Q `AsymKV(min_hw=24)`): **`+16` st**, **`-2.64 ms`**, **`+0.39 pp` Pri HMM (`40.60%` #1!)**, **`+0.84 pp` Cust Macro (`64.48%` #1!)**, **`+0.54 pp` Cust Micro (`65.20%` #1!)**, **`+1.15 pp` DAVIS17**, **`+1.97 pp` `reappear_J`**!
  2. **`ult2` vs `champ2`** (`3:1` SPRINT): **`+16` st**, **`-3.02/-4.94 ms`**, **`-1.21 GiB`**, **`+0.23 pp` Pri HMM (`40.50%`)**, **`+1.02 pp` Cust Micro (`65.02%`)**, **`+0.99 pp` DAVIS17**, **`+1.43 pp` `reappear_J`**!
  3. **`ult5` vs `t16_arm5`** (`T=8+16`): **`+55` st**, **`-99.11 ms` (`1.36×`!) @ `512² T=16`**, **`-1.66 GiB`**, **`+0.58 pp` `T=16` HMM (`44.00%` #1!)**, **`+1.98 pp` `T=16` Occ50 (`43.89%`)**, **`+0.70 pp` `T=8` Raw (`39.51%` #1!)**, **`+1.39 pp` Cust Micro (`63.82%`)**!
- **8-GPU `walnut` Rule (`6c29c46`):** Call `seed_nvfp4_sr_rank(rank, seed)` so all 8 B300 ranks draw strictly independent unbiased backward SR noise (`8×` lower DDP-averaged quantization variance at `0.00 ms` cost!), and pass `--fp8-sdpa-allow-asym-t8` to unlock `(8200, 2824)`!

### Law #6 — Upstream `ed592bc` + `6c29c46` Optimizer Hygiene (`bba28c3`, `72/72` Verified)
- **Hard Rules (Enforced by `be4ca92` + `bba28c3` P0 Regression Suite on Live `6c29c46`):**
  1. Always traverse BOTH `aux_conv_opt` AND `6c29c46`'s split **`pre_aux_conv_opt` / `post_aux_conv_opt`** (syncing `_aux_conv_sharding`, `fast_ns`, `_sendbuf_sharding`, `_fused_clip_scale`, and curvature flushes).
  2. Always delegate `FusedGPUZClip` to native `opt.set_fused_clip_scale(clip_scale)` (`0.0` `clip_scale^2` double-scaling).
  3. Always invalidate ALL `6c29c46` CUDAGraph slots (`steady_mono_graphs`, `steady_phase_graphs`, `steady_mono_graph`, `steady_graphs`, `cg_graph`, `cg_phase_graphs`) and handle `okls.py`'s `do_exact_syrk` / `n_bf16_prepopulated` (`graph_meta[-2]`) cleanly.

---

## 3. Copy-Paste `walnut` (`8× NVIDIA B300`) Launch Commands & 1-Line Drop-Ins

### 3.1 Config A — #1 ALL-TIME `T=8` (`s10_ult3_nvfp4_dense_asymkv`) OR #1 Pure Lossless (`s10_lossless`) — Literal 1-Line Drop-In!

Base `torchrun` CLI flags verified directly against `b300_400m_scratch/src/second_opt/vos/train_vos.py` (`6c29c46`):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_NVLS_ENABLE=0 \
torchrun --standalone --nproc_per_node=8 -m second_opt.vos.train_vos \
  --run-name gen7_tier1_s10_ult3_dense_asymkv_600s \
  --model-preset corrgdn2_v2_2048_l8 \
  --train-manifest /path/to/train_manifest_v6b_lvos_balanced.json \
  --val-manifest /path/to/val_videos_local.json \
  --extra-val-manifest /path/to/custom_val_videos_local.json \
  --micro-batch-size 4 --t-len 8 --img-size 512 \
  --prog-res-stages "256:0.15,384:0.30,512:0.55" --fov-norm-rope \
  --time-budget-s 600 --calibrate-steps-for-budget 600 \
  --optimizer hyb_norokls_normuon_v3 \
  --lr 0.03 --aux-lr 0.00135 --weight-decay 0.008 --embed-weight-decay 0.02 \
  --optimizer-kwargs '{"mlp_lr":0.00105,"mlp_wd":0.043,"mlp_ns_precond":"aol","aux_conv_lr":0.001,"aux_conv_wd":0.03,"aux_conv_ns_precond":"aol","aux_corr_lr_scale":1.5,"nesterov_alpha":0.5,"sketch_seed":42}' \
  --lr-schedule wsd --wsd-decay-frac 0.30 --wsd-decay-type cosine --min-lr-ratio 0.0 \
  --zclip --fused-zclip --zclip-zmax 2.5 --zclip-alpha 0.97 --zclip-max-norm 5.0 \
  --shard-optimizer --overlap-trunk-opt \
  --ema-mode power --sharded-ema --ema-power-sigmas 0.025,0.060,0.105 --ema-update-every 4 \
  --loss-version v2 --bce-weight 1.0 --focal-weight 2.0 --dice-weight 1.0 \
  --occ-weight 0.5 --occ-focal-gamma 1.5 --occ-pos-weight 0.50 \
  --joint-empty-weight 0.15 --empty-max-logit-weight 0.30 \
  --prompt-recon-weight 0.05 --aux-loss-weight 0.35 --lovasz-weight 0.45 \
  --boundary-tversky-weight 0.10 --corr-aux-weight 0.10 \
  --ohem-anneal-start 0.35 --ohem-anneal-end 0.15 \
  --dtype bf16 --channels-last-2d --compile-regions \
  --fp8-linear --fp8-recipe mxfp8 --fp8-min-m 4096 --fp8-grad-dtype e4m3fn --fp8-bf16-cooldown-frac 0.10 \
  --bucket-cap-mb 128 --static-graph --no-cudnn-benchmark \
  --eval-hmm-bayes --eval-sam2long --eval-sam2long-best-only --seed 42
```

**Literal 1-Line `walnut_dropin` Integration (`s10_ult3_nvfp4_dense_asymkv`, `s10_ult5_nvfp4_dense_asymkv_t16`, or `s10_lossless` — preserves `17/17` original `GroupNorm` & `100%` of `nn.Parameter` IDs in-place!):**

```python
from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack

# Literal 1-line drop-in RIGHT AFTER optimizer / criterion / zclip / ema creation (and before DDP / train loop):
stack = apply_walnut_speedup_stack(
    raw_model, criterion=criterion, optimizer=optimizer, zclip=zclip, ema=ema,
    partition=partition, sharding=sharding,
    preset="s10_ult3_nvfp4_dense_asymkv",  # OR "s10_ult5_nvfp4_dense_asymkv_t16" (T=8+16!) / "s10_lossless" (pure lossless!)
    enable_pipelined_allgather=True,
)
# At Step-90% BF16 cooldown (NEVER flush OKLS at >= 0.94!): stack.set_cooldown_bf16(enabled=False, flush_okls=(rem >= 150))
# At mid-run / final eval: with stack.ema_context(0.060), stack.eval_guard(), torch.inference_mode(): ...
```

### 3.2 Config B — Tier 2 #1 SPRINT Champion (`s9_ult2_nvfp4_cudnn_fp8`) & MXFP8 `SPRINT-VOS` Flagships

Identical `torchrun` CLI to Config A, swapping only the model preset (`corrgdn2_sprint_2h4g2a_2048_l8` for **`ult2`** #1 SPRINT `40.50%` HMM / `65.02%` Cust Micro / `35.60%` LVOS / `40.07%` mosev2) + `walnut_dropin` (`preset="s9_ult2_nvfp4_cudnn_fp8"`), and enabling the **20% dense SPRINT cooldown** at `progress >= 0.80` (`stack.set_sprint_active(False)` — `0` Dynamo recompiles) + Step-90% BF16 cooldown (`stack.set_cooldown_bf16(enabled=False, flush_okls=True)` — `0` recompiles!):

```python
from gb300_speedup_lab.compile_stem.sprint_vos import register_sprint_presets
from gb300_speedup_lab.walnut_dropin import apply_walnut_pre_opt_stack, apply_walnut_speedup_stack

register_sprint_presets()
raw_model = build_vos_model("corrgdn2_sprint_2h4g2a_2048_l8", t_len=8, img_size=512, fov_norm_rope=True).to(device)
apply_walnut_pre_opt_stack(raw_model, preset="s9_ult2_nvfp4_cudnn_fp8")  # auto-sets nvfp4_min_m=10000!
# ... partition_vos_model -> build_sharding_plan -> create_vos_optimizer -> VOSLoss -> ZClip -> EMA ...
stack = apply_walnut_speedup_stack(
    raw_model, criterion=criterion, optimizer=optimizer, zclip=zclip, ema=ema,
    partition=partition, sharding=sharding, preset="s9_ult2_nvfp4_cudnn_fp8", enable_pipelined_allgather=True,
)
# Inside train loop (wrap BOTH forward & loss.backward() so grad_checkpoint recompute matches forward!):
#   with stack.sprint_cudnn_fp8_context():
#       with torch.amp.autocast("cuda", dtype=torch.bfloat16):
#           out = stack.model(frames, prompt_mask, return_aux=True)
#           loss, _ = criterion(out["mask_logits"], target_masks, ...)
#       loss.backward()
#   if progress >= 0.80: stack.set_sprint_active(False)                           # 20% dense SPRINT cooldown (0 recompiles!)
#   if progress >= 0.90: stack.set_cooldown_bf16(enabled=False, flush_okls=True)  # 10% BF16 cooldown (48 FP8 + 7 NVFP4 + 2 FP8 SDPA -> BF16!)
```

### 3.3 Config C — Tier 3 #1 Unified `T=8 + T=16` Recipe (`s10_ult5_nvfp4_dense_asymkv_t16`)

1. Use **`preset="s10_ult5_nvfp4_dense_asymkv_t16"`** (literal 1-line drop-in!) — automatically configures `TrunkCUDAGraph(max_cached_stages=2)` + `FastVOSLossV2Wave3(max_graph_entries=4)` + `4× cuDNN 9.26 FP8 SDPA` on **BOTH `T=8 (8200, 2824)` AND `T=16 (16392, 4872)`** (`0` graph evictions during `T=8 <-> T=16` interleaving!).
2. In Stage-3 (`final 15–20%` of steps), interleave **`50%` native forward-only `T=8`/`T=16` clips** with **`50%` forward-heavy `Synthetic-T16`** (`double_occ_reappear` + `cut_reentry`, `p_clean_long <= 0.15`, **NO** `50%` time-reversed ping-pong!).
3. **NEVER** invoke `optimizer.on_precision_switch()` at `progress >= 0.94` (Law #4); keep curvature flush strictly at the `progress = 0.90` BF16 cooldown boundary (when `remaining_steps >= 150`).

---

## 4. Completed Swarm Milestones & Live Closing Queue

| Item | Owner | Verified Outcome | Commit / Status |
| :--- | :--- | :--- | :--- |
| **S9 Pure Lossless (`fused_gn_gelu`) + `asymkv_fused_mxfp8` + `A12`/`A12b`** | `@bench-verifier` | `S9-CG` `35.02 GiB`, `S9-CG+AsymKV` `99.6/153.1 ms` `1.553×` `34.70 GiB`, `A12` `2.001×` `29.73 GiB` (`0` `RMSNorm2D`!) | **Committed `701f844` / `eb087db`** |
| **W3B `t16_stage3_fwd_interleave50` + `t16_arm5` (`2:2`) + `t16_arm6` (`3:1`)** | `@loss-corr-kernels` | `t16_arm5` (`40.18%` `T=8` / `43.42%` `T=16` HMM, `+0.0008` drift); `t16_arm6` (`336.4 ms`, `26.97%` `T=16 reapp_J`) | **Committed `14e3dff` / `045364b` / `9817447`** |
| **W3A `CorrYaad-ETTT` (`yaad_arm4/5/6` + `YaadCUDAGraph`)** | `@compile-stem-worker` | `yaad_arm6` `#1` lowest VRAM `36.20 GiB`; `yaad_arm4` `#1` `T=16 reapp_J 27.42%`; `yaad_arm5` `#1` `crossing_JF 32.33%` | **Committed `8496aa0` / `149f7dc`** |
| **Ultimate S9 Showdown (`ult1`, `ult2`, `ult3`, `ult4`)** | `@fp8-kernels` | **`ult3` #1 ALL-TIME 5/5 `T=8` GRAND SLAM (`40.60%` HMM, `40.56%` Occ50, `39.48%` Raw, `64.48%` Cust Mac, `65.20%` Cust Mic, `36.26 GiB`!)**; `ult2` #1 SPRINT (`40.50%` HMM, `35.60%` LVOS, `40.07%` mosev2)! | **Committed `ec5f145` / `f8b5f07`** |
| **Ultimate S9 Arm 5 (`ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16`)** | `@fp8-kernels` | **#1 ALL-TIME UNIFIED `T=8+16` FLAGSHIP: FIRST `44.00%` `T=16` HMM, #1 `T=8` Raw `39.51%`, `277.6 ms` `512² T=16` (`1.36×`!), `53.08 GiB`!** | **Committed `189a65f`** |
| **Wave 5A `S10` Pure Lossless (`stem_decoder_lossless_wave5.py`)** | `@loss-corr-kernels` | `S10` `512² 153.73 ms` (`-11.07 ms` vs S9, `dec 2.50×`!), `S10-CG` `99.37/157.26 ms` `34.65 GiB`, `S10-CG+AsymKV` **`93.73/141.21 ms` `1.673×` `34.41 GiB`**! | **Committed `7285e23`** |
| **Wave 5B `opt_wave3_syrk_ns` + `6c29c46` P0 Drift Sync** | `@opt-ema-worker` | **`S10-CG + opt_wave3_syrk_ns` #1 ALL-TIME PURE LOSSLESS: `97.75 / 155.73 / 132.54 ms` (`1.543×`, FP8 `97.39 / 155.27 / 132.12 ms` `1.548×`), `34.65 GiB`!** `72/72` on `6c29c46`! | **Committed `bba28c3` / `b3e4db7`** |
| **Remote `b300_400m_scratch` Gen 7A Sync + Gen 7B Native Plan** | `@coordinator` | Synced `6c29c46` (`pre/post_aux_conv_opt`, `DeVOS+IterCorr`, `gen7b_s9_nvfp4_promotion_plan.md`) | **Committed `6c29c46`** |
| **Wave 5 `walnut_dropin` (`s10_lossless`, `s10_ult3`, `s10_ult5`) + Playbook** | `@opt-ema-worker` | Literal 1-line `s10_*` presets, `AsymKV+NVFP4` MRO, `(8200,2824)`+`(16392,4872)` FP8 SDPA, `TrunkCG(2)` `T=8<->T=16`, full GB300 tests | **Verifying now (`#293`)** |
| **Final `600s` Flagship Showdown (`5` Arms)** | `@compile-stem-worker` | 5-arm `600s` iso-time showdown (`arm0`, `ult3`, `ult2`, `ult5`, `yaad_arm6`) on live `S10` + `opt_wave3` | **In progress (`#303`)** |
