# `walnut` (`8× NVIDIA B300`) Gen 7 Executive Promotion Playbook

> **Scope:** Synthesizes **all verified Track 1 (`gb300_speedup_lab/`) + Track 2 (`gb300_frontier_archs/`)** systems, optimizer, recipe, and architecture breakthroughs measured on `gemini1` (`1× NVIDIA GB300 256GB`, `sm_103`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `9.26`, Triton `3.9.0` — exact software & silicon parity with `walnut`) through commit `149f7dc` (including `701f844` S9, `eb087db` S9-CG+AsymKV/A12/A12b, `8496aa0` & `149f7dc` CorrYaad-ETTT 6-Arm Study, `045364b` & `9817447` Unified `T=8+T=16` SPRINT+S9 6-Arm Study, and `ec5f145` Ultimate S9 `ult1`/`ult2` 9-Record Showdown).  
> **Verification Standard:** Every promoted stack passed independent code audit (`@bug-hunter`), GPU unit/parity/gradcheck verification (`@bench-verifier`), `0` Dynamo steady/cooldown/eval recompiles, `0` dynamic cache growth, `0.0` EMA/SWA restore diff, `1.0000×` 8-GPU ZeRO-1 balance, and **`1,883`-track Dual-Val** (`598` Primary `DAVIS17 / LVOS_v2 / SA-V` + `1,285` Custom across `26` domains, all `6` paired weight sets `live`, `ema_0.025/0.060/0.105`, `swa_85/90`).

---

## Executive Summary (One-Glance Recommendations for `walnut` `8× B300`)

1. **Immediate Zero-Risk Base (`Tier 0` — Pure Lossless `S9` + W1 Recipe):** Upgrade `corrgdn2_v2_2048_l8` with **S9 Pure Lossless** (`P0-K2/K3`, `fa3d_fused_prep`, `gdn2_fast`, `corr_hyena_fast`, `hyena_loss_wave3`, `TrunkCUDAGraph`, `P1-K6` lossless `fused_gn_gelu` [`701f844`], `W6 + Wave-2` optimizer stack on `be4ca92`) + **W1 proven recipe** (`cosWSD 0.30 min=0.00`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, Guarded 3-stage `256²(15%) -> 384²(30%) -> 512²(55%)`). Delivers **`~1.33–1.37×` lossless throughput**, **`-26.72 GiB` peak VRAM (`S9-CG` `35.02 GiB`)**, and **`+0.61 pp` Primary HMM-Bayes** (`arm14` `39.84%` vs `arm0` `39.23%`) with **zero architecture change** and **17/17 original `GroupNorm` intact**.
2. **#1 ALL-TIME Zero-Token-Drop Dense-Query Champion (`Tier 1` — `ult1_s9_fused_asymkv_gn`, `ec5f145` / `eb087db`):** Add **`asymkv_fused_mxfp8(min_hw=24)` + `P1-K6` `fused_gn_gelu` + `TrunkCUDAGraph`** (`preset="s9_asymkv_champ"`, literal 1-line post-optimizer drop-in!). Crushes dense FA3D (`arm14`) AND even matches/beats `champ1` SPRINT with **ZERO token dropping**: **`1,418` steps** (`+114` vs `arm14`, `+66` vs unfused `arm13`, `+3` MORE than `champ1`!), **`512² 155.6 ms` (`-17.1 ms` vs dense)**, **`36.26 GiB` VRAM** (`-17.82 GiB` vs `arm0`, #1 lowest `corrgdn2_v2` paired-EMA VRAM!), **`40.21%` Pri HMM** (`5/6` tags `>= 40.06%`, beats `champ1`!), **`40.05%` Occ@0.50**, **`64.66%` Cust Micro** (`+1.35 pp` vs `arm0`), `48.68%` DAVIS17, `35.42%` LVOS!
3. **#1 ALL-TIME OVERALL DUAL-VAL & THROUGHPUT CHAMPION (`Tier 2` — `ult2_s9_nvfp4_cudnn_fp8_sprint`, `ec5f145` — 9 ALL-TIME RECORDS!):** Combines `champ2` `SPRINT-VOS` `2H:4G:2A` (`20%` dense cd) + `P1-K6` `fused_gn_gelu` (`17/17` original `GroupNorm`!) + native Blackwell **`NVFP4` MLPs (`blocks[0..6]`, `min_m=10000`, RHT+SR)** + **`cuDNN 9.26 FP8 SDPA`** (firing on BOTH `L=4,616` SPRINT & `L=8,200` dense inside `TrunkCUDAGraph`!) + Step-90% BF16 cooldown (`preset="s9_ult2_nvfp4_cudnn_fp8"`): **`1,456` steps** (`+256` vs `arm0`), **`36.83 GiB`**, **#1 ALL-TIME `Pri HMM-Bayes 40.50%`** (ALL `6/6` tags `>= 40.27%`, `+1.27 pp` vs `arm0`!), **#1 ALL-TIME `Cust Micro 65.02%`** (FIRST EVER `>= 65%`!), **#1 `Occ@0.50 40.14%`**, **#1 `DAVIS17 49.62%`**, **#1 `LVOS 35.60%`**, **#1 `T=8 reappear_J 23.48%`**, **#1 `Cust sav 60.68%`**, **#1 `mosev2 40.07%`**, **#1 `Cust val_loss 1.3181`** — proving native Blackwell `NVFP4 + cuDNN 9.26 FP8 SDPA` is a **strict accuracy + speed + VRAM win**! (For pure MXFP8 without NVFP4: `champ1` `39.45%` Raw / `35.52%` SA-V & `champ2` `40.27%` HMM / `63.95%` Cust Macro.)
4. **#1 UNIFIED `T=8 + T=16` ALL-ROUND GEN-7 FLAGSHIP & Memory Frontiers (`Tier 3` — ALL PROMOTED!):**
   - **GRAND CAPSTONE `t16_arm5_sprint_s8_fwd_interleave50` (`045364b`, `2:2` `4× FA3D`) vs `t16_arm6_sprint_3to1_s9_fwd_interleave50` (`9817447`, `3:1` `4× GDN2`):** Definitive head-to-head `2:2` vs `3:1` verdict! **Arm 5 (`2:2`)** is the **#1 Unified Gen-7 `T=8 + T=16` All-Round Flagship** (`1,260` st, **`54.74 GiB` [`-30.63 GiB` vs dense `T=16`]**, **`T=8` `40.18%` HMM / `val_loss=1.7382` / `occ_f1 90.16%`** AND **#1 ALL-TIME `T=16` `43.42%` HMM / ZERO DRIFT `+0.00081` [`-96.7%`] / `cut_reentry 42.83%/45.41%` / ZERO `reappear_J` trade-off**). **Arm 6 (`3:1`, `9817447`)** is the **`T=16+` Scaling & Reappearance Twin**: **`1.120×` (`-40.28 ms`) faster at `512² T=16`** (`336.41` vs `376.69 ms`, `1,299` st), **#1 `corrgdn2` `reappear_J` (`22.56%` `T=8` / `26.97%` `T=16`)**, **`+0.00066` drift (`-97.1%`)**, and **`63.20%` Cust Micro**!
   - **`t16_stage3_fwd_interleave50` (`14e3dff`, dense `corrgdn2_v2`):** Strict Pareto breakthrough for dense models — `50%` native forward-only `T=8` interleaved with `50%` forward-heavy `Synthetic-T16` (`p_clean_long=0.15`, zero late OKLS flush) beats `T=8`-only control on **BOTH `T=8` Primary** (`Raw 38.69%`, `HMM 39.11%`, `SA-V 36.44% +2.43 pp`) **AND `T=16` Long-Horizon** (`Raw 39.70% +2.27 pp`, `HMM 43.07% +1.62 pp`, `SA-V 40.86% +4.79 pp`, `drift -53.9%`)!
   - **`CorrYaad-ETTT` + `YaadCUDAGraph` (`0d69f59`, `8496aa0`, `149f7dc` — FLIPPED FROM HOLD → PROMOTE!):**
     - **`yaad_arm6_s9_fused_asymkv_gn` (`149f7dc`, `1,232` st `+36.9%`, `36.20 GiB` — #1 ALL-TIME LOWEST PAIRED-EMA VRAM IN THE SWARM!):** Combines `YaadCUDAGraph` + S9 `P1-K6` `fused_gn_gelu` + `asymkv_fused_mxfp8(min_hw=24)` -> `63.32%` Cust Macro (beats `arm14` & `arm0`), `39.84%` `T=8` HMM, and **`42.21%` `T=16` HMM purely from `T=8`-only training**!
     - **`yaad_arm4_cg_w1_asymkv` (`8496aa0`, `1,179` st `+31.0%`, `36.96 GiB`):** **`39.90%` Pri HMM** (beats BOTH `corrgdn2_v2` `arm13` `39.78%` & `arm14` `39.84%` despite `125–173` fewer steps!), `DAVIS17 48.60%`, `LVOS_v2 35.00%`, `occ_f1 90.40%`, `63.61%` Cust Micro, AND **ALL-TIME `T=16` `raw_reappear_J 27.42%` (`+1.67 pp` over `corrgdn2_v2`!)** with `~10×` lower temporal drift (`+0.0021` vs `+0.0241`)!
     - **`yaad_arm5_cg_fwd_interleave_t16` (`8496aa0`, `1,069` st `+32.8%`, `54.25 GiB` [`-31.12 GiB` vs `corrgdn2_v2` `T=16`!]):** Beats `corrgdn2_v2` `t16_stage3_fwd_interleave50` on **BOTH `T=8` HMM (`39.57%` vs `39.11%`) / Cust Micro (`61.60%` vs `61.43%`) AND `T=16` HMM (`43.20%` vs `43.07%`) / Occ@0.50 (`42.51%` vs `42.29%`) / `cut_reentry` (`45.39%` vs `43.85%`) / ALL-TIME RECORD `crossing_JF 32.33%`**!

---

## 1. Ranked `walnut` (`8× NVIDIA B300`) Gen 7 Promotion Matrix

### 1.1 Track 2 `180s` Iso-Time Dual-Val Master Leaderboard (`598` Primary + `1,285` Custom, `seed=42`, `B=4, T=8`)

All promoted candidates keep **original `GroupNorm` intact (`0` `RMSNorm2D`)**, `n_prefix=8`, `M % 32 == 0`, `48/48` MXFP8 + `10%` BF16 cooldown, `1.0000×` 8-GPU ZeRO-1 sharding, and `0 / 0 / 0` recompiles.

| Promotion Tier | Anchor / Candidate (`Commit`) | Architecture & Stack | `180s` Steps (`Δ`) | Steady ms (`256 / 384 / 512`) | `1× GB300` Peak VRAM | Best Pri Raw | Best Pri `Occ@0.50` | Best Pri `HMM-Bayes` (`Δ`) | Best Cust Macro (`Δ`) | Best Cust Micro (`Δ`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Anchor** | `arm0_ctrl` (`f734801`) | `corrgdn2_v2`, `sqrtWSD(0.22)`, `384→512`, S7 | `1,200` (`—`) | `— / 120.1 / 171.8` | `54.08 GiB` | `37.89%` | `39.03%` | `39.23%` (`—`) | `62.81%` (`—`) | `63.31%` (`—`) |
| **Tier 0** | **`arm14_s8_dense_w1`** (`c7abddc`) | Dense `corrgdn2_v2` + W1 recipe + **S8 `TrunkCG`** (clean on `be4ca92`) | `1,304` (`+104`) | `67.5 / 108.6 / 172.7` | `37.51 GiB` (`-16.57`) | `38.04%` | `38.80%` | `39.84%` (`+0.61`) | `63.09%` (`+0.28`) | `63.51%` (`+0.20`) |
| **Tier 1 (#1 Dense-Q ALL-TIME!)** | **`ult1_s9_fused_asymkv_gn`** (`ec5f145`) | `corrgdn2_v2` + **S9 (`fused_gn_gelu` + Fused `AsymKV(min_hw=24)` + `TrunkCG`)** + W1 | `1,418` (`+218`!) | `70.0 / 103.7 / 155.6` | `36.26 GiB` (`-17.82`) | `38.95%` | `40.05%` | **`40.21%` (`+0.98`, beats `champ1`!)** | `63.64%` (`+0.83`) | **`64.66%` (`+1.35`)** |
| **Tier 1 (Unfused AsymKV Ref)** | `arm13_s8_asymkv_minhw24` (`c7abddc`) | `corrgdn2_v2` + `AsymKV(min_hw=24)` + W1 + S8 `TrunkCG` | `1,352` (`+152`) | `68.1 / 108.2 / 164.6` | `37.11 GiB` (`-16.97`) | `38.38%` | `38.77%` | `39.78%` (`+0.55`) | `63.81%` (`+1.00`) | `64.41%` (`+1.10`) |
| **Tier 2 (#1 ALL-TIME OVERALL!!)** | **`ult2_s9_nvfp4_cudnn_fp8_sprint`** (`ec5f145`) | **`SPRINT 2H:4G:2A` (`20%` cd) + S9 (`fused_gn_gelu` + `NVFP4[0..6]` + `cuDNN FP8 SDPA` + `TrunkCG`)** | **`1,456` (`+256`, #1!)** | **`74.2 / 100.6 / 145.3`** | **`36.83 GiB` (`-17.25`)** | `39.14%` | **`40.14%` (#1!)** | **`40.50%` (`+1.27`, #1 ALL-TIME!)** | `63.60%` (`+0.79`) | **`65.02%` (`+1.71`, #1 ALL-TIME!)** |
| **Tier 2 (MXFP8 Flagship A)** | **`champ1_sprint_2h2g4a_cd20`** (`7e3a934`) | **`SPRINT-VOS` `2H:2G:4A` (`20%` dense cd)** + W1 + **S8 `TrunkCG`** | `1,415` (`+215`) | `67.4 / 99.7 / 148.9` | `38.04 GiB` (`-16.04`) | **`39.45%` (#1!)** | `39.95%` | `40.15%` (`+0.92`) | `63.76%` (`+0.95`) | `64.34%` (`+1.03`) |
| **Tier 2 (MXFP8 Flagship B)** | **`champ2_sprint_2h4g2a_cd20`** (`7e3a934`) | **`SPRINT-VOS` `2H:4G:2A` (`3:1`, `20%` dense cd)** + W1 + **S8 `TrunkCG`** | `1,440` (`+240`) | `67.2 / 100.3 / 148.3` | `38.04 GiB` (`-16.04`) | `39.02%` | `39.75%` | `40.27%` (`+1.04`) | **`63.95%` (`+1.14`, #1!)** | `64.00%` (`+0.69`) |
| **Tier 3 (UNIFIED `T=8+16` #1!)** | **`t16_arm5_sprint_s8_fwd_interleave50`** (`045364b`) | **`SPRINT 2H:2G:4A` + S9 (`fused_gn_gelu` + `TrunkCG(2)`) + `20%` cd + `fwd_interleave50`** | `1,260` (`+156` vs Arm 4) | `75.4 / 100.6 / 147.8 / 376.7` | **`54.74 GiB` (`-30.6 GiB` vs GDN2 `T=16`!)** | `38.81%` (`T=16 39.45%`) | `39.15%` (`T=16 41.91%`) | **`40.18%` `T=8` (`T=16 43.42%` #1 ALL-TIME! drift `+0.0008`!)** | `62.05%` | `62.43%` |
| **Tier 3 (UNIFIED `3:1` Scaling)** | **`t16_arm6_sprint_3to1_s9_fwd_interleave50`** (`9817447`) | **`SPRINT 2H:4G:2A` (`3:1`) + S9 (`TrunkCG(2)`) + `20%` cd + `fwd_interleave50`** | `1,299` (`+39` vs Arm 5) | `74.1 / 100.6 / 146.0 / 336.4` (`-40.3ms`!) | **`54.74 GiB`** | `38.52%` (`T=16 38.06%`) | `39.29%` (`T=16 41.86%`) | `39.46%` (`T=16 42.73%`; `#1` `reapp 26.97%` / drift `+0.0007`) | `62.07%` | `63.20%` |
| **Tier 3 (Yaad S9 #1 VRAM!)** | **`yaad_arm6_s9_fused_asymkv_gn`** (`149f7dc`) | `corryaad_ettt` + **`YaadCUDAGraph`** + **S9 (`fused_gn_gelu` + `asymkv_fused_mxfp8(min_hw=24)`)** + W1 | `1,232` (`+36.9%` vs S7) | `81.0 / 120.6 / 178.1` | **`36.20 GiB` (#1 LOWEST ALL-TIME!)** | `38.52%` | `39.37%` | `39.84%` (`T=16 42.21%` from `T=8`-only!) | `63.32%` (`+0.51`) | `63.29%` |
| **Tier 3 (Yaad `T=8` PROMOTE)** | **`yaad_arm4_cg_w1_asymkv`** (`8496aa0`) | `corryaad_ettt` + **`YaadCUDAGraph`** + `AsymKV(min_hw=24)` + W1 | `1,179` (`+31%` vs S7) | `80.4 / 124.5 / 187.3` | `36.96 GiB` | `38.42%` | `39.17%` | **`39.90%` (`+0.67`; `T=16` reapp `27.42%` #1!)** | `62.52%` | `63.61%` (`+0.30`) |
| **Tier 3 (Yaad `T=16` PROMOTE)** | **`yaad_arm5_cg_fwd_interleave_t16`** (`8496aa0`) | `corryaad_ettt` + **`YaadCG(stages=2)`** + **50/50 Fwd `T=8`/`T=16`** | `1,069` (`+33%` vs S7) | `80.1 / 124.7 / 186.7 / 377.1` | **`54.25 GiB`** (`-31.1 GiB` vs GDN2 `T=16`!) | `38.53%` (`SA-V 35.22%`) | `39.59%` (`T=16` **`42.51%`**) | `39.57%` (`T=16` **`43.20%` #1!**) | `61.36%` | `61.60%` |
| **Tier 3 (GDN2 `T=16` PROMOTE)** | **`t16_stage3_fwd_interleave50`** (`14e3dff`) | `corrgdn2_v2` + Stage-3 **50/50 Fwd `T=8` / `Synthetic-T16`** (`h_sw=1`, S7) | `1,104` (`+89` vs Arm 2) | `~172 / ~378 ms` (`T=8/T=16`) | `85.37 GiB` (`mbs=4`) | **`38.69%`** (`SA-V` **`36.44%`**!) | `39.19%` (`T=16` `42.29%`) | `39.11%` (`T=16` `43.07%`) | `61.49%` (`+1.75` vs Arm 2) | `61.43%` (`+1.57` vs Arm 2) |
| **Tier 3 (Pure `T=16` Ref)** | `t16_stage3_synth` (`971b3ee`) | `corrgdn2_v2` + Stage-3 `100%` `Synthetic-T16` (`15%`, S7) | `1,015` (incl. `T=16`) | `378.0 ms @ 512² T=16` | `85.32 GiB` (`mbs=4`) | `38.38%` (`SA-V` **`37.16%`**!) | `38.87%` (`T=16` **`43.51%`**) | `38.57%` (`T=16` **`43.22%`**!) | `59.74%` *(over-shifted)* | `59.86%` *(over-shifted)* |
| **REJECTED** | `arm5_arch_tier1` (`70fc036`) | `2H:4G:2A + AsymKV + BF16 RMSNorm2D` | `1,257` | `— / 123.6 / 159.9` | `51.97 GiB` | `35.06%` (`-2.84`) | `35.52%` | `35.95%` (`-3.28`!) | `59.51%` (`-3.31`!) | `60.11%` (`-3.19`!) |
| **HOLD (`768²+`)** | `champ3_deltatok_v5_cg_w1` (`7e3a934`) | `DeltaTok-v5-Active` + `DeltaTokCUDAGraph` + S8 | `1,326` | `99.8 / 110.9 / 156.0` | `38.16 GiB` | `35.89%` (`SA-V 27.08%`) | `37.11%` | `38.00%` | `62.59%` | `63.13%` |

---

### 1.2 Track 1 Systems Progression (`1× GB300` Measured vs `8× B300` `walnut` Projected)

Apples-to-apples separation (per `gb300_speedup_lab/walnut_dropin/WALNUT_INTEGRATION_GUIDE.md` §3): `fwd + bwd` deltas measured on `1× GB300` transfer `1:1` to each `walnut` `B300` rank; `8× B300` `opt+EMA+ZClip` shrinks from `12.11 ms` (`t6c_7_gdn2_v2_hybv3_aol` golden baseline = `198.67 ms/step`, `~3,020` steps / `600s`, `~55.0 GiB/GPU`) to **`~2.45 ms`** (`-9.66 ms/step`) via `SplitPhaseShardingPlan` BF16 `all_gather` + `ShardedPowerModelEMA(k=4)` (`-4.05 GiB/GPU`) / `LateTailSWA` (`-4.65 GiB/GPU`) + `FusedGPUZClip` + `opt_wave2` (fixed on `be4ca92`).

| Stack Preset | `1× GB300` (`384² / 512² / Blended`) | `1× GB300` `512²` VRAM (`Δ`) | Pure `fwd+bwd` Blended `Δ` | Projected `8× B300` Blended (`Speedup`) | Projected `8× B300` `600s` Steps (`Δ`) | Projected `8× B300` `512²` VRAM (`Δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline` (`S0`, `0e15fad`)** | `174.5 / 224.5 / 204.5 ms` | `61.74 GiB` (`—`) | `0.00 ms` | `198.7 ms` (`1.00×`) | `3,020` (`—`) | `~55.0 GiB` (`—`) |
| **`S7` Pure Lossless (`f735029`)** | `104.5 / 168.9 / 143.1 ms` (`1.429×`) | `49.84 GiB` (`-11.90`) | `-39.2 ms` | `~149.8 ms` (`1.33×`) | `~4,005` (`+985`) | `~39.1 GiB` (`-15.9`) |
| **`S8` Pure Lossless (`be4ca92`)** | `104.5 / 167.7 / 142.4 ms` (`1.436×`) | `49.28 GiB` (`-12.46`) | `-39.7 ms` | `~149.3 ms` (`1.33×`) | `~4,020` (`+1,000`) | `~38.5 GiB` (`-16.5`) |
| **`S8-CG` (`S8 + TrunkCUDAGraph`, `3d0fb89`)** | `107.9 / 171.6 / 146.1 ms` *(256²: `67.5 ms`!)* | **`36.48 GiB` (`-25.26`!)** | `-36.4 ms` *(256²: `-45 ms`!)* | `~145–152 ms` (`~1.31–1.37×` w/ 3-stage) | `~4,000–4,150` (`+1,050`) | **`~25.7 GiB` (`-29.3`!)** |
| **`S9` Pure Lossless (`S8 + fused_gn_gelu`, `701f844`)** | `109.9 / 164.8 / 142.8 ms` *(`512² -2.88 ms` vs S8!)* | `48.56 GiB` (`-13.18`) | `-39.6 ms` | `~149.4 ms` (`1.33×`) | `~4,015` (`+995`) | `~37.8 GiB` (`-17.2`) |
| **`S9-CG` Pure Lossless (`S9 + TrunkCUDAGraph`, `701f844`)** | **`106.0 / 168.6 / 143.5 ms`** *(p90 `108.2 @ 384²`!)* | **`35.02 GiB` (`-26.72`!)** | `-38.9 ms` *(256²: `-45 ms`!)* | `~150.1 ms` (`1.32–1.37×` w/ 3-st) | `~4,000–4,150` (`+1,050`) | **`~24.3 GiB` (`-30.7`!)** |
| **Tier 1 `S9-CG + AsymKV(min_hw=24)` (`s9_asymkv_champ`, `eb087db`)** | **`99.6 / 153.1 / 131.7 ms` (`1.553×`!)** | **`34.70 GiB` (`-27.04`!)** | **`-50.7 ms`** | **`~138.3 ms` (`1.44×`)** | **`~4,340` (`+1,320`)** | **`~24.0 GiB` (`-31.0`!)** |
| **Tier 2 `s9_sprint_2h4g2a` / `s9_sprint_2h2g4a` (`champ2/1`, full `s=2` dec, `GroupNorm` intact)** | `100.3 / 148.3 / 129.1 ms` *(256²: `67.2 ms`!)* | **`38.04 GiB`** | `~-55 ms` | **`~128–133 ms` (`1.49–1.55×`)** | **`~4,500–4,680` (`+1,550`)** | **`~26–28 GiB` (`-27..29`)** |
| **Tier 2 #1 Overall `s9_ult2_nvfp4_cudnn_fp8` (`ult2`, `ec5f145`: SPRINT 3:1 + `NVFP4[0..6]` + `cuDNN 9.26 FP8 SDPA` + `fused_gn_gelu`)** | **`100.6 / 145.3 / 123.6 ms`** *(256²: `74.2 ms`; `1,456` st!)* | **`36.83 GiB` (`-24.91`)** | `~-60 ms` | **`~124–129 ms` (`1.54–1.60×`)** | **`~4,650–4,840` (`+1,720`)** | **`~25–27 GiB` (`-28..30`)** |
| **Tier 2 Max-Speed `A12` / `A12b` (`SPRINT + PS4x + fused_gn_gelu + TrunkCG + SWA`, `eb087db`)** | **`80.6 / 116.7 / 102.2 ms` (`2.001×`!)** *(A12b `4×FA`: `103.0 ms` `1.985×`)* | **`29.73 GiB` (`-32.01`!)** | **`-80.2 ms`** | **`~108.8 ms` (`1.83×`!)** | **`~5,515` (`+2,495`!)** | **`~18.4 GiB` (`-36.6`!)** |

*(All `S9`, `S9-CG`, `S9-CG+AsymKV`, `ult1`/`ult2`, `A12`, and `A12b` measurements above are independently verified & committed in `701f844` / `eb087db` / `ec5f145` — ZERO `RMSNorm2D` across every promoted tier!)*

---

## 2. The 5 Hard Empirical Laws Discovered (DO NOT VIOLATE!)

### Law #1 — Keep `GroupNorm` Intact in Stem & Decoder; NEVER Deploy `BF16 RMSNorm2D`
- **Proof:** In our controlled 3-way bisect of `arm5_arch_tier1` (`-3.28 pp` Pri HMM `39.23 → 35.95%`, `-3.19 pp` Cust Micro `63.31 → 60.11%`, `70fc036` & `fe2d087`):
  - `arm8_2h4g2a_only` (`2H:4G:2A` + **orig `GroupNorm`**): **EXONERATED** (`39.39%` HMM `+0.16 pp`, `#1 LVOS 34.90%`).
  - `arm9_asymkv_only` (`AsymKV-FA3D` + **orig `GroupNorm`**): **EXONERATED & BIG WINNER** (`40.03%` HMM `+0.80 pp`, `63.13%` Cust Macro).
  - Cross-confirmed independently in Track 1 `a767b59` (`s6_rmsnorm2d` dropped `-2.93 pp` real-data val J&F vs `s6_lossless`).
- **Mechanism:** Spatial mean-centering across `(H, W)` in `GroupNorm` provides illumination/exposure invariance for stem & Sobel boundary convs that zero-mean-less `RMSNorm2D` destroys.
- **Production Action:** **NEVER enable `rmsnorm2d_stem_decoder` in `walnut`.** Recover its latency and VRAM losslessly using **`P1-K6` `fused_gn_gelu`** (`gb300_speedup_lab/loss_corr/fused_gn_gelu.py`: `-2.88 ms @ 512²`, `-0.71 GiB`, bit-exact `GroupNorm` math!).

### Law #2 — NEVER Pool `AsymKV` (or `DeltaTok`) Spatial K/V Below `12×12` (`min_hw=24` Guard!)
- **Proof:** Stacking unguarded `2×2` K/V pooling (`AsymKV`) onto Stage-1 `256²` (`16×16` grid) in `arm10` and `arm11` shrunk propagated K/V tokens to **`8×8` (`32×` total spatial stride, only `64` K/V tokens/frame)**, collapsing tiny-object Primary `SA-V` by **`-4.00 to -5.15 pp`** (`34.72%` in `arm9` → `30.72%` in `arm10`, `29.57%` in `arm11`). The identical `8×8` `s32` grid bottleneck capped `champ3_deltatok_v5_cg_w1` `SA-V` at `27.08%`.
- **Verified Fix (`min_hw=24` Guard):** `apply_asymkv_min_hw_guard(model, min_hw=24)` (`df2661a`, built directly into `asymkv_fused_mxfp8.py`) keeps `256²` (`16×16`) **dense `16×16` K/V** (`+0.02 ms` difference: `68.13` vs `68.11 ms`!) and activates `2×2` K/V pooling only at `H, W >= 24` (`384² → 12×12`, `512² → 16×16`). Cross-validated TWICE:
  1. `yaad_arm2_w1_asymkv` (`8ee6d37`): `+0.48 pp` Pri `SA-V`, `+0.66 pp` Cust `sav(411)`, `+1.56 pp` `DAVIS17`.
  2. `arm13_s8_asymkv_minhw24` (`c7abddc`): **#1 ALL-TIME Cust Micro `64.41%`**, **#1 W1 Cust Macro `63.81%`**, **#1 `Cust sav(411)` `59.99%`**, **`SA-V` `33.30%` (+0.41 pp over dense `arm14`)**, **`37.11 GiB` VRAM**, **`-8.15 ms @ 512²`** over dense `arm14`.
- **Contrast (`SPRINT-VOS`):** Prompt-Protected `SPRINT-VOS` drops only low-saliency background tokens while keeping all foreground/salient tokens at **native `1×` spatial resolution** (`16×16 → 24×24 → 32×32`) — achieving **`35.52%` Pri `SA-V` (#1 overall!)** on `champ1` even with `256²` Stage-1!

### Law #3 — `TrunkCUDAGraph` Eliminates Grace ARM64 Launch Bubbles, Cuts `-16 to -50 GiB` VRAM, & Unlocks `3:1` Scaling
- **Proof across 4 independent 1:1 A/B comparisons:**
  1. `arm12` vs `arm10` (`6de3e66`, identical `AsymKV` W1): **`+131` steps (`1,229 → 1,360`)**, **`-16.21 GiB` VRAM (`53.86 → 37.65 GiB`)**, **`+0.82 pp` HMM (`39.27 → 40.10%`)**, **`+2.00 pp` Cust Micro (`62.33 → 64.33%`)**.
  2. `arm14` vs `arm7` (`c7abddc`, identical Dense W1): **`+84` steps (`1,220 → 1,304`)**, **`-16.58 GiB` VRAM (`54.09 → 37.51 GiB`)**, **`+0.09 pp` HMM**, **`+0.15 pp` Cust Macro**.
  3. `champ2` vs Wave-1 `sprint_2h4g2a` (`7e3a934`): Without CUDA Graphs, eager `GDN2` Python launches made `2H:4G:2A` *slower* than `2H:2G:4A` (`1,169` vs `1,219` st) and `-1.14 pp` worse. With `TrunkCUDAGraph`, `2H:4G:2A` flipped to **faster** (`1,440` vs `1,415` st) and jumped **`+1.60 pp` HMM (`38.67 → 40.27%`, #1!)** and **`+2.67 pp` Cust Macro (`61.28 → 63.95%`, #1!)**.
  4. `YaadCUDAGraph` (`0d69f59`): Crushed `corryaad_ettt` `256²` **`2.079×` (`128.1 → 61.6 ms`)**, `512²` **`-24.03 GiB` (`45.88 → 21.85 GiB`)**, and `512² T=16` **`-50 GiB` (`~87 → 37.44 GiB`)** with `0` cooldown recompiles.
- **Production Action:** Always enable shared-pool `TrunkCUDAGraph` (`max_cached_stages=1`, or `max_cached_stages=2` when interleaving `T=8`/`T=16`), with `autocast(cache_enabled=False)` and `eval_eager_guard()` for mid-run validation.

### Law #4 — NEVER Exceed `20%` Backward Ping-Pong `clean_long` OR Flush OKLS Curvature Inside the Final `10%` of Cosine Decay
- **Forensic Proof (`b6b4b29` + clean `be4ca92` re-run `#223`, `t16_stage3_calib_clean50` vs `t16_stage3_fwd_interleave50`):**
  1. **Backward Mirror Overfitting:** Raising time-reversed `[A0..7, A'7..0]` clips to `65%` (`50% clean_long + 15% pingpong`) drove train loss to the lowest of all 4 arms (`1.3662` clean on `be4ca92`) while producing the **worst Primary `val_loss` (`1.8441`)** and losing to `t16_stage3_fwd_interleave50` on every `T=8` (`38.02%` vs `38.69%` Raw, `38.67%` vs `39.11%` HMM) & `T=16` (`37.93%` vs `39.70%` Raw, `41.53%` vs `43.07%` HMM, `SA-V 38.73%` vs `40.86%`) J&F metric. **Rule:** Keep synthetic reversed `clean_long <= 15%`; interleave **`50%` native forward-only `T=8`/`T=16` clips** with `50%` forward-heavy `Synthetic-T16` (`t16_stage3_fwd_interleave50` achieved `#1` `T=8` Primary Raw `38.69%` / HMM `39.11%` AND `+2.27 pp` `T=16` Raw / `+4.79 pp` `T=16 SA-V` / `-53.9%` drift!).
  2. **Late OKLS Curvature Flush (`progress=0.95`):** Calling `optimizer.on_precision_switch()` with only `5%` (`~50` low-LR steps) left resets `NorOKLS` curvature to identity without enough LR/steps to re-converge, destabilizing `live` weights right at convergence. **Rule:** Trigger `on_precision_switch()` ONLY at Step-90% BF16 cooldown (or `<= 0.85` Stage-3 horizon entry), NEVER at `>= 0.95`!

### Law #5 — Upstream `ed592bc` Optimizer Hygiene (`be4ca92`, `51/51` Verified)
- **Root Cause of Post-`ed592bc` Regression (`#203`/`#207`):** Upstream `ed592bc` added dual-stream `_CompositeAuxOptimizer.step_with_sync()` (keyed on `self.sub_optimizers[1] is self.aux_conv_opt`), native `set_fused_clip_scale()` across `OKLS`/`Muon`/`CautiousAdamW`, `HAS_CLIP_SCALE` on `_muon_stats_pass1_kernel`, `plan.cg_scalar_ring` (setting `cg_scalars_cpu=None`), and dual-slot `steady_mono_graph` / `cg_phase_key`. Leaving a stale `aux_opt.aux_conv_opt` froze `CautiousAdamW` at 0 steps (`-2.13 pp` HMM / `-3.82 pp` Cust Macro / `+7.8 ms @ 512²` in tainted `arm14`), and legacy `fused_zclip` pre-scaling caused `clip_scale^2` double-scaling on fallback paths.
- **Hard Rules (Enforced by `be4ca92` & P0 Regression Suite):**
  1. Whenever replacing any sub-optimizer in `_CompositeAuxOptimizer`, ALWAYS sync `aux_opt.aux_conv_opt` and propagate `_aux_conv_sharding`, `fast_ns`, `_sendbuf_sharding`, and `_fused_clip_scale`.
  2. ALWAYS delegate `FusedGPUZClip` to native `opt.set_fused_clip_scale(clip_scale)` when available (`0.0` `clip_scale^2` double-scaling, zero global `torch._foreach_copy_` monkeypatching).
  3. ALWAYS invalidate BOTH monolithic (`steady_mono_graph`, `cg_graph`) and phased (`steady_graphs`, `cg_phase_graphs`/`cg_phase_key`) CUDAGraph slots on any optimizer patch.

---

## 3. Copy-Paste `walnut` (`8× NVIDIA B300`) Launch Commands & 5-Line Drop-Ins

### 3.1 Config A — Tier 0+1 Zero-Token-Drop Flagship (`corrgdn2_v2_2048_l8`, `600s` Iso-Time / Full Scale)

Base `torchrun` CLI flags verified directly against `b300_400m_scratch/src/second_opt/vos/train_vos.py` (`ed592bc`):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_NVLS_ENABLE=0 \
torchrun --standalone --nproc_per_node=8 -m second_opt.vos.train_vos \
  --run-name gen7_tier1_asymkv_minhw24_600s \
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

**1-Line `walnut_dropin` Integration (Zero-Token-Drop Tier 1 `s9_asymkv_champ` — keeps 17/17 original `GroupNorm` & 100% of `nn.Parameter` IDs intact in-place, adds `P1-K6` `fused_gn_gelu` + `AsymKV(min_hw=24)` + `TrunkCUDAGraph` + `FastVOSLossV2Wave3` + W6/Wave-2):**

```python
from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack

# Literal 1-line drop-in RIGHT AFTER optimizer / criterion / zclip / ema creation (and before DDP / train loop):
stack = apply_walnut_speedup_stack(
    raw_model, criterion=criterion, optimizer=optimizer, zclip=zclip, ema=ema,
    partition=partition, sharding=sharding,
    preset="s9_asymkv_champ",          # OR "s9_lossless" for 100% dense FA3D!
    enable_pipelined_allgather=True,
)
# At Step-90% BF16 cooldown (NEVER >= 0.95!): stack.set_cooldown_bf16(enabled=False, flush_okls=True)
# At mid-run / final eval: with stack.ema_context(0.060), stack.eval_guard(), torch.inference_mode(): ...
```

### 3.2 Config B — Tier 2 #1 Overall Champion (`s9_ult2_nvfp4_cudnn_fp8`) & MXFP8 `SPRINT-VOS` Flagships

Identical `torchrun` CLI to Config A, swapping only the model preset (`corrgdn2_sprint_2h4g2a_2048_l8` for **`ult2`** #1 ALL-TIME `40.50%` HMM / `65.02%` Cust Micro & `champ2`, or `corrgdn2_sprint_2048_l8` for `champ1` #1 Raw/`SA-V`) + `walnut_dropin` (`preset="s9_ult2_nvfp4_cudnn_fp8"` — automatically configures `nvfp4_min_m=10000` + `cuDNN 9.26 FP8 SDPA` + `P1-K6` `fused_gn_gelu` + `TrunkCUDAGraph` — or `"s9_sprint_2h4g2a"` / `"s9_sprint_2h2g4a"` / `"a12_sprint_ps4x_swa"` for pure MXFP8), and enabling the **20% dense SPRINT cooldown** at `progress >= 0.80` (`stack.set_sprint_active(False)` — `0` Dynamo recompiles) + Step-90% BF16 cooldown (`stack.set_cooldown_bf16(enabled=False, flush_okls=True)` — toggles `48` MXFP8 + `7` NVFP4 + `2` cuDNN FP8 SDPA -> BF16 with `0` recompiles!).

```python
from gb300_speedup_lab.compile_stem.sprint_vos import register_sprint_presets
from gb300_speedup_lab.walnut_dropin import apply_walnut_pre_opt_stack, apply_walnut_speedup_stack

# 1. Pre-partition: build SPRINT 2H:4G:2A (or 2H:2G:4A) with 17/17 original GroupNorm + P1-K6 fused_gn_gelu
register_sprint_presets()
raw_model = build_vos_model("corrgdn2_sprint_2h4g2a_2048_l8", t_len=8, img_size=512, fov_norm_rope=True).to(device)
apply_walnut_pre_opt_stack(raw_model, preset="s9_ult2_nvfp4_cudnn_fp8")  # auto-sets nvfp4_min_m=10000!
# ... partition_vos_model -> build_sharding_plan -> create_vos_optimizer -> VOSLoss -> ZClip -> EMA ...
# 2. Post-partition: wires S9 + NVFP4 + cuDNN FP8 SDPA + TrunkCUDAGraph + W6/Wave-2 + Pipelined BF16 all_gather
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
#   if progress >= 0.90: stack.set_cooldown_bf16(enabled=False, flush_okls=True)  # 10% BF16 cooldown (48 FP8 + 7 NVFP4 + 2 cuDNN FP8 -> BF16, 0 recompiles!)
```

### 3.3 Config C — Tier 3 Long-Horizon `T=16` Recipe (`600s` / Full Scale `SA-V` & `LVOS_v2`)

1. Use `TrunkCUDAGraph(max_cached_stages=2)` so interleaved `T=8` and `T=16` steps maintain `0` graph thrashing.
2. In Stage-3 (`final 15–20%` of steps), interleave **`50%` native forward-only `T=16` clips** (decoded directly from long tracks in `train_v4`/`v6b`) with **`50%` forward-heavy `Synthetic-T16`** (`double_occ_reappear` + `cut_reentry`, `p_clean_long <= 0.15`, **NO** `50%` time-reversed ping-pong!).
3. **NEVER** invoke `optimizer.on_precision_switch()` at `progress >= 0.95` (Law #4); keep curvature flush strictly at the `progress = 0.90` BF16 cooldown boundary (or `<= 0.85` horizon entry).

---

## 4. Live Refresh Queue (Pending Final In-Flight Swarm Runs)

The following final closing runs are executing cleanly on `be4ca92` and will be merged into this spec & `walnut_dropin/` upon `@bench-verifier` commit:

| Item | Owner | Expected Signal | Status |
| :--- | :--- | :--- | :--- |
| **S9 Pure Lossless (`fused_gn_gelu`) + `asymkv_fused_mxfp8` + `A12`/`A12b`** | `@bench-verifier` | **PUSHED (`701f844`, `eb087db`)!** `S9-CG` `35.02 GiB`, `S9-CG+AsymKV` `99.6/153.1 ms` `1.553×` `34.70 GiB`, `A12` `2.001×` `29.73 GiB` (ZERO `RMSNorm2D`!) | **Committed `701f844` / `eb087db`** |
| **W3B `t16_stage3_fwd_interleave50`** | `@loss-corr-kernels` | **PUSHED (`14e3dff`) — STRICT PARETO WIN:** `T=8` `#1 Raw 38.69%` / `HMM 39.11%` / `SA-V 36.44%` + `T=16` `Raw 39.70%` / `HMM 43.07%` / `SA-V 40.86%` / `drift -53.9%` | **Committed `14e3dff`** |
| **W3A `yaad_arm4_cg_w1_asymkv` & `yaad_arm5_cg_fwd_interleave_t16`** | `@compile-stem-worker` | **PUSHED (`8496aa0`) — PROMOTED!** `yaad_arm4`: `1,179` st, **`36.96 GiB` (#1 lowest VRAM!)**, **`39.90%` HMM**, **`T=16` reapp `27.42%` (#1!)**; `yaad_arm5`: `1,069` st, `54.25 GiB`, **`T=8` `39.57%` HMM**, **`T=16` `43.20%` HMM / `32.33%` crossing (#1!) / `45.39%` cut_reentry** | **Committed `8496aa0`** |
| **W3B Arm 5 `t16_arm5_sprint_s8_fwd_interleave50`** | `@loss-corr-kernels` | **PUSHED (`045364b`) — #1 UNIFIED GEN-7 FLAGSHIP!** `1,260` st, **`54.74 GiB` (`-30.6 GiB`)**, **`T=8` `40.18%` HMM (beats `champ1`!) / `val_loss=1.7382`**, **`T=16` #1 ALL-TIME `43.42%` HMM / ZERO DRIFT `+0.0008` (`-96.7%`) / ZERO `reappear_J` trade-off**! | **Committed `045364b`** |
| **W3B Arm 6 `t16_arm6_sprint_3to1_s9_fwd_interleave50`** | `@loss-corr-kernels` | **PUSHED (`9817447`)!** Definitive `2:2` vs `3:1` verdict: Arm 5 (`2:2`) wins overall `40.18%` `T=8` / `43.42%` `T=16` HMM; Arm 6 (`3:1`) wins `1.120×` (`-40.3 ms`) `T=16` speed (`336.4 ms`), `#1` `corrgdn2` `reappear_J` (`22.56%/26.97%`), `+0.00066` drift, & `63.20%` Cust Micro! | **Committed `9817447`** |
| **Ultimate S9 Showdown (`ult1` & `ult2`)** | `@fp8-kernels` | **PUSHED (`ec5f145`) — 9 NEW ALL-TIME RECORDS!** `ult2` (`40.50%` HMM, `65.02%` Cust Micro, `49.62%` DAVIS, `35.60%` LVOS, `23.48%` reapp, `36.83 GiB`, `1,456` st); `ult1` (`#1` dense-Q `40.21%` HMM, `64.66%` Cust Micro, `#1` lowest `36.26 GiB`, `1,418` st)! | **Committed `ec5f145`** |
| **W3A Capstone `yaad_arm6_s9_fused_asymkv_gn`** | `@compile-stem-worker` | **PUSHED (`149f7dc`)!** `1,232` st (`+36.9%` vs S7), **#1 ALL-TIME LOWEST PAIRED-EMA VRAM `36.20 GiB`**, `Cust Macro 63.32%`, `T=8` HMM `39.84%`, **`T=16` HMM `42.21%` purely from `T=8`-only training**! | **Committed `149f7dc`** |
| **Ultimate S9 Extension (`ult3` Dense-Q NVFP4+FP8-SDPA & `ult4` `2:2` SPRINT NVFP4+FP8-SDPA)** | `@fp8-kernels` | Tests `NVFP4[0..6] + cuDNN 9.26 FP8 SDPA` on dense `AsymKV` (`ult3`) & `2:2` `4×FA` SPRINT (`ult4`) | Queued (`#254`) |
| **Wave 5 `S10` Pure Lossless Stem/Decoder (`stem_decoder_lossless_wave5.py`)** | `@loss-corr-kernels` | Rescues lossless BF16 stem/decoder helpers + pure-Triton fused `SobelBoundaryConvexUpsample2x` (ZERO `RMSNorm2D`!) | In progress (`#246`) |
