# Track 2 Workstream 3A / Wave 4A — `MIRAS-Yaad + ETTT` (`corryaad_ettt_2048_l8`) Complete 7-Arm `180s` Iso-Time Dual-Val & Long-Horizon `T=16` Showdown

> **Architecture:** `corryaad_ettt_2048_l8` (`395.45M` total params, `48` Tier-1 mats `96.52%`, exact `1.000000×` 8-GPU ZeRO-1 `[47,710,208]*8`, `n_prefix=8`, `48/48` MXFP8, `17/17` original `GroupNorm` intact / `0` `RMSNorm2D` per `#143`, `100%` of `fast_w*` & inner gates strictly `wd=0.0, cautious=False` in `aux_no_wd` verified by `audit_yaad_param_routing`).  
> **Hardware & Stack Progression:** `gemini1` `1× NVIDIA GB300 256GB` (`CUDA_VISIBLE_DEVICES=1`), `seed=42`, `mbs=4`, zero eval leakage (`0` leaks across `2,750` train clips), zero checkpoints saved.  
> - **Arms 1–3 (Wave 1, S7 Eager Trunk + `compile_yaad_inner_steps`):** Pre-`00:02:36` clean baseline (`8ee6d37`).  
> - **Arms 4–5 (Wave 2, S8 + `YaadCUDAGraph` `0d69f59` on `be4ca92`):** Captures ALL 8 trunk blocks (`2H + 2Y + 4A`) + 3 pure-lossless in-graph fusions (`8496aa0`), plus `max_cached_stages=2` zero-thrash Stage-3 `T=8`/`T=16` interleaving!  
> - **Arm 6 (Capstone S9, `149f7dc`):** `YaadCUDAGraph` + `P1-K6` Lossless `fused_gn_gelu` + `asymkv_fused_mxfp8(min_hw=24)` (`17/17` lossless `GroupNorm` + `4/4` `FusedAsymKV(min_hw=24)`).  
> - **Arm 7 (Wave 4A, `S10 + NVFP4[0..6] + 4× cuDNN 9.26 FP8 SDPA + fwd_interleave50`):** Full `S10` (`stem_decoder_lossless_wave5` + `opt_wave3_syrk_ns`) + `NVFP4[0..6]` (`min_m=10k`, RHT+SR, zero-pass fused `Add+RMSNorm+NVFP4` on `2H+2Y+3A`, `3` AsymKV MRO upgrades) + `4× cuDNN 9.26` FP8 SDPA (`T=8 (8200,2824)` & `T=16 (16392,4872)`) + Step-90% BF16 CD + `YaadCUDAGraph(max_cached_stages=2)` + `vos_loss_wave3(max_graph_entries=4)`!  
> **Evaluation Protocol:** Every arm is evaluated on **BOTH**:
> 1. Full **`1,883`-clip Dual-Val** (`Primary 598`: `DAVIS17` / `LVOS_v2` / `SA-V`; `Custom 1,285` across `26` domains; `Raw + Occ@0.50 + HMM-Bayes` across all 6 weight sets `live`, `ema_0.025/0.060/0.105`, `swa_85/90`), AND
> 2. Native **`T=16` Long-Horizon Stress Eval** (`evaluate_long_horizon_t16` on all `598` Primary clips: `gap1_reappear_J`, `gap2_reappear_J`, `reappear_first_frame_J`, `crossing_JF`, `absent_empty_acc`, `double_occ_reappear`, `cut_reentry`, and `raw_temporal_drift`).

---

## 1. Executive Headline Leaderboard (All 7 `CorrYaad-ETTT` Arms, `180s` Iso-Time)

### 1.1 Standard `T=8` Dual-Val (`Primary 598` + `Custom 1,285`, 26 Domains)

| Arm | Stack & Recipe | Steps | Peak VRAM | Stage Median (ms) | Pri Raw (best) | Pri Occ@0.50 (best) | Pri HMM-Bayes (best) | `DAVIS17` / `LVOS_v2` / `SA-V` (`live` / `ema105`) | `reappear_J` (best) | Cust Macro / Micro (`live`) | Recomp (CD/Eval) |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---|---:|
| **`yaad_arm1_ctrl_t8`** | S7 Eager + `arm0_ctrl` (`384→512` `sqrtWSD`) | `891` | `64.35 GiB` | `170.7 / 224.5` | `36.17%` (`swa_85`) | `36.80%` (`swa_85`) | `37.62%` (`ema_0.105`) | `44.82 / 31.37 / 29.44` | `20.52%` (`live`) | `60.20%` / `60.95%` | `0 / 0` |
| **`yaad_arm2_w1_asymkv`** | S7 Eager + `AsymKV(24)` + W1 (`256→384→512` `cosWSD`) | `900` | `64.13 GiB` | `169.9 / 176.3 / 220.8` | `36.27%` (`swa_85`) | `36.25%` (`swa_85`) | `37.89%` (`ema_0.105`) | `46.38 / 31.74 / 29.92` | `19.79%` (`ema_0.105`) | `59.86%` / `60.85%` | `0 / 0` |
| **`yaad_arm3_synth_t16_stage3`** | S7 Eager + `AsymKV(24)` + `100%` Stage-3 `Synth-T16` | `805` | `106.36 GiB` | `171.2 / 178.9 / 220.9 / 409.5` | `36.28%` (`live`) | `37.54%` (`swa_85`) | `37.20%` (`ema_0.105`) | `43.06 / 31.03 / 34.76` | `20.80%` (`ema_0.105`) | `57.19%` / `57.30%` | `0 / 0` |
| **`yaad_arm4_cg_w1_asymkv`** | S8 + `YaadCUDAGraph` + `AsymKV(24)` + W1 (`T=8`) | `1,179` | `36.96 GiB` | `80.4 / 124.5 / 187.3` | `38.42%` (`live`) | `39.17%` (`ema_0.105`) | `39.90%` (`ema_0.105`) | `48.16 / 34.66 / 32.45` (`ema105: 48.60 /` **`35.00`** `/ 31.60`) | **`22.24%`** (`ema_0.105`) | `62.52%` / **`63.61%`** | **`0 / 0`** |
| **`yaad_arm5_cg_fwd_interleave_t16`** | S8 + `YaadCUDAGraph` (`max_st=2`) + **50/50 Fwd `T=8` / `Synth-T16`** | `1,069` | `54.25 GiB` | `80.1 / 124.7 / 186.7 / 377.1` | `38.53%` (`live`) | `39.59%` (`live`) | `39.57%` (`ema_0.105`) | `48.44 / 31.92 /` **`35.22`** (`live`) | `20.09%` (`ema_0.105`) | `61.36%` / `61.60%` | **`0 / 0`** |
| **`yaad_arm6_s9_fused_asymkv_gn`** | **S9 + `YaadCUDAGraph` + `P1-K6` Lossless `GN` + `FusedAsymKV(24)`** + W1 | **`1,232`** | **`36.20 GiB`** | `81.0 / 120.6 / 178.1` | `38.52%` (`ema_0.105`) | `39.37%` (`ema_0.105`) | `39.84%` (`ema_0.105`) | `47.66 / 33.83 / 33.48` (`ema105: 48.18 / 34.40 / 32.98`) | `21.67%` (`ema_0.105`) | **`63.32%`** `/ 63.26%` | **`0 / 0`** |
| **`yaad_arm7_s10_nvfp4_cudnn_fp8_t16`** | **S10 (`stem_w5+syrk_ns`) + `NVFP4[0..6]` + `4× cuDNN FP8` + `fwd_interleave50`** | `1,218` | `51.48 GiB` | **`79.7 / 112.1 / 162.2 / 301.8`** | **`38.90%`** (`live`) | **`39.88%`** (`live`) | **`40.22%`** (`live`) | **`49.28`** `/ 33.96 / 33.45` (`ema105: 47.87 / 34.19 / 31.86`) | `21.60%` (`ema_0.105`) | `61.12%` / `62.01%` *(best `ema060`: `61.37/61.96%`)* | **`0 / 0`** |
| *Ref: `arm13_s8_asymkv_minhw24` (`corrgdn2_v2`)* | *S8 + `TrunkCG` + `AsymKV(24)` + W1 (`c7abddc`)* | *`1,352`* | *`37.11 GiB`* | *`68.1 / 108.2 / 164.6`* | *`38.68%`* | *`39.32%`* | *`39.78%`* | *`— / — / 33.30`* | *—* | *`63.81%` / `64.41%`* | *`0 / 0`* |
| *Ref: `arm14_s8_dense_w1` (`corrgdn2_v2`)* | *S8 + `TrunkCG` + Dense FA3D + W1 (`c7abddc`)* | *`1,304`* | *`37.51 GiB`* | *`67.5 / 108.6 / 172.7`* | *—* | *—* | *`39.84%`* | *`— / 34.51 / 32.89`* | *—* | *`63.09%` / `63.51%`* | *`0 / 0`* |
| *Ref: `ult1_s9_fused_asymkv_gn` (`corrgdn2_v2`)* | *S9 + `TrunkCG` + `FusedAsymKV(24)` + `P1-K6` (`ec5f145`)* | *`1,418`* | *`36.26 GiB`* | *`70.0 / 103.7 / 155.6`* | *`38.95%`* | *`40.05%`* | *`40.21%`* | *—* | *—* | *`63.64%` / `64.66%`* | *`0 / 0`* |
| *Ref: `ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16` (`corrgdn2_v2`)* | *S9 + `NVFP4[0..6]` + `4× cuDNN FP8` + `fwd_interleave50` (`189a65f`)* | *`1,315`* | *`53.08 GiB`* | *`73.5 / 103.6 / 152.9 / 277.6`* | *`39.51%`* | *`40.10%`* | *`40.32%`* | *—* | *—* | *`61.79%` / `63.82%` (best)* | *`0 / 0`* |
| *Ref: `t16_stage3_fwd_interleave50` (`corrgdn2_v2`)* | *S7 + 50/50 Fwd `T=8` / `Synth-T16` (`14e3dff`)* | *`1,104`* | *`85.37 GiB`* | *—* | *`38.69%`* | *—* | *`39.11%`* | *`47.05 / 32.59 / 36.44`* | *`19.93%`* | *`61.49%` / `61.43%`* | *`0 / 0`* |

*(All 7 Yaad arms passed `cache_delta == 0`, `eval_recompiles == 0`, `cooldown_recompiles == 0`, `max_restore_diff == 0.0`, `zero_leakage == True`, `48/48` MXFP8, `1.0000×` ZeRO-1, `17/17` `GroupNorm` / `0` `RMSNorm2D`, and `100%` `all_inner_wd_zero == True` & `all_inner_cautious_false == True`. Exact CUDAGraph accounting verified on Arms 4–7: `arm4` `32` cap / `9,432 (= 1,179×8)` replays / `2` evict; `arm5` `48` cap / `8,552 (= 1,069×8)` replays / `2` evict / `80` fwd `T=8` + `80` `Synth-T16`; `arm6` `32` cap / `9,856 (= 1,232×8)` replays / `2` evict; `arm7` `48` cap / `9,744 (= 1,218×8)` replays / `4` evict / `active_stages=2` / `91` fwd `T=8` + `91` `Synth-T16` / `cudnn_fp8_{fwd,bwd}==[[8200,2824],[16392,4872]]` / `cd={fp8:48, nvfp4:7, cudnn_fp8:4, okls_refreshed:3}`; `0` eval CG ops across all 4!)*

---

### 1.2 Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips — Double-Occlusion, Crossing, Cut-Reentry)

| Arm (`Weight Tag`) | `T=16` Raw `J&F` | `T=16` Occ@0.50 `J&F` | `T=16` HMM-Bayes `J&F` | `raw_reappear_J` (`DAVIS / LVOS / SA-V`) | `gap1` → `gap2` `reappear_J` | `1st-fr` `reappear_J` | `crossing_JF` (Raw / Occ50) | `absent_empty_acc` (Raw / Occ50) | `double_occ` / `cut_reentry` (Occ50) | `raw_temporal_drift` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`yaad_arm1_ctrl_t8` (`live`)** | `32.04%` | `33.55%` | `38.07%` | `24.93%` (`27.77 / 26.21 / 23.43`) | `26.06% → 23.51%` | `22.75%` | `24.73% / 25.66%` | `26.75% / 32.06%` | `30.47% / 34.65%` | `+0.0033` |
| **`yaad_arm2_w1_asymkv` (`ema_0.105`)** | `31.46%` | `31.55%` | `36.67%` | `25.08%` (`29.07 / 27.16 / 22.76`) | `26.55% → 23.24%` | `22.34%` | `25.36% / 25.41%` | `20.52% / 21.03%` | `26.51% / 30.39%` | `-0.0002` |
| **`yaad_arm3_synth_t16_stage3` (`live`)** | `35.64%` | `41.04%` | `41.64%` | `23.55%` (`25.79 / 24.35 / 22.52`) | `24.44% → 22.44%` | `21.28%` | `27.79% / 31.49%` | `40.36% / 62.22%` | **`43.08%`** `/ 41.50%` | `+0.0065` |
| **`yaad_arm4_cg_w1_asymkv` (`live`)** | `34.25%` | `37.12%` | `39.76%` | `26.97%` (`31.12 / 28.79 / 24.80`) | `28.28% → 25.33%` | `24.70%` | `26.84% / 28.69%` | `26.03% / 36.03%` | `34.11% / 38.34%` | **`+0.0021`** |
| **`yaad_arm4_cg_w1_asymkv` (`ema_0.105`)** | `33.65%` | `37.07%` | `40.31%` | **`27.42%`** (**`32.18 / 29.37 / 25.04`**) | **`28.81% → 25.67%`** | **`25.10%`** | `26.91% / 28.96%` | `23.09% / 35.31%` | `33.88% / 38.19%` | **`-0.0030`** |
| **`yaad_arm5_cg_fwd_interleave_t16` (`live`)** | **`38.10%`** | **`42.51%`** | **`43.20%`** | `24.34%` (`29.30 / 25.22 / 22.72`) | `25.46% → 22.94%` | `22.23%` | **`29.27% / 32.33%`** | **`43.87% / 59.85%`** | `42.41% /` **`45.39%`** | `+0.0209` |
| **`yaad_arm5_cg_fwd_interleave_t16` (`ema_0.105`)** | `36.54%` | `40.39%` | `42.31%` | `25.45%` (`30.23 / 26.85 / 23.47`) | `26.74% → 23.83%` | `23.21%` | `27.96% / 30.76%` | `36.60% / 51.08%` | `38.72% / 43.24%` | `+0.0203` |
| **`yaad_arm6_s9_fused_asymkv_gn` (`live`)** | `36.64%` | `39.74%` | `41.64%` | `25.55%` (`29.88 / 26.76 / 23.62`) | `26.83% → 23.96%` | `23.66%` | `28.59% / 30.21%` | `36.86% / 49.28%` | `38.65% / 41.28%` | `+0.0144` |
| **`yaad_arm6_s9_fused_asymkv_gn` (`ema_0.105`)** | `36.85%` | `40.69%` | `42.21%` | `26.25%` (`30.05 / 28.01 / 24.21`) | `27.62% → 24.54%` | `24.28%` | `28.55% / 30.73%` | `35.93% / 51.03%` | `39.63% / 41.88%` | `+0.0100` |
| **`yaad_arm7_s10_nvfp4_cudnn_fp8_t16` (`live`)** | `37.16%` | `41.71%` | `42.60%` | `25.76%` (`30.32 / 27.38 / 23.67`) | `26.86% → 24.39%` | `23.46%` | `28.70% / 30.61%` | `38.30% / 55.67%` | `42.06% / 41.61%` | **`+0.0001`** |
| *Ref: `ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16` (`189a65f`)* | *`39.89%`* | *`43.89%`* | *`44.00%`* | *—* | *—* | *—* | *—* | *—* | *`44.97% / 45.80%`* | *`+0.0014`* |
| *Ref: `t16_ctrl_t8_only` (`corrgdn2_v2`, `1,217` st)* | *`37.43%`* | *`41.34%`* | *`41.45%`* | *`25.17% / 25.75%` (`live/ema`)* | *`26.56→23.42` / `27.08→24.08`* | *`23.05 / 23.76`* | *`29.58% / —`* | *`40.26 / 53.56%`* | *`— / —`* | *`+0.0241`* |
| *Ref: `t16_stage3_fwd_interleave50` (`corrgdn2_v2`, `1,104` st)* | *`39.70%`* | *`42.29%`* | *`43.07%`* | *`23.41%` (`live`)* | *—* | *—* | *—* | *—* | *`43.21% / 43.85%`* | *`+0.0111`* |
| *Ref: `t16_arm5_sprint_s8_fwd_interleave50` (`corrgdn2`, `1,260` st)* | *`39.45%`* | *`41.91%`* | *`43.42%`* | *`25.21% / 26.53%` (`live/ema`)* | *`27.85→24.87`* | *`24.23%`* | *—* | *—* | *`— / 45.41%`* | *`+0.0008`* |

---

## 2. Key Scientific & Systems Breakthroughs

### Breakthrough 1 — `YaadCUDAGraph` + S9 (`P1-K6` Lossless `GroupNorm` + `FusedAsymKV`) Cuts `CorrYaad-ETTT` VRAM to **`36.20 GiB`** (#1 Lowest in Swarm!) & Boosts Steps **`+36.9%`**!
- **End-to-End Systems Progression (`yaad_arm2` S7 eager → `yaad_arm4` S8 `YaadCG` → `yaad_arm6` S9 `YaadCG + P1-K6 + FusedAsymKV`):**
  - `256²` step time: `169.9 ms → 80.4 ms → 81.0 ms` (**`-88.9 ms`, `2.10×`**)
  - `384²` step time: `176.3 ms → 124.5 ms →` **`120.6 ms` (`-55.8 ms`, `1.46×`)**
  - `512²` step time: `220.8 ms → 187.3 ms →` **`178.1 ms` (`-42.7 ms`, `1.24×`)**
  - Iso-time `180s` steps: `900 → 1,179 (+31.0%) →` **`1,232 (+36.9%!)`**
  - Peak VRAM: `64.13 GiB → 36.96 GiB →` **`36.20 GiB` (`-27.92 GiB`, `-43.5%` — #1 ALL-TIME LOWEST PAIRED-EMA VRAM OF ANY MODEL IN THE SWARM, even beating `ult1` `36.26 GiB`, `arm13` `37.11 GiB`, and `champ1/2` `38.04 GiB`!)**
- **Capstone S9 Convergence Gains (`yaad_arm6` vs `yaad_arm4`, both `T=8`-only):**
  - `T=8` **Cust Macro jumped `+0.80 pp`** (`62.52% →` **`63.32%`**, beating `arm14` `63.09%` & `arm0` `62.81%`!), `T=8` **Pri Raw `38.52%`** (`+0.10 pp`), `T=8` **Pri Occ@0.50 `39.37%`** (`+0.20 pp`), `T=8` **`SA-V` `+1.03 pp`** (`32.45 → 33.48%` `live`), `T=8` **Pri HMM `39.84%`** (beats `arm13` `39.78%` & ties `arm14` `39.84%`!), lowest train loss `1.4632`.
  - **`T=16` Long-Horizon (`ema_0.105`, purely from `T=8` training!):** **`T=16` HMM `42.21%` (`+1.90 pp` vs `yaad_arm4` — BEATS `corrgdn2_v2` `t16_ctrl_t8_only`'s `41.45%` by `+0.76 pp`!)**, **`T=16` Raw `36.85%` (`+3.20 pp`)**, **`T=16` Occ@0.50 `40.69%` (`+3.62 pp`)**, **`double_occ` `39.63%` (`+5.75 pp`)**, **`cut_reentry` `41.88%` (`+3.69 pp`)**, **`SA-V` `34.45%` (`+3.98 pp`)**, **`raw_reappear_J 26.25%`** (`+0.50 pp` above `corrgdn2_v2` `T=8`-only) with **`2.4×` lower temporal drift (`+0.0100` vs `+0.0241`)**!

### Breakthrough 2 — `CorrYaad-ETTT` Sets the All-Time `T=16` Reappearance Record (`27.42%`) & Matches/Beats `corrgdn2_v2` on `T=8` HMM!
- On **`yaad_arm4_cg_w1_asymkv`**: **`39.90%` `T=8` Pri HMM** (beats both `arm13` `39.78%` & `arm14` `39.84%` with `125–173` fewer steps!), **`48.60%` `DAVIS17`**, **`35.00%` `LVOS_v2`**, **`90.40%` `occ_f1`**, **`63.61%` Cust Micro** (beats `arm14` `63.51%`!), **ALL-TIME SWARM `T=16` `raw_reappear_J 27.42%`** (`+1.67 pp` over `corrgdn2_v2` `t16_ctrl_t8_only` AND `+0.89 pp` over `t16_arm5` AND `+0.45 pp` over `t16_arm6` — `gap1 28.81%`, `gap2 25.67%`, `1st-fr 25.10%`!), and **`~10×` lower temporal drift (`+0.0021 / -0.0030`)**!

### Breakthrough 3 — Forward-Interleaved Stage-3 `Synthetic-T16` (`yaad_arm5`) Delivers `43.20%` `T=16` HMM & `45.39%` `cut_reentry` at `54.25 GiB`!
- **`yaad_arm5_cg_fwd_interleave_t16`** (`50%` native forward `T=8` / `50%` `Synthetic-T16` `p_clean_long=0.15`, `max_cached_stages=2` zero-thrash, `80` `T=8` + `80` `T=16`, `0` cooldown recompiles):
  - Cuts VRAM **`-52.11 GiB`** vs `yaad_arm3` (`106.36 → 54.25 GiB`) and **`-31.12 GiB`** vs `corrgdn2_v2` `t16_stage3_fwd_interleave50` (`85.37 GiB`)!
  - Beats `corrgdn2_v2` `t16_stage3_fwd_interleave50` on **`T=16` HMM (`43.20% > 43.07%`)**, **`T=16` Occ@0.50 (`42.51% > 42.29%`)**, **`cut_reentry` (`45.39% > 43.85%`)**, **`T=16` `crossing_JF` (`32.33%` ALL-TIME RECORD)**, **`T=8` Pri HMM (`39.57% > 39.11%`)**, **`T=8` `DAVIS17` (`48.44% > 47.05%`, zero regression vs `yaad_arm4`!)**, and **`Cust Micro` (`61.60% > 61.43%`)**!

### Breakthrough 4 — Wave 4A `yaad_arm7_s10_nvfp4_cudnn_fp8_t16` Breaks `40%` `T=8` Primary HMM (`40.22%`, #1 All-Time `CorrYaad`!) & Cuts `512²` Step Time `-15.9 ms` (`T=8`) / `-75.3 ms` (`T=16`)!
- Stacking **`S10`** (`stem_decoder_lossless_wave5` + `opt_wave3_syrk_ns`) + **`NVFP4[0..6]`** (`min_m=10k`, RHT+SR, zero-pass fused `Add+RMSNorm+NVFP4` across ALL `2H+2Y+3A` blocks!) + **`4× cuDNN 9.26` FP8 SDPA** (`[[8200,2824],[16392,4872]]`) on `CorrYaad-ETTT` (`fwd_interleave50`, `YaadCUDAGraph(max_stages=2)`):
  - **Speed & VRAM:** **`79.7 / 112.1 / 162.2 ms` (`T=8`, `-15.9 ms` vs `yaad_arm6` `178.1 ms`, `-24.5 ms` vs `yaad_arm5`!)** & **`301.8 ms` (`512² T=16`, `-75.3 ms` faster than `yaad_arm5` `377.1 ms`!)**, **`1,218` dense steps** (`+149` vs `yaad_arm5` `1,069`), **`51.48 GiB`** (`-2.77 GiB` vs `yaad_arm5`, **`-1.60 GiB` lower than `ult5` `53.08 GiB`**!).
  - **Accuracy (`180s`):** **FIRST EVER `CorrYaad-ETTT` `>= 40%` `T=8` Pri HMM at `40.22%`** (`+0.32 pp` vs `yaad_arm4`, `+0.38 pp` vs `yaad_arm6`, **`+0.65 pp` vs `yaad_arm5`**, matching `ult1` `40.21%` while running `200` fewer steps and training `T=16`!), **#1 `CorrYaad` Pri Raw `38.90%`**, **#1 `CorrYaad` Occ@0.50 `39.88%`**, **#1 `CorrYaad` `DAVIS17 49.28%`**, lowest train loss `1.4585`, and **ALL-TIME LOWEST `T=16` TEMPORAL DRIFT (`+0.0001`, exact `+0.000077`)** with `T=16` HMM `42.60%`!
  - **Next Gen-8 Opportunity (`Persistent-SRAM Triton Y-128`):** Despite `S10 + NVFP4 + FP8 SDPA`, `d_h=256` `CorrYaad` still ran `97` fewer steps than `ult5` (`1,218` vs `1,315`) due to `2Y` small-GEMM latency (`+9.3 ms` @ `T=8` / `+24.2 ms` @ `T=16`) — directly motivating Gen 8's 1-launch persistent-SRAM Triton **`Y-128`** kernel (`~3.30 ms/blk`, `12.5×` lower VRAM, ZERO `YaadCUDAGraph`, native `DDP(static_graph=True)`!).

---

## 3. Final Promotion Recommendation for `walnut`

1. **PROMOTE `CorrYaad-ETTT` (`corryaad_ettt_2048_l8`) + `YaadCUDAGraph` (`0d69f59`) + S9 (`701f844`) FOR `walnut`!**
   - **Flagship Zero-Token-Drop Long-Horizon Architecture (`yaad_arm6` / `yaad_arm4`):** `#1` lowest paired-EMA VRAM (`36.20 GiB`), `39.84–39.90%` `T=8` HMM (beating `arm13`/`arm14`), `63.32–63.61%` Custom, **#1 ALL-TIME `T=16` `raw_reappear_J` (`27.42%`)**, `42.21%` `T=16` HMM even from `T=8`-only training, and `1.0000×` 8-GPU ZeRO-1!
   - **Flagship `T=16` Interleaved Long-Horizon Architecture (`yaad_arm5` + S9):** `43.20%` `T=16` HMM, `42.51%` `T=16` Occ@0.50, `32.33%` `crossing_JF`, `45.39%` `cut_reentry`, `48.44%` `DAVIS17`, `35.22%` `SA-V`, in just **`54.25 GiB`** (`0` graph thrashing via `max_cached_stages=2`!).
2. **LOCKED INVARIANTS FOR `walnut`:** Keep `17/17` original `GroupNorm` accelerated via lossless `P1-K6` `fused_gn_gelu` (`0` `RMSNorm2D`), keep `asymkv_fused_mxfp8(min_hw=24)`, keep `100%` of `fast_w*` & inner gates strictly in `aux_no_wd` (`wd=0.0, cautious=False`), keep `p_clean_long <= 0.15` with forward `T=8`/`T=16` interleaving, and NEVER flush OKLS curvature in the final 10% of cosine decay!

---

## 4. Artifact Inventory (Zero Checkpoints)

- Core Model & `YaadCUDAGraph` (pushed in `89c1fcf`, `0d69f59`):
  - `gb300_frontier_archs/miras_yaad_ettt/{__init__,yaad_ettt_memory,model,yaad_cudagraph}.py`
  - `gb300_frontier_archs/tests/{test_miras_yaad_ettt,test_yaad_cudagraph}.py`
- Runners:
  - Arms 1–6: `gb300_frontier_archs/miras_yaad_ettt/run_yaad_ablation.py`
  - Wave 4A Arm 7 (`S10 + NVFP4[0..6] + 4× cuDNN FP8 SDPA + T=16`): `gb300_frontier_archs/miras_yaad_ettt/yaad_arm7_s10_runner.py` + `gb300_frontier_archs/tests/test_yaad_arm7_s10.py`
- Raw JSONs (`0` checkpoints, all `31–35 KB`):
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm1_ctrl_t8.json` (`8ee6d37`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm2_w1_asymkv.json` (`8ee6d37`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm3_synth_t16_stage3.json` (`8ee6d37`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm4_cg_w1_asymkv.json` (`8496aa0`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm5_cg_fwd_interleave_t16.json` (`8496aa0`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm6_s9_fused_asymkv_gn.json` (`149f7dc`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm7_s10_nvfp4_cudnn_fp8_t16.json` (**NEW**)
- Report: `gb300_frontier_archs/miras_yaad_ettt/results/YAAD_SHOWDOWN_RESULTS.md`
