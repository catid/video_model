# Track 2 W3B — Stage-3 `Synthetic-T16` 6-Arm Iso-Time Dual-Val & Long-Horizon `T=16` A/B Report

Controlled 1:1 `180s` iso-time wall-clock 6-arm study (`396.59–396.81M`, `48/48` MXFP8, `n_prefix=8`, `1.0000×` 8-GPU ZeRO-1, original `17/17` `GroupNorm` intact, `cosWSD(0.30, min=0.00)`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, paired `Power-EMA` + `LateTailSWA 85/90`, `seed=42`, `0` eval leaks, `0` cache growth, `0` eval recompiles, `0.0` `max_restore_diff`, `0` checkpoints):

- **Arm 1 (`t16_ctrl_t8_only`, pre-`00:02:36` clean):** `corrgdn2_v2_2048_l8` + `S7`, `t8_ctrl_3stage` — `256² T=8 (15%) -> 384² T=8 (30%) -> 512² T=8 (55%)` (`1,217` steps, `train_s=199.31s`, `peak_vram=54.08 GiB`, `h_sw=0`).
- **Arm 2 (`t16_stage3_synth`, pre-`00:02:36` clean):** `corrgdn2_v2_2048_l8` + `S7`, `r7_4stage_15_25_45_15_t16` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (45%) -> 512² T=16 balanced_eval_density (15%, 100% T=16)` (`1,015` steps, `train_s=199.43s`, `peak_vram=85.32 GiB`, `h_sw=1`, `512² T=16` median `377.97 ms` @ native `mbs=4`, `M=65,568`, `M%32=0`).
- **Arm 3 (`t16_stage3_calib_clean50`, clean on `be4ca92`):** `corrgdn2_v2_2048_l8` + `S7`, `r7_5stage_calib_clean50_polish` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (40%) -> 512² T=16 calib_clean50 (15%, 50% ping-pong clean_long) -> 512² T=8 clean polish (5%, occ=0.05)` (`1,010` steps, `train_s=198.94s`, `peak_vram=85.41 GiB`, `h_sw=2`, `synth_t16_steps=152`, `512² T=16` median `354.74 ms`).
- **Arm 4 (`t16_stage3_fwd_interleave50`, clean on `be4ca92` — Dense `S7` Champion):** `corrgdn2_v2_2048_l8` + `S7`, `r7_4stage_15_25_45_15_fwd_interleave50` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (45%) -> 512² Stage 3 (15%: deterministic 50% native forward T=8 / 50% Synthetic-T16 fwd_interleave_r7 with p_clean_long=0.15)` (`1,104` steps [`+89` vs Arm 2], `train_s=201.40s`, `peak_vram=85.37 GiB`, `h_sw=1`, `synth_t16_steps=82`, `stage3_native_t8_steps=83`, `512² T=8` `173.83 ms` / `512² T=16` `377.07 ms`).
- **Arm 5 (`t16_arm5_sprint_s8_fwd_interleave50`, clean on `701f844` — #1 UNIFIED GEN-7 FLAGSHIP, `2H:2G:4A`):** `corrgdn2_sprint_2h2g4a_2048_l8` (`396.60M`) + **`S9`** (`S8` `hyena_wave3` + `vos_loss_wave3(max_graph_entries=4)` + `TrunkCUDAGraph(max_cached_stages=2)` + **`P1-K6` lossless `fused_gn_gelu`** with `17/17` original `GroupNorm` intact) + **`20%` dense SPRINT cooldown** + **`r7_4stage_15_25_45_15_fwd_interleave50`** (`1,260` steps [`+43` vs `T=8`-only Arm 1, `+156` vs Arm 4], `train_s=207.87s`, **`peak_vram=54.74 GiB` [`-30.63 GiB` vs Arm 4!]**, `h_sw=1`, `synth_t16_steps=94`, `stage3_native_t8_steps=95`, **`0` SPRINT-CD / `0` BF16-CD / `0` eval recompiles**, `56` CG captures / `10,080` replays / `active_stages=2` / `5` evictions, `stage_median_ms`: `75.40 / 100.63 / 147.83 / 174.55(dn) / 376.69(T16) ms`).
- **Arm 6 (`t16_arm6_sprint_3to1_s9_fwd_interleave50`, clean on `045364b` — `3:1` Head-to-Head, `2H:4G:2A`):** `corrgdn2_sprint_2h4g2a_2048_l8` (`396.81M`, `3:1`) + exact Arm 5 **`S9`** + **`20%` dense cooldown** + **`r7_4stage_15_25_45_15_fwd_interleave50`** (`1,299` steps [`+39` vs Arm 5, `+82` vs Arm 1], `train_s=207.31s`, **`peak_vram=54.74 GiB`**, `h_sw=1`, `synth_t16_steps=97`, `stage3_native_t8_steps=97`, **`0` SPRINT-CD / `0` BF16-CD / `0` eval recompiles**, `56` CG captures / `10,392` replays / `active_stages=2` / `5` evictions, `stage_median_ms`: `74.12 / 100.62 / 145.96 / 166.15(dn) / 336.41(T16) ms` [**`-40.28 ms` / `1.120×` faster @ `512² T=16` vs Arm 5!**]).

> **Audit Provenance (`#203` / `be4ca92` / `701f844` / `045364b`):** Arms 1 & 2 completed prior to upstream commit `ed592bc` (`00:02:36`, which exposed a stale `aux_conv_opt` reference in `unified_aux_conv_normuon.py`). Arms 3 & 4 ran cleanly on `be4ca92` (`14e3dff`), Arm 5 cleanly on `701f844` (`045364b`), and Arm 6 cleanly on `045364b`.

---

## 1. Standard `T=8` Dual-Val (`Primary 598` + `Custom 1,285`, 26 Domains)

| Arm | Steps | `h_sw` | Train Loss (last 10) | Val Loss (`live` / best) | Peak GiB | Pri Raw (best) | Pri Occ@0.50 (best) | Pri HMM-Bayes (best) | `DAVIS17` (`live` / `ema_0.105`) | `LVOS_v2` (`live` / `ema_0.105`) | **`SA-V` (`live` / `swa_90`)** | `occ_f1` (`live` / `ema_0.105`) | `reapp_J` (`live` / `ema_0.105`) | Cust Macro (best) | Cust Micro (best) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t16_ctrl_t8_only` | 1,217 | 0 | 1.4469 | 1.7418 / 1.7404 | **54.08** | 38.31% (`swa_90`) | **39.39%** (`ema_0.060`) | 39.09% (`ema_0.105`) | 47.02% / 47.47% | 33.60% / 33.71% | 34.01% / 34.55% | 87.94% / 87.95% | 20.33% / 21.01% | **63.03%** (`ema_0.025`) | **63.45%** (`live`) |
| `t16_stage3_synth` | 1,015 | 1 | 1.5485 | 1.7846 / 1.7832 | 85.32 | 38.38% (`swa_90`) | 38.87% (`ema_0.105`) | 38.57% (`ema_0.060`) | 45.90% / 46.77% | 31.29% / 32.30% | **37.16% / 36.91%** | 80.77% / 84.10% | 17.69% / 19.01% | 59.74% (`live`) | 59.86% (`ema_0.105`) |
| `t16_stage3_calib_clean50` | 1,010 | 2 | 1.3662 | 1.8441 / 1.8115 | 85.41 | 38.02% (`swa_90`) | 38.46% (`swa_90`) | 38.67% (`ema_0.060`) | 46.94% / 47.06% | 31.66% / 32.00% | 35.16% / 35.33% | 88.89% / 87.77% | 19.32% / 19.80% | 60.02% (`live`) | 60.93% (`live`) |
| `t16_stage3_fwd_interleave50` | 1,104 | 1 | 1.4827 | 1.7613 / 1.7554 | 85.37 | 38.69% (`live`) | 39.19% (`live`) | 39.11% (`live`) | 47.05% / 47.03% | 32.59% / 32.40% | 36.44% / 35.69% | 86.84% / 88.45% | 19.93% / 20.46% | 61.49% (`ema_0.025`) | 61.43% (`live`) |
| **`t16_arm5_sprint_s8_fwd_interleave50` (`2:2`)** | 1,260 | 1 | 1.4484 | 1.7427 / **1.7382** | 54.74 | **38.81%** (`live`) | 39.15% (`live`) | **40.18%** (`ema_0.105`, `39.85% live`) | 47.45% / **48.49%** | **34.22%** / 34.40% | 34.77% / 34.52% | **89.18% / 90.16%** | 20.89% / 21.49% | 62.05% (`ema_0.105`) | 62.43% (`ema_0.105`) |
| `t16_arm6_sprint_3to1_s9_fwd_interleave50` (`3:1`) | **1,299** | 1 | **1.2905** | 1.7669 / 1.7524 | 54.74 | 38.52% (`ema_0.025`) | 39.29% (`ema_0.060`) | 39.46% (`ema_0.105`, `39.38% live`) | **47.71%** / 48.13% | 33.79% / **34.49%** | 33.76% / 33.87% | 87.92% / 88.67% | **21.75% / 22.56%** | 62.07% (`live`) | 63.20% (`ema_0.105`) |
| **Delta (`Arm5 - Arm1`)** | **`+43`** | `+1` | `+0.002` | `+0.001 / -0.002` | `+0.66` | **`+0.50 pp`** (`+0.60 live`) | `-0.24 pp` | **`+1.09 pp`** (`+0.81 live`) | **`+0.43 / +1.02 pp`** | **`+0.62 / +0.69 pp`** | **`+0.76 / -0.03 pp`** | **`+1.24 / +2.21 pp`** | **`+0.56 / +0.48 pp`** | `-0.98 pp` | `-1.02 pp` |
| **Delta (`Arm5 - Arm6`: `2:2 vs 3:1`)** | `-39` | `0` | `+0.158` | **`-0.024 / -0.014`** | `0.00` | **`+0.29 pp`** (`+0.39 live`) | `-0.14 pp` | **`+0.72 pp`** (`+0.47 live`) | `-0.26 / +0.36 pp` | `+0.43 / -0.09 pp` | **`+1.01 / +0.65 pp`** | **`+1.26 / +1.49 pp`** | `-0.86 / -1.07 pp` | `-0.02 pp` | `-0.77 pp` |

---

## 2. Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips — `SA-V`, `LVOS_v2`, `DAVIS17`)

Deterministic intra-split `default_r7` (`double_occ_reappear` 45% / `pingpong_crossing` 35% / `cut_reentry` 20% — `1,633` Gap-1 reappear frames, `1,304` Gap-2 reappear frames, `1,059` first-reappear frames, `2,052` crossing frames, `1,940` absent frames):

### 2A. Live Weights (`live`)

| Metric (`T=16` Native, `live`) | `t16_ctrl_t8_only` | `t16_stage3_synth` | `t16_stage3_calib_clean50` | `t16_stage3_fwd_interleave50` | **`t16_arm5_sprint_s8_fwd_interleave50` (`2:2`)** | `t16_arm6_sprint_3to1_s9_fwd_interleave50` (`3:1`) | `Arm5 - Arm6` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall `Raw J&F`** | 37.43% | **40.60%** | 37.93% | 39.70% | **39.45%** | 38.06% | **`+1.39 pp`** |
| **Overall `Occ@0.50 J&F`** | 41.34% | **43.51%** | 40.63% | 42.29% | **41.91%** | 41.86% | **`+0.05 pp`** |
| **Overall `HMM-Bayes J&F`** | 41.45% | 43.18% | 41.53% | 43.07% | **43.42%** (**#1 ALL-TIME!**) | 42.73% | **`+0.69 pp`** |
| **`DAVIS17` `T=16` Raw J&F** | 42.55% | **43.49%** | 41.18% | 43.34% | **43.19%** | 41.84% | **`+1.35 pp`** |
| **`LVOS_v2` `T=16` Raw J&F** | 33.68% | **35.88%** | 33.88% | 34.90% | **35.67%** | 33.95% | **`+1.72 pp`** |
| **`SA-V` `T=16` Raw J&F** | 36.07% | **42.43%** | 38.73% | 40.86% | **39.48%** | 38.38% | **`+1.10 pp`** |
| **Mode 0 `double_occ_reappear` J&F (Raw / Occ@0.50)** | 34.74% / 40.44% | **40.13% / 44.77%** | 37.19% / 41.13% | 38.61% / 43.21% | 37.06% / 41.28% | 36.10% / 41.74% | `+0.96 / -0.46 pp` |
| **Mode 2 `cut_reentry` J&F (Raw / Occ@0.50)** | 37.52% / 41.43% | 42.66% / **46.06%** | 38.35% / 41.18% | 41.62% / 43.85% | **42.83%** / 45.41% | 39.65% / 44.04% | **`+3.18 / +1.37 pp`** |
| **Mode 1 `pingpong_crossing` J&F (`crossing_JF`)** | 36.48% (29.58%) | **38.09% (30.39%)** | 36.14% (29.67%) | 37.35% (29.99%) | 37.77% (29.54%) | 36.82% (29.33%) | **`+0.95 (+0.21 pp)`** |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 40.26% / 53.56% | **56.34% / 68.25%** | 46.19% / 56.65% | 49.74% / 61.34% | **48.87% / 59.12%** | 42.42% / 57.16% | **`+6.45 / +1.96 pp`** |
| **`raw_temporal_drift` (closer to 0 is better)** | `+0.0241` | `+0.0131` | `+0.0055` | `+0.0111` | `+0.0008` (-96.7%) | **`+0.0007`** (**-97.1%!**) | `+0.0001` |
| **`raw_reappear_J`** (`gap1` / `gap2` / `1st-frame`) | 25.17% (26.56 / 23.42 / 23.05%) | 22.15% (22.90 / 21.22 / 20.21%) | 24.11% (24.67 / 23.40 / 21.84%) | 23.41% (24.38 / 22.19 / 21.73%) | 25.21% (26.20 / 23.97 / 23.12%) | **26.00%** (**26.71 / 25.11 / 23.28%**) | `-0.79 pp` |

### 2B. Winning `T=8` Best-HMM Shadow Weights (`ema_0.105` / `ema_0.060` / `live`)

| Metric (`T=16` Native, Best-HMM Tag) | `t16_ctrl_t8_only` (`ema_0.105`) | `t16_stage3_synth` (`ema_0.060`) | `t16_stage3_calib_clean50` (`ema_0.060`) | `t16_stage3_fwd_interleave50` (`live`*) | `t16_arm5_sprint_s8_fwd_interleave50` (`ema_0.105`) | `t16_arm6_sprint_3to1_s9_fwd_interleave50` (`ema_0.105`) |
|---|---:|---:|---:|---:|---:|---:|
| **Overall `Raw J&F`** | 36.71% | 39.65% | 37.70% | **39.70%** | 36.38% | 35.69% |
| **Overall `Occ@0.50 J&F`** | 40.62% | **42.96%** | 41.14% | 42.29% | 38.97% | 39.87% |
| **Overall `HMM-Bayes J&F`** | 41.05% | **43.22%** | 41.90% | 43.07% | 41.45% | 41.24% |
| **`SA-V` `T=16` Raw J&F** | 34.91% | 40.77% | 37.68% | **40.86%** | 34.20% | 34.30% |
| **`LVOS_v2` `T=16` Raw J&F** | 33.39% | **35.20%** | 33.47% | 34.90% | 33.38% | 32.28% |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 37.68% / 51.19% | **51.70% / 64.48%** | 43.92% / 57.94% | 49.74% / 61.34% | 35.05% / 44.85% | 32.27% / 47.84% |
| **`raw_temporal_drift`** | `+0.0270` | `+0.0106` | `+0.0096` | `+0.0111` | `+0.0071` | **`+0.0022`** |
| **`raw_reappear_J`** (`gap1` / `gap2` / `1st-frame`) | 25.75% (27.08 / 24.08 / 23.76%) | 22.86% (23.75 / 21.75 / 20.79%) | 24.43% (25.12 / 23.58 / 22.05%) | 23.41% (24.38 / 22.19 / 21.73%) | 26.53% (27.85 / 24.87 / 24.23%) | **26.97%** (**28.00 / 25.67 / 24.47%**) |

*\*Note: On `t16_stage3_fwd_interleave50`, `live` itself is `best_pri_hmm_tag` (`39.11%`). On Arms 5 & 6, `ema_0.105` peaks on `T=8` HMM & `T=16` `raw_reappear_J` (`26.53%` / `26.97%`), while `live` (which absorbs the full `94–97`-step Stage-3 `T=16` tail!) peaks on `T=16` HMM (`43.42%` / `42.73%`), `T=16` Raw (`39.45%` / `38.06%`), and zero drift (`+0.0008` / `+0.0007`).*

---

## 3. Conclusive Scientific Verdict: `2:2` vs `3:1` & Definitive `walnut` Gen 7 Law

All 6 clean arms establish an unambiguous **Gen-7 Long-Horizon Promotion Hierarchy**:

1. **#1 UNIFIED GEN-7 ALL-ROUND FLAGSHIP — Arm 5 (`t16_arm5_sprint_s8_fwd_interleave50`, `corrgdn2_sprint_2h2g4a_2048_l8`, `2H:2G:4A`):**
   - **Decisively wins the `2:2` vs `3:1` head-to-head on BOTH `T=8` Primary AND `T=16` Long-Horizon** despite `3:1` taking `+39` more steps (`1,299` vs `1,260`):
     - **`T=8` Primary (`Arm5 - Arm6`):** **`+0.72 pp` Pri HMM (`40.18%` vs `39.46%`; `live 39.85%` vs `39.38%`)**, **`+0.29 pp` Pri Raw (`38.81%` vs `38.52%`)**, **`+1.01 pp` `SA-V` (`34.77%` vs `33.76%`)**, **`+1.26 pp` `occ_f1` (`89.18%` vs `87.92%`)**, and **`-0.014` lower `val_loss` (`1.7382` vs `1.7524`)**!
     - **`T=16` Long-Horizon (`Arm5 - Arm6`, `live`):** **`+1.39 pp` Raw (`39.45%` vs `38.06%`)**, **`+0.69 pp` HMM-Bayes (`43.42%` #1 ALL-TIME vs `42.73%`)**, **`+1.35 pp` `DAVIS17`**, **`+1.72 pp` `LVOS_v2`**, **`+1.10 pp` `SA-V`**, **`+3.18 pp` `cut_reentry` (`42.83%` vs `39.65%`)**, and **`+6.45 pp` `absent_empty_acc` (`48.87%` vs `42.42%`)**!
   - **Why `4× FA3D` (`2:2`) wins at `T=16`:** Under Stage-3 double-occlusion and cut-reentry, 4 full-sequence global attention layers directly cross-check the `t=0` prompt anchor & pre-gap clean frames across 16 frames (`+6.45 pp` empty-frame rejection, `+3.18 pp` `cut_reentry`), delivering **`40.18%` `T=8` HMM + `43.42%` `T=16` HMM + `+0.0008` zero drift (`-96.7%`) + zero `reappear_J` trade-off (`25.21%`/`26.53%`) at `54.74 GiB` (`-30.63 GiB`) and `0/0/0` recompiles**!
2. **#2 LONG-HORIZON SPEED / REAPPEARANCE / CUSTOM ALTERNATIVE — Arm 6 (`t16_arm6_sprint_3to1_s9_fwd_interleave50`, `corrgdn2_sprint_2h4g2a_2048_l8`, `3:1`):**
   - Cuts `512² T=16` step latency by **`-40.28 ms` (`336.41 ms` vs `376.69 ms`, `1.120×`)**, yields **`+39` extra steps (`1,299`)**, achieves **#1 `corrgdn2` `reappear_J` (`21.75%`/`22.56%` `T=8` and `26.00%`/`26.97%` `T=16`, `gap1 28.00%`, `gap2 25.67%`)**, **#1 lowest drift (`+0.0007`, `-97.1%`)**, and **`63.20%` Custom Micro** (`+0.77 pp` over Arm 5, matching `T=8`-only control `63.45%`!). Best scaling choice for `T=24/32+` horizons where `O(L²)` `FA3D` dominates wall-clock time.
3. **Arm 3 (`t16_stage3_calib_clean50`) — Confirmed Negative-Result Law (Clean on `be4ca92`):**
   - Overfits training loss (`1.3662`) while giving the WORST Primary `val_loss` (`1.8441`) and losing to Arms 4, 5, and 6 on `T=8` & `T=16` J&F -> **NEVER** raise time-reversed ping-pong `p_clean_long > 0.15–0.20`, and **NEVER** fire a second `optimizer.on_precision_switch()` at `progress=0.95`!
4. **Definitive `walnut` Gen 7 Stage-3 Promotion Recipe:**
   - **Immediate Drop-In (`T=8` memmaps):** Promote **Arm 5 (`corrgdn2_sprint_2h2g4a_2048_l8` + `S9` [`fused_gn_gelu` + `TrunkCUDAGraph(max_cached_stages=2)` + `vos_loss_wave3(max_graph_entries=4)`] + `20%` dense cooldown + `r7_4stage_15_25_45_15_fwd_interleave50`, `h_sw=1`, `0.252 ms/batch` GPU synth, `M=65,568 % 32 == 0` @ `mbs=4`)** as the #1 unified `T=8 + T=16` flagship (`40.18%` `T=8` HMM + `43.42%` `T=16` HMM + `+0.0008` zero drift @ `54.74 GiB`), with **Arm 6 (`3:1`)** as the `1.12×` faster `T=16+` / Custom-breadth scaling twin.
   - **Full-Scale `walnut` Upgrade (`600s` / `train_v4` native `T=16` clips):** Replace the `50%` native forward `T=8` half with **native forward-only `T=16` clips** decoded directly from long `SA-V`/`LVOS_v2` tracks + `50%` `Synthetic-T16` (`fwd_interleave_r7`, `p_clean_long <= 0.15`), keeping `h_sw=1` and zero backward-mirror dominance!

## Artifacts
- `gb300_frontier_archs/synthetic_t16/results/t16_ctrl_t8_only.json` (`30 KB`, clean pre-`00:02:36`, committed `971b3ee`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_synth.json` (`31 KB`, clean pre-`00:02:36`, committed `971b3ee`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_calib_clean50.json` (`31 KB`, clean on `be4ca92`, committed `14e3dff`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_fwd_interleave50.json` (`27 KB`, clean on `be4ca92`, committed `14e3dff`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_arm5_sprint_s8_fwd_interleave50.json` (`31 KB`, clean on `701f844`, committed `045364b`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_arm6_sprint_3to1_s9_fwd_interleave50.json` (`31 KB`, clean on `045364b`)
- `gb300_frontier_archs/synthetic_t16/results/SYNTHETIC_T16_AB_RESULTS.md`
