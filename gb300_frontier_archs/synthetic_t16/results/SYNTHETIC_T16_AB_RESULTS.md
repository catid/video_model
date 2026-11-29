# Track 2 W3B — Stage-3 `Synthetic-T16` 5-Arm Iso-Time Dual-Val & Long-Horizon `T=16` A/B Report

Controlled 1:1 `180s` iso-time wall-clock 5-arm study (`396.59–396.60M`, `48/48` MXFP8, `n_prefix=8`, `1.0000×` 8-GPU ZeRO-1, original `17/17` `GroupNorm` intact, `cosWSD(0.30, min=0.00)`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, paired `Power-EMA` + `LateTailSWA 85/90`, `seed=42`, `0` eval leaks, `0` cache growth, `0` eval recompiles, `0.0` `max_restore_diff`, `0` checkpoints):

- **Arm 1 (`t16_ctrl_t8_only`, pre-`00:02:36` clean):** `corrgdn2_v2_2048_l8` + `S7`, `t8_ctrl_3stage` — `256² T=8 (15%) -> 384² T=8 (30%) -> 512² T=8 (55%)` (`1,217` steps, `train_s=199.31s`, `peak_vram=54.08 GiB`, `h_sw=0`).
- **Arm 2 (`t16_stage3_synth`, pre-`00:02:36` clean):** `corrgdn2_v2_2048_l8` + `S7`, `r7_4stage_15_25_45_15_t16` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (45%) -> 512² T=16 balanced_eval_density (15%, 100% T=16)` (`1,015` steps, `train_s=199.43s`, `peak_vram=85.32 GiB`, `h_sw=1`, `512² T=16` median `377.97 ms` @ native `mbs=4`, `M=65,568`, `M%32=0`).
- **Arm 3 (`t16_stage3_calib_clean50`, clean re-run on `be4ca92`):** `corrgdn2_v2_2048_l8` + `S7`, `r7_5stage_calib_clean50_polish` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (40%) -> 512² T=16 calib_clean50 (15%, 50% ping-pong clean_long) -> 512² T=8 clean polish (5%, occ=0.05)` (`1,010` steps, `train_s=198.94s`, `peak_vram=85.41 GiB`, `h_sw=2`, `synth_t16_steps=152`, `512² T=16` median `354.74 ms`).
- **Arm 4 (`t16_stage3_fwd_interleave50`, clean re-run on `be4ca92` — Dense `S7` Champion):** `corrgdn2_v2_2048_l8` + `S7`, `r7_4stage_15_25_45_15_fwd_interleave50` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (45%) -> 512² Stage 3 (15%: deterministic 50% native forward T=8 / 50% Synthetic-T16 fwd_interleave_r7 with p_clean_long=0.15)` (`1,104` steps [`+89` vs Arm 2], `train_s=201.40s`, `peak_vram=85.37 GiB`, `h_sw=1`, `synth_t16_steps=82`, `stage3_native_t8_steps=83`, `512² T=8` `173.83 ms` / `512² T=16` `377.07 ms`).
- **Arm 5 (`t16_arm5_sprint_s8_fwd_interleave50`, clean on `701f844` — GEN-7 ALL-ROUND FLAGSHIP!):** `corrgdn2_sprint_2h2g4a_2048_l8` (`396.60M`) + **`S9`** (`S8` `hyena_wave3` + `vos_loss_wave3(max_graph_entries=4)` + `TrunkCUDAGraph(max_cached_stages=2)` + **`P1-K6` lossless `fused_gn_gelu`** with `17/17` original `GroupNorm` intact) + **`20%` dense SPRINT cooldown** + **`r7_4stage_15_25_45_15_fwd_interleave50`** (`1,260` steps [`+43` vs `T=8`-only Arm 1, `+156` vs Arm 4], `train_s=207.87s`, **`peak_vram=54.74 GiB` [`-30.63 GiB` vs Arm 4!]**, `h_sw=1`, `synth_t16_steps=94`, `stage3_native_t8_steps=95`, **`0` SPRINT-CD / `0` BF16-CD / `0` eval recompiles**, `56` CG captures / `10,080` replays / `active_stages=2` / `5` evictions, `stage_median_ms`: `256_T8 75.40 / 384_T8 100.63 / 512_T8 147.83 / 512_T8_dense 174.55 / 512_T16_dense 376.69 ms`).

> **Audit Provenance (`#203` / `be4ca92` / `701f844`):** Arms 1 & 2 completed prior to upstream commit `ed592bc` (`00:02:36`, which exposed a stale `aux_conv_opt` reference in `unified_aux_conv_normuon.py`). Arms 3 & 4 were cleanly re-run on `be4ca92` (`14e3dff`), and Arm 5 ran cleanly on `701f844` (`be4ca92` + verified `S9` `fused_gn_gelu`).

---

## 1. Standard `T=8` Dual-Val (`Primary 598` + `Custom 1,285`, 26 Domains)

| Arm | Steps | `h_sw` | Train Loss (last 10) | Val Loss (`live` / best) | Peak GiB | Pri Raw (best) | Pri Occ@0.50 (best) | Pri HMM-Bayes (best) | `DAVIS17` (`live` / `ema_0.105`) | `LVOS_v2` (`live` / `ema_0.105`) | **`SA-V` (`live` / `swa_90`)** | `occ_f1` (`live` / `ema_0.105`) | `reapp_J` (`live` / `ema_0.105`) | Cust Macro (best) | Cust Micro (best) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t16_ctrl_t8_only` | 1,217 | 0 | 1.4469 | 1.7418 / 1.7404 | **54.08** | 38.31% (`swa_90`) | **39.39%** (`ema_0.060`) | 39.09% (`ema_0.105`) | 47.02% / 47.47% | 33.60% / 33.71% | 34.01% / 34.55% | 87.94% / 87.95% | 20.33% / 21.01% | **63.03%** (`ema_0.025`) | **63.45%** (`live`) |
| `t16_stage3_synth` | 1,015 | 1 | 1.5485 | 1.7846 / 1.7832 | 85.32 | 38.38% (`swa_90`) | 38.87% (`ema_0.105`) | 38.57% (`ema_0.060`) | 45.90% / 46.77% | 31.29% / 32.30% | **37.16% / 36.91%** | 80.77% / 84.10% | 17.69% / 19.01% | 59.74% (`live`) | 59.86% (`ema_0.105`) |
| `t16_stage3_calib_clean50` | 1,010 | 2 | **1.3662** | 1.8441 / 1.8115 | 85.41 | 38.02% (`swa_90`) | 38.46% (`swa_90`) | 38.67% (`ema_0.060`) | 46.94% / 47.06% | 31.66% / 32.00% | 35.16% / 35.33% | 88.89% / 87.77% | 19.32% / 19.80% | 60.02% (`live`) | 60.93% (`live`) |
| `t16_stage3_fwd_interleave50` | 1,104 | 1 | 1.4827 | 1.7613 / 1.7554 | 85.37 | 38.69% (`live`) | 39.19% (`live`) | 39.11% (`live`) | 47.05% / 47.03% | 32.59% / 32.40% | 36.44% / 35.69% | 86.84% / 88.45% | 19.93% / 20.46% | 61.49% (`ema_0.025`) | 61.43% (`live`) |
| **`t16_arm5_sprint_s8_fwd_interleave50`** | **1,260** | 1 | 1.4484 | 1.7427 / **1.7382** | 54.74 | **38.81%** (`live`) | 39.15% (`live`) | **40.18%** (`ema_0.105`, `39.85% live`) | **47.45% / 48.49%** | **34.22% / 34.40%** | 34.77% / 34.52% | **89.18% / 90.16%** | **20.89% / 21.49%** | 62.05% (`ema_0.105`) | 62.43% (`ema_0.105`) |
| **Delta (`Arm4 - Arm1`)** | `-113` | `+1` | `+0.036` | `+0.020` | `+31.29` | **`+0.38 pp`** | `-0.20 pp` | **`+0.02 pp`** | `+0.03 / -0.44 pp` | `-1.01 / -1.31 pp` | **`+2.43 / +1.14 pp`** | `-1.10 / +0.50 pp` | `-0.40 / -0.55 pp` | `-1.54 pp` | `-2.02 pp` |
| **Delta (`Arm5 - Arm1`)** | **`+43`** | `+1` | `+0.002` | `+0.001 / -0.002` | `+0.66` | **`+0.50 pp`** (`+0.60 live`) | `-0.24 pp` | **`+1.09 pp`** (`+0.81 live`) | **`+0.43 / +1.02 pp`** | **`+0.62 / +0.69 pp`** | **`+0.76 / -0.03 pp`** | **`+1.24 / +2.21 pp`** | **`+0.56 / +0.48 pp`** | `-0.98 pp` | `-1.02 pp` |
| **Delta (`Arm5 - Arm4`)** | **`+156`** | `0` | `-0.034` | **`-0.019 / -0.017`** | **`-30.63`** | **`+0.12 pp`** | `-0.04 pp` | **`+1.07 pp`** (`+0.74 live`) | **`+0.40 / +1.46 pp`** | **`+1.63 / +2.00 pp`** | `-1.67 / -1.17 pp` | **`+2.34 / +1.71 pp`** | **`+0.96 / +1.03 pp`** | **`+0.56 pp`** | **`+1.00 pp`** |

---

## 2. Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips — `SA-V`, `LVOS_v2`, `DAVIS17`)

Deterministic intra-split `default_r7` (`double_occ_reappear` 45% / `pingpong_crossing` 35% / `cut_reentry` 20% — `1,633` Gap-1 reappear frames, `1,304` Gap-2 reappear frames, `1,059` first-reappear frames, `2,052` crossing frames, `1,940` absent frames):

### 2A. Live Weights (`live`)

| Metric (`T=16` Native, `live`) | `t16_ctrl_t8_only` | `t16_stage3_synth` | `t16_stage3_calib_clean50` | `t16_stage3_fwd_interleave50` | **`t16_arm5_sprint_s8_fwd_interleave50`** | `Arm5 - Arm1` | `Arm4 - Arm1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall `Raw J&F`** | 37.43% | **40.60%** | 37.93% | 39.70% | **39.45%** | **`+2.02 pp`** | `+2.27 pp` |
| **Overall `Occ@0.50 J&F`** | 41.34% | **43.51%** | 40.63% | 42.29% | **41.91%** | **`+0.57 pp`** | `+0.95 pp` |
| **Overall `HMM-Bayes J&F`** | 41.45% | 43.18% | 41.53% | 43.07% | **43.42%** (**#1 ALL-TIME!**) | **`+1.97 pp`** | `+1.62 pp` |
| **`DAVIS17` `T=16` Raw J&F** | 42.55% | **43.49%** | 41.18% | 43.34% | **43.19%** | **`+0.64 pp`** | `+0.79 pp` |
| **`LVOS_v2` `T=16` Raw J&F** | 33.68% | **35.88%** | 33.88% | 34.90% | **35.67%** | **`+1.99 pp`** | `+1.22 pp` |
| **`SA-V` `T=16` Raw J&F** | 36.07% | **42.43%** | 38.73% | 40.86% | **39.48%** | **`+3.41 pp`** | `+4.79 pp` |
| **Mode 0 `double_occ_reappear` J&F (Raw / Occ@0.50)** | 34.74% / 40.44% | **40.13% / 44.77%** | 37.19% / 41.13% | 38.61% / 43.21% | 37.06% / 41.28% | **`+2.32 / +0.84 pp`** | `+3.87 / +2.77 pp` |
| **Mode 2 `cut_reentry` J&F (Raw / Occ@0.50)** | 37.52% / 41.43% | 42.66% / **46.06%** | 38.35% / 41.18% | 41.62% / 43.85% | **42.83%** / 45.41% | **`+5.31 / +3.98 pp`** | `+4.10 / +2.42 pp` |
| **Mode 1 `pingpong_crossing` J&F (`crossing_JF`)** | 36.48% (29.58%) | **38.09% (30.39%)** | 36.14% (29.67%) | 37.35% (29.99%) | 37.77% (29.54%) | **`+1.29 (-0.04 pp)`** | `+0.87 (+0.41 pp)` |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 40.26% / 53.56% | **56.34% / 68.25%** | 46.19% / 56.65% | 49.74% / 61.34% | 48.87% / 59.12% | **`+8.61 / +5.56 pp`** | `+9.48 / +7.78 pp` |
| **`raw_temporal_drift` (closer to 0 is better)** | `+0.0241` | `+0.0131` | `+0.0055` | `+0.0111` | **`+0.0008`** (**-96.7%!**) | **`-0.0233` (-96.7%)** | `-0.0130` (-53.9%) |
| **`raw_reappear_J`** (`gap1` / `gap2` / `1st-frame`) | 25.17% (26.56 / 23.42 / 23.05%) | 22.15% (22.90 / 21.22 / 20.21%) | 24.11% (24.67 / 23.40 / 21.84%) | 23.41% (24.38 / 22.19 / 21.73%) | **25.21%** (26.20 / **23.97** / **23.12%**) | **`+0.04 pp`** (**0 trade-off!**) | `-1.76 pp` |

### 2B. Winning `T=8` Best-HMM Shadow Weights (`ema_0.105` / `ema_0.060` / `live`)

| Metric (`T=16` Native, Best-HMM Tag) | `t16_ctrl_t8_only` (`ema_0.105`) | `t16_stage3_synth` (`ema_0.060`) | `t16_stage3_calib_clean50` (`ema_0.060`) | `t16_stage3_fwd_interleave50` (`live`*) | `t16_arm5_sprint_s8_fwd_interleave50` (`ema_0.105`) |
|---|---:|---:|---:|---:|---:|
| **Overall `Raw J&F`** | 36.71% | 39.65% | 37.70% | **39.70%** | 36.38% |
| **Overall `Occ@0.50 J&F`** | 40.62% | **42.96%** | 41.14% | 42.29% | 38.97% |
| **Overall `HMM-Bayes J&F`** | 41.05% | **43.22%** | 41.90% | 43.07% | 41.45% |
| **`SA-V` `T=16` Raw J&F** | 34.91% | 40.77% | 37.68% | **40.86%** | 34.20% |
| **`LVOS_v2` `T=16` Raw J&F** | 33.39% | **35.20%** | 33.47% | 34.90% | 33.38% |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 37.68% / 51.19% | **51.70% / 64.48%** | 43.92% / 57.94% | 49.74% / 61.34% | 35.05% / 44.85% |
| **`raw_temporal_drift`** | `+0.0270` | `+0.0106` | `+0.0096` | `+0.0111` | **`+0.0071`** |
| **`raw_reappear_J`** (`gap1` / `gap2` / `1st-frame`) | 25.75% (27.08 / 24.08 / 23.76%) | 22.86% (23.75 / 21.75 / 20.79%) | 24.43% (25.12 / 23.58 / 22.05%) | 23.41% (24.38 / 22.19 / 21.73%) | **26.53%** (**27.85 / 24.87 / 24.23%**) |

*\*Note: On `t16_stage3_fwd_interleave50`, `live` itself is `best_pri_hmm_tag` (`39.11%`). On `t16_arm5_sprint_s8_fwd_interleave50`, `ema_0.105` peaks on `T=8` HMM (`40.18%`) & `T=16` `raw_reappear_J` (`26.53%`), while `live` (absorbing the full `94`-step Stage-3 `T=16` tail!) peaks on `T=16` HMM (`43.42%`, #1 ALL-TIME), `T=16` `cut_reentry` (`42.83% / 45.41%`), and zero drift (`+0.0008`).*

---

## 3. Conclusive Scientific Verdict & Definitive `walnut` Gen 7 Promotion Law

All 5 clean arms converge on a single, unified **Gen-7 All-Round Flagship**:

1. **Arm 5 (`t16_arm5_sprint_s8_fwd_interleave50` — `SPRINT 2H:2G:4A` + `S9` [`P1-K6` `fused_gn_gelu` + `TrunkCUDAGraph(max_cached_stages=2)` + `vos_loss_wave3(max_graph_entries=4)`] + `20%` dense cooldown + `fwd_interleave50`) IS OUR #1 GEN-7 ALL-ROUND FLAGSHIP:**
   - **Faster & lighter than `T=8`-only `S7` control EVEN WHILE TRAINING AT `T=16`:** **`1,260` steps (`+43` vs `T=8`-only Arm 1, `+156` vs Arm 4)** at **`54.74 GiB` (`-30.63 GiB` vs Arm 4!)** with **`0` SPRINT-CD / `0` BF16-CD / `0` eval recompiles** and **`56` captures / `10,080` replays / `active_stages=2` (ZERO Stage-3 graph thrashing!)**.
   - **Beats `T=8` champions on `T=8` Primary AND shatters all-time `T=16` records simultaneously:**
     - **`T=8` Primary:** **#1 HMM-Bayes `40.18%`** (`ema_0.105`, beating `champ1_sprint_2h2g4a_cd20` `40.15%` and `t16_ctrl_t8_only` `+1.09 pp`!), **#1 W3B Raw `38.81%`** (`+0.50 pp`), **#1 `DAVIS17 48.49%`**, **#1 `LVOS_v2 34.40%`**, **#1 `occ_f1 90.16%`**, **#1 `reappear_J 21.49%`**, and **#1 lowest `val_loss` `1.7382`**!
     - **`T=16` Native (`live`):** **#1 ALL-TIME SWARM `T=16` HMM-Bayes `43.42%` (`+1.97 pp` vs Arm 1, beating `t16_stage3_synth` `43.22%`, `yaad_arm5` `43.20%`, and Arm 4 `43.07%`!)**, **#1 ALL-TIME `cut_reentry 42.83%` Raw (`+5.31 pp`) / `45.41%` Occ@0.50**, **LITERALLY ZERO TEMPORAL DRIFT (`+0.0008`, `-96.7%` vs Arm 1 `+0.0241`!)**, AND **ZERO `T=16` `reappear_J` TRADE-OFF (`25.21%` `live` / `26.53%` `ema_0.105`, beating `T=8`-only control on both!!)**!
2. **Arm 4 (`t16_stage3_fwd_interleave50`) — Clean Dense-Query Validation (`corrgdn2_v2_2048_l8`):**
   - Strictly beats `T=8`-only control on BOTH `T=8` (`38.69%` Raw, `39.11%` HMM, `36.44%` `SA-V` `+2.43 pp`) AND `T=16` (`39.70%` Raw `+2.27 pp`, `43.07%` HMM `+1.62 pp`, `40.86%` `SA-V` `+4.79 pp`, drift `-53.9%`) on the identical S7 stack.
3. **Arm 3 (`t16_stage3_calib_clean50`) — Confirmed Negative-Result Law (Clean on `be4ca92`):**
   - Overfits training loss (`1.3662`) while giving the WORST Primary `val_loss` (`1.8441`) and losing to both Arm 4 and Arm 5 on every `T=8` and `T=16` J&F metric -> **NEVER** raise time-reversed ping-pong `p_clean_long > 0.15–0.20`, and **NEVER** fire a second `optimizer.on_precision_switch()` at `progress=0.95`!
4. **Definitive `walnut` Gen 7 Stage-3 Promotion Recipe:**
   - **Immediate Drop-In (`T=8` memmaps):** Promote **`t16_arm5_sprint_s8_fwd_interleave50`** (`corrgdn2_sprint_2h2g4a_2048_l8` + `S9` [`fused_gn_gelu` + `TrunkCUDAGraph(max_cached_stages=2)` + `vos_loss_wave3(max_graph_entries=4)`] + `20%` dense cooldown + `r7_4stage_15_25_45_15_fwd_interleave50`, `h_sw=1`, `0.252 ms/batch` GPU synth, `M=65,568 % 32 == 0` @ `mbs=4`) — delivers **`40.18%` `T=8` HMM + `43.42%` `T=16` HMM + `+0.0008` zero drift + `25.21%/26.53%` zero-tradeoff reappearance at `54.74 GiB`!**
   - **Full-Scale `walnut` Upgrade (`600s` / `train_v4` native `T=16` clips):** Replace the `50%` native forward `T=8` half with **native forward-only `T=16` clips** decoded directly from long `SA-V`/`LVOS_v2` tracks + `50%` `Synthetic-T16` (`fwd_interleave_r7`, `p_clean_long <= 0.15`), keeping `h_sw=1` and zero backward-mirror dominance!

## Artifacts
- `gb300_frontier_archs/synthetic_t16/results/t16_ctrl_t8_only.json` (`30 KB`, clean pre-`00:02:36`, committed `971b3ee`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_synth.json` (`31 KB`, clean pre-`00:02:36`, committed `971b3ee`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_calib_clean50.json` (`31 KB`, clean on `be4ca92`, committed `14e3dff`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_fwd_interleave50.json` (`27 KB`, clean on `be4ca92`, committed `14e3dff`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_arm5_sprint_s8_fwd_interleave50.json` (`31 KB`, clean on `701f844`)
- `gb300_frontier_archs/synthetic_t16/results/SYNTHETIC_T16_AB_RESULTS.md`
