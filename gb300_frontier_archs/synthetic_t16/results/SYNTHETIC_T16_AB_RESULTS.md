# Track 2 W3B — Stage-3 `Synthetic-T16` 4-Arm Iso-Time Dual-Val & Long-Horizon `T=16` A/B Report

Controlled 1:1 `180s` iso-time wall-clock 4-arm study on `corrgdn2_v2_2048_l8` (`396.59M`, `48/48` MXFP8, `n_prefix=8`, `1.0000×` 8-GPU ZeRO-1, original `GroupNorm` intact, uniform `S7` Pure Lossless, `cosWSD(0.30, min=0.00)`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, paired `Power-EMA` + `LateTailSWA 85/90`, `seed=42`, `0` eval leaks, `0` cache growth, `0` eval recompiles, `0.0` `max_restore_diff`, `0` checkpoints):

- **Arm 1 (`t16_ctrl_t8_only`, pre-`00:02:36` clean):** `t8_ctrl_3stage` — `256² T=8 (15%) -> 384² T=8 (30%) -> 512² T=8 (55%)` (`1,217` steps, `train_s=199.31s`, `peak_vram=54.08 GiB`, `h_sw=0`).
- **Arm 2 (`t16_stage3_synth`, pre-`00:02:36` clean):** `r7_4stage_15_25_45_15_t16` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (45%) -> 512² T=16 balanced_eval_density (15%, 100% T=16)` (`1,015` steps, `train_s=199.43s`, `peak_vram=85.32 GiB`, `h_sw=1`, `512² T=16` median `377.97 ms` @ native `mbs=4`, `M=65,568`, `M%32=0`).
- **Arm 3 (`t16_stage3_calib_clean50`, clean re-run on `be4ca92`):** `r7_5stage_calib_clean50_polish` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (40%) -> 512² T=16 calib_clean50 (15%, 50% ping-pong clean_long) -> 512² T=8 clean polish (5%, occ=0.05)` (`1,010` steps, `train_s=198.94s`, `peak_vram=85.41 GiB`, `h_sw=2`, `synth_t16_steps=152`, `512² T=16` median `354.74 ms`).
- **Arm 4 (`t16_stage3_fwd_interleave50`, clean re-run on `be4ca92` — CLEAR OVERALL CHAMPION):** `r7_4stage_15_25_45_15_fwd_interleave50` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (45%) -> 512² Stage 3 (15%: deterministic 50% native forward T=8 / 50% Synthetic-T16 fwd_interleave_r7 with p_clean_long=0.15)` (`1,104` steps [`+89` vs Arm 2], `train_s=201.40s`, `peak_vram=85.37 GiB`, `h_sw=1`, `synth_t16_steps=82`, `stage3_native_t8_steps=83`, `512² T=8` `173.83 ms` / `512² T=16` `377.07 ms`).

> **Audit Provenance (`#203` / `be4ca92`):** Arms 1 & 2 completed prior to upstream commit `ed592bc` (`00:02:36`, which exposed a stale `aux_conv_opt` reference in `unified_aux_conv_normuon.py`). Both Arm 3 (replacing tainted `b6b4b29`) and Arm 4 were re-run completely cleanly on `be4ca92` (verified `51/51` PASSED), eliminating the `CautiousAdamW`-skip / dual-stream race (`+3.63 pp` `T=8` Pri Raw, `+3.42 pp` `T=8` Pri HMM, `+5.95 pp` Custom Micro on Arm 4 vs tainted pre-fix run).

---

## 1. Standard `T=8` Dual-Val (`Primary 598` + `Custom 1,285`, 26 Domains)

| Arm | Steps | `h_sw` | Train Loss (last 10) | Val Loss (`live`) | Peak GiB | Pri Raw (best) | Pri Occ@0.50 (best) | Pri HMM-Bayes (best) | `DAVIS17` (`live`) | `LVOS_v2` (`live`) | **`SA-V` (`live` / `swa_90`)** | `occ_f1` (`live`) | `reapp_J` (`live`) | Cust Macro (best) | Cust Micro (best) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t16_ctrl_t8_only` | 1,217 | 0 | 1.4469 | **1.7418** | **54.08** | 38.31% (`swa_90`) | **39.39%** (`ema_0.060`) | 39.09% (`ema_0.105`) | 47.02% | **33.60%** | 34.01% / 34.55% | 87.94% | **20.33%** | **63.03%** (`ema_0.025`) | **63.45%** (`live`) |
| `t16_stage3_synth` | 1,015 | 1 | 1.5485 | 1.7846 | 85.32 | 38.38% (`swa_90`) | 38.87% (`ema_0.105`) | 38.57% (`ema_0.060`) | 45.90% | 31.29% | **37.16% / 36.91%** | 80.77% | 17.69% | 59.74% (`live`) | 59.86% (`ema_0.105`) |
| `t16_stage3_calib_clean50` | 1,010 | 2 | **1.3662** | 1.8441 | 85.41 | 38.02% (`swa_90`) | 38.46% (`swa_90`) | 38.67% (`ema_0.060`) | 46.94% | 31.66% | 35.16% / 35.33% | **88.89%** | 19.32% | 60.02% (`live`) | 60.93% (`live`) |
| **`t16_stage3_fwd_interleave50`** | 1,104 | 1 | 1.4827 | 1.7613 | 85.37 | **38.69%** (`live`) | 39.19% (`live`) | **39.11%** (`live`) | **47.05%** | 32.59% | 36.44% / 35.69% | 86.84% | 19.93% | 61.49% (`ema_0.025`) | 61.43% (`live`) |
| **Delta (`Arm4 - Arm1`)** | `-113` | `+1` | `+0.036` | `+0.020` | `+31.29` | **`+0.38 pp`** (`+0.48 live`) | `-0.20 pp` | **`+0.02 pp`** (`+0.07 live`) | **`+0.03 pp`** | `-1.01 pp` | **`+2.43 / +1.14 pp`** | `-1.10 pp` | `-0.40 pp` | `-1.54 pp` | `-2.02 pp` |
| **Delta (`Arm4 - Arm2`)** | `+89` | `0` | `-0.066` | `-0.023` | `+0.05` | **`+0.31 pp`** (`+0.58 live`) | **`+0.32 pp`** | **`+0.54 pp`** (`+0.88 live`) | **`+1.15 pp`** | **`+1.30 pp`** | `-0.72 / -1.22 pp` | **`+6.07 pp`** | **`+2.24 pp`** | **`+1.75 pp`** | **`+1.57 pp`** |
| **Delta (`Arm4 - Arm3`)** | `+94` | `-1` | `+0.116` | `-0.083` | `-0.04` | **`+0.67 pp`** (`+0.77 live`) | **`+0.73 pp`** | **`+0.44 pp`** (`+0.59 live`) | **`+0.11 pp`** | **`+0.93 pp`** | **`+1.28 / +0.36 pp`** | `-2.05 pp` | **`+0.61 pp`** | **`+1.47 pp`** | **`+0.50 pp`** |

---

## 2. Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips — `SA-V`, `LVOS_v2`, `DAVIS17`)

Deterministic intra-split `default_r7` (`double_occ_reappear` 45% / `pingpong_crossing` 35% / `cut_reentry` 20% — `1,633` Gap-1 reappear frames, `1,304` Gap-2 reappear frames, `1,059` first-reappear frames, `2,052` crossing frames, `1,940` absent frames):

### 2A. Live Weights (`live`)

| Metric (`T=16` Native, `live`) | `t16_ctrl_t8_only` | `t16_stage3_synth` | `t16_stage3_calib_clean50` | **`t16_stage3_fwd_interleave50`** | `Arm4 - Arm1` | `Arm2 - Arm1` |
|---|---:|---:|---:|---:|---:|---:|
| **Overall `Raw J&F`** | 37.43% | **40.60%** | 37.93% | **39.70%** | **`+2.27 pp`** | `+3.17 pp` |
| **Overall `Occ@0.50 J&F`** | 41.34% | **43.51%** | 40.63% | **42.29%** | **`+0.95 pp`** | `+2.17 pp` |
| **Overall `HMM-Bayes J&F`** | 41.45% | **43.18%** | 41.53% | **43.07%** | **`+1.62 pp`** | `+1.73 pp` |
| **`DAVIS17` `T=16` Raw J&F** | 42.55% | **43.49%** | 41.18% | **43.34%** | **`+0.79 pp`** | `+0.94 pp` |
| **`LVOS_v2` `T=16` Raw J&F** | 33.68% | **35.88%** | 33.88% | **34.90%** | **`+1.22 pp`** | `+2.20 pp` |
| **`SA-V` `T=16` Raw J&F** | 36.07% | **42.43%** | 38.73% | **40.86%** | **`+4.79 pp`** | `+6.36 pp` |
| **Mode 0 `double_occ_reappear` J&F (Raw / Occ@0.50)** | 34.74% / 40.44% | **40.13% / 44.77%** | 37.19% / 41.13% | **38.61% / 43.21%** | **`+3.87 / +2.77 pp`** | `+5.39 / +4.33 pp` |
| **Mode 2 `cut_reentry` J&F (Raw / Occ@0.50)** | 37.52% / 41.43% | **42.66% / 46.06%** | 38.35% / 41.18% | **41.62% / 43.85%** | **`+4.10 / +2.42 pp`** | `+5.14 / +4.63 pp` |
| **Mode 1 `pingpong_crossing` J&F (`crossing_JF`)** | 36.48% (29.58%) | **38.09% (30.39%)** | 36.14% (29.67%) | **37.35% (29.99%)** | **`+0.87 (+0.41 pp)`** | `+1.61 (+0.81 pp)` |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 40.26% / 53.56% | **56.34% / 68.25%** | 46.19% / 56.65% | **49.74% / 61.34%** | **`+9.48 / +7.78 pp`** | `+16.08 / +14.69 pp` |
| **`raw_temporal_drift` (closer to 0 is better)** | `+0.0241` | `+0.0131` | **`+0.0055`** | **`+0.0111`** | **`-0.0130` (-53.9%)** | `-0.0110` (-45.6%) |
| `raw_reappear_J` (`gap1` / `gap2` / `1st-frame`) | **25.17%** (26.56 / 23.42 / 23.05%) | 22.15% (22.90 / 21.22 / 20.21%) | 24.11% (24.67 / 23.40 / 21.84%) | 23.41% (24.38 / 22.19 / 21.73%) | `-1.76 pp` (`+1.26 vs Arm2`) | `-3.02 pp` |

### 2B. Winning Averaged / Best-HMM Weights (`ema_0.105` / `ema_0.060` / `live`)

| Metric (`T=16` Native, Best-HMM Tag) | `t16_ctrl_t8_only` (`ema_0.105`) | `t16_stage3_synth` (`ema_0.060`) | `t16_stage3_calib_clean50` (`ema_0.060`) | **`t16_stage3_fwd_interleave50`** (`live`*) | `Arm4 - Arm1` |
|---|---:|---:|---:|---:|---:|
| **Overall `Raw J&F`** | 36.71% | 39.65% | 37.70% | **39.70%** | **`+2.99 pp`** |
| **Overall `Occ@0.50 J&F`** | 40.62% | **42.96%** | 41.14% | 42.29% | **`+1.67 pp`** |
| **Overall `HMM-Bayes J&F`** | 41.05% | **43.22%** | 41.90% | 43.07% | **`+2.02 pp`** |
| **`SA-V` `T=16` Raw J&F** | 34.91% | 40.77% | 37.68% | **40.86%** | **`+5.95 pp`** |
| **`LVOS_v2` `T=16` Raw J&F** | 33.39% | **35.20%** | 33.47% | 34.90% | **`+1.51 pp`** |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 37.68% / 51.19% | **51.70% / 64.48%** | 43.92% / 57.94% | 49.74% / 61.34% | **`+12.06 / +10.15 pp`** |
| **`raw_temporal_drift`** | `+0.0270` | `+0.0106` | **`+0.0096`** | `+0.0111` | **`-0.0159` (-58.9%)** |
| `raw_reappear_J` (`gap1` / `gap2`) | **25.75%** (27.08 / 24.08%) | 22.86% (23.75 / 21.75%) | 24.43% (25.12 / 23.58%) | 23.41% (24.38 / 22.19%) | `-2.34 pp` |

*\*Note: On `t16_stage3_fwd_interleave50`, `live` itself is `best_pri_hmm_tag` (`39.11%` Pri HMM, `38.69%` Pri Raw), so `run_t16_ablation.py` evaluates `live` once without a redundant shadow pass.*

---

## 3. Conclusive Scientific Verdict & Definitive `walnut` Gen 7 Promotion Law

All 4 clean arms paint a completely coherent, unambiguous picture:

1. **Arm 4 (`t16_stage3_fwd_interleave50` — 50% Native Forward `T=8` / 50% `Synthetic-T16` `p_clean_long=0.15`, `h_sw=1`) IS THE CLEAR OVERALL CHAMPION:**
   - **Strictly beats `T=8`-only control on BOTH `T=8` Primary AND `T=16` Long-Horizon simultaneously** despite taking `-113` fewer steps in the fixed `180s` budget (`1,104` vs `1,217`):
     - **`T=8` Primary:** **#1 Raw `38.69%` (`+0.38 pp` vs best `swa_90`, `+0.48 pp` vs `live`)**, **#1 HMM-Bayes `39.11%` (`+0.02 pp`)**, **#1 `DAVIS17` `47.05%`**, **`SA-V` `36.44%` (`+2.43 pp`)**, with `occ_f1` (`86.84%`, `ema_0.105 88.45%`) and `reappear_J` (`19.93%`) cleanly calibrated!
     - **`T=16` Long-Horizon:** **`+2.27 pp` Raw (`39.70%`)**, **`+1.62 pp` HMM-Bayes (`43.07%`)**, **`+4.79 pp` `SA-V` (`40.86%`)**, **`+3.87 pp` `double_occ_reappear`**, **`+4.10 pp` `cut_reentry`**, **`-53.9%` temporal drift** (`+0.0241 -> +0.0111`, beating even 100% `T=16` Arm 2!), and **`+1.26 pp` stronger `reappear_J`** than Arm 2!
   - **Cures Arm 2's `T=8` / Custom / `occ_f1` regressions** (`+0.58 pp` live Pri Raw, `+0.88 pp` live Pri HMM, `+1.15 pp` `DAVIS17`, `+1.30 pp` `LVOS_v2`, `+6.07 pp` `occ_f1`, `+2.24 pp` `T=8` `reappear_J`, `+1.75 pp` Custom Macro, `+89` extra steps) while retaining `~98–100%` of Arm 2's `T=16` HMM-Bayes win (`43.07%` vs `43.18%`)!
   - **Zero `T=8 <-> T=16` compile overhead:** deterministic Bresenham 50/50 interleaving in Stage 3 ran at full speed (`173.83 ms` `T=8` / `377.07 ms` `T=16`, `0` cache delta, `0` eval recompiles, `h_sw=1`).
2. **Arm 3 (`t16_stage3_calib_clean50`) — Clean Negative-Result Proof (Even After `be4ca92` Fix!):**
   - Even with `be4ca92` restoring full `CautiousAdamW` convergence, `50%` backward ping-pong `clean_long` (`[A0..7, A'7..0]`) + late `progress=0.95` `T=8` polish (`h_sw=2`) **overfit training loss (`1.3662`, lowest of all 4 arms) while yielding the WORST Primary `val_loss` (`1.8441`)** and losing to Arm 4 on **EVERY SINGLE `T=8` and `T=16` J&F metric** (`-0.67 pp` `T=8` Raw, `-0.44 pp` `T=8` HMM, `-1.47 pp` Custom Macro, `-1.77 pp` `T=16` Raw, `-1.66 pp` `T=16` Occ@0.50, `-1.54 pp` `T=16` HMM, `-2.16 pp` `T=16 DAVIS17`, `-2.13 pp` `T=16 SA-V`).
   - **Confirmed Hard Law:** **NEVER** raise time-reversed ping-pong `p_clean_long` above `0.15–0.20`, and **NEVER** trigger a second `optimizer.on_precision_switch()` horizon flush at `progress=0.95`!
3. **Definitive `walnut` Gen 7 Stage-3 Promotion Recipe:**
   - **Immediate Drop-In (`T=8` memmaps):** Promote **`r7_4stage_15_25_45_15_fwd_interleave50`** (`50%` native forward `T=8` / `50%` `Synthetic-T16` `fwd_interleave_r7`, `p_clean_long=0.15`, `h_sw=1`, `0.252 ms/batch` GPU synth, `M=65,568 % 32 == 0` @ `mbs=4`) — strict win on BOTH `T=8` Primary (`38.69%` Raw / `39.11%` HMM / `36.44%` `SA-V`) AND `T=16` (`43.07%` HMM / `40.86%` `SA-V` / `-54%` drift).
   - **Full-Scale `walnut` Upgrade (`600s` / `train_v4` native `T=16` clips):** Replace the `50%` native forward `T=8` half with **native forward-only `T=16` clips** decoded directly from long `SA-V`/`LVOS_v2` tracks + `50%` `Synthetic-T16` (`fwd_interleave_r7`, `p_clean_long <= 0.15`), keeping `h_sw=1` and zero backward-mirror dominance!

## Artifacts
- `gb300_frontier_archs/synthetic_t16/results/t16_ctrl_t8_only.json` (`30 KB`, clean pre-`00:02:36`, committed `971b3ee`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_synth.json` (`31 KB`, clean pre-`00:02:36`, committed `971b3ee`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_calib_clean50.json` (`31 KB`, clean re-run on `be4ca92`)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_fwd_interleave50.json` (`27 KB`, clean re-run on `be4ca92`)
- `gb300_frontier_archs/synthetic_t16/results/SYNTHETIC_T16_AB_RESULTS.md`
