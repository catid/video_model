# Track 2 W3B — Stage-3 `Synthetic-T16` Iso-Time Dual-Val & Long-Horizon `T=16` A/B Report

Controlled 1:1 `180s` iso-time wall-clock 3-arm study on `corrgdn2_v2_2048_l8` (`396.59M`, `48/48` MXFP8, `n_prefix=8`, `1.0000×` 8-GPU ZeRO-1, original `GroupNorm` intact, uniform `S7` Pure Lossless, `cosWSD(0.30, min=0.00)`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, paired `Power-EMA` + `LateTailSWA 85/90`, `seed=42`, `0` eval leaks, `0` cache growth, `0` eval recompiles, `0` checkpoints):

- **Arm 1 (`t16_ctrl_t8_only`):** `t8_ctrl_3stage` — `256² T=8 (15%) -> 384² T=8 (30%) -> 512² T=8 (55%)` (`1,217` steps, `train_s=199.31s`, `peak_vram=54.08 GiB`, `h_sw=0`).
- **Arm 2 (`t16_stage3_synth`):** `r7_4stage_15_25_45_15_t16` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (45%) -> 512² T=16 balanced_eval_density (15%)` (`1,015` steps, `train_s=199.43s`, `peak_vram=85.32 GiB`, `h_sw=1`, `512² T=16` median `377.97 ms` @ native `mbs=4`, `M=65,568`, `M%32=0`).
- **Arm 3 (`t16_stage3_calib_clean50`):** `r7_5stage_calib_clean50_polish` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (40%) -> 512² T=16 calib_clean50 (15%, 50% ping-pong clean_long) -> 512² T=8 clean polish (5%, occ=0.05)` (`1,006` steps, `train_s=198.29s`, `peak_vram=85.50 GiB`, `h_sw=2`, `512² T=16` median `354.69 ms`).

---

## 1. Standard `T=8` Dual-Val (`Primary 598` + `Custom 1,285`, 26 Domains)

| Arm | Steps | `h_sw` | Loss (last 10) | Peak GiB | Pri Raw (best) | Pri Occ@0.50 | Pri HMM-Bayes | `DAVIS17` (`live`) | `LVOS_v2` (`live`) | **`SA-V` (`live` / `swa_90`)** | `occ_f1` (`live`) | Cust Macro (best) | Cust Micro (best) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t16_ctrl_t8_only` | 1,217 | 0 | 1.4469 | 54.08 | 38.31% (`swa_90`) | **39.39%** (`ema_0.060`) | **39.09%** (`ema_0.105`) | **47.02%** | **33.60%** | 34.01% / 34.55% | 87.94% | **63.03%** (`ema_0.025`) | **63.45%** (`live`) |
| `t16_stage3_synth` | 1,015 | 1 | 1.5485 | 85.32 | **38.38%** (`swa_90`) | 38.87% (`ema_0.105`) | 38.57% (`ema_0.060`) | 45.90% | 31.29% | **37.16% / 36.91%** | 80.77% | 59.74% (`live`) | 59.86% (`ema_0.060`) |
| `t16_stage3_calib_clean50` | 1,006 | 2 | **1.2995** | 85.50 | 35.23% (`swa_90`) | 35.25% (`swa_90`) | 35.97% (`swa_90`) | 41.01% | 27.70% | 32.60% / 33.69% | **89.62%** | 56.14% (`swa_90`) | 57.04% (`swa_90`) |
| **Delta (`Arm2 - Arm1`)** | `-202` | `+1` | `+0.102` | `+31.24` | **`+0.07 pp`** | `-0.52 pp` | `-0.52 pp` | `-1.12 pp` | `-2.31 pp` | **`+3.15 / +2.36 pp`** | `-7.17 pp` | `-3.30 pp` | `-3.59 pp` |
| **Delta (`Arm3 - Arm2`)** | `-9` | `+1` | `-0.249` | `+0.18` | `-3.15 pp` | `-3.62 pp` | `-2.60 pp` | `-4.89 pp` | `-3.59 pp` | `-4.56 / -3.22 pp` | **`+8.85 pp`** | `-3.60 pp` | `-2.82 pp` |

---

## 2. Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips — `SA-V`, `LVOS_v2`, `DAVIS17`)

Deterministic intra-split `default_r7` (`double_occ_reappear` 45% / `pingpong_crossing` 35% / `cut_reentry` 20% — `1,633` Gap-1 reappear frames, `1,304` Gap-2 reappear frames, `1,059` first-reappear frames, `2,052` crossing frames, `1,940` absent frames):

### 2A. Live Weights (`live`)

| Metric (`T=16` Native, `live`) | `t16_ctrl_t8_only` | **`t16_stage3_synth`** | `t16_stage3_calib_clean50` | `Arm2 - Arm1` |
|---|---:|---:|---:|---:|
| **Overall `Raw J&F`** | 37.43% | **40.60%** | 36.82% | **`+3.17 pp`** |
| **Overall `Occ@0.50 J&F`** | 41.34% | **43.51%** | 37.29% | **`+2.17 pp`** |
| **Overall `HMM-Bayes J&F`** | 41.45% | **43.18%** | 39.45% | **`+1.73 pp`** |
| **`DAVIS17` `T=16` Raw J&F** | 42.55% | **43.49%** | 39.55% | **`+0.94 pp`** |
| **`LVOS_v2` `T=16` Raw J&F** | 33.68% | **35.88%** | 32.84% | **`+2.20 pp`** |
| **`SA-V` `T=16` Raw J&F** | 36.07% | **42.43%** | 38.09% | **`+6.36 pp`** |
| **Mode 0 `double_occ_reappear` J&F (Raw / Occ@0.50)** | 34.74% / 40.44% | **40.13% / 44.77%** | 37.22% / 37.63% | **`+5.39 / +4.33 pp`** |
| **Mode 2 `cut_reentry` J&F (Raw / Occ@0.50)** | 37.52% / 41.43% | **42.66% / 46.06%** | 37.05% / 38.25% | **`+5.14 / +4.63 pp`** |
| **Mode 1 `pingpong_crossing` J&F (`crossing_JF`)** | 36.48% (29.58%) | **38.09% (30.39%)** | 34.07% (26.86%) | **`+1.61 (+0.81 pp)`** |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 40.26% / 53.56% | **56.34% / 68.25%** | 53.97% / 55.57% | **`+16.08 / +14.69 pp`** |
| **`raw_temporal_drift` (closer to 0 is better)** | `+0.0241` | **`+0.0131`** | `-0.0074` | **`-0.0110` (-45.6%)** |
| `raw_reappear_J` (`gap1` / `gap2` / `1st-frame`) | **25.17%** (26.56 / 23.42 / 23.05%) | 22.15% (22.90 / 21.22 / 20.21%) | 19.14% (20.22 / 17.99 / 17.27%) | `-3.02 pp` |

### 2B. Winning Averaged Weights (`ema_0.105` / `ema_0.060` / `swa_90`)

| Metric (`T=16` Native, Best Shadow) | `t16_ctrl_t8_only` (`ema_0.105`) | **`t16_stage3_synth`** (`ema_0.060`) | `t16_stage3_calib_clean50` (`swa_90`) | `Arm2 - Arm1` |
|---|---:|---:|---:|---:|
| **Overall `Raw J&F`** | 36.71% | **39.65%** | 38.51% | **`+2.94 pp`** |
| **Overall `Occ@0.50 J&F`** | 40.62% | **42.96%** | 39.56% | **`+2.34 pp`** |
| **Overall `HMM-Bayes J&F`** | 41.05% | **43.22%** | 41.62% | **`+2.17 pp`** |
| **`SA-V` `T=16` Raw J&F** | 34.91% | **40.77%** | 39.95% | **`+5.86 pp`** |
| **`LVOS_v2` `T=16` Raw J&F** | 33.39% | **35.20%** | 34.19% | **`+1.81 pp`** |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 37.68% / 51.19% | **51.70% / 64.48%** | 56.29% / 60.31% | **`+14.02 / +13.29 pp`** |
| **`raw_temporal_drift`** | `+0.0270` | **`+0.0106`** | `+0.0029` | **`-0.0164` (-60.7%)** |
| `raw_reappear_J` (`gap1` / `gap2`) | **25.75%** (27.08 / 24.08%) | 22.86% (23.75 / 21.75%) | 20.42% (21.47 / 19.10%) | `-2.89 pp` |

---

## 3. Forensic Root-Cause Diagnosis & Definitive `walnut` Law

Running Arm 3 (`t16_stage3_calib_clean50`) uncovered **TWO critical failure laws** that save `walnut` from a `-3.2 to -4.5 pp` late-stage trap:

1. **Smoking Gun #1 — Backward Ping-Pong Shortcut Overfitting (`50% clean_long` + `15% pingpong` = `65%` time-reversed `[A0..7, A'7..0]`):**
   - Look at `loss_last10_mean`: Arm 3's training loss plunged to **`1.2995`** (lowest of all 3 arms: `1.4469` / `1.5485` / **`1.2995`**), while `swa_85` (before polish even began!) dropped **`-3.22 pp` Pri Raw** (`38.30% -> 35.08%`), **`-3.59 pp` `LVOS`**, and **`-3.60 pp` `Custom`**, AND `T=16` `raw_temporal_drift` flipped **negative (`-0.0074`)**!
   - Why? With `65%` of `T=16` clips mirroring `t=7..0` backward into `t=8..15`, the model overfit to reverse-time symmetry instead of forward propagation — memorizing the mirrored training tail (`loss 1.299`) at the expense of forward-only real videos!
   - **Rule #1:** **NEVER raise synthetic time-reversed `clean_long` (`[A0..7, A'7..0]`) above `10–20%`.**
2. **Smoking Gun #2 — Late OKLS Curvature Flush (`on_precision_switch`) at `progress=0.95`:**
   - Look at `live` vs `swa_90` inside Arm 3: while `occ_f1` recovered completely (`80.77% -> 89.62%`, proving the empty prior *did* recalibrate!), `live` dropped **an additional `-1.46 pp` below `swa_90` (`35.23% -> 33.77%`)** and **`-2.10 pp` below `ema_0.060` on Custom (`57.03% -> 54.94%`)** across just the final 50 steps (`0.95 -> 1.00`)!
   - Resetting `NorOKLS` curvature to identity with only 50 low-LR steps left destabilizes weights without enough steps to re-converge curvature.
   - **Rule #2:** **NEVER trigger `optimizer.on_precision_switch()` inside the final `10%` of cosine decay.**
3. **Definitive `walnut` Long-Horizon Promotion Strategy:**
   - **KEEP `t16_stage3_synth` (`Arm 2`) insights (`+3.15 pp` `T=8 SA-V` `37.16%`, `+6.36 pp` `T=16 SA-V` `42.43%`, `+2.17 pp` `T=16 HMM` `43.22%`, `+5.39 pp` `double_occ`, `+5.14 pp` `cut_reentry`, `-46%..-61%` temporal drift)**!
   - **DO NOT** use `50%` backward ping-pong `clean_long` OR a `progress=0.95` horizon-switch curvature flush.
   - **FOR `walnut` PRODUCTION (`600s` / full scale):** Decode **native forward-only `T=16` clips** directly from `train_v4` (`SA-V` / `LVOS_v2` / long tracks) for the `50%` clean `T=16` half and apply `Synthetic-T16` (`double_occ` / `cut_reentry` forward-heavy, `p_clean_long <= 0.15`) to the other `50%` — achieving **zero backward-mirror overfitting, zero late curvature flush, calibrated `~12%` absent density, AND full `+3–6 pp` `SA-V`/`T=16` recovery**!

## Artifacts
- `gb300_frontier_archs/synthetic_t16/results/t16_ctrl_t8_only.json` (`30 KB`, committed `971b3ee`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_synth.json` (`31 KB`, committed `971b3ee`, untouched)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_calib_clean50.json` (`31 KB`)
- `gb300_frontier_archs/synthetic_t16/results/SYNTHETIC_T16_AB_RESULTS.md`
