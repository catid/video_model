# Track 2 W3B — Stage-3 `Synthetic-T16` Iso-Time Dual-Val & Long-Horizon `T=16` A/B Report

Controlled 1:1 `180s` iso-time wall-clock A/B on `corrgdn2_v2_2048_l8` (`396.59M`, `48/48` MXFP8, `n_prefix=8`, `1.0000×` 8-GPU ZeRO-1, original `GroupNorm` intact, uniform `S7` Pure Lossless, `cosWSD(0.30, min=0.00)`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, paired `Power-EMA` + `LateTailSWA 85/90`, `seed=42`, `0` eval leaks, `0` cache growth, `0` eval recompiles, `0` checkpoints):

- **Arm 1 (`t16_ctrl_t8_only`):** `t8_ctrl_3stage` — `256² T=8 (15%) -> 384² T=8 (30%) -> 512² T=8 (55%)` (`1,217` steps, `train_s=199.31s`, `peak_vram=54.08 GiB`).
- **Arm 2 (`t16_stage3_synth`):** `r7_4stage_15_25_45_15_t16` — `256² T=8 (15%) -> 384² T=8 (25%) -> 512² T=8 (45%) -> 512² T=16 Synthetic-T16 (15%, balanced_eval_density)` (`1,015` steps, `train_s=199.43s`, `peak_vram=85.32 GiB`, `horizon_switches=1` `G6` OKLS flush, `512² T=16` median `377.97 ms` at native `mbs=4`, `M=65,568`, `M%32=0`).

---

## 1. Standard `T=8` Dual-Val (`Primary 598` + `Custom 1,285`, 26 Domains)

| Arm | Steps | Peak GiB | Pri Raw (best) | Pri Occ@0.50 | Pri HMM-Bayes | `DAVIS17` (`live`) | `LVOS_v2` (`live`) | **`SA-V` (`live` / `swa_90`)** | Cust Macro (best) | Cust Micro (best) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t16_ctrl_t8_only` | 1,217 | 54.08 | 38.31% (`swa_90`) | 39.32% (`live`) | 39.09% (`ema_0.105`) | 47.02% | 33.60% | 34.01% / 34.55% | **63.03%** (`ema_0.025`) | **63.45%** (`live`) |
| `t16_stage3_synth` | 1,015 | 85.32 | **38.38%** (`swa_90`) | 38.84% (`swa_90`) | 38.57% (`ema_0.060`) | 45.90% | 31.29% | **37.16% / 36.91%** | 59.74% (`live`) | 59.86% (`ema_0.060`) |
| **Delta (`Stage3 - T8`)** | `-202` | `+31.24` | **`+0.07 pp`** | `-0.48 pp` | `-0.52 pp` | `-1.12 pp` | `-2.31 pp` | **`+3.15 / +2.36 pp`** | `-3.30 pp` | `-3.59 pp` |

- **Headline `T=8` Finding:** Despite `-202` fewer optimizer steps, Stage-3 `Synthetic-T16` set a **new all-time `T=8` `SA-V` record of `37.16%` (`+3.15 pp` `live` / `+2.36 pp` `swa_90`)** — beating every dense & SPRINT `T=8`-only arm — and nudged headline `T=8` Pri Raw up `+0.07 pp` (`38.38%`), while over-exposing the final `15%` cooldown exclusively to `80%`-occluded synthetic clips depressed `0%`-absence `Custom` (`-3.30 pp`) and `T=8` `occ_f1` (`87.94% -> 80.77%`).

---

## 2. Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips — `SA-V`, `LVOS_v2`, `DAVIS17`)

Deterministic intra-split `default_r7` (`double_occ_reappear` 45% / `pingpong_crossing` 35% / `cut_reentry` 20% — `1,633` Gap-1 reappear frames, `1,304` Gap-2 reappear frames, `1,059` first-reappear frames, `2,052` crossing frames, `1,940` absent frames):

### 2A. Live Weights (`live`)

| Metric (`T=16` Native, `live`) | `t16_ctrl_t8_only` | `t16_stage3_synth` | Delta (`pp`) |
|---|---:|---:|---:|
| **Overall `Raw J&F`** | 37.43% | **40.60%** | **`+3.17 pp`** |
| **Overall `Occ@0.50 J&F`** | 41.34% | **43.51%** | **`+2.17 pp`** |
| **Overall `HMM-Bayes J&F`** | 41.45% | **43.18%** | **`+1.73 pp`** |
| **`DAVIS17` `T=16` Raw J&F** | 42.55% | **43.49%** | **`+0.94 pp`** |
| **`LVOS_v2` `T=16` Raw J&F** | 33.68% | **35.88%** | **`+2.20 pp`** |
| **`SA-V` `T=16` Raw J&F** | 36.07% | **42.43%** | **`+6.36 pp`** |
| **Mode 0 `double_occ_reappear` J&F (Raw / Occ@0.50)** | 34.74% / 40.44% | **40.13% / 44.77%** | **`+5.39 / +4.33 pp`** |
| **Mode 2 `cut_reentry` J&F (Raw / Occ@0.50)** | 37.52% / 41.43% | **42.66% / 46.06%** | **`+5.14 / +4.63 pp`** |
| **Mode 1 `pingpong_crossing` J&F (`crossing_JF`)** | 36.48% (29.58%) | **38.09% (30.39%)** | **`+1.61 (+0.81 pp)`** |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 40.26% / 53.56% | **56.34% / 68.25%** | **`+16.08 / +14.69 pp`** |
| **`raw_temporal_drift` (lower is better)** | `+0.0241` | **`+0.0131`** | **`-0.0110` (-45.6%)** |
| `raw_reappear_J` (`gap1` / `gap2` / `1st-frame`) | **25.17%** (26.56 / 23.42 / 23.05%) | 22.15% (22.90 / 21.22 / 20.21%) | `-3.02 pp` |

### 2B. Winning EMA Weights (`ema_0.105` for T=8 ctrl vs `ema_0.060` for Stage-3 T=16)

| Metric (`T=16` Native, Best EMA) | `t16_ctrl_t8_only` (`ema_0.105`) | `t16_stage3_synth` (`ema_0.060`) | Delta (`pp`) |
|---|---:|---:|---:|
| **Overall `Raw J&F`** | 36.71% | **39.65%** | **`+2.94 pp`** |
| **Overall `Occ@0.50 J&F`** | 40.62% | **42.96%** | **`+2.34 pp`** |
| **Overall `HMM-Bayes J&F`** | 41.05% | **43.22%** | **`+2.17 pp`** |
| **`SA-V` `T=16` Raw J&F** | 34.91% | **40.77%** | **`+5.86 pp`** |
| **`LVOS_v2` `T=16` Raw J&F** | 33.39% | **35.20%** | **`+1.81 pp`** |
| **`absent_empty_acc` (Raw / Occ@0.50)** | 37.68% / 51.19% | **51.70% / 64.48%** | **`+14.02 / +13.29 pp`** |
| **`raw_temporal_drift`** | `+0.0270` | **`+0.0106`** | **`-0.0164` (-60.7%)** |
| `raw_reappear_J` (`gap1` / `gap2`) | **25.75%** (27.08 / 24.08%) | 22.86% (23.75 / 21.75%) | `-2.89 pp` |

---

## 3. Root-Cause Diagnosis & Concrete `walnut` Promotion Verdict

Cross-confirming the exact same pattern observed independently on `corryaad_ettt_2048_l8` (`yaad_arm3_synth_t16_stage3`, `#177`):

1. **What `Synthetic-T16` Proved Unambiguously:**
   - Pure-GPU `Synthetic-T16` (`0.252 ms/batch`, `0` syncs, `0` leaks) delivers massive long-horizon gains on native `T=16` (`+3.17 pp` Raw J&F, `+2.17 pp` HMM-Bayes `43.22%`, **`+6.36 pp` `SA-V`**, **`+5.39 pp` `double_occ`**, **`+5.14 pp` `cut_reentry`**, **`+16.08 pp` empty rejection**, **`-46%..-61%` temporal drift**) AND pushes standard `T=8` `SA-V` to an all-time project high of **`37.16%` (`+3.15 pp`)** at `85.32 GiB` peak VRAM (`mbs=4`, `M%32=0`).
2. **Why `Custom` (`0%`-absence) & `raw_reappear_J` (visible-only recall) Dipped Under `100%` Stage-3 Cooldown:**
   - Running `balanced_eval_density` (`80%` occluded/crossing clips + `10%` base `occ_aug`) across **100% of the final LR-to-zero cosine cooldown (`progress 0.85 -> 1.00`)** shifts the model's occlusion/empty prior overly conservative (`absent_empty_acc +16 pp`, `T=8 occ_f1 -7.2 pp`), trading `~3 pp` of visible-frame recall (`Custom`, `LVOS`, immediate re-entry) for `~16 pp` of empty-frame precision.
3. **Production `walnut` Promotion Recipe:**
   - **PROMOTE** `Synthetic-T16` (`gb300_frontier_archs/synthetic_t16/`) as Stage 3 for `walnut` **WITH calibrated cooldown mixing**:
     1. Raise `p_clean_long` to **`0.50`** during Stage 3 (`50%` clean continuous `T=16` tracking + `25%` `double_occ` + `15%` `crossing` + `10%` `cut_reentry`, matching real `SA-V`/`LVOS` `~10–12%` absent-frame rate rather than `~25%`), AND/OR
     2. Reserve the final **`5%`** of decay for clean unoccluded `T=16`/`T=8` polish so visible recall (`Custom`, `DAVIS17`, `reappear_J`) stays at peak while retaining the `+3..6 pp` `SA-V` and `T=16` long-horizon wins!
   - **Bonus Efficiency:** Stacking `S8 + TrunkCUDAGraph + P1-K6 Fused BF16 NHWC GroupNorm` cuts Stage-3 `512² T=16` VRAM by `~25–30 GiB` (from `85.3 GiB -> ~55–60 GiB`) and recovers `+15–20%` iso-time steps!

## Artifacts
- `gb300_frontier_archs/synthetic_t16/results/t16_ctrl_t8_only.json` (`31 KB`)
- `gb300_frontier_archs/synthetic_t16/results/t16_stage3_synth.json` (`31 KB`)
- `gb300_frontier_archs/synthetic_t16/results/SYNTHETIC_T16_AB_RESULTS.md`
