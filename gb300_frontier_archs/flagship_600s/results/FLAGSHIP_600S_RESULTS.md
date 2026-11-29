# Grand `600s` (`walnut`-Horizon!) 5-Arm Flagship Showdown Results

> **Protocol:** `gemini1` `1x NVIDIA GB300 256GB`, exact `600s` iso-time budget, `seed=42`, `mbs=4`, `17/17` original `GroupNorm` intact (`0` `RMSNorm2D`), `0` eval leakage, `1.0000x` 8-GPU ZeRO-1, `0` checkpoints on `/home`. Every arm is evaluated on BOTH full `1,883`-clip `T=8` Dual-Val (`Primary 598` + `Custom 1,285` / `26` domains, 6 weight tags) AND `598`-clip native `T=16` Stress Eval.

## 1. Standard `T=8` Dual-Val Leaderboard (`600s` Iso-Time)

| Arm | Role | Steps | Peak VRAM | Pri Raw (best) | Pri Occ@0.50 | Pri HMM-Bayes (best) | `DAVIS / LVOS / SA-V` (`live`) | Cust Macro / Micro (best) | CD Recomp |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| **`flagship0_ctrl_600s`** | Control Baseline (S7) | `3981` | `53.62 GiB` | `44.88%` | `45.14%` | **`45.51%`** (`ema_0.060`) | 55.58% / 39.98% / 38.68% | 69.38% / 70.25% | `0` |
| **`flagship1_ult2_nvfp4_sprint_600s`** | #1 SPRINT (ult2: NVFP4 + cuDNN FP8 + SPRINT 3:1) | `4833` | `36.83 GiB` | `44.50%` | `44.89%` | **`45.41%`** (`ema_0.105`) | 56.08% / 38.93% / 37.90% | 69.30% / 70.99% | `0` |
| **`flagship2_ult3_nvfp4_dense_asymkv_600s`** | #1 Overall 100% Dense-Query (ult3: NVFP4 + cuDNN FP8 + AsymKV) | `4787` | `36.26 GiB` | `44.19%` | `44.57%` | **`45.80%`** (`ema_0.105`) | 54.20% / 38.37% / 37.66% | 68.89% / 70.58% | `0` |
| **`flagship3_ult5_nvfp4_dense_asymkv_t16_600s`** | #1 Unified T=8 + T=16 100% Dense-Query (ult5: NVFP4 + cuDNN FP8 + AsymKV + T=16) | `4403` | `53.08 GiB` | `44.24%` | `44.31%` | **`45.02%`** (`ema_0.105`) | 55.12% / 37.97% / 38.04% | 69.82% / 70.72% | `0` |
| **`flagship4_yaad_s9_600s`** | #1 Fast-Weight Memory (CorrYaad-ETTT + YaadCG + S9) | `4106` | `36.20 GiB` | `43.56%` | `43.79%` | **`44.95%`** (`ema_0.105`) | 53.19% / 38.40% / 37.73% | 69.21% / 70.08% | `0` |

## 2. Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips)

| Arm | `T=16` Raw (`live`) | `T=16` Occ@0.50 (`live`) | `T=16` HMM (`live` / `best`) | `reappear_J` (`live` / `best`) | `gap2` (`live` / `best`) | `crossing` / `double_occ` / `cut_reentry` (Occ50) | `drift` (`live` / `best`) |
|---|---:|---:|---|---|---|---|---|
| **`flagship0_ctrl_600s`** | `44.76%` | `47.19%` | `48.05%` / **`47.92%`** | `32.44%` / **`32.71%`** | `30.31%` / `30.79%` | 36.07% / 46.08% / 48.04% | `-0.0019` / `-0.0036` |
| **`flagship1_ult2_nvfp4_sprint_600s`** | `43.88%` | `46.38%` | `46.77%` / **`47.00%`** | `31.37%` / **`32.48%`** | `29.80%` / `30.77%` | 34.29% / 46.10% / 46.85% | `-0.0005` / `+0.0023` |
| **`flagship2_ult3_nvfp4_dense_asymkv_600s`** | `43.89%` | `45.75%` | `46.90%` / **`47.75%`** | `31.64%` / **`32.39%`** | `30.18%` / `30.95%` | 33.44% / 44.33% / 48.51% | `-0.0148` / `-0.0047` |
| **`flagship3_ult5_nvfp4_dense_asymkv_t16_600s`** | `47.67%` | `48.50%` | `49.61%` / **`48.94%`** | `31.18%` / **`32.03%`** | `29.67%` / `30.39%` | 34.70% / 49.61% / 47.29% | `-0.0279` / `-0.0139` |
| **`flagship4_yaad_s9_600s`** | `43.46%` | `45.16%` | `46.32%` / **`47.71%`** | `31.86%` / **`32.06%`** | `30.64%` / `30.55%` | 33.69% / 43.85% / 48.04% | `+0.0114` / `+0.0062` |

## 3. Systems Timing Summary

| Arm | `train_s` | `wall_s` | Stage Median (ms) | `zero_leakage` | `max_restore_diff` |
|---|---:|---:|---|---:|---:|
| **`flagship0_ctrl_600s`** | `663.3s` | `915.0s` | `384_T8:119.7 / 512_T8:171.2` | `True` | `0.0` |
| **`flagship1_ult2_nvfp4_sprint_600s`** | `690.1s` | `892.1s` | `256_T8:73.6 / 384_T8:100.6 / 512_T8:144.7` | `True` | `0.0` |
| **`flagship2_ult3_nvfp4_dense_asymkv_600s`** | `692.3s` | `891.2s` | `256_T8:72.0 / 384_T8:103.2 / 512_T8:152.9` | `True` | `0.0` |
| **`flagship3_ult5_nvfp4_dense_asymkv_t16_600s`** | `690.6s` | `907.3s` | `256_T8:71.9 / 384_T8:103.2 / 512_T8:152.5 / 512_T16:276.1` | `True` | `0.0` |
| **`flagship4_yaad_s9_600s`** | `677.2s` | `946.6s` | `256_T8:80.6 / 384_T8:120.2 / 512_T8:177.8` | `True` | `0.0` |
