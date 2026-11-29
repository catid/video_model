# 100-Step Real `train_v4` (`512²`) Convergence & Real `val_videos_local.json` Parity Report

**Protocol:** Identical seed (`seed=42`), identical `100` deterministic real `train_v4` batches (`400` real clips, `B=4, T=8, 512×512` from `train_manifest_v4_local_subset.json`), identical `hyb_norokls_normuon_v3` (AOL+MARS), identical WSD LR schedule (`warmup=10%`, `cooldown=15%`), identical annealed `VOSLoss v2` scalars, and identical last-10% (`steps 91..100`) BF16 cooldown (`set_cooldown_bf16`).  
**Validation:** Stratified `96` real validation clips across `davis2017, sav, lvos_v2` (`val_videos_local.json`) evaluated under `eval_eager_guard` (`0` dynamic cache growth, `0` eval recompiles).

## 1. Headline Training & Validation Parity Summary

| Config | Median `ms/st` (`512²`) | Peak VRAM | Finite | Step 1 Loss | Step 50 Loss | Step 90 Loss | Mean Last-10 Loss | Live Val Loss | Live Val `J&F` | Best EMA/SWA `J&F` (Tag) | Recompiles (Steady / Cooldown) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `220.12 ms` | `63.36 GiB` | YES | `2.9598` | `2.5060` | `2.2352` | `2.2444` | `2.3477` | `15.11%` | `15.18%` (0.025) | `0 / 0` |
| `s6_lossless` | `174.67 ms` | `52.98 GiB` | YES | `2.9611` | `2.5337` | `2.2465` | `2.2444` | `2.3397` | `13.82%` | `14.88%` (0.105) | `0 / 0` |
| `s6_rmsnorm2d` | `169.41 ms` | `51.64 GiB` | YES | `2.7788` | `2.5129` | `2.1997` | `2.2464` | `2.2316` | `10.89%` | `10.92%` (0.025) | `0 / 0` |
| `a2_nvfp4` | `170.90 ms` | `51.64 GiB` | YES | `2.7550` | `2.5166` | `2.2061` | `2.2497` | `2.2052` | `10.43%` | `10.60%` (0.025) | `0 / 0` |
| `s6_late_tail_swa` | `176.15 ms` | `49.29 GiB` | YES | `2.9611` | `2.5133` | `2.2616` | `2.2444` | `2.3060` | `14.65%` | `14.51%` (swa) | `0 / 0` |

## 2. Direct Pairwise Parity Deltas

### A. `s6_lossless` vs `baseline` (Pure Lossless Stack Parity — Bit-Identical Initial Weights)
- **Step-1 Loss Δ:** `+0.001337` (`2.959794` -> `2.961131`)
- **Mean Last-10 Train Loss Δ:** `+0.000021` (`2.244398` -> `2.244419`)
- **Live Val Loss Δ:** `-0.008006` | **Live Val `J&F` Δ:** `-1.29 pts`
- **EMA (`σ=0.060`) Val `J&F` Δ:** `-0.87 pts` (`k=4` sharded vs `k=1` baseline)
- **Speedup & VRAM:** `220.12 ms -> 174.67 ms` (`1.260×`), VRAM `63.36 -> 52.98 GiB` (`-10.38 GiB`)

### B. `a2_nvfp4` vs `s6_rmsnorm2d` (Isolated NVFP4 `blocks[0..6]` + 10% BF16 Cooldown — Bit-Identical Initial Weights)
- **Step-1 Loss Δ:** `-0.023841` (`2.778806` -> `2.754965`)
- **Pre-Cooldown Step-90 Loss Δ:** `+0.006415` (`2.199665` -> `2.206080`)
- **Post-Cooldown Mean Last-10 Loss Δ (Steps 91..100 BF16):** `+0.003325` (`2.246399` -> `2.249724`)
- **Live Val Loss Δ:** `-0.026408` | **Live Val `J&F` Δ:** `-0.46 pts`
- **EMA (`σ=0.060`) Val `J&F` Δ:** `-0.37 pts`
- **Cooldown Toggle:** `nvfp4_toggled=7`, `fp8_toggled=48`, **`cooldown_recompiles=0`**

### C. `s6_late_tail_swa` (Pure-BF16 SR Last 15%) vs `s6_lossless` (`PowerModelEMA` 3× FP32)
- **Peak VRAM Savings:** `52.98 GiB -> 49.29 GiB` (`-3.69 GiB`; pre-SWA steps 1..85: `45.691 GiB`, `0 B` shadow allocated!)
- **LateTailSWA Val (`steps 86..100`):** `val_loss=2.3182`, `J=13.08%`, `F=15.94%`, **`J&F=14.51%`** (vs live `14.65%`, Δ `-0.14 pts`)
- **`s6_lossless` PowerModelEMA (`σ=0.025`):** `val_loss=2.3412`, `J&F=13.65%` (SWA vs EMA Δ `+0.87 pts`)
- **`s6_lossless` PowerModelEMA (`σ=0.06`):** `val_loss=2.3444`, `J&F=13.99%` (SWA vs EMA Δ `+0.53 pts`)
- **`s6_lossless` PowerModelEMA (`σ=0.105`):** `val_loss=2.3492`, `J&F=14.88%` (SWA vs EMA Δ `-0.37 pts`)

## 3. Detailed EMA / SWA & Per-Dataset Real Validation Breakdown

| Config | Weight Set | Val Loss | Macro `J` | Macro `F` | Macro `J&F` | `occ_acc` | Restore Diff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `live` | `2.3477` | `13.49%` | `16.72%` | `15.11%` | `88.69%` | `—` |
| `baseline` | `ema/swa (0.025)` | `2.3499` | `13.58%` | `16.79%` | `15.18%` | `88.69%` | `0.0e+00` |
| `baseline` | `ema/swa (0.06)` | `2.3537` | `13.36%` | `16.34%` | `14.85%` | `88.69%` | `0.0e+00` |
| `baseline` | `ema/swa (0.105)` | `2.3598` | `13.61%` | `16.34%` | `14.98%` | `88.69%` | `0.0e+00` |
| `s6_lossless` | `live` | `2.3397` | `12.62%` | `15.02%` | `13.82%` | `88.69%` | `—` |
| `s6_lossless` | `ema/swa (0.025)` | `2.3412` | `12.44%` | `14.85%` | `13.65%` | `88.69%` | `0.0e+00` |
| `s6_lossless` | `ema/swa (0.06)` | `2.3444` | `12.71%` | `15.26%` | `13.99%` | `88.69%` | `0.0e+00` |
| `s6_lossless` | `ema/swa (0.105)` | `2.3492` | `13.59%` | `16.17%` | `14.88%` | `88.69%` | `0.0e+00` |
| `s6_rmsnorm2d` | `live` | `2.2316` | `9.07%` | `12.72%` | `10.89%` | `88.69%` | `—` |
| `s6_rmsnorm2d` | `ema/swa (0.025)` | `2.2345` | `9.16%` | `12.68%` | `10.92%` | `88.69%` | `0.0e+00` |
| `s6_rmsnorm2d` | `ema/swa (0.06)` | `2.2416` | `8.61%` | `12.72%` | `10.66%` | `88.69%` | `0.0e+00` |
| `s6_rmsnorm2d` | `ema/swa (0.105)` | `2.2402` | `8.21%` | `11.53%` | `9.87%` | `88.69%` | `0.0e+00` |
| `a2_nvfp4` | `live` | `2.2052` | `8.37%` | `12.49%` | `10.43%` | `88.69%` | `—` |
| `a2_nvfp4` | `ema/swa (0.025)` | `2.2078` | `8.54%` | `12.67%` | `10.60%` | `88.69%` | `0.0e+00` |
| `a2_nvfp4` | `ema/swa (0.06)` | `2.2131` | `8.03%` | `12.56%` | `10.30%` | `88.69%` | `0.0e+00` |
| `a2_nvfp4` | `ema/swa (0.105)` | `2.2155` | `7.80%` | `11.51%` | `9.66%` | `88.69%` | `0.0e+00` |
| `s6_late_tail_swa` | `live` | `2.3060` | `13.12%` | `16.19%` | `14.65%` | `88.69%` | `—` |
| `s6_late_tail_swa` | `ema/swa (swa)` | `2.3182` | `13.08%` | `15.94%` | `14.51%` | `88.69%` | `0.0e+00` |
