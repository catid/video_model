# ~400M Hybrid HyenaND+FA Video Object Segmentation (sVOS) Campaign Leaderboard

All throughput metrics use **strict harmonic steady-state rates** (`clips_per_step / mean_step_s`). All tables are grouped by `(phase, dataset_version)` and display both **Raw** and **EMA** Val Macro J&F (`gen1_arch`/`gen2_tune` ranked by **`max(Raw, EMA) J&F`**; `gen2_full`+ ranked by **Best EMA Val Macro J&F**).

## Headline Summary
- **Overall Leader:** `gen4c_1_corr4d_1to3_normuon_v25` (`corr4d_1792_l12_1to3_2d1d` / `NorMuon v2.5`, `394.2M` params, dataset `v4`)
  - **EMA Macro J&F:** **`51.23%`** | **Occ-Gated EMA J&F:** **`51.54%`** | **Raw Macro J&F:** **`51.16%`** (J=`47.60%`, F=`54.86%`) | **Custom Val EMA J&F:** **`75.70%`**
  - **Per-Dataset J&F:** `DAVIS17=65.33%` | `SA-V=40.31%` | `LVOS v2=48.07%` | `Occ F1=90.38%`
  - **Efficiency:** `wall=608.5s` (`2,885` steps), `161.4 clips/s` (`1291 fr/s`), `57.2 GiB` VRAM, `2` spikes
- **Integrity:** Total runs=`9` | Frozen Val SHA-256(s)=`['4484cfb5c484']` | Timing `sum_ratio <= 1.05`: **PASS (0 violations)**

## Phase `custom` — Dataset `v4` (9 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gen4c_1_corr4d_1to3_normuon_v25` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | NorMuon v2.5 | 608.5 | 2,885 | **51.23%** | **51.54%** | 51.16% | **75.70%** | 47.60% | 54.86% | 65.33% | 40.31% | 48.07% | 90.38% | 161.4 | 198.3 | 57.2 | 2 |
| 2 | `gen4c_5_corr4d_1to3_nv25_dp05` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | NorMuon v2.5 | 596.4 | 2,829 | **51.08%** | **51.24%** | 50.78% | **75.52%** | 47.58% | 54.58% | 65.69% | 40.49% | 47.07% | 90.39% | 158.2 | 202.3 | 57.2 | 2 |
| 3 | `gen4c_2_corr4d_1to3_hyb_v2` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | HybOpt v2 | 606.2 | 2,877 | **50.88%** | **51.04%** | 51.06% | **77.05%** | 47.47% | 54.29% | 67.43% | 38.84% | 46.38% | 90.16% | 160.0 | 200.0 | 58.4 | 1 |
| 4 | `gen4c_7_g3_0_r4star_bestopt` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorMuon v2.5 | 596.0 | 3,353 | **50.57%** | **51.01%** | 50.73% | **73.78%** | 47.29% | 53.86% | 67.07% | 39.21% | 45.44% | 90.36% | 186.0 | 172.0 | 52.1 | 2 |
| 5 | `gen4c_6_corr4d_1to1_bestopt` | `corr4d_1792_l12_1to1_2d1d` (`394.5M`) | NorMuon v2.5 | 602.4 | 2,781 | **50.11%** | **50.33%** | 50.08% | **75.71%** | 46.59% | 53.64% | 65.40% | 39.34% | 45.60% | 90.35% | 153.5 | 208.4 | 60.6 | 1 |
| 6 | `gen4c_3_corr4d_1to3_normuon_ctrl` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | NorMuon | 598.9 | 2,891 | **49.40%** | **49.84%** | 49.39% | **74.11%** | 45.93% | 52.88% | 65.21% | 37.44% | 45.55% | 90.28% | 160.9 | 198.8 | 57.2 | 1 |
| 7 | `gen4c_8_hymba_2048_l8_bestopt` | `hymba_ws_2048_l8_cla2_tnope` (`393.3M`) | NorMuon v2.5 | 599.9 | 2,846 | **47.56%** | **47.60%** | 47.44% | **73.68%** | 43.89% | 51.22% | 62.73% | 36.70% | 43.24% | 90.08% | 159.4 | 200.8 | 56.0 | 0 |
| 8 | `gen4c_4_corr4d_1to3_adamw_ctrl` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | AdamW | 596.9 | 2,930 | **46.40%** | **46.62%** | 46.42% | **70.09%** | 43.16% | 49.63% | 59.81% | 38.43% | 40.95% | 90.21% | 163.2 | 196.0 | 56.9 | 0 |
| 9 | `gen4c_9_delta_v2_2048_l8_bestopt` | `delta_v2_g16_2048_l8_1to3` (`397.3M`) | NorMuon v2.5 | 629.9 | 3,689 | **43.16%** | **43.20%** | 43.09% | **69.93%** | 39.58% | 46.74% | 56.18% | 32.70% | 40.60% | 89.27% | 200.4 | 159.7 | 38.8 | 0 |

## Step Timing Breakdown & Hook-Accounting Audit (`sum_ratio <= 1.05`)

| Run | Step (ms) | Data | Fwd | Bwd+AR | Opt Stats | Opt Decomp | Opt Apply | Opt Sync | Opt Aux | EMA | `sum_ratio` | Clips/s | Frames/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gen4c_1_corr4d_1to3_normuon_v25` | 198.31 | 0.52 | 67.43 | 116.43 | 0.22 | 2.22 | 0.36 | 0.55 | 6.62 | 2.66 | 0.9936 (OK) | 161.4 | 1291 |
| `gen4c_5_corr4d_1to3_nv25_dp05` | 202.26 | 0.64 | 69.78 | 117.80 | 0.22 | 1.84 | 0.39 | 0.55 | 7.01 | 2.71 | 0.9937 (OK) | 158.2 | 1266 |
| `gen4c_2_corr4d_1to3_hyb_v2` | 199.97 | 0.80 | 67.33 | 116.41 | 0.74 | 2.32 | 1.33 | 0.62 | 6.11 | 2.75 | 0.9933 (OK) | 160.0 | 1280 |
| `gen4c_7_g3_0_r4star_bestopt` | 172.02 | 0.50 | 56.26 | 105.31 | 0.24 | 1.91 | 0.27 | 1.55 | 2.06 | 2.54 | 0.9922 (OK) | 186.0 | 1488 |
| `gen4c_6_corr4d_1to1_bestopt` | 208.42 | 0.53 | 71.72 | 121.82 | 0.22 | 1.64 | 0.25 | 0.55 | 7.55 | 2.85 | 0.9940 (OK) | 153.5 | 1228 |
| `gen4c_3_corr4d_1to3_normuon_ctrl` | 198.83 | 0.58 | 67.63 | 121.38 | 0.23 | 1.80 | 0.27 | 2.79 | 0.14 | 2.68 | 0.9934 (OK) | 160.9 | 1288 |
| `gen4c_8_hymba_2048_l8_bestopt` | 200.75 | 1.91 | 65.98 | 117.28 | 0.36 | 3.00 | 0.31 | 1.57 | 4.26 | 3.74 | 0.9888 (OK) | 159.4 | 1275 |
| `gen4c_4_corr4d_1to3_adamw_ctrl` | 196.03 | 0.52 | 67.48 | 120.86 | 0.00 | 0.00 | 0.24 | 2.75 | 0.13 | 2.73 | 0.9934 (OK) | 163.2 | 1306 |
| `gen4c_9_delta_v2_2048_l8_bestopt` | 159.72 | 1.26 | 45.63 | 95.46 | 0.29 | 1.96 | 0.32 | 4.38 | 4.05 | 4.79 | 0.9904 (OK) | 200.4 | 1603 |
