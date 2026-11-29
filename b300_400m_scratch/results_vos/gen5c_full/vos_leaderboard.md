# ~400M Hybrid HyenaND+FA Video Object Segmentation (sVOS) Campaign Leaderboard

All throughput metrics use **strict harmonic steady-state rates** (`clips_per_step / mean_step_s`). All tables are grouped by `(phase, dataset_version)` and display both **Raw** and **EMA** Val Macro J&F (`gen1_arch`/`gen2_tune` ranked by **`max(Raw, EMA) J&F`**; `gen2_full`+ ranked by **Best EMA Val Macro J&F**).

## Headline Summary
- **Overall Leader:** `gen5c_1_v2_2048_nos8_hybv2` (`corr4d_v2_2048_l8_1to3` / `HybOpt v2`, `396.4M` params, dataset `v4`)
  - **EMA Macro J&F:** **`52.41%`** | **Occ-Gated EMA J&F:** **`52.80%`** | **Raw Macro J&F:** **`52.03%`** (J=`48.83%`, F=`55.99%`) | **Custom Val EMA J&F:** **`75.46%`**
  - **Per-Dataset J&F:** `DAVIS17=66.52%` | `SA-V=43.77%` | `LVOS v2=46.95%` | `Occ F1=90.47%`
  - **Efficiency:** `wall=615.5s` (`2,813` steps), `164.7 clips/s` (`1318 fr/s`), `56.0 GiB` VRAM, `0` spikes
- **Integrity:** Total runs=`9` | Frozen Val SHA-256(s)=`['4484cfb5c484']` | Timing `sum_ratio <= 1.05`: **PASS (0 violations)**

## Phase `custom` — Dataset `v4` (9 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gen5c_1_v2_2048_nos8_hybv2` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | HybOpt v2 | 615.5 | 2,813 | **52.41%** | **52.80%** | 52.03% | **75.46%** | 48.83% | 55.99% | 66.52% | 43.77% | 46.95% | 90.47% | 164.7 | 194.3 | 56.0 | 0 |
| 2 | `gen5c_7_v1_1792_r5ss_bestopt` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | HybOpt v2 | 632.4 | 2,775 | **52.32%** | **52.52%** | 52.11% | **76.52%** | 48.70% | 55.94% | 66.34% | 43.38% | 47.24% | 90.56% | 158.9 | 201.4 | 57.9 | 1 |
| 3 | `gen5c_9_g3_0_r5ss_bestopt` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | HybOpt v2 | 623.7 | 3,230 | **51.92%** | **52.39%** | 51.79% | **75.00%** | 48.41% | 55.42% | 67.37% | 42.01% | 46.37% | 90.94% | 184.2 | 173.7 | 53.3 | 1 |
| 4 | `gen5c_2_v2_2048_nos8_nv25` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | NorMuon v2.5 | 609.7 | 2,852 | **51.74%** | **52.11%** | 51.57% | **75.15%** | 48.17% | 55.31% | 65.52% | 43.11% | 46.59% | 90.42% | 163.2 | 196.0 | 55.0 | 0 |
| 5 | `gen5c_5_v2_2048_s8on_hybv2` | `corr4d_v2_2048_l8_1to3` (`396.5M`) | HybOpt v2 | 622.6 | 2,718 | **51.70%** | **52.09%** | 51.37% | **75.60%** | 48.17% | 55.24% | 65.05% | 43.63% | 46.43% | 90.20% | 158.1 | 202.5 | 56.6 | 1 |
| 6 | `gen5c_6_v2_1792_nos8_bestopt` | `corr4d_v2_1792_l12_1to3` (`395.1M`) | HybOpt v2 | 605.5 | 2,463 | **51.08%** | **51.49%** | 50.72% | **76.72%** | 47.46% | 54.70% | 65.88% | 41.24% | 46.11% | 90.35% | 145.6 | 219.8 | 62.4 | 0 |
| 7 | `gen5c_8_corrdelta_v3_nos8_bestopt` | `corrdelta_v3_2048_l8_1to3` (`399.0M`) | HybOpt v2 | 666.2 | 2,769 | **50.34%** | **50.38%** | 50.30% | **74.22%** | 46.61% | 54.08% | 64.51% | 40.16% | 46.36% | 90.24% | 149.8 | 213.6 | 43.4 | 0 |
| 8 | `gen5c_3_v2_2048_nos8_normuon_ctrl` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | NorMuon | 608.6 | 2,872 | **49.76%** | **50.02%** | 49.44% | **74.05%** | 46.28% | 53.24% | 63.18% | 41.37% | 44.74% | 90.45% | 165.3 | 193.6 | 54.9 | 0 |
| 9 | `gen5c_4_v2_2048_nos8_adamw_ctrl` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | AdamW | 589.5 | 2,876 | **44.96%** | **45.18%** | 44.92% | **68.84%** | 41.92% | 48.01% | 57.06% | 38.49% | 39.34% | 90.13% | 167.8 | 190.7 | 54.6 | 0 |

## Step Timing Breakdown & Hook-Accounting Audit (`sum_ratio <= 1.05`)

| Run | Step (ms) | Data | Fwd | Bwd+AR | Opt Stats | Opt Decomp | Opt Apply | Opt Sync | Opt Aux | EMA | `sum_ratio` | Clips/s | Frames/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gen5c_1_v2_2048_nos8_hybv2` | 194.27 | 0.87 | 66.07 | 115.84 | 0.75 | 2.14 | 0.84 | 2.45 | 1.16 | 2.48 | 0.9916 (OK) | 164.7 | 1318 |
| `gen5c_7_v1_1792_r5ss_bestopt` | 201.39 | 0.83 | 65.80 | 123.20 | 0.67 | 1.99 | 0.77 | 2.39 | 1.30 | 2.89 | 0.9927 (OK) | 158.9 | 1271 |
| `gen5c_9_g3_0_r5ss_bestopt` | 173.75 | 0.81 | 55.44 | 105.86 | 0.76 | 2.16 | 0.84 | 2.37 | 1.11 | 2.71 | 0.9906 (OK) | 184.2 | 1473 |
| `gen5c_2_v2_2048_nos8_nv25` | 196.02 | 0.71 | 66.04 | 117.30 | 0.32 | 2.40 | 0.37 | 1.66 | 2.03 | 3.59 | 0.9921 (OK) | 163.2 | 1306 |
| `gen5c_5_v2_2048_s8on_hybv2` | 202.45 | 1.05 | 68.74 | 120.44 | 0.82 | 2.23 | 0.94 | 2.04 | 1.59 | 2.95 | 0.9921 (OK) | 158.1 | 1264 |
| `gen5c_6_v2_1792_nos8_bestopt` | 219.77 | 1.00 | 73.09 | 133.62 | 0.75 | 2.07 | 0.84 | 1.98 | 1.51 | 3.19 | 0.9924 (OK) | 145.6 | 1165 |
| `gen5c_8_corrdelta_v3_nos8_bestopt` | 213.64 | 0.69 | 63.72 | 131.89 | 1.36 | 3.94 | 1.81 | 2.39 | 2.74 | 3.65 | 0.9935 (OK) | 149.8 | 1198 |
| `gen5c_3_v2_2048_nos8_normuon_ctrl` | 193.61 | 0.76 | 66.09 | 115.90 | 0.30 | 2.27 | 0.29 | 3.40 | 0.17 | 2.76 | 0.9916 (OK) | 165.3 | 1322 |
| `gen5c_4_v2_2048_nos8_adamw_ctrl` | 190.75 | 0.66 | 65.85 | 116.29 | 0.00 | 0.00 | 0.24 | 3.10 | 0.17 | 2.89 | 0.9920 (OK) | 167.8 | 1342 |
