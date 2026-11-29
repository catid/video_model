# ~400M Hybrid HyenaND+FA Video Object Segmentation (sVOS) Campaign Leaderboard

All throughput metrics use **strict harmonic steady-state rates** (`clips_per_step / mean_step_s`). All tables are grouped by `(phase, dataset_version)` and display both **Raw** and **EMA** Val Macro J&F (`gen1_arch`/`gen2_tune` ranked by **`max(Raw, EMA) J&F`**; `gen2_full`+ ranked by **Best EMA Val Macro J&F**).

## Headline Summary
- **Overall Leader:** `gen3c_6_g3_0_normuon` (`iso_mid_1792_l12_1to3_2d1d_fnone` / `NorMuon`, `397.9M` params, dataset `v4`)
  - **EMA Macro J&F:** **`48.58%`** | **Occ-Gated EMA J&F:** **`48.63%`** | **Raw Macro J&F:** **`48.33%`** (J=`45.25%`, F=`51.91%`) | **Custom Val EMA J&F:** **`70.58%`**
  - **Per-Dataset J&F:** `DAVIS17=63.35%` | `SA-V=39.64%` | `LVOS v2=42.76%` | `Occ F1=90.06%`
  - **Efficiency:** `wall=603.8s` (`2,655` steps), `154.7 clips/s` (`1238 fr/s`), `52.1 GiB` VRAM, `0` spikes
- **Integrity:** Total runs=`10` | Frozen Val SHA-256(s)=`['4484cfb5c484']` | Timing `sum_ratio <= 1.05`: **PASS (0 violations)**

## Phase `custom` — Dataset `v4` (10 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gen3c_6_g3_0_normuon` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorMuon | 603.8 | 2,655 | **48.58%** | **48.63%** | 48.33% | **70.58%** | 45.25% | 51.91% | 63.35% | 39.64% | 42.76% | 90.06% | 154.7 | 206.8 | 52.1 | 0 |
| 2 | `gen3c_3_g3_0_normuon_v2` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorMuon v2 | 566.5 | 2,658 | **48.34%** | **48.35%** | 48.42% | **71.24%** | 45.15% | 51.54% | 63.34% | 39.03% | 42.66% | 90.11% | 155.1 | 206.3 | 52.1 | 0 |
| 3 | `gen3c_8_g3_2_normuon` | `iso_mid_1792_l12_1to1_2d1d_tnope_fnone` (`399.0M`) | NorMuon | 549.4 | 2,516 | **48.07%** | **48.11%** | 47.78% | **70.38%** | 44.81% | 51.34% | 63.28% | 39.62% | 41.32% | 90.17% | 148.8 | 215.1 | 55.3 | 0 |
| 4 | `gen3c_1_g3_0_hyb_norokls_normuon` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | Hyb NorOKLS+NorMuon | 616.3 | 2,639 | **48.04%** | **48.10%** | 47.54% | **69.96%** | 44.79% | 51.29% | 63.21% | 38.11% | 42.79% | 90.00% | 153.0 | 209.2 | 53.7 | 0 |
| 5 | `gen3c_9_g3_3_normuon` | `iso_mid_1792_l12_1to3_2d1d_s4convup_fnone` (`398.3M`) | NorMuon | 549.7 | 2,628 | **47.00%** | **47.06%** | 47.11% | **71.07%** | 43.54% | 50.45% | 61.56% | 36.95% | 42.48% | 90.11% | 155.0 | 206.4 | 48.2 | 0 |
| 6 | `gen3c_2_g3_0_nor_okls` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorOKLS | 585.1 | 2,614 | **46.82%** | **46.89%** | 46.83% | **70.32%** | 43.68% | 49.96% | 61.90% | 36.89% | 41.66% | 90.20% | 152.5 | 209.8 | 56.6 | 0 |
| 7 | `gen3c_5_g3_0_okls_fast` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | OKLS (It Cancels) | 590.0 | 2,580 | **45.70%** | **45.72%** | 46.10% | **69.58%** | 42.52% | 48.87% | 59.18% | 37.60% | 40.30% | 90.23% | 149.1 | 214.7 | 57.9 | 0 |
| 8 | `gen3c_7_g3_0_adamw` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | AdamW | 557.2 | 2,691 | **44.76%** | **44.83%** | 44.44% | **68.54%** | 41.84% | 47.68% | 59.07% | 35.49% | 39.72% | 90.17% | 156.8 | 204.0 | 51.8 | 0 |
| 9 | `gen3c_10_g3_9_normuon` | `delta_g16_v15_2048_1to1_2d1d` (`396.2M`) | NorMuon | 579.7 | 4,723 | **42.02%** | **42.04%** | 42.07% | **70.36%** | 38.47% | 45.57% | 56.44% | 30.64% | 38.98% | 89.96% | 272.6 | 117.4 | 26.4 | 1 |
| 10 | `gen3c_4_g3_0_nor_sqrt_kfac` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorSqrtKFAC | 591.7 | 2,613 | **36.11%** | **36.12%** | 33.69% | **55.58%** | 33.50% | 38.71% | 47.09% | 30.72% | 30.51% | 90.13% | 150.3 | 213.0 | 57.0 | 84 |

## Step Timing Breakdown & Hook-Accounting Audit (`sum_ratio <= 1.05`)

| Run | Step (ms) | Data | Fwd | Bwd+AR | Opt Stats | Opt Decomp | Opt Apply | Opt Sync | Opt Aux | EMA | `sum_ratio` | Clips/s | Frames/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gen3c_6_g3_0_normuon` | 206.84 | 0.61 | 65.91 | 131.32 | 0.23 | 1.97 | 0.35 | 2.70 | 0.15 | 2.61 | 0.9953 (OK) | 154.7 | 1238 |
| `gen3c_3_g3_0_normuon_v2` | 206.32 | 0.58 | 65.75 | 131.00 | 0.23 | 1.97 | 0.35 | 2.68 | 0.15 | 2.61 | 0.9954 (OK) | 155.1 | 1241 |
| `gen3c_8_g3_2_normuon` | 215.10 | 0.59 | 71.56 | 133.95 | 0.23 | 1.84 | 0.34 | 2.68 | 0.14 | 2.74 | 0.9954 (OK) | 148.8 | 1190 |
| `gen3c_1_g3_0_hyb_norokls_normuon` | 209.17 | 0.76 | 65.97 | 131.58 | 0.67 | 2.60 | 1.06 | 2.72 | 0.15 | 2.64 | 0.9954 (OK) | 153.0 | 1224 |
| `gen3c_9_g3_3_normuon` | 206.41 | 0.54 | 64.03 | 132.76 | 0.23 | 1.96 | 0.35 | 2.76 | 0.15 | 2.61 | 0.9953 (OK) | 155.0 | 1240 |
| `gen3c_2_g3_0_nor_okls` | 209.84 | 0.67 | 65.12 | 130.15 | 1.16 | 3.96 | 2.12 | 2.86 | 0.14 | 2.65 | 0.9954 (OK) | 152.5 | 1220 |
| `gen3c_5_g3_0_okls_fast` | 214.66 | 0.60 | 65.36 | 131.06 | 1.70 | 6.26 | 3.00 | 2.81 | 0.15 | 2.72 | 0.9955 (OK) | 149.1 | 1193 |
| `gen3c_7_g3_0_adamw` | 204.02 | 0.62 | 65.60 | 131.05 | 0.00 | 0.00 | 0.24 | 2.68 | 0.15 | 2.68 | 0.9952 (OK) | 156.8 | 1255 |
| `gen3c_10_g3_9_normuon` | 117.38 | 0.54 | 28.67 | 77.82 | 0.25 | 2.03 | 0.36 | 3.72 | 0.19 | 2.63 | 0.9903 (OK) | 272.6 | 2181 |
| `gen3c_4_g3_0_nor_sqrt_kfac` | 212.97 | 0.70 | 65.51 | 130.85 | 1.99 | 4.56 | 2.72 | 2.76 | 0.15 | 2.70 | 0.9953 (OK) | 150.3 | 1202 |
