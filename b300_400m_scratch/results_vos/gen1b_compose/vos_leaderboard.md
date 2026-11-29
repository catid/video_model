# ~400M Hybrid HyenaND+FA Video Object Segmentation (sVOS) Campaign Leaderboard

All throughput metrics use **strict harmonic steady-state rates** (`clips_per_step / mean_step_s`). All tables are grouped by `(phase, dataset_version)` and display both **Raw** and **EMA** Val Macro J&F (`gen1_arch`/`gen2_tune` ranked by **`max(Raw, EMA) J&F`**; `gen2_full`+ ranked by **Best EMA Val Macro J&F**).

## Headline Summary
- **Overall Leader:** `gen1b_iso_bal_1408_1to3_fnone_normuon` (`iso_bal_1408_1to3_fnone` / `NorMuon`, `392.5M` params, dataset `v4`)
  - **EMA Macro J&F:** **`28.31%`** | **Raw Macro J&F:** **`28.44%`** (J=`26.08%`, F=`30.53%`)
  - **Per-Dataset J&F:** `DAVIS17=39.98%` | `SA-V=17.59%` | `LVOS v2=27.36%` | `Occ F1=90.28%`
  - **Efficiency:** `wall=119.3s` (`470` steps), `133.7 clips/s` (`1070 fr/s`), `56.6 GiB` VRAM, `0` spikes
- **Integrity:** Total runs=`9` | Frozen Val SHA-256(s)=`['4484cfb5c484']` | Timing `sum_ratio <= 1.05`: **PASS (0 violations)**

## Phase `custom` — Dataset `v4` (9 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | Raw J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gen1b_iso_bal_1408_1to3_fnone_normuon` | `iso_bal_1408_1to3_fnone` (`392.5M`) | NorMuon | 119.3 | 470 | **28.31%** | 28.44% | 26.08% | 30.53% | 39.98% | 17.59% | 27.36% | 90.28% | 133.7 | 239.3 | 56.6 | 0 |
| 2 | `gen1b_iso_ws_2048_1to1_fnone_normuon` | `iso_ws_2048_1to1_fnone` (`393.7M`) | NorMuon | 117.8 | 535 | **27.64%** | 27.82% | 25.30% | 29.99% | 39.94% | 16.82% | 26.17% | 90.28% | 153.3 | 208.8 | 50.2 | 0 |
| 3 | `gen1b_iso_mid_1792_l12_1to1_fnone_normuon` | `iso_mid_1792_l12_1to1_fnone` (`398.6M`) | NorMuon | 117.6 | 464 | **27.40%** | 27.46% | 25.25% | 29.54% | 38.93% | 17.21% | 26.06% | 90.28% | 133.8 | 239.2 | 55.2 | 0 |
| 4 | `gen1b_iso_ws_2048_1to1_swiglu_fnone_normuon` | `iso_ws_2048_1to1_swiglu_fnone` (`393.7M`) | NorMuon | 119.0 | 526 | **27.20%** | 27.20% | 24.97% | 29.43% | 39.00% | 16.61% | 25.98% | 90.28% | 149.2 | 214.5 | 50.2 | 0 |
| 5 | `gen1b_iso_bal_1408_1to1_fnone_normuon` | `iso_bal_1408_1to1_fnone` (`393.4M`) | NorMuon | 118.4 | 445 | **26.41%** | 26.25% | 24.14% | 28.68% | 37.92% | 16.16% | 25.15% | 90.28% | 127.8 | 250.3 | 59.0 | 0 |
| 6 | `gen1b_iso_bal_1408_1to1_relu2_fnone_normuon` | `iso_bal_1408_1to1_relu2_fnone` (`393.4M`) | NorMuon | 117.8 | 451 | **26.17%** | 26.30% | 24.18% | 28.16% | 37.38% | 16.21% | 24.92% | 90.28% | 130.5 | 245.2 | 59.0 | 0 |
| 7 | `gen1b_anchor_iso_bal_1408_1to1_normuon` | `iso_bal_1408_1to1` (`394.4M`) | NorMuon | 118.0 | 357 | **25.57%** | 25.63% | 23.54% | 27.59% | 35.81% | 15.45% | 25.44% | 90.28% | 103.9 | 308.1 | 67.9 | 0 |
| 8 | `gen1b_anchor_iso_bal_1408_all_fa_normuon` | `iso_bal_1408_all_fa` (`391.7M`) | NorMuon | 120.1 | 501 | **25.07%** | 25.36% | 22.97% | 27.18% | 35.34% | 14.97% | 24.91% | 90.28% | 141.4 | 226.2 | 54.2 | 0 |
| 9 | `gen1b_pyra_1to1_interleaved_normuon` | `pyra_1to1_interleaved` (`398.9M`) | NorMuon | 118.7 | 303 | **20.02%** | 19.91% | 18.48% | 21.56% | 28.12% | 15.61% | 16.33% | 90.28% | 89.2 | 358.9 | 78.3 | 0 |

## Step Timing Breakdown & Hook-Accounting Audit (`sum_ratio <= 1.05`)

| Run | Step (ms) | Data | Fwd | Bwd+AR | Opt Stats | Opt Decomp | Opt Apply | Opt Sync | Opt Aux | EMA | `sum_ratio` | Clips/s | Frames/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gen1b_iso_bal_1408_1to3_fnone_normuon` | 239.34 | 3.19 | 70.14 | 157.14 | 0.23 | 1.70 | 0.36 | 2.66 | 0.13 | 2.84 | 0.9962 (OK) | 133.7 | 1070 |
| `gen1b_iso_ws_2048_1to1_fnone_normuon` | 208.81 | 3.05 | 64.94 | 131.87 | 0.22 | 1.90 | 0.34 | 2.59 | 0.13 | 2.84 | 0.9957 (OK) | 153.3 | 1226 |
| `gen1b_iso_mid_1792_l12_1to1_fnone_normuon` | 239.24 | 3.10 | 73.51 | 153.65 | 0.23 | 1.80 | 0.32 | 2.66 | 0.13 | 2.91 | 0.9962 (OK) | 133.8 | 1070 |
| `gen1b_iso_ws_2048_1to1_swiglu_fnone_normuon` | 214.53 | 3.09 | 66.19 | 136.17 | 0.22 | 2.04 | 0.35 | 2.57 | 0.14 | 2.85 | 0.9959 (OK) | 149.2 | 1193 |
| `gen1b_iso_bal_1408_1to1_fnone_normuon` | 250.31 | 3.03 | 75.74 | 162.86 | 0.22 | 1.62 | 0.35 | 2.58 | 0.13 | 2.84 | 0.9964 (OK) | 127.8 | 1023 |
| `gen1b_iso_bal_1408_1to1_relu2_fnone_normuon` | 245.25 | 3.03 | 75.17 | 158.48 | 0.22 | 1.59 | 0.34 | 2.53 | 0.13 | 2.84 | 0.9963 (OK) | 130.5 | 1044 |
| `gen1b_anchor_iso_bal_1408_1to1_normuon` | 308.09 | 2.97 | 91.18 | 205.40 | 0.22 | 1.54 | 0.34 | 2.45 | 0.19 | 2.86 | 0.9970 (OK) | 103.9 | 831 |
| `gen1b_anchor_iso_bal_1408_all_fa_normuon` | 226.24 | 3.38 | 64.00 | 149.71 | 0.23 | 1.80 | 0.38 | 2.88 | 0.09 | 2.82 | 0.9960 (OK) | 141.4 | 1132 |
| `gen1b_pyra_1to1_interleaved_normuon` | 358.92 | 3.03 | 113.42 | 234.06 | 0.24 | 1.29 | 0.46 | 2.25 | 0.32 | 2.89 | 0.9974 (OK) | 89.2 | 713 |
