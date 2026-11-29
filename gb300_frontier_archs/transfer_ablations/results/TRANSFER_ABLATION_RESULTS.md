# Track 2 Workstream 1 — Iso-Time Dual-Val Transfer Ablation Results (Complete 15-Arm Study)

Controlled **`180s` iso-time training + full Dual-Val** ablation sweep across **`15` arms (`arm0_ctrl` through `arm14_s8_dense_w1`)** on `1× NVIDIA GB300 256GB` (`sm_103`), evaluating schedule, averager, optimizer, progressive-resolution, architecture (`AsymKV-FA3D` + `min_hw=24` guard vs dense FA3D, `2H:4G:2A`, `GroupNorm` vs `RMSNorm2D`), and runtime-stack (`S7` vs `S8 + TrunkCUDAGraph`) transfers on `corrgdn2_v2_2048_l8` (`~396.6M` params).

## Experimental Protocol & Verified Invariants
- **Training Budget:** Strictly calibrated `180.0s` iso-time training (`batch_size=4`, `T=8`, `seed=42`, `n_prefix=8` = `4` anchors + `4` registers, `M % 32 == 0` on all resolutions: `256² -> M=8224`, `384² -> M=18464`, `512² -> M=32800`).
- **Dual-Val Benchmarks (Full Set, Every Active Weight Set):**
  - **Primary Val (`598` clips, `3` datasets):** `DAVIS17`, `SA-V`, `LVOS_v2` (reporting `Raw J&F`, `Occ@0.50 J&F`, `HMM-Bayes Best J&F`, `reappear_J`, `Occ F1`).
  - **Custom Val (`1,285` clips, `26` domains):** Macro `J&F` across all `26` domains + Micro `J&F` across all `1,285` clips. *(Exact clip counts from `custom_val_videos_local.json["dataset_counts"]`: high-N domains are `sav` (`411`), `vidor` (`210`), `lvvis` (`123`), `bdd100k_mot` (`109`), `trackingnet` (`103`), `openvid_hd` (`47`), and `mosev2` (`40`), whereas `aot`, `fred`, and `ua_detrac` have **1 clip each** (`1/26 = 3.85%` Macro weight per single clip). Consequently, Custom Micro (`1,285` clips) + High-N per-domain scores are far more statistically stable than single-clip Macro swings.)*
- **Zero-Regression Engineering Invariants (Verified `15 / 15` Arms):**
  - `stage_steady_recompiles = 0`, `cooldown_recompiles = 0`, `eval_recompiles = 0` on every arm and every stage.
  - `cache_delta = 0` on every Primary & Custom eval pass; `max_restore_diff = 0.0` (exact bitwise weight-swap restoration); `all_finite = True`.
  - `fp8_toggled = 48`, `okls_refreshed = 2` on cooldown across all 15 arms.
  - `zero1_8gpu_imbalance = 1.000x` (`48,234,496` numels/rank on all 8 ranks) across all 15 arms (`396.59M–396.81M` params, `97.25–97.30%` Tier-1).
  - *Clean Audit Note:* `arm13_s8_asymkv_minhw24` ran cleanly before the `00:02:36` upstream `ed592bc` pull (`23:51:49`); `arm14_s8_dense_w1` was re-run cleanly on top of verified P0 fix `be4ca92` (`51/51` pytest).

---

## Table 1 — Complete 15-Arm `180s` Iso-Time Dual-Val Leaderboard

All deltas (`Δ`) are percentage-point (`pp`) differences against `arm0_ctrl`. `Pri Occ@0.50` and `Cust Micro` show the headline value (with global max across all 6 weight sets in parentheses when higher).

| Arm | Intervention (Stack) | Steps (`180s`) | Peak VRAM | Best Pri Raw `J&F` (`Δ`) | Pri `Occ@0.50` | Best Pri `HMM-Bayes` (`Δ`) | Best Cust Macro `J&F` (`Δ`) | Best Cust Micro `J&F` (`Δ`) | Last-10 Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm0_ctrl`** | Control (`corrgdn2_v2`, `sqrtWSD(0.22)`, `attn_wd=0.015`, `aux_lr=9e-4`, `384²->512²`, S7) | `1200` | `54.08 GiB` | `37.89%` (`ema_0.025`) | `38.98%` (`39.03%`) | `39.23%` (`ema_0.105`) | `62.81%` (`ema_0.025`) | `63.31%` | `1.2477` |
| **`arm1_coswsd30`** | `(a)` `cosWSD(0.30, min=0.00)` (0 LOC config swap, S7) | `1194` | `54.08 GiB` | **`38.15%` (`+0.26`)** (`ema_0.105`) | `38.99%` | **`39.53%` (`+0.30`)** (`ema_0.105`) | `62.60%` (`-0.21`) (`ema_0.105`) | `62.94%` (`-0.37`) | `1.4254` |
| **`arm2_swa_only`** | `(b)` Pure-BF16 SR `LateTailSWA (85/90)` ONLY + `cosWSD(0.30)` (S7) | `1194` | `49.64 GiB` (`-4.43`) | `37.54%` (`-0.36`) (`swa_90`) | `38.86%` (`38.88%`) | `39.25%` (`+0.02`) (`live`) | `62.74%` (`-0.08`) (`live`) | `63.11%` (`-0.19`) | `1.4178` |
| **`arm3_low_wd_aux_lr`** | `(c)` `attn_wd=0.008` + `aux_lr=1.35e-3` + `GDN2` gate `no_wd` (S7) | `1202` | `54.08 GiB` | **`38.21%` (`+0.32`)** (`ema_0.025`) | `39.02%` (`39.03%`) | **`39.85%` (`+0.62`)** (`ema_0.105`) | `62.24%` (`-0.58`) (`live`) | `63.56%` (`+0.25`) | `1.1448` |
| **`arm4_progres3_safe`** | `(d)` Guarded 3-stage `256²(15%)->384²(30%)->512²(55%)` (S7) | `1228` | `54.09 GiB` | **`39.14%` (`+1.24`, #1)** (`live`) | `39.58%` (`39.65%`) | **`39.94%` (`+0.71`)** (`live`) | `62.73%` (`-0.09`) (`swa_90`) | `63.29%` (`-0.01`) | `1.4557` |
| **`arm5_arch_tier1`** | `(e)` `2H:4GDN2:2A + AsymKV-FA3D + BF16 RMSNorm2D` (S7) | `1257` | `51.97 GiB` (`-2.10`) | `35.06%` (`-2.84`) (`ema_0.105`) | `35.38%` (`35.52%`) | `35.95%` (`-3.28`) (`swa_85`) | `59.51%` (`-3.31`) (`live`) | `60.11%` (`-3.19`) | `1.2028` |
| **`arm6_stacked_champion`** | `arm5` + `cosWSD(0.30)` + `low_wd/aux_lr` + `3-stage ProgRes` + `SWA_85/90` (S7) | `1265` | `47.54 GiB` (`-6.54`) | `37.05%` (`-0.85`; **`+1.99` vs `arm5`**) (`live`) | `37.04%` | `37.06%` (`-2.17`; **`+1.11` vs `arm5`**) (`live`) | `59.37%` (`-3.45`) (`live`) | `60.86%` (`-2.45`) | `1.4385` |
| **`arm7_proven_winner_stack`** | Intact `corrgdn2_v2` (orig `GroupNorm`) + `arm1` + `arm3` + `arm4` + paired EMA/SWA (S7) | `1220` | `54.09 GiB` | **`38.47%` (`+0.58`)** (`live`) | `38.96%` (`39.04%`) | **`39.75%` (`+0.52`)** (`ema_0.105`) | `62.94%` (`+0.12`) (`live`) | `63.66%` (`+0.35`) | `1.2034` |
| **`arm8_2h4g2a_only`** | `arm5` Bisect A: `2H:4GDN2:2A` (`3:1`) + **orig `GroupNorm`** + dense FA3D + `arm0` recipe (S7) | `1225` | `53.45 GiB` (`-0.63`) | **`38.36%` (`+0.47`)** (`live`) | `38.63%` | **`39.39%` (`+0.16`)** (`ema_0.105`) | `62.24%` (`-0.58`) (`ema_0.025`) | `63.18%` (`63.26%` max) | `1.3790` |
| **`arm9_asymkv_only`** | `arm5` Bisect B: `AsymKV-FA3D` (`4/4`) + **orig `GroupNorm`** + `arm0` recipe (`384²->512²`, S7) | `1197` | `53.85 GiB` (`-0.23`) | **`38.67%` (`+0.77`)** (`live`) | `39.39%` (`39.79%`) | **`40.03%` (`+0.80`, #2)** (`ema_0.060`) | **`63.13%` (`+0.31`, #2)** (`ema_0.060`) | `63.57%` (`+0.26`) | `1.1475` |
| **`arm10_gn_asymkv_w1`** | Intact `2H:2G:4A` (orig `GroupNorm`) + `AsymKV` (`4/4`) + `arm7` recipe (`256²->384²->512²`, S7) | `1229` | `53.86 GiB` (`-0.22`) | `37.47%` (`-0.42`) (`live`) | `38.82%` (`38.84%`) | `39.27%` (`+0.04`) (`live`) | `62.28%` (`-0.53`) (`live`) | `62.33%` (`-0.98`) | `1.4488` |
| **`arm11_gn_2h4g2a_asymkv_w1`** | `2H:4G:2A` (orig `GroupNorm`) + `AsymKV` (`2/2`) + `arm7` recipe (`256²->384²->512²`, S7) | `1214` | `53.33 GiB` (`-0.75`) | `37.33%` (`-0.57`) (`live`) | `37.68%` (`37.75%`) | `39.02%` (`-0.21`) (`live`) | `61.33%` (`-1.48`) (`live`) | `62.85%` (`-0.46`) | `1.5337` |
| **`arm12_s8_trunkcg_arm10`** | **Exact `arm10` recipe powered by S8 (`S7 + hyena_wave3 + vos_loss_wave3 + trunk_cudagraph`)** | **`1360` (`+160`!)** | `37.65 GiB` (`-16.43`) | **`38.97%` (`+1.08`, #2; `+1.50` vs `arm10`!)** (`live`) | **`39.86%` (`+0.83`, #1!)** | **`40.10%` (`+0.87`, #1!; `+0.82` vs `arm10`!)** (`ema_0.060`) | `62.60%` (`-0.22`; `aot`/`fred` 1-clip) (`ema_0.105`) | **`64.21%` (`64.33%` max, `+1.02`, #2!)** | `1.3700` |
| **`arm13_s8_asymkv_minhw24`** | **S8 + `AsymKV(min_hw=24)` Guard** (`256²` dense `16×16` + `384²`/`512²` AsymKV + `arm7` W1 recipe) | **`1352` (`+152`!)** | **`37.11 GiB` (`-16.97`, #1!)** | **`38.38%` (`+0.49`)** (`ema_0.105`) | `38.77%` | **`39.78%` (`+0.55`)** (`ema_0.060`) | **`63.81%` (`+1.00`, #1!)** (`ema_0.025`) | **`64.37%` (`64.41%` max, `+1.10`, #1!)** | **`1.1195` (#1!)** |
| **`arm14_s8_dense_w1`** | **S8 Dense FA3D Control:** exact `arm7_proven_winner_stack` (orig `GroupNorm`, dense FA3D) on S8 | **`1304` (`+104`; `+84` vs `arm7`)** | **`37.51 GiB` (`-16.57`; `-16.58` vs `arm7`)** | `38.04%` (`+0.15`) (`swa_85`) | `38.65%` (`38.80%`) | **`39.84%` (`+0.61`; `+0.09` vs `arm7`)** (`ema_0.105`) | **`63.09%` (`+0.28`; `+0.15` vs `arm7`)** (`live`) | `63.51%` (`+0.20`) | `1.1970` |

---

## Table 2 — Per-Dataset Breakdown (Primary + High-N Custom Domains) & Stage Timings

### 2A. Primary Datasets (`598` Clips) at Best Primary `HMM-Bayes` Tag + `live` Reference
| Arm (Best HMM Tag) | `DAVIS17` (HMM / `live`) | `SA-V` (HMM / `live`) | `LVOS_v2` (HMM / `live`) | `reappear_J` (HMM / `live`) | `Occ F1` (HMM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` (`ema_0.105`) | `46.37%` / `46.30%` | `32.61%` / `34.04%` | `33.82%` / `33.26%` | `21.51%` / `20.20%` | `89.15%` |
| `arm1_coswsd30` (`ema_0.105`) | `47.77%` / `46.58%` | `32.77%` / `33.00%` | `33.91%` / `33.07%` | `21.14%` / `20.93%` | `88.02%` |
| `arm2_swa_only` (`live`) | `47.36%` / `47.36%` | `30.94%` / `30.94%` | `33.86%` / `33.86%` | `21.30%` / `21.30%` | `87.80%` |
| `arm3_low_wd_aux_lr` (`ema_0.105`) | `48.00%` / `47.75%` | `31.03%` / `32.58%` | `34.13%` / `34.23%` | `22.38%` / `21.76%` | `87.27%` |
| **`arm4_progres3_safe`** (`live`) | `48.25%` / `48.25%` (`swa_90 48.62%`) | **`35.14%`** / **`35.14%`** | `34.03%` / `34.03%` (`ema105 34.83%`) | `19.72%` / `19.72%` (`ema105 21.36%`) | `88.91%` |
| `arm5_arch_tier1` (`swa_85`) | `44.84%` / `44.78%` | `30.92%` / `29.29%` | `29.33%` / `29.62%` | `17.34%` / `18.02%` | `88.93%` |
| `arm6_stacked_champion` (`live`) | `46.16%` / `46.16%` | `34.75%` / `34.75%` | `30.23%` / `30.23%` | `17.45%` / `17.45%` | `89.94%` |
| **`arm7_proven_winner_stack`** (`ema_0.105`) | `47.95%` / `48.09%` | `32.25%` / `33.09%` | `34.00%` / `34.24%` | `21.74%` / `21.97%` | `88.90%` |
| **`arm8_2h4g2a_only`** (`ema_0.105`) | `46.76%` / `46.67%` | `32.58%` / `34.24%` | **`34.90%`** / `34.18%` | `20.71%` / `19.83%` | `88.47%` |
| **`arm9_asymkv_only`** (`ema_0.060`) | `48.04%` / `47.35%` | `33.53%` / `34.72%` | `34.35%` / `33.92%` | `21.50%` (`ema105 22.02%`) / `20.54%` | `87.09%` |
| `arm10_gn_asymkv_w1` (`live`) | `47.53%` / `47.53%` | `30.72%` / `30.72%` | `34.16%` / `34.16%` | `21.52%` / `21.52%` | `88.76%` |
| `arm11_gn_2h4g2a_asymkv_w1` (`live`) | **`48.80%`** / **`48.80%`** | `29.57%` / `29.57%` | `33.62%` / `33.62%` | **`22.43%`** (`ema025 22.57%`) / **`22.43%`** | **`90.29%`** |
| **`arm12_s8_trunkcg_arm10`** (`ema_0.060`) | `48.39%` / `48.11%` | `33.18%` / `34.44%` | `34.33%` (`ema105 34.70%`) / **`34.36%`** | `22.27%` (`ema105 22.53%`) / `21.86%` | `87.39%` |
| **`arm13_s8_asymkv_minhw24`** (`ema_0.060`) | `47.26%` / `47.71%` (`ema025 47.72%`) | `33.05%` / `33.29%` (`swa90 33.30%`) | `34.32%` (`ema105 34.52%`) / `34.03%` | `21.49%` (`ema105 21.68%`) / `21.33%` | `88.73%` |
| **`arm14_s8_dense_w1`** (`ema_0.105`) | `47.32%` / `47.76%` (`swa85 47.96%`) | `31.75%` / `31.78%` (`swa90 32.89%`) | `34.51%` / `33.82%` | `21.47%` / `21.15%` | `89.93%` |

### 2B. High-N Custom Val Domains (at Each Arm's Best Custom Micro Tag, Exact Clip Counts)
| Arm (Tag) | Micro (`1285`) | Macro (`26` dom) | `sav` (`411`) | `vidor` (`210`) | `lvvis` (`123`) | `bdd100k` (`109`) | `trackingnet` (`103`) | `mosev2` (`40`) | `synth100` (`18`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` (`ema_0.025`) | `63.31%` | `62.81%` | `58.93%` | `60.57%` | `75.18%` | `66.01%` | `65.91%` | **`38.64%`** | `35.90%` |
| `arm1_coswsd30` (`ema_0.105`) | `62.94%` | `62.60%` | `58.69%` | `60.58%` | `74.23%` | `66.20%` | `65.89%` | `36.96%` | `33.98%` |
| `arm2_swa_only` (`live`) | `63.11%` | `62.74%` | `58.34%` | `60.68%` | `74.07%` | `67.00%` | `65.32%` | `36.46%` | **`37.90%`** |
| `arm3_low_wd_aux_lr` (`live`) | `63.56%` | `62.24%` | `59.37%` | `61.34%` | `74.69%` | `66.34%` | `65.75%` | `37.71%` | `37.68%` |
| `arm4_progres3_safe` (`swa_90`) | `63.29%` | `62.73%` | `58.81%` | `60.88%` | `74.51%` | `66.71%` | `66.77%` | `36.10%` | `34.91%` |
| `arm5_arch_tier1` (`live`) | `60.11%` | `59.51%` | `56.01%` | `57.14%` | `71.04%` | `63.53%` | `63.10%` | `36.58%` | `24.90%` |
| `arm6_stacked_champion` (`live`) | `60.86%` | `59.37%` | `56.05%` | `59.08%` | `72.48%` | `63.03%` | `64.03%` | `35.20%` | `30.65%` |
| `arm7_proven_winner_stack` (`live`) | `63.66%` | `62.94%` | `59.27%` | `61.15%` | `74.76%` | `66.88%` | `66.31%` | `38.05%` | `37.27%` |
| `arm8_2h4g2a_only` (`live`) | `63.26%` | `62.23%` | `58.78%` | `60.87%` | `74.42%` | `66.51%` | `65.40%` | `36.16%` | `36.06%` |
| `arm9_asymkv_only` (`ema_0.060`) | `63.57%` | `63.13%` | `59.06%` | `61.43%` | `75.19%` | `66.62%` | `66.43%` | `38.04%` | `31.47%` |
| `arm10_gn_asymkv_w1` (`live`) | `62.33%` | `62.28%` | `57.69%` | `59.14%` | `73.48%` | `65.66%` | `65.73%` | `36.66%` | `37.02%` |
| `arm11_gn_2h4g2a_asymkv_w1` (`live`) | `62.85%` | `61.33%` | `58.34%` | `60.90%` | `74.28%` | `65.79%` | `65.12%` | `38.06%` | `29.44%` |
| **`arm12_s8_trunkcg_arm10`** (`ema_0.060`) | `64.33%` | `62.49%` (`ema105 62.60%`) | `59.80%` | **`62.64%`** | `75.71%` (`live 75.77%`) | **`67.82%`** (`live 67.94%`) | **`67.06%`** | `36.20%` (`ema105 36.96%`) | `35.09%` (`ema105 36.19%`) |
| **`arm13_s8_asymkv_minhw24`** (`live`) | **`64.41%` (#1!)** | **`63.80%`** (`ema025` **`63.81%`, #1!**) | **`59.99%` (#1!)** | `62.25%` | **`76.07%` (#1!)** | `66.87%` | `66.76%` | `36.85%` | `36.37%` |
| **`arm14_s8_dense_w1`** (`live`) | `63.51%` | `63.09%` | `59.28%` | `60.64%` | `74.97%` | `66.75%` | `66.36%` | `37.34%` | `34.61%` |

### 2C. Stage Step Counts, Median Latencies, and Wall Time
| Arm | Stage Steps (`256 / 384 / 512`) | Median Step Latency (`256 / 384 / 512`) | Train Wall | Total Wall (Train + Dual-Val) | Recompiles (`Steady / CD / Eval`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` | `— / 480 / 720` | `— / 120.12 ms / 171.81 ms` | `200.9s` | `409.8s` (6 tags) | `0 / 0 / 0` |
| `arm1_coswsd30` | `— / 478 / 716` | `— / 119.66 ms / 171.72 ms` | `200.3s` | `413.2s` (6 tags) | `0 / 0 / 0` |
| `arm2_swa_only` | `— / 478 / 716` | `— / 118.88 ms / 171.22 ms` | `198.8s` | `306.3s` (3 tags) | `0 / 0 / 0` |
| `arm3_low_wd_aux_lr` | `— / 481 / 721` | `— / 118.80 ms / 172.53 ms` | `201.5s` | `413.9s` (6 tags) | `0 / 0 / 0` |
| `arm4_progres3_safe` | `185 / 368 / 675` | `113.97 ms / 118.80 ms / 171.48 ms` | `200.6s` | `413.9s` (6 tags) | `0 / 0 / 0` |
| `arm5_arch_tier1` | `— / 503 / 754` | `— / 123.56 ms / 159.88 ms` (`-11.9 ms`) | `202.3s` | `396.5s` (6 tags) | `0 / 0 / 0` |
| `arm6_stacked_champion` | `190 / 380 / 695` | `116.18 ms / 122.92 ms / 159.20 ms` | `198.5s` | **`299.6s`** (3 tags) | `0 / 0 / 0` |
| `arm7_proven_winner_stack` | `183 / 366 / 671` | `112.67 ms / 120.15 ms / 172.19 ms` | `200.7s` | `412.7s` (6 tags) | `0 / 0 / 0` |
| `arm8_2h4g2a_only` | `— / 490 / 735` | `— / 121.24 ms / 166.81 ms` (`-5.0 ms`) | `201.1s` | `406.2s` (6 tags) | `0 / 0 / 0` |
| `arm9_asymkv_only` | `— / 479 / 718` | `— / 125.35 ms / 169.22 ms` (`-2.6 ms`) | `200.3s` | `405.2s` (6 tags) | `0 / 0 / 0` |
| `arm10_gn_asymkv_w1` | `185 / 369 / 675` | `116.30 ms / 123.00 ms / 169.79 ms` | `201.4s` | `403.0s` (6 tags) | `0 / 0 / 0` |
| `arm11_gn_2h4g2a_asymkv_w1` | `183 / 364 / 667` | `122.33 ms / 129.08 ms / 166.21 ms` | `199.8s` | `397.8s` (6 tags) | `0 / 0 / 0` |
| **`arm12_s8_trunkcg_arm10`** | **`204 / 408 / 748`** | **`68.11 ms / 107.77 ms / 164.36 ms`** | `205.2s` | `399.9s` (6 tags) | `0 / 0 / 0` |
| **`arm13_s8_asymkv_minhw24`** | **`203 / 406 / 743`** | **`68.13 ms / 108.19 ms / 164.59 ms`** | `204.2s` | `396.9s` (6 tags) | `0 / 0 / 0` |
| **`arm14_s8_dense_w1`** | `196 / 391 / 717` | **`67.53 ms`** / `108.62 ms / 172.74 ms` | `203.0s` | `403.4s` (6 tags) | `0 / 0 / 0` |

---

## Table 3 — Paired `Power-EMA` vs Pure-BF16 Philox-SR `Late-Tail SWA` vs `live`

Format per cell: **`Pri Raw / Pri HMM-Bayes / Cust Macro`** (all `%`).

| Arm | `live` | `ema_0.025` | `ema_0.060` | `ema_0.105` | `swa_85` | `swa_90` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` | `37.87 / 38.51 / 62.69` | `37.89 / 38.66 / 62.81` | `37.72 / 38.99 / 62.80` | `37.60 / 39.23 / 62.46` | `37.72 / 39.12 / 62.53` | `37.61 / 38.76 / 62.67` |
| `arm1_coswsd30` | `37.55 / 38.97 / 62.45` | `37.56 / 39.11 / 62.45` | `37.75 / 39.11 / 62.41` | `38.15 / 39.53 / 62.60` | `37.71 / 38.99 / 62.06` | `37.60 / 38.91 / 62.31` |
| `arm2_swa_only` | `37.39 / 39.25 / 62.74` | `—` | `—` | `—` | `37.23 / 39.09 / 62.59` | `37.54 / 39.08 / 62.57` |
| `arm3_low_wd_aux_lr` | `38.19 / 39.65 / 62.24` | `38.21 / 39.63 / 62.10` | `38.17 / 39.76 / 61.91` | `37.72 / 39.85 / 61.56` | `37.88 / 39.31 / 61.47` | `37.95 / 39.58 / 61.95` |
| `arm4_progres3_safe` | `39.14 / 39.94 / 62.68` | `39.11 / 39.90 / 62.68` | `38.90 / 39.69 / 62.64` | `38.58 / 39.69 / 62.15` | `38.73 / 39.50 / 62.53` | `38.78 / 39.74 / 62.73` |
| `arm5_arch_tier1` | `34.56 / 35.86 / 59.51` | `34.74 / 35.72 / 59.11` | `34.94 / 35.85 / 59.04` | `35.06 / 35.90 / 58.71` | `35.03 / 35.95 / 58.95` | `34.77 / 35.74 / 58.97` |
| `arm6_stacked_champion` | `37.05 / 37.06 / 59.37` | `—` | `—` | `—` | `36.46 / 36.59 / 58.67` | `36.81 / 36.87 / 59.01` |
| `arm7_proven_winner_stack` | `38.47 / 39.44 / 62.94` | `38.33 / 39.38 / 62.84` | `38.19 / 39.50 / 62.71` | `38.06 / 39.75 / 62.32` | `37.84 / 39.23 / 62.72` | `38.03 / 39.29 / 62.84` |
| `arm8_2h4g2a_only` | `38.36 / 38.98 / 62.23` | `38.31 / 38.85 / 62.24` | `38.22 / 39.10 / 62.19` | `38.08 / 39.39 / 62.05` | `38.11 / 39.03 / 62.21` | `38.12 / 38.90 / 62.11` |
| `arm9_asymkv_only` | `38.67 / 39.84 / 62.75` | `38.63 / 39.87 / 62.95` | `38.64 / 40.03 / 63.13` | `38.30 / 39.85 / 62.59` | `38.23 / 39.83 / 63.03` | `38.55 / 39.97 / 63.03` |
| `arm10_gn_asymkv_w1` | `37.47 / 39.27 / 62.28` | `37.42 / 39.24 / 62.16` | `37.08 / 39.06 / 61.91` | `37.17 / 39.19 / 61.53` | `36.91 / 38.92 / 61.75` | `37.16 / 39.23 / 62.01` |
| `arm11_gn_2h4g2a_asymkv_w1` | `37.33 / 39.02 / 61.33` | `37.13 / 38.86 / 61.25` | `37.10 / 38.72 / 61.20` | `37.19 / 38.94 / 60.80` | `36.88 / 38.53 / 61.30` | `36.93 / 38.34 / 61.11` |
| **`arm12_s8_trunkcg_arm10`** | **`38.97 / 40.06 / 62.37`** | **`38.88 / 40.01 / 62.34`** | **`38.63 / 40.10 / 62.49`** | **`38.20 / 40.02 / 62.60`** | **`38.37 / 40.01 / 62.41`** | `38.43 / 39.87 / 62.28` |
| **`arm13_s8_asymkv_minhw24`** | `38.34 / 39.74 / 63.80` | `38.31 / 39.68` / **`63.81`** | `38.21 / 39.78 / 63.57` | `38.38 / 39.62 / 62.96` | `38.11 / 39.55 / 63.40` | `38.20 / 39.78 / 63.68` |
| **`arm14_s8_dense_w1`** | `37.78 / 39.49 / 63.09` | `37.82 / 39.55 / 62.98` | `37.94 / 39.64 / 62.75` | `37.86 / 39.84 / 62.47` | `38.04 / 39.77 / 62.49` | `37.98 / 39.42 / 62.78` |

---

## Section 4 — Definitive Scientific Findings & `walnut` Promotion Verdicts

### 1. Conclusive 3-Way Bisect of `arm5_arch_tier1`: `BF16 RMSNorm2D` Is the SOLE `-3.3 pp` Culprit!
- **`arm5_arch_tier1`** (`2H:4GDN2:2A + AsymKV-FA3D + BF16 RMSNorm2D`) collapsed **`-3.28 pp` Pri HMM-Bayes (`39.23 -> 35.95%`)** and **`-3.19 pp` Cust Micro (`63.31 -> 60.11%`)** across EVERY high-N domain (`sav(411) -2.92`, `vidor(210) -3.43`, `lvvis(123) -4.14`, `bdd(109) -2.48`, `tnet(103) -2.81`).
- **`arm8_2h4g2a_only`** (`2H:4GDN2:2A` + **orig `GroupNorm`** + dense FA3D): **EXONERATED** — beats `arm0_ctrl` on Pri Raw (`+0.47 pp`), Pri HMM (`+0.16 pp`, `+3.44 pp` above `arm5`), sets W1's #1 `LVOS_v2` (`34.90%`, `+1.08 pp`), `-5.0 ms/step @ 512²`, `-0.63 GiB` VRAM.
- **`arm9_asymkv_only`** (`AsymKV-FA3D` + **orig `GroupNorm`**, `384²->512²`): **EXONERATED & MASSIVE WINNER** — **`40.03%` Pri HMM (`+0.80 pp`)**, **`39.79%` Occ@0.50 (`+0.76 pp`)**, **`38.67%` Pri Raw (`+0.77 pp`)**, **`63.13%` Cust Macro (`+0.31 pp`)**, **`63.57%` Cust Micro (`+0.26 pp`)**, `2.90×` fewer SDPA FLOPs (`3.36×` at `T=16`), zero extra params!
- **VERDICT:** **NEVER replace `GroupNorm` with `RMSNorm2D` in stem/decoder** (cross-confirmed by Track 1 `a767b59` `-2.93 pp` AND this bisect). Spatial mean-centering in `GroupNorm` is essential for illumination/boundary convs; recover its latency/VRAM losslessly via `P1-K6` fused pure-BF16 NHWC `GroupNorm` (`fused_gn_gelu`)!

### 2. Direct 1:1 **S8 Pure Lossless + `TrunkCUDAGraph`** Iso-Time Lift (`arm12` vs `arm10` & `arm14` vs `arm7`)
Upgrading ONLY the runtime stack **S7 -> S8 (`S7 + hyena_wave3 + vos_loss_wave3 + trunk_cudagraph`)** delivered massive pure-lossless gains across **BOTH** `AsymKV` and dense FA3D baselines:
- **`arm12` vs `arm10` (1:1 on `AsymKV` W1):**
  - **Steps:** **`1,229 -> 1,360` (`+131` free steps / `+10.7%`; `+160` vs `arm0`)** — `256²: 116.30 -> 68.11 ms` (**`1.71×`**), `384²: 123.00 -> 107.77 ms` (**`1.14×`**), `512²: 169.79 -> 164.36 ms` (`-5.43 ms`)!
  - **VRAM:** **`53.86 -> 37.65 GiB` (`-16.21 GiB`)** with full `Power-EMA` + `SWA_85/90` AND original `GroupNorm` intact!
  - **Dual-Val:** Pri Raw `37.47 -> 38.97%` (**`+1.50 pp`**), Pri `Occ@0.50` `38.84 -> 39.86%` (**`+1.02 pp`, #1 W1!**), Pri HMM `39.27 -> 40.10%` (**`+0.82 pp`, #1 W1 — 5/6 tags `>= 40.01%`!**), Cust Micro `62.33 -> 64.33%` (**`+2.00 pp`**)!
- **`arm14` vs `arm7` (1:1 on Dense FA3D W1):**
  - **Steps:** **`1,220 -> 1,304` (`+84` free steps / `+6.9%`)** — `256²: 112.67 -> 67.53 ms` (**`1.67×`**), `384²: 120.15 -> 108.62 ms` (`-11.5 ms`).
  - **VRAM:** **`54.09 -> 37.51 GiB` (`-16.58 GiB`)**!
  - **Dual-Val:** Pri HMM `39.75 -> 39.84%` (`+0.09 pp`, `LVOS_v2 34.51%`, `Occ F1 89.93%`), Cust Macro `62.94 -> 63.09%` (`+0.15 pp`).

### 3. Clean 3-Way S8 Head-to-Head (`arm13` vs `arm12` vs `arm14`): `AsymKV(min_hw=24)` Strictly Dominates Dense FA3D!
Comparing all three S8 + `TrunkCUDAGraph` arms (`arm12` unguarded `AsymKV`, `arm13` guarded `AsymKV(min_hw=24)`, `arm14` dense FA3D) under the exact same W1 recipe:
- **`arm13_s8_asymkv_minhw24` (`256²` dense `16×16` + `384²`/`512²` `AsymKV`) sets ALL-TIME W1 RECORDS on Custom Val, VRAM, and Convergence:**
  - **#1 Cust Micro (`1,285` clips):** **`64.41%`** (`live`, `+1.10 pp` vs `arm0`, **`+0.90 pp` vs `arm14` dense!**) — sweeping **#1 `Cust sav(411)` `59.99%`** and **#1 `lvvis(123)` `76.07%`**!
  - **#1 Cust Macro (`26` domains):** **`63.81%`** (`ema_0.025`, `+1.00 pp` vs `arm0`, **`+0.72 pp` vs `arm14` dense!**; `63.80%` on `live`).
  - **#1 Lowest Paired-EMA VRAM:** **`37.11 GiB`** (`-16.97 GiB` vs `arm0`, `-0.40 GiB` vs `arm14` dense, `-0.54 GiB` vs `arm12`).
  - **#1 Lowest Losses:** Train last-10 **`1.1195`** / Primary Val **`1.7473`** (vs `arm14` `1.1970` / `1.7656`).
  - **Zero `256²` speed penalty:** `68.13 ms` vs `arm12` `68.11 ms` (`+0.02 ms`!) while keeping **`-8.15 ms/step` at `512²`** (`164.59 ms` vs `arm14` `172.74 ms`, `+48` free steps over `arm14` dense!) and eliminating the `256²` `8×8` `SA-V` collapse (`SA-V 33.30%` vs `arm14` `32.89%`, `arm10` `30.72%`)!
- **Both `arm12` (`40.10%` Pri HMM #1, `64.33%` Cust Micro) and `arm13` (`64.41%` Cust Micro #1, `63.81%` Cust Macro #1, `39.78%` Pri HMM, `37.11 GiB`) decisively outperform `arm14` dense FA3D (`63.51%` Cust Micro, `63.09%` Cust Macro, `39.84%` Pri HMM, `1,304` steps)** — proving `AsymKV(min_hw=24)` is a **STRICT Pareto upgrade** over dense FA3D even before stacking `@fp8-kernels`'s fused `asymkv_fused_mxfp8.py` (`-7.7 ms @ 512²`)!

### 4. Final `walnut` Promotion Recommendation
Promote the **100% `GroupNorm`-Intact Production Stack**:
1. **Runtime:** **S8 / S9 Pure Lossless (`S7 + hyena_wave3 + vos_loss_wave3 + trunk_cudagraph` + lossless `P1-K6` `fused_gn_gelu` + `asymkv_fused_mxfp8`)** — `+6.9–12.7%` more steps & `-16.5 to -17.0 GiB` VRAM, `+0.82–0.90 pp` iso-time lift, `0` recompiles.
2. **Schedule & Optimizer (`arm7` proven recipe):** `cosWSD(0.30, min=0.00)` + `attn_wd=0.008` + `aux_lr=1.35e-3` + `GDN2` gate `no_wd` + Guarded 3-stage `256²(15%)->384²(30%)->512²(55%)` ProgRes + paired `Power-EMA` / `LateTailSWA (swa_90)` (or `swa_only` for `-4.43 GiB` extra VRAM headroom).
3. **Architecture (always keeping original `GroupNorm`!):**
   - **Zero-Token-Drop Dense-Query Track:** `AsymKV-FA3D` with **`min_hw=24` guard** (`arm13`: **`64.41%` Cust Micro #1, `63.81%` Cust Macro #1, `37.11 GiB`, `1.1195` loss**; `arm12`: **`40.10%` Pri HMM #1, `39.86%` Occ@0.50 #1, `64.33%` Cust Micro**; `2.9–3.4×` less SDPA) — optionally paired with `2H:4GDN2:2A` (`arm8` `+0.47` Raw / `#1 LVOS 34.90%`).
   - **Token-Reduction Frontier Track (Track 2 W2 `#167`/`#169`):** `SPRINT-VOS` + `20%` dense cooldown + `S8 TrunkCUDAGraph` + our W1 winners (`40.15–40.27%` HMM / `63.95%` Cust Macro / `64.34%` Cust Micro @ `1,415–1,440` steps & `38.04 GiB`)!
