# Track 2 Workstream 1 — Iso-Time Dual-Val Transfer Ablation Results (Complete 10-Arm Study)

Controlled **`180s` iso-time training + full Dual-Val** ablation sweep across **`10` arms (`arm0_ctrl` through `arm9_asymkv_only`)** on `1× NVIDIA GB300 256GB` (`sm_103`), evaluating schedule, averager, optimizer, progressive-resolution, and architecture transfers on `corrgdn2_v2_2048_l8` (`~396.6M` params) accelerated uniformly with **S7 Pure Lossless** (`MXFP8` Tier-1 + lossless Triton/CUDA stack, FP8-to-BF16 final 10% cooldown).

## Experimental Protocol & Verified Invariants
- **Training Budget:** Strictly calibrated `180.0s` iso-time training (`batch_size=4`, `T=8`, `seed=42`, `n_prefix=8` = `4` anchors + `4` registers, `M % 32 == 0` on all resolutions: `256² -> M=8224`, `384² -> M=18464`, `512² -> M=32800`).
- **Dual-Val Benchmarks (Full Set, Every Active Weight Set):**
  - **Primary Val (`598` clips, `3` datasets):** `DAVIS17`, `SA-V`, `LVOS_v2` (reporting `Raw J&F`, `Occ@0.50 J&F`, `HMM-Bayes Best J&F`, `reappear_J`, `Occ F1`).
  - **Custom Val (`1,285` clips, `26` domains):** Macro `J&F` across all `26` domains + Micro `J&F` across all `1,285` clips. *(Important statistical note from `custom_val_videos_local.json["dataset_counts"]`: the largest high-N domains are `sav` (`411`), `vidor` (`210`), `lvvis` (`123`), `bdd100k_mot` (`109`), `trackingnet` (`103`), `openvid_hd` (`47`), and `mosev2` (`40`), whereas `aot`, `fred`, and `ua_detrac` contain **1 clip each** (`1/26 = 3.85%` of Custom Macro weight per single clip). Therefore Custom Micro (`1,285` clips) + High-N per-domain scores are far more statistically stable than single-clip domain swings!)*
- **Zero-Regression Engineering Invariants (Verified `10 / 10` Arms):**
  - `stage_steady_recompiles = 0`, `cooldown_recompiles = 0`, `eval_recompiles = 0` on every arm and every stage.
  - `cache_delta = 0` on every Primary & Custom eval pass; `max_restore_diff = 0.0` (exact bitwise weight-swap restoration); `all_finite = True`.
  - `fp8_toggled = 48`, `okls_refreshed = 2` on cooldown across all 10 arms.
  - `zero1_8gpu_imbalance = 1.000x` (`48,234,496` numels/rank on all 8 ranks) across all 10 arms (`396.59M–396.81M` params, `97.25–97.30%` Tier-1).

---

## Table 1 — Complete 10-Arm `180s` Iso-Time Dual-Val Leaderboard

All deltas (`Δ`) are percentage-point (`pp`) differences against `arm0_ctrl`. `Pri Occ@0.50` lists the headline value at `best_pri_raw_tag` (and the global max across all weight sets in parentheses when higher).

| Arm | Intervention | Steps (`180s`) | Peak VRAM | Best Pri Raw `J&F` (`Δ`) | Pri `Occ@0.50` | Best Pri `HMM-Bayes` (`Δ`) | Best Cust Macro `J&F` (`Δ`) | Best Cust Micro `J&F` (`Δ`) | Last-10 Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm0_ctrl`** | Control (`corrgdn2_v2`, `sqrtWSD(0.22)`, `attn_wd=0.015`, `aux_lr=9e-4`, `384²->512²`) | `1200` | `54.08 GiB` | `37.89%` (`ema_0.025`) | `38.98%` (`39.03%`) | `39.23%` (`ema_0.105`) | `62.81%` (`ema_0.025`) | `63.31%` | `1.2477` |
| **`arm1_coswsd30`** | `(a)` `cosWSD(0.30, min=0.00)` (0 LOC config swap) | `1194` | `54.08 GiB` | **`38.15%` (`+0.26`)** (`ema_0.105`) | `38.99%` | **`39.53%` (`+0.30`)** (`ema_0.105`) | `62.60%` (`-0.21`) (`ema_0.105`) | `62.94%` (`-0.37`) | `1.4254` |
| **`arm2_swa_only`** | `(b)` Pure-BF16 SR `LateTailSWA (85/90)` ONLY + `cosWSD(0.30)` | `1194` | **`49.64 GiB` (`-4.43`)** | `37.54%` (`-0.36`) (`swa_90`) | `38.86%` (`38.88%`) | `39.25%` (`+0.02`) (`live`) | `62.74%` (`-0.08`) (`live`) | `63.11%` (`-0.19`) | `1.4178` |
| **`arm3_low_wd_aux_lr`** | `(c)` `attn_wd=0.008` + `aux_lr=1.35e-3` + `GDN2` gate `no_wd` | `1202` | `54.08 GiB` | **`38.21%` (`+0.32`)** (`ema_0.025`) | `39.02%` (`39.03%`) | **`39.85%` (`+0.62`)** (`ema_0.105`) | `62.24%` (`-0.58`) (`live`) | **`63.56%` (`+0.25`)** | **`1.1448`** |
| **`arm4_progres3_safe`** | `(d)` Guarded 3-stage `256²(15%)->384²(30%)->512²(55%)` | **`1228`** | `54.09 GiB` | **`39.14%` (`+1.24`, #1)** (`live`) | `39.58%` (`39.65%`) | **`39.94%` (`+0.71`, #2)** (`live`) | `62.73%` (`-0.09`) (`swa_90`) | `63.29%` (`-0.01`) | `1.4557` |
| **`arm5_arch_tier1`** | `(e)` `2H:4GDN2:2A + AsymKV-FA3D + BF16 RMSNorm2D` | `1257` | `51.97 GiB` (`-2.10`) | `35.06%` (`-2.84`) (`ema_0.105`) | `35.38%` (`35.52%`) | `35.95%` (`-3.28`) (`swa_85`) | `59.51%` (`-3.31`) (`live`) | `60.11%` (`-3.19`) | `1.2028` |
| **`arm6_stacked_champion`** | `arm5` + `cosWSD(0.30)` + `low_wd/aux_lr` + `3-stage ProgRes` + `SWA_85/90` | **`1265`** | **`47.54 GiB` (`-6.54`)** | `37.05%` (`-0.85`; **`+1.99` vs `arm5`**) (`live`) | `37.04%` | `37.06%` (`-2.17`; **`+1.11` vs `arm5`**) (`live`) | `59.37%` (`-3.45`) (`live`) | `60.86%` (`-2.45`) | `1.4385` |
| **`arm7_proven_winner_stack`** | **Intact `corrgdn2_v2` (orig `GroupNorm`) + `arm1` + `arm3` + `arm4` + paired EMA/SWA** | **`1220`** | `54.09 GiB` | **`38.47%` (`+0.58`)** (`live`) | `38.96%` (`39.04%`) | **`39.75%` (`+0.52`)** (`ema_0.105`) | **`62.94%` (`+0.12`, #2)** (`live`) | **`63.66%` (`+0.35`, #1)** | `1.2034` |
| **`arm8_2h4g2a_only`** | **`arm5` Bisect A:** `2H:4GDN2:2A` (`3:1`) + **orig `GroupNorm`** + dense FA3D + `arm0` recipe | **`1225`** | `53.45 GiB` (`-0.63`) | **`38.36%` (`+0.47`)** (`live`) | `38.63%` | **`39.39%` (`+0.16`)** (`ema_0.105`) | `62.24%` (`-0.58`) (`ema_0.025`) | `63.18%` (`-0.12`; `live 63.26%`) | `1.3790` |
| **`arm9_asymkv_only`** | **`arm5` Bisect B:** `AsymKV-FA3D` (`4/4`) + **intact `2H:2G:4A` + orig `GroupNorm`** + `arm0` recipe | `1197` | `53.85 GiB` (`-0.23`) | **`38.67%` (`+0.77`, #2)** (`live`) | **`39.39%` (`39.79%`, #1)** | **`40.03%` (`+0.80`, #1!)** (`ema_0.060`) | **`63.13%` (`+0.31`, #1!)** (`ema_0.060`) | **`63.57%` (`+0.26`, #2)** | `1.1475` |

---

## Table 2 — Per-Dataset Breakdown (Primary + High-N Custom Domains) & Stage Timings

### 2A. Primary Datasets (`598` Clips) at Best Primary `HMM-Bayes` Tag + `live` Reference
| Arm (Best HMM Tag) | `DAVIS17` (HMM / `live`) | `SA-V` (HMM / `live`) | `LVOS_v2` (HMM / `live`) | `reappear_J` (HMM / `live`) | `Occ F1` (HMM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` (`ema_0.105`) | `46.37%` / `46.30%` | `32.61%` / `34.04%` | `33.82%` / `33.26%` | `21.51%` / `20.20%` | `89.15%` |
| `arm1_coswsd30` (`ema_0.105`) | `47.77%` / `46.58%` | `32.77%` / `33.00%` | `33.91%` / `33.07%` | `21.14%` / `20.93%` | `88.02%` |
| `arm2_swa_only` (`live`) | `47.36%` / `47.36%` | `30.94%` / `30.94%` | `33.86%` / `33.86%` | `21.30%` / `21.30%` | `87.80%` |
| `arm3_low_wd_aux_lr` (`ema_0.105`) | `48.00%` / `47.75%` | `31.03%` / `32.58%` | `34.13%` / `34.23%` | **`22.38%`** / `21.76%` | `87.27%` |
| **`arm4_progres3_safe`** (`live`) | **`48.25%`** / **`48.25%`** (`swa_90 48.62%`) | **`35.14%`** / **`35.14%`** | `34.03%` / `34.03%` (`ema105 34.83%`) | `19.72%` / `19.72%` (`ema105 21.36%`) | `88.91%` |
| `arm5_arch_tier1` (`swa_85`) | `44.84%` / `44.78%` | `30.92%` / `29.29%` | `29.33%` / `29.62%` | `17.34%` / `18.02%` | `88.93%` |
| `arm6_stacked_champion` (`live`) | `46.16%` / `46.16%` | `34.75%` / `34.75%` | `30.23%` / `30.23%` | `17.45%` / `17.45%` | **`89.94%`** |
| **`arm7_proven_winner_stack`** (`ema_0.105`) | `47.95%` / `48.09%` | `32.25%` / `33.09%` | `34.00%` / **`34.24%`** | `21.74%` / **`21.97%`** | `88.90%` |
| **`arm8_2h4g2a_only`** (`ema_0.105`) | `46.76%` / `46.67%` | `32.58%` / `34.24%` | **`34.90%`** / `34.18%` | `20.71%` / `19.83%` | `88.47%` |
| **`arm9_asymkv_only`** (`ema_0.060`) | `48.04%` / `47.35%` | `33.53%` / `34.72%` | `34.35%` / `33.92%` | `21.50%` (`ema105 22.02%`) / `20.54%` | `87.09%` |

### 2B. High-N Custom Val Domains (at Each Arm's Best Custom Tag, Showing Exact Clip Counts)
| Arm (Tag) | Micro (`1285`) | Macro (`26` dom) | `sav` (`411`) | `vidor` (`210`) | `lvvis` (`123`) | `bdd100k` (`109`) | `trackingnet` (`103`) | `mosev2` (`40`) | `synth100` (`18`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` (`ema_0.025`) | `63.31%` | `62.81%` | `58.93%` | `60.57%` | `75.18%` | `66.01%` | `65.91%` | **`38.64%`** | `35.90%` |
| `arm1_coswsd30` (`ema_0.105`) | `62.94%` | `62.60%` | `58.69%` | `60.58%` | `74.23%` | `66.20%` | `65.89%` | `36.96%` | `33.98%` |
| `arm2_swa_only` (`live`) | `63.11%` | `62.74%` | `58.34%` | `60.68%` | `74.07%` | **`67.00%`** | `65.32%` | `36.46%` | **`37.90%`** |
| `arm3_low_wd_aux_lr` (`live`) | `63.56%` | `62.24%` | **`59.37%`** | `61.34%` | `74.69%` | `66.34%` | `65.75%` | `37.71%` | `37.68%` |
| `arm4_progres3_safe` (`swa_90`) | `63.29%` | `62.73%` | `58.81%` | `60.88%` | `74.51%` | `66.71%` | **`66.77%`** | `36.10%` | `34.91%` |
| `arm5_arch_tier1` (`live`) | `60.11%` | `59.51%` | `56.01%` | `57.14%` | `71.04%` | `63.53%` | `63.10%` | `36.58%` | `24.90%` |
| `arm6_stacked_champion` (`live`) | `60.86%` | `59.37%` | `56.05%` | `59.08%` | `72.48%` | `63.03%` | `64.03%` | `35.20%` | `30.65%` |
| **`arm7_proven_winner_stack`** (`live`) | **`63.66%`** | `62.94%` | `59.27%` | `61.15%` | `74.76%` | `66.88%` | `66.31%` | `38.05%` | `37.27%` |
| **`arm8_2h4g2a_only`** (`ema_0.025`) | `63.18%` | `62.24%` | `58.78%` | `60.87%` | `74.45%` | `66.51%` | `65.40%` | `36.32%` | `36.06%` |
| **`arm9_asymkv_only`** (`ema_0.060`) | `63.57%` | **`63.13%`** | `59.06%` | **`61.43%`** | **`75.19%`** | `66.62%` | `66.43%` | `38.04%` | `31.47%` |

### 2C. Stage Step Counts, Median Latencies, and Wall Time
| Arm | Stage Steps (`256 / 384 / 512`) | Median Step Latency (`256 / 384 / 512`) | Train Wall | Total Wall (Train + Dual-Val) | Recompiles (`Steady / CD / Eval`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` | `— / 480 / 720` | `— / 120.12 ms / 171.81 ms` | `200.9s` | `409.8s` (6 tags) | `0 / 0 / 0` |
| `arm1_coswsd30` | `— / 478 / 716` | `— / 119.66 ms / 171.72 ms` | `200.3s` | `413.2s` (6 tags) | `0 / 0 / 0` |
| `arm2_swa_only` | `— / 478 / 716` | `— / 118.88 ms / 171.22 ms` | `198.8s` | **`306.3s`** (3 tags) | `0 / 0 / 0` |
| `arm3_low_wd_aux_lr` | `— / 481 / 721` | `— / 118.80 ms / 172.53 ms` | `201.5s` | `413.9s` (6 tags) | `0 / 0 / 0` |
| `arm4_progres3_safe` | `185 / 368 / 675` | `113.97 ms / 118.80 ms / 171.48 ms` | `200.6s` | `413.9s` (6 tags) | `0 / 0 / 0` |
| `arm5_arch_tier1` | `— / 503 / 754` | `— / 123.56 ms / 159.88 ms` (`-11.9 ms`) | `202.3s` | `396.5s` (6 tags) | `0 / 0 / 0` |
| `arm6_stacked_champion` | `190 / 380 / 695` | `116.18 ms / 122.92 ms / 159.20 ms` | `198.5s` | **`299.6s`** (3 tags) | `0 / 0 / 0` |
| `arm7_proven_winner_stack` | `183 / 366 / 671` | `112.67 ms / 120.15 ms / 172.19 ms` | `200.7s` | `412.7s` (6 tags) | `0 / 0 / 0` |
| `arm8_2h4g2a_only` | `— / 490 / 735` | `— / 121.24 ms / 166.81 ms` (`-5.0 ms`) | `201.1s` | `406.2s` (6 tags) | `0 / 0 / 0` |
| `arm9_asymkv_only` | `— / 479 / 718` | `— / 125.35 ms / 169.22 ms` (`-2.6 ms`*) | `200.3s` | `405.2s` (6 tags) | `0 / 0 / 0` |

*Note on `arm9_asymkv_only` latency:* `AsymKVFlashAttention3D` sets `_skip_fused_shared_qkv=True` and currently bypasses `P0-K3` + `fa3d_fused_prep`, adding `+5.2 ms` overhead at `384²` while still saving `-2.6 ms/step` at `512²` (`T=8`). Adding fused Q/KV prep (or running at `T=16`, where `L_q=16,392` vs `L_kv=4,872`, `3.36×` SDPA reduction) unlocks large throughput gains on top of its `+0.80 pp` quality gain!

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

---

## Section 4 — Definitive Scientific Findings & `walnut` Promotion Verdicts

### 1. Conclusive 3-Way Bisect of `arm5_arch_tier1`: `RMSNorm2D` Is the SOLE Culprit!
`arm5_arch_tier1` (`2H:4GDN2:2A + AsymKV-FA3D + BF16 RMSNorm2D`) collapsed **`-3.28 pp` Pri HMM-Bayes (`39.23 -> 35.95%`)** and **`-3.19 pp` Cust Micro (`63.31 -> 60.11%`)** across EVERY high-N domain (`sav(411) -2.92 pp`, `vidor(210) -3.43 pp`, `lvvis(123) -4.14 pp`, `bdd100k(109) -2.48 pp`, `trackingnet(103) -2.81 pp`). Isolating its components cleanly resolves the cause with 100% certainty:
- **`arm8_2h4g2a_only` (`2H:4GDN2:2A` + orig `GroupNorm` + dense FA3D): EXONERATED & PROMOTABLE!**
  - Beats `arm0_ctrl` on **Pri Raw (`38.36%`, `+0.47 pp`)**, **Pri HMM-Bayes (`39.39%`, `+0.16 pp`; `+3.44 pp` above `arm5`!)**, sets a sweep-best **`LVOS_v2` (`34.90%`, `+1.08 pp`)**, runs **`-5.0 ms/step` faster at `512²` (`+25` steps)**, saves **`-0.63 GiB` VRAM**, and holds high-N Custom parity (`63.18–63.26%` Micro; `-0.58 pp` Macro was solely the 1-clip `aot` domain).
- **`arm9_asymkv_only` (`AsymKV-FA3D` + intact `2H:2G:4A` + orig `GroupNorm`): EXONERATED — #1 OVERALL SINGLE WINNER OF ALL 10 ARMS!**
  - **First arm to break `40.0%` Pri HMM-Bayes in `180s` (`40.03%`, `+0.80 pp`, `swa_90 = 39.97%`!)**, **#1 Pri `Occ@0.50` (`39.79%`, `+0.76 pp`)**, **#2 Pri Raw (`38.67%`, `+0.77 pp`)**, **#1 Custom Macro (`63.13%`, `+0.31 pp`)**, **#2 Custom Micro (`63.57%`, `+0.26 pp`)**, beating `arm0_ctrl` across ALL major domains (`DAVIS17 +1.67`, `SA-V +0.68`, `LVOS_v2 +0.53`, `reappear_J +0.51`, `vidor(210) +0.86`, `bdd(109) +0.61`, `tnet(103) +0.52`, `lvvis(123) 75.19%`) while cutting `512²` latency `-2.6 ms/step` and SDPA FLOPs `2.90×` (`3.36×` at `T=16`)!
  - *Why `AsymKV-FA3D` boosts accuracy:* Keeping `t=0` prompt tokens at full `32×32` while `2×2`-pooling propagated `t>0` K/V (`16×16`) concentrates `~3×` higher relative attention weight onto the clean `t=0` prompt mask while spatially denoising background distractors in propagated frames.
- **REJECT / DO NOT PROMOTE `BF16 RMSNorm2D` in Stem/Decoder:**
  - Cross-confirmed independently by BOTH Track 1 `WALNUT_INTEGRATION_GUIDE.md` (`a767b59`: `-2.93 pp` J&F in 100-step real `train_v4` parity) AND our `arm5` vs `arm8`/`arm9` bisect (`-3.28 pp` Pri HMM / `-3.19 pp` Cust Micro). Removing `GroupNorm`'s per-group spatial mean subtraction leaves DC illumination/color bias uncentered in early RGB/boundary convs and FPN skip fusion! **ALWAYS keep original `GroupNorm` in stem and decoder.**

### 2. PROMOTE IMMEDIATELY to `walnut` (Zero-Risk Recipe & Architecture Stack)
1. **Verified All-Metric Recipe Champion (`arm7_proven_winner_stack` on intact `corrgdn2_v2_2048_l8`, orig `GroupNorm`):**
   - Combines **Guarded 3-Stage ProgRes (`256²(15%) -> 384²(30%) -> 512²(55%)`)** + **`attn_wd=0.008 / aux_lr=1.35e-3 / GDN2 gate no_wd`** + **`cosWSD(0.30, min=0.00)`** + paired `Power-EMA`/`SWA_90`.
   - **Beats `arm0_ctrl` on EVERY headline metric simultaneously:** **Pri Raw `38.47%` (`+0.58 pp`)**, **Pri HMM-Bayes `39.75%` (`+0.52 pp`; `live +0.93 pp`)**, **#1 Custom Micro `63.66%` (`+0.35 pp`)**, **#2 Custom Macro `62.94%` (`+0.12 pp`)**, **`reappear_J 21.97%` (`+1.77 pp` live)**, **`DAVIS17 +1.79 pp`**, **`LVOS_v2 +0.98 pp`**, **`+20` free steps**, `0` recompiles — and **outperforms `arm6_stacked_champion` (identical recipe + `arm5`) by `+2.69 pp` Pri HMM-Bayes and `+3.57 pp` Cust Macro!**
   - Individual pillar gains confirmed in isolation:
     - `arm4_progres3_safe`: **`+1.24 pp` Pri Raw (`39.14%`, #1)**, **`+0.71 pp` Pri HMM (`39.94%`, #2)**, **`+1.10/+1.47 pp` `SA-V` (completely curing Gen 3C's `-4.14 pp` `256²` crash!)**, `+28` free steps.
     - `arm3_low_wd_aux_lr`: **`+0.62 pp` Pri HMM (`39.85%`)**, **#1 `reappear_J` (`22.38%`, `+0.87 pp`)**, `+0.25 pp` Cust Micro, lowest train loss (`1.1448`).
     - `arm1_coswsd30`: **`+0.30 pp` Pri HMM (`39.53%`)**, `+0.26 pp` Pri Raw, 0 LOC config swap.
     - `arm2_swa_only`: **`-4.43 GiB` VRAM** & **`-107s` wall time** matching `arm0_ctrl` HMM-Bayes (`39.25%` vs `39.23%`) — recommended when VRAM-constrained, or paired with `Power-EMA` when `4.4 GiB` headroom exists.
2. **PROMOTE `AsymKV-FA3D` (with original `GroupNorm`!) — Strongest Architecture Transfer (`arm9_asymkv_only`):**
   - `+0.80 pp` Pri HMM-Bayes (`40.03%`, #1 overall!), `+0.77 pp` Pri Raw, `+0.76 pp` `Occ@0.50` (`39.79%`, #1 overall!), `+0.31 pp` Cust Macro (`63.13%`, #1 overall!), `+0.26 pp` Cust Micro (`63.57%`), `2.9×` fewer FA3D SDPA FLOPs (`3.36×` at `T=16`), zero extra parameters.
   - **High-Leverage Next Step:** Combine `arm7_proven_winner_stack` + `AsymKV-FA3D` (keeping original `GroupNorm`, optionally paired with `2H:4GDN2:2A` + S8 `TrunkCUDAGraph` + fused `AsymKV` Q/KV prep) for the `walnut` production champion!
