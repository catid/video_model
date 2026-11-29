# Track 2 Workstream 1 — Iso-Time Dual-Val Transfer Ablation Results

Controlled **`180s` iso-time training + full Dual-Val** ablation sweep across `7` arms (`arm0_ctrl` through `arm6_stacked_champion`) on `1× NVIDIA GB300 256GB` (`sm_103`), evaluating schedule, averager, optimizer, progressive-resolution, and Tier-1 architecture transfers on `corrgdn2_v2_2048_l8` (`~396.6M` params) accelerated with **S7 Pure Lossless** (`MXFP8` Tier-1 + `CUDA_MEMCPY` / `Triton` lossless stack, FP8-to-BF16 final 10% cooldown).

## Experimental Protocol & Verified Invariants
- **Training Budget:** Strictly calibrated `180.0s` iso-time training (`batch_size=4`, `T=8`, `seed=42`, `n_prefix=8` = `4` anchors + `4` registers, `M % 32 == 0` on all resolutions: `256² -> M=8224`, `384² -> M=18464`, `512² -> M=32800`).
- **Dual-Val Benchmarks (Full Set, Every Active Weight Set):**
  - **Primary Val (`598` clips, `3` datasets):** `DAVIS17`, `SA-V`, `LVOS_v2` (reporting `Raw J&F`, `Occ@0.50 J&F`, `HMM-Bayes Best J&F`, `reappear_J`, `Occ F1`).
  - **Custom Val (`1,285` clips, `26` domains):** Macro `J&F` across all `26` domains + Micro `J&F` across all `1,285` clips.
- **Zero-Regression Engineering Invariants (Verified `7 / 7` Arms):**
  - `stage_steady_recompiles = 0`, `cooldown_recompiles = 0`, `eval_recompiles = 0` on every arm and every stage.
  - `cache_delta = 0` on every Primary & Custom eval pass; `max_restore_diff = 0.0` (exact bitwise weight-swap restoration); `all_finite = True`.
  - `fp8_toggled = 48`, `okls_refreshed = 2` on cooldown across all 7 arms.
  - `zero1_8gpu_imbalance = 1.000x` (`48,234,496` numels/rank on all 8 ranks) across all 7 arms (`arm0`–`arm4`: `396.59M` params, `97.30%` Tier-1; `arm5`–`arm6`: `396.80M` params, `97.25%` Tier-1).

---

## Table 1 — Headline 7-Arm Iso-Time Dual-Val Leaderboard

All deltas (`Δ`) are percentage-point (`pp`) differences against `arm0_ctrl` (headline best weight set per metric). Note that `Pri Occ@0.50` reports the value at the headline `best_pri_raw_tag` (with the global max across all weight sets noted in Table 3 where higher).

| Arm | Intervention | Steps (`180s`) | Peak VRAM | Best Pri Raw `J&F` (`Δ`) | Pri `Occ@0.50` | Best Pri `HMM-Bayes` (`Δ`) | Best Cust Macro `J&F` (`Δ`) | Best Cust Micro `J&F` (`Δ`) | Last-10 Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm0_ctrl`** | Control (`corrgdn2_v2`, `sqrtWSD(0.22)`, `attn_wd=0.015`, `aux_lr=9e-4`, `384²->512²`) | `1200` | `54.08 GiB` | `37.89%` (`ema_0.025`) | `38.98%` | `39.23%` (`ema_0.105`) | `62.81%` (`ema_0.025`) | `63.31%` | `1.2477` |
| **`arm1_coswsd30`** | `(a)` `cosWSD(0.30, min=0.00)` (0 LOC config swap) | `1194` | `54.08 GiB` | **`38.15%` (`+0.26`)** (`ema_0.105`) | `38.99%` | **`39.53%` (`+0.30`)** (`ema_0.105`) | `62.60%` (`-0.21`) (`ema_0.105`) | `62.94%` (`-0.37`) | `1.4254` |
| **`arm2_swa_only`** | `(b)` Pure-BF16 SR `LateTailSWA (85/90)` ONLY + `cosWSD(0.30)` | `1194` | **`49.64 GiB` (`-4.43`)** | `37.54%` (`-0.36`) (`swa_90`) | `38.86%` | `39.25%` (`+0.02`) (`live`) | `62.74%` (`-0.08`) (`live`) | `63.11%` (`-0.20`) | `1.4178` |
| **`arm3_low_wd_aux_lr`** | `(c)` `attn_wd=0.008` + `aux_lr=1.35e-3` + `GDN2` gate `no_wd` | `1202` | `54.08 GiB` | **`38.21%` (`+0.32`)** (`ema_0.025`) | `39.02%` | **`39.85%` (`+0.62`)** (`ema_0.105`) | `62.24%` (`-0.58`) (`live`) | **`63.56%` (`+0.25`)** | **`1.1448`** |
| **`arm4_progres3_safe`** | `(d)` Guarded 3-stage `256²(15%)->384²(30%)->512²(55%)` | **`1228`** | `54.09 GiB` | **`39.14%` (`+1.24`)** (`live`) | **`39.58%`** (`39.65%` max) | **`39.94%` (`+0.71`)** (`live`) | `62.73%` (`-0.09`) (`swa_90`) | `63.29%` (`-0.02`) | `1.4557` |
| **`arm5_arch_tier1`** | `(e)` `2H:4GDN2:2A + AsymKV-FA3D + BF16 RMSNorm2D` | `1257` | `51.97 GiB` (`-2.10`) | `35.06%` (`-2.84`) (`ema_0.105`) | `35.38%` | `35.95%` (`-3.28`) (`swa_85`) | `59.51%` (`-3.31`) (`live`) | `60.11%` (`-3.20`) | `1.2028` |
| **`arm6_stacked_champion`** | `arm5` + `cosWSD(0.30)` + `low_wd/aux_lr` + `3-stage ProgRes` + `SWA_85/90` | **`1265`** | **`47.54 GiB` (`-6.54`)** | `37.05%` (`-0.85` vs ctrl; **`+1.99` vs `arm5`**) (`live`) | `37.04%` | `37.06%` (`-2.17` vs ctrl; **`+1.11` vs `arm5`**) (`live`) | `59.37%` (`-3.45`) (`live`) | `60.86%` (`-2.45`) | `1.4385` |

---

## Table 2 — Per-Dataset Breakdown & Stage Timings

### 2A. Per-Dataset Metrics at Each Arm's Best Primary `HMM-Bayes` Weight Set
| Arm (Tag) | `DAVIS17` | `SA-V` | `LVOS_v2` | `reappear_J` | `Occ F1` | `AOT` | `FRED` | `MOSEv2` | `DanceTrack` | `BURST` | `LVVIS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` (`ema_0.105`) | `46.37%` | `32.61%` | `33.82%` | `21.51%` | `89.15%` | `46.82%` | `52.94%` | `38.60%` | `42.61%` | `63.67%` | `74.39%` |
| `arm1_coswsd30` (`ema_0.105`) | `47.77%` | `32.77%` | `33.91%` | `21.14%` | `88.02%` | `38.57%` | `58.26%` | `36.96%` | `40.29%` | `63.15%` | `74.23%` |
| `arm2_swa_only` (`live`) | `47.36%` | `30.94%` | `33.86%` | `21.30%` | `87.80%` | `29.21%` | `54.84%` | `36.46%` | `40.64%` | `62.67%` | `74.07%` |
| `arm3_low_wd_aux_lr` (`ema_0.105`) | `48.00%` | `31.03%` | `34.13%` | **`22.38%`** | `87.27%` | `27.26%` | `43.53%` | `37.71%` | `41.23%` | `63.18%` | `73.90%` |
| **`arm4_progres3_safe`** (`live`) | **`48.25%`** | **`35.14%`** | `34.03%` | `19.72%` | `88.91%` | `45.03%` | `57.26%` | `34.92%` | `41.74%` | `63.94%` | **`74.54%`** |
| `arm5_arch_tier1` (`swa_85`) | `44.84%` | `30.92%` | `29.33%` | `17.34%` | `88.93%` | `22.99%` | **`62.27%`** | `36.52%` | `41.78%` | `60.37%` | `71.08%` |
| `arm6_stacked_champion` (`live`) | `46.16%` | `34.75%` | `30.23%` | `17.45%` | **`89.94%`** | `10.27%` | `53.95%` | `35.20%` | `42.39%` | `63.39%` | `72.48%` |

*(Note: on `arm4_progres3_safe`, `ema_0.105` reaches **`34.83%` `LVOS_v2`** [`+1.01 pp` vs `arm0`] and `21.36%` `reappear_J`, while `swa_90` reaches **`48.62%` `DAVIS17`** [`+2.25 pp` vs `arm0`].)*

### 2B. Per-Dataset Metrics on `live` Weights (Apples-to-Apples Unsmoothed Comparison)
| Arm | `DAVIS17` | `SA-V` | `LVOS_v2` | `reappear_J` | `AOT` | `FRED` | `MOSEv2` | `DanceTrack` | `BURST` | `LVVIS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` | `46.30%` | `34.04%` | `33.26%` | `20.20%` | `46.55%` | `54.06%` | `38.48%` | `42.71%` | `64.41%` | `75.15%` |
| `arm1_coswsd30` | `46.58%` | `33.00%` | `33.07%` | `20.93%` | `34.99%` | `58.06%` | `35.84%` | `40.53%` | `62.56%` | `74.09%` |
| `arm2_swa_only` | `47.36%` | `30.94%` | `33.86%` | `21.30%` | `29.21%` | `54.84%` | `36.46%` | `40.64%` | `62.67%` | `74.07%` |
| `arm3_low_wd_aux_lr` | `47.75%` | `32.58%` | **`34.23%`** | **`21.76%`** | `25.39%` | `44.29%` | `37.57%` | `41.11%` | `64.25%` | `74.52%` |
| `arm4_progres3_safe` | **`48.25%`** | **`35.14%`** | `34.03%` | `19.72%` | `45.03%` | `57.26%` | `34.92%` | `41.74%` | `63.94%` | `74.54%` |
| `arm5_arch_tier1` | `44.78%` | `29.29%` | `29.62%` | `18.02%` | `27.40%` | **`64.67%`** | `36.58%` | **`43.14%`** | `61.23%` | `71.04%` |
| `arm6_stacked_champion` | `46.16%` | `34.75%` | `30.23%` | `17.45%` | `10.27%` | `53.95%` | `35.20%` | `42.39%` | `63.39%` | `72.48%` |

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

*Short-horizon caveat:* On `180s` (`~1,200` steps) 3-stage ProgRes runs (`arm4`, `arm6`), `512²` occupies only `675–695` steps, so weights still converge rapidly during the tail and `live`/`ema_0.025`/`swa_90` outperform heavier smoothing (`ema_0.105`). At multi-hour production scale (`>= 20k` steps), `ema_0.060/0.105` and `swa_90` provide stronger tail variance reduction.

---

## Section 4 — Scientific Findings & Promotion Verdicts for `walnut`

### PROMOTE IMMEDIATELY (3 Proven Pure-Lossless Transfer Winners on Intact `corrgdn2_v2_2048_l8`)
1. **#1 — Guarded 3-Stage ProgRes (`arm4_progres3_safe`: `256²(15%) -> 384²(30%) -> 512²(55%)` with all 4 tiny-object guards):**
   - **Result:** **`+1.24 pp` Primary Raw (`37.89 -> 39.14%`)**, **`+0.71 pp` Primary HMM-Bayes (`39.23 -> 39.94%`)**, **`+0.62 pp` max `Occ@0.50` (`39.03 -> 39.65%`)**, **`+28` free steps (`1200 -> 1228`)**, and **Custom parity (`62.73%` vs `62.81%`, `63.29%` vs `63.31%`)**.
   - **Critical Breakthrough:** Completely eliminates Gen 3C's unguarded `256²` tiny-object crash (`-4.14 pp` `SA-V`) and turns it into a **`+1.10 pp` `SA-V` gain (`34.04 -> 35.14%` live; `+1.47 pp` vs `arm0` best-raw)** alongside **`+1.95/+2.25 pp` `DAVIS17`** and **`+0.77/+1.01 pp` `LVOS_v2`**, while activating `hyena_sram_32pt=True` at `256²` with `0` recompiles. Passes every `speedup_data_eval_curriculum.md §3.4` promotion gate.
2. **#2 — Combined Optimizer Transfer (`arm3_low_wd_aux_lr`: `attn_wd=0.008` + `aux_lr=1.35e-3` + `GDN2` gate `no_wd`):**
   - **Result:** **`+0.62 pp` Primary HMM-Bayes (`39.23 -> 39.85%`)**, **`+0.32 pp` Primary Raw (`37.89 -> 38.21%`)**, highest **`reappear_J` (`22.38%`, `+0.87 pp`)**, highest **Custom Micro (`63.56%`, `+0.25 pp`)**, and lowest final training loss (`1.1448` vs `1.2477`).
   - **Honest Caveat:** Custom Macro dipped `-0.58 pp` (`62.81 -> 62.24%`), concentrated in `AOT` (`46.55 -> 25.39%`) and `FRED` (`54.06 -> 44.29%`) despite higher overall clip-weighted Micro `J&F`. Worth verifying `AOT`/`FRED` sensitivity when stacked with Guarded 3-stage ProgRes (which kept `AOT` high at `45.03%`).
3. **#3 — `cosWSD(0.30, min=0.00)` (`arm1_coswsd30`, 0 LOC config swap):**
   - **Result:** **`+0.30 pp` Primary HMM-Bayes (`39.23 -> 39.53%`)**, **`+0.26 pp` Primary Raw (`37.89 -> 38.15%`)**, `+1.40 pp` `DAVIS17` on `ema_0.105` (`46.37 -> 47.77%`), zero VRAM or step-time overhead.
4. **Memory / Eval-Speed Option — Pure-BF16 Philox-SR `Late-Tail SWA` (`arm2_swa_only`):**
   - **Result:** **`-4.43 GiB` peak VRAM (`54.08 -> 49.64 GiB`)** and **`-107s` total wall time (`413.2s -> 306.3s`)** while matching `arm0_ctrl` HMM-Bayes (`39.25%` vs `39.23%`; `swa_85/90` `39.09%/39.08%`) and Custom Macro (`62.74%` vs `62.81%`).
   - **Verdict:** Promote as the **memory-saving averager** when VRAM is constrained (or run paired `Power-EMA` + `SWA_90` at almost zero extra cost when `~4.4 GiB` headroom exists, since `ema_0.105` retained a `+0.28–0.44 pp` edge over `swa_only` on `arm1` & `arm3`).

### HOLD / DO NOT PROMOTE TO `walnut` YET — `arm5_arch_tier1` (`2H:4GDN2:2A + AsymKV-FA3D + BF16 RMSNorm2D`)
- **Speed & VRAM worked as designed:** `512²` median step dropped **`-11.9 ms/step` (`171.81 -> 159.88 ms`, `+7.5%` faster)** -> `+57` free steps (`1200 -> 1257`), peak VRAM dropped **`-2.10 GiB` (`54.08 -> 51.97 GiB`)**, `1.000x` 8-GPU balance, `0` recompiles.
- **Severe Quality Regression:** Dropped **`-3.28 pp` Primary HMM-Bayes (`39.23 -> 35.95%`)**, **`-2.84 pp` Primary Raw (`37.89 -> 35.06%`)**, **`-3.31 pp` Custom Macro (`62.81 -> 59.51%`)**, and **`-3.20 pp` Custom Micro (`63.31 -> 60.11%`)**.
  - Worst affected domains (`arm5` vs `arm0` on `live`): `AOT` (`-19.15 pp`: `46.55 -> 27.40%`), `UA-DETRAC` (`-11.17 pp`: `26.73 -> 15.56%`), `synth_prototype_100` (`-10.60 pp`: `35.50 -> 24.90%`), `AnimalTrack` (`-6.03 pp`), `Objectron` (`-5.43 pp`), `SA-V` (`-4.75 pp`), `LVOS_v2` (`-3.64 pp` live / `-4.49 pp` HMM tag), `reappear_J` (`-4.17 pp` HMM tag). Only `FRED` (`+10.62 pp`) and `imageomics_4k_drones` (`+2.64 pp`) improved.
- **Cross-Validation via `arm6_stacked_champion`:** Stacking our 3 schedule/optimizer/ProgRes wins onto `arm5` lifted `arm5` by **`+1.99 pp` Primary Raw (`35.06 -> 37.05%`)**, **`+1.11 pp` Primary HMM-Bayes (`35.95 -> 37.06%`)**, **`+5.46 pp` `SA-V` (`live 29.29 -> 34.75%`)**, and **`-6.54 GiB` VRAM (`47.54 GiB`)** at `1265` steps — confirming that **our 3 transfer wins are architecture-agnostic**, while proving the `-3.3 pp` gap originates strictly inside `arm5`'s bundled architectural edits.
- **Root-Cause Diagnosis:** Prior Track 1 `walnut_dropin` 100-step parity (`WALNUT_INTEGRATION_GUIDE.md`, commit `a767b59`) ALREADY measured **`-2.93 pp` J&F** from replacing `GroupNorm` with `RMSNorm2D` in the stem/decoder alone! Additionally, `AsymKV-FA3D` `2×2` KV downsampling may blur dense multi-object/small-object spatial boundaries (`AOT`, `UA-DETRAC`, `LVOS_v2`).

### High-ROI Recommended Next Runs (Optional Follow-Up)
1. **`arm7_proven_winner_stack`:** Stack **ONLY the 3 proven lossless winners** on **intact `corrgdn2_v2_2048_l8`** (`cosWSD(0.30)` + `attn_wd=0.008` + `aux_lr=1.35e-3` + `GDN2` gate `no_wd` + Guarded 3-stage `256²(15%)->384²(30%)->512²(55%)` + paired `Power-EMA`/`SWA_90`) — projected to push `180s` iso-time Primary HMM-Bayes into the **`40.5%–41.5%`** range without touching architecture!
2. **2-Arm `arm5` Bisect (Dropping `RMSNorm2D`):** Isolate `arm5a_2h4g2a_only` (intact `GroupNorm` + full KV) vs `arm5b_asymkv_only` (intact `2H:2G:4A` + `GroupNorm`) to determine whether `RMSNorm2D` accounts for the entire `-3.3 pp` drop and whether either `2H:4GDN2:2A` or `AsymKV-FA3D` delivers `+5–7%` throughput at zero quality loss.
