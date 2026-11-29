# Gen 7A (`10 × 120.0 s` Screen) Independent Audit

**Auditor:** `vos-verifier` (CPU-only, read-only on `src/` & `scripts/`)  
**Verdict:** **PASS (`10 / 10` runs verified: `8,204` total steps, `0` NaNs/Infs, `0` loss spikes across all 10 runs, `0` leaks, `0` `sum_ratio > 1.05` violations, ALL 8 locked manifest SHAs + `results/`/`results_d4096/` SHA intact)**  
**Campaign Leaderboard Updated:** [`results_vos/vos_leaderboard.md`](../results_vos/vos_leaderboard.md) (`184 → 194` total runs; `#1` All-Time `600.0 s` remains `g6e_full_3_flagship_2tap_v6b` at `56.34%`; **NEW `120.0 s` Screen records:** `g7a_6_dense_ic2_devos_lunc` **`47.59%`** Pri EMA / **`48.71%`** RZ+HMM and `g7a_3_ps4x_orig_gn` **`1,000` steps** / **`47.59%`** Raw / **`47.99%`** Occ@50 / **`48.43%`** S2L+HMM / **`70.81%`** Cust Macro / **`73.05%`** Cust RZ / **`35.58 GB`** VRAM)

---

## 1. Complete 10-Run `gen7a_screen` (`120.0 s`) Verified Dual-Val & Timing Table

All values independently extracted from `results_vos/gen7a_screen/*/summary.json` and `metrics.jsonl` (`NCCL_NVLS_ENABLE=0`, `8× B300`, `mbs=4`, `48/0` MXFP8, `1.00×/1.00×` ZeRO-1 sharding, `stem_norm="gn"` across `10/10` runs with ZERO `RMSNorm2D`, `W3-4` `--overlap-trunk-opt=True`, `t_ema_ms=0.00 ms`, exposed `opt_total_ms p50 ∈ [0.321, 0.354] ms` across all 10 runs). **100% 4-decimal parity verified against `#699`.**

| Rank | Run | Preset (`Params`) | Steps (`act / jit s`) | **Pri EMA** `(key, swa)` / Raw | `J / F` | **Occ@50** `(Best)` | **Knee-HMM@γ** `[cΔ]` | **S2L+H** Pri `(Cust)` | **ROI-Zoom / RZ+H** Pri `(Cust)` | `D / S / L` | `rJ / dr` | **Cust Mac (`µ`)** | `[fred/aot/mosev2/dance]` | `vLoss` | `step_ms` (`opt_p50`) | `sum_ratio` | VRAM | Spikes (`gc%`) |
|---:|---|---|---:|---|---|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| **1** | **`g7a_6_dense_ic2_devos_lunc`** | `corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8` (`396.47M`) | `794` (`119.4 / 131.6`) | **`47.5916%`** (`0.105, s85:47.02`) / `47.0928%` | `44.20 /` **`50.99`** | `47.7985%` (`47.94@0.6`) | **`47.6602%@0.75`** `[-0.28]` | `48.4172%` (`69.05%`) | `48.65 /` **`48.7091%`** (`72.32 / 72.28%`) | `59.04 / 43.33 / 40.40` | **`26.62`** `/ -7.29` | `69.23%` (`71.32%`) | `56.46 / 43.29 / 42.72 / 48.21` | `1.4685` | `226.8` (`0.326`) | `0.9979` | `41.87G` | **`0`** (`7.56%`) |
| **2** | **`g7a_3_ps4x_orig_gn`** | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.94M`) | **`1,000`** (`120.0 / 58.3`) | `47.5071%` (`0.06, s95:47.46`) / **`47.5914%`** | `44.25 / 50.77` | **`47.9920%`** (**`48.49@0.6`**) | `47.6523%@0.75` `[-0.03]` | **`48.4317%`** (**`71.69%`**) | `48.53 / 48.5494%` (**`73.05 / 73.04%`**) | **`59.43`** `/ 42.79 / 40.30` | `24.95 / -8.16` | **`70.81%`** (**`71.75%`**) | `57.76 /` **`71.61`** `/ 41.57 /` **`49.49`** | `1.4730` | **`142.9`** (`0.325`) | `0.9966` | **`35.58G`** | **`0`** (`6.00%`) |
| **3** | **`g7a_0_v7_lossless_ctrl`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `884` (`119.6 / 28.5`) | `47.4652%` (`0.105, s95:47.21`) / `47.1390%` | **`44.36`** `/ 50.57` | `47.6615%` (`47.66@0.5`) | `47.4695%@0.15` `[-0.02]` | `48.3021%` (`70.15%`) | **`48.67`** `/ 48.6994%` (`72.03 / 72.01%`) | `58.66 / 42.75 /` **`40.99`** | `26.04 /` **`-7.12`** | `69.88%` (`71.29%`) | `54.97 / 65.43 / 43.30 / 46.28` | **`1.4616`** | `147.9` (**`0.321`**) | `0.9972` | `40.19G` | **`0`** (`3.51%`) |
| 4 | `g7a_2_w32b_stagger_tz10` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `890` (`119.9 / 49.2`) | `46.9936%` (`0.105, s95:46.83`) / `46.8138%` | `43.92 / 50.06` | `47.2775%` (`47.41@0.6`) | `47.0270%@0.25` `[-0.02]` | `48.1161%` (`70.02%`) | `47.94 / 47.9650%` (`72.19 / 72.18%`) | `58.02 / 42.70 / 40.26` | `26.47 / -8.60` | `69.94%` (`71.25%`) | `55.64 / 59.25 / 44.44 / 47.91` | `1.4734` | `145.6` (`0.328`) | `0.9970` | `40.19G` | **`0`** (`3.48%`) |
| 5 | `g7a_8_dense_stage4_t16_real70` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `719` (`122.7 / 55.7`) | `46.7393%` (`0.06, s95:46.68`) / `46.6647%` | `43.93 / 49.55` | `47.0009%` (`47.00@0.5`) | `46.7560%@0.15` `[-0.07]` | `47.2175%` (`68.45%`) | `47.81 / 47.7900%` (`69.87 / 69.82%`) | `57.48 /` **`44.43`** `/ 38.30` | `22.65 / -7.21` | `68.40%` (`69.63%`) | `55.81 / 51.00 / 40.95 / 46.38` | `1.5019` | `197.0` (`0.331`) | `0.9975` | `69.36G` | **`0`** (`6.82%`) |
| 6 | `g7a_5_sprint_2h2g4a_cd20` | `corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8` (`395.70M`) | `855` (`119.0 / 48.8`) | `46.6298%` (`0.105, s85:46.38`) / `46.3165%` | `43.55 / 49.71` | `47.0069%` (`47.63@0.6`) | `46.7284%@0.75` `[-0.05]` | `47.6529%` (`70.14%`) | `47.86 / 47.9873%` (`72.22 / 72.21%`) | `57.29 / 42.24 / 40.36` | `25.90 / -7.94` | `69.60%` (`70.89%`) | **`60.86`** `/ 52.72 / 43.81 / 49.15` | `1.4677` | `152.7` (`0.338`) | `0.9971` | `40.49G` | **`0`** (`4.09%`) |
| 7 | `g7a_9_sprint_3to1_stage4_t16` | `corrgdn2_sprint_3to1_mfbank_2tap_2048_l8` (`395.91M`) | `687` (`129.3 / 50.5`) | `46.5731%` (`0.105, s95:46.03`) / `46.1157%` | `43.67 / 49.47` | `46.7995%` (`46.80@0.5`) | `46.6656%@0.35` `[-0.13]` | `47.2970%` (`67.99%`) | `47.73 / 47.7808%` (`70.47 / 70.41%`) | `56.73 / 44.25 / 38.74` | `22.90 / -7.84` | `67.78%` (`69.53%`) | `52.62 / 49.13 / 40.27 / 46.36` | `1.4826` | `230.1` (`0.349`) | `0.9978` | `70.70G` | **`0`** (`5.53%`) |
| 8 | `g7a_1_sprint_2h2g4a_fp8_sdpa` | `corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8` (`395.70M`) | `842` (`118.5 / 66.7`) | `46.4718%` (`swa_95, s95:46.47`) / `46.4022%` | `43.23 / 49.71` | `46.6993%` (`47.02@0.6`) | `46.4822%@0.35` `[-0.04]` | `47.3628%` (`69.74%`) | `47.85 / 47.8892%` (`72.02 / 72.00%`) | `57.34 / 42.99 / 39.09` | `25.79 / -7.38` | `69.17%` (`71.06%`) | `45.61 / 54.94 / 43.00 / 47.27` | `1.4830` | `166.1` (`0.354`) | `0.9961` | `40.49G` | **`0`** (`5.34%`) |
| 9 | `g7a_7_sprint_3to1_ic2_devos` | `corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8` (`396.48M`) | `720` (`117.0 / 53.3`) | `46.2711%` (`0.06, s90:46.25`) / `46.1031%` | `43.12 / 49.42` | `46.2028%` (`46.74@0.6`) | `46.2983%@0.25` `[-0.01]` | `47.1555%` (`69.95%`) | `47.53 / 47.5991%` (`72.65 / 72.64%`) | `57.11 / 41.84 / 39.87` | `25.66 / -8.13` | `69.74%` (`71.07%`) | `55.37 / 54.82 / 42.23 / 47.82` | `1.4871` | `183.1` (`0.342`) | `0.9972` | `42.50G` | **`0`** (`5.00%`) |
| 10 | `g7a_4_sprint_3to1_cd20` | `corrgdn2_sprint_3to1_mfbank_2tap_2048_l8` (`395.91M`) | `813` (`117.4 / 48.9`) | `45.9862%` (`0.105, s95:45.85`) / `45.9620%` | `43.01 / 48.96` | `46.4534%` (`46.59@0.6`) | `46.1033%@0.75` `[-0.05]` | `46.9891%` (`69.68%`) | `47.29 / 47.3984%` (`72.08 / 72.07%`) | `57.21 / 41.49 / 39.26` | `24.56 / -7.78` | `69.33%` (`70.69%`) | `51.57 / 59.45 /` **`44.91`** `/ 47.60` | `1.4845` | `159.5` (`0.339`) | `0.9972` | `40.49G` | **`0`** (`5.54%`) |

---

## 2. Verified Causal Single-Factor Deltas (`120.0 s`)

| Comparison | Isolated Variable | Primary EMA Δ | Raw Δ | `S2L+H` Pri Δ | `Cust Mac (RZ)` Δ | Key Efficiency & Per-Dataset Finding |
|---|---|---:|---:|---:|---:|---|
| `g7a_0` vs `g6e_8` | Lossless Gen 7 Base (`F1–F5` + `W3-1c` `0.32 ms` opt + `asym_kv_min_hw=24` + `hyena_wave3`) | **`+1.22 pp`** (`46.25 → 47.47%`) | **`+1.26 pp`** | **`+1.24 pp`** (`47.06 → 48.30%`) | `+1.19` (`72.03%` RZ) | `+112` steps (`772 → 884`), exposed `opt_p50=0.321 ms`, `#1` `vLoss=1.4616`, `0` spikes |
| **`g7a_3` vs `g7a_0`** | **`PixelShuffle4x` (orig `GN`, `0` `RMSNorm2D`)** | **`+0.04 pp`** (`47.47 → 47.51%`) | **`+0.45 pp`** (`47.59%`) | **`+0.13 pp`** (`48.43%`) | **`+0.93` (`+1.02` RZ `73.05%`)** | **`+116` steps (`1,000` st!)**, **`-23.4 ms @ 512²` (`126.5 ms`)**, **`-4.61 GB` VRAM (`35.58 GB`)**, **`+0.20 pp` `F` (`50.77%`)**, `+0.77` DAVIS, `+6.18` `aot` |
| **`g7a_6` vs `g7a_0`** | **`DecoderIterCorr2Pass + DeVOS + L_unc(0.15) + pass1_aux(0.25)`** | **`+0.13 pp`** (`47.47 → 47.59%`) | `-0.05 pp` | **`+0.12 pp`** (`48.42%`) | `-0.65` (**`+0.29` RZ `72.32%`**) | `#1` Pri EMA (`47.59%`), `#1` `F` (**`50.99%` `+0.42`**), `#1` RZ+H (`48.71%`), `#1` `rJ` (`26.62%`), `+0.58` SA-V despite **`-90` steps** (`794` vs `884`) |
| `g7a_2` vs `g7a_0` | `W3-2b` (`exact_cov_every=2, staggered_refresh=True`) + `tiny_zoom=0.10` | `-0.47 pp` (`47.47 → 46.99%`) | `-0.33 pp` | `-0.19 pp` | `+0.06` (`+0.16` RZ) | `+6` st (`890`), `+1.14` `mosev2`, `+1.63` `dance`, `-6.18` `aot` → keep `tiny_zoom=0.20` & `exact_cov_every=1` |
| `g7a_4 / 5` vs `g7a_0` | `SPRINT-VOS` (`3:1` / `2H:2G:4A`, `static_graph=False`) | `-1.48 / -0.84 pp` | `-1.18 / -0.82 pp` | `-1.31 / -0.65 pp` | `-0.55 / -0.28` | `static_graph=False` slowed `256²/384²` (`-29..-71` steps); `2H:2G:4A` beat `3:1` by `+0.64 pp` Pri / `+42` st |
| `g7a_1` vs `g7a_5` | `--fp8-sdpa` on `SPRINT 2H:2G:4A` | `-0.16 pp` | `+0.09 pp` | `-0.29 pp` | `-0.43` (`-0.20` RZ) | Dense `512²` CD `-6.8 ms` (`163.8` vs `170.6`), `SA-V +0.75 pp`, `384²` `+8.9 ms` (`-13` st) |
| `g7a_8 / 9` vs `g7a_0 / 4` | Stage-4 `Real+Synth T=16` (`v7_t16_real` 70% + `gen7_safe` 30%) | `-0.73 / +0.59 pp` | `-0.47 / +0.15 pp` | `-1.08 / +0.31 pp` | `-1.48 / -1.55` | **Massive `SA-V` signal (`#1 44.43%` `+1.68` on `g7a_8`, `+2.76` on `g7a_9`)**; natural `v7_t16_real` weights (`sav 30.6%`) + `-165` steps hurt `LVOS`/`Cust` at `120 s` → Gen 7B applies `v6b_lvos_balanced` weights + `50/50` `T=8/T=16` interleave |

---

## 3. Forensic Audit Notes & Non-Blocking Findings

1. **Zero Spikes, Zero NaNs, Zero Accounting Violations (`10/10` PASS):** Across all `8,204` training steps in `results_vos/gen7a_screen/*/metrics.jsonl`, `NaNs = 0`, `Infs = 0`, `loss_spike_count = 0` on **all 10/10 runs**, and `sum_ratio ∈ [0.9961, 0.9979]` (`<= 1.05`, per-step max `0.9998`). Every `summary.json` confirmed `48/0` MXFP8, `1.00×/1.00×` ZeRO-1 sharding, `stem_norm="gn"` (`0` `RMSNorm2D`), `W3-4` active, `t_ema_ms = 0.00 ms`, and exposed `opt_total_ms p50 ∈ [0.321, 0.354] ms`.
2. **Active Compute Time Consistency (`117.0–120.0 s` on `8/8` `T=8`; `122.7–129.3 s` on Stage-4 `T=16`):** All 8 `T=8` runs completed tightly inside `117.0–120.0 s` (`spread ±1.5 s`, fair iso-time comparison). Stage-4 `T=16` runs finished slightly over budget (`g7a_8 = 122.7 s`, `+2.2%`; `g7a_9 = 129.3 s`, `+7.8%`) because `SPRINT` dense cooldown (`[0.80, 1.00]`) overlapped 100% with Stage-4 `T=16`, making dense `T=16` slower than `SelfCalib`'s sparse estimate (`#698` fix queued for Gen 7B).
3. **`g7a_3` Raw vs EMA & `g7a_6` Cold JIT:** On `g7a_3_ps4x_orig_gn` (`1,000` steps), Raw J&F (`47.5914%`) slightly exceeded Best EMA (`47.5071%`, `d=0.06`), tying `#1` `g7a_6` EMA (`47.5916%`) within `0.0002 pp` while leading on `Raw`, `Occ@50`, `BestOcc`, `S2L+HMM`, `DAVIS17`, and all Custom Val metrics. On `g7a_6_dense_ic2_devos_lunc`, cold JIT compile (`131.6 s`) was cleanly excluded from active compute (`119.4 s`); `grad_clip_frac = 7.56%` remained strictly `0`-spike and `0`-NaN.

---

## 4. Shard-Level Zero-Leakage, Forward-Only & Immutable SHA-256 Verification

### Independent Shard-Level Disjointness & Compliance Audit (100% of Clips Scanned)
| Train Manifest | Shards | Scanned Clips | Unique Recs | vs `val_videos` (`598`) | vs `custom_val` (`1,285`) | vs `test_videos` (`278`) | vs `val_blocklist` (`7,657`) | Forbidden (`pvsg`/`ego4d`/etc.) | Non-Forward / `T != 16` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train_manifest_v6b_lvos.json` | `353` | `70,425` | `32,293` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0` | N/A (`T=8`) |
| `train_manifest_v7_t16_real.json` | **`60`** | **`12,140`** | **`8,006`** (`33` datasets) | **`0 / 0`** | **`0 / 0`** | **`0 / 0`** | **`0 / 0`** | **`0`** | **`0 / 0`** (`100%` strict `f[0]<...<f[15]`) |

### Immutable Disk & Embedded `summary.json` SHA-256 Verification
- **`results/` + `results_d4096/` tree hash:** `f25cd378992ed1c5097af263b0f260ab26303c1a0230f4d4e2f0e482e041d97a` (**PASS — untouched**)
- **`data/manifests/val_videos.json`:** `4484cfb5c484cb173c9b7840796fd00e54279fd64db413846bef38d535ab4f06` (**PASS — matched in 10/10 runs**)
- **`data/manifests/custom_val_videos.json`:** `239345defbce43048a461b07e83141c478b43c6838807382dae05ae09b93ba37` (**PASS — matched in 10/10 runs**)
- **`data/manifests/test_videos.json`:** `8d6c22124cd8d2eec57f2c2407b91d99dfceb499047ed469dd42e666b9d915f9` (**PASS**)
- **`data/manifests/train_manifest_v4.json`:** `239929c1ee9b16f5e6e4b56e4dacefb3a465f8d4a2271001ac689b1e7dcbed1b` (**PASS**)
- **`data/manifests/train_manifest_v5.json`:** `b968a6f8f3dab80c36caa9e5ef7fb933eff1bb80fe82c35e18679101570ca925` (**PASS**)
- **`data/manifests/train_manifest_v6_natocc.json`:** `7fde4a37fc1da01c2bd8f45060ca879af55b45183b172e3c6e16ec4fb3f83faf` (**PASS**)
- **`data/manifests/train_manifest_v6b_lvos.json`:** `c487ecac937ecb4b4ef8397833dc8ab3750b8fd0f927a064703fcdc524771bdc` (**PASS — matched in 10/10 runs**)
- **`data/manifests/train_manifest_v7_t16_real.json`:** `a0e92641ef6c3afa6aff89ce15fb62229368d96a835d06a238903c22ae9e7b76` (**PASS — used in `g7a_8`/`g7a_9`**)
