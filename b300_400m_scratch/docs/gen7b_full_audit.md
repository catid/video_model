# Gen 7B (`8 × 600.0 s` Mega-Showdown) Independent Audit

**Auditor:** `vos-verifier` (CPU-only, read-only on `src/` & `scripts/`)  
**Verdict:** **PASS (`8 / 8` runs verified: `38,132` total steps, `0` NaNs/Infs, `0` `sum_ratio > 1.05` violations, `8/8` identical 6-phase timing counts, `7/7` Gen 7B `training_config` fields verified, ALL 8 locked manifest SHAs + `results/`/`results_d4096/` SHA intact)**  
**Campaign Leaderboard Updated:** [`results_vos/vos_leaderboard.md`](../results_vos/vos_leaderboard.md) (`194 → 202` total runs):
- **👑 New `#1` All-Time Primary Champion (`g7b_7_ult3_2h2g4a_ps4x_nvfp4`):** **`57.48%`** Pri EMA (`+1.14 pp` vs Gen 6E `56.34%`, `+4.72 pp` vs Gen 6C!) | **`57.37%`** Raw | **`58.15%`** Occ@50 | **`58.23%`** S2L+HMM | **`58.68%`** Causal ROI-Zoom+HMM | **`70.47 / 50.67 / 51.29`** D/S/L (`#1` all three!) | **`37.31%`** `reapp_J` | **`1.2571`** vLoss | **`5,239`** steps (`120.1 ms` mean, `opt_p50=0.329 ms`, `34.99 GB`)
- **👑 New `#1` All-Time Custom Champion (`g7b_6_2tap_ic2_devos_nvfp4`):** **`77.68%`** Cust Macro (`+1.15 pp` vs Gen 6E Champion!) | **`78.62%`** Cust µ | **`78.62%`** Cust S2L+HMM | **`79.59%`** Cust ROI-Zoom (`#1 fred 65.82%`, `#1 aot 70.27%`, `#1 mosev2 56.13%`, `70.30%` DAVIS17)

---

## 1. Complete 8-Run `gen7b_full` (`600.0 s`) Verified Dual-Val & Timing Table

All values independently extracted from `results_vos/gen7b_full/*/summary.json` and `metrics.jsonl` (`NCCL_NVLS_ENABLE=0`, `8× B300`, `mbs=4`, `v6b_lvos_balanced` SHA `c487ecac`, `48/0` MXFP8, `1.00×/1.00×` ZeRO-1 sharding, `stem_norm="gn"` across `8/8` with ZERO `RMSNorm2D`, `S9 fused_gn_gelu=True`, `W3-4` active `8/8`, `t_ema_ms=0.00 ms` `8/8`, exposed `opt_total_ms p50 ∈ [0.320, 0.334] ms`, identical 6-phase counts `steps - 10` across `8/8`). **100% 4-decimal parity verified against `#732`.**

| Rank | Run | Preset (`Params`) | Prec (`NVFP4 / SDPA`) | Steps (`act / jit s`) | **Pri EMA** `(key, swa)` / Raw | `J / F` | **Occ@50** `(Best)` | **Knee-HMM@γ** `[cΔ]` | **S2L+H** Pri `(Cust)` | **ROI-Zoom / RZ+H** Pri `(Cust)` | `D / S / L` | `rJ / dr` | **Cust Mac (`µ`)** | `[fred/aot/mosev2/dance]` | `vLoss` | `step_ms` (`opt_p50`) | `sum_ratio` (`c6`) | VRAM | Spk (`gc%`) |
|---:|---|---|---|---:|---|---|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| **1** | **`g7b_7_ult3_2h2g4a_ps4x_nvfp4`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.73M`) | `NVFP4 + 4×FP8` | **`5,239`** (`612.5 / 45.4`) | **`57.4766%`** (`0.105, s95:57.30`) / **`57.3687%`** | **`53.96 / 60.99`** | **`58.1545%`** (`58.15@0.5`) | **`57.7886%@0.75`** `[-0.22]` | **`58.2276%`** (`77.01%`) | **`58.45 / 58.6823%`** (`78.99 / 78.84%`) | **`70.47 / 50.67 / 51.29`** | **`37.31`** `/ -7.59` | `76.05%` (`78.57%`) | `58.98 / 49.40 / 55.32 / 54.88` | **`1.2571`** | **`120.1`** (`0.329`) | `0.9969` (`5229`) | `34.99G` | `4` (`2.58%`) |
| **2** | **`g7b_1_2tap_s9_mxfp8_ctrl`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `MXFP8` | `4,622` (`606.5 / 99.6`) | `56.7832%` (`0.06, s85:56.65`) / `56.6632%` | `53.38 / 60.19` | `57.2080%` (`57.21@0.5`) | `57.0737%@0.75` `[-0.06]` | `57.3768%` (`76.61%`) | `58.12 / 58.3693%` (`79.11 / 79.07%`) | `69.94 / 50.27 / 50.14` | `36.68 / -7.24` | `76.55%` (`78.31%`) | `64.75 / 59.90 / 54.86 / 53.40` | `1.2749` | `141.4` (`0.326`) | `0.9974` (`4612`) | `37.72G` | `4` (`2.70%`) |
| **3** | **`g7b_4_ps4x_s9_nvfp4_flagship`** | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.94M`) | `NVFP4 + 2×FP8` | `5,170` (`609.8 / 45.4`) | `56.7291%` (`swa_90, s90:56.73`) / `56.4242%` | `53.38 / 60.08` | `57.1458%` (`57.15@0.5`) | `56.8889%@0.75` `[-0.03]` | `57.3324%` (`77.15%`) | `58.40 / 58.4352%` (`78.74 / 78.72%`) | `69.82 / 50.46 / 49.90` | `35.15 / -7.36` | `76.01%` (`78.27%`) | `55.55 / 68.03 / 55.59 / 56.13` | `1.2772` | `121.2` (`0.321`) | `0.9971` (`5160`) | **`34.72G`** | **`1`** (`2.61%`) |
| 4 | `g7b_2_2tap_s9_nvfp4_ult` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `NVFP4 + 2×FP8` | `4,674` (`608.0 / 55.7`) | `56.6760%` (`0.105, s95:56.29`) / `56.2863%` | `53.20 / 60.15` | `57.4149%` (`57.41@0.5`) | `57.0241%@0.75` `[-0.10]` | `57.5768%` (`77.17%`) | `57.83 / 58.0313%` (`78.26 / 78.24%`) | `69.61 / 50.46 / 49.96` | `36.70 / -6.85` | `75.91%` (`78.16%`) | `55.85 / 59.94 / 53.61 / 57.20` | `1.2767` | `133.0` (`0.334`) | `0.9970` (`4664`) | `37.72G` | `5` (`2.67%`) |
| 5 | **`g7b_6_2tap_ic2_devos_nvfp4`** | `corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8` (`396.47M`) | `NVFP4 + 2×FP8` | `4,302` (`610.4 / 165.6`) | `56.3456%` (`0.105, s85:56.02`) / `55.9043%` | `52.86 / 59.83` | `56.8578%` (`56.86@0.5`) | `56.5501%@0.50` `[-0.04]` | `57.3769%` (**`78.62%`**) | `57.07 / 57.1713%` (**`79.59 / 79.57%`**) | `70.30 / 49.21 / 49.53` | `36.06 / -6.90` | **`77.68%`** (**`78.62%`**) | **`65.82 / 70.27 / 56.13`** `/ 56.47` | `1.2720` | `162.5` (`0.327`) | `0.9977` (`4292`) | `40.45G` | **`1`** (`2.91%`) |
| 6 | `g7b_5_ps4x_ic2_devos_nvfp4` | `corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8` (`396.50M`) | `NVFP4 + 2×FP8` | `4,726` (`608.2 / 128.6`) | `56.1215%` (`0.06, s85:56.11`) / `55.8526%` | `52.43 / 59.81` | `56.8533%` (`56.95@0.6`) | `56.3284%@0.75` `[-0.09]` | `57.0740%` (`77.80%`) | `57.36 / 57.5148%` (`79.13 / 79.10%`) | `70.27 / 49.07 / 49.03` | `35.31 /` **`-6.45`** | `76.82%` (`78.56%`) | `61.47 / 70.20 / 55.67 / 55.46` | `1.2713` | `138.8` (`0.330`) | `0.9973` (`4716`) | `37.46G` | `4` (`3.70%`) |
| 7 | `g7b_3_ps4x_s9_mxfp8` | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.94M`) | `MXFP8` | `5,117` (`608.6 / 47.3`) | `55.9775%` (`0.105, s90:55.64`) / `55.6423%` | `52.55 / 59.40` | `57.2000%` (`57.20@0.5`) | `56.3918%@0.75` `[-0.11]` | `57.1447%` (`77.10%`) | `57.93 / 58.2063%` (`79.06 / 79.04%`) | `69.41 / 49.46 / 49.06` | `36.51 / -7.49` | `76.35%` (`78.55%`) | `58.62 / 61.10 / 54.18 /` **`57.63`** | `1.2845` | `121.4` (`0.332`) | `0.9963` (`5107`) | **`34.72G`** | `3` (`2.44%`) |
| 8 | `g7b_8_ps4x_nvfp4_stage4_t16_inter50` | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.94M`) | `NVFP4 + T16i` | `4,282` (`565.3 / 64.9`) | `55.3568%` (`0.06, s90:55.34`) / `55.1890%` | `52.02 / 58.69` | `56.3278%` (`56.33@0.5`) | `55.7367%@0.75` `[-0.10]` | `56.3259%` (`76.78%`) | `56.42 / 56.5775%` (`78.71 / 78.65%`) | `68.88 / 48.80 / 48.38` | `36.05 / -7.60` | `75.69%` (`77.42%`) | `61.02 / 51.08 / 54.82 / 56.05` | `1.3005` | `137.5` (**`0.320`**) | `0.9974` (`4272`) | `61.85G` | `4` (`3.85%`) |

---

## 2. Verified Causal Single-Factor Deltas (`600.0 s`)

| Comparison | Isolated Variable | Primary EMA Δ | Raw Δ | `Occ@50` Δ | `RZ+H` Pri Δ | `Cust Mac (RZ)` Δ | Key Efficiency & Per-Dataset Finding |
|---|---|---:|---:|---:|---:|---:|---|
| **`g7b_7` vs `g6e_full_3`** | **Full Gen 7B Champion vs Gen 6E Champion** | **`+1.14 pp`** (`56.34 → 57.48%`) | **`+1.47 pp`** | **`+1.49 pp`** (`58.15%`) | **`+0.94 pp`** (`58.68%`) | `-0.48` (`+0.24` RZ) | **`+1,114` st (`+27.0%`)**, **`-5.10 GB` VRAM**, `opt_p50 3.01 → 0.329 ms`, `#1` D/S/L (`70.47/50.67/51.29`), `+2.56` `reapp_J`, `-0.0200` vLoss |
| **`g7b_1` vs `g6e_full_3`** | **Pure Gen 7B Lossless S9 + W3-1c + F1b Infra** (`2-Tap` MXFP8) | **`+0.44 pp`** (`56.34 → 56.78%`) | **`+0.77 pp`** | **`+0.54 pp`** | **`+0.63 pp`** (`58.37%`) | `+0.02` (**`+0.36` RZ `79.11%`**) | **`+497` st (`+12.0%`)**, **`-2.37 GB` VRAM**, `opt_p50 3.01 → 0.326 ms` (`9.2×`), `+1.93` `reapp_J` |
| **`g7b_7` vs `g7b_4`** | **`2H:2G:4A` (`4× AsymKV + 4× FP8-SDPA`) vs `3:1` (`2H:4G:2A`)** | **`+0.75 pp`** (`56.73 → 57.48%`) | **`+0.94 pp`** | **`+1.01 pp`** (`58.15%`) | **`+0.25 pp`** (`58.68%`) | `+0.04` (`+0.25` RZ) | **BOTH faster (`+69` st, `120.1` vs `121.2 ms`) AND stronger** (`+1.39` LVOS `51.29%`, `+2.16` `reapp_J`, `-0.0201` vLoss, `+0.30` Cust µ) |
| `g7b_4` vs `g7b_3` | `NVFP4[0..6] + FP8-SDPA` on `PS4x-GN` | **`+0.75 pp`** (`55.98 → 56.73%`) | **`+0.78 pp`** | `-0.05 pp` | **`+0.23 pp`** | `-0.34` (`-0.32` RZ) | `+53` st, `-4.0 ms @ 512²`, `+0.00 GB` VRAM, `1` vs `3` spikes, `+1.00` SA-V, `+0.84` LVOS |
| `g7b_2` vs `g7b_1` | `NVFP4[0..6] + FP8-SDPA` on `2-Tap` | `-0.11 pp` (`56.78 → 56.68%`) | `-0.38 pp` | **`+0.21 pp`** | `-0.34 pp` | `-0.64` (`-0.85` RZ) | `+52` st, `-4.0 ms @ 512²`, `+0.00 GB` VRAM, `+0.20` S2L+H (`57.58%`) |
| **`g7b_6` vs `g7b_2`** | **`IC2-DeVOS + L_unc` on `2-Tap` (`NVFP4`)** | `-0.33 pp` | `-0.38 pp` | `-0.56 pp` | `-0.86 pp` | **`+1.77` (`+1.33` RZ `79.59%`)** | **All-Time `#1` Custom (`77.68%` Mac / `78.62%` µ / `79.59%` RZ)**, `+9.97` `fred`, `+10.33` `aot`, `+0.69` DAVIS (`70.30%`), `1` vs `5` spikes despite `-372` st |
| **`g7b_5` vs `g7b_4`** | **`IC2-DeVOS + L_unc` on `PS4x-GN` (`NVFP4`)** | `-0.61 pp` | `-0.57 pp` | `-0.29 pp` | `-0.92 pp` | **`+0.81` (`+0.39` RZ `79.13%`)** | **`-6.45%` best drift (`+0.91 pp`)**, `+5.92` `fred`, `+2.17` `aot`, `+0.45` DAVIS (`70.27%`), `-0.0059` vLoss despite `-444` st |
| `g7b_8` vs `g7b_4` | Stage-4 `T=16` `real70 + inter50` | `-1.37 pp` | `-1.24 pp` | `-0.82 pp` | `-1.86 pp` | `-0.32` (`-0.03` RZ) | Ended `34.7 s` early (`565.3 s`, `-888` st) due to `[self-calib C3]` pure-`T=16` extrapolation bug (`#732`, fixed in Gen 8A) |

---

## 3. Forensic Audit Notes & Non-Blocking Findings

1. **`F6a` Zero-Alloc 6-Phase Timing Accounting Verified Across All `38,132` Steps (`8/8` PASS):** Every single run logged **exact identical 6-phase sample counts** (`data_ms`, `fwd_ms`, `bwd_allreduce_ms`, `opt_total_ms`, `t_ema_ms`, `step_total_ms` all equal `completed_steps - 10`), yielding **`sum_ratio ∈ [0.9963, 0.9977] <= 1.05`** (`0` violations; per-logged-step max `0.9999`), exposed `opt_total_ms p50 ∈ [0.320, 0.334] ms`, and `t_ema_ms = 0.00 ms`.
2. **Gen 7B `training_config` Serialization (`7/7` Fields Verified on `8/8` Runs):** All 8 `summary.json` files cleanly serialize `fused_gn_gelu=True`, `nvfp4_mlp`, `nvfp4_min_m=10000`, `nvfp4_skip_last_n=1`, `fp8_sdpa_allow_asym_t8`, `fp8_cd_flush_okls="auto"`, and `t16_t8_interleave_prob`.
3. **Active Compute Time Consistency (`606.5–612.5 s` on `g7b_1..7`; `565.3 s` on `g7b_8`):** All 7 `T=8` runs (`g7b_1..7`) completed tightly within `606.5–612.5 s` (`median 608.6 s`, spread `±3.0 s` — fair iso-time comparison). Only `g7b_8` finished `34.7 s` early (`565.3 s`) due to the `[self-calib C3]` pure-`T=16` extrapolation bug (`#732`, queued for Gen 8A Lane 4).
4. **Transient Spikes vs Late-Stage Stability (`0` NaNs/Infs Across `38,132` Steps):** Each run recorded `1–5` mild transient `loss_spike_count` events (`g7b_4/6: 1`, `g7b_3: 3`, `g7b_1/5/7/8: 4`, `g7b_2: 5`), while late-stage `[80–100%]` loss remained tightly bounded (`max_late_loss ∈ [1.15, 1.36]`, `grad_clip_frac ∈ [2.44%, 3.85%]`, **`0` NaNs/Infs**).

---

## 4. Immutable Disk & Embedded `summary.json` SHA-256 Verification

- **`results/` + `results_d4096/` tree hash:** `f25cd378992ed1c5097af263b0f260ab26303c1a0230f4d4e2f0e482e041d97a` (**PASS — untouched**)
- **`data/manifests/val_videos.json`:** `4484cfb5c484cb173c9b7840796fd00e54279fd64db413846bef38d535ab4f06` (**PASS — matched in 8/8 runs**)
- **`data/manifests/custom_val_videos.json`:** `239345defbce43048a461b07e83141c478b43c6838807382dae05ae09b93ba37` (**PASS — matched in 8/8 runs**)
- **`data/manifests/test_videos.json`:** `8d6c22124cd8d2eec57f2c2407b91d99dfceb499047ed469dd42e666b9d915f9` (**PASS**)
- **`data/manifests/train_manifest_v4.json`:** `239929c1ee9b16f5e6e4b56e4dacefb3a465f8d4a2271001ac689b1e7dcbed1b` (**PASS**)
- **`data/manifests/train_manifest_v5.json`:** `b968a6f8f3dab80c36caa9e5ef7fb933eff1bb80fe82c35e18679101570ca925` (**PASS**)
- **`data/manifests/train_manifest_v6_natocc.json`:** `7fde4a37fc1da01c2bd8f45060ca879af55b45183b172e3c6e16ec4fb3f83faf` (**PASS**)
- **`data/manifests/train_manifest_v6b_lvos.json`:** `c487ecac937ecb4b4ef8397833dc8ab3750b8fd0f927a064703fcdc524771bdc` (**PASS — matched in 8/8 runs**)
- **`data/manifests/train_manifest_v7_t16_real.json`:** `a0e92641ef6c3afa6aff89ce15fb62229368d96a835d06a238903c22ae9e7b76` (**PASS — used in `g7b_8`, `0` leaks verified in [`docs/gen7a_screen_audit.md`](gen7a_screen_audit.md)**)
