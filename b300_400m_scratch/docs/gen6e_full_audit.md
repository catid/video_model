# Gen 6E (`8 × 600.0 s` Full Showdown & `9 × 120.0 s` Screen) Independent Audit

**Auditor:** `vos-verifier` (CPU-only, read-only on `src/` & `scripts/`)  
**Verdict:** **PASS (`17 / 17` runs verified: `8 / 8` `gen6e_full` + `9 / 9` `gen6e_screen`, `0` NaNs/Infs, `0` leaks, `0` `sum_ratio > 1.05` violations, ALL immutable SHAs intact)**  
**Campaign Leaderboard Updated:** [`results_vos/vos_leaderboard.md`](../results_vos/vos_leaderboard.md) (`184` total runs, **`#1` All-Time = `g6e_full_3_flagship_2tap_v6b` at `56.34%` EMA / `56.67%` Occ@50 / `57.11%` S2L+HMM / `57.74%` Causal ROI-Zoom+HMM**)

---

## 1. Complete 8-Run `gen6e_full` (`600.0 s`) Verified Dual-Val & Timing Table

All values read directly from `results_vos/gen6e_full/*/summary.json` and `metrics.jsonl` (`NCCL_NVLS_ENABLE=0`, `8× B300`, `mbs=4`, `48/0` MXFP8, `1.00×/1.00×` ZeRO-1 sharding, `W3-4` `--overlap-trunk-opt=True`, `t_ema_ms=0.00 ms` across all 8 runs).

| Rank | Run | Preset (`Params`) | Dataset (`Weights`) | Steps (`act / jit s`) | **Pri EMA** `(key, swa)` / Raw | **Occ@50** | **Knee-HMM@γ** `[cΔ]` | **S2L+H** Pri `(Cust)` | **ROI-Zoom+H** Pri `(Cust)` | `D / S / L` | **Cust Mac (`µ`)** | True `[fred/aot/mosev2/dance]` | `vLoss` | `step_ms` (`opt_p50`) | `sum_ratio` | VRAM | Spikes (`gc%`) |
|---:|---|---|---|---:|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`g6e_full_3_flagship_2tap_v6b`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `v6b_lvos` (`v6b_lvos_balanced`) | `4,125` (`611.4 / 57.5`) | **`56.3408%`** (`0.105, 0.90`) / **`55.8965%`** | **`56.6651%`** | **`56.4478%@0.25`** `[-0.01]` | **`57.1124%`** (`78.01%`) | **`57.7427%`** (`78.74%`) | `69.02 / 49.64 / 50.36` | `76.53%` (`78.25%`) | `63.6 / 70.0 / 53.5 / 54.4` | **`1.2771`** | `152.6` (`3.01`) | `0.9966` | `40.09G` | **`0`** (`3.05%`) |
| 2 | `g6e_full_8_2stage_vs_3stage_v6b` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `v6b_lvos` (`v6b_lvos_balanced`) | **`4,322`** (`614.1 / 44.6`) | `55.7210%` (`0.06, 0.95`) / `55.6781%` | `56.0843%` | `55.8772%@0.25` `[-0.03]` | `56.5620%` (`76.50%`) | `56.9005%` (`78.46%`) | **`69.82`** `/ 49.42 / 47.91` | `76.53%` (`78.18%`) | `59.9 / 63.3 / 53.5 / 56.7` | `1.2856` | **`144.1`** (`3.55`) | `0.9967` | **`40.08G`** | `1` (`3.01%`) |
| 3 | `g6e_full_5_4tap_asym_mfbank_v6b` | `corrgdn2_3to1_asym_mfbank_gn_2048_l8` (`397.09M`) | `v6b_lvos` (`v6b_lvos_balanced`) | `4,287` (`613.3 / 45.5`) | `55.5966%` (`0.105, 0.90`) / `55.2367%` | `56.1183%` | `55.8860%@0.75` `[-0.09]` | `56.5122%` (`77.33%`) | `57.0423%` (`78.98%`) | `69.03 / 48.96 / 48.80` | `76.50%` (`78.12%`) | `64.2 / 54.3 / 53.9 / 55.4` | `1.2931` | `145.9` (`3.27`) | `0.9965` | `41.23G` | `2` (`3.38%`) |
| 4 | `g6e_full_4_flagship_2tap_oldwd` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `v6b_lvos` (`v6b_lvos_balanced`) | `4,114` (`613.9 / 48.7`) | `55.5136%` (`0.105, 0.95`) / `55.3322%` | `56.1251%` | `55.8108%@0.75` `[-0.12]` | `56.7664%` (`76.83%`) | `57.1461%` (**`79.05%`**) | `68.13 / 49.09 / 49.33` | `76.35%` (`78.11%`) | `61.0 / 52.9 / 53.8 / 54.4` | `1.2854` | `152.7` (`2.91`) | `0.9967` | `40.09G` | `2` (`4.01%`) |
| 5 | `g6e_full_6_m3_asym_2tap_v6b` | `corrgdn2_m3_3to1_asym_2tap_2048_l8` (`396.13M`) | `v6b_lvos` (`v6b_lvos_balanced`) | `3,766` (`609.4 / 207.6`) | `55.4625%` (`0.105, 0.85`) / `54.9746%` | `55.8002%` | `55.4996%@0.15` `[-0.02]` | `55.9242%` (`77.27%`) | `57.0010%` (`77.78%`) | `68.62 / 48.50 / 49.27` | `75.80%` (`77.48%`) | `61.7 / 65.8 /` **`54.8`** `/ 52.3` | `1.2945` | `200.4` (`4.06`) | `0.9967` | `40.09G` | `1` (`4.65%`) |
| 6 | `g6e_full_7_m3_asym_mfbank_v6b` | `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8` (`397.59M`) | `v6b_lvos` (`v6b_lvos_balanced`) | `3,557` (`613.6 / 46.7`) | `55.1887%` (`0.105, 0.85`) / `54.7640%` | `55.4942%` | `55.3616%@0.75` `[-0.03]` | `55.7912%` (`76.97%`) | `56.7014%` (`78.12%`) | `68.10 / 49.25 / 48.21` | `76.00%` (`77.55%`) | `62.9 / 68.5 / 53.9 / 53.9` | `1.3046` | `175.9` (`3.77`) | `0.9971` | `41.25G` | **`0`** (`2.95%`) |
| 7 | `g6e_full_2_flagship_2tap_v6` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `v6_natocc` (`v6_natocc_balanced`) | `4,207` (`618.5 / 63.7`) | `55.0991%` (`0.105, 0.95`) / `54.8196%` | `55.6719%` | `55.4384%@0.75` `[-0.07]` | `55.9005%` (**`78.06%`**) | `56.4951%` (`79.03%`) | `67.97 / 48.89 / 48.44` | **`77.26%`** (`78.15%`) | `62.0 / 66.4 / 53.3 / 56.9` | `1.2966` | `154.5` (`2.78`) | `0.9967` | `40.09G` | `1` (`2.85%`) |
| 8 | `g6e_full_1_v4_gen6c2_ctrl` | `corrgdn2_v2_2048_l8` (`396.59M`) | `v4` (`v4_balanced_hard`) | `3,951` (`612.5 / 41.7`) | `54.5430%` (`0.105, 0.95`) / `54.3148%` | `55.4092%` | `54.6040%@0.50` `[-0.01]` | `55.6054%` (`77.60%`) | `56.0310%` (`78.80%`) | `68.88 / 45.58 / 49.18` | `76.86%` (**`78.50%`**) | **`64.4`** `/ 65.6 / 53.6 /` **`57.9`** | `1.3087` | `156.5` (`2.79`) | `0.9968` | `41.52G` | `1` (`3.80%`) |

### Verified `gen6e_screen` (`9 × 120.0 s`) Integrity Summary
All 9 runs in `results_vos/gen6e_screen/` (`g6e_0..8`) verified: `0` NaNs/Infs, **`0` spikes across all 9 runs**, `sum_ratio ∈ [0.9976, 0.9983] <= 1.05`, leader `g6e_8_3to1_mfbank_prog3` (`46.25%` EMA / `772` st) & `g6e_4_3to1_asym_gn` (`46.00%` EMA / `69.50%` Cust).

---

## 2. Verified Causal Single-Factor Deltas (`600.0 s`)

| Comparison | Isolated Variable | Primary EMA Δ | Raw Δ | `ROI-Zoom+HMM` Pri Δ | Notable Per-Dataset / Efficiency Impact |
|---|---|---:|---:|---:|---|
| `#3` vs Gen 6C `#1` (`gen6c_2`) | Full Gen 6E Champion Stack | **`+3.58 pp`** (`52.76 → 56.34%`) | **`+2.78 pp`** | **`+4.98 pp`** vs 6C EMA (`57.74%`) | `+1,346` steps (`+48.4%`), `-15.0 GB` VRAM, first `>50%` `LVOS_v2` (`50.36%`) |
| `#1` vs Gen 6C `#1` (`gen6c_2`) | Pure Systems + Recipe (`v4`, `corrgdn2_v2`) | **`+1.78 pp`** (`52.76 → 54.54%`) | **`+1.19 pp`** | — | `+1,172` steps (`+42.2%`), `-13.5 GB` VRAM, `+0.83 pp` Cust Macro (`76.86%`) |
| `#3` vs `#2` | `v6b_lvos_balanced` vs `v6_natocc_balanced` | **`+1.24 pp`** (`55.10 → 56.34%`) | **`+1.08 pp`** | **`+1.25 pp`** | **`+1.92 pp` LVOS (`48.44 → 50.36%`)**, `+1.05 pp` DAVIS, `+0.75 pp` SA-V, `-0.0195` vLoss |
| `#3` vs `#4` | Horizon-Law Tier-B WD (`0.008/0.028/0.020`) vs Legacy WD (`0.015/0.043/0.030`) | **`+0.83 pp`** (`55.51 → 56.34%`) | **`+0.56 pp`** | **`+0.60 pp`** | `+0.89` DAVIS, `+1.03` LVOS, `+17.1` `aot`, `0` vs `2` spikes |
| `#3` vs `#5` | `2-Tap` vs `4-Tap` Decoder | **`+0.74 pp`** (`55.60 → 56.34%`) | **`+0.66 pp`** | **`+0.70 pp`** | `-1.14 GB` VRAM, `+1.56` LVOS, `+0.68` SA-V, `0` vs `2` spikes |
| `#3` vs `#8` | 3-Stage (`256→384→512`) vs 2-Stage (`384→512`) ProgRes | **`+0.62 pp`** (`55.72 → 56.34%`) | `+0.22 pp` | **`+0.84 pp`** | `+2.45` LVOS (`47.91 → 50.36%`); `#8` hit all-time DAVIS `69.82%` & `144.1 ms` |
| `#3` vs `#6/#7` | Standard `3:1 GDN2` vs `GDN2-M3` | **`+0.88–1.15 pp`** | `+0.92–1.13 pp` | **`+0.74–1.04 pp`** | `+359..568` more steps (`-12..14 ms/st` @ `512²`) |
| All 8 runs | Causal `ROI-Zoom` (+HMM) vs Ungated EMA | — | — | **`+1.18 to +1.54 pp` Pri** / **`+1.84 to +2.74 pp` Cust** | Zero train cost; `#4` hits `79.09%` Cust, `#3` hits `57.74%` Pri / `78.74%` Cust |

---

## 3. Forensic Audit Notes & Non-Blocking Findings

1. **Exact 4-Decimal Parity vs `#675` (`8/8` PASS) with Two Minor Clarifications:**
   - **Loss Spikes:** Champion `#3` (`g6e_full_3_flagship_2tap_v6b`) and `#7` (`g6e_full_7_m3_asym_mfbank_v6b`) had strictly **`0` spikes**. The other 6 runs recorded `1–2` mild transient `loss_spike_count` events (`#1:1, #2:1, #4:2, #5:2, #6:1, #8:1`; `max_late_loss` bounded `1.53–1.75`, `grad_clip_frac 2.85–4.65%`, **zero NaNs/Infs** across all `32,327` training steps).
   - **Custom `[m/d]` Column in `#675`:** `#675` displayed `sav` (`74.8–75.6%`) and `vidor` (`74.9–77.2%`) in the `[m/d]` bracket slots. True Custom `per_dataset` values from `summary.json` are `mosev2` (`n=40`): `53.3–54.8%` (Champion `#3 = 53.5%`, `#1` `#6 = 54.8%`) and `dancetrack` (`n=15`): `52.3–57.9%` (Champion `#3 = 54.4%`, `#1` `#1 = 57.9%`).
2. **Active Compute Time Consistency (`609.4–618.5 s`):** All 8 runs completed within `+1.6%..+3.1%` of `600.0 s` active compute (`median = 613.5 s`, spread `±4.5 s` across all 8 runs — fair iso-time comparison).
3. **`scripts/plot_vos_results.py:373` Minor Bug Flagged:** `_is_full_budget_record()` currently checks `r.phase in ("gen2_full", "gen3", "gen4") or r.phase.endswith("_full")`, omitting `r.phase == "gen6"`. While `scripts/` is under code freeze, `results_vos/vos_leaderboard.md` Headline Summary was updated directly to crown `g6e_full_3_flagship_2tap_v6b` (`56.34%`); add `"gen6"` to `_is_full_budget_record()` during the next `scripts/` edit.

---

## 4. Shard-Level Zero-Leakage & Immutable SHA-256 Verification

### Shard-Level Disjointness Audit (100% of Clips & Recordings Scanned)
| Train Manifest | Scanned Clips (`Unique IDs`) | Unique Recordings | vs `val_videos` (`598`) | vs `custom_val` (`1,285`) | vs `test_videos` (`278`) | vs `val_blocklist` (`7,657` keys) |
|---|---:|---:|---:|---:|---:|---:|
| `train_manifest_v4.json` | `47,310` (`47,310`) | `19,086` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `train_manifest_v6_natocc.json` | `67,985` (`67,985`) | `31,968` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `train_manifest_v6b_lvos.json` | `70,425` (`70,425`) | `32,293` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |

### Immutable Disk & Embedded `summary.json` SHA-256 Verification
- **`results/` + `results_d4096/` tree hash:** `f25cd378992ed1c5097af263b0f260ab26303c1a0230f4d4e2f0e482e041d97a` (**PASS — untouched**)
- **`data/manifests/val_videos.json`:** `4484cfb5c484cb173c9b7840796fd00e54279fd64db413846bef38d535ab4f06` (**PASS — matched in 17/17 runs**)
- **`data/manifests/custom_val_videos.json`:** `239345defbce43048a461b07e83141c478b43c6838807382dae05ae09b93ba37` (**PASS — matched in 17/17 runs**)
- **`data/manifests/test_videos.json`:** `8d6c22124cd8d2eec57f2c2407b91d99dfceb499047ed469dd42e666b9d915f9` (**PASS**)
- **`data/manifests/train_manifest_v4.json`:** `239929c1ee9b16f5e6e4b56e4dacefb3a465f8d4a2271001ac689b1e7dcbed1b` (**PASS**)
- **`data/manifests/train_manifest_v5.json`:** `b968a6f8f3dab80c36caa9e5ef7fb933eff1bb80fe82c35e18679101570ca925` (**PASS**)
- **`data/manifests/train_manifest_v6_natocc.json`:** `7fde4a37fc1da01c2bd8f45060ca879af55b45183b172e3c6e16ec4fb3f83faf` (**PASS**)
- **`data/manifests/train_manifest_v6b_lvos.json`:** `c487ecac937ecb4b4ef8397833dc8ab3750b8fd0f927a064703fcdc524771bdc` (**PASS — matched in all 6 `v6b` runs**)
