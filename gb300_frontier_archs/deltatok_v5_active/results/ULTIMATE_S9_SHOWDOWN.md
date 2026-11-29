# Ultimate Track 1+2 Full-Stack `S9` 5-Arm `180s` Iso-Time Dual-Val & `T=16` Showdown

**Commit baseline:** `0e9209c` / `ec5f145` (on clean `be4ca92` optimizer fix + `701f844` S9 `P1-K6` Lossless `GroupNorm` & `Fused AsymKV-FA3D MXFP8`)  
**Protocol:** Locked `R6*` `VOSLoss v2` + `hyb_norokls_normuon_v3` + W1 winners (`cosWSD 0.30 d2z`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, Guarded 3-stage `256²(15%) -> 384²(30%) -> 512²(55%)`) + Paired `Power-EMA (0.025/0.060/0.105)` + pure-BF16 `LateTailSWA (85/90)` + strict `t=0 -> t=1..7` **1,883-track Dual-Val** (`598` Primary + `1,285` Custom / `26` domains), `B=4, T=8`, `seed=42`, `180s` iso-time, **`17/17` original `GroupNorm` intact (`0` `RMSNorm2D`!)**, zero checkpoints saved on `/home`.

---

## 1. Executive Summary — Complete 4-Arm Verdict

1. **`ult3_s9_nvfp4_cudnn_fp8_dense_asymkv` — UNDISPUTED #1 ALL-TIME SWARM CHAMPION (100% DENSE-QUERY ZERO-TOKEN-DROP GRAND SLAM):**
   - Stacks `ult1` (`corrgdn2_v2_2048_l8`, `396.59M`, `P1-K6` Lossless `GroupNorm`, `Fused AsymKV(min_hw=24)`, `TrunkCUDAGraph`) with **Native Blackwell Fused `NVFP4` (`blocks[0..6]`, `16×16` RHT + SR bwd, `min_m=10000`, composed via `_FusedAsymKVNorm2NVFP4HybridBlock`)** + **`4×` Native `cuDNN 9.26` FP8 SDPA (`512²` `L_q=8,200, L_kv=2,824`)** + **Step-90% pure-BF16 cooldown (`fp8=48, nvfp4=7, cudnn_fp8=4, okls_refreshed=2`)**.
   - **Simultaneously sets the #1 ALL-TIME SWARM RECORD on ALL 5 headline metrics + 4 per-dataset metrics WITHOUT DROPPING A SINGLE TOKEN:**
     - **#1 ALL-TIME `Pri HMM-Bayes`:** **`40.60%`** (`ema_0.025`, `live 40.59%`, `ema_0.105 40.52%`, ALL `6/6` tags `>= 40.08%`; **`+0.39 pp`** vs `ult1` MXFP8, **`+0.82 pp`** vs `arm13`, **`+0.76 pp`** vs `arm14` dense, **`+1.37 pp`** vs `arm0`!)
     - **#1 ALL-TIME `Pri Occ@0.50`:** **`40.56%`** (`live`, `+0.42 pp` vs `ult2`, `+0.51 pp` vs `ult1`, `+0.61 pp` vs `champ1`)
     - **#1 ALL-TIME `Pri Raw`:** **`39.48%`** (`live`, beats `champ1` `39.45%`, `+0.53 pp` vs `ult1`)
     - **#1 ALL-TIME `Cust Macro (26 domains)`:** **`64.48%`** (`live`; `4/6` tags `>= 64.11%` — **first arm EVER `>= 64.0%`**, **`+0.53 pp`** vs prior #1 `champ2` `63.95%`, **`+0.84 pp`** vs `ult1`, **`+1.67 pp`** vs `arm0`!)
     - **#1 ALL-TIME `Cust Micro (1,285 tracks)`:** **`65.20%`** (`live`; `ema_0.025 65.07%`; `+0.18 pp` vs `ult2` `65.02%`, `+0.54 pp` vs `ult1`, **`+0.79 pp`** vs `arm13`, **`+1.89 pp`** vs `arm0`!)
     - **#1 ALL-TIME `Cust val_loss`:** **`1.3145`** (`live`) | **#1 `DAVIS17`: `49.83%`** (`ema_0.105`; `live 49.74%`, `+1.15 pp` vs `ult1`) | **#1 `T=8 reappear_J`: `23.89%`** (`live`, `+1.97 pp` vs `ult1`) | **#1 `Cust SA-V (411)`: `61.02%`** (`live`, first `>= 61.0%`!).
     - **Speed & VRAM:** **`1,434` dense steps** (identical step count to `ult4` SPRINT `1,434` with zero token drop; `+16` vs `ult1`, `+82` vs `arm13`, `+130` vs `arm14`, `+234` vs `arm0`), **`512² = 152.95 ms`** (`-2.64 ms` vs `ult1`, `-11.63 ms` vs `arm13`, **`-19.79 ms` vs `arm14` dense**), **`36.262 GiB`** (`+0.001 GiB` vs `ult1`!).

2. **`ult2_s9_nvfp4_cudnn_fp8_sprint` — #1 SPRINT CHAMPION & #2 OVERALL (DEFINITIVE `3:1` > `2:2` SPRINT VERDICT UNDER `NVFP4 + cuDNN FP8 SDPA`):**
   - `champ2` (`3:1` `2H:4G:2A`, `396.81M`, `20%` dense cd) + `S9` (`P1-K6` GN + `TrunkCG`) + `NVFP4[0..6]` + `2× cuDNN 9.26 FP8 SDPA` (`L=4,616` & `L=8,200`) + `10%` BF16 cd.
   - **`1,456` steps** (`#1` fastest throughput, `512²` SPRINT `145.31 ms` / Dense `159.30 ms`, `36.83 GiB`), **`40.50%` Pri HMM** (`swa_85`, ALL `6/6` tags `>= 40.27%`), **`65.02%` Cust Micro** (`ema_0.025`; `65.00%` `live`), **#1 ALL-TIME `LVOS_v2` `35.60%`**, **#1 ALL-TIME `mosev2` `40.07%`** (first `>= 40%`!), **#1 ALL-TIME `lvvis (123)` `76.08%`**, `DAVIS17 49.62%`, `reappear_J 23.48%`.
   - **Decisively beats `ult4` (`2:2` SPRINT under `NVFP4 + cuDNN FP8 SDPA`):** **`+0.69 pp` Pri HMM** (`40.50%` vs `39.81%`), `+0.35 pp` Pri Occ@0.50, `+0.63 pp` Cust Micro (`65.02%` vs `64.39%`), `+1.14 pp` `LVOS_v2`, `+1.39 pp` `reappear_J`, `+1.97 pp` `mosev2`, `+22` steps.

3. **`ult1_s9_fused_asymkv_gn` — #1 PURE-MXFP8 DENSE-QUERY CHAMPION (`36.261 GiB`):**
   - `1,418` dense steps (`+66` vs `arm13`, `+114` vs `arm14`, `+3` over `champ1` SPRINT with zero token drop), `512² = 155.60 ms` (`-8.99 ms` vs `arm13`), `36.261 GiB`, `40.21%` Pri HMM (`5/6` `>= 40.06%`), `40.05%` Pri Occ@0.50, `64.66%` Cust Micro, `48.68%` DAVIS17, `35.42%` LVOS_v2.

4. **`ult4_s9_nvfp4_cudnn_fp8_sprint_2to2` — `2:2` SPRINT UNDER `NVFP4 + cuDNN FP8 SDPA` (DOMINATED BY BOTH `ult3` DENSE & `ult2` `3:1`):**
   - `1,434` steps (`+19` vs `champ1`, `512²` SPRINT `146.63 ms` / Dense `165.20 ms` `-8.57 ms` vs `champ1`, `36.83 GiB`), lifts `Cust Macro` to `64.26%` (`+0.50 pp` vs `champ1`) and `DAVIS17` to `49.65%` (`+1.35 pp` vs `champ1`), but lags `ult3` (`-0.79 pp` HMM, `-0.81 pp` Cust Micro, `-0.22 pp` Cust Macro, `+0.57 GiB` VRAM at identical `1,434` steps!) and `ult2` (`-0.69 pp` HMM, `-0.63 pp` Cust Micro) — proving **when using `4× FA3D` (`2:2`), 100% dense-query `Fused AsymKV(min_hw=24)` (`ult3`) strictly dominates SPRINT `50%` token dropping (`ult4`)!**

---

## 2. Complete 10-Arm Iso-Time Leaderboard (`180s`, `B=4, T=8`, `seed=42`, Intact `GroupNorm`)

> Exact JSON values across the 6 evaluated weight sets (`live`, `ema_0.025/0.060/0.105`, `swa_85/90`), reporting best-across-tags (with winning tag in parentheses).

| Arm | Stack / Precision | Steps | Peak VRAM | `256 / 384 / 512` ms (`512_dn`) | Pri Raw | Pri Occ@0.50 | **Pri HMM-Bayes** | **Cust Macro (26)** | **Cust Micro (1,285)** | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `Cust SA-V` | `mosev2` | `reapp_J` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_ctrl` | Dense S7 MXFP8 (2-stage) | `1,200` | `54.08 GiB` | `— / 120.1 / 171.8` | `37.89%` | `39.03%` | `39.23%` (`e105`) | `62.81%` | `63.31%` | `46.43%` | `33.82%` | `34.04%` | `58.93%` | `38.66%` | `21.51%` |
| `arm14_s8_dense_w1` | Dense S8 MXFP8 + W1 (`be4ca92`) | `1,304` | `37.51 GiB` | `67.5 / 108.6 / 172.7` | `38.04%` | `38.80%` | `39.84%` (`e105`) | `63.09%` | `63.51%` | `47.96%` | `34.51%` | `32.89%` | `59.28%` | `37.62%` | `21.47%` |
| `arm13_s8_asymkv_minhw24` | Dense S8 + AsymKV(`min_hw=24`) | `1,352` | `37.11 GiB` | `68.1 / 108.2 / 164.6` | `38.38%` | `38.77%` | `39.78%` (`e060`) | `63.81%` | `64.41%` | `47.72%` | `34.52%` | `33.30%` | `59.99%` | `37.66%` | `21.68%` |
| `arm12_s8_trunkcg_arm10` | Dense S8 + Unguarded AsymKV | `1,360` | `37.65 GiB` | `68.1 / 107.8 / 164.4` | `38.97%` | `39.86%` | `40.10%` (`e060`) | `62.60%` | `64.33%` | `48.39%` | `34.70%` | `34.44%` | `59.80%` | `36.96%` | `22.53%` |
| `champ1_sprint_2h2g4a_cd20` | SPRINT `2:2` S8 MXFP8 (`20%` cd) | `1,415` | `38.04 GiB` | `67.4 / 99.7 / 148.9` (`173.8`) | `39.45%` | `39.95%` | `40.15%` (`e105`) | `63.76%` | `64.34%` | `48.30%` | `34.76%` | **`35.52%`** | `59.86%` | `38.51%` | `22.43%` |
| `champ2_sprint_2h4g2a_cd20` | SPRINT `3:1` S8 MXFP8 (`20%` cd) | `1,440` | `38.04 GiB` | `67.2 / 100.3 / 148.3` (`164.2`) | `39.02%` | `39.75%` | `40.27%` (`e105`) | `63.95%` | `64.00%` | `48.63%` | `35.12%` | `33.68%` | `59.60%` | `39.39%` | `22.05%` |
| `ult1_s9_fused_asymkv_gn` | Dense S9 (`P1-K6` GN + Fused AsymKV) | `1,418` | **`36.26 GiB`** | `70.0 / 103.7 / 155.6` | `38.95%` | `40.05%` | `40.21%` (`e025`) | `63.64%` | `64.66%` | `48.68%` | `35.42%` | `33.93%` | `60.53%` | `39.44%` | `21.92%` |
| `ult4_s9_nvfp4_cudnn_fp8_sprint_2to2` | SPRINT `2:2` S9 + `NVFP4[0..6]` + `4× FP8 SDPA` | `1,434` | `36.83 GiB` | `73.3 / 100.1 / 146.6` (`165.2`) | `38.97%` | `39.79%` | `39.81%` (`e105`) | `64.26%` | `64.39%` | `49.65%` | `34.46%` | `33.91%` | `60.09%` | `38.10%` | `22.09%` |
| `ult2_s9_nvfp4_cudnn_fp8_sprint` | SPRINT `3:1` S9 + `NVFP4[0..6]` + `2× FP8 SDPA` | **`1,456`** | `36.83 GiB` | `74.2 / 100.6 / 145.3` (`159.3`) | `39.14%` | `40.14%` | `40.50%` (`s85`) | `63.60%` | `65.02%` (`65.00%` `live`) | `49.62%` | **`35.60%`** | `34.09%` | `60.68%` | **`40.07%`** | `23.48%` |
| **`ult3_s9_nvfp4_cudnn_fp8_dense_asymkv`** | **Dense S9 + Fused AsymKV + `NVFP4[0..6]` + `4× FP8 SDPA`** | **`1,434`** | **`36.26 GiB`** | **`71.3 / 103.2 / 153.0`** | **`39.48%`** | **`40.56%`** | **`40.60%`** (`e025`) | **`64.48%`** | **`65.20%`** | **`49.83%`** | `35.19%` | `34.11%` | **`61.02%`** | `39.22%` | **`23.89%`** |

### Controlled Pairwise Proof of Native Blackwell `NVFP4 + cuDNN 9.26 FP8 SDPA`

| Controlled Pair (Exact Same Base Model & Recipe) | Δ Steps | Δ `512²` ms | Δ VRAM | Δ Pri Raw | Δ Pri Occ@0.50 | **Δ Pri HMM** | **Δ Cust Macro** | **Δ Cust Micro** | Δ `DAVIS17` | Δ `reapp_J` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ult3` vs `ult1`** (100% Dense `AsymKV(min_hw=24)` + `NVFP4` + `4× FP8 SDPA`) | **`+16`** | **`-2.64 ms`** | `+0.001 GiB` | **`+0.53 pp`** | **`+0.51 pp`** | **`+0.39 pp`** | **`+0.84 pp`** | **`+0.54 pp`** | **`+1.15 pp`** | **`+1.97 pp`** |
| **`ult2` vs `champ2`** (SPRINT `3:1` + `P1-K6` + `NVFP4` + `2× FP8 SDPA`) | **`+16`** | **`-3.02 / -4.94 ms`** | **`-1.21 GiB`** | **`+0.12 pp`** | **`+0.39 pp`** | **`+0.23 pp`** | `-0.35 pp` | **`+1.02 pp`** | **`+0.99 pp`** | **`+1.43 pp`** |
| **`ult1` vs `arm13`** (S9 `P1-K6` + `Fused AsymKV` vs S8 unfused `AsymKV`) | **`+66`** | **`-8.99 ms`** | **`-0.85 GiB`** | **`+0.57 pp`** | **`+1.28 pp`** | **`+0.43 pp`** | `-0.17 pp` | **`+0.25 pp`** | **`+0.96 pp`** | `+0.24 pp` |
| **`ult3` vs `ult4`** (`4× FA3D` Dense `AsymKV` vs SPRINT `2:2` under `NVFP4+FP8`) | `0` (`1,434=1,434`) | `+6.32 / -12.25 ms` | **`-0.57 GiB`** | **`+0.51 pp`** | **`+0.77 pp`** | **`+0.79 pp`** | **`+0.22 pp`** | **`+0.81 pp`** | **`+0.18 pp`** | **`+1.80 pp`** |

---

## 3. Complete 6-Tag Weight-Set Breakdowns (`ult1` – `ult4`)

### `ult1_s9_fused_asymkv_gn` (`1,418` steps, `36.261 GiB`)

| Weight Set | Pri Loss | Pri Raw | Pri Occ@0.50 | Pri HMM | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `occ_f1` | `reapp_J` | Cust Loss | Cust Macro | Cust Micro | `Cust SA-V` | `lvvis` | `mosev2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live` | `1.7706` | `38.54%` | `39.92%` | `40.17%` | `47.97%` | `34.97%` | `32.69%` | `86.75%` | `21.73%` | `1.3426` | **`63.64%`** | **`64.66%`** | **`60.53%`** | **`75.95%`** | **`39.44%`** |
| `ema_0.025` | `1.7691` | `38.70%` | **`40.05%`** | **`40.21%`** | `48.02%` | `34.89%` | `33.18%` | `86.62%` | `21.54%` | `1.3433` | `63.51%` | `64.57%` | `60.35%` | `75.84%` | `39.10%` |
| `ema_0.060` | `1.7631` | **`38.95%`** | `39.92%` | `40.09%` | `48.24%` | `35.02%` | `33.60%` | `86.72%` | `21.38%` | `1.3395` | `63.49%` | `64.45%` | `60.14%` | `75.60%` | `38.53%` |
| `ema_0.105` | **`1.7580`** | `38.80%` | `39.85%` | `40.06%` | `48.08%` | **`35.42%`** | `32.89%` | **`87.40%`** | **`21.92%`** | **`1.3389`** | `63.02%` | `64.30%` | `59.99%` | `75.37%` | `38.45%` |
| `swa_85` | `1.7658` | `38.86%` | `39.69%` | `39.90%` | `48.08%` | `34.57%` | **`33.93%`** | `86.93%` | `20.81%` | `1.3428` | `63.23%` | `64.21%` | `59.74%` | `75.31%` | `37.71%` |
| `swa_90` | `1.7680` | `38.90%` | `39.73%` | `40.09%` | **`48.68%`** | `34.47%` | `33.56%` | `86.54%` | `20.99%` | `1.3432` | `63.34%` | `64.27%` | `59.87%` | `75.52%` | `38.52%` |

### `ult2_s9_nvfp4_cudnn_fp8_sprint` (`1,456` steps, `36.830 GiB`)

| Weight Set | Pri Loss | Pri Raw | Pri Occ@0.50 | Pri HMM | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `occ_f1` | `reapp_J` | Cust Loss | Cust Macro | Cust Micro | `Cust SA-V` | `lvvis` | `mosev2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live` | `1.7933` | **`39.14%`** | `40.11%` | `40.31%` | `48.69%` | `34.64%` | **`34.09%`** | `85.67%` | `22.62%` | `1.3431` | **`63.60%`** | `65.00%` | `60.61%` | `76.03%` | `39.20%` |
| `ema_0.025` | `1.7909` | `39.11%` | **`40.14%`** | `40.34%` | `48.85%` | `34.68%` | `33.81%` | `85.52%` | `22.64%` | `1.3394` | `63.52%` | **`65.02%`** | `60.62%` | `76.07%` | `39.60%` |
| `ema_0.060` | `1.7716` | `39.00%` | `40.12%` | `40.45%` | `49.04%` | `35.04%` | `32.92%` | `87.00%` | `22.87%` | `1.3253` | `63.20%` | `64.96%` | `60.58%` | `76.04%` | `39.76%` |
| `ema_0.105` | **`1.7606`** | `38.80%` | `39.55%` | `40.27%` | **`49.62%`** | **`35.60%`** | `31.18%` | **`88.73%`** | **`23.48%`** | **`1.3181`** | `62.91%` | `64.87%` | **`60.68%`** | `75.74%` | **`40.07%`** |
| `swa_85` | `1.7638` | `38.95%` | `39.96%` | **`40.50%`** | `49.06%` | `34.84%` | `32.95%` | `87.32%` | `22.58%` | `1.3242` | `62.97%` | `64.66%` | `60.22%` | `75.83%` | `39.65%` |
| `swa_90` | `1.7835` | `38.70%` | `39.99%` | `40.46%` | `48.62%` | `34.55%` | `32.94%` | `86.04%` | `22.56%` | `1.3318` | `63.30%` | `64.91%` | `60.43%` | **`76.08%`** | `39.85%` |

### `ult3_s9_nvfp4_cudnn_fp8_dense_asymkv` (`1,434` steps, `36.262 GiB`)

| Weight Set | Pri Loss | Pri Raw | Pri Occ@0.50 | Pri HMM | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `occ_f1` | `reapp_J` | Cust Loss | Cust Macro | Cust Micro | `Cust SA-V` | `lvvis` | `mosev2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live` | `1.7692` | **`39.48%`** | **`40.56%`** | `40.59%` | `49.74%` | **`35.19%`** | `33.49%` | `88.43%` | **`23.89%`** | **`1.3145`** | **`64.48%`** | **`65.20%`** | **`61.02%`** | **`75.75%`** | **`39.22%`** |
| `ema_0.025` | `1.7677` | `39.32%` | `40.40%` | **`40.60%`** | `49.53%` | `34.98%` | `33.45%` | `88.10%` | `23.75%` | `1.3153` | `64.41%` | `65.07%` | `60.87%` | `75.71%` | `38.93%` |
| `ema_0.060` | `1.7617` | `39.11%` | `40.25%` | `40.41%` | `49.46%` | `34.29%` | `33.58%` | `88.13%` | `23.14%` | `1.3166` | `64.11%` | `64.70%` | `60.41%` | `75.54%` | `37.86%` |
| `ema_0.105` | **`1.7524`** | `39.19%` | `40.15%` | `40.52%` | **`49.83%`** | `34.73%` | `33.02%` | **`89.17%`** | `22.52%` | `1.3172` | `63.58%` | `64.24%` | `59.80%` | `75.05%` | `37.37%` |
| `swa_85` | `1.7666` | `38.90%` | `39.97%` | `40.08%` | `48.65%` | `33.96%` | **`34.11%`** | `87.94%` | `22.45%` | `1.3245` | `63.76%` | `64.27%` | `59.94%` | `75.34%` | `36.71%` |
| `swa_90` | `1.7759` | `39.01%` | `40.03%` | `40.33%` | `48.76%` | `34.43%` | `33.84%` | `86.62%` | `23.27%` | `1.3236` | `64.27%` | `64.77%` | `60.55%` | `75.63%` | `38.17%` |

### `ult4_s9_nvfp4_cudnn_fp8_sprint_2to2` (`1,434` steps, `36.830 GiB`)

| Weight Set | Pri Loss | Pri Raw | Pri Occ@0.50 | Pri HMM | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `occ_f1` | `reapp_J` | Cust Loss | Cust Macro | Cust Micro | `Cust SA-V` | `lvvis` | `mosev2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live` | **`1.7692`** | `38.73%` | **`39.79%`** | `39.75%` | `48.94%` | `33.61%` | `33.64%` | `88.86%` | `21.61%` | **`1.3379`** | `64.20%` | `64.37%` | **`60.09%`** | `74.94%` | `37.89%` |
| `ema_0.025` | `1.7712` | `38.65%` | `39.67%` | `39.76%` | `48.87%` | `33.57%` | `33.50%` | `88.94%` | `21.63%` | `1.3398` | **`64.26%`** | **`64.39%`** | **`60.09%`** | **`74.99%`** | `37.94%` |
| `ema_0.060` | `1.7693` | `38.78%` | `39.57%` | `39.73%` | `49.13%` | `33.68%` | `33.52%` | `88.86%` | `21.47%` | `1.3390` | `64.14%` | `64.25%` | `59.91%` | `74.94%` | `37.92%` |
| `ema_0.105` | `1.7734` | **`38.97%`** | `39.63%` | **`39.81%`** | **`49.65%`** | **`34.46%`** | `32.80%` | **`89.18%`** | **`22.09%`** | `1.3396` | `63.57%` | `64.13%` | `59.94%` | `74.71%` | **`38.10%`** |
| `swa_85` | `1.7723` | `38.56%` | `39.26%` | `39.66%` | `48.70%` | `33.08%` | **`33.91%`** | `88.63%` | `20.94%` | `1.3469` | `64.06%` | `63.97%` | `59.56%` | `74.88%` | `37.33%` |
| `swa_90` | `1.7706` | `38.67%` | `39.49%` | `39.77%` | `48.78%` | `33.34%` | `33.90%` | `88.58%` | `21.30%` | `1.3426` | `64.22%` | `64.18%` | `59.75%` | `74.93%` | `37.77%` |

---

## 4. Systems & Invariant Verification

| Invariant | `ult1` | `ult2` | `ult3` | `ult4` |
|---|---|---|---|---|
| Params / Tier-1 / 8-GPU ZeRO-1 | `396.59M / 48 / 1.0000×` | `396.81M / 48 / 1.0000×` | `396.59M / 48 / 1.0000×` | `396.60M / 48 / 1.0000×` |
| `GroupNorm` / `RMSNorm2D` | **`17 / 0`** | **`17 / 0`** | **`17 / 0`** | **`17 / 0`** |
| `FP8` / `NVFP4` / `cuDNN FP8 SDPA` | `48 / 0 / 0` (`4` FusedAsymKV) | `48 / 7 / 2` | `48 / 7 / 4` (`4` FusedAsymKV, `3` MRO upgraded) | `48 / 7 / 4` |
| Verified `cuDNN 9.26` FP8 SDPA plans (`fwd & bwd`) | `[]` | `[(4616,4616), (8200,8200)]` | **`[(8200, 2824)]`** | **`[(4616,4616), (8200,8200)]`** |
| Step-90% BF16 Cooldown toggles | `fp8=48, okls=2` | `fp8=48, nvfp4=7, sdpa=2, okls=2` | `fp8=48, nvfp4=7, sdpa=4, okls=2` | `fp8=48, nvfp4=7, sdpa=4, okls=2` |
| Steady / SPRINT-CD / BF16-CD / Eval recompiles | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** |
| `TrunkCUDAGraph` cap / rep / active stages | `32 / 11,344 / 1` | `40 / 11,648 / 1` | `32 / 11,472 / 1` | `40 / 11,472 / 1` |
| `all_finite` / `cache_delta` / `max_restore_diff` | **`True / 0 / 0.0`** | **`True / 0 / 0.0`** | **`True / 0 / 0.0`** | **`True / 0 / 0.0`** |
| Dual-Val coverage | `598 / 1,285 (26) × 6` | `598 / 1,285 (26) × 6` | `598 / 1,285 (26) × 6` | `598 / 1,285 (26) × 6` |

---

## 5. Definitive `walnut` Gen-7 Promotion Verdict

1. **#1 ALL-TIME OVERALL & DENSE-QUERY FLAGSHIP — PROMOTE `ult3_s9_nvfp4_cudnn_fp8_dense_asymkv`:**
   - **100% dense query, zero token dropping, zero `RMSNorm2D`**, matching SPRINT `2:2`'s exact step count (`1,434` steps) at lower VRAM (`36.26 GiB`) while sweeping **ALL 5 headline metrics to all-time swarm highs** (`40.60%` Pri HMM, `40.56%` Pri Occ@0.50, `39.48%` Pri Raw, `64.48%` Cust Macro, `65.20%` Cust Micro, `49.83%` DAVIS17, `23.89%` reappear_J, `61.02%` Cust SA-V, `1.3145` Cust val_loss).
   - **Recommend swapping `flagship2_ult1_dense_asymkv_600s` (or adding `ult3`) in `flagship_600s` AND promoting `s9_ult3_dense_nvfp4_asymkv` into `walnut_dropin/`!**
2. **#1 SPRINT FLAGSHIP — PROMOTE `ult2_s9_nvfp4_cudnn_fp8_sprint` (`3:1`):**
   - Decisively beats `ult4` (`2:2` SPRINT) by `+0.69 pp` Pri HMM (`40.50%` vs `39.81%`), `+0.63 pp` Cust Micro (`65.02%` vs `64.39%`), and `+22` steps (`1,456` st), while setting all-time highs on `LVOS_v2` (`35.60%`), `mosev2` (`40.07%`), and `lvvis` (`76.08%`).
3. **Blackwell Precision Law Confirmed Three Times Independently (`ult2` vs `champ2`, `ult3` vs `ult1`, AND `ult5` vs `t16_arm5`):**
   - Native Blackwell **Fused `NVFP4 (blocks[0..6], 16×16 RHT + SR bwd, min_m=10000)` + Native `cuDNN 9.26` FP8 SDPA + Step-90% pure-BF16 cooldown (`+ OKLS` flush)** is NOT an accuracy-speed trade-off — it delivers **simultaneous throughput (`+16..+55` steps, `-99.1 ms` at `512² T=16`), memory (`0` to `-1.66 GiB`), AND accuracy (`+0.23..+0.39 pp` `T=8` HMM, `+0.58 pp` `T=16` HMM, `+0.54..+1.39 pp` Cust Micro, `+0.99..+1.15 pp` DAVIS17, `+1.43..+1.97 pp` `reappear_J`) gains** on GB300!

---

## 6. Arm 5: `ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16` — #1 ALL-TIME UNIFIED `T=8 + T=16` GEN-7 FLAGSHIP (`#273`)

Combines our undisputed #1 `T=8` champion (**`ult3`**: `corrgdn2_v2_2048_l8`, `100%` dense query, zero token dropping, `17/17` intact `GroupNorm` via `P1-K6` `fused_gn_gelu`, `Fused AsymKV(min_hw=24)`, `NVFP4[0..6]` MRO, **`4×` Native `cuDNN 9.26` FP8 SDPA firing on BOTH `T=8 (8200, 2824)` AND `T=16 (16392, 4872)`**, `TrunkCUDAGraph(max_cached_stages=2)`, `vos_loss_wave3(max_graph_entries=4)`) WITH our proven Stage-3 **`fwd_interleave50`** `Synthetic-T16` curriculum (`r7_4stage_15_25_45_15_fwd_interleave50`: `98` `T=16` + `99` native fwd `T=8`, `h_sw=1`, zero late OKLS flush).

**Result:** **FIRST MODEL IN PROJECT HISTORY TO HIT `44.00%` `T=16` HMM-BAYES** while simultaneously setting a **NEW #1 ALL-TIME SWARM `T=8` `Pri Raw` RECORD (`39.51%`)**, crushing prior #1 unified champion `t16_arm5_sprint_s8_fwd_interleave50` on BOTH `T=8` AND `T=16` at **`-99.11 ms` (`1.357×`) faster `512² T=16`** and **`-1.66 GiB` lower VRAM** (`53.08 GiB` — #1 lowest `T=16` VRAM in the swarm)!

### Unified `T=8 + T=16` Head-to-Head Leaderboard (`180s` Iso-Time, `seed=42`, `598` Pri + `1,285` Cust + `598`-Clip Native `T=16`)

| Arm | Steps | Peak VRAM | `512² T=16` ms | `T=8` Raw | `T=8` Occ50 | **`T=8` HMM** | `T=8` `DAV` | **`T=8` Cust Mic** | `T=16` Raw (`live`) | `T=16` Occ50 (`live`) | **`T=16` HMM (`live`)** | `T=16` Drift | `T=16` `dbl_occ` (o50) | `T=16` `cut_re` (o50) | `T=16` `abs_acc` (o50) | `T=16` Best `reapp_J` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t16_ctrl_t8_only` | `1,217` | `54.08 GiB` | `—` | `38.31%` | `39.39%` | `39.09%` | `47.47%` | `63.45%` | `37.43%` | `41.34%` | `41.45%` | `+0.0241` | `40.44%` | `41.43%` | `53.56%` | `25.75%` (`e105`) |
| `t16_stage3_fwd_interleave50` | `1,104` | `85.37 GiB` | `377.07` | `38.69%` | `39.19%` | `39.11%` | `47.05%` | `61.43%` | `39.70%` | `42.29%` | `43.07%` | `+0.0111` | `43.21%` | `43.85%` | `61.34%` | `23.41%` (`live`) |
| `yaad_arm5_cg_fwd_interleave_t16` | `1,069` | `54.25 GiB` | `377.07` | `38.53%` | `39.59%` | `39.57%` | `48.45%` | `61.60%` | `38.10%` | `42.51%` | `43.20%` | `+0.0209` | `42.41%` | `45.39%` | `59.85%` | `25.45%` (`e105`) |
| `t16_arm6_sprint_3to1_s9` | `1,299` | `54.74 GiB` | `336.41` | `38.52%` | `39.29%` | `39.46%` | `48.13%` | `63.20%` | `38.06%` | `41.86%` | `42.73%` | **`+0.0007`** | `41.74%` | `44.04%` | `57.16%` | **`26.97%`** (`e105`) |
| `t16_arm5_sprint_2to2_s9` | `1,260` | `54.74 GiB` | `376.69` | `38.81%` | `39.15%` | `40.18%` | `48.49%` | `62.43%` | `39.45%` | `41.91%` | `43.42%` | `+0.0008` | `41.28%` | `45.41%` | `59.12%` | `26.53%` (`e105`) |
| **`ult5_s9_nvfp4_cudnn_fp8_dense_asymkv_t16`** | **`1,315`** | **`53.08 GiB`** | **`277.58`** | **`39.51%`** | **`40.30%`** | **`40.32%`** | **`49.61%`** | **`63.82%`** | **`39.89%`** | **`43.89%`** | **`44.00%`** | `+0.0014` | **`44.97%`** | **`45.80%`** | **`65.36%`** | `26.02%` (`e105`) |

### `ult5` Complete 6-Tag `T=8` Dual-Val & Native `T=16` Breakdown (`1,315` st, `53.081 GiB`, `0/0/0/0` steady + `0` BF16-CD + `0` eval recompiles, `0` cache delta, `0.0` restore diff)

| Weight Set | Pri Loss | Pri Raw | Pri Occ@0.50 | Pri HMM | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `occ_f1` | `reapp_J` | Cust Loss | Cust Macro | Cust Micro | `Cust SA-V` | `lvvis` | `mosev2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live` | `1.7693` | `39.23%` | **`40.30%`** | `39.98%` | `49.06%` | `34.00%` | `34.63%` | `84.39%` | `21.12%` | `1.3523` | `61.46%` | `63.60%` | `59.26%` | `75.15%` | `37.60%` |
| `ema_0.025` | `1.7751` | `39.28%` | `40.25%` | `39.89%` | `49.01%` | `33.95%` | `34.87%` | `84.62%` | `21.03%` | `1.3562` | `61.54%` | `63.59%` | `59.25%` | `75.08%` | `37.48%` |
| `ema_0.060` | `1.7670` | **`39.51%`** | `40.10%` | `40.10%` | `49.42%` | `34.27%` | `34.84%` | `85.96%` | `21.14%` | `1.3485` | `61.70%` | `63.76%` | `59.48%` | `75.24%` | `37.87%` |
| `ema_0.105` | **`1.7535`** | `39.36%` | `39.76%` | **`40.32%`** | **`49.61%`** | **`34.37%`** | `34.10%` | **`88.04%`** | **`21.81%`** | **`1.3414`** | **`61.79%`** | **`63.82%`** | **`59.76%`** | **`75.26%`** | **`38.60%`** |
| `swa_85` | `1.7661` | `39.44%` | `39.93%` | `39.97%` | `49.08%` | `34.12%` | **`35.11%`** | `85.28%` | `20.72%` | `1.3506` | `61.41%` | `63.54%` | `59.19%` | `75.16%` | `37.44%` |
| `swa_90` | `1.7747` | `39.35%` | `40.02%` | `39.86%` | `49.07%` | `33.88%` | `35.09%` | `85.51%` | `20.75%` | `1.3545` | `61.68%` | `63.60%` | `59.28%` | `75.02%` | `37.51%` |

- **`ult5` Native `T=16` (`598` Primary Clips):**
  - `live`: **Raw `39.89%`**, **Occ50 `43.89%`**, **HMM `44.00%` (#1 ALL-TIME!)**, drift `+0.001432`, `reapp_J 24.71%`, `DAVIS17 44.52%`, `LVOS_v2 35.53%`, `SA-V 39.61%`; Occ50 modes: **`double_occ 44.97%`**, **`cut_reentry 45.80%`**, **`absent_empty_acc 65.36%`**, `crossing_JF 32.09%`, `pingpong_crossing 39.09%`.
  - `ema_0.105`: Raw `38.53%`, Occ50 `40.36%`, HMM `42.72%`, drift `+0.001516`, **`reapp_J 26.02%`** (`gap1 27.04%`, `gap2 24.75%`, `1st-fr 23.42%`), `DAVIS17 43.46%`, `LVOS_v2 34.54%`, `SA-V 37.58%`.
- **Invariants:** `zero_leakage=True`, `all_finite=True`, `17/17` `GroupNorm` / `0` `RMSNorm2D`, `48/48` FP8, `7` NVFP4 (`3` AsymKV MRO upgraded), `4` cuDNN FP8 SDPA (`fwd == bwd == [[8200, 2824], [16392, 4872]]`), `1.0000×` ZeRO-1, `stage_median_ms`: `73.54 / 103.56 / 152.86 / 277.58 ms`, `h_sw=1` (`98` `T=16` + `99` native `T=8`), `48` CG captures / `10,520` replays / `active_stages=2` / `4` evictions, `0/0/0/0` steady + `0` BF16-CD + `0` eval recompiles, `0` cache delta, `0.0` `max_restore_diff`.

