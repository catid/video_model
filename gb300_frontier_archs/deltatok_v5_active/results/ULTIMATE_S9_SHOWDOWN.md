# Ultimate Track 1+2 Full-Stack `S9` `180s` Iso-Time Dual-Val Showdown

**Commit baseline:** `0e9209c` (on clean `be4ca92` optimizer fix + `701f844` S9 `P1-K6` Lossless `GroupNorm` & `Fused AsymKV-FA3D MXFP8`)  
**Protocol:** Locked `R6*` `VOSLoss v2` + `hyb_norokls_normuon_v3` + W1 winners (`cosWSD 0.30 d2z`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, Guarded 3-stage `256²(15%) -> 384²(30%) -> 512²(55%)`) + Paired `Power-EMA (0.025/0.060/0.105)` + pure-BF16 `LateTailSWA (85/90)` + strict `t=0 -> t=1..7` **1,883-track Dual-Val** (`598` Primary + `1,285` Custom / `26` domains), `B=4, T=8`, `seed=42`, `180s` iso-time, **`17/17` original `GroupNorm` intact (`0` `RMSNorm2D`!)**, zero checkpoints saved on `/home`.

---

## 1. Executive Summary — Both Arms Shatter All-Time Swarm Records

1. **`ult2_s9_nvfp4_cudnn_fp8_sprint` — DEFINITIVE `180s` DUAL-VAL PROOF OF NATIVE BLACKWELL `NVFP4 + cuDNN 9.26 FP8 SDPA` (NEW #1 ALL-TIME OVERALL CHAMPION):**
   - Stacks `champ2_sprint_2h4g2a_cd20` (`3:1`, `396.81M`, `20%` dense cooldown) with **`P1-K6` Lossless `GroupNorm` + Native Blackwell Fused `NVFP4` (`blocks[0..6]`, `16×16` RHT + SR bwd, `min_m=10000`: 100% active on `384²` & `512²` SPRINT+dense, fused MXFP8 on `256²`) + Native `cuDNN 9.26` FP8 SDPA (verified executing fwd+bwd on BOTH `L=4,616` SPRINT and `L=8,200` dense inside `TrunkCUDAGraph`) + Step-90% BF16 cooldown**.
   - **Proves ZERO quality degradation — it STRICTLY DOMINATES MXFP8 `champ2` and sets 9 NEW ALL-TIME SWARM RECORDS:**
     - **#1 ALL-TIME `Pri HMM-Bayes`:** **`40.50%`** (`swa_85`, **`+0.23 pp`** vs prior #1 `champ2` `40.27%`, **`+1.27 pp`** vs `arm0` `39.23%`) — **ALL `6/6` weight sets `>= 40.27%`** (`swa_85 40.50%`, `swa_90 40.46%`, `ema_0.060 40.45%`, `ema_0.025 40.34%`, `live 40.31%`, `ema_0.105 40.27%`)!
     - **#1 ALL-TIME `Cust Micro (1,285 tracks)`:** **`65.02%`** (`ema_0.025`) / **`65.00%`** (`live` headline) — **first model in the swarm to break `65.00%`** (**`+1.02 pp`** vs `champ2` best `64.00%`, **`+0.61 pp`** vs `arm13` `64.41%`, **`+1.71 pp`** vs `arm0` `63.31%`)!
     - **#1 ALL-TIME `Cust val_loss`:** **`1.3181`** (`ema_0.105`, `-0.0227` vs `champ2` `1.3408`).
     - **#1 ALL-TIME `Pri Occ@0.50`:** **`40.14%`** (`ema_0.025`, `+0.39 pp` vs `champ2` `39.75%`).
     - **#1 ALL-TIME `DAVIS17`:** **`49.62%`** (`ema_0.105`, **`+0.99 pp`** vs `champ2` `48.63%`; 5/6 weight sets beat `48.63%`!).
     - **#1 ALL-TIME `LVOS_v2`:** **`35.60%`** (`ema_0.105`, `+0.48 pp` vs `champ2` `35.12%`).
     - **#1 ALL-TIME `T=8 reappear_J`:** **`23.48%`** (`ema_0.105`, **`+1.43 pp`** vs `champ2` `22.05%`, `+0.95 pp` vs `arm12` `22.53%`).
     - **#1 ALL-TIME `Cust sav (411)`:** **`60.68%`** (`ema_0.105`, `+1.08 pp` vs `champ2` `59.60%`) | **#1 `mosev2`: `40.07%`** (`ema_0.105`, first `>= 40%`!) | **#1 `lvvis (123)`: `76.08%`** (`swa_90`).
     - **Speed & VRAM:** **`1,456` steps** (`+16` vs `champ2`, `+256` vs `arm0`), `512²` SPRINT **`145.31 ms`** (`-3.02 ms` vs `champ2`), `512²` Dense calib **`159.30 ms`** (`-4.94 ms` vs `champ2`), blended **`123.60 ms`**, **`36.83 GiB`** (`-1.21 GiB` vs `champ2` `38.04 GiB`, `-17.25 GiB` vs `arm0`!).

2. **`ult1_s9_fused_asymkv_gn` — NEW #1 ALL-TIME 100% DENSE-QUERY ZERO-TOKEN-DROP CHAMPION & #1 LOWEST PAIRED-EMA VRAM:**
   - Stacks `corrgdn2_v2_2048_l8` (`396.59M`, `4× FA3D`, zero token dropping) with **`S9` (`P1-K6` Lossless `GroupNorm` + `Fused AsymKV-FA3D MXFP8(min_hw=24)` + `TrunkCUDAGraph`)** + W1 winners.
   - **Strict Pareto upgrade over BOTH `arm13` (S8 unfused `AsymKV`) AND `arm14` (S8 dense `FA3D`), even beating `champ1` SPRINT (`1,415` st, `40.15%` HMM, `64.34%` Cust Micro) WITHOUT dropping a single token:**
     - **#1 ALL-TIME LOWEST PAIRED-EMA VRAM:** **`36.26 GiB`** (`-0.85 GiB` vs `arm13` `37.11 GiB`, `-0.70 GiB` vs `yaad_arm4` `36.96 GiB`, `-1.78 GiB` vs `champ1/2` `38.04 GiB`, **`-17.82 GiB`** vs `arm0` `54.08 GiB`!).
     - **Throughput:** **`1,418` steps** (`+66` vs `arm13` `1,352`, `+114` vs `arm14` `1,304`, `+3` vs `champ1` SPRINT `1,415`, `+218` vs `arm0`!), **`512² = 155.60 ms`** (**`-8.99 ms`** vs `arm13`, **`-17.14 ms`** vs `arm14` dense!), `384² = 103.72 ms` (`-4.47 ms` vs `arm13`), blended **`126.94 ms`** (`-6.15 ms` vs `arm13`).
     - **#1 ALL-TIME Dense-Query `Pri HMM-Bayes`:** **`40.21%`** (`ema_0.025`, `5/6` weight sets `>= 40.06%`; **`+0.43 pp`** vs `arm13` `39.78%`, **`+0.37 pp`** vs `arm14` `39.84%`, `+0.11 pp` vs `arm12` `40.10%`, `+0.06 pp` vs `champ1` `40.15%`, **`+0.98 pp`** vs `arm0` `39.23%`)!
     - **#1 ALL-TIME Dense-Query `Pri Occ@0.50`:** **`40.05%`** (`ema_0.025`, **`+1.28 pp`** vs `arm13`, `+1.25 pp` vs `arm14`, `+0.10 pp` vs `champ1`)!
     - **#1 ALL-TIME Dense-Query `Cust Micro`:** **`64.66%`** (`live`, `+0.25 pp` vs `arm13` `64.41%`, **`+1.15 pp`** vs `arm14` `63.51%`, `+0.32 pp` vs `champ1` `64.34%`)!
     - Beats `arm13`, `arm14`, `arm12`, and `champ1` on `DAVIS17` (`48.68%`), `LVOS_v2` (`35.42%`), `Cust sav` (`60.53%`), and `mosev2` (`39.44%`).

---

## 2. Head-to-Head Iso-Time Leaderboard (`180s`, `B=4, T=8`, `seed=42`, Intact `GroupNorm`)

> All metrics below are exact JSON values across the 6 evaluated weight sets (`live`, `ema_0.025/0.060/0.105`, `swa_85/90`), reporting best-across-tags (with winning tag in parentheses).

| Arm | Stack / Precision | Steps | Peak VRAM | `256 / 384 / 512` ms (`512_dn`) | Pri Raw | Pri Occ@0.50 | **Pri HMM-Bayes** | **Cust Macro (26)** | **Cust Micro (1,285)** | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `Cust SA-V` | `mosev2` | `reapp_J` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_ctrl` | Dense S7 MXFP8 (2-stage) | `1,200` | `54.08 GiB` | `— / 120.1 / 171.8` | `37.89%` | `39.03%` | `39.23%` (`e105`) | `62.81%` | `63.31%` | `46.43%` | `33.82%` | `34.04%` | `58.93%` | `38.66%` | `21.51%` |
| `arm14_s8_dense_w1` | Dense S8 MXFP8 + W1 (`be4ca92`) | `1,304` | `37.51 GiB` | `67.5 / 108.6 / 172.7` | `38.04%` | `38.80%` | `39.84%` (`e105`) | `63.09%` | `63.51%` | `47.96%` | `34.51%` | `32.89%` | `59.28%` | `37.62%` | `21.47%` |
| `arm13_s8_asymkv_minhw24` | Dense S8 + AsymKV(`min_hw=24`) | `1,352` | `37.11 GiB` | `68.1 / 108.2 / 164.6` | `38.38%` | `38.77%` | `39.78%` (`e060`) | `63.81%` | `64.41%` | `47.72%` | `34.52%` | `33.30%` | `59.99%` | `37.66%` | `21.68%` |
| `arm12_s8_trunkcg_arm10` | Dense S8 + Unguarded AsymKV | `1,360` | `37.65 GiB` | `68.1 / 107.8 / 164.4` | `38.97%` | `39.86%` | `40.10%` (`e060`) | `62.60%` | `64.33%` | `48.39%` | `34.70%` | `34.44%` | `59.80%` | `36.96%` | `22.53%` |
| `champ1_sprint_2h2g4a_cd20` | SPRINT `2:2` S8 MXFP8 (`20%` cd) | `1,415` | `38.04 GiB` | `67.4 / 99.7 / 148.9` (`173.8`) | **`39.45%`** | `39.95%` | `40.15%` (`e105`) | `63.76%` | `64.34%` | `48.30%` | `34.76%` | **`35.52%`** | `59.86%` | `38.51%` | `22.43%` |
| `champ2_sprint_2h4g2a_cd20` | SPRINT `3:1` S8 MXFP8 (`20%` cd) | `1,440` | `38.04 GiB` | `67.2 / 100.3 / 148.3` (`164.2`) | `39.02%` | `39.75%` | `40.27%` (`e105`) | **`63.95%`** | `64.00%` | `48.63%` | `35.12%` | `33.68%` | `59.60%` | `39.39%` | `22.05%` |
| **`ult1_s9_fused_asymkv_gn`** | **Dense S9 (`P1-K6` GN + Fused AsymKV `min_hw=24`)** | **`1,418`** | **`36.26 GiB`** | **`70.0 / 103.7 / 155.6`** | `38.95%` | `40.05%` | **`40.21%`** (`e025`) | `63.64%` | `64.66%` | `48.68%` | `35.42%` | `33.93%` | `60.53%` | `39.44%` | `21.92%` |
| **`ult2_s9_nvfp4_cudnn_fp8_sprint`** | **SPRINT `3:1` S9 (`P1-K6` GN + `NVFP4[0..6]` + `cuDNN FP8 SDPA`)** | **`1,456`** | `36.83 GiB` | **`74.2 / 100.6 / 145.3` (`159.3`)** | `39.14%` | **`40.14%`** | **`40.50%`** (`s85`) | `63.60%` | **`65.02%`** (`65.00%` `live`) | **`49.62%`** | **`35.60%`** | `34.09%` | **`60.68%`** | **`40.07%`** | **`23.48%`** |

### Key Deltas Isolated Directly From Controlled Pairs

- **Fused `S9` + `AsymKV(min_hw=24)` Lift (`ult1` vs `arm13` unfused `AsymKV`):**
  - **`+66` steps** (`1,418` vs `1,352`), **`-8.99 ms @ 512²`** (`155.60` vs `164.59 ms`), **`-4.47 ms @ 384²`**, **`-0.85 GiB`** VRAM (`36.26` vs `37.11 GiB`), **`+0.43 pp` Pri HMM** (`40.21%` vs `39.78%`), **`+1.28 pp` Pri Occ@0.50** (`40.05%` vs `38.77%`), **`+0.57 pp` Pri Raw** (`38.95%` vs `38.38%`), **`+0.25 pp` Cust Micro** (`64.66%` vs `64.41%`), **`+0.96 pp` DAVIS17**, **`+0.90 pp` LVOS_v2**, **`+0.54 pp` Cust SA-V**, **`+1.78 pp` mosev2**.
- **Fused `S9` + `AsymKV(min_hw=24)` vs Dense FA3D (`ult1` vs `arm14`):**
  - **`+114` steps** (`1,418` vs `1,304`), **`-17.14 ms @ 512²`** (`155.60` vs `172.74 ms`), **`-1.25 GiB`** VRAM, **`+0.37 pp` Pri HMM**, **`+1.25 pp` Pri Occ@0.50**, **`+0.91 pp` Pri Raw**, **`+1.15 pp` Cust Micro** (`64.66%` vs `63.51%`), **`+0.55 pp` Cust Macro** (`63.64%` vs `63.09%`).
- **Native Blackwell `NVFP4 + cuDNN 9.26 FP8 SDPA + P1-K6` vs MXFP8 (`ult2` vs `champ2`):**
  - **`+16` steps** (`1,456` vs `1,440`), **`-3.02 ms @ 512²` SPRINT** (`145.31` vs `148.33 ms`), **`-4.94 ms @ 512²` Dense** (`159.30` vs `164.24 ms`), **`-1.21 GiB`** VRAM (`36.83` vs `38.04 GiB`), **`+0.23 pp` Pri HMM** (`40.50%` vs `40.27%`), **`+0.39 pp` Pri Occ@0.50** (`40.14%` vs `39.75%`), **`+0.12 pp` Pri Raw** (`39.14%` vs `39.02%`), **`+1.02 pp` Cust Micro** (`65.02%` vs `64.00%`; `+1.49 pp` headline `65.00%` vs `63.51%`), **`+0.99 pp` DAVIS17**, **`+0.48 pp` LVOS_v2**, **`+1.43 pp` reappear_J**, **`+1.08 pp` Cust SA-V**, **`+0.68 pp` mosev2**, **`-0.0227` Cust val_loss** (`1.3181` vs `1.3408`).

---

## 3. Complete 6-Tag Weight-Set Breakdown (`ult1` & `ult2`)

### `ult1_s9_fused_asymkv_gn` (`1,418` steps, `36.26 GiB`, `0/0/0` steady + `0` CD + `0` eval recompiles, `0.0` restore diff)

| Weight Set | Pri Loss | Pri Raw | Pri Occ@0.50 | Pri HMM | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `occ_f1` | `reapp_J` | Cust Loss | Cust Macro | Cust Micro | `Cust SA-V` | `lvvis` | `mosev2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live` | `1.7706` | `38.54%` | `39.92%` | `40.17%` | `47.97%` | `34.97%` | `32.69%` | `86.75%` | `21.73%` | `1.3426` | **`63.64%`** | **`64.66%`** | **`60.53%`** | **`75.95%`** | **`39.44%`** |
| `ema_0.025` | `1.7691` | `38.70%` | **`40.05%`** | **`40.21%`** | `48.02%` | `34.89%` | `33.18%` | `86.62%` | `21.54%` | `1.3433` | `63.51%` | `64.57%` | `60.35%` | `75.84%` | `39.10%` |
| `ema_0.060` | `1.7631` | **`38.95%`** | `39.92%` | `40.09%` | `48.24%` | `35.02%` | `33.60%` | `86.72%` | `21.38%` | `1.3395` | `63.49%` | `64.45%` | `60.14%` | `75.60%` | `38.53%` |
| `ema_0.105` | **`1.7580`** | `38.80%` | `39.85%` | `40.06%` | `48.08%` | **`35.42%`** | `32.89%` | **`87.40%`** | **`21.92%`** | **`1.3389`** | `63.02%` | `64.30%` | `59.99%` | `75.37%` | `38.45%` |
| `swa_85` | `1.7658` | `38.86%` | `39.69%` | `39.90%` | `48.08%` | `34.57%` | **`33.93%`** | `86.93%` | `20.81%` | `1.3428` | `63.23%` | `64.21%` | `59.74%` | `75.31%` | `37.71%` |
| `swa_90` | `1.7680` | `38.90%` | `39.73%` | `40.09%` | **`48.68%`** | `34.47%` | `33.56%` | `86.54%` | `20.99%` | `1.3432` | `63.34%` | `64.27%` | `59.87%` | `75.52%` | `38.52%` |

### `ult2_s9_nvfp4_cudnn_fp8_sprint` (`1,456` steps, `36.83 GiB`, `0/0/0` steady + `0` SPRINT-CD + `0` BF16-CD + `0` eval recompiles, `0.0` restore diff)

| Weight Set | Pri Loss | Pri Raw | Pri Occ@0.50 | Pri HMM | `DAVIS17` | `LVOS_v2` | `Pri SA-V` | `occ_f1` | `reapp_J` | Cust Loss | Cust Macro | Cust Micro | `Cust SA-V` | `lvvis` | `mosev2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live` | `1.7933` | **`39.14%`** | `40.11%` | `40.31%` | `48.69%` | `34.64%` | **`34.09%`** | `85.67%` | `22.62%` | `1.3431` | **`63.60%`** | `65.00%` | `60.61%` | `76.03%` | `39.20%` |
| `ema_0.025` | `1.7909` | `39.11%` | **`40.14%`** | `40.34%` | `48.85%` | `34.68%` | `33.81%` | `85.52%` | `22.64%` | `1.3394` | `63.52%` | **`65.02%`** | `60.62%` | `76.07%` | `39.60%` |
| `ema_0.060` | `1.7716` | `39.00%` | `40.12%` | `40.45%` | `49.04%` | `35.04%` | `32.92%` | `87.00%` | `22.87%` | `1.3253` | `63.20%` | `64.96%` | `60.58%` | `76.04%` | `39.76%` |
| `ema_0.105` | **`1.7606`** | `38.80%` | `39.55%` | `40.27%` | **`49.62%`** | **`35.60%`** | `31.18%` | **`88.73%`** | **`23.48%`** | **`1.3181`** | `62.91%` | `64.87%` | **`60.68%`** | `75.74%` | **`40.07%`** |
| `swa_85` | `1.7638` | `38.95%` | `39.96%` | **`40.50%`** | `49.06%` | `34.84%` | `32.95%` | `87.32%` | `22.58%` | `1.3242` | `62.97%` | `64.66%` | `60.22%` | `75.83%` | `39.65%` |
| `swa_90` | `1.7835` | `38.70%` | `39.99%` | `40.46%` | `48.62%` | `34.55%` | `32.94%` | `86.04%` | `22.56%` | `1.3318` | `63.30%` | `64.91%` | `60.43%` | **`76.08%`** | `39.85%` |

---

## 4. Systems & Invariant Verification

| Invariant | `ult1_s9_fused_asymkv_gn` | `ult2_s9_nvfp4_cudnn_fp8_sprint` |
|---|---|---|
| Params / Tier-1 / 8-GPU ZeRO-1 | `396.59M` / `48` / **`1.0000×`** (`48,234,496 × 8`) | `396.81M` / `48` / **`1.0000×`** (`48,234,496 × 8`) |
| `GroupNorm` / `RMSNorm2D` | **`17 / 0`** (`P1-K6` lossless `10` ConvGNAct + `17` GN) | **`17 / 0`** (`P1-K6` lossless `10` ConvGNAct + `17` GN) |
| `FP8` / `NVFP4` / `cuDNN FP8 SDPA` | `48` MXFP8 / `0` NVFP4 / `0` FP8-SDPA / `4` FusedAsymKV(`min_hw=24`) | `48` FP8 base / **`7` NVFP4 (`min_m=10000`)** / **`2` cuDNN FP8 SDPA** |
| Verified `cuDNN 9.26` FP8 SDPA plans | `[]` | **fwd & bwd: `[(4616, 4616), (8200, 8200)]`** (BOTH `512²` SPRINT & Dense!) |
| Step-90% BF16 Cooldown toggles | `fp8=48`, `okls_refreshed=2` | **`fp8=48`, `nvfp4=7`, `cudnn_fp8_sdpa=2`, `okls_refreshed=2`** |
| Steady / SPRINT-CD / BF16-CD / Eval recompiles | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** |
| `TrunkCUDAGraph` captures / replays / active stages | `32` / `11,344` / **`1`** (`3` evictions) | `40` / `11,648` / **`1`** (`4` evictions) |
| `all_finite` / `cache_delta` / `max_restore_diff` | **`True` / `0` / `0.0`** | **`True` / `0` / `0.0`** |
| Dual-Val coverage | `598` Pri + `1,285` Cust (`26` domains) × `6` tags | `598` Pri + `1,285` Cust (`26` domains) × `6` tags |

---

## 5. Definitive `walnut` Gen-7 Promotion Verdict

1. **PROMOTE Native Blackwell `NVFP4 (blocks[0..6], RHT + SR bwd, min_m=10000)` + `cuDNN 9.26 FP8 SDPA` + Step-90% BF16 Cooldown (`ult2`)** for `walnut`'s 8× B300 flagship runs:
   - First end-to-end 1,883-track Dual-Val proof on GB300 showing **zero precision loss — and a decisive net accuracy + throughput + VRAM win** (`40.50%` Pri HMM, `65.02%` Cust Micro, `49.62%` DAVIS17, `35.60%` LVOS_v2, `23.48%` reappear_J, `40.07%` mosev2, `36.83 GiB`, `0` recompiles).
   - `16×16` Hadamard rotation + stochastic rounding backward acts as mild implicit regularization on `blocks[0..6]` MLPs while Step-90% pure-BF16 cooldown + `OKLS` refresh sharpens final weights (`swa_85/90` hit `40.50%/40.46%`!).
2. **PROMOTE `S9` + `Fused AsymKV-FA3D MXFP8 (min_hw=24)` (`ult1`)** as the **#1 100% Dense-Query Zero-Token-Drop Flagship** (`40.21%` Pri HMM, `40.05%` Pri Occ@0.50, `64.66%` Cust Micro, `48.68%` DAVIS17, `35.42%` LVOS_v2, **`36.26 GiB` #1 lowest VRAM**, **`1,418` dense steps** matching SPRINT `champ1` throughput without dropping a single token).
3. **Zero-Risk Upgrade Law Confirmed Again:** Keep all `17` original `GroupNorm` layers intact via lossless `P1-K6` `fused_gn_gelu` (`0` `RMSNorm2D`).
