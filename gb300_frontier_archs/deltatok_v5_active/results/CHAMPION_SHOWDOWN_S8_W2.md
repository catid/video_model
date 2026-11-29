# Track 2 Workstream 2 Wave 2 — Grand Champion `S8` Iso-Time Dual-Val Showdown

Controlled `180s` iso-time Dual-Val showdown (`seed=42`, `B=4`, `T=8`, `n_prefix=8`, `1.0000×` 8-GPU ZeRO-1 sharding parity, `>=96%` Tier-1 matrix share) combining **Track 1 Wave-3 `S8` Pure Lossless acceleration** (`S7` + `hyena_loss_wave3` + shared-pool `TrunkCUDAGraph` / `DeltaTokCUDAGraph`) with **Track 2 W1 proven recipe winners** (`cosWSD(0.30, min=0.00)`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, Guarded 3-stage `256²(15%) -> 384²(30%) -> 512²(55%)` ProgRes, paired `Power-EMA` + pure-BF16 `LateTailSWA 85/90`), **strictly keeping original `GroupNorm` intact (`0` `RMSNorm2D`)**.

**Zero checkpoints saved on `/home` | `all_finite=True` | `0` steady / SPRINT-cooldown / BF16-cooldown / eval Dynamo recompiles | `0` dynamic cache growth | `0.0` live weight restore diff across all 3 Grand Champion arms.**

---

## 1. Headline `180s` Iso-Time Dual-Val Leaderboard (`598` Primary + `1,285` Custom / `26` Domains)

| Arm | Stack & Arch | Steps | Steady ms (`256 / 384 / 512`) | Peak VRAM | Best Pri Raw `J&F` | Best Pri `Occ@0.50` | Best Pri `HMM-Bayes` | Best Cust Macro `J&F` | Best Cust Micro `J&F` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` (Dense Anchor, `f734801`) | S7 + `2H:2G:4A` (`384->512`) | `1,200` | `— / 120.1 / 171.8` | `54.08 GiB` | `37.89%` (`ema_0.025`) | `39.03%` (`ema_0.060`) | `39.23%` (`ema_0.105`) | `62.81%` (`ema_0.025`) | `63.31%` (`ema_0.025`) |
| `arm7_proven_winner_stack` (W1 Dense) | S7 + `2H:2G:4A` + W1 (`256->512`) | `1,220` | `112.7 / 120.2 / 172.2` | `54.09 GiB` | `38.47%` (`live`) | `39.04%` (`ema_0.060`) | `39.75%` (`ema_0.105`) | `62.94%` (`live`) | `63.66%` (`live`) |
| `arm9_asymkv_only` (W1 AsymKV-GN) | S7 + `AsymKV` (`384->512`) | `1,197` | `— / 125.3 / 169.2` | `53.85 GiB` | `38.67%` (`live`) | `39.79%` (`ema_0.060`) | `40.03%` (`ema_0.060`) | `63.13%` (`ema_0.060`) | `63.57%` (`ema_0.060`) |
| `arm12_s8_trunkcg_arm10` (W1 S8 Dense) | S8 + `AsymKV` + W1 (`256->512`) | `1,360` | `68.1 / 107.8 / 164.4` | **`37.65 GiB`** | `38.97%` (`live`) | `39.86%` (`live`) | `40.10%` (`ema_0.060`) | `62.60%` (`ema_0.105`) | `64.33%` (`ema_0.060`) |
| W1 `corrgdn2_sprint_2h2g4a_2048_l8` | S7 + SPRINT `2H:2G:4A` (`15%` cd) | `1,219` | `— / 132.2 / 161.0` | `54.44 GiB` | `38.59%` (`swa_90`) | `38.94%` (`ema_0.025`) | `39.81%` (`ema_0.060`) | `62.51%` (`live`) | `63.66%` (`live`) |
| W1 `corrgdn2_sprint_2h4g2a_2048_l8` | S7 + SPRINT `2H:4G:2A` (`15%` cd) | `1,169` | `— / 142.1 / 166.1` | `53.81 GiB` | `37.57%` (`live`) | `37.93%` (`live`) | `38.67%` (`live`) | `61.28%` (`ema_0.025`) | `61.60%` (`ema_0.025`) |
| W1 `deltatok_v5_active_2048_l8` | S7 + DeltaTok-v5-Active (Eager) | `895` | `— / 196.1 / 212.6` | `47.53 GiB` | `35.75%` (`live`) | `35.77%` (`live`) | `37.37%` (`live`) | `59.53%` (`live`) | `60.47%` (`live`) |
| **`champ1_sprint_2h2g4a_cd20`** | **S8 + SPRINT `2H:2G:4A` (`20%` cd) + W1** | `1,415` | `67.4 / 99.7 / 148.9` | `38.04 GiB` | **`39.45%`** (`live`, **`+1.56 pp`**) | **`39.95%`** (`ema_0.025`, **`+0.92 pp`**) | `40.15%` (`ema_0.105`, **`+0.92 pp`**) | `63.76%` (`live`, **`+0.95 pp`**) | **`64.34%`** (`live`, **`+1.03 pp`**) |
| **`champ2_sprint_2h4g2a_cd20`** | **S8 + SPRINT `2H:4G:2A` (`3:1`, `20%` cd) + W1** | **`1,440`** | **`67.2` / `100.3` / `148.3`** | `38.04 GiB` | `39.02%` (`ema_0.105`, `+1.13 pp`) | `39.75%` (`ema_0.105`, `+0.72 pp`) | **`40.27%`** (`ema_0.105`, **`+1.04 pp`**) | **`63.95%`** (`swa_85`, **`+1.14 pp`**) | `64.00%` (`ema_0.105`, `+0.69 pp`) |
| **`champ3_deltatok_v5_cg_w1`** | **S8 + `DeltaTokCUDAGraph` + W1** | `1,326` | `99.8 / 110.9 / 156.0` | `38.16 GiB` | `35.89%` (`ema_0.060`, `+0.14 pp` vs W1) | `37.11%` (`live`, `+1.34 pp` vs W1) | `38.00%` (`ema_0.025`, `+0.63 pp` vs W1) | `62.59%` (`ema_0.025`, **`+3.06 pp`** vs W1) | `63.13%` (`ema_0.025`, **`+2.66 pp`** vs W1) |

*(Deltas in `champ1`/`champ2` are vs `arm0_ctrl`; `champ3` deltas are vs Wave-1 `deltatok_v5_active_2048_l8`. `champ2` headline `best_cust_raw_tag=swa_85` achieves `63.95%` Macro / `63.51%` Micro, while `ema_0.105` achieves `63.92%` Macro / `64.00%` Micro.)*

---

## 2. Sub-Dataset, Reappearance, & High-N Domain Breakdown (Best Across Paired Weight Sets)

| Arm | Pri `DAVIS17` | Pri `LVOS_v2` | Pri `SA-V` | Pri `reappear_J` | Cust `sav(411)` | Cust `vidor(210)` | Cust `lvvis(123)` | Cust `mosev2` | Cust `fred(1)` | Cust `aot(1)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` | `46.43%` | `33.82%` | `34.04%` | `21.51%` | `58.93%` | — | — | `38.66%` | `55.78%` | `47.29%` |
| `arm12_s8_trunkcg_arm10` | `48.39%` | `34.70%` | `34.44%` | **`22.53%`** | `59.80%` | **`62.64%`** | **`75.77%`** | `36.96%` | `44.97%` | `36.66%` |
| **`champ1_sprint_2h2g4a_cd20`** | `48.30%` | `34.76%` | **`35.52%`** (`ema_0.025`) | `22.43%` (`ema_0.105`) | **`59.86%`** (`live`) | `62.25%` (`live`) | `75.11%` (`live`) | `38.51%` (`ema_0.105`) | **`63.53%`** (`swa_85`) | `30.93%` (`ema_0.025`) |
| **`champ2_sprint_2h4g2a_cd20`** | **`48.63%`** (`live`) | **`35.12%`** (`ema_0.105`) | `33.68%` (`swa_90`) | `22.05%` (`ema_0.105`) | `59.60%` (`ema_0.105`) | `61.54%` (`ema_0.105`) | `74.75%` (`ema_0.105`) | **`39.39%`** (`live`) | `59.23%` (`live`) | `46.31%` (`swa_85`) |
| **`champ3_deltatok_v5_cg_w1`** | `46.85%` (`ema_0.060`) | `34.19%` (`ema_0.105`) | `27.08%` (`swa_85`) | `22.42%` (`ema_0.105`) | `58.57%` (`ema_0.025`) | `60.74%` (`ema_0.025`) | `74.09%` (`ema_0.025`) | `39.00%` (`ema_0.105`) | `60.18%` (`swa_85`) | `36.10%` (`live`) |

---

## 3. Systems & CUDA Graph Efficiency Summary

| Arm | `400M` Compliance (`n_prefix` / Tier-1 / ZeRO-1) | FP8 / BF16 | `S8` CG Active / Captures / Replays / Evictions | Steady / SPRINT-CD / BF16-CD / Eval Recompiles | Peak VRAM Delta vs Wave-1 S7 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `champ1_sprint_2h2g4a_cd20` | `396.60M` (`8` / `97.30%` / `1.0000×`) | `48 / 0` | `8` / `40` / `11,320` / `4` | `0 / 0 / 0 / 0` | **`-16.40 GiB`** (`54.44 -> 38.04 GiB`) |
| `champ2_sprint_2h4g2a_cd20` | `396.81M` (`8` / `97.24%` / `1.0000×`) | `48 / 0` | `8` / `40` / `11,520` / `4` | `0 / 0 / 0 / 0` | **`-15.77 GiB`** (`53.81 -> 38.04 GiB`) |
| `champ3_deltatok_v5_cg_w1` | `397.25M` (`8` / `96.08%` / `1.0000×`) | `48 / 32` | `16` / `64` / `21,216` / `3` | `0 / 0 / 0 / 0` | **`-9.37 GiB`** (`47.53 -> 38.16 GiB`) |

---

## 4. Key Scientific Conclusions & `walnut` Promotion Recommendations

1. **UNANIMOUS PROMOTION WINNER — `SPRINT-VOS` + `S8` `TrunkCUDAGraph` + W1 Winners (`champ1` & `champ2`):**
   - Stacking `S8` (`TrunkCUDAGraph` + `hyena_loss_wave3`) with W1 winners (`cosWSD 0.30 d2z`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, Guarded 3-stage `256²->384²->512²` ProgRes, original `GroupNorm` intact) and `20%` dense cooldown delivered **new all-time project highs across EVERY SINGLE headline metric**, while cutting peak VRAM by **`~16 GiB`** (`54.4 -> 38.0 GiB`):
     - **`champ1_sprint_2h2g4a_cd20`** (`2H:2G:4A`, `1,415` st): **#1 Primary Raw (`39.45%`, `+1.56 pp`), #1 Primary Occ@0.50 (`39.95%`), #1 Primary `SA-V` (`35.52%`), #1 Custom `sav(411)` (`59.86%`), #1 Custom Micro (`64.34%`, `+1.03 pp`), `40.15%` HMM-Bayes** — with ALL 6 weight sets (`live`, `ema_0.025/0.060/0.105`, `swa_85/90`) scoring **`>= 40.00%` HMM-Bayes**!
     - **`champ2_sprint_2h4g2a_cd20`** (`2H:4G:2A` `3:1`, **`1,440` st**): **#1 Primary HMM-Bayes (`40.27%`, `+1.04 pp`), #1 Custom Macro (`63.95%`, `+1.14 pp`), #1 `LVOS_v2` (`35.12%`), #1 `DAVIS17` (`48.63%`), #1 `mosev2` (`39.39%`)**, and recovered `custom:aot` to `46.31%`!
   - **Why `SPRINT-VOS` Thrives on `256² -> 384² -> 512²` Without the `AsymKV` `8×8` `SA-V` Trap (`#166`):** Unlike spatial `2×2` K/V pooling (`AsymKV`, which shrinks `256²` `16×16` down to `8×8` and cost `-4.0 pp` on `SA-V` in `arm10`), Prompt-Protected `SPRINT-VOS` drops only low-saliency **background** tokens while preserving all salient/object tokens at full native **`1×` spatial resolution** (`16×16 -> 24×24 -> 32×32`). That lifted `champ1` Primary `SA-V` to **`35.52%`** (`+4.80 pp` over `arm10` and `+1.48 pp` over dense `arm0_ctrl`).
   - **`TrunkCUDAGraph` Unlocks `3:1` (`2H:4G:2A`) Scaling:** In Wave 1 without CUDA Graphs, eager `GDN2` CPU launches made `2H:4G:2A` slower (`1,169` vs `1,219` st) and `-1.14 pp` behind `2H:2G:4A`. With `S8` `TrunkCUDAGraph`, `2H:4G:2A` flipped to **faster** (`1,440` vs `1,415` st, `125.0 ms` vs `127.1 ms` blended) and jumped **`+1.60 pp`** in HMM-Bayes (`38.67% -> 40.27%`) and **`+2.67 pp`** in Custom Macro (`61.28% -> 63.95%`)!

2. **`DeltaTokCUDAGraph` (`champ3_deltatok_v5_cg_w1`) — Massive Engineering Win, Clear Spatial-Grid Diagnosis:**
   - `DeltaTokCUDAGraph` crushed the Wave-1 eager launch bottleneck cleanly: **`512²` dropped `-56.6 ms` (`212.6 -> 156.0 ms`)**, **`384²` dropped `-85.2 ms` (`196.1 -> 110.9 ms`)**, **`+48.2%` more iso-time steps (`895 -> 1,326`)**, **`-9.37 GiB` lower VRAM (`47.53 -> 38.16 GiB`)**, and **`+3.06 pp` Custom Macro (`59.53% -> 62.59%`) / `+2.66 pp` Custom Micro (`60.47% -> 63.13%`) / `+0.63 pp` Primary HMM-Bayes (`37.37% -> 38.00%`) / `reappear_J 22.42%`** (`+0.71 pp`, tying `champ1`'s `22.43%`!) with `0` recompiles across `21,216` replays.
   - **Why `champ3` Primary `SA-V` stayed at `27.08%` (`-8.44 pp` vs `champ1`):** At Stage-1 `256²` (`Hp=16, Hl=8`), `DeltaTok-v5-Active`'s coarse `s32` grid is only **`8×8` (`N_lo=64`)** — triggering the exact same `32×`-stride tiny-object bottleneck proved on `arm10`/`arm11` (`#166`).
   - **Verdict:** **PROMOTE `champ1_sprint_2h2g4a_cd20` (`2H:2G:4A`, best all-around Raw / `SA-V` / Micro) & `champ2_sprint_2h4g2a_cd20` (`2H:4G:2A` `3:1`, best HMM-Bayes / `LVOS_v2` / Custom Macro / long-horizon speed)** for immediate `walnut` `600s` & full training validation (alongside `P1-K6` lossless NHWC `GroupNorm+GELU` + `Synthetic-T16` Stage-3); **HOLD `DeltaTok-v5-Active`** for `768²+` high-res scaling where `Hl >= 24` (`s32` grid `>= 24×24`).
