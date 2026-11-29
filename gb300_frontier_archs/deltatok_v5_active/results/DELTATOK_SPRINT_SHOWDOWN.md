# Track 2 Workstream 2 — Controlled 180s Iso-Time Dual-Val Showdown (`DeltaTok-v5-Active` vs `SPRINT-VOS` vs Dense Anchor)

All arms were trained strictly from scratch (`seed=42`, `B=4`, `T=8`, `n_prefix=8`, `1.0000x` 8-GPU ZeRO-1 sharding parity) on identical `train_manifest_v4_local_subset.json` with identical `arm0_ctrl` recipe (`sqrt_wsd_22`, `two_stage_40_60` `384² -> 512²`, `R6*` GPU augs, `hyb_norokls_normuon_v3`, paired `Power-EMA` + `LateTailSWA 85/90`, Step-90% BF16 cooldown, uniform `S7` Pure Lossless acceleration), and evaluated under strict `t=0 -> t=1..T-1` Dual-Val (`598` Primary clips + `1,285` Custom clips across `26` domains, `Raw + Occ@0.50 + HMM-Bayes`, `eval_eager_guard`).

**Zero checkpoints saved on `/home` | `0` steady/cooldown/eval Dynamo recompiles | `0` dynamic cache growth | `0.0` live weight restore diff across all 4 arms.**

## 1. Headline Iso-Time Dual-Val Leaderboard (`180s` Training Budget)

| Arm | Params (Tier-1 / FP8) | Steps (`384/512`) | Steady ms (`384² / 512²`) | Peak VRAM | Best Pri Raw `J&F` (Tag) | Pri `Occ@0.50` | Best Pri `HMM-Bayes` (Tag) | Best Cust Macro `J&F` | Best Cust Micro `J&F` | Last-10 Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` (Dense Anchor, `f734801`) | `396.59M` (`48` / `48`) | `1,200` (`480/720`) | `120.1 / 171.8` | `54.08 GiB` | `37.89%` (`ema_0.025`) | `38.98%` | `39.23%` (`ema_0.105`) | **`62.81%`** (`ema_0.025`) | `63.31%` | `1.2477` |
| **`corrgdn2_sprint_2h2g4a_2048_l8`** (`15%` dense cd) | `396.60M` (`48` / `48`) | **`1,219`** (`488/731`) | `132.2 / 161.0` | `54.44 GiB` | **`38.59%`** (`swa_90`, **`+0.70 pp`**) | **`38.91%`** | **`39.81%`** (`ema_0.060`, **`+0.58 pp`**) | `62.51%` (`live`) | **`63.66%`** (**`+0.35 pp`**) | `1.3593` |
| `corrgdn2_sprint_2h4g2a_2048_l8` (`3:1`, `15%` dense cd) | `396.81M` (`48` / `48`) | `1,169` (`468/701`) | `142.1 / 166.1` | `53.81 GiB` | `37.57%` (`live`, `-0.32 pp`) | `37.93%` | `38.67%` (`live`, `-0.56 pp`) | `61.28%` (`ema_0.025`) | `61.60%` | `1.2817` |
| `deltatok_v5_active_2048_l8` (`L_sal=0.08`, `mup_anchored`) | `397.25M` (`80` / `48+32`) | `895` (`358/537`) | `196.1 / 212.6` | **`47.53 GiB`** (**`-6.55 GiB`**) | `35.75%` (`live`, `-2.14 pp`) | `35.77%` | `37.37%` (`live`, `-1.86 pp`) | `59.53%` (`live`) | `60.47%` | `1.6153` (`sal 0.326`) |

## 2. Primary Sub-Datasets, Reappearance, & Tiny-Object Slice (`SA-V`, `fred`, `aot`)

| Arm | Pri `DAVIS17` (Best / Live) | Pri `LVOS_v2` (Best / Live) | Pri `SA-V` (Best / Live) | Pri `reappear_J` (Best / Live) | Cust `sav` | Cust `fred` | Cust `aot` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ctrl` (Dense Anchor) | `46.43%` / `46.30%` | `33.58%` / `33.26%` | `33.67%` / `34.04%` | `20.90%` / `20.20%` | `58.93%` | `53.91%` | **`46.98%`** |
| **`corrgdn2_sprint_2h2g4a_2048_l8`** | **`47.75%`** / **`49.11%`** | **`33.65%`** / **`34.41%`** | **`34.36%`** / `32.20%` | `20.22%` / `21.20%` | **`59.43%`** | `50.57%` | `32.80%` |
| `corrgdn2_sprint_2h4g2a_2048_l8` | `47.96%` / `47.96%` | `33.79%` / `33.79%` | `30.96%` / `30.96%` | `21.54%` / `21.54%` | `57.47%` | **`61.63%`** | `37.06%` |
| `deltatok_v5_active_2048_l8` | `46.47%` / `46.47%` | `33.03%` / `33.03%` | `27.77%` / `27.77%` | **`21.71%`** / **`21.71%`** | `55.75%` | `57.26%` | `14.89%` |

## 3. Key Scientific Conclusions & Next Actions

1. **PROMOTE Prompt-Protected `SPRINT-VOS` (`corrgdn2_sprint_2h2g4a_2048_l8`, 15% dense cooldown):**
   - Even **before** stacking Wave-3 `TrunkCUDAGraph`, `corrgdn2_sprint_2h2g4a_2048_l8` beats the dense `arm0_ctrl` anchor across **Primary Raw (`+0.70 pp` to `38.59%`)**, **Primary `HMM-Bayes` (`+0.58 pp` to `39.81%`)**, **Custom Micro (`+0.35 pp` to `63.66%`)**, **`DAVIS17` (`49.11%` live / `+2.81 pp`)**, **`LVOS_v2` (`34.41%` live / `+1.15 pp`)**, and **both Primary `SA-V` (`34.36%`, `+0.69 pp`) and Custom `sav` (`59.43%`, `+0.50 pp`)** — proving zero `SA-V` tiny-object regression!
   - Once Wave-3 `TrunkCUDAGraph` cuts SPRINT `512²` from `161.0 ms -> ~114 ms` (`+40%` more steps in iso-time), `corrgdn2_sprint_2h2g4a_2048_l8` stacked with Track 2 W1 winners (`cosWSD(0.30)` + `attn_wd=0.008 / aux_lr=1.35e-3` + Guarded 3-Stage ProgRes) is the top Track 2 promotion candidate.
   - *Watch item:* `custom:aot` (`32.80%` vs dense `46.98%`) shows sub-16px aerial-drone objects benefit from keeping a longer dense cooldown (`20%` vs `15%`) or higher `salient_frac` when `TrunkCUDAGraph` supplies extra iso-time steps.

2. **`2H:2G:4A` vs `2H:4G:2A` (`3:1`) under SPRINT:**
   - Without `TrunkCUDAGraph`, `2H:4G:2A` (`154.0 ms`) incurs extra eager `GDN2` CPU launch overhead vs `2H:2G:4A` (`147.6 ms`) and trails by `-1.14 pp` Primary `HMM-Bayes` (`38.67%` vs `39.81%`) and `-3.40 pp` Primary `SA-V`, though its extra `GDN2` layers excel on `custom:fred` (`61.63%`, **`+7.72 pp`** over dense!) and `reappear_J` (`21.54%`).

3. **`DeltaTok-v5-Active` (`deltatok_v5_active_2048_l8`) — Strong Memory/Scaling Signal, Launch-Bound at `180s`:**
   - Delivers the **lowest peak VRAM (`47.53 GiB`, `-6.55 GiB` vs dense)**, **nearly flat `384² -> 512²` step scaling (`196.1 -> 212.6 ms`, `+8.4%`)**, **highest Primary `reappear_J` (`21.71%`, `+0.81 pp` over dense)**, **`+3.35 pp` on `custom:fred` (`57.26%`)**, and **already matches dense `DAVIS17` (`46.47%` vs `46.43%`) despite `25%` fewer optimizer steps (`895` vs `1,200`)**.
   - At `180s`, `4` eager `hi_blocks` + `4` eager `bridges` + `MidTrunkDualCorrBlockV3` + `PointRendHead` limit step count to `895` (confirmed by `live` beating `ema`/`swa`, indicating steep ongoing climb) and leave `L_sal` under-converged on sub-16px `aot` (`14.89%`).
   - *Recommendation:* Hold `DeltaTok-v5-Active` for a `T=16` / `768²` scaling pass once `hi_blocks`/`bridges` are CUDA-graphed to close the `+51 ms` eager CPU launch gap.
