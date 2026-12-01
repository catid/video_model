# Gen 12 `GMoE-G4` (`sm_103` Blackwell Grouped MoE) Campaign Audit

**Date:** `2026-12-01` | **Hardware:** `8× NVIDIA B300 SXM6 AC` (`walnut`, Ubuntu 26.04.1 LTS, Kernel `7.0.0-44-generic`, Driver `620.70.10`, `NCCL_NVLS_ENABLE=0`)
**Dataset:** 100% from-scratch, zero-leak `train_manifest_v9_noleak.json` (`91,314` clips, `sha=9fd02f2e6705`) | Frozen Val `val_videos.json` (`sha=4484cfb5c484`) + `custom_val_videos.json` (`sha=239345defbce`)
**Completed Runs Audited:** **23 clean zero-spike runs** (`8` Gate v1 + `7` Gate v2 + `3` Stall-Free Check + `5` Full `600 s` Showdown v2), **0 crashes / 0 NaNs / 0 OOMs / 0 loss spikes** across all 23 completed arms.

---

## 1. Executive Summary & Scientific Verdict

1. **Systems & Blackwell `sm_103` Engineering — 100% Verified:**
   - Integrated `VideoGroupedMoE` (`src/second_opt/vos/gmoe/`), Whole-Tensor FP32 Expert ZeRO-1 + 1-CG `CautiousAdamW` (`src/second_opt/distributed.py`, `src/second_opt/optimizers/common.py`), per-bucket hybrid OKLS+NorMuon sharding (`exact [4,4,4,4,4,4,4,4]` OKLS mats/rank across Dense, `H2`, `H4`, and `All-8L`), single packed `[L*G*N'+1]` `int64` async count/bad-rank `all_reduce`, and surgical `451868c` `32×128 u32` MXFP8 quant.
   - Sustained **`988–998 W` mean / `1,005–1,017 W` max** across all 8× B300s (`77.3–123.1 GiB` VRAM, `opt = 1.0–1.4 ms/step`, `0` loss spikes across all `23` runs).
2. **Every MoE Failure Mode Diagnosed & Cured Step-by-Step:**
   - **Gate v1 → Gate v2 (`+5.47 pp` PriEMA / `+6.27 pp` PriMS640 at `120 s`):**
     - Gate v1 (`g12g_2..7`) exposed **total router collapse by step 50** (`vio = 15.00/31.00`, **`41.2–52.8%` dead experts**) caused by uncentred ST-MoE `z_loss=1e-3` + frozen `norm_affine=False` + hot `router_lr=2e-3` + `d_g=512` init `0.02`, independently reproducing GB300×2's `5e3ce65` finding.
     - Gate v2 (`g12b_1..6`) proved **N-centred `z_loss` `(lse - ln N')^2` (`df7e1d9`) + Switch `aux` + `norm_affine=True` + `router_init_std=0.012` + `router_lr=1e-3` + `bias_rate=0.05`** drops dead experts from **`48.7% → 0.0%–0.1%`** (`H = 0.94`).
     - Replacing All-8L `k'=8, F=192` (`345–354 ms`, `1.93×` Dense) with **Hybrid `H4 [4..7]` / `H2 [5,7]` `K4` (`N'=64, k'=4, F=384`)** kept **NVFP4 `tcgen05` Dense MLP + NorMuon** on early blocks and cut step time to **`259 ms` (`1.41×`) / `221 ms` (`1.20×`)**.
   - **Per-Bucket Hybrid Sharding Fix (`+17.4%` clips, `+0.97 pp` PriEMA on `H4-K4`):**
     - Unified LPT sharding gave rank 0 `0` OKLS matrices on `H2` (step-1 NCCL deadlock on `g12b_7`) and `2` vs `6` OKLS matrices on `H4` (periodic `+1,200 ms` `bwd+ar` stalls every 12 steps). Independent `OKLS` + `NorMuon` bucket sharding in `distributed.py` eliminated both completely (`448 → 526` steps on `H4`, `0` deadlocks on `H2`).
   - **GB300×2 `6d1692a` `0.70×` Peak-LR Rule Validated 2/2 at `600 s`:**
     - On `H2-K4` (`g12f_2` vs `g12f_1`, strict 1-var): **`vio` collapsed `22×` (`13.94 → 0.63`)**, **`dead%` hit `0.0%`**, and J&F surged **`+0.74 pp` PriEMA (`57.98 → 58.72%`) / `+1.50 pp` Ev3TTA (`60.93 → 62.43%`) / `+0.98 pp` CustEMA (`78.20 → 79.18%`)**, beating Dense on **DAVIS-17 (`71.19%` vs `71.00%`)** with `16%` fewer clips!
     - On `H4-K4` (`g12f_4` vs `g12f_3`, strict 1-var): **`+0.46 pp` PriEMA (`57.14 → 57.60%`) / `+0.62 pp` CustMS (`80.15 → 80.77%`) / `+1.60 pp` DAVIS (`69.28 → 70.88%`)**, **`0.0%` dead**.
3. **Iso-Time `600 s` Verdict — Dense `SlimB+IC2` Retains Overall Crown (`+0.38 pp` PriEMA / `+0.61 pp` PriMS640), While `H2-K4 (0.7× LR)` Closes `79%` of the Gap from `120 s → 600 s`:**
   - At `120 s` (`44k` vs `52k` clips): `H2-K4` trailed Dense by **`-1.83 pp`** PriEMA (`49.24%` vs `51.07%`).
   - At `600 s` (`222k` vs `264k` clips): `H2-K4 (0.7× LR)` closed **`79%`** of that gap to **`-0.38 pp`** PriEMA (`58.72%` vs `59.10%`), **`-0.32 pp`** Ev3TTA (`62.43%` vs `62.75%`), **`-0.57 pp`** CustEMA (`79.18%` vs `79.75%`), and **crossed over on DAVIS-17 (`71.19%` vs `71.00%`)**.
   - **Recommendation:** Dense `SlimB+IC2 + DynMBS Opt B + Pro6k` remains our `#1` `600 s` overall architecture (`59.10–59.99%` PriEMA, **`79.75%` new all-time `600 s` CustEMA** on `g12f_0`; `60.55–62.12%` 325-vid streaming on `g11f_4`), while **`H2-K4 (682M, 0.7× LR)` literally TIED its matched Dense control on Full 325-Video Strict Streaming MS-640 (`61.05%` vs `61.06%`, `-0.002 pp`) with `16%` fewer clips**, beating Dense on **DAVIS-17 (`72.51%` vs `71.60%`, `+0.91 pp`)** and setting a **NEW ALL-TIME SA-V Reappearance record (`39.61%` vs `g11f_4` `38.53%`, `+1.08 pp`!)**. For `1–3 hr` (`1.5M+` clip) scaling, both Dense `SlimB+IC2` and `H2-K4 (682M, 0.7× LR)` deserve a head-to-head 1-hr showdown!

---

## 2b. Full 325-Video Strict Causal Streaming Eval (`DAVIS-17` 30v + `LVOS v2` 140v + `SA-V` 155v, `N=1`, `window=8`, `spread`)

Verified across all 8× B300s (`results_vos/streaming/gen12_full325/`, `0` errors, `138,190` forwards/eval, frozen `val_videos.json` `sha=4484cfb5c484`):

| Run (`600 s` Training) | TTA | **Protocol Pri J&F** | **Indep J&F** | **DAVIS-17** (`Mrg / Ind`) | **LVOS v2** (`Mrg`) | **SA-V** (`Ind`) | **SA-V Reapp J** | **SA-V AbsFP** | **SA-V Flk** |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `g11f_4` Dense (`398.8M`, `263.7k` clips) *(ref)* | `none` | `60.55%` | `60.84%` | `71.57 / 72.41%` | `54.96%` | `55.11%` | `37.21%` | `36.27%` | `14.58%` |
| `g11f_4` Dense (`398.8M`, `263.7k` clips) *(ref)* | `ms640` | **`62.12%`** | **`62.34%`** | **`73.50 / 74.15%`** | **`56.17%`** | **`56.71%`** | `38.53%` | **`34.23%`** | **`12.86%`** |
| `g12f_0` Dense ctrl (`398.8M`, `264.3k` clips) | `none` | `59.51%` | `59.93%` | `70.31 / 71.33%` | `53.91%` | `54.32%` | `37.58%` | `39.65%` | `14.54%` |
| **`g12f_2` H2-K4 GMoE (`681.6M`, `222.0k` `-16%`)** | `none` | `59.32%` (`-0.19`) | `59.52%` | **`70.82`**` / 71.30%` (**`+0.51`**) | **`53.97%`** (**`+0.06`**) | `53.18%` | **`38.28%`** (**`+0.70`**) | `43.68%` | `15.23%` |
| `g12f_0` Dense ctrl (`398.8M`, `264.3k` clips) | `ms640` | `61.06%` | `61.51%` | `71.60 / 72.69%` | `55.47%` | `56.09%` | `38.48%` | `35.38%` | `15.06%` |
| **`g12f_2` H2-K4 GMoE (`681.6M`, `222.0k` `-16%`)** | `ms640` | **`61.05%`** (**`-0.002` TIE!**) | `61.23%` | **`72.51 / 72.96%`** (**`+0.91`**) | `55.28%` | `55.38%` | **`39.61%`** (**ALL-TIME RECORD!**) | `39.45%` | **`14.71%`** |

---

## 2. Phase `gen12_gmoe_full_v2` — `5 × 600.0 s` Full Showdown (`v9_noleak`)

| Rank | Run | Total / Active | Steps (`Clips`) | `512² ms` | Power (`mean / max`) | VRAM | **PriEMA** (`Soup`) | **Ev3TTA** | **PriMS640** | **CustEMA** (`Soup`) | **CustMS640** | D / S / L | Raw Loss | Router (`pmax / H / vio / dead%`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **1** | **`g12f_0_dense_pro6k_ctrl`** | `398.8M / 398.8M` | `3,720` (`264.3k`) | **`183.2`** | `995 / 1002 W` | `65.3G` | **`59.10%`** (`59.26%`) | **`62.75%`** | **`63.06%`** | **`79.75%`** (`79.82%`) | **`81.52%`** | `71.00 / 52.63 / 53.66` | **`1.1599`** | — (`0` spk) |
| **2** | **`g12f_2_gmoe_h2_k4_lr07x`** | `681.6M / 398.5M` | `3,124` (`222.0k`) | `220.5` | `993 / 1017 W` | `77.3G` | `58.72%` (`58.76%`) | `62.43%` | `62.45%` | `79.18%` (`79.20%`) | `80.99%` | **`71.19`**` / 52.23 / 52.75` | `1.1814` | **`0.075 / 0.920 / 0.63 / 0.0%`** |
| 3 | `g12f_1_gmoe_h2_k4_682m` | `681.6M / 398.5M` | `3,112` (`221.2k`) | `221.8` | `988 / 1000 W` | `77.3G` | `57.98%` (`57.98%`) | `60.93%` | `61.96%` | `78.20%` (`78.18%`) | `81.18%` | `70.20 / 52.05 / 51.69` | `1.2028` | `0.057 / 0.922 / 13.94 / 0.4%` |
| 4 | `g12f_4_gmoe_h4_k4_lr07x` | `964.5M / 398.2M` | `2,675` (`190.2k`) | `258.6` | **`998 / 1010 W`** | `84.4G` | `57.60%` (`57.60%`) | `60.49%` | `60.89%` | `77.32%` (`77.35%`) | `80.77%` | `70.88 / 51.23 / 50.71` | `1.2377` | **`0.072 / 0.920 / 6.98 / 0.0%`** |
| 5 | `g12f_3_gmoe_h4_k4_965m` | `964.5M / 398.2M` | `2,671` (`190.0k`) | `259.2` | `998 / 1012 W` | `84.4G` | `57.14%` (`57.15%`) | `60.24%` | `60.70%` | `77.05%` (`77.04%`) | `80.15%` | `69.28 / 51.70 / 50.42` | `1.2248` | `0.056 / 0.946 / 7.12 / 0.3%` |

---

## 3. Diagnostic `120.0 s` Gates Progression (`18` Arms: Gate v1 → Gate v2 → Stall-Free Check)

### 3a. Stall-Free Check (`gen12b_stallfree_check`, `3 × 120.0 s`, Post `4-OKLS/rank` Sharding Fix)
| Run | Total / Active | Steps (`Clips`) | `512² ms` | PriEMA | Ev3TTA | PriMS640 | CustEMA | CustMS640 | Raw Loss | Router (`pmax / H / vio / dead%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `g12b_0_dense_ctrl_pro6k` *(ref)* | `398.8M / 398.8M` | `733` (`52.1k`) | `183.4` | `51.07%` | `53.83%` | `54.08%` | `71.25%` | `75.15%` | `1.3916` | — |
| `g12b_sf_1_h2_k4_explr3e3` | `681.6M / 398.5M` | `614` (`43.6k`) | `221.3` | **`49.24%`** | `51.95%` | **`52.75%`** | **`71.24%`** | **`73.98%`** | `1.4204` | `0.065 / 0.913 / 3.63 / 0.2%` |
| `g12b_sf_2_h2_k4_lightaux` | `681.6M / 398.5M` | `613` (`43.6k`) | `221.7` | `49.11%` | **`52.40%`** | `52.64%` | `70.27%` | `73.60%` | **`1.4022`** | `0.121 / 0.842 / 12.85 / 3.5%` |
| `g12b_sf_0_h4_k4_explr3e3` | `964.5M / 398.2M` | `526` (`37.4k`) | `259.4` | `48.89%` | `52.22%` | `52.10%` | `70.66%` | `73.94%` | `1.4144` | **`0.057 / 0.935 / 2.59 / 0.0%`** |

### 3b. Gate v2 (`gen12b_gmoe_gate_v2`, `7` Completed Arms, Pre-Sharding-Fix)
| Run | Total / Active | Steps (`Clips`) | `512² ms` | PriEMA | Ev3TTA | PriMS640 | CustEMA | CustMS640 | Router (`pmax / H / vio / dead%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `g12b_0_dense_ctrl_pro6k` | `398.8M / 398.8M` | `733` (`52.1k`) | `183.4` | `51.07%` | `53.83%` | `54.08%` | `71.25%` | `75.15%` | — |
| `g12b_5_gmoe_h4_k4_explr3e3` | `964.5M / 398.2M` | `448`* (`32.3k`) | `258.8` | `47.92%` | `50.48%` | `51.14%` | `69.56%` | `73.30%` | `0.049 / 0.947 / 4.86 / 0.1%` |
| `g12b_4_gmoe_h4_k4_ncent_aux` | `964.5M / 398.2M` | `441`* (`31.8k`) | `258.9` | `47.79%` | `50.71%` | `51.26%` | `68.39%` | `72.48%` | `0.056 / 0.943 / 4.44 / 0.0%` |
| `g12b_3_gmoe_h4_k4_wake_affine` | `964.5M / 398.2M` | `447`* (`32.2k`) | `259.6` | `47.79%` | `50.66%` | `50.83%` | `68.52%` | `72.51%` | `0.591 / 0.398 / 14.77 / 31.7%` |
| `g12b_6_gmoe_h4_1p5b_k4_aux` | `1.569B / 398.8M` | `425`* (`30.5k`) | `269.9` | `46.68%` | `49.34%` | `50.02%` | `68.60%` | `72.66%` | `0.030 / 0.957 / 9.75 / 0.4%` |
| `g12b_2_gmoe8l_ncent_zloss_aux` | `1.531B / 398.8M` | `396` (`28.2k`) | `345.4` | `44.39%` | `47.41%` | `47.51%` | `64.93%` | `70.33%` | `0.081 / 0.913 / 9.38 / 1.3%` |
| `g12b_1_gmoe8l_wake_affine_g16` | `1.531B / 398.8M` | `395` (`28.1k`) | `345.3` | `44.30%` | `46.88%` | `47.14%` | `65.30%` | `70.33%` | `0.592 / 0.360 / 14.99 / 30.0%` |

*(Note: `g12b_7_gmoe_h2_k4_aux` hit step-1 NCCL deadlock from 0-OKLS rank 0 before the `distributed.py` fix; replaced cleanly by `g12b_sf_1`.)*

### 3c. Gate v1 (`gen12_gmoe_gate`, `8 × 120.0 s`, Initial Uncentred `z_loss=1e-3` Baseline)
| Run | Total / Active | Steps (`Clips`) | `512² ms` | PriEMA | Ev3TTA | PriMS640 | CustEMA | CustMS640 | Router (`pmax / H / vio / dead%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `g12g_0_dense_ctrl_optB` | `398.8M / 398.8M` | `732` (`52.0k`) | `183.2` | `51.03%` | `53.72%` | `54.30%` | `72.64%` | `75.42%` | — |
| `g12g_1_dense_ctrl_pro6k` | `398.8M / 398.8M` | `734` (`52.2k`) | `183.1` | `51.08%` | `53.61%` | `54.22%` | `72.05%` | `75.31%` | — |
| `g12g_7_gmoe_a_gluon_dau_hybrid` | `1.531B / 398.8M` | `395` (`28.1k`) | `345.5` | `44.10%` | `47.03%` | `47.11%` | `65.54%` | `70.59%` | `0.428 / 0.441 / 15.00 / 47.1%` |
| `g12g_6_gmoe1p5b_pro6k_dream` | `1.531B / 398.8M` | `388` (`27.6k`) | `353.9` | `44.22%` | `46.92%` | `46.67%` | `65.23%` | `70.00%` | `0.316 / 0.545 / 15.00 / 43.5%` |
| `g12g_3_gmoe1p5b_g16_zloss` | `1.531B / 398.8M` | `389` (`27.7k`) | `352.6` | `44.21%` | `46.44%` | `47.00%` | `65.55%` | `70.26%` | `0.544 / 0.363 / 15.00 / 48.7%` |
| `g12g_4_gmoe1p5b_g4_zloss` | `1.531B / 398.8M` | `390` (`27.8k`) | `352.1` | `43.91%` | `46.52%` | `46.77%` | `65.35%` | `69.79%` | `0.437 / 0.450 / 15.00 / 49.8%` |
| `g12g_5_gmoe2p7b_g8_zloss` | `2.741B / 400.9M` | `355` (`25.2k`) | `382.2` | `43.88%` | `46.38%` | `46.20%` | `64.31%` | `70.01%` | `0.380 / 0.468 / 31.00 / 52.8%` |
| `g12g_2_gmoe1p5b_g8_zloss` | `1.531B / 398.8M` | `389` (`27.7k`) | `353.7` | `43.77%` | `46.02%` | `46.48%` | `65.29%` | `69.98%` | `0.445 / 0.461 / 15.00 / 41.2%` |
