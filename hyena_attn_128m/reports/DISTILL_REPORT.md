# Fixed-Budget ~128M HyenaND + Full Attention VOS Distillation Report

_Generated: 2026-12-11 17:36 UTC_

> [!WARNING]
> **DATA-LEAK WARNING (2026-11-30, FINAL COMPLETE AUDIT — `reports/LEAKAGE_AUDIT_REPORT.md`): R<=21 `MOSE-dev` (`111/150` tainted) and `YTVOS-19-dev` (`37/200` same-video) are affected by train/val footage overlap.**
> - **Full 100%-frame forensic audit (`763,764` train × `49,719` eval frames via SHA-256 + perceptual SSIM/L1/p95/grad-NCC + color-histogram + visual verification):**
>   - **`val_mose_dev` (`111 / 150` = `74.0%` tainted; ONLY `39 / 150` strictly unseen [`37` unique sources])**: `104/150` exact byte-identical JPEG frames (`537` pairs across `329` `mose` train videos), `+2/150` perceptual overlaps (`SSIM=0.949–0.995`), `+5/150` same-source cuts, PLUS `20` `autolabel_v2` (`mosev2`) & `3` `autolabel_4k` (`exp4k__mosev2`) cross-dataset train hits (`SSIM=0.996–0.9995`), and `27` intra-val duplicate pairs.
>   - **`val_ytvos19_dev` (`37 / 200` = `18.5%` same-YouTube-video split leak; `0` exact frame overlap; `163 / 200` strictly unseen)**: non-overlapping segments from the same YouTube videos as `53` `ytvos19` train videos.
>   - **`val_autolabel` (`97 / 100` clean)** (`1` cross-dataset `pvsg<->vidor` + `2` SA-V sessions) & **`val_autolabel_v2` (`148 / 150` clean)** (`0` exact/overlapping, `2` SA-V sessions).
>   - **CONFIRMED 100% CLEAN (`0` leaks):** **`val_davis17` (`30 / 30`)** and **`val_select_proxy` (`64 / 64`)**!
> - **Consequences for R<=21:** do NOT compare R<=21 `MOSE-dev` scores to SAM-2.1 (`78.38%`) or treat `>58/59/60%` MOSE records as valid; treat R<=21 `MOSE-dev`, `YTVOS-19-dev`, `5-ds`, and `3-std` numbers as leaked/caveated until re-scored on `val_mose_dev_unseen.json` (`39`) & `val_ytvos19_dev_unseen.json` (`163`). Only `DAVIS-17` is 100% leak-free across R1–R21.
> - **Remediation & Peer Sharing (B300 / GB300):** strict 0-leak `train_distill_v3_clean_clips.json` (`29,035` clips = `v2` minus `425` quarantined [`1.44%`], verified `0` exact & `0` perceptual leaks) is rolled out for Round 22+. Full forensic report (`reports/LEAKAGE_AUDIT_REPORT.md`) and complete `2,474`-clip MOSE/MOSEv2 cluster map (`reports/mose_duplicate_clusters.json`, `1,398` unique components) are published alongside this report.
_Hosts queried (5): acorn, cashew, foureyes, ripper, work_
_Teacher Ceilings (`facebook/sam2.1-hiera-large`, `1024×1024`): DAVIS-17 **91.06%** | MOSE **78.38%** | YTVOS-19 **86.90%** | AutoLabel **87.52%**_

## 1. Fixed-Budget Distillation Leaderboard (Grouped by Comparison Group & Hardware Tier)

### Group `r100_w39b_acorn_r68_v4mega_T8_reapp30_hc0_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r100_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_reapp30_hc0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 209.9m | 6294 | **82.27%** `raw` | 90.3% | **78.97%** | 82.20% / 67.79% / 83.98% / 82.02% / 78.84% | 0.0459 | 49.3G | done |

### Group `r100_w39b_cashew_r90_zt_T12_2ts_hc0_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r100_w39b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_reapp30_vs35_hc0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 208.7m | 4229 | **80.91%** `power_s015` | 88.8% | **78.02%** | 80.83% / 66.39% / 82.86% / 81.72% / 78.30% | 0.0490 | 71.8G | done |

### Group `r100_w39b_foureyes_r68_distill_4p5h_T12_hc0_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r100_w39b_r68_s2_448p_4p5h_distill_v3clean_mose3_tstop50_T12_2ts_hc0_reapp30_vs35_s777_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 299.3m | 10638 | **83.27%** `power_s02` | 91.4% | **79.57%** | 83.24% / 68.88% / 84.32% / 82.42% / 78.97% | 0.0459 | 75.7G | done |

### Group `r100_w39b_ripper_r68_distill_v8mega_T8_hc0_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r100_w39b_r68_s2_448p_3h_distill_v8mega_clean_tstop50_T8_hc0_al35_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 198.7m | 11442 | **83.02%** `raw` | 91.2% | **79.62%** | 82.39% / 69.55% / 84.41% / 82.68% / 79.10% | 0.0455 | 51.7G | done |

### Group `r100_w39b_work_r68_v8mega_T8_hc0_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r100_w39b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 206.1m | 6801 | **82.29%** `raw` | 90.4% | **79.13%** | 82.29% / 67.92% / 84.27% / 82.44% / 78.73% | 0.0462 | 49.5G | done |

### Group `r101_w41_acorn_r68_v4mega_T12_2ts_reapp0_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r101_w41_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 208.3m | 4245 | **83.19%** `swa_85` | 91.4% | **79.43%** | 82.53% / 69.44% / 83.91% / 82.34% / 78.92% | 0.0479 | 71.8G | done |

### Group `r101_w41b_cashew_r90_zt_v4mega_T8_hc0_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r101_w41b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc0_l2sp005_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 206.3m | 6251 | **81.01%** `raw` | 89.0% | **77.97%** | 81.01% / 66.51% / 82.80% / 81.51% / 78.01% | 0.0481 | 49.8G | done |

### Group `r101_w41b_foureyes_r68_distill_v3clean_l2sp005_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r101_w41b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_l2sp005_s4201_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 197.7m | 11116 | **82.39%** `swa_85` | 90.5% | **79.58%** | 82.39% / 69.26% / 84.49% / 82.68% / 79.08% | 0.0451 | 52.2G | done |

### Group `r101_w41b_ripper_r90_zt_v8mega_l2sp005_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r101_w41b_r90_s2_448p_3h_zt_v8mega_clean_mose45_lr15e5_wsd65_emw030_vp010_l2sp005_T8_hc0_s4201_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 196.5m | 6224 | **81.47%** `power_s03` | 89.5% | **77.95%** | 80.22% / 66.93% / 82.82% / 81.67% / 78.10% | 0.0496 | 49.8G | done |

### Group `r101_w41b_work_r68_v8mega_T8_hc0_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r101_w41b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_l2sp005_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 203.2m | 6959 | **82.91%** `power_s015` | 91.0% | **79.42%** | 82.16% / 68.82% / 84.41% / 82.85% / 78.83% | 0.0497 | 50.0G | done |

### Group `r102_w42_acorn_r68_v4mega_T12_2ts_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r102_w42_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_l2sp005_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 210.6m | 4234 | **82.56%** `swa_85` | 90.7% | **79.39%** | 82.29% / 69.13% / 84.06% / 82.46% / 79.02% | 0.0467 | 72.3G | done |

### Group `r102_w42b_cashew_r90_zt_v4mega_T8_hc0_vpmg_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r102_w42b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc0_vpmg_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 206.5m | 6220 | **81.43%** `swa_85` | 89.4% | **78.14%** | 81.43% / 66.68% / 82.82% / 81.57% / 78.20% | 0.0462 | 49.3G | done |

### Group `r102_w42b_foureyes_r68_distill_v3clean_vpmg_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r102_w42b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_vpmg_s4201_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 197.8m | 11016 | **83.04%** `power_s015` | 91.2% | **79.73%** | 83.04% / 69.58% / 84.18% / 82.67% / 79.19% | 0.0453 | 51.7G | done |

### Group `r102_w42b_work_r68_v8mega_T8_hc0_l2sp005_vpmg_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r102_w42b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_l2sp005_vpmg_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 202.6m | 7205 | **83.15%** `raw` | 91.3% | **79.32%** | 82.33% / 68.42% / 84.19% / 82.73% / 78.95% | 0.0444 | 50.0G | done |

### Group `r103_w42_acorn_r90_zt_T12_2ts_reapp0_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r103_w42_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 206.3m | 4234 | **80.80%** `swa_90` | 88.7% | **78.10%** | 80.80% / 67.03% / 82.63% / 81.67% / 78.38% | 0.0523 | 71.8G | done |

### Group `r103_w42_ripper_r68_4p5h_distill_v9mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r103_w42_r68_s2_448p_4p5h_distill_v9mega_clean_mose45_tstop50_T12_2ts_vs35_reapp0_hc0_al35_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 270.0m / 298.8m | 10941 | **83.17%** `raw` | 91.3% | **79.65%** | 83.18% / 69.72% / 84.09% / 82.51% / 78.77% | 0.0420 | 75.9G | done |

### Group `r103_w42_work_r68_v9mega_mose45_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r103_w42_r68_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 203.1m | 7312 | **82.98%** `swa_90` | 91.1% | **79.43%** | 82.98% / 68.71% / 84.29% / 82.45% / 78.72% | 0.0410 | 49.8G | done |

### Group `r103_w42b_cashew_r68_v4mega_T12_2ts_tsb0_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r103_w42b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_tsb0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 210.6m | 4104 | **82.49%** `swa_90` | 90.6% | **79.24%** | 82.09% / 68.95% / 83.98% / 82.34% / 78.84% | 0.0482 | 74.7G | done |

### Group `r103_w42b_foureyes_vnorm_s1_12h_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r103_w42b_vnorm_s1_384p_12h_distill_v4mega_v2_s42_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 720.0m / 755.0m | 36516 | **82.57%** `raw` | 90.7% | **79.11%** | 82.57% / 67.87% / 84.07% / 82.45% / 78.58% | 0.0437 | 70.0G | done |

### Group `r104_w43_acorn_19octa_s3_512x896_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r104_w43_19octa_s3_512x896_3h_puregt_v4mega_v2_T8_2ts_hc0_reapp0_l2sp005_lr1e4_s4201_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 208.3m | 5394 | **82.58%** `power_s015` | 90.7% | **79.23%** | 82.58% / 67.98% / 84.22% / 82.44% / 78.93% | 0.0487 | 66.8G | done |

### Group `r104_w43b_cashew_r68_v4mega_T12_2ts_occsens_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r104_w43b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_occsens_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 208.8m | 4179 | **82.67%** `raw` | 90.8% | **79.29%** | 82.64% / 68.38% / 84.03% / 82.43% / 78.97% | 0.0455 | 72.2G | done |

### Group `r104_w43b_work_r68_v9mega_mose45_l2sp005_msctx_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r104_w43b_r68_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_msctx_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 205.3m | 6642 | **82.71%** `power_s03` | 90.8% | **79.31%** | 82.71% / 68.37% / 84.26% / 82.40% / 78.84% | 0.0421 | 51.5G | done |

### Group `r105_w43_acorn_r68_selfkd_19octa_T12_2ts_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r105_w43_r68_s2_448p_3h_selfkd_19octa_w050_tstop50_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 210.1m | 3541 | **82.22%** `power_s02` | 90.3% | **79.01%** | 82.22% / 67.99% / 84.02% / 82.07% / 78.77% | 0.0478 | 72.6G | done |

### Group `r105_w43_ripper_vnorm_s1_12h_zt_v9mega_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r105_w43_vnorm_s1_384p_12h_zt_v9mega_clean_mose45_al35_s42_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 720.0m / 752.0m | 40469 | **81.50%** `swa_90` | 89.5% | **77.98%** | 81.50% / 66.99% / 82.52% / 81.16% / 77.74% | 0.0464 | 66.2G | done |

### Group `r105_w43_work_r90_zt_selfkd_20zthexa_2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r105_w43_r90_s2_448p_3h_zt_selfkd_20zthexa_w050_tstop50_v9mega_clean_mose45_T8_2ts_hc0_reapp0_al35_s1337_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 204.3m | 5335 | **81.57%** `swa_85` | 89.6% | **77.66%** | 80.80% / 66.02% / 82.40% / 81.70% / 77.36% | 0.0482 | 50.0G | done |

### Group `r105_w43b_cashew_r68_v4mega_T12_2ts_dualring_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r105_w43b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_dualring_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 210.9m | 4126 | **82.92%** `raw` | 91.1% | **79.30%** | 82.92% / 68.69% / 83.96% / 82.08% / 78.86% | 0.0432 | 72.1G | done |

### Group `r106_w43_cashew_r90_zt_selfkd_22zthepta_tstop100_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r106_w43_r90_s2_448p_3h_zt_selfkd_22zthepta_w050_tstop100_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 210.2m | 2907 | **81.21%** `power_s03` | 89.2% | **77.78%** | 80.50% / 66.05% / 82.83% / 81.72% / 77.78% | 0.0488 | 72.6G | done |

### Group `r106_w43_work_r68_v10mega_mose49_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r106_w43_r68_s2_448p_3h_puregt_v10mega_clean_mose49_T8_hc0_l2sp005_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 205.8m | 6694 | **82.36%** `power_s02` | 90.4% | **79.10%** | 82.03% / 68.55% / 84.28% / 82.01% / 78.63% | 0.0458 | 50.0G | done |

### Group `r106_w43b_acorn_r90_zt_T12_2ts_reapp0_vpmg_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r106_w43b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_vpmg_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 208.6m | 4165 | **80.74%** `power_s015` | 88.7% | **77.74%** | 80.38% / 65.87% / 82.59% / 81.73% / 78.11% | 0.0489 | 71.8G | done |

### Group `r107_w43_acorn_r103vnorm_s2_448p_3h_distill_v4mega_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r107_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_tstop50_T8_hc0_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 206.7m | 6077 | **82.91%** `swa_85` | 91.0% | **79.40%** | 82.91% / 68.24% / 84.32% / 82.55% / 78.96% | 0.0409 | 52.3G | done |

### Group `r107_w43_cashew_r103vnorm_s2_v4mega_T12_2ts_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r107_w43_r103vnorm_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 210.6m | 4215 | **83.43%** `swa_90` | 91.6% | **79.15%** | 82.14% / 68.10% / 84.18% / 82.36% / 78.95% | 0.0500 | 71.9G | done |

### Group `r107_w43_foureyes_r103vnorm_s2_448p_3h_distill_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r107_w43_r103vnorm_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_s4201_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 197.8m | 11150 | **83.40%** `swa_85` | 91.6% | **79.56%** | 83.40% / 68.02% / 84.68% / 82.56% / 79.16% | 0.0426 | 51.8G | done |

### Group `r107_w43_work_r103vnorm_s2_v9mega_mose45_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r107_w43_r103vnorm_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 202.2m | 7314 | **82.90%** `power_s015` | 91.0% | **79.41%** | 82.87% / 68.17% / 84.53% / 82.56% / 78.90% | 0.0429 | 49.9G | done |

### Group `r108_w43_acorn_r68_s2_448p_3h_distill_T12_2ts_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r108_w43_r68_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 208.9m | 4044 | **82.28%** `swa_90` | 90.3% | **79.03%** | 82.28% / 67.93% / 83.83% / 82.20% / 78.91% | 0.0464 | 76.6G | done |

### Group `r108_w43_cashew_r90_zt_T12_2ts_mose35_al55_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r108_w43_r90_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 208.8m | 4136 | **80.89%** `raw` | 88.8% | **78.12%** | 80.89% / 67.53% / 82.51% / 81.47% / 78.18% | 0.0465 | 72.3G | done |

### Group `r108_w43_foureyes_r103vnorm_s2_4p5h_distill_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r108_w43_r103vnorm_s2_448p_4p5h_distill_v3clean_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s777_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 299.3m | 10613 | **83.38%** `power_s03` | 91.6% | **79.78%** | 83.35% / 68.89% / 84.83% / 82.73% / 79.13% | 0.0441 | 75.8G | done |

### Group `r108_w43_work_r103vnorm_s2_v9mega_T12_2ts_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r108_w43_r103vnorm_s2_448p_3h_puregt_v9mega_clean_mose45_T12_2ts_vs35_reapp0_hc0_l2sp005_al35_s555_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 218.8m | 4261 | **83.19%** `swa_85` | 91.4% | **79.36%** | 83.19% / 68.18% / 84.26% / 82.25% / 78.94% | 0.0437 | 72.4G | done |

### Group `r109_w43_acorn_r103vnorm_s2_448p_3h_distill_v4mega_mose35_al55_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r109_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 208.8m | 6184 | **82.81%** `swa_85` | 90.9% | **79.31%** | 82.81% / 68.27% / 84.23% / 82.50% / 78.73% | 0.0454 | 52.8G | done |

### Group `r109_w43_cashew_r105vnorm_zt_T12_2ts_mose35_al55_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r109_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 206.6m | 4201 | **82.03%** `swa_90` | 90.1% | **78.40%** | 81.79% / 67.93% / 83.03% / 81.23% / 78.02% | 0.0467 | 72.6G | done |

### Group `r109_w43_foureyes_r103vnorm_s2_4p5h_distill_T12_2ts_mose45_l2sp005_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r109_w43_r103vnorm_s2_448p_4p5h_distill_v3clean_mose45_tstop50_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 300.5m | 10633 | **83.30%** `power_s02` | 91.5% | **79.62%** | 83.30% / 68.83% / 84.50% / 82.61% / 78.83% | 0.0442 | 76.3G | done |

### Group `r109_w43_work_r105vnorm_zt_s2_v9mega_mose45_al55_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r109_w43_r105vnorm_s2_448p_3h_zt_v9mega_clean_mose45_al55_emw015_vp005_T8_hc0_l2sp005_s42_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 206.9m | 6934 | **81.65%** `swa_85` | 89.7% | **77.96%** | 81.65% / 66.14% / 82.70% / 81.39% / 77.92% | 0.0449 | 49.9G | done |

### Group `r10_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r10_champ_hhha_4g` | `vid_hhha_st_heavy_128m` | `foureyes_4g` | 75.0m / 85.3m | 3400 | **61.71%** `power_s015` | 67.8% | **61.32%** | 61.71% / 46.57% / 68.53% / 64.57% / 65.23% | 0.0865 | 65.3G | done |
| `r10_champ_vit5_hhha_4g` | `vid_vit5_hhha_3d_iso_128m` | `ripper_4g` | 75.0m / 84.4m | 4050 | **58.18%** `power_s02` | 63.9% | **59.32%** | 58.18% / 45.20% / 67.48% / 62.22% / 63.49% | 0.0900 | 52.5G | done |

### Group `r10_hypersynth_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r10_hhha_hyper_srv` | `vid_hhha_st_heavy_128m` | `acorn_a` | 45.0m / 60.6m | 2628 | **60.27%** `power_s02` | 66.2% | **59.97%** | 60.27% / 46.37% / 66.95% / 62.59% / 63.64% | 0.0856 | 65.5G | done |
| `r10_vit5_hhha_hyper_srv` | `vid_vit5_hhha_3d_iso_128m` | `cashew_a` | 45.0m / 59.7m | 3120 | **59.05%** `raw` | 64.8% | **58.82%** | 59.05% / 44.42% / 66.21% / 61.86% / 62.55% | 0.0925 | 52.5G | done |

### Group `r10_wd0_probe_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r10_hhha_wd002_alr10_ws` | `vid_hhha_st_heavy_128m` | `work_a` | 45.0m / 57.2m | 2666 | **61.70%** `swa_85` | 67.8% | **60.22%** | 61.70% / 45.94% / 67.59% / 62.04% / 63.84% | 0.0996 | 65.5G | done |

### Group `r110_w43_foureyes_r103vnorm_s2_4p5h_distill_v4mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r110_w43_r103vnorm_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 300.0m | 10654 | **83.48%** `power_s03` | 91.7% | **79.84%** | 83.47% / 69.30% / 84.46% / 82.91% / 79.07% | 0.0433 | 75.8G | done |

### Group `r110_w43_ripper_vnorm_dualring_s1_12h_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r110_w43_vnorm_dualring_s1_384p_12h_distill_v4mega_v2_s42_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 720.0m / 754.7m | 37059 | **82.33%** `power_s015` | 90.4% | **78.78%** | 82.33% / 66.83% / 83.39% / 82.82% / 78.56% | 0.0459 | 70.3G | done |

### Group `r110_w43_work_r105vnorm_zt_s2_v9mega_mose45_al55_T12_2ts_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r110_w43_r105vnorm_s2_448p_3h_zt_v9mega_clean_mose45_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 202.7m | 4666 | **82.03%** `power_s03` | 90.1% | **78.24%** | 82.03% / 67.26% / 82.80% / 81.56% / 77.56% | 0.0469 | 72.6G | done |

### Group `r111_w43_acorn_r68_s2_3h_distill_v4mega_mose35_T8_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r111_w43_r68_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T8_hc0_l2sp005_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 206.9m | 5964 | **82.41%** `power_s02` | 90.5% | **79.24%** | 82.39% / 68.98% / 83.95% / 82.35% / 78.55% | 0.0486 | 52.7G | done |

### Group `r111_w43_cashew_r105vnorm_zt_v4mega_mose35_al100_T12_2ts_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r111_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al100_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 206.7m | 4215 | **81.93%** `power_s03` | 90.0% | **78.35%** | 81.89% / 67.24% / 83.21% / 81.35% / 78.07% | 0.0452 | 72.4G | done |

### Group `r111_w43_foureyes_r105vnorm_zt_4p5h_v4mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r111_w43_r105vnorm_s2_448p_4p5h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 298.0m | 11245 | **82.47%** `swa_85` | 90.6% | **78.46%** | 82.59% / 66.99% / 83.31% / 81.41% / 77.98% | 0.0455 | 71.9G | done |

### Group `r111_w43_work_r103vnorm_s2_v10mega_pc025_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r111_w43_r103vnorm_s2_448p_3h_puregt_v10mega_clean_pc025_mose462_T8_hc0_l2sp005_al35_s1337_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 203.7m | 7099 | **83.02%** `power_s03` | 91.2% | **79.36%** | 82.79% / 68.98% / 83.95% / 82.49% / 78.58% | 0.0445 | 49.9G | done |

### Group `r112_w43_acorn_r103vnorm_s2_448p_3h_distill_v4mega_mose35_T8_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r112_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T8_hc0_l2sp000_s2026_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 208.7m | 5956 | **82.31%** `swa_85` | 90.4% | **79.15%** | 82.21% / 68.17% / 83.99% / 82.26% / 79.10% | 0.0476 | 52.3G | done |

### Group `r112_w43_cashew_r105vnorm_zt_T12_2ts_mose35_al55_l2sp000_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r112_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp000_s999_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 206.6m | 4227 | **82.29%** `swa_85` | 90.4% | **78.39%** | 82.29% / 67.27% / 82.99% / 81.52% / 77.90% | 0.0500 | 71.9G | done |

### Group `r112_w43_foureyes_r103vnorm_s2_6h_distill_v4mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r112_w43_r103vnorm_s2_448p_6h_distill_v4mega_v2_mose35_tstop45_T12_2ts_vs35_reapp0_hc0_s42_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 360.0m / 393.0m | 14252 | **83.10%** `swa_85` | 91.3% | **79.78%** | 83.10% / 69.11% / 84.42% / 83.01% / 79.25% | 0.0460 | 76.0G | done |

### Group `r112_w43_ripper_r103vnorm_s2_4p5h_distill_v9mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r112_w43_r103vnorm_s2_448p_4p5h_distill_v9mega_clean_mose45_al55_tstop50_T12_2ts_vs35_reapp0_hc0_s2026_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 270.0m / 298.9m | 10893 | **83.42%** `swa_85` | 91.6% | **79.60%** | 83.27% / 68.99% / 84.36% / 82.57% / 78.81% | 0.0435 | 75.8G | done |

### Group `r112_w43_work_r105vnorm_zt_s2_v10mega_pc023_al55_T12_2ts_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r112_w43_r105vnorm_s2_448p_3h_zt_v10mega_clean_pc023_mose462_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 212.4m | 3331 | **82.37%** `power_s03` | 90.4% | **78.44%** | 82.37% / 67.91% / 82.93% / 81.28% / 77.72% | 0.0452 | 72.4G | done |

### Group `r113_w46_server2g_s1_1p75h_duel_v4mega_v2` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r113_w46_vnorm_ctrl_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 105.0m / 123.4m | 3111 | **73.62%** `raw` | 80.8% | **71.59%** | 73.62% / 56.21% / 78.27% / 76.17% / 73.70% | 0.0716 | 70.2G | done |
| `r113_w46_vnorm_46ab_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 105.0m / 124.0m | 3034 | **72.46%** `swa_90` | 79.6% | **70.90%** | 72.46% / 55.31% / 77.44% / 75.97% / 73.30% | 0.0762 | 72.9G | done |

### Group `r113_w46_work_r103vnorm_s2_448p_3h_distill_v11mega_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r113_w46_r103vnorm_s2_448p_3h_distill_v11mega_clean_s2pc025_tstop50_T8_hc0_l2sp005_s2026_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 204.0m | 6257 | **82.57%** `power_s03` | 90.7% | **79.34%** | 82.39% / 68.46% / 84.33% / 82.51% / 79.02% | 0.0475 | 52.8G | done |

### Group `r114_w46_factorial` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r114_w46a_vnorm_46a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 105.0m / 123.7m | 3111 | **72.88%** `swa_90` | 80.0% | **71.12%** | 72.88% / 55.24% / 77.90% / 76.06% / 73.54% | 0.0718 | 70.6G | done |
| `r114_w46b_vnorm_46b_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 105.0m / 123.5m | 3032 | **72.22%** `power_s02` | 79.3% | **71.22%** | 72.22% / 56.01% / 77.94% / 75.98% / 73.96% | 0.0727 | 72.5G | done |

### Group `r115_w46_gen4_v11_s1_12h` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r115_w46_vnorm_s1_384p_12h_distill_v11mega_clean_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 720.0m / 754.6m | 37398 | **82.26%** `raw` | 90.3% | **78.90%** | 82.26% / 68.42% / 83.64% / 81.99% / 78.21% | 0.0450 | 70.0G | done |

### Group `r115_w46_r90_zt_4p5h` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r115_w46_r90_s2_448p_4p5h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 297.8m | 11320 | **81.76%** `swa_85` | 89.8% | **78.39%** | 81.00% / 67.88% / 82.95% / 81.83% / 78.32% | 0.0466 | 71.8G | done |

### Group `r115_w46_zt_v11` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r115_w46_r105vnorm_s2_448p_3h_zt_v11mega_clean_s2pc025_d17x22_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s42_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 201.0m | 4633 | **82.29%** `swa_85` | 90.4% | **78.19%** | 82.29% / 67.19% / 82.88% / 81.14% / 77.47% | 0.0456 | 72.4G | done |

### Group `r116_w46_livew29_refresh` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r116_w46_r68_s2_448p_3h_distill_v4mega_v2_mose28_tstop50_T8_hc0_l2sp000_s2026_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 206.6m | 6064 | **82.95%** `power_s02` | 91.1% | **79.14%** | 82.18% / 68.17% / 84.20% / 82.25% / 78.89% | 0.0498 | 52.2G | done |
| `r116_w46_r90_s2_448p_3h_zt_v4mega_v2_mose35_al100_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp000_s2026_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 206.6m | 4142 | **80.98%** `power_s03` | 88.9% | **77.96%** | 80.98% / 66.21% / 82.69% / 81.72% / 78.20% | 0.0482 | 71.8G | done |

### Group `r117_w47_work_r90_zt_s2_v10mega_pc023_al55_T12_2ts_l2sp005_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r117_w47_r90_s2_448p_3h_zt_v10mega_clean_pc023_mose462_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 200.5m | 4728 | **81.45%** `raw` | 89.4% | **78.05%** | 81.45% / 66.71% / 82.64% / 81.75% / 77.72% | 0.0463 | 72.5G | done |

### Group `r118_w47_foureyes_r68_s2_4p5h_distill_v4mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r118_w47_r68_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s2026_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 301.2m | 10665 | **83.66%** `power_s015` | 91.9% | **79.92%** | 83.09% / 70.60% / 84.19% / 82.74% / 79.00% | 0.0440 | 75.9G | done |

### Group `r118_w47_server2g_s1_1p75h_screen_v4mega_v2` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r118_w47a_vnorm_47a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 105.0m / 123.6m | 3122 | **73.07%** `power_s015` | 80.2% | **71.77%** | 73.07% / 57.50% / 78.21% / 75.96% / 74.11% | 0.0675 | 70.2G | done |
| `r118_w47b_vnorm_47b_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 105.0m / 123.8m | 3055 | **72.23%** `raw` | 79.3% | **71.60%** | 72.23% / 56.92% / 78.66% / 76.42% / 73.78% | 0.0694 | 70.2G | done |

### Group `r119_w47_server2g_s1_1p75h_2x2_v4mega_v2` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r119_w47ab_vnorm_47ab_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 105.0m / 123.7m | 3084 | **72.93%** `raw` | 80.1% | **71.44%** | 72.93% / 56.63% / 78.48% / 75.87% / 73.32% | 0.0682 | 70.2G | done |
| `r119_w47a_vnorm_47a_s1_384p_1p75h_distill_v4mega_v2_s42_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 105.0m / 123.6m | 3109 | **72.65%** `power_s03` | 79.8% | **71.50%** | 72.65% / 56.71% / 77.97% / 76.26% / 73.90% | 0.0744 | 70.6G | done |

### Group `r11_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r11_vit5_s8_hhha_srv` | `vid_vit5_s8_hhha_128m` | `cashew_a` | 45.0m / 60.2m | 2606 | **63.41%** `swa_85` | 69.6% | **60.64%** | 63.41% / 45.29% / 67.91% / 63.14% / 63.48% | 0.0904 | 66.2G | done |
| `r11_hhha_v2_rope_srv` | `vid_hhha_v2_rope_128m` | `acorn_a` | 45.0m / 61.1m | 2502 | **62.44%** `raw` | 68.6% | **60.54%** | 62.44% / 45.43% / 67.74% / 63.10% / 64.01% | 0.1082 | 68.7G | done |

### Group `r11_arch_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` | `work_a` | 45.0m / 54.5m | 3203 | **57.73%** `raw` | 63.4% | **58.84%** | 57.73% / 44.81% / 65.88% / 62.01% / 63.75% | 0.1115 | 49.9G | done |

### Group `r11_recipe_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r11_hhha_s8kd_maxq` | `vid_hhha_st_heavy_128m` | `foureyes_a` | 45.0m / 58.9m | 2051 | **60.04%** `swa_85` | 65.9% | **58.52%** | 60.04% / 42.68% / 66.03% / 61.75% / 62.09% | 0.1025 | 65.5G | done |
| `r11_hhha_s2t12_maxq` | `vid_hhha_st_heavy_128m` | `ripper_a` | 45.0m / 63.1m | 1815 | **59.37%** `swa_85` | 65.2% | **57.08%** | 59.37% / 40.56% / 65.17% / 60.18% / 60.14% | 0.1016 | 65.5G | done |
| `r11_hhha_s2res448_maxq` | `vid_hhha_st_heavy_128m` | `foureyes_b` | 45.0m / 63.2m | 1887 | **58.75%** `raw` | 64.5% | **57.21%** | 58.75% / 40.42% / 65.01% / 60.41% / 61.45% | 0.1053 | 65.5G | done |
| `r11_hhha_decoupled_wd_maxq` | `vid_hhha_st_heavy_128m` | `ripper_b` | 45.0m / 58.6m | 2190 | **58.44%** `raw` | 64.2% | **57.45%** | 58.44% / 42.07% / 65.33% / 60.43% / 60.98% | 0.0859 | 65.5G | done |

### Group `r120_w47_acorn_r68_s2_3h_distill_v4mega_mose35_al55_T8_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r120_w47_r68_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 211.1m | 5930 | **83.22%** `swa_90` | 91.4% | **79.63%** | 83.22% / 69.43% / 84.46% / 82.14% / 78.89% | 0.0412 | 52.7G | done |

### Group `r120_w47_ripper_r115vnorm_s2_4p5h_distill_v4mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r120_w47_r115vnorm_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 270.0m / 300.9m | 10924 | **82.99%** `raw` | 91.1% | **79.44%** | 82.87% / 68.63% / 84.26% / 82.47% / 78.99% | 0.0446 | 75.8G | done |

### Group `r120_w47_server2g_s1_1p75h_paired_s42_v4mega_v2` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r120_w47_vnorm_ctrl_s1_384p_1p75h_distill_v4mega_v2_s42_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 105.0m / 123.5m | 3125 | **71.80%** `power_s015` | 78.8% | **71.07%** | 71.80% / 55.39% / 78.39% / 76.14% / 73.64% | 0.0782 | 70.2G | done |

### Group `r120_w47a_foureyes_vnorm_47a_s1_12h_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r120_w47a_vnorm_47a_s1_384p_12h_distill_v4mega_v2_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 720.0m / 755.0m | 36303 | **81.98%** `power_s02` | 90.0% | **78.85%** | 81.98% / 67.39% / 83.43% / 82.56% / 78.91% | 0.0466 | 70.0G | done |

### Group `r121_w47_cashew_r115vnorm_s2_448p_3h_distill_v4mega_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r121_w47_r115vnorm_s2_448p_3h_distill_v4mega_v2_mose28_tstop50_T8_hc0_l2sp000_s2026_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 209.2m | 5934 | **82.73%** `power_s03` | 90.8% | **79.25%** | 82.73% / 68.51% / 83.96% / 82.17% / 78.86% | 0.0475 | 52.3G | done |

### Group `r121_w47_work_r115vnorm_s2_448p_3h_distill_v11mega_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r121_w47_r115vnorm_s2_448p_3h_distill_v11mega_clean_s2pc025_d17x22_tstop50_T8_hc0_l2sp005_s42_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 205.6m | 6616 | **83.02%** `swa_85` | 91.2% | **79.08%** | 83.02% / 68.07% / 83.71% / 82.02% / 78.56% | 0.0442 | 52.8G | done |

### Group `r122_w48_2g_s1_1p75h_screen_v4mega_v2` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r123_w48b_vnorm_47a_48b_s1_384p_1p75h_distill_v4mega_v2_s1337_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 105.0m / 120.9m | 3248 | **73.43%** `swa_90` | 80.6% | **71.55%** | 73.43% / 56.41% / 78.22% / 75.67% / 74.01% | 0.0718 | 70.2G | done |

### Group `r122_w48_server2g_s1_1p75h_screen_v4mega_v2` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r122_w48a_vnorm_47a_48a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 105.0m / 124.0m | 3092 | **72.72%** `raw` | 79.9% | **71.72%** | 72.72% / 57.18% / 78.55% / 76.10% / 74.04% | 0.0707 | 71.0G | done |

### Group `r124_w47_cashew_r115vnorm_s2_3h_distill_v4mega_mose35_al55_T8_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r124_w47_r115vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 209.3m | 6108 | **82.10%** `raw` | 90.2% | **79.16%** | 82.09% / 68.77% / 83.97% / 82.15% / 78.84% | 0.0437 | 52.8G | done |

### Group `r125_w48b_server2g_s1_1p75h_screen_v4mega_v2` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r125_w48b_vnorm_47a_48b_s1_384p_1p75h_distill_v4mega_v2_s42_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 105.0m / 124.0m | 3081 | **71.61%** `swa_85` | 78.6% | **70.69%** | 71.61% / 55.17% / 77.76% / 75.85% / 73.06% | 0.0840 | 70.2G | done |

### Group `r126_w47_work_r103vnorm_s2_3h_distill_v4mega_mose35_al55_T8_l2sp005_2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r126_w47_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 203.0m | 6883 | **83.03%** `power_s02` | 91.2% | **79.49%** | 83.03% / 68.59% / 84.45% / 82.46% / 78.93% | 0.0433 | 52.8G | done |

### Group `r127_w47a_ripper_vnorm_47a_s1_12h_zt_v11mega_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r127_w47a_vnorm_47a_s1_384p_12h_zt_v11mega_clean_s42_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 720.0m / 752.7m | 40367 | **81.20%** `power_s015` | 89.2% | **77.85%** | 81.18% / 67.11% / 82.41% / 81.27% / 77.26% | 0.0509 | 65.9G | done |

### Group `r128_w47_acorn_r105vnorm_s2_3h_zt_v4mega_mose35_al55_T8_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r128_w47_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T8_hc0_l2sp005_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 205.9m | 6422 | **81.74%** `power_s02` | 89.8% | **78.29%** | 81.74% / 67.67% / 82.75% / 81.45% / 77.83% | 0.0468 | 50.1G | done |

### Group `r129_w47_cashew_r90_s2_3h_zt_v4mega_mose35_al55_T8_l2sp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r129_w47_r90_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T8_hc0_l2sp005_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 207.8m | 6433 | **80.80%** `power_s03` | 88.7% | **77.51%** | 80.18% / 65.47% / 82.67% / 81.60% / 77.63% | 0.0500 | 50.0G | done |

### Group `r12_ablate_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r12_hhha_corr16_maxq` | `vid_hhha_corr16_128m` | `foureyes_a` | 45.0m / 59.3m | 1988 | **67.47%** `raw` | 74.1% | **65.58%** | 67.47% / 48.16% / 72.80% / 70.58% / 68.86% | 0.0898 | 68.0G | done |
| `r12_hhha_tinyzoom_maxq` | `vid_hhha_st_heavy_128m` | `ripper_b` | 45.0m / 58.6m | 2191 | **63.45%** `raw` | 69.7% | **59.73%** | 63.46% / 42.83% / 67.25% / 62.58% / 62.52% | 0.0902 | 65.3G | done |
| `r12_hgha_trihybrid_maxq` | `vid_hgha_trihybrid_128m` | `foureyes_b` | 45.0m / 58.9m | 2219 | **61.27%** `power_s02` | 67.3% | **59.43%** | 61.27% / 45.04% / 66.59% / 61.83% / 62.40% | 0.0973 | 65.0G | done |
| `r12_hhha_aol_mars_maxq` | `vid_hhha_st_heavy_128m` | `ripper_a` | 45.0m / 58.7m | 2135 | **58.49%** `power_s015` | 64.2% | **57.72%** | 58.49% / 42.93% / 65.93% / 60.63% / 60.62% | 0.0981 | 65.5G | done |

### Group `r12_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r12_vit5_s8_corr16_srv` | `vid_vit5_s8_corr16_128m` | `acorn_a` | 45.0m / 60.4m | 2509 | **67.07%** `swa_85` | 73.7% | **66.08%** | 67.07% / 49.93% / 73.50% / 70.59% / 69.33% | 0.0958 | 69.1G | done |
| `r12_hgha_corr16_srv` | `vid_hgha_corr16_128m` | `cashew_a` | 45.0m / 61.3m | 2552 | **66.47%** `swa_85` | 73.0% | **66.09%** | 66.47% / 50.43% / 73.39% / 70.58% / 69.55% | 0.0866 | 68.0G | done |

### Group `r12_super_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r12_vit5_s8_corr16_super_ws` | `vid_vit5_s8_corr16_128m` | `work_a` | 45.0m / 57.0m | 2533 | **67.88%** `swa_90` | 74.5% | **66.51%** | 67.88% / 49.86% / 73.89% / 70.42% / 70.50% | 0.1038 | 69.1G | done |

### Group `r130_w47a_work_r120vnorm47a_s2_3h_distill_v4mega_mose35_al55_T8_l2sp005_2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r130_w47a_r120vnorm47a_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 204.2m | 6953 | **82.72%** `swa_85` | 90.8% | **79.48%** | 82.72% / 68.52% / 84.12% / 82.68% / 79.37% | 0.0445 | 52.8G | done |

### Group `r131_w47a_foureyes_r120vnorm47a_s2_4p5h_distill_v4mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r131_w47a_r120vnorm47a_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 270.0m | 0 | — | — | — | — | — | — | running |

### Group `r132_w47a_ripper_r127vnorm47a_zt_s2_4p5h_v4mega_T12_2ts_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r132_w47a_r127vnorm47a_s2_448p_4p5h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 270.0m / 270.0m | 0 | — | — | — | — | — | — | running |

### Group `r13_ablate_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r13_hhha_corr16_bnd_tiny_maxq` | `vid_hhha_corr16_128m` | `foureyes_b` | 45.0m / 58.9m | 2137 | **68.31%** `swa_85` | 75.0% | **64.92%** | 68.31% / 45.68% / 73.00% / 70.72% / 66.88% | 0.0790 | 68.2G | done |
| `r13_hhha_corr16_stridemix_maxq` | `vid_hhha_corr16_128m` | `ripper_a` | 45.0m / 59.0m | 2078 | **68.03%** `swa_85` | 74.7% | **66.17%** | 68.03% / 50.00% / 72.48% / 70.68% / 69.66% | 0.0819 | 68.3G | done |
| `r13_hhha_corr16_cautious_maxq` | `vid_hhha_corr16_128m` | `ripper_b` | 45.0m / 58.9m | 2114 | **67.63%** `power_s015` | 74.3% | **66.39%** | 67.63% / 50.95% / 73.47% / 70.60% / 69.32% | 0.0865 | 68.0G | done |
| `r13_vit5_s8_hgha_corr16_maxq` | `vid_vit5_s8_hgha_corr16_128m` | `foureyes_a` | 45.0m / 59.3m | 2012 | **67.02%** `raw` | 73.6% | **65.56%** | 67.02% / 48.84% / 72.72% / 70.11% / 69.14% | 0.0795 | 67.6G | done |

### Group `r13_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r13_vit5_s8_itercorr_srv` | `vid_vit5_s8_itercorr_128m` | `acorn_a` | 45.0m / 61.1m | 2454 | **67.36%** `power_s015` | 74.0% | **66.34%** | 67.36% / 50.37% / 73.11% / 71.07% / 69.79% | 0.0910 | 71.0G | done |
| `r13_vit5_s8_hgha_itercorr_srv` | `vid_vit5_s8_hgha_itercorr_128m` | `cashew_a` | 45.0m / 61.3m | 2524 | **65.96%** `raw` | 72.4% | **66.05%** | 65.96% / 49.92% / 73.44% / 70.89% / 70.02% | 0.0891 | 69.6G | done |

### Group `r13_clean_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r13_vit5_s8_corr16_clean_ws` | `vid_vit5_s8_corr16_128m` | `work_a` | 45.0m / 57.3m | 2524 | **69.37%** `swa_90` | 76.2% | **66.86%** | 69.37% / 49.89% / 74.12% / 70.28% / 70.64% | 0.0876 | 69.1G | done |

### Group `r14_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r14_vit5_s8_sprint_mfcorr16_srv` | `vid_vit5_s8_sprint_mfcorr16_128m` | `cashew_a` | 45.0m / 61.4m | 2589 | **67.73%** `swa_85` | 74.4% | **66.81%** | 67.73% / 50.72% / 73.93% / 71.71% / 69.97% | 0.0785 | 69.5G | done |
| `r14_vit5_s8_mfcorr16_srv` | `vid_vit5_s8_mfcorr16_128m` | `acorn_a` | 45.0m / 61.3m | 2368 | **67.00%** `raw` | 73.6% | **66.67%** | 67.00% / 50.50% / 73.74% / 71.65% / 70.45% | 0.0983 | 73.0G | done |

### Group `r14_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r14_champ_hgha_mfcorr16_4g` | `vid_hgha_mfcorr16_128m` | `ripper_4g` | 90.0m / 101.2m | 3933 | **71.07%** `swa_85` | 78.0% | **70.21%** | 71.07% / 53.87% / 77.53% / 75.10% / 73.49% | 0.0818 | 72.1G | done |
| `r14_champ_vit5_s8_mfcorr16_4g` | `vid_vit5_s8_mfcorr16_128m` | `foureyes_4g` | 90.0m / 100.6m | 3708 | **70.93%** `swa_85` | 77.9% | **70.09%** | 70.93% / 53.45% / 77.78% / 74.53% / 73.75% | 0.0864 | 73.0G | done |

### Group `r14_stage2_polish_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r14_stage2_448_polish_ws` | `vid_vit5_s8_mfcorr16_128m` | `work_a` | 45.0m / 57.2m | 1607 | **69.41%** `swa_85` | 76.2% | **67.98%** | 69.41% / 51.24% / 75.82% / 71.85% / 71.58% | 0.0988 | 51.9G | done |

### Group `r15_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r15_vit5_s8_discmf_srv` | `vid_vit5_s8_discmf_128m` | `acorn_a` | 45.0m / 61.9m | 2309 | **67.86%** `swa_85` | 74.5% | **66.54%** | 67.86% / 50.20% / 73.79% / 71.09% / 69.76% | 0.0870 | 74.0G | done |
| `r15_vit5_s8_sprint_discmf_srv` | `vid_vit5_s8_sprint_discmf_128m` | `cashew_a` | 45.0m / 61.8m | 2528 | **67.78%** `power_s03` | 74.4% | **66.98%** | 67.78% / 50.90% / 74.58% / 71.37% / 70.26% | 0.0969 | 70.3G | done |

### Group `r15_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r15_stage2_448_champ_hgha_4g` | `vid_hgha_discmf_128m` | `ripper_4g` | 75.0m / 86.3m | 2022 | **71.70%** `raw` | 78.7% | **71.21%** | 71.70% / 56.19% / 78.82% / 75.20% / 74.13% | 0.0883 | 55.4G | done |
| `r15_champ_sprint_discmf_4g` | `vid_vit5_s8_sprint_discmf_128m` | `foureyes_4g` | 90.0m / 100.7m | 4023 | **71.14%** `swa_90` | 78.1% | **70.08%** | 71.14% / 54.38% / 76.72% / 74.58% / 73.56% | 0.0897 | 70.5G | done |

### Group `r15_stage2_teacher_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r15_stage2_448_teacher_ws` | `vid_vit5_s8_mfcorr16_128m` | `work_a` | 45.0m / 57.7m | 1529 | **69.37%** `raw` | 76.2% | **68.19%** | 69.37% / 51.84% / 75.66% / 72.40% / 71.68% | 0.0889 | 54.6G | done |

### Group `r16_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r16_hgha_objptr_srv` | `vid_hgha_objptr_128m` | `cashew_a` | 45.0m / 63.3m | 2291 | **67.73%** `power_s03` | 74.4% | **66.83%** | 67.73% / 50.49% / 74.00% / 71.32% / 70.59% | 0.0867 | 73.5G | done |
| `r16_vit5_s8_sprint_objptr_srv` | `vid_vit5_s8_sprint_objptr_128m` | `acorn_a` | 45.0m / 62.3m | 2469 | **67.23%** `raw` | 73.8% | **66.89%** | 67.23% / 50.65% / 73.90% / 71.84% / 70.81% | 0.0896 | 71.0G | done |

### Group `r16_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r16_stage2_448_mose_champ_sprint_4g` | `vid_vit5_s8_sprint_discmf_128m` | `foureyes_4g` | 75.0m / 87.1m | 2145 | **73.69%** `raw` | 80.9% | **72.09%** | 73.69% / 57.73% / 79.27% / 75.36% / 74.39% | 0.0855 | 52.6G | done |
| `r16_stage3_512_mose_champ_hgha_4g` | `vid_hgha_discmf_128m` | `ripper_4g` | 75.0m / 88.7m | 1282 | **71.66%** `swa_85` | 78.7% | **71.55%** | 71.66% / 57.00% / 79.21% / 75.61% / 74.30% | 0.0985 | 42.4G | done |

### Group `r16_stage2_refhw_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r16_stage2_448_refhw_mose_ws` | `vid_vit5_s8_mfcorr16_128m` | `work_a` | 45.0m / 59.8m | 1529 | **70.35%** `power_s02` | 77.3% | **68.44%** | 70.35% / 52.55% / 75.88% / 71.86% / 71.57% | 0.0889 | 54.8G | done |

### Group `r17_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r17_hgha_memiou_srv` | `vid_hgha_memiou_128m` | `cashew_a` | 45.0m / 63.5m | 2261 | **68.02%** `power_s02` | 74.7% | **66.95%** | 68.02% / 50.72% / 74.36% / 71.15% / 70.50% | 0.0845 | 73.6G | done |
| `r17_vit5_s8_sprint_memiou_srv` | `vid_vit5_s8_sprint_memiou_128m` | `acorn_a` | 45.0m / 62.9m | 2415 | **67.76%** `raw` | 74.4% | **67.07%** | 67.76% / 50.86% / 74.43% / 71.65% / 70.67% | 0.0872 | 70.9G | done |

### Group `r17_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r17_champ_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` | `ripper_4g` | 90.0m / 100.9m | 4097 | **72.83%** `power_s015` | 80.0% | **71.13%** | 72.83% / 56.34% / 77.61% / 75.17% / 73.70% | 0.0917 | 70.8G | done |
| `r17_stage3_512_mose_champ_sprint_4g` | `vid_vit5_s8_sprint_discmf_128m` | `foureyes_4g` | 75.0m / 86.7m | 1383 | **72.03%** `power_s02` | 79.1% | **71.09%** | 72.03% / 56.27% / 78.98% / 74.44% / 73.74% | 0.0997 | 38.6G | done |

### Group `r17_stage2_ldist_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r17_stage2_448_refhw_mose_ldist_ws` | `vid_vit5_s8_mfcorr16_128m` | `work_a` | 45.0m / 59.8m | 1528 | **70.66%** `power_s015` | 77.6% | **68.61%** | 70.66% / 52.56% / 75.91% / 72.02% / 71.87% | 0.0904 | 54.9G | done |

### Group `r18_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r18_vit5_s8_sprint_deep_memiou_srv` | `vid_vit5_s8_sprint_deep_memiou_128m` | `cashew_a` | 45.0m / 64.2m | 2392 | **67.81%** `power_s03` | 74.5% | **66.57%** | 67.81% / 50.21% / 73.56% / 70.72% / 70.53% | 0.0858 | 73.2G | done |
| `r18_vit5_s8_sprint_multimask_srv` | `vid_vit5_s8_sprint_multimask_128m` | `acorn_a` | 45.0m / 63.0m | 2322 | **66.71%** `swa_85` | 73.3% | **66.37%** | 66.71% / 50.61% / 73.22% / 71.24% / 70.05% | 0.0849 | 72.2G | done |

### Group `r18_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r18_stage2_448_mose_ldist_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` | `ripper_4g` | 75.0m / 89.2m | 2149 | **74.04%** `swa_75` | 81.3% | **72.55%** | 74.04% / 58.31% / 79.72% / 76.02% / 74.68% | 0.0837 | 54.0G | done |
| `r18_champ_sprint_multimask_selfkd_4g` | `vid_vit5_s8_sprint_multimask_128m` | `foureyes_4g` | 90.0m / 102.9m | 3209 | **71.71%** `swa_85` | 78.7% | **69.87%** | 71.71% / 54.65% / 76.84% / 73.46% / 72.71% | 0.0774 | 74.8G | done |

### Group `r18_stage2_selfkd_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r18_stage2_448_selfkd_ws` | `vid_vit5_s8_mfcorr16_128m` | `work_a` | 45.0m / 62.3m | 1336 | **69.35%** `swa_75` | 76.2% | **68.16%** | 69.35% / 52.78% / 76.07% / 71.52% / 71.10% | 0.0963 | 57.2G | done |

### Group `r19_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r19_hgha_ps4_memv3_srv` | `vid_hgha_ps4_memv3_128m` | `cashew_a` | 45.0m / 63.8m | 2241 | **68.67%** `power_s015` | 75.4% | **66.94%** | 68.68% / 50.08% / 73.95% / 71.54% / 70.45% | 0.0870 | 74.5G | done |
| `r19_vit5_s8_sprint_ps4_memv3_srv` | `vid_vit5_s8_sprint_ps4_memv3_128m` | `acorn_a` | 45.0m / 63.2m | 2400 | **67.32%** `swa_85` | 73.9% | **67.34%** | 67.32% / 51.32% / 75.23% / 71.66% / 71.15% | 0.0847 | 72.0G | done |

### Group `r19_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r19_stage2_448_ps4_memv3_champ_sprint_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` | `ripper_4g` | 75.0m / 89.3m | 2124 | **73.79%** `power_s015` | 81.0% | **72.94%** | 73.79% / 59.26% / 80.09% / 76.68% / 74.89% | 0.0792 | 54.5G | done |
| `r19_champ_sprint_ps4_memv3_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` | `foureyes_4g` | 90.0m / 102.8m | 3931 | **71.55%** `swa_75` | 78.6% | **71.11%** | 71.55% / 57.33% / 78.37% / 74.76% / 73.54% | 0.0788 | 73.0G | done |

### Group `r19_stage2_hfm_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r19_stage2_448_hfm_ws` | `vid_vit5_s8_mfcorr16_128m` | `work_a` | 45.0m / 62.4m | 1523 | **70.55%** `power_s010` | 77.5% | **68.14%** | 70.55% / 51.70% / 75.96% / 71.41% / 71.10% | 0.0871 | 55.8G | done |

### Group `r1_arch_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r1_vit5_ha_iso` | `vid_vit5_ha_3d_iso_128m` | `foureyes_a` | 45.0m / 54.5m | 868 | **35.65%** `raw` | 39.1% | **36.26%** | 35.65% / 25.94% / 43.77% / 36.15% / 39.81% | 0.1907 | 50.3G | done |
| `r1_ha_interleaved` | `vid_ha_interleaved_st_128m` | `ripper_a` | 45.1m / 55.3m | 846 | **33.74%** `raw` | 37.0% | **35.50%** | 33.74% / 25.38% / 42.42% / 36.17% / 39.79% | 0.1821 | 61.6G | done |
| `r1_hhaa_wide` | `vid_hhaa_wide_shallow_128m` | `foureyes_b` | 45.0m / 53.7m | 868 | **32.50%** `raw` | 35.7% | **35.39%** | 32.50% / 26.02% / 42.59% / 35.76% / 40.09% | 0.2045 | 58.8G | done |
| `r1_hhaa_2d1d_pyr` | `vid_hhaa_2d1d_pyr_128m` | `ripper_b` | 45.0m / 54.4m | 807 | **31.19%** `raw` | 34.2% | **34.19%** | 31.19% / 25.47% / 41.19% / 34.87% / 38.22% | 0.2034 | 60.8G | done |

### Group `r1_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r1_hhaa_wide_srv` | `vid_hhaa_wide_shallow_128m` | `cashew_a` | 45.0m / 54.0m | 1051 | **35.52%** `raw` | 39.0% | **38.52%** | 35.52% / 29.46% / 45.85% / 38.73% / 43.04% | 0.1872 | 58.8G | done |
| `r1_hhaa_3d_native_srv` | `vid_hhaa_3d_native_128m` | `acorn_a` | 45.0m / 55.6m | 773 | **28.47%** `raw` | 31.3% | **32.53%** | 28.47% / 23.72% / 39.40% / 34.20% / 36.86% | 0.2148 | 65.8G | done |

### Group `r1_ctrl_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r1_scratch_ctrl_wide` | `vid_hhaa_wide_shallow_128m` | `work_a` | 45.0m / 52.1m | 1528 | **35.53%** `raw` | 39.0% | **40.49%** | 35.53% / 31.44% / 47.95% / 42.13% / 45.43% | 0.1889 | 53.3G | done |

### Group `r20_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r20_vit5_s8_sprint_s8corr_srv` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 63.3m | 2350 | **67.70%** `raw` | 74.3% | **67.00%** | 67.70% / 50.73% / 74.02% / 71.76% / 70.81% | 0.0820 | 72.7G | done |
| `r20_hgha_s8corr_srv` | `vid_hgha_s8corr_128m` | `cashew_a` | 45.0m / 64.4m | 2198 | **65.41%** `power_s015` | 71.8% | **66.20%** | 65.41% / 50.35% / 73.77% / 71.42% / 70.07% | 0.1154 | 75.5G | done |

### Group `r20_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r20_stage2_448_s8corr_champ_sprint_4g` | `vid_vit5_s8_sprint_s8corr_128m` | `ripper_4g` | 75.0m / 89.6m | 2091 | **74.02%** `swa_75` | 81.3% | **73.32%** | 74.02% / 60.45% / 80.49% / 76.52% / 75.13% | 0.0777 | 55.4G | done |
| `r20_stage2_448_ps4_clean_champ_sprint_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` | `foureyes_4g` | 75.0m / 89.4m | 2074 | **73.14%** `power_s03` | 80.3% | **72.02%** | 72.23% / 58.39% / 79.57% / 75.80% / 74.10% | 0.0843 | 54.6G | done |

### Group `r20_stage2_w20_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r20_stage2_448_lookalike_tversky_ws` | `vid_vit5_s8_mfcorr16_128m` | `work_a` | 45.0m / 62.4m | 1524 | **69.23%** `swa_75` | 76.0% | **68.04%** | 69.23% / 51.92% / 75.71% / 71.74% / 71.62% | 0.0933 | 55.9G | done |

### Group `r21_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r21_ablate_s8heavy_sprint_2g` | `vid_vit5_s8heavy_sprint_128m` | `cashew_a` | 45.0m / 64.0m | 2214 | **68.93%** `raw` | 75.7% | **67.25%** | 68.93% / 50.74% / 74.55% / 71.40% / 70.63% | 0.0913 | 79.8G | done |
| `r21_ablate_ms8film_sprint_2g` | `vid_vit5_s8_sprint_ms8film_128m` | `acorn_a` | 45.0m / 63.2m | 2324 | **67.36%** `swa_90` | 74.0% | **66.99%** | 67.37% / 51.27% / 73.77% / 71.43% / 71.10% | 0.0923 | 73.9G | done |

### Group `r21_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r21_stage2_448_ms8film_fv_champ_sprint_4g` | `vid_vit5_s8_sprint_ms8film_128m` | `ripper_4g` | 75.0m / 89.7m | 2020 | **74.91%** `power_s010` | 82.3% | **73.75%** | 74.91% / 60.53% / 80.53% / 77.40% / 75.37% | 0.0653 | 56.9G | done |
| `r21_champ_s8heavy_sprint_4g` | `vid_vit5_s8heavy_sprint_128m` | `foureyes_4g` | 90.0m / 104.3m | 3606 | **71.21%** `swa_75` | 78.2% | **70.60%** | 71.21% / 55.48% / 77.78% / 74.99% / 73.55% | 0.0897 | 80.9G | done |

### Group `r21_stage2_fv_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r21_stage2_448_fullvideo_kd_2g` | `vid_vit5_s8_mfcorr16_128m` | `work_a` | 45.0m / 59.9m | 1489 | **70.46%** `raw` | 77.4% | **68.17%** | 70.46% / 51.25% / 75.53% / 71.84% / 71.78% | 0.0936 | 55.6G | done |

### Group `r22_arch_mems8_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r22_ctrl_s8corr_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 63.4m | 2327 | **69.31%** `raw` | 76.1% | **67.95%** | 69.31% / 51.95% / 75.17% / 71.98% / 71.34% | 0.0874 | 73.7G | done |
| `r22_ablate_mems8_server2g` | `vid_vit5_s8_sprint_mems8_128m` | `cashew_a` | 45.0m / 63.7m | 2277 | **66.70%** `swa_90` | 73.2% | **66.70%** | 66.71% / 50.27% / 74.47% / 71.14% / 70.90% | 0.1096 | 74.8G | done |

### Group `r22_aug_ablate_maxq2g` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r22_aug_p1_cam_affine_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `foureyes_b` | 45.0m / 60.5m | 2058 | **67.25%** `power_s03` | 73.8% | **66.85%** | 67.25% / 51.07% / 73.96% / 71.14% / 70.83% | 0.0941 | 73.7G | done |
| `r22_aug_ctrl_s8corr_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `foureyes_a` | 45.0m / 60.6m | 1957 | **66.90%** `raw` | 73.5% | **66.72%** | 66.90% / 50.73% / 74.08% / 71.02% / 70.85% | 0.1001 | 73.7G | done |
| `r22_aug_p2_copy_paste_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `ripper_a` | 45.0m / 60.4m | 2035 | **66.89%** `power_s03` | 73.5% | **66.20%** | 66.89% / 49.63% / 73.87% / 70.57% / 70.04% | 0.1000 | 73.7G | done |
| `r22_aug_p3_video_photo_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `ripper_b` | 45.0m / 60.3m | 2075 | **65.84%** `raw` | 72.3% | **66.52%** | 65.84% / 50.66% / 74.34% / 71.20% / 70.55% | 0.0993 | 74.0G | done |

### Group `r22_pilot_tnone_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r22_pilot_teacher_none_s8corr_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.6m | 2653 | **66.53%** `swa_90` | 73.1% | **66.19%** | 66.53% / 49.77% / 73.96% / 70.76% / 69.91% | 0.0966 | 70.2G | done |

### Group `r23_scale12h_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r23_scale12h_distill_s8corr_4g` | `vid_vit5_s8_sprint_s8corr_128m` | `ripper_4g` | 720.0m / 858.0m | 32144 | **80.46%** `power_s03` | 88.4% | **77.07%** | 80.43% / 64.74% / 82.44% / 80.18% / 77.57% | 0.0534 | 75.0G | done |
| `r23_scale12h_scratch_tnone_s8corr_4g` | `vid_vit5_s8_sprint_s8corr_128m` | `foureyes_4g` | 720.0m / 862.6m | 32993 | **78.22%** `swa_85` | 85.9% | **75.60%** | 77.86% / 62.86% / 81.16% / 79.11% / 77.00% | 0.0631 | 71.2G | done |

### Group `r23_server2g_ablate` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r23_aug_stack_p1p4_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 63.6m | 2338 | **67.92%** `power_s015` | 74.6% | **67.21%** | 67.92% / 51.17% / 74.65% / 71.43% / 70.88% | 0.0984 | 73.8G | done |
| `r23_tbptt_8plus8_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `cashew_a` | 45.0m / 63.2m | 1187 | **63.91%** `power_s015` | 70.2% | **64.14%** | 63.91% / 48.06% / 71.21% / 69.01% / 68.53% | 0.1148 | 75.2G | done |

### Group `r23_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r23_aug_p1p4_teacher_none_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.5m | 2685 | **67.45%** `raw` | 74.1% | **66.66%** | 67.45% / 51.00% / 73.92% / 70.83% / 70.10% | 0.0949 | 70.0G | done |

### Group `r24_server2g_ablate` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r24_aug_c1_occluder_sweep_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 63.3m | 2351 | **68.54%** `power_s015` | 75.3% | **67.16%** | 68.54% / 51.12% / 74.38% / 71.01% / 70.74% | 0.1017 | 73.7G | done |
| `r24_aug_p4a_varstride_only_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `cashew_a` | 45.0m / 63.3m | 2365 | **66.15%** `raw` | 72.6% | **66.58%** | 66.15% / 50.33% / 74.10% / 71.42% / 70.90% | 0.1072 | 74.0G | done |

### Group `r24_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r24_aug_p1p4c1_teacher_none_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.6m | 2685 | **66.46%** `raw` | 73.0% | **66.40%** | 66.46% / 50.33% / 73.77% / 71.07% / 70.38% | 0.1015 | 70.3G | done |

### Group `r25_server2g_arch` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r25_arch_compmem_only_server2g` | `vid_vit5_s8_sprint_compmem_only_128m` | `cashew_a` | 45.0m / 75.7m | 2358 | **67.81%** `raw` | 74.5% | **67.20%** | 67.81% / 51.19% / 75.12% / 71.09% / 70.79% | 0.0937 | 73.2G | done |
| `r25_arch_reidptr_server2g` | `vid_vit5_s8_sprint_reidptr_128m` | `acorn_a` | 45.0m / 76.2m | 2299 | **66.64%** `swa_85` | 73.2% | **66.92%** | 66.64% / 51.11% / 74.28% / 71.67% / 70.91% | 0.0942 | 74.1G | done |

### Group `r25_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r25_arch_reidptr_teacher_none_2g` | `vid_vit5_s8_sprint_reidptr_128m` | `work_a` | 45.0m / 67.2m | 2635 | **65.33%** `swa_85` | 71.7% | **65.78%** | 65.33% / 49.37% / 73.69% / 70.70% / 69.78% | 0.1126 | 70.4G | done |

### Group `r26_s2_448p_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r26_s2_448p_t8_ctrl_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 79.0m | 1423 | **71.08%** `swa_90` | 78.1% | **69.19%** | 71.08% / 52.89% / 77.30% / 72.72% / 71.96% | 0.0890 | 55.4G | done |
| `r26_s2_448p_tbptt8p8_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `cashew_a` | 45.0m / 79.2m | 714 | **68.78%** `swa_85` | 75.5% | **67.95%** | 68.78% / 51.66% / 76.30% / 71.73% / 71.26% | 0.0931 | 56.1G | done |

### Group `r26_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r26_tnone_p1p4_boomerang25_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.6m | 2664 | **65.74%** `raw` | 72.2% | **66.10%** | 65.74% / 50.36% / 74.08% / 70.19% / 70.11% | 0.1071 | 70.0G | done |

### Group `r27_s2_448p_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r27_s2_448p_selfkd_ttahflip_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 79.0m | 1135 | **69.55%** `power_s015` | 76.4% | **68.78%** | 69.55% / 52.84% / 76.81% / 72.76% / 71.93% | 0.0891 | 56.9G | done |
| `r27_s2_448p_lightaug_c1p4b_adapt_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `cashew_a` | 45.0m / 78.8m | 1433 | **69.51%** `swa_90` | 76.3% | **68.93%** | 69.07% / 53.13% / 77.16% / 72.99% / 72.29% | 0.0885 | 55.4G | done |

### Group `r27_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r27_tnone_p1_p4b_novarstride_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.6m | 2658 | **66.53%** `swa_90` | 73.1% | **66.18%** | 66.53% / 48.83% / 74.16% / 70.92% / 70.44% | 0.0996 | 70.2G | done |

### Group `r28_s2_448p_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r28_s2_448p_pure_gt_tnone_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `cashew_a` | 45.0m / 78.4m | 1488 | **69.60%** `swa_85` | 76.4% | **68.58%** | 69.60% / 52.14% / 76.81% / 72.46% / 71.87% | 0.0885 | 52.9G | done |
| `r28_s2_448p_c1_15_solo_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 79.0m | 1427 | **69.32%** `power_s02` | 76.1% | **68.72%** | 69.21% / 52.55% / 77.09% / 72.81% / 71.95% | 0.0973 | 55.5G | done |

### Group `r28_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r28_tnone_p1p4_lookalike25_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.6m | 2657 | **65.88%** `raw` | 72.3% | **65.81%** | 65.88% / 49.72% / 73.08% / 70.25% / 70.11% | 0.1047 | 70.3G | done |

### Group `r29_s2_448p_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r29_s2_448p_lookalike25_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `cashew_a` | 45.0m / 78.9m | 1433 | **68.91%** `swa_90` | 75.7% | **69.01%** | 68.91% / 53.53% / 76.91% / 73.16% / 72.52% | 0.0871 | 55.4G | done |

### Group `r29_server2g_aug` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r29_aug_lookalike25_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 63.4m | 2335 | **66.56%** `swa_85` | 73.1% | **66.54%** | 66.56% / 50.57% / 74.31% / 70.62% / 70.64% | 0.1018 | 73.7G | done |

### Group `r29_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r29_tnone_p1p4_p3soft_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.6m | 2656 | **67.38%** `power_s02` | 74.0% | **66.75%** | 67.39% / 50.49% / 73.80% / 71.52% / 70.58% | 0.0935 | 70.0G | done |

### Group `r2_arch_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r2_hhha_feat512_srv` | `vid_hhha_st_heavy_128m` | `cashew_a` | 45.0m / 59.1m | 2554 | **48.17%** `power_s05` | 52.9% | **47.78%** | 48.17% / 34.64% / 56.31% / 49.70% / 50.07% | 0.1296 | 65.5G | done |
| `r2_vit5_feat512_srv` | `vid_vit5_ha_3d_iso_128m` | `acorn_a` | 45.0m / 56.3m | 2948 | **44.43%** `power_s03` | 48.8% | **46.75%** | 44.43% / 34.65% / 55.09% / 49.11% / 50.48% | 0.1667 | 49.4G | done |

### Group `r2_lr_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r2_hhha_lr12e4_ws` | `vid_hhha_st_heavy_128m` | `work_a` | 45.0m / 56.1m | 2572 | **35.32%** `raw` | 38.8% | **38.45%** | 35.32% / 29.01% / 44.48% / 40.36% / 43.10% | 0.2072 | 65.5G | done |

### Group `r2_recipe_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r2_drop50_512feat` | `vid_hhha_st_heavy_128m` | `ripper_b` | 45.0m / 57.2m | 2315 | **44.58%** `power_s03` | 49.0% | **45.97%** | 44.58% / 33.97% / 54.63% / 47.84% / 48.84% | 0.1556 | 65.5G | done |
| `r2_featonly512` | `vid_hhha_st_heavy_128m` | `foureyes_b` | 45.0m / 57.3m | 2146 | **42.69%** `power_s02` | 46.9% | **43.51%** | 42.69% / 32.22% / 51.51% / 44.63% / 46.50% | 0.1586 | 65.5G | done |
| `r2_full512_decay` | `vid_hhha_st_heavy_128m` | `foureyes_a` | 45.0m / 57.5m | 1891 | **38.03%** `raw` | 41.8% | **39.71%** | 38.03% / 29.83% / 46.38% / 40.86% / 43.43% | 0.1922 | 66.4G | done |
| `r2_drop40_768full` | `vid_hhha_st_heavy_128m` | `ripper_a` | 45.0m / 57.4m | 2123 | **35.94%** `raw` | 39.5% | **39.76%** | 35.94% / 29.05% / 46.96% / 42.39% / 44.47% | 0.1817 | 66.4G | done |

### Group `r30_s2_448p_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r30_s2_448p_lr3e4_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `cashew_a` | 45.0m / 78.9m | 1432 | **70.79%** `swa_90` | 77.7% | **69.17%** | 70.79% / 53.32% / 76.83% / 72.90% / 72.04% | 0.0813 | 55.4G | done |
| `r30_s2_448p_lookalike10_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 79.0m | 1431 | **70.39%** `swa_85` | 77.3% | **69.36%** | 70.39% / 53.44% / 77.22% / 73.22% / 72.52% | 0.0845 | 55.4G | done |

### Group `r30_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r30_tnone_p1p4_p3soft_gray05_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.6m | 2659 | **65.44%** `swa_85` | 71.9% | **65.92%** | 65.44% / 49.69% / 73.73% / 70.54% / 70.19% | 0.1179 | 70.5G | done |

### Group `r31_w25_server2g_archs` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r31_w25_arch45_compic2_server2g` | `vid_vit5_s8_sprint_compic2_128m` | `cashew_a` | 45.0m / 64.5m | 2635 | **68.21%** `swa_90` | 74.9% | **67.75%** | 68.21% / 51.12% / 75.19% / 72.40% / 71.83% | 0.0896 | 72.3G | done |
| `r31_w25_ctrl_s8corr_server2g` | `vid_vit5_s8_sprint_s8corr_128m` | `acorn_a` | 45.0m / 63.5m | 2664 | **67.82%** `raw` | 74.5% | **67.72%** | 67.82% / 51.15% / 75.78% / 72.55% / 71.29% | 0.1010 | 70.9G | done |

### Group `r31_w25_ws2g_orthrope_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r31_w25_orthrope_tnone_p1p4p3_2g` | `vid_vit5_s8_sprint_s8corr_orthrope_128m` | `work_a` | 45.0m / 58.5m | 3161 | **67.59%** `power_s015` | 74.2% | **67.20%** | 67.59% / 50.96% / 74.78% / 71.85% / 70.81% | 0.0921 | 67.7G | done |

### Group `r32_track1_s2_448p_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r32_s2_448p_3h_champ12h_distill_4g` | `vid_vit5_s8_sprint_s8corr_128m` | `ripper_4g` | 180.0m / 233.3m | 11756 | **81.10%** `swa_90` | 89.1% | **77.12%** | 80.00% / 64.75% / 82.69% / 80.37% / 77.79% | 0.0594 | 52.7G | done |
| `r32_s2_448p_3h_champ12h_tnone_4g` | `vid_vit5_s8_sprint_s8corr_128m` | `foureyes_4g` | 180.0m / 233.2m | 12136 | **78.06%** `power_s015` | 85.7% | **75.59%** | 77.96% / 62.51% / 81.67% / 78.88% / 76.92% | 0.0622 | 50.2G | done |

### Group `r32_w25_s2_448p_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r32_w25_s2_448p_compic2_ws_server2g` | `vid_vit5_s8_sprint_compic2_128m` | `cashew_a` | 45.0m / 79.5m | 1605 | **69.56%** `swa_85` | 76.4% | **69.14%** | 69.55% / 53.60% / 77.22% / 73.13% / 72.18% | 0.0937 | 54.1G | done |

### Group `r32_w25_server2g_orthrope` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r32_w25_orthrope_server2g` | `vid_vit5_s8_sprint_s8corr_orthrope_128m` | `acorn_a` | 45.0m / 63.6m | 2672 | **68.38%** `swa_85` | 75.1% | **67.71%** | 68.38% / 51.45% / 74.86% / 72.28% / 71.60% | 0.0918 | 70.9G | done |

### Group `r32_w25_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r32_w25_ctrl_s8corr_tnone_p1p4p3_2g` | `vid_vit5_s8_sprint_s8corr_128m` | `work_a` | 45.0m / 58.4m | 3157 | **68.05%** `power_s03` | 74.7% | **67.22%** | 68.05% / 50.75% / 74.78% / 71.54% / 71.00% | 0.1003 | 67.7G | done |

### Group `r33_w25_server2g_compic2_orth` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r33_w25_compic2_orthrope_seed43_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 64.0m | 2643 | **68.01%** `swa_85` | 74.7% | **67.72%** | 68.01% / 51.76% / 74.85% / 72.34% / 71.62% | 0.0844 | 72.2G | done |
| `r33_w25_compic2_orthrope_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 64.1m | 2639 | **67.06%** `power_s02` | 73.6% | **67.51%** | 67.06% / 51.51% / 75.09% / 72.26% / 71.63% | 0.0993 | 72.3G | done |

### Group `r33_w25_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r33_w25_compic2_orthrope_tnone_p1p4p3_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 59.1m | 3084 | **67.50%** `swa_85` | 74.1% | **67.19%** | 67.50% / 51.10% / 74.49% / 71.87% / 70.98% | 0.1042 | 68.8G | done |

### Group `r34_w25_server2g_compic2_cal` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r34_w25_compic2_orthrope_p1p4_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 64.3m | 2634 | **68.49%** `swa_85` | 75.2% | **67.82%** | 68.49% / 52.25% / 74.54% / 72.12% / 71.71% | 0.0899 | 72.4G | done |
| `r34_w25_compic2_orthrope_lr22e4_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 64.2m | 2633 | **68.48%** `power_s03` | 75.2% | **68.00%** | 68.48% / 51.59% / 75.40% / 72.84% / 71.69% | 0.0860 | 72.3G | done |

### Group `r34_w25_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r34_w25_compic2_orthrope_tnone_lr22e4_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 59.1m | 3100 | **66.51%** `raw` | 73.0% | **67.00%** | 66.51% / 51.21% / 74.77% / 71.83% / 70.67% | 0.1002 | 68.8G | done |

### Group `r35_track1_cobasin_fork_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r35_s2_448p_cobasin_fork_distill_4g` | `vid_vit5_s8_sprint_s8corr_128m` | `ripper_4g` | 180.0m / 91.9m | 11794 | **81.10%** `swa_85` | 89.1% | **77.27%** | 80.62% / 64.36% / 83.08% / 80.38% / 77.91% | 0.0519 | 50.0G | done |
| `r35_s2_448p_cobasin_fork_tnone_4g` | `vid_vit5_s8_sprint_s8corr_128m` | `foureyes_4g` | 180.0m / 92.0m | 12134 | **79.35%** `power_s03` | 87.1% | **75.60%** | 78.14% / 62.68% / 81.59% / 78.76% / 76.83% | 0.0673 | 50.0G | done |

### Group `r35_w25_server2g_compic2_12hcal` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r35_w25_compic2_orthrope_lr22e4_p1p4_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 77.4m | 2642 | **68.02%** `swa_85` | 74.7% | **67.42%** | 68.02% / 51.24% / 74.61% / 71.91% / 71.31% | 0.1021 | 72.4G | done |
| `r35_w25_compic2_orthrope_lr22e4_p1p4_p3soft_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.8m | 2618 | **67.08%** `raw` | 73.7% | **66.95%** | 67.08% / 50.43% / 74.54% / 71.45% / 71.24% | 0.1062 | 72.3G | done |

### Group `r35_w25_ws2g_tnone` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r35_w25_compic2_orthrope_tnone_lr18e4_selectmix_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 70.1m | 3089 | **68.06%** `raw` | 74.7% | **67.56%** | 68.06% / 52.03% / 74.99% / 71.79% / 70.93% | 0.0944 | 68.9G | done |

### Group `r36_w26_s2_448p_tnone_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r36_w26_s2_448p_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 71.1m | 1776 | **69.31%** `power_s02` | 76.1% | **68.47%** | 69.23% / 52.40% / 76.12% / 72.68% / 71.91% | 0.0956 | 49.4G | done |

### Group `r36_w26_s2_512p_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r36_w26_s2_512p_compic2_lkp10_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 80.1m | 1229 | **68.41%** `swa_85` | 75.1% | **68.19%** | 68.41% / 52.18% / 76.22% / 72.57% / 71.59% | 0.0983 | 70.4G | done |

### Group `r36_w26_scale12h_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r36_w26_scale12h_distill_compic2_orthrope_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 720.0m / 912.6m | 35951 | **80.10%** `raw` | 88.0% | **77.47%** | 79.97% / 65.59% / 82.85% / 80.74% / 78.19% | 0.0583 | 70.3G | done |
| `r36_w26_scale12h_tnone_compic2_orthrope_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 720.0m / 913.9m | 37801 | **78.44%** `power_s03` | 86.1% | **76.21%** | 77.83% / 63.94% / 81.67% / 79.89% / 77.72% | 0.0636 | 66.5G | done |

### Group `r36_w26_server2g_T10` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r36_w26_compic2_orthrope_T10_p1p4_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 78.6m | 1984 | **65.98%** `raw` | 72.5% | **66.11%** | 65.98% / 50.17% / 73.55% / 70.48% / 70.35% | 0.1138 | 86.8G | done |

### Group `r37_w26_s2_448p_compic2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r37_w26_s2_448p_compic2_from_p1p4_lkp10_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 80.0m | 1448 | **70.44%** `raw` | 77.3% | **69.40%** | 70.44% / 54.33% / 76.47% / 73.42% / 72.35% | 0.0902 | 52.4G | done |
| `r37_w26_s2_448p_compic2_lkp10_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.8m | 1476 | **69.67%** `swa_85` | 76.5% | **69.34%** | 69.67% / 54.06% / 76.90% / 73.60% / 72.46% | 0.0914 | 52.4G | done |

### Group `r37_w26_s3_512p_tnone_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r37_w26_s3_512p_from448p_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 71.3m | 1420 | **69.83%** `swa_85` | 76.7% | **68.45%** | 69.83% / 52.28% / 76.31% / 72.29% / 71.53% | 0.0982 | 66.4G | done |

### Group `r38_w26_s2_448p_lkp_ablation_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r38_w26_s2_448p_compic2_lkp00_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.4m | 1468 | **69.01%** `swa_90` | 75.8% | **68.90%** | 69.01% / 53.35% / 76.72% / 73.36% / 72.04% | 0.1002 | 52.4G | done |

### Group `r38_w26_s3_512p_compic2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r38_w26_s3_512p_from448p_compic2_lkp10_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.7m | 1240 | **69.53%** `swa_85` | 76.4% | **69.28%** | 69.15% / 53.82% / 77.03% / 73.63% / 72.77% | 0.0981 | 70.4G | done |

### Group `r38_w26_ws2g_canaryA_v4qa` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r38_w26_canaryA_v4qa_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.6m | 2975 | **66.84%** `swa_85` | 73.4% | **66.57%** | 66.84% / 50.09% / 74.19% / 71.18% / 70.56% | 0.0961 | 66.3G | done |

### Group `r39_w26_s2_448p_dist03_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r39_w26_s2_448p_compic2_lkp10_dist03_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 80.1m | 1459 | **68.94%** `swa_90` | 75.7% | **69.14%** | 68.94% / 54.37% / 76.72% / 73.37% / 72.28% | 0.0899 | 52.4G | done |

### Group `r39_w26_s2_448p_mose30_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r39_w26_s2_448p_compic2_lkp10_mose30_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.9m | 1483 | **71.16%** `power_s03` | 78.1% | **69.64%** | 71.16% / 53.83% / 77.26% / 73.38% / 72.59% | 0.0942 | 52.4G | done |

### Group `r39_w26_ws2g_canaryA2_fixedqa` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r39_w26_canaryA2_fixedqa_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 70.1m | 3022 | **66.31%** `raw` | 72.8% | **66.33%** | 66.31% / 50.04% / 73.92% / 70.80% / 70.60% | 0.0976 | 68.1G | done |

### Group `r3_arch_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r3_ha_interleaved` | `vid_ha_interleaved_st_128m` | `ripper_a` | 45.0m / 56.5m | 2237 | **41.51%** `power_s02` | 45.6% | **43.59%** | 41.51% / 31.31% / 51.97% / 46.37% / 46.80% | 0.1743 | 60.3G | done |
| `r3_hhha_heavy` | `vid_hhha_st_heavy_128m` | `foureyes_a` | 45.0m / 57.6m | 2150 | **41.30%** `raw` | 45.4% | **43.16%** | 41.30% / 30.85% / 52.15% / 44.68% / 46.80% | 0.1660 | 65.5G | done |
| `r3_vit5_ha_iso` | `vid_vit5_ha_3d_iso_128m` | `foureyes_b` | 45.0m / 55.3m | 2550 | **40.91%** `power_s03` | 44.9% | **45.24%** | 40.91% / 33.88% / 54.04% / 47.77% / 49.61% | 0.1737 | 49.4G | done |
| `r3_hhaa_wide` | `vid_hhaa_wide_shallow_128m` | `ripper_b` | 45.0m / 54.8m | 2329 | **40.77%** `power_s02` | 44.8% | **41.48%** | 40.77% / 29.84% / 48.82% / 43.45% / 44.50% | 0.1625 | 57.9G | done |

### Group `r3_lr_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r3_hhha_lr6e4_drop50_ws` | `vid_hhha_st_heavy_128m` | `work_a` | 45.0m / 56.1m | 2759 | **48.37%** `power_s02` | 53.1% | **50.02%** | 48.37% / 36.36% / 59.03% / 53.52% / 52.84% | 0.1374 | 65.5G | done |

### Group `r3_recipe_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r3_hhha_drop50_512feat_srv` | `vid_hhha_st_heavy_128m` | `cashew_a` | 45.0m / 59.0m | 2714 | **48.00%** `raw` | 52.7% | **47.66%** | 48.00% / 35.02% / 56.26% / 49.68% / 49.34% | 0.1452 | 65.5G | done |
| `r3_hhha_drop35_768feat_srv` | `vid_hhha_st_heavy_128m` | `acorn_a` | 45.0m / 59.2m | 2678 | **44.02%** `power_s02` | 48.3% | **46.27%** | 44.02% / 33.91% / 54.85% / 48.89% / 49.66% | 0.1503 | 65.3G | done |

### Group `r40_w26_s2_448p_mose35_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r40_w26_s2_448p_compic2_lkp10_mose35_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.9m | 1469 | **70.84%** `power_s015` | 77.8% | **69.39%** | 70.84% / 54.28% / 76.15% / 73.24% / 72.47% | 0.0828 | 52.4G | done |

### Group `r40_w26_server2g_ctrl_v3clean` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r40_w26_ctrl_v3clean_compic2_lr22e4_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.7m | 2560 | **68.22%** `power_s015` | 74.9% | **67.64%** | 68.22% / 51.82% / 75.24% / 71.74% / 71.17% | 0.1016 | 72.0G | done |

### Group `r40_w26_ws2g_ctrl_v3clean` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r40_w26_ctrl_v3clean_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 70.1m | 3024 | **66.68%** `raw` | 73.2% | **66.88%** | 66.68% / 50.97% / 74.58% / 71.31% / 70.87% | 0.1068 | 68.1G | done |

### Group `r41_w26_s2_448p_lkp05_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r41_w26_s2_448p_compic2_lkp05_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 80.0m | 1452 | **70.79%** `swa_90` | 77.7% | **69.58%** | 70.79% / 53.91% / 77.04% / 73.79% / 72.39% | 0.0857 | 52.4G | done |

### Group `r41_w26_s2_448p_mlr2e4_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r41_w26_s2_448p_compic2_lkp10_mose30_mlr2e4_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 80.0m | 1477 | **70.67%** `swa_90` | 77.6% | **69.55%** | 70.67% / 53.76% / 76.79% / 73.73% / 72.81% | 0.0908 | 52.4G | done |

### Group `r41_w26_ws2g_v4clean_base` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r41_w26_v4clean_base_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 70.0m | 3088 | **67.34%** `swa_85` | 74.0% | **67.06%** | 67.34% / 51.17% / 74.19% / 71.68% / 70.92% | 0.0888 | 67.3G | done |

### Group `r42_w26_s2_448p_lkp05_mose30_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r42_w26_s2_448p_compic2_lkp05_mose30_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.7m | 1462 | **70.77%** `power_s015` | 77.7% | **69.83%** | 70.77% / 54.76% / 76.68% / 73.97% / 72.98% | 0.0843 | 52.5G | done |
| `r42_w26_s2_448p_compic2_lkp05_mose30_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.7m | 1479 | **69.63%** `swa_90` | 76.5% | **69.41%** | 69.63% / 54.33% / 76.46% / 74.29% / 72.34% | 0.0891 | 52.5G | done |

### Group `r42_w26_ws2g_canaryB_pillara_full` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r42_w26_canaryB_pillara_full_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 70.0m | 3099 | **65.99%** `swa_85` | 72.5% | **66.57%** | 65.99% / 50.51% / 74.45% / 71.26% / 70.64% | 0.1042 | 67.6G | done |

### Group `r43_w27_s2_448p_lkp05_mose30_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r43_w27_s2_448p_compic2_lkp05_mose30_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 80.1m | 1507 | **71.27%** `swa_90` | 78.3% | **69.68%** | 71.27% / 54.19% / 76.26% / 73.88% / 72.82% | 0.0882 | 52.2G | done |

### Group `r43_w27_server2g_fs_lr22e4_cl1` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r43_w27_compic2_orthrope_lr22e4_cl1_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 78.1m | 2503 | **67.97%** `power_s03` | 74.6% | **67.73%** | 67.97% / 51.30% / 75.35% / 72.34% / 71.68% | 0.0968 | 69.8G | done |

### Group `r43_w27_track1_s2_448p_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r43_w27_s2_448p_3h_distill_compic2_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 234.4m | 11134 | **80.55%** `swa_90` | 88.5% | **77.34%** | 80.55% / 63.91% / 83.40% / 80.70% / 78.14% | 0.0563 | 51.9G | done |
| `r43_w27_s2_448p_3h_tnone_compic2_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 234.3m | 11509 | **79.54%** `swa_90` | 87.3% | **76.78%** | 79.24% / 64.85% / 82.20% / 79.93% / 77.67% | 0.0572 | 49.0G | done |

### Group `r43_w27_ws2g_v4clean_ctrl` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r43_w27_v4clean_ctrl_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3042 | **66.19%** `power_s03` | 72.7% | **66.62%** | 66.19% / 51.01% / 74.46% / 71.26% / 70.18% | 0.1103 | 66.0G | done |

### Group `r44_w27_s2_448p_emp04_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r44_w27_s2_448p_compic2_lkp05_mose30_emp04_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.7m | 1531 | **70.94%** `swa_90` | 77.9% | **69.67%** | 70.94% / 54.46% / 76.56% / 73.62% / 72.78% | 0.0885 | 52.2G | done |

### Group `r44_w27_server2g_fs_lr22e4_cl0` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r44_w27_compic2_orthrope_lr22e4_cl0_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.4m | 2632 | **67.92%** `raw` | 74.6% | **67.51%** | 67.92% / 50.24% / 75.27% / 72.53% / 71.58% | 0.0918 | 71.5G | done |

### Group `r44_w27_ws2g_canaryC_wave12` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r44_w27_canaryC_wave12_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.9m | 3031 | **66.42%** `raw` | 72.9% | **66.88%** | 66.42% / 51.01% / 74.66% / 71.59% / 70.69% | 0.1044 | 66.0G | done |

### Group `r45_w27_s2_448p_emp04_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r45_w27_s2_448p_compic2_lkp05_mose30_emp04_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.7m | 1525 | **69.84%** `swa_90` | 76.7% | **69.49%** | 69.84% / 54.39% / 76.91% / 73.93% / 72.37% | 0.0816 | 52.2G | done |

### Group `r45_w27_s2_448p_emp04_mlr25e4_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r45_w27_s2_448p_compic2_lkp05_mose30_emp04_mlr25e4_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 80.4m | 1406 | **70.28%** `raw` | 77.2% | **69.21%** | 70.28% / 53.38% / 76.41% / 73.59% / 72.39% | 0.0886 | 52.2G | done |

### Group `r45_w27_ws2g_canaryB_pillara_full` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r45_w27_canaryB_pillara_full_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.6m | 3020 | **66.23%** `raw` | 72.7% | **66.58%** | 66.24% / 50.05% / 74.24% / 71.73% / 70.62% | 0.1070 | 65.8G | done |

### Group `r46_w27_s2_448p_emp04_tnone_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r46_w27_s2_448p_compic2_lkp05_mose30_emp04_tnone_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.2m | 1564 | **70.30%** `swa_85` | 77.2% | **68.95%** | 70.30% / 52.84% / 76.47% / 72.79% / 72.35% | 0.0945 | 49.5G | done |

### Group `r46_w27_s2_448p_emp05_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r46_w27_s2_448p_compic2_lkp05_mose30_emp05_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 80.4m | 1484 | **69.90%** `swa_90` | 76.8% | **69.28%** | 69.90% / 54.13% / 76.76% / 73.41% / 72.19% | 0.0843 | 52.2G | done |

### Group `r46_w27_track1_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r46_w27_s2_448p_3h_puregt_from_distill_compic2_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 234.0m | 11684 | **80.81%** `power_s03` | 88.7% | **77.45%** | 80.00% / 65.16% / 83.43% / 80.63% / 78.03% | 0.0597 | 49.0G | done |
| `r46_w27_s2_448p_1h2_forkB_tnone_compic2_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 92.4m | 11479 | **79.22%** `swa_85` | 87.0% | **76.55%** | 79.05% / 64.31% / 82.07% / 79.79% / 77.50% | 0.0614 | 49.0G | done |

### Group `r46_w27_ws2g_canaryD0_v4qa_full` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r46_w27_canaryD0_v4qa_full_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3035 | **67.06%** `swa_90` | 73.6% | **66.99%** | 67.06% / 50.82% / 74.62% / 71.64% / 70.84% | 0.0988 | 66.0G | done |

### Group `r47_w27_s2_448p_emp04_T10_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r47_w27_s2_448p_compic2_lkp05_mose30_emp04_T10_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 80.1m | 1190 | **70.22%** `raw` | 77.1% | **68.74%** | 70.22% / 52.63% / 76.75% / 72.27% / 71.83% | 0.0916 | 64.4G | done |

### Group `r47_w27_s2_448p_emp04_kddrop25_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r47_w27_s2_448p_compic2_lkp05_mose30_emp04_kddrop25_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 80.0m | 1504 | **69.95%** `swa_90` | 76.8% | **69.18%** | 69.95% / 53.87% / 76.58% / 73.45% / 72.07% | 0.0829 | 52.2G | done |

### Group `r47_w27_ws2g_canaryD_v4mega` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r47_w27_canaryD_v4mega_qa_wave12_pc_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.5m | 3039 | **66.54%** `power_s03` | 73.1% | **66.47%** | 66.54% / 49.99% / 74.31% / 70.87% / 70.62% | 0.0969 | 66.0G | done |

### Group `r48_w27_track1_s3_512p_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r48_w27_s3_512p_1h5_puregt_from_soup_tnone_compic2_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 90.0m / 110.7m | 4408 | **79.95%** `raw` | 87.8% | **76.35%** | 79.30% / 63.81% / 82.00% / 79.43% / 77.23% | 0.0668 | 66.0G | done |

### Group `r49_w28_s2_448p_2ts_pin2_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r49_w28_s2_448p_compic2_2ts_pin2_lkp05_mose30_emp04_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 80.5m | 1552 | **69.82%** `swa_90` | 76.7% | **69.32%** | 69.82% / 54.12% / 77.18% / 73.37% / 72.10% | 0.0839 | 52.0G | done |

### Group `r49_w28_s2_448p_reentry_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r49_w28_s2_448p_compic2_reentry_lkp05_mose30_emp04_server2g` | `vid_vit5_s8_sprint_compic2_reentry_orthrope_128m` | `acorn_a` | 45.0m / 79.6m | 1500 | **70.31%** `swa_85` | 77.2% | **69.38%** | 70.31% / 54.69% / 76.38% / 72.80% / 72.72% | 0.0928 | 52.0G | done |

### Group `r49_w28_track1_p1p2_polish_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r49_w28_s2_448p_1h_puregt_p1p2_from_distill_soup_4g` | `vid_vit5_s8_sprint_compic2_reentry_orthrope_128m` | `ripper_4g` | 60.0m / 80.6m | 3960 | **80.68%** `raw` | 88.6% | **77.55%** | 80.71% / 65.07% / 83.38% / 80.37% / 78.22% | 0.0571 | 48.9G | done |
| `r49_w28_s2_448p_1h_puregt_p1p2_from_tnone_soup_4g` | `vid_vit5_s8_sprint_compic2_reentry_orthrope_128m` | `foureyes_4g` | 60.0m / 80.8m | 3840 | **79.08%** `swa_85` | 86.8% | **76.66%** | 79.08% / 64.26% / 82.08% / 80.06% / 77.79% | 0.0584 | 48.9G | done |

### Group `r49_w28_ws2g_canaryD2_v4mega_v2` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r49_w28_canaryD2_v4mega_v2_moseprot_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3089 | **68.33%** `power_s03` | 75.0% | **67.11%** | 68.33% / 51.22% / 74.63% / 70.97% / 70.43% | 0.0932 | 65.8G | done |

### Group `r4_arch_lr6e4_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r4_hhaa2d1d_lr6e4` | `vid_hhaa_2d1d_pyr_128m` | `ripper_a` | 45.0m / 57.1m | 2034 | **47.44%** `power_s015` | 52.1% | **46.84%** | 47.44% / 33.30% / 56.03% / 48.24% / 49.17% | 0.1305 | 60.1G | done |
| `r4_vit5_lr6e4` | `vid_vit5_ha_3d_iso_128m` | `foureyes_b` | 45.0m / 56.4m | 2550 | **40.42%** `power_s03` | 44.4% | **43.67%** | 40.42% / 32.57% / 51.84% / 45.55% / 47.95% | 0.1876 | 49.9G | done |
| `r4_hhha_lr6e4` | `vid_hhha_st_heavy_128m` | `foureyes_a` | 45.0m / 59.0m | 2150 | **40.41%** `raw` | 44.4% | **42.65%** | 40.41% / 31.19% / 50.92% / 44.54% / 46.21% | 0.1739 | 66.0G | done |
| `r4_ha_inter_lr6e4` | `vid_ha_interleaved_st_128m` | `ripper_b` | 45.0m / 57.6m | 2281 | **39.37%** `raw` | 43.2% | **40.46%** | 39.37% / 30.29% / 46.63% / 41.74% / 44.26% | 0.1847 | 60.8G | done |

### Group `r4_recipe_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r4_hhha_512_stop65_srv` | `vid_hhha_st_heavy_128m` | `cashew_a` | 45.0m / 60.6m | 2662 | **50.52%** `raw` | 55.5% | **50.58%** | 50.52% / 37.77% / 59.30% / 52.70% / 52.60% | 0.1338 | 66.0G | done |
| `r4_hhha_384x640_stop50_srv` | `vid_hhha_st_heavy_128m` | `acorn_a` | 45.0m / 60.6m | 2717 | **50.38%** `power_s015` | 55.3% | **51.42%** | 50.38% / 37.04% / 60.12% / 55.45% / 54.11% | 0.1341 | 66.0G | done |

### Group `r4_vit5_tune_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r4_vit5_384x640_lr5e4_ws` | `vid_vit5_ha_3d_iso_128m` | `work_a` | 45.0m / 54.9m | 3101 | **48.38%** `power_s05` | 53.1% | **50.08%** | 48.38% / 35.55% / 58.68% / 53.89% / 53.90% | 0.1540 | 49.9G | done |

### Group `r50_w28_s2_448p_occpw15_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r50_w28_s2_448p_compic2_occpw15_lkp05_mose30_emp04_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.5m | 1556 | **71.56%** `swa_85` | 78.6% | **69.62%** | 71.56% / 54.00% / 76.45% / 73.55% / 72.55% | 0.0815 | 52.0G | done |

### Group `r50_w28_s2_448p_reentry_occpw15_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r50_w28_s2_448p_compic2_reentry_occpw15_lkp05_mose30_emp04_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_reentry_orthrope_128m` | `cashew_a` | 45.0m / 79.5m | 1494 | **68.27%** `swa_85` | 75.0% | **68.93%** | 68.27% / 53.84% / 77.52% / 73.08% / 71.92% | 0.0966 | 52.2G | done |

### Group `r50_w28_scale12h_v4mega_v2_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r50_w28_scale12h_v4mega_v2_distill_compic2_orthrope_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 720.0m / 890.6m | 37078 | **80.91%** `swa_85` | 88.8% | **77.54%** | 80.89% / 65.38% / 83.01% / 80.44% / 77.99% | 0.0563 | 69.9G | done |
| `r50_w28_scale12h_v4mega_v2_tnone_compic2_orthrope_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 720.0m / 892.3m | 38910 | **78.66%** `power_s03` | 86.4% | **76.15%** | 78.45% / 64.35% / 81.37% / 79.46% / 77.13% | 0.0670 | 66.1G | done |

### Group `r50_w28_ws2g_canaryE_v5_savpw_fred` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r50_w28_canaryE_v4mega_v2_savpw_fred_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.5m | 3081 | **65.92%** `power_s03` | 72.4% | **66.37%** | 65.92% / 50.01% / 74.13% / 71.38% / 70.41% | 0.1007 | 65.8G | done |

### Group `r51_w28_s2_448p_v4mega_v2_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r51_w28_s2_448p_v4mega_v2_compic2_lkp05_moseprot_emp04_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.4m | 1548 | **68.95%** `raw` | 75.7% | **68.96%** | 68.95% / 53.44% / 77.15% / 73.25% / 72.02% | 0.0939 | 52.0G | done |

### Group `r51_w28_s2_448p_v4mega_v2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r51_w28_s2_448p_v4mega_v2_compic2_lkp05_moseprot_emp04_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.5m | 1551 | **70.21%** `swa_90` | 77.1% | **69.15%** | 70.21% / 53.57% / 76.68% / 73.04% / 72.27% | 0.0904 | 52.0G | done |

### Group `r51_w28_ws2g_canaryE1_v5_savpw_only` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r51_w28_canaryE1_v4mega_v2_savpw_only_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.4m | 3079 | **68.30%** `power_s015` | 75.0% | **66.61%** | 68.30% / 50.07% / 74.30% / 70.44% / 69.95% | 0.0899 | 65.8G | done |

### Group `r51_w28_ws2g_canaryF_v5_wave3a` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r51_w28_canaryF_v4mega_v2_wave3a_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.5m | 3106 | **67.48%** `raw` | 74.1% | **67.12%** | 67.49% / 51.78% / 74.48% / 71.07% / 70.81% | 0.0985 | 65.8G | done |

### Group `r52_w28_ws2g_canaryF2_v5_wave3full` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r52_w28_canaryF2_v4mega_v2_wave3full_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.6m | 3091 | **66.05%** `raw` | 72.5% | **65.94%** | 66.04% / 49.09% / 73.79% / 70.69% / 70.06% | 0.1044 | 65.5G | done |

### Group `r52_w29_s2_448p_p1_loss_calib_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r52_w29_s2_448p_compic2_p1_ddpsync_tau2_ohemvis_iou05_gn05_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.7m | 1539 | **71.87%** `swa_90` | 78.9% | **70.02%** | 71.87% / 55.15% / 76.69% / 73.85% / 72.54% | 0.0794 | 52.0G | done |

### Group `r52_w29_s2_448p_p2_reentry_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r52_w29_s2_448p_compic2_p2_reentry_aux005_lrx5_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_reentry_orthrope_128m` | `cashew_a` | 45.0m / 80.3m | 1435 | **68.77%** `swa_85` | 75.5% | **69.03%** | 68.77% / 54.28% / 77.05% / 72.95% / 72.09% | 0.1008 | 52.0G | done |

### Group `r53_w29_s2_448p_p1_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r53_w29_s2_448p_compic2_p1_ddpsync_tau2_ohemvis_iou05_gn05_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.8m | 1502 | **70.23%** `power_s02` | 77.1% | **69.49%** | 70.23% / 54.28% / 76.90% / 73.61% / 72.41% | 0.0827 | 52.0G | done |

### Group `r53_w29_s2_448p_p1_dicevis_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r53_w29_s2_448p_compic2_p1_dicevis_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.6m | 1508 | **71.21%** `swa_90` | 78.2% | **70.42%** | 71.21% / 55.48% / 77.31% / 74.94% / 73.18% | 0.0805 | 52.0G | done |

### Group `r53_w29_ws2g_s1_384p_v4mega_v2_p1` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r53_w29_s1_384p_v4mega_v2_p1_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3084 | **68.07%** `power_s03` | 74.8% | **67.28%** | 68.07% / 51.37% / 74.17% / 72.03% / 70.77% | 0.0867 | 65.8G | done |

### Group `r54_w29_s2_448p_p1_dicevis_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r54_w29_s2_448p_compic2_p1_dicevis_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.9m | 1534 | **69.76%** `swa_90` | 76.6% | **69.73%** | 69.76% / 54.36% / 77.39% / 74.33% / 72.80% | 0.0805 | 52.0G | done |

### Group `r54_w29_s2_448p_p1_dicevis_p3_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r54_w29_s2_448p_compic2_p1_dicevis_p3_bndft_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 80.0m | 1468 | **71.33%** `power_s02` | 78.3% | **70.33%** | 71.33% / 55.19% / 77.44% / 74.73% / 72.96% | 0.0766 | 52.0G | done |

### Group `r54_w29_ws2g_s1_384p_v4mega_v2_p1_dicevis` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r54_w29_s1_384p_v4mega_v2_p1_dicevis_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.5m | 3091 | **68.63%** `swa_90` | 75.4% | **68.53%** | 68.63% / 53.44% / 75.16% / 73.34% / 72.06% | 0.0888 | 65.8G | done |

### Group `r55_w29_s2_448p_emp_bracket_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r55_w29_s2_448p_compic2_p1_dicevis_emp030_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.7m | 1468 | **71.78%** `power_s03` | 78.8% | **70.35%** | 71.78% / 54.99% / 77.04% / 74.83% / 73.08% | 0.0775 | 52.0G | done |
| `r55_w29_s2_448p_compic2_p1_dicevis_emp050_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.8m | 1493 | **71.30%** `power_s015` | 78.3% | **70.37%** | 71.30% / 55.50% / 77.28% / 74.73% / 73.05% | 0.0778 | 52.0G | done |

### Group `r55_w29_ws2g_canaryF2v2_v5_wave3full_p1p4_dicevis` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r55_w29_canaryF2v2_v4mega_v2_wave3full_p1p4_dicevis_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.6m | 3092 | **68.78%** `power_s015` | 75.5% | **68.16%** | 68.78% / 52.36% / 74.99% / 73.09% / 71.59% | 0.0782 | 65.5G | done |

### Group `r56_w29_s2_448p_occiou_bracket_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r56_w29_s2_448p_compic2_p1_dicevis_occiou000_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 80.2m | 1479 | **71.51%** `power_s015` | 78.5% | **70.32%** | 71.51% / 55.00% / 77.00% / 75.02% / 73.08% | 0.0821 | 52.0G | done |
| `r56_w29_s2_448p_compic2_p1_dicevis_occiou025_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.9m | 1532 | **70.90%** `swa_90` | 77.9% | **70.24%** | 70.90% / 55.32% / 77.04% / 74.82% / 73.10% | 0.0820 | 52.0G | done |

### Group `r56_w29_ws2g_canaryF3_v5_w3full_capped5pct_p1p4_dicevis` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r56_w29_canaryF3_v4mega_v2_w3full_capped5pct_p1p4_dicevis_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3074 | **68.16%** `raw` | 74.9% | **68.29%** | 68.16% / 52.97% / 75.72% / 73.06% / 71.51% | 0.0871 | 65.8G | done |

### Group `r57_w29_s2_448p_occiou075_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r57_w29_s2_448p_compic2_p1_dicevis_occiou075_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.6m | 1555 | **71.00%** `raw` | 78.0% | **70.17%** | 71.00% / 54.73% / 77.27% / 74.67% / 73.16% | 0.0884 | 52.0G | done |

### Group `r57_w29_s2_448p_tau45_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r57_w29_s2_448p_compic2_p1_dicevis_tau45_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.8m | 1459 | **71.95%** `raw` | 79.0% | **70.48%** | 71.95% / 55.04% / 77.43% / 74.81% / 73.15% | 0.0737 | 52.0G | done |

### Group `r57_w29_ws2g_s1_384p_v4mega_v2_p1_dicevis_emp040` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r57_w29_s1_384p_v4mega_v2_p1_dicevis_emp040_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.5m | 3085 | **69.13%** `swa_90` | 75.9% | **68.31%** | 69.13% / 52.47% / 75.55% / 72.97% / 71.41% | 0.0865 | 65.8G | done |

### Group `r58_w29_s2_448p_tau325_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r58_w29_s2_448p_compic2_p1_dicevis_tau325_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.5m | 1513 | **70.78%** `power_s03` | 77.7% | **70.17%** | 70.78% / 54.96% / 77.13% / 74.88% / 73.10% | 0.0839 | 52.0G | done |

### Group `r58_w29_s2_448p_tau45_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r58_w29_s2_448p_compic2_p1_dicevis_tau45_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.8m | 1519 | **70.48%** `swa_90` | 77.4% | **69.89%** | 70.48% / 54.55% / 77.38% / 74.45% / 72.61% | 0.0781 | 52.0G | done |

### Group `r58_w29_ws2g_s1_384p_v4mega_v2_p1_dicevis_emp020` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r58_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3064 | **69.60%** `power_s03` | 76.4% | **68.78%** | 69.60% / 53.55% / 75.87% / 73.18% / 71.71% | 0.0769 | 65.8G | done |

### Group `r59_w29_track1_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r59_w29_s2_448p_3h_puregt_p1_dicevis_tau45_from_r50distill_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 233.8m | 11891 | **82.06%** `power_s02` | 90.1% | **78.10%** | 81.48% / 66.22% / 83.29% / 81.15% / 78.37% | 0.0477 | 48.9G | done |
| `r59_w29_s2_448p_3h_tnone_p1_dicevis_tau45_from_r50zt_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 234.0m | 11631 | **79.86%** `swa_85` | 87.7% | **76.76%** | 79.60% / 64.68% / 82.05% / 80.07% / 77.39% | 0.0578 | 48.9G | done |

### Group `r59_w29_ws2g_s1_384p_v4mega_v2_p1_dicevis_emp010` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r59_w29_s1_384p_v4mega_v2_p1_dicevis_emp010_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3080 | **69.06%** `power_s015` | 75.8% | **68.28%** | 69.06% / 52.81% / 75.49% / 72.72% / 71.32% | 0.0901 | 65.8G | done |

### Group `r5_champ_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r5_champ_hhha_4g` | `vid_hhha_st_heavy_128m` | `foureyes_4g` | 75.0m / 85.2m | 3499 | **57.90%** `power_s02` | 63.6% | **58.69%** | 57.90% / 45.49% / 66.39% / 61.24% / 62.44% | 0.1200 | 65.8G | done |
| `r5_champ_vit5_4g` | `vid_vit5_ha_3d_iso_128m` | `ripper_4g` | 75.0m / 83.4m | 4011 | **57.31%** `raw` | 62.9% | **58.54%** | 57.31% / 44.38% / 66.07% / 62.03% / 62.92% | 0.1264 | 49.9G | done |

### Group `r5_stop_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r5_hhha_ult_stop80_ws` | `vid_hhha_st_heavy_128m` | `work_a` | 45.0m / 57.2m | 2642 | **48.88%** `power_s05` | 53.7% | **49.20%** | 48.88% / 35.50% / 57.85% / 52.79% / 50.99% | 0.1326 | 66.0G | done |

### Group `r5_ult_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r5_hhha_ult_srv` | `vid_hhha_st_heavy_128m` | `acorn_a` | 45.0m / 60.6m | 2669 | **51.35%** `raw` | 56.4% | **50.87%** | 51.35% / 36.79% / 59.88% / 53.59% / 52.77% | 0.1396 | 66.0G | done |
| `r5_vit5_ult_srv` | `vid_vit5_ha_3d_iso_128m` | `cashew_a` | 45.0m / 57.6m | 3103 | **48.76%** `power_s03` | 53.5% | **50.36%** | 48.76% / 35.75% / 58.68% / 54.41% / 54.22% | 0.1469 | 49.9G | done |

### Group `r60_w29_ws2g_canaryG_v5mega_emp020` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r60_w29_canaryG_v5mega_p1p4_dicevis_emp020_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.6m | 3077 | **69.12%** `raw` | 75.9% | **68.34%** | 69.12% / 52.72% / 74.93% / 73.32% / 71.64% | 0.0799 | 65.8G | done |

### Group `r60_w30_s2_448p_vfl080_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r60_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.6m | 1505 | **70.46%** `power_s03` | 77.4% | **69.84%** | 70.46% / 54.23% / 77.37% / 74.52% / 72.63% | 0.0788 | 52.0G | done |

### Group `r60_w30_s2_448p_vfl080_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r60_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 80.0m | 1503 | **71.41%** `power_s03` | 78.4% | **70.20%** | 71.41% / 54.62% / 76.98% / 74.94% / 73.07% | 0.0763 | 52.0G | done |

### Group `r61_w30_s2_448p_tau60_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r61_w30_s2_448p_compic2_p1_dicevis_tau60_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.5m | 1549 | **69.80%** `swa_90` | 76.6% | **69.74%** | 69.80% / 54.27% / 77.60% / 74.31% / 72.73% | 0.0841 | 52.0G | done |

### Group `r61_w30_s2_448p_vfl080_occw005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r61_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_occw005_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.5m | 1551 | **71.37%** `swa_85` | 78.4% | **70.15%** | 71.37% / 54.54% / 77.00% / 74.78% / 73.08% | 0.0836 | 52.0G | done |

### Group `r61_w30_ws2g_s1_384p_rgbm11` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r61_w30_s1_384p_v4mega_v2_p1_dicevis_emp020_rgbm11_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3081 | **68.90%** `power_s015` | 75.7% | **68.54%** | 68.90% / 53.11% / 75.36% / 73.55% / 71.81% | 0.0835 | 65.8G | done |

### Group `r62_w29_s2_448p_emp030_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r62_w29_s2_448p_compic2_p1_dicevis_tau45_emp030_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.7m | 1489 | **70.71%** `power_s02` | 77.6% | **70.29%** | 70.71% / 55.15% / 77.58% / 74.92% / 73.12% | 0.0821 | 52.0G | done |

### Group `r62_w29_s2_448p_gneg00_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r62_w29_s2_448p_compic2_p1_dicevis_tau45_gneg00_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.9m | 1501 | **70.20%** `power_s02` | 77.1% | **69.86%** | 70.20% / 54.71% / 77.39% / 74.42% / 72.58% | 0.0788 | 52.0G | done |

### Group `r62_w29_track1_forkB_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r62_w29_s2_448p_1h5_forkB_p1_dicevis_tau45_from_r59distill_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 110.4m | 11873 | **81.86%** `swa_85` | 89.9% | **78.15%** | 81.57% / 66.31% / 83.47% / 81.15% / 78.27% | 0.0559 | 48.8G | done |

### Group `r62_w29_ws2g_s1_384p_tau45` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r62_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3090 | **69.50%** `raw` | 76.3% | **68.86%** | 69.50% / 53.55% / 75.48% / 73.68% / 72.10% | 0.0852 | 65.8G | done |

### Group `r63_w29_s2_448p_mlr4e4_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r63_w29_s2_448p_compic2_p1_dicevis_tau45_mlr4e4_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.6m | 1459 | **71.74%** `raw` | 78.8% | **70.34%** | 71.74% / 54.56% / 77.46% / 74.83% / 73.11% | 0.0768 | 52.0G | done |

### Group `r63_w29_s2_448p_mose35_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r63_w29_s2_448p_compic2_p1_dicevis_tau45_mose35_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.5m | 1556 | **69.76%** `raw` | 76.6% | **69.53%** | 69.76% / 53.86% / 77.26% / 74.10% / 72.66% | 0.0909 | 52.2G | done |

### Group `r63_w29_track1_zt_2h_s4201_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r63_w29_s2_448p_2h_tnone_p1_dicevis_tau45_s4201_from_r50zt_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 120.0m / 147.4m | 7754 | **79.04%** `swa_90` | 86.8% | **76.60%** | 79.04% / 65.05% / 81.83% / 79.99% / 77.11% | 0.0618 | 48.8G | done |

### Group `r63_w29_ws2g_s1_384p_p05void` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r63_w29_s1_384p_v4mega_v2_p05void_p1p4_dicevis_emp020_tau45_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.6m | 3082 | **67.86%** `raw` | 74.5% | **67.58%** | 67.86% / 51.15% / 75.17% / 72.40% / 71.31% | 0.0855 | 65.8G | done |

### Group `r64_w29_s2_448p_maxobj5_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r64_w29_s2_448p_compic2_p1_dicevis_tau45_maxobj5_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.3m | 1463 | **70.94%** `power_s03` | 77.9% | **70.02%** | 70.95% / 54.44% / 77.16% / 74.35% / 73.21% | 0.0838 | 65.5G | done |

### Group `r64_w29_s2_448p_tcd15_vdeg10_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r64_w29_s2_448p_compic2_p1_dicevis_tau45_tcd15_vdeg10_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.6m | 1547 | **69.84%** `swa_90` | 76.7% | **69.75%** | 69.84% / 54.25% / 77.62% / 74.34% / 72.70% | 0.0851 | 52.2G | done |

### Group `r64_w29_track1_s2_448p_distill_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r64_w29_s2_448p_3h_distill_p1_dicevis_tau45_s1337_from_r50distill_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 233.9m | 11324 | **82.14%** `power_s02` | 90.2% | **78.20%** | 82.14% / 65.73% / 83.28% / 81.40% / 78.48% | 0.0519 | 51.9G | done |

### Group `r64_w29_ws2g_s1_384p_wsdlin` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r64_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_wsdlin_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3085 | **68.31%** `swa_90` | 75.0% | **68.38%** | 68.31% / 53.06% / 75.74% / 73.03% / 71.77% | 0.0885 | 65.8G | done |

### Group `r65_w31_s2_448p_normuon95_wdlin_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r65_w31_s2_448p_compic2_p1_dicevis_tau45_normuon95_wdlin_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 80.1m | 1481 | **69.94%** `raw` | 76.8% | **69.71%** | 69.94% / 54.43% / 77.40% / 74.21% / 72.57% | 0.0835 | 52.0G | done |

### Group `r65_w31_s2_448p_qmk2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r65_w31_s2_448p_compic2_qmk2_p1_dicevis_tau45_server2g` | `vid_vit5_s8_sprint_compic2_qmk2_orthrope_128m` | `acorn_a` | 45.0m / 80.0m | 1410 | **69.86%** `swa_85` | 76.7% | **69.22%** | 69.86% / 53.02% / 77.10% / 73.35% / 72.77% | 0.0970 | 52.7G | done |

### Group `r65_w31_ws2g_s1_384p_p1` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r65_w31_s1_384p_v4mega_v2_p1_sensvis_objptr_gpeak_reapp20_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3076 | **68.80%** `raw` | 75.5% | **67.44%** | 68.80% / 49.46% / 75.25% / 72.70% / 71.00% | 0.0884 | 65.9G | done |

### Group `r66_w29_s2_448p_gclip5_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r66_w29_s2_448p_compic2_p1_dicevis_tau45_gclip5_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.4m | 1559 | **69.81%** `swa_90` | 76.7% | **69.34%** | 69.82% / 53.39% / 77.15% / 74.03% / 72.33% | 0.0816 | 52.0G | done |

### Group `r66_w29_scale12h_v4mega_v2_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r66_w29_scale12h_v4mega_v2_tnone_p1_dicevis_emp020_tau45_compic2_orthrope_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 720.0m / 893.1m | 38689 | **80.35%** `swa_85` | 88.2% | **77.72%** | 80.19% / 66.13% / 82.45% / 81.68% / 78.14% | 0.0474 | 66.1G | done |

### Group `r66_w29_ws2g_canaryG2_v5mega_nop05halo_tau45` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r66_w29_canaryG2_v5mega_nop05halo_p1p4_dicevis_emp020_tau45_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 70.6m | 2914 | **68.42%** `raw` | 75.1% | **68.02%** | 68.42% / 51.97% / 75.24% / 73.05% / 71.42% | 0.0812 | 65.8G | done |

### Group `r66_w31_s2_448p_safe_p1_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r66_w31_s2_448p_compic2_p1_dicevis_tau45_gpeak_ptrstr2_ptrlr3_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.5m | 1546 | **70.91%** `power_s015` | 77.9% | **69.70%** | 70.91% / 53.53% / 77.17% / 73.85% / 73.04% | 0.0899 | 52.0G | done |

### Group `r67_w32_ws2g_s1_384p_objxfix` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r67_w32_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_objxfix_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3082 | **69.78%** `power_s02` | 76.6% | **68.57%** | 69.78% / 53.38% / 75.12% / 73.05% / 71.52% | 0.0842 | 66.0G | done |

### Group `r68_w29_s2_448p_tstop25_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r68_w29_s2_448p_compic2_p1_dicevis_tau45_tstop25_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.8m | 1534 | **72.03%** `swa_90` | 79.1% | **70.41%** | 72.03% / 55.07% / 77.16% / 74.69% / 73.10% | 0.0776 | 52.0G | done |

### Group `r68_w29_s2_512p_cleanbase_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r68_w29_s2_512p_compic2_p1_dicevis_tau45_cleanbase_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.4m | 1280 | **70.02%** `raw` | 76.9% | **69.11%** | 70.02% / 53.34% / 76.51% / 73.35% / 72.32% | 0.0810 | 70.0G | done |

### Group `r68_w29_scale12h_v4mega_v2_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r68_w29_scale12h_v4mega_v2_distill_p1_dicevis_emp020_tau45_compic2_orthrope_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 720.0m / 890.7m | 37009 | **82.39%** `power_s02` | 90.5% | **78.85%** | 81.89% / 67.73% / 83.61% / 82.53% / 78.46% | 0.0464 | 69.9G | done |

### Group `r68_w29_ws2g_canaryH_v4plus_w4t1_pchard` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r68_w29_canaryH_v4plus_w4t1_pchard_p1p4_dicevis_emp020_tau45_compic2_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.4m | 3075 | **68.63%** `power_s03` | 75.4% | **68.26%** | 68.63% / 52.18% / 75.06% / 73.43% / 72.01% | 0.0801 | 65.5G | done |

### Group `r69_w33_p1a_hhaa4_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r69_w33_p1a_hhaa4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `vid_vit5_s8_sprint_hhaa4_compic2_orthrope_128m` | `work_a` | 45.0m / 69.3m | 2984 | **66.92%** `power_s02` | 73.5% | **67.59%** | 66.92% / 51.98% / 75.40% / 72.53% / 71.13% | 0.0826 | 67.3G | done |

### Group `r69_w33_p1b_s2detail_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r69_w33_p1b_s2detail_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.3m | 2565 | **67.77%** `raw` | 74.4% | **67.27%** | 67.77% / 49.50% / 74.98% / 72.84% / 71.26% | 0.0880 | 73.4G | done |

### Group `r69_w33_p2_seqcarry_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r69_w33_p2_seqcarry8p8_t2ts_drop10_s2_448p_compic2_p1_dicevis_tau45_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 80.4m | 1461 | **71.21%** `swa_85` | 78.2% | **69.59%** | 71.21% / 53.56% / 77.01% / 73.53% / 72.64% | 0.0796 | 55.0G | done |

### Group `r6_arch_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r6_vit5_hhha_iso` | `vid_vit5_hhha_3d_iso_128m` | `foureyes_b` | 45.0m / 57.4m | 2618 | **48.65%** `power_s015` | 53.4% | **49.45%** | 48.65% / 36.28% / 57.70% / 51.86% / 52.74% | 0.1505 | 53.0G | done |
| `r6_vit5_convstem_hhha` | `vid_vit5_convstem_hhha_128m` | `ripper_a` | 45.0m / 57.7m | 2394 | **45.85%** `raw` | 50.3% | **44.49%** | 45.85% / 32.28% / 51.73% / 45.12% / 47.47% | 0.1666 | 59.1G | done |
| `r6_base_hhha` | `vid_hhha_st_heavy_128m` | `foureyes_a` | 45.0m / 58.9m | 2129 | **45.65%** `raw` | 50.1% | **46.37%** | 45.65% / 33.79% / 54.68% / 48.66% / 49.07% | 0.1497 | 66.0G | done |
| `r6_vit5_resformer_hhha` | `vid_vit5_resformer_hhha_128m` | `ripper_b` | 45.0m / 58.1m | 2364 | **44.06%** `power_s05` | 48.4% | **44.46%** | 44.06% / 32.69% / 52.14% / 45.72% / 47.71% | 0.1645 | 63.6G | done |

### Group `r6_memkd_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r6_3stage_memkd_occ_ws` | `vid_hhha_st_heavy_128m` | `work_a` | 45.0m / 57.5m | 2671 | **46.94%** `raw` | 51.6% | **47.46%** | 46.94% / 34.74% / 56.29% / 49.01% / 50.32% | 0.1657 | 67.3G | done |

### Group `r6_recipe_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r6_muon_wsd_srv` | `vid_hhha_st_heavy_128m` | `acorn_a` | 45.0m / 62.4m | 2628 | **58.57%** `raw` | 64.3% | **57.33%** | 58.57% / 41.72% / 65.55% / 60.23% / 60.61% | 0.1158 | 66.0G | done |
| `r6_dual_dinov2_srv` | `vid_hhha_st_heavy_128m` | `cashew_a` | 45.0m / 60.8m | 2541 | **49.42%** `power_s015` | 54.3% | **49.51%** | 49.42% / 36.13% / 58.88% / 51.56% / 51.57% | 0.1417 | 67.0G | done |

### Group `r70_w29_born_again_selfkd_s1_zt` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r70_w29_s1_384p_v4mega_v2_skd_zt3fam_w050_t20_tstop50_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.6m | 2540 | **67.95%** `raw` | 74.6% | **67.54%** | 67.95% / 51.34% / 74.65% / 72.59% / 71.13% | 0.0875 | 66.3G | done |

### Group `r70_w29_born_again_selfkd_s2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r70_w29_s2_448p_skd_dist4fam_w050_t20_tstop50_tnone_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 78.2m | 1331 | **71.21%** `power_s02` | 78.2% | **69.89%** | 71.21% / 53.47% / 77.44% / 74.23% / 73.10% | 0.0849 | 49.8G | done |
| `r70_w29_s2_448p_skd_dist4fam_ttahflip_w050_t20_tstop50_tnone_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 78.3m | 1247 | **70.46%** `raw` | 77.4% | **69.51%** | 70.46% / 53.48% / 76.96% / 73.75% / 72.91% | 0.0870 | 49.9G | done |

### Group `r71_w34_s1_384p_2x2_factorial` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r71_w34_p1p2_gaga4_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `vid_vit5_s8_sprint_gaga4_compic2_orthrope_128m` | `acorn_a` | 45.0m / 78.8m | 2810 | **68.25%** `raw` | 75.0% | **67.80%** | 68.25% / 50.98% / 75.50% / 72.71% / 71.54% | 0.0864 | 63.9G | done |
| `r71_w34_p2_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 78.2m | 2726 | **67.92%** `raw` | 74.6% | **67.78%** | 67.92% / 51.38% / 75.39% / 72.92% / 71.30% | 0.0846 | 65.5G | done |

### Group `r71_w34_s1_384p_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r71_w34_p1_gaga4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `vid_vit5_s8_sprint_gaga4_compic2_orthrope_128m` | `work_a` | 45.0m / 69.3m | 3177 | **69.49%** `raw` | 76.3% | **68.48%** | 69.49% / 52.23% / 75.12% / 73.67% / 71.89% | 0.0841 | 63.7G | done |

### Group `r72_w34_deconfound_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r72_w29_ctrl_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 76.9m | 2728 | **68.44%** `raw` | 75.2% | **67.54%** | 68.44% / 51.10% / 74.64% / 72.47% / 71.05% | 0.0797 | 65.8G | done |
| `r72_w34_p3p2_gaga4_s8hg_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `vid_vit5_s8_sprint_gaga4_s8hg_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.3m | 2834 | **67.98%** `raw` | 74.6% | **67.58%** | 67.98% / 51.57% / 75.06% / 72.43% / 70.85% | 0.0779 | 63.0G | done |

### Group `r72_w34_deconfound_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r72_w34_p2_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 70.4m | 3092 | **67.38%** `raw` | 74.0% | **67.87%** | 67.38% / 52.00% / 75.29% / 73.37% / 71.30% | 0.0897 | 65.5G | done |

### Group `r73_w35_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r73_w35_p1_worep_chroncd30_s2_448p_compic2_p1_dicevis_tau45_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.5m | 1546 | **70.56%** `raw` | 77.5% | **69.79%** | 70.56% / 53.75% / 77.26% / 74.15% / 73.23% | 0.0915 | 52.0G | done |
| `r73_w35_p2_lwspread30_s2_448p_compic2_p1_dicevis_tau45_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.9m | 1530 | **70.03%** `swa_85` | 76.9% | **69.68%** | 69.72% / 54.60% / 77.15% / 74.09% / 72.82% | 0.0906 | 52.0G | done |

### Group `r73_w35_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r73_w35_p1p2_worep_chroncd30_lwspread30_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 71.6m | 3022 | **68.29%** `raw` | 75.0% | **68.38%** | 68.29% / 53.67% / 75.36% / 73.30% / 71.27% | 0.0799 | 65.8G | done |

### Group `r74_w35_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r74_w29_costaper30_60_s2_448p_compic2_p1_dicevis_tau45_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.7m | 1513 | **71.62%** `power_s02` | 78.6% | **70.27%** | 71.62% / 54.73% / 77.10% / 74.68% / 73.22% | 0.0821 | 52.0G | done |
| `r74_w35_worep_only_s2_448p_compic2_p1_dicevis_tau45_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 45.0m / 79.6m | 1465 | **71.14%** `swa_90` | 78.1% | **69.92%** | 71.14% / 53.96% / 77.16% / 74.13% / 73.19% | 0.0863 | 52.0G | done |

### Group `r74_w35_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r74_w35_worep_only_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 73.4m | 2797 | **68.11%** `swa_90` | 74.8% | **67.87%** | 68.11% / 51.90% / 75.29% / 72.89% / 71.14% | 0.0848 | 65.8G | done |

### Group `r75_w29_acorn_forkC_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r75_w29_s2_448p_3h_tnone_v4mega_v2_p1_dicevis_tau45_s1337_from_r66zt_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 280.8m | 6394 | **80.68%** `raw` | 88.6% | **77.89%** | 80.59% / 65.88% / 83.02% / 81.73% / 78.24% | 0.0495 | 49.3G | done |

### Group `r75_w29_cashew_emp020_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r75_w29_s2_448p_45m_tnone_p1_dicevis_emp020_tau45_s777_from_r66zt_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 79.0m | 1545 | **80.19%** `swa_85` | 88.1% | **77.55%** | 80.09% / 65.83% / 82.58% / 81.30% / 77.96% | 0.0486 | 49.1G | done |

### Group `r75_w29_foureyes_s2_448p_zt_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r75_w29_s2_448p_3h_tnone_p1_dicevis_tau45_from_r66zt_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 234.0m | 11283 | **80.95%** `swa_85` | 88.9% | **77.98%** | 80.90% / 66.50% / 82.87% / 81.48% / 78.12% | 0.0483 | 48.9G | done |

### Group `r75_w29_work_forkB_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r75_w29_s2_448p_3h_tnone_p1_dicevis_tau45_s4201_from_r66zt_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 261.2m | 7008 | **81.06%** `power_s02` | 89.0% | **77.58%** | 79.92% / 65.31% / 82.84% / 81.61% / 78.19% | 0.0499 | 49.5G | done |

### Group `r76_w29_acorn_forkD_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r76_w29_s2_448p_3h_puregt_v4mega_v2_p1_dicevis_tau45_s777_from_r68distill_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 280.0m | 6340 | **83.19%** `power_s02` | 91.3% | **79.04%** | 81.94% / 68.55% / 83.80% / 82.19% / 78.72% | 0.0466 | 49.3G | done |

### Group `r76_w29_cashew_s2_448p_distill_3h_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r76_w29_s2_448p_3h_distill_p1_dicevis_tau45_s1337_from_r68distill_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 281.1m | 6207 | **82.85%** `power_s02` | 91.0% | **79.53%** | 82.85% / 69.39% / 84.15% / 82.24% / 79.01% | 0.0443 | 52.2G | done |

### Group `r76_w29_foureyes_s2_448p_distill_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r76_w29_s2_448p_3h_distill_p1_dicevis_tau45_s4201_from_r68distill_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 235.4m | 10864 | **83.03%** `swa_85` | 91.2% | **79.85%** | 82.83% / 70.10% / 84.31% / 82.81% / 79.21% | 0.0449 | 51.6G | done |

### Group `r76_w29_ripper_s2_448p_distill_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r76_w29_s2_448p_3h_puregt_p1_dicevis_tau45_from_r68distill_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 233.4m | 11896 | **83.58%** `power_s03` | 91.8% | **79.70%** | 83.55% / 68.92% / 84.35% / 82.43% / 79.24% | 0.0440 | 48.9G | done |

### Group `r77_w29_ws2g_s1_384p_v6_mega_clean` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r77_w29_s1_384p_45m_v6_mega_clean_ws2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 72.6m | 2747 | **67.95%** `raw` | 74.6% | **67.67%** | 67.95% / 51.16% / 74.60% / 73.25% / 71.38% | 0.0864 | 65.8G | done |

### Group `r78_w36p3_ripper_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r78_w36p3_s2_448p_3h_puregt_decoupled_clip_from_r68_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 233.5m | 11953 | **83.40%** `power_s015` | 91.6% | **79.58%** | 83.51% / 68.69% / 84.31% / 82.34% / 79.06% | 0.0414 | 48.9G | done |

### Group `r79_w36p2_cashew_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r79_w36p2_s1_384p_45m_vispre_occ015_zbias_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.2m | 2715 | **68.08%** `raw` | 74.8% | **67.71%** | 68.08% / 51.78% / 74.73% / 72.83% / 71.14% | 0.0767 | 65.8G | done |

### Group `r7_arch_muon_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r7_hhha_base_muon` | `vid_hhha_st_heavy_128m` | `foureyes_a` | 45.0m / 59.0m | 2066 | **54.79%** `swa_85` | 60.2% | **50.84%** | 54.79% / 35.28% / 59.20% / 52.71% / 52.21% | 0.1251 | 65.6G | done |
| `r7_vit5_hhha_iso_muon` | `vid_vit5_hhha_3d_iso_128m` | `foureyes_b` | 45.0m / 57.4m | 2559 | **51.42%** `power_s015` | 56.5% | **51.96%** | 51.42% / 37.37% / 60.76% / 54.42% / 55.83% | 0.1122 | 52.5G | done |
| `r7_hhha_memv2_muon` | `vid_hhha_memv2_128m` | `ripper_a` | 45.0m / 59.0m | 2033 | **50.62%** `swa_85` | 55.6% | **50.93%** | 50.62% / 36.47% / 59.35% / 53.78% / 54.40% | 0.1374 | 66.4G | done |
| `r7_vit5_hhha_memv2_muon` | `vid_vit5_hhha_memv2_128m` | `ripper_b` | 45.0m / 57.6m | 2370 | **45.83%** `swa_90` | 50.3% | **49.92%** | 45.83% / 37.62% / 58.06% / 53.33% / 54.75% | 0.1764 | 53.4G | done |

### Group `r7_muon_recipe_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r7_muon_wsd_lightdinov2_ws` | `vid_hhha_st_heavy_128m` | `work_a` | 45.0m / 57.3m | 2508 | **56.94%** `swa_90` | 62.5% | **54.44%** | 56.94% / 39.26% / 62.75% / 57.01% / 56.26% | 0.1119 | 66.6G | done |

### Group `r7_opt_ablate_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r7_muon_lr9e4_wsd_srv` | `vid_hhha_st_heavy_128m` | `cashew_a` | 45.0m / 60.6m | 2632 | **62.34%** `raw` | 68.5% | **59.56%** | 62.34% / 43.36% / 67.66% / 61.80% / 62.65% | 0.0971 | 65.6G | done |
| `r7_adamw_wsd_srv` | `vid_hhha_st_heavy_128m` | `acorn_a` | 45.0m / 60.5m | 2668 | **53.85%** `power_s015` | 59.1% | **53.46%** | 53.85% / 38.39% / 61.50% / 57.29% / 56.27% | 0.1304 | 66.0G | done |

### Group `r80_w36p1_foureyes_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r80_w36p1_s2_448p_3h_distill_lovasz025_s4201_from_r68_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 77.9m / 105.6m | 4475 | **82.01%** `power_s015` | 90.1% | — | — | 0.0492 | 51.6G | stopped (DEAD_TMUX) |

### Group `r81_w36p1_cashew_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r81_w36p1_s1_384p_45m_lovasz025_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.4m | 2650 | **66.95%** `raw` | 73.5% | **67.03%** | 66.95% / 50.83% / 74.80% / 72.17% / 70.37% | 0.0840 | 65.8G | done |

### Group `r81_w36p2_foureyes_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r81_w36p2_s2_448p_3h_distill_vispre_occ015_zbias_s4201_from_r68_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 234.9m | 10571 | **83.41%** `power_s02` | 91.6% | **79.88%** | 83.41% / 69.83% / 84.46% / 82.63% / 79.06% | 0.0435 | 51.6G | done |

### Group `r81_w36p2_ripper_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r81_w36p2_s2_448p_3h_puregt_vispre_occ015_zbias_s42_from_r68_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 233.6m | 11920 | **83.48%** `power_s03` | 91.7% | **79.64%** | 83.38% / 68.99% / 84.29% / 82.37% / 79.14% | 0.0426 | 48.9G | done |

### Group `r82_w29_ws2g_s1_384p_v6b_pillarb_cured` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r82_w29_s1_384p_45m_v6b_pillarb_cured_ws2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 73.3m | 2717 | **68.07%** `power_s03` | 74.8% | **67.76%** | 68.07% / 51.86% / 74.85% / 72.66% / 71.35% | 0.0829 | 65.5G | done |

### Group `r83_w36p2_work_zt_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r83_w36p2_s2_448p_3h_tnone_vispre_occ015_zbias_s4201_from_r66zt_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 266.7m | 6365 | **80.40%** `power_s015` | 88.3% | **77.77%** | 80.21% / 66.18% / 82.52% / 81.55% / 78.39% | 0.0495 | 49.5G | done |

### Group `r83_w36p3_cashew_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r83_w36p3_s1_384p_45m_decoupled_clip_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.0m | 2726 | **67.55%** `raw` | 74.2% | **67.40%** | 67.55% / 51.65% / 74.58% / 72.18% / 71.04% | 0.0848 | 65.8G | done |

### Group `r84_w37p1a_cashew_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r84_w37p1a_s1_384p_45m_w36p2_objcross015_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.3m | 2711 | **67.55%** `power_s015` | 74.2% | **67.51%** | 67.55% / 51.52% / 74.69% / 72.67% / 71.13% | 0.0870 | 65.8G | done |

### Group `r84_w37p1b_foureyes_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r84_w37p1b_s2_448p_3h_distill_w36p2_sibfp025_s4201_from_r68_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 234.3m | 10938 | **83.45%** `swa_90` | 91.6% | **79.81%** | 83.45% / 69.59% / 84.45% / 82.60% / 78.97% | 0.0434 | 51.7G | done |

### Group `r84_w37p2a_ripper_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r84_w37p2a_s2_448p_3h_puregt_w36p2_iouswap025_s42_from_r68_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 123.9m / 170.9m | 8050 | **82.85%** `power_s03` | 91.0% | — | — | 0.0434 | 48.9G | stopped (DEAD_TMUX) |

### Group `r85_w36p2_ripper_zt_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r85_w36p2_s2_448p_3h_tnone_vispre_occ015_zbias_s42_from_r66zt_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 233.6m | 11849 | **80.92%** `power_s03` | 88.9% | **78.21%** | 80.92% / 67.34% / 82.99% / 81.30% / 78.49% | 0.0488 | 48.8G | done |

### Group `r85_w37_work_v6_mega_clean_lru512_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r85_w37_s1_384p_45m_v6_mega_clean_lru512_ws2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.6m | 3069 | **69.12%** `power_s03` | 75.9% | **68.41%** | 69.12% / 52.56% / 75.24% / 73.54% / 71.61% | 0.0761 | 65.8G | done |

### Group `r85_w37p1b_cashew_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r85_w37p1b_s1_384p_45m_w36p2_sibfp025_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 76.9m | 2717 | **66.70%** `raw` | 73.2% | **67.31%** | 66.70% / 51.35% / 74.94% / 72.60% / 70.95% | 0.1013 | 65.8G | done |

### Group `r86_w36p2_acorn_forkD_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r86_w36p2_s2_448p_3h_puregt_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 280.5m | 6396 | **83.51%** `power_s02` | 91.7% | **79.40%** | 82.86% / 69.11% / 84.21% / 82.12% / 78.68% | 0.0425 | 49.3G | done |

### Group `r86_w36p2_w030_cashew_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r86_w36p2_w030_s1_384p_45m_vispre_occ030_zbias_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.0m | 2718 | **67.17%** `power_s02` | 73.8% | **67.51%** | 67.17% / 51.75% / 74.98% / 72.39% / 71.27% | 0.0828 | 65.8G | done |

### Group `r86_w37_work_v6b_pillarb_cured_lru512_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r86_w37_s1_384p_45m_v6b_pillarb_cured_lru512_ws2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 69.7m | 3098 | **67.91%** `power_s015` | 74.6% | **67.98%** | 67.91% / 51.98% / 75.55% / 73.22% / 71.25% | 0.0824 | 65.5G | done |

### Group `r87_w36p2_cashew_synthocc15_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r87_w36p2_synthocc15_s1_384p_45m_vispre_occ015_zbias_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 76.9m | 2706 | **68.33%** `power_s015` | 75.0% | **67.54%** | 68.33% / 50.97% / 74.89% / 72.76% / 70.74% | 0.0832 | 65.8G | done |

### Group `r87_w36p2_foureyes_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r87_w36p2_s2_448p_3h_distill_tstop25_vispre_occ015_zbias_s1337_from_r68_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 234.5m | 11260 | **83.27%** `power_s02` | 91.4% | **79.27%** | 82.44% / 68.09% / 84.24% / 82.53% / 79.05% | 0.0455 | 51.9G | done |

### Group `r87_w37p3_work_anchor_e4_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r87_w37p3_s1_384p_45m_anchor_e4_m010_ws2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 71.9m | 2803 | **69.27%** `raw` | 76.1% | **68.80%** | 69.27% / 52.69% / 75.74% / 74.19% / 72.13% | 0.0869 | 66.0G | done |

### Group `r88_w36p2_acorn_zt_forkC_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r88_w36p2_zt_s2_448p_3h_tnone_v4mega_v2_vispre_occ015_zbias_s777_from_r66zt_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 280.4m | 6173 | **80.82%** `power_s03` | 88.8% | **77.80%** | 80.15% / 66.57% / 82.80% / 81.40% / 78.09% | 0.0484 | 49.3G | done |

### Group `r88_w36p2_ripper_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r88_w36p2_s2_448p_3h_distill_vispre_occ015_zbias_s1337_from_r68_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 233.9m | 11198 | **83.15%** `swa_85` | 91.3% | **79.35%** | 82.25% / 68.89% / 84.11% / 82.53% / 78.98% | 0.0449 | 51.9G | done |

### Group `r88_w37p2b_cashew_memqualv3_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r88_w37p2b_s1_384p_45m_memqualv3_iouswap025_vispre015_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.8m | 2555 | **66.70%** `power_s015` | 73.2% | **66.86%** | 66.70% / 49.72% / 74.65% / 72.23% / 70.97% | 0.0862 | 65.9G | done |

### Group `r88_w37p3_work_anchor_e4_archonly_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r88_w37p3_archonly_s1_384p_45m_anchor_e4_m000_ws2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 71.1m | 2849 | **68.95%** `power_s015` | 75.7% | **68.70%** | 68.96% / 53.13% / 75.42% / 73.79% / 72.22% | 0.0944 | 66.0G | done |

### Group `r89_w36p2_scale12h_v4mega_v2_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r89_w36p2_scale12h_v4mega_v2_distill_vispre_occ015_zbias_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 720.0m / 892.6m | 35687 | **82.08%** `raw` | 90.1% | **79.06%** | 82.24% / 67.72% / 83.97% / 82.54% / 78.84% | 0.0466 | 69.9G | done |

### Group `r89_w36p2_work_ctrl_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r89_w36p2_ctrl_s1_384p_45m_v4mega_v2_vispre_occ015_zbias_ws2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 45.0m / 70.8m | 2939 | **68.93%** `power_s015` | 75.7% | **68.21%** | 68.93% / 53.21% / 74.84% / 72.71% / 71.35% | 0.0770 | 65.8G | done |

### Group `r89_w38_cashew_reapp25_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r89_w38_reapp25_s1_384p_45m_vispre_occ015_zbias_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 77.0m | 2721 | **67.84%** `power_s02` | 74.5% | **67.43%** | 67.84% / 51.29% / 74.63% / 72.27% / 71.12% | 0.0852 | 65.8G | done |

### Group `r8_muon_sweep_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r8_hhha_mlr14e4_maxq` | `vid_hhha_st_heavy_128m` | `ripper_b` | 45.0m / 58.7m | 2192 | **59.37%** `raw` | 65.2% | **57.11%** | 59.37% / 41.58% / 64.72% / 59.59% / 60.27% | 0.1044 | 65.6G | done |
| `r8_vit5_hhha_mlr9e4_maxq` | `vid_vit5_hhha_3d_iso_128m` | `foureyes_b` | 45.0m / 57.4m | 2542 | **56.72%** `swa_85` | 62.3% | **55.53%** | 56.72% / 39.76% / 63.30% / 58.59% / 59.28% | 0.1093 | 52.5G | done |
| `r8_hhha_mlr9e4_maxq` | `vid_hhha_st_heavy_128m` | `foureyes_a` | 45.0m / 59.1m | 2044 | **56.38%** `raw` | 61.9% | **55.89%** | 56.38% / 42.08% / 63.34% / 58.24% / 59.40% | 0.1191 | 65.6G | done |
| `r8_hhha_memv2_mlr9e4_maxq` | `vid_hhha_memv2_128m` | `ripper_a` | 45.0m / 59.0m | 2013 | **51.45%** `power_s03` | 56.5% | **53.26%** | 51.45% / 38.77% / 61.43% / 56.83% / 57.82% | 0.1490 | 66.4G | done |

### Group `r8_recipe_muon_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r8_muon_lr14e4_stop50_srv` | `vid_hhha_st_heavy_128m` | `cashew_a` | 45.0m / 60.6m | 2677 | **62.05%** `power_s015` | 68.1% | **59.06%** | 62.05% / 43.14% / 67.07% / 61.31% / 61.72% | 0.1053 | 65.6G | done |
| `r8_muon_conv1x1_coswsd_srv` | `vid_hhha_st_heavy_128m` | `acorn_a` | 45.0m / 60.7m | 2627 | **61.85%** `swa_85` | 67.9% | **60.34%** | 61.85% / 46.29% / 67.64% / 62.42% / 63.51% | 0.0853 | 65.5G | done |

### Group `r8_vit5_mlr_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r8_vit5_hhha_mlr14e4_ws` | `vid_vit5_hhha_3d_iso_128m` | `work_a` | 45.0m / 56.2m | 3090 | **60.51%** `swa_90` | 66.5% | **59.01%** | 60.51% / 44.80% / 66.43% / 60.73% / 62.58% | 0.0921 | 52.5G | done |

### Group `r90_w36p2_cashew_s2_448p_3h_distill_v4mega_v2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r90_w36p2_s2_448p_3h_distill_v4mega_v2_vispre_occ015_zbias_s999_from_r68_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 282.0m | 6072 | **83.07%** `power_s02` | 91.2% | **79.40%** | 82.36% / 69.40% / 83.96% / 82.16% / 79.14% | 0.0484 | 52.2G | done |

### Group `r90_w36p2_scale12h_v4mega_v2_zt_maxq4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r90_w36p2_scale12h_v4mega_v2_tnone_vispre_occ015_zbias_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 720.0m / 889.7m | 39930 | **81.21%** `raw` | 89.2% | **78.03%** | 80.36% / 66.67% / 82.85% / 81.80% / 78.46% | 0.0487 | 66.1G | done |

### Group `r91_w36p2_cashew_zt_lowlr_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r91_w36p2_zt_lowlr_s2_448p_3h_tnone_v4mega_v2_vispre_occ015_zbias_s1337_from_r66zt_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 282.8m | 6119 | **80.42%** `swa_85` | 88.3% | **77.69%** | 80.25% / 65.83% / 82.78% / 81.38% / 78.20% | 0.0475 | 49.3G | done |

### Group `r91_w38_acorn_s2_448p_3h_reapp15_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r91_w38_reapp15_len12_s2_448p_3h_puregt_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 280.8m | 6238 | **82.47%** `power_s03` | 90.6% | **79.06%** | 81.90% / 69.03% / 83.62% / 81.97% / 78.76% | 0.0494 | 49.3G | done |

### Group `r92_w36p2_acorn_lowlr_distill_v4mega_v2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r92_w36p2_lowlr_s2_448p_3h_distill_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 281.3m | 6076 | **83.08%** `power_s02` | 91.2% | **79.34%** | 82.30% / 69.28% / 84.02% / 82.31% / 78.80% | 0.0484 | 52.2G | done |

### Group `r92_w36p2_work_v6mega_clean_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r92_w36p2_s2_448p_3h_puregt_v6mega_clean_lru512_vispre_occ015_zbias_s999_from_r68_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 268.4m | 6697 | **83.83%** `power_s015` | 92.1% | **79.41%** | 82.20% / 68.64% / 84.39% / 82.72% / 79.09% | 0.0478 | 49.3G | done |

### Group `r93_w36p2_dp0_cashew_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r93_w36p2_dp0_s1_384p_45m_vispre_occ015_zbias_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 45.0m / 75.1m | 2720 | **67.74%** `raw` | 74.4% | **67.71%** | 67.74% / 51.51% / 75.19% / 72.66% / 71.47% | 0.0864 | 65.8G | done |

### Group `r94_r89_acorn_s2_448p_3h_puregt_v4mega_v2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r94_r89_s2_448p_3h_puregt_v4mega_v2_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 281.2m | 6366 | **82.80%** `swa_85` | 90.9% | **78.99%** | 82.36% / 66.56% / 84.54% / 82.50% / 79.02% | 0.0477 | 49.3G | done |

### Group `r94_r89_cashew_s2_448p_3h_distill_v4mega_v2_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r94_r89_s2_448p_3h_distill_v4mega_v2_tstop50_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 281.8m | 6112 | **82.67%** `power_s02` | 90.8% | **79.09%** | 82.67% / 66.95% / 84.10% / 82.61% / 79.12% | 0.0463 | 52.2G | done |

### Group `r94_r89_foureyes_s2_448p_3h_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r94_r89_s2_448p_3h_distill_v3clean_mose3_tstop50_s42_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 234.4m | 10968 | **82.93%** `swa_85` | 91.1% | **79.03%** | 82.29% / 67.02% / 84.14% / 82.68% / 79.05% | 0.0504 | 51.7G | done |

### Group `r94_r89_ripper_v6mega_clean_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r94_r89_s2_448p_3h_puregt_v6mega_clean_lru512_s2026_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 233.5m | 11873 | **82.59%** `raw` | 90.7% | **79.24%** | 82.59% / 67.30% / 84.38% / 82.89% / 79.03% | 0.0439 | 48.8G | done |

### Group `r94_r89_work_v7mega_clean_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r94_r89_s2_448p_3h_puregt_v7mega_clean_lru512_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 257.9m | 7288 | **82.85%** `swa_85` | 91.0% | **78.92%** | 82.09% / 66.76% / 84.18% / 82.63% / 78.95% | 0.0528 | 49.5G | done |

### Group `r95_r89_foureyes_emw015_vp005_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r95_r89_s2_448p_3h_distill_v3clean_emw015_vp005_s42_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 63.7m / 91.3m | 3675 | **82.34%** `power_s02` | 90.4% | — | — | 0.0481 | 51.7G | stopped (DEAD_TMUX) |

### Group `r95_r90_acorn_zt_emw015_vp005_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r95_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_s1337_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 280.7m | 6397 | **81.62%** `power_s02` | 89.6% | **78.07%** | 80.72% / 67.11% / 82.62% / 81.78% / 78.10% | 0.0502 | 49.3G | done |

### Group `r95_w39b_cashew_r68_T12_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r95_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_hc50_reapp30_vs35_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 211.1m | 4201 | **82.50%** `swa_85` | 90.6% | **79.17%** | 82.46% / 68.28% / 83.93% / 82.27% / 78.89% | 0.0414 | 72.0G | done |

### Group `r96_w39b_foureyes_r68_distill_T12_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r96_w39b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T12_2ts_hc50_reapp30_vs35_s4201_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 199.4m | 7003 | **83.05%** `swa_85` | 91.2% | **79.65%** | 83.05% / 69.51% / 83.97% / 82.67% / 79.06% | 0.0418 | 75.7G | done |

### Group `r96_w39b_ripper_r68_v7mega_T12_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r96_w39b_r68_s2_448p_3h_puregt_v7mega_clean_T12_2ts_hc50_reapp30_vs35_s42_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 197.7m | 7655 | **83.05%** `power_s03` | 91.2% | **79.43%** | 83.19% / 68.37% / 84.02% / 82.57% / 78.99% | 0.0423 | 71.3G | done |

### Group `r96_w40_work_r66_zt_v7mega_T12_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r96_w40_r66_s2_448p_3h_zt_v7mega_clean_T12_2ts_hc50_reapp30_vs35_vpdet_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 203.8m | 4519 | **80.62%** `swa_90` | 88.5% | **77.85%** | 80.54% / 66.41% / 82.69% / 81.42% / 78.19% | 0.0498 | 72.0G | done |

### Group `r97_w40_acorn_r90_zt_T8_hc50_vpdet_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r97_w40_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc50_vpdet_s4201_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 206.0m | 6131 | **80.95%** `power_s015` | 88.9% | **77.93%** | 80.73% / 66.14% / 82.76% / 81.89% / 78.14% | 0.0472 | 49.3G | done |

### Group `r97_w40_cashew_r68_T8_vpdet_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r97_w40_r68_s2_448p_3h_puregt_v4mega_v2_T8_vpdet_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 208.2m | 6265 | **82.24%** `power_s03` | 90.3% | **78.94%** | 82.23% / 67.24% / 84.16% / 82.43% / 78.63% | 0.0463 | 49.3G | done |

### Group `r97_w40_ripper_r68_distill_v7mega_T12_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r97_w40_r68_s2_448p_3h_distill_v7mega_clean_tstop50_T12_2ts_hc50_reapp30_vs35_vpdet_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 180.0m / 199.2m | 7277 | **82.72%** `power_s03` | 90.8% | **79.44%** | 82.40% / 68.57% / 84.41% / 82.81% / 79.00% | 0.0431 | 75.8G | done |

### Group `r98_w39b_acorn_r90_zt_T8_hc50_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r98_w39b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc50_s4201_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 208.0m | 6207 | **81.57%** `power_s015` | 89.6% | **78.15%** | 80.73% / 66.79% / 82.76% / 82.06% / 78.38% | 0.0495 | 49.3G | done |

### Group `r98_w39b_cashew_r68_v4mega_T8_hc50_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r98_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_hc50_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 208.1m | 6379 | **82.63%** `swa_90` | 90.7% | **79.00%** | 81.34% / 68.61% / 83.91% / 82.21% / 78.94% | 0.0469 | 49.3G | done |

### Group `r98_w39b_foureyes_r68_distill_4p5h_T12_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r98_w39b_r68_s2_448p_4p5h_distill_v3clean_mose3_tstop50_T12_2ts_hc50_reapp30_vs35_s777_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 270.0m / 300.4m | 10625 | **83.25%** `swa_90` | 91.4% | **79.70%** | 83.25% / 69.15% / 84.20% / 82.84% / 79.07% | 0.0430 | 75.9G | done |

### Group `r98_w39b_ripper_r68_distill_v7mega_4p5h_T12_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r98_w39b_r68_s2_448p_4p5h_distill_v7mega_clean_tstop50_T12_2ts_hc50_reapp30_vs35_s1337_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `ripper_4g` | 270.0m / 300.2m | 10939 | **83.65%** `swa_85` | 91.9% | **79.53%** | 82.65% / 69.31% / 84.21% / 82.72% / 78.78% | 0.0445 | 75.9G | done |

### Group `r98_w39b_work_r68_v7mega_T8_hc50_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r98_w39b_r68_s2_448p_3h_puregt_v7mega_clean_T8_hc50_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 202.3m | 6902 | **83.15%** `power_s03` | 91.3% | **79.28%** | 82.20% / 68.32% / 84.33% / 82.75% / 78.83% | 0.0493 | 49.3G | done |

### Group `r99_w39b_acorn_r68_v4mega_T12_hc0_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r99_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_reapp30_vs35_hc0_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `acorn_a` | 180.0m / 210.9m | 4212 | **83.26%** `power_s03` | 91.4% | **79.23%** | 82.17% / 68.36% / 84.13% / 82.48% / 78.98% | 0.0482 | 71.8G | done |

### Group `r99_w39b_cashew_r68_v4mega_T8_vp025_server2g` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r99_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_vp025_s777_server2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `cashew_a` | 180.0m / 210.2m | 6189 | **82.56%** `swa_90` | 90.7% | **79.23%** | 82.56% / 68.56% / 84.04% / 82.13% / 78.89% | 0.0433 | 49.3G | done |

### Group `r99_w39b_foureyes_r90_zt_v3clean_mose3_4g` — Hardware Tier `maxq_4g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r99_w39b_r90_s2_448p_3h_zt_v3clean_mose3_emw015_vp005_T8_hc0_s4201_4g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `foureyes_4g` | 180.0m / 196.4m | 11824 | **80.90%** `power_s03` | 88.8% | **77.77%** | 80.53% / 65.69% / 82.53% / 82.07% / 78.03% | 0.0477 | 49.0G | done |

### Group `r99_w39b_work_r90_zt_v7mega_T8_ws2g` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r99_w39b_r90_s2_448p_3h_zt_v7mega_clean_emw015_vp005_T8_al35_s999_2g` | `vid_vit5_s8_sprint_compic2_orthrope_128m` | `work_a` | 180.0m / 203.5m | 6809 | **81.26%** `raw` | 89.2% | **77.91%** | 81.26% / 65.85% / 82.77% / 81.71% / 77.97% | 0.0455 | 49.3G | done |

### Group `r9_muon_peak_maxq` — Hardware Tier `maxq_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r9_hhha_mlr18_c1x1_wd01` | `vid_hhha_st_heavy_128m` | `ripper_b` | 45.0m / 58.7m | 2186 | **60.99%** `raw` | 67.0% | **59.66%** | 60.99% / 44.82% / 67.08% / 62.16% / 63.24% | 0.0893 | 65.5G | done |
| `r9_hhha_mlr24_c1x1_cos` | `vid_hhha_st_heavy_128m` | `foureyes_b` | 45.0m / 58.6m | 2207 | **60.80%** `swa_85` | 66.8% | **58.70%** | 60.80% / 42.70% / 65.87% / 62.24% / 61.88% | 0.0937 | 65.5G | done |
| `r9_hhha_mlr30_c1x1_cos` | `vid_hhha_st_heavy_128m` | `ripper_a` | 45.0m / 58.8m | 2136 | **59.68%** `swa_90` | 65.5% | **58.37%** | 59.68% / 42.50% / 65.46% / 61.92% / 62.31% | 0.0934 | 65.5G | done |
| `r9_hhha_mlr18_c1x1_cos` | `vid_hhha_st_heavy_128m` | `foureyes_a` | 45.0m / 59.1m | 2047 | **59.08%** `swa_85` | 64.9% | **57.02%** | 59.08% / 40.69% / 65.36% / 59.83% / 60.16% | 0.0971 | 65.5G | done |

### Group `r9_super_server` — Hardware Tier `server_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r9_hhha_super18_srv` | `vid_hhha_st_heavy_128m` | `acorn_a` | 45.0m / 60.6m | 2627 | **62.54%** `raw` | 68.7% | **61.13%** | 62.54% / 45.80% / 68.44% / 64.25% / 64.62% | 0.0874 | 65.5G | done |
| `r9_vit5_hhha_super18_srv` | `vid_vit5_hhha_3d_iso_128m` | `cashew_a` | 45.0m / 59.4m | 3123 | **60.31%** `raw` | 66.2% | **59.67%** | 60.31% / 45.23% / 67.11% / 62.15% / 63.56% | 0.0905 | 52.5G | done |

### Group `r9_vit5_peak_ws` — Hardware Tier `ws_2g`

| Run ID | Arch | Slot | Pure / Total Time | Steps | Best DAVIS-17 J&F (EMA) | % Teacher | 5-ds Mean | Final DAVIS / MOSE / YTVOS / AL-v1 / AL-v2 | Flicker | VRAM | Status |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `r9_vit5_hhha_super24_ws` | `vid_vit5_hhha_3d_iso_128m` | `work_a` | 45.0m / 56.2m | 3082 | **59.34%** `raw` | 65.2% | **59.45%** | 59.34% / 45.54% / 66.99% / 61.92% / 63.44% | 0.1015 | 52.5G | done |

## 2. Multi-EMA Shadow Comparison (DAVIS-17 J&F)

| Run ID | Shadow Evaluations (`name: J&F`) |
|---|---|
| `r100_w39b_r68_s2_448p_3h_distill_v8mega_clean_tstop50_T8_hc0_al35_s1337_4g` | `power_s015`: 82.32%, `power_s02`: 82.33%, `power_s03`: 82.28%, `raw`: 82.39%, `swa_85`: 82.18%, `swa_90`: 82.24% |
| `r100_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_reapp30_hc0_s777_server2g` | `power_s015`: 81.91%, `power_s02`: 81.90%, `power_s03`: 81.87%, `raw`: 82.20%, `swa_85`: 81.81%, `swa_90`: 81.87% |
| `r100_w39b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_al35_s999_2g` | `power_s015`: 82.19%, `power_s02`: 82.18%, `power_s03`: 82.30%, `raw`: 82.29%, `swa_85`: 82.25%, `swa_90`: 82.18% |
| `r100_w39b_r68_s2_448p_4p5h_distill_v3clean_mose3_tstop50_T12_2ts_hc0_reapp30_vs35_s777_4g` | `power_s015`: 83.24%, `power_s02`: 83.24%, `power_s03`: 83.23%, `raw`: 83.23%, `swa_85`: 83.26%, `swa_90`: 83.22% |
| `r100_w39b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_reapp30_vs35_hc0_s777_server2g` | `power_s015`: 80.83%, `power_s02`: 80.82%, `power_s03`: 80.77%, `raw`: 80.83%, `swa_85`: 80.66%, `swa_90`: 80.73% |
| `r101_w41_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `power_s015`: 82.57%, `power_s02`: 82.57%, `power_s03`: 82.71%, `raw`: 82.65%, `swa_85`: 82.53%, `swa_90`: 82.12% |
| `r101_w41b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_l2sp005_s4201_4g` | `power_s015`: 82.41%, `power_s02`: 82.42%, `power_s03`: 82.41%, `raw`: 82.41%, `swa_85`: 82.39%, `swa_90`: 82.41% |
| `r101_w41b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_l2sp005_al35_s999_2g` | `power_s015`: 82.16%, `power_s02`: 82.07%, `power_s03`: 82.06%, `raw`: 82.07%, `swa_85`: 82.05%, `swa_90`: 82.05% |
| `r101_w41b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc0_l2sp005_s1337_server2g` | `power_s015`: 80.99%, `power_s02`: 80.92%, `power_s03`: 80.87%, `raw`: 81.01%, `swa_85`: 80.91%, `swa_90`: 80.99% |
| `r101_w41b_r90_s2_448p_3h_zt_v8mega_clean_mose45_lr15e5_wsd65_emw030_vp010_l2sp005_T8_hc0_s4201_4g` | `power_s015`: 80.22%, `power_s02`: 80.22%, `power_s03`: 80.21%, `raw`: 80.22%, `swa_85`: 80.18%, `swa_90`: 80.21% |
| `r102_w42_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_l2sp005_s777_server2g` | `power_s015`: 82.15%, `power_s02`: 82.19%, `power_s03`: 82.24%, `raw`: 82.26%, `swa_85`: 82.29%, `swa_90`: 82.13% |
| `r102_w42b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_vpmg_s4201_4g` | `power_s015`: 83.04%, `power_s02`: 83.04%, `power_s03`: 83.01%, `raw`: 83.01%, `swa_85`: 82.60%, `swa_90`: 82.56% |
| `r102_w42b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_l2sp005_vpmg_al35_s999_2g` | `power_s015`: 82.33%, `power_s02`: 82.29%, `power_s03`: 82.30%, `raw`: 82.29%, `swa_85`: 82.26%, `swa_90`: 82.32% |
| `r102_w42b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc0_vpmg_s1337_server2g` | `power_s015`: 81.38%, `power_s02`: 81.34%, `power_s03`: 81.37%, `raw`: 81.27%, `swa_85`: 81.43%, `swa_90`: 81.26% |
| `r103_w42_r68_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_al35_s999_2g` | `power_s015`: 82.93%, `power_s02`: 82.95%, `power_s03`: 82.96%, `raw`: 82.93%, `swa_85`: 83.02%, `swa_90`: 82.98% |
| `r103_w42_r68_s2_448p_4p5h_distill_v9mega_clean_mose45_tstop50_T12_2ts_vs35_reapp0_hc0_al35_s1337_4g` | `power_s015`: 83.11%, `power_s02`: 83.10%, `power_s03`: 83.12%, `raw`: 83.18%, `swa_85`: 83.06%, `swa_90`: 83.06% |
| `r103_w42_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `power_s015`: 80.74%, `power_s02`: 80.77%, `power_s03`: 80.78%, `raw`: 80.73%, `swa_85`: 80.80%, `swa_90`: 80.80% |
| `r103_w42b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_tsb0_s777_server2g` | `power_s015`: 82.02%, `power_s02`: 82.11%, `power_s03`: 82.07%, `raw`: 82.07%, `swa_85`: 82.06%, `swa_90`: 82.09% |
| `r103_w42b_vnorm_s1_384p_12h_distill_v4mega_v2_s42_4g` | `power_s015`: 82.57%, `power_s02`: 82.57%, `power_s03`: 82.53%, `raw`: 82.57%, `swa_85`: 82.30%, `swa_90`: 82.38% |
| `r104_w43_19octa_s3_512x896_3h_puregt_v4mega_v2_T8_2ts_hc0_reapp0_l2sp005_lr1e4_s4201_server2g` | `power_s015`: 82.58%, `power_s02`: 82.53%, `power_s03`: 82.52%, `raw`: 82.53%, `swa_85`: 82.50%, `swa_90`: 82.56% |
| `r104_w43b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_occsens_s777_server2g` | `power_s015`: 82.66%, `power_s02`: 82.65%, `power_s03`: 82.65%, `raw`: 82.64%, `swa_85`: 82.67%, `swa_90`: 82.66% |
| `r104_w43b_r68_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_msctx_al35_s999_2g` | `power_s015`: 82.72%, `power_s02`: 82.71%, `power_s03`: 82.71%, `raw`: 82.73%, `swa_85`: 82.73%, `swa_90`: 82.71% |
| `r105_w43_r68_s2_448p_3h_selfkd_19octa_w050_tstop50_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `power_s015`: 82.22%, `power_s02`: 82.22%, `power_s03`: 82.22%, `raw`: 82.22%, `swa_85`: 82.19%, `swa_90`: 82.21% |
| `r105_w43_r90_s2_448p_3h_zt_selfkd_20zthexa_w050_tstop50_v9mega_clean_mose45_T8_2ts_hc0_reapp0_al35_s1337_2g` | `power_s015`: 80.80%, `power_s02`: 80.80%, `power_s03`: 80.78%, `raw`: 80.86%, `swa_85`: 80.72%, `swa_90`: 80.71% |
| `r105_w43_vnorm_s1_384p_12h_zt_v9mega_clean_mose45_al35_s42_4g` | `power_s015`: 81.28%, `power_s02`: 81.28%, `power_s03`: 81.40%, `raw`: 81.29%, `swa_85`: 81.53%, `swa_90`: 81.50% |
| `r105_w43b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_dualring_s777_server2g` | `power_s015`: 82.90%, `power_s02`: 82.89%, `power_s03`: 82.99%, `raw`: 82.92%, `swa_85`: 82.97%, `swa_90`: 83.04% |
| `r106_w43_r68_s2_448p_3h_puregt_v10mega_clean_mose49_T8_hc0_l2sp005_al35_s999_2g` | `power_s015`: 82.01%, `power_s02`: 82.03%, `power_s03`: 82.01%, `raw`: 82.02%, `swa_85`: 82.00%, `swa_90`: 82.00% |
| `r106_w43_r90_s2_448p_3h_zt_selfkd_22zthepta_w050_tstop100_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `power_s015`: 80.52%, `power_s02`: 80.49%, `power_s03`: 80.48%, `raw`: 80.50%, `swa_85`: 80.48%, `swa_90`: 80.49% |
| `r106_w43b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_vpmg_s777_server2g` | `power_s015`: 80.38%, `power_s02`: 80.38%, `power_s03`: 80.29%, `raw`: 80.37%, `swa_85`: 80.27%, `swa_90`: 80.27% |
| `r107_w43_r103vnorm_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_s4201_4g` | `power_s015`: 83.27%, `power_s02`: 83.31%, `power_s03`: 83.35%, `raw`: 83.26%, `swa_85`: 83.40%, `swa_90`: 83.48% |
| `r107_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_tstop50_T8_hc0_s1337_server2g` | `power_s015`: 82.94%, `power_s02`: 82.95%, `power_s03`: 82.96%, `raw`: 82.98%, `swa_85`: 82.91%, `swa_90`: 82.82% |
| `r107_w43_r103vnorm_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g` | `power_s015`: 82.15%, `power_s02`: 82.15%, `power_s03`: 82.15%, `raw`: 82.15%, `swa_85`: 82.14%, `swa_90`: 82.14% |
| `r107_w43_r103vnorm_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_al35_s999_2g` | `power_s015`: 82.87%, `power_s02`: 82.88%, `power_s03`: 82.87%, `raw`: 82.86%, `swa_85`: 82.91%, `swa_90`: 82.87% |
| `r108_w43_r103vnorm_s2_448p_3h_puregt_v9mega_clean_mose45_T12_2ts_vs35_reapp0_hc0_l2sp005_al35_s555_2g` | `power_s015`: 83.04%, `power_s02`: 83.06%, `power_s03`: 83.07%, `raw`: 83.00%, `swa_85`: 83.19%, `swa_90`: 83.04% |
| `r108_w43_r103vnorm_s2_448p_4p5h_distill_v3clean_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s777_4g` | `power_s015`: 83.34%, `power_s02`: 83.36%, `power_s03`: 83.35%, `raw`: 83.42%, `swa_85`: 83.28%, `swa_90`: 83.32% |
| `r108_w43_r68_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_server2g` | `power_s015`: 82.15%, `power_s02`: 82.16%, `power_s03`: 82.17%, `raw`: 82.21%, `swa_85`: 82.16%, `swa_90`: 82.28% |
| `r108_w43_r90_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_server2g` | `power_s015`: 80.87%, `power_s02`: 80.87%, `power_s03`: 80.85%, `raw`: 80.89%, `swa_85`: 80.77%, `swa_90`: 80.86% |
| `r109_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s777_server2g` | `power_s015`: 82.74%, `power_s02`: 82.75%, `power_s03`: 82.76%, `raw`: 82.80%, `swa_85`: 82.81%, `swa_90`: 82.76% |
| `r109_w43_r103vnorm_s2_448p_4p5h_distill_v3clean_mose45_tstop50_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_4g` | `power_s015`: 83.30%, `power_s02`: 83.30%, `power_s03`: 83.30%, `raw`: 83.33%, `swa_85`: 83.17%, `swa_90`: 83.25% |
| `r109_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s777_server2g` | `power_s015`: 81.57%, `power_s02`: 81.57%, `power_s03`: 81.54%, `raw`: 81.52%, `swa_85`: 81.66%, `swa_90`: 81.79% |
| `r109_w43_r105vnorm_s2_448p_3h_zt_v9mega_clean_mose45_al55_emw015_vp005_T8_hc0_l2sp005_s42_2g` | `power_s015`: 81.56%, `power_s02`: 81.63%, `power_s03`: 81.58%, `raw`: 81.59%, `swa_85`: 81.65%, `swa_90`: 81.68% |
| `r10_champ_hhha_4g` | `power_s015`: 61.71%, `power_s02`: 61.59%, `power_s03`: 61.52%, `raw`: 61.37%, `swa_85`: 60.59%, `swa_90`: 61.17% |
| `r10_champ_vit5_hhha_4g` | `power_s015`: 58.10%, `power_s02`: 58.18%, `power_s03`: 57.87%, `raw`: 57.63%, `swa_85`: 57.49%, `swa_90`: 57.24% |
| `r10_hhha_hyper_srv` | `power_s015`: 60.23%, `power_s02`: 60.27%, `power_s03`: 60.23%, `raw`: 60.20%, `swa_85`: 60.27%, `swa_90`: 60.23% |
| `r10_hhha_wd002_alr10_ws` | `power_s015`: 61.03%, `power_s02`: 61.11%, `power_s03`: 61.12%, `raw`: 61.11%, `swa_85`: 61.70%, `swa_90`: 60.90% |
| `r10_vit5_hhha_hyper_srv` | `power_s015`: 58.76%, `power_s02`: 58.64%, `power_s03`: 58.50%, `raw`: 59.05%, `swa_85`: 56.90%, `swa_90`: 57.91% |
| `r110_w43_r103vnorm_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s1337_4g` | `power_s015`: 83.50%, `power_s02`: 83.50%, `power_s03`: 83.50%, `raw`: 83.49%, `swa_85`: 83.47%, `swa_90`: 83.50% |
| `r110_w43_r105vnorm_s2_448p_3h_zt_v9mega_clean_mose45_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s999_2g` | `power_s015`: 81.94%, `power_s02`: 81.96%, `power_s03`: 82.03%, `raw`: 81.95%, `swa_85`: 82.16%, `swa_90`: 82.10% |
| `r110_w43_vnorm_dualring_s1_384p_12h_distill_v4mega_v2_s42_4g` | `power_s015`: 82.33%, `power_s02`: 82.30%, `power_s03`: 82.24%, `raw`: 82.35%, `swa_85`: 82.27%, `swa_90`: 82.27% |
| `r111_w43_r103vnorm_s2_448p_3h_puregt_v10mega_clean_pc025_mose462_T8_hc0_l2sp005_al35_s1337_2g` | `power_s015`: 82.06%, `power_s02`: 82.03%, `power_s03`: 82.04%, `raw`: 82.07%, `swa_85`: 82.79%, `swa_90`: 82.14% |
| `r111_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al100_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_server2g` | `power_s015`: 81.86%, `power_s02`: 81.84%, `power_s03`: 81.89%, `raw`: 81.88%, `swa_85`: 81.85%, `swa_90`: 81.88% |
| `r111_w43_r105vnorm_s2_448p_4p5h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_4g` | `power_s015`: 82.52%, `power_s02`: 82.52%, `power_s03`: 82.47%, `raw`: 82.59%, `swa_85`: 82.56%, `swa_90`: 82.50% |
| `r111_w43_r68_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T8_hc0_l2sp005_s1337_server2g` | `power_s015`: 82.39%, `power_s02`: 82.39%, `power_s03`: 82.37%, `raw`: 82.42%, `swa_85`: 82.40%, `swa_90`: 82.37% |
| `r112_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T8_hc0_l2sp000_s2026_server2g` | `power_s015`: 82.09%, `power_s02`: 82.10%, `power_s03`: 82.10%, `raw`: 82.16%, `swa_85`: 82.21%, `swa_90`: 82.13% |
| `r112_w43_r103vnorm_s2_448p_4p5h_distill_v9mega_clean_mose45_al55_tstop50_T12_2ts_vs35_reapp0_hc0_s2026_4g` | `power_s015`: 83.26%, `power_s02`: 83.25%, `power_s03`: 83.25%, `raw`: 83.23%, `swa_85`: 83.27%, `swa_90`: 83.29% |
| `r112_w43_r103vnorm_s2_448p_6h_distill_v4mega_v2_mose35_tstop45_T12_2ts_vs35_reapp0_hc0_s42_4g` | `power_s015`: 82.99%, `power_s02`: 83.00%, `power_s03`: 83.00%, `raw`: 82.99%, `swa_85`: 83.10%, `swa_90`: 83.04% |
| `r112_w43_r105vnorm_s2_448p_3h_zt_v10mega_clean_pc023_mose462_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_2g` | `power_s015`: 82.35%, `power_s02`: 82.34%, `power_s03`: 82.37%, `raw`: 82.33%, `swa_85`: 82.30%, `swa_90`: 82.34% |
| `r112_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp000_s999_server2g` | `power_s015`: 82.36%, `power_s02`: 82.35%, `power_s03`: 82.33%, `raw`: 82.35%, `swa_85`: 82.29%, `swa_90`: 82.37% |
| `r113_w46_r103vnorm_s2_448p_3h_distill_v11mega_clean_s2pc025_tstop50_T8_hc0_l2sp005_s2026_2g` | `power_s015`: 82.37%, `power_s02`: 82.39%, `power_s03`: 82.39%, `raw`: 82.37%, `swa_85`: 82.39%, `swa_90`: 82.40% |
| `r113_w46_vnorm_46ab_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `power_s015`: 72.39%, `power_s02`: 72.42%, `power_s03`: 72.42%, `raw`: 72.32%, `swa_85`: 72.54%, `swa_90`: 72.46% |
| `r113_w46_vnorm_ctrl_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `power_s015`: 73.62%, `power_s02`: 73.62%, `power_s03`: 73.61%, `raw`: 73.62%, `swa_85`: 73.28%, `swa_90`: 73.55% |
| `r114_w46a_vnorm_46a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `power_s015`: 72.86%, `power_s02`: 72.86%, `power_s03`: 72.87%, `raw`: 72.81%, `swa_85`: 72.70%, `swa_90`: 72.88% |
| `r114_w46b_vnorm_46b_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `power_s015`: 72.10%, `power_s02`: 72.22%, `power_s03`: 72.01%, `raw`: 72.06%, `swa_85`: 71.47%, `swa_90`: 71.71% |
| `r115_w46_r105vnorm_s2_448p_3h_zt_v11mega_clean_s2pc025_d17x22_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s42_2g` | `power_s015`: 81.93%, `power_s02`: 81.96%, `power_s03`: 81.93%, `raw`: 81.95%, `swa_85`: 82.29%, `swa_90`: 81.96% |
| `r115_w46_r90_s2_448p_4p5h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_4g` | `power_s015`: 80.97%, `power_s02`: 81.00%, `power_s03`: 80.99%, `raw`: 81.00%, `swa_85`: 81.07%, `swa_90`: 81.02% |
| `r115_w46_vnorm_s1_384p_12h_distill_v11mega_clean_s1337_4g` | `power_s015`: 82.27%, `power_s02`: 82.27%, `power_s03`: 82.31%, `raw`: 82.26%, `swa_85`: 82.44%, `swa_90`: 82.36% |
| `r116_w46_r68_s2_448p_3h_distill_v4mega_v2_mose28_tstop50_T8_hc0_l2sp000_s2026_server2g` | `power_s015`: 82.12%, `power_s02`: 82.18%, `power_s03`: 82.14%, `raw`: 82.18%, `swa_85`: 82.21%, `swa_90`: 82.08% |
| `r116_w46_r90_s2_448p_3h_zt_v4mega_v2_mose35_al100_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp000_s2026_server2g` | `power_s015`: 81.02%, `power_s02`: 80.98%, `power_s03`: 80.98%, `raw`: 81.05%, `swa_85`: 80.97%, `swa_90`: 80.97% |
| `r117_w47_r90_s2_448p_3h_zt_v10mega_clean_pc023_mose462_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_2g` | `power_s015`: 81.44%, `power_s02`: 81.43%, `power_s03`: 81.43%, `raw`: 81.45%, `swa_85`: 81.50%, `swa_90`: 81.40% |
| `r118_w47_r68_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s2026_4g` | `power_s015`: 83.06%, `power_s02`: 83.10%, `power_s03`: 83.10%, `raw`: 83.10%, `swa_85`: 83.09%, `swa_90`: 83.04% |
| `r118_w47a_vnorm_47a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `power_s015`: 73.07%, `power_s02`: 73.04%, `power_s03`: 73.00%, `raw`: 72.88%, `swa_85`: 72.47%, `swa_90`: 72.84% |
| `r118_w47b_vnorm_47b_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `power_s015`: 72.03%, `power_s02`: 72.02%, `power_s03`: 72.02%, `raw`: 72.23%, `swa_85`: 72.05%, `swa_90`: 72.00% |
| `r119_w47a_vnorm_47a_s1_384p_1p75h_distill_v4mega_v2_s42_server2g` | `power_s015`: 72.43%, `power_s02`: 72.68%, `power_s03`: 72.65%, `raw`: 72.35%, `swa_85`: 72.73%, `swa_90`: 72.83% |
| `r119_w47ab_vnorm_47ab_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `power_s015`: 72.83%, `power_s02`: 72.85%, `power_s03`: 72.82%, `raw`: 72.93%, `swa_85`: 72.22%, `swa_90`: 72.73% |
| `r11_hhha_decoupled_wd_maxq` | `power_s015`: 58.25%, `power_s02`: 58.20%, `power_s03`: 58.23%, `raw`: 58.44%, `swa_85`: 58.26%, `swa_90`: 58.35% |
| `r11_hhha_s2res448_maxq` | `power_s015`: 58.65%, `power_s02`: 58.56%, `power_s03`: 58.55%, `raw`: 58.75%, `swa_85`: 58.05%, `swa_90`: 58.19% |
| `r11_hhha_s2t12_maxq` | `power_s015`: 58.52%, `power_s02`: 58.59%, `power_s03`: 58.76%, `raw`: 58.25%, `swa_85`: 59.37%, `swa_90`: 58.91% |
| `r11_hhha_s8kd_maxq` | `power_s015`: 59.23%, `power_s02`: 59.24%, `power_s03`: 59.62%, `raw`: 58.90%, `swa_85`: 60.04%, `swa_90`: 59.61% |
| `r11_hhha_v2_rope_srv` | `power_s015`: 61.73%, `power_s02`: 61.63%, `power_s03`: 61.67%, `raw`: 62.44%, `swa_85`: 61.50%, `swa_90`: 61.75% |
| `r11_vit5_s8_hhha_srv` | `power_s015`: 62.63%, `power_s02`: 62.78%, `power_s03`: 63.14%, `raw`: 62.73%, `swa_85`: 63.41%, `swa_90`: 62.89% |
| `r11_vit5_wide_iso_ws` | `power_s015`: 57.55%, `power_s02`: 57.66%, `power_s03`: 57.67%, `raw`: 57.73%, `swa_85`: 57.29%, `swa_90`: 57.53% |
| `r120_w47_r115vnorm_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s1337_4g` | `power_s015`: 82.85%, `power_s02`: 82.79%, `power_s03`: 82.71%, `raw`: 82.87%, `swa_85`: 82.75%, `swa_90`: 82.76% |
| `r120_w47_r68_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_server2g` | `power_s015`: 83.17%, `power_s02`: 83.14%, `power_s03`: 83.17%, `raw`: 83.13%, `swa_85`: 83.22%, `swa_90`: 83.22% |
| `r120_w47_vnorm_ctrl_s1_384p_1p75h_distill_v4mega_v2_s42_server2g` | `power_s015`: 71.80%, `power_s02`: 71.81%, `power_s03`: 71.90%, `raw`: 71.66%, `swa_85`: 71.69%, `swa_90`: 71.69% |
| `r120_w47a_vnorm_47a_s1_384p_12h_distill_v4mega_v2_s1337_4g` | `power_s015`: 81.98%, `power_s02`: 81.98%, `power_s03`: 81.98%, `raw`: 81.94%, `swa_85`: 81.92%, `swa_90`: 81.92% |
| `r121_w47_r115vnorm_s2_448p_3h_distill_v11mega_clean_s2pc025_d17x22_tstop50_T8_hc0_l2sp005_s42_2g` | `power_s015`: 82.90%, `power_s02`: 82.88%, `power_s03`: 82.99%, `raw`: 82.96%, `swa_85`: 83.02%, `swa_90`: 82.88% |
| `r121_w47_r115vnorm_s2_448p_3h_distill_v4mega_v2_mose28_tstop50_T8_hc0_l2sp000_s2026_server2g` | `power_s015`: 82.64%, `power_s02`: 82.67%, `power_s03`: 82.73%, `raw`: 82.74%, `swa_85`: 82.60%, `swa_90`: 82.64% |
| `r122_w48a_vnorm_47a_48a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g` | `power_s015`: 72.65%, `power_s02`: 72.65%, `power_s03`: 72.71%, `raw`: 72.72%, `swa_85`: 72.63%, `swa_90`: 72.86% |
| `r123_w48b_vnorm_47a_48b_s1_384p_1p75h_distill_v4mega_v2_s1337_2g` | `power_s015`: 73.18%, `power_s02`: 73.16%, `power_s03`: 73.35%, `raw`: 73.18%, `swa_85`: 73.23%, `swa_90`: 73.43% |
| `r124_w47_r115vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_server2g` | `power_s015`: 82.14%, `power_s02`: 82.13%, `power_s03`: 82.14%, `raw`: 82.09%, `swa_85`: 82.17%, `swa_90`: 82.15% |
| `r125_w48b_vnorm_47a_48b_s1_384p_1p75h_distill_v4mega_v2_s42_server2g` | `power_s015`: 71.37%, `power_s02`: 71.35%, `power_s03`: 71.62%, `raw`: 71.25%, `swa_85`: 71.61%, `swa_90`: 71.21% |
| `r126_w47_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_2g` | `power_s015`: 83.01%, `power_s02`: 83.03%, `power_s03`: 82.99%, `raw`: 83.03%, `swa_85`: 83.00%, `swa_90`: 82.99% |
| `r127_w47a_vnorm_47a_s1_384p_12h_zt_v11mega_clean_s42_4g` | `power_s015`: 81.18%, `power_s02`: 81.16%, `power_s03`: 81.11%, `raw`: 81.11%, `swa_85`: 81.28%, `swa_90`: 81.09% |
| `r128_w47_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T8_hc0_l2sp005_s1337_server2g` | `power_s015`: 81.73%, `power_s02`: 81.74%, `power_s03`: 81.74%, `raw`: 81.69%, `swa_85`: 81.72%, `swa_90`: 81.63% |
| `r129_w47_r90_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T8_hc0_l2sp005_s1337_server2g` | `power_s015`: 80.06%, `power_s02`: 80.04%, `power_s03`: 80.05%, `raw`: 80.05%, `swa_85`: 80.18%, `swa_90`: 80.07% |
| `r12_hgha_corr16_srv` | `power_s015`: 65.97%, `power_s02`: 65.98%, `power_s03`: 66.06%, `raw`: 65.97%, `swa_85`: 66.47%, `swa_90`: 66.15% |
| `r12_hgha_trihybrid_maxq` | `power_s015`: 61.24%, `power_s02`: 61.27%, `power_s03`: 61.16%, `raw`: 60.87%, `swa_85`: 60.87%, `swa_90`: 60.84% |
| `r12_hhha_aol_mars_maxq` | `power_s015`: 58.49%, `power_s02`: 58.47%, `power_s03`: 58.47%, `raw`: 58.42%, `swa_85`: 58.27%, `swa_90`: 58.39% |
| `r12_hhha_corr16_maxq` | `power_s015`: 67.46%, `power_s02`: 67.47%, `power_s03`: 67.44%, `raw`: 67.47%, `swa_85`: 67.13%, `swa_90`: 67.47% |
| `r12_hhha_tinyzoom_maxq` | `power_s015`: 63.30%, `power_s02`: 63.24%, `power_s03`: 63.02%, `raw`: 63.46%, `swa_85`: 62.36%, `swa_90`: 62.48% |
| `r12_vit5_s8_corr16_srv` | `power_s015`: 66.50%, `power_s02`: 66.45%, `power_s03`: 66.95%, `raw`: 66.74%, `swa_85`: 67.07%, `swa_90`: 66.79% |
| `r12_vit5_s8_corr16_super_ws` | `power_s015`: 67.31%, `power_s02`: 67.41%, `power_s03`: 67.61%, `raw`: 67.22%, `swa_85`: 67.73%, `swa_90`: 67.88% |
| `r130_w47a_r120vnorm47a_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_2g` | `power_s015`: 82.75%, `power_s02`: 82.68%, `power_s03`: 82.68%, `raw`: 82.69%, `swa_85`: 82.72%, `swa_90`: 82.70% |
| `r13_hhha_corr16_bnd_tiny_maxq` | `power_s015`: 68.00%, `power_s02`: 68.04%, `power_s03`: 68.22%, `raw`: 67.59%, `swa_85`: 68.31%, `swa_90`: 68.27% |
| `r13_hhha_corr16_cautious_maxq` | `power_s015`: 67.63%, `power_s02`: 67.55%, `power_s03`: 67.40%, `raw`: 67.37%, `swa_85`: 66.89%, `swa_90`: 66.94% |
| `r13_hhha_corr16_stridemix_maxq` | `power_s015`: 67.95%, `power_s02`: 67.96%, `power_s03`: 67.95%, `raw`: 67.94%, `swa_85`: 68.03%, `swa_90`: 67.85% |
| `r13_vit5_s8_corr16_clean_ws` | `power_s015`: 69.00%, `power_s02`: 69.09%, `power_s03`: 69.21%, `raw`: 68.78%, `swa_85`: 68.97%, `swa_90`: 69.37% |
| `r13_vit5_s8_hgha_corr16_maxq` | `power_s015`: 67.01%, `power_s02`: 67.01%, `power_s03`: 66.90%, `raw`: 67.02%, `swa_85`: 66.09%, `swa_90`: 66.45% |
| `r13_vit5_s8_hgha_itercorr_srv` | `power_s015`: 65.88%, `power_s02`: 65.86%, `power_s03`: 65.85%, `raw`: 65.96%, `swa_85`: 65.77%, `swa_90`: 65.90% |
| `r13_vit5_s8_itercorr_srv` | `power_s015`: 67.36%, `power_s02`: 67.32%, `power_s03`: 67.26%, `raw`: 67.36%, `swa_85`: 67.02%, `swa_90`: 67.06% |
| `r14_champ_hgha_mfcorr16_4g` | `power_s015`: 70.97%, `power_s02`: 70.92%, `power_s03`: 71.05%, `raw`: 71.02%, `swa_85`: 71.07%, `swa_90`: 70.86% |
| `r14_champ_vit5_s8_mfcorr16_4g` | `power_s015`: 70.80%, `power_s02`: 70.82%, `power_s03`: 70.85%, `raw`: 70.74%, `swa_85`: 70.93%, `swa_90`: 70.88% |
| `r14_stage2_448_polish_ws` | `power_s015`: 69.26%, `power_s02`: 69.22%, `power_s03`: 69.16%, `raw`: 69.21%, `swa_85`: 69.41%, `swa_90`: 69.17% |
| `r14_vit5_s8_mfcorr16_srv` | `power_s015`: 66.87%, `power_s02`: 66.89%, `power_s03`: 66.89%, `raw`: 67.00%, `swa_85`: 66.51%, `swa_90`: 66.78% |
| `r14_vit5_s8_sprint_mfcorr16_srv` | `power_s015`: 67.44%, `power_s02`: 67.44%, `power_s03`: 67.47%, `raw`: 67.65%, `swa_85`: 67.73%, `swa_90`: 67.62% |
| `r15_champ_sprint_discmf_4g` | `power_s015`: 71.00%, `power_s02`: 71.00%, `power_s03`: 71.06%, `raw`: 70.91%, `swa_85`: 70.90%, `swa_90`: 71.14% |
| `r15_stage2_448_champ_hgha_4g` | `power_s015`: 71.68%, `power_s02`: 71.66%, `power_s03`: 71.64%, `raw`: 71.70%, `swa_85`: 71.30%, `swa_90`: 71.36% |
| `r15_stage2_448_teacher_ws` | `power_s015`: 69.26%, `power_s02`: 69.25%, `power_s03`: 69.21%, `raw`: 69.37%, `swa_85`: 69.07%, `swa_90`: 69.08% |
| `r15_vit5_s8_discmf_srv` | `power_s015`: 67.62%, `power_s02`: 67.63%, `power_s03`: 67.80%, `raw`: 67.49%, `swa_85`: 67.86%, `swa_90`: 67.37% |
| `r15_vit5_s8_sprint_discmf_srv` | `power_s015`: 67.71%, `power_s02`: 67.74%, `power_s03`: 67.78%, `raw`: 67.76%, `swa_85`: 67.60%, `swa_90`: 67.70% |
| `r16_hgha_objptr_srv` | `power_s015`: 67.67%, `power_s02`: 67.66%, `power_s03`: 67.73%, `raw`: 67.66%, `swa_85`: 67.24%, `swa_90`: 67.61% |
| `r16_stage2_448_mose_champ_sprint_4g` | `power_s015`: 73.68%, `power_s02`: 73.67%, `power_s03`: 73.65%, `raw`: 73.69%, `swa_85`: 73.02%, `swa_90`: 73.09% |
| `r16_stage2_448_refhw_mose_ws` | `power_s015`: 70.35%, `power_s02`: 70.35%, `power_s03`: 70.34%, `raw`: 70.26%, `swa_85`: 69.92%, `swa_90`: 70.15% |
| `r16_stage3_512_mose_champ_hgha_4g` | `power_s015`: 71.59%, `power_s02`: 71.58%, `power_s03`: 71.59%, `raw`: 71.54%, `swa_85`: 71.66%, `swa_90`: 71.62% |
| `r16_vit5_s8_sprint_objptr_srv` | `power_s015`: 66.92%, `power_s02`: 66.88%, `power_s03`: 66.79%, `raw`: 67.23%, `swa_85`: 66.55%, `swa_90`: 66.59% |
| `r17_champ_sprint_memiou_4g` | `power_s015`: 72.83%, `power_s02`: 72.81%, `power_s03`: 72.78%, `raw`: 72.63%, `swa_85`: 72.66%, `swa_90`: 72.13% |
| `r17_hgha_memiou_srv` | `power_s015`: 67.95%, `power_s02`: 68.02%, `power_s03`: 67.89%, `raw`: 67.83%, `swa_85`: 66.95%, `swa_90`: 67.63% |
| `r17_stage2_448_refhw_mose_ldist_ws` | `power_s015`: 70.66%, `power_s02`: 70.66%, `power_s03`: 70.57%, `raw`: 70.58%, `swa_85`: 70.24%, `swa_90`: 70.48% |
| `r17_stage3_512_mose_champ_sprint_4g` | `power_s015`: 72.03%, `power_s02`: 72.03%, `power_s03`: 72.00%, `raw`: 71.98%, `swa_85`: 71.80%, `swa_90`: 71.88% |
| `r17_vit5_s8_sprint_memiou_srv` | `power_s015`: 67.44%, `power_s02`: 67.40%, `power_s03`: 67.37%, `raw`: 67.76%, `swa_85`: 67.39%, `swa_90`: 67.29% |
| `r18_champ_sprint_multimask_selfkd_4g` | `power_s010`: 71.46%, `power_s015`: 71.46%, `power_s02`: 71.42%, `power_s03`: 71.57%, `raw`: 71.54%, `swa_75`: 71.35%, `swa_85`: 71.71%, `swa_90`: 71.59% |
| `r18_stage2_448_mose_ldist_sprint_memiou_4g` | `power_s010`: 73.66%, `power_s015`: 73.67%, `power_s02`: 73.68%, `power_s03`: 73.95%, `raw`: 73.67%, `swa_75`: 74.04%, `swa_85`: 73.80%, `swa_90`: 73.72% |
| `r18_stage2_448_selfkd_ws` | `power_s010`: 69.11%, `power_s015`: 69.09%, `power_s02`: 69.09%, `power_s03`: 69.17%, `raw`: 69.13%, `swa_75`: 69.35%, `swa_85`: 69.31%, `swa_90`: 69.20% |
| `r18_vit5_s8_sprint_deep_memiou_srv` | `power_s015`: 67.58%, `power_s02`: 67.60%, `power_s03`: 67.81%, `raw`: 67.51%, `swa_85`: 67.47%, `swa_90`: 67.74% |
| `r18_vit5_s8_sprint_multimask_srv` | `power_s015`: 65.48%, `power_s02`: 65.56%, `power_s03`: 65.62%, `raw`: 65.32%, `swa_85`: 66.71%, `swa_90`: 65.79% |
| `r19_champ_sprint_ps4_memv3_4g` | `power_s010`: 71.00%, `power_s015`: 70.98%, `power_s02`: 70.95%, `power_s03`: 71.04%, `raw`: 71.14%, `swa_75`: 71.55%, `swa_85`: 71.23%, `swa_90`: 71.06% |
| `r19_hgha_ps4_memv3_srv` | `power_s015`: 68.68%, `power_s02`: 68.66%, `power_s03`: 68.66%, `raw`: 68.56%, `swa_85`: 68.46%, `swa_90`: 68.45% |
| `r19_stage2_448_hfm_ws` | `power_s010`: 70.55%, `power_s015`: 70.52%, `power_s02`: 70.47%, `power_s03`: 70.18%, `raw`: 70.47%, `swa_75`: 69.76%, `swa_85`: 69.82%, `swa_90`: 69.95% |
| `r19_stage2_448_ps4_memv3_champ_sprint_4g` | `power_s010`: 73.76%, `power_s015`: 73.79%, `power_s02`: 73.78%, `power_s03`: 73.78%, `raw`: 73.73%, `swa_75`: 73.45%, `swa_85`: 73.53%, `swa_90`: 73.67% |
| `r19_vit5_s8_sprint_ps4_memv3_srv` | `power_s015`: 67.24%, `power_s02`: 67.23%, `power_s03`: 67.28%, `raw`: 67.31%, `swa_85`: 67.32%, `swa_90`: 67.14% |
| `r1_ha_interleaved` | `power_s05`: 33.50%, `power_s10`: 32.85%, `raw`: 33.74%, `warmup_998`: 33.13% |
| `r1_hhaa_2d1d_pyr` | `power_s05`: 31.01%, `power_s10`: 30.45%, `raw`: 31.19%, `warmup_998`: 30.58% |
| `r1_hhaa_3d_native_srv` | `power_s05`: 28.40%, `power_s10`: 28.26%, `raw`: 28.47%, `warmup_998`: 28.32% |
| `r1_hhaa_wide` | `power_s05`: 32.08%, `power_s10`: 31.98%, `raw`: 32.50%, `warmup_998`: 31.95% |
| `r1_hhaa_wide_srv` | `power_s05`: 34.98%, `power_s10`: 34.90%, `raw`: 35.52%, `warmup_998`: 34.91% |
| `r1_scratch_ctrl_wide` | `power_s05`: 35.36%, `power_s10`: 34.79%, `raw`: 35.53%, `warmup_998`: 34.95% |
| `r1_vit5_ha_iso` | `power_s05`: 35.53%, `power_s10`: 35.08%, `raw`: 35.65%, `warmup_998`: 35.21% |
| `r20_hgha_s8corr_srv` | `power_s015`: 65.41%, `power_s02`: 65.36%, `power_s03`: 65.36%, `raw`: 65.39%, `swa_85`: 65.07%, `swa_90`: 65.18% |
| `r20_stage2_448_lookalike_tversky_ws` | `power_s010`: 68.81%, `power_s015`: 68.80%, `power_s02`: 68.75%, `power_s03`: 68.71%, `raw`: 68.88%, `swa_75`: 69.23%, `swa_85`: 69.11%, `swa_90`: 68.75% |
| `r20_stage2_448_ps4_clean_champ_sprint_4g` | `power_s010`: 72.13%, `power_s015`: 72.11%, `power_s02`: 72.16%, `power_s03`: 72.09%, `raw`: 72.23%, `swa_75`: 72.14%, `swa_85`: 71.99%, `swa_90`: 72.04% |
| `r20_stage2_448_s8corr_champ_sprint_4g` | `power_s010`: 73.97%, `power_s015`: 73.93%, `power_s02`: 73.95%, `power_s03`: 73.94%, `raw`: 73.97%, `swa_75`: 74.02%, `swa_85`: 73.94%, `swa_90`: 73.89% |
| `r20_vit5_s8_sprint_s8corr_srv` | `power_s015`: 67.64%, `power_s02`: 67.64%, `power_s03`: 67.66%, `raw`: 67.70%, `swa_85`: 67.40%, `swa_90`: 67.66% |
| `r21_ablate_ms8film_sprint_2g` | `power_s015`: 67.23%, `power_s02`: 67.21%, `power_s03`: 67.20%, `raw`: 67.05%, `swa_85`: 67.19%, `swa_90`: 67.37% |
| `r21_ablate_s8heavy_sprint_2g` | `power_s015`: 68.85%, `power_s02`: 68.88%, `power_s03`: 68.86%, `raw`: 68.93%, `swa_85`: 68.64%, `swa_90`: 68.66% |
| `r21_champ_s8heavy_sprint_4g` | `power_s010`: 70.94%, `power_s015`: 71.00%, `power_s02`: 70.96%, `power_s03`: 70.99%, `raw`: 71.20%, `swa_75`: 71.21%, `swa_85`: 71.09%, `swa_90`: 71.10% |
| `r21_stage2_448_fullvideo_kd_2g` | `power_s015`: 70.37%, `power_s02`: 70.36%, `power_s03`: 70.14%, `raw`: 70.46%, `swa_85`: 69.69%, `swa_90`: 69.89% |
| `r21_stage2_448_ms8film_fv_champ_sprint_4g` | `power_s010`: 74.91%, `power_s015`: 74.90%, `power_s02`: 74.90%, `power_s03`: 74.89%, `raw`: 74.91%, `swa_75`: 74.67%, `swa_85`: 74.88%, `swa_90`: 74.80% |
| `r22_ablate_mems8_server2g` | `power_s015`: 66.53%, `power_s02`: 66.43%, `power_s03`: 66.31%, `raw`: 66.68%, `swa_85`: 66.57%, `swa_90`: 66.71% |
| `r22_aug_ctrl_s8corr_2g` | `power_s015`: 66.69%, `power_s02`: 66.64%, `power_s03`: 66.57%, `raw`: 66.90%, `swa_85`: 66.61%, `swa_90`: 66.31% |
| `r22_aug_p1_cam_affine_2g` | `power_s015`: 67.18%, `power_s02`: 67.22%, `power_s03`: 67.25%, `raw`: 67.13%, `swa_85`: 66.89%, `swa_90`: 67.08% |
| `r22_aug_p2_copy_paste_2g` | `power_s015`: 66.87%, `power_s02`: 66.79%, `power_s03`: 66.89%, `raw`: 66.79%, `swa_85`: 66.29%, `swa_90`: 66.47% |
| `r22_aug_p3_video_photo_2g` | `power_s015`: 65.76%, `power_s02`: 65.66%, `power_s03`: 65.65%, `raw`: 65.84%, `swa_85`: 65.69%, `swa_90`: 65.51% |
| `r22_ctrl_s8corr_server2g` | `power_s015`: 69.18%, `power_s02`: 69.17%, `power_s03`: 69.08%, `raw`: 69.31%, `swa_85`: 69.06%, `swa_90`: 68.76% |
| `r22_pilot_teacher_none_s8corr_2g` | `power_s015`: 66.16%, `power_s02`: 66.16%, `power_s03`: 66.49%, `raw`: 66.06%, `swa_85`: 66.40%, `swa_90`: 66.53% |
| `r23_aug_p1p4_teacher_none_2g` | `power_s015`: 67.20%, `power_s02`: 67.23%, `power_s03`: 67.29%, `raw`: 67.45%, `swa_85`: 67.27%, `swa_90`: 67.26% |
| `r23_aug_stack_p1p4_server2g` | `power_s015`: 67.92%, `power_s02`: 67.82%, `power_s03`: 67.68%, `raw`: 67.69%, `swa_85`: 66.34%, `swa_90`: 67.16% |
| `r23_scale12h_distill_s8corr_4g` | `power_s010`: 80.00%, `power_s015`: 79.97%, `power_s02`: 79.99%, `power_s03`: 80.07%, `raw`: 80.01%, `swa_75`: 80.23%, `swa_85`: 80.43%, `swa_90`: 80.20% |
| `r23_scale12h_scratch_tnone_s8corr_4g` | `power_s010`: 77.71%, `power_s015`: 77.77%, `power_s02`: 77.72%, `power_s03`: 77.64%, `raw`: 77.86%, `swa_75`: 77.30%, `swa_85`: 77.22%, `swa_90`: 77.47% |
| `r23_tbptt_8plus8_server2g` | `power_s015`: 63.91%, `power_s02`: 63.83%, `power_s03`: 63.64%, `raw`: 63.65%, `swa_85`: 62.75%, `swa_90`: 63.37% |
| `r24_aug_c1_occluder_sweep_server2g` | `power_s015`: 68.54%, `power_s02`: 68.54%, `power_s03`: 68.44%, `raw`: 68.54%, `swa_85`: 68.04%, `swa_90`: 68.14% |
| `r24_aug_p1p4c1_teacher_none_2g` | `power_s015`: 66.43%, `power_s02`: 66.37%, `power_s03`: 65.69%, `raw`: 66.46%, `swa_85`: 65.59%, `swa_90`: 65.46% |
| `r24_aug_p4a_varstride_only_server2g` | `power_s015`: 65.92%, `power_s02`: 65.98%, `power_s03`: 65.86%, `raw`: 66.15%, `swa_85`: 65.84%, `swa_90`: 66.07% |
| `r25_arch_compmem_only_server2g` | `power_s015`: 67.70%, `power_s02`: 67.66%, `power_s03`: 67.45%, `raw`: 67.81%, `swa_85`: 66.78%, `swa_90`: 66.97% |
| `r25_arch_reidptr_server2g` | `power_s015`: 66.53%, `power_s02`: 66.49%, `power_s03`: 66.45%, `raw`: 66.37%, `swa_85`: 66.64%, `swa_90`: 66.39% |
| `r25_arch_reidptr_teacher_none_2g` | `power_s015`: 64.66%, `power_s02`: 64.71%, `power_s03`: 64.69%, `raw`: 64.70%, `swa_85`: 65.33%, `swa_90`: 64.69% |
| `r26_s2_448p_t8_ctrl_server2g` | `power_s015`: 70.61%, `power_s02`: 70.68%, `power_s03`: 70.82%, `raw`: 70.35%, `swa_85`: 70.75%, `swa_90`: 71.08% |
| `r26_s2_448p_tbptt8p8_server2g` | `power_s015`: 68.61%, `power_s02`: 68.61%, `power_s03`: 68.50%, `raw`: 68.67%, `swa_85`: 68.78%, `swa_90`: 68.51% |
| `r26_tnone_p1p4_boomerang25_2g` | `power_s015`: 65.66%, `power_s02`: 65.66%, `power_s03`: 65.52%, `raw`: 65.74%, `swa_85`: 64.94%, `swa_90`: 65.25% |
| `r27_s2_448p_lightaug_c1p4b_adapt_server2g` | `power_s015`: 68.82%, `power_s02`: 68.84%, `power_s03`: 68.88%, `raw`: 68.82%, `swa_85`: 69.25%, `swa_90`: 69.07% |
| `r27_s2_448p_selfkd_ttahflip_server2g` | `power_s015`: 69.55%, `power_s02`: 69.60%, `power_s03`: 69.45%, `raw`: 69.19%, `swa_85`: 69.36%, `swa_90`: 69.18% |
| `r27_tnone_p1_p4b_novarstride_2g` | `power_s015`: 66.31%, `power_s02`: 66.29%, `power_s03`: 66.26%, `raw`: 66.26%, `swa_85`: 66.34%, `swa_90`: 66.53% |
| `r28_s2_448p_c1_15_solo_server2g` | `power_s015`: 69.17%, `power_s02`: 69.21%, `power_s03`: 69.19%, `raw`: 69.12%, `swa_85`: 68.92%, `swa_90`: 69.06% |
| `r28_s2_448p_pure_gt_tnone_server2g` | `power_s015`: 69.64%, `power_s02`: 69.64%, `power_s03`: 69.67%, `raw`: 69.68%, `swa_85`: 69.60%, `swa_90`: 69.53% |
| `r28_tnone_p1p4_lookalike25_2g` | `power_s015`: 65.75%, `power_s02`: 65.62%, `power_s03`: 65.53%, `raw`: 65.88%, `swa_85`: 65.12%, `swa_90`: 65.28% |
| `r29_aug_lookalike25_server2g` | `power_s015`: 65.39%, `power_s02`: 65.58%, `power_s03`: 65.74%, `raw`: 65.61%, `swa_85`: 66.56%, `swa_90`: 66.37% |
| `r29_s2_448p_lookalike25_server2g` | `power_s015`: 68.65%, `power_s02`: 68.66%, `power_s03`: 68.78%, `raw`: 68.65%, `swa_85`: 68.70%, `swa_90`: 68.91% |
| `r29_tnone_p1p4_p3soft_2g` | `power_s015`: 67.37%, `power_s02`: 67.39%, `power_s03`: 67.10%, `raw`: 67.04%, `swa_85`: 66.55%, `swa_90`: 66.91% |
| `r2_drop40_768full` | `power_s02`: 35.55%, `power_s03`: 35.50%, `power_s05`: 35.47%, `raw`: 35.94%, `warmup_995`: 35.34% |
| `r2_drop50_512feat` | `power_s02`: 44.56%, `power_s03`: 44.58%, `power_s05`: 44.45%, `raw`: 44.38%, `warmup_995`: 44.16% |
| `r2_featonly512` | `power_s02`: 42.69%, `power_s03`: 42.69%, `power_s05`: 42.51%, `raw`: 42.67%, `warmup_995`: 42.19% |
| `r2_full512_decay` | `power_s02`: 38.02%, `power_s03`: 37.99%, `power_s05`: 37.95%, `raw`: 38.03%, `warmup_995`: 37.33% |
| `r2_hhha_feat512_srv` | `power_s02`: 47.93%, `power_s03`: 48.02%, `power_s05`: 48.17%, `raw`: 47.89%, `warmup_995`: 48.14% |
| `r2_hhha_lr12e4_ws` | `power_s02`: 35.15%, `power_s03`: 35.19%, `power_s05`: 35.13%, `raw`: 35.32%, `warmup_995`: 34.89% |
| `r2_vit5_feat512_srv` | `power_s02`: 44.31%, `power_s03`: 44.43%, `power_s05`: 44.32%, `raw`: 43.91%, `warmup_995`: 44.17% |
| `r30_s2_448p_lookalike10_server2g` | `power_s015`: 70.24%, `power_s02`: 70.23%, `power_s03`: 70.27%, `raw`: 70.24%, `swa_85`: 70.39%, `swa_90`: 70.06% |
| `r30_s2_448p_lr3e4_server2g` | `power_s015`: 70.47%, `power_s02`: 70.52%, `power_s03`: 70.53%, `raw`: 70.42%, `swa_85`: 70.74%, `swa_90`: 70.79% |
| `r30_tnone_p1p4_p3soft_gray05_2g` | `power_s015`: 65.12%, `power_s02`: 65.13%, `power_s03`: 65.03%, `raw`: 64.92%, `swa_85`: 65.44%, `swa_90`: 65.19% |
| `r31_w25_arch45_compic2_server2g` | `power_s015`: 68.05%, `power_s02`: 68.06%, `power_s03`: 68.16%, `raw`: 68.00%, `swa_85`: 67.56%, `swa_90`: 68.21% |
| `r31_w25_ctrl_s8corr_server2g` | `power_s015`: 67.72%, `power_s02`: 67.71%, `power_s03`: 67.76%, `raw`: 67.82%, `swa_85`: 67.64%, `swa_90`: 67.62% |
| `r31_w25_orthrope_tnone_p1p4p3_2g` | `power_s015`: 67.59%, `power_s02`: 67.50%, `power_s03`: 67.46%, `raw`: 67.43%, `swa_85`: 66.76%, `swa_90`: 67.58% |
| `r32_s2_448p_3h_champ12h_distill_4g` | `power_s015`: 79.97%, `power_s02`: 79.98%, `power_s03`: 79.96%, `raw`: 80.01%, `swa_85`: 80.07%, `swa_90`: 80.00% |
| `r32_s2_448p_3h_champ12h_tnone_4g` | `power_s015`: 77.96%, `power_s02`: 77.99%, `power_s03`: 77.93%, `raw`: 77.95%, `swa_85`: 77.72%, `swa_90`: 77.89% |
| `r32_w25_ctrl_s8corr_tnone_p1p4p3_2g` | `power_s015`: 67.89%, `power_s02`: 67.84%, `power_s03`: 68.05%, `raw`: 67.72%, `swa_85`: 67.84%, `swa_90`: 67.85% |
| `r32_w25_orthrope_server2g` | `power_s015`: 68.20%, `power_s02`: 68.19%, `power_s03`: 68.23%, `raw`: 68.13%, `swa_85`: 68.38%, `swa_90`: 68.37% |
| `r32_w25_s2_448p_compic2_ws_server2g` | `power_s015`: 68.99%, `power_s02`: 69.05%, `power_s03`: 69.14%, `raw`: 68.92%, `swa_85`: 69.55%, `swa_90`: 69.42% |
| `r33_w25_compic2_orthrope_seed43_server2g` | `power_s015`: 66.82%, `power_s02`: 66.74%, `power_s03`: 66.94%, `raw`: 67.34%, `swa_85`: 68.01%, `swa_90`: 67.26% |
| `r33_w25_compic2_orthrope_server2g` | `power_s015`: 67.00%, `power_s02`: 67.06%, `power_s03`: 67.03%, `raw`: 66.85%, `swa_85`: 67.03%, `swa_90`: 67.05% |
| `r33_w25_compic2_orthrope_tnone_p1p4p3_2g` | `power_s015`: 67.46%, `power_s02`: 67.47%, `power_s03`: 67.44%, `raw`: 67.49%, `swa_85`: 67.50%, `swa_90`: 67.29% |
| `r34_w25_compic2_orthrope_lr22e4_server2g` | `power_s015`: 68.19%, `power_s02`: 68.28%, `power_s03`: 68.48%, `raw`: 68.23%, `swa_85`: 68.04%, `swa_90`: 68.47% |
| `r34_w25_compic2_orthrope_p1p4_server2g` | `power_s015`: 68.04%, `power_s02`: 68.07%, `power_s03`: 68.36%, `raw`: 67.90%, `swa_85`: 68.49%, `swa_90`: 67.68% |
| `r34_w25_compic2_orthrope_tnone_lr22e4_2g` | `power_s015`: 66.41%, `power_s02`: 66.42%, `power_s03`: 66.37%, `raw`: 66.51%, `swa_85`: 66.20%, `swa_90`: 66.18% |
| `r35_s2_448p_cobasin_fork_distill_4g` | `power_s015`: 80.62%, `power_s02`: 80.56%, `power_s03`: 80.62%, `raw`: 80.54%, `swa_85`: 80.59%, `swa_90`: 80.57% |
| `r35_s2_448p_cobasin_fork_tnone_4g` | `power_s015`: 78.07%, `power_s02`: 78.06%, `power_s03`: 78.04%, `raw`: 78.08%, `swa_85`: 78.14%, `swa_90`: 78.02% |
| `r35_w25_compic2_orthrope_lr22e4_p1p4_p3soft_server2g` | `power_s015`: 67.03%, `power_s02`: 67.04%, `power_s03`: 67.07%, `raw`: 67.08%, `swa_85`: 66.70%, `swa_90`: 67.19% |
| `r35_w25_compic2_orthrope_lr22e4_p1p4_server2g` | `power_s015`: 66.96%, `power_s02`: 66.99%, `power_s03`: 67.19%, `raw`: 67.20%, `swa_85`: 68.02%, `swa_90`: 66.83% |
| `r35_w25_compic2_orthrope_tnone_lr18e4_selectmix_2g` | `power_s015`: 67.78%, `power_s02`: 67.95%, `power_s03`: 68.02%, `raw`: 68.06%, `swa_85`: 67.99%, `swa_90`: 67.89% |
| `r36_w26_compic2_orthrope_T10_p1p4_server2g` | `power_s015`: 65.84%, `power_s02`: 65.85%, `power_s03`: 65.86%, `raw`: 65.98%, `swa_85`: 65.38%, `swa_90`: 65.71% |
| `r36_w26_s2_448p_compic2_tnone_2g` | `power_s015`: 69.24%, `power_s02`: 69.23%, `power_s03`: 69.26%, `raw`: 69.31%, `swa_85`: 69.38%, `swa_90`: 69.22% |
| `r36_w26_s2_512p_compic2_lkp10_server2g` | `power_s015`: 68.19%, `power_s02`: 68.19%, `power_s03`: 68.15%, `raw`: 67.96%, `swa_85`: 68.41%, `swa_90`: 68.27% |
| `r36_w26_scale12h_distill_compic2_orthrope_4g` | `power_s015`: 79.99%, `power_s02`: 79.98%, `power_s03`: 80.00%, `raw`: 79.97%, `swa_85`: 80.02%, `swa_90`: 79.99% |
| `r36_w26_scale12h_tnone_compic2_orthrope_4g` | `power_s015`: 77.83%, `power_s02`: 77.83%, `power_s03`: 77.86%, `raw`: 77.81%, `swa_85`: 77.84%, `swa_90`: 77.91% |
| `r37_w26_s2_448p_compic2_from_p1p4_lkp10_server2g` | `power_s015`: 70.38%, `power_s02`: 70.39%, `power_s03`: 70.36%, `raw`: 70.44%, `swa_85`: 70.30%, `swa_90`: 70.39% |
| `r37_w26_s2_448p_compic2_lkp10_server2g` | `power_s015`: 69.27%, `power_s02`: 69.34%, `power_s03`: 69.38%, `raw`: 69.28%, `swa_85`: 69.67%, `swa_90`: 69.44% |
| `r37_w26_s3_512p_from448p_compic2_tnone_2g` | `power_s015`: 69.81%, `power_s02`: 69.83%, `power_s03`: 69.83%, `raw`: 69.80%, `swa_85`: 69.83%, `swa_90`: 69.88% |
| `r38_w26_canaryA_v4qa_compic2_tnone_2g` | `power_s015`: 66.69%, `power_s02`: 66.72%, `power_s03`: 66.56%, `raw`: 66.82%, `swa_85`: 66.84%, `swa_90`: 66.68% |
| `r38_w26_s2_448p_compic2_lkp00_server2g` | `power_s015`: 68.65%, `power_s02`: 68.70%, `power_s03`: 68.73%, `raw`: 68.75%, `swa_85`: 68.46%, `swa_90`: 69.01% |
| `r38_w26_s3_512p_from448p_compic2_lkp10_server2g` | `power_s015`: 69.12%, `power_s02`: 69.21%, `power_s03`: 69.10%, `raw`: 69.21%, `swa_85`: 69.15%, `swa_90`: 69.09% |
| `r39_w26_canaryA2_fixedqa_compic2_tnone_2g` | `power_s015`: 66.33%, `power_s02`: 66.21%, `power_s03`: 66.02%, `raw`: 66.31%, `swa_85`: 64.91%, `swa_90`: 65.04% |
| `r39_w26_s2_448p_compic2_lkp10_dist03_server2g` | `power_s015`: 68.72%, `power_s02`: 68.76%, `power_s03`: 68.83%, `raw`: 68.69%, `swa_85`: 68.96%, `swa_90`: 68.94% |
| `r39_w26_s2_448p_compic2_lkp10_mose30_server2g` | `power_s015`: 71.13%, `power_s02`: 71.16%, `power_s03`: 71.16%, `raw`: 71.11%, `swa_85`: 70.66%, `swa_90`: 71.15% |
| `r3_ha_interleaved` | `power_s02`: 41.51%, `power_s03`: 41.48%, `power_s05`: 41.44%, `raw`: 41.48%, `warmup_995`: 41.46% |
| `r3_hhaa_wide` | `power_s02`: 40.77%, `power_s03`: 40.74%, `power_s05`: 40.72%, `raw`: 40.50%, `warmup_995`: 40.46% |
| `r3_hhha_drop35_768feat_srv` | `power_s02`: 44.02%, `power_s03`: 43.97%, `power_s05`: 43.88%, `raw`: 43.91%, `warmup_995`: 43.74% |
| `r3_hhha_drop50_512feat_srv` | `power_s02`: 47.85%, `power_s03`: 47.83%, `power_s05`: 47.74%, `raw`: 48.00%, `warmup_995`: 47.69% |
| `r3_hhha_heavy` | `power_s02`: 41.00%, `power_s03`: 40.97%, `power_s05`: 41.04%, `raw`: 41.30%, `warmup_995`: 41.23% |
| `r3_hhha_lr6e4_drop50_ws` | `power_s02`: 48.37%, `power_s03`: 48.33%, `power_s05`: 48.18%, `raw`: 47.78%, `warmup_995`: 48.21% |
| `r3_vit5_ha_iso` | `power_s02`: 40.88%, `power_s03`: 40.91%, `power_s05`: 40.87%, `raw`: 40.59%, `warmup_995`: 40.69% |
| `r40_w26_ctrl_v3clean_compic2_lr22e4_server2g` | `power_s015`: 68.22%, `power_s02`: 68.19%, `power_s03`: 68.18%, `raw`: 68.34%, `swa_85`: 67.80%, `swa_90`: 68.16% |
| `r40_w26_ctrl_v3clean_compic2_tnone_2g` | `power_s015`: 66.67%, `power_s02`: 66.67%, `power_s03`: 66.74%, `raw`: 66.68%, `swa_85`: 66.78%, `swa_90`: 66.74% |
| `r40_w26_s2_448p_compic2_lkp10_mose35_server2g` | `power_s015`: 70.84%, `power_s02`: 70.80%, `power_s03`: 70.79%, `raw`: 70.59%, `swa_85`: 70.31%, `swa_90`: 70.14% |
| `r41_w26_s2_448p_compic2_lkp05_server2g` | `power_s015`: 69.92%, `power_s02`: 69.96%, `power_s03`: 70.12%, `raw`: 69.86%, `swa_85`: 70.77%, `swa_90`: 70.79% |
| `r41_w26_s2_448p_compic2_lkp10_mose30_mlr2e4_server2g` | `power_s015`: 70.71%, `power_s02`: 70.71%, `power_s03`: 70.73%, `raw`: 70.75%, `swa_85`: 70.22%, `swa_90`: 70.67% |
| `r41_w26_v4clean_base_compic2_tnone_2g` | `power_s015`: 67.12%, `power_s02`: 67.18%, `power_s03`: 67.12%, `raw`: 67.30%, `swa_85`: 67.34%, `swa_90`: 67.18% |
| `r42_w26_canaryB_pillara_full_compic2_tnone_2g` | `power_s015`: 64.74%, `power_s02`: 64.86%, `power_s03`: 65.11%, `raw`: 64.94%, `swa_85`: 65.99%, `swa_90`: 65.56% |
| `r42_w26_s2_448p_compic2_lkp05_mose30_cleanbase_server2g` | `power_s015`: 69.49%, `power_s02`: 69.54%, `power_s03`: 69.50%, `raw`: 69.43%, `swa_85`: 69.28%, `swa_90`: 69.63% |
| `r42_w26_s2_448p_compic2_lkp05_mose30_server2g` | `power_s015`: 70.77%, `power_s02`: 70.76%, `power_s03`: 70.68%, `raw`: 70.69%, `swa_85`: 70.08%, `swa_90`: 70.23% |
| `r43_w27_compic2_orthrope_lr22e4_cl1_server2g` | `power_s015`: 67.95%, `power_s02`: 68.03%, `power_s03`: 67.97%, `raw`: 67.94%, `swa_85`: 68.65%, `swa_90`: 68.52% |
| `r43_w27_s2_448p_3h_distill_compic2_4g` | `power_s015`: 80.52%, `power_s02`: 80.53%, `power_s03`: 80.53%, `raw`: 80.54%, `swa_85`: 80.59%, `swa_90`: 80.55% |
| `r43_w27_s2_448p_3h_tnone_compic2_4g` | `power_s015`: 79.13%, `power_s02`: 79.12%, `power_s03`: 79.14%, `raw`: 79.18%, `swa_85`: 79.30%, `swa_90`: 79.24% |
| `r43_w27_s2_448p_compic2_lkp05_mose30_server2g` | `power_s015`: 71.19%, `power_s02`: 71.27%, `power_s03`: 71.26%, `raw`: 71.12%, `swa_85`: 70.29%, `swa_90`: 71.27% |
| `r43_w27_v4clean_ctrl_compic2_tnone_2g` | `power_s015`: 65.93%, `power_s02`: 65.94%, `power_s03`: 66.19%, `raw`: 65.73%, `swa_85`: 66.61%, `swa_90`: 66.16% |
| `r44_w27_canaryC_wave12_compic2_tnone_2g` | `power_s015`: 66.03%, `power_s02`: 65.97%, `power_s03`: 65.89%, `raw`: 66.42%, `swa_85`: 65.62%, `swa_90`: 65.56% |
| `r44_w27_compic2_orthrope_lr22e4_cl0_server2g` | `power_s015`: 67.52%, `power_s02`: 67.49%, `power_s03`: 67.44%, `raw`: 67.92%, `swa_85`: 67.97%, `swa_90`: 67.43% |
| `r44_w27_s2_448p_compic2_lkp05_mose30_emp04_server2g` | `power_s015`: 70.94%, `power_s02`: 70.96%, `power_s03`: 70.95%, `raw`: 70.94%, `swa_85`: 70.99%, `swa_90`: 70.94% |
| `r45_w27_canaryB_pillara_full_compic2_tnone_2g` | `power_s015`: 66.21%, `power_s02`: 66.15%, `power_s03`: 66.18%, `raw`: 66.24%, `swa_85`: 65.96%, `swa_90`: 66.09% |
| `r45_w27_s2_448p_compic2_lkp05_mose30_emp04_cleanbase_server2g` | `power_s015`: 69.73%, `power_s02`: 69.79%, `power_s03`: 69.68%, `raw`: 69.65%, `swa_85`: 69.86%, `swa_90`: 69.84% |
| `r45_w27_s2_448p_compic2_lkp05_mose30_emp04_mlr25e4_server2g` | `power_s015`: 70.18%, `power_s02`: 70.15%, `power_s03`: 69.93%, `raw`: 70.28%, `swa_85`: 69.73%, `swa_90`: 69.82% |
| `r46_w27_canaryD0_v4qa_full_compic2_tnone_2g` | `power_s015`: 66.99%, `power_s02`: 67.07%, `power_s03`: 67.12%, `raw`: 67.09%, `swa_85`: 66.74%, `swa_90`: 67.06% |
| `r46_w27_s2_448p_1h2_forkB_tnone_compic2_4g` | `power_s015`: 79.16%, `power_s02`: 79.16%, `power_s03`: 79.16%, `raw`: 79.19%, `swa_85`: 79.05%, `swa_90`: 79.12% |
| `r46_w27_s2_448p_3h_puregt_from_distill_compic2_4g` | `power_s015`: 79.82%, `power_s02`: 79.83%, `power_s03`: 79.88%, `raw`: 79.73%, `swa_85`: 80.10%, `swa_90`: 80.00% |
| `r46_w27_s2_448p_compic2_lkp05_mose30_emp04_tnone_server2g` | `power_s015`: 70.22%, `power_s02`: 70.26%, `power_s03`: 70.35%, `raw`: 70.33%, `swa_85`: 70.30%, `swa_90`: 70.32% |
| `r46_w27_s2_448p_compic2_lkp05_mose30_emp05_cleanbase_server2g` | `power_s015`: 69.60%, `power_s02`: 69.59%, `power_s03`: 69.66%, `raw`: 69.61%, `swa_85`: 69.41%, `swa_90`: 69.90% |
| `r47_w27_canaryD_v4mega_qa_wave12_pc_compic2_tnone_2g` | `power_s015`: 66.39%, `power_s02`: 66.47%, `power_s03`: 66.54%, `raw`: 66.24%, `swa_85`: 66.54%, `swa_90`: 66.70% |
| `r47_w27_s2_448p_compic2_lkp05_mose30_emp04_T10_server2g` | `power_s015`: 70.23%, `power_s02`: 70.21%, `power_s03`: 70.11%, `raw`: 70.22%, `swa_85`: 69.24%, `swa_90`: 69.83% |
| `r47_w27_s2_448p_compic2_lkp05_mose30_emp04_kddrop25_cleanbase_server2g` | `power_s015`: 69.71%, `power_s02`: 69.82%, `power_s03`: 69.85%, `raw`: 69.71%, `swa_85`: 69.45%, `swa_90`: 69.95% |
| `r48_w27_s3_512p_1h5_puregt_from_soup_tnone_compic2_4g` | `power_s015`: 79.29%, `power_s02`: 79.29%, `power_s03`: 79.29%, `raw`: 79.30%, `swa_85`: 79.34%, `swa_90`: 79.29% |
| `r49_w28_canaryD2_v4mega_v2_moseprot_compic2_tnone_2g` | `power_s015`: 68.34%, `power_s02`: 68.34%, `power_s03`: 68.33%, `raw`: 68.33%, `swa_85`: 67.37%, `swa_90`: 68.07% |
| `r49_w28_s2_448p_1h_puregt_p1p2_from_distill_soup_4g` | `power_s015`: 80.71%, `power_s02`: 80.68%, `power_s03`: 80.68%, `raw`: 80.68%, `swa_85`: 80.51%, `swa_90`: 80.49% |
| `r49_w28_s2_448p_1h_puregt_p1p2_from_tnone_soup_4g` | `power_s015`: 79.04%, `power_s02`: 79.03%, `power_s03`: 79.05%, `raw`: 79.06%, `swa_85`: 79.08%, `swa_90`: 79.02% |
| `r49_w28_s2_448p_compic2_2ts_pin2_lkp05_mose30_emp04_cleanbase_server2g` | `power_s015`: 69.59%, `power_s02`: 69.59%, `power_s03`: 69.60%, `raw`: 69.53%, `swa_85`: 69.77%, `swa_90`: 69.82% |
| `r49_w28_s2_448p_compic2_reentry_lkp05_mose30_emp04_server2g` | `power_s015`: 70.10%, `power_s02`: 70.12%, `power_s03`: 70.15%, `raw`: 70.10%, `swa_85`: 70.31%, `swa_90`: 70.13% |
| `r4_ha_inter_lr6e4` | `power_s015`: 39.32%, `power_s02`: 39.34%, `power_s03`: 39.34%, `power_s05`: 39.22%, `raw`: 39.37%, `warmup_990`: 39.31% |
| `r4_hhaa2d1d_lr6e4` | `power_s015`: 47.44%, `power_s02`: 47.31%, `power_s03`: 47.22%, `power_s05`: 47.10%, `raw`: 47.11%, `warmup_990`: 47.12% |
| `r4_hhha_384x640_stop50_srv` | `power_s015`: 50.38%, `power_s02`: 50.36%, `power_s03`: 50.24%, `power_s05`: 50.01%, `raw`: 50.26%, `warmup_990`: 50.19% |
| `r4_hhha_512_stop65_srv` | `power_s015`: 50.28%, `power_s02`: 50.18%, `power_s03`: 50.18%, `power_s05`: 50.26%, `raw`: 50.52%, `warmup_990`: 50.21% |
| `r4_hhha_lr6e4` | `power_s015`: 40.25%, `power_s02`: 40.22%, `power_s03`: 40.15%, `power_s05`: 40.02%, `raw`: 40.41%, `warmup_990`: 40.10% |
| `r4_vit5_384x640_lr5e4_ws` | `power_s015`: 48.22%, `power_s02`: 48.29%, `power_s03`: 48.33%, `power_s05`: 48.38%, `raw`: 48.07%, `warmup_990`: 48.33% |
| `r4_vit5_lr6e4` | `power_s015`: 40.33%, `power_s02`: 40.37%, `power_s03`: 40.42%, `power_s05`: 40.29%, `raw`: 40.22%, `warmup_990`: 40.33% |
| `r50_w28_canaryE_v4mega_v2_savpw_fred_compic2_tnone_2g` | `power_s015`: 65.96%, `power_s02`: 65.92%, `power_s03`: 65.92%, `raw`: 65.71%, `swa_85`: 65.47%, `swa_90`: 65.48% |
| `r50_w28_s2_448p_compic2_occpw15_lkp05_mose30_emp04_server2g` | `power_s015`: 71.10%, `power_s02`: 71.14%, `power_s03`: 71.26%, `raw`: 71.02%, `swa_85`: 71.56%, `swa_90`: 71.43% |
| `r50_w28_s2_448p_compic2_reentry_occpw15_lkp05_mose30_emp04_cleanbase_server2g` | `power_s015`: 67.94%, `power_s02`: 68.30%, `power_s03`: 68.34%, `raw`: 67.95%, `swa_85`: 68.27%, `swa_90`: 68.39% |
| `r50_w28_scale12h_v4mega_v2_distill_compic2_orthrope_4g` | `power_s015`: 80.66%, `power_s02`: 80.65%, `power_s03`: 80.67%, `raw`: 80.61%, `swa_85`: 80.89%, `swa_90`: 80.78% |
| `r50_w28_scale12h_v4mega_v2_tnone_compic2_orthrope_4g` | `power_s015`: 78.45%, `power_s02`: 78.39%, `power_s03`: 78.45%, `raw`: 78.76%, `swa_85`: 77.91%, `swa_90`: 78.40% |
| `r51_w28_canaryE1_v4mega_v2_savpw_only_compic2_tnone_2g` | `power_s015`: 68.30%, `power_s02`: 68.21%, `power_s03`: 68.06%, `raw`: 68.09%, `swa_85`: 67.25%, `swa_90`: 67.53% |
| `r51_w28_canaryF_v4mega_v2_wave3a_compic2_tnone_2g` | `power_s015`: 67.34%, `power_s02`: 67.36%, `power_s03`: 67.35%, `raw`: 67.49%, `swa_85`: 67.06%, `swa_90`: 67.43% |
| `r51_w28_s2_448p_v4mega_v2_compic2_lkp05_moseprot_emp04_cleanbase_server2g` | `power_s015`: 68.97%, `power_s02`: 68.98%, `power_s03`: 69.00%, `raw`: 68.95%, `swa_85`: 68.83%, `swa_90`: 68.96% |
| `r51_w28_s2_448p_v4mega_v2_compic2_lkp05_moseprot_emp04_server2g` | `power_s015`: 69.99%, `power_s02`: 70.02%, `power_s03`: 70.09%, `raw`: 69.93%, `swa_85`: 70.20%, `swa_90`: 70.21% |
| `r52_w28_canaryF2_v4mega_v2_wave3full_compic2_tnone_2g` | `power_s015`: 65.88%, `power_s02`: 65.88%, `power_s03`: 65.83%, `raw`: 66.04%, `swa_85`: 65.47%, `swa_90`: 65.21% |
| `r52_w29_s2_448p_compic2_p1_ddpsync_tau2_ohemvis_iou05_gn05_server2g` | `power_s015`: 71.55%, `power_s02`: 71.57%, `power_s03`: 71.57%, `raw`: 71.52%, `swa_85`: 71.68%, `swa_90`: 71.87% |
| `r52_w29_s2_448p_compic2_p2_reentry_aux005_lrx5_cleanbase_server2g` | `power_s015`: 68.85%, `power_s02`: 68.84%, `power_s03`: 68.82%, `raw`: 68.81%, `swa_85`: 68.77%, `swa_90`: 68.73% |
| `r53_w29_s1_384p_v4mega_v2_p1_compic2_tnone_2g` | `power_s015`: 68.09%, `power_s02`: 68.02%, `power_s03`: 68.07%, `raw`: 68.12%, `swa_85`: 67.89%, `swa_90`: 67.97% |
| `r53_w29_s2_448p_compic2_p1_ddpsync_tau2_ohemvis_iou05_gn05_cleanbase_server2g` | `power_s015`: 69.94%, `power_s02`: 70.23%, `power_s03`: 69.93%, `raw`: 69.86%, `swa_85`: 70.32%, `swa_90`: 70.02% |
| `r53_w29_s2_448p_compic2_p1_dicevis_server2g` | `power_s015`: 70.87%, `power_s02`: 70.88%, `power_s03`: 70.90%, `raw`: 70.84%, `swa_85`: 70.92%, `swa_90`: 71.21% |
| `r54_w29_s1_384p_v4mega_v2_p1_dicevis_compic2_tnone_2g` | `power_s015`: 68.44%, `power_s02`: 68.46%, `power_s03`: 68.49%, `raw`: 68.30%, `swa_85`: 68.12%, `swa_90`: 68.63% |
| `r54_w29_s2_448p_compic2_p1_dicevis_cleanbase_server2g` | `power_s015`: 69.61%, `power_s02`: 69.63%, `power_s03`: 69.66%, `raw`: 69.57%, `swa_85`: 69.64%, `swa_90`: 69.76% |
| `r54_w29_s2_448p_compic2_p1_dicevis_p3_bndft_server2g` | `power_s015`: 71.29%, `power_s02`: 71.33%, `power_s03`: 71.21%, `raw`: 71.21%, `swa_85`: 71.18%, `swa_90`: 71.27% |
| `r55_w29_canaryF2v2_v4mega_v2_wave3full_p1p4_dicevis_compic2_tnone_2g` | `power_s015`: 68.78%, `power_s02`: 68.05%, `power_s03`: 67.88%, `raw`: 68.26%, `swa_85`: 67.84%, `swa_90`: 67.62% |
| `r55_w29_s2_448p_compic2_p1_dicevis_emp030_server2g` | `power_s015`: 71.84%, `power_s02`: 71.82%, `power_s03`: 71.78%, `raw`: 71.72%, `swa_85`: 71.40%, `swa_90`: 71.74% |
| `r55_w29_s2_448p_compic2_p1_dicevis_emp050_server2g` | `power_s015`: 71.30%, `power_s02`: 71.31%, `power_s03`: 71.28%, `raw`: 71.29%, `swa_85`: 70.64%, `swa_90`: 71.16% |
| `r56_w29_canaryF3_v4mega_v2_w3full_capped5pct_p1p4_dicevis_compic2_tnone_2g` | `power_s015`: 67.79%, `power_s02`: 67.94%, `power_s03`: 67.77%, `raw`: 68.16%, `swa_85`: 67.76%, `swa_90`: 67.77% |
| `r56_w29_s2_448p_compic2_p1_dicevis_occiou000_server2g` | `power_s015`: 71.51%, `power_s02`: 71.36%, `power_s03`: 71.33%, `raw`: 71.47%, `swa_85`: 70.50%, `swa_90`: 71.16% |
| `r56_w29_s2_448p_compic2_p1_dicevis_occiou025_server2g` | `power_s015`: 70.87%, `power_s02`: 70.87%, `power_s03`: 70.84%, `raw`: 70.85%, `swa_85`: 70.77%, `swa_90`: 70.90% |
| `r57_w29_s1_384p_v4mega_v2_p1_dicevis_emp040_compic2_tnone_2g` | `power_s015`: 68.81%, `power_s02`: 69.05%, `power_s03`: 69.18%, `raw`: 68.92%, `swa_85`: 68.46%, `swa_90`: 69.13% |
| `r57_w29_s2_448p_compic2_p1_dicevis_occiou075_server2g` | `power_s015`: 70.98%, `power_s02`: 71.01%, `power_s03`: 71.20%, `raw`: 71.00%, `swa_85`: 71.36%, `swa_90`: 71.22% |
| `r57_w29_s2_448p_compic2_p1_dicevis_tau45_server2g` | `power_s015`: 71.94%, `power_s02`: 71.91%, `power_s03`: 71.83%, `raw`: 71.95%, `swa_85`: 70.68%, `swa_90`: 71.77% |
| `r58_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_compic2_tnone_2g` | `power_s015`: 69.55%, `power_s02`: 69.56%, `power_s03`: 69.60%, `raw`: 69.55%, `swa_85`: 69.16%, `swa_90`: 69.45% |
| `r58_w29_s2_448p_compic2_p1_dicevis_tau325_server2g` | `power_s015`: 70.67%, `power_s02`: 70.76%, `power_s03`: 70.78%, `raw`: 70.49%, `swa_85`: 70.58%, `swa_90`: 71.04% |
| `r58_w29_s2_448p_compic2_p1_dicevis_tau45_cleanbase_server2g` | `power_s015`: 70.25%, `power_s02`: 70.31%, `power_s03`: 70.40%, `raw`: 70.24%, `swa_85`: 69.98%, `swa_90`: 70.48% |
| `r59_w29_s1_384p_v4mega_v2_p1_dicevis_emp010_compic2_tnone_2g` | `power_s015`: 69.06%, `power_s02`: 69.06%, `power_s03`: 68.95%, `raw`: 69.12%, `swa_85`: 68.47%, `swa_90`: 68.89% |
| `r59_w29_s2_448p_3h_puregt_p1_dicevis_tau45_from_r50distill_4g` | `power_s015`: 81.46%, `power_s02`: 81.45%, `power_s03`: 81.45%, `raw`: 81.48%, `swa_85`: 81.48%, `swa_90`: 81.48% |
| `r59_w29_s2_448p_3h_tnone_p1_dicevis_tau45_from_r50zt_4g` | `power_s015`: 79.47%, `power_s02`: 79.50%, `power_s03`: 79.54%, `raw`: 79.39%, `swa_85`: 79.60%, `swa_90`: 79.52% |
| `r5_champ_hhha_4g` | `power_s015`: 57.77%, `power_s02`: 57.90%, `power_s03`: 57.79%, `power_s05`: 57.57%, `raw`: 57.63%, `warmup_990`: 57.78% |
| `r5_champ_vit5_4g` | `power_s015`: 57.12%, `power_s02`: 57.14%, `power_s03`: 57.11%, `power_s05`: 56.97%, `raw`: 57.31%, `warmup_990`: 57.12% |
| `r5_hhha_ult_srv` | `power_s015`: 51.30%, `power_s02`: 51.23%, `power_s03`: 51.18%, `power_s05`: 51.13%, `raw`: 51.35%, `warmup_990`: 51.17% |
| `r5_hhha_ult_stop80_ws` | `power_s015`: 48.65%, `power_s02`: 48.67%, `power_s03`: 48.70%, `power_s05`: 48.88%, `raw`: 48.63%, `warmup_990`: 48.74% |
| `r5_vit5_ult_srv` | `power_s015`: 48.45%, `power_s02`: 48.66%, `power_s03`: 48.76%, `power_s05`: 48.76%, `raw`: 48.70%, `warmup_990`: 48.75% |
| `r60_w29_canaryG_v5mega_p1p4_dicevis_emp020_compic2_tnone_2g` | `power_s015`: 69.06%, `power_s02`: 68.97%, `power_s03`: 68.97%, `raw`: 69.12%, `swa_85`: 69.01%, `swa_90`: 68.85% |
| `r60_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_cleanbase_server2g` | `power_s015`: 70.39%, `power_s02`: 70.43%, `power_s03`: 70.46%, `raw`: 70.34%, `swa_85`: 70.07%, `swa_90`: 70.59% |
| `r60_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_server2g` | `power_s015`: 71.24%, `power_s02`: 71.42%, `power_s03`: 71.41%, `raw`: 71.38%, `swa_85`: 70.93%, `swa_90`: 71.33% |
| `r61_w30_s1_384p_v4mega_v2_p1_dicevis_emp020_rgbm11_compic2_tnone_2g` | `power_s015`: 68.90%, `power_s02`: 68.84%, `power_s03`: 68.82%, `raw`: 69.15%, `swa_85`: 69.05%, `swa_90`: 68.76% |
| `r61_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_occw005_server2g` | `power_s015`: 70.68%, `power_s02`: 70.85%, `power_s03`: 71.19%, `raw`: 70.50%, `swa_85`: 71.37%, `swa_90`: 71.45% |
| `r61_w30_s2_448p_compic2_p1_dicevis_tau60_cleanbase_server2g` | `power_s015`: 69.77%, `power_s02`: 69.79%, `power_s03`: 69.80%, `raw`: 69.67%, `swa_85`: 69.60%, `swa_90`: 69.80% |
| `r62_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_compic2_tnone_2g` | `power_s015`: 69.53%, `power_s02`: 69.38%, `power_s03`: 69.32%, `raw`: 69.50%, `swa_85`: 69.12%, `swa_90`: 69.31% |
| `r62_w29_s2_448p_1h5_forkB_p1_dicevis_tau45_from_r59distill_4g` | `power_s015`: 81.46%, `power_s02`: 81.47%, `power_s03`: 81.47%, `raw`: 81.48%, `swa_85`: 81.57%, `swa_90`: 81.49% |
| `r62_w29_s2_448p_compic2_p1_dicevis_tau45_emp030_server2g` | `power_s015`: 70.69%, `power_s02`: 70.71%, `power_s03`: 70.68%, `raw`: 70.68%, `swa_85`: 70.65%, `swa_90`: 70.81% |
| `r62_w29_s2_448p_compic2_p1_dicevis_tau45_gneg00_cleanbase_server2g` | `power_s015`: 70.18%, `power_s02`: 70.20%, `power_s03`: 70.25%, `raw`: 70.13%, `swa_85`: 70.16%, `swa_90`: 70.26% |
| `r63_w29_s1_384p_v4mega_v2_p05void_p1p4_dicevis_emp020_tau45_compic2_tnone_2g` | `power_s015`: 67.83%, `power_s02`: 67.84%, `power_s03`: 67.77%, `raw`: 67.86%, `swa_85`: 67.69%, `swa_90`: 67.83% |
| `r63_w29_s2_448p_2h_tnone_p1_dicevis_tau45_s4201_from_r50zt_4g` | `power_s015`: 78.91%, `power_s02`: 78.87%, `power_s03`: 78.96%, `raw`: 78.94%, `swa_85`: 79.07%, `swa_90`: 79.04% |
| `r63_w29_s2_448p_compic2_p1_dicevis_tau45_mlr4e4_server2g` | `power_s015`: 71.76%, `power_s02`: 71.63%, `power_s03`: 71.31%, `raw`: 71.74%, `swa_85`: 70.04%, `swa_90`: 71.16% |
| `r63_w29_s2_448p_compic2_p1_dicevis_tau45_mose35_cleanbase_server2g` | `power_s015`: 69.77%, `power_s02`: 69.74%, `power_s03`: 69.64%, `raw`: 69.76%, `swa_85`: 69.75%, `swa_90`: 69.65% |
| `r64_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_wsdlin_compic2_tnone_2g` | `power_s015`: 68.60%, `power_s02`: 68.55%, `power_s03`: 68.54%, `raw`: 68.79%, `swa_85`: 68.24%, `swa_90`: 68.31% |
| `r64_w29_s2_448p_3h_distill_p1_dicevis_tau45_s1337_from_r50distill_4g` | `power_s015`: 82.13%, `power_s02`: 82.14%, `power_s03`: 82.10%, `raw`: 82.12%, `swa_85`: 82.03%, `swa_90`: 81.79% |
| `r64_w29_s2_448p_compic2_p1_dicevis_tau45_maxobj5_server2g` | `power_s015`: 70.88%, `power_s02`: 70.90%, `power_s03`: 70.91%, `raw`: 70.83%, `swa_85`: 70.63%, `swa_90`: 70.95% |
| `r64_w29_s2_448p_compic2_p1_dicevis_tau45_tcd15_vdeg10_cleanbase_server2g` | `power_s015`: 69.57%, `power_s02`: 69.34%, `power_s03`: 69.52%, `raw`: 69.40%, `swa_85`: 69.63%, `swa_90`: 69.84% |
| `r65_w31_s1_384p_v4mega_v2_p1_sensvis_objptr_gpeak_reapp20_compic2_tnone_2g` | `power_s015`: 68.66%, `power_s02`: 68.66%, `power_s03`: 68.68%, `raw`: 68.80%, `swa_85`: 68.59%, `swa_90`: 68.79% |
| `r65_w31_s2_448p_compic2_p1_dicevis_tau45_normuon95_wdlin_cleanbase_server2g` | `power_s015`: 69.94%, `power_s02`: 69.95%, `power_s03`: 69.97%, `raw`: 69.94%, `swa_85`: 69.47%, `swa_90`: 69.99% |
| `r65_w31_s2_448p_compic2_qmk2_p1_dicevis_tau45_server2g` | `power_s015`: 69.48%, `power_s02`: 69.42%, `power_s03`: 69.34%, `raw`: 69.55%, `swa_85`: 69.86%, `swa_90`: 69.07% |
| `r66_w29_canaryG2_v5mega_nop05halo_p1p4_dicevis_emp020_tau45_compic2_tnone_2g` | `power_s015`: 68.37%, `power_s02`: 68.39%, `power_s03`: 68.07%, `raw`: 68.42%, `swa_85`: 67.75%, `swa_90`: 67.74% |
| `r66_w29_s2_448p_compic2_p1_dicevis_tau45_gclip5_cleanbase_server2g` | `power_s015`: 69.88%, `power_s02`: 69.74%, `power_s03`: 69.75%, `raw`: 69.52%, `swa_85`: 69.66%, `swa_90`: 69.82% |
| `r66_w29_scale12h_v4mega_v2_tnone_p1_dicevis_emp020_tau45_compic2_orthrope_4g` | `power_s015`: 80.05%, `power_s02`: 79.94%, `power_s03`: 79.93%, `raw`: 80.13%, `swa_85`: 80.19%, `swa_90`: 79.75% |
| `r66_w31_s2_448p_compic2_p1_dicevis_tau45_gpeak_ptrstr2_ptrlr3_server2g` | `power_s015`: 70.91%, `power_s02`: 70.84%, `power_s03`: 70.82%, `raw`: 70.86%, `swa_85`: 70.57%, `swa_90`: 70.64% |
| `r67_w32_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_objxfix_compic2_tnone_2g` | `power_s015`: 69.74%, `power_s02`: 69.78%, `power_s03`: 69.67%, `raw`: 69.66%, `swa_85`: 68.83%, `swa_90`: 69.33% |
| `r68_w29_canaryH_v4plus_w4t1_pchard_p1p4_dicevis_emp020_tau45_compic2_tnone_2g` | `power_s015`: 68.62%, `power_s02`: 68.59%, `power_s03`: 68.63%, `raw`: 68.57%, `swa_85`: 68.82%, `swa_90`: 68.65% |
| `r68_w29_s2_448p_compic2_p1_dicevis_tau45_tstop25_server2g` | `power_s015`: 71.46%, `power_s02`: 71.52%, `power_s03`: 71.61%, `raw`: 71.10%, `swa_85`: 71.45%, `swa_90`: 72.03% |
| `r68_w29_s2_512p_compic2_p1_dicevis_tau45_cleanbase_server2g` | `power_s015`: 69.99%, `power_s02`: 69.98%, `power_s03`: 69.97%, `raw`: 70.02%, `swa_85`: 70.16%, `swa_90`: 70.00% |
| `r68_w29_scale12h_v4mega_v2_distill_p1_dicevis_emp020_tau45_compic2_orthrope_4g` | `power_s015`: 81.85%, `power_s02`: 81.89%, `power_s03`: 81.92%, `raw`: 81.84%, `swa_85`: 81.84%, `swa_90`: 81.81% |
| `r69_w33_p1a_hhaa4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `power_s015`: 66.91%, `power_s02`: 66.92%, `power_s03`: 66.82%, `raw`: 66.75%, `swa_85`: 67.08%, `swa_90`: 66.98% |
| `r69_w33_p1b_s2detail_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `power_s015`: 67.99%, `power_s02`: 68.04%, `power_s03`: 68.12%, `raw`: 67.77%, `swa_85`: 68.14%, `swa_90`: 68.21% |
| `r69_w33_p2_seqcarry8p8_t2ts_drop10_s2_448p_compic2_p1_dicevis_tau45_server2g` | `power_s015`: 70.82%, `power_s02`: 70.70%, `power_s03`: 70.95%, `raw`: 70.73%, `swa_85`: 71.21%, `swa_90`: 71.08% |
| `r6_3stage_memkd_occ_ws` | `power_s015`: 46.93%, `power_s02`: 46.85%, `power_s03`: 46.87%, `power_s05`: 46.92%, `raw`: 46.94%, `warmup_990`: 46.93% |
| `r6_base_hhha` | `power_s015`: 45.29%, `power_s02`: 45.32%, `power_s03`: 45.30%, `power_s05`: 45.30%, `raw`: 45.65%, `warmup_990`: 45.32% |
| `r6_dual_dinov2_srv` | `power_s015`: 49.42%, `power_s02`: 49.38%, `power_s03`: 49.30%, `power_s05`: 49.18%, `raw`: 49.24%, `warmup_990`: 49.25% |
| `r6_muon_wsd_srv` | `power_s015`: 58.26%, `power_s02`: 58.22%, `power_s03`: 58.12%, `power_s05`: 58.23%, `raw`: 58.57%, `swa_stage2`: 57.73%, `warmup_990`: 58.11% |
| `r6_vit5_convstem_hhha` | `power_s015`: 45.39%, `power_s02`: 45.32%, `power_s03`: 45.24%, `power_s05`: 45.04%, `raw`: 45.85%, `warmup_990`: 45.13% |
| `r6_vit5_hhha_iso` | `power_s015`: 48.65%, `power_s02`: 48.60%, `power_s03`: 48.58%, `power_s05`: 48.16%, `raw`: 48.31%, `warmup_990`: 48.41% |
| `r6_vit5_resformer_hhha` | `power_s015`: 43.93%, `power_s02`: 43.99%, `power_s03`: 44.05%, `power_s05`: 44.06%, `raw`: 44.06%, `warmup_990`: 44.05% |
| `r70_w29_s1_384p_v4mega_v2_skd_zt3fam_w050_t20_tstop50_tnone_2g` | `power_s015`: 67.91%, `power_s02`: 67.88%, `power_s03`: 67.83%, `raw`: 67.95%, `swa_85`: 67.43%, `swa_90`: 67.76% |
| `r70_w29_s2_448p_skd_dist4fam_ttahflip_w050_t20_tstop50_tnone_server2g` | `power_s015`: 70.44%, `power_s02`: 70.46%, `power_s03`: 70.45%, `raw`: 70.46%, `swa_85`: 70.50%, `swa_90`: 70.42% |
| `r70_w29_s2_448p_skd_dist4fam_w050_t20_tstop50_tnone_server2g` | `power_s015`: 71.21%, `power_s02`: 71.21%, `power_s03`: 71.13%, `raw`: 71.26%, `swa_85`: 71.09%, `swa_90`: 71.14% |
| `r71_w34_p1_gaga4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `power_s015`: 69.37%, `power_s02`: 69.38%, `power_s03`: 69.30%, `raw`: 69.49%, `swa_85`: 69.50%, `swa_90`: 69.48% |
| `r71_w34_p1p2_gaga4_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `power_s015`: 68.15%, `power_s02`: 68.06%, `power_s03`: 67.92%, `raw`: 68.25%, `swa_85`: 67.81%, `swa_90`: 67.80% |
| `r71_w34_p2_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `power_s015`: 67.82%, `power_s02`: 67.79%, `power_s03`: 67.88%, `raw`: 67.92%, `swa_85`: 67.44%, `swa_90`: 67.39% |
| `r72_w29_ctrl_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `power_s015`: 68.24%, `power_s02`: 68.18%, `power_s03`: 68.18%, `raw`: 68.44%, `swa_85`: 68.20%, `swa_90`: 67.94% |
| `r72_w34_p2_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `power_s015`: 67.51%, `power_s02`: 67.56%, `power_s03`: 67.49%, `raw`: 67.38%, `swa_85`: 67.31%, `swa_90`: 67.45% |
| `r72_w34_p3p2_gaga4_s8hg_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g` | `power_s015`: 68.02%, `power_s02`: 68.19%, `power_s03`: 68.12%, `raw`: 67.98%, `swa_85`: 67.99%, `swa_90`: 68.14% |
| `r73_w35_p1_worep_chroncd30_s2_448p_compic2_p1_dicevis_tau45_server2g` | `power_s015`: 70.53%, `power_s02`: 70.53%, `power_s03`: 70.51%, `raw`: 70.56%, `swa_85`: 70.09%, `swa_90`: 70.28% |
| `r73_w35_p1p2_worep_chroncd30_lwspread30_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `power_s015`: 68.30%, `power_s02`: 68.29%, `power_s03`: 68.29%, `raw`: 68.29%, `swa_85`: 68.24%, `swa_90`: 68.28% |
| `r73_w35_p2_lwspread30_s2_448p_compic2_p1_dicevis_tau45_server2g` | `power_s015`: 69.55%, `power_s02`: 69.56%, `power_s03`: 69.56%, `raw`: 69.51%, `swa_85`: 69.72%, `swa_90`: 69.65% |
| `r74_w29_costaper30_60_s2_448p_compic2_p1_dicevis_tau45_server2g` | `power_s015`: 71.59%, `power_s02`: 71.62%, `power_s03`: 71.61%, `raw`: 71.53%, `swa_85`: 71.02%, `swa_90`: 71.62% |
| `r74_w35_worep_only_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g` | `power_s015`: 67.94%, `power_s02`: 67.99%, `power_s03`: 68.01%, `raw`: 67.93%, `swa_85`: 68.12%, `swa_90`: 68.11% |
| `r74_w35_worep_only_s2_448p_compic2_p1_dicevis_tau45_server2g` | `power_s015`: 71.01%, `power_s02`: 70.96%, `power_s03`: 70.98%, `raw`: 71.05%, `swa_85`: 71.00%, `swa_90`: 71.14% |
| `r75_w29_s2_448p_3h_tnone_p1_dicevis_tau45_from_r66zt_4g` | `power_s015`: 80.87%, `power_s02`: 80.88%, `power_s03`: 80.91%, `raw`: 80.88%, `swa_85`: 80.90%, `swa_90`: 80.82% |
| `r75_w29_s2_448p_3h_tnone_p1_dicevis_tau45_s4201_from_r66zt_2g` | `power_s015`: 79.81%, `power_s02`: 79.78%, `power_s03`: 79.77%, `raw`: 79.92%, `swa_85`: 79.69%, `swa_90`: 79.73% |
| `r75_w29_s2_448p_3h_tnone_v4mega_v2_p1_dicevis_tau45_s1337_from_r66zt_server2g` | `power_s015`: 80.60%, `power_s02`: 80.60%, `power_s03`: 80.62%, `raw`: 80.59%, `swa_85`: 80.55%, `swa_90`: 80.53% |
| `r75_w29_s2_448p_45m_tnone_p1_dicevis_emp020_tau45_s777_from_r66zt_server2g` | `power_s015`: 80.00%, `power_s02`: 80.06%, `power_s03`: 80.05%, `raw`: 79.99%, `swa_85`: 80.09%, `swa_90`: 80.05% |
| `r76_w29_s2_448p_3h_distill_p1_dicevis_tau45_s1337_from_r68distill_server2g` | `power_s015`: 82.86%, `power_s02`: 82.85%, `power_s03`: 82.85%, `raw`: 82.84%, `swa_85`: 82.88%, `swa_90`: 82.84% |
| `r76_w29_s2_448p_3h_distill_p1_dicevis_tau45_s4201_from_r68distill_4g` | `power_s015`: 82.46%, `power_s02`: 82.46%, `power_s03`: 82.46%, `raw`: 82.48%, `swa_85`: 82.83%, `swa_90`: 82.49% |
| `r76_w29_s2_448p_3h_puregt_p1_dicevis_tau45_from_r68distill_4g` | `power_s015`: 83.55%, `power_s02`: 83.55%, `power_s03`: 83.55%, `raw`: 83.55%, `swa_85`: 83.55%, `swa_90`: 83.55% |
| `r76_w29_s2_448p_3h_puregt_v4mega_v2_p1_dicevis_tau45_s777_from_r68distill_server2g` | `power_s015`: 81.92%, `power_s02`: 81.82%, `power_s03`: 81.93%, `raw`: 81.94%, `swa_85`: 81.90%, `swa_90`: 81.94% |
| `r77_w29_s1_384p_45m_v6_mega_clean_ws2g` | `power_s015`: 67.93%, `power_s02`: 67.94%, `power_s03`: 68.01%, `raw`: 67.95%, `swa_85`: 67.97%, `swa_90`: 68.07% |
| `r78_w36p3_s2_448p_3h_puregt_decoupled_clip_from_r68_4g` | `power_s015`: 83.59%, `power_s02`: 83.59%, `power_s03`: 83.42%, `raw`: 83.59%, `swa_85`: 83.51%, `swa_90`: 83.46% |
| `r79_w36p2_s1_384p_45m_vispre_occ015_zbias_server2g` | `power_s015`: 67.81%, `power_s02`: 67.78%, `power_s03`: 67.67%, `raw`: 68.08%, `swa_85`: 67.51%, `swa_90`: 67.41% |
| `r7_adamw_wsd_srv` | `power_s015`: 53.85%, `power_s02`: 53.79%, `power_s03`: 53.73%, `raw`: 53.84%, `swa_85`: 53.26%, `swa_90`: 52.79% |
| `r7_hhha_base_muon` | `power_s015`: 53.60%, `power_s02`: 53.76%, `power_s03`: 54.29%, `raw`: 52.83%, `swa_85`: 54.79%, `swa_90`: 54.34% |
| `r7_hhha_memv2_muon` | `power_s015`: 50.08%, `power_s02`: 50.29%, `power_s03`: 50.54%, `raw`: 49.51%, `swa_85`: 50.62%, `swa_90`: 50.56% |
| `r7_muon_lr9e4_wsd_srv` | `power_s015`: 61.98%, `power_s02`: 61.94%, `power_s03`: 62.01%, `raw`: 62.34%, `swa_85`: 61.88%, `swa_90`: 61.97% |
| `r7_muon_wsd_lightdinov2_ws` | `power_s015`: 56.77%, `power_s02`: 56.81%, `power_s03`: 56.80%, `raw`: 56.85%, `swa_85`: 56.70%, `swa_90`: 56.94% |
| `r7_vit5_hhha_iso_muon` | `power_s015`: 51.42%, `power_s02`: 51.38%, `power_s03`: 51.01%, `raw`: 51.28%, `swa_85`: 50.63%, `swa_90`: 50.68% |
| `r7_vit5_hhha_memv2_muon` | `power_s015`: 44.77%, `power_s02`: 44.91%, `power_s03`: 45.16%, `raw`: 44.65%, `swa_85`: 45.58%, `swa_90`: 45.83% |
| `r80_w36p1_s2_448p_3h_distill_lovasz025_s4201_from_r68_4g` | `power_s015`: 81.01%, `power_s02`: 81.06%, `power_s03`: 81.09%, `raw`: 80.73%, `swa_85`: 80.72%, `swa_90`: 80.72% |
| `r81_w36p1_s1_384p_45m_lovasz025_server2g` | `power_s015`: 67.28%, `power_s02`: 67.11%, `power_s03`: 67.11%, `raw`: 66.95%, `swa_85`: 66.73%, `swa_90`: 66.97% |
| `r81_w36p2_s2_448p_3h_distill_vispre_occ015_zbias_s4201_from_r68_4g` | `power_s015`: 83.41%, `power_s02`: 83.41%, `power_s03`: 83.41%, `raw`: 83.40%, `swa_85`: 83.39%, `swa_90`: 83.40% |
| `r81_w36p2_s2_448p_3h_puregt_vispre_occ015_zbias_s42_from_r68_4g` | `power_s015`: 83.41%, `power_s02`: 83.39%, `power_s03`: 83.42%, `raw`: 83.42%, `swa_85`: 83.32%, `swa_90`: 83.38% |
| `r82_w29_s1_384p_45m_v6b_pillarb_cured_ws2g` | `power_s015`: 68.11%, `power_s02`: 68.06%, `power_s03`: 68.07%, `raw`: 68.23%, `swa_85`: 67.96%, `swa_90`: 67.89% |
| `r83_w36p2_s2_448p_3h_tnone_vispre_occ015_zbias_s4201_from_r66zt_2g` | `power_s015`: 80.21%, `power_s02`: 80.12%, `power_s03`: 80.16%, `raw`: 80.10%, `swa_85`: 80.27%, `swa_90`: 80.24% |
| `r83_w36p3_s1_384p_45m_decoupled_clip_server2g` | `power_s015`: 67.45%, `power_s02`: 67.39%, `power_s03`: 67.39%, `raw`: 67.55%, `swa_85`: 67.85%, `swa_90`: 67.16% |
| `r84_w37p1a_s1_384p_45m_w36p2_objcross015_server2g` | `power_s015`: 67.55%, `power_s02`: 67.56%, `power_s03`: 67.45%, `raw`: 67.58%, `swa_85`: 67.35%, `swa_90`: 67.25% |
| `r84_w37p1b_s2_448p_3h_distill_w36p2_sibfp025_s4201_from_r68_4g` | `power_s015`: 83.39%, `power_s02`: 83.38%, `power_s03`: 83.38%, `raw`: 83.40%, `swa_85`: 83.44%, `swa_90`: 83.45% |
| `r84_w37p2a_s2_448p_3h_puregt_w36p2_iouswap025_s42_from_r68_4g` | `power_s015`: 82.07%, `power_s02`: 82.12%, `power_s03`: 82.17%, `raw`: 81.66%, `swa_85`: 81.66%, `swa_90`: 81.66% |
| `r85_w36p2_s2_448p_3h_tnone_vispre_occ015_zbias_s42_from_r66zt_4g` | `power_s015`: 80.94%, `power_s02`: 80.94%, `power_s03`: 80.90%, `raw`: 80.77%, `swa_85`: 80.95%, `swa_90`: 80.92% |
| `r85_w37_s1_384p_45m_v6_mega_clean_lru512_ws2g` | `power_s015`: 69.08%, `power_s02`: 69.11%, `power_s03`: 69.12%, `raw`: 68.96%, `swa_85`: 68.99%, `swa_90`: 69.01% |
| `r85_w37p1b_s1_384p_45m_w36p2_sibfp025_server2g` | `power_s015`: 66.70%, `power_s02`: 66.78%, `power_s03`: 67.03%, `raw`: 66.70%, `swa_85`: 66.85%, `swa_90`: 66.60% |
| `r86_w36p2_s2_448p_3h_puregt_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g` | `power_s015`: 82.83%, `power_s02`: 82.82%, `power_s03`: 82.83%, `raw`: 82.86%, `swa_85`: 82.78%, `swa_90`: 82.79% |
| `r86_w36p2_w030_s1_384p_45m_vispre_occ030_zbias_server2g` | `power_s015`: 67.17%, `power_s02`: 67.17%, `power_s03`: 67.21%, `raw`: 67.23%, `swa_85`: 66.97%, `swa_90`: 66.87% |
| `r86_w37_s1_384p_45m_v6b_pillarb_cured_lru512_ws2g` | `power_s015`: 67.91%, `power_s02`: 67.89%, `power_s03`: 67.91%, `raw`: 67.77%, `swa_85`: 68.01%, `swa_90`: 68.03% |
| `r87_w36p2_s2_448p_3h_distill_tstop25_vispre_occ015_zbias_s1337_from_r68_4g` | `power_s015`: 82.48%, `power_s02`: 82.45%, `power_s03`: 82.39%, `raw`: 82.44%, `swa_85`: 82.34%, `swa_90`: 82.50% |
| `r87_w36p2_synthocc15_s1_384p_45m_vispre_occ015_zbias_server2g` | `power_s015`: 68.33%, `power_s02`: 68.31%, `power_s03`: 68.33%, `raw`: 68.32%, `swa_85`: 68.27%, `swa_90`: 68.13% |
| `r87_w37p3_s1_384p_45m_anchor_e4_m010_ws2g` | `power_s015`: 69.34%, `power_s02`: 69.32%, `power_s03`: 69.30%, `raw`: 69.27%, `swa_85`: 68.75%, `swa_90`: 69.27% |
| `r88_w36p2_s2_448p_3h_distill_vispre_occ015_zbias_s1337_from_r68_4g` | `power_s015`: 82.18%, `power_s02`: 82.25%, `power_s03`: 82.22%, `raw`: 82.12%, `swa_85`: 82.25%, `swa_90`: 82.22% |
| `r88_w36p2_zt_s2_448p_3h_tnone_v4mega_v2_vispre_occ015_zbias_s777_from_r66zt_server2g` | `power_s015`: 80.09%, `power_s02`: 80.11%, `power_s03`: 80.09%, `raw`: 80.15%, `swa_85`: 80.15%, `swa_90`: 80.19% |
| `r88_w37p2b_s1_384p_45m_memqualv3_iouswap025_vispre015_server2g` | `power_s015`: 66.70%, `power_s02`: 66.70%, `power_s03`: 66.54%, `raw`: 66.41%, `swa_85`: 66.34%, `swa_90`: 66.25% |
| `r88_w37p3_archonly_s1_384p_45m_anchor_e4_m000_ws2g` | `power_s015`: 68.96%, `power_s02`: 68.91%, `power_s03`: 68.85%, `raw`: 68.61%, `swa_85`: 68.46%, `swa_90`: 68.50% |
| `r89_w36p2_ctrl_s1_384p_45m_v4mega_v2_vispre_occ015_zbias_ws2g` | `power_s015`: 68.93%, `power_s02`: 68.67%, `power_s03`: 68.96%, `raw`: 68.91%, `swa_85`: 69.03%, `swa_90`: 68.61% |
| `r89_w36p2_scale12h_v4mega_v2_distill_vispre_occ015_zbias_4g` | `power_s015`: 82.27%, `power_s02`: 82.25%, `power_s03`: 82.25%, `raw`: 82.24%, `swa_85`: 82.00%, `swa_90`: 82.09% |
| `r89_w38_reapp25_s1_384p_45m_vispre_occ015_zbias_server2g` | `power_s015`: 67.78%, `power_s02`: 67.84%, `power_s03`: 67.85%, `raw`: 67.89%, `swa_85`: 67.07%, `swa_90`: 67.22% |
| `r8_hhha_memv2_mlr9e4_maxq` | `power_s015`: 51.41%, `power_s02`: 51.44%, `power_s03`: 51.45%, `raw`: 51.26%, `swa_85`: 51.10%, `swa_90`: 51.16% |
| `r8_hhha_mlr14e4_maxq` | `power_s015`: 59.10%, `power_s02`: 59.19%, `power_s03`: 59.24%, `raw`: 59.37%, `swa_85`: 59.10%, `swa_90`: 59.06% |
| `r8_hhha_mlr9e4_maxq` | `power_s015`: 56.08%, `power_s02`: 56.09%, `power_s03`: 56.19%, `raw`: 56.38%, `swa_85`: 56.25%, `swa_90`: 56.22% |
| `r8_muon_conv1x1_coswsd_srv` | `power_s015`: 61.72%, `power_s02`: 61.70%, `power_s03`: 61.70%, `raw`: 61.70%, `swa_85`: 61.85%, `swa_90`: 61.83% |
| `r8_muon_lr14e4_stop50_srv` | `power_s015`: 62.05%, `power_s02`: 61.99%, `power_s03`: 61.85%, `raw`: 61.35%, `swa_85`: 61.90%, `swa_90`: 61.60% |
| `r8_vit5_hhha_mlr14e4_ws` | `power_s015`: 60.13%, `power_s02`: 60.28%, `power_s03`: 60.25%, `raw`: 59.89%, `swa_85`: 59.93%, `swa_90`: 60.51% |
| `r8_vit5_hhha_mlr9e4_maxq` | `power_s015`: 55.64%, `power_s02`: 55.83%, `power_s03`: 55.91%, `raw`: 55.03%, `swa_85`: 56.72%, `swa_90`: 55.85% |
| `r90_w36p2_s2_448p_3h_distill_v4mega_v2_vispre_occ015_zbias_s999_from_r68_server2g` | `power_s015`: 82.35%, `power_s02`: 82.36%, `power_s03`: 82.44%, `raw`: 82.42%, `swa_85`: 82.45%, `swa_90`: 82.39% |
| `r90_w36p2_scale12h_v4mega_v2_tnone_vispre_occ015_zbias_4g` | `power_s015`: 80.51%, `power_s02`: 80.49%, `power_s03`: 80.44%, `raw`: 80.36%, `swa_85`: 80.20%, `swa_90`: 80.36% |
| `r91_w36p2_zt_lowlr_s2_448p_3h_tnone_v4mega_v2_vispre_occ015_zbias_s1337_from_r66zt_server2g` | `power_s015`: 80.07%, `power_s02`: 80.08%, `power_s03`: 80.08%, `raw`: 80.09%, `swa_85`: 80.25%, `swa_90`: 80.09% |
| `r91_w38_reapp15_len12_s2_448p_3h_puregt_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g` | `power_s015`: 81.87%, `power_s02`: 81.89%, `power_s03`: 81.91%, `raw`: 81.90%, `swa_85`: 81.82%, `swa_90`: 81.90% |
| `r92_w36p2_lowlr_s2_448p_3h_distill_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g` | `power_s015`: 82.30%, `power_s02`: 82.30%, `power_s03`: 82.30%, `raw`: 82.31%, `swa_85`: 82.29%, `swa_90`: 82.28% |
| `r92_w36p2_s2_448p_3h_puregt_v6mega_clean_lru512_vispre_occ015_zbias_s999_from_r68_2g` | `power_s015`: 82.19%, `power_s02`: 82.19%, `power_s03`: 82.18%, `raw`: 82.20%, `swa_85`: 82.18%, `swa_90`: 82.18% |
| `r93_w36p2_dp0_s1_384p_45m_vispre_occ015_zbias_server2g` | `power_s015`: 67.74%, `power_s02`: 67.72%, `power_s03`: 67.64%, `raw`: 67.74%, `swa_85`: 67.08%, `swa_90`: 67.15% |
| `r94_r89_s2_448p_3h_distill_v3clean_mose3_tstop50_s42_4g` | `power_s015`: 82.22%, `power_s02`: 82.31%, `power_s03`: 82.16%, `raw`: 82.35%, `swa_85`: 82.29%, `swa_90`: 82.24% |
| `r94_r89_s2_448p_3h_distill_v4mega_v2_tstop50_s1337_server2g` | `power_s015`: 82.63%, `power_s02`: 82.67%, `power_s03`: 82.65%, `raw`: 82.75%, `swa_85`: 82.59%, `swa_90`: 82.59% |
| `r94_r89_s2_448p_3h_puregt_v4mega_v2_s777_server2g` | `power_s015`: 82.36%, `power_s02`: 81.72%, `power_s03`: 82.30%, `raw`: 81.72%, `swa_85`: 82.18%, `swa_90`: 81.63% |
| `r94_r89_s2_448p_3h_puregt_v6mega_clean_lru512_s2026_4g` | `power_s015`: 82.59%, `power_s02`: 82.56%, `power_s03`: 82.57%, `raw`: 82.59%, `swa_85`: 82.54%, `swa_90`: 82.53% |
| `r94_r89_s2_448p_3h_puregt_v7mega_clean_lru512_s999_2g` | `power_s015`: 82.12%, `power_s02`: 82.14%, `power_s03`: 82.11%, `raw`: 82.09%, `swa_85`: 82.14%, `swa_90`: 81.96% |
| `r95_r89_s2_448p_3h_distill_v3clean_emw015_vp005_s42_4g` | `power_s015`: 82.29%, `power_s02`: 82.34%, `power_s03`: 82.05%, `raw`: 81.48%, `swa_85`: 81.48%, `swa_90`: 81.48% |
| `r95_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_s1337_server2g` | `power_s015`: 80.71%, `power_s02`: 80.72%, `power_s03`: 80.74%, `raw`: 80.72%, `swa_85`: 80.92%, `swa_90`: 80.67% |
| `r95_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_hc50_reapp30_vs35_s777_server2g` | `power_s015`: 82.39%, `power_s02`: 81.92%, `power_s03`: 82.40%, `raw`: 82.40%, `swa_85`: 82.46%, `swa_90`: 82.43% |
| `r96_w39b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T12_2ts_hc50_reapp30_vs35_s4201_4g` | `power_s015`: 82.95%, `power_s02`: 82.93%, `power_s03`: 82.93%, `raw`: 82.96%, `swa_85`: 83.05%, `swa_90`: 82.96% |
| `r96_w39b_r68_s2_448p_3h_puregt_v7mega_clean_T12_2ts_hc50_reapp30_vs35_s42_4g` | `power_s015`: 83.19%, `power_s02`: 83.20%, `power_s03`: 83.17%, `raw`: 83.19%, `swa_85`: 83.14%, `swa_90`: 83.18% |
| `r96_w40_r66_s2_448p_3h_zt_v7mega_clean_T12_2ts_hc50_reapp30_vs35_vpdet_s999_2g` | `power_s015`: 80.53%, `power_s02`: 80.53%, `power_s03`: 80.53%, `raw`: 80.53%, `swa_85`: 80.57%, `swa_90`: 80.54% |
| `r97_w40_r68_s2_448p_3h_distill_v7mega_clean_tstop50_T12_2ts_hc50_reapp30_vs35_vpdet_s1337_4g` | `power_s015`: 82.40%, `power_s02`: 82.40%, `power_s03`: 82.41%, `raw`: 82.40%, `swa_85`: 82.36%, `swa_90`: 82.41% |
| `r97_w40_r68_s2_448p_3h_puregt_v4mega_v2_T8_vpdet_s777_server2g` | `power_s015`: 82.22%, `power_s02`: 82.21%, `power_s03`: 82.21%, `raw`: 82.23%, `swa_85`: 82.18%, `swa_90`: 82.24% |
| `r97_w40_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc50_vpdet_s4201_server2g` | `power_s015`: 80.73%, `power_s02`: 80.62%, `power_s03`: 80.61%, `raw`: 80.58%, `swa_85`: 80.70%, `swa_90`: 80.58% |
| `r98_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_hc50_s777_server2g` | `power_s015`: 81.34%, `power_s02`: 81.32%, `power_s03`: 81.34%, `raw`: 81.35%, `swa_85`: 81.27%, `swa_90`: 81.34% |
| `r98_w39b_r68_s2_448p_3h_puregt_v7mega_clean_T8_hc50_al35_s999_2g` | `power_s015`: 82.20%, `power_s02`: 82.19%, `power_s03`: 82.20%, `raw`: 82.19%, `swa_85`: 82.15%, `swa_90`: 82.18% |
| `r98_w39b_r68_s2_448p_4p5h_distill_v3clean_mose3_tstop50_T12_2ts_hc50_reapp30_vs35_s777_4g` | `power_s015`: 83.26%, `power_s02`: 83.26%, `power_s03`: 83.28%, `raw`: 83.29%, `swa_85`: 83.21%, `swa_90`: 83.25% |
| `r98_w39b_r68_s2_448p_4p5h_distill_v7mega_clean_tstop50_T12_2ts_hc50_reapp30_vs35_s1337_4g` | `power_s015`: 82.66%, `power_s02`: 82.66%, `power_s03`: 82.63%, `raw`: 82.65%, `swa_85`: 82.65%, `swa_90`: 82.62% |
| `r98_w39b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc50_s4201_server2g` | `power_s015`: 80.73%, `power_s02`: 80.75%, `power_s03`: 80.72%, `raw`: 80.68%, `swa_85`: 80.76%, `swa_90`: 80.76% |
| `r99_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_reapp30_vs35_hc0_s777_server2g` | `power_s015`: 82.19%, `power_s02`: 82.19%, `power_s03`: 82.17%, `raw`: 82.18%, `swa_85`: 82.12%, `swa_90`: 82.16% |
| `r99_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_vp025_s777_server2g` | `power_s015`: 81.97%, `power_s02`: 81.97%, `power_s03`: 81.96%, `raw`: 81.97%, `swa_85`: 82.65%, `swa_90`: 82.56% |
| `r99_w39b_r90_s2_448p_3h_zt_v3clean_mose3_emw015_vp005_T8_hc0_s4201_4g` | `power_s015`: 80.46%, `power_s02`: 80.53%, `power_s03`: 80.43%, `raw`: 80.46%, `swa_85`: 80.64%, `swa_90`: 80.67% |
| `r99_w39b_r90_s2_448p_3h_zt_v7mega_clean_emw015_vp005_T8_al35_s999_2g` | `power_s015`: 81.19%, `power_s02`: 81.17%, `power_s03`: 81.16%, `raw`: 81.26%, `swa_85`: 81.33%, `swa_90`: 81.19% |
| `r9_hhha_mlr18_c1x1_cos` | `power_s015`: 57.92%, `power_s02`: 58.02%, `power_s03`: 58.25%, `raw`: 58.10%, `swa_85`: 59.08%, `swa_90`: 58.98% |
| `r9_hhha_mlr18_c1x1_wd01` | `power_s015`: 60.48%, `power_s02`: 60.46%, `power_s03`: 60.37%, `raw`: 60.99%, `swa_85`: 59.75%, `swa_90`: 60.36% |
| `r9_hhha_mlr24_c1x1_cos` | `power_s015`: 58.97%, `power_s02`: 59.01%, `power_s03`: 59.20%, `raw`: 59.37%, `swa_85`: 60.80%, `swa_90`: 59.54% |
| `r9_hhha_mlr30_c1x1_cos` | `power_s015`: 59.28%, `power_s02`: 59.43%, `power_s03`: 59.50%, `raw`: 59.11%, `swa_85`: 59.63%, `swa_90`: 59.68% |
| `r9_hhha_super18_srv` | `power_s015`: 62.19%, `power_s02`: 62.23%, `power_s03`: 62.36%, `raw`: 62.54%, `swa_85`: 62.53%, `swa_90`: 62.23% |
| `r9_vit5_hhha_super18_srv` | `power_s015`: 60.04%, `power_s02`: 59.95%, `power_s03`: 59.88%, `raw`: 60.31%, `swa_85`: 59.55%, `swa_90`: 59.72% |
| `r9_vit5_hhha_super24_ws` | `power_s015`: 59.20%, `power_s02`: 59.17%, `power_s03`: 59.12%, `raw`: 59.34%, `swa_85`: 58.75%, `swa_90`: 59.02% |

## 3. ~128M Architecture Matrix & Speed-Accuracy Pareto Profile

| Arch | Family | Params (M) | `384×640` Clip / Stream FPS | `1080p` Stream FPS | Best DAVIS-17 J&F |
|---|---|---:|---:|---:|---:|
| `vid_hhaa_2d1d_pyr_128m` | 4-stage video pyramid (S1-2 2D+1D-T HyenaND, S3-4 Causal ST Full Attn) | 126.91 | 75.1 / 40.1 | 6.21 | 47.44% |
| `vid_ha_interleaved_st_128m` | 4-stage video pyramid (1:1 (H_st-A_st)xN interleaved) | 129.43 | 81.1 / 33.1 | 7.33 | 41.51% |
| `vid_hhha_st_heavy_128m` | 4-stage video pyramid (3:1 (H_st-H_st-H_st-A_st)xN subquadratic-heavy) | 128.80 | 81.4 / 31.6 | 7.28 | 63.45% |
| `vid_hhaa_3d_native_128m` | 4-stage video pyramid (S1-2 native joint 3D HyenaND, S3-4 Causal ST Attn) | 126.59 | 58.9 / win | 2.85 | 28.47% |
| `vid_hhaa_wide_shallow_128m` | 4-stage wide-shallow video pyramid (2D+1D-T HyenaND + Causal ST Attn) | 126.11 | 85.5 / 53.9 | 6.99 | 40.77% |
| `vid_vit5_ha_3d_iso_128m` | Isotropic Video ViT-5 (HA) p=1x16x16 (3D RoPE + 4 regs) + SimpleFPN | 126.28 | 98.7 / 44.3 | 8.10 | 57.31% |
| `vid_vit5_hhha_3d_iso_128m` | Isotropic Video ViT-5 (3:1 HHHAx4) p=1x16x16 (3D RoPE + 4 regs) + SimpleFPN | 127.82 | 94.1 / 34.7 | 8.57 | 60.51% |
| `vid_vit5_convstem_hhha_128m` | Multi-scale 1/4+1/8 Conv/Hyena stem + Isotropic ViT-5 (3:1 HHHAx4) + HybridStemFPN | 127.65 | 89.3 / 32.2 | 8.22 | 45.85% |
| `vid_vit5_resformer_hhha_128m` | ConvStem + ViT-5 HHHA + Value-Residual (ResFormer) + FiLM SIREN + Hyena QK-Norm | 127.89 | 85.9 / 30.0 | 7.98 | 44.06% |
| `vid_hhha_memv2_128m` | 4-stage 3:1 HHHA pyramid + MemAttn-v2 (multi-horizon spatial + 16 obj pointers + occ gate) | 129.47 | 74.2 / 30.7 | 7.02 | 51.45% |
| `vid_vit5_hhha_memv2_128m` | Isotropic ViT-5 (3:1 HHHAx4) + SimpleFPN + MemAttn-v2 (multi-horizon + 16 obj pointers) | 128.50 | 91.3 / 34.7 | 8.21 | 45.83% |
| `vid_vit5_hhha_multitap_memv2_128m` | Isotropic ViT-5 (3:1 HHHAx4) + 4-Tap {3,7,11,15} MultiTapSimpleFPN + MemAttn-v2 | 127.72 | 90.8 / 34.7 | 8.32 | — |
| `vid_hhha_v2_rope_128m` | 4-stage 3:1 HHHA V2 pyramid (+45% s16 capacity, SwiGLU, 3D RoPE + QK-RMSNorm on A_st & H_st) | 127.94 | 80.9 / 30.3 | 6.86 | 62.44% |
| `vid_vit5_s8_hhha_128m` | Native s4+s8 HyenaND skips + HybridStemFPNNeck + 768ch 4-reg 3D-RoPE ViT-5 (3:1 HHHAx4) | 128.13 | 80.8 / 30.3 | 6.76 | 63.41% |
| `vid_vit5_hhha_wide_iso_128m` | Wide Isotropic Video ViT-5 (D=896, L=12, 3x HHHA, 3D RoPE + 4 regs) + SimpleFPN | 128.52 | 99.3 / 42.5 | 9.37 | 57.73% |
| `vid_hhha_corr16_128m` | 4-stage 3:1 HHHA pyramid + AnchorCorrS16 (dual-softmax Frame-to-Anchor + Frame-to-Prev s16 corr) | 128.91 | — / 31.4 | 7.16 | 68.31% |
| `vid_vit5_s8_corr16_128m` | Native s4+s8 HyenaND skips + ViT-5 (3:1 HHHAx4) + AnchorCorrS16 (s16 dense correspondence) | 128.25 | — / 30.4 | 6.61 | 69.37% |
| `vid_hgha_trihybrid_128m` | 4-stage Tri-Hybrid (H-G-H-A: HyenaND + Causal Frame-Chunk GatedDeltaNet + FullAttn) pyramid | 128.66 | — / 32.0 | 7.34 | 61.27% |
| `vid_hgha_corr16_128m` | 4-stage Tri-Hybrid (H-G-H-A) pyramid + AnchorCorrS16 (full ~128M CorrGDN2-v2 combo) | 128.78 | — / 30.5 | 7.21 | 66.47% |
| `vid_vit5_s8_hgha_corr16_128m` | Native s4+s8 HyenaND + ViT-5 Tri-Hybrid (H-G-H-A x4 w/ GDN2 reg readout) + AnchorCorrS16 | 128.11 | — / 31.3 | 6.94 | 67.02% |
| `vid_vit5_s8_itercorr_128m` | Native s4+s8 HyenaND + ViT-5 (HHHAx4) + AnchorCorrS16 + IterCorr2PassMaskDecoder | 128.39 | — / 30.0 | 6.52 | 67.36% |
| `vid_vit5_s8_hgha_itercorr_128m` | Native s4+s8 HyenaND + ViT-5 Tri-Hybrid (H-G-H-A x4) + AnchorCorrS16 + IterCorr2PassMaskDecoder | 128.25 | — / 29.9 | 6.85 | 65.96% |
| `vid_vit5_s8_mfcorr16_128m` | Native s4+s8 HyenaND + ViT-5 (HHHAx4) + MFBankCorr16 (t_prev_vis + 7x7 Local4DCorr) + IterCorr2Pass | 128.45 | — / 27.6 | 6.51 | 70.93% |
| `vid_vit5_s8_sprint_mfcorr16_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A (Prompt-Pinned AsymKV) + MFBankCorr16 + IterCorr2Pass | 128.02 | — / 27.6 | 7.65 | 67.73% |
| `vid_hgha_mfcorr16_128m` | 4-stage Multi-Width Tri-Hybrid (H-G-H-A) pyramid + MFBankCorr16 (t_prev_vis + 7x7 Local4DCorr) + IterCorr2Pass | 128.98 | — / 27.6 | 7.08 | 71.07% |
| `vid_vit5_s8_discmf_128m` | Native s4+s8 HyenaND + ViT-5 (HHHAx4) + DiscMFBankCorr16 (Ridge-LDA/Yaad + s8 warp) + UncIterCorr2Pass | 128.51 | — / 26.3 | 6.29 | 67.86% |
| `vid_vit5_s8_sprint_discmf_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A (Prompt-Pinned AsymKV) + DiscMFBankCorr16 + UncIterCorr2Pass | 128.09 | — / 25.4 | 7.48 | 73.69% |
| `vid_hgha_discmf_128m` | 4-stage Multi-Width Tri-Hybrid (H-G-H-A) pyramid + DiscMFBankCorr16 (Ridge-LDA/Yaad + s8 warp) + UncIterCorr2Pass | 129.04 | — / 26.1 | 6.94 | 71.70% |
| `vid_vit5_s8_sprint_objptr_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A (AsymKV) + DiscMF + ObjPtrBank(M=16) + ObjCrossAttn + UncIter | 128.85 | — / 23.8 | 7.33 | 67.23% |
| `vid_hgha_objptr_128m` | 4-stage Multi-Width Tri-Hybrid (H-G-H-A) pyramid + DiscMF + ObjPtrBank(M=16) + ObjCrossAttn + UncIter | 129.81 | — / 23.6 | 6.91 | 67.73% |
| `vid_vit5_s8_sprint_memiou_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A (AsymKV) + DiscMF + ObjPtr + ObjCross + MemQualityHead(4-bank) | 128.90 | — / 24.1 | 7.27 | 74.04% |
| `vid_hgha_memiou_128m` | 4-stage Multi-Width Tri-Hybrid (H-G-H-A) pyramid + DiscMF + ObjPtr + ObjCross + MemQualityHead(4-bank) | 129.85 | — / 24.0 | 6.89 | 68.02% |
| `vid_vit5_s8_sprint_multimask_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A (AsymKV) + DiscMF + ObjPtr + ObjCross + MemQualityHead + 3-Mask WTA | 128.93 | — / 23.4 | 7.17 | 71.71% |
| `vid_vit5_s8_sprint_deep_memiou_128m` | Native s4+s8 HyenaND + 20-Block SPRINT-Deep (D=640, 5x H-G-A-A AsymKV) + DiscMF + ObjPtr + MemQualityHead | 129.02 | — / 21.8 | 7.15 | 67.81% |
| `vid_vit5_s8_sprint_ps4_memv3_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A (AsymKV) + DiscMF + ObjPtr + MemQualityV2 + QualityRankedFIFO + PS4x-GN | 128.93 | — / 24.2 | 7.33 | 73.79% |
| `vid_hgha_ps4_memv3_128m` | 4-stage Multi-Width Tri-Hybrid (H-G-H-A) pyramid + DiscMF + ObjPtr + MemQualityV2 + QualityRankedFIFO + PS4x-GN | 129.89 | — / 24.0 | 6.80 | 68.67% |
| `vid_vit5_s8_sprint_s8corr_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A + DiscMF + ObjPtr + MemQualityV2 + PS4x-GN + LocalCorrS8 + CompMemEnc | 128.96 | — / 22.3 | 7.27 | 81.10% |
| `vid_hgha_s8corr_128m` | 4-stage Multi-Width Tri-Hybrid (H-G-H-A) pyramid + DiscMF + ObjPtr + MemQualityV2 + PS4x-GN + LocalCorrS8 + CompMemEnc | 129.92 | — / 22.9 | 6.76 | 65.41% |
| `vid_vit5_s8_sprint_ms8film_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A + DiscMF + ObjPtr + MemQualityV2 + PS4x + MultiScaleCorrS8(d=1+2) + TopDownSkipFiLM + CompMemEnc | 128.99 | — / 23.3 | 7.30 | 74.91% |
| `vid_vit5_s8heavy_sprint_128m` | 4.28x Richer s8 Front-End (3H+1G @ c8=384) + SPRINT 2H:2G:4A (mlp=3.125) + DiscMF + ObjPtr + MemQualityV2 + PS4x + LocalCorrS8 + CompMemEnc | 128.58 | — / 22.5 | 6.55 | 71.21% |
| `vid_vit5_s8_sprint_mems8_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A + DiscMF + ObjPtr + MemQualityV2 + PS4xMemS8 + LocalCorrS8 + MultiFrameLocalCorrS8(M=3) + CompMemEnc | 128.97 | — / 22.7 | 7.21 | 66.70% |
| `vid_vit5_s8_sprint_compmem_only_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A + DiscMF + ObjPtr + MemQualityV2 + PS4x-GN + Unbundled CompMemEnc (no LocalCorrS8) | — | — | — | 67.81% |
| `vid_vit5_s8_sprint_reidptr_128m` | Native s4+s8 HyenaND + SPRINT 2H:2G:4A + DiscMF + NoPE ReIDObjPtrBank(M_pos=4,M_neg=4) + MemQualityV2 + PS4x-GN + LocalCorrS8 + CompMemEnc | — | — | — | 66.64% |

## 4. DAVIS-17 Validation Trajectories

- **`r100_w39b_r68_s2_448p_3h_distill_v8mega_clean_tstop50_T8_hc0_al35_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `60.0m/s3633`: 82.43%, `120.0m/s7442`: 83.02%
- **`r100_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_reapp30_hc0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s2160`: 82.26%, `120.0m/s4184`: 82.27%
- **`r100_w39b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2282`: 82.12%, `120.0m/s4545`: 82.10%
- **`r100_w39b_r68_s2_448p_4p5h_distill_v3clean_mose3_tstop50_T12_2ts_hc0_reapp30_vs35_s777_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2229`: 82.24%, `120.1m/s4466`: 82.30%, `180.1m/s6898`: 82.98%, `240.1m/s9395`: 83.25%
- **`r100_w39b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_reapp30_vs35_hc0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1407`: 80.66%, `120.0m/s2819`: 80.63%
- **`r101_w41_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1411`: 82.93%, `120.0m/s2829`: 82.00%
- **`r101_w41b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_l2sp005_s4201_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s3507`: 81.50%, `120.0m/s7216`: 82.20%
- **`r101_w41b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_l2sp005_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2269`: 82.57%, `120.0m/s4518`: 82.91%
- **`r101_w41b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc0_l2sp005_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s2106`: 80.84%, `120.0m/s4137`: 80.53%
- **`r101_w41b_r90_s2_448p_3h_zt_v8mega_clean_mose45_lr15e5_wsd65_emw030_vp010_l2sp005_T8_hc0_s4201_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `60.0m/s2079`: 81.41%, `120.0m/s4156`: 80.33%
- **`r102_w42_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_l2sp005_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1408`: 82.11%, `120.1m/s2821`: 82.15%
- **`r102_w42b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_vpmg_s4201_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s3479`: 82.39%, `120.0m/s7158`: 82.30%
- **`r102_w42b_r68_s2_448p_3h_puregt_v8mega_clean_T8_hc0_l2sp005_vpmg_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2309`: 83.15%, `120.0m/s4759`: 83.08%
- **`r102_w42b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc0_vpmg_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s2041`: 81.34%, `120.0m/s4127`: 80.23%
- **`r103_w42_r68_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2463`: 82.52%, `120.0m/s4895`: 82.57%
- **`r103_w42_r68_s2_448p_4p5h_distill_v9mega_clean_mose45_tstop50_T12_2ts_vs35_reapp0_hc0_al35_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `60.0m/s2295`: 82.14%, `120.0m/s4599`: 82.87%, `180.0m/s7101`: 82.62%, `240.1m/s9663`: 82.80%
- **`r103_w42_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1408`: 79.99%, `120.1m/s2824`: 80.45%
- **`r103_w42b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_tsb0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1362`: 81.85%, `120.1m/s2734`: 82.49%
- **`r103_w42b_vnorm_s1_384p_12h_distill_v4mega_v2_s42_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `120.0m/s5639`: 77.77%, `240.0m/s11252`: 80.46%, `360.1m/s16870`: 81.28%, `480.1m/s23431`: 80.14%, `600.1m/s29979`: 81.88%
- **`r104_w43_19octa_s3_512x896_3h_puregt_v4mega_v2_T8_2ts_hc0_reapp0_l2sp005_lr1e4_s4201_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1797`: 82.35%, `120.0m/s3595`: 82.25%
- **`r104_w43b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_occsens_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.1m/s1398`: 81.63%, `120.1m/s2792`: 82.30%
- **`r104_w43b_r68_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_msctx_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2276`: 81.78%, `120.0m/s4448`: 82.50%
- **`r105_w43_r68_s2_448p_3h_selfkd_19octa_w050_tstop50_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s967`: 81.85%, `120.0m/s2148`: 81.51%
- **`r105_w43_r90_s2_448p_3h_zt_selfkd_20zthexa_w050_tstop50_v9mega_clean_mose45_T8_2ts_hc0_reapp0_al35_s1337_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s1471`: 81.07%, `120.0m/s3261`: 80.98%
- **`r105_w43_vnorm_s1_384p_12h_zt_v9mega_clean_mose45_al35_s42_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `120.0m/s6772`: 73.93%, `240.0m/s13537`: 76.91%, `360.0m/s20289`: 78.70%, `480.0m/s27024`: 79.78%, `600.0m/s33747`: 79.58%
- **`r105_w43b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_dualring_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1375`: 81.35%, `120.1m/s2749`: 81.88%
- **`r106_w43_r68_s2_448p_3h_puregt_v10mega_clean_mose49_T8_hc0_l2sp005_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2235`: 81.92%, `120.0m/s4393`: 82.34%
- **`r106_w43_r90_s2_448p_3h_zt_selfkd_22zthepta_w050_tstop100_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s971`: 81.21%, `120.0m/s1941`: 81.10%
- **`r106_w43b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T12_2ts_vs35_reapp0_hc0_vpmg_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1387`: 80.74%, `120.1m/s2777`: 79.61%
- **`r107_w43_r103vnorm_s2_448p_3h_distill_v3clean_mose3_tstop50_T8_hc0_s4201_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s3527`: 82.01%, `120.0m/s7247`: 82.53%
- **`r107_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_tstop50_T8_hc0_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1962`: 82.06%, `120.0m/s3963`: 82.29%
- **`r107_w43_r103vnorm_s2_448p_3h_puregt_v4mega_v2_T12_2ts_vs35_reapp0_hc0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1396`: 82.41%, `120.0m/s2807`: 82.81%
- **`r107_w43_r103vnorm_s2_448p_3h_puregt_v9mega_clean_mose45_T8_hc0_l2sp005_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2434`: 82.01%, `120.0m/s4872`: 82.90%
- **`r108_w43_r103vnorm_s2_448p_3h_puregt_v9mega_clean_mose45_T12_2ts_vs35_reapp0_hc0_l2sp005_al35_s555_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s1576`: 82.67%, `120.2m/s2818`: 82.79%
- **`r108_w43_r103vnorm_s2_448p_4p5h_distill_v3clean_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s777_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2223`: 82.39%, `120.0m/s4449`: 83.38%, `180.0m/s6878`: 83.22%, `240.1m/s9369`: 83.19%
- **`r108_w43_r68_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1295`: 81.55%, `120.0m/s2646`: 81.95%
- **`r108_w43_r90_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1375`: 80.84%, `120.0m/s2755`: 80.59%
- **`r109_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1999`: 81.72%, `120.1m/s4060`: 82.43%
- **`r109_w43_r103vnorm_s2_448p_4p5h_distill_v3clean_mose45_tstop50_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2229`: 82.21%, `120.0m/s4458`: 82.15%, `180.0m/s6889`: 82.64%, `240.0m/s9386`: 83.13%
- **`r109_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1395`: 80.50%, `120.1m/s2799`: 82.03%
- **`r109_w43_r105vnorm_s2_448p_3h_zt_v9mega_clean_mose45_al55_emw015_vp005_T8_hc0_l2sp005_s42_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2343`: 80.08%, `120.0m/s4611`: 81.30%
- **`r10_champ_hhha_4g`** (`vid_hhha_st_heavy_128m`, `foureyes_4g`): `25.0m/s1086`: 60.13%, `50.0m/s2166`: 58.36%
- **`r10_champ_vit5_hhha_4g`** (`vid_vit5_hhha_3d_iso_128m`, `ripper_4g`): `25.0m/s1283`: 49.77%, `50.0m/s2557`: 52.49%
- **`r10_hhha_hyper_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`): `15.0m/s842`: 42.06%, `30.0m/s1687`: 56.65%
- **`r10_hhha_wd002_alr10_ws`** (`vid_hhha_st_heavy_128m`, `work_a`): `15.0m/s850`: 43.43%, `30.0m/s1698`: 57.16%
- **`r10_vit5_hhha_hyper_srv`** (`vid_vit5_hhha_3d_iso_128m`, `cashew_a`): `15.0m/s988`: 44.46%, `30.0m/s1984`: 56.07%
- **`r110_w43_r103vnorm_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2223`: 82.75%, `120.0m/s4460`: 82.56%, `180.0m/s6895`: 82.82%, `240.1m/s9400`: 83.47%
- **`r110_w43_r105vnorm_s2_448p_3h_zt_v9mega_clean_mose45_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s1526`: 81.39%, `120.0m/s3098`: 81.19%
- **`r110_w43_vnorm_dualring_s1_384p_12h_distill_v4mega_v2_s42_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `120.0m/s5744`: 75.96%, `240.0m/s11461`: 79.68%, `360.1m/s17171`: 81.32%, `480.1m/s23805`: 80.80%, `600.1m/s30447`: 81.39%
- **`r111_w43_r103vnorm_s2_448p_3h_puregt_v10mega_clean_pc025_mose462_T8_hc0_l2sp005_al35_s1337_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2312`: 81.88%, `120.0m/s4713`: 82.99%
- **`r111_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al100_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1402`: 81.16%, `120.1m/s2810`: 81.93%
- **`r111_w43_r105vnorm_s2_448p_4p5h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2505`: 81.31%, `120.0m/s5004`: 81.39%, `180.0m/s7498`: 81.08%, `240.1m/s9997`: 82.39%
- **`r111_w43_r68_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T8_hc0_l2sp005_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1910`: 81.94%, `120.1m/s3914`: 82.41%
- **`r112_w43_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_tstop50_T8_hc0_l2sp000_s2026_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1955`: 82.26%, `120.0m/s3989`: 82.31%
- **`r112_w43_r103vnorm_s2_448p_4p5h_distill_v9mega_clean_mose45_al55_tstop50_T12_2ts_vs35_reapp0_hc0_s2026_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `60.0m/s2291`: 81.89%, `120.0m/s4583`: 82.70%, `180.0m/s7066`: 83.42%, `240.0m/s9616`: 83.08%
- **`r112_w43_r103vnorm_s2_448p_6h_distill_v4mega_v2_mose35_tstop45_T12_2ts_vs35_reapp0_hc0_s42_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2222`: 81.88%, `120.0m/s4445`: 83.08%, `180.0m/s6754`: 82.94%, `240.0m/s9257`: 83.07%, `300.1m/s11754`: 83.01%
- **`r112_w43_r105vnorm_s2_448p_3h_zt_v10mega_clean_pc023_mose462_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s2026_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.1m/s1553`: 81.00%, `120.1m/s2872`: 82.23%
- **`r112_w43_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp000_s999_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1406`: 81.42%, `120.1m/s2817`: 81.71%
- **`r113_w46_r103vnorm_s2_448p_3h_distill_v11mega_clean_s2pc025_tstop50_T8_hc0_l2sp005_s2026_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s1908`: 82.57%, `120.0m/s3963`: 82.12%
- **`r113_w46_vnorm_46ab_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1677`: 69.06%
- **`r113_w46_vnorm_ctrl_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1715`: 69.02%
- **`r114_w46a_vnorm_46a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1717`: 70.13%
- **`r114_w46b_vnorm_46b_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1676`: 69.25%
- **`r115_w46_r105vnorm_s2_448p_3h_zt_v11mega_clean_s2pc025_d17x22_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s42_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s1557`: 80.26%, `120.0m/s3093`: 81.38%
- **`r115_w46_r90_s2_448p_4p5h_zt_v4mega_v2_mose35_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2519`: 80.91%, `120.0m/s5031`: 81.11%, `180.0m/s7544`: 81.76%, `240.0m/s10060`: 81.35%
- **`r115_w46_vnorm_s1_384p_12h_distill_v11mega_clean_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `120.0m/s5796`: 78.87%, `240.0m/s11586`: 80.06%, `360.0m/s17388`: 81.05%, `480.0m/s24066`: 80.80%, `600.0m/s30737`: 81.35%
- **`r116_w46_r68_s2_448p_3h_distill_v4mega_v2_mose28_tstop50_T8_hc0_l2sp000_s2026_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1981`: 82.50%, `120.0m/s4031`: 82.95%
- **`r116_w46_r90_s2_448p_3h_zt_v4mega_v2_mose35_al100_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp000_s2026_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1378`: 80.49%, `120.0m/s2762`: 80.79%
- **`r117_w47_r90_s2_448p_3h_zt_v10mega_clean_pc023_mose462_al55_emw015_vp005_T12_2ts_vs35_reapp0_hc0_l2sp005_s1337_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s1577`: 80.72%, `120.0m/s3154`: 80.91%
- **`r118_w47_r68_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s2026_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2239`: 82.44%, `120.0m/s4478`: 82.49%, `180.0m/s6915`: 83.58%, `240.1m/s9419`: 83.02%
- **`r118_w47a_vnorm_47a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1722`: 70.04%
- **`r118_w47b_vnorm_47b_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1684`: 68.43%
- **`r119_w47a_vnorm_47a_s1_384p_1p75h_distill_v4mega_v2_s42_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1718`: 70.40%
- **`r119_w47ab_vnorm_47ab_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1702`: 68.35%
- **`r11_hhha_decoupled_wd_maxq`** (`vid_hhha_st_heavy_128m`, `ripper_b`): `15.0m/s697`: 41.05%, `30.0m/s1393`: 54.39%
- **`r11_hhha_s2res448_maxq`** (`vid_hhha_st_heavy_128m`, `foureyes_b`): `15.0m/s702`: 38.55%, `30.0m/s1391`: 56.46%
- **`r11_hhha_s2t12_maxq`** (`vid_hhha_st_heavy_128m`, `ripper_a`): `15.0m/s685`: 40.77%, `30.0m/s1350`: 56.46%
- **`r11_hhha_s8kd_maxq`** (`vid_hhha_st_heavy_128m`, `foureyes_a`): `15.0m/s659`: 38.03%, `30.0m/s1309`: 50.48%
- **`r11_hhha_v2_rope_srv`** (`vid_hhha_v2_rope_128m`, `acorn_a`): `15.0m/s803`: 43.54%, `30.0m/s1609`: 55.65%
- **`r11_vit5_s8_hhha_srv`** (`vid_vit5_s8_hhha_128m`, `cashew_a`): `15.0m/s831`: 45.70%, `30.0m/s1668`: 55.21%
- **`r11_vit5_wide_iso_ws`** (`vid_vit5_hhha_wide_iso_128m`, `work_a`): `15.0m/s1009`: 44.40%, `30.0m/s2022`: 54.47%
- **`r120_w47_r115vnorm_s2_448p_4p5h_distill_v4mega_v2_mose35_tstop50_T12_2ts_vs35_reapp0_hc0_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `60.0m/s2285`: 82.77%, `120.0m/s4587`: 82.04%, `180.1m/s7083`: 82.00%, `240.1m/s9647`: 82.99%
- **`r120_w47_r68_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1923`: 82.48%, `120.0m/s3914`: 81.97%
- **`r120_w47_vnorm_ctrl_s1_384p_1p75h_distill_v4mega_v2_s42_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1725`: 68.51%
- **`r120_w47a_vnorm_47a_s1_384p_12h_distill_v4mega_v2_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `120.0m/s5596`: 78.13%, `240.0m/s11167`: 79.61%, `360.0m/s16749`: 80.91%, `480.0m/s23262`: 81.13%, `600.0m/s29783`: 81.85%
- **`r121_w47_r115vnorm_s2_448p_3h_distill_v11mega_clean_s2pc025_d17x22_tstop50_T8_hc0_l2sp005_s42_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2146`: 82.60%, `120.0m/s4350`: 82.50%
- **`r121_w47_r115vnorm_s2_448p_3h_distill_v4mega_v2_mose28_tstop50_T8_hc0_l2sp000_s2026_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1949`: 82.05%, `120.0m/s3929`: 82.31%
- **`r122_w48a_vnorm_47a_48a_s1_384p_1p75h_distill_v4mega_v2_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1707`: 68.86%
- **`r123_w48b_vnorm_47a_48b_s1_384p_1p75h_distill_v4mega_v2_s1337_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s1738`: 68.77%
- **`r124_w47_r115vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1969`: 81.59%, `120.0m/s4003`: 82.10%
- **`r125_w48b_vnorm_47a_48b_s1_384p_1p75h_distill_v4mega_v2_s42_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1704`: 67.85%
- **`r126_w47_r103vnorm_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2198`: 82.71%, `120.0m/s4487`: 82.40%
- **`r127_w47a_vnorm_47a_s1_384p_12h_zt_v11mega_clean_s42_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `120.0m/s6741`: 74.52%, `240.0m/s13463`: 78.76%, `360.0m/s20184`: 79.29%, `480.1m/s26909`: 80.21%, `600.1m/s33637`: 81.20%
- **`r128_w47_r105vnorm_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T8_hc0_l2sp005_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s2148`: 80.39%, `120.0m/s4267`: 81.67%
- **`r129_w47_r90_s2_448p_3h_zt_v4mega_v2_mose35_al55_emw015_vp005_T8_hc0_l2sp005_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s2149`: 80.67%, `120.0m/s4281`: 80.28%
- **`r12_hgha_corr16_srv`** (`vid_hgha_corr16_128m`, `cashew_a`): `15.0m/s817`: 58.83%, `30.0m/s1639`: 64.89%
- **`r12_hgha_trihybrid_maxq`** (`vid_hgha_trihybrid_128m`, `foureyes_b`): `15.0m/s706`: 40.97%, `30.0m/s1414`: 57.63%
- **`r12_hhha_aol_mars_maxq`** (`vid_hhha_st_heavy_128m`, `ripper_a`): `15.0m/s686`: 39.18%, `30.0m/s1364`: 48.68%
- **`r12_hhha_corr16_maxq`** (`vid_hhha_corr16_128m`, `foureyes_a`): `15.0m/s643`: 56.17%, `30.0m/s1274`: 63.15%
- **`r12_hhha_tinyzoom_maxq`** (`vid_hhha_st_heavy_128m`, `ripper_b`): `15.0m/s700`: 41.74%, `30.0m/s1397`: 54.49%
- **`r12_vit5_s8_corr16_srv`** (`vid_vit5_s8_corr16_128m`, `acorn_a`): `15.0m/s804`: 60.10%, `30.0m/s1612`: 65.43%
- **`r12_vit5_s8_corr16_super_ws`** (`vid_vit5_s8_corr16_128m`, `work_a`): `15.0m/s810`: 56.31%, `30.0m/s1617`: 64.22%
- **`r130_w47a_r120vnorm47a_s2_448p_3h_distill_v4mega_v2_mose35_al55_tstop50_T8_hc0_l2sp005_s1337_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2239`: 82.65%, `120.0m/s4523`: 82.37%
- **`r13_hhha_corr16_bnd_tiny_maxq`** (`vid_hhha_corr16_128m`, `foureyes_b`): `15.0m/s682`: 56.52%, `30.0m/s1364`: 63.87%
- **`r13_hhha_corr16_cautious_maxq`** (`vid_hhha_corr16_128m`, `ripper_b`): `15.0m/s679`: 56.10%, `30.1m/s1354`: 63.40%
- **`r13_hhha_corr16_stridemix_maxq`** (`vid_hhha_corr16_128m`, `ripper_a`): `15.0m/s670`: 55.21%, `30.0m/s1331`: 63.34%
- **`r13_vit5_s8_corr16_clean_ws`** (`vid_vit5_s8_corr16_128m`, `work_a`): `15.0m/s808`: 57.33%, `30.0m/s1612`: 63.27%
- **`r13_vit5_s8_hgha_corr16_maxq`** (`vid_vit5_s8_hgha_corr16_128m`, `foureyes_a`): `15.0m/s650`: 57.47%, `30.0m/s1287`: 61.94%
- **`r13_vit5_s8_hgha_itercorr_srv`** (`vid_vit5_s8_hgha_itercorr_128m`, `cashew_a`): `15.0m/s809`: 59.66%, `30.0m/s1622`: 64.65%
- **`r13_vit5_s8_itercorr_srv`** (`vid_vit5_s8_itercorr_128m`, `acorn_a`): `15.0m/s786`: 58.16%, `30.0m/s1576`: 63.95%
- **`r14_champ_hgha_mfcorr16_4g`** (`vid_hgha_mfcorr16_128m`, `ripper_4g`): `30.0m/s1263`: 66.27%, `60.0m/s2520`: 69.06%
- **`r14_champ_vit5_s8_mfcorr16_4g`** (`vid_vit5_s8_mfcorr16_128m`, `foureyes_4g`): `30.0m/s1189`: 66.40%, `60.0m/s2374`: 70.47%
- **`r14_stage2_448_polish_ws`** (`vid_vit5_s8_mfcorr16_128m`, `work_a`): `15.0m/s541`: 67.58%, `30.0m/s1074`: 68.98%
- **`r14_vit5_s8_mfcorr16_srv`** (`vid_vit5_s8_mfcorr16_128m`, `acorn_a`): `15.0m/s760`: 60.08%, `30.0m/s1524`: 64.97%
- **`r14_vit5_s8_sprint_mfcorr16_srv`** (`vid_vit5_s8_sprint_mfcorr16_128m`, `cashew_a`): `15.0m/s828`: 60.69%, `30.0m/s1661`: 64.40%
- **`r15_champ_sprint_discmf_4g`** (`vid_vit5_s8_sprint_discmf_128m`, `foureyes_4g`): `30.0m/s1283`: 64.35%, `60.0m/s2565`: 70.16%
- **`r15_stage2_448_champ_hgha_4g`** (`vid_hgha_discmf_128m`, `ripper_4g`): `25.0m/s651`: 69.68%, `50.0m/s1321`: 71.40%
- **`r15_stage2_448_teacher_ws`** (`vid_vit5_s8_mfcorr16_128m`, `work_a`): `15.0m/s489`: 66.19%, `30.0m/s998`: 68.37%
- **`r15_vit5_s8_discmf_srv`** (`vid_vit5_s8_discmf_128m`, `acorn_a`): `15.0m/s745`: 59.83%, `30.0m/s1490`: 66.48%
- **`r15_vit5_s8_sprint_discmf_srv`** (`vid_vit5_s8_sprint_discmf_128m`, `cashew_a`): `15.0m/s811`: 59.32%, `30.0m/s1626`: 64.39%
- **`r16_hgha_objptr_srv`** (`vid_hgha_objptr_128m`, `cashew_a`): `15.0m/s740`: 60.53%, `30.0m/s1481`: 64.87%
- **`r16_stage2_448_mose_champ_sprint_4g`** (`vid_vit5_s8_sprint_discmf_128m`, `foureyes_4g`): `25.0m/s679`: 71.57%, `50.1m/s1394`: 70.90%
- **`r16_stage2_448_refhw_mose_ws`** (`vid_vit5_s8_mfcorr16_128m`, `work_a`): `15.0m/s488`: 67.33%, `30.0m/s995`: 67.49%
- **`r16_stage3_512_mose_champ_hgha_4g`** (`vid_hgha_discmf_128m`, `ripper_4g`): `25.0m/s416`: 69.94%, `50.1m/s843`: 71.16%
- **`r16_vit5_s8_sprint_objptr_srv`** (`vid_vit5_s8_sprint_objptr_128m`, `acorn_a`): `15.0m/s792`: 60.71%, `30.0m/s1591`: 64.76%
- **`r17_champ_sprint_memiou_4g`** (`vid_vit5_s8_sprint_memiou_128m`, `ripper_4g`): `30.0m/s1311`: 67.80%, `60.0m/s2619`: 71.15%
- **`r17_hgha_memiou_srv`** (`vid_hgha_memiou_128m`, `cashew_a`): `15.0m/s732`: 57.53%, `30.0m/s1464`: 64.44%
- **`r17_stage2_448_refhw_mose_ldist_ws`** (`vid_vit5_s8_mfcorr16_128m`, `work_a`): `15.0m/s490`: 67.94%, `30.0m/s996`: 68.44%
- **`r17_stage3_512_mose_champ_sprint_4g`** (`vid_vit5_s8_sprint_discmf_128m`, `foureyes_4g`): `25.0m/s444`: 70.63%, `50.1m/s904`: 71.15%
- **`r17_vit5_s8_sprint_memiou_srv`** (`vid_vit5_s8_sprint_memiou_128m`, `acorn_a`): `15.0m/s778`: 60.18%, `30.0m/s1558`: 63.96%
- **`r18_champ_sprint_multimask_selfkd_4g`** (`vid_vit5_s8_sprint_multimask_128m`, `foureyes_4g`): `30.0m/s904`: 63.77%, `60.0m/s1826`: 69.12%
- **`r18_stage2_448_mose_ldist_sprint_memiou_4g`** (`vid_vit5_s8_sprint_memiou_128m`, `ripper_4g`): `25.0m/s683`: 72.03%, `50.0m/s1401`: 72.41%
- **`r18_stage2_448_selfkd_ws`** (`vid_vit5_s8_mfcorr16_128m`, `work_a`): `15.0m/s361`: 66.65%, `30.0m/s807`: 68.80%
- **`r18_vit5_s8_sprint_deep_memiou_srv`** (`vid_vit5_s8_sprint_deep_memiou_128m`, `cashew_a`): `15.0m/s775`: 60.66%, `30.0m/s1548`: 63.66%
- **`r18_vit5_s8_sprint_multimask_srv`** (`vid_vit5_s8_sprint_multimask_128m`, `acorn_a`): `15.0m/s752`: 61.48%, `30.0m/s1503`: 65.21%
- **`r19_champ_sprint_ps4_memv3_4g`** (`vid_vit5_s8_sprint_ps4_memv3_128m`, `foureyes_4g`): `30.0m/s1258`: 66.43%, `60.0m/s2513`: 70.45%
- **`r19_hgha_ps4_memv3_srv`** (`vid_hgha_ps4_memv3_128m`, `cashew_a`): `15.0m/s725`: 59.66%, `30.0m/s1452`: 65.06%
- **`r19_stage2_448_hfm_ws`** (`vid_vit5_s8_mfcorr16_128m`, `work_a`): `15.0m/s488`: 67.23%, `30.0m/s994`: 68.40%
- **`r19_stage2_448_ps4_memv3_champ_sprint_4g`** (`vid_vit5_s8_sprint_ps4_memv3_128m`, `ripper_4g`): `25.0m/s681`: 72.29%, `50.0m/s1388`: 73.67%
- **`r19_vit5_s8_sprint_ps4_memv3_srv`** (`vid_vit5_s8_sprint_ps4_memv3_128m`, `acorn_a`): `15.0m/s774`: 59.85%, `30.0m/s1550`: 63.75%
- **`r1_ha_interleaved`** (`vid_ha_interleaved_st_128m`, `ripper_a`): `15.0m/s286`: 25.21%, `30.0m/s566`: 29.96%
- **`r1_hhaa_2d1d_pyr`** (`vid_hhaa_2d1d_pyr_128m`, `ripper_b`): `15.0m/s272`: 23.36%, `30.0m/s540`: 28.85%
- **`r1_hhaa_3d_native_srv`** (`vid_hhaa_3d_native_128m`, `acorn_a`): `15.0m/s259`: 22.44%, `30.0m/s516`: 26.41%
- **`r1_hhaa_wide`** (`vid_hhaa_wide_shallow_128m`, `foureyes_b`): `15.0m/s292`: 25.43%, `30.1m/s581`: 31.59%
- **`r1_hhaa_wide_srv`** (`vid_hhaa_wide_shallow_128m`, `cashew_a`): `15.0m/s352`: 26.38%, `30.1m/s703`: 32.30%
- **`r1_scratch_ctrl_wide`** (`vid_hhaa_wide_shallow_128m`, `work_a`): `15.0m/s514`: 19.27%, `30.0m/s1022`: 30.45%
- **`r1_vit5_ha_iso`** (`vid_vit5_ha_3d_iso_128m`, `foureyes_a`): `15.0m/s295`: 24.40%, `30.0m/s582`: 33.49%
- **`r20_hgha_s8corr_srv`** (`vid_hgha_s8corr_128m`, `cashew_a`): `15.0m/s710`: 59.25%, `30.0m/s1422`: 63.97%
- **`r20_stage2_448_lookalike_tversky_ws`** (`vid_vit5_s8_mfcorr16_128m`, `work_a`): `15.0m/s488`: 67.41%, `30.0m/s994`: 67.18%
- **`r20_stage2_448_ps4_clean_champ_sprint_4g`** (`vid_vit5_s8_sprint_ps4_memv3_128m`, `foureyes_4g`): `25.0m/s663`: 71.59%, `50.0m/s1354`: 73.14%
- **`r20_stage2_448_s8corr_champ_sprint_4g`** (`vid_vit5_s8_sprint_s8corr_128m`, `ripper_4g`): `25.0m/s670`: 73.23%, `50.0m/s1367`: 73.83%
- **`r20_vit5_s8_sprint_s8corr_srv`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s758`: 60.82%, `30.0m/s1518`: 64.22%
- **`r21_ablate_ms8film_sprint_2g`** (`vid_vit5_s8_sprint_ms8film_128m`, `acorn_a`): `15.0m/s748`: 59.16%, `30.0m/s1501`: 64.20%
- **`r21_ablate_s8heavy_sprint_2g`** (`vid_vit5_s8heavy_sprint_128m`, `cashew_a`): `15.0m/s716`: 58.62%, `30.0m/s1433`: 64.14%
- **`r21_champ_s8heavy_sprint_4g`** (`vid_vit5_s8heavy_sprint_128m`, `foureyes_4g`): `30.0m/s1162`: 65.85%, `60.0m/s2315`: 69.23%
- **`r21_stage2_448_fullvideo_kd_2g`** (`vid_vit5_s8_mfcorr16_128m`, `work_a`): `15.0m/s462`: 68.94%, `30.0m/s957`: 67.68%
- **`r21_stage2_448_ms8film_fv_champ_sprint_4g`** (`vid_vit5_s8_sprint_ms8film_128m`, `ripper_4g`): `25.0m/s630`: 73.64%, `50.0m/s1303`: 74.44%
- **`r22_ablate_mems8_server2g`** (`vid_vit5_s8_sprint_mems8_128m`, `cashew_a`): `15.0m/s737`: 58.19%, `30.0m/s1474`: 62.37%
- **`r22_aug_ctrl_s8corr_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `foureyes_a`): `15.0m/s633`: 56.46%, `30.0m/s1256`: 62.95%
- **`r22_aug_p1_cam_affine_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `foureyes_b`): `15.0m/s657`: 52.35%, `30.0m/s1317`: 63.38%
- **`r22_aug_p2_copy_paste_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `ripper_a`): `15.0m/s656`: 54.47%, `30.0m/s1306`: 64.77%
- **`r22_aug_p3_video_photo_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `ripper_b`): `15.0m/s665`: 57.93%, `30.0m/s1330`: 63.79%
- **`r22_ctrl_s8corr_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s752`: 60.21%, `30.0m/s1503`: 65.64%
- **`r22_pilot_teacher_none_s8corr_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s891`: 55.88%, `30.0m/s1773`: 61.32%
- **`r23_aug_p1p4_teacher_none_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s900`: 56.84%, `30.0m/s1794`: 62.37%
- **`r23_aug_stack_p1p4_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s753`: 59.30%, `30.0m/s1509`: 63.56%
- **`r23_scale12h_distill_s8corr_4g`** (`vid_vit5_s8_sprint_s8corr_128m`, `ripper_4g`): `30.0m/s1283`: 63.05%, `60.0m/s2549`: 69.62%, `90.0m/s3808`: 73.01%, `120.0m/s5067`: 74.24%, `150.1m/s6341`: 74.35%, `180.1m/s7593`: 75.27%, `210.1m/s8846`: 75.57%, `240.1m/s10095`: 76.84%, `270.1m/s11346`: 76.11%, `300.2m/s12596`: 77.80%, `330.2m/s13845`: 77.38%, `360.2m/s15097`: 77.23%, `390.2m/s16520`: 77.06%, `420.2m/s17941`: 77.46%, `450.2m/s19363`: 77.25%, `480.2m/s20783`: 78.25%, `510.2m/s22205`: 77.66%, `540.2m/s23627`: 78.34%, `570.3m/s25051`: 78.96%, `600.3m/s26472`: 79.75%, `630.3m/s27896`: 80.08%, `660.3m/s29317`: 80.46%, `690.3m/s30738`: 80.40%
- **`r23_scale12h_scratch_tnone_s8corr_4g`** (`vid_vit5_s8_sprint_s8corr_128m`, `foureyes_4g`): `30.0m/s1408`: 61.83%, `60.0m/s2796`: 65.00%, `90.0m/s4181`: 69.93%, `120.0m/s5560`: 70.98%, `150.1m/s6944`: 70.01%, `180.1m/s8305`: 71.64%, `210.1m/s9676`: 72.69%, `240.1m/s11048`: 73.48%, `270.1m/s12416`: 73.75%, `300.1m/s13786`: 74.33%, `330.2m/s15157`: 74.15%, `360.2m/s16523`: 75.31%, `390.2m/s17894`: 75.19%, `420.2m/s19270`: 75.19%, `450.2m/s20648`: 75.23%, `480.2m/s22020`: 75.52%, `510.2m/s23395`: 75.53%, `540.3m/s24769`: 76.25%, `570.3m/s26141`: 75.40%, `600.3m/s27513`: 75.85%, `630.3m/s28889`: 77.22%, `660.3m/s30263`: 78.22%, `690.3m/s31636`: 77.63%
- **`r23_tbptt_8plus8_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `cashew_a`): `15.0m/s382`: 46.01%, `30.0m/s765`: 58.78%
- **`r24_aug_c1_occluder_sweep_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s757`: 61.54%, `30.0m/s1519`: 65.63%
- **`r24_aug_p1p4c1_teacher_none_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s899`: 53.67%, `30.0m/s1794`: 63.47%
- **`r24_aug_p4a_varstride_only_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `cashew_a`): `15.0m/s764`: 58.72%, `30.0m/s1529`: 64.31%
- **`r25_arch_compmem_only_server2g`** (`vid_vit5_s8_sprint_compmem_only_128m`, `cashew_a`): `15.0m/s760`: 59.71%, `30.0m/s1522`: 64.00%
- **`r25_arch_reidptr_server2g`** (`vid_vit5_s8_sprint_reidptr_128m`, `acorn_a`): `15.0m/s740`: 60.71%, `30.0m/s1483`: 63.98%
- **`r25_arch_reidptr_teacher_none_2g`** (`vid_vit5_s8_sprint_reidptr_128m`, `work_a`): `15.0m/s881`: 52.71%, `30.0m/s1758`: 60.07%
- **`r26_s2_448p_t8_ctrl_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s460`: 68.45%, `30.0m/s938`: 69.45%
- **`r26_s2_448p_tbptt8p8_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `cashew_a`): `15.1m/s231`: 66.39%, `30.1m/s469`: 67.21%
- **`r26_tnone_p1p4_boomerang25_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s893`: 54.88%, `30.0m/s1781`: 62.08%
- **`r27_s2_448p_lightaug_c1p4b_adapt_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `cashew_a`): `15.0m/s460`: 65.43%, `30.0m/s938`: 69.51%
- **`r27_s2_448p_selfkd_ttahflip_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s268`: 68.10%, `30.1m/s648`: 66.02%
- **`r27_tnone_p1_p4b_novarstride_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s890`: 57.90%, `30.0m/s1776`: 63.02%
- **`r28_s2_448p_c1_15_solo_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s454`: 68.47%, `30.0m/s932`: 69.32%
- **`r28_s2_448p_pure_gt_tnone_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `cashew_a`): `15.0m/s497`: 66.35%, `30.0m/s994`: 67.45%
- **`r28_tnone_p1p4_lookalike25_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s891`: 55.61%, `30.0m/s1775`: 60.79%
- **`r29_aug_lookalike25_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s752`: 56.17%, `30.0m/s1507`: 63.69%
- **`r29_s2_448p_lookalike25_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `cashew_a`): `15.0m/s460`: 65.77%, `30.1m/s939`: 67.55%
- **`r29_tnone_p1p4_p3soft_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s889`: 54.33%, `30.0m/s1775`: 62.75%
- **`r2_drop40_768full`** (`vid_hhha_st_heavy_128m`, `ripper_a`): `15.0m/s565`: 26.64%, `30.0m/s1320`: 30.98%
- **`r2_drop50_512feat`** (`vid_hhha_st_heavy_128m`, `ripper_b`): `15.0m/s725`: 28.29%, `30.0m/s1495`: 40.66%
- **`r2_featonly512`** (`vid_hhha_st_heavy_128m`, `foureyes_b`): `15.0m/s718`: 24.19%, `30.0m/s1432`: 38.21%
- **`r2_full512_decay`** (`vid_hhha_st_heavy_128m`, `foureyes_a`): `15.0m/s642`: 28.89%, `30.0m/s1268`: 32.80%
- **`r2_hhha_feat512_srv`** (`vid_hhha_st_heavy_128m`, `cashew_a`): `15.0m/s853`: 29.41%, `30.0m/s1703`: 42.72%
- **`r2_hhha_lr12e4_ws`** (`vid_hhha_st_heavy_128m`, `work_a`): `15.0m/s863`: 26.49%, `30.0m/s1718`: 31.11%
- **`r2_vit5_feat512_srv`** (`vid_vit5_ha_3d_iso_128m`, `acorn_a`): `15.0m/s984`: 27.35%, `30.0m/s1967`: 37.46%
- **`r30_s2_448p_lookalike10_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s458`: 67.88%, `30.0m/s936`: 69.02%
- **`r30_s2_448p_lr3e4_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `cashew_a`): `15.0m/s460`: 69.40%, `30.0m/s937`: 69.69%
- **`r30_tnone_p1p4_p3soft_gray05_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s890`: 55.69%, `30.0m/s1776`: 63.67%
- **`r31_w25_arch45_compic2_server2g`** (`vid_vit5_s8_sprint_compic2_128m`, `cashew_a`): `15.0m/s846`: 60.41%, `30.0m/s1696`: 65.29%
- **`r31_w25_ctrl_s8corr_server2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `acorn_a`): `15.0m/s857`: 60.00%, `30.0m/s1717`: 65.79%
- **`r31_w25_orthrope_tnone_p1p4p3_2g`** (`vid_vit5_s8_sprint_s8corr_orthrope_128m`, `work_a`): `15.0m/s1060`: 59.23%, `30.0m/s2111`: 62.33%
- **`r32_s2_448p_3h_champ12h_distill_4g`** (`vid_vit5_s8_sprint_s8corr_128m`, `ripper_4g`): `30.0m/s1860`: 78.46%, `60.0m/s3717`: 81.04%, `90.1m/s5571`: 79.82%, `120.1m/s7639`: 80.41%, `150.1m/s9705`: 80.36%
- **`r32_s2_448p_3h_champ12h_tnone_4g`** (`vid_vit5_s8_sprint_s8corr_128m`, `foureyes_4g`): `30.0m/s2030`: 76.82%, `60.0m/s4051`: 77.31%, `90.0m/s6081`: 77.38%, `120.0m/s8109`: 78.06%, `150.0m/s10128`: 77.65%
- **`r32_w25_ctrl_s8corr_tnone_p1p4p3_2g`** (`vid_vit5_s8_sprint_s8corr_128m`, `work_a`): `15.0m/s1058`: 58.61%, `30.0m/s2108`: 65.01%
- **`r32_w25_orthrope_server2g`** (`vid_vit5_s8_sprint_s8corr_orthrope_128m`, `acorn_a`): `15.0m/s858`: 60.99%, `30.0m/s1721`: 64.87%
- **`r32_w25_s2_448p_compic2_ws_server2g`** (`vid_vit5_s8_sprint_compic2_128m`, `cashew_a`): `15.0m/s517`: 67.55%, `30.0m/s1046`: 68.73%
- **`r33_w25_compic2_orthrope_seed43_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s847`: 61.17%, `30.0m/s1700`: 63.72%
- **`r33_w25_compic2_orthrope_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s846`: 57.84%, `30.0m/s1698`: 64.08%
- **`r33_w25_compic2_orthrope_tnone_p1p4p3_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1031`: 58.94%, `30.0m/s2058`: 65.88%
- **`r34_w25_compic2_orthrope_lr22e4_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s847`: 58.45%, `30.0m/s1697`: 64.29%
- **`r34_w25_compic2_orthrope_p1p4_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s846`: 57.67%, `30.0m/s1698`: 63.19%
- **`r34_w25_compic2_orthrope_tnone_lr22e4_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1036`: 60.37%, `30.0m/s2069`: 64.08%
- **`r35_s2_448p_cobasin_fork_distill_4g`** (`vid_vit5_s8_sprint_s8corr_128m`, `ripper_4g`): `138.0m/s8899`: 80.54%, `168.0m/s10967`: 81.10%
- **`r35_s2_448p_cobasin_fork_tnone_4g`** (`vid_vit5_s8_sprint_s8corr_128m`, `foureyes_4g`): `138.0m/s9322`: 78.53%, `168.0m/s11328`: 78.15%
- **`r35_w25_compic2_orthrope_lr22e4_p1p4_p3soft_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s841`: 55.81%, `30.0m/s1688`: 63.10%
- **`r35_w25_compic2_orthrope_lr22e4_p1p4_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s848`: 59.53%, `30.0m/s1703`: 65.90%
- **`r35_w25_compic2_orthrope_tnone_lr18e4_selectmix_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1032`: 57.64%, `30.0m/s2061`: 64.48%
- **`r36_w26_compic2_orthrope_T10_p1p4_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s642`: 53.37%, `30.0m/s1287`: 62.52%
- **`r36_w26_s2_448p_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s588`: 68.67%, `30.0m/s1183`: 69.31%
- **`r36_w26_s2_512p_compic2_lkp10_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s385`: 64.76%, `30.0m/s799`: 66.91%
- **`r36_w26_scale12h_distill_compic2_orthrope_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1398`: 65.00%, `60.0m/s2790`: 69.81%, `90.0m/s4183`: 72.73%, `120.1m/s5574`: 73.60%, `150.1m/s6970`: 76.89%, `180.1m/s8363`: 77.59%, `210.1m/s9755`: 77.87%, `240.1m/s11149`: 77.61%, `270.1m/s12546`: 77.86%, `300.1m/s13939`: 78.81%, `330.2m/s15332`: 80.02%, `360.2m/s16724`: 78.79%, `390.2m/s18331`: 78.50%, `420.2m/s19935`: 77.95%, `450.2m/s21539`: 78.47%, `480.2m/s23146`: 78.57%, `510.2m/s24751`: 78.93%, `540.2m/s26359`: 79.15%, `570.3m/s27964`: 79.69%, `600.3m/s29567`: 79.39%, `630.3m/s31165`: 79.43%, `660.3m/s32764`: 79.89%, `690.3m/s34365`: 80.00%
- **`r36_w26_scale12h_tnone_compic2_orthrope_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1581`: 61.26%, `60.0m/s3152`: 68.39%, `90.0m/s4722`: 68.54%, `120.0m/s6295`: 71.19%, `150.1m/s7869`: 72.60%, `180.1m/s9438`: 72.68%, `210.1m/s11012`: 74.72%, `240.1m/s12586`: 75.47%, `270.1m/s14168`: 74.31%, `300.1m/s15747`: 75.33%, `330.1m/s17320`: 75.24%, `360.1m/s18896`: 75.28%, `390.1m/s20470`: 75.97%, `420.1m/s22043`: 76.64%, `450.1m/s23620`: 76.45%, `480.2m/s25198`: 76.59%, `510.2m/s26776`: 77.37%, `540.2m/s28355`: 77.93%, `570.2m/s29931`: 78.39%, `600.2m/s31504`: 77.63%, `630.2m/s33081`: 77.94%, `660.2m/s34659`: 78.02%, `690.3m/s36235`: 78.44%
- **`r37_w26_s2_448p_compic2_from_p1p4_lkp10_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s473`: 65.34%, `30.0m/s964`: 68.04%
- **`r37_w26_s2_448p_compic2_lkp10_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s475`: 65.54%, `30.0m/s969`: 68.70%
- **`r37_w26_s3_512p_from448p_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s475`: 66.18%, `30.1m/s949`: 68.79%
- **`r38_w26_canaryA_v4qa_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s987`: 59.04%, `30.0m/s1982`: 63.59%
- **`r38_w26_s2_448p_compic2_lkp00_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s470`: 68.13%, `30.0m/s966`: 68.29%
- **`r38_w26_s3_512p_from448p_compic2_lkp10_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s391`: 69.53%, `30.0m/s807`: 67.26%
- **`r39_w26_canaryA2_fixedqa_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1013`: 55.51%, `30.0m/s2019`: 62.22%
- **`r39_w26_s2_448p_compic2_lkp10_dist03_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.1m/s475`: 65.89%, `30.1m/s955`: 67.73%
- **`r39_w26_s2_448p_compic2_lkp10_mose30_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s478`: 68.94%, `30.0m/s973`: 70.02%
- **`r3_ha_interleaved`** (`vid_ha_interleaved_st_128m`, `ripper_a`): `15.0m/s703`: 27.18%, `30.0m/s1445`: 35.33%
- **`r3_hhaa_wide`** (`vid_hhaa_wide_shallow_128m`, `ripper_b`): `15.0m/s729`: 26.89%, `30.0m/s1502`: 34.05%
- **`r3_hhha_drop35_768feat_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`): `15.0m/s768`: 30.92%, `30.0m/s1717`: 39.69%
- **`r3_hhha_drop50_512feat_srv`** (`vid_hhha_st_heavy_128m`, `cashew_a`): `15.0m/s853`: 28.46%, `30.0m/s1757`: 44.40%
- **`r3_hhha_heavy`** (`vid_hhha_st_heavy_128m`, `foureyes_a`): `15.0m/s677`: 26.93%, `30.0m/s1390`: 36.11%
- **`r3_hhha_lr6e4_drop50_ws`** (`vid_hhha_st_heavy_128m`, `work_a`): `15.0m/s861`: 31.80%, `30.0m/s1779`: 45.47%
- **`r3_vit5_ha_iso`** (`vid_vit5_ha_3d_iso_128m`, `foureyes_b`): `15.0m/s787`: 26.65%, `30.0m/s1637`: 34.86%
- **`r40_w26_ctrl_v3clean_compic2_lr22e4_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s825`: 59.76%, `30.0m/s1654`: 62.06%
- **`r40_w26_ctrl_v3clean_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1013`: 58.53%, `30.0m/s2017`: 64.90%
- **`r40_w26_s2_448p_compic2_lkp10_mose35_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s470`: 66.61%, `30.0m/s963`: 68.21%
- **`r41_w26_s2_448p_compic2_lkp05_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s468`: 67.26%, `30.1m/s954`: 68.88%
- **`r41_w26_s2_448p_compic2_lkp10_mose30_mlr2e4_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s478`: 68.55%, `30.0m/s969`: 70.07%
- **`r41_w26_v4clean_base_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1034`: 56.68%, `30.0m/s2061`: 61.21%
- **`r42_w26_canaryB_pillara_full_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1037`: 58.92%, `30.0m/s2068`: 61.54%
- **`r42_w26_s2_448p_compic2_lkp05_mose30_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s480`: 68.29%, `30.0m/s972`: 68.94%
- **`r42_w26_s2_448p_compic2_lkp05_mose30_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s480`: 65.99%, `30.0m/s952`: 68.95%
- **`r43_w27_compic2_orthrope_lr22e4_cl1_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s804`: 58.55%, `30.0m/s1620`: 62.63%
- **`r43_w27_s2_448p_3h_distill_compic2_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1760`: 78.19%, `60.0m/s3538`: 79.42%, `90.0m/s5315`: 80.09%, `120.0m/s7264`: 80.12%, `150.0m/s9203`: 80.11%
- **`r43_w27_s2_448p_3h_tnone_compic2_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1926`: 78.67%, `60.0m/s3850`: 78.95%, `90.0m/s5768`: 77.60%, `120.0m/s7687`: 79.54%, `150.0m/s9598`: 79.46%
- **`r43_w27_s2_448p_compic2_lkp05_mose30_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s488`: 66.68%, `30.0m/s983`: 66.92%
- **`r43_w27_v4clean_ctrl_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1014`: 57.24%, `30.0m/s2033`: 62.08%
- **`r44_w27_canaryC_wave12_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1018`: 56.31%, `30.0m/s2027`: 62.73%
- **`r44_w27_compic2_orthrope_lr22e4_cl0_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s848`: 60.72%, `30.0m/s1699`: 63.45%
- **`r44_w27_s2_448p_compic2_lkp05_mose30_emp04_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s493`: 70.19%, `30.0m/s1004`: 68.08%
- **`r45_w27_canaryB_pillara_full_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1003`: 57.14%, `30.0m/s2012`: 63.80%
- **`r45_w27_s2_448p_compic2_lkp05_mose30_emp04_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s492`: 67.37%, `30.0m/s1001`: 67.80%
- **`r45_w27_s2_448p_compic2_lkp05_mose30_emp04_mlr25e4_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s430`: 64.28%, `30.0m/s893`: 67.09%
- **`r46_w27_canaryD0_v4qa_full_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1014`: 56.24%, `30.0m/s2026`: 64.50%
- **`r46_w27_s2_448p_1h2_forkB_tnone_compic2_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `138.0m/s8813`: 79.17%, `168.0m/s10718`: 78.99%
- **`r46_w27_s2_448p_3h_puregt_from_distill_compic2_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1953`: 79.06%, `60.0m/s3903`: 80.39%, `90.0m/s5842`: 80.32%, `120.1m/s7795`: 80.60%, `150.1m/s9747`: 80.09%
- **`r46_w27_s2_448p_compic2_lkp05_mose30_emp04_tnone_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s523`: 69.65%, `30.0m/s1035`: 68.35%
- **`r46_w27_s2_448p_compic2_lkp05_mose30_emp05_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s481`: 66.32%, `30.0m/s972`: 68.89%
- **`r47_w27_canaryD_v4mega_qa_wave12_pc_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1016`: 58.98%, `30.0m/s2028`: 61.37%
- **`r47_w27_s2_448p_compic2_lkp05_mose30_emp04_T10_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s383`: 66.79%, `30.1m/s782`: 67.83%
- **`r47_w27_s2_448p_compic2_lkp05_mose30_emp04_kddrop25_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s473`: 66.74%, `30.0m/s988`: 68.42%
- **`r48_w27_s3_512p_1h5_puregt_from_soup_tnone_compic2_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1465`: 79.78%, `60.0m/s2936`: 79.87%
- **`r49_w28_canaryD2_v4mega_v2_moseprot_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1040`: 58.36%, `30.0m/s2067`: 63.60%
- **`r49_w28_s2_448p_1h_puregt_p1p2_from_distill_soup_4g`** (`vid_vit5_s8_sprint_compic2_reentry_orthrope_128m`, `ripper_4g`): `20.0m/s1311`: 80.68%, `40.0m/s2639`: 80.47%
- **`r49_w28_s2_448p_1h_puregt_p1p2_from_tnone_soup_4g`** (`vid_vit5_s8_sprint_compic2_reentry_orthrope_128m`, `foureyes_4g`): `20.0m/s1272`: 78.80%, `40.0m/s2559`: 79.08%
- **`r49_w28_s2_448p_compic2_2ts_pin2_lkp05_mose30_emp04_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s501`: 68.91%, `30.0m/s1018`: 67.94%
- **`r49_w28_s2_448p_compic2_reentry_lkp05_mose30_emp04_server2g`** (`vid_vit5_s8_sprint_compic2_reentry_orthrope_128m`, `acorn_a`): `15.0m/s494`: 66.49%, `30.0m/s969`: 67.08%
- **`r4_ha_inter_lr6e4`** (`vid_ha_interleaved_st_128m`, `ripper_b`): `15.0m/s712`: 27.41%, `30.0m/s1470`: 35.54%
- **`r4_hhaa2d1d_lr6e4`** (`vid_hhaa_2d1d_pyr_128m`, `ripper_a`): `15.0m/s643`: 27.81%, `30.0m/s1316`: 40.93%
- **`r4_hhha_384x640_stop50_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`): `15.0m/s853`: 32.77%, `30.0m/s1758`: 46.65%
- **`r4_hhha_512_stop65_srv`** (`vid_hhha_st_heavy_128m`, `cashew_a`): `15.0m/s851`: 31.51%, `30.0m/s1705`: 47.78%
- **`r4_hhha_lr6e4`** (`vid_hhha_st_heavy_128m`, `foureyes_a`): `15.0m/s676`: 26.97%, `30.0m/s1387`: 36.42%
- **`r4_vit5_384x640_lr5e4_ws`** (`vid_vit5_ha_3d_iso_128m`, `work_a`): `15.0m/s958`: 32.23%, `30.0m/s1989`: 45.65%
- **`r4_vit5_lr6e4`** (`vid_vit5_ha_3d_iso_128m`, `foureyes_b`): `15.0m/s786`: 23.61%, `30.0m/s1635`: 34.80%
- **`r50_w28_canaryE_v4mega_v2_savpw_fred_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1029`: 54.57%, `30.0m/s2056`: 63.15%
- **`r50_w28_s2_448p_compic2_occpw15_lkp05_mose30_emp04_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s494`: 68.57%, `30.0m/s1019`: 67.20%
- **`r50_w28_s2_448p_compic2_reentry_occpw15_lkp05_mose30_emp04_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_reentry_orthrope_128m`, `cashew_a`): `15.0m/s493`: 65.87%, `30.1m/s975`: 66.40%
- **`r50_w28_scale12h_v4mega_v2_distill_compic2_orthrope_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1451`: 63.23%, `60.0m/s2882`: 69.76%, `90.0m/s4312`: 72.29%, `120.0m/s5738`: 74.61%, `150.0m/s7165`: 75.20%, `180.1m/s8596`: 76.74%, `210.1m/s10027`: 77.64%, `240.1m/s11459`: 77.62%, `270.1m/s12892`: 77.35%, `300.1m/s14322`: 78.93%, `330.1m/s15751`: 78.89%, `360.1m/s17180`: 79.57%, `390.1m/s18844`: 79.14%, `420.1m/s20503`: 79.10%, `450.1m/s22163`: 79.12%, `480.1m/s23823`: 78.33%, `510.2m/s25487`: 78.33%, `540.2m/s27144`: 79.92%, `570.2m/s28807`: 80.40%, `600.2m/s30470`: 80.42%, `630.2m/s32124`: 80.71%, `660.2m/s33780`: 80.81%, `690.2m/s35433`: 80.91%
- **`r50_w28_scale12h_v4mega_v2_tnone_compic2_orthrope_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1644`: 60.95%, `60.0m/s3265`: 65.82%, `90.0m/s4889`: 69.78%, `120.1m/s6508`: 70.74%, `150.1m/s8129`: 70.59%, `180.1m/s9749`: 72.26%, `210.1m/s11369`: 72.97%, `240.1m/s12988`: 73.88%, `270.1m/s14614`: 73.89%, `300.1m/s16240`: 75.13%, `330.1m/s17864`: 74.43%, `360.1m/s19484`: 76.08%, `390.1m/s21105`: 74.65%, `420.1m/s22729`: 76.27%, `450.1m/s24353`: 76.50%, `480.1m/s25975`: 76.20%, `510.2m/s27598`: 76.17%, `540.2m/s29217`: 76.64%, `570.2m/s30835`: 76.92%, `600.2m/s32453`: 77.68%, `630.2m/s34069`: 77.64%, `660.2m/s35687`: 78.27%, `690.2m/s37306`: 78.18%
- **`r51_w28_canaryE1_v4mega_v2_savpw_only_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1023`: 57.74%, `30.0m/s2051`: 64.31%
- **`r51_w28_canaryF_v4mega_v2_wave3a_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1035`: 58.22%, `30.0m/s2072`: 63.71%
- **`r51_w28_s2_448p_v4mega_v2_compic2_lkp05_moseprot_emp04_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s490`: 68.39%, `30.0m/s1011`: 68.74%
- **`r51_w28_s2_448p_v4mega_v2_compic2_lkp05_moseprot_emp04_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s501`: 67.94%, `30.0m/s1017`: 68.35%
- **`r52_w28_canaryF2_v4mega_v2_wave3full_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1039`: 51.12%, `30.0m/s2068`: 62.56%
- **`r52_w29_s2_448p_compic2_p1_ddpsync_tau2_ohemvis_iou05_gn05_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s503`: 69.36%, `30.0m/s1002`: 68.37%
- **`r52_w29_s2_448p_compic2_p2_reentry_aux005_lrx5_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_reentry_orthrope_128m`, `cashew_a`): `15.0m/s450`: 68.01%, `30.1m/s913`: 67.49%
- **`r53_w29_s1_384p_v4mega_v2_p1_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1037`: 56.70%, `30.0m/s2062`: 64.81%
- **`r53_w29_s2_448p_compic2_p1_ddpsync_tau2_ohemvis_iou05_gn05_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s469`: 67.15%, `30.0m/s983`: 67.03%
- **`r53_w29_s2_448p_compic2_p1_dicevis_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s458`: 66.70%, `30.0m/s978`: 69.20%
- **`r54_w29_s1_384p_v4mega_v2_p1_dicevis_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1039`: 58.13%, `30.0m/s2068`: 65.47%
- **`r54_w29_s2_448p_compic2_p1_dicevis_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s495`: 68.58%, `30.0m/s1005`: 68.33%
- **`r54_w29_s2_448p_compic2_p1_dicevis_p3_bndft_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s494`: 69.71%, `30.0m/s999`: 68.81%
- **`r55_w29_canaryF2v2_v4mega_v2_wave3full_p1p4_dicevis_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1037`: 55.86%, `30.0m/s2068`: 64.72%
- **`r55_w29_s2_448p_compic2_p1_dicevis_emp030_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s454`: 67.78%, `30.0m/s949`: 70.75%
- **`r55_w29_s2_448p_compic2_p1_dicevis_emp050_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s497`: 69.40%, `30.0m/s1007`: 69.01%
- **`r56_w29_canaryF3_v4mega_v2_w3full_capped5pct_p1p4_dicevis_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1033`: 58.72%, `30.0m/s2054`: 65.86%
- **`r56_w29_s2_448p_compic2_p1_dicevis_occiou000_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s459`: 67.85%, `30.0m/s955`: 69.96%
- **`r56_w29_s2_448p_compic2_p1_dicevis_occiou025_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s495`: 69.15%, `30.0m/s1003`: 68.38%
- **`r57_w29_s1_384p_v4mega_v2_p1_dicevis_emp040_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1039`: 57.95%, `30.0m/s2065`: 65.77%
- **`r57_w29_s2_448p_compic2_p1_dicevis_occiou075_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s503`: 69.76%, `30.0m/s1021`: 69.94%
- **`r57_w29_s2_448p_compic2_p1_dicevis_tau45_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s465`: 66.81%, `30.1m/s978`: 69.63%
- **`r58_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1029`: 59.06%, `30.0m/s2046`: 65.37%
- **`r58_w29_s2_448p_compic2_p1_dicevis_tau325_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s501`: 69.16%, `30.0m/s1019`: 70.37%
- **`r58_w29_s2_448p_compic2_p1_dicevis_tau45_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s469`: 67.61%, `30.0m/s986`: 68.77%
- **`r59_w29_s1_384p_v4mega_v2_p1_dicevis_emp010_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1042`: 58.67%, `30.0m/s2063`: 66.22%
- **`r59_w29_s2_448p_3h_puregt_p1_dicevis_tau45_from_r50distill_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1992`: 79.89%, `60.0m/s3965`: 80.43%, `90.0m/s5946`: 81.25%, `120.0m/s7927`: 81.80%, `150.0m/s9909`: 82.01%
- **`r59_w29_s2_448p_3h_tnone_p1_dicevis_tau45_from_r50zt_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1936`: 78.31%, `60.0m/s3865`: 77.61%, `90.0m/s5809`: 78.01%, `120.0m/s7750`: 79.58%, `150.0m/s9693`: 79.86%
- **`r5_champ_hhha_4g`** (`vid_hhha_st_heavy_128m`, `foureyes_4g`): `25.0m/s1117`: 46.61%, `50.0m/s2228`: 57.51%
- **`r5_champ_vit5_4g`** (`vid_vit5_ha_3d_iso_128m`, `ripper_4g`): `25.0m/s1271`: 48.12%, `50.0m/s2539`: 57.15%
- **`r5_hhha_ult_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`): `15.0m/s853`: 33.66%, `30.0m/s1710`: 49.35%
- **`r5_hhha_ult_stop80_ws`** (`vid_hhha_st_heavy_128m`, `work_a`): `15.0m/s861`: 29.10%, `30.0m/s1713`: 44.90%
- **`r5_vit5_ult_srv`** (`vid_vit5_ha_3d_iso_128m`, `cashew_a`): `15.0m/s983`: 36.92%, `30.0m/s1973`: 44.98%
- **`r60_w29_canaryG_v5mega_p1p4_dicevis_emp020_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1024`: 58.07%, `30.0m/s2053`: 65.46%
- **`r60_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s459`: 66.95%, `30.0m/s974`: 68.41%
- **`r60_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s495`: 68.96%, `30.0m/s999`: 69.31%
- **`r61_w30_s1_384p_v4mega_v2_p1_dicevis_emp020_rgbm11_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1037`: 56.43%, `30.0m/s2060`: 65.74%
- **`r61_w30_s2_448p_compic2_p1_dicevis_tau45_vfl080_occw005_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s501`: 68.57%, `30.0m/s1018`: 70.02%
- **`r61_w30_s2_448p_compic2_p1_dicevis_tau60_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s500`: 69.01%, `30.0m/s1016`: 68.85%
- **`r62_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1039`: 58.46%, `30.0m/s2067`: 66.35%
- **`r62_w29_s2_448p_1h5_forkB_p1_dicevis_tau45_from_r59distill_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `120.0m/s7933`: 81.26%, `150.0m/s9906`: 81.70%
- **`r62_w29_s2_448p_compic2_p1_dicevis_tau45_emp030_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s502`: 69.37%, `30.1m/s1012`: 69.62%
- **`r62_w29_s2_448p_compic2_p1_dicevis_tau45_gneg00_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s466`: 67.20%, `30.0m/s974`: 68.34%
- **`r63_w29_s1_384p_v4mega_v2_p05void_p1p4_dicevis_emp020_tau45_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1037`: 57.35%, `30.0m/s2062`: 67.06%
- **`r63_w29_s2_448p_2h_tnone_p1_dicevis_tau45_s4201_from_r50zt_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1947`: 78.05%, `60.0m/s3887`: 77.82%, `90.0m/s5813`: 78.74%
- **`r63_w29_s2_448p_compic2_p1_dicevis_tau45_mlr4e4_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s483`: 67.65%, `30.0m/s985`: 67.98%
- **`r63_w29_s2_448p_compic2_p1_dicevis_tau45_mose35_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s503`: 66.59%, `30.0m/s1021`: 69.14%
- **`r64_w29_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_wsdlin_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1041`: 58.30%, `30.0m/s2063`: 65.81%
- **`r64_w29_s2_448p_3h_distill_p1_dicevis_tau45_s1337_from_r50distill_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1788`: 80.17%, `60.0m/s3586`: 80.65%, `90.1m/s5382`: 81.84%, `120.1m/s7360`: 81.96%, `150.1m/s9343`: 81.92%
- **`r64_w29_s2_448p_compic2_p1_dicevis_tau45_maxobj5_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s469`: 67.39%, `30.0m/s958`: 70.94%
- **`r64_w29_s2_448p_compic2_p1_dicevis_tau45_tcd15_vdeg10_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s503`: 68.55%, `30.0m/s1019`: 69.44%
- **`r65_w31_s1_384p_v4mega_v2_p1_sensvis_objptr_gpeak_reapp20_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1029`: 57.64%, `30.0m/s2053`: 64.78%
- **`r65_w31_s2_448p_compic2_p1_dicevis_tau45_normuon95_wdlin_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s491`: 69.07%, `30.0m/s976`: 68.74%
- **`r65_w31_s2_448p_compic2_qmk2_p1_dicevis_tau45_server2g`** (`vid_vit5_s8_sprint_compic2_qmk2_orthrope_128m`, `acorn_a`): `15.0m/s464`: 68.84%, `30.0m/s947`: 68.79%
- **`r66_w29_canaryG2_v5mega_nop05halo_p1p4_dicevis_emp020_tau45_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s870`: 55.98%, `30.0m/s1894`: 64.64%
- **`r66_w29_s2_448p_compic2_p1_dicevis_tau45_gclip5_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s503`: 67.43%, `30.0m/s1023`: 68.57%
- **`r66_w29_scale12h_v4mega_v2_tnone_p1_dicevis_emp020_tau45_compic2_orthrope_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1644`: 63.83%, `60.0m/s3268`: 70.70%, `90.0m/s4885`: 71.16%, `120.1m/s6509`: 73.84%, `150.1m/s8122`: 74.33%, `180.1m/s9736`: 75.36%, `210.1m/s11338`: 76.42%, `240.1m/s12956`: 77.35%, `270.1m/s14579`: 77.90%, `300.1m/s16197`: 78.27%, `330.1m/s17791`: 77.87%, `360.1m/s19404`: 77.07%, `390.1m/s21007`: 78.63%, `420.2m/s22617`: 78.21%, `450.2m/s24224`: 79.05%, `480.2m/s25829`: 78.81%, `510.2m/s27441`: 79.36%, `540.2m/s29046`: 79.07%, `570.2m/s30656`: 78.87%, `600.2m/s32265`: 79.87%, `630.2m/s33874`: 80.29%, `660.3m/s35483`: 80.35%, `690.3m/s37094`: 80.13%
- **`r66_w31_s2_448p_compic2_p1_dicevis_tau45_gpeak_ptrstr2_ptrlr3_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s491`: 67.29%, `30.0m/s1009`: 70.55%
- **`r67_w32_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_objxfix_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1037`: 58.02%, `30.0m/s2062`: 64.97%
- **`r68_w29_canaryH_v4plus_w4t1_pchard_p1p4_dicevis_emp020_tau45_compic2_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1019`: 60.23%, `30.0m/s2049`: 66.49%
- **`r68_w29_s2_448p_compic2_p1_dicevis_tau45_tstop25_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s506`: 69.99%, `30.0m/s1011`: 68.49%
- **`r68_w29_s2_512p_compic2_p1_dicevis_tau45_cleanbase_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s404`: 67.98%, `30.0m/s831`: 66.45%
- **`r68_w29_scale12h_v4mega_v2_distill_p1_dicevis_emp020_tau45_compic2_orthrope_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1454`: 66.53%, `60.0m/s2890`: 71.40%, `90.0m/s4324`: 77.16%, `120.0m/s5749`: 77.22%, `150.0m/s7176`: 78.87%, `180.0m/s8606`: 78.99%, `210.0m/s10034`: 79.74%, `240.0m/s11463`: 79.53%, `270.1m/s12893`: 80.51%, `300.1m/s14321`: 81.18%, `330.1m/s15749`: 81.90%, `360.1m/s17172`: 81.83%, `390.1m/s18827`: 81.29%, `420.1m/s20479`: 80.69%, `450.1m/s22133`: 81.18%, `480.1m/s23784`: 80.35%, `510.1m/s25442`: 80.48%, `540.2m/s27095`: 81.38%, `570.2m/s28749`: 82.28%, `600.2m/s30406`: 81.84%, `630.2m/s32059`: 82.27%, `660.2m/s33711`: 81.66%, `690.2m/s35366`: 81.85%
- **`r69_w33_p1a_hhaa4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g`** (`vid_vit5_s8_sprint_hhaa4_compic2_orthrope_128m`, `work_a`): `15.0m/s1006`: 57.03%, `30.0m/s1994`: 64.01%
- **`r69_w33_p1b_s2detail_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s851`: 58.23%, `30.0m/s1708`: 63.47%
- **`r69_w33_p2_seqcarry8p8_t2ts_drop10_s2_448p_compic2_p1_dicevis_tau45_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s472`: 68.96%, `30.0m/s959`: 70.15%
- **`r6_3stage_memkd_occ_ws`** (`vid_hhha_st_heavy_128m`, `work_a`): `15.0m/s861`: 27.58%, `30.0m/s1691`: 39.61%
- **`r6_base_hhha`** (`vid_hhha_st_heavy_128m`, `foureyes_a`): `15.0m/s687`: 26.85%, `30.0m/s1362`: 41.37%
- **`r6_dual_dinov2_srv`** (`vid_hhha_st_heavy_128m`, `cashew_a`): `15.0m/s788`: 32.10%, `30.0m/s1585`: 44.31%
- **`r6_muon_wsd_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`): `15.0m/s842`: 28.00%, `30.0m/s1687`: 51.25%
- **`r6_vit5_convstem_hhha`** (`vid_vit5_convstem_hhha_128m`, `ripper_a`): `15.0m/s766`: 28.58%, `30.0m/s1521`: 40.03%
- **`r6_vit5_hhha_iso`** (`vid_vit5_hhha_3d_iso_128m`, `foureyes_b`): `15.0m/s824`: 27.27%, `30.0m/s1653`: 41.02%
- **`r6_vit5_resformer_hhha`** (`vid_vit5_resformer_hhha_128m`, `ripper_b`): `15.0m/s754`: 30.31%, `30.0m/s1505`: 38.13%
- **`r70_w29_s1_384p_v4mega_v2_skd_zt3fam_w050_t20_tstop50_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s665`: 53.68%, `30.0m/s1517`: 62.97%
- **`r70_w29_s2_448p_skd_dist4fam_ttahflip_w050_t20_tstop50_tnone_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s292`: 67.28%, `30.0m/s710`: 69.60%
- **`r70_w29_s2_448p_skd_dist4fam_w050_t20_tstop50_tnone_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s371`: 69.13%, `30.0m/s794`: 68.14%
- **`r71_w34_p1_gaga4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g`** (`vid_vit5_s8_sprint_gaga4_compic2_orthrope_128m`, `work_a`): `15.0m/s1053`: 58.62%, `30.0m/s2113`: 67.45%
- **`r71_w34_p1p2_gaga4_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g`** (`vid_vit5_s8_sprint_gaga4_compic2_orthrope_128m`, `acorn_a`): `15.0m/s929`: 58.72%, `30.0m/s1869`: 64.25%
- **`r71_w34_p2_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s912`: 56.62%, `30.0m/s1819`: 64.24%
- **`r72_w29_ctrl_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s911`: 57.22%, `30.0m/s1820`: 63.99%
- **`r72_w34_p2_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1042`: 58.76%, `30.0m/s2068`: 64.43%
- **`r72_w34_p3p2_gaga4_s8hg_wy4_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_server2g`** (`vid_vit5_s8_sprint_gaga4_s8hg_compic2_orthrope_128m`, `acorn_a`): `15.0m/s946`: 59.11%, `30.0m/s1891`: 65.80%
- **`r73_w35_p1_worep_chroncd30_s2_448p_compic2_p1_dicevis_tau45_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s495`: 69.41%, `30.0m/s1012`: 70.33%
- **`r73_w35_p1p2_worep_chroncd30_lwspread30_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1000`: 58.81%, `30.0m/s2002`: 65.27%
- **`r73_w35_p2_lwspread30_s2_448p_compic2_p1_dicevis_tau45_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s501`: 70.00%, `30.0m/s1017`: 70.03%
- **`r74_w29_costaper30_60_s2_448p_compic2_p1_dicevis_tau45_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s501`: 68.79%, `30.0m/s1005`: 68.94%
- **`r74_w35_worep_only_s1_384p_v4mega_v2_p1_dicevis_emp020_tau45_tnone_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1007`: 58.92%, `30.0m/s1956`: 64.64%
- **`r74_w35_worep_only_s2_448p_compic2_p1_dicevis_tau45_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `15.0m/s434`: 69.03%, `30.0m/s950`: 69.50%
- **`r75_w29_s2_448p_3h_tnone_p1_dicevis_tau45_from_r66zt_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1963`: 80.38%, `60.0m/s3903`: 80.38%, `90.0m/s5849`: 80.11%, `120.0m/s7792`: 80.42%, `150.1m/s9729`: 80.95%
- **`r75_w29_s2_448p_3h_tnone_p1_dicevis_tau45_s4201_from_r66zt_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `30.0m/s939`: 79.64%, `60.0m/s2094`: 80.24%, `90.0m/s3323`: 81.01%, `120.0m/s4552`: 79.49%, `150.0m/s5782`: 79.88%
- **`r75_w29_s2_448p_3h_tnone_v4mega_v2_p1_dicevis_tau45_s1337_from_r66zt_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `30.0m/s1078`: 79.60%, `60.0m/s2144`: 80.25%, `90.1m/s3229`: 80.16%, `120.1m/s4289`: 79.78%, `150.1m/s5316`: 80.46%
- **`r75_w29_s2_448p_45m_tnone_p1_dicevis_emp020_tau45_s777_from_r66zt_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s497`: 79.79%, `30.1m/s1018`: 80.08%
- **`r76_w29_s2_448p_3h_distill_p1_dicevis_tau45_s1337_from_r68distill_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `30.0m/s994`: 82.12%, `60.0m/s1994`: 82.64%, `90.1m/s2998`: 82.15%, `120.1m/s4071`: 82.69%, `150.1m/s5143`: 82.16%
- **`r76_w29_s2_448p_3h_distill_p1_dicevis_tau45_s4201_from_r68distill_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1617`: 82.18%, `60.0m/s3356`: 82.18%, `90.1m/s5093`: 82.64%, `120.1m/s7020`: 82.58%, `150.1m/s8946`: 83.03%
- **`r76_w29_s2_448p_3h_puregt_p1_dicevis_tau45_from_r68distill_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1988`: 82.85%, `60.0m/s3970`: 82.86%, `90.0m/s5953`: 82.88%, `120.0m/s7936`: 83.58%, `150.0m/s9919`: 83.55%
- **`r76_w29_s2_448p_3h_puregt_v4mega_v2_p1_dicevis_tau45_s777_from_r68distill_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `30.0m/s1075`: 81.95%, `60.0m/s2155`: 83.19%, `90.0m/s3124`: 82.47%, `120.1m/s4208`: 81.74%, `150.1m/s5291`: 82.39%
- **`r77_w29_s1_384p_45m_v6_mega_clean_ws2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1001`: 56.60%, `30.0m/s1915`: 64.69%
- **`r78_w36p3_s2_448p_3h_puregt_decoupled_clip_from_r68_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s2012`: 82.63%, `60.0m/s4011`: 82.81%, `90.0m/s6003`: 82.99%, `120.0m/s7987`: 82.52%, `150.0m/s9973`: 83.40%
- **`r79_w36p2_s1_384p_45m_vispre_occ015_zbias_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s907`: 56.20%, `30.0m/s1811`: 64.23%
- **`r7_adamw_wsd_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`): `15.0m/s854`: 34.16%, `30.0m/s1710`: 47.79%
- **`r7_hhha_base_muon`** (`vid_hhha_st_heavy_128m`, `foureyes_a`): `15.0m/s668`: 24.68%, `30.0m/s1323`: 42.84%
- **`r7_hhha_memv2_muon`** (`vid_hhha_memv2_128m`, `ripper_a`): `15.0m/s658`: 26.09%, `30.0m/s1306`: 38.05%
- **`r7_muon_lr9e4_wsd_srv`** (`vid_hhha_st_heavy_128m`, `cashew_a`): `15.0m/s842`: 33.28%, `30.0m/s1686`: 54.90%
- **`r7_muon_wsd_lightdinov2_ws`** (`vid_hhha_st_heavy_128m`, `work_a`): `15.0m/s768`: 27.43%, `30.0m/s1541`: 42.42%
- **`r7_vit5_hhha_iso_muon`** (`vid_vit5_hhha_3d_iso_128m`, `foureyes_b`): `15.0m/s810`: 23.40%, `30.0m/s1620`: 47.16%
- **`r7_vit5_hhha_memv2_muon`** (`vid_vit5_hhha_memv2_128m`, `ripper_b`): `15.0m/s756`: 26.46%, `30.0m/s1508`: 37.29%
- **`r80_w36p1_s2_448p_3h_distill_lovasz025_s4201_from_r68_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1717`: 82.01%, `60.0m/s3441`: 81.09%
- **`r81_w36p1_s1_384p_45m_lovasz025_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s886`: 57.02%, `30.0m/s1769`: 64.17%
- **`r81_w36p2_s2_448p_3h_distill_vispre_occ015_zbias_s4201_from_r68_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1614`: 81.29%, `60.0m/s3346`: 82.64%, `90.1m/s5081`: 82.82%, `120.1m/s6744`: 83.23%, `150.1m/s8662`: 82.24%
- **`r81_w36p2_s2_448p_3h_puregt_vispre_occ015_zbias_s42_from_r68_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s2004`: 82.74%, `60.0m/s3989`: 81.88%, `90.0m/s5970`: 82.47%, `120.0m/s7944`: 83.11%, `150.0m/s9935`: 83.48%
- **`r82_w29_s1_384p_45m_v6b_pillarb_cured_ws2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s907`: 58.25%, `30.0m/s1792`: 65.24%
- **`r83_w36p2_s2_448p_3h_tnone_vispre_occ015_zbias_s4201_from_r66zt_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `30.0m/s1051`: 79.83%, `60.1m/s2103`: 80.40%, `90.1m/s3139`: 79.43%, `120.1m/s4233`: 80.25%, `150.1m/s5262`: 79.83%
- **`r83_w36p3_s1_384p_45m_decoupled_clip_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s913`: 56.92%, `30.0m/s1823`: 64.85%
- **`r84_w37p1a_s1_384p_45m_w36p2_objcross015_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s908`: 56.47%, `30.0m/s1812`: 63.14%
- **`r84_w37p1b_s2_448p_3h_distill_w36p2_sibfp025_s4201_from_r68_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1721`: 81.29%, `60.0m/s3450`: 81.50%, `90.0m/s5194`: 82.34%, `120.0m/s7114`: 83.17%, `150.0m/s9027`: 83.30%
- **`r84_w37p2a_s2_448p_3h_puregt_w36p2_iouswap025_s42_from_r68_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1978`: 81.41%, `60.1m/s3924`: 82.85%, `90.1m/s5869`: 82.63%, `120.1m/s7798`: 82.12%
- **`r85_w36p2_s2_448p_3h_tnone_vispre_occ015_zbias_s42_from_r66zt_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1986`: 79.88%, `60.0m/s3961`: 80.50%, `90.0m/s5938`: 80.51%, `120.0m/s7914`: 80.66%, `150.0m/s9885`: 80.84%
- **`r85_w37_s1_384p_45m_v6_mega_clean_lru512_ws2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1019`: 58.05%, `30.0m/s2043`: 65.68%
- **`r85_w37p1b_s1_384p_45m_w36p2_sibfp025_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s910`: 55.92%, `30.0m/s1815`: 62.68%
- **`r86_w36p2_s2_448p_3h_puregt_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `30.0m/s1071`: 81.75%, `60.0m/s2148`: 83.51%, `90.0m/s3231`: 82.16%, `120.0m/s4312`: 82.11%, `150.1m/s5341`: 82.64%
- **`r86_w36p2_w030_s1_384p_45m_vispre_occ030_zbias_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s909`: 55.39%, `30.0m/s1814`: 63.35%
- **`r86_w37_s1_384p_45m_v6b_pillarb_cured_lru512_ws2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1044`: 58.50%, `30.0m/s2078`: 65.25%
- **`r87_w36p2_s2_448p_3h_distill_tstop25_vispre_occ015_zbias_s1337_from_r68_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1730`: 81.44%, `60.0m/s3551`: 82.38%, `90.0m/s5482`: 83.06%, `120.0m/s7412`: 83.27%, `150.0m/s9333`: 81.98%
- **`r87_w36p2_synthocc15_s1_384p_45m_vispre_occ015_zbias_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s897`: 56.82%, `30.0m/s1801`: 63.52%
- **`r87_w37p3_s1_384p_45m_anchor_e4_m010_ws2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s920`: 57.69%, `30.0m/s1880`: 64.26%
- **`r88_w36p2_s2_448p_3h_distill_vispre_occ015_zbias_s1337_from_r68_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1776`: 81.62%, `60.0m/s3550`: 82.84%, `90.1m/s5324`: 83.05%, `120.1m/s7286`: 83.13%, `150.1m/s9244`: 81.85%
- **`r88_w36p2_zt_s2_448p_3h_tnone_v4mega_v2_vispre_occ015_zbias_s777_from_r66zt_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `30.0m/s1027`: 80.07%, `60.0m/s2082`: 79.84%, `90.0m/s3114`: 80.52%, `120.1m/s4179`: 80.82%, `150.1m/s5112`: 80.40%
- **`r88_w37p2b_s1_384p_45m_memqualv3_iouswap025_vispre015_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s851`: 57.88%, `30.0m/s1704`: 64.01%
- **`r88_w37p3_archonly_s1_384p_45m_anchor_e4_m000_ws2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1014`: 56.54%, `30.0m/s1883`: 64.10%
- **`r89_w36p2_ctrl_s1_384p_45m_v4mega_v2_vispre_occ015_zbias_ws2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `15.0m/s1002`: 56.01%, `30.0m/s2020`: 66.46%
- **`r89_w36p2_scale12h_v4mega_v2_distill_vispre_occ015_zbias_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1386`: 67.25%, `60.0m/s2757`: 72.33%, `90.0m/s4125`: 75.88%, `120.1m/s5493`: 76.04%, `150.1m/s6864`: 78.03%, `180.1m/s8236`: 79.17%, `210.1m/s9611`: 78.80%, `240.1m/s10985`: 78.44%, `270.1m/s12359`: 80.43%, `300.1m/s13731`: 80.37%, `330.1m/s15100`: 80.48%, `360.2m/s16469`: 80.69%, `390.2m/s18065`: 79.87%, `420.2m/s19659`: 80.77%, `450.2m/s21256`: 80.63%, `480.2m/s22857`: 80.58%, `510.2m/s24464`: 81.14%, `540.2m/s26065`: 80.21%, `570.2m/s27669`: 81.20%, `600.2m/s29280`: 82.04%, `630.2m/s30886`: 81.60%, `660.2m/s32488`: 81.82%, `690.3m/s34091`: 82.02%
- **`r89_w38_reapp25_s1_384p_45m_vispre_occ015_zbias_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s909`: 53.56%, `30.0m/s1816`: 63.52%
- **`r8_hhha_memv2_mlr9e4_maxq`** (`vid_hhha_memv2_128m`, `ripper_a`): `15.0m/s649`: 26.94%, `30.0m/s1292`: 44.41%
- **`r8_hhha_mlr14e4_maxq`** (`vid_hhha_st_heavy_128m`, `ripper_b`): `15.0m/s700`: 29.42%, `30.0m/s1398`: 54.08%
- **`r8_hhha_mlr9e4_maxq`** (`vid_hhha_st_heavy_128m`, `foureyes_a`): `15.0m/s658`: 27.38%, `30.0m/s1307`: 45.30%
- **`r8_muon_conv1x1_coswsd_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`): `15.0m/s841`: 42.12%, `30.0m/s1684`: 54.91%
- **`r8_muon_lr14e4_stop50_srv`** (`vid_hhha_st_heavy_128m`, `cashew_a`): `15.0m/s841`: 36.72%, `30.0m/s1734`: 57.81%
- **`r8_vit5_hhha_mlr14e4_ws`** (`vid_vit5_hhha_3d_iso_128m`, `work_a`): `15.0m/s976`: 38.46%, `30.0m/s1950`: 55.08%
- **`r8_vit5_hhha_mlr9e4_maxq`** (`vid_vit5_hhha_3d_iso_128m`, `foureyes_b`): `15.0m/s804`: 28.25%, `30.0m/s1609`: 46.42%
- **`r90_w36p2_s2_448p_3h_distill_v4mega_v2_vispre_occ015_zbias_s999_from_r68_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `30.0m/s997`: 80.75%, `60.0m/s1994`: 82.81%, `90.1m/s2950`: 81.81%, `120.1m/s3976`: 83.05%, `150.1m/s5005`: 82.38%
- **`r90_w36p2_scale12h_v4mega_v2_tnone_vispre_occ015_zbias_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1684`: 65.06%, `60.0m/s3345`: 71.60%, `90.0m/s5004`: 72.81%, `120.0m/s6665`: 73.88%, `150.1m/s8325`: 75.47%, `180.1m/s9984`: 75.59%, `210.1m/s11644`: 76.11%, `240.1m/s13305`: 77.57%, `270.1m/s14965`: 77.77%, `300.1m/s16622`: 78.48%, `330.1m/s18284`: 78.98%, `360.1m/s19946`: 78.59%, `390.2m/s21611`: 78.80%, `420.2m/s23279`: 78.06%, `450.2m/s24946`: 79.13%, `480.2m/s26616`: 79.38%, `510.2m/s28294`: 79.31%, `540.2m/s29959`: 79.16%, `570.2m/s31624`: 79.77%, `600.2m/s33289`: 80.17%, `630.2m/s34952`: 80.60%, `660.2m/s36619`: 81.21%, `690.2m/s38282`: 80.67%
- **`r91_w36p2_zt_lowlr_s2_448p_3h_tnone_v4mega_v2_vispre_occ015_zbias_s1337_from_r66zt_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `30.0m/s1052`: 79.58%, `60.0m/s2023`: 79.60%, `90.0m/s2995`: 80.04%, `120.1m/s4047`: 80.04%, `150.1m/s5098`: 80.41%
- **`r91_w38_reapp15_len12_s2_448p_3h_puregt_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `30.0m/s1071`: 81.58%, `60.1m/s2012`: 81.88%, `90.1m/s3040`: 82.03%, `120.1m/s4097`: 82.05%, `150.2m/s5165`: 82.44%
- **`r92_w36p2_lowlr_s2_448p_3h_distill_v4mega_v2_vispre_occ015_zbias_s777_from_r68_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `30.0m/s1002`: 82.10%, `60.0m/s1978`: 81.36%, `90.1m/s2978`: 82.08%, `120.1m/s3986`: 83.06%, `150.1m/s5050`: 83.06%
- **`r92_w36p2_s2_448p_3h_puregt_v6mega_clean_lru512_vispre_occ015_zbias_s999_from_r68_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `30.0m/s1217`: 83.83%, `60.0m/s2295`: 83.48%, `90.0m/s3305`: 82.79%, `120.0m/s4449`: 82.12%, `150.0m/s5468`: 82.20%
- **`r93_w36p2_dp0_s1_384p_45m_vispre_occ015_zbias_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `15.0m/s909`: 55.51%, `30.0m/s1815`: 63.85%
- **`r94_r89_s2_448p_3h_distill_v3clean_mose3_tstop50_s42_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1730`: 81.78%, `60.0m/s3460`: 82.01%, `90.1m/s5200`: 82.26%, `120.1m/s7126`: 82.93%, `150.1m/s9051`: 81.95%
- **`r94_r89_s2_448p_3h_distill_v4mega_v2_tstop50_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `30.0m/s981`: 80.55%, `60.0m/s1972`: 81.20%, `90.1m/s2973`: 81.45%, `120.1m/s4030`: 82.58%, `150.1m/s5053`: 82.19%
- **`r94_r89_s2_448p_3h_puregt_v4mega_v2_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `30.0m/s1023`: 81.69%, `60.0m/s2081`: 82.72%, `90.0m/s3155`: 81.82%, `120.0m/s4229`: 81.46%, `150.1m/s5293`: 81.29%
- **`r94_r89_s2_448p_3h_puregt_v6mega_clean_lru512_s2026_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `30.0m/s1955`: 81.64%, `60.0m/s3942`: 82.01%, `90.0m/s5925`: 82.36%, `120.0m/s7904`: 82.47%, `150.0m/s9887`: 82.40%
- **`r94_r89_s2_448p_3h_puregt_v7mega_clean_lru512_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `30.0m/s1229`: 82.40%, `60.0m/s2431`: 81.87%, `90.0m/s3657`: 82.04%, `120.0m/s4869`: 82.47%, `150.0m/s6072`: 82.85%
- **`r95_r89_s2_448p_3h_distill_v3clean_emw015_vp005_s42_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `30.0m/s1719`: 81.28%, `60.0m/s3452`: 82.05%
- **`r95_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_s1337_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `30.0m/s1079`: 81.49%, `60.0m/s2142`: 81.53%, `90.1m/s3214`: 81.19%, `120.1m/s4273`: 80.43%, `150.1m/s5353`: 80.87%
- **`r95_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_hc50_reapp30_vs35_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s1405`: 81.66%, `120.1m/s2806`: 82.50%
- **`r96_w39b_r68_s2_448p_3h_distill_v3clean_mose3_tstop50_T12_2ts_hc50_reapp30_vs35_s4201_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2200`: 81.90%, `120.0m/s4532`: 82.08%
- **`r96_w39b_r68_s2_448p_3h_puregt_v7mega_clean_T12_2ts_hc50_reapp30_vs35_s42_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `60.0m/s2548`: 83.05%, `120.0m/s5102`: 82.69%
- **`r96_w40_r66_s2_448p_3h_zt_v7mega_clean_T12_2ts_hc50_reapp30_vs35_vpdet_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s1575`: 80.57%, `120.0m/s3088`: 80.57%
- **`r97_w40_r68_s2_448p_3h_distill_v7mega_clean_tstop50_T12_2ts_hc50_reapp30_vs35_vpdet_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `60.0m/s2289`: 82.72%, `120.0m/s4715`: 82.71%
- **`r97_w40_r68_s2_448p_3h_puregt_v4mega_v2_T8_vpdet_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s2109`: 82.14%, `120.0m/s4228`: 81.98%
- **`r97_w40_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc50_vpdet_s4201_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s2077`: 80.90%, `120.0m/s4069`: 80.95%
- **`r98_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_hc50_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s2105`: 82.27%, `120.0m/s4239`: 82.40%
- **`r98_w39b_r68_s2_448p_3h_puregt_v7mega_clean_T8_hc50_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2430`: 83.15%, `120.0m/s4652`: 82.61%
- **`r98_w39b_r68_s2_448p_4p5h_distill_v3clean_mose3_tstop50_T12_2ts_hc50_reapp30_vs35_s777_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s2226`: 82.06%, `120.0m/s4451`: 82.34%, `180.1m/s6881`: 82.94%, `240.1m/s9374`: 83.22%
- **`r98_w39b_r68_s2_448p_4p5h_distill_v7mega_clean_tstop50_T12_2ts_hc50_reapp30_vs35_s1337_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `ripper_4g`): `60.0m/s2295`: 82.86%, `120.0m/s4593`: 82.81%, `180.0m/s7097`: 82.32%, `240.1m/s9660`: 83.65%
- **`r98_w39b_r90_s2_448p_3h_zt_v4mega_v2_emw015_vp005_T8_hc50_s4201_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1984`: 80.63%, `120.0m/s4045`: 81.57%
- **`r99_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T12_2ts_reapp30_vs35_hc0_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `acorn_a`): `60.0m/s1406`: 83.26%, `120.0m/s2810`: 82.32%
- **`r99_w39b_r68_s2_448p_3h_puregt_v4mega_v2_T8_vp025_s777_server2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `cashew_a`): `60.0m/s2096`: 81.45%, `120.1m/s4120`: 81.93%
- **`r99_w39b_r90_s2_448p_3h_zt_v3clean_mose3_emw015_vp005_T8_hc0_s4201_4g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `foureyes_4g`): `60.0m/s3937`: 80.69%, `120.0m/s7882`: 80.90%
- **`r99_w39b_r90_s2_448p_3h_zt_v7mega_clean_emw015_vp005_T8_al35_s999_2g`** (`vid_vit5_s8_sprint_compic2_orthrope_128m`, `work_a`): `60.0m/s2259`: 81.11%, `120.0m/s4531`: 80.59%
- **`r9_hhha_mlr18_c1x1_cos`** (`vid_hhha_st_heavy_128m`, `foureyes_a`): `15.0m/s659`: 39.32%, `30.0m/s1308`: 48.55%
- **`r9_hhha_mlr18_c1x1_wd01`** (`vid_hhha_st_heavy_128m`, `ripper_b`): `15.0m/s697`: 41.74%, `30.0m/s1393`: 56.60%
- **`r9_hhha_mlr24_c1x1_cos`** (`vid_hhha_st_heavy_128m`, `foureyes_b`): `15.0m/s703`: 39.41%, `30.0m/s1406`: 57.72%
- **`r9_hhha_mlr30_c1x1_cos`** (`vid_hhha_st_heavy_128m`, `ripper_a`): `15.0m/s685`: 36.63%, `30.0m/s1363`: 55.90%
- **`r9_hhha_super18_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`): `15.0m/s841`: 42.70%, `30.0m/s1686`: 56.39%
- **`r9_vit5_hhha_super18_srv`** (`vid_vit5_hhha_3d_iso_128m`, `cashew_a`): `15.0m/s988`: 43.98%, `30.0m/s1986`: 53.92%
- **`r9_vit5_hhha_super24_ws`** (`vid_vit5_hhha_3d_iso_128m`, `work_a`): `15.0m/s976`: 44.75%, `30.0m/s1951`: 56.14%

