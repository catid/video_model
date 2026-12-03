# ~400M Hybrid HyenaND+FA Video Object Segmentation (sVOS) Campaign Leaderboard

All throughput metrics use **strict harmonic steady-state rates** (`clips_per_step / mean_step_s`). All tables are grouped by `(phase, dataset_version)` and display both **Raw** and **EMA** Val Macro J&F (`gen1_arch`/`gen2_tune` ranked by **`max(Raw, EMA) J&F`**; `gen2_full`+ ranked by **Best EMA Val Macro J&F**).

## Headline Summary
- **🔥 Gen 22 (`G5-B + G8-A` Speedups + `[-1,1] + VFL(0.80/0.85) + tau=4.5 + L4` + `ALF-SLIM7/6`, `8 × 600 s`, `0` spikes, [audit](../docs/gen22_fast_supercombo_alfslim_audit.md)) — NEW `#1` ALL-TIME `600 s` RAW (`61.11%`), INDEP (`61.26%`), LVOS (`56.44%`), `S_rJ` (`39.0%`) & CLIP MS-640 (`63.76%`!):**
  - **`g22_2_m1_vfl80_tau45_l4`** (`4H:4A HHAAHHAA`, `rgb_norm="minus1_1"`, **`VFL floor=0.80 + tau=4.5 + emp=0.30 + L4`**, `2,931` st, `203.2 ms`): **`62.36%` HMM-v3b (`+0.33 pp` vs Gen 22 ctrl `g22_0` `62.03%`; native router parity `62.33%` `-0.024 pp`) / `61.11%` Raw (`+0.71 pp`, `#1` ALL-TIME `600 s`!) / `61.26%` Indep (`+0.78 pp`, `#1` ALL-TIME `600 s`!)** — **`56.44%` LVOS v2 (`#1` ALL-TIME `600 s`!)**, **`46.3%` `L_rJ` (ties `#1`)**, **`39.0%` `S_rJ` (`#1` ALL-TIME `600 s`!)**, **`63.76%` Clip MS-640 (`#1` ALL-TIME `600 s` across Dense+GMoE!)**, `60.48%` Clip OccEMA!
  - **Clean Inverted-U Locks `VFL 0.80 + tau=4.5 + L4`:** `0.75 (62.03%) → 0.80 (62.36% / 61.11% Raw) → 0.85 (61.98%, DAVIS 73.29% #1)`; `L4` beat `no-L4` (`61.89%`) by `+0.14 pp` HMM. **Definitively PRUNED `ALF-SLIM7/6` from `400M` teacher** (`g22_7` `61.91%` `-0.45`, `g22_5` `61.81%` `-0.55`, `g22_6` `61.57%` `-0.79` despite `0.0003 pp` exact causal carry & misleading `60.74%` clip OccEMA!). **Post-run forensics caught & cured `[P0]` `G5-B` router parity bug** (`5.86%` dead / `maxvio=15.0` on `g22_0`, explaining `-0.38 pp` vs `g21_2`) & `G8-A`/`G4` `gluon_dims_ok` guard!
- **👑🔥 ALL-TIME `600 s` FROM-SCRATCH 325-VIDEO STRICT CAUSAL STREAMING HMM-v3b WORLD RECORD (`62.41%` — FIRST `>62.0%`!) — Gen 21 (`G1+G4` Speedups + `[-1,1]` + `VFL(0.75/0.80)+L4` + `QM-K2`, `8 × 600 s`, `0` spikes, `0.0%` dead, [audit](../docs/gen21_speedup_combo_qmk2_audit.md)):**
  - **`g21_2_vfl75_l4_minus1_1`** (`4H:4A HHAAHHAA`, **`rgb_norm="minus1_1"`**, `L0+L1 + VFL(0.75) + L4`, `G1+G4 exact`, `2,907` st, `211.4 ms`): **`62.41%` HMM-v3b (`+0.68 pp` vs Gen 20D/20C `#1` `61.73%`, `+0.92 pp` vs exact ImageNet twin `g21_1` `61.48%`, `+1.43 pp` vs Gen 20D ctrl `60.98%`!) / `61.05%` Raw / `61.15%` Indep** — **`3/3` sweep (`72.89%` DAVIS, `56.16%` LVOS `#1` first `>56%`, `58.17%` SA-V)** + **`60.32%` Clip OccEMA & `63.34%` MS-640 (`#1` ALL-TIME `H4-K4`!)**!
  - **`g21_5_vfl80_l4_tau45`** (`VFL floor=0.80 + tau=4.5` on ImageNet): **`62.15%` HMM (`+0.67 pp` vs `g21_1`) / `61.06%` Raw (`#1`!) / `61.20%` Indep (`#1`!) / `73.12%` DAVIS (`#1`!) / `46.3%` `L_rJ` (`#1`!) / `38.6%` `S_rJ` (`#1`!)**! **`g21_4` (`tau=2.5, emp=0.34`):** **`62.13%` HMM (`+0.65 pp`) / `58.58%` SA-V**! **`HHAAHHAA` beat `HAHAHAHA` (`g21_3` `61.90%`) by `+0.51 pp` (`3/3` sweep)** — locked! **Pruned `Query/Mask K=2` from `400M` teacher** (`g21_6` `61.30%`, `g21_7` `61.49%`; reserved for `166 FPS` Phase 7 `128M` student!).
- **🔥 Gen 20D RF-DETR/VFL/Boundary-Lovász Loss Overhaul + Cleanroom CUDA 2D FFT (`06c0111` + `39a1c59`, `11 × 600 s`, `v9_r3_noleak` `0/246`-leak, `0` spikes, `0.0%` dead, [audit](../docs/gen20d_loss_overhaul_audit.md)):**
  - **`g20d_9_l01_l3_vfl_floor75`** (`4H:4A HHAAHHAA`, `L0+L1 + VFL floor=0.75`, **`2,875` st, `213.7 ms`**): **`61.73%` HMM-v3b (`+0.76 pp` vs matched `g20d_0` ctrl `60.98%`!) / `60.73%` Raw / `60.96%` Indep** — **3/3 dataset sweep:** **`58.32%` SA-V (`+1.30 pp`, `#1` ALL-TIME `600 s`!)**, **`55.03%` LVOS (`+0.79 pp`)**, `71.86%` DAVIS (`+0.20`), plus **`60.15%` Clip OccEMA (`#1` `H4-K4`)** & **`62.96%` MS-640 (`#1` `H4-K4`)**!
  - **Every orthogonal component won on 325-vid streaming:** `L0+L1` alone (`g20d_2`: `+0.38 pp`, `S_rJ 38.3% #1`), `tau=2.5 + emp=0.38` (`g20d_3`: `+0.52 pp`, **`LVOS 55.67% +1.43 pp` & `L_rJ 45.7%` `#1`!**), `L4` bd Tversky + `-|z|` unc Lovász (`g20d_8`: `+0.48 pp`, `DAVIS 72.17% +0.51`), `HAHAHAHA + [-1,1] + s=1.0` (`g20d_1`: `+0.41 pp` HMM / **`61.15%` Indep `#1` / `72.42%` DAVIS `#1`**). **`L2` ASL (`g20d_6` `60.93%`, `g20d_7` `61.23%`) decisively FALSIFIED vs OHEM — pruned!**
- **👑🚀 NEW ALL-TIME 100%-FROM-SCRATCH 325-VIDEO STRICT STREAMING WORLD RECORD (`74.41%` 4-View / `72.38%` 1-Pass!) & Gen 20C `4H:4A` Breakthrough (`61.73%` `600 s`, [audit](../docs/gen20_mixer_and_l4fix_audit.md)):**
  - **ImageNet RGB Norm Fix + Gen 9 `conf_clamped` (`w_ms=0.65`) MS-640 TTA (`+2.08 pp` Zero-Retrain Jump!):** Fixing missing RGB standardization in `results_vos/eval_vos_streaming.py` (`--rgb-norm auto`, `2.38e-7` parity) + porting Gen 9 `conf_clamped (w_ms=0.65)` MS-640 TTA (`0.000e+00` parity vs `train_vos.py`) vaulted `g18_gmoe_2hr_t16_soup_2way` (`W=16 spread`) to **`74.41%` HMM-v3b (`+2.08`, `+0.16` from `conf065` 3/3 sweep!) / `73.76%` Raw (`+1.93`) / `73.77%` Indep** (`hflip_ms640`: **FIRST `>84%` FULL-RES DAVIS-17 `84.04%`**, **`69.89%` LVOS `L_rJ 61.5%`**, **`69.28%` SA-V `S_rJ 52.1%`**) and **`72.38%` HMM-v3b / `71.15%` Raw** in a **single pass (`tta=none`)**!
  - **Gen 20C (`9 × 600 s`, `0` spikes, `ae84b63` + fixed `sm103_trunk_pack` `-3.5..-4.1 ms/st`):** **`g20c_2_hhaahhaa_emp03_s10`** (`4H:4A HHAAHHAA`, `964.5M / 398.2M` act, `emp=0.30, s=1.0`, `2,834` st) hit **`61.73%` HMM-v3b (`+0.75 pp` vs `emp=0.40, s=0.5`, `+0.81 pp` vs fair-tuned `2H:2G:4A` `g20c_5` `60.92%`!) / `60.92%` Raw / `61.04%` Indep (`73.19%` DAVIS, `54.61%` LVOS)**; **`g20c_7` (`rgb_norm="minus1_1"`)** beat matched ImageNet `g20c_1` on all 3 macro streaming metrics (`61.52%` vs `61.50%` HMM, `60.79%` vs `60.66%` Raw, `+0.76 pp` LVOS); **`g20c_3` (`4H:4A HAHAHAHA`)** tied `#1` Raw (`60.92%`) & `#1` Indep (`61.10%`) even at `s=0.5`.
- **⚡ Gen 19 Fast GMoE (`4f0650c`) & `H4-K4 [4,5,6,7]` Validation (`11` runs, `0` spikes, [audit](../docs/gen19_fast_h4k4_audit.md)):**
  - **`g19b_0_h2k4_fast_dsv3_prop_ctrl`** (`681.6M / 398.5M` active, `[5,7]`, `3,344` st `+7.0%`, `186.8 ms` mean, `0` spikes): **NEW ALL-TIME `600 s` SPARSE GMoE RECORD across every metric!** **`59.34%` Pri EMA (`+0.62 pp`)** | **`63.19%` Pri MS-640 (`+0.74 pp`)** | **`62.79%` Ev3TTA** | **`79.34%` Cust EMA** | **`81.17%` Cust MS-640** | **`53.65%` SA-V EMA (`#1` ALL-TIME `600 s` SA-V, beating Dense `53.29%`!)** | **325-vid strict streaming (`W=8, none, spread`):** **`59.74%` Raw Pri (`+0.42 pp` over old GMoE, `+0.23 pp` over Dense `g12f_0`!) / `59.94%` Indep / `60.49%` Causal `HMM-v3b`**!
  - **`H4-K4 [4,5,6,7]` (`964.5M / 398.2M` active, `1,024` experts):** Cut `512²` step time `252.5 → 222.5 ms` (`-30.0 ms`, `+13.5%` steps); `g19b_2` (`γ=1.5` decoupled, `3,005` st) hit `58.44%` EMA / `61.94%` MS-640 / `58.72%` Raw (`59.39%` HMM) `W=8` streaming (`LVOS absFP -6.8 pp` vs `H2-K4`) while checkpoint forensics caught **`L4` Group-3 single-expert saturation (`vio=15.00`, `dead=89.1%` in G3)** caused by global 2048-dim `RMSNorm` + unbounded sigmoid logits (`p99=18.76`) → cured in Gen 20A via per-group `RMSNorm(512)` + `tanh` logit softcap!
- **👑🏆 ALL-TIME 100%-FROM-SCRATCH OVERALL & SINGLE-PASS CROWN (FIRST `>72.0%` FROM SCRATCH — SPARSE `H2-K4` GMoE BEATS DENSE OUTRIGHT ON ALL 3 DATASETS!!) — Gen 18 2-Hr Co-Basin FP64 Soups ([audit](../docs/gen18_2hr_fork_soups_audit.md)):**
  - **`g18_gmoe_2hr_t16_soup_2way`** (`681.6M / 398.5M` active `1.0×` FLOPs, `-16.4%` fewer steps than Dense, `0.50 G17 GMoE B0 + 0.50 G18 GMoE B1` from `fork_step20599`, `DENSE cos=0.4852, EXPERTS rel_l2=0.4612, ROUTER cos=0.7645, BIAS cos=0.6827`): **Full 325-vid strict causal streaming (`N=1, W=16, spread`):**
    - **Single-pass `tta=none` (`512²`):** **`69.45%` Raw (`+0.34`) / `69.51%` Indep / `70.57%` Causal `HMM-v3b` (`+0.59 pp` soup lift!! `#1` ALL-TIME SINGLE-PASS, `+0.27 pp` over Dense `70.30%`!)** — **FIRST SINGLE-PASS `>81%` DAVIS-17 (`80.79% → 81.01%` HMM / `81.11%` Ind)**, `64.63%` LVOS HMM (`54.77%` Reapp), `66.09%` SA-V HMM (`48.42% / 46.97%` Reapp)!
    - **`tta=hflip_ms640`:** **`71.83%` Raw Pri (`+0.36`, `#1` ALL-TIME!) / `71.97%` Indep / `72.33%` Causal `HMM-v3b` (`+0.63 pp` soup lift!! FIRST `>72.0%` FROM SCRATCH, `+0.40 pp` over 2-hr Dense `71.93%`!)** — **3/3 Dataset Sweep:** **`81.87% → 81.94%` HMM DAVIS-17 (`20.37%` AbsFP)**, **`66.53% → 66.78%` HMM LVOS v2 (`+0.74 pp`!, Reapp `56.65% / 55.82%` HMM!)**, **`67.08% → 68.26%` HMM SA-V (`+0.46 pp`!, Reapp `49.87% / 48.54%` HMM!)**!
  - **`g18_2hr_dense_t16_fork_b1_v9`** (`44,567` st, `3` spk): **NEW ALL-TIME CLIP `Pri MS-640 = 72.69%` & `Cust MS-640 = 85.63%`**; `g18_dense_2hr_t16_soup_2way` hit `67.63%` Raw / `68.21%` HMM SA-V (`11.34%` AbsFP), `71.53%` Raw / `71.75%` HMM overall.
- **Gen 17 `2 × 2-Hr` Power-Lines Scale-Up: Dense vs Cured Awakened `H2-K4` GMoE + Stage-4 Real `T=16` ([audit](../docs/gen17_2hr_scale_dense_vs_gmoe_audit.md)):**
  - **`g17_2hr_dense_slimb_ic2_t16_sm103`** (`398.8M`, `45,173` st / `2.766M` clips, `7,176 s`, `sm_103` 5-pack, `6%` BF16 CD, `3` spikes, `fork_step24512`): **FIRST SUB-`1.00` VAL LOSS (`0.9793` Raw / `0.9919` EMA, `0.6292` Cust RawL)** | **`68.26%` PriEMA (`+2.35 pp`!)** | **`72.59%` Pri MS-640 (`+2.08 pp`!)** | **`84.09%` Cust EMA (first `>84%`!)** | **`85.43%` Cust MS-640** | **Full 325-vid strict causal streaming (`N=1, W=16, spread`):**
    - **Single-pass `tta=none` (`512²`):** **`69.69%` Raw Pri (`+1.85 pp`!) / `69.75%` Indep / `70.30%` Causal `HMM-v3b` (`+1.83 pp`!)** — **FIRST SINGLE-PASS `>70%` FROM SCRATCH** (ties Gen 15 `4×`-TTA record in ONE pass!; `80.13% / 80.18%` DAVIS-17 first single-pass `>80%`!, `64.50%` LVOS, `64.44% → 66.40%` HMM SA-V, `47.52%` SA-V Reapp)!
    - **`tta=hflip_ms640`:** **`71.77%` Raw Pri (`+1.47 pp`!) / `71.98%` Indep (`+1.45 pp`!) / `71.93%` Causal `HMM-v3b` (`+1.47 pp`!)** — **3/3 Dataset Sweep:** **`81.86% / 82.36% → 81.94% / 82.44%` HMM DAVIS-17 (`flk=6.50%`)**, **`66.22% / 66.34%` LVOS v2 (`flk=9.84%` HMM)**, **`67.24% → 67.80%` HMM SA-V (`48.57%` Reapp J, `12.76%` AbsFP)**!
  - **`g17_2hr_h2k4_dsv3_sigmoid_prop_t16_sm103`** (`681.6M / 398.5M` active `1.0×` FLOPs, `37,759` st / `2.343M` clips `-15.3%`, `1` spike, `fork_step20599`, DeepSeek-V3 Sigmoid+L1 + cured zero-sum bounded proportional bias `bias_mode="prop", u=0.12, clip=0.40` → **`0.0%` dead, `vio=0.73–1.29`, `bmax=0.281` `84×` less drift!**): **`0.9977` Raw / `1.0063` EMA vLoss**, **`72.54%` Pri MS-640 (`-0.05 pp` tie vs Dense!)**, **`85.35%` Cust MS-640** | **Full 325-vid strict causal streaming (`W=16`):**
    - **Single-pass `tta=none`:** **`69.11%` Raw / `69.27%` Indep / `69.98%` `HMM-v3b`** — **OUTRIGHT BEAT 2-HR DENSE ON `LVOS v2` (`64.76% → 64.91%` HMM `+0.57 pp`!) & `LVOS Reapp J` (`55.26% / 53.50%` `+1.27 pp`!)**!
    - **`tta=hflip_ms640`:** **`71.47%` Raw / `71.65%` Indep / `71.70%` `HMM-v3b`** (`-0.23 pp` HMM despite `-16.4%` fewer steps!) — **ALL-TIME `LVOS Reappear J` RECORD (`56.89%` Raw `+1.61 pp` / `55.11%` HMM!)**, **ALL-TIME `SA-V Reappear J` RECORD (`48.97%` Raw `+0.40 pp`!)**, **`67.80%` SA-V HMM exact tie**, **`66.07%` LVOS HMM win**!
- **Prior Gen 15 1-Hr Milestone (First `>70.0%` From Scratch) — Stage-4 Real `T=16` (`v10_t16_noleak`) + `--window 16` & Sparse `H2-K4` GMoE Soup ([audit](../docs/gen15_and_16a_audit.md)):**
  - **`g15_1hr_dense_fork_t16_v10`** (`398.8M`, `22,537` st, Stage-4 `512:16:0.20` on zero-leak `v10_t16_noleak`, `180.0 ms/step` / `937 TF/G` / `56.0 GB` NVFP4 VRAM, `0` spikes, `#1` Dense Val Loss `1.0196` Raw / `1.0294` EMA): **Full 325-vid strict causal streaming (`N=1, window=16, spread`):**
    - **Single-pass `tta=none` (`512²`):** **`67.84%`** Raw Pri (`+1.18 pp`!) / **`67.98%`** Indep / **`68.47%` Causal Online `HMM-v3b`** (`63.05%` LVOS v2 `+2.38 pp`, `64.66%` SA-V, `16.47%` AbsFP — beats Gen 14 `2×`-TTA `ms640` in a single pass!)
    - **`tta=hflip_ms640`:** **`70.30%` Raw Pri / `70.53%` Indep (`+1.34 / +1.40 pp`!) / `70.46%` Causal Online `HMM-v3b`** — **3/3 Dataset All-Time Sweep:** **`79.94% / 80.48%` DAVIS-17 (`flk=6.56%`)**, **`65.51% / 65.63%` LVOS v2 (`+2.96 pp`!!, Reapp `55.45% / 55.66%`)**, **`65.46%` Raw → `66.29%` HMM-v3b SA-V (`Reapp 46.51%`, `AbsFP 13.63%`)**!
  - **`gmoe_h2_k4_soup_2way_v9`** (`681.6M / 398.5M` active `1.0×` FLOPs, `0.50 GMoE-B0 + 0.50 GMoE-B1`; `g15_1hr_gmoe_h2_k4_fork_b1_v9` set **#1 ALL-TIME Val Loss `1.0131` Raw / `1.0187` EMA**, `0` spikes): **FIRST-EVER Sparse GMoE outright win over Dense Soup on 325-vid strict streaming (`W=8, tta=none`)** at **`66.79%` Raw Pri / `66.93%` Indep / `67.69%` HMM-v3b** (`78.65 / 79.00%` DAVIS `+0.77/+1.01`, `4.6×` larger co-basin soup lift `+0.46 pp` vs Dense `+0.10 pp` — even with asleep routers & `-15.8%` clips!).
  - **Gen 16A / 16A-v2 Router-Wakeup Gates (`9 × 120 s`, `0` spikes, [audit](../docs/gen15_and_16a_audit.md)):** Proved 50/50 orthogonal additivity (`-0.0100` EMAL from `1.00× B0` dense trunk LR + `-0.0085..-0.0095` pure router-wake win = `-0.0195` total!): **DeepSeek-V3 Sigmoid+L1 (`g16av2_3`)** achieved **`0.0–0.6%` window-dead**, `EMAL=1.4213`, **`#1` GMoE `CustMS=74.04%`**; **Goldilocks Softmax (`g16av2_1`)** hit `#1` `EMAL=1.4203` (`pmax=0.357, H=0.664`).
- **🔥 Gen 16B `2 × 1-Hr` Awakened `H2-K4` GMoE + Stage-4 Real `T=16` Showdown ([audit](../docs/gen16b_wake_gmoe_t16_audit.md)):**
  - **`g16b_1hr_h2k4_dsv3_sigmoid_t16`** (`681.6M / 398.5M` active, `19,241` st / `1.214M` clips, `1.00×` B0 LR, DeepSeek-V3 Sigmoid+L1 `γ=2/w2=1, rlr=3e-4, z=0, aux=0`, Stage-4 `512:16:0.20`, `1` spike, `RawL=1.0189 / EMAL=1.0263`, **NEW ALL-TIME `Cust RawL = 0.6413`**, `Cust EMA = 83.12%`, `Cust MS-640 = 85.06%`): **Full 325-vid strict streaming (`W=16, tta=none`):** **`67.37%` Raw Pri / `67.44%` Indep / `68.23%` Causal `HMM-v3b`** — crushed `Gold Softmax+T16` (`66.77% / 67.42%`) by **`+0.60 / +0.81 pp`**, **BEAT `G15 Dense T16` on `DAVIS-17` (`78.03% → 78.08%` HMM vs `77.98% → 77.79%`) AND set NEW SINGLE-PASS `LVOS Reappear J` RECORD (`53.53%` Raw / `51.75%` HMM vs Dense `52.85% / 50.78%`)** despite `-22.5%` fewer clips!
  - **`g16b_1hr_h2k4_gold_softmax_t16`** (`19,303` st, `2` spk, `RawL=1.0206 / EMAL=1.0193`, `66.77%` Raw / `67.42%` HMM-v3b `W=16`): Even `z=1.5e-4` drifted Softmax back to sleep (`H=0.985`). Checkpoint inspection also revealed `sign` bias mean-drift (`bmax=23.66`) → cured in Gen 17 (`2 × 2-hr`) via zero-sum bounded proportional bias (`bias_mode="prop", u=0.12, clip=0.40`).
- **Prior Gen 14 1-Hr Co-Basin FP64 Model Soup (`soup_2way_v9`, `398.8M` `W=8`, [audit](../docs/gen14_fork_soup_audit.md)):**
  - **`soup_2way_v9`** (`0.50 × g13_1hr_dense` + `0.50 × g14_1hr_fork_b1_sav_reapp`, both `v9_noleak`, `22,537` st / `1.567M` clips, `sm_103` 5-pack, `checkpoint.pt` `2.97 GiB`): **325-vid strict streaming:** **`66.66%`** raw (`+0.10 pp`, `61.45%` SA-V `+0.72`, `45.44%` SA-V Reapp `+1.07`) / **`68.26%`** MS-640 (`+0.09 pp`, `63.42%` SA-V `+0.97`, `46.11%` SA-V Reapp) / **`68.96%` Protocol Pri (`69.13%` Indep)** `hflip_ms640` (**`79.86% / 80.18%` DAVIS-17 FIRST `>80%` FROM SCRATCH!!**, **`64.47%` SA-V**, **`46.37%` SA-V Reapp RECORD**, **`23.02%` Absent FP**)!
  - Fork branch records (`22,537` st, `1.567M` clips): `g14_1hr_fork_b1_sav_reapp` **`1.0226`** Raw `vLoss` / **`1.0334`** EMA `vLoss` / **`0.6430`** Cust `vLoss` (**#1 ALL-TIME!**) | `g14_1hr_fork_b2_v8_boundary_cust` (`0` spikes) **`70.76%`** Pri Ev3TTA / **`71.26%`** Pri MS-640 / **`62.04%`** LVOS v2 EMA (**#1 ALL-TIME!**)
- **👑🏆 ALL-TIME 1-HOUR (`3,600 s`) SINGLE-RUN FROM-SCRATCH TEACHER CHAMPIONS — Clean `v9_noleak` + `DynMBS Opt B` + `Pro6k` + `sm_103` Lossless 5-Pack (`Gen 13`, [audit](../docs/gen13_sm103_and_1hr_scale.md)):**
  - **`g13_1hr_dense_slimb_ic2_sm103`** (`398.8M` Dense `SlimB+IC2`, `22,537` st / `1,567,296` clips, `3,637.1 s`, `174.6 ms` `512² NV4` `966 TF/G`, `64.82 GiB`, `0` spikes, `checkpoint.pt` `2.97 GiB` + `fork_step12396`): **`66.71%`** Pri EMA/SWA (`swa_85`, **`+6.72 pp`** over `600 s`!) | **`66.15%`** Pri Raw | **`68.03%`** Occ@50 | **`70.27%`** Pri Ev3TTA | **`71.15%`** Pri MS-640 (`hmm_v2`, **`+7.57 pp`**!) | **`79.52%`** DAVIS-17 / **`61.90%`** LVOS v2 / **`58.67%`** SA-V | **`47.78%`** Macro Reapp J | **`83.50%`** (`83.68%` M23) Cust EMA | **`85.14%`** Cust MS-640 | `1.0366` `vLoss` | **325-vid strict streaming:** **`66.56%`** raw (`66.80%` ind) / **`67.85%`** H-Flip (`68.13%` ind, `10.61%` SA-V flk) / **`68.17%`** MS-640 (**`68.43%` ind, `79.99%` DAVIS-17 ind, `+6.05 pp` over 10m!**)
  - **`g13_1hr_gmoe_h2_k4_lr07x_sm103`** (`681.6M` total / `398.5M` active `Hybrid-2L [5,7] K4` GMoE, `0.70×` LR, `18,884` st / `1,318,976` clips `-15.8%`, `3,629.2 s`, `76.75 GiB`, `0` spikes, **`vio=0.38, dead=0.0%, H=0.977, z=0.0000`**, `checkpoint.pt` `5.08 GiB` + `fork_step10386`): **`1.0283`** Raw `vLoss` / **`1.0341`** EMA `vLoss` (**CROSSES OVER DENSE `-0.0083 nats`!!**) | **`70.52%`** Pri Ev3TTA (**#1 ALL-TIME, `+0.25 pp` OVER DENSE!**) | **`71.13%`** Pri MS-640 (ties Dense `-0.02 pp`!) | **`44.02%`** SA-V Reapp J (**#1 ALL-TIME!**) | `65.85%` Pri EMA | `83.23%` (`83.45%` M23) Cust EMA | `84.77%` Cust MS-640 | **325-vid strict streaming:** **`66.33%`** raw (`66.69%` ind) / **`67.50%`** H-Flip (`67.88%` ind) / **`67.99%`** MS-640 (**`68.39%` ind `-0.04 pp` TIE vs Dense**, **`54.38%` LVOS Reapp J `+1.46 pp` & `45.71%` SA-V Reapp J `+0.36 pp` ALL-TIME RECORDS!**)
- **👑 Overall All-Time `600.0 s` Primary `MS-640` & `Eval-v3 TTA` Champion — Clean `*_noleak` + `DynMBS Opt B (~990 W)` Cohort (Gen 11 Full v2 `600.0 s`, [audit](../docs/gen11_full_v2_audit.md)):** `g11f_2_slimb_ic2_dynmbs_optB` (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8` / `HybOpt v3 G9-S3c`, `398.8M` params, `v9_noleak`, `16/8/8` DynMBS, `3,715` st / `264,000` clips `+48.4%`, `603.8 s` active, `988 W` `512²` NV4, `0` spikes, `checkpoint.pt` `3.19 GB` + `fork_step2044`)
  - **Primary `MS-640 hmm_v2`:** **`63.58%`** (**`+0.67 pp`** over Gen 10B `g10b_4` `62.91%`, `+0.83 pp` over `g10b_2` `62.75%`!) | **`MS-640 std`:** **`63.66%`** (`#1` All-Time!) | **`Eval-v3 TTA+Comp`:** **`63.21%`** (`+1.03 pp`!) | **Legacy TTA+Comp:** **`62.98%`** (`+1.01 pp`!) | **Base EMA:** `59.86%` (`72.39 / 52.84 / 54.35%` D/S/L) | **`vLoss`:** `1.1646` | **`Cust EMA`:** `79.15%` (`80.16%` M23) | **`Cust MS-640`:** `81.00%` (`81.07%` comp) | `182.8 ms` TRUE `512²` (`mbs=8`, `65.3 GB`, `0.27%` clip)
- **👑 Overall All-Time Base Primary (`Raw > 60%`, `EMA`, `Occ@50`, `Shadow Soup`, `DAVIS-17`, `LVOS v2`) & Custom Champion (Gen 11 Full v2 + Gen 12 `600.0 s`, `DynMBS Opt B + Pro6k Aug Stack`):**
  - **`g11f_4_slimb_ic2_dynmbs_optB_pro6k`** (`398.8M`, `16/8/8`, `3,711` st / `263,680` clips, `0` spikes, `checkpoint.pt` + `fork_step2042`): **`60.05%`** Base Raw (first `>60%`!) | **`59.99%`** Base Pri EMA (**`+1.41 pp`** over Gen 10B `g10b_2` `58.58%`!) | **`60.71%`** Occ@50 (`+1.09 pp`!) | **`60.01%`** Shadow Soup (`#1` All-Time!) | **`72.57%`** DAVIS-17 EMA (`#1` All-Time!) | **`54.55%`** LVOS v2 EMA (`#1` All-Time!) | `79.51%` Cust EMA (`80.27%` M23) | **`81.89%`** Cust Ev3TTA | `81.73%` (`81.84%` comp) Cust MS-640 | `63.27%` (`63.38%` std) Pri MS-640 | `1.1614` `vLoss` | **325-vid strict streaming:** **`60.55%`** raw / **`61.77%`** H-Flip / **`62.12%`** MS-640 (`62.34%` indep)
  - **`g12f_0_dense_pro6k_ctrl`** (Gen 12 Dense control + `451868c` MXFP8, `398.8M`, `3,720` st / `264,320` clips, `995 W`, `0` spikes): **`79.75%`** Cust EMA (`79.82%` soup, **`#1` All-Time `600 s` Cust EMA!**) | `59.10%` (`59.26%` soup) Pri EMA | `62.75%` Pri Ev3TTA | `63.06%` Pri MS-640 | `81.52%` Cust MS-640 | `1.1599` `vLoss`
  - **🏆 Best Sparse `GMoE-G4` (`600.0 s`, [audit](../docs/gen12_gmoe_audit.md)):** **`g12f_2_gmoe_h2_k4_lr07x`** (`Hybrid 2L [5,7] K4`, `681.6M` total / `398.5M` active, `3,124` st / `221,952` clips `-16%`, `220.5 ms`, `993 W` mean / `1,017 W` max, `0.70×` peak LR, `0.0%` dead, `vio=0.63`, `0` spikes): **`58.72%`** Pri EMA (`-0.38 pp` vs `g12f_0`) | **`62.43%`** Pri Ev3TTA (`-0.32 pp`) | **`62.45%`** Pri MS-640 | **`79.18%`** Cust EMA | **`71.19%`** DAVIS-17 | **325-vid strict streaming:** **`59.32%`** raw (`70.82%` DAVIS `+0.51 pp`, `53.97%` LVOS `+0.06 pp` vs `g12f_0` `59.51%`) / **`61.05%`** MS-640 (**DEAD-HEAT TIE vs `g12f_0` `61.06%` at `16%` fewer clips**, `72.51%` DAVIS **`+0.91 pp`**, **`39.61%` SA-V Reapp J ALL-TIME RECORD!**)
  - **`g11f_8_slimb_ic2_dynmbs_optB_pro6k_lr35_s370`** (`398.8M`, `16/8/8`, `70% 512²`, `lr=0.035`, `3,630` st / `252,928` clips, `0` spikes, `0.22%` clip, `995 W` `512²`): **`1.1595`** `vLoss` (**`#1` All-Time!**) | **`53.29%`** SA-V EMA (**`#1` All-Time!**) | **`81.76%`** Cust MS-640 v2 (`81.83%` comp, **`#1` All-Time!**) | `59.78%` Pri EMA | `63.43%` (`63.65%` std) Pri MS-640
  - **`g11f_7_slimb_s8win2_dynmbs_optB_pro6k`** (`S8-Win2-Ring + Opt B + Pro6k`, `398.7M`, `3,848` st / **`273,344` clips `+53.6%`**, `0` spikes, `176.1 ms` TRUE `512²`, `fork_step2117`): **`63.56%`** Pri MS-640 v2 (`#2` All-Time, `-0.02 pp` from `#1`!) | `58.91%` Pri EMA | `80.80%` Cust MS-640
- **Prior Clean-Cohort `600.0 s` Leaders (Gen 10B `600.0 s` & `g10b_2` Fork Soup, [audit](../docs/gen10b_full_audit.md) / [gate+fork audit](../docs/gen11_gate_audit.md)):**
  - `g10b_4_slimb_s8win2_ring_v9` `62.91%` Pri MS-640 v2 / `61.97%` Pri LegTTA / `58.37%` Pri EMA | `g10b_2_slimb_ic2_v9_flagship` `58.58%` Pri EMA / `62.75%` Pri MS-640 / `80.55%` Cust MS-640 / `39.10%` `reapp_J` | `g10b2_fork_b2_boundary_cust` (`v8_noleak`, 55% fork capped early at `5,085/5,715` before BF16 CD) `72.17%` DAVIS-17 EMA / `81.43%` Cust MS-640 (`81.49%` comp).
- **Pre-Purge Cohort Reference (Gen 9B `600.0 s`, pre-`#1024` pixel-dedup purge):** `g9b_2_fast2tap_v2_v9_longsav` `62.44%` Pri `MS-640` v2 (`38.97%` `reapp_J`) | `g9b_7_ic2_s8win2_v9_chimera` `58.28%` Base Pri EMA | `g9b_3_fast2tap_ic2_flagship` (`v8_clean`) `62.26%` Pri Ev3TTA / `79.25%` Cust EMA (`79.75%` M23) / `81.64%` Cust LegTTA / `81.59%` Cust MS-640 std *(note: pre-purge `v8`/`v9` included `33` LVOS Primary & `38` Custom Val leak keys purged in Gen 10B+ `*_noleak`)*.
- **Prior `600.0 s` Milestones (Gen 8B & Gen 7B):** Gen 8B `g8b_4` `60.19%` Pri LegTTA (first `>60%`), `g8b_6` `57.04%` Base EMA / `80.96%` Cust, `g8b_7` `80.97%` Cust Comp+TTA; Gen 7B `g7b_7` `57.48%` Base EMA / `58.68%` RZ+H.
- **120.0 s Screen Leaders (Gen 11 Gate `v9_noleak` + Gen 10A; [gen11 gate audit](../docs/gen11_gate_audit.md) / [gen10a audit](../docs/gen10a_screen_audit.md)):**
  - **Gen 11 Gate (`v9_noleak`):** `g11g_4_slimb_ic2_occsweep_no_cp` **`54.88%`** Pri MS-640 v2 (`54.93%` std, **`+1.11 pp`** over Gen 10A `53.77%`!) / **`54.12%`** Pri Ev3TTA / **`1.3806`** `vLoss` / **`30.21%`** `reapp_J` | `g11g_3_slimb_ic2_dynmbs_optB` (`16/8/8`, `51,776` clips `+41.2%`, `986 W`) **`51.28%`** Pri EMA (`+0.82 pp` over Gen 10A!) / `72.09%` Cust EMA | `g11g_1_slimb_ic2_ampfix_ctrl` **`75.82%`** Cust MS-640 (`75.92%` comp). *(Pure `AttnRes` `g11g_5..8` pruned per `#1163`)*.
  - **Prior Gen 10A (`120 s`):** `g10a_0` `53.77%` Pri MS-640 / `75.33%` Cust MS-640; `g10a_7` `50.46%` Pri EMA / `97.6 ms` TRUE `512²` / `72.22%` Cust EMA. Gen 9A `g9a_8` holds pre-purge Cust LegTTA `76.42%`.
- **Prior 120.0 s Screen Leader (Gen 9A):** `g9a_1_b1_longstride_aug` **`49.10%`** Pri BestEMA (`+0.70 pp` vs Gen 8A `48.40%`!) | **`52.45%`** Pri Legacy TTA+Comp | **`53.12%`** Pri `Eval-v3` TTA+Comp (`30.21%` `reapp_J`, `45.28%` LVOS v2) | `g9a_8_fast2tap_ic2` **`71.75%`** Cust Macro / **`74.06%`** Cust `M23` / **`76.42%`** Cust Legacy TTA+Comp (`+1.59 pp` vs Gen 8A `74.83%`!) | `g9a_2_q1v2_hybrid` **`1,077` st** / **`116.8 ms`** `512²` wall / **`75.94%`** Cust Legacy TTA+Comp | `g9a_4_v9_mevis_lvis_longsav` **`46.13%`** SA-V EMA / **`1.4287`** `vLoss` *(Prior Gen 8A ref: `g8a_1` `48.40%` EMA / `g8a_2` `50.16%` Comp / `g8a_4` `74.83%` Comp Cust)*
- **Integrity:** Total runs=`368` | Frozen Val SHA-256(s)=`['4484cfb5c484']` | Timing `sum_ratio <= 1.05`: **PASS (0 violations)** | Audits: [`docs/gen6e_full_audit.md`](../docs/gen6e_full_audit.md) | [`docs/gen7a_screen_audit.md`](../docs/gen7a_screen_audit.md) | [`docs/gen7b_full_audit.md`](../docs/gen7b_full_audit.md) | [`docs/gen8a_screen_audit.md`](../docs/gen8a_screen_audit.md) | [`docs/gen8b_full_audit.md`](../docs/gen8b_full_audit.md) | [`docs/gen9a_screen_audit.md`](../docs/gen9a_screen_audit.md) | [`docs/gen9b_full_audit.md`](../docs/gen9b_full_audit.md) | [`docs/gen10a_screen_audit.md`](../docs/gen10a_screen_audit.md) | [`docs/gen10b_full_audit.md`](../docs/gen10b_full_audit.md) | [`docs/gen11_gate_audit.md`](../docs/gen11_gate_audit.md) | [`docs/gen11_full_v2_audit.md`](../docs/gen11_full_v2_audit.md) | [`docs/gen12_gmoe_audit.md`](../docs/gen12_gmoe_audit.md) | [`docs/gen13_sm103_and_1hr_scale.md`](../docs/gen13_sm103_and_1hr_scale.md) | [`docs/gen14_fork_soup_audit.md`](../docs/gen14_fork_soup_audit.md) | [`docs/gen15_and_16a_audit.md`](../docs/gen15_and_16a_audit.md) | [`docs/gen16b_wake_gmoe_t16_audit.md`](../docs/gen16b_wake_gmoe_t16_audit.md) | [`docs/gen17_2hr_scale_dense_vs_gmoe_audit.md`](../docs/gen17_2hr_scale_dense_vs_gmoe_audit.md) | [`docs/gen18_2hr_fork_soups_audit.md`](../docs/gen18_2hr_fork_soups_audit.md) | [`docs/gen19_fast_h4k4_audit.md`](../docs/gen19_fast_h4k4_audit.md) | [`docs/gen20_mixer_and_l4fix_audit.md`](../docs/gen20_mixer_and_l4fix_audit.md) | [`docs/gen20d_loss_overhaul_audit.md`](../docs/gen20d_loss_overhaul_audit.md) | [`docs/gen21_speedup_combo_qmk2_audit.md`](../docs/gen21_speedup_combo_qmk2_audit.md) | [`docs/gen22_fast_supercombo_alfslim_audit.md`](../docs/gen22_fast_supercombo_alfslim_audit.md)

## Phase `gen22_600s_fast_supercombo_alfslim` — Controlled `8 × 600.0 s` `H4-K4` `[-1,1]` Super-Combo + `ALF-SLIM7/6` (`v9_r3_noleak`, `0` Spikes, pre-fix `G5-B` router)

| Rank | Run (`H4-K4`, `964.5M/398.2M` act) | Exact Δ vs `g22_0` | Steps (`ms`) | **Clip EMA / OccEMA / MS-640** | **325-vid `W=8 none` (`HMM / Raw / Ind`)** | D / L / S (HMM) | L_rJ / S_rJ | Spk |
|---:|---|---|---:|---|---|---|---:|---:|
| **👑 1** | **`g22_2_m1_vfl80_tau45_l4`** | **`VFL 0.80 + tau=4.5 + L4`** | `2,931` (`203.2`) | **`58.93%`** / `60.48%` / **`63.76%`** | **`62.36%`** (`+0.33`) / **`61.11%`** / **`61.26%`** | `72.64` / **`56.44`** / `58.00` | **`46.3` / `39.0`** | `0` |
| *1b* | *`g22_2` (`native` router)* | *Same ckpt, cured native router* | *`2,931` (`203.2`)* | *`58.93% / 60.48% / 63.76%`* | *`62.33%` (`-0.024`) / `61.10%` / `61.25%`* | *`72.59` / `56.40` / `58.01`* | *`46.3 / 38.9`* | *`0`* |
| **🥈 2** | **`g22_3_m1_vfl80_tau35_emp34_l4`** | `VFL 0.80 + tau=3.5 + emp=0.34 + L4` | `2,949` (`202.2`) | `58.51% / 60.09% / 63.33%` | **`62.11%`** (`+0.08`) / `60.81%` / `60.90%` | `72.78` / `55.89` / `57.65` | `45.1 / 38.9` | `0` |
| **🥉 3** | **`g22_0_m1_vfl75_l4_fast_ctrl`** | **Control** (`VFL 0.75 + tau=3.5 + L4`, `5.86%` dead) | **`2,952`** (`204.3`) | `57.84% / 59.63% / 62.61%` | **`62.03%`** / `60.40%` / `60.48%` | `72.80` / `55.57` / `57.72` | `45.3 / 37.7` | `0` |
| 4 | `g22_4_m1_vfl85_tau45_l4` | `VFL 0.85 + tau=4.5 + L4` | `2,950` (**`202.1`**) | `58.11% / 60.27% / 63.05%` | `61.98%` (`-0.05`) / `60.49%` / `60.59%` | **`73.29`** / `55.77` / `56.87` | `44.8 / 37.3` | `0` |
| 5 | `g22_7_m1_vfl80_tau45_alf_slim7_s0` | `+ ALF-SLIM7 Start0` (**PRUNED**) | `2,772` (`217.0`) | `58.46% / 60.03% / 62.76%` | `61.91%` (`-0.45` vs `g22_2`) / `60.59%` / `60.75%` | `72.92` / `55.41` / `57.41` | `44.1 / 37.1` | `0` |
| 6 | `g22_1_m1_vfl75_nol4` | `VFL 0.75 + no-L4` | `2,939` (`203.0`) | `57.99% / 59.66% / 62.69%` | `61.89%` (`-0.14`) / `60.74%` / `60.95%` | `72.10` / `55.30` / **`58.27`** | `45.3 / 37.7` | `0` |
| 7 | `g22_5_m1_vfl80_tau45_alf_slim7` | `+ ALF-SLIM7 Start25` (**PRUNED**) | `2,801` (`214.5`) | `58.24%` / **`60.74%`** / `63.07%` | `61.81%` (`-0.55` vs `g22_2`) / `60.13%` / `60.33%` | `72.54` / `55.89` / `57.00` | `45.7 / 38.1` | `0` |
| 8 | `g22_6_m1_vfl80_tau45_alf_slim6` | `+ ALF-SLIM6 Start25` (**PRUNED**) | `2,724` (`221.2`) | `58.06% / 59.25% / 62.92%` | `61.57%` (`-0.79` vs `g22_2`) / `60.40%` / `60.62%` | `71.97` / `55.29` / `57.44` | `43.2 / 36.9` | `0` |

## Phase `gen21_600s_speedup_combo_qmk2` — Controlled `8 × 600.0 s` `H4-K4` `G1+G4` Speedups + `[-1,1]` + `VFL(0.75/0.80)+L4` + `QM-K2` (`v9_r3_noleak`, `0` Spikes, `0.0%` Dead)

| Rank | Run (`H4-K4`, `964.5M/398.2M` act) | Exact 1-Var Δ vs `g21_1` | Steps (`ms`) | **Clip EMA / OccEMA / MS-640** | **325-vid `W=8 none` (`HMM / Raw / Ind`)** | D / L / S (HMM) | L_rJ / S_rJ | Spk |
|---:|---|---|---:|---|---|---|---:|---:|
| **👑 1** | **`g21_2_vfl75_l4_minus1_1`** | **`rgb_norm="minus1_1"`** (`HHAAHHAA + VFL75 + L4`) | **`2,907` (`211.4`)** | **`58.88%`** / **`60.32%`** / **`63.34%`** | **`62.41%`** (`+0.92`) / `61.05%` / `61.15%` | `72.89` / **`56.16`** / `58.17` | `44.5 / 37.3` | `0` |
| **🥈 2** | **`g21_5_vfl80_l4_tau45`** | **`VFL floor=0.80 + tau=4.5`** (ImageNet) | `2,890` (**`211.2`**) | `58.57% / 60.00% / 62.94%` | **`62.15%`** (`+0.67`) / **`61.06%`** / **`61.20%`** | **`73.12`** / `55.97` / `57.36` | **`46.3` / `38.6`** | `0` |
| **🥉 3** | **`g21_4_vfl75_l4_tau25_emp34`** | **`tau=2.5 + emp=0.34`** (ImageNet) | `2,887` (`211.3`) | `58.29% / 60.03% / 62.88%` | **`62.13%`** (`+0.65`) / `60.40%` / `60.53%` | `72.63` / `55.18` / `58.58` | `44.8 / 38.4` | `0` |
| 4 | `g21_3_hahahaha_vfl75_l4_m1` | `HAHAHAHA` vs `HHAAHHAA` (`g21_2`) | `2,880` (`213.8`) | `58.58% / 59.66% / 63.10%` | `61.90%` (`-0.51` vs `g21_2`) / `60.82%` / `61.04%` | `72.31` / `55.30` / `58.08` | `42.6 / 36.7` | `0` |
| 5 | `g21_7_qm_k2_hahahaha_m1_og4x` | `QM-K2 (og 4×)` on `g21_3` (pruned) | `2,745` (`226.7`) | `58.13% / 59.37% / 63.05%` | `61.49%` (`-0.41` vs `g21_3`) / `60.27%` / `60.52%` | `71.00` / `55.42` / `58.05` | `44.2 / 37.9` | `0` |
| 6 | `g21_1_vfl75_l4_combo` | Anchor (`HHAAHHAA`, ImageNet, `VFL75 + L4`) | `2,890` (`211.2`) | `58.04% / 59.36% / 62.60%` | `61.48%` (`+0.02` vs `g21_0`) / `60.44%` / `60.52%` | `71.78` / `54.68` / `58.00` | `42.2 / 37.9` | `0` |
| 7 | `g21_0_vfl75_g1g4_ctrl` | Control (`HHAAHHAA`, ImageNet, `VFL75`, no `L4`) | `2,880` (`211.5`) | `58.43% / 59.46% / 62.77%` | `61.46%` / `60.28%` / `60.43%` | `71.67` / `55.18` / `57.53` | `44.4 / 37.3` | `0` |
| 8 | `g21_6_qm_k2_vfl75_l4` | `QM-K2 (og 3×)` on `g21_1` (pruned) | `2,802` (`225.2`) | `57.87% / 58.69% / 62.57%` | `61.30%` (`-0.18`) / `60.14%` / `60.28%` | `71.95` / `53.33` / **`58.63`** | `41.5 / 36.8` | `0` |

## Phase `gen20d_600s_loss_overhaul_and_fft` — Controlled `11 × 600.0 s` `H4-K4` Loss Overhaul + Cleanroom CUDA 2D FFT (`06c0111` + `39a1c59`, `v9_r3_noleak` `0/246`-leak, `0` Spikes, `0.0%` Dead)

| Rank | Run (`H4-K4`, `964.5M/398.2M` act) | Isolated Change vs `g20d_0` Ctrl | Steps (`ms`) | **Clip EMA / OccEMA / MS-640** | **325-vid `W=8 none` (`HMM / Raw / Ind`)** | D / L / S (HMM) | L_rJ / S_rJ | Spk |
|---:|---|---|---:|---|---|---|---:|---:|
| **🏆 1** | **`g20d_9_l01_l3_vfl_floor75`** | **`L0+L1 + VFL floor=0.75`** | **`2,875` (`213.7`)** | `59.09%` / **`60.15%`** / **`62.96%`** | **`61.73%`** (`+0.76`) / `60.73%` / `60.96%` | `71.86` / `55.03` / **`58.32`** | `43.2 / 37.8` | `0` |
| **2** | **`g20d_3_l0_l1_tau25_emp38`** | `L0+L1 + tau=2.5, emp=0.38` | `2,842` (`214.5`) | `58.03% / 58.87% / 62.01%` | **`61.50%`** (`+0.52`) / `60.63%` / `60.75%` | `71.13` / **`55.67`** / `57.70` | **`45.7`** / `37.6` | `0` |
| **3** | **`g20d_8_l01_l4_bd_unc_lovasz`** | **`L0+L1 + L4` bd Tversky + `-|z|` unc Lovász** | `2,855` (`216.4`) | `58.43% / 59.75% / 62.82%` | **`61.45%`** (`+0.48`) / `60.33%` / `60.54%` | `72.17` / `54.84` / `57.35` | `44.8 / 37.1` | `0` |
| 4 | `g20d_10_hahahaha_m1_l01_cure` | `HAHAHAHA + [-1,1] + s=1.0 + L0+L1` | `2,815` (`216.7`) | `58.50% / 59.64% / 62.83%` | `61.39%` (`+0.42`) / `60.49%` / `60.82%` | `71.29` / `55.48` / `57.40` | `44.6 / 37.2` | `0` |
| 5 | `g20d_1_hahahaha_minus1_1_q4_fft` | **`HAHAHAHA + [-1,1] + s=1.0`** (stock Q4) | `2,777` (`219.6`) | **`59.36%`** / `60.13%` / `62.95%` | `61.39%` (`+0.41`) / **`60.84%`** / **`61.15%`** | **`72.42`** / `54.74` / `57.01` | `43.5 / 36.7` | `0` |
| 6 | `g20d_2_l0_l1_absent_cure` | `L0+L1` (`empty_bg_w=0.20, fg_cap=2.5`) | `2,850` (`218.1`) | `58.03% / 58.76% / 62.43%` | `61.35%` (`+0.38`) / `60.45%` / `60.48%` | `72.07` / `54.58` / `57.41` | `43.7` / **`38.3`** | `0` |
| 7 | `g20d_7_l01_l2_hybrid_asl` | `L0+L1 + Hybrid OHEM 0.4 + ASL 3.5` (pruned) | `2,854` (`218.0`) | `57.79% / 58.93% / 61.70%` | `61.23%` (`+0.26`) / `60.22%` / `60.48%` | `71.65` / `54.71` / `57.34` | `43.1 / 37.5` | `0` |
| 8 | `g20d_0_hhaahhaa_q4_fft_ctrl` | **CONTROL** (`HHAAHHAA`, ImageNet, stock Q4) | `2,853` (`223.4`) | `58.06% / 58.86% / 62.14%` | `60.98%` / `60.36%` / `60.55%` | `71.66` / `54.24` / `57.02` | `43.7 / 37.1` | `0` |
| 9 | `g20d_6_l01_l2_pure_asl` | `L0+L1 + Pure ASL+Poly-1` (falsified) | `2,862` (`219.0`) | `57.86% / 59.12% / 61.97%` | `60.93%` (`-0.04`) / `59.86%` / `60.07%` | `71.18` / `54.06` / `57.55` | `41.9 / 36.0` | `0` |
| *Fail* | `g20d_4` / `g20d_5` | `IA-BCE (min=0.25)` / `VFL (floor=0.30)` | `2,844 / 2,814` | `occA 47.7% / 57.9%` | *(pruned — low-floor occ collapse)* | — | — | `0` |

## Phase `gen20c_600s_fair_tuning_and_ablations` — Controlled `9 × 600.0 s` `H4-K4` Fair Tuning & Ablations (`ae84b63` + Fixed `sm103_trunk_pack`, `0` Spikes, True `--rgb-norm auto` 325-Vid Streaming)

| Rank | Run (`H4-K4`, `964.5M/398.2M` act) | Isolated Change vs `g20c_1` | Steps (`ms`) | **Clip EMA / MS-640** | **325-vid `W=8 none` (`HMM / Raw / Ind`)** | D / L / S (HMM) | Dead% / Vio | Spk |
|---:|---|---|---:|---|---|---|---:|---:|
| **🏆 1** | **`g20c_2_hhaahhaa_emp03_s10`** | **`router_logit_scale=1.0`** (`emp=0.30`) | `2,834` (`218.1`) | `58.86% / 62.66%` | **`61.73% / 60.92% / 61.04%`** | **`73.19` / `54.61` / `57.39`** | `0.1% / 7.68` | `0` |
| **2** | **`g20c_7_hhaahhaa_emp03_rgb_minus1_1`** | **`rgb_norm="minus1_1"`** (`s=0.5`) | `2,815` (`220.3`) | `58.87% / 62.53%` | **`61.52%`** / `60.79%` / `60.93%` | `72.47` / `54.95` / `57.16` | `0.2% / 8.12` | `0` |
| 3 | `g20c_1_hhaahhaa_emp03_s05_base` | `4H:4A HHAAHHAA`, `emp=0.30, s=0.5` | `2,852` (`217.8`) | `58.51% / 62.44%` | `61.50%` / `60.66%` / `60.86%` | `72.28` / `54.19` / **`58.04`** | `0.9% / 5.18` | `0` |
| 4 | `g20c_3_hahahaha_emp03_s05` | **`4H:4A HAHAHAHA`** (`s=0.5`) | `2,824` (`219.8`) | **`59.29% / 63.00%`** | `61.40%` / **`60.92%`** / **`61.10%`** | `72.47` / `54.12` / `57.62` | `0.2% / 10.19` | `0` |
| 5 | `g20c_6_hhaahhaa_emp03_lr044_aux22` | `lr=0.044, aux_lr=2.2e-3` | `2,856` (`217.6`) | `58.79% / 62.34%` | `61.11%` / `60.42%` / `60.58%` | `71.65` / `54.17` / `57.50` | `2.6% / 8.61` | `0` |
| 6 | `g20c_8_hhaahhaa_emp03_hyena_paper_fix` | `hyena_paper_init + reg_mlp` (`+7.5ms`) | `2,740` (`225.3`) | `58.14% / 62.32%` | `61.11%` / `60.55%` / `60.70%` | `71.40` / **`54.99`** / `56.93` | `0.5% / 7.31` | `0` |
| 7 | `g20c_0_hhaahhaa_emp04_s05_anchor` | `emp=0.40` (Gen 20B control) | `2,857` (`219.0`) | `58.88% / 62.13%` | `60.98%` / `60.50%` / `60.62%` | `71.73` / `53.81` / `57.38` | `0.0% / 6.70` | `0` |
| 8 | `g20c_5_2h2g4a_emp03_aux143` | **`2H:2G:4A`** (`aux_lr=1.43e-3`) | `2,993` (`207.7`) | `58.79% / 61.78%` | `60.92%` / `60.30%` / `60.52%` | `70.97` / `54.51` / `57.29` | `1.5% / 7.95` | `0` |

## Phase `gen19_fast_h4k4` — Fast GMoE (`4f0650c`) `H4-K4 [4,5,6,7]` Tuning Gate (`7 × 120 s`) & `4 × 600 s` Validation Showdown (`0` Spikes)

| Rank | Run | Config (`Total / Active`) | Steps (`ms`) | **Pri EMA** | **Pri MS-640** | **Ev3TTA** | **Cust EMA / MS** | **325-vid `W=8 none` (`Ind / HMM`)** | Dead% / Vio | Spk |
|---:|---|---|---:|---:|---:|---:|---|---|---|---:|
| **🏆 1** | **`g19b_0_h2k4_fast_dsv3_prop_ctrl`** | Fast `H2-K4 [5,7]` (`681.6M/398.5M`) | `3,344` (`186.8`) | **`59.34%`** | **`63.19%`** | **`62.79%`** | **`79.34% / 81.17%`** | **`59.74%` (`59.94% / 60.49%`)** | **`1.8%` / `8.26`** | `0` |
| 2 | `g19b_2_h4k4_g15_decoupled_exp135_rlr18` | Fast `H4-K4 [4..7]` `γ=1.5` dec (`964.5M`) | `3,005` (`207.3`) | `58.44%` | `61.94%` | `61.29%` | `78.19% / 80.99%` | `58.72%` (`58.89% / 59.39%`) | `6.2%` / `15.00` | `0` |
| 3 | `g19b_1_h4k4_gamma15_base` | Fast `H4-K4 [4..7]` `γ=1.5` base (`964.5M`) | `3,001` (`207.0`) | `58.27%` | `61.90%` | `61.49%` | `77.89% / 80.47%` | — | `7.1%` / `15.00` | `0` |
| 4 | `g19b_3_h4k4_g125_decoupled_exp135_rlr18` | Fast `H4-K4 [4..7]` `γ=1.25` dec (`964.5M`) | `3,001` (`207.2`) | `58.05%` | `61.99%` | `61.54%` | `77.53% / 80.34%` | — | `6.0%` / `15.00` | `0` |

## Phase `gen18_2hr_fork_soups` — `2 × ~54 min` 2-Hr Co-Basin Fork B1 Branches & `1.0×`-Infer FP64 2-Way Soups (**Sparse GMoE Takes All-Time Overall Crown!**)

| Rank | Run / Soup | Config (`Total / Active`) | Steps | **EMA J&F** | **Pri MS-640** | **Cust MS-640** | **325-vid `W=16` `none` (`HMM`)** | **325-vid `W=16` `hflip_ms640` (`Ind/HMM`)** | Raw (`EMA`) Loss | Spk |
|---:|---|---|---:|---:|---:|---:|---|---|---:|---:|
| **👑 1** | **`g18_gmoe_2hr_t16_soup_2way`** | `0.50 G17 B0 + 0.50 G18 B1` (`681.6M/398.5M`, `1.0×`) | `37.6k` | — | — | — | **`69.45%` (`70.57%`)** (**#1!**) | **`71.83%` (`71.97% / 72.33%`)** (**#1!**) | — | — |
| 2 | `g18_dense_2hr_t16_soup_2way` | `0.50 G17 B0 + 0.50 G18 B1` (`398.8M`, `1.0×`) | `44.9k` | — | — | — | `69.44%` (`70.12%`) | `71.53%` (`71.73% / 71.75%`) | — | — |
| — | `g18_2hr_dense_t16_fork_b1_v9` | Fork `24512` `seed=101, 1.06×` LR (`398.8M`) | `44,567` | `67.58%` | **`72.69%`** | **`85.63%`** | — | — | `1.0200` (`1.0228`) | `3` |
| — | `g18_2hr_gmoe_dsv3_prop_t16_fork_b1_v9` | Fork `20599` `seed=101, 1.06×` LR (`681.6M/398.5M`) | `37,451` | `67.44%` | `72.40%` | `85.33%` | — | — | `1.0039` (`1.0091`) | `2` |

## Phase `gen17_2hr_scale_dense_vs_gmoe_t16` — `2 × 7,200.0 s` (2-Hr) Power-Lines Scale-Up: Dense vs Cured Awakened `H2-K4` GMoE + Stage-4 Real `T=16`

| Rank | Run | Config (`Total / Active`) | Steps (`Clips`) | Wall (`s`) | VRAM | **EMA J&F** | **Occ@50** | **Pri Ev3TTA** | **Pri MS-640** | **Cust EMA** | **Cust MS-640** | **325-vid `W=16` `none` (`HMM`)** | **325-vid `W=16` `hflip_ms640` (`Ind/HMM`)** | Raw (`EMA`) Loss | Spk |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| **1** | **`g17_2hr_dense_slimb_ic2_t16_sm103`** | Dense Power-Lines 2-hr + `T=16` (`398.8M`) | `45,173` (`2.766M`) | `7,176` | **`64.6G`** | **`68.26%`** | **`69.76%`** | **`72.48%`** | **`72.59%`** | **`84.09%`** | **`85.43%`** | **`69.69%` (`70.30%`)** | **`71.77%` (`71.98% / 71.93%`)** | **`0.9793`** (**`0.9919`**) | `3` |
| **2** | **`g17_2hr_h2k4_dsv3_sigmoid_prop_t16_sm103`** | H2-K4 DSV3 Sigmoid+Prop + `T=16` (`681.6M/398.5M`) | `37,759` (`2.343M`) | `7,149` | `76.5G` | `67.70%` | `69.25%` | `71.94%` | `72.54%` | `83.63%` | `85.35%` | `69.11%` (`69.98%`) | `71.47%` (`71.65% / 71.70%`) | `0.9977` (`1.0063`) | **`1`** |

## Phase `gen16b_1hr_wake_gmoe_t16` — `2 × 3,600.0 s` Awakened `H2-K4` GMoE + Stage-4 Real `T=16` Showdown (**Clean `v9_noleak` + `v10_t16_noleak` + `sm_103` 5-Pack**)

| Rank | Run | Config (`Total / Active`) | Steps (`Clips`) | Harm `ms` | VRAM | **EMA J&F** | **Occ@50** | **Pri Ev3TTA** | **Pri MS-640** | **Cust EMA** | **Cust MS-640** | **325-vid `W=16` Raw (`HMM-v3b`)** | Raw (`EMA`) Loss | Router (`pmax/dead%/bmax`) | Spk |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| **1** | **`g16b_1hr_h2k4_dsv3_sigmoid_t16`** | DSV3 Sigmoid+L1 + `1.0×` LR + `T=16` (`681.6M/398.5M`) | `19,241` (`1.214M`) | `188.6` | `76.5G` | `65.55%` | **`67.28%`** | `69.94%` | **`70.47%`** | **`83.12%`** | **`85.06%`** | **`67.37%` (`68.23%`)** | **`1.0189`** (`1.0263`) | **`0.787 / 0–2.1% (6.8% CD) / 23.66`** | `1` |
| 2 | `g16b_1hr_h2k4_gold_softmax_t16` | Gold Softmax (`z=1.5e-4`) + `1.0×` LR + `T=16` (`681.6M/398.5M`) | `19,303` (`1.222M`) | **`188.0`** | `76.5G` | **`65.64%`** | `67.02%` | **`69.98%`** | `70.43%` | `82.03%` | `84.73%` | `66.77%` (`67.42%`) | `1.0206` (**`1.0193`**) | `0.036 (H=0.985) / 0.6% / 0.091` | `2` |

## Phase `gen13_1hr_teacher_scale` — `2 × 3,600.0 s` 1-Hour Scaled Teacher Showdown (**Clean `v9_noleak` + `sm_103` Lossless 5-Pack**)

| Rank | Run | Config (`Total / Active`) | Steps (`Clips`) | `512² ms` | VRAM | **EMA J&F** | **Occ@50** | **Pri Ev3TTA** | **Pri MS-640** | **Cust EMA** (`M23`) | **Cust MS-640** | D / S / L | Raw (`EMA`) Loss | Router (`pmax/H/vio/dead%`) | Spk |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| **1** | **`g13_1hr_dense_slimb_ic2_sm103`** | Dense OptB+P6k+sm103 (`398.8M`) | `22,537` (`1.567M`) | **`174.6`** | **`64.8G`** | **`66.71%`** | **`68.03%`** | `70.27%` | **`71.15%`** | **`83.50%`** (`83.68%`) | **`85.14%`** | **`79.52 / 58.67 / 61.90`** | `1.0366` (`1.0415`) | — | **0** |
| **2** | **`g13_1hr_gmoe_h2_k4_lr07x_sm103`** | H2-K4 `0.7×`+sm103 (`681.6M/398.5M`) | `18,884` (`1.319M`) | `214.0` | `76.8G` | `65.85%` | `67.78%` | **`70.52%`** | `71.13%` | `83.23%` (`83.45%`) | `84.77%` | `77.87 / 57.98 / 61.70` | **`1.0283`** (**`1.0341`**) | **`0.031 / 0.977 / 0.38 / 0.0%`** | **0** |

## Phase `gen12_gmoe_full_v2` — Consolidated `5 × 600.0 s` Blackwell `GMoE-G4` vs Dense Showdown (**Clean `v9_noleak` + `DynMBS Opt B` + Pro6k Aug Stack**, Sorted by Primary `MS-640`)

> **Campaign Summary ([audit](../docs/gen12_gmoe_audit.md)):** 23 completed zero-spike Gen 12 runs (`8` Gate v1 + `7` Gate v2 + `3` Stall-Free Check + `5` Full `600 s`). Fixing uncentred `z_loss` router collapse (`48.7% → 0.0%` dead), moving to Hybrid `H2/H4 K4 (N'=64, k'=4, F=384)`, fixing per-bucket `4-OKLS/rank` sharding, and applying GB300×2's `6d1692a` `0.70×` peak LR rule closed **`79%`** of the `120 s → 600 s` gap (`-1.83 → -0.38 pp` PriEMA), with `g12f_2` (`681.6M`) beating Dense on DAVIS-17 (`71.19%` vs `71.00%`) at `16%` fewer clips while sustaining **`993–998 W` mean** across all 8 B300s.

| Rank | Run | Config (`Total / Active`) | Steps (`Clips`) | `512² ms` | Power (`mean/max`) | VRAM | **EMA J&F** (`Soup`) | **Pri Ev3TTA** | **Pri MS-640** | **Cust EMA** (`Soup`) | **Cust MS-640** | D / S / L | Raw Loss | Router (`pmax/H/vio/dead%`) | Spk |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| **1** | **`g12f_0_dense_pro6k_ctrl`** | Dense OptB+P6k (`398.8M`) | `3,720` (`264.3k`) | **`183.2`** | `995 / 1002 W` | `65.3G` | **`59.10%`** (`59.26%`) | **`62.75%`** | **`63.06%`** | **`79.75%`** (`79.82%`) | **`81.52%`** | `71.00 / 52.63 / 53.66` | **`1.1599`** | — | **0** |
| **2** | **`g12f_2_gmoe_h2_k4_lr07x`** | H2 `[5,7]` K4 `0.7×` LR (`681.6M/398.5M`) | `3,124` (`222.0k`) | `220.5` | `993 / 1017 W` | `77.3G` | `58.72%` (`58.76%`) | `62.43%` | `62.45%` | `79.18%` (`79.20%`) | `80.99%` | **`71.19`**` / 52.23 / 52.75` | `1.1814` | **`0.075 / 0.920 / 0.63 / 0.0%`** | **0** |
| 3 | `g12f_1_gmoe_h2_k4_682m` | H2 `[5,7]` K4 `1.0×` LR (`681.6M/398.5M`) | `3,112` (`221.2k`) | `221.8` | `988 / 1000 W` | `77.3G` | `57.98%` (`57.98%`) | `60.93%` | `61.96%` | `78.20%` (`78.18%`) | `81.18%` | `70.20 / 52.05 / 51.69` | `1.2028` | `0.057 / 0.922 / 13.94 / 0.4%` | **0** |
| 4 | `g12f_4_gmoe_h4_k4_lr07x` | H4 `[4..7]` K4 `0.7×` LR (`964.5M/398.2M`) | `2,675` (`190.2k`) | `258.6` | **`998 / 1010 W`** | `84.4G` | `57.60%` (`57.60%`) | `60.49%` | `60.89%` | `77.32%` (`77.35%`) | `80.77%` | `70.88 / 51.23 / 50.71` | `1.2377` | **`0.072 / 0.920 / 6.98 / 0.0%`** | **0** |
| 5 | `g12f_3_gmoe_h4_k4_965m` | H4 `[4..7]` K4 `1.0×` LR (`964.5M/398.2M`) | `2,671` (`190.0k`) | `259.2` | `998 / 1012 W` | `84.4G` | `57.14%` (`57.15%`) | `60.24%` | `60.70%` | `77.05%` (`77.04%`) | `80.15%` | `69.28 / 51.70 / 50.42` | `1.2248` | `0.056 / 0.946 / 7.12 / 0.3%` | **0** |

## Phase `gen11_full_v2` — Consolidated `8 × 600.0 s` Power-Saturation & Pro6k-Aug Showdown (**Clean `v9_noleak` + Strict-Causal-ROI-Zoom Cohort**, Sorted by Primary `MS-640 hmm_v2 J&F`)

> **Milestone Cohort:** Combines `autocast(bf16)` fix, `DynMBS Opt B (16/8/8 @ ~990 W NVFP4)`, and `Pro6k Aug Stack` (`occsweep=0.25 + cam_affine=0.35 + AA + no_cp`) with pure `AttnRes` pruned ([audit](../docs/gen11_full_v2_audit.md)). All 4 `Opt B` arms logged **`0` loss spikes**, **`+42%..+54%` clips**, and swept Ranks `#1`–`#4` with new all-time single-checkpoint records across every headline metric.

| Rank | Run | Preset (`Params`) | Config (`mbs`) | Active (s) | Steps (Clips) | **EMA J&F** | **Occ@50** | Raw J&F | **Pri LegTTA** | **Pri Ev3TTA** | **Pri MS-640 v2** (`std`) | **Cust Mac26 (`M23`)** | **Cust MS-640 v2** (`comp`) | DAVIS17 | SA-V | LVOS v2 | TRUE `512²` (ms) | VRAM (GB) | Clip% / Spk |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`g11f_2_slimb_ic2_dynmbs_optB`** | `slimb_ic2_2048_l8` (`398.8M`) | `OptB 16/8/8` *(fork 2044)* | 603.8 | 3,715 (`264.0k`) | 59.86% | 60.63% | 59.83% | **62.98%** | **63.21%** | **63.58%** (**63.66%**) | 79.15% (80.16%) | 81.00% (81.07%) | 72.39% | 52.84% | 54.35% | 182.8 | 65.3 | 0.27% / **0** |
| **2** | **`g11f_7_slimb_s8win2_dynmbs_optB_pro6k`** | `slimb_s8win2_2048_l8` (`398.7M`) | `S8W2+OptB+P6k` *(fork 2117)* | 604.8 | 3,848 (**`273.3k`**) | 58.91% | 60.33% | 58.75% | 62.69% | 62.77% | 63.56% (63.37%) | 78.65% (79.82%) | 80.80% (80.92%) | 71.76% | 51.68% | 53.29% | 176.1 | 63.4 | 0.29% / **0** |
| **3** | **`g11f_8_slimb_ic2_dynmbs_optB_pro6k_lr35_s370`** | `slimb_ic2_2048_l8` (`398.8M`) | `OptB+P6k lr35 70%S3` | 603.5 | 3,630 (`252.9k`) | 59.78% | 60.62% | 59.85% | 62.52% | 63.12% | 63.43% (63.65%) | 78.87% (79.88%) | **81.76%** (81.83%) | 72.41% | **53.29%** | 53.66% | 182.7 | 65.3 | **0.22%** / **0** |
| **4** | **`g11f_4_slimb_ic2_dynmbs_optB_pro6k`** | `slimb_ic2_2048_l8` (`398.8M`) | `OptB+P6k 16/8/8` *(fork 2042)* | 603.4 | 3,711 (`263.7k`) | **59.99%** | **60.71%** | **60.05%** | 62.88% | 62.87% | 63.27% (63.38%) | **79.51%** (**80.27%**) | 81.73% (**81.84%**) | **72.57%** | 52.86% | **54.55%** | 182.7 | 65.3 | 0.24% / **0** |
| 5 | `g11f_1_slimb_ic2_ampfix_ctrl` | `slimb_ic2_2048_l8` (`398.8M`) | `AMPFix ctrl 4/4/4` *(C2 −32.8s)* | 567.2 | 5,561 (`178.0k`) | 58.81% | 59.22% | 58.72% | 61.57% | 62.25% | 63.08% (62.73%) | 78.81% (79.71%) | 80.55% (80.68%) | 71.79% | 52.37% | 52.26% | 100.3 | **36.9** | 0.79% / 1 |
| 6 | `g11f_5_slimb_ic2_occsweep_solo` | `slimb_ic2_2048_l8` (`398.8M`) | `occsweep=0.25 4/4/4` | 587.4 | 5,803 (`185.7k`) | 58.96% | 59.52% | 58.56% | 62.06% | 62.62% | 62.82% (62.64%) | 78.70% (79.40%) | 80.39% (80.53%) | 72.05% | 53.26% | 51.59% | 100.7 | **36.9** | 0.78% / 1 |
| 7 | `g11f_6_slimb_ic2_nocp_cam_aa` | `slimb_ic2_2048_l8` (`398.8M`) | `no_cp+cam+AA 4/4/4` | 592.6 | 5,937 (`190.0k`) | 58.78% | 59.51% | 58.86% | 61.56% | 62.16% | 62.61% (62.44%) | 78.70% (79.52%) | 80.96% (81.03%) | 71.48% | 52.84% | 52.02% | 100.4 | **36.9** | 0.86% / 4 |
| 8 | `g11f_3_slimb_ic2_pro6k_aug_stack` | `slimb_ic2_2048_l8` (`398.8M`) | `Pro6k Stack 4/4/4` *(fork 3323)* | 591.4 | **6,041** (`193.3k`) | 58.51% | 59.09% | 58.42% | 61.46% | 61.95% | 62.10% (62.20%) | 78.11% (79.60%) | 81.33% (81.44%) | 71.54% | 53.06% | 50.93% | **100.2** | **36.9** | 0.73% / 5 |

## Phase `gen10b2_fork_soup` — `g10b_2` 55%-Rewind 2-Branch Fork Soup (**Clean `*_noleak`**, Resumed from `fork_step3144`, Sorted by Primary `MS-640 hmm_v2 J&F`)

> **Early-Cap Note ([audit](../docs/gen11_gate_audit.md) §5):** Both branches hit raw `cum_train_wall_s >= time_budget_s (630.0 s)` before `step 5,144` BF16 Cooldown (`B1` `85.6%`, `B2` `89.0%`) because `fork_cum_train_wall_s = 400.2 s` included `92.2 s` pre-fork JIT + `28–40 s` resume JIT. Future `600 s`-parent fork soups must set `time_budget_s >= 900.0`.

| Rank | Run | Preset (`Params`) | Config / Data | Active (s) | Steps | **EMA J&F** | **Occ@50** | Raw J&F | **Pri LegTTA** | **Pri Ev3TTA** | **Pri MS-640 v2** (`std`) | **Cust Mac26 (`M23`)** | **Cust MS-640 v2** (`comp`) | DAVIS17 | SA-V | LVOS v2 | TRUE `512²` (ms) | VRAM (GB) | Clip% / Spk |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`g10b2_fork_b2_boundary_cust`** | `slimb_ic2_2048_l8` (`398.8M`) | `Fork3144+v8_nl` *(cap 630s)* | 510.0 | 5,085/5,715 | **58.29%** | **59.25%** | **57.91%** | **60.68%** | **61.52%** | **62.36%** (**61.74%**) | 77.99% (**79.35%**) | **81.43%** (**81.49%**) | **72.17%** | 50.52% | **52.18%** | **100.4** | 38.2 | **0.00%** / 4 |
| 2 | `g10b2_fork_b1_sav_reapp` | `slimb_ic2_2048_l8` (`398.8M`) | `Fork3144+v9_nl` *(cap 630s)* | 498.1 | 4,893/5,715 | 57.66% | 58.36% | 56.79% | 60.31% | 60.72% | 60.92% (61.01%) | **78.29%** (78.91%) | 79.90% (79.99%) | 70.67% | **51.50%** | 50.81% | 103.1 | **36.0** | 0.06% / **1** |

## Phase `gen10b_full` — Consolidated `8 × 600.0 s` Mega-Showdown (**Clean `*_noleak` + Strict-Causal-ROI-Zoom Cohort**, Sorted by Primary `MS-640 hmm_v2 J&F`)

> **Cohort Boundary:** First `600.0 s` campaign trained exclusively on leak-purged `*_noleak` manifests (`241` quarantine keys removed; `0` eval/blocklist/Tier-A/rec-Tier-B overlaps verified by `audit_data_overlap.py`) and evaluated with strict `roi_zoom_mode="causal_chunked"`. `TRUE 512² ms` is the 10-step wall-clock median in the post-warmup `512²` NVFP4 window ([audit](../docs/gen10b_full_audit.md) §2).

| Rank | Run | Preset (`Params`) | Config / Data | Active (s) | Steps | **EMA J&F** | **Occ@50** | Raw J&F | **Pri LegTTA** | **Pri Ev3TTA** | **Pri MS-640 v2** (`std`) | **Cust Mac26 (`M23`)** | **Cust MS-640 v2** (`comp`) | DAVIS17 | SA-V | LVOS v2 | TRUE `512²` (ms) | VRAM (GB) | Clip% / Spk |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`g10b_4_slimb_s8win2_ring_v9`** | `slimb_s8win2_2048_l8` (`398.7M`) | `S8W2+v9_nl` *(C2 −29.6s)* | 568.4 | 5,693 | 58.37% | 59.39% | 58.35% | **61.97%** | 62.17% | **62.91%** (62.64%) | 78.18% (78.99%) | 80.01% (80.05%) | 71.18% | 52.38% | 51.54% | 101.1 | **36.0** | 0.79% / 1 |
| **2** | `g10b_3_slimb_ic2_v8_clean` | `slimb_ic2_2048_l8` (`398.8M`) | `IC2+v8_nl` | 592.2 | 5,771 | 58.35% | 59.37% | 58.04% | 61.62% | 62.10% | 62.76% (**62.80%**) | 78.47% (**79.36%**) | 80.00% (80.07%) | 70.85% | 51.32% | **52.87%** | 104.4 | 37.8 | 0.97% / 2 |
| **3** | **`g10b_2_slimb_ic2_v9_flagship`** | `slimb_ic2_2048_l8` (`398.8M`) | `IC2+v9_nl` *(fork 3144)* | 598.7 | 5,715 | **58.58%** | **59.62%** | **58.54%** | 61.62% | **62.18%** | 62.75% (62.65%) | **78.50%** (79.35%) | **80.55%** (**80.68%**) | 70.66% | 52.32% | 52.77% | 104.3 | 37.0 | 0.79% / 2 |
| 4 | `g10b_1_slimb_v9_flagship` | `slimb_hprefp8_2048_l8` (`398.5M`) | `SlimB+v9_nl` *(fork 3323)* | 589.6 | **6,041** | 58.27% | 59.34% | 58.12% | 61.29% | 61.93% | 62.32% (62.39%) | 77.55% (78.98%) | 80.07% (80.15%) | 70.33% | **52.56%** | 51.91% | **97.9** | 36.4 | 0.79% / 1 |
| 5 | **`g10b_8_mo_idbank_k3_corr_aux_v9`** | `slimb_mo_k3_2048_l8` (`398.8M`) | `K=3+cAux+v9_nl` (`zc7.5`) | 594.4 | 4,764 | 58.19% | 59.22% | 58.00% | 61.27% | 61.64% | 62.07% (62.07%) | 77.17% (78.80%) | 80.41% (80.46%) | **71.62%** | 51.12% | 51.82% | 134.0 | 45.6 | **0.59%** / 7 |
| 6 | `g10b_5_slimb_v10_t16_cd5` | `slimb_hprefp8_2048_l8` (`398.5M`) | `T=16+CD5+v10_nl` | 601.9 | 5,767 | 57.90% | 58.79% | 57.96% | 60.84% | 61.62% | 62.05% (62.30%) | 77.21% (78.89%) | 79.45% (79.50%) | 69.92% | 51.69% | 52.08% | **97.2** *(S4:128.4)* | 62.0 | 0.71% / **0** |
| 7 | `g10b_6_slimb_closedloop_fgkv` | `slimb_closedlp_2048_l8` (`399.3M`) | `CL+FGKV+v9_nl` *(C2 −24.8s)* | 573.2 | 5,484 | 57.39% | 58.51% | 57.11% | 60.46% | 61.15% | 61.88% (61.61%) | 77.25% (79.00%) | 79.70% (79.83%) | 70.17% | 51.04% | 50.97% | 103.7 | 36.7 | 0.66% / 1 |
| 8 | `g10b_7_slimb_discmf_ptr_mq` | `slimb_discmf_mq_2048_l8` (`400.9M`) | `DMF+Ptr+MQ+v9_nl` | 581.7 | 5,236 | 56.78% | 57.95% | 56.68% | 60.19% | 60.65% | 60.83% (60.72%) | 77.57% (78.61%) | 78.47% (78.62%) | 70.21% | 50.79% | 49.33% | 111.9 | 36.4 | 0.88% / 2 |

## Phase `gen9b_full` — Consolidated `8 × 600.0 s` Mega-Showdown (Pre-Purge Cohort, Sorted by Primary `MS-640 hmm_v2 J&F`)

| Rank | Run | Preset (`Params`) | Config / Data | Active (s) | Steps | **EMA J&F** | **Occ@50** | Raw J&F | **Pri LegTTA** | **Pri Ev3TTA** | **Pri MS-640 v2** (`std`) | **Cust Mac26 (`M23`)** | **Cust LegTTA** (`MS640-std`) | DAVIS17 | SA-V | LVOS v2 | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`g9b_2_fast2tap_v2_v9_longsav`** | `fast2tap_v2_2048_l8` (`398.6M`) | `Q1v2+Gl+v9` | 600.1 | **5,557** | 57.04% | 58.62% | 56.91% | 60.88% | 61.68% | **62.44%** (62.08%) | 77.97% (79.10%) | 81.07% (80.53%) | 69.80% | 50.05% | 51.26% | **110.5** | **36.8** | **0** |
| **2** | **`g9b_3_fast2tap_ic2_flagship`** | `fast2tap_ic2_2048_l8` (`399.6M`) | `Q1v2+Gl+IC2` | 598.0 | 5,029 | 57.33% | 58.41% | 57.02% | 60.84% | **62.26%** | 62.35% (61.75%) | **79.25%** (**79.75%**) | **81.64%** (**81.59%**) | 69.72% | 50.76% | 51.50% | 122.1 | 38.3 | 3 |
| **3** | **`g9b_7_ic2_s8win2_v9_chimera`** | `ic2_s8win2_2048_l8` (`399.9M`) | `IC2+S8W+v9` | 597.0 | 4,905 | **58.28%** | **59.09%** | **58.26%** | **61.35%** | 61.53% | 62.07% (**62.27%**) | 77.84% (79.15%) | 80.91% (80.30%) | **71.10%** | **52.35%** | 51.41% | 125.6 | 38.8 | 2 |
| **4** | **`g9b_5_fast2tap_v2_triton_q8`** | `gdnfreeze_q8_2048_l8` (`400.5M`) | `Q1v2+Gl+TQ8` | 599.4 | 5,401 | 57.20% | 57.92% | 57.06% | 59.88% | 61.42% | 61.92% (61.27%) | 77.55% (78.50%) | 80.87% (80.41%) | 69.81% | 49.84% | **51.94%** | 113.6 | 37.4 | 4 |
| 5 | `g9b_4_fast2tap_v2_s8win2` | `v2_s8win2_2048_l8` (`398.8M`) | `Q1v2+Gl+S8W` | 599.2 | 5,385 | 57.17% | 58.16% | 56.77% | 60.35% | 61.38% | 61.57% (60.92%) | 77.93% (78.99%) | 80.96% (80.20%) | 70.65% | 49.38% | 51.50% | 114.5 | 37.3 | 4 |
| 6 | `g9b_1_fast2tap_v2_flagship` | `fast2tap_v2_2048_l8` (`398.6M`) | `Q1v2+Gl Base` | 599.0 | 5,533 | 57.18% | 58.37% | 57.18% | 60.47% | 61.01% | 61.53% (61.25%) | 78.51% (79.13%) | 81.20% (81.15%) | 70.64% | 49.31% | 51.59% | 110.7 | 37.3 | 1 |
| 7 | `g9b_6_fast2tap_v2_640_wave10` | `fast2tap_v2_2048_l8` (`398.6M`) | `640² W10+v9` | 600.6 | 4,849 | 56.87% | 57.26% | 56.75% | 59.59% | 59.49% | 60.80% (61.22%) | 76.16% (77.85%) | 79.50% (78.60%) | 68.98% | 52.30% | 49.33% | 129.2 | 49.9 | 1 |
| 8 | `g9b_8_apex_ic2_q8_s8win2_640` | `ic2_q8_s8win2_2048_l8` (`401.8M`) | `APEX 640²+v9` | 600.4 | 4,173 | 56.41% | 56.29% | 56.20% | 59.57% | 59.49% | 59.92% (60.46%) | 75.62% (77.87%) | 79.75% (79.06%) | 67.32% | 52.05% | 49.87% | 151.9 | 54.6 | 1 |

## Phase `gen8b_full` — Consolidated `8 × 600.0 s` Mega-Showdown (Sorted by Base Primary `EMA J&F`)

| Rank | Run | Preset (`Params`) | Config | Active (s) | Steps | **EMA J&F** | **Occ@50** | Raw J&F | **Comp Pri** | **Comp+TTA Pri** | **Cust Mac26 (`M23`)** | **Comp+TTA Cust** | DAVIS17 | SA-V | LVOS v2 | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`g8b_6_ult3_2tap_ic2_flagship`** | `corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8` (`396.3M`) | `S14 Q1+IC2` | 614.9 | 4,580 | **57.04%** | 58.00% | 56.77% | **59.22%** | 59.96% | 77.76% (**79.25%**) | 80.96% | 70.54% | 49.65% | 50.93% | 143.5 | 38.7 | **1** |
| **2** | **`g8b_4_ult3_s10_2tap_flagship`** | `corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8` (`395.7M`) | `S14 Q1+2Tap` | 614.8 | 5,057 | **56.73%** | **58.05%** | 56.36% | 59.18% | **60.19%** | **77.77%** (78.57%) | 79.64% | 69.33% | **50.11%** | 50.76% | 127.1 | 36.6 | 2 |
| **3** | **`g8b_7_ult3_ps4x_v8_clean_ab`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.7M`) | `S14 Q1+v8` | 618.9 | 5,521 | **56.55%** | 57.95% | **56.79%** | 59.15% | 59.94% | 77.73% (78.98%) | **80.97%** | 69.54% | 49.13% | **50.99%** | 115.2 | **33.8** | **1** |
| 4 | `g8b_5_ult3_ps4x_ic2_flagship` | `corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8` (`396.3M`) | `S14 Q1+IC2` | 616.8 | 5,015 | **56.43%** | 57.28% | 56.45% | 58.54% | 59.75% | 77.36% (78.79%) | 80.71% | 69.38% | 49.79% | 50.11% | 133.2 | 35.9 | **1** |
| 5 | `g8b_1_ult3_ps4x_s14_flagship` | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.7M`) | `S14 Q1 Base` | 608.8 | 5,394 | **56.27%** | 57.32% | 56.36% | 58.64% | 59.54% | 77.20% (78.53%) | 80.67% | 68.93% | 49.96% | 49.93% | 116.1 | **33.8** | **1** |
| 6 | `g8b_3_ult3_ps4x_sj0_ab` | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.7M`) | `S14 Q1 SJ=0` | 611.5 | 5,406 | **56.17%** | 56.98% | 55.94% | 58.23% | 59.16% | 76.75% (78.78%) | 80.59% | 69.04% | 48.94% | 50.51% | 116.0 | **33.8** | **1** |
| 7 | `g8b_8_6xfa3d_ps4x_flagship` | `corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8` (`395.5M`) | `S14 Q1 6×FA` | 619.7 | **5,554** | **56.08%** | 57.07% | 55.76% | 58.54% | 59.48% | 77.65% (79.11%) | 80.68% | **70.61%** | 47.98% | 49.65% | 114.9 | 34.0 | 2 |
| 8 | `g8b_2_ult3_ps4x_q1_off_ab` | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.7M`) | `S14 L2 Q1=0` | 616.6 | 5,511 | **55.89%** | 57.03% | 55.89% | 58.50% | 59.74% | 77.40% (78.72%) | 80.92% | 69.83% | 48.29% | 49.56% | **114.7** | **33.8** | 5 |

## Phase `gen7b_full` — Consolidated `8 × 600.0 s` Mega-Showdown (Sorted by Primary `EMA J&F`)

| Rank | Run | Preset (`Params`) | Prec | Active (s) | Steps | **EMA J&F** | **Occ@50** | Raw J&F | **S2L+HMM** | **ROI-Zoom+HMM** | **Cust EMA (`µ`)** | **Cust RZ** | DAVIS17 | SA-V | LVOS v2 | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`g7b_7_ult3_2h2g4a_ps4x_nvfp4`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.7M`) | `NVFP4+4×FP8` | 612.5 | **5,239** | **57.48%** | **58.15%** | **57.37%** | **58.23%** | **58.68%** | 76.05% (78.57%) | 78.99% | **70.47%** | **50.67%** | **51.29%** | **120.1** | 35.0 | 4 |
| 2 | `g7b_1_2tap_s9_mxfp8_ctrl` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | `MXFP8` | 606.5 | 4,622 | **56.78%** | 57.21% | 56.66% | 57.38% | 58.37% | 76.55% (78.31%) | 79.11% | 69.94% | 50.27% | 50.14% | 141.4 | 37.7 | 4 |
| 3 | `g7b_4_ps4x_s9_nvfp4_flagship` | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.9M`) | `NVFP4+2×FP8` | 609.8 | 5,170 | **56.73%** | 57.15% | 56.42% | 57.33% | 58.44% | 76.01% (78.27%) | 78.74% | 69.82% | 50.46% | 49.90% | 121.2 | **34.7** | **1** |
| 4 | `g7b_2_2tap_s9_nvfp4_ult` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | `NVFP4+2×FP8` | 608.0 | 4,674 | **56.68%** | 57.41% | 56.29% | 57.58% | 58.03% | 75.91% (78.16%) | 78.26% | 69.61% | 50.46% | 49.96% | 133.0 | 37.7 | 5 |
| 5 | **`g7b_6_2tap_ic2_devos_nvfp4`** | `corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8` (`396.5M`) | `NVFP4+2×FP8` | 610.4 | 4,302 | **56.35%** | 56.86% | 55.90% | 57.38% | 57.17% | **77.68%** (**78.62%**) | **79.59%** | 70.30% | 49.21% | 49.53% | 162.5 | 40.5 | **1** |
| 6 | `g7b_5_ps4x_ic2_devos_nvfp4` | `corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8` (`396.5M`) | `NVFP4+2×FP8` | 608.2 | 4,726 | **56.12%** | 56.85% | 55.85% | 57.07% | 57.51% | 76.82% (78.56%) | 79.13% | 70.27% | 49.07% | 49.03% | 138.8 | 37.5 | 4 |
| 7 | `g7b_3_ps4x_s9_mxfp8` | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.9M`) | `MXFP8` | 608.6 | 5,117 | **55.98%** | 57.20% | 55.64% | 57.14% | 58.21% | 76.35% (78.55%) | 79.06% | 69.41% | 49.46% | 49.06% | 121.4 | **34.7** | 3 |
| 8 | `g7b_8_ps4x_nvfp4_stage4_t16_inter50` | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.9M`) | `NVFP4+T16i` | 565.3 | 4,282 | **55.36%** | 56.33% | 55.19% | 56.33% | 56.58% | 75.69% (77.42%) | 78.71% | 68.88% | 48.80% | 48.38% | 137.5 | 61.9 | 4 |

## Phase `gen6e_full` — Consolidated `8 × 600.0 s` Mega-Showdown (Sorted by Primary `EMA J&F`)

| Rank | Run | Preset (`Params`) | Dataset | Active (s) | Steps | **EMA J&F** | **Occ@50** | Raw J&F | **S2L+HMM** | **ROI-Zoom+HMM** | **Cust EMA (`µ`)** | **Cust RZ** | DAVIS17 | SA-V | LVOS v2 | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`g6e_full_3_flagship_2tap_v6b`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | `v6b_lvos` | 611.4 | 4,125 | **56.34%** | **56.67%** | **55.90%** | **57.11%** | **57.74%** | 76.53% (78.25%) | 78.75% | 69.02% | **49.64%** | **50.36%** | 152.6 | 40.1 | **0** |
| 2 | `g6e_full_8_2stage_vs_3stage_v6b` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | `v6b_lvos` | 614.1 | **4,322** | **55.72%** | 56.08% | 55.68% | 56.56% | 56.90% | 76.53% (78.18%) | 78.48% | **69.82%** | 49.42% | 47.91% | **144.1** | **40.1** | 1 |
| 3 | `g6e_full_5_4tap_asym_mfbank_v6b` | `corrgdn2_3to1_asym_mfbank_gn_2048_l8` (`397.1M`) | `v6b_lvos` | 613.3 | 4,287 | **55.60%** | 56.12% | 55.24% | 56.51% | 57.04% | 76.50% (78.12%) | 79.01% | 69.03% | 48.96% | 48.80% | 145.9 | 41.2 | 2 |
| 4 | `g6e_full_4_flagship_2tap_oldwd` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | `v6b_lvos` | 613.9 | 4,114 | **55.51%** | 56.13% | 55.33% | 56.77% | 57.15% | 76.35% (78.11%) | **79.09%** | 68.13% | 49.09% | 49.33% | 152.7 | 40.1 | 2 |
| 5 | `g6e_full_6_m3_asym_2tap_v6b` | `corrgdn2_m3_3to1_asym_2tap_2048_l8` (`396.1M`) | `v6b_lvos` | 609.4 | 3,766 | **55.46%** | 55.80% | 54.97% | 55.92% | 57.00% | 75.80% (77.48%) | 77.82% | 68.62% | 48.50% | 49.27% | 200.4 | 40.1 | 1 |
| 6 | `g6e_full_7_m3_asym_mfbank_v6b` | `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8` (`397.6M`) | `v6b_lvos` | 613.6 | 3,557 | **55.19%** | 55.49% | 54.76% | 55.79% | 56.70% | 76.00% (77.55%) | 78.17% | 68.10% | 49.25% | 48.21% | 175.9 | 41.3 | **0** |
| 7 | `g6e_full_2_flagship_2tap_v6` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | `v6_natocc` | 618.5 | 4,207 | **55.10%** | 55.67% | 54.82% | 55.90% | 56.50% | **77.26%** (78.15%) | 79.03% | 67.97% | 48.89% | 48.44% | 154.5 | 40.1 | 1 |
| 8 | `g6e_full_1_v4_gen6c2_ctrl` | `corrgdn2_v2_2048_l8` (`396.6M`) | `v4` | 612.5 | 3,951 | **54.54%** | 55.41% | 54.31% | 55.61% | 56.03% | 76.86% (**78.50%**) | 78.80% | 68.88% | 45.58% | 49.18% | 156.5 | 41.5 | 1 |

## Phase `gen2_full` — Dataset `v4` (7 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `full_iso_mid_1792_l12_1to3_fnone_okls_fast` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 595.0 | 2,447 | **43.66%** | 43.55% | **71.22%** | 40.48% | 46.84% | 58.61% | 30.74% | 41.63% | 90.28% | 135.4 | 236.3 | 58.6 | 0 |
| 2 | `full_iso_mid_1792_l12_1to3_fnone_normuon` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | NorMuon | 583.9 | 2,527 | **43.06%** | 42.94% | **71.72%** | 39.98% | 46.13% | 58.79% | 29.17% | 41.22% | 90.28% | 140.0 | 228.6 | 52.9 | 0 |
| 3 | `full_iso_mid_1792_l12_1to3_fnone_okls_cans` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (CANS) | 631.2 | 2,185 | **42.09%** | 41.90% | **69.39%** | 39.00% | 45.19% | 57.35% | 28.12% | 40.81% | 90.28% | 122.1 | 262.1 | 57.4 | 0 |
| 4 | `full_iso_mid_1792_l12_1to3_fnone_shampoo_fast` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Shampoo (It Cancels) | 602.7 | 2,486 | **41.45%** | 41.63% | **69.90%** | 38.48% | 44.43% | 57.08% | 28.10% | 39.17% | 90.28% | 135.6 | 236.0 | 57.1 | 0 |
| 5 | `full_iso_mid_1792_l12_1to3_fnone_adamw` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | AdamW | 589.4 | 2,593 | **40.06%** | 39.79% | **67.73%** | 37.11% | 43.01% | 55.65% | 26.57% | 37.97% | 90.28% | 142.3 | 224.8 | 52.6 | 0 |
| 6 | `full_iso_mid_1792_l12_1to3_fnone_muon` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Muon | 587.5 | 2,541 | **39.64%** | 39.48% | **66.53%** | 36.85% | 42.44% | 55.81% | 25.77% | 37.35% | 90.28% | 139.9 | 228.7 | 52.9 | 0 |
| 7 | `full_iso_mid_1792_l12_1to3_fnone_kfac_fast` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | K-FAC (It Cancels) | 596.1 | 2,448 | **36.64%** | 36.37% | **65.07%** | 33.84% | 39.44% | 50.66% | 23.63% | 35.63% | 90.28% | 134.7 | 237.6 | 55.4 | 0 |

## Phase `gen3` — Dataset `v4` (17 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gen3_g3_0_iso_1to3_2d1d` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorOKLS | 143.4 | 499 | **37.00%** | **37.00%** | 37.15% | **57.48%** | 34.59% | 39.40% | 49.00% | 30.79% | 31.20% | 89.64% | 150.3 | 212.9 | 56.6 | 0 |
| 2 | `gen3_r3_v21` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 146.4 | 479 | **36.21%** | **36.23%** | 36.18% | **56.44%** | 33.98% | 38.43% | 45.44% | 32.84% | 30.34% | 89.47% | 141.8 | 225.6 | 57.3 | 0 |
| 3 | `gen3_g3_2_iso_1to1_2d1d_tnope` | `iso_mid_1792_l12_1to1_2d1d_tnope_fnone` (`399.0M`) | NorOKLS | 149.4 | 483 | **36.03%** | **36.02%** | 36.01% | **56.04%** | 33.69% | 38.36% | 47.14% | 30.21% | 30.73% | 89.27% | 144.4 | 221.6 | 59.7 | 0 |
| 4 | `gen3_r4_v21_progres` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 149.2 | 640 | **35.66%** | **35.68%** | 35.71% | **57.11%** | 33.11% | 38.21% | 47.32% | 28.70% | 30.96% | 89.98% | 181.6 | 176.3 | 57.3 | 0 |
| 5 | `gen3_g3_3_iso_1to3_2d1d_s4convup` | `iso_mid_1792_l12_1to3_2d1d_s4convup_fnone` (`398.3M`) | NorOKLS | 132.1 | 501 | **35.61%** | **35.60%** | 35.54% | **57.99%** | 32.77% | 38.44% | 47.02% | 28.01% | 31.80% | 89.59% | 150.7 | 212.3 | 52.6 | 0 |
| 6 | `gen3_r2_aug_quartet_aux` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 146.9 | 452 | **35.17%** | **35.17%** | 35.21% | **51.10%** | 34.00% | 36.35% | 42.16% | 36.63% | 26.72% | 86.58% | 134.7 | 237.7 | 58.7 | 0 |
| 7 | `gen3_g3_1_iso_3to1_2d1d_nope` | `iso_mid_1792_l12_3to1_2d1d_nope_fnone` (`400.0M`) | NorOKLS | 163.1 | 477 | **34.40%** | **34.42%** | 34.76% | **54.31%** | 32.19% | 36.62% | 45.44% | 29.05% | 28.72% | 89.51% | 143.7 | 222.7 | 62.3 | 0 |
| 8 | `gen3_g3_4_delta_g16_v15_1to1` | `delta_g16_v15_1792_1to1_2d1d` (`395.8M`) | NorOKLS | 173.3 | 705 | **32.40%** | **32.40%** | 32.38% | **53.27%** | 29.04% | 35.76% | 43.23% | 25.87% | 28.11% | 90.29% | 200.8 | 159.4 | 37.2 | 0 |
| 9 | `gen3_g3_9_delta_g16_v15_2048_1to1` | `delta_g16_v15_2048_1to1_2d1d` (`396.2M`) | NorOKLS | 123.7 | 810 | **32.12%** | **32.12%** | 31.97% | **53.58%** | 28.80% | 35.43% | 42.22% | 26.21% | 27.92% | 90.28% | 262.5 | 121.9 | 36.2 | 0 |
| 10 | `gen3_r0_wave1_base` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 131.9 | 453 | **32.07%** | **—** | 32.09% | **56.52%** | 29.56% | 34.59% | 45.13% | 19.87% | 31.22% | 90.28% | 136.7 | 234.0 | 58.7 | 0 |
| 11 | `gen3_r3_v1loss` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 128.9 | 479 | **31.97%** | **—** | 31.60% | **55.55%** | 29.56% | 34.38% | 44.85% | 20.16% | 30.90% | 90.28% | 141.4 | 226.3 | 57.3 | 0 |
| 12 | `gen3_r3_powerema_wsd_zclip_nhwc` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 115.6 | 329 | **31.62%** | **31.62%** | 31.70% | **47.38%** | 30.96% | 32.28% | 36.33% | 34.77% | 23.76% | 84.18% | 140.0 | 228.6 | 50.3 | 0 |
| 13 | `gen3_g3_7_delta_g16_v15_cumsum` | `delta_g16_v15_1792_1to1_cumsum` (`395.0M`) | NorOKLS | 168.2 | 738 | **31.43%** | **31.43%** | 31.37% | **54.33%** | 27.92% | 34.95% | 42.62% | 22.95% | 28.73% | 90.20% | 221.5 | 144.5 | 37.5 | 0 |
| 14 | `gen3_g3_6_delta_g16_v15_1to3` | `delta_g16_v15_1792_1to3_2d1d` (`394.7M`) | NorOKLS | 121.7 | 689 | **30.70%** | **30.70%** | 30.59% | **51.80%** | 27.32% | 34.07% | 40.74% | 22.49% | 28.85% | 90.28% | 226.9 | 141.0 | 36.5 | 0 |
| 15 | `gen3_g3_5_delta_g16_v15_3to1` | `delta_g16_v15_1792_3to1_2d1d` (`396.8M`) | NorOKLS | 143.3 | 631 | **30.61%** | **30.61%** | 30.65% | **51.90%** | 27.26% | 33.97% | 40.06% | 23.67% | 28.11% | 90.28% | 197.0 | 162.4 | 37.9 | 0 |
| 16 | `gen3_g3_8_delta_g8_v15_1to1` | `delta_g8_v15_1792_1to1_2d1d` (`395.8M`) | NorOKLS | 152.6 | 669 | **30.30%** | **30.28%** | 30.44% | **50.66%** | 26.94% | 33.65% | 40.06% | 22.32% | 28.51% | 90.20% | 185.3 | 172.7 | 32.4 | 0 |
| 17 | `gen3_r1_occ_vosv2` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 144.1 | 458 | **22.28%** | **22.28%** | 22.63% | **33.58%** | 23.03% | 21.52% | 22.67% | 29.65% | 14.50% | 90.28% | 137.5 | 232.7 | 58.7 | 0 |

## Phase `gen1_arch` — Dataset `v3` (16 runs, sorted by `max(Raw, EMA) J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **Max(R,E)** | **EMA J&F** | Raw J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gen1_iso_bal_1408_1to1_normuon` | `iso_bal_1408_1to1` (`394.4M`) | NorMuon | 118.3 | 358 | **25.44%** | 25.10% | **25.44%** | 23.37% | 27.50% | 35.54% | 15.77% | 25.00% | 90.28% | 104.0 | 307.8 | 67.9 | 0 |
| 2 | `gen1_iso_bal_1408_3to1_fnone_normuon` | `iso_bal_1408_3to1` (`394.3M`) | NorMuon | 114.8 | 401 | **24.93%** | 24.59% | **24.93%** | 22.60% | 27.26% | 35.51% | 15.30% | 23.98% | 90.28% | 119.3 | 268.2 | 61.5 | 0 |
| 3 | `gen1_iso_bal_1408_all_fa_normuon` | `iso_bal_1408_all_fa` (`391.7M`) | NorMuon | 119.6 | 500 | **23.85%** | 23.85% | 23.82% | 21.84% | 25.86% | 34.01% | 14.43% | 23.11% | 90.28% | 141.7 | 225.9 | 54.2 | 0 |
| 4 | `gen1_iso_ws_2048_l8_normuon` | `iso_ws_2048_l8` (`395.3M`) | NorMuon | 118.3 | 387 | **22.99%** | 22.75% | **22.99%** | 20.94% | 25.04% | 32.78% | 14.06% | 22.13% | 90.28% | 111.4 | 287.2 | 61.1 | 0 |
| 5 | `gen1_pyra_hhaa_normuon` | `pyra_hhaa` (`398.9M`) | NorMuon | 117.4 | 295 | **20.93%** | 20.39% | **20.93%** | 19.17% | 22.69% | 30.45% | 15.99% | 16.35% | 90.28% | 88.2 | 362.7 | 78.3 | 0 |
| 6 | `gen1_iso_bal_1408_relu2_normuon` | `iso_bal_1408_relu2` (`395.7M`) | NorMuon | 117.3 | 308 | **20.66%** | 20.34% | **20.66%** | 18.64% | 22.68% | 29.97% | 12.10% | 19.91% | 90.28% | 90.7 | 352.7 | 74.7 | 0 |
| 7 | `gen1_iso_bal_1408_3to1_normuon` | `iso_bal_1408_3to1` (`395.7M`) | NorMuon | 117.6 | 305 | **20.15%** | 19.84% | **20.15%** | 18.02% | 22.28% | 29.53% | 11.50% | 19.41% | 90.28% | 89.7 | 356.9 | 74.7 | 0 |
| 8 | `gen1_iso_bal_1408_7to1_normuon` | `iso_bal_1408_7to1` (`396.4M`) | NorMuon | 117.5 | 284 | **19.99%** | 19.39% | **19.99%** | 18.47% | 21.51% | 29.38% | 11.70% | 18.89% | 90.28% | 83.7 | 382.2 | 78.1 | 0 |
| 9 | `gen1_iso_nd_1024_l24_normuon` | `iso_nd_1024_l24` (`402.3M`) | NorMuon | 117.7 | 278 | **19.67%** | 19.28% | **19.67%** | 17.81% | 21.54% | 28.33% | 11.72% | 18.97% | 90.28% | 82.7 | 387.1 | 85.1 | 0 |
| 10 | `gen1_pyra_hhaa_fnone_normuon` | `pyra_hhaa` (`398.3M`) | NorMuon | 117.7 | 333 | **19.53%** | 19.53% | 19.32% | 17.46% | 21.59% | 30.47% | 11.40% | 16.71% | 90.28% | 98.6 | 324.5 | 72.8 | 0 |
| 11 | `gen1_iso_bal_1408_5to1_normuon` | `iso_bal_1408_5to1` (`396.0M`) | NorMuon | 117.9 | 298 | **18.65%** | 18.65% | **18.65%** | 17.02% | 20.27% | 27.33% | 10.65% | 17.96% | 90.28% | 86.5 | 370.0 | 76.4 | 0 |
| 12 | `gen1_pyra_12h4a_normuon` | `pyra_12h4a` (`399.7M`) | NorMuon | 117.1 | 273 | **18.62%** | 18.29% | **18.62%** | 16.57% | 20.67% | 28.21% | 11.41% | 16.23% | 90.28% | 82.0 | 390.1 | 82.3 | 0 |
| 13 | `gen1_iso_bal_1408_hhaa_normuon` | `iso_bal_1408_hhaa` (`395.7M`) | NorMuon | 117.7 | 305 | **18.35%** | 18.29% | **18.35%** | 16.66% | 20.05% | 26.87% | 10.55% | 17.63% | 90.28% | 88.4 | 361.9 | 74.7 | 0 |
| 14 | `gen1_iso_bal_1408_all_hyena_normuon` | `iso_bal_1408_all_hyena` (`397.1M`) | NorMuon | 117.6 | 265 | **17.79%** | 17.77% | **17.79%** | 16.18% | 19.40% | 27.23% | 9.40% | 16.75% | 90.28% | 78.4 | 408.1 | 81.5 | 0 |
| 15 | `gen1_stream_mem_normuon` | `stream_mem` (`398.4M`) | NorMuon | 102.6 | 151 | **15.00%** | 14.20% | **15.00%** | 13.87% | 16.14% | 22.15% | 10.56% | 12.29% | 90.28% | 52.3 | 611.7 | 74.1 | 0 |
| 16 | `gen1_hyena_eomt_normuon` | `hyena_eomt` (`400.4M`) | NorMuon | 93.2 | 227 | **14.63%** | 14.52% | **14.63%** | 13.76% | 15.50% | 11.05% | 21.42% | 11.41% | 90.28% | 85.8 | 373.0 | 76.2 | 0 |

## Phase `gen2_tune` — Dataset `v4` (41 runs, sorted by `max(Raw, EMA) J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **Max(R,E)** | **EMA J&F** | Raw J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_q6` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 90.5 | 305 | **29.02%** | 28.44% | **29.02%** | 26.64% | 30.24% | 40.42% | 17.11% | 27.80% | 90.28% | 133.1 | 240.4 | 58.6 | 0 |
| 2 | `tune_iso_mid_1792_l12_1to3_fnone_normuon_aux1p5x` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | NorMuon | 87.5 | 358 | **28.60%** | 28.60% | 28.33% | 26.61% | 30.60% | 40.25% | 18.04% | 27.52% | 90.28% | 140.7 | 227.4 | 52.9 | 0 |
| 3 | `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_caut` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 89.7 | 310 | **27.87%** | 27.84% | **27.87%** | 26.06% | 29.62% | 39.02% | 17.47% | 27.03% | 90.28% | 135.5 | 236.2 | 57.1 | 0 |
| 4 | `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_lr0p035` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 82.9 | 282 | **27.11%** | 26.88% | **27.11%** | 25.07% | 28.69% | 37.80% | 16.35% | 26.49% | 90.28% | 135.1 | 236.9 | 57.1 | 0 |
| 5 | `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_wd0015` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 83.3 | 282 | **27.08%** | 26.90% | **27.08%** | 25.26% | 28.54% | 37.20% | 16.78% | 26.72% | 90.28% | 135.1 | 236.8 | 57.1 | 0 |
| 6 | `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_caut` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Shampoo (It Cancels) | 90.3 | 314 | **26.99%** | 26.78% | **26.99%** | 25.03% | 28.54% | 38.08% | 16.47% | 25.80% | 90.28% | 135.4 | 236.3 | 57.1 | 0 |
| 7 | `tune_iso_mid_1792_l12_1to3_fnone_normuon_wd002` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | NorMuon | 88.2 | 358 | **26.97%** | 26.97% | 26.75% | 25.14% | 28.80% | 37.98% | 16.95% | 25.98% | 90.28% | 140.6 | 227.7 | 52.9 | 0 |
| 8 | `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_lr0p075` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 82.6 | 282 | **26.92%** | 26.39% | **26.92%** | 24.72% | 28.06% | 37.29% | 15.77% | 26.12% | 90.28% | 135.6 | 236.0 | 57.1 | 0 |
| 9 | `tune_iso_mid_1792_l12_1to3_fnone_normuon_lr0p005` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | NorMuon | 88.1 | 358 | **26.79%** | 26.79% | 26.62% | 25.03% | 28.54% | 38.00% | 16.69% | 25.66% | 90.28% | 140.7 | 227.5 | 52.9 | 0 |
| 10 | `tune_iso_mid_1792_l12_1to3_fnone_muon_wd002` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Muon | 88.9 | 361 | **26.02%** | 26.02% | 25.95% | 24.09% | 27.94% | 36.98% | 16.22% | 24.84% | 90.28% | 140.2 | 228.3 | 52.9 | 0 |
| 11 | `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_lr0p015` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (It Cancels) | 82.9 | 282 | **26.01%** | 25.90% | **26.01%** | 24.31% | 27.48% | 35.97% | 16.20% | 25.52% | 90.28% | 134.8 | 237.3 | 57.1 | 0 |
| 12 | `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_lr0p035` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (CANS) | 103.9 | 225 | **25.88%** | 25.40% | **25.88%** | 24.03% | 26.77% | 35.49% | 16.09% | 24.61% | 90.28% | 121.9 | 262.6 | 57.4 | 0 |
| 13 | `tune_iso_mid_1792_l12_1to3_fnone_muon_pe` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Muon | 88.6 | 360 | **25.60%** | 25.60% | 25.46% | 23.95% | 27.26% | 36.68% | 15.68% | 24.46% | 90.28% | 140.2 | 228.2 | 52.9 | 0 |
| 14 | `tune_iso_mid_1792_l12_1to3_fnone_muon_lr0p005` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Muon | 88.7 | 361 | **25.57%** | 25.57% | 25.27% | 23.90% | 27.24% | 35.95% | 15.86% | 24.91% | 90.28% | 140.4 | 228.0 | 52.9 | 0 |
| 15 | `tune_iso_mid_1792_l12_1to3_fnone_normuon_lr0p012` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | NorMuon | 88.1 | 358 | **25.53%** | 25.53% | 25.31% | 23.69% | 27.37% | 36.30% | 15.94% | 24.35% | 90.28% | 140.6 | 227.6 | 52.9 | 0 |
| 16 | `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_wd0015` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (CANS) | 81.4 | 225 | **25.07%** | 24.60% | **25.07%** | 23.22% | 25.99% | 34.22% | 15.48% | 24.11% | 90.28% | 121.7 | 263.0 | 57.4 | 0 |
| 17 | `tune_iso_mid_1792_l12_1to3_fnone_normuon_caut` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | NorMuon | 87.9 | 363 | **25.00%** | 25.00% | 24.92% | 23.12% | 26.89% | 35.46% | 15.22% | 24.33% | 90.28% | 142.5 | 224.5 | 52.9 | 0 |
| 18 | `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_lr0p075` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (CANS) | 80.0 | 225 | **24.70%** | 24.39% | **24.70%** | 23.01% | 25.77% | 34.61% | 14.64% | 23.92% | 90.28% | 122.2 | 261.8 | 57.4 | 0 |
| 19 | `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_lr0p015` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (CANS) | 120.3 | 225 | **24.15%** | 23.84% | **24.15%** | 22.41% | 25.28% | 33.36% | 14.73% | 23.45% | 90.28% | 121.3 | 263.7 | 57.4 | 0 |
| 20 | `tune_iso_mid_1792_l12_1to3_fnone_adamw_wd010` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | AdamW | 88.9 | 369 | **23.56%** | 23.51% | **23.56%** | 21.98% | 25.04% | 33.46% | 13.85% | 23.21% | 90.28% | 143.3 | 223.3 | 52.6 | 0 |
| 21 | `tune_iso_mid_1792_l12_1to3_fnone_adamw_b2_098` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | AdamW | 89.1 | 369 | **23.30%** | 23.28% | **23.30%** | 21.73% | 24.82% | 33.02% | 14.16% | 22.65% | 90.28% | 142.9 | 224.0 | 52.6 | 0 |
| 22 | `tune_iso_mid_1792_l12_1to3_fnone_adamw_lr0p0004` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | AdamW | 88.6 | 369 | **23.23%** | 23.10% | **23.23%** | 21.49% | 24.70% | 32.64% | 14.01% | 22.64% | 90.28% | 143.4 | 223.2 | 52.6 | 0 |
| 23 | `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_kl3e2` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | K-FAC (It Cancels) | 89.0 | 318 | **22.88%** | 22.65% | **22.88%** | 20.89% | 24.40% | 32.24% | 13.40% | 22.31% | 90.28% | 136.4 | 234.7 | 55.4 | 0 |
| 24 | `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_lr0p0005` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | K-FAC (It Cancels) | 87.4 | 312 | **22.08%** | 22.06% | **22.08%** | 20.25% | 23.86% | 30.89% | 13.12% | 22.16% | 90.28% | 136.2 | 234.9 | 55.4 | 0 |
| 25 | `tune_iso_mid_1792_l12_1to3_fnone_normuon_lr0p025` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | NorMuon | 87.8 | 358 | **21.70%** | 21.46% | **21.70%** | 19.64% | 23.28% | 31.12% | 12.65% | 20.60% | 90.28% | 140.9 | 227.1 | 52.9 | 0 |
| 26 | `tune_iso_mid_1792_l12_1to3_fnone_muon_caut` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Muon | 88.3 | 364 | **21.55%** | 21.42% | **21.55%** | 19.45% | 23.40% | 30.84% | 12.65% | 20.78% | 90.28% | 142.4 | 224.7 | 52.9 | 0 |
| 27 | `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_reld001` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | K-FAC (It Cancels) | 88.8 | 318 | **21.43%** | 21.43% | 21.39% | 19.76% | 23.10% | 29.94% | 12.84% | 21.51% | 90.28% | 136.6 | 234.3 | 55.4 | 0 |
| 28 | `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_sr8` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | K-FAC (It Cancels) | 83.1 | 291 | **20.83%** | 20.63% | **20.83%** | 19.39% | 21.87% | 29.10% | 12.29% | 20.50% | 90.28% | 135.8 | 235.7 | 55.4 | 0 |
| 29 | `tune_iso_mid_1792_l12_1to3_fnone_adamw_wd002` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | AdamW | 88.8 | 369 | **20.18%** | 19.91% | **20.18%** | 18.14% | 21.67% | 29.46% | 11.07% | 19.19% | 90.28% | 143.4 | 223.1 | 52.6 | 0 |
| 30 | `tune_iso_mid_1792_l12_1to3_fnone_muon_lr0p012` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Muon | 89.0 | 361 | **20.14%** | 20.12% | **20.14%** | 18.37% | 21.86% | 29.19% | 12.15% | 19.01% | 90.28% | 139.7 | 229.0 | 52.9 | 0 |
| 31 | `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_lr0p004` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | K-FAC (It Cancels) | 87.6 | 312 | **19.75%** | 19.31% | **19.75%** | 18.16% | 20.46% | 27.93% | 10.76% | 19.24% | 90.28% | 136.4 | 234.6 | 55.4 | 0 |
| 32 | `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_lr0p0015` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | K-FAC (It Cancels) | 87.3 | 312 | **19.74%** | 19.74% | 19.59% | 18.25% | 21.24% | 28.05% | 11.70% | 19.49% | 90.28% | 136.7 | 234.2 | 55.4 | 0 |
| 33 | `tune_iso_mid_1792_l12_1to3_fnone_adamw_lr0p0016` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | AdamW | 88.3 | 369 | **18.90%** | 18.66% | **18.90%** | 16.67% | 20.65% | 27.83% | 10.64% | 17.51% | 90.28% | 144.4 | 221.6 | 52.6 | 0 |
| 34 | `tune_iso_mid_1792_l12_1to3_fnone_adamw_lr0p0008` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | AdamW | 88.4 | 369 | **17.85%** | 17.76% | **17.85%** | 15.57% | 19.94% | 26.94% | 10.30% | 16.03% | 90.28% | 144.0 | 222.3 | 52.6 | 0 |
| 35 | `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_caut` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | OKLS (CANS) | 73.3 | 109 | **17.58%** | 17.11% | **17.58%** | 17.56% | 16.66% | 24.71% | 13.13% | 13.49% | 90.28% | 122.2 | 261.8 | 57.4 | 0 |
| 36 | `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_aux1p5x` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Shampoo (It Cancels) | 42.4 | 110 | **17.36%** | 16.96% | **17.36%** | 17.69% | 16.24% | 24.83% | 12.76% | 13.30% | 90.28% | 133.3 | 240.0 | 57.1 | 0 |
| 37 | `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_wd002` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Shampoo (It Cancels) | 42.0 | 110 | **17.24%** | 16.81% | **17.24%** | 17.65% | 15.97% | 24.09% | 13.46% | 12.87% | 90.28% | 133.0 | 240.5 | 57.1 | 0 |
| 38 | `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_lr0p0003` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Shampoo (It Cancels) | 61.5 | 110 | **16.91%** | 16.91% | 16.82% | 17.48% | 16.33% | 24.43% | 12.32% | 13.98% | 90.28% | 133.4 | 239.9 | 57.1 | 0 |
| 39 | `tune_iso_mid_1792_l12_1to3_fnone_muon_lr0p025` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Muon | 89.6 | 361 | **16.74%** | 16.50% | **16.74%** | 14.92% | 18.08% | 25.56% | 9.61% | 14.34% | 90.28% | 138.9 | 230.5 | 52.9 | 0 |
| 40 | `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_lr0p0007` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Shampoo (It Cancels) | 42.4 | 110 | **16.48%** | 14.38% | **16.48%** | 13.47% | 15.29% | 17.95% | 14.97% | 10.23% | 90.28% | 134.1 | 238.6 | 57.1 | 0 |
| 41 | `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_lr0p0015` | `iso_mid_1792_l12_1to3_fnone` (`397.7M`) | Shampoo (It Cancels) | 42.2 | 110 | **11.03%** | 11.03% | 10.92% | 10.51% | 11.54% | 4.80% | 20.53% | 7.74% | 90.28% | 134.4 | 238.2 | 57.1 | 0 |

## Phase `bench_shapes` — Dataset `v1` (48 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | Raw J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `bench_iso_bal_1408_all_fa_bs16_c0` | `iso_bal_1408_all_fa` (`391.7M`) | NorMuon | 84.6 | 25 | **—** | — | — | — | — | — | — | — | 154.3 | 829.7 | 179.7 | 0 |
| 2 | `bench_iso_bal_1408_all_fa_bs12_c0` | `iso_bal_1408_all_fa` (`391.7M`) | NorMuon | 65.4 | 25 | **—** | — | — | — | — | — | — | — | 152.7 | 628.5 | 137.4 | 0 |
| 3 | `bench_iso_bal_1408_all_fa_bs8_c1` | `iso_bal_1408_all_fa` (`391.7M`) | NorMuon | 48.9 | 25 | **—** | — | — | — | — | — | — | — | 151.2 | 423.4 | 95.1 | 0 |
| 4 | `bench_iso_bal_1408_all_fa_bs8_c0` | `iso_bal_1408_all_fa` (`391.7M`) | NorMuon | 44.1 | 25 | **—** | — | — | — | — | — | — | — | 151.0 | 423.9 | 95.1 | 0 |
| 5 | `bench_iso_bal_1408_all_fa_bs4_c0` | `iso_bal_1408_all_fa` (`391.7M`) | NorMuon | 24.3 | 25 | **—** | — | — | — | — | — | — | — | 144.0 | 222.1 | 52.7 | 0 |
| 6 | `bench_iso_bal_1408_3to1_bs8_c0_fnone` | `iso_bal_1408_3to1` (`394.3M`) | NorMuon | 56.1 | 25 | **—** | — | — | — | — | — | — | — | 100.5 | 637.0 | 105.4 | 0 |
| 7 | `bench_pyra_hhaa_bs12_c0_fnone` | `pyra_hhaa` (`398.3M`) | NorMuon | 86.3 | 25 | **—** | — | — | — | — | — | — | — | 94.1 | 1020.7 | 182.0 | 0 |
| 8 | `bench_iso_ws_2048_l8_bs8_c1` | `iso_ws_2048_l8` (`395.3M`) | NorMuon | 62.3 | 25 | **—** | — | — | — | — | — | — | — | 91.5 | 699.8 | 108.2 | 0 |
| 9 | `bench_iso_ws_2048_l8_bs16_c0` | `iso_ws_2048_l8` (`395.3M`) | NorMuon | 105.5 | 25 | **—** | — | — | — | — | — | — | — | 90.7 | 1411.8 | 207.3 | 0 |
| 10 | `bench_iso_ws_2048_l8_bs12_c0` | `iso_ws_2048_l8` (`395.3M`) | NorMuon | 80.7 | 25 | **—** | — | — | — | — | — | — | — | 90.4 | 1062.1 | 158.1 | 0 |
| 11 | `bench_iso_ws_2048_l8_bs8_c0` | `iso_ws_2048_l8` (`395.3M`) | NorMuon | 55.6 | 25 | **—** | — | — | — | — | — | — | — | 90.2 | 709.2 | 108.9 | 0 |
| 12 | `bench_iso_ws_2048_l8_bs4_c0` | `iso_ws_2048_l8` (`395.3M`) | NorMuon | 30.3 | 25 | **—** | — | — | — | — | — | — | — | 87.4 | 366.0 | 59.7 | 0 |
| 13 | `bench_iso_bal_1408_1to1_bs8_c0` | `iso_bal_1408_1to1` (`394.4M`) | NorMuon | 60.1 | 25 | **—** | — | — | — | — | — | — | — | 87.0 | 735.7 | 122.3 | 0 |
| 14 | `bench_iso_bal_1408_1to1_bs4_c0` | `iso_bal_1408_1to1` (`394.4M`) | NorMuon | 31.7 | 25 | **—** | — | — | — | — | — | — | — | 84.6 | 378.5 | 66.4 | 0 |
| 15 | `bench_pyra_hhaa_bs12_c1` | `pyra_hhaa` (`398.9M`) | NorMuon | 114.3 | 25 | **—** | — | — | — | — | — | — | — | 82.8 | 1159.3 | 196.8 | 0 |
| 16 | `bench_pyra_hhaa_bs12_c0` | `pyra_hhaa` (`398.9M`) | NorMuon | 99.0 | 25 | **—** | — | — | — | — | — | — | — | 81.3 | 1180.5 | 201.5 | 0 |
| 17 | `bench_pyra_hhaa_bs8_c0` | `pyra_hhaa` (`398.9M`) | NorMuon | 80.5 | 25 | **—** | — | — | — | — | — | — | — | 78.8 | 812.0 | 139.1 | 0 |
| 18 | `bench_stream_mem_bs16_c0` | `stream_mem` (`398.4M`) | NorMuon | 131.1 | 25 | **—** | — | — | — | — | — | — | — | 73.5 | 1740.9 | 258.4 | 0 |
| 19 | `bench_pyra_12h4a_bs12_c0` | `pyra_12h4a` (`399.7M`) | NorMuon | 103.4 | 25 | **—** | — | — | — | — | — | — | — | 73.3 | 1309.8 | 213.7 | 0 |
| 20 | `bench_hyena_eomt_bs12_c0` | `hyena_eomt` (`400.4M`) | NorMuon | 103.6 | 25 | **—** | — | — | — | — | — | — | — | 72.6 | 1322.5 | 203.1 | 0 |
| 21 | `bench_stream_mem_bs12_c0` | `stream_mem` (`398.4M`) | NorMuon | 97.0 | 25 | **—** | — | — | — | — | — | — | — | 72.3 | 1327.0 | 196.5 | 0 |
| 22 | `bench_iso_bal_1408_3to1_bs8_c1` | `iso_bal_1408_3to1` (`395.7M`) | NorMuon | 74.6 | 25 | **—** | — | — | — | — | — | — | — | 72.3 | 884.8 | 134.6 | 0 |
| 23 | `bench_pyra_hhaa_bs4_c0` | `pyra_hhaa` (`398.9M`) | NorMuon | 76.1 | 25 | **—** | — | — | — | — | — | — | — | 72.0 | 444.3 | 76.8 | 0 |
| 24 | `bench_iso_bal_1408_3to1_bs16_c0` | `iso_bal_1408_3to1` (`395.7M`) | NorMuon | 131.3 | 25 | **—** | — | — | — | — | — | — | — | 72.0 | 1778.4 | 261.5 | 0 |
| 25 | `bench_hyena_eomt_bs8_c0` | `hyena_eomt` (`400.4M`) | NorMuon | 69.5 | 25 | **—** | — | — | — | — | — | — | — | 71.9 | 890.5 | 138.9 | 0 |
| 26 | `bench_iso_bal_1408_3to1_bs12_c0` | `iso_bal_1408_3to1` (`395.7M`) | NorMuon | 99.4 | 25 | **—** | — | — | — | — | — | — | — | 71.6 | 1341.5 | 198.7 | 0 |
| 27 | `bench_iso_bal_1408_relu2_bs8_c0` | `iso_bal_1408_relu2` (`395.7M`) | NorMuon | 68.9 | 25 | **—** | — | — | — | — | — | — | — | 71.5 | 895.6 | 136.0 | 0 |
| 28 | `bench_pyra_12h4a_bs8_c0` | `pyra_12h4a` (`399.7M`) | NorMuon | 74.0 | 25 | **—** | — | — | — | — | — | — | — | 71.1 | 900.6 | 147.3 | 0 |
| 29 | `bench_iso_bal_1408_3to1_bs8_c0` | `iso_bal_1408_3to1` (`395.7M`) | NorMuon | 66.5 | 25 | **—** | — | — | — | — | — | — | — | 71.0 | 902.0 | 136.0 | 0 |
| 30 | `bench_iso_bal_1408_hhaa_bs8_c0` | `iso_bal_1408_hhaa` (`395.7M`) | NorMuon | 67.4 | 25 | **—** | — | — | — | — | — | — | — | 70.6 | 906.3 | 136.0 | 0 |
| 31 | `bench_iso_bal_1408_relu2_bs4_c0` | `iso_bal_1408_relu2` (`395.7M`) | NorMuon | 37.0 | 25 | **—** | — | — | — | — | — | — | — | 68.8 | 465.1 | 73.2 | 0 |
| 32 | `bench_iso_bal_1408_3to1_bs4_c0` | `iso_bal_1408_3to1` (`395.7M`) | NorMuon | 35.9 | 25 | **—** | — | — | — | — | — | — | — | 68.4 | 468.1 | 73.2 | 0 |
| 33 | `bench_iso_bal_1408_5to1_bs8_c0` | `iso_bal_1408_5to1` (`396.0M`) | NorMuon | 68.7 | 25 | **—** | — | — | — | — | — | — | — | 68.1 | 940.5 | 139.4 | 0 |
| 34 | `bench_iso_bal_1408_hhaa_bs4_c0` | `iso_bal_1408_hhaa` (`395.7M`) | NorMuon | 35.8 | 25 | **—** | — | — | — | — | — | — | — | 67.8 | 472.2 | 73.2 | 0 |
| 35 | `bench_iso_nd_1024_l24_bs12_c0` | `iso_nd_1024_l24` (`402.3M`) | NorMuon | 111.4 | 25 | **—** | — | — | — | — | — | — | — | 66.3 | 1447.4 | 229.6 | 0 |
| 36 | `bench_iso_nd_1024_l24_bs8_c0` | `iso_nd_1024_l24` (`402.3M`) | NorMuon | 75.3 | 25 | **—** | — | — | — | — | — | — | — | 66.2 | 966.6 | 156.6 | 0 |
| 37 | `bench_stream_mem_bs8_c0` | `stream_mem` (`398.4M`) | NorMuon | 67.6 | 25 | **—** | — | — | — | — | — | — | — | 66.2 | 967.3 | 134.5 | 0 |
| 38 | `bench_iso_bal_1408_5to1_bs4_c0` | `iso_bal_1408_5to1` (`396.0M`) | NorMuon | 36.9 | 25 | **—** | — | — | — | — | — | — | — | 65.4 | 489.4 | 74.9 | 0 |
| 39 | `bench_iso_bal_1408_7to1_bs8_c0` | `iso_bal_1408_7to1` (`396.4M`) | NorMuon | 71.0 | 25 | **—** | — | — | — | — | — | — | — | 65.2 | 981.8 | 142.8 | 0 |
| 40 | `bench_hyena_eomt_bs8_c1` | `hyena_eomt` (`400.4M`) | NorMuon | 82.3 | 25 | **—** | — | — | — | — | — | — | — | 64.9 | 986.7 | 137.7 | 0 |
| 41 | `bench_iso_nd_1024_l24_bs4_c0` | `iso_nd_1024_l24` (`402.3M`) | NorMuon | 41.1 | 25 | **—** | — | — | — | — | — | — | — | 62.9 | 508.9 | 83.6 | 0 |
| 42 | `bench_iso_bal_1408_7to1_bs4_c0` | `iso_bal_1408_7to1` (`396.4M`) | NorMuon | 38.2 | 25 | **—** | — | — | — | — | — | — | — | 62.5 | 511.8 | 76.6 | 0 |
| 43 | `bench_iso_bal_1408_all_hyena_bs12_c0` | `iso_bal_1408_all_hyena` (`397.1M`) | NorMuon | 111.9 | 25 | **—** | — | — | — | — | — | — | — | 60.9 | 1575.9 | 219.2 | 0 |
| 44 | `bench_iso_bal_1408_all_hyena_bs8_c0` | `iso_bal_1408_all_hyena` (`397.1M`) | NorMuon | 74.7 | 25 | **—** | — | — | — | — | — | — | — | 60.2 | 1063.9 | 149.6 | 0 |
| 45 | `bench_iso_bal_1408_all_hyena_bs4_c0` | `iso_bal_1408_all_hyena` (`397.1M`) | NorMuon | 40.9 | 25 | **—** | — | — | — | — | — | — | — | 57.5 | 556.8 | 80.1 | 0 |
| 46 | `bench_hyena_eomt_bs4_c0` | `hyena_eomt` (`400.4M`) | NorMuon | 42.7 | 25 | **—** | — | — | — | — | — | — | — | 56.8 | 563.1 | 74.8 | 0 |
| 47 | `bench_pyra_hhaa_bs16_c0` | `pyra_hhaa` (`398.9M`) | NorMuon | 143.6 | 25 | **—** | — | — | — | — | — | — | — | 55.8 | 2293.2 | 263.9 | 0 |
| 48 | `bench_stream_mem_bs4_c0` | `stream_mem` (`398.4M`) | NorMuon | 45.0 | 25 | **—** | — | — | — | — | — | — | — | 48.0 | 666.1 | 72.6 | 0 |

## Phase `custom` — Dataset `v4` (38 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gen6c_2_gdn2_v2_hybv3_aol_mars` | `corrgdn2_v2_2048_l8` (`396.6M`) | HybOpt v3 | 571.5 | 2,779 | **52.76%** | **53.06%** | 53.12% | **76.03%** | 49.28% | 56.24% | 66.37% | 45.12% | 46.80% | 89.64% | 167.6 | 191.0 | 55.0 | 0 |
| 2 | `gen6c_8_corrgdn2_v3_mfbank_only` | `corrgdn2_v3_2048_l8` (`396.9M`) | HybOpt v3 | 566.3 | 2,615 | **52.72%** | **53.40%** | 51.85% | **75.16%** | 49.34% | 56.10% | 66.13% | 44.54% | 47.48% | 89.83% | 159.1 | 201.1 | 55.1 | 0 |
| 3 | `gen6c_1_gdn2_v2_hybv2` | `corrgdn2_v2_2048_l8` (`396.6M`) | HybOpt v2 | 574.2 | 2,779 | **52.46%** | **53.03%** | 52.18% | **75.22%** | 48.96% | 55.97% | 65.31% | 44.60% | 47.48% | 89.88% | 166.7 | 192.0 | 55.0 | 0 |
| 4 | `gen5c_1_v2_2048_nos8_hybv2` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | HybOpt v2 | 615.5 | 2,813 | **52.41%** | **52.80%** | 52.03% | **75.46%** | 48.83% | 55.99% | 66.52% | 43.77% | 46.95% | 90.47% | 164.7 | 194.3 | 56.0 | 0 |
| 5 | `gen5c_7_v1_1792_r5ss_bestopt` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | HybOpt v2 | 632.4 | 2,775 | **52.32%** | **52.52%** | 52.11% | **76.52%** | 48.70% | 55.94% | 66.34% | 43.38% | 47.24% | 90.56% | 158.9 | 201.4 | 57.9 | 1 |
| 6 | `gen6c_3_gdn2_v2_hybv3_spec` | `corrgdn2_v2_2048_l8` (`396.6M`) | HybOpt v3 | 555.0 | 2,738 | **52.30%** | **52.55%** | 51.56% | **76.04%** | 48.82% | 55.78% | 65.39% | 44.71% | 46.81% | 89.21% | 170.0 | 188.2 | 55.0 | 0 |
| 7 | `gen6c_5_corr4d_v2_nos8_hybv2_ctrl` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | HybOpt v2 | 561.1 | 2,694 | **52.08%** | **52.76%** | 51.53% | **75.55%** | 48.61% | 55.55% | 66.11% | 44.53% | 45.60% | 89.62% | 165.4 | 193.5 | 55.3 | 0 |
| 8 | `gen6c_6_corrgdn2_v3_nopr` | `corrgdn2_v3_2048_l8` (`400.1M`) | HybOpt v3 | 554.2 | 2,509 | **52.03%** | **52.69%** | 51.48% | **74.85%** | 48.57% | 55.50% | 65.79% | 43.22% | 47.09% | 89.74% | 156.0 | 205.1 | 56.1 | 0 |
| 9 | `gen5c_9_g3_0_r5ss_bestopt` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | HybOpt v2 | 623.7 | 3,230 | **51.92%** | **52.39%** | 51.79% | **75.00%** | 48.41% | 55.42% | 67.37% | 42.01% | 46.37% | 90.94% | 184.2 | 173.7 | 53.3 | 1 |
| 10 | `gen5c_2_v2_2048_nos8_nv25` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | NorMuon v2.5 | 609.7 | 2,852 | **51.74%** | **52.11%** | 51.57% | **75.15%** | 48.17% | 55.31% | 65.52% | 43.11% | 46.59% | 90.42% | 163.2 | 196.0 | 55.0 | 0 |
| 11 | `gen6c_7_corr4d_v3_nopr` | `corr4d_v3_2048_l8_1to3` (`399.9M`) | HybOpt v3 | 545.2 | 2,468 | **51.71%** | **52.45%** | 51.69% | **76.04%** | 48.23% | 55.18% | 66.41% | 43.49% | 45.22% | 89.62% | 155.7 | 205.6 | 56.5 | 0 |
| 12 | `gen5c_5_v2_2048_s8on_hybv2` | `corr4d_v2_2048_l8_1to3` (`396.5M`) | HybOpt v2 | 622.6 | 2,718 | **51.70%** | **52.09%** | 51.37% | **75.60%** | 48.17% | 55.24% | 65.05% | 43.63% | 46.43% | 90.20% | 158.1 | 202.5 | 56.6 | 1 |
| 13 | `gen6c_4_gdn2_v2_normuon_v3` | `corrgdn2_v2_2048_l8` (`396.6M`) | NorMuon v3 (AOL) | 568.7 | 2,844 | **51.46%** | **51.99%** | 51.30% | **75.52%** | 47.92% | 54.99% | 64.75% | 43.54% | 46.08% | 89.32% | 170.2 | 188.0 | 54.0 | 0 |
| 14 | `gen4c_1_corr4d_1to3_normuon_v25` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | NorMuon v2.5 | 608.5 | 2,885 | **51.23%** | **51.54%** | 51.16% | **75.70%** | 47.60% | 54.86% | 65.33% | 40.31% | 48.07% | 90.38% | 161.4 | 198.3 | 57.2 | 2 |
| 15 | `gen4c_5_corr4d_1to3_nv25_dp05` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | NorMuon v2.5 | 596.4 | 2,829 | **51.08%** | **51.24%** | 50.78% | **75.52%** | 47.58% | 54.58% | 65.69% | 40.49% | 47.07% | 90.39% | 158.2 | 202.3 | 57.2 | 2 |
| 16 | `gen5c_6_v2_1792_nos8_bestopt` | `corr4d_v2_1792_l12_1to3` (`395.1M`) | HybOpt v2 | 605.5 | 2,463 | **51.08%** | **51.49%** | 50.72% | **76.72%** | 47.46% | 54.70% | 65.88% | 41.24% | 46.11% | 90.35% | 145.6 | 219.8 | 62.4 | 0 |
| 17 | `gen4c_2_corr4d_1to3_hyb_v2` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | HybOpt v2 | 606.2 | 2,877 | **50.88%** | **51.04%** | 51.06% | **77.05%** | 47.47% | 54.29% | 67.43% | 38.84% | 46.38% | 90.16% | 160.0 | 200.0 | 58.4 | 1 |
| 18 | `gen4c_7_g3_0_r4star_bestopt` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorMuon v2.5 | 596.0 | 3,353 | **50.57%** | **51.01%** | 50.73% | **73.78%** | 47.29% | 53.86% | 67.07% | 39.21% | 45.44% | 90.36% | 186.0 | 172.0 | 52.1 | 2 |
| 19 | `gen5c_8_corrdelta_v3_nos8_bestopt` | `corrdelta_v3_2048_l8_1to3` (`399.0M`) | HybOpt v2 | 666.2 | 2,769 | **50.34%** | **50.38%** | 50.30% | **74.22%** | 46.61% | 54.08% | 64.51% | 40.16% | 46.36% | 90.24% | 149.8 | 213.6 | 43.4 | 0 |
| 20 | `gen6c_9_corrdelta_v4_anchored` | `corrdelta_v4_2048_l8_1to3` (`399.0M`) | HybOpt v3 | 522.1 | 2,391 | **50.31%** | **50.86%** | 50.47% | **73.97%** | 46.75% | 53.87% | 63.58% | 42.13% | 45.21% | 89.59% | 156.0 | 205.1 | 43.1 | 0 |
| 21 | `gen4c_6_corr4d_1to1_bestopt` | `corr4d_1792_l12_1to1_2d1d` (`394.5M`) | NorMuon v2.5 | 602.4 | 2,781 | **50.11%** | **50.33%** | 50.08% | **75.71%** | 46.59% | 53.64% | 65.40% | 39.34% | 45.60% | 90.35% | 153.5 | 208.4 | 60.6 | 1 |
| 22 | `gen5c_3_v2_2048_nos8_normuon_ctrl` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | NorMuon | 608.6 | 2,872 | **49.76%** | **50.02%** | 49.44% | **74.05%** | 46.28% | 53.24% | 63.18% | 41.37% | 44.74% | 90.45% | 165.3 | 193.6 | 54.9 | 0 |
| 23 | `gen4c_3_corr4d_1to3_normuon_ctrl` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | NorMuon | 598.9 | 2,891 | **49.40%** | **49.84%** | 49.39% | **74.11%** | 45.93% | 52.88% | 65.21% | 37.44% | 45.55% | 90.28% | 160.9 | 198.8 | 57.2 | 1 |
| 24 | `gen3c_6_g3_0_normuon` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorMuon | 603.8 | 2,655 | **48.58%** | **48.63%** | 48.33% | **70.58%** | 45.25% | 51.91% | 63.35% | 39.64% | 42.76% | 90.06% | 154.7 | 206.8 | 52.1 | 0 |
| 25 | `gen3c_3_g3_0_normuon_v2` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorMuon v2 | 566.5 | 2,658 | **48.34%** | **48.35%** | 48.42% | **71.24%** | 45.15% | 51.54% | 63.34% | 39.03% | 42.66% | 90.11% | 155.1 | 206.3 | 52.1 | 0 |
| 26 | `gen3c_8_g3_2_normuon` | `iso_mid_1792_l12_1to1_2d1d_tnope_fnone` (`399.0M`) | NorMuon | 549.4 | 2,516 | **48.07%** | **48.11%** | 47.78% | **70.38%** | 44.81% | 51.34% | 63.28% | 39.62% | 41.32% | 90.17% | 148.8 | 215.1 | 55.3 | 0 |
| 27 | `gen3c_1_g3_0_hyb_norokls_normuon` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | Hyb NorOKLS+NorMuon | 616.3 | 2,639 | **48.04%** | **48.10%** | 47.54% | **69.96%** | 44.79% | 51.29% | 63.21% | 38.11% | 42.79% | 90.00% | 153.0 | 209.2 | 53.7 | 0 |
| 28 | `gen4c_8_hymba_2048_l8_bestopt` | `hymba_ws_2048_l8_cla2_tnope` (`393.3M`) | NorMuon v2.5 | 599.9 | 2,846 | **47.56%** | **47.60%** | 47.44% | **73.68%** | 43.89% | 51.22% | 62.73% | 36.70% | 43.24% | 90.08% | 159.4 | 200.8 | 56.0 | 0 |
| 29 | `gen3c_9_g3_3_normuon` | `iso_mid_1792_l12_1to3_2d1d_s4convup_fnone` (`398.3M`) | NorMuon | 549.7 | 2,628 | **47.00%** | **47.06%** | 47.11% | **71.07%** | 43.54% | 50.45% | 61.56% | 36.95% | 42.48% | 90.11% | 155.0 | 206.4 | 48.2 | 0 |
| 30 | `gen3c_2_g3_0_nor_okls` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorOKLS | 585.1 | 2,614 | **46.82%** | **46.89%** | 46.83% | **70.32%** | 43.68% | 49.96% | 61.90% | 36.89% | 41.66% | 90.20% | 152.5 | 209.8 | 56.6 | 0 |
| 31 | `gen4c_4_corr4d_1to3_adamw_ctrl` | `corr4d_1792_l12_1to3_2d1d` (`394.2M`) | AdamW | 596.9 | 2,930 | **46.40%** | **46.62%** | 46.42% | **70.09%** | 43.16% | 49.63% | 59.81% | 38.43% | 40.95% | 90.21% | 163.2 | 196.0 | 56.9 | 0 |
| 32 | `gen3c_5_g3_0_okls_fast` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | OKLS (It Cancels) | 590.0 | 2,580 | **45.70%** | **45.72%** | 46.10% | **69.58%** | 42.52% | 48.87% | 59.18% | 37.60% | 40.30% | 90.23% | 149.1 | 214.7 | 57.9 | 0 |
| 33 | `gen6c_10_gdn2_v2_adamw_ctrl` | `corrgdn2_v2_2048_l8` (`396.6M`) | AdamW | 529.6 | 2,721 | **45.27%** | **45.54%** | 45.33% | **68.67%** | 42.30% | 48.23% | 57.43% | 38.95% | 39.42% | 89.10% | 172.1 | 186.0 | 53.6 | 0 |
| 34 | `gen5c_4_v2_2048_nos8_adamw_ctrl` | `corr4d_v2_2048_l8_1to3` (`396.4M`) | AdamW | 589.5 | 2,876 | **44.96%** | **45.18%** | 44.92% | **68.84%** | 41.92% | 48.01% | 57.06% | 38.49% | 39.34% | 90.13% | 167.8 | 190.7 | 54.6 | 0 |
| 35 | `gen3c_7_g3_0_adamw` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | AdamW | 557.2 | 2,691 | **44.76%** | **44.83%** | 44.44% | **68.54%** | 41.84% | 47.68% | 59.07% | 35.49% | 39.72% | 90.17% | 156.8 | 204.0 | 51.8 | 0 |
| 36 | `gen4c_9_delta_v2_2048_l8_bestopt` | `delta_v2_g16_2048_l8_1to3` (`397.3M`) | NorMuon v2.5 | 629.9 | 3,689 | **43.16%** | **43.20%** | 43.09% | **69.93%** | 39.58% | 46.74% | 56.18% | 32.70% | 40.60% | 89.27% | 200.4 | 159.7 | 38.8 | 0 |
| 37 | `gen3c_10_g3_9_normuon` | `delta_g16_v15_2048_1to1_2d1d` (`396.2M`) | NorMuon | 579.7 | 4,723 | **42.02%** | **42.04%** | 42.07% | **70.36%** | 38.47% | 45.57% | 56.44% | 30.64% | 38.98% | 89.96% | 272.6 | 117.4 | 26.4 | 1 |
| 38 | `gen3c_4_g3_0_nor_sqrt_kfac` | `iso_mid_1792_l12_1to3_2d1d_fnone` (`397.9M`) | NorSqrtKFAC | 591.7 | 2,613 | **36.11%** | **36.12%** | 33.69% | **55.58%** | 33.50% | 38.71% | 47.09% | 30.72% | 30.51% | 90.13% | 150.3 | 213.0 | 57.0 | 84 |

## Phase `gen6` — Dataset `v4` (2 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `g6e_full_1_v4_gen6c2_ctrl` | `corrgdn2_v2_2048_l8` (`396.6M`) | HybOpt v3 | 654.2 | 3,951 | **54.54%** | **55.41%** | 54.31% | **76.86%** | 50.96% | 58.12% | 68.88% | 45.58% | 49.18% | 89.93% | 204.5 | 156.5 | 41.5 | 1 |
| 2 | `g6e_0_s4_s7_parity` | `corrgdn2_v2_2048_l8` (`396.6M`) | HybOpt v3 | 160.9 | 772 | **45.48%** | **45.97%** | 45.16% | **69.57%** | 42.24% | 48.73% | 57.33% | 39.79% | 39.34% | 89.28% | 193.5 | 165.4 | 41.4 | 0 |

## Phase `gen6` — Dataset `v6_natocc` (9 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `g6e_full_2_flagship_2tap_v6` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 682.3 | 4,207 | **55.10%** | **55.67%** | 54.82% | **77.26%** | 51.63% | 58.57% | 67.97% | 48.89% | 48.44% | 89.13% | 207.1 | 154.5 | 40.1 | 1 |
| 2 | `g6e_8_3to1_mfbank_prog3` | `corrgdn2_3to1_mfbank_gn_2048_l8` (`397.1M`) | HybOpt v3 | 220.7 | 772 | **46.25%** | **46.45%** | 45.48% | **67.99%** | 43.11% | 49.40% | 57.28% | 41.72% | 39.76% | 87.92% | 137.1 | 233.4 | 41.5 | 0 |
| 3 | `g6e_4_3to1_asym_gn` | `corrgdn2_3to1_asym_gn_2048_l8` (`396.8M`) | HybOpt v3 | 167.8 | 744 | **46.00%** | **46.26%** | 45.88% | **69.50%** | 42.82% | 49.18% | 56.85% | 41.39% | 39.76% | 87.33% | 172.6 | 185.4 | 41.1 | 0 |
| 4 | `g6e_5_m3_3to1_v2` | `corrgdn2_m3_3to1_v2_2048_l8` (`397.3M`) | HybOpt v3 | 163.0 | 661 | **45.78%** | **45.92%** | 45.84% | **68.61%** | 42.89% | 48.68% | 57.28% | 43.06% | 37.01% | 87.65% | 157.1 | 203.6 | 41.5 | 0 |
| 5 | `g6e_1_v6_natocc_balanced` | `corrgdn2_v2_2048_l8` (`396.6M`) | HybOpt v3 | 165.5 | 700 | **45.76%** | **45.98%** | 45.30% | **68.73%** | 42.74% | 48.78% | 56.36% | 41.89% | 39.03% | 87.11% | 163.2 | 196.1 | 41.4 | 0 |
| 6 | `g6e_2_r10_safe_opt_stack` | `corrgdn2_v2_2048_l8` (`396.6M`) | HybOpt v3 | 166.9 | 694 | **45.39%** | **45.76%** | 45.21% | **68.91%** | 42.35% | 48.43% | 55.96% | 41.37% | 38.83% | 86.56% | 169.9 | 188.4 | 41.4 | 0 |
| 7 | `g6e_7_3to1_mfbank_2tap` | `corrgdn2_3to1_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 166.6 | 751 | **45.27%** | **45.21%** | 44.58% | **69.04%** | 42.23% | 48.31% | 56.56% | 41.71% | 37.54% | 86.72% | 183.0 | 174.8 | 40.3 | 0 |
| 8 | `g6e_3_3to1_mfbank_gn` | `corrgdn2_3to1_mfbank_gn_2048_l8` (`397.1M`) | HybOpt v3 | 172.6 | 712 | **45.11%** | **45.79%** | 45.01% | **68.65%** | 42.05% | 48.16% | 56.83% | 39.56% | 38.93% | 86.93% | 166.0 | 192.8 | 41.4 | 0 |
| 9 | `g6e_6_m3_3to1_mfbank_gn` | `corrgdn2_m3_3to1_mfbank_gn_2048_l8` (`397.6M`) | HybOpt v3 | 170.6 | 624 | **45.09%** | **45.34%** | 44.89% | **68.03%** | 42.09% | 48.09% | 55.56% | 41.61% | 38.11% | 86.84% | 152.2 | 210.3 | 41.5 | 0 |

## Phase `gen6` — Dataset `v6b_lvos` (6 runs, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | Custom EMA J&F | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `g6e_full_3_flagship_2tap_v6b` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 668.9 | 4,125 | **56.34%** | **56.67%** | 55.90% | **76.53%** | 52.93% | 59.75% | 69.02% | 49.64% | 50.36% | 87.62% | 209.8 | 152.6 | 40.1 | 0 |
| 2 | `g6e_full_8_2stage_vs_3stage_v6b` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 658.7 | 4,322 | **55.72%** | **56.08%** | 55.68% | **76.53%** | 52.30% | 59.14% | 69.82% | 49.42% | 47.91% | 88.49% | 222.1 | 144.1 | 40.1 | 1 |
| 3 | `g6e_full_5_4tap_asym_mfbank_v6b` | `corrgdn2_3to1_asym_mfbank_gn_2048_l8` (`397.1M`) | HybOpt v3 | 658.8 | 4,287 | **55.60%** | **56.12%** | 55.24% | **76.50%** | 52.25% | 58.94% | 69.03% | 48.96% | 48.80% | 88.13% | 219.3 | 145.9 | 41.2 | 2 |
| 4 | `g6e_full_4_flagship_2tap_oldwd` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 662.5 | 4,114 | **55.51%** | **56.13%** | 55.33% | **76.35%** | 52.09% | 58.93% | 68.13% | 49.09% | 49.33% | 88.32% | 209.6 | 152.7 | 40.1 | 2 |
| 5 | `g6e_full_6_m3_asym_2tap_v6b` | `corrgdn2_m3_3to1_asym_2tap_2048_l8` (`396.1M`) | HybOpt v3 | 817.0 | 3,766 | **55.46%** | **55.80%** | 54.97% | **75.80%** | 52.08% | 58.85% | 68.62% | 48.50% | 49.27% | 88.41% | 159.7 | 200.4 | 40.1 | 1 |
| 6 | `g6e_full_7_m3_asym_mfbank_v6b` | `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8` (`397.6M`) | HybOpt v3 | 660.3 | 3,557 | **55.19%** | **55.49%** | 54.76% | **76.00%** | 51.82% | 58.55% | 68.10% | 49.25% | 48.21% | 88.65% | 181.9 | 175.9 | 41.3 | 0 |

## Phase `gen11_gate` — Dataset `v9_noleak` (`8 × 120.0 s` AttnRes / DynMBS Power / Pro6k Aug Screen, Sorted by `Pri MS-640 hmm_v2 J&F`; [audit](../docs/gen11_gate_audit.md))

| Rank | Run | Preset (`Params`) | Config (`mbs`) | Active (s) | Steps (Clips) | **EMA J&F** | Raw J&F | **Pri LegTTA** | **Pri Ev3TTA** | **Pri MS-640 v2** (`std`) | **Cust Mac26 (`M23`)** | **Cust MS-640 v2** (`comp`) | DAVIS17 | SA-V | LVOS v2 | `reappear_J` | `512²` TRUE (ms) | VRAM (GB) | Clip % | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`g11g_4_slimb_ic2_occsweep_no_cp`** | `slimb_ic2` (`398.8M`) | `Pro6k Aug 4/4/4` | 117.5 | 1,132 (`36.2k`) | 50.91% | 51.00% | 53.81% | **54.12%** | **54.88%** (**54.93%**) | 71.70% (**74.42%**) | 74.87% (75.04%) | 62.38% | 46.62% | 43.74% | **30.21%** | 102.5 | **36.9** | 0.62 | 1 |
| **2** | **`g11g_1_slimb_ic2_ampfix_ctrl`** | `slimb_ic2` (`398.8M`) | `AMPFix ctrl 4/4/4` | 118.8 | **1,146** (`36.7k`) | 51.01% | 51.01% | 53.54% | 54.08% | 54.53% (54.46%) | 71.52% (74.33%) | **75.82%** (**75.92%**) | 62.74% | **46.79%** | 43.52% | 30.01% | 102.5 | **36.9** | 0.70 | **0** |
| **3** | **`g11g_3_slimb_ic2_dynmbs_optB`** | `slimb_ic2` (`398.8M`) | `OptB 16/8/8 ~986W` | 120.1 | 730 (**`51.8k`**) | **51.28%** | **51.09%** | 53.71% | 53.89% | 54.49% (54.56%) | **72.09%** (74.34%) | 74.89% (74.99%) | **63.81%** | 46.44% | 43.57% | 29.26% | 183.3 | 65.3 | 0.68 | **0** |
| 4 | `g11g_2_slimb_ic2_dynmbs_optA` | `slimb_ic2` (`398.8M`) | `OptA 16/8/4 ~944W` | 117.6 | 1,081 (`49.2k`) | 50.43% | 50.24% | **53.86%** | 54.04% | 54.36% (54.07%) | 71.39% (74.35%) | 74.75% (74.91%) | 61.73% | 45.33% | **44.22%** | 29.17% | **101.9** | 37.0 | **0.28** | **0** |
| 5 | `g11g_7_slimb_ic2_attnres_full_dualtap` | `ic2_ar_full` (`398.8M`) | `IC2+AR Full` *(pruned)* | 119.1 | 937 (`30.0k`) | 48.26% | 47.94% | 51.01% | 51.11% | 51.61% (51.68%) | 70.34% (72.65%) | 73.84% (73.98%) | 59.05% | 44.03% | 41.69% | 26.15% | 123.1 | 41.2 | 1.49 | **0** |
| 6 | `g11g_5_slimb_attnres_n4` | `slimb_ar_n4` (`398.5M`) | `AR N=4` *(pruned)* | 115.6 | 1,054 (`33.7k`) | 47.43% | 47.49% | 50.49% | 51.02% | 51.27% (51.08%) | 69.68% (72.27%) | 73.40% (73.53%) | 58.93% | 43.40% | 39.94% | 26.89% | 108.0 | 38.5 | 1.23 | **0** |
| 7 | `g11g_6_slimb_attnres_full_dualtap` | `slimb_ar_full` (`398.5M`) | `AR Full DT` *(pruned)* | 115.8 | 975 (`31.2k`) | 46.40% | 46.44% | 49.72% | 50.17% | 50.40% (50.20%) | 68.35% (71.13%) | 72.03% (72.14%) | 57.09% | 42.35% | 39.75% | 25.36% | 111.9 | 39.6 | 2.15 | **0** |
| 8 | `g11g_8_slimb_s8win2_attnres_full_dualtap` | `s8w2_ar_full` (`398.8M`) | `S8W2+AR Full` *(pruned)* | 116.6 | 695 (`22.2k`) | 45.25% | 45.08% | 47.84% | 48.29% | 48.65% (48.71%) | 68.56% (70.16%) | 71.08% (71.39%) | 56.11% | 40.75% | 38.89% | 25.14% | 166.3 | 40.2 | 2.30 | **0** |

## Phase `gen10a_screen` — Dataset `v9_mevis_lvis_longsav` (`v9_sav_long_balanced_v2`; `+ v10_t16_longsav` Stage-4 on `g10a_8`, 10 runs, `120.0 s`, sorted by `Pri MS-640 hmm_v2 J&F`)

| Rank | Run | Preset (`Params`) | K | Active (s) | Steps | **EMA J&F** | Raw J&F | **Pri LegTTA** | **Pri Ev3TTA** | **Pri MS-640 v2** (`std`) | **Cust Mac26 (`M23`)** | **Cust LegTTA** (`MS-640`) | DAVIS17 | SA-V | LVOS v2 | `reappear_J` | `512²` TRUE (ms) | VRAM (GB) | Clip % | Spikes |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`g10a_0_sprint1_lossless_ctrl`** | `fast2tap_v2` (`398.6M`) | 1 | 118.4 | 1,188 | 49.91% | 49.94% | 52.80% | 53.17% | 53.77% (53.71%) | 72.16% (73.93%) | 74.94% (75.33%) | 62.54% | 45.58% | 41.60% | 27.85% | 100.8 | 36.2 | 0.17 | 0 |
| **2** | **`g10a_7_slimb_hprefp8_sub95`** | `v2_slimb_hprefp8` (`398.4M`) | 1 | 117.9 | 1,221 | 50.46% | 50.15% | 53.01% | 53.32% | 53.71% (53.63%) | 72.22% (73.46%) | 74.78% (75.24%) | 61.63% | 46.33% | 43.42% | 28.25% | 97.6 | 35.8 | 0.16 | 0 |
| **3** | **`g10a_8_bf16_cd5_v10_t16`** | `fast2tap_v2` (`398.6M`) | 1 | 119.1 | 1,115 | 49.62% | 49.29% | 52.97% | 53.38% | 53.48% (53.38%) | 71.70% (73.17%) | 74.79% (74.37%) | 61.67% | 44.88% | 42.31% | 28.38% | 101.1 (T=16: 192.0) | 63.8 | 1.26 | 0 |
| 4 | `g10a_4_discmf_ptr_mq` | `v2_discmf_ptr_mq` (`401.0M`) | 1 | 119.4 | 1,062 | 49.08% | 49.00% | 52.33% | 52.72% | 53.11% (53.04%) | 70.79% (72.74%) | 74.55% (74.22%) | 60.88% | 44.39% | 41.99% | 27.75% | 110.0 | 36.6 | 0.28 | 0 |
| 5 | `g10a_6_closedloop_fgkv` | `v2_closedloop_fgkv` (`399.4M`) | 1 | 112.7 | 1,087 | 49.18% | 49.07% | 52.28% | 52.31% | 53.04% (52.84%) | 71.25% (73.68%) | 74.64% (74.81%) | 61.05% | 45.52% | 40.96% | 27.00% | 106.2 | 37.0 | 0.18 | 0 |
| 6 | `g10a_5_s8_recmem` | `v2_s8recmem` (`399.0M`) | 1 | 117.9 | 1,110 | 49.03% | 48.95% | 52.43% | 52.42% | 52.44% (52.49%) | 71.11% (73.60%) | 74.19% (74.60%) | 60.70% | 44.71% | 41.67% | 26.68% | 107.3 | 37.3 | 0.18 | 0 |
| 7 | `g10a_2_mo_idbank_k3_b1paste` | `v2_mo_idbank_k3` (`398.9M`) | 3 | 114.4 | 899 | 47.98% | 48.01% | 51.17% | 51.71% | 52.11% (51.80%) | 71.03% (73.14%) | 73.77% (74.11%) | 60.42% | 42.02% | 41.50% | 28.61% | 139.3 | 47.8 | 0.56 | 0 |
| 8 | `g10a_1_mo_idbank_k3_natural` | `v2_mo_idbank_k3` (`398.9M`) | 3 | 117.2 | 937 | 47.94% | 47.96% | 51.00% | 51.70% | 51.95% (51.46%) | 70.62% (73.05%) | 73.59% (73.73%) | 60.46% | 41.98% | 41.37% | 27.71% | 139.2 | 47.8 | 0.32 | 0 |
| 9 | `g10a_3_ic2_mo_idbank_k3` | `ic2_mo_idbank_k3` (`399.3M`) | 3 | 117.0 | 801 | 48.35% | 48.41% | 50.89% | 51.47% | 51.74% (51.69%) | 70.29% (72.94%) | 73.46% (73.44%) | 60.82% | 42.91% | 41.32% | 27.92% | 159.1 | 52.6 | 4.74 | 0 |
| 10 | `g10a_9_g10_apex_k3_preview` | `g10_apex_k3` (`404.4M`) | 3 | 113.3 | 648 | 47.01% | 47.08% | 49.42% | 49.34% | 49.73% (49.81%) | 68.27% (71.31%) | 72.71% (73.01%) | 57.94% | 42.50% | 40.59% | 26.27% | 189.3 | 58.7 | 0.46 | 1 |

## Phase `gen9a_screen` — Dataset `v8_clean` (`+ v9_mevis_lvis_longsav` on `g9a_4`, 10 runs, `120.0 s`, sorted by `Pri Ev3TTA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Active (s) | Steps | **EMA J&F** | Raw J&F | **Pri LegTTA** | **Pri Ev3TTA** | **Cust Mac (`M23`)** | **Cust LegTTA** (`Ev3TTA`) | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | `512²` Wall (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`g9a_1_b1_longstride_aug`** | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` (`398.6M`) | HybOpt v3 G9-S3 | 118.8 | 1,058 | **49.10%** | 48.92% | **52.45%** | **53.12%** | 70.27% (73.31%) | 73.79% (72.94%) | **46.17%** | 52.03% | 61.59% | 43.42% | **42.29%** | 87.56% | 119.9 | **35.9** | **0** |
| **2** | **`g9a_7_s8win_v2_ringproto`** | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8win2_2048_l8` (`398.8M`) | HybOpt v3 G9-S3 | 118.6 | 1,036 | 48.81% | 48.44% | 51.64% | **52.72%** | 71.00% (73.27%) | 73.94% (73.43%) | 45.57% | 52.04% | 61.75% | 42.87% | 41.79% | 88.00% | 121.1 | 36.6 | **0** |
| **3** | **`g9a_0_fast2tap_s15_base`** | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` (`398.6M`) | HybOpt v3 G9-S3 | 118.6 | 1,063 | 49.00% | **49.01%** | 51.52% | 52.47% | 71.38% (73.73%) | 74.35% (74.22%) | 45.83% | **52.17%** | 61.35% | 43.43% | 42.23% | 86.07% | 118.3 | **35.9** | **0** |
| **4** | **`g9a_2_q1v2_hybrid`** | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` (`398.6M`) | HybOpt v3 G9-S3 | 119.6 | **1,077** | 48.82% | 48.91% | 51.48% | 52.27% | 71.66% (73.74%) | 75.94% (**75.30%**) | 45.75% | 51.89% | 61.93% | 43.31% | 41.21% | 87.14% | **116.8** | **35.9** | **0** |
| **5** | **`g9a_8_fast2tap_ic2`** | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_2048_l8` (`399.6M`) | HybOpt v3 G9-S3 | 118.2 | 970 | 48.51% | 48.19% | 51.01% | 51.91% | **71.75%** (**74.06%**) | **76.42%** (74.98%) | 45.35% | 51.66% | **62.18%** | 41.59% | 41.75% | **88.11%** | 129.1 | 38.2 | **0** |
| 6 | `g9a_3_coswsd35_ldistv2_brier` | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` (`398.6M`) | HybOpt v3 G9-S3 | 118.4 | 1,068 | 48.63% | 48.67% | 51.03% | 51.65% | 71.15% (73.54%) | 75.05% (74.51%) | 45.56% | 51.71% | 62.06% | 43.79% | 40.05% | 86.64% | 118.4 | **35.9** | **0** |
| 7 | `g9a_5_hr64_ridgelda_topk` | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk_2048_l8` (`398.7M`) | HybOpt v3 G9-S3 | 118.0 | 988 | 47.90% | 47.69% | 50.82% | 51.57% | 70.51% (73.01%) | 73.78% (73.25%) | 44.69% | 51.11% | 61.34% | 41.29% | 41.05% | 87.88% | 129.1 | 36.0 | **0** |
| **8** | **`g9a_4_v9_mevis_lvis_longsav`** | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` (`398.6M`) | HybOpt v3 G9-S3 | 118.6 | 1,075 | 48.76% | 48.71% | 51.34% | 51.42% | 69.84% (72.90%) | 73.76% (73.09%) | 45.80% | 51.73% | 59.86% | **46.13%** | 40.30% | 83.44% | 118.2 | **35.9** | **0** |
| 9 | `g9a_6_gdn2freeze_objdist_q8` | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8_2048_l8` (`399.9M`) | HybOpt v3 G9-S3 | 117.2 | 935 | 47.43% | 47.41% | 50.16% | 50.79% | 69.98% (72.73%) | 74.24% (73.38%) | 44.39% | 50.46% | 60.26% | 41.83% | 40.19% | 87.61% | 135.0 | 36.0 | **0** |
| 10 | `g9a_9_640_stage4_polish` | `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` (`398.6M`) | HybOpt v3 G9-S3 | 120.0 | 935 | 46.69% | 46.71% | 49.79% | 50.20% (`MS640:50.78%`) | 69.85% (72.02%) | 72.85% (`MS640:72.73%`) | 44.01% | 49.37% | 58.09% | 43.34% | 38.64% | 84.45% | 118.2 (`640²:192.6`) | 51.4 | **0** |

## Phase `gen8a_screen` — Dataset `v6b_lvos` (`+ v8_clean` on `g8a_9`, 10 runs, `120.0 s`, sorted by `BestEMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ@50** | Raw J&F | **S2L+HMM** | **RZ+HMM** | **Comp S2L+RZ+H** | Custom EMA J&F (`Comp Cust`) | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`g8a_1_no_teleport_stride`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.7M`) | HybOpt v3 W4 | 169.1 | 1,024 | **48.40%** | **48.69%** | **48.25%** | **49.30%** | **49.43%** | 49.98% | 70.71% (73.35%) | **45.20%** | **51.60%** | **59.73%** | 44.97% | 40.52% | 87.46% | 240.9 | 132.8 | **34.6** | 0 |
| **2** | **`g8a_8_ult3_s10_2tap`** | `corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8` (`395.7M`) | HybOpt v3 W4 | 205.4 | 962 | **48.06%** | 48.04% | 48.11% | 48.67% | 49.05% | 49.72% | 70.27% (73.88%) | 45.05% | 51.08% | 59.16% | **45.05%** | 39.98% | 87.72% | 208.2 | 153.7 | 37.4 | 0 |
| **3** | **`g8a_2_ldist_020`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.7M`) | HybOpt v3 W4 | 212.5 | 1,029 | **48.02%** | 48.22% | 47.67% | 49.14% | 49.27% | **50.16%** | 70.13% (72.94%) | 44.73% | 51.32% | 58.37% | **45.05%** | 40.65% | 87.79% | 223.8 | 143.0 | 34.7 | 0 |
| 4 | `g8a_3_ptrbank_ldist` | `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` (`395.8M`) | HybOpt v3 W4 | 244.7 | 1,027 | **47.88%** | 48.07% | 47.90% | 48.70% | 49.10% | 49.79% | 70.81% (74.26%) | 44.55% | 51.21% | 59.05% | 44.19% | 40.40% | 86.87% | 191.9 | 166.8 | 34.8 | 0 |
| 5 | `g8a_5_2h0g6a_6x_fa3d` | `corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8` (`395.5M`) | HybOpt v3 W4 | 174.6 | 1,044 | **47.82%** | 48.13% | 47.64% | 48.84% | 48.99% | 49.69% | 70.54% (73.76%) | 44.41% | 51.23% | 58.97% | 44.69% | 39.81% | **88.33%** | 245.0 | 130.6 | 34.9 | 0 |
| **6** | **`g8a_4_ult3_ps4x_ic2_champ`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8` (`396.3M`) | HybOpt v3 W4 | 234.2 | 958 | **47.74%** | 48.47% | 47.56% | 48.63% | 49.12% | 49.95% | 70.86% (**74.83%**) | 44.22% | 51.26% | 59.49% | 42.71% | 41.02% | 87.25% | 185.0 | 173.0 | 36.8 | 0 |
| **7** | **`g8a_0_ult3_s11_ctrl`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.7M`) | HybOpt v3 W4 | 157.5 | **1,049** | **47.64%** | 48.03% | 47.66% | 48.34% | 48.90% | 49.51% | **71.54%** (74.12%) | 44.44% | 50.84% | 59.00% | 43.17% | 40.76% | 87.98% | **246.5** | **129.8** | **34.6** | 0 |
| 8 | `g8a_9_chimera_v8_clean` | `corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8` (`396.3M`) | HybOpt v3 W4 | 217.2 | 951 | **47.39%** | 47.95% | 47.22% | 48.39% | 48.86% | 49.33% | 70.81% (74.55%) | 43.81% | 50.97% | 58.28% | 42.18% | **41.70%** | 87.55% | 192.9 | 165.9 | 36.9 | 0 |
| 9 | `g8a_7_l12_d1536_deep` | `corrgdn2_l12_1536_asym_mfbank_ps4x_2048` (`395.3M`) | HybOpt v3 W4 | 227.1 | 843 | **47.05%** | 47.39% | 46.48% | 47.72% | 48.62% | 49.11% | 69.57% (72.72%) | 43.91% | 50.18% | 58.81% | 43.13% | 39.19% | 87.43% | 172.7 | 185.3 | 39.1 | 1 |
| 10 | `g8a_6_corryaad_y128_2h2y4a` | `corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8` (`397.3M`) | HybOpt v3 W4 | 169.0 | 874 | **45.69%** | 45.95% | 45.59% | 46.53% | 47.00% | 47.94% | 68.55% (72.23%) | 42.48% | 48.90% | 55.82% | 42.61% | 38.64% | 88.03% | 204.6 | 156.4 | 35.3 | 0 |

## Phase `gen7a_screen` — Dataset `v6b_lvos` (`+ v7_t16_real` on `g7a_8/9`, 10 runs, `120.0 s`, sorted by `EMA J&F`)

| Rank | Run | Shape (`Params`) | Optimizer | Wall (s) | Steps | **EMA J&F** | **Occ-Gated EMA J&F** | Raw J&F | **S2L+HMM** | **ROI-Zoom+HMM** | Custom EMA J&F (`Cust RZ`) | J | F | DAVIS17 | SA-V | LVOS v2 | Occ F1 | Clips/s | Step (ms) | VRAM (GB) | Spikes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`g7a_6_dense_ic2_devos_lunc`** | `corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8` (`396.5M`) | HybOpt v3 | 251.0 | 794 | **47.59%** | **47.80%** | 47.09% | 48.42% | **48.71%** | 69.23% (72.32%) | 44.20% | **50.99%** | 59.04% | 43.33% | 40.40% | 87.46% | 141.1 | 226.8 | 41.9 | 0 |
| **2** | **`g7a_3_ps4x_orig_gn`** | `corrgdn2_3to1_asym_mfbank_ps4x_2048_l8` (`395.9M`) | HybOpt v3 | 178.3 | **1,000** | **47.51%** | **47.99%** | **47.59%** | **48.43%** | 48.55% | **70.81%** (**73.05%**) | 44.25% | 50.77% | **59.43%** | 42.79% | 40.30% | 86.62% | **224.0** | **142.9** | **35.6** | 0 |
| 3 | `g7a_0_v7_lossless_ctrl` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 148.1 | 884 | **47.47%** | **47.66%** | 47.14% | 48.30% | 48.70% | 69.88% (72.03%) | **44.36%** | 50.57% | 58.66% | 42.75% | **40.99%** | 87.76% | 216.4 | 147.9 | 40.2 | 0 |
| 4 | `g7a_2_w32b_stagger_tz10` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 169.1 | 890 | **46.99%** | **47.28%** | 46.81% | 48.12% | 47.97% | 69.94% (72.19%) | 43.92% | 50.06% | 58.02% | 42.70% | 40.26% | 87.54% | 219.8 | 145.6 | 40.2 | 0 |
| 5 | `g7a_8_dense_stage4_t16_real70` | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 178.4 | 719 | **46.74%** | **47.00%** | 46.66% | 47.22% | 47.79% | 68.40% (69.87%) | 43.93% | 49.55% | 57.48% | **44.43%** | 38.30% | 83.34% | 162.4 | 197.0 | 69.4 | 0 |
| 6 | `g7a_5_sprint_2h2g4a_cd20` | `corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8` (`395.7M`) | HybOpt v3 | 167.8 | 855 | **46.63%** | **47.01%** | 46.32% | 47.65% | 47.99% | 69.60% (72.22%) | 43.55% | 49.71% | 57.29% | 42.24% | 40.36% | 87.95% | 209.6 | 152.7 | 40.5 | 0 |
| 7 | `g7a_9_sprint_3to1_stage4_t16` | `corrgdn2_sprint_3to1_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 179.8 | 687 | **46.57%** | **46.80%** | 46.12% | 47.30% | 47.78% | 67.78% (70.47%) | 43.67% | 49.47% | 56.73% | 44.25% | 38.74% | 83.94% | 139.1 | 230.1 | 70.7 | 0 |
| 8 | `g7a_1_sprint_2h2g4a_fp8_sdpa` | `corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8` (`395.7M`) | HybOpt v3 | 185.2 | 842 | **46.47%** | **46.70%** | 46.40% | 47.36% | 47.89% | 69.17% (72.02%) | 43.23% | 49.71% | 57.34% | 42.99% | 39.09% | 87.84% | 192.7 | 166.1 | 40.5 | 0 |
| 9 | `g7a_7_sprint_3to1_ic2_devos` | `corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8` (`396.5M`) | HybOpt v3 | 170.3 | 720 | **46.27%** | **46.20%** | 46.10% | 47.16% | 47.60% | 69.74% (72.65%) | 43.12% | 49.42% | 57.11% | 41.84% | 39.87% | 86.58% | 174.8 | 183.1 | 42.5 | 0 |
| 10 | `g7a_4_sprint_3to1_cd20` | `corrgdn2_sprint_3to1_mfbank_2tap_2048_l8` (`395.9M`) | HybOpt v3 | 166.3 | 813 | **45.99%** | **46.45%** | 45.96% | 46.99% | 47.40% | 69.33% (72.08%) | 43.01% | 48.96% | 57.21% | 41.49% | 39.26% | **88.51%** | 200.7 | 159.5 | 40.5 | 0 |

## Step Timing Breakdown & Hook-Accounting Audit (`sum_ratio <= 1.05`)

| Run | Step (ms) | Data | Fwd | Bwd+AR | Opt Stats | Opt Decomp | Opt Apply | Opt Sync | Opt Aux | EMA | `sum_ratio` | Clips/s | Frames/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_iso_mid_1792_l12_1to3_fnone_okls_fast` | 236.29 | 3.13 | 67.38 | 148.06 | 1.66 | 6.15 | 2.98 | 2.95 | 0.13 | 2.90 | 0.9961 (OK) | 135.4 | 1083 |
| `full_iso_mid_1792_l12_1to3_fnone_normuon` | 228.58 | 3.21 | 68.09 | 148.05 | 0.23 | 1.92 | 0.33 | 2.76 | 0.14 | 2.90 | 0.9960 (OK) | 140.0 | 1120 |
| `full_iso_mid_1792_l12_1to3_fnone_okls_cans` | 262.13 | 3.35 | 73.64 | 149.27 | 1.77 | 26.17 | 1.10 | 2.83 | 0.14 | 2.90 | 0.9965 (OK) | 122.1 | 977 |
| `full_iso_mid_1792_l12_1to3_fnone_shampoo_fast` | 236.01 | 3.16 | 67.93 | 149.31 | 2.00 | 4.55 | 2.10 | 2.96 | 0.14 | 2.90 | 0.9961 (OK) | 135.6 | 1085 |
| `full_iso_mid_1792_l12_1to3_fnone_adamw` | 224.84 | 3.22 | 67.94 | 146.76 | 0.00 | 0.00 | 0.24 | 2.71 | 0.14 | 2.90 | 0.9959 (OK) | 142.3 | 1139 |
| `full_iso_mid_1792_l12_1to3_fnone_muon` | 228.68 | 3.24 | 68.21 | 148.22 | 0.23 | 1.92 | 0.10 | 2.76 | 0.14 | 2.90 | 0.9960 (OK) | 139.9 | 1119 |
| `full_iso_mid_1792_l12_1to3_fnone_kfac_fast` | 237.55 | 3.15 | 68.12 | 150.29 | 0.49 | 5.91 | 2.60 | 3.01 | 0.13 | 2.90 | 0.9961 (OK) | 134.7 | 1078 |
| `gen3_g3_0_iso_1to3_2d1d` | 212.87 | 0.58 | 65.54 | 131.56 | 1.18 | 5.03 | 2.13 | 2.98 | 0.14 | 2.71 | 0.9954 (OK) | 150.3 | 1203 |
| `gen3_r3_v21` | 225.61 | 0.63 | 68.21 | 137.32 | 1.70 | 7.88 | 3.00 | 3.08 | 0.14 | 2.63 | 0.9956 (OK) | 141.8 | 1135 |
| `gen3_g3_2_iso_1to1_2d1d_tnope` | 221.57 | 0.65 | 71.64 | 134.14 | 1.12 | 4.92 | 2.05 | 3.05 | 0.14 | 2.84 | 0.9956 (OK) | 144.4 | 1155 |
| `gen3_r4_v21_progres` | 176.26 | 0.56 | 53.15 | 103.03 | 1.76 | 7.03 | 2.99 | 3.55 | 0.17 | 2.73 | 0.9930 (OK) | 181.6 | 1452 |
| `gen3_g3_3_iso_1to3_2d1d_s4convup` | 212.30 | 0.58 | 63.65 | 132.71 | 1.18 | 5.15 | 2.13 | 3.03 | 0.14 | 2.72 | 0.9954 (OK) | 150.7 | 1206 |
| `gen3_r2_aug_quartet_aux` | 237.65 | 0.55 | 68.47 | 149.13 | 1.67 | 7.89 | 2.98 | 2.94 | 0.14 | 2.92 | 0.9961 (OK) | 134.7 | 1077 |
| `gen3_g3_1_iso_3to1_2d1d_nope` | 222.66 | 0.84 | 72.61 | 134.20 | 1.07 | 4.81 | 1.98 | 3.10 | 0.14 | 2.87 | 0.9955 (OK) | 143.7 | 1150 |
| `gen3_g3_4_delta_g16_v15_1to1` | 159.40 | 0.74 | 41.07 | 102.61 | 1.14 | 3.90 | 1.89 | 3.92 | 0.17 | 2.92 | 0.9938 (OK) | 200.8 | 1606 |
| `gen3_g3_9_delta_g16_v15_2048_1to1` | 121.91 | 0.69 | 38.09 | 66.96 | 2.09 | 4.12 | 2.35 | 3.29 | 0.18 | 2.62 | 0.9879 (OK) | 262.5 | 2100 |
| `gen3_r0_wave1_base` | 234.03 | 0.28 | 66.81 | 147.29 | 1.70 | 7.96 | 2.98 | 2.97 | 0.14 | 2.91 | 0.9960 (OK) | 136.7 | 1094 |
| `gen3_r3_v1loss` | 226.34 | 0.30 | 68.29 | 138.11 | 1.72 | 8.10 | 3.00 | 3.06 | 0.14 | 2.59 | 0.9956 (OK) | 141.4 | 1131 |
| `gen3_r3_powerema_wsd_zclip_nhwc` | 228.60 | 0.55 | 68.86 | 138.69 | 1.70 | 8.84 | 2.99 | 3.18 | 0.15 | 2.63 | 0.9957 (OK) | 140.0 | 1120 |
| `gen3_g3_7_delta_g16_v15_cumsum` | 144.45 | 1.05 | 41.81 | 82.72 | 1.08 | 4.14 | 1.87 | 4.75 | 0.17 | 5.88 | 0.9935 (OK) | 221.5 | 1772 |
| `gen3_g3_6_delta_g16_v15_1to3` | 141.03 | 0.68 | 37.94 | 87.72 | 1.10 | 4.19 | 1.85 | 3.63 | 0.16 | 2.74 | 0.9931 (OK) | 226.9 | 1815 |
| `gen3_g3_5_delta_g16_v15_3to1` | 162.41 | 0.73 | 44.03 | 101.44 | 1.38 | 4.34 | 1.99 | 3.57 | 0.20 | 3.26 | 0.9913 (OK) | 197.0 | 1576 |
| `gen3_g3_8_delta_g8_v15_1to1` | 172.66 | 0.68 | 38.19 | 118.65 | 1.10 | 3.84 | 1.85 | 3.63 | 0.23 | 3.29 | 0.9933 (OK) | 185.3 | 1483 |
| `gen3_r1_occ_vosv2` | 232.66 | 0.39 | 67.08 | 145.63 | 1.67 | 7.96 | 2.98 | 2.91 | 0.14 | 2.91 | 0.9959 (OK) | 137.5 | 1100 |
| `gen1_iso_bal_1408_1to1_normuon` | 307.80 | 3.03 | 91.20 | 205.02 | 0.22 | 1.53 | 0.34 | 2.43 | 0.19 | 2.86 | 0.9970 (OK) | 104.0 | 832 |
| `gen1_iso_bal_1408_3to1_fnone_normuon` | 268.23 | 3.04 | 82.84 | 173.69 | 0.22 | 1.55 | 0.34 | 2.56 | 0.13 | 2.87 | 0.9964 (OK) | 119.3 | 954 |
| `gen1_iso_bal_1408_all_fa_normuon` | 225.91 | 3.36 | 63.83 | 149.60 | 0.23 | 1.79 | 0.38 | 2.87 | 0.09 | 2.82 | 0.9960 (OK) | 141.7 | 1133 |
| `gen1_iso_ws_2048_l8_normuon` | 287.15 | 3.03 | 86.98 | 188.32 | 0.22 | 1.86 | 0.33 | 2.42 | 0.20 | 2.84 | 0.9969 (OK) | 111.4 | 892 |
| `gen1_pyra_hhaa_normuon` | 362.66 | 3.03 | 113.47 | 237.71 | 0.24 | 1.29 | 0.46 | 2.27 | 0.32 | 2.89 | 0.9974 (OK) | 88.2 | 706 |
| `gen1_iso_bal_1408_relu2_normuon` | 352.72 | 2.98 | 106.46 | 234.73 | 0.22 | 1.53 | 0.33 | 2.42 | 0.20 | 2.90 | 0.9974 (OK) | 90.7 | 726 |
| `gen1_iso_bal_1408_3to1_normuon` | 356.89 | 3.03 | 106.81 | 238.42 | 0.22 | 1.53 | 0.34 | 2.44 | 0.20 | 2.90 | 0.9973 (OK) | 89.7 | 717 |
| `gen1_pyra_hhaa_fnone_normuon` | 324.53 | 2.96 | 103.39 | 209.76 | 0.24 | 1.29 | 0.46 | 2.30 | 0.28 | 2.88 | 0.9971 (OK) | 98.6 | 789 |
| `gen1_iso_bal_1408_7to1_normuon` | 382.24 | 3.00 | 114.82 | 255.83 | 0.22 | 1.53 | 0.34 | 2.40 | 0.21 | 2.90 | 0.9975 (OK) | 83.7 | 670 |
| `gen1_iso_nd_1024_l24_normuon` | 387.12 | 3.03 | 114.40 | 261.45 | 0.23 | 1.08 | 0.35 | 2.44 | 0.21 | 2.92 | 0.9975 (OK) | 82.7 | 661 |
| `gen1_iso_bal_1408_5to1_normuon` | 370.02 | 3.11 | 110.79 | 247.44 | 0.22 | 1.53 | 0.34 | 2.45 | 0.21 | 2.92 | 0.9973 (OK) | 86.5 | 692 |
| `gen1_iso_bal_1408_hhaa_normuon` | 361.85 | 3.01 | 106.85 | 243.38 | 0.22 | 1.53 | 0.33 | 2.43 | 0.20 | 2.89 | 0.9973 (OK) | 88.4 | 707 |
| `gen1_pyra_12h4a_normuon` | 390.11 | 3.01 | 122.94 | 255.64 | 0.24 | 1.29 | 0.46 | 2.26 | 0.32 | 2.97 | 0.9976 (OK) | 82.0 | 656 |
| `gen1_iso_bal_1408_all_hyena_normuon` | 408.07 | 2.98 | 122.87 | 273.58 | 0.22 | 1.53 | 0.34 | 2.44 | 0.22 | 2.90 | 0.9976 (OK) | 78.4 | 627 |
| `gen1_hyena_eomt_normuon` | 372.95 | 2.99 | 116.21 | 245.07 | 0.22 | 1.53 | 0.34 | 2.43 | 0.22 | 2.94 | 0.9974 (OK) | 85.8 | 686 |
| `gen1_stream_mem_normuon` | 611.68 | 3.01 | 175.49 | 424.75 | 0.23 | 1.33 | 0.40 | 2.11 | 0.40 | 2.93 | 0.9984 (OK) | 52.3 | 419 |
| `tune_iso_mid_1792_l12_1to3_fnone_normuon_aux1p5x` | 227.42 | 3.24 | 67.77 | 147.19 | 0.23 | 1.92 | 0.33 | 2.72 | 0.14 | 2.90 | 0.9959 (OK) | 140.7 | 1126 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_q6` | 240.42 | 3.17 | 67.61 | 148.75 | 1.67 | 9.17 | 3.01 | 3.03 | 0.14 | 2.90 | 0.9962 (OK) | 133.1 | 1065 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_caut` | 236.20 | 3.21 | 67.59 | 148.12 | 1.67 | 6.41 | 2.13 | 3.04 | 0.15 | 2.90 | 0.9960 (OK) | 135.5 | 1084 |
| `tune_iso_mid_1792_l12_1to3_fnone_normuon_wd002` | 227.66 | 3.24 | 67.80 | 147.41 | 0.23 | 1.91 | 0.33 | 2.73 | 0.14 | 2.90 | 0.9959 (OK) | 140.6 | 1124 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_wd0015` | 236.82 | 3.24 | 67.69 | 148.47 | 1.67 | 6.32 | 1.98 | 3.44 | 0.14 | 2.90 | 0.9960 (OK) | 135.1 | 1081 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_lr0p035` | 236.85 | 3.24 | 67.77 | 148.46 | 1.67 | 6.84 | 1.99 | 2.88 | 0.14 | 2.90 | 0.9961 (OK) | 135.1 | 1081 |
| `tune_iso_mid_1792_l12_1to3_fnone_normuon_lr0p005` | 227.47 | 3.25 | 67.73 | 147.28 | 0.23 | 1.92 | 0.33 | 2.74 | 0.14 | 2.90 | 0.9960 (OK) | 140.7 | 1125 |
| `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_caut` | 236.25 | 3.26 | 67.42 | 148.02 | 2.00 | 6.52 | 2.09 | 2.94 | 0.14 | 2.90 | 0.9961 (OK) | 135.4 | 1084 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_lr0p075` | 235.96 | 3.25 | 67.57 | 147.86 | 1.67 | 6.65 | 1.99 | 2.97 | 0.14 | 2.90 | 0.9961 (OK) | 135.6 | 1085 |
| `tune_iso_mid_1792_l12_1to3_fnone_muon_wd002` | 228.29 | 3.29 | 68.01 | 148.00 | 0.23 | 1.92 | 0.10 | 2.75 | 0.14 | 2.90 | 0.9960 (OK) | 140.2 | 1121 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_fast_lr0p015` | 237.31 | 3.23 | 67.73 | 148.93 | 1.67 | 6.78 | 1.98 | 2.98 | 0.14 | 2.90 | 0.9961 (OK) | 134.8 | 1079 |
| `tune_iso_mid_1792_l12_1to3_fnone_muon_pe` | 228.17 | 3.26 | 68.02 | 147.91 | 0.23 | 1.92 | 0.10 | 2.75 | 0.14 | 2.90 | 0.9960 (OK) | 140.2 | 1122 |
| `tune_iso_mid_1792_l12_1to3_fnone_muon_lr0p005` | 227.97 | 3.21 | 67.90 | 147.89 | 0.23 | 1.92 | 0.10 | 2.75 | 0.14 | 2.90 | 0.9960 (OK) | 140.4 | 1123 |
| `tune_iso_mid_1792_l12_1to3_fnone_normuon_lr0p012` | 227.59 | 3.23 | 67.85 | 147.30 | 0.23 | 1.91 | 0.33 | 2.72 | 0.14 | 2.90 | 0.9959 (OK) | 140.6 | 1125 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_lr0p035` | 262.58 | 3.40 | 73.61 | 149.64 | 1.78 | 26.30 | 0.96 | 2.86 | 0.14 | 2.90 | 0.9964 (OK) | 121.9 | 975 |
| `tune_iso_mid_1792_l12_1to3_fnone_normuon_caut` | 224.50 | 3.26 | 66.99 | 144.95 | 0.23 | 1.90 | 0.48 | 2.71 | 0.14 | 2.90 | 0.9959 (OK) | 142.5 | 1140 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_wd0015` | 263.03 | 3.46 | 73.67 | 149.96 | 1.79 | 26.34 | 0.96 | 2.85 | 0.14 | 2.90 | 0.9965 (OK) | 121.7 | 973 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_lr0p075` | 261.80 | 3.45 | 73.80 | 148.70 | 1.79 | 26.30 | 0.95 | 2.82 | 0.13 | 2.90 | 0.9965 (OK) | 122.2 | 978 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_lr0p015` | 263.70 | 3.40 | 74.13 | 150.22 | 1.78 | 26.32 | 0.96 | 2.86 | 0.14 | 2.90 | 0.9964 (OK) | 121.3 | 971 |
| `tune_iso_mid_1792_l12_1to3_fnone_adamw_wd010` | 223.27 | 3.23 | 67.33 | 145.81 | 0.00 | 0.00 | 0.24 | 2.67 | 0.14 | 2.90 | 0.9958 (OK) | 143.3 | 1147 |
| `tune_iso_mid_1792_l12_1to3_fnone_adamw_b2_098` | 223.96 | 3.24 | 67.46 | 146.35 | 0.00 | 0.00 | 0.24 | 2.69 | 0.14 | 2.90 | 0.9959 (OK) | 142.9 | 1143 |
| `tune_iso_mid_1792_l12_1to3_fnone_adamw_lr0p0004` | 223.17 | 3.23 | 67.26 | 145.77 | 0.00 | 0.00 | 0.24 | 2.67 | 0.14 | 2.90 | 0.9958 (OK) | 143.4 | 1147 |
| `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_kl3e2` | 234.69 | 3.18 | 67.51 | 148.15 | 0.50 | 5.82 | 2.59 | 2.92 | 0.14 | 2.90 | 0.9961 (OK) | 136.4 | 1091 |
| `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_lr0p0005` | 234.94 | 3.23 | 67.56 | 148.30 | 0.50 | 5.84 | 2.58 | 2.94 | 0.13 | 2.90 | 0.9961 (OK) | 136.2 | 1090 |
| `tune_iso_mid_1792_l12_1to3_fnone_normuon_lr0p025` | 227.13 | 3.25 | 67.76 | 146.95 | 0.23 | 1.91 | 0.33 | 2.72 | 0.14 | 2.90 | 0.9960 (OK) | 140.9 | 1127 |
| `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_reld001` | 234.29 | 3.23 | 67.28 | 147.92 | 0.53 | 5.84 | 2.59 | 2.89 | 0.14 | 2.90 | 0.9960 (OK) | 136.6 | 1093 |
| `tune_iso_mid_1792_l12_1to3_fnone_muon_caut` | 224.69 | 3.22 | 67.11 | 145.27 | 0.23 | 1.90 | 0.24 | 2.71 | 0.14 | 2.90 | 0.9959 (OK) | 142.4 | 1139 |
| `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_sr8` | 235.69 | 3.18 | 67.15 | 147.81 | 0.67 | 7.39 | 2.56 | 2.94 | 0.13 | 2.90 | 0.9961 (OK) | 135.8 | 1086 |
| `tune_iso_mid_1792_l12_1to3_fnone_muon_lr0p012` | 229.00 | 3.31 | 68.29 | 148.40 | 0.23 | 1.92 | 0.10 | 2.74 | 0.14 | 2.90 | 0.9959 (OK) | 139.7 | 1118 |
| `tune_iso_mid_1792_l12_1to3_fnone_adamw_wd002` | 223.08 | 3.27 | 67.28 | 145.64 | 0.00 | 0.00 | 0.24 | 2.67 | 0.14 | 2.90 | 0.9958 (OK) | 143.4 | 1148 |
| `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_lr0p0015` | 234.17 | 3.21 | 67.29 | 147.79 | 0.51 | 5.86 | 2.59 | 2.91 | 0.14 | 2.90 | 0.9960 (OK) | 136.7 | 1093 |
| `tune_iso_mid_1792_l12_1to3_fnone_kfac_fast_lr0p004` | 234.56 | 3.21 | 67.41 | 148.05 | 0.53 | 5.84 | 2.59 | 2.91 | 0.13 | 2.90 | 0.9960 (OK) | 136.4 | 1091 |
| `tune_iso_mid_1792_l12_1to3_fnone_adamw_lr0p0016` | 221.58 | 3.23 | 66.81 | 144.67 | 0.00 | 0.00 | 0.24 | 2.65 | 0.14 | 2.90 | 0.9958 (OK) | 144.4 | 1155 |
| `tune_iso_mid_1792_l12_1to3_fnone_adamw_lr0p0008` | 222.27 | 3.25 | 67.05 | 145.07 | 0.00 | 0.00 | 0.24 | 2.65 | 0.14 | 2.90 | 0.9958 (OK) | 144.0 | 1152 |
| `tune_iso_mid_1792_l12_1to3_fnone_okls_cans_caut` | 261.79 | 3.49 | 73.26 | 149.08 | 1.78 | 26.26 | 1.09 | 2.82 | 0.13 | 2.90 | 0.9964 (OK) | 122.2 | 978 |
| `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_aux1p5x` | 240.02 | 3.38 | 67.32 | 147.56 | 1.99 | 10.49 | 1.95 | 3.32 | 0.14 | 2.90 | 0.9961 (OK) | 133.3 | 1067 |
| `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_lr0p0003` | 239.85 | 3.36 | 67.14 | 147.37 | 1.98 | 11.17 | 1.94 | 2.86 | 0.14 | 2.90 | 0.9961 (OK) | 133.4 | 1067 |
| `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_wd002` | 240.52 | 3.33 | 67.29 | 147.60 | 2.00 | 11.31 | 1.95 | 3.02 | 0.14 | 2.90 | 0.9961 (OK) | 133.0 | 1064 |
| `tune_iso_mid_1792_l12_1to3_fnone_muon_lr0p025` | 230.46 | 3.31 | 68.57 | 149.56 | 0.23 | 1.93 | 0.10 | 2.76 | 0.14 | 2.90 | 0.9960 (OK) | 138.9 | 1111 |
| `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_lr0p0007` | 238.58 | 3.29 | 66.93 | 146.40 | 1.98 | 11.05 | 1.94 | 2.99 | 0.14 | 2.90 | 0.9962 (OK) | 134.1 | 1073 |
| `tune_iso_mid_1792_l12_1to3_fnone_shampoo_fast_lr0p0015` | 238.16 | 3.35 | 66.66 | 146.09 | 1.98 | 11.07 | 1.93 | 3.07 | 0.14 | 2.90 | 0.9961 (OK) | 134.4 | 1075 |
| `bench_hyena_eomt_bs12_c0` | 1322.46 | 8.62 | 396.91 | 908.77 | 0.22 | 1.55 | 0.35 | 2.47 | 0.22 | 2.13 | 0.9991 (OK) | 72.6 | 581 |
| `bench_hyena_eomt_bs4_c0` | 563.07 | 3.42 | 206.23 | 345.37 | 0.22 | 1.54 | 0.35 | 2.60 | 0.21 | 2.13 | 0.9983 (OK) | 56.8 | 455 |
| `bench_hyena_eomt_bs8_c0` | 890.51 | 6.46 | 264.46 | 611.51 | 0.22 | 1.54 | 0.35 | 2.58 | 0.22 | 2.13 | 0.9989 (OK) | 71.9 | 575 |
| `bench_hyena_eomt_bs8_c1` | 986.73 | 5.88 | 322.18 | 650.53 | 0.22 | 1.54 | 0.35 | 2.52 | 0.22 | 2.13 | 0.9989 (OK) | 64.9 | 519 |
| `bench_iso_bal_1408_1to1_bs4_c0` | 378.46 | 3.17 | 106.61 | 260.86 | 0.22 | 1.54 | 0.34 | 2.40 | 0.20 | 2.07 | 0.9974 (OK) | 84.6 | 676 |
| `bench_iso_bal_1408_1to1_bs8_c0` | 735.72 | 5.81 | 208.89 | 513.14 | 0.22 | 1.55 | 0.34 | 2.42 | 0.20 | 2.07 | 0.9986 (OK) | 87.0 | 696 |
| `bench_iso_bal_1408_3to1_bs12_c0` | 1341.53 | 8.41 | 384.03 | 941.05 | 0.22 | 1.53 | 0.34 | 2.52 | 0.21 | 2.11 | 0.9992 (OK) | 71.6 | 572 |
| `bench_iso_bal_1408_3to1_bs16_c0` | 1778.42 | 11.33 | 507.24 | 1251.75 | 0.22 | 1.54 | 0.34 | 2.42 | 0.21 | 2.11 | 0.9993 (OK) | 72.0 | 576 |
| `bench_iso_bal_1408_3to1_bs4_c0` | 468.06 | 3.93 | 131.20 | 325.09 | 0.22 | 1.54 | 0.34 | 2.43 | 0.20 | 2.11 | 0.9979 (OK) | 68.4 | 547 |
| `bench_iso_bal_1408_3to1_bs8_c0` | 902.04 | 6.19 | 255.76 | 632.14 | 0.22 | 1.55 | 0.34 | 2.41 | 0.21 | 2.11 | 0.9988 (OK) | 71.0 | 568 |
| `bench_iso_bal_1408_3to1_bs8_c0_fnone` | 637.01 | 6.37 | 184.03 | 438.68 | 0.22 | 1.54 | 0.34 | 2.55 | 0.13 | 2.07 | 0.9983 (OK) | 100.5 | 804 |
| `bench_iso_bal_1408_3to1_bs8_c1` | 884.81 | 6.30 | 250.65 | 619.90 | 0.22 | 1.54 | 0.34 | 2.44 | 0.21 | 2.11 | 0.9988 (OK) | 72.3 | 579 |
| `bench_iso_bal_1408_5to1_bs4_c0` | 489.38 | 3.45 | 137.24 | 340.80 | 0.22 | 1.54 | 0.34 | 2.41 | 0.21 | 2.13 | 0.9980 (OK) | 65.4 | 523 |
| `bench_iso_bal_1408_5to1_bs8_c0` | 940.48 | 5.84 | 267.57 | 659.08 | 0.22 | 1.55 | 0.34 | 2.39 | 0.22 | 2.13 | 0.9988 (OK) | 68.1 | 544 |
| `bench_iso_bal_1408_7to1_bs4_c0` | 511.77 | 3.55 | 143.34 | 357.01 | 0.22 | 1.54 | 0.34 | 2.39 | 0.23 | 2.13 | 0.9981 (OK) | 62.5 | 500 |
| `bench_iso_bal_1408_7to1_bs8_c0` | 981.82 | 5.67 | 279.25 | 688.92 | 0.22 | 1.56 | 0.34 | 2.46 | 0.23 | 2.13 | 0.9990 (OK) | 65.2 | 521 |
| `bench_iso_bal_1408_all_fa_bs12_c0` | 628.49 | 9.34 | 193.07 | 417.91 | 0.23 | 1.72 | 0.37 | 2.79 | 0.09 | 2.05 | 0.9986 (OK) | 152.7 | 1222 |
| `bench_iso_bal_1408_all_fa_bs16_c0` | 829.75 | 11.34 | 254.97 | 555.31 | 0.22 | 1.66 | 0.36 | 2.84 | 0.09 | 2.03 | 0.9989 (OK) | 154.3 | 1234 |
| `bench_iso_bal_1408_all_fa_bs4_c0` | 222.15 | 3.57 | 63.12 | 147.12 | 0.23 | 1.79 | 0.39 | 2.83 | 0.09 | 2.08 | 0.9960 (OK) | 144.0 | 1152 |
| `bench_iso_bal_1408_all_fa_bs8_c0` | 423.85 | 6.15 | 127.15 | 282.35 | 0.23 | 1.77 | 0.38 | 2.75 | 0.09 | 2.05 | 0.9979 (OK) | 151.0 | 1208 |
| `bench_iso_bal_1408_all_fa_bs8_c1` | 423.36 | 6.32 | 127.11 | 281.70 | 0.23 | 1.76 | 0.38 | 2.78 | 0.09 | 2.06 | 0.9979 (OK) | 151.2 | 1209 |
| `bench_iso_bal_1408_all_hyena_bs12_c0` | 1575.93 | 8.59 | 454.12 | 1105.14 | 0.22 | 1.54 | 0.34 | 2.52 | 0.22 | 2.15 | 0.9993 (OK) | 60.9 | 487 |
| `bench_iso_bal_1408_all_hyena_bs4_c0` | 556.85 | 3.60 | 155.65 | 389.69 | 0.22 | 1.55 | 0.34 | 2.38 | 0.24 | 2.15 | 0.9982 (OK) | 57.5 | 460 |
| `bench_iso_bal_1408_all_hyena_bs8_c0` | 1063.87 | 5.82 | 303.02 | 747.02 | 0.22 | 1.54 | 0.34 | 2.37 | 0.23 | 2.15 | 0.9990 (OK) | 60.2 | 481 |
| `bench_iso_bal_1408_hhaa_bs4_c0` | 472.19 | 3.50 | 131.18 | 329.66 | 0.22 | 1.53 | 0.34 | 2.44 | 0.21 | 2.11 | 0.9980 (OK) | 67.8 | 542 |
| `bench_iso_bal_1408_hhaa_bs8_c0` | 906.31 | 5.93 | 256.90 | 635.50 | 0.22 | 1.54 | 0.34 | 2.40 | 0.21 | 2.11 | 0.9988 (OK) | 70.6 | 565 |
| `bench_iso_bal_1408_relu2_bs4_c0` | 465.12 | 3.14 | 131.40 | 322.81 | 0.22 | 1.55 | 0.35 | 2.38 | 0.22 | 2.09 | 0.9980 (OK) | 68.8 | 550 |
| `bench_iso_bal_1408_relu2_bs8_c0` | 895.57 | 5.86 | 255.99 | 625.95 | 0.22 | 1.54 | 0.35 | 2.39 | 0.22 | 2.09 | 0.9990 (OK) | 71.5 | 572 |
| `bench_iso_nd_1024_l24_bs12_c0` | 1447.40 | 8.64 | 415.10 | 1015.75 | 0.23 | 1.10 | 0.35 | 2.43 | 0.22 | 2.31 | 0.9992 (OK) | 66.3 | 531 |
| `bench_iso_nd_1024_l24_bs4_c0` | 508.87 | 3.51 | 141.52 | 356.14 | 0.22 | 1.10 | 0.35 | 2.50 | 0.21 | 2.31 | 0.9981 (OK) | 62.9 | 503 |
| `bench_iso_nd_1024_l24_bs8_c0` | 966.63 | 5.80 | 274.07 | 678.93 | 0.23 | 1.10 | 0.35 | 2.43 | 0.22 | 2.31 | 0.9988 (OK) | 66.2 | 530 |
| `bench_iso_ws_2048_l8_bs12_c0` | 1062.15 | 8.36 | 307.88 | 738.05 | 0.22 | 1.87 | 0.34 | 2.40 | 0.21 | 1.89 | 0.9992 (OK) | 90.4 | 723 |
| `bench_iso_ws_2048_l8_bs16_c0` | 1411.79 | 11.44 | 411.98 | 980.51 | 0.22 | 1.87 | 0.34 | 2.41 | 0.21 | 1.89 | 0.9994 (OK) | 90.7 | 725 |
| `bench_iso_ws_2048_l8_bs4_c0` | 366.00 | 3.41 | 104.09 | 250.65 | 0.22 | 1.87 | 0.34 | 2.41 | 0.21 | 1.89 | 0.9976 (OK) | 87.4 | 699 |
| `bench_iso_ws_2048_l8_bs8_c0` | 709.23 | 5.82 | 204.08 | 491.48 | 0.22 | 1.87 | 0.34 | 2.41 | 0.21 | 1.89 | 0.9988 (OK) | 90.2 | 722 |
| `bench_iso_ws_2048_l8_bs8_c1` | 699.78 | 5.72 | 201.33 | 484.85 | 0.22 | 1.87 | 0.34 | 2.40 | 0.21 | 1.89 | 0.9987 (OK) | 91.5 | 732 |
| `bench_pyra_12h4a_bs12_c0` | 1309.82 | 8.60 | 376.62 | 916.75 | 0.25 | 1.30 | 0.48 | 2.18 | 0.37 | 2.26 | 0.9993 (OK) | 73.3 | 586 |
| `bench_pyra_12h4a_bs8_c0` | 900.58 | 6.29 | 257.15 | 629.29 | 0.25 | 1.31 | 0.48 | 2.22 | 0.34 | 2.27 | 0.9990 (OK) | 71.1 | 569 |
| `bench_pyra_hhaa_bs12_c0` | 1180.48 | 8.71 | 341.46 | 822.47 | 0.25 | 1.31 | 0.48 | 2.18 | 0.37 | 2.25 | 0.9992 (OK) | 81.3 | 651 |
| `bench_pyra_hhaa_bs12_c0_fnone` | 1020.66 | 8.57 | 296.39 | 707.88 | 0.25 | 1.31 | 0.48 | 2.25 | 0.31 | 2.24 | 0.9991 (OK) | 94.1 | 752 |
| `bench_pyra_hhaa_bs12_c1` | 1159.27 | 8.37 | 334.71 | 808.37 | 0.25 | 1.31 | 0.48 | 2.22 | 0.35 | 2.24 | 0.9992 (OK) | 82.8 | 662 |
| `bench_pyra_hhaa_bs16_c0` | 2293.19 | 12.80 | 1145.78 | 1126.74 | 0.25 | 1.31 | 0.48 | 2.22 | 0.34 | 2.25 | 0.9996 (OK) | 55.8 | 447 |
| `bench_pyra_hhaa_bs4_c0` | 444.30 | 3.71 | 124.85 | 307.94 | 0.25 | 1.32 | 0.48 | 2.25 | 0.32 | 2.24 | 0.9979 (OK) | 72.0 | 576 |
| `bench_pyra_hhaa_bs8_c0` | 811.97 | 5.73 | 231.49 | 566.96 | 0.24 | 1.31 | 0.47 | 2.23 | 0.33 | 2.24 | 0.9989 (OK) | 78.8 | 631 |
| `bench_stream_mem_bs12_c0` | 1326.96 | 8.37 | 429.44 | 881.16 | 0.23 | 1.36 | 0.43 | 2.30 | 0.39 | 2.30 | 0.9993 (OK) | 72.3 | 579 |
| `bench_stream_mem_bs16_c0` | 1740.92 | 11.42 | 567.31 | 1154.14 | 0.23 | 1.36 | 0.43 | 2.34 | 0.39 | 2.30 | 0.9995 (OK) | 73.5 | 588 |
| `bench_stream_mem_bs4_c0` | 666.11 | 3.50 | 203.67 | 450.86 | 0.23 | 1.36 | 0.43 | 2.32 | 0.39 | 2.30 | 0.9985 (OK) | 48.0 | 384 |
| `bench_stream_mem_bs8_c0` | 967.25 | 5.78 | 302.83 | 650.65 | 0.23 | 1.36 | 0.43 | 2.31 | 0.40 | 2.29 | 0.9990 (OK) | 66.2 | 529 |
| `gen6c_2_gdn2_v2_hybv3_aol_mars` | 190.97 | 1.00 | 60.68 | 117.09 | 0.71 | 2.72 | 0.82 | 1.73 | 1.95 | 2.65 | 0.9919 (OK) | 167.6 | 1341 |
| `gen6c_8_corrgdn2_v3_mfbank_only` | 201.14 | 1.69 | 61.58 | 122.15 | 0.81 | 2.79 | 0.84 | 3.43 | 1.82 | 3.41 | 0.9875 (OK) | 159.1 | 1273 |
| `gen6c_1_gdn2_v2_hybv2` | 192.01 | 0.92 | 60.35 | 119.42 | 0.68 | 2.04 | 0.78 | 2.51 | 1.22 | 2.57 | 0.9924 (OK) | 166.7 | 1333 |
| `gen5c_1_v2_2048_nos8_hybv2` | 194.27 | 0.87 | 66.07 | 115.84 | 0.75 | 2.14 | 0.84 | 2.45 | 1.16 | 2.48 | 0.9916 (OK) | 164.7 | 1318 |
| `gen5c_7_v1_1792_r5ss_bestopt` | 201.39 | 0.83 | 65.80 | 123.20 | 0.67 | 1.99 | 0.77 | 2.39 | 1.30 | 2.89 | 0.9927 (OK) | 158.9 | 1271 |
| `gen6c_3_gdn2_v2_hybv3_spec` | 188.22 | 1.12 | 60.53 | 113.74 | 0.75 | 2.82 | 0.87 | 1.53 | 2.29 | 2.88 | 0.9914 (OK) | 170.0 | 1360 |
| `gen6c_5_corr4d_v2_nos8_hybv2_ctrl` | 193.50 | 1.03 | 62.79 | 118.24 | 0.72 | 2.11 | 0.83 | 2.37 | 1.29 | 2.54 | 0.9921 (OK) | 165.4 | 1323 |
| `gen6c_6_corrgdn2_v3_nopr` | 205.11 | 3.84 | 66.14 | 119.15 | 0.94 | 3.19 | 1.06 | 0.89 | 2.38 | 3.26 | 0.9809 (OK) | 156.0 | 1248 |
| `gen5c_9_g3_0_r5ss_bestopt` | 173.75 | 0.81 | 55.44 | 105.86 | 0.76 | 2.16 | 0.84 | 2.37 | 1.11 | 2.71 | 0.9906 (OK) | 184.2 | 1473 |
| `gen5c_2_v2_2048_nos8_nv25` | 196.02 | 0.71 | 66.04 | 117.30 | 0.32 | 2.40 | 0.37 | 1.66 | 2.03 | 3.59 | 0.9921 (OK) | 163.2 | 1306 |
| `gen6c_7_corr4d_v3_nopr` | 205.57 | 1.42 | 64.81 | 125.18 | 0.59 | 2.59 | 0.71 | 2.33 | 2.03 | 3.96 | 0.9908 (OK) | 155.7 | 1245 |
| `gen5c_5_v2_2048_s8on_hybv2` | 202.45 | 1.05 | 68.74 | 120.44 | 0.82 | 2.23 | 0.94 | 2.04 | 1.59 | 2.95 | 0.9921 (OK) | 158.1 | 1264 |
| `gen6c_4_gdn2_v2_normuon_v3` | 187.98 | 1.06 | 60.77 | 114.09 | 0.31 | 3.08 | 0.31 | 1.38 | 2.29 | 2.91 | 0.9908 (OK) | 170.2 | 1362 |
| `gen4c_1_corr4d_1to3_normuon_v25` | 198.31 | 0.52 | 67.43 | 116.43 | 0.22 | 2.22 | 0.36 | 0.55 | 6.62 | 2.66 | 0.9936 (OK) | 161.4 | 1291 |
| `gen4c_5_corr4d_1to3_nv25_dp05` | 202.26 | 0.64 | 69.78 | 117.80 | 0.22 | 1.84 | 0.39 | 0.55 | 7.01 | 2.71 | 0.9937 (OK) | 158.2 | 1266 |
| `gen5c_6_v2_1792_nos8_bestopt` | 219.77 | 1.00 | 73.09 | 133.62 | 0.75 | 2.07 | 0.84 | 1.98 | 1.51 | 3.19 | 0.9924 (OK) | 145.6 | 1165 |
| `gen4c_2_corr4d_1to3_hyb_v2` | 199.97 | 0.80 | 67.33 | 116.41 | 0.74 | 2.32 | 1.33 | 0.62 | 6.11 | 2.75 | 0.9933 (OK) | 160.0 | 1280 |
| `gen4c_7_g3_0_r4star_bestopt` | 172.02 | 0.50 | 56.26 | 105.31 | 0.24 | 1.91 | 0.27 | 1.55 | 2.06 | 2.54 | 0.9922 (OK) | 186.0 | 1488 |
| `gen5c_8_corrdelta_v3_nos8_bestopt` | 213.64 | 0.69 | 63.72 | 131.89 | 1.36 | 3.94 | 1.81 | 2.39 | 2.74 | 3.65 | 0.9935 (OK) | 149.8 | 1198 |
| `gen6c_9_corrdelta_v4_anchored` | 205.14 | 1.41 | 57.40 | 124.81 | 0.71 | 3.11 | 0.88 | 5.97 | 3.28 | 6.21 | 0.9938 (OK) | 156.0 | 1248 |
| `gen4c_6_corr4d_1to1_bestopt` | 208.42 | 0.53 | 71.72 | 121.82 | 0.22 | 1.64 | 0.25 | 0.55 | 7.55 | 2.85 | 0.9940 (OK) | 153.5 | 1228 |
| `gen5c_3_v2_2048_nos8_normuon_ctrl` | 193.61 | 0.76 | 66.09 | 115.90 | 0.30 | 2.27 | 0.29 | 3.40 | 0.17 | 2.76 | 0.9916 (OK) | 165.3 | 1322 |
| `gen4c_3_corr4d_1to3_normuon_ctrl` | 198.83 | 0.58 | 67.63 | 121.38 | 0.23 | 1.80 | 0.27 | 2.79 | 0.14 | 2.68 | 0.9934 (OK) | 160.9 | 1288 |
| `gen3c_6_g3_0_normuon` | 206.84 | 0.61 | 65.91 | 131.32 | 0.23 | 1.97 | 0.35 | 2.70 | 0.15 | 2.61 | 0.9953 (OK) | 154.7 | 1238 |
| `gen3c_3_g3_0_normuon_v2` | 206.32 | 0.58 | 65.75 | 131.00 | 0.23 | 1.97 | 0.35 | 2.68 | 0.15 | 2.61 | 0.9954 (OK) | 155.1 | 1241 |
| `gen3c_8_g3_2_normuon` | 215.10 | 0.59 | 71.56 | 133.95 | 0.23 | 1.84 | 0.34 | 2.68 | 0.14 | 2.74 | 0.9954 (OK) | 148.8 | 1190 |
| `gen3c_1_g3_0_hyb_norokls_normuon` | 209.17 | 0.76 | 65.97 | 131.58 | 0.67 | 2.60 | 1.06 | 2.72 | 0.15 | 2.64 | 0.9954 (OK) | 153.0 | 1224 |
| `gen4c_8_hymba_2048_l8_bestopt` | 200.75 | 1.91 | 65.98 | 117.28 | 0.36 | 3.00 | 0.31 | 1.57 | 4.26 | 3.74 | 0.9888 (OK) | 159.4 | 1275 |
| `gen3c_9_g3_3_normuon` | 206.41 | 0.54 | 64.03 | 132.76 | 0.23 | 1.96 | 0.35 | 2.76 | 0.15 | 2.61 | 0.9953 (OK) | 155.0 | 1240 |
| `gen3c_2_g3_0_nor_okls` | 209.84 | 0.67 | 65.12 | 130.15 | 1.16 | 3.96 | 2.12 | 2.86 | 0.14 | 2.65 | 0.9954 (OK) | 152.5 | 1220 |
| `gen4c_4_corr4d_1to3_adamw_ctrl` | 196.03 | 0.52 | 67.48 | 120.86 | 0.00 | 0.00 | 0.24 | 2.75 | 0.13 | 2.73 | 0.9934 (OK) | 163.2 | 1306 |
| `gen3c_5_g3_0_okls_fast` | 214.66 | 0.60 | 65.36 | 131.06 | 1.70 | 6.26 | 3.00 | 2.81 | 0.15 | 2.72 | 0.9955 (OK) | 149.1 | 1193 |
| `gen6c_10_gdn2_v2_adamw_ctrl` | 185.95 | 0.87 | 60.24 | 116.89 | 0.00 | 0.00 | 0.25 | 2.92 | 0.17 | 3.04 | 0.9916 (OK) | 172.1 | 1377 |
| `gen5c_4_v2_2048_nos8_adamw_ctrl` | 190.75 | 0.66 | 65.85 | 116.29 | 0.00 | 0.00 | 0.24 | 3.10 | 0.17 | 2.89 | 0.9920 (OK) | 167.8 | 1342 |
| `gen3c_7_g3_0_adamw` | 204.02 | 0.62 | 65.60 | 131.05 | 0.00 | 0.00 | 0.24 | 2.68 | 0.15 | 2.68 | 0.9952 (OK) | 156.8 | 1255 |
| `gen4c_9_delta_v2_2048_l8_bestopt` | 159.72 | 1.26 | 45.63 | 95.46 | 0.29 | 1.96 | 0.32 | 4.38 | 4.05 | 4.79 | 0.9904 (OK) | 200.4 | 1603 |
| `gen3c_10_g3_9_normuon` | 117.38 | 0.54 | 28.67 | 77.82 | 0.25 | 2.03 | 0.36 | 3.72 | 0.19 | 2.63 | 0.9903 (OK) | 272.6 | 2181 |
| `gen3c_4_g3_0_nor_sqrt_kfac` | 212.97 | 0.70 | 65.51 | 130.85 | 1.99 | 4.56 | 2.72 | 2.76 | 0.15 | 2.70 | 0.9953 (OK) | 150.3 | 1202 |
| `g6e_full_3_flagship_2tap_v6b` | 152.56 | 2.63 | 50.26 | 94.94 | 1.06 | 2.67 | 1.23 | 2.13 | 3.38 | 0.00 | 0.9966 (OK) | 209.8 | 1678 |
| `g6e_full_8_2stage_vs_3stage_v6b` | 144.09 | 1.94 | 49.65 | 87.89 | 1.07 | 2.69 | 1.23 | 1.46 | 2.62 | 0.00 | 0.9967 (OK) | 222.1 | 1777 |
| `g6e_full_5_4tap_asym_mfbank_v6b` | 145.92 | 2.54 | 49.44 | 89.26 | 1.06 | 2.71 | 1.24 | 1.97 | 2.87 | 0.00 | 0.9965 (OK) | 219.3 | 1754 |
| `g6e_full_4_flagship_2tap_oldwd` | 152.65 | 2.27 | 50.22 | 95.50 | 1.06 | 2.69 | 1.23 | 2.14 | 3.27 | 0.00 | 0.9967 (OK) | 209.6 | 1677 |
| `g6e_full_6_m3_asym_2tap_v6b` | 200.39 | 4.86 | 60.24 | 129.94 | 1.00 | 2.52 | 1.09 | 2.10 | 3.59 | 0.00 | 0.9967 (OK) | 159.7 | 1278 |
| `g6e_full_7_m3_asym_mfbank_v6b` | 175.88 | 2.25 | 56.05 | 112.28 | 1.07 | 2.67 | 1.24 | 2.30 | 4.24 | 0.00 | 0.9971 (OK) | 181.9 | 1456 |
| `g6e_full_2_flagship_2tap_v6` | 154.49 | 2.38 | 48.24 | 99.16 | 1.06 | 2.69 | 1.23 | 2.44 | 3.68 | 0.00 | 0.9967 (OK) | 207.1 | 1657 |
| `g6e_full_1_v4_gen6c2_ctrl` | 156.51 | 2.04 | 52.46 | 97.51 | 1.04 | 2.79 | 1.15 | 1.50 | 2.77 | 0.00 | 0.9968 (OK) | 204.5 | 1636 |
| `g6e_8_3to1_mfbank_prog3` | 233.45 | 2.09 | 66.12 | 159.40 | 0.98 | 3.22 | 1.09 | 1.14 | 1.19 | 0.00 | 0.9983 (OK) | 137.1 | 1097 |
| `g6e_4_3to1_asym_gn` | 185.45 | 1.89 | 57.95 | 120.07 | 0.96 | 3.20 | 1.11 | 0.86 | 1.18 | 0.00 | 0.9978 (OK) | 172.6 | 1380 |
| `g6e_5_m3_3to1_v2` | 203.64 | 2.14 | 64.58 | 130.80 | 1.09 | 3.43 | 1.21 | 0.64 | 1.67 | 0.00 | 0.9977 (OK) | 157.1 | 1257 |
| `g6e_1_v6_natocc_balanced` | 196.10 | 2.12 | 60.13 | 128.23 | 0.97 | 3.25 | 1.13 | 0.90 | 1.21 | 0.00 | 0.9979 (OK) | 163.2 | 1305 |
| `g6e_0_s4_s7_parity` | 165.39 | 1.86 | 57.23 | 100.59 | 1.04 | 3.27 | 1.11 | 0.89 | 1.22 | 0.00 | 0.9976 (OK) | 193.5 | 1548 |
| `g6e_2_r10_safe_opt_stack` | 188.36 | 1.94 | 59.63 | 121.23 | 1.01 | 3.35 | 1.18 | 0.57 | 1.30 | 0.00 | 0.9978 (OK) | 169.9 | 1359 |
| `g6e_7_3to1_mfbank_2tap` | 174.84 | 1.90 | 57.33 | 110.22 | 1.00 | 3.22 | 1.09 | 0.66 | 1.21 | 0.00 | 0.9977 (OK) | 183.0 | 1464 |
| `g6e_3_3to1_mfbank_gn` | 192.76 | 2.24 | 60.33 | 124.51 | 1.01 | 3.22 | 1.10 | 0.80 | 1.26 | 0.00 | 0.9978 (OK) | 166.0 | 1328 |
| `g6e_6_m3_3to1_mfbank_gn` | 210.29 | 1.87 | 65.61 | 136.72 | 1.10 | 3.38 | 1.17 | 1.01 | 1.37 | 0.00 | 0.9980 (OK) | 152.2 | 1217 |
| `g7a_6_dense_ic2_devos_lunc` | 226.81 | 2.73 | 104.22 | 118.12 | 1.05 | 2.06 | 1.03 | 1.43 | 2.63 | 0.00 | 0.9979 (OK) | 141.1 | 1129 |
| `g7a_3_ps4x_orig_gn` | 142.86 | 2.48 | 55.50 | 83.22 | 1.04 | 2.05 | 1.02 | 1.63 | 2.58 | 0.00 | 0.9966 (OK) | 224.0 | 1792 |
| `g7a_0_v7_lossless_ctrl` | 147.88 | 1.56 | 57.96 | 86.91 | 1.03 | 2.07 | 1.02 | 1.69 | 2.63 | 0.00 | 0.9972 (OK) | 216.4 | 1731 |
| `g7a_2_w32b_stagger_tz10` | 145.59 | 2.06 | 58.48 | 83.38 | 0.58 | 5.40 | 0.93 | 1.46 | 2.37 | 0.00 | 0.9970 (OK) | 219.8 | 1758 |
| `g7a_8_dense_stage4_t16_real70` | 197.00 | 3.22 | 84.23 | 107.77 | 1.04 | 2.09 | 1.03 | 1.23 | 2.61 | 0.00 | 0.9975 (OK) | 162.4 | 1299 |
| `g7a_5_sprint_2h2g4a_cd20` | 152.70 | 2.47 | 61.91 | 86.51 | 1.06 | 2.10 | 1.05 | 1.92 | 2.71 | 0.00 | 0.9971 (OK) | 209.6 | 1676 |
| `g7a_9_sprint_3to1_stage4_t16` | 230.10 | 2.92 | 96.19 | 128.90 | 1.06 | 2.08 | 1.04 | 2.22 | 2.69 | 0.00 | 0.9978 (OK) | 139.1 | 1113 |
| `g7a_1_sprint_2h2g4a_fp8_sdpa` | 166.08 | 4.69 | 68.43 | 90.58 | 1.01 | 2.03 | 1.02 | 1.55 | 2.42 | 0.00 | 0.9961 (OK) | 192.7 | 1541 |
| `g7a_7_sprint_3to1_ic2_devos` | 183.09 | 4.76 | 76.63 | 99.49 | 1.05 | 2.09 | 1.06 | 2.78 | 2.70 | 0.00 | 0.9972 (OK) | 174.8 | 1398 |
| `g7a_4_sprint_3to1_cd20` | 159.47 | 1.84 | 63.39 | 92.42 | 1.05 | 2.08 | 1.03 | 2.69 | 2.70 | 0.00 | 0.9972 (OK) | 200.7 | 1605 |
| `g7b_7_ult3_2h2g4a_ps4x_nvfp4` | 120.11 | 3.46 | 43.75 | 71.53 | 1.04 | 2.05 | 1.00 | 1.40 | 2.61 | 0.00 | 0.9969 (OK) | 266.4 | 2131 |
| `g7b_1_2tap_s9_mxfp8_ctrl` | 141.42 | 2.29 | 53.86 | 83.99 | 1.04 | 2.06 | 1.04 | 1.27 | 2.65 | 0.00 | 0.9974 (OK) | 226.3 | 1810 |
| `g7b_4_ps4x_s9_nvfp4_flagship` | 121.21 | 1.21 | 41.90 | 76.89 | 1.04 | 2.05 | 1.00 | 1.47 | 2.66 | 0.00 | 0.9971 (OK) | 264.0 | 2112 |
| `g7b_2_2tap_s9_nvfp4_ult` | 132.98 | 2.79 | 50.63 | 78.09 | 1.03 | 2.05 | 1.02 | 1.17 | 2.57 | 0.00 | 0.9970 (OK) | 240.6 | 1925 |
| `g7b_6_2tap_ic2_devos_nvfp4` | 162.49 | 2.29 | 63.16 | 95.71 | 1.05 | 2.06 | 1.03 | 1.25 | 2.65 | 0.00 | 0.9977 (OK) | 196.9 | 1575 |
| `g7b_5_ps4x_ic2_devos_nvfp4` | 138.76 | 2.89 | 49.16 | 85.32 | 1.04 | 2.08 | 1.03 | 1.51 | 2.67 | 0.00 | 0.9973 (OK) | 230.6 | 1845 |
| `g7b_3_ps4x_s9_mxfp8` | 121.44 | 4.63 | 44.02 | 71.31 | 1.01 | 2.15 | 1.01 | 1.04 | 1.95 | 0.00 | 0.9963 (OK) | 263.5 | 2108 |
| `g7b_8_ps4x_nvfp4_stage4_t16_inter50` | 137.48 | 1.44 | 49.69 | 85.13 | 1.04 | 2.05 | 1.00 | 1.46 | 2.64 | 0.00 | 0.9974 (OK) | 232.8 | 1862 |
| `g8a_1_no_teleport_stride` | 132.84 | 4.92 | 52.44 | 73.77 | 0.92 | 1.98 | 1.02 | 2.00 | 1.12 | 0.00 | 0.9963 (OK) | 240.9 | 1927 |
| `g8a_8_ult3_s10_2tap` | 153.67 | 5.33 | 58.01 | 88.72 | 0.92 | 1.98 | 1.04 | 1.91 | 0.99 | 0.00 | 0.9969 (OK) | 208.2 | 1666 |
| `g8a_2_ldist_020` | 142.96 | 4.27 | 58.67 | 78.56 | 0.97 | 1.96 | 1.03 | 2.49 | 1.35 | 0.00 | 0.9972 (OK) | 223.8 | 1791 |
| `g8a_3_ptrbank_ldist` | 166.76 | 4.60 | 69.52 | 90.85 | 0.92 | 2.09 | 1.01 | 1.95 | 1.04 | 0.00 | 0.9970 (OK) | 191.9 | 1535 |
| `g8a_5_2h0g6a_6x_fa3d` | 130.63 | 5.01 | 51.06 | 72.93 | 0.92 | 2.01 | 1.03 | 1.98 | 1.12 | 0.00 | 0.9965 (OK) | 245.0 | 1960 |
| `g8a_4_ult3_ps4x_ic2_champ` | 172.99 | 5.16 | 74.67 | 91.54 | 0.96 | 2.04 | 1.03 | 2.07 | 1.28 | 0.00 | 0.9974 (OK) | 185.0 | 1480 |
| `g8a_0_ult3_s11_ctrl` | 129.84 | 4.80 | 51.28 | 72.18 | 0.94 | 2.04 | 1.03 | 1.98 | 1.15 | 0.00 | 0.9965 (OK) | 246.5 | 1972 |
| `g8a_9_chimera_v8_clean` | 165.89 | 5.02 | 73.50 | 85.84 | 0.96 | 1.94 | 1.00 | 2.36 | 1.28 | 0.00 | 0.9972 (OK) | 192.9 | 1543 |
| `g8a_7_l12_d1536_deep` | 185.29 | 6.09 | 74.12 | 102.64 | 0.82 | 1.64 | 0.83 | 1.88 | 1.10 | 0.00 | 0.9966 (OK) | 172.7 | 1382 |
| `g8a_6_corryaad_y128_2h2y4a` | 156.39 | 4.46 | 60.89 | 88.78 | 0.98 | 1.96 | 1.03 | 2.37 | 1.34 | 0.00 | 0.9969 (OK) | 204.6 | 1637 |
| `g8b_6_ult3_2tap_ic2_flagship` | 143.53 | 0.72 | 50.77 | 90.84 | 0.98 | 1.94 | 1.01 | 2.56 | 1.53 | 0.00 | 0.9975 (OK) | 222.9 | 1784 |
| `g8b_4_ult3_s10_2tap_flagship` | 127.11 | 0.78 | 42.27 | 82.71 | 0.97 | 1.92 | 1.01 | 2.54 | 1.48 | 0.00 | 0.9968 (OK) | 251.7 | 2014 |
| `g8b_7_ult3_ps4x_v8_clean_ab` | 115.22 | 1.44 | 39.66 | 72.64 | 0.97 | 2.25 | 1.01 | 2.49 | 1.39 | 0.00 | 0.9963 (OK) | 277.7 | 2222 |
| `g8b_5_ult3_ps4x_ic2_flagship` | 133.22 | 2.06 | 51.29 | 78.36 | 0.97 | 1.96 | 1.00 | 2.40 | 1.41 | 0.00 | 0.9968 (OK) | 240.2 | 1922 |
| `g8b_1_ult3_ps4x_s14_flagship` | 116.14 | 0.74 | 38.16 | 76.03 | 0.97 | 1.92 | 1.00 | 2.52 | 1.42 | 0.00 | 0.9968 (OK) | 275.5 | 2204 |
| `g8b_3_ult3_ps4x_sj0_ab` | 116.04 | 0.86 | 38.42 | 75.48 | 0.97 | 1.92 | 1.01 | 2.53 | 1.43 | 0.00 | 0.9966 (OK) | 275.8 | 2206 |
| `g8b_8_6xfa3d_ps4x_flagship` | 114.89 | 0.59 | 38.43 | 74.51 | 0.99 | 2.20 | 1.01 | 2.53 | 1.40 | 0.00 | 0.9965 (OK) | 278.5 | 2228 |
| `g8b_2_ult3_ps4x_q1_off_ab` | 114.71 | 2.17 | 40.35 | 70.70 | 0.94 | 2.03 | 1.02 | 1.94 | 1.15 | 0.00 | 0.9961 (OK) | 279.0 | 2232 |
| `g9a_1_b1_longstride_aug` | 125.18 | 0.73 | 48.96 | 73.75 | 0.86 | 1.96 | 1.00 | 2.01 | 1.60 | 0.00 | 0.9983 (OK) | 255.6 | 2045 |
| `g9a_7_s8win_v2_ringproto` | 127.63 | 0.46 | 50.37 | 75.44 | 0.87 | 1.95 | 0.96 | 2.26 | 2.25 | 0.00 | 0.9989 (OK) | 250.7 | 2006 |
| `g9a_0_fast2tap_s15_base` | 124.54 | 0.45 | 48.80 | 73.87 | 0.87 | 1.88 | 0.99 | 2.15 | 1.95 | 0.00 | 0.9989 (OK) | 256.9 | 2056 |
| `g9a_2_q1v2_hybrid` | 124.73 | 0.57 | 48.27 | 74.27 | 0.86 | 1.94 | 1.00 | 2.15 | 1.93 | 0.00 | 0.9986 (OK) | 256.6 | 2052 |
| `g9a_8_fast2tap_ic2` | 190.95 | 0.44 | 101.86 | 87.29 | 0.87 | 1.81 | 0.97 | 2.27 | 2.64 | 0.00 | 0.9993 (OK) | 167.6 | 1341 |
| `g9a_3_coswsd35_ldistv2_brier` | 125.58 | 0.58 | 49.39 | 74.01 | 0.86 | 1.87 | 0.99 | 2.03 | 1.57 | 0.00 | 0.9986 (OK) | 254.8 | 2039 |
| `g9a_5_hr64_ridgelda_topk` | 159.99 | 0.54 | 77.04 | 80.75 | 0.87 | 1.83 | 0.97 | 2.18 | 2.43 | 0.00 | 0.9991 (OK) | 200.0 | 1600 |
| `g9a_4_v9_mevis_lvis_longsav` | 123.80 | 0.56 | 47.41 | 74.27 | 0.87 | 1.85 | 0.99 | 2.20 | 1.69 | 0.00 | 0.9987 (OK) | 258.5 | 2068 |
| `g9a_6_gdn2freeze_objdist_q8` | 212.49 | 0.55 | 101.76 | 108.30 | 0.87 | 1.91 | 0.97 | 2.23 | 2.71 | 0.00 | 0.9991 (OK) | 150.6 | 1205 |
| `g9a_9_640_stage4_polish` | 150.76 | 0.72 | 63.60 | 85.01 | 0.87 | 1.84 | 1.00 | 2.20 | 1.43 | 0.00 | 0.9989 (OK) | 212.3 | 1698 |
| `g9b_2_fast2tap_v2_v9_longsav` | 110.54 | 0.11 | 38.87 | 70.84 | 0.78 | 3.94 | 0.92 | 1.98 | 2.03 | 0.00 | 0.9994 (OK) | 289.5 | 2316 |
| `g9b_3_fast2tap_ic2_flagship` | 122.11 | 0.08 | 43.25 | 78.06 | 0.77 | 3.94 | 0.93 | 2.02 | 2.69 | 0.00 | 0.9995 (OK) | 262.1 | 2096 |
| `g9b_7_ic2_s8win2_v9_chimera` | 125.64 | 0.10 | 45.07 | 79.77 | 0.95 | 2.33 | 1.07 | 2.28 | 2.73 | 0.00 | 0.9995 (OK) | 254.7 | 2038 |
| `g9b_5_fast2tap_v2_triton_q8` | 113.58 | 0.12 | 40.49 | 72.23 | 0.90 | 2.87 | 1.04 | 2.22 | 2.32 | 0.00 | 0.9993 (OK) | 281.7 | 2254 |
| `g9b_4_fast2tap_v2_s8win2` | 114.48 | 0.32 | 41.72 | 71.55 | 0.75 | 3.87 | 0.91 | 1.88 | 1.74 | 0.00 | 0.9988 (OK) | 279.5 | 2236 |
| `g9b_1_fast2tap_v2_flagship` | 110.65 | 0.23 | 39.56 | 69.99 | 0.89 | 2.87 | 1.01 | 2.13 | 2.21 | 0.00 | 0.9990 (OK) | 289.2 | 2314 |
| `g9b_6_fast2tap_v2_640_wave10` | 129.18 | 0.20 | 46.90 | 81.29 | 0.95 | 2.18 | 1.05 | 2.23 | 1.99 | 0.00 | 0.9993 (OK) | 247.7 | 1982 |
| `g9b_8_apex_ic2_q8_s8win2_640` | 151.93 | 0.11 | 55.76 | 95.33 | 0.79 | 3.62 | 0.95 | 2.07 | 2.75 | 0.00 | 0.9996 (OK) | 210.6 | 1685 |
| `g10a_0_sprint1_lossless_ctrl` | 119.90 | 0.11 | 40.83 | 78.41 | 0.82 | 2.31 | 1.07 | 2.80 | 2.38 | 0.00 | 0.9993 (OK) | 266.9 | 2135 |
| `g10a_1_mo_idbank_k3_natural` | 254.78 | 0.13 | 94.62 | 159.45 | 0.85 | 2.33 | 1.08 | 3.02 | 2.42 | 0.00 | 0.9997 (OK) | 125.6 | 1005 |
| `g10a_2_mo_idbank_k3_b1paste` | 138.94 | 0.14 | 53.57 | 84.65 | 0.83 | 2.30 | 1.10 | 2.89 | 2.36 | 0.00 | 0.9993 (OK) | 230.3 | 1843 |
| `g10a_3_ic2_mo_idbank_k3` | 220.37 | 0.16 | 94.68 | 124.95 | 0.82 | 2.29 | 1.06 | 2.76 | 2.36 | 0.00 | 0.9995 (OK) | 145.2 | 1162 |
| `g10a_4_discmf_ptr_mq` | 181.61 | 0.12 | 58.32 | 122.59 | 0.83 | 2.36 | 1.09 | 3.38 | 2.44 | 0.00 | 0.9995 (OK) | 176.2 | 1410 |
| `g10a_5_s8_recmem` | 145.35 | 0.11 | 61.16 | 83.52 | 0.85 | 2.33 | 1.07 | 2.96 | 2.38 | 0.00 | 0.9994 (OK) | 220.2 | 1761 |
| `g10a_6_closedloop_fgkv` | 135.45 | 0.18 | 58.39 | 76.14 | 0.84 | 2.28 | 1.04 | 2.63 | 2.26 | 0.00 | 0.9988 (OK) | 236.3 | 1890 |
| `g10a_7_slimb_hprefp8_sub95` | 114.55 | 0.09 | 42.96 | 70.95 | 0.87 | 2.35 | 1.11 | 2.84 | 2.42 | 0.00 | 0.9993 (OK) | 279.4 | 2235 |
| `g10a_8_bf16_cd5_v10_t16` | 149.58 | 0.23 | 61.83 | 86.76 | 1.00 | 8.30 | 1.07 | 4.65 | 2.40 | 0.00 | 0.9994 (OK) | 213.9 | 1711 |
| `g10a_9_g10_apex_k3_preview` | 437.87 | 0.19 | 136.33 | 300.66 | 0.87 | 2.25 | 1.06 | 4.72 | 2.36 | 0.00 | 0.9997 (OK) | 73.1 | 585 |
| `g10b_4_slimb_s8win2_ring_v9` | 105.25 | 0.05 | 34.36 | 70.28 | 0.89 | 2.42 | 1.08 | 2.85 | 2.47 | 0.00 | 0.9992 (OK) | 304.0 | 2432 |
| `g10b_3_slimb_ic2_v8_clean` | 104.90 | 0.04 | 35.83 | 68.48 | 0.87 | 2.44 | 1.08 | 2.95 | 2.47 | 0.00 | 0.9993 (OK) | 305.0 | 2440 |
| `g10b_2_slimb_ic2_v9_flagship` | 111.65 | 0.05 | 35.86 | 75.19 | 0.87 | 2.38 | 1.09 | 2.95 | 2.45 | 0.00 | 0.9993 (OK) | 286.6 | 2293 |
| `g10b_1_slimb_v9_flagship` | 125.27 | 0.04 | 32.84 | 91.85 | 0.89 | 2.42 | 1.08 | 2.88 | 2.48 | 0.00 | 0.9994 (OK) | 255.5 | 2044 |
| `g10b_8_mo_idbank_k3_corr_aux_v9` | 148.19 | 0.50 | 41.22 | 105.89 | 0.87 | 2.41 | 1.08 | 3.60 | 2.47 | 0.00 | 0.9994 (OK) | 215.9 | 1727 |
| `g10b_5_slimb_v10_t16_cd5` | 116.54 | 0.08 | 37.48 | 78.43 | 0.90 | 4.20 | 1.07 | 2.69 | 2.42 | 0.00 | 0.9993 (OK) | 274.6 | 2197 |
| `g10b_6_slimb_closedloop_fgkv` | 110.38 | 0.05 | 35.59 | 74.16 | 0.87 | 2.40 | 1.08 | 3.24 | 2.43 | 0.00 | 0.9992 (OK) | 289.9 | 2319 |
| `g10b_7_slimb_discmf_ptr_mq` | 117.33 | 0.04 | 35.68 | 81.04 | 0.87 | 2.42 | 1.09 | 3.64 | 2.47 | 0.00 | 0.9994 (OK) | 272.7 | 2182 |
| `g11g_1_slimb_ic2_ampfix_ctrl` | 403.16 | 13.81 | 146.50 | 242.11 | 0.86 | 2.41 | 1.07 | 3.22 | 2.43 | 0.00 | 0.9998 (OK) | 79.4 | 635 |
| `g11g_2_slimb_ic2_dynmbs_optA` | 170.72 | 0.09 | 79.96 | 90.14 | 0.87 | 2.42 | 1.09 | 2.46 | 2.46 | 0.00 | 0.9995 (OK) | 266.5 | 2132 |
| `g11g_3_slimb_ic2_dynmbs_optB` | 254.07 | 0.15 | 123.07 | 130.27 | 0.89 | 2.42 | 1.10 | 2.63 | 2.48 | 0.00 | 0.9996 (OK) | 279.2 | 2233 |
| `g11g_4_slimb_ic2_occsweep_no_cp` | 266.25 | 19.24 | 42.62 | 203.82 | 0.87 | 2.39 | 1.09 | 3.21 | 2.41 | 0.00 | 0.9996 (OK) | 120.2 | 961 |
| `g11g_5_slimb_attnres_n4` | 169.46 | 0.13 | 76.58 | 92.16 | 0.88 | 2.38 | 1.07 | 2.86 | 2.39 | 0.00 | 0.9994 (OK) | 188.8 | 1511 |
| `g11g_6_slimb_attnres_full_dualtap` | 129.63 | 0.13 | 44.91 | 84.01 | 0.89 | 2.38 | 1.10 | 3.45 | 2.39 | 0.00 | 0.9993 (OK) | 246.8 | 1975 |
| `g11g_7_slimb_ic2_attnres_full_dualtap` | 151.93 | 0.12 | 61.98 | 89.22 | 0.87 | 2.36 | 1.07 | 3.58 | 2.33 | 0.00 | 0.9992 (OK) | 210.6 | 1685 |
| `g11g_8_slimb_s8win2_attnres_full_dualtap` | 217.52 | 0.21 | 75.13 | 141.42 | 0.85 | 2.37 | 1.08 | 5.67 | 2.42 | 0.00 | 0.9993 (OK) | 147.1 | 1177 |
| `g10b2_fork_b1_sav_reapp` | 131.43 | 0.11 | 50.37 | 76.60 | 4.57 | 6.84 | 2.28 | 2.81 | 29.68 | 0.00 | 0.9993 (OK) | 243.5 | 1948 |
| `g10b2_fork_b2_boundary_cust` | 118.42 | 0.08 | 46.29 | 68.72 | 4.91 | 7.99 | 1.95 | 2.21 | 23.52 | 0.00 | 0.9993 (OK) | 270.2 | 2162 |
| `g11f_1_slimb_ic2_ampfix_ctrl` | 104.90 | 0.25 | 38.83 | 64.80 | 0.87 | 2.30 | 1.06 | 2.36 | 2.20 | 0.00 | 0.9979 (OK) | 305.1 | 2441 |
| `g11f_2_slimb_ic2_dynmbs_optB` | 166.42 | 0.05 | 61.13 | 104.67 | 0.87 | 2.39 | 1.08 | 1.87 | 2.45 | 0.00 | 0.9995 (OK) | 427.0 | 3416 |
| `g11f_3_slimb_ic2_pro6k_aug_stack` | 101.38 | 0.07 | 34.83 | 65.85 | 0.90 | 2.40 | 1.09 | 2.54 | 2.44 | 0.00 | 0.9990 (OK) | 315.6 | 2525 |
| `g11f_4_slimb_ic2_dynmbs_optB_pro6k` | 166.73 | 0.05 | 61.15 | 104.97 | 0.88 | 2.38 | 1.10 | 1.89 | 2.44 | 0.00 | 0.9996 (OK) | 426.2 | 3409 |
| `g11f_5_slimb_ic2_occsweep_solo` | 103.48 | 0.04 | 33.82 | 69.07 | 0.87 | 2.43 | 1.08 | 2.97 | 2.47 | 0.00 | 0.9993 (OK) | 309.2 | 2474 |
| `g11f_6_slimb_ic2_nocp_cam_aa` | 102.01 | 0.31 | 39.47 | 61.16 | 0.84 | 2.24 | 1.06 | 1.76 | 2.07 | 0.00 | 0.9977 (OK) | 313.7 | 2509 |
| `g11f_7_slimb_s8win2_dynmbs_optB_pro6k` | 171.44 | 0.06 | 65.16 | 105.65 | 0.85 | 2.41 | 1.08 | 1.98 | 2.46 | 0.00 | 0.9996 (OK) | 414.4 | 3315 |
| `g11f_8_slimb_ic2_dynmbs_optB_pro6k_lr35_s370` | 170.40 | 0.05 | 62.26 | 107.53 | 0.88 | 2.42 | 1.10 | 1.90 | 2.47 | 0.00 | 0.9996 (OK) | 408.9 | 3271 |

*(Gen 10A, Gen 10B, Gen 10B Fork Soup, Gen 11 Gate, & Gen 11 Full v2 rows: `Step (ms)` and `Clips/s` are means over all timed steps, including stage-entry JIT steps after warm-up, so they understate steady-state throughput for runs with slow compiles; `Clips/s` for dynamic-MBS runs uses mean `total_clips_seen / completed_steps / mean_step_s`. True `512²` steady-state step times are in the phase tables above and in [`docs/gen11_full_v2_audit.md`](../docs/gen11_full_v2_audit.md) §1, [`docs/gen11_gate_audit.md`](../docs/gen11_gate_audit.md) §2, [`docs/gen10b_full_audit.md`](../docs/gen10b_full_audit.md) §2, and [`docs/gen10a_screen_audit.md`](../docs/gen10a_screen_audit.md) §2.)*
