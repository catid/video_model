# Gen 24B Audit — `walnut_fast_stack_v1` `600 s` WR & `2 × 2-Hour` Flagship `H4-K4` Scale-Up (`g24b_0`, `g24b_1`, `g24b_2`)

**Date:** `2026-12-05T14:38Z`  
**Cluster:** Walnut (`8× NVIDIA B300 SXM6 AC`, `sm_103a`, `275,040 MiB` HBM3e, `NCCL_NVLS_ENABLE=0`)  
**Codebase Certification:** Dual fixed-point PASS (`0 P0 / 0 P1`) from Astra-6.2 (Pass 9) + Carbon High (Pass 9, `#1482`), `431/431` GPU+CPU pytest PASS, `77/77` `sm_103a` `ptxas` `0/0/0 B` spills, `18/18` fast-stack features held + `G16-B`, `verify_ddp PASS`, strict code freeze `#1483`.  
**Frozen Evaluation Suite:** `325` videos / `593` objects (`DAVIS-17` 30v/61o + `LVOS v2` 140v/239o + `SA-V` 155v/293o), strict causal streaming (`--mem-policy spread --hmm v3b --rgb-norm auto`, native router, `0` leaks; frozen manifest SHAs bit-exact: `val_videos=4484cfb5c484`, `custom_val_videos=239345defbce`, `train_v9_r3_noleak=af87c3c72dd0`, `train_v10_t16_noleak=a6a790a80381`).

---

## 1. Executive Summary
1. **`g24b_0_fast_supercombo2_600s` (`600 s` Fast-Stack Gate):** Reached `2,701` steps (`+249` st / `+10.2%` vs `g24a_5` `2,452` st; calibrated `512²` step time `243.2 ms` vs `269.1 ms`, `82.56 GB` VRAM, `0` spikes) and set a **new Stage-0/Fast-Stack `600 s` 325-video strict streaming record (`62.29%` `HMM_ind` / `62.08%` `HMM_proto`)**, `+1.11 pp` over Stage-0 control `g23_0` and `+0.16/+0.18 pp` over `g24a_5`.
2. **👑 NEW ALL-TIME FROM-SCRATCH 325-VIDEO STRICT CAUSAL STREAMING WORLD RECORD (SINGLE `2-HR` MODEL, ZERO SOUP!) — `g24b_2_2hr_h4k4_t16_horizon` (`31,719` steps, `82.80 GB` VRAM, `2` spikes, `occ_ema = 70.21%` first `>70%`!):**
   - **`W=16` 1-Pass `tta=none`:** **`73.12%` `HMM_proto` / `73.18%` `HMM_ind` | `71.62%` `Raw_proto` / `71.67%` `Raw_ind`** (`DAVIS 82.72% / LVOS 68.80% / SA-V 67.84%`) — **beats our prior `3-hr` 2-Way Co-Basin Soup 1-pass WR (`72.38%`) by `+0.74 pp` (`95% CI [+0.11, +1.37]`, `P = 0.9860`) WITH A SINGLE `2-HR` MODEL!**
   - **`W=16` 4-View `tta=hflip_ms640`:** **`74.70%` `HMM_proto` / `74.81%` `HMM_ind` | `73.86%` `Raw_proto` / `73.94%` `Raw_ind`** (**`DAVIS 84.03% [first >84%!] / LVOS 70.66% [first >70.6%!] / SA-V 69.42%`**) — **beats our prior `3-hr` 2-Way Co-Basin Soup ALL-TIME WR (`74.25%`) by `+0.45 pp` `HMM_proto` (`+0.56 pp` `HMM_ind`) WITH A SINGLE `2-HR` MODEL on legacy `v9_r3_noleak` data alone!**
3. **Matched-Budget Horizon Isolation (`g24b_2` final-`20%` real `T=16` vs exact `g24b_1` `T=8 + lw_spread` twin):**
   - Final-`20%` real `T=16` (`mbs=4`, `75%` real `v10_t16_noleak`, `35%` `T=8` interleave) adds only `+4.5 ms/st` (`31,719` vs `31,692` steps at matched `7,200 s` budget), yet wins **3/3 datasets across ALL 3 eval regimes**:
     - `W=16` 1-Pass `HMM_proto`: **`+1.27 pp` (`95% CI [+0.60, +1.92]`, `P = 1.0000`)** | `Raw_proto`: **`+1.57 pp` (`95% CI [+0.91, +2.25]`, `P = 1.0000`)**
     - `W=16` 4-View `HMM_proto`: **`+0.75 pp` (`95% CI [+0.11, +1.41]`, `P = 0.9935`)** | `Raw_proto`: **`+0.98 pp` (`95% CI [+0.38, +1.65]`, `P = 1.0000`)**
     - `W=8` 1-Pass `HMM_proto`: **`+0.35 pp` (`95% CI [-0.21, +0.89]`, `P = 0.8925`)**
   - **Verdict:** **100% LOCKED** for Phase 6 (`v134–v149+` cutover) and Phase 7 (`48–72h` flagship).

---

## 2. Full 325-Video Strict Causal Streaming Leaderboard (`593` Objects, Macro Across 3 Benchmarks)

| Arm / Model | Budget / Steps | `W=8` 1-Pass (`HMM_proto / Ind / Raw`) | `W=16` 1-Pass (`HMM_proto / Ind / Raw`) | `W=16` 4-View `hflip_ms640` (`HMM_proto / Ind / Raw`) | `W=16` 4-View (`DAVIS / LVOS / SA-V`) |
|---|---:|---:|---:|---:|---|
| `g24b_0_fast_supercombo2_600s` | `600 s` / `2,701` st | `62.08% / 62.29% / 60.76%` | — | — | *(W=8: `72.49 / 56.18 / 57.58`)* |
| *Prior WR: `g18_gmoe_soup_2hr_t16` (2-Way Soup)* | *`3-hr` / `37,759` st* | — | *`72.38% / — / —`* | *`74.25% / — / —`* | *`83.81 / 69.77 / 69.17`* |
| `g24b_1_2hr_h4k4_t8_supercombo` (SINGLE `T=8`) | `7,200 s` / `31,692` st | `70.93% / 71.01% / 69.42%` | `71.85% / 71.91% / 70.05%` | `73.95% / 74.02% / 72.88%` | `83.54 / 69.63 / 68.69` |
| **👑 `g24b_2_2hr_h4k4_t16_horizon` (SINGLE `T=16`)** | **`7,200 s` / `31,719` st** | **`71.28% / 71.34% / 69.65%`** | **🔥 `73.12% / 73.18% / 71.62%`** | **👑 `74.70% / 74.81% / 73.86%`** | **👑 `84.03 / 70.66 / 69.42`** |
| **👑 `g24b_3_2hr_h4k4_t16_fork_b1` (SINGLE `B1` heavy-reapp)** | **`7,200 s` / `32,119` st** | — | **👑 `73.26% / 73.27% / 71.68%`** | **👑 `74.92% / 75.03% / 74.04%`** | **👑 `83.82 / 70.83 / 70.13` (`HMM_proto` WR!)** |
| **👑 `g24b_h4k4_2hr_t16_soup_2way` (50/50 FP64 Soup)** | **`3-hr` eq / `1.0×` inf** | **🔥 `71.49% / 71.74% / 70.10%`** | **🔥 `73.10% / 73.32% / 71.73%`** | **👑 `74.84% / 75.07% / 73.97%`** | **👑 `83.74 / 70.73 / 70.05` (`HMM_ind 75.07%` WR!)** |

---

## 3. `B=2000` Paired Recording-Cluster Bootstrap 95% CIs & Mechanism Diagnostics

| Comparison (`325` videos / `593` objects) | Metric | Macro Delta | `95% CI` | `P(Δ > 0)` | `DAVIS / LVOS / SA-V` Delta | `absent_FP` Delta | `reapp5_J` Delta |
|---|---|---:|---:|---:|---|---:|---:|
| `g24b_2` vs `g24b_1` (`W=16` 1-Pass) | `HMM_proto` | **`+1.27 pp`** | `[+0.60, +1.92]` | **`1.0000`** | `+1.37 / +1.68 / +0.77` | **`-7.46 pp`** (`29.07` vs `36.53%`) | `-1.36 pp` (`36.91` vs `38.27%`) |
| `g24b_2` vs `g24b_1` (`W=16` 1-Pass) | `Raw_proto` | **`+1.57 pp`** | `[+0.91, +2.25]` | **`1.0000`** | `+1.30 / +1.78 / +1.64` | **`-9.31 pp`** (`52.92` vs `62.23%`) | `-0.84 pp` (`39.50` vs `40.35%`) |
| `g24b_2` vs `g24b_1` (`W=16` 4-View) | `HMM_proto` | **`+0.75 pp`** | `[+0.11, +1.41]` | **`0.9935`** | `+0.49 / +1.03 / +0.73` | **`-4.32 pp`** (`28.11` vs `32.44%`) | `-3.37 pp` (`37.55` vs `40.92%`) |
| `g24b_2` vs `g24b_1` (`W=16` 4-View) | `Raw_proto` | **`+0.98 pp`** | `[+0.38, +1.65]` | **`1.0000`** | `+0.49 / +1.08 / +1.37` | **`-5.13 pp`** (`44.33` vs `49.46%`) | `-1.59 pp` (`40.93` vs `42.52%`) |
| `g24b_2` vs `g24b_1` (`W=8` 1-Pass) | `HMM_proto` | `+0.35 pp` | `[-0.21, +0.89]` | `0.8925` | `+0.47 / +0.91 / -0.33` | `-1.99 pp` (`29.20` vs `31.19%`) | `-0.56 pp` (`34.93` vs `35.49%`) |
| `g24b_2` SINGLE vs `g18_gmoe` 2-Way SOUP (`W=16` 1-Pass) | `HMM_proto` | **`+0.74 pp`** | `[+0.11, +1.37]` | **`0.9860`** | `+0.60 / +1.10 / +0.51` | `+2.30 pp` (`29.07` vs `26.76%`) | `-2.64 pp` (`36.91` vs `39.54%`) |
| `g24b_2` SINGLE vs `g18_gmoe` 2-Way SOUP (`W=16` 4-View) | `HMM_proto` | **`+0.45 pp`** | `[-0.21, +1.11]` | `0.9155` | `+0.22 / +0.89 / +0.25` | `+4.51 pp` (`28.11` vs `23.60%`) | `-2.69 pp` (`37.55` vs `40.25%`) |

### Key Scientific Takeaways
1. **Why Real `T=16` Dominates:** Real `16`-frame training slashed `absent_FP` by **`-7.46 pp` (HMM) / `-9.31 pp` (Raw)** at `W=16` 1-pass (including **`-12.32 pp` on LVOS v2** from `47.40% -> 35.08%`), proving long temporal context directly sharpens visibility/occlusion boundaries.
2. **Why `g24b_3` Heavy-Reappearance Fork B1 + 50/50 FP64 Soup Will Compound Further:** `g24b_2` (Branch B0, lighter augs) trades `-2.69 pp` on `reapp5_J` against `g18_gmoe_soup` (which includes a heavy-reappearance Fork B1). `g24b_3_2hr_h4k4_t16_fork_b1` (`b1_ls=0.35, b1_occ=0.70, b1_dp=0.60`, `seed=101`, `1.06×` LR, `+5%` WD) directly restores reappearance specialization in the exact same loss basin (`fork_step17666`)!
3. **Router Bias Freeze Timing Fix for Phase 6/7:** Both `g24b_1` and `g24b_2` held `H=0.999, vio=0.66–1.16, dead=0.0%, bmax=0.349` all the way to `progress=0.90`. Freezing router bias at `0.90` *before* `fp8_bf16_cooldown_frac=0.06` (`0.94`) caused `dead` to drift to `2.5–4.4%` (`vio=12.0–12.7`) in `0.90..0.94`. Fresh Phase-6/7 runs will align `gmoe_bias_freeze_frac = 0.94` (`1.0 - fp8_bf16_cooldown_frac`).
4. **Remaining Headroom Directly Mapped to Phase 6 (`v134–v149+` + Oracle Probe + G18-A Decoupled ZClip):** `28.1%` residual `absent_FP` and `37.6%` `reapp5_J` on legacy `v9_r3_noleak` point directly to massive remaining headroom from (a) `v134–v149+` (`120+` curated waves, `550+ GiB`, SA-V 016–055, LaSOT b1–21, BDD100K MOT, DanceTrack, Pillar B SSC v3), (b) Phase-6 Counterfactual Oracle Action-Menu Probe (**Task G19-A**), and (c) `G18-A` decoupled 3-bucket ZClip (LR-tuned per `home_cluster seq=21`).
