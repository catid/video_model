# Gen 17 (`2 × 2-Hr` Power-Lines Scale-Up: Dense vs Cured Awakened `H2-K4` GMoE + Stage-4 Real `T=16`) Audit

**Date:** `2026-12-02` | **Hardware:** `8× NVIDIA B300 SXM6 AC` (`walnut`, `NCCL_NVLS_ENABLE=0`, `986–1,037 W` sustained)  
**Data:** 100% from-scratch, zero-leak `train_manifest_v9_noleak.json` (`91,314` `T=8` clips, `sha=9fd02f2e6705`) + `train_manifest_v10_t16_noleak.json` (`21,564` real `T=16` clips) | Frozen Val `val_videos.json` (`4484cfb5c484`) + `custom_val_videos.json` (`239345defbce`)

---

## 1. Executive Headline — `71.98%` Indep / `71.93%` HMM-v3b From Scratch + First Single-Pass `>70%` + Textbook Cured GMoE!

1. **👑🏆 ALL-TIME FROM-SCRATCH 325-VIDEO STRICT CAUSAL STREAMING RECORD (`g17_2hr_dense_slimb_ic2_t16_sm103`, `398.8M`, `N=1, W=16`):**
   - **FIRST SINGLE-PASS (`512² tta=none`) `>70.0%` FROM SCRATCH:** **`69.69%` Raw Pri (`+1.85 pp`!) / `69.75%` Indep / `70.30%` Causal `HMM-v3b` (`+1.83 pp`!)** — **matching Gen 15's `4×`-TTA `hflip_ms640` all-time record (`70.30%`) in a SINGLE `512²` forward pass!** First single-pass `>80%` DAVIS-17 (`80.13% / 80.18%` HMM), `64.50%` LVOS v2, `64.44% → 66.40%` HMM SA-V (`47.52%` SA-V Reapp J).
   - **`tta=hflip_ms640` (`W=16`):** **`71.77%` Raw Pri (`+1.47 pp`!) / `71.98%` Indep (`+1.45 pp`!) / `71.93%` Causal `HMM-v3b` (`+1.47 pp`!)** — **3/3 Dataset All-Time Sweep:** **`81.86% / 82.36% → 81.94% / 82.44%` HMM DAVIS-17 (`flk=6.50%`)**, **`66.22% / 66.34%` LVOS v2 (`flk=9.84%` HMM)**, **`67.24% → 67.80%` HMM SA-V (`48.57%` Reapp J `+2.06 pp`!, `12.76%` AbsFP, `10.24%` flk)**.
   - **FIRST SUB-`1.00` VALIDATION LOSS FROM SCRATCH:** **`0.9793` Raw / `0.9919` EMA** (`-0.0403` / `-0.0375` nats vs 1-hr `G15 Dense T16`), **`0.6292` Cust RawL**, **`68.26%` PriEMA (`+2.35 pp`!)**, **`72.59%` Pri MS-640 (`+2.08 pp`!)**, **`84.09%` Cust EMA (first `>84%`!)**, **`85.43%` Cust MS-640**.
2. **🔥🏆 TEXTBOOK CURED AWAKENED `H2-K4` SPARSE GMoE (`g17_2hr_h2k4_dsv3_sigmoid_prop_t16_sm103`, `681.6M / 398.5M` active `1.0×` FLOPs, `-16.4%` fewer steps, ONLY `1` spike!):**
   - **Zero-Sum Bounded Proportional Bias (`bias_mode="prop", u=0.12, clip=0.40`) Completely Cured Gen 16B's `sign`-Mode Drift (`bmax = 23.66 → 0.281`, `84×` reduction!):** Held **`dead = 0.0%`**, **`vio = 0.73–1.29`** (`5–8×` cleaner load balance!), and **`pmax = 0.65–0.77` (wide awake)** across all 90% of training (`L5: [-0.262, +0.281], mean=+0.022`; `L7: [-0.270, +0.114], mean=-0.026`; zero ceiling saturation!).
   - **Sub-`1.00` Raw Val Loss (`0.9977` Raw / `1.0063` EMA) & `0.05 pp` Dead-Heat Tie on Pri MS-640 (`72.54%` vs `72.59%`)!**
   - **Full 325-Video Strict Streaming (`W=16`) — ALL-TIME REAPPEARANCE KING ACROSS BOTH LONG-VIDEO BENCHMARKS:**
     - **Single-Pass `tta=none`:** **`69.11%` Raw / `69.27%` Indep / `69.98%` Causal `HMM-v3b`** — **OUTRIGHT BEAT 2-HR DENSE ON `LVOS v2` (`64.76% → 64.91%` HMM, `+0.57 pp`!), `LVOS Reappear J` (`55.26% / 53.50%`, `+1.27 pp`!), AND `SA-V Flicker` (`11.12%` vs `12.27%`)!**
     - **`tta=hflip_ms640`:** **`71.47%` Raw / `71.65%` Indep / `71.70%` Causal `HMM-v3b`** (`-0.23 pp` HMM behind Dense despite `-16.4%` fewer steps!) — **NEW ALL-TIME `LVOS v2 Reappear J` RECORD (`56.89%` Raw `+1.61 pp` / `55.11%` HMM `+1.18 pp`!)**, **NEW ALL-TIME `SA-V Reappear J` RECORD (`48.97%` Raw `+0.40 pp`!)**, **EXACT `67.80%` SA-V HMM TIE**, **OUTRIGHT `66.07%` LVOS HMM WIN**, and **`22.22%` DAVIS Absent FP (`-9.26 pp` lower than Dense `31.48%`!)**.

---

## 2. Gen 17 `2 × 7,200 s` Training & Clip-Eval Summary (`v9_noleak` + `v10_t16_noleak`, `sm_103` 5-Pack)

| Run (`Power-Lines 2-hr LR/WD`, `6%` BF16 CD, `78%` `512²` incl. `20%` `T=16`) | Steps (`Clips`) | Wall (`s`) | VRAM | Spk | **RawL** (`EMAL`) | **Cust RawL** (`EMAL`) | **Pri EMA** | **Occ@50** | **Pri Ev3TTA** | **Pri MS-640** | **Cust EMA** | **Cust MS-640** | Fork (`55%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `G15 Dense 1-hr T16` *(ref, `398.8M`)* | `22,537` (`1.567M`) | `3,637` | `56.0G` | `0` | `1.0196` (`1.0294`) | — | `65.91%` | `67.44%` | `70.04%` | `70.51%` | `82.86%` | `84.91%` | — |
| `G16B DSV3-Sig 1-hr T16` *(ref, `681.6M/398.5M`)* | `19,241` (`1.214M`) | `3,678` | `76.5G` | `1` | `1.0189` (`1.0263`) | `0.6413` (`0.6468`) | `65.55%` | `67.28%` | `69.94%` | `70.47%` | `83.12%` | `85.06%` | `fork_step10490` |
| **🏆 `g17_2hr_dense_slimb_ic2_t16_sm103`** (`398.8M`) | **`45,173`** (`2.766M`) | `7,176` | `64.6G` | `3` | **`0.9793`** (**`0.9919`**) | **`0.6292`** (**`0.6336`**) | **`68.26%`** | **`69.76%`** | **`72.48%`** | **`72.59%`** | **`84.09%`** | **`85.43%`** | `fork_step24512` |
| **🔥 `g17_2hr_h2k4_dsv3_sigmoid_prop_t16_sm103`** (`681.6M/398.5M`) | `37,759` (`2.343M`, `-15.3%`) | `7,149` | `76.5G` | **`1`** | **`0.9977`** (`1.0063`) | `0.6335` (`0.6429`) | `67.70%` | `69.25%` | `71.94%` | **`72.54%`** | `83.63%` | **`85.35%`** | `fork_step20599` |

---

## 3. Gen 17 Full 325-Video Strict Causal Streaming Showdown (`N=1, W=16, spread`, Frozen `val_videos.json` `4484cfb5c484`)

| Model (`W=16`) | TTA | **Raw Pri** | **Indep J&F** | **Causal `HMM-v3b` Pri** | **DAVIS-17** (`Raw → HMM`) | **LVOS v2** (`Raw → HMM`) | **LVOS Reapp J** (`Raw / HMM`) | **SA-V** (`Raw → HMM`) | **SA-V Reapp J** | **SA-V AbsFP** (`Raw → HMM`) |
|---|---|---:|---:|---:|---|---|---|---|---:|---|
| `G15 Dense 1-hr T16` *(prev `none` #1)* | `none` | `67.84%` | `67.98%` | `68.47%` | `77.98% → 77.79%` | `63.05% → 62.96%` | `52.85% / 50.78%` | `62.49% → 64.66%` | `45.31%` | `29.91% → 16.47%` |
| `G16B H2-K4 DSV3-Sig 1-hr T16` | `none` | `67.37%` | `67.44%` | `68.23%` | `78.03% → 78.08%` | `62.05% → 62.19%` | `53.53% / 51.75%` | `62.02% → 64.41%` | `45.23%` | `30.47% → 16.57%` |
| **🏆 `G17 Dense 2-hr T16`** (`398.8M`) | `none` | **`69.69%`** | **`69.75%`** | **`70.30%`** | **`80.13% → 80.18%`** | `64.50% → 64.34%` | `54.00% / 52.23%` | **`64.44% → 66.40%`** | **`47.52%`** | `27.23% → `**`15.17%`** |
| **🔥 `G17 H2-K4 DSV3-SigProp 2-hr T16`** | `none` | `69.11%` | `69.27%` | **`69.98%`** | `79.29% → 79.40%` | **`64.76% → 64.91%`** | **`55.26% / 53.50%`** | `63.27% → 65.62%` | `47.35%` | `32.28% → 18.58%` |
| `G15 Dense 1-hr T16` *(prev overall #1)* | `hflip_ms640` | `70.30%` | `70.53%` | `70.46%` | `79.94% → 80.02%` | `65.51% → 65.06%` | `55.45% / 53.78%` | `65.46% → 66.29%` | `46.51%` | `21.96% → 13.63%` |
| **👑 `G17 Dense 2-hr T16`** (**ALL-TIME #1!**) | **`hflip_ms640`** | **`71.77%`** | **`71.98%`** | **`71.93%`** | **`81.86% → 81.94%`** (`82.44%` Ind) | **`66.22%`** `→ 66.04%` | `55.28% / 53.93%` | **`67.24% → 67.80%`** | `48.57%` | `19.09% → `**`12.76%`** |
| **🔥 `G17 H2-K4 DSV3-SigProp 2-hr T16`** | **`hflip_ms640`** | **`71.47%`** | **`71.65%`** | **`71.70%`** | `81.08% → 81.23%` (`22.2%` AbsFP) | `66.19% → `**`66.07%`** | **`56.89% / 55.11%`** (**#1!**) | `67.13% → `**`67.80%`** | **`48.97%`** (**#1!**) | `21.87% → 14.45%` |

---

## 4. Launched Next Campaign — Gen 18 (`2 × ~54 min` 2-Hr Co-Basin Fork B1 Branches for Dense & Awakened `H2-K4` GMoE)

Spec: [`results_vos/specs/gen18_2hr_fork_soups_dense_and_gmoe.json`](../results_vos/specs/gen18_2hr_fork_soups_dense_and_gmoe.json) (live on all 8× B300s, `~1 hr 50 min` total):
- Resumes both Gen 17 `55%` pre-decay forks (`fork_step24512` Dense & `fork_step20599` Awakened GMoE) with `seed=101`, `1.06×` LR (`0.0229`), `+5%` WD (conserving `w_eq`), heavy long-horizon/reappearance augs (`b1_ls=0.35, b1_occ=0.70, b1_dp=0.60`), and `time_budget_s=11000.0` (`self_calibrate_budget=7200.0`) wall guard.
- Builds **`1.0×`-inference 2-Way FP64 Co-Basin Soups** for BOTH 2-hr Dense (targeting **`72.3–72.6%+`**) and 2-hr Awakened `H2-K4` Sparse GMoE (where Gen 15 proved **`4.6×` larger co-basin soup lift `+0.46 pp`** → targeting **`72.1%+`** Sparse GMoE outright!) — plus dual-teacher (`Dense Soup + GMoE Soup`) ensembling for `73%+` from scratch & elite `128M` student distillation.
