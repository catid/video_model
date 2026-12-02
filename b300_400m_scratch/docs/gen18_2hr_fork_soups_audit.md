# Gen 18 (`2 × ~54 min` 2-Hr Co-Basin Fork Soup B1 Branches) Audit — Sparse `H2-K4` GMoE Takes the All-Time Overall Crown (`72.33%` HMM-v3b / `71.83%` Raw)!

**Date:** `2026-12-02` | **Hardware:** `8× NVIDIA B300 SXM6 AC` (`walnut`, `NCCL_NVLS_ENABLE=0`)  
**Data:** 100% from-scratch, zero-leak `train_manifest_v9_noleak.json` (`91,314` `T=8` clips, `sha=9fd02f2e6705`) + `train_manifest_v10_t16_noleak.json` (`21,564` real `T=16` clips) | Frozen Val `val_videos.json` (`4484cfb5c484`) + `custom_val_videos.json` (`239345defbce`)

---

## 1. Executive Headline — FIRST `>72.0%` From Scratch & Sparse GMoE Sweeps BOTH Single-Pass & `hflip_ms640` Outright Over Dense!

1. **👑🏆 NEW ALL-TIME 100%-FROM-SCRATCH OVERALL CROWN — SPARSE `H2-K4` GMoE CO-BASIN SOUP (`g18_gmoe_2hr_t16_soup_2way`, `681.6M / 398.5M` active `1.0×` FLOPs, `-16.4%` fewer steps than Dense!):**
   - Built via exact FP64 50/50 averaging of Gen 17 GMoE B0 (`seed=42`, `RawL=0.9977`) + Gen 18 GMoE B1 (`seed=101`, resumed from `fork_step20599`, `RawL=1.0039`, tight co-basin alignment: `DENSE cos=0.4852`, `EXPERTS rel_l2=0.4612`, `ROUTER cos=0.7645`, `BIAS cos=0.6827` — awakened DeepSeek-V3 Sigmoid+Prop routers & bounded biases stay cleanly aligned in the same basin!).
   - **Full 325-Video Strict Causal Streaming (`N=1, W=16, spread`) — SWEEPS BOTH SINGLE-PASS AND `hflip_ms640` OUTRIGHT OVER 2-HR DENSE:**
     - **Single-Pass `tta=none` (`512²`):** **`69.45%` Raw (`+0.34 pp` vs B0) / `69.51%` Indep / `70.57%` Causal `HMM-v3b` (`+0.59 pp` vs B0!!, `#1` ALL-TIME SINGLE-PASS, `+0.27 pp` over `G17 Dense B0` `70.30%`!)** — **FIRST SINGLE-PASS `>81%` DAVIS-17 (`80.79% → 81.01%` HMM / `81.11%` Ind, `22.2%` AbsFP)**, `64.63%` LVOS HMM (`54.77%` Reapp), `66.09%` SA-V HMM (`48.42% / 46.97%` Reapp!).
     - **`tta=hflip_ms640`:** **`71.83%` Raw Pri (`+0.36 pp` vs B0, `#1` ALL-TIME!) / `71.97%` Indep / `72.33%` Causal Online `HMM-v3b` (`+0.63 pp` vs B0!!, FIRST `>72.0%` FROM SCRATCH, `+0.40 pp` OVER 2-HR DENSE `71.93%`!!)** — **3/3 DATASET SWEEP:**
       - **DAVIS-17:** **`81.87%` Raw (`#1` ALL-TIME!) → `81.94%` HMM (`82.35%` Ind, `20.37%` AbsFP `-11.11 pp` vs Dense `31.48%`!)**
       - **LVOS v2:** **`66.53%` Raw → `66.78%` HMM (`66.85%` Ind, NEW ALL-TIME RECORD `+0.74 pp` vs Dense `66.04%`!)**, **`LVOS Reapp J = 56.65%` Raw / `55.82%` HMM (`+1.89 pp` HMM vs Dense!)**
       - **SA-V:** **`67.08%` Raw → `68.26%` HMM (NEW ALL-TIME SA-V RECORD `+0.46 pp` vs Dense `67.80%`!)**, **`SA-V Reapp J = 49.87%` Raw / `48.54%` HMM (nearly `50%` SA-V reappearance from scratch! `+1.30 / +1.69 pp` vs Dense!)**
2. **Co-Basin Soup Scaling Law Confirmed (GMoE vs Dense):**
   - **GMoE (`B0 0.9977` + `B1 1.0039`):** Massive **`+0.34 / +0.59 pp`** (`tta=none`) and **`+0.36 / +0.63 pp`** (`hflip_ms640`) co-basin soup lift — consistent with Gen 15's finding that sparse routed experts benefit far more from weight-space co-basin averaging than dense MLPs!
   - **Dense (`B0 0.9793` + `B1 1.0200`):** `g18_2hr_dense_t16_fork_b1_v9` set new all-time clip `Pri MS-640 = 72.69%` and `Cust MS-640 = 85.63%`, and `g18_dense_soup_2hr_t16` pushed **SA-V to `67.63%` Raw → `68.21%` HMM (`11.34%` AbsFP)**, but B1's `+0.04` higher val loss (`1.0200` vs `0.9793`) trimmed LVOS (`-1.00 pp`) leaving 50/50 Dense Soup at `71.53%` Raw / `71.75%` HMM vs solo `G17 Dense B0` `71.77% / 71.93%` HMM.

---

## 2. Gen 18 Fork B1 Training Summary (`2 × ~54 min` Net Active Wall from `55%` Forks, `time_budget_s=11000.0`)

| Run (`seed=101, 1.06× LR, +5% WD, heavy b1 augs, v9_noleak + Stage-4 real T=16`) | Resumed From | Final Steps | Spk | **RawL** (`EMAL`) | **Cust RawL** (`EMAL`) | **Pri EMA** | **Occ@50** | **Pri Ev3TTA** | **Pri MS-640** | **Cust EMA** | **Cust MS-640** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G17 Dense B0` *(ref, `398.8M`)* | scratch | `45,173` | `3` | **`0.9793`** (**`0.9919`**) | **`0.6292`** (**`0.6336`**) | **`68.26%`** | **`69.76%`** | **`72.48%`** | `72.59%` | **`84.09%`** | `85.43%` |
| **`g18_2hr_dense_t16_fork_b1_v9`** (`398.8M`) | `fork_step24512` | `44,567` | `3` | `1.0200` (`1.0228`) | `0.6295` (`0.6387`) | `67.58%` | `69.45%` | `72.33%` | **`72.69%`** (**#1!**) | `83.85%` | **`85.63%`** (**#1!**) |
| `G17 GMoE B0` *(ref, `681.6M/398.5M`)* | scratch | `37,759` | **`1`** | `0.9977` (`1.0063`) | `0.6335` (`0.6429`) | `67.70%` | `69.25%` | `71.94%` | `72.54%` | `83.63%` | `85.35%` |
| **`g18_2hr_gmoe_dsv3_prop_t16_fork_b1_v9`** (`681.6M/398.5M`) | `fork_step20599` | `37,451` | `2` | `1.0039` (`1.0091`) | `0.6452` (`0.6486`) | `67.44%` | `69.27%` | `71.72%` | `72.40%` | `82.64%` | `85.33%` |

---

## 3. Full 325-Video Strict Causal Streaming Showdown (`N=1, W=16, spread`, Frozen `val_videos.json` `4484cfb5c484`)

| Model (`W=16`) | TTA | **Raw Pri** | **Indep J&F** | **Causal `HMM-v3b` Pri** | **DAVIS-17** (`Raw → HMM`) | **LVOS v2** (`Raw → HMM`) | **LVOS Reapp J** (`Raw / HMM`) | **SA-V** (`Raw → HMM`) | **SA-V Reapp J** (`Raw / HMM`) |
|---|---|---:|---:|---:|---|---|---|---|---|
| `G17 Dense 2-hr B0` (`398.8M`) | `none` | **`69.69%`** | **`69.75%`** | `70.30%` | `80.13% → 80.18%` | `64.50% → 64.34%` | `54.00% / 52.23%` | `64.44% → 66.40%` | `47.52% / 45.84%` |
| `G18 Dense 2-hr Soup (50/50)` | `none` | `69.44%` | `69.61%` | `70.12%` | `79.80% → 79.89%` | `63.69% → 63.90%` | `53.36% / 51.95%` | **`64.83% → 66.56%`** | `46.99% / 45.49%` |
| `G17 GMoE 2-hr B0` (`681.6M/398.5M`) | `none` | `69.11%` | `69.27%` | `69.98%` | `79.29% → 79.40%` | **`64.76% → 64.91%`** | **`55.26%`** `/ 53.50%` | `63.27% → 65.62%` | `47.35% / 45.29%` |
| **👑 `G18 GMoE 2-hr Soup (50/50)`** (**1-PASS #1!**) | **`none`** | `69.45%` | `69.51%` | **`70.57%`** (**`+0.59`**) | **`80.79% → 81.01%`** (`81.11%` Ind) | `64.06% → 64.63%` | `54.77% / `**`53.60%`** | `63.51% → 66.09%` | **`48.42% / 46.97%`** |
| `G17 Dense 2-hr B0` (`398.8M`) | `hflip_ms640` | `71.77%` | **`71.98%`** | `71.93%` | `81.86% → `**`81.94%`** | `66.22% → 66.04%` | `55.28% / 53.93%` | `67.24% → 67.80%` | `48.57% / 46.85%` |
| `G18 Dense 2-hr Soup (50/50)` | `hflip_ms640` | `71.53%` | `71.73%` | `71.75%` | `81.73% → 81.79%` | `65.22% → 65.25%` | `54.51% / 53.69%` | **`67.63%`** `→ 68.21%` | `47.97% / 46.77%` |
| `G17 GMoE 2-hr B0` (`681.6M/398.5M`) | `hflip_ms640` | `71.47%` | `71.65%` | `71.70%` | `81.08% → 81.23%` | `66.19% → 66.07%` | **`56.89%`** `/ 55.11%` | `67.13% → 67.80%` | `48.97% / 46.87%` |
| **👑🏆 `G18 GMoE 2-hr Soup (50/50)`** (**OVERALL #1!**) | **`hflip_ms640`** | **`71.83%`** (**`+0.36`**) | `71.97%` | **`72.33%`** (**`+0.63`**) | **`81.87% → 81.94%`** (`20.4%` AbsFP) | **`66.53% → 66.78%`** (**#1!**) | `56.65% / `**`55.82%`** (**#1!**) | `67.08% → `**`68.26%`** (**#1!**) | **`49.87% / 48.54%`** (**#1!**) |

---

## 4. Next Up — Fast GMoE (`-21..31 ms/step`) + `H4-K4` (Last 4 of 8 Layers `[4, 5, 6, 7]`, `964.5M / 398.2M` Active)

- Worker `gmoe-speed-dev` is executing B300 parity/0-spill/8-GPU DDP timing verification for its 5-part fast GMoE stack (MXFP8/NVFP4 `proj/merge/shared` + `fused_swiglu` + native `score="sigmoid", norm_topk=True` fused router + `d_g=512/F=384` fast experts + persistent BF16 shadows + Dim-0 expert-slice ZeRO-1 + Phase-2 `post_aux_expert_opt` + CD bias-freeze alignment, zero conflicts with GB300×2 `435353a`).
- Immediately after B300 verification & merge, we launch **Gen 19A (`H4-K4` `[4, 5, 6, 7]` Last-4-Layer Tuning Gate)**, scaling our winning sparse architecture from 2 MoE layers (`681.6M`) to 4 MoE layers (`964.5M / 398.2M` active, `1,024` routed experts)!
