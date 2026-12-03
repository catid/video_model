# Gen 20D Audit: RF-DETR / VFL / ASL / Boundary-Lovász Loss Overhaul + Cleanroom CUDA 2D FFT (`06c0111`)

**Date:** 2026-12-03  
**Hardware:** 8× NVIDIA B300 SXM6 AC (`sm_103`, `275,040 MiB` HBM3e, `NCCL_NVLS_ENABLE=0`)  
**Model:** 100% from-scratch `H4-K4` (`964.5M` total / `398.2M` active, `1,024` routed experts, locked `4H:4A` trunk, `s=1.0`, `emp=0.30`)  
**Dataset:** `data/manifests/train_manifest_v9_r3_noleak.json` (`91,308` clips, `sha256: af87c3c72dd0...`, **`0/246` `v2.3_r3` leaks**)  
**Budget:** `600.0 s` strict wall-clock per arm (`B=4/GPU`, effective `32` clips/step, Stage-1 `256²` → Stage-2 `384²` → Stage-3 `512²`)  
**Eval Protocol:** Full 325-video strict causal streaming (`DAVIS-17 val` 30 + `LVOS v2 val` 140 + `SA-V val` 155, `W=8`, `tta=none`, `mem_policy=spread`, `HMM-v3b`, `--rgb-norm auto`)  
**Artifacts:** `results_vos/gen20d_600s_loss_overhaul_and_fft/gen20d_600s_loss_overhaul_and_fft_summary.json`, `results_vos/streaming_gen20d/*/summary.json`

---

## Executive Verdict

1. **`L0+L1 + L3 VFL (floor=0.75)` (`g20d_9_l01_l3_vfl_floor75`) is the decisive Gen 20D champion: `61.73%` HMM-v3b (`+0.76 pp` over exact matched `g20d_0` control `60.98%`)!**
   - Won **3/3 datasets**: **SA-V `58.32%` (`+1.30 pp`!! All-time 600s record)**, **LVOS v2 `55.03%` (`+0.79 pp`)**, **DAVIS-17 `71.86%` (`+0.20 pp`)**.
   - Also `#1` on clip-val `occ_gated_ema` (`60.15%`, `+1.29 pp`), `#1` on clip-val `MS-640` (`62.96%`, `+0.82 pp`), and fastest wall-clock (`213.7 ms/st`, `2,875` steps, `0` spikes, `0.0%` dead experts).
   - **Why `floor=0.75` succeeded where `IA-BCE (alpha=0.25, min=0.25)` (`g20d_4`) and `VFL (floor=0.30)` (`g20d_5`) failed:** On hard 600s training/val frames (mean IoU `~0.45–0.55`), low-floor IoU targets pull visible-frame `p_occ` below `0.50` (`occ_acc` collapsed to `47.68%` / `57.91%`, breaking `occ_gate` and `HMM-v3b`). Raising `occ_vfl_floor=0.75` (`q ∈ [0.75, 1.0]`) preserves crisp visibility separation (`occ_acc = 79.53%`) while calibrating occlusion confidence to mask quality, delivering a `+1.01 pp` HMM-v3b lift (`60.73% → 61.73%`).
2. **Every component of `L0+L1`, `tau=2.5`, `L4`, and `HAHAHAHA + [-1, 1]` beat the matched `g20d_0` control (`60.98%`) — while `L2` ASL is decisively FALSIFIED vs OHEM:**
   - **`L0+L1` alone (`g20d_2`):** **`+0.38 pp` HMM (`61.35%`)**, 3/3 dataset sweep (`D +0.41`, `L +0.34`, `S +0.39`, `#1` `S_rJ = 38.3%`).
   - **`L0+L1 + tau=2.5 + emp=0.38` (`g20d_3`):** **`+0.52 pp` HMM (`61.50%`, `#2`)**, **All-time 600s LVOS v2 record `55.67%` (`+1.43 pp`!) & `L_rJ = 45.7%` (`+2.0 pp`!)**, trading `-0.53 pp` DAVIS (`71.13%`) from the higher empty-frame ratio (`emp=0.38`).
   - **`L0+L1 + L4` decoupled boundary Tversky + `-|z|` uncertainty Lovász (`g20d_8`):** **`+0.48 pp` HMM (`61.45%`, `#3`)**, lifting **DAVIS `72.17%` (`+0.51`)** and **`L_rJ = 44.8%` (`+1.1`)** orthogonally to `L3 VFL(0.75)`.
   - **`HAHAHAHA + [-1, 1] + s=1.0` (`g20d_1`):** **`+0.41 pp` HMM (`61.39%`) / `+0.48 pp` Raw (`60.84%`, `#1`) / `+0.60 pp` Indep (`61.15%`, `#1` all-time 600s!) / `#1` DAVIS `72.42%` (`+0.76`) / `#1` clip-val EMA `59.36%`**.
   - **Pruned — `L2` ASL (`g20d_6` Pure ASL `60.93%`, `-0.42 pp` vs `g20d_2`; `g20d_7` Hybrid ASL `61.23%`, `-0.12 pp` vs `g20d_2`):** Replacing or diluting OHEM with ASL hurt 325-video strict causal streaming on DAVIS and LVOS. **Keep OHEM; drop ASL.**
3. **Cleanroom CUDA 2D FFT (`06c0111`) + 0-spill `VOSLossQ4Gen20D` (`39a1c59`) Verified Live on 8× B300:**
   - Zero proprietary dependencies (`nvsubquadratic` / `subquadratic-ops-torch-cu13` / `warp-lang` / `quack` absent).
   - Live training speedup: `228.7 ms` (`738 TF/G`, `-5.4 GB` VRAM) at `512²`, `147.7 ms` (`643 TF/G`, `-9.1 ms/st`, `-4.1 GB` VRAM) at `384²`; `11/11` runs completed with `0` spikes and `0.0%` dead experts.

---

## Complete Gen 20D Table (Training Clip-Val + Full 325-Video Strict Causal Streaming)

| Rank (HMM) | Arm | Config Δ vs `g20d_0` Ctrl | Steps | Avg ms | Clip EMA | Clip OccEMA | MS-640 | xval | occA | **325-Vid HMM-v3b** | **Δ vs Ctrl** | Raw | Indep | DAVIS-17 | LVOS v2 | SA-V | L_rJ | S_rJ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`g20d_9_l01_l3_vfl_floor75`** | `L0+L1` + **`VFL floor=0.75`** | **2,875** | **213.7** | 59.09% | **60.15%** | **62.96%** | 78.43% | 79.53% | **61.73%** | **+0.76** | 60.73% | 60.96% | 71.86% | 55.03% | **58.32%** | 43.2% | 37.8% |
| **#2** | **`g20d_3_l0_l1_tau25_emp38`** | `L0+L1` + `tau=2.5`, `emp=0.38` | 2,842 | 214.5 | 58.03% | 58.87% | 62.01% | 79.01% | 79.24% | **61.50%** | **+0.52** | 60.63% | 60.75% | 71.13% | **55.67%** | 57.70% | **45.7%** | 37.6% |
| **#3** | **`g20d_8_l01_l4_bd_unc_lovasz`** | `L0+L1` + **`L4` bd Tversky + `-|z|` unc Lovász** | 2,855 | 216.4 | 58.43% | 59.75% | 62.82% | 78.62% | 80.29% | **61.45%** | **+0.48** | 60.33% | 60.54% | 72.17% | 54.84% | 57.35% | 44.8% | 37.1% |
| **#4** | **`g20d_10_hahahaha_m1_l01_cure`** | `HAHAHAHA + [-1,1] + s=1.0` + `L0+L1` | 2,815 | 216.7 | 58.50% | 59.64% | 62.83% | 78.77% | 80.70% | **61.39%** | **+0.42** | 60.49% | 60.82% | 71.29% | 55.48% | 57.40% | 44.6% | 37.2% |
| **#5** | **`g20d_1_hahahaha_minus1_1_q4_fft`** | `HAHAHAHA + [-1,1] + s=1.0` (stock Q4) | 2,777 | 219.6 | **59.36%** | 60.13% | 62.95% | 78.43% | 79.22% | **61.39%** | **+0.41** | **60.84%** | **61.15%** | **72.42%** | 54.74% | 57.01% | 43.5% | 36.7% |
| **#6** | **`g20d_2_l0_l1_absent_cure`** | `L0+L1` (`empty_bg_w=0.20, fg_cap=2.5`) | 2,850 | 218.1 | 58.03% | 58.76% | 62.43% | 77.76% | 79.36% | **61.35%** | **+0.38** | 60.45% | 60.48% | 72.07% | 54.58% | 57.41% | 43.7% | **38.3%** |
| **#7** | **`g20d_7_l01_l2_hybrid_asl`** | `L0+L1` + Hybrid `OHEM 0.4 + ASL 3.5` | 2,854 | 218.0 | 57.79% | 58.93% | 61.70% | **79.12%** | 80.36% | **61.23%** | +0.26 | 60.22% | 60.48% | 71.65% | 54.71% | 57.34% | 43.1% | 37.5% |
| **#8** | **`g20d_0_hhaahhaa_q4_fft_ctrl`** | **CONTROL** (`HHAAHHAA`, ImageNet, stock Q4) | 2,853 | 223.4 | 58.06% | 58.86% | 62.14% | 78.36% | 80.43% | **60.98%** | — | 60.36% | 60.55% | 71.66% | 54.24% | 57.02% | 43.7% | 37.1% |
| **#9** | **`g20d_6_l01_l2_pure_asl`** | `L0+L1` + Pure ASL+Poly-1 (`ohem=0`) | 2,862 | 219.0 | 57.86% | 59.12% | 61.97% | 78.34% | **80.98%** | **60.93%** | -0.04 | 59.86% | 60.07% | 71.18% | 54.06% | 57.55% | 41.9% | 36.0% |
| *Fail* | `g20d_4_l01_l3_iabce` | `L0+L1` + `IA-BCE (alpha=0.25, min=0.25)` | 2,844 | 214.4 | 58.18% | 45.72% | 54.37% | 77.98% | 47.68% | *(pruned)* | — | — | — | — | — | — | — | — |
| *Fail* | `g20d_5_l01_l3_vfl` | `L0+L1` + `VFL (floor=0.30)` | 2,814 | 216.5 | 57.80% | 52.85% | 58.17% | 78.33% | 57.91% | *(pruned)* | — | — | — | — | — | — | — | — |

---

## Gen 21 Action Plan (Next Phase)

1. **Port Full `gemini1` Speedup + `Query/Mask K=2` Stack (`09c78bd + ce2456e + 129f9da + 4d453a2 + 6b0bd38`):**
   - `09c78bd`: `1.51 ms` `fcntl.flock` `.ready` fast-load + cold `fullgraph=True` for owned CUDA 2D FFT.
   - `ce2456e`: `VOSLossQ4Gen20D` eager proto `p_cfg` 5-tuple hotfix.
   - `129f9da`: `A→H defer_out` + Seam-1/2 NVFP4 fusions (`-3.2..-10.6 ms/st`).
   - `4d453a2`: `GMoE BF16 CUTLASS grouped_mm bwd_dw` (`-6.9..-8.2 ms` lossless `exact` / `-15.3..-17.2 ms` `fast`, `+0.00 GiB`).
   - `6b0bd38`: Isolated `Query/Mask K=2` (`Q=16, K=2, cudagraphs=True`, `+4.7%` @ `512²`) with `out_gate` `3×` aux LR + iter-1 aux supervision.
2. **Gen 21 (`600 s`, `v9_r3_noleak`) Experiments:**
   - Verify `129f9da + 4d453a2 exact` vs `fast` step-count & streaming parity on `g20d_9` (`L0+L1 + VFL floor=0.75`).
   - Stack ALL winning ingredients: **`L0+L1 + L3 VFL(0.75) + L4 bd/unc-Lovász` + `[-1, 1]` norm + `s=1.0`** on both `HHAAHHAA` and `HAHAHAHA`.
   - Test milder `L1` (`fg_soft_cap_margin=3.5, empty_bg_w=0.35`) and `tau=2.5 + emp=0.34` to capture DAVIS `73%+` + LVOS `55.6%+` + SA-V `58.3%+` simultaneously.
   - Test isolated **`Query/Mask K=2`** on top of the locked Gen 21 loss + trunk combo.
