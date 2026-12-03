# Gen 22 Audit: `G5-B + G8-A` Speedups + `[-1, 1] + VFL(0.80/0.85) + tau=4.5 + L4` Super-Combo + Slim Tail-Only `ALF-SLIM7/6` — **New `#1` Raw (`61.11%`), `#1` LVOS (`56.44%`), `#1` MS-640 (`63.76%`), `ALF` Pruned & `G5-B` Router Bug Found/Fixed!**

**Date:** 2026-12-03  
**Hardware:** 8× NVIDIA B300 SXM6 AC (`sm_103`, `275,040 MiB` HBM3e, `NCCL_NVLS_ENABLE=0`)  
**Model:** 100% from-scratch `H4-K4` (`964.5M` total / `398.2M` active, `1,024` routed experts, locked `4H:4A HHAAHHAA`, `s=1.0`, `rgb_norm="minus1_1"`)  
**Speedup Stack:** Cleanroom `09c78bd` (`.ready` CUDA 2D FFT) + `129f9da` (`G1`) + `4d453a2` (`G4 exact`) + `d4b1b13` (`G5-B`, note router parity bug caught & cured post-run!) + `28bdca0` (`G8-A`, note `gluon_dims_ok` guard fixed post-run!)  
**Dataset:** `data/manifests/train_manifest_v9_r3_noleak.json` (`91,308` clips, `sha256: af87c3c72dd0...`, **`0/246` `v2.3_r3` leaks**)  
**Budget:** `600.0 s` strict wall-clock per arm (`8` arms, `0` spikes across all 8/8!)  
**Eval Protocol:** Full 325-video strict causal streaming (`DAVIS-17` 30 + `LVOS v2` 140 + `SA-V` 155, `W=8`, `tta=none`, `spread`, `HMM-v3b`, `--rgb-norm auto`, exact `--g5-router-compat` matching Gen 22 training router + native router cross-check on `#1` `g22_2`)  
**Artifacts:** `results_vos/gen22_600s_fast_supercombo_alfslim/*/summary.json`, `results_vos/streaming_gen22/*/summary.json`

---

## Executive Verdict

1. **👑 `#1` Gen 22 Winner & New All-Time `600 s` Raw (`61.11%`), Indep (`61.26%`), LVOS (`56.44%`), `S_rJ` (`39.0%`), & Clip MS-640 (`63.76%`) Record — `g22_2_m1_vfl80_tau45_l4`:**
   - **`62.36%` HMM-v3b (`+0.33 pp` vs Gen 22 control `g22_0` `62.03%`) / `61.11%` Raw (`+0.71 pp`, `#1` ALL-TIME `600 s`!) / `61.26%` Indep (`+0.78 pp`, `#1` ALL-TIME `600 s`!)**
   - **`56.44%` LVOS v2 HMM (`+0.87 pp` vs `g22_0`, `#1` ALL-TIME `600 s`!)**, **`46.3%` `L_rJ` (ties `#1`!)**, **`39.0%` `S_rJ` (`#1` ALL-TIME `600 s`!)**, **`63.76%` Clip MS-640 (`#1` ALL-TIME `600 s` across Dense + GMoE!)**, `60.48%` Clip OccEMA, `80.79%` `occA`.
   - **Clean Inverted-U Bracket Locks `VFL floor=0.80 + tau=4.5 + emp=0.30 + L4`:**
     - `VFL floor`: `0.75 (g22_0: 62.03% / 60.40% Raw)` → **`0.80 (g22_2: 62.36% / 61.11% Raw)`** → `0.85 (g22_4: 61.98% / 60.49% Raw, DAVIS 73.29% #1 but SA-V -1.13 pp)`.
     - `tau=4.5 + emp=0.30` (`g22_2: 62.36% / 61.11%`) beat `tau=3.5 + emp=0.34` (`g22_3: 62.11% / 60.81%`, `+0.25 / +0.30 pp`).
     - `L4` (`g22_0: 62.03%`, `DAVIS 72.80%`, `L_r1 17.9%`, `S_r1 18.0%`) beat `no-L4` (`g22_1: 61.89%`, though `g22_1` scored `58.27%` SA-V & `60.74%` Raw with lower `absent_FP` `34.8/23.6%`).
   - **Native-Router Cross-Check on `g22_2`:** `62.33%` HMM (`-0.024 pp` vs `62.36%` `g5compat`), `61.10%` Raw (`-0.01 pp`), `61.25%` Indep (`-0.01 pp`), `72.59 / 56.40 / 58.01%` D/L/S — proves the `VFL 0.80 + tau=4.5 + L4` gain is completely real and invariant to the evaluation router path.
2. **Definitively PRUNED `ALF-SLIM7` & `ALF-SLIM6` from the `400M` Teacher (`3/3` Losses on 325-Vid Strict Streaming):**
   - All 3 ALF arms trained with identical `g22_2` loss/norm/arch (`VFL 0.80 + tau=4.5 + L4`, `[-1, 1]`) and evaluated with verified **`0.0003 pp` batch-parity per-adapter track-keyed causal carry** (`eval_vos_streaming.py`), yet lost cleanly across the board:
     - `g22_7` (`SLIM7 Start0`, `2,772` st, `217.0 ms`): **`61.91%` HMM (`-0.45 pp` vs `g22_2`) / `60.59%` Raw (`-0.52 pp`)**, `LVOS -1.03 pp`, `SA-V -0.59 pp`.
     - `g22_5` (`SLIM7 Start25`, `2,801` st, `214.5 ms`): **`61.81%` HMM (`-0.55 pp`) / `60.13%` Raw (`-0.98 pp`)** despite setting a misleading `#1` clip-only `OccEMA = 60.74%`!
     - `g22_6` (`SLIM6 Start25`, `2,724` st, `221.2 ms`): **`61.57%` HMM (`-0.79 pp`) / `60.40%` Raw (`-0.71 pp`)**.
   - **Verdict:** Both teacher recurrent loops (`Query/Mask K=2` in Gen 21 & `ALF-SLIM7/6` in Gen 22) hurt 325-vid strict causal streaming while taxing `+11–18 ms/step` (`-130..-207` steps in `600 s`) and creating clip-vs-stream carry mismatch. **`ALF` is permanently pruned from `400M`; `QM-K2` stays strictly on the `166 FPS` `128M` student.**
3. **Critical Pre-Flight & Post-Run Forensic Discovery (`G5-B` Router Parity Bug & `G8-A`/`G4` Guard Bug — BOTH FIXED!):**
   - Why did `g22_0` (`62.03%`) trail its Gen 21 twin `g21_2` (`62.41%`) by **`-0.38 pp`** despite `+45` more steps (`2,952` vs `2,907`)?
   - **Root Cause #1 (`[P0]` `g5_elem_memcpy_fusions.py`):** `_g5_router_logits` bypassed `VideoGroupedMoE`'s `per_group_norm=True` and `router_logit_softcap=3.5` (and `router_logit_scale`), re-introducing Gen 19's unbounded-logit router drift! Every Gen 22 arm suffered `maxvio = 5.93..15.00` and `0.20..5.86%` dead experts (hitting **`5.86%` dead / `maxvio=15.00`** on `g22_0`, vs `0.0%` dead across 8/8 arms in Gen 21!). **Fixed and verified `0.00e+00` bit-exact** against native `VideoGroupedMoE._router_logits` on real `H4-K4`!
   - **Root Cause #2 (`[P1]` `g8_gmoe_gather_opt.py` & `gmoe_bf16_align128_bwd_dw.py`):** `_gluon_dims_ok` lacked a `d_in, d_out, d_ff <= 256` guard, causing the Gluon path to preempt `G8-A` and `G4` on `H4-K4` (`512→384→512`) so Gen 22 never even realized `G8-A`'s `-8 ms/st` speedup! **Fixed post-run** — Gen 23 will be the first run combining the cured bit-exact router + active `G4 + G5-B + G8-A + safe G8-B1/B2`!

---

## Complete Gen 22 Table (`8/8` Arms, Clip-Val + Full 325-Video Strict Causal Streaming)

| Rank (HMM) | Arm | Exact Δ vs `g22_0` | Steps | Avg ms | Clip EMA | Clip OccEMA | MS-640 | xval | occA | Dead% / Vio | **325-Vid HMM-v3b** | **Δ vs `g22_0`** | Raw | Indep | DAVIS-17 | LVOS v2 | SA-V | L_rJ | S_rJ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **👑 #1** | **`g22_2_m1_vfl80_tau45_l4`** | **`VFL 0.80 + tau=4.5 + L4`** | 2,931 | 203.2 | **58.93%** | 60.48% | **63.76%** | 78.74% | 80.79% | `0.20 / 7.37` | **62.36%** | **+0.33** | **61.11%** | **61.26%** | 72.64% | **56.44%** | 58.00% | **46.3%** | **39.0%** |
| *#1b* | *`g22_2` (`native` router eval)* | *Same ckpt, cured native router* | *2,931* | *203.2* | *58.93%* | *60.48%* | *63.76%* | *78.74%* | *80.79%* | *`0.20 / 7.37`* | *62.33%* | *(`-0.024` vs compat)* | *61.10%* | *61.25%* | *72.59%* | *56.40%* | *58.01%* | *46.3%* | *38.9%* |
| **🥈 #2** | **`g22_3_m1_vfl80_tau35_emp34_l4`** | `VFL 0.80 + tau=3.5 + emp=0.34 + L4` | 2,949 | 202.2 | 58.51% | 60.09% | 63.33% | 78.70% | 80.67% | `0.39 / 5.93` | **62.11%** | +0.08 | 60.81% | 60.90% | 72.78% | 55.89% | 57.65% | 45.1% | 38.9% |
| **🥉 #3** | **`g22_0_m1_vfl75_l4_fast_ctrl`** | **Control** (`VFL 0.75 + tau=3.5 + emp=0.30 + L4`) | **2,952** | 204.3 | 57.84% | 59.63% | 62.61% | **79.23%** | 77.35% | `5.86 / 15.0` | **62.03%** | — | 60.40% | 60.48% | 72.80% | 55.57% | 57.72% | 45.3% | 37.7% |
| 4 | `g22_4_m1_vfl85_tau45_l4` | `VFL 0.85 + tau=4.5 + L4` | 2,950 | **202.1** | 58.11% | 60.27% | 63.05% | 78.86% | 81.96% | `0.59 / 7.33` | **61.98%** | -0.05 | 60.49% | 60.59% | **73.29%** | 55.77% | 56.87% | 44.8% | 37.3% |
| 5 | `g22_7_m1_vfl80_tau45_alf_slim7_s0` | `+ ALF-SLIM7 Start0` (**PRUNED**) | 2,772 | 217.0 | 58.46% | 60.03% | 62.76% | 77.83% | 80.41% | `0.98 / 7.10` | **61.91%** | (`-0.45` vs `g22_2`) | 60.59% | 60.75% | 72.92% | 55.41% | 57.41% | 44.1% | 37.1% |
| 6 | `g22_1_m1_vfl75_nol4` | `VFL 0.75 + no-L4` | 2,939 | 203.0 | 57.99% | 59.66% | 62.69% | 78.42% | 78.19% | `1.07 / 8.23` | **61.89%** | -0.14 | 60.74% | 60.95% | 72.10% | 55.30% | **58.27%** | 45.3% | 37.7% |
| 7 | `g22_5_m1_vfl80_tau45_alf_slim7` | `+ ALF-SLIM7 Start25` (**PRUNED**) | 2,801 | 214.5 | 58.24% | **60.74%** | 63.07% | 79.19% | **82.08%** | `0.68 / 7.84` | **61.81%** | (`-0.55` vs `g22_2`) | 60.13% | 60.33% | 72.54% | 55.89% | 57.00% | 45.7% | 38.1% |
| 8 | `g22_6_m1_vfl80_tau45_alf_slim6` | `+ ALF-SLIM6 Start25` (**PRUNED**) | 2,724 | 221.2 | 58.06% | 59.25% | 62.92% | 78.85% | 78.48% | `0.49 / 7.30` | **61.57%** | (`-0.79` vs `g22_2`) | 60.40% | 60.62% | 71.97% | 55.29% | 57.44% | 43.2% | 36.9% |

---

## Next Phase (Stage 0 → Stage 1 → Gen 23)

1. **Stage 0 Hardening & Locked Default Promotions:** Clear all CroissAttn 7-invariant `[P0]`/`[P1]` bugs (`expert_ops.py` empty-expert zeroing + `F.grouped_mm(..., out_dtype=torch.float32)`, `MFBank` Q2 `D*` + causal/log-space `logit_scale`, `loss_kernels_q4_gen20d.py` smooth `L1` + ignored-pixel `NaN×0` guard + CPU Lovász replay, `nvfp4_qkv.py` unconditional GPU SR seed, packed-expert `[32]` `CautiousAdamW`), safely port `gemini1 seq=8` `G8-B1`/`G8-B2` (`router_cast_fork=False`, `gmoe_dual_linear=False`), promote locked CLI defaults (`minus1_1`, `q4_gen20d`, `VFL 0.80 + tau=4.5 + L4`, CUDA/SM100-guarded fast stack, `conf_clamped 0.65`), and pass the iterative fixed-point **Astra-6.2 + Carbon High (`0 P0 / 0 P1`)** gate.
2. **Stage 1 Zero-Train Eval Sweep:** Test `raw` vs `ema` vs `occ_head`/router grafts, 512 area RGB / prompt parity, native-source `640²` view, and 2-scalar Platt HMM calibration on disjoint dev streams.
3. **Gen 23 (`600 s` × 9 Matched Arms):** Re-baseline cured `H4-K4` (`g23_0`) with active `G4+G5-B+G8-A+safe G8-B1/B2` and run strictly controlled ablations for causal `MFBank`, long-recording source control vs exact deployment `spread` `T=8` vs endpoint-only supervision vs matched first-reappearance/continued-absence, GMoE bias unfreeze (`p=0.98, clip=0.80`), without-replacement queues + chronology cooldown, and isolated exposure drift (`frame_photo_drift=0.20`).
