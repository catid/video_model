# Gen 21 Audit: `G1+G4` Speedups + `[-1, 1]` Norm + `VFL(0.75/0.80)+L4` Combo + Isolated `Query/Mask K=2` — **NEW ALL-TIME `600 s` WORLD RECORD `62.41%` HMM-v3b!**

**Date:** 2026-12-03  
**Hardware:** 8× NVIDIA B300 SXM6 AC (`sm_103`, `275,040 MiB` HBM3e, `NCCL_NVLS_ENABLE=0`)  
**Model:** 100% from-scratch `H4-K4` (`964.5M` total / `398.2M` active, `1,024` routed experts, locked `4H:4A`, `s=1.0`)  
**Speedup Stack:** Cleanroom `09c78bd` (`1.5 ms` `.ready` CUDA 2D FFT) + `ce2456e` (`VOSLossQ4Gen20D` proto fix) + `129f9da` (`G1 A→H + Seam-1/2`) + `4d453a2` (`G4 GMoE BF16 bwd_dw exact`, `-3.45 ms/st` lossless on 8-GPU DDP @ `512²`)  
**Dataset:** `data/manifests/train_manifest_v9_r3_noleak.json` (`91,308` clips, `sha256: af87c3c72dd0...`, **`0/246` `v2.3_r3` leaks**)  
**Budget:** `600.0 s` strict wall-clock per arm (`8` arms, `0` spikes, `0.0%` dead experts across all 8/8!)  
**Eval Protocol:** Full 325-video strict causal streaming (`DAVIS-17` 30 + `LVOS v2` 140 + `SA-V` 155, `W=8`, `tta=none`, `spread`, `HMM-v3b`, `--rgb-norm auto`)  
**Artifacts:** `results_vos/gen21_600s_speedup_combo_qmk2/*/summary.json`, `results_vos/streaming_gen21/*/summary.json`

---

## Executive Verdict

1. **👑 NEW ALL-TIME `600 s` FROM-SCRATCH 325-VIDEO STRICT CAUSAL STREAMING WORLD RECORD — `g21_2_vfl75_l4_minus1_1`: `62.41%` HMM-v3b (`+0.68 pp` over Gen 20D/20C `#1` `61.73%`, `+1.43 pp` over Gen 20D control `60.98%`!!):**
   - **First `>62.0%` `600 s` run from scratch** (`62.41%` HMM-v3b / `61.05%` Raw / `61.15%` Indep).
   - **Clean 1-variable `[-1, 1]` RGB normalization jump (`g21_2` vs exact ImageNet twin `g21_1` `61.48%`):** **`+0.92 pp` HMM-v3b (`3/3` dataset sweep: DAVIS `+1.11 pp` [`72.89%`], LVOS `+1.48 pp` [`56.16%`, first `>56%` in `600 s`!], SA-V `+0.17 pp` [`58.17%`], Raw `+0.61 pp`, Indep `+0.63 pp`)** — ALSO hit new all-time `H4-K4` clip-val records (`60.32%` `occ_gated_ema`, `63.34%` `MS-640`, beating even `H2-K4`'s `63.19%` at `-437` fewer steps!).
2. **`VFL(floor=0.80) + tau=4.5` (`g21_5`) & `tau=2.5 + emp=0.34` (`g21_4`) BOTH Smashed `62.13% – 62.15%` Even on ImageNet Norm:**
   - **`g21_5_vfl80_l4_tau45` (`+0.67 pp` over `g21_1`):** **`62.15%` HMM-v3b**, **`#1` Raw (`61.06%`)**, **`#1` Indep (`61.20%`)**, **`#1` DAVIS-17 (`73.12%`, `+1.34 pp`)**, **`55.97%` LVOS (`+1.29 pp`)**, **`#1` `L_rJ` (`46.3%`)**, **`#1` `S_rJ` (`38.6%`)**, **`#1` `occA` (`80.10%`)**!
   - **`g21_4_vfl75_l4_tau25_emp34` (`+0.65 pp` over `g21_1`):** **`62.13%` HMM-v3b**, **`58.58%` SA-V (`+0.58 pp`)**, `72.63%` DAVIS (`+0.85`), `S_rJ 38.4%`!
   - Combining **`[-1, 1]` (`+0.92 pp`) + `VFL(0.80) + tau=4.5` (`+0.67 pp`)** in Gen 22 is our highest-conviction shot at `63.0%+` in `600 s`!
3. **`4H:4A HHAAHHAA` Decisively Beat `HAHAHAHA` by `+0.51 pp` (`g21_2` `62.41%` vs `g21_3` `61.90%`):**
   - `3/3` dataset sweep (`DAVIS +0.58`, `LVOS +0.86`, `SA-V +0.09`, `L_rJ +1.9`, `S_rJ +0.6`) on identical `[-1, 1] + VFL75 + L4` — **`4H:4A HHAAHHAA` + `[-1, 1]` is now permanently locked!**
4. **Isolated `Query/Mask K=2` (`6b0bd38`) Verified Cleanly on 8-GPU DDP (`+3.5%` step time, `+0.1..0.3 GB` VRAM, `out_gate` woke up to `max=0.78..1.02`), Pruned from `400M` Teacher:**
   - `g21_6_qm_k2_vfl75_l4` (`61.30%` vs `g21_1` `61.48%`, **`-0.18 pp`**, though hit `#1` all-time 600s SA-V `58.63%`!) and `g21_7_qm_k2_hahahaha_m1_og4x` (`61.49%` vs `g21_3` `61.90%`, **`-0.41 pp`**, boosted `L_rJ +1.6` & `S_rJ +1.2`, lost `-1.31` DAVIS).
   - **Verdict:** On the `400M` `H4-K4` teacher (`600 s`), `QM-K2` (`-88..-135` steps + non-`visible_only` `s16` coarse Dice competing with high-res `IC2`) does not pay back its step tax — **prune `QM-K2` from the `400M` teacher; reserve `QM-K2` for the Phase 7 `128M` `O(1)` online student (`166 FPS` CUDA-graphed recurrent state!).**
5. **Fresh-Process 8-GPU DDP Live `train_vos.py` Speedup Parity (`512² B=8/GPU`, `0` spikes):**
   - `b0` Gen 20D baseline: `p50 = 227.38 ms`
   - `b1` `+G1 (129f9da) + G4 exact (4d453a2)`: **`p50 = 224.14 ms` (`-3.45 ms/st` lossless)**; `b2` `fast` tied at `224.00 ms` → locked lossless `exact`!
   - `b3` `+Query/Mask K=2 (cudagraphs=True)`: `p50 = 231.97 ms` (`+3.5%` vs `b1`, `+2.0%` net vs `b0`).
   - All `329/329` B300 GPU unit tests passed prior to launch (`test_hyena_nvsubq_sm103` 122/122, `proto_corr_aux` 1/1, `test_gmoe_bf16_align128_bwd_dw` 30/30, `test_hyena_a_to_h_and_seam_fusions` 175/175, `test_query_mask_k2_sm103` 1/1).

---

## Complete Gen 21 Table (`8/8` Arms, Clip-Val + Full 325-Video Strict Causal Streaming)

| Rank (HMM) | Arm | Exact 1-Var Δ | Steps | Avg ms | Clip EMA | Clip OccEMA | MS-640 | xval | occA | **325-Vid HMM-v3b** | **Δ vs `g21_1`** | Raw | Indep | DAVIS-17 | LVOS v2 | SA-V | L_rJ | S_rJ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **👑 #1** | **`g21_2_vfl75_l4_minus1_1`** | **`rgb_norm="minus1_1"`** (`HHAAHHAA + VFL75 + L4`) | **2,907** | 211.4 | **58.88%** | **60.32%** | **63.34%** | 78.02% | 79.19% | **62.41%** | **+0.92** | 61.05% | 61.15% | 72.89% | **56.16%** | 58.17% | 44.5% | 37.3% |
| **🥈 #2** | **`g21_5_vfl80_l4_tau45`** | **`occ_vfl_floor=0.80 + tau=4.5`** (ImageNet) | 2,890 | **211.2** | 58.57% | 60.00% | 62.94% | 78.58% | **80.10%** | **62.15%** | **+0.67** | **61.06%** | **61.20%** | **73.12%** | 55.97% | 57.36% | **46.3%** | **38.6%** |
| **🥉 #3** | **`g21_4_vfl75_l4_tau25_emp34`** | **`tau=2.5 + emp=0.34`** (ImageNet) | 2,887 | 211.3 | 58.29% | 60.03% | 62.88% | 78.68% | 78.40% | **62.13%** | **+0.65** | 60.40% | 60.53% | 72.63% | 55.18% | 58.58% | 44.8% | 38.4% |
| **4** | `g21_3_hahahaha_vfl75_l4_m1` | `HAHAHAHA` vs `HHAAHHAA` (`g21_2`) | 2,880 | 213.8 | 58.58% | 59.66% | 63.10% | 78.59% | 78.02% | **61.90%** | +0.41 | 60.82% | 61.04% | 72.31% | 55.30% | 58.08% | 42.6% | 36.7% |
| 5 | `g21_7_qm_k2_hahahaha_m1_og4x` | `QM-K2 (og 4×)` on `g21_3` (pruned) | 2,745 | 226.7 | 58.13% | 59.37% | 63.05% | 77.74% | 78.95% | **61.49%** | (`-0.41` vs `g21_3`) | 60.27% | 60.52% | 71.00% | 55.42% | 58.05% | 44.2% | 37.9% |
| 6 | `g21_1_vfl75_l4_combo` | Anchor (`HHAAHHAA`, ImageNet, `VFL75 + L4`) | 2,890 | **211.2** | 58.04% | 59.36% | 62.60% | **78.97%** | 77.88% | **61.48%** | `+0.02` vs `g21_0` | 60.44% | 60.52% | 71.78% | 54.68% | 58.00% | 42.2% | 37.9% |
| 7 | `g21_0_vfl75_g1g4_ctrl` | Control (`HHAAHHAA`, ImageNet, `VFL75`, no `L4`) | 2,880 | 211.5 | 58.43% | 59.46% | 62.77% | 78.62% | 79.69% | **61.46%** | — | 60.28% | 60.43% | 71.67% | 55.18% | 57.53% | 44.4% | 37.3% |
| 8 | `g21_6_qm_k2_vfl75_l4` | `QM-K2 (og 3×)` on `g21_1` (pruned) | 2,802 | 225.2 | 57.87% | 58.69% | 62.57% | 78.87% | 76.21% | **61.30%** | -0.18 | 60.14% | 60.28% | 71.95% | 53.33% | **58.63%** | 41.5% | 36.8% |

---

## Next Phase (Gen 22)

1. **Port `gemini1` Bit-Identical Speedup Stack (`d4b1b13` G5-B `-8.6 ms / -0.8G` + `28bdca0` G8-A `-8.0 ms @ T=8 / -16.4 ms @ T=16`):** ~`-16.5 ms/st` additional bit-identical gain (`~207 ms @ 512²`, `3,050–3,150` steps in `600 s`!).
2. **Port `gemini1` Slim Tail-Only `ALF-Win4-Sink` (`79209bb`, `SLIM7` `+14.8 ms / +0.9G` & `SLIM6` `+27.4 ms / +2.3G`):** Completely paid for by `G5-B + G8-A` so `SLIM7` runs faster than Gen 21's non-ALF baseline!
3. **Gen 22 (`8 × 600 s`, `v9_r3_noleak`):** Lock the **`[-1, 1]` + `VFL(0.80/0.85) + tau=4.5` + `emp=0.30/0.34` + `L4` vs `no-L4`** super-combo and run fair head-to-head tests of **`SLIM7` (`Start25` & `Start0`) and `SLIM6` ALF-Win4-Sink**!
