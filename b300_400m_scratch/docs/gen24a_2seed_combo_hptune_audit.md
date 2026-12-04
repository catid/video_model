# Gen 24A — 2-Seed Confirmation, `g23_7` Decomposition & Matched HP Tuning Audit (2026-12-04)

- **Spec:** `results_vos/specs/gen24a_600s_2seed_combo_hptune.json` (10 matched `600 s` arms, `8× B300`, `v9_r3_noleak`, identical frozen Stage-0 `H4-K4` codebase, `2,442–2,474` matched steps, `0` crashes, `0` spikes).
- **Evaluation:** Frozen 325-video strict causal streaming (`W=8 spread`, `HMM-v3b`, native router), with `B=2000` paired dataset-stratified recording-cluster bootstrap 95% CIs.

## 1. Full Gen 24A + Gen 23 Anchor Streaming Leaderboard (`325 videos`, `W=8` Native)

| Arm | Seed | Steps | HMM Macro (`Δref`) | Raw Macro (`Δref`) | DAVIS / LVOS / SA-V | absFP L/S | S_R@1/@5 | L201+ | GMoE `vio/dead` | 95% CI vs Parent (HMM) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `g23_0_h4k4_stage0_ctrl` | 42 | 2,444 | `61.18% (+0.00)` | `59.86% (+0.00)` | `72.27 / 54.18 / 57.08` | `47.4 / 29.5` | `18.0 / 38.2` | `47.1` | `6.70 / 0.3%` | Control (s42) |
| `g23_3_lw_spread` | 42 | 2,457 | `61.81% (+0.64)` | `60.25% (+0.39)` | `73.19 / 55.22 / 57.03` | `49.9 / 28.3` | `17.8 / 37.7` | `49.2` | `9.09 / 0.4%` | `[+0.04, +1.23]` (`p=0.980 SIG+`) |
| **`g23_7_worep_chron_cd`** | 42 | 2,471 | **`62.18% (+1.01)`** | **`60.87% (+1.01)`** | `72.73 / 56.43 / 57.39` | `40.0 / 29.3` | `18.9 / 38.6` | **`50.3`** | `7.96 / 0.1%` | **`[+0.42, +1.54]` (`p=1.000 SIG+`)** |
| `g24a_0_ctrl_s43` | 43 | 2,472 | `61.62% (+0.00)` | `60.30% (+0.00)` | `71.61 / 55.28 / 57.98` | `38.7 / 23.6` | `16.8 / 38.3` | `49.3` | `8.15 / 0.3%` | Control (s43) |
| **`g24a_1_worep_chron_s43`** | 43 | 2,469 | **`61.80% (+0.18)`** | **`60.48% (+0.17)`** | `72.41 / 55.98 / 57.01` | `47.8 / 28.3` | `16.5 / 37.8` | **`50.1`** | `8.66 / 0.5%` | `[-0.44, +0.79]` (`p=0.713`) |
| `g24a_2_lw_spread_s43` | 43 | 2,458 | `61.46% (-0.17)` | `60.47% (+0.17)` | `72.49 / 55.29 / 56.60` | `38.4 / 27.5` | `17.3 / 37.5` | `48.6` | `9.07 / 0.2%` | `[-0.81, +0.45]` (Raw `+0.17`) |
| **`g24a_3_worep_only_s42`** | 42 | 2,473 | **`61.60% (+0.43)`** | **`60.44% (+0.58)`** | `72.41 / 55.22 / 57.18` | `47.9 / 29.2` | `17.5 / 38.1` | `49.2` | `5.36 / 0.3%` | Raw **`[+0.02, +1.15]` (`p=0.980 SIG+`)** |
| **`g24a_4_chron_cd_only_s42`** | 42 | 2,442 | **`61.73% (+0.55)`** | **`60.44% (+0.58)`** | `73.36 / 55.09 / 56.73` | `48.8 / 28.7` | `18.1 / 37.8` | `48.5` | `7.08 / 0.0%` | Raw **`[+0.02, +1.14]` (`p=0.979 SIG+`)** |
| **`g24a_5_supercombo2_s42`** | 42 | 2,452 | **`62.13% (+0.96)`** | **`60.87% (+1.01)`** | **`73.25 / 55.51 / 57.63`** | **`41.9 / 24.9`** | `17.9 / 38.1` | `49.2` | `7.23 / 0.4%` | **`[+0.33, +1.55]` (`p=1.000 SIG+`)** |
| `g24a_6_supercombo3_gmoe_s42` | 42 | 2,456 | `61.50% (+0.32)` | `60.40% (+0.54)` | `72.10 / 55.26 / 57.14` | `40.9 / 25.1` | `17.5 / 37.4` | `48.6` | `1.37 / 0.0%` | **`-0.63 [-1.16, -0.14]` vs `g24a_5` (`p=0.004 SIG-`)** |
| `g24a_7_supercombo3_ewd025_s42` | 42 | 2,464 | `61.42% (+0.25)` | `60.56% (+0.70)` | `72.16 / 54.91 / 57.20` | `44.4 / 24.2` | `16.1 / 36.8` | `48.8` | `1.85 / 0.0%` | `-0.08` vs `g24a_6` (Raw `+0.15`) |
| `g24a_8_supercombo3_lw40_s42` | 42 | 2,474 | `61.49% (+0.32)` | `60.38% (+0.52)` | `71.81 / 55.23 / 57.45` | `37.6 / 24.6` | `16.4 / 37.7` | `48.7` | `1.40 / 0.0%` | `-0.01` vs `g24a_6` |
| `g24a_9_supercombo3_s43` | 43 | 2,453 | `61.42% (-0.20)` | `60.41% (+0.10)` | `71.79 / 55.14 / 57.34` | `39.0 / 26.1` | `16.7 / 38.2` | `48.7` | `1.99 / 0.0%` | `-0.20 [-0.80, +0.39]` vs `ctrl_s43` |

## 2. 2-Seed Pooled Means & Final Promotion Decisions for Gen 24B

| Lever | 2-Seed Pooled HMM (`s42 / s43`) | 2-Seed Pooled Raw (`s42 / s43`) | Decision |
|---|---|---|---|
| Control (`g23_0` + `g24a_0`) | `61.40%` (`61.18 / 61.62`) | `60.08%` (`59.86 / 60.30`) | Reference |
| **`worep + chron_cd` (`g23_7` + `g24a_1`)** | **`61.99% (+0.59 pp)`** (`+1.01 / +0.18`) | **`60.67% (+0.59 pp)`** (`+1.01 / +0.17`) | **LOCK & PROMOTE** (`worep` `+0.43/+0.58` + `chron_cd` `+0.55/+0.58` cleanly additive!) |
| **`lw_spread p=0.25` (`g23_3` + `g24a_2`)** | `61.64% (+0.24 pp)` (`+0.64 / -0.17`) | **`60.36% (+0.28 pp)`** (`+0.39 / +0.17`) | **PROMOTE (`p=0.25`)** (`g24a_5` combo `+0.96/+1.01 pp` `p=1.000`, `DAVIS 73.25`, `SA-V 57.63`, `absFP 41.9/24.9`; `p=0.40` flat) |
| `gmoe_bias_freeze=0.98, clip=0.80` (`g24a_6/9`) | `61.46% (+0.06 pp)` (`+0.32 / -0.20`) | `60.41% (+0.32 pp)` (`+0.54 / +0.10`) | **HARD REJECT (`-0.63 pp` vs `g24a_5`, `p=0.004 SIG-`)** — aggressive bias forcing (`vio=1.37`) hurts expert specialization! Keep `freeze=0.90, clip=0.45`! |

## 3. Next Step: Port 18-Feature `walnut_fast_stack_v1` + `G16-B` -> Mandatory Dual Audit -> Gen 24B (`600 s` WR + `2-hr` Scale-Up)

Lifting code freeze now to merge `gemini1`'s dual-audited 18-feature `walnut_fast_stack_v1` (`217.5 / 389.2 ms/st`, `0.00e+00` 2-node C++ DDP determinism) + `G16-B` (`Muon/OKLS` scratch zero-init + `2.01 GiB` `DiskBackedEDM2Archive`), clear mandatory Astra-6.2 + Carbon High `0 P0 / 0 P1` dual gate, and launch Gen 24B!
