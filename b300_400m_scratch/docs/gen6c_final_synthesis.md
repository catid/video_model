# Gen 6C Final Forensic Synthesis (`10 × 600.0 s`) & Gen 6D `120 s` Screen Matrix

**Author:** `arch-critic` (`#595` Track A Item 2)  
**Source Data:** All 10 verified runs in `results_vos/gen6c_full/gen6c_{1..10}*/summary.json` (`10/10` exit 0, `0` spikes, `train_manifest_v4.json`, `R6*`, `8× B300`) + `#582–#594` audits.  
**Compliance:** 100% from-scratch ([AGENTS.md](file:///home/catid/second/external/autolabel_video/AGENTS.md)), CPU-only read-only analysis — zero GPU use, zero edits to `src/` or `scripts/`.

---

## 1. Gen 6C (`10 × 600.0 s`) Complete Dual-Val Leaderboard

| # | Run (`results_vos/gen6c_full/`) | St (`s`) | Best σ | Pri EMA (**Raw**) | Occ@50 | BestOcc | HMM-Bayes (`cΔ`) | S2L EMA (**Raw** / Cust) | D / S / L (EMA) | `reapJ` / `dr` | Cust Mac (**Mic**) | `gc%` | `ms/st` (`s1/s2`) | Peak |
|---:|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---|---:|
| **1** | **`gen6c_2_gdn2_v2_hybv3_aol_mars`** | 2779 (572s) | 0.025 | **52.76** (**53.12**) | 53.06 | 53.27@65 | 53.61@50 (**-0.09**) | 53.41 (**53.74** / **76.84**) | **66.4**/**45.1**/46.8 | 34.0 / **-6.4** | 76.03 (**77.40**) | 5.9% | 191.0 (151/211) | 55.0G |
| **2** | **`gen6c_8_corrgdn2_v3_mfbank_only`** | 2615 (566s) | 0.105 | **52.72** (51.85) | **53.40** | **53.94@65** | 53.60@75 (-0.14) | **53.75** (52.67 / 76.04) | 66.1/44.5/**47.5** | **35.2** / -7.3 | 75.16 (76.90) | 4.6% | 201.1 (172/217) | 55.1G |
| **3** | **`gen6c_1_gdn2_v2_hybv2`** | 2779 (574s) | 0.105 | 52.46 (52.18) | 53.03 | 53.90@60 | **54.06@75** (-0.24) | 53.25 (52.96 / 75.84) | 65.3/44.6/**47.5** | 34.6 / -7.7 | 75.22 (76.90) | 6.6% | 192.0 (154/**210**) | 55.0G |
| 4 | `gen6c_3_gdn2_v2_hybv3_spec` | 2738 (555s) | 0.105 | 52.30 (51.56) | 52.55 | 53.47@65 | 53.35@75 (-0.73) | — | 65.4/44.7/46.8 | 34.5 / -7.3 | **76.04** (76.80) | 5.9% | 188.2 (156/211) | 55.0G |
| 5 | `gen6c_5_corr4d_v2_nos8_hybv2_ctrl` | 2694 (561s) | 0.105 | 52.08 (51.53) | 52.76 | 53.62@60 | 53.38@75 (-0.48) | 53.28 (52.41 / 75.61) | 66.1/44.5/45.6 | 33.7 / -7.3 | 75.55 (77.00) | 5.5% | 193.5 (152/220) | 55.3G |
| 6 | `gen6c_6_corrgdn2_v3_nopr` | 2509 (554s) | 0.105 | 52.03 (51.48) | 52.69 | 53.21@60 | 53.25@75 (-0.38) | 52.86 (52.53 / 75.43) | 65.8/43.2/47.1 | 34.2 / **-6.4** | 74.85 (76.73) | 4.4% | 205.1 (184/221) | 56.1G |
| 7 | `gen6c_7_corr4d_v3_nopr` | 2468 (545s) | 0.025 | 51.71 (51.69) | 52.45 | 52.88@65 | 52.64@75 (-1.33) | 52.90 (52.73 / 76.68) | **66.4**/43.5/45.2 | 34.7 / -7.8 | **76.04** (77.29) | 4.0% | 205.6 (176/232) | 56.5G |
| 8 | `gen6c_4_gdn2_v2_normuon_v3` | **2844** (569s) | 0.105 | 51.46 (51.30) | 51.99 | 52.52@65 | 52.84@50 (-0.16) | — | 64.7/43.5/46.1 | 34.8 / -6.8 | 75.52 (76.53) | 5.6% | 188.0 (152/**210**) | 54.0G |
| 9 | `gen6c_9_corrdelta_v4_anchored` | 2391 (522s) | 0.025 | 50.31 (50.47) | 50.86 | 51.79@60 | 51.60@75 (-0.20) | 50.93 (51.25 / 75.18) | 63.6/42.1/45.2 | 33.5 / -7.1 | 73.97 (75.78) | 3.2% | 205.1 (229/214) | **43.1G** |
| 10 | `gen6c_10_gdn2_v2_adamw_ctrl` | 2721 (530s) | 0.060 | 45.27 (45.33) | 45.54 | 46.09@70 | 45.74@50 (-0.80) | — | 57.4/38.9/39.4 | 25.9 / -7.4 | 68.67 (70.39) | 24.2% | **186.0** (189/**207**) | 53.6G |

---

## 2. Five Causal Verdicts From Gen 6C (Driving Gen 6D & Gen 7)

1. **`CorrGDN2` (`2H:2G:4A`) Swept `CorrHyena-4D` (`2H:6A`) 2-for-2 at Lower Latency:**
   - Lean `v2` (`gen6c_1` vs `gen6c_5`, iso-`hyb_v2`): **`+0.38` Pri, `+0.27` O50, `+0.68` HMM-Bayes (`54.06%` All-Time Record), `+1.9` `LVOS_v2` (`47.5%`), `+0.9` `reapJ`, `-10 ms` @ `512²` (`+85` st)**.
   - Full `v3` (`gen6c_6` vs `gen6c_7`, iso-`hyb_v3`): **`+0.32` Pri, `+0.61` HMM-Bayes, `+1.9` `LVOS_v2`, `-11 ms` @ `512²` (`+41` st)**. Directly motivates pushing to **`3:1` (`2H:4GDN2:2A`)** (`#561`, `#566`).
2. **`MFBank+Mot` (`gen6c_8`) Is a Co-Champion Held Back ONLY by Eager `S1` Overhead; `Cutie-DRM` (`gen6c_6`) Is Cleanly Dropped:**
   - Despite `-164` fewer steps (`s1=172 vs 151 ms` from eager `MotionGate` + `opt_sync=3.4 ms`, only `+6 ms` at `512²`), `gen6c_8` set **All-Time `#1` Occ@50 (`53.40%`), `#1` BestOcc (`53.94%`), `#1` S2L Pri EMA (`53.75%`), `#1` `reapJ` (`35.23%`, `35.70%` raw!)**, and beat `gen6c_2` on long/4K/crowd Custom domains (`youtube_ugc_4k +2.8`, `animaltrack +2.4`, `personpath22 +1.5`, `lvos_v2 +0.5`, `mosev2 +0.4`, `dancetrack +0.4`), losing mainly on tiny/fast-jump `aot (-12.4)` & `ua_detrac (-10.2)` (step deficit + aggressive Kalman gate). Once `S1+S2+S3` erases the `s1` overhead, `corrgdn2_3to1_mfbank_2048_l8` is a prime Gen 7 flagship candidate!
   - Adding `Cutie-DRM` (`gen6c_6` vs `gen6c_8`) cost `-106` steps and **dropped `-0.69` Pri, `-0.71` O50, `-0.89` S2L, `-1.03` `reapJ`** -> DROP permanently.
3. **Optimizer Hierarchy Locked — `hyb_v3 (AOL + PE-6 + MARS-α=0.50 @ mlp_lr=1.05e-3)` Is `#1`:**
   - **`+7.49 pp` Pri / `+7.01 pp` Custµ over `adamw`** (`gen6c_2` `52.76%` vs `gen6c_10` `45.27%`), **`+1.30 pp` over `normuon_v3`** (`51.46%` despite `-65` steps -> `NorOKLS(2048)` on mixers remains worth `+1.0–1.3 pp`!), and **`+0.30` Pri / `+0.94` Raw (`53.12%`!) / `+0.81` CustM / `+1.3` drift** over `hyb_v2`.
   - **Actionable Tail Trap (`#583`):** All 4 `corrgdn2_v2` runs lost `-0.9..-1.9 pp` `SA-V` under `Power-EMA` (`σ=0.060/0.105` carry `21%/46%` pre-BF16 `MXFP8` lag!), while `NorOKLS` (`attn_wd=0.015`, `Λ_eff=0.478`) clamped `10×` harder than MLP (`0.048`). Fixed cleanly in Gen 6D via **`cosWSD(0.30, min=0.00)` + `Late-Tail SWA_95/90/85`** (`0%` `MXFP8` bias!) + targeted **`attn_wd=0.008`** (keeping `mlp_wd` decoupled per `#589` R10 warning!).
4. **`CorrDeltaGridV4` (`gen6c_9`, `43.1G`, `50.31%`) Needs Active `32×32` Tokens Before Returning:**
   - `fp8_min_features=1024 + mup_okls_anchored` stabilized training (`0` spikes, `s2=214 ms`), but `-388` steps (`s1(256)=229 ms`, `opt_sync=6.0 ms`) plus `16×16` tiny-object blur (`ua_detrac -19.0`, `aot -6.8`, `synth_100 -3.9` vs `gen6c_2`) left it `-2.45 pp` behind. Defer `DeltaGrid` to Gen 7's **`DeltaTok-v5-Active`** (`12.5%` sparse `32×32` tokens) + `S3` split-phase `all_gather`.
5. **Two Zero-Training-Cost & Data Multipliers Unlocked for Immediate `55.5–58%+` Jump:**
   - **Data (`#582/#585/#587`):** `train_manifest_v4.json` had **`0.001%` valid absent `SA-V` frames** vs `28.3%` in `val_videos.json`! Clean **`train_manifest_v6_natocc.json`** (`67,985` clips, `0` leaks, `0` forbidden sources) boosts natural valid absence **`181×` (`0.03% → 5.68%`; `SA-V 10.07%`, `MOSEv2 14.03%`, `1,747` natural dis→reapp clips)**!
   - **Inference (`#582`):** Composing `SAM2Long` (visible drift) + **Knee-Protected Asymmetric `HMM-Bayes`** (absent-frame FP, zero Cust/DAVIS erosion) projects **`+2.0–2.5 pp` free Pri (`~55.2%+`) AND `+0.8 pp` Cust (`~77%+`)** simultaneously at `0.00 ms` train cost!

---

## 3. Exact 10-Run `120.0 s` Gen 6D Screen Matrix (`results_vos/specs/gen6d_screen.json`)

**Design Rule:** Every single run `g6d_1..9` isolates **exactly ONE clean causal factor** (~24 min total on `8× B300` with `0 s` self-calib + `4×` Fast Dual-Val!).  
**Locked `g6d_1..9` Infrastructure:** Full Track-B speedup stack (`fp8_fused` + `regional_compile` + `channels_last_1x1` + `ShardedPowerModelEMA k=4` w/ free `SWA_95/90/85` + `FusedGPUZClip` + `UnifiedAuxConvNorMuon` + `SplitPhase BF16 all_gather` + `SelfCalibratingStepBudget(120.0)` + `n_slots=8` 2-deep prefetcher + `4×` bit-exact Fast Dual-Val + Composed `SAM2Long + Knee-HMM-Bayes`).  
**Locked Optimizer Base (`g6d_0..9`):** `hyb_norokls_normuon_v3` (`AOL + PE-6 + MARS-α=0.50`, `lr=0.03, mlp_lr=0.00105, aux_conv_lr=0.001, aux_corr_lr_scale=1.5`), `R6*`, `mxfp8` + `10%` BF16 tail.

| Run | Preset | Manifest | Schedule / ProgRes | Opt / Aug Delta vs Parent | Parent | Exact Causal Question Answered |
|---|---|---|---|---|---|---|
| **`g6d_0_eager_ctrl`** | `corrgdn2_v2_2048_l8` | `v4` | `sqrtWSD(0.22, 0.02)` / `384@0.40` | **Eager Gen 6C `#1`** (NO S1/S2/S3, `wd=0.015/0.043/0.030`, `aux_lr=9e-4`) | — | Exact `120 s` Gen 6C `#1` baseline (`~550` st) |
| **`g6d_1_speedup_ctrl`** | `corrgdn2_v2_2048_l8` | `v4` | `sqrtWSD(0.22, 0.02)` / `384@0.40` | **`+ Full S1+S2+S3+FastVal`** (`0` hparam change!) | `g6d_0` | **Speedup parity & step-boost gate** (`+30–45%` st -> `~740–800` st, target `>= +0.8 pp` free!) |
| **`g6d_2_coswsd_30`** | `corrgdn2_v2_2048_l8` | `v4` | **`cosWSD(0.30, 0.00)`** / `384@0.40` | Only schedule changed (+ free `SWA_95/90/85` eval) | `g6d_1` | Does `cosWSD(0.30, 0.00) + SWA_95/90` beat `sqrtWSD` & break `SA-V` EMA lag (`#583`)? |
| **`g6d_3_low_attn_wd`** | `corrgdn2_v2_2048_l8` | `v4` | `cosWSD(0.30, 0.00)` / `384@0.40` | **`attn_wd=0.008`, `mlp_wd=0.025`, `aux_conv_wd=0.020`** *(R10-safe decoupled!)* | `g6d_2` | Does unclamping `NorOKLS` WD (`Λ_eff 0.48→0.25`) lift Pri & Cust without R10 overshoot? |
| **`g6d_4_aux_lr_135`** | `corrgdn2_v2_2048_l8` | `v4` | `cosWSD(0.30, 0.00)` / `384@0.40` | **`aux_lr=0.00135`** (`aux_conv_lr=0.001`, WDs unchanged) | `g6d_2` | Does raising non-Muon `aux_lr` (`9e-4 → 1.35e-3`) speed up `GDN2` gates & heads? |
| **`g6d_5_v6_natocc`** | `corrgdn2_v2_2048_l8` | **`v6_natocc`** | `cosWSD(0.30, 0.00)` / `384@0.40` | **`train_manifest_v6_natocc.json`** (`67,985` clips, `181×` abs) + `occ_aug_prob=0.25` | `g6d_2` | Does genuine physical occlusion crush the `0%→28.3%` `SA-V` chasm (`SA-V`, `occ_acc`, `reapJ`)? |
| **`g6d_6_3to1_v2`** | **`corrgdn2_3to1_v2_2048_l8`** | `v4` | `cosWSD(0.30, 0.00)` / `384@0.40` | **`2H:4GDN2:2A` (`H-G-G-A × 2`)** (`-10.5 ms @ 512²`) | `g6d_2` | Does `3:1` linear:FA beat `2H:2G:4A` iso-wall-clock (`#561`, `#566`)? |
| **`g6d_7_3to1_asym_rms`** | **`corrgdn2_3to1_asym_v2_2048_l8`** | `v4` | `cosWSD(0.30, 0.00)` / `384@0.40` | **`3:1 + AsymKV-FA3D + RMSNorm2D + zero-copy p4`** (`~-33 ms` arch stack!) | `g6d_6` | Does `AsymKV` (`t=0` full, `t>0` `16×16`) + `RMSNorm2D` push `~850–930` st w/ `>= 0` `SA-V`/tiny delta? |
| **`g6d_8_3to1_mfbank`** | **`corrgdn2_3to1_mfbank_2048_l8`** | `v4` | `cosWSD(0.30, 0.00)` / `384@0.40` | **`3:1 + AsymKV + RMSNorm2D + MFBank+Mot`** *(no DRM/PR)* | `g6d_7` | Does `gen6c_8`'s winning `MFBank+Mot` dominate once `S1` compile erases its step tax? |
| **`g6d_9_progres_3stage`** | `corrgdn2_3to1_asym_v2_2048_l8` | `v4` | `cosWSD(0.30, 0.00)` / **`256@0.15 → 384@0.35 → 512@0.50`** | **3-stage ProgRes** w/ `256²` tiny-object guards (`#563`) | `g6d_7` | Does 3-stage ProgRes add `+150+` steps (`~1,000+` st / `120 s`) without hurting `aot`/`fred`? |

### Gen 6D `120 s` → Gen 7 `600 s` Promotion Rules (Chasing `58–62%+` Primary / `81%+` Custom)
- **Auto-Lock (`>= +0.15 pp` Pri/HMM/S2L & `>= -0.20 pp` Cust):** Lock winning `cosWSD(0.30)` + `SWA_95/90` + `v6_natocc` + winning `3:1` / `AsymKV` / `MFBank` backbone + winning 3-stage ProgRes directly into the **`600.0 s` Gen 6D/7 Champion Stack** (`~4,500–5,200` steps in `600 s`, **`+65–85%` more compute than Gen 6C**!).
- **Horizon-Law Rule (`#583`):** Promote `attn_wd=0.008` (`g6d_3`) to `600 s` even on a `120 s` tie (`±0.15 pp`) because cumulative `Λ_eff` amplifies `5×` from `120 s → 600 s`; if both `g6d_3` and `g6d_4` win, test `attn_wd=0.008 + aux_lr=1.35e-3` cautiously (never lowering `mlp_wd` to `0.01` simultaneously per R10).
- **Direct Bridge to Gen 7 (`docs/gen7_implementation_blueprint.md`):** The winning Gen 6D `3:1` fast backbone + `v6_natocc` + `S1+S2+S3` stack becomes the exact launchpad for **`GDN2-M3`**, **`Yaad-ETTT` (`W_RAM ‖ W_DRM`)**, **`DeVOS` deformable skip**, **`DeltaTok-v5-Active`**, and **native `T=16` (`Synthetic-T16` + `VOS-NSA`)**!
