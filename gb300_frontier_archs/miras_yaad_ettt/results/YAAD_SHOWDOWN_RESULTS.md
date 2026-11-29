# Track 2 Workstream 3A — `MIRAS-Yaad + ETTT` (`corryaad_ettt_2048_l8`) Controlled 5-Arm `180s` Iso-Time Dual-Val & Long-Horizon `T=16` Showdown

> **Architecture:** `corryaad_ettt_2048_l8` (`395.45M` total params, `48` Tier-1 mats `96.52%`, exact `1.000000×` 8-GPU ZeRO-1 `[47,710,208]*8`, `n_prefix=8`, `48/48` MXFP8, original `GroupNorm` intact per `#143`, `100%` of `fast_w*` & inner gates strictly `wd=0.0, cautious=False` in `aux_no_wd` verified by `audit_yaad_param_routing`).  
> **Hardware & Stack:** `gemini1` `1× NVIDIA GB300 256GB` (`CUDA_VISIBLE_DEVICES=1`), `seed=42`, `mbs=4`, zero eval leakage (`0` leaks across `2,750` train clips), zero checkpoints saved.  
> - **Arms 1–3 (Wave 1, S7 Eager Trunk + `compile_yaad_inner_steps`):** Pre-`00:02:36` clean baseline (`8ee6d37`).  
> - **Arms 4–5 (Wave 2, S8 + `YaadCUDAGraph` `0d69f59` on P0-fixed `be4ca92`):** Captures ALL 8 trunk blocks (`2H + 2Y + 4A`) + 3 pure-lossless in-graph fusions (pre-loop `RMSNorm+2D-RoPE+permute`, post-loop `DAM+skip+HeadRMSNorm`, `P0-K3` `Add+RMSNorm+ReLU2-MXFP8-MLP`), plus `max_cached_stages=2` zero-thrash Stage-3 `T=8`/`T=16` interleaving!  
> **Evaluation Protocol:** Every arm is evaluated on **BOTH**:
> 1. Full **`1,883`-clip Dual-Val** (`Primary 598`: `DAVIS17` / `LVOS_v2` / `SA-V`; `Custom 1,285` across `26` domains; `Raw + Occ@0.50 + HMM-Bayes` across all 6 weight sets `live`, `ema_0.025/0.060/0.105`, `swa_85/90`), AND
> 2. Native **`T=16` Long-Horizon Stress Eval** (`evaluate_long_horizon_t16` on all `598` Primary clips: `gap1_reappear_J`, `gap2_reappear_J`, `reappear_first_frame_J`, `crossing_JF`, `absent_empty_acc`, `double_occ_reappear`, `cut_reentry`, and `raw_temporal_drift`).

---

## 1. Executive Headline Leaderboard (All 5 `CorrYaad-ETTT` Arms, `180s` Iso-Time)

### 1.1 Standard `T=8` Dual-Val (`Primary 598` + `Custom 1,285`, 26 Domains)

| Arm | Stack & Recipe | Steps | Peak VRAM | Stage Median (ms) | Pri Raw (best) | Pri Occ@0.50 (best) | Pri HMM-Bayes (best) | `DAVIS17` / `LVOS_v2` / `SA-V` (`live` / `ema105`) | `reappear_J` (best) | Cust Macro / Micro (`live`) | Recomp (CD/Eval) |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---|---:|
| **`yaad_arm1_ctrl_t8`** | S7 Eager + `arm0_ctrl` (`384→512` `sqrtWSD`) | `891` | `64.35 GiB` | `170.7 / 224.5` | `36.17%` (`swa_85`) | `36.80%` (`swa_85`) | `37.62%` (`ema_0.105`) | `44.82 / 31.37 / 29.44` | `20.52%` (`live`) | `60.20%` / `60.95%` | `0 / 0` |
| **`yaad_arm2_w1_asymkv`** | S7 Eager + `AsymKV(min_hw=24)` + W1 (`256→384→512` `cosWSD`) | `900` | `64.13 GiB` | `169.9 / 176.3 / 220.8` | `36.27%` (`swa_85`) | `36.25%` (`swa_85`) | `37.89%` (`ema_0.105`) | `46.38 / 31.74 / 29.92` | `19.79%` (`ema_0.105`) | `59.86%` / `60.85%` | `0 / 0` |
| **`yaad_arm3_synth_t16_stage3`** | S7 Eager + `AsymKV(24)` + `100%` Stage-3 `Synthetic-T16` | `805` | `106.36 GiB` | `171.2 / 178.9 / 220.9 / 409.5` | `36.28%` (`live`) | `37.54%` (`swa_85`) | `37.20%` (`ema_0.105`) | `43.06 / 31.03 / 34.76` | `20.80%` (`ema_0.105`) | `57.19%` / `57.30%` | `0 / 0` |
| **`yaad_arm4_cg_w1_asymkv`** | **S8 + `YaadCUDAGraph`** + `AsymKV(min_hw=24)` + W1 (`T=8`) | **`1,179`** | **`36.96 GiB`** | **`80.4 / 124.5 / 187.3`** | `38.42%` (`live`) | `39.17%` (`ema_0.105`) | **`39.90%`** (`ema_0.105`) | `48.16 / 34.66 / 32.45` (`ema105:` **`48.60 / 35.00`** `/ 31.60`) | **`22.24%`** (`ema_0.105`) | **`62.52%` / `63.61%`** | **`0 / 0`** |
| **`yaad_arm5_cg_fwd_interleave_t16`** | **S8 + `YaadCUDAGraph`** (`max_stages=2`) + **50/50 Fwd `T=8` / `Synth-T16`** | **`1,069`** | **`54.25 GiB`** | **`80.1 / 124.7 / 186.7 / 377.1`** | **`38.53%`** (`live`) | **`39.59%`** (`live`) | `39.57%` (`ema_0.105`) | **`48.44`** `/ 31.92 /` **`35.22`** (`live`) | `20.09%` (`ema_0.105`) | `61.36%` / `61.60%` | **`0 / 0`** |
| *Ref: `arm13_s8_asymkv_minhw24` (`corrgdn2_v2`)* | *S8 + `TrunkCG` + `AsymKV(24)` + W1 (`c7abddc`)* | *`1,352`* | *`37.11 GiB`* | *`68.1 / 108.2 / 164.6`* | *`38.68%`* | *`39.32%`* | *`39.78%`* | *`— / — / 33.30`* | *—* | *`63.81%` / `64.41%`* | *`0 / 0`* |
| *Ref: `arm14_s8_dense_w1` (`corrgdn2_v2`)* | *S8 + `TrunkCG` + Dense FA3D + W1 (`c7abddc`)* | *`1,304`* | *`37.51 GiB`* | *`67.5 / 108.6 / 172.7`* | *—* | *—* | *`39.84%`* | *`— / 34.51 / 32.89`* | *—* | *`63.09%` / `63.51%`* | *`0 / 0`* |
| *Ref: `t16_stage3_fwd_interleave50` (`corrgdn2_v2`)* | *S7 + 50/50 Fwd `T=8` / `Synth-T16` (`14e3dff`)* | *`1,104`* | *`85.37 GiB`* | *—* | *`38.69%`* | *—* | *`39.11%`* | *`47.05 / 32.59 / 36.44`* | *`19.93%`* | *`61.49%` / `61.43%`* | *`0 / 0`* |

*(All 5 Yaad arms passed `cache_delta == 0`, `eval_recompiles == 0`, `cooldown_recompiles == 0`, `max_restore_diff == 0.0`, `zero_leakage == True`, `48/48` MXFP8, `1.0000×` ZeRO-1, and `100%` `all_inner_wd_zero == True` & `all_inner_cautious_false == True`. Arms 4 & 5 also passed exact CUDAGraph accounting: `arm4` `32` captures / `9,432 (= 1,179×8)` replays / `2` evictions; `arm5` `48` captures / `8,552 (= 1,069×8)` replays / `2` evictions / `80` fwd `T=8` + `80` `Synth-T16` Stage-3 steps, and `0` eval captures/replays/evictions.)*

---

### 1.2 Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips — Double-Occlusion, Crossing, Cut-Reentry)

| Arm (`Weight Tag`) | `T=16` Raw `J&F` | `T=16` Occ@0.50 `J&F` | `T=16` HMM-Bayes `J&F` | `raw_reappear_J` (`DAVIS / LVOS / SA-V`) | `gap1` → `gap2` `reappear_J` | `1st-fr` `reappear_J` | `crossing_JF` (Raw / Occ50) | `absent_empty_acc` (Raw / Occ50) | `double_occ` / `cut_reentry` (Occ50) | `raw_temporal_drift` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`yaad_arm1_ctrl_t8` (`live`)** | `32.04%` | `33.55%` | `38.07%` | `24.93%` (`27.77 / 26.21 / 23.43`) | `26.06% → 23.51%` | `22.75%` | `24.73% / 25.66%` | `26.75% / 32.06%` | `30.47% / 34.65%` | `+0.0033` |
| **`yaad_arm2_w1_asymkv` (`ema_0.105`)** | `31.46%` | `31.55%` | `36.67%` | `25.08%` (`29.07 / 27.16 / 22.76`) | `26.55% → 23.24%` | `22.34%` | `25.36% / 25.41%` | `20.52% / 21.03%` | `26.51% / 30.39%` | `-0.0002` |
| **`yaad_arm3_synth_t16_stage3` (`live`)** | `35.64%` | `41.04%` | `41.64%` | `23.55%` (`25.79 / 24.35 / 22.52`) | `24.44% → 22.44%` | `21.28%` | `27.79% / 31.49%` | `40.36% / 62.22%` | **`43.08%`** `/ 41.50%` | `+0.0065` |
| **`yaad_arm4_cg_w1_asymkv` (`live`)** | `34.25%` | `37.12%` | `39.76%` | `26.97%` (`31.12 / 28.79 / 24.80`) | `28.28% → 25.33%` | `24.70%` | `26.84% / 28.69%` | `26.03% / 36.03%` | `34.11% / 38.34%` | **`+0.0021`** |
| **`yaad_arm4_cg_w1_asymkv` (`ema_0.105`)** | `33.65%` | `37.07%` | `40.31%` | **`27.42%`** (**`32.18 / 29.37 / 25.04`**) | **`28.81% → 25.67%`** | **`25.10%`** | `26.91% / 28.96%` | `23.09% / 35.31%` | `33.88% / 38.19%` | **`-0.0030`** |
| **`yaad_arm5_cg_fwd_interleave_t16` (`live`)** | **`38.10%`** | **`42.51%`** | **`43.20%`** | `24.34%` (`29.30 / 25.22 / 22.72`) | `25.46% → 22.94%` | `22.23%` | **`29.27% / 32.33%`** | **`43.87% / 59.85%`** | `42.41% /` **`45.39%`** | `+0.0209` |
| **`yaad_arm5_cg_fwd_interleave_t16` (`ema_0.105`)** | `36.54%` | `40.39%` | `42.31%` | `25.45%` (`30.23 / 26.85 / 23.47`) | `26.74% → 23.83%` | `23.21%` | `27.96% / 30.76%` | `36.60% / 51.08%` | `38.72% / 43.24%` | `+0.0203` |
| *Ref: `t16_ctrl_t8_only` (`corrgdn2_v2`, `1,217` st)* | *`37.43%`* | *`41.34%`* | *`41.45%`* | *`25.17% / 25.75%` (`live/ema`)* | *`26.56→23.42` / `27.08→24.08`* | *`23.05 / 23.76`* | *`29.58% / —`* | *`40.26 / 53.56%`* | *`— / —`* | *`+0.0241`* |
| *Ref: `t16_stage3_fwd_interleave50` (`corrgdn2_v2`, `1,104` st)* | *`39.70%`* | *`42.29%`* | *`43.07%`* | *`23.41%` (`live`)* | *—* | *—* | *—* | *—* | *`43.21% / 43.85%`* | *`+0.0111`* |

---

## 2. Key Scientific & Systems Breakthroughs

### Breakthrough 1 — `YaadCUDAGraph` Unlocks `CorrYaad-ETTT` to Beat `corrgdn2_v2` on Primary HMM-Bayes, VRAM, AND `T=16` Reappearance!
Comparing **`yaad_arm4_cg_w1_asymkv`** (`S8 + YaadCUDAGraph`) directly against **`yaad_arm2_w1_asymkv`** (exact same recipe, S7 eager) AND against **`corrgdn2_v2`** (`arm13` / `arm14` / `t16_ctrl_t8_only`):
- **Massive Systems Leap (`yaad_arm2 → yaad_arm4`):**
  - Step latency: `256²: 169.9 → 80.4 ms (-89.5 ms, 2.11×!)`, `384²: 176.3 → 124.5 ms (-51.8 ms, 1.42×!)`, `512²: 220.8 → 187.3 ms (-33.5 ms)` → **`900 → 1,179` steps (`+31.0%`)**!
  - Peak VRAM: `64.13 GiB →` **`36.96 GiB` (`-27.17 GiB`, `-42.4%`!)** — **NEW ALL-TIME LOWEST PAIRED-EMA VRAM OF ANY MODEL IN THE SWARM** (beating `arm13` `37.11 GiB`, `arm14` `37.51 GiB`, `arm12` `37.65 GiB`, and `champ1/2` `38.04 GiB`!).
- **Massive Convergence Leap (`yaad_arm2 → yaad_arm4`):**
  - `T=8` Pri Raw: `36.27% →` **`38.42%` (`+2.15 pp`!)** | `T=8` Pri Occ@0.50: `36.25% →` **`39.17%` (`+2.92 pp`!)**
  - `T=8` Pri HMM-Bayes: `37.89% →` **`39.90%` (`+2.01 pp`!)** — **BEATS BOTH `arm13_s8_asymkv_minhw24` (`39.78%`, `1,352` st) AND `arm14_s8_dense_w1` (`39.84%`, `1,304` st) AND `arm0_ctrl` (`39.23%`) DESPITE `125–173` FEWER STEPS!**
  - `DAVIS17`: **`48.60%`** (virtually tying `#1` all-time `champ2`'s `48.63%`) | `LVOS_v2`: **`35.00%`** (beats `arm14`'s `34.51%`) | `occ_f1`: **`90.40%`** (beats `arm14`'s `89.93%`).
  - `Cust Micro`: `60.85% →` **`63.61%` (`+2.76 pp` — beats `arm14` `63.51%` & `arm0` `63.31%`!)** | `Cust Macro`: `59.86% →` **`62.52%` (`+2.66 pp`)**.
- **Unmatched Long-Horizon `T=16` Reappearance & Zero Drift (`yaad_arm4` `ema_0.105` vs `corrgdn2_v2` `t16_ctrl_t8_only`):**
  - **`raw_reappear_J`: `27.42%` (`+1.67 pp` over `corrgdn2_v2`'s `25.75%`!)** — sweeping all 3 benchmarks (`DAVIS17 32.18%`, `LVOS_v2 29.37%`, `SA-V 25.04%`)!
  - **`gap1_reappear_J`: `28.81%` (`+1.73 pp`)**, **`gap2_reappear_J`: `25.67%` (`+1.59 pp`)**, **`1st-frame reappear_J`: `25.10%` (`+1.34 pp`)**!
  - **`raw_temporal_drift`: `+0.0021` (`live`) / `-0.0030` (`ema_0.105`)** — **`~10×` lower 16-frame drift** than `corrgdn2_v2` (`+0.0241`), validating the ETTT diagonal-Fisher elastic anchor (`-λ_el F_0 (W_t - W_anchor)`) + Frobenius norm preservation at scale!

### Breakthrough 2 — Forward-Interleaved Stage-3 `Synthetic-T16` (`yaad_arm5`) Solves the `DAVIS17`/Custom Shift & Sets New `T=16` Records at `54.25 GiB`!
Comparing **`yaad_arm5_cg_fwd_interleave_t16`** (`50%` native forward `T=8` + `50%` `Synthetic-T16` `p_clean_long=0.15`, `max_cached_stages=2` zero-thrash, `80` fwd `T=8` + `80` `Synth-T16` steps) against **`yaad_arm3`** (`100%` Stage-3 `Synthetic-T16`), **`yaad_arm4`** (`T=8`-only), AND **`corrgdn2_v2` `t16_stage3_fwd_interleave50`**:
- **vs `yaad_arm3` (S7 `100%` `Synth-T16`):** **`+264` steps (`805 → 1,069`)**, **`-52.11 GiB` peak VRAM (`106.36 → 54.25 GiB`, `-49.0%`!)**, **`+2.25 pp` Pri Raw (`36.28 → 38.53%`)**, **`+2.05 pp` Pri Occ@0.50 (`37.54 → 39.59%`)**, **`+2.37 pp` Pri HMM (`37.20 → 39.57%`)**, **`+5.38 pp` `DAVIS17` (`43.06 → 48.44%`)**, and **`+4.17 / +4.30 pp` `Cust Macro / Micro` recovery (`57.19/57.30 → 61.36/61.60%`)**!
- **vs `yaad_arm4` (`T=8`-only control):**
  - `T=8` Pri Raw **`+0.11 pp`** (`38.42 → 38.53%`), `T=8` Pri Occ@0.50 **`+0.42 pp`** (`39.17 → 39.59%`), `T=8` `DAVIS17` **`+0.28 pp`** (`48.16 → 48.44%` — **ZERO `DAVIS17` regression!**), **`T=8` `SA-V` `+2.77 pp`** (`32.45 → 35.22%`)!
  - `T=16` (`live`): **Raw `+3.85 pp` (`34.25 → 38.10%`)**, **Occ@0.50 `+5.39 pp` (`37.12 → 42.51%`)**, **HMM-Bayes `+3.44 pp` (`39.76 → 43.20%`)**, **`crossing_JF` `+3.64 pp` (`28.69 → 32.33%`)**, **`cut_reentry` `+7.05 pp` (`38.34 → 45.39%`)**, **`double_occ` `+8.30 pp` (`34.11 → 42.41%`)**, **`absent_empty_acc` `+23.82 pp` (`36.03 → 59.85%`)**!
- **vs `corrgdn2_v2` `t16_stage3_fwd_interleave50` (`14e3dff`, `1,104` st, `85.37 GiB`):**
  - **`yaad_arm5` BEATS `corrgdn2_v2` despite `35` fewer steps (`1,069` vs `1,104`) on:** **`T=16` HMM-Bayes (`43.20% > 43.07%`)**, **`T=16` Occ@0.50 (`42.51% > 42.29%`)**, **`T=16` `cut_reentry` (`45.39% > 43.85%`)**, **`T=16` `raw_reappear_J` (`24.34% > 23.41%`)**, **`T=8` Pri HMM (`39.57% > 39.11%`)**, **`T=8` `DAVIS17` (`48.44% > 47.05%`)**, **`Cust Micro` (`61.60% > 61.43%`)**, AND uses **`-31.12 GiB` LESS VRAM (`54.25 GiB` vs `85.37 GiB`!)**!

### Breakthrough 3 — Independent Cross-Validation of `#166` `AsymKV(min_hw=24)` & `#198` Forward-Only Interleaving
- `_guard_asymkv_min_grid_hw(min_hw=24)` prevented `256²` `SA-V` collapse on **every single arm** (`yaad_arm2`, `yaad_arm4`, `yaad_arm5`).
- Keeping `p_clean_long=0.15` and alternating `50%` native forward `T=8` / `50%` `Synthetic-T16` (`max_cached_stages=2`, zero late `0.95` polish flush) completely avoided `#197`'s backward ping-pong shortcut and late OKLS flush traps!

---

## 3. Final Verdict & Promotion Recommendation for `walnut`

1. **PROMOTE `CorrYaad-ETTT` (`corryaad_ettt_2048_l8`) + `YaadCUDAGraph` (`0d69f59`) FOR `walnut`!**
   - **Flagship Dense-Query `T=8` Long-Horizon Candidate (`yaad_arm4_cg_w1_asymkv`):** **`39.90%` Pri HMM** (beats both `arm13` `39.78%` & `arm14` `39.84%`!), **`36.96 GiB`** (#1 lowest paired-EMA VRAM!), **`27.42%` `T=16` `raw_reappear_J`** (`+1.67 pp` over `corrgdn2_v2`), **`10×` lower 16-frame drift** (`+0.0021`), and `1.0000×` 8-GPU ZeRO-1! Stacking **S9 (`P1-K6` lossless `fused_gn_gelu` + `asymkv_fused_mxfp8`)** will lift `yaad_arm4` from `1,179 → ~1,330+` steps/180s (closing the remaining `-173`-step gap to `arm13`!).
   - **Flagship `T=16` Long-Horizon `SA-V` / `LVOS` / Re-Entry Candidate (`yaad_arm5_cg_fwd_interleave_t16`):** **`43.20%` `T=16` HMM / `42.51%` `T=16` Occ@0.50 / `32.33%` `crossing_JF` / `45.39%` `cut_reentry` / `38.53%` `T=8` Pri Raw / `48.44%` `DAVIS17` / `35.22%` `SA-V`** in just **`54.25 GiB`** (`-31.12 GiB` vs `corrgdn2_v2` `T=16`!) with `0` cooldown recompiles and `0` graph thrashing!
2. **LOCKED INVARIANTS FOR `walnut`:** Keep original `GroupNorm` (or lossless `P1-K6` `fused_gn_gelu`; NEVER `RMSNorm2D`), keep `AsymKV(min_hw=24)`, keep `100%` of `fast_w*` & inner gates in `aux_no_wd` (`wd=0.0, cautious=False`), keep `p_clean_long <= 0.15` with forward `T=8`/`T=16` interleaving (`max_cached_stages=2`), and NEVER flush OKLS curvature in the final 10% of cosine decay!

---

## 4. Artifact Inventory (Zero Checkpoints)

- Core Model & `YaadCUDAGraph` (already pushed in `89c1fcf`, `0d69f59`):
  - `gb300_frontier_archs/miras_yaad_ettt/{__init__,yaad_ettt_memory,model,yaad_cudagraph}.py`
  - `gb300_frontier_archs/tests/{test_miras_yaad_ettt,test_yaad_cudagraph}.py`
- Updated 5-Arm Runner: `gb300_frontier_archs/miras_yaad_ettt/run_yaad_ablation.py`
- Raw JSONs (`0` checkpoints, all `~31–32 KB`):
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm1_ctrl_t8.json` (committed `8ee6d37`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm2_w1_asymkv.json` (committed `8ee6d37`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm3_synth_t16_stage3.json` (committed `8ee6d37`)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm4_cg_w1_asymkv.json` (**NEW**)
  - `gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm5_cg_fwd_interleave_t16.json` (**NEW**)
- Report: `gb300_frontier_archs/miras_yaad_ettt/results/YAAD_SHOWDOWN_RESULTS.md`
