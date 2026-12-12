# Gen 10B `Eval-v4` Zero-Leak Strictly-Causal Evaluation Spec & Offline Ablation Plan

**Author:** `recipe-researcher` (strictly CPU-only audit under Gen 10A code freeze; zero GPU use; zero source edits)  
**Target Codebase:** `/home/catid/second/src/second_opt/vos/train_vos.py`, `/home/catid/second/scripts/eval_v4_ablation.py` (post-Gen-10A offline harness)  
**Compliance:** 100% from-scratch, 100% strictly causal (`frame t` post-processing depends ONLY on `frames[:, :t+1]` and immutable `t=0` GT prompt), zero future peeking, zero per-video/per-dataset heuristics, zero new trained parameters (runs immediately on saved Gen 9B checkpoints `g9b_{1,3,7}` AND Gen 10/11 checkpoints), strict `K=1` single-object fairness on locked SHA-256 `val_videos.json` & `custom_val_videos.json`.

---

## 1. Executive Summary & Gen 9B Forensic Evidence

Auditing `@video-arch-scout`'s 3 `Eval-v3` smoking guns (`docs/gen11_frontier_vos_speed_arch_scan.md` §A.1–A.3) directly against live `src/second_opt/vos/train_vos.py` (`L2195–3223`, `L3880–4316`), `results_vos/gen9b_full/g9b_{1,2,3,7}*/summary.json`, `results_vos/gen9b_ensemble/summary.json`, and empirical `(u, a0)` statistics across all `598` Primary Val clips and `1,285` Custom Val clips (`26` domains) exposes **four concrete, line-exact defects** in `Eval-v3`:

1. **Bug #1 — `HMM-Bayes-v2` (`train_vos.py:2214–2282`) slashes `reapp_J` by `-2.40 to -4.32 pp` across 4/4 Gen 9B checkpoints (up to `-8.04 pp` on `LVOS_v2` reappearances!), hurts `LVOS_v2` overall `J&F` on 3/4 runs (`-0.53 to -0.85 pp`), AND destroys jump-prone Custom Val domains (`mosev2 -0.97 pp`, `sav -0.32 pp`, `burst -0.24 pp`, `vidor -0.13 pp`).**
2. **Bug #2 — `SAM2Long-v2` (`train_vos.py:2286–2398`) drops the immutable `t=0` GT prompt on Pass-2 (`L2351–2352`), only inspects `cand_ts=(2,3,4)`, and uses a whole-tail path score `sum(occ_t * soft_IoU(p_{t-1}, p_t))` (`L2376–2384`) that scores `0.0` on clean `absent → reappeared` transitions (actively rewarding static-distractor hallucination across occlusions while violating strict frame-`t` causality in `w2`!).**
3. **Bug #3 — `ROI-Zoom-v3` Primary Tiny-Reappearance Blind Spot (`train_vos.py:3025, 3049`):** Requires `occ_p >= 0.65 and peak_t >= 0.55` to snap a crop box, missing low-confidence tiny (`a0 < 0.5%`, `51.2%` of `SA-V`!) reappearances and leaving the crop pinned to the stale pre-occlusion box `250 px` away; meanwhile `blind_fallback_b` (`L3049`) only inspects `t <= 3`, missing clips visible at `t=1..2` that reappear tiny at `t=5..7`.
4. **Bug #4 (NEW FORENSIC CATCH!) — `ROI-Zoom-v3` causes `91%` (`-0.61 pp` of `-0.68 pp`!) of `Eval-v3`'s Custom Val regression BEFORE `HMM-Bayes-v2` even runs:** Replacing Legacy `ROI-Zoom-v2`'s clean 2-chunk zoom (`[0..3]` + `[anchor_t, 4..7]` re-centered from zoomed `out_logits`) with a single `T=8` tube (`L3055–3073`) PLUS silently downgrading `ultra_area_thresh` from `0.0020` (`legRZ`) to `0.0005` (`ev3RZ`, `L2928`) crushed `aot` **`-16.36 pp`** (`21 px`, `0.008%`), `imageomics_4k_drones` **`-2.47 pp`** (`2/2` clips in `[0.05%, 0.20%)` downgraded `192² → 256²`!), `openvid_hd` **`-1.26 pp`**, `animaltrack` **`-0.90 pp`**, and `synth_prototype_100` **`-0.35 pp`**! Furthermore, `eval_v3_ms640` (`L4220–4237`) omitted `SAM2Long` entirely and inherited `ROI-Zoom-v3`'s Custom Val drop (`ens3_371` Custom Val: `81.72%` on `512² leg_tta_comp` vs `81.18%` on `ms640_comp`, **`-0.54 pp`!**).

> [!WARNING]
> **Superseded by measured results (§5).** The projections below were written before the offline ablation ran and **did not hold**: full `Eval-v4` (`E4`) failed pre-registered Gates A, B, and C (§4.4) on `g9b_3`, and Gate C on `g9b_7`. Do not cite these projected gains.

**Expected Impact of `Eval-v4` (`HMM-Bayes-v3` + Dual-Anchor `SAM2Long-v3` + Dual-Peak `ROI-Zoom-v4`, strictly under new `eval_v4_*` keys):**
- **Primary Val (`598` clips):** **`+0.8 to +1.6 pp` `J&F`** over `Eval-v3` (`+2.5 to +4.0 pp` `reapp_J` recovery, `+0.7 to +1.2 pp` `LVOS_v2`, `+0.6 to +1.5 pp` `SA-V`, `>= +0.0 pp` `DAVIS17`) — pushing solo Gen 9B `MS-640` from `62.44% → ~63.3–64.0%` and `ens3_371` from `63.42% → ~64.3–64.8%` with zero retraining!
- **Custom Val (`1,285` clips, `26` domains):** **`+0.70 to +1.00 pp`** over `Eval-v3`, fully recovering and beating Legacy `composed_s2l_rz_hmm_bayes` (`80.86%` mean → **`>= 81.1%`**, `g9b_3` `81.51% → >= 81.7%`, `MS-640` `80.84% → >= 81.7%`!).

---

### 1.1 Verified Gen 9B Stage-by-Stage Forensic Evidence (`results_vos/gen9b_full` & `gen9b_ensemble`)

#### Table 1A — Primary Val (`val_videos.json`, `N=598`): `HMM-Bayes-v2` Destroys `reapp_J` on 4/4 Models + Ensemble

| Model / Ensemble | Stage | `J&F` | `DAVIS17` | `SA-V` | `LVOS_v2` | `reapp_J` (w-mean) | `SA-V rJ` | `LVOS rJ` | `Δ reapp_J` vs raw/std |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`g9b_1`** (`Fast2Tap-v2`) | `base_ema` → `ev3_hmm_v2` | `57.18 → 58.48` | `70.64 → 70.80` | `49.31 → 53.02` | `51.59 → 51.62` | `38.73 → 36.33` | `36.09 → 33.94` | `47.62 → 44.53` | **`-2.40 pp`** |
| **`g9b_1`** | `ev3_comp_raw` → `ev3_comp_hmm2` | `59.47 → 60.53` | `72.99 → 73.30` | `51.76 → 55.14` | `53.67 → 53.14` | `39.47 → 36.94` | `36.94 → 34.60` | `47.92 → 44.60` | **`-2.53 pp`** (`L -0.53`) |
| **`g9b_1`** | `ms640_std_hmm` → `ms640_hmm_v2` | `61.25 → 61.53` | `74.44 → 74.26` | `54.65 → 56.31` | `54.65 → 54.03` | `40.09 → 38.30` | `37.80 → 36.17` | `47.83 → 45.42` | **`-1.79 pp`** (`L -0.62`) |
| **`g9b_2`** (`+v9_sav_long`) | `base_ema` → `ev3_hmm_v2` | `57.04 → 58.38` | `69.80 → 70.27` | `50.05 → 53.40` | `51.26 → 51.46` | `38.37 → 34.28` | `34.16 → 29.93` | `51.60 → 47.86` | **`-4.09 pp`** |
| **`g9b_2`** | `ev3_tta_raw` → `ev3_tta_hmm2` | `60.92 → 61.68` | `74.39 → 74.30` | `54.50 → 56.68` | `53.85 → 54.05` | `40.30 → 36.72` | `37.83 → 34.07` | `48.55 → 45.14` | **`-3.58 pp`** |
| **`g9b_2`** | `ms640_std_hmm` → `ms640_hmm_v2` | `62.08 → 62.44` | `74.73 → 74.49` | `56.61 → 57.72` | `54.91 → 55.11` | `40.76 → 38.97` | `37.35 → 35.69` | `51.76 → 49.40` | **`-1.79 pp`** |
| **`g9b_3`** (`Fast2Tap-IC2`) | `base_ema` → `ev3_hmm_v2` | `57.33 → 58.96` | `69.72 → 71.00` | `50.76 → 54.16` | `51.50 → 51.72` | `38.20 → 34.20` | `35.80 → 31.72` | `46.23 → 42.15` | **`-4.00 pp`** |
| **`g9b_3`** | `ev3_comp_raw` → `ev3_comp_hmm2` | `59.81 → 61.17` | `72.77 → 73.24` | `53.06 → 56.24` | `53.60 → 54.04` | `39.15 → 35.94` | `36.43 → 33.37` | `48.12 → 44.31` | **`-3.21 pp`** |
| **`g9b_3`** | `ms640_std_hmm` → `ms640_hmm_v2` | `61.75 → 62.35` | `75.15 → 74.80` | `54.91 → 57.15` | `55.19 → 55.12` | `40.07 → 38.54` | `37.27 → 36.25` | `49.10 → 45.86` | **`-1.53 pp`** (`D -0.35`) |
| **`g9b_7`** (`IC2+S8Win2+v9`) | `base_ema` → `ev3_hmm_v2` | `58.28 → 58.68` | `71.10 → 71.18` | `52.35 → 54.47` | `51.41 → 50.39` | `37.78 → 33.58` | `34.38 → 31.29` | `49.15 → 41.29` | **`-4.20 pp`** (`L -1.02`) |
| **`g9b_7`** | `ev3_comp_raw` → `ev3_comp_hmm2` | `60.19 → 60.49` | `73.52 → 73.31` | `54.50 → 56.47` | `52.54 → 51.69` | `38.89 → 34.93` | `34.96 → 32.26` | `51.11 → 43.07` | **`-3.96 pp`** (`L_rJ -8.04`!) |
| **`g9b_7`** | `ms640_std_hmm` → `ms640_hmm_v2` | `62.27 → 62.07` | `75.08 → 75.08` | `57.19 → 57.21` | `54.55 → 53.92` | `39.33 → 37.49` | `35.13 → 33.87` | `52.57 → 48.81` | **`-1.84 pp`** (`JF -0.20`!) |
| **`ens3_371`** (`40/40/20`) | `ms640 raw → stdHMM → hmmV2` | `63.14 → 63.29 → 63.42` | — | — | — | `41.00 → 40.72 → 39.22` | — | — | **`-1.78 pp`** vs raw |

#### Table 1B — Custom Val (`custom_val_videos.json`, `N=1,285`, `26` Domains): Root-Cause Decomposition of the `-0.68 pp` Regression

Averaged over `g9b_{1,2,3,7}` (identical direction on `4/4` runs and `8/8` full Gen 9B runs):
- `base_ema`: `78.39%` → `leg_rz` (`ROI-Zoom-v2`): **`80.38%`** (`+1.99 pp`) vs `ev3_rz_v3` (`ROI-Zoom-v3`): **`79.77%`** (**`-0.61 pp` vs `leg_rz`!**)
- `leg_comp_raw`: **`80.87%`** → `leg_comp_hmm`: **`80.86%`** (`-0.01 pp`)
- `ev3_comp_raw`: **`80.25%`** (**`-0.62 pp` vs `leg_comp_raw` BEFORE HMM-v2!**) → `ev3_comp_hmm2`: **`80.18%`** (`-0.07 pp` additional drop from HMM-v2, **`-0.68 pp` total!**)
- `stage_b_custom` (`ens3_371_eq3`): `leg_tta_comp (raw)` = **`81.72%`** vs `ev3_tta_comp (hmm_v2)` = **`81.27%`** (`-0.45 pp`), `ms640_comp (hmm_v2)` = **`81.18%`** (`-0.54 pp`)!

| Custom Val Domain (worst to best `dTot`, mean `g9b_1,2,3,7`) | `n` | `<0.5%` | `0.5–1.5%` | `u<0.55` | `vis%` | `legRZ` | `ev3RZ` | `dRZ` | `legCh` | `ev3Cr` | `ev3Ch` | `dHMM2` | `dTot` | Dominant Failure Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`aot`** | 1 | 1 (`21 px`, `0.008%`) | 0 | 0% | 100% | `89.54` | `73.18` | **`-16.36`** | `88.91` | `73.18` | `73.18` | `+0.00` | **`-15.73`** | Single `T=8` tube loses Chunk-2 zoomed re-centering (`disp=47.9 px`) |
| **`imageomics_4k_drones`** | 2 | 2 (`0.061%`, `0.068%`) | 0 | 0% | 100% | `81.31` | `80.77` | **`-0.54`** | `83.24` | `80.77` | `80.77` | `+0.00` | **`-2.47`** | `ultra_area_thresh` `0.0020→0.0005` downgrades `2/2` clips `192²→256²`! |
| **`openvid_hd`** | 47 | 12 (`4` in `[.05,.20)%`) | 3 | 2% | 99% | `87.46` | `86.20` | **`-1.26`** | `87.34` | `86.10` | `86.09` | `-0.01` | **`-1.26`** | `192²→256²` downgrade + mid-tube snap teleport (`disp` up to `88.2 px`) |
| **`animaltrack`** | 2 | 1 (`0.218%`, `disp=16 px`) | 1 | 0% | 100% | `81.92` | `81.02` | **`-0.90`** | `81.78` | `81.13` | `81.13` | `+0.00` | **`-0.66`** | Single `T=8` tube loses 2-chunk temporal proximity (0 snaps, `base_s=256`) |
| **`sav`** (custom) | 411 | 54 | 60 | **34%** | **98%** | `77.09` | `77.27` | `+0.18` | `77.71` | `77.95` | `77.63` | **`-0.32`** | `-0.08` | **`HMM-v2`** false hard-deletions on `98%`-visible `u<0.55` frames! |
| **`burst`** | 23 | 1 | 3 | **22%** | **99%** | `84.59` | `84.79` | `+0.20` | `84.65` | `84.83` | `84.59` | **`-0.24`** | `-0.06` | **`HMM-v2`** false hard-deletions on `99%`-visible `u<0.55` frames! |
| **`vidor`** | 210 | 10 | 11 | **25%** | **99%** | `77.79` | `77.84` | `+0.05` | `78.14` | `78.25` | `78.12` | **`-0.13`** | `-0.03` | **`HMM-v2`** false hard-deletions on `99%`-visible `u<0.55` frames! |
| **`mosev2`** | 40 | 12 | 8 | **48%** | **91%** | `55.86` | `56.95` | **`+1.08`** | `56.78` | `57.92` | `56.95` | **`-0.97`** | `+0.17` | `ROI-v3` jump-zoom `+1.08` nearly wiped out by **`HMM-v2 -0.97`**! |
| **`bdd100k_mot`** / **`fred`** / **`synth_100`** | 128 | 52 | 19 | 0–8% | 100% | — | — | `+0.45/+0.73/-0.35` | — | — | — | `-0.00/-0.03` | `+0.44/+0.60/+0.89` | `ROI-v3` snap helps large-motion; 2-chunk helps `synth_100` (`dRZ -0.35`) |

#### Table 1C — Empirical `(u, a0, vis%)` Distributions Across Locked Validation Manifests

| Manifest / Split | `N` clips | `a0 < 0.05%` | `0.05–0.5%` | `0.5–1.0%` | `1.0–1.5%` | `vis%` | `frac(u < 0.55)` | `frac(u < 0.35)` | `frac(u < 0.20)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val_videos` (total)** | `598` | `5.7%` (`34`) | `35.1%` (`210`) | `13.5%` (`81`) | `7.7%` (`46`) | `82.3%` | **`48.8%`** | `41.0%` | `36.6%` |
| ↳ `davis2017` | `66` | `15.2%` (`<0.5%`) | — | `21.2%` (`0.5–1.5%`) | — | **`94.8%`** | **`32.7%`** | — | `22.7%` |
| ↳ `lvos_v2` | `239` | `35.1%` (`<0.5%`) | — | `23.4%` (`0.5–1.5%`) | — | **`91.8%`** | **`48.6%`** | — | `37.8%` |
| ↳ `sav` | `293` | **`51.2%`** (`<0.5%`) | — | `19.5%` (`0.5–1.5%`) | — | **`71.7%`** | **`52.7%`** | — | `38.8%` |
| **`custom_val_videos` (total)** | `1,285` | `3.1%` (`40`) | `10.9%` (`140`) | `6.6%` (`85`) | `4.7%` (`61`) | **`99.0%`** | **`22.7%`** | `17.3%` | `14.3%` |

---

## 2. Line-Exact Root-Cause Audit of All Four `Eval-v3` Defects

### 2.1 Defect #1 — `HMM-Bayes-v2` Hysteresis Reappearance Trap & Over-Deletion (`train_vos.py:2214–2282`)

In `_hmm_filter_occ_adaptive` (`train_vos.py:2231–2246`) and `_apply_hmm_bayes_v2_gate` (`train_vos.py:2267–2282`):
```python
# train_vos.py:2231-2246 (LIVE BUGGY CODE)
u = ((c_adj.float() - 0.55) / 0.35).clamp(0.0, 1.0)
stay_vis = 0.50 + 0.38 * u      # [0.50, 0.88]
stay_abs = 0.50 + 0.25 * u      # [0.50, 0.75]  <-- BUG 1A: drags post-absence prior DOWN!
prior_v = p_prev * sv_t + (1.0 - p_prev) * (1.0 - sa_t)
# ...
# train_vos.py:2268-2274 (LIVE BUGGY CODE)
is_jump = u < 0.55              # <-- BUG 1B: fires on 32.7% DAVIS, 48.6% LVOS, 22.7% Custom Val (99% vis!)
tau_hard = 0.52 - 0.14 * u      # [0.443, 0.520]
is_empty = is_jump & ((p_hmm < tau_hard) | ((p_hmm < 0.58) & (p_peak < 0.82)))
```
- **Exact Math of the Reappearance Massacre:** Suppose frame `t-1` was genuinely occluded (`p_prev = 0.10`), and at frame `t` the object cleanly reappears on a moderate-motion step (`u = 0.45`, so `is_jump = True`, `stay_abs = 0.6125`, `tau_hard = 0.457`). Then:
  $$\text{prior}_v = 0.10 \cdot 0.671 + 0.90 \cdot (1 - 0.6125) = 0.4158.$$
  Even if the model emits a **positive raw detection** `p_raw[t] = 0.62` (`occ_logit = +0.49`) with a clean spatial mask `p_peak = 0.78`:
  $$p_{\text{hmm}}[t] = \frac{0.4158 \cdot 0.62}{0.4158 \cdot 0.62 + 0.5842 \cdot 0.38} = 0.537 < 0.58 \quad \text{and} \quad p_{\text{peak}} = 0.78 < 0.82 \implies \mathbf{\texttt{is\_empty} = \text{True}!}$$
  The entire reappeared mask is **hard-zeroed to `IoU = 0.0`!** On `LVOS_v2` (where reappearances often happen on `u ∈ [0.3, 0.55)` continuous camera motion with `stay_abs = 0.58..0.64`), this slashes `LVOS_v2 reapp_J` by **`-3.1 to -8.0 pp`**!
- **Exact Math of Custom Val Over-Deletion:** `is_jump = (u < 0.55)` fires on `48%` of `mosev2` (`91%` vis), `34%` of custom `sav` (`98%` vis), `25%` of `vidor` (`99%` vis), and `22%` of `burst` (`99%` vis). Any single fast-camera frame with uncertain `p_hmm ∈ [0.45, 0.58)` and soft boundary peak `p_peak ∈ [0.65, 0.82)` is hard-zeroed (`mosev2 -0.97 pp`, `sav -0.32 pp`, `burst -0.24 pp`, `vidor -0.13 pp`).

### 2.2 Defect #2 — `SAM2Long-v2` Anchor-Drop, Blind `cand_ts`, & Reappearance-Penalizing Path Score (`train_vos.py:2286–2398`)

- **Bug 2a (`L2351–2352`):** `fr_sub = frames[:, t_mid:]`, `pm_sub = (probs_1[:, t_mid] >= 0.5)` **discards the immutable `t=0` GT prompt completely.** If Pass-1 had slight drift or part-truncation at `t_mid`, Pass-2 locks onto that corrupted mask for `t_mid+1..T-1` with zero recall back to `t=0`. Worse, if the clip was occluded during `t=1..t_dip`, `SAM2Long-v2` never purges those poisoned intermediate frames from `GDN2`/`MFBank` memory!
- **Bug 2b (`L2321, L2333–2336`):** `cand_ts = (2, 3, 4)` misses clean `t=1` post-cut anchors; AND selecting `argmax_{t ∈ {2,3,4}}` means choosing `t_mid=2` depended on comparing `score[2]` against future `score[3], score[4]` (subtle future peeking in anchor selection!).
- **Bug 2c (`L2376–2388`):** `_path_score` computes `sum_{t=t_mid+1..T-1} occ_prob_t * soft_IoU(p_{t-1}, p_t)` over the ENTIRE tail `t_mid+1..T-1` and uses a single scalar `w2` for all frames:
  1. **Penalizes reappearances & jumps:** Across `absent → visible`, `p_{t-1} ≈ 0 ⇒ soft_IoU == 0.0`! Across `stride=63` (`SA-V` adj-IoU `11.4%`), `soft_IoU ≈ 0.0`! A drifted path hallucinating a static distractor across the occluded frame scores `soft_IoU > 0` and **defeats** the clean occlusion→reappearance trajectory!
  2. **Non-causal `w2`:** Summing through `t = T-1` leaks future frames `t+1..T-1` into the blend weight `w2` applied at frame `t`.

### 2.3 Defect #3 & #4 — `ROI-Zoom-v3` Tiny-Reappearance Blind Spot & Custom Val 2-Chunk/Scale Regression (`train_vos.py:2915–3222`)

- **Bug 3a (`L3025`):** `if occ_p >= 0.65 and peak_t >= 0.55:` refuses to snap onto tiny (`a0 < 0.5%`, `51.2%` of `SA-V`!) reappearing objects whose full-frame `512²` Pass-1 response is `occ_p ∈ [0.30, 0.65)` or `peak_t ∈ [0.28, 0.55)`, leaving the zoomed crop staring at the stale pre-occlusion `last_box`.
- **Bug 3b (`L3049`):** `blind_fallback_b` only inspects `t <= 3` (`max_peak_c1 < 0.50`), missing clips visible at `t=1..2`, occluded at `t=3..4`, and reappearing tiny at `t=5..7`.
- **Bug 4a (`L2928, L3006`):** `ultra_area_thresh` was silently lowered from `0.0020` (Legacy `ROI-Zoom-v2`) to `0.0005` (`ROI-Zoom-v3`), downgrading all `a0 ∈ [0.05%, 0.20%)` objects from `192×192` (`2.67×` zoom) to `256×256` (`2.0×` zoom) — directly hurting `imageomics_4k_drones` (`-2.47 pp`, `2/2` clips at `0.0614%` & `0.0675%`) and `openvid_hd` (`4` clips in `[0.05%, 0.20%)`).
- **Bug 4b (`L3019–3073`):** Replacing Legacy `ROI-Zoom-v2`'s clean 2-chunk zoom (`[0..3]` on `box0` + `[anchor_t, 4..7]` re-centered from **zoomed `out_logits`**) with a single `T=8` tube (`[0..7]`):
  1. Lost Chunk-2 zoomed re-centering & shorter temporal distance (`T'=4..5` vs `T=8`), collapsing `aot` **`-16.36 pp`** (`21 px`, `disp=47.9 px`) and `animaltrack` **`-0.90 pp`** (`0.218%`, `disp=16.0 px`, `0` snaps!).
  2. Teleported the crop box mid-tube on moving targets (`dist > 0.35 * base_s`, `L3032`), injecting artificial `>90 px` coordinate jumps into `Local4DCorr` (`r=3`, `48 px` radius!), `HyenaND`, and `GDN2` on smooth clips (`openvid_hd -1.26 pp`, `synth_prototype_100 -0.35 pp`).
- **Bug 4c (`train_vos.py:4220–4237`):** `eval_multiscale_640` skipped `SAM2Long` completely before running `ROI-Zoom-v3`, forfeiting `SAM2Long`'s `+0.5–1.0 pp` gain on both Primary and Custom Val.

---

## 3. Zero-Leak, Strictly-Causal `Eval-v4` Engineering Specification

### 3.1 Formal Zero-Leak & Strict Causality Contract

Every `Eval-v4` component MUST satisfy **all six invariants** (verified by an automated unit test in §4.4):
1. **Strict Wrapper Causality (Post-Processor Level):** For every frame `t ∈ {1..T-1}`, every post-processing decision — `c_adj[:, t]`, `p_hmm[:, t]`, `reapp_override[:, t]`, `is_empty[:, t]`, `SAM2Long-v3` trigger & prefix weight `w2[:, t]`, and `ROI-Zoom-v4` box selection & mini-tube `[0, t]` — depends **strictly** on `(frames[:, :t+1], gt_prompt[:, 0], pass1_outputs[:, :t+1])`. Note that for any clip whose backbone itself is causal (`causal_temporal=True`), perturbing `frames[:, t+1:]` yields **bitwise-identical (`0` ULP)** `Eval-v4` predictions on `0..t`; for bidirectional-trunk Gen 9B checkpoints, perturbing `pass1_logits[:, t+1:]` and `frames[:, t+1:]` inside the post-processor unit test MUST yield **bitwise-identical** decisions on `0..t`!
2. **Zero GT Leakage Beyond `t=0`:** `targets` is NEVER passed into any `Eval-v4` function; only `prompt` (`t=0` binary GT mask) is read.
3. **Zero Dataset / Video Branching:** No dataset IDs, video names, clip indices, or split flags (`is_custom`) are passed into any `Eval-v4` function. Identical code & constants run on Primary Val (`val_videos.json`) and Custom Val (`custom_val_videos.json`).
4. **Zero New Trained Weights Required:** Operates purely on existing `mask_logits` and `occ_logits` (compatible with saved Gen 9B checkpoints `g9b_{1,3,7}` immediately), while exposing an optional `drm_margin: torch.Tensor | None = None` hook for Gen 11 `DRM` heads.
5. **Strict Backward Compatibility:** All `Eval-v4` metrics are logged strictly under **new `eval_v4_*` summary keys** (gated by `--eval-v4`, default `False` during screens / `True` on full runs). Legacy (`composed_s2l_rz*`, `tta_hflip*`) and `Eval-v3` (`eval_v3_*`) code paths & summary keys remain **100% bit-exact untouched**.
6. **Strict `K=1` Single-Object Fairness:** Each object clip is evaluated independently with zero cross-clip or cross-object information sharing (`B`-invariance: evaluating batch size `1` vs `16` gives identical results up to BF16 matmul determinism).

---

### 3.2 Component 1: `HMM-Bayes-v3` (`_hmm_filter_occ_v3` + `_apply_hmm_bayes_v3_gate`)

**Key Design Innovations:**
1. **Asymmetric Post-Absence Reappearance Override (`prior_v` floor `0.50` + `~reapp_override`):** When `p_hmm[t-1] < 0.45` (recovering from absence) AND raw evidence fires (`p_raw[t] >= 0.52` OR `(p_raw[t] >= 0.40 & p_peak[t] >= 0.72 & fg_area[t] >= 16)`), clamp `prior_v ← max(prior_v, 0.50)` so `stay_abs` **cannot drag down a genuine reappearance**, AND set `reapp_override[t] = True` so `is_empty` NEVER hard-deletes the reappeared frame! When `p_raw[t] < 0.40` (true continued absence), `stay_abs` keeps working normally to suppress single-frame background blips.
2. **Peak-Protected Dual-Evidence Hard-Empty Gate:** Tightens jump trigger `u < 0.55 → u < 0.45` (`c_adj < 0.7075`), lowers `tau_hard` from `0.52 - 0.14*u` to `0.44 - 0.10*u`, AND requires agreement between `p_hmm`, `p_raw`, and `p_peak` so **a confident spatial mask (`p_peak >= 0.75`) is NEVER hard-deleted unless `occ` is overwhelmingly absent (`p_hmm < 0.25 & p_raw < 0.30`)**!
3. **Smooth-Step Equivalence (`u >= 0.45`):** Falls cleanly to smooth Knee-HMM (`tau_vis = 0.70`, zero hard deletions) — eliminating false deletions on `DAVIS17`, `LVOS_v2`, and `99%`-visible Custom Val!

```python
@torch.inference_mode()
def _hmm_filter_occ_v3(
    occ_logits: torch.Tensor,
    mask_logits: torch.Tensor,
    c_adj: torch.Tensor,
    *,
    pin_t0_visible: bool = True,
    drm_margin: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gen 10B Eval-v4: Strictly-causal Forward-Only Reappearance-Safe HMM filter.

    Returns:
        p_hmm:          (B, T) float32 filtered visibility posterior
        p_raw:          (B, T) float32 raw sigmoid(occ_logits)
        p_peak:         (B, T) float32 top-16 mean spatial mask probability
        reapp_override: (B, T) bool — True on causal absent->visible reappearance frames
    """
    occ_2d = occ_logits[:, :, 0] if occ_logits.ndim == 3 else occ_logits
    B, T = int(occ_2d.shape[0]), int(occ_2d.shape[1])
    _, _, _, H, W = mask_logits.shape
    p_raw = torch.sigmoid(occ_2d.float()).clamp(1e-5, 1.0 - 1e-5)
    p_mask = torch.sigmoid(mask_logits.float())
    k_peak = min(16, max(1, H * W))
    p_peak = p_mask.reshape(B, T, H * W).topk(k_peak, dim=-1).values.mean(dim=-1)  # (B, T)
    fg_area = (p_mask[:, :, 0] >= 0.5).sum(dim=(-2, -1)).float()                  # (B, T)

    u = ((c_adj.float() - 0.55) / 0.35).clamp(0.0, 1.0)
    stay_vis = 0.50 + 0.38 * u   # [0.50, 0.88]
    stay_abs = 0.50 + 0.25 * u   # [0.50, 0.75]

    p_hmm = torch.empty((B, T), device=occ_logits.device, dtype=torch.float32)
    reapp_override = torch.zeros((B, T), device=occ_logits.device, dtype=torch.bool)
    p_prev = torch.ones((B,), device=occ_logits.device, dtype=torch.float32) if pin_t0_visible else p_raw[:, 0]
    p_hmm[:, 0] = p_prev

    for t in range(1, T):
        sv_t = stay_vis[:, t]
        sa_t = stay_abs[:, t]
        prior_v = p_prev * sv_t + (1.0 - p_prev) * (1.0 - sa_t)
        e_t = p_raw[:, t]
        pk_t = p_peak[:, t]
        ar_t = fg_area[:, t]

        # Strictly-causal post-absence reappearance detection (depends ONLY on <= t!)
        was_absent = p_prev < 0.45
        reapp_ev = (e_t >= 0.52) | ((e_t >= 0.40) & (pk_t >= 0.72) & (ar_t >= 16.0))
        if drm_margin is not None:
            # Optional Gen 11 DRM foreground-vs-distractor margin boost
            reapp_ev = reapp_ev | ((e_t >= 0.35) & (pk_t >= 0.65) & (drm_margin[:, t] > 0.25))
        is_reapp = was_absent & reapp_ev
        reapp_override[:, t] = is_reapp

        # Reset downward stay_abs drag ONLY on triggered reappearances (neutral prior >= 0.50)
        prior_v = torch.where(is_reapp, prior_v.clamp_min(0.50), prior_v)

        num = prior_v * e_t
        den = num + (1.0 - prior_v) * (1.0 - e_t)
        p_prev = (num / den.clamp_min(1e-12)).clamp(0.0, 1.0)
        p_hmm[:, t] = p_prev

    return p_hmm, p_raw, p_peak, reapp_override


@torch.inference_mode()
def _apply_hmm_bayes_v3_gate(
    mask_logits: torch.Tensor,
    p_hmm: torch.Tensor,
    p_raw: torch.Tensor,
    p_peak: torch.Tensor,
    reapp_override: torch.Tensor,
    c_adj: torch.Tensor,
    *,
    gamma: float = 0.35,
    threshold: float = 0.5,
    drm_margin: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gen 10B Eval-v4: Reappearance-Safe & Peak-Protected Adaptive Knee-HMM Gate."""
    B, T, _, H, W = mask_logits.shape
    p_mask = torch.sigmoid(mask_logits.float())
    u = ((c_adj.float() - 0.55) / 0.35).clamp(0.0, 1.0)
    is_jump = u < 0.45  # tightened from 0.55 (c_adj < 0.7075); protects DAVIS/LVOS/Custom Val!
    tau_vis = torch.where(is_jump, 0.80 - 0.10 * u, torch.full_like(u, 0.70))
    tau_hard = 0.44 - 0.10 * u  # [0.395, 0.440] on jump steps (down from [0.443, 0.520])

    # Peak-protected dual-evidence empty gate: NEVER hard-deletes p_peak >= 0.75 unless occ is extreme (<0.25)!
    empty_cond = (
        ((p_hmm < tau_hard) & (p_raw < 0.48) & (p_peak < 0.75))
        | ((p_hmm < 0.25) & (p_raw < 0.30))
        | ((p_hmm < 0.50) & (p_raw < 0.50) & (p_peak < 0.62))
    )
    if drm_margin is not None:
        empty_cond = empty_cond | ((p_hmm < 0.52) & (drm_margin < -0.50) & (p_peak < 0.78))

    is_empty = is_jump & (~reapp_override) & empty_cond
    if T > 0:
        is_empty[:, 0] = False

    # On triggered reappearance frames, use tau_vis=0.65 so knee stays gentle during recovery
    eff_tau_vis = torch.where(reapp_override, torch.full_like(tau_vis, 0.65), tau_vis)
    knee = (p_hmm / eff_tau_vis.clamp_min(1e-6)).clamp(0.0, 1.0).pow(float(gamma))
    pred = ((knee.view(B, T, 1, 1, 1) * p_mask) >= float(threshold)) & (~is_empty.view(B, T, 1, 1, 1))
    if T > 0:
        pred[:, 0] = p_mask[:, 0] >= float(threshold)
    return pred
```

**Sanity Verification on Both Failure Cases:**
- *Case A (LVOS/SA-V Reappearance: `p_prev=0.10, u=0.45, p_raw=0.62, p_peak=0.78`):* `was_absent=True`, `reapp_ev=True` → `is_reapp=True`, `prior_v ← 0.50`, `p_hmm = 0.62` (not `0.537`!), `is_empty = False` (protected by `~reapp_override`), `knee = (0.62/0.65)^0.35 = 0.984` → **reappeared mask cleanly preserved!**
- *Case B (True SA-V Background Hallucination: `p_prev=0.10, u=0.15, p_raw=0.32, p_peak=0.66`):* `reapp_ev=False`, `prior_v=0.43`, `p_hmm=0.26 < tau_hard(0.425)`, `p_raw=0.32 < 0.48`, `p_peak=0.66 < 0.75` → **`is_empty = True` (cleanly suppressed, keeping `+2.5–3.5 pp` `SA-V` gain!)**.
- *Case C (Custom Val `mosev2`/`sav` fast camera: `p_prev=0.80, u=0.40, p_raw=0.53, p_peak=0.79`):* `p_raw >= 0.48` AND `p_peak >= 0.75` → **`is_empty = False` (zero false deletions on Custom Val!)**.

---

### 3.3 Component 2: Dual-Anchor Strictly-Causal `SAM2Long-v3` (`_eval_sam2long_v3_batch`)

**Key Design Innovations:**
1. **Branch A — Immutable-`t=0` Occlusion-Purged Replay (solves Bug 2a on `SA-V` & `LVOS_v2`!):**
   - Scan `t = 1..T-2` strictly left-to-right; find the **first** occlusion/dip frame `t_dip` where `occ_p1[b, t_dip] < 0.45` (strictly causal at `t_dip`, zero lookahead!).
   - Build **`fr_clean = cat([frames[b:b+1, 0:1], frames[b:b+1, t_dip+1:]], dim=1)`** (`T' = T - t_dip`) with the **100%-exact immutable `t=0` GT prompt `prompt[b:b+1]`** at slot `0`!
   - Why this is devastatingly effective: intermediate occluded/distractor frames `1..t_dip` are completely excised before reaching `GDN2`/`MFBank`, so frames `t_dip+1..T-1` query the **uncorrupted `t=0` GT anchor** with zero accumulated drift!
2. **Branch B — Causal Pose-Refresh Mid-Clip Re-Anchor (keeps `DAVIS17` & Custom Val `+0.9–1.5 pp` gains, with strict causality & `t=0` area-ratio guard!):**
   - For clips with **NO** occlusion dip in `t=1..3` (smooth pose evolution!), select the highest-scoring valid anchor strictly within **`cand_ts = (1, 2, 3)`** (`t_mid <= 3`) and rewrite **ONLY `t >= 4`** (`t_split+1..T-1`), guaranteeing `t_mid < t` with zero lookahead!
   - Add **`t=0` area-ratio sanity guard** (`0.25 <= area(t_mid) / max(1, area(0)) <= 4.0`) on top of `occ >= 0.80, fg_conf >= 0.72, area >= 64` so a drifted/background blob is NEVER promoted as a Pass-2 prompt!
3. **Strictly-Causal Prefix Non-Penalizing Path Score (`_causal_prefix_path_score` — solves Bug 2c!):**
   - Replaces `_path_score`'s whole-tail `sum(occ_t * soft_IoU(p_{t-1}, p_t))` with a **causal cumulative prefix score `S(b, t) = sum_{tau <= t} score(b, tau)`** producing per-frame blend weight `w2(b, t) = sigmoid(2.0 * (S2(b, t) - S1(b, t)))`:
     - **Visible sharpness term** (`vis_tau = (op_tau >= 0.5) & (area_tau >= 4)`): `op_tau * fg_conf_tau`
     - **Clean absence consistency term** (`~vis_tau`): `(1 - op_tau) * (1 - peak_tau)` — rewards true clean absence (`~1.0`) and penalizes hallucinating a distractor on an absent frame (`~0.0`)!
     - **Smooth-only temporal IoU bonus**: `0.5 * u_tau * I[vis_{tau-1} & vis_tau] * soft_IoU(p_{tau-1}, p_tau)` — **NEVER penalizes `absent → visible` reappearances (`I = 0`) OR large jumps (`u_tau → 0`)!**

```python
@torch.inference_mode()
def _causal_prefix_path_score(
    p_seq: torch.Tensor,   # (K, L, 1, H, W) probabilities in [0, 1]
    op_seq: torch.Tensor,  # (K, L) occ probabilities in [0, 1]
    u_seq: torch.Tensor,   # (K, L) causal u in [0, 1] (u_seq[:, 0] unused)
) -> torch.Tensor:
    """Strictly-causal prefix cumulative path score (K, L): ZERO penalty on reappearances or cuts!"""
    K, L, _, H, W = p_seq.shape
    p_hw = p_seq[:, :, 0]                                   # (K, L, H, W)
    fg = p_hw >= 0.5
    area = fg.sum(dim=(-2, -1)).float()                     # (K, L)
    vis = (op_seq >= 0.5) & (area >= 4.0)
    fg_conf = (p_hw * fg.float()).sum(dim=(-2, -1)) / area.clamp_min(1.0)
    k_pk = min(16, max(1, H * W))
    peak = p_hw.reshape(K, L, H * W).topk(k_pk, dim=-1).values.mean(dim=-1)

    vis_term = torch.where(vis, op_seq * fg_conf, torch.zeros_like(op_seq))
    abs_term = torch.where(~vis, (1.0 - op_seq) * (1.0 - peak), torch.zeros_like(op_seq))

    iou_term = torch.zeros_like(op_seq)
    if L > 1:
        a, b_ = p_hw[:, :-1], p_hw[:, 1:]
        inter = (a * b_).sum(dim=(-2, -1))
        union = (a + b_ - a * b_).sum(dim=(-2, -1)).clamp_min(1e-4)
        both_vis = vis[:, :-1] & vis[:, 1:]
        iou_term[:, 1:] = torch.where(both_vis, 0.5 * u_seq[:, 1:] * (inter / union), torch.zeros_like(inter))

    step_score = vis_term + abs_term + iou_term             # (K, L)
    return torch.cumsum(step_score, dim=1)                  # strictly causal prefix sum!


@torch.inference_mode()
def _eval_sam2long_v3_batch(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    mask_logits_1: torch.Tensor,
    occ_logits_1: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    c_adj: torch.Tensor | None = None,
    min_area: float = 64.0,
    min_fg_conf: float = 0.72,
    min_occ: float = 0.80,
    dip_occ_thresh: float = 0.45,
    return_occ: bool = True,
    tta_hflip: bool = False,
    tta_batch_2x: bool = True,
    tta_max_batch: int = 8,
    tta_fusion: str = "conf_clamped",
    tta_clamp: float = 5.0,
    tta_conf_beta: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gen 10B Eval-v4: Dual-Anchor Strictly-Causal SAM2Long-v3.

    Branch A (Occlusion-Dip Clips): Excises frames 1..t_dip and replays [t=0 GT, t_dip+1..T-1]
        with the immutable t=0 GT prompt (zero GDN2/MFBank occlusion poisoning!).
    Branch B (Smooth Pose-Evolution Clips): Picks best valid anchor in t_mid in {1,2,3}
        with t=0 area-ratio guard [0.25x, 4.0x] and rewrites strictly t >= 4.
    Both branches fuse via strictly-causal prefix `_causal_prefix_path_score` (0 reappearance penalty!).
    """
    B, T, _, H, W = mask_logits_1.shape
    if T < 4:
        return (mask_logits_1, occ_logits_1) if return_occ else (mask_logits_1, None)

    c_adj_eff = c_adj if c_adj is not None else _compute_causal_adj_frame_corr(frames)
    u_bt = ((c_adj_eff.float() - 0.55) / 0.35).clamp(0.0, 1.0)
    probs_1 = torch.sigmoid(mask_logits_1.float())
    occ_p1 = (
        torch.sigmoid(occ_logits_1.float()).squeeze(-1)
        if occ_logits_1 is not None
        else torch.ones((B, T), device=frames.device, dtype=torch.float32)
    )
    prompt_4d = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
    p0_area = (prompt_4d[:, 0] > 0.5).sum(dim=(-2, -1)).float().clamp_min(1.0)

    out_logits = mask_logits_1.clone()
    out_occ = occ_logits_1.clone() if (return_occ and occ_logits_1 is not None) else None

    # ---- Classify clips causally into Branch A (has occlusion dip in 1..T-2) vs Branch B (smooth t<=3) ----
    dip_mask = occ_p1[:, 1 : T - 1] < float(dip_occ_thresh)    # (B, T-2)
    has_dip = dip_mask.any(dim=1)
    first_dip_rel = dip_mask.float().argmax(dim=1)             # first index where True
    first_dip_t = torch.where(has_dip, first_dip_rel + 1, torch.full_like(first_dip_rel, -1))

    # Branch B candidate selection strictly over t in {1, 2, 3} (rewrites ONLY t >= 4!)
    t_split = min(3, T - 2)
    cand_ts = list(range(1, t_split + 1))
    cand_idx_t = torch.tensor(cand_ts, device=frames.device, dtype=torch.long)
    pm_c = probs_1.index_select(1, cand_idx_t)[:, :, 0]
    op_c = occ_p1.index_select(1, cand_idx_t)
    fg_c = pm_c >= 0.5
    ar_c = fg_c.sum(dim=(-2, -1)).float()
    fc_c = (pm_c * fg_c.float()).sum(dim=(-2, -1)) / ar_c.clamp_min(1.0)
    pk_c = pm_c.amax(dim=(-2, -1))
    ar_ratio = ar_c / p0_area.unsqueeze(1)
    valid_b = (
        (~has_dip.unsqueeze(1))
        & (op_c >= float(min_occ))
        & (ar_c >= float(min_area))
        & (fc_c >= float(min_fg_conf))
        & (ar_ratio >= 0.25)
        & (ar_ratio <= 4.0)
    )
    sc_b = torch.where(valid_b, op_c * pk_c, torch.full_like(op_c, -1.0))
    best_sc_b, best_ci_b = sc_b.max(dim=1)
    best_t_b = torch.where(best_sc_b >= 0.0, cand_idx_t[best_ci_b], torch.full_like(best_ci_b, -1))

    dip_cpu = first_dip_t.cpu().tolist()
    btb_cpu = best_t_b.cpu().tolist()
    groups_a: dict[int, list[int]] = {}
    groups_b: dict[int, list[int]] = {}
    for b in range(B):
        if dip_cpu[b] > 0:
            groups_a.setdefault(int(dip_cpu[b]), []).append(b)
        elif btb_cpu[b] > 0:
            groups_b.setdefault(int(btb_cpu[b]), []).append(b)

    # ---- Execute Branch A: Immutable-t=0 Occlusion-Purged Replay [0, t_dip+1..T-1] ----
    for t_dip, b_list in groups_a.items():
        idx_t = torch.tensor(b_list, device=frames.device, dtype=torch.long)
        fr_0 = frames.index_select(0, idx_t)[:, 0:1]
        fr_tail = frames.index_select(0, idx_t)[:, t_dip + 1 :]
        fr_sub = torch.cat([fr_0, fr_tail], dim=1).contiguous()
        pm_sub = prompt_4d.index_select(0, idx_t).to(dtype=frames.dtype).contiguous()
        logits_2, occ_2, _, _ = _eval_model_forward_tta(
            eval_model, fr_sub, pm_sub, amp_ctx_factory,
            tta_hflip=tta_hflip, batch_2x=tta_batch_2x, max_batch=tta_max_batch,
            fusion_mode=tta_fusion, clamp_val=tta_clamp, conf_beta=tta_conf_beta,
        )
        p2_tail = torch.sigmoid(logits_2[:, 1:].float())
        op2_tail = (
            torch.sigmoid(occ_2[:, 1:].float()).squeeze(-1)
            if occ_2 is not None
            else torch.ones((len(b_list), T - t_dip - 1), device=frames.device, dtype=torch.float32)
        )
        p1_tail = probs_1.index_select(0, idx_t)[:, t_dip + 1 :]
        op1_tail = occ_p1.index_select(0, idx_t)[:, t_dip + 1 :]
        u_tail = u_bt.index_select(0, idx_t)[:, t_dip + 1 :]

        s1 = _causal_prefix_path_score(p1_tail, op1_tail, u_tail)
        s2 = _causal_prefix_path_score(p2_tail, op2_tail, u_tail)
        w2_bt = torch.sigmoid(2.0 * (s2 - s1)).clamp(0.10, 0.90)  # (K, L_tail)
        l1_t = mask_logits_1.index_select(0, idx_t)[:, t_dip + 1 :]
        l2_t = logits_2[:, 1:].to(dtype=out_logits.dtype)
        w2_5d = w2_bt.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).to(dtype=out_logits.dtype)
        out_logits[idx_t, t_dip + 1 :] = (1.0 - w2_5d) * l1_t + w2_5d * l2_t
        if out_occ is not None and occ_2 is not None and occ_logits_1 is not None:
            o1_t = occ_logits_1.index_select(0, idx_t)[:, t_dip + 1 :]
            o2_t = occ_2[:, 1:].to(dtype=out_occ.dtype)
            w2_o = (w2_bt.unsqueeze(-1) if o1_t.ndim == 3 else w2_bt).to(dtype=out_occ.dtype)
            out_occ[idx_t, t_dip + 1 :] = (1.0 - w2_o) * o1_t + w2_o * o2_t

    # ---- Execute Branch B: Pose-Refresh Mid-Clip Re-Anchor (t_mid in {1,2,3}, rewrites ONLY t >= 4!) ----
    t_write = t_split + 1  # = 4 for T=8
    for t_mid, b_list in groups_b.items():
        idx_t = torch.tensor(b_list, device=frames.device, dtype=torch.long)
        fr_sub = frames.index_select(0, idx_t)[:, t_mid:].contiguous()
        pm_sub = (probs_1.index_select(0, idx_t)[:, t_mid] >= 0.5).to(dtype=frames.dtype).contiguous()
        logits_2, occ_2, _, _ = _eval_model_forward_tta(
            eval_model, fr_sub, pm_sub, amp_ctx_factory,
            tta_hflip=tta_hflip, batch_2x=tta_batch_2x, max_batch=tta_max_batch,
            fusion_mode=tta_fusion, clamp_val=tta_clamp, conf_beta=tta_conf_beta,
        )
        off = t_write - t_mid  # offset into logits_2 corresponding to t = t_write (strictly >= 1)
        p2_tail = torch.sigmoid(logits_2[:, off:].float())
        op2_tail = (
            torch.sigmoid(occ_2[:, off:].float()).squeeze(-1)
            if occ_2 is not None
            else torch.ones((len(b_list), T - t_write), device=frames.device, dtype=torch.float32)
        )
        p1_tail = probs_1.index_select(0, idx_t)[:, t_write:]
        op1_tail = occ_p1.index_select(0, idx_t)[:, t_write:]
        u_tail = u_bt.index_select(0, idx_t)[:, t_write:]

        s1 = _causal_prefix_path_score(p1_tail, op1_tail, u_tail)
        s2 = _causal_prefix_path_score(p2_tail, op2_tail, u_tail)
        w2_bt = torch.sigmoid(2.0 * (s2 - s1)).clamp(0.10, 0.90)
        l1_t = mask_logits_1.index_select(0, idx_t)[:, t_write:]
        l2_t = logits_2[:, off:].to(dtype=out_logits.dtype)
        w2_5d = w2_bt.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).to(dtype=out_logits.dtype)
        out_logits[idx_t, t_write:] = (1.0 - w2_5d) * l1_t + w2_5d * l2_t
        if out_occ is not None and occ_2 is not None and occ_logits_1 is not None:
            o1_t = occ_logits_1.index_select(0, idx_t)[:, t_write:]
            o2_t = occ_2[:, off:].to(dtype=out_occ.dtype)
            w2_o = (w2_bt.unsqueeze(-1) if o1_t.ndim == 3 else w2_bt).to(dtype=out_occ.dtype)
            out_occ[idx_t, t_write:] = (1.0 - w2_o) * o1_t + w2_o * o2_t

    return (out_logits, out_occ) if return_occ else (out_logits, None)
```

---

### 3.4 Component 3: Regime-Split Dual-Peak `ROI-Zoom-v4` (`_eval_roi_zoom_v4_batch`)

**Why `ROI-Zoom-v4` Resolves BOTH Primary Tiny Reappearances AND Custom Val `-0.61 pp` Simultaneously:**
1. **Path 1 — Smooth-Regime Clean 2-Chunk Zoom (100% recovers `aot +16.36`, `imageomics +2.47`, `openvid +1.26`, `animaltrack +0.90`, `synth_100 +0.35`!):**
   - Runs `_eval_roi_zoom_batch(..., mode="causal_chunked", area_thresh=0.005, ultra_area_thresh=0.0020, use_v2_tiers=True, use_v2_chunk2_anchor=True)` (reusing `c1_cache` / `orig_c1_cache`!) across all `a0 < 0.005` clips!
   - Restores `ultra_area_thresh = 0.0020` (`192×192` for `<0.20%`, `256×256` for `0.20%–0.50%`), preserving clean 2-chunk zoomed re-centering with **ZERO mid-tube background teleportation**!
2. **Path 2 — Causal Post-Absence / Jump Dual-Peak `2`-Frame Mini-Tube Recovery (fixes `SA-V` & `LVOS_v2` tiny reappearances & `mosev2` jumps!):**
   - Triggers strictly per frame `(b, t)` (`t >= 1`, `a0 < 0.010`) ONLY when **at least one** causal trigger fires:
     - `is_jump_step`: `u[b, t] < 0.55` (covers `a0 ∈ [0.5%, 1.0%)` jump frames AND `a0 < 0.5%` scene cuts/large strides!), OR
     - `is_post_absence`: `occ_p[b, t-1] < 0.45` (catches `t=5..7` post-occlusion reappearances missed by `ROI-Zoom-v3`'s `t<=3`-only `blind_fallback_b`!), OR
     - `is_out_of_p1_box`: `a0 < 0.005` AND Path-1's box at `(b, t)` rejected or missed a Pass-1 peak located `> 0.35 * base_s` away from Path-1's box center (catches fast-moving targets that left Chunk 1/2's crop!).
   - **Lowered Snap Threshold + Fast `5×5` NMS Top-2 Spatial Candidate Extraction (`0.02 ms`, zero new heads!):**
     - Pool `pm_t = sigmoid(base_mask_logits[b, t, 0])` with `16×16` max-pool (`32×32` grid) and `5×5` NMS (`local_max = (grid == max_pool2d(grid, 5, 1, 2))`).
     - Trigger candidate `p1` whenever **`peak_1 >= 0.28` AND `(base_occ_p >= 0.30 | peak_1 >= 0.42)`** (down from `occ >= 0.65 & peak >= 0.55`!).
     - Trigger second candidate `p2` ONLY when **`peak_2 >= 0.25` AND `peak_1 < 0.72` AND `dist(p1, p2) >= 96 px`** (keeps average mini-tubes per batch tiny — `~0.18` extra candidates per active clip!).
   - **Clean `2`-Frame Immutable-`t=0` Mini-Tube `[crop(frames[b, 0], box0), crop(frames[b, t], box_cand)]`:**
     - **Same `base_s`** (`192` for `<0.20%`, `256` for `0.20%–0.50%`, `320` for `0.50%–1.00%`) for BOTH `box0` and `box_cand` → **0 scale-jump!**
     - **ZERO mid-tube teleportation**, **ZERO stale pre-occlusion `GDN2`/`MFBank` pollution**, **100% strictly causal** (frame `t` literally only sees `{0, t}`!), AND **4× cheaper** per forward (`T'=2` vs `T=8`)!
   - **Winner Selection + `ROI-Guard-v4` (`Guard 1–6`):**
     - Score each candidate `c ∈ {p1, p2}` by `S_zoom(c) = sigmoid(occ_zoom[c]) * fg_conf_zoom[c]` after applying `Guard 1` (`border_fg <= 35%`), `Guard 3` (no false occlusion), `Guard 5` (`center_70_fg >= 50%`), AND **`Guard 6` (Low-Conf Verification Gate):** when triggered on a weak Pass-1 peak (`peak_t < 0.55`), require **`occ_zoom >= max(0.45, base_occ_p - 0.10)` AND `roi_area >= 4` AND `fg_conf_zoom >= 0.58`** so background noise peaks are cleanly rejected!
     - Blend winning crop into `out_logits[b, t]` with `alpha_b` (`0.85` for `<0.5%`, `0.70` for `0.5%–1.0%`) + `Guard 4` H-Flip crop IoU halving!

```python
def _extract_top2_nms_peaks(
    pm_hw: torch.Tensor,  # (H, W) float32 mask probability in [0, 1]
    *,
    min_peak_1: float = 0.28,
    min_peak_2: float = 0.25,
    max_peak_1_for_second: float = 0.72,
    min_sep_px: float = 96.0,
) -> list[tuple[float, float, float]]:
    """Fast 5x5 NMS on 16x16 max-pooled probability map -> up to 2 (peak_val, cy, cx) peaks."""
    H, W = int(pm_hw.shape[0]), int(pm_hw.shape[1])
    stride = 16 if (H >= 64 and W >= 64) else max(1, min(H, W) // 8)
    grid = F.max_pool2d(pm_hw.view(1, 1, H, W), kernel_size=stride, stride=stride)[0, 0]
    nms_max = F.max_pool2d(grid.view(1, 1, *grid.shape), kernel_size=5, stride=1, padding=2)[0, 0]
    is_loc = (grid >= nms_max - 1e-7) & (grid >= float(min_peak_2))
    ys, xs = is_loc.nonzero(as_tuple=True)
    if ys.numel() == 0:
        return []
    vals = grid[ys, xs]
    order = torch.argsort(vals, descending=True)
    peaks: list[tuple[float, float, float]] = []
    for idx in order.tolist():
        v = float(vals[idx].item())
        cy = (float(ys[idx].item()) + 0.5) * float(stride)
        cx = (float(xs[idx].item()) + 0.5) * float(stride)
        if not peaks:
            if v < float(min_peak_1):
                break
            peaks.append((v, cy, cx))
            if v >= float(max_peak_1_for_second):
                break
        else:
            _, y0, x0 = peaks[0]
            if math.hypot(cy - y0, cx - x0) >= float(min_sep_px):
                peaks.append((v, cy, cx))
                break
    return peaks


@torch.inference_mode()
def _eval_roi_zoom_v4_batch(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    base_mask_logits: torch.Tensor,
    base_occ_logits: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    c_adj: torch.Tensor | None = None,
    smooth_area_thresh: float = 0.005,
    jump_area_thresh: float = 0.010,
    ultra_area_thresh: float = 0.0020,  # RESTORED from 0.0005 -> 0.0020 (fixes imageomics/openvid!)
    smooth_u_thresh: float = 0.55,
    border_reject_frac: float = 0.35,
    feather_px: int = 8,
    tta_hflip: bool = False,
    tta_batch_2x: bool = True,
    tta_max_batch: int = 8,
    tta_fusion: str = "conf_clamped",
    tta_clamp: float = 5.0,
    tta_conf_beta: float = 2.0,
    guard4_iou_thresh: float = 0.20,
    c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    orig_c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    return_occ: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gen 10B Eval-v4: Smooth 2-Chunk ROI-Zoom + Causal Dual-Peak 2-Frame Mini-Tube Recovery."""
    B, T, _, H, W = base_mask_logits.shape
    if B == 0 or T < 2:
        return (base_mask_logits, base_occ_logits) if return_occ else (base_mask_logits, None)

    c_adj_eff = c_adj if c_adj is not None else _compute_causal_adj_frame_corr(frames)
    u_bt = ((c_adj_eff.float() - 0.55) / 0.35).clamp(0.0, 1.0).detach().cpu()

    # Path 1: Clean 2-Chunk ROI-Zoom-v2 for a0 < 0.005 (0 mid-tube teleport, restores ultra=0.0020!)
    out_logits, out_occ, p1_dbg = _eval_roi_zoom_batch(
        eval_model, frames, prompt, base_mask_logits, base_occ_logits, amp_ctx_factory,
        mode="causal_chunked", area_thresh=float(smooth_area_thresh),
        ultra_area_thresh=float(ultra_area_thresh), border_reject_frac=border_reject_frac,
        feather_px=feather_px, return_occ=True, use_v2_tiers=True, use_v2_chunk2_anchor=True,
        c1_cache=c1_cache, orig_c1_cache=orig_c1_cache,
        tta_hflip=tta_hflip, tta_batch_2x=tta_batch_2x, tta_max_batch=tta_max_batch,
        tta_fusion=tta_fusion, tta_clamp=tta_clamp, tta_conf_beta=tta_conf_beta,
        return_debug=True,
    )
    if not return_occ:
        out_occ = None

    # Path 2: Causal Dual-Peak 2-Frame [t=0, t] Mini-Tube Recovery on jump / post-absence / out-of-box frames
    prompt_4d = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
    p0_bool = prompt_4d[:, 0] > 0.5
    area_frac = (p0_bool.sum(dim=(-2, -1)).float() / float(max(1, H * W))).cpu().tolist()
    occ_p_bt = (
        torch.sigmoid(base_occ_logits.float()).squeeze(-1).detach().cpu()
        if base_occ_logits is not None
        else torch.ones((B, T), dtype=torch.float32)
    )

    t_split = min(3, T - 1)
    mini_frames: list[torch.Tensor] = []
    mini_prompts: list[torch.Tensor] = []
    mini_meta: list[tuple[int, int, tuple[int, int, int, int], float, float, float]] = []
    # (b, t, cand_box, alpha_b, peak_val, base_occ_p)

    for b in range(B):
        af = float(area_frac[b])
        if af <= 0.0 or af >= float(jump_area_thresh):
            continue
        bb0 = _mask_bbox_and_center(p0_bool[b])
        if bb0 is None:
            continue
        by0, by1, bx0, bx1, cy0, cx0 = bb0
        if af < float(ultra_area_thresh):
            base_s, alpha_b = 192, 0.85
        elif af < float(smooth_area_thresh):
            base_s, alpha_b = 256, 0.85
        else:
            base_s, alpha_b = 320, 0.70
        box0 = _compute_roi_crop_box(cy0, cx0, by1 - by0 + 1, bx1 - bx0 + 1, base_s, H, W)
        y0_0, y1_0, x0_0, x1_0 = box0
        fr0_up = F.interpolate(
            frames[b, 0:1, :, y0_0:y1_0, x0_0:x1_0].float(), size=(H, W), mode="bilinear", align_corners=False
        ).to(dtype=frames.dtype)[0]
        pm0_up = _upsample_prompt_crop(prompt_4d[b : b + 1, :, y0_0:y1_0, x0_0:x1_0], (H, W)).to(dtype=frames.dtype)

        p1_acc_set = set(p1_dbg.get("accepted", {}).get(b, []))
        c1_box = p1_dbg.get("chunk1_boxes", {}).get(b, box0)
        c2_box = p1_dbg.get("chunk2_boxes", {}).get(b, c1_box)

        for t in range(1, T):
            u_val = float(u_bt[b, t].item())
            is_jump_step = u_val < float(smooth_u_thresh)
            if af >= float(smooth_area_thresh) and not is_jump_step:
                continue  # Smooth frames with a0 >= 0.5% stay untouched!
            occ_prev = float(occ_p_bt[b, t - 1].item())
            occ_curr = float(occ_p_bt[b, t].item())
            is_post_abs = occ_prev < 0.45

            pm_t = torch.sigmoid(base_mask_logits[b, t, 0].float())
            peaks = _extract_top2_nms_peaks(pm_t)
            if not peaks:
                continue
            p1_v, p1_y, p1_x = peaks[0]
            if occ_curr < 0.30 and p1_v < 0.42:
                continue  # True confident absence: do not hallucinate a mini-tube!

            ref_box = c1_box if t <= t_split else c2_box
            rcy = 0.5 * float(ref_box[0] + ref_box[1])
            rcx = 0.5 * float(ref_box[2] + ref_box[3])
            out_of_box = (math.hypot(p1_y - rcy, p1_x - rcx) > 0.35 * float(base_s)) or (t not in p1_acc_set)

            # On smooth non-post-absence clips where Path 1 already accepted an in-box crop, DO NOT override!
            if (af < float(smooth_area_thresh)) and (not is_jump_step) and (not is_post_abs) and (not out_of_box):
                continue

            for pv, py, px in peaks:
                cbox = _compute_roi_crop_box(py, px, by1 - by0 + 1, bx1 - bx0 + 1, base_s, H, W)
                cy0_, cy1_, cx0_, cx1_ = cbox
                frt_up = F.interpolate(
                    frames[b, t : t + 1, :, cy0_:cy1_, cx0_:cx1_].float(), size=(H, W), mode="bilinear", align_corners=False
                ).to(dtype=frames.dtype)[0]
                mini_frames.append(torch.stack([fr0_up, frt_up], dim=0))  # (2, 3, H, W)
                mini_prompts.append(pm0_up)
                mini_meta.append((b, t, cbox, alpha_b, pv, occ_curr))

    if not mini_frames:
        return (out_logits, out_occ) if return_occ else (out_logits, None)

    # Single batched T'=2 forward across all triggered recovery candidates!
    M = len(mini_frames)
    mini_mb = max(4, int(tta_max_batch) * 2)  # T'=2 is 4x smaller than T=8 -> safe 2x batch!
    best_by_bt: dict[tuple[int, int], tuple[float, tuple[int, int, int, int], torch.Tensor, float | None, float]] = {}

    for i0 in range(0, M, mini_mb):
        i1 = min(M, i0 + mini_mb)
        fr_m = torch.stack(mini_frames[i0:i1], dim=0).contiguous()
        pm_m = torch.stack(mini_prompts[i0:i1], dim=0).contiguous()
        z_m, o_m, z1_m, _, z2_m = _eval_model_forward_tta(
            eval_model, fr_m, pm_m, amp_ctx_factory,
            tta_hflip=tta_hflip, batch_2x=tta_batch_2x, max_batch=mini_mb,
            fusion_mode=tta_fusion, clamp_val=tta_clamp, conf_beta=tta_conf_beta,
            return_flip=True,
        )
        for k_i in range(i1 - i0):
            b, t, cbox, alpha_b, peak_v, base_occ_p = mini_meta[i0 + k_i]
            y0, y1, x0, x1 = cbox
            sh, sw = y1 - y0, x1 - x0
            roi_crop = F.interpolate(z_m[k_i : k_i + 1, 1].float(), size=(sh, sw), mode="bilinear", align_corners=False)[0, 0]
            roi_prob = torch.sigmoid(roi_crop)
            roi_bin = roi_crop > 0.0
            roi_area = float(roi_bin.sum().item())
            if roi_area < 4.0:
                continue  # Guard 3 / empty reject

            # Guard 1: interior border-touch reject (>35%)
            bw = min(2, sh, sw)
            bmask = torch.zeros((sh, sw), device=roi_bin.device, dtype=torch.bool)
            if y0 > 0: bmask[:bw, :] = True
            if y1 < H: bmask[sh - bw :, :] = True
            if x0 > 0: bmask[:, :bw] = True
            if x1 < W: bmask[:, sw - bw :] = True
            if bool(bmask.any().item()) and (float((roi_bin & bmask).sum().item()) / roi_area) > float(border_reject_frac):
                continue

            # Guard 5: central-70% FG consistency
            cy_lo, cy_hi = int(round(0.15 * sh)), int(round(0.85 * sh))
            cx_lo, cx_hi = int(round(0.15 * sw)), int(round(0.85 * sw))
            if cy_hi > cy_lo and cx_hi > cx_lo:
                if (float(roi_bin[cy_lo:cy_hi, cx_lo:cx_hi].sum().item()) / roi_area) < 0.50:
                    continue

            roi_occ_logit = float(o_m[k_i, 1].float().reshape(()).item()) if o_m is not None else None
            roi_occ_p = float(torch.sigmoid(torch.tensor(roi_occ_logit)).item()) if roi_occ_logit is not None else 1.0
            fg_conf_z = float((roi_prob * roi_bin.float()).sum().item()) / roi_area

            # Guard 6: Low-Confidence Peak Verification Gate (prevents false zoom on background noise!)
            if peak_v < 0.55 and (roi_occ_p < max(0.45, base_occ_p - 0.10) or fg_conf_z < 0.58):
                continue

            eff_alpha = float(alpha_b)
            # Guard 4: H-Flip crop IoU consistency
            if tta_hflip and float(guard4_iou_thresh) > 0.0:
                b1_c, b2_c = (z1_m[k_i, 1, 0] > 0.0), (z2_m[k_i, 1, 0] > 0.0)
                u_c = float((b1_c | b2_c).sum().item())
                if u_c > 0.0 and (float((b1_c & b2_c).sum().item()) / u_c) < float(guard4_iou_thresh):
                    eff_alpha *= 0.5

            cand_score = roi_occ_p * fg_conf_z
            prev = best_by_bt.get((b, t))
            if prev is None or cand_score > prev[0]:
                best_by_bt[(b, t)] = (cand_score, cbox, roi_crop, roi_occ_logit, eff_alpha)

    # Paste winning mini-tube crop per (b, t) onto base_mask_logits (replacing stale Path-1 crop!)
    for (b, t), (_, cbox, roi_crop, roi_occ_logit, eff_alpha) in best_by_bt.items():
        y0, y1, x0, x1 = cbox
        w2d = _make_cosine_feather_2d(y0, y1, x0, x1, H, W, feather_px, frames.device)
        eff_w = eff_alpha * w2d
        base_crop = base_mask_logits[b, t, 0, y0:y1, x0:x1].float()
        out_logits[b, t, 0] = base_mask_logits[b, t, 0]  # clear any stale Path-1 paste on this jumped frame
        out_logits[b, t, 0, y0:y1, x0:x1] = ((1.0 - eff_w) * base_crop + eff_w * roi_crop).to(dtype=out_logits.dtype)
        if out_occ is not None and roi_occ_logit is not None and base_occ_logits is not None:
            w_occ = 0.5 * eff_alpha
            b_occ_f = base_occ_logits[b, t].float()
            out_occ[b, t] = ((1.0 - w_occ) * b_occ_f + w_occ * float(roi_occ_logit)).to(dtype=out_occ.dtype)

    return (out_logits, out_occ) if return_occ else (out_logits, None)
```

---

### 3.5 Full `Eval-v4` Pipeline Wiring (`512²` + `MS-640` + New `eval_v4_*` Keys)

In `evaluate_vos_validation` (`train_vos.py`, strictly isolated in a new Section `# 10. Gen 10B Eval-v4` gated by `eval_v4: bool = False`, touching ZERO existing legacy or `eval_v3_*` accumulators):
1. **`eval_v4_hmm_v3`** (`gamma ∈ {0.25, 0.35, 0.50}`): `_hmm_filter_occ_v3` + `_apply_hmm_bayes_v3_gate` on Pass-1 `(mask_logits, occ_logits)`.
2. **`eval_v4_s2l_v3`**: `_eval_sam2long_v3_batch` on Pass-1 `(mask_logits, occ_logits)`.
3. **`eval_v4_roi_v4`**: `_eval_roi_zoom_v4_batch` on Pass-1 `(mask_logits, occ_logits)` (reusing `rz_c1_cache`!).
4. **`eval_v4_composed_raw` & `eval_v4_composed`** (`gamma ∈ {0.25, 0.35, 0.50}`): `SAM2Long-v3` (`a0 >= 256 px`) → `ROI-Zoom-v4` → `HMM-Bayes-v3`.
5. **`eval_v4_tta_composed_raw` & `eval_v4_tta_composed`**: `conf_clamped` H-Flip TTA (`z_tta_v3, o_tta_v3` reused at `0` extra base cost!) → `SAM2Long-v3` (full TTA) → `ROI-Zoom-v4` (full TTA, reusing `tta_rz_c1_cache` & `rz_c1_cache`!) → `HMM-Bayes-v3`.
6. **`eval_v4_ms640_composed_raw` & `eval_v4_ms640_hmm_v3`**: `z_ms = 0.35 * z_512_tta + 0.65 * z_640_tta` (**reusing `z_ms, o_ms` from Section 9!**) → **`SAM2Long-v3` (`a0 >= 256 px`, fixing Bug 4c!)** → **`ROI-Zoom-v4`** → **`HMM-Bayes-v3`**!

### 3.6 Exact Compute & Wall-Time Latency Budget (8× B300 DDP Eval)

| Stage | Extra Model Forwards vs `Eval-v3` | Est. Extra Wall Time (Primary `598` + Custom `1,285` on 8× B300) |
|---|---:|---:|
| `HMM-Bayes-v3` | `0` (pure tensor ops) | `+0.05 s` |
| `SAM2Long-v3` (replaces `SAM2Long-v2` in `Eval-v4` branch) | `~0.15×` (Branch A runs only on occlusion-dip clips with `T' <= 6`, Branch B skips dip clips!) | `+0.4 s` |
| `ROI-Zoom-v4` Path 1 (`c1_cache` hit!) + Path 2 (`T'=2` mini-tubes) | Path 1 reuses `c1_cache` (`0` extra!); Path 2 fires on `~22%` of Primary / `~8%` of Custom frames at `T'=2` (`0.25×` cost per frame) | `+1.5–2.5 s` |
| `MS-640` adding `SAM2Long-v3` (`512²` only, NOT `640²`!) | `~0.4×` `512²` `T'<=6` forward (on `a0 >= 256 px` clips) | `+1.2–1.8 s` |
| **Total `Eval-v4` Net Overhead** | **Replaces `Eval-v3` cleanly once promoted** | **`~+3.2–4.8 s` total** (`< 1%` of `600 s` budget!) |

---

## 4. Post-Gen-10A Standalone Offline Ablation Plan (`scripts/eval_v4_ablation.py`)

Immediately after Gen 10A completes (zero retraining, `1× B300` GPU, **`~10–12 min` total wall-time** for all 3 checkpoints across BOTH locked manifests!), run a standalone offline script `scripts/eval_v4_ablation.py` modeled 1:1 on `scripts/eval_gen9b_soup_and_ensemble.py` (`_build_model_from_ckpt`, `FixedVOSValidationLoader`, `VOSMetricAccumulator`, `compute_vos_frame_jf_packed_sweeps`).

### 4.1 Checkpoints & Locked Manifests
- **3 Diverse Saved Gen 9B Checkpoints (`alpha=1.00` best EMA, `3.2 GB` each):**
  1. `g9b_1`: `results_vos/gen9b_full/g9b_1_fast2tap_v2_flagship/checkpoint.pt` (baseline flagship)
  2. `g9b_3`: `results_vos/gen9b_full/g9b_3_fast2tap_ic2_flagship/checkpoint.pt` (`#1` Custom Val `81.64%`, `IC2`)
  3. `g9b_7`: `results_vos/gen9b_full/g9b_7_ic2_s8win2_v9_chimera/checkpoint.pt` (`#1` Primary Base `58.28%`, `v9`, worst `HMM-v2` `reapp_J` victim `-4.20 pp`!)
- **Locked Frozen Manifests (SHA-256 verified):**
  - Primary Val: `data/manifests/val_videos.json` (`598` clips, SHA `4484cfb5...`)
  - Custom Val: `data/manifests/custom_val_videos.json` (`1,285` clips, `26` domains, SHA `239345de...`)

### 4.2 Exact 6-Step Incremental Ablation Ladder (`E0` → `E5`)

| Config | Pipeline Specification (all `conf_clamped` H-Flip TTA unless marked `no-TTA`) | Isolates Exact Contribution Of |
|---|---|---|
| **`L0`** (Legacy Ref) | Legacy `prob_mean` TTA → `SAM2Long-v2` → `ROI-Zoom-v2` → `Std-HMM` | Custom Val record baseline (`81.51–81.64%` solo) |
| **`E0`** (`Eval-v3` Base) | `conf_clamped` TTA → `SAM2Long-v2` → `ROI-Zoom-v3` → `HMM-Bayes-v2` | Exact current `Eval-v3` baseline (reproduces Table 1A/1B!) |
| **`E1`** (`+HMM-v3`) | `conf_clamped` TTA → `SAM2Long-v2` → `ROI-Zoom-v3` → **`HMM-Bayes-v3`** | Pure `HMM-Bayes-v3` `reapp_J` (`+2.5–4.0 pp`) & `mosev2/sav` recovery |
| **`E2`** (`+S2L-v3`) | `conf_clamped` TTA → **`SAM2Long-v3`** → `ROI-Zoom-v3` → `HMM-Bayes-v3` | Pure Dual-Anchor `SAM2Long-v3` (Branch A occlusion-purge + prefix score) |
| **`E3`** (`+ROI-v4`) | `conf_clamped` TTA → `SAM2Long-v2` → **`ROI-Zoom-v4`** → `HMM-Bayes-v3` | Pure `ROI-Zoom-v4` (`aot/imageomics/openvid` Custom Val recovery + `SA-V` tiny reap!) |
| **`E4`** (`Full Eval-v4`) | `conf_clamped` TTA → **`SAM2Long-v3`** → **`ROI-Zoom-v4`** → **`HMM-Bayes-v3`** | Full `512²` `Eval-v4` composition (also log `no-TTA` & `ens3_371` pre-HMM fusion!) |
| **`E5`** (`Eval-v4 + MS640`) | `0.35*512² + 0.65*640²` TTA → **`SAM2Long-v3`** → **`ROI-Zoom-v4`** → **`HMM-Bayes-v3`** | Full flagship `Eval-v4 + MS-640` (vs `E0_ms640` `Eval-v3 MS-640`!) |

*(Micro-Ablation Bonus inside `E1`/`E3` at zero extra forward cost via packed sweeps: sweep `gamma ∈ {0.20, 0.25, 0.35, 0.50}`, `is_jump u_th ∈ {0.40, 0.45, 0.50}`, and compare `E3` Path-1-only vs Path-1+Path-2!)*

### 4.3 CLI & Output Schema (`results_vos/eval_v4_ablation/summary.json`)
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_v4_ablation.py \
  --checkpoints g9b_1,g9b_3,g9b_7 \
  --val-batch-size 16 \
  --run-ensemble \
  --output-json results_vos/eval_v4_ablation/summary.json
```
Output JSON records for every `(checkpoint, split ∈ {primary, custom}, step ∈ {L0, E0..E5, E0_ms640})`:
- `J_and_F`, `J`, `F`, `occ_acc`, `occ_f1`, `reapp_J`, `DAVIS17`, `SA-V`, `LVOS_v2` (+ per-dataset `reappear_J`), `early_JF`, `late_JF`
- For `custom`: `macro_26_JF`, `M_multi_clip_macro`, `micro_JF`, AND full 26-domain `per_dataset` deltas (`E4 - E0`, `E4 - L0`), specifically flagging `aot`, `imageomics_4k_drones`, `openvid_hd`, `animaltrack`, `mosev2`, `sav`, `burst`, `vidor`!
- Per-step wall-clock latency (`wall_s`), mini-tube trigger counts, and `Guard 1/3/4/5/6` accept/reject telemetry.

### 4.4 Mandatory Pre-Promotion Unit Tests & Hard Quantitative Promotion Gates

Before porting `Eval-v4` into `src/second_opt/vos/train_vos.py` for Gen 10B:
1. **Unit Test 1 — Bitwise Strict Causality Test (`tests/test_eval_v4_causality.py`, CPU, `<2 s`):**
   - For a synthetic causal dummy model (where `out[:, t]` depends strictly on `frames[:, :t+1]`) and random inputs `(B=4, T=8, 3, 64, 64)`: for every cutoff `t_cut ∈ {1..6}`, corrupt `frames[:, t_cut+1:]` with random noise and assert `torch.equal(pred_clean[:, :t_cut+1], pred_corrupt[:, :t_cut+1])` across **ALL THREE** functions (`_hmm_filter_occ_v3` + `_apply_hmm_bayes_v3_gate`, `_eval_sam2long_v3_batch`, `_eval_roi_zoom_v4_batch`)!
2. **Unit Test 2 — Batch-Size (`K=1`) Invariance Test:** Assert `B=1` clip-by-clip matches `B=4` batched output identically (zero cross-clip leakage!).
3. **Unit Test 3 — Legacy & `Eval-v3` Zero-Drift Test:** Assert `evaluate_vos_validation(..., eval_v4=True)` leaves every legacy and `eval_v3_*` metric key **bit-exact identical** to `eval_v4=False`.
4. **Hard Dual Quantitative Promotion Gates (must pass across `3/3` saved checkpoints `g9b_{1,3,7}`!):**
   - **Gate A (`reapp_J` Recovery):** `E4 reapp_J - E0 reapp_J >= +2.0 pp` on **`3/3` checkpoints** (target `+2.5 to +4.0 pp`), AND `E4 reapp_J >= raw_base reapp_J` on `3/3` checkpoints!
   - **Gate B (Primary Val `J&F`):** `E4 Primary J&F > E0 Primary J&F` on **`3/3` checkpoints** (target `+0.6 to +1.5 pp` mean) AND `E5 (MS-640) > E0_ms640` on **`3/3` checkpoints** with `LVOS_v2 >= +0.5 pp` and `DAVIS17 >= -0.05 pp`!
   - **Gate C (Custom Val Dual Recovery — NON-NEGOTIABLE!):**
     - `E4 Custom Val J&F - E0 Custom Val J&F >= +0.40 pp` on **`3/3` checkpoints**, AND
     - `E4 Custom Val J&F >= L0 (Legacy) Custom Val J&F - 0.05 pp` on **`3/3` checkpoints** (target **`>= +0.10 pp` ABOVE Legacy!**), AND
     - `E5 (MS-640) Custom Val J&F >= L0 Custom Val J&F` on **`3/3` checkpoints** (eliminating `MS-640`'s `-0.54 pp` Custom Val penalty!).
   - **Gate D (Component Pruning Rule):** If any single component (`E1`, `E2`, or `E3`) fails to improve its target metric or regresses Custom Val by `> 0.05 pp`, prune or tune that component BEFORE merging into `train_vos.py` — never promote a bundled regression!


---

## 5. Measured Results (2026-11-30) — Full `Eval-v4` Is NOT Promotable

**Source:** `scripts/eval_v4_ablation.py` → `results_vos/eval_v4_ablation/summary.json` (1× B300, `1,181 s`).

**Scope and caveats (read before citing any number below):**
- **These numbers were computed on the raw (non-EMA) weights.** The harness looked for `ema_model_state_dict` / `best_ema_state_dict`, neither of which exists in Gen 9B checkpoints (the key is `ema_state_dict`), and silently fell back to `model_state_dict`. Within-run comparisons are consistent (every stream used the same weights), but none of these numbers is comparable to the Gen 9B leaderboard, which reports EMA weights. The Eval-v4.1 certification run (board `#957`) loads `ema_state_dict` strictly via `second_opt.vos.model_soup.load_checkpoint_state_dict`.
- Only **2 of the 3** pre-registered checkpoints were run (`g9b_3`, `g9b_7`); `g9b_1` was not. §4.4 required `3/3`.
- HMM gamma is **best-of on the same eval set** for every row. `HMM-v3` rows pick from 4 gammas vs 3 for `HMM-v2`, so `HMM-v3` rows carry slightly more selection optimism. There is no separate tuning split.
- The bitwise causality (`6/6` cutoffs) and `B=1 == B=4` invariance self-test passed on a synthetic causal model. That certifies the post-processors, not the accuracy claims.

### 5.1 Pre-Registered Gate Outcomes (§4.4; `E4` = full `Eval-v4` as specified)

| Gate | Criterion | `g9b_3` | `g9b_7` | Result |
|---|---|---:|---:|---|
| A | `E4 reapp_J − E0 reapp_J >= +2.0 pp` | `+1.79` | `+2.76` | **FAIL** (1/2) |
| B | `E4 Pri J&F > E0` | `−1.11` | `+0.12` | **FAIL** (1/2) |
| B | `E5 Pri J&F > E0_ms640` | `−0.10` | `+0.24` | **FAIL** (1/2) |
| C | `E4 Cust − E0 >= +0.40 pp` | `−0.22` | `+0.24` | **FAIL** (0/2) |
| C | `E4 Cust >= L0 − 0.05 pp` | `−0.56` | `−0.48` | **FAIL** (0/2) |
| C | `E5 Cust >= L0` | `+0.49` | `+0.21` | PASS (2/2) |

The §1 projections (`+0.8 to +1.6 pp` Primary, `+0.7 to +1.0 pp` Custom for full `Eval-v4`) were wrong.

### 5.2 Per-Component Deltas (`g9b_3` / `g9b_7`, pp)

| Component (comparison) | Primary `J&F` | Custom `J&F` | `reapp_J` | Read |
|---|---:|---:|---:|---|
| `HMM-v3` (`E1 − E0`) | `−0.27 / +0.39` | `+0.05 / +0.06` | `+0.45 / +1.98` | `reapp_J` up on both; Primary mixed |
| `SAM2Long-v3` (`E2 − E1`) | `−0.56 / −0.31` | `−0.53 / −0.60` | `−0.47 / −0.07` | **Reject** — hurts both splits on both checkpoints |
| `ROI-Zoom-v4` (`E3 − E1`) | `−0.40 / +0.08` | `+0.29 / +0.82` | `+1.55 / +0.59` | Custom gain consistent; Primary mixed; `SA-V` drops on `g9b_3` (`56.28 → 55.43`) |
| `MS-640` + v4 (`E5 − E0_ms640`) | `−0.10 / +0.24` | `+0.53 / +0.76` | `+1.79 / +2.34` | Custom gain consistent; Primary mixed |

50/50 `ens2` (`g9b_3 + g9b_7`): Custom `E5` raw `82.12` vs `E0_ms640` raw `81.22` (`+0.90`) and vs `L0` raw `81.61` (`+0.51`). Primary `E5 + HMM-v3` `63.06` vs `E0_ms640 + HMM-v3` `63.09` (`−0.03`) — no Primary gain.

### 5.3 What Is and Is Not Supported

- **Supported (2/2 checkpoints, same direction):** Restoring Legacy 2-chunk ROI zoom with `ultra_area_thresh = 0.0020` (Path 1 of `ROI-Zoom-v4`) recovers the Custom Val loss caused by `ROI-Zoom-v3` (`aot`, `imageomics_4k_drones`, `openvid_hd` all return to Legacy levels). `HMM-v3` recovers part of the `reapp_J` that `HMM-v2` removes.
- **Not supported:** Any Primary `J&F` gain from `Eval-v4` or its components; `SAM2Long-v3` in any form.
- **Unexplained:** the `SA-V` drop with `ROI-Zoom-v4` on `g9b_3`. One hypothesis (not tested): Path-2 mini-tubes blend `occ` upward on truly absent frames. Another: `HMM-v3`'s looser jump gate (`u < 0.45`) under-suppresses `SA-V` false positives.
- **Untested:** the "`Eval-v4.1`" 3-line fix proposed in board `#943`. It is a hypothesis, not a result.

### 5.4 Required Before Any `Eval-v4.x` Is Used in a Gen 10B Decision or Headline

1. Run on all 3 checkpoints, including `g9b_1`.
2. Fix gamma in advance (e.g., `0.35` for both `HMM-v2` and `HMM-v3`) instead of best-of on the eval set, or report both.
3. Re-apply the §4.4 gates unchanged. Promote only components that pass on `3/3`.


---

## 6. Eval-v4.1 Certification (2026-11-30, board `#957`/`#959`) — FAIL Under the Pre-Registered Rule

**Source:** `scripts/eval_v4_ablation.py` (rewritten) → `results_vos/eval_v4_ablation/summary_v41.json` (1× B300, `1,295 s`). Components live in `src/second_opt/vos/eval_v4.py`; tests in `tests/test_eval_v4.py` (14/14 pass).

**Setup:** EMA weights (`ema_state_dict`, strict load). Eval-v4.1 = SAM2Long-v2 → ROI-Zoom-v4.1 (Path 1 = Legacy ROI-Zoom-v2 with `ultra=0.0020`; Path 2 gated at `peak >= 0.40`, `occ >= 0.45`, occ written back only at `occ >= 0.50`) → HMM-v3b (HMM-v2 + causal reappearance override + `p_peak >= 0.78` protection). MS-640 variant adds SAM2Long-v2, which Eval-v3 MS-640 does not run. Every gate uses the same gamma options `{0.25, 0.35, 0.50}`; **gamma = 0.35 decides**, best-of is supporting only.

**Rule (#957/#959):** pass only if, on every subject, Eval-v4.1 beats Eval-v3 on Primary and is ≥ Legacy on Custom, at both 512² and MS-640.

### 6.1 Gate Results (fixed gamma 0.35, pp)

| Subject | Pri 512 vs Ev3 | Pri 640 vs Ev3-MS | Cust 512 vs Legacy | Cust 640 vs Legacy | Pass |
|---|---:|---:|---:|---:|---|
| `g9b_3` | **−0.58** | +0.36 | **−0.03** | +0.44 | FAIL |
| `g9b_7` | +0.40 | +0.59 | +0.04 | +0.26 | pass |
| `ens2` (`g9b_3+g9b_7`) | **−0.03** | +0.40 | +0.03 | +0.33 | FAIL |
| `g9b_1` (held-out) | +0.13 | +0.58 | +0.08 | +0.60 | pass |

Best-of gamma gives the same pass/fail on every subject.

### 6.2 What the Components Do (fixed gamma, `g9b_3 / g9b_7 / g9b_1`)

| Component | Primary | `reapp_J` | Custom |
|---|---:|---:|---:|
| HMM-v3b instead of HMM-v2 (on Eval-v3 stream) | +0.01 / +0.23 / +0.14 | +0.30 / +0.84 / +0.56 | +0.02 / +0.02 / +0.01 |
| ROI-Zoom-v3 → ROI-Zoom-v2 (Path 1 only) | **−0.77 / −0.42 / −0.42** | +0.20 / +0.06 / +0.05 | +0.29 / +0.60 / +0.37 |
| Add Path 2 (512²) | +0.13 / +0.45 / +0.41 | +0.56 / +0.53 / +0.96 | +0.12 / +0.11 / +0.11 |
| Add Path 2 (MS-640) | +0.07 / +0.46 / +0.18 | +0.30 / +1.13 / +0.56 | +0.03 / +0.06 / +0.21 |

- ROI-Zoom-v3 vs v2 is a real trade-off: v3 is better on Primary on all 3 checkpoints, v2 is better on Custom on all 3. Path 2 recovers part of the Primary loss but not all of it on `g9b_3`, which is why 512² fails there.
- HMM-v3b is small and never negative here.
- At MS-640, Eval-v4.1 lowers `SA-V` on all 4 subjects (−0.32 to −0.68) and gains on `DAVIS17` (+0.4 to +1.0) and `LVOS_v2` (+1.1 to +1.35).
- Not isolated: how much of the MS-640 gain comes from adding SAM2Long-v2 to MS-640 versus the ROI/HMM changes.

### 6.3 Status

- Under the pre-registered rule, Eval-v4.1 **fails**; Eval-v3 + MS-640 stays the headline eval.
- The MS-640 half alone passed on 4/4 subjects, including held-out `g9b_1`. That split was not pre-registered, effects are 0.26–0.60 pp, and there is one seed per checkpoint, so treat it as a hypothesis to confirm on new checkpoints, not as a result.
- Causality: HMM-v3b and ROI-Zoom-v4.1 add no future-frame dependence (tested bitwise on a causal dummy model). The composed pipeline is not strictly causal, because SAM2Long-v2 is not; the same holds for Legacy and Eval-v3.
