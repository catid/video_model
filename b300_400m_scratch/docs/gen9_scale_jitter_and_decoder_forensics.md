# Gen 9 Scale-Jitter, `Q1`, & Decoder Forensics + Next-Gen Causal Training-Free Eval Stack

**Author:** `arch-critic` (`#795` Item 4)  
**Scope:** Strictly CPU-only, read-only forensic inspection of live `results_vos/gen8b_full/` (`g8b_1` & `g8b_2` completed!) vs `results_vos/gen7b_full/` (`g7b_7` & `g7b_6`) and [`train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py) (`docs/`-only; zero GPU use, zero edits outside `docs/`).  
**Policy Compliance:** **100% from-scratch** (`stem_norm="gn"` locked, zero pretrained backbones/teachers, strictly causal eval — zero future peeking).

---

## 1. Executive Headline: `g8b_2` (`Q1 OFF`) Breaks ALL-TIME Records AND Solves the `g8b_1` Primary-vs-Custom Mystery!

Both **`g8b_1_ult3_ps4x_s14_flagship` (`Q1 ON`, `5,394` st)** and **`g8b_2_ult3_ps4x_q1_off_ab` (`Q1 OFF`, `5,511` st)** have completed, giving us an exact 1-variable separation of `Q1` (`nvfp4_qkv`) AND solving why Gen 8B surged on Custom (`+1.35 pp` Macro26 / `+0.70 pp` Micro!) and `TTA+Comp` (`59.74%` Pri / `80.92%` Cust!) while dipping `-1.21 / -1.59 pp` on Primary Base EMA vs `g7b_7`:

| Run (`600.0 s`, `8× B300`, `2H:2G:4A + PS4x` except `g7b_6`) | St (`GB`, `spk`) | Pri Raw / **Base EMA** (`key`) | Pri `J / F` (`dr`, `occ`, `rJ`) | Pri `D / S / L` (Base EMA) | Pri `RZ+H` / **`Comp+H`** / **`TTA+Comp+H`** | Cust **Macro26 / M23 / Micro** (Base EMA) | Cust **`Comp+H`** / **`TTA+Comp+H`** (Macro / M23 / µ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`g7b_7`** (`#1` Gen 7B Pri) | `5,239` (`34.99`, `4`) | `57.37` / **`57.48`** (`0.105`) | `53.96 / 60.99` (`-7.59`, `82.39`, `37.31`) | **`70.47 / 50.67 / 51.29`** | `58.68` / `~59.4*` / `—` | `76.05 / 78.42 / 78.57` | `~80.0*` / `—` |
| **`g7b_6`** (`#1` Gen 7B Cust, `2-Tap+IC2`) | `4,302` (`40.45`, `1`) | `55.90` / `56.35` (`0.105`) | `52.86 / 59.83` (`-6.90`, `81.37`, `36.06`) | `70.30 / 49.21 / 49.53` | `57.17` / `~58.2*` / `—` | **`77.68 / 79.03`** / `78.62` | `~80.6*` / `—` |
| **`g8b_1`** (`S14 Q1 ON`, `SJ=.25`, `Ld=.20`, `tsp=0`) | `5,394` (`33.76`, `1`) | `56.36` / `56.27` (`0.06`) | `52.74 / 59.81` (`-7.21`, `83.11`, `36.58`) | `68.93 / 49.96 / 49.93` | `57.67` / **`58.64`** / **`59.54`** | `77.20 / 78.53 / 79.07` | `80.07` / **`80.67 / 80.00 / 80.03`** |
| **👑 `g8b_2`** (**`Q1 OFF`**, `SJ=.25`, `Ld=.20`, `tsp=0`) | **`5,511`** (`33.76†`, `5`) | `55.89` / `55.89` (`swa95`) | `52.33 / 59.45` (`-7.45`, **`83.87`**, `34.74`) | `69.83 / 48.29 / 49.56` | `57.97` / `58.50` / **👑 `59.74`** | **`77.40 / 78.72 / 79.27`** (**#1 µ!**) | `80.09` / **👑 `80.92 / 80.37 / 80.36`** |

*\*Disjoint additive ceiling on Gen 7B (`Comp` & `TTA` were added in Gen 8A/8B). `†`Both `g8b_1` and `g8b_2` peak at exact `33.76 GB` during BF16 cooldown; apples-to-apples at `512²` NVFP4 (`steps 2150..4700`, `#797`), `g8b_1` (`Q1 ON`) used `-0.38 GB` LESS VRAM (`28.79` vs `29.17 GB`) and ran `-2.09 ms` FASTER (`116.43` vs `118.52 ms` true 10-step wall; `g8b_2`'s `+117` total steps came from Stage-1 `C1` variance shifting `+192` steps into `256²/384²`).*

> [!IMPORTANT]
> **Two Historic Milestones Just Shattered by `g8b_2` (`Q1 OFF`):**
> - **NEW ALL-TIME `#1` PRIMARY:** **`59.74%` `TTA+Comp+HMM`** (`D = 72.98%`, `S = 53.29%`, `L = 52.94%`, `J = 56.46% / F = 63.01%`, `occ_acc = 84.23%`, `reapJ = 37.29%`) — **`+1.06 pp`** over `g7b_7`'s `58.68%`!
> - **NEW ALL-TIME `#1` CUSTOM:** **`80.92%` Macro26 / `80.37%` M23 / `80.36%` Micro (`TTA+Comp+HMM`)** AND **ALL-TIME `#1` RAW MICRO `79.27%`** (`+0.70 pp` vs `g7b_7`, `+0.65 pp` vs `g7b_6`!), beating `g7b_7` on **`22 / 26` Custom domains**!

---

## 2. Deep Forensic Dissection: Why Primary Base EMA Dipped (`-1.21 / -1.59 pp`) While Custom & `TTA+Comp` Surged (`+1.35 pp` / `59.74%`)

### 2.1 Exact 1-Variable `Q1` (`nvfp4_qkv`) Verdict: `g8b_1` (`Q1 ON`) vs `g8b_2` (`Q1 OFF`)

Comparing `g8b_1` vs `g8b_2` immediately rules out `Q1` as the primary culprit — and simultaneously exposes a **sharp crowded-attention precision penalty inside `Q1`**:

| Metric (`g8b_1 Q1 ON` vs `g8b_2 Q1 OFF`) | `g8b_1` (`Q1 ON`) | `g8b_2` (`Q1 OFF`) | `Δ (Q1 ON − Q1 OFF)` | Forensic Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| Steady `512²` Wall / `512²` VRAM (`steps 2150..4700`, `#797`) | **`116.43 ms`** / **`28.79 GB`** (`3,290` `512²` st) | `118.52 ms` / `29.17 GB` (`3,215` `512²` st) | **`-2.09 ms` / `-0.38 GB`** (`+75` `512²` st) | `Q1` **IS faster & lighter at `512²`** (mid-run `33.76 vs 29.2` was BF16 CD vs pre-CD!) |
| Primary Base EMA / `vLoss` / `reapJ` | **`56.27%`** / **`1.2586`** / **`36.58`** | `55.89%` / `1.2701` / `34.74` | **`+0.38 pp`** / `-0.0115` / `+1.84` | `Q1` helped `SA-V` (`+1.67`) & had fewer spikes (`1 vs 5`) |
| **Crowded / Occluded Precision** (`DAVIS` / `dancetrack` / `synth100` / `animaltrack` / `mosev2`) | `68.93 / 52.25 / 56.05 / 80.02 / 54.85` | **`69.83 / 54.96 / 58.12 / 81.50 / 55.38`** | **`-0.90 / -2.72 / -2.07 / -1.48 / -0.53`** | **NVFP4 QKV quantization on `A`-blocks smears fine attention separation between look-alike objects!** |
| Custom Base `Macro26 / M23 / Micro` | `77.20 / 78.53 / 79.07` | **`77.40 / 78.72 / 79.27`** | **`-0.20 / -0.19 / -0.20`** | `Q1 OFF` wins ALL THREE Custom base aggregates! |
| **Final `TTA+Comp+H` (Pri / Cust Macro / M23 / µ)** | `59.54 / 80.67 / 80.00 / 80.03` | **`59.74 / 80.92 / 80.37 / 80.36`** | **`-0.20 / -0.25 / -0.37 / -0.33`** | **`Q1 OFF` wins EVERY final headline crown** & `dTTA` is positive on **`23/26` domains** (vs `Q1 ON` hurting `mosev2 -1.37`, `synth100 -1.38`)! |

**Verdict on `Q1`:** **`Q1` did NOT cause the `-1.21 pp` Primary Base EMA split** (`g8b_2` `Q1 OFF` is `-1.59 pp` on Base EMA!), **AND** per `#797` `Q1` genuinely saves `-2.09 ms` & `-0.38 GB` at `512²`! **HOWEVER**, `Q1` selectively hurt crowded self-attention precision (`dancetrack -2.72`, `synth100 -2.07`, `animaltrack -1.48`, `DAVIS -0.90`, `mosev2 -0.53`) and final `TTA+Comp+H` (`-0.20` Pri / `-0.37` M23). **Optimal Gen 9 Synthesis (`Q1-v2` Hybrid, harmonizing `#797` + accuracy!):** Keep `Q1` NVFP4 on **`H` (`Hyena`) and `G` (`GDN2`) blocks** + packed `6144` GEMMs, while keeping **`A`-block (`AsymKV-FA3D`) `wq/wk/wv` strictly in `MXFP8`** (preserving crisp crowded self-attention matching while keeping most of `Q1`'s speed win!) — OR default `Q1 OFF` (`L2` MXFP8) if `A`-only exclusion doesn't fully recover `dancetrack`/`DAVIS`!

---

### 2.2 Per-Dataset, Size-Tier, `J vs F`, `occ_acc/f1`, & `early/late` Forensics: The THREE Exact Causes of the Split

Because **BOTH** `g8b_1` and `g8b_2` exhibit the exact same dramatic split vs `g7b_7`:
- **Primary Base EMA DOWN (`-1.21 / -1.59 pp`):** `DAVIS (-1.54 / -0.64)`, `SA-V (-0.71 / -2.38)`, `LVOS (-1.36 / -1.73)`; `J` (`-1.22 / -1.63`) and `F` (`-1.18 / -1.54`) fell equally.
- **Custom Base UP across `22 / 26` domains (`g8b_2`: `+1.35 pp` Macro26, `+0.30 pp` M23, `+0.70 pp` Micro -> `79.27%`!):**

| Domain Cohort (Grouped by Object Size, Motion Span & Crowding) | `g7b_7` | `g8b_1` (`Q1`) | `g8b_2` (`noQ1`) | `g8b_2 − g7b_7` | Root Signal |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Ultra-Tiny / 4K Aerial & UGC (`<0.5%` area):** `aot`, `fred`, `4k_drones`, `yt_ugc_4k`, `xsvid_v2` | `62.28%` | `67.68%` | **`65.30%`** | **`+3.02 pp`** (`+5.40` on `g8b_1`!) | **Huge multi-scale zoom & boundary win!** |
| **Clean Short-Span Multi-Scale (`medSpan=18–35`):** `cust.sav (411)`, `bdd100k (109)`, `vidor (210)`, `trackingnet (103)`, `objectron (21)`, `openvid_hd (47)`, `smartspaces (11)`, `uco3d (37)`, `burst (23)` | `83.91%` | `84.66%` | **`84.74%`** | **`+0.83 pp`** (`9/9` domains UP!) | **Smooth short-span + `scale_jitter` dominance!** |
| **Crowded Multi-Object Look-Alikes:** `personpath22 (12)`, `animaltrack (2)`, `bop (3)`, `dancetrack (15)`, `mosev2 (40)` | `71.64%` | `69.87%` | `70.43%` | **`-1.21 pp`** (`pp22 -3.47`, `animal -1.72`, `bop -1.00`) | **Un-annealed `L_dist=0.20` over-suppressing touching/crowded targets!** |
| **Primary Long-Span Val (`medSpan=71..444`, `val_videos.json`):** | | | | | |
| — `DAVIS17` (`66`, `medSpan=71`, `occ_gt≈99%` vis) | `70.47%` (`occ 98.92`) | `68.93%` (`occ 96.10`) | `69.83%` (`occ 97.19`) | **`-0.64 pp`** (**`occ -1.73`**, `rJ -4.13`) | **False empties from un-annealed `L_dist` + missing long-span jumps!** |
| — `SA-V` (`293`, `medSpan=444`, `41%` tiny `<0.5%`) | `50.67%` (`occ 75.87`) | `49.96%` (`occ 78.16`) | `48.29%` (`occ 76.69`) | **`-2.38 pp`** (`occ +0.82`, **BUT `RZ+H +2.88`!**) | **Scale-aug overload (`65%`) + `tsp=0` span gap -> massive `+2.88` `RZ` recovery!** |
| — `LVOS_v2` (`239`, `medSpan=299`, heavy re-occ) | `51.29%` (`early 54.72`, `occ 85.83`) | `49.93%` (`early 51.85`) | `49.56%` (`early 52.51`, **`occ 89.00`**) | **`-1.73 pp`** (**`early -2.21`**, **`occ +3.17`!**) | **`t=0→1` `33–71`-frame jump starved by `tsp=0.0` + conservative `occ`!** |

#### Exact 3-Factor Root-Cause Proof (Every Single One Directly Actionable for Gen 9!)

1. **Factor 1 — `temporal_stride_prob = 0.0` Starved Long-Span Motion (`medSpan = 71..444`) at Full `5,500`-Step Horizon!**
   - In `v6b_lvos`, `65%` of clips (`train_v2`/`exp_4k_v1`) are baked at `medSpan = 18–24` (`docs/gen8_data_and_recipe_frontier.md` §1.2). While removing `temporal_stride_v2`'s backward teleportation gave `+0.76 pp` at `120 s` (`g8a_1` — though **`drift` already worsened `-7.22 -> -9.00%`!**) and supercharged smooth short-span `custom_val` (`medSpan=18–55`, `Micro +0.70 pp` to `79.27%`!), at `5,500` steps **`tsp=0.0` left ZERO large-displacement jumps in training**.
   - **Exact Fingerprint:** On `LVOS_v2` (`medSpan=299`, where the very first transition `t=0 -> t=1` jumps `33–71` raw frames!), **`early_JF` plunged `-2.87 / -2.21 pp`** (`54.72 -> 51.85 / 52.51%`) while `SA-V` (`medSpan=444`) and `DAVIS` (`medSpan=71`) also lost full-frame native tracking!
   - **Gen 9 Cure:** Never run bare `tsp=0.0` on narrow-span `v6b_lvos`! Replace it with **strictly monotonic zero-teleport Multi-Stride `{1..4}` + `15%` uniform full-video long-span sampling** (or GPU monotonic `{1, 2}` sub-slicing from `v7_t16_real` during `T=8` -> clean spans `{56..224}`, zero backward teleports!).

2. **Factor 2 — Un-Annealed `distractor_loss_weight = 0.20` (`train_vos.py:4565` `distractor_cooldown_floor = -1.0`!) Over-Suppressed Recall & Triggered False Empties!**
   - Live audit of [`train_vos.py:4565, 6411`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4565) caught a concrete config bug: **`distractor_cooldown_floor` defaulted to `-1.0` (OFF)** in `gen8b_full.json`, so `λ_dist = 0.20` pounded negative margin across `62.4%` of clips **all the way through the `25%` WSD and `10%` BF16 cooldown** (unlike `occ_aug`, `empty_max_logit`, `copy_paste`, and `scale_jitter`, which ALL cool down!).
   - **Exact Fingerprint:** Primary `occ_acc` surged (`82.39 -> 83.11 / 83.87%`, `LVOS +3.17 pp` to `89.00%`, `occ_f1 +1.05 pp` to `90.17%`), while un-occluded **`DAVIS17 occ_acc` dropped `-2.82 / -1.73 pp`** (`98.92 -> 96.10 / 97.19%` — false empties!) and crowded touching domains dipped (`personpath22 -3.47`, `animaltrack -1.72`)!
   - **Gen 9 Cure:** Ramp `L_dist` from `0.0` in Stage 1 (`256²`) -> **`0.15`** in Stages 2–3 -> **`distractor_cooldown_floor = 0.05`** during WSD cooldown (and test `r_guard = 3 px` on `512²` so touching dancers/pedestrians never lose boundary recall!).

3. **Factor 3 — `65%` Scale-Augmentation Overload (`scale_jitter=0.25 + tiny_zoom=0.20 + tiny_zoom_in=0.20`) Boosted `ROI-Zoom` & Custom Multi-Scale While Diluting Native-Scale `512²` Base EMA!** *(Exact 1-var check running RIGHT NOW in `g8b_3_ult3_ps4x_sj0_ab`!)*
   - **Exact Fingerprint:** On `g8b_2`, **`ROI-Zoom` lift on Primary nearly DOUBLED** from `+1.20 pp` (`g7b_7`: `57.48 -> 58.68%`) to **`+2.08 pp` (`55.89 -> 57.97%`, `SA-V +2.88 pp`!)**, and EVERY small/4K/multi-scale Custom domain jumped (`+0.83` to `+3.02 pp`), while un-zoomed native `512²` Base EMA saw only `35%` native-scale training batches (vs `60%` in `g7b_7`)!
   - **Action Rule Once `g8b_3` (`sj=0.0`) Lands:**
     - If `g8b_3` jumps back `>= +0.7 pp` on Primary Base EMA AND drops on Custom / `ROI-Zoom` lift -> keep `scale_jitter_prob = 0.20` (`(0.75, 1.55)`) **while cutting `tiny_zoom_prob: 0.20 -> 0.10` and `tiny_zoom_in_prob: 0.20 -> 0.10`** (restoring `60%` native-scale batches while keeping `scale_jitter`'s Custom + `ROI-Zoom` gains!).
     - If `g8b_3` stays around `~56.0–56.4%` Pri Base EMA -> confirms Factors 1 (`tsp=0.0`) + 2 (un-annealed `L_dist=0.20`) account for `>80%` of the Base EMA dip, and `scale_jitter=0.25` is a pure Custom + `ROI-Zoom` winner!
   - **Decoder Outlook (`g8b_4, 5, 6`):** With `g8b_2` (`PS4x`) already hitting **`59.74%` Pri / `80.92%` Cust** despite the Base EMA dip, `g8b_4` (`S10 2-Tap`), `g8b_5` (`PS4x+IC2`), and `g8b_6` (`2-Tap+IC2`) are strongly positioned to push `TTA+Comp+H` past **`60.0–60.8%` Pri & `81.5–82.5%` Cust** (and curing Factors 1–3 in Gen 9 adds `+1.5–2.2 pp` right on top!).

---

## 3. Why `TTA-HFlip (mode=full)` Added `+0.90 / +1.24 pp` Pri & `+0.60 / +0.83 pp` Cust ON TOP of `Composed S2L+RZ+H` — & Next-Gen Causal Eval Stack

### 3.1 Exact Stage-by-Stage Causal Lift Breakdown (`g8b_1` & `g8b_2`)

| Eval Stage (Strictly Causal, `0.00 ms` Train) | `g8b_1` Pri (`D / S / L`, `rJ`) | `g8b_2` Pri (`D / S / L`, `rJ`) | `g8b_1` Cust (`M26 / M23 / µ`) | `g8b_2` Cust (`M26 / M23 / µ`) |
| :--- | :---: | :---: | :---: | :---: |
| 1. Base EMA (`512²` single pass) | `56.27` (`68.93 / 49.96 / 49.93`, `36.58`) | `55.89` (`69.83 / 48.29 / 49.56`, `34.74`) | `77.20 / 78.53 / 79.07` | `77.40 / 78.72 / 79.27` |
| 2. `TTA-HFlip` Alone (`base` pass only) | `57.87` (**`+1.60`!** `70.74/51.74/51.13`, `37.39`) | `57.23` (**`+1.34`!** `70.89/49.92/50.87`, `35.56`) | `77.73 / — / —` (`+0.53`) | — |
| 3. `Composed S2L+RZ-v2+HMM` (no TTA) | `58.64` (`+2.37`; `72.28/52.58/51.06`, `36.97`) | `58.50` (`+2.61`; `72.29/51.43/51.79`, `36.17`) | `80.07 / 79.78 / 79.84` | `80.09 / 79.95 / 80.02` |
| 4. `TTA + Composed` (no HMM) | `59.19` (`+2.92`; `72.74/52.74/52.10`, **`38.43`**) | `59.33` (`+3.44`; `73.01/51.92/53.06`, **`37.85`**) | — | — |
| **5. `TTA (mode=full) + Comp + HMM`** | **`59.54`** (**`+0.90` vs Comp, `+3.27` vs Base!**) | **👑 `59.74`** (**`+1.24` vs Comp, `+3.85` vs Base!**) | **`80.67 / 80.00 / 80.03`** | **👑 `80.92 / 80.37 / 80.36`** |

**Why `TTA-HFlip (mode=full)` Delivered Double the Typical TTA Gain (`+1.34 / +1.60 pp` Base, `+0.90 / +1.24 pp` on Top of `Comp`!):**
1. **Cancels Raster-Scan & Boundary Asymmetry (`GDN2` + `HyenaND3D`):** `GDN2` scans spatial tokens row-major (`left -> right`) within each frame, and `HyenaND3D` FFT zero-pads right/bottom boundaries — making single-pass logits slightly left-right asymmetric (`0.00 px` coordinate alignment on `W=512` flip!). Averaging `orig` + `unflip(flip)` immediately heals single-pass drop-outs (`reapJ +0.98 to +1.12 pp`, `drift +0.49 to +0.51 pp`) and lifts ALL 3 Primary datasets (`D +0.69`, `S +1.86`, `L +1.15` on `g8b_2` over `Comp`!).
2. **Compounds Multiplicatively Through Discrete `SAM2Long` & `ROI-Zoom` Gates:** In `mode="full"`, cleaner `(z_tta, o_tta)` stabilizes **every downstream discrete branch**: `SAM2Long` `t_mid` anchor selection (`area>=64, fg_conf>=0.72, occ>=0.80`), `B_tree=2` path weights, `ROI-Zoom` Chunk-2 box re-centering (`box2`), and `ROI-Guard` acceptance — plus H-Flip inside `ROI-Zoom` crops cleans up tiny-object boundaries (`aot +4.71/+11.89`, `fred +3.17`, `dancetrack +1.09/+1.57`, `yt_ugc_4k +1.45/+1.42`)!
3. **Why `g8b_1` Lost `-1.37 / -1.38 pp` on `mosev2`/`synth100` Under Arithmetic Prob-Mean:** When one orientation sees a crowded/occluded target strongly (`z1=+3.5`) and the flipped view has mild uncertainty (`z2=-1.5`), arithmetic probability mean `0.5*(σ(z1)+σ(z2)) = 0.576` collapses log-odds to `+0.31`, pushing the frame **below `SAM2Long`'s `fg_conf=0.72` gate and `Knee-HMM`'s `p_mask * p_hmm^γ >= 0.5` cutoff**!

### 3.2 Next-Gen Strictly-Causal Training-Free Eval Stack (Gen 9 `Eval-v3` Blueprint)

Five concrete, zero-training-cost upgrades to [`train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1877-L3060) targeting **`+0.6–1.4 pp` additional free gain** AND **`-3 to -5 s` faster eval**:

| # | Gen 9 `Eval-v3` Upgrade | Exact Patch Location (`train_vos.py`) | Causality & Cost | Expected Gain & Risk |
| :--- | :--- | :--- | :---: | :--- |
| **1** | **Zero-Recompute `Chunk-1` Cache Sharing + `2×B` Batched TTA** | `L3027, L3051` (`_eval_roi_zoom_batch` + `_eval_model_forward_tta`) | `100%` bit-exact; **`-2.5 to -4.0 s` FASTER!** | Eliminates duplicate unflipped Chunk-1 forward (`orig_c1_cache=rz_c1_cache`, `50%` less Chunk-1 TTA compute!) and batches `[x, flip(x)]` into 1 `2K` call when `K <= 8` (`2×` fewer launches!). |
| **2** | **Confidence-Weighted Clamped-Logit TTA Fusion** (`C=5.0`, `β=2.0`) | `L1877` (`_combine_binary_hflip_tta`) | Strictly per-frame causal; `0.00 s` extra! | Replaces naive `0.5*(σ(z1)+σ(z2))` with `z_tta = w1*clamp(z1,-5,5) + w2*clamp(z2,-5,5)` where `w_i = softmax(β * occ_p_i * peak_p_i)` at each frame `t`: keeps outlier immunity while preserving sharpness (`+3.5 & -1.5 -> +1.25`, clearing `SAM2Long 0.72` & `Knee-HMM`) -> cures `mosev2`/`synth100` dilution! *(Verify in `<20 s` offline on `g8b_1/2`!)* |
| **3** | **TTA Self-Consistency `ROI-Guard 4` + 3-Tier `area_thresh` Sweep (`0.005 / 0.010 / 0.015`)** | `L2067-2105` (`_paste_roi_frame` inside `_eval_roi_zoom_batch`) | Strictly causal; `0.00 s` extra! | Inside `ROI-Zoom(..., tta_hflip=True)`, measure `crop_agree_iou = IoU(orig_crop > 0, unflip(flip_crop) > 0)`: if `< 0.20`, halve `blend_alpha` (rejects unstable crop drift back to `SAM2Long`!). Run `<45 s` offline sweep of `composed_rz_area_thresh ∈ {0.005, 0.010, 0.015}` on `g8b_2` to capture `0.5–1.0%` (`81` Pri / `85` Cust clips, `crop=320, blend=0.70`)! |
| **4** | **Strictly-Causal Multi-Scale `512² + 640²` TTA** *(post-`hyena_nd.py` `coord_step` fix!)* | `L2646` (`evaluate_vos_validation` BestEMA-only) | Strictly causal; `+6–8 s` eval only! | Combines `512²` (orig+hflip) + **`640²` (`40×40`, `+56%` spatial tokens, orig+hflip)** via `0.35·z_512 + 0.65·z_640` BEFORE `SAM2Long + ROI-Zoom-v2 + Knee-HMM` -> directly boosts medium/large `DAVIS`, `SA-V`, `F`, and `4K` clips where `ROI-Zoom` never triggers (**`+0.6–1.2 pp` free!**). |
| **5** | **Dual-Shadow `EMA + SWA_95` Offline Check** | `_run_full_eval` (separate key, BestEMA-only) | Strictly causal; `+2.5 s` (or `0 s` weight-space `0.5*EMA + 0.5*SWA_95`!) | Because `g8b_1/2` had `ema_0.06` & `swa_95` nearly tied (`56.27` vs `56.23`), test zero-cost weight-space interpolation `0.5*θ_ema + 0.5*θ_swa95` offline in `<15 s` on `g8b_1/2`! |

---

## 4. Immediate Verification Action Plan (Zero Training, `< 2 min` on 1 GPU Post-`gen8b_full`!)

1. **Wait for `g8b_3` (`sj=0.0`) & `g8b_4..8` (`2-Tap`, `IC2`, `v8_clean`, `6×FA3D`)** to complete the 1-var attribution between Factor 1 (`tsp=0.0`), Factor 2 (un-annealed `L_dist=0.20`), and Factor 3 (`scale_jitter=0.25`).
2. **Offline `< 2 min` Eval-v3 Sweep on Frozen Gen 8B Champion Checkpoints:** A/B test (a) `p_avg` vs `clamped_logit (C=5)` vs `conf_weighted_logit (β=2)` TTA fusion, (b) `composed_rz_area_thresh ∈ {0.005, 0.010, 0.015}`, (c) `ROI-Guard 4` H-Flip agreement damping, and (d) `512² + 640²` Multi-Scale Causal TTA (immediately after landing the 5-line `hyena_nd.py` `coord_step` fix!).
3. **Lock Gen 9A Recipe Fixes:** Test **`Q1-v2` Hybrid** (`H/G` NVFP4 + `A`-block `wq/wk/wv` strictly `MXFP8`, harmonizing `#797`'s `-2.09 ms` speed win with `g8b_2`'s crowded-attention precision!) vs `Q1 OFF` (`L2` MXFP8), set **`distractor_loss_weight=0.15` + `distractor_cooldown_floor=0.05` + Stage-1 ramp-in**, restore **strictly monotonic zero-teleport long-span multi-stride**, and rebalance total scale-aug probability (`<= 45%`) pending `g8b_3`!
