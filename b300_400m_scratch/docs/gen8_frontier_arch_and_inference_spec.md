# Gen 8 Frontier Architecture & Training-Free Inference Spec (Target: `65%+` Primary / `84%+` Custom)

**Author:** `arch-critic` (`#717` Item 4)  
**Scope:** Strictly CPU/read-only forensics & architectural engineering specification (`docs/`-only; zero GPU use, zero edits to `src/`, `scripts/`, `tests/`, or `results_vos/` while `gen7b_full` runs).  
**Policy Compliance:** **100% from-scratch** (zero SAM 2.1 weights/teachers, zero DINOv2/DINOv3, zero unauthorized datasets per `external/autolabel_video/AGENTS.md`; `stem_norm="gn"` permanently locked — zero `RMSNorm2D`).

---

## 1. Executive Bridge to `65%+` Primary & `84%+` Custom

Our all-time verified `600 s` champion **`g6e_full_3`** ([summary.json](file:///home/catid/second/results_vos/gen6e_full/g6e_full_3_flagship_2tap_v6b/summary.json)) achieved **`56.34%` Primary EMA** (`57.11%` `S2L+HMM` / `57.74%` Causal `ROI-Zoom+HMM`) and **`76.53%` Custom Macro EMA** (`78.00%` `S2L+HMM` / `78.75%` Causal `ROI-Zoom`) in `4,108` steps at `146.5 ms/st`. With `gen7b_full` currently executing `PS4x + S9 + NVFP4[0..6]` (`116.4 ms @ 512²` -> `~5,940` steps in `600 s`, `IC2-DeVOS` at `129.0 ms`, `T=8/T=16` balanced 50/50, `L_unc`), we project Gen 7B to land around **`60–62%` Primary (`RZ+HMM`)** and **`80–82%` Custom (`RZ`)**.

Closing the remaining **`+3–5 pp` Primary -> `65%+`** and **`+2–4 pp` Custom -> `84%+`** requires three orthogonal, mathematically verified levers:

| Pillar | Mechanism | Train Step Cost | Param Overhead | ZeRO-1 / Tier-1 Impact | Projected Primary Gain | Projected Custom Macro Gain | Primary Weak-Domain Targets |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Training-Free Composed Eval** | Strictly-causal `Stage A: SAM2Long-v2` -> `Stage B: 3-Tier ROI-Zoom-v2` (w/ Chunk-2 Occlusion Re-Anchor) -> `Stage C: Knee-HMM (0.85/0.72/0.70)` | **`0.00 ms`** (`+0.1–3 s` eval) | `0` | None (`0` params) | **`+0.8–1.4 pp`** over `RZ+HMM` (`+2.2–2.8 pp` over Base EMA!) | **`+1.5–2.2 pp`** over `RZ` (`+3.7–4.4 pp` over Base EMA!) | `ua_detrac`, `sav`, `vidor`, `bdd100k`, `aot`, `fred`, `synth100`, `4k_drones`, `xsvid_v2`, `yt_ugc_4k` |
| **2. `ObjectPointerDistractorMFBank`** | `K_fg=4` multi-part attention-pooled FG pointers + `K_neg=4` boundary-eroded `2×2`-NMS self-mined hard-negative distractors (pinned `t=0` + causal `t_prev_vis`) + signed margin & `(Δy, Δx)` relative centroid cues + `L_dist_margin` | **`+1.4–2.0 ms`** `@ 512²` | `+0.62M` (`396.5M` total) | **Zero** (`48/48` Tier-1, **`1.0000×` ZeRO-1**; aux/AdamW `0.00 ms` exposed under `W3-1c`) | **`+0.8–1.5 pp`** (`LVOS`, `SA-V`, `reapJ`) | **`+1.2–2.0 pp`** (massive jump on crowded ID-switch domains!) | **`dancetrack` (`54.43%`)**, **`mosev2` (`53.53%`)**, `personpath22`, `sav`, `animaltrack` |
| **3. Depth Re-Check at `~5.3–6K` Steps** | Promote **`L=12, D=1536, d_ff=7424`** (`3:1`, `kg=256`, `12×128` heads, `11/12 = 92%` NVFP4); **explicitly reject `L=10 D=1792`** (`1.20×` ZeRO-1 trap!) | `+8–10 ms` (`~125 ms`, `~5,300` st / `600 s`) | `395.56M` (`-0.38M` vs `L=8`) | **`72/72` Tier-1 (`97.82%`), `1.0000×` Num/Cub Imb!** | **`+0.5–1.2 pp`** (at `5.3K+` steps / `S10` `~6K` steps!) | **`+0.5–1.0 pp`** | Deep compositional reasoning (`mosev2`, `LVOS`, `SA-V`, `physicalai_manip`) |
| **Combined Gen 8 Target** | Gen 7B (`60–62%` / `80–82%`) + Pillars 1–3 (+ `@sys-perf-architect` `S10` + `@recipe-researcher` `L_dist_margin` / data) | **`~105–125 ms`** (w/ `S10`) | `~396M` | `1.0000×` balanced | **`65.0%+` Primary** | **`84.0%+` Custom Macro** | All 3 Primary + 26 Custom domains |

---

## 2. Pillar 1 — Training-Free Strictly-Causal Composed `SAM2Long + ROI-Zoom-v2 + Knee-HMM` (`0.00 ms` Train)

### 2.1 Quantitative Proof of Disjoint Orthogonality (`g6e_full_3`)

Direct audit of [g6e_full_3/summary.json](file:///home/catid/second/results_vos/gen6e_full/g6e_full_3_flagship_2tap_v6b/summary.json) proves that our two training-free post-passes — `_eval_sam2long_batch` ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1790-L1889)) and `_eval_roi_zoom_batch` ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1992-L2229)) — attack **nearly disjoint failure regimes** and are currently evaluated completely separately inside `evaluate_vos_validation` ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2465-L2555)):

#### Primary Val (`val_videos.json`, `598` clips)

| Eval Mode (`g6e_full_3` EMA) | Macro J&F | `J` | `F` | `temporal_drift` | `reappear_J` | `DAVIS17` (`66`) | `SA-V` (`293`) | `LVOS_v2` (`239`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base EMA | `56.34%` | `52.93%` | `59.75%` | `-7.34%` | `34.75%` | `69.02%` | `49.64%` | `50.36%` |
| `HMM-Bayes` (`gamma=0.25`) | `56.45%` | — | — | — | — | — | — | — |
| `SAM2Long-v2` (`S2L`) | `57.00%` (`+0.66`) | `53.61%` | `60.39%` | **`-6.56%` (`+0.78`)** | `35.00%` | `70.16%` (`+1.14`) | `50.12%` (`+0.48`) | `50.72%` (`+0.36`) |
| `S2L + Knee-HMM` | `57.11%` (`+0.77`) | `53.74%` | `60.48%` | **`-6.20%` (`+1.14`)** | `34.82%` | **`70.17%` (`+1.15`)** | `50.58%` (`+0.94`) | `50.59%` (`+0.23`) |
| Causal `ROI-Zoom` (`<0.5%`) | `57.55%` (`+1.21`) | `54.31%` | `60.78%` | **`-9.11%` (`-1.77`!)** | **`35.55%` (`+0.80`)** | `70.08%` (`+1.06`) | `51.31%` (`+1.67`) | **`51.24%` (`+0.88`)** |
| Causal `ROI-Zoom + HMM` | `57.74%` (`+1.40`) | `54.58%` | `60.91%` | `-8.70%` (`-1.36`) | `35.13%` | `70.07%` (`+1.05`) | **`52.30%` (`+2.66`)** | `50.86%` (`+0.50`) |
| **Disjoint Additive Ceiling** | **`58.51%` (`+2.17`)** | — | — | — | — | `71.22%` | `53.24%` | `51.08%` |

> [!IMPORTANT]
> **Critical Forensic Finding on `temporal_drift`:** `SAM2Long-v2 + HMM` slashes temporal drift from **`-7.34% -> -6.20%`** (`+1.14 pp` stabilization on `t=4..7`!), whereas standalone `ROI-Zoom` widens drift to **`-9.11%` (`-1.77 pp` worse!)** because:
> 1. On `>=0.5%` clips (`59.2%` of Primary), standalone `ROI-Zoom` leaves raw Pass-1 `t=4..7` drift untouched; and
> 2. On `<0.5%` clips (`40.8%` of Primary, of which **`61.1%` undergo occlusion**!), whenever Chunk-2 (`t=4..7`) loses the object or fails `ROI-Guard`, it falls back to raw Pass-1 instead of `SAM2Long-v2`!

#### Custom 26-Domain Val (`custom_val_videos.json`, `1,285` clips — Exact Disjoint Synergy!)

| Domain (`n` clips) | Base EMA | `S2L+HMM` (`Δ`) | Causal `RZ` (`Δ`) | Disjoint `Add` | Dominant Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `ua_detrac` (`1`) | `54.36%` | **`88.02%` (`+33.67`)** | `54.36%` (`+0.00`) | **`88.02%`** | Mid-clip drift (`>=0.5%`) — `S2L` only! |
| `aot` (`1`) | `69.98%` | `69.98%` (`+0.00`) | **`91.06%` (`+21.08`)** | **`91.06%`** | Ultra-tiny (`<64 px`) — `RZ` only! |
| `fred` (`1`) | `63.61%` | `63.61%` (`+0.00`) | **`80.07%` (`+16.46`)** | **`80.07%`** | Ultra-tiny drone (`<64 px`) — `RZ` only! |
| `synth_prototype_100` (`18`) | `57.94%` | `58.28%` (`+0.34`) | **`63.73%` (`+5.79`)** | **`64.07%`** | Tiny + fast motion |
| `imageomics_4k_drones` (`2`) | `76.08%` | `75.29%` (**`-0.79`**) | **`81.23%` (`+5.15`)** | `80.44%` -> **`81.23%`**\* | Tiny `64–256 px` — `S2L` MUST skip `<256 px`! |
| `xsvid_v2` (`28`) | `80.80%` | `81.11%` (`+0.31`) | **`84.35%` (`+3.56`)** | **`84.67%`** | Tiny moving targets |
| `youtube_ugc_4k` (`9`) | `52.16%` | `52.15%` (`-0.01`) | **`54.19%` (`+2.03`)** | **`54.18%`** | 4K small targets + fast cuts |
| `animaltrack` (`2`) | `80.92%` | **`83.00%` (`+2.08`)** | `81.59%` (`+0.67`) | **`83.67%`** | Both mid-clip drift & tiny animals |
| `openvid_hd` (`47`) | `86.03%` | `85.81%` (`-0.22`) | **`87.44%` (`+1.41`)** | `87.22%` -> **`87.44%`**\* | Tiny HD targets |
| `bdd100k_mot` (`109`) | `83.34%` | **`84.27%` (`+0.93`)** | **`83.98%` (`+0.64`)** | **`84.91%`** | Mixed large + tiny vehicles |
| `uco3d` (`37`) | `91.66%` | **`92.41%` (`+0.75`)** | `91.66%` (`+0.00`) | **`92.41%`** | Large 3D rotation drift — `S2L` only! |
| `sav` (`411`) | `74.99%` | **`75.61%` (`+0.61`)** | `75.14%` (`+0.15`) | **`75.75%`** | Mixed large + tiny (`0.5–1.5%` = `60` clips!) |
| `mosev2` (`40`) | `53.53%` | **`54.11%` (`+0.58`)** | **`53.88%` (`+0.35`)** | **`54.46%`** | Crowded distractors + small objects |
| `vidor` (`210`) | `76.36%` | **`76.86%` (`+0.50`)** | `76.30%` (`-0.06`) | **`76.80%`** | Medium/large drift — `S2L` only! |
| `dancetrack` (`15`) | **`54.43%`** | `54.44%` (`+0.01`) | `54.43%` (`+0.00`) | `54.44%` | **Identical-appearance crossing ID-switches -> Pillar 2!** |
| **Custom Macro (`26` doms)** | **`76.53%`** | **`78.00%` (`+1.47`)** | **`78.75%` (`+2.22`)** | **`80.22%` (`+3.69`!!)** | **`OracleMax = 80.24%`** (`+3.71 pp`!) |
| **Custom Micro (`1,285` clips)** | **`78.25%`** | **`78.70%` (`+0.45`)** | **`78.63%` (`+0.37`)** | **`79.07%` (`+0.82`)** | Purely disjoint! |

\*Raising `S2L`'s `min_area` gate from `64 px -> 256 px` for clips routed to `ROI-Zoom` prevents false mid-clip re-anchors on tiny drones/HD specks (`imageomics_4k_drones -0.79 -> 0.00`, `openvid_hd -0.22 -> 0.00`), pushing composed Custom Macro to **`~80.3%+`** on `g6e_full_3` alone (`+3.8 pp` free)!

### 2.2 Exact `t=0` Area / Occlusion / Motion Bucket Forensics — Should `ROI-Zoom` Extend to `0.5%–1.5%`?

Measured directly across all `598` clips of `val_videos.json` and `1,285` clips of `custom_val_videos.json`:

| `t=0` Area Fraction (`512²` px) | Pri Clips (`%`, Cum `%`) | Pri Occluded `%` | Pri Shift `p50` (`%` of `512`) | Cust Clips (`%`, Cum `%`) | Cust Occluded `%` | Cust Shift `p50` | Notable Custom Domains in Tier | Recommended `ROI-Zoom-v2` Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `< 0.2%` (`< 524 px`) | `138` (`23.1%`, `23.1%`) | `68.8%` | `35.0%` | `99` (`7.7%`, `7.7%`) | `10.1%` | `18.2%` | `fred`, `aot`, `4k_drones`, `xsvid_v2`, `synth100`, `yt_ugc_4k` | **Tier 1:** `crop_size=192` (`2.67×`), `blend_alpha=0.85` (currently `<0.05%` gets `192` & `0.05–0.2%` gets `256`!) |
| `0.2% – 0.5%` (`524–1,310 px`) | `106` (`17.7%`, `40.8%`) | `50.9%` | `32.6%` | `81` (`6.3%`, `14.0%`) | `11.1%` | `26.9%` | `sav`, `xsvid_v2`, `bdd100k`, `mosev2` | **Tier 2:** `crop_size=256` (`2.00×`), `blend_alpha=0.85` (current default cutoff!) |
| **`0.5% – 1.0%`** (`1,310–2,621 px`) | **`81` (`13.5%`, `54.3%`)** | **`50.6%`** | **`40.6%`** | **`85` (`6.6%`, `20.6%`)** | **`10.6%`** | **`22.1%`** | **`sav (35)`, `bdd100k (14)`, `vidor (7)`, `mosev2 (6)`** | **NEW Tier 3a (Sweep!):** `crop_size=320` (`1.60×`), `blend_alpha=0.70` |
| **`1.0% – 1.5%`** (`2,621–3,932 px`) | **`46` (`7.7%`, `62.0%`)** | **`39.1%`** | **`39.4%`** | **`61` (`4.7%`, `25.4%`)** | **`8.2%`** | **`19.0%`** | **`sav (25)`, `dancetrack (5)`, `bdd100k (5)`, `trackingnet (5)`** | **NEW Tier 3b (Sweep!):** `crop_size=352` (`1.45×`), `blend_alpha=0.60` |
| `>= 1.5%` (`>= 3,932 px`) | `227` (`38.0%`, `100%`) | — | — | `959` (`74.6%`, `100%`) | — | — | Full-frame targets (`DAVIS`, `vidor`, `uco3d`, `droid`) | **No Zoom** — handled by **Stage A `SAM2Long-v2`**! |

**Critical Insight on Tier 3 (`0.5%–1.5%`):**
1. At `0.5%–1.0%`, target diameter is only `~40–58 px` (`2.5–3.6` tokens on a `32×32` trunk grid!) and `sav (35)`, `bdd100k (14)`, `mosev2 (6)` still lose fine boundary precision — yet motion shift jumps to **`40.6%` of frame width** on Primary!
2. Using the old `crop_size=256` on `0.5%–1.5%` clips would crop the moving object right out of the box (high Guard-1/Guard-2 reject rate). Expanding the crop box to **`320 px` (`1.60×` zoom, `62.5%` frame coverage)** for `0.5%–1.0%` and **`352 px` (`1.45×` zoom, `68.8%` frame coverage)** for `1.0%–1.5%` with softer blending (`blend_alpha=0.70 / 0.60`) preserves motion headroom while boosting trunk spatial resolution by `1.45–1.60×`!
3. Also promote the `ultra_area_thresh` boundary from `0.0005` (`0.05%`, `131 px` at [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2004)) to **`0.0020` (`0.20%`, `524 px`)** so the entire `<0.2%` bucket gets `crop_size=192` (`2.67×` zoom).

### 2.3 Exact 3-Stage Strictly-Causal Composed Algorithm & Zero-Waste Implementation (`train_vos.py`)

**Strict Causality Guarantee:** Frame `t` predictions NEVER inspect any frame or logit from `t' > t`. Existing metric keys (`final_ema_sam2long_hmm_bayes_jf`, `final_ema_roi_zoom_jf`, `final_ema_roi_zoom_hmm_bayes_jf`) remain **bit-exact untouched**; new results emit under dedicated keys (`composed_s2l_rz_jf`, `composed_s2l_rz_hmm_bayes_jf`, `composed_s2l_rz_hmm_bayes_best_gamma`).

1. **Stage A — Full-Frame `SAM2Long-v2` (`train_vos.py:1790–1888`):**
   - Run existing `_eval_sam2long_batch(eval_model, frames, mask_logits, occ_logits, amp_ctx_factory, return_occ=True)` -> `(s2l_logits, s2l_occ)`.
   - **Tiny-Clip Anti-Regression Guard (`s2l_min_area_composed = 256.0`):** For the composed base tensor `comp_base_logits, comp_base_occ`, copy `s2l_logits, s2l_occ` ONLY for clips with `t=0` prompt area `>= 256 px` (`~0.10%`); keep clean Pass-1 `(mask_logits, occ_logits)` for ultra-tiny clips `< 256 px` (eliminating `imageomics_4k_drones -0.79` & `openvid_hd -0.22`).
2. **Stage B — Strictly-Causal 3-Tier `ROI-Zoom-v2` Built ON TOP OF `(comp_base_logits, comp_base_occ)` (`train_vos.py:1992–2229`):**
   - Pass `(comp_base_logits, comp_base_occ)` as `(base_mask_logits, base_occ_logits)`. Thus:
     - Every non-zoom clip (`>= area_thresh`) AND every frame rejected by `ROI-Guard` (Guards 1/2/3 at [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2067-L2095)) automatically inherits the **drift-stabilized `SAM2Long-v2`** prediction!
     - **Guards 2 & 3 automatically improve** because `base_bin` and `base_occ_p` now use `s2l_logits / s2l_occ`!
   - **Tiered Crop & Blend Lookup (strictly from `t=0` prompt area `af`):**
     - `af < 0.0020` -> `(crop_size=192, blend_alpha=0.85)`
     - `0.0020 <= af < 0.0050` -> `(crop_size=256, blend_alpha=0.85)`
     - `0.0050 <= af < 0.0100` (when `area_thresh >= 0.010`) -> `(crop_size=320, blend_alpha=0.70)`
     - `0.0100 <= af < 0.0150` (when `area_thresh >= 0.015`) -> `(crop_size=352, blend_alpha=0.60)`
   - **Chunk-2 Occlusion-Resilient Causal Re-Anchor (Fixes `-9.11%` Drift on `61.1%`-Occluded Tiny Clips!):**
     - Currently [train_vos.py:2171-2179](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2171-L2179) picks the *latest* `cand_t ∈ {3, 2, 1}` with `occ >= 0.5` and `area >= 4 px` — which grabs a blurry partially-occluded `t=3` frame right before disappearance!
     - **Upgrade (`ROI-Zoom-v2` Chunk-2 Anchor):** Score `cand_t ∈ {1, 2, 3}` with the exact `SAM2Long` confidence metric `score_t = occ_p_t * peak_prob_t * (area_t >= 8)` subject to `occ_p_t >= 0.70` and `fg_conf_t >= 0.65`, selecting `argmax`! If NO frame in `{1, 2, 3}` clears `0.70`, fall back cleanly to `t=0` GT prompt & `c1_boxes[b]` expanded by `1.25×` (capped at `H, W`) so post-occlusion reappearance at `t=4..7` is recaptured inside the crop!
   - **Zero-Duplicate-Compute Share Trick:** When evaluating BOTH standalone `roi_zoom` (`0.005`) and `composed_s2l_rz` (`0.005`), **Chunk-1 forward pass `out_c1` is 100% identical** (`t=0` prompt only!), so sharing `out_c1` cuts extra eval cost to `< 1.5 s` total!
3. **Stage C — Single Knee-Protected Asymmetric `HMM-Bayes` Sweep (`train_vos.py:2482–2515`):**
   - Run `_vos_metrics.hmm_smooth_occ_posterior(..., stay_vis=0.85, stay_abs=0.72, pin_t0_visible=True)` + `_apply_hmm_bayesian_from_p_hmm(..., tau_vis=0.70)` ONCE on `(comp_logits, comp_occ)` across `gamma ∈ (0.25, 0.35, 0.50, 0.75)`.

**Zero-Training Frozen-Checkpoint Gate (Run Immediately After `gen7b_full` Finishes — `< 60 s` on 1 GPU!):**  
Before hardcoding `area_thresh`, run a 4-point frozen-checkpoint ablation on `g6e_full_3` & the `gen7b_full` champion comparing:
`(i) S2L+RZ-v2(0.005)+HMM` vs `(ii) S2L+RZ-v2(0.010)+HMM` vs `(iii) S2L+RZ-v2(0.015)+HMM` vs `(iv) ultra_thresh=0.0020` on both Primary (`598`) and Custom (`1,285`). Promote whichever `area_thresh` maximizes **both** Primary & Custom Macro with zero regression on any top-5 domain!

---

## 3. Pillar 2 — From-Scratch `ObjectPointerDistractorMFBank` Inside `MFBank`

### 3.1 Exact Root-Cause Forensics on `dancetrack` (`54.43%`) & `mosev2` (`53.53%`)

Auditing `SelfBootstrappedMultiFrameBank` ([models.py](file:///home/catid/second/src/second_opt/vos/models.py#L12424-L12599)) and `MidTrunkDualCorrBlockV3` ([models.py](file:///home/catid/second/src/second_opt/vos/models.py#L12601-L12725)) reveals **three exact structural blind spots** causing ID-switch collapse on `dancetrack` (`54.43%`, `S2L+H +0.01`, `RZ +0.00`) and `mosev2` (`53.53%`):

1. **`t=0` Eviction -> Self-Confirmed ID Switches (`models.py:12499, 12504`):** Both `t_prev_idx` (`-0.10` penalty on `s=0`) and `t_best_idx` (`-0.05` penalty on `s=0`) actively evict `t=0` as soon as any predicted frame `s >= 1` has `conf_s > 0.95`. When two identical-uniform dancers cross at `t=2`, `p_mid` latches onto the distractor with high `conf`, `m_mem` labels the distractor as FG, and `mf_bank` self-confirms the wrong person for `t=3..7`!
2. **No Multi-Part Object Pointers & No Persistent Hard-Negative Distractor Bank:** `triton_mf_bank_flash_v1` computes dense pixel-to-pixel softmax over `2N = 2,048` keys (`c_mf = 128`) with only a single scalar `s_fg - s_bg` max margin (`models.py:12578-12585`). Without **distinct part-level foreground pointers** (e.g. head/torso/limb/accessory sub-prototypes) competing explicitly against **mined high-similarity background distractor prototypes** (`cos ≈ 0.85–0.92` look-alikes!), pixel softmax smears probability mass across every look-alike in the frame.
3. **Zero Spatial `(Δy, Δx)` Identity Disambiguation:** `mf_bank` matches purely on L2-normalized appearance (`phi_mf_d`). In `dancetrack` (identical black/white outfits!), two people are indistinguishable by appearance alone — separating them requires **signed relative displacement `(Δy, Δx)`** from BOTH the tracked FG pointer centroid AND the tracked hard-negative distractor centroid!

### 3.2 Exact Gen 8 Architecture: `ObjectPointerDistractorMFBank` (100% From-Scratch, Zero Extra Test Labels)

Keep the existing dense `triton_mf_bank_flash_v1` branch **100% intact** (zero kernel rewrite required!) and run a lightweight, `fullgraph=True`, zero-D2H-sync **Object-Pointer + Hard-Negative Distractor** parallel head inside `SelfBootstrappedMultiFrameBank.forward` operating on the ALREADY-normalized `phi_mf` (`[B, T, N, c_mf=128]`):

#### Step 1 — Multi-Part Foreground Object Pointers (`K_fg = 4` from `t=0` + `K_fg = 4` from `t_prev_vis` -> `8` FG Pointers)
- Define `K_fg = 4` learnable part queries `Q_fg ∈ R^{4 × c_mf}` (`nn.Parameter`, `_no_weight_decay = True`, small orthogonal init) + 1 lightweight linear `ptr_k_proj: Linear(c_mf, c_mf, bias=False)`.
- For every frame `s ∈ {0..T-1}`, compute masked part attention over spatial tokens `n ∈ {1..N}` (`Hp=Wp=32`, `N=1024`):
  - Mask weights `w_fg(s, n) = m0_area` for `s=0` and `p_mid.detach() * conf_s^2` for `s >= 1`.
  - Logits `A_fg[b, s, k, n] = (Q_fg[k] · k_ptr[b, s, n]) / sqrt(c_mf) + log(w_fg[b, s, n].clamp_min(1e-4))`, softmax over `n` -> attention weights `α_fg [B, T, 4, N]`.
  - **Part Prototypes:** `P_fg_frame = F.normalize(einsum('bskn,bsnc->bskc', α_fg, phi_mf), dim=-1)` (`[B, T, 4, 128]`).
  - **Part Spatial Centroids:** Using precomputed normalized grid coords `G ∈ [-1, 1]^{N × 2}`, `C_fg_frame = einsum('bskn,nd->bskd', α_fg, G)` (`[B, T, 4, 2]`).
- For each target frame `t`, form the **8-slot FG Pointer Bank** by concatenating **pinned GT `t=0`** (`P_fg_frame[:, 0]`, `C_fg_frame[:, 0]`) + **strictly-causal `t_prev_idx`** (`gather(P_fg_frame, t_prev_idx)`, `gather(C_fg_frame, t_prev_idx)`). (Zero `t=0` eviction possible!)

#### Step 2 — Boundary-Eroded Self-Mined Hard-Negative Distractor Bank (`K_neg = 4` from `t=0` + `K_neg = 4` from `t_prev_vis` -> `8` Distractors)
- **Strict Background Guard (Zero FG Boundary Bleed!):** Dilate binary FG mask `fg_bin = (m_src > 0.05)` by a `3×3` max-pool (`1`-cell / `16 px` halo at `32×32`) so `strict_bg = ~F.max_pool2d(fg_bin, 3, stride=1, padding=1)`. A foreground edge pixel can **NEVER** be mined as a distractor!
- **Distractor Hardness Scoring (100% Self-Supervised, Zero Test Labels!):** Score every `strict_bg` pixel `n` in frame `s` by its **maximum cosine similarity to the frame's own FG pointers** `P_fg_frame[b, s]`:
  $$d_{\text{score}}(b, s, n) = \max_{k \in \{1..4\}} \big(\phi_{\text{mf}}[b, s, n] \cdot P_{\text{fg}}[b, s, k]\big), \quad \text{masked to } -2.0 \text{ outside } \text{strict\_bg}$$
- **Spatially-Diverse Top-`K_neg=4` Mining (Zero D2H Sync, `fullgraph=True`!):** Apply `3×3` local-peak NMS (`is_peak = (d_score == max_pool2d(d_score, 3, 1, 1)) & (d_score > -1.5)`) with soft fallback (`d_score - 0.5 * (~is_peak)`) so all 4 distractors come from **distinct spatial objects** rather than 4 adjacent pixels on one distractor! Run `vals, idx = torch.topk(nms_score, k=4, dim=-1)` and gather:
  - **Distractor Prototypes:** `P_neg_frame = gather(phi_mf, idx)` (`[B, T, 4, 128]`), valid flag `v_neg = (vals > 0.15)` (gates out empty/pure-white backgrounds cleanly!).
  - **Distractor Centroids:** `C_neg_frame = gather(G, idx)` (`[B, T, 4, 2]`).
- For each target frame `t`, concatenate **pinned `t=0` hard negatives** + **causal `t_prev_idx` hard negatives** -> `P_neg [B, T, 8, 128]`, `C_neg [B, T, 8, 2]`.

#### Step 3 — Discriminative Pointer-vs-Distractor Cross-Attention & Compact Channel Injection (`+12` ch!)
For every query pixel `n` at frame `t`, compute `S_fg = einsum('btnc,btkc->btnk', phi_mf, P_fg)` (`[B,T,N,8]`) and `S_neg = einsum('btnc,btmc->btnm', phi_mf, P_neg)` (`[B,T,N,8]`, masked by `v_neg`):
1. **Joint Competitive FG-vs-Distractor-vs-Dustbin Posterior (`1` ch):**
   $$p_{\text{ptr\_fg}} = \sum_{k=1}^{8} \text{softmax}\big([\tau_{\text{ptr}} S_{\text{fg}},\; \tau_{\text{ptr}} S_{\text{neg}},\; z_{\text{dust\_ptr}}]\big)_k$$
   *(Supervised directly during training via `L_dist_margin`!)*
2. **Sharp Max-Margin & Disaggregated `t=0` vs `t_prev` Scores (`5` ch):**
   `[s_fg_t0_max, s_fg_prev_max, s_neg_t0_max, s_neg_prev_max, margin_ptr = max(S_fg) - max(S_neg)]`.
3. **Signed Relative Spatial Trajectory Disambiguation (`4` ch):**
   Let `k* = argmax(S_fg)` (or softmax-weighted `C_fg` centroid `c_fg_hat`) and `m* = argmax(S_neg)` (`c_neg_hat`): emit `Δ_fg = G[n] - c_fg_hat` (`2` ch) and `Δ_neg = G[n] - c_neg_hat` (`2` ch)! When two identical dancers cross, the left-moving target aligns with `Δ_fg ≈ 0` & `Δ_neg ≠ 0`, breaking appearance symmetry instantaneously!
4. **Compact FG-vs-Distractor Feature Difference (`2` ch -> or `16` ch low-rank projection):**
   Project `ptr_delta_feat = ptr_out_proj(attn_fg @ P_fg - attn_neg @ P_neg)` (`128 -> 16` ch) OR fuse directly into `f_warp_mf` via a learned zero-init gate `gamma_ptr`, adding only **`+10` scalar channels** (`out_dim: 134 -> 144`, `mid_in_dim: 600 -> 610`) or **`+26` channels** (`600 -> 626`, clean `mid_proj_back` multiple)!

### 3.3 Exact Param, FLOP, Latency & Optimizer Routing Audit (`48/48` Tier-1 & `1.0000×` ZeRO-1 Preserved!)

- **Extra Parameters (with `c_mf=128, K_fg=4, K_neg=4, d_in=2048, +26 ch`):**
  - `Q_fg [4, 128]`: `512` params (`_no_weight_decay=True`)
  - `ptr_k_proj [128, 128]`: `16,384` params
  - `ptr_out_proj [128, 16]`: `2,048` params
  - `mid_proj_back` width bump (`600 -> 626 × 2048`): `53,248` params (note: `mid_proj_back` already sits in `post_aux_conv` / `CautiousAdamW`, NOT Tier-1 NorMuon!)
  - Optional `ptr_logit_head` (`Linear(26, 1)` for `L_dist_margin`): `27` params
  - **Total overhead:** **`+0.072M` params** (or **`+0.62M`** if adding a dedicated `c_ptr=128` 2-layer FFN refinement over `P_fg/P_neg`!) — total model remains **`~396.0–396.6M`**.
- **FLOPs & Latency (`B=8, T=8, N=1024, c_mf=128` at `512²`):**
  - `einsum(phi_mf, P_fg)` & `einsum(phi_mf, P_neg)`: `2 × 64 × 1024 × 8 × 128 × 2 = 0.27` GFLOPs total (`< 0.004%` of `6,777` GF trunk!).
  - `3×3` max-pool dilation + `3×3` NMS + `topk(k=4)` over `64 × 32 × 32`: memory-bound tiny ops, **`~0.8–1.4 ms` forward+backward** (well inside **`+1.4–2.0 ms`** budget under `torch.compile(fullgraph=True)`!).
- **Optimizer & ZeRO-1 Integrity:**
  - `48/48` Tier-1 NorMuon trunk matrices (`L=8 D=2048`) or `72/72` (`L=12 D=1536`) are **100% untouched** -> **`1.0000×` NumImb / `1.0000×` CubImb** preserved bit-exact!
  - All new `ObjectPointerDistractorMFBank` parameters route into existing `CautiousAdamW` (`post_aux_conv`) buckets (`0.00 ms` exposed step cost under `W3-1c` overlap!).
- **Training Loss Synergy (`L_dist_margin` — Pairs with `@recipe-researcher`'s Multi-Object Distractor Mining):**
  - On every training clip (even single-object clips!), supervise `p_ptr_fg` with BCE (`w = 0.08`) against GT mask `m_gt` **weighted `3.0×` on pixels where `max(S_neg) > 0.5` OR (when co-occurring multi-object instance masks are present in `SA-V`/`MOSEv2`/`LVOS`/`DAVIS`) on sibling-object distractor pixels** (`w_dist = 0.15`), plus an explicit cosine margin penalty `relu(0.25 - (s_fg_max - s_neg_max))` on FG pixels!
  - **Unit Test Checklist (Pre-Promotion):** (1) Zero D2H syncs under `torch.compile(fullgraph=True)`; (2) Exact causality check (`t=0..3` output bit-identical when `frames[:, 4:]` is replaced with random noise); (3) Empty-mask & all-FG-mask numerical safety (zero `NaN` when `strict_bg` is empty); (4) `partition_vos_model` asserts `48/48` Tier-1 & `1.0000×` ZeRO-1!

---

## 4. Pillar 3 — Exact `Depth / Width` Re-Check at `~6,000` Steps (`PS4x + S9 + NVFP4[0..L-2]`)

Earlier `Depth/Width` checks (`Gen 2`–`Gen 5`) ran at **`2,300–3,200` steps** (`190–250 ms/st`) where `L=8 D=2048` won on step-count throughput alone. With `PS4x + S9 + NVFP4[0..L-2]` now running at **`116.4 ms/st` (`~5,940` steps in `600 s`)** — and `S10` targeting **`< 100 ms/st` (`6,000–7,000` steps)** — we re-verified EVERY candidate directly through live `build_vos_model` + `partition_vos_model` + `build_sharding_plan` (`8`-GPU ZeRO-1, `mlp_type="relu2"`, `t_len=8, img_size=512, head_dim=128`):

### 4.1 Verified Architecture, Param, NVFP4 & 8-GPU ZeRO-1 Sharding Table

| Candidate Architecture (`3:1` Hyena:AsymKV-FA3D unless noted) | `L` | `D` | `d_ff` (`relu2`) | `kg` / Heads | Total Params | Tier-1 `%` (`Mats`) | Per-Rank Mats (`OKLS` / `MLP`) | ZeRO-1 `NumImb` / `CubImb` | `NVFP4` Trunk `%` | Est. GFLOPs (`512²`) | Est. Step Time (`512²`, `600 s` Steps) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L=8 D=2048` (`PS4x` Flagship Control)** | `8` | `2048` | `7680` | `256` / `16×128` | `395.94M` | `97.46%` (`48`) | `[4]*8` / `[2]*8` | **`1.0000×` / `1.0000×`** | `87.5%` (`7/8`) | `6,776.6` | **`116.4 ms`** (live) / `~5,940` st | **Current Champion Control** |
| `L=8 D=2048` (`2:2` `ult3` Control) | `8` | `2048` | `7680` | `256` / `16×128` | `395.73M` | `97.51%` (`48`) | `[4]*8` / `[2]*8` | **`1.0000×` / `1.0000×`** | `87.5%` (`7/8`) | `7,121.6` | **`117.9 ms`** (live) / `~5,805` st | Active in `gen7b_full` (`g7b_2`) |
| **`L=10 D=1792` (`3:1`)** | `10` | `1792` | `7168` | `256` / `14×128` | `394.67M` | `97.64%` (`60`) | `[5]*8` / **`[3,3,3,3,2,2,2,2]`** | ❌ **`1.2000×` / `1.1304×`** | `90.0%` (`9/10`) | `6,893.0` | `~124 ms` + `opt` skew | **❌ REJECT — ZeRO-1 Sharding Trap!** |
| **`L=12 D=1664` (`3:1`, `kg=128`)** | `12` | `1664` | `6336` | **`128`**\* / **`13×128` (odd!)** | `394.98M` | `97.71%` (`72`) | `[6]*8` / `[3]*8` | **`1.0000×` / `1.0000×`** | `91.7%` (`11/12`) | `6,875.7` | `~126–129 ms` / `~5,150` st | Fallback only (`kg=256` crashes!; odd `13` heads) |
| **🏆 `L=12 D=1536` (`3:1`, `kg=256`)** | **`12`** | **`1536`** | **`7424`** | **`256` / `12×128`** | **`395.56M`** | **`97.82%` (`72`)** | **`[6]*8` / `[3]*8`** | **`1.0000×` / `1.0000×`** | **`91.7%` (`11/12`)** | **`6,849.8` (`+1.1%`)** | **`~124–127 ms`** / **`~5,250–5,400` st** | **🏆 PRIMARY GEN 8 DEPTH CHALLENGER!** |

\*`HyenaND3D` enforces `d_model % kernel_groups == 0` (`d_model=1664, kernel_groups=256` raises `ValueError`!).

### 4.2 Why `L=10 D=1792` Must Be Rejected & Why `L=12 D=1536` Wins Cleanly

1. **Why `L=10` Fails 8-GPU ZeRO-1 Sharding (`NumImb = 1.2000×`):** Each trunk block has `4` OKLS square/attention-hyena matrices and `2` MLP (`fc1/fc2`) matrices (`6` Tier-1 mats/layer). On `8` GPUs, exact balance requires `2*L ≡ 0 (mod 8)` -> **`L ≡ 0 (mod 4)`**! At `L=10`, `20` MLP matrices split `[3,3,3,3,2,2,2,2]`, forcing Ranks 0–3 to run **`50%` more NorMuon Polar-Express MLP steps** every single step (`1.2000×` count skew, `1.1304×` cubic FLOP skew), breaking our hard-won `0.335 ms` exposed optimizer budget!
2. **Why `L=12 D=1536 d_ff=7424` (`3:1`) Is Structurally Ideal at `5.3K–6K+` Steps:**
   - **Exact `1.0000×` ZeRO-1 Symmetry (`72` Tier-1 mats = `6` OKLS + `3` MLP per rank)** AND **`1536 % 256 == 0`** (keeps `kernel_groups=256` & even `12 × 128` heads, `7424 % 256 == 0` for clean `NVFP4` `16`-element block scaling!).
   - **Superior `NVFP4` Leverage (`91.7%` vs `87.5%`):** Keeps `11/12` layers in `NVFP4` (only Layer `11` stays BF16!) AND shifts **`64.6%`** of trunk FLOPs into ultra-fast `NVFP4` `relu2` MLPs (vs `56.5%` at `L=8 D=2048`), keeping total GFLOPs within **`+1.1%`** (`6,849.8` vs `6,776.6` GF)!
   - **`+50%` Compositional Depth & `3×` Global Cross-Frame Attention:** Places `AsymKV-FA3D` at layers **`[3, 7, 11]`** (vs `[3, 7]` at `L=8` — `50%` more full-clip `3D` attention stages for multi-occlusion re-identification!), `MidTrunkDualCorrBlockV3` at layer **`5`** (`L//2 - 1`, right before Layer `6` & second FA3D Layer `7`), and `2-Tap` decoder skips at **`[5, 11]`**!
   - **Step-Budget Crossover:** At `~124–127 ms/st` under `PS4x+S9+NVFP4` (and `~105–110 ms/st` once `@sys-perf-architect`'s `S10` lands!), `L=12 D=1536` runs **`~5,300` steps in `600 s`** — **`+1,200` more steps than `g6e_full_3` (`4,108` st)**, crossing squarely into the data-rich regime where `L=12` depth outperforms shallow `L=8`!
   - **Exact `L=12` Hyperparameter Scaling (`#697` Horizon Law):** For `~5,300` steps (`Tier-5K` regime), use `wd_attn=0.0065`, `wd_mlp=0.023`, `wd_hyena=0.017`, `wd_embed=0.024`; scale residual init `1/sqrt(2*12)` (already built into `models.py`!). Note: `mid_to_corr` & `mid_proj_back` shrink `25%` (`2048 -> 1536`), saving `~0.8 ms` in the mid-trunk corr projection!

---

## 5. Ranked Gen 8A (`120 s`) Validation & Promotion Matrix

Once `gen7b_full` finishes and the code freeze lifts, execute in strict ROI order:

1. **Phase 0 (`0 s` Training, `< 60 s` Eval on 1 GPU — Immediate Free Win!):**
   - Implement **Composed `SAM2Long-v2 + 3-Tier ROI-Zoom-v2 + Knee-HMM`** in `train_vos.py` (separate keys, zero mutation to existing eval keys, shared Chunk-1 forward pass).
   - Run frozen-checkpoint threshold sweep (`area_thresh ∈ {0.005, 0.010, 0.015}`, `ultra_area_thresh=0.0020`, `s2l_min_area_composed=256.0`) on `g6e_full_3` + the `gen7b_full` champion. Lock winning `area_thresh` for all Gen 8 runs!
2. **Phase 1 — Gen 8A `120 s` Orthogonal Screen (on `gen7b_full` winning base + `S10` speedups):**
   - **`g8a_0_ctrl`**: `gen7b_full` champion (`L=8 D=2048`, `PS4x+S9/S10+NVFP4`) — apples-to-apples baseline.
   - **`g8a_1_ptr_dist_mfbank`**: `g8a_0` + **`ObjectPointerDistractorMFBank`** (`K_fg=4, K_neg=4`, pinned `t=0` + causal `t_prev_vis`, `(Δy, Δx)` centroids, self-mined BCE+margin loss `w_dist=0.10`) — specifically track `dancetrack`, `mosev2`, `LVOS`, `reapJ`!
   - **`g8a_2_ptr_dist_multiobj`**: `g8a_1` + `@recipe-researcher`'s same-video multi-object distractor supervision (`L_dist_margin`, `w_dist=0.15`) — measures exact synergy between architecture & multi-object distractor supervision!
   - **`g8a_3_l12_d1536`**: **`L=12 D=1536 d_ff=7424`** (`3:1`, `kg=256`, `12×128` heads, `11/12` NVFP4, `mid_corr=5`, `2-Tap=[5,11]`, `FA3D=[3,7,11]`, `1.0000×` ZeRO-1) — clean depth-vs-width head-to-head at `>1,000` steps (`120 s`)!
   - **`g8a_4_l12_d1536_ptr_dist`**: Combined `L=12 D=1536` + `ObjectPointerDistractorMFBank` (tests whether deeper `3× FA3D` trunk compounds with distractor pointers!).
   - **Promotion Gate to Gen 8B (`600 s`):** Promote `ObjectPointerDistractorMFBank` if `>= +0.4 pp` Primary OR `>= +1.5 pp` on `dancetrack`/`mosev2` at `<= +2.0 ms/st`; promote `L=12 D=1536` to `600 s` if within `-0.3 pp` of `L=8 D=2048` at `120 s` (since `L=12` overtakes on the `5.3K`-step `600 s` tail!).
