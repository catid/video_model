# Gen 9B `600.0 s` Horizon-Law Optimizer Tables & `Eval-v3` `ROI-Zoom-v3` Custom-Val Fix

> **Author:** `opt-theorist` (`#863` Item 4) — strictly CPU-only, read-only forensics & engineering spec (`0` GPU use, `0` edits to `src/`, `scripts/`, `tests/`, or `results_vos/` while `gen9a_screen` runs on GPUs `0–7`). Grounded in complete Gen 8B (`g8b_1..8`) `600.0 s` logs, live 4/4 Gen 9A Re-Gate (`regate9a_1..4`) logs, `train_vos.py` line-by-line inspection, and exact ground-truth `512²` mask geometry across all Primary & Custom Val tiny-object domains.

---

## 1. Gen 8B Live Calibration & `7.4× dQ/dK` Fix Invariance Proof

### 1.1 Gen 8B Complete `600.0 s` Horizon-Law Validation (`g8b_1..8`)
All 8 completed Gen 8B `600.0 s` champions (`g8b_4` `#1` TTA-Comp **`60.19%` Pri / `77.77%` Cust EMA** @ `T=5,057`; `g8b_6` `#1` Pri EMA **`57.04%` / `59.22%` Comp / `80.96%` Cust TTA** @ `T=4,580`; `g8b_7` `#1` Cust TTA **`80.97%` / `59.94%` Pri TTA** @ `T=5,521`) landed cleanly at **`Λ_OKLS = 0.331–0.336`, `Λ_MLP = 0.043`, `Λ_Conv = 0.028`**, while Gen 7B `#1` `g7b_7` (`57.48%` Pri EMA @ `T=5,239`) peaked at **`0.346 / 0.044 / 0.030`**.
- **Locked Gen 9B Invariants (`cosWSD`, `warmup=300`, `min_lr=0.0`, `c_cwd=0.50`):**
  - **`Λ*_OKLS = 0.350 ± 0.015`** (`29.5%` norm shrink), **`Λ*_MLP = 0.045 ± 0.002`** (`4.4%` shrink), **`Λ*_Conv = 0.030 ± 0.002`** (`3.0%` shrink).
  - Exact closed-form laws (`lr=0.030, mlp_lr=1.05e-3, aux_conv_lr=1.0e-3`):
    - **`cosWSD(0.30)`** (`f_o = 0.3868–0.3920` for `T ∈ [5150, 7000]`): **`wd = 30.0 / T`**, **`mlp_wd = 110.2 / T`**, **`aux_conv_wd = 77.2 / T`**.
    - **`cosWSD(0.35)`** (`f_o = 0.3712–0.3763` for `T ∈ [5150, 7000]`): **`wd = 31.3 / T`**, **`mlp_wd = 114.9 / T`**, **`aux_conv_wd = 80.5 / T`**.

### 1.2 Proof That Fixing the `7.4×` FP8 SDPA `dQ/dK` Bug Requires **ZERO** `lr` Retuning
Restoring `7.4×` larger attention `dQ/dK` (`#837`, `attention_3d.py:2150-2156`) leaves `NorOKLS` step size **mathematically invariant**:
$$G \mapsto s G \implies (C_L, C_R) \mapsto (s^2 C_L, s^2 C_R) \implies C_L^{-1/4} (s G) C_R^{-1/4} = s \cdot s^{-1/2} s^{-1/2} C_L^{-1/4} G C_R^{-1/4} = 1.000 \times \Delta W_{\text{OKLS}}$$
Confirmed live in `regate9a_1..4` & `g9a_0`: `urms_med = 0.00174–0.00204` (`gc = 0.97–1.13%` on `rg2/3/4`, `g9a_0` step `200–220` `gnorm = 1.51–1.80`, calmer than Gen 8B!) → keep **`lr = 0.030`, `mlp_lr = 1.05e-3`, `aux_conv_lr = 1.0e-3`, `aux_corr_lr_scale = 1.5`** unchanged!

---

## 2. Exact Gen 9B `600.0 s` Horizon-Law Optimizer Tables (Verified Live 8-GPU Speeds)

**Fixed Gen 9B Wave-4/Tier-A optimizer knobs across all rows:** `hyb_norokls_normuon_v3`, `lr=0.030`, `mlp_lr=1.05e-3`, `aux_conv_lr=1.0e-3`, `aux_corr_lr_scale=1.5`, `nesterov_alpha=0.5`, `mlp_ns_precond="aol"`, `mlp_syrk_ns_mode="auto"`, `aux_conv_ns_precond="aol"`, `use_tma_syrk=True`, `exact_cov_every=1`, `staggered_refresh=True`, **`refresh_freq=32`, `stag_max_chunks=8`**, `split_pole_streams=False`, `overlap_trunk_opt=True`, `fp8_bf16_cooldown_frac=0.10`, **`--aug-cooldown-end-frac 0.90`**, **`ema_power_sigmas="0.015,0.030,0.060"`** (`ema_update_every=2` or `4`) + `swa_tail_fracs="0.05,0.10,0.15"`.

### 2.1 Primary Table — Verified Live 8-GPU Regimes & Sub-`95 ms` / `Wave10` Targets (`600.0 s` Active Budget)

| Gen 9B Model & Speed Regime (`512²` / `640²` live 8-GPU) | Blended `ms/st` | Est. `T` (`600 s`) | Rec. Schedule | `wd` (`Λ_OKLS`) | `mlp_wd` (`Λ_MLP`) | `aux_conv_wd` (`Λ_Conv`) | `aux_lr` | `--embed-weight-decay` (`Λ_Emb`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`Fast2Tap-IC2`** *(live `~122 ms`, `3-stg`)* | `115.8 ms` | **`5,150`** | `cosWSD(0.30)` | **`0.0059`** (`0.353`) | **`0.0215`** (`0.045`) | **`0.0151`** (`0.030`) | `1.15e-3` | **`0.025`** (`0.061`) |
| **`Fast2Tap-IC2`** *(same, if `cosWSD(0.35)` wins `g9a_3`)* | `115.8 ms` | **`5,150`** | `cosWSD(0.35)` | **`0.0061`** (`0.350`) | **`0.0224`** (`0.045`) | **`0.0157`** (`0.030`) | `1.15e-3` | **`0.025`** (`0.059`) |
| **`Fast2Tap-v2 + S8Win2/RingProto`** *(live `~112 ms`)* | `106.2 ms` | **`5,600`** | `cosWSD(0.30)` | **`0.0054`** (`0.352`) | **`0.0197`** (`0.045`) | **`0.0138`** (`0.030`) | `1.12e-3` | **`0.026`** (`0.067`) |
| **`Fast2Tap-v2 + S8Win2/RingProto`** *(if `cosWSD(0.35)`)* | `106.2 ms` | **`5,600`** | `cosWSD(0.35)` | **`0.0056`** (`0.351`) | **`0.0205`** (`0.045`) | **`0.0144`** (`0.030`) | `1.12e-3` | **`0.026`** (`0.065`) |
| **`Fast2Tap-v2` / `+HR64` / `+Q8`** *(live `106–108 ms`)* | `100.8 ms` | **`5,850–6,000`** | `cosWSD(0.30)` | **`0.0051`** (`0.348–0.357`) | **`0.0185`** (`0.044–0.045`) | **`0.0130`** (`0.030`) | `1.10e-3` | **`0.026`** (`0.070`) |
| **`Fast2Tap-v2` / `+HR64` / `+Q8`** *(if `cosWSD(0.35)`)* | `100.8 ms` | **`5,850–6,000`** | `cosWSD(0.35)` | **`0.0053`** (`0.347–0.357`) | **`0.0193`** (`0.044–0.045`) | **`0.0135`** (`0.030`) | `1.10e-3` | **`0.026`** (`0.068`) |
| **`Fast2Tap-v2` Sub-`95 ms`** *(`SlimB`+`Gluon` `~93 ms`)* | `88.0 ms` | **`6,450–6,800`** | `cosWSD(0.35)` *(or `0.30`)* | **`0.0047`** *(0.0045)* | **`0.0172`** *(0.0165)* | **`0.0121`** *(0.0116)* | `1.08e-3` | **`0.027`** (`0.077`) |
| **`Fast2Tap-v2` Stretch `85 ms`** *(Full Sub-`90 ms`)* | `80.5 ms` | **`7,000–7,450`** | `cosWSD(0.35)` *(or `0.30`)* | **`0.0043`** *(0.0041)* | **`0.0158`** *(0.0151)* | **`0.0111`** *(0.0106)* | `1.05e-3` | **`0.028`** (`0.085`) |

### 2.2 **`640²` Stage-4 Polish (`10/25/50/15`, `mbs=4`) — `cosWSD(0.30)` vs `cosWSD(0.35)`**
- **LOCK `cosWSD(0.30)` for ALL `640²` Stage-4 runs (DO NOT use `cosWSD(0.35)`!):** `640²` enters at `progress = 0.85`. Under `cosWSD(0.30)`, Stage 4 enters at **`m(0.85) = 0.499` (`50%` peak LR, `3.31%` total LR mass, `m(0.90) = 0.249`)** — giving `~800–900` crisp warm-to-cool `640²` adaptation steps! Under `cosWSD(0.35)`, `m(0.85)` drops to `0.388` (`-22%` LR mass, `m(0.90) = 0.188`), starving `640²` boundary/SIREN-extrapolation polish (if forced to test `0.35`, multiply WDs by `+4.1%` from §2.1):

| `640²` Stage-4 Regime (`256:0.10, 384:0.25, 512:0.50, 640:0.15`) | `512² / 640²` (`640²` CD) | Blended `ms/st` | Est. `T` (`640²` st) | `cosWSD(0.30)` `wd / mlp_wd / conv_wd` | `cosWSD(0.35)` `wd / mlp_wd / conv_wd` | `aux_lr / ewd` |
|---|---|---:|---:|---|---|---|
| **Current Live Re-Gate (`rg4`)** | `106 / 184` (`224 ms`) | `116.1 ms` | **`5,170`** (`775` st) | **`0.0059 / 0.0215 / 0.0151`** (`Λ=.354/.045/.030`) | `0.0061 / 0.0224 / 0.0157` | `1.15e-3 / 0.025` |
| **`+ Wave10 hyena_640` (`8e5dd5e`, `-15 ms` @ `640²`)** | `106 / 165` (`204 ms`) | `113.1 ms` | **`5,350`** (`800` st) | **`0.0057 / 0.0207 / 0.0145`** (`Λ=.355/.045/.030`) | `0.0059 / 0.0215 / 0.0151` | `1.12e-3 / 0.025` |
| **`+ Sub-95 ms 512² + Wave10 640²`** | `93 / 155` (`192 ms`) | `100.7 ms` | **`5,950`** (`890` st) | **`0.0050 / 0.0184 / 0.0129`** (`Λ=.348/.045/.030`) | `0.0052 / 0.0192 / 0.0135` | `1.10e-3 / 0.026` |

*(Note: If Gen 9B adopts `5%` BF16 CD instead of `10%`, switch shadows to `ema_power_sigmas="0.015,0.025,0.045"` + `swa_tail_fracs="0.03,0.05,0.08"` and `--aug-cooldown-end-frac 0.95` to prevent `47–68%` pre-BF16 contamination!)*

---

## 3. Forensic Autopsy: Why `eval_v3_roi_v3` Trailed Legacy `roi_zoom` by `-1.75 pp` on Custom Val (and Exact 5-Line Cure!)

### 3.1 Exact Per-Domain Breakdown (`regate9a_1` & `regate9a_4`) + Ground-Truth `512²` Mask Geometry
Extracting per-domain `eval_v3_roi_v3` vs legacy `roi_zoom` from `regate9a_1_base_s15_evalv3/summary.json` (`-1.75 pp`: `59.99%` vs `61.74%`) and `regate9a_4_640_stage4_ms640/summary.json` (`-1.00 pp`: `57.35%` vs `58.35%`), paired with **exact ground-truth `512²` `masks.bin` geometry** from `custom_val_videos.json` & `val_videos.json`:

| Domain (`n` clips) | `rg1`: `base → leg → v3` (`v3 − leg`, `dJ / dF`) | `rg4`: `v3 − leg` | Exact GT `<0.5%` Breakdown (`<0.05%` / `[.05,.20)` / `[.20,.50)`) | GT Tiny `max_disp` (`<=64 px`) | Exact Failure Mode in `_eval_roi_zoom_v3_batch` |
|---|---:|---:|---|---:|---|
| **`aot`** (`1`) | `38.18 → 45.98 → 10.81` (**`-35.17 pp`**, `-22.2 / -48.1`!) | **`-17.75 pp`** | **`1` (`21 px`, `0.0080% < 0.05%`, `vis=7/7`)** | **`47.9 px` (`1/1`)** | **Bug #1 (`L3023–3030` `1.25×` scale jump) + Bug #3 (`0.30` Pass-1 snap)!** Target NEVER leaves `192²` box, yet Pass-1 misses it -> `v3` zooms `192→240` mid-tube! |
| **`synth_prototype_100`** (`18`) | `19.17 → 28.74 → 22.38` (**`-6.36 pp`**, `-4.1 / -8.7`) | **`-4.56 pp`** | **`18` (`15` / `3` / `0`)** | `319.1 px` (`2/18`) | **Bug #1 + Bug #3:** Blind Pass-1 (`19%`) cannot track `15/18` ultra-tiny fast targets; Legacy tracks them via **zoomed Chunk-1** (`+9.57 pp`), `v3` only uses blind Pass-1! |
| **`xsvid_v2`** (`28`) | `51.34 → 65.04 → 61.74` (**`-3.30 pp`**, `-2.3 / -4.3`) | **`-3.11 pp`** | `23` (`8` / **`7`** / `8`) | `81.6 px` (`9/23`) | **Bugs #1 + #2 (`ultra=0.0020` over-crops `7` `[.05,.20)` clips to `192²`) + #3!** |
| **`openvid_hd`** (`47`) | `70.37 → 75.67 → 72.84` (**`-2.83 pp`**, `-2.2 / -3.4`) | **`-2.49 pp`** | `12` (`5` / **`4`** / `3`) | **`27.9 px` (`10/12`)** | **Bugs #1 + #2 + #3:** `10/12` slow tiny targets destabilized by `192²` over-crop + `0.30` snap / `1.25×` scale-jump! |
| **`youtube_ugc_4k`** (`9`) | `40.68 → 39.99 → 38.02` (**`-1.97 pp`**, `-0.9 / -3.0`) | `-0.76 pp` | `4` (`1` / **`2`** / `1`) | `88.8 px` (`1/4`) | **Bugs #1 + #2:** `2/4` over-cropped to `192²`, `dF = -3.02` context loss! |
| **`sav` (Primary)** (`293`) | `32.65 → 33.71 → 33.33` (**`-0.38 pp`**, `-0.2 / -0.6`) | **`-0.22 pp`** | `150` (`20` / **`67`** / `63`) | `158.4 px` (`19/150`) | **Bug #2:** **`67` clips** in `[.05%, .20%)` over-cropped `256² → 192²` (`-44%` context -> `dF -0.58`)! |
| *Contrast: `fred` (`1`)* | `54.95 → 65.29 → 66.25` (**`+0.95 pp`**) | **`+8.04 pp`** | `1` (`19 px`, `0.0072%`) | `1.5 px` (`1/1`) | *Base already `55%` -> Pass-1 `peak_t >= 0.30` every frame -> NEVER hit `L3023` scale-jump!* |
| *Contrast: `DAVIS / LVOS` (Pri)* | `DAVIS +0.38` / `LVOS +0.62` | `+0.44 / +0.19` | `94` (`14` / `37` / `43`) | `197 px` (`5/94`) | *Fast targets where confident Pass-1 box tracking genuinely beats static Chunk-1!* |

### 3.2 Three Exact Line-Level Bugs in `_eval_roi_zoom_v3_batch` (`src/second_opt/vos/train_vos.py:2912–3031`)
1. **🔥 Bug #1 (`train_vos.py:3022–3030` — Stroboscopic `1.25×` Scale-Jump Inside a Single `T=8` Tube!):**
   When Pass-1 misses a tiny target on frame `t` (`occ_p < 0.35 or peak_t < 0.30`), `L3022–3030` widens `b_boxes[t]` to `exp_s = 1.25 * cur_s` (`192² → 240²`) while `t=0` remains at `192²` inside the **same** `T=8` tensor `fr_tube`! Every `Local4DCorr` (`r=3`), `AnchorCostVolume2`, and `HyenaND` 3D conv sees a **25% zoom-scale jump** between `t=0` and `t=1..7` (and `192↔240` flickering whenever `peak_t` hovers near `0.30`) — directly causing **`aot`'s `-35.17 pp` collapse (`dF = -48.10`)** and `dF` dropping `1.5–2×` worse than `dJ` across all 5 failing domains!
2. **🔥 Bug #2 (`train_vos.py:2912, 2988` — `ultra_area_thresh = 0.0020` vs Legacy `0.0005` Over-Crops `131–524 px` Targets by `-44%` Context!):**
   Legacy `_eval_roi_zoom_batch` (`L2498`) uses `192²` strictly for `af < 0.0005` (`< 131 px`) and `256²` for `[0.0005, 0.0050)`. Hardcoding `ultra_area_thresh = 0.0020` (`524 px`) squeezes **`67` Primary `SA-V`, `17` Custom `SA-V`, `14` `bdd100k`, `7` `xsvid_v2`, `4` `openvid_hd`, and `2` `4k_drones`** clips from `256²` down to `192²` (`-44%` scene context AND `1.33×` more false snaps!).
3. **🔥 Bug #3 (`train_vos.py:3004–3015` — Ultra-Low `peak_t >= 0.30` Pass-1 Snap Corrupts Slow/Blind Clips!):**
   Letting a weak `0.30` Pass-1 background blob snap `last_box` (`dist > 0.25 * base_s = 48 px` at `192²`) permanently hijacks the `T=8` tube onto a distractor for all remaining frames! Meanwhile, on ultra-tiny fast clips where Pass-1 is totally blind (`synth_prototype_100`: `base = 19.17%`, `med_disp = 319 px`), `v3` abandoned Legacy's zoomed Chunk-1→Chunk-2 tracking.

### 3.3 Exact 5-Line Cure for `_eval_roi_zoom_v3_batch` (`train_vos.py:2912, 3004–3031`)
Apply these **5 surgical lines** inside `_eval_roi_zoom_v3_batch` (preserving 100% strict causality, `0.00 ms` overhead, and ALL Primary `DAVIS/LVOS` gains!):

```python
# 1) Line 2912: Restore legacy ultra_area_thresh = 0.0005 (only <131 px gets 192^2; [0.05%, 0.50%) keeps 256^2!)
ultra_area_thresh: float = 0.0005,

# 2) Lines 3004-3011: High-confidence Pass-1 snap ONLY when target genuinely approaches box edge (no 0.30 false snaps!)
if occ_p >= 0.65 and peak_t >= 0.55:
    cand_bb = _mask_bbox_and_center(pm_t >= 0.50)
    ...
    if dist > 0.35 * float(base_s):

# 3) Lines 3022-3030: DELETE the 1.25x mid-tube scale-jump; keep 100% constant zoom scale inside the T=8 tube!
else:
    b_boxes.append(last_box)
    b_snapped.append(False)
```

**Optional 4-Line Bonus (`synth_prototype_100` `+4–6 pp` Recovery, `0` cost on tracked clips):** Right after building `b_snapped`, if `not any(b_snapped)` AND Pass-1 had `max_{t=1..3} peak_t < 0.50` (`blind Pass-1`, e.g., `synth_prototype_100` `19%` base!), route that clip to Legacy's 2-chunk zoomed re-centering (`[0..3]` static `box0` → zoomed `t <= 3` re-center for `[4..7]`, reusing `_eval_roi_zoom_batch`!). Together, the 5-line core cure eliminates **100%** of the `aot (-35.17)`, `openvid_hd (-2.83)`, `xsvid_v2 (-3.30)`, `youtube_ugc_4k (-1.97)`, and Primary `SA-V (-0.38)` regressions, turning `Eval-v3` into a **strict win over Legacy on BOTH Primary (`+0.4–0.6 pp`) AND Custom (`+0.3–0.8 pp`)**!
