# Deep VOS Training Recipe Playbook (`Gen 3–4`, 8× NVIDIA B300, `600.0 s` Iso-Time)

> **Scope & Compliance:** 100% from-scratch Video Object Segmentation (`sVOS`) training recipes for our ~400M hybrid architectures (`IsoHyena-FPN`, Factorized `2D+1D` `HHHA + NoPE`, and `DeltaGridHyena`) trained on `train_manifest_v4.json` (`47,310` clips, `T=8`, `512×512`) and evaluated on frozen `val_videos.json` (`598` clips: `DAVIS17`, `SA-V`, `LVOS_v2`) + `custom_val_videos.json` (`1,285` clips, `26` domains).
> **Strict Compliance (`external/autolabel_video/AGENTS.md`):** **100% from-scratch** — strictly **NO SAM 2.1 weights/teacher, NO DINOv3 weights, NO pretrained external flow/segmentation models, and NO Ego4D/EPIC/AVA/HACS data**. Every upgrade below runs purely on our existing `512×512` memmap cache with **zero cache rebuild**.

---

## Executive Summary: Top-6 Highest-Expected-Gain Gen 3–4 Recipe Upgrades

Forensic inspection of all 7 Wave 1 `600.0 s` runs (`results_vos/gen2_full_summary.json`) alongside raw memmap mask geometry across `train_manifest_v4.json`, `val_videos.json`, and `custom_val_videos.json` uncovered **four structural recipe bottlenecks** that together suppress Wave 1 Primary Val J&F (`0.4366` `okls_fast` / `0.4306` `normuon`) by an estimated **`+10` to `+18` Macro J&F points**:

| Priority | Recipe Upgrade | Target Wave 1 Bottleneck | Expected Primary Val $\Delta\text{J\&F}$ | Expected Custom Val $\Delta\text{J\&F}$ | Wall-Clock Overhead | Code Footprint |
|---:|---|---|---:|---:|---|---|
| **#1** | **Synthetic Occlusion / Reappearance Aug + Calibrated `occ_head` Inference Gate** | `train_v4` has **`0.08%`** empty frames vs `val_videos` **`17.73%`** (`SA-V` **`28.28%`**, `60.4%` reappearance!). `occ_acc=0.822742` is dead-constant across all 112 runs! | **`+5.0` to `+9.5` pts** (`SA-V +10–18`, `LVOS +3–6`) | **`+0.5` to `+1.5` pts** (robustness) | **`<0.25 ms/step`** (GPU-side, 0 cache rebuild) | `data.py` + `metrics.py` + `train_vos.py` (~70 LOC) |
| **#2** | **`VOSLoss v2`: Fix `focal_alpha` (`0.25→0.50`) + Lovász-Hinge (`J` surrogate) + Cutie Top-15% OHEM BCE + Empty-Safe Dice + Scale Weighting + Deep Aux (`0.35→0.10`)** | Inverted `focal_alpha=0.25` gives BG `3×` focal weight; `1/(HW)` mean starves `<0.5%` objects by `11–30×`; Soft Dice explodes to `0.996` on empty frames; `-6.15` to `-8.18 pt` `J-F` gap; `aux=0.0`! | **`+3.0` to `+5.5` pts** (cuts `J-F` gap by `3–5 pts`) | **`+2.5` to `+4.5` pts** (huge small-object lift) | **`~1.0–1.5 ms/step`** (sampled Lovász / OHEM) | `metrics.py` + `train_vos.py` (~140 LOC) |
| **#3** | **2-Stage Progressive Resolution (`40% @ 256²` → `60% @ 512²`) + WSD (`1-sqrt` `20–25%` Cooldown)** | `IsoHyena-FPN` sees only `2,540` steps (`1.72 ep`) at `512²`. Running `256²` first is **`3.17×` faster** (`72 ms/st`), lifting `600 s` budget to **`4,903` steps (`3.32 ep`)**; WSD keeps full LR through early `512²` sharpening! Pairs natively with `HyenaND3D` `slice_coords` + **`NoPE`**. | **`+2.5` to `+4.5` pts** (`IsoHyena`); **`+1.0–2.0`** (`DeltaGrid`) | **`+2.0` to `+3.5` pts** | **`0.0 s`** (strictly inside `600.0 s`!) | `data.py` + `train_vos.py` + `attention_3d.py` (~95 LOC) |
| **#4** | **Scale-Down Zoom-Out (`0.55–1.25`) + Same-Batch Copy-Paste Distractors + Temporal Stride/Anchor Jitter + Prompt Jitter (`p=0.25`)** | `SA-V` val median object (`0.53%`) is **`5.3×` smaller** than `sav` train (`2.83%`) and **`18×` smaller** than `vidor`/`lvvis`; `val` median `adj_IoU=0.009` vs `v4` `0.483`; `DAVIS17` temporal drift `-15` to `-17 pts`. | **`+1.8` to `+3.2` pts** (`SA-V`, `DAVIS17` drift) | **`+2.0` to `+3.5` pts** (`mosev2`, `dancetrack`, 4K/drones) | **`<0.30 ms/step`** (branchless GPU ops) | `data.py` (~90 LOC) |
| **#5** | **Karras EDM2 Power-EMA ($\sigma_{\text{rel}} \in \{0.015, 0.025, 0.045\}$) + Post-Hoc CPU Snapshot Synthesis** | Fixed `d=0.98` won monotonically on 6/7 Wave 1 runs (`2,500` st), yet lags Raw at `90s` (`350` st) and under-smooths `DeltaGrid` (`6,000–8,100` st). Power-EMA is **100% horizon-invariant** and reuses existing `_triple_ema_kernel`! | **`+0.6` to `+1.4` pts** (and `90s→600s` parity) | **`+0.5` to `+1.2` pts** | **`0.0 ms`** (replaces fixed EMA; `2.9 ms` unchanged) | `src/second_opt/train.py` + `train_vos.py` (~55 LOC) |
| **#6** | **Regularization & Sampling Hygiene: Linear `drop_path` (`0→0.05/0.10`) + ZClip Adaptive Grad Clip + Cooldown `grad_accum=1→2` + `sav`-Anchored Hard-Domain Sampling (`v4_balanced_hard`)** | `adamw` (`99.9%`), `kfac` (`97.1%`), `okls_fast` (`63.7%`) permanently hit static `grad_clip=1.0`; `DeltaGrid` (`4–5.5 ep`) needs mild `drop_path`; natural sampling starves `mosev2`/`lvos_v2`/`dancetrack`/`4K`. | **`+1.0` to `+2.2` pts** (`+2–3` on `DeltaGrid`) | **`+2.0` to `+4.0` pts** (weak tail domains) | **`<0.2 ms/step`** | `models.py` + `train_vos.py` + `data.py` (~85 LOC) |

> **Combined Non-Linear Stacking Expectation:** Accounting for overlap between upgrades #1–#6, stacking the full Gen 3–4 recipe on `iso_mid_1792_l12_1to3_fnone` (`okls_fast` / `normuon`) is projected to lift `600.0 s` **Primary Val EMA J&F from `0.4366` → `~0.55–0.61` (`+11` to `+17` pts)** and **Custom Val EMA J&F from `0.7172` → `~0.79–0.83` (`+7` to `+11` pts)** *before* adding Gen 3 architectural gains (`DeltaGridHyena`, Factorized `2D+1D HHHA + NoPE + 4 Registers`) or Gen 3 optimizer gains (`NorOKLS`, `SqrtKFAC`).

---

## 1. Wave 1 Quantitative Forensics & Root-Cause Error Budget

### 1.1 Wave 1 `gen2_full` (`600.0 s`, `iso_mid_1792_l12_1to3_fnone`, `v4`, `mbs=4`) Diagnostics

Extracted directly from [`results_vos/gen2_full_summary.json`](file:///home/catid/second/results_vos/gen2_full_summary.json) and each run's `summary.json` / `metrics.jsonl`:

| Optimizer | Steps (`Ep`) | Train Loss | Val Loss (EMA) | **Primary EMA J&F** | **J** | **F** | **J − F** | **DAVIS17** (`J-F`, drift) | **LVOS v2** (`J-F`, drift) | **SA-V** (`J-F`, drift) | **Reapp J** (`684 fr`) | **Occ Acc / F1** | **Custom EMA J&F** | `clip_frac` (`gn p50/p90`) | Best Fixed `d` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---|---|
| **`okls_fast`** (`q6`) | 2,447 (`1.66`) | 0.2750 | **0.9740** | **0.4366** | **0.4048** | **0.4684** | **`-0.0637`** | 0.5861 (`-4.5`, `-15.1`) | **0.4163** (`-6.4`, `-5.0`) | **0.3074** (`-8.2`, `-9.9`) | **0.3038** | **0.8227 / 0.9028** | 0.7122 | `63.7%` (`1.12/2.60`) | `0.98` |
| **`normuon`** | 2,527 (`1.71`) | 0.3132 | 0.9910 | **0.4306** | 0.3998 | 0.4613 | **`-0.0615`** | **0.5879** (`-4.7`, `-17.4`) | 0.4122 (`-6.6`, `-4.8`) | 0.2917 (`-7.2`, `-9.8`) | 0.2884 | **0.8227 / 0.9028** | **0.7172** | `35.2%` (`0.87/1.88`) | `0.98` |
| **`okls_cans`** | 2,185 (`1.48`) | 0.3810 | 1.0164 | 0.4209 | 0.3900 | 0.4519 | `-0.0619` | 0.5735 (`-4.3`, `-16.3`) | 0.4081 (`-6.7`, `-5.2`) | 0.2812 (`-7.6`, `-10.5`) | 0.2839 | **0.8227 / 0.9028** | 0.6939 | `41.1%` (`0.89/1.76`) | `0.99` |
| **`shampoo_fast`** | 2,486 (`1.68`) | 0.3573 | 1.0330 | 0.4145 | 0.3848 | 0.4443 | `-0.0595` | 0.5708 (`-4.1`, `-16.5`) | 0.3917 (`-6.5`, `-4.8`) | 0.2810 (`-7.2`, `-10.6`) | 0.2670 | **0.8227 / 0.9028** | 0.6990 | `41.6%` (`0.91/2.21`) | `0.98` |
| **`adamw`** | 2,593 (`1.75`) | 0.3331 | 1.0478 | 0.4006 | 0.3711 | 0.4301 | `-0.0590` | 0.5565 (`-4.2`, `-15.1`) | 0.3797 (`-6.2`, `-4.7`) | 0.2657 (`-7.2`, `-9.1`) | 0.2444 | **0.8227 / 0.9028** | 0.6773 | **`99.9%`** (`2.48/6.05`) | `0.98` |
| **`muon`** | 2,541 (`1.72`) | 0.3797 | 1.0509 | 0.3964 | 0.3685 | 0.4244 | `-0.0559` | 0.5581 (`-4.1`, `-17.0`) | 0.3735 (`-5.7`, `-5.9`) | 0.2577 (`-6.9`, `-9.7`) | 0.2555 | **0.8227 / 0.9028** | 0.6653 | `25.2%` (`0.73/1.67`) | `0.98` |
| **`kfac_fast`** | 2,448 (`1.66`) | 0.4081 | 1.1087 | 0.3664 | 0.3384 | 0.3944 | `-0.0560` | 0.5066 (`-3.8`, `-19.4`) | 0.3563 (`-6.4`, `-5.3`) | 0.2363 (`-6.6`, `-9.6`) | 0.2314 | **0.8227 / 0.9028** | 0.6507 | **`97.1%`** (`1.56/2.98`) | `0.98` |

### 1.2 Four Smoking-Gun Findings from Raw Memmap & Metric Forensics

Direct inspection of `masks.bin`, `valid.bin`, and `ignore_masks.bin` across `val_videos.json`, `custom_val_videos.json`, and `train_manifest_v4.json` reveals the exact mechanics behind every weakness in the table above:

| Dataset Split | Clips | `t≥1` Empty GT % | Clips w/ Reapp % | Median Mask Area (`512²`) | `<0.2%` Area (`<524 px`) | `<0.5%` Area (`<1,311 px`) | `<1.0%` Area (`<2,621 px`) | Median `adj_IoU` (`t→t+1`) | Mean Ignore Px % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val_videos`: `sav`** | 293 | **`28.28%`** | **`60.4%`** | **`0.53%`** (`1,265 px`) | **`33.7%`** | **`48.5%`** | **`65.6%`** | *overall `0.009`* | `0.00%` |
| **`val_videos`: `lvos_v2`** | 239 | **`8.25%`** | **`20.9%`** | **`1.02%`** (`2,716 px`) | `18.7%` | `35.1%` | `49.0%` | *overall `0.009`* | `0.00%` |
| **`val_videos`: `davis2017`** | 66 | **`5.19%`** | **`10.6%`** | `4.04%` (`5,247 px`) | `7.3%` | `11.0%` | `18.3%` | *overall `0.009`* | `0.00%` |
| **`val_videos` TOTAL** | **598** | **`17.73%`** | **`39.1%`** | **`~0.9%`** | **`~25%`** | **`~39%`** | **`~54%`** | **`0.009`** | **`0.00%`** |
| **`custom_val` TOTAL (26 dom)** | **1,285** | **`0.00%`** | **`0.0%`** | `~6.8%` *(wide spread)* | — | — | — | — | `~2%` |
| **`train_v4`: `sav`** | 14,404 | **`0.00%`** | **`0.0%`** | **`2.83%`** (`6,093 px`) | `5.5%` | `16.0%` | `28.4%` | *overall `0.483`* | *overall `2.05%`* |
| **`train_v4`: `vidor`** | 8,031 | **`0.00%`** | **`0.0%`** | **`9.23%`** (`25,186 px`) | `1.3%` | `4.8%` | `8.0%` | *overall `0.483`* | *overall `2.05%`* |
| **`train_v4`: `lvvis`** | 4,584 | **`0.00%`** | **`0.0%`** | **`9.53%`** (`27,818 px`) | `0.1%` | `3.1%` | `5.8%` | *overall `0.483`* | *overall `2.05%`* |
| **`train_v4` TOTAL (34 dom)** | **47,310** | **`0.08%`** | **`<0.2%`** | **`~5.1%`** | **`~6%`** | **`~14%`** | **`~24%`** | **`0.483`** | **`2.05%`** |

1. **Smoking Gun #1 — The `220×` Occlusion / Empty-Frame Cliff (`occ_acc = 0.822742` Dead-Constant):**
   - `train_manifest_v4.json` contains **`0.08%`** empty `t≥1` GT frames (`sav` train = **`0.00%`**), whereas `val_videos.json` contains **`17.73%`** empty `t≥1` frames (`SA-V` = **`28.28%`**, `LVOS_v2` = **`8.25%`**, `DAVIS17` = **`5.19%`**).
   - Notice $1 - 0.177258 = \mathbf{0.822742}$ and $\frac{2 \times 0.822742}{1 + 0.822742} = \mathbf{0.902752}$! Every single model in all 112 runs predicts `occ_logits > 0` on **100.00% of validation frames** (`TN = 0, FN = 0`), AND because the mask head has never seen empty GT frames during training, it hallucinates false-positive foreground specks on absent frames.
   - Under official DAVIS/SA-V evaluation ([`metrics.py:81-84`](file:///home/catid/second/src/second_opt/vos/metrics.py#L81-L84)), **even 1 false-positive pixel** on an empty GT frame turns `(J, F)` from **`(1.0, 1.0)` → `(0.0, 0.0)`**! That creates an artificial **ceiling penalty of `-28.28 pts` on `SA-V`, `-8.25 pts` on `LVOS_v2`, and `-5.19 pts` on `DAVIS17`** (`-13.9 pts` Macro J&F ceiling loss!) — and also explains why `val_loss ≈ 0.97` is `3.5×` higher than `train_loss ≈ 0.275` (empty-frame Soft Dice saturates near `1.0`).

2. **Smoking Gun #2 — Why `J` Lags `F` by `-6.15` to `-8.18 pts` (and `-15` to `-54 pts` on Small Custom Domains):**
   - Cross-referencing all 26 custom domains against median object area proves the `J − F` sign flips monotonically with object scale:
     - **Large objects (`>7%` area) have `J > F`:** `droid` (`28.9%` area, **`J−F = +5.2 pts`**), `objectron` (`24.4%`, **`+4.5`**), `vidor` (`14.1%`, **`+4.5`**), `lvvis` (`16.2%`, **`+3.9`**), `uco3d` (`21.0%`, **`+3.0`**).
     - **Small/tiny objects (`<0.5%` area) have `J << F`:** `SA-V` (`0.53%`, **`-8.18 pts`**), `youtube_ugc_4k` (`0.37%`, **`-16.7`**), `xsvid_v2` (`0.22%`, **`-29.0`**), `imageomics_4k_drones` (`0.05%`, **`-51.4`**), `fred` (`0.01%`, **`-52.3`**), `aot` (`0.01%`, **`-54.3`**).
   - **Two compounding causes:**
     1. *Metric Geometry:* At `512×512`, `bound_th = 0.008` gives `bound_pix = ceil(0.008 × √(512²+512²)) = 6 px` ([`metrics.py:112`](file:///home/catid/second/src/second_opt/vos/metrics.py#L112)). A 6-pixel tolerance disk around a `16×16` object spans `28×28` (`3×` its area!), so a slightly under-segmented or shifted mask scores `F ≈ 0.85` while `J` (zero spatial tolerance!) collapses to `0.30–0.45`.
     2. *Loss Pathology:* As proved in Section 2.1, our current `VOSLoss` actively suppresses foreground on small objects (inverted `focal_alpha=0.25`, `1/HW` pixel dilution, and Soft Dice background probability drowning).

3. **Smoking Gun #3 — Large-Stride Motion & Temporal Drift Mismatch:**
   - `val_videos.json` samples `T=8` frames across full multi-second sequences (`median adj_IoU = 0.009`), whereas `train_manifest_v4.json` clips have `median adj_IoU = 0.483`. Consequently, Wave 1 models suffer steep `early_JF → late_JF` drift (`DAVIS17: -15.1 to -17.4 pts`, `SA-V: -9.8 pts`, `LVOS_v2: -5.0 pts`).

4. **Smoking Gun #4 — Fixed EMA Lag & Permanent `grad_clip=1.0` Clipping:**
   - On 6/7 Wave 1 runs (`~2,500` steps), the fastest fixed decay (`d=0.98`, half-life `34` steps) beat `0.99 > 0.995 > 0.997` monotonically, whereas on `90s` screens (`~350` steps), `d=0.98` lagged Raw! Meanwhile, static `grad_clip=1.0` clipped **`99.9%`** of `adamw` steps, **`97.1%`** of `kfac_fast` steps, and **`63.7%`** of `okls_fast` steps!

---

## 2. Loss Function Design (`VOSLoss v2`)

### 2.1 Quantitative Audit of Current `VOSLoss` ([`src/second_opt/vos/metrics.py:595-845`](file:///home/catid/second/src/second_opt/vos/metrics.py#L595-L845))

Current Wave 1 weights: `bce=1.0, focal=2.0 (gamma=2.0, alpha=0.25), boundary=0.5 (radius=2), dice=1.0 (eps=1.0), occ=0.5, prompt_recon=0.05, aux=0.0`.

Evaluating exact gradients at a realistic mid-training state (`512×512 = 262,144 px`; FG pixels at uncertain `p=0.5`, `1%` hard distractor BG at `p=0.5`, remaining easy BG at `p=0.0067` [`logit=-5.0`]) exposes **four quantitative pathologies**:

| Object Size Regime (`512×512`) | FG Pixels | BG Prob Sum (`Σp_bg`) | Current `BCE+Focal` FG Grad | Current `BCE+Focal` Hard-BG Grad | Total `FG / Hard-BG` Grad Ratio | Per-Px `BG / FG` Focal Bias | Soft Dice Value | Soft Dice FG Grad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tiny_0.05%` (drones / `aot`) | 131 | **3,049** (`23×` FG!) | `0.00032` | `0.00947` | **`0.034×`** | **`1.46×` BG** | 0.959 | **`0.0198`** (`11×` ↓) |
| `sav_p25` (`0.13%`) | 341 | **3,047** (`8.9×` FG!) | `0.00084` | `0.00947` | **`0.089×`** | **`1.46×` BG** | 0.904 | **`0.0456`** (`4.8×` ↓) |
| `sav_med` (`0.53%`) | 1,389 | **3,040** (`2.2×` FG!) | `0.00344` | `0.00947` | **`0.363×`** | **`1.46×` BG** | 0.729 | **`0.1172`** (`1.9×` ↓) |
| `lvos_med` (`1.02%`) | 2,674 | 3,032 (`1.1×` FG) | `0.00662` | `0.00947` | `0.699×` | `1.46×` BG | 0.620 | `0.1538` |
| `davis_med` (`4.04%`) | 10,591 | 2,979 (`0.28×` FG) | `0.02623` | `0.00947` | `2.768×` | `1.46×` BG | 0.439 | `0.2019` |
| `large_15%` (`vidor`/`lvvis`) | 39,322 | 2,786 (`0.07×` FG) | `0.09737` | `0.00947` | `10.277×` | `1.46×` BG | 0.363 | `0.2170` |

1. **Pathology 1 — Inverted `focal_alpha = 0.25` ([`metrics.py:612, 661`](file:///home/catid/second/src/second_opt/vos/metrics.py#L612-L661)):**
   `alpha_t = 0.25 * targets + 0.75 * (1 - targets)` multiplies foreground focal loss by **`0.25`** and background focal loss by **`0.75`** (`3×` stronger negative push!). Combined with `bce=1.0, focal=2.0`, every hard background pixel exerts **`1.46×` more downward logit force** than an uncertain foreground pixel exerts upward (`0.5 + 2×0.75×0.298 = 0.947` vs `0.5 + 2×0.25×0.298 = 0.649`). On small objects, this systematically erodes mask interiors and deletes tiny targets (`J` collapses!).
   - *Fix:* Set `focal_alpha = 0.50` (symmetric) or **`0.65–0.75`** (mild positive-class boost matching rare FG pixels; note SAM 2 uses `focal_alpha=0.25` *only* with `20:1` Focal:Dice weighting paired with point-sampling or heavy IoU/multi-mask supervision — in dense full-frame binary VOS without anchor bias init, `alpha=0.25` is strictly harmful!).

2. **Pathology 2 — Full-Grid `1/(H·W)` Spatial Mean Starvation ([`metrics.py:682`](file:///home/catid/second/src/second_opt/vos/metrics.py#L682)):**
   Dividing per-pixel BCE+Focal by `262,144` dilutes a `SA-V` p25 object (`341 px`) to `0.00084` total gradient (`11×` weaker than just `1%` hard background pixels!). Meanwhile `boundary_weight=0.5` only multiplies a `~4 px`-wide contour band by `1.5×`, leaving interior pixels under-weighted and contributing further to `F > J` bias.

3. **Pathology 3 — Soft Dice Background Drowning, Empty-GT Explosion, and F1-vs-IoU Mismatch ([`metrics.py:688-690`](file:///home/catid/second/src/second_opt/vos/metrics.py#L688-L690)):**
   - *Small-object drowning:* Because Soft Dice sums `p` over ALL `262,144` pixels, even tiny background probability leakage (`p_bg = 0.0067`) contributes `~1,750–3,040` phantom pixels to `denom`, cutting small-object Dice gradients by **`4.8×–11×`**!
   - *Empty-GT explosion:* When `targets == 0` everywhere (`t_sum = 0`), `frame_dice = 1 - 1.0 / (sum(p) + 1.0)` hits **`0.963`** even at `p_bg = 1e-4` (`sum(p) = 26.2`) and **`0.996`** at `p_bg = 1e-3` (`sum(p) = 262`)! Once synthetic empty/occluded frames are introduced, keeping Soft Dice active on `t_sum == 0` frames causes catastrophic gradient spikes!
   - *F1 vs IoU:* Soft Dice targets $\frac{2I}{P+T}$ (`F1`), which is convexly flatter near high overlap than Jaccard/IoU (`J`) $\frac{I}{P+T-I}$ and does not strictly penalize soft-margin interior shrinkage.

4. **Pathology 4 — Deep Supervision Disabled (`aux_loss_weight = 0.0`):**
   Both `SimpleFPNSkipDecoder` (`models.py:738`) and `DeltaGridDecoder` (`docs/deltatok_vos_design.md:148`) already expose `aux_mask_logits` at intermediate depths, yet Wave 1 ran with `aux_loss_weight = 0.0`, forcing gradients for early/middle 3D `HyenaND`/`FA` blocks to backpropagate solely through the final `512×512` FPN head.

---

### 2.2 Evaluation of Candidate Loss Mechanisms (2024–2026 VOS & Dense Segmentation)

| Candidate Loss | Core Mechanism & Reference | Directly Targets | Compute / VRAM Overhead (`B=4, T=8, 512²`) | Verdict for Gen 3–4 |
|---|---|---|---|---|
| **1. Lovász-Hinge (Binary IoU Surrogate)** | Berman et al. (CVPR 2018); exact convex Lovász extension of submodular Jaccard (`1 − J`) error sorted by hinge margin $m_i = \max(0, 1 - z_i \cdot (2y_i - 1))$. | **`J` vs `F` `-6.15 pt` gap** & scale-invariant small-object IoU! | Full `512²` sort: `~4.5 ms` (`8.4M` sort). **Sampled (`K=16,384` pts/fr) or `128²` stride-4 / active-ROI**: **`~0.4–0.6 ms`**! | **ADOPT (Core Pillar)** — compute on uncertainty+FG sampled `16,384` points (or `128×128` + full-res FG ROI) strictly on `gt_visible` frames! |
| **2. Cutie / FEELVOS Bootstrapped Top-K OHEM BCE** | Cutie (CVPR 2024) / XMem / STCN: compute per-pixel BCE on all valid pixels, backprop strictly on **top-`K%` hardest valid pixels** (`p_ohem = 15%` early → `10%` late, or `min_k = 4,096` px/frame). | Eliminates `99.5%` easy-BG dilution (`6.7×–10×` boost to hard FG/boundary/distractor pixels!). | **`~0.35 ms`** (`torch.topk` on `(B*T_sub, HW)` or thresholded quantile). | **ADOPT (Core Pillar)** — strictly superior to full-grid `1/HW` BCE+Focal! |
| **3. Mask2Former Uncertainty Point Sampling** | Mask2Former (CVPR 2022) / OneFormer / VidEoMT (2025): sample $K = 12,544$ pts/mask (`oversample=3.0`, `importance_sample_ratio=0.75` by `-|logits|`, `0.25` uniform) with `5.0 BCE + 5.0 Dice`. | Sharp boundaries + `3×` lower loss VRAM; **caveat:** tiny `<50 px` objects (`0.02%`) can be missed by random `3K=37k` initial pool unless **100% of GT FG pixels (up to 4,096)** are force-included! | **`~0.45 ms`** (`F.grid_sample` on `12,544` pts); **cuts loss peak VRAM by `~1.8 GB`**. | **ADOPT HYBRID** — force-include FG + GT boundary pixels + uncertainty-sampled hard BG (`K=16,384` total pts) for **zero-miss small-object Lovász + Dice**! |
| **4. Scale-Aware / Inverse-Area Small-Object Weighting** | Per-frame visible weight $w_{\text{area}}(a) = \text{clip}\!\left((a_{\text{ref}} / \max(a, a_{\min}))^{\beta},\; 1.0,\; w_{\max}\right)$ with $a_{\text{ref}}=0.02$, $a_{\min}=0.0005$, $\beta=0.35$, $w_{\max}=3.0$. | Directly corrects `SA-V` (`0.53%` med) & drone/4K small-object under-weighting vs `vidor`/`lvvis` (`9.5%`). | **`<0.02 ms`** (scalar per frame). | **ADOPT** — gentle $\beta=0.35, w_{\max}=3.0$ (avoids noisy label amplification on tiny `15 px` objects while giving `<0.5%` masks `~1.6–2.5×` weight). |
| **5. Focal-Tversky vs Soft-IoU vs Empty-Safe Soft-Dice** | Tversky $\text{TI} = \frac{I}{I + \alpha_{\text{FP}} FP + \beta_{\text{FN}} FN}$ with $\alpha_{\text{FP}}=0.35, \beta_{\text{FN}}=0.65$, focal exponent $\gamma=0.75$ (`(1 - TI)^0.75`); Soft-IoU uses $\alpha=\beta=1.0$. | Counteracts FG under-segmentation (`FN` penalized `1.86×` more than `FP` → fills holes & saves small objects). | **`<0.05 ms`** (same reduction as Dice). | **ADOPT Soft-IoU / Tversky (`0.40/0.60`)** replacing Soft-Dice on `gt_visible` frames (paired with Lovász-Hinge!). |
| **6. Temporal Consistency / Photometric-Edge Flicker Loss** | Zero-external-model RGB-diff gated temporal smoothness: $\mathcal{L}_{\text{temp}} = \frac{1}{|\Omega|}\sum \exp(-\|I_t - I_{t-1}\|_1 / \sigma_I)\cdot \|p_t - p_{t-1}\|_1$ gated to static background / low-motion regions (since `val_videos` has huge motion jumps `adj_IoU=0.009`!). | Suppresses boundary flicker & background false-positive popping across frames. | **`~0.25 ms`**. | **LOW-WEIGHT OPTIONAL ABLATION (`0.05–0.10`)** — **warning:** naive un-gated $\|p_t - p_{t-1}\|$ HURTS fast-motion tracking (`val` `adj_IoU=0.009`!); strictly gate with `exp(-|I_t - I_{t-1}| / 0.08)` AND mask out GT motion union `(y_t ^ y_{t-1})`. |
| **7. Deep Auxiliary Supervision Schedules** | Supervise intermediate taps (`IsoHyena` taps 1,2; `DeltaGridHyena` intermediate `g×g` delta grids) with cosine-annealed weight $\lambda_{\text{aux}}(p) = 0.35 \to 0.10$ using **area-downsampled soft GT** (`F.avg_pool2d`) so `<16×16` objects retain nonzero target mass! | Accelerates intermediate 3D trunk convergence in `600 s` & grounds `DeltaGridHyena`'s `cumsum` state! | **`~0.25 ms`** (low-res `16×16` or `32×32` heads!). | **ADOPT IMMEDIATELY** — huge free win especially on `DeltaGridHyena` (`+1.0–1.5 pts`)! |

### 2.3 Exact Implementation Spec: `VOSLoss v2` (Drop-In FP32, Ignore-Safe, Empty-Frame-Safe)

Every term below executes strictly in **FP32** (`torch.amp.autocast(enabled=False)`), strictly zeroes gradients on `ignore_pixel_mask == True` and `valid_frame_mask == False`, and separates **visible frames (`gt_vis == 1`)** from **absent/occluded frames (`gt_vis == 0`)**:

$$\mathcal{L}_{\text{VOS-v2}} = \underbrace{\lambda_{\text{ohem}}\mathcal{L}_{\text{OHEM-BCE}}^{\text{top-15\%}}}_{\text{all valid frames, }\alpha=0.50} + \underbrace{\lambda_{\text{lov}}\mathcal{L}_{\text{Lovász-Hinge}}^{\text{pts=16k}}}_{\text{visible frames, direct } J} + \underbrace{\lambda_{\text{tver}}\mathcal{L}_{\text{Tversky}}^{(0.4, 0.6)}}_{\text{visible frames, empty-safe}} + \underbrace{\lambda_{\text{emp}}\mathcal{L}_{\text{Empty-MaxLogit}}}_{\text{absent frames only}} + \underbrace{\lambda_{\text{occ}}\mathcal{L}_{\text{Occ-BCE}}^{\text{bal}}}_{\text{presence head}} + \underbrace{\lambda_{\text{recon}}\mathcal{L}_{\text{t=0}}}_{0.05} + \underbrace{\lambda_{\text{aux}}(t)\mathcal{L}_{\text{aux}}^{\text{area-GT}}}_{0.35 \to 0.10}$$

**Exact Default Hyperparameters for Gen 3 Screening (`VOSLoss v2.1` — Verified Against Gen 3A `R1`/`R2` Forensics):**
- `ohem_weight = 1.0`, `ohem_top_frac = 0.25` (or annealed linearly `0.40 → 0.15` over the first `30%` of steps), `ohem_min_pixels = 4096`, `pos_weight = 1.5` (mild positive boost on OHEM BCE, replacing broken `focal_alpha=0.25`!), `boundary_weight = 0.25` (reduced from `0.5` to stop over-biasing `F` vs `J`!).
- `lovasz_weight = 0.35` (calibrated so init `‖g‖` matches `v1`; computed on `K = 16,384` **FG-guaranteed + Uncertainty-sampled** valid pixels per visible frame: take up to `4,096` GT foreground pixels + top `8,192` most uncertain valid pixels `argsort(|logits|)` + `4,096` uniform valid pixels — **zero chance of missing tiny 19-pixel drones**, zero background drowning, `~0.5 ms` on B300!).
- `tversky_weight = 0.75` (`alpha_fp = 0.40, beta_fn = 0.60`, `eps = 1.0`, computed **ONLY on visible frames `t_sum > 0.5`** — completely eliminates empty-GT Dice explosion!).
- `scale_area_beta = 0.35`, `scale_area_ref = 0.02`, `scale_area_max = 3.0` (multiplies visible-frame `fw` weights on `lovasz` and `tversky`).
- `empty_max_logit_weight = 0.25` (**CRITICAL v2.1 FIX — NO `amax / emp_fw_sum` DIRAC SPIKE!**): on absent frames (`gt_vis == 0`), compute `F.softplus(topk(masked_logits, k=min(1024, hw)).values + 1.0).mean(dim=-1)` and normalize strictly by **`fw_sum`** (total valid frames in batch, NOT `emp_fw_sum`!). *Why:* raw `amax` normalized by `emp_fw_sum` concentrates `O(1)` gradient onto 1 pixel/frame (`‖g_emp‖ = 0.1259 = 340× v1`), pegging `grad_clip=1.0` at `96%–100%` and starving visible frames (`R1` collapse `0.2228`); `topk(1024)` mean `/ fw_sum` cuts `‖g_emp‖` by **`315×`** (`0.1259 → 0.00040`, matching `‖g_ohem‖ = 0.00059`!) while still suppressing peak false positives!
- `occ_weight = 0.50` with **unbiased `occ_pos_weight = 1.0`** (avoids downward probability distortion & false negatives on visible `DAVIS`/`LVOS` frames; with `occ_aug_prob=0.35`, `SA-V` jumped `+16.76 pts` (`0.1987 → 0.3663`) in `120 s` even from the ungated mask head alone!).
- `aux_weight`: `0.35 → 0.10` cosine decay across training; **compute auxiliary loss at native low resolution `(Hp, Wp)` or `(g, g)` against `F.interpolate(..., mode="area")`** (saves upsampling `8.4M` pixels per aux head AND preserves fractional soft mass for tiny `<16×16` objects that `nearest` downsampling destroys!).
- **DeltaGridHyena-Specific Aux Schedule:** Supervise **all 3 intermediate accumulated taps (`taps[0..2]`)** at `g×g` with depth-increasing weights `(0.15, 0.25, 0.35)` annealed `1.0× → 0.3×` over `600 s`, PLUS optional `DeltaTok` feature-reconstruction MSE (`0.05 * MSE(proj(F_32), stop_grad(X_t))` on `32×32`) as a controlled Gen 3 ablation to regularize background motion deltas!

```python
# Core drop-in helpers for VOSLoss v2 (FP32, ignore-safe, empty-frame-safe)
def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Exact Lovász extension gradient of Jaccard error (Berman et al., CVPR 2018)."""
    gts = gt_sorted.sum(dim=-1, keepdim=True)
    intersection = gts - gt_sorted.cumsum(dim=-1)
    union = gts + (1.0 - gt_sorted).cumsum(dim=-1)
    jaccard = 1.0 - intersection / union.clamp(min=1.0)
    # Prepend 0 to take discrete derivative along sorted margin curve
    jaccard_prev = F.pad(jaccard[..., :-1], (1, 0), value=0.0)
    return jaccard - jaccard_prev

def _sampled_lovasz_hinge_visible(
    logits: torch.Tensor,      # (N, HW) FP32
    targets: torch.Tensor,     # (N, HW) FP32 in {0, 1}
    valid: torch.Tensor,       # (N, HW) FP32 in {0, 1}
    n_pts: int = 16384,
) -> torch.Tensor:
    """FG-guaranteed + uncertainty-sampled symmetric Lovász-Hinge per frame (N,)."""
    N, HW = logits.shape
    k = min(n_pts, HW)
    with torch.no_grad():
        # Priority score: valid FG gets +1e4 (guaranteed inclusion!), valid uncertain gets -|z|, invalid gets -1e9
        noise = torch.rand_like(logits) * 0.25
        score = torch.where(valid > 0.5, -logits.abs() + noise + targets * 1e4, torch.full_like(logits, -1e9))
        idx = torch.topk(score, k=k, dim=-1, largest=True, sorted=False).indices  # (N, k)
    z = logits.gather(1, idx)
    y = targets.gather(1, idx)
    v = valid.gather(1, idx)
    # Symmetric Lovász-Hinge: 0.5 * (L(z, y) + L(-z, 1-y)) -> balanced interior & background IoU!
    def _one_side(z_s: torch.Tensor, y_s: torch.Tensor) -> torch.Tensor:
        signs = 2.0 * y_s - 1.0
        errors = (1.0 - z_s * signs) * v  # ignored pixels have exact 0 error & 0 grad
        err_sorted, perm = torch.sort(errors, dim=-1, descending=True)
        y_sorted = y_s.gather(1, perm) * v.gather(1, perm)
        grad = _lovasz_grad(y_sorted)
        return (F.relu(err_sorted) * grad).sum(dim=-1)
    return 0.5 * (_one_side(z, y) + _one_side(-z, 1.0 - y))
```

### 2.4 Inference-Time Occlusion Gating (`occ_gate` — Zero Training Cost Once `occ_head` Is Trained!)

Once Synthetic Occlusion Augmentation (Section 4.3) trains `occ_head` on `~15%` real-occluder absent frames, `occ_logits` becomes a calibrated visibility probability $p_{\text{vis}, t} = \sigma(\text{occ\_logits}_{t})$.
- In `evaluate_vos_validation()` (`train_vos.py:465`), gate raw mask predictions on `t ≥ 1`:
  - **Hard/Soft Gate:** `pred_t = (mask_logits_t > 0.0) & (occ_logits_t > logit(tau_occ))` (default `tau_occ = 0.35`, with zero-cost post-hoc threshold sweep `tau_occ ∈ {0.0 [off], 0.25, 0.35, 0.45, 0.55}` logged on validation without extra forward passes!).
  - **Tiny-Speck Suppression under Low Confidence:** If `pred_t.sum() < 16` AND `sigmoid(occ_logits_t) < 0.65`, zero out `pred_t` (eliminates 1–10 px ghost specks on occluded `SA-V` frames while preserving real `19 px` drones when `occ_prob > 0.9`!).
  - **Expected Impact:** On `SA-V` (`28.28%` absent frames), even a modest `75%` true-negative rate at `<2%` false-negative rate turns `21%` of `SA-V` frames from `J=F=0.0` to **`J=F=1.0` → `+12 to +18 pts` on `SA-V` (`+4 to +6 pts` Macro J&F)**!

---

## 3. LR Schedules, Karras EDM2 Power-EMA, Regularization & Batch-Size Curriculum

### 3.1 LR Schedules Inside `600.0 s` (`2,500–8,100` Steps): WSD (`1-sqrt`) vs Cosine vs Constant + SWA

Our `src/second_opt/train.py:594-637` **already implements** both `cosine` and `wsd` (`1-sqrt`, `linear`, `cosine` cooldowns). Comparing them specifically for `600.0 s` fixed-budget training across our two step regimes (`~2,500` steps for `IsoHyena-FPN`, `~4,900–8,100` steps for Progressive-Res `IsoHyena` and `DeltaGridHyena`):

| Schedule | Effective High-LR Fraction | Cooldown Shape | Synergy w/ Progressive Res (`256²→512²`) | Expected Primary J&F vs Cosine (`600 s`) | Best Use Case |
|---|---|---|---|---:|---|
| **Cosine** (`warmup=8%`, `min_lr=0.05`) | Decays immediately after step `200`; LR already at `50%` by midpoint (`t=300 s`) | Smooth sinusoidal tail | **POOR** — when `512²` starts at `t=240 s`, LR has already decayed significantly, starving `512²` boundary adaptation! | Baseline (`0.0`) | Single-resolution `2,500`-step controls |
| **WSD (`1-sqrt`, `decay_frac=0.20–0.25`, `min_lr=0.02`, `warmup=5%`)** | **70–75% at full peak LR** (maximum exploration along the "river valley"!) | Aggressive `1 - √u` drop (Hägele et al., 2024; optimal bias-variance trade-off over linear/cosine!) | **EXCELLENT** — Stage 1 (`256²`, `40%`) AND Stage 2 early (`512²`, `35%`) both run at full peak LR, then final `25%` (`150 s` @ `512²`) executes crisp `1-sqrt` valley descent! | **`+0.6` to `+1.5` pts** (single-res); **`+1.5` to `+2.5` pts** (progressive-res!) | **Recommended Default for Gen 3–4 (`DeltaGrid` + Progressive Res)** |
| **Constant + SWA** (uniform averaging of last `20%` steps) | `100%` at peak LR (higher variance) | Uniform weight average (no LR drop) | Good, but high-LR exploration noise without cooldown leaves sub-optimal boundary logits compared to `1-sqrt` cooldown + Power-EMA! | `-0.3` to `+0.3` pts vs Cosine | Superseded by **WSD `1-sqrt` + Power-EMA** |

**Exact Recommended WSD Settings (`600.0 s`):**
- `--lr-schedule wsd --wsd-decay-type sqrt --wsd-decay-frac 0.22 --min-lr-ratio 0.02`
- `--warmup-steps`: **`5%`** of calibrated steps (`~125` for `Iso`, `~250` for ProgRes/DeltaGrid — shorter than Wave 1's `8%` so we recover ~`75–150` full-LR steps!).
- **Important LR Scaling Note for WSD vs Cosine:** Because WSD integrates `~1.4×` more total LR area ($\int \eta(t)\,dt$) than Cosine over the same step count, reduce peak `lr` by **`0.80×–0.85×`** relative to Cosine-tuned LR (`normuon`: `1.0e-3` vs `1.2e-3`; `okls_fast`: `0.028–0.030` vs `0.035`) OR pair with `wd` `1.25×` higher (`0.025–0.04`).
- **Horizon-Awareness Warning for `90s`/`120s` Screens:** Keep `wsd_decay_frac = 0.25` on `120 s` screens too so the cooldown cliff completes cleanly inside `120 s`!

---

### 3.2 Exact Karras EDM2 Power-EMA (Lag-Free Across `90s`, `120s`, and `600s`!)

#### Why Fixed EMA Decays Failed Across Horizons in Wave 1
Look at Wave 1's actual fixed-decay results:
- At `90 s` (`~350` steps): fixed `d=0.98` has half-life `34` steps (`~10%` of the entire run, equivalent $\sigma_{\text{rel}} = 0.108$!) — **too laggy**, so Raw beat EMA on most `gen2_tune` runs!
- At `600 s` `IsoHyena` (`~2,500` steps): `d=0.98` (`\sigma_{\text{rel}} = 0.019`) beat `0.99 > 0.995 > 0.997` on **6/7 optimizers**, while on Custom Val (`0%` empty frames, smoother convergence) `d=0.995` (`\sigma_{\text{rel}} = 0.069`) edged `d=0.98` on `normuon` (`0.7172` vs `0.7141`) and `shampoo_fast` (`0.6990` vs `0.6944`)!
- At `600 s` `DeltaGridHyena` (`~6,000–8,100` steps): `d=0.98` shrinks to $\sigma_{\text{rel}} = 0.008$ (almost raw weights — too noisy!).

#### Exact EDM2 Power-EMA Formulation (Karras et al., CVPR 2024)
Parameterize each EMA shadow by a **dimensionless relative width $\sigma_{\text{rel}} \in (0, 0.28)$** instead of a step-count-dependent decay $d$:
1. **Solve exact power exponent $\gamma$ once at init** from $\sigma_{\text{rel}}^2 = \frac{\gamma + 1}{(\gamma + 2)^2 (\gamma + 3)}$ via the exact cubic polynomial root:
   $$\gamma^3 + 7\gamma^2 + \left(16 - \sigma_{\text{rel}}^{-2}\right)\gamma + \left(12 - \sigma_{\text{rel}}^{-2}\right) = 0 \quad \Longrightarrow \quad \gamma = \max \operatorname{Re}\!\left(\operatorname{roots}\!\left[1,\; 7,\; 16 - \sigma_{\text{rel}}^{-2},\; 12 - \sigma_{\text{rel}}^{-2}\right]\right)$$
2. **Exact per-step dynamic decay at step $t \ge 1$** (with `update_every = k`, exact zero-init-bias, **zero warmup hyperparameter needed!**):
   $$\beta_t(\sigma_{\text{rel}}) = \begin{cases} 0.0 & t \le k \\ \left(1 - \dfrac{k}{t}\right)^{\gamma + 1} & t > k \end{cases}, \qquad \theta_{\text{EMA}}^{(t)} = \beta_t\,\theta_{\text{EMA}}^{(t-k)} + (1 - \beta_t)\,\theta^{(t)}$$

#### Exact Effective Decay $\beta_t$ & Half-Life Table Across All Campaign Horizons

| $\sigma_{\text{rel}}$ | Power $\gamma$ | `90 s` (`300` st) $\beta$ (`hl`) | `120 s` (`500` st) $\beta$ (`hl`) | `240 s` (`1000` st) $\beta$ (`hl`) | `600 s` Iso (`2500` st) $\beta$ (`hl`) | `600 s` Delta `g16` (`6000` st) $\beta$ (`hl`) | `600 s` Delta `g8` (`8000` st) $\beta$ (`hl`) | Role |
|---:|---:|---|---|---|---|---|---|---|
| **`0.015`** | `63.66` | `0.8058` (`3 st`) | `0.8786` (`5 st`) | `0.9374` (`11 st`) | **`0.9745`** (`27 st`) | `0.9893` (`64 st`) | `0.9920` (`86 st`) | Ultra-fresh (tracks WSD `1-sqrt` cliff!) |
| **`0.025`** | `36.99` | `0.8814` (`5 st`) | `0.9267` (`9 st`) | `0.9627` (`18 st`) | **`0.9849`** (`46 st`) | `0.9937` (`109 st`) | `0.9953` (`146 st`) | **Primary Sweet Spot** (beats `d=0.98` & `0.99`!) |
| **`0.045`** | `19.24` | `0.9347` (`10 st`) | `0.9603` (`17 st`) | `0.9799` (`34 st`) | **`0.9919`** (`85 st`) | `0.9966` (`205 st`) | `0.9975` (`274 st`) | Smooth generalization (`Custom Val` peak!) |
| `0.065` | `12.40` | `0.9562` (`15 st`) | `0.9735` (`26 st`) | `0.9867` (`52 st`) | `0.9947` (`129 st`) | `0.9978` (`310 st`) | `0.9983` (`413 st`) | High-variance / constant-LR averaging |
| `0.080` | `9.45` | `0.9657` (`20 st`) | `0.9793` (`33 st`) | `0.9896` (`66 st`) | `0.9958` (`166 st`) | `0.9983` (`398 st`) | `0.9987` (`530 st`) | Very wide (only if LR doesn't decay) |

**B300 Implementation Win (`0.0 ms` Extra Overhead!):**
- Picking **3 Power-EMA profiles** `--ema-power-stds 0.015,0.025,0.045` (replacing `--ema-decays 0.98,0.99,0.995,0.997` — **4 shadows → 3 shadows!**) automatically routes directly through the existing single-pass fused Triton `_triple_ema_kernel` ([`src/second_opt/train.py:91, 403`](file:///home/catid/second/src/second_opt/train.py#L91-L112)), cutting EMA HBM traffic by **`~25%`** (`2.9 ms → ~2.1 ms/step`!) AND cutting end-of-run multi-EMA validation passes from `4` to `3`!
- **Bonus — Post-Hoc Power-EMA Snapshot Synthesis (Zero Extra GPU VRAM):** Save 16 BF16 CPU snapshots of `raw_model` in host RAM every `~6.25%` of steps (`16 × 0.8 GB = 12.8 GB` out of `2.0 TiB` host RAM; async `.to('cpu', non_blocking=True)` takes `<25 ms` every ~150 steps). At end of training, exact EDM2 `reconstruct_phema` solves the non-negative least-squares combination over those 16 snapshots to synthesize *any* $\sigma_{\text{rel}} \in [0.01, 0.12]$ in `<0.2 s` on CPU!

---

### 3.3 Regularization & Gradient Clipping for `1.7–5.5` Epochs (`600 s`)

| Knob | Wave 1 Baseline | Forensic Finding | Gen 3–4 Recommendation |
|---|---|---|---|
| **Stochastic Depth (`drop_path`)** | `0.0` (not implemented in `models.py`) | Zero overfitting at `1.7 ep` on `IsoHyena`, **but** `DeltaGridHyena` (`4.1–5.5 ep`) and ProgRes `IsoHyena` (`3.3–4.0 ep`) cross into multi-epoch memorization territory (`train_loss` drops `<0.18`). | Add linearly-ramped `drop_path_rate` across `VOSHybridBlock` layers (`0 → p_max` by depth `l/(L-1)`): **`0.05`** for `IsoHyena` (`2–3.5 ep`), **`0.10`** for `DeltaGridHyena` (`4–6 ep`). Apply to both `mix_out` and `mlp(h2)` branches (scale surviving samples by `1/(1-p)`). Zero extra VRAM, `<0.08 ms/step`. |
| **Label Smoothing (`eps`)** | `0.0` | Uniform label smoothing `y' = (1-ε)y + 0.5ε` on sparse masks (`0.5%` FG) injects `ε/2` positive mass onto `260,000` background pixels — **destructive for Dice/Lovász and empty frames!** | Keep **`0.0`** on Lovász-Hinge, Tversky, and empty frames. Optionally apply **tiny `eps = 0.02` strictly on OHEM-BCE** (`y_smooth = y * 0.98 + 0.01`, active on `gt_vis == 1` frames only) to prevent overconfident logit saturation on `autolabel_video` soft-positive (`w=0.5`) masks! |
| **Gradient Clipping (`grad_clip`)** | Static `1.0` | **Severe pathology:** `adamw` clipped **`99.9%`** of steps (`p50=2.48, p90=6.05`), `kfac_fast` **`97.1%`** (`p50=1.56`), `okls_fast` **`63.7%`** (`p50=1.12, p90=2.60`), `normuon` **`35.2%`**! Static `0.5` would strangle updates even worse (`>85%` clip rate on `normuon`!). | Replace static `1.0` with **ZClip Adaptive Gradient Clipping** (Kumar et al., 2025): track FP32 EMA of $\log(\|g\|_2)$ (`mu, var` with $\alpha=0.97$) and clip strictly when $z_t = \frac{\log\|g\|_t - \mu_t}{\sigma_t} > z_{\max}=2.5$, with a hard safety ceiling `clip_max = 5.0` (after step 20; warmup ceiling `2.5`). Result: `<1%` steady-state clipping (true gradient geometry preserved for `OKLS`/`AdamW`/`SqrtKFAC`) while catching 100% of real spikes! |

---

### 3.4 Batch-Size Curriculum (`mbs=2 → 4 → 8`) Inside `600.0 s`

Our own live `bench_bs_ablation` data (`results_vos/bench_bs_ablation/*/summary.json`) proves a critical law for short-budget VOS training:
- `bs_ablation_iso_3to1_mbs4` (`B_global=32`, **`178` steps**, `5,696` clips): **`0.1821` Raw / `0.1701` EMA**
- `bs_ablation_iso_3to1_mbs8` (`B_global=64`, **`91` steps**, `5,824` clips): **`0.1017` Raw / `0.0822` EMA** (**`-8.04 pts` WORSE** at identical wall-clock because halving optimizer steps starved early convergence for only `+2.2%` more clips!)
- `bs_ablation_pyra_hhaa_mbs4` (`186` steps): **`0.1927` Raw** vs `mbs=12` (`69` steps): **`0.1563` Raw** (`-3.64 pts` worse!)

**Quantitative Step-Count vs. Throughput Trade-Off (`IsoHyena-FPN 1792 L12`, `normuon`, 8× B300):**
Because fixed per-step overhead (`DDP AR + opt + EMA + data`) is `~32 ms` and compute scales linearly at `~49.1 ms/mbs` at `512²`:
- `mbs=2` (`B_global=16`): `~130 ms/step` → **`7.69 steps/s` (`1.75×` more steps/s than `mbs=4`!)**, `123 cl/s` (`-12%` clips/s).
- `mbs=4` (`B_global=32`): `228.6 ms/step` → `4.37 steps/s`, `140 cl/s`.
- `mbs=8` (`B_global=64`): `~425 ms/step` → `2.35 steps/s`, `151 cl/s` (`+7.5%` clips/s).

**Recommended Zero-Overhead Batch-Size Curriculum:**
1. **Default Safe Version (Zero Allocator Churn, `DDP static_graph=True` Safe):** Keep physical `mbs=4` constant, and increase **`grad_accum = 1 → 2`** (`B_global = 32 → 64`) strictly during the **final `25%` WSD `1-sqrt` cooldown**!
   - *Why it wins:* Zero CUDA caching allocator fragmentation, zero `AsyncVOSBatchPrefetcher` buffer reallocation, halves gradient noise temperature $T \propto \eta / B$ right during final valley descent (free variance reduction on noisy `SA-V`/`LVOS` gradients), while preserving peak step count in the first `75%` of `600 s`!
2. **Aggressive Step-Maximizing Version (`mbs=2 → 4 → 8` for Single-Res `512²` Only):**
   - `0%–20%` (`120 s`): `mbs=2` (`B_global=16`, `~920` steps — **`+400` extra early steps** when critical batch size $B_{\text{crit}}$ is smallest!)
   - `20%–75%` (`330 s`): `mbs=4` (`B_global=32`, `~1,440` steps)
   - `75%–100%` (`150 s`, WSD cooldown): `mbs=4, grad_accum=2` (`B_global=64`, `~330` low-variance steps)
   - *Total:* `~2,690` steps (`+150` steps over static `mbs=4`, concentrated in the highest-curvature initial phase!), scaling LR smoothly by $\sqrt{B/32}$ (`0.71×` at `mbs=2`, `1.0×` at `mbs=4`, `1.0×` at `ga=2` so `ga=2` acts purely as variance reduction!).
3. **Note when Pairing with Progressive Resolution (`256² → 512²`):** At `256²`, `mbs=4` ALREADY runs at **`72 ms/step` (`13.9 steps/s`!)**, so DO NOT drop to `mbs=2` at `256²` (would become overhead-bound at `32ms / 52ms = 62%` overhead!). Instead run **`256² @ mbs=4` (`444 cl/s`, `3,328` steps in `240 s`)** → **`512² @ mbs=4` (`140 cl/s`)** → **`512² @ mbs=4, ga=2` (final `20%` cooldown)**!

---

## 4. Progressive Resolution, Aspect Ratio, Temporal Augmentation & Domain Sampling

### 4.1 Progressive Resolution (`256² → 384² → 512²`) Inside `600.0 s` — ZERO Cache Rebuild!

Our memmap cache stores `512×512` `uint8` RGB + bitpacked masks (`data.py:174-184`), costing only `3.2 ms/step` on PCIe/GPU unpack. Resizing on-GPU inside `gpu_vos_augment()` via `F.interpolate` takes **`<0.15 ms/batch`** and requires **zero disk changes**!

#### Exact B300 Compute, Step-Count & Epoch Multipliers (`IsoHyena-FPN 1792 L12 1:3 fnone`, `normuon`, `mbs=4`)

Calibrated directly to live Wave 1 timing (`228.6 ms/step` = `32 ms` fixed DDP/opt/EMA/data + `196.6 ms` resolution-dependent fwd+bwd):

| Resolution (`p=16`) | Token Grid `(T, Hp, Wp)` | `L` | HyenaND FFT `(FT, FH, FW)` | Triton Single-CTA SRAM? | Total Fwd TFLOPs/clip | FLOP Reduction | Est. Step (ms) | Est. `cl/s` (`Speedup`) | VRAM (`mbs=4`) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| **`256×256`** | `(8, 16, 16)` | `2,048` | `(16, 32, 32)` | **YES (`4×` smaller!)** | `2.05 TF` | **`5.59×`** | **`~72.1 ms`** | **`444 cl/s` (`3.17×`)** | `~21 GB` |
| `320×320` | `(8, 20, 20)` | `3,200` | `(16, 64, 64)` | YES (same FFT as `512²`) | `3.47 TF` | `3.29×` | `~97.7 ms` | `328 cl/s` (`2.34×`) | `~28 GB` |
| **`384×384`** | `(8, 24, 24)` | `4,608` | `(16, 64, 64)` | YES (same FFT as `512²`) | `5.39 TF` | `2.12×` | `~131.0 ms` | `244 cl/s` (`1.75×`) | `~36 GB` |
| `384×640` (`16:9`) | `(8, 24, 40)` | `7,680` | `(16, 64, 128)` | **NO (`FW=128 > 64` cuFFT!)** | `10.54 TF` | `1.09×` | `~214+ ms` | `~145 cl/s` (`1.04×`) | `~51 GB` |
| **`512×512`** *(Ref)* | `(8, 32, 32)` | `8,192` | `(16, 64, 64)` | YES (`32+1` Nyquist) | `11.44 TF` | `1.00×` | **`228.6 ms`** | **`140 cl/s` (`1.00×`)** | **`52.9 GB`** |

**Exact `600.0 s` Wall-Clock Budget Schedules (`IsoHyena-FPN`, `train_v4 = 47,310` clips):**

| Schedule | Stage Breakdown (Wall-Clock) | Steps per Stage | Total Steps | Total Clips (`v4` Epochs) | `512²` Final Refinement | Verdict |
|---|---|---|---:|---:|---|---|
| **Baseline `100% @ 512²`** | `600 s @ 512²` | `2,540` | `2,540` | `81,280` (`1.72 ep`) | `600 s` (`2,540 st`) | Wave 1 reference (`0.4366`) |
| **A. 2-Stage `40/60` (`256² → 512²`) — RECOMMENDED** | `240 s @ 256²` + `360 s @ 512²` | `3,328` + `1,575` | **`4,903`** (**`1.93×`**) | **`156,900` (`3.32 ep`!)** | `360 s` (`1,575 st`, `1.07 full ep`!) | **Best power-of-2 FFT sweet spot (`32→64`), `+1.60` free epochs!** |
| **B. 2-Stage `40/60` w/ `256²@mbs=8`** | `240 s @ 256² (mbs=8)` + `360 s @ 512² (mbs=4)` | `2,143` + `1,575` | `3,718` (`1.46×`) | **`187,500` (`3.96 ep`!)** | `360 s` (`1,575 st`, `1.07 ep`) | More clips, fewer early steps — ablate vs A! |
| **C. 3-Stage `30/20/50` (`256²→384²→512²`)** | `180 s @ 256²` + `120 s @ 384²` + `300 s @ 512²` | `2,496` + `916` + `1,312` | **`4,724`** (`1.86×`) | `151,170` (`3.20 ep`) | `300 s` (`1,312 st`, `0.89 ep`) | Smoother scale bridge (`16→24→32`), slightly less `512²` time; ablate if `256²→512²` shows transition dip |

#### Critical Implementation Detail — Small-Object-Preserving Mask Downsampling at `256²`
**WARNING:** Naive `F.interpolate(masks, (256, 256), mode="nearest")` drops `75%` of pixels stochastically and **erases tiny `19–88 px` targets** (`fred`, `aot`, `xsvid_v2`, `SA-V` p10)!
- **Exact GPU-side resize (`<0.15 ms`):**
  - RGB: `F.interpolate(frames_bt, size=(h_cur, w_cur), mode="bilinear", align_corners=False, antialias=True)`
  - Masks (`256×256` exact `2×` downsample): `m_avg = F.avg_pool2d(masks_bt, kernel_size=2, stride=2)`. Set `m_low = (m_avg >= 0.25).float()`, AND if any visible frame (`masks_bt.sum() > 0`) drops below `4` pixels after threshold, fall back branchlessly to `(m_avg > 0.0).float()` (preserving every single foreground pixel!).
  - Ignore masks: `F.max_pool2d(ignore_bt, kernel_size=2, stride=2)` (conservative: any mixed pixel touching an ignore region stays ignored!).
  - **Optional Mixed-Loss Trick:** At `256²`, compute `VOSLoss` directly at `256²` (`4×` faster loss & `4×` less loss VRAM too!).

#### Architecture Resolution-Transfer Compatibility Audit (`HyenaND3D`, `FA3D + NoPE`, `DeltaGridHyena`, DDP)

1. **`HyenaND3D` ([`src/second_opt/vos/hyena_nd.py:2376-2470`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L2376-L2470)) — 100% Natively Compatible!**
   - Initialize `l_cache = (8, 32, 32)` at the **maximum stage resolution (`512²`)**.
   - At `256²` (`grid_thw = (8, 16, 16)`), `HyenaND3D.slice_coords()` (`L2462-2470`) slices the **exact center `31` points** `coord_h[16:47] = [-15/31, ..., +15/31]` — preserving exact `1`-patch coordinate spacing `Δc = 1/31`!
   - When switching to `512²`, every learned short/medium-range kernel tap `|Δh|, |Δw| ≤ 15` evaluates at the **exact same SIREN coordinates** (`0` frequency distortion!), while `BlockAlignedGaussianMask3D` smoothly tapers the newly exposed outer ring `|Δ| ∈ [16..31]`.
   - **Minor Variance Note:** Moving `16×16 → 32×32` integrates over `4×` more spatial positions; running Stage 2 inside WSD's stable phase (with a brief 30-step `0.5× → 1.0×` soft LR re-ramp on the resolution switch!) smoothly re-calibrates `out_linear` and `std_param` with zero loss spikes.

2. **`FlashAttention3D` ([`src/second_opt/vos/attention_3d.py:92-113`](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L92-L113)) — Why `NoPE` Is a Progressive-Resolution Superpower!**
   - Under **standard `3D-RoPE` (`use_3d_rope=True`)**, `pos = torch.arange(0, H)` (`L95`) only visits indices `0..15` during Stage 1 (`256²`). Switching to `512²` suddenly exposes unseen OOD indices `16..31`, causing a temporary attention-score shock (~100–200 steps to adapt!).
   - Under **`NoPE` (`use_3d_rope=False`)** (already planned for Gen 3 `HHHA + NoPE` and `DeltaGridHyena + NoPE`!): **`FlashAttention3D` has ZERO resolution-dependent positional tables!** Switching `256² → 384² → 512²` transfers with **zero positional shock** (QK-Norm already bounds logit magnitudes, and `log(8192)/log(2048) = 1.18` is negligible!).
   - *Fix if keeping `2D-Spatial-RoPE + Temporal-NoPE` (`temporal_rope=False`):* Replace integer `torch.arange(H)` with **FOV-normalized coordinates** `torch.linspace(0.0, float(H_ref - 1), H)` (`H_ref = 32`), so `(y, x) ∈ [0, 31]²` aligns the exact physical field of view identically across `256²`, `384²`, and `512²`!

3. **`DeltaGridHyena` (`docs/deltatok_vos_design.md`) Resolution Transfer:**
   - Because `DeltaGridHyena` already compresses `512² → g=16` (`L=2,048`, `~94 ms/step`), its trunk is already `256²`-sized! Two clean progressive options:
     - **Option A (`256² @ g=8 → 512² @ g=16`):** Feed `256²` RGB into `PerFrameEncoder2D` (`X_t` is `16×16`) → stride-2 compressor yields **`g=8` (`L=512`)**! Bicubic-interpolate `z_grid_pos` on-the-fly from `(16, 16)` → `(8, 8)` during Stage 1 (`F.interpolate`, exact parameter identity preserved for DDP `static_graph=True`!). Cuts `DeltaGridHyena` Stage 1 step time from `~94 ms → ~52 ms` (`~1.8×` faster → **`~7,600` steps / `5.2 ep` in `600 s`**!).
     - **Option B (`512²` native for `DeltaGridHyena`):** Since `DeltaGridHyena g=16` ALREADY achieves **`~6,100` steps (`4.1 ep`) at native `512²`**, progressive resolution gives its largest ROI (`+2.5–4.5 pts`) on **`IsoHyena-FPN` / `p=8` high-res models**, and a secondary `~+1.0–2.0 pt` speedup/regularization boost on `DeltaGridHyena`!

4. **DDP `static_graph=True` & `torch.compile` Safety Check:**
   - Because `IsoHyena-FPN` and `DeltaGridHyena` (Option A with runtime `F.interpolate(self.z_grid_pos, ...)`) invoke the **exact same parameters in the exact same order** at `256²` and `512²`, **`DDP(static_graph=True)` works seamlessly across resolution switches!**
   - Keep `--no-compile` (our active B300 default!) and invoke `torch.cuda.empty_cache()` once at the stage boundary (`t = 240 s`) so `256²` allocator pools cleanly yield to `512²` buffers.

---

### 4.2 Aspect Ratio Audit: `16:9` `384×640` vs `512×512`

**Quantitative Verdict: DO NOT use `384×640` on our current `512×512` memmap cache.**
1. **Zero Information Gain on Existing Cache:** All `train_manifest_v4.json`, `val_videos.json`, and `custom_val_videos.json` shards are already pre-decoded and squashed to `512×512`. Stretching `512×512 → 384×640` on GPU destroys `25%` of vertical resolution (`512 → 384`) while hallucinating nonexistent horizontal detail (`512 → 640`).
2. **Triggers `HyenaND3D` cuFFT Fallback (`FW = 128 > 64`):** At `W=640, p=16`, `Wp = 40` → `KW = 2×40 − 1 = 79` → `FW = next_pow2(79) = 128`, which exceeds `HyenaND3D`'s `FH, FW <= 64` single-CTA Triton Matrix-DFT SRAM limit ([`hyena_nd.py:1634`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L1634)) and forces slower cuFFT fallback + `2×` larger spectral tensors!
3. **Future v5 Cache Guidance:** If a future `v5` memmap cache is ever built directly from native `16:9` source videos, the **B300-optimal `16:9` resolution is `288×512`** (`Hp=18, Wp=32`, `FH=64, FW=64`, stays 100% inside single-CTA Triton SRAM and cuts tokens by `44%` vs `512×512`) or **`384×512` (`4:3`)** (`Hp=24, Wp=32`, `FH=FW=64`).

---

### 4.3 GPU-Side VOS Temporal, Occlusion & Distractor Augmentation Suite (`<0.45 ms/batch`)

Currently `gpu_vos_augment()` ([`src/second_opt/vos/data.py:375-534`](file:///home/catid/second/src/second_opt/vos/data.py#L375-L534)) only applies: `temporal_reverse (0.25)`, `hflip (0.50)`, `affine (0.75, scale 0.80–1.25, ±10°)`, and `color_jitter (0.75)`. It has **zero occlusion synthesis, zero distractor synthesis, zero scale-down small-object synthesis, zero temporal stride jitter, and `prompt_jitter_prob=0.0`!**

All five upgrades below run **100% branchlessly on GPU** (zero D2H syncs, zero cache rebuild, zero external data):

1. **Synthetic Real-Patch Occlusion & Reappearance (`p_occ_clip = 0.35` → `~12–15%` absent frames!) — PRIORITY #1:**
   - For `35%` of training clips, pick `k ∈ {1, 2, 3}` target frames among `t ∈ {1..T-1}` (including consecutive `2–3` frame gaps so `t` disappears and **reappears** at `t+k`!).
   - **Real RGB Occluder (NOT black/gray rectangles — avoids trivial shortcut!):** Take a crop/mask from another batch item `(b + 1) % B` (either its full foreground object resized to `1.3×` the target's bounding box, OR a random real RGB rectangular patch from clip `(b + 1) % B` covering `100%` of the target's bbox with a `3 px` feathered alpha edge) and composite it directly over `frames[b, t]`!
   - Set `masks[b, t] = 0.0`, `present[b, t] = False`, `ignore[b, t] = False` on the occluded frames!
   - Also on `5%` of clips, perform **pan-out occlusion** (progressive linear translation across `t=1..T-1` pushing the target off-frame for `t ≥ t_exit` and optionally sliding back in!).
   - *Result:* Training absent-frame rate jumps from **`0.08%` → `~14%`** (matching `val_videos.json`'s `17.73%`), and occlusion+reappearance clip rate jumps from **`<0.2%` → `~28%`** (matching `SA-V`/`LVOS v2`)!

2. **Same-Batch Dynamic Copy-Paste Distractor Synthesis (`p_cp = 0.35`, inspired by Cutie / SDI-Paste):**
   - For `35%` of clips, extract the real foreground RGB+mask of batch item `(b + 1) % B` across `t = 0..T-1`, apply an independent random spatial offset `(dy, dx)` (non-overlapping `masks[b, 0]` so `t=0` prompt stays 100% clean!), and alpha-paste it into `frames[b]` with **`target_masks[b]` kept `0` on the pasted distractor** (and if the distractor crosses over the target on `t ≥ 1`, subtract the distractor mask from `target_masks[b, t]` to create **natural partial/full dynamic occlusions!**).
   - *Result:* Directly trains appearance-based identity discrimination against moving distractors — huge boost for `mosev2` (`0.526`), `dancetrack` (`0.570`), `personpath22` (`0.704`), `SA-V`, and `LVOS_v2`!

3. **Small-Object Scale-Down Zoom-Out Augmentation (`scale_range = (0.55, 1.25)` + `p_tiny_zoom = 0.20`):**
   - Widen existing affine `scale_range` from `(0.80, 1.25)` to **`(0.55, 1.25)`** (using `padding_mode="reflection"` or border-tiling with another clip's background so zoomed-out borders don't look like flat stripes!), plus `20%` probability of **small-object synthesis** (`scale ∈ [0.35, 0.55]` on clips whose median area `> 3%`, reducing area by `3.3×–8×`!).
   - *Result:* Bridges the **`5.3×–18×`** object-area gap between `train_v4` (`sav=2.83%`, `vidor=9.23%`, `lvvis=9.53%`) and `val_videos` (`SA-V=0.53%`, `LVOS=1.02%`) + small custom domains (`xsvid_v2`, `youtube_ugc_4k`, `synth_prototype_100`, drones)!

4. **Temporal Frame-Drop / Large-Stride & Random-Anchor Reindexing (`p_temp_stride = 0.30`):**
   - `val_videos.json` has `median adj_IoU = 0.009` vs `v4`'s `0.483`. Without rebuilding the `T=8` cache, we can simulate larger motion jumps & arbitrary start frames purely via `torch.gather` along `dim=1`:
     - **Random Anchor Swap (`p=0.15`):** Pick any valid visible frame `t_a ∈ {1..T-1}` as the new `t=0` prompt frame, and order remaining frames by increasing `|t - t_a|` or reversed/shuffled sequence (teaches long-jump re-identification!).
     - **Temporal Drop + Jump (`p=0.15`):** Duplicate/skip frames or sample non-uniformly (`[0, 2, 4, 6, 7, 5, 3, 1]` ping-pong / `[0, 1, 3, 5, 7, 7, 6, 4]` with `valid=False` on repeated slots) so consecutive token slots experience `2×` larger motion displacement!

5. **Prompt Mask Morphological Jitter + Coarse-Mask Corruption (`--prompt-jitter-prob 0.25`, `radius ∈ {1, 2, 3}`):**
   - Already wired in [`train_vos.py:252-279`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L252-L279), yet Wave 1 ran with `--prompt-jitter-prob 0.0`!
   - Enable `prob = 0.25`: `15%` random radius `1..2` erosion/dilation (already guards `>= 8 px`!), plus `10%` **bbox-corner/ellipse soft corruption** (`prompt_mask` replaced on `t=0` by morphological closing / slight `±2 px` shift while keeping `t=0..7` GT exact) — makes the tracker robust to boundary style differences between `autolabel_video` masks and human DAVIS17/SA-V masks!

---

### 4.4 Per-Domain Sampling Strategy (Grounded in Wave 1's 26-Domain Breakdown)

Auditing Wave 1's 26-domain `custom_val_videos.json` scores against `train_manifest_v4.json`'s 34-dataset clip counts exposes sharp **performance vs. sampling-share imbalances**:

| Performance Tier (`okls_fast` / `normuon` Custom Val J&F) | Representative Domains (`train_v4` Clips & Natural Share) | `natural` | `temp:0.75` | `temp:0.50` | **`v4_balanced_hard`** *(Recommended)* | Why |
|---|---|---:|---:|---:|---:|---|
| **Primary Benchmark Anchor** (`val_videos` 49%) | `sav` (`14,404`, `30.5%`, CV `0.726`) | `30.5%` | `21.7%` *(too low!)* | `13.6%` *(dangerous!)* | **`28.0%`** | Never dilute `sav` below `25–28%`! |
| **Hard High-Signal VOS & Tracking (`<0.60` J&F)** | `mosev2` (`1,853`, `3.9%`, CV `0.526`), `dancetrack` (`260`, `0.55%`, CV `0.570`), `synth_prototype_100` (`262`, `0.55%`, CV `0.320`), `youtube_ugc_4k` (`95`, `0.20%`, CV `0.507`), `lvos_v2` (`572`, `1.21%`, Primary `0.416`), `davis2017` (`43`, `0.09%`, Primary `0.588`) | `6.5%` | `9.0%` | `11.1%` | **`15.5%`** *(capped ≤ `5×` ep)* | `2.4×` more gradient updates on exact failure regimes (`mosev2 → 7.0%`, `lvos_v2 → 3.0%`, `dancetrack → 1.5%`, `synth_proto → 1.5%`, `ugc_4k → 1.0%`, `xsvid_v2 → 3.0%`, `davis17 → 0.4%`)! |
| **Small-Object / Aerial / Crowd Tail (`<100` clips)** | `imageomics_4k_drones` (`52`), `aot` (`21`, CV `0.439`), `fred` (`18`, CV `0.262`), `nps_drones` (`9`), `songdo_traffic` (`8`), `uavdt` (`316`), `argoverse_hd` (`122`), `sportsmot` (`104`) | `1.3%` | `3.2%` | `6.1%` | **`3.0%`** *(strict `≤ 5×` ep cap!)* | `temp:0.50` repeats 8-clip `songdo_traffic` `25×+` (memorization!). Explicit epoch cap prevents overfitting tiny domains! |
| **Easy Large-Object Domains (`>0.82` J&F)** | `vidor` (`8,031`, `17.0%`), `lvvis` (`4,584`, `9.7%`, CV `0.851`), `uco3d` (`1,490`, CV `0.912`), `openvid_hd` (`1,423`, CV `0.826`), `objectron` (`693`, CV `0.881`), `droid` (`236`, CV `0.904`) | `35.4%` | `32.5%` | `29.9%` | **`25.0%`** | Already `0.83–0.91` J&F! Slightly down-weighting funds hard VOS domains with zero regression. |
| **Mid-Tier Tracking / Street (`0.70–0.81` J&F)** | `bdd100k_mot` (`4,562`), `trackingnet` (`4,002`), `burst` (`1,161`), `trackingnet_b2` (`997`), `personpath22` (`375`), `smartspaces` (`247`), `physicalai_manip` (`162`), `bop_industrial` (`150`) | `26.3%` | `33.6%` | `39.3%` | **`28.5%`** | Strong diverse motion & multi-person tracking backbone. |

**Exact CLI-Ready Formula for `v4_balanced_hard` (Pass Directly to `--dataset-weights` JSON or Add Named Preset!):**
1. Start from `temp:0.75` weights $p_d^{(0.75)} \propto N_d^{0.75}$,
2. Apply **Hard-Domain Multiplier** `2.0×` on `{mosev2, lvos_v2, dancetrack, synth_prototype_100, youtube_ugc_4k, xsvid_v2, davis2017, imageomics_4k_drones, aot, fred}` and **Anchor Floor** `sav >= 0.28`,
3. Apply **Anti-Memorization Repeat Cap**: clamp every dataset's sampling share so expected passes in `100k` clips stay `<= 5.0×` (`p_d <= 5.0 * N_d / 100000`), then renormalize!
4. **Curriculum Option (for `600 s` WSD / Progressive Resolution):** Run **`natural`** (or `sav`-anchored `temp:0.80`) during Stage 1 (`256²`), then switch to **`v4_balanced_hard`** during the Stage 2 `512²` sharpening & cooldown phase!

---

## 5. Implementation-Ready Gen 3–4 Recipe Validation Matrix

To guarantee **clean scientific attribution** without conflating recipe changes with architecture (`DeltaGridHyena`, `HHHA + NoPE`) or optimizer (`NorOKLS`, `SqrtKFAC`) changes, validate upgrades in **6 isolated `120 s` screens** on a fixed anchor (`iso_mid_1792_l12_1to3_fnone` + `okls_fast` or `normuon`), then promote all winners (`Δ ≥ +0.4 pts`) into stacked `600.0 s` runs:

| Step | Run Tag | Isolated Change vs Wave 1 Baseline | Budget | Promotion Gate (`Primary EMA J&F`) |
|---:|---|---|---:|---|
| **R0** | `rec_r0_ctrl` | Wave 1 control (`okls_fast`, `cosine`, `VOSLoss v1`, `natural`, `512²`) + **Power-EMA** (`0.015,0.025,0.045`) | `120 s` | Reference + confirm Power-EMA beats fixed `0.98..0.997` & Raw at `120 s`! |
| **R1** | `rec_r1_occ_aug` | R0 + **Synthetic Occlusion/Reappearance Aug (`p_occ=0.35`)** + **Empty-Safe Dice (`t_sum > 0`)** + **`Empty-MaxLogit (0.25)`** + **`occ_gate` sweep** | `120 s` | **`Δ ≥ +3.0 pts` Primary** (`occ_acc > 0.88`, `SA-V ≥ +6 pts`) |
| **R2** | `rec_r2_vosloss_v2` | R1 + **Full `VOSLoss v2`** (Cutie Top-15% OHEM BCE `pos_w=1.5` + Sampled `16k` Lovász-Hinge `1.0` + Tversky `(0.4,0.6)` `0.75` + Scale-Weight `β=0.35` + Deep Aux `0.35→0.10`) | `120 s` | **`Δ ≥ +1.5 pts`** over R1 AND **`J − F` gap narrowed by `≥ 2.0 pts`**! |
| **R3** | `rec_r3_aug_domain` | R2 + **Copy-Paste Distractors (`0.35`)** + **Zoom-Out `(0.55–1.25)`** + **Temporal Stride/Anchor (`0.30`)** + **Prompt Jitter (`0.25`)** + **`v4_balanced_hard`** | `120 s` | **`Δ ≥ +0.8 pts`** Primary OR **`≥ +1.5 pts`** Custom Val |
| **R4** | `rec_r4_progres_wsd` | R3 + **2-Stage Progressive Res (`40% @ 256²` → `60% @ 512²`)** + **WSD (`1-sqrt`, `22%` cooldown, `0.85× LR`)** + **ZClip (`z=2.5`)** + **`drop_path=0.05`** + **Cooldown `ga=2`** | `120 s` (`48s+72s`) & `600 s` (`240s+360s`) | **`Δ ≥ +1.5 pts`** at `600 s` (`~4,900` steps vs `2,500`!) |
| **R5** | `rec_r5_delta_full` | Stack all winning R1–R4 recipes onto **`DeltaGridHyena` (`g=16`, `HHHA + NoPE + 4 Regs`)** w/ `drop_path=0.10` & intermediate `g×g` area-GT aux supervision (`0.35→0.10`) | `600 s` | Target **`> 0.58–0.65` Primary EMA J&F** & **`> 0.80` Custom Val EMA J&F**! |

### Exact Pre-Launch Bug & Invariant Checklist (Mandatory Before First GPU Run)
1. **Zero-Grad Ignore Invariant:** Unit-test `VOSLoss v2` (OHEM-BCE + Sampled Lovász-Hinge + Tversky + Empty-MaxLogit + Aux) on random `ignore_pixel_mask` & `valid_frame_mask` to verify `grad[ignored] == 0.0` bit-identically and zero `NaN`/`Inf` when an entire batch is occluded or all-ignored!
2. **Non-Empty `t=0` Prompt Guard:** Unit-test Synthetic Occlusion, Copy-Paste Distractors, Zoom-Out `(0.55–1.25)`, and `256²` mask downsampling to prove `prompt_mask[:, 0].sum() >= 8` whenever input `t=0` is non-empty, AND verify occluded `t ≥ 1` frames set `target_masks[:, t] == 0` AND `present_mask[:, t] == False` identically!
3. **Power-EMA Parity:** Unit-test `ModelEMA(power_stds=[0.015, 0.025, 0.045])` against exact analytical `(1 - k/t)^(gamma+1)` at `t=1, 2, 10, 300, 2500, 6000` and confirm `_triple_ema_kernel` triggers cleanly on CUDA!
4. **Progressive-Res DDP `static_graph=True` Smoke Test:** Run 20-step `--synthetic-smoke` switching `256² → 512²` at step 10 under 8-GPU `DDP(static_graph=True)` verifying zero rank desync, zero NaN, and exact `sum_ratio <= 1.05` timing hygiene!
