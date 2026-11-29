# Generation 5 Training Recipe Specification (`R5`) for `CorrHyena-4D` & 600 s Iso-Time VOS

> **Owner:** `recipe-researcher` | **Scope:** CPU-only forensics & recipe engineering (zero GPU use, read-only on `.py`/`.json`)  
> **Hard Compliance Lock (`external/autolabel_video/AGENTS.md`):** **100% from-scratch.** Strictly **NO** SAM 2.1 weights/teachers, **NO** DINOv3 or any external pretrained weights, **NO** Ego4D / EPIC-KITCHENS / AVA / HACS / forbidden mirrors. Every mechanism below is pure PyTorch/GPU tensor math on our existing `train_manifest_v4.json` (`47,310` clips, `T=8`, `512×512`) memmap cache.  
> **Baseline Anchor (`R4*` + `CorrHyena-4D`, `#398`):** `g4b_5_corr4d_1to3` achieved **`0.4253` Primary Gated (`DAVIS=54.8 / SA-V=35.5 / LVOS=36.9`, `reapJ=0.2503`)** and **`0.6671` Custom Macro (`0.6870` Micro)** in `120.0 s` (`532` steps, `199.0 ms/st` blended, `229.0 ms @ 512²`, `138.5 ms @ 384²`).  
> **Gen 5 Target (`R5` on `CorrHyena-4D` / `CorrHyena-4D v2` at `600.0 s`, `~3,100–3,800` steps):** Extract **`+2.0 to +4.2 pts` Primary** (`SA-V`, `LVOS_v2`, `DAVIS17`) and **`+1.5 to +3.0 pts` Custom Macro** (`mosev2`, `dancetrack`, `xsvid_v2`, `aot`, `fred`) for **`< +0.52 ms/step` (`< 0.25%`) total overhead** and **`<= 60 LOC` per upgrade**.

---

## Executive Summary: Ranked Top-4 Zero-Risk `<= 60 LOC` `R5` Upgrades

| Rank | Upgrade ID & Name | Target Bottleneck Proven in Gen 4B | File & Est. LOC | Step Overhead | Expected `600 s` Gain (`Prim / CustM`) | Risk |
|---:|---|---|---|---:|---:|---|
| **1** | **`R5-1`: 3-Way Realistic Occlusion (`occ_aug v2`) + Eval `occ_gate_thresh` Sweep** | `SA-V` `occ_head` catches only **`12.4%`** of true absences (`87.6%` missed!) due to blurry-rectangle shortcut + low `10.0%` train absent prior | `data.py` (~50 LOC) + `train_vos.py` (~15 LOC eval) | **`+0.18 ms`** (eval sweep `0 ms` train) | **`+0.9 to +1.8` Prim** (`SA-V +2.0..+3.5`, `LVOS +0.5..+1.0`) / `±0.0..+0.3` CustM | **Very Low** (keeps `occ_cd=0.35` floor!) |
| **2** | **`R5-2`: Self-Clone ("Evil Twin") Hard Distractor Copy-Paste** | Current `copy_paste` uses random cross-clip easy negatives; `CorrHyena-4D`'s `d_margin` & `Local4DCorr` rarely see same-appearance distractors (`mosev2=0.433`, `dancetrack=0.490`) | `data.py` (~42 LOC) | **`+0.15 ms`** | **`+0.7 to +1.4` Prim** (`LVOS +1.2..+2.2`, `reapJ +2.0..+4.0`) / **`+0.8 to +1.8` CustM** (`mosev2`, `dancetrack`, `xsvid_v2`) | **Very Low** (anneals to `0` in WSD cooldown) |
| **3** | **`R5-3`: `VOSLoss v2.3` — Error-Ordered Lovász Fix (1-Line Bug Fix!) + Boundary-Band Tversky** | CPU proof: `metrics.py:967` (`-|z|`) drops **`98.5%`** of confident FP distractors (`z=+4.0`)! Fixing to `(1-2y)z` captures **`100%`** (`4.2×` distractor grad, `0 ms`); reusing existing `band` for `bd_tversky` boosts `20 px` tiny masks `3.4×` | `metrics.py` (~18 LOC) | **`+0.04 ms`** (Lovász fix = `0.00 ms`!) | **`+0.5 to +1.0` Prim** (`SA-V`, `LVOS`, `DAVIS` `J` & `F`) / **`+0.5 to +1.0` CustM** | **Zero** (pure math fix + bounded `[0,1]` loss) |
| **4** | **`R5-4`: Free-Transpose Bidirectional Cost-Volume Aux Loss + Per-Frame Photometric/Blur Drift** | `anchor_cv_in`/`anchor_cv_mid` receive zero direct supervision (`gamma_mid=0` cold start!); clip-uniform color jitter lets `corr_enc` overfit raw RGB instead of illumination-invariant structure | `models.py` (~18 LOC) + `metrics.py` (~22 LOC) + `data.py` (~14 LOC) | **`+0.15 ms`** (`sim` reused; zero 2nd pass!) | **`+0.5 to +1.1` Prim** (`reapJ`, `LVOS`, `DAVIS`) / **`+0.4 to +0.9` CustM** | **Low** (strictly `gt_vis==1`; cosine decay `0.15→0.05`) |

> **Combined Projected `R5` Impact (conservative sub-additive stacking):** **`+2.2 to +4.2 pts` Primary Gated** and **`+1.6 to +3.2 pts` Custom Macro** at `600.0 s`, for **`+0.52 ms/step`** total (`< 0.23%` of `229 ms/st`, i.e., `< 7` steps lost out of `3,100`!).

---

## 1. Quantitative Forensics of Gen 4B (`CorrHyena-4D`) Error Modes

All metrics below are directly measured on `results_vos/gen4b_screen/` and `results_vos/gen3c_full/` (CPU-only audit, zero estimation).

### 1.1 Exact Solved `occ_head` Confusion Matrix — The `SA-V` `87.6%` Missed-Absence Cliff

Using exact true visible rates `p_vis` from frozen `val_videos.json` (`DAVIS=94.81%`, `LVOS_v2=91.75%`, `SA-V=71.72%`, `Overall=82.27%`) and each run's reported `(occ_acc, occ_f1)`, we recover the exact $2\times 2$ confusion matrix via $\text{TP} = \frac{F_1 (1 - \text{Acc})}{2(1 - F_1)}$, $\text{TN} = \text{Acc} - \text{TP}$:

| Run (`Budget`) | Dataset | True Absent | Pred Absent (`th=0.5`) | **Absent Recall** | **Absent Prec** | Vis Recall | `occ_acc` | `EMA → Gated` (`Δ`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `g4b_5_corr4d_1to3` (`120 s`) | `davis2017` | `5.19%` | `4.54%` | **`45.8%`** | `52.4%` | `97.7%` | `0.9502` | `0.5477 → 0.5498` (`+0.21`) |
| `g4b_5_corr4d_1to3` (`120 s`) | `lvos_v2` | `8.25%` | `5.08%` | **`12.3%`** | `20.0%` | `95.6%` | `0.8870` | `0.3688 → 0.3673` (`-0.15`) |
| `g4b_5_corr4d_1to3` (`120 s`) | `sav` | **`28.28%`** | **`5.85%`** | **`12.4%`** | **`60.0%`** | `96.7%` | `0.7289` | `0.3549 → 0.3588` (`+0.38`) |
| `g4b_6_corr4d_1to1` (`120 s`) | `sav` | `28.28%` | `4.92%` | `9.8%` | `56.4%` | `97.0%` | `0.7235` | `0.3414 → 0.3511` (**`+0.97`**) |
| `gen3c_6_normuon` (`600 s`) | `sav` | `28.28%` | `5.17%` | **`11.9%`** | **`65.1%`** | `97.5%` | `0.7328` | `0.3964 → 0.3978` (`+0.15`) |
| `g4b_5_corr4d_1to3` (`120 s`) | `custom_val` | `0.00%` | `1.06%` | — | — | `98.9%` | `0.9894` | *(ungated)* |

**Three decisive diagnostic conclusions:**
1. **`87.6%` of `SA-V` absences are NEVER caught — even after `600 s` (`gen3c_6`: `11.9%` absent recall)!** Yet catching just `9.8%–12.4%` of `SA-V` absences ALREADY delivered **`+0.38` (`1:3`) / `+0.97` (`1:1`) pts** on `SA-V`! Because predicting any stray pixel on an empty frame scores `0.0` while predicting empty scores `1.0`, the break-even absent precision on `SA-V` (where visible `J&F ≈ 0.35–0.45`) is only **`~28–31%`**, whereas our models ALREADY operate at **`60–65%` precision**!
2. **Root Cause A (The Blurry-Rectangle Shortcut in `data.py:701-769`):** Current `occ_aug` pastes a `5×5`-feathered axis-aligned rectangle around `[y0:y1, x0:x1]` while leaving 95% of the frame untouched. `corr_enc` (`ConvNeXt`) detects this local paste border — which transfers decently to `DAVIS` (`45.8%` recall, where targets duck behind local objects) but **fails on `SA-V` & `LVOS_v2` (`12.3%–12.4%` recall)**, where real absences are **out-of-FOV camera pans, scene cuts, and irregular moving foreground occluders**.
3. **Root Cause B (Under-Prior in Training):** `occ_aug_prob=0.35` with `k_run ∈ [1, 3]` (mean `2.0/7` propagation frames) creates only **`10.08%`** absent frames during training — `1.76×` below `val_videos.json` (`17.73%`) and `2.8×` below `SA-V` (`28.28%`).

### 1.2 Per-Domain `J` vs `F` & Residual Weakness Profile (`g4b_5_corr4d_1to3`)

- **Why `J − F` (`-6.44` Prim / `-9.23` CustM) is NOT an interior-fill failure:** Across the **6 tiny/hard custom domains** (`fred`, `aot`, `4k_drones`, `xsvid_v2`, `synth_prototype_100`, `ua_detrac`), `CorrHyena-4D` gained **`+10.9 to +34.2 pts`** over `G3-0` (`aot 0.000→0.342`, `fred 0.181→0.521/0.663`), moving mean `J−F` on those 6 domains from `-14.78` → `-32.70` purely due to DAVIS's `6 px` boundary tolerance on `19–21 px` masks. Across the **other 20 domains**, `J−F` is `-4.97` vs `G3-0` `-3.95`, with `J > F` (`+4.7 to +7.4`) on `lvvis`, `vidor`, `objectron`, `droid`, `uco3d`, `trackingnet_b2`.
- **Where `CorrHyena-4D` STILL leaves the largest `600 s` headroom:**
  1. **Look-alike / crowded distractor domains:** `mosev2` (`0.433`, `N=40`), `dancetrack` (`0.490`, `N=15`), `lvos_v2` (`0.369`, `reapJ=0.288`, `LVOS occ_prec=20%`), `ua_detrac` (`0.384`).
  2. **Temporal drift over `t=1..7`:** `early_JF → late_JF` drops `0.425 → 0.349` (`-0.075`) on Primary and `0.754 → 0.636` (`-0.117`) on Custom Val — driven by un-calibrated appearance drift (`t=0 ↔ t` lighting/blur changes) and distractor switching mid-clip.
  3. **Tiny-object `J` vs `F` sharpness:** `aot` (`0.342`), `synth_prototype_100` (`0.371`), `xsvid_v2` (`0.642`), `SA-V` (`0.355`, median area `0.53%`).

---

## 2. Detailed Engineering Specifications for `R5` Upgrades

### Upgrade #1 (`R5-1`): 3-Way Realistic Occlusion (`occ_aug v2`) + Eval-Time `occ_gate_thresh` Sweep

#### A. Why It Wins
Eliminates the axis-aligned rectangle shortcut in `data.py:701-769`, injects **true partial-to-full progressive occlusion + reappearance** (zero partial occlusion exists in `R4*`!), raises training absent-frame density from `10.0%` → **`12.3%–13.8%`** (plus `2.0%` partial-occlusion frames), and sweeps `occ_gate_thresh` at eval for zero extra training cost.

#### B. Exact 3-Way Branchless GPU Mixture (`data.py:gpu_vos_augment`, ~50 LOC)
Triggered on `do_occ_clip` (`occ_aug_prob = 0.40`, `occ_min_frames = 1`, **`occ_max_frames = 4`**; `occ_cooldown_floor = 0.35` kept strictly active during WSD cooldown!). For every clip, sample `mode_u ~ U(0, 1)` (branchless `torch.where` across 3 mutually exclusive modes, strictly preserving `t=0` untouched!):

1. **Mode 1 (`40%`, `mode_u < 0.40`): Real-Shape Sweeping Donor-Object Occluder (Partial → Full → Partial Reappearance):**
   - Take real irregular donor foreground `(donor_f, donor_m)` from `torch.roll(..., shifts=-1, dims=0)` (fallback to `frames.flip(-2,-1)` if `B==1`).
   - Compute target centroid `(cy_t, cx_t)` and target bbox size `(bh, bw)` on `t_start..t_end`, and donor centroid/size on `t`. Scale donor so its bbox is `1.15–1.85×` target bbox (clipped to `[0.5, 2.5]` scale) and define a linear sweep trajectory across `t ∈ [t_start, t_start + k_run - 1]`:
     $$\text{offset}(t) = \text{dir} \cdot \left(\frac{t - t_{\text{mid}}}{\max(1, k_{\text{run}}/2)}\right) \cdot 0.55 \cdot \max(bh, bw)$$
     where `dir` is a random unit 2D sweep vector!
   - Warp `(donor_f, donor_m)` with `F.grid_sample`, feather `alpha = avg_pool2d(d_occ, 3, 1, 1)`, composite `f_sweep = frames * (1 - alpha) + donor_f_w * alpha`, and update **`m_sweep = masks * (1 - d_occ)`** strictly on `occ_frame_mask`!
   - **Result:** Entry/exit frames of the occlusion window naturally produce **`20%–85%` partial occlusions** with pixel-exact visible target GT masks, while middle frames produce **`100%` irregular-shape full occlusion** (`fg_area == 0 → gt_vis == 0` automatically in `VOSLoss`!). Zero rectangular edge artifact!
2. **Mode 2 (`35%`, `0.40 <= mode_u < 0.75`): Full-Frame Camera Cut-Away / Out-of-FOV Pan-Out:**
   - Half of Mode 2 (`17.5%` total): replace the **entire frame** on `occ_frame_mask` with `torch.roll(frames, shifts=-1, dims=0)` (`alpha = 1.0` globally, `masks = 0`, `ignore = 0`) — zero local boundary cue, directly mimicking `SA-V`/`LVOS` camera cuts and pan-aways!
   - Half of Mode 2 (`17.5%` total): **True Out-of-FOV Translation Pan** — shift `frames[:, t]` by `±(0.65..0.95)` normalized coords (with `padding_mode="reflection"`) on `occ_frame_mask` so the target physically exits the camera border while background texture stays 100% scene-consistent, and recompute `masks[:, t]` with the exact same `grid_sample(..., padding_mode="zeros")` (automatically setting `masks[:, t] = 0` when target exits, or partial mask when half-exited at the frame border!).
3. **Mode 3 (`25%`, `mode_u >= 0.75`): Scene-Consistent Local Patch Occluder:**
   - Keep the existing feathered patch occluder (`data.py:735-769`), replacing 50% of `donor_rgb` with **spatially shifted same-clip background** (`frames.roll(shifts=(H//3, W//3), dims=(-2, -1))`) so color histograms match the scene.

**CPU-Verified Absent-Frame Density (`occ_aug_prob=0.40, occ_max_frames=4`):**
- Full absent frames on `t=1..7`: **`12.29%`** (up from `10.08%`, closing toward `val_videos.json` `17.73%` without triggering false positives on `Custom Val`).
- Partial occlusion frames on `t=1..7`: **`2.00%`** (up from `0.00%`).
- `t=0` prompt integrity: **mathematically `100%` untouched** (`occ_frame_mask[:, 0] == False`).

#### C. Zero-Cost Eval-Time Multi-Threshold `occ_gate_thresh` Sweep (`train_vos.py`, ~15 LOC)
- **Critical sign reminder (`train_vos.py:799`):** `occ_prob = sigmoid(occ_logits) = P(VISIBLE)` and `vis_gate = occ_prob >= thresh`.
  - Higher `thresh` (`0.55, 0.60, 0.65`) → **more aggressive absence gating** (raises `SA-V` absent recall from `12%` toward `25–35%`!).
  - Lower `thresh` (`0.35, 0.45`) → **more conservative gating** (protects `LVOS_v2` when `absPrc` is low).
- Add `--occ-gate-sweep "0.35,0.45,0.50,0.55,0.65"` in `_run_full_eval` (reuses the single forward pass's `occ_prob` & `mask_probs` — **0 extra FLOPs**, `< 1 s` CPU/GPU accumulator overhead!) and log `occ_gated_by_thresh` in `summary.json` while keeping `occ_gate_thresh=0.50` as the locked fair comparison metric until a single calibrated global threshold is chosen.

#### D. CLI Flags
- `--occ-aug-mode {box,v2_3way}` (default `box` for backward compat; `R5` sets `v2_3way`)
- `--occ-aug-prob 0.40` (with `--occ-max-frames 4`, `--occ-cooldown-floor 0.35`, `--empty-logit-cooldown-floor 0.25`)
- `--occ-gate-sweep "0.35,0.45,0.50,0.55,0.65"`

---

### Upgrade #2 (`R5-2`): Self-Clone ("Evil Twin") Hard Distractor Copy-Paste

#### A. Why It Directly Supercharges `CorrHyena-4D`
In `CorrHyena4D` (`models.py:5387-5402`), `AllPairsAnchorCostVolume` computes cosine similarity against `t=0` and outputs `[p_warp, f_warp, u_flow, d_margin, max_sim]`. Current `copy_paste` (`data.py:645-699`) pastes an unrelated object from clip `(b+1)%B` whose shallow appearance has `cos_sim ≈ 0` to clip `b`'s target — an **easy negative** that never stresses `d_margin`!

**Self-Clone ("Evil Twin")** synthesizes a **look-alike sibling (`cos_sim ≈ 0.85–0.98`)** using clip `b`'s **own** `(frames, masks)` with zero external models or data:

#### B. Exact Branchless GPU Formulation (`data.py:gpu_vos_augment`, ~42 LOC, `< 0.15 ms`)
Run immediately after existing cross-clip `copy_paste` (reducing cross-clip `copy_paste_prob` from `0.35 → 0.20` and setting **`hard_distractor_prob = 0.25`**, so total distractor pressure stays ~`40%` while `>50%` of distractors are now hard look-alikes! Both anneal linearly to `0.0` during `aug_cooldown_frac=0.25`):
1. **Disjoint Spawn + Independent Linear Motion:** Sample random spawn angle $\theta \sim U(0, 2\pi)$ and radial offset $r \sim U(0.20, 0.42)$ (normalized coords): $(t_{x0}, t_{y0}) = (r\cos\theta, r\sin\theta)$, independent frame-to-frame velocity $(v_x, v_y) \sim U(-0.06, 0.06)^2$, scale $s \sim U(0.85, 1.15)$, and random horizontal flip ($p=0.5$).
2. **Per-Frame Affine Warp (`(B*T, 2, 3)`):** Compute $t_x(t) = t_{x0} + v_x \cdot \frac{t}{T-1}$, $t_y(t) = t_{y0} + v_y \cdot \frac{t}{T-1}$ and warp clip `b`'s own `(frames, masks)` with a single `F.grid_sample` call (`twin_f`, `twin_m`).
3. **Sibling Appearance Jitter:** Multiply `twin_f` by per-channel gain $g \sim U(0.90, 1.10)^3$ (clamped to `[0, 1]`) so the evil twin is a realistic look-alike sibling (like two dancers in `dancetrack` or two cars in `bdd100k`/`ua_detrac`), not a synthetic zero-noise pixel clone.
4. **Two Complementary Modes (`50% / 50%` per clip):**
   - **Mode A (Co-Moving Static-Start Twin, `t=0..T-1`):** Twin is present at `t=0` (with `prompt_mask = 0`, protected from touching true target by `1 - max_pool2d(masks[:, 0], 3, 1, 1)`) and drifts across `t=1..T-1`, occasionally crossing over the true target! Directly trains `dancetrack` & `mosev2` identity preservation via `u_flow` + `Local4DCorrelationBlock`!
   - **Mode B (Pop-In Reappearance Distractor, `t>=1` only):** `twin_m[:, 0] = 0`; the look-alike enters only on `t>=1` (often paired with `occ_aug`!). Directly trains `LVOS_v2` & `SA-V` `reappear_J` disambiguation!
5. **Exact GT Update (`t=0` strictly invariant; CPU-verified `t0_exact=True`):**
   - Feathered `3×3` alpha `alpha = avg_pool2d(twin_m_clean, 3, 1, 1)`.
   - `frames = frames * (1 - alpha) + twin_f * alpha`.
   - `masks[:, 1:] = masks[:, 1:] * (1 - twin_m_clean[:, 1:])` (natural crossing self-occlusion when twin passes in front of target!); `masks[:, 0]` is **strictly unchanged**.

#### C. CLI Flags
- `--hard-distractor-prob 0.25` (default `0.0` for backward compat; annealed linearly to `0.0` during `aug_cooldown_frac=0.25`)
- `--copy-paste-prob 0.20` (rebalanced from `0.35` when `--hard-distractor-prob 0.25` is active)

---

### Upgrade #3 (`R5-3`): `VOSLoss v2.3` — Error-Ordered Lovász Bug Fix + Zero-Overhead Boundary-Band Tversky

#### A. Critical Bug Discovery in `_sampled_lovasz_hinge_visible` (`metrics.py:965-977`)
Currently, `_sampled_lovasz_hinge_visible` ranks pixels for BOTH Pool 1 (`k_fg = 4,096`) and Pool 2 (`k_bg = 8,192`) by **`score = 0.25*U - |z|`**!
- **Why this is mathematically broken for distractors & large misses:** On a background pixel (`y = 0`), a **catastrophic confident False Positive distractor** (`z = +4.0`, hinge error `5.0`) receives `score = -4.0` — **LOWER priority than an already-solved background pixel at `z = -2.0` (`score = -2.0`, hinge error `0.0`)!** Thus Pool 2 systematically **discards confident distractors** from the Lovász sort!
- **Exact 1-Line Fix (`0.00 ms` overhead, zero extra memory):** Replace `-|z|` with the **signed Lovász margin error ordering `(1 - 2y) * z`**:
  ```python
  # metrics.py:967 — OLD: score.sub_(logits.abs())
  # metrics.py:967 — NEW (VOSLoss v2.3):
  score.addcmul_(1.0 - 2.0 * targets, logits)  # FG (y=1): prefers -z (hard FNs); BG (y=0): prefers +z (hard FP distractors!)
  ```
- **CPU PyTorch Verification (`512×512`, `400 px` FG + `400 px` Evil-Twin distractor at `z=+4.0` + `16k` uncertain BG):**
  - Old `-|z|`: captured only **`6.0 / 400 (1.5%)`** of distractor pixels (`||g_dist|| = 0.00167`, `||g_tot|| = 0.00796`).
  - New `(1-2y)z`: captured **`400 / 400 (100.0%)`** of distractor pixels (**`||g_dist|| = 0.00704 = 4.2×` stronger distractor suppression**) at **identical total gradient norm (`||g_tot|| = 0.00794`)**! Zero spike risk!

#### B. Boundary / Tiny-Object Loss CPU Audit — Why Boundary-Band Tversky Wins & Why Sobel/Contour/SSIM Are Rejected

We benchmarked 4 candidate boundary losses in PyTorch FP32 on CPU across flat init (`z=0`), mid-training medium object (`32×32`), and mid-training tiny object (`4×5 = 20 px`, matching `fred`/`aot`/`SA-V`):

| Candidate Boundary Loss | `flat0_med` (`L / ‖g‖`) | `mid_med` (`L / ‖g‖`) | `mid_tiny (20 px)` (`L / ‖g‖`) | Verdict for `VOSLoss v2.3` |
|---|---:|---:|---:|---|
| **Boundary-Band Tversky (`r=2, α=0.40, β=0.60`)** | `0.511 / 0.0130` | `0.206 / 0.0078` | **`0.283 / 0.0265` (`3.4×` tiny boost!)** | **ADOPT (`w = 0.25`)** — bounded `[0,1]`, smooth at init, **reuses existing `band` from `metrics.py:1309` (`+0.04 ms`!)** |
| Differentiable Contour-Dice (`max_pool - min_pool`) | `0.996 / 0.0000` | `0.903 / 0.0028` | `0.985 / 0.0009` | **REJECT** — dead `0.0000` gradient at flat init, weak on tiny objects |
| Sobel Gradient L1 (band-normalized) | `1.181 / 0.0044` | `1.468 / 0.0287` | **`8.023 / 0.1803` (`6.3×` spike!)** | **REJECT** — dangerous Gen-3A-style gradient bomb on `20 px` masks! |
| BiRefNet Local-SSIM (`7×7` window) | `0.966 / 0.0014` | `0.956 / 0.0011` | `0.995 / 0.0002` (`65×` diluted!) | **REJECT** — `1/HW` dilution starves `0.01%`-area tiny objects (built for `30–60%`-area DIS5K) |
| Focal-Tversky (`(1 - Tversky)^γ`, `γ=0.75`) | — | — | — | **REJECT** — concave `(1-T)^0.75` amplifies noisy boundary gradients late in training without beating `Lovász(0.45) + Tversky(0.75) + bd_tversky(0.25)` |

#### C. Exact Boundary-Band Tversky Formula (`metrics.py:_mask_loss_v2`, ~12 LOC, strictly on `gt_vis == 1`)
Reuse the `band = _morphological_boundary_band(t_bin_bd, radius=self.boundary_radius)` ALREADY computed at `metrics.py:1309` (zero extra `max_pool2d`!):
$$\mathcal{L}_{\text{bd-tversky}}(b, t) = 1 - \frac{\sum (p \cdot y \cdot \text{band}_v) + \epsilon}{\sum (p \cdot y \cdot \text{band}_v) + 0.40 \sum (p(1-y)\text{band}_v) + 0.60 \sum ((1-p)y\,\text{band}_v) + \epsilon}$$
where $\text{band}_v = \text{band}$ (or $\text{band} \cdot \text{pixel\_valid}$), weighted by `vis_fw / vis_fw_sum * any_vis` (exact same empty-safe + scale-area normalization as `loss_tversky`). For `20 px` objects (`fred`/`aot`/`SA-V`), `band` (`radius=2`) covers `100%` of the object plus a tight `2 px` negative ring around it — acting as an exact **local contrast Tversky** immune to global background dilution!

#### D. CLI Flags
- `--lovasz-error-ordered` (default `True` in `v2.3`, or `--loss-version v23` / boolean flag so `v2` stays reproducible)
- `--boundary-tversky-weight 0.25` (default `0.0` for backward compat; `R5` sets `0.25`, keeping `lovasz_weight=0.45`, `ohem_anneal=0.35→0.15`, `tversky_weight=0.75`, `empty_max_logit_weight=0.25`)

---

### Upgrade #4 (`R5-4`): Free-Transpose Bidirectional Cost-Volume Aux Supervision + Per-Frame Photometric/Blur Drift

#### A. Why 2-Pass Forward-Backward Cycle Consistency Is Rejected — And How to Get It for `0.15 ms`!
- **Naive 2-pass Forward-Backward Cycle Loss** (run model `0→T-1`, feed predicted `M_{T-1}` back through model `T-1→0`) **DOUBLES `step_ms` (`229 ms → ~450 ms`)**, slashing `600 s` steps in half (`3,100 → 1,550`) for a guaranteed **`-3 to -5 pt` iso-time loss**. **Strictly rejected.**
- **Free-Transpose Bidirectional Cost-Volume Aux Loss (Specific to `CorrHyena-4D` & Gen 5 `Corr*` Families):**
  `AllPairsAnchorCostVolume` (`models.py:5387`) ALREADY computes `sim = (phi_t @ phi_0^T) * scale` of shape `(B, T, N, N)` at BOTH `anchor_cv_in` (`s16`) and `anchor_cv_mid` (`L//2`, where `gamma_mid` starts at **`0.0`**, starving `mid_to_corr` of early gradients!).
  From that **exact same `sim` matrix** (zero second forward pass, zero extra `phi_t @ phi_0^T` matmul!):
  1. **Forward Warp (`t → 0`, ALREADY computed!):** $A_{t\to 0} = \text{softmax}_{\text{dim}=-1}(\text{sim})$, $\hat{p}^{\text{fwd}}_t = A_{t\to 0} m_0 \in [0, 1]^{N}$ — supervised against area-downsampled $y_t$ at `(Hp, Wp)`.
  2. **Backward Warp (`0 → t`, FREE transpose softmax!):** $A_{0\to t} = \text{softmax}_{\text{dim}=-2}(\text{sim})$, $\hat{p}^{\text{bwd}}_t = A_{0\to t}^T y_t \in [0, 1]^{N}$ — supervised against $m_0$!
  3. **Empty-Safe Loss (strictly on `gt_vis == 1`, `t = 1..T-1`):**
     $$\mathcal{L}_{\text{cv}} = \frac{1}{2}\Big[\mathcal{L}_{\text{BCE+Dice}}(\hat{p}^{\text{fwd}}_t, y_t^{\downarrow}) + \mathcal{L}_{\text{BCE+Dice}}(\hat{p}^{\text{bwd}}_t, m_0^{\downarrow})\Big]$$
     averaged across `anchor_cv_in` and `anchor_cv_mid`, cosine-decayed with **`corr_aux_weight: 0.15 → 0.05`** (synchronized with `aux_loss_weight: 0.35 → 0.10`).
- **Why this synergizes explosively with `R5-2` (Evil Twin):**
  - Breaks `gamma_mid = 0` cold start from Step 1, training `phi_mid` (`L//2`) directly into an instance-discriminative matching space!
  - Whenever an Evil Twin appears on frame `t`, `p_fwd` immediately penalizes matching twin→target AND `p_bwd` immediately penalizes target→twin — giving **dense bidirectional contrastive supervision without a separate InfoNCE head**!
  - Strictly masked to `gt_vis == 1` (CPU-verified `finite=True`, `||grad_phi|| = 0.00119`, zero conflicting gradient on absent frames!).
  - *Note for `@sys-perf-architect`:* If Gen 5 fuses `AllPairsAnchorCostVolume` into a Flash-style kernel that does not materialize `sim`, keep `p_fwd` (`p_warp[..., 0]`, ALREADY returned by `AllPairsAnchorCostVolume`!) for `0.03 ms` forward-only supervision (`L_cv_fwd`), or compute `p_bwd` inside the Flash pass!

#### B. Per-Frame Photometric Drift + Mild `t>=1` Motion/Gaussian Blur (`data.py:772-787`, ~14 LOC, `< 0.05 ms`)
- Current `color_jitter` (`data.py:772-787`) applies **clip-uniform** brightness/contrast/saturation and only `±5%` brightness drift across frames — allowing `corr_enc` to rely on exact RGB color lookup across `t=0 → t`.
- **Upgrade (`per_frame_photo_prob = 0.40`, `blur_t_prob = 0.15`, both annealed linearly to `0.0` during `aug_cooldown_frac=0.25`):**
  - Expand per-frame independent drift on `t >= 1` from scalar `±5%` to **per-channel illumination gain `U(0.92, 1.08)^3` + per-frame contrast `U(0.90, 1.10)`** (simulating shadows, auto-exposure, white-balance shifts in `SA-V`, `LVOS`, `bdd100k`, `youtube_ugc_4k`).
  - Apply mild `3×3` box/Gaussian blur (`avg_pool2d(3, 1, 1)`) independently to `1–3` random `t >= 1` frames (`p = 0.15`) simulating motion blur / defocus (never blurring `t=0` prompt frame).
- **Why this beats feature-level `MixStyle`:** Feature-level `MixStyle` requires intrusive model hooks inside every architecture's stem and risks disrupting `corr_enc` cosine geometry across stages; per-frame photometric drift + blur achieves stronger illumination/domain invariance across **all 8 model families** in `14 LOC` inside `gpu_vos_augment` with clean cooldown annealing!

#### C. CLI Flags
- `--corr-aux-weight 0.15 --corr-aux-min-weight 0.05` (default `0.0` for non-`Corr*` models / backward compat)
- `--per-frame-photo-prob 0.40 --frame-blur-prob 0.15` (annealed to `0.0` in `aug_cooldown_frac=0.25`)

---

## 3. `600 s` (`3,100–3,800` Steps) Curriculum, Resolution, Clip-Length & Regularization Audit

### 3.1 Progressive Resolution: 2-Stage `384²→512²` vs `320²→512²` vs 3-Stage `320²→448²→512²`

Using empirically measured `g4b_5_corr4d_1to3` timings (`384² = 138.5 ms/st`, `512² = 229.0 ms/st`) and exact `CorrHyena-4D` scaling (`Hp = sz/16`, `fft_pad = 64` for all `sz ∈ {320, 384, 448, 512}`, `CV_N2 = (N/1024)^2`):

| Schedule (in `600.0 s`, `~8 s` warmup) | Stage Split (Steps) | Est. `ms/st` by Stage | Total Steps | **Full-Res `512²` Steps** | Min Tiny `19 px` Area | Transitions | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| **`384² → 512²` (`frac=0.40`, Gen 4C lock)** | `40% / 60%` | `138.5 / 229.0` | `3,072` | **`1,843`** (`71%` wall) | `10.7 px` | `1` | **#1 Safe Default** (`+1.05` Prim proven, zero shock!) |
| **`384² → 512²` (`frac=0.35`)** | `35% / 65%` | `138.5 / 229.0` | `2,998` | **`1,949`** (`75%` wall) | `10.7 px` | `1` | Good if `4k_drones`/`aot` need extra `512²` time |
| **`320² → 512²` (`frac=0.30`)** | `30% / 70%` | `~108 / 229.0` | `3,095` | **`2,167`** (`82%` wall!) | `7.4 px` | `1` | **Best Challenger (screen in `120 s`!)** — **`+324` MORE `512²` steps** than `384@0.40` with same total steps! |
| `320² → 448² → 512²` (`0.25/0.30/0.45`) | `25% / 30% / 45%` | `~108 / ~182 / 229.0` | `3,300` | `1,485` (`57%` wall) | `7.4 px` | `2` | **REJECT** — `-358` FEWER `512²` steps, 3-stage calib complexity, 2 `Local4DCorr` radius shifts (`±15%→10.7%→9.4%`)! |

**Recommendation:** Keep **`384² → 512²` (`frac=0.40`)** as the locked Gen 5 default; run a **single `120 s` screen** of **`320² → 512²` (`frac=0.30`)** (`--prog-res-size 320 --prog-res-frac 0.30` — **0 LOC change, already wired!**) verifying `SA-V` and `fred`/`aot` don't dip (`tiny_zoom` stays automatically gated to Stage 2!).

### 3.2 `T=8 → T=12` Clip-Length Curriculum Audit

- **Hard Cache Constraint (`data.py:265`, `train_manifest_v4.json`, `val_videos.json`):** Both `train_manifest_v4.json` and frozen `val_videos.json` store pre-packed **`T = 8`** memmap shards (`[N, 8, 512, 512, 3]`). True `T = 12` requires rebuilding memmap shards (`train_manifest_v5`) AND changes train vs frozen-val clip length (`12 vs 8`).
- **Iso-Time `600 s` Penalty:** Increasing `T = 8 → 12` increases `FlashAttention3D` tokens `1.5×` (`2.25×` quadratic attention FLOPs!) and linear/Hyena/CV tokens `1.5×` → `~1.55–1.65×` slower per step (`-36%` fewer steps in `600 s`!), which **dominates** any horizon benefit when evaluated on `T = 8` `val_videos.json`!
- **Verdict:** **REJECT `T=8 → T=12` for `600 s` `v4` iso-time training** (revisit only if a future `T=16` eval benchmark + `v5` long-clip cache is introduced). Instead, get **90% of `T=12`'s temporal-gap benefit INSIDE `T=8` at `0 ms` cost** via:
  - Existing `anchor_swap_prob=0.30`, `temporal_stride_prob=0.25` (`[0,2,4,6,7,5,3,1]` `2×` jump), `temporal_reverse_prob=0.25`, PLUS `R5-1`'s `occ_max_frames=4` (`1..4` consecutive missing frames = up to `5`-frame occlusion jump + reappearance inside `T=8`!).

### 3.3 Multi-Epoch Regularization & `v4_balanced_hard` at `3,800` Steps

With `@sys-perf-architect`'s Gen 5 `-25..-40 ms/step` speedups, `CorrHyena-4D` will reach **`~3,600–3,800` steps (`~115k–122k` clips = `2.5` full epochs)** in `600.0 s`:
1. **Repeat-Cap Scaling (`data.py:832`):** At `3,100` steps, `v4_balanced_hard` caps tail domains (`davis2017`, `lvos_v2`, `dancetrack`, `xsvid_v2`, `fred`, `aot`) at `4.96×`. At `3,800` steps, those reach **`6.08×`** (`mosev2` hits `5.00×`). That is **safe** once `R5-1` + `R5-2` + `R5-4` are active (every repeat gets distinct Evil-Twin motion, 3-Way occlusion, and illumination drift!); optionally bump `ref_budget_clips` from `100_000 → 120_000` only if `gen4c_1` shows any late val-loss upturn on tail domains.
2. **Stochastic Depth (`drop_path`):** Gated directly on Gen 4C's live `gen4c_5_corr4d_1to3_nv25_dp05` (`drop_path=0.05` vs `0.0`) result! Adopt `0.05` for `600 s` Gen 5 if `gen4c_5` beats `gen4c_1` on Primary or Custom Val (keep `0.0` on `120 s` screens).
3. **Power-EMA & Cooldown Lock:** Keep `ema_power_sigmas="0.025,0.050,0.085"`, `wsd_decay_frac=0.22` (`1-sqrt`, `min_lr_ratio=0.02`), `aug_cooldown_frac=0.25`, `occ_cooldown_floor=0.35`, `empty_logit_cooldown_floor=0.25`, `fp8_bf16_cooldown_frac=0.10`, and `zclip=True`.

---

## 4. Recommended Gen 5 `R5` Verification Matrix (`6 × 120 s` Gate → Locked `R5` Full `600 s`)

Before stacking all 4 `R5` upgrades onto Gen 5's `600 s` architecture showdown (`CorrHyena-4D v2`, `CorrHymba-4D`, `CorrDeltaGrid v3`), run a surgical **`6 × 120.0 s` leave-one-in / stacked screen** on `corr4d_1792_l12_1to3_2d1d` (`MXFP8`, `normuon_v25+conv+polar`, `R4*` baseline = `0.4253 / 0.6671`):

| Run | Delta vs Locked `R4*` (`g4b_5`) | Pass Gate (vs `g4b_5` `0.4253 / 0.6671`) |
|---|---|---|
| `g5r_0_r4star_ctrl` | Exact `R4*` + `--occ-gate-sweep 0.35,0.45,0.50,0.55,0.65` | Baseline anchor + free optimal `occ_gate_thresh` curve |
| `g5r_1_occ_v2` | `+ R5-1` (`occ_aug_mode=v2_3way`, `occ_aug_prob=0.40`, `occ_max_frames=4`) | `SA-V >= +1.0` & `SA-V absRec > 20%` with CustM `>= -0.3` |
| `g5r_2_evil_twin` | `+ R5-2` (`hard_distractor_prob=0.25`, `copy_paste_prob=0.20`) | `LVOS / reapJ / mosev2 / dancetrack` up, Prim `>= +0.4` |
| `g5r_3_vosloss_v23` | `+ R5-3` (Error-Ordered Lovász 1-line fix + `bd_tversky=0.25`) | Both Prim & CustM strictly up (`>= +0.3`), `gc%` stable |
| `g5r_4_cv_aux_photo` | `+ R5-4` (`corr_aux=0.15→0.05` + `per_frame_photo=0.40` + `blur=0.15`) | `reapJ` & `temporal_drift` improved, `step_ms` `<= +1 ms` |
| `g5r_5_r5_full_stack` | **All passing `R5-1..4` stacked** (+ optional `g5r_6` testing `prog_res=320@0.30`) | **Target `>= 0.445` Prim / `>= 0.680` CustM in `120 s`!** |

### Cross-Council Synergies (Zero Duplication)
- **With `@arch-critic` (`docs/gen5_corr_arch_spec.md`):** Feeding `AllPairsAnchorCostVolume`'s `[max_sim.mean/max, p_warp.max]` directly into `occ_head` (2-scalar concat!) pairs multiplicatively with **`R5-1`** (`occ_aug v2`) to push `SA-V` absent recall from `12%` → `45%+`! And `CorrHyena-4D v2`'s mid-trunk semantic cost volume plugs straight into **`R5-4`** (`corr_aux_weight`)!
- **With `@sys-perf-architect` (`docs/gen5_corr_speed_spec.md`):** If `AllPairsAnchorCostVolume` moves to a Flash-style fused kernel that avoids materializing `(B, T, N, N)`, **`R5-4`** degrades cleanly to `L_cv_fwd` on the already-returned `p_warp[..., 0]` (`0.03 ms`, zero HBM matrix!) — or computes `A_{0→t}^T y_t` in a second tiled pass over `(B, T-1, N, C)` (`~0.1 ms`, zero `N×N` HBM!).
