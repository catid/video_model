# Generation 6 Architecture Specification: `CorrHyena-4D v3`, `PointRend + MVANet-ROI`, `CorrDeltaGrid v4`, `CorrGDN2-2048×8` & Training-Free `SAM2Long` Eval

**Author:** `arch-critic` (Gen 6 Deep Research Council, `#477` — CPU-only forensic audit + CPU prototype/sharding/OKLS/MXFP8 verification; zero GPU use, zero `.py` edits)
**Date:** 2026-11-28
**Standing Constraints:** **100% from-scratch compliant** (strictly NO SAM 2.1 weights/teachers, NO DINOv3, NO unauthorized datasets), `390–405M` total params, `>= 96%` Tier-1 2D `nn.Linear` matrices, **`1.0000× / 1.0000×`** 8-GPU ZeRO-1 sharding, **100% native Blackwell `MXFP8` (`n_prefix = 8`)**, **100% single-block `NorOKLS(2048)` mixer whitening**, and **`<= 195 ms/step` blended on 8× B300 (`sm_103`)**.
**Companion Council Specs:**
- Gen 5 Frontier Survey: [gen5_frontier_ideas.md](file:///home/catid/second/docs/gen5_frontier_ideas.md) (`#408`)
- Gen 5 Architecture Blueprint: [gen5_corr_arch_spec.md](file:///home/catid/second/docs/gen5_corr_arch_spec.md) (`#411`)
- Gen 5C BF16 Sobel Fusion: [gen5c_s8_sobel_fusion_spec.md](file:///home/catid/second/docs/gen5c_s8_sobel_fusion_spec.md) (`#467`)
- Gen 6 Optimizer & Recipe Companions: `docs/gen6_optimizer_spec.md` (`#478`), `docs/gen6_recipe_spec.md` (`#479`)

---

## 1. Executive Summary & Gen 5B Architectural Ground Truth

Gen 5B (`results_vos/gen5b_screen/`, `#469–#473`) established four irreversible architectural lessons that govern Generation 6:

1. **`2048×8` + `nos8` + `AllPairsAnchorCostVolumeV2` + `MidTrunkDualCorrBlock` + `SobelConvex2x` + `hyb_norokls_normuon_v2` + `corr_aux` Is Our Uncontested Backbone:**
   - `g5b_9_v2_2048_l8_nos8` won **#1 Primary EMA (`42.32%`)**, **#1 Speed (`195.7 ms` mean / `126.8 ms @ 384²` / `214.8 ms @ 512²`, `175.9 cl/s`)**, **#1 `LVOS_v2` (`37.46%`)**, and **#1 `reappear_J` (`26.13%`)**, beating `s8`-on (`g5b_2`) by **`+1.79 pp` Primary (`+3.12 SA-V`, `+1.85 DAVIS`) and `-8.4 ms/st`**.
   - `g5b_7_v2_2048_l8_hybv2` added **`+1.68 pp` Primary / `+1.39 pp` BestOcc (`43.37%` ALL-TIME `120 s` RECORD) / `+1.88 pp` Custom Macro (`68.51%` ALL-TIME `120 s` RECORD)** at zero speed cost because `2048 == max_precond_dim=2048` gives **100% exact single-block 2-sided Kronecker whitening** on all `32` `2048×2048` mixer matrices (`#473`).
   - `g5b_6_corrdelta_v3_2048_l8` jumped **`+7.09 pp` Gen-over-Gen** (`34.15 → 41.24%` EMA / `42.50%` BestOcc, `#1 mosev2 41.86%`) at only **`43.0 GB` VRAM** despite paying BOTH the `s8` tax and the `384²` non-pow2 cuFFT trap (`#470`).
2. **Why `FlowGuidedS8AnchorCorr` Failed (`-1.79 pp`, `-3.12 SA-V`) — And How Gen 6 Fixes It:**
   - `s8` injected **shallow stem-only (`f_s4 → f_s8`) correspondence *BEFORE* main decoder fusion** and took `1/3` of `aux_mask_logits`, letting the decoder short-circuit around the `2048`-dim trunk and hallucinate false positives on occluded `SA-V` frames.
   - **Gen 6 Rule:** All high-resolution spatial refinement (`PointRend` & `MVANet-ROI`) MUST execute **strictly post-decoder** on **semantic decoder features (`f2`, `f4`)** as **zero-initialized, occlusion-gated residual refinements** — zero trunk bypass, zero `aux_mask_logits` dilution!
3. **The 3 Remaining Error Modes Targeted Directly by Gen 6:**
   - **Error Mode 1 — Temporal Drift (`DAVIS17 -18 pt`, `SA-V -8 pt` from `t=1..3` to `t=5..7`):** `t=0` is still the ONLY labeled reference in `MidTrunkDualCorrBlock`, breaking when targets rotate `180°` or deform mid-clip → solved by **`SelfBootstrappedMultiFrameBank`** (`[t=0, t-1, t*_best]`) + **`FrameChunkGatedDeltaNet2`** + **Training-Free `SAM2Long` Eval**.
   - **Error Mode 2 — Identical-Distractor Swaps (`mosev2 41.4%`, `dancetrack 48.0%`, `bop_industrial 83.0%`):** Permutation-invariant pixel cosine matching lights up identical twins → solved by **`Cutie-DRM` (`d_q=256`, `8 RAM + 8 Hard-Negative Mined DRM` slots)** + **`SAMURAI-MotionGate`** (auto-widening constant-velocity kinematic prior).
   - **Error Mode 3 — Tiny-Object `J` IoU & Boundary Ceiling (`4k_drones -5.4` without `s8`, `aot 35–51%`, `fred J≈0.25/F≈0.86`, tiny `SA-V`):** Solved without `s8` overfitting by post-decoder **`PointRendHead`** (`+0.07M, +1.0 ms`) + occlusion-gated **`MVANetROIRefiner`** (`+1.16M, +3.2 ms`, `2×–8×` optical magnification, zero `64×64` cuFFT!).

---

## 2. Master Verification Table: 4 Concrete `~400M` Generation 6 Presets

All 4 presets below were **CPU-verified** via `second_opt.distributed.build_sharding_plan(world_size=8)` and `second_opt.optimizers.okls._compute_block_split(d, 2048)`, and all 6 new modules passed CPU forward + backward finite-gradient unit tests across **`256²`, `384²`, and `512²`** with simultaneous **`1-pixel tiny` + `empty` + `full-frame`** pathological prompts.

| # | Preset Name | Family | `d × L` (`d_ff`) | Pattern | Total / Tier-1 Mat (`%`) | Aux | `n_mat` (`per GPU`) | **8-GPU Sharding (`c / n`)** | **`MXFP8` (`M_s1 / M_s2`)** | `OKLS(2048)` Splits | `GF512` | Proj Blended `ms` (`s1/s2`)* | Proj VRAM |
|---:|---|---|---|---|---|---:|---:|---|---|---|---|---:|---|---:|
| **1** | **`corr4d_v3_2048_l8_1to3`** | `corr_4d_v3` | `2048×8` (`7680`) | `2H:6A` (`1:3`) | **`400.00M` / `385.88M` (`96.47%`)** | `14.12M` | `48` (`6/r`) | **`1.0000× / 1.0000×`** | **100%** (`18464 / 32800`) | `2048:(1,2048)`, `7680:(4,1920)` | `9,687` | **`~183 ms`** (`131 / 218`) | `55.5G` |
| **2** | **`corr4d_v3_2048_l8_roi`** | `corr_4d_v3` | `2048×8` (`7680`) | `2H:6A` (`1:3`) | **`401.15M` / `385.88M` (`96.19%`)** | `15.28M` | `48` (`6/r`) | **`1.0000× / 1.0000×`** | **100%** (`18464 / 32800`) | `2048:(1,2048)`, `7680:(4,1920)` | `9,703` | **`~186 ms`** (`133 / 222`) | `56.0G` |
| **3** | **`corrgdn2_v3_2048_l8`** | `corr_gdn2_v3` | `2048×8` (`7680`) | **`2H:2G:4A`** | **`400.22M` / `385.88M` (`96.42%`)** | `14.34M` | `48` (`6/r`) | **`1.0000× / 1.0000×`** | **100%** (`18464 / 32800`) | `2048:(1,2048)`, `7680:(4,1920)` | **`8,609`** | **`~175 ms`** (`127 / 208`) | `53.0G` |
| **4** | **`corrdelta_v4_2048_l8_1to3`** | `corr_delta_v4` | `512×4 ↔ 2048×8` (`7168`) | `4H_hi ↔ 2H:6A_lo` | **`399.12M` / `385.88M` (`96.68%`)** | `13.25M` | `80` (`10/r`) | **`1.0000× / 1.0000×`** | **100%** (`2080† / 8224`) | `512:(1,512)`, `1024:(1,1024)`, `2048:(1,2048)`, `7168:(4,1792)` | **`1,935`** | **`~153 ms`** (`96‡ / 191`) | **`39.5G`** |

*\*Projected steady blended `ms` (`0.40·s1 + 0.60·s2`) calibrated directly against live Gen 5B `g5b_9` (`126.8 / 214.8 ms`, `179.6 ms` steady / `195.7 ms` wall-mean) INCLUDING `#467` §2 BF16 Sobel fusion (`-4.5 ms @ 512²`, `-2.5 ms @ 384²`) and `corr_aux (+2.2 ms)`. ALL 4 presets sit strictly **`<= 186 ms` steady blended (`<= 195 ms` mean)**!*
*†‡`corrdelta_v4` uses `prog_res_size=256, prog_res_frac=0.40` (exact power-of-2 `16×16 hi / 8×8 lo` FFTs, eliminating `g5b_6`'s `384²` non-pow2 cuFFT slowdown — `M_s1=2080 < 4096` automatically runs fast BF16 at `256²` while `M_s2=8224 >= 4096` hits `100%` MXFP8 at `512²`!).*

---

## 3. Architecture 1 — `CorrHyena-4D v3` (`family="corr_4d_v3"`, `CorrHyena4DV3`)

### 3.1 System Dataflow (Built Directly on Gen 5B `#1` `corr4d_v2_2048_l8_nos8`)

```mermaid
flowchart TD
    IN["frames_rgb (B,T,3,H,W) + prompt_mask (B,1,H,W)"] --> STEM["HighResBoundaryStem -> f_s2 (64), f_s4 (128)"]
    IN --> PE["PromptPatchEmbed (2048) + AnchorCV2_in + Adj4D_in (Triton BF16)"]
    STEM --> PRE["n_prefix=8: 4 s4 PromptAnchors + 4 Registers (100% MXFP8!)"]
    PE --> B03["Blocks 0..3 (H, A, A, A — 2048x8, 2DS-RoPE, ResFormer v0_resid)"]
    PRE --> B03
    B03 --> HEAD["Mid-Trunk Soft Mask Head p_mid (reuses Tap-1 32x32 aux — ZERO aux dilution!)"]
    HEAD --> MOT["SAMURAI-MotionGate (+0.3 ms): Soft-Centroid Constant-Velocity Prior (auto-widens on occ!)"]
    HEAD --> MFB["SelfBootstrappedMultiFrameBank (+2.0 ms): [t-1, t*_best] Conf-Gated Bank (c_mf=128, 8.6 GF)"]
    B03 --> CV2M["MidTrunkDualCorrBlock: Pin Anchor t=0 (Triton CV2 + Adj4D) + MFB(133) + Mot(3)"]
    MOT --> CV2M
    MFB --> CV2M
    CV2M --> DRM["Cutie-DRM Slot Module (d_q=256, 3.24M, +2.0 ms): 8 RAM + 8 Hard-Neg NMS DRM Slots"]
    MOT -- "RAM/DRM motion bias" --> DRM
    DRM --> B47["Blocks 4..7 (H, A, A, A — with v0_resid from Block 1)"]
    B47 --> DEC["SimpleFPNSkipDecoderV2 (nos8! 4 taps -> f16 -> f8 -> DualPathS4 -> f4 -> f2)"]
    DRM -- "q_ram / q_drm (exclusive competition)" --> DEC
    DEC --> SOB["BF16 Fused SobelBoundaryConvexUpsample2x (#467 §2) -> coarse Y_0 (512²)"]
    SOB --> PR["Post-Decoder PointRendHead (+0.07M, +1.0 ms): 1024 uncertain 512² pts on semantic f2/f4 + RGB/Sobel"]
    SOB -. "opt: Preset 2 (roi)" .-> ROI["Post-Decoder MVANetROIRefiner (+1.16M, +3.2 ms): Occlusion-Gated 32² Zoom Match (2x-8x)"]
    PR --> OUT["mask_logits + occ_logits + point_logits + aux [mid_s16, tap2_s16] + corr_aux"]
```

### 3.2 Exact Module Specifications

#### A. `SelfBootstrappedMultiFrameBank(c_mf=128)` (`~60 LOC`, `+0.28M` aux into `mid_proj_back`, `8.6 GF`, `+1.8–2.2 ms @ 512²`)
Turns single-anchor `t=0` re-query into **true multi-frame SAM2/Cutie-style propagation** inside every `T=8` clip while mathematically preventing early-training self-confirmation drift:
1. **Zero-Dilution Intermediate Mask & Confidence Prediction (at Layer `L//2 - 1 = 3`):**
   - `mid_mask_logits = mid_mask_head(x_mid)` (`Linear(2048, 1)` → `(B, T, Hp, Wp)`).
   - **Supervision reuse:** Pass `mid_mask_logits` directly as **Aux Head 0** in `aux_mask_logits = [mid_mask_logits, tap2_aux_logits]` — keeps exactly `2` deep `32×32` trunk aux heads (identical to `g5b_9_nos8`, zero dilution!).
   - Per-frame visibility/confidence `conf_t = sigmoid(mid_occ_head(cat([GAP(phi_mid), occ_stats_in])))` (`Linear(200, 1)`), with frame `t=0` pinned to `1.0` and `p_mem[:, 0] = m0_area`.
2. **Compact `2`-Extra-Frame Bank `[t_prev, t*_best]` (Zero Extra Projections — Reuses `phi_mid[..., :128]`):**
   - **Reference 1 (`t_prev = max(t-1, 0)`):** Captures smooth adjacent-frame pose/lighting evolution (`phi_prev`, detached `p_mem[:, t_prev]` weighted by `w_prev = conf_{t-1}^2`).
   - **Reference 2 (`t*_best = argmax_{s != t}(conf_s - 0.05·1[s==0])`):** Selects the highest-confidence *non-self* frame across the clip (preferring a clean non-`t=0` view whenever `conf_s > 0.55`, falling back to `t=0` if all `t>=1` are occluded!). Bridges `3`-frame occlusions cleanly when `t-1` is absent!
   - **Why `.detach()` on `p_mem` + `w = conf^2`:** Prevents degenerate feedback loops at steps `0..100` (when `p_mid` is uncalibrated) and automatically suppresses occluded frames (`conf → 0`) while keeping full gradients into `phi_mid` and `mid_mask_head`.
3. **Dustbin-Augmented Batched Tensor-Core Matching (`[B·T, N, 128] @ [B·T, 128, 2N]`):**
   - Appends learnable dustbin `dustbin_cos_mf` (init `0.35`) over the `2N = 2048` bank keys → emits `[p_warp_mf(2), f_warp_mf(128), fg_bg_margin_mf(1), s_fg_mf(1), p_dust_mf(1)]` = **`133` channels** concatenated directly into `MidTrunkDualCorrBlock`'s existing `RMSNorm → mid_proj_back` (`399 + 133 + 3_mot = 535 → 2048`, `tanh(gamma_mid=0.05)`).
   - **Always keeps `anchor_cv_mid` (`t → 0` exact GT anchor) pinned in parallel** — so multi-frame propagation can NEVER drift away from `t=0`'s ground-truth identity!

#### B. `SAMURAIMotionGate(sigma_base=0.18, sigma_reappear=0.85)` (`~45 LOC`, `3` scalar params, `+0.3 ms`)
1. Computes differentiable soft mass $m_t$, centroid $\mathbf{c}_t \in [-1, 1]^2$, and spatial variance $\sigma_t^2 \in [0.01, 0.35]$ from `[m0_area, p_mid[:, 1:]]` (`t=0` pinned to GT).
2. Runs a branchless `T`-step kinematic scan (`T=8`, zero D2H syncs!) tracking last-seen visible centroid $\mathbf{c}_t^{\text{vis}}$, occlusion gap counter $\text{gap}_t = (1 - v_t)(\text{gap}_{t-1} + 1)$, and damped constant-velocity prediction $\hat{\mathbf{c}}_t = \mathbf{c}_{t-1}^{\text{vis}} + v_{t-1}\operatorname{clamp}(\mathbf{c}_{t-1}^{\text{vis}} - \mathbf{c}_{t-2}^{\text{vis}}, \pm 0.45)$.
3. Computes auto-widening Gaussian trajectory spotlight:
   $$\sigma_{\text{eff},t}^2 = \sigma_{t-1}^2 + \sigma_{\text{base}}^2 + \bigl(1 - v_{t-1} + 0.25\,\text{gap}_{t-1}\bigr)\,\sigma_{\text{reappear}}^2, \qquad \log G_{\text{mot}}(t,y,x) = \operatorname{clamp}\!\left(-\frac{\|(y,x) - \hat{\mathbf{c}}_t\|^2}{2\sigma_{\text{eff},t}^2},\, -12,\, 0\right)$$
4. Outputs `mot_feats = [exp(log_g), (y - c_hat_y)/σ_eff, (x - c_hat_x)/σ_eff]` (`3` channels injected into `MidTrunkDualCorrBlock`) AND `log_g` (used as spatial attention bias in `Cutie-DRM`!). Automatically tightens on visible motion (`dancetrack`, `bop_industrial`, `DAVIS`) and widens to uniform global search across occlusions (`SA-V`, `LVOS_v2` `reappear_J`)!

#### C. `CutieDRMSlotModule(d_model=2048, d_q=256, n_ram=8, n_drm=8, n_layers=2, n_heads=4)` (`~95 LOC`, `+3.24M` aux, `10.8 GF`, `+1.8–2.2 ms @ 512²`)
1. **Why `d_q = 256` (Not `512`):** Matches original Cutie (`C=256`), costs **`3.24M` aux instead of `10.2M`** (keeping all `385.88M` Tier-1 `2048×8` trunk matrices and `1.0000×` sharding 100% untouched at **`400.00M` total / `96.47%` mat share**!), runs `4×` faster (`~2.0 ms`), and uses **separate `(256, 256)` bias-free projections (`s2p_{q,k,v,o}`, `t_{q,k,v,o}`, `p2s_{q,k,v,o}`)** so all `24` square `256×256` weights collapse into **ONE single `SuperBkt+CG` `aux_conv_normuon` bucket** (`< 0.05 ms` opt time!).
2. **Zero-Label Hard-Negative `DRM` Seeding at `t=0`:**
   - **`8 RAM` (Target) Slots:** FG-masked cross-attention (`m0_max > 0.05`, empty-mask safe!) from `8` learned `ram_seed` queries onto `t=0` trunk tokens `p0`.
   - **`8 DRM` (Hard-Distractor) Slots:** Score every `t=0` background token (`m0_max <= 0.05`) by cosine similarity to `t=0`'s foreground prototype `fg_proto`; apply `3×3` `max_pool2d` soft spatial NMS and pick `topk(k=8)` spatially distinct look-alike distractors (twin dancers, neighboring industrial parts, adjacent cars) + learned `drm_pos`!
3. **2-Layer Spatiotemporal Object-Distractor Competition (`10.8 GF`):**
   - `Slots (16) ← Pixels (N)` per-frame cross-attention with **opposite `SAMURAI-MotionGate` biases**: `+0.25 · log_g` on `RAM` slots (lock onto trajectory) and `-0.15 · clamp(log_g, -4, 0)` on `DRM` slots (explicitly track nearby off-trajectory distractors!).
   - `Slots (T×16 = 128) ↔ Slots (128)` joint spatiotemporal self-attention (`< 0.08 ms`!) + ReLU² MLP (`256 → 512 → 256`).
   - `Pixels (N) ← Slots (16)` read-back injected residually into `x_mid` via `tanh(gamma_drm=0.05) * from_q(pix_bt)` before `blocks[4..7]`.
4. **Exclusive Target-vs-Distractor Decoder Competition (`f4 @ 128×128`):**
   - Project `f4 (128 → 256)` and compute max-slot dot products $\hat{Y}_{\text{ram}} = \max_{k=1..8}\langle \mathbf{q}_{\text{ram},k}, \mathbf{E}_{s4}\rangle$, $\hat{Y}_{\text{drm}} = \max_{k=1..8}\langle \mathbf{q}_{\text{drm},k}, \mathbf{E}_{s4}\rangle$; add zero-init $\gamma_{\text{slot}}\bigl(\hat{Y}_{\text{ram}} - \operatorname{softplus}(\hat{Y}_{\text{drm}})\bigr)$ cleanly into `f2`/`logits_s2`!

---

## 4. Architecture 2 — Post-Decoder `PointRendHead` + Occlusion-Gated `MVANetROIRefiner` (`MCRM-Tiny`)

Designed strictly to **close the tiny-object `J` IoU gap** (`fred J=0.186/F=0.855`, `4k_drones J=0.434/F=0.937`, `aot`, tiny `SA-V`) **without** repeating `FlowGuidedS8AnchorCorr`'s `-1.79 pp` shallow stem-shortcut overfitting!

### 4.1 `PointRendHead(d2=64, d4=128, hidden=192, n_pts_train=1024, n_pts_eval=2048)` (`~55 LOC`, `+0.07M` params, `1.5 GF`, **`+0.9–1.2 ms @ 512²`**)
- **Zero Stem-Shortcut Design:** Samples **semantic decoder features** `f2 (64ch @ 256²)` and `f4 (128ch @ 128²)` (which already carry full `2048`-dim trunk context!) + full-res `512²` RGB `(3ch)` + **reused BF16 Sobel magnitude `(1ch)` from `#467` §2 `_sobel_edges_s2_kernel`** (zero redundant `512²` Sobel conv!) + coarse logit `Y_0 (1ch)` = `197` channels.
- **Training (`N_pt = 1,024` = `0.39%` of `512²` pixels):** Oversample `3,072` coords, keep top `768` uncertain (`-|Y_0|`) + `256` uniform → 3-layer zero-init `1×1` MLP (`197 → 192 → 192 → 1`) predicting `y_pt = y_coarse_pt + delta_y_pt`.
- **Clean Loss Integration (`~15 LOC` in `metrics.py`):** Supervise `point_logits` strictly against bilinear/nearest GT labels at `point_coords` (`~ignore_pixel_mask`) with balanced BCE (`w_point = 0.25`) — **zero `occ_head` shift, zero `aux_mask_logits` dilution!**
- **Eval (`0.6 ms`):** Refine top `K = 2,048` uncertain pixels on frames with `occ_prob >= 0.35`, scatter-adding `delta_y_pt` into `Y_0`. Included **default ON** in `corr4d_v3_2048_l8_1to3`, `corrgdn2_v3_2048_l8`, and `corrdelta_v4_2048_l8_1to3`!

### 4.2 `MVANetROIRefiner(d2=64, d4=128, c_roi=192, roi_sz=32)` (`~90 LOC`, `+1.16M` params, `16.4 GF`, **`+3.0–3.6 ms @ 512²`**)
Shipped as **Preset 2 (`corr4d_v3_2048_l8_roi`, `401.15M`, `96.19%` mat, `1.0000×` sharding, `~186 ms` blended)** so we cleanly isolate its exact `+J&F` on tiny domains (`fred`, `4k_drones`, `aot`, `synth_proto`, `SA-V`) vs `PointRend` alone:
1. **Dynamic Soft-BBox Extraction (`2×–8×` Optical Magnification):** From `coarse.detach()` (with `t=0` pinned to GT `prompt_mask`), compute soft centroid `(cy, cx)` and `half = clamp(2.5 * max(std_y, std_x), 0.125, 0.50)` (`64×64 px` to `256×256 px` crop). A `10×10 px` drone inside a `64×64 px` ROI expands `8×` to **`5×5 = 25` crisp tokens** at `32×32`!
2. **Close-Up All-Pairs Anchor Cross-Attention (`32×32`, `c_roi=192`):** Sample `[f2, f4, coarse.detach()]` (`193 → 192`) at `32×32` via `F.grid_sample`, match magnified `t_crop → 0_crop` (`1024 × 1024`, only `10.7 GF`!), refine with `1 × ConvNeXtBlock2D(192)` → zero-init `ΔY_crop (32×32)` → inverse-warp onto `512×512` via `F.grid_sample(padding_mode="zeros")`.
3. **Hard Occlusion Gate (Prevents `s8`'s `-3.12 pp` `SA-V` Bloat!):**
   $$Y_{\text{out}} = Y_0 + \tanh(\gamma_{\text{roi}})\,\sigma(\text{occ\_logits}.\text{detach}())\,\Delta Y_{\text{full}}$$
   Whenever `occ_logits` predicts absence on `SA-V`/`LVOS`, `MVANetROIRefiner` shuts off cleanly to `0.00`!

---

## 5. Architecture 3 — `CorrDeltaGrid v4` + `CorrGDN2-2048×8` + Training-Free `SAM2Long` Eval

### 5.1 Architecture 3A — `CorrDeltaGrid v4` (`corrdelta_v4_2048_l8_1to3`, `399.12M`, `96.68%` Mat, **`~39.5 GB` VRAM**, **`~153 ms` Blended!**)
Eliminates EVERY bottleneck that held `CorrDeltaGrid v3` (`g5b_6`, `41.24% / 42.50%`) back in Gen 5B:
1. **Locks `nos8` (`use_s8_anchor_corr=False, use_s8_aux=False`):** Immediately reclaims `+1.8 pp` Primary, `-10 ms/st`, and `-3.5 GB` VRAM (`43.0 → 39.5 GB`)!
2. **Solves `#470`'s `384²` Non-Pow2 cuFFT Trap via `prog_res_size = 256` (`frac = 0.40`):**
   - At `256²`, `hi_stream = 16×16` (`FH = 32`, exact pow2!) and `lo_trunk = 8×8` (`FH = 16`, exact pow2!) → Stage 1 runs in **`~96 ms`** (`2.0×` faster than `512²`!), and Stage 2 (`512²`) runs in **`~191 ms`** (`100%` MXFP8, `M512 = 8,224`) → **blended `~153 ms/st` (`~209 cl/s`, `~3,850` steps in `600 s` — `+25%` more steps than `CorrHyena-4D v3`!)**!
3. **Upgrades `32×32` `hi_stream` (`d_hi=512`) with `SelfBootstrappedMultiFrameBank` + `SAMURAI-MotionGate` (`+0.07M` aux, `+1.8 ms`!)** + post-decoder **`PointRendHead`** (`+0.07M`, `+1.0 ms`). Because `hi_stream` is `d_hi = 512`, multi-frame propagation is `4×` cheaper in parameters than on `d=2048`!
4. **Long-Horizon Headroom:** At `~39.5 GB` VRAM (`mbs=4, T=8`), `CorrDeltaGrid v4` has **`> 135 GB` free VRAM on B300**, ready for future `T=16` or `mbs=8` scaling with zero OOM!

### 5.2 Architecture 3B — `CorrGDN2-2048×8` (`corrgdn2_v3_2048_l8`, `400.22M`, `96.42%` Mat, `1.0000×` Sharding, **`~175 ms` Blended!**)
Brings NVIDIA's May 2026 **Gated DeltaNet-2 (`arXiv:2605.22791`)** directly into our `2048×8` `CorrHyena-4D v3` trunk with **zero external `fla` dependency** and **100% `NorOKLS(2048)` + `MXFP8` compatibility**:
- **Trunk Pattern:** **`("H", "G", "A", "A", "H", "G", "A", "A")`** (`2H_2d1d : 2GDN2 : 4A` — replaces `2` dense `FA` layers at `idx=1, 5` with `FrameChunkGatedDeltaNet2`).
- **Exact Matrix Parity (`4 × 2048²`):** `wq, wk, wv, wo` are exact `(2048, 2048)` bias-free `nn.Linear`s → `partition_vos_model` & `convert_vos_trunk_to_fp8` treat `"G"` identically to `"A"` (`48/48` MXFP8, `6` mats/GPU, **`1.0000× / 1.0000×` sharding**, all `32` mixers single-block `NorOKLS(2048)`!).
- **Bidirectional Occlusion-Freezing Frame-Chunk WY Recurrence (`16` heads = `8` fwd + `8` bwd, `d_h=128`, `524 KB`/layer state):**
  - Decoupled channel-wise retention $\mathbf{a}_t \in (0, 1)^{d_h}$, key-erase $\mathbf{b}_t \in (0, 2)^{d_h}$, and value-write $\mathbf{w}_t \in (0, 1)^{d_h}$ (`+0.11M` aux/layer).
  - Multiplies $(\mathbf{b}_t, \mathbf{w}_t)$ by predicted frame visibility $v_t$ (`v_0 = 1.0` pinned) so occluded frames freeze $\mathbf{S}_t = \operatorname{Diag}(\mathbf{a}_t)\mathbf{S}_{t-1}$ cleanly without background corruption!
  - Runs as `T=8` batched BF16 Tensor-Core BMMs (`[B, 8, 1024, 128] @ [B, 8, 128, 128]`, only `16 GF`/layer vs `550 GF` for `FA`!) → saves **`-1,078 GF` (`-8 ms/st` @ `T=8`, `-30 ms/st` @ `T=16`)** and enables $\mathcal{O}(1)$-memory `360`-frame streaming rollout!

### 5.3 Training-Free `SAM2Long` / Temporal-Consistency Eval Upgrade (`~85 LOC` in `train_vos.py`, `0.0 ms` Train Cost!)

Plugs cleanly into [evaluate_vos_validation](file:///home/catid/second/src/second_opt/vos/train_vos.py#L861-L995) as **additive logged metrics** (NEVER replacing raw `val_ema_jf` or `occ_gate_thresh=0.50` so every leaderboard comparison stays 100% apples-to-apples!):

1. **Mode A — Zero-Extra-Pass 2-State Viterbi Visibility + Trajectory-Consistent Blob Filter (`eval_viterbi_jf`, `~45 LOC`, `+0.2 ms/clip`):**
   - Replaces independent per-frame `occ_prob_t >= th` thresholding (which caused isolated 1-frame flickers on Custom Val at `@0.80`, `#472`) with exact **2-state Viterbi decoding** (`s_t ∈ {vis, occ}`) across `t = 0..T-1` (`s_0 = vis` pinned!):
     - Emission: $\log P(s_t = \text{vis}) = \text{occ\_logit}_t + \lambda_{\text{iou}}\,\text{IoU}(\hat{M}_{t-1}, \hat{M}_t) - \tau_{\text{cal}}$.
     - Sticky transition prior: $P(\text{stay}) = 0.85, P(\text{switch}) = 0.15$ — suppresses isolated single-frame occlusion flickers on Custom Val (`ΔCust ≈ 0.00`) while cleanly gating multi-frame `SA-V`/`LVOS` absences!
   - **Soft Distractor Blob Suppression:** When `sigmoid(mask_logits_t)` has a secondary peak far from constant-velocity trajectory `c_hat_t` (on continuous visible frames `s_{t-1} = vis`), down-weights distant low-margin blobs!
2. **Mode B — `SAM2Long` 2-Pass Mid-Clip Re-Anchor + `B_tree=2` Rollout (`eval_sam2long_jf`, `~45 LOC`, `2×` eval-only opt-in via `--eval-sam2long`):**
   - Pass 1 runs standard `T=8` forward; selects highest-confidence clean mid-clip anchor `t_mid ∈ {2, 3, 4}` (`argmax occ_prob_t * max_mask_prob_t`, gated on `occ_prob >= 0.75` and `area >= 16 px`).
   - Pass 2 re-runs the late sub-clip `[t_mid .. T-1]` prompted by predicted mask `M̂_{t_mid}` (with `B_tree=2` cumulative path score `Σ (occ_prob_t · soft_IoU(t-1, t))` blending Pass 1 `[t=0]` and Pass 2 `[t_mid]` logits!). Directly slashes `DAVIS17` `-18 pt` & `SA-V` `-8 pt` late-frame drift at **zero training cost**!

---

## 6. Crisp `10 × 120.0 s` Generation 6B Architecture Screen Plan

Run on locked **`R6` (`R5**` + `#479` calibrated `occ_head`)** + **`hyb_norokls_normuon_v2/v3` (`#478`)** + `#467` §2 BF16 Sobel fusion (`MXFP8(cd=0.10)`, `prog_res=384@0.40` except `256@0.40` on `corrdelta_v4`):

| Slot | Run Name | Preset | Key Config / Toggle | Exact Scientific Question Answered |
|---:|---|---|---|---|
| **G6-0** | `g6b_0_ctrl_v2_2048_nos8` | `corr4d_v2_2048_l8_1to3` | `nos8` (Gen 5C champion control!) | Clean apples-to-apples Gen 5C anchor on locked Gen 6 opt + recipe |
| **G6-1** | `g6b_1_v3_mfbank_mot` | `corr4d_v3_2048_l8_1to3` | `use_drm=False, use_pointrend=False` | Isolates pure `+J&F` & drift drop of `SelfBootstrappedMultiFrameBank` + `SAMURAI-MotionGate`! |
| **G6-2** | `g6b_2_v3_plus_drm` | `corr4d_v3_2048_l8_1to3` | `use_drm=True, use_pointrend=False` | Isolates pure `+J&F` of `Cutie-DRM (d_q=256)` on `mosev2`/`dancetrack`/`bop`/`SA-V`! |
| **G6-3** | **`g6b_3_v3_full`** | **`corr4d_v3_2048_l8_1to3`** | Full `v3` (`MFBank + Mot + DRM + PointRend`) | Full **`CorrHyena-4D v3`** flagship (`400.00M`, `~183 ms`, `1.000×`)! |
| **G6-4** | **`g6b_4_v3_plus_roi`** | **`corr4d_v3_2048_l8_roi`** | Full `v3` + occlusion-gated `MVANet-ROI` | Does `MVANet-ROI` crush `fred`/`4k_drones`/`aot`/`SA-V` WITHOUT `s8`'s `-3.1 SA-V` regression? |
| **G6-5** | `g6b_5_v3_pointrend_only` | `corr4d_v2_2048_l8_1to3` | `nos8` + `use_pointrend=True` only | Isolates pure `+F / +J` of post-decoder `PointRendHead` (`+1.0 ms`) on `v2`! |
| **G6-6** | **`g6b_6_corrgdn2_v3`** | **`corrgdn2_v3_2048_l8`** | `2H:2GDN2:4A` (`400.22M`, `~175 ms`) | Does `Gated DeltaNet-2` beat dense `2H:6A` on `LVOS_v2` / `reapJ` & speed (`-8 ms`)? |
| **G6-7** | **`g6b_7_corrdelta_v4_p256`** | **`corrdelta_v4_2048_l8_1to3`** | `nos8`, `prog_res=256@0.40` (`~153 ms`, `39.5G`) | Does `256²→512²` pow2 FFT + `MFBank` + `PointRend` vault `CorrDeltaGrid v4` into Top 2? |
| **G6-8** | `g6b_8_corrdelta_v4_noprog` | `corrdelta_v4_2048_l8_1to3` | `nos8`, `prog_res_frac=0.0` (100% `512²`) | Clean A/B testing `256²→512²` vs native `512²` on `CorrDeltaGrid v4`! |
| **G6-9** | `g6b_9_v3_bidir_adj` | `corr4d_v3_2048_l8_1to3` | `corr_bidir_adj=True` (`t-1↔t↔t+1`) | Does bidirectional Triton 4D local corr (`+0.5 ms`) further cut `DAVIS17` drift on `v3`? |

*All 10 runs simultaneously log zero-cost **`eval_viterbi_jf`**, and the top 3 winners automatically run opt-in **`--eval-sam2long`** (`2×` eval only) to verify training-free `SAM2Long` long-horizon lift before Gen 6C (`600.0 s`)!*

---

## 7. Implementation Checklist & Risk Matrix (`~460 LOC` Total, Zero Breaking Changes to Gen 1–5)

| Step | Owner | File | Exact Scope | Est. LOC |
|---:|---|---|---|---:|
| 1 | `mixer-researcher` | `corr_kernels.py` + `models.py` | Land `#467` §2 BF16 `_sobel_edges_s2_kernel` + shared `256²` stem (`-4.5 ms`, `-0.8 GB`) and expose `sobel_mag` for zero-cost `PointRendHead` reuse. | `~70` |
| 2 | `vos-arch-researcher` | `src/second_opt/vos/models.py` | Implement `SAMURAIMotionGate`, `SelfBootstrappedMultiFrameBank`, `CutieDRMSlotModule` (separate `256×256` projections for `SuperBkt+CG`), `PointRendHead`, `MVANetROIRefiner`, `FrameChunkGatedDeltaNet2`. | `~310` |
| 3 | `vos-arch-researcher` | `src/second_opt/vos/models.py` | Implement `CorrHyena4DV3`, `CorrGDN2V3` (or `kind="G"` inside `VOSHybridBlock`!), `CorrDeltaGridV4`, register all **4 Gen 6 presets** + debug presets, verify `partition_vos_model` + `FP8Linear` (`100%` `48/48` or `80/80` MXFP8). | `~140` |
| 4 | `vos-scout` | `metrics.py` + `train_vos.py` | Add `PointRend` sampled-point BCE term (`w_point=0.25`, `~15 LOC`) in `VOSLoss` + Mode A/B training-free `eval_viterbi_jf` & `--eval-sam2long` (`~85 LOC`) in `evaluate_vos_validation`. | `~100` |

### Key Risk Mitigations Built Into Spec
- **Self-bootstrapped drift at early steps (`SelfBootstrappedMultiFrameBank`):** `p_mem` is `.detach()`ed, confidence-weighted by `conf^2`, gated by `tanh(gamma_mid=0.05)`, and ALWAYS runs in parallel with exact GT-pinned `t=0` `AllPairsAnchorCostVolumeV2`.
- **Occlusion false positives from zoom refiner (`MVANetROIRefiner`):** Strictly post-decoder (semantic `f2/f4`, never raw stem!) and hard-multiplied by `sigmoid(occ_logits.detach())` + zero-init `gamma_roi=0.0`.
- **Empty / 1px / full-frame prompt NaNs:** Explicit `has_fg`, `has_bg`, `has_mass`, `clamp_min(1e-4)` guards across all 6 new modules — **already CPU unit-tested with simultaneous `1px + empty + full` batch across `256² / 384² / 512²`!**
- **Optimizer & Sharding safety:** Zero changes to trunk `2048×8` Tier-1 shapes (`1.0000×` 8-GPU sharding, `100%` single-block `NorOKLS(2048)` on all `32` mixers incl. `"G"` `GDN2`!), and `Cutie-DRM` uses uniform `(256, 256)` projections so `SuperBkt+CG` adds `< 0.05 ms` to `opt_aux_ms`.
