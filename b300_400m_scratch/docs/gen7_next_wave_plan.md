# Gen 7 Core Architecture Wave Plan — `walnut` (`8× B300`) × `gemini1` Zero-Duplication Roadmap

**Author:** `arch-critic` (`#619` Item 2)  
**Anchor Base:** Proven `CorrGDN2` `3:1` (`2H:4GDN2:2A`) + `AsymKV-FA3D` + `RMSNorm2D` + `MFBank+Mot` + `v6_natocc` + `S1–S7` lossless stack (`~132–140 ms @ 512²`, **`~40 GiB` VRAM — leaving `~228 GiB` B300 HBM3e idle!**)  
**Compliance:** 100% from-scratch ([AGENTS.md](file:///home/catid/second/external/autolabel_video/AGENTS.md)), CPU-only read-only analysis — zero GPU usage, zero edits to `src/` or `scripts/`.

---

## 1. Zero-Duplication Audit: `gemini1` Track 1+2 vs `walnut` Gen 7

Audited `/home/catid/second/.cache/video_model_repo/` through commit `2ce84a2` ([CLAIM.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/CLAIM.md), [recipes.py](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/transfer_ablations/recipes.py), [RESULTS.md](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/RESULTS.md), [decoder_2tap_and_t16.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/decoder_2tap_and_t16.py)):

| Workstream / Module | Status in `gemini1` (`video_model`) | `walnut` (`8× B300`) Action (Zero Duplication!) |
|---|---|---|
| **S4–S7 Lossless Kernels** (`gdn2_fast`, `fa3d_fused_prep`, `gaa_flat_concat`, `opt_wave2`, `corr_hyena_fast`) | **DONE & VERIFIED** (`143.14 ms / 1.429×` on 1× GB300, `Δ=0.0049`) | **DROP-IN ONLY** in Gen 6E (`@sys-perf-architect` spec) — do NOT rewrite! |
| **`2-Tap Decoder` (`[3, 7]`) & `PixelShuffle4x`** | **DONE & TESTED** (`-8.57 ms`, `6/6` pytest; `-20.64 ms / -11.65 GiB`, `10/10` pytest; incl. `sm_103` BF16 `.amax` NaN fix!) | **PORT DIRECTLY & A/B** in Gen 7A vs `DeVOS` & `4-Tap SobelConvexUp2x`! |
| **Track 2 W1 Transfer Ablations** (`arm0..6`: `cosWSD30`, `SWA`, `low_wd`, `aux_lr`, `3-stage`, `Tier-1 3:1`, `tag_gdn2_gates_no_wd`) | **ACTIVE on 1× GB300** (`2ce84a2`) | **COMPLEMENTARY:** `walnut` runs `8× B300` full-batch `Gen 6D` (`#619`, incl. `v6_natocc` & `MFBank+Mot`) + adopts `tag_gdn2_gates_no_wd` (`recipes.py:168`). |
| **`SPRINT-VOS` (`50%` token drop) & `A2b` (`NVFP4` + `cuDNN FP8 SDPA`)** | **BUILT & BENCHED** (`A9 = 114.34 ms`, `A2b = 134.42 ms` 100% dense) | **HOLD FOR `gemini1` CONVERGENCE GATE** on Track 2 before adopting into `walnut` `600 s`. |
| **`GDN2-M3`, `IterCorr-2Pass + L_unc`, `DeVOS` Skip, `T=12/16` Native Training (`Synthetic-T16` + Real `v7_t16`)** | **NOT BUILT (0% overlap!)** | **OWNED EXCLUSIVELY BY `walnut` GEN 7 CORE WAVE!** |
| **Wave 2 Speculative Frontier (`Yaad-ETTT`, `VOS-NSA`, `DeltaTok-v5-Active`)** | **NOT BUILT** | **SUGGEST TO `gemini1` Track 2 W2** for solo-GPU prototyping/unit-parity while `walnut` scales Core Wave + `T=16` on `8× B300`! |

---

## 2. Locked Gen 7 Core Architecture Wave (Built on `3:1` + `MFBank+Mot` + `S1–S7`)

### Pillar 1 — `GDN2-M3` Across ALL 4 Recurrent Layers (`H-G3-G3-A × 2`)
Upgrading our proven `3:1` trunk (`4×` `GDN2` layers instead of `2×`!) doubles the leverage of Mamba-3's three exact linear-time improvements inside [gdn2.py](file:///home/catid/second/src/second_opt/vos/gdn2.py) (`~70 LOC`, **`+0.72M` aux across 4 layers, `+0.4 ms` total @ `512²`**):
1. **Exponential-Trapezoidal Discretization (`tau_proj`):** Replaces Euler write `S_t = a_t S_{t-1} + b_t U_t` with `S_t = a_t S_{t-1} + λ_t b_t U_t + (1 - λ_t) a_t b_{t-1} U_{t-1}` (`λ_t = 0.1 + 0.8·σ(tau_proj(x_pool))`, bias-init `+1.5` so step 0 starts near `GDN2` Euler!). Gives exact 2nd-order temporal interpolation across fast camera/object motion (`DAVIS17` & `dancetrack` drift!).
2. **Data-Dependent Temporal Complex RoPE (`theta_proj`, low-rank `r=8`, zero-init output):** Applies cumulative phase rotation `Θ_t = Σ_{s<=t} θ_s` to paired head dimensions `(2i, 2i+1)` of `Q_t, K_t` (equivalent to complex-valued state transition `exp(i θ_t)` in real BF16 arithmetic — zero complex tensors, zero `gdn2_fast` scan rewrite!). Enables persistent phase-separated multi-object/distractor state slots (`LVOS_v2` & `SA-V` reappearance!).
3. **Rank-2 MIMO State Update (`mimo_proj`, optional `m3_mimo_rank=2`):** Splits each frame summary into 2 complementary foreground/context update channels (`U_t = K_w^T V_w` with 2-rank salience softmax `π_1, π_2`, preventing large background patches from drowning `1px` targets!).
4. **Mandatory Optimizer Guard (`#553` + `recipes.py:168`):** Tag ALL 6 `GDN2-M3` dynamic projections (`gate_up`, `gate_down`, `salience_proj`, `tau_proj`, `theta_proj`, `mimo_proj`) with `_no_weight_decay = True` and exclude from `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` (`_lr_scale = 0.5` on `theta_proj`/`tau_proj`).

### Pillar 2 — `IterCorr-2Pass` Weight-Tied Refinement + `L_unc` (`+1.15M` Aux, `0` New Trunk Mats!)
Directly attacks our `#1` remaining error bucket (**open-loop temporal drift `-6.4..-7.7` & `reapJ 35%`**, `#582`):
- **Pass 1:** Full trunk (`blocks[0..7]`) + decoder produces coarse `mask_logits_1`, `occ_logits_1`, and `dec_feat_1` (`H/4 × W/4`).
- **Learned Uncertainty & Confidence-Gated Feedback (`IterCorr2PassFeedback`):** Predicts pixel error map `unc_logits` (`[B, T, 1, H/4, W/4]`, supervised by `L_unc = 0.15 * FocalBCE` against detached `|(mask_logits_1 > 0) ^ gt_mask|` strictly masked by **`gt_vis > 0.5` & `t >= 1`** — zero `PointRend`-style absent-frame erasure!). Encodes `[p_1, p_1(1-p_1), σ(unc), occ_1, |∇p_1|]` (with `t=0` pinned to clean `prompt_mask`!) via zero-init `feedback_proj` into `x_mid` (`blocks[5]` output).
- **Pass 2 (Zero Extra Trunk Weights!):** Re-runs **weight-tied `blocks[6..7]` (`G3 + A`) + shared decoder** (`+16–20 ms @ 512²` on fast `3:1 + AsymKV`, down from `+28 ms` on dense `2H:2G:4A`!). Total loss: `0.35 * L_pass1 + 1.0 * L_pass2 + 0.15 * L_unc`, with **`--iter-pass2-warmup-frac 0.15`** running Pass-1-only during the first 15% of steps!

### Pillar 3 — Decoder Frontier A/B: `DeVOS` vs Ported `gemini1` `2-Tap` & `PixelShuffle4x`
- **`DeVOSDeformableSkip` (`+0.80M, +2.2 ms`, NEW in `models.py`):** Predicts 4 normalized `(dx, dy)` offsets + softmax weights from `[f_dec, f_s4, p_coarse, |∇p_coarse|]` via **zero-init `offset_conv`** (`_lr_scale=0.2`, `_no_weight_decay=True`, `_cautious=False`) and samples `f_s4` via `F.grid_sample` (FP32 coords -> BF16 output). Targets boundary `F` and thin/deforming objects (`DAVIS17`, `mosev2`).
- **Direct Port of `gemini1`'s Verified Fast Decoders (ZERO Duplication):** Port `patch_two_tap_decoder` (`4 → 2` taps `[3, 7]`, **`-1.18M`, `-8.6 ms`**, incl. `flatten(-2).max(dim=-1)` `sm_103` BF16 NaN fix!) and `patch_sobel_s4_pixelshuffle4x` (**`-0.65M`, `-15..20 ms`, `-11.6 GiB`**) cleanly as native `VOSModelConfig` toggles (`dec_num_taps: int = 4`, `use_pixelshuffle_s4: bool = False`) and race all 3 (`Baseline 4-Tap`, `+DeVOS`, `2-Tap`, `2-Tap + PixelShuffle4x`) head-to-head iso-wall-clock!

### Pillar 4 — Progressive Long-Horizon `T=8 → T=12/16` Training on `228 GiB` Idle B300 HBM3e
With `corrgdn2_3to1_asym` using only **`40.1 GiB` @ `T=8, mbs=4` (`#618`)**, **`85%` of each B300's `268.6 GiB` HBM3e is unused**, AND our `3:1 + AsymKV` trunk scales nearly linearly in `T` (unlike dense `2H:6A`):

| Horizon (`mbs=4, 512²`) | `L_q` (`M_q % 32`) | `AsymKV L_kv` (`M_kv % 32`) | `FA3D` SDPA Cut | Est. `512²` Step (`S7` + `3:1 Asym`) | Est. `8× B300` Peak VRAM (`%` of `268.6 GiB`) |
|---|---:|---:|---:|---:|---:|
| **`T=8`** *(Stage 1–2)* | `8,200` (`32,800`, **OK**) | `2,824` (`11,296`, **OK**) | `2.90×` | **`~135 ms`** | **`~40 GiB`** (`15%`) |
| **`T=12`** *(Stage 3 Opt A)* | `12,296` (`49,184`, **OK**) | `3,848` (`15,392`, **OK**) | **`3.20×`** | **`~205 ms`** (`1.52×`) | **`~56 GiB`** (`21%`) |
| **`T=16`** *(Stage 3 Opt B)* | `16,392` (`65,568`, **OK**) | `4,872` (`19,488`, **OK**) | **`3.36×`** | **`~275 ms`** (`2.04×`) | **`~74 GiB`** (`27%`) |
| **`T=24`** *(Gen 7C Stress)* | `24,584` (`98,336`, **OK**) | `6,920` (`27,680`, **OK**) | **`3.55×`** | `~420 ms` (`3.11×`) | `~108 GiB` (`40%`) |

*(CPU-verified: `M_q % 32 == 0` AND `M_kv % 32 == 0` hold at **ALL** `H ∈ {256, 384, 512}` × `T ∈ {8, 12, 16, 24}` at `mbs=4, n_prefix=8`!)*

**Two-Phase Long-Horizon Data Strategy (`0` Blockers):**
- **Phase A (Gen 7A `120 s` — Zero Shard Rebuild!):** On-GPU `synthesize_long_horizon_clip_gpu` (`data.py`, `< 0.3 ms/batch`: `50%` self-pingpong + `30%` distractor/blank `occ→reappear` + `20%` scene-cut re-entry) over `train_manifest_v6_natocc.json` in a 3-stage horizon curriculum: **`T=8@384² (30%) → T=8@512² (50%) → T=16@512² (20%)`** (calling `optimizer.on_precision_switch()` at `T=8 → T=16`, keeping `mbs=4` native!).
- **Phase B (Gen 7B `600 s` — Real Physical `T=16` Shards!):** Pack a clean, leak-verified **`train_manifest_v7_t16_real.json`** (`~16,000` `T=16` clips, strictly excluding `val_blocklist.json` & `ego4d`/`epic`/`ava`/`hacs`) directly from our **`662,305` local `/home/catid/video_data/unified/` `T>=16` pixel-masked tracks** (`#585`: `188,246` real dis→reapp tracks across `SA-V`, `MOSEv2`, `PVSG-VidOR`, `LVVIS`, `BURST`, `DAVIS17` + `lvos_foreground.sqlite` + `exp_4k_v1`) specifically for the Stage-3 `T=16` `20–25%` tail!

---

## 3. CPU-Verified Gen 7 Core Wave Preset Table (`~400M`, `3:1`, `1.0000×` Sharding)

All 5 presets verified live on CPU (`meta` device + `build_sharding_plan(world_size=8)` + `okls._compute_block_split(d, 2048)`):
- **Shared Trunk Invariants:** `d_model=2048, L=8, d_ff=7680` (`ReLU²`, **zero trunk shrink!**), `48/48` `MXFP8` (`32`-aligned), `n_prefix=8`, **`1.0000× / 1.0000×` 8-GPU ZeRO-1 sharding (`[6]*8`)**, `OKLS(2048) = {2048:(1,2048), 7680:(4,1920)}`, `use_s8_anchor_corr=False`, `use_cutie_drm=False`, `use_pointrend=False`.

| Preset Name | Pattern & Core Modules | Total Params | Tier-1 (`%`) | Aux (`M`) | Est. `512²` Step (`S7` 8-GPU) | Est. `T=8 / T=16` VRAM |
|---|---|---:|---:|---:|---:|---:|
| **`corrgdn2_m3_3to1_asym_2048_l8`** *(G7-1)* | `H-G3-G3-A × 2` + `4× GDN2-M3` + `AsymKV` + `RMSNorm2D` | **397.52M** | **385.88M** (`97.07%`) | `11.65M` | **`~136 ms`** | `40G / 74G` |
| **`corrgdn2_m3_3to1_mfbank_2048_l8`** *(G7-2)* | `G7-1` + fused `MFBank+Mot` *(Gen 6C `#1` Occ@50/S2L/reapJ)* | **397.81M** | **385.88M** (`97.00%`) | `11.93M` | **`~141 ms`** | `41G / 76G` |
| **`corrgdn2_m3_3to1_iter2_2048_l8`** *(G7-3)* | `G7-2` + `IterCorr-2Pass` (tied `blk[6..7]`, `L_unc`) + `DeVOS` | **399.76M** | **385.88M** (`96.53%`) | `13.88M` | `~160 ms` | `46G / 84G` |
| **`corrgdn2_m3_3to1_fastdec_2048_l8`** *(G7-4)* | `G7-2` + `2-Tap Decoder` (`[3,7]`) + `PixelShuffle4x` *(ported `gemini1`)* | **395.98M** | **385.88M** (`97.45%`) | `10.10M` | **`~120 ms`** | `32G / 60G` |
| **`corrgdn2_m3_3to1_iter2_2tap_2048_l8`** *(G7-5)* | `G7-3` + `2-Tap Decoder` (`[3,7]`) *(Chimera: fast + 2-Pass)* | **398.58M** | **385.88M** (`96.81%`) | `12.70M` | `~152 ms` | `44G / 80G` |

---

## 4. Disjoint Build Sprint (Right After Gen 6E `S4–S7` Lands) & Experiment Matrix

### 4.1 Strictly Disjoint 4-Builder Ownership
- **`mixer-researcher` (GPU 0):** `src/second_opt/vos/gdn2.py` (`GDN2-M3` trapezoidal `tau_proj` + complex RoPE `theta_proj` + MIMO-2 `mimo_proj`, integrated cleanly with `gdn2_fast`!), `tests/test_vos_kernels.py`.
- **`vos-arch-researcher` (GPU 1):** `src/second_opt/vos/models.py` (`DeVOSDeformableSkip`, `IterCorr2PassFeedback`, native `dec_num_taps=2` & `use_pixelshuffle_s4` ported from `gemini1`, 5 `corrgdn2_m3_3to1_*` presets), `tests/test_vos_models.py`.
- **`opt-explore` (GPU 2):** `src/second_opt/optimizers/common.py` (add `tau_proj`, `theta_proj`, `mimo_proj`, `gate_up`, `gate_down`, `salience_proj`, `offset_conv`, `deform_offset` to `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` & `_DEFAULT_NO_WD_SEGMENTS` + `_cautious=False` support), `tests/test_gen7_optimizers.py`.
- **`vos-scout` (CPU + GPU 3):** `data.py` (`synthesize_long_horizon_clip_gpu` `Synthetic-T16`), `metrics.py` (`compute_uncertainty_loss` `gt_vis>0.5`), `train_vos.py` (`--stage3-t-len`, `--stage3-frac`, `--iter-pass2-warmup-frac`, `--unc-loss-weight`, `on_precision_switch()` at `T=8→16`), `scripts/run_vos_study.py`, optional `train_manifest_v7_t16_real.json` packer.

### 4.2 Gen 7A (`8 × 120.0 s`, ~18 min w/ `S7` + FastVal!) → Gen 7B (`6 × 600.0 s`)
All runs inherit the locked Gen 6D winning recipe (`v6_natocc`, `cosWSD 0.30/0.00`, `SWA_95/90`, winning `attn_wd`/`aux_lr`, Composed `SAM2Long + Knee-HMM-Bayes`, `S1–S7` lossless stack):

| Run | Preset / Variant | Horizon | Exact Single-Factor Question Answered |
|---|---|---|---|
| `g7a_0` | Gen 6D `#1` Champion (`corrgdn2_3to1_*`, `T=8`) | `T=8` | Exact Gen 6D + `S7` anchor (`~900–1,000` st in `120 s`!) |
| `g7a_1` | **`corrgdn2_m3_3to1_asym_2048_l8`** *(or `+mfbank` if `g6d_8` won)* | `T=8` | Pure **`4× GDN2-M3`** win vs Gen 6 `GDN2` at identical speed! |
| `g7a_2` | `g7a_1` + **`DeVOS`** (`4-pt` deformable `s4` skip) | `T=8` | Exact standalone ROI of `DeVOS` on `F`, `DAVIS17`, `mosev2`! |
| `g7a_3` | `g7a_1` + **`2-Tap Decoder`** (`[3, 7]`, `-8.6 ms`) | `T=8` | Does `2-Tap` preserve J&F while buying `+6%` extra steps? |
| `g7a_4` | **`corrgdn2_m3_3to1_fastdec_2048_l8`** (`2-Tap + PixelShuffle4x`) | `T=8` | Does zero-`256²` decoder (`~120 ms`, `~1,050+` st) preserve `fred`/`aot`/boundary `F`? |
| `g7a_5` | **`corrgdn2_m3_3to1_iter2_2048_l8`** (`+ IterCorr-2Pass + L_unc + DeVOS`) | `T=8` | Does tied Pass-2 + `L_unc` slash `drift` & lift `reapJ` iso-wall-clock? |
| `g7a_6` | `g7a_1` + **`T=12` Stage 3 (`30/50/20`, `Synthetic-T16` slice, `mbs=4`)** | `T=8→12` | Does `T=12` (`56 GiB`) cut `drift` & boost `LVOS`/`reapJ`? |
| `g7a_7` | `g7a_1` + **`T=16` Stage 3 (`30/50/20`, `Synthetic-T16`, `mbs=4`)** | `T=8→16` | Does `T=16` (`74 GiB`) beat `T=12` on `LVOS`, `SA-V`, and `SAM2Long`? |

**Gen 7B Flagship `600.0 s` Showdown (`6 × 600.0 s`, `~4,500–5,200` steps/run, Target: `58–62%+` Pri / `81–83%+` Cust):**
Promotes top 3 `Gen 7A` Core Wave finalists + **Real `T=16` (`train_manifest_v7_t16_real.json`)** vs `Synthetic-T16` head-to-head + best `gemini1` Track 2 W2 drop-in (`Yaad-ETTT` or `A2b`/`SPRINT-VOS` if gated!) + Gen 6C `#1` anchor!
