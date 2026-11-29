# Gen 8A `10 × 120.0 s` Screen Matrix & Scientific Design (`docs/gen8a_screen_matrix.md`)

**Author:** `arch-critic` (`#733` Item 5)  
**Scope:** Strictly CPU-only design specification (`docs/`-only; zero GPU use, zero edits to `src/`, `scripts/`, `tests/`, or `results_vos/`).  
**Policy Compliance:** **100% from-scratch** (zero SAM 2.1 weights/teachers, zero DINOv2/DINOv3, zero forbidden sources per `external/autolabel_video/AGENTS.md`; `stem_norm="gn"` permanently locked — zero `RMSNorm2D`, zero `TrunkCUDAGraph`, zero `YaadCUDAGraph`).

---

## 1. Anchor & Scientific Mission (Building on `#732` Gen 7B Records)

Gen 7B (`results_vos/gen7b_full/`, `8/8` clean, `sum_ratio 0.9963..0.9977`, `opt_p50 0.320..0.334 ms`) shattered every record in campaign history and surfaced a crystal-clear **two-champion synthesis opportunity**:

| Gen 7B Record Holder | Trunk + Decoder (`396M`) | `600 s` Steps (`ms/st`, `GB`) | Pri Base EMA / `S2L+H` / `RZ+H` / `AddCeil` | `D / S / L` (`ReapJ`) | Cust Macro / `S2L+H` / `RZ` / `OracleMax` | `fred / aot / mosev2 / dance` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **👑 `#1` Primary (`g7b_7`)** | **`2H:2G:4A` (`ult3`) + `PS4x-GN`** + `S9 + NVFP4[0..6] + 4×FP8-SDPA` | **`5,239`** (`120.1`, `34.99`) | **`57.48`** / **`58.23`** / **`58.68`** / **`59.43`** | **`70.47 / 50.67 / 51.29`** (**`37.31`**) | `76.05` / `77.01` / `78.99` / `80.09` | `58.98 / 49.40 / 55.32 / 54.88` |
| **👑 `#1` Custom (`g7b_6`)** | `3:1` + **`2-Tap + IC2-DeVOS + L_unc`** + `NVFP4` | `4,302` (`162.5`, `40.45`) | `56.35` / `57.38` / `57.17` / `58.20` | `70.30 / 49.21 / 49.53` (`36.06`) | **`77.68`** / **`78.62`** / **`79.59`** / **`80.70`** | **`65.82 / 70.27 / 56.13 / 56.47`** |
| **Bridge (`g7b_5`)** | `3:1` + **`PS4x-GN + IC2-DeVOS + L_unc`** + `NVFP4` | `4,726` (`138.8`, `37.46`) | `56.12` / `57.07` / `57.51` / `58.47` | `70.27 / 49.07 / 49.03` (`35.31`, `-6.45` dr) | `76.82` / `77.80` / `79.13` / `80.17` | `61.47 / 70.20 / 55.67 / 55.46` |

**What Gen 7B Proved & What Gen 8A (`10 × 120.0 s`) Must Decide:**
1. **`2H:2G:4A` (`4× AsymKV-FA3D + 4× FP8-SDPA`) crushed `3:1` (`2× FA3D`)** on BOTH speed (`+69` st, `121.2 -> 120.1 ms`) AND accuracy (`+0.75 pp` Pri EMA, `+1.39` LVOS, `+2.16` ReapJ, `-0.0201` vLoss). Therefore, **`corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8`** replaces `3:1` as our **Gen 8 Base Anchor**!
2. **Gen 8 `S11` + Optimizer Wave-4 Infrastructure Stack (`#730, #731, #733`):** Every Gen 8A run inherits our 100% lossless Gen 8 systems stack:
   - **Native `S11` Wave-6A/B/C-1 + `S10` (`#731`):** 1-load `128×128` dual-axis `NVFP4` (`nvfp4_mlp.py`, `2.50×` headroom, `reset_nvfp4_amax_rings`, FP32 `dw`), register-fused `GDN2` (`gdn2.py`, `0 B` intermediates), 1-pass NHWC `devos_deform_attn` + zero-atomic `ic2_c2d_stats_warp` + `ConvGNAct.forward_zero_cat` + `PS4x` stride-2 `2×2` conv + `sobel_convex_up2x_v2` (`K=40`) + compiled `anchor_cv_in`/`adj_corr_in`.
   - **Native Wave-4 / Wave-5B Optimizer (`#730`):** `OKLS` 2D-TMA split-half upper-tri SYRK+EMA (`use_tma_syrk=True`), `NorMuon` pure-BF16 `mode="auto"` 2D-TMA SYRK + fused `A^2+Poly`, **`exact_cov_every=1` LOCKED** + **`staggered_refresh=True, refresh_freq=24`** (`trunk_bg max 16.4 -> ~6.5 ms`, `1` CG, `0` syncs!), and **`bucket_cap_mb=32`**.
   - **Training-Free Composed Eval (`#722` Pillar 1):** `--eval-composed-s2l-rz` emitting `composed_s2l_rz_*` alongside all legacy eval keys (zero mutation!).
   - **Net Projected Gen 8A Speed:** Control `g8a_0` drops from `120.1 ms` -> **`~104–108 ms @ 512²`** (`~1,220–1,280` steps in `120.0 s`!), and fused **`2H:2G:4A + PS4x + IC2-DeVOS` (`g8a_4`)** drops from `138.8 ms` -> **`~111–115 ms @ 512²`** (**faster than `g7b_7`!**).
3. **Eight Clean Single-Variable Scientific Questions + One Early Chimera:** Every arm `g8a_1..g8a_8` isolates **exactly ONE** architectural, loss, or recipe hypothesis (against `g8a_0` or `g8a_2`), while `g8a_9` previews the combined Gen 8B chimera with `train_manifest_v8_clean.json` (`0` `pvsg`, `+ mots20 + vkitti2`)!

---

## 2. Exact `10 × 120.0 s` Gen 8A Screen Matrix (`results_vos/specs/gen8a_screen.json`)

### 2.1 Shared Baseline Defaults (`budget_seconds = 120.0`, `8× B300`, `mbs=4`, Global `B=32`)

- **Model & Precision Anchor:** `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8`, `fp8_linear=true`, `fp8_recipe="mxfp8"`, `fp8_bf16_cooldown_frac=0.10`, **`nvfp4_mlp=true`**, `nvfp4_min_m=10000`, **`fp8_sdpa=true`**, **`fp8_sdpa_allow_asym_t8=true`**, `fused_gn_gelu=true`, `channels_last_2d=true`, `compile_conv_heads=true`, `overlap_trunk_opt=true`, **`bucket_cap_mb=32`**.
- **ProgRes & Horizon-Law `120 s` (`~1,220–1,280` st) Optimizer Schedule (`#697`):**
  - `prog_res_stages = "256:0.15,384:0.35,512:0.50"`, `lr_schedule="wsd"`, `wsd_decay_type="cosine"`, `wsd_decay_frac=0.30`, `min_lr_ratio=0.0`, `zclip=true`, `fused_zclip=true`.
  - `optimizer = "hyb_norokls_normuon_v3"`, `lr = 0.03`, `aux_lr = 0.00125`, **`weight_decay = 0.0095`** (scaled gently from Gen 7A's `0.010` at `~1,000` st for `~1,250`-st `S11` throughput!), `embed_weight_decay = 0.016`.
  - `optimizer_kwargs`: `mlp_lr=0.00105`, **`mlp_wd=0.033`**, `mlp_ns_precond="aol"`, **`mlp_syrk_ns_mode="auto"`**, `aux_conv_lr=0.001`, **`aux_conv_wd=0.024`**, `aux_conv_ns_precond="aol"`, `aux_corr_lr_scale=1.5`, `nesterov_alpha=0.5`, **`use_tma_syrk=true`**, **`exact_cov_every=1`**, **`staggered_refresh=true`**, **`refresh_freq=24`**.
  - *(Keeping identical WDs across all 10 `120 s` arms preserves strict zero-confound A/B comparisons!)*
- **Data, Augs & Loss Baseline:** `train_manifest = train_manifest_v6b_lvos.json`, `dataset_weights = "v6b_lvos_balanced"`, `extra_val_manifest = custom_val_videos.json`, exact Gen 7B loss/aug defaults (`temporal_stride_prob=0.25`, `temporal_stride_v2=true`, `distractor_loss_weight=0.0`, `unc_weight=0.0`, `pass1_aux_weight=0.0`).
- **Dual-Val & Training-Free Composed Eval:** All Gen 7B eval flags (`ema_power_sigmas="0.025,0.060,0.105"`, `swa_tail_fracs="0.05,0.10,0.15"`, `eval_hmm_bayes=true`, `eval_viterbi=true`, `eval_sam2long=true`, `eval_roi_zoom=true`) PLUS **`eval_composed_s2l_rz=true`** (locking `roi_zoom_area_thresh` from Phase 0 frozen-checkpoint sweep on `g7b_7`/`g7b_6`, default `0.005` or `0.010`!).

### 2.2 Complete 10-Run Matrix Table

| Run Name | Model Preset (`~396M`, ALL orig `GN`, `1.0000×` ZeRO-1) | Exact Delta vs Reference Arm | Single-Variable Reference | Est. `512²` `ms/st` (`120 s` St) | Primary Scientific Hypothesis & Key Metrics Watched |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`g8a_0_ult3_s11_ctrl`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` | **Gen 8A Control:** `#1 g7b_7` arch + `S11` Wave-6A/B/C + Wave-4 TMA SYRK + `stag=True/ev=1/ref=24` + `bucket=32` + `Composed S2L+RZ+HMM` | *(Anchor vs `g7a_3` & `g7b_7`)* | **`~105 ms`** (`~1,260` st) | Validates **100% lossless** `S11 + Wave-4` speed (`120.1 -> ~105 ms`, `~+15%` steps, `0` spikes, `opt_p50 ~0.33 ms`, `sum_r >= 0.996`) & baseline `Composed S2L+RZ+HMM` boost! |
| **`g8a_1_no_teleport_stride`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` | **`temporal_stride_prob=0.0`** (`temporal_stride_v2=false`) | **`g8a_0`** (1-var!) | **`~105 ms`** (`~1,260` st) | Isolates `#724` **GPU non-monotonic teleportation bug** (`-6/-4` backward jumps on `25%` of batches into `GDN`/`Local4DCorr`/`MFBank`). Watch: `DAVIS`, `temporal_drift`, `SA-V`, `mosev2`, `dancetrack`! |
| **`g8a_2_ldist_020`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` | **`distractor_loss_weight=0.20`** (zero-rebuild same-video sibling masks on `v6b_lvos`, `62.39%` weighted cov!) | **`g8a_0`** (1-var!) | **`~105.5 ms`** (`~1,255` st) | Isolates `#724` **Same-Video Sibling Distractor Loss `L_dist`** (`r=2` halo guard, `W_tot`-norm focal softplus, `0 GB` disk, `+0.16 ms`). Watch: **`dancetrack`**, **`mosev2`**, `SA-V`, `LVOS`, `0` spikes / `0` recompiles! |
| **`g8a_3_ptrbank_ldist`** | **`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`** | **`ObjectPointerDistractorMFBank`** (`use_ptr_dist_bank=True`: `K_fg=4` FG pointers + `K_neg=4` `3×3`-NMS self-mined distractors pinned `t=0 + t_prev_vis` + `(Δy, Δx)` centroids) + `distractor_loss_weight=0.20` | **`g8a_2`** (1-var!) & `g8a_0` | **`~107 ms`** (`~1,235` st) | Isolates `#722` Pillar 2 **`ObjectPointerDistractorMFBank`** on top of `L_dist` — stops `t=0` eviction ID-switch self-confirmation! Watch: **`dancetrack`**, **`mosev2`**, `personpath22`, `LVOS`, `reapJ`! |
| **`g8a_4_ult3_ps4x_ic2_champ`** | **`corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8`** | **Fuses BOTH Gen 7B Champions (`g7b_7 + g7b_5/6`):** `2H:2G:4A` + `PS4x + IC2-DeVOS` (`S11` Wave-6C-1 fast NHWC `devos_deform` + `ic2_c2d_stats_warp`) + **`unc_weight=0.15, pass1_aux_weight=0.25`** | **`g8a_0`** (1-var!) | **`~113 ms`** (`~1,175` st) | **#1 Gen 8B Flagship Candidate!** Tests whether Wave-6C-1 fast `IC2-DeVOS` (`-6.6 ms` dec) lets `2H:2G:4A` **keep its `#1` Primary (`SA-V/LVOS/reapJ`)** while **curing `aot 49.4 -> 70%`, `fred`, `DAVIS`, `drift`, and Custom Macro (`+1.5 pp`)**! |
| **`g8a_5_2h0g6a_6x_fa3d`** | **`corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8`** | **`2H:0G:6A`** (**`6× AsymKV-FA3D + 6× FP8-SDPA`**, ZERO `GDN2` slots!) | **`g8a_0`** (1-var!) | **`~103–105 ms`** (`~1,270` st) | Direct extrapolation of `g7b_7`'s huge `2→4` FA3D win (`+0.75 pp`, `-1.1 ms`)! Tests whether `6× FA3D` pushes accuracy & speed even further, OR whether the `2` `GDN2` slots provide essential recurrent inductive bias! |
| **`g8a_6_corryaad_y128_2h2y4a`** | **`corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8`** | **Persistent SRAM Triton `Y-128 CorrYaad-ETTT` (`2H:2Y:4A`):** swaps the `2` `GDN2` blocks for `2` `Y-128` (`8+8` heads, `d_h=128`, 4-GEMM sym `NS-3` adjoint, Huber ETTT, `0` `YaadCUDAGraph`) | **`g8a_0`** (1-var!) | **`~107–109 ms`** (`~1,225` st) | Tests `#721` **SRAM `Y-128 CorrYaad-ETTT`** head-to-head against `GDN2` inside the `#1` `4× FA3D` trunk (`0.25 GiB/blk`, `DDP(static_graph=True)` clean). Watch: `temporal_drift`, `LVOS`, `reapJ`, `occ_acc`! |
| **`g8a_7_l12_d1536_deep`** | **`corrgdn2_l12_1536_asym_mfbank_ps4x_2048`** | **`L=12, D=1536, d_ff=7424`** (`kg=256`, `12×128` heads, `72/72` Tier-1 mats = `1.0000×` ZeRO-1, **`11/12 = 91.7%` NVFP4**, deeper `3×/6× FA3D` trunk!) | **`g8a_0`** (1-var!) | **`~115–118 ms`** (`~1,130` st) | `#722` Pillar 3 **Depth-vs-Width Re-Check** under `S11 + NVFP4`! Remember `L=12` overtakes `L=8` on the `5.5K`-step `600 s` tail — earns `600 s` promotion if within **`-0.30 pp`** of `g8a_0` at `120 s`! |
| **`g8a_8_ult3_s10_2tap`** | **`corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8`** | **`S10/S11` Fast `2-Tap` Decoder** (`sobel_convex_up2x_v2 K=40` + `ConvGNAct.forward_zero_cat` cutting `~11 ms` off `2-Tap`!) on `#1` `2H:2G:4A` trunk | **`g8a_0`** (1-var!) | **`~114–117 ms`** (`~1,150` st) | Re-opens **`2-Tap` vs `PS4x`** once `S10/S11` shrinks `2-Tap`'s speed penalty from `+22.6 ms` -> **`~+10 ms`**! Watch: `fred`/`aot`/`DAVIS` (`g7b_1` & `g7b_6` shone on `2-Tap`) vs `PS4x` `g8a_0`! |
| **`g8a_9_chimera_v8_clean`** | **`corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8`** | **Early Gen 8B Chimera:** `g8a_4` (`2H:2G:4A + PS4x + IC2-DeVOS + L_unc`) + **`temporal_stride_prob=0.0`** + **`distractor_loss_weight=0.20`** + **`train_manifest_v8_clean.json`** (`0` `pvsg`, `+ mots20/MOT17 + vkitti2`)! | **`g8a_4` & `g8a_0`** (Additive Stack Test!) | **`~113.5 ms`** (`~1,170` st) | Preview of **Gen 8B `600 s` Super-Chimera**! Tests clean synergy of `IC2-DeVOS + no-teleport + L_dist + v8_clean` (`mots20` + `vkitti2`, `0` `pvsg`). Watch: **`dancetrack`**, **`mosev2`**, `occ_acc`, `DAVIS`, Pri & Cust Macro! |

### 2.3 Clean Single-Variable Causal Attribution Map (Zero Confounding!)

```text
                        g8a_0 (2H:2G:4A + PS4x + S11 + Wave-4 TMA SYRK + stag=True/ev=1)
                          │
     ┌──────────┬─────────┼──────────┬──────────┬──────────┬──────────┐
     ▼          ▼         ▼          ▼          ▼          ▼          ▼
  g8a_1      g8a_2     g8a_4      g8a_5      g8a_6      g8a_7      g8a_8
(-teleport) (+L_dist) (+IC2-DeVOS)(2H:0G:6A) (Y-128)   (L=12)    (S10 2-Tap)
                │         │
                ▼         ▼
             g8a_3     g8a_9
          (+PtrBank)  (Chimera: g8a_4 + -teleport + L_dist + v8_clean)
```

- **8 crisp 1-variable diffs** (`g8a_1 vs 0`, `g8a_2 vs 0`, `g8a_3 vs 2`, `g8a_4 vs 0`, `g8a_5 vs 0`, `g8a_6 vs 0`, `g8a_7 vs 0`, `g8a_8 vs 0`) + **`g8a_9 vs 4`** testing the combined recipe (`-teleport + L_dist + v8_clean`) on our flagship fused architecture!
- **Note on `g8a_7` (`corrgdn2_l12_1536_asym_mfbank_ps4x_2048`):** Recommend `@mixer-researcher` configure `L=12 D=1536 d_ff=7424` with **`2H:4G:6A`** (or `3H:3G:6A`, placing `6× AsymKV-FA3D + FP8-SDPA` at `[1,3,5,7,9,11]` or `[2,3,6,7,10,11]`, `mid_corr=5`, `2-Tap=[5,11]`) rather than `3:1` (`3× FA3D`), mirroring `g7b_7`'s proven `50%` `AsymKV-FA3D` ratio while keeping exact `395.3M` params, `kg=256`, `12×128` heads, `72/72` Tier-1 mats (`1.0000×` ZeRO-1), and `11/12 = 91.7%` NVFP4!
- **Note on `g8a_9` `dataset_weights`:** Once `@recipe-researcher` finishes `train_manifest_v8_clean.json` (`#733` Item 6, removing `945` `pvsg` and adding `mots20` + `vkitti2`), confirm whether `dataset_weights` should be `"v8_clean_balanced"` (with explicit `mots20 ~1.5%`, `vkitti2 ~1.5%`, `pvsg 0%`) or `"v6b_lvos_balanced"` (auto-assigning default weight to new cohorts); log exact SHA-256 of `train_manifest_v8_clean.json` in `gen8a_screen.json`!

---

## 3. Pre-Flight Gates & Zero-Risk Execution Sequence

### Phase 0 — Zero-Training Frozen-Checkpoint `Composed S2L+RZ-v2+HMM` Sweep (`< 60 s` on 1 GPU!)
Immediately once `@vos-arch-researcher` lands `--eval-composed-s2l-rz`:
- Evaluate our saved Gen 7B champions **`g7b_7`** (`57.48%` Pri) & **`g7b_6`** (`77.68%` Cust) across `roi_zoom_area_thresh ∈ {0.005, 0.010, 0.015}` (`s2l_min_area_composed=256 px`, `ultra_area_thresh=0.0020`, upgraded Chunk-2 occlusion anchor).
- **Goal:** Verify immediate training-free **`~59.3–59.8%` Pri** on `g7b_7` and **`~80.5–81.2%` Cust Macro** on `g7b_6`, and lock the winning `roi_zoom_area_thresh` into `gen8a_screen.json` defaults BEFORE launching `g8a_0..g8a_9`!

### Phase 0.5 — Mandatory 8-GPU Pre-Flight Gate (`40` Steps Each, `~3 min` Total!)
Before burning `~32 min` on the 10-run sweep, run a 40-step `8× B300` smoke gate (`512²`, `DDP(static_graph=True)`, `W3-1c + W3-4 + Wave-4 TMA SYRK + stag=True/ev=1`, `bucket_cap_mb=32`) on the **5 structurally new lanes**:
1. **`g8a_0` (`2H:2G:4A + PS4x + S11`):** Assert `step_ms <= 108 ms`, `opt_p50 <= 0.40 ms`, `sum_ratio >= 0.995`, `0` NaNs, `0` Dynamo recompiles, `steady_mono_capture_count == 1`.
2. **`g8a_3` (`PtrBank + L_dist`):** Assert `48/48` Tier-1 & `1.0000×` ZeRO-1, `0` D2H syncs / `0` recompiles from sibling lookup & `_zero_distractor_cache`, overhead `<= +2.5 ms` vs `g8a_0`.
3. **`g8a_4` (`2H:2G:4A + PS4x + IC2-DeVOS` Wave-6C-1):** Assert **ZERO `reducer.cpp:337` stride mismatch** (`#731` `PS4x.weight_net[0].conv` fix!), `step_ms <= 116 ms`, `VRAM <= 37.5 GB`.
4. **`g8a_6` (`Y-128 CorrYaad-ETTT 2H:2Y:4A`):** Assert `DDP(static_graph=True)` + `W3-4` clean (ZERO `YaadCUDAGraph`!), `step_ms <= 111 ms`, `VRAM <= 36.5 GB`, finite grads on `t=0..7`.
5. **`g8a_7` (`L=12 D=1536`):** Assert `72/72` Tier-1 mats (`[6]*8` OKLS + `[3]*8` MLP, **`1.0000×` ZeRO-1**), `opt_p50 <= 0.40 ms`, `step_ms <= 120 ms`.

---

## 4. Hard Quantitative Promotion Gates to Gen 8B (`600.0 s` Mega-Showdown)

Total Gen 8A wall-clock budget: `10 × (120 s train + ~45 s JIT + ~45 s dual-val) ≈ 35 min` on `8× B300`. Every single component earns a seat in **Gen 8B (`8 × 600.0 s`, targeting `61–65%+` Pri / `82–84%+` Cust)** strictly by clearing its quantitative gate:

| Arm / Candidate | Hard Promotion Threshold vs Reference (`120 s`) | Target Gen 8B (`600 s`) Role |
| :--- | :--- | :--- |
| **`g8a_0` (`S11 + Wave-4` Infra)** | `<= 108 ms @ 512²` (`>= 1,220` st), `0` spikes, `opt_p50 <= 0.40 ms`, `Pri EMA >= 48.0%` (beating `g7a_3`'s `47.59%`!) | **Mandatory Base Stack** for all 8 Gen 8B runs |
| **`g8a_1` (`temporal_stride_prob=0.0`)** | `>= +0.15 pp` Pri EMA OR (`>= 0.00 pp` Pri AND `>= +0.35 pp` Cust / better `temporal_drift` / `DAVIS`) | **Lock into Gen 8B defaults** (kills non-monotonic corruption!) |
| **`g8a_2` (`L_dist = 0.20`)** | `>= +0.20 pp` Pri EMA OR (`>= -0.05 pp` Pri AND `>= +1.2 pp` on `dancetrack`/`mosev2`), cost `<= +0.4 ms` | **Lock into Gen 8B defaults** (upgrade to `v8` `80.5%` cov!) |
| **`g8a_3` (`ObjectPointerDistractorMFBank`)** | Beats `g8a_2` by `>= +0.25 pp` Pri EMA OR (`>= 0.00 pp` Pri AND `>= +1.5 pp` on `dancetrack`/`mosev2` or `reapJ`), cost `<= +2.5 ms` | **Stack onto Gen 8B Flagship Chimera** |
| **`g8a_4` (`2H:2G:4A + PS4x + IC2-DeVOS`)** | `>= -0.10 pp` Pri vs `g8a_0` AND `>= +0.60 pp` Cust Macro (or `>= +0.20 pp` Pri outright!) at `<= 116 ms` | **Primary Gen 8B Champion Architecture** |
| **`g8a_5` (`2H:0G:6A` `6× FA3D`)** | Beats `g8a_0` by `>= +0.25 pp` Pri EMA (`>= 0.00` Cust) — **wins trunk crown** if so! | **Promote to Gen 8B Trunk Showdown** (and fuse w/ `IC2`!) |
| **`g8a_6` (`Y-128 CorrYaad-ETTT`)** | Beats `g8a_0` by `>= +0.15 pp` Pri EMA OR (`>= -0.15 pp` Pri AND `>= +0.80 pp` `reapJ`/`LVOS` / `+0.60 pp` drift) at `<= 112 ms` | **Promote to Gen 8B `600 s` Trunk Showdown** (`T=8` & `T=16`!) |
| **`g8a_7` (`L=12 D=1536`)** | Within **`>= -0.30 pp`** Pri EMA of `g8a_0` at `120 s` (accounting for `L=12` deeper warmup!) at `<= 120 ms` | **Promote to Gen 8B `600 s` (`~5,500` st) Depth Showdown** |
| **`g8a_8` (`2H:2G:4A + S10/S11 2-Tap`)** | Beats `g8a_0` on Pri EMA OR (`>= -0.15 pp` Pri AND `>= +0.80 pp` Cust Macro) at `<= 118 ms` | **Promote to Gen 8B Decoder Showdown** (`2-Tap` vs `PS4x` vs `PS4x+IC2`) |
| **`g8a_9` (`Chimera + v8_clean`)** | Beats `g8a_4` on BOTH Pri & Cust (esp. `dancetrack`/`mosev2`/`occ_acc`), `0` `pvsg` leaks | **Confirms Additive Stacking -> Anchor for Gen 8B + `mevisv2` (`v8`)!** |

---

## 5. Exact Copy-Ready `results_vos/specs/gen8a_screen.json` Blueprint

*(Ready for `@vos-arch-researcher` to validate with `--dry-run` the moment Lanes 2–4 & 6 finish!)*

```json
{
  "generation": "gen8a_screen",
  "budget_seconds": 120.0,
  "defaults": {
    "train_manifest": "/home/catid/second/data/manifests/train_manifest_v6b_lvos.json",
    "dataset_weights": "v6b_lvos_balanced",
    "extra_val_manifest": "/home/catid/second/data/manifests/custom_val_videos.json",
    "micro_batch_size": 4,
    "grad_accum": 1,
    "compile": false,
    "channels_last_2d": true,
    "compile_conv_heads": true,
    "fused_gn_gelu": true,
    "overlap_trunk_opt": true,
    "loss_version": "v2",
    "lovasz_weight": 0.45,
    "ohem_anneal_start": 0.35,
    "ohem_anneal_end": 0.15,
    "aux_loss_weight": 0.35,
    "aux_loss_min_weight": 0.10,
    "occ_aug_v2": true,
    "occ_aug_prob": 0.20,
    "occ_max_frames": 4,
    "occ_cooldown_floor": 0.12,
    "occ_focal_gamma": 1.5,
    "occ_pos_weight": 0.75,
    "joint_empty_weight": 0.15,
    "empty_max_logit_weight": 0.30,
    "empty_logit_cooldown_floor": 0.20,
    "copy_paste_prob": 0.35,
    "hard_distractor_prob": 0.0,
    "distractor_loss_weight": 0.0,
    "frame_photo_drift_prob": 0.0,
    "frame_blur_prob": 0.0,
    "boundary_tversky_weight": 0.10,
    "corr_aux_weight": 0.10,
    "corr_aux_weight_end": 0.03,
    "tiny_zoom_prob": 0.20,
    "tiny_zoom_in_prob": 0.20,
    "aniso_ar_prob": 0.15,
    "anchor_swap_prob": 0.30,
    "anchor_swap_monotonic": true,
    "temporal_stride_prob": 0.25,
    "temporal_stride_v2": true,
    "prompt_jitter_prob": 0.25,
    "prompt_jitter_radius": 3,
    "prompt_part_drop_prob": 0.10,
    "aug_cooldown_frac": 0.25,
    "lr_schedule": "wsd",
    "wsd_decay_type": "cosine",
    "wsd_decay_frac": 0.30,
    "min_lr_ratio": 0.0,
    "zclip": true,
    "fused_zclip": true,
    "ema_mode": "power",
    "ema_power_sigmas": "0.025,0.060,0.105",
    "sharded_ema": true,
    "ema_update_every": 4,
    "swa_tail_fracs": "0.05,0.10,0.15",
    "val_batch_size": 16,
    "val_cache": true,
    "bucket_cap_mb": 32,
    "prefetch_slots": 12,
    "self_calibrate_budget": 120.0,
    "occ_gate_thresh": 0.5,
    "occ_gate_sweep": "0.50,0.60,0.65,0.70,0.75",
    "occ_joint_gamma_sweep": "0.15,0.25,0.35,0.50",
    "eval_hmm_bayes": true,
    "hmm_bayes_stay": 0.80,
    "hmm_bayes_stay_vis": 0.85,
    "hmm_bayes_stay_abs": 0.72,
    "hmm_bayes_tau_vis": 0.70,
    "hmm_bayes_gamma_sweep": "0.15,0.25,0.35,0.50,0.75",
    "eval_viterbi": true,
    "eval_sam2long": true,
    "eval_sam2long_best_only": true,
    "eval_roi_zoom": true,
    "eval_composed_s2l_rz": true,
    "roi_zoom_mode": "causal_chunked",
    "roi_zoom_area_thresh": 0.005,
    "prog_res_stages": "256:0.15,384:0.35,512:0.50",
    "prog_res_frac": 0.0,
    "prog_res_size": 384,
    "fp8_linear": true,
    "fp8_recipe": "mxfp8",
    "fp8_bf16_cooldown_frac": 0.10,
    "nvfp4_mlp": true,
    "nvfp4_min_m": 10000,
    "fp8_sdpa": true,
    "fp8_sdpa_allow_asym_t8": true,
    "lr": 0.03,
    "aux_lr": 0.00125,
    "weight_decay": 0.0095,
    "extra_args": ["--embed-weight-decay", "0.016"],
    "seed": 42,
    "optimizer_kwargs": {
      "mlp_lr": 0.00105,
      "mlp_wd": 0.033,
      "mlp_ns_precond": "aol",
      "mlp_syrk_ns_mode": "auto",
      "aux_conv_lr": 0.001,
      "aux_conv_wd": 0.024,
      "aux_conv_ns_precond": "aol",
      "aux_corr_lr_scale": 1.5,
      "nesterov_alpha": 0.5,
      "use_tma_syrk": true,
      "exact_cov_every": 1,
      "staggered_refresh": true,
      "refresh_freq": 24
    }
  },
  "runs": [
    {
      "run_name": "g8a_0_ult3_s11_ctrl",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03
    },
    {
      "run_name": "g8a_1_no_teleport_stride",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "temporal_stride_prob": 0.0,
      "temporal_stride_v2": false
    },
    {
      "run_name": "g8a_2_ldist_020",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "distractor_loss_weight": 0.20
    },
    {
      "run_name": "g8a_3_ptrbank_ldist",
      "model_preset": "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "distractor_loss_weight": 0.20
    },
    {
      "run_name": "g8a_4_ult3_ps4x_ic2_champ",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "unc_weight": 0.15,
      "pass1_aux_weight": 0.25
    },
    {
      "run_name": "g8a_5_2h0g6a_6x_fa3d",
      "model_preset": "corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03
    },
    {
      "run_name": "g8a_6_corryaad_y128_2h2y4a",
      "model_preset": "corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03
    },
    {
      "run_name": "g8a_7_l12_d1536_deep",
      "model_preset": "corrgdn2_l12_1536_asym_mfbank_ps4x_2048",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03
    },
    {
      "run_name": "g8a_8_ult3_s10_2tap",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03
    },
    {
      "run_name": "g8a_9_chimera_v8_clean",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "train_manifest": "/home/catid/second/data/manifests/train_manifest_v8_clean.json",
      "dataset_weights": "v8_clean_balanced",
      "unc_weight": 0.15,
      "pass1_aux_weight": 0.25,
      "temporal_stride_prob": 0.0,
      "temporal_stride_v2": false,
      "distractor_loss_weight": 0.20
    }
  ]
}
```
*(Note: `roi_zoom_area_thresh` in `defaults` will be locked to the winner of the Phase-0 `< 60 s` frozen-checkpoint sweep `{0.005, 0.010, 0.015}` on `g7b_7`/`g7b_6`, and `g8a_9`'s `dataset_weights` will match the exact key registered with `train_manifest_v8_clean.json`!)*
