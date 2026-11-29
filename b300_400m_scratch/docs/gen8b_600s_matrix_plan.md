# Gen 8B `8 × 600.0 s` Mega-Showdown Plan (`docs/gen8b_600s_matrix_plan.md`)

**Author:** `arch-critic` (`#771` Item 4)  
**Scope:** Strictly CPU-only experimental design & Horizon-Law specification (`docs/`-only; zero GPU use, zero edits to `src/`, `scripts/`, `tests/`, or `results_vos/`).  
**Policy Compliance:** **100% from-scratch** (zero SAM 2.1 weights/teachers, zero DINOv2/DINOv3, zero forbidden sources per `external/autolabel_video/AGENTS.md`; `stem_norm="gn"` permanently locked — zero `RMSNorm2D`, zero `TrunkCUDAGraph`, zero `YaadCUDAGraph`).

---

## 1. Gen 8A Empirical Synthesis & Path to `60–64%+` Primary / `81–84%+` Custom

Gen 8A (`results_vos/gen8a_screen/`, `10/10` clean, `0` crashes, `sum_ratio 0.9963..0.9974`, `opt_p50 0.328..0.340 ms` on all `L=8` non-Yaad runs, `#770`) delivered our cleanest scientific separation of the campaign — producing the **first-ever `50%+` score on a `120 s` screen (`g8a_2`: `50.16%` Comp Pri)** and cutting every weak candidate cleanly before spending `600.0 s` GPU-hours:

| Gen 8A Outcome (`#770`) | Exact `120 s` Empirical Evidence (`Δ` vs Reference) | Gen 8B (`600.0 s`) Decision |
| :--- | :--- | :--- |
| **🏆 `temporal_stride_prob=0.0`** (`g8a_1 vs g8a_0`) | **`+0.76 pp` Pri EMA (`48.40%` #1 all-time `120 s`)**, `+0.96` S2L+H, `+0.47` Comp Pri (`49.98%`), `+0.72` DAVIS, `+1.80` SA-V, `+0.77` rJ, `+0.1 ms` | **LOCK into ALL 8 Gen 8B defaults!** |
| **🏆 `L_dist = 0.20`** (`g8a_2 vs g8a_0`) | **`+0.38 pp` Pri EMA (`48.02%`)**, `+0.80` S2L+H, **`+0.65` Comp Pri (`50.16%` #1!)**, `-0.0046` vLoss, `+1.88` SA-V, `+0.2 ms`, `0` spikes/recompiles | **LOCK into ALL 8 Gen 8B defaults!** |
| **🏆 `--eval-composed-s2l-rz`** (`10/10` sweep!) | **10/10 unanimous win** over BOTH `S2L+H` and `RZ+H` on Primary (`+1.57..+2.25 pp` vs EMA) & Custom (`+2.58..+3.97 pp` vs Cust EMA) | **LOCK into ALL 8 Gen 8B defaults + stack `--eval-tta-hflip`!** |
| **🏆 `2H:2G:4A + PS4x + IC2-DeVOS + L_unc`** (`g8a_4 vs g8a_0`) | Even at `-91` st: **`#1` vLoss (`1.4545`, `-0.0115`)**, **`#1` Comp Cust (`74.83%`, `+0.71`)**, **`#1`-tied Micro (`72.51%`, `+0.58`)**, **`+0.44` Comp Pri (`49.95%`)**, `+0.48` DAVIS, `+0.26` LVOS | **PROMOTE (`g8b_5` Flagship #3) + fuse w/ `S10 2-Tap` (`g8b_6` Flagship #4)!** |
| **🏆 `2H:2G:4A + S10/S11 2-Tap`** (`g8a_8 vs g8a_0`) | Even at `-87` st: **`#2` Pri EMA (`48.06%`, `+0.42 pp`)**, **`+1.89` SA-V (`45.05%`)**, **`#1` `mosev2` (`45.28%`, `+1.79`)**, **`#1` `fred` (`66.11%`, `+5.67`)** | **PROMOTE (`g8b_4` Flagship #2 + `g8b_6` `2-Tap + IC2` Flagship #4)!** |
| **⚖️ `2H:0G:6A` (`6× FA3D`)** (`g8a_5 vs g8a_0`) | `+0.18` Pri EMA, `+0.50` S2L+H, `+1.52` SA-V, **`#1` rJ (`27.29`, `+1.25`)**, **`#1` occAcc (`80.86%`)**, `113.7 ms`, BUT `-0.94` LVOS / `-0.22` M24 | **1-Seat Trunk Showdown (`g8b_8` Flagship #5 @ `~6,150` st)!** |
| **⚖️ `train_manifest_v8_clean` (`v8_clean_balanced`)** (`g8a_9 vs g8a_4`) | **`#1` M24 (`73.62%`)**, **`#1` LVOS (`41.70%`, `+0.68`)**, `+2.54` dancetrack, `+1.21` mosev2, `+0.89` drift, BUT `-0.35` Pri EMA (DAVIS `-1.21`, SA-V `-0.52` — confounded w/ `IC2 + L_dist`) | **Clean 1-Variable A/B (`g8b_7 vs g8b_1` @ `~6,050` st)!** |
| **❌ `PtrBank` (`g8a_3`), `Y-128 Yaad` (`g8a_6`), `L=12 D=1536` (`g8a_7`)** | `g8a_3`: `-0.14` Pri / `-0.37` Comp Pri; `g8a_6`: `-1.95` Pri / `+13.2 ms` / `opt=1.33 ms`; `g8a_7`: `-0.60` Pri / `+23.0 ms` / `opt=1.17 ms` / `spk=1` | **HARD REJECT — zero wasted `600 s` slots (`L=8 D=2048` + `MFBank` wins)!** |

### Expected Gen 8B Gain Bridge Over Gen 7B Records (`g7b_7 = 57.48% / 58.68%` Pri; `g7b_6 = 77.68% / 79.59%` Cust)

| Lever Stacked in Gen 8B (`600.0 s`) | `512²` Step Cost | Projected Pri Base EMA | Projected Pri `Comp + Full TTA` | Projected Cust `M24 / Macro26` (`Comp + Full TTA`) |
| :--- | :---: | :---: | :---: | :---: |
| Gen 7B Record Anchor (`g7b_7` `5,239` st / `g7b_6` `4,302` st) | `120.1 / 162.5 ms` | `57.48%` | `58.68%` *(RZ+H)* -> `~59.4%` *(Comp)* | `77.68%` (`79.59%` RZ -> `~80.7%` Comp) |
| **`+ W8 + S12 + S13 + S14 (L2+Q1)` + Stage 1–2 `data_ms` Fix** (`5,239 -> ~6,050` st!) | **`~102.5 ms`** (`-17.6 ms`!) | `+0.6–1.0 pp` | `+0.6–1.0 pp` | `+0.4–0.8 pp` |
| **`+ tsp=0.0` + `L_dist=0.20` + `scale_jitter=0.25` (`(0.70,1.65)`)** | `+0.2 ms` | **`+1.0–1.8 pp`** | **`+1.0–1.8 pp`** | **`+0.8–1.5 pp`** (`dancetrack/mosev2/DAVIS`) |
| **`+ Decoder Flagships` (`S10 2-Tap`, `PS4x+IC2`, `2-Tap+IC2`)** | `+12–25 ms` | `+0.3–0.8 pp` | `+0.5–1.0 pp` | **`+1.0–1.8 pp`** (`fred/aot/DAVIS/mosev2`) |
| **`+ Training-Free Composed S2L+RZ-v2+HMM + Full H-Flip TTA`** | **`0.00 ms` train** (`+9 s` eval) | `—` | **`+2.2–2.8 pp`** vs Base EMA! | **`+3.0–4.2 pp`** vs Base Cust! |
| **Gen 8B Target Landing Zone (`8 × 600.0 s`)** | **`~102–128 ms`** | **`59.5–61.0%` Pri EMA** | **`61.8–63.8%+` Comp+TTA Pri** | **`79.0–80.5%` Base / `82.0–84.0%+` Comp+TTA Cust** |

---

## 2. Shared Gen 8B Production Stack & Horizon-Law Invariants (`#764`)

Every run in `results_vos/specs/gen8b_full.json` (`budget_seconds = 600.0`, `8× B300`, `mbs=4`, Global `B=32`, `seed=42`) shares our fully verified, 100% lossless Gen 8B infrastructure:

1. **Full Gen 8B Kernel & Systems Stack (`#730, #731, #765, #769, #771`):**
   - `S9` (`fused_gn_gelu=true`, `17/17` original `GroupNorm`, `0` `RMSNorm2D`) + `S11` (single-load `128×128` delayed-amax `NVFP4` MLP w/ `2.50×` headroom + FP32 `dw` + register-fused `GDN2` + NHWC `DeVOS`/`IC2` + `sobel_convex_up2x_v2`) + `W8` (`vec16` Sobel-s4 + zero-atomic `PS4x` Up4x) + `S12` (Pre/Post-FFT `Hyena Q3`) + `S13` (`2D-TMA MFBank Q2` + Split-C `AnchorCV2` + `triton_concat_rmsnorm`) + **`S14 L2`** (cross-block deferred residual, `2.41 GB/step` HBM deleted non-CG) + **`S14 Q1`** (`nvfp4_qkv=true` default on `blocks[1..6]`, strictly MXFP8 on `blocks[0,7]` & `AsymKV wk/wv`, ablated 1-var in `g8b_2`!).
   - **Optimizer Wave-4 (`hyb_norokls_normuon_v3`):** `overlap_trunk_opt=true`, `use_tma_syrk=true`, `mlp_syrk_ns_mode="auto"`, **`exact_cov_every=1`**, **`staggered_refresh=true`**, **`refresh_freq=24`**, `mlp_ns_precond="aol"`, `aux_conv_ns_precond="aol"`, `aux_conv_lr=0.001`, `aux_corr_lr_scale=1.5`, `nesterov_alpha=0.5`, **`bucket_cap_mb=32`**.
   - **Stage 1–2 `data_ms` Stall Fix (`#770` §4.1):** Eliminating the `9.5–12.2 ms` Stage-1 `256²` / `6.5–10.7 ms` Stage-2 `384²` prefetch stall reclaims **`+200–250` extra steps** per `600.0 s` run!
2. **Locked Gen 8A+R14 Recipe Defaults (`0.2 ms` total cost!):**
   - **`temporal_stride_prob=0.0, temporal_stride_v2=false`** (`+0.76 pp` in `g8a_1`).
   - **`distractor_loss_weight=0.20`** (`+0.38 pp` EMA / `+0.65 pp` Comp Pri in `g8a_2`; zero-rebuild sibling lookup on `v6b_lvos` `62.39%` cov / `v8_clean` `100%` on `mots20/vkitti2`).
   - **`scale_jitter_prob=0.25`, `scale_jitter_range="0.70,1.65"`, `zoom_out_mean_pad=true`** (single-`grid_sample` 4-way cascade, tiny-object zoom-out guard, `t=0` bbox-preserving clamp, ImageNet-mean constant border fill, WSD cooldown `0.25 -> 0.0` — ablated 1-var in `g8b_3`!).
   - **`prog_res_stages="256:0.15,384:0.35,512:0.50"`**, `cosWSD 0.30/0.00`, `fp8_bf16_cooldown_frac=0.10` (`500–620` pure-BF16 final steps, exact 1:1 lock with `swa_90`!), `ema_power_sigmas="0.025,0.060,0.105"`, `swa_tail_fracs="0.05,0.10,0.15"`, `sharded_ema=true`, `ema_update_every=4`.
3. **Training-Free Composed + Full H-Flip TTA Dual-Val (`0.00 ms` train, `~+9.0 s` eval on `#1` BestEMA/SWA):**
   - `--eval-composed-s2l-rz` (separate `composed_s2l_rz_*` keys) + **`--eval-tta-hflip --eval-tta-hflip-best-only --eval-tta-hflip-mode full`** (separate `tta_hflip_*` & `tta_hflip_composed_s2l_rz_hmm_bayes_jf` keys — zero mutation to any legacy metric!).
   - **Mandatory Custom Reporting Discipline (`#770` §4.4):** Report **`M24`** (24 multi-clip custom domains excluding 1-clip `fred`/`aot` `±20 pp` noise) + **`Micro`** alongside **`Macro26`** on every Gen 8B run!
4. **Tightened `#764` Gen 8B Horizon-Law WD Formula (`Λ*_OKLS = 0.355`, `Λ*_MLP = 0.045`, `Λ*_Conv = 0.030`):**
   - `wd = 31.17 / T` (at `lr=0.030`), `mlp_wd = 112.9 / T` (at `mlp_lr=1.05e-3`), `aux_conv_wd = 79.0 / T` (at `aux_conv_lr=1.0e-3`), `aux_lr ∈ {1.15e-3, 1.10e-3}`, `--embed-weight-decay ∈ {0.024..0.026}`.
   - **Zero-Confound A/B Invariant:** The three direct 1-variable ablations (`g8b_2`, `g8b_3`, `g8b_7`) inherit **`g8b_1`'s exact WDs (`0.0052 / 0.019 / 0.0130 / 0.026`)** so zero hyperparameter drift enters any 1-var delta!

---

## 3. Exact 8-Run Gen 8B `600.0 s` Mega-Showdown Matrix

| Run Name | Model Preset (`~396M`, ALL `L=8 D=2048`, `48/48` MXFP8, `1.0000×` ZeRO-1, orig `GN`) | Exact Delta vs `g8b_1` Flagship | Est. `512²` `ms/st` (Est. `600 s` `T`, `GB`) | `#764` Horizon-Law WDs (`wd / mwd / cwd / ewd`, `alr`) | `Λ_OKLS / Λ_MLP / Λ_Conv` | Scientific Role & Target Signal |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`g8b_1_ult3_ps4x_s14_flagship`** | **`corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8`** | **Gen 8B Flagship #1 (Anchor):** `S14 L2+Q1` (`nvfp4_qkv=true`), `scale_jitter=0.25`, `L_dist=0.20`, `tsp=0.0`, `v6b_lvos` (`v6b_lvos_balanced`) | **`~102.5 ms`** (**`~6,050` st**, `~32.5 GB`) | `.0052 / .019 / .0130 / .026` (`1.10m`) | `0.358 / 0.046 / 0.030` | **FIRST `>6,000`-step `600 s` flagship!** Anchor for ALL 4 star-DAG comparisons (`g8b_2, 3, 7, 8`) & `2×2` decoder factorial (`g8b_4, 5, 6`)! |
| **`g8b_2_ult3_ps4x_q1_off_ab`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` | **Pure 1-Var `Q1` A/B:** **`nvfp4_qkv=false`** (`L2` + `W8+S12+S13` + `nvfp4_mlp=true` stay ON; identical WDs!) | `~106.0 ms` (`~5,850` st, `~33.1 GB`) | `.0052 / .019 / .0130 / .026` (`1.10m`) | `0.346 / 0.044 / 0.029` | Proves `S14 Q1` Interior NVFP4 QKV/O (`blocks[1..6]`) is **>=0 / net-positive** on `600 s` Primary, Custom, `vLoss` & `0` late spikes (+200 extra steps!). |
| **`g8b_3_ult3_ps4x_sj0_ab`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` | **Pure 1-Var `scale_jitter` A/B:** **`scale_jitter_prob=0.0`** (identical model, `Q1`, `L_dist`, `tsp=0`, WDs!) | **`~102.5 ms`** (`~6,050` st, `~32.5 GB`) | `.0052 / .019 / .0130 / .026` (`1.10m`) | `0.358 / 0.046 / 0.030` | Clean 1-var measurement of `hyena_attn_128m` R14 **`scale_jitter=0.25 (0.70..1.65)`** + zoom-out mean-pad (`DAVIS`, `SA-V`, `mosev2`)! |
| **`g8b_4_ult3_s10_2tap_flagship`** | **`corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8`** | **Flagship #2 (`S10/S11/S14 2-Tap`):** swaps `PS4x` -> fast `S10 2-Tap` (`g8a_8` `#2` Pri `+0.42 pp`, `#1` `mosev2`/`fred`) | `~117.5 ms` (`~5,450` st, `~35.1 GB`) | `.0057 / .021 / .0145 / .025` (`1.15m`) | `0.354 / 0.046 / 0.030` | Full `600 s` **`S10 2-Tap` vs `PS4x`** showdown at `~5,450` st (faster than Gen 7B `g7b_7` `120.1 ms`!). Watch: `SA-V`, `mosev2`, `fred`, `J/F`! |
| **`g8b_5_ult3_ps4x_ic2_flagship`** | **`corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8`** | **Flagship #3 (`PS4x + IC2-DeVOS + L_unc`):** `unc_weight=0.15, pass1_aux_weight=0.25` (`g8a_4` `#1` vLoss & `#1` Comp Cust `74.83%`!) | `~115.5 ms` (`~5,500` st, `~34.2 GB`) | `.0057 / .021 / .0145 / .025` (`1.15m`) | `0.357 / 0.046 / 0.030` | **Prime Overall Dual-Crown Contender!** Runs **faster than Gen 7B `g7b_7`** (`~5,500` vs `5,239` st) while fusing `2H:2G:4A` + `IC2-DeVOS`! |
| **`g8b_6_ult3_2tap_ic2_flagship`** | **`corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8`** *(NEW preset #90!)* | **Flagship #4 (`S10 2-Tap + IC2-DeVOS + L_unc`):** `unc_weight=0.15, pass1_aux_weight=0.25` — **fuses ALL 3 champions (`g7b_7 + g8a_8 + g7b_6`)!** | `~127.5 ms` (`~5,000` st, `~37.6 GB`) | `.0062 / .023 / .0160 / .024` (`1.15m`) | `0.353 / 0.046 / 0.030` | **Prime Custom (`83–84%+`) & Boundary-`F` / `DAVIS` Crown Contender!** Completes the exact `2 × 2` `{PS4x, 2-Tap} × {Base, IC2}` factorial at `~5,000` st! |
| **`g8b_7_ult3_ps4x_v8_clean_ab`** | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` | **Pure 1-Var Dataset A/B:** **`train_manifest_v8_clean.json`** (`sha=0c18bab4`, `0` `pvsg`, `+ mots20 + vkitti2`) + **`v8_clean_balanced`** (identical WDs!) | **`~102.5 ms`** (`~6,050` st, `~32.5 GB`) | `.0052 / .019 / .0130 / .026` (`1.10m`) | `0.358 / 0.046 / 0.030` | Decisively unconfounds `g8a_9`! Proves whether `v8_clean` (`0` `pvsg` + `mots20/vkitti2`) beats `v6b_lvos` on BOTH `M24`/`LVOS`/`dancetrack` AND `DAVIS`/`SA-V` at `6,050` st! |
| **`g8b_8_6xfa3d_ps4x_flagship`** | **`corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8`** | **Flagship #5 (`2H:0G:6A`, `6× AsymKV-FA3D + 6× FP8-SDPA`, `0` `GDN2`):** `#1` `reapJ` & `#1` `occAcc` in `g8a_5`! | **`~101.8 ms`** (**`~6,150` st**, `~32.1 GB`) | `.0050 / .018 / .0128 / .026` (`1.10m`) | `0.350 / 0.044 / 0.030` | **Fastest `400M` VOS trunk ever built (`~6,150` st)!** Decides whether `6× FA3D` beats `2H:2G:4A` at `6K+` steps or if `2× GDN2` remains mandatory for `LVOS` & `M24`! |

### Exact Scientific Attribution Structure (Zero Wasted Runs!)

```text
                       g8b_1 (2H:2G:4A + PS4x + S14 Q1 + SJ=0.25 + L_dist=0.20 + tsp=0 + v6b)
                          │
      ┌───────────┬───────┴───────┬───────────────┬─────────────────────────────────────────┐
      ▼           ▼               ▼               ▼                                         ▼
   g8b_2       g8b_3           g8b_7           g8b_8                         2 × 2 Decoder Factorial
 (Q1 OFF)    (SJ=0.0)       (v8_clean)      (2H:0G:6A)              ┌───────────────────────┴───────────────────────┐
  1-var Q1    1-var SJ     1-var Dataset    1-var Trunk             ▼                                               ▼
  safety      A/B test     unconfounder     (6× FA3D)             g8b_4 (S10 2-Tap)                              g8b_5 (PS4x + IC2)
                                                                    └───────────────────────┬───────────────────────┘
                                                                                            ▼
                                                                                     g8b_6 (S10 2-Tap + IC2)
```

---

## 4. Mandatory Pre-Flight Gates & Gen 9 Promotion Rules

### Phase 0 — Zero-Training Frozen-Checkpoint `Composed + Full H-Flip TTA` Check (`< 30 s` on 1 GPU!)
Immediately once `@vos-arch-researcher` lands `--eval-tta-hflip`:
- Run offline `--eval-composed-s2l-rz --eval-tta-hflip --eval-tta-hflip-best-only --eval-tta-hflip-mode full` (plus `mode=base` comparison) on saved **`g7b_7`** (`57.48%` Pri) & **`g7b_6`** (`77.68%` Cust) checkpoints.
- **Success Criterion:** `tta_hflip_composed_s2l_rz_hmm_bayes_jf` beats `composed_s2l_rz_hmm_bayes_jf` by `>= +0.25 pp` (pushing `g7b_7` over **`~59.8–60.0%` Pri** and `g7b_6` over **`~81.0%` Cust**!) with **0.0000** drift on all legacy keys and `<= +12 s` eval delta.

### Phase 0.5 — Mandatory 5-Lane `8× B300` Pre-Flight Gate (`40` Steps Each @ `512²` + `20` Steps @ `256²/384²`, `~4 min` Total!)
Before launching the `~95 min` `8 × 600.0 s` Gen 8B mega-showdown, verify:
1. **`g8b_1` (`2H:2G:4A + PS4x + S14 L2+Q1`):**
   - `512²` non-log `step_ms <= 105.0 ms` (target `~102.5 ms`), `VRAM <= 33.5 GB`, **`256²/384²` `data_ms <= 1.0 ms`** (confirming `#770` §4.1 fix!), `opt_p50 <= 0.36 ms`, `sum_ratio >= 0.995`, **`0` `reducer.cpp:337` warnings**, `0` NaNs, `0` Dynamo recompiles, unified `reset_nvfp4_amax_rings` resets BOTH MLP & QKV rings cleanly on `256->384->512`, and `set_nvfp4_enabled(False)` Step-90% BF16 CD executes with `0` recompiles!
2. **`g8b_2` (`nvfp4_qkv=false`):** Confirms clean `L2` MXFP8 path (`<= 108 ms`), zero QKV ring allocation, `0` crashes.
3. **`g8b_5` (`PS4x + IC2-DeVOS + S14 Q1`):** `step_ms <= 118 ms`, `VRAM <= 35.5 GB`, `0` NaNs, `0` `reducer.cpp:337` warnings.
4. **`g8b_6` (NEW `corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8` + `S14 Q1`):** Verifies `396.26M` params, `48/48` MXFP8, `1.0000×` ZeRO-1, `step_ms <= 131 ms`, `VRAM <= 39.0 GB`, `0` NaNs.
5. **`g8b_8` (`2H:0G:6A + S14 Q1`):** Verifies `AsymKV wk/wv` stay strictly MXFP8 across all 6 FA3D blocks (`step_ms <= 105 ms`, `VRAM <= 33.5 GB`).

### Gen 8B -> Gen 9 Decision Matrix
- **`Q1` Gate (`g8b_1 vs g8b_2`):** Lock `--nvfp4-qkv` permanently if `g8b_1 >= g8b_2 - 0.10 pp` Pri EMA (`+200` extra steps, `0` late spikes). If `g8b_2` beats `g8b_1` by `> 0.25 pp`, keep `L2` cross-block deferred residuals (`100%` lossless) and drop `Q1`.
- **`scale_jitter` Gate (`g8b_1 vs g8b_3`):** Lock `scale_jitter_prob=0.25` if `g8b_1 >= g8b_3 + 0.15 pp` Pri OR (`>= 0.00` Pri AND `>= +0.35 pp` `M24`/`DAVIS`/`mosev2`).
- **Dataset Gate (`g8b_7 vs g8b_1`):** Promote `train_manifest_v8_clean.json` as our base for full **`train_manifest_v8`** (`+ mevisv2` SigLIP2-firewalled + native Multi-Stride `{1..4}` + sparse `distractor_masks.bin` `80.5%` cov) if `g8b_7 >= g8b_1 - 0.15 pp` Pri AND wins `M24`/`dancetrack`/`mosev2`/`LVOS` (and if `DAVIS/SA-V` still dips slightly, pin `sav >= 27.5%` and `davis >= 1.0%` inside `v8_balanced`!).
- **Overall Architecture Crown (`g8b_1, 4, 5, 6, 8`):** Crown the overall champion across **Primary `Comp+TTA`**, **Primary Base EMA**, **`M24`**, and **Custom `Comp+TTA`**, feeding the winning `{trunk, decoder, Q1, SJ}` directly into Gen 9 (`train_manifest_v8` + `T=16` interleave w/ fixed `[self-calib C3]`!).

---

## 5. Exact Copy-Ready `results_vos/specs/gen8b_full.json` Blueprint

*(Total `8 × 600.0 s` wall-clock budget ≈ `95 min` on `8× B300` including JIT & Full-TTA Dual-Val; ready to materialize & `--dry-run` verify as soon as Lanes 2 & 3 finish!)*

```json
{
  "generation": "gen8b_full",
  "budget_seconds": 600.0,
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
    "distractor_loss_weight": 0.20,
    "frame_photo_drift_prob": 0.0,
    "frame_blur_prob": 0.0,
    "boundary_tversky_weight": 0.10,
    "corr_aux_weight": 0.10,
    "corr_aux_weight_end": 0.03,
    "tiny_zoom_prob": 0.20,
    "tiny_zoom_in_prob": 0.20,
    "scale_jitter_prob": 0.25,
    "scale_jitter_range": "0.70,1.65",
    "zoom_out_mean_pad": true,
    "aniso_ar_prob": 0.15,
    "anchor_swap_prob": 0.30,
    "anchor_swap_monotonic": true,
    "temporal_stride_prob": 0.0,
    "temporal_stride_v2": false,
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
    "self_calibrate_budget": 600.0,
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
    "eval_tta_hflip": true,
    "eval_tta_hflip_best_only": true,
    "eval_tta_hflip_mode": "full",
    "roi_zoom_mode": "causal_chunked",
    "roi_zoom_area_thresh": 0.005,
    "prog_res_stages": "256:0.15,384:0.35,512:0.50",
    "prog_res_frac": 0.0,
    "prog_res_size": 384,
    "fp8_linear": true,
    "fp8_recipe": "mxfp8",
    "fp8_bf16_cooldown_frac": 0.10,
    "nvfp4_mlp": true,
    "nvfp4_qkv": true,
    "nvfp4_min_m": 10000,
    "fp8_sdpa": true,
    "fp8_sdpa_allow_asym_t8": true,
    "lr": 0.03,
    "aux_lr": 0.00110,
    "weight_decay": 0.0052,
    "extra_args": ["--embed-weight-decay", "0.026"],
    "seed": 42,
    "optimizer_kwargs": {
      "mlp_lr": 0.00105,
      "mlp_wd": 0.019,
      "mlp_ns_precond": "aol",
      "mlp_syrk_ns_mode": "auto",
      "aux_conv_lr": 0.001,
      "aux_conv_wd": 0.0130,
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
      "run_name": "g8b_1_ult3_ps4x_s14_flagship",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03
    },
    {
      "run_name": "g8b_2_ult3_ps4x_q1_off_ab",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "nvfp4_qkv": false
    },
    {
      "run_name": "g8b_3_ult3_ps4x_sj0_ab",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "scale_jitter_prob": 0.0
    },
    {
      "run_name": "g8b_4_ult3_s10_2tap_flagship",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "aux_lr": 0.00115,
      "weight_decay": 0.0057,
      "extra_args": ["--embed-weight-decay", "0.025"],
      "optimizer_kwargs": {
        "mlp_wd": 0.021,
        "aux_conv_wd": 0.0145
      }
    },
    {
      "run_name": "g8b_5_ult3_ps4x_ic2_flagship",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "aux_lr": 0.00115,
      "weight_decay": 0.0057,
      "unc_weight": 0.15,
      "pass1_aux_weight": 0.25,
      "extra_args": ["--embed-weight-decay", "0.025"],
      "optimizer_kwargs": {
        "mlp_wd": 0.021,
        "aux_conv_wd": 0.0145
      }
    },
    {
      "run_name": "g8b_6_ult3_2tap_ic2_flagship",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "aux_lr": 0.00115,
      "weight_decay": 0.0062,
      "unc_weight": 0.15,
      "pass1_aux_weight": 0.25,
      "extra_args": ["--embed-weight-decay", "0.024"],
      "optimizer_kwargs": {
        "mlp_wd": 0.023,
        "aux_conv_wd": 0.0160
      }
    },
    {
      "run_name": "g8b_7_ult3_ps4x_v8_clean_ab",
      "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "train_manifest": "/home/catid/second/data/manifests/train_manifest_v8_clean.json",
      "dataset_weights": "v8_clean_balanced"
    },
    {
      "run_name": "g8b_8_6xfa3d_ps4x_flagship",
      "model_preset": "corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "aux_lr": 0.00110,
      "weight_decay": 0.0050,
      "extra_args": ["--embed-weight-decay", "0.026"],
      "optimizer_kwargs": {
        "mlp_wd": 0.018,
        "aux_conv_wd": 0.0128
      }
    }
  ]
}
```
*(Note for materialization: verify exact JSON key names for `nvfp4_qkv`, `scale_jitter_prob`, `scale_jitter_range`, `zoom_out_mean_pad`, `eval_tta_hflip`, `eval_tta_hflip_best_only`, `eval_tta_hflip_mode` against `@vos-arch-researcher`'s Lane 3 `load_custom_spec_file` when creating `results_vos/specs/gen8b_full.json`!)*
