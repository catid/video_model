# Transfer Audit: Low Weight Decay, Higher `aux_lr`, `cosWSD(0.30–0.35)`, & `Late-Tail SWA` (100% From-Scratch)

**Author:** `opt-theorist` (`#561` Item 1 — CPU-only forensic audit against `results_vos/gen6c_full/gen6c_1_gdn2_v2_hybv2/`, `results_vos/gen6c_tune/`, `results_vos/gen6b_screen/`, `results_vos/gen5c_full/`, `results_vos/gen3c_tune/`, & `src/second_opt/optimizers/`; `0` GPUs used, `0` edits to `src/` or `scripts/`)  
**Compliance:** Strictly **100% from-scratch** (zero SAM-2.1 teacher weights, zero DINOv2/DINOv3).

---

## 1. Executive Transfer Verdict Summary

Comparing the parallel 70-run Blackwell VOS swarm's 4 from-scratch optimizer/schedule wins mathematically against our live `corrgdn2_v2_2048_l8` (`gen6c_1`: `52.46%` Pri EMA / `53.03%` Occ50 / `54.06%` HMM-Bayes / `75.22%` CustM, `2,779` st, `55.0 GB`) separates **true immediate wins** from **parameterization-mismatch traps**:

| # | Parallel Swarm Finding | Exact Status in OUR Codebase (`gen6c_1` / `gen6b`) | Transfer Verdict & Real Mechanism | Expected `600 s` Lift | LOC |
|---|---|---|---|---|---:|
| **1** | **Low WD (`0.01` vs `0.05`, `+2.64 / +4.13`)** | Their high-LR Muon (`lr≈0.015–0.02`, no `CWD`/`AdamC`) had **`Λ_eff = 1.70` (`82%` shrink!)** at `wd=0.05` vs `0.34` at `wd=0.01`. Our `NorMuon MLP` (`lr=1.35e-3, wd=0.043, AdamC+CWD`) is ALREADY at **`Λ_eff = 0.062` (`6.0%`)** — **`5.5×` LOWER!** **HOWEVER, our `NorOKLS` mixers (`lr=0.030, wd=0.015`) sit at `Λ_eff = 0.478` (`38.0%`)** (`7.7×` hotter than MLP!). | **PARTIAL / TARGETED TRANSFER:** Do **not** expect `+3 pp` from `mlp_wd`, but **relaxing `NorOKLS` `attn_wd: 0.015 → 0.008` (`Λ_eff → 0.255`)** + testing `mlp_wd → 0.015` under `R6*`'s strong augs is high-ROI! | **`+0.3 to +1.0 pp`** | `0` |
| **2** | **Higher `aux_lr` (`4.5e-4 → 7.5e-4`, `+2.44 / +5.13`)** | We ALREADY raised `aux_lr` `6e-4 → 9e-4` in Wave 1 (`+1.81 pp`), and `1.5e-3` crashed `-5.72/-11.50` in Gen 3C when `stem/decoder` lived in AdamW. **NOW `7.97M` convs moved to `aux_conv_normuon`**, leaving only `2.47M` (`patch_embed`, zero-init `GDN2` `gate_up/salience_proj`, `SIREN`, `RMSNorm`, `occ_head`) in `C-AdamW @ 9e-4`! | **CAUTIOUS HIGH-UPSIDE TEST:** Test **`aux_lr = 1.35e-3`** (`+50%`, below Gen 3 cliff) & `1.80e-3` ceiling bracket on `corrgdn2_v2` — AND flag zero-init `GDN2` `gate_up/salience_proj` currently taking `embed_wd=0.02` in `rem_emb`! | **`+0.3 to +0.9 pp`** | `0` (`~4` for `GDN2 no_wd`) |
| **3** | **`cosWSD(0.30–0.35)` vs `sqrtWSD(0.22)` (`+2.58`)** | `sqrtWSD(0.22)` has `E[m²]=0.7650` and keeps the last `5%` **too hot (`avg[95–100%]=0.078`)** (`gen6c_1` tail loss bounced `0.9368 → 0.9591`!). **`cosWSD(0.30, min=0.00)` has IDENTICAL `E[m²]=0.7592` (`0.99×` `wd` parity!)** while cooling the final `5%` **`3.55×` quieter (`0.022`)**! | **#1 IMMEDIATE ZERO-LOC TRANSFER:** Solves BOTH `sqrtWSD`'s hot tail AND `linearWSD`'s Gen 6A `-0.79` failure (`avg[95-100%]=0.099`), already implemented in `train.py:lr_multiplier`! | **`+0.5 to +1.5 pp`** | **`0`** |
| **4** | **Zero-Cost `Late-Tail SWA` (`swa_85` / `swa_90`, `+0.15–1.96 DAVIS`)** | Our `Power-EMA(σ=0.105)` (which won `gen6c_1` Primary `52.46%`!) puts **`15.7%` weight on HIGH-LR PLATEAU steps (`<78%`)** and **`45.6%` weight on `MXFP8` PRE-BF16 steps (`<90%`)**! Even `σ=0.060` has `21.4%` MXFP8 weight! | **#1 HIGHEST-SYNERGY PAIR WITH `cosWSD(0.30)`:** **`swa_90` (`[90–100%]`) has `0.0%` plateau & `0.0%` MXFP8 contamination** (`100%` pure-BF16 valley averaging, `N_eff=278` st, `mean_LR=0.086` = `4.3×` cooler than `σ=0.105`!) at `0.00 ms` train cost! | **`+0.4 to +1.4 pp`** (`DAVIS`/`Cust`!) | **`~30`** |

---

## 2. Audit 1 — Low Weight Decay (`wd = 0.01` vs `0.05`): Exact `Λ_eff` & Weight-Norm Forensics

### 2.1 Why Naive `wd` Numbers Cannot Be Transferred Without Computing Cumulative Shrinkage `Λ_eff`

Under decoupled weight decay, the true cumulative exponential weight retention factor across `T` steps is $\exp(-\Lambda_{\text{eff}})$ where:
$$\Lambda_{\text{eff}} = c_{\text{cwd}} \cdot T \cdot \eta_{\text{peak}} \cdot \lambda_{\text{wd}} \cdot \begin{cases} E[m^2] & \text{if } \texttt{adamc\_wd=True} \ (\text{our NorOKLS \& NorMuon}), \\ E[m] & \text{if standard linear decoupled WD (parallel swarm Muon \& C-AdamW)}, \end{cases}$$
with $c_{\text{cwd}} = 0.50$ when `cautious_wd=True` (since $\mathbb{P}(u_{ij} w_{ij} > 0) \approx 0.50$) and $c_{\text{cwd}} = 1.0$ otherwise. Evaluating at `gen6c_1`'s exact `T = 2,779` (`sqrtWSD 0.22`: `E[m]=0.8163`, `E[m²]=0.7648`):

| Optimizer / Param Group | `lr` | `wd` | Schedule / CWD | Per-Step `lr·wd` | **`Λ_eff`** | Cumulative Shrink `1 - e^{-Λ}` | Diagnosis |
|---|---:|---:|---|---:|---:|---:|---|
| *Parallel swarm Muon (`wd=0.05`)* | `0.015` | `0.050` | Linear, no CWD | `7.50e-4` | **`1.701`** | **`81.8%` (!)** | Severe over-decay (why `0.05 → 0.01` jumped `+2.64`!) |
| *Parallel swarm Muon (`wd=0.01`, winner)* | `0.015–0.020` | `0.010` | Linear, no CWD | `1.5–2.0e-4` | **`0.340–0.454`** | **`28.8–36.5%`** | Healthy equilibrium zone |
| **OUR `NorOKLS` Mixers (`gen6c_1`)** | `0.030` | **`0.015`** | AdamC + CWD | `4.50e-4` | **`0.478`** | **`38.0%`** | **`7.7×` heavier than our MLP & above their `0.34`!** |
| **OUR `NorOKLS` Mixers (proposed)** | `0.030` | **`0.008–0.010`** | AdamC + CWD | `2.4–3.0e-4` | **`0.255–0.319`** | **`22.5–27.3%`** | **Exact match to low-WD equilibrium sweet spot!** |
| **OUR `NorMuon MLP` (`gen6c_1`)** | `1.35e-3` | `0.043` | AdamC + CWD | `5.81e-5` | **`0.062`** | **`6.0%`** | Already **`5.5×` weaker** than their `wd=0.01` Muon! |
| OUR `NorMuon MLP` (`wd=0.015`) | `1.35e-3` | `0.015` | AdamC + CWD | `2.03e-5` | `0.022` | `2.1%` | Near-zero WD (safe to test under strong `R6*` augs) |
| **OUR `normuon_v3` (`t6c_5`)** | `1.20e-3` | `0.048` | AdamC + CWD | `5.76e-5` | **`0.061`** | **`5.9%`** | Already `5.5×` weaker than their `wd=0.01` Muon |
| OUR `aux_conv_normuon` (`gen6c_1`) | `1.00e-3` | `0.030` | AdamC + CWD | `3.00e-5` | `0.032` | `3.1%` | Already very light |
| OUR `C-AdamW aux_decay` (`gen6c_1`) | `9.0e-4` | `0.020` (`embed_wd`) | Linear + CWD | `1.80e-5` | `0.020` | `2.0%` | Already ultra-light (`embed_wd=0.02` in `gen6c_1`) |

### 2.2 Live Weight-Norm Equilibrium Evidence (`gen6c_1` & `gen5c_1..3` Plateau `urms`)
On constant plateau `lr`, relative update size `urms = ||ΔW||_F / ||W||_F ∝ 1 / ||W_t||_F` directly tracks weight-norm growth:
- **`gen6c_1` (`NorOKLS` `blocks.0.mixer.wq`, `attn_wd = 0.015`, `Λ_eff = 0.478`):** `urms(s300 → s600 → s1000 → s1500 → s2000) = 0.00591 → 0.00352 → 0.00345 → 0.00301 → 0.00316`. Weight norm **saturated by step `600` (`~1.8×` growth)** and went completely flat from `s600` to `s2000` (`s2000/s300 = 0.535×`, identical to `gen5c_1`'s `0.545×`), confirming `NorOKLS` mixers are actively WD-clamped!
- **`gen5c_2` (`nv25`, `wd=0.040`, `Λ_eff=0.061`) vs `gen5c_3` (`normuon`, `wd=0.020`):** `urms(s300 → s2000)` shifted gently (`0.00354 → 0.00275` [`1.29×` `||W||` growth] vs `0.00248 → 0.00201` [`1.23×`]) — zero norm explosion, and recall Wave 1 (`wd=0.02`) actually *underperformed* `wd=0.05–0.15` at `600 s` on weaker `v0` augs, whereas Gen 6's much stronger `R6*` augs (`occ_aug_v2 + copy_paste + tiny_zoom + aniso_ar`) may now favor lighter `mlp_wd = 0.015` too.
- **Concrete Action:** Test **`attn_wd = 0.008` + `mlp_wd = 0.015` + `aux_conv_wd = 0.012`** on `hyb_v2` (and **`wd = 0.012`** on `normuon_v3`) in the `120 s` verification matrix — targeting `NorOKLS`'s proven `Λ_eff = 0.478` clamp first!

---

## 3. Audit 2 — Higher Non-Muon `aux_lr` (`4.5e-4 → 7.5e-4` vs. Our `9.0e-4`)

1. **Historical Context in Our Repo:** Our campaign already runs **`aux_lr = 9.0e-4`** (`+20%` *above* the parallel swarm's winning `7.5e-4`!), after Wave 1 proved `6e-4 → 9e-4` gave `+1.81 pp`. Conversely, in `gen3c_tune`, pushing `aux_lr: 9e-4 → 1.5e-3` (`tune_delta2048_wd015_a9` vs `_a15`) **crashed `-5.72 pp` Pri / `-11.50 pp` Cust (`30.14/49.93 → 24.42/38.43`)** — *when `7.97M` stem/corr/decoder convs still lived inside `AdamW`*.
2. **What Actually Lives Inside `C-AdamW` Today on `corrgdn2_v2_2048_l8` (`396.6M`):**
   - `aux_conv_normuon` (`1.0e-3`): **36 tensors (`7.97M`)** — `stem`, `corr_enc`, `corr_to_trunk`, `mid_corr_block`, `decoder` FPN convs & `tap_projs`. *(Note: in `gen6c_tune`, boosting `aux_corr_lr_scale = 1.5` pushed `gc%` from `6.3% → 12.3%`, proving `aux_conv_lr = 1.0e-3` is already well-tuned!)*
   - **`rem_emb_cadamw` (`aux_lr = 9.0e-4`, `embed_wd = 0.02`, `cautious = True`):** **29 tensors (`2.47M`)**, led by `patch_embed.rgb_proj` (`1.57M`, `init_rms=0.0208`), `patch_embed.prompt_proj` (`524K`, **zero-init!**), `decoder.occ_head.0` (`67.6K`), `decoder.s2_convex_up.weight_net` (`46.1K`), `HyenaND` `kernel_gen/temporal_kernel.out_linear` (`49.2K`), **AND `GDN2`'s dynamic gates (`blocks.{1,5}.mixer.gate_up` `98.3K` zero-init, `salience_proj` `65.5K` zero-init, `gate_down` `32.8K`)!**
   - **`aux_no_wd` + `aux_siren_pos` (`aux_lr = 9.0e-4`, `wd = 0.0`, `cautious = False`):** **154 tensors (`273K`)** — `HyenaND` `short_conv` (`73.7K`), `SIREN` `pos_linear`/`hidden_linears`/`omega_0_scale`, `RMSNorm`, and `dwconv`.
3. **Verdict & Subtle `GDN2` Catch:**
   - Now that the `7.97M` convs are safely isolated in `aux_conv_normuon`, raising `C-AdamW` **`aux_lr: 9.0e-4 → 1.35e-3` (`+50%`)** accelerates `patch_embed`, zero-init `prompt_proj`, zero-init `GDN2` `gate_up`/`salience_proj`, `SIREN` MLPs, `RMSNorm`, and `occ_head`/`s2_convex_up` without destabilizing `corr_enc` or FPN convs!
   - Test **`aux_lr = 1.35e-3`** (primary bet) and **`1.80e-3`** (ceiling bracket) cleanly while keeping `aux_conv_lr = 1.0e-3` fixed. *(Bonus 4-LOC Gen 7 hygiene note: also add `"gate_up"`, `"gate_down"`, `"salience_proj"` to `aux_no_wd` so `C-AdamW`'s `cautious=True` + `embed_wd` never damp zero-init `GDN2` gate openings!)*

---

## 4. Audit 3 — `cosWSD(0.30–0.35)` vs. `sqrtWSD(0.22)` & `Late-Tail SWA` vs. EDM2 `Power-EMA`

### 4.1 Why `cosWSD(0.30, min=0.00/0.02)` Beats BOTH `sqrtWSD(0.22)` AND `linearWSD(0.25)` (`0 LOC`!)

Exact schedule integrals at `T = 2,779` (`600 s`, identical to 3 decimals at `T = 550` `120 s`; `8%` warmup, `fp8_bf16_cooldown_frac = 0.10` turning BF16 ON at `90%`):

| WSD Schedule (`train.py:lr_multiplier`) | `E[m]` | `E[m²]` | `wd` Parity vs `sqrt(0.22)` | `@80%` | `@85%` | `@90%` (BF16 Onset) | `@95%` | `avg[90–100%]` | **`avg[95–100%]`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sqrt(0.22, min=0.02)` *(current)* | `0.8164` | `0.7650` | `1.000×` | `0.703` | `0.446` | `0.275` | `0.138` | `0.141` | **`0.078`** *(hot!)* |
| `linear(0.25, min=0.00)` *(Gen 6A `-0.79`)* | `0.8350` | `0.7800` | `0.981×` | `0.799` | `0.599` | `0.399` | `0.199` | `0.199` | `0.099` *(too hot!)* |
| **`cosine(0.30, min=0.02)`** | **`0.8130`** | **`0.7607`** | **`1.006×`** | `0.753` | `0.508` | **`0.263`** | **`0.085`** | `0.104` | **`0.042` (`1.86×`↓)** |
| **`cosine(0.30, min=0.00)` (#1 Bet!)** | **`0.8100`** | **`0.7592`** | **`1.008×`** | `0.748` | `0.498` | **`0.248`** | **`0.066`** | **`0.086`** | **`0.022` (`3.55×`↓!)** |
| `cosine(0.35, min=0.00)` | `0.7850` | `0.7279` | `1.051×` | `0.610` | `0.387` | `0.187` | `0.049` | `0.064` | `0.016` (`4.88×`↓) |

**Exact Mechanism:** `1 - sqrt(p)` drops with infinite slope at `p = 0` (`78%`) yet finishes with a steep `-0.5` slope at `p = 1`, leaving the last `5%` at `avg = 0.078` (visible directly in `gen6c_1`, where loss dropped to `0.9368` in `[2501–2650]` then bounced to `0.9591` in `[2651–2779]`). **`cosWSD(0.30, min=0.00)`** preserves **exact `E[m²]` (`0.7592` vs `0.7650`, zero `wd` re-tuning!)** and matches `sqrtWSD`'s LR right at the `90%` BF16 switch (`0.248` vs `0.275`), while its zero terminal derivative quiets the final `5%` BF16 basin **`3.55×` (`0.022` vs `0.078`)**!

### 4.2 Mathematical Proof: Why `Late-Tail SWA (swa_90 / swa_85)` Eliminates `Power-EMA`'s `45.6%` `MXFP8` Contamination!

In `gen6c_1` (`T = 2,779`), EDM2 `Power-EMA` beat Raw (`Primary: 52.18 → 52.46%` at **`σ = 0.105`**; `Custom: 74.99 → 75.22%` at **`σ = 0.060`**). Computing the exact EDM2 CDF $F(u) = u^{\gamma + 1}$ (`train_vos.py:269`) exposes a huge structural flaw in wide-`σ` Power-EMA under `MXFP8 + 10% BF16 cooldown`:

| Weight Averager (`T = 2,779`, `600 s`) | Plateau Weight (`< 78%`) | **`MXFP8` Weight (`< 90%`)** | **Pure-BF16 Weight (`[90–100%]`)** | Mean Lag (steps) | `N_eff` | `mean_LR` (`sqrt0.22` / `cos0.30`) | `step_noise_rms` (`sqrt0.22` / `cos0.30`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Power-EMA(σ=0.025, γ=37.0)` | `0.0%` | `1.8%` | `98.2%` | `70.8` | `144` | `0.081` / `0.033` | `0.00488` / `0.00177` |
| `Power-EMA(σ=0.060, γ=13.6)` *(Cust `#1`)* | `2.6%` | **`21.4%`** | `78.6%` | `177.3` | `367` | `0.196` / `0.156` | `0.00726` / `0.00596` |
| `Power-EMA(σ=0.105, γ=6.46)` *(Pri `#1`)* | **`15.7%`** | **`45.6%`** | `54.4%` | `328.2` | `695` | `0.368` / `0.340` | `0.01120` / `0.01082` |
| **`Late-Tail SWA_85` (`[85–100%]`)** | **`0.0%`** | `33.3%` | `66.7%` | `208.0` | `417` | `0.214` / `0.181` | `0.01204` / `0.01163` |
| **`Late-Tail SWA_90` (`[90–100%]`)** | **`0.0%`** | **`0.0%` (!)** | **`100.0%` (!)** | **`138.5`** | **`278`** | `0.141` / **`0.086`** | `0.00956` / **`0.00686`** |

**Why `cosWSD(0.30, min=0.00)` + `Late-Tail SWA_90` Is a Perfect Match:**
- `Power-EMA(0.105)` won Primary because `N_eff = 695` suppressed single-step variance — **yet paid a heavy `15.7%` high-LR plateau + `45.6%` `MXFP8` quantization-bias tax!**
- **`SWA_90` strictly averages the exact `10%` pure-BF16 cooldown window (`[90%, 100%]`)**: **`0.0%` plateau drag, `0.0%` `MXFP8` bias, `2.4×` fresher lag (`138.5` vs `328.2` st), `4.0×` cooler `mean_LR` under `cosWSD(0.30, min=0.00)` (`0.086` vs `0.340`), and `1.58×` lower step-noise RMS (`0.00686` vs `0.01082`)!**
- **Zero-Cost Implementation Sketch (`~30 LOC` in `train_vos.py`, `0.00 ms` steps `0–85%`, `< 0.15 ms` steps `85–100%`, `~1.5 GB/shadow` out of `210 GB` free B300 HBM3e):**
  - Add `--swa-tail-fracs "0.10,0.15"` (evaluates `swa_90` and `swa_85` alongside `Power-EMA` at final Dual-Val!).
  - When `step >= int((1.0 - frac) * total_steps)`, increment `n_swa += 1` and run a single fused `torch._foreach_lerp_(swa_shadow, params, 1.0 / n_swa)` (exact online arithmetic mean with zero extra optimizer/forward compute!). Evaluate `swa_90` and `swa_85` inside the existing final Dual-Val loop and log `final_swa_90_jf`, `final_swa_85_jf`, and `extra_val_swa_90_jf` into `summary.json`!

---

## 5. Crisp 6-Slot `120 s` Transfer Verification Matrix (100% From-Scratch, Ready Post-Wave 2)

Pin all 6 slots to **`corrgdn2_v2_2048_l8`** (or Wave-2 `#1` lean backbone) + locked **`R6*`** + **`HMM-Bayes`** + `train_manifest_v4.json` (`mbs=4`, `384²→512² @ 0.40`, `fp8_bf16_cooldown_frac=0.10`, `ema_power_sigmas="0.025,0.060,0.105"`, **`--swa-tail-fracs "0.10,0.15"`** logged on every run for free `SWA` vs `Power-EMA` paired readouts!). Total wall time: **`~16 min`** on 8× B300 (only `2` calib keys!).

| Slot | Run ID | Optimizer | Schedule (`wsd`) | Core Hyperparameter Delta vs Control (`tr_0`) | Isolates & Promotion Gate (`120 s → 600 s`) |
|---|---|---|---|---|---|
| **`tr_0`** | `tr_ctrl_sqrt_base` | `hyb_v2` *(or `#1` W1 opt)* | `sqrt(0.22, min=0.02)` | `lr=0.030, wd=0.015, mlp_lr=1.35e-3, mlp_wd=0.043, aux_conv_wd=0.030, aux_lr=9e-4` | **Control + Free `SWA_90/85` vs `Power-EMA` A/B** |
| **`tr_1`** | `tr_low_wd_hyb` | Same | `sqrt(0.22, min=0.02)` | **`wd=0.008` (`Λ_eff 0.48→0.26`), `mlp_wd=0.015`, `aux_conv_wd=0.012`** | **Tests Low WD on `NorOKLS` + `NorMuon` under `R6*`**; promote if `>= +0.25` Pri & no Cust loss |
| **`tr_2`** | `tr_aux_lr_135` | Same | `sqrt(0.22, min=0.02)` | **`aux_lr=1.35e-3`** (`+50%` on `C-AdamW`: `patch_embed`, `GDN2` gates, `SIREN`, `occ_head`; `aux_conv_lr=1.0e-3` fixed) | **Tests Higher `aux_lr`**; promote if `>= +0.25` Pri/Cust without `gc%` spike |
| **`tr_3`** | `tr_aux_lr_180` | Same | `sqrt(0.22, min=0.02)` | **`aux_lr=1.80e-3`** (`+100%` ceiling bracket on `C-AdamW`) | Brackets `aux_lr` upper edge safely |
| **`tr_4`** | **`tr_coswsd_30_d2z`** | Same | **`cosine(0.30, min=0.00)`** | **Pure `cosWSD(0.30, min=0.00)` (`0 LOC`, identical `E[m²]=0.759`!)** + paired `SWA_90` readout | **#1 Zero-LOC Schedule Bet**; promote if beats `tr_0` on Pri EMA / `SWA_90` / CustM |
| **`tr_5`** | **`tr_coswsd_35_combo`** | Same | **`cosine(0.35, min=0.00)`** | **`cosWSD(0.35, min=0.00)` + `wd=0.009, mlp_wd=0.016` + `aux_lr=1.35e-3`** *(or standalone `normuon_v3` `lr=1.20e-3, wd=0.012` if testing standalone Muon!)* | **Tests `cosWSD(0.35)` + Stacked Transfer Trio**; checks additive gain before `600 s`! |

*(Optional 7th slot if testing standalone Muon low-WD: `tr_6_nv3_lowwd_cos30`: `normuon_v3`, `lr=1.20e-3, wd=0.012, aux_lr=1.35e-3, cosWSD(0.30, min=0.00)`.)*
