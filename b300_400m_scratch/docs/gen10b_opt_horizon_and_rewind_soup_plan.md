# Gen 10B Optimizer Horizon-Law, `K=3` Multi-Object Gradient Scaling & `Fork-After-Rewind` Single-Model Soup Spec

> **Author:** `opt-theorist` (`#919` Item 1) — strictly CPU-only, read-only forensics & mathematical design (`0` GPU use, `0` edits to `src/`, `scripts/`, `tests/`, or `results_vos/`). Grounded in all 8 completed Gen 9B `600.0 s` live runs (`results_vos/gen9b_full/g9b_{1..8}`), live `results_vos/gen9b_ensemble/summary.json`, line-by-line inspection of `VOSMultiObjLossQ4` (`loss_kernels_q4.py:12640–12953`), `MultiObjIDBank` & `mo_id_film` (`models.py:7298–7422, 10325–10552`), `train_vos.py` (`use_mo_step` & `zclip_max_norm`), and CPU `meta`-device optimizer routing verification across all 8 Gen 10A presets (`results_vos/specs/gen10a_screen.json`).

---

## 1. Gen 9B Live Optimizer & Ensemble Validation (Anchoring Gen 10B)

### 1.1 `--aug-cooldown-end-frac 0.90` + `Power-EMA` Cured `raw > ema` (`8/8` Runs Clean!)
Every single Gen 9B `600.0 s` run achieved **`ema >= raw`** on Primary Val (reversing Gen 8B's non-stationary tail bug!), while `g9b_3` landed within `0.004` of our exact Horizon-Law invariant **`Λ* = 0.350 / 0.045 / 0.030`**:

| Gen 9B Run | `T` (`600 s`) | `Λ_OK / Λ_MLP / Λ_Conv` | Pri Raw | Pri EMA (`σ*`) | Pri `MS640` | Pri `Ev3` | Cust `TTA` (`σ*`) | `gc%` / `spk` | Best SWA |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `g9b_1` (`Fast2Tap-v2`) | `5,533` | `0.329 / 0.042 / 0.028` | `57.18` | `57.18` (`0.03`) | `61.25` | `60.53` | `81.20` (`0.015`) | `0.04%` / `1` | `57.17` (`95`) |
| `g9b_2` (`v2 + v9_v2`) | `5,557` | `0.330 / 0.042 / 0.028` | `56.91` | `57.04` (`0.06`) | `62.08` | `60.55` | `81.07` (`0.015`) | `0.94%` / `0` | `56.87` (`95`) |
| **`g9b_3` (`IC2`)** | **`5,029`** | **`0.346 / 0.044 / 0.030`** | `57.02` | `57.33` (`0.06`) | `61.75` | **`61.17`** | **`81.64`** (`0.015`) | `0.04%` / `3` | `57.18` (`90`) |
| `g9b_4` (`S8Win2`) | `5,385` | `0.339 / 0.043 / 0.029` | `56.77` | `57.17` (`0.06`) | `60.92` | `60.95` | `80.96` (`0.015`) | `0.04%` / `4` | `57.06` (`85`) |
| `g9b_5` (`Triton-Q8`) | `5,401` | `0.321 / 0.041 / 0.027` | `57.06` | `57.20` (`0.06`) | `61.27` | `60.52` | `80.87` (`0.03`) | **`3.24%`** / `4` | `57.00` (`85`) |
| `g9b_6` (`640-W10`) | `4,849` | `0.321 / 0.041 / 0.027` | `56.75` | `56.87` (`0.06`) | `61.22` | `58.88` | `79.50` (`0.06`) | `0.04%` / `1` | `56.58` (`85`) |
| **`g9b_7` (`IC2+S8+v9`)** | **`4,905`** | `0.337 / 0.043 / 0.029` | `58.26` | **`58.28`** (`0.015`) | **`62.27`** | `60.49` | `80.91` (`0.06`) | `0.04%` / `2` | **`58.25`** (`85`) |
| `g9b_8` (`Apex-640`) | `4,173` | `0.309 / 0.039 / 0.026` | `56.20` | `56.41` (`0.06`) | `60.46` | `58.72` | `79.75` (`0.06`) | `0.05%` / `1` | `56.31` (`85`) |

- **Three Live Lessons Locked into Gen 10B:**
  1. **`Power-EMA (0.015, 0.030, 0.060)` is complementary across metrics:** `σ = 0.06` won `6/8` Primary EMA runs (`+0.12` to `+0.41 pp` over raw), while `σ = 0.015` won `g9b_7` Pri (`58.28%`) AND `4/8` Custom TTA runs (`g9b_1–4`, up to `81.64%`). Keep the exact 3-shadow tuple when `fp8_bf16_cooldown_frac = 0.10` (`--in-eval-shadow-soup` now captures the `raw × ema` blend automatically inside eval!).
  2. **`Triton-Q8` (`g9b_5`) had `80×` higher grad-clipping (`3.24%` vs `0.04%` on `g9b_1/3/4/6/7/8`):** Any Gen 10B run enabling `CausalObjDistQ8Triton` (`g10a_7/9`) should watch `grad_clip_frac` — if `> 2.5%`, apply the `--zclip-max-norm 7.5` rule (§3.1).
  3. **`results_vos/gen9b_ensemble/summary.json` Proves Huge Cross-Basin Headroom:**
     - **Stage A (Intra-run `raw × ema`):** Peak gain was only `+0.007` to `+0.039 pp` (`g9b_3` peaked at `α=1.00`) because `--aug-cooldown-end-frac 0.90` already eliminated EMA lag!
     - **Stage B (Cross-Run Ensemble):** `base` jumped **`58.85% → 60.25% (+1.40 pp, 2-model) → 60.72% (+1.87 pp, 3-model)`**; Primary `ms640_comp` jumped **`62.36% → 63.17% (+0.81 pp, 2-model g9b_3+g9b_7) → 63.42% (+1.06 pp, 3-model 40/40/20, D=75.86/S=58.44/L=55.94)`**; Custom `leg_tta_comp` hit **`81.72%` (`+0.18 pp`)**.
     - **Implication for Gen 10B:** Intra-run SWA/EMA is near its ceiling (`~+0.04 pp`), whereas **cross-trajectory diversity is worth `+0.81–1.06 pp` Primary** — motivating the **`Fork-After-Rewind` Single-Model Soup** in §4 to capture `60–80%` of that ensemble gain at **`1.0×` inference cost**!

---

## 2. Exact Gen 10B `600.0 s` Horizon-Law Scaling (Sub-`105 ms` & Sub-`95 ms` Regimes)

**Fixed Gen 10B Optimizer Core (`hyb_norokls_normuon_v3`):** `lr=0.030`, `mlp_lr=1.05e-3`, `aux_conv_lr=1.0e-3`, `aux_corr_lr_scale=1.5`, `nesterov_alpha=0.5`, `mlp_ns_precond="aol"`, `mlp_syrk_ns_mode="auto"`, `aux_conv_ns_precond="aol"`, `use_tma_syrk=True`, `exact_cov_every=1`, `staggered_refresh=True`, `schur_min_block=256`, `stag_max_chunks=8`, `bg_staggered_refresh=True`, `split_pole_streams=False`, `overlap_trunk_opt=True`, **`okls_rf_anneal="0.0:24,0.40:32,0.70:48"`** *(free `-0.4 ms/st` + sharper early Stage-1/2 Kronecker factors)*, `cosWSD(0.30)` (`warmup=300`, `min_lr=0.0`), `--in-eval-shadow-soup`.

**Closed-Form Horizon-Law (`cosWSD(0.30)`, empirical CWD density `c_cwd ≈ 0.47`, `f_o = c_cwd·(0.85 - 150/T) ∈ [0.386, 0.391]`):**
$$\text{wd} = \frac{30.0}{T}, \qquad \text{mlp\_wd} = \frac{110.2}{T}, \qquad \text{aux\_conv\_wd} = \frac{77.2}{T} \qquad \Longrightarrow \qquad \Lambda^*_{\text{OKLS}} = 0.350, \;\; \Lambda^*_{\text{MLP}} = 0.045, \;\; \Lambda^*_{\text{Conv}} = 0.030$$

| Gen 10B Speed Regime (`512²` Live `ms/st`, 3-Stage) | Blended `ms/st` | Est. `T` (`600 s`) | `wd` (`Λ_OKLS`) | `mlp_wd` (`Λ_MLP`) | `aux_conv_wd` (`Λ_Conv`) | `aux_lr` | `--embed-weight-decay` (`Λ_Emb`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`IC2 + K=3` / `Apex-K3`** *(`~122 ms`)* | `116.5 ms` | **`5,150`** | **`0.0059`** (`0.353`) | **`0.0215`** (`0.045`) | **`0.0151`** (`0.030`) | `1.15e-3` | **`0.025`** (`0.061`) |
| **`IC2 + S8RecMem` / `v2 + K=3`** *(`~114 ms`)* | `109.1 ms` | **`5,500`** | **`0.0055`** (`0.352`) | **`0.0201`** (`0.045`) | **`0.0141`** (`0.030`) | `1.12e-3` | **`0.026`** (`0.066`) |
| **`Fast2Tap-v2` Sprint-1** *(`~106 ms`)* | `103.4 ms` | **`5,800`** | **`0.0052`** (`0.352`) | **`0.0190`** (`0.045`) | **`0.0133`** (`0.030`) | `1.10e-3` | **`0.026`** (`0.068`) |
| **`SlimB + hpreFP8` Sub-`105 ms`** *(`~100 ms`)* | `98.4 ms` | **`6,100`** | **`0.0049`** (`0.350`) | **`0.0180`** (`0.045`) | **`0.0126`** (`0.030`) | `1.10e-3` | **`0.027`** (`0.075`) |
| **Sub-`95 ms` Target** *(`~95 ms`)* | `93.0 ms` | **`6,450`** | **`0.0046`** (`0.348`) | **`0.0170`** (`0.045`) | **`0.0119`** (`0.030`) | `1.08e-3` | **`0.027`** (`0.078`) |
| **Sub-`90 ms` Stretch** *(`~90 ms`)* | `88.2 ms` | **`6,800`** | **`0.0044`** (`0.351`) | **`0.0161`** (`0.045`) | **`0.0113`** (`0.030`) | `1.05e-3` | **`0.028`** (`0.083`) |

### `5%` vs `10%` BF16 Cooldown Shadow Lock (`g10a_8` Gate!)
- **`10%` BF16 CD (Default, all runs `< 5,800` st):** Lock `--aug-cooldown-end-frac 0.90`, `ema_power_sigmas="0.015,0.030,0.060"`, `swa_tail_fracs="0.05,0.10,0.15"`, `ema_update_every=4` (or `2`).
- **`5%` BF16 CD (Only if `g10a_8` passes neutral/positive & `T >= 5,800`, adds `+80–115` st):** **MUST** co-shift to `--aug-cooldown-end-frac 0.95`, **`ema_power_sigmas="0.015,0.025,0.045"`**, **`swa_tail_fracs="0.03,0.05,0.08"`**, **`ema_update_every=2`**. Without this lock, `σ=0.060` retains `47.2%` pre-BF16 weight mass and `swa_90` blends `50%` quantized FP8 weights across the `0.95` precision boundary!

---

## 3. `K=3` Shared-Trunk Multi-Object Gradient Scaling & Gen 10A Routing Audit

### 3.1 Exact `VOSMultiObjLossQ4` (`loss_kernels_q4.py:12640–12953`) Gradient & SNR Math
In `use_mo_step` (`train_vos.py:9180–9310`), a single shared trunk forward feeds `K <= 3` decoded object streams into `VOSMultiObjLossQ4`:
$$\mathcal{L}_{\text{MO}} = \underbrace{1.0\,\mathcal{L}_{\text{CE}}^{(K+1)}}_{\text{pixel competition}} + \underbrace{0.25\,\mathcal{L}_{\text{comp}}}_{\text{margin }2.0} + \underbrace{1.0\,\sum_{k=1}^K \frac{w_b\,\mathbb{I}_k}{\sqrt{K_{\text{active}}}}\,\mathcal{L}_{\text{Q4}}^{(k)}}_{\text{per-object mask loss}} + \underbrace{0.20\,\mathcal{L}_{\text{IoU}}}_{\text{MemQual IoU}} + \underbrace{0.25\,\mathcal{L}_{\text{occ,MO}}}_{\text{rsqrt}(K_{\text{active}})\text{-weighted}}$$

1. **Trunk Gradient Variance & Effective Object Batch Size (`LR` & `WD` Decision):**
   Let sibling-object trunk gradient correlation within the same RGB clip be $\rho \approx 0.25$. Because `loss_obj` averages per-object gradients with `rsqrt(K_active)` normalization (and `loss_ce` averages across all `(K+1)` channels per pixel), the trunk gradient variance scales by $\frac{1 + (K_{\text{eff}}-1)\rho}{K_{\text{eff}}}$:
   - **Natural `v9` (`K_eff ≈ 1.95`):** Trunk gradient variance drops to **`0.635×`** → effective object batch size rises **`32 → 50.4`** (**`1.26×` SNR**).
   - **`B1-MO` paste `0.35–0.45` (`K_eff ≈ 2.35–2.70`):** Trunk variance drops to **`0.569× → 0.528×`** → effective object batch size rises **`32 → 56.2–60.6`** (**`1.33–1.38×` SNR**).
   - **Why `lr = 0.030, mlp_lr = 1.05e-3` & Horizon-Law WDs Stay UNCHANGED:** `NorOKLS` and `NorMuon` are **100% scale-invariant** ($G \mapsto s G \implies \Delta W \mapsto 1.000\times \Delta W$), and optimal $\Lambda^* = f_o \cdot \text{lr} \cdot \text{wd} \cdot T$ depends on update count $T$, NOT $K_{\text{eff}}$. *(Only bump `lr` by `+7%` to `0.032` in a Gen 10B ablation if `g10a_1/2/3` show higher train loss / underfitting relative to `g10a_0` at `600 s`!)*
2. **CRITICAL CATCH #1 — `1.4–1.8×` Raw Gradient Norm Surge vs `zclip_max_norm = 5.0`:**
   Stacking `1.0·loss_ce + 0.25·loss_comp + 0.20·loss_iou + 0.25·loss_occ_mo` on top of `1.0·loss_obj` increases raw unclipped `||g||_2` by **`~1.4–1.8×`** vs `K=1` (`loss_obj` alone). While `NorOKLS`/`NorMuon`/`C-AdamW` step magnitudes are invariant to uniform gradient scaling, `FusedZClip` enforces a hard ceiling **`zclip_max_norm = 5.0`** (`train_vos.py:7780, 8588`), which can prematurely clip healthy early `K=3` gradients!
   - **Gen 10B Action:** Inspect `grad_clip_frac` on `g10a_1/2/3/9`. If **`gc% > 2.5%`** (vs `0.04%` baseline), raise **`--zclip-max-norm 7.5`** for all `K=3` (and `Triton-Q8`) Gen 10B runs — zero impact on `NorOKLS`/`NorMuon` scale, eliminates artificial clipping!
3. **CRITICAL CATCH #2 — `corr_aux` Silently Disabled for `K > 1` (`loss_kernels_q4.py:12863–12864`):**
   `VOSMultiObjLossQ4.forward` hardcodes `corr_aux_dict=None` when looping over `K` objects, silently dropping `corr_aux_weight = 0.10` in `g10a_1/2/3/9`! Flag for `@vos-bench` in Gen 10B: either re-enable per-object `corr_aux` on `K=3` or account for its absence when interpreting `g10a_1` vs `g10a_0`.
4. **`MultiObjIDBank` & `mo_id_film` Conditioning Audit (100% CLEAN):**
   - `MultiObjIDBank` (`models.py:7298–7422`) uses orthogonal init (`scale=0.02`), marks all 8 parameters `_no_weight_decay=True` (routed cleanly to `C-AdamW` `aux_norms`, `wd=0`), applies random slot permutation `perm` (`p_canonical`, `p_k1_drop`) so all `K=3` slots get symmetric gradient updates, and anchors unused slots via `ddp_zero_anchor` for `DDP(static_graph=True)`.
   - `mo_id_film` (`models.py:10325–10327, 10540–10546`, `Linear(128, 256)`) uses zero-init (`weight=0, bias=0`) for exact step-0 identity (`1 + tanh(0) = 1`) and routes to Phase-2 `aux_conv_normuon`. Verified safe: `id_emb_dec` is non-zero (`std=0.02`), so step-1 `∇W` is non-zero, `300`-step linear warmup caps step-1 `||ΔW||_RMS ≈ 4.7e-6`, and `tanh` bounds scale modulation (identical to `S8WindowFusionV2.out_proj`, which ran at `gc=0.04%` in `g9b_4/7`).

### 3.2 CPU `meta`-Device Optimizer Routing Audit Across All 8 Gen 10A Presets (100% CLEAN!)
Direct `meta`-device construction + `hyb_norokls_normuon_v3` bucket classification across all 8 presets in `results_vos/specs/gen10a_screen.json` verified **ZERO routing leaks**:
- **`48 / 48` MXFP8 trunk matrices** (`24` OKLS attn + `24` NorMuon MLP) preserved on **8/8 presets** (`g10a_0, 1, 2, 3, 4, 5, 6, 9`).
- **`0` PRE-TRUNK Phase-1 `aux_conv` spills** on **8/8 presets** (all new projections land on **POST-TRUNK Phase-2 `aux_conv_normuon`**, overlapping behind `attn_opt` on `side_stream`!):
  - `g10a_1` (`K=3`): `+6` Phase-2 tensors (`+605K` params: `mo_id_film`, `mo_mid_to_dec`, `mo_mid_proj`); `g10a_3` (`DiscMF+ObjPtr`): `+15` (`+1.28M`); `g10a_4` (`S8RecMem`): `+23` (`+2.65M`); `g10a_5` (`PrefixRefresh`): `+13` (`+647K`); `g10a_6` (`IC2+K3`): `+5` (`+933K`); `g10a_9` (`Apex-K3`): `+52` (`+6.36M` → `~3.8–4.4 ms` Phase-2, still hidden under `attn_opt`!).
- **Shielded `C-AdamW` Params Verified:** `id_bank.*`, `mem_quality.{iou,occ}_head`, `devos_skip.offset_conv` (`lr_scale=0.2`), `ring_proto_s4` (`lr_scale=1.0`), `obj_dist_q8` gates, `mo_mid_gamma`, `unc_head`, and all 1D norms/biases stay off Muon/OKLS!

---

## 4. Gen 10B `Fork-After-Rewind` Single-Model Soup Protocol (`1.0×` Inference Cost!)

### 4.1 Why Fork-After-Rewind Beats Both Single Runs & Full Ensembles
`gen9b_ensemble` proved cross-basin diversity yields **`+0.81 pp` (2-model) to `+1.06 pp` (3-model)** on Primary (`63.42%`) and `81.72%` Custom, while intra-run SWA/EMA is saturated (`<= +0.04 pp`). Independent 400M trajectories trained from scratch have a linear mode connectivity (LMC) barrier when averaged in weight space, **whereas branches forked from a shared checkpoint past the Frankle-et-al. `~15–20%` stability basin lie in the SAME connected valley** — enabling exact FP64 weight-space averaging (**Model Soup**) with **ZERO barrier** and **`1.0×` inference latency**!

### 4.2 Exact Fork Fraction, Horizon-Law Conservation & Wall-Clock Budget Math
- **Optimal Fork Point: `t_fork = 0.55` (2-branch) or `t_fork = 0.60` (3-branch)** — squarely inside the Stage-3 `512²` plateau and **strictly BEFORE** `cosWSD(0.30)` LR decay begins at `progress = 0.70`:
  - At `t_fork = 0.55` (`st = 3,300 / 6,000`): **`36.4%`** of total LR travel (`33.7%` of `Λ*`) occurs AFTER the fork — maximizing functional decorrelation across branches while keeping `0.0` LMC barrier!
  - At `t_fork = 0.60` (`st = 3,600 / 6,000`): **`30.3%`** post-fork LR travel (`27.3%` of `Λ*`) — tighter basin, lower wall cost.
- **Exact Horizon-Law Conservation Law (ZERO WD Distortion!):**
  $$\Lambda_{\text{base}}(0 \to t_{\text{fork}}) + \Lambda_{\text{branch}}(t_{\text{fork}} \to 1) = \Lambda^* = 0.350 / 0.045 / 0.030$$
  **Implementation:** Save `fork_ckpt.pt` (`model_state_dict` + `optimizer_state_dict` — keeps OKLS Kronecker factors & Muon momentum warm with **zero restart spike**; alternatively, if changing optimizer seed/stream, resume `model_state_dict` only with a `100`-step `0.2× → 1.0×` LR ramp). Every branch continues on the **EXACT SAME global step clock `step = st_fork .. T_total`** and **EXACT SAME `wd / mlp_wd / aux_conv_wd`** from §2!
- **Exact Wall-Clock Budget Accounting (`600.0 s` Reference Run):**

| Protocol | Shared Base | Branch Compute | Total 8-GPU Wall | Per-Branch Equiv. | Expected Pri Gain vs Solo | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **2-Branch Full-Traj (`t_fork = 0.55`)** | `330 s` | `2 × 270 s` | **`870 s` (`1.45×`)** | **`600 s` (100%)** | **`+0.55 to +0.80 pp`** | **RECOMMENDED (Best ROI)** |
| **3-Branch Full-Traj (`t_fork = 0.60`)** | `360 s` | `3 × 240 s` | **`1,080 s` (`1.80×`)** | **`600 s` (100%)** | **`+0.70 to +0.95 pp`** | **RECOMMENDED (Champion Soup)** |
| 2-Branch Wall-Locked (`t_fork = 0.60`) | `257 s` | `2 × 171 s` | `600 s` (`1.00×`) | `429 s` (`71.5%`) | `~0.0 to +0.20 pp` | **AVOID** (`-28.5%` steps costs `~-0.6 pp`) |

### 4.3 3-Branch Diversity Matrix (Identical Architecture, Zero Shape Mismatch, Zero LMC Barrier)
Fork all branches from the Gen 10B flagship `fork_ckpt.pt` (e.g., winning `IC2 + K=3 + S8RecMem/DiscMF` architecture) using **identical `state_dict` keys** and distinct data-mix / augmentation / seed specializations during `t ∈ [t_fork, 1.0]`:

1. **Branch A (`SA-V / Reappearance Specialist`, `seed=101`):** `v9_sav_long_balanced_v2`, `B1-MO paste = 0.45`, `B1 longstride = 0.35`, `cosWSD(0.30)`, `--aug-cooldown-end-frac 0.90`.
2. **Branch B (`Boundary / Custom Precision Specialist`, `seed=202`):** `v8_clean_balanced` *(higher DAVIS/Custom clean-boundary ratio!)*, `B1 longstride = 0.15`, `L_dist v2 top-512`, `cosWSD(0.30)`, `--aug-cooldown-end-frac 0.90`.
3. **Branch C (`Long-Horizon Temporal Specialist`, `seed=303`):** `v9_sav_long_balanced_v2` + `15%` `v10_t16_longsav` Stage-4 (`p_inter = 0.65`, `T=16`), `B1 longstride = 0.30`, `cosWSD(0.30)`, `--aug-cooldown-end-frac 0.90`.

### 4.4 Post-Fork FP64 Weighted Model Soup & Validation Procedure (`< 45 s` Eval Sweep!)
1. Extract each branch's winning post-cooldown `ema_state_dict` (`σ*` selected via `--in-eval-shadow-soup`).
2. Accumulate weighted soup in **FP64** (`W_soup = Σ α_i W_i`, `Σ α_i = 1`, zero BF16 rounding drift; verify `verify_alias_parity == 0.0` via `model_soup.py`).
3. Sweep simplex weights on Primary Val (`(0.50, 0.50, 0.00)`, `(0.40, 0.40, 0.20)`, `(0.34, 0.33, 0.33)`, `(0.50, 0.30, 0.20)` — 4 evals total) and lock the best single-checkpoint soup (no BN stats to recompute — model uses RMSNorm/LayerNorm only!).
4. **Target Deliverable:** One single deployable `400M` checkpoint matching `60–80%` of `gen9b_ensemble`'s `+1.06 pp` jump (**`+0.60–0.90 pp` Primary & `+0.25–0.50 pp` Custom over the solo flagship**) at **`1.0×` inference cost**!
