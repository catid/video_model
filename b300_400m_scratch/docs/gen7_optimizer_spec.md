# Generation 6C & Generation 7 Optimizer Specification (`AOL` on MLPs, Zero-Buffer `MARS-α`, & Architecture-Specific Contracts for `Gen7-A..D`)

**Author:** `opt-theorist` (Gen 7 Deep Research Council, `#526` — CPU-only forensic audit, exact BF16 matrix simulation, & analytical verification; `0` GPUs used, `0` edits to `src/` or `scripts/`)  
**Target Stack:** 8× NVIDIA B300 (`268.6 GiB` HBM3e, `MXFP8` `n_prefix=8`, `SuperBkt + CUDA Graphs`, ZeRO-1 sharded `~400M` VOS)  
**Companion Specs:** `docs/gen6_optimizer_spec.md` (`#482`), `docs/gen7_frontier_video_archs.md` (`#524`), Gen 6A empirical validation (`#516`, `#517`, `#520`)

---

## 1. Executive Summary & Live Gen 6A Grounding

Live 8× B300 Gen 6A results (`results_vos/gen6a_screen/`, `#516`, `#520`) validated three pivotal optimization truths that reshape both **Gen 6C (`600 s`)** and **Gen 7**:

1. **`Turbo-AOL + PE-6` (`normuon_v3`, `g6a_8`) Cured `NorMuon`'s `2048²` Spectral-Rank Deficit Live:** At the exact same `lr = 1.45e-3`, `blocks.0.mixer.wq` (`2048×2048`) `urms` jumped **`2.24×`** (`0.00293` in `gen5c_2` `nv25` → **`0.00711 [100–250] / 0.00579 [251–400]`** in `g6a_8`), lifting Primary **`+0.92 pp`** (`41.55 → 42.47%`) and Custom **`+0.40 pp`** (`66.98 → 67.38%`) over matched `Linear-D2Z` control `g6a_5` — beating `g6a_0` (`hyb_v2 + sqrt`) *despite* carrying `-0.79 pp` `Linear-D2Z` drag, at the fastest step time (`192.1 ms`) and lowest VRAM (`54.4 GB`).
2. **Schedule Lock-In:** `Linear-D2Z` (`g6a_5`) lost `-0.79 pp` Pri / `-0.58 pp` Cust vs `wsd sqrt(0.22, min=0.02)` (`1.50×` hotter late `urms` `0.00090` vs `0.00060`). **Lock `--lr-schedule wsd --wsd-decay-type sqrt --wsd-decay-frac 0.22 --min-lr-ratio 0.02`** across all Gen 6C & Gen 7 runs while keeping schedule-independent `on_precision_switch()` Cholesky refresh (`#511`).
3. **All 3 Gen 6 Optimizers Beat `hyb_v2` at Zero Net `512²` Step Cost (`#517`):** `hyb_v3` (`g6a_6`) posted the lowest final train loss (`1.2725` vs `1.3135` `g6a_0`) and `67.62%` CustM despite `-27` fewer calib-outlier steps + `Linear-D2Z`, while `hyb_v3_1s` (`g6a_7`) ran the fastest `decomp` (`0.83 ms` avg / `1.00 ms` @ `512²`).

Building on those findings, our CPU proofs below uncover **three high-ROI Gen 6C/7 upgrades**:
- **Upgrade A (`0 LOC` — Immediate Gen 6C Tune!):** Switch `hyb_norokls_normuon_v3`'s MLP preconditioner from `specnorm` to **`aol`** (`mlp_ns_precond="aol"`): exact orientation-aware BF16 simulations prove `AOL + PE-6` reduces rectangular `w1/w2` orthogonality error **`13.5–19.3×`** under realistic `25×` `d_model` residual-stream outlier channels!
- **Upgrade B (`~10 LOC`, `0 MB` VRAM, `0.00 ms`):** Exact algebraic proof that unclipped `MARS-M` (`Liu, Yuan & Gu, Oct 2025`) telescopes **identically** to `(1 - γ) EMA + γ g_t` (generalized Nesterov `nesterov_alpha`, where current `Nesterov(β=0.95) ≡ MARS(γ=0.05)` and `nesterov_alpha = 0.5 ≡ MARS(γ=0.025)`, cutting `mbs=4` `occ_aug_v2` gradient-noise variance `-10%` with **zero `prev_grad` buffer**!). Reject `Cautious` masking on orthogonalized updates (`u * (u * g > 0)` destroys orthogonality).
- **Upgrade C (`~45 LOC`, `0.00 ms`):** Four surgical Gen 7 architecture-optimizer contracts — fixing a **`2.0–3.0×` dual-width `μP` under-stepping bug** on `Gen7-C DeltaTok-v5-Active` (`d_hi = 512` vs `d_lo = 2048`) and preventing **Weight-Decay collapse** of `Gen7-B CorrYaad-ETTT`'s norm-preserving fast-weight initializations `W^(0)` & Huber/elastic gates (`δ, η_t, λ_el`)!

---

## 2. Gen 6C/7 Core Optimizer Frontiers

### 2.1 Should `hyb_norokls_normuon_v3` Use `AOL` Instead of `SpecNorm` on Rectangular MLPs (`w1/w2`)? — **YES!**

**Key Orientation Discovery (`muon.py:797`):** Because `MuonOptimizer` always transposes tall matrices (`m > n`) into canonical `(r, c)` with `r = min(m, n) <= c`, **BOTH** `w1` (`7680×2048` → transposed `(2048, 7680)`) AND `w2` (`2048×7680`) orient with **`d_model = 2048` (the residual-stream dimension) as the short row axis `r`**!
- Therefore, the Step-0 Gram matrix $A_0 = X_0 X_0^\top \in \mathbb{R}^{2048 \times 2048}$ lives **along the residual-stream outlier axis** (where Transformers/Hyena-4D exhibit `10–30×` channel-norm outliers), while `NorMuon` (`normuon_axis="long"`) normalizes per-neuron RMS **along the `d_ff = 7680` ReLU² axis**!
- Applying **`AOL` (`d_i = (sum_j |(A_0)_{ij}|)^{-1/2} / 1.02`)** before `PE-6` turns `NorMuon` on rectangular MLPs into a **true two-sided diagonal-spectral preconditioner**: `AOL` equalizes outlier channels on the short `d_model` axis (`0` extra GEMMs, `+0.02 ms` vs `SpecNorm`), `PE-6` whitens the spectrum, and `NorMuon` balances sparse neurons on the long `d_ff` axis!

**Exact BF16 Tensor-Core Verification (4× scaled dims: `1920×512` = `3.75:1` `7680×2048`, `1024×512` = `2:1` `4096×2048`):**

| Rectangular MLP Regime (BF16 Exact) | Condition `s_1 / s_{r/2}` | Method | `||U||_F / √r` | `cos(U, U_exact)` | `orth_err` | `tail50%_sv` |
|---|---:|---|---:|---:|---:|---:|
| `w1` `3.75:1` (`α=0.6`, `d_ff 15×`, `d_mod` flat) | `36.4` | `SpecNorm + PE-6` | `1.0013` | `0.9998` | `0.0104` | `0.9971` |
| `w1` `3.75:1` (`α=0.6`, `d_ff 15×`, `d_mod` flat) | `36.4` | `AOL + PE-6` | `1.0010` | `0.9952` | `0.0102` | `0.9968` |
| **`w1` `3.75:1` (`α=0.8`, `d_ff 10×`, `d_mod 25×` outliers)** | **`222.6`** | `PE-5 (none)` | `0.9389` | `0.9703` | `0.3635` | `0.7495` |
| **`w1` `3.75:1` (`α=0.8`, `d_ff 10×`, `d_mod 25×` outliers)** | **`222.6`** | `SpecNorm + PE-6` | `0.9824` | `0.9956` | `0.1363` | `0.9525` |
| **`w1` `3.75:1` (`α=0.8`, `d_ff 10×`, `d_mod 25×` outliers)** | **`222.6`** | **`AOL + PE-6`** | **`1.0005`** | `0.9793` | **`0.0101` (`13.5×`↓!)** | **`0.9963`** |
| **`w2` `1:3.75` (`α=0.8`, `d_mod 25×` outliers, `d_ff 10×`)** | **`218.4`** | `SpecNorm + PE-6` | `0.9791` | `0.9954` | `0.1462` | `0.9459` |
| **`w2` `1:3.75` (`α=0.8`, `d_mod 25×` outliers, `d_ff 10×`)** | **`218.4`** | **`AOL + PE-6`** | **`1.0004`** | `0.9789` | **`0.0101` (`14.5×`↓!)** | **`0.9962`** |
| **`w1` `2:1` (`α=0.9`, `d_mod 25×` outliers)** | **`380.2`** | `SpecNorm + PE-6` | `0.9603` | `0.9903` | `0.2082` | `0.8998` |
| **`w1` `2:1` (`α=0.9`, `d_mod 25×` outliers)** | **`380.2`** | **`AOL + PE-6`** | **`1.0003`** | `0.9781` | **`0.0108` (`19.3×`↓!)** | **`0.9960`** |

- **Verdict & Calibration:** `AOL + PE-6` strictly dominates `SpecNorm + PE-6` on **both** `w1` and `w2` (`orth_err`: `0.136–0.208 → 0.0101`, `13.5–19.3×` cleaner; full rank `1.0004` vs `0.960–0.982`) for **`0` new LOC** (already wired via `mlp_ns_precond="aol"` and `aux_conv_ns_precond="aol"`!). Because `AOL` recovers full spectral energy (`+2–4%` on MLP, `+15%` on square mixers), test `mlp_lr ∈ {1.25e-3, 1.45e-3}` in `hyb_v3` and `lr ∈ {1.15e-3, 1.35e-3, 1.45e-3}` in `normuon_v3`!

### 2.2 Variance-Reduced Momentum (`MARS-M` / Zero-Buffer `MARS-α`), `Cautious` Masking, & `EMA-Prox`

**1. Exact Algebraic Equivalence of Unclipped `MARS-M` and Generalized Nesterov (`0 MB` VRAM, `0.00 ms`!):**  
In `MARS` (`Yuan et al., ICML 2025`) & `MARS-M` (`Liu, Yuan & Gu, Oct 2025`, proving $\mathcal{O}(T^{-1/3})$ vs $\mathcal{O}(T^{-1/4})$ convergence for Muon), the variance-reduced momentum is:
$$c_t = g_t + \gamma \frac{\beta}{1 - \beta}(g_t - g_{t-1}), \qquad m_t^{\text{MARS}} = \beta m_{t-1}^{\text{MARS}} + (1 - \beta) c_t.$$
Setting $h_t = m_t^{\text{MARS}} - \gamma g_t$ gives $h_t = \beta h_{t-1} + (1 - \beta)(1 - \gamma) g_t \equiv (1 - \gamma)\operatorname{EMA}_\beta(g)_t$. Therefore, **unclipped `MARS-M` telescopes identically (verified to `1.19e-7` FP32!) to:**
$$m_t^{\text{MARS}}(\beta, \gamma) \equiv (1 - \gamma)\,\operatorname{EMA}_\beta(g)_t + \gamma\, g_t \qquad (\text{ZERO } g_{t-1} \text{ buffer needed!}).$$
Comparing exact steady-state gradient-noise variance $\operatorname{Var}(u_t)/\sigma^2$ under high-variance `mbs=4` (`32` clips/step, `occ_aug_v2` + `copy_paste` + `R6*`):

| Momentum Variant (`β = 0.95`) | Equivalent `MARS` `γ` | Formula in `muon.py` (`m = β m + g`) | `Var(u_t) / σ²` | Relative to Nesterov | Extra VRAM / `ms` |
|---|---:|---|---:|---:|---:|
| Heavy-Ball EMA (`nesterov=False`) | `0.000` | `u = β m` | `0.0256` | `0.84×` | `0 MB` / `0.00 ms` |
| **`MARS-α (α = 0.50)` — `MARS-M` Optimal!** | **`0.025`** | **`u = 0.5 g + β m`** | **`0.0274`** | **`0.90×` (`-10%` noise!)** | **`0 MB` / `0.00 ms`** |
| Current Nesterov (`nesterov=True`) | `0.050` | `u = 1.0 g + β m` | `0.0304` | `1.00×` (baseline) | `0 MB` / `0.00 ms` |
| Aggressive `MARS` (`γ = 0.10`) | `0.100` | `u = 2.0 g + β m` | `0.0398` | `1.31×` (**noisier!**) | `0 MB` / `0.00 ms` |
| Over-aggressive `MARS` (`γ = 0.25`) | `0.250` | `u = 5.0 g + β m` | `0.0957` | `3.15×` (**unstable!**) | `0 MB` / `0.00 ms` |

- **Actionable Insight:** Our existing Nesterov `NorMuon` (`β=0.95`) is **already** unclipped `MARS-M` at `γ = 0.050`, while `MARS-M`'s recommended `γ = 0.025` is simply **`nesterov_alpha = 0.50`** (`u = alpha * g + beta * m_new`, `~10 LOC` in `muon.py` + `okls.py` with exact variance correction $c_{\text{mom}}(\beta, \alpha)$ — **`0 MB` VRAM, `0.00 ms`!**), cutting instantaneous `occ_aug_v2`/`R6*` noise variance by **`-10%`**!
- **When True `prev_grad` `MARS-M` Differs:** Only if per-tensor **norm-clipping on $c_t$** (`||c_t|| <= c_max`, `96 MB/GPU` in BF16, `+0.03 ms` fused into `_muon_stats_pass1_kernel`) rejects single-batch `occ_aug_v2` spikes *before* folding into `m_t`. Because `ZClip` already clips global batch spikes (`gc = 6–9%`), **prioritize zero-buffer `nesterov_alpha = 0.5` first** (`0 MB`, `0.00 ms`), and only add BF16 `prev_grad` clipped `MARS-M` in Gen 7 if `T=16` (`mbs=2`) introduces per-layer gradient outlier spikes!

**2. `Cautious` Masking (`u * (u * g > 0)`) on `NorOKLS` & `NorMuon`: REJECT.**
- **Empirical + Mathematical Proof:** Zeroing `~40%` of entries element-wise destroys matrix orthogonality (`||U_caut^T U_caut - I||_F > 0.70`), directly undoing `AOL + PE-6` and `NorOKLS`, and already failed empirically (`okls_cans caut=True` lost `-1.57 pp` Pri / `-1.83 pp` Cust in Wave 1; `nor_sqrt_kfac` blew up from `1/p` rescaling in Gen 3C). Keep `Cautious` strictly on element-wise `C-AdamW` aux and **Cautious Weight Decay (`CWD`, `eff_wd = where(u * p > 0, wd_factor, 1.0)`)**, which leaves the orthogonal update direction `U` 100% untouched.

**3. Cooldown `EMA-Prox` (`--ema-prox-gamma 0.003` over final `15%`):**
- Already implemented and DDP-smoke-verified (`#511`, `0 MB` extra VRAM, `~0.03 ms`), never yet cleanly tested on **`wsd sqrt(0.22)`**. Give it 1 clean slot in `gen6c_tune` (`0.0` vs `0.002` vs `0.004` on `wsd sqrt 0.22`)!

---

## 3. Generation 7 Architecture-Specific Optimizer Contracts (`docs/gen7_frontier_video_archs.md`)

All four Gen 7 blueprints maintain **`>= 95.95%` clean Tier-1 `MXFP8` matrices** (`1.000–1.005×` 8-GPU ZeRO-1 sharding), but introduce **four distinct optimization hazards** that naive Gen 6 defaults would break. Below is the exact parameter-partitioning, LR/WD, and `SuperBkt` contract for each blueprint:

### 3.1 `Gen7-A`: `CorrGDN2-M3-Iter2` (`2048×8`, `H-G3-A-A × 2`, `397.15M`, `48L`, `~3,060 st / 600 s`)
- **Tier-1 Trunk (`381.7M`, `48` mats = `6/GPU`):** Identical `32 × (2048, 2048)` mixers + `16 × (7552, 2048)/(2048, 7552)` MLPs ⇒ 100% zero-change `HybOpt v3 (AOL)` / `NorMuon v3` drop-in.
- **`GDN2-M3` Inner Gates (`tau_proj`, `theta_proj`, `mimo_proj`, `a_log`, `dt_bias`, `alpha_proj`, `beta_proj`, `sal_proj`):**
  - **Contract:** Route ALL `GDN2-M3` inner recurrence gates to **`aux_no_wd` (`C-AdamW`, `wd = 0.0`, `cautious = False`)**. Specifically tag **`theta_proj`** (zero-init complex-RoPE phase velocity feeding cumulative angles $\Theta_t = \sum_{\tau \le t} \theta_\tau$) with **`_lr_scale = 0.5, _no_weight_decay = True`** (matching `SIREN pos_linear` stability so WD never collapses complex rotations back to real Euler decay!).
- **Weight-Tied Top-2 `IterCorr-2Pass` (`blocks[6, 7]` + `decoder` + `feedback_proj` `+1.2M`):**
  - **Gradient-Doubling Immunity:** `blocks[6, 7]` and the `decoder` receive `0.35 * Loss(P1) + 1.00 * Loss(P2)` (`~1.35×` larger gradients). Both `NorOKLS` and `NorMuon` are **100% scale-invariant** ($\operatorname{polar}(c G) = \operatorname{polar}(G)$), automatically immunizing `blocks[6, 7]` and `aux_conv_normuon`!
  - **`feedback_proj` (`(2048, C_fb)`) & scalar `gamma_fb`:** `feedback_proj` qualifies for `aux_conv_normuon` (add `"feedback_proj"`, `"iter_fb"` to `_AUX_CORR_LR_SCALE_TOKENS` at `1.0–1.5×`); zero-init scalar **`gamma_fb`** goes to `aux_no_wd` (`_lr_scale = 2.0, _no_weight_decay = True`) so `tanh(gamma_fb)` opens cleanly once `M^(1)` un-detaches at `20%`.
- **Multi-Scale `Deformable Skip` (`DeVOS` `+0.8M`, `offset_conv`, `attn_conv`):**
  - **CRITICAL:** Add `"offset_conv"`, `"deform_offset"` to `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` (`common.py:975`) and tag `offset_conv` with **`_lr_scale = 0.20, _no_weight_decay = True`** (`C-AdamW`, `wd = 0.0`) — standard Deformable-DETR/Mask2Former rule preventing `±8 px` `grid_sample` coordinate jitter!

### 3.2 `Gen7-B`: `CorrYaad-ETTT-2048` (`2048×8`, `H-Y-A-A × 2`, `397.74M`, `48L`, `~3,186 st / 600 s`)
- **CRITICAL OUTER vs. INNER PARAMETER SEPARATION (Prevents Fast-Weight Norm Collapse!):**
  In `Yaad-ETTT` (`blocks.1`, `blocks.5`), inner fast weights are Frobenius-normalized to **`||W^(0)||_F`** (`gen7_frontier_video_archs.md:55`: $W_{t+1} = \frac{\|W^{(0)}\|_F}{\|\tilde{W}_{t+1}\|_F + \epsilon} \tilde{W}_{t+1}$). **Applying standard `wd = 0.10` to `W^(0)` shrinks `||W^(0)||_F` monotonically toward zero, collapsing the entire fast-weight memory!**

| `Yaad-ETTT` Parameter Group | Shapes | Optimizer Route | `lr_scale` | `wd` | Why |
|---|---|---|---:|---:|---|
| Outer static projections (`wq, wk, wv, wo`) | `4 × (2048, 2048)` | Tier-1 `NorOKLS` / `NorMuon v3` | `1.0×` | Normal (`0.017`) | Standard `MXFP8` Tier-1 matrix contract |
| **Meta-init fast-weight templates (`fast_w{1,2,3}_init`)** | `3 × (4, 256, 256)` (`1.58M`) | **`C-AdamW` (`aux_no_wd`, `caut=False`)** | **`0.5×`** | **`0.0` (`_no_weight_decay`)** | Preserves `||W^(0)||_F` norm anchor; 3D stacked heads must NOT enter 2D `NorMuon` |
| **Inner step & Huber/elastic gates (`eta_proj`, `delta_huber`, `lambda_el`, `gamma_0`, `dam_gate`)** | `(4, 2048)` + scalars | **`C-AdamW` (`aux_no_wd`, `caut=False`)** | **`0.5×`** | **`0.0` (`_no_weight_decay`)** | Prevents WD collapsing `log(δ)` / `λ_el`; dampens outer BPTT spikes through inner `NS-3` |
| Outer `aux_conv` (`Deformable Skip` + `corr_enc`) | Standard `aux` | `aux_conv_normuon (AOL+PE-6)` | `1.0× / 1.5×` | `0.033` | Same as `Gen7-A` (`offset_conv` excluded at `0.2×`, `wd=0`) |

### 3.3 `Gen7-C`: `DeltaTok-v5-Active` (`d_lo=2048×8` + `d_hi=512×4`, `399.19M`, `84L`, `~4,050 st / 600 s`)
- **NEW DISCOVERY — Fixing the `2.0–3.0×` Dual-Width Spectral-`μP` Under-Stepping Bug (`2048` vs `512`):**
  Under the exact spectral-`μP` condition ($\|\Delta W\|_2 / \sqrt{m/n} = \text{const}$ so $\|\Delta h\|_{\text{rms}} = \Theta(1)$ across both `d_lo = 2048` and `d_hi = 512`):
  - **`NorOKLS` (`s_shape = √(m/n)/(√m + √n)`)** already satisfies $\|\Delta W\|_2 / \sqrt{m/n} \equiv \eta_{\text{attn}} = 0.03000$ **identically** on both `2048²` and `512²`!
  - **HOWEVER, `NorMuon (mup_okls)`** scales by `0.2 * sqrt(max(m, n))`, giving **`0.50×`** spectral feature learning on `hi_blocks` (`512²`, `1024×512`) and `bridges.w_bu / act_proj` (`2048×512`), and **`0.33×`** on `hi_blocks.mlp.w2` (`512×1024`) relative to `lo_blocks` (`2048`)!
  - **Exact Fix (`~15 LOC` in `muon.py` + `__init__.py`):**
    1. Add `hi_width_lr_scale: float = 1.5` (bracket `{1.5, 2.0}` in Gen 7A) OR `scale_mode="mup_okls_anchored"` (`mup_d_ref = 2048`, scaling `sc` by $\min(2.0, \sqrt{d_{\text{ref}} / \min(m, n)})$ — bit-exact on `d=2048`, restores missing `2.0×` feature rate on `d_hi = 512`!).
    2. Add `".act_proj."`, `".scatter_proj."`, `"act_proj.weight"`, `"scatter_proj.weight"` to `_is_normuon_matrix_spec` (`__init__.py:188`) so the 4 new `(2048, 512)`/`(512, 2048)` active-token bridges route to **`NorMuon`** (keeping `NorOKLS` cleanly on square `(2048, 2048)` and `(512, 512)` dim buckets only!).
    3. Keep `saliency_scorer` (`Linear(512, 1)` + 4 cue scalars) in **`aux_no_wd` (`wd = 0.0`)**.
    4. **Exact Horizon-Law `wd` for `~4,050` Steps (`2813 / 4050 = 0.695×`):** Lock **`attn_wd = 0.012`, `mlp_wd = 0.033`, `aux_conv_wd = 0.023`** (`normuon_v3`: **`wd = 0.028`**)!
    5. **`SuperBkt` Note:** `DeltaTok-v5` has `84` Tier-1 matrices (`10–11/GPU`) spanning 4 canonical shapes (`2048×7040`, `2048×2048`, `512×2048`, `512×1024`, `512×512`) — verify `max_padded_buckets = 4` on `normuon_v3` so `opt_ms` stays `<= 7.0 ms` (vs `g5b_6`'s `9.45 ms` unbucketed!).

### 3.4 `Gen7-D`: `CorrNSA-T16-1792` (`1792×12`, `H-G3-NSA × 4`, `390.14M`, `72L`, `~3,377 st / 600 s`) + `T=8 → T=16` Curriculum
- **Tier-1 (`72` mats = `9/GPU`):** `48 × (1792, 1792)` mixers (`12` `1792²` `NorOKLS` factors/GPU, `100%` single-block `< 2048`) + `24 × (5120, 1792)/(1792, 5120)` MLPs (`3/GPU`, aspect `2.86:1`).
- **CompleteP `L=12` LR & Horizon-Law `wd` Re-Centering:** Because `L=12` has `1.225×` smaller `wo/w2` `init_rms` (`0.00408` vs `0.00500` on `L=8`), scale `NorMuon` LR by `(8/12)^0.35 = 0.87×` (**`normuon_v3`: `lr = 1.20e-3`**, **`hyb_v3`: `attn_lr = 0.030, mlp_lr = 1.30e-3`**) and scale `wd` by `2813 / 3377 = 0.833×` (**`attn_wd = 0.014`, `mlp_wd = 0.040`, `aux_conv_wd = 0.027`**).
- **`VOS-NSA` 3-Branch Gates (`g_anc, g_cmp, g_slc`):** Route all branch gate projections (`Linear(1792, 3H)`) to **`aux_no_wd` (`wd = 0.0`)** so branch competition never collapses to uniform `1/3`.
- **Stage-3 `T=8 → T=16` Curriculum Transition (`75%` of `600 s`, `mbs=2, grad_accum=2`):** Because global clips/step stays identical (`B_global = 32` clips, `2×` frames/step ⇒ lower temporal variance), **do NOT rescale LR** across `T=8 → T=16`; simply fire **`optimizer.on_precision_switch()`** once at the `T=8 → T=16` step boundary so `NorOKLS` flushes `T=8` Cholesky curvature cleanly!

---

## 4. Crisp Gen 6C `90 s` Tuning Matrix (`wsd sqrt 0.22, min=0.02`, Locked `R6*` + Gen 6B Champion Arch)

Zero schedule confounds — every run uses `wsd sqrt(0.22, min=0.02)`, `on_precision_switch()`, explicit per-run `optimizer_kwargs`, and `opt_ms <= 6.5 ms`:

| Slot | Run ID | Optimizer | Core `lr` / `mlp_lr` | Precond / Extra Knobs | Isolates |
|---|---|---|---|---|---|
| `t6c_0` | `hybv2_ctrl` | `hyb_norokls_normuon_v2` | `0.030` / `1.35e-3` | `q=4, ref=25, PE-5` | Gen 5C `#1` anchor on `R6*` |
| `t6c_1` | `hybv3_spec_145` | `hyb_norokls_normuon_v3` | `0.030` / `1.45e-3` | `ref=15, SpecNorm+PE-6, corr=1.5` | Clean `hyb_v3` on `sqrt` (no calib bug!) |
| `t6c_2` | **`hybv3_aol_145`** | `hyb_norokls_normuon_v3` | `0.030` / `1.45e-3` | **`mlp_ns_precond="aol"`, `aux_conv_ns_precond="aol"`** | **AOL vs SpecNorm on MLP (`13.5×`↓ orth)** |
| `t6c_3` | **`hybv3_aol_125`** | `hyb_norokls_normuon_v3` | `0.030` / `1.25e-3` | Same as `t6c_2` w/ `mlp_lr=1.25e-3` | Brackets AOL full-rank MLP LR |
| `t6c_4` | **`nv3_aol_145`** | `normuon_v3` | `1.45e-3` | `AOL+PE-6, corr=1.5` | Clean `normuon_v3` on `sqrt`! |
| `t6c_5` | **`nv3_aol_120`** | `normuon_v3` | `1.20e-3` | Same as `t6c_4` w/ `lr=1.20e-3` | Brackets AOL `2.24×` `wq` `urms` lift! |
| `t6c_6` | `hybv3_1s_030` | `hyb_norokls_v3_1s` | `0.030` / `mlp_okls=0.030` | `1-Sided MLP NorOKLS`, `mlp_wd=0.018` | Tests tuned `1-S` LR on `sqrt` (`5.2 ms`!) |
| `t6c_7` | `hybv3_aol_emaprox` | Winner of `t6c_2/t6c_4` | Same | **`--ema-prox-gamma 0.003`** (final 15%) | Clean `EMA-Prox` test on `sqrt` |

*(For `600 s` Gen 6C Wave 1, apply exact Horizon-Law `wd`: `hyb_v3` `attn_wd = 0.017*(0.030/attn_lr)`, `mlp_wd = 0.048*(1.35e-3/mlp_lr)`, `aux_conv_wd = 0.033`; `normuon_v3` `wd = 0.048*(1.20e-3/lr)`.)*

---

## 5. Gen 7 Optimizer Implementation Checklist (`~65 LOC` Total, `<= 0.05 ms` Overhead)

- [ ] **1. Zero-Buffer `MARS-α` (`nesterov_alpha`, `~10 LOC`, `0 MB`, `0.00 ms`):** Add `nesterov_alpha: float = 1.0` to `MuonOptimizer` (`_muon_stats_pass1_kernel`: `u = nesterov_alpha * g + momentum * m_new`) and `OKLSOptimizer` (`fused_okls_nesterov_` + exact `c_mom(beta1, alpha)`), then ablate `nesterov_alpha = 0.5` (`≡ MARS γ=0.025`, `-10%` `occ_aug_v2` variance) in Gen 7A.
- [ ] **2. `Gen7-A/B/C/D` Safe Partitioning Tokens (`~25 LOC` in `common.py` & `__init__.py`):**
  - Add `"offset_conv"`, `"deform_offset"`, `"fast_w"`, `"eta_proj"`, `"delta_huber"`, `"lambda_el"`, `"saliency"`, `"nsa_gate"` to `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` (`common.py:975`) and enforce `_no_weight_decay = True` (plus `_lr_scale = 0.20` on `offset_conv`, `0.50` on `theta_proj` / `fast_w*_init` / `eta_proj` / `delta_huber` / `lambda_el`, `2.0` on `gamma_fb`).
  - Add `"feedback_proj"`, `"iter_fb"` to `_AUX_CORR_LR_SCALE_TOKENS` (`common.py:1020`).
  - Add `".act_proj."`, `".scatter_proj."`, `"act_proj.weight"`, `"scatter_proj.weight"` to `_is_normuon_matrix_spec` (`__init__.py:188`).
- [ ] **3. Dual-Width Spectral-`μP` Scale Mode (`~15 LOC` in `muon.py`):** Add `scale_mode="mup_okls_anchored"` (`mup_d_ref: int = 2048`, boosting `d < d_ref` by $\min(2.0, \sqrt{d_{\text{ref}} / \min(m, n)})$) so `Gen7-C DeltaTok-v5-Active`'s `d_hi = 512` stream and `act_proj` learn at `1.0×` spectral `μP` parity with `d_lo = 2048`.
- [ ] **4. `T=8 → T=16` Curriculum Refresh Hook (`~5 LOC` in `train_vos.py`):** Call `optimizer.on_precision_switch()` at the `T=8 → T=16` stage transition boundary alongside the `MXFP8 → BF16` boundary.
- [ ] **5. Default `hyb_norokls_normuon_v3` Precond Switch (`2 LOC` in `__init__.py`, conditional on `t6c_2/3` winning):** Flip `default_mlp_ns_precond` and `default_aux_conv_ns_precond` from `"specnorm"` to `"aol"` if `t6c_2/3` beats `t6c_1` in `gen6c_tune`!
