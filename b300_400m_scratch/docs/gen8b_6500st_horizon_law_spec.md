# Gen 8B `600.0 s` (`5,000–6,500`-Step) Horizon-Law & `μP` Scaling Spec

> **Scope:** Strictly CPU-only optimization spec (`0` GPU use, `0` edits to `src/`, `scripts/`, `tests/`, or `results_vos/`), built on live Gen 7B `600.0 s` (`g7b_1..8`) forensics, live 8-GPU Gen 8A Gate latencies (`#760`, `S11 + Wave-4 TMA SYRK`, `opt_min = 0.304 ms`), `S14` Q1 Interior NVFP4 QKV/O (`#762`), and exact `μP` + parameter-routing introspection across all Gen 8A/8B 400M presets.

---

## 1. Live Gen 7B `600.0 s` Empirical Refinement (`T = 4,282–5,239` Steps)

Under `cosWSD 0.30/0.00` (`E[m] = 0.8102`, `E[m²] = 0.7594`, `c_cwd = 0.50` → `f_OKLS = f_MLP = f_Conv = 0.3797`, `f_Emb = 0.4051`), the cumulative Cautious-WD shrinkage integral is $\Lambda_g = f_g \cdot \eta_g \cdot \lambda_g \cdot T$ (fractional norm shrink $1 - e^{-\Lambda_g}$):

| Live Gen 7B Run (`600.0 s`) | `T` | `wd / mwd / cwd / ewd` (`alr`) | `Λ_OKLS / Λ_MLP / Λ_Conv / Λ_Emb` | Pri EMA | Raw | RZ+H | Cust EMA | `vL` | Best Shadow / SWA | `gc%` / Sp |
|---|---:|---|---|---:|---:|---:|---:|---:|---|---|
| `g7b_7_ult3_2h2g4a_ps4x_nvfp4` (**#1 ALL-TIME**) | `5,239` | `.0058/.021/.015/.025` (`1.15m`) | **`0.346 / 0.044 / 0.030 / 0.061`** | **`57.48`** | **`57.37`** | **`58.68`** | `76.05` | **`1.2571`** | `0.105` / `swa_95(57.30)` | `2.58%` / `4` |
| `g7b_1_2tap_s9_mxfp8_ctrl` | `4,622` | `.0068/.024/.017/.025` (`1.15m`) | `0.358 / 0.044 / 0.030 / 0.054` | `56.78` | `56.66` | `58.37` | `76.55` | `1.2749` | `0.060` / `swa_85(56.65)` | `2.70%` / `4` |
| `g7b_4_ps4x_s9_nvfp4_flagship` | `5,170` | `.0058/.021/.015/.025` (`1.15m`) | `0.342 / 0.043 / 0.029 / 0.060` | `56.73` | `56.42` | `58.44` | `76.01` | `1.2772` | **`swa_90`** (`+0.37` vs `0.105`) | `2.61%` / `1` |
| `g7b_2_2tap_s9_nvfp4_ult` | `4,674` | `.0068/.024/.017/.025` (`1.15m`) | `0.362 / 0.045 / 0.030 / 0.054` | `56.68` | `56.29` | `58.03` | `75.91` | `1.2767` | `0.105` / `swa_95(56.29)` | `2.67%` / `5` |
| `g7b_6_2tap_ic2_devos_nvfp4` (**#1 Cust**) | `4,302` | `.0080/.028/.020/.025` (`1.20m`) | `0.392 / 0.048 / 0.033 / 0.052` | `56.35` | `55.90` | `57.17` | **`77.68`** | `1.2720` | `0.105` / `swa_85(56.02)` | `2.91%` / `1` |
| `g7b_5_ps4x_ic2_devos_nvfp4` | `4,726` | `.0068/.024/.017/.025` (`1.15m`) | `0.366 / 0.045 / 0.031 / 0.055` | `56.12` | `55.85` | `57.51` | `76.82` | `1.2713` | `0.060` / `swa_85(56.11)` | `3.70%` / `4` |
| `g7b_3_ps4x_s9_mxfp8` | `5,117` | `.0058/.021/.015/.025` (`1.15m`) | `0.338 / 0.043 / 0.029 / 0.060` | `55.98` | `55.64` | `58.21` | `76.35` | `1.2845` | `0.105` / `swa_90(55.64)` | `2.44%` / `3` |
| `g7b_8_ps4x_nvfp4_stage4_t16_inter50` | `4,282` | `.0068/.024/.017/.025` (`1.15m`) | `0.332 / 0.041 / 0.028 / 0.050` | `55.36` | `55.19` | `56.58` | `75.69` | `1.3005` | `0.060` / `swa_90(55.34)` | `3.85%` / `4` |

### Tightened Gen 8B Invariant Laws (Refined from Gen 6E's `0.385/0.048/0.033` to Live `5.2K`-Step Optimum)
- **`NorOKLS` (`Λ*_OKLS = 0.355 ± 0.015`, `29.9%` norm shrink):** $\lambda_{\text{attn}}(T) = \mathbf{0.935 / (\eta_{\text{attn}} \cdot T)}$ (`= 31.17 / T` at `lr=0.030`; `= 35.96 / T` at `L=12 lr=0.026`).
- **`NorMuon MLP` (`Λ*_MLP = 0.045 ± 0.002`, `4.4%` norm shrink):** $\lambda_{\text{mlp}}(T) = \mathbf{0.1185 / (\eta_{\text{mlp}} \cdot T)}$ (`= 112.9 / T` at `mlp_lr=1.05e-3`).
- **`aux_conv_normuon` (`Λ*_Conv = 0.030 ± 0.002`, `3.0%` norm shrink):** $\lambda_{\text{conv}}(T) = \mathbf{79.0 / T}$ (at `aux_conv_lr=1.0e-3`, `aux_corr_lr_scale=1.5`).
- **`C-AdamW` (`aux_lr` & `--embed-weight-decay`, R10 Decoupling):** Taper `aux_lr` smoothly `1.15e-3 → 1.10e-3` and raise `--embed-weight-decay` `0.024 → 0.027` (`Λ_Emb ≈ 0.056–0.078`) across `T = 5,000 → 6,500` so stem/decoder/embedding heads do not over-drift in Stage 3 (`512²`).
- **`S14` (`2e2a2fc`, `#762`) Q1 Interior NVFP4 QKV/O Compatibility:** Keeping `blocks[0, last]` and `AsymKV wk/wv` strictly MXFP8 alongside `fp8_bf16_cooldown_frac = 0.10` (`510–650` pure-BF16 final steps) preserves `NorOKLS` Fisher conditioning on `QKV/O` while adding `-2.08 ms @ 512²` (`+100..150` extra steps per `600 s`).

---

## 2. Exact Gen 8B `600.0 s` Horizon-Law Optimizer Table (`5,000–6,500` Steps)

**Fixed Wave-4 `hyb_norokls_normuon_v3` knobs across all Gen 8B runs (`opt_min = 0.304 ms` overlapped):**
`overlap_trunk_opt=True`, `use_tma_syrk=True`, `exact_cov_every=1`, `staggered_refresh=True`, `refresh_freq=24`, `nesterov_alpha=0.5`, `mlp_ns_precond="aol"`, `mlp_syrk_ns_mode="auto"`, `aux_conv_lr=1.0e-3`, `aux_conv_ns_precond="aol"`, `aux_corr_lr_scale=1.5`, `fp8_bf16_cooldown_frac=0.10`, `3-stage 256:0.15,384:0.35,512:0.50`, `cosWSD 0.30/0.00`.

| Gen 8B Architecture / Speed Regime | `512²` Lat (Est.) | Est. `T` (`600 s`) | `lr` | `mlp_lr` (`scale_mode / γ`) | `aux_lr` | `wd` (`Λ_OKLS`) | `mlp_wd` (`Λ_MLP`) | `aux_conv_wd` (`Λ_Conv`) | `--embed-weight-decay` (`Λ_Emb`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`L=12 D=1536 d_ff=7424` Opt C** *(Best μP)* | `~124–125 ms` | `5,000–5,200` | **`0.026`** | **`0.90e-3`** (`mup_okls_anchored / 0.65`) | `1.15e-3` | **`0.0071`** (`0.357`) | **`0.026`** (`0.045`) | **`0.0155`** (`0.030`) | **`0.024`** (`0.057`) |
| **`L=12 D=1536 d_ff=7424` Opt A** *(1-knob)* | `~124–125 ms` | `5,000–5,200` | **`0.026`** | **`0.95e-3`** (`mup_okls / 0.50`) | `1.15e-3` | **`0.0071`** (`0.357`) | **`0.025`** (`0.046`) | **`0.0155`** (`0.030`) | **`0.024`** (`0.057`) |
| **`L=8 Y-128 CorrYaad` (`2H:2Y:4A`)** | `~115–116 ms` | `5,350–5,550` | `0.030` | `1.05e-3` (`mup_okls / 0.50`) | **`1.10e-3`** | **`0.0057`** (`0.354`) | **`0.021`** (`0.046`) | **`0.0145`** (`0.030`) | **`0.025`** (`0.061`) |
| **`L=8 IC2-DeVOS + L_dist`** | `~115–116 ms` | `5,300–5,550` | `0.030` | `1.05e-3` (`mup_okls / 0.50`) | `1.15e-3` | **`0.0057`** (`0.354`) | **`0.021`** (`0.046`) | **`0.0145`** (`0.030`) | **`0.025`** (`0.063`) |
| **`L=8 2H:2G:4A / PtrBank` (`S11` live)** | `110.0–110.5 ms` | `5,500–5,650` | `0.030` | `1.05e-3` (`mup_okls / 0.50`) | `1.15e-3` | **`0.0056`** (`0.354`) | **`0.020`** (`0.044`) | **`0.0140`** (`0.030`) | **`0.025`** (`0.065`) |
| **`L=8 2H:2G:4A / PtrBank` (`+S12/13/14/W8`)** | `~101–103 ms` | `5,900–6,050` | `0.030` | `1.05e-3` (`mup_okls / 0.50`) | **`1.10e-3`** | **`0.0052`** (`0.355`) | **`0.019`** (`0.045`) | **`0.0130`** (`0.030`) | **`0.026`** (`0.070`) |
| **`L=8 2H:0G:6A` (`6×` FA3D, `+S12/13/14/W8`)** | `~100–102 ms` | `6,150–6,250` | `0.030` | `1.05e-3` (`mup_okls / 0.50`) | **`1.10e-3`** | **`0.0050`** (`0.353`) | **`0.018`** (`0.044`) | **`0.0128`** (`0.030`) | **`0.026`** (`0.072`) |
| **`L=8 2H:0G:6A` (`+F1b` `~92–95 ms` avg)** | `~97–100 ms` | `6,450–6,550` | `0.030` | `1.05e-3` (`mup_okls / 0.50`) | **`1.10e-3`** | **`0.0048`** (`0.355`) | **`0.017`** (`0.044`) | **`0.0122`** (`0.030`) | **`0.027`** (`0.078`) |

*(Note: exact `optimizer_kwargs` keys in `src/second_opt/optimizers/__init__.py:392-425` are `"mlp_scale_mode"`, `"mup_gamma"`, `"mup_d_ref": 2048`; `--embed-weight-decay` is passed via `extra_args`. `Λ` values above are evaluated at each row's midpoint `T`.)*

### Shadow Averaging (`Power-EMA` + `SWA` Tail) at `T = 5,100–6,500`
Keep **`ema_power_sigmas="0.025,0.060,0.105"`** + **`swa_tail_fracs="0.05,0.10,0.15"`** (`ema_update_every=4`, `sharded_ema=True`):
- At `T = 5,100 → 6,500`, `10%` pure-BF16 cooldown spans **`510 → 650` steps** — **exact 1:1 lock with `swa_90` (`510 → 650` steps)**, which already beat `ema_0.105` by `+0.37 pp` on `g7b_4` (`SA-V` stability under NVFP4→BF16 handoff!).
- Exact EDM2 `N_eff = T / (γ + 1)` spans **`349 → 444` steps** for `σ = 0.060` (`γ = 13.633`, fully inside BF16 cooldown) and **`684 → 872` steps** for `σ = 0.105` (`γ = 6.457`, #1 on `g7b_7`). No wider `σ` (`0.160` = `1,235–1,574` st) is needed because it blends pre-cooldown NVFP4 weights excessively.

---

## 3. Exact `μP` Width (`2048 → 1536`, `d_ff 7680 → 7424`) + Depth (`L=8 → L=12`) Proof

Audited directly against `models.py:7047-7072` (`_init_vos_block_weights`), `okls.py:681-696` (`compute_mup_shape_scale`), and `muon.py:1568-1601` (`muon_scale_factor`) for `corrgdn2_l12_1536_asym_mfbank_ps4x_2048` (`3H:3G:6A`, `395.34M`):

1. **Initialization Catch (`models.py:7051`):** `init_std = min(0.02, 1/sqrt(D))` clamps **both** `D=2048` (`0.0221`) and `D=1536` (`0.0255`) to identical `0.02000`, while `resid_std = init_std / sqrt(2L)` cleanly scales `wo` and `w2` init down by **`sqrt(8/12) = 0.8165×`** (`0.00500 → 0.00408`).
2. **`NorOKLS` (`(1536,1536)` vs `(2048,2048)`):** `s_shape = sqrt(m/n)/(sqrt(m)+sqrt(n)) = 0.5/sqrt(D)` increases **`1.1547×`** (`0.011049 → 0.012758`), so single-layer spectral update norm `||ΔW||_op ≈ s_shape · sqrt(D) · lr = 0.5 · lr` is **100% width-invariant**. However, summing across `L=12` vs `L=8` layers at unadjusted `lr = 0.030` yields **`sqrt(12/8) = 1.2247×` (`+22.5%`) hotter depth-accumulated residual variance** against `0.8165×` `wo` init.
   - **Fix:** Scale **`lr: 0.030 → 0.026`** (`0.867×`, matching CompleteP depth-`μP` between `1/sqrt(L)` and `1/L^0.35`) and preserve `Λ*_OKLS = 0.355` via `wd = 0.935 / (0.026 · 5100) = 0.0071`.
3. **`NorMuon MLP` (`(7424↔1536)` [`4.83×` expansion] vs `(7680↔2048)` [`3.75×` expansion]):**
   For a polar-normalized update `U` (`||U||_2 ≈ 1`), aligned activation change is `||Δh||_RMS = lr · s(m,n) · sqrt(n/m)` (and isotropic `w2` change is `lr · s(m,n)`). Relative to our live `L=8 D=2048` reference (`mup_okls, γ=0.50, mlp_lr=1.05e-3`):

| `L=12 D=1536 d_ff=7424` Config | `w1` Aligned (`7424×1536`) | `w2` Aligned (`1536×7424`) | `sqrt(12/8)·w2` (Depth Resid) | `w2` Isotropic | Verdict |
|---|---:|---:|---:|---:|---|
| **Unadjusted** (`mup_okls, γ=0.50, 1.05e-3`, live in `g8a_7`) | `0.8660×` | **`1.0476×`** (`+4.8%`) | **`1.2830×`** (**`+28.3%` hot!**) | `0.9228×` | `w2` over-hot from `4.83×` aspect ratio + `1.5×` depth! |
| Raw `mup_okls_anchored, γ=0.50, 1.05e-3` *(DO NOT USE)* | `1.0000×` | `1.2097×` | **`1.4815×`** (`+48.2%` hot!) | `1.0655×` | Severely over-hot; never use at raw `1.05e-3`. |
| **Option C1 (Recommended):** `mup_okls_anchored, γ=0.65, 0.90e-3` | **`0.8571×`** | **`0.9213×`** | **`1.1283×`** | `0.8115×` | **Best balanced width+depth `μP`** (0 LOC; within `7%` across `w1/w2`!). |
| **Option C2 (Conservative):** `mup_okls_anchored, γ=0.65, 0.86e-3` | **`0.8190×`** | **`0.8803×`** | **`1.0782×`** | `0.7754×` | Use if `g8a_7` has `gc% > g8a_0 + 1.5%` or spikes (`>2`). |
| **Option A (Simplest 1-knob):** `mup_okls, γ=0.50, 0.95e-3` | `0.7835×` | **`0.9478×`** | **`1.1608×`** | `0.8349×` | Clean fallback if keeping default `scale_mode`. |

   - **Live `g8a_7` (`120 s`) Diagnostic Gate:** Because `g8a_7_l12_d1536_deep` runs unadjusted `(0.030, 1.05e-3, mup_okls 0.50)`, inspect its `grad_clip_frac` & late `gn` vs `g8a_0`: if `g8a_7` runs hotter (`gc% > g8a_0 + 1.0%`), deploy **Option C1** (`0.90e-3`, or **C2** `0.86e-3` if `> +1.5%`); if `g8a_7` is already calm (`gc% <= g8a_0 + 0.5%`), **Option C1** (`0.026 / 0.90e-3`) remains optimal for `600 s`.
4. **`C-AdamW` (`aux_lr`) & `aux_conv_normuon`:** `patch_embed` (fixed fan-in `768`/`256`) and FPN decoder (`256/192/64`) are `Θ(1)` width-invariant; low-rank `GDN2` gates (`gate_down/salience/vis_proj`) scale `(2048/1536) · sqrt(8/12) = 1.089× ≈ 1.0×` → keep **`aux_lr = 1.15e-3`** and **`aux_conv_lr = 1.0e-3`** **unchanged**.

---

## 4. CPU-Verified Parameter Routing, 8-GPU Sharding & `Y-128 CorrYaad-ETTT` `600 s` Audit

All 6 Gen 8A/8B presets were audited on CPU via `partition_vos_model` + `build_sharding_plan(world_size=8)` + `create_optimizer("hyb_norokls_normuon_v3", ...)`:

- **100% Uniform 8-GPU ZeRO-1 Sharding (`1.0000×` balance across all 8 ranks, `0` rank skew):**
  - `L=12 D=1536` (`395.34M`): `72/0` MXFP8 (`[6]*8` NorOKLS + `[3]*8` NorMuon MLP), `11/12` NVFP4 (`block[0]` MXFP8).
  - `L=8` presets (`2H:2G:4A` `395.73M`, `PtrBank` `395.80M`, `2H:0G:6A` `395.51M`, `IC2-DeVOS` `396.29M`, `Y-128` `397.32M`): `48/0` MXFP8 (`[4]*8` NorOKLS + `[2]*8` NorMuon MLP), `7/8` NVFP4 (`block[0]` MXFP8).
- **`Y-128 CorrYaad-ETTT` (`corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8`, `397.32M`) `inner_lr_scale` Audit:**
  - Exact routing verified `100%` clean: **`40` params (`1.81M`)** route to `aux_lr_scaled` (`lr = inner_lr_scale × aux_lr`, `wd = 0.0`, `cautious = False`): `12` fast-weight init tensors `fast_w_{ram,drm}_{up,gate,down}_init` `(8, 128, 128)` (`1.57M`) + `28` TTT meta-parameters (`0.24M`: `eta_proj`, `delta_huber`, `lambda_el`, `gamma_0_scale`, `o_norm_w`, `d_skip`). Zero leakage into `NorOKLS` or `NorMuon`.
  - **`600.0 s` Stability Gate (`T ≈ 5,450` st, 8-frame outer-BPTT):** With `aux_lr = 1.10e-3` and default `inner_lr_scale = 0.50`, `lr_yaad = 5.50e-4` with `wd = 0, cautious = False`. Check `g8a_6_corryaad_y128_2h2y4a` (`120 s`):
    - **If `g8a_6` `grad_clip_frac <= 3.5%` and `loss_spike_count == 0`:** keep **`inner_lr_scale = 0.50`** (`lr_yaad = 5.50e-4`) at `600 s`.
    - **If `g8a_6` `grad_clip_frac > 3.5%` or `>= 1` late-stage Huber/BPTT spike:** lower **`inner_lr_scale: 0.50 → 0.35`** (`lr_yaad = 3.85e-4`) for `600 s` — preserves fast-weight plasticity while cutting outer-BPTT second-order curvature variance by `2.04×`.
- **`PtrBank` (`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`, `395.80M`) Routing:** `ptr_k_proj (128,128)` → `aux_corr_normuon (1.5e-3)`, `ptr_out_proj (16,128)` → `aux_embeddings (wd = emb_wd, cautious = True)`, `q_fg / ptr_logit_scale / ptr_dust_cos` → `aux_norms (wd = 0.0, cautious = False)` — `100%` clean, zero adjustments needed.
