# Gen 6C Wave 1 Optimizer Forensics & Gen 6D Transfer Screen Spec

**Author:** `opt-theorist` (`#581` Item 1 — CPU-only forensic audit of `results_vos/gen6c_full/gen6c_{1..5}*/{summary.json,metrics.jsonl}`; `0` GPUs used, `0` edits to `src/` or `scripts/`)  
**Compliance:** Strictly **100% from-scratch** (zero SAM-2.1 teacher weights, zero DINOv2/DINOv3).

---

## 1. Gen 6C Wave 1 (`5 × 600.0 s`) Optimizer Showdown — Complete Dual-Val Breakdown

All 5 runs shared `R6*`, `wsd sqrt(0.22, min=0.02)`, `fp8_bf16_cooldown_frac=0.10` (`MXFP8 → BF16` at exact `90%`), `aug_cooldown_frac=0.25`, `Power-EMA (σ = 0.025, 0.060, 0.105)`, `HMM-Bayes`, and `mbs=4` (`384²→512² @ 40%`):

| Run (`600 s`) | Optimizer & Key Delta | Steps (`gc%`) | `S2 ms` (`opt` `d/a`) | **Pri Raw** (`D / S / L`, `vL`) | **Pri Best EMA** (`σ*`, `D / S / L`, `vL`) | **EMA − Raw** | **Pri SAM2Long** (Raw / EMA) | **Pri HMM** (EMA) | **Cust Raw** (`Mac/Mic`, `vL`) | **Cust Best EMA** (`σ*`, `Mac/Mic`, `vL`) |
|---|---|---:|---:|---|---|---:|---|---|---|---:|
| **`gen6c_2`** *(NEW #1!)* | **`hyb_v3` (AOL+PE-6+MARS `α=0.50`, `mlp_lr=1.05e-3`, `corr×1.5`)** | `2,779` (`5.90%`) | `201.7` (`6.02` `1.90/2.11`) | **`53.12%`** (`66.51 / 46.01* / 46.83`, `1.4082`) | **`52.76%`** (`0.025`, `66.37 / 45.12 / 46.80`, `1.4108`) | **`-0.36 pp`** | **`53.74%` / `53.41%`** | `53.61%` (`γ=0.5`) | **`76.01 / 77.37`** (`0.9410`) | **`76.03 / 77.40`** (`0.06`, `0.9437`; `0.025`: `0.9409`) |
| **`gen6c_1`** | `hyb_v2` (`PE-5`, `mlp_lr=1.35e-3`, `α=1.0`, `ref=25`) | `2,779` (`6.55%`) | `200.5` (`5.62` `1.55/1.30`) | `52.18%` (`65.11 / 44.92 / 46.52`, `1.4056`) | `52.46%` (`0.105`, `65.31 / 44.60 / 47.48`, `1.4086`) | **`+0.28 pp`** | `52.96%` / `53.25%` | **`54.06%`** (`γ=0.75`) | `74.99 / 76.91` (`0.9477`) | `75.22 / 76.90` (`0.06`, `0.9512`) |
| **`gen6c_3`** | `hyb_v3` (`SpecNorm`, `mlp_lr=1.35e-3`, `α=1.0`, `corr×1.5`) | `2,738` (`5.88%`) | `200.5` (`6.01` `1.89/2.17`) | `51.56%` (`64.38 / 45.27 / 45.03`, `1.4157`) | `52.30%` (`0.105`, `65.39 / 44.71 / 46.81`, `1.4249`) | **`+0.74 pp`** | — | `53.35%` (`γ=0.75`) | `75.86 / 76.75` (`0.9472`) | `76.04 / 76.80` (`0.025`, `0.9485`) |
| **`gen6c_4`** | `normuon_v3` (`AOL+PE-6`, `lr=1.20e-3`, `wd=0.043`, `corr×1.5`) | `2,844` (`5.63%`) | `200.6` (`5.84` `2.49/2.16`) | `51.30%` (`64.33 / 43.78 / 45.79`, `1.4235`) | `51.46%` (`0.105`, `64.75 / 43.54 / 46.08`, `1.4232`) | `+0.16 pp` | — | `52.84%` (`γ=0.5`) | `75.53 / 76.55` (`0.9606`) | `75.52 / 76.53` (`0.025`, `0.9587`) |
| **`gen6c_5`** | `corr4d_v2_nos8` + `hyb_v2` (`wd=0.017/0.048/0.033`) | `2,694` (`5.53%`) | `210.1` (`5.74` `1.62/1.25`) | `51.53%` (`65.85 / 43.51 / 45.22`, `1.4208`) | `52.08%` (`0.105`, `66.11 / 44.53 / 45.60`, `1.4164`) | `+0.55 pp` | `52.41%` / `53.28%` | `53.38%` (`γ=0.75`) | `75.65 / 76.98` (`0.9458`) | `75.55 / 77.00` (`0.025`, `0.9451`) |

**Headline Takeaway:** **`gen6c_2` (`hyb_norokls_normuon_v3`: Turbo-AOL + PE-6 + zero-buffer MARS `α=0.50` @ `mlp_lr=1.05e-3`)** set **ALL-TIME `600 s` records** on Primary Raw (**`53.12%`**, **`+0.94 pp`** over `hyb_v2`, **`+1.56 pp`** over `SpecNorm`), Ungated `SA-V` (**`46.01%`**), Primary Best EMA (**`52.76%`**, **`+0.30 pp`** over `hyb_v2`), Primary `SAM2Long` (**`53.74%` Raw** [`DAVIS=67.89, SA-V=46.24, LVOS=47.08, drift=-5.96%`] / **`53.41%` EMA**), Custom Micro (**`77.40%`**), Custom `SAM2Long` (**`76.82%`**), and Custom `val_loss` (**`0.9410`**) — at only **`+0.40 ms/step` (`+0.20%`)** overhead over `hyb_v2` (`6.02` vs `5.62 ms`) and **lower** `grad_clip_frac` (`5.90%` vs `6.55%`), proving `MARS-α=0.50 + AOL` cleanly stabilized `aux_corr_lr_scale=1.5`!

---

## 2. Step-by-Step Forensics: Why `gen6c_2` Hit `53.12%` Raw vs `52.76%` Power-EMA (`-0.36 pp`) While `gen6c_1` (`+0.28`) & `gen6c_3` (`+0.74`) Needed Wide EMA

### 2.1 Exact Per-Sigma Domain Curves (`RAW → σ=0.025 → σ=0.060 → σ=0.105`)

Every single `corrgdn2_v2` run (`gen6c_1..4`) exhibits the **exact same `SA-V` vs `LVOS` structural split** under `Power-EMA`:

| Run | Eval Point | Pri J&F | **`DAVIS17`** | **`SA-V` (293 clips)** | **`LVOS_v2` (239 clips)** | Pri `vLoss` | Cust `Mac / Mic` (`vLoss`) |
|---|---|---:|---:|---:|---:|---:|---|
| **`gen6c_2`** (`hyb_v3 AOL+MARS`) | **RAW (`lag=0`)** | **`53.12`** | **`66.51`** | **`46.01`** | `46.83` | **`1.4082`** | `76.01 / 77.37` (`0.9410`) |
| | `σ = 0.025` (`lag=71`) | `52.76` (`-0.36`) | `66.37` (`-0.14`) | `45.12` (**`-0.89`**) | `46.80` (`-0.03`) | `1.4108` | `76.01 / 77.41` (`0.9409`) |
| | `σ = 0.060` (`lag=177`) | `52.75` (`-0.37`) | `66.47` (`-0.04`) | `44.55` (**`-1.46`**) | `47.23` (`+0.40`) | `1.4089` | **`76.03 / 77.40`** (`0.9437`) |
| | `σ = 0.105` (`lag=328`) | `52.70` (`-0.42`) | `66.40` (`-0.11`) | `44.08` (**`-1.93!!`**) | **`47.63`** (**`+0.80!!`**) | `1.4148` | `75.62 / 77.30` (`0.9516`, **`-0.39`**) |
| **`gen6c_1`** (`hyb_v2`) | **RAW** → `σ=0.105` | `52.18 → 52.46` (`+0.28`) | `65.11 → 65.31` (`+0.20`) | `44.92 → 44.60` (**`-0.32`**) | `46.52 → 47.48` (**`+0.96`**) | `1.4056 → 1.4086` | `74.99 → 75.03` (`0.9477 → 0.9556`) |
| **`gen6c_3`** (`hyb_v3 Spec`) | **RAW** → `σ=0.105` | `51.56 → 52.30` (`+0.74`) | `64.38 → 65.39` (**`+1.01`**) | `45.27 → 44.71` (**`-0.56`**) | `45.03 → 46.81` (**`+1.78`**) | `1.4157 → 1.4249` | `75.86 → 75.25` (**`-0.61`**, `vL +0.0097`) |
| **`gen6c_4`** (`normuon_v3`) | **RAW** → `σ=0.105` | `51.30 → 51.46` (`+0.16`) | `64.33 → 64.75` (`+0.42`) | `43.78 → 43.54` (**`-0.24`**) | `45.79 → 46.08` (`+0.29`) | `1.4235 → 1.4232` | `75.53 → 74.99` (**`-0.54`**, `vL +0.0071`) |
| **`gen6c_5`** (`corr4d_v2`) | **RAW** → `σ=0.105` | `51.53 → 52.08` (`+0.55`) | `65.85 → 66.11` (`+0.26`) | `43.51 → 44.53` (`+1.02`) | `45.22 → 45.60` (`+0.38`) | `1.4208 → 1.4164` | `75.65 → 75.23` (`-0.42`, `vL +0.0113`) |

### 2.2 Step-Level `loss`, `grad_norm`, `urms`, & `90%` `MXFP8 → BF16` Transition Audit

| Run | `S2 [40–78%]` `L` / `gn` (`gc>2.5`) | `WSD [78–90%]` `L` / `gn` | **`BF16 [90–95%]`** `L` / `gn` | **`BF16 [95–100%]`** `L` / `gn` | **Last `80` st** `L` / `gn` | `90%` `MXFP8 → BF16` Boundary (`step_ms`, `opt_decomp_ms`) |
|---|---|---|---|---|---|---|
| **`gen6c_2`** (`AOL+MARS`) | `1.1083±0.132` / **`1.618±0.531`** (**`6.7%`**) | `1.0008` / `1.401` | **`0.9343±0.101`** / `1.362` | `0.9526±0.107` / **`1.220±0.313`** | `0.9524` / **`1.151±0.258`** | Clean @ `st 2501` (`2500→2510`: `200.7→210.2 ms`, `dec 1.84→2.02 ms`, `L 1.167→0.859`) |
| **`gen6c_1`** (`hyb_v2`) | `1.1062±0.129` / `1.787±0.758` (`10.5%`) | `0.9964` / `1.329` | `0.9427±0.101` / `1.393` | `0.9515±0.096` / `1.282±0.325` | `0.9544` / `1.260±0.264` | Clean @ `st 2501` (`2500→2510`: `199.8→208.5 ms`, `dec 1.53→1.52 ms`, `L 1.173→0.864`) |
| **`gen6c_3`** (`SpecNorm`) | `1.1304±0.152` / `1.741±0.832` (`9.6%`) | `1.0347` / `1.444` | `0.9077±0.127` / `1.165` | **`0.9941±0.099`** / **`1.333±0.422`** | `0.9579` / `1.302±0.431` | Clean @ `st 2465` (`2460→2470`: `200.1→209.9 ms`, `dec 1.84→1.98 ms`; `[2600–2699]` spiked **`L=1.0239`**!) |
| **`gen6c_4`** (`normuon_v3`) | `1.1101±0.156` / `1.746±0.603` (`9.3%`) | `1.0425` / `1.313` | `0.9512±0.101` / `1.362` | `0.9536±0.095` / `1.239±0.319` | `0.9709` / `1.273±0.194` | Clean @ `st 2560` (`2560→2570`: `200.6→207.7 ms`, `dec 2.51→2.52 ms`) |
| **`gen6c_5`** (`corr4d_v2`) | `1.1151±0.131` / `1.750±0.525` (`9.7%`) | `1.0110` / `1.421` | `0.9884±0.162` / `1.280` | `0.9362±0.085` / **`1.417±0.248`** | `0.9662` / **`1.412±0.291`** | Clean @ `st 2425` (`2420→2430`: `209.8→217.8 ms`, `dec 1.56→1.61 ms`) |

**Two Competing Mechanisms Explain 100% of the Raw-vs-EMA Inversion:**
1. **`gen6c_2` Eliminated Raw Tail Variance (Zero `DAVIS`/`LVOS` Bounce Left to Rescue):**
   - `AOL+PE-6` (`13.5–19.3×` tighter MLP orthogonality) + `MARS-α=0.50` (`0`-buffer gradient variance damping) + spectral-recentered `mlp_lr=1.05e-3` gave `gen6c_2` the **lowest S2 `grad_norm` (`1.618`, `-9.5%` vs `gen6c_1`)**, **lowest S2 `gc>2.5` (`6.7%` vs `10.5%`)**, **lowest `BF16 [90–100%]` train loss (`0.9434 ± 0.102`)**, and **quietest final `80` steps (`gn = 1.151 ± 0.258`, `0%` clip)**. Raw weights ALREADY converged cleanly into the basin (`DAVIS=66.51`, `Pri vL=1.4082 < all EMAs`, `Cust vL=0.9410`), so `Power-EMA` gained **`-0.14 pp` on `DAVIS`** instead of rescuing a noisy endpoint.
   - Conversely, **`gen6c_3` (`SpecNorm`, un-recentered `mlp_lr=1.35e-3`, `α=1.0`)** suffered a severe `sqrtWSD` hot-tail bounce (`BF16 [90–95%] L=0.9077` → **`[95–100%] L=0.9941`**, `[2600–2699] L=1.0239`, `gn` rebounding `1.165 → 1.333 ± 0.422`), crashing Raw `DAVIS/LVOS` to `64.38 / 45.03` — allowing `σ=0.105` to rescue `+1.01 DAVIS / +1.78 LVOS = +0.74 pp`. `gen6c_1` (`hyb_v2`, `mlp_lr=1.35e-3`, `α=1.0`) showed a milder bounce (`[2500–2599] 0.9357 → [2600–2699] 0.9745`, final-80 `gn=1.260`), letting `σ=0.105` lift `DAVIS +0.20 / LVOS +0.96 = +0.28 pp`.
2. **Pure-BF16 Late `SA-V` Calibration (`step 2501–2779`) vs `Power-EMA` Lag & `45.6%` `MXFP8` Contamination:**
   - **Audit of `90%` `MXFP8 → BF16` & `on_precision_switch()`:** Every run switched cleanly at exact `90%` (`step_ms` rose `+8.5–9.8 ms` with zero instability). On `gen6c_2`, `on_precision_switch()` (`BF16` Cholesky refresh) fired cleanly at `step 2501` (between the `10`-step `metrics.jsonl` rows `2500` and `2510`): `train_loss` plunged immediately **`1.0008 → 0.9343` (`-0.0665`!)** in `BF16 [90–95%]` with zero stall.
   - **Why ALL FOUR `corrgdn2_v2` runs (`gen6c_1..4`) lost `SA-V` under `Power-EMA` (`-0.24` to `-1.93 pp`) AND lost Custom `vLoss` at `σ=0.105` (`+0.0071` to `+0.0106`):** During the final `278` pure-BF16 steps (`[2501–2779]`), `aug_cooldown_frac=0.25` relaxes heavy synthetic augmentations back toward clean real-video statistics while `BF16` eliminates FP8 quantization noise in `GDN2`'s precision-sensitive delta-rule memory gates (`gate_up`, `salience_proj`, `qk`). That final `~100–250`-step trajectory drives `gen6c_2`'s `SA-V` up to **`46.01%`** (ungated record!). Because `Power-EMA` carries `lag = 70.8 / 177.3 / 328.2` steps AND **`1.8% / 21.4% / 45.6%` pre-BF16 `MXFP8` weight** (plus `15.7%` plateau weight at `σ=0.105`), it drags `gen6c_2`'s `SA-V` monotonically down (`46.01 → 45.12 → 44.55 → 44.08`, **`-1.93 pp`!**) even while its wide variance smoothing still lifts `LVOS` (`46.83 → 47.63`, **`+0.80 pp`!**).
3. **Plateau `urms` Confirms `NorOKLS` WD-Clamping (`10.0×` Asymmetry on `gen6c_2`!):**
   - `gen6c_2` `urms` plateau: `s300=0.00534 → s600=0.00355 → s1000=0.00322 → s1500=0.00316 → s2000=0.00289` (matches `gen6c_1` `0.00591 → 0.00352 → 0.00316` — `NorOKLS` mixers saturate by `s600`, whereas `gen6c_4` `normuon_v3` grows smoothly `0.00638 → 0.00467 → 0.00385 → 0.00282`). Crucially, lowering `hyb_v3`'s `mlp_lr` from `1.35e-3 → 1.05e-3` dropped MLP shrinkage `Λ_eff` from `0.062 → 0.048` (`4.7%`), widening the **`NorOKLS` (`Λ_eff = 0.478`, `38.0%`) vs `MLP` (`0.048`, `4.7%`) WD asymmetry to `10.0×`!**

---

## 3. Solving the `SA-V` vs `LVOS` Trade-Off: `cosWSD(0.30, min=0.00)` + `Late-Tail SWA_95 / SWA_90`

On `gen6c_2`, Raw gives **`SA-V = 46.01%`** (`LVOS = 46.83%`) while `σ=0.105` gives **`LVOS = 47.63%`** (`SA-V = 44.08%`). Breaking this Pareto trade-off (`+0.3 to +0.7 pp` free Primary!) requires **zero `MXFP8` contamination** + **quiet `[95–100%]` LR** (eliminating `sqrtWSD`'s `0.9343 → 0.9526` late-BF16 bounce!). Exact analytical table at `T = 2,779` (`8%` warmup, `BF16` at `90%`):

| Weight Averager (`T = 2,779`) | Plateau `<78%` | **`MXFP8` `<90%`** | **Pure-BF16 `[90–100%]`** | Mean Lag | `N_eff` | `mean_LR` (`sqrt0.22` / `cos0.30`) | `step_noise_rms` (`sqrt0.22` / `cos0.30`) | Role on `hyb_v3 (AOL+MARS)` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Power-EMA (σ=0.025)` | `0.0%` | `1.8%` | `98.2%` | `70.8` st | `144` | `0.081` / `0.033` | `0.00488` / `0.00177` | Legacy short EMA |
| `Power-EMA (σ=0.060)` | `2.6%` | `21.4%` | `78.6%` | `177.3` st | `367` | `0.196` / `0.156` | `0.00726` / `0.00596` | Legacy Cust `#1` (`21%` MXFP8 tax!) |
| `Power-EMA (σ=0.105)` | `15.7%` | **`45.6%`** | `54.4%` | `328.2` st | `695` | `0.368` / `0.340` | `0.01120` / `0.01082` | Legacy LVOS lifter (`-1.93 pp` SA-V tax!) |
| **`SWA_95` (`[95–100%]`)** *(NEW!)* | **`0.0%`** | **`0.0%`** | **`100.0%`** | **`69.0` st** | **`139`** | `0.078` / **`0.023`** | `0.00725` / **`0.00258`** | **Protects `46%+ SA-V` + `Cust vL` (`1.89×` quieter than `σ=0.025/sqrt`!)** |
| **`SWA_90` (`[90–100%]`)** *(#1 Bet!)* | **`0.0%`** | **`0.0%`** | **`100.0%`** | **`138.5` st** | **`278`** | `0.142` / **`0.087`** | `0.00960` / **`0.00692`** | **Captures `LVOS` smoothing (`N_eff=278`) with `0%` MXFP8 & `2.37×` fresher lag!** |
| `SWA_85` (`[85–100%]`) | `0.0%` | `33.3%` | `66.7%` | `208.0` st | `417` | `0.214` / `0.182` | `0.01206` / `0.01169` | Wider sanity bracket |

- **Why Add `SWA_95` (`--swa-tail-fracs "0.05,0.10,0.15"`) Alongside `SWA_90 / SWA_85`:** `gen6c_2` proved `corrgdn2_v2 + hyb_v3` adapts rapidly on `SA-V` in the last `~140` pure-BF16 steps. Pairing **`cosWSD(0.30, min=0.00)`** (`E[m²]=0.7595` exact `wd` parity with `sqrtWSD`'s `0.7651`, `LR@90%=0.248` for BF16 adaptation, **`3.55×` quieter `[95–100%]`** `0.023` vs `0.078`) with **`SWA_95` (`lag=69`, `0%` MXFP8)** and **`SWA_90` (`lag=138.5`, `0%` MXFP8)** gives zero-cost (`~30 LOC`, `0.00 ms` train cost before `85%`, `<0.15 ms` via `_foreach_lerp_`) coverage of BOTH `SA-V` sharpness and `LVOS` variance smoothing!

---

## 4. Locked Gen 6D Transfer Screen (`6 × 120 s`) — Calibrated Directly on `#1 hyb_v3 (AOL + MARS-α=0.50 @ 1.05e-3)`

Pin all 6 slots to Wave-2 `#1` lean backbone (`corrgdn2_v2_2048_l8` or Wave-2 winner) + **`R6*`** + **`HMM-Bayes`** + **`SAM2Long`** + **`hyb_norokls_normuon_v3`** (`lr=0.030`, **`mlp_lr=1.05e-3`**, `mlp_ns_precond="aol"`, `aux_conv_ns_precond="aol"`, `aux_conv_lr=1.0e-3`, `aux_corr_lr_scale=1.5`, **`nesterov_alpha=0.50`**) + `fp8_bf16_cooldown_frac=0.10` + `ema_power_sigmas="0.025,0.060,0.105"` + **`--swa-tail-fracs "0.05,0.10,0.15"`** on every slot (`~16 min` wall-clock on 8× B300):

| Slot | Run ID | WSD Schedule | `NorOKLS` `wd` (`Λ_eff` `600s`) | `MLP` `wd` (`Λ_eff` `600s`) | `aux_conv_wd` | `C-AdamW` `aux_lr` | Isolates & Promotion Gate (`120 s → 600 s`) |
|---|---|---|---:|---:|---:|---:|---|
| **`g6d_0`** | `g6d_ctrl_hybv3_sqrt` | `sqrt(0.22, min=0.02)` | `0.015` (`0.478`) | `0.043` (`0.048`) | `0.030` | `9.0e-4` | **Exact `gen6c_2` Control + Free `SWA_95/90/85` vs `Power-EMA` A/B** |
| **`g6d_1`** | **`g6d_coswsd30_d2z`** | **`cosine(0.30, min=0.00)`** | `0.015` (`0.475`) | `0.043` (`0.048`) | `0.030` | `9.0e-4` | **#1 Zero-LOC Bet:** Tests `cosWSD(0.30/0.00)` + `SWA_95/90` synergy; promote if beats `g6d_0` on Pri (`Raw/SWA`) & CustM |
| **`g6d_2`** | **`g6d_cos30_lowwd`** | **`cosine(0.30, min=0.00)`** | **`0.008`** (**`0.253`**) | **`0.015`** (`0.017`) | **`0.012`** | `9.0e-4` | **Targets `10.0×` `NorOKLS` WD Clamp (`0.475→0.253`)** under `R6*`; promote if `≥ +0.25` over `g6d_1` without Cust loss |
| **`g6d_3`** | **`g6d_cos30_auxlr135`** | **`cosine(0.30, min=0.00)`** | `0.015` (`0.475`) | `0.043` (`0.048`) | `0.030` | **`1.35e-3`** | **Higher `C-AdamW` `aux_lr` (`+50%`)** on `2.47M` (`patch_embed`, zero-init `GDN2` `gate_up/salience_proj`, `SIREN`, `occ_head`); `aux_conv_lr=1.0e-3` fixed! |
| **`g6d_4`** | `g6d_cos30_auxlr170` | **`cosine(0.30, min=0.00)`** | `0.015` (`0.475`) | `0.043` (`0.048`) | `0.030` | **`1.70e-3`** | **Upper `aux_lr` Ceiling Bracket** (`+89%`, strictly safer than `1.80e-3` given `aux_corr_lr_scale=1.5`!) |
| **`g6d_5`** | **`g6d_cos30_full_combo`** | **`cosine(0.30, min=0.00)`** | **`0.008`** (**`0.253`**) | **`0.015`** (`0.017`) | **`0.012`** | **`1.35e-3`** | **Full Stacked Gen 6D Champion Candidate** (`cosWSD 0.30/0.00 + Low WD + aux_lr=1.35e-3 + SWA_95/90`)! |

**Important `120 s → 600 s` Horizon-Law Note for `g6d_2` / `g6d_5`:**
- At `120 s` (`T ≈ 555`), `NorOKLS` `wd=0.015` only accumulates `Λ_eff = 0.095` (`9.1%`), whereas at `600 s` (`T = 2,779`) it hits `Λ_eff = 0.475` (`37.8%`). Therefore, **even a modest `+0.15 to +0.30 pp` win by `attn_wd=0.008` at `120 s` understates its `600 s` upside** (just as Wave 1 `wd` effects amplified `5×` from `90 s` to `600 s`).
- Conversely, if `g6d_2` matches `g6d_1` within `±0.15 pp` at `120 s` with lower `train_loss` and healthy `urms` (`s2000/s300 ≥ 0.45`, zero `gc%` spike), **still promote `attn_wd = 0.008–0.010` (`Λ_eff = 0.25–0.32` at `600 s`) to a dedicated `600 s` confirmation slot**! And if Wave-2's `torch.compile` / lean backbone raises `600 s` steps from `2,779 → T_new`, preserve exact `Λ_eff` via `wd_600 = wd_base × (2779 / T_new)`.
- *(Optional `4-LOC` Gen 7 hygiene pairing if `g6d_3` wins: add `"gate_up"`, `"gate_down"`, `"salience_proj"` to `aux_no_wd` in `optimizers/common.py` so `C-AdamW`'s `cautious=True` + `embed_wd=0.02` never damp zero-init `GDN2` gate openings!)*
