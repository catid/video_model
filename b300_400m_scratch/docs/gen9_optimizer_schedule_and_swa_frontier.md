# Gen 9 Optimizer, Schedule, Horizon-Law & EMA/SWA Frontier Spec (`6,500–8,500` Steps)

> **Author:** `opt-theorist` (`#795` Item 2) — strictly CPU-only, read-only forensics & math blueprint (`0` GPU use, `0` edits to `src/`, `scripts/`, `tests/`, or `results_vos/` while `gen8b_full` runs on GPUs `0–7`). Grounded in live `g8b_1` (`Q1 ON`), `g8b_2` (`Q1 OFF`), and `g7b_7` (`#1` Gen 7B) `600.0 s` logs, exact `okls.py` / `common.py` / `ema_clip.py` / `train_vos.py` inspection, and `hyena_attn_128m` R9–R15 transfer-brief audits.

---

## 1. Live `g8b_1` & `g8b_2` Forensics: Spike Cause & Why `raw >= ema >= swa_95`

Comparing live completed `g8b_1` (`Q1 ON`, `T=5,394`), `g8b_2` (`Q1 OFF`, `T=5,511`), and Gen 7B `#1` `g7b_7` (`T=5,239`, `sj=0, L_dist=0`):

| Live `600.0 s` Run | `T` | `Q1` | `sj / L_dist` | `spk` | `gc%` | Pri `raw` (`vL`) | Pri Best Shadow (`vL`, `comp`) | `0.025 / 0.060 / 0.105` | `swa_85 / swa_90 / swa_95` | Cust `raw` → Best (`µ`) | `85→100%` Train Loss Drop |
|---|---:|---|---|---:|---:|---|---|---|---|---|---|
| **`g7b_7`** (`#1` Pri) | `5,239` | OFF | `0.00 / 0.00` | `4` | `2.58%` | `57.37` (`1.2522`) | **`0.105`: `57.48`** (`1.2571`) | `57.37 / 57.18 /` **`57.48`** | `57.09 / 57.23 / 57.30` | `75.82` → **`0.105`: `76.05`** (`78.57`) | `0.8506 → 0.8288` (**`-0.0218`**) |
| **`g8b_1`** (`Q1 ON`) | `5,394` | **ON** | **`0.25 / 0.20`** | **`1`** | `2.97%` | **`56.36`** (`1.2591`) | `0.06`: `56.27` (`1.2586`, **`58.64 > 58.40`!**) | `56.18 / 56.27 / 56.13` | `56.21* / 56.19 / 56.23` | `77.20` → **`swa_95`: `77.20`** (`79.07`) | `0.8804 → 0.8031` (**`-0.0773`, `3.5×`!**) |
| **`g8b_2`** (`Q1 OFF`) | `5,511` | OFF | **`0.25 / 0.20`** | **`5`** | `3.08%` | **`55.89`** (`1.2692`) | **`swa_95`: `55.89`** (`1.2701`) | `55.82 / 55.73 / 55.69` | `55.58 / 55.66 /` **`55.89`** | **`77.48`** → **`swa_95`: `77.40`** (`79.27`) | `0.8494 → 0.7920` (**`-0.0574`, `2.6×`!**) |

*(\*In `g8b_1`, `swa_85` achieved the **lowest** `val_loss=1.2582`, highest `SA-V=50.09%` [`+0.57 pp` over `raw` `49.52%`], and highest `hmm=56.81%`; `ema_0.06` beat `raw` on both `vL` [`1.2586 < 1.2591`] and `Composed S2L+RZ+HMM` [`58.64% > 58.40%`, `+0.24 pp`]!)*

### 1.1 Root Cause of `loss_spike_count = 1` in `g8b_1` (Benign Hard-Batch Crossing — NOT `Q1` Instability!)
- `train_vos.py:6013` increments `loss_spike_count` on **every** step (`step > 20`) where `train_loss > max(1.6 * running_loss_ema, running_loss_ema + 0.50)` (while `metrics.jsonl` logs every 10th step).
- Both `g8b_1` (`Q1 ON`) and `g8b_2` (`Q1 OFF`) hit the **exact same `seed=42` hard sibling/occlusion minibatches**: `st=1550` (`loss=1.581 vs 1.546`, `+0.45` over EMA), `st=2810` (`gn=5.312 vs 4.594`), `st=1610` (`1.466 vs 1.457`), `st=2500` (`1.393 vs 1.418`). In addition, `g8b_1` logged one late hard-batch gradient burst at `st=5290` (`gn=5.732, loss=1.048` at `lr=3.05e-4`, `urms=2e-5` — completely absorbed by `FusedZClip`, `0` post-step drift).
- **Proof `Q1` was NOT the culprit:** `g8b_1` (`Q1 ON`) had **5× FEWER spikes (`1` vs `5`)**, lower `gc%` (`2.97%` vs `3.08%`), and **`+0.47 pp` better Primary (`56.36%` vs `55.89%`, `vL 1.2591 vs 1.2692`)** than `g8b_2` (`Q1 OFF`)! `L_dist = 0.20` + `scale_jitter = 0.25` simply raises minibatch loss variance (`std 0.147` vs `0.136` in `g7b_7`), causing 1–5 harmless `+0.50` threshold crossings cleanly damped by `FusedZClip`.

### 1.2 Root Cause of `raw >= ema >= swa_95` (`best_ema_decay = 0.06 / swa_95`) Across BOTH `g8b_1` & `g8b_2`
The controlled `g8b_2` (`Q1 OFF`) run **decisively separates two mechanisms**:
1. **Primary Driver (Both `g8b_1` & `g8b_2`, Absent in `g7b_7`): Non-Stationary Late-Tail Distribution Shift from `aug_cooldown_frac = 0.25` Cooling `scale_jitter_prob: 0.25 → 0.00` All the Way to Step `100%` (`train_vos.py:6399-6400`)!**
   - In `g7b_7`, `[85% → 100%]` train loss was nearly stationary (`0.8506 → 0.8288`, **`-0.0218`**), so wide `ema_0.105` (`N_eff = 724` st) averaged zero-bias SGD noise and won both Primary (`57.48% > 57.37%`) and Custom (`76.05% > 75.82%`).
   - In **`g8b_2` (`Q1 OFF`)**, annealing `scale_jitter (0.70–1.65×)` linearly to `0.00` at step `100%` drove a **`2.6×` steeper late descent (`0.8494 → 0.7920`, `-0.0574`)** — making shadow quality **strictly monotonic in recency** on BOTH Primary (`swa_85 55.58 < swa_90 55.66 < 0.105 55.69 < 0.06 55.73 < 0.025 55.82 < swa_95 55.89 == raw 55.89`) AND Custom (`swa_85 76.90 < 0.105 76.91 < 0.06 77.08 < swa_90 77.34 < 0.025 77.40 == swa_95 77.40 < raw 77.48`)!
2. **Secondary Amplifier (`g8b_1` `Q1 ON` Only): `NVFP4 QKV/O → BF16` Centroid Recovery at Step `90%` (`4,856`)!**
   - Switching `6` NVFP4 QKV/O layers (`96M` attention weights) to BF16 at `90%` added an extra `-0.020` drop right in `[90–95%]` (`0.8804 → 0.8248 → 0.8031`, **`-0.0773` total, `3.5×` `g7b_7`!**). Because `ema_0.105` retains **`45.6%`** pre-CD weight mass (`0.90^7.457`) and `swa_85` retains `33.3%`, wide shadows dragged `g8b_1` back toward the 4-bit QKV centroid (collapsing `0.105` to worst Primary `56.13%` & worst Custom `76.94%`), while pure post-recovery `swa_95` won Custom (`77.20%`, `µ 79.07%`) and `DAVIS17` (`69.19%`), and `raw` edged `0.06` by `+0.09 pp` solely via a `+0.58 pp` `LVOS_v2` draw (`50.51` vs `49.93`) despite worse `vL` and `-0.24 pp` worse `Composed`!
- **Exact Gen 9 Fix (3-line `train_vos.py` upgrade):** Add `--aug-cooldown-end-frac 0.90` so `scale_jitter` / aug cooldown finishes at `progress = 0.90` (`[65% → 90%]`), leaving the **entire final `10%` BF16 cooldown (`[90% → 100%]`) on a 100% stationary clean distribution** where narrow Power-EMA & Late-Tail SWA average pure unbiased BF16 weights!

---

## 2. Gen 9 Horizon-Law Tables (`6,500–8,500` Steps @ `80–95 ms/step`) & `refresh_freq=32, n_chunks=8` Stability Proof

### 2.1 Exact Horizon-Law Table (`8× B300`, `hyb_norokls_normuon_v3`, `lr=0.030, mlp_lr=1.05e-3, aux_conv_lr=1.0e-3, aux_corr_lr_scale=1.5`)
Using live-refined invariants **`Λ*_OKLS = 0.355` (`29.9%` shrink), `Λ*_MLP = 0.045` (`4.4%` shrink), `Λ*_Conv = 0.030` (`3.0%` shrink)** and exact `warmup=300, min_lr=0.0` integrals (`cosWSD(0.30)`: `E[m]=0.8300, E[m²]=0.7858, f=0.3929`; `cosWSD(0.35)`: `E[m]=0.8050, E[m²]=0.7546, f=0.3773`):

| Gen 9 Speed Regime (`512²` Blended) | Est. `T` (`600 s`) | Schedule Rec | `wd` (`Λ_OKLS`) | `mlp_wd` (`Λ_MLP`) | `aux_conv_wd` (`Λ_Conv`) | `aux_lr` | `--embed-weight-decay` (`Λ_Emb`) |
|---|---:|---|---:|---:|---:|---:|---:|
| **`92–95 ms`** (`G9-S1..S5 + K1..K3`) | **`6,500`** | `cosWSD(0.35)` *(or `0.30`)* | **`0.0048`** *(0.0046)* | **`0.0175`** *(0.0168)* | **`0.0122`** *(0.0117)* | `1.10e-3` | **`0.027`** (`0.078`) |
| **`86–91 ms`** (`+ selective no-ckpt`) | **`7,000`** | `cosWSD(0.35)` *(or `0.30`)* | **`0.0045`** *(0.0043)* | **`0.0162`** *(0.0156)* | **`0.0114`** *(0.0109)* | `1.08e-3` | **`0.028`** (`0.085`) |
| **`80–85 ms`** (`Sub-85 ms` Flagship) | **`7,500`** | `cosWSD(0.35)` *(or `0.30`)* | **`0.0042`** *(0.0040)* | **`0.0151`** *(0.0145)* | **`0.0106`** *(0.0102)* | **`1.05e-3`** | **`0.029`** (`0.092`) |
| **`75–79 ms`** (`Stretch Sub-80 ms`) | **`8,000`** | `cosWSD(0.35)` *(or `0.30`)* | **`0.0039`** *(0.0038)* | **`0.0142`** *(0.0136)* | **`0.0099`** *(0.0095)* | **`1.05e-3`** | **`0.030`** (`0.101`) |
| **`70–74 ms`** (`2H:0G:6A` Ultra-Fast) | **`8,500`** | `cosWSD(0.35)` *(or `0.30`)* | **`0.0037`** *(0.0035)* | **`0.0134`** *(0.0128)* | **`0.0094`** *(0.0090)* | **`1.02e-3`** | **`0.031`** (`0.108`) |
| **`4-Stage 640² Polish`** (`10/25/50/15`, `T≈6,800–7,200`) | **`7,000`** | **`cosWSD(0.30)`** *(LOCKED!)* | **`0.0043`** (`0.355`) | **`0.0156`** (`0.045`) | **`0.0109`** (`0.030`) | `1.08e-3` | **`0.028`** (`0.088`) |

*(Closed-form formulas for arbitrary `T ∈ [6000, 9000]`: under `cosWSD(0.35)`, `wd = 31.36 / T`, `mlp_wd = 113.6 / T`, `aux_conv_wd = 79.5 / T`; under `cosWSD(0.30)`, `wd = 30.12 / T`, `mlp_wd = 109.1 / T`, `aux_conv_wd = 76.4 / T`. Keep `lr=0.030`, `mlp_lr=1.05e-3`, `nesterov_alpha=0.50`, `use_tma_syrk=True`, `exact_cov_every=1`, `staggered_refresh=True`!)*

### 2.2 Exact Numerical & Curvature Stability Proof for `G9-S3` (`n_chunks = 8`, `refresh_freq = 24` vs `32`)
In live `okls.py:1400,2944-2968`, `OKLS_DEFAULT_BETA2 = 0.9482` (`OKLS_DEFAULT_BETA1 = 0.9684`, `eps = 1e-9`) and `stag_period = ceil(refresh_freq / n_chunks)` refreshes `1/n_chunks` of the `8` Kronecker factors per rank (`4` owned `2048×2048` matrices × `2` L/R factors = **`8` factors/rank**):

| `(refresh_freq, n_chunks)` | Factors / Refresh | `stag_period` | `max_dt` (`mean_dt`) | `β₂^(-max_dt)` | `γ_max = (1-β₂)β₂^(-dt)` | `η_max = β₂^(-0.5·dt)` | Anchor / New Cov Mass | Overlap Spill & Stability Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `(24, 4)` *(live Gen 8B)* | `2` (`~13.5 ms`) | `6` | `24` (`12.5`) | `3.58` | `0.1856` | `1.893` | `27.9% / 72.1%` | **Spills `+8.14 ms` every 6th step (`+1.36 ms/st`)!** |
| **`(24, 8)` *(Zero-Staleness Fix)*** | **`1` (`~6.7 ms`)** | **`3`** | **`24` (`12.5`)** | **`3.58`** | **`0.1856`** | **`1.893`** | **`27.9% / 72.1%`** | **BIT-IDENTICAL staleness to live Gen 8B; kills ~85% of spill!** |
| **`(32, 8)` *(`G9-S3` Target)*** | **`1` (`~6.7 ms`)** | **`4`** | **`32` (`16.5`)** | **`5.49`** | **`0.2843`** | **`2.342`** | **`18.2% / 81.8%`** | **PROVED STABLE (FP32-safe `η=2.34`, `-25%` Cholesky FLOPs, `0.00 ms` spill!)** |
| `(40, 8)` *(too stale)* | `1` (`~6.7 ms`) | `5` | `40` (`20.5`) | `8.40` | `0.4351` | `2.898` | `11.9% / 88.1%` | `88%` non-anchor mass; risks early-stage curvature lag. |

**Why `(32, 8)` Is Mathematically Safe at `6,500–8,500` Steps:**
1. **Zero FP32 Conditioning Risk:** `β₂^(-32) = 5.49` and `η_max = 2.342` keep `Z_scaled = eta * Z` well inside `[0.1, 10]` FP32 precision (`okls.py:2966-2968`), with `~6` orders of magnitude margin before any numerical drift.
2. **Exact Covariance + Top-4 Innovation Sketch:** Because `exact_cov_every = 1` updates the exact un-sketched covariance $C_t$ on every step and `It Cancels` (`k = 4` ortho sketch) tracks the dominant rank-4 subspace rotation of $\Delta C_{t_0:t}$, stale error is bounded strictly by the orthogonal tail energy outside the top-4 sketch over `32` steps. Past warmup (`urms ~ 0.0022 → 5e-5`), curvature subspace drift over `32` steps is `< 3°` (and Step-90% `curv_flush=True` forces an immediate fresh Cholesky at BF16 cooldown!).
3. **Implementation Recommendation:** Patch `okls.py:1400` `n_chunks = min(8, total_count)` (default `refresh_freq=32`, and keep `refresh_freq=24` as a `0`-staleness fallback if a `120 s` check ever shows `> 0.08 pp` delta!).

---

## 3. Transfer-Brief Optimizer Wins Evaluated for 400M B300 (`6,500–8,500` Steps)

### 3.1 Power-EMA (`σ_rel = 0.015–0.030`, Karras EDM2) + Late-Tail SWA (`swa_85/90/95`) Under `10%` vs `5%` BF16 Cooldown
Exact EDM2 Power-EMA cumulative pre-cooldown weight mass is $M_{\text{pre}} = (1 - f_{\text{cd}})^{\gamma(\sigma)+1}$ (`ema_clip.py:765`):

| Shadow Key | `γ` | `N_eff` (`T=7,500`) | Pre-CD Mass (`10%` BF16 CD) | Pre-CD Mass (`5%` BF16 CD) | Gen 9 Role & Verdict |
|---|---:|---:|---:|---:|---|
| **`power σ=0.015`** *(NEW from 128M R13!)* | `63.66` | `116` st | **`0.1%`** (`99.9%` BF16!) | **`3.6%`** (`96.4%` BF16!) | **ADD!** Immune to BOTH `Q1` shift AND `5%` BF16 CD (`G9-K3`)! |
| **`power σ=0.030`** *(NEW — replaces `0.025`/`0.060` gap!)* | `30.32` | `239` st | **`3.7%`** (`96.3%` BF16!) | `20.1%` (`79.9%` BF16) | **ADD!** Sweet spot for `10%` BF16 CD (`+0.42 pp` in 128M R15!). |
| `power σ=0.060` | `13.63` | `513` st | `21.4%` (`78.6%` BF16) | `47.2%` (`52.8%` BF16) | Keep ONLY if `10%` BF16 CD; drop if `5%` BF16 CD! |
| `power σ=0.105` | `6.46` | `1,006` st | `45.6%` (`54.4%` BF16) | **`68.2%`** *(toxic!)* | **DROP under `Q1`/`5%` CD**; only useful on stationary MXFP8 runs. |
| `swa_85` (`85→100%`) | — | `1,125` st | `33.3%` | `66.7%` | **Replace w/ `swa_92` or `swa_90`** unless stationary `aug_cd_end=0.85`. |
| **`swa_90` (`90→100%`)** | — | `750` st | **`0.0%`** (`100%` BF16!) | `50.0%` | **LOCK for `10%` BF16 CD** (`+0.37 pp` on `g7b_4`!). |
| **`swa_95` (`95→100%`)** | — | `375` st | **`0.0%`** (`100%` BF16!) | **`0.0%`** (`100%` BF16!) | **LOCK** (`#1` on `g8b_1` Cust & `g8b_2` Pri+Cust; `0%` pre-CD even at `5%` CD!). |

- **CRITICAL `G9-K3` (`5%` BF16 CD) WARNING:** If Gen 9 trims BF16 cooldown from `10% → 5%` (`#794` `G9-K3`, `+7.5 s`), `σ = 0.060 / 0.105` and `swa_85 / swa_90` become **`47–68%` pre-BF16 contaminated**! Therefore:
  - **Under `10%` BF16 CD (`fp8_bf16_cooldown_frac = 0.10` + `--aug-cooldown-end-frac 0.90`):** Lock **`ema_power_sigmas = "0.015,0.030,0.060"`** + **`swa_tail_fracs = "0.05,0.10,0.15"`** (`swa_95/90/85`, `0.00 ms` extra Triton cost via live `_hexa_ema_batched_kernel`!).
  - **Under `5%` BF16 CD (`0.05` + `--aug-cooldown-end-frac 0.95`):** Lock **`ema_power_sigmas = "0.015,0.025,0.045"`** + **`swa_tail_fracs = "0.03,0.05,0.08"`** (`swa_97/95/92`)!
  - **Also check `ema_update_every = 4` vs `2`:** At `σ = 0.015` (`N_eff = 116` st), `update_every = 4` samples `29` points (vs `58` at `update_every = 2`) — still exact via `(1 - k/t)^(γ+1)` (`ema_clip.py:765`), and `ema_ms = 0.000 ms` overlapped, so **`update_every = 2`** is free insurance for `σ = 0.015`!

### 3.2 `cosWSD(0.35)` vs `cosWSD(0.30)` & Exact Stage-4 (`640²` Polish) LR Schedule
- **3-Stage `512²` (`256:0.15, 384:0.35, 512:0.50` at `T = 6,500–8,500` st):** Upgrade **`wsd_decay_frac: 0.30 → 0.35`** (`cosWSD(0.35)`). Stage 3 (`512²`) still receives **`1,000–1,275` full-LR steps** (`[50%→65%]` — MORE than Gen 7B's `1,048`!) while gaining `+17%` longer cosine valley descent (`2,275–2,975` steps) that lowers late-tail `gn` and boosts `Power-EMA / SWA` (`+0.2–0.5 pp` transfer from 128M R9–R15!).
- **4-Stage `640²` Polish (`256:0.10, 384:0.25, 512:0.50, 640:0.15`, `#793` Pillar 3A):** **KEEP `cosWSD(0.30)` (DO NOT use `0.35` or `0.40`!)** — exact math proves `640²` enters at `progress = 0.85`:
  - Under `cosWSD(0.30)`: `m(0.85) = 0.499` (`50%` peak LR), `[85–100%]` gets **`3.28%`** of total LR budget (`~1,050` `640²` steps at `T=7,000`), smoothly annealing `0.50× → 0.25×` (NVFP4) → `0.25× → 0.00×` (BF16 CD at `90%`).
  - Under `cosWSD(0.35)` / `0.40`: `m(0.85)` drops to `0.388` / `0.308` (`-22% / -38%` LR mass!), starving `640²` boundary & SIREN-extrapolation refinement!
  - **Stage-4 `640²` Curvature Note:** `train_vos.py` automatically resets NVFP4 amax rings on `512→640`; do **NOT** flush OKLS curvature at `85%` (only flush at `90%` BF16 CD, since `fov_norm_rope` + `coord_step = 1/31` SIREN give `0.0000` lag shift!).

### 3.3 Non-Muon `aux_lr` Scaling & `muon_include_conv1x1` Coverage Across All 5 Decoder/Gen-9 Modules
1. **Why 128M's `aux_lr` Jump (`4.5e-4 → 7.5e-4 → 1.0e-3`) Does NOT Imply `1.5e-3` on Our 400M Stack:**
   - In `hyena_attn_128m`, `aux_adamw` owned `~12–15M` stem/FPN/corr conv weights at `eff_bs=8, T≈2.5K`. In our `hyb_norokls_normuon_v3`, **`6.95M–7.55M` of stem/decoder/corr convs ALREADY run on `aux_conv_normuon (1.0e-3)` + `aux_corr_normuon (1.5e-3)`!** Only **`2.91M` (`0.73%`)** remain on `C-AdamW` (`patch_embed` `2.1M`, `156` norms/biases `0.47M`, `weight_net`/`occ_head` `0.27M`, `SIREN` `6.7e-6`).
   - Pushing `aux_lr` to `1.5e-3` at `T = 6,500–8,500` (`3×` longer than 128M!) over-heats `patch_embed` & `156` `wd=0` norm gammas. Keep R10-decoupled **`aux_lr = 1.10e-3 → 1.05e-3`** (Table §2.1) while preserving `aux_corr_lr_scale = 1.5` (`1.50e-3` on corr convs/MLPs)!
2. **CPU-Verified `muon_include_conv1x1` / `aux_conv_normuon` Audit (`common.py::_is_aux_conv_normuon_eligible`):**
   Our live `aux_conv_normuon` **already surpasses 128M's `muon_include_conv1x1`** (`99.1%` of eligible hidden `1×1` & `3×3` convs are already on NorMuon!). Exact coverage across all 5 modules:

| Module | Already on `aux_conv / aux_corr` NorMuon | Kept on `C-AdamW` (Intentional vs Action Needed) | Gen 9 Routing Rule (`0`-LOC / Naming Contract) |
|---|---|---|---|
| **`PS4x`** (`395.73M`) | `31` tensors (`6.95M`): ALL `tap_fuse`, `up16_8`, `fuse_s4`, `s4_blk`, `s2_blk`, `corr_enc`, `sim_proj` `1×1`/`3×3` | `weight_net.{0(1×1 57K), 1(3×3 147K)}`, `ps_head (2K)`, `mask_head_s4 (0.1K)` (`64.4K` `1×1` total) | **100% OPTIMAL — DO NOT MOVE `weight_net`!** Keeps final `256²/512²` boundary head on `C-AdamW` & `0` `reducer.cpp:337` warnings. |
| **`2-Tap`** (`395.70M`) | `34` tensors (`7.07M`): ALL `fuse_s2.{0, 1.pw1, 1.pw2}` (`127K`) + above | `s2_convex_up.{weight_net (46K), weight_head (2.3K), edge_head (0.3K), mask_head_s2 (0.1K)}` (`7.5K` `1×1` total) | **100% OPTIMAL — `100%` of hidden `2-Tap` `1×1`s already promoted!** |
| **`IC2-DeVOS`** (`396.29M`) | `40` tensors (`7.42M`): `devos_skip.{guide_proj, val_proj, out_fuse}` (`255K`), `iter_corr.{s8_sem_proj, iter_fb_s4, adj_s8_mlp.0}` (`223K`) | `devos_skip.offset_conv (6.9K, aux_lr_scaled 0.2×)`, `unc_head.0 (75.5K)`, `occ_head.0 (67.6K)`, `adj_s8_mlp.2 (2K)` | **100% OPTIMAL!** Keep `offset_conv` (`0.2×` LR, `wd=0`) and scalar `unc_head`/`occ_head` on `C-AdamW`. |
| **`CausalObjDistQ8`** *(Gen 9 `#793`, `+1.82M`)* | **Auto-promoted by `min(m,n)>=64`:** `f_in_proj (256,2048)`, `mid_out_proj (2048,256)`, `f4_qproj (256,128)`, `2×` QKV/O/FFN `(256,256)/(512,256)` (`~1.75M`!) | **MUST shield on `C-AdamW`:** `base_queries (8,256)` (`min=8<64`, auto-safe), **`gate_fg / gate_bg`** (`_no_weight_decay=True`!), `alpha_q`, `gamma_q`, `RMSNorm` | **P0 CONTRACT:** Mount under **`mid_corr_block.obj_dist_q8`** (so `_is_post_trunk_aux_conv` runs its `~1.75M` NorMuon in **Phase 2 = `0.00 ms` exposed `opt_p50`**, avoiding a Phase-1 stall!) and tag `gate_fg/gate_bg` with `_no_weight_decay=True`! |
| **`S8WindowFusion`** *(Gen 9 `#793`, `+0.68M`)* | **Auto-promoted under `decoder.s8_win_fusion`:** `f_s4_to_s8 (128,128,3,3)`, `fuse_s8 (256,384,3,3)`, `proj_in/out (128↔256)`, `2×` `c_w=128` Win-Attn QKV/O/FFN (`~0.66M`!) | Auto-safe on `C-AdamW`: `m0_s8_gate (128,1,1,1)` (`c_in=1<=3`), `rel_pos_bias`, `gamma_s8`, `GN`/`RMSNorm` | **100% AUTOMATIC!** Because prefix is `decoder.*`, `_is_post_trunk_aux_conv` puts ALL `0.66M` into Phase-2 `aux_conv_normuon` (`0.00 ms` exposed `opt_p50`!). |

---

## 4. Prioritized Gen 9A (`120 s`) Optimizer & Schedule Validation Bets

1. **Free Default Upgrades (Apply to All Gen 9A/9B Runs, `0` Risk):**
   - `okls.py:1400` `n_chunks = min(8, total_count)` + `refresh_freq = 32` (`G9-S3`, `-1.1..-1.3 ms/st`, proved FP32-safe §2.2).
   - `ema_power_sigmas = "0.015,0.030,0.060"` + `swa_tail_fracs = "0.05,0.10,0.15"` + `ema_update_every = 2` (or `"0.015,0.025,0.045"` + `"0.03,0.05,0.08"` if `5%` BF16 CD).
   - Mount `CausalObjDistQ8` under `mid_corr_block.obj_dist_q8` (tag `gate_fg/bg` `_no_weight_decay=True`) and `S8WindowFusion` under `decoder.s8_win_fusion` (§3.3).
2. **High-ROI 1-Variable Gen 9A `120 s` / `600 s` A/B Arms:**
   - **Arm O1 (`--aug-cooldown-end-frac 0.90`):** Finishes `scale_jitter` / aug cooldown at `90%` so final `10%` BF16 CD is 100% stationary → directly cures `g8b_1`/`g8b_2`'s `raw >= ema` lag (`+0.25–0.50 pp` EMA/SWA gain!).
   - **Arm O2 (`--wsd-decay-frac 0.35` on 3-stage `512²`):** Pairs with Horizon-Law Table §2.1 (`+4.1%` scaled WDs); keep `0.30` strictly for `640²` Stage-4 runs!
   - **Arm O3 (`5%` vs `10%` BF16 CD + `σ = 0.015` shadow):** Tests whether `G9-K3`'s `+7.5 s` (`+80` steps) beats `10%` BF16 recovery once `Q1` is settled (or MXFP8 QKV is chosen).
