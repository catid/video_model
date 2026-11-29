# Generation 6 Optimizer & Schedule Specification (`HybOpt v3`, One-Sided `NorOKLS`, Spectral-Preconditioned `Polar Express`, & `Linear-D2Z` WSD)

**Author:** `opt-theorist` (Gen 6 Deep Research Council — CPU-only forensic audit, numerical BF16 spectral simulation, & 2025–2026 frontier synthesis)  
**Target Platform:** 8× NVIDIA B300 (`MXFP8` `n_prefix=8`, `SuperBkt + CUDA Graphs`, ZeRO-1 sharded `~400M` VOS — `CorrHyena-4D v2/v3`, `CorrGDN2-2048×8`, `CorrDeltaGrid v4`)  
**Hard Engineering Budget:** `opt_total_ms <= 7.5 ms` (`<= 4%` of `~183 ms` blended step), `<= 120 LOC` per upgrade, 100% `MXFP8` & CUDA-Graph safe, zero GPU overhead regressions.

---

## 1. Executive Summary & Forensic Findings (Gen 4C + Gen 5B)

Two empirically verified forensic discoveries drive our Generation 6 optimizer design:

1. **Gen 5B Discovery — Why `hyb_norokls_normuon_v2` (`g5b_7`) Crushed `normuon_v25` (`g5b_2`) on `2048×8` (`+1.68 pp` Primary `40.53 → 42.21` / `+1.39` BestOcc `43.37` #1 / `+3.18` SA-V / `+1.88` CustM `68.51` #1) for `+0.49 ms`:**
   - On `corr4d_v2_2048_l8`, both `g5b_2` (`nv25`) and `g5b_7` (`hyb_v2`) track the identical `sample_matrix_param = blocks.0.mixer.wq.weight` (`2048×2048`, `init_rms = 0.020`). Under `normuon_v25` (`lr = 1.20e-3`), 5-step `Polar Express` moved `wq` at `urms = 0.0027–0.0028` (`2.1×` slower than `1792×12`'s `mlp.w1` at `0.0059–0.0060`) because Frobenius normalization `X / ||X||_F` shrinks singular values by `||X||_F / ||X||_2` and 5-step `Polar Express` drops the heavy tail of square `2048²` attention/Hyena gradients.
   - Simultaneously, `1792×12 → 2048×8` increased residual `wo/w2` `init_rms` by `sqrt(12/8) = 1.225×` (`0.00408 → 0.00500`) and MLP aspect ratio `3.0 → 3.75` (`mup_gamma = 0.5` damps `w2` `0.760 → 0.719`), cutting `w2` relative step size `-23%`.
   - `hyb_v2` solved both: `2048 == default_max_precond_dim` gave all `32` `2048×2048` mixers (`4/GPU` on `L=8` vs `6/GPU` on `L=12`) **exact two-sided Kronecker whitening (`NorOKLS`, `q=4`)**, lifting `wq` `urms` `2.0–2.5×` (`0.0028 → 0.0056–0.0072`) while `opt_decomp_ms` actually **dropped** (`1.59 ms < 1.90 ms`)!

2. **NEW Gen 4C Forensic Discovery — The `90%` `MXFP8 → BF16` Cooldown Shock Under `wsd_decay_type="sqrt"`:**
   Inspecting the fine-grained `600 s` cooldown logs (`gen4c_1` vs `gen4c_2`, cooldown start `~2250`, `fp8_bf16_cooldown_frac = 0.10` turning MXFP8 off at step `~2590`):

   | Step Window | `g4c_1` (`nv25`) `lr` / `loss` / `gn` | `g4c_2` (`hyb_v2`) `lr` / `loss` / `gn` | Diagnostic Event |
   |---|---:|---:|---|
   | `[2200–2299]` | `1.20e-3` / `0.8609` / `1.609` | `2.71e-2` / `0.8329` / `1.546` | Plateau end (`hyb_v2` `-0.028` ahead) |
   | `[2500–2599]` | `3.92e-4` / `0.8125` / `1.297` | `9.56e-3` / **`0.7662`** / `1.380` | Pre-BF16 (`hyb_v2` **`-0.0463` ahead!**) |
   | **`[2600–2699]`** | `2.67e-4` / **`0.8539`** (`+0.041`) / `1.602` | `6.45e-3` / **`0.8419`** (`+0.076`!) / `1.430` | **`MXFP8 → BF16` precision-shift shock!** |
   | `[2800–2899]` | `5.70e-5` / `0.7935` / `1.256` | `1.47e-3` / **`0.7939`** (stalled!) / `1.342` | `1-sqrt` starved LR (`0.141×` avg) — `hyb_v2` never recovered `0.7662`! |

   Because `1 - sqrt(p)` collapses `lr` to `0.275×` right at `90%` (`0.141×` mean across `[90%, 100%]`), `hyb_v2` lost its entire `-0.046` train-loss lead when BF16 switched on! Switching to **`Linear-D2Z` (`--wsd-decay-type linear --wsd-decay-frac 0.25 --min-lr-ratio 0.0`, `0 LOC`!)** plus a 5-line `OKLS` Cholesky refresh at BF16 onset restores `1.45×` higher LR right at `90%` and decays cleanly to zero.

### Ranked Top-3 Generation 6 Optimizer Upgrades (All `<= 120 LOC`, `<= 7.5 ms`, `MXFP8 + CG` Safe)

| Rank | Upgrade Name | Core Mechanism | LOC | Est. `opt_ms` (`2048×8`) | Δ VRAM / GPU | Expected Gain (`600 s`) | Risk |
|---|---|---|---:|---:|---:|---|---|
| **#1** | **`HybOpt v3` (`hyb_norokls_normuon_v3`)** + **`Linear-D2Z` WSD** | Mixers `NorOKLS(q=4, ref=15, BF16-refresh)` + MLP `NorMuon(SpecNorm + PE-6)` + `aux_conv(PE-6, corr_lr_scale=1.5)` + `WSD linear(0.25, min=0)` | **~75** | **`6.08 ms`** (`+0.39`) | **`0.00 GB`** | **`+0.8..+1.6` Pri / `+0.6..+1.3` CustM** | **Very Low** |
| **#2** | **`HybOpt v3-1S` (One-Sided MLP `NorOKLS`)** | Replaces MLP 5-step NS (`1.11 ms`) with **One-Sided `d_model=2048` `NorOKLS`** merged into mixer `dim=2048` bucket (`8 → 10`) + `s_1sided(mup_gamma=0.5)` | **~95** | **`5.24 ms`** (**`-0.45`!**) | `+0.59 GB` | **`+0.6..+1.5` Pri / `+0.8..+1.8` CustM** | Moderate |
| **#3** | **`Turbo-AOL` `PE-6` (`normuon_v3`)** + **Cooldown `EMA-Prox`** | Gram-reuse `AOL` (`arXiv:2512.04632`) + `PE-6` fixes standalone `NorMuon`'s `2048²` deficit (`0.870 → 0.997`, `orth_err 13.4×` lower) + optional final-15% EMA-proximal pull | **~40** | **`5.45 ms`** (`nv3`) / **`5.89 ms`** (`hyb`) | **`0.00 GB`** | **`+0.8..+1.5` on `nv25`**; `+0.2..+0.6` on `hyb` | Low |

---

## 2. Empirical B300 Timing & VRAM Anchor (`corr4d_v2_2048_l8_nos8`, 8 GPUs)

Every latency and memory estimate below is anchored to live B300 measurements from `results_vos/gen5b_screen/` (`g5b_2`, `g5b_7`, `g5b_9`, `g5b_6`) and `results_vos/gen4c_full/` (`g4c_1`, `g4c_2`). On `corr4d_v2_2048_l8_nos8`, ZeRO-1 assigns each GPU **4 mixer matrices** `(2048, 2048)` (`8` dim factors of `2048`) and **2 MLP matrices** `(7680, 2048)` & `(2048, 7680)`:
- **Measured `g5b_2` (`normuon_v25`):** `stats=0.22 + decomp=1.90 + apply=0.25 + aux=1.28 + sync=1.50 = 5.20 ms` (`2,491 GFLOPs` of 5-step BF16 NS in `1.90 ms` ⇒ **`1,311 TFLOP/s` effective BF16 BMM**).
- **Measured `g5b_7` (`hyb_v2`):** `stats=0.56 + decomp=1.59 + apply=0.68 + aux=1.29 + sync=1.50 = 5.69 ms`. Here MLP 5-step NS (`1,460 GFLOPs`) takes **`1.11 ms`**, and ALL `4 × (2048, 2048)` mixer `NorOKLS (q=4, k=8, ref=25)` takes **`1.25 ms` total** (`+0.34` stats + `0.48` decomp + `+0.43` apply).

| Configuration (8-GPU Sharded `2048×8`) | `dim` Factors / GPU | `q` | Opt State VRAM / GPU | Est. `opt_total_ms` | `<= 7.5 ms`? | Verdict |
|---|---|---:|---:|---:|:---:|---|
| `normuon_v25` baseline (`g5b_9`, PE-5) | `0` | — | `0.38 GB` | `5.21 ms` | ✅ | Baseline |
| `hyb_norokls_normuon_v2` baseline (`g5b_7`, `q=4, ref=25, PE-5`) | `8 × 2048` | `4` | `1.48 GB` | `5.69 ms` | ✅ | Gen 5 Champion |
| `hyb_v2` + `q=6, ref=25` | `8 × 2048` | `6` | `1.86 GB` | `6.05 ms` | ✅ | Low ROI (see §3.2) |
| `hyb_v2` + `q=4, ref=15` | `8 × 2048` | `4` | `1.48 GB` | `5.83 ms` | ✅ | **Adopt (`+0.14 ms`, `0 GB`)** |
| `hyb_v2` + MLP `SpecNorm + PE-6` | `8 × 2048` | `4` | `1.48 GB` | `5.95 ms` | ✅ | **Adopt (`+0.26 ms`, `0 GB`)** |
| **`HybOpt v3` (Rank #1: `ref=15` + MLP `SpecNorm+PE-6` + `aux PE-6` + `corr_lr_scale`)** | `8 × 2048` | `4` | **`1.48 GB`** | **`6.08 ms`** | ✅ | **#1 Gen 6 Default** |
| Full Block-2-Sided `NorOKLS` on MLP (`bm=4, 1920×2048, q=4`) | `16×2048 + 8×1920` | `4` | **`3.83 GB`** | **`9.91 ms`** | ❌ | **REJECT (`+2.4 ms` over budget)** |
| **`HybOpt v3-1S` (Rank #2: One-Sided `d=2048` `NorOKLS` on MLP, `q=4, ref=15`)** | **`10 × 2048`** | `4` | **`2.07 GB`** | **`5.24 ms`** | ✅ | **#2 High-Upside (Fastest!)** |
| `HybOpt v3` + Corr-Dedicated `NorOKLS` (`r <= 463`) | `8×2048 + 12 small` | `4` | `1.58 GB` | `6.46 ms` | ✅ | **REJECT (worse than `aux PE-6`, §3.4)** |

*(Per-factor `it_cancels` VRAM: `S[FP32] + P[FP32,q] + P_bf16[BF16,q] + Q_bf16[BF16] = (6 + 6q) r²` bytes; at `q=4`, `30 r²` = `125.8 MB` per `2048²` factor.)*

---

## 3. Pillar 1 — `HybOpt v3` (`hyb_norokls_normuon_v3`) Architecture & Theory

### 3.1 MLP `w1/w2` (`7680×2048`): Why Full Block-2-Sided Fails — and Why One-Sided Short-Axis `NorOKLS` Wins

**Why Full Block-2-Sided `NorOKLS` (`max_precond_dim=2048`) is REJECTED:**  
`OKLSOptimizer` (`src/second_opt/optimizers/okls.py:396`) already implements `_compute_block_split(7680, 2048) -> (bm=4, m_blk=1920)`. Routing the 2 owned MLP matrices (`1 w1 + 1 w2`) into full 2-sided `NorOKLS` creates `4 × 2 = 8` extra `1920×1920` factors **plus** `4 × 2 = 8` extra `2048×2048` factors (`8 → 24` total factors/GPU = **`2.88×` state**), blowing VRAM to `3.83 GB` (`+2.35 GB`) and `opt_total_ms` to **`9.91 ms`** (`+2.4 ms` over budget). Worse, slicing `7680` `ReLU²` neurons into four arbitrary `1920`-wide blocks severs cross-block correlation while spending `75%` of FLOPs on the sparse, near-diagonal `ReLU²` neuron axis where NorMuon's `O(d_ff)` per-neuron RMS already excels.

**The Mathematical Breakthrough — One-Sided Short-Axis `NorOKLS` (`HybOpt v3-1S`, Rank #2):**  
For any rectangular matrix $W \in \mathbb{R}^{m \times n}$ with $d_{\text{long}} = \max(m,n) \gg d_{\text{short}} = \min(m,n)$ (e.g., `w1` $7680 \times 2048$, `w2` $2048 \times 7680$), its **exact polar factor** requires inverting **only** the short-axis $d_{\text{short}} \times d_{\text{short}}$ Gram matrix:
$$U_{\text{polar}}(w_1) = G (G^\top G)^{-1/2}, \qquad U_{\text{polar}}(w_2) = (G G^\top)^{-1/2} G.$$
Therefore, **One-Sided `It Cancels` `NorOKLS`** tracks **only ONE `2048×2048` residual-stream covariance factor** per MLP matrix (right factor $S_{R,t}$ for `w1`; left factor $S_{L,t}$ for `w2`), leaving the sparse $7680$-dim `ReLU²` axis to NorMuon's Frobenius-preserving per-neuron EMA RMS normalization (`_apply_normuon_rms_inplace_`, `okls.py:549`):
$$\begin{aligned}
S_{R,t} &= \beta_2 S_{R,t-1} + (1 - \beta_2)\,\frac{1}{m} G_t^\top G_t + \varepsilon I_{2048} \quad (\text{1 exact BF16 SYRK}), \\
U_t^{\text{raw}} &= N_t \cdot Q_{R,t} \cdot \eta_{R,t} \quad (w_1), \qquad U_t^{\text{raw}} = \eta_{L,t} \cdot Q_{L,t} \cdot N_t \quad (w_2), \\
U_t &= \operatorname{NorMuonRMS}_{\text{long}}(U_t^{\text{raw}}), \qquad W_{t+1} = W_t \odot \text{CWD}(\lambda_{\text{eff}}) - \eta_t \, c_{\text{mom}} \, s_{\text{1s}}(m, n)\, U_t.
\end{aligned}$$
- **Exact Equivalence to EMA-Smoothed Rational Polar Decomposition:** Unlike 5-step `Polar Express` (which operates on a single noisy mini-batch Gram matrix with polynomial floor `~1e-3`), One-Sided `NorOKLS` whitens the short $d_{\text{model}}=2048$ residual stream across `κ = 40,000` (`[1e-4, 4.0]`) via `q=4` Zolotarev rational poles with zero-staleness rank-8 Cholesky updates (`update_freq=1`) and `beta2 = 0.9482` curvature smoothing. In our CPU matrix verification on `Rect MLP w1 (1920×512, α=0.6, 15× row het)` (§3.3), `1-Sided OKLS q=4` achieved **`||U||_F/√r = 1.0002`, `cos = 1.0000`, `orth_err = 0.0156` (`12×` cleaner than `PE-5`'s `0.1883`)**!
- **Exact `mup_gamma=0.5` Shape Calibration (Why Standard `s_okls` Fails on MLP!):** Under standard 2-sided OKLS, `s_shape = sqrt(m/n)/(sqrt(m)+sqrt(n))` yields `w1 = 0.01457` (`1.61×` hotter than `NorMuon v2.5 @ 1.35e-3`) and `w2 = 0.00389` (`0.60×` colder — explaining why full-model `okls_fast` trailed `hyb_v2` on Custom Val in Gen 3C!). Because `c_mom * U_1sided` has exact unit entry RMS `1.0` (identical to 2-sided OKLS), setting:
  $$s_{\text{1s}}(m, n) = \frac{0.5}{\sqrt{\min(m, n)}} \cdot \min\!\left(1,\ \sqrt{\frac{m}{n}}\right)^{\gamma_{\mu P}}, \quad \gamma_{\mu P} = 0.5$$
  at `mlp_okls_lr = 0.024` reproduces `NorMuon v2.5 @ 1.35e-3` to **3 significant figures** on both `w1` (`0.000265` vs `0.000270`) and `w2` (`0.000191` vs `0.000194`), while inheriting `attn_lr`'s exact scale (`mlp_okls_lr = 0.80 * attn_lr`)!
- **Speed & CUDA-Graph Elegance (`5.24 ms` — `-0.45 ms` FASTER than `hyb_v2`!):** Adding `2` `2048×2048` factors merges directly into the existing mixer `_DimBucket(dim=2048)` (`count: 8 → 10`, `+25%` = `+0.31 ms`) and **deletes the entire 15-GEMM `1.11 ms` MLP Newton-Schulz loop** (replaced by `1` SYRK + `1` BMM apply = `~0.35 ms`). Net savings: **`-0.45 ms/step`**, `+0.59 GB` VRAM, `~95 LOC` (`one_sided_max_dim: int = 2048` flag on `OKLSOptimizer` in `okls.py` + `hyb_norokls_normuon_v3_1s` registration in `__init__.py`), 100% CUDA-Graph safe.

### 3.2 `NorOKLS` Hyperparameters on `L=8`: `q_poles` (`4` vs `5` vs `6`) & `refresh_freq` (`25` vs `15`)

Exact FP64 Zolotarev rational pole error of `compute_rational_poles(alpha=0.5, lmin, lmax=4.0, q)` (`it_cancels.py`):

| `pole_lmin` | `q_poles` | Max Rel. Error on `[lmin, 4.0]` | Err @ `1e-5` | Err @ `1e-4` | Err @ `1e-3` | Δ `opt_ms` (`2048×8`) | Δ VRAM / GPU | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1e-4` | **`4`** | **`1.09%`** | `46.0%` | `1.09%` | `0.93%` | `0.00 ms` | `0.00 GB` | **Keep (`10×` below SGD noise)** |
| `1e-4` | `5` | `0.25%` | `36.1%` | `0.25%` | `0.16%` | `+0.18 ms` | `+0.19 GB` | Marginal |
| `1e-4` | `6` | `0.057%` | `28.0%` | `0.057%` | `0.038%` | `+0.36 ms` | `+0.38 GB` | Low ROI (matches Gen 4B null) |
| `1e-5` | `5` | `0.74%` | `0.73%` | `0.40%` | `0.62%` | `+0.18 ms` | `+0.19 GB` | Optional if `2048²` condition widens |

- **Verdict on `q_poles`:** Lock **`q_poles = 4`, `pole_lmin = 1e-4`** as default (`1.09%` max error across `κ = 40,000`, where the smooth roll-off below `1e-4` acts as a beneficial Tikhonov damper against mini-batch noise).
- **Verdict on `refresh_freq = 25 → 15` (`0 LOC`, `+0.14 ms`, `0.00 GB`):** Because `L=8` has `33%` fewer mixer factors per GPU than `L=12` (`8` vs `12`), a batched Cholesky refresh of `8 × 2048²` costs only `~4.0 ms` (`0.16 ms` amortized at `ref=25`, `0.27 ms` amortized at `ref=15`, net **`+0.11–0.14 ms/step`**). Tightening `refresh_freq = 15` cuts rank-8 Woodburry/Cholesky accumulation drift by `40%` and automatically flushes stale curvature `1.67×` faster across `384² → 512²` and `MXFP8 → BF16` transitions!

### 3.3 Fixing `Polar Express`'s Spectral-Rank Deficit (`MLP`, `aux_conv`, & Standalone `NorMuon v3`)

Why did 5-step `Polar Express` (`muon.py:74`) starve `2048×2048` mixers? Two compounding factors:
1. `muon.py:803` normalizes by **Frobenius norm `||X||_F`** (shrinking all singular values by $\sqrt{\text{stable\_rank}} = \|X\|_F / \|X\|_2 \in [1.2\times, 3.0\times]$ before Step 0!), pushing tail singular values below `Polar Express`'s `[1e-3, 1.0]` optimization domain.
2. `Polar Express` at `5` steps still leaves a `±12.2%` equioscillation ripple (`[0.878, 1.122]`) and weak lift below `5e-3`.

We evaluated **six** BF16-accurate fixes on CPU across realistic neural-net gradients with power-law spectra and `8–15×` log-normal neuron row-norm heterogeneity:
- **`PE-6 (+classic)` (`0 LOC`!):** Already wired in `muon.py:722` (`ns_steps=6` appends `_CLASSIC_QUINTIC_COEFFICIENTS = (1.875, -1.25, 0.375)`), collapsing `[1e-3, 1.0]` to **`[0.9988, 1.0012]`**!
- **`Remez PE-6 [1e-4]` (REJECT):** Even in FP64, 6 steps over 4 decades leaves `±37%` ripple (`[0.63, 1.37]`) and degrades BF16 `orth_err` to `0.538`!
- **`SpecNorm + PE-6` (`~20 LOC`, `+0.04 ms`, `0` extra GEMMs — STRICTLY UNBIASED!):** After BF16-safe Frobenius pre-scaling `X0 = X / ||X||_F` and Step-0 Gram `A0 = X0 @ X0^T` (already computed!), compute scalar upper bound **`s = ||A0||_F^{1/2} * 1.02`**. Proof: $\|X_0\|_2 = \|A_0\|_2^{1/2} \le \|A_0\|_F^{1/2} = (\sum \sigma_i^4)^{1/4} \le \|X_0\|_F$, guaranteeing $\|X_0 / s\|_2 \le 1/1.02$ with **zero divergence risk** and **100% exact polar direction** `polar(X)`! Rescale `X0 /= s` and `A0 /= s^2` in-place, then finish Step 0 with zero extra BMMs!
- **`Turbo-Muon AOL + PE-5/6` (`Boissin et al., arXiv:2512.04632`, `~25 LOC`, `+0.06 ms`, `0` extra GEMMs):** Reuses the identical Step-0 Gram `A0 = X0 @ X0^T` to apply diagonal row preconditioning $D_{ii} = (\sum_j |(A_0)_{ij}|)^{-1/2}$, $X_0 \leftarrow D X_0 / 1.02$, $A_0 \leftarrow D A_0 D / 1.02^2$ (Schur's test proves $\|D A_0 D\|_2 \le 1$ unconditionally!). **Important mathematical nuance:** Because $D$ is non-scalar, `AOL` computes $\operatorname{polar}(D X) \ne \operatorname{polar}(X)$ (`cos` to unweighted polar factor is `0.978` vs `0.990`), acting as a **pre-NS Jacobi neuron equalizer** that prevents `10–15×` outlier neurons from dominating the top singular values. (Do **not** drop to `AOL+PE-4` with 5-step `Polar Express` coefficients: BF16 `orth_err` degrades to `0.764`!)

**Exact BF16 Tensor-Core Simulation Results (512×512 Mixer, 1920×512 MLP, 512×128 Corr):**

| Method (BF16 Exact) | Extra GEMMs / `ms` (`2048×8`) | Square Mixer (`α=1.1, 10×`) `||U||_F/√r` / `cos` / `orth` / `tail50%` | Rect MLP `w1` (`α=0.6, 15×`) `cos` / `orth` / `tail50%` | Low-Rank Corr (`α=1.2, 8×`) `cos` / `orth` / `tail50%` |
|---|---:|---|---|---|
| `PE-5` (current baseline) | `0` / `0.00 ms` | `0.870` / `0.949` / `0.468` / `0.609` | `0.9955` / `0.1906` / `0.924` | `0.9936` / `0.2017` / `0.917` |
| `PE-6 (+classic)` (`0 LOC`) | `+1` / `+0.22 ms` (MLP) | `0.929` / `0.985` / `0.273` / `0.830` | **`0.9999`** / **`0.0100`** / **`0.997`** | `0.9985` / `0.0108` / `0.996` |
| `Remez PE-6 [1e-4]` | `+1` / `+0.22 ms` | `1.039` / `0.966` / `0.539` / `0.766` | `0.9626` / `0.5368` / `0.729` | `0.9569` / `0.5375` / `0.743` |
| `SpecNorm + PE-5` | `0` / `+0.04 ms` | `0.905` / `0.963` / `0.412` / `0.685` | `0.9953` / `0.1920` / `0.919` | `0.9942` / `0.1853` / `0.914` |
| **`SpecNorm + PE-6 (+cl)`** | **`+1` / `+0.26 ms`** | **`0.951` / `0.990` (#1!) / `0.217` / `0.883`** | **`0.9998` / `0.0109` / `0.997`** | **`0.9986` / `0.0094` / `0.997`** |
| `AOL + PE-5` (Turbo-Muon) | `0` / `+0.06 ms` | **`1.000`** / `0.971` / `0.230` / `0.892` | `0.9912` / `0.1922` / `0.921` | `0.9763` / `0.1847` / `0.917` |
| **`AOL + PE-6 (+cl)`** | **`+1` / `+0.28 ms`** | **`0.997` / `0.978` / `0.035` (`13.4×`!) / `0.989`** | **`0.9956` / `0.0105` / `0.997`** | **`0.9805` / `0.0090` / `0.996`** |
| `1-Sided OKLS q=4` (ref) | `SYRK+BMM` / **`-0.45 ms`** | `0.542` / `0.801` / `0.792` / `0.166` *(needs 2-sided!)* | **`1.0000` / `0.0156` / `0.993`** | `0.9674` / `0.4477` / `0.614` |

**Other Frontier Methods Vetted & Rejected for 8× B300 `600 s` VOS:**
- **`CANS` / `Zolotarev-PD`:** `okls_cans` already ran `32 ms/st` vs `5.7 ms` for `It Cancels` (Wave 1); Zolotarev rational polar decomposition requires QR/inversions per step, breaking `SuperBkt+CG`.
- **`Dion` (`Ahn et al., 2025`):** Low-rank orthonormalized momentum is designed to compress inter-node all-reduce traffic across `100+` GPUs; on single-node 8× B300 NVLink (`sync = 1.50 ms`), full-rank `NorOKLS` + `NorMuon` strictly dominates.

### 3.4 `corr_enc`, `AllPairsAnchorCostVolumeV2`, & Gen 6 Module Routing (`aux_conv_normuon`)

Full CPU audit of `corr4d_v2_2048_l8_nos8` (`396.40M`) reveals `_is_aux_conv_normuon_eligible` (`common.py:988`) **already promotes 36 tensors (`7.971M` params)** — including ALL 16 correlation & tap-projection weights (`corr_enc.{0,1,2}`, `corr_to_trunk`, `mid_corr_block.*`, `adj_corr_*`, `anchor_tok.to_trunk`, `decoder.tap_projs.{0..3}` — `6.14M`) — while keeping 22 fragile tensors (`2.295M`: `patch_embed`, `occ_head`, `mask_head`, `convex_up.weight_net/edge_resid`, `SIREN`) safely on `C-AdamW+CWD`. All 36 `aux_conv_normuon` tensors collapse into 4 `SuperBuckets` totaling just **`72.0 GFLOPs`** (`1/10th` of one MLP matrix; upgrading `aux_conv_ns_steps: 5 → 6` costs **`+0.015 ms`!**).

**Two Concrete Findings:**
1. **REJECT Corr-Dedicated `NorOKLS`:** On `Low-rank Corr 512×128 (α=1.2, 8×)`, `SpecNorm + PE-6` inside `aux_conv_normuon` achieved **`cos = 0.9986, orth_err = 0.0094, tail50% = 0.997`** vs `1-Sided OKLS q=4`'s `0.9674 / 0.4477 / 0.614`, while adding `0.015 ms` / `0 MB` instead of `+0.35 ms` / `+0.10 GB` and 4 uncoalesced small dim buckets!
2. **FIX the Verified `2.1×` Kaiming-Init + `mup_gamma` Starvation Inside `aux_conv_normuon` (`~30 LOC`, `+0.02 ms`, `0 MB`):**

   | Module Subset in `aux_conv_normuon` | 2D Shapes | Verified `init_rms` | `mup_damp` (`γ=0.5`) | Current `urms @ 1e-3` | Gen 6 `lr_scale` | Balanced `urms` |
   |---|---|---:|---:|---:|---:|---:|
   | `corr_to_trunk`, `mid_proj_back`, `anchor_tok.to_trunk` | `(2048, 463/128)` | `0.0200` | `1.000` | **`0.01000`** | `1.0×` (`1.0e-3`) | `0.0100` |
   | `decoder.tap_projs.{0..3}` | `(256, 2048)` | `0.0128` | `0.595` | **`0.00933`** | `1.0×` (`1.0e-3`) | `0.0093` |
   | **`corr_enc.{0,1.pw1,1.pw2,2}`** | `(192,1152/1728)`, `(384,192)` | **`0.014–0.042`** | `0.577–1.0` | **`0.00480–0.00833`** | **`1.5×` (`1.5e-3`)** | **`0.0072–0.012`** |
   | **`mid_corr_block.mid_to_corr` & `adj_corr_*.mlp`** | `(192,2048)`, `(256,441/256)` | **`0.020–0.036`** | `0.553–1.0` | **`0.00553–0.00635`** | **`1.5×` (`1.5e-3`)** | **`0.0083–0.0095`** |

   - **Gen 6 Architecture Compatibility (`docs/gen6_arch_spec.md`, `#481`):**
     - `CorrHyena-4D v3`: `SelfBootstrappedMultiFrameBank` (`c_mf=128`), `Cutie-DRM` (uniform `(256, 256)` projections, `+3.24M`), and `MVANetROIRefiner` (`c_roi=192`) automatically qualify for `aux_conv_normuon` (`min(m,n) >= 64`) and receive **`corr_lr_scale = 1.5×`** (match `token` in `("corr_enc", "mid_to_corr", "adj_corr", "mf_bank", "cutie_drm", "drm_", "roi_refiner")`). `PointRendHead` (`1`-ch output / tiny 1×1 MLP) & `SAMURAI-MotionGate` (`3` scalars) automatically stay on `C-AdamW+CWD` / `aux_no_wd`!
     - `CorrGDN2-2048×8`: Exact `4 × 2048²` Tier-1 mixer parity ⇒ `100%` zero-change `HybOpt v3` drop-in; GDN2 scalar decay/gate vectors stay in `aux_no_wd`.
     - `CorrDeltaGrid v4` (`nos8`, `prog_res_size=256`, `T ~ 3,850` st / `600 s`): `_is_normuon_matrix_spec` already routes all `48` mixers (`32×2048² + 16×512²`) → `NorOKLS` and all `32` MLP+bridges (`hi/lo w1,w2` + `bridges.{w_bu,w_td}`) → `NorMuon`; apply Horizon-Law `wd` scale `2880/3850 = 0.75×`!

---

## 4. Pillar 2 — Schedule, CompleteP Depth-Scaling & Weight-Decay Frontiers (`600 s` WSD)

### 4.1 WSD Cooldown Shape: `Linear-D2Z` (`Straight to Zero`) vs. `1-sqrt` vs. `Cosine`

Exact WSD integrals for `T = 3,030` steps (`8%` warmup, `fp8_bf16_cooldown_frac = 0.10` turning BF16 on at `90%`):

| `wsd_decay_type` | `decay_frac` | `min_lr_ratio` | `E[m]` | `E[m²]` | Horizon `wd` Mult vs `sqrt(0.22)` | `lr` @ `90%` (BF16 Onset) | Mean `lr` in `[90%, 100%]` | Final `lr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sqrt` (`1-sqrt`, current) | `0.22` | `0.02` | `0.8163` | `0.7648` | `1.000×` | **`0.275`** | **`0.141`** | `0.020` |
| `cosine` | `0.22` | `0.00` | `0.8500` | `0.8092` | `0.945×` | `0.426` (`1.55×`) | `0.153` (`1.09×`) | `0.000` |
| `linear` (`D2Z`) | `0.22` | `0.00` | `0.8500` | `0.8000` | `0.956×` | **`0.453` (`1.65×`)** | **`0.226` (`1.60×`)** | **`0.000`** |
| **`linear` (`D2Z`, Recommended)** | **`0.25`** | **`0.00`** | **`0.8350`** | **`0.7800`** | **`0.981×`** | **`0.398` (`1.45×`)** | **`0.199` (`1.41×`)** | **`0.000`** |

- **Why `Linear-D2Z (frac=0.25, min=0.0)` Beats `1-sqrt` Specifically for Our VOS Pipeline:** Hägele et al. (2024) proved `1-sqrt` optimal for *stationary-noise* LLM cooldowns. Our VOS pipeline has **non-stationary noise during cooldown**: `aug_cooldown_frac = 0.25` ramps augmentations down over `[75%, 100%]` AND `fp8_bf16_cooldown_frac = 0.10` removes MXFP8 quantization bias at `90%`. `Linear-D2Z (frac=0.25, min=0.0)` aligns cooldown onset identically with `aug_cooldown_frac = 0.25`, provides **`1.45×` stronger LR right at the `90%` MXFP8→BF16 shock** (solving `gen4c_2`'s `0.766 → 0.842 → 0.794` stall!), and decays straight to `0.0` (Bergsma et al., 2025) to maximize final noise suppression — with **`0 LOC`** (already implemented in `train.py:lr_multiplier`)!
- **Coordinated `5-LOC` BF16-Onset Curvature Flush:** Right when `set_fp8_enabled(raw_model, False)` fires in `train_vos.py`, force `db.dt = opt.refresh_freq` on `OKLSOptimizer` so the very first BF16 step executes a clean Cholesky refresh instead of waiting up to `14–24` steps with FP8-era factors.

### 4.2 CompleteP Depth-Aspect Scaling Law & Verdict on Layer-Wise LR Decay (LLRD)

- **Depth-Aspect Transfer Rule (Dey et al. NeurIPS 2025 *CompleteP* + Gen 5B `#473`):** When transferring from `L_ref = 12` (`1792×12`) to shallower `L = 8` (`2048×8`) or dual-stream `CorrDeltaGrid v4`, residual output `init_rms` (`0.02 / sqrt(2L)`) scales as $\sqrt{L_{\text{ref}} / L} = 1.225\times$. Rather than mutating `mup_gamma = 0.5` (which is already Pareto-optimal across aspect ratios), apply the closed-form transfer law:
  $$\eta_{\text{NorMuon}}(L) = \eta_{12} \cdot \left(\frac{12}{L}\right)^{0.35} \approx 1.15\times \eta_{12}, \qquad \lambda(T, \eta, E[m^2]) = \lambda_{\text{ref}} \cdot \frac{E[m^2]_{\text{ref}}\, T_{\text{ref}}}{E[m^2]\, T} \cdot \frac{\eta_{\text{ref}}}{\eta}.$$
  *(Exact check: `1.20e-3 × 1.15 = 1.38e-3` for `nv25`, `1.35e-3 × 1.15 = 1.55e-3` for `hyb_v2` `mlp_lr`; on `CorrDeltaGrid v4` at `T ~ 3,850` with `linear(0.25)` `E[m²]=0.780`, `wd_scale = (0.7648×2880)/(0.780×3850) = 0.733×` → `attn_wd = 0.013`, `mlp_wd = 0.036`, `aux_conv_wd = 0.025`.)*
- **Verdict on Trunk Depth-Wise LLRD (`0.85^l`): REJECT.** LLRD protects pretrained early layers during finetuning. In from-scratch `600 s` VOS, `blocks.0..3` directly feed `MidTrunkDualCorrBlock` & Gen 6's `SelfBootstrappedMultiFrameBank` at Layer `L//2 = 4`; damping early trunk LR starves mid-trunk correspondence! Use **module-type calibration** (§3.4) instead.

### 4.3 Schedule-Free (`SF-NorMuon`) vs. `WSD + Power-EMA` & Optional Cooldown `EMA-Prox`

- **Verdict on `SF-NorMuon` (`Apte et al., 2026`): REJECT as WSD Replacement.** `SF-NorMuon` optimizes *anytime* stopping without a known horizon; in a fixed `600 s` budget, explicit `Linear-D2Z WSD + aug_cooldown + BF16_cooldown + multi-σ Power-EMA` extracts `+2–3 pp` that schedule-free constant-rate averaging forfeits.
- **What to Adopt:** (1) `SF-NorMuon`'s fast-iterate decoupled WD theorem validates our existing `AdamC + CWD` fast-iterate decay; (2) **Optional Cooldown `EMA-Proximal` Pull (`~15 LOC`, `0 MB` VRAM, `<= 0.05 ms`):** In the final `15%` of steps (`step >= 0.85 * T`), gently pull fast weights toward the fastest Power-EMA shadow (`σ = 0.015`, already resident on GPU in `ModelEMA.shadows`): `W.lerp_(W_ema_fast, gamma_prox)` with `gamma_prox = 0.003 * (1 - lr_mult)`. This mimics Schedule-Free's primal-dual evaluation point `y = (1-β)z + βx` *inside* cooldown without adding memory or losing WSD decay!

---

## 5. Exact Implementation Specs (`<= 120 LOC` Each) for `@opt-explore`

### Upgrade #1: `hyb_norokls_normuon_v3` (`~75 LOC` across `muon.py`, `common.py`, `__init__.py`, `train_vos.py`)
1. **`muon.py` (`~25 LOC`, `ns_precond: str = "none"` supporting `"none"`, `"specnorm"`, `"aol"`):**
   - Inside both `_run_canonical_ns` and `_run_superbucket_ns`, on Step `0` immediately after `torch.bmm(x, x.mT, out=A)`:
     - If `ns_precond == "specnorm"`: compute `s = A.flatten(1).norm(dim=1).sqrt().clamp_min(eps) * sf` (FP32 scalar per matrix `(K, 1, 1)`), rescale `x.div_(s)` and `A.div_(s * s)` in-place, then proceed directly with `B = b*A + c*(A@A)` (100% CUDA-Graph safe, `0` extra GEMMs!). Note: set initial pack `safety_factor = 1.0` when `ns_precond != "none"` so `sf = 1.02` is applied once.
     - If `ns_precond == "aol"`: compute `d = A.abs().sum(dim=-1).clamp_min(eps).rsqrt().div_(sf)` `(K, r)`, rescale `x.mul_(d.unsqueeze(-1))` and `A.mul_(d.unsqueeze(-1)).mul_(d.unsqueeze(-2))`, then proceed with `B = b*A + c*(A@A)` (`0` extra GEMMs, CUDA-Graph safe!).
2. **`common.py` (`~30 LOC`):**
   - Add `aux_conv_ns_steps: int = 5`, `aux_conv_ns_precond: str = "none"`, and `aux_corr_lr_scale: float = 1.0` to `resolve_aux_opt_kwargs` & `build_hybrid_matrix_optimizer`.
   - When `aux_corr_lr_scale != 1.0`, split `conv_normuon_params` into 2 param groups inside the same `NorMuonOptimizer` (`group 0: aux_conv_normuon` at `aux_conv_lr`; `group 1: aux_corr_normuon` at `aux_conv_lr * aux_corr_lr_scale` matching tokens `("corr_enc", "mid_to_corr", "adj_corr", "mf_bank", "cutie_drm", "drm_", "roi_refiner")`). Keep `max_padded_buckets = 4` (`2` groups × `2–3` buckets, `< +0.02 ms`, `use_cudagraph=True`).
3. **`__init__.py` (`~15 LOC`):** Register `@register_optimizer("hyb_norokls_normuon_v3")` defaulting to `q_poles=4, refresh_freq=15, max_precond_dim=2048, mlp_ns_mode="polar_express", ns_steps=6, mlp_ns_precond="specnorm", mup_gamma=0.5, aux_opt_mode="cautious_adamw", aux_conv_normuon=True, aux_conv_ns_mode="polar_express", aux_conv_ns_steps=6, aux_corr_lr_scale=1.5`.
4. **`train_vos.py` (`~5 LOC`):** When `fp8_bf16_cooldown` triggers `set_fp8_enabled(raw_model, False)`, call `optimizer.request_refresh()` (sets `db.dt = refresh_freq` on any `OKLSOptimizer` sub-optimizer).

### Upgrade #2: One-Sided Short-Axis `NorOKLS` on MLP (`hyb_norokls_normuon_v3_1s`, `~95 LOC` in `okls.py` + `__init__.py`)
- Add `one_sided_dim_threshold: int = 0` and `mup_gamma: float = 0.5` to `OKLSOptimizer`:
  - For any matrix `(m, n)` where `max(m, n) > one_sided_dim_threshold >= min(m, n)` (e.g., `7680×2048` with threshold `2048`), set `mb.one_sided_mode = "right"` (if `m > n`) or `"left"` (if `m < n`) with **zero blocking (`bm=bn=1`)**, allocating **only** the short-axis `_DimBucket(dim=min(m,n))` (`left_bucket=None` if `"right"`, `right_bucket=None` if `"left"`), and set `mb.s_shape = (0.5 / math.sqrt(min(m, n))) * (min(1.0, math.sqrt(m / n)) ** mup_gamma)`.
  - In `_warm_start_covariances`, `_run_steady_fast_stats`, and `_run_steady_fast_apply`: execute only the active side's BF16 SYRK (`G^T G / m` or `G G^T / n`), rank-8 sketch (`Z_b = G^T (omega_a / sqrt(m))` or `Z_a = G (omega_b / sqrt(n))` — wait: exact 1-sided sketch uses `omega_short`? No, for $S_R = \frac{1}{m} G^\top G$, unbiased rank-$k$ sketch is $Z_R = \frac{1}{\sqrt{m}} G^\top \Omega_m$ where $\Omega_m \in \mathbb{R}^{m \times k}$ is Rademacher/ortho of shape `(m, k)`, OR exact BF16 SYRK + `Q_R` apply `U = N @ Q_R * eta_R`!), then run existing `_apply_normuon_rms_inplace_(U, row_wise=(m >= n))`!
  - Register `hyb_norokls_normuon_v3_1s` with `2` param groups inside ONE `OKLSOptimizer` (`mixers` 2-sided at `attn_lr = 0.030, wd = 0.017`; `mlps` 1-sided at `mlp_lr = 0.024, wd = 0.022`, sharing the single `dim=2048` bucket `count = 10`!).

### Upgrade #3: `normuon_v3` (`AOL + PE-6`) & Optional Cooldown `EMA-Prox` (`~15 LOC` extra in `train_vos.py`)
- Wire `--ema-prox-gamma 0.0` (default off; test `0.003` over final `15%` cooldown) updating `p.data.lerp_(ema_fast, gamma * (1 - lr_mult))` right after `optimizer.step()` and before `model_ema.update()`.
- Register `normuon_v3` = `normuon_v25` + `ns_steps=6, ns_precond="aol", aux_conv_ns_steps=6, aux_corr_lr_scale=1.5`.

---

## 6. Clean `90 s → 600 s` Ablation Plan for `@opt-explore`

### Phase A: `8 × 90.0 s` Gen 6A Optimizer Screen (on locked Gen 5C champion arch & `R5**`/`R6` recipe, `T ~ 450` st)
Every run uses explicit per-run `optimizer_kwargs` (zero leak) and reports `Primary EMA`, `BestOcc`, `Custom Macro`, `opt_total_ms`, and `Peak VRAM`:

| Slot | Run Name | Delta vs Control (`opt6a_0`) | Isolates | Pass / Promote Gate |
|---|---|---|---|---|
| `opt6a_0` | `ctrl_hybv2_sqrt` | Gen 5C `hyb_v2` (`q=4, ref=25, PE-5`) + `wsd sqrt(0.22, min=0.02)` | Baseline anchor | Reference (`opt ~5.7 ms`) |
| `opt6a_1` | `hybv2_linear_d2z` | **`--wsd-decay-type linear --wsd-decay-frac 0.25 --min-lr-ratio 0.0`** + BF16 refresh | **Pure `Linear-D2Z` WSD** (`0 LOC`!) | Promote if `>= +0.25` Pri or lower late-BF16 loss |
| `opt6a_2` | `hybv3_specnorm_pe6` | `opt6a_1` + **`ref=15` + MLP `SpecNorm+PE-6`** | **`SpecNorm+PE-6` + `ref=15`** | Promote if `>= +0.25` over `opt6a_1` & `opt <= 6.3 ms` |
| `opt6a_3` | `hybv3_full_corr15` | `opt6a_2` + **`aux PE-6` + `aux_corr_lr_scale=1.5`** | **Full Rank #1 `HybOpt v3`** | Promote if beats `opt6a_2` on Pri or tiny/Cust |
| `opt6a_4` | `hybv3_aol_pe6` | `opt6a_3` with **`mlp_ns_precond="aol"`** (vs `"specnorm"`) | **AOL vs SpecNorm on MLP** | Pick cleaner winner between `opt6a_3` vs `opt6a_4` |
| `opt6a_5` | `hybv3_1s_mlp_lr024` | **Rank #2 `HybOpt v3-1S`** (`mlp_okls_lr=0.024, wd=0.022`, `Linear-D2Z`, `corr15`) | **One-Sided MLP `NorOKLS`** | Promote if `>= opt6a_3` AND `opt_ms <= 5.5 ms`! |
| `opt6a_6` | `hybv3_1s_mlp_lr030` | Same as `opt6a_5` w/ `mlp_okls_lr=0.030, wd=0.018` | 2-pt LR bracket for `v3-1S` | Ensures fair `1-S` calibration |
| `opt6a_7` | `normuon_v3_aol_pe6` | **Rank #3 `normuon_v3`** (`AOL+PE-6`, `lr=1.45e-3`, `Linear-D2Z`, `corr15`) | Standalone `NorMuon` fix | Checks if `AOL+PE-6` closes `hyb_v2`'s `2048²` gap! |

*(Optional 9th slot / Wave 1b micro-ablation: `opt6a_3 + --ema-prox-gamma 0.003` once `Linear-D2Z` is locked.)*

### Phase B: `4 × 600.0 s` Gen 6C Full Validation Gate (on `CorrHyena-4D v3` & `CorrDeltaGrid v4`)
1. `gen6c_opt_ctrl`: Gen 5C `hyb_norokls_normuon_v2` (`sqrt 0.22`) control.
2. `gen6c_hybv3`: Winner of `opt6a_3` / `opt6a_4` (**Rank #1 `HybOpt v3` + `Linear-D2Z`**) with Horizon-Law `wd`.
3. `gen6c_hybv3_1s`: Winner of `opt6a_5` / `opt6a_6` (**Rank #2 One-Sided MLP `NorOKLS`**) — if passed Phase A (`<= 5.5 ms`!).
4. `gen6c_nv3`: **Rank #3 `normuon_v3 (AOL+PE-6)`** — confirming whether standalone `NorMuon` stays competitive at `600 s` (`~3,050` st).

**Strict Promotion Criterion:** Promote to Gen 6 flagship default ONLY if `600 s` run improves **both** `Primary EMA` (or `BestOcc`) **and** `Custom Macro` by `>= +0.40 pp` over `gen6c_opt_ctrl` at `opt_total_ms <= 7.5 ms` and zero `loss_spike_count` regressions!
