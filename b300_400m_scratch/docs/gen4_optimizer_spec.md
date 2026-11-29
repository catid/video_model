# Generation 4 Optimizer Blueprint & Gen 3C `600s` Showdown Forensics

**Author:** `opt-theorist`  
**Target Implementer:** `@opt-explore` (GPU 2; strictly `<= 8.0 ms/step` budget, 100% Blackwell `FP8Linear` & `--compile` compatible)  
**Evidence Base:** Complete CPU forensic audit of Gen 3C `600s` dual-val runs (`results_vos/gen3c_full/gen3c_1..10`), 20 Gen 3C tuning runs (`results_vos/gen3c_tune/`), `src/second_opt/optimizers/{__init__,common,muon,okls,kfac}.py`, `docs/gen4_implementation_spec.md`, `docs/fp8_blackwell_spec.md`, and 2025–2026 frontier literature.

---

## Executive Summary & Gen 3C `600s` Forensic Table

All 7 showdown runs trained `#1 G3-0` (`iso_mid_1792_l12_1to3_2d1d_fnone`, `397.93M`, `98.22%` 2D matrices = 72 mats) under `R* = R3_v21` (`VOSLoss v2.1`, `WSD(8% warm, 22% 1-sqrt decay, min=0.02)`, `GPUZClip`, `PowerModelEMA(0.015,0.025,0.045)`, `occ_aug=0.35`, `copy_paste=0.25`, `channels_last_2d=True`, `mbs=4`, `v4`):

| Rank | Run (`optimizer`) | `lr` / `wd` | Steps (`post-st1` s) | `opt_ms` | $\Lambda_{\text{eff}}$ | `TrL_end` | **Prim. EMA (Raw)** | `P_ValL` | `D17 / SA-V / LV` | `reapJ` | **Cust. EMA (`Micro`, `N>=10`)** | `C_ValL` |
|---:|---|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|
| **1** | **`normuon`** | `1.2e-3 / 0.02` | 2,655 (`549.2`) | **5.4** | `0.052` | 0.7514 | **0.4858** (0.4833) *g=0.4863* | 1.3492 | **63.35 / 39.64** / 42.76 | 0.3114 | 0.7058 (`0.7588`, **0.7537**) | 0.7144 |
| **2** | **`normuon_v2`** | `1.8e-3 / 0.15` *(AC+CWD+μP)* | 2,658 (`548.5`) | **5.4** | `0.274` | 0.7590 | 0.4834 (**0.4842**) *g=0.4835* | 1.3420 | 63.34 / 39.03 / 42.66 | 0.3204 | **0.7124** (`0.7584`, 0.7499) | 0.7163 |
| **3** | **`hyb_norokls_normuon`** | `3.5e-2 / .0303` + `1.2e-3 / .20` | 2,639 (`560.5`) | **7.2** | `1.07 / .244` | **0.7481** | 0.4804 (0.4754) *g=0.4810* | **1.3357** *(1.3295)* | 63.21 / 38.11 / **42.79** | **0.3232** | 0.6996 (**0.7645**, 0.7531) | **0.7023** *(0.6993)* |
| 4 | `nor_okls` (`d<=1792`, CWD) | `5.5e-2 / .0303` | 2,614 (`558.0`) | 10.3 | `1.692` | 0.8113 | 0.4682 (0.4683) *g=0.4689* | 1.3543 | 61.90 / 36.89 / 41.66 | 0.3073 | 0.7032 (`0.7483`, 0.7406) | 0.7342 |
| 5 | `okls_fast` (W1 `#1`) | `3.5e-2 / .0303` | 2,580 (`564.2`) | 14.0 | `2.154` | 0.8533 | 0.4570 (0.4610) *g=0.4572* | 1.3786 | 59.18 / 37.60 / 40.30 | 0.2937 | 0.6958 (`0.7433`, 0.7356) | 0.7487 |
| 6 | `adamw` (control) | `1.0e-4 / 0.10` | 2,691 (`549.1`) | 3.1 | `0.022` | 0.8683 | 0.4476 (0.4444) *g=0.4483* | 1.3966 | 59.07 / 35.49 / 39.72 | 0.2726 | 0.6854 (`0.7261`, 0.7219) | 0.7814 |
| 7 | `nor_sqrt_kfac` | `8.0e-5 / 0.01` | 2,613 (`565.7`) | 12.2 | `0.0009` | 4.9913* | 0.3611 (0.3369) *84 spikes* | 1.6008 | 47.09 / 30.72 / 30.51 | 0.1790 | 0.5558 (`0.6120`, —) | 1.0146 |

*(Bonus Wave 4 data point: `gen3c_10_g3_9_normuon` on `DeltaGrid v1.5 2048×8`, 4,723 steps in 579.7s, hit `0.4204` Primary / `0.7036` Custom with `urms=0.00139` — confirming `aux_opt` still throttled `DeltaGrid` even under `normuon`.)*

---

## 1. Forensics of the `NorMuon` vs `NorMuon v2` Pareto Gap & Exact Pareto Fix

### 1.1 Five Forensic Facts That Explain the Entire `+0.28` Primary vs `+0.66` Custom Split
1. **Wall-time parity (`566.5s` vs `603.8s`) is pure Step-1 JIT cache, NOT training speed:** Pure post-step-1 training wall time is identical: `normuon = 549.2s` (`2,655` st, `206.8 ms/st`, `opt=5.4 ms`) vs `normuon_v2 = 548.5s` (`2,658` st, `206.3 ms/st`, `opt=5.4 ms`); only `st1_wall` differed (`54.5s` cold vs `18.1s` warm). Both ran 100% of planned steps and cooled down to `0.020 × peak_lr` (`2.4e-5` vs `3.6e-5`).
2. **`normuon_v2` ACTUALLY BEAT `normuon` on Primary Raw J&F (`0.4842` vs `0.4833`), Primary Val Loss (`1.3420` vs `1.3492`), Train–Val Gap (`+0.583` vs `+0.598`), `reappear_J` (`+0.90 pts`), and Temporal Drift (`-0.0705` vs `-0.0736`):**
   - `normuon` only took Primary EMA via EMA smoothing on `SA-V` (`0.3901 Raw -> 0.3964 EMA = +0.63 pts` at $\sigma=0.045$), whereas EMA slightly *hurt* `normuon_v2` (`0.4842 Raw -> 0.4834 EMA = -0.08 pts`).
   - On `custom_val` (`+0.66` Macro for `v2`), **`normuon` led `11/17` domains with `N >= 10` (`0.7537` vs `0.7499`, `-0.38`)** and tied `micro_JF` (`0.7588` vs `0.7584`); `v2`'s `+0.66` Macro edge came from OOD small-`N` resilience (`ua_detrac +9.44`, `aot +6.88`, `fred +4.36`, `animaltrack +3.15`, `4k_drones +1.21`) plus `+0.87 pts` sharper Custom `F` (`0.7607` vs `0.7520`).
3. **Smoking Gun — Reconstructed `wq` Weight RMS (`||W_t||_rms = 0.2 * lr_t / urms_t`, init `0.0200`):**
   - `normuon` (`lr=1.2e-3, wd=0.02`): `0.0200 → 0.0537 (s250) → 0.0643 (s500) → 0.0692 (s1k) → 0.0732 (s1.5k) → 0.0773 (s2k) → 0.0840 (s2.6k)` (`4.20×` init).
   - `normuon_v2` (`lr=1.8e-3, wd=0.15, adamc+CWD`): `0.0200 → 0.0543 (s250) → 0.0701 (s500) → 0.0817 (s1k) → 0.0882 (s1.5k) → 0.0920 (s2k) → 0.0997 (s2.6k)` (**`4.99×` init — `+19%` LARGER weight norm despite `7.5×` higher nominal `wd`!**).
4. **Why `normuon_v2` Over-Inflated `||W||_rms` AND Had Higher Plateau Train Loss (`+0.015` from `s601..2658`):**
   - **Cause A (`mup_gamma=1.0` forced `+50%` LR inflation in the `90s` tune):** `mup_okls` (`mup_gamma=1.0`) damped `w2` (`1792×5504`, `29.8%` of model) by $\sqrt{1792/5504} = 0.571\times$. To compensate at `367` steps, the `90s` tune pushed global `lr` from `1.2e-3 → 1.8e-3`. That left `w2` slightly damped (`0.85×` vs `normuon`), while running `wq/wk/wv/wo/w1` (`70%` of trunk!) **`1.50×` TOO HOT** — hitting residual-scaled `wo` (`init_rms=0.00408`) at **`8.82%/step`** (vs `5.88%` in `normuon`). Result: `v2` led `s101–600` (`1.617 vs 1.647`), then fell behind `normuon` in every window from `s601..2658` (`1.156 vs 1.144`, `1.033 vs 1.018`, `0.946 vs 0.931`, `0.787 vs 0.775`).
   - **Cause B (`CWD` asymmetry + `wd=0.15` on WSD plateau):** In `muon.py:230`, `CWD` applies `wd_factor` strictly where `(u * w) > 0` (i.e., only on coordinates already moving *toward* zero; growing coordinates get `eff_wd = 1.0`). So `CWD` let `lr=1.8e-3` inflate `||W||` to `0.0997` on growing weights while `wd=0.15` (`Lam_CWD = 0.274`, `5.3×` stronger than `normuon`'s `0.052`) aggressively pruned noisy/oscillating coordinates — explaining `v2`'s better generalization (`P_ValL -0.0072`, `reapJ +0.90`, OOD custom) AND its slightly muted `SA-V` fitting (`-0.61`)!
   - **Cause C (`adamc_wd` under WSD `1-sqrt`):** Under `WSD(0.08 warm, 0.22 1-sqrt decay, min=0.02)`, $\frac{1}{T}\sum m_t = 0.8163$ and $\frac{1}{T}\sum m_t^2 = 0.7648$ (`s2/s1 = 0.937`, invariant for all $T \ge 500$). Thus `adamc_wd` barely changes plateau WD (`-6.3%`) while cleanly turning WD down quadratically during the final 22% cooldown — **keep `adamc_wd=True`** (it prevents cooldown over-shrinking without adding a hyperparameter).

### 1.2 Exact Pareto-Winning Config (`NorMuon v2.5`) & Horizon-Transfer WD Law
To capture **BOTH** `normuon`'s low train loss / `SA-V` (`0.396+`) **AND** `normuon_v2`'s lower val loss / `reappear_J` / Custom (`0.715+`):
- **`lr = 1.35e-3`** (grid `{1.2e-3, 1.35e-3, 1.5e-3}` — eliminates `1.8e-3` QKV/`wo` overheat!),
- **`mup_gamma = 0.5`** (so `w2` gets $(1792/5504)^{0.25} = 0.755\times$ instead of harsh $0.571\times$, avoiding `90s` LR inflation while still preventing deep-MLP spectral concentration — *Muon in ViTs, May 2026*),
- **`cautious_wd = True, adamc_wd = True`**, **`wd = 0.06`** (sweep `{0.04, 0.06, 0.08}` → $\Lambda_{\text{eff}} \in [0.055, 0.114]$, dead-center between `normuon` `0.052` and `v2` `0.274`!),
- **Zero-cost `ns_mode="polar_express"` ablation** (Amsel et al. 2025 minimax 5-step quintic coefficients already live in `muon.py:71`, `0.0 ms` overhead; keep `safety_factor=1.02` for BF16 safety).

**Universal WSD Horizon-Scaling Law (`90s → 600s` & `2.65k → 6k` steps for `DeltaGrid v2` / `FP8Linear`):**
Because $\frac{1}{T}\sum_{t=1}^T m_t^2 = 0.7648$ is constant across $T$ under `WSD(0.08, 0.22, 0.02)`, hold cumulative effective decay $\Lambda_{\text{eff}} = c_{\text{cwd}} \cdot \eta_{\max} \cdot \lambda \cdot 0.7648 \cdot T$ constant ($c_{\text{cwd}} = 0.5$ with CWD, $1.0$ without):
$$\lambda(T) = \lambda_{\text{ref}} \cdot \frac{T_{\text{ref}}}{T} \cdot \frac{\eta_{\text{ref}}}{\eta_{\max}}$$

| Family / Optimizer | Target $\Lambda_{\text{eff}}$ | `T = 2,655` (`G3-0`/`Hymba`/`Corr4D`) | `T = 3,600` (`DualScale`/`FP8`) | `T = 4,700` (`DeltaGrid v2 1792`) | `T = 6,000` (`DeltaGrid v2 2048+FP8`) |
|---|---:|---:|---:|---:|---:|
| **`NorMuon v2.5`** (`lr=1.35e-3`, AC+CWD) | `0.080–0.110` | **`wd = 0.060–0.080`** | `wd = 0.045–0.060` | `wd = 0.035–0.045` | `wd = 0.027–0.035` |
| **`HybOpt v2` Attn** (`NorOKLS`, `lr=0.028`, CWD) | `0.55–0.70` | **`attn_wd = 0.020`** | `attn_wd = 0.015` | `attn_wd = 0.011` | `attn_wd = 0.009` |
| **`HybOpt v2` MLP** (`NorMuon`, `lr=1.35e-3`, AC+CWD) | `0.080–0.110` | **`mlp_wd = 0.060`** | `mlp_wd = 0.045` | `mlp_wd = 0.035` | `mlp_wd = 0.027` |
| **`NorPSGD-QUAD`** (`lr=1.35e-3`, AC+CWD) | `0.080–0.110` | **`wd = 0.060`** | `wd = 0.045` | `wd = 0.035` | `wd = 0.027` |

*(For `90s–120s` screens at `T ≈ 365–500`, fix `wd` to the `600s` target so short screens measure LR/geometry without over-regularizing, and NEVER let a `90s` tune push `lr` up `1.5×` above the `600s` plateau-stable LR!)*

---

## 2. Hybrid / Curvature / K-FAC Autopsy

### 2.1 Why `NorOKLS` (`0.4689`) Beat `OKLS_fast` (`0.4572`) Yet Both Lost to `NorMuon` Under `R3_v21`
- `nor_okls` (`max_precond_dim=1792, q=6, CWD`) beat Wave 1 `#1` `okls_fast` by **`+1.17 pts` Primary / `+0.74 pts` Custom at `-3.7 ms/step`** (`10.3` vs `14.0 ms`), confirming both NorMuon neuron-RMS balancing and `d <= 1792` blocking work cleanly.
- **Why BOTH flipped from `#1` in Wave 1 (Cosine) to `#4/#5` in Gen 3C (WSD + `R3_v21`):**
  1. **2.04× WSD Weight-Decay Explosion:** Under Wave 1 Cosine, $\frac{1}{T}\sum m_t^2 \approx 0.375$, putting `okls_fast` (`lr=0.035, wd=0.0303`) at ideal $\Lambda = 1.003$. Under Gen 3C WSD (`78%` flat plateau!), $\frac{1}{T}\sum m_t^2 = 0.765$ (**`2.04×` larger!**), pushing `okls_fast` to **$\Lambda = 2.154$** (`11.6%` weight retention → `TrL_end = 0.853` vs `normuon 0.751`!) and `nor_okls` (`lr=0.055`, over-tuned in `90s`) to **$\Lambda_{\text{uncaut}} = 3.385$ / $\Lambda_{\text{CWD}} = 1.692$** (`gn_med = 3.76–3.94`, `max_gn = 29.3`, `TrL_end = 0.811`).
  2. **Heavy-Augmentation Synergy:** Recent ViT spectral studies (*Muon in ViTs, May 2026*) confirm spectral orthogonalization gains dramatically more than Kronecker/AdamW preconditioners under heavy spatial/occlusion augmentations (`R3_v21`'s `occ_aug=0.35, copy_paste=0.25, tiny_zoom=0.20`), driving `normuon`'s `+5.57 pt` jump (`0.4306 → 0.4863`).

### 2.2 Why `hyb_norokls_normuon` Is Closer to `#1` Than Its `0.4810` Headline Suggests
Look beyond the `0.4810 / 0.6996` headline in the Executive Summary table: **`hyb_norokls_normuon` ALREADY WON `#1` OF ALL 7 OPTIMIZERS ON:**
- **Train Loss (`0.7481`)**, **Primary Val Loss (`1.3295` Raw / `1.3357` EMA, `-0.0135` vs `normuon`)**, **Custom Val Loss (`0.6993` Raw / `0.7023` EMA, `-0.0121` vs `normuon`)**,
- **Custom Micro J&F across all 1,285 clips (`0.7645`, `+0.57 pts` over `normuon`!)** — crushing `normuon` on the largest real domains: `sav(411) +1.10`, `mosev2(40) +1.18`, `bdd100k(109) +1.09`, `trackingnet(103) +0.97`, `vidor(210) +0.57`, `lvos_v2(22) +0.47`,
- **Primary `LVOS_v2` (`0.4279` EMA / `0.4302` Raw)** and **Primary `reappear_J` (`0.3232`, `+1.18 pts` over `normuon`!)**, at **`7.2 ms/step`** and `53.7 GB` VRAM!

**Why it finished `#3` (`0.4804 / 0.6996`) — 3 Exact Fixable Bugs in `__init__.py:259–292`:**
1. **Hardcoded `mlp_wd = 0.20` + `mup_gamma = 1.0` at `mlp_lr = 1.2e-3`:** Gave `w2` (`30%` of model) an effective step of `0.685e-3` (`0.57×` of `normuon`!) with `4.7×` higher MLP WD (`Lam_CWD = 0.244` vs `0.052`).
2. **WSD-Unadjusted Attention LR/WD (`lr=0.035, wd=0.0303` → `Lam_CWD = 1.077`):** Caused noisy late attention updates (`SA-V` jumped `+1.90 pts` from Raw `0.3621` → EMA `0.3811`, vs `normuon`'s `+0.63`).
3. **Single `N=1` outlier (`aot = 0.0626` vs `normuon 0.1890`)** cost `-0.49 pts` on 26-domain Custom Macro alone.
**Verdict:** **YES — fixing `HybOpt` with the `NorMuon v2.5` MLP recipe (`mlp_lr=1.35e-3, mlp_wd=0.06, mup_gamma=0.5`) + WSD-calibrated `NorOKLS` (`attn_lr=0.028, attn_wd=0.020, q_poles=4 → ~6.1 ms`) has the single highest ceiling to beat `normuon` on BOTH Primary (`0.492–0.500+`) and Custom (`0.715–0.722+`)!**

### 2.3 Complete Autopsy of `nor_sqrt_kfac` (`0.3612`): **DROP From Gen 4 Mainline**
Contrary to appearances, `nor_sqrt_kfac` did **NOT** plateau smoothly — **it matched `normuon`'s train loss dead-even through step `1,800` (`0.9363` vs `0.9364`), then suffered a catastrophic runaway explosion at step `1,890` (`gn = 6.12 → 24.15 → 622.8 → 853.8 → 50,052.7`, `84` loss spikes, `EMA 0.015` collapsed to `0.1829`)!**

**Three Compounding Root Causes (Verified in `kfac.py` & `metrics.jsonl`):**
1. **Zero Effective Weight Decay (`Lam_CWD = 0.00085`) + Unscaled `target_rms=1.0` Over-Stepping `wo`/`w2` by `4.9×`:** Because `update_norm_mode="rms"` sets every layer's update RMS to `1.0` (no `0.2` Moonlight factor or `muP` shape factor), `lr` had to be cut `15×` to `8e-5`, collapsing `Lam_CWD = 0.5 * 0.01 * 0.1706 = 0.00085` (literally `0` WD!). Meanwhile `wq` (`init_rms=0.020`) barely moved (`||W||_rms: 0.0200 → 0.0219`), while residual-scaled `wo`/`w2` (`init_rms=0.00408`) took **`4.9×` larger relative steps (`2.55%/step`) with zero WD**, priming `ReLU²` residual variance for late-plateau explosion.
2. **Unclipped Backward-Hook `B_batch` + `rms` Erasing `ZClip` + `cautious=True` (`1/p`) Death Spiral:** `kfac.py:1654` captures `D_sub` inside `register_full_backward_hook` **BEFORE `GPUZClip` runs (`train_vos.py:1928`)**! A modest spike (`gn = 8 → 24` at `s1840–1890`) injects `600×` unclipped `B_batch` into `S_B` and `Z_B`; then `update_norm_mode="rms"` erases `ZClip`'s scalar dampening by re-normalizing `U` back up to `target_rms=1.0`; then `cautious=True` (`kfac.py:2211`) amplifies surviving coordinates by `1 / max(p, 1e-3)` (up to `1,000×`!) whenever corrupted `B^{-1/2} M A^{-1/2}` misaligns with `G` — triggering an unrecoverable positive-feedback blowup (`gn = 50,052`).
3. **Structural Disqualification for Gen 4 (`12.2 ms/step` + `@torch.compiler.disable` Hooks):** Even during healthy steps `1–1800`, it only *tied* `normuon` (`0.9363` vs `0.9364`) at `2.26×` the optimizer latency (`12.2` vs `5.4 ms`, exceeding the `<= 8 ms` cap) and `+4.9 GB` VRAM, while per-Linear hooks clash directly with Blackwell `FP8Linear` and `--compile`.

> **Decision: DROP `nor_sqrt_kfac` from Gen 4 GPU sweeps.** *(Archival 4-line fix if ever revisited offline: set `cautious=False`, `target_rms = 0.2 * min(1, sqrt(m/n))^0.5` so `lr ~ 1.2e-3, wd ~ 0.06` restores real $\Lambda$, clamp hook `D_sub` RMS against EMA, and skip factor updates when `ZClip` triggers.)*

---

## 3. Top-3 Ranked High-ROI Gen 4 Optimizer Innovations (`<= 8.0 ms/step`, GPU 2)

| Priority | Innovation (`@register_optimizer` / Flag) | Est. `600s` Gain (`Prim / Cust`) | B300 `opt_ms` | Extra VRAM | Impl. Effort | FP8 & Compile Safe? |
|---:|---|---:|---:|---:|---:|---|
| **#1** | **`NorMuon v2.5` + Upgraded `Aux` (`C-AdamW+CWD` + `channels_last`-safe `4D-Conv/FPN NorMuon`)** | **`+0.6–1.4` / `+0.8–1.5`** *(+1.5–2.5 on Gen 4 `aux`-heavy models!)* | **`5.5–6.2 ms`** | `~0.0 GB` | Low (`~95 LOC`) | **100% Yes** |
| **#2** | **`HybOpt v2` (`hyb_norokls_normuon_v2`, `q=4`, WSD-calibrated + Bridge routing + `C-AdamW+CWD` aux)** | **`+0.7–1.5` / `+0.9–1.6`** *(#1 LVOS / ValL / Micro)* | **`6.1–6.6 ms`** | `+1.4 GB` | Low (`~50 LOC`) | **100% Yes** |
| **#3** | **`NorPSGD-QUAD` (`psgd_kron` — 100% Inverse-Free Sym-QUAD Kronecker Whitening + NorMuon RMS + CWD)** | **`+0.4–1.3` / `+0.5–1.3`** *(replaces K-FAC at `2.5×` speed!)* | **`4.5–5.5 ms`** | **`+0.20 GB`** *(`28×` < OKLS!)* | Med (`~220 LOC`) | **100% Yes** *(0 hooks!)* |

*(Explicitly **DEPRIORITIZED** for Gen 4: **SA-CWD** requires an extra SVD/NS cone projection per step (`+1.8 ms/step`, lower ROI than `CWD + mup_gamma=0.5`); **Lookahead** is redundant with `PowerModelEMA(0.015,0.025,0.045)` + `WSD 1-sqrt` cooldown; standalone **Dual-LR** is already subsumed by `HybOpt v2`, `mup_gamma=0.5`, and `out_linear_lr_scale=0.5`.)*

---

### Innovation #1: `NorMuon v2.5` + Upgraded `Aux` (`C-AdamW + CWD` & `channels_last`-Safe `4D-Conv/FPN NorMuon`)

**Why Highest ROI:** In `G3-0`, `aux_decay = 6.50M` (`4.08M` 4D `Conv2d` + `1.84M` `decoder.tap_projs` 2D `Linear` + `0.34M` SIREN `out_linear`). In Gen 4 (`DualScale`, `CorrHyena-4D`, `DeltaGrid v2`), `aux_decay` nearly **doubles to `10.5M–13.2M`** (`delta_merge` `Conv2d(1024→2048, k=2)` = `7.3M`, `DualScale` ConvNeXt stem + `64×64` FPN, `CorrHyena-4D` correspondence MLPs) sitting serially on the critical path to `512²` mask boundaries (`F`)!

#### 1A. `NorMuon v2.5` Tweaks (`src/second_opt/optimizers/muon.py`, `~10 LOC`)
- Keep `@register_optimizer("normuon_v2")` 100% backward-compatible on existing kwargs, and register `@register_optimizer("normuon_v25")` (or expose `mup_gamma=0.5`, `ns_mode="jordan"|"polar_express"`, `aux_opt_mode="adamw"|"cautious_adamw"`, `aux_conv_normuon=False|True` via `optimizer_kwargs`):
  - Default `normuon_v25`: `normuon=True, scale_mode="mup_okls", mup_gamma=0.5, cautious_wd=True, adamc_wd=True, weight_decay=0.06, ns_mode="jordan"` (ablate `"polar_express"` at `+0.0 ms`).
  - Effective update scale on `(m, n)`: $s(m,n) = 0.2 \sqrt{\max(m,n)} \cdot \min(1, \sqrt{m/n})^{0.5}$ → `1.000×` on `QKV/O` & `w1`, **`0.755×`** on `w2` (`1792×5504`) and `0.707×` on `w2` (`2048×8192`).

#### 1B. `CautiousAdamW` (`C-AdamW + CWD`) for `aux_opt` (`src/second_opt/optimizers/common.py`, `~55 LOC`)
Applies Liang et al. (`arXiv:2411.16085`) cautious sign-masking **with capped rescale** + Chen et al. (`arXiv:2510.12402`) CWD inside `build_hybrid_matrix_optimizer(..., aux_opt_mode="cautious_adamw")` — reusable by **ALL** matrix optimizers (`normuon`, `normuon_v25`, `hyb_v2`, `psgd_kron`)!
- Exact per-step equations for every aux param $w$ with grad $g$ (`betas=(0.9, 0.95)`, `eps=1e-8`, `caut_cap=2.5`):
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
  $$u_t = \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon}, \qquad \phi_t = \mathbb{I}[u_t \odot g_t > 0], \qquad \bar{\phi}_t = \operatorname{mean}(\phi_t)$$
  $$\tilde{u}_t = \min\!\left(\frac{1}{\max(\bar{\phi}_t, 10^{-3})},\; \text{caut\_cap}\right) \cdot (\phi_t \odot u_t) \qquad \text{(note: }\text{caut\_cap}=2.5\text{ prevents }1/p\text{ blowups!)}$$
  $$w_t = w_{t-1} \odot \big(1 - \eta_t \lambda_{\text{aux}} \cdot \mathbb{I}[\tilde{u}_t \odot w_{t-1} > 0]\big) - \eta_t \tilde{u}_t$$
  - **CRITICAL:** For `aux_siren_pos` (`_lr_scale`) and `aux_no_wd` (norms, biases, `short_conv`, `A_log`, `gate_bu/td`), set `cautious_mask=False` on 1D/0D tensors (`p.ndim <= 1`, plain AdamW) and apply `C-AdamW + CWD` strictly to `ndim >= 2` `aux_decay` tensors (`<= 0.15 ms` via `@torch._foreach` / 1 Triton kernel!).

#### 1C. CRITICAL BUG FIX & Zero-Copy `channels_last`-Safe `4D-Conv / FPN NorMuon` (`common.py` + `muon.py`, `~30 LOC`)
**Verified CPU Bug Trap:** Under `R3_v21`'s `--channels-last-2d`, 4D `Conv2d` weights have `NHWC` strides `(kH*kW*C_in, 1, kW*C_in, C_in)` (`is_contiguous() == False`). Current `common.py:556` (`tensor.view(C_out, -1)`) **CRASHES with `RuntimeError`** on `channels_last` 4D tensors!
- **Exact Zero-Copy Fix in `common.py:param_as_2d` (CPU-verified identical storage `data_ptr` & `3.4e-5` bit-exact SVD invariance since polar orthogonalization $O(G\Pi) = O(G)\Pi$ is column-permutation invariant!):**
  ```python
  def param_as_2d(tensor: torch.Tensor, *, allow_conv2d: bool = True, allow_conv3d: bool = True) -> torch.Tensor:
      if tensor.ndim == 2:
          return tensor
      if allow_conv2d and tensor.ndim == 4:
          if tensor.is_contiguous():
              return tensor.view(int(tensor.shape[0]), -1)
          if tensor.is_contiguous(memory_format=torch.channels_last):
              return tensor.permute(0, 2, 3, 1).view(int(tensor.shape[0]), -1)  # ZERO-COPY contiguous!
          return tensor.reshape(int(tensor.shape[0]), -1)
      if allow_conv3d and tensor.ndim == 5:
          if tensor.is_contiguous():
              return tensor.view(int(tensor.shape[0]), -1)
          if tensor.is_contiguous(memory_format=torch.channels_last_3d):
              return tensor.permute(0, 2, 3, 4, 1).view(int(tensor.shape[0]), -1)  # ZERO-COPY contiguous!
          return tensor.reshape(int(tensor.shape[0]), -1)
      raise ValueError(f"Unsupported matrix shape {tuple(tensor.shape)}")
  ```
- **Also update `muon.py:836, 845`** (`_can_use_triton_stats` / `_can_use_triton_apply`): accept `param_as_2d(t).is_contiguous()` (and for `channels_last`, note `p.data_ptr()` and `g.data_ptr()` are STILL identical to the contiguous `(C_out, kH*kW*C_in)` flat buffer — **verify `p.is_contiguous() == g.is_contiguous()` and `p.is_contiguous(memory_format=torch.channels_last) == g.is_contiguous(memory_format=torch.channels_last)` before dispatching Triton pointer-based kernels so `p` and `g` never mix NCHW/NHWC column order!** If layout differs, automatically fall back to the vectorized PyTorch path which aligns both via `param_as_2d`!).
- **Selective Opt-In Aux Promotion (`aux_conv_normuon=True`):** Route **ONLY** non-depthwise `Conv2d` (`groups==1, min(C_out, C_in*kH*kW) >= 64`) and decoder/bridge 2D `Linear`s (`decoder.tap_projs.*`, `corr_mlp`, `corr_to_trunk`, `delta_merge`) inside `aux_decay` to a lightweight replicated `NorMuonOptimizer` (`lr = aux_conv_lr ≈ 1.0e-3`, `wd = 0.04`, `cautious_wd=True`, `adamc_wd=True`, `mup_gamma=0.5`, **only `47.6 GF` = `~0.45 ms/step` on B300!**).
  - **STRICT EXCLUSION LIST (NEVER orthogonalize — keep in `C-AdamW`):** `patch_embed.{rgb_proj,prompt_proj}` (ablate separately; keep in `aux` by default since pixel-input stems have `C_in=1..3`), `kernel_gen.*` / SIREN (`out_linear`, `pos_linear`, `hidden_linears`), `mask_head*`, `aux_heads*`, `occ_head*`, `convex_up.weight_net` final `1×1` layer, all `Conv1d` / depthwise `groups > 1` convs, and all norms/biases/embeddings.

---

### Innovation #2: `HybOpt v2` (`@register_optimizer("hyb_norokls_normuon_v2")`)

Builds directly on our `#1 Val-Loss / #1 Custom-Micro / #1 LVOS_v2 / #1 reappear_J` `hyb_norokls_normuon` (`__init__.py:184–312`) with **4 surgical upgrades (~50 LOC):**
1. **Fix MLP Sub-Optimizer (`NorMuon v2.5` defaults):**
   - `mlp_lr_ratio = 1.35e-3 / 2.8e-2` (`0.0482`, so `lr=0.028 → mlp_lr=1.35e-3`),
   - `mlp_wd = 0.06` (down from `0.20`!), `mlp_scale_mode = "mup_okls"`, `mup_gamma = 0.5` (down from `1.0`!), `mlp_adamc_wd = True`, `mlp_cautious_wd = True`.
2. **WSD-Calibrated `NorOKLS` Attention Sub-Optimizer (`~6.1 ms/step` total `opt_ms`!):**
   - Default `lr = 0.028`, `weight_decay = 0.020` (`Lam_CWD = 0.57` at `T=2,655` WSD, eliminating the `+1.90` Raw→EMA `SA-V` oscillation), `cautious_wd = True`, `normuon_norm = True`, **`q_poles = 4`** (sufficient on well-conditioned `1792×1792` QKV/O, saving `~1.1 ms` decomp vs `q_poles=6` -> total `opt_ms ≈ 6.1 ms`, `53.5 GB` VRAM!).
3. **Gen 4 Routing Upgrade (`_is_normuon_matrix_spec` replacing `_is_mlp_matrix_spec` in `__init__.py:153`):**
   - Route **BOTH** MLP matrices (`w1/w2/w3/fc1/fc2/gate/up/down_proj`) **AND** high-aspect cross-scale bridge matrices (`w_bu`, `w_td` in `DualScale-HyenaFA` & `DeltaGridHyena v2`, aspect `3.5:1–4:1`) to `NorMuon v2.5`!
   - Keep `NorOKLS` strictly on **mixer projections** (`wq, wk, wv, wo` in `VOSHybridBlock`, `HymbaVOSBlock.{hyena,attn,wo}`, `hi_blocks`, `lo_blocks`, `MemoryAttentionBlock`).
4. **Pair with Upgraded `aux_opt` (`aux_opt_mode="cautious_adamw"`):** Gives zero-overhead cautious regularization on `HighResBoundaryStem`, `SimpleFPNSkipDecoder`, `DualScaleFPNDecoder`, and `CorrHyena-4D` correspondence heads.

---

### Innovation #3: `NorPSGD-QUAD` (`@register_optimizer("psgd_kron")` — New `src/second_opt/optimizers/psgd_kron.py`, `~220 LOC`)

**Why This Replaces `K-FAC` as Our Frontier Second-Order Curvature Bet:**
`PSGD-Kron` with Xi-Lin Li's **100% Inverse-Free Symmetric QUAD** Lie-group geometry gives true two-sided Kronecker inverse-square-root whitening $P_L \otimes P_R \to (\Sigma_L \otimes \Sigma_R)^{-1/2}$ with:
- **ZERO forward/backward hooks** (uses gradients only — 100% compatible with Blackwell `FP8Linear` & `--compile`),
- **ZERO `eigh`, ZERO Cholesky, ZERO `solve_triangular`, ZERO random Gaussian probes $V$** (pure batched Tensor Core `bmm`s!),
- **`0.39 GB` total state VRAM on 1/8 GPU** (`195 MB` momentum + `193 MB` `Q` factors — **`28×` less preconditioner VRAM than `NorOKLS`**!),
- **`~4.5–5.5 ms/step` total `opt_ms`** (faster than `NorMuon` on apply, amortized over `precond_update_prob`!).
- **CPU-verified** (`rel_err = 0.1169` vs exact $(\Sigma_L \otimes \Sigma_R)^{-1/2}$ even after two injected `50×` gradient spikes — `4.2×` more accurate than probe-based triangular PSGD-Kron `0.4995`!).

#### Exact Mathematical Specification (100% Self-Contained for `@opt-explore`)
For each owned 2D matrix $W \in \mathbb{R}^{m \times n}$ (shape-bucketed contiguously into `(K, m, n)` just like `muon.py`/`okls.py`), choose factor type per axis using `max_size_triangular = 2048`:
- If `dim <= 2048`: symmetric dense FP32 factor $Q \in \mathbb{R}^{\text{dim} \times \text{dim}}$ with cached $P = Q^2 \succeq 0$ (strictly PSD by construction!).
- If `dim > 2048` (e.g. MLP `d_ff = 4608..8192`): diagonal FP32 vector $q \in \mathbb{R}^{\text{dim}}$ with $p = q^2 > 0$.

1. **Step-0 Scale-Calibrated Warm Start (eliminates warmup lag):**
   $$\alpha_0 = \big(\operatorname{rms}(G_0) + 10^{-8}\big)^{-1/4}, \qquad Q_L^{(0)} = \alpha_0 I_m \;\text{(or } \alpha_0 \mathbf{1}_m\text{)}, \qquad Q_R^{(0)} = \alpha_0 I_n \;\text{(or } \alpha_0 \mathbf{1}_n\text{)}$$
2. **Nesterov Momentum (FP32, $\beta_1 = 0.95$):**
   $$M_t = \beta_1 M_{t-1} + G_t, \qquad N_t = G_t + \beta_1 M_t$$
3. **Deterministic Annealed Preconditioner Update** (identical across all 8 ranks — zero RNG divergence! Run at step $t$ iff `t <= 50` or `(t <= 300 and t % 3 == 0)` or `(t <= 1000 and t % 8 == 0)` or `t % 16 == 0`, giving ~13% mean update rate over 2,655 steps):
   - Form whitened gradient $Y = P_L G_t P_R$ (in BF16 `bmm` for dense sides, broadcast mul for diagonal sides; FP32 accum).
   - **Dense axis (e.g. Left $m \le 2048$):**
     $$A_L = \frac{1}{n} Y Y^\top \;\;(\text{BF16 SYRK} \to \text{FP32}), \qquad E_L = A_L - I_m, \qquad d_L = \|A_L + I_m\|_F + 10^{-6}$$
     $$Q_L \leftarrow \operatorname{sym}\!\Big(Q_L - \eta_p \frac{E_L}{d_L} Q_L\Big) \qquad (\eta_p = 0.15\text{–}0.25)$$
     *(Self-normalizing denominator $d_L$ strictly bounds $\|E_L / d_L\|_F \le 1$, guaranteeing 100% immunity to `50×` gradient spikes!)*
   - **Diagonal axis (e.g. Left $m > 2048$):**
     $$a_L = \frac{1}{n}\operatorname{row\_sum}(Y^{\odot 2}) \in \mathbb{R}^m, \qquad d_L = \max_i(a_{L,i} + 1.0) + 10^{-6}$$
     $$q_L \leftarrow \operatorname{clamp}\!\left(q_L - \eta_p \frac{a_L - 1}{d_L} \odot q_L,\; 10^{-3},\; 10^{3}\right)$$
   - *(Symmetric rules for Right axis using $A_R = \frac{1}{m} Y^\top Y$ or $a_R = \frac{1}{m}\operatorname{col\_sum}(Y^{\odot 2})$.)*
   - **Gauge Balancing (every update step, $O(d^2)$):** Rescale $Q_L, Q_R$ so $\|Q_L\|_F / \sqrt{m} = \|Q_R\|_F / \sqrt{n} = \sqrt{n_L n_R}$ (prevents one factor drifting toward `0` while the other explodes!), then refresh cached BF16/FP32 $P_L = Q_L^2$, $P_R = Q_R^2$ (adding tiny spectral floor `1e-4 * mean(diag(Q)) * I` to prevent dead-`ReLU²` singularity).
4. **Two-Sided Whitening + `NorMuon` RMS Calibration + `muP` + `AdamC-CWD` Apply (Every Step, `~0.6 ms`):**
   $$\tilde{U}_t = P_L N_t P_R \quad (\text{2 BF16 `bmm`s on dense sides!})$$
   $$\hat{U}_t = \frac{\tilde{U}_t}{\operatorname{rms}(\tilde{U}_t) + 10^{-8}} \cdot \underbrace{0.2 \cdot \min\!\big(1, \sqrt{m/n}\big)^{0.5}}_{\text{exact NorMuon v2.5 RMS scale!}}$$
   - Apply `_apply_normuon_rms_inplace_(\hat{U}_t)` (reusing `okls.py:549`, Frobenius-preserving long-axis per-neuron EMA RMS norm at `+0.25 ms`!),
   - Apply `AdamC + CWD` (`wd_eff = wd * lr * (lr / base_lr)`, masked by `(\hat{U}_t * W) > 0`):
     $$W_t = W_{t-1} \odot \big(1 - \text{wd}_{\text{eff}} \cdot \mathbb{I}[\hat{U}_t \odot W_{t-1} > 0]\big) - \eta_t \hat{U}_t$$
   - **Why the `0.2 * min(1, sqrt(m/n))^0.5` RMS calibration is critical:** Unlike `NorSqrtKFAC` (which forced `lr=8e-5` and collapsed WD to `0.00085`), calibrating $\operatorname{rms}(\hat{U}_t)$ directly to `NorMuon v2.5` guarantees **1:1 `lr` & `wd` transfer** (`lr ≈ 1.2e-3–1.5e-3`, `wd ≈ 0.06` → exact $\Lambda_{\text{eff}} \approx 0.08–0.11$)!

---

## 4. Gen 4 Architecture Routing, FP8 Contract & Validation Grids

### 4.1 Exact Parameter Routing Across All 4 Gen 4 Families (`docs/gen4_implementation_spec.md`)

| Gen 4 Family (`total / mat% / aux`) | Tier-1 `Matrix` Bucket Shapes | `NorMuon v2.5` | `HybOpt v2` (`NorOKLS` vs `NorMuon`) | `NorPSGD-QUAD` (`max_tri=2048`) | `Aux` (`C-AdamW+CWD` / opt. `4D-Conv NorMuon`) |
|---|---|---|---|---|---|
| **`HymbaVOS-Parallel`** (`1792×12` / `2048×8`, `97.7%`, `8.9–9.2M` aux) | `h_{q,k,v}: (1024, d)`, `a_{q,k,v}: (d_a, d)`, `wo: (d, d)`, `w1/w2: (5760/8192, d)` | All Tier-1 (`mup_gamma=0.5` damps `w2` & wide `h/a` inputs cleanly) | **`NorOKLS`:** `h/a_{q,k,v}, wo` (`dim <= 2048`) <br>**`NorMuon`:** `w1, w2` | **Dense-Dense:** `h/a_{q,k,v}, wo` <br>**Diag-Dense:** `w1, w2` (`5760/8192` diag!) | `norm_h/a, beta_h/a, v_resid_logit` → `aux_no_wd` (plain AdamW); stem + `HybridS2ConvexUp` + `tap_projs` → `C-AdamW+CWD` (or `4D-Conv NorMuon`) |
| **`DualScale-HyenaFA`** (`L=12`/`L=8`, `97.1%`, `11.75M` aux) | `hi`: `(512,512)`, `(1024,512)`; `lo`: `(1792/2048)^2`, `(4608/6912, d)`; **`bridges`: `w_bu (d, 512)`, `w_td (512, d)`** | All Tier-1 (`mup_gamma=0.5` damps `w_td` `(512,2048)` by `0.707×`, preventing `hi` blast!) | **`NorOKLS`:** `hi/lo` QKV+O <br>**`NorMuon`:** `hi/lo` MLP **+ `bridges.{w_bu, w_td}`** *(saves buckets & prevents OKLS `s_shape` under-stepping `w_td`!)* | **Dense-Dense:** `hi/lo` QKV+O, `hi` MLP, `bridges` <br>**Diag-Dense:** `lo` MLP | `dw_pool`, `gate_bu/td` → `aux_no_wd`; stride-2 ConvNeXt stem (`512→1792`) + `64²` `DualScaleFPN` → **`C-AdamW+CWD` + `4D-Conv NorMuon` (HIGHEST ROI HERE!)** |
| **`CorrHyena-4D`** (`1792×12`, `96.7%`, `13.18M` aux) | Identical to `G3-0` (`1792^2`, `5376×1792`) | All Tier-1 | **`NorOKLS`:** QKV+O <br>**`NorMuon`:** `w1, w2` | **Dense-Dense:** QKV+O <br>**Diag-Dense:** `w1, w2` | `logit_scale`, `gamma_in/mid` → `aux_no_wd`; `AllPairs`/`Local4D` corr MLPs (`441→256→256`, `corr_to_trunk`) + FPN → **`C-AdamW+CWD` + `4D-Conv NorMuon`** |
| **`DeltaGridHyena v2`** (`1792×12` / `2048×8`, `97.4%`, `10.50M` aux) | `hi`: `4× (512^2, 1024×512)`; `lo`: `(1792/2048)^2`, `(5120/7168, d)`; **`bridges`: `(d, 512)`/`(512, d)`** | All Tier-1 (**scale `wd` down via Sec. 1.2 law for `4.7k–6k` steps!**) | **`NorOKLS`:** `hi/lo` QKV+O (`attn_wd=0.011` @ 4.7k st!) <br>**`NorMuon`:** `hi/lo` MLP + **`bridges`** (`mlp_wd=0.035`) | **Dense-Dense:** `hi/lo` QKV+O, `bridges` <br>**Diag-Dense:** `lo` MLP (`wd=0.035`) | `BatchedParallelGatedCarry` → `aux_no_wd`/`C-AdamW`; `delta_merge` `Conv2d(1024→d, k=2)` (`7.3M`!) + FPN → **`4D-Conv NorMuon` removes serial AdamW choke!** |

### 4.2 Blackwell `FP8Linear` Interaction Contract (`docs/fp8_blackwell_spec.md`)
- All 3 Gen 4 optimizers operate **strictly on FP32 master weights & FP32 gradients** (`FP8Linear` casts `dW` back to FP32 `weight.grad` and quantizes `weight` on the fly in `forward()`, never caching by `_version`!).
- **Zero hooks** across `NorMuon v2.5`, `HybOpt v2`, and `NorPSGD-QUAD` → 100% compatible with `FP8Linear` (`rowwise` & `mxfp8`), `--compile-conv-heads`, and `DDP(static_graph=True)`!
- **FP8 Step-Count Transfer:** When `FP8Linear` raises throughput `~1.35×` (`2,655 → ~3,600` steps in `600s`), automatically apply the Section 1.2 Horizon Law (`wd_fp8 = wd_bf16 * (2655 / 3600) ≈ 0.74 * wd_bf16`, e.g., `NorMuon v2.5` `wd = 0.045`, `HybOpt v2` `attn_wd = 0.015, mlp_wd = 0.045`).

### 4.3 Concrete Implementation & Validation Plan for `@opt-explore` (GPU 2 → 8-GPU Screen)

**Unit/Microbench Gate on GPU 2 (before any 8-GPU run):**
1. Add tests to `tests/test_muon.py` & new `tests/test_psgd_kron.py`: (a) `channels_last` 4D `Conv2d` & `channels_last_3d` 5D `Conv3d` zero-copy parity in `param_as_2d` and `MuonOptimizer` (both Triton and fallback paths); (b) `CautiousAdamW` (`C-AdamW + CWD`) finite grads, `caut_cap=2.5` spike guard, and `state_dict` roundtrip; (c) `NorPSGD-QUAD` convergence to $(\Sigma_L \otimes \Sigma_R)^{-1/2}$, `50×` spike resilience, `DDP` rank-deterministic schedule, and `<= 5.5 ms` 1/8-GPU B300 latency microbenchmark; (d) 2-step smoke of all 3 optimizers on `debug_iso_relu2` + all 4 Gen 4 debug presets once landed.

**Recommended Initial HP Grids (`120s` Screen on `G3-0` + `R*`, then Top 3 to `600s` Dual-Val):**
1. **`NorMuon v2.5` Pareto Sweep (4 runs, `120s` → Top 1 to `600s`):**
   - Base: `lr=1.35e-3, wd=0.06, mup_gamma=0.5, adamc_wd=True, cautious_wd=True, aux_lr=9e-4, aux_opt_mode="cautious_adamw"`
   - Grid variations: `(a) wd=0.04`, `(b) wd=0.08`, `(c) ns_mode="polar_express"`, `(d) aux_conv_normuon=True (aux_conv_lr=1.0e-3)`.
   - *Note:* Always check `wd=0.06` directly in `600s` (since WD regularization benefits appear primarily after `1,000+` steps!).
2. **`HybOpt v2` (`hyb_norokls_normuon_v2`, 3 runs, `120s` → Top 1 to `600s`):**
   - Base: `lr=0.028, weight_decay=0.020, q_poles=4, mlp_lr=1.35e-3, mlp_wd=0.06, mup_gamma=0.5, aux_lr=9e-4, aux_opt_mode="cautious_adamw"`
   - Grid variations: `(a) lr=0.032, q_poles=6`, `(b) aux_conv_normuon=True`.
3. **`NorPSGD-QUAD` (`psgd_kron`, 3 runs, `120s` → Top 1 to `600s`):**
   - Base: `lr=1.35e-3, weight_decay=0.06, max_size_triangular=2048, precond_lr=0.20, adamc_wd=True, cautious_wd=True, aux_lr=9e-4, aux_opt_mode="cautious_adamw"`
   - Grid variations: `(a) lr=1.0e-3`, `(b) lr=1.8e-3, precond_lr=0.15`.

*(Expected Outcome on `G3-0` + `R3_v21` in `600s`: closing the `NorMuon`/`v2` Pareto gap + `C-AdamW+CWD` / `4D-Conv NorMuon` `aux_opt` + WSD-fixed `HybOpt v2` targets **`0.493–0.502+` Primary EMA** and **`0.716–0.725+` Custom EMA** at `5.4–6.5 ms/step`, BEFORE Gen 4 architectures and `R4` recipe gains!)*
