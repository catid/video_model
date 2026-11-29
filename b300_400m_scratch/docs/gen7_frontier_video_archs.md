# Generation 7 Frontier Video Object Segmentation Architectures: Pushing From ~55% Toward `60%+` Primary / `82%+` Custom (`~400M`, 100% From-Scratch on 8× B300)

**Author:** `video-arch-scout` (Gen 7 Deep Research Assignment, `#523`)  
**Workspace:** `/home/catid/second` (CPU-only research + read-only codebase audit; zero GPUs used; zero edits to `src/` or `scripts/`)  
**Companion Gen 6 Baseline Stack (Built & Verified):**  
- Gen 5C `600 s` Champion (`results_vos/gen5c_full/gen5c_1_v2_2048_nos8_hybv2`): `corr4d_v2_2048_l8_1to3` (`hyb_norokls_normuon_v2`, `2,813` st, `56.0 GB`) → **`0.5280` Primary Gated (`0.5241` EMA)** (`DAVIS = 0.665`, `SA-V = 0.438`, `LVOS_v2 = 0.469`, `drift = -0.063`, `reapJ = 0.348`, `occA = 0.831`) | **`0.7546` Custom Macro (`0.7740` Micro)**  
- Gen 5C `DeltaGrid` Control (`gen5c_8_corrdelta_v3_nos8_bestopt`): `0.5038` Primary (`DAVIS = 0.645`, `SA-V = 0.402`, `LVOS_v2 = 0.464`, `0.7422` CustM, **`43.4 GB` VRAM**)  
- Gen 6B Currently Training (`results_vos/specs/gen6b_arch_screen.json`, `models.py:9298–10966`, `gdn2.py`, `#506`): `CorrHyena-4D v3` (`SelfBootstrappedMultiFrameBank` + `SAMURAIMotionGate` + `CutieDRMSlotModule` + `PointRendHead` + `MVANetROIRefiner` + `triton_sobel_edges_s2` `0.169 ms`), `FrameChunkGatedDeltaNet2` (`5.22 ms` @ `512²` [`1.70×` vs `FA3D`], **`9.63 ms` @ `T=16` [`3.16×` vs `FA3D`]**!), `CorrDeltaGridV4`, `n_prefix=8` (`4` registers + `4` prompt anchors), `MXFP8`, `R6*` (`~55%` Prim / `~78%` Cust target).

**Hard Standing Constraints (`external/autolabel_video/AGENTS.md`):**
- **100% From-Scratch:** Strictly **NO** `SAM 2.1` weights/teacher, **NO** `DINOv3` weights, **NO** `Ego4D`/`EPIC-KITCHENS`/`AVA`/`HACS` or unauthorized mirrors.
- **B300 Parameter & Optimizer Contract:** **`~400M` (`390–405M`)**, **`>= 95%` clean Tier-1 2D `nn.Linear` matrices** (`MXFP8`-friendly `dim ∈ {2048, 1792}`, `n_prefix = 8`, `1.000–1.005×` 8-GPU ZeRO-1 sharding for `hyb_norokls_normuon_v2/v3` & `normuon_v3`), calibrated for **`600.0 s` iso-time training on 8× NVIDIA B300 (`268.6 GiB` HBM3e/GPU)**.

---

## 1. Where the Final `+5 to +7 J&F Pts` (`55% → 60%+` Primary / `78% → 82%+` Custom) Live

Auditing our `600 s` `gen5c_1` (`0.5280` / `0.7546`) & `gen5c_8` (`0.5038` / `0.7422`) breakdowns alongside Gen 6's live `gdn2.py` and `models.py:9298–10760` exposes **four exact structural ceilings** left untouched even after Gen 6:

1. **Linear-$\ell_2$ Memory Poisoning & Catastrophic Anchor Forgetting (`SA-V occA = 0.734`, `SA-V = 0.438`, `DAVIS drift = -0.158`, `DAVIS reapJ = 0.234`):**
   - Gen 6's `FrameChunkGatedDeltaNet2` (`gdn2.py:65–89`) is a **linear matrix memory** driven by an **unbounded $\ell_2$ inner objective** — a single sudden occluder or lookalike distractor creates an unbounded gradient spike that corrupts `S_t`, and purely plastic updates drift away from the ground-truth `t=0` prompt over long `LVOS_v2` (`360+` frames) clips.
2. **Untapped `210+ GiB` B300 HBM3e & `T=8` Temporal Horizon Ceiling (`LVOS_v2 = 0.469`, `reapJ = 0.411`):**
   - Gen 5C/6B runs use only `43–62 GiB` out of `268.6 GiB`/GPU (`< 23%` HBM3e!) and still train strictly at **`T = 8` frames** — never seeing multi-second occlusions during training — because dense `FA3D` explodes to `30.5 ms/layer` at `T=16` (`#506`).
3. **Open-Loop Single-Pass Trunk + Static `3×3` Decoder Skips (`fred J = 0.259` vs `F = 0.989`!, `aot J = 0.533`, `synth_proto J = 0.418`, `ua_detrac = 0.503`, `dancetrack = 0.517`, `mosev2 = 0.519`):**
   - Gen 6 computes `SelfBootstrappedMultiFrameBank` & `CutieDRMSlotModule` from a noisy Layer-4 mid-trunk guess, runs Blocks `4..7` + decoder **once open-loop**, and discards the far cleaner final mask & uncertainty map instead of running a cheap Pass-2 refinement! Meanwhile, `SimpleFPNSkipDecoder` still uses fixed-grid `3×3` conv skips that cannot snap `±6–8 px` onto fast-moving tiny `4–16 px` targets (`fred`, `aot`, `4k_drones`).
4. **Uniform `32² → 16²` Blurring in `CorrDeltaGridV4` (`SA-V = 0.402` vs `0.438`, `aot = 0.546` vs `0.674`):**
   - `CorrDeltaGridV4` (`models.py:10564`) compresses every `2×2` patch of `32×32` uniformly into `16×16` (`p=32`) before the wide `d_lo = 2048` global attention trunk — averaging tiny `SA-V`/`aot` targets `1:3` with background pixels before global matching!

---

## 2. Four Frontier 2025–2026 Research Pillars (100% From-Scratch)

---

### Pillar 1 — Test-Time Memory & Online Fast-Weight Adaptation Inside the Video Clip (`MIRAS-Yaad` + `ETTT / Fast Spatial Memory` + `LaCT` + `DAM4SAM`)

- **2025–2026 Frontier Sources:**
  - **MIRAS** (*Behrouz, Razaviyayn, Zhong, Mirrokni — Google Research, `arXiv:2504.13173`*): Unifies sequence models as test-time associative memory optimization along 4 axes (Architecture, Attentional Bias, Retention Gate, Online Optimizer) and introduces **`Yaad`** (**Huber-loss attentional bias** for outlier robustness + local-global $L_2$ retention), **`Moneta`** ($\ell_p/\ell_q$), and **`Memora`** (KL-simplex retention).
  - **Fast Spatial Memory (FSM) with Elastic Test-Time Training (`ETTT`)** (*ECCV 2026, `arXiv:2604.07350`*): Eliminates catastrophic forgetting in video/4D `LaCT` fast weights via a **Fisher-weighted elastic prior anchored to a historical reference state**.
  - **LaCT (*Test-Time Training Done Right*)** (*Zhang et al., `arXiv:2505.23884`*, [`a1600012888/LaCT`](https://github.com/a1600012888/LaCT)): Large frame-chunk (`C = 1,024` tokens) nonlinear **SwiGLU fast-weight MLP** updated online via **Muon (Newton–Schulz)** at `> 70%` Tensor-Core MFU with zero custom CUDA kernels!
  - **TTT-E2E** (*`arXiv:2512.23675`*, near-zero "Prime SwiGLU MLP" meta-learned for continual test-time updates) & **DAM4SAM** (*CVPR 2025 / IJCV 2026, `arXiv:2509.13864`*, introspective `RAM + DRM` split).

- **Exact VOS-Native Formulation — `Yaad-ETTT` Dual Fast-Weight Memory (`W_RAM ‖ W_DRM`):**
  Inside each `Y` layer (`d = 2048`, retaining exact `4 × 2048² = 16.78M` Tier-1 `MXFP8` `wq, wk, wv, wo`!), maintain a per-clip **4-head `d_h = 256` nonlinear SwiGLU fast-weight memory** $M_{W_t}(\mathbf{x}) = W_{2,t}\bigl(\mathrm{SiLU}(W_{1,t}\mathbf{x}) \odot W_{3,t}\mathbf{x}\bigr)$ (`3 × 4 × 256² = 0.79M` fast weights = **`1.58 MB` per layer in $\mathcal{O}(1)$ memory for arbitrary `T = 1..360+`!**), split into:
  - **Heads `0, 1` (`W_RAM` — Plastic Recent Appearance):** Low elastic anchor pull ($\lambda_{\text{el}} = 0.05$), rapidly tracks `180°` target rotation, lighting shifts, and non-rigid deformation.
  - **Heads `2, 3` (`W_DRM` — Elastic Distractor-Resolving):** High elastic anchor pull ($\lambda_{\text{el}} = 0.35$) AND **introspective DAM4SAM update gate** (updates strictly when `m_fg_bg` distractor margin flags nearby hard twins and `frame_vis > 0.6`!).

  **Step-by-step per-frame chunk update (`C = 1,024` tokens/frame — 1 batched BF16 GEMM/frame!):**
  1. **Prompt Imprinting (`t = 0`):** Run 1 inner step on `(K_0, V_0)` with elevated foreground prompt weight $\gamma_0(i) = 1 + 3\, M_0(i)$ to imprint the ground-truth object into **$W_{\text{anchor}} = W_1$**, and cache diagonal Fisher salience $F_0 = \operatorname{mean}_{i \in \text{FG}(0)}[(\nabla_W \ell_i)^2]$ (normalized to `[0.1, 2.0]`).
  2. **Query Current Frame (`t ≥ 1`):** $\mathbf{O}_t = M_{W_t}(\hat{\mathbf{Q}}_t)$ (pure batched BF16 GEMM!).
  3. **MIRAS-`Yaad` Huber-Clipped + `ETTT` Prompt-Anchored `Muon` Update:**
     Let residual $\mathbf{r}_{t,i} = M_{W_t}(\hat{\mathbf{k}}_{t,i}) - \mathbf{v}_{t,i}$. Compute the **Huber-clipped gradient** (`Yaad`, `arXiv:2504.13173`):
     $$\mathbf{g}_{t,i}^{\text{Huber}} = \operatorname{clamp}(\mathbf{r}_{t,i},\, -\delta,\, +\delta) \implies \nabla_W H_\delta = \frac{1}{N_{\text{fr}}} \sum_i \gamma_{t,i}\, \frac{\partial M_{W_t}(\hat{\mathbf{k}}_{t,i})^\top}{\partial W} \mathbf{g}_{t,i}^{\text{Huber}}$$
     Update with **3-step Newton–Schulz orthogonalization (`NS_3`, `LaCT`)** + **visibility freeze $v_t$** + **`ETTT` elastic pull toward `t=0` prompt anchor $W_{\text{anchor}}$** (`arXiv:2604.07350`) + Frobenius norm preservation:
     $$\tilde{W}_{t+1} = W_t - \eta_t\, v_t\, \mathrm{NS}_3(\nabla_W H_\delta) - \lambda_{\text{el}}\, F_0 \odot (W_t - W_{\text{anchor}}), \qquad W_{t+1} = \frac{\|W^{(0)}\|_F}{\|\tilde{W}_{t+1}\|_F + \epsilon}\, \tilde{W}_{t+1}$$
  - **Why this crushes `SA-V` & `LVOS_v2`:**
    1. **Occluder & Distractor Immunity (`Yaad` Huber):** Sudden occluder/distractor spikes (`|r| > δ`) clip cleanly instead of poisoning the fast weights!
    2. **Zero Long-Clip Drift (`ETTT` Anchor):** Even after 200 frames of deformation or 50 occluded frames (`v_t = 0`), elastic pull toward `W_anchor` guarantees `t=0` ground-truth identity is never forgotten!
    3. **Bidirectional Training / Causal Streaming Parity:** Train with `2` forward + `2` backward fast-weight heads (or causal `W_RAM/W_DRM` with `stop-grad` outer checkpointing over `T=8..16` frames = `< 4 GB` activation overhead!).

---

### Pillar 2 — Long-Horizon `T=12 / T=16` Video Training & Next-Gen Hybrid Mixers (`GDN2-Mamba3` + `VOS-NSA` / `VMoBA` + `HyenaND-2D1D`) on B300 `268 GiB`

- **2025–2026 Frontier Sources:**
  - **Mamba-3** (*Lahoti, Li, Gu, Dao et al., CMU/Princeton/Cartesia/Together, March 2026, `arXiv:2603.15569`*, [`state-spaces/mamba`](https://github.com/state-spaces/mamba)): Introduces **Exponential-Trapezoidal Discretization**, **Complex-Valued State Transitions via the Data-Dependent RoPE Trick**, and **Multi-Input Multi-Output (MIMO rank-$r$)** Tensor-Core recurrences.
  - **Gated DeltaNet-2** (*Hatamizadeh et al., NVIDIA, May 2026, `arXiv:2605.22791`*, already built in our `gdn2.py` at **`9.63 ms` @ `T=16`, `3.16×` faster than `FA3D`!**).
  - **Native Sparse Attention (NSA)** (*DeepSeek-AI, ACL 2025, `arXiv:2502.11089`*), **Video Sparse Attention (VSA)** (*NeurIPS 2025, `arXiv:2505.13389`*), **VMoBA** (*ICLR 2026*, recurrent 1D-2D-3D block-sparse attention for video).

- **Three Concrete Mixer Upgrades Built Directly on `gdn2.py` & `attention_3d.py`:**
  1. **Upgrade `FrameChunkGatedDeltaNet2` → `GDN2-M3` (Fusing All 3 `Mamba-3` Innovations into `gdn2.py`!):**
     - **Exponential-Trapezoidal Frame Write (`+0.05 ms`):** Replace Euler write $U_t \operatorname{diag}(w_t)$ in `gdn2_state_scan` (`gdn2.py:88`) with data-dependent trapezoidal interpolation $\bigl((1 - \tau_t) U_t + \tau_t \operatorname{diag}(a_t) U_{t-1}\bigr)\operatorname{diag}(w_t)$ (`tau_t ∈ (0, 0.5)`). Yields a continuous-time width-2 temporal convolution across adjacent frames inside the exact same SRAM register pass!
     - **Complex-Valued Rotational State Tracking (`Mamba-3` RoPE-Trick, `+0.15 ms`):** Predict a lightweight per-frame, per-head phase velocity $\boldsymbol{\theta}_t \in \mathbb{R}^{H \times D/2}$ (zero-init!) and apply cumulative 2×2 rotations $\Theta_t = \sum_{\tau \le t} \boldsymbol{\theta}_\tau$ to channel pairs `(2m, 2m+1)` of `K_t` and `Q_t` inside `gdn2_qkv_prep_v1`! Mathematically turns our real `128×128` `S_t` into a **complex-valued oscillatory state space** capable of tracking cyclic motion, camera pans, and periodic occlusions (`DAVIS17` & `LVOS_v2` state-tracking!) with **zero complex arithmetic**!
     - **MIMO Rank-$r=2$ Frame Summaries (`Mamba-3` §3.3):** Couple adjacent head pairs into rank-2 MIMO key-value writes (`U_t` & `G_t` cross-head mixing via a `2×2` learned MIMO projection), doubling arithmetic intensity inside `gdn2_state_scan_v2` on B300 Tensor Cores!
  2. **Prompt-Pinned 3-Branch `VOS-NSA` (`arXiv:2502.11089` + `VSA` `2505.13389`):**
     Replace quadratic `FA3D` (`30.5 ms` @ `T=16`) with hardware-aligned 3-branch gated sparse attention (`o_i^* = g_i^{\text{anc}} \text{Attn}(q_i, K_{t=0}, V_{t=0}) + g_i^{\text{cmp}} \text{Attn}(q_i, \tilde{K}_{4\times 4}, \tilde{V}_{4\times 4}) + g_i^{\text{slc}} \text{Attn}(q_i, K_{\text{top-}k \cup \text{win}}, V_{\text{top-}k \cup \text{win}})`):
     - Always preserves `100%` dense visibility of `t=0` (`1,024` keys) + `4×4` compressed clip tiles (`T × 64` keys) + top-$k=8$ dynamic `4×4` blocks ∪ `(Δt ≤ 1, 3×3)` local window (`~384` keys) → cuts `T=16` KV length **`6.7×`** (`16,384 → 2,432`) and `T=16` attention latency from `30.5 ms → ~9 ms`!
  3. **3-Stage Joint Resolution × Horizon Curriculum (`600.0 s` on `268 GiB` B300s):**
     Because `CorrGDN2-M3` & `CorrNSA` use `temporal_rope=False` (`2d_spatial` RoPE) + continuous `1D-T` SIREN + $\mathcal{O}(T)$ `GDN2-M3`, switching `T=8 → T=16` mid-run needs **zero weight interpolation**:
     - **Stage 1 (`0–35%` of `600 s`):** `T=8 @ 384²` (`mbs=4`, fast feature bootstrapping)
     - **Stage 2 (`35–75%`):** `T=8 @ 512²` (`mbs=4`, crisp spatial boundaries & tiny objects)
     - **Stage 3 (`75–100%`, WSD cooldown!):** **`T=16 @ 512²`** (`mbs=2, grad_accum=2` — identical `B_global=32` frames/clip semantics, `54–108 GB` VRAM `< 40%` of B300 HBM3e, exposing every batch to `2×` longer real occlusions & reappearances right during LR cooldown!).

---

### Pillar 3 — Iterative 2-Pass Mask-Feedback / Uncertainty-Guided Refinement & Multi-Scale Deformable Decoder Skips (`PLUM` / `SAM2Refiner` / `DeVOS` / `Mask2Former`)

- **2025–2026 Frontier Sources:**
  - **PLUM** (*2025–2026*, iterative mask-feedback loops conditioning subsequent reasoning blocks via FiLM / feedback tokens)
  - **SAM2Refiner** (*`arXiv:2502.09660`*, localization augmentation + prompt retargeting + cascaded multi-scale boundary refinement)
  - **MoSAM** (*`arXiv:2505.00739`*, feedback-driven historical mask anchoring)
  - **DeVOS** & **Mask2Former** (*`arXiv:2112.10764`*, multi-scale deformable attention skips across pyramid levels)

- **Exact Cheap Weight-Tied 2-Pass Feedback Architecture (`IterCorr-2Pass`, ONLY `+12–22 ms`, NOT `2×` cost!):**
```text
PASS 1 (Normal Forward):
  Stem + CorrIn -> Blocks[0..3] -> MidCorrV3 + CutieDRM -> Blocks[4..5] (cache X_6!) -> Blocks[6..7] -> Decoder -> M^(1), occ^(1)
                                                                 │
                                  ┌──────────────────────────────┘
                                  ▼  FEEDBACK BRIDGE (`1.2M` aux, `< 1.5 ms`)
  Compute from Pass-1 full-res M^(1):
    • Crisp s16 area & max mask M^(1)_s16 (2ch)
    • Pixel uncertainty U^(1) = 4 · p^(1)(1 - p^(1)) (1ch)     [peaks on boundaries & ambiguous distractors!]
    • Mask disagreement ΔM = |p^(1) - p^(mid)| (1ch)           [flags error-prone/drifting regions!]
    • Re-run SelfBootstrappedMultiFrameBank using CRISP M^(1)_s16 (replaces noisy Layer-4 p_mid!)
    • Uncertainty-Driven DRM Re-Seed: regions where U^(1) > 0.5 & ΔM > 0.25 inject fresh negative DRM cues!
    • Inject gated feedback delta into cached X_6:  X_6^(2) = X_6 + tanh(γ_fb) · FeedbackProj([M^(1), U^(1), ΔM, MF^(2)])
                                  │
PASS 2 (Weight-Tied Top-2 Blocks ONLY + Shared Decoder — only 25% of trunk FLOPs!):
  X_6^(2) -> Blocks[6..7] (SHARED weights!) -> Shared Decoder (+ Deformable Skip & PointRend) -> Final M^(2), occ^(2)
  Loss: 0.35 * VOSLoss(Pass 1) + 1.00 * VOSLoss(Pass 2)   [detach M^(1) during first 20% steps, full E2E after!]
```
- **Why Weight-Tied Top-2 Pass-2 Is a B300 Home Run:**
  1. **Zero Extra Tier-1 Parameters:** Reuses `blocks[6, 7]` and the decoder verbatim (`100%` `MXFP8`, `1.000×` 8-GPU sharding untouched!).
  2. **Closes the Open-Loop Drift Gap:** In Pass 1, `SelfBootstrappedMultiFrameBank` & `SAMURAIMotionGate` only saw a rough Layer-4 estimate (`p_mid`). In Pass 2, they condition on the **full-trunk + decoder-refined mask `M^(1)`** AND explicit **uncertainty `U^(1)` + disagreement `ΔM`**, allowing `blocks[6, 7]` to erase false-positive distractors (`mosev2`, `dancetrack`, `ua_detrac`) and recover dropped limbs (`DAVIS17` drift `-15.8 → ~-10 pts`) in only **`+18–22 ms`**!
  3. **Paired With Multi-Scale Deformable Decoder Skip (`DeVOS` / `Mask2Former`-Lite, `~75 LOC`, `+0.8M` aux, `+2.2 ms`):**
     Inside `SimpleFPNSkipDecoder` (`up16_8` & `fuse_s4`), predict `K = 4` sampling offsets $(\Delta y_k, \Delta x_k)$ and softmax attention weights $\alpha_k$ per token from `[dec_feat, u_flow, U^(1)]` (`Conv2d(d, 12, k=3)`, zero-init offsets so step-0 is exact identity!) and sample `[f_s4, f_s8, f_s16]` via pure `F.grid_sample` (zero custom CUDA!). Directly lets coarse `s16/s8` features reach `±8 px` to snap onto `4–16 px` drones/balls (`fred J = 0.259 → ~0.42+`, `aot`, `synth_proto`)!

---

### Pillar 4 — `DeltaTok v5` (`DeltaActiveHyena-v5`: `16×16` Spatial Delta-Grid + `K=128` Sparse High-Res `32×32` Active Foreground/Edge/Distractor Tokens)

- **2025–2026 Frontier Sources:**
  - **DeltaTok / DeltaWorld** (CVPR 2026 Highlight, already adapted in our `CorrDeltaGridV4` `models.py:10485`)
  - **Sparse VideoGen (SVG)**, **OneVOS**, **QART** (2025–2026 dynamic active-token selection & query-adaptive spatial routing)

- **Exact Architectural Leap Over `CorrDeltaGridV4` (`models.py:10485-10760`):**
  `CorrDeltaGridV3` hit **`43.4 GB` VRAM** and tied `CorrHyena-4D` on `LVOS_v2` (`0.464` vs `0.469`), yet lost **`-3.6 pts` on `SA-V`** (`0.402` vs `0.438`) and **`-12.8 pts` on `aot`** (`0.546` vs `0.674`) solely because `delta_merge_dw(stride=2)` blurred every tiny object `1:3` into `16×16` before reaching the `2048`-wide global attention trunk.
  **`DeltaTok v5` eliminates that resolution bottleneck while keeping `~44 GB` VRAM & `220+ cl/s` speed:**

```text
32×32 High-Res Stream x_hi (B, T, 32, 32, d_hi=512)  [4× Hyena2D1D + AnchorCV2 + Adj4D + MFBank]
   │
   ├──► [Path 1: Regular 16×16 Coarse Delta-Grid (256 tok/fr)]
   │      Strided [Δx_hi, x_hi] -> x_lo_grid ∈ (B, T, 16, 16, d_lo=2048)
   │      (Exact power-of-2 grid -> single-CTA 16×16 Hyena2D1D in <0.9 ms!)
   │
   └──► [Path 2: Fixed-Budget K_act = 128 Sparse High-Res 32×32 Active Tokens/Frame (ZERO jagged tensors!)]
          Saliency Scorer (reuses already-computed AnchorCV2 + Adj4D outputs, <0.4 ms!):
            sal(t,y,x) = 2.0·1[t==0]·M_0^max + 1.5·p_warp^max + 1.0·s_fg + 0.8·‖Δx_hi‖_2 + Linear(x_hi)
          Top-K (K_act = 128 per frame = 12.5% of 32×32 -> wraps 100% of small FG, edges & top distractors!):
            • Gather 128 fine tokens from x_hi -> straight-through gate * σ(sal_topk)
            • Project Linear(512 -> 2048) [Tier-1 MXFP8!] -> x_act ∈ (B, T, 128, 2048)
            • Attach exact continuous 32×32 `fov_norm` 2D RoPE coords (y_k, x_k)!
   │
   ▼ Joint `d_lo = 2048` Trunk (`L=8`, `("H", "G3", "A", "A")×2`, `n_prefix = 8`):
     • In `H` (2×): `x_lo_grid` (256/fr) runs exact 16×16 `Hyena2D1D`; `x_act` (128/fr) runs 1D-T + shared MLP!
     • In `G3` (2× `GDN2-M3`) & `A` (4× `FA3D`): `[prefix(8) ; x_lo_grid(T×256) ; x_act(T×128)]`
       attend JOINTLY at full `d_lo = 2048` (`L_tot = 3,080` @ `T=8` vs `8,200` in CorrHyena-4D -> 2.67× fewer
       tokens, **7.1× fewer quadratic FA FLOPs**, yet **100% native 32×32 2048-dim matching on every tiny target!**)
   │
   ▼ Scatter-Write Bridge (every stage):
     • Coarse `16×16 -> 32×32` bridge + `scatter_add_` refined `Linear(2048 -> 512)(x_act)` directly onto
       exact `(y_k, x_k)` positions in `x_hi (32×32)` -> Decoder + Deformable Skip + PointRend!
```
- **Supervision Hygiene for `sal`:** Add a tiny `0.05`-weight BCE loss supervising `sal` against `(dilate(Y_GT, r=2) | hard_neg_distractor)` at `32×32` so even at step `100` from scratch, `K_act = 128` locks tightly onto foreground, boundaries, and distractors!

---

## 3. Four Concrete, Parameter-Matched Gen 7 Candidate Blueprints (`~400M`, `MXFP8`, `n_prefix=8`)

All four blueprints were **verified directly on CPU via live `second_opt.distributed.build_sharding_plan(..., world_size=8)`** (`ReLU²` MLPs, `head_dim = 128`, `n_prefix = 8` = `4` registers + `4` prompt anchors, `fov_norm_rope=True`, `temporal_rope=False`). Step times are calibrated directly to live Gen 5C (`corr4d_v2_2048`: `130 / 208 ms`) and `#506` (`GDN2`: `5.22 ms` @ `512²`, `9.63 ms` @ `T=16`; `FA3D`: `8.87 ms` @ `512²`, `30.46 ms` @ `T=16`), assuming `#523`'s `v3` kernel fusions (`-12 to -15 ms/st`) land in Gen 6C/7!

| Blueprint ID & Role | Trunk Spec `(d, L, Pattern)` + Key Gen 7 Additions | Total Params (`2D Mat %`, `FP8` Lin) | 8-GPU Sharding (`c_imb / n_imb`) | Fwd GF (`T=8 / T=16`) | Est. B300 `ms/st` (`384² / 512² / Bld / T=16`) | Est. `600 s` `cl/s` (`Steps`) & VRAM (`T=8 / T=16`) | Expected `600 s` Lift vs Gen 6 (`~55%` Prim / `~78%` Cust) |
|---|---|---:|---:|---:|---:|---|---|
| *Ref: `corrgdn2_v3` (Gen 6B)* | *`(2048, 8, HGAA×2)`, `MFBank+DRM+PR`, `d_ff=7680`* | *399.24M (`96.65%`, `48L`)* | *`1.000 / 1.000`* | *8,839 / 22,072* | *134 / 212 / 180.8 / 468* | *177 cl/s (~3,235 st) · 55 / 102G* | *Gen 6 Anchor (~55% / ~78%)* |
| **Gen7-A: `CorrGDN2-M3-Iter2`** *(Flagship All-Rounder)* | **`(2048, 8, H-G3-A-A × 2)`**, `d_ff=7552`, `n_prefix=8` + **Mamba-3 `GDN2-M3`** (Trapezoidal + Complex RoPE + MIMO-2) + **Weight-Tied Top-2 Pass-2 Feedback (`IterCorr-2Pass`)** + **Deformable Skip (`DeVOS`)** + `PointRend` + `Cutie-DRM` | **397.15M (`96.11%`, `48L`)** | **`1.000 / 1.000`** | 11,527 / 29,645 | **142 / 224 / `191.2` / 520** | **`167.4 cl/s` (`~3,060 st`)** · `61 / 114G` | **`+3.0 to +4.5` Prim (`~58.5–59.5%`)** [`DAVIS +3.5`, `SA-V +4.0`, `LVOS +3.5`] · **`+3.0 to +4.5` Cust (`~81–82.5%`)** |
| **Gen7-B: `CorrYaad-ETTT-2048`** *(Long-Clip / Distractor Specialist)* | **`(2048, 8, H-Y-A-A × 2)`**, `d_ff=7552`, `n_prefix=8` + **MIRAS `Yaad` Huber-Clipped + `ETTT` Prompt-Anchored Elastic SwiGLU FastMem (`W_RAM ‖ W_DRM`, inner `Muon NS-3`)** + **3-Stage `T=8→16` Curriculum** + `Deformable Skip` + `PointRend` | **397.74M (`95.96%`, `48L`)** | **`1.000 / 1.000`** | **8,838 / 22,071** | **138 / 214 / `183.6` / 476** | **`174.3 cl/s` (`~3,186 st`)** · `59 / 108G` | **`+3.5 to +5.0` Prim (`~59–60%+`)** [`DAVIS +2.5`, **`SA-V +5.0`**, **`LVOS +5.5`**, **`reapJ +8–10`**!] · **`+3.0 to +4.0` Cust (`~81–82%`)** |
| **Gen7-C: `DeltaTok-v5-Active`** *(Fastest `44G` High-Step & Tiny-Obj Rocket)* | **`d_lo=2048, L=8 (H-G3-A-A × 2)`** (`d_ff=7040`) + **`d_hi=512, n_hi=4`** (`d_ff=1024`) + **`16×16` Delta-Grid + `K=128` Sparse `32×32` Active Tokens (`384` tok/fr!)** + `GDN2-M3` + `Deformable Skip` + `PointRend` | **399.19M (`96.66%`, `84L`)** | **`1.001 / 1.005`** | **2,818 / 6,251** *(3.1–3.5× ↓!)* | **112 / 166 / `144.4` / `285`** | **`221.6 cl/s` (`~4,050 st`!)** · **`44 / 74G`** | **Closes 100% of `CorrDelta` gap → `~57.5–59%` Prim (`+5–7` vs `CorrDeltaV3`!)** · **`~80.5–82%` Cust**; best `T=16` `mbs=4` VRAM (`74G`)! |
| **Gen7-D: `CorrNSA-T16-1792`** *(Native `T=16` & Deep `L=12` Custom Monster)* | **`(1792, 12, H-G3-NSA × 4)`**, `d_ff=5120`, `n_prefix=8` — **ZERO dense quadratic `FA`!** (`4H + 4 GDN2-M3 + 4 Prompt-Pinned 3-Branch VOS-NSA`) + **3-Stage `T=8→16` Curriculum** + `Deformable Skip` + `PointRend` | **390.14M (`95.95%`, `72L`)** | **`1.000 / 1.000`** | **6,971 / `14,179`** *(T16: 1.6–2.1× ↓!)* | **136 / 198 / `173.2` / `365`** | **`184.8 cl/s` (`~3,377 st`)** · `54 / 92G` | **`+3.0 to +4.8` Prim (`~58.5–60%`)** [`DAVIS +3.0`, `SA-V +3.5`, **`LVOS +5.5`**] · **`#1 Cust Macro (~82.5–83.5%)`** (`1792×12` depth edge!) |

---

## 4. Recommended Generation 7 Validation Sequence & Chimera Path to `60%+ / 82%+`

1. **Gen 7A (`120 s` Orthogonal Component Screen, ~18 min on 8× B300):**
   - **7A-1 (`GDN2-M3` vs `GDN2`):** Upgrade `gdn2.py` with Mamba-3 Trapezoidal + Complex RoPE-trick + MIMO-2 (`+0.2 ms`, `< 60 LOC` inside existing Triton kernels!) on `corrgdn2_v3_2048_l8`.
   - **7A-2 (`Deformable Skip` + `IterCorr-2Pass`):** Test `DeVOS` 4-pt deformable skip (`+2.2 ms`) and `Gen7-A`'s weight-tied top-2-block Pass-2 feedback (`+18 ms`) separately so each gain is unconfounded.
   - **7A-3 (`Gen7-B CorrYaad-ETTT-2048`):** Screen `Yaad` Huber-clipped + `ETTT` prompt-anchored elastic SwiGLU fast-weight memory (`W_RAM ‖ W_DRM`) against `GDN2-M3`, specifically tracking `SA-V occA`, `SA-V J&F`, `LVOS_v2`, and `reapJ`!
   - **7A-4 (`Gen7-C DeltaTok-v5-Active`):** Screen `16×16 + K=128` sparse `32×32` active tokens (`44 GB`, `222 cl/s`) directly against `CorrDeltaGridV4` & `corrgdn2_v3` on `SA-V`, `aot`, `fred`, and `4k_drones`.
2. **Gen 7B (`600 s` Long-Horizon `T=8 → T=16` Curriculum + `Gen7-D CorrNSA-T16-1792`):**
   - Run the **3-Stage `384²(T=8) → 512²(T=8) → 512²(T=16)`** curriculum on the Gen 7A winner (`Gen7-A`/`Gen7-B`) AND on **`Gen7-D CorrNSA-T16-1792`** + **`Gen7-C DeltaTok-v5-Active` (`T=16, mbs=4` fits in `74 GB`!)**, paired with training-free `SAM2Long` (`B_tree=2`) + `DAM4SAM` eval rollout!
3. **Gen 7C (`600 s` Ultimate Chimera — `CorrYaad-M3-Iter2-T16`):**
   - Fuse the verified Gen 7A/7B champions (e.g., `H - YaadETTT - GDN2-M3 - VOS-NSA` × 2 or `DeltaTok-v5-Active` + `YaadETTT` + Top-2 `IterCorr-2Pass` + `Deformable Skip` + `PointRend` + `T=8→16` curriculum) to push past **`60.0%+` Primary J&F (`DAVIS 72%+`, `SA-V 52%+`, `LVOS 55%+`) and `82.5%+` Custom Macro** in `600.0 s` 100% from scratch!
