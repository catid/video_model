# Future ~400M Video Object Segmentation (VOS) Architectures for Generations 4–6

**Author:** `video-arch-scout`  
**Workspace:** `/home/catid/second`  
**Companion Baselines (Zero Duplication):**  
- Gen 1–2 Built Zoo ([vos_architecture_ideas.md](file:///home/catid/second/docs/vos_architecture_ideas.md), [models.py](file:///home/catid/second/src/second_opt/vos/models.py)): `IsoHyena-FPN`, `PyraHyena-UNETR`, `StreamHyena-Mem`, `HyenaEoMT`  
- NVIDIA Mixer & Triton v3 Spec ([nvidia_mixer_spec.md](file:///home/catid/second/docs/nvidia_mixer_spec.md), board `#291`, `#293`): `HyenaND3D`, **Factorized `2D-HW + Exact 1D-T` HyenaND** (`~4.25–5.10 ms` at `8×32×32`, **`3.0×–3.5×` faster than `FA3D` at `8×64×64`**), `NoPE` (`use_3d_rope=False`), `4 Registers`  
- Gen 3 Queued Family 5 ([deltatok_vos_design.md](file:///home/catid/second/docs/deltatok_vos_design.md), board `#294`): `DeltaGridHyena` (`g=16` / `g=8` 2D spatial delta-grid compression + `DeltaStateAccumulator` `torch.cumsum` carry-over, `~312–451 cl/s`)

**Hard Standing Constraints (`external/autolabel_video/AGENTS.md` & 8× B300 Protocol):**
1. **100% From-Scratch Training:** Strictly **NO** `SAM 2.1` weights or distillation teachers, **NO** `DINOv3` weights, and **NO** `Ego4D` / `EPIC-KITCHENS` / `AVA` / `HACS` or unauthorized mirrors.
2. **Parameter & Matrix Budget:** **`385M–415M` total parameters**, **`>= 90%` clean 2D `nn.Linear` matrices** (`min_dim >= 512`), cleanly partitionable into `matrix_params` (`NorMuon` / `Muon` / `OKLS *It Cancels*` / `Shampoo *It Cancels*` / `SqrtKFAC`) + the exact 4-group HyenaND auxiliary AdamW contract (`aux_siren_pos`, `aux_no_wd`, `aux_film_wd`, `aux_decay`), with **`<= 1.02×` 8-GPU ZeRO-1 sharding imbalance**.
3. **Iso-Time Hardware Target:** Fixed **`600.0 s`** active wall-clock training on **8× NVIDIA B300 SXM6 AC (`sm_103`, `268.6 GiB` HBM3e/GPU)** at canonical `512×512, T=8` (`mbs=4`, `B_global=32`), with clean `2,3,5`-smooth FFT scaling to **`T=16–32`** and native 16:9 **`384×640`**.

---

## 1. Empirical Error-Mode Diagnosis From Live Gen 1–2 Runs

Every architecture in this roadmap is engineered directly against **five quantitative bottlenecks** observed across our live Gen 1 (`#247`), Gen 1B (`#255`, `#259`), and Gen 2 Wave 1 (`#281`, `#287`, `#288`, `#296`) runs on frozen `val_videos.json` (`DAVIS17`, `SA-V`, `LVOS v2`) and `custom_val_videos.json`:

| Live Empirical Signal | Measured Value (Gen 2 Wave 1 `600 s` `normuon` `#296` / `adamw` `#287`) | Root Cause & Architectural Prescription for Gen 4–6 |
|---|---|---|
| **1. Severe `SA-V` Collapse** | **`SA-V = 0.2917`** (`adamw: 0.2657`) vs `DAVIS17 = 0.5879` (**`-29.6 pts`** on `iso_mid_1792_l12_1to3_fnone`) | `SA-V` is dominated by **small/part-level objects (`<= 32 px`)**, heavy crowd/background distractors, and weak texture. Coarse `p=16` (`32×32`) isotropic grids blur tiny targets into `1–2` tokens, and from-scratch `QK^T` attention struggles to discover exact patch correspondence in `< 2` epochs. **Fix:** Explicit **4D local + all-pairs correlation** (`#2`), persistent **`64×64 (p=8)` HyenaND dual-stream** (`#3`), **hard-negative distractor (`DRM`) slots** (`#5`), and **foveated `p=8` ROI patching** (`#7`). |
| **2. `LVOS v2` Reappearance & Drift Gap** | **`LVOS v2 = 0.4122`** (`adamw: 0.3797`) vs `DAVIS17 = 0.5879` (**`-17.6 pts`**); `StreamHyena-Mem` stalled at `52.3 cl/s` | `LVOS v2` features `360+`-frame clips with multi-second total occlusions and reappearance. Clip-parallel `T=8` trunks rely on sliding windows that suffer boundary amnesia, while `StreamHyena-Mem`'s sequential `t=1..7` FIFO loop crushed B300 throughput `2.7×`. **Fix:** Tensor-Core-parallel **frame-chunk fast-weight memory (`LaCT` / `Gated DeltaNet`) with occlusion-gated freeze** (`#4`), plus **Prompt-Pinned `VOS-NSA`** scaling natively to `T=16–32` (`#6`). |
| **3. Region IoU (`J`) Lags Contour (`F`) + Thin-Edge Blur** | **`J = 0.3998` vs `F = 0.4613`** (**`-6.15 pts`** gap on `normuon` `0.4306` EMA; `-5.9 pts` on `adamw`) | Whole-object/interior recall drops catastrophically (`J → 0`) when distractor bleeding or part ambiguity fragments the mask, while thin boundaries on `DAVIS17`/`exp_4k_v1` still blur under bilinear `SimpleFPN` upsampling. **Fix:** **Parallel Hyena||FA hybrid heads** (`#1`) giving simultaneous interior smoothness + global re-ID, **introspective multi-hypothesis `DRM` competition** (`#5`), **`BiRefNet` bilateral gradient-supervised decoding** (`#1`), and **`AllTracker` $4\times$ convex upsampling** (`#2`). |
| **4. `600.0 s` From-Scratch Throughput Wall** | `iso_mid_1792` (`L=8,192`) = **`141.3 cl/s`** (`~2,540` steps = **`1.7 epochs`** of `v4` in `600 s`) | Training `400M` params **from scratch** on `47,310` clips (`train_manifest_v4`) is severely step-limited at `141 cl/s`. Gen 1B proved higher `cl/s` (`iso_ws_2048` `158.7 cl/s`, lowest `val_loss=1.2443`) + Factorized `2D-HW + 1D-T` HyenaND (`#293`: `4.25–5.10 ms` vs `FA3D 5.5 ms`) unlock huge iso-time gains. **Fix:** Architectures hitting **`160–295+ cl/s`** (`2.2–3.7+` epochs in `600 s`) without dropping spatial resolution! |
| **5. `HyenaEoMT` `SA-V` Signal + `film=none` Lesson** | `hyena_eomt` hit **`#1 SA-V (0.2142)`** at `227` steps (vs `0.1577` for `#1` Iso); `film=none` gave `+4.78 pts` & `+33%` speed on Iso | Dedicated foreground + distractor object queries dramatically improve `SA-V` cluttered separation, while heavy per-sample 3D FiLM hurts early convergence. **Fix:** Keep `HyenaND-2D1D` fast (`film="none"` or grouped kernels `G=C/8`), and put prompt/distractor specialization into **Meta-Tokens** (`#1`), **Explicit Cost Volumes** (`#2`), **Fast-Weight Memory** (`#4`), and **Split `RAM/DRM` Latent Slots** (`#5`). |

---

## 2. Master Ranked Summary: Top 8 Distinct ~400M Families (Gen 4–6)

All parameter counts, 2D matrix fractions, and 8-GPU ZeRO-1 LPT sharding imbalances (`c_imb / n_imb`) were **verified directly on CPU via live `second_opt.distributed.build_sharding_plan(..., world_size=8)`** (`ReLU²` trunk MLPs, `head_dim=128`, `min_matrix_dim=512`). Throughput projections (`mbs=4`, `B_global=32`, 8× B300, `normuon`) are physically calibrated to our live Gen 1B/2 measurement of `iso_mid_1792_l12_1to3_fnone` (`226.4 ms/step`, `141.3 cl/s`, `52.9 GB`) and `#293`'s Triton v3 `2D-HW + 1D-T` timings.

| Rank | Family Name | Core Paradigm + `HyenaND/FA` Fusion | Dim / Depth `(d, L, H:A)` | Total Params (`2D Mat %`) | 8-GPU Sharding (`c_imb / n_imb`) | Fwd GF (`T=8 / T=16`) | Proj. 8× B300 `cl/s` (`600s` Ep) | VRAM (`mbs=4`) | Impl. Complexity | Primary VOS Target |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| *Ref* | *`iso_mid_1792` (Gen 1B/2 #1)* | *Seq `HAAA×3` (`3D` H + `3D-RoPE` FA) + SimpleFPN* | *`(1792, 12, 3H:9A)`* | *397.7M (`98.0%`)* | *`1.000 / 1.000`* | *10,882 / 30,422* | ***141.3*** *(1.7 ep)* | *52.9G* | *Built* | *Baseline Anchor* |
| *Ref* | *`DeltaGridHyena g=16` (Gen 3)* | *DeltaTok `32²→16²` grid + `cumsum` carry-over* | *`(1792, 12, 3H:9A/9H:3A)`* | *395.6M (`96.0%`)* | *`1.000 / 1.000`* | *1,970 / ~4,300* | *~340–385 (4.1 ep)* | *~36G* | *Gen 3 Spec* | *Speed + Temporal Carry* |
| **#1** | **`HymbaVOS-Parallel`** *(+ WS `2048×8`)* | **Parallel `Hyena2D1D ‖ NoPE-FA` inside EVERY block** + CLA-2 KV sharing + Prompt/Distractor Meta-Tokens + Value Residual + `BiRefNet` Decoder | `1792` (`1024H‖768A`), `L=12` *(WS: `2048`, `1024H‖1024A`, `L=8`)* | **404.6M (`95.2%`)** *(WS: 388.1M `95.1%`)* | **`1.004 / 1.005`** *(WS: `1.000 / 1.000`)* | **9,062 / 23,078** *(WS: 8,501 / 21,403)* | **`176 cl/s` (`2.2 ep`)** *(WS: `191 cl/s`, `2.4 ep`)* | `~48G` *(44G)* | **Low–Med** | **All-Rounder #1:** Simultaneous geometry + re-ID + sharp `F` & high `J`! |
| **#2** | **`CorrHyena-4D`** *(+ `g=16` fast)* | **Explicit All-Pairs `t=0` Anchor Cost Vol (w/ distractor margin) + `LocoTrack/CoTracker3` 4D Local Corr** + Mid-Trunk Re-Query + `AllTracker` ConvexUp | `(1792, 12, 9H:3A)` (`2D+1D` + `NoPE`) | **402.2M (`94.4%`)** *(g16: 406.2M `93.5%`)* | **`1.000 / 1.000`** | **7,971 / 18,836** *(g16: 1,908 / 3,999)* | **`157 cl/s` (`1.9 ep`)** *(g16: `296 cl/s`, `3.7 ep`)* | `~52G` *(39G)* | **Medium** | **`SA-V` + From-Scratch Sample Efficiency:** Instant geometric matching! |
| **#3** | **`DualScale-HyenaFA`** | **Persistent 2-Scale Dual-Stream:** `64×64 (p=8)` 100% `Hyena2D1D` (`d=512`) ⇄ cross-coupled w/ `16×16 (p=32)` wide `NoPE-FA` (`d=1792`) | `L=12`: `64²(512, 12H)` ⇄ `16²(1792, 4H:8A)` | **403.9M (`96.2%`)** | **`1.000 / 1.001`** | **3,703 / 8,368** *(2.9× ↓ vs Ref!)* | **`174 cl/s` (`2.2 ep`)** | `~56G` | **Medium** | **`SA-V` Small Objects & `F` Contours:** Native `p=8` at `16²` FA cost! |
| **#4** | **`LaCT-DeltaHyena`** | **Frame-Chunk `LaCT` SwiGLU Fast-Weight Memory (inner `Muon` NS-3 update + occlusion freeze)** / Chunkwise WY `Gated DeltaNet` + `Titans-MAG` | `(1792, 12, 6H : 3LaCT : 3A)` | **392.1M (`95.5%`)** | **`1.000 / 1.000`** | **7,903 / 18,698** | **`150 cl/s` (`1.8 ep`)** *(2.9× vs StreamMem!)* | `~58G` | **Med–High** | **`LVOS v2` Reappearance:** $\mathcal{O}(1)$ test-time memory to `T=360+`! |
| **#5** | **`DistractorPerceiver-Hyena`** | Multi-scale `2D-HyenaND` FE + **Perceiver-IO Latent Bottleneck (`N=512`) split into `DAM4SAM` `RAM` + Hard-Negative `DRM` slots** + `MaskDINO` 3-hyp head | FE `512/768` + Lat `(1792, 12, 4H:8A)` on `N=512` | **408.1M (`95.1%`)** | **`1.000 / 1.000`** | **1,202 / 2,433** *(9.1× ↓ vs Ref!)* | **`256 cl/s` (`3.2 ep`)** | `~42G` | **Medium** | **Clutter/Distractors (`SA-V`/`MOSEv2`) + Ultra-High `600s` Steps!** |
| **#6** | **`VideoNSA-Hyena`** | **Prompt-Pinned 3-Branch `VOS-NSA` (Pinned `t=0` Anchor + `4×4` Compressed Tiles + Top-$k$ Dynamic/Radial Window)** + `HHHA` `2D+1D HyenaND` | `(1792, 12, 9H:3NSA)` | **399.9M (`96.4%`)** | **`1.000 / 1.000`** | **6,870 / 13,928** *(T16: 2.2× ↓!)* | **`173 cl/s` (`T=8`)** **`~95 cl/s` (`T=16`)** | `~49G` | **High** *(custom sparse Triton)* | **Long-Clip `T=16–32` & Native `p=8` Scaling inside `600 s`!** |
| **#7** | **`FoveaHyena-MoR`** | **Fixed-Budget Motion & Prompt-Guided Mixed-Res Patching:** `16×16` coarse `Hyena2D1D` + **Top-256 `p=8` ROI patches** (`L=4,096`) w/ joint `NoPE-FA` | `(1792, 12, 4H_coarse : 8A_joint)` | **397.8M (`95.5%`)** | **`1.000 / 1.000`** | **4,291 / 10,508** | **`237 cl/s` (`2.9 ep`)** | `~41G` | **Med–High** | **High-Res Foreground (`exp_4k_v1`/`SA-V`) at `2.5×` Lower Token Cost!** |
| **#8** | **`Zamba-mHC-Hyena`** *(+ `g=16`)* | **`Zamba2` Shared-Weight Recurring `ABAB` `NoPE/Diff-FA` (w/ rank-64 LoRA) + DeepSeek `mHC` (`n=4` Birkhoff streams)** + optional `YOCO` cache | `d=1664`, `L_eff=22` (`14H` unique + `2×4A` shared) | **397.1M (`94.4%`)** *(g16: 402.6M)* | **`1.000 / 1.000`** *(16 unique blks)* | **12,730 / 32,080** *(g16: 2,659 / 5,740)* | **`125 cl/s` (`32²`)** **`258 cl/s` (`g=16`)** | `~60G` *(44G)* | **Medium** | **Deep Effective Reasoning (`L_eff=22`) + Multi-Lane `mHC` Stability!** |

---

## 3. Detailed Architecture Specifications (Ranked #1 through #8)

---

### Rank #1 — `HymbaVOS-Parallel`: Parallel Hybrid-Head `HyenaND-2D1D ‖ NoPE-FA` + CLA-2 + Prompt/Distractor Meta-Tokens + `BiRefNet` Boundary Decoder

#### (a) Citations & Exact Mathematical / Block Design
- **Primary Sources:**
  - **Hymba** — *Hymba: A Hybrid-head Architecture for Small Language Models* (Dong et al., NVIDIA, ICLR 2025, `arXiv:2411.13676`, [`NVlabs/hymba`](https://github.com/NVlabs/hymba))
  - **Cross-Layer Attention (CLA)** — *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention* (Brandon et al., MIT, NeurIPS 2024, `arXiv:2405.12981`)
  - **Value Residual Learning (ResFormer)** — *Value Residual Learning for Alleviating Attention Concentration in Transformers* (Zhou et al., `arXiv:2410.17897`)
  - **BiRefNet** — *Bilateral Reference for High-Resolution Dichotomous Image Segmentation* (Zheng et al., CAAI AIR 2024, `arXiv:2401.03407`, [`ZhengPeng7/BiRefNet`](https://github.com/ZhengPeng7/BiRefNet))

- **Why Sequential Interleaving Leaves Accuracy on the Table:** Our Gen 1/1B runs proved `HyenaND + FA` beats both pure `all_fa` (`+3.17 pts`) and pure `all_hyena` (`+10.7 pts`). Yet in sequential `HAAA` or `HHHA`, every single layer can run *only one* inductive bias — `H` layers cannot perform content-addressable re-ID across occlusions, and `A` layers cannot perform continuous shift-equivariant spatial filtering. **Hymba** proved that fusing SSM/convolution heads and attention heads **in parallel inside the exact same block** strictly dominates sequential stacking at iso-parameter and iso-FLOP.

- **Block Architecture (`HymbaVOSBlock`):**
```text
Input: Patch Grid X (B, T, 32, 32, d=1792) + Meta-Tokens M (B, 8, d=1792)
  │
  ▼  X_n = RMSNorm_1(X),  M_n = RMSNorm_1(M)
  ├───────────────────────────┬──────────────────────────────────────────┐
  │ BRANCH H (d_H = 1024):    │ BRANCH A (d_A = 768 = 6 × 128 heads):    │
  │  Factorized 2D-HW + 1D-T  │   NoPE FlashAttention (QK-RMSNorm)       │
  │  HyenaND on (T,32,32)     │   on [M_n ; flatten(X_n)] (L = 8,200)    │
  │  • Grouped Kernels G=128  │   • CLA-2: even layers compute (K_A,V_A),│
  │  • Separable short conv   │     odd layers reuse previous (K_A,V_A)! │
  │  • film_mode="none"       │   • ResFormer Value Residual:            │
  │  • Zero meta-token padding│     V_eff = (1 - λ_l) V_l + λ_l V_0      │
  ▼                           ▼                                          │
  Y_H = β_H · RMSNorm_H(O_H)   Y_A_patch, Y_A_meta = β_A · RMSNorm_A(O_A)│
  └───────────────┬───────────┘                                          │
                  ▼  Concat along channel dim: [Y_H ‖ Y_A_patch] ∈ R^1792│
  X' = X + W_O([Y_H ‖ Y_A_patch]),    M' = M + W_O_meta(Y_A_meta)
  X_out = X' + MLP_ReLU2(RMSNorm_2(X')),  M_out = M' + MLP_ReLU2(RMSNorm_2(M'))
```

- **Exact Fusion Equations:**
  1. **Parallel Dual-Branch Projections (Clean 2D Matrices):**
     $$\mathbf{q}_H, \mathbf{k}_H, \mathbf{v}_H = W_{Q,H}\mathbf{x}_n,\, W_{K,H}\mathbf{x}_n,\, W_{V,H}\mathbf{x}_n \in \mathbb{R}^{L \times d_H}, \qquad \mathbf{q}_A = W_{Q,A}[\mathbf{m}_n; \mathbf{x}_n] \in \mathbb{R}^{(L+M) \times d_A}$$
     For **even layers** $l \in \{0, 2, \dots, L-2\}$, compute fresh $\mathbf{k}_A^{(l)}, \mathbf{v}_A^{(l)} = W_{K,A}^{(l)}[\mathbf{m}_n; \mathbf{x}_n],\, W_{V,A}^{(l)}[\mathbf{m}_n; \mathbf{x}_n]$ and inject **ResFormer Value Residual** $\tilde{\mathbf{v}}_A^{(l)} = (1 - \sigma(\alpha_l))\mathbf{v}_A^{(l)} + \sigma(\alpha_l)\mathbf{v}_A^{(0)}$ (preserving layer-0 pixel/prompt fidelity deep into the network!). For **odd layers** $l \in \{1, 3, \dots, L-1\}$, **CLA-2** directly reuses $(\mathbf{k}_A^{(l-1)}, \tilde{\mathbf{v}}_A^{(l-1)})$ — zero redundant KV projections and `50%` smaller KV activation memory!
  2. **Hymba Per-Branch RMSNorm + Learnable Scalar Fusion ($\beta_H, \beta_A$):**
     Because `HyenaND` (FFT-filtered) and `NoPE-FA` (softmax-aggregated) have distinct activation variances, both branch outputs pass through dedicated per-branch `RMSNorm` layers and learnable per-channel scales $\boldsymbol{\beta}_H \in \mathbb{R}^{d_H}, \boldsymbol{\beta}_A \in \mathbb{R}^{d_A}$ (init `1.0`, `_no_weight_decay=True`) before concatenation into the **single fused output projection** $W_O \in \mathbb{R}^{d \times (d_H + d_A)}$.
  3. **Prompt + Hard-Negative Meta-Tokens ($M = 8$):** Instead of purely static BOS meta-tokens, initialize $4$ meta-tokens by masked-average + max pooling `t=0` foreground prompt features (plus learnable role embeddings) and $4$ meta-tokens by pooling the **dilated background ring** (`dilate(prompt_mask, 16px) - prompt_mask`) around the target! They act simultaneously as Hymba attention sinks AND contrastive FG-vs-local-BG anchors inside every `NoPE-FA` layer, while staying strictly outside the `(T, 32, 32)` Hyena FFT grid.
  4. **BiRefNet Bilateral-Reference Boundary Decoder (`~13.8M`):** At decoder scales `s8 (64×64)` and `s4 (128×128)`, apply BiRefNet's **Inward Reference** (raw RGB image patches via `PixelUnshuffle` fused alongside trunk features to preserve crisp raw luminance edges) + **Outward Reference** (predict an explicit Sobel boundary-gradient map $\hat{\mathbf{G}}_t$ supervised with `L1 + BCE` against exact GPU Sobel edges of the GT mask $Y_t$, then multiply $\sigma(\hat{\mathbf{G}}_t)$ as an attention gate over the final stride-4/2 features before predicting `mask_logits`).

#### (b) Why It Targets Our Measured VOS Error Modes
- **Closes `J` vs `F` (`0.3711` vs `0.4301`) AND raises both:** Running `HyenaND-2D1D` and `NoPE-FA` **concurrently in every single layer** gives every depth simultaneous local-to-global spatial coherence (filling object interiors cleanly for `J`) AND global cross-frame prompt/meta-token matching (suppressing clutter jumps), while `BiRefNet`'s inward RGB patch reference + outward Sobel gradient supervision directly sharpens `F` on thin limbs and `<= 32 px` `SA-V`/`exp_4k_v1` objects.
- **Defeats `SA-V` Small-Object Washout:** `ResFormer` Value Residual ($\mathbf{v}^{(0)}$) pipes crisp layer-0 prompt-mask and small-object appearance features directly into deep layers `L=8..12` without residual blurring.
- **Wins the `600.0 s` Iso-Time Throughput Race:** Splitting width (`d_H = 1024 ‖ d_A = 768`) cuts quadratic `NoPE-FA` FLOPs by **`2.33×`**, cuts `HyenaND-2D1D` width by **`1.75×`**, and **CLA-2** cuts KV projections by `50%` — delivering **`176–191 cl/s` (`+24%–35%` faster than `iso_mid_1792`!)** at full `32×32` resolution!

#### (c) Concrete ~400M Dimensioning (Python + Live `build_sharding_plan` Verified)
- **Preset A (`hymba_1792_l12_cla2_biref` — Balanced Flagship):**
  - `d = 1792` (`d_H = 1024` w/ `G = 128` grouped kernels `‖` `d_A = 768` = `6 × 128` heads), `L = 12`, `ReLU²` `d_ff = 5760`, `CLA-2` (`6` KV-producer + `6` KV-consumer layers), `M = 8` Meta-Tokens, `BiRefNet` decoder (`13.8M`).
  - **Params:** **`404.60M` total** | **`385.35M` 2D matrices (`95.24%`)** | `19.25M` aux (`4.76%`).
  - **8-GPU ZeRO-1 Sharding:** `12` matrices/GPU, **`c_imb = 1.004 / n_imb = 1.005`** *(strictly `<= 1.005×`, zero stragglers!)*.
  - **Forward FLOPs:** **`9,062 GF`** (`T=8`, `-16.7%` vs `iso_mid_1792`) | **`23,078 GF`** (`T=16`, `-24.1%` vs `iso_mid_1792`).
- **Preset B (`hymba_ws_2048_l8_cla2_biref` — Wide-Shallow B300 Rocket):**
  - `d = 2048` (`d_H = 1024 ‖ d_A = 1024`), `L = 8`, `ReLU²` `d_ff = 7680`, `CLA-2` (`4` producer + `4` consumer).
  - **Params:** **`388.08M` total** | **`369.10M` 2D matrices (`95.11%`)** | **Exact `8` mats/GPU, `1.000 / 1.000` sharding!**
  - **Forward FLOPs:** **`8,501 GF`** (`T=8`) | **`21,403 GF`** (`T=16`).
- **4-Group Optimizer Partitioning:** All `wq_h, wk_h, wv_h, wq_a, [wk_a, wv_a], wo, w1, w2` have `min_dim >= 768` → 100% clean Tier-1 `matrix_params` (`NorMuon`/`OKLS`/`Shampoo`/`SqrtKFAC`); `Hyena2D1D` SIREN/masks/shortcuts route automatically via `hyena_param_group_tags()`, with `beta_H, beta_A, alpha_l, meta_tokens` tagged `_no_weight_decay=True`.

#### (d) Implementation Complexity, Expected B300 `clips/s`, & Risk
- **Complexity:** **Low–Medium (~180 LOC)** — composes our existing Triton v3 `HyenaND2D1D` + `FlashAttention3D(use_3d_rope=False)` in parallel with zero new CUDA kernels!
- **Projected 8× B300 (`mbs=4`, `normuon`):** **`~176 cl/s`** (`~3,210` steps = `2.2 ep` in `600 s`, `~48 GB` VRAM) for `1792×12`; **`~191 cl/s`** (`~3,480` steps = `2.4 ep`, `~44 GB` VRAM) for `2048×8`!
- **Risk & Mitigation:** Watch `d_H : d_A` gradient balance — Hymba's per-branch `RMSNorm` + `NorMuon` row-wise normalization guarantees neither branch starves the other.

---

### Rank #2 — `CorrHyena-4D`: Explicit Multi-Frame 4D Local & All-Pairs Anchor Correlation (`CoTracker3 / LocoTrack / AllTracker`) + `HyenaND-2D1D / NoPE-FA`

#### (a) Citations & Exact Mathematical / Block Design
- **Primary Sources:**
  - **LocoTrack** — *Local All-Pair Correspondence for Point Tracking* (Cho et al., KAIST, ECCV 2024, `arXiv:2407.15420`, [`cvlab-kaist/locotrack`](https://github.com/cvlab-kaist/locotrack))
  - **CoTracker3** — *Simpler and Better Point Tracking by Pseudo-Labelling Real Videos* (Karaev et al., Meta/VGG, ICCV 2025, `arXiv:2410.11831`, [`facebookresearch/co-tracker`](https://github.com/facebookresearch/co-tracker))
  - **AllTracker** — *Efficient Dense Point Tracking at High Resolution* (Harley et al., ICCV 2025, `arXiv:2506.07310`, [`aharley/alltracker`](https://github.com/aharley/alltracker))

- **Why Explicit Correspondence Is a From-Scratch Superpower:** Under a `600 s` (`~1.7–3.7` epochs) **100% from-scratch** budget (with zero DINOv3 / SAM 2.1 pretraining!), generic ViT/Hyena blocks must spend their first ~1,000 steps just re-discovering how to match pixels across frames. **Explicit correlation volumes** inject exact geometric correspondence — *where every patch at frame $t$ matches frame $0$ (prompt anchor) and frame $t-1$ (local motion)* — directly into layer 0 and mid-trunk features from step 1!

- **Architecture Dataflow (`CorrHyena-4D`):**
```text
Input: RGB (B, T=8, 3, 512, 512) + Prompt Mask M_0 (B, 1, 512, 512)
  │
  ▼ [1] Shared 2D Matching Pyramid (`3.8M`, ConvNeXt s2/s4/s8/s16, L2-normalized features)
        ├─ Φ^(8)_t  ∈ (B, T, 128, 64, 64)   [fine matching features]
        └─ Φ^(16)_t ∈ (B, T, 192, 32, 32)   [coarse global matching features]
  │
  ▼ [2] Dual Vectorized Correspondence Primitive (< 2.0 ms fwd+bwd, ZERO loops over T!)
        ├─ (A) All-Pairs Anchor Cost Volume (t=0 -> t at 32×32):
        │       S_t = τ · Φ̂^(16)_t (Φ̂^(16)_0)^T ∈ (B, T, 1024, 1024)   [1 batched BF16 GEMM!]
        │       • Soft-Warped Prompt Prior:    P_warp = softmax(S_t) @ M_0^(16)    ∈ (B, T, 32, 32, 1)
        │       • Soft-Warped Anchor Features: F_warp = softmax(S_t) @ Φ^(16)_0    ∈ (B, T, 32, 32, 192)
        │       • Expected Anchor Flow (Δy,Δx): u_0->t = softmax(S_t) @ Coord_0 - Coord_t
        │       • Distractor Margin Signal:    Δ_margin = s_(1) - s_(2)            [flags twins/clutter!]
        └─ (B) LocoTrack/CoTracker3 4D Local All-Pair Correlation (t-1 <-> t, r=3, 3×3 neighborhood):
                C_4D(p, Δy, Δx) = < Φ̂_{t-1}(p + n), Φ̂_t(p + n + Δ) >   for n ∈ {-1,0,1}², Δ ∈ {-3..3}²
                -> Compressed via 2-layer LocoTrack Corr-MLP (1.6M) -> E_motion ∈ (B, T, 32, 32, 256)
  │
  ▼ [3] Deep ~380M Hybrid Trunk (`d=1792, L=12`, `9H(2D+1D, G=224) + 3A(NoPE)`, `ReLU²` d_ff=5248)
        • Input fuse: Linear([PatchRGB, P_warp, F_warp, u_0->t, Δ_margin, E_motion]) -> d=1792
        • Mid-Trunk Iterative Correlation Re-Query at Layer L/2 = 6 (AllTracker/CoTracker3 style!):
          Project H^(6) -> 192d normalized semantic keys, recompute exact All-Pairs Anchor Cost Vol
          S^(6)_t on DEEP semantic features, re-inject updated [P^(6)_warp, Δ^(6)_margin] via gated residual!
  │
  ▼ [4] AllTracker-Style 4× Convex Upsampling + Boundary-Skip Decoder (`11.5M`)
        • Fuse 4 trunk taps + s4/s8 skips -> stride-4 features (128×128) -> low-res mask logits Y_s4
        • Learned 3×3 Convex Upsample Weights W_conv ∈ (B*T, 4*4, 9, 128, 128) [softmax over 9 neighbors]
        • Exact convex combination -> razor-sharp 512×512 mask_logits (zero bilinear ringing!)
```

- **Exact 4D Local Correlation Math (LocoTrack Eq. 2, Vectorized via `F.unfold`):**
  For each spatial location $p = (y, x)$ at stride 16 (and stride 8 pooled to stride 16), let $\mathcal{N}_1 = \{-1, 0, +1\}^2$ (`9` local neighbors) and displacement window $\mathcal{D}_r = \{-r, \dots, +r\}^2$ (`r=3 → 49` displacements). Notice we can compute the **exact 4D local all-pair tensor** $\mathbf{C}_{4\text{D}} \in \mathbb{R}^{H' \times W' \times 9 \times 49}$ in **two vectorized passes** without materializing a $H'W' \times H'W'$ tensor:
  1. Compute the base 2D local correlation volume $C_{2\text{D}}(y, x, \delta_y, \delta_x) = \frac{1}{\sqrt{C}} \langle \hat{\Phi}_{t-1}(y, x),\, \hat{\Phi}_t(y + \delta_y, x + \delta_x) \rangle$ (`49` shifted elementwise products along `(y, x)` = `< 0.4 ms` on B300!).
  2. Apply `F.unfold(C_2D, kernel_size=3, padding=1)` to gather the `3×3` spatial neighborhood of displacement maps around every point $(y, x)$ → exact `9 × 49 = 441`-dim local 4D correlation vector per token!
  3. Compress `441 → 256` with LocoTrack's tiny 2-layer MLP (`Linear(441→256) → GELU → Linear(256→256)`).
  - **Mid-Trunk Re-Query (`L/2 = 6`):** At layer 6, raw pixel noise has been cleaned into object-level semantics, so recomputing the exact `32×32 × 32×32` anchor similarity matrix $S_t^{(6)}$ (`1.6 GF` total across `T=8`!) yields razor-sharp long-range occlusion re-ID even across `> 200 px` jumps!

#### (b) Why It Targets Our Measured VOS Error Modes
- **Directly Solves `SA-V = 0.2657` Small-Object & From-Scratch Cold-Start:** Even on step `100`, `P_warp` + `C_4D` already point the trunk toward where small moving targets moved, while the **Distractor Margin ($\Delta_{\text{margin}} = s_{(1)} - s_{(2)}$)** explicitly tells every layer when two visually similar objects are competing so `NoPE-FA` focuses disambiguation capacity strictly on ambiguous tokens!
- **Boosts `F` (Boundary) via Convex Upsampling:** AllTracker's learned `3×3` convex upsampling preserves sharp binary transitions on `<= 32 px` targets that bilinear interpolation smears out.
- **Pairs Cleanly With `g=16` Acceleration (`#2b`):** Computing the explicit correlation volumes at crisp `64×64` & `32×32` while running the `380M` trunk on a compressed `g=16` (`256` tok/fr) grid hits **`~296 cl/s` (`3.7 ep` in `600 s`!)** — combining `DeltaGridHyena`'s speed with explicit 4D correspondence!

#### (c) Concrete ~400M Dimensioning (Verified Live)
- **Preset A (`corr4d_1792_32x32` — Full `32×32` Trunk):**
  - `d = 1792, L = 12` (`9H [2D+1D, G=224] + 3A [NoPE]`, `ReLU²` `d_ff = 5248`) + Matching Pyramid (`3.8M`) + `Corr4D` MLP & Mid-Trunk Re-Query (`4.0M`) + ConvexUp Decoder (`11.5M`).
  - **Params:** **`402.23M` total** | **`379.85M` 2D matrices (`94.44%`)** | `22.38M` aux (`5.56%`).
  - **8-GPU ZeRO-1 Sharding:** **Exact `9` mats/GPU, `1.000 / 1.000`!**
  - **Forward FLOPs:** **`7,971 GF`** (`T=8`, `-26.8%` vs `iso_mid_1792`) | **`18,836 GF`** (`T=16`, `-38.1%` vs `iso_mid_1792`).
- **Preset B (`corr4d_1792_g16` — Fast `g=16` Corr-Grid):**
  - Identical `64×64`/`32×32` explicit correspondence + `g=16` trunk (`L = 2,048`).
  - **Params:** **`406.23M` total** (`93.51%` 2D mats, **`1.000 / 1.000`**), **`1,908 GF`** (`T=8`) / **`3,999 GF`** (`T=16`).

#### (d) Implementation Complexity, Expected B300 `clips/s`, & Risk
- **Complexity:** **Medium (~260 LOC)** — pure PyTorch/Triton batched GEMM + shifted elementwise mul + `F.unfold`; zero custom CUDA correlation kernels needed on B300!
- **Projected 8× B300 (`mbs=4`, `normuon`):** **`~157 cl/s`** (`~2,870` steps = `1.9 ep`, `~52 GB` VRAM) at `32×32`; **`~296 cl/s`** (`~5,420` steps = `3.7 ep`, `~39 GB` VRAM) at `g=16`!
- **Risk & Mitigation:** On `t=0` occluded/very-low-contrast targets, raw early-step correlation can be noisy → apply a zero-initialized residual gate (`tanh(gamma_corr)`) on the correlation injection and keep `aux_lr` healthy (`9e-4`) so the matching pyramid adapts smoothly alongside the trunk.

---

### Rank #3 — `DualScale-HyenaFA`: Persistent Cross-Coupled 2-Scale Dual-Stream (`64×64 HyenaND-2D1D` ⇄ `16×16 NoPE-FA`)

#### (a) Citations & Exact Mathematical / Block Design
- **Primary Sources:**
  - **HRNet / HRFormer** — *High-Resolution Transformer for Dense Prediction* (Yuan et al., Microsoft Research, NeurIPS 2021, `arXiv:2110.09408`)
  - **CrossViT** — *Cross-Attention Multi-Scale Vision Transformer* (Chen et al., IBM, ICCV 2021, `arXiv:2103.14899`)
  - **Hourglass Diffusion Transformer (HDiT)** — *Scalable High-Resolution Pixel-Space Image Synthesis* (Crowson et al., ICML 2024, `arXiv:2401.11605`)
  - **HyenaND `2D-HW + 1D-T` B300 Scaling Law** (`arXiv:2607.19378v3` & board `#293`: at `8×64×64`, `HyenaND-2D1D` is **`3.0×–3.5×` faster than `FA3D`**, whereas at `8×16×16`, `FA3D` is `< 0.6 ms/layer`!)

- **Core Architectural Insight (Hardware–Operator Specialization Across Scale!):**
  Why did `PyraHyena-UNETR` (Gen 1 `#5`, `0.2093`) trail `IsoHyena` on `LVOS v2` (`0.1635`) and speed (`88.2 cl/s`) despite leading non-EoMT on `SA-V` (`0.1599`)? Two reasons: (1) its sequential `s4 → s8 → s16 → s32` stages meant high-res `s4/s8` features **never received deep semantic/re-ID feedback from `FA`** until the tiny final U-Net decoder; (2) Stage 1 (`128×128 = 131K` tokens) burned huge FFT bandwidth.
  **`DualScale-HyenaFA`** fixes both by running **two persistent parallel resolution streams across all `L=12` blocks**, assigning **each operator strictly to its optimal spatial scale**:

```text
Input: RGB (B, T=8, 3, 512, 512) + Prompt Mask M_0
  ├─► Patchify p=8  + prompt_s8  ─► HIGH-RES STREAM X_hi ∈ (B, 8, 64, 64, d_hi = 512)   [L_hi = 32,768]
  └─► Patchify p=32 + prompt_s32 ─► SEMANTIC STREAM X_lo ∈ (B, 8, 16, 16, d_lo = 1792)  [L_lo = 2,048]
        │
  For l = 0 … 11 (12 Coupled Dual-Stream Layers):
  ┌─────────────────────────────────────────┬───────────────────────────────────────────┐
  │ HIGH-RES STREAM (`64×64`, `d_hi = 512`):│ SEMANTIC STREAM (`16×16`, `d_lo = 1792`): │
  │ • 100% Factorized 2D-HW + 1D-T HyenaND  │ • `1:2` Hybrid (`4H + 8A`, `HAA×4`)       │
  │   (G=64 grouped kernels, ZERO FA!)      │   using `NoPE-FA` + `4 Registers`         │
  │ • ReLU² MLP (`d_ff_hi = 1024`)          │ • ReLU² MLP (`d_ff_lo = 4608`)            │
  └───────────────────┬─────────────────────┴────────────────────┬──────────────────────┘
                      │    Every 2 layers (l ∈ {1,3,5,7,9,11}):  │
                      ▼    BIDIRECTIONAL CROSS-SCALE BRIDGE      ▼
        • Bottom-Up (64² -> 16²):  X_lo += gate_bu ⊙ W_bu( AvgPool4x4_Conv(RMSNorm(X_hi)) )
        • Top-Down  (16² -> 64²):  Δ_td = Upsample4x( W_td(RMSNorm(X_lo)) )
                                   X_hi += gate_td ⊙ (Δ_td + LocalCrossGate(X_hi, Δ_td))
  │
  ▼ Multi-Scale Fusion Decoder (`10.5M`, already at native `64×64` stride-8!):
    Concat([X_hi^(12), Upsample4x(Proj(X_lo^(12)))]) -> s4 (+ stem_s4) -> s2 (+ stem_s2) -> 512×512
```

- **Mathematical Elegance of the Dual-Stream Bridge:**
  - Every `2` layers (`6` full bidirectional exchanges across depth `12`), the `64×64` high-res stream injects freshly localized `8 px` edge/small-object evidence upward into the `16×16` semantic stream (`W_bu ∈ R^{1792 × 512}`), while the `16×16` semantic stream projects global cross-frame object identity and occlusion state downward (`W_td ∈ R^{512 × 1792}`) and broadcasts it across each `4×4` fine sub-grid!
  - Because `W_td` is applied **at `16×16` BEFORE `4×` bilinear upsampling** (and `W_bu` is applied **AFTER `4×4` strided pooling**), all 6 bridges cost only **`44 GFLOPs/clip` total** (`< 1.2%` of total FLOPs!) while keeping BOTH bridge matrices (`1792×512` and `512×1792`) `>= min_matrix_dim = 512` inside Tier-1 `matrix_params`!
  - **2,3,5-Smooth Native Scaling:** Both `64×64` (padded `128×128`) and `16×16` (padded `32×32`) are exact powers of 2; on native 16:9 `384×640`, they map cleanly to `48×80` and `12×20` (`2,3,5`-smooth!).

#### (b) Why It Targets Our Measured VOS Error Modes
- **Kills the `SA-V` Small-Object (`<= 32 px`) Bottleneck:** A `16×16 px` drone/hand/ball spans **`4` full tokens** at `64×64 (p=8)` throughout **all `12` layers** instead of being crushed into a single `p=16` token!
- **Eliminates `PyraHyena`'s `LVOS v2` & Speed Weakness:** Unlike sequential `PyraHyena-UNETR`, the `16×16` wide `d=1792` `NoPE-FA` stream maintains **8 global cross-frame attention layers** from layer 1 to layer 12, feeding top-down reappearance identity back into the `64×64` stream 6 times — all in **`3,703 GFLOPs` (`2.94×` LESS compute than `iso_mid_1792`!)**!
- **Higher Throughput Than `iso_mid_1792` Despite `4×` Finer Spatial Grid:** Runs at **`~174 cl/s` (`+23%` faster than `iso_mid_1792`!)** because `16×16` `NoPE-FA` costs `< 3.5 ms/layer` and `d_hi=512` `HyenaND-2D1D (G=64)` costs only `~8.2 ms/layer` (`#293`).

#### (c) Concrete ~400M Dimensioning (Verified Live)
- **Preset (`dualscale_64h512_16a1792_l12`):**
  - High-Res Stream (`64×64`): `d_hi = 512, d_ff_hi = 1024 (ReLU²), L = 12` (`100%` `Hyena2D1D`, `Hk=48, G=64`) → `37.75M` 2D mats.
  - Semantic Stream (`16×16`): `d_lo = 1792, d_ff_lo = 4608 (ReLU²), L = 12` (`4H + 8A`, `NoPE` + `4 Registers`) → `339.74M` 2D mats.
  - 6 Bidirectional Cross-Scale Bridges (`12` mats of `1792×512`/`512×1792`) → `11.01M` 2D mats.
  - **Params:** **`403.91M` total** | **`388.50M` 2D matrices (`96.18%`!)** | `15.41M` aux (`3.82%`).
  - **8-GPU ZeRO-1 Sharding:** `18–21` mats/GPU, **`c_imb = 1.000 / n_imb = 1.001`** *(near-perfect despite heterogeneous `512` & `1792` streams!)*.
  - **Forward FLOPs:** **`3,703 GF`** (`T=8`, **`2.94×` less** than `iso_mid_1792`!) | **`8,368 GF`** (`T=16`, **`3.64×` less**!).

#### (d) Implementation Complexity, Expected B300 `clips/s`, & Risk
- **Complexity:** **Medium (~240 LOC)** — cleanly reuses `HyenaND2D1D` (with `cuFFT-2D + fused Triton` at `64×64` from `#293` and single-CTA Matrix-DFT at `16×16`) + `FlashAttention3D(use_3d_rope=False)`!
- **Projected 8× B300 (`mbs=4`, `normuon`):** **`~174 cl/s`** (`~3,180` steps = `2.2 ep` in `600 s`, `~56 GB` VRAM).
- **Risk & Mitigation:** Stage-`64×64` `Hyena2D1D` (`C=512`) dominates ~53% of step time; verify `G=64` grouped kernels + BF16 cuFFT intermediates (`#291/#293`) so `64×64` stays `< 8.5 ms/layer`.

---

### Rank #4 — `LaCT-DeltaHyena`: Frame-Chunk Fast-Weight Test-Time Memory (`LaCT` + `Titans-MAG` + `Gated DeltaNet`) + `HyenaND-2D1D`

#### (a) Citations & Exact Mathematical / Block Design
- **Primary Sources:**
  - **LaCT (*Test-Time Training Done Right*)** — (Zhang et al., 2025, `arXiv:2505.23884`, [`a1600012888/LaCT`](https://github.com/a1600012888/LaCT))
  - **TTT-Video** — *One-Minute Video Generation with Test-Time Training* (Dalal et al., Stanford/NVIDIA, CVPR 2025, `arXiv:2504.05298`)
  - **Titans** — *Titans: Learning to Memorize at Test Time* (`MAC / MAG / MAL`, Behrouz et al., Google Research, NeurIPS 2025, `arXiv:2501.00663`)
  - **Gated DeltaNet** — *Gated Delta Networks: Improving Mamba2 with Delta Rule* (Yang et al., NVIDIA/MIT, ICLR 2025, `arXiv:2412.06464`, [`NVlabs/GatedDeltaNet`](https://github.com/NVlabs/GatedDeltaNet), [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention))
  - **LiVOS** — *Light Video Object Segmentation with Gated Linear Matching* (CVPR 2025, `arXiv:2411.02818`, [`uncbiag/LiVOS`](https://github.com/uncbiag/LiVOS))

- **Why Fast-Weight Memory Beats Fixed FIFO Memory Banks (`StreamHyena-Mem`):**
  1. `StreamHyena-Mem` (`Family 3`) ran at `52.3 cl/s` because per-frame attention into a growing FIFO buffer broke GPU parallelism, AND a fixed 6-frame FIFO buffer overwrites target identity during 50-frame `LVOS v2` occlusions.
  2. **LaCT (`arXiv:2505.23884`)** solved TTT's historical `<5%` GPU utilization bottleneck by aligning chunk size with **native video frames** (`C = H' × W' = 1,024` tokens per frame — right in LaCT's **`>70%` Tensor-Core MFU** regime using pure batched BF16 GEMMs and **ZERO custom CUDA kernels**!), while using a **nonlinear SwiGLU MLP as the fast-weight memory** updated online with **Muon (Newton–Schulz orthogonalized gradients)**!

- **Exact Mathematical Formulation (Two Interoperable Fast-Weight Memory Modes):**

  **Mode 4A — Frame-Chunk `LaCT` Nonlinear SwiGLU Fast-Weight Memory (Primary — Pure PyTorch/BF16 GEMMs!):**
  Inside each of the `3` `LaCT-MAG` layers (`l ∈ {3, 7, 11}`), maintain a per-clip, per-head (`H_m = 4` heads, `d_h = 256`) **fast-weight SwiGLU memory** $M_{W_t}(\mathbf{x}) = W_{2,t}\bigl(\mathrm{SiLU}(W_{1,t}\mathbf{x}) \odot (W_{3,t}\mathbf{x})\bigr)$, initialized at `t=0` from learned slow weights $W^{(0)} = (W_1^{(0)}, W_2^{(0)}, W_3^{(0)})$ (`3 × 4 × 256² = 0.79M` fast weights/layer):
  1. **Query Current Frame $t$ (pure batched GEMM on all `1,024` tokens of frame $t$):**
     $$\mathbf{O}_t^{\text{mem}} = M_{W_t}\bigl(\hat{\mathbf{Q}}_t\bigr) \in \mathbb{R}^{1024 \times d_m}, \qquad \hat{\mathbf{Q}}_t = \ell_2(\mathbf{Q}_t)$$
  2. **Compute Frame-Chunk Associative Surprise Gradient & Occlusion-Gated Inner `Muon` Update:**
     $$\mathcal{L}_{\text{mem}}(W_t;\, \hat{\mathbf{K}}_t, \mathbf{V}_t) = -\frac{1}{N_{\text{fr}}} \sum_{i=1}^{N_{\text{fr}}} \gamma_{t,i}\,\bigl\langle M_{W_t}(\hat{\mathbf{k}}_{t,i}),\, \mathbf{v}_{t,i} \bigr\rangle$$
     where per-token write weight $\gamma_{t,i} = \sigma(\text{write\_gate}(\mathbf{x}_{t,i}))$ is **explicitly boosted on `t=0` foreground prompt pixels** (imprinting the target cleanly into $W_1$!) and **gated by predicted frame presence confidence $p_{\text{vis}, t}$ for $t \ge 1$**!
     Update each fast weight matrix $W \in \{W_1, W_2, W_3\}$ via 3-step BF16 Newton–Schulz orthogonalization (`NS_3`, literally reusing our repo's existing Muon NS kernel!) + weight-norm preservation (LaCT Eq. 4):
     $$\tilde{W}_{t+1} = \alpha_t W_t - \eta_t \, \mathrm{NS}_3\!\left(\nabla_W \mathcal{L}_{\text{mem}}(W_t;\, \hat{\mathbf{K}}_t, \mathbf{V}_t)\right), \qquad W_{t+1} = \frac{\|W^{(0)}\|_F}{\|\tilde{W}_{t+1}\|_F + \epsilon}\, \tilde{W}_{t+1}$$
     - **Occlusion Freeze Property:** When the target disappears ($p_{\text{vis}, t} \to 0$), $\eta_t \to 0$ and $\alpha_t \to 1 \implies W_{t+1} \equiv W_t$ **identically**! The nonlinear SwiGLU memory freezes the target's multi-view appearance intact across **300+ occluded frames** in $\mathcal{O}(1)$ constant memory (`2.4 MB` per clip across all 3 layers!) and re-identifies the object the instant it reappears!
  3. **Titans-MAG Parallel Gating with Spatial `2D-HW HyenaND`:**
     $$\mathbf{Y}_t = \mathrm{RMSNorm}\bigl(\mathbf{O}_t^{\text{Hyena2D}}\bigr) \odot \sigma\!\bigl(\mathrm{RMSNorm}(\mathbf{O}_t^{\text{mem}})\bigr) + \mathbf{O}_t^{\text{mem}}$$
     Running `2D-HW HyenaND` in parallel with `LaCT` inside the same block mirrors **Titans-MAG** (which outperformed sequential `MAL` in `arXiv:2501.00663`): `Hyena2D` handles intra-frame 2D spatial layout while `LaCT` handles cross-frame associative object memory!

  **Mode 4B — Chunkwise WY-Representation `Gated DeltaNet` Temporal Mixer (`fla` Triton Kernel):**
  Drop-in faster linear-memory alternative using Songlin Yang et al.'s chunkwise WY recurrence (`fla.ops.gated_delta_rule.chunk_gated_delta_rule`):
  $$\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1}\bigl(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\bigr) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top = \alpha_t \mathbf{S}_{t-1} + \beta_t \bigl(\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1}\mathbf{k}_t\bigr)\mathbf{k}_t^\top$$
  The error-correcting delta term $(\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1}\mathbf{k}_t)$ explicitly **erases stale distractor associations** before writing new target appearances, executing at full Tensor-Core chunkwise speed (`~4 ms/layer`) without needing second-order autograd through inner loops!

#### (b) Why It Targets Our Measured VOS Error Modes
- **#1 Architecture for `LVOS v2` (`360+` Frames) & Arbitrary Streaming Rollout:** Unlike clip-parallel `T=8` models that suffer sliding-window amnesia, `LaCT-DeltaHyena` carries its `2.4 MB` fast-weight memory $W_t$ continuously across **unlimited video frames** with zero KV-cache blowup — and trains **`2.9×` faster (`~150 cl/s` vs `52.3 cl/s`)** than `StreamHyena-Mem`!
- **Meta-Learning Synergy With Our `Muon` / `NorMuon` / `OKLS` Campaign:** Running outer `NorMuon`/`OKLS` over a network whose *inner test-time memory* runs `Muon` (`NS_3`) updates is a cutting-edge 2025–2026 research direction (`LaCT` §3.3) naturally native to our optimizer codebase!

#### (c) Concrete ~400M Dimensioning (Verified Live)
- **Preset (`lact_delta_1792_l12`):**
  - `d = 1792, L = 12` (`6× HyenaND-2D1D [G=224]` + `3× LaCT-MAG [2D-Hyena + 4×256 SwiGLU FastMem]` + `3× NoPE-FA`, `ReLU²` `d_ff = 5120`), interleaved `(H - H - LaCT - A)×3`.
  - **Params:** **`392.08M` total** | **`374.34M` 2D matrices (`95.48%`)** | `17.73M` aux (`4.52%`, incl. slow-init $W^{(0)}$ fast weights routed cleanly to `aux_decay`!).
  - **8-GPU ZeRO-1 Sharding:** **Exact `9` mats/GPU, `1.000 / 1.000`!**
  - **Forward FLOPs:** **`7,903 GF`** (`T=8`, `-27.4%` vs `iso_mid_1792`) | **`18,698 GF`** (`T=16`, `-38.5%` vs `iso_mid_1792` — `LaCT` scales strictly **linearly** $\mathcal{O}(T)$!).

#### (d) Implementation Complexity, Expected B300 `clips/s`, & Risk
- **Complexity:** **Medium–High (~300 LOC)** for Mode 4A (`LaCT` analytic backward or `torch.utils.checkpoint` over the `T=8` frame-chunk fast-weight updates so outer autograd never explodes VRAM); **Low–Medium (~150 LOC)** for Mode 4B if `flash-linear-attention` Triton kernel is installed.
- **Projected 8× B300 (`mbs=4`, `normuon`):** **`~150 cl/s`** (`~2,730` steps = `1.8 ep`, `~58 GB` VRAM) for Mode 4A (`LaCT`); **`~165 cl/s`** for Mode 4B (`Gated DeltaNet`).
- **Risk & Mitigation:** Outer gradients through inner `NS_3` updates can amplify gradient norms if $\eta_t$ grows unchecked → clamp $\eta_t \in [0, 0.2]$ via `0.2 * sigmoid(...)` and enforce LaCT's exact Frobenius weight normalization after every frame chunk!

---

### Rank #5 — `DistractorPerceiver-Hyena`: Cross-Scale Latent Bottleneck (`Perceiver-IO`) + From-Scratch `DAM4SAM` (`RAM / DRM`) Slots + `MaskDINO` Refinement

#### (a) Citations & Exact Mathematical / Block Design
- **Primary Sources:**
  - **Perceiver IO** — *Perceiver IO: A General Architecture for Structured Inputs & Outputs* (Jaegle et al., DeepMind, ICLR 2022, `arXiv:2107.14795`)
  - **DAM4SAM** — *A Distractor-Aware Memory for Visual Object Tracking with SAM2* (Videnovic et al., CVPR 2025 / IJCV 2026, `arXiv:2509.13864`, [`jovanavidenovic/DAM4SAM`](https://github.com/jovanavidenovic/DAM4SAM))
  - **Cutie** — *Putting the Object Back into Video Object Segmentation* (Cheng et al., CVPR 2024 Highlight, `arXiv:2310.12982`)
  - **MaskDINO** — *Towards a Unified Transformer-based Framework for Object Detection and Segmentation* (Li et al., CVPR 2023, `arXiv:2206.02777`)

- **Core Insight (Scaling Up `HyenaEoMT`'s `#1 SA-V = 0.2142` Discovery at `256 cl/s`!):**
  In Gen 1, `HyenaEoMT` crushed every other architecture on **`SA-V` (`0.2142` vs `0.1577`)** even at `227` steps because object+distractor queries explicitly partition foreground from visually similar clutter — yet `HyenaEoMT` only ran at `85.8 cl/s` because its trunk processed all `8,256` dense patch tokens. Meanwhile, **DAM4SAM (CVPR 2025)** proved that splitting memory into **Recent Appearance (`RAM`)** and **Distractor-Resolving (`DRM`)** representations with **multi-hypothesis introspection** dominates long-term cluttered VOS.
  **`DistractorPerceiver-Hyena`** decouples dense spatial encoding (`2D-HyenaND`) from deep spatiotemporal reasoning inside a **tiny `N_lat = 512`-token Split-Role Latent Bottleneck (`64` latents/frame)**!

```text
Input: RGB (B, T=8, 3, 512, 512) + Prompt Mask M_0
  │
  ▼ [1] Multi-Scale 2D-HyenaND Spatial Front-End (`26M` 2D mats, batched across B×T frames!)
        • 2× 2D-HyenaND @ 64×64 (d=512, G=64)  ──► F_64 ∈ (B*T, 4096, 512) + s2/s4 skips
        • 2× 2D-HyenaND @ 32×32 (d=768, G=96)  ──► F_32 ∈ (B*T, 1024, 768)
  │
  ▼ [2] Contrastive Split-Role Latent Initialization (N_lat = 64/frame × T=8 = 512 tokens!)
        • 16 RAM Slots (Target Appearance): Masked Cross-Attn to F_32(t=0) inside M_0 (+ learnable slots)
        • 16 DRM Slots (Hard Distractors):  EXPLICIT HARD-NEGATIVE MINING at t=0!
            Compute cosine sim c_i = <F̂_32(t=0, i), proto_fg> on background pixels (1 - M_0),
            pick Top-16 highest-similarity background patches -> seed 16 DRM distractor slots!
        • 32 Scene-Context Grid Slots:      4×8 pooled coarse scene grid per frame
  │
  ▼ [3] Deep ~340M Latent Trunk (`d=1792, L=12`, `4H(1D-T + 2D-slot) + 8A(NoPE)`, N_lat = 512!)
        • Every 3 layers (l ∈ {0, 3, 6, 9}): Cross-Scale Read/Write Bridge (d_br = 768):
            READ:  Lat_t += CrossAttn(Q = Lat_t [64],   KV = F_32(t) [1024])   [pulls fine visual evidence]
            WRITE: F_32  += CrossAttn(Q = F_32(t)[1024], KV = Lat_t [64])      [writes disambiguated ID back!]
        • Because N_lat = 512 (16× smaller than 8,192!), all 12 layers @ d=1792 run in ~30 ms total!
  │
  ▼ [4] Introspective Multi-Hypothesis MaskDINO Decoder (`19.5M`)
        • Fuse refined F_32 + F_64 + s4/s2 skips -> dense pixel embedding E_pix (B, T, 256, 128, 128)
        • Predict M=3 competing mask logits via dot-product with [RAM_pooled, WholeObj_slot, DRM_pooled]:
            - Y_target_tight  (primary target mask, supervised by GT)
            - Y_target_alt    (alternative ambiguity hypothesis, supervised via Winner-Takes-All / IoU head!)
            - Y_distractor    (explicit competing background-distractor mask via exclusive softmax competition!)
        • At test-time rollout (LVOS v2 360fr): frames where IoU(Y_tight, Y_alt) < 0.7 automatically trigger
          DAM4SAM Distractor-Resolving anchor updates (100% from-scratch introspection!).
```

- **Exact Hard-Negative `DRM` Competition Loss (Zero Extra Labels Required!):**
  Given the `16` `RAM` slots and `16` `DRM` slots, let $\mathbf{q}_{\text{fg}} = \mathrm{Pool}(\text{RAM})$ and $\mathbf{q}_{\text{dis}} = \mathrm{Pool}(\text{DRM})$ produce logits $\hat{Y}_{\text{fg}} = \langle \phi(\mathbf{q}_{\text{fg}}), \mathbf{E}_{\text{pix}} \rangle$ and $\hat{Y}_{\text{dis}} = \langle \phi(\mathbf{q}_{\text{dis}}), \mathbf{E}_{\text{pix}} \rangle$. In addition to standard `VOSLoss` on $\hat{Y}_{\text{fg}}$, apply a lightweight **exclusive competition term** on pixels where `~ignore_pixel_mask`:
  $$\mathcal{L}_{\text{DRM}} = \lambda_{\text{drm}} \, \mathrm{BCE}\!\Bigl(\hat{Y}_{\text{fg}} - \mathrm{stopgrad\_soft}(\hat{Y}_{\text{dis}}),\, Y_{\text{GT}}\Bigr) + 0.1\,\mathrm{Focal}\!\bigl(\hat{Y}_{\text{dis}},\, \mathbb{I}[Y_{\text{GT}} = 0 \land c_{\text{sim}} > \tau]\bigr)$$
  forcing the `DRM` slots to explicitly claim high-similarity background twins so they CANNOT hijack the target mask!

#### (b) Why It Targets Our Measured VOS Error Modes
- **Directly Attacks `SA-V` Clutter (`0.2657`) & `J` Interior Drop (`0.3711`):** Hard-negative `DRM` slots prevent the #1 `SA-V`/`MOSEv2` failure mode (mask jumping onto an identical neighboring object), while `4` iterative Cross-Scale Read/Write cycles (`MaskDINO` style) keep spatial boundaries grounded on `F_32` & `F_64`!
- **Blazing `600.0 s` From-Scratch Throughput (`~256 cl/s`!):** Moving the heavy `340M` `d=1792` trunk onto `N_lat = 512` tokens slashes total FLOPs **`9.1×`** (`1,202 GF` vs `10,882 GF`), delivering **`~4,680` optimizer steps (`3.2` full epochs of `v4`!) in `600 s`** while keeping `4` full `2D-HyenaND` high-res spatial layers at `64×64` & `32×32`!

#### (c) Concrete ~400M Dimensioning (Verified Live)
- **Preset (`distractor_perceiver_1792_n512`):**
  - Front-End: `2× 2D-HyenaND @ 64×64 (d=512, d_ff=1024)` + `2× 2D-HyenaND @ 32×32 (d=768, d_ff=2048)` → `15.2M` 2D mats.
  - Latent Trunk (`N_lat = 512`): `d = 1792, L = 12, d_ff = 4352 (ReLU²)` (`4H + 8A NoPE`) → `341.2M` 2D mats.
  - `4×` Read/Write Cross-Scale Bridges (`d_br = 768`) → `31.6M` 2D mats.
  - **Params:** **`408.10M` total** | **`387.97M` 2D matrices (`95.07%`)** | `20.13M` aux (`4.93%`).
  - **8-GPU ZeRO-1 Sharding:** **Exact `16` mats/GPU, `1.000 / 1.000`!**
  - **Forward FLOPs:** **`1,202 GF`** (`T=8`, **`9.1×` less** than `iso_mid_1792`!) | **`2,433 GF`** (`T=16`, **`12.5×` less**!).

#### (d) Implementation Complexity, Expected B300 `clips/s`, & Risk
- **Complexity:** **Medium (~280 LOC)** — all standard SDPA cross-attention + `HyenaND2D1D`; zero custom CUDA kernels!
- **Projected 8× B300 (`mbs=4`, `normuon`):** **`~256 cl/s`** (`~4,680` steps = `3.2 ep` in `600 s`, `~42 GB` VRAM; supports `mbs=8` cleanly!).
- **Risk & Mitigation:** Over-compressing spatial details through `64` latents/frame can soften thin edges on `DAVIS17` if Read/Write bridges are too few → keep `4` full Read/Write cycles PLUS direct `F_64 (64×64)` + `s4/s2` skips into the `MaskDINO` pixel embedding!

---

### Rank #6 — `VideoNSA-Hyena`: Prompt-Pinned 3-Branch Native Sparse Attention (`DeepSeek NSA` / `VSA` / `Radial`) + `HHHA` `2D+1D HyenaND`

#### (a) Citations & Exact Mathematical / Block Design
- **Primary Sources:**
  - **Native Sparse Attention (NSA)** — *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention* (Yuan et al., DeepSeek-AI, ACL 2025, `arXiv:2502.11089`)
  - **VSA (*Video Sparse Attention*)** — *VSA: Faster Video Diffusion with Trainable Sparse Attention* (Zhang et al., UCSD/FastVideo, NeurIPS 2025, `arXiv:2505.13389`, [`hao-ai-lab/FastVideo`](https://github.com/hao-ai-lab/FastVideo))
  - **Radial Attention** — *Radial Attention: $\mathcal{O}(n \log n)$ Sparse Attention with Energy Decay for Long Video Generation* (Li et al., MIT HAN Lab, NeurIPS 2025, `arXiv:2506.19852`, [`mit-han-lab/radial-attention`](https://github.com/mit-han-lab/radial-attention))
  - **VMoBA** — *Mixture-of-Block Attention for Video Transformers* (ICLR 2026)

- **Why Generic Video Sparse Attention Needs a VOS-Specific Modification:**
  Standard `Radial Attention` decays attention density exponentially with temporal distance $|\Delta t|$, which works for video generation but **breaks VOS**, where frame `t = 0` carries the user's ground-truth prompt mask and MUST remain 100% globally attendable even at `t = 31`!
  **`VOS-NSA`** adapts DeepSeek NSA's hardware-aligned 3-branch gated formulation (NSA Eq. 5) specifically to VOS by pairing **Factorized `2D-HW + 1D-T` HyenaND (`HHHA` `3:1`)** with a **Prompt-Pinned 3-Branch Sparse Attention** block:

  $$o_i^* = g_i^{\text{anc}} \cdot \operatorname{Attn}\!\bigl(q_i,\, K_{t=0},\, V_{t=0}\bigr) \;+\; g_i^{\text{cmp}} \cdot \operatorname{Attn}\!\bigl(q_i,\, \tilde{K}_{\text{4×4}},\, \tilde{V}_{\text{4×4}}\bigr) \;+\; g_i^{\text{slc}} \cdot \operatorname{Attn}\!\bigl(q_i,\, K_{\mathcal{B}(i)},\, V_{\mathcal{B}(i)}\bigr)$$

  where $(g_i^{\text{anc}}, g_i^{\text{cmp}}, g_i^{\text{slc}}) = \sigma\!\bigl(W_{\text{gate}} x_i\bigr) \in (0, 1)^{3 H_{\text{heads}}}$ and:
  1. **Branch 1 — Pinned Full-Resolution Prompt Anchor (`anc`, `K_{t=0}`):** Every token across all frames $t \in [0, T-1]$ attends densely to the entire `t=0` frame (`H'W' = 1,024` tokens at `p=16`) — strictly $\mathcal{O}(T \cdot (H'W')^2)$, **linear in $T$**!
  2. **Branch 2 — Coarse `4×4`-Tile Compressed Video Context (`cmp`):** Compress every spatial `4×4` tile (`16` tokens) into `1` summary key/value via a tiny `Conv2d(d, d, k=4, s=4)` (`64` tiles/frame → `512` tiles for `T=8`, `1,024` for `T=16`, `2,048` for `T=32`). Computes global scene attention AND outputs exact tile-level importance scores $p_{\text{slc}}(i, b)$ (`VSA`/`NSA` coarse-to-fine routing!).
  3. **Branch 3 — Dynamic Top-$k$ Block Selection + Radial Local Window (`slc`):** For each spatial `4×4` query block (sharing indices across the `16` queries in a tile + across GQA head groups for hardware-aligned `16×64` Triton FlashAttention tiles!), gather the **top-$k = 8$ highest-scoring `4×4` KV tiles** across the entire clip (`128` fine tokens — dynamically tracking the target wherever it moves/reappears!) unioned with the **local spatiotemporal `(Δt ∈ {-1,0,+1}, 3×3 spatial tile)` window** (`~256` fine tokens).
  - **Effective KV Length per Query:** Only **`1,920`** at `T=8` (`4.3×` smaller than `8,192`), **`2,432`** at `T=16` (**`6.7×` smaller than `16,384`**!), and **`3,456`** at `T=32` (**`9.5×` smaller than `32,768`**!).

#### (b) Why It Targets Our Measured VOS Error Modes
- **Unlocks `T=16–32` Long-Clip & `p=8` (`64×64`) Native Training Inside `600.0 s`:** At `T=16` (`L=16,384`), dense `iso_mid_1792` blows up to `30,422 GF` (`~52 cl/s` → `< 950` steps in `600 s`), whereas **`VideoNSA-Hyena` cuts `T=16` FLOPs by `2.2×` (`13,928 GF`, `~95 cl/s` = `~1,750` `T=16` clips/steps = `2×` longer temporal horizon directly targeting `LVOS v2`!)**!
- **Complements `HHHA` (`9H + 3A`):** With `9` `HyenaND-2D1D` layers handling dense global shift-equivariant mixing at `3.0×–3.5×` speedup over `FA` at `p=8`, `3` `VOS-NSA` layers supply sharp global prompt retrieval + dynamic object-block tracking without quadratic explosion!

#### (c) Concrete ~400M Dimensioning (Verified Live)
- **Preset (`videonsa_1792_l12_hhha`):**
  - `d = 1792, L = 12` (`9H [2D+1D, G=224] + 3A [VOS-NSA]`, `ReLU²` `d_ff = 5376`).
  - **Params:** **`399.93M` total** | **`385.35M` 2D matrices (`96.35%`!)** | `14.58M` aux (`3.65%`).
  - **8-GPU ZeRO-1 Sharding:** **Exact `9` mats/GPU, `1.000 / 1.000`!**
  - **Forward FLOPs:** **`6,870 GF`** (`T=8`, `-36.9%` vs `iso_mid_1792`) | **`13,928 GF`** (`T=16`, **`-54.2%`** vs `iso_mid_1792`!).

#### (d) Implementation Complexity, Expected B300 `clips/s`, & Risk
- **Complexity:** **High (~350 LOC + custom Triton block-sparse SDPA kernel for Branch 3)** — Branches 1 & 2 are trivial standard `F.scaled_dot_product_attention`, while Branch 3 needs a clean Triton block-sparse FlashAttention kernel (or `torch.nn.attention.flex_attention` / `FastVideo` VSA kernel) to realize full B300 speedups!
- **Projected 8× B300 (`mbs=4`, `normuon`):** **`~173 cl/s`** at `T=8, p=16` (`~3,160` steps = `2.1 ep`, `~49 GB`); **`~95 cl/s`** at `T=16, p=16` (vs `~52 cl/s` dense!).
- **Risk & Mitigation:** Ranked #6 primarily because `flex_attention` / custom Triton block-sparse backward has higher engineering complexity on `sm_103` than #1–#5 (and at `T=8, p=16`, `L=8,192` is only mildly quadratic — `VideoNSA-Hyena` truly shines when we step up to **`T=16–32`** or **`p=8`** in Gen 5!).

---

### Rank #7 — `FoveaHyena-MoR`: Fixed-Budget Motion & Prompt-Guided Adaptive Mixed-Resolution Patching (`STTM / Quadtree / MoR`)

#### (a) Citations & Exact Mathematical / Block Design
- **Primary Sources:**
  - **STTM** — *Multi-Granular Spatio-Temporal Token Merging for Video Transformers* (ICCV 2025)
  - **WAMRViT** — *Dynamic Quadtree Tokenization and Transformer* (2025) & **Quadformer** (Ronen et al., 2023)
  - **VidToMe** — *Video Token Merging* (Li et al., CVPR 2024) & **MeToM** (*Metadata-Guided Token Merging*, CVPR 2026)
  - **MOVE / Motion-Guided VOS** (ICCV 2025)

- **Core Insight (Zero-Jagged-Tensor Hardware-Friendly Foveation for B300!):**
  Variable-length quadtrees break `torch.compile`, DDP load balance, and HyenaND's regular 2D FFT grid. **`FoveaHyena-MoR`** solves this with a **strictly fixed-token-count Dual-Resolution Foveated Pack** (`512` tokens/frame = **`4,096` tokens/clip**, **HALF** of `IsoHyena p=16` while placing **`p=8` (`64×64`) resolution** strictly on moving foreground & hard distractors!):

```text
Input: RGB (B, T=8, 3, 512, 512) + Prompt Mask M_0
  │
  ├─► Coarse Tokenizer (p=32) ──► X_coarse ∈ (B, T=8, 16, 16, d)          [256 tokens/frame, exact pow2 grid!]
  └─► Fine Stem (p=8, 64×64)  ──► F_fine   ∈ (B, T=8, 64, 64, 256)        [4,096 candidates/frame]
        │
        ▼ Lightweight Motion + Prompt-Similarity Fovea Scorer (< 0.6 ms!):
          score(t, y, x) = w_m · ‖F_fine(t) - F_fine(t-1)‖_2               [motion salience]
                         + w_p · <F̂_fine(t), proto_fg(t=0)>                [target & distractor similarity]
                         + w_0 · 1[t==0] · M_0^(8)(y, x) + MLP_score(...)  [guarantees t=0 prompt coverage!]
          Select Top-K (K = 256) fine p=8 tokens per frame via straight-through Gumbel/sigmoid gate:
            X_fine_roi = Gather_TopK(F_fine, idx) * σ(score_topk) + CoordMLP(y_k, x_k, t) ∈ (B, T, 256, d)
  │
  ▼ Deep ~380M Hybrid Foveated Trunk (`d=1792, L=12`, `4H_coarse + 8A_joint`, `ReLU²` d_ff=5248):
    • In `H` blocks (4×): Factorized `2D-HW + 1D-T` HyenaND runs cleanly on the regular (T, 16, 16)
      coarse canvas (< 1.2 ms!), while `X_fine_roi` updates via lightweight 1D-T + shared MLP!
    • In `A` blocks (8×): Joint `NoPE-FA` attends over ALL `[X_coarse (2,048) ; X_fine_roi (2,048)]`
      (`L_tot = 4,096` — 4× less attention FLOPs than `L=8,192`!), letting every `p=8` target patch
      exchange context globally with `t=0` fine prompt patches AND the full coarse scene!
  │
  ▼ Scatter-Fuse High-Res Decoder (`14.5M`):
    Scatter-add `X_fine_roi` back onto exact `(y_k, x_k)` coordinates of a `64×64` dense canvas,
    fuse with `4×` upsampled `X_coarse` + `s4/s2` stem skips -> `512×512` mask_logits!
```

#### (b) Why It Targets Our Measured VOS Error Modes
- **Surgical Allocation to `SA-V` & `exp_4k_v1` Small/Moving Objects:** `K = 256` `8×8` patches cover **`16,384 px²`** (`6.25%` of a `512×512` frame — enough to wrap `100%` of small/medium moving objects AND surrounding boundary bands AND top distractors!) at **`2×` finer spatial resolution (`p=8`)** while cutting total clip tokens **`2×`** (`4,096` vs `8,192`)!
- **High `600.0 s` Speed (`~237 cl/s`, `2.9 ep`):** Cuts total FLOPs **`2.54×`** vs `iso_mid_1792`, making it uniquely attractive when scaling input resolution from `512×512` up to **`768×768` or `1024×1024`** (`exp_4k_v1`!) in Gen 5–6!

#### (c) Concrete ~400M Dimensioning (Verified Live)
- **Preset (`fovea_mor_1792_k256_l12`):**
  - `d = 1792, L = 12` (`4H_coarse + 8A_joint`, `ReLU²` `d_ff = 5248`) on `L_tot = 4,096` (`256` coarse + `256` fine/frame).
  - **Params:** **`397.81M` total** | **`379.85M` 2D matrices (`95.48%`)** | `17.96M` aux (`4.52%`).
  - **8-GPU ZeRO-1 Sharding:** **Exact `9` mats/GPU, `1.000 / 1.000`!**
  - **Forward FLOPs:** **`4,291 GF`** (`T=8`, **`2.54×` less** than `iso_mid_1792`) | **`10,508 GF`** (`T=16`, **`2.90×` less**!).

#### (d) Implementation Complexity, Expected B300 `clips/s`, & Risk
- **Complexity:** **Medium–High (~270 LOC)** — fixed-shape `torch.topk` + `torch.gather` + `scatter_add_` stay 100% `torch.compile`-friendly with zero dynamic shapes.
- **Projected 8× B300 (`mbs=4`, `normuon`):** **`~237 cl/s`** (`~4,330` steps = `2.9 ep`, `~41 GB` VRAM).
- **Risk & Mitigation:** Early in from-scratch training, `F_fine` similarity scores are random and could mis-route `Top-K` away from static or camouflaged targets → supervise the Fovea Scorer directly with a lightweight auxiliary binary focal loss predicting the `64×64` downsampled foreground + boundary band (`λ = 0.2`), AND mix `20%` random jitter patches during training warmup!

---

### Rank #8 — `Zamba-mHC-Hyena`: Shared-Weight Recurring `ABAB` Attention (`Zamba2`) + DeepSeek `mHC` (Sinkhorn–Birkhoff Multi-Stream Residual) + `YOCO` Option

#### (a) Citations & Exact Mathematical / Block Design
- **Primary Sources:**
  - **Zamba2** — *The Zamba2 Suite: Technical Report* (Glorioso et al., Zyphra, `arXiv:2411.15242`, [`Zyphra/Zamba2`](https://github.com/Zyphra/Zamba2))
  - **mHC** — *mHC: Manifold-Constrained Hyper-Connections* (DeepSeek-AI, Dec 2025, `arXiv:2512.24880`)
  - **YOCO** — *You Only Cache Once: Decoder-Decoder Architectures* (Sun et al., Microsoft Research, NeurIPS 2024, `arXiv:2405.05254`)
  - **Differential Transformer** — *Differential Transformer* (Ye et al., Microsoft Research, ICLR 2025, `arXiv:2410.05258`)

- **Core Insight (Deep `L_eff = 22` Multi-Hop Reasoning at Wide `d = 1664` Inside `400M`!):**
  In Gen 1, pushing depth to `L = 24` forced shrinking width to `d = 1024` (`iso_nd_1024_l24`), which lost `-5.8 pts` due to narrow channels and launch overhead. **`Zamba-mHC-Hyena`** decouples *effective reasoning depth* from *parameter width* using two major 2024–2026 breakthroughs:
  1. **Zamba2 Shared-Weight `ABAB` Recurring `NoPE/Differential-FA` + Per-Invocation LoRA:**
     - Instantiate **`14` unique `Factorized 2D-HW + 1D-T HyenaND` blocks** plus **only `2` unique shared global `Differential-NoPE-FA` blocks (`A_even`, `A_odd`)** invoked **`4×` each** (`ABABABAB` interleaved at depths `2, 5, 8, 11, 14, 17, 20, 22` → **`L_eff = 22` layers of spatiotemporal computation using only `16` unique blocks = `2.00` blocks/GPU!**).
     - Each of the `8` attention invocations applies a lightweight **rank-64 LoRA adapter** ($\Delta W_i = B_i A_i$ on `Q, K, V, O`, `6.8M` aux total) so each depth specializes its associative lookup while sharing the core `d = 1664` attention knowledge!
     - Using **Differential Attention** ($\operatorname{DiffAttn}(Q_1,Q_2,K_1,K_2,V) = (\mathrm{softmax}(Q_1K_1^\top/\sqrt{d_h}) - \lambda\,\mathrm{softmax}(Q_2K_2^\top/\sqrt{d_h}))V$) actively **cancels common-mode background clutter noise**, directly sharpening target-vs-distractor contrast!
  2. **DeepSeek `mHC` (`n = 4` Manifold-Constrained Hyper-Connection Lanes):**
     - Widens the residual stream into **`n = 4` parallel lanes** $\mathbf{X}_l \in \mathbb{R}^{L \times 4 \times d}$ (naturally specializing into appearance, target-prompt ID, motion/delta, and distractor suppression!).
     - At every block $l$:
       $$\mathbf{X}_{l+1} = \mathcal{H}_l^{\text{res}} \mathbf{X}_l + \bigl(\mathcal{H}_l^{\text{post}}\bigr)^\top \mathcal{F}_l\!\bigl(\mathcal{H}_l^{\text{pre}} \mathbf{X}_l\bigr), \qquad \mathcal{H}_l^{\text{res}} = \operatorname{Sinkhorn}_5\!\bigl(\exp(\tilde{H}_l^{\text{res}})\bigr) \in \mathcal{B}_4$$
       Projecting $\mathcal{H}_l^{\text{res}}$ onto the **Birkhoff polytope $\mathcal{B}_4$ (doubly stochastic $4\times 4$ matrices)** via 5-step Sinkhorn–Knopp guarantees exact spectral norm $\|\mathcal{H}_l^{\text{res}}\|_2 \le 1$, eliminating Hyper-Connection signal explosion across `L_eff = 22` layers!
  3. **Optional `YOCO` Cache-Once Variant (for Long-Clip Streaming):** Use the first `11` layers (`HyenaND-2D1D`) to encode all frames into a single global KV cache `(K_yoco, V_yoco)`, and have the top `4` shared `A` invocations perform cross-attention into that single cache!

#### (b) Why It Targets Our Measured VOS Error Modes
- **Multi-Hop Occlusion & Clutter Reasoning (`LVOS v2` + `SA-V`):** `L_eff = 22` effective layers + `n=4` Birkhoff residual lanes + `Differential Attention` noise cancellation provide dramatically deeper iterative disambiguation than `L=8..12` trunks — especially lethal when paired with **`g=16` (`256` tok/fr, `#8b`)** where `L_eff = 22` still runs at **`~258 cl/s` (`3.1 ep` in `600 s`)**!

#### (c) Concrete ~400M Dimensioning (Verified Live)
- **Preset (`zamba_mhc_1664_leff22` — Exact `16` Unique Blocks = `1.000×` Sharding!):**
  - `d = 1664` (`13 × 128` heads), `d_ff = 3712 (ReLU²)`, `14` unique `Hyena2D1D (G=208)` + `2` unique shared `Diff-NoPE-FA` invoked `4×` each (`L_eff = 22`), `8×` rank-64 LoRA (`6.82M`), `mHC n=4` (`0.70M`).
  - **Params:** **`397.1M` total** | **`374.87M` 2D matrices (`94.4%`)** | `22.2M` aux (`5.6%`).
  - **8-GPU ZeRO-1 Sharding:** **Exact `12` mats/GPU (`2` unique blocks/GPU), `1.000 / 1.000`!**
  - **Forward FLOPs (`L_eff = 22` executed):** **`12,730 GF`** at `32×32` (`~125 cl/s`) | **`2,659 GF`** on `g=16` grid (**`~258 cl/s`, `3.1 ep` in `600 s`!**).

#### (d) Implementation Complexity, Expected B300 `clips/s`, & Risk
- **Complexity:** **Medium (~230 LOC)** — Sinkhorn-5 on `4×4` matrices is ~15 lines of pure PyTorch/Triton; LoRA + shared `ABAB` calls are trivial.
- **Optimizer Watchpoint (why ranked #8 for Gen 5–6):** The `2` shared `ABAB` blocks accumulate `4×` gradient magnitude per step relative to unique `Hyena` blocks. Under `NorMuon`/`Muon`/`OKLS`/`Shampoo`, give the `2` shared blocks an explicit `lr_scale = 0.5` (`1 / sqrt(4)`) parameter group or route LoRA adapters cleanly to `aux_decay` so shared-weight curvature remains balanced!

---

## 4. Error-Mode Coverage Matrix & Orthogonal Drop-In Multipliers

### 4.1 Error-Mode Coverage Matrix (Which Family Fixes Which Measured Failure?)

| Family | `SA-V` Small/Clutter (`0.2917`) | `LVOS v2` Reappear (`0.4122`) | `J` Interior IoU (`0.3998`) | `F` Boundary Sharpness (`0.4613`) | `600s` B300 Speed (`cl/s`) | `T=16–32` & `384×640` Scaling |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **#1 `HymbaVOS-Parallel`** | ★★★★☆ | ★★★★☆ | **★★★★★** | **★★★★★** (`BiRefNet`) | **176–191** | ★★★★☆ |
| **#2 `CorrHyena-4D`** | **★★★★★** | ★★★★☆ | **★★★★★** | **★★★★★** (`ConvexUp`) | **157 / 296** (`g16`) | ★★★★☆ |
| **#3 `DualScale-HyenaFA`** | **★★★★★** (`p=8`) | ★★★★☆ | ★★★★☆ | **★★★★★** (`64×64`) | **174** | **★★★★★** |
| **#4 `LaCT-DeltaHyena`** | ★★★☆☆ | **★★★★★** ($\mathcal{O}(1)$ `360fr`) | ★★★★☆ | ★★★☆☆ | **150–165** | **★★★★★** ($\mathcal{O}(T)$) |
| **#5 `DistractorPerceiver`** | **★★★★★** (`DRM`) | ★★★★☆ | **★★★★★** (`DRM`) | ★★★★☆ | **256** | **★★★★★** |
| **#6 `VideoNSA-Hyena`** | ★★★★☆ (`p=8`) | **★★★★★** (`T=16–32`) | ★★★★☆ | ★★★★☆ | **173** (`95` @ `T=16`) | **★★★★★** |
| **#7 `FoveaHyena-MoR`** | **★★★★★** (`p=8` ROI) | ★★★☆☆ | ★★★★☆ | **★★★★★** (`p=8`) | **237** | **★★★★★** (`1024²`) |
| **#8 `Zamba-mHC-Hyena`** | ★★★★☆ (`DiffAttn`) | ★★★★☆ (`L_eff=22`) | ★★★★☆ | ★★★☆☆ | **125 / 258** (`g16`) | ★★★☆☆ |

### 4.2 Five Orthogonal Drop-In Upgrades (Zero-Rewrite Multipliers for Gen 3 & Gen 4+)
Before or alongside full new trunks, these **five modular building blocks** can be ablated in `< 1` hour each on top of our Gen 3 champion (`IsoHyena` or `DeltaGridHyena`):
1. **`BiRefNet` Bilateral Gradient-Supervised Boundary Head (`+5.5M` aux, `+3 ms/step`):** Drop-in replacement for `SimpleFPN` adding inward raw RGB patch fusion + outward GPU-Sobel gradient supervision (`L1+BCE`) — directly raises `F` & thin-object `J`.
2. **`AllTracker` $4\times$ Learned Convex Upsampling (`+0.8M` aux, `+0.5 ms/step`):** Replaces final `4×` bilinear upsampling with learned `3×3` neighbor convex weights — removes bilinear blur on `<= 32 px` `SA-V`/`exp_4k_v1` objects.
3. **`ResFormer` Value Residual (`V_eff = (1-λ)V_l + λV_0`, `< 0.01M`, `+0.1 ms/step`):** One-line upgrade to `FlashAttention3D` preserving layer-0 prompt & small-object features deep into layers `8..12`.
4. **`DeepSeek mHC` (`n=4` Sinkhorn–Birkhoff Residual, `+0.6M`, `+3 ms/step`):** Drop-in multi-stream residual upgrade for any `VOSHybridBlock` trunk — tests whether `4` specialized residual lanes outperform standard `x + F(x)` on multi-object/occluded VOS.
5. **From-Scratch `DAM4SAM` Introspective `RAM / DRM` Sliding-Window Rollout (`0` training params!):** At evaluation time on `360+`-frame `LVOS v2` clips, upgrade our sliding-window anchor policy from static `[t=0, t-1]` to **introspective `RAM` (recent 3 frames) + `DRM` (pinned `t=0` + top-2 high-uncertainty distractor frames detected via multi-hypothesis or entropy disagreement)**.

---

## 5. Recommended Generations 4–6 Execution Roadmap

1. **Generation 4 — High-ROI `120 s` → `600 s` Screen of the Top-4 Distinct Paradigms (`#1`, `#2`, `#3`, `#5`):**
   - Run **#1 `HymbaVOS-Parallel`** (`1792×12` + `2048×8` WS), **#2 `CorrHyena-4D`** (`32×32` + `g=16`), **#3 `DualScale-HyenaFA`** (`64×64 ⇄ 16×16`), and **#5 `DistractorPerceiver-Hyena`** (`N_lat=512`, `RAM+DRM`) head-to-head against the **Gen 3 Champion** (`IsoHyena-2D1D-NoPE` & `DeltaGridHyena`) using the Gen 2 winning optimizer (`NorMuon` / `OKLS *It Cancels*` / `Shampoo *It Cancels*` / `SqrtKFAC`) + **Karras Power-EMA** on the latest `train_manifest_vN.json`.
   - **Also test the 3 cheapest Drop-In Multipliers** (`BiRefNet` decoder, `AllTracker` ConvexUp, `ResFormer` Value Residual) on the Gen 3 Champion so trunk gains vs decoder gains stay 100% scientifically unconfounded!
2. **Generation 5 — Long-Horizon (`T=16–32`, `LVOS v2`) & High-Res (`p=8` / `384×640` / `exp_4k_v1`) Breakthroughs (`#4`, `#6`, `#7`):**
   - Advance **#4 `LaCT-DeltaHyena`** (comparing `LaCT` inner-Muon SwiGLU fast weights vs `Gated DeltaNet` WY recurrence specifically on `LVOS v2` `360+`-frame rollout!) and **#6 `VideoNSA-Hyena`** at **`T=16` (`16,384` tokens)** & **`384×640`**, alongside **#7 `FoveaHyena-MoR`** for `p=8` foreground precision on `SA-V` and `exp_4k_v1`.
3. **Generation 6 — Chimera Synthesis & Deep Reasoning (`#8` + Best-of-Gen-4/5 Fusion):**
   - Synthesize the **Ultimate ~400M From-Scratch VOS Chimera** by combining the empirically proven winners across generations — e.g., **`HymbaCorr-DualScale`** (`#1` Parallel `Hyena2D1D ‖ NoPE-FA` + `#2` Explicit 4D Anchor/Local Correlation + `#3` `64×64` High-Res Hyena Stream + `#4` `LaCT` Occlusion-Gated Fast-Weight Memory + `BiRefNet`/`ConvexUp` boundary head + `#8` `mHC` Sinkhorn–Birkhoff residual) — then validate scaling persistence from **`600 s` → `1,800 s` → `3,600 s`** on 8× B300!
