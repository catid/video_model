# ~400M Hybrid NVIDIA-Mixer (`HyenaND`) + FlashAttention VOS Architecture Survey & Multi-Generation Roadmap

**Author:** `vos-arch-researcher`  
**Workspace:** `/home/catid/second`  
**Companion Specs (100% Aligned):** [vos_repo_and_data.md](file:///home/catid/second/docs/vos_repo_and_data.md) (`#180`, sVOS data & frozen val contract) · [nvidia_mixer_spec.md](file:///home/catid/second/docs/nvidia_mixer_spec.md) (`#183`, `HyenaND3D` / `FlashAttention3D` exact math, B300 Triton 3D FFT-Conv, & 4-group aux optimizer spec)  
**Target Hardware:** `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e/GPU, NV18 NVLink `~1.91 TB/s` bidir, `256` Xeon CPUs, `2.0 TiB` RAM)  
**Canonical Protocol:** Fixed **`600.0 s` (10 min)** active 8× B300 training wall-clock budget (step-calibrated so every model×optimizer finishes 100% of its LR schedule at `≤ 600.0 s`), fair B300 kernel/data optimization for every option, per-family HP tuning (`lr`, `aux_lr`, `wd`, `siren_lr`), bias-corrected multi-decay **Model Weight EMA**, and frozen video-disjoint validation (**$\mathcal{J}\&\mathcal{F}$** on `val_videos.json` per [vos_repo_and_data.md](file:///home/catid/second/docs/vos_repo_and_data.md)).  
**Standing Constraints (`autolabel_video/AGENTS.md`):** Train **from scratch** at `~400M ± 5%` (`380M–420M`) parameters; **zero** `SAM 2.1` or `DINOv3` pretrained weights; strict `valid_frame_mask` & `ignore_pixel_mask` handling so `train_v2` `positive_supervision_gaps` (`41.7%` visibly present ignored masks) never inject false-negative gradients.

---

## 1. Executive Summary & Architectural Thesis

Designing the optimal **`~400M` Video Object Segmentation (VOS)** model on 8× NVIDIA B300 sits at the intersection of **three structural discoveries**:

1. **What NVIDIA's `arXiv:2607.19378v3` Layer Actually Is (`HyenaND` + `nSubQ`):**
   - Unlike 1D recurrent SSMs (Mamba/Mamba-2), which force 3D video grids `(T, H, W)` into ad-hoc 1D raster scan orders that destroy spatial geometry and double compute for bidirectionality, **HyenaND** is a **natively multi-dimensional, global, input-dependent long convolution** operating directly on `(T, H, W)` via fused $N$-D FFT (`nSubQ`) in $\mathcal{O}(L \log L)$ time:
     $$\mathbf{y} = \operatorname{RMSNorm}\!\Bigl(\operatorname{Sigmoid}(\mathbf{v}) \odot \bigl(K(\mathbf{x}) \ast \operatorname{RMSNorm}(\ell_2(\mathbf{q}) \odot \operatorname{SiLU}(\mathbf{k}))\bigr)\Bigr)$$
   - The continuous $N$-D kernel $K_i(\mathbf{x}) = M_c(\mathbf{c}_i) \odot f_\theta(\mathbf{c}_i;\, z(\mathbf{x}))$ combines a joint $N$-D **SIREN coordinate MLP** (with block-diagonal multi-frequency learnable $\boldsymbol{\omega}_0$), a **learnable per-axis Gaussian spatial mask** $M_c(\mathbf{r}) = \exp(-\frac{1}{2}\sum_d (r_d/\sigma_{d,c})^2)$, and **sample-level FiLM conditioning** driven by $R$ prepended **register tokens** $\{e_r\}$.
   - **Parameter Parity with FlashAttention:** HyenaND's four heavy 2D projections (`Wq, Wk, Wv, Wo` = $4 d^2$) exactly match Multi-Head FlashAttention ($4 d^2$), adding only `~2%–3%` overhead for SIREN, FiLM, short $3\times 3\times 3$ depthwise conv, and $\sigma_{d,c}$. Consequently, swapping HyenaND and FlashAttention at fixed `(d, L)` is **virtually iso-parameter** while cutting attention FLOPs by **`33%–45%` at `p=16`** (`8,192` tokens) and **`2.4×–4.5×` at `p=8`** (`32,768` tokens)!

2. **Why Hybrid `HyenaND + FlashAttention` Beats Both Pure Stacks for Dense VOS:**
   - Pure FlashAttention collapses quadratically at fine spatial patches (`p=4, p=8`, `32K–131K` tokens/clip), starving the high-resolution edge/small-object localization required for high contour accuracy **$\mathcal{F}$** (especially on `DAVIS17`, `MOSEv2`, and `exp_4k_v1` where `44.85%` of objects are `≤ 32 px`).
   - Pure HyenaND excels at native 3D geometric propagation and global low/high-frequency spatial filtering at $\mathcal{O}(L \log L)$, but sample-level FiLM conditioning is coarser than FlashAttention's per-token $\mathbf{QK}^\top$ associative retrieval for **cross-frame object identity disambiguation under heavy clutter & distractors** (`MOSEv2`, `LVOS v2`, `train_v2` `sports_crowd_action` averaging `26.7` objects/frame).
   - **Empirical Precedent (`arXiv:2607.19378v3` §5.3 & §5.5):**
     - On 2D Vision (ImageNet ViT-5-S, `22M`): **`(HA)×6` (`1:1`)** (`82.10%`) and **`(HHHA)×3` (`3:1`)** (`82.00%`) beat BOTH pure Attention (`81.80%`), pure HyenaND (`81.50%`), and larger bidirectional Mamba hybrids (`30M–34M`, `81.80%/81.00%`) while saving `~40%–51%` FLOPs at small patches.
     - On 3D Volumetric Segmentation (`PanTS`, `96³` ROI, 4-stage SwinUNETR): **`HHAA` (`0.7559` Dice) > `HAHA` (`0.7535`) > `HHHH` (`0.7510`) > `AAAA` (`0.7496`)** ($p = 5.7 \times 10^{-24}$), proving that **placing HyenaND in early high-resolution stages (`stride 4, 8`) and FlashAttention in deep semantic stages (`stride 16, 32`) aligns each operator with its exact compute-and-representation sweet spot!**

3. **B300 (`sm_103`) Hardware–Shape–Optimizer Co-Design Inside `600.0 s`:**
   - Our prior 8× B300 campaign ([env_and_benchmark.md](file:///home/catid/second/docs/env_and_benchmark.md), [d4096_architecture_plan.md](file:///home/catid/second/docs/d4096_architecture_plan.md)) proved two hard B300 laws:
     1. **Matrix Decomposition Bottleneck Peaks at `d ∈ [1024, 2048]` (`eigh/BF16 = 1,067×–1,927×`):** Fast GEMM-based matrix optimizers (`Muon`, `NorMuon`, `OKLS (*It Cancels*)`, `Shampoo (*It Cancels*)`) crush `AdamW` per token AND per wall-clock second when layer counts divide cleanly across `8` GPUs (`L ∈ {8, 16, 24}` → `1.00×` ZeRO-1 sharding balance!).
     2. **Wider-Shallower Shapes Harvest Higher B300 MFU:** Cutting layer count from `L=24 → L=16 → L=8` cuts per-layer memory-bound FFT/RMSNorm/residual launches by `1.5×–3×`, delivering substantially more clips and optimizer steps inside `600.0 s` — making an explicit **Width × Depth × Mixer:FA Ratio × MLP** sweep essential!
     3. **Non-Negotiable FFT Smoothness & Optimizer Partitioning:** Every 3D token grid `(T, H', W')` MUST have `2,3,5`-smooth padded dimensions (`2L_n = 2^a 3^b 5^c`, e.g., `512×512 → 32×32 → pad 64×64`, or native 16:9 `384×640 → 24×40 → pad 48×80`) to avoid `5×–10×` cuFFT Bluestein slowdowns; and **ONLY dense 2D projection matrices (`Wq, Wk, Wv, Wo, w1, [w3], w2`)** go to `Muon/NorMuon/OKLS/Shampoo`, while **SIREN kernel-MLPs, $\boldsymbol{\omega}_0$, FiLM heads, $\sigma_{d,c}$, short depthwise convs, registers, and conv stems/decoders** MUST route to Auxiliary `AdamW` with zero weight decay on frequencies/bandwidths/norms!

---

## 2. SOTA VOS & Hybrid Video Architecture Survey (2024–2026)

### 2.1 Modern VOS Paradigms & Lessons for Our ~400M Custom Dataset
| Lineage | Representative Models | Core Architectural Mechanism | Strengths for `autolabel_video` / Unified VOS | Failure Modes & What We Improve |
|---|---|---|---|---|
| **Promptable Streaming Memory VOS** | **SAM 2 / SAM 2.1** (2024–2025) | 4-stage **Hiera** (`[144,288,576,1152]`, blocks `[2,6,36,4]`, global attn at `[23,33,43]`) + FPN (`stride 4, 8` skips into mask decoder) + FIFO pixel memory bank (`dim=64`) + 4-token object pointers + cross-attention memory module + mask/IoU/occ heads (`20:1:1:1` Focal:Dice:IoU:Occ, `T=8` clips). | Scales to arbitrary video lengths (`LVOS v2` 360+ frames, `BURST` 1,171 frames); sharp edges via `stride 4/8` FPN skips. | Hiera's early stages use *windowed* attention (limited early receptive field); sequential unrolling reduces GPU parallelism during short-clip training. **Our upgrade (`Family 3`):** Replace Hiera's early windowed stages with global **2D-HyenaND**, and train parallel spatial encoding across `B×T`. |
| **Object-Centric Dual-Memory VOS** | **XMem** (2022), **DeAOT** (2022), **Cutie** (CVPR 2024 Highlight) | **Cutie** upgrades pixel-only memory matching with a compact **Object Memory** + **Query-Based Object Transformer** using **foreground–background masked cross-attention**, summarizing target identity top-down while reading fine edges bottom-up from pixel memory. | Dramatically lowers ID-switches in dense distractor clutter (`MOSEv2`, `train_v2` `sports_crowd_action` & `driving_traffic`). | ResNet/ConvNeXt CNN backbones cap global spatial context. **Our upgrade (`Family 3`):** Combine 2D-HyenaND encoder + SAM 2 pixel memory + Cutie's lightweight `3`-layer Object Transformer (`d=512`, `13.4M`). |
| **Plain Backbone + Lightweight Dense Decoder** | **ViTDet / SimpleFPN** (2022–2025), **DPT / DPNeXt** (2021–2026) | Non-hierarchical isotropic trunk tapping 4 intermediate depths (`L/4, L/2, 3L/4, L`), reassembled/upsampled with minimal conv/PixelShuffle skips + lightweight high-res stem skip for boundaries. | Maximizes backbone parameter share (`~93%`), trivially uniform `1.00×` 8-GPU sharding, fast `torch.compile` + CUDA Graphs. | Standard `p=16` isotropic ViT blurs `≤ 16 px` objects without a high-res skip stem. **Our upgrade (`Family 1`):** Inject a `2.4M` stride-2/4 ConvNeXt boundary stem + HyenaND enabling tractable `p=8` ablations! |
| **Encoder-Only Mask / Video Mask Transformers** | **Mask2Former** (2022), **EoMT** (CVPR 2025 Highlight), **VidEoMT** (CVPR 2026) | **EoMT** strips away heavy pixel & transformer decoders entirely: injects $Q$ learnable queries into the final $L_2$ blocks of a plain encoder, using **Mask Annealing** ($P_{\text{mask}}: 1 \to 0$) so test-time inference runs pure FlashAttention (`4×` faster). **VidEoMT** extends EoMT to online video via linear **query propagation + query fusion** (`5×–10×` faster, `160 FPS`). | Puts **`~95%`** of our `400M` params into the core spatiotemporal trunk; zero separate tracker; unifies prompted VOS + multi-object VIS. | Native EoMT queries only interact via attention. **Our novel co-design (`Family 4`):** Feed Stage-B object queries directly into **HyenaND's FiLM kernel generator**, conditioning the 3D long convolution kernel on the tracked target objects! |
| **Hybrid Subquadratic + Attention Backbones** | **HyenaND** (`2607.19378v3`), **MambaVision** (CVPR 2025), **Nemotron-H** (2025), **Jamba** (2024), **Zamba2** (2024), **VideoMamba** (2024) | Interleaving $\mathcal{O}(L)$ / $\mathcal{O}(L \log L)$ mixers with sparse global FlashAttention (`7:1` Jamba, `~12:1` / `8%` FA Nemotron-H, `1:1` back-loaded MambaVision, `3:1`/`1:1`/`HHAA` HyenaND). | Breaks attention's quadratic token wall while preserving exact $\mathbf{QK}^\top$ associative recall and multi-hop object tracking. | 1D Mamba hybrids require dual forward/backward scans + rasterization (`+36%–55%` more params in Table 3 of `2607.19378`). **HyenaND** operates natively in 2D/3D with exact `4d²` parameter parity! |

### 2.2 Hybrid Placement & Ratio Laws Across Literature (Synthesized for 3D Video)
Cross-referencing **HyenaND (`2607.19378v3`)**, **MambaVision (CVPR 2025)**, **Nemotron-H (NVIDIA 2025)**, and **Jamba/Zamba**:
1. **Rule 1 — Never put Attention FIRST, put Mixer FIRST:** Both Nemotron-H (always starts with Mamba-2, ends with FFN) and HyenaND (`PanTS` `HHAA > HAHA > HHHH > AAAA`; ImageNet `(HHHA)×3`) confirm that early layers benefit most from **local-to-global convolutional/subquadratic spatial filtering**, whereas **late/deep layers** need **FlashAttention** for semantic grouping and object-level associative retrieval (Appendix C.5 of `2607.19378` explicitly explains why: raw pixel/early-patch tokens have low information-to-token density where $\mathbf{QK}^\top$ retrieval struggles, whereas deep semantic tokens are information-dense!).
2. **Rule 2 — Resolution-Aligned Hierarchy (`HHAA`) vs Uniform Interleaving (`3:1`, `7:1`):**
   - In **hierarchical pyramids (`Family 2`)**, deploy **100% 3D HyenaND at Stages 1–2 (`stride 4, 8`, `32K–131K` tokens)** where FA is prohibitively expensive, **Hybrid `3:1` or back-loaded `1:1` at Stage 3 (`stride 16`, `8,192` tokens)**, and **100% Global 3D-RoPE FA at Stage 4 (`stride 32`, `2,048` tokens)** where FA costs `< 0.2 ms`!
   - In **isotropic trunks (`Family 1 & 5`)**, test the full Pareto frontier of ratios at exact iso-parameter: **`all-HyenaND (1:0)`**, **`7:1`** (`12.5%` FA, Nemotron-H/Jamba regime), **`5:1`** (`16.7%` FA), **`3:1`** (`25%` FA — **HyenaND paper front-runner**), **`1:1`** (`50%` FA), **`back-loaded H×12→A×4`** (MambaVision regime), and **`all-FA (0:1)`** control!
3. **Rule 3 — 3D Positional Geometry (`3D-RoPE / VideoRoPE` vs `NoPE`):**
   - Standard 1D flattened RoPE induces severe temporal aliasing and spatial asymmetry across `(T, H, W)`. For all 3D FlashAttention blocks, adopt **3D-RoPE (MRoPE / VideoRoPE style)**: partition `head_dim = 128` into `(d_t, d_h, d_w) = (32, 48, 48)` (or `(24, 52, 52)` with **Low-Frequency Temporal Allocation** and diagonal spatial symmetry so temporal positions don't collide across long strides).
   - **High-value Gen 3 ablation inspired by Nemotron-H:** Because HyenaND's SIREN kernel explicitly evaluates on normalized 3D coordinates $\mathbf{c}_i \in [-1, 1]^3$ and injects continuous relative geometry at every HyenaND block, test **NoPE on the sparse FA blocks** vs **3D-RoPE on FA blocks** — if NoPE matches 3D-RoPE, it removes QK-RoPE kernel overhead and improves length extrapolation from `T=8` training to `T=16/32` test clips!
4. **Rule 4 — Temporal Causality vs Bidirectionality:**
   - **Clip-Parallel Bidirectional 3D (`Families 1, 2, 4, 5`):** Uses **symmetric 3D Gaussian masking** $M_c(\mathbf{r})$ along `(t, y, x)` (exact `2607.19378` Eq. 7, with anisotropic $\sigma_{t,c}$ initialized wider than $\sigma_{h,c}, \sigma_{w,c}$ since $T=8 \ll H'=32$). At inference on long videos (`> T` frames), run **overlapping sliding-window clip propagation** (e.g., `T=8` window with `2`-frame overlap seeding the next window's prompt mask from the previous window's confident predicted mask + pinned `t=0` anchor frame!).
   - **Streaming Causal 3D / Memory Bank (`Family 3` + optional causal temporal mask ablation in Gen 3):** Enforces $\mathbf{1}[\Delta t \ge 0]$ along the temporal axis (or 2D spatial HyenaND + causal FA memory bank), eliminating future-frame lookahead and guaranteeing $\mathcal{O}(1)$ streaming latency for arbitrarily long `LVOS v2` (`360+` frames) and live camera feeds!

---

## 3. Dense VOS Training Best Practices & Optimizer–Architecture Co-Design

### 3.1 Composite Losses Tuned for Both $\mathcal{J}$ (Region mIoU) & $\mathcal{F}$ (Contour F1)
Per [vos_repo_and_data.md](file:///home/catid/second/docs/vos_repo_and_data.md) §3.3, all losses are computed in **FP32** over valid frames (`t ≥ 1` with `valid_frame_mask[b, t] == True`, weighted by `track_weight` and masked by `~ignore_pixel_mask`):

1. **Generation 1–2 Clean Baseline Loss (Fast, Zero-Tuning-Sensitivity, SAM 2 / Cutie Standard):**
   $$\mathcal{L}_{\text{base}} = \lambda_{\text{focal}}\,\mathcal{L}_{\text{Focal}}(\gamma{=}2,\alpha{=}0.25) + \lambda_{\text{bce}}\,\mathcal{L}_{\text{BCE}} + \lambda_{\text{dice}}\,\mathcal{L}_{\text{SoftDice}} + \lambda_{\text{occ}}\,\mathcal{L}_{\text{occ}} + \lambda_{t_0}\,\mathcal{L}_{t{=}0}$$
   - Default weights: `λ_focal = 5.0` (or SAM 2's `20:1` Focal:Dice when using `alpha=0.25` unnormalized sum — we normalize by foreground+hard pixels to keep gradient norms stable across object sizes!), `λ_bce = 1.0`, `λ_dice = 1.0`, `λ_occ = 0.5` *(strictly masked off whenever `occlusion_supervision_valid == False` on `train_v2` gaps!)*, `λ_t0 = 0.1` (light `t=0` prompt-mask reconstruction regularizer so early features stay pixel-aligned).
   - **Small-Object Dice Stabilizer:** Compute per-frame Dice with smooth $\epsilon = 1.0$ only on frames where $\sum Y > 0$ (or symmetric empty-target handling via `occ_logits`) so empty/occluded frames don't inject noisy `0/1` Dice gradients!
2. **Generation 3 Precision Upgrades (Directly Targeting $\mathcal{J}$ & $\mathcal{F}$):**
   - **Boundary / Edge-Weighted Loss (`+0.5` to `+1.5` pp $\mathcal{F}$):** Apply a lightweight morphological dilation–erosion band (`3×3` or `5×5` max-pool minus min-pool on GT mask $Y$, `< 0.1 ms` on GPU!) to create a boundary weight map $W_{\text{edge}} = 1 + 4 \cdot \mathbb{I}[\text{band}(Y)]$ multiplying BCE/Focal, OR add a differentiable Sobel/Laplacian gradient L1 loss on $\sigma(\hat{Y})$ vs $Y$. Directly sharpens thin structures (limbs, wires, distant vehicles, `exp_4k_v1` `≤ 16 px` drones/birds) without expensive CPU distance transforms!
   - **Lovász-Hinge Loss (`+0.3` to `+0.8` pp $\mathcal{J}$):** Direct convex surrogate of Jaccard IoU (Berman et al.), activated in the second half of training (or cosine-ramped after warmup) to polish region overlap once coarse localization converges.
   - **Multi-Depth Deep Supervision:** Attach lightweight `1×1` mask heads at intermediate depths `L/2` (`weight 0.2`) and `3L/4` (`weight 0.3`) to accelerate gradient flow into early 3D HyenaND SIREN kernels inside our short `600.0 s` wall-clock window!
   - **IoU Confidence Head (`SAM 2` style, `L1` weight `0.5`):** Predicts expected mask IoU per frame, useful both as an auxiliary self-calibration signal and for selecting high-confidence frames to write into `Family 3`'s memory bank!

### 3.2 Resolution (`H×W`), Clip Length (`T`), Patch Size (`p`), & FFT Smoothness Trade-Offs
On 8× B300 (`268.6 GiB` HBM3e/GPU), **3D HyenaND zero-pads every axis by $L_n - 1 \to 2 L_n$ for linear (non-circular) convolution** (`2607.19378` App. A.3 & B.1), inflating the real FFT tensor by $2^3 = 8\times$ and requiring **pure `2,3,5`-smooth FFT dimensions** (`2^a 3^b 5^c`) for peak cuFFT / `nSubQ` throughput:

| Regime | Resolution `(H×W)` | Clip `T` | Patch `p` | 3D Token Grid `(T, H', W')` | `N_tok` | Padded 3D FFT Grid `(2T, 2H', 2W')` | Smoothness (`2^a 3^b 5^c`) | Best Use Case |
|---|---:|---:|---:|---|---:|---|---|---|
| **Gen 1–2 Canonical** | **`512×512`** | **`8`** | **`16`** | `(8, 32, 32)` | **`8,192`** | **`(16, 64, 64)`** | **Pure Power-of-2 (`2⁴, 2⁶, 2⁶`)** | **Default `600 s` tournament anchor** (matches `vos_cache/` pre-resized shards, max B300 MFU). |
| **Native 16:9 Aspect** | **`384×640`** | `8` | `16` | `(8, 24, 40)` | `7,680` | **`(16, 48, 80)`** | **5-smooth (`2⁴, 2⁴·3, 2⁴·5`)** | Zero distortion on 16:9 `train_v2`/`DAVIS`/`MOSEv2` clips; `6%` fewer tokens than `512²`. |
| **Long Temporal Context** | `512×512` | **`16`** | `16` | `(16, 32, 32)` | `16,384` | **`(32, 64, 64)`** | **Pure Power-of-2** | Gen 3 ablation targeting `LVOS v2` long-term reappearance & `Δ_temporal` decay! |
| **High-Res Fine Patch** | `512×512` | `8` | **`8`** | `(8, 64, 64)` | **`32,768`** | **`(16, 128, 128)`** | **Pure Power-of-2** | Gen 3 ablation showcasing HyenaND's **`2.4×–4.5×` FLOP advantage** over pure FA & boosting `exp_4k_v1` small objects! |
| **High-Res 16:9** | **`512×768`** | `8` | `16` | `(8, 32, 48)` | `12,288` | **`(16, 64, 96)`** | **3-smooth (`2⁴, 2⁶, 2⁵·3`)** | Gen 4 high-res fine-tuning / boundary polish. |
| **Avoid (Anti-Pattern!)** | `480×854` | `8` | `16` | `(8, 30, 53)` | `12,720` | `(16, 60, 106)` | **Prime factor `53`!!** | **NEVER USE** — triggers slow Bluestein FFT fallback (`5×–10×` slower FFT!). |

### 3.3 Video Augmentations, Sampling & Weight EMA
- **Clip-Consistent Geometric Augmentations:** Random resized crop (`scale ∈ [0.5, 1.0]`, aspect `[0.8, 1.25]`, strictly enforcing target mask remains visible with `≥ 64 px` at `t=0`!), random horizontal flip (`p=0.5`), mild affine/rotation (`±10°`), and random temporal stride `s ∈ {1, 2, 3, 4}` + **50% temporal reversal** (SAM 2 recipe — doubles effective motion diversity!).
- **Photometric & Robustness Augmentations:** Clip-consistent color jitter (`brightness/contrast/saturation 0.2, hue 0.05`) + mild per-frame brightness flicker (`±5%`) + random Gaussian blur (`p=0.15`) to simulate motion blur / night clips (`adverse_night_3d`).
- **Prompt Mask Jitter (`t=0`, Critical for Sliding-Window & Long-Video Stability!):** With probability `0.5`, apply random 1–3 px morphological dilation/erosion or elastic boundary perturbation to the `t=0` input `prompt_mask` (while keeping the supervision GT exact!). Prevents models from overfitting to razor-perfect GT prompts when propagating across sliding windows at test time.
- **Balanced Domain Sampling (`train_manifest_v0` → `vN`):** Follow [vos_repo_and_data.md](file:///home/catid/second/docs/vos_repo_and_data.md) §7 (`50% SA-V` [2:1 manual:auto], `20% MOSEv2`, `15% LV-VIS`, `8% PVSG`, `5% BURST`, `2% DAVIS17`, smoothly blending in `train_v2`, `exp_4k_v1`, and `synth_prototype_100` on `v1+` hourly syncs).
- **Multi-Decay Bias-Corrected Model Weight EMA:** Track `ema_decays = (0.985, 0.99, 0.995)` with accelerated warmup `(1 + t) / (5 + t)` (reaches `0.985` at step `262`, `0.99` at step `396` — critical for `~3,500–5,500`-step `600 s` runs; updated via our existing fused Triton multi-decay EMA at `< 1.2 ms/step`!).

### 3.4 Optimizer Sensitivity & Exact Parameter Partitioning for Hybrid `HyenaND + FA`
Empirical 2025–2026 findings on scaling matrix/spectral optimizers (`Muon`, `NorMuon`, `OKLS`, `Shampoo`) across hybrid SSM/Conv+Attention models reveal a **critical stability rule**: matrix orthogonalization / Kronecker whitening dramatically accelerates **dense 2D projections**, but **destabilizes** small depthwise convolutions, continuous coordinate MLPs (SIREN), frequency scales, and zero-initialized conditioning heads!

We enforce the exact **5-Group `ParameterPartition` Contract** harmonized with [nvidia_mixer_spec.md](file:///home/catid/second/docs/nvidia_mixer_spec.md) §6 (`hyena_param_group_tags()`) across EVERY architecture family:

| Parameter Group | Exact Modules Included | Share of 400M | Optimizer Destination | `weight_decay` | LR Policy | Technical Rationale |
|---|---|---:|---|---:|---|---|
| **1. `matrix_params`** *(2D Dense Trunk)* | **BOTH `HyenaND3D` & `FlashAttention3D` blocks:** separate `wq, wk, wv, wo` + MLP `w1, [w3], w2` (+ `Family 3` Memory Attn `QKV/O/MLP`, excluding narrow `< 512` early pyramid stages) | **`89.5%–94.6%`** (`349M–375M`) | **Tournament Optimizer** (`AdamW` / `Muon` / `NorMuon` / `OKLS *It Cancels*` / `OKLS CANS` / `Shampoo *It Cancels*` / `K-FAC *It Cancels*`), **ZeRO-1 sharded across 8× B300** via `build_sharding_plan()` | Global Matrix WD (`0.05–0.1`; AdamC `0.03` for OKLS) | `1.0 × matrix_lr` | Pure 2D dense GEMMs with **100% identical `(C, C)` & `(d_ff, C)` bucket shapes** across HyenaND and FA blocks → zero extra Newton–Schulz / Rational-Cholesky buckets & clean K-FAC hooks! |
| **2. `aux_siren_pos`** *(SIREN Coord Emb)* | `siren.pos_linear.weight` ($W_0 \in \mathbb{R}^{H_k \times 3}$) & `bias` ($\mathbf{b}_0$) | `< 0.01%` | **Aux `AdamW`** | **`0.0`** | **`aux_lr / (2π · ω₀_max)`** | Compensates for factoring $2\pi\omega_0^{\max}$ out of $W_0 \sim \mathcal{U}(-1/N, 1/N)$; **NEVER send to Muon/OKLS** (extreme `64×3` aspect destroys coordinate frequencies!). |
| **3. `aux_no_wd`** *(Freqs, Bandwidths, Block-Diag SIREN, Norms)* | `siren.hidden_linears` ($W_1, W_2$, block-diag $\rho=0.1$), `omega_0_scale` ($\mathbf{s}_\omega$), `mask.std_param` ($\sigma_{d,c}$), `ckconv.shortcut` ($\mathbf{s}$), `short_conv.weight` (`DWConv3d/2d`), all `RMSNorm`/QK-Norm/LayerScale/GRN/biases, `film_mlp` biases (`γ=1,β=0`), registers & EoMT queries | **`~1.0%`** (`~3–5M`) | **Aux `AdamW`** | **`0.0`** *(strictly zero!)* | `1.0 × aux_lr` | Muon/OKLS on `hidden_linears` destroys block-diagonal frequency isolation; WD on $\mathbf{s}_\omega$ collapses high-frequency edges; WD on $\sigma_{d,c}$ shrinks global receptive fields; WD on `film_mlp` output bias decays $\gamma \to 0$ and kills the kernel! |
| **4. `aux_film_wd`** *(FiLM Conditioning)* | `film_mlp[0, 2].weight` (identity-init `mlp[2].weight = 0`) | `< 0.3%` | **Aux `AdamW`** | **`5e-3`** *(dedicated mild WD!)* | `1.0 × aux_lr` | Verified NVIDIA ablation (`nvSubquadratic`): `wd=0` causes FiLM weight norms to explode (`~2.82`), full `0.1` kills input conditioning, **`5e-3`** is the exact stable optimum! |
| **5. `aux_decay`** *(Stem, Decoder, SIREN Readout)* | High-res Conv stem, Patchify/Patch-Merge convs, Prompt mask encoder, FPN/UNETR/PixelShuffle conv decoder, narrow pyramid stages (`C < 512`), Cutie small projs, **`siren.out_linear.weight`** ($W_{\text{out}}$, Wang-scaled $1/\sqrt{THW}$) | **`4.5%–9.5%`** (`18M–38M`) | **Aux `AdamW`** | `aux_wd` (`0.01–0.05`) | `1.0 × aux_lr` | **CRITICAL:** `siren.out_linear.weight` is Wang-scaled by $1/\sqrt{THW} \approx 1/128$ — Muon/OKLS produce $\mathcal{O}(1/\sqrt{d})$ steps independent of weight norm and would **blow up step-1 filter magnitude by ~100×**! |

**Expected Optimizer–Shape Interactions to Test in Generation 2:**
- **`NorMuon` (Neuron-wise Normalized Muon):** Adds `< 0.1 ms` row-wise RMS scaling after 5-step BF16 Newton–Schulz — **top hypothesis for dense VOS** because segmentation decoders & multi-frequency HyenaND channels exhibit highly non-uniform channel/neuron gradient norms (edge channels vs background channels), where vanilla Muon's uniform spectral norm can over-step quiet semantic channels while NorMuon restores per-neuron adaptivity!
- **`OKLS (*It Cancels*, k=8, exS, ortho, q_ref=40..50)`:** Two-sided Kronecker curvature whitening (`P_a N P_b`) excels on **wider shapes (`d ∈ [1280, 2048]`)** and **highly anisotropic dense-prediction gradients** (spatial patch correlation + strong foreground/background class imbalance!). At `L=8..16` on 8× B300, `okls_fast` adds only `~5–11 ms/step` (`< 8%` overhead vs `AdamW`!), giving `2.5×` faster decomposition than `OKLS CANS`.
- **`Shampoo (*It Cancels*)` & `K-FAC (*It Cancels*)`:** Clean second-order controls; note that for `K-FAC`, hooks attach cleanly to Tier 1's 2D `nn.Linear` layers in both HyenaND and FA blocks (`Wq, Wk, Wv, Wo, w1, [w3], w2`).

---

## 4. Five Distinct ~400M Hybrid `HyenaND + FA` VOS Architecture Families

All parameter budgets, 8-GPU ZeRO-1 sharding metrics (`distributed.py` LPT + L2 swap refinement), and forward GFLOPs below are **exact, Python-verified calculations** at the canonical `T=8`, `512×512` clip specification (`p=16 → N_tok=8,192`, padded 3D FFT `(16, 64, 64)`; plus `p=8 → N_tok=32,768`, padded `(16, 128, 128)`), strictly targeting **`400M ± 5%` (`380M–420M`)**.

*(HyenaND block convention 100% harmonized with [nvidia_mixer_spec.md](file:///home/catid/second/docs/nvidia_mixer_spec.md) §2–3 & `NVIDIA-BioNeMo/nvSubquadratic`: separate `wq, wk, wv, wo` = `4d²`; short `DWConv3d(k=3)` [or `DWConv2d(k=3)`] on `3d` channels; 3-layer block-diagonal learnable-$\omega_0$ SIREN [`J=3`, `H_k=64` (or `32/48` in narrow pyramid stages), `K_blk=8`, Wang $1/\sqrt{THW}$ readout scaling, `[\omega_0^{\min}, \omega_0^{\max}] = [2.7, 32.0]` at `32×32` scaled linearly per spatial stage]; identity-init 2-layer FiLM MLP [`d_film=64`] conditioned on `patch_mean` + `t=0` foreground prompt summary $\mathbf{z}_{\text{fg}}$ (`film_mode="external"`); block-aligned per-axis Gaussian mask with anisotropic `init_extent=(2.0, 1.0, 1.0)`; algebraic `shortcut` $\mathbf{s}$; inner+outer RMSNorms. On B300 `sm_103`, `H, W <= 32` stages dispatch to the zero-cuFFT single-CTA 16 KB Matrix-DFT + fused temporal Triton 3D FFT-Conv; `H, W > 32` stages dispatch to cuFFT 2D RFFT + fused temporal Triton DFT. All `FlashAttention3D` blocks use `head_dim=128`, per-head RMSNorm QK-Norm, and asymmetric 3D-RoPE `(d_T=32, d_H=48, d_W=48)`.)*

---

### Family 1 — `IsoHyena-FPN`: Isotropic 3D Hybrid Trunk + High-Res Boundary Skip Decoder (`ViTDet / SimpleFPN / DPT-Lite`)

**Core Idea:** Put `~94%` of capacity into a uniform-width 3D spatiotemporal trunk interleaving 3D HyenaND (`H`) and global 3D-RoPE FlashAttention (`A`), paired with a lightweight parallel **stride-2/4 ConvNeXt boundary stem** and **4-tap DPT-Lite / SimpleFPN pixel decoder** so coarse `p=16` (or fine `p=8`) trunk tokens produce razor-sharp full-resolution boundaries.

```text
Input: RGB (B, T=8, 3, 512, 512) + Prompt Mask t=0 (B, 1, 512, 512)
  ├─► [High-Res ConvNeXt Stem: 2.4M] ──► Skip F_s2 (H/2, W/2, 64) & F_s4 (H/4, W/4, 128)
  └─► [Patchify p=16 + Prompt Mask Encoder: 2.1M] ──► (B, 8, 32, 32, d=1408) + R=8 Registers
        ▼
  [L=16 Isotropic 3D Hybrid Blocks @ d=1408, d_ff=3584 SwiGLU (3:1 = (H-H-H-A)×4)]
        │  taps at layers {4, 8, 12, 16}
        ▼
  [SimpleFPN / DPT-Lite Multi-Scale Decoder: 16.5M]
    • Reassemble 4 trunk taps → stride-16 (256ch) → PixelShuffle/ConvTranspose → stride-8 → stride-4
    • Fuse High-Res Stem Skips (F_s4, F_s2) + Prompt-Aligned Gate
        ▼
  Mask Logits (B, 8, 1, 512, 512) + Presence Head occ_logits (B, 8, 1)
```

- **Anchor Preset (`Iso-BAL-1408`, `3:1`, SwiGLU):** `d=1408` (`11 × 128` heads), `L=16`, `d_ff=3584`, `12` `HyenaND3D` + `4` `FlashAttention3D` blocks.
  - **Exact Parameter Breakdown (aligned to `H_k=64, J=3, d_film=64`):**
    - Trunk 2D Matrices (`112` mats: `64 × [1408,1408]`, `32 × [3584,1408]`, `16 × [1408,3584]`): **`369.10M` (`93.6%`)**
    - Trunk HyenaND/FA Aux (`12×` SIREN/FiLM/DWConv3d/$\sigma$/shortcut/norms + `4×` QK-norm + registers): **`4.11M` (`1.0%`)**
    - High-Res Boundary Stem (`2.4M`) + Patch/Prompt Encoder (`2.1M`) + SimpleFPN Skip Decoder (`16.5M`): **`21.00M` (`5.3%`)**
    - **Total:** **`394.21M`** *(alternative power-of-2-friendly `Iso-BAL-1280`: `d=1280, L=16, d_ff=4352` → **`397.02M`**!)*
  - **8-GPU B300 Sharding:** Exact **`2` full layers (`14` matrices) per GPU** → **`1.00×` cubic / `1.00×` numel imbalance**!
  - **Compute & Memory (`T=8, 512×512`):**
    - `p=16` (`8,192` tok, exact `(16, 64, 64)` single-CTA Triton Matrix-DFT!): **`~7,860 GFLOP/clip` fwd** (`6,047` lin + `1,512` FA + `~301` HyenaND3D core) — **`-35.0%` fewer FLOPs than `all-FA` (`12,095 GF`)**!
    - `p=8` (`32,768` tok, `(16, 128, 128)` cuFFT-2D + Triton temporal DFT): **`~49,700 GFLOP/clip` fwd** — **`2.43×` fewer FLOPs than `all-FA` (`120,946 GF`)**!
    - Est. VRAM (`B_micro=4` clips/GPU, `B_global=32 = 256 frames/step`): **`~34–48 GiB / 268.6 GiB`** (`< 18%` HBM3e; Axis-Decomposed Triton 3D FFT-Conv eliminates the `8×` zero-padded HBM tensor!).
    - Est. `600.0 s` Budget (`B_global=32`, `~110–135 ms/step`): **`~4,400–5,350` steps = `140K–171K` clips (`1.12M–1.37M` frames)**!

---

### Family 2 — `PyraHyena-UNETR`: Hierarchical 4-Stage Pyramid Hybrid (`HHAA` / `MambaVision` / `SAM 2 Hiera` Paradigm)

**Core Idea:** Directly implements the **#1 empirical volumetric segmentation winner of `arXiv:2607.19378v3` Table 4 (`HHAA > HAHA > HHHH > AAAA`, $p = 5.7 \times 10^{-24}$)** merged with **SAM 2 Hiera** and **MambaVision (CVPR 2025)**. Uses **100% 3D HyenaND** at ultra-high spatial resolution (`stride 4 = 131K tokens` and `stride 8 = 32K tokens`, where FlashAttention OOMs and costs `65×` more FLOPs!), transitions to hybrid `HyenaND + 3D-FA` at `stride 16` (`8,192` tokens), and concentrates heavy **100% Global 3D-RoPE FlashAttention** at `stride 32` (`2,048` tokens, essentially free on B300!) with a native **4-scale U-Net / FPN decoder**.

| Stage | Resolution (`T=8, 512²`) | `N_tok` | Padded 3D FFT | `PyraHyena-B` *(Recommended — `1.00×` Sharding!)* | `PyraHyena-A` *(Wider Early Stages)* | Operator & Rationale |
|---|---|---:|---|---|---|---|
| **Stage 1** | `8 × 128 × 128` (`s=4`) | **`131,072`** | `(16, 256, 256)` (`ω₀:[10.6,128]`) | `C=192, L=2, d_ff=576` (`1.35M`, `~360 GF`) | `C=256, L=2, d_ff=768` (`2.35M`, `~590 GF`) | **100% `HyenaND3D` (`H`)**: Global stride-4 receptive field for `≤ 16 px` objects & crisp contours! *(FA would cost `26,388 GF`!)* |
| **Stage 2** | `8 × 64 × 64` (`s=8`) | **`32,768`** | `(16, 128, 128)` (`ω₀:[5.3,64]`) | `C=384, L=4, d_ff=1152` (`9.25M`, `~610 GF`) | `C=512, L=4, d_ff=1536` (`16.24M`, `~1,040 GF`) | **100% `HyenaND3D` (`H`)**: Fast global spatiotemporal propagation across full frame & clip. |
| **Stage 3** | `8 × 32 × 32` (`s=16`) | `8,192` | `(16, 64, 64)` (`ω₀:[2.7,32]`) | `C=768, L=16, d_ff=2304` (`129.03M`, `~3,760 GF`) | `C=1024, L=12, d_ff=2816` (`162.75M`, `~3,530 GF`) | **Hybrid (`B`: back-loaded `8H→8A` MambaVision or `12H:4A` or pure `16A` PanTS `HHAA`; `A`: `3:1` `9H:3A`)**: Single-CTA Triton Matrix-DFT! |
| **Stage 4** | `8 × 16 × 16` (`s=32`) | `2,048` | *(no FFT)* | `C=1536, L=8, d_ff=4096` (`226.52M`, `1,134 GF`) | `C=1536, L=8, d_ff=3584` (`207.64M`, `1,057 GF`) | **100% Global `FlashAttention3D` (`A`)**: Free (`2K` tokens!), max semantic & occlusion re-ID capacity at `d=1536`! |
| **Decoder** | `s32→16→8→4→2→1` | — | — | **U-Net / FPN Pixel Decoder** (`24.0M`) | **U-Net / FPN Pixel Decoder** (`24.0M`) | Native multi-scale skip fusion from all 4 stages + `t=0` prompt injection at `s=4` & `s=16`. |
| **TOTAL** | — | — | — | **`390.15M`**, **`~5,864 GF` Enc Fwd** | **`412.99M`**, **`~6,217 GF` Enc Fwd** | **`PyraHyena-B` is `25%` LESS FLOPs than `Iso-BAL-1408 p=16` while natively modeling `stride 4`!!** |

- **Why `PyraHyena-B` (`390.15M`) Is Our #1 Overall VOS Contender:**
  1. **Perfect `1.00× / 1.00×` 8-GPU ZeRO-1 Sharding:** Stage 3 has `L=16` (`2` layers/GPU @ `d=768`), Stage 4 has `L=8` (`1` layer/GPU @ `d=1536`) → **exact `21` large 2D matrices per GPU (`349.18M` = `89.5%` of params in `matrix_params`)**, while small Stages 1–2 (`10.60M`) + U-Net decoder (`24.0M`) run cleanly in Auxiliary `AdamW`!
  2. **Unbeatable FLOP-to-Resolution Ratio:** Only **`6,059 GFLOP/clip`** encoder forward (`~6,600 GF` incl. U-Net decoder) — **`2.0×` fewer FLOPs than `all-FA p=16`**, yet it maintains **full-clip global 3D features all the way down to `128×128` (`stride 4`)**!
  3. **B300 HBM Watchpoint (Stage 1 FFT):** At `stride 4`, padded 3D FFT `(16, 256, 256)` on `C=192` is `16 × 256 × 129 × 192 × 8 B ≈ 0.81 GiB` per clip — with `B_micro=4` that's `3.25 GiB` transient workspace (`< 2%` of B300 HBM3e; apply activation checkpointing only to Stage 1's 2 FFT blocks if pushing `B_micro ≥ 8` or `T=16`).
  4. **Est. `600.0 s` Budget (`B_global=32`, `~105–130 ms/step`):** **`~4,500–5,600` steps = `144K–179K` clips**!

---

### Family 3 — `StreamHyena-Mem`: Streaming Causal Memory-Bank Hybrid (`SAM 2 + Cutie` Paradigm)

**Core Idea:** Built specifically for **long-horizon, arbitrary-length streaming VOS** (`LVOS v2` `360+` frames, `BURST` `1,171` frames, real-time online camera tracking) where clip-parallel 3D models must resort to sliding windows. Decouples **2D spatial encoding** (batched across all `B×T` frames in parallel using fast **2D-HyenaND**, which needs only $2^2 = 4\times$ FFT padding instead of 3D's $8\times$!) from a **causal FlashAttention Pixel + Cutie Object Memory Bank** that tracks targets across unlimited frames with $\mathcal{O}(1)$ constant memory.

```text
Per-Frame Parallel Path (all B×T frames batched together on B300!):
  RGB Frame I_t (512×512) ─► [2D-HyenaND+FA Spatial Encoder: d=1280, L=14 (10H+4A), 293.5M]
                                   │ (multi-scale stride 4/8 skips + stride-16 F_t)
Sequential Causal Memory Path (t = 1 … T-1; FIFO Bank holds t=0 Prompt + last M=6 frames):
  Memory Bank {K_mem, V_mem, ObjMem S}
        │
        ├─► [4-Layer FA Memory Attention @ d=1024 (Self-Attn + Pixel-Mem Cross-Attn + SwiGLU): 68.2M]
        ├─► [3-Layer Cutie Object Transformer @ d=512 (Q=16 FG/BG Masked Cross-Attn): 13.4M]
        ▼
  [High-Res FPN Mask Decoder: 16.5M] (fuses s=4, s=8 skips + memory-read F_t + object queries)
        ▼
  Mask Logit M_t + IoU Score + Presence Logit ─► [Memory Encoder: 10.5M] ─► Write back to FIFO Bank!
```

- **Exact Parameter Breakdown (`StreamHyena-Mem`, aligned to `H_k=64, J=3, d_film=64`):**
  - **2D Spatial Encoder** (`d=1280, L=14 [10× 2D-HyenaND + 4× 2D-FA], d_ff=3584` + high-res skip stem `4.5M`): **`291.36M` (`72.9%`)**
  - **Temporal Memory Attention** (`d=1024, L=4`, `MemoryCrossAttention3D`: Spatial Self-FA + Memory Cross-FA + SwiGLU `d_ff=2816`): **`68.18M` (`17.0%`)**
  - **Cutie Query-Based Object Transformer** (`d=512, L=3`, `16` object/background queries w/ FG-BG masked cross-attn): **`13.37M` (`3.3%`)**
  - **Memory Encoder** (ConvNeXt downsampler fusing `(F_t, σ(M_t))` → memory KV): **`10.50M` (`2.6%`)**
  - **High-Res FPN Mask Decoder** (SAM 2-style upsampling with stride-4/8 encoder skips): **`16.50M` (`4.1%`)**
  - **Total:** **`399.91M`** *(Alternative hierarchical 2D encoder variant: 4-stage 2D-`HHAA` `[192,384,768,1280]` swapping cleanly at `~290M` in Gen 3!)*
- **8-GPU B300 Sharding:** `142` large 2D matrices (`98` enc + `44` mem-attn = `353.3M` = `87.9%` in Tier 1) → **`17–18` mats/GPU**, **`1.02×` cubic / `1.02×` numel imbalance**!
- **Compute & Latency (`T=8, 512×512, p=16`):**
  - **2D Spatial Encoder (`8` frames batched):** `5,003 GF` fwd (2D FFT padding `(64, 64)` is **half the VRAM** of 3D FFT!).
  - **Causal Memory Attention (`7` frames reading avg `4` mem frames):** `1,578 GF` fwd.
  - **Total Forward:** **`6,581 GFLOP/clip`** (second-lowest FLOPs overall, right behind `PyraHyena-B`!).
  - **Critical B300 Training Tip:** Unroll `t = 1..7` with **CUDA Graph / `torch.compile`** on the memory-attention block and use **scheduled sampling** (50% GT mask / 50% predicted mask written into the memory encoder during steps `0–50%`, ramping to 100% predicted mask in steps `50–100%`) so training matches test-time autoregressive rollout while eliminating early training instability!
  - **Unique Advantage:** Expected **#1 on `LVOS v2` (`360`-frame long-term reappearance) & lowest `Δ_temporal` drift**!

---

### Family 4 — `HyenaEoMT`: Encoder-Only / Query-Injected Hybrid Mask Transformer (`EoMT` CVPR 2025 + `VidEoMT` CVPR 2026 Paradigm)

**Core Idea:** Radical architectural minimalism — push **`94.8%` (`375.0M`)** of the `400M` parameter budget directly into a **single unified 3D `HyenaND + FA` backbone**, eliminating heavy pixel/memory decoders altogether, and introduce a **novel Query-Conditioned HyenaND FiLM** synergy:

1. **Stage A (`12` blocks, `9H + 3A` = `(HHHA)×3` @ `d=1408, d_ff=3584`):** Pure 3D spatiotemporal encoding of patch tokens `(8, 32, 32)` + `R=16` scene register tokens (`t=0` prompt mask embedded additively onto frame-0 patches).
2. **Stage B (`4` blocks, `1H + 3A` or `2H + 2A` @ `d=1408, d_ff=3584`):** Inject **`Q = 64` object/mask query tokens**:
   - **Query `0` (or `0..K-1` for $K$-object multiplexing):** Prompt-initialized by masked-average-pooling Stage-A's `t=0` features inside `prompt_mask` + a learnable prompt-slot embedding!
   - **Queries `K..63`:** Learnable **distractor/context object queries** (following Cutie/VidEoMT, giving visually similar clutter objects their own dedicated slots so they compete cleanly via softmax rather than bleeding into the target mask!).
   - **Joint Processing Synergy:**
     - In Stage B's **FlashAttention blocks**, `[patch_tokens, object_queries]` attend jointly (`N = 8,192 + 64 = 8,256` tokens) with **EoMT Mask Annealing** ($P_{\text{mask}}: 1.0 \to 0.0$ over the first 60% of `600 s` training) so final inference uses **100% unconstrained FlashAttention**!
     - In Stage B's **HyenaND block(s)**, the 3D FFT runs cleanly on the `(8, 32, 32)` patch grid while the **`Q` object queries pool into HyenaND's FiLM control vector $z(\mathbf{x})$** (`softmax` attention over `[registers, queries]`) — dynamically steering the 3D convolutional kernel toward the prompted object's motion and scale!
3. **Ultra-Lightweight Mask Head (`20.5M` total incl. stem):** `2`-stage PixelShuffle (`stride 16 → 8 → 4`) fused with a tiny `3.5M` stride-4 boundary skip → dense pixel embedding $\mathbf{F}_{\text{pix}} \in \mathbb{R}^{T \times H/4 \times W/4 \times 256}$, producing masks via simple **dot product** $\hat{Y}_k = \langle \operatorname{MLP}(\mathbf{q}_k),\, \mathbf{F}_{\text{pix}} \rangle$!
4. **Online Streaming Extension (`VidEoMT` style):** For `> 8`-frame evaluation, linearly project output queries $\mathbf{q}^{\text{out}}$ from window $w$ and fuse them with frame-agnostic queries to seed window $w+1$ with near-zero latency!

- **Exact Parameter Breakdown (`HyenaEoMT-1408`, aligned to `H_k=64, J=3, d_film=64`):**
  - Unified 16-Layer Backbone (`112` dense 2D mats `369.10M` + HyenaND/FA aux & `Q=64` queries `3.52M`): **`372.62M` (`94.8%` of total!)**
  - High-Res Skip Stem (`3.5M`) + Prompt Query Init (`2.5M`) + Ultra-Light PixelShuffle Neck (`14.5M`): **`20.50M` (`5.2%`)**
  - **Total:** **`393.12M`** *(Alternative deeper `HyenaEoMT-1280`: `d=1280, L=18 [12H+6A], d_ff=3584` → `390.2M`, `94.7%` backbone.)*
- **8-GPU B300 Sharding (`L=16`):** Exact **`2` layers (`14` matrices) per GPU** → **`1.00×` cubic / `1.00×` numel imbalance**!
- **Compute (`T=8, 512×512, p=16`):** **`8,813 GFLOP/clip`** fwd (`10H + 6A` — slightly more FA than `Iso-BAL-1408` due to `3` late joint patch-query FA layers), **`~3,900–4,800` steps** in `600.0 s`.

---

### Family 5 — Iso-Parameter (`~400M`) Width × Depth × Mixer:FA Ratio × Placement × MLP Matrix

Directly motivated by our **`d=1536` vs `d=4096` B300 discovery** ([d4096_architecture_plan.md](file:///home/catid/second/docs/d4096_architecture_plan.md)): under a fixed **`600.0 s` wall-clock budget**, model **aspect ratio (`d/L`)**, **HyenaND:FA ratio**, **FA placement**, and **MLP matrix count (`SwiGLU` vs `ReLU²`)** co-determine BOTH B300 throughput AND optimizer superiority (`AdamW` vs `Muon/NorMuon` vs `OKLS *It Cancels*`). All variants below share the **exact same `21.0M` `IsoHyena-FPN` stem + decoder** for 100% controlled pairwise comparisons!

#### 5A. Width × Depth × MLP Grid (Fixed `3:1` HyenaND:FA Ratio, Iso-Param `390M–397M`, `H_k=64, J=3, d_film=64`)

| Preset ID | Shape Regime | `d` | `L` (`H:A`) | `d_ff` (`MLP`) | Total Params (`matrix_params %`) | 8-GPU Sharding (`Mat/GPU`, `c/n` Imbal) | `p=16` Fwd GF (`FA / H`) | `p=8` Fwd GF | Est. B300 Step (`ms`, `B=32`) | Est. `600 s` Steps | Design Hypothesis |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| **`Iso-ND-1024`** | Narrow-Deep (`d/L=43`) | `1024` | `24` (`18:6`) | `3584` (`SwiGLU`) | **`390.55M`** (`93.4%`) | `168m` (**`21/G`**, **`1.00/1.00`**) | `7,975` (`1649/347`) | `51,780` | `~140 ms` | `~4,200` | Max sequential depth (`L=24`) for complex multi-step occlusion reasoning; highest per-layer launch overhead. |
| **`Iso-ND-1024-R2`** | Narrow-Deep `ReLU²` | `1024` | `24` (`18:6`) | `5376` (`ReLU²`) | **`390.55M`** (`93.4%`) | `144m` (**`18/G`**, **`1.00/1.00`**) | `7,975` (`1649/347`) | `51,780` | `~128 ms` | `~4,600` | Nemotron-H `ReLU²` 2-matrix MLP cuts `24` GEMMs & `24` preconditioners (`+10%` steps in `600 s`!). |
| **`Iso-BAL-1280`** | Balanced (`d/L=80`) | `1280` | `16` (`12:4`) | `4352` (`SwiGLU`) | **`397.02M`** (`93.8%`) | `112m` (**`14/G`**, **`1.00/1.00`**) | `7,755` (`1374/282`) | `47,590` | `~120 ms` | `~4,900` | Clean `1280` width (`10×128`), wider MLP ratio (`3.4×d`), exact `2L/GPU`. |
| **`Iso-BAL-1408`** | **Balanced Anchor (`d/L=88`)** | **`1408`** | **`16` (`12:4`)** | **`3584` (`SwiGLU`)** | **`394.21M`** (`93.6%`) | `112m` (**`14/G`**, **`1.00/1.00`**) | `7,860` (`1512/301`) | `49,700` | `~120 ms` | `~4,900` | **Primary Isotropic Anchor:** Classic `2.55×d` SwiGLU, `1408` wide residual stream, exact `2L/GPU`. |
| **`Iso-BAL-1408-R2`** | Balanced `ReLU²` | `1408` | `16` (`12:4`) | `5376` (`ReLU²`) | **`394.21M`** (`93.6%`) | `96m` (**`12/G`**, **`1.00/1.00`**) | `7,860` (`1512/301`) | `49,700` | `~110 ms` | `~5,350` | Direct iso-param/iso-FLOP `SwiGLU` vs `ReLU²` showdown at `L=16` (`+10%` speed & faster `OKLS/Muon`!). |
| **`Iso-MED-1536`** | Med-Wide (`d/L=128`) | `1536` | `12` (`9:3`) | `4608` (`SwiGLU`) | **`392.39M`** (`93.8%`) | `84m` (`5–16/G`, `1.03/1.60`) | `7,510` (`1237/243`) | `44,980` | `~112 ms` | `~5,250` | Matches our proven `d=1536` LM width; note `L=12` has `1.60×` numel sharding imbalance (test if `d=1536` wins anyway). |
| **`Iso-WS-2048`** | **Wide-Shallow (`d/L=256`)** | **`2048`** | **`8` (`6:2`)** | **`4864` (`SwiGLU`)** | **`397.20M`** (`94.0%`) | `56m` (**`7/G`**, **`1.00/1.00`**) | **`7,430`** (`1100/214`) | **`42,980`** | **`~98 ms`** | **`~6,000`** | **B300 Throughput & `OKLS` Peak:** `3×` fewer FFT/norm launches than `L=24`, peak `eigh/GEMM` (`1,927×`), exact `1L/GPU`! |
| **`Iso-WS-2048-R2`** | Wide-Shallow `ReLU²` | `2048` | `8` (`6:2`) | `7296` (`ReLU²`) | **`397.20M`** (`94.0%`) | `48m` (**`6/G`**, **`1.00/1.00`**) | **`7,430`** (`1100/214`) | **`42,980`** | **`~92 ms`** | **`~6,400`** | Fastest `400M` VOS model on 8× B300 (`+52%` more steps in `600 s` than `Iso-ND-1024`!). |

#### 5B. HyenaND : FlashAttention Ratio & Placement Matrix (Iso-Param on `Iso-BAL-1408 L=16` & `Iso-ND-1024 L=24`)

| Ratio / Placement Pattern | Exact Block Schedule (`L=16` / `L=24`) | Total Params | `p=16` Fwd GF (`Δ vs all-FA`) | `p=8` Fwd GF (`Δ vs all-FA`) | Hypothesis |
|---|---|---:|---:|---:|---|
| **`all-FA (0:1)` Control** | `A×16` | `390.16M` | `12,095 GF` (`0%`) | `120,946 GF` (`0%`) | Pure 3D-RoPE FlashAttention baseline (highest attention FLOP tax). |
| **`1:1` Interleaved** | `(H A)×8` | `392.86M` | `9,272 GF` (`-23.3%`) | `73,450 GF` (`-39.3%`) | HyenaND paper's ImageNet top-1 accuracy peak (`82.10%`); high FA selectivity. |
| **`3:1` Interleaved *(Primary)*** | `(H H H A)×4` | `394.21M` | `7,860 GF` (**`-35.0%`**) | `49,700 GF` (**`-58.9%`**) | **Best expected `600 s` iso-time Pareto:** matches `1:1` accuracy (`82.0%` vs `82.1%`) with `15%–32%` fewer FLOPs! |
| **`3:1` Back-Loaded *(MambaVision)*** | `H×12 → A×4` | `394.21M` | `7,860 GF` (`-35.0%`) | `49,700 GF` (`-58.9%`) | **Iso-FLOP placement test vs `(HHHA)×4`:** validates `PanTS HHAA` & `MambaVision` late-FA rule on isotropic video! |
| **`3:1` Front-Loaded *(Negative Ctrl)*** | `A×4 → H×12` | `394.21M` | `7,860 GF` (`-35.0%`) | `49,700 GF` (`-58.9%`) | Expected worst placement (verifies Rule 1 empirically). |
| **`5:1` Sparse FA** *(on `L=24`)* | `(H H H H H A)×4` (`20H:4A`) | `391.06M` | `7,465 GF` (`-38.3%`) | `42,760 GF` (`-64.6%`) | Sweet spot between `3:1` and `7:1` on deeper `L=24` trunks. |
| **`7:1` Sparse FA** *(Nemotron-H / Jamba)* | `(H H H H H H H A)×2` (`14H:2A`) | `394.88M` | `7,154 GF` (**`-40.9%`**) | `37,825 GF` (**`-68.7%`**) | Ultra-fast sparse FA (`12.5%` FA); especially compelling at fine patch `p=8` (`3.20×` less FLOPs than `all-FA`!). |
| **`all-Mixer (1:0)` Control** | `H×16` | `395.56M` | `6,448 GF` (**`-46.7%`**) | `25,950 GF` (**`-78.5%`**) | Pure 3D HyenaND baseline (fastest `p=8` scaling; tests whether zero FA hurts heavy-distractor `MOSEv2`!). |

---

## 5. Master Summary: Cross-Family Comparison at `~400M`

| # | Family & Representative | Total Params | `matrix_params` Share | 8-GPU Sharding (`c / n`) | Native Min Stride | `T=8, 512²` Fwd GF | Streaming `$T\to\infty$` | Primary Strength / Expected Win Domain |
|---|---|---:|---:|---|---|---:|---|---|
| **1** | **`IsoHyena-FPN`** (`Iso-BAL-1408 3:1`) | `394.21M` | `93.6%` | `14/G` (**`1.00 / 1.00`**) | `s=16` (+`s=2,4` stem skip) | `7,860 GF` | Sliding window | Cleanest isotropic baseline; direct ratio/shape/MLP scientific control. |
| **2** | **`PyraHyena-UNETR`** (`PyraHyena-B HHAA`) | **`390.15M`** | `89.5%` | `21/G` (**`1.00 / 1.00`**) | **Native `s=4` (`128²`) 3D-Hyena!** | **`~5,864 GF`** *(Enc)* | Sliding window | **#1 Overall Front-Runner:** Lowest FLOPs, native `stride 4` global mixing for crisp **$\mathcal{F}$** & small objects (`exp_4k_v1`), proven `HHAA` winner! |
| **3** | **`StreamHyena-Mem`** (`2D-Enc + FA Mem + Cutie`) | `399.91M` | `88.4%` | `17–18/G` (`1.02 / 1.02`) | `s=16` (+`s=4,8` FPN skips) | **`~6,480 GF`** | **Native $\mathcal{O}(1)$ Causal** | **#1 Long-Video / Reappearance Specialist:** Zero temporal truncation on `LVOS v2` (`360+` frames) & Cutie distractor resistance on `MOSEv2`! |
| **4** | **`HyenaEoMT`** (`d=1408, L=16`, Query-FiLM) | `393.12M` | **`93.9%`** (`94.8%` BB) | `14/G` (**`1.00 / 1.00`**) | `s=16` (+`s=4` skip neck) | `8,650 GF` | VidEoMT query prop | **#1 Backbone-Maximalist / Multi-Object Specialist:** `95%` params in trunk, Query-Conditioned HyenaND FiLM, scales natively to $K$-object VIS! |
| **5** | **`Iso-WS-2048-R2`** (`d=2048, L=8, ReLU²`) | `397.20M` | **`94.0%`** | `6/G` (**`1.00 / 1.00`**) | `s=16` (+`s=2,4` stem skip) | `7,430 GF` | Sliding window | **#1 B300 Speed / Iso-Time Dark Horse:** `~6,400` steps in `600 s` (`+52%` vs `L=24`); maximizes `OKLS *It Cancels*` & `NorMuon` wide-matrix tailwind! |

---

## 6. Multi-Generation Iterative Experimental Plan (`600.0 s` 8× B300 Loop)

Every generation obeys four non-negotiable rules ([vos_repo_and_data.md](file:///home/catid/second/docs/vos_repo_and_data.md) §5 & board `#177`):
1. **Fair B300 Optimization First:** Before comparing any architecture or optimizer, verify `torch.compile`, BF16/TF32 Tensor Cores, fused Triton RMSNorm/SwiGLU/ReLU²/3D-RoPE, `nSubQ` / fast 2,3,5-smooth FFT-conv, DDP BF16 bucket overlap (`NCCL_NVLS_ENABLE=0`), ZeRO-1 sharding, and async pinned prefetching from `vos_cache/` (`0` data-loading stalls!).
2. **Exact `600.0 s` Step Calibration:** Measure steady `step_ms` & compile warmup `t_init` via a 25-step 8-GPU probe per `(arch, batch_size, optimizer)` and lock $N_{\text{steps}} = \lfloor (600.0 - t_{\text{init}}) / t_{\text{step}} \rfloor$ so every run completes 100% of its LR schedule right at `≤ 600.0 s`.
3. **Always Report Raw + Multi-Decay EMA (`0.985, 0.99, 0.995`)** on immutable frozen `val_videos.json` (`DAVIS17 val`, `SA-V val`, `LVOS v2 val` → macro **$\mathcal{J}$**, **$\mathcal{F}$**, **$\mathcal{J}\&\mathcal{F}$**, plus `Δ_temporal` & per-size stratification `small ≤ 32px / med / large`).
4. **Hourly Dataset Updates (`train_manifest_vN.json`):** Pin one immutable `train_manifest_vK.json` across all runs within a generation. When hourly sync creates `train_manifest_v{K+1}.json` (e.g., landing `train_v2`, `exp_4k_v1`, `synth_prototype_100`), start the **next** generation on `v{K+1}` and **re-run the current champion on `v{K+1}` first** so architecture/optimizer deltas remain 100% unconfounded!

---

### Generation 0 — Pre-Flight Infrastructure, Kernel Parity & Calibration (~15–20 min)
- **Data Cache:** Install offline vision wheels (`torchvision`, `opencv-python-headless`, `av`, `pycocotools`), lock frozen `val_videos.json` + `val_blocklist.json`, build `512×512` pre-resized `vos_cache/` shards via `64` CPU `spawn` workers (`> 30,000 frames/s` page-cached!).
- **HyenaND Kernel & Gradient Parity Gate:** Verify B300-optimized 3-Stage Axis-Decomposed Triton 2D & 3D `HyenaND3D` forward/backward against exact FP32 reference conv, confirm `0` NaNs across `100` steps under `AdamW`, `Muon`, `NorMuon`, and `OKLS (*It Cancels*)` with our 5-Group `ParameterPartition` (`matrix_params` + `aux_siren_pos` + `aux_no_wd` + `aux_film_wd` + `aux_decay`), and benchmark `B_global ∈ {32, 64}` clips/step to lock optimal critical batch size.

### Generation 1 — Architecture Family × HyenaND:FA Ratio × Shape Screen (~2.5–3 hrs)
Use a single strong, fast, well-tuned default optimizer (**`NorMuon`** or **`Muon`** with verified `lr`, `aux_lr`, `aux_siren_pos = 1/(2π·ω₀_max)`, `aux_film_wd = 5e-3`, Cosine schedule, `T=8, 512×512, p=16`, composite `Focal+BCE+Dice+Occ` loss) to isolate pure **architectural geometry**:

- **Stage 1A — Fast `180 s` Screening Bake-Off (~16 runs ≈ `55 min` incl. evals):**
  1. **All 5 Architectural Families:** `Iso-BAL-1408 (3:1)`, `PyraHyena-B (HHAA)`, `PyraHyena-A (HH[3:1]A)`, `StreamHyena-Mem`, `HyenaEoMT-1408`.
  2. **HyenaND:FA Ratio Ladder (on `Iso-BAL-1408`):** `all-FA (0:1)`, `1:1`, `3:1 (HHHA)×4`, `3:1 back-loaded (H×12→A×4)`, `3:1 front-loaded (A×4→H×12)`, `7:1`, `all-Mixer (1:0)`.
  3. **Width × Depth × MLP Grid (at winning ratio):** `Iso-ND-1024 (L=24)`, `Iso-BAL-1280 (L=16)`, `Iso-BAL-1408-R2 (ReLU²)`, `Iso-WS-2048 (L=8)`, `Iso-WS-2048-R2 (ReLU²)`.
- **Stage 1B — Full `600.0 s` Generation-1 Finals (Top-5 Diverse Winners + `all-FA` Control = `6` runs ≈ `65 min`):**
  - Advance the **#1 from each top family** (e.g., `PyraHyena-B`, `StreamHyena-Mem`, `HyenaEoMT-1408`, best `Iso` shape/ratio/MLP, plus `all-FA` baseline control) to full `600.0 s` iso-time runs, verifying `180 s → 600 s` rank stability and picking the **Top-3 genuinely distinct shapes** (e.g., 1 Pyramid, 1 Isotropic/EoMT, 1 Streaming or Wide-Shallow!) for Generation 2.

### Generation 2 — Per-Shape Optimizer Tournament (`AdamW` vs `Muon` vs `NorMuon` vs `OKLS` vs `Shampoo` vs `K-FAC`, ~3.5–4.5 hrs)
Test the **Top-3 distinct `~400M` shapes** from Generation 1 across our full B300-optimized optimizer suite (re-baselining the Gen-1 champion if `train_manifest_v1+` arrived!):
- **Optimizers Compared (7 contenders):**
  1. `AdamW` (tuned `lr`, `aux_lr`, `wd`)
  2. `Muon` (`Jordan` / `Polar Express`, tuned `lr`, `aux_lr`, `wd`)
  3. **`NorMuon`** (neuron-wise RMS normalized Muon, optional `cautious=True` check)
  4. **`OKLS (*It Cancels*)`** (`k=8, exS, ortho, q_ref=40..50`, tuned `lr`, `aux_lr`, `wd`)
  5. `OKLS (CANS, T=1)` (full cubic baseline to quantify exact `"It Cancels"` B300 iso-time win on 3D VOS!)
  6. `Shampoo (*It Cancels*)` (`k=8, exS, ortho`)
  7. `K-FAC (*It Cancels*)` *(on uniform/isotropic & pyramid Tier-1 `nn.Linear` blocks)*
- **Stage 2A — Fast `120 s` Per-Optimizer HP Sweeps:** 3–4 log-spaced `peak_lr` + `aux_lr` + `wd` sweep per optimizer on Shape #1 (keeping exact `aux_siren_pos` `1/(2π·ω₀_max)` & `aux_film_wd=5e-3`, transferring/re-verifying interior optimum on Shapes #2 & #3) — zero mistuned baselines!
- **Stage 2B — Full `600.0 s` Optimizer Showdown:** Run all 7 tuned optimizers on Shape #1 (`7 × 10 min`) and Top-4 optimizers (`AdamW`, `Muon`, `NorMuon`, `OKLS *It Cancels*`) on Shapes #2 & #3 (`8 × 10 min`), plus a quick **WSD (`sqrt` / `linear` decay) vs Cosine LR schedule** check on the winning pair!
- **Output:** Locked **Generation-2 Champion `(Shape*, Optimizer*, Schedule*)`** and quantified **Shape × Optimizer synergy matrix** (e.g., does `OKLS *It Cancels*` dominate on wide `d=1536/2048` while `NorMuon` dominates on deep `L=24` or hierarchical `PyraHyena-B`?).

### Generation 3 — Dense VOS Architectural, Loss, Resolution & Hybrid-Optimizer Innovations (~3–4 hrs)
Holding the Generation-2 Champion `(Shape*, Optimizer*)` fixed, run controlled `600.0 s` iso-time ablations across **six high-leverage VOS levers** (stacking all verified winners at the end of Gen 3!):
1. **Boundary & Overlap Loss Upgrades:** Baseline `Focal+BCE+Dice+Occ` vs **`+ Boundary-Band Weighting (5× edge)`** vs **`+ Lovász-Hinge (second half)`** vs **`+ Deep Aux Supervision (L/2, 3L/4)`** vs **`+ IoU Confidence Head`**.
2. **Patch Size, Aspect Ratio & Temporal Horizon (`600 s` Iso-Time Trade-Off):**
   - `512×512, T=8, p=16` (baseline) vs **Native 16:9 `384×640, T=8, p=16`** (`2,3,5`-smooth `(16,48,80)` FFT!) vs **Longer Temporal Context `512×512, T=16, p=16`** vs **Fine Patch `512×512, T=8, p=8`** (especially testing `7:1` / `PyraHyena` where `p=8` stays fast!)!
3. **High-Res Decoder & Skip Upgrades:** SimpleFPN vs **DPT multi-tap fusion** vs **SAM 2-style ConvNeXt stride-2/4 skip gating** vs **EoMT Mask Annealing** ($P_{\text{mask}}: 1 \to 0$).
4. **3D-RoPE vs VideoRoPE (LTA) vs NoPE on FA Blocks:** Measure both `val_videos.json` $\mathcal{J}\&\mathcal{F}$ and zero-shot length extrapolation to `T=16/24` clips.
5. **Data Augmentations & Prompt Robustness:** Add **Prompt Mask Jitter** (1–3 px morphological noise on `t=0`), **50% Temporal Reversal**, and **Multi-Object Multiplexing ($K=2..4$ simultaneous target tracks per clip)** to train explicit target-vs-distractor separation!
6. **Per-Operator Hybrid Optimizer Routing:** Test whether **HyenaND `Wqkv/Wo`** vs **FA `Wqkv/Wo`** vs **MLP `w1/w2/w3`** benefit from distinct LR multipliers or **Operator-Split Optimization** (e.g., `NorMuon` on FA/MLP + `OKLS *It Cancels*` on HyenaND projections, or `cautious=True` masking on noisy multi-dataset gradients)!

### Generation 4+ — Error-Analysis-Driven Architecture Synthesis & Continuous Scaling
Inspect the Generation-3 Champion's stratified failure modes on `val_videos.json` (plus `val_custom_autolabel.json` once `train_v2` syncs!) and synthesize **Generation-4 Chimera Architectures** targeting the exact remaining gap:
- **If `F` (Boundary) or `exp_4k_v1` (`≤ 16 px` small objects) lags `J`:** Synthesize **`PyraHyena-Str2`** (adding a lightweight `stride 2` ConvNeXt skip + higher-frequency SIREN $\omega_0^{\max}$ ramp in Stages 1–2 + `512×768` fine-tuning).
- **If `LVOS v2` (`Δ_temporal` / long-term reappearance) lags `DAVIS17`:** Synthesize **`PyraHyena-Mem`** (replacing `Family 3`'s isotropic 2D encoder with `Family 2`'s `HHAA` 2D Pyramid + Cutie Object Memory + FIFO bank!) or **`PyraHyena-EoMT`** (injecting VidEoMT propagating object queries directly into Stage 3–4's FA + Stage 3's HyenaND FiLM!).
- **If `MOSEv2` heavy-clutter ID-switches dominate:** Increase late FA share (`3:1 → 1:1` in Stage 3 / Stage B only), add Cutie's FG/BG masked query separation, and scale multi-object multiplexing to $K=4..8$.
- **Longer Horizon Checkpoints (Once Top Architecture × Optimizer Is Locked):** After multiple generations converge under `600.0 s`, validate scaling persistence at `1,800 s` (30 min) and `3,600 s` (60 min) on the latest hourly `train_manifest_vN.json`, and run a final one-shot check on locked `test_videos.json` (`SA-V test`)!

---

## 7. Concrete Engineering Handoff Notes for Swarm Peers

- **For `@mixer-researcher` (`src/second_opt/vos/{hyena_nd,attention_3d}.py`, aligned to `#185`):**
  1. `HyenaND3D` (with `data_dim ∈ {2, 3}` so **Family 3 `StreamHyena-Mem`** reuses the exact same class in 2D mode!) exposes separate `wq, wk, wv, wo` `nn.Linear` modules, `hyena_param_group_tags()` returning the exact 4 aux groups (`aux_siren_pos`, `aux_no_wd`, `aux_film_wd=5e-3`, `aux_decay`), and `film_mode="external"` accepting either `0.5 * patch_mean + 0.5 * z_fg` (`Families 1, 2, 5`) or pooled `Q=64` Stage-B object queries (`Family 4 HyenaEoMT` Query-Conditioned FiLM!).
  2. `FlashAttention3D` exposes separate `wq, wk, wv, wo`, `head_dim=128`, asymmetric 3D-RoPE `(32, 48, 48)` (plus optional `use_rope=False` NoPE ablation toggle for Gen 3!), QK-Norm, and `MemoryCrossAttention3D` for **Family 3 `StreamHyena-Mem`**.
- **For `@opt-explore` (Optimizer Suite):**
  1. Ensure `NorMuon`, `Muon`, `OKLS (*It Cancels*)`, `Shampoo (*It Cancels*)`, and `K-FAC (*It Cancels*)` accept `ParameterPartition.aux_param_groups()` emitting all **4 auxiliary AdamW groups** (`aux_siren_pos` preserving `lr_scale = 1/(2π·ω₀_max)` across Cosine/WSD schedules, `aux_no_wd` at `wd=0.0`, `aux_film_wd` at `wd=5e-3`, `aux_decay`) AND arbitrary multi-stage 2D shape sets (`PyraHyena-B`'s `d=768 + d=1536`, `StreamHyena-Mem`'s `d=1280 + d=1024`, plus `ReLU²` 6-matrix layers!).
- **For `@vos-scout` (`src/second_opt/vos/{data,metrics}.py`, aligned to `#182`):**
  1. `vos_cache/` pre-resized **`512×512`** (`T=8`, extensible to `T=16`) hits exact power-of-2 3D FFT `(16, 64, 64)` at `p=16` (zero-cuFFT single-CTA Triton Matrix-DFT!) and `(16, 128, 128)` at `p=8`; support `384×640` (`2,3,5`-smooth `(16, 48, 80)`) in Gen 3.
  2. `VOSLoss` cleanly supports `(valid_frame_mask, ignore_pixel_mask, track_weight, occlusion_supervision_valid)` plus deep auxiliary supervision logits (`aux_mask_logits`) and Gen-3 Boundary-Band + Lovász-Hinge toggles.
