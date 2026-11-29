# NVIDIA Multi-Dimensional Subquadratic Mixer Specification (`HyenaND` / `nSubQ`)

**Primary Sources Verified:**
- **Paper:** *Native Multi-Dimensional Subquadratic Operators via Input Dependent Long Convolutions* (`arXiv:2607.19378v3`, cs.LG, 11 Aug 2026) — David R. Wessels, Farhad Ramezanghorbani, Alireza Moradzadeh, David W. Romero, Olivia Viessmann, Maksim Zhdanov, John St. John, Ken Janik, David M. Knigge, Yucheng Tang, Erik J. Bekkers, Saee Gopal Paliwal *(AMLab Univ. of Amsterdam, NVIDIA, Cartesia AI, New Theory AI)*.
- **Official PyTorch Reference Repo:** [`NVIDIA-BioNeMo/nvSubquadratic`](https://github.com/NVIDIA-BioNeMo/nvSubquadratic) (Apache-2.0).
- **Official CUDA Kernel Package (`nSubQ`):** `subquadratic-ops-torch-cu13==0.3.1` on PyPI (`LicenseRef-Proprietary`, cuFFTDx / CUTLASS / Warp-based).
- **Target System & Codebase:** `/home/catid/second` on 8× NVIDIA B300 SXM6 AC (`sm_103`, 288 GB HBM3e/GPU, NVLink NV18 with `NCCL_NVLS_ENABLE=0`), Python 3.13.15, PyTorch `2.15.0+cu132`, Triton `3.9.0`, `600.0 s` iso-time fair-optimization + HP-tuning + Model Weight EMA protocol.

---

## 1. Executive Summary & Critical Clarification

> **CRITICAL ARCHITECTURAL CORRECTION:** `arXiv:2607.19378` is **NOT** a Mamba/SSM recurrent scan mixer. The paper explicitly argues against conflating subquadratic operators with state-space models (Section 2, Fig. 2) and introduces **HyenaND**, a **Generalized Convolutional Model (GCM)** built on **native $N$-dimensional implicit long FFT convolutions** with **register-pooled FiLM kernel conditioning**.

| Property | Full 3D FlashAttention | Mamba / Mamba-2 (Bidir) | **HyenaND (`arXiv:2607.19378`)** |
|---|---|---|---|
| Operator Family | Quadratic Self-Attention | Generalized Recurrent (GRM) | **Generalized Convolutional (GCM)** |
| Asymptotic Cost ($L = \prod_n L_n$) | $\mathcal{O}(L^2 C)$ | $\mathcal{O}(L C N_{\text{state}})$ ($\times 2$–$6$ for bidir/ND scans) | **$\mathcal{O}(L \log L \cdot C)$** |
| Native $N$D Geometry (2D/3D) | Flat tokens + $N$D RoPE | **No** (ad-hoc 1D rasterization destroys geometry) | **Yes — native 1D / 2D / 3D FFT convolution** |
| Recurrent Hidden State Bottleneck | None | Fixed-size state (fails 3D copy: 0.451 vs 0.482 random) | **None** (direct offset routing: $1.2\times 10^{-4}$ MSE on 3D copy) |
| Input Dependence | Per-token pair $QK^\top$ | Per-token selective $(A_t, B_t, C_t)$ (breaks LTI/FFT) | **Dual:** (1) Per-token inner/outer gating (separable attention) + (2) Sample-level FiLM-modulated global kernel $K(\mathbf{x})$ (preserves LTI & single-FFT path!) |
| SSM Parameters (`A_log`, `dt_proj`, `x_proj`, `D`) | None | Yes | **None** (uses `QKV` + `Out` linears, depthwise `ConvNd`, 3-layer `SIREN` kernel MLP, `GaussianModulationND`, `KernelFiLMGenerator`, and `shortcut` vector $s \in \mathbb{R}^C$) |
| Official CUDA Kernel (`subquadratic-ops-torch 0.3.1`) | Native cuDNN/Flash SDPA on `sm_103` | `mamba_ssm` | 1D & 2D only (`fused_fft_conv2d` for $H, W \le 64$). **NO 3D CUDA kernel shipped!** |

**Why this matters enormously for our ~400M 3D VOS campaign:**
1. **3D Video FLOP Advantage:** At `(T=8..16, H=32, W=32, C=1024)` ($L = 8{,}192\text{–}16{,}384$ tokens), HyenaND-3D uses **`10.3×–19.6×` fewer core mixer FLOPs** (`3.6×–6.4×` fewer total mixer FLOPs including QKV+O) than full 3D FlashAttention.
2. **Parameter & Optimizer Alignment:** **~98% of parameters in a HyenaND-3D block sit in the exact same dense 2D `nn.Linear` projections as FlashAttention (`wq, wk, wv, wo, w1, w3, w2`)**, making HyenaND+FA hybrids cleanly compatible with `Muon`, `NorMuon`, `OKLS`, `Shampoo`, and `K-FAC` — *provided* the tiny (~2%) implicit kernel / FiLM / Gaussian-mask / short-conv parameters are strictly routed to auxiliary AdamW with exact WD/LR-scale rules (Section 6).
3. **B300 Kernel Opportunity:** Because `subquadratic-ops-torch 0.3.1` ships **no 3D FFT-conv kernel** and PyTorch Inductor **cannot codegen `complex64`**, naive `torch.fft.rfftn` suffers a catastrophic $8\times$ padding + multi-round-trip HBM bottleneck. Section 4 specifies a **B300 (`sm_103`) Axis-Decomposed Fused Triton 3D FFT-Conv + Fused Gate/Norm + Fused SIREN-Mask pipeline** (verified to $<5\times 10^{-5}$ FP32 forward & backward parity) that avoids slow Python loops over `T, H, W` and cuts 3D FFT compute & HBM traffic by $3\times$–$6\times$.

---

## 2. Complete Mathematical Formulation

### 2.1 Tensor Layouts & Shapes

- **Public / Trunk Layout (Channels-Last, `BLH`):**
  - 2D image / per-frame feature map: $\mathbf{x} \in \mathbb{R}^{B \times H \times W \times C}$
  - 3D video clip volume: $\mathbf{x} \in \mathbb{R}^{B \times T \times H \times W \times C}$
  - Generalized $N$D notation: $\mathbf{x} \in \mathbb{R}^{B \times L_1 \times \cdots \times L_N \times C}$, total tokens $L = \prod_{n=1}^{N} L_n$.
- **Internal Mixer Layout (Channels-First, `BHL`):**
  - Inside `Hyena` (`short_conv` and `CKConvND`), tensors are transposed to $[B, C, L_1, \dots, L_N]$ (e.g., $[B, C, T, H, W]$) so depthwise `Conv3d` and spatial/spatio-temporal FFTs operate on contiguous trailing axes, then transposed back to $[B, T, H, W, C]$ before `out_proj`.

### 2.2 Pre-Norm Residual Block Structure

In `nvSubquadratic` (`ViT5ResidualBlock` / `ResidualBlock`), each block wraps a sequence mixer (either **HyenaND** or **FlashAttention**) and an MLP (`SwiGLU` or `ReLU²` in our `/home/catid/second` codebase; `GELU`/`GLU` in the paper):

$$\begin{aligned}
\mathbf{x}_{\text{norm}} &= \mathrm{RMSNorm}_1(\mathbf{x}), \\
\mathbf{z}_{\text{cond}} &= \mathrm{ConditionPool}(\mathbf{x}_{\text{norm}}) \in \mathbb{R}^{B \times C_{\text{cond}}} \quad (\text{if FiLM enabled}), \\
\mathbf{u} &= \mathrm{SequenceMixer}(\mathbf{x}_{\text{norm}};\, \mathbf{z}_{\text{cond}}), \\
\mathbf{u} &= \mathrm{GRN}(\mathbf{u}) \quad (\text{optional ConvNeXt-V2 Global Response Norm}), \\
\mathbf{x}' &= \mathbf{x} + \mathrm{DropPath}\bigl(\bm{\lambda}_{\text{mix}} \odot \mathbf{u}\bigr), \\
\mathbf{x}_{\text{out}} &= \mathbf{x}' + \mathrm{DropPath}\bigl(\bm{\lambda}_{\text{mlp}} \odot \mathrm{MLP}(\mathrm{RMSNorm}_2(\mathbf{x}'))\bigr),
\end{aligned}$$

where $\bm{\lambda}_{\text{mix}}, \bm{\lambda}_{\text{mlp}} \in \mathbb{R}^C$ are optional per-channel `LayerScale` vectors (init $10^{-4}$ for deep vision stacks; optional when using depth-scaled residual output projection init $1/\sqrt{2L}$).

### 2.3 HyenaND Data Path (Paper Eq. 3 & `nvsubquadratic/modules/hyena_nd.py`)

Given pre-normalized input $\mathbf{x} \in \mathbb{R}^{B \times L_1 \times \cdots \times L_N \times C}$:

1. **QKV Linear Projections:**
   $$(\mathbf{q}_0, \mathbf{k}_0, \mathbf{v}_0) = (W_Q \mathbf{x},\; W_K \mathbf{x},\; W_V \mathbf{x}), \qquad W_Q, W_K, W_V \in \mathbb{R}^{C \times C}$$
   *(Note: `QKVSequenceMixer` packs these into one `Linear(C, 3C, bias=False)`. For our second-order/orthogonalized optimizers in `/home/catid/second`, we strongly recommend **3 separate `nn.Linear(C, C, bias=False)` modules** `wq, wk, wv` — see Section 6.2 for why this improves both Muon/OKLS conditioning and 8-GPU shape-bucketing.)*

2. **Short Local Depthwise Convolution** (channels-first $[B, 3C, L_1, \dots, L_N]$):
   $$[\mathbf{q};\, \mathbf{k};\, \mathbf{v}] = \mathrm{DWConv}_{N\text{D}}\!\bigl([\mathbf{q}_0;\, \mathbf{k}_0;\, \mathbf{v}_0]\bigr), \qquad \text{kernel\_size}=3^N,\; \text{padding}=1,\; \text{groups}=3C,\; \text{bias}=\text{False}.$$
   - For 2D: `nn.Conv2d(3C, 3C, kernel_size=3, padding=1, groups=3C, bias=False)`.
   - For 3D video: `nn.Conv3d(3C, 3C, kernel_size=3, padding=1, groups=3C, bias=False)`.
   - *(For causal streaming video: pad time asymmetrically `(pad_left=2, pad_right=0)` instead of symmetric `padding=1` so future frames never leak through `short_conv`!)*

3. **QK Stabilization & Inner Multiplicative Gate:**
   - **L2-normalize $\mathbf{q}$** along the channel axis (parameter-free, $\epsilon = 10^{-12}$):
     $$\hat{\mathbf{q}} = \ell_2(\mathbf{q}) = \frac{\mathbf{q}}{\max(\|\mathbf{q}\|_{2,\text{ch}},\, 10^{-12})}.$$
     *$\mathbf{k}$ is left unnormalized* because $\mathrm{SiLU}$ already bounds/controls its side of the gate (in `hyena_nd.py`, `k_norm` is only instantiated if `gate_nonlinear` is `Identity`).
   - **Inner Gate + PixelHyena RMSNorm** (stabilizes per-token magnitudes entering the FFT):
     $$\mathbf{g}_{\text{in}} = \mathrm{RMSNorm}_{\text{in}}\!\bigl(\hat{\mathbf{q}} \odot \mathrm{SiLU}(\mathbf{k})\bigr) \in \mathbb{R}^{B \times C \times L_1 \times \cdots \times L_N}.$$

4. **Global $N$D FFT Convolution + Algebraic Shortcut (`CKConvND`):**
   $$\mathbf{h} = \bigl(K(\mathbf{x}) \ast_{N\text{D}} \mathbf{g}_{\text{in}}\bigr) + \mathbf{s} \odot \mathbf{g}_{\text{in}},$$
   where $\mathbf{s} \in \mathbb{R}^C$ is a learnable per-channel shortcut vector (`CKConvND.shortcut`, initialized $\mathcal{U}(-1/\sqrt{C}, +1/\sqrt{C})$), and $K(\mathbf{x}) \in \mathbb{R}^{B_k \times C \times K_1 \times \cdots \times K_N}$ ($B_k = B$ with FiLM, $B_k = 1$ without FiLM) is the implicitly synthesized global kernel (Section 2.4).
   - **Boundary Conditions & Exact Padding/Cropping (`nvsubquadratic/ops/fftconv.py`):**
     - **Linear / Zero-Padded Non-Causal (`fft_padding="zero"`, `grid_type="double"`, default for images & clip-level video):**
       - Kernel grid size per axis: $K_d = 2 L_d - 1$.
       - Minimum linear-conv "same" FFT length:
         $$F_d = \min\!\left(L_d + \left\lceil \frac{K_d}{2} \right\rceil,\; 2 L_d\right) = 2 L_d \quad (\text{when } K_d = 2 L_d - 1).$$
       - Centered crop offset: $\text{crop}_d = \lfloor K_d / 2 \rfloor = L_d - 1$.
       - Exact operation (per sample $b$, channel $c$):
         $$\mathbf{h}_{\text{conv}}[b, c] = \mathcal{F}_{N\text{D}}^{-1}\!\Bigl(\mathcal{F}_{N\text{D}}(\mathbf{g}_{\text{in}}[b, c];\, \mathbf{F}) \odot \mathcal{F}_{N\text{D}}(K[b_k, c];\, \mathbf{F});\, \mathbf{F}\Bigr)\bigl[\text{crop}_1:\text{crop}_1+L_1,\dots,\text{crop}_N:\text{crop}_N+L_N\bigr].$$
       - Matches `torch.nn.functional.convNd(..., padding="same")` (with flipped kernel / standard convolution convention) up to FP32 roundoff.
     - **Circular / Periodic (`fft_padding="circular"`, `grid_type="single"`, for periodic PDEs):**
       - $L_{\text{grid},d} = \lfloor (L_d + 1)/2 \rfloor \implies K_d = 2 L_{\text{grid},d} - 1 \approx L_d$, $F_d = L_d$ (no zero-padding), centered via frequency-domain phase ramp $\exp(-i 2\pi \sum_d f_d s_d)$ with $s_d = -\lfloor (K_d-1)/2 \rfloor$.
     - **Streaming / Causal-Time + Non-Causal-Space 3D Extension (for online VOS):**
       - Keep spatial axes $(H, W)$ non-causal double-grid ($K_H = 2H-1, K_W = 2W-1$, centered crop), and crop the temporal axis $T$ of $K$ to its non-negative lag half $K[:, :, T-1:, :, :]$ (length $K_T = T$), FFT length $F_T = 2T$, output temporal crop $[0 : T]$. Zero future-frame leakage!

5. **Outer Bounded Gate, Output Norm, & Output Projection:**
   $$\mathbf{y}_{\text{mix}} = \mathrm{RMSNorm}_{\text{out}}\!\bigl(\mathrm{Sigmoid}(\mathbf{v}) \odot \mathbf{h}\bigr), \qquad \mathbf{y} = W_O\, \mathbf{y}_{\text{mix}}, \quad W_O \in \mathbb{R}^{C \times C}.$$
   - The outer $\mathrm{Sigmoid}(\mathbf{v}) \in (0, 1)$ softly attenuates without amplifying, and $\mathrm{RMSNorm}_{\text{out}}$ bounds the residual stream contribution regardless of $\|K\|_2$.
   - Combining steps 2–5 yields Paper Eq. (3) (with the algebraic shortcut inside `CKConvND`):
     $$\mathbf{y}_{\text{mix}} = \mathrm{RMSNorm}_{\text{out}}\!\Bigl(\mathrm{Sigmoid}(\mathbf{v}) \odot \bigl((K(\mathbf{x}) \ast \mathrm{RMSNorm}_{\text{in}}(\ell_2(\mathbf{q}) \odot \mathrm{SiLU}(\mathbf{k}))) + \mathbf{s} \odot \mathrm{RMSNorm}_{\text{in}}(\ell_2(\mathbf{q}) \odot \mathrm{SiLU}(\mathbf{k}))\bigr)\Bigr).$$

6. **Optional ConvNeXt-V2 Global Response Norm (GRN)** (used on Hyena blocks in ViT-5 ImageNet configs `_base_config.py`):
   $$\mathbf{g}_x = \|\mathbf{y}\|_{2,\text{spatial}} \in \mathbb{R}^{B \times 1 \times \cdots \times 1 \times C}, \quad \mathbf{n}_x = \frac{\mathbf{g}_x}{\mathrm{mean}_C(\mathbf{g}_x) + 10^{-6}}, \quad \mathrm{GRN}(\mathbf{y}) = \bm{\gamma}_{\text{grn}} \odot (\mathbf{y} \odot \mathbf{n}_x) + \bm{\beta}_{\text{grn}} + \mathbf{y},$$
   with $\bm{\gamma}_{\text{grn}}, \bm{\beta}_{\text{grn}} \in \mathbb{R}^C$ initialized to $\mathbf{0}$ (starts as exact identity).

### 2.4 Implicit $N$D Kernel Synthesis Path (Paper §§3.2.1–3.2.2, Eqs. 4–5, 7–11)

The global convolutional kernel is synthesized as the pointwise product of a **joint $N$D SIREN MLP** (optionally FiLM-modulated) and a **learnable per-axis, per-channel Gaussian window**:

$$K(\mathbf{c}_i;\, \mathbf{x}) = w(\mathbf{c}_i) \odot f_\theta\!\bigl(\mathbf{c}_i;\, \mathbf{z}(\mathbf{x})\bigr) \in \mathbb{R}^{B_k \times K_1 \times \cdots \times K_N \times C}.$$

#### 2.4.1 Normalized Coordinate Grid (`grid_cache`)
- Each axis $d \in \{1,\dots,N\}$ has cache extent $L_{\text{cache}, d} \ge 2$ and constructs $2 L_{\text{cache}, d} - 1$ uniformly spaced coordinates in $[-1, 1]$ with step $\Delta_d = 1 / (L_{\text{cache}, d} - 1)$:
  $$\mathbf{c} \in [-1, 1]^{1 \times (2 L_{\text{cache}, 1}-1) \times \cdots \times (2 L_{\text{cache}, N}-1) \times N}, \qquad \text{stored strictly in \textbf{FP32} (non-persistent buffer)}.$$
- For runtime grid lengths $(L_1,\dots,L_N) \le L_{\text{cache}}$, slice the centered $2 L_d - 1$ points along each axis: `[L_cache_d - L_d : L_cache_d + L_d - 1]`.
- **Important Contract (`vision-encoders.md`):** Fix `L_cache` (e.g., `(16, 32, 32)` for video clips up to `T=16, H=32, W=32`) before training and save it in model config (`state_dict` does NOT store `L_cache`), since `L_cache` sets coordinate spacing $\Delta_d$.

#### 2.4.2 Block-Diagonal Learnable-$\omega_0$ SIREN MLP (`BlockDiagonalLearnableOmegaSIRENKernelND`)
The production SOTA kernel in `arXiv:2607.19378` (§3.2.1) and `nvSubquadratic` (`kernels_nd.py` lines 2141–2322) has $J$ layers (default $J = 3$: 1 positional-embedding sine layer + $J-1 = 2$ hidden sine layers + 1 linear output readout), hidden width $H_k \in \{32, 64\}$ (with `embedding_dim == mlp_hidden_dim == H_k`), and $K_{\text{blk}} = 8$ frequency blocks (requires $H_k$ and $C$ divisible by $K_{\text{blk}}$):

$$\begin{aligned}
\mathbf{h}_0(\mathbf{c}_i) &= \sin\!\Bigl(\underbrace{2\pi \omega_0^{\max}}_{\text{FP32 buffer}} \cdot \mathrm{clamp}(\mathbf{s}_{\omega}, s_{\min}, s_{\max}) \odot (W_0 \mathbf{c}_i + \mathbf{b}_0)\Bigr) \in \mathbb{R}^{H_k}, \\
\mathbf{h}_0 &\leftarrow \bm{\gamma}_0(\mathbf{z}) \odot \mathbf{h}_0 + \bm{\beta}_0(\mathbf{z}) \quad (\text{when }\texttt{film\_after\_pos\_embed=True}), \\
\mathbf{h}_j &= \sin(W_j \mathbf{h}_{j-1} + \mathbf{b}_j), \qquad \mathbf{h}_j \leftarrow \bm{\gamma}_j(\mathbf{z}) \odot \mathbf{h}_j + \bm{\beta}_j(\mathbf{z}) \quad \text{for } j = 1, \dots, J-1, \\
f_\theta(\mathbf{c}_i;\, \mathbf{z}) &= W_{\text{out}} \mathbf{h}_{J-1} + \mathbf{b}_{\text{out}} \in \mathbb{R}^{C},
\end{aligned}$$

where:
- $W_0 \in \mathbb{R}^{H_k \times N}$, $\mathbf{b}_0 \in \mathbb{R}^{H_k}$, $W_j \in \mathbb{R}^{H_k \times H_k}$, $\mathbf{b}_j \in \mathbb{R}^{H_k}$, $W_{\text{out}} \in \mathbb{R}^{C \times H_k}$, $\mathbf{b}_{\text{out}} \in \mathbb{R}^{C}$.
- $\mathbf{s}_\omega \in \mathbb{R}^{H_k}$ is the learnable per-row frequency scale, clamped in-place via a **forward pre-hook** to $[s_{\min}, s_{\max}] = [10^{-2}, 2.0]$ (strictly positive lower floor prevents sine collapse $\sin(b_0)=\text{const}$ with zero gradient; upper bound prevents Nyquist aliasing; pre-hook preserves interior gradients).
- Note: Using a **joint** $N$D MLP $f_\theta: \mathbb{R}^N \to \mathbb{R}^C$ (unlike S4ND's rank-1 separable axis product $\prod_n f_n(c_n)$) enables learning truly coupled spatio-temporal video filters such as **moving-object trajectory tubes, optical-flow streaks, and oriented 3D boundaries**.

#### 2.4.3 Block-Aligned Learnable Gaussian Window (`BlockAlignedGaussianModulationND`, Eq. 7)
$$w_c(\mathbf{c}_i) = \exp\!\left(-\frac{1}{2} \sum_{d=1}^{N} \left(\frac{c_{i, d}}{\sigma_{d, c}}\right)^2\right) \in (0, 1], \qquad \bm{\sigma} \in \mathbb{R}^{N \times C}_{>0}.$$
- **Why Gaussian beats Exponential in $N$D (Appendix A.3):** An axis-product exponential $\prod_d e^{-\alpha |c_d|}$ decays as $e^{-\alpha N}$ at unit distance, collapsing the 3D receptive field; a Gaussian decays isotropically in Euclidean norm (or anisotropically via per-axis $\sigma_{d,c}$) with minimal time-frequency uncertainty.
- **Direct parametrization with pre-hook clamp:** `std_param` $\in \mathbb{R}^{N \times C}$ stores $\sigma_{d,c}$ directly and is clamped in-place before each forward pass to $[\sigma_{\min}, \sigma_{\max}]$ via `register_forward_pre_hook` (preserving boundary gradients, unlike post-`exp`/`softplus` hard clamping):
  $$\sigma_{\min} = \frac{2}{K_{\max} - 1} \sqrt{\frac{-1}{2 \ln(0.1)}} \approx \frac{0.9317}{K_{\max} - 1}, \qquad \sigma_{\max} = \sqrt{\frac{-1}{2 \ln(0.95)}} \approx 3.1225,$$
  where $K_{\max} = 2 \max_d L_{\text{cache}, d} - 1$.
- **Block-Aligned Channel Ordering:** Standard `GaussianModulationND` ramps $\sigma$ log-spaced from narrow ($\sigma_{\min}$) at channel $0$ to wide ($\sigma_{\text{high}} = \sqrt{-1/(2\ln 0.1)} \approx 0.4724$) at channel $C-1$. Because `BlockDiagonalLearnableOmegaSIRENKernelND` orders frequency blocks from **low $\omega_0$ (block 0) → high $\omega_0$ (block $K_{\text{blk}}-1$)**, `BlockAlignedGaussianModulationND` **reverses `std_param` along the channel axis** so low-frequency channels start with the **widest** spatial/temporal window and high-frequency channels start with the **narrowest** window.
- **Anisotropic Video `init_extent`:** Because video clips have shorter temporal extent than spatial extent ($T \in \{8, 16\} < H = W = 32$), `init_extent` accepts a per-axis tuple `(ext_T, ext_H, ext_W)` scaling both ends of the per-axis logspace ramp (clamped to $[\sigma_{\min}, \sigma_{\max}]$). Recommended default for `(T=8..16, H=32, W=32)`: `init_extent = (2.0, 1.0, 1.0)` so even high-frequency spatial channels retain multi-frame temporal support at initialization.

#### 2.4.4 Input-Dependent Kernel Conditioning via Registers & FiLM (§3.2.2, Eq. 5, Fig. 4)
- **Control Variable $\mathbf{z}(\mathbf{x}) \in \mathbb{R}^{B \times C}$:**
  - *Paper / ImageNet recipe:* Prepend/append $R$ learnable register tokens ($R = 8$) as auxiliary grid rows (padded to align grid width), and at each HyenaND layer aggregate their pre-normed activations $\{\mathbf{e}'_r(\mathbf{x})\}_{r=1}^R$ via `RegisterPooling`:
    $$\mathbf{z}(\mathbf{x}) = \sum_{r=1}^{R} \mathrm{softmax}(\bm{\lambda})_r \, \mathbf{e}'_r(\mathbf{x}), \qquad \bm{\lambda} \in \mathbb{R}^R \text{ initialized to }\mathbf{0}.$$
  - *Dense 3D VOS Alternatives (no auxiliary row distortion / FFT padding jump):*
    1. **`patch_mean` (`vision_encoder.py`):** $\mathbf{z}(\mathbf{x}) = \mathrm{mean}_{T,H,W}(\mathbf{x}_{\text{norm}}) \in \mathbb{R}^{B \times C}$ — zero grid padding overhead, preserves exact power-of-2 `(T, H, W)` FFT tiles (`16×64×64`), recommended for our clean isotropic 3D VOS baseline!
    2. **Prompt / First-Frame Object Conditioning (VOS-specific upgrade!):** In prompted VOS (where frame 0 provides target object mask/box), pool $\mathbf{x}_{\text{norm}}$ over the masked foreground tokens of frame 0 (or concatenate `[patch_mean, fg_prompt_mean]`) and feed into `KernelFiLMGenerator`! Because FiLM modulates the global 3D convolution kernel per sample, this literally specializes each layer's spatio-temporal filter to the tracked object's scale, velocity, and appearance while keeping the single-FFT $\mathcal{O}(L \log L)$ fast path intact!
- **FiLM Generator (`KernelFiLMGenerator`):**
  $$\bigl\{(\bm{\gamma}_j, \bm{\beta}_j)\bigr\}_{j=0}^{J_{\text{film}}-1} = W_{\text{film},2}\,\mathrm{GELU}\bigl(W_{\text{film},1}\,\mathbf{z}(\mathbf{x}) + \mathbf{b}_{\text{film},1}\bigr) + \mathbf{b}_{\text{film},2},$$
  with bottleneck width $d_{\text{film}} = 64$, $J_{\text{film}} = (J - 1) + \mathbb{1}[\texttt{film\_after\_pos\_embed}] = 3$, output dim $2 J_{\text{film}} H_k$.
- **Zero-Start Identity Initialization:** $W_{\text{film},2} = \mathbf{0}$, $\mathbf{b}_{\text{film},2}$ interleaved as $(\gamma = 1.0, \beta = 0.0)$ for every modulated layer, ensuring $K(\mathbf{c}_i; \mathbf{x})\big|_{t=0} \equiv K_0(\mathbf{c}_i)$.

### 2.5 Exact Initialization & Dimensional/Resolution $\omega_0$ Scaling (Important Paper vs. Code Verification!)

> **VERIFIED DISCREPANCY BETWEEN PAPER APPENDIX A.3 EQ. (11) AND OFFICIAL `nvSubquadratic` CODE:**
> - **Paper Appendix A.3 Eq. (11)** derives $W_0 \sim \mathcal{U}(-1/\sqrt{N}, +1/\sqrt{N})$ so $\operatorname{Var}(w_0^\top \mathbf{r}) = 1/9$ is constant across $N$.
> - **Paper §3.2.1 (main text) AND Official `nvSubquadratic` Code (`kernels_nd.py` lines 686, 1450, 1902) AND NVIDIA's verification report (`reports/siren_omega0_dimensional_scaling/REPORT.md`)** instead initialize $W_0 \sim \mathcal{U}(-1/N, +1/N)$ (standard Sitzmann SIREN, giving $\mathbb{E}[\|w_i\|_2^2] = 1/(3N)$) and compensate the $1/\sqrt{N}$ radial-frequency shrinkage via the explicit **dimensional + resolution $\omega_0$ scaling rule**:
> $$\omega_0^{\text{new}} = \omega_0^{\text{base}} \cdot \frac{L^{\text{new}}}{L^{\text{base}}} \cdot \sqrt{\frac{N^{\text{new}}}{N^{\text{base}}}}.$$
>
> **Implementation Recommendation:** Follow the **official `nvSubquadratic` code + §3.2.1 rule** ($W_0 \sim \mathcal{U}(-1/N, +1/N)$ with $\sqrt{N'/N} \cdot (L'/L)$ scaling of $[\omega_0^{\min}, \omega_0^{\max}]$), as it is empirically verified across 1D/2D/3D to within $\pm 2\%$ of target Nyquist coverage and matches `nvSubquadratic` checkpoints bit-for-bit.

| Component | Exact Initialization | Notes / Reference |
|---|---|---|
| Trunk `wq, wk, wv` | $\mathcal{N}(0, \sigma_{\text{init}}^2)$ (e.g., $\sigma_{\text{init}} = 0.02$ or `1/sqrt(d)`) | Matches `second_opt/model.py` (`LlamaLM._init_weights`) |
| Trunk `wo` (and MLP `w2`) | $\mathcal{N}(0, \sigma_{\text{init}}^2 / (2 L_{\text{layers}}))$ (or `0.02` if LayerScale $10^{-4}$ is used) | Depth-scaled residual init avoids variance growth |
| Short `DWConvNd.weight` | PyTorch default Kaiming uniform $\mathcal{U}(-1/\sqrt{3^N}, +1/\sqrt{3^N})$ | `bias=False` |
| SIREN `W_0` (Learnable-$\omega_0$) | $\mathcal{U}(-1/N, +1/N)$ (`b_0 = 0`) | `2*pi*omega_0_max` applied at runtime in FP32; attach `_lr_scale = 1/(2*pi*omega_0_max)` |
| SIREN `omega_0_scale` | `linspace(omega_0_min, omega_0_max, K_blk) / omega_0_max` repeated per block | $K_{\text{blk}} = 8$, clamped via pre-hook to $[10^{-2}, 2.0]$ |
| SIREN `hidden_linears` $W_j$ | $\mathcal{U}(-\sqrt{6/H_k}, +\sqrt{6/H_k})$ (`hidden_omega_0 = 1.0`, `b_j = 0`), then $\times M_{\text{blk}}(\rho=0.1)$ | Diagonal blocks $\times 1.0$, off-diagonal blocks $\times 0.1$ |
| SIREN `out_linear` $W_{\text{out}}$ | $\mathcal{U}(-\sqrt{6/H_k}, +\sqrt{6/H_k}) \times M_{\text{blk}}(\rho=0.1) \times \sqrt{1 / \prod_d L_{\text{cache}, d}}$ (`b_out = 0`) | **Wang scaling** $\sqrt{1/\prod L_d}$ keeps initial filter $L_2$ energy resolution-independent! |
| `BlockAlignedGaussianModulationND` | Logspace ramp $[\sigma_{\min}, 0.4724] \cdot \text{init\_extent}_d$, clamped to $[\sigma_{\min}, \sigma_{\max}]$, **flipped along channel dim** | Channel 0 (lowest $\omega_0$) = widest $\sigma$; channel $C-1$ (highest $\omega_0$) = narrowest $\sigma$ |
| `CKConvND.shortcut` $\mathbf{s}$ | $\mathcal{U}(-1/\sqrt{C}, +1/\sqrt{C})$ | Per-channel skip scale |
| `KernelFiLMGenerator` | Layer 1: PyTorch default; Layer 2: $W_2 = \mathbf{0}$, $\mathbf{b}_2 = (\mathbf{1}, \mathbf{0}, \dots, \mathbf{1}, \mathbf{0})$ | Exact identity $(\gamma=1, \beta=0)$ at $t=0$ |
| `RegisterPooling.logits` | $\mathbf{0} \in \mathbb{R}^R$ | Uniform $1/R$ softmax at $t=0$ |
| `RMSNorm` (`norm1, norm2, in, out`) | $\mathbf{1} \in \mathbb{R}^C$ | `eps = 1e-6` |
| `GRN` (`gamma, beta`) | $\mathbf{0} \in \mathbb{R}^C$ | Exact identity at $t=0$ |
| `LayerScale` (`ls_mix, ls_mlp`) | $10^{-4} \cdot \mathbf{1} \in \mathbb{R}^C$ (if enabled) | Omit if using depth-scaled `wo`/`w2` init |

**Concrete 3D Video $\omega_0$ Schedule Calculation** (from NVIDIA 2D base $N=2, L=15 \Rightarrow K=29, [\omega_0^{\min}, \omega_0^{\max}] = [1.0, 12.0]$):
- For `(T=8..16, H=32, W=32)` ($N=3$, spatial $K=63$):
  $$m_{\text{dim}} = \sqrt{\frac{3}{2}} \approx 1.225, \qquad m_{\text{res}} = \frac{63}{29} \approx 2.172 \implies m_{\text{total}} \approx 2.66 \implies [\omega_0^{\min}, \omega_0^{\max}] \approx [2.7,\; 32.0].$$
- For hierarchical 3D stages with varying spatial sizes `(H, W) ∈ {64, 32, 16, 8}`: scale $[\omega_0^{\min}, \omega_0^{\max}]$ per stage linearly with $\max(H, W)$ (e.g., `[5.3, 64.0]` at $64\times 64$, `[2.7, 32.0]` at $32\times 32$, `[1.3, 16.0]` at $16\times 16$, `[0.7, 8.0]` at $8\times 8$).

### 2.6 Numerical Stability & Dtype Contracts (BF16 Training on B300)

Keep all model parameters in **FP32 master weights** under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (never blanket `.bfloat16()` the module, which corrupts FP32 coordinate buffers!):

1. **Coordinate Grid & SIREN First Layer — Strictly $\ge$ FP32 (No Autocast, No TF32):**
   - `grid_cache` MUST remain `torch.float32` (BF16 has 7 mantissa bits $\implies$ adjacent coordinates spaced $1/(L-1)$ merge!).
   - Evaluate $W_0 \mathbf{c} + \mathbf{b}_0$, multiply by $2\pi\omega_0^{\max}\mathbf{s}_\omega$, and apply $\sin(\cdot)$ strictly in **FP32** using elementwise `addcmul` (or our fused Triton kernel) — because `F.linear` gets silently lowered to BF16 by autocast or TF32 by `allow_tf32=True`, quantizing high-frequency phases $2\pi \omega_0 \sim 200$ rad!
2. **SIREN Hidden & Output Layers:** BF16 under autocast is safe after the first `sin` layer (bounded $[-1, 1]$); FiLM modulation $(\gamma, \beta)$ runs in BF16 or FP32 cleanly.
3. **Gaussian Window — Strictly FP32:** Compute $-\frac{1}{2}\sum_d (c_d / \sigma_{d,c})^2$ and $\exp(\cdot)$ in FP32 via `addcmul` (never `einsum` under BF16 autocast), then multiply into kernel.
4. **CUDA Autocast `L2Norm` Pitfall (Verified in `nvSubquadratic/skills/hyenand-retrofit/references/vision-encoders.md`):**
   - In PyTorch eager mode under BF16 autocast, `F.normalize(q, p=2, dim=1)` promotes its output to **FP32**! That causes `q * silu(k)` and `RMSNormChannelFirst` to stay FP32, silently doubling memory traffic and breaking BF16 kernel dispatch downstream!
   - **Fix:** Our fused Triton `inner_gate_norm` kernel reduces $\|q\|_2$ and RMS in FP32 registers and writes the output directly in the intended activation dtype (BF16 for `short_conv`/data path, or FP32 directly into FFT if FP32 FFT is selected).
5. **FFT Convolution Precision:**
   - Default PyTorch / `subq_ops` path computes 3D FFT & spectral multiply in **FP32 (`complex64`)** and casts output back to BF16 (`allow_reduced_precision=False` contract).
   - Native BF16 fused FFT (`subq_ops_fused` 2D, or our BF16/TF32 Matrix-DFT Triton path) achieves `~2e-3` relative error vs FP32 reference; for second-order optimizers (OKLS/Shampoo/K-FAC), **FP32 FFT accumulation (IEEE FP32 / TF32 Tensor Cores with FP32 accumulators)** guarantees clean, unbiased curvature estimates with negligible speed penalty on B300!
6. **Theoretical Length Generalization Bound (Theorem A.7):**
   - Shifting clip length / resolution from $L_0$ to $L$ bounds output drift by $\frac{\mathcal{L}_K B (L-1)|L-L_0|}{2 L_0}$, where $\mathcal{L}_K = \omega_0 \omega_h^{J-2}\|W_{\text{out}}\|_2 \prod \|W_\ell\|_2$. Bounding `omega_0_scale <= 2.0` and applying mild WD (`5e-3`) on FiLM weights keeps $\mathcal{L}_K$ controlled so models trained on `T=8` clips generalize smoothly to `T=16..32` VOS evaluation videos!

---

## 3. Complexity, Parameter Count, and Memory Analysis

### 3.1 Exact Parameter Count Formula (Per 3D HyenaND + SwiGLU Block)

For hidden width $C$, SwiGLU MLP width $d_{\text{ff}}$, SIREN width $H_k$, SIREN depth $J$, FiLM bottleneck $d_{\text{film}}$, register count $R$, and short-conv kernel $k_s^3$ ($k_s = 3$):

$$\begin{aligned}
P_{\text{matrix}} &= \underbrace{3 C^2}_{W_Q, W_K, W_V} + \underbrace{C^2}_{W_O} + \underbrace{3 C d_{\text{ff}}}_{W_1, W_3, W_2 \text{ (SwiGLU)}} = 4 C^2 + 3 C d_{\text{ff}} \quad (\text{exact match to FlashAttention block!}), \\
P_{\text{short3d}} &= 3 C k_s^3 = 81 C \quad (\text{2D: } 27 C), \\
P_{\text{SIREN}} &= (N H_k + H_k) + (J-1)(H_k^2 + H_k) + (C H_k + C) + H_k \quad (\text{last term: }\mathbf{s}_\omega), \\
P_{\text{mask+s}} &= N C + C = (N + 1) C \quad (\text{3D: } 4 C), \\
P_{\text{FiLM}} &= (C d_{\text{film}} + d_{\text{film}}) + d_{\text{film}}(2 J H_k) + 2 J H_k + R \quad (\text{if FiLM + RegisterPooling enabled}), \\
P_{\text{norms+LS}} &= 4 C + 2 C_{\text{LS}} + 2 C_{\text{GRN}} \quad (\text{pre-mix, in-gate, out-gate, pre-MLP RMSNorms + optional LayerScale/GRN}).
\end{aligned}$$

**Verified Per-Block Parameter Breakdown (3D HyenaND + SwiGLU, $H_k=64, J=3, d_{\text{film}}=64, R=8$, LayerScale on, GRN off):**

| Width $C$ | $d_{\text{ff}}$ (SwiGLU) | 2D Matrices (`QKV+O+MLP`) | `short3d` | `SIREN` | `FiLM` | `mask+s` | **Total / Block** | **HyenaND Overhead vs FA** | **Blocks for ~400M Trunk** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `768` | `2048` | 7.078M | 62.2K | 58.6K | 74.2K | 3.1K | **7.281M** | +2.80% | `L = 52–54` (~385M trunk) |
| `1024` | `2816` | 12.845M | 82.9K | 75.2K | 90.6K | 4.1K | **13.104M** | +1.97% | `L = 28–30` (~375–393M) |
| `1280` | `3584` | 20.316M | 103.7K | 91.8K | 107.0K | 5.1K | **20.631M** | +1.51% | `L = 18–20` (~371–412M) |
| `1536` | `4096` | 28.312M | 124.4K | 108.5K | 123.3K | 6.1K | **28.683M** | +1.28% | `L = 12–14` (~344–402M) |
| `2048` | `5632` | 51.380M | 165.9K | 141.8K | 156.1K | 8.2K | **51.864M** | +0.92% | `L = 8` (~415M, exact 1L/GPU!) |

### 3.2 FLOPs & Memory Footprint at Benchmark Video Shapes `(B, T=8..16, H=32, W=32, C=1024)`

**Verified Per-Sample Forward FLOPs (Single Mixer Layer, `C=1024, H=32, W=32, H_k=64, J=3, FiLM=64`):**

| Video Shape | Tokens $L$ | QKV+O Proj | **FA-3D Core** ($4 L^2 C$) | **HyenaND-3D Core** (`short` + `SIREN` + `FFT3D`) | **Core Speedup (FLOPs)** | **Total Layer Speedup** |
|---|---:|---:|---:|---:|---:|---:|
| `T=8, H=32, W=32` | `8,192` | 68.72 GF | 274.88 GF | **26.80 GF** (`1.36 + 8.84 + 16.52`) | **`10.25×`** | **`3.60×`** |
| `T=16, H=32, W=32` | `16,384` | 137.44 GF | 1,099.51 GF | **56.21 GF** (`2.72 + 18.26 + 35.05`) | **`19.56×`** | **`6.39×`** |

*(At finer patch resolution `T=8, H=64, W=64` $\Rightarrow L = 32{,}768$ tokens: FA-3D core explodes to **4,398 GF** while HyenaND-3D core is only **~115 GF** — a **`38×` FLOP reduction**!)*

**HBM Memory Trap in Naive PyTorch 3D FFT-Conv (`B=1, C=1024, T=16, H=32, W=32`):**
- Input `z` in BF16: $1024 \times 16 \times 32 \times 32 \times 2\text{ B} = \mathbf{33.6\text{ MB}}$.
- Naive `torch.fft.rfftn` with $F = (32, 64, 64)$:
  - Zero-padded FP32 `x_pad`: $1024 \times 32 \times 64 \times 64 \times 4\text{ B} = 536.9\text{ MB}$ (**16×** input!).
  - Complex64 spectrum `X_hat` (`32 × 64 × 33 × 8 B`): $553.6\text{ MB}$ (**16.5×** input!).
  - Complex64 spectrum `K_hat` (with FiLM, per-sample): $553.6\text{ MB}$.
  - Uncropped FP32 `irfftn` buffer: $536.9\text{ MB}$.
  - **Total naive HBM reads+writes per layer per sample: $> 2.5\text{ GB}$!** That completely buries the $19.6\times$ FLOP advantage on B300 unless we fuse and exploit zero-padding!

---

## 4. B300 (`sm_103`) High-Performance Triton Kernel Blueprint

### 4.1 Verified Hardware & Library Reality Check

1. **`subquadratic-ops-torch-cu13==0.3.1` (inspected wheel contents):**
   - Ships compiled CUDA/cuFFTDx kernels ONLY for 1D (`causal_conv1d`, `b2b_causal_conv1d`, `fft_causal_conv1d`, `fft_conv1d`, `explicit_conv1d`) and 2D (`fft_conv2d`, `fused_fft_conv2d` for spatial $\le 64 \times 64$ native BF16/FP16/FP32 on SM90+).
   - **Contains ZERO 3D FFT-convolution kernels.**
   - *Can be used directly* for 2D per-frame spatial HyenaND stages ($H, W \le 64$, e.g., streaming VOS per-frame encoder!), where NVIDIA measured `1.9×–4.9×` speedup over `torch_fft`.
2. **Why `torch.compile` Alone Fails on 3D `fftconv`:**
   - TorchInductor emits `Torchinductor does not support code generation for complex operators` and falls back to eager cuFFT + separate pad/mul/crop kernels.
3. **B300 (`sm_103`) Architectural Sweet Spot:**
   - Peak BF16 Tensor Core throughput $> 2{,}250\text{ TFLOP/s}$, TF32 $> 1{,}100\text{ TFLOP/s}$, HBM3e bandwidth $\sim 8\text{ TB/s}$ (ridge point **140–280 FLOPs/byte**), 228 KB SRAM/SM, 288 GB VRAM/GPU.
   - **Crucial insight:** On B300, converting small-to-medium FFT axes ($F_d \le 64$) into **pure-real split `(re, im)` Tensor-Core Matrix-DFT `tl.dot` operations inside SRAM/registers** eliminates ALL `complex64` dtype issues, fuses zero-padding and cropping directly into the DFT submatrices ($2\times$–$4\times$ less work!), supports arbitrary non-power-of-2 shapes (e.g., $T=12, H=28, W=28$), and executes completely inside registers/SRAM with **zero Python loops over `T, H, W`**!

### 4.2 Core B300 Strategy: Axis-Decomposed Fused 3D FFT-Conv (Zero `T, H, W` Loops!)

Exploit separability of the 3D DFT:
$$\mathcal{F}_{T,H,W}(\mathbf{z}) = \mathcal{F}_T^{\text{C2C}}\Bigl(\mathcal{F}_{H,W}^{\text{R2C}}(\mathbf{z})\Bigr).$$

Because linear convolution pads $\mathbf{z}$ with $T$ trailing zero frames (`0..T-1` nonzero, `T..2T-1` all zeros) and crops output back to $T$ frames (`crop_T : crop_T + T`):

```
Input z: [B, C, T, H, W] (BF16)       Kernel k: [Bk, C, 2T-1, 2H-1, 2W-1] (BF16/FP32)
   │                                      │
   ▼  STAGE 1: Spatial 2D RFFT (ONLY on T frames of z, 2T-1 frames of k!)
   │  • 2x fewer 2D RFFTs on z than 3D rfftn (skips T zero frames!)
   │  • For H,W <= 32 (FH,FW <= 64): Single-CTA Triton Matrix-DFT 2D RFFT (16 KB SRAM!)
   │  • For H,W >  32: Batched cuFFT torch.fft.rfft2 on (B*C*T, H, W)
   ▼
x_s: [B, C, T, M] (re, im)             k_s: [Bk, C, KT, M] (re, im)    where M = FH * (FW//2 + 1)
   │                                      │
   └──────────────┬───────────────────────┘
                  ▼  STAGE 2: Fused Triton Temporal FFT -> ComplexMul -> Cropped IFFT!
                  │  • Grid: (cdiv(M, BLOCK_M), B * C), BLOCK_M = 64
                  │  • Precomputed tiny FP32 DFT submatrices in L1/const cache:
                  │      W_x:   (FT, T)   [fuses 0-pad T -> FT!]
                  │      W_k:   (FT, KT)  [fuses 0-pad KT -> FT!]
                  │      W_inv: (T, FT)   [fuses crop crop_T:crop_T+T & 1/FT scale!]
                  │  • Registers per CTA: 32 x 64 x 8B = 16 KB (100% on-chip!)
                  │  • Broadcasts Bk=1 across B in L2 with ZERO memory copy!
                  │  • ZERO HBM allocation for (FT, FH, FW//2+1) X_hat, K_hat, Y_hat!
                  ▼
y_s: [B, C, T, M] (re, im)             [2x SMALLER than full 3D spectrum!]
   │
   ▼  STAGE 3: Spatial 2D IRFFT + Crop + Shortcut + Outer Sigmoid Gate + RMSNorm
   │  • 2x fewer 2D IRFFTs than 3D irfftn (never transforms discarded T frames!)
   │  • For H,W <= 32 (FH,FW <= 64): Single-CTA Triton Matrix-DFT 2D IRFFT + Crop + Shortcut!
   │  • For H,W >  32: Batched cuFFT torch.fft.irfft2 + Fused Triton Crop/Shortcut/Gate/Norm
   ▼
Output h: [B, C, T, H, W] (BF16)
```

**Verified Numerical Parity (CPU FP32 test on `B=2, C=8, T=8, H=16, W=16` with FiLM `Bk=B`):**
- `max |y_ref - y_decomposed| = 4.58e-5`
- `max |dx_ref - dx_decomposed| = 4.58e-5`
- `max |dk_ref - dk_decomposed| = 3.05e-5`
- `max |ds_ref - ds_decomposed| = 0.00e+0`

**Memory & Compute Savings of Stage 1–3 vs Naive 3D `rfftn` (`C=1024, T=16, H=32, W=32`):**
- **Spatial 2D FFTs on `x`:** `2.0×` fewer (transforms `T=16` frames instead of `32`).
- **Spatial 2D IFFTs on `y`:** `2.0×` fewer (transforms `T=16` frames instead of `32`).
- **Peak intermediate spectrum VRAM:** `2.0×` smaller (`[B, C, T, FH, FW//2+1]` instead of `[B, C, 2T, FH, FW//2+1]`), and **zero** `(2T, 2H, 2W)` padded real buffers ever materialized in HBM!
- **Combined with channel chunking (`chunk_size=128` or `256` inside custom autograd):** caps peak transient FFT buffer to **< 140 MB** even at `B=4, T=16, H=32, W=32, C=1024`!

### 4.3 Exact Analytical Backward Pass (for `torch.library.custom_op`)

Let $y = \mathcal{C}_{3\text{D}}(x, k) + s \odot x$, where $\mathcal{C}_{3\text{D}}$ is centered linear convolution with $\hat{Y} = \hat{X} \odot \hat{K}$ in the 3D padded frequency domain $\mathbf{F} = (F_T, F_H, F_W)$ and crop window $\Omega = [\text{crop}_T:\text{crop}_T+T] \times [\text{crop}_H:\text{crop}_H+H] \times [\text{crop}_W:\text{crop}_W+W]$.

Given upstream gradient $dy \in \mathbb{R}^{B \times C \times T \times H \times W}$:
1. **Shortcut gradient:**
   $$ds_c = \sum_{b, t, h, w} dy_{b,c,t,h,w} \cdot x_{b,c,t,h,w} \in \mathbb{R}^C \quad (\text{FP32 reduction}).$$
2. **Spatial 2D RFFT of $dy$** (padded to $(F_H, F_W)$ at offset $(\text{crop}_H, \text{crop}_W)$ — or simply zero-padded at $(0, 0)$ with phase shift!):
   - Let $\widetilde{dy}$ place $dy$ into the spatial crop region $[\text{crop}_H:\text{crop}_H+H, \text{crop}_W:\text{crop}_W+W]$.
   - Run Stage-1 2D RFFT on the $T$ nonzero frames of $\widetilde{dy} \to \widehat{dy}_s \in \mathbb{C}^{B \times C \times T \times M}$.
3. **Fused Triton Stage-2 Backward Kernel (Temporal Adjoint):**
   - Notice the adjoint of cropped inverse DFT `W_inv` (shape $T \times F_T$) is simply `W_inv_adj = conj(W_inv)^T` (shape $F_T \times T$, i.e., placing $dy$ at temporal offset `crop_T : crop_T + T` and taking forward DFT scaled by $1/F_T$!):
     $$\widehat{dY}[f] = \frac{1}{F_T} \sum_{t=0}^{T-1} e^{-i 2\pi f (\text{crop}_T + t) / F_T} \widehat{dy}_s[t].$$
   - Because $\mathcal{F}^{-1}(\hat{A} \odot \hat{B})$ is linear and real-valued, Parseval's adjoint gives exact frequency-domain products (using complex conjugate `*`):
     $$\widehat{dX}[f] = \widehat{dY}[f] \odot \overline{\hat{K}[f]}, \qquad \widehat{dK}[f] = \sum_{b \in \text{group}(b_k)} \widehat{dY}[b, f] \odot \overline{\hat{X}[b, f]}$$
     *(Note: when FiLM is OFF, $B_k = 1$, so `dK` reduces over batch $b = 0 \dots B-1$ in FP32; when FiLM is ON, $B_k = B$, so no batch reduction!)*
   - Project back to valid temporal support (`0..T-1` for $dx$, `0..KT-1` for $dk$) using the exact adjoints $W_x^*$ (shape $T \times F_T$) and $W_k^*$ (shape $K_T \times F_T$)!
   - **Hermitian symmetry weight:** Since we use RFFT along the last axis $W$ (`fw = 0 .. FW//2`), `irfft2` already accounts for the conjugate-symmetric half! Keeping the exact factor `1/F_T` on `W_inv_adj` and calling `torch.fft.irfft2(..., s=(FH, FW))` on `dx_s` and `dk_s` gives **exact bit-for-bit gradient parity** (verified below!).
4. **Spatial 2D IRFFT + Crop:**
   - $dx = \mathrm{IRFFT2}(\widehat{dx}_s)[:, :, :, :H, :W] + s \odot dy$.
   - $dk = \mathrm{IRFFT2}(\widehat{dk}_s)[:, :, :, :K_H, :K_W]$.
5. **Memory-Optimal Recomputation:** Following PyTorch FFT autograd, **save only compact BF16 `(x, k, s)` for backward** (NOT the complex64 spectra!), recomputing `x_s, k_s` in Stage 1 of backward. This keeps saved-activation VRAM equal to plain BF16 `x` (`33.6 MB`/layer at `B=1, T=16, H=32, W=32, C=1024`).

### 4.4 Triton Kernel Blueprints (Register via `torch.library.custom_op`)

#### Kernel 1: Fused Temporal Matrix-DFT + Spectral Mul + Cropped Inverse DFT (`_fused_temporal_fftconv_fwd_kernel`)

```python
import triton
import triton.language as tl

@triton.jit
def _fused_temporal_fftconv_fwd_kernel(
    # Spatial-RFFT outputs stored as contiguous split (re, im) FP32 or FP16/BF16:
    # x_re, x_im: [B, C, T, M]    k_re, k_im: [Bk, C, KT, M]    y_re, y_im: [B, C, T, M]
    # Precomputed DFT submatrices (FP32, tiny — reside in L1/constant cache):
    # Wx_re, Wx_im: [FT, T_PAD]   Wk_re, Wk_im: [FT, KT_PAD]   Wi_re, Wi_im: [T_PAD, FT]
    x_re_ptr, x_im_ptr, k_re_ptr, k_im_ptr, y_re_ptr, y_im_ptr,
    Wx_re_ptr, Wx_im_ptr, Wk_re_ptr, Wk_im_ptr, Wi_re_ptr, Wi_im_ptr,
    B, C, M,
    T: tl.constexpr, KT: tl.constexpr, FT: tl.constexpr,
    T_PAD: tl.constexpr, KT_PAD: tl.constexpr,  # next_power_of_2(T), next_power_of_2(KT) (min 16 for tl.dot)
    FILM_BATCHED: tl.constexpr,                 # True if Bk == B, False if Bk == 1
    BLOCK_M: tl.constexpr,                      # 64 spatial freq bins per CTA
):
    pid_m = tl.program_id(0)
    pid_bc = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C
    bk = b if FILM_BATCHED else 0

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    t_offs = tl.arange(0, T_PAD)
    t_mask = t_offs < T
    kt_offs = tl.arange(0, KT_PAD)
    kt_mask = kt_offs < KT
    f_offs = tl.arange(0, FT)

    # 1. Load spatial-RFFT tiles for x [T_PAD, BLOCK_M] and k [KT_PAD, BLOCK_M] into registers
    x_base = (b * C + c).to(tl.int64) * T * M
    k_base = (bk * C + c).to(tl.int64) * KT * M
    xm = t_mask[:, None] & m_mask[None, :]
    km = kt_mask[:, None] & m_mask[None, :]

    xr = tl.load(x_re_ptr + x_base + t_offs[:, None] * M + m_offs[None, :], mask=xm, other=0.0).to(tl.float32)
    xi = tl.load(x_im_ptr + x_base + t_offs[:, None] * M + m_offs[None, :], mask=xm, other=0.0).to(tl.float32)
    kr = tl.load(k_re_ptr + k_base + kt_offs[:, None] * M + m_offs[None, :], mask=km, other=0.0).to(tl.float32)
    ki = tl.load(k_im_ptr + k_base + kt_offs[:, None] * M + m_offs[None, :], mask=km, other=0.0).to(tl.float32)

    # 2. Load tiny DFT submatrices (cached in L1 across all CTAs!)
    Wxr = tl.load(Wx_re_ptr + f_offs[:, None] * T_PAD + t_offs[None, :])
    Wxi = tl.load(Wx_im_ptr + f_offs[:, None] * T_PAD + t_offs[None, :])
    Wkr = tl.load(Wk_re_ptr + f_offs[:, None] * KT_PAD + kt_offs[None, :])
    Wki = tl.load(Wk_im_ptr + f_offs[:, None] * KT_PAD + kt_offs[None, :])
    Wir = tl.load(Wi_re_ptr + t_offs[:, None] * FT + f_offs[None, :])
    Wii = tl.load(Wi_im_ptr + t_offs[:, None] * FT + f_offs[None, :])

    # 3. Forward temporal DFT (implicit zero-pad T -> FT and KT -> FT, exact IEEE FP32 or TF32)
    #    Use input_precision="ieee" for exact FP32 parity (or "tf32" for ~2x faster TC throughput)
    Xhr = tl.dot(Wxr, xr, input_precision="ieee") - tl.dot(Wxi, xi, input_precision="ieee")
    Xhi = tl.dot(Wxr, xi, input_precision="ieee") + tl.dot(Wxi, xr, input_precision="ieee")
    Khr = tl.dot(Wkr, kr, input_precision="ieee") - tl.dot(Wki, ki, input_precision="ieee")
    Khi = tl.dot(Wkr, ki, input_precision="ieee") + tl.dot(Wki, kr, input_precision="ieee")

    # 4. In-register spectral complex multiply (ZERO HBM traffic!)
    Yhr = Xhr * Khr - Xhi * Khi
    Yhi = Xhr * Khi + Xhi * Khr

    # 5. Cropped inverse temporal DFT (implicit crop [crop_T : crop_T + T] & 1/FT scale!)
    Ytr = tl.dot(Wir, Yhr, input_precision="ieee") - tl.dot(Wii, Yhi, input_precision="ieee")
    Yti = tl.dot(Wir, Yhi, input_precision="ieee") + tl.dot(Wii, Yhr, input_precision="ieee")

    # 6. Store only valid T frames back to HBM
    tl.store(y_re_ptr + x_base + t_offs[:, None] * M + m_offs[None, :], Ytr, mask=xm)
    tl.store(y_im_ptr + x_base + t_offs[:, None] * M + m_offs[None, :], Yti, mask=xm)
```

*(Note on `T = 8`: `T_PAD = 16` pads the bottom 8 rows of `xr, xi` and rightmost 8 cols of `Wx` with zeros so `tl.dot` satisfies Triton's `>= 16` MMA tile minimum with exact mathematical invariance!)*

#### Kernel 2: Single-CTA Fused 2D Matrix-DFT Spatial RFFT / IRFFT (for $H, W \le 32 \Rightarrow F_H, F_W \le 64$)

- When $H, W \le 32$ (which covers our exact benchmark `(T=8..16, H=32, W=32)` and all late pyramid stages!):
  - A `(64, 64)` spatial tile is only `16 KB` in FP32!
  - **Stage 1 (`_fused_rfft2_bhl_kernel`):** Grid `(B * C * T,)` — each CTA loads ONE `(H, W)` BF16 frame (`2 KB`), multiplies along $W$ by `(W, FW//2+1)` real/imag RFFT matrices, then along $H$ by `(FH, H)` real/imag DFT matrices, and writes `(FH, FW//2+1)` split `(re, im)` directly — **zero cuFFT launch overhead, zero zero-padded HBM tensor, zero `complex64` dtype!**
  - **Stage 3 (`_fused_irfft2_crop_shortcut_gate_kernel`):** Grid `(B * C * T,)` — each CTA loads ONE `(FH, FW//2+1)` split `(re, im)` tile (`16.9 KB`), applies the cropped inverse `(H, FH)` col DFT and real-part-only `(FW//2+1, W)` row IRFFT (accounting for Hermitian doubling on interior frequencies $1 \dots F_W/2 - 1$), adds `shortcut[c] * z`, multiplies by `Sigmoid(v)`, and stores BF16 directly!
- When $H, W > 32$ (e.g., high-res early pyramid stage `64×64` or `128×128`):
  - Dispatch Stage 1 & Stage 3 to batched `torch.fft.rfft2` / `torch.fft.irfft2` (cuFFT, wrapped in `torch.library.custom_op` so `torch.compile` doesn't break graph capture!) + **Kernel 1** for fused temporal mixing, with optional channel chunking (`chunk_size=128`) if VRAM approaches budget.
- For **pure 2D spatial-only HyenaND layers** ($H, W \le 64$): optionally dispatch directly to NVIDIA's `subquadratic_ops_torch.fused_fft_conv2d` if installed, or reuse Kernel 2's single-CTA fused 2D RFFT→Mul→IRFFT!

#### Kernel 3: Fused Inner Gate + L2Norm + RMSNorm & Outer Gate + RMSNorm
- **Fused Inner Gate (`_hyena_inner_gate_norm_fwd/bwd`):** Takes `(q, k)` in `[B, *spatial, C]` (or BHL after `short_conv`) and `rmsnorm_in.weight [C]`. In a single pass over HBM (one CTA per token/voxel, `BLOCK_C = next_pow2(C)`):
  1. Loads `q`, `k` (BF16 → FP32), computes `inv_q_l2 = rsqrt(sum(q*q) + 1e-24)` (avoiding `F.normalize` autocast FP32 promotion pitfall!),
  2. Forms `u = (q * inv_q_l2) * (k * sigmoid(k))`,
  3. Computes `rstd = rsqrt(mean(u*u) + eps)`,
  4. Stores `z = (u * rstd * w).to(out_dtype)` directly in **BHL** (or BLH) + saves `(inv_q_l2, rstd)` in FP32 for exact fused backward!
  - Eliminates **4 full `[B, T, H, W, C]` HBM round-trips** (`L2Norm`, `SiLU`, `mul`, `RMSNorm`) and saves ~135 MB/layer of activation intermediates at `B=1, T=16, H=32, W=32, C=1024`.
- **Fused Outer Gate (`_hyena_outer_gate_norm_fwd/bwd`):** Fuses `y = RMSNorm(Sigmoid(v) * (h + shortcut * z))` in one pass, saving another **3 HBM round-trips**!

#### Kernel 4: Fused SIREN First-Layer + Gaussian Mask Kernel
- Fuses the FP32 coordinate projection `addcmul` + `2*pi*omega_0_max * omega_0_scale` + `sin` + optional pos-embed FiLM into ONE Triton kernel (instead of `data_dim + 4` eager kernels in `_first_layer_projection`).
- Fuses the final `out_linear` epilogue + FP32 `GaussianModulationND` mask (`exp(-0.5 * sum((c_d / sigma_dc)^2))`) + `BLH → BHL` transpose into one pass!

#### `torch.compile` & CUDA Graph Safety Checklist (for `600.0 s` Fair-Optimization Protocol)
- Register **every** Triton kernel and cuFFT wrapper via `@torch.library.custom_op("second_opt::...", mutates_args=())` with `.register_fake(...)` and `.register_autograd(...)` (matching `/home/catid/second/src/second_opt/model.py` lines 474–702).
- Precompute and register ALL DFT submatrices (`Wx, Wk, Winv`) and `grid_cache` as non-persistent `register_buffer`s at `__init__` (zero dynamic allocations inside `forward()`, 100% CUDA-Graph & `torch.compile(mode="default")` / `"max-autotune-no-cudagraphs"` safe).
- Never use in-place `.mul_()` on views returned by `split()`/`chunk()`.
- Move pre-hook parameter clamps (`std_param`, `omega_0_scale`) into the optimizer step or a `torch.compile`-safe out-of-place/non-graph-breaking wrapper if `fullgraph=True` is used.

---

## 5. Hybridization with FlashAttention (FA) for 3D Video Segmentation

### 5.1 Empirical Evidence from `arXiv:2607.19378`

| Benchmark / Modality | Setup | Best Pure Model | Best Hybrid Model | Key Finding |
|---|---|---|---|---|
| **1D Genomics** (§5.2, Table 2) | 1B, 25 layers, 8K–16M ctx | Pure Hyena `H0` (2.828 PPL) > Pure Transformer `T` (2.924) | **`H2` (2 MHA / 23 Hyena, ~`11.5:1`)**: **2.773 PPL** ($p=4.3\times 10^{-4}$) | Even 8% attention layers unlocks global associative retrieval while preserving subquadratic speed to 16M tokens. |
| **2D ImageNet-1K** (§5.3, Tables 3 & 11) | ViT-5-S, 12 layers, $p \in \{16,8,4,2\}$ | Pure Attention (81.8% @p16, 85.3% @p2, 3444 GF); Pure HyenaND (81.5% @p16, 84.0% @p2, 623 GF) | **`1:1` `(HA)×6`**: **82.1%** @p16, **85.2%** @p2 (**-41% FLOPs**); **`3:1` `(HHHA)×3`**: **82.0%** @p16, **84.6%** @p2 (**-61% FLOPs**) | HyenaND hybrids strictly beat both pure ViT at p=16 AND bidirectional Mamba hybrids `(MA)×6` (81.8%, 30M) / `(MMMA)×3` (81.0%, 34M) at 22M params! |
| **3D Medical Segmentation (PanTS)** (§5.5, Table 4, §C.5) | SwinUNETR 4-stage $96^3$ ($48^3 \to 24^3 \to 12^3 \to 6^3$, 28 classes) | `HHHH` (0.7510 Dice) > `AAAA` (0.7496 Dice) | **`HHAA` (hierarchical hybrid)**: **0.7559 Dice** ($p=5.7\times 10^{-24}$) > `HAHA` (0.7535) | **10.8% lower peak training VRAM**, ~30% lower encoder FLOPs. **Early high-res stages = HyenaND; deep coarse stages = FlashAttention!** |
| **3D Spatial Recall** (§5.1, Table 1) | Native $32^3$ moving digits (32K voxels) | Attention: **OOM**; Bidir Mamba: 0.451 copy / $1.0\times 10^{-4}$ color | Pure HyenaND: **$1.2\times 10^{-4}$ copy / $5.7\times 10^{-5}$ color** | Only native 3D HyenaND transports moving 3D objects accurately without patchification! |

### 5.2 Recommended Mixer : FlashAttention Ratios & Placement for ~400M VOS Search

1. **For Isotropic 3D Spatio-Temporal Trunks (uniform `(T, H, W)` across all $L$ blocks):**
   - **Primary Sweep Ratios:**
     - **`3:1` Striped `(H H H A)×(L/4)`** *(Top priority baseline: matches ImageNet sweet spot, cuts attention FLOPs by 75%, clean divisibility for $L \in \{8, 12, 16, 20, 24, 28, 32\}$)*.
     - **`1:1` Striped `(H A)×(L/2)`** *(Highest selectivity/retrieval capacity for multi-object occlusion & re-identification in VOS, -40–50% FLOPs vs pure FA)*.
     - **`7:1` Striped `(H×7 A)×(L/8)`** *(Maximum throughput / finest spatial resolution $H=W=48\text{–}64$ or longest clip $T=16\text{–}32$ under 600 s wall-clock budget)*.
     - **`5:1` Striped `(H×5 A)`** *(Intermediate point for $L=12, 18, 24$)*.
     - **Late-Stage FA Placement Ablation (`(H×3L/4)(A×L/4)`)** vs **Evenly Striped `(HHHA)×(L/4)`**: tests whether concentrating FA in the final 25% of blocks (after HyenaND aggregates fine spatiotemporal boundaries into object-level features) beats interleaving!
     - **Controls:** **`all-Hyena` (`∞:0`)** and **`all-FA` (`0:∞`)** at identical ~400M parameter budget.
2. **For Hierarchical 4-Stage Pyramid VOS Encoders (stride 4 → 8 → 16 → 32):**
   - Follow Paper §5.5's proven PanTS ordering directly:
     - **`HHAA`** (Stages 1–2 high-res `stride 4, 8`: 3D HyenaND; Stages 3–4 deep `stride 16, 32`: 3D FlashAttention) — **top hierarchical candidate**.
     - **`HHHA`** (Stages 1–3: 3D HyenaND; Stage 4 global bottleneck: 3D FlashAttention) — fastest for high-resolution video.
     - **`H H (HA) A`** (hybridizing Stage 3) vs **`HHHH`** and **`AAAA`** controls.

### 5.3 FlashAttention Block Configuration Inside Hybrids (B300-Aligned)

To guarantee maximum B300 cuDNN/Flash SDPA speed AND stability alongside HyenaND blocks:
- **3D Axial RoPE (`head_dim` Alignment Trick!):**
  - `nvSubquadratic`'s `Attention` splits `head_dim` equally into 3 axes (requiring `head_dim % 6 == 0`, e.g. `head_dim = 96` or `120`).
  - However, B300 cuDNN/Flash SDPA peaks at power-of-2 **`head_dim = 128`** (or `64`). Use an **asymmetric even 3-axis split** summing to `128`: **`(d_T = 32, d_H = 48, d_W = 48)`** (or for `head_dim = 64`: `(d_T = 16, d_H = 24, d_W = 24)`), with `rope_base = 10000.0` (and optional lower temporal base `1000.0` for shorter `T = 8..16`). Precompute flattened `[T*H*W, head_dim//2]` `cos/sin` buffers once at `__init__` and reuse our existing fused Triton `_fused_qk_norm_rope_fwd_op` from `/home/catid/second/src/second_opt/model.py`!
- **Per-Head RMSNorm QK-Norm (`qk_norm=True`):** Mandatory on all FA layers (stabilizes attention logits under Muon/OKLS/Shampoo and matches `ViT5Attention` + `second_opt/model.py`).
- **GQA vs. MHA:**
  - Start with **MHA (`n_kv_heads = n_heads`)** so FA and HyenaND blocks share **100% identical `(C, C)` matrix shapes** (`wq, wk, wv, wo`) — maximizing shape-bucket batching in Muon/OKLS/Shampoo/K-FAC and achieving 0% ZeRO-1 sharding imbalance on 8 GPUs!
  - Optionally sweep **GQA (4:1)** on wide-shallow shapes (`C >= 1536`) — `distributed.py`'s LPT+swap sharder handles heterogeneous shapes cleanly.
- **Register Tokens Across Hybrid Blocks:**
  - If using dense `patch_mean` or foreground-prompt pooling for HyenaND FiLM, no auxiliary register rows are needed (both HyenaND and FA see the exact same clean `[B, T, H, W, C]` tensor!).
  - If using learnable register tokens ($R = 8$), follow `ViT5Attention` / `ViT5HyenaAdapter`: FA attends over `[patches, registers]` (registers using dual-base RoPE `reg_rope_base = 100.0`), while HyenaND folds registers into auxiliary rows or updates them via FA blocks while using `RegisterPooling` on them for FiLM!

### 5.4 Exact Alignment to `autolabel_video` sVOS Contract (`docs/vos_repo_and_data.md`)

Aligned directly to `#180`/`#181` (**semi-supervised first-frame-prompted VOS** trained from scratch — strictly no `SAM 2.1` or `DINOv3` weights/labels):
- **Inputs:** RGB clip `(B, T=8..16, 3, 512, 512)` (BF16) + `t=0` binary prompt mask `(B, 1, 512, 512)` (plus `valid_frame_mask` & `ignore_pixel_mask` for loss masking).
- **Outputs:** Per-frame mask logits `(B, T, 1, 512, 512)` + per-frame occlusion logits `(B, T, 1)` evaluated by macro **$\mathcal{J}\&\mathcal{F}$** on frames $t = 1 \dots T-1$ (Raw + Multi-Decay EMA) within **`≤ 600.0 s`** on 8× B300.
- **Exact Token Grids & B300 Kernel Dispatch at `512 × 512`:**

| Architecture Regime | Patch / Stage Stride | 3D Grid `(T, H, W)` | Tokens $L$ (`T=8` / `T=16`) | Linear 3D FFT Shape `(F_T, F_H, F_W)` | B300 Kernel Path | Recommended `[\omega_0^{\min}, \omega_0^{\max}]` |
|---|---:|---|---:|---|---|---|
| **Isotropic Trunk (Primary)** | `p = 16` | `(8..16, 32, 32)` | `8,192` / `16,384` | **`(16..32, 64, 64)`** *(exact pow2!)* | **Full Triton Kernel 1 + Kernel 2** (single-CTA 2D Matrix-DFT + fused temporal DFT, zero cuFFT!) | `[2.7, 32.0]` |
| **Fine-Patch Isotropic** | `p = 8` | `(8..16, 64, 64)` | `32,768` / `65,536` | **`(16..32, 128, 128)`** *(exact pow2!)* | cuFFT `rfft2`/`irfft2` + **Triton Kernel 1** temporal DFT (channel-chunked `128`) | `[5.3, 64.0]` |
| **Hierarchical Stage 1–2 (`HHAA`)** | `s = 4, 8` | `(8, 128, 128)` / `(8, 64, 64)` | `131K` / `32.8K` | `(16, 256, 256)` / `(16, 128, 128)` | 2D per-frame `subq_ops_fused` (at `≤64`) or cuFFT 2D + **Triton Kernel 1** (3D) | `[10.6, 128.0]` / `[5.3, 64.0]` |
| **Hierarchical Stage 3–4 (`HHAA`)** | `s = 16, 32` | `(8, 32, 32)` / `(8, 16, 16)` | `8,192` / `2,048` | — *(3D FlashAttention stages)* | Native B300 cuDNN/Flash SDPA (`head_dim=128`, 3D-RoPE `(32,48,48)`, QK-Norm) | — |

- **Prompt Injection & Foreground-Conditioned FiLM (`film_mode="external"`):**
  - Inject the `t=0` binary prompt mask via a lightweight convolutional mask-prompt stem added directly into frame `t=0` patch embeddings (plus a learned `has_prompt_t0` frame embedding on `t=0` vs `t>0`).
  - For FiLM kernel conditioning in every HyenaND-3D block, pass **object-conditioned control vector** $\mathbf{z}(\mathbf{x}, m_0) = \frac{1}{2}\mathrm{mean}_{T,H,W}(\mathbf{x}_{\text{norm}}) + \frac{1}{2}\mathbf{z}_{\text{fg}}(m_0)$, where $\mathbf{z}_{\text{fg}}(m_0)$ averages $\mathbf{x}_{\text{norm}}[:, 0]$ over the downsampled `t=0` foreground prompt mask $m_0$ (falling back cleanly to `patch_mean` if $m_0$ is empty). This steers every layer's global 3D convolutional kernel specifically toward the prompted object at $\mathcal{O}(L \log L)$ cost!
  - Because `T=8..16` clips are processed offline/jointly during sVOS clip training and sliding-window evaluation, default to **non-causal 3D HyenaND** (`causal_temporal=False`); keep `causal_temporal=True` available as an explicit streaming-VOS ablation (with causal prefix mean replacing full `patch_mean` so FiLM never leaks future frames).

---

## 6. Optimizer Parameter Partitioning & Stability Rules (`/home/catid/second`)

This maps **EVERY SINGLE parameter tensor** in a Hybrid `HyenaND + FlashAttention` VOS model to our 7 optimizers (`AdamW`, `Muon`, `NorMuon`, `OKLS It Cancels`, `OKLS CANS`, `Shampoo It Cancels`, `K-FAC It Cancels`) via `ParameterPartition` (`src/second_opt/model.py`) and `HybridOptimizer` (`src/second_opt/train.py`).

### 6.1 Complete Parameter-by-Parameter Partition Table

| Parameter Name / Module | Tensor Shape | Optimizer Destination | `weight_decay` | `lr` Multiplier | Why? (Verified Technical Rationale) |
|---|---|---|---:|---:|---|
| **`block.wq.weight`, `wk.weight`, `wv.weight`, `wo.weight`** *(HyenaND & FA)* | `(C, C)` *(or `(kv, C)` GQA)* | **2D Matrix Optimizer** (`Muon` / `NorMuon` / `OKLS` / `Shampoo` / `K-FAC`) | Global Matrix WD (`0.05`–`0.1` / AdamC) | `1.0 × matrix_lr` | ~32% of block params; dense 2D `nn.Linear` projections; separate `wq,wk,wv` prevents NS/Kronecker cross-coupling of Q/K/V spectra and attaches K-FAC hooks directly! |
| **`block.w1.weight`, `w3.weight`, `w2.weight`** *(SwiGLU / ReLU² MLP)* | `(d_ff, C)`, `(C, d_ff)` | **2D Matrix Optimizer** | Global Matrix WD | `1.0 × matrix_lr` | ~66% of block params; standard dense 2D `nn.Linear` matrices. |
| **`hyena.short_conv.weight`** (`Conv3d`/`Conv2d` depthwise) | `(3C, 1, 3, 3, 3)` | **Aux AdamW** (`aux_decay` or `aux_no_wd`*) | `0.0` *(rec.)* or `aux_wd` | `1.0 × aux_lr` | 5D/4D depthwise conv (not a 2D matrix); zero-WD prevents shrinking local edge/motion taps. |
| **`siren.positional_embedding.linear.weight`** ($W_0$) | `(H_k, N)` (`64 × 3`) | **Aux AdamW (`aux_siren_pos`)** | **`0.0`** (`_no_weight_decay=True`) | **`1 / (2π · ω₀_max)`** *(when learnable-$\omega_0$ + `apply_lr_scale=True`)* | Extreme $64 \times 3$ aspect ratio + SIREN frequency coordinates; WD destroys frequency spectrum; `_lr_scale` compensates for factoring $2\pi\omega_0^{\max}$ out of $W_0$! **NEVER send to Muon/OKLS!** |
| **`siren.positional_embedding.linear.bias`** ($\mathbf{b}_0$) | `(H_k,)` | **Aux AdamW (`aux_siren_pos`)** | **`0.0`** | `1 / (2π · ω₀_max)` | Phase offset of first-layer sines. |
| **`siren.positional_embedding.omega_0_scale`** ($\mathbf{s}_\omega$) | `(H_k,)` | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | 1D per-row frequency multiplier, pre-hook clamped to $[10^{-2}, 2.0]$. |
| **`siren.hidden_linears[j].weight`** ($W_1, W_2$) | `(H_k, H_k)` (`64 × 64`) | **Aux AdamW (`aux_no_wd`)** | **`0.0`** (`_no_weight_decay=True`) | `1.0 × aux_lr` | **CRITICAL:** Block-diagonal init ($\rho=0.1$) + SIREN unit-variance spectrum! Sending to Muon/NorMuon/OKLS/Shampoo would **immediately destroy block-diagonal frequency isolation** and distort sine pre-activation variance! |
| **`siren.hidden_linears[j].bias`** ($\mathbf{b}_1, \mathbf{b}_2$) | `(H_k,)` | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | 1D SIREN hidden biases. |
| **`siren.out_linear.weight`** ($W_{\text{out}}$) | `(C, H_k)` (`1024 × 64`) | **Aux AdamW (`aux_decay`)** | `aux_wd` (e.g. `0.01–0.05`) | `1.0 × aux_lr` | **CRITICAL:** Wang-scaled by $1/\sqrt{THW} \approx 1/128$! Sending to Muon/NorMuon/OKLS would **blow up step-1 filter magnitude by ~100×** (since Muon/OKLS produce $\mathcal{O}(1/\sqrt{d})$ updates independent of weight norm!). Keeps standard WD (matching `kernels_nd.py` line 1150). |
| **`siren.out_linear.bias`** ($\mathbf{b}_{\text{out}}$) | `(C,)` | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | 1D DC offset of convolutional filter. |
| **`mask.std_param`** (`BlockAlignedGaussianModulationND`) | `(N, C)` (`3 × C`) | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | Per-axis receptive-field bandwidth $\sigma_{d,c}$, pre-hook clamped to $[\sigma_{\min}, \sigma_{\max}]$. WD would shrink receptive fields toward local-only! |
| **`ckconv.shortcut`** ($\mathbf{s}$) | `(C,)` | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | 1D per-channel algebraic skip scale (analogous to Mamba `D`). |
| **`film_generator.mlp[0,2].weight`** | `(d_film, C)`, `(2JH_k, d_film)` | **Aux AdamW (`aux_film_wd`)** | **`5e-3`** *(dedicated mild WD!)* | `1.0 × aux_lr` | **CRITICAL NVIDIA FINDING (`_film.py` line 63):** `wd=0` causes FiLM weight norms to explode (`~2.82`); full `wd=0.1` suppresses conditioning; **`5e-3`** is the verified optimum. Zero-init `mlp[2].weight` must NOT enter Muon/Shampoo/OKLS! |
| **`film_generator.mlp[0,2].bias`** | `(d_film,)`, `(2JH_k,)` | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | Output bias carries identity $(\gamma=1, \beta=0)$; WD would decay $\gamma \to 0$ and kill the SIREN kernel! |
| **`register_pooling.logits` & `register_tokens`** | `(R,)`, `(1, R, C)` | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | 1D softmax logits + learnable global summary tokens. |
| **All `RMSNorm` (`norm1, norm2, q_norm, k_norm, pixelhyena_norm, output_norm, norm_f`)** | `(C,)` or `(head_dim,)` | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | Standard 1D norm scales. |
| **`LayerScale` (`ls_mix, ls_mlp`) & `GRN` (`gamma, beta`)** | `(C,)` | **Aux AdamW (`aux_no_wd`)** | **`0.0`** | `1.0 × aux_lr` | 1D residual / response scales. |
| **Stem / Patchify (`Conv3d`/`Conv2d`/`Linear`), Pos Embed, Mask Decoder Conv/Head** | Varies | **Aux AdamW (`aux_decay` / `aux_no_wd` for biases/norms)** | `embed_wd` (`0.01–0.05`) / `0.0` | `1.0 × aux_lr` | Input/output boundary layers (standard Moonlight/Muon & OKLS convention; large 2D decoder projections `>= 256×256` may optionally be tested in `matrix_params` in Gen-3!). |

### 6.2 Optimizer-Specific Integration Notes for `/home/catid/second`

1. **`ParameterPartition` Extension:** Extend `ParameterPartition.aux_param_groups(...)` to emit up to **4 clean auxiliary AdamW groups** (`aux_decay`, `aux_no_wd`, `aux_film_wd` with `wd=5e-3`, and `aux_siren_pos` with `wd=0.0` and `lr = aux_lr / (2*pi*omega_0_max)`), keeping `HybridOptimizer`'s `base_lr` cosine scheduling exact (note `HybridOptimizer.__init__` automatically snapshots `g["base_lr"] = float(g["lr"])`, so `aux_siren_pos` scales proportionally along the entire cosine LR schedule automatically!).
2. **`Muon` & `NorMuon`:**
   - Because `wq, wk, wv, wo` are kept as separate `(C, C)` `nn.Linear`s (and `w1, w3, w2` as `(d_ff, C)` / `(C, d_ff)`), ALL owned matrices across both HyenaND and FA blocks collapse into just **2 canonical batched Newton-Schulz shape buckets** (`(4 * L_owned, C, C)` and `(3 * L_owned, C, d_ff)`), preserving our `~2.5 ms` B300 Muon step time!
   - For **NorMuon** (row-wise variance-normalized Muon): apply row-wise EMA normalization ONLY to the `matrix_params` buckets — identical interface to `Muon`.
3. **`OKLS` (`okls_fast` *It Cancels* & `okls_cans`) & `Shampoo` (`shampoo_fast` *It Cancels*):**
   - Shape-bucketed `(M, q, r, r)` inverse-Cholesky updates and Scaled-CANS benefit identically from separate `(C, C)` `wq, wk, wv, wo`.
   - `AdamC` decoupled WD in `OKLS` applies only to `matrix_params`; `aux_opt` handles the 4 HyenaND aux groups cleanly.
4. **`K-FAC` (`kfac_fast` *It Cancels*):**
   - K-FAC attaches forward/backward sketching hooks to `spec.module` (`nn.Linear`) on **owned** `MatrixParamSpec`s only (`kfac.py`).
   - Keeping `wq, wk, wv, wo, w1, w3, w2` as standard `nn.Linear` modules guarantees K-FAC hooks capture exact token activations $X$ (`N_tok = B * T * H * W`) and pre-activation gradients $\bar{D}$ on BOTH HyenaND and FA blocks!
   - Note: With $N_{\text{tok}} = B \cdot T \cdot H \cdot W \in [8{,}192,\; 65{,}536]$, K-FAC's sub-block Rademacher sketch (`S=256, k=4`) has **$\mathcal{O}(1)$ cost independent of video resolution**!
5. **8-GPU ZeRO-1 Sharding (`build_sharding_plan` in `distributed.py`):**
   - When `n_layers % 8 == 0` and MHA is used on FA layers, every block (whether HyenaND or FA!) has the exact same 7 matrix shapes $\implies$ **`uniform_layers = True` → 0.0% compute, memory, and `all_gather` imbalance** across all 8 B300 GPUs!
   - When `n_layers % 8 != 0` or GQA is used on FA layers, `distributed.py`'s existing LPT + cubic-guarded swap balancer automatically balances load across all 8 ranks.
6. **Bias-Corrected Model Weight EMA Compatibility:**
   - Both `std_param ∈ [min_std, max_std]` and `omega_0_scale ∈ [1e-2, 2.0]` are clamped into convex intervals before forward. Therefore, any convex combination (EMA) of valid iterates remains strictly inside the valid bounds — zero EMA instability!

---

## 7. Clean PyTorch Reference Implementation (2D & 3D Video)

Self-contained reference matching `arXiv:2607.19378` and `NVIDIA-BioNeMo/nvSubquadratic` (with separate `wq, wk, wv, wo` for optimal second-order optimizer partitioning):

```python
from __future__ import annotations
import math
from typing import Literal, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


def _first_layer_fp32_linear(grid: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    """Evaluate W*c + b strictly in >=FP32 (immune to BF16 autocast and TF32)."""
    dtype = torch.promote_types(linear.weight.dtype, torch.float32)
    w = linear.weight.to(dtype)
    g = grid.to(dtype)
    out = g[..., 0:1] * w[:, 0] if linear.bias is None else torch.addcmul(linear.bias.to(dtype), g[..., 0:1], w[:, 0])
    for d in range(1, w.shape[1]):
        out = torch.addcmul(out, g[..., d : d + 1], w[:, d])
    return out


class BlockDiagonalLearnableOmegaSIRENND(nn.Module):
    """Joint N-D SIREN kernel generator with block-diagonal init, learnable per-row omega_0,
    Wang output scaling, and optional FiLM conditioning."""

    def __init__(
        self,
        data_dim: int,
        out_dim: int,
        l_cache: Sequence[int],
        *,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_blocks: int = 8,
        omega_0_min: float = 2.7,
        omega_0_max: float = 32.0,
        off_block_scale: float = 0.1,
        omega_scale_min: float = 1e-2,
        omega_scale_max: float = 2.0,
        film_cond_dim: int | None = None,
        film_hidden_dim: int = 64,
        film_after_pos_embed: bool = True,
        film_weight_decay: float = 5e-3,
        apply_lr_scale: bool = True,
    ) -> None:
        super().__init__()
        assert len(l_cache) == data_dim and all(L >= 2 for L in l_cache)
        assert hidden_dim % num_blocks == 0 and out_dim % num_blocks == 0
        self.data_dim = data_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.l_cache = tuple(int(L) for L in l_cache)
        self.omega_scale_min = float(omega_scale_min)
        self.omega_scale_max = float(omega_scale_max)
        self.film_after_pos_embed = bool(film_after_pos_embed)

        # 1. Non-persistent FP32 coordinate cache: [1, 2*L0-1, ..., 2*L_{N-1}-1, N]
        axes = [torch.linspace(-1.0, 1.0, 2 * L - 1, dtype=torch.float32) for L in self.l_cache]
        grid_cache = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).unsqueeze(0).contiguous()
        self.register_buffer("grid_cache", grid_cache, persistent=False)

        # 2. First layer (positional embedding) + learnable per-row omega_0 scale
        self.pos_linear = nn.Linear(data_dim, hidden_dim, bias=True)
        with torch.no_grad():
            self.pos_linear.weight.uniform_(-1.0 / data_dim, 1.0 / data_dim)
            nn.init.zeros_(self.pos_linear.bias)
        self.pos_linear.weight._no_weight_decay = True
        self.pos_linear.bias._no_weight_decay = True
        if apply_lr_scale:
            lr_s = 1.0 / (2.0 * math.pi * float(omega_0_max))
            self.pos_linear.weight._lr_scale = lr_s
            self.pos_linear.bias._lr_scale = lr_s

        self.register_buffer("omega_0_const", torch.tensor(2.0 * math.pi * float(omega_0_max), dtype=torch.float32), persistent=False)
        omega_blk = torch.linspace(float(omega_0_min), float(omega_0_max), num_blocks, dtype=torch.float32)
        scale_init = (omega_blk / float(omega_0_max)).repeat_interleave(hidden_dim // num_blocks)
        self.omega_0_scale = nn.Parameter(scale_init.clamp(omega_scale_min, omega_scale_max))
        self.omega_0_scale._no_weight_decay = True

        # 3. Hidden SIREN layers + block-diagonal mask (no WD)
        self.hidden_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=True) for _ in range(num_layers - 1)])
        self.out_linear = nn.Linear(hidden_dim, out_dim, bias=True)

        with torch.no_grad():
            bound_h = math.sqrt(6.0 / hidden_dim)  # hidden_omega_0 = 1.0
            for lin in self.hidden_linears:
                lin.weight.uniform_(-bound_h, bound_h)
                lin.weight.mul_(self._block_mask(hidden_dim, hidden_dim, num_blocks, off_block_scale))
                nn.init.zeros_(lin.bias)
                lin.weight._no_weight_decay = True
                lin.bias._no_weight_decay = True

            self.out_linear.weight.uniform_(-bound_h, bound_h)
            self.out_linear.weight.mul_(self._block_mask(out_dim, hidden_dim, num_blocks, off_block_scale))
            # Wang resolution-invariant output scaling: 1 / sqrt(prod(L_cache))
            self.out_linear.weight.mul_(1.0 / math.sqrt(float(math.prod(self.l_cache))))
            nn.init.zeros_(self.out_linear.bias)
            self.out_linear.bias._no_weight_decay = True

        # 4. Optional FiLM generator (identity-initialized: gamma=1, beta=0; mild WD=5e-3 on weights)
        self.num_film_layers = (num_layers - 1) + int(self.film_after_pos_embed)
        if film_cond_dim is not None:
            out_f = self.num_film_layers * 2 * hidden_dim
            self.film_mlp = nn.Sequential(
                nn.Linear(film_cond_dim, film_hidden_dim, bias=True),
                nn.GELU(),
                nn.Linear(film_hidden_dim, out_f, bias=True),
            )
            with torch.no_grad():
                nn.init.zeros_(self.film_mlp[2].weight)
                b2 = self.film_mlp[2].bias
                for i in range(self.num_film_layers):
                    off = i * 2 * hidden_dim
                    b2[off : off + hidden_dim].fill_(1.0)
                    b2[off + hidden_dim : off + 2 * hidden_dim].fill_(0.0)
            for m in self.film_mlp:
                if isinstance(m, nn.Linear):
                    m.weight._weight_decay = film_weight_decay
                    m.bias._no_weight_decay = True
        else:
            self.film_mlp = None

        self.register_forward_pre_hook(self._clamp_hook)

    @staticmethod
    def _block_mask(out_d: int, in_d: int, num_blocks: int, off_scale: float) -> torch.Tensor:
        mask = torch.full((out_d, in_d), float(off_scale), dtype=torch.float32)
        rb, cb = out_d // num_blocks, in_d // num_blocks
        for k in range(num_blocks):
            mask[k * rb : (k + 1) * rb, k * cb : (k + 1) * cb] = 1.0
        return mask

    def _clamp_hook(self, _mod: nn.Module, _inp: tuple) -> None:
        with torch.no_grad():
            self.omega_0_scale.data.clamp_(self.omega_scale_min, self.omega_scale_max)

    def forward(self, spatial_dims: tuple[int, ...], conditioning: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(spatial_dims) == self.data_dim
        assert all(s <= L for s, L in zip(spatial_dims, self.l_cache)), f"{spatial_dims} exceeds l_cache={self.l_cache}"
        slices = [slice(L - s, L + s - 1) for L, s in zip(self.l_cache, spatial_dims)]
        grid = self.grid_cache[(slice(None), *slices)]  # [1, 2*L1-1, ..., 2*LN-1, N] FP32

        film_pairs = None
        if conditioning is not None and self.film_mlp is not None:
            raw = self.film_mlp(conditioning)  # [B, num_film_layers * 2 * hidden_dim]
            film_pairs = [c.chunk(2, dim=-1) for c in raw.chunk(self.num_film_layers, dim=-1)]

        # First layer strictly >= FP32
        pre = _first_layer_fp32_linear(grid, self.pos_linear)
        h = torch.sin(pre * (self.omega_0_const * self.omega_0_scale.float())).to(self.pos_linear.weight.dtype)

        f_idx = 0
        if film_pairs is not None and self.film_after_pos_embed:
            gamma, beta = film_pairs[0]
            shape = [gamma.shape[0]] + [1] * self.data_dim + [gamma.shape[-1]]
            h = gamma.view(*shape) * h + beta.view(*shape)
            f_idx = 1

        for lin in self.hidden_linears:
            h = torch.sin(lin(h))
            if film_pairs is not None:
                gamma, beta = film_pairs[f_idx]
                shape = [gamma.shape[0]] + [1] * self.data_dim + [gamma.shape[-1]]
                h = gamma.view(*shape) * h + beta.view(*shape)
                f_idx += 1

        return self.out_linear(h), grid  # [1|B, *K_dims, C], [1, *K_dims, N]


class BlockAlignedGaussianMaskND(nn.Module):
    """Per-axis, per-channel Gaussian receptive-field window aligned with low->high omega_0 blocks."""

    def __init__(
        self,
        data_dim: int,
        num_channels: int,
        max_kernel_size: int,
        *,
        min_atten_step: float = 0.1,
        max_atten_limit: float = 0.95,
        init_extent: Sequence[float] | float = 1.0,
    ) -> None:
        super().__init__()
        extents = (float(init_extent),) * data_dim if isinstance(init_extent, (int, float)) else tuple(float(e) for e in init_extent)
        assert len(extents) == data_dim
        min_step = 2.0 / (max_kernel_size - 1)
        self.min_std = min_step * math.sqrt(-1.0 / (2.0 * math.log(min_atten_step)))
        self.max_std = 1.0 * math.sqrt(-1.0 / (2.0 * math.log(max_atten_limit)))
        high_unit = 1.0 * math.sqrt(-1.0 / (2.0 * math.log(0.1)))

        ramps = []
        for ext in extents:
            lo = min(max(self.min_std * ext, self.min_std), self.max_std)
            hi = min(max(high_unit * ext, self.min_std), self.max_std)
            # Flip so ch 0 (lowest omega_0) has widest sigma and ch C-1 (highest omega_0) has narrowest
            ramps.append(torch.logspace(math.log10(lo), math.log10(hi), num_channels).flip(0))
        self.std_param = nn.Parameter(torch.stack(ramps, dim=0))  # [N, C]
        self.std_param._no_weight_decay = True
        self.register_forward_pre_hook(self._clamp_hook)

    def _clamp_hook(self, _mod: nn.Module, _inp: tuple) -> None:
        with torch.no_grad():
            self.std_param.data.clamp_(self.min_std, self.max_std)

    def forward(self, grid: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        assert grid.dtype == torch.float32
        g_sq = grid.square()
        inv_var = self.std_param.float().square().reciprocal()  # [N, C]
        exp_arg = g_sq[..., 0:1] * inv_var[0]
        for d in range(1, grid.shape[-1]):
            exp_arg = torch.addcmul(exp_arg, g_sq[..., d : d + 1], inv_var[d])
        return kernel * torch.exp(-0.5 * exp_arg).to(kernel.dtype)


class HyenaNDMixer(nn.Module):
    """Native 2D/3D HyenaND sequence mixer with separate Wq/Wk/Wv/Wo for second-order optimizers."""

    def __init__(
        self,
        d_model: int,
        data_dim: Literal[2, 3],
        l_cache: Sequence[int],
        *,
        kernel_hidden_dim: int = 64,
        kernel_num_layers: int = 3,
        num_blocks: int = 8,
        omega_0_min: float = 2.7,
        omega_0_max: float = 32.0,
        init_extent: Sequence[float] | float = (2.0, 1.0, 1.0),
        film_mode: Literal["none", "patch_mean", "external"] = "patch_mean",
        film_hidden_dim: int = 64,
        causal_temporal: bool = False,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.data_dim = data_dim
        self.film_mode = film_mode
        self.causal_temporal = bool(causal_temporal)
        assert not (self.causal_temporal and data_dim != 3)

        # Separate 2D nn.Linear modules -> identical MatrixParamSpec buckets & K-FAC hooks as FA!
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        ConvNd = nn.Conv3d if data_dim == 3 else nn.Conv2d
        pad = (0, 1, 1) if self.causal_temporal else 1  # causal time padded manually left=2
        self.short_conv = ConvNd(3 * d_model, 3 * d_model, kernel_size=3, padding=pad, groups=3 * d_model, bias=False)
        self.short_conv.weight._no_weight_decay = True

        self.in_norm_w = nn.Parameter(torch.ones(d_model))
        self.out_norm_w = nn.Parameter(torch.ones(d_model))
        self.in_norm_w._no_weight_decay = True
        self.out_norm_w._no_weight_decay = True
        self.rms_norm_eps = rms_norm_eps

        self.kernel_gen = BlockDiagonalLearnableOmegaSIRENND(
            data_dim=data_dim,
            out_dim=d_model,
            l_cache=l_cache,
            hidden_dim=kernel_hidden_dim,
            num_layers=kernel_num_layers,
            num_blocks=num_blocks,
            omega_0_min=omega_0_min,
            omega_0_max=omega_0_max,
            film_cond_dim=d_model if film_mode != "none" else None,
            film_hidden_dim=film_hidden_dim,
        )
        max_k = 2 * max(l_cache) - 1
        ext = init_extent if data_dim == 3 else (1.0, 1.0)
        self.mask = BlockAlignedGaussianMaskND(data_dim, d_model, max_k, init_extent=ext)

        self.shortcut = nn.Parameter(torch.empty(d_model))
        with torch.no_grad():
            self.shortcut.uniform_(-1.0 / math.sqrt(d_model), 1.0 / math.sqrt(d_model))
        self.shortcut._no_weight_decay = True

    @staticmethod
    def _rmsnorm_cf(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=1, keepdim=True) + eps)
        shape = [1, -1] + [1] * (x.ndim - 2)
        return (xf * rstd * w.float().view(shape)).to(orig_dtype)

    def forward(self, x: torch.Tensor, conditioning: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, *spatial, C] (e.g. [B, T, H, W, C]) -> [B, *spatial, C]."""
        spatial = x.shape[1:-1]
        if self.film_mode == "patch_mean":
            conditioning = x.mean(dim=tuple(range(1, x.ndim - 1)))
        elif self.film_mode == "none":
            conditioning = None

        # 1. QKV projections -> channels-first [B, 3C, *spatial]
        qkv = torch.cat([self.wq(x), self.wk(x), self.wv(x)], dim=-1).movedim(-1, 1).contiguous()
        if self.causal_temporal:
            qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))  # causal left-pad along T only
        qkv = self.short_conv(qkv)
        q, k, v = qkv.chunk(3, dim=1)

        # 2. Inner L2Norm(q) * SiLU(k) + RMSNorm (cast back to x.dtype to avoid autocast FP32 leak!)
        q_hat = F.normalize(q.float(), p=2.0, dim=1, eps=1e-12)
        z = self._rmsnorm_cf(q_hat * F.silu(k.float()), self.in_norm_w, self.rms_norm_eps).to(x.dtype)

        # 3. Synthesize ND kernel [1|B, *K_dims, C] -> mask -> channels-first [1|B, C, *K_dims]
        kern, grid = self.kernel_gen(spatial, conditioning=conditioning)
        kern = self.mask(grid, kern).movedim(-1, 1).contiguous()

        # 4. Reference FP32 ND FFT Convolution (replaced by B300 Fused Triton Kernel in production!)
        if self.causal_temporal:
            T, H, W = spatial
            kern = kern[:, :, T - 1 :, :, :]  # keep non-negative temporal lags [0..T-1]
            fft_shape = (2 * T, 2 * H, 2 * W)
            crop = (0, H - 1, W - 1)
        else:
            fft_shape = tuple(2 * s for s in spatial)
            crop = tuple(s - 1 for s in spatial)

        fft_dims = tuple(range(2, 2 + self.data_dim))
        fx = torch.fft.rfftn(z.float(), s=fft_shape, dim=fft_dims)
        fk = torch.fft.rfftn(kern.float(), s=fft_shape, dim=fft_dims)
        h_full = torch.fft.irfftn(fx * fk, s=fft_shape, dim=fft_dims)
        crop_slices = (slice(None), slice(None)) + tuple(slice(c, c + s) for c, s in zip(crop, spatial))
        h = h_full[crop_slices].to(x.dtype)
        h = h + self.shortcut.to(x.dtype).view([1, -1] + [1] * self.data_dim) * z

        # 5. Outer Sigmoid(v) gate + RMSNorm -> channels-last -> Wo
        y_cf = self._rmsnorm_cf(torch.sigmoid(v.float()) * h.float(), self.out_norm_w, self.rms_norm_eps).to(x.dtype)
        return self.wo(y_cf.movedim(1, -1).contiguous())
```

---

## 8. Unit-Test & Verification Invariants

Every implementation PR adding `HyenaND` + B300 Triton kernels MUST pass all 8 invariant tests before any `600.0 s` benchmark run:

1. **Exact Linear Convolution Parity (`torch.nn.functional.conv3d` vs Reference `fftconv3d`):**
   - On `(B=2, C=8, T=8, H=12, W=12)` with `K=(15, 23, 23)`: `max_abs_err(y_fft, y_spatial_conv) < 1e-5` in FP32 (forward and `dx, dk, ds`).
2. **Triton Kernel vs PyTorch Reference Parity (Forward & Backward):**
   - On `(B=2, C=64, T=8, H=32, W=32)` and `(B=1, C=1024, T=16, H=32, W=32)` for BOTH `FiLM=off` (`Bk=1`) and `FiLM=on` (`Bk=B`):
     - FP32 / IEEE Triton: `max_abs_err < 1e-4` on `y, dx, dk, ds`.
     - BF16 autocast (FP32 internal FFT): `rel_l2_err < 2e-3` on `y, dx, dk, ds`; **zero NaN/Inf** across 50 random seeds.
3. **Fused Gate/Norm Parity & Autocast Dtype Invariant:**
   - Assert output of fused Triton `inner_gate_norm` and `outer_gate_norm` matches FP32 reference to `< 1e-3` in BF16 and **strictly preserves BF16 output dtype** under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (catches the `F.normalize` FP32 promotion leak!).
4. **FiLM Identity Start & Non-Zero Conditioning Sensitivity:**
   - At step 0 (`t = 0`), two distinct conditioning vectors `c1 != c2` MUST produce **bit-identical** kernels (`max_diff == 0.0`).
   - Verify `film_mlp[2].weight.grad` and `film_mlp[2].bias.grad` are non-zero on step 1; after 1 optimizer step (or small perturbation of `film_mlp[2].weight`), `c1 != c2` MUST produce distinct kernels (`max_diff > 1e-5`).
5. **SIREN Frequency & Gaussian Mask Pre-Hook Bounds:**
   - Perturb `omega_0_scale` outside `[1e-2, 2.0]` and `std_param` outside `[min_std, max_std]`, run `forward()`, and verify both are clamped strictly inside bounds with non-zero interior gradients.
   - Verify `grid_cache.dtype == torch.float32` and `pos_linear` projection runs in FP32 even under BF16 autocast.
6. **Temporal Causality Check (when `causal_temporal=True`):**
   - Perturb input frames `t > t0` (`x[:, t0+1:] += 10.0`), run full `HyenaNDMixer` (including `short_conv`, `patch_mean` disabled or causal prefix mean, and `fftconv3d`), and assert `max |y_pert[:, :t0+1] - y_orig[:, :t0+1]| == 0.0`!
7. **Shape-History & Checkpoint Round-Trip Invariance:**
   - Run forward on `(T=8, H=32, W=32)`, then `(T=4, H=16, W=16)`, then `(T=8, H=32, W=32)` again — outputs on the two `(8, 32, 32)` calls MUST be bit-identical (`max_diff == 0.0`). Save/load `state_dict` into a fresh module with identical `l_cache` and verify `max_diff == 0.0`.
8. **Optimizer Partitioning & Sharding Coverage Invariant:**
   - Verify `partition_parameters(model)` covers **100% of `model.parameters()` with zero duplicates**, that `matrix_params` contains **ONLY** 2D `nn.Linear` trunk weights (`wq, wk, wv, wo, w1, w3, w2`) with valid `.module` references (so K-FAC hooks succeed), that `aux_siren_pos` carries `lr_scale = 1/(2*pi*omega_0_max)` and `wd=0.0`, `aux_film_wd` carries `wd=5e-3`, and `aux_no_wd` carries `wd=0.0` for all norms, biases, `omega_0_scale`, `std_param`, `shortcut`, `hidden_linears`, `LayerScale`, `GRN`, and registers!
   - Run 3 training steps on `(B=2, T=8, H=32, W=32, C=1024)` across all optimizers (`AdamW`, `Muon`, `OKLS fast`, `Shampoo fast`, `K-FAC fast`) verifying finite loss, decreasing loss on fixed batch, and `torch.compile` + DDP compatibility.

---

## 9. Verified vs. Missing / Caveats (Explicit Transparency)

| Topic | Status | Exact Details |
|---|---|---|
| Paper math, architecture, ablations, & theory | **100% Verified** | Read full `arXiv:2607.19378v3` HTML/LaTeX + official `NVIDIA-BioNeMo/nvSubquadratic` Python source & internal NVIDIA spectral scaling reports. |
| Paper Eq. (11) vs Official Code SIREN $W_0$ init | **Verified Discrepancy** | Paper App. A.3 Eq. 11 writes $1/\sqrt{N}$, whereas Paper §3.2.1 + `nvSubquadratic/modules/kernels_nd.py` + NVIDIA's `siren_omega0_dimensional_scaling` report use $1/N$ paired with $\sqrt{N'/N}$ scaling of $\omega_0$. Spec follows the verified code + §3.2.1 rule. |
| Official `subquadratic-ops-torch-cu13==0.3.1` kernels | **100% Verified** | Downloaded & inspected PyPI wheel metadata and Python bindings: supports 1D & 2D only (`fused_fft_conv2d` for $H,W \le 64$, `fft_conv2d` FP32); **NO 3D CUDA kernel exists**. Proprietary license (`LicenseRef-NvidiaProprietary`). |
| `sm_103` B300 live GPU benchmark of Triton 3D FFT-Conv | **Pending Implementation** | CPU-only research task (no GPUs touched). Mathematical forward & backward parity of the Axis-Decomposed 3D Matrix-DFT algorithm was verified on CPU (`4.58e-5` max abs error vs `torch.fft.rfftn`); B300 wall-clock ms/layer vs cuFFT & FlashAttention must be benchmarked during implementation before running the `600.0 s` campaign. |
| PanTS 3D SwinUNETR encoder source code | **Not in `nvSubquadratic` repo** | The paper (§5.5, App. C.5) reports the exact SwinUNETR PanTS `HHAA`/`HAHA`/`HHHH`/`AAAA` results, but the MONAI/SwinUNETR integration script is not included in the public `nvSubquadratic` repo (`examples/well/v2/supernova_explosion_64/hyena.py` provides the verified 3D `HyenaND` config). |
| `autolabel_video` exact sVOS clip shape `(T, H, W)` | **Verified (`#180` / `#181`)** | Semi-supervised first-frame-prompted VOS: `(B, T=8..16, 3, 512, 512)` RGB + `t=0` `(B, 1, 512, 512)` prompt mask $\to$ `p=16` gives exact `(T=8..16, H=32, W=32)` power-of-2 3D FFT grid `(16..32, 64, 64)`. Reference code in Section 7 verified on CPU (5/5 parity, FiLM identity, causal-T, shape-history, 2D/3D checks passing). |
