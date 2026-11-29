# Algorithmic & Implementation Specification: $O(r^2)$ Cholesky-Accelerated Second-Order Optimizers (Shampoo, OKLS, and K-FAC)

**Target Workspace:** `/home/catid/second`  
**Hardware Target:** 8× NVIDIA B300 SXM6 AC (`sm_103`, 268.6 GiB HBM3e each, NV18 NVLink, PyTorch 2.15.0 + CUDA 13.2 + Triton 3.9.0; see [env_and_benchmark.md](file:///home/catid/second/docs/env_and_benchmark.md))  
**Primary Benchmark Model:** 530M Llama-style Causal LM (`d_model=1536, L=16, n_heads=12, d_head=128, d_ff=4096` SwiGLU, 112 hidden 2D matrices = 14 matrices / 2 layers per GPU)

---

## 1. Source Provenance & Verification Audit

### 1.1 NeurIPS 2026 Poster 154420
- **URL:** `https://neurips.cc/virtual/2026/loc/paris/poster/154420` (canonical: `https://neurips.cc/virtual/2026/poster/154420`, Poster Hall `#P152`)
- **Title:** *"It Cancels: $O(r^2)$ Cholesky Updates for Whitened Operators"* (NeurIPS 2026, Submission `#29421`, OpenReview ID `DiPStsh1m2`)
- **Authors:** Anupama Sridhar, Jack Shi, Ravi Deshpande, Jack Li, Michael P. Snyder, Alexander R. Johansen (Stanford University)
- **Official Code Repository:** `https://github.com/anusridh97/CholeskykernelC-` (package `doublesided_cholesky`)
- **What is directly verified vs. restricted:**
  - **Verified directly:** Title, authors, abstract, venue metadata (from NeurIPS poster HTML); complete mathematical algorithm, rotation/prefix-scan/inverse-factor formulas, tiled descriptor transport, int64 addressing fix F1, memory accounting, and GPU contracts (from `README.md`, `docs/ALGORITHM.md`, `docs/VALIDATION.md`, `src/doublesided_cholesky/{reference.py,csrc/cpu/fast_update.cpp,cuda/inplace.py,cuda/tiled.py,cuda/symmetric_tiled.py,cuda/_vector_kernels.py,csrc/cuda/symmetric_descriptor.cu,csrc/cuda/asymmetric_descriptor.cu}`, and `benchmarks/applications/_corrected/{core.py,refresh.py}`); and full stability analysis, downdate leverage bounds, E1–E6 benchmark tables, and natural-gradient chart formulations (from `rebuttal_results/rebuttal_experiment_report.tex` in commit `6e3e2261`).
  - **Restricted:** The OpenReview camera-ready PDF (`https://openreview.net/pdf?id=DiPStsh1m2`) returned HTTP `403 Forbidden` (login-restricted). Every theorem identity, constant, stability bound, and kernel formula in Section 2 is verified directly from the authors' official codebase and rebuttal LaTeX report and independently checked to machine precision ($\sim 10^{-15}$ in FP64).

### 1.2 OKLS (Online KL Shampoo)
- **Foundational Paper:** Wu Lin et al., *"Understanding and Improving Shampoo and SOAP via Kullback–Leibler Minimization"*, [arXiv:2509.03378](https://arxiv.org/abs/2509.03378) (verified directly from full 25-page PDF).
- **Official Release:** Ashley Zhang, Ben Keigwin, Dhruv Pai, Alec Dewulf (Tilde Research, 2026), *"Online KL Shampoo"* (`https://github.com/tilde-research/online-kl-shampoo-release`; verified directly from `README.md`, `okls/okls_optim.py`, `okls/okls_step.py`, and `okls/scaled_cans_coupled_ns.py`). Note: `blog.tilderesearch.com/blog/online-kl-shampoo` returned HTTP `402`; all algorithmic equations and defaults come directly from the official GitHub implementation and arXiv:2509.03378.

### 1.3 Shampoo & K-FAC Literature References
- **Shampoo:** Gupta, Koren, Singer (ICML 2018); Shi et al., *"A Distributed Data-Parallel PyTorch Implementation of the Distributed Shampoo Optimizer for Training Neural Networks At-Scale"* (Meta AI, arXiv:2309.06497).
- **K-FAC:** Martens & Grosse (ICML 2015); Pauloski et al. (SC20/SC21); Eschenhagen et al., *"Kronecker-Factored Approximate Curvature for Modern Neural Network Architectures"* (NeurIPS 2023).
- **Rational Matrix Roots:** Hale, Higham, Trefethen (SIAM J. Numer. Anal. 2008) elliptic conformal quadrature; Lawson iteratively reweighted minimax fitting.

---

## 2. Core Primitive: "It Cancels" $O(r^2)$ Cholesky & Whitened-Operator Update Engine

### 2.1 Problem Statement & Exact "It Cancels" Derivation
Maintain a real symmetric positive definite (SPD) metric/Gram matrix $G \in \mathbb{R}^{r \times r}$ with lower-triangular Cholesky factorization $G = L L^\top$ (positive diagonal $L_{kk} > 0$) and inverse Cholesky factor $P := L^{-1}$ (lower triangular, $P G P^\top = I_r$, $P^\top P = G^{-1}$), and optionally a (possibly asymmetric) operator $M \in \mathbb{R}^{r \times r}$ in its **double-sided whitened form**:
$$A_w := L^{-1} M L^{-\top} = P M P^\top \in \mathbb{R}^{r \times r}.$$

Given a coupled positive rank-1 perturbation $(z, w) \in \mathbb{R}^r \times \mathbb{R}^r$:
$$G^+ = G + z z^\top = L^+ (L^+)^\top, \qquad M^+ = M + z w^\top,$$
we seek $P^+ = (L^+)^{-1}$ (or $L^+$) and $A_w^+ = (L^+)^{-1} M^+ (L^+)^{-\top}$ in **$O(r^2)$** time instead of $O(r^3)$ fresh Cholesky + two dense triangular solves.

#### Proof of Exact Cancellation (Factor Gauge)
Since $[L \;\mid\; z][L \;\mid\; z]^\top = L L^\top + z z^\top = G^+$, construct a sequence of $r$ orthogonal Givens rotations $Q = G_0 G_1 \cdots G_{r-1} \in \mathbb{R}^{(r+1)\times(r+1)}$, where $G_k$ operates in columns $(k, r+1)$ to zero the $k$-th entry of the trailing vector:
$$[L \;\mid\; z]\, Q = [L^+ \;\mid\; 0].$$
Partition $Q = \begin{pmatrix} Q_{11} & q_{12} \\ q_{21}^\top & q_{22} \end{pmatrix}$ with $Q_{11} \in \mathbb{R}^{r \times r}$. Right-multiplying by $Q^\top = Q^{-1}$ yields:
$$[L \;\mid\; z] = [L^+ \;\mid\; 0]\, Q^\top = \bigl[L^+ Q_{11}^\top \;\big|\; L^+ q_{21}\bigr].$$
Therefore:
1. $(L^+)^{-1} L = Q_{11}^\top$,
2. $v_z := (L^+)^{-1} z = q_{21} = \bigl(Q^\top e_{r+1}\bigr)_{1:r}$,
3. Substituting into $A_w^+$:
$$(L^+)^{-1} M (L^+)^{-\top} = \underbrace{(L^+)^{-1} L}_{Q_{11}^\top} \underbrace{L^{-1} M L^{-\top}}_{A_w} \underbrace{L^\top (L^+)^{-\top}}_{Q_{11}} = Q_{11}^\top A_w Q_{11} = \left(Q^\top \begin{pmatrix} A_w & 0 \\ 0 & 0 \end{pmatrix} Q\right)_{1:r,\,1:r}.$$
All intermediate factors of $L$ and $L^{-1}$ **cancel identically**, giving the exact $O(r^2)$ update:
$$A_w^+ = \left(Q^\top \begin{pmatrix} A_w & 0 \\ 0 & 0 \end{pmatrix} Q\right)_{1:r,\,1:r} + v_z v_w^\top, \qquad v_w := (L^+)^{-1} w.$$

### 2.2 Parallel GPU Reformulation: Inverse-Factor Gauge ($P = L^{-1}$) & Closed-Form Prefix Scans
Sequential Givens mutation of $L$ has $O(r)$ serial depth across columns. Poster 154420 (Section E5 & `docs/ALGORITHM.md`) eliminates the serial dependency across columns by storing the **inverse Cholesky factor** $P = L^{-1}$ (row-major contiguous, explicitly zero upper triangle) and exploiting:
$$G^+ = L(I_r + u u^\top) L^\top, \qquad u := P z \in \mathbb{R}^r, \qquad y := P w \in \mathbb{R}^r.$$
Let $C := \operatorname{chol}(I_r + u u^\top)$ be the unique lower-triangular Cholesky factor of $I_r + u u^\top$. Then:
$$L^+ = L C, \qquad P^+ = (L^+)^{-1} = C^{-1} P, \qquad Q_{11}^\top = C^{-1}, \qquad A_w^+ = C^{-1} A_w C^{-\top} + v_z v_w^\top.$$

Define the prefix sums (with $a_0 = 1$):
$$a_k := 1 + \sum_{j=0}^{k-1} u_j^2, \qquad b_k := a_k + u_k^2 = 1 + \sum_{j=0}^{k} u_j^2 \qquad (k = 0, \dots, r-1).$$
All rotation and transport scalars are **exact closed-form $O(r)$ expressions** from two parallel prefix sums ($\sum u_j^2$ and $\sum u_j y_j$; only one scan when $w = z$):
$$c_k = \sqrt{\frac{a_k}{b_k}}, \qquad s_k = \frac{u_k}{\sqrt{b_k}}, \qquad q_k = \frac{1}{\sqrt{a_k}} = \prod_{j<k} c_j,$$
$$v_{z,k} = (C^{-1} u)_k = \frac{u_k}{\sqrt{a_k b_k}} = s_k q_k, \qquad v_{w,k} = (C^{-1} y)_k = c_k\left(y_k - \frac{u_k}{a_k}\sum_{j<k} u_j y_j\right),$$
$$h_k := s_k q_k = \frac{u_k}{\sqrt{a_k b_k}}, \qquad d_k := -\frac{s_k}{q_k c_k} \equiv -u_k.$$
*(Note: for symmetric updates $w = z$, we have $y = u$ and $v_w = v_z$ identically.)*

The matrix $C^{-1}$ is **lower-triangular semiseparable** (rank-1 below the diagonal):
$$(C^{-1})_{ij} = \begin{cases} c_i & i = j, \\ -c_i \frac{u_i u_j}{a_i} = h_i d_j & i > j, \\ 0 & i < j. \end{cases}$$

Therefore:
1. **Inverse-Factor Update ($P \to P^+$, preserves zero upper triangle, $O(r^2)$):**
   $$P^+_{i,j} = c_i \left(P_{i,j} - u_i q_i^2 \sum_{k=j}^{i-1} u_k P_{k,j}\right) \qquad \text{for } 0 \le j \le i < r, \qquad P^+_{i,j} = 0 \text{ for } j > i.$$
   Every column $j$ (and every batch element $b \in \{0, \dots, B-1\}$) is **100% independent** and updates in place with a single loop-carried register `dot_j`!
2. **Double-Sided Operator Transport ($A_w \to A_w^+$, $O(r^2)$):**
   - **Left sweep** (independent across columns $j$, fused into the $P$-update pass in `inplace.py`):
     $$X_{ij} = c_i A_{w,ij} + s_i p^{\text{left}}_{i-1,j}, \qquad p^{\text{left}}_{i,j} = -s_i A_{w,ij} + c_i p^{\text{left}}_{i-1,j} \quad (p^{\text{left}}_{-1,j} = 0),$$
     equivalently $X_{ij} = c_i A_{w,ij} + h_i \sum_{k < i} d_k A_{w,kj}$.
   - **Right sweep + fused rank-1 outer product** (independent across rows $i$):
     $$A^+_{w,ij} = c_j X_{ij} + s_j p^{\text{right}}_{i,j-1} + v_{z,i} v_{w,j}, \qquad p^{\text{right}}_{i,j} = -s_j X_{ij} + c_j p^{\text{right}}_{i,j-1} \quad (p^{\text{right}}_{i,-1} = 0),$$
     equivalently $A^+_{w,ij} = c_j X_{ij} + h_j \sum_{k < j} d_k X_{ik} + v_{z,i} v_{w,j}$.

### 2.3 Exact Extension to EMA Covariance Updates ($G^+ = \beta_2 G + \alpha z z^\top$)
Optimizers use exponential moving averages (EMA) $S_t = \beta_2 S_{t-1} + (1 - \beta_2) Z_t Z_t^\top$ with $0 < \beta_2 \le 1$. Rather than using hyperbolic downdates (which amplify error by $(1-\ell)^{-1}$, Section 2.6) or rescaling $P$ every step, we use the **unscaled-EMA coordinate**:
Between numerical refresh step $t_0$ and step $t = t_0 + \Delta t$ ($\Delta t \in \{1, \dots, q_{\text{ref}}\}$), define:
$$\widetilde{S}_{\Delta t} := \beta_2^{-\Delta t} S_t = S_{t_0} + \sum_{\tau=1}^{\Delta t} \underbrace{(1 - \beta_2)\beta_2^{-\tau}}_{\gamma_\tau} Z_{t_0+\tau} Z_{t_0+\tau}^\top.$$
For any shift $\sigma \ge 0$, define $\widetilde{G}_{\Delta t} := \widetilde{S}_{\Delta t} + \sigma I = \beta_2^{-\Delta t}(S_t + \beta_2^{\Delta t}\sigma I)$. Then:
1. Every rank-$k$ step is a sequence of $k$ **purely positive** rank-1 updates:
   $$\widetilde{G}_{\Delta t} = \widetilde{G}_{\Delta t - 1} + \sum_{c=1}^{k} \tilde{z}_c \tilde{z}_c^\top, \qquad \tilde{z}_c := \sqrt{\gamma_{\Delta t}}\, Z_{t, :, c}.$$
   Every rotation is **strictly orthogonal** ($c_i^2 + s_i^2 = 1$, non-expansive, unconditionally backward stable), and $P$ is **never** rescaled inside the kernel.
2. For any symmetric operator $M_t$ following the same EMA ($M_t = \beta_2 M_{t-1} + (1-\beta_2) Z_t Z_t^\top$), $\widetilde{M}_{\Delta t} = \beta_2^{-\Delta t} M_t$, so the factor $\beta_2^{-\Delta t}$ **cancels identically** in the whitened operator:
   $$A_w = \widetilde{L}_{\Delta t}^{-1} \widetilde{M}_{\Delta t} \widetilde{L}_{\Delta t}^{-\top} = L_t^{-1} M_t L_t^{-\top}!$$
3. Exact inverse scaling is recovered by a single scalar multiplication at apply time:
   $$(S_t + \beta_2^{\Delta t}\sigma I)^{-1} = \beta_2^{-\Delta t} \widetilde{P}_{\Delta t}^\top \widetilde{P}_{\Delta t},$$
   and for any homogeneous power $-\alpha \in (-1, 0)$ (Section 2.4):
   $$S_t^{-\alpha} = \beta_2^{-\alpha \Delta t} \widetilde{S}_{\Delta t}^{-\alpha}.$$
4. At every $q_{\text{ref}}$ steps (default $q_{\text{ref}} = 25$), we reset $\Delta t \leftarrow 0$ and re-factor from the exact FP32 tracked covariance $S_t$, preventing both $\beta_2^{-\Delta t}$ growth (for $\beta_2 = 0.95, q_{\text{ref}} = 25$, $\beta_2^{-25} = 3.61$) and FP32 accumulation drift.

### 2.4 Zolotarev–Lawson Rational Pole Engine for Symmetric Matrix Roots ($S^{-1/2}$ and $S^{-1/4}$)
**Critical geometric distinction:** While $P^\top P = S^{-1}$ is exact and symmetric positive definite for inverse-metric preconditioning (K-FAC, power $-1$), the inverse Cholesky factor $P = L^{-1}$ itself is **asymmetric** ($P = U S^{-1/2}$ for an orthogonal polar factor $U \neq I$). Applying $P_a G P_b^\top$ directly is **not** guaranteed to be a descent direction ($\langle G, P_a G \rangle$ can be negative).

To obtain a **guaranteed symmetric positive definite** approximation to $S^{-\alpha}$ ($\alpha = 1/2$ for OKLS; $\alpha = 1/4$ for Shampoo) using **exclusively** Poster 154420's $O(r^2)$ Cholesky inverse-factor updates (zero `eigh`, zero SVD, zero 27-GEMM Newton–Schulz loops), we approximate $x^{-\alpha}$ on a normalized spectral interval $[\ell_{\min}, \ell_{\max}]$ via a positive-weight Stieltjes rational sum:
$$S^{-\alpha} = s_0^{-\alpha} \bar{S}^{-\alpha}, \qquad \bar{S} := S / s_0, \qquad \bar{S}^{-\alpha} \approx c_0 I + \sum_{j=1}^{q} w_j \bigl(\bar{S} + \sigma_j I\bigr)^{-1},$$
with $\sigma_j > 0$, $w_j > 0$, and $c_0 \ge 0$. Because each term $(\bar{S} + \sigma_j I)^{-1} = (P^{(j)})^\top P^{(j)}$ is strictly SPD and every weight is positive, $\widehat{S^{-\alpha}}$ is **guaranteed strictly SPD** for every matrix and step, and smoothly saturates at $c_0 + \sum_j w_j/\sigma_j < \infty$ if any eigenvalue approaches $0$ (automatic spectral damping, immune to rank deficiency).

#### Exact Pole & Weight Construction (No External Dependencies; Exact to 16 Digits)
Given $\alpha \in (0, 1)$, interval $[\ell_{\min}, \ell_{\max}]$ (default $[10^{-4}, 4.0]$ for $q_{\text{ref}} = 25, \beta_2 \approx 0.95$), and pole count $q \in \{4, 6\}$:
1. Set $r_{\min} = \ell_{\min} / \ell_{\max}$, modulus $m = 1 - r_{\min}$, and compute the complete elliptic integral $K(\sqrt{m})$ and Jacobi elliptic functions $\operatorname{sn}(u_j, m), \operatorname{cn}(u_j, m)$ via the Arithmetic–Geometric Mean (AGM) at midpoint nodes $u_j = \frac{j - 1/2}{q} K(\sqrt{m})$ for $j = 1, \dots, q$.
2. Place the $q$ Zolotarev/Hale–Higham–Trefethen conformal poles:
   $$\sigma_j = \ell_{\max} \cdot r_{\min} \cdot \left(\frac{\operatorname{sn}(u_j, m)}{\operatorname{cn}(u_j, m)}\right)^2 > 0.$$
3. Compute minimax positive weights $(w_1, \dots, w_q, c_0)$ minimizing $\max_{x \in [\ell_{\min}, \ell_{\max}]} \left|\frac{c_0 + \sum_j w_j/(x+\sigma_j) - x^{-\alpha}}{x^{-\alpha}}\right|$ via 30 iterations of Lawson iteratively reweighted least squares on a 500-point log-spaced grid in $[\ell_{\min}, \ell_{\max}]$.

#### Verified Reference Constants & Accuracy (Interval $[\ell_{\min}, \ell_{\max}] = [10^{-4}, 4.0]$, Verified in FP64)

| Target Power | Poles $q$ | Max Rel. Error on $[10^{-4}, 4.0]$ | All $w_j>0, c_0\ge 0$ | Max Pole $\kappa(\bar{S}+\sigma_j I)$ | Reference Constants (`q=4`) |
|---|---:|---:|:---:|---:|---|
| $x^{-1/2}$ (OKLS) | **4** (default) | **`1.09e-2` (1.09%)** | Yes | `21,316` | $\sigma = [8.7660\mathrm{e}{-5},\; 3.71252\mathrm{e}{-3},\; 0.10774353,\; 4.56308427]$<br>$w = [0.01457463,\; 0.06571568,\; 0.35407293,\; 3.32350738]$, $c_0 = 0.00024380$ |
| $x^{-1/2}$ (OKLS) | 6 (high-acc) | `5.71e-4` (0.057%) | Yes | `29,767` | Computed identically by AGM + Lawson at init |
| $x^{-1/4}$ (Shampoo) | **4** (default) | **`1.13e-2` (1.13%)** | Yes | `21,316` | Same $\sigma$ as above!<br>$w = [0.00088169,\; 0.01188623,\; 0.14073069,\; 3.23062714]$, $c_0 = 0.28448560$ |
| $x^{-1/4}$ (Shampoo) | 6 (high-acc) | `1.29e-3` (0.129%) | Yes | `29,767` | Computed identically by AGM + Lawson at init |

**Key conditioning advantage:** Every shifted pole matrix $\bar{S} + \sigma_j I$ has condition number $\le 21{,}316$ (and poles $j=2,3,4$ have $\kappa \le 1080, 38, 1.9$), staying squarely inside Poster 154420's high-accuracy FP32 regime ($\sim 10^{-5}\text{–}10^{-4}$ drift over $q_{\text{ref}} = 25$ steps).

#### Applying $\widehat{S^{-\alpha}}$ Without Materializing Dense $S^{-\alpha}$
Given $q$ batched lower-triangular inverse factors $P \in \mathbb{R}^{q \times r \times r}$, weights $w \in \mathbb{R}^q$, $c_0 \ge 0$, scalar scale $\eta_{\text{sc}} := s_0^{-\alpha} \beta_2^{-\alpha \Delta t}$, and a matrix $X \in \mathbb{R}^{r \times n}$:
- **Left apply** ($Y = \widehat{S_a^{-\alpha}} X$):
  $$T^{(j)} = P^{(j)} X \quad (j=1\dots q), \qquad Y = \eta_{\text{sc}} \left(c_0 X + \sum_{j=1}^{q} w_j \bigl(P^{(j)}\bigr)^\top T^{(j)}\right).$$
- **Right apply** ($U = Y \widehat{S_b^{-\alpha}}$):
  $$R^{(j)} = Y \bigl(P^{(j)}\bigr)^\top \quad (j=1\dots q), \qquad U = \eta_{\text{sc}} \left(c_0 Y + \sum_{j=1}^{q} w_j R^{(j)} P^{(j)}\right).$$
Executed as **2 batched `torch.bmm` calls** per side (with `P` and `X` optionally cast to BF16/TF32 on Tensor Cores for apply only, accumulating in FP32). On B300 at $r = 1536, q = 4$, one batched apply takes **~0.04–0.08 ms**.

### 2.5 Exact Triton GPU Kernels & Pseudocode
All three fast optimizers share **two batched Triton kernels** directly adapted from Poster 154420 (`src/doublesided_cholesky/cuda/{inplace.py,tiled.py,_vector_kernels.py}`), preserving its exact addressing fix F1 (`int64` indexing before multiplication) and FP32/no-TF32 contract.

#### Kernel 1: Batched Inverse-Factor-Only Rank-1 Update (`batched_cholesky_inv_rank1_update_`)
Used by **Fast Shampoo** and **Fast OKLS** (where $A_w$ is not needed). Operates in place on `P` of shape `(B, r, r)` (contiguous FP32, zero upper triangle) given `z` of shape `(B, r)` (or broadcast `(M, 1, r)` across $q$ poles):
```python
# Step 1 (TF32 disabled): u = P @ z  -> shape (B, r)
with no_tf32():
    u = torch.bmm(P, z.unsqueeze(-1)).squeeze(-1)   # pure FP32, O(B * r^2)

# Step 2 (O(B * r) vector scan in FP32):
u2 = u * u
cum_u2 = torch.cumsum(u2, dim=-1)
a = (1.0 + cum_u2 - u2).clamp_min_(1.0)             # S_{k-1}, guard >= 1
b = (1.0 + cum_u2).clamp_min_(1.0)                  # S_k,     guard >= 1
c = torch.sqrt(a / b)                               # c_k
inv_a = 1.0 / a                                     # q_k^2 = 1 / S_{k-1}

# Step 3 (Single batched Triton kernel, grid = (cdiv(r, TILE_COLS), B)):
@triton.jit
def _batched_pinv_rank1_kernel(P_ptr, u_ptr, c_ptr, inv_a_ptr, r, TILE_COLS: tl.constexpr):
    pid_col = tl.program_id(0).to(tl.int64)
    pid_b   = tl.program_id(1).to(tl.int64)
    cols    = pid_col * TILE_COLS + tl.arange(0, TILE_COLS).to(tl.int64)
    col_mask = cols < r
    mat_base = pid_b * r * r                        # int64 BEFORE mul (Fix F1)
    vec_base = pid_b * r
    dot = tl.zeros((TILE_COLS,), dtype=tl.float32)
    # Only need to start at row = pid_col * TILE_COLS because P is strictly lower triangular!
    start_row = pid_col * TILE_COLS
    for row in tl.range(start_row, r, num_stages=1):
        row64 = row.to(tl.int64)
        mask  = col_mask & (cols <= row64)
        off   = mat_base + row64 * r + cols
        p_val = tl.load(P_ptr + off, mask=mask, other=0.0).to(tl.float32)
        u_r   = tl.load(u_ptr + vec_base + row64).to(tl.float32)
        c_r   = tl.load(c_ptr + vec_base + row64).to(tl.float32)
        ia_r  = tl.load(inv_a_ptr + vec_base + row64).to(tl.float32)
        p_new = c_r * (p_val - u_r * dot * ia_r)
        tl.store(P_ptr + off, p_new, mask=mask)
        dot  += tl.where(mask, u_r * p_val, 0.0)
```
**Crucial lower-triangular optimization:** Starting the row loop at `start_row = pid_col * TILE_COLS` cuts memory traffic and loop iterations by **2×** (exact lower-triangular work $\frac{1}{2} B r^2$) with zero change to numerical results because `P[row, col] = 0` for all `row < col`!

#### Kernel 2: Batched Symmetric Double-Sided Update (`batched_doublesided_sym_rank1_update_`)
Used by **Fast K-FAC** ($w = z$, updating both $P = L^{-1}$ and $A_w = L^{-1} M L^{-\top}$ simultaneously in place). Directly implements `cuda/inplace.py` (`_inplace_inverse_left_sweep_kernel` + `_inplace_right_sweep_rank1_kernel`) with `vw = vz = u * rsqrt(a * b)`:
1. Compute `u = P @ z` (pure FP32, TF32 off), `a`, `b`, `c = sqrt(a/b)`, `s = u * rsqrt(b)`, `inv_a = 1/a`, `vz = u * rsqrt(a * b)`.
2. **Pass 1 (Left sweep + fused $P$ update, grid `(cdiv(r, TILE_COLS), B)`):** For `row = 0 .. r-1`, update `P[row, cols]` (for `cols <= row`) and simultaneously sweep `Aw[row, cols]` via `op_new = c * op + s * pad; pad = -s * op + c * pad`.
3. **Pass 2 (Right sweep + fused $v_z v_z^\top$, grid `(cdiv(r, TILE_ROWS), B)`):** For `col = 0 .. r-1`, sweep `Aw[rows, col]` via `op_new = c * op + s * pad; pad = -s * op + c * pad; Aw[rows, col] = op_new + vz[rows] * vz[col]`.
4. **Symmetrization:** Optionally re-symmetrize `Aw = 0.5 * (Aw + Aw.mT)` after rank-$k$ sequence.

*(For rank-$k$ updates with $Z \in \mathbb{R}^{B \times r \times k}$, loop `for col in range(k)` calling Kernel 1 or Kernel 2 sequentially on $z = Z[:, :, \text{col}]$; all $k$ calls reuse a single pre-allocated `(B, r)` vector workspace with zero allocations. Recommended tile widths per Poster 154420 `InplaceConfig.for_rank`: `TILE_COLS = TILE_ROWS = 8` for $r \le 8192$, `sweep_num_warps = 1` or `4` tuned once at startup.)*

### 2.6 Stability Bounds, Dtype Requirements & Complexity Summary
- **Backward stability (Poster 154420, Section E4):** Orthogonal Givens transport ($G^+ = G + zz^\top$) is non-expansive ($\|Q\|_2 = 1$); operator backward error remains $O(\epsilon_{\text{mach}}) \approx 10^{-6}\text{–}2\times 10^{-5}$ in FP32 even at $\kappa(G) = 10^8$.
- **Forward conditioning & drift (Section E4–E5):** Forward error in $P$ and $A_w$ inherits $\kappa(G)$ from initial factorization and accumulates gradually over updates (measured in FP32 on H100: at $\kappa \approx 10^2$, 200 updates give $5\times 10^{-6}$ error; at $\kappa \approx 10^4$, $1.8\times 10^{-4}$; at $\kappa \approx 10^6$, $4.1\times 10^{-2}$). With periodic numerical refresh every $q_{\text{ref}} = 25$ steps and pole conditioning $\kappa \le 2.1\times 10^4$, pre-refresh relative error stays well below $10^{-4}$.
- **Downdates (not used in our EMA design, documented for completeness):** Hyperbolic downdates $G^- = G - z z^\top$ require leverage $\ell = \|P z\|_2^2 < 1 - \tau_{\text{down}}$ and suffer worst-direction amplification $(1-\ell)^{-1}$. Our unscaled-EMA design strictly avoids downdates.
- **Strict Numerical Contracts:**
  1. Persistent states `S`, `P`, `Aw`, momentum `M` MUST be **FP32**.
  2. Disable TF32 (`torch.backends.cuda.matmul.allow_tf32 = False`) for `P @ z` and all refresh `cholesky_ex` / `solve_triangular` calls.
  3. Always initialize `P` via `L = cholesky(G); P = solve_triangular(L, I, upper=False).tril_().contiguous()` — **never** `torch.linalg.inv(L)` directly without `.tril_().contiguous()` (avoids column-major stride corruption documented in Poster 154420 Section E5).
  4. All Triton memory offsets MUST promote indices to `tl.int64` prior to multiplication (Fix F1).
  5. Rank-$k$ complexity: $O(k r^2)$ for sequential rank-1 updates ($O(r^2 k + r k^2 + k^3)$ for blocked extensions); Poster 154420 Section E6 shows sequential rank-1 beats fresh refactorization cleanly for small $k$ ($k \in \{1, 2, 4\}$ at $r \ge 512$, and beats `eigh` by orders of magnitude even up to $k = 16$).

---

## 3. Optimizer 1: SHAMPOO (Standard `eigh` vs. Fast "It Cancels" Rational-Cholesky Shampoo)

### 3.1 Standard Shampoo Baseline (Periodic / Per-Step Exact `eigh`)
Following Gupta et al. (2018) and Meta's Distributed Shampoo (Shi et al., 2023) for a 2D weight matrix $W_t \in \mathbb{R}^{m \times n}$ with gradient $G_t \in \mathbb{R}^{m \times n}$:

**Persistent FP32 State:** Momentum $M_t \in \mathbb{R}^{m \times n}$, Adam-grafting second moment $V_t \in \mathbb{R}^{m \times n}$ (for RMS/Adam step-size grafting), symmetric Kronecker factors $L_t \in \mathbb{R}^{m \times m}$, $R_t \in \mathbb{R}^{n \times n}$, and cached root inverses $P_{L} \in \mathbb{R}^{m \times m}$, $P_{R} \in \mathbb{R}^{n \times n}$.

**Per-Step Update ($t = 1, 2, \dots$):**
1. **Momentum & Grafting Statistics:**
   $$M_t = \beta_1 M_{t-1} + (1 - \beta_1) G_t, \qquad \widehat{M}_t = \frac{M_t}{1 - \beta_1^t},$$
   $$V_t = \beta_{2,\text{graft}} V_{t-1} + (1 - \beta_{2,\text{graft}}) G_t^{\odot 2}, \qquad \widehat{V}_t = \frac{V_t}{1 - \beta_{2,\text{graft}}^t}, \qquad U^{\text{graft}}_t = \frac{\widehat{M}_t}{\sqrt{\widehat{V}_t} + \epsilon_{\text{graft}}}.$$
2. **Kronecker Factor Accumulation ($O(m^2 n + m n^2)$):**
   $$L_t = \beta_2 L_{t-1} + (1 - \beta_2) G_t G_t^\top, \qquad R_t = \beta_2 R_{t-1} + (1 - \beta_2) G_t^\top G_t.$$
   *(Initialized at $t=0$ with $L_0 = 0, R_0 = 0$ and bias-corrected $\widehat{L}_t = L_t / (1-\beta_2^t)$ or warm-started at $t=1$ with $L_1 = G_1 G_1^\top$.)*
3. **Exact Matrix Root Inverse (every $T_{\text{inv}}$ steps; $T_{\text{inv}} = 10$ periodic baseline, $T_{\text{inv}} = 1$ zero-staleness exact profile — $O(m^3 + n^3)$):**
   $$Q_L, \lambda_L = \operatorname{eigh}\bigl(\tfrac{1}{2}(\widehat{L}_t + \widehat{L}_t^\top) + \epsilon I_m\bigr), \qquad P_L = Q_L \operatorname{diag}\!\bigl(\max(\lambda_L, \epsilon)^{-\alpha}\bigr) Q_L^\top,$$
   $$Q_R, \lambda_R = \operatorname{eigh}\bigl(\tfrac{1}{2}(\widehat{R}_t + \widehat{R}_t^\top) + \epsilon I_n\bigr), \qquad P_R = Q_R \operatorname{diag}\!\bigl(\max(\lambda_R, \epsilon)^{-\alpha}\bigr) Q_R^\top,$$
   with canonical Shampoo exponent $\alpha = 1/4$ (configurable $\alpha \in \{1/4, 1/2\}$).
4. **Preconditioned Direction, Grafting & Decoupled Weight Decay:**
   $$U_t = P_L \widehat{M}_t P_R, \qquad \widetilde{U}_t = \frac{\|U^{\text{graft}}_t\|_F}{\|U_t\|_F + \epsilon_{\text{norm}}} U_t,$$
   $$W_{t+1} = (1 - \eta_t \lambda_{\text{wd}}) W_t - \eta_t \widetilde{U}_t.$$

### 3.2 Fast "It Cancels" Rational-Cholesky Shampoo (Zero-Staleness, $O(q k r^2)$)
Replaces **both** the $O(m^2 n + m n^2)$ covariance GEMMs **and** the $O(m^3 + n^3)$ `eigh` decompositions with Poster 154420's batched $O(r^2)$ inverse-Cholesky engine over $q$ Zolotarev–Lawson poles (Section 2.4), running at **$T_{\text{inv}} = 1$ (zero staleness)** every step.

**Persistent FP32 State per Owned Matrix $(m, n)$:**
- Momentum $M_t \in \mathbb{R}^{m \times n}$, grafting state $V_t \in \mathbb{R}^{m \times n}$ (identical to Standard Shampoo).
- Exact tracked covariance matrices $L_t \in \mathbb{R}^{m \times m}$, $R_t \in \mathbb{R}^{n \times n}$ (updated in $O(k(m^2 + n^2))$ for periodic refresh).
- Batched inverse Cholesky pole factors $P_L \in \mathbb{R}^{q \times m \times m}$, $P_R \in \mathbb{R}^{q \times n \times n}$ (row-major contiguous, zero upper triangle), scale anchors $s_{0,L}, s_{0,R} > 0$, and step-since-refresh counter $\Delta t \in \{0, \dots, q_{\text{ref}}-1\}$.
- Precomputed static rational constants $(\sigma_1 \dots \sigma_q, w_1 \dots w_q, c_0)$ for $\alpha = 1/4$ on $[\ell_{\min}, \ell_{\max}] = [10^{-4}, 4.0]$ ($q = 4$ default; $q = 6$ high-accuracy option).

**Per-Step Algorithm (`FastShampoo.step`, $t = 1, 2, \dots$):**
1. **Momentum & Grafting Statistics:** Identical to Standard Shampoo Step 1.
2. **Unbiased Rank-$k$ Gradient Sketch ($O(k m n)$, default $k = 4$):**
   Sample i.i.d. Rademacher matrices $\Omega_R \in \{\pm 1\}^{n \times k}$, $\Omega_L \in \{\pm 1\}^{m \times k}$ (scaled by $1/\sqrt{k}$):
   $$Z_L = G_t \Omega_R \in \mathbb{R}^{m \times k}, \qquad Z_R = G_t^\top \Omega_L \in \mathbb{R}^{n \times k}.$$
   Notice $\mathbb{E}[Z_L Z_L^\top] = G_t G_t^\top$ and $\mathbb{E}[Z_R Z_R^\top] = G_t^\top G_t$ **exactly (zero bias)**.
3. **O($k r^2$) Covariance Bookkeeping:**
   - If $t = 1$: initialize $L_1 = G_1 G_1^\top$ and $R_1 = G_1^\top G_1$ (one-time exact warm start).
   - If $t > 1$: $L_t = \beta_2 L_{t-1} + (1 - \beta_2) Z_L Z_L^\top$, $R_t = \beta_2 R_{t-1} + (1 - \beta_2) Z_R Z_R^\top$, symmetrized.
4. **Zero-Staleness Preconditioner Update:**
   - **Refresh step** ($t = 1$ or $(t - 1) \bmod q_{\text{ref}} == 0$, default $q_{\text{ref}} = 25$):
     1. Compute spectral upper bound $s_{0,L} = \max(\operatorname{max\_eig\_bound}(L_t), \epsilon)$ and $s_{0,R} = \max(\operatorname{max\_eig\_bound}(R_t), \epsilon)$ in $O(r^2)$ using the Wolkowicz–Styan / Minc–Sainte-Marie bound (Section 4.1).
     2. Normalize and apply relative floor $\bar{L} = L_t / s_{0,L} + \ell_{\min} I_m$, $\bar{R} = R_t / s_{0,R} + \ell_{\min} I_n$.
     3. With TF32 disabled, batch-factor all $q$ shifted matrices:
        $$P_L^{(j)} = \operatorname{solve\_triangular}\!\bigl(\operatorname{chol}(\bar{L} + \sigma_j I_m),\, I_m\bigr).\operatorname{tril\_}().\operatorname{contiguous}() \quad (j=1\dots q),$$
        and analogously for $P_R^{(j)}$. Set $\Delta t \leftarrow 0$.
   - **Steady-state "It Cancels" step** (24 out of every 25 steps — **zero decompositions**):
     1. Set $\Delta t \leftarrow \Delta t + 1$ and $\gamma_{\Delta t} = (1 - \beta_2) \beta_2^{-\Delta t}$.
     2. Scale update vectors $\widetilde{Z}_L = \sqrt{\gamma_{\Delta t} / s_{0,L}}\, Z_L$, $\widetilde{Z}_R = \sqrt{\gamma_{\Delta t} / s_{0,R}}\, Z_R$.
     3. For $c = 0, \dots, k - 1$: call `batched_cholesky_inv_rank1_update_(P_L, Z_L_tilde[:, c])` and `batched_cholesky_inv_rank1_update_(P_R, Z_R_tilde[:, c])` (Section 2.5, Kernel 1; stacked across all owned matrices of identical dimension $r \in \{1536, 4096\}$!).
5. **Preconditioned Direction, Grafting & Parameter Update:**
   $$\eta_{L} = s_{0,L}^{-\alpha} \beta_2^{-\alpha \Delta t}, \qquad \eta_{R} = s_{0,R}^{-\alpha} \beta_2^{-\alpha \Delta t},$$
   $$Y = \operatorname{apply\_poles\_left}(P_L, w, c_0, \widehat{M}_t, \eta_L), \qquad U_t = \operatorname{apply\_poles\_right}(P_R, w, c_0, Y, \eta_R),$$
   $$\widetilde{U}_t = \frac{\|U^{\text{graft}}_t\|_F}{\|U_t\|_F + \epsilon_{\text{norm}}} U_t, \qquad W_{t+1} = (1 - \eta_t \lambda_{\text{wd}}) W_t - \eta_t \widetilde{U}_t.$$

### 3.3 Complexity & B300 Cost Comparison (Sharded 2 Layers = 14 Matrices per GPU)
Each GPU owns `22` factors of size `1536` and `6` factors of size `4096`:
- **Standard Shampoo (`eigh`, $T_{\text{inv}}=1$):** `783 ms/step` in `eigh` alone (`~4.0×` slower end-to-end than AdamW).
- **Standard Shampoo (`eigh`, $T_{\text{inv}}=10$):** `78.3 ms/step` amortized `eigh` + `10`-step staleness + full $G G^\top, G^\top G$ GEMMs.
- **Fast "It Cancels" Shampoo ($q=4, k=4, q_{\text{ref}}=25$):**
  - Stacked per GPU into just **two batched FP32 tensors**: `(88, 1536, 1536)` (794 MiB) and `(24, 4096, 4096)` (1,536 MiB) — **2.33 GiB total** out of 268.6 GiB HBM3e!
  - Steady-state Triton `batched_pinv_rank1` ($k=4$): **~2–5 ms/step** total across all 112 pole matrices; amortized Cholesky refresh ($q_{\text{ref}}=25$): **~1.5–2.5 ms/step** (`cholesky` is 35×–47× faster than `eigh` on B300!). Total `decomp_ms` drops by **~15×–25× vs. periodic `eigh` ($T=10$)** and **~150×–250× vs. exact `eigh` ($T=1$)** while achieving **zero staleness**.

---

## 4. Optimizer 2: OKLS — Online KL Shampoo (Exact `eigh`, Official Scaled-CANS, and Fast "It Cancels" OKLS)

### 4.1 Exact Definition of OKLS (Online KL Shampoo)
**OKLS (Online KL Shampoo)** (Lin et al., 2025, arXiv:2509.03378; Zhang et al., Tilde Research 2026) derives Kronecker preconditioners $S = S_a \otimes S_b$ by minimizing the **Kullback–Leibler divergence** $\operatorname{KL}(\mathbb{E}[gg^\top] \,\|\, S_a \otimes S_b)$ (equivalently, maximum likelihood estimation of a zero-mean matrix Gaussian $G \sim \mathcal{MN}(0, S_a, S_b)$). Unlike Shampoo's uncoupled one-sided moments ($G G^\top$ and $G^\top G$), the exact KL optimality conditions couple both sides:
$$S_a^* = \frac{1}{n} \mathbb{E}\bigl[G (S_b^*)^{-1} G^\top\bigr], \qquad S_b^* = \frac{1}{m} \mathbb{E}\bigl[G^\top (S_a^*)^{-1} G\bigr],$$
and the resulting two-sided whitened update $U_t = S_{a,t}^{-1/2} N_t S_{b,t}^{-1/2}$ is **naturally scale-calibrated** (power $\alpha = 1/2$ on both sides, **no Adam step-size grafting needed**, eliminating the Adam second-moment memory overhead!).

#### Exact Equations Verified from Official `okls/okls_step.py`
For $W_t, G_t \in \mathbb{R}^{m \times n}$ with defaults $\beta_1 = 0.9684$, $\beta_2 = 0.9482$, $\epsilon = 10^{-9}$, $\lambda_{\text{wd}} = 0.0303$, and fixed initial peak LR $\eta_{\text{peak}}$:
1. **Step-0 Warm Start (`init_preconditioners`, executed once at $t = 0$):**
   $$\alpha_a = \sqrt{\frac{m}{n \|G_0\|_F^2 + \epsilon}}, \qquad S_{a,0} = \operatorname{sym}\bigl(\alpha_a G_0 G_0^\top\bigr) + \left(\frac{\|\alpha_a G_0 G_0^\top\|_F}{\sqrt{m}} + \epsilon\right) I_m,$$
   $$\alpha_b = \sqrt{\frac{n}{m \|G_0\|_F^2 + \epsilon}}, \qquad S_{b,0} = \operatorname{sym}\bigl(\alpha_b G_0^\top G_0\bigr) + \left(\frac{\|\alpha_b G_0^\top G_0\|_F}{\sqrt{n}} + \epsilon\right) I_n,$$
   $$P_{a,0} = S_{a,0}^{-1/2}, \qquad P_{b,0} = S_{b,0}^{-1/2}.$$
2. **Nesterov Momentum with Exact Variance Correction:**
   $$M_t = \beta_1 M_{t-1} + (1 - \beta_1) G_t, \qquad N_t = \beta_1 M_t + (1 - \beta_1) G_t,$$
   $$v_{\text{nesterov}} = \frac{1 - \beta_1}{1 + \beta_1}\bigl(1 + 2\beta_1 - 2\beta_1^3\bigr), \qquad c_{\text{mom}} = v_{\text{nesterov}}^{-1/2}.$$
3. **Coupled KL Covariance EMA:**
   $$S_{a,t} = \operatorname{sym}\!\left(\beta_2 S_{a,t-1} + \frac{1 - \beta_2}{n} (G_t P_{b,t-1})(G_t P_{b,t-1})^\top\right) + \epsilon I_m,$$
   $$S_{b,t} = \operatorname{sym}\!\left(\beta_2 S_{b,t-1} + \frac{1 - \beta_2}{m} (P_{a,t-1} G_t)^\top (P_{a,t-1} G_t)\right) + \epsilon I_n.$$
4. **Fresh Inverse Square Roots (Zero Staleness):**
   $$P_{a,t} = S_{a,t}^{-1/2}, \qquad P_{b,t} = S_{b,t}^{-1/2}.$$
5. **Two-Sided Whitening, $\mu$P Shape Scaling, and AdamC Decoupled Weight Decay:**
   $$U_t = P_{a,t} N_t P_{b,t}, \qquad s_{\text{shape}} = \frac{\sqrt{m/n}}{\sqrt{m} + \sqrt{n}}, \qquad \text{wd}_{\text{eff}} = \lambda_{\text{wd}} \cdot \eta_t \cdot \frac{\eta_t}{\eta_{\text{peak}}},$$
   $$W_{t+1} = (1 - \text{wd}_{\text{eff}})\, W_t - \eta_t \cdot c_{\text{mom}} \cdot s_{\text{shape}} \cdot U_t.$$

#### Exact Spectral Upper Bound (O($r^2$), Used by Both CANS and Refresh Normalization)
From `okls/scaled_cans_coupled_ns.py` (`_estimate_max_eigenvalue`): for SPD $S \in \mathbb{R}^{r \times r}$ scaled by $c = \max(\max_i |S_{ii}| \cdot r / \sqrt{\text{FP32\_MAX}},\, 10^{-30})$ with $\bar{A} = |S/c|$:
- **Wolkowicz–Styan bound:** $\mu = \frac{\operatorname{tr}(S)}{c r}$, $f = \frac{\|\bar{A}\|_F}{\sqrt{r}}$, $s = \sqrt{\max((f+\mu)(f-\mu), 0)}$, $\lambda_{\text{WS}} = c(\mu + s\sqrt{r-1})$.
- **Minc–Sainte-Marie bound:** $d_i = \max(\sum_j \bar{A}_{ij}, 10^{-12})$, $y = \bar{A} d$, $\lambda_{\text{MSM}} = c \max_i (y_i / d_i)$.
- Return $\lambda_{\max}^{\text{bound}}(S) = \min(\lambda_{\text{WS}}, \lambda_{\text{MSM}})$ (strict upper bound, $O(r^2)$).

### 4.2 Standard OKLS Baselines (`decomp_mode="eigh"` and Reference `decomp_mode="cans"`)
1. **Standard Exact OKLS (`eigh` baseline):** Executes Section 4.1 Steps 1–5 identically, computing Step 4 via `torch.linalg.eigh` ($O(m^3 + n^3)$) either every $T_{\text{inv}} = 10$ steps (standard periodic baseline) or $T_{\text{inv}} = 1$ (exact zero-staleness profile).
2. **Official Tilde OKLS Reference (`cans` baseline):** Executes Step 4 via Tilde's exact 10-step **Scaled CANS Coupled Newton–Schulz** (`scaled_cans_coupled_ns.py`): normalize $Y_0 = \frac{s_{y,0}}{1.01 \lambda_{\max}^{\text{bound}}(S)} S$, run 10 coupled steps with Chebyshev coefficients `CANS_COEFFS` (arXiv:2506.10935) and per-step FP16 overflow ceilings $M = 16384$ (`27` FP16 GEMMs with FP32 `out_dtype` accumulation per factor = **54 FP16 GEMMs + 4 covariance GEMMs + 2 apply GEMMs = 60 full $O(r^3)$ GEMMs per matrix per step**).

### 4.3 Fast "It Cancels" Rational-Cholesky OKLS (Zero-Staleness, $O(q k r^2)$)
Replaces the 4 cubic covariance GEMMs **and** the cubic `eigh` (or 54-GEMM CANS loop) with Poster 154420's batched $O(r^2)$ inverse-Cholesky rational-pole engine ($\alpha = 1/2$, $q = 4$ poles giving **1.09% max spectral error** on $[10^{-4}, 4.0]$ — or $q = 6$ for **0.057% error**).

**Key Algebraic Insight (Zero Extra Matrix Storage for KL Coupling!):**
Instead of computing full matrices $G_t P_{b,t-1}$ and $(G_t P_{b,t-1})(G_t P_{b,t-1})^\top$ in $O(m^2 n + m n^2)$, draw i.i.d. Rademacher sketches $\Omega_b \in \{\pm 1\}^{n \times k}/\sqrt{k}$ and $\Omega_a \in \{\pm 1\}^{m \times k}/\sqrt{k}$ ($k = 4$ default) and apply the **already-maintained** $q$ inverse-Cholesky poles to the skinny $k$-column sketch matrices in **$O(q k (m^2 + n^2))$**:
$$V_b := \widehat{S_{b,t-1}^{-1/2}}\, \Omega_b = \operatorname{apply\_poles\_left}(P_b, w, c_0, \Omega_b, \eta_{b,\text{prev}}) \in \mathbb{R}^{n \times k},$$
$$V_a := \widehat{S_{a,t-1}^{-1/2}}\, \Omega_a = \operatorname{apply\_poles\_left}(P_a, w, c_0, \Omega_a, \eta_{a,\text{prev}}) \in \mathbb{R}^{m \times k},$$
$$Z_a := \frac{1}{\sqrt{n}}\, G_t V_b \in \mathbb{R}^{m \times k}, \qquad Z_b := \frac{1}{\sqrt{m}}\, G_t^\top V_a \in \mathbb{R}^{n \times k}.$$
**Exact Unbiasedness Proof:**
$$\mathbb{E}[Z_a Z_a^\top] = \frac{1}{n} G_t \widehat{S_{b,t-1}^{-1/2}} \underbrace{\mathbb{E}[\Omega_b \Omega_b^\top]}_{I_n} \widehat{S_{b,t-1}^{-1/2}} G_t^\top = \frac{1}{n} G_t \bigl(\widehat{S_{b,t-1}^{-1/2}}\bigr)^2 G_t^\top \approx \frac{1}{n} G_t S_{b,t-1}^{-1} G_t^\top,$$
and analogously $\mathbb{E}[Z_b Z_b^\top] = \frac{1}{m} G_t^\top \bigl(\widehat{S_{a,t-1}^{-1/2}}\bigr)^2 G_t \approx \frac{1}{m} G_t^\top S_{a,t-1}^{-1} G_t$!

**Per-Step Algorithm (`FastOKLS.step`, $t = 0, 1, 2, \dots$):**
1. **Step 0 Warm Start ($t = 0$):** Run exact OKLS `init_preconditioners` to initialize balanced $S_{a,0}, S_{b,0}$ (Section 4.1 Step 1), set $s_{0,a}, s_{0,b} = \lambda_{\max}^{\text{bound}}(S_{a,0}), \lambda_{\max}^{\text{bound}}(S_{b,0})$, and batch-Cholesky factor $P_a^{(j)}, P_b^{(j)}$ for $j = 1 \dots q$ with $\Delta t = 0$.
2. **Nesterov Momentum:** Identical to Section 4.1 Step 2 ($M_t, N_t, c_{\text{mom}}$).
3. **KL-Coupled Sketch & $O(k r^2)$ Covariance Bookkeeping:**
   - Compute $V_b, V_a, Z_a, Z_b$ as above ($O(q k (m^2 + n^2) + k m n)$).
   - Update tracked FP32 covariances: $S_{a,t} = \operatorname{sym}(\beta_2 S_{a,t-1} + (1 - \beta_2) Z_a Z_a^\top) + \epsilon I_m$, $S_{b,t} = \operatorname{sym}(\beta_2 S_{b,t-1} + (1 - \beta_2) Z_b Z_b^\top) + \epsilon I_n$.
4. **Zero-Staleness Preconditioner Update:**
   - **Refresh step** ($t > 0$ and $t \bmod q_{\text{ref}} == 0$, default $q_{\text{ref}} = 25$):
     Re-estimate $s_{0,a} = \max(\lambda_{\max}^{\text{bound}}(S_{a,t}), \epsilon)$, $s_{0,b} = \max(\lambda_{\max}^{\text{bound}}(S_{b,t}), \epsilon)$; normalize $\bar{S}_a = S_{a,t}/s_{0,a} + \ell_{\min} I_m$, $\bar{S}_b = S_{b,t}/s_{0,b} + \ell_{\min} I_n$; batch-factor $P_a^{(j)}, P_b^{(j)}$ (TF32 disabled); set $\Delta t \leftarrow 0$.
   - **Steady-state "It Cancels" step** (24 of every 25 steps):
     Set $\Delta t \leftarrow \Delta t + 1$, $\gamma_{\Delta t} = (1 - \beta_2) \beta_2^{-\Delta t}$; call Kernel 1 `batched_cholesky_inv_rank1_update_` for each of the $k$ columns of $\sqrt{\gamma_{\Delta t}/s_{0,a}} Z_a$ and $\sqrt{\gamma_{\Delta t}/s_{0,b}} Z_b$ (stacked across all owned matrices of shape $1536$ and $4096$).
5. **Two-Sided Whitening, $\mu$P Scaling & AdamC Update:**
   $$\eta_a = s_{0,a}^{-1/2} \beta_2^{-\Delta t / 2}, \qquad \eta_b = s_{0,b}^{-1/2} \beta_2^{-\Delta t / 2},$$
   $$Y = \operatorname{apply\_poles\_left}(P_a, w, c_0, N_t, \eta_a), \qquad U_t = \operatorname{apply\_poles\_right}(P_b, w, c_0, Y, \eta_b),$$
   $$W_{t+1} = (1 - \text{wd}_{\text{eff}})\, W_t - \eta_t \cdot c_{\text{mom}} \cdot s_{\text{shape}} \cdot U_t.$$

*(Note on weight initialization compatibility: OKLS's official README uses Spectral $\mu$P Gaussian init; for fair apples-to-apples comparison on the identical model initialization broadcast from rank 0 in [env_and_benchmark.md](file:///home/catid/second/docs/env_and_benchmark.md), all optimizers start from the same initial weights and undergo the same 250-step peak-LR sweep. OKLS's step-0 warm start automatically adapts its initial preconditioner scale to arbitrary weight scales.)*

---

## 5. Third Optimizer Selection: K-FAC (Kronecker-Factored Approximate Curvature)

### 5.1 Selection Rationale & Runner-Up Analysis
**Selected 3rd Optimizer:** **K-FAC** (Martens & Grosse, ICML 2015; Eschenhagen et al., NeurIPS 2023).

Why K-FAC is the **single cleanest, most faithful, highest-impact** third optimizer for Poster 154420's *"It Cancels"* technique:
1. **Exact Single-Pole Fit ($q = 1$, Zero Rational Approximation):** K-FAC preconditions with the **full inverse** $(B_t + \gamma_B I)^{-1} G_t (A_t + \gamma_A I)^{-1}$ (power $-1$, not $-1/2$ or $-1/4$). With $P_A = L_A^{-1}$ and $P_B = L_B^{-1}$, $(B_t + \gamma_B I)^{-1} G_t (A_t + \gamma_A I)^{-1} = P_B^\top (P_B G_t P_A^\top) P_A$ is **100% algebraically exact** with just **one** Cholesky factor per side!
2. **Direct, Nontrivial Use of the Double-Sided Whitened Operator $A_w = L^{-1} M L^{-\top}$:**
   K-FAC's signature stability mechanism—**KL-divergence trust-region / Fisher-norm step clipping** (Martens & Grosse 2015, Section 7)—requires evaluating the **undamped** Fisher quadratic norm $\Delta W_t^\top F_{\text{KFAC}} \Delta W_t = \langle \Delta W_t, B_t \Delta W_t A_t \rangle$. Setting metric $G_A = A_t + \gamma_A I = L_A L_A^\top$ and undamped curvature operator $M_A = A_t$ (and identically for $B_t$), every rank-1 update has the **exact symmetric $w = z$ coupled edit** of Poster 154420:
   $$G_A^+ = G_A + z_A z_A^\top, \qquad M_A^+ = M_A + z_A z_A^\top \implies A_{w,A} := L_A^{-1} A_t L_A^{-\top} \text{ updated in } O(d_{\text{in}}^2)!$$
   With $\widetilde{G}_t := P_B G_t P_A^\top$ (already formed while computing $\Delta W_t$), the exact undamped Fisher quadratic norm is:
   $$\Delta W_t^\top F_{\text{KFAC}} \Delta W_t = \langle \widetilde{G}_t,\; A_{w,B} \widetilde{G}_t A_{w,A} \rangle,$$
   and moreover $\|A_{w,A}\|_2 < 1, \|A_{w,B}\|_2 < 1$ **strictly satisfies Poster 154420's bounded-operator stability premise** (Section E4)!
3. **Double Asymptotic Speedup:** Standard K-FAC on a 530M Transformer with $N_{\text{tok}} = 65{,}536$ tokens/GPU spends huge time on **both** (a) full-token covariance GEMMs $X^\top X$ and $D^\top D$ ($O(N_{\text{tok}}(d_{\text{in}}^2 + d_{\text{out}}^2))$) and (b) cubic matrix inversions/eigendecompositions ($O(d_{\text{in}}^3 + d_{\text{out}}^3)$). Fast "It Cancels" K-FAC eliminates **both** via sub-block Rademacher token sketching ($O(k S d)$) + $O(k d^2)$ symmetric double-sided Cholesky transport!

**Runner-ups briefly evaluated and why K-FAC wins:**
- *Runner-up 1 — Transported-Subspace Natural Gradient / Full-Matrix AdaGrad:* Naturally rank-1 per mini-batch ($g_t g_t^\top$), and Transported-Subspace NG is already benchmarked in Poster 154420 itself; however, projecting a $4096 \times 1536$ ($6.3\text{M}$-parameter) layer onto a rank-$r$ vector subspace is far less expressive than Kronecker K-FAC for LLM training.
- *Runner-up 2 — SOAP (Vyas et al. 2024) / SPlus (Frans et al. 2025) / CASPR (Duval et al. 2024):* All three fundamentally require **orthogonal eigenbases** $Q_L, Q_R$ ($Q^\top Q = I$) rather than lower-triangular Cholesky factors $L^{-1}$, making them a weaker algebraic match to Poster 154420 than K-FAC.

### 5.2 Exact Scaling Contract for PyTorch `CrossEntropyLoss(reduction='mean')`
For a linear layer $Y = X W^\top$ ($W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, flattened token batch $X \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{in}}}$, $N_{\text{tok}} = B \cdot T = 65{,}536$ per GPU), PyTorch's `register_full_backward_hook` receives the mean-reduced gradient $\bar{D} = \frac{\partial \mathcal{L}_{\text{mean}}}{\partial Y} = \frac{1}{N_{\text{tok}}} D_{\text{per-token}}$. Therefore, the exact per-token empirical Fisher Kronecker factors are:
$$A_{\text{batch}} = \frac{1}{N_{\text{tok}}} X^\top X \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}, \qquad B_{\text{batch}} = \frac{1}{N_{\text{tok}}} D_{\text{per-token}}^\top D_{\text{per-token}} = N_{\text{tok}}\, \bar{D}^\top \bar{D} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}.$$
*(Using empirical Fisher reuses the existing backward pass at zero extra backward cost, following Pauloski et al. 2021 and Eschenhagen et al. 2023. The factor $N_{\text{tok}}$ on $\bar{D}^\top \bar{D}$ is mandatory—omitting it shrinks $B$ by $65{,}536\times$ and breaks damping scale!)*

### 5.3 Standard K-FAC Baseline (Full Covariance + Exact Cholesky/Eigendecomposition Inversion)
**Persistent FP32 State per Linear Layer $(d_{\text{out}}, d_{\text{in}})$:** Activation covariance $A_t \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$, gradient covariance $B_t \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}$, cached inverses $A_{\text{inv}}, B_{\text{inv}}$, and momentum $M_t \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$.

**Per-Step Update ($t = 1, 2, \dots$):**
1. **Full-Token Covariance Accumulation (via hooks, $O(N_{\text{tok}}(d_{\text{in}}^2 + d_{\text{out}}^2))$):**
   $$A_t = \beta_2 A_{t-1} + (1 - \beta_2) \frac{1}{N_{\text{tok}}} X_t^\top X_t, \qquad B_t = \beta_2 B_{t-1} + (1 - \beta_2) N_{\text{tok}}\, \bar{D}_t^\top \bar{D}_t.$$
2. **Exact Inversion (every $T_{\text{inv}}$ steps; $T_{\text{inv}} = 10$ periodic baseline, $T_{\text{inv}} = 1$ zero-staleness profile — $O(d_{\text{in}}^3 + d_{\text{out}}^3)$):**
   Compute Martens–Grosse factored Tikhonov damping scalar:
   $$\pi_t = \operatorname{clip}\!\left(\sqrt{\frac{\operatorname{tr}(A_t) / d_{\text{in}} + \epsilon}{\operatorname{tr}(B_t) / d_{\text{out}} + \epsilon}},\; 0.1,\; 10.0\right), \qquad \gamma_A = \sqrt{\gamma}\,\pi_t, \qquad \gamma_B = \sqrt{\gamma}/\pi_t.$$
   Compute exact inverses via `torch.linalg.eigh` (or `cholesky_ex` + `cholesky_inverse`):
   $$A_{\text{inv}} = (A_t + \gamma_A I_{d_{\text{in}}})^{-1}, \qquad B_{\text{inv}} = (B_t + \gamma_B I_{d_{\text{out}}})^{-1}.$$
3. **Natural Gradient, KL-Norm Trust-Region Clipping, Momentum & Decoupled Weight Decay:**
   $$U_t = B_{\text{inv}} G_t A_{\text{inv}}, \qquad \phi_t = \max\bigl(\langle U_t,\; B_t U_t A_t \rangle,\; \epsilon\bigr),$$
   $$\nu_t = \min\!\left(1.0,\; \sqrt{\frac{\kappa_{\text{KL}}}{\eta_t^2 \phi_t}}\right), \qquad \widetilde{U}_t = \nu_t U_t,$$
   $$M_t = \beta_1 M_{t-1} + (1 - \beta_1) \widetilde{U}_t, \qquad W_{t+1} = (1 - \eta_t \lambda_{\text{wd}}) W_t - \eta_t \frac{M_t}{1 - \beta_1^t}.$$

### 5.4 Fast "It Cancels" Double-Sided Cholesky K-FAC (Zero-Staleness, $O(k d^2)$)
**Persistent FP32 State per Owned Linear Layer $(d_{\text{out}}, d_{\text{in}})$:**
- Tracked FP32 covariances $A_t \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}, B_t \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}$.
- Inverse Cholesky factors $P_A \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}, P_B \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}$ (row-major contiguous, zero upper triangle).
- Double-sided whitened curvature operators $A_{w,A} = L_A^{-1} A_t L_A^{-\top} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ and $A_{w,B} = L_B^{-1} B_t L_B^{-\top} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}$.
- Momentum $M_t \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, step-since-refresh counter $\Delta t \in \{0, \dots, q_{\text{ref}}-1\}$.

**Per-Step Algorithm (`FastKFAC.step`, $t = 1, 2, \dots$):**
1. **Sub-Block Rademacher Token Sketch (inside hooks on owned layers only, $O(k S (d_{\text{in}} + d_{\text{out}}))$):**
   Uniformly sample $S = 256$ token indices $\mathcal{I} \subset \{0, \dots, N_{\text{tok}}-1\}$ (shared across forward and backward hook of the same step!) and draw Rademacher $\Omega \in \{\pm 1\}^{S \times k}$ (default $k = 4$):
   $$Z_A = \frac{1}{\sqrt{k S}}\, X_{t,\mathcal{I}}^\top \Omega \in \mathbb{R}^{d_{\text{in}} \times k}, \qquad Z_B = \frac{N_{\text{tok}}}{\sqrt{k S}}\, \bar{D}_{t,\mathcal{I}}^\top \Omega \in \mathbb{R}^{d_{\text{out}} \times k}.$$
   **Exact Unbiasedness:** $\mathbb{E}[Z_A Z_A^\top] = \frac{1}{N_{\text{tok}}} X_t^\top X_t$ and $\mathbb{E}[Z_B Z_B^\top] = N_{\text{tok}} \bar{D}_t^\top \bar{D}_t$, at **$256\times$ lower cost** than full-token GEMMs and far lower variance than raw 1-token subsampling!
2. **$O(k d^2)$ Covariance Bookkeeping:**
   - If $t = 1$: $A_1 = Z_A Z_A^\top$, $B_1 = Z_B Z_B^\top$ (or one-time exact $A_{\text{batch}}, B_{\text{batch}}$ at $t=1$).
   - If $t > 1$: $A_t = \operatorname{sym}(\beta_2 A_{t-1} + (1-\beta_2) Z_A Z_A^\top)$, $B_t = \operatorname{sym}(\beta_2 B_{t-1} + (1-\beta_2) Z_B Z_B^\top)$.
3. **Zero-Staleness Double-Sided "It Cancels" Update:**
   - **Refresh step** ($t = 1$ or $(t - 1) \bmod q_{\text{ref}} == 0$, default $q_{\text{ref}} = 25$):
     Compute centered Tikhonov damping so effective damping $\beta_2^{\Delta t} \gamma_{\text{init}}$ stays centered at $\gamma$ across $\Delta t \in [0, q_{\text{ref}}]$:
     $$\gamma_{A,\text{init}} = \frac{\sqrt{\gamma}\,\pi_t}{\beta_2^{q_{\text{ref}}/2}}, \qquad \gamma_{B,\text{init}} = \frac{\sqrt{\gamma}/\pi_t}{\beta_2^{q_{\text{ref}}/2}}.$$
     With TF32 disabled:
     $$L_A = \operatorname{chol}(A_t + \gamma_{A,\text{init}} I), \quad P_A = \operatorname{solve\_triangular}(L_A, I).\operatorname{tril\_}().\operatorname{contiguous}(), \quad A_{w,A} = \operatorname{sym}(P_A A_t P_A^\top),$$
     and identically for $L_B, P_B, A_{w,B}$. Set $\Delta t \leftarrow 0$.
   - **Steady-state "It Cancels" step** (24 of every 25 steps — **zero decompositions**):
     Set $\Delta t \leftarrow \Delta t + 1$, $\gamma_{\Delta t} = (1 - \beta_2) \beta_2^{-\Delta t}$.
     For $c = 0, \dots, k - 1$: call Kernel 2 `batched_doublesided_sym_rank1_update_(P_A, Aw_A, sqrt(gamma_dt) * Z_A[:, c])` and `batched_doublesided_sym_rank1_update_(P_B, Aw_B, sqrt(gamma_dt) * Z_B[:, c])` (stacked across all owned layers of identical dimension $1536$ and $4096$!). Re-symmetrize $A_{w,A}, A_{w,B}$.
4. **Exact Natural Gradient & Exact Whitened Fisher-Norm Clipping:**
   $$\widetilde{G}_t = P_B G_t P_A^\top, \qquad s_{\text{ema}} = \beta_2^{-2 \Delta t}, \qquad U_t = s_{\text{ema}}\, P_B^\top \widetilde{G}_t P_A,$$
   $$\phi_t = \max\!\Bigl(s_{\text{ema}} \bigl\langle \widetilde{G}_t,\; A_{w,B} \widetilde{G}_t A_{w,A} \bigr\rangle,\; \epsilon\Bigr), \qquad \nu_t = \min\!\left(1.0,\; \sqrt{\frac{\kappa_{\text{KL}}}{\eta_t^2 \phi_t}}\right),$$
   $$M_t = \beta_1 M_{t-1} + (1 - \beta_1)(\nu_t U_t), \qquad W_{t+1} = (1 - \eta_t \lambda_{\text{wd}}) W_t - \eta_t \frac{M_t}{1 - \beta_1^t}.$$
   *(Verified to $2.9 \times 10^{-16}$ relative error in FP64: $\beta_2^{-\Delta t}$ cancels identically from $A_{w,A}, A_{w,B}$, and $s_{\text{ema}} \langle \widetilde{G}_t, A_{w,B} \widetilde{G}_t A_{w,A} \rangle \equiv \langle U_t, B_t U_t A_t \rangle$!)*

---

## 6. Distributed 8-GPU Execution & Benchmark Harness Integration

### 6.1 Multi-GPU Status in Source Papers
- **Poster 154420 ("It Cancels"):** Single-GPU CUDA/Triton kernels only (no multi-GPU or distributed sharding implemented; Slurm arrays ran independent ranks on separate H100s).
- **OKLS & Distributed Shampoo / K-FAC:** Tilde's OKLS README notes distributed optimizer-state sharding in their internal system (public repo is single-GPU); Meta Distributed Shampoo (Shi et al., 2023) and Distributed K-FAC (Pauloski et al., 2021) shard preconditioner ownership by layer/matrix across ranks (ZeRO-1).

### 6.2 8-GPU Sharded Execution Contract (530M Llama on 8× B300)
Aligning directly with [env_and_benchmark.md](file:///home/catid/second/docs/env_and_benchmark.md) Section 6.1 & `src/second_opt/distributed.py`:
1. **Exact Balanced Ownership:** For $L = 16$ layers and $W = 8$ GPUs, rank $r \in \{0, \dots, 7\}$ owns layers $\{2r, 2r+1\}$ — **14 hidden 2D matrices per rank** with identical shapes on every GPU:
   - `8 × (1536, 1536)` (`q, k, v, o` × 2 layers)
   - `4 × (4096, 1536)` (`gate, up` × 2 layers)
   - `2 × (1536, 4096)` (`down` × 2 layers)
   - Total per GPU: **22 factors of size 1536** and **6 factors of size 4096** (zero stragglers!).
2. **Shape-Bucketed Cross-Layer Batching:** Inside each rank's optimizer step, stack all owned factors sharing the same dimension $d \in \{1536, 4096\}$ (and all $q$ poles for Shampoo/OKLS) into **two contiguous batched tensors**:
   - Fast Shampoo / Fast OKLS ($q=4$): `P_1536: (88, 1536, 1536)` + `P_4096: (24, 4096, 4096)` (**2.33 GiB/GPU**; plus `S_1536, S_4096` = 0.58 GiB $\implies$ **~2.9 GiB/GPU** total preconditioner state!).
   - Fast K-FAC ($q=1$, storing $P$ and $A_w$): `P_1536, Aw_1536: (22, 1536, 1536)` + `P_4096, Aw_4096: (6, 4096, 4096)` (**1.17 GiB/GPU** for $P, A_w$ + 0.58 GiB for $A, B$ $\implies$ **~1.75 GiB/GPU**!).
   - All `batched_pinv_rank1` and `batched_doublesided_sym_rank1` launches execute on just **2 tensor buckets per GPU**, maximizing B300 SM occupancy and HBM3e bandwidth (~8 TB/s).
3. **Zero-Communication K-FAC Hooks in Sharded Mode:** Each rank $r$ attaches forward/backward hooks **only** to the 14 `nn.Linear` modules in its 2 owned layers `{2r, 2r+1}`. Its local micro-batch already contains $N_{\text{tok}} = 65{,}536$ tokens. After stepping its owned weights, rank $r$ broadcasts/all-gathers its updated 14 BF16 weight matrices across NVLink (`~2.5 ms`), keeping all 8 model replicas bitwise synchronized. *(In `--no-shard-optimizer` replicated mode, use a deterministic shared RNG seed across ranks for Shampoo/OKLS sketches—since DDP gradients are already identical across ranks—and `all_reduce(AVG)` the tiny $(k, d)$ K-FAC sketch vectors.)*
4. **Auxiliary Parameters:** Embeddings (`50304 × 1536`, tied) and 1D RMSNorm weights use an identical `AdamW` instance across every benchmark run.
5. **Timing Instrumentation Contract:** Every optimizer's `step()` returns (or stores on `optimizer.last_step_timings`) a dict with exact CUDA-event milliseconds matching `src/second_opt/train.py`:
   - `stats_ms`: sketch formation / covariance EMA accumulation (plus K-FAC hook time)
   - `decomp_ms`: exact `eigh`/CANS/Cholesky-inv OR "It Cancels" Triton kernel + amortized periodic Cholesky refresh
   - `apply_ms`: preconditioner application (`apply_poles` / `P.mT @ Gt @ P`), grafting/KL-clip, momentum, weight decay, weight update
   - `sync_ms`: 8-GPU parameter broadcast / `all_gather`
   - `aux_ms`: AdamW step on embeddings and RMSNorm

---

## 7. Recommended Hyperparameters & Benchmark Comparison Matrix

All 2D-matrix optimizers pair with identical auxiliary AdamW (`lr=3e-4`, `betas=(0.9, 0.95)`, `wd=0.1` on embeddings, `wd=0.0` on RMSNorm), linear warmup `60` steps, cosine decay to `0.1 × peak_lr`, grad clip `1.0`, `seed=42`, global batch `524,288` tokens (`1,200` steps = `629.1M` tokens). Run the 250-step 3-point peak-LR sweep from [env_and_benchmark.md](file:///home/catid/second/docs/env_and_benchmark.md) Section 6.2 before full 1,200-step runs:

| Optimizer Configuration | `decomp_mode` | Update Freq | Key Hyperparameter Defaults | 250-Step LR Sweep Grid |
|---|---|---|---|---|
| **1. AdamW (Baseline)** | `none` | — | $\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}, \lambda_{\text{wd}}=0.1$ | `{3e-4, 6e-4, 1e-3}` |
| **2. Shampoo — Standard** | `eigh` | $T_{\text{inv}}=10$ *(+200-step $T=1$ profile)* | $\alpha=1/4, \beta_1=0.9, \beta_2=0.95, \epsilon=10^{-6}$, Adam grafting ($\beta_{2g}=0.95$), $\lambda_{\text{wd}}=0.1$ | `{3e-4, 6e-4, 1e-3}` |
| **3. Shampoo — Fast ("It Cancels")** | `it_cancels` | **$T_{\text{inv}}=1$** ($q_{\text{ref}}=25$) | Same as above + $q=4$ poles on $[10^{-4}, 4.0]$, sketch $k=4$ | Same best LR as #2 *(verify $\pm 0.5\times$)* |
| **4. OKLS — Standard (`eigh`)** | `eigh` | $T_{\text{inv}}=10$ *(+200-step $T=1$ profile)* | $\beta_1=0.9684, \beta_2=0.9482, \epsilon=10^{-9}, \lambda_{\text{wd}}=0.0303$ (AdamC), $\mu$P shape scale | `{3e-2, 6e-2, 9.4e-2}` |
| **5. OKLS — Official CANS *(Reference)*** | `cans` | **$T_{\text{inv}}=1$** | Identical to #4, 10-step Scaled CANS (54 FP16 GEMMs/layer) | Same best LR as #4 |
| **6. OKLS — Fast ("It Cancels")** | `it_cancels` | **$T_{\text{inv}}=1$** ($q_{\text{ref}}=25$) | Identical to #4 + $q=4$ poles on $[10^{-4}, 4.0]$, sketch $k=4$ | Same best LR as #4 *(verify $\pm 0.5\times$)* |
| **7. K-FAC — Standard** | `eigh` / `chol_inv` | $T_{\text{inv}}=10$ *(+200-step $T=1$ profile)* | $\beta_1=0.9, \beta_2=0.95$, damping $\gamma=10^{-2}$, KL-clip $\kappa_{\text{KL}}=10^{-3}$, $\lambda_{\text{wd}}=0.1$ | `{3e-3, 1e-2, 3e-2}` |
| **8. K-FAC — Fast ("It Cancels")** | `it_cancels` | **$T_{\text{inv}}=1$** ($q_{\text{ref}}=25$) | Identical to #7 + single pole ($q=1$) + double-sided $A_w$ KL-clip + token sub-block $S=256, k=4$ | Same best LR as #7 *(verify $\pm 0.5\times$)* |

---

## 8. Numerical Stability Guards & Required Unit Test Invariants

### 8.1 Mandatory Runtime Stability Guards
1. **Strict FP32 & No-TF32 Context:** All Cholesky updates, `P @ z`, prefix scans, and `cholesky_ex` / `solve_triangular` refreshes run in FP32 with `torch.backends.cuda.matmul.allow_tf32 = False`.
2. **Upper-Triangle Zero Invariant:** After every refresh, explicitly zero the upper triangle (`P.tril_().contiguous()`); Kernel 1 and Kernel 2 mask writes to `cols <= row` so upper-triangle entries remain bitwise `0.0`.
3. **Zero-Vector Safety:** Clamp $a_k \ge 1.0, b_k \ge 1.0$ inside the scan; if $\|z\|_2 = 0$, the update is the exact identity ($P^+ = P, A_w^+ = A_w$) with zero NaNs.
4. **Refresh `cholesky_ex` Jitter Escalation:** On periodic refresh, symmetrize $S \leftarrow \frac{1}{2}(S + S^\top)$ and call `torch.linalg.cholesky_ex`. If any batch slice returns `info != 0`, escalate diagonal jitter by $10\times$ (up to 5 tries) before falling back to diagonal inverse square root; assert `torch.isfinite(P).all()`.
5. **Symmetrization & Non-Negative Fisher Norm:** Re-symmetrize K-FAC's $A_{w,A}, A_{w,B}$ after each rank-$k$ update and clamp $\phi_t \ge \epsilon$ before `sqrt(kl_clip / (lr^2 * phi_t))`.
6. **Int64 Indexing:** All Triton kernels cast batch/row/col IDs to `tl.int64` prior to stride arithmetic (Fix F1).

### 8.2 Mandatory Automated Unit Test Invariants (`tests/`)
The implementation engineer MUST verify every invariant below in automated `pytest` tests before launching 8-GPU benchmarks:

1. **Core "It Cancels" Algebraic Exactness (FP64 & FP32):**
   - Single-step and 25-step unscaled-EMA updates of `(P, Aw)` (both Kernel 1 inverse-only and Kernel 2 symmetric `w=z` double-sided) vs. fresh FP64 `cholesky` + `solve_triangular` on ranks $r \in \{1, 33, 64, 129, 512, 1536\}$ and batches $B \in \{1, 4, 24\}$:
     - **FP64 reference path:** relative error $\|P - P_{\text{exact}}\|_F / \|P_{\text{exact}}\|_F < 10^{-12}$ and $\|A_w - A_{w,\text{exact}}\|_F / \|A_{w,\text{exact}}\|_F < 10^{-12}$.
     - **FP32 Triton GPU path** ($\kappa \le 10^2$): single-step rel. err $< 2 \times 10^{-6}$; 25-step pre-refresh rel. err $< 5 \times 10^{-5}$; strict bitwise `0.0` in upper triangle of `P`; exact identity preservation for `z = 0`.
2. **Rational Zolotarev–Lawson Approximation & SPD Invariants:**
   - Assert $w_j > 0$, $\sigma_j > 0$, $c_0 \ge 0$ for both $\alpha = 1/2$ and $\alpha = 1/4$ ($q \in \{4, 6\}$).
   - Max relative scalar error on $[10^{-4}, 4.0]$: `< 1.2%` at $q=4$ and `< 0.15%` at $q=6$ for both $\alpha = 1/2$ and $\alpha = 1/4$.
   - Over a 25-step EMA trajectory at $\kappa = 10^4$, reconstructed $\widehat{S^{-\alpha}}$ is symmetric ($\|\widehat{M} - \widehat{M}^\top\|_F / \|\widehat{M}\|_F < 10^{-6}$), strictly SPD ($\lambda_{\min} > 0$), and matches exact `eigh` within `< 1.5%` ($q=4$) / `< 0.6%` ($q=6$).
   - Verify $\langle G, \widehat{S_a^{-\alpha}} G \widehat{S_b^{-\alpha}} \rangle > 0$ for random non-zero $G$ (guaranteed descent direction).
3. **Unbiasedness of Rank-$k$ Sketching Estimators:**
   - Average over 2,000 draws of Rademacher sketches for Shampoo ($Z_L Z_L^\top$), OKLS ($Z_a Z_a^\top$), and K-FAC sub-block token sketches ($Z_A Z_A^\top, Z_B Z_B^\top$) and verify relative Frobenius error vs. exact full-matrix covariances $< 5\%$ (scaling as $O(1/\sqrt{2000 k})$).
4. **K-FAC Hook Scaling & Exact Whitened Fisher Quadratic Norm Identity:**
   - On a 2-layer MLP with `F.cross_entropy(..., reduction='mean')`, verify `N_tok * (D_bar.T @ D_bar)` equals exact mean per-token $\frac{1}{N_{\text{tok}}} \sum_s d_s d_s^\top$ to `< 1e-5`.
   - Over a 20-step EMA trajectory, verify K-FAC's double-sided whitened Fisher norm $s_{\text{ema}} \langle \widetilde{G}_t, A_{w,B} \widetilde{G}_t A_{w,A} \rangle$ matches exact dense $\langle U_t, B_t U_t A_t \rangle$ to `< 1e-13` (FP64) / `< 1e-4` (FP32).
5. **Synthetic Ill-Conditioned Quadratic Convergence ($\kappa = 10^4$):**
   - On $\min_W \frac{1}{2} \|H_L^{1/2}(W - W^*) H_R^{1/2}\|_F^2$ ($32 \times 32$, $\kappa(H_L) = \kappa(H_R) = 10^2 \Rightarrow \kappa(H_R \otimes H_L) = 10^4$), run 150 steps of all 6 variants (Standard & Fast Shampoo, Standard & Fast OKLS, Standard & Fast K-FAC): every fast variant must reduce loss by $> 95\%$ (`> 99.9%` for Shampoo/OKLS) with zero NaNs and match final loss of its exact baseline within a factor of $1.5\times$.
6. **Isolated GPU Kernel Speedup & Distributed Parity:**
   - On 1× B300 at $r \in \{1536, 4096\}$ (matching the 530M Llama shapes with batch sizes `22q` and `6q`), verify `batched_pinv_rank1` and `batched_doublesided_sym_rank1` beat exact `eigh` by $> 20\times$ per step and beat fresh `cholesky + solve_triangular` at steady state.
   - On 2+ GPUs (or 8 GPUs), verify sharded vs. replicated optimizer step produces identical parameter norms / finite decreasing loss on a tiny Transformer and emits all 5 required keys in `last_step_timings`.

---

## Appendix A. Self-Contained Reference Constants & Pole Generator

### A.1 AGM + Lawson Zolotarev Rational Pole Generator (Zero External Dependencies)
```python
import numpy as np

def _agm_ellipk(m: float) -> float:
    a, b = 1.0, float(np.sqrt(1.0 - m))
    for _ in range(30):
        a, b = 0.5 * (a + b), float(np.sqrt(a * b))
        if abs(a - b) < 1e-16:
            break
    return float(np.pi / (2.0 * a))

def _agm_ellipj(u: np.ndarray, m: float):
    a, b, c = [1.0], [float(np.sqrt(1.0 - m))], [float(np.sqrt(m))]
    while abs(c[-1]) > 1e-15:
        an, bn = a[-1], b[-1]
        a.append(0.5 * (an + bn)); b.append(float(np.sqrt(an * bn))); c.append(0.5 * (an - bn))
    N = len(a) - 1
    phi = (2.0 ** N) * a[N] * np.asarray(u, dtype=np.float64)
    for n in range(N, 0, -1):
        phi = 0.5 * (phi + np.arcsin((c[n] / a[n]) * np.sin(phi)))
    sn, cn = np.sin(phi), np.cos(phi)
    return sn, cn, np.sqrt(1.0 - m * sn * sn)

def compute_rational_poles(alpha: float, lmin: float = 1e-4, lmax: float = 4.0, q: int = 4):
    """Return (sigmas, weights, c0) with sigma_j > 0, w_j > 0, c0 >= 0 approximating x^(-alpha) on [lmin, lmax]."""
    r_min = lmin / lmax
    m_param = 1.0 - r_min
    K_k = _agm_ellipk(m_param)
    u_j = (np.arange(1, q + 1) - 0.5) * K_k / q
    sn, cn, _ = _agm_ellipj(u_j, m_param)
    sigmas = lmax * r_min * (sn / cn) ** 2
    xs = np.geomspace(lmin, lmax, 500)
    exact = xs ** (-alpha)
    A_rel = np.column_stack([1.0 / (xs + s) for s in sigmas] + [np.ones_like(xs)]) / exact[:, None]
    b_rel = np.ones_like(xs)
    wt = np.ones_like(xs)
    for _ in range(30):
        coeffs, _, _, _ = np.linalg.lstsq(A_rel * np.sqrt(wt)[:, None], b_rel * np.sqrt(wt), rcond=None)
        wt = wt * np.maximum(np.abs(A_rel @ coeffs - b_rel), 1e-12)
        wt /= wt.mean()
    w, c0 = coeffs[:-1], float(coeffs[-1])
    assert np.all(w > 0) and c0 >= 0, "Rational weights must remain strictly non-negative"
    return sigmas.astype(np.float32), w.astype(np.float32), c0
```

### A.2 Official Scaled CANS Constants (for Optional `OKLS-CANS` Reference Baseline)
Directly from `tilde-research/online-kl-shampoo-release/okls/scaled_cans_coupled_ns.py` (arXiv:2506.10935, $M = 16384.0$, 10 steps):
```python
CANS_COEFFS = [
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
]
_M = 16384.0
_Z_MAX = [1.0, 5.183, 13.403, 34.409, 86.731, 209.09, 457.55, 850.85, 1352.0, 2035.0, 3052.5]
_Y_MAX = [1.0, 1.297, 1.726, 1.473, 1.545, 1.415, 1.273, 1.148, 1.0, 1.0, 1.0]
_P_MAX = [1.0, 3.98, 3.95, 3.88, 3.71, 3.32, 2.60, 1.73, 1.15, 1.008, 1.0]
```
With $S_Z = M / Z_{\max}, S_Y = M / Y_{\max}, S_P = M / P_{\max}$, normalize $Y_0 = \frac{S_{Y,0}}{1.01 \lambda_{\max}^{\text{bound}}(S)} S$, run Step 0 ($Z_1 = S_{Z,1}(a_0 I + b_0 Y_0), Y_1 = S_{Y,1}(a_0 Y_0 + b_0 Y_0^2)$), Steps 1–8 ($P_k = \alpha_{P,k} Z_k Y_k$ in FP16; $Y_{k+1} = \beta_{Y,k} Y_k + \alpha_{Y,k} Y_k P_k$ and $Z_{k+1} = \beta_{Z,k} Z_k + \alpha_{Z,k} P_k Z_k$ via FP16 `baddbmm` with FP32 `out_dtype`), and Step 9 ($Z_{10}$ rescaled by $1/(S_{Z,10}\sqrt{1.01\lambda_{\max}^{\text{bound}}})$, symmetrized).

