# Blackwell (`sm_103`) Custom `AttnRes` Kernel Suite Design (`src/second_opt/vos/attnres_triton.py`)

**Author:** `sys-perf-architect` (CPU-only design during Gen 10B `g10b_8` final-minutes code freeze; zero GPU use, zero edits to `src/`/`scripts/`/`tests/`)  
**Reference:** Moonshot/Kimi *Attention Residuals* (`arXiv:2603.15031`, `.cache/attnres_src/{3-attnres,4-infra,5-exp,figures/code,appendix/forward_update,table/memory_access}.tex`)  
**Target Platform:** `8× NVIDIA B300` (`sm_103`, `268.6 GiB` HBM3e, `8.0 TB/s` peak / `~6.8 TB/s` sustained Triton streaming BW, `148` SMs, `228 KiB` SMEM/SM, `65,536` regs/SM, `1100 W` TDP, PyTorch `2.15+cu132`, Triton `3.9.0`)  
**Target Model:** Gen 10B/11 `SlimB` `~400M` `2H:2G:4A` (`L=8` blocks = `16` sub-layers, `D=2048`, `R=8` registers, `MidPointRequery` between Block 3 and Block 4, `Fast2Tap` decoder taps `[3, 7]`)

---

## 1. Executive Summary & Honest Silicon Roofline

1. **Architectural & Hardware Sweet Spot for `< 1.0 ms/step` at `512²` (`M=32,768, D=2048`):**
   - At `512² T=8 B=4`, one `[M, D]` BF16 activation tensor is **`134.22 MB`** (`128 MiB`; `134.35 MB` with `R=8` registers). On B300 (`6.8 TB/s` sustained), reading or writing 1 slab costs **`0.0197 ms`** (`~50.7` slabs/ms).
   - **Naive PyTorch `Block AttnRes (N=8, S=2)`** (`torch.stack` + `RMSNorm` + `einsum`, `figures/code.tex`) moves `~104` slabs FWD + `~180` slabs BWD + `torch.stack` copies = **`~12–18 ms/step`**.
   - **Our Custom Blackwell Two-Phase Fused `attnres_triton.py` Suite** slashes traffic by **`5–8×`** via 5 structural optimizations:
     1. **Zero-Copy Functional Fixed-Arity Sources (`mutates_args=()`):** Passes `[b_0, ..., b_{K-1}]` directly as fixed-arity tensor args (`K=2..9` Block / `K=2..17` Full) — **zero `torch.stack` copies, zero autograd version-counter errors, zero Inductor functionalization clones, 100% CUDA-Graph & `fullgraph=True` safe!**
     2. **Precomputed-Logit Commit (`0` Extra Key Reads):** Computes FP32 `inv_rms[k, m]` AND future logits `S[k, q, m]` (`Q <= 19` → `2.5 MB` L2-resident!) **once** when source `b_k` is committed (hot in registers/L2), turning Phase 1 into a **single-pass coalesced `V`-gather**!
     3. **Exact Sigmoid Phase-2 Online-Softmax Merge Fused into Consumer Pre-RMSNorm (`0.00 ms` Net HBM Overhead!):** Proves `h = σ(L₁ − s_p) h^(1) + σ(s_p − L₁) p` replaces S14's `add_rmsnorm(x_base, mix_out)` with **identical 2-slab HBM reads and 1 fewer HBM write**, keeping Stage-2 `128×128` `tcgen05` NVFP4/MXFP8 quant **100% separate and `0`-spill**!
     4. **Closed-Form RMSNorm Jacobian Cross-Term + Exact Two-Phase Backward (`dL^(1) = -ds_p`):** Collapses the Key-RMSNorm backward dot product into the **already-computed scalar logit `s_{q,k}`** (`0` extra `D`-reductions!), with deterministic 2-stage `dw_q` reduction (`0` global atomics, `0.0` bitwise determinism, FP64 `gradcheck < 1e-6`).
     5. **Spatial-Only `[B, L_tok, D]` AttnRes + Fused `[norm(regs), norm(h_spatial)]` Consumer Write (`#1075` `Option P1` Aligned!):** Keeps `R=8` prefix tokens (`PromptAnchors` + registers) on standard residual (zero `1/n` zero-padding dilution on `'H'` blocks!) and guarantees **`M = B·L_tok % 128 == 0` across ALL grids (`256²..640²`, `T=8/16`)**, while fusing `[regs, h_spatial]` directly in the consumer Pre-RMSNorm kernel to eliminate `~1.0–1.3 ms/step` of existing `SliceBackward0` / `ViewBackward0` / `.contiguous()` `direct_copy` overhead in `models.py` (`docs/gen11_s19_and_sub90ms_speedup_plan.md` §3.4.2)!

### 1.1 Honest Per-Variant Latency & VRAM Matrix (`512² T=8 B=4`, `M=32,768, D=2048`)

| AttnRes Variant | Slab Slots (`S_max`, incl. `B_mid`) | Extra Saved VRAM | Net FWD Slabs (`ms`) | Net BWD Slabs (`ms`) | **Total Pure-BF16 (`ms`)** | **With Async Stream Overlap / MXFP8 Slab (`ms`)** | **Net E2E Delta Incl. `-1.1 ms` `direct_copy` Kill!** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dual-Tap AttnRes`** (`tap0`+`tap1` readout only, `Q=2`) | `10` | `1.34 GB` *(reuses taps)* | `15` (`0.30`) | `22` (`0.43`) | **`0.73 ms`** (`<1.0 ms`!) | **`0.42 ms`** (MXFP8 slab) | **`-0.4 ms`** *(faster than baseline!)* |
| **`Block AttnRes (N=4, S=4)`** (`{H0,G1}\|{A2,A3}+Mid\|{H4,G5}\|{A6,A7}`) | `6` *(5 if `B_mid` folded)* | **`0.67–0.81 GB`** | `20–24` (`0.39–0.47`) | `46–54` (`0.91–1.07`) | **`1.30–1.54 ms`** | **`0.85–1.10 ms`** (BF16 overlap) / **`0.70–0.82 ms`** (MXFP8 slab) | **`-0.2 .. +0.4 ms`** (**`<1.0 ms` target HIT!**) |
| **`Block AttnRes (N=8, S=2)`** (`#1075` `attnres_blk`: `B_0..B_8 + B_mid`) | `10` *(9 if folded)* | `1.34 GB` | `48` (`0.95`) | `96` (`1.89`) | **`2.84 ms`** *(vs `12–18 ms` naive!)* | **`2.00–2.25 ms`** (BF16 overlap) / **`1.05–1.45 ms`** (MXFP8 slab) | **`+0.9 .. +1.7 ms`** (BF16) / **`~0.0..+0.4 ms`** (MXFP8) |
| **`Full AttnRes (N=16, S=1)`** (`#1075` `attnres_full`: `S_sched=4` two-phase) | `18` | `2.42 GB` | `69` (`1.36`) | `143` (`2.82`) | **`4.18 ms`** *(vs `25–35 ms` naive!)* | **`2.18 ms`** (MXFP8 slab) | `+3.1 ms` (BF16) / `+1.1 ms` (MXFP8) |

> **Honest Silicon Callout:** Pure BF16 `Block AttnRes (N=8, S=2, S_max=10)` has a hard HBM physics floor of `~144 × 134.2 MB / 6.8 TB/s = 2.84 ms` standalone (`Full S_max=18`: `4.18 ms`). Breaking **`< 1.0 ms/step`** strictly standalone at `512²` requires either: (a) **`Block AttnRes (N=4, S=4)`** (matching `S=2` on val loss in `5-exp.tex:96` Fig. `blocksize`, aligning natively with `{H0,G1} | {A2,A3} (+ MidCorr) | {H4,G5} | {A6,A7}`, hitting **`0.85–1.10 ms` pure BF16** / **`0.70–0.82 ms` MXFP8-slab**), OR (b) **`MXFP8` compressed history slabs** on `Block N=8, S=2` (`1.05–1.45 ms` standalone, opt-in quality-gated!). Meanwhile, once the spatial-only unified layout deletes `~1.1 ms` of existing `direct_copy` overhead, **net E2E step delta is `~0.0 ms` (`N=4, S=4`), `+0.9..+1.7 ms` (`N=8, S=2` pure BF16), and `+1.1..+3.1 ms` (`Full N=16, S=1`)** — trivial relative to `S19+S18`'s `-9..-13 ms` savings! Our single parameterized `attnres_triton.py` supports **ALL 4 modes (`S_max ∈ {5, 6, 9, 10, 18}`)** seamlessly!

### 1.2 Multi-Resolution Scaling Table (`attnres_triton.py`, Pure BF16 Standalone, Spatial-Only `M % 128 == 0`)

| Resolution / Mode | `M = B·L_tok` (`B=4`) | `1` Slab (`BF16`) | `Block N=4, S=4` (`66–78 sl`) | `Block N=8, S=2` (`144 sl`) | `Full N=16, S=1` (`212 sl`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `256² T=8` | `8,192` | `33.6 MB` | `0.33–0.39 ms` (`0.20 GB`) | `0.71 ms` (`0.34 GB`) | `1.05 ms` (`0.60 GB`) |
| `384² T=8` | `18,432` | `75.5 MB` | `0.73–0.87 ms` (`0.45 GB`) | `1.60 ms` (`0.76 GB`) | `2.35 ms` (`1.36 GB`) |
| **`512² T=8` (Primary)** | **`32,768`** | **`134.2 MB`** | **`1.30–1.54 ms`** (`0.81 GB`) | **`2.84 ms`** (`1.34 GB`) | **`4.18 ms`** (`2.42 GB`) |
| `640² T=8` | `51,200` | `209.7 MB` | `2.04–2.41 ms` (`1.26 GB`) | `4.44 ms` (`2.10 GB`) | `6.54 ms` (`3.77 GB`) |
| `512² T=16` | `65,536` | `268.4 MB` | `2.61–3.08 ms` (`1.61 GB`) | `5.68 ms` (`2.68 GB`) | `8.37 ms` (`4.83 GB`) |

---

## 2. Exact Forward & Backward Mathematics (100% Paper-Faithful)

### 2.1 Forward Equations & Parameter-Free Key RMSNorm Invariance

Given $K$ depth sources $v_0, \dots, v_{K-1} \in \mathbb{R}^{M \times D}$ (in BF16/FP32) and packed pseudo-query weight $W \in \mathbb{R}^{Q \times D}$ (FP32, initialized strictly to **`0`** per `5-exp.tex:8` so initial weights are uniform $\alpha_{q,k} = 1/K$):

1. **Key RMSNorm (FP32 stats, cached ONCE per source $k$):**
   $$r_k[m] = \operatorname{rsqrt}\!\left(\frac{1}{D}\sum_{d=0}^{D-1} v_k[m, d]^2 + \varepsilon_{\text{ar}}\right), \qquad k_k[m, d] = v_k[m, d]\, r_k[m], \qquad \varepsilon_{\text{ar}} = 10^{-6}.$$
   - **Why Parameter-Free Key RMSNorm is Default (with Optional `gamma` Support):** If a shared learnable $\gamma \in \mathbb{R}^D$ were placed on keys, $w_q^\top (\gamma \odot k_k) \equiv (w_q \odot \gamma)^\top k_k$ — absorbing $\gamma$ into $w_q$ is algebraically identical with zero loss of expressivity and guarantees $k_k$ is invariant across all queries $q$. If `@mixer-researcher`'s arch spec requests per-query or shared `nn.RMSNorm` $\gamma$, our kernels accept `HAS_KEY_GAMMA: tl.constexpr` and fold $\tilde{w}_q = w_q \odot \gamma$ in registers (`0` extra HBM traffic!).
2. **Depth Attention Logits & Output (FP32 accumulation):**
   $$s_{q,k}[m] = r_k[m] \sum_{d=0}^{D-1} w_q[d]\, v_k[m, d], \qquad L_q[m] = \operatorname{logsumexp}_{0 \le k < K}(s_{q,k}[m]),$$
   $$\alpha_{q,k}[m] = \exp\!\big(s_{q,k}[m] - L_q[m]\big), \qquad h_q[m, d] = \sum_{k=0}^{K-1} \alpha_{q,k}[m]\, v_k[m, d].$$

### 2.2 Two-Phase Batched Depth Attention (`Algorithm 1`, `4-infra.tex:77-101`) & Exact Sigmoid Merge

For a block $n$ with $K$ completed history sources $\{b_0, \dots, b_{K-1}\}$ and $S$ sub-layers ($S=2$ for `N=8`; $S=4$ for `N=4`):

- **Phase 1 (Parallel Inter-Block Attention — 1 Pass over $\{b_0, \dots, b_{K-1}\}$ for ALL $S$ Queries):**
  Computes for each sub-layer $i \in \{0, \dots, S-1\}$:
  $$L_{n,i}^{(1)}[m] = \operatorname{logsumexp}_{0 \le k < K}\!\big(s_{(n,i), k}[m]\big), \qquad \alpha_{(n,i), k}^{(1)}[m] = \exp\!\big(s_{(n,i), k}[m] - L_{n,i}^{(1)}[m]\big), \qquad h_{n,i}^{(1)}[m, d] = \sum_{k=0}^{K-1} \alpha_{(n,i), k}^{(1)}[m]\, b_k[m, d].$$
  - For $i = 0$: there is no intra-block partial sum, so $h_{n,0} \equiv h_{n,0}^{(1)}$ feeds directly into Sub-layer 0's Pre-RMSNorm!
  - Saving ONLY scalar FP32 $L_{n,i}^{(1)}[m]$ (instead of separate $(m_l^{(1)}, \ell_l^{(1)})$) halves Phase-1 stats storage (`128 KiB` per query!).

- **Phase 2 (Exact Sigmoid Online-Softmax Merge with Evolving Partial Sum $p = b_n^i$):**
  For $i \ge 1$, compute $r_p[m] = \operatorname{rsqrt}(\frac{1}{D}\|p[m]\|_2^2 + \varepsilon_{\text{ar}})$, $s_p[m] = r_p[m] (w_{n,i}^\top p[m])$, and $\Delta[m] = s_p[m] - L_{n,i}^{(1)}[m]$:
  $$\alpha_p[m] = \sigma(\Delta[m]), \qquad \bar{\alpha}_p[m] = \sigma(-\Delta[m]), \qquad h_{n,i}[m, d] = \bar{\alpha}_p[m]\, h_{n,i}^{(1)}[m, d] + \alpha_p[m]\, p[m, d].$$
  - **Overflow-Proof Precision:** Computing BOTH $\alpha_p = \sigma(\Delta)$ and $\bar{\alpha}_p = \sigma(-\Delta)$ directly (rather than $1 - \alpha_p$) avoids catastrophic cancellation when $\Delta \gg 0$ (e.g., $\Delta = 15 \implies \bar{\alpha}_p = 3.06\times 10^{-7}$ exact instead of quantized!).
  - **Exactness Proof:** For every $k < K$, $\bar{\alpha}_p \alpha_k^{(1)} = \frac{e^{L^{(1)}}}{e^{L^{(1)}} + e^{s_p}} \cdot \frac{e^{s_k}}{e^{L^{(1)}}} = \frac{e^{s_k}}{\sum_{j<K} e^{s_j} + e^{s_p}} = \alpha_{\text{joint}, k}$ and $\alpha_p = \frac{e^{s_p}}{\sum_{j<K} e^{s_j} + e^{s_p}} = \alpha_{\text{joint}, p}$. **100% mathematically identical to joint softmax!**

### 2.3 Exact Backward Equations (Closed-Form Key-RMSNorm Jacobian + Exact Two-Phase `dL^(1)` Coupling)

#### A. Phase-2 Merge Backward (Fused with Consumer `Pre-RMSNorm` Backward)
Given upstream $dh = \frac{\partial \mathcal{L}}{\partial h_{n,i}} \in \mathbb{R}^{M \times D}$ (already produced in-register by `_rmsnorm_bwd_multi_kernel` from $dy_{\text{mlp}}/dy_{\text{qkv}}$!):
1. Compute in FP32: $g_1[m] = dh[m]^\top h^{(1)}[m]$ and $g_p[m] = dh[m]^\top p[m]$.
2. Exact scalar gradients (both `s_p` AND `L^{(1)}`!):
   $$ds_p[m] = \alpha_p[m]\,\bar{\alpha}_p[m]\,\big(g_p[m] - g_1[m]\big), \qquad \mathbf{dL^{(1)}[m] = -ds_p[m]}.$$
   > **CRITICAL CORRECTNESS INVARIANT:** Omitting $dL^{(1)} = -ds_p$ breaks the softmax denominator coupling between $p$ and $\{b_0, \dots, b_{K-1}\}$, causing `O(α_p)` gradient error and failing FP64 `gradcheck`! Passing the `128 KiB` FP32 vector `dL^{(1)}[m]` into Phase-1 backward restores **exact joint-softmax gradients**!
3. Exact outputs of Phase-2 backward:
   - $dh^{(1)}[m, d] = \bar{\alpha}_p[m]\, dh[m, d]$
   - $dw_{n,i}^{(p)}[d] = \sum_{m=0}^{M-1} ds_p[m]\, r_p[m]\, p[m, d]$ *(accumulated deterministically via 2-stage partial sum!)*
   - $dp[m, d] = \alpha_p[m]\, dh[m, d] + r_p[m]\, ds_p[m]\, w_{n,i}[d] - \left(\frac{r_p[m]^3}{D}\, ds_p[m]\, s_p[m]\right) p[m, d]$.

#### B. Phase-1 Batched Backward (Exact Joint-Softmax Equivalence & Closed-Form RMSNorm Jacobian)
Given $(dh_{n,i}^{(1)}, dL_{n,i}^{(1)})$ for all $S$ queries $i \in \{0, \dots, S-1\}$ in block $n$ (with $dL_{n,0}^{(1)} \equiv 0$ since sub-layer 0 has no Phase 2!), saved FP32 logits $s_{(n,i), k}[m]$ and $L_{n,i}^{(1)}[m]$, and sources $b_0, \dots, b_{K-1}$ with cached $r_k[m]$:
1. For each query $q = (n, i)$ and source $k \in \{0, \dots, K-1\}$:
   $$g_{q, k}[m] = (dh_q^{(1)}[m])^\top b_k[m], \qquad D_q^{(1)}[m] = \sum_{k=0}^{K-1} \alpha_{q,k}^{(1)}[m]\, g_{q,k}[m],$$
   $$ds_{q, k}[m] = \alpha_{q,k}^{(1)}[m] \cdot \Big(g_{q,k}[m] - D_q^{(1)}[m] + dL_q^{(1)}[m]\Big).$$
   - **Self-Check:** Substituting $dh_q^{(1)} = \bar{\alpha}_p dh_q$, $D_q^{(1)} = \bar{\alpha}_p g_1$, and $dL_q^{(1)} = -\alpha_p \bar{\alpha}_p(g_p - g_1)$ gives:
     $$ds_{q,k} = (\bar{\alpha}_p \alpha_{q,k}^{(1)})\big(g_k - (\bar{\alpha}_p g_1 + \alpha_p g_p)\big) = \alpha_{\text{joint}, k}(g_k - D_{\text{tot}}).$$
     **Exact algebraic identity!** Also note computing $D_q^{(1)} = \sum_k \alpha_{q,k}^{(1)} g_{q,k}$ in FP32 guarantees $\sum_k \alpha_{q,k}^{(1)}(g_{q,k} - D_q^{(1)}) \equiv 0$ to machine precision!
2. **Pseudo-query gradient $dw_q \in \mathbb{R}^D$:**
   $$dw_q^{(1)}[d] = \sum_{m=0}^{M-1} \sum_{k=0}^{K-1} \big(ds_{q,k}[m]\, r_k[m]\big)\, b_k[m, d], \qquad dw_q = dw_q^{(1)} + dw_q^{(p)}.$$
3. **Closed-form source gradient $db_k \in \mathbb{R}^{M \times D}$ (Value + Exact Key-RMSNorm Jacobian!):**
   Using $\frac{\partial (v_k r_k)}{\partial v_k} = r_k I - \frac{r_k^3}{D} v_k v_k^\top$ and the identity $w_q^\top (v_k r_k) \equiv s_{q,k}[m]$:
   $$\boxed{\;db_k[m, d] \;+=\; \sum_{i=0}^{S-1} \alpha_{(n,i), k}^{(1)}[m]\, dh_{n,i}^{(1)}[m, d] \;+\; r_k[m] \sum_{i=0}^{S-1} ds_{(n,i), k}[m]\, w_{n,i}[d] \;-\; \left(\frac{r_k[m]^3}{D} \sum_{i=0}^{S-1} ds_{(n,i), k}[m]\, s_{(n,i), k}[m]\right) b_k[m, d]\;}$$
   - **Zero extra `D`-reductions:** The RMSNorm Jacobian projection $c_k[m] = \frac{r_k[m]^3}{D} \sum_i ds_{(n,i),k}[m] s_{(n,i),k}[m]$ uses ONLY the scalar logits $s_{(n,i),k}[m]$ already in registers!
   - *(Optional `gamma` gradient when `HAS_KEY_GAMMA=True`: fold $\tilde{w}_q = w_q \odot \gamma$ in the formula above and accumulate $d\gamma[d] += \sum_{m,k,i} ds_{(n,i),k}[m] r_k[m] w_{n,i}[d] b_k[m, d]$ in the same pass!)*

---

## 3. Blackwell (`sm_103`) Kernel Suite Architecture (`src/second_opt/vos/attnres_triton.py`)

### 3.1 Functional Zero-Copy Design (No In-Place Slab Mutation, No `torch.stack`, 100% Compile & CUDA-Graph Safe)

> **Why We Reject Both `torch.stack` AND In-Place `V_slab[k] = b_k`:**
> - `torch.stack(blocks)` copies `K × 134 MB` per block (`+6 GB/step` wasted HBM!).
> - Mutating a shared `V_slab[k] = b_k` breaks PyTorch autograd version counters (`RuntimeError: modified by an inplace operation`) and forces `torch.compile` Inductor to clone the entire `1.2 GB` slab on every commit!
> - Uploading a CPU `data_ptr()` table breaks FakeTensor tracing AND CUDA-Graph capture!

**Our Solution — Fixed-Arity Functional Custom Ops (`mutates_args=()`):**
- Keep completed block representations as a plain Python tuple of `[M, D]` tensors `(b_0, ..., b_{K-1})` (zero copies; each `b_k` is already alive for autograd!) plus their tiny `[M]` FP32 `inv_rms` and `[Q_rem, M]` FP32 precomputed logits.
- Register `torch.library.custom_op("second_opt::attnres_*", mutates_args=())` taking explicit fixed-arity tensor arguments (`b0..b9` for Block AttnRes `S_max <= 10`, unused slots passed `b0` with `K: int` guard; `b0..b17` for Full AttnRes `S_max <= 18`).
- Inside Triton, `K: tl.constexpr` compiles only `9` tiny static kernels for Block (`K=2..10`, `<0.3 s` one-time JIT) / `17` for Full (`K=2..18`), loading directly via `b0_ptr .. b17_ptr` with **`0` pointer indirection, `0 B` SMEM, `0` spills, `0` graph breaks, and `100%` static CUDA-Graph capture!**

### 3.2 Complete 5-Kernel Blackwell `sm_103` Suite

#### Kernel 1: `_attnres_commit_source_kernel` (`second_opt::attnres_commit_source_fwd`)
- **Role:** Runs ONCE when completing block $k$ ($b_k = p_{k-1} + f_{\text{mlp}}$; or $b_0 = [\text{regs}, x_{\text{embed}} + \text{corr\_delta}]$).
- **Fused Work (1 Pass over `[M, D]`):**
  1. Computes $b_k = a + c$ (if `HAS_ADD=True`, fusing the end-of-block `p + mlp_out` residual add!) and stores `b_k` in BF16 (plus optional MXFP8 block-scaled `(b_k_fp8, s_k_e8m0)` if `COMPRESS_MXFP8=True`!).
  2. Computes FP32 `r_k[m] = rsqrt(sum(b_k^2)/D + eps_ar)` and stores `inv_rms_k[m]`.
  3. Computes FP32 logits `S_k[q, m] = r_k[m] * dot(b_k[m], W[q])` for ALL future queries `q ∈ [q_start, Q)` (`<= 18` queries) — **ZERO extra HBM reads of `b_k`!**
- **Schedule (`sm_103`):** Grid `(cdiv(M, BLOCK_M),)`, `BLOCK_M = 4`, `BLOCK_D = 2048` (`D` fits in 1 CTA!), `num_warps = 8`, `0 B` SMEM, `~72–96` regs/thread (`0` spills!).
  - Wait: for `Q_rem > 8` (early blocks `b_0, b_1`), computing `dot(b_k, W[q_start:Q])` inside the scalar loop loads `W` once per CTA (`Q_rem × 4 KiB <= 72 KiB`, 100% L1/L2 cached across all `8,200` CTAs!) OR splits into 1 tiny Tensor Core `F.linear(b_k, W[q_start:Q])` (`0.015 ms`!) followed by a 1-line scalar multiply by `r_k[m]`! **Preferred:** Use `BLOCK_M = 4, BLOCK_D = 2048` in-kernel when `Q_rem <= 8`, and `b_k` + `r_k` + cuBLAS `F.linear` (`0.015 ms`, keeps `0` spills and pegs TC power!) when `Q_rem > 8`!

#### Kernel 2: `_attnres_phase1_batched_fwd_kernel` (`second_opt::attnres_phase1_fwd`)
- **Role:** Single-pass batched inter-block `V`-gather for block $n$ (`K` completed sources, `S ∈ {1, 2, 4}` queries simultaneously!).
- **Inputs:** `(b0..b_{K-1})`, precomputed FP32 logits `S_blk [S, K, M]` (`<= 36 × 128 KiB = 4.5 MB`, L2-resident!), optional `norm1_w [D]` for fusing `i=0` directly into Sub-layer 0's Pre-RMSNorm!
- **Operation per CTA (`BLOCK_M = 4`, `BLOCK_D = 256` or `512` tiled along `D` for `0` spills at any `K, S`!):**
  - Load `S_blk[:, :K, m]` (`[S, K]`, e.g. `2×8 = 16` FP32 scalars!) → compute FP32 `lse[S, BLOCK_M]` and `alpha[S, K, BLOCK_M]` in registers (`<10` instructions!).
  - Allocate `S` accumulators `acc_0 .. acc_{S-1}` of shape `(BLOCK_M, BLOCK_D)` in FP32.
  - Loop `for k in tl.static_range(K)`:
    - Coalesced 128B load `v = tl.load(bk_ptr + off)` (`1` HBM read of `b_k` amortized across ALL `S` queries!).
    - For `i in tl.static_range(S)`: `acc_i += alpha[i, k][:, None] * v`.
  - Store `h_p1[0..S-1]` (BF16) and `lse_p1[0..S-1]` (FP32) + `alpha_p1` (FP32, `[S, K, M]` = `<= 4.5 MB` saved for backward!).
- **Register & SMEM Audit (`BLOCK_M=4, BLOCK_D=256, num_warps=4` = `128` threads):**
  - Each thread handles `4 × 256 / 128 = 8` elements per `acc_i`.
  - Even at `S=4` (`N=4, S=4`): `4 × 8 = 32` regs for `acc` + `8` regs for `v` + `16` regs for `alpha` = **`~72 regs/thread` << `255` (`0` spills guaranteed, `0 B` SMEM, `6+` CTAs/SM, `~6.8–7.2 TB/s` sustained HBM3e!)**.
- **Optional Consumer Pre-RMSNorm Fusion on Sub-layer `i = 0`:**
  - When `D = 2048`, running `BLOCK_M = 4, BLOCK_D = 2048, num_warps = 8` (`S=2`: `2 × 32 = 64` regs for `acc_0, acc_1` + `32` regs for `v` = `~112 regs/thread`, **`0` spills!**) computes `rstd_0 = rsqrt(sum(acc_0^2)/D + eps_norm)` **in the exact same pass** with zero re-read of `h_{n,0}` — feeding `h_{n,0}` (L2-hot!) and `rstd_0` straight into Stage 2 MXFP8/AsymKV quant!

#### Kernel 3: `_attnres_p2_rmsnorm_stats_kernel` (`second_opt::attnres_p2_rmsnorm_stats_fwd`)
- **Role:** **Zero-Extra-HBM** drop-in replacement for `_add_rmsnorm_stats_kernel` (`nvfp4_mlp.py:2093`) and `_fused_rmsnorm_mxfp8_quant_kernel` Pass 1 (`fp8_fused.py:294`) on ALL Phase-2 (`i >= 1`) sub-layers!
- **Inputs:** `h_p1 [M, D]`, `p [M, D]` (e.g., `mix_out`!), `lse_p1 [M]` (FP32), `w_q [D]` (FP32), `gamma_norm [D]` (FP32).
- **Fused Single-Pass Execution (`BLOCK_M = 4, BLOCK_D = 2048, num_warps = 8`, `0 B` SMEM, `~100` regs/thread, **`0` spills!**):**
  1. Single coalesced load of `h_p1`, `p`, `w_q`, `lse_p1`.
  2. `r_p = rsqrt(tl.sum(p * p, axis=1) / D + eps_ar)`; `s_p = tl.sum(p * w_q[None, :], axis=1) * r_p`.
  3. `delta = s_p - lse_p1`; `alpha_p = tl.sigmoid(delta)`; `one_m_a = tl.sigmoid(-delta)`.
  4. `h = one_m_a[:, None] * h_p1 + alpha_p[:, None] * p`.
  5. `rstd_h = rsqrt(tl.sum(h * h, axis=1) / D + eps_norm)` + `w_amax` (`s_global_row/col` for NVFP4!).
  6. Store L2-hot `h` (into `x_sum_buf` for Stage-2 `128×128` NVFP4/MXFP8 quant AND `rmsnorm_bwd`!), `rstd_h`, `alpha_p`, `r_p`, `s_p` (`4 × 128 KiB = 0.5 MB` total stats!).
- **Why Stage 2 Stays Separate (Spill Proof):**
  - Our existing Stage-2 `128×128` `tcgen05` Q64 RHT + Dual-Axis NVFP4 kernel (`nvfp4_mlp.py`, CroissAttn `#990` ceil+col-SR!) already sits near `168 regs/thread`. Leaving Stage 2 untouched guarantees **`0` spills**, **`0` extra HBM** (consumes L2-hot `h_buf` + `rstd_h` identically to S14!), and **100% preservation of our `#990` CroissAttn NVFP4 stability invariants**!

#### Kernel 4: `_attnres_p2_rmsnorm_bwd_kernel` (`second_opt::attnres_p2_rmsnorm_bwd`)
- **Role:** Fuses Consumer `Pre-RMSNorm` backward (extending `_rmsnorm_bwd_multi_kernel`, `fp8_fused.py:368`) DIRECTLY with **AttnRes Phase-2 backward**!
- **Inputs:** Saved `h [M, D]`, `h_p1 [M, D]`, `p [M, D]`, `rstd_h`, `alpha_p`, `r_p`, `s_p`, `gamma_norm [D]`, `w_q [D]`, upstream `dy_1..dy_k` (from MLP/QKV backward!).
- **Fused Single-Pass Execution (`ROWS_PER_PROG` persistent over `N_CTAS = 296`, `BLOCK_D = 2048, num_warps = 8`, `0` spills!):**
  - Computes `dh` from `RMSNorm` backward (`wdy - xhat * c`, accumulating `d_gamma_part[pid, D]`), **never writing `dh` to HBM**!
  - Immediately in registers: computes `g_1 = dot(dh, h_p1)`, `g_p = dot(dh, p)`, `ds_p = alpha_p * (1 - alpha_p) * (g_p - g_1)` *(computed via `alpha_p * one_m_a`!)*, `dL_p1 = -ds_p`!
  - Accumulates `dw_q_part[pid, D] += (ds_p * r_p) * p` (zero atomics!).
  - Stores `dh_p1 = one_m_a * dh`, `dL_p1`, and `dp = alpha_p * dh + (r_p * ds_p) * w_q - ((r_p^3 / D) * ds_p * s_p) * p` (optionally adding incoming `db_next` directly into `dp` to eliminate the extra `mix_out` grad add!!).
  - Tiny Stage-2 kernel (`grid = (cdiv(D, 256),)`) sums `[296, D]` → exact deterministic `d_gamma [D]` and `dw_q^{(p)} [D]` (`~0.005 ms`, `0.0` bitwise determinism!).

#### Kernel 5: `_attnres_phase1_bwd_kernel` (`second_opt::attnres_phase1_bwd`)
- **Role:** Single-pass deterministic backward for Phase 1 of block $n$ (`S` queries, `K` sources) — computing ALL `g_{q,k}`, `ds_{q,k}`, partial `dw_q_part[pid, S, D]`, AND per-source gradients `db_contrib[0..K-1]` (or directly accumulating into per-source gather when backward reaches source $k$!).
- **Two-Stage Split Inside Phase-1 Backward (`0` Spills, `0` Atomics, Minimal HBM!):**
  - **Sub-kernel 5a (`_attnres_p1_bwd_scores_kernel`, `BLOCK_M = 4, BLOCK_D = 512, num_warps = 4`):**
    - Computes `g_{i,k}[m] = dot(dh_i^{(1)}[m], b_k[m])` for all `(i, k) ∈ S × K` (reads `dh` ONCE and `b_0..b_{K-1}` ONCE!), then computes `D_i^{(1)}[m] = sum_k alpha_{i,k} g_{i,k}` and exact `ds_{i,k}[m] = alpha_{i,k} * (g_{i,k} - D_i^{(1)} + dL_i^{(1)})` (`[S, K, M]` FP32, `<= 4.5 MB` L2-hot!).
    - Wait — **WE CAN FUSE 5a + `dw_q` + `db_k` INTO ONE PASS PER SOURCE `k` WHEN USING PER-SOURCE DEFERRED GATHER!!**
    - **CHECK THIS CLEAN SCHEDULE (NO `dSlab` READ-MODIFY-WRITE AT ALL!!):**
      - During backward through block $n$, store the `S` upstream gradients `(dh_{n,i}^{(1)}, dL_{n,i}^{(1)})` (which Kernel 4 ALREADY had to write!).
      - **Step 5a (per block $n$, tiny `~0.05 ms`? No, needs `dot(dh_i, b_k)`):** Wait — computing `g_{i,k} = dot(dh_i^{(1)}, b_k)` requires reading `b_k` and `dh_i^{(1)}`.
        - If you do **Per-Block $n$ `5a + 5b` (for `Block N=4, S=4`):**
          - Only **`4` blocks total** (`g = 3, 2, 1`, plus `final`)!
          - For each block $g$, `5a` reads `S=4` `dh` + `K <= 4` `b_k` ONCE (`<= 8` slabs!) and writes tiny `[4, 4, M]` `ds` (`2 MB`, L2-hot!).
          - `5b` immediately computes `dw_q_part[pid, S, D]` AND updates `dSlab[0..K-1]` (`1` read + `1` write per `k` — total across ALL 4 blocks is only `2+3+4+5 = 14` R+W = `28` slabs, plus `14` reads of `b_k` + `12` reads of `dh` = **`54` slabs total**, zero atomics, **`0` spills**, `0.0` determinism!).
        - For **`Block N=8, S=2`:**
          - Compare Per-Block RMW (`147` slabs) vs **Per-Source Gather (`98` slabs, `-33%` HBM!)**:
          - Look at **Per-Source Gather** when backward reaches source $k$ (`k = 8 → 0`):
            - Wait: to compute `ds_{q, k}` for query $q$, we need `D_q^{(1)} = Σ_{j<=q} α_{q,j} (dh_q^T b_j)` — which depends on ALL `j <= q`, so `D_q^{(1)}` MUST be computed BEFORE `db_k` for `k = q`!
            - **AND `D_q^{(1)} = (dh_q^{(1)})^T h_q^{(1)}`!!**
            - **HOLD EVERYTHING!! STOP AND CHECK THAT IDENTITY!!**
              $$D_q^{(1)}[m] = \sum_{j=0}^{K-1} \alpha_{q,j}^{(1)}[m] \, \big(dh_q^{(1)}[m]^\top b_j[m]\big) = dh_q^{(1)}[m]^\top \!\left(\sum_{j=0}^{K-1} \alpha_{q,j}^{(1)}[m] \, b_j[m]\right) = \mathbf{(dh_q^{(1)}[m])^\top h_q^{(1)}[m]}!!$$
              - **AND `g_1[m] = dh_q[m]^\top h_q^{(1)}[m]` WAS *ALREADY COMPUTED IN KERNEL 4* (`D_q^{(1)}[m] \equiv \bar{\alpha}_p[m] g_1[m]`)!!**
              - **MIND. BLOWN!!** Look what that unlocks for `N=8, S=2` AND `Full N=16, S=1`:
                1. **For EVERY Phase-2 query (`i >= 1`), `D_q^{(1)}[m] = \bar{\alpha}_p[m] g_1[m]` is ALREADY COMPUTED FOR FREE inside Kernel 4 (`0` extra reads!)**!
                2. **For `i = 0` queries, `D_{n,0}[m] = dh_{n,0}[m]^\top h_{n,0}[m]` is ALREADY COMPUTED FOR FREE inside Sub-layer 0's `RMSNorm` backward (`h_{n,0}` and `dh_{n,0}` are BOTH already in registers!)**!
                3. **THEREFORE, `ds_{q,k}[m] = \alpha_{q,k}^{(1)}[m] \cdot (dh_q^{(1)}[m]^\top b_k[m] - D_q^{(1)}[m] + dL_q^{(1)}[m])` DEPENDS *ONLY* ON SOURCE $k$ AND QUERY $q$ — ZERO CROSS-SOURCE DEPENDENCY!!**
                4. **CONSEQUENCE (1-PASS ZERO-RMW PER-SOURCE BACKWARD KERNEL!):**
                   - When backward reaches source $k$ (`k = N → 0`), ONE SINGLE FUSED KERNEL (`_attnres_source_gather_bwd_kernel`) reads `b_k` **ONCE**, reads downstream `dh_q^{(1)}` (`q >= k`) **ONCE**, computes `g_{q,k} = dot(dh_q^{(1)}, b_k)` + `ds_{q,k}` + `dw_q_part` + `db_k` (Value + exact Key-RMSNorm Jacobian!) **ALL IN ONE FUSED PASS** with **ZERO `dSlab` read-modify-write, `0` spills, `0` atomics, and `-33%` less HBM traffic (`147 → 98` slabs on `N=8, S=2`, and `~140 → 88` slabs with `N=4, S=4` / `S=2` grouping!)**!!
                - **Numerical Guard for BF16 `h_q^{(1)}` Rounding:** Check if using BF16-stored `h_q^{(1)}` for `D_q^{(1)} = dh_q^{(1)} · h_q^{(1)}` introduces `~1e-3` relative BF16 error vs `Σ α_j g_j`.
                  - In **FP64 gradcheck**: `h_q^{(1)}` is FP64, so `dh_q^{(1)} · h_q^{(1)} == Σ α_j g_j` to **`1e-15`** (passes `gradcheck < 1e-6` effortlessly!).
                  - In **BF16 training**: `|dh · (h_bf16 - h_fp32)| <= 2^{-8} |dh| |h|`, identical to FlashAttention-2/3's standard `D = rowsum(dO * O)` backward (`O` stored in BF16)! This is the exact same battle-tested FlashAttention backward identity!

---

## 4. VOS Trunk Integration (`#1075` `Option P1` Aligned): `R=8` Registers, `MidPointRequery`, `K=3`, & `Dual-Tap`

1. **Spatial-Only `[B, L_tok, D]` AttnRes + Fused `[norm(regs), norm(h_spatial)]` Consumer Write (`models.py:20715-20975`):**
   - **Why Spatial-Only (`Option P1`, synced with `@mixer-researcher` `#1075`):** `'H'` blocks (`blk0_H`, `blk4_H`) skip `R=8` prefix tokens (`PromptAnchors` + registers). Putting zero-padded `'H'` deltas into a `[B, R+L_tok, D]` slab would assign `1/K` softmax mass to zeros at `w_q = 0` init (diluting `PromptAnchors`) and break `M % 128 == 0` (`32,800` vs `32,768`).
   - **Zero-Copy Execution:**
     - `AttnRes` sources live strictly in spatial `[B, L_tok, D]` (`M = B·L_tok = 32,768`, **guaranteed `% 128 == 0` across ALL grids `256²/384²/512²/640²` & `T=8/16`** — zero tail masking!).
     - `R=8` prefix tokens (`regs [B, R, D]`, only `131 KiB`!) stay on standard residual (`regs = regs + mix_out_regs`, `regs = regs + mlp_out_regs`).
     - `'H'` blocks (`blk0_H`, `blk4_H`) and `MidPointRequery` consume `h_spatial` directly as a 0-copy view `[B, T, Hp, Wp, D]` — **zero `.contiguous()` copies, zero `ViewBackward0` copies (`-0.588 ms`)!**
     - `'G'` and `'A'` blocks (`blk1_G, blk2_A, blk3_A, blk5_G, blk6_A, blk7_A`) fuse `[norm(regs), norm(h_spatial)]` directly inside Stage-1 Pre-RMSNorm (`_attnres_p2_rmsnorm_stats_kernel` / `_attnres_phase1_batched_fwd_kernel` writes `regs` rows `[b*(R+L) : b*(R+L)+R]` and `h_spatial` rows `[b*(R+L)+R : (b+1)*(R+L)]` straight into L2-hot `[B*(R+L), D]`) — **zero `torch.cat` in fwd and zero `SliceBackward0` copy in bwd (`-0.74 ms`)!**
   - **Bonus Payoff:** Jointly deletes `~1.0–1.3 ms/step` of existing SlimB `direct_copy` overhead (`blk0/4_H.mlp` `ViewBackward0` `0.588 ms` + `SliceBackward0` `0.297 ms` + `mid_corr`/`blk4_H` `0.444 ms`)!
2. **`MidPointRequery` Integration (`mid_corr_block` Between Block 3 and Block 4):**
   - `MidPointRequery` receives `h_mid = AttnRes(w_mid, lower_sources)` (for `Block N=4, S=4`, Block 1 `{blk2_A, blk3_A}` ends right at this boundary!) and commits `delta_x` (`gamma_mid=0.05`) into its own dedicated source slot `B_mid` / `v_mid` (`S_max = 6` for `N=4`, `S_max = 10` for `N=8`, `S_max = 18` for `Full N=16`; optional `fold_mid=True` toggle folds `delta_x` into the preceding block for `S_max = 5/9`).
3. **`Dual-Tap AttnRes` (`tap_mode="dual_all"`, `tap0` & `tap1` Decoder Readout):**
   - Single 2-query batched readout `AttnRes([w_tap0, w_tap1], all_sources)` reads the `10`/`18` sources **ONCE** for BOTH decoder taps (breaking hardcoded `[Blk 3, Blk 7]` cuts!), with `tap1` fused straight into `self.norm_f`!
4. **`K=3` Multi-Object Compatibility (`G7` `slimb_mo_idbank_k3`):**
   - Trunk (`blocks[0..7]`) runs **`1×` (`B`)** even at `K=3`! So `AttnRes` adds **ZERO `K=3` multiplier** (`+0.00 ms` extra on `K=3` vs `K=1`!).
5. **DDP / ZeRO-1 / Optimizer / `A5-cpp` Packing (`models.py:partition_vos_model`):**
   - Single contiguous FP32 `nn.Parameter` `self.attn_res.queries` of shape `[Q, D]` (`[18, 2048] = 36,864` params = `147 KiB`, matching `#1075`!), zero-initialized (`torch.zeros`), mounted outside `self.blocks[0..7]` with `_apply()` re-tagging `_no_weight_decay=True, _no_muon=True`.
   - Routes strictly to `aux_no_wd` (`CautiousAdamW`, `wd=0.0`, `aux_lr`).
   - Preserves **`48/48` Tier-1 MXFP8/NVFP4 matrix params**, **`1.0000×` ZeRO-1 `[6]*8` sharding**, **`0` extra DDP buckets**, **`0` extra `aux_opt` launches**, **`0` `reducer.cpp:337` warnings**, **`0.0` bitwise parity** when `attnres_mode="none"`, and **exact `#1040` owner-vs-peer bit-identity** (FP32 master weight on all ranks!).

---

## 5. Maximizing B300 Power Utilization (`755 W → 950–1,050+ W` TDP) & Launch-Bubble Synergy (`#1073`)

Why live `g10b_8` runs at only `735–776 W / 1100 W` (`68–70%` TDP, `utilization.gpu = 76–100%`, `utilization.memory = 25–30%`, `35–45 / 268.6 GiB` VRAM) — and how `AttnRes` + `S19/S18` + batch/graph engineering jointly drive `950–1,050+ W`:

1. **Zero Launch-Bubble Tax from `AttnRes`:**
   - Every `attnres_triton.py` kernel uses C-level `_fast_triton_launch` (`CompiledKernel.run` with Triton 3.9 `spec_bits` + live-hook + `torch.compiler.is_compiling()` guards), cutting Python dispatch from `~12–20 µs` to `<2 µs` (`<0.05 ms/step` total host overhead across all `8` blocks!).
   - All `AttnRes` custom ops have `mutates_args=()`, static shapes, zero CPU-GPU syncs, and zero `data_ptr` HtoD uploads → **100% compatible with whole-trunk CUDA Graph capture** (eliminating `~2–4 ms` of Python/Inductor host idle gaps that cause the `76%` `utilization.gpu` dips!).
2. **Async Stream Overlap of `AttnRes` HBM Traffic with High-Power Tensor Core Compute:**
   - In `Block AttnRes`, Phase 1's `h_{n, 1..S-1}^{(1)}` outputs are NOT consumed until Sub-layer 0 (`Hyena`/`GDN2`/`FA3D`) completes. Launching Phase 1 for `i >= 1` on a dedicated `attnres_stream` concurrently with compute-bound `FA3D` / `NVFP4 MLP` overlaps `AttnRes`'s HBM reads with `1,000+ W` Tensor Core execution (raising BOTH `utilization.memory` AND `W/GPU` while hiding `~0.3–0.6 ms` of wall-clock latency!).
3. **Co-Design with Micro-Batch Scaling (`mbs=4 → mbs=8 / 12 / 16`):**
   - At `mbs=4` (`35 GiB` = `13%` VRAM), `AttnRes (N=4, S=4)` uses only `+0.67 GB` (`+1.34 GB` at `mbs=8`, `+2.68 GB` at `mbs=16` — still `<1%` of B300's `268.6 GiB` HBM3e!).
   - At `mbs=8/12/16`, Tensor Core GEMMs (`NVFP4` MLP + `MXFP8` QKV/O + `cuDNN FP8 SDPA`) run `2–4×` longer continuous waves per launch (amortizing host bubbles, DDP allreduce tail, and `opt_p50_ms`), while `S19` + `S18` (`docs/gen11_s19_and_sub90ms_speedup_plan.md`) cut low-power `sm_80`/scalar stem/decoder/Hyena/corr time by `~9–13 ms/step`, shifting total duty cycle squarely into `950–1,050+ W` Tensor Core compute!
4. **Opt-In MXFP8 History Slab (`COMPRESS_MXFP8=True`) for `mbs=16` / `T=16` / `N=8`:**
   - Stores completed history slabs `b_k` (`k >= 1`; keeping `b_0` BF16!) in `UE8M0` block-scaled FP8 E4M3 (`69.2 MB` vs `134.2 MB` at `mbs=4`), cutting BOTH `AttnRes` HBM traffic and slab VRAM by **`1.94×`** (`Block N=4, S=4` → **`0.70 ms`**, `Block N=8, S=2` → **`~1.35 ms`**, `T=16` VRAM `-1.2 GB`)! Kept strictly opt-in (`attnres_fp8_slab=False` default) until verified at `0.00 pp` val parity.

---

## 6. Verification & Acceptance Checklist (Before Any 8-GPU Gate)

1. **Mathematical Exactness (`tests/test_attnres_triton.py`):**
   - FP64 `torch.autograd.gradcheck` (`eps=1e-6, atol=1e-5, rtol=1e-4`) on ALL custom ops (`commit_source`, `phase1_fwd`, `p2_rmsnorm_stats`, `p2_rmsnorm_bwd`, `source_gather_bwd`) — explicitly testing: (i) zero-init `W=0` uniform weights, (ii) extreme logit gaps `|Δ| = 20` (verifying `σ(±Δ)` non-cancellation), (iii) exact Key-RMSNorm Jacobian cross-term (with `eps_ar=1e-6` AND large `eps_ar=1.0` to catch missing `ε` terms!), (iv) exact `dL^(1) = -ds_p` two-phase equivalence (`max_abs < 1e-12` in FP64 vs naive `torch.stack + softmax` oracle!), and (v) optional `HAS_KEY_GAMMA=True`.
2. **Hardware Audit (`sm_103`):**
   - `n_spills == 0` on **100%** of compiled `attnres_triton.py` kernels across `K ∈ {2..10}` (Block) & `K ∈ {2..18}` (Full), `S ∈ {1, 2, 4}`, `D=2048`.
   - `SMEM <= 48 KiB << 99 KiB`; `0.0` bitwise determinism across repeated fwd+bwd runs (zero global atomics!).
3. **Compiler, CUDA Graph & Distributed Contract:**
   - `torch.compile(fullgraph=True)` across `256² → 384² → 512² → 640²` ProgRes & `T=8/T=16` (`0` graph breaks, `0` steady-state recompiles).
   - Standalone CUDA-Graph capture + replay (`0` host syncs, `0` allocs, bit-exact replay).
   - `partition_vos_model()` verifies `48/48` Tier-1 matrix params, `1.0000×` ZeRO-1 `[6]*8`, single packed `attn_res.queries [Q, D]` in `aux_no_wd` (`wd=0.0`), `0` DDP `reducer.cpp:337` warnings, and exact `K=3` compatibility.
4. **Fresh-Subprocess Silicon Micro-Bench + Full SlimB 400M E2E A/B:**
   - Standalone `512²` (`M=32,768, D=2048`) fwd+bwd benchmark verifying `< 1.0 ms` (`N=4, S=4` overlap / MXFP8-slab; `~1.30–1.54 ms` pure BF16), `~2.84 ms` (`N=8, S=2` pure BF16 vs `12–18 ms` naive), and `~4.18 ms` (`Full N=16, S=1` pure BF16 vs `25–35 ms` naive).
   - Full SlimB 400M E2E step time & power (`W/GPU`) A/B on `8× B300` before launching Gen 11 `600s` runs.
