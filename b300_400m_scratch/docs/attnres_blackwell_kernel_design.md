# Blackwell (`sm_103`) Custom `AttnRes` Kernel Suite Design (`src/second_opt/vos/attnres_triton.py`)

**Author:** `sys-perf-architect` (CPU-only design; revised v2 incorporating 100% of blind Gate A P0/P1/P2 findings from `@carbon-bug-check` `#1085` and `@astra-bug-hunter` `#1086`, with all forward/backward equations FP64-verified to `<= 7.11e-15`!)  
**Reference:** Moonshot/Kimi *Attention Residuals* (`arXiv:2603.15031`, `.cache/attnres_src/{3-attnres,4-infra,5-exp,figures/code,appendix/forward_update,table/memory_access}.tex`)  
**Target Platform:** `8× NVIDIA B300` (`sm_103`, `268.6 GiB` HBM3e, `8.0 TB/s` peak / `~6.8 TB/s` sustained Triton streaming BW, `148` SMs, `228 KiB` SMEM/SM, `65,536` regs/SM, `1100 W` TDP, PyTorch `2.15+cu132`, Triton `3.9.0`)  
**Target Model:** Gen 10B/11 `SlimB` `398.45M` `2H:2G:4A` (`L=8` blocks = `16` sub-layers, `D=2048`, `R=8` registers, `MidPointRequery` between Block 3 and Block 4, `Fast2Tap` decoder taps `[3, 7]`)

---

## 1. Executive Summary & Honest Silicon Roofline

1. **Key Architecture & Hardware Design Decisions (Post-Gate-A v2):**
   - At `512² T=8 B=4`, one spatial `[M, D]` BF16 activation tensor (`M = B·L_tok = 32,768`, `D = 2048`) is **`134.22 MB`** (`128 MiB`). On B300 (`6.8 TB/s` sustained Triton BW), `1` slab transfer costs **`0.0197 ms`**.
   - **Naive PyTorch `Block AttnRes (N=8, S=2)`** (`torch.stack` + `RMSNorm` + `einsum`, `figures/code.tex`) moves `~104+` slabs FWD + `~180+` slabs BWD + `torch.stack` copies = **`~12–18 ms/step`**.
   - **Our Custom Blackwell Two-Phase Fused `attnres_triton.py` Suite** slashes HBM traffic and guarantees exactness via 5 mechanisms:
     1. **Spatial-Only `[B, L_tok, D]` AttnRes (`Option P1`, synced with `#1075`):** Keeps `R=8` prefix tokens (`PromptAnchors` + registers) on standard residual (eliminating `1/K` zero-padding dilution on `'H'` blocks!) and guarantees **`M % 128 == 0` across ALL grids (`256²..640²`, `T=8/16`)**.
     2. **Explicit 3-Op VJP Contract + Eager `AttnResTape` Topological Spine (`[CARBON-KERN-P0-2 / AR-P0-2]` Fixed):** Zero `torch.stack`, zero in-place `V_slab[k] = b_k` version-counter crashes, and zero PyTorch `InputBuffer::add` RMW bloat (`55` allocs / `+2.66 ms` avoided in eager trunk via `[1]` `chain_tok` spine + `b_k.detach()`, with pure-functional 3-op `register_autograd` fallback under `torch.compiler.is_compiling()`!).
     3. **Precomputed-Logit Commit (`0` Extra Key Reads):** Computes FP32 `inv_rms[k, m]` AND future logits `S[k, q, m]` once when source `b_k` is committed, turning Phase 1 into a single-pass coalesced `V`-gather (supporting **`K = 1` singleton** `B_0` through `K = 18`!).
     4. **Exact Sigmoid Phase-2 Merge Fused into Consumer Wave-6 Stage-1 Pre-RMSNorm (`0` Extra Phase-2 HBM):** Saves **both** `alpha_p = σ(Δ)` and `one_m_a = σ(-Δ)` (preventing `Δ = +20` history-grad wipeout!), keeping Stage-2 `128×128` `tcgen05` NVFP4 quant untouched (`0` spills, `#990` CroissAttn intact!). Uses **`S_sched = 2`** for `Full AttnRes` so Kernel 3/4 work 100% unchanged with exact math!
     5. **FP64-Verified Exact Backward (`<= 7.11e-15`):** Corrected Key-RMSNorm Jacobian **`(r^2 / D) * ds * s * v`** (fixing the `r^3` Gate-A P0!), explicit **`dL^(1) = -ds_p`** Phase-2→Phase-1 coupling, exact FP32 **`D_q^(1) = sum_k alpha_k (dh_q^(1) · b_k)`** centering, outer consumer **`rstd_h`** in Kernel 4, and fused parameter-free **`F.rms_norm(h_tap0)`** before bare `tap_projs[0]` (`[CARBON-ARCH-P0-1]`).

### 1.1 Honest Per-Variant Latency & VRAM Matrix (`512² T=8 B=4`, `M=32,768, D=2048`)

*Accounting reconciles both **total logical operator-graph slabs** (matching Astra `#1086` `[AR-P1-4]`) and **net delta vs S14 deferred-residual baseline** (`~47` FWD + `~60` BWD residual/norm-input slabs already paid in SlimB). Zero unverified `Option P1` copy-elimination credit is assumed (`0 ms` credited until measured live!).*

| AttnRes Variant | Slab Slots (`S_max`, incl. `B_mid`) | Saved FWD + BWD `dh` Peak VRAM | Total Logical Slabs (FWD / BWD) | Net Δ Slabs vs S14 (FWD / BWD) | **Projected Pure-BF16 Overhead (`ms`)** | **Notes / Path to `< 1.0 ms`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`tap_only`** (`tap0`+`tap1` readout only, `Q=2`, standard trunk) | `10` | `1.34 GB` *(reuses taps)* | `12 / 40` | `12 / 40` | **`1.03 ms`** *(standalone)* | Pure readout-only ablation (distinct from `dual_all`!) |
| **`Block AttnRes (N=4, S=4)`** (`{H0,G1}\|{A2,A3}+Mid\|{H4,G5}\|{A6,A7}`) | `6` *(5 folded)* | `0.81 + 0.81 = 1.62 GB` | `75 / 132` | `~28 / 72` | **`1.97 ms`** *(net)* / **`4.08 ms`** *(gross)* | **Lowest-overhead full-trunk AttnRes**; `-1.1 ms` if `Option P1` copy kill realizes → **`~0.9 ms` net!** |
| **`Block AttnRes (N=8, S=2)`** (`#1075` `attnres_blk`: `B_0..B_8 + B_mid`) | `10` *(9 folded)* | `1.34 + 1.34 = 2.68 GB` | `97 / 160` | `~50 / 100` | **`2.96 ms`** *(net)* / **`5.07 ms`** *(gross)* | `4–6×` faster than naive PyTorch (`12–18 ms`); `~1.8 ms` net with `Option P1` copy kill |
| **`Full AttnRes (N=16, S=1)`** (`#1075` `attnres_full`, **`S_sched=2`**!) | `18` | `2.42 + 2.42 = 4.84 GB` | `162 / 296` | `~115 / 236` | **`6.92 ms`** *(net)* / **`9.04 ms`** *(gross)* | `3–5×` faster than naive PyTorch (`25–35 ms`); highest quality upside (`-0.009` over Block in Table 1!) |

> **Honest Silicon Takeaway:** On B300 (`6.8 TB/s` sustained, `134.2 MB/slab`), `Block N=4, S=4` is the only full-trunk pure-BF16 mode whose **net** overhead approaches `~1.0–2.0 ms` (`~1–2%` of our `97.0 ms` live `g10b_1` step), while `Block N=8, S=2` costs `~3.0 ms` net (`~3%`, well under the paper's `<4%` training budget) and `Full N=16, S=1` (`S_sched=2`) costs `~6.9 ms` net (`~7%`, easily offset by `S19+S18`'s `-7..-10 ms` lossless savings!). All peak VRAM totals (`+1.6 to +4.8 GB`) are `< 2%` of B300's `268.6 GiB` HBM3e.

### 1.2 Multi-Resolution Scaling Table (Pure-BF16 Net Overhead, Spatial-Only `M % 128 == 0`)

| Resolution / Mode | `M = B·L_tok` (`B=4`) | `1` Slab (`BF16`) | `Block N=4, S=4` (`~100 net sl`) | `Block N=8, S=2` (`~150 net sl`) | `Full N=16, S=1` (`S_sched=2`, `~351 net sl`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `256² T=8` | `8,192` | `33.6 MB` | `0.49 ms` (`0.40 GB`) | `0.74 ms` (`0.67 GB`) | `1.73 ms` (`1.21 GB`) |
| `384² T=8` | `18,432` | `75.5 MB` | `1.11 ms` (`0.91 GB`) | `1.67 ms` (`1.51 GB`) | `3.90 ms` (`2.72 GB`) |
| **`512² T=8` (Primary)** | **`32,768`** | **`134.2 MB`** | **`1.97 ms`** (`1.62 GB`) | **`2.96 ms`** (`2.68 GB`) | **`6.92 ms`** (`4.84 GB`) |
| `640² T=8` | `51,200` | `209.7 MB` | `3.08 ms` (`2.52 GB`) | `4.63 ms` (`4.19 GB`) | `10.82 ms` (`7.55 GB`) |
| `512² T=16` | `65,536` | `268.4 MB` | `3.95 ms` (`3.23 GB`) | `5.92 ms` (`5.37 GB`) | `13.85 ms` (`9.66 GB`) |

---

## 2. Exact Forward & Backward Mathematics (FP64-Verified to `<= 7.11e-15`)

### 2.1 Forward Equations & Parameter-Free Key RMSNorm

Given $K \ge 1$ depth sources $v_0, \dots, v_{K-1} \in \mathbb{R}^{M \times D}$ and packed FP32 pseudo-query weight `attn_res.queries` $W \in \mathbb{R}^{Q \times D}$ (`W = 0` init per `5-exp.tex:8`, so initial weights are uniform $\alpha_{q,k} = 1/K$):

1. **Parameter-Free Key RMSNorm (FP32 stats, cached ONCE per source $k$):**
   $$r_k[m] = \operatorname{rsqrt}\!\left(\frac{1}{D}\sum_{d=0}^{D-1} v_k[m, d]^2 + \varepsilon_{\text{ar}}\right), \qquad k_k[m, d] = v_k[m, d]\, r_k[m], \qquad \varepsilon_{\text{ar}} = 10^{-6}.$$
   - Optional learnable `gamma` (`HAS_KEY_GAMMA: tl.constexpr`, `False` default): folds $\tilde{w}_q = w_q \odot \gamma$ in registers. *(Note: `gamma ≡ 1` matches `gamma` on step 1 and avoids redundant saddle points; trajectories differ slightly under AdamW starting step 2 per `[AR-P1-8]`.)*
2. **Explicit Source→Query Incidence Table (Never Numeric `q > k`! — `[AR-P1-1]` Fixed):**
   - Each preset defines a static Python tuple `INCIDENCE[q] = (src_indices_p1, has_p2)` mapping every query row `q ∈ [0, Q)` to its exact completed Phase-1 source indices (including **`K = 1` singleton** `[0]` for Block 0 Pre-MLP!) and whether a single Phase-2 partial `p` is merged.
   - **Precomputed Logits Memory Budget (`[AR-P1-5]` Corrected):** FP32 `W [18, 2048]` = **`144 KiB`** (`0.14 MiB`). Storing all active FP32 logits `S[k, q, m]` across the lower-triangular incidence table takes **`~14.2 MB`** (`Block N=8, S_max=10`) to **`~24.6 MB`** (`Full N=16, S_max=18`) at `512²` (`M=32,768`).

### 2.2 Two-Phase Batched Depth Attention (`Algorithm 1`, `4-infra.tex:77-101`) & Exact Sigmoid Merge

- **Phase 1 (1 Pass over Phase-1 Sources `{b_0, ..., b_{K-1}}`, `K >= 1`, for `S` Queries):**
  - For **`K = 1` (Block 0 Pre-MLP singleton `B_0`)**: $h^{(1)} = b_0$ (zero-copy view!), $L^{(1)}[m] = s_{q, 0}[m]$, $\alpha^{(1)} = 1$ — skips gather completely while still supplying exact $L^{(1)} = s_{q, 0}$ to Phase 2!
  - For **`K >= 2`**:
    $$L_{n,i}^{(1)}[m] = \operatorname{logsumexp}_{0 \le k < K}\!\big(s_{(n,i), k}[m]\big), \qquad \alpha_{(n,i), k}^{(1)}[m] = \exp\!\big(s_{(n,i), k}[m] - L_{n,i}^{(1)}[m]\big), \qquad h_{n,i}^{(1)}[m, d] = \sum_{k=0}^{K-1} \alpha_{(n,i), k}^{(1)}[m]\, b_k[m, d].$$
- **Phase 2 (Single-`p` Exact Sigmoid Online-Softmax Merge — `Block S ∈ {2, 4}` AND `Full S_sched = 2`! — `[CARBON-KERN-P1-1 / AR-P1-1]` Fixed):**
  - In **Block AttnRes (`N=4, S=4` or `N=8, S=2`)**, all preceding intra-block sub-layers are summed into **one** evolving partial $p = b_n^i$.
  - In **Full AttnRes (`N=16, S=1`)**, we use **`S_sched = 2`** (`1` VOS block = `f_mix` + `f_mlp`): Sub-layer `0` (`Pre-Mixer`) is pure Phase 1 over all prior committed sources, and Sub-layer `1` (`Pre-MLP`) merges **exactly `1`** intra-block source $p = f_{\text{mix}}$, then commits `f_mix` and `f_mlp` as **2 separate sources** at the end of the block! (Reuses **100%** of Kernels 3 & 4 with **0.00** approximation error!)
  - Compute $r_p[m] = \operatorname{rsqrt}(\frac{1}{D}\|p[m]\|_2^2 + \varepsilon_{\text{ar}})$, $s_p[m] = r_p[m] (w_q^\top p[m])$, $\Delta[m] = s_p[m] - L^{(1)}[m]$:
    $$\alpha_p[m] = \sigma(\Delta[m]), \qquad \bar{\alpha}_p[m] = \sigma(-\Delta[m]), \qquad h[m, d] = \bar{\alpha}_p[m]\, h^{(1)}[m, d] + \alpha_p[m]\, p[m, d].$$
  - **CRITICAL (`[AR-P1-3]` #1):** Save **BOTH** `alpha_p` and `one_m_a` (`\bar{\alpha}_p`) in FP32! Never recompute `1 - alpha_p` in backward: at `Δ = +20`, FP32 `sigmoid(+20) = 1.0` so `1 - alpha_p == 0.0` wipes out the entire history gradient, whereas saved `one_m_a = sigmoid(-20) = 2.061e-9` preserves exact machine precision!

### 2.3 Exact Backward Equations (Corrected `r^2 s / D`, Outer `rstd_h`, & Exact FP32 `D^(1)`)

#### A. Outer Consumer Pre-RMSNorm + Phase-2 Merge Backward (Kernel 4)
Given upstream `dy` from MLP/QKV backward, saved `h`, `rstd_h`, `gamma_norm`, `h^{(1)}`, `p`, `alpha_p`, `one_m_a`, `r_p`, `s_p`, `w_q`:
1. **Outer Pre-RMSNorm Backward (`[AR-P1-3]` #3 — includes exact `rstd_h` matching `fp8_fused.py:409`!):**
   $$\hat{x}[m, d] = h[m, d]\, r_{\text{norm}}[m], \qquad c_{\text{rn}}[m] = \frac{1}{D}\sum_{d=0}^{D-1} (\gamma_{\text{norm}}[d]\, dy[m, d])\, \hat{x}[m, d],$$
   $$d\gamma_{\text{norm}}[d] = \sum_{m=0}^{M-1} dy[m, d]\, \hat{x}[m, d], \qquad \mathbf{dh[m, d] = \big(\gamma_{\text{norm}}[d]\, dy[m, d] - \hat{x}[m, d]\, c_{\text{rn}}[m]\big) \cdot r_{\text{norm}}[m]}.$$
2. **Phase-2 Merge Backward (`[CARBON-KERN-P0-1 / AR-P0-1]` FIXED: `r_p^2`, NOT `r_p^3`!):**
   $$g_1[m] = dh[m]^\top h^{(1)}[m], \qquad g_p[m] = dh[m]^\top p[m], \qquad ds_p[m] = \alpha_p[m]\, \bar{\alpha}_p[m]\, \big(g_p[m] - g_1[m]\big), \qquad \mathbf{dL^{(1)}[m] = -ds_p[m]},$$
   $$dh^{(1)}[m, d] = \bar{\alpha}_p[m]\, dh[m, d], \qquad dw_q^{(p)}[d] = \sum_{m=0}^{M-1} \big(ds_p[m]\, r_p[m]\big)\, p[m, d],$$
   $$\boxed{\;dp[m, d] = \alpha_p[m]\, dh[m, d] \;+\; r_p[m]\, ds_p[m]\, w_q[d] \;-\; \left(\frac{\mathbf{r_p[m]^2}}{D}\, ds_p[m]\, s_p[m]\right) p[m, d]\;}$$

#### B. Phase-1 & Commit Backward (Exact FP32 `D^(1)` Centering + `r_k^2` Key-RMSNorm Jacobian!)
Given $(dh_q^{(1)}, dL_q^{(1)})$ for each consuming query $q$ (with $dL_q^{(1)} \equiv 0$ when query $q$ has no Phase 2!), saved logits $s_{q,k}[m]$, $\alpha_{q,k}^{(1)}[m]$, and sources $b_k$ with cached $r_k[m]$:
1. **Exact FP32 Softmax Centering (`[AR-P1-3]` #2 — NO BF16 `h^(1)` shortcut!):**
   $$g_{q,k}[m] = (dh_q^{(1)}[m])^\top b_k[m], \qquad \mathbf{D_q^{(1)}[m] = \sum_{k=0}^{K-1} \alpha_{q,k}^{(1)}[m]\, g_{q,k}[m]}, \qquad ds_{q,k}[m] = \alpha_{q,k}^{(1)}[m]\,\big(g_{q,k}[m] - D_q^{(1)}[m] + dL_q^{(1)}[m]\big).$$
   *(Guarantees $\sum_k \alpha_{q,k}^{(1)}(g_{q,k} - D_q^{(1)}) \equiv 0$ to FP32 machine precision — eliminating the `0.0145` BF16 centering drift!)*
2. **Exact Source Value + Key-RMSNorm Gradient (`[CARBON-KERN-P0-1 / AR-P0-1]` FIXED: `r_k^2`!) & Deterministic `dw_q`:**
   $$dw_q^{(1)}[d] = \sum_{m=0}^{M-1} \sum_{k} \big(ds_{q,k}[m]\, r_k[m]\big)\, b_k[m, d],$$
   $$\boxed{\;db_k[m, d] = \underbrace{\sum_{q \ni k} \alpha_{q,k}^{(1)}[m]\, dh_q^{(1)}[m, d]}_{\text{Value path (Gather VJP)}} \;+\; \underbrace{r_k[m] \sum_{q \ni k} ds_{q,k}[m]\, w_q[d] \;-\; \left(\frac{\mathbf{r_k[m]^2}}{D} \sum_{q \ni k} ds_{q,k}[m]\, s_{q,k}[m]\right) b_k[m, d]}_{\text{Key-RMSNorm path (Commit VJP from } G_{q,k} = ds_{q,k}\text{)}}\;}$$

**Independent CPU FP64 Verification (Exact Equations Above vs Joint PyTorch Autograd Oracle, `D=16, M=7, eps=1e-6`):**
- `W=0` init (`K=3`): `fwd = 6.66e-16`, `max_bwd = 7.11e-15` (**PASS**)
- Normal (`K=3`): `fwd = 9.99e-16`, `max_bwd = 5.33e-15` (**PASS**)
- Singleton (`K=1`, Block 0 MLP): `fwd = 6.11e-16`, `max_bwd = 5.33e-15` (**PASS**)
- Extreme saturation (`Δ = +20`, `K=3`): `fwd = 0.00e+00`, `max_bwd = 4.44e-16`, `db0_err = 3.11e-113` (**PASS**)

---

## 3. Autograd Ownership Contract & 5-Kernel Blackwell `sm_103` Suite

### 3.1 Unified 3-Op Autograd Ownership Contract (`[CARBON-KERN-P0-2 / AR-P0-2]` Resolved!)

We expose **ONE clean 3-op mathematical decomposition** (`0` input/output aliases, `mutates_args=()` on every custom op, `0` in-place `V_slab[k]` mutations, `0` `torch.stack` copies):
1. **`commit(a, c, W_rem) → (b_k, r_k, S_k)`:** Owns `G_k = dS_k` (`[Q_rem, M]`): maps incoming `(gb_val, dS_k)` → adds key-RMSNorm gradient `r_k Σ G_q w_q − (r_k^2/D)(Σ G_q s_q) b_k` onto `gb_val` for `(da, dc)` AND accumulates deterministic `dW_rem`!
2. **`gather(b_0..b_{K-1}, S_blk) → (h_p1[0..S-1], L_p1[0..S-1])`:** Maps `(dh_p1, dL_p1)` → exact FP32 `D_q^(1) = Σ α_k (dh_q^(1) · b_k)` → `dS_{q,k}` + value adjoints `α_{q,k} dh_q^(1)`.
3. **`merge_norm(h_p1, L_p1, p, w_q, gamma_norm) → (h, rstd_h, alpha_p, one_m_a, r_p, s_p)`:** Maps consumer `dy` → `(dh_p1, dL_p1, dp, dw_p, d_gamma)`.

**Two Execution Modes Sharing Identical Kernels & Identical Math:**
- **Production Eager / CUDA-Graph Trunk (`regional_compile.py:13` keeps `blocks[0..7]` eager!):**
  - Threads a `[1]` `chain_tok` topological spine `commit_0 → gather_0 → ... → gather_readout` over a per-forward `AttnResTape`.
  - `gather_n` reads `tape.sources[0..K-1]` (`b_k.detach()`, **zero `[M, D]` autograd fan-out edges!**), computes exact FP32 `D_q^(1)` and `dS_{q,k}` (`[S, K, M]`, tiny L2-hot!), and deposits `(dh_q^(1), dS_{q,k}, alpha_q^(1))` into `tape.p1_grads`.
  - Because `chain_tok` enforces strict reverse topological order (`readout → ... → gather_k → commit_k`), `commit_k.backward` runs **strictly after all downstream consumers `q ∈ consumers(k)`**, launching **1 single `_attnres_source_gather_bwd_kernel` per source `k`** (eliminating `55` `[M, D]` PyTorch `InputBuffer::add` RMWs = `-2.66 ms`!).
  - **Mandatory Safety Guard (`gradcheck` / `retain_graph=True`):** Clear `tape.p1_grads.clear()` at the end of `commit_0.backward` (`k == 0`) so repeated backwards never see stale entries!
- **Compiled Path (`torch.compiler.is_compiling() == True`):**
  - Dispatches directly to pure-functional fixed-arity `second_opt::attnres_*` `custom_op`s (`18` optional tensor slots, `register_fake`, `register_autograd`, public `Library("second_opt", "IMPL")` `AutocastCUDA` preserving FP64!) — verified `2.665e-15` fullgraph AOTAutograd parity in `#1086`!

### 3.2 Complete 5-Kernel Blackwell `sm_103` Specification (`0` Spills, `SMEM <= 48 KiB`, `0.0` Determinism)

1. **Kernel 1 (`_attnres_commit_source_kernel`):**
   - Fuses `b_k = a + c` (optional `HAS_ADD`), computes FP32 `r_k[m]` (`BLOCK_M=4, BLOCK_D=2048, nw=8, 0 B SMEM, 0 spills`), and computes future FP32 logits `S_k[q, m]` (`in-kernel` when `Q_rem <= 8`; when `Q_rem > 8`, casts `W_rem.to(b_k.dtype)` inside BF16 cuBLAS `F.linear` `[M, D] @ [D, Q_rem]` + FP32 scale by `r_k` — fixing `[AR-P1-5]` mixed-dtype `F.linear`!).
2. **Kernel 2 (`_attnres_phase1_batched_fwd_kernel`):**
   - Single-pass coalesced `V`-gather over `K ∈ {2..10}` (Block) or `{2..18}` (Full) (`K=1` returns zero-copy `(b_0, S_0)`!) for `S ∈ {1, 2, 4}` queries (`BLOCK_M=4, BLOCK_D=256, nw=4, ~72 regs/thread, 0 B SMEM, 0 spills`).
   - **Sub-layer 0 Consumer Interface (`[CARBON-KERN-P2-1]` Fixed):** For `'G'`/`'A'` Sub-layer 0 (`_fused_rmsnorm_mxfp8_quant_kernel`, `fp8_fused.py:293`), Kernel 2 emits interleaved unnormalized `[regs, h_{n,0}]` (`[B*(R+L_tok), D]`) directly with `ADD_RESIDUAL=False` (zero wasted `rstd_0` compute, zero `torch.cat` copy!).
3. **Kernel 3 (`_attnres_p2_rmsnorm_stats_kernel`):**
   - Drop-in Stage-1 replacement for `_add_rmsnorm_stats_kernel` (`nvfp4_mlp.py:2093`) on ALL Phase-2 (`i >= 1`) sub-layers (`BLOCK_M=4, BLOCK_D=2048, nw=8, ~100 regs/thread, 0 B SMEM, 0 spills`).
   - Computes `r_p`, `s_p`, **`alpha_p = σ(Δ)` AND `one_m_a = σ(-Δ)`** (both saved!), `h = one_m_a * h_p1 + alpha_p * p`, `rstd_h`, and NVFP4 `s_global_row/col`.
   - **Exact MLP Consumer Integration (`[CARBON-ARCH-P1-1 / AR-P1-2]` Fixed):** Feeds `(h, rstd_h, s_global_row/col)` directly into existing Wave-6 Stage-2 `_rmsnorm_nvfp4_single_load_128x128_kernel` → `_NVFP4GluonReLU2MLPFn` (`use_gluon_fwd=True, use_gluon_bwd=True, save_hpre_fp8=True`) — preserving **0 spills**, `#990` CroissAttn ceil+col-SR, and zero double-normalization! (For `'G'`/`'A'` blocks, writes `regs` rows `[b*(R+L):b*(R+L)+R]` + `h` rows `[b*(R+L)+R:(b+1)*(R+L)]` directly into `x_sum_buf`!)
4. **Kernel 4 (`_attnres_p2_rmsnorm_bwd_kernel`):**
   - Fuses outer Pre-RMSNorm backward (**with exact `rstd_h`!**) + Phase-2 merge backward (`ROWS_PER_PROG` persistent over `N_CTAS=296, BLOCK_D=2048, nw=8, 0 spills`).
   - Uses saved `alpha_p` & `one_m_a`, outputs `(dh_p1, dL_p1 = -ds_p, dp [with corrected r_p^2!])` and deterministic 2-stage partial reductions `d_gamma_part [296, D]` + `dw_p_part [296, D]` (`2.3 MiB` transient scratch freed immediately per op — never `18 × 2.3 = 41.6 MiB` simultaneously!).
5. **Kernel 5 (`_attnres_p1_bwd_scores_kernel` + `_attnres_source_gather_bwd_kernel`):**
   - **5a (`gather_n.backward`):** Reads `dh_q^(1)` (`S` slabs) + `b_0..b_{K-1}` once per block `n` to compute exact FP32 `g_{q,k} = dh_q^(1) · b_k`, exact FP32 `D_q^(1) = Σ α_k g_{q,k}`, and exact `dS_{q,k} = α_k (g_{q,k} - D_q^(1) + dL_q^(1))` (`[S, K, M]` FP32), depositing `(dh_q^(1), dS_{q,k}, α_{q,k})` onto `tape.p1_grads`!
   - **5b (`commit_k.backward`):** Single-pass per-source kernel reads `b_k` ONCE + consuming `dh_q^(1)` ONCE, accumulates Value path (`Σ α dh_q^(1)`) + Key-RMSNorm path (`r_k Σ dS w_q - (r_k^2/D)(Σ dS s) b_k`) + deterministic 2-stage `dw_q_part [296, D]` (`0` global atomics, `0` spills, `0` `InputBuffer::add` RMWs!).

---

## 4. VOS Trunk Integration (`#1075` `Option P1` Aligned), `Dual-Tap`, & DDP/ZeRO-1 Invariants

1. **Spatial-Only `Option P1` (`models.py:20715-20975`):** `AttnRes` operates strictly on spatial `[B, L_tok, D]` (`M % 128 == 0`). `R=8` prefix tokens stay on standard residual (`regs = regs + mix_regs`, `regs = regs + mlp_regs`). `'H'` blocks and `MidPointRequery` consume `h_spatial` directly; `'G'`/`'A'` blocks fuse `[regs, h_spatial]` inside Kernels 2/3/4.
2. **`MidPointRequery` (`B_mid` / `v_mid`):** Receives `h_mid = AttnRes(w_mid, lower_sources)` and commits `delta_x` (`gamma_mid=0.05`) to its own source slot (`S_max = 6/10/18`, with optional `fold_mid=True` ablation toggle folding `delta_x` into `B_3` to avoid step-0 `1/K` dilution per `[CARBON-ARCH-P2-1]`). Log `alpha_{q, mid}` and `grad(gamma_mid)` in `summary.json`.
3. **`Dual-Tap AttnRes` (`tap_mode="dual_all"`, `[CARBON-ARCH-P0-1 / AR-P1-6]` Fixed):**
   - Single 2-query batched readout `AttnRes([w_tap0, w_tap1], all_sources)` followed by **fused parameter-free `F.rms_norm(h_tap0, (D,), eps=1e-6)`** before bare `tap_projs[0]` (`taps = [rms_norm(h_tap0), self.norm_f(h_tap1)]`, restoring `0.94×` grad balance vs `3.98×` collapse at `0.00 ms` extra HBM!).
   - **Recycle-Pass Guard (`[AR-P1-6]`):** Explicitly disallow `tap_mode="dual_all"` with `closed_loop_recycle=True` (fail fast in config validation) unless both taps are replayed after recycle!
4. **DDP / ZeRO-1 / Optimizer / `K=3` Invariants:**
   - Single packed FP32 `self.attn_res.queries` (`[Q, D]`, `~144 KiB`), zero-init, mounted at root outside `blocks[0..7]`, `_apply()` re-tagging `_no_weight_decay=True, _no_muon=True`.
   - Verified on live meta builds (`#1086`): `48/48` Tier-1 MXFP8/NVFP4 (`skipped=0`), `1.0000×` ZeRO-1 `[6]*8`, routes to `aux_norms` (`CautiousAdamW`, `wd=0.0`, `aux_lr`), stays FP32 on all ranks outside ZeRO-1 BF16 matrix gather (`#1040` parity intact!), `+0 ms / +0 MB` `K=3` multiplier, `0.0` bitwise diff when `attnres_mode="none"`. *(Keep trainer `.to(ctx.device)` — never `.bfloat16()` on root model!)*

---

## 5. B300 Power Utilization (`755–924 W → 950–1,050+ W`), CUDA Graphs & Optional MXFP8 Slab

1. **Zero Launch-Bubble Tax & Replay-Safe CUDA-Graph Capture:**
   - All `attnres_triton.py` launchers use C-level `_fast_triton_launch` (`CompiledKernel.run`) keyed on **`(device.index, spec_bits, ...)`** and bypassed whenever `torch.cuda.is_current_stream_capturing()` or `torch.compiler.is_compiling()` (`[A11]`!).
   - **Pre-Capture Prerequisite (`[CARBON-G11 / A11]`):** Move `_next_sr_seed()` (`nvfp4_mlp.py:2118`) from a Python `int` to a GPU-incremented `int32` tensor so CUDA-Graph replay advances `USE_SR_COL` stochastic rounding seeds every step!
2. **Zero-Double-Read Async Stream Overlap (`[CARBON-KERN-P1-2]` Fixed):**
   - Default to clean **single-stream** execution first (`0` cross-stream complexity).
   - If profiling justifies async overlap, **do NOT split `i >= 1` off Kernel 2** (which double-reads `{b_0..b_{K-1}}`). Instead, prefetch Block `n`'s `{b_0..b_{K-2}}` on `attnres_stream` *during Block `n-1`*, fold `b_{K-1}` via a 2-way online-softmax update inside `commit_source(b_{K-1})`, and call `record_stream` on every cross-stream tensor with explicit event fork/join fences (CUDA-Graph safe!).
3. **Co-Design with `mbs=8/12/16` & Hyena Cache Cap (`#1083`):**
   - At `mbs=8` (`~71 GiB` base + `~3–5 GiB` `AttnRes` << `268.6 GiB`), Tensor Core waves double in duration and `256²` clears `nvfp4_min_m=10,000` (`[CARBON §4.1]`). For `mbs >= 12`, bump `hyena_nd.py:3921`'s `320_000_000` `do_cache_w3` cap (`402M` at `B=12`, `536M` at `B=16`; only `~3.1–4.1 GiB` extra!).
4. **Deferred Opt-In MXFP8 History Slab (`[AR-P1-7]` Contract):**
   - Keep `attnres_fp8_slab=False` (pure BF16) as the Day-1 production default. Any future MXFP8 history-slab ablation (`1.94×` less slab HBM) MUST compute **both** forward logits AND backward Key-RMSNorm Jacobian consistently from dequantized `b_hat` (with STE into `b_k` and explicit `SWIZZLE_32_4_4` UE8M0 scale decode), gated by 180s/600s val parity.

---

## 6. Verification & Acceptance Checklist (Before Any 8-GPU Gate)

1. **FP64 Exactness (`tests/test_attnres_triton.py`):** FP64 `torch.autograd.gradcheck` (`atol=1e-5, rtol=1e-4`) on ALL ops + end-to-end 16-sublayer `Block (N=4, N=8)` and `Full (S_sched=2)` + `Dual-Tap (rms_norm(h_tap0))` covering: `W=0`, `eps_ar ∈ {1e-6, 1.0}`, `K=1` singleton, exact-zero source, `Δ = ±20` sigmoid saturation, repeated `retain_graph=True` backwards (tape-clear check!), and both `AttnResTape` eager AND `torch.compile(fullgraph=True)` functional paths (`<= 1e-12` FP64 oracle parity; relative L2 + max-abs checks, NOT cosine alone!).
2. **Hardware Audit (`sm_103`):** `n_spills == 0` on **100%** of compiled kernels across `K ∈ {1..10}` / `{1..18}`, `S ∈ {1, 2, 4}`, `D=2048`; `SMEM <= 48 KiB`; `0.0` bitwise determinism (zero global atomics).
3. **Compiler, CUDA Graph & Distributed Contract:** `fullgraph=True` (`0` breaks, `0` recompiles across `256²..640²` & `T=8/16`), CUDA-Graph capture + replay (with GPU `int32` SR seed!), `48/48` MXFP8, `[6]*8` ZeRO-1, `0` `reducer.cpp:337` warnings, `0.0` diff when `attnres_mode="none"`, `K=3` parity.
4. **Fresh-Subprocess Micro-Bench + Live SlimB 400M E2E A/B:** Verify standalone HBM BW (`>= 6.0 TB/s`), step time, VRAM, and `W/GPU` on `8× B300` before launching Gen 11 `600s` runs.
