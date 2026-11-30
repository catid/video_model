# Attention Residuals (`AttnRes`, arXiv:2603.15031) for 400M Video Object Segmentation (`CorrGDN2V3`)

> **Status:** Architecture & Integration Specification (CPU-only design, prepared during Gen 10B strict code freeze; zero edits to `src/`, `scripts/`, or `tests/`).
> **Companion Kernel Spec:** [`docs/attnres_blackwell_kernel_design.md`](file:///home/catid/second/docs/attnres_blackwell_kernel_design.md) (`@sys-perf-architect`, `src/second_opt/vos/attnres_triton.py`).
> **Source Paper:** Moonshot / Kimi Team, *Attention Residuals* (`arXiv:2603.15031`, extracted verbatim at `.cache/attnres_src/`).
> **Target Codebase Anchor:** `CorrGDN2V3` (`SlimB` `2H:2G:4A`, `D=2048`, `L_b=8`, `Fast2Tap-v2` + Gen 10B leaders `S8-Win2-Ring` [`62.91%` Pri MS-640] & `IC2` [`58.58%` Pri EMA / `80.55%` Cust MS-640]).

---

## 1. Executive Summary & Why AttnRes Fits 400M B300 VOS

Standard Pre-RMSNorm residuals $\mathbf{h}_l = \mathbf{h}_{l-1} + f_{l-1}(\mathbf{h}_{l-1})$ compress all prior depth representations with uniform unit weights ($\mathbf{M}_{i \to l} \equiv 1$), causing two documented pathologies (`arXiv:2603.15031` §3, §5.2):
1. **PreNorm dilution:** hidden-state magnitude grows monotonically with depth, forcing later layers to produce increasingly large deltas from normalized inputs just to remain influential, while washing out early high-resolution / prompt features.
2. **Heterogeneous-mixer collapse (VOS-specific):** our `2H:2G:4A` trunk interleaves **3 fundamentally different sequence mixers** (`HyenaND3D` local 3D conv, `GDN2` causal frame-recurrent delta memory, `FlashAttention3D` global all-pairs attention) plus **`MidPointRequery`** (`AnchorCV2` + `MFBank` + `MotionGate`) and **`ReLU²` MLPs**. Standard additive residuals permanently blur all four feature modalities into one stream and force our `Fast2Tap` decoder to read only two hardcoded depth cuts (`Block 3` and `Block 7`).

**Attention Residuals (`AttnRes`)** replace additive depth accumulation with learned, content-dependent softmax attention over earlier depth representations using a single zero-initialized pseudo-query vector $\mathbf{w}_l \in \mathbb{R}^D$ per sub-layer:
- In `arXiv:2603.15031` Table 1 & §5.1–§5.3 (on hybrid KDA:MLA `3:1` MoE models trained with Muon + WSD), AttnRes gives a **$1.25\times$ compute advantage**, outperforms `mHC(-lite)` at $6\times$ lower residual I/O ($5.5d$ vs $34d$), and yields large downstream gains on compositional tasks (e.g., GPQA-Diamond `+7.5`, Minerva Math `+3.6`, HumanEval `+3.1`).
- **Crucial B300 VOS Insight — Why `Full AttnRes` (`S=1`) is uniquely practical here:**
  - At `~436M` active params (`arXiv:2603.15031` Table 1), **`Full AttnRes` beats `Block AttnRes` by an additional `-0.009` val loss** (`1.737` vs `1.746`, vs `1.766` baseline — **`+45%` more gain** than Block AttnRes).
  - The paper defaulted to `Block AttnRes` (`N≈8`) on 48B (`L=54`) *solely* to reduce cross-stage Pipeline Parallelism (`PP`) activation communication (`3-attnres.tex` §3.1: *"the dominant cost is not local memory bandwidth but cross-stage communication under pipeline parallelism"*).
  - Our 400M `SlimB` trunk runs with **`PP = 1`** (pure DDP + ZeRO-1 across `8× 268.6 GiB` B300 GPUs) and only **`L_b = 8` (`L = 16` trunk sub-layers)**. The entire **`Full AttnRes`** source slab (`S_max = 18` sources including `v_0` and `v_mid`) occupies just **`2.42 GB` BF16** at `512² T=8` (`0.88%` of B300 HBM3e; `4.83 GB` = `1.76%` at `512² T=16`) — and separates every `HyenaND3D`, `GDN2`, `FlashAttention3D`, `MidPointRequery`, and `ReLU² MLP` delta cleanly!

### Design Commitments (All Hard `walnut` Invariants Preserved)
| Invariant | Status under AttnRes |
|---|---|
| `48/48` Tier-1 MXFP8 linear coverage | **Exact `48/48` (`skipped=0`)** — `AttnResRouter` has zero `nn.Linear` layers, mounted strictly outside `self.blocks[0..7]` |
| `1.0000×` ZeRO-1 `[6]*8` uniform sharding | **Exact `[6]*8`** — `matrix_params` untouched |
| Parameter overhead | **Single packed `[Q, D] = [18, 2048]` FP32 parameter (`36,864` params = `+0.009%`, `147 KB`)** |
| Optimizer routing | `Cautious-AdamW` `aux_norms` (`wd = 0.0`, `lr = aux_lr`), `_no_muon=True, _no_weight_decay=True` preserved across `_apply()` |
| DDP / A5-cpp / EMA / SWA / Fork | **1 contiguous parameter** (`0` bucket fragmentation, `0` unused params, `weights_only=True` safe) |
| Existing 111 presets (`attnres_mode="none"`) | **Bitwise identical (`diff == 0.0`)** — `can_defer_l2` untouched when disabled |
| `K=3` multi-object overhead | **`+0.00 MB` VRAM, `+0.00 ms` compute** (trunk & `B_mid` are shared-RGB `[B, T, Hp, Wp, D]`) |
| Streaming eval (`eval_vos_streaming.py`) | **Day-1 compatible**, `+0 B` extra `ChunkCarryState` (depth-only attention, zero temporal leakage) |
| Original `nn.GroupNorm` / `use_devos_skip=False` | **100% preserved** |

---

## 2. Exact Mathematical Formulation

### 2.1 Forward Equations & Parameter-Free `RMSNorm` Equivalence

Let $\mathbf{V}_{0:n} = [\mathbf{v}_0, \mathbf{v}_1, \ldots, \mathbf{v}_{n-1}] \in \mathbb{R}^{n \times M \times D}$ be the $n$ available depth sources for $M$ spatial tokens of dimension $D$ (stored in BF16 in a pre-allocated contiguous slab $\mathbf{S} \in \mathbb{R}^{S_{\max} \times M \times D}$), and let $\mathbf{w}_q \in \mathbb{R}^D$ be the learned FP32 pseudo-query vector for query slot $q \in \{0, \ldots, Q{-}1\}$.

Following `arXiv:2603.15031` Eqs. (18)–(29), we adopt **parameter-free `RMSNorm`** ($\boldsymbol{\gamma} \equiv \mathbf{1}$, $\varepsilon = 10^{-6}$) on keys:
$$r_{i,m} \coloneqq \operatorname{inv\_rms}(\mathbf{v}_{i,m}) = \left(\frac{1}{D}\sum_{c=1}^{D} v_{i,m,c}^2 + \varepsilon\right)^{-1/2} \in \mathbb{R}_{>0} \quad (\text{FP32, cached once on write!})$$
$$\mathbf{k}_{i,m} = r_{i,m}\,\mathbf{v}_{i,m}, \qquad z_{q,i,m} = \mathbf{w}_q^\top \mathbf{k}_{i,m} = r_{i,m}\,(\mathbf{w}_q^\top \mathbf{v}_{i,m})$$
$$\alpha_{q,i,m} = \frac{\exp(z_{q,i,m} - \max_{j < n} z_{q,j,m})}{\sum_{j=0}^{n-1}\exp(z_{q,j,m} - \max_{j' < n} z_{q,j',m})}, \qquad \mathbf{h}_{q,m} = \sum_{i=0}^{n-1} \alpha_{q,i,m}\,\mathbf{v}_{i,m}$$
All inner products, $r_{i,m}$, logits $z_{q,i,m}$, softmax weights $\alpha_{q,i,m}$, and weighted sums accumulate strictly in **FP32**, casting $\mathbf{h}_{q,m}$ back to the trunk compute dtype (`BF16`) only at write-out (or directly inside a fused consumer `Pre-RMSNorm`).

#### Proof: Why Parameter-Free `RMSNorm` ($\boldsymbol{\gamma} \equiv \mathbf{1}$) Strictly Dominates Learnable $\boldsymbol{\gamma}$
In `figures/code.tex`, a learnable per-query `RMSNorm` weight $\boldsymbol{\gamma}_q \in \mathbb{R}^D$ computes:
$$z_{q,i,m} = \mathbf{w}_q^\top \big(\boldsymbol{\gamma}_q \odot (r_{i,m}\mathbf{v}_{i,m})\big) = (\mathbf{w}_q \odot \boldsymbol{\gamma}_q)^\top (r_{i,m}\mathbf{v}_{i,m}).$$
1. **Exact algebraic equivalence:** $\tilde{\mathbf{w}}_q \coloneqq \mathbf{w}_q \odot \boldsymbol{\gamma}_q$ spans the exact same $\mathbb{R}^D$ space as unconstrained $\mathbf{w}_q$ with $\boldsymbol{\gamma}_q \equiv \mathbf{1}$ (zero loss in expressivity).
2. **Cleaner step-0 optimization:** With $\mathbf{w}_q^{(0)} = \mathbf{0}$ and $\boldsymbol{\gamma}_q^{(0)} = \mathbf{1}$, learnable $\boldsymbol{\gamma}_q$ has zero gradient at step 0 ($\partial\mathcal{L}/\partial\boldsymbol{\gamma}_q = \mathbf{0}$) and introduces redundant bilinear curvature $\mathbf{w}_q \odot \boldsymbol{\gamma}_q$, while doubling parameter count (`2QD` vs `QD`) and adding an extra `[D]` vector read per query. (A shared $\boldsymbol{\gamma}_{\text{shared}}$ across queries is likewise algebraically redundant with $\mathbf{w}_q$ and couples gradients across unrelated depths.)
3. **Scalar key-norm factoring for Blackwell `sm_103` kernels:** With $\boldsymbol{\gamma} \equiv \mathbf{1}$, $r_{i,m}$ is a **single FP32 scalar per `(source i, token m)`** that factors *outside* $\mathbf{w}_q^\top \mathbf{v}_{i,m}$. Computing and caching `inv_rms[i, m]` **once** when source $i$ is committed to the slab eliminates every `RMSNorm` reduction from all Phase-1, Phase-2, and backward passes!

### 2.2 Zero-Initialization Guarantee (`w_q = 0`)
Setting $\mathbf{w}_q = \mathbf{0}$ for all $q \in \{0, \ldots, Q{-}1\}$ (`5-exp.tex` §5):
- Gives $z_{q,i,m} = 0$ and $\alpha_{q,i,m} = 1/n$ identically at step 0 (equal-weight average over all $n$ sources).
- Every consumer sub-layer (`mixer`, `mlp`, `mid_corr_block`, `norm_f`) begins with scale-invariant `Pre-RMSNorm`, so the $1/n$ magnitude factor is absorbed identically ($\operatorname{RMSNorm}(\frac{1}{n}\sum_i \mathbf{v}_i) = \operatorname{RMSNorm}(\sum_i \mathbf{v}_i)$) — zero activation-scale shock at step 0!
- Every source receives immediate uniform gradient $\partial \mathbf{h}_q / \partial \mathbf{v}_i = \frac{1}{n}\mathbf{I}$ at step 0, while $\partial\alpha/\partial\mathbf{v}_i = \mathbf{0}$ at $\mathbf{w}_q = \mathbf{0}$ (avoiding early instability).

### 2.3 Exact Single-Pass Backward Equations (Kernel Contract for `attnres_triton.py`)

Given upstream gradient $\mathbf{g}_{h_q, m} = \partial\mathcal{L}/\partial\mathbf{h}_{q,m} \in \mathbb{R}^D$ and saved FP32 $(\alpha_{q,i,m}, r_{i,m})$ (zero extra $[M,D]$ saves!):
1. **Softmax logit gradient** ($g_{z,q,i,m} \coloneqq \partial\mathcal{L}/\partial z_{q,i,m}$):
   $$u_{q,i,m} = \langle \mathbf{g}_{h_q,m},\, \mathbf{v}_{i,m} \rangle, \qquad \bar{u}_{q,m} = \sum_{j=0}^{n-1} \alpha_{q,j,m}\, u_{q,j,m} = \langle \mathbf{g}_{h_q,m},\, \mathbf{h}_{q,m} \rangle$$
   $$g_{z,q,i,m} = \alpha_{q,i,m}\,(u_{q,i,m} - \bar{u}_{q,m})$$
2. **Exact key-RMSNorm chain rule:** Since $z_{q,i,m} = r_{i,m}(\mathbf{w}_q^\top \mathbf{v}_{i,m})$ and $\frac{\partial r_{i,m}}{\partial \mathbf{v}_{i,m}} = -\frac{r_{i,m}^3}{D}\mathbf{v}_{i,m}$:
   $$\frac{\partial z_{q,i,m}}{\partial \mathbf{v}_{i,m}} = r_{i,m}\,\mathbf{w}_q - \frac{z_{q,i,m}\,r_{i,m}^2}{D}\,\mathbf{v}_{i,m}$$
3. **Exact source gradient** (summed over all consumer queries $q$ attending to source $i$ in a single pass over $\mathbf{S}[i, m, :]$):
   $$\frac{\partial\mathcal{L}}{\partial \mathbf{v}_{i,m}} = \sum_{q \ni i} \alpha_{q,i,m}\,\mathbf{g}_{h_q,m} \;+\; r_{i,m}\sum_{q \ni i} g_{z,q,i,m}\,\mathbf{w}_q \;-\; \left(\frac{r_{i,m}^2}{D}\sum_{q \ni i} g_{z,q,i,m}\,z_{q,i,m}\right)\mathbf{v}_{i,m}$$
4. **Exact query gradient** (deterministic two-stage tile reduction across $m = 1 \ldots M$, zero nondeterministic atomics):
   $$\frac{\partial\mathcal{L}}{\partial \mathbf{w}_q} = \sum_{m=1}^{M} \sum_{i \in \mathcal{S}(q)} \big(g_{z,q,i,m}\,r_{i,m}\big)\,\mathbf{v}_{i,m}$$

*Note on zero vectors:* if any source token has $\mathbf{v}_{i,m} = \mathbf{0}$, then $r_{i,m} = \varepsilon^{-1/2} = 10^3$ (finite), $z_{q,i,m} = 0$, the third term is $\mathbf{0}$, and all derivatives remain strictly finite (no `0/0` NaN).

---

## 3. Exact Integration into `CorrGDN2V3` (`SlimB`, `2H:2G:4A`)

### 3.1 Critical Architectural Catch: Spatial Tokens (`L_tok`) vs Prefix Tokens (`R = 8`)

In `CorrGDN2V3` (`models.py:8348-8637`), our `2H:2G:4A` blocks treat the `R = 8` prefix tokens (`4` `PromptAnchorTokenizer` + `4` `self.registers`) asymmetrically:
- **`'H'` blocks (`blocks[0]`, `blocks[4]`, `HyenaND3D`)** operate **strictly on the `L_tok = T * Hp * Wp` spatial tokens** (`[B, T, Hp, Wp, D]`) and pass `regs` (`[B, R, D]`) straight through untouched (`models.py:8634`).
- **`'G'` blocks (`blocks[1]`, `blocks[5]`, `GDN2`)** and **`'A'` blocks (`blocks[2, 3, 6, 7]`, `FlashAttention3D`)** operate on concatenated `[regs, x_flat]` (`[B, R + L_tok, D]`).

**Why naive `[B, R + L_tok, D]` AttnRes is broken:**
1. Padding `'H'`-block deltas with zeros for the `R = 8` prefix tokens places all-zero vectors into `B_1[:R]` and `B_5[:R]` (or `f_0[:R], f_1[:R], f_8[:R], f_9[:R]`). Because `RMSNorm(0) = 0` yields logit `0.0`, softmax assigns those zero slots nonzero weight `1/n` at init, **diluting the `t=0` `PromptAnchors` toward zero**!
2. Appending `R = 8` breaks `M % 128 == 0`: at `B=4, T=8, 512²`, `B*(R + L_tok) = 32,800` (`% 128 == 32`), whereas `M = B * L_tok = 32,768` is an exact power of 2 (`% 128 == 0` across ALL training grids: `256²=8,192`, `384²=18,432`, `512²=32,768`, `640²=51,200`, `T=16 512²=65,536`)!

**Canonical Resolution (Option P1 — Spatial-Only AttnRes + Standard Prefix Residual):**
- **Spatial tokens (`[B, L_tok, D]`, flattened `[M, D]`):** managed 100% by `AttnRes` (slab, `inv_rms`, Phase 1/2 depth attention, and decoder taps).
- **Prefix tokens (`regs`, `[B, R, D]`, `R = 8`):** retain standard residual accumulation across `'G'` and `'A'` blocks (`regs = regs + mix_cat[:, :R]`; `regs = regs + mlp_cat[:, :R]`) plus `delta_prefix` from `TrunkMaskFeedbackV2` at mid-trunk.
- **Zero-Copy Concatenation Contract for `'G'`/`'A'` blocks:** Instead of materializing `h_spatial` (`134 MB`) and then running `torch.cat([regs, h_spatial])` (`+268 MB` HBM copy), the fused `AttnRes + Pre-RMSNorm` kernel accepts `(regs, Slab, inv_rms, norm_w)` and writes `[norm(regs), norm(h_spatial)]` directly into the contiguous `[B, R + L_tok, D]` buffer consumed by QKV / MLP (eliminating the `torch.cat` round-trip completely!). In the pure-PyTorch reference path, `torch.cat([regs, h_spatial], dim=1)` gives the exact bit-reference.

### 3.2 Base Source `B_0` (`v_0`)
$$\mathbf{b}_0 = \mathbf{v}_0 = \mathbf{x}_{\text{patch}} + \boldsymbol{\delta}_{\text{corr,in}} \in \mathbb{R}^{B \times L_{\text{tok}} \times D}$$
where $\mathbf{x}_{\text{patch}} = \text{patch\_embed}(\text{frames}, \text{prompt})$ and $\boldsymbol{\delta}_{\text{corr,in}} = \tanh(\boldsymbol{\gamma}_{\text{in}})\odot\text{corr\_to\_trunk}(\text{corr\_in\_norm}(\text{corr\_feats}))$ (`models.py:20280-20294`).
- **Why combined `x_patch + corr_delta` (1 source) rather than split (2 sources):** At init, $\tanh(\gamma_{\text{in}}=0.1) \approx 0.1$ makes $\|\boldsymbol{\delta}_{\text{corr,in}}\| \ll \|\mathbf{x}_{\text{patch}}\|$. Splitting them would cause `RMSNorm` + step-0 uniform `0.5/0.5` softmax to inflate `corr_delta` to equal weight with `x_patch` right before Block 0 and require an extra query before `blocks[0].mixer`. Combining them matches `arXiv:2603.15031` Eq. (28) ($\mathbf{b}_0 = \mathbf{h}_1$) and lets `blocks[0].mixer` consume `B_0` directly with **0 AttnRes overhead**.

### 3.3 `MidPointRequery` Integration Between Block 3 (`A3`) and Block 4 (`H4`)
`MidPointRequery` (`self.mid_corr_block`, `models.py:18607-18900`, running after `idx == self.mid_requery_idx == 3`) is a full cross-frame correspondence & memory block (`AnchorCV2` + `AdjCorr` + `MFBank` + `MotionGate` + optional `DiscMF`/`ObjPtr`/`MemQuality`/`TrunkFB`), with `gamma_mid` initialized at `0.05` (non-zero norm from step 0).

1. **Input to `MidPointRequery` (`h_mid`):**
   - Computed via its own AttnRes query `w_mid` attending over ALL lower-half sources after Block 3 commits:
     - Block AttnRes: `h_mid = AttnRes(w_mid, [B_0, B_1, B_2, B_3, B_4])` (`5` sources)
     - Full AttnRes: `h_mid = AttnRes(w_mid, [v_0, f_0..f_7])` (`9` sources)
   - *VOS payoff:* `mid_to_corr(mid_q_norm(h_mid))` and `mid_mask_head` can retrieve sharp appearance/prompt features from `B_0`/`H0` together with global object identity from `A2`/`A3`.
2. **Output of `MidPointRequery` (`delta_x`) — Dedicated Source Slot `B_mid` (`v_mid`):**
   - `delta_x = mid_out["delta_x"]` (plus `dx_drm` if `cutie_drm` is active) is committed as its **OWN dedicated source slot** (`B_mid` at slab slot `5` in Block AttnRes, or `v_mid` at slab slot `9` in Full AttnRes) — NOT folded into `B_4` (`A3`) or `B_5` (`H4`).
   - *Why dedicated `B_mid` matters:* Every upper-trunk sub-layer (`H4, G5, A6, A7` mixers & MLPs) and both decoder taps gain independent, content-dependent softmax access to the mid-trunk correspondence/memory readout `B_mid` without confusing it with Block 3's `FlashAttention3D` output `B_4`.
   - *Optional `S_max = 9` fold ablation (`attnres_mid_slot=False`):* folding `delta_x` into `B_4 = f_{3,\text{mix}} + f_{3,\text{mlp}} + delta_x` shrinks Block AttnRes to `9` sources (`-134 MB`), but loses explicit `B_mid` routing. **Default: `attnres_mid_slot=True` (dedicated `B_mid`).**
3. **Interaction with `v0_resid` & `Recycled-Top2`:**
   - **`v0_resid` (`models.py:19778-19815`):** Block `2` (`first_a_idx=2`) still exports `v0` (after `wv(norm1(h_{2,\text{mix}}))`) and Blocks `3, 6, 7` still apply ResFormer value blending. Completely orthogonal to depth residual routing; keep `use_value_resid=True` for strict 1-var parity.
   - **`Recycled-Top2` (`g10b_6`, `use_recycled_top2=True`):** When `do_recycle=True` right before Block 6, `dx_recycle` (`models.py:20745`) is added into Block 6's mixer input `h_{6,\text{mix}} = h_{6,\text{mix}} + dx_recycle` (keeping `S_max` and `Q` static whether `do_recycle` is `True` or `False` -> zero CUDA-graph shape shifts and zero unused query rows!).

---

## 4. Exact Source-Slab & Query-Index Tables for All 3 Variants

Notation for `L_b = 8` (`2H:2G:4A`): Block $b \in \{0..7\}$ has Mixer sub-layer $f_{2b} = \text{mix}_b(\text{norm1}(\cdot))$ and MLP sub-layer $f_{2b+1} = \text{mlp}_b(\text{norm2}(\cdot))$ (with `drop_path` applied to each delta before slab write/accumulation, returning pure deltas — **no `+ x_base`** inside `VOSHybridBlock`!).

### 4.1 Variant A — `Block AttnRes` (`attnres_mode="block"`, `N=8` blocks + `B_0` + `B_mid`, `S=2`)

- **Packed Query Tensor:** `attn_res.queries` shape **`[18, 2048]`** (`Q = 18` FP32 rows, `36,864` params = `147.5 KB`).
- **Completed Slab:** `Slab[0..9]` (`S_max = 10` BF16 slots) + 1 transient partial slot `P_n` (which directly becomes `B_{b+1} = P_n + f_{2b+1}` in-place, so **peak slab storage = `10` slots**!).
- **Phase-1 Amortization:** At every block $b \in \{1..7\}$, queries `(q_mix, q_mlp)` share the exact same completed history `Slab[0 : n_b]`, cutting history HBM reads **$2\times$** (and **$3\times$** at Block 4 when `tap0` + `H4_mix` + `H4_mlp` all share `Slab[0:6]`)!

| Step | Consumer | Query Row `q` | Phase-1 History (Batched) | Phase-2 Online Merge | Output / Slab Commit | Active Sources `n` |
|---:|---|---:|---|---|---|---:|
| 0 | Init | — | — | — | `Slab[0] = B_0 = x_patch + corr_delta` | 1 |
| 1 | `Blk 0 (H0) Mixer` | *(none)* | Direct `Slab[0]` | — | `P_1 = f_0` | 1 |
| 2 | `Blk 0 (H0) MLP` | `q = 0` | `Slab[0:1]` (`B_0`) | `P_1` | `Slab[1] = B_1 = P_1 + f_1` | 2 |
| 3 | `Blk 1 (G1) Mixer` | `q = 1` | `Slab[0:2]` (`B_0..B_1`) | — | `P_2 = f_2` | 2 |
| 4 | `Blk 1 (G1) MLP` | `q = 2` | *(batched w/ `q=1`)* | `P_2` | `Slab[2] = B_2 = P_2 + f_3` | 3 |
| 5 | `Blk 2 (A2) Mixer` | `q = 3` | `Slab[0:3]` (`B_0..B_2`) | — | `P_3 = f_4` | 3 |
| 6 | `Blk 2 (A2) MLP` | `q = 4` | *(batched w/ `q=3`)* | `P_3` | `Slab[3] = B_3 = P_3 + f_5` | 4 |
| 7 | `Blk 3 (A3) Mixer` | `q = 5` | `Slab[0:4]` (`B_0..B_3`) | — | `P_4 = f_6` | 4 |
| 8 | `Blk 3 (A3) MLP` | `q = 6` | *(batched w/ `q=5`)* | `P_4` | `Slab[4] = B_4 = P_4 + f_7` | 5 |
| 9 | **`MidPointRequery`** | `q = 7` | `Slab[0:5]` (`B_0..B_4`) | — | `Slab[5] = B_mid = delta_x` | 5 |
| 10 | `Tap 0` (`mid_and_final`) | `q = 16` | `Slab[0:6]` (`B_0..B_mid`) | — | `tap0` (`-> tap_projs[0]`) *(deferred in `dual_all`)* | 6 |
| 11 | `Blk 4 (H4) Mixer` | `q = 8` | *(batched w/ `q=16,9`)* | — | `P_5 = f_8` | 6 |
| 12 | `Blk 4 (H4) MLP` | `q = 9` | *(batched w/ `q=8`)* | `P_5` | `Slab[6] = B_5 = P_5 + f_9` | 7 |
| 13 | `Blk 5 (G5) Mixer` | `q = 10` | `Slab[0:7]` (`B_0..B_5`) | — | `P_6 = f_10` | 7 |
| 14 | `Blk 5 (G5) MLP` | `q = 11` | *(batched w/ `q=10`)* | `P_6` | `Slab[7] = B_6 = P_6 + f_11` | 8 |
| 15 | `Blk 6 (A6) Mixer` | `q = 12` | `Slab[0:8]` (`B_0..B_6`) | — | `P_7 = f_12` | 8 |
| 16 | `Blk 6 (A6) MLP` | `q = 13` | *(batched w/ `q=12`)* | `P_7` | `Slab[8] = B_7 = P_7 + f_13` | 9 |
| 17 | `Blk 7 (A7) Mixer` | `q = 14` | `Slab[0:9]` (`B_0..B_7`) | — | `P_8 = f_14` | 9 |
| 18 | `Blk 7 (A7) MLP` | `q = 15` | *(batched w/ `q=14`)* | `P_8` | `Slab[9] = B_8 = P_8 + f_15` | 10 |
| 19 | `Tap 1` (+ `Tap 0` if `dual_all`) | `q = 17` (and `q = 16`) | `Slab[0:10]` (`B_0..B_8`) | — | `tap1 = norm_f(h_17)` (`-> tap_projs[1]`) | 10 |

*(Notice: placing `(w_tap0, w_tap1)` at the fixed tail rows `q = 16, 17` keeps query indexing identical across `mid_and_final` and `dual_all`, and makes `q = 0..15` strictly contiguous trunk queries!)*

### 4.2 Variant B — `Full AttnRes` (`attnres_mode="full"`, `N=16` sub-layers + `v_0` + `v_mid`, `S=1`)

- **Packed Query Tensor:** `attn_res.queries` shape **`[18, 2048]`** (**exact same `Q = 18`**, `36,864` params = `147.5 KB`!).
- **Completed Slab:** `Slab[0..17]` (`S_max = 18` BF16 slots, zero separate partial buffer needed — every sub-layer writes its delta directly into its dedicated slab slot!).
  - `Slab[0] = v_0 = x_patch + corr_delta`
  - `Slab[1..8] = f_0, f_1, f_2, f_3, f_4, f_5, f_6, f_7` (`H0_mix, H0_mlp, G1_mix, G1_mlp, A2_mix, A2_mlp, A3_mix, A3_mlp`)
  - `Slab[9] = v_mid = delta_x` (`MidPointRequery` output)
  - `Slab[10..17] = f_8, f_9, f_10, f_11, f_12, f_13, f_14, f_15` (`H4_mix, H4_mlp, G5_mix, G5_mlp, A6_mix, A6_mlp, A7_mix, A7_mlp`)
- **Two-Phase Scheduling (`Appendix A`, `forward_update.tex`):**
  - Strictly preserves **exact Full AttnRes math** while batching Phase-1 inter-block reads over `S_sched = 2` (per block: `(q_mix, q_mlp)` read `Slab[0 : 2b+1]` once, then `q_mlp` does a 1-source Phase-2 online-softmax merge with `Slab[2b+1] = f_{2b}`!) — or even `S_sched = 4` (2 blocks = 4 queries batched per Phase-1 pass!).
  - For every sub-layer query $q$, it attends over **every single preceding source** (`n` grows `2, 3, 4, 5, 6, 7, 8, 9` [mid `9`, tap0 `10`], `10, 11, 12, 13, 14, 15, 16, 17`, final tap `18`).

### 4.3 Variant C — `Dual-Tap AttnRes` (`attnres_tap_mode="dual_all"`) & Diagnostic `tap_only`

1. **`Dual-Tap AttnRes` (`attnres_mode in {"block", "full"}`, `attnres_tap_mode="dual_all"`):**
   - Identical trunk to Block or Full AttnRes, except **`tap0` is NOT captured at Block 3** — instead, after Block 7 commits `Slab[-1]`, a single **2-query batched pass** computes BOTH decoder taps over **ALL** depth sources (`Slab[0:10]` in Block, `Slab[0:18]` in Full):
     ```python
     # Single 2-query batched read over Slab[0:S_max]:
     h_tap0, h_tap1 = attn_res_read_pair(Slab, inv_rms, queries[16:18])
     taps = [h_tap0, self.norm_f(h_tap1)]
     ```
   - **Symmetry breaking with zero-init (`w_16 = w_17 = 0`):** On step 0, `h_tap0 == h_tap1`, but `decoder.tap_projs[0]` and `decoder.tap_projs[1]` are two independently random-initialized `nn.Linear(2048, 256)` projections (plus `self.norm_f` on `tap1`), producing immediately distinct gradients `∂L/∂w_16 != ∂L/∂w_17` on step 1!
   - **Why it helps VOS:** `tap0` can dynamically mix early high-res spatial features (`v_0`, `H0`, `H4`, `v_mid`) while `tap1` mixes deep semantic tracking (`A2`, `A3`, `G5`, `A6`, `A7`), lifting the hardcoded `[Block 3, Block 7]` bottleneck of `Fast2Tap-v2`.
   - **Strict causality:** Both taps mix strictly across *depth* at the same spatial-temporal token `(t, h, w)` after Block 7 — zero temporal leakage.
2. **Diagnostic `tap_only` (`attnres_mode="tap_only"`, `Q = 2`):**
   - Trunk keeps standard additive residuals (`can_defer_l2` unchanged!), writing only block-end deltas `B_0..B_8, B_mid` (`S_max = 10`) for a single 2-query `(tap0, tap1)` readout at the end (`[2, 2048] = 4,096` params). Useful only if we ever need to disentangle decoder depth-readout gain from trunk PreNorm-dilution relief.

### 4.4 Exact Memory Footprint on `8× NVIDIA B300` (`268.6 GiB` HBM3e / GPU)

| Variant | `S_max` | `Q` | Params (`FP32`) | Slab `512² T=8` (`M=32,768`) | Slab `512² T=16` (`M=65,536`) | Slab `640² T=8` (`M=51,200`) | Cached `inv_rms` (`512² T=8`) | Saved `alpha` (`512² T=8`, FP32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Block AttnRes`** (`S=2`, `mid_and_final`) | `10` | `18` | `36,864` (`147 KB`) | **`1.34 GB`** (`0.50%` HBM) | `2.68 GB` (`1.00%`) | `2.10 GB` (`0.78%`) | `1.31 MB` | `15.3 MB` |
| **`Block AttnRes + Dual-Tap`** (`dual_all`) | `10` | `18` | `36,864` (`147 KB`) | **`1.34 GB`** (`0.50%` HBM) | `2.68 GB` (`1.00%`) | `2.10 GB` (`0.78%`) | `1.31 MB` | `15.9 MB` |
| **`Full AttnRes`** (`S=1`, `mid_and_final`) | `18` | `18` | `36,864` (`147 KB`) | **`2.42 GB`** (`0.90%` HBM) | `4.83 GB` (`1.80%`) | `3.77 GB` (`1.40%`) | `2.36 MB` | `23.6 MB` |
| **`Full AttnRes + Dual-Tap`** (`dual_all`) | `18` | `18` | `36,864` (`147 KB`) | **`2.42 GB`** (`0.90%` HBM) | `4.83 GB` (`1.80%`) | `3.77 GB` (`1.40%`) | `2.36 MB` | `24.6 MB` |
| *Baseline live Gate VRAM (`#1058`)* | — | — | `398.8M` | *`35.4 GB` (`G1`)* | *`62.0 GB` (`G4`)* | *`~55 GB`* | — | — |

*Note:* Without activation checkpointing (`grad_checkpoint=False` in our B300 runs), the `1.34–2.42 GB` slab replaces inter-block residual tensors already saved for backward (`~1.07 GB` across 8 blocks), so net peak VRAM delta is only **`~+0.3 to +1.4 GB`** (`35.4 -> ~36.8 GB` at `512² T=8`, `62.0 -> ~65.5 GB` at `512² T=16`, still far below `75 GB` and `268.6 GiB`!).

---

## 5. Reference PyTorch Specification & Kernel Interface Contract

### 5.1 `AttnResRouter` Module & Exact PyTorch Reference (for FP64 Gradcheck & CPU Fallback)

```python
class AttnResRouter(nn.Module):
    """Packed depth-wise Attention Residuals router (arXiv:2603.15031), mounted outside `self.blocks`.

    - Single contiguous `[Q, D]` FP32 zero-initialized query matrix (`_no_weight_decay=True`, `_no_muon=True`).
    - Parameter-free RMSNorm on keys (`k_i = v_i * inv_rms_i`, `eps=1e-6`) with cached FP32 `inv_rms`.
    - Exact 48/48 MXFP8 & 1.0000x ZeRO-1 invariance; 0 DDP bucket fragmentation.
    """

    def __init__(
        self,
        num_queries: int,
        d_model: int,
        *,
        mode: Literal["block", "full", "tap_only"] = "full",
        tap_mode: Literal["mid_and_final", "dual_all"] = "mid_and_final",
        use_mid_slot: bool = True,
        eps: float = 1e-6,
        lr_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.d_model = int(d_model)
        self.mode = str(mode)
        self.tap_mode = str(tap_mode)
        self.use_mid_slot = bool(use_mid_slot)
        self.eps = float(eps)
        self.lr_scale = float(lr_scale)
        self.queries = nn.Parameter(torch.zeros(self.num_queries, self.d_model, dtype=torch.float32))
        self._retag_params()

    def _retag_params(self) -> None:
        self.queries._no_weight_decay = True  # type: ignore[attr-defined]
        self.queries._no_muon = True          # type: ignore[attr-defined]
        if self.lr_scale != 1.0:
            self.queries._lr_scale = float(self.lr_scale)  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "AttnResRouter":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    @staticmethod
    def rms_inv_ref(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Exact FP32/FP64 `inv_rms` of `[M, D]` -> `[M]`."""
        vf = v if v.dtype == torch.float64 else v.float()
        return torch.rsqrt(vf.square().mean(dim=-1) + eps)

    @staticmethod
    def depth_attn_ref(
        sources: Sequence[torch.Tensor],
        w_q: torch.Tensor,
        *,
        eps: float = 1e-6,
        inv_rms_list: Sequence[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact reference AttnRes aggregation for one query `w_q [D]` over `n` sources `[M, D]`."""
        out_dtype = sources[0].dtype
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        V = torch.stack([s.to(dtype=acc_dtype) for s in sources], dim=0)  # [n, M, D]
        if inv_rms_list is not None:
            r = torch.stack([ir.to(dtype=acc_dtype) for ir in inv_rms_list], dim=0)  # [n, M]
        else:
            r = torch.rsqrt(V.square().mean(dim=-1) + eps)  # [n, M]
        w = w_q.to(dtype=acc_dtype)  # [D]
        logits = torch.einsum("d,nmd->nm", w, V) * r  # [n, M]
        alpha = torch.softmax(logits, dim=0)          # [n, M]
        h = torch.einsum("nm,nmd->md", alpha, V)      # [M, D]
        return h.to(dtype=out_dtype)
```

### 5.2 Clean Sub-Layer Delta Contract on `VOSHybridBlock` & Kernel Boundary with `attnres_triton.py`

To preserve **100% of our B300 NVFP4/MXFP8/S15/Gluon fast paths** WITHOUT touching the non-AttnRes `can_defer_l2` path:

1. **Add two tiny delta-only helpers on `VOSHybridBlock`** (invoked *only* when `self.attn_res is not None`):
   - **`forward_mixer_delta(h_spatial, regs, ...)`:**
     - Takes `h_spatial` (`[B, T, Hp, Wp, D]`) and optional `regs` (`[B, R, D]`).
     - Runs `norm1` (`pending_res=None`, preserving `fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8` on `'A'`, `fused_add_rmsnorm_shared_qkv_nvfp4` on `'H'`/`'G'`, S15 cuDNN FP8 SDPA on `'A'`, Gluon GDN2 on `'G'`, NVFP4 `wo` on `'H'`/`'G'`/`'A'`).
     - Returns **`(mix_delta_spatial, regs_mid, kv_out)`** where `regs_mid = regs + mix_delta_reg` (or `regs` unchanged for `'H'`) and `mix_delta_spatial = _drop_path(mix_raw_spatial, dp, self.training)` — **NO `+ h_spatial`!**
   - **`forward_mlp_delta(h_spatial, regs_mid, ...)`:**
     - Runs `norm2` + `self.mlp` (preserving **Gluon NVFP4 Fwd + FP8 `h_pre` + Gluon NVFP4 Bwd** by invoking `nv4.fused_rmsnorm_nvfp4_relu2_mlp` — or `fused_add_rmsnorm_nvfp4_relu2_mlp` with `res=None` — on `[regs_mid, h_spatial]` for `'G'`/`'A'` and `h_spatial` for `'H'`).
     - Returns **`(mlp_delta_spatial, regs_out)`** where `regs_out = regs_mid + mlp_delta_reg` (or `regs_mid` for `'H'`) and `mlp_delta_spatial = _drop_path(mlp_raw_spatial, dp, self.training)` — **NO `+ h_spatial`!**
2. **Exact Fusion Boundary with `@sys-perf-architect`'s `src/second_opt/vos/attnres_triton.py`:**
   - **Level 1 (Core Slab + Two-Phase Custom Ops — Mandatory Day-1):**
     - `second_opt::attnres_commit_source_v1(slab, inv_rms, src_idx, x, add_src=None, eps=1e-6)`: fuses `B_n = P_n + f_mlp` (or direct write `v_i = f_i`) + FP32 `inv_rms[src_idx, :]` into one write pass (`0` extra reads!).
     - `second_opt::attnres_phase1_batched_v1(slab, inv_rms, queries_slice, n_sources) -> (O1[K_q, M, D], m1[K_q, M], l1[K_q, M])`: reads `slab[0:n_sources]` ONCE across `K_q ∈ {2, 3}` queries (e.g., `[q_mix, q_mlp]`, or `[q_tap0, q_tap1]`).
     - `second_opt::attnres_phase2_merge_v1(O1, m1, l1, partial, inv_rms_p, w_q) -> h_out[M, D]`: online-softmax merge of Phase 1 stats with 1-source `partial` (`P_n` in Block, `f_{2b}` in Full).
   - **Level 2 (Consumer Pre-RMSNorm Fusion — Zero-Copy HBM Win):**
     - `second_opt::attnres_phase1_rmsnorm_v1` / `attnres_phase2_rmsnorm_v1` (with optional `regs` prefix prepend!): directly fuses `h_out -> Pre-RMSNorm(h_out, norm_w)` (and `[norm(regs), norm(h_out)]` write for `'G'`/`'A'` blocks!), eliminating BOTH the `134 MB` `h_out` HBM round-trip AND the `torch.cat([regs, h_out])` copy!
   - **Fallback safety:** When `not x.is_cuda` or Triton unavailable, transparently falls back to `AttnResRouter.depth_attn_ref` (100% bit-compatible API, clean CPU unit tests and FP64 gradcheck!).

---

## 6. Parameter Partitioning, Optimizer, Multi-Object `K=3`, & Composition Verification

### 6.1 Exact `partition_vos_model` & `Cautious-AdamW` Trace (`models.py:21854-22084`)
1. **Step 1 (`vos.iter_matrix_blocks()`):** Only inspects `self.blocks[0..7].{mixer, mlp}`. `self.attn_res` is on `CorrGDN2V3` root -> **NOT touched**. `len(matrix_params) == 48`, ZeRO-1 `[6]*8` (`1.0000×`), MXFP8 `48/48` (`skipped == 0`).
2. **Step 3 (`L22041-22058`):** Encounters `"attn_res.queries"` (`shape=[18, 2048]`, `p._no_weight_decay == True`, `p._no_muon == True`). Matches `L22054` (`bool(getattr(p, "_no_weight_decay", False))`) -> routed into `aux_no_wd` (`norm_params`), which `build_aux_param_groups` (`optimizers/common.py:930-975`) assigns to **`aux_norms` (`lr = aux_lr`, `weight_decay = 0.0`)**!
3. **Why `wd = 0.0` is mandatory for `attn_res.queries`:** Weight decay pulls $\mathbf{w}_q \to \mathbf{0}$, which forces $\alpha_{q,i} \to 1/n$ (collapsing learned depth specialization back toward uniform averaging!). With `wd = 0.0` and `Cautious-AdamW` at `aux_lr = 1.1e-3`, $\mathbf{w}_q$ freely develops sharp off-diagonal skip connections (`5-exp.tex` §5.4.2) while `RMSNorm` on keys keeps logits naturally bounded.
4. **DDP / `static_graph` / Zero Unused Params:** Every row `q ∈ {0..17}` is read on every forward step (`return_aux=True` or `False`, since `tap0` and `tap1` are always passed to `self.decoder`!). Even at `T=1`, `K=1`, or `K=3`, **all `18/18` rows receive finite non-zero gradients -> `0` unused params**.

### 6.2 `K=3` Multi-Object & `S8-Win2-Ring` / `IC2` Composition
- **`K=3` (`slimb_hprefp8_mo_idbank_k3`):** Both `B_0 = x_patch + corr_delta` and `B_mid = delta_x` are already aggregated across $K$ into shared-RGB `[B, T, Hp, Wp, D]` (`models.py:20290, 18855`). `blocks[0..7]` and `tap_projs` run once (`1×`) on shared RGB before decoder `B*K` expansion (`models.py:10833`). Thus AttnRes incurs **zero `K`-multiplier** in slab VRAM or FLOPs!
- **`S8-Win2-Ring` (`g10b_4`):** Pure decoder-side (`s=8` window fusion + `s=4` ring proto). Zero overlap with trunk AttnRes.
- **`IC2` (`g10b_2`):** Pure decoder-side (`s=4` 2-pass iterative corr). Zero overlap with trunk AttnRes.
- **Regional Compile (`regional_compile.py:2241`):** `apply_regional_compile` never compiles `self.blocks`; `mid_corr_block` and `decoder` compile with exact same input tensor shapes (`[B, T, Hp, Wp, D]`) -> **0 Dynamo recompiles** and **`fullgraph=True` preserved**!

---

## 7. Exact `VOSModelConfig` Knobs, 1-Var Presets, & Screening Plan

### 7.1 `VOSModelConfig` Fields (Strictly Backward-Compatible Defaults)
Add right after the Gen 10A Lever 5/6 block (`models.py:406`):
```python
    # Gen 11 — Attention Residuals (arXiv:2603.15031)
    attnres_mode: Literal["none", "block", "full", "tap_only"] = "none"
    attnres_tap_mode: Literal["mid_and_final", "dual_all"] = "mid_and_final"
    attnres_mid_slot: bool = True
    attnres_lr_scale: float = 1.0
```
- When `attnres_mode == "none"` (all `111` existing presets): `self.attn_res = None`, zero parameters added, zero branch changes in `forward()` -> **exact `0.0` bitwise diff**.

### 7.2 Gen 11 1-Var Presets (Built by Dict-Merge on `GEN10B_SLIMB_BASE_PRESET` + Debug Twins)

| Preset Name (Official ~400M) | Debug Twin | Base | Bundle Diff | `S_max` | `Q` | Role in Sweep |
|---|---|---|---|---:|---:|---|
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_blk_2048_l8` | `debug_..._slimb_hprefp8_attnres_blk` | `SlimB` | `attnres_mode="block", attnres_tap_mode="mid_and_final"` | `10` | `18` | **1-var control:** Block AttnRes (`N=8, S=2` + `B_mid`) vs `g10b_1` |
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_full_2048_l8` | `debug_..._slimb_hprefp8_attnres_full` | `SlimB` | `attnres_mode="full", attnres_tap_mode="mid_and_final"` | `18` | `18` | **1-var primary bet:** Full AttnRes (`S=1` + `v_mid`) vs `g10b_1` & Block |
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_full_dualtap_2048_l8` | `debug_..._slimb_hprefp8_attnres_full_dualtap` | `SlimB` | `attnres_mode="full", attnres_tap_mode="dual_all"` | `18` | `18` | **1-var readout test:** Full AttnRes + all-depth Dual-Tap (`tap0`/`tap1`) |
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_s8win2_attnres_full_2048_l8` | `debug_..._slimb_hprefp8_s8win2_attnres_full` | `SlimB` | `s8win2` + `attnres_mode="full", attnres_tap_mode="dual_all"` | `18` | `18` | **Winner composition #1:** `g10b_4` (`62.91%` Pri MS-640) + AttnRes |
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_attnres_full_2048_l8` | `debug_..._slimb_hprefp8_ic2_attnres_full` | `SlimB` | `ic2` + `attnres_mode="full", attnres_tap_mode="dual_all"` | `18` | `18` | **Winner composition #2:** `g10b_2` (`58.58%` EMA / `80.55%` Cust) + AttnRes |

*(Note: exact debug twins use `L_b = 4` (`H, G, G, A`), where `Q = 10` (`2*4 - 1 = 7` trunk + `1` mid + `2` taps) and `S_max = 6` (Block) / `10` (Full), exercising every single code path including `MidPointRequery` at `mid_requery_idx = 1`!)*

### 7.3 Recommended Post-Gen-10B Screening Protocol & Hyperparameters
1. **Strict 1-Var Screen (`600.0 s` on `8× B300`, `v9_noleak`):**
   - Keep **100% identical** `g10b_1` / `g10b_2` / `g10b_4` Horizon-Law optimizer hyperparameters (`lr=0.030`, `mlp_lr=0.00105`, `aux_lr=0.0011`, `okls_rf=24->32->48`, `fp8_bf16_cd=0.10`, `v9_noleak`), adjusting WD only if measured `512²` step time changes by `> 3%` (with `@sys-perf-architect`'s `< 1.0 ms` Blackwell kernel target, `512²` stays `~98 ms` = `~6,000` steps -> **0% WD change!**).
   - **Telemetry to log in `summary.json`:** per-query learned softmax entropy $H(\alpha_q) = -\sum_i \alpha_{q,i}\log\alpha_{q,i}$ and mean $\alpha_{q,0}$ (`B_0` embedding persistence) + $\alpha_{q,\text{mid}}$ (`B_mid` retrieval weight) at end of training — lets us verify directly that AttnRes learns non-trivial depth specialization (and doesn't collapse to diagonal or uniform!).
2. **Optional Phase-2 Depth-Reallocation Probe (`5-exp.tex` §5.4.1):**
   - Only *after* 1-var AttnRes clears `+0.25 pp` on `L_b = 8, D = 2048`: test a deeper, narrower ~400M shape (`L_b = 12, D = 1664, 3H:3G:6A`, `72` matrices = `[9]*8` `1.0000×` ZeRO-1) to check if AttnRes's lower optimal $d_{\text{model}}/L_b$ (`45` vs `60` in `arXiv:2603.15031` Fig. 5) translates to VOS — keeping latency impact explicit.

---

## 8. Mandatory Verification & Unit-Test Invariants (Pre-Training Gate)

Before running any 8-GPU AttnRes screen, `tests/test_attnres_vos.py` must pass all 8 checks:
1. **Non-AttnRes exact invariance:** `attnres_mode="none"` produces bitwise `diff == 0.0` on `mask_logits`, `occ_logits`, `aux_mask_logits`, and parameter gradients vs pre-AttnRes `SlimB`.
2. **Step-0 zero-init invariant:** at initialization (`queries == 0`), every query produces exact uniform $\alpha_{q,i} = 1/n$ (`max_err < 1e-6`), finite activations, and non-zero gradients on every row `0..Q-1` of `attn_res.queries` (`0` unused params).
3. **FP64 gradcheck & Triton-vs-Reference parity:** custom Blackwell Triton/Gluon forward & backward match `AttnResRouter.depth_attn_ref` within `< 1e-6` (FP64 gradcheck on reference) and BF16/FP32 Triton tolerance (`cos > 0.99999`, deterministic bitwise-identical `dSlab` & `dw` across repeated runs, `0` spills, `SMEM <= 99 KiB`).
4. **Two-Phase exact equivalence:** Phase-1 batched + Phase-2 online-softmax merge matches direct naive softmax over all $n$ sources within `< 1e-5` FP32 (both `Block` and `Full`).
5. **Meta routing & sharding on all 5 official presets:** `~398.8–401M` params, `48/48` MXFP8 (`skipped=0`), `1.0000×` ZeRO-1 `[6]*8`, `attn_res.queries` strictly in `aux_no_wd` (`wd=0.0`, `lr=aux_lr`), orig `nn.GroupNorm`, `0` `RMSNorm2D`, unique `state_dict` keys.
6. **Multi-resolution & horizon safety:** eager + `apply_regional_compile(..., fullgraph=True)` + `eval_eager_guard` pass on `256²`, `384²`, `512²`, `640²`, `384×512` (odd aspect), `T=1`, `T=8`, `T=16`, and `FP8 -> BF16` cooldown (`set_fp8_enabled(m, False)`).
7. **`K=3` multi-object compatibility:** `slimb_hprefp8_mo_idbank_k3` + `Full AttnRes` runs `K=3` train (`p_k1_drop`, object-specific `p_mid` & `aux[0..1]`, `0` unused params) and `K=1` eval cleanly.
8. **Fork save/resume (`weights_only=True`):** `attn_res.queries` saves/restores cleanly with `strict=True` and `weights_only=True` alongside `export_s15_state`/`restore_s15_state`.
