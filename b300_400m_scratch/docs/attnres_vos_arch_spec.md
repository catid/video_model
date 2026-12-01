# Attention Residuals (`AttnRes`, arXiv:2603.15031) for 400M Video Object Segmentation (`CorrGDN2V3`)

> **Status:** **Gate-A Revised** Architecture & Integration Specification (incorporating all `P0`/`P1`/`P2` findings from blind `@carbon-bug-check` `#1085` and `@astra-bug-hunter` `#1086`; CPU-only, zero edits to `src/`, `scripts/`, or `tests/`).
> **Companion Kernel Spec:** [`docs/attnres_blackwell_kernel_design.md`](file:///home/catid/second/docs/attnres_blackwell_kernel_design.md) (`@sys-perf-architect`, `src/second_opt/vos/attnres_triton.py`).
> **Source Paper:** Moonshot / Kimi Team, *Attention Residuals* (`arXiv:2603.15031`, verbatim LaTeX at `.cache/attnres_src/`).
> **Target Codebase Anchor:** `CorrGDN2V3` (`SlimB` `2H:2G:4A`, `D=2048`, `L_b=8`, `398.45M` params [`398,452,046`], `Fast2Tap-v2` + Gen 10B clean `*_noleak` leaders `g10b_4` `S8-Win2-Ring` [`62.91%` Pri MS-640], `g10b_2` `IC2` [`58.58%` Pri EMA / `80.55%` Cust MS-640], and `g10b_8` `K=3` [`71.62%` DAVIS17 EMA]).

---

## 1. Executive Summary & Why AttnRes Fits 400M B300 VOS

Standard Pre-RMSNorm residuals $\mathbf{h}_l = \mathbf{h}_{l-1} + f_{l-1}(\mathbf{h}_{l-1})$ compress all prior depth representations with uniform unit weights ($\mathbf{M}_{i \to l} \equiv 1$), causing two pathologies (`arXiv:2603.15031` §3, §5.2):
1. **PreNorm dilution:** hidden-state magnitude grows monotonically with depth, forcing later layers to produce increasingly large deltas from normalized inputs while washing out early high-resolution / prompt features.
2. **Heterogeneous-mixer collapse (VOS-specific):** our `2H:2G:4A` trunk interleaves **3 distinct sequence mixers** (`HyenaND3D` local 3D conv, `GDN2` causal frame-recurrent delta memory, `FlashAttention3D` global all-pairs attention) plus **`MidPointRequery`** (`AnchorCV2` + `MFBank` + `MotionGate`) and **`ReLU²` MLPs**. Standard additive residuals permanently blur all four modalities into one stream and force `Fast2Tap-v2` to read only two hardcoded depth cuts (`Block 3` and `Block 7`).

**Attention Residuals (`AttnRes`)** replace additive depth accumulation with learned, content-dependent softmax attention over earlier depth representations using a single zero-initialized pseudo-query vector $\mathbf{w}_q \in \mathbb{R}^D$ per consumer:
- In `arXiv:2603.15031` Table 1 & §5.1–§5.3 (hybrid KDA:MLA `3:1` MoE models trained with Muon + WSD), fitted **Block AttnRes** achieves a **$1.25\times$ compute advantage** over PreNorm, matches `mHC(-lite)` at **$5.5d$ vs $34d$ inference residual I/O** (`table/memory_access.tex`), and lifts compositional reasoning benchmarks (GPQA-Diamond `+7.5`, Minerva Math `+3.6`, HumanEval `+3.1`).
- **Why ALL THREE granularities (`Block N=4`, `Block N=8`, `Full N=16`) are uniquely practical on our `8× 268.6 GiB` B300s:**
  - At `~436M` active params (`arXiv:2603.15031` Table 1), **`Full AttnRes` beats `Block AttnRes` by an extra `-0.009` val loss** (`1.737` vs `1.746`, vs `1.766` baseline — **`+45%` more gain** than Block AttnRes). The paper defaulted to `Block AttnRes` on 48B (`L=54`) *solely* to reduce cross-stage Pipeline Parallelism (`PP`) communication (`3-attnres.tex:46`).
  - Our 400M `SlimB` runs with **`PP = 1`** (DDP + ZeRO-1) and only **`L_b = 8` (`L = 16` trunk sub-layers)**. Even **`Full AttnRes`** (`S_max = 18` sources) uses just `2.42 GB` BF16 forward history (`+2.42 GB` live `dh^(1)` backward buffer = `4.84 GB` total = `1.8%` of `268.6 GiB` HBM3e!) and separates `HyenaND3D`, `GDN2`, `FlashAttention3D`, `MidPointRequery`, and `ReLU² MLP` deltas cleanly.
  - Meanwhile, **`Block AttnRes (N=4, S=4)`** (`{H0,G1} | {A2,A3}+Mid | {H4,G5} | {A6,A7}`, `S_max = 5/6`) offers the lowest HBM bandwidth footprint (`0.67–0.81 GB` forward slab) while **`Block AttnRes (N=8, S=2)`** (`S_max = 9/10`, `1.21–1.34 GB`) gives per-VOS-block resolution (`2×` Phase-1 read amortization).

### Design Commitments (All Hard `walnut` Invariants Verified by Gate A)
| Invariant | Status under AttnRes |
|---|---|
| `48/48` Tier-1 MXFP8 linear coverage | **Exact `48/48` (`skipped=0`)** — `AttnResRouter` has zero `nn.Linear` layers, mounted strictly outside `self.blocks[0..7]` |
| `1.0000×` ZeRO-1 `[6]*8` uniform sharding | **Exact `[6]*8`** (`48,234,496` matrix params/rank) — `matrix_params` untouched |
| Parameter overhead | **Single packed FP32 `[Q, D] = [18, 2048]` tensor (`36,864` params = `+0.009%`, `144 KiB` [`147,456 B`])** |
| Optimizer routing | `Cautious-AdamW` `aux_norms` (`wd = 0.0`, `lr = aux_lr`, replicated FP32 outside ZeRO-1 BF16 gather); `_no_muon=True, _no_weight_decay=True` preserved across `_apply()` |
| DDP / A5-cpp / EMA / SWA / Fork | **1 contiguous FP32 parameter** (`0` bucket fragmentation, `0` unused params, `weights_only=True` & `strict=True` safe) |
| Existing 111 presets (`attnres_mode="none"`) | **Bitwise identical (`diff == 0.0`)** — `can_defer_l2` untouched when disabled |
| `K=3` multi-object overhead | **`+0.00 MB` VRAM, `+0.00 ms` compute** (trunk & `B_mid` are shared-RGB `[B, T, Hp, Wp, D]`) |
| Streaming eval (`eval_vos_streaming.py`) | **Day-1 compatible**, `+0 B` extra `ChunkCarryState` (depth-only attention, zero temporal leakage) |
| Original `nn.GroupNorm` / `use_devos_skip=False` | **100% preserved** |

---

## 2. Exact Mathematical Formulation

### 2.1 Forward Equations & Parameter-Free `RMSNorm` on Keys

Let $\mathcal{S}(q)$ denote the ordered list of $n_q = |\mathcal{S}(q)|$ active depth sources $\{\mathbf{v}_k \in \mathbb{R}^{M \times D}\}_{k \in \mathcal{S}(q)}$ visible to query $q \in \{0, \ldots, Q{-}1\}$ (defined explicitly by the incidence tables in §4, NOT by numeric `q > k`), and let $\mathbf{w}_q \in \mathbb{R}^D$ be the learned FP32 pseudo-query vector.

Following `arXiv:2603.15031` Eqs. (18)–(29), we use **parameter-free `RMSNorm`** ($\boldsymbol{\gamma} \equiv \mathbf{1}$, $\varepsilon = 10^{-6}$) on keys and raw (unnormalized) values:
$$r_{k,m} \coloneqq \operatorname{inv\_rms}(\mathbf{v}_{k,m}) = \left(\frac{1}{D}\sum_{c=1}^{D} v_{k,m,c}^2 + \varepsilon\right)^{-1/2} \in \mathbb{R}_{>0} \quad (\text{FP32, cached once on commit!})$$
$$\mathbf{k}_{k,m} = r_{k,m}\,\mathbf{v}_{k,m}, \qquad s_{q,k,m} = \mathbf{w}_q^\top \mathbf{k}_{k,m} = r_{k,m}\,(\mathbf{w}_q^\top \mathbf{v}_{k,m})$$
$$\alpha_{q,k,m} = \frac{\exp(s_{q,k,m} - \max_{j \in \mathcal{S}(q)} s_{q,j,m})}{\sum_{j \in \mathcal{S}(q)}\exp(s_{q,j,m} - \max_{j' \in \mathcal{S}(q)} s_{q,j',m})}, \qquad \mathbf{h}_{q,m} = \sum_{k \in \mathcal{S}(q)} \alpha_{q,k,m}\,\mathbf{v}_{k,m}$$
All inner products, $r_{k,m}$, logits $s_{q,k,m}$, softmax weights $\alpha_{q,k,m}$, and weighted sums accumulate strictly in **FP32**.

#### Why Parameter-Free Key `RMSNorm` ($\boldsymbol{\gamma} \equiv \mathbf{1}$) Over Learnable $\boldsymbol{\gamma}_q$
With learnable per-query $\boldsymbol{\gamma}_q \in \mathbb{R}^D$, $s_{q,k,m} = (\mathbf{w}_q \odot \boldsymbol{\gamma}_q)^\top (r_{k,m}\mathbf{v}_{k,m})$.
1. **Exact representational equivalence:** $\tilde{\mathbf{w}}_q \coloneqq \mathbf{w}_q \odot \boldsymbol{\gamma}_q$ spans the exact same $\mathbb{R}^D$ space as unconstrained $\mathbf{w}_q$ with $\boldsymbol{\gamma} \equiv \mathbf{1}$. (Step-1 updates match bit-exact; subsequent `CautiousAdamW` trajectories differ slightly only from removing the redundant quadratic coupling $\mathbf{w}_q \odot \boldsymbol{\gamma}_q$ where $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_q = 0$ at step 0.)
2. **Scalar key-norm factoring:** Because $r_{k,m}$ is a single FP32 scalar per `(source k, token m)`, it factors outside $\mathbf{w}_q^\top \mathbf{v}_{k,m}$. Computing `inv_rms[k, m]` and precomputed future logits `S[k, q, m]` **once** in `commit` eliminates all key `RMSNorm` reductions from every downstream Phase-1/Phase-2/backward pass!

### 2.2 Zero-Initialization (`w_q = 0`) & Mandatory Consumer Normalization (`[CARBON-ARCH-P0-1]`)
Setting $\mathbf{w}_q^{(0)} = \mathbf{0}$ for all $q \in \{0, \ldots, Q{-}1\}$ (`5-exp.tex:8`) gives $s_{q,k,m} = 0$ and exact uniform $\alpha_{q,k,m} = 1/n_q$ at step 0, with $\partial\mathbf{h}_q/\partial\mathbf{v}_k = \frac{1}{n_q}\mathbf{I}$ and $\partial\alpha/\partial\mathbf{v}_k = \mathbf{0}$.
- **Scale cancellation & `eps` precision note (`[AR-P1-8]`):** Every trunk consumer (`mixer.norm1`, `mlp.norm2`, `mid_corr_block.mid_q_norm`, `norm_f`) starts with `Pre-RMSNorm`, which absorbs the $1/n_q$ average factor up to effective $\varepsilon_{\text{eff}} = n_q^2 \varepsilon$ (negligible at $O(1)$ trunk activations since $18^2 \cdot 10^{-6} = 3.24\times 10^{-4} \ll 1$, relevant only if an activation falls to $O(10^{-3})$).
- **Mandatory `tap0` Normalization (`[CARBON-ARCH-P0-1]`):** In `SimpleFPNSkipDecoderV2` (`models.py:10834`), `tap_projs[0]` and `tap_projs[1]` are **bare `nn.Linear(2048, 256)` layers with NO `Pre-RMSNorm`**. Leaving `h_tap0` unnormalized while `tap1` uses `self.norm_f(h_tap1)` causes a verified **`12.74×` step-0 RMS collapse** (`3.003 -> 0.236` at $K=18$) and **`3.98×` weaker `w_tap0` gradients**. Therefore, **`h_tap0` MUST be normalized via parameter-free `F.rms_norm(h_tap0, (D,), eps=1e-6)`** (fused into the readout kernel at `0.00 ms` extra HBM):
  $$\text{taps} = \big[\operatorname{RMSNorm}_{\text{param-free}}(\mathbf{h}_{\text{tap0}}),\; \text{self.norm\_f}(\mathbf{h}_{\text{tap1}})\big]$$
  Verified on CPU (`#1085`): restores $\|\nabla w_{\text{tap1}}\| / \|\nabla w_{\text{tap0}}\| = 0.94\times$ (balanced) and removes raw source-norm gaming!

### 2.3 Exact Single-Pass Backward Equations (Verified FP64 `gradcheck <= 3.11e-15`)

Given upstream gradient $\mathbf{g}_{h_q, m} = \partial\mathcal{L}/\partial\mathbf{h}_{q,m}$, saved FP32 $(\alpha_{q,k,m}, r_{k,m}, s_{q,k,m})$, and consumer set $\mathcal{C}(k) = \{q : k \in \mathcal{S}(q)\}$:
1. **Softmax logit gradient** ($g_{s,q,k,m} \coloneqq \partial\mathcal{L}/\partial s_{q,k,m}$):
   $$u_{q,k,m} = \langle \mathbf{g}_{h_q,m},\, \mathbf{v}_{k,m} \rangle, \qquad D_{q,m} = \sum_{j \in \mathcal{S}(q)} \alpha_{q,j,m}\, u_{q,j,m} \quad (\text{computed strictly in FP32!})$$
   $$g_{s,q,k,m} = \alpha_{q,k,m}\,(u_{q,k,m} - D_{q,m})$$
   *(Note `[AR-P1-3]`: computing $D_{q,m}$ from BF16-rounded $\mathbf{h}_{q,m}$ introduces `0.0145` centering error; accumulate $D_{q,m} = \sum_j \alpha_{q,j,m}(\mathbf{g}_{h_q,m}\cdot \mathbf{v}_{j,m})$ in FP32!)*
2. **Exact key-RMSNorm Jacobian (CRITICAL: $r_{k,m}^2$, NEVER $r_{k,m}^3$! `[CARBON-KERN-P0-1 / AR-P0-1]`):**
   Because $s_{q,k,m} = r_{k,m}(\mathbf{w}_q^\top \mathbf{v}_{k,m})$ **already carries one factor of $r_{k,m}$**:
   $$\frac{\partial s_{q,k,m}}{\partial \mathbf{v}_{k,m}} = r_{k,m}\,\mathbf{w}_q - \frac{r_{k,m}^3}{D}\underbrace{(\mathbf{w}_q^\top \mathbf{v}_{k,m})}_{=\,s_{q,k,m}/r_{k,m}}\mathbf{v}_{k,m} = r_{k,m}\,\mathbf{w}_q - \mathbf{\frac{r_{k,m}^2}{D}}\,s_{q,k,m}\,\mathbf{v}_{k,m}$$
3. **Exact source gradient & deterministic query gradient:**
   $$\frac{\partial\mathcal{L}}{\partial \mathbf{v}_{k,m}} = \sum_{q \in \mathcal{C}(k)} \alpha_{q,k,m}\,\mathbf{g}_{h_q,m} \;+\; r_{k,m}\sum_{q \in \mathcal{C}(k)} g_{s,q,k,m}\,\mathbf{w}_q \;-\; \left(\frac{r_{k,m}^2}{D}\sum_{q \in \mathcal{C}(k)} g_{s,q,k,m}\,s_{q,k,m}\right)\mathbf{v}_{k,m}$$
   $$\frac{\partial\mathcal{L}}{\partial \mathbf{w}_q} = \sum_{m=1}^{M} \sum_{k \in \mathcal{S}(q)} \big(g_{s,q,k,m}\,r_{k,m}\big)\,\mathbf{v}_{k,m}$$
4. **Two-Phase Online-Softmax Merge Numerical Guards (`[AR-P1-3]`):**
   For single-partial Phase-2 merge $\mathbf{h} = (1 - \alpha_p)\mathbf{h}^{(1)} + \alpha_p \mathbf{p}$ with $\Delta = s_p - L^{(1)}$, $\alpha_p = \sigma(\Delta)$, $1 - \alpha_p = \sigma(-\Delta)$:
   - Save **both** $\alpha_p = \sigma(\Delta)$ AND $\text{one\_m\_a} = \sigma(-\Delta)$ (or $L^{(1)}$) in FP32 — NEVER reconstruct $1 - \alpha_p$ in backward (at $\Delta = +20$, FP32 `1.0 - sigmoid(20) == 0.0`, wiping out the entire history gradient while `sigmoid(-20) = 2.06e-9`!).
   - Propagate exact Phase-2 -> Phase-1 log-sum-exp adjoint $dL^{(1)} = -ds_p$, and when fusing consumer `Pre-RMSNorm` into Phase 2, include the outer consumer `rstd_h` factor (`dh = rstd_h * (w * dy - xhat * c)`).

---

## 3. Exact Integration into `CorrGDN2V3` (`SlimB`, `2H:2G:4A`)

### 3.1 Spatial-Only AttnRes (`Option P1`) + Standard Residual on `R = 8` Prefix Tokens
In `CorrGDN2V3` (`models.py:8348-8637`), `'H'` blocks (`0, 4`) operate **only** on the $L_{\text{tok}} = T H_p W_p$ spatial tokens (`regs` pass untouched), while `'G'` (`1, 5`) and `'A'` (`2, 3, 6, 7`) operate on `[regs, x_flat]` (`R = 8` prefix tokens: `4` `PromptAnchors` + `4` `Registers`).
- **Canonical Choice (`Option P1` — Gate-A Verified Clean):**
  - **`AttnRes` operates strictly on spatial tokens `[B, L_tok, D]`** ($M = B \cdot L_{\text{tok}}$: `32,768` at `512² T=8`, `65,536` at `512² T=16`, `51,200` at `640² T=8`, `18,432` at `384² T=8`, `8,192` at `256² T=8` — **`M % 128 == 0` across 100% of training grids!**).
  - **`R = 8` prefix tokens keep standard additive residuals** across `'G'` and `'A'` blocks (`regs = regs + mix_reg`; `regs = regs + mlp_reg`, plus `delta_prefix` from `TrunkMaskFeedbackV2`), eliminating zero-source softmax dilution of `t=0` `PromptAnchors` at `'H'` blocks!
  - Inside `'G'`/`'A'` blocks, the consumer kernel interleaves unnormalized `[regs, h_spatial]` directly into `[B, R + L_tok, D]` (`[CARBON-KERN-P2-1]`) for zero extra `torch.cat` copies.

### 3.2 Base Source `B_0` (`v_0`), `MidPointRequery` (`B_mid`), `v0_resid`, & `Recycled-Top2`
1. **Base Source (`k = 0`):** $\mathbf{b}_0 = \mathbf{v}_0 = \mathbf{x}_{\text{patch}} + \boldsymbol{\delta}_{\text{corr,in}}$ (`models.py:20280-20294`). Matches `arXiv:2603.15031` Eq. (28) ($\mathbf{b}_0 = \mathbf{h}_1$), feeds `blocks[0].mixer` directly (0 AttnRes overhead), and avoids `0.5/0.5` step-0 inflation of `gamma_in=0.1`.
2. **`MidPointRequery` (`self.mid_corr_block` after Block 3):**
   - **Input `h_mid`:** AttnRes query `w_mid` over all lower-half sources (`B_0..B_4` in `N=8`, `B_0..B_2` in `N=4`, `v_0, f_0..f_7` in `Full`).
   - **Output `delta_x` (`gamma_mid=0.05`):**
     - **Default (`attnres_mid_slot=True`):** committed to its **own dedicated source slot `B_mid` (`v_mid`)**, giving every upper-trunk sub-layer and both decoder taps independent softmax access to `AnchorCV2`/`MFBank`/`MotionGate` features.
     - **Scale Dilution Monitoring & Fold Ablation (`[CARBON-ARCH-P2-1]`):** Because `delta_x` starts at `tanh(0.05) ≈ 0.05`, a standalone slot gets weighted by `1/n` at step 0 (`~0.005` effective vs `0.05` in PreNorm). We therefore: (a) log mean $\alpha_{q,\text{mid}}$ and $\|\nabla\gamma_{\text{mid}}\|$ in `summary.json`, and (b) expose **`attnres_mid_slot=False`** (folding `delta_x` into the pre-mid completed block `B_last_lo = B_last_lo + delta_x`, reducing `S_max` by `1` to `9` [`N=8`] or `5` [`N=4`] while preserving `0.05` step-0 injection!) as a clean 1-flag ablation.
3. **`v0_resid`:** Block 2 (`first_a_idx = 2`) still exports `v0` after `wv(norm1(h_{2,\text{mix}}))` for ResFormer value blending in Blocks `3, 6, 7`. Keep `use_value_resid=True` for strict 1-var parity.
4. **`Recycled-Top2` (`use_recycled_top2=True`, `[AR-P1-6]`):**
   - When `do_recycle=True` before Block 6, `dx_recycle` is added to Block 6's mixer input `h_{6,\text{mix}} + dx_recycle` (keeping `S_max` and `Q` static).
   - **CRITICAL `dual_all` + `use_recycled_top2` Guard (`[AR-P1-6]`):** In `models.py:20483`, `_run_recycle_no_grad_pass1` starts from `taps_so_far` and appends `tap1`. When `attnres_tap_mode == "dual_all"`, `taps_so_far` is empty at Block 6! Therefore, `_run_recycle_no_grad_pass1` MUST receive the detached history sources `[b_0..b_{k-1}]`, run Blocks `6..7` under `no_grad`, and execute the 2-query readout to produce **both** `[rms_norm(h_tap0_r), self.norm_f(h_tap1_r)]` for `self.decoder` (or assert incompatible if a minimal stub doesn't pass history).

---

## 4. Exact Source-to-Query Incidence Tables (`N=4`, `N=8`, `Full N=16`, `Dual-Tap`)

Notation for `L_b = 8` (`2H:2G:4A`): Block $b \in \{0..7\}$ produces pure deltas $f_{2b}$ (Mixer) and $f_{2b+1}$ (MLP) with `drop_path` applied before slab write. **All 3 trunk modes share the exact same `Q = 18` packed query layout (`[18, 2048]` = `144 KiB` FP32):**
- `q = 0`: Block 0 MLP (note **`K = 1` singleton history `{B_0}` + partial `f_0`**, `[AR-P1-1]`!)
- `q = 1..6`: Blocks `1..3` `(mix, mlp)`
- `q = 7`: `MidPointRequery` input `h_mid`
- `q = 8..15`: Blocks `4..7` `(mix, mlp)`
- `q = 16, 17`: Decoder `(tap0, tap1)` — fixed tail rows across both `mid_and_final` and `dual_all`!

### 4.1 Explicit Source-to-Query Incidence Table — `Block AttnRes (N=8, S=2, attnres_block_layers=1)` (`S_max = 10` w/ `B_mid`, or `9` folded)

| Source Slot `k` | Definition | History Consumers `q` (Phase-1 Batched) | Local Partial `p` Consumer |
|---:|---|---|---|
| `k = 0` | `B_0 = x_patch + corr_delta` | `q = 0` *(K=1)*, `1..17` (all 18 queries!) | — |
| `k = 1` | `B_1 = f_0 + f_1` (`H0`) | `q = 1..17` | `P_1 = f_0` -> `q = 0` |
| `k = 2` | `B_2 = f_2 + f_3` (`G1`) | `q = 3..17` | `P_2 = f_2` -> `q = 2` |
| `k = 3` | `B_3 = f_4 + f_5` (`A2`) | `q = 5..17` | `P_3 = f_4` -> `q = 4` |
| `k = 4` | `B_4 = f_6 + f_7` (`A3`) | `q = 7..17` | `P_4 = f_6` -> `q = 6` |
| `k = 5` | `B_mid = delta_x` *(if `mid_slot=True`)* | `q = 8..17` (`16` at mid or end) | — |
| `k = 6` | `B_5 = f_8 + f_9` (`H4`) | `q = 10..15, 17` *(+ `16` if `dual_all`)* | `P_5 = f_8` -> `q = 9` |
| `k = 7` | `B_6 = f_10 + f_11` (`G5`) | `q = 12..15, 17` *(+ `16` if `dual_all`)* | `P_6 = f_10` -> `q = 11` |
| `k = 8` | `B_7 = f_12 + f_13` (`A6`) | `q = 14, 15, 17` *(+ `16` if `dual_all`)* | `P_7 = f_12` -> `q = 13` |
| `k = 9` | `B_8 = f_14 + f_15` (`A7`) | `q = 17` *(+ `16` if `dual_all`)* | `P_8 = f_14` -> `q = 15` |

### 4.2 Explicit Source-to-Query Incidence Table — `Block AttnRes (N=4, S=4, attnres_block_layers=2)` (`S_max = 6` w/ `B_mid`, or `5` folded)

Groups pairs of VOS blocks cleanly at natural hybrid boundaries: `{H0,G1}`, `{A2,A3}`, `Mid`, `{H4,G5}`, `{A6,A7}` (`4×` Phase-1 read amortization per macro-block!):

| Source Slot `k` | Definition | History Consumers `q` (Phase-1 Batched) | Evolving Partial `P` Consumers (Single-`p` Binary Merge!) |
|---:|---|---|---|
| `k = 0` | `B_0 = x_patch + corr_delta` | `q = 0..17` (all 18 queries!) | — |
| `k = 1` | `B_1 = f_0 + f_1 + f_2 + f_3` (`H0+G1`) | `q = 3..17` | `f_0 -> q=0`; `f_0..f_1 -> q=1`; `f_0..f_2 -> q=2` |
| `k = 2` | `B_2 = f_4 + f_5 + f_6 + f_7` (`A2+A3`) | `q = 7..17` | `f_4 -> q=4`; `f_4..f_5 -> q=5`; `f_4..f_6 -> q=6` |
| `k = 3` | `B_mid = delta_x` *(if `mid_slot=True`)* | `q = 8..17` | — |
| `k = 4` | `B_3 = f_8 + f_9 + f_10 + f_11` (`H4+G5`) | `q = 12..15, 17` *(+ `16` if `dual_all`)* | `f_8 -> q=9`; `f_8..f_9 -> q=10`; `f_8..f_10 -> q=11` |
| `k = 5` | `B_4 = f_12 + f_13 + f_14 + f_15` (`A6+A7`) | `q = 17` *(+ `16` if `dual_all`)* | `f_12 -> q=13`; `f_12..f_13 -> q=14`; `f_12..f_14 -> q=15` |

### 4.3 Explicit Source-to-Query Incidence Table — `Full AttnRes (N=16, S=1)` (`S_max = 18`, Locked `S_sched = 2`)

**CRITICAL Gate-A Lock (`[CARBON-KERN-P1-1 / AR-P1-1]`):** In `Full AttnRes`, every sub-layer output $f_l$ is a distinct softmax key/value. Using `S_sched = 4` with a single summed partial changes FP64 output by `0.268246`! We therefore lock **`S_sched = 2`** (1 VOS block = `[f_mix, f_mlp]`):
- Sub-layer 0 (`mix`, query `q = 2b - 1` for $b \ge 1$) is pure Phase 1 over all preceding sources `k = 0..n_b - 1`.
- Sub-layer 1 (`mlp`, query `q = 2b`) shares the EXACT SAME Phase-1 pass over `k = 0..n_b - 1` and performs a **single-source Phase-2 binary merge** with `p = f_{2b}` (`Kernel 3/4` reused **100% unchanged!**), then commits `f_{2b}` and `f_{2b+1}` as **two separate sources**!
- *(Explicit incidence fix `[AR-P1-1]`):* Slot `k = 1` (`f_0`) is consumed by `q = 0` (Phase-2 local `p`) and `q = 1..17` (Phase-1 history); in general, for block $b \in \{0..3\}$: `f_{2b}` sits at slot `k = 2b + 1` (local `p` for `q = 2b`, history for `q > 2b` and `q = 16, 17`) and `f_{2b+1}` sits at slot `k = 2b + 2` (history for `q >= 2b + 1` and `q = 16, 17`); `v_mid` sits at slot `k = 9` (history for `q = 8..17`); for block $b \in \{4..7\}$: `f_{2b}` sits at `k = 2b + 2` (local `p` for `q = 2b + 1`, history for `q > 2b + 1`, `17`, and `16` if `dual_all`) and `f_{2b+1}` sits at `k = 2b + 3` (history for `q >= 2b + 2`, `17`, and `16` if `dual_all`).

### 4.4 Honest Memory & Logical HBM Accounting (`512² T=8`, `M = 32,768`, `134.2 MB / BF16 slab`)

| Variant | `S_max` | `Q` | Params (`FP32`) | Fwd History (`512² T=8`) | Live `dh^(1)` BWD (`512² T=8`) | Total Saved `S`/`alpha`/`r` | Logical HBM Slabs (`Fwd / Bwd`)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Block N=4, S=4`** (`mid_slot=True`) | `6` | `18` | `144 KiB` | `0.81 GB` | `+1.34 GB` | `~10.5 MB` | `75 / 132` (`10.1 / 17.7 GB`) |
| **`Block N=8, S=2`** (`mid_slot=True`) | `10` | `18` | `144 KiB` | `1.34 GB` | `+1.34 GB` | `~16.6 MB` | `97 / 160` (`13.0 / 21.5 GB`) |
| **`Full N=16, S=1`** (`S_sched=2`) | `18` | `18` | `144 KiB` | `2.42 GB` | `+2.42 GB` | `~26.0 MB` | `~170 / 335` (`22.8 / 45.0 GB`) |
| **`tap_only`** (`Q=2` diagnostic) | `10` | `2` | `16 KiB` | `1.34 GB` | `+0.27 GB` | `~3.9 MB` | `12 / 40` (`1.6 / 5.4 GB`) |

*\*Logical HBM slab totals follow Astra 6.2's independent accounting (`[AR-P1-4]`); actual wall-clock latency is measured on GPU 0–7 against `SlimB` baseline (`97.9 ms` `512² T=8`, `35.4 GB` VRAM / `268.6 GiB` B300) without assuming unverified `direct_copy` credits.*

---

## 5. Reference PyTorch Specification & Gate-A Verified Autograd / Consumer Contract

### 5.1 `AttnResRouter` Module (FP32-Locked Queries, `_apply()` Tag Preservation)

```python
class AttnResRouter(nn.Module):
    """Packed depth-wise Attention Residuals router (arXiv:2603.15031), mounted outside `self.blocks`.

    - Single contiguous `[Q, D]` FP32 zero-initialized query matrix (`_no_weight_decay=True`, `_no_muon=True`).
    - Stays FP32 even if `.to(dtype=torch.bfloat16)` is called (`[AR-P2-1]`).
    - Parameter-free RMSNorm on keys (`k_i = v_i * inv_rms_i`, `eps=1e-6`) with cached FP32 `inv_rms`.
    """

    def __init__(
        self,
        num_queries: int,
        d_model: int,
        *,
        mode: Literal["block", "full", "tap_only"] = "full",
        block_layers: int = 1,
        tap_mode: Literal["mid_and_final", "dual_all"] = "mid_and_final",
        use_mid_slot: bool = True,
        eps: float = 1e-6,
        lr_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.d_model = int(d_model)
        self.mode = str(mode)
        self.block_layers = max(1, int(block_layers))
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
        # Preserve FP32 precision & optimizer metadata across `.to(device)` / `.to(dtype)`.
        res = super()._apply(fn, recurse=recurse)
        if self.queries.dtype != torch.float32:
            with torch.no_grad():
                self.queries.data = self.queries.data.float()
        self._retag_params()
        return res

    @staticmethod
    def depth_attn_ref(
        sources: Sequence[torch.Tensor],
        w_q: torch.Tensor,
        *,
        eps: float = 1e-6,
        inv_rms_list: Sequence[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact FP32/FP64 reference AttnRes aggregation for one query `w_q [D]` over `n` sources `[M, D]`."""
        out_dtype = sources[0].dtype
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        V = torch.stack([s.to(dtype=acc_dtype) for s in sources], dim=0)  # [n, M, D]
        r = (
            torch.stack([ir.to(dtype=acc_dtype) for ir in inv_rms_list], dim=0)
            if inv_rms_list is not None
            else torch.rsqrt(V.square().mean(dim=-1) + eps)
        )
        w = w_q.to(dtype=acc_dtype)
        logits = torch.einsum("d,nmd->nm", w, V) * r
        alpha = torch.softmax(logits, dim=0)
        return torch.einsum("nm,nmd->md", alpha, V).to(dtype=out_dtype)
```

### 5.2 Gate-A Verified 3-Op Autograd Ownership & Consumer Integration (`[AR-P0-2 / CARBON-KERN-P0-2 / CARBON-ARCH-P1-1]`)

1. **Zero In-Place Slab Aliasing — Explicit 3-Op VJP Contract (CPU FP64 `gradcheck` verified `<= 2.67e-15`):**
   - Never mutate `slab[k] = ...` inside a `custom_op` (avoids PyTorch version-counter crashes & AOTAutograd clones).
   - **Op 1 — `commit(a, c, W_future) -> (b, r, S)`:** fuses `b = a + c` (or direct `b = a`), computes FP32 `r = inv_rms(b)`, and precomputes FP32 logits `S[q, m] = r[m] * (W_future[q] · b[m])` for all $q \in \mathcal{C}(k)$. Owns `dS -> (dW_future, db_key)` using **`r^2 / D`**.
   - **Op 2 — `gather(b_0..b_{K-1}, S_0..S_{K-1}) -> (h1, L1)`:** supports **`K = 1..18`** (explicitly including `K = 1` for Block 0 MLP!). Owns value adjoint `sum_q alpha_{qk} dh1_q` and `dS_{qk} = alpha_{qk}(dh1_q · b_k - D1_q + dL1_q)` (with `D1_q` computed in FP32).
   - **Op 3 — `merge(h1, L1, p, w_p) -> h` (or fused consumer `(h_sum, rstd)`):** saves both `alpha_p` and `one_m_a` (`sigmoid(-Δ)`), owns `(dh1, dL1=-ds_p, dp, dw_p)` with **`r_p^2 / D`** and outer consumer `rstd_h`.
   - **Eager Trunk 1-Pass Zero-RMW Backward:** Because `regional_compile.py:13` keeps `blocks[0..7]` eager, the eager trunk threads a tiny `[1]` `chain_tok` topological spine through an `AttnResTape` (`b_k.detach()` in `gather`, clearing `tape.p1_grads` at `k == 0` for `retain_graph`/`gradcheck`) so `commit_k.backward` runs `_attnres_source_gather_bwd_kernel` **once per source `k`** (`0` `InputBuffer::add` RMWs!). Under `torch.compiler.is_compiling()`, dispatches cleanly to pure-functional fixed-arity `register_autograd` ops.
2. **Exact `VOSHybridBlock` Consumer Integration (Preserving 100% Gluon NVFP4 & S15 FP8 SDPA!):**
   - **Mixer (`forward_mixer_delta`):** Kernel 2 emits interleaved unnormalized `[regs, h_spatial]` (`[B, R + L_tok, D]`) for `'G'`/`'A'` blocks (`[CARBON-KERN-P2-1]`) or `h_spatial` for `'H'` blocks, entering existing `_run_norm1_qkv_pending(..., pending_res=None)` — preserving `fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8` (`'A'`), `fused_add_rmsnorm_shared_qkv_nvfp4` (`'H'`/`'G'`), `S15` cuDNN FP8 SDPA, Gluon `GDN2`, and `NVFP4 wo`!
   - **MLP (`forward_mlp_delta`, `[CARBON-ARCH-P1-1 / AR-P1-2]`):** Do **NOT** call non-existent `fused_rmsnorm_nvfp4_relu2_mlp` or `fused_add_rmsnorm_nvfp4_relu2_mlp(residual=None)`! Instead, integrate directly with `nvfp4_mlp.py`'s Wave-6 two-stage pipeline (`nvfp4_mlp.py:2057, 2120, 2985`):
     - Stage 1 (Kernel 3): fuses Phase-2 merge + `Pre-RMSNorm2` statistics (`(h_mlp, rstd_h)` + `regs_mid` prepend for `'G'`/`'A'`).
     - Stage 2: existing `_rmsnorm_nvfp4_single_load_128x128_kernel` (reading `(h_mlp, rstd_h, norm2.weight)`) -> `_NVFP4GluonReLU2MLPFn` (`use_gluon_fwd=True, use_gluon_bwd=True, save_hpre_fp8=True`) — zero double-normalization, zero `+268 MB/site` round-trip, and full BF16 cooldown fallback!

---

## 6. Parameter Partitioning, Optimizer, `K=3`, & Composition Verification

1. **`partition_vos_model` & `Cautious-AdamW` (`models.py:21854-22084`, `optimizers/common.py:930-985`):**
   - Verified on live meta builds (`#1086`): `self.attn_res.queries` (`[18, 2048]`, FP32, outside `self.blocks`) keeps **`48/48` MXFP8 (`skipped=0`)** and **`[6]*8` ZeRO-1 (`1.0000×`)**, routes to `aux_no_wd -> aux_norms` (`lr = aux_lr = 0.0011`, `wd = 0.0`), stays replicated FP32 outside ZeRO-1 BF16 matrix gather, and matches Kimi 436M's effective logit step product `D * lr` within `12%` (`2.25` vs `2.57`, `#1085`).
   - `wd = 0.0` is mandatory so weight decay never pulls $\mathbf{w}_q \to 0$ (collapsing learned depth weights back to $1/n$).
2. **`K=3` Multi-Object & `S8-Win2-Ring` / `IC2` Composition:**
   - `B_0` and `B_mid` aggregate across $K$ into shared-RGB `[B, T, Hp, Wp, D]` before the trunk (`models.py:20290, 18855`), and `tap_projs` run `1×` before decoder `B*K` expansion (`models.py:10833`) -> **`+0.00 MB` VRAM and `+0.00 ms` compute at `K=3`**.
   - Both `S8-Win2-Ring` (`g10b_4`, `62.91%` Pri MS-640) and `IC2` (`g10b_2`, `58.58%` Pri EMA / `80.55%` Cust MS-640) live 100% inside `SimpleFPNSkipDecoderV2` (`s=8`/`s=4`), composing orthogonally with trunk AttnRes.

---

## 7. Exact `VOSModelConfig` Knobs, 1-Var Presets, & Screening Plan

### 7.1 `VOSModelConfig` Fields (Backward-Compatible Defaults)
```python
    # Gen 11 — Attention Residuals (arXiv:2603.15031)
    attnres_mode: Literal["none", "block", "full", "tap_only"] = "none"
    attnres_block_layers: int = 1  # 1 -> N=8 (S=2); 2 -> N=4 (S=4) when attnres_mode=="block"
    attnres_tap_mode: Literal["mid_and_final", "dual_all"] = "mid_and_final"
    attnres_mid_slot: bool = True  # True -> dedicated B_mid/v_mid slot; False -> fold into pre-mid block
    attnres_lr_scale: float = 1.0
```
When `attnres_mode == "none"` (all `111` existing presets): `self.attn_res = None`, exact `0.0` bitwise diff.

### 7.2 Gen 11 1-Var Presets (`VOS_PRESETS: 111 → 116`, Built by Dict-Merge on `GEN10B_SLIMB_BASE_PRESET` + Debug Twins)

| Preset Name (Official ~398.5–400.9M) | Debug Twin | Base | Bundle Diff | `S_max` | `Q` | Role in Sweep |
|---|---|---|---|---:|---:|---|
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_n4_2048_l8` | `debug_..._attnres_n4` | `SlimB` | `attnres_mode="block", attnres_block_layers=2, attnres_tap_mode="mid_and_final"` | `6` | `18` | **Fastest 1-var control:** Block `N=4, S=4` (`4×` Phase-1 amort.) vs `g10b_1` |
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_blk_2048_l8` | `debug_..._attnres_blk` | `SlimB` | `attnres_mode="block", attnres_block_layers=1, attnres_tap_mode="mid_and_final"` | `10` | `18` | **Paper-matched 1-var control:** Block `N=8, S=2` + `B_mid` vs `g10b_1` |
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_full_dualtap_2048_l8` | `debug_..._attnres_full_dualtap` | `SlimB` | `attnres_mode="full", attnres_tap_mode="dual_all"` | `18` | `18` | **Primary 1-var bet:** Full `N=16, S_sched=2` + all-depth Dual-Tap (`[rms_norm(tap0), norm_f(tap1)]`) |
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_s8win2_attnres_full_dualtap_2048_l8` | `debug_..._s8win2_attnres_full_dualtap` | `SlimB` | `s8win2` + `attnres_mode="full", attnres_tap_mode="dual_all"` | `18` | `18` | **Winner composition #1:** `g10b_4` (`62.91%` Pri MS-640) + Full AttnRes Dual-Tap |
| `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_attnres_full_dualtap_2048_l8` | `debug_..._ic2_attnres_full_dualtap` | `SlimB` | `ic2` + `attnres_mode="full", attnres_tap_mode="dual_all"` | `18` | `18` | **Winner composition #2:** `g10b_2` (`58.58%` EMA / `80.55%` Cust) + Full AttnRes Dual-Tap |

*(Debug twins use `L_b = 4`, `Q = 10` [`2*4 - 1 = 7` trunk + `1` mid + `2` taps], exercising `MidPointRequery` at `mid_requery_idx = 1`, `K=1` singleton history at Block 0 MLP, and all 3 modes!)*

### 7.3 Screening Protocol, Telemetry, & Phase-2 Depth Probe
1. **Strict 1-Var Screen (`600.0 s` on `8× B300`, `v9_noleak`):** Identical `g10b_1`/`g10b_2`/`g10b_4` Horizon-Law optimizer hyperparameters (adjust WD only if measured `512²` step time shifts `> 3%`). Log per-query softmax entropy $H(\alpha_q)$, embedding persistence $\alpha_{q,0}$, mid-requery weight $\alpha_{q,\text{mid}}$, and $\|\nabla\gamma_{\text{mid}}\|$ in `summary.json`.
2. **Optional Phase-2 Depth-Reallocation Probe (`5-exp.tex` §5.4.1, `[AR-P2-3]`):** Only *after* 1-var AttnRes clears `+0.25 pp` at `L_b = 8`, test deeper/narrower `L_b = 12` (`3×HGAA`): **`D = 1664, d_ff = 6400, kernel_groups = 128`** (`400.02M` [`400,020,007`] params, `72` matrices = `[9]*8` `1.0000×` ZeRO-1 — note `kernel_groups=128` is mandatory because `1664 % 256 != 0` at `hyena_nd.py:11129`!).

---

## 8. Mandatory Verification & Unit-Test Invariants (Pre-Training Gate)

Before any 8-GPU AttnRes screen, `tests/test_attnres_vos.py` must pass all 9 checks:
1. **Non-AttnRes invariance:** `attnres_mode="none"` gives bitwise `diff == 0.0` vs pre-AttnRes `SlimB`.
2. **Step-0 zero-init & balanced tap grads (`[CARBON-ARCH-P0-1]`):** at `queries == 0`, exact uniform $\alpha_{q,k} = 1/n_q$ (`< 1e-6`), `rms_norm(h_tap0)` gives balanced $\|\nabla w_{\text{tap1}}\|/\|\nabla w_{\text{tap0}}\| \in [0.7, 1.4]$, and `0` unused params (`18/18` rows get non-zero finite grads).
3. **FP64 `gradcheck` (`<= 1e-12`) & Triton parity:** exact `r^2/D` backward verified on random, `W=0`, exact-zero source, `1e-8` source, `p=0`, `K=1` singleton, `Δ=+20` sigmoid saturation (`one_m_a > 0`), `Block N=4, N=8`, and `Full S_sched=2`; Triton matches FP32 reference (`cos > 0.99999`, deterministic bitwise-identical `dV`/`dW`, `0` spills, `SMEM <= 99 KiB`).
4. **Eager tape (`retain_graph=True` / double backward) & `torch.compile(fullgraph=True)`:** both eager `AttnResTape` (`chain_tok`, `p1_grads` cleared at `k==0`) and compiled functional fallback pass `0` graph breaks & `0` stale grads.
5. **Meta routing on all 6 official presets:** `~398.5–401M` params, `48/48` MXFP8 (`skipped=0`), `1.0000×` ZeRO-1 `[6]*8`, `attn_res.queries` FP32 in `aux_norms` (`wd=0.0`, `lr=aux_lr`), orig `nn.GroupNorm`, `0` `RMSNorm2D`, unique `state_dict` keys.
6. **Multi-resolution & cooldown:** eager + `apply_regional_compile(..., fullgraph=True)` + `eval_eager_guard` pass on `256²`, `384²`, `512²`, `640²`, `384×512`, `T=1/8/16`, and `FP8 -> BF16` cooldown (`set_fp8_enabled(m, False)`).
7. **`K=3` multi-object:** `slimb_hprefp8_mo_idbank_k3` + `Full AttnRes` runs `K=3` train (`p_k1_drop`, object-specific `p_mid` & `aux[0..1]`, `0` unused params) and `K=1` eval cleanly.
8. **`dual_all` + `use_recycled_top2` (`[AR-P1-6]`):** verifies pass-1 recycle produces both taps cleanly (or clean config guard).
9. **Fork save/resume (`weights_only=True, strict=True`):** `attn_res.queries` round-trips cleanly alongside `export_s15_state`/`restore_s15_state`.
