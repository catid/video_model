# Gen 11 Engineering Implementation Spec: `DRM-Bank`, `NoPE ReID-SlotAttn`, `Chunk-State-Carry`, `CLA-AsymKV`, & `MixRes-ToMe`

**Author:** `mixer-researcher` (CPU-Only Architecture & Systems Spec — `#950`)
**Date:** 2026-11-30
**Target Stack:** `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e/GPU, `NCCL_NVLS_ENABLE=0`), `CorrHyena4DV3` (`~400M`, `2H:2G:4A`, `d_model=2048, d_ff=7680, L=8`), `Gen 10A/10B` (`DiscMFTriton` + `ObjPtrCrossAttnMid` + `MemQualityHead` + `S8RecMemBlock` + `MultiObjIDBank K=3`).
**Upstream Anchors Audited Line-by-Line:**
- Roadmap: `docs/gen11_frontier_vos_speed_arch_scan.md` (`#921`), `docs/gen10b_sub90ms_and_k3_speed_dissection.md` (`#934`)
- Live Codebase: `src/second_opt/vos/{models.py,hier_rec_mem_triton.py,attention_3d.py,gdn2.py,sprint_vos.py,regional_compile.py,loss_kernels_q4.py,train_vos.py}`

---

## 0. Hard System Invariants & Summary Matrix

Every component specified in this document is engineered to satisfy **100%** of the `second_opt` Gen 10/11 hardware and training contracts with zero regressions:

1. **100% From-Scratch:** Zero pretrained weights or teachers (no SAM 2/2.1, DINOv2/v3, SigLIP); zero banned datasets.
2. **Tier-1 Matrix / MXFP8 / ZeRO-1 Purity:**
   - `G11-R1` (`DRM-Bank`), `G11-R2` (`NoPE ReID-SlotAttn`), `G11-R3` (`Chunk-State-Carry`), and `G11-S1` (`MixRes-ToMe`) add **`0` Tier-1 trunk matrices** — preserving exact **`48/48` MXFP8** and exact **`1.0000×` ZeRO-1 `[6]*8`** sharding (`partition_vos_model()`).
   - `G11-S2` (`CLA-AsymKV`) provides BOTH a **Stage-1 Zero-GQA path** (`44/44` `[6,6,6,6,5,5,5,5]` `1.09×` with native `H_kv=16` `S15` FP8 SDPA) AND a **Stage-2 `40/40` `1.0000×` ZeRO-1 (`[5]*8`) path** (`S15-GQA-2:1` packed `W_kv`).
3. **Hardware Kernel Hygiene (`walnut`):** Strictly **`0` register spills**, **`SMEM <= 99 KiB`**, **`0.0` exact bitwise determinism** (zero floating-point `atomic_add`), public `second_opt::*` `@torch.library.custom_op` + `register_fake` + `AutocastCUDA` (NEVER `Library("second_opt", "DEF")`, `gb300_*`, `types.MethodType`, or `RMSNorm2D`).
4. **Norm & Tag Hygiene:** Strictly original `nn.GroupNorm` on all 2D convs; `_TokenRMSNorm` / `nn.LayerNorm` on token streams; 100% `_no_weight_decay=True, _no_muon=True` tag survival across `.to()` via `_apply()` + `_retag_no_wd_params()`.
5. **`DDP(static_graph=True)` & Multi-Object Invariance:**
   - Exact `0` unused grads on `K=1`, `T=1`, Step-0 zero-init, all-occluded clips, AND both `Chunk 0` / `Chunk 1` phases of `Chunk-State-Carry` (via explicit `0.0 * param` autograd anchors).
   - Bit-near-exact (`< 1e-5`) **`K=1 (valid=[T])` == padded `K=3 (valid=[T, F, F])`** invariance and exact slot permutation equivariance (`[0, 1, 2] -> [2, 0, 1]`).
   - Full `torch.compile(..., fullgraph=True)` compatibility inside `regional_compile.py`'s submodule-split `mid_corr_block.*` loop (`0` SymPy `RecursionError` — NO `t_idx.clamp(...)` fancy indexing!).

### Master Engineering Budget Table (`512² B=4 T=8`, `8× B300`, `sm_103`)

> [!IMPORTANT]
> **Verification status (errata pass, 2026-11-30 11:57Z):** All latency deltas, param counts, and spill/SMEM figures in this spec are **design projections, not measurements**: nothing here has been built or benchmarked yet. The codebase line references were checked against live source. Corrections made in this pass: (1) `M % 128` alignment claims for `512² T=8/T=16` were wrong. `17,344` and `32,448` are `% 64 == 0` but `% 128 == 64`. That is not a blocker, since the live dense shape `M = 32,800` is only `% 32 == 0`. (2) `L_kv = 2824` is **not** in the base `STATIC_FP8_SDPA_ASYM_KV_LS`. It is only added conditionally (`attention_3d.py:2894`, `eff_allow_t8`). (3) The `CLA` gradient hook `dk_ext/dv_ext` is fed by `grad_k_ret` from a `return_kv=True` producer (`attention_3d.py:5268`), and the returned K/V are **BF16 post-prep**, not FP8. Sharing FP8 `(k_fp8, v_fp8, qkv_sc)` directly (Option 1A) needs new code. (4) cuDNN FP8 SDPA GQA support is **unverified**. It comes from `#934`, not from a test.

| Spec Section | Component | Mount Path (`Phase`) | Added Params | Tier-1 (`ZeRO-1`) | Est. Latency Delta (projected; `K=1` / `K=3`) | Register Spills / SMEM (target) | Key Codebase Catch Solved |
|---|---|---|---:|---|---:|---|---|
| **§1 (`G11-R1`)** | **`DRM-Bank`** (`M_neg=12`, `D=128`) | `mid_corr_block.drm_bank` (Phase 2) | `+0.21M` | `48/48` (`1.0000×`) | **`+0.42 ms`** / `+0.68 ms` | `0` / `<= 16 KiB` | Causal online absent-frame harvester with deterministic `(score, -n)` NMS & zero-atomic scatter bwd |
| **§2 (`G11-R2`)** | **`NoPE ReID-SlotAttn`** (`P=4` + `r_trig`) | `mid_corr_block.reid_slot_attn` (Phase 2) | `+0.38M` | `48/48` (`1.0000×`) | **`+0.52 ms`** / `+0.95 ms` | `0` (Inductor fused) | `r_trig(t)` suppresses `SAMURAIMotionGate` + `AdjCorr` + `S8` flow-warp veto on post-absence jumps |
| **§3 (`G11-R3`)** | **Sequential-Step `Chunk-State-Carry`** (`T_eff=16–24`) | `CorrHyena4DV3` + `train_vos.py` | `+16` scalars | `48/48` (`1.0000×`) | **`+0.28 ms`** / `+0.40 ms` | `0` (`< 24 MB` state) | **Catch A:** `GDN2` `bidirectional=True` MUST carry ONLY `:nf` forward heads (never `nf:` bwd `t=0` state!) |
| **§4 (`G11-S2`)** | **`CLA-AsymKV`** (`A2→A3, A6→A7`) | `VOSHybridBlock` + `attention_3d.py` | `-16.8M` (`+0.52M` opt ΔV) | `44/44` (Stg1) / **`40/40` (`1.0000×`)** (Stg2) | **`-1.85 ms`** (Stg1) / **`-2.75 ms`** (Stg2) | `0` (`S15` native) | **Catch B:** Existing `external_kv` (`attention_3d.py:7460`) bypasses `S15` FP8 SDPA! Reuse `dk_ext/dv_ext` (`L4869`)! |
| **§5 (`G11-S1`)** | **Prompt-Protected `MixRes-ToMe`** (`k_full=72`, `L_mix=4,336`) | `mixres_tome.py` + `CorrHyena4DV3` | `+0.01M` (`MixResFuse`) | `48/48` or `40/40` (`1.0000×`) | **`-8.5 ms`** (`K=1`) / **`-9.5 ms`** (`K=3`) | `0` / `<= 32 KiB` | **Catch C:** Register `4336/6760/8112` in `STATIC_FP8_SDPA_TRAIN_LS` (`attention_3d.py:1624`) + variable `N_0/N_rest` in `GDN2`! |

---

## 1. `G11-R1`: Multi-Modal Hard-Negative Distractor Memory Bank (`DRM-Bank`, `+0.42 ms`)

### 1.1 Architectural Objective & Exact Placement
- **Problem Solved:** `DiscMFTriton` (`hier_rec_mem_triton.py:1588`) compresses negative appearance into a **single linear normal** $w_{\text{cur}} \in \mathbb{R}^{64}$ (cannot reject multiple visually distinct crowd distractors), while `ObjPtrCrossAttnMid` (`L1792`) stores **only positive foreground pointers**. During occlusion (`28.3%` of `SA-V`), background lookalikes spike `AnchorCV2` and hijack tracking.
- **Mount Point:** `MidTrunkDualCorrBlockV4.drm_bank: DRMBankMid` (`models.py`), executed immediately **after** `mem_quality` and `disc_mf` (so `pred_occ` and `p_mid_k` are available!) and **before** `trunk_fb`.
- **Submodule-Split Compile (`regional_compile.py:2271`):** Add `"drm_bank"` to the `mid_corr_block.*` submodule compile tuple (`fullgraph=True`, opaque `second_opt::drm_bank_scan_fwd/bwd`).

### 1.2 Exact Mathematical Formulation & Shapes
Inputs per clip (`B`, `T`, `Hp=32`, `Wp=32`, `N = Hp*Wp = 1024`, `K ∈ {1, 3}`):
- `x_norm`: `[B, T, Hp, Wp, D]` (shared trunk RMSNorm'd features, projected **ONCE (`1×`)** across `K`!)
- `prompt_masks_k`: `[B, K, H, W]` (permanent `t=0` GT prompt masks)
- `p_mid_k`: `[B, K, T, Hp, Wp]` (mid-trunk mask probabilities; `t=0` replaced by exact downsampled `m0_s16`)
- `s_anchor_k`: `[B, K, T, Hp, Wp]` (anchor foreground cosine similarity map from `AnchorCV2` or `DiscMF` `s_anc`, detached for mining only!)
- `q_occ_k`: `[B, K, T]` (calibrated visibility probability `sigmoid(pred_occ)` from `MemQualityHead`, or `conf` fallback; detached for slot-selection routing)
- `valid_objects`: `[B, K]` bool

**Step 1 — Shared Appearance Key Projection (`1×` across `K`):**
$$\hat{\phi} = \text{L2Norm}\big(\text{TokenRMSNorm}(W_{\text{drm}} \, x_{\text{norm}})\big) \in \mathbb{R}^{B \times T \times N \times D_d}, \qquad D_d = 128$$
*(Single `nn.Linear(2048, 128, bias=False)` -> `262,144` params, `0.04 ms`! Shared across all `K` objects.)*

**Step 2 — Immutable `t=0` Foreground Core Prototype & Hard-Negative Candidate Masks (`[B, K, T, N]`):**
1. Downsample `prompt_masks_k` to `m0_s16 [B, K, Hp, Wp]` (`_downsample_prompt_mask`), mask by `valid_f`.
2. Compute `t=0` L2-normalized FG anchor prototype:
   $$\hat{\mu}_{\text{fg},0}^{(b,k)} = \text{L2Norm}\!\left(\frac{\sum_n m_{0}(n)\,\hat{\phi}_0(n)}{\max(\sum_n m_{0}(n), 10^{-4})}\right) \in \mathbb{R}^{B \times K \times D_d}$$
3. **Foreground-Exclusion Safety Halo (3×3 dilation):**
   $$m_{\text{dil}}(t) = \text{MaxPool2d}_{3\times 3}\!\big(m_{\text{fg}}(t)\big), \qquad \text{bg\_excl}(t, n) = \mathbb{I}\!\big[m_{\text{dil}}(t, n) < 0.20\big]$$
   where `m_fg[:, :, 0] = m0_s16` and `m_fg[:, :, 1:] = p_mid_k[:, :, 1:].detach()`.
4. **3×3 Local-Max NMS Peak Mask (Compiled Pure PyTorch, `0.02 ms`):**
   - For `t=0`, score every background pixel by $u_0(n) = \langle \hat{\phi}_0(n), \hat{\mu}_{\text{fg},0} \rangle$ masked by `bg_excl(0, n)` (plus `0.15 * other_2d(0, n)` when `K > 1` so competing valid siblings are prioritized!).
   - For `t = 1..T-2`, score every pixel by $u_t(n) = \langle \hat{\phi}_t(n), \hat{\mu}_{\text{fg},0} \rangle$ (pure appearance anchor similarity, completely invariant to motion drift!).
   - Deterministic `3×3` NMS with tiny coordinate tie-breaker $\epsilon_n = -10^{-6} \cdot (n / N)$ so equal pixels break ties **bit-deterministically** by lowest `n`:
     $$\text{is\_peak}(t, n) = \big(u_t(n) + \epsilon_n == \text{MaxPool2d}_{3\times 3}(u_t + \epsilon)(n)\big)$$
5. **Dual-Regime Per-Frame Candidate Pre-Extraction (Eliminates Sorting Inside Triton!):**
   - **Slots `0..3` (`M_perm = 4` Permanent `t=0` Lookalikes):** Select top-`4` pixels `n_0^{(0..3)}` from `u_0` where `is_peak(0) & bg_excl(0) & (u_0 > 0.15)`. When `K > 1`, reserve up to `min(K-1, 2)` of the 4 slots for the exact `t=0` FG prototypes of *other valid* objects (`j != k`, `valid_b[b, j] == True`), preserving **bit-exact `K=1 == padded K=3`** because padded invalid slots have `valid_b[b, j] == False`!
   - **Slots `4..11` (`M_dyn = 8` Causal Online FIFO Harvester, `M_neg = 4 + 8 = 12`):** For each `t = 1..T-2` (strictly causal: written *after* frame `t` readout, visible to `t+1..T-1`!):
     - **Absent/Occluded Regime (`q_occ(t) < 0.45`):** Harvest top-`2` NMS peaks `n_t^{(0,1)}` from `u_t` with safety guard `u_t(n) < 0.88` (prevents harvesting a genuinely un-occluded exact target match if `q_occ` briefly under-predicts!).
     - **Visible Regime (`q_occ(t) >= 0.45`):** Harvest top-`1` NMS peak `n_t^{(0)}` strictly outside `m_dil(t)` (`bg_excl(t, n) == True`) with `u_t(n) > 0.20`.
     - **Redundancy Guard (Cosine De-Duplication):** Before appending candidate key $\hat{k}_{\text{cand}}$ into FIFO ring `4..11`, check $\max_{j \in \text{valid}(D_{<t})} \langle \hat{k}_{\text{cand}}, \hat{d}_j \rangle < 0.92$; if already represented in the bank, skip write (prevents 1 persistent background distractor from flooding all 8 FIFO slots!).
   - **Why Pre-Extracting Top-`4` Candidates/Frame in Compiled PyTorch Makes the Triton Kernel Ultra-Fast (`0.22 ms`, `0` Spills!):**
     - Compiled PyTorch extracts `cand_idx [B, K, T, 4] (int32)` and `cand_valid [B, K, T, 4] (uint8)` via `torch.topk(..., k=4)` on `[B, K, T, N]` (`0.05 ms` parallel across all `B*K*T`!).
     - Then `second_opt::drm_bank_scan_fwd` only walks `T=8` frames × `<= 4` candidates to maintain the `12`-slot de-duplicated causal bank AND computes the exact `[N, 12]` cosine readout in **1 single coalesced pass**!

**Step 3 — Causal Readout, Margin, & Residual Injection:**
At frame `t = 0`: strictly zero (`s_drm = 0, m_drm = 0` — strictly causal!).
At frame `t = 1..T-1`, given active causal bank $D_{<t} = \{\hat{d}_j\}_{j=0}^{11}$ (`valid_mask` $v_j \in \{0, 1\}$):
$$s_{\text{fg}}(t, n) = \langle \hat{\phi}_t(n), \hat{\mu}_{\text{fg},0} \rangle, \qquad s_{\text{drm}}(t, n) = \max_{j:\, v_j = 1} \langle \hat{\phi}_t(n), \hat{d}_j \rangle \quad (\text{or } 0 \text{ if } \sum v_j = 0)$$
$$m_{\text{drm}}(t, n) = s_{\text{fg}}(t, n) - s_{\text{drm}}(t, n)$$
- **3-Channel Spatial Map (`[B, K, T, 3, Hp, Wp]`):**
  $$F_{\text{drm}} = \text{stack}\big[s_{\text{drm}},\; m_{\text{drm}},\; \sigma(4.0 \cdot m_{\text{drm}})\big] \cdot \mathbb{I}[t > 0 \land \text{has\_fg}_0 \land \text{valid}_{b,k}]$$
  Projected through original **`nn.GroupNorm`** 2D conv head (`Conv2d(3, 32, k=3, p=1, bias=False) -> nn.GroupNorm(8, 32) -> GELU -> Conv2d(32, 128, k=1, bias=False)`) scaled by `tanh(drm_out_gamma)` (zero-init!) and linearly lifted to trunk via `drm_to_trunk = nn.Linear(128, D, bias=False)` (Phase 2).
- **2 Scalar Cues for `OccHead-v2` / `MemQualityHead` (`cues #15–#16`, `[B, K, T]`):**
  - `drm_margin_max = m_drm.max(dim=-1).values` (peak margin of the best target match over all 12 distractors!)
  - `drm_margin_p95 = m_drm.topk(k=51, dim=-1).values[:, :, :, -1]` (exact `95th` percentile over `N=1024`, `0.01 ms`, compiled!)
- **Auxiliary Hard-Negative Contrastive Loss (`L_drm`, `0.0 ms` eval, `lambda_drm = 0.08`):**
  - Computed inside `VOSLossQ4` / `VOSMultiObjLossQ4` on `t >= 1` valid frames:
    $$\mathcal{L}_{\text{drm}} = \frac{1}{|V_{\text{abs}}|} \sum_{(b,k,t) \in V_{\text{abs}}} \text{softplus}\!\Big(6.0 \cdot \big(\max_n m_{\text{drm}}(t, n) + 0.15\big)\Big) + \frac{1}{|V_{\text{vis}}|} \sum_{(b,k,t) \in V_{\text{vis}}} \text{softplus}\!\Big(6.0 \cdot \big(0.25 - \bar{m}_{\text{drm}}^{\text{gt\_fg}}(t)\big)\Big)$$
    where $\bar{m}_{\text{drm}}^{\text{gt\_fg}}(t)$ is the GT-foreground-masked mean of $m_{\text{drm}}(t, \cdot)$.

### 1.3 Pure-Triton `0`-Spill Kernel Blueprint (`second_opt::drm_bank_scan_fwd/bwd`)

**Kernel 1 — `_drm_bank_build_and_read_fwd_kernel` (`grid = (B * K,)`, `BLOCK_N = 128`, `D_D = 128`, `num_warps = 8`):**
- Maintains `bank [12, 128]` in a `[B*K, 12, 128]` scratch buffer (L1-resident: `6 KB` per CTA!) so register footprint stays **`< 96` regs/thread (`0` spills guaranteed!)** and **`SMEM <= 8 KiB`**!
- Even cleaner — split into **2 ultra-clean kernels** to saturate **all 148 B300 SMs**:
  1. **`_drm_bank_update_meta_kernel`** (`grid = (B * K,)`, `num_warps = 4`, `D_D = 128`):
     - Walks `t = 0..T-1` ONLY over the `<= 4` pre-extracted candidate keys per frame (`8 × 4 = 32` dot products of length `128` total — executes in **`~0.015 ms`**, `regs ~ 64`, **`0` spills**!).
     - Applies the `cos < 0.92` de-duplication guard & FIFO pointer `write_ptr = 4 + ((write_ptr - 4 + 1) % 8)`!
     - Writes out `bank_keys [B, K, T, 12, D_D]` (snapshot of causal bank $D_{<t}$ before frame `t`'s write — `4*3*8*12*128*2 B = 295 KB` BF16!), `bank_valid [B, K, T, 12] (uint8)`, and `bank_src_tn [B, K, 12, 2] (int32)` (storing exact `(t_src, n_src)` provenance for exact analytical backward into `phi`!).
  2. **`_drm_bank_read_fwd_kernel`** (`grid = (B * K * T, cdiv(N, 128))` = **`32×8 = 256` CTAs (`K=1`) / `768` CTAs (`K=3`)**!, `BLOCK_N = 128`, `M_NEG = 12`, `D_D = 128`, `num_warps = 4`):
     - Each CTA loads `phi_tile [128, 128]` (`32 KB` BF16 -> fp32) ONCE, computes `s_fg [128]` against `mu_fg0 [128]`, loops `for j in tl.static_range(12):` loading `d_j [128]` (`512 B` L1 hit!) and tracking `(max_val, argmax_j)` with strict deterministic `<` tie-breaking (`s_j > max_val`, preserving lowest `j`).
     - Writes `s_fg [B, K, T, N]`, `s_drm [B, K, T, N]`, and `argmax_j [B, K, T, N] (int8)`.
     - **Timing:** `256` CTAs streaming `4 MB` (`K=1`) / `12 MB` (`K=3`) on 8 TB/s HBM3e = **`0.045 ms` (`K=1`) / `0.075 ms` (`K=3`)**, `regs ~ 88`, **`0` spills**, `SMEM = 4 KiB`!
  3. **Exact Zero-Atomic Backward (`_drm_bank_read_bwd_q_kernel` + `_drm_bank_read_bwd_k_kernel`):**
     - **Query grad `dphi_q` (`grid = (B * T, cdiv(N, 64))` = `512` CTAs, `num_warps = 4`):** Loops `k in range(K)`, accumulates `ds_fg * mu_fg0 + ds_drm * d_{argmax_j}` directly into `dphi [B, T, N, D_D]` — **ZERO atomics, `0` spills, `~0.04 ms`!**
     - **Bank-key grad `d_bank` (`grid = (B * K, 12)` = `48` CTAs @ `K=1` / `144` @ `K=3`, `BLOCK_N = 128`, `num_warps = 4`):** Each CTA owns ONE `(b, k, slot j)` and loops over `t = t_src+1 .. T-1` and `n0 in range(0, N, 128)` accumulating `tl.sum(where(argmax_j == j, ds_drm, 0.0)[:, None] * phi_tile, axis=0)` into `d_bank_key [B, K, 12, D_D]` — **ZERO atomics, `0` spills, `~0.06 ms`!**
     - **Exact Deterministic Provenance Scatter into `dphi` (`_drm_bank_scatter_dkey_kernel`, `grid = (B, T)`, `num_warps = 4`):** Since at most `K * 12 <= 36` bank slots exist per clip `(b)`, a tiny deterministic kernel (or PyTorch `index_add_`? NO — avoid non-deterministic CUDA `index_add_`! Use a 20-line deterministic Triton kernel iterating `k=0..K-1, j=0..11` when `t_src == t`!) adds `d_bank_key[b, k, j]` into `dphi[b, t, n_src]` with **`0.0` exact bitwise determinism** (`~0.015 ms`!)!
     - **Anchor `d_mu_fg0` grad** flows through standard differentiable `m0_s16` pool in PyTorch (`0.01 ms`).

### 1.4 Parameter Count, Optimizer Partitioning, & Invariants
| Submodule / Parameter | Shape | Params | Optimizer Group | `_no_weight_decay` / `_no_muon` |
|---|---|---:|---|---|
| `drm_proj.weight` | `[128, 2048]` | `262,144` | Phase-2 `aux_decay` (or `aux_conv`) | `False` / `True` *(Phase-2, NOT Tier-1!)* |
| `drm_norm.weight` | `[128]` | `128` | `aux_no_wd` | `True` / `True` |
| `drm_out_proj.0.weight` (`Conv2d 3→32 k=3`) | `[32, 3, 3, 3]` | `864` | Phase-2 `aux_decay` | `False` / `True` |
| `drm_out_proj.1.{weight,bias}` (`nn.GroupNorm(8,32)`) | `[32] × 2` | `64` | `aux_no_wd` | `True` / `True` |
| `drm_out_proj.3.weight` (`Conv2d 32→128 k=1`) | `[128, 32, 1, 1]` | `4,096` | Phase-2 `aux_decay` | `False` / `True` |
| `drm_to_trunk.weight` (`MidCorrBlock`) | `[2048, 128]` | `262,144` | Phase-2 `aux_decay` | `False` / `True` |
| `drm_out_gamma`, `drm_temp_log` | `[] × 2` | `2` | `aux_no_wd` | `True` / `True` |
| **Total (`DRM-Bank` + `drm_to_trunk`)** | — | **`0.53M`** *(or `0.27M` if `D_d=64`)* | **0 Tier-1 matrices (`48/48` intact!)** | `_apply()` re-tagged! |

- **`DDP(static_graph=True)` Safety:** Append `0.0 * (self.drm_out_gamma + self.drm_temp_log + phi.sum())` into `feat_2d` when `torch.is_grad_enabled()`.
- **`K=1 == padded K=3` Exactness:** Sibling slot reservation checks `valid_b[b, j] & (j != k)`, so when `valid = [T, F, F]`, zero sibling slots are reserved and all 4 `t=0` slots execute identical top-4 background NMS as `K=1` (`max_abs < 1e-5`).

---

## 2. `G11-R2`: Post-Occlusion Triggered `NoPE ReID-SlotAttn` + Local-Veto Switch (`+0.52 ms`)

### 2.1 Architectural Objective & Exact Placement
- **Problem Solved:** After `1–4` absent frames (at `stride=43..63` on `SA-V`/`LVOS_v2`), objects routinely reappear **`150–350 px` away** and in partial view (head/wheel/torso only). Every spatial-locality module (`SAMURAIMotionGate`, `AdjCorr`, `S8RecMem` flow-warp) assumes proximity to `t-1` and actively suppresses the true re-detection!
- **Mount Point:** `MidTrunkDualCorrBlockV4.reid_slot_attn: NoPEReIDSlotAttnMid` (`models.py`), compiled as `mid_corr_block.reid_slot_attn` (`fullgraph=True`, zero custom CUDA needed — Inductor fuses every tiny `[1024, 5]` matmul/softmax into `2` Blackwell Triton kernels!).

### 2.2 Exact Mathematical Formulation & Shapes
Inputs:
- `mid_readout_k`: `[B, K, T, 256, Hp, Wp]` (or shared `f16_shared [B, T, 256, Hp, Wp]` + `m0_s16`, `p_mid_k`)
- `f16_shared`: `[B, T, 256, Hp, Wp]` (already projected `1×` by `MidTrunkDualCorrBlockV3.shared_f16_proj` at `models.py:18677` — **ZERO extra `2048→256` projection!**)
- `q_score_k`: `[B, K, T]` (`pred_iou * sigmoid(pred_occ)` from `MemQualityHead`, detached for causal state tracking)
- `c_adj`: `[B, T]` (mean adjacent-frame correspondence confidence from `AdjacentFrameCostVolume`, `0..1`, broadcast across `K`)
- `valid_objects`: `[B, K]` bool

**Step 1 — `P = 4` Pose/Part Immutable Re-ID Prototype Bank (`[B, K, T, 5, 128]`):**
Project `f16_shared` **ONCE (`1×` across `K`)** into Re-ID space:
$$U = \text{TokenRMSNorm}(W_{\text{reid\_in}} \, f_{16,\text{shared}}) \in \mathbb{R}^{B \times T \times N \times 128}$$
*(Strictly **ZERO 2D-RoPE, ZERO `(x, y)` coordinate concat, ZERO spatial positional embeddings** — pure appearance!)*

Construct `P = 4` object prototypes + `1` learned `[ABSENT_DUSTBIN]` slot `d_abs ∈ R^{128}`:
1. **Slot `0` (`t=0` Core Prototype):** Area-weighted mean of `U[:, 0]` under `m0_s16`.
2. **Slots `1, 2` (`t=0` Spatially-Diverse 2-Part Prototypes — Zero Python Loops, Deterministic!):**
   - Compute `t=0` mask centroid $(\bar{x}_0, \bar{y}_0)$ and principal spatial axis via closed-form `2×2` covariance eigenvector of `m0_s16` on normalized coordinates `(xx, yy)` (analytical `atan2(2*cov_xy, cov_xx - cov_yy) / 2` — **100% differentiable, `0` eigendecomposition calls, `fullgraph=True`!**).
   - Project `m0_s16` coordinates onto the principal axis: $s_{\text{axis}}(n) = (x_n - \bar{x}_0)\cos\theta + (y_n - \bar{y}_0)\sin\theta$.
   - Split mask smoothly into two complementary part weights:
     $$w_{\text{part1}}(n) = m_0(n)\,\sigma(8.0 \cdot s_{\text{axis}}(n)), \qquad w_{\text{part2}}(n) = m_0(n)\,\sigma(-8.0 \cdot s_{\text{axis}}(n))$$
   - Pool `U[:, 0]` with `w_part1` (Slot `1`) and `w_part2` (Slot `2`)! Guarantees distinct head/tail or upper/lower part prototypes even on rotated/elongated objects, and gracefully falls back to Slot `0` if `a_0` is a single pixel!
3. **Slot `3` (Strictly Causal Highest-Quality Mid-Clip Pose Prototype at frame `t`):**
   - At frame `t`, select the strictly past frame $t^* = \arg\max_{\tau < t} \big(q_{\text{score}}(\tau) - 10^{-5}\tau\big)$ among frames with $q_{\text{score}}(\tau) > 0.80$ (vectorized via `[T, T]` causal lower-triangular mask `t_k < t_q` — exact same pattern as `ObjPtrCrossAttnMid:2146` with zero `clamp()` SymPy blowup!).
   - If any past frame satisfies $q_{\text{score}} > 0.80$, Slot `3` at frame `t` = mask-weighted pool of `U[:, t^*]` under `p_mid_k[:, :, t^*]`; otherwise Slot `3` equals Slot `0` (`valid_slot3 = True` always so softmax denominator is smooth!).
4. **Slot `4` (`[ABSENT_DUSTBIN]`):** Learned `nn.Parameter(torch.randn(1, 1, 1, 1, 128) * 0.02)` (`_no_weight_decay=True, _no_muon=True`), allowing absent frames to route attention cleanly to dustbin instead of forcing a false foreground peak!

**Step 2 — Strictly `NoPE` Global Cross-Attention (`1024 × 5` + `5 × 1024`, `H=4, d_h=32`, `+0.32 ms`):**
Using our exact zero-copy explicit Tensor-Core pattern proven in `ObjPtrCrossAttnMid` (`hier_rec_mem_triton.py:1989-2009`, `5.8×` faster than bool-mask SDPA!):
1. **Pixel-to-Slot Appearance Matching (`[BK, H=4, T*N, 5]`):**
   $$A_{p\to s} = \text{softmax}_{\text{slot}}\!\left(\frac{Q_p(U) \, K_s(S_{\text{reid}})^\top}{\sqrt{32}}\right) \in [0, 1]^{B \times K \times 4 \times T \times N \times 5}$$
   - **Global Re-ID Foreground Map:** $p_{\text{reid}}(t, n) = \text{mean}_{h}\!\big(1 - A_{p\to s}[h, t, n, \text{slot}=4]\big) \in [0, 1]^{B \times K \times T \times H_p \times W_p}$
   - **Dustbin Absence Probability:** $p_{\text{abs}}^{\text{reid}}(t) = 1 - \max_n p_{\text{reid}}(t, n) \in [0, 1]^{B \times K \times T}$ (fed as **cue `#17`** into `OccHead-v2` / `MemQualityHead`!)
   - **Attended Re-ID Feature:** $Y_{\text{reid}} = W_{\text{out}}\big(A_{p\to s} V_s(S_{\text{reid}})\big) \in \mathbb{R}^{B \times K \times T \times N \times 256}$ (masked to `0` at `t=0` and on invalid slots!).
2. **Slot-to-Pixel Global Context Refresh (`5 × 1024`, `0.06 ms`):** Optional lightweight reverse cross-attn (or pooled `p_reid`-weighted residual) updates `reid_summary_k [B, K, T, 256]` for `TrunkMaskFeedbackV2`.

**Step 3 — Causal Post-Occlusion Mode Switch `r_trig(t)` & Automatic Local-Veto Suppression (`+0.04 ms`):**
Compute causal absence age $\text{age}_{t-1} \in [0, 4]$ **without Python loops** (vectorized over `T`):
- Define `is_vis_past = (q_score_k.detach() >= 0.45)` with `is_vis_past[:, :, 0] = True` (`t=0` GT prompt is visible!).
- For each `t >= 1`, find last visible frame index `last_vis_t[t] = max_{tau < t, is_vis_past[tau]} tau` via `((t_k + 1) * (causal_past & is_vis_past.unsqueeze(2))).argmax(dim=-1)`.
- Then $\text{age}_{t-1} = \min(t - 1 - \text{last\_vis\_t}[t],\, 4)$ (equals `0` if `t-1` was visible, `1` if `t-1` was absent, `2` if `t-1, t-2` were absent, ..., capped at `4`; and `0` at `t=0`!).
- Compute the learned causal reappearance trigger:
  $$r_{\text{trig}}(t) = \sigma\!\Big(a_r \cdot (1 - q_{t-1}) + b_r \cdot \text{age}_{t-1} + c_r \cdot (1 - c_{\text{adj}}(t)) + d_r\Big) \cdot \mathbb{I}[t > 0 \land \text{valid}_{b,k}]$$
  - **Initialization (`Step-0 safe!`):** `a_r = 1.5, b_r = 0.6, c_r = 1.0, d_r = -2.2` (so on normal visible tracking frames $q_{t-1} \approx 0.9, \text{age}=0, c_{\text{adj}} \approx 0.9 \Rightarrow r_{\text{trig}} \approx 0.11$, while immediately after absence $q_{t-1} \approx 0.1, \text{age} \ge 1 \Rightarrow r_{\text{trig}} \approx 0.65\text{–}0.92$!).
  - **Zero-Init Residual Modulation Gate `reid_veto_gate` (init `0.0`) & `gamma_reid` (init `0.0`):**
    Let $\eta_{\text{veto}}(t) = \tanh(\text{reid\_veto\_gate})_+ \cdot r_{\text{trig}}(t) \in [0, 1]$ (`Step-0 = 0.0` -> exact identity at init!):
    1. **`SAMURAIMotionGate` (`models.py:17496`):** Scale motion log-prior `log_g` by `(1.0 - eta_veto(t))`!
    2. **`AdjacentFrameCostVolume` (`models.py:15752`):** Scale `e_adj_s` contribution into `mid_corr_block` by `(1.0 - 0.5 * eta_veto(t))`!
    3. **`S8RecMemBlock` (`hier_rec_mem_triton.py:3183`):** Pass `reid_r_trig [B, K, T]` into `S8RecMemBlock.forward` and scale `delta_warp` & `warped_p_s8` cue by `(1.0 - eta_veto(t))`!
    4. **Re-ID Trunk Injection:** Inject `tanh(gamma_reid) * (1.0 + r_trig(t)) * ptr_to_trunk(Y_reid)` into `delta_x_bk` (reusing `mid_corr_block.reid_to_trunk` or `mid_readout_k`!).

**Step 4 — `1.75×` Reappearance-Boosted Loss Weighting (`L_reapp_boost`, `0.0 ms` inference!):**
Inside `VOSLossQ4` & `VOSMultiObjLossQ4` (`loss_kernels_q4.py`), compute exact causal ground-truth reappearance mask (matching `metrics.py:820` bit-for-bit):
```python
# present_btk: [B, T, K] bool (gt foreground area > 0.5)
absent_before = (~present_btk).to(torch.int32).cumsum(dim=1) > 0
seen_absent_prev = F.pad(absent_before[:, :-1], (0, 0, 1, 0), value=False)
is_reapp = present_btk & seen_absent_prev  # [B, T, K] bool; strictly False at t=0
frame_w_eff = frame_w * torch.where(is_reapp, 1.75, 1.0)
```
Multiply per-frame mask CE + Lovász/Dice weight by `frame_w_eff` (normalized by mean weight so LR/grad-norm scale stays `1.00×` invariant!).

### 2.3 Parameter Count & Optimizer Partitioning (`NoPE ReID-SlotAttn`)
- `W_reid_in` (`256→128`): `32,768`; `Q_p, K_s, V_s` (`128→128` × 3): `49,152`; `W_out` (`128→256`): `32,768`; `reid_to_trunk` (`256→2048` if mounted directly, or `0` if fused into `mid_readout_k` before existing `ptr_to_trunk` — **recommended: fuse into `mid_readout_k` before `ptr_to_trunk`, saving `0.52M` params & `0.12 ms`!**); `reid_map_conv` (`Conv2d(2, 32, 3) + GN(8,32) + GELU + Conv2d(32, 128, 1)`): `4,736`; `slot_ffn` (`128→256→128`): `65,536`.
- **Total Added Params:** **`~0.19M`** (when fused into `mid_readout_k`) or **`~0.38M`** (with standalone projection). **`0` Tier-1 matrices (`48/48` MXFP8 & `1.0000×` ZeRO-1 intact!).**
- **No-WD / No-Muon Tags (`_retag_no_wd_params`):** `d_abs`, `a_r, b_r, c_r, d_r`, `reid_veto_gate`, `gamma_reid`, `reid_norm.weight`, `GN.{weight,bias}`.
- **`DDP(static_graph=True)` Anchor:** `0.0 * (d_abs.sum() + a_r + b_r + c_r + d_r + reid_veto_gate + gamma_reid)` added to `readout_out` when `torch.is_grad_enabled()`.

---

## 3. `G11-R3`: Sequential-Step `Chunk-State-Carry` (`T_eff = 16–24` at `T=8` Speed & VRAM, `+0.28 ms`)

### 3.1 Core Concept: Zero-Wasted-FLOP Truncated-BPTT Across `T=8` Chunks
Running `T=16` natively inside `FA3D` **quadruples** SDPA FLOPs (`L_q: 8200 → 16392`) and forces `B: 4 → 2`. **Sequential-Step `Chunk-State-Carry`** instead splits each `T=16` (or `T=24`) clip from `train_manifest_v10_t16_longsav.json` into `C = 2` (or `3`) consecutive `T=8` supervised optimizer steps:
- **Step `s` (`chunk_idx = 0`, `frames[:, 0:8]` + GT `prompt_mask[:, :, 0]`):** Full normal `T=8` forward + backward + optimizer update, exporting detached `O(1)` streaming state bundle `Σ_7` (`< 24 MB/GPU`!).
- **Step `s+1` (`chunk_idx = 1`, `frames[:, 8:16]` + detached `Σ_7`, NO `t=0` RGB frame in `FA3D`!):** Full supervised `T=8` forward + backward + optimizer update initialized from `Σ_7`! Every memory module (`GDN2`, `DiscMF`, `ObjPtrBank`, `DRM-Bank`, `ReID-SlotAttn`, `S8-GLM`, `AnchorCV2`) must track and re-identify objects across `t=8..15` using **ONLY** the carried `O(1)` memory state `Σ_7`!
- **Compute Waste:** **`0.0%`** (every forward pass is a supervised optimizer step at full `B=4, T=8` `80–100 ms` speed!), **0 extra VRAM**, and exact 1:1 parity with long-video streaming inference!

### 3.2 Exact `ChunkCarryState` Dataclass (`< 24 MB/GPU` at `B=4, K=3`)
```python
@dataclass
class ChunkCarryState:
    # 1. Immutable t=0 Prompt Anchor Bundle (persisted across ALL chunks c = 1, 2, ...!)
    phi0_in: torch.Tensor              # [B, Hp, Wp, c_in] BF16 (0.75 MB) — AnchorCVIn t=0 key
    phi0_mid: torch.Tensor             # [B, Hp, Wp, c_mid] BF16 (1.50 MB) — AnchorCVMid t=0 key
    m0_s16: torch.Tensor               # [B, K, Hp, Wp] FP32 (0.05 MB)
    m0_s8: torch.Tensor                # [B, K, H8, W8] FP32 (0.20 MB)
    valid_objects: torch.Tensor        # [B, K] bool
    id_perm: torch.Tensor | None       # [B, K] int64 (exact same IDBank slot assignment across chunks!)

    # 2. GDN2 Forward-Only Recurrent State (CRITICAL CATCH A: ONLY [:nf] forward heads!)
    gdn2_states: dict[int, torch.Tensor]   # blk_idx -> [B, nf, D_h, D_h] FP32 (2 blks × 4×8×128×128×4 = 4.0 MB)
    gdn2_theta: dict[int, torch.Tensor]    # blk_idx -> [B, nf, D_h//2] FP32 (optional GDN2-M3 phase carry)

    # 3. DiscMFTriton State (0.02 MB total!)
    discmf_w0: torch.Tensor            # [B, K, D_p] FP32 (immutable t=0 anchor hyperplane)
    discmf_b0: torch.Tensor            # [B, K] FP32
    discmf_inv_var: torch.Tensor       # [B, K, D_p] FP32 (immutable t=0 diagonal Ridge-LDA inv_var)
    discmf_w_cur: torch.Tensor         # [B, K, D_p] FP32 (state at t=T-1)
    discmf_b_cur: torch.Tensor         # [B, K] FP32
    discmf_has_both0: torch.Tensor     # [B, K] bool

    # 4. ObjPtrBank + DRM-Bank + ReID-SlotAttn Compact Banks (< 0.4 MB total!)
    obj_ptr_state: ObjPtrStreamState   # [B, K, 1+16, 256] BF16 (already defined at hier_rec_mem_triton.py:1781!)
    drm_bank_keys: torch.Tensor        # [B, K, 12, D_d] BF16 (slots 0..3 perm t=0 + slots 4..11 FIFO)
    drm_bank_valid: torch.Tensor       # [B, K, 12] uint8
    drm_write_ptr: torch.Tensor        # [B, K] int32
    drm_mu_fg0: torch.Tensor           # [B, K, D_d] FP32
    reid_slots_t0: torch.Tensor        # [B, K, 3, 128] BF16 (immutable core + 2 part prototypes!)
    reid_best_slot: torch.Tensor       # [B, K, 128] BF16 (best mid-clip pose prototype so far)
    reid_best_q: torch.Tensor          # [B, K] FP32
    last_q_score: torch.Tensor         # [B, K] FP32 (drives r_trig at chunk-1 t=0!)
    last_vis_age: torch.Tensor         # [B, K] int32 (0..4, drives r_trig at chunk-1 t=0!)

    # 5. S8-RecMem O(1) GLM State + Previous Mask for Flow-Warp (0.30 MB!)
    s8_M0: torch.Tensor                # [B, K, H_g, D_g, D_g] FP32 (immutable t=0 anchor)
    s8_Z0: torch.Tensor                # [B, K, H_g, D_g] FP32
    s8_M_cur: torch.Tensor             # [B, K, H_g, D_g, D_g] FP32 (state at t=T-1)
    s8_Z_cur: torch.Tensor             # [B, K, H_g, D_g] FP32
    s8_prev_p: torch.Tensor            # [B, K, H8, W8] FP32 (last frame prob for chunk-1 t=0 warp)

    # 6. Prefix Anchor Token Carry (for TrunkMaskFeedbackV2 & FA3D prefix registers!)
    carry_prefix: torch.Tensor | None  # [B, R, D] BF16 (0.13 MB)
```
**Total GPU Memory of `ChunkCarryState`:** **`~7.0 MB` (`0.0026%` of B300 HBM3e!)** — strictly detached (`t.detach()` on every leaf before storing!).

### 3.3 CRITICAL CODEBASE CATCHES & EXACT KERNEL EXTENSIONS

1. **Catch A (`gdn2.py:6527-6552` — Bidirectional `GDN2` Forward-Only Carry!):**
   - `FrameChunkGatedDeltaNet2` (`gdn2.py:6594`) ALREADY supports `init_state` and `return_state=True`.
   - **HOWEVER**, when `self.bidirectional == True` (`nf = n_fwd_heads = 8`, `H = 16`), `S_final[:, nf:]` is the backward scan's final state **at `t = 0`**, NOT at `t = T-1`!
   - **Exact Rule:**
     - On export: save `S_carry = S_final[:, :nf].detach()` (`[B, nf, D, D]`).
     - On Chunk `c >= 1` import: pad backward heads with zeros `S_in = torch.cat([S_carry, S_carry.new_zeros(B, H - nf, D, D)], dim=1)`.
     - Scale carried state cleanly by `torch.sigmoid(self.carry_gdn_logit)` (init `2.0` -> `0.88`, `_no_weight_decay=True, _no_muon=True`) and pass into `eff_init = s_pre + scale * S_in` (`gdn2.py:6535`).
     - **Important:** When `chunk_idx >= 1`, `GDN2` `t=0` of Chunk 1 is **NOT** the GT prompt frame! So `pin_t0_vis` (`gdn2.py:2713`) MUST be `False` on `chunk_idx >= 1` (driven by live `occ_logit_mid` instead of forced `1.0`!).

2. **Exact `DiscMFTriton` & `S8-GLM` Carry Extension (`+10` lines per kernel, `0` spills!):**
   - **`_discmf_causal_scan_fwd/bwd_kernel` (`hier_rec_mem_triton.py:352`):**
     - Add `USE_INIT_STATE: tl.constexpr` (`False` on Chunk 0 / eval `c=0`; `True` on Chunk `c >= 1` — just 2 Triton specializations, `0` runtime branches!).
     - When `USE_INIT_STATE == True`: skip the `t=0` LDA + 2-step Huber imprint block completely! Load `(w0, b0, inv_var, w_cur, b_cur, has_both0)` from `init_state` and run the **exact same online causal loop for `t = 0..T-1`** (note: `t=0` of Chunk 1 IS a real propagated frame that reads `s_cur, s_anc` from `w_cur, w0` AND updates `w_cur`!).
     - Export `(w_cur_end, b_cur_end)` after `t = T-1` (requires running the final `t = T-1` update when `return_state=True`, costing only `0.02 ms`!).
   - **`_s8_glm_scan_fwd/bwd_kernel` (`hier_rec_mem_triton.py:2490`):**
     - Add `USE_INIT_STATE: tl.constexpr`: when `True`, load `(M0, Z0, M_cur, Z_cur)` from `init_state` and run causal read+update over `t = 0..T-1` (`M_cur` updates on `t = T-1` too when `return_state=True`).

3. **Exact `AnchorCVIn` / `AnchorCVMid` (`models.py:15520`) Carry Hook:**
   - On `chunk_idx >= 1`, `t=0` of Chunk 1 is frame `8` (NO GT prompt on frame `8`!).
   - Pass `external_anchor=(phi0_in, m0_s16)` into `AnchorCVIn` and `(phi0_mid, m0_s16)` into `AnchorCVMid`: all `T=8` frames (`t=8..15`) correlate against the **immutable detached `t=0` key `phi0` and GT mask `m0_s16`** (`0` extra FLOPs, exact same `[B, T, N, N]` matmul!).
   - **Prompt Patchify on Chunk 1 (`models.py:7547`):** On `chunk_idx >= 1`, pass `prompt_mask = zeros_like(pm0)` into `PatchEmbed` so ALL `8` frames use `prop_frame_emb` (never leaking a fake mask onto frame `8`!), while `prompt_proj` still gets a `0.0 * prompt_proj.weight.sum()` anchor for `DDP(static_graph=True)`!

4. **Exact `DDP(static_graph=True)` & Multi-Rank Synchronization Contract (`train_vos.py`):**
   - **Lockstep Rank Phase:** All 8 ranks MUST execute the same `chunk_idx ∈ {0, 1}` on the same global `step`! Sample `T=16` clips from the dataloader in pairs: on even steps (`step % 2 == 0` with `use_carry_step = True`), split the fetched `T=16` batch into `(chunk0 = batch[:, :8], chunk1 = batch[:, 8:16])`, run Chunk 0 with `return_carry_state=True` (saving `Σ_7` in a tiny step-local slot), and on the next odd step (`step % 2 == 1`), consume the cached `chunk1` + `Σ_7` with `carry_state=Σ_7`!
   - **Static-Graph Zero-Unused-Param Guarantee:** Because `chunk_idx=0` does not use `carry_gdn_logit` / `carry_prefix_proj` and `chunk_idx=1` does not use `t=0` `prompt_frame_emb` / `prompt_proj` / `prompt_s4`, attach explicit `0.0 * param.sum()` anchors inside `CorrHyena4DV3.forward` whenever `self.training` is True (exact same pattern verified in `test_gen10_multiobj_mem.py` for `Recycled-Top2`!).
   - **Compilation Purity (`0` Dynamo Recompiles):** Keep `carry_state` as explicit fixed-rank tensors (passing dummy zero tensors + a scalar `has_carry: bool` flag only on the 2-branch `chunk_idx` specialization — total **2** cached graphs, identical to `Recycled-Top2`!).
   - **Ablation Schedule:** Enable `Chunk-State-Carry` on `p_carry = 0.50` of clip pairs (or `100%` on `512²` stage after `256²` warmup) so the model trains equally well on fresh `t=0` prompt initiation AND long-horizon `t=8..23` streaming continuation!

---

## 4. `G11-S2`: `CLA-AsymKV` Cross-Layer KV Sharing (`A2→A3, A6→A7`) + `40/40` `1.0000×` ZeRO-1 (`-1.85 to -2.75 ms`)

### 4.1 Forensic Catch B — Why Naive `external_kv` Regresses `+2–4 ms`!
Auditing `src/second_opt/vos/attention_3d.py` exposed TWO critical live-code facts:
1. **`attention_3d.py:7460-7479`:** `FlashAttention3D.forward(external_kv=(k, v))` hardcodes `F.scaled_dot_product_attention(...)` — **bypassing `S15` cuDNN FP8 SDPA completely** and falling back to BF16 FlashAttention!
2. **`attention_3d.py:7115, 7120`:** `_can_use_s15()` explicitly rejects `self.enable_gqa == True` AND `k.shape[2] != H_q` (`_get_or_build_cudnn_fwd/bwd_plan` at `L2056, L2121` hardcode `H_kv == H_q`)!
3. **HOWEVER — `attention_3d.py:4869-4872` ALREADY HAS THE EXACT `CLA` BACKWARD GRADIENT ACCUMULATION HOOK PRE-WIRED!!**
   ```python
   # attention_3d.py:4869-4872 inside _s15_fa3d_bwd:
   if has_dk_ext:
       dk_blhd.add_(dk_ext.to(dtype=out_dtype) if dk_ext.dtype != out_dtype else dk_ext)
   if has_dv_ext:
       dv_blhd.add_(dv_ext.to(dtype=out_dtype) if dv_ext.dtype != out_dtype else dv_ext)
   ```

### 4.2 Two-Stage Drop-In Engineering Blueprint

#### Stage 1 — Zero-GQA Native `S15` `CLA-AsymKV` (`H_kv = H_q = 16`, `-1.85 ms` `512²` / `-3.3 ms` `640²`)
1. **Producer Blocks (`A2`, `A6`):**
   - Keep `wq, wk, wv, wo` (`4 × 2048²`) + `AsymKV` (`A2`: `2×2` pool `L_kv=2,824`; `A6`: `AsymKV-v2 TopK-64` `L_kv=3,272` + `v0_resid=parent_gather`).
   - **What already exists (verified):** `s15_fa3d_qkv_prep_fp8_sdpa(..., return_kv=True)` (`attention_3d.py:7305, 7322`) returns BF16 post-prep `(k, v)`. Any gradient flowing back into those returned tensors arrives as `grad_k_ret`/`grad_v_ret`, and that becomes `has_dk_ext`/`dk_ext` (`attention_3d.py:5268-5282`), which is added at `L4869-4872`. **The cheapest Stage-1 path is therefore:** producer `return_kv=True` → consumer receives BF16 `(k, v)` → consumer quantizes K/V to FP8 itself (one small `L_kv`-sized pass) and runs through `S15`, *not* `external_kv` (which bypasses `S15` at `L7460-7479`).
   - **New code (optional, Option 1A only):** extend `s15_fa3d_qkv_prep_fp8_sdpa` with `return_fp8_kv: bool = False` that additionally returns `(k_fp8, v_fp8, qkv_sc)` so the consumer can skip its re-quant pass. This is **not** pre-wired today.
2. **Consumer Blocks (`A3`, `A7`):**
   - Set `has_kv_proj = False` (`wk = None, wv = None, k_norm_w = None` — deletes `4 × 2048²` = `16.8M` params & `12` GEMMs/step!).
   - Mount optional **Phase-2 Value-Specialization Adapter** (`cla_dv_rank = 64`, `0.26M`/block -> `0.52M` total, zero-init `gamma_dv`, `0` Tier-1 matrices!):
     - **Option 1A (Pure Zero-Adapter `CLA`, `-1.85 ms`):** Shares both `(k_fp8, v_fp8)` directly in FP8 E4M3! Consumer runs a 45-line **`_S15CLAConsumerFn(torch.autograd.Function)`**:
       - **Forward:** Runs `Q`-only fused prep (`_s15_q_only_prep_fwd_kernel`: `Q-RMSNorm + 3D-RoPE + delayed-amax FP8 E4M3 quant` into `q_fp8` using consumer's own `amax_ring`, `0` spills, `~0.09 ms`!), constructs `qkv_sc_c = [q_sc_c, k_sc_prod, v_sc_prod, o_sc_c]`, and invokes `_s15_cudnn_fp8_exec_fwd(q_fp8, k_fp8, v_fp8, qkv_sc_c, ...)` directly!
       - **Backward:** Quantizes `dO` to `do_fp8`, invokes `_s15_cudnn_fp8_exec_bwd` → `(dq_sdpa, dk_sdpa, dv_sdpa)`. Runs `Q`-only prep backward for `(dq_in, dq_norm_w)` and returns `(dk_sdpa.transpose(1, 2), dv_sdpa.transpose(1, 2))` as the gradients of the producer's returned BF16 `(k, v)`. PyTorch autograd routes them to the producer's `grad_k_ret`/`grad_v_ret` → `dk_ext`/`dv_ext` (`attention_3d.py:5268`, `4869-4872`). *(If Option 1A's FP8 sharing is built, the consumer must still return grads w.r.t. the BF16 post-prep K/V, because there is no meaningful gradient w.r.t. FP8 bytes.)*
     - **Option 1B (`K`-Shared + Rank-64 `ΔV` Adapter, `-1.45 ms`, Higher Accuracy Safety):** Shares `k_fp8` directly, computes `v_c = v_prod_bf16 + tanh(gamma_dv) * U_v(V_v(x_kv))` on small `L_kv=2,824` (`2824×64×2048` = `0.15 ms`!) and quantizes `v_c` into `v_fp8_c`. *(Ablate 1A vs 1B on a 1-var `120 s` screen!)*
   - **BF16 Cooldown & Eval Fallback:** When `_can_use_s15()` is `False` (10% BF16 cooldown or eval), Producer returns BF16 `(k_blhd, v_blhd)` and Consumer passes them to standard `_run_sdpa` (`0` Dynamo recompiles, exact mathematical parity!).
   - **ZeRO-1 Check (Stage 1):** Removing `A3.{wk,wv}` + `A7.{wk,wv}` leaves `44` Tier-1 matrices (`[6,6,6,6,5,5,5,5]`, `1.09×` skew = `+0.08 ms` `opt_sync`, net **`-1.77 ms`**!).

#### Stage 2 — Exact `40/40` `1.0000×` ZeRO-1 (`[5]*8`) via Native `S15-GQA-2:1` (`-2.75 ms` `512²` / `-4.8 ms` `640²`)
To restore **strict `1.0000×` ZeRO-1** AND harvest an extra **`-0.90 ms`** (`-2.75 ms` total):
1. **Exact `5`-Point `S15-GQA` Port in `attention_3d.py` (`~150` lines, `0` spills):**
   - `_can_use_s15()` (`L7115, L7120`): Allow `H_q % H_kv == 0` (`H_q=16, H_kv=8, D=128`) and `v.shape == k.shape`.
   - `_get_or_build_cudnn_fwd_plan()` (`L2056-2057`): Pass `[B, H_kv, L_kv, D]` tensor dims/strides for `K, V` (**UNVERIFIED:** `#934` asserts that cuDNN 9.26 SM100 FP8 SDPA supports GQA when `H_q % H_kv == 0`. Gate Stage 2 on a standalone cuDNN plan-build + parity test *before* any model wiring).
   - `_get_or_build_cudnn_bwd_plan()` (`L2121-2129`): Pass `[B, H_kv, L_kv, D]` for `K, V, dK, dV` (cuDNN natively reduces `dK, dV` across the `2` query heads per KV group!).
   - `_s15_qkv_prep_fwd_kernel` & `_s15_qkv_prep_bwd_kernel`: Launch `Q` programs with `H_q` and `K/V` programs with `H_kv` (already separate program ranges in `S15`!).
   - `VOSHybridBlock` / `FlashAttention3D`: Pack `wk` (`[1024, 2048]`) + `wv` (`[1024, 2048]`) into a single **`wkv = nn.Linear(2048, 2048, bias=False)`** on KV-producers `A2, A6` (keeps exact **`2048 × 2048`** uniform square Tier-1 shape for single-block `NorOKLS(2048)`!!).
2. **Matching `GQA-2:1` Packed `wkv` on `GDN2` (`G1, G5`):**
   - `8` state heads (`4` fwd + `4` bwd, `d_h = 128`, `kv_dim = 1024`) with packed `wkv = nn.Linear(2048, 2048, bias=False)` (`1` square `2048×2048` matrix instead of `2`!), repeating `K/V` `2×` across `16` query heads (also cuts `GDN2` state scan memory by `50%`!).
3. **Exact `40/40` `1.0000×` ZeRO-1 Matrix Accounting (`2H:2G:4A`, `L=8`):**
   - `H0, H4` (`2` blocks × `4` square `2048²`): `8` square matrices
   - `G1, G5` (`2` blocks × `3` square `2048²`: `wq, wkv, wo`): `6` square matrices
   - `A2, A6` (`2` blocks × `3` square `2048²`: `wq, wkv, wo`): `6` square matrices
   - `A3, A7` (`2` blocks × `2` square `2048²`: `wq, wo`): `4` square matrices
   - **Total Attention/Mixer Square Matrices:** `8 + 6 + 6 + 4 = 24` (`24 / 8 = 3` per rank!)
   - **Total MLP Matrices (`8` blocks × `2` `ReLU²` `w1, w2`):** `16` (`16 / 8 = 2` per rank!)
   - **Grand Total:** **`40/40` Tier-1 MXFP8/NVFP4 matrices (`[5, 5, 5, 5, 5, 5, 5, 5]` across 8× B300 = `1.0000×` EXACT numel & cubic ZeRO-1 balance!!)**
   - Optional iso-param capacity reinvestment: widen `d_ff: 7680 → 8704` (`+33.5M` replaces `-33.5M` → `~398.5M`, `96.4%` clean 2D matrices!).

---

## 5. `G11-S1`: Prompt-Protected `MixRes-ToMe` (`76–85 ms` `512²`, `-8.5 ms` `K=1` / `-9.5 ms` `K=3`)

### 5.1 Why `MixRes-ToMe` Beats `SPRINT` (`sprint_vos.py`) for VOS
`sprint_vos.py` **drops** `50%` of background tokens completely (risking hard-negative distractor blindness on `SA-V`/`LVOS_v2`) and uses `H0, G1, A2, A3, H4, G5, A6, A7` which forces an extra scatter/gather around `H4`. `MixRes-ToMe`:
1. Uses **Endpoint-`H` layout** `("H", "G", "A", "A", "G", "A", "A", "H")` (`PATTERN_SPRINT_2H2G4A` — **ALREADY defined at `sprint_vos.py:56`**!), keeping `100%` dense `H0` and `H7` at the endpoints and exact `2H:2G:4A` (`48/48` or `40/40` `1.0000×` ZeRO-1)!
2. **Zero Dropped Context:** Instead of dropping background tokens, **spatially `2×2` mean-merges** low-salience background macro-cells (`4 → 1` token, preserving `100%` of global background appearance for distractor rejection!) while keeping **`100%` of prefix registers, `100%` of `t=0`, AND `100%` of top-`k_full` foreground/boundary/distractor `2×2` macro-cells at full `32×32` resolution!**

### 5.2 Exact Token Geometry, `tcgen05` `128`-Row Alignment, & `S15` Static-Shape Registration
For spatial grid `(Hp, Wp)` (`Hp % 2 == 0, Wp % 2 == 0`), total `2×2` macro-cells per frame is $C_{\text{cell}} = (H_p/2)(W_p/2)$. Keeping $k_{\text{full}}$ cells at `4` tokens and merging $(C_{\text{cell}} - k_{\text{full}})$ cells to `1` token yields $N_{\text{mix}} = C_{\text{cell}} + 3 k_{\text{full}}$ tokens per frame `t >= 1`:

| Resolution & Clip | `(Hp, Wp)` | `C_cell` | `k_full` (`%` Full-Res Area) | `N_mix` / frame (`t>=1`) | `L_mix = 8 + N_0 + (T-1)*N_mix` | `M = B * L_mix` (`B=4`) | `M % 128` (`tcgen05`!) | `AsymKV` `L_kv` (Pool FG Cells!) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`256² T=8`** | `(16, 16)` | `64` | Dense (`MixRes` off `< 24`) | `256` | `2,056` | `8,224` | `32` (`%32=0`) | `2,056` (dense) |
| **`384² T=8`** | `(24, 24)` | `144` | `40` (`27.8%`) | `264` | **`2,432`** | `9,728` | **`0`** | **`1,592`** (`8+576+7*144`; *not* in static set) |
| **`512² T=8`** | `(32, 32)` | `256` | **`72`** (`28.1%`) | **`472`** | **`4,336`** (`-47.1%`) | **`17,344`** | **`64`** (`%64 == 0`) | **`2,824`** *(conditional: `attention_3d.py:2894` `eff_allow_t8`)* |
| **`640² T=8`** | `(40, 40)` | `400` | **`112`** (`28.0%`) | **`736`** | **`6,760`** (`-47.2%`) | **`27,040`** | **`32`** (`k=104 → 6,592, M=26,368, %128 == 0`) | **`4,408`** *(in base `STATIC_FP8_SDPA_ASYM_KV_LS`)* |
| **`512² T=16`** | `(32, 32)` | `256` | **`72`** (`28.1%`) | **`472`** | **`8,112`** (`-50.5%`) | **`32,448`** | **`64`** (`%64 == 0`) | **`4,872`** *(in base `STATIC_FP8_SDPA_ASYM_KV_LS`)* |

> *Alignment note:* the live dense `512² T=8` shape (`M = 4 × 8,200 = 32,800`) is only `% 32 == 0`, so `% 128` is a nice-to-have (one fewer partial `tcgen05` M-tile), not a correctness or eligibility requirement.

> **🔥 MASSIVE SYNERGY CATCH (`L_kv` Matches Existing `S15` Plans Bit-For-Bit!):**
> Look at the rightmost column! When `AsymKV` pools ONLY the `k_full` full-res `2×2` cells (`72×4 → 72`) and keeps the `184` already-merged BG tokens untouched, `L_kv = 8 + 1024 + 7 × (72 + 184) = 2,824` (`512² T=8`), `4,408` (`640² T=8`), and `4,872` (`512² T=16`). These are the same `L_kv` values the current `AsymKV` path already produces. `4,408` and `4,872` are in the base `STATIC_FP8_SDPA_ASYM_KV_LS` (`attention_3d.py:1634-1644`). `2,824` is only added conditionally (`attention_3d.py:2894`, `eff_allow_t8`; also `L6849`), so confirm that flag is on for the `MixRes` arms.
> And on deep `A5, A6` (`AsymKV-v2`), keeping the `k_full = 72` FG/boundary/distractor cells **unpooled** gives `L_kv = L_mix = 4,336` directly with **ZERO `TopK` gather kernel**!
> **Mandatory Catch C Registration (`attention_3d.py:1624`):** Add `{2432, 4336, 6592, 6760, 8112}` to `STATIC_FP8_SDPA_TRAIN_LS` (and `{4336}` to `STATIC_FP8_SDPA_ASYM_KV_LS`) so `_can_use_s15()` stays **`True` (`100%` cuDNN FP8 SDPA!)**!

### 5.3 Exact Salience Scoring, `0`-Spill Triton Merge/Unmerge Kernels, & 3D-RoPE Handling

**Step 1 — Macro-Cell Salience Router (`select_mixres_cells`, deterministic, `0.03 ms`):**
- **Zone 1 (Entering `G1/A2/A3`):** Score each `2×2` macro-cell `(by, bx)` on frames `t = 1..T-1` by `AvgPool2d_2x2(p_warp_in + 0.5 * boundary_grad(p_warp_in) + 0.3 * s_anchor_in)` from `AnchorCVIn` (`cv_in`).
- **Zone 2 (Re-routed after `MidCorrBlock` before `G4/A5/A6`!):** Re-score with fresh `AvgPool2d_2x2(p_mid_max_k + 0.5 * unc_map + 0.5 * sigmoid(drm_margin) + 0.5 * p_reid)` — automatically tracking moving/reappearing targets AND hard distractors at full resolution!
- Deterministic `torch.topk(cell_score + eps_cell, k=k_full, dim=-1)` produces:
  - `full_cell_idx [B, T-1, k_full]` (sorted ascending for coalesced HBM access!)
  - `bg_cell_idx [B, T-1, C_cell - k_full]` (complement cells, sorted ascending!)
  - `cell_to_slot [B, T-1, C_cell]` (`int32`, inverse lookup for exact `O(1)` unmerge!).

**Step 2 — Exact `2×2` Center 3D-RoPE Coordinates:**
- For each kept `full` cell `(cy, cx)`, its 4 tokens keep their exact original pixel coordinates `(2*cy + dy, 2*cx + dx)` (`dy, dx ∈ {0, 1}`).
- For each merged `bg` cell `(cy, cx)`, its 1 merged token uses the exact **midpoint coordinate `(2*cy + 0.5, 2*cx + 0.5)`** — precomputed in a tiny static `[T, C_cell, D_h//2]` `(cos_cell, sin_cell)` table (`0.00 ms` runtime!) and gathered via `torch.gather` alongside the full-token RoPE into `(cos_mix, sin_mix) [B, L_mix - R, D_h//2]`, feeding directly into `_sprint_batched_norm_rope_fwd_kernel` (`sprint_vos.py:83`) or `S15`'s existing `batched_k_rope = (ck.ndim == 3)` path (`attention_3d.py:4887`)!

**Step 3 — Fused `0`-Spill Triton Merge (`second_opt::mixres_merge_fwd/bwd`) & Unmerge (`second_opt::mixres_unmerge_fwd/bwd`) Kernels:**
- **`_mixres_merge_fwd_kernel` (`grid = (B * (T - 1), C_cell)`, `BLOCK_D = 128`, `num_warps = 4`):**
  - Each CTA owns ONE `(b, t>=1, cell)` and loops `d0 in range(0, 2048, 128)`:
    - If `cell` is in `full`: copies the 4 tokens `(2*cy+dy, 2*cx+dx)` directly to `out[b, slot_base + 0..3]`.
    - If `cell` is in `bg`: loads the 4 tokens, computes exact FP32 mean `0.25 * (x00 + x01 + x10 + x11)`, stores 1 token to `out[b, bg_slot]`.
  - **Backward (`_mixres_merge_bwd_kernel`):** Exact transpose — copies `dy` back for `full` cells, writes `0.25 * dy_bg` to all 4 pixels for `bg` cells! **ZERO atomics, `0.0` bitwise determinism, `regs ~ 48`, `0` spills, `~0.08 ms`!**
- **`_mixres_unmerge_fwd_kernel` (Before `MidCorrBlock` & Final Dense `H7`, `grid = (B * (T - 1), C_cell)`, `num_warps = 4`):**
  - Scatters `full` cells directly to `(2*cy+dy, 2*cx+dx)` and broadcasts each merged `bg` token to all 4 pixels `(2*cy+dy, 2*cx+dx)`, fusing the **`MixResFuse` dense highway add** (`x_out = x_unmerged + tanh(gamma_hw) * x_dense_highway`, `gamma_hw` zero-init `[D]`!) in **1 single pass** (`0` extra 134 MB HBM round-trip!).
  - **Backward (`_mixres_unmerge_bwd_kernel`):** Exact transpose — sums `dy` over the 4 pixels for each `bg` cell (`dy00 + dy01 + dy10 + dy11`), copies `dy` for `full` cells! **ZERO atomics, `0` spills, `~0.09 ms`!**
- **Optional Gen 11B Fusion (`G11-S4.4`):** Fuse `_mixres_merge_fwd` + `RMSNorm` + `NVFP4/MXFP8` quantization on entry to `A2` / `A5` for an extra `-0.4 ms`!

**Step 4 — Variable `N_0` vs `N_rest` Support in `GDN2` (`G4` Inside Middle Zone):**
- Inside `run_mixres_gdn2_block` (mirroring `sprint_vos.py`'s `run_sparse_block`!), slice `x_mix` into `x_pre = x[:, :R]`, `x_t0 = x[:, R : R + N_0]` (`N_0 = 1024`), and `x_rest = x[:, R + N_0 :]` (`(T-1) × N_mix` where `N_mix = 472`):
  - Compute `(G_0, U_0)` from `N_0 = 1024` tokens (`[B, 1, H, D, D]`) and `(G_rest, U_rest)` from `N_mix = 472` tokens (`[B, T-1, H, D, D]`), concatenate `G = cat([G_0, G_rest], dim=1)` (`[B, T, H, D, D]`), and run the **EXACT SAME `triton_gdn2_state_scan`** (`gdn2.py:6540`) unchanged!!
  - Readout `o_0 = q_0 @ S_0` (`N_0=1024`) and `o_rest = q_rest @ S_rest` (`N_mix=472`) cleanly without ever scattering/unmerging around `G4`!

**Step 5 — Zero-Recompile Dense Cooldown & Eval Toggle:**
- Mirror `sprint_vos.py::set_sprint_active(model, active: bool)` with `set_mixres_active(model, active: bool)`:
  - When `active == False` (final `10%` BF16 cooldown or dense eval): bypasses merge/unmerge (`100%` dense `L=8,200`) while anchoring `0.0 * gamma_hw.sum()` for `DDP(static_graph=True)`.
  - Also supports `mixres_eval=True` (`1.35×` faster `512²`/`640²` streaming inference — ablate both dense vs `mixres_eval` in Gen 11A!).

---

## 6. Exact Pre-Flight Verification & Unit-Test Matrix (For Gen 11 Build Sprint)

Before any 8-GPU Gen 11A screen launches, every mechanism must pass the following deterministic GPU unit tests (`0` spills, `0` `RecursionError`, `0` unused params):

| Test ID | Target Module(s) | Mandatory Assertions |
|---|---|---|
| **T1 (`DRM-Bank`)** | `second_opt::drm_bank_scan_fwd/bwd`, `DRMBankMid` | (a) `< 1e-4` fwd & `< 5e-4` bwd parity vs pure-PyTorch FP32 ref (`K ∈ {1, 3}`, mixed valid + occluded `q_occ < 0.45` frames); (b) `0.0` exact bitwise determinism; (c) `n_spills == 0`, `SMEM <= 16 KiB`; (d) `< 1e-5` `K=1 == padded K=3` invariance & slot permutation equivariance; (e) `fullgraph=True` compile `0` `RecursionError`; (f) `0` unused grads on `K=1, T=1`, Step-0, all-occluded. |
| **T2 (`ReID-SlotAttn`)** | `NoPEReIDSlotAttnMid`, `SAMURAIMotionGate`, `S8RecMemBlock` | (a) Exact Step-0 identity (`reid_veto_gate=0, gamma_reid=0`); (b) Post-occlusion jump test (`q_{t-1}=0.05` -> `r_trig > 0.65`, verifies motion-gate log-prior & `S8` flow-warp scale cleanly by `(1 - eta_veto)`); (c) `< 1e-5` `K=1 == padded K=3` invariance; (d) `fullgraph=True` compile across `T ∈ {4, 8, 16}` (`0` `RecursionError`); (e) Exact spatial translation invariance of `p_reid` (proving `NoPE`!). |
| **T3 (`Chunk-State-Carry`)** | `CorrHyena4DV3`, `GDN2`, `DiscMF`, `S8-GLM` | (a) **Strict Forward-Only `GDN2` Carry Check:** verify `S_carry.shape == (B, nf, D, D)` and backward heads receive exact zeros on Chunk 1; (b) 2-step sequential loop (`step=0` Chunk 0 + `step=1` Chunk 1) under `DDP(static_graph=True)` / `find_unused_parameters=False` -> `0` unused params on BOTH steps, `0` NaN/Inf, `0` `reducer:337` grad-stride mismatches; (c) Streaming equivalence check: `T=16` chunked `8+8` with `carry_state` produces finite causal masks on frames `8..15` with zero access to `frames[:, 0]`. |
| **T4 (`CLA-AsymKV`)** | `FlashAttention3D`, `_S15CLAConsumerFn`, `VOSHybridBlock` | (a) Spy-verify `S15` cuDNN FP8 SDPA fires on **BOTH** producer (`A2, A6`) AND consumer (`A3, A7`) (`0` fallback to BF16 SDPA!); (b) Exact gradient flow into producer's `wk.weight.grad, wv.weight.grad` via `dk_ext/dv_ext` (`< 1e-3` parity vs unfolded BF16 reference); (c) Stage-2 `40/40` `1.0000×` ZeRO-1 sharding (`[5]*8`) & `40/40` MXFP8 coverage check on `meta`. |
| **T5 (`MixRes-ToMe`)** | `second_opt::mixres_merge/unmerge`, `CorrHyena4DV3` | (a) `< 1e-5` FP32 fwd & bwd parity vs PyTorch gather/scatter ref, `0.0` bitwise determinism, `n_spills == 0`; (b) Verify `L_mix == 4336` (`M=17344`, `% 64 == 0`) hits `s15=True` FP8 SDPA AND `NVFP4` MLP/QKV on `A2, A3, A5, A6`; (c) Verify `G4` `GDN2` runs directly on `N_0=1024, N_rest=472` with zero unmerge; (d) Verify `set_mixres_active(model, False)` runs `100%` dense cooldown with `0` unused params & `0` Dynamo recompiles. |

---

## 7. Recommended Gen 11A Build & 1-Var Screen Order

1. **Build Sprint Wave 1 (`G11-R1` `DRM-Bank` + `G11-R2` `NoPE ReID-SlotAttn` + `L_reapp_boost`):** Mounts purely inside `hier_rec_mem_triton.py` + `MidTrunkDualCorrBlockV4` + `regional_compile.py` + `loss_kernels_q4.py`. Zero trunk/ZeRO-1 risk (`48/48` intact), `+0.94 ms` train cost, targets **`reapp_J 42% → 50%+`** and **`+2.0–3.5 pp` `SA-V`/`LVOS_v2`**!
2. **Build Sprint Wave 2 (`G11-R3` Sequential-Step `Chunk-State-Carry`):** Unlocks **`T_eff = 16–24`** at `T=8` speed (`+0.28 ms`) across `GDN2`, `DiscMF`, `ObjPtrBank`, `DRM-Bank`, `ReID-SlotAttn`, and `S8-GLM`, directly closing the `T=8` train vs `300–1500`-frame streaming eval gap!
3. **Build Sprint Wave 3 (`G11-S2` `CLA-AsymKV` Stage 1 → Stage 2 `40/40` + `G11-S1` `MixRes-ToMe`):** Drives `512²` `K=1` into **`76–84 ms/step`** and full **`G11-Apex K=3` (`DiscMF + ObjPtr + MemQual + DRM + ReID + S8 + ChunkCarry`)** into **`~88–95 ms/step`** (`> 6,300` steps × `2.7` objs in `600.0 s`!), unlocking `640²` ProgRes stages without step starvation!
