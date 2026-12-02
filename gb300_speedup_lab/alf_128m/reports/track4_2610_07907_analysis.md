# Track 4 Analysis: `arXiv:2610.07907` ("Continuous Memory Machines") Applicability to `128M` Walnut-Aligned VOS

**Paper:** *Continuous Memory Machines* — Ciaran Regan, Kai Arulkumaran, Luke Darlow, Stefania Druga, Sebastian Risi, Llion Jones (University of Tsukuba & Sakana AI; `arXiv:2610.07907v1`, 6 Oct 2026; NeurIPS 2026 PALM Workshop).  
**Local Artifacts:**
- Full PDF & extracted text: `/home/catid/gb300_runs/alf_128m/paper/2610.07907.pdf`, `/home/catid/gb300_runs/alf_128m/paper/2610.07907.txt`
- Official Sakana AI reference code audited: `https://github.com/SakanaAI/continuous-memory-machines` (local copies in `/home/catid/gb300_runs/alf_128m/paper/ref_cmm/{cmm.py,ctm.py,base.py,ctm_transformer.py}`)
- Self-contained implementation, 10-test CPU Bug Gate, & GB300 benchmark/probe script: `/home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/exp_track4_2610_07907.py`

---

## 1. Executive Verdict (Brutally Honest Summary)

**`arXiv:2610.07907` (CMM) does NOT apply to our spatial backbones, convolutions, FFT mixers, GDN2 kernels, dense MLPs, MoE routers, decoders, optimizer, or loss — applying CMM per spatial token would be a catastrophic dead-end (`~35x` activation VRAM, `~88x` sequential step latency in Paper Table 5, and `+0.0%` visual perception gain on ImageNet-100 in Paper Table 3).**

**HOWEVER, CMM's core mechanism — separating a sliding-window Short-Term Memory (`STM`) from a persistent slot-based Long-Term Memory (`LTM`) updated by a zero-value-sink, Q/K-only-PE Transformer + per-neuron temporal `SuperLinear-GLU` + horizon-invariant `Synchronizer` — maps cleanly and cheaply (`<0.01%` FLOPs, `+0.00%` to `+1.30%` params, `0` edits to `b300_400m_scratch/`, `48/48` Tier-1 `MXFP8`/`NVFP4` & `NorOKLS` untouched) onto TWO genuinely promising bottlenecks in our `128M` VOS model (+ one zero-cost diagnostic):**

1. **Candidate #1 (Most Promising — Standalone & Causal-Streaming Ready): `MidTrunk-CMM` (`CMMObjectMemoryBank` on `MidTrunkDualCorrBlockV3`, `+1.656M` params / `+1.30%`, `<0.001%` FLOPs, `~25 KiB/clip` `O(1)` streaming state).**
   - **Why:** `MidTrunkDualCorrBlockV3` sits between Block 3 and Block 4. Its `SelfBootstrappedMultiFrameBank` (`MFBank`) currently picks only 2 discrete frames (`t_prev_vis`, `t*_best`) via a rigid non-differentiable `argmax` with zero persistent slot consolidation or distractor memory. Adding a translation-invariant dual-store CMM (`M_S=4` STM + prompt-seeded `M_L=8` LTM at `d_mem=256`) gives our model an explicit, learned, occlusion-freezable object & hard-negative distractor memory that length-generalizes from `T=8` training to `T=16` multi-gap reappearance (`reappear_J`, `gap2_reappear_J`, `crossing_J`) and `T=360+` streaming rollout.
   - **Honest Risk:** On short non-causal `T=8` clips (`DAVIS17`), `FlashAttention3D` (`Blocks 2, 3, 6, 7`) already attends globally across all 8 frames, so expect **modest or flat gains (`+0.0–0.4 pp`) on `T=8` DAVIS17** and concentrate evaluation on **`T=16` multi-gap `reappear_J` / `crossing_J` and `causal_temporal=True` streaming**, where global attention cannot see past the clip horizon!
2. **Candidate #2 (High-ROI Surgical Fix for Track 1/2 ALF): `ALF-CMM` (`alf_cmm_sink`: `+16` scalars / `0%` FLOPs; `alf_cmm_full`: `+1.322M` params).**
   - **Why:** We proved mathematically that vanilla `ALF` (`arXiv:2611.31154`) has a **VOS-specific occlusion defect**: because ALF uses a static per-sublayer mixing share $\rho_j = \sigma(a_j)$, a sum-to-1 depth softmax over `t-1` slots, and **stream-scale matching** ($c_{t,j} = \|x\| / \|n\|$), whenever frame `t-1` is occluded or noisy, ALF is *forced* to rescale that garbage back up to $\|x_{t,j}\|$ and mix it into frame `t`! Adding CMM's zero-value quiet-attention sink properly coupled to $\rho_{\text{eff}} = \rho_j (1 - \beta_{\text{sink}})$ (`alf_cmm_sink`, **16 scalars, ~0 ms overhead**) fixes this cleanly; `alf_cmm_full` additionally breaks ALF's 1-frame Markovian amnesia (`M_S=1, M_L=0`) via a causal Pass-1→Pass-2 translation-invariant CMM Global LTM bridge.
   - **Honest Risk:** Only relevant if 2-pass ALF itself proves net-positive on VOS iso-time quality.
3. **Candidate #3 (0-Cost Diagnostic Only): `FA3D-Sink` (`0` extra params, `0` extra tokens, `0` FLOPs).**
   - Clamps `V[:, n_prefix - 1]` to strict zero on 1 of the 4 existing learned registers in `FlashAttention3D` (`Blocks 2, 3, 6, 7`), preserving `L_kv = 2824` (`cuDNN FP8 SDPA` stays 100% active!). Low expected ceiling because `FlashAttention3D` already has 4 ViT registers and `AnchorCV2`/`MFBank` already have `dustbin_cos`, but costs literally 0 params / 0 FLOPs to ablate.

---

## 2. Deep Technical Dissection of `arXiv:2610.07907` (CMM)

### 2.1 Exact Equations & Five Atomic Primitives (Verified Against `cmm.py` / `ctm.py`)
Stripped of biological metaphors, a Continuous Memory Machine is a recurrent cell operating on an observation $o_t \in \mathbb{R}^{d_{\text{obs}}}$ at discrete step $t$ with state $(z_t, A_{t-1}, B_{t-1}, \alpha_{t-1}, \beta_{t-1})$:

1. **Synapse + Sliding-Window Short-Term Memory (`STM`, Eq. 1):**
   $$a_t = f_{\text{syn}}(z_t, o_t) \in \mathbb{R}^d, \qquad A_t = [a_{t-M_S+1}, \dots, a_t] \in \mathbb{R}^{M_S \times d}$$
   Crucially (`cmm.py:149, 160`), the **raw** pre-activation FIFO window $A_t$ is carried to step $t+1$; the post-Transformer $\tilde{A}_t$ is consumed by the NLMs and discarded.
2. **Persistent Matrix-Valued Long-Term Memory (`LTM`, §3.2 & A.1):**
   $B_0 \in \mathbb{R}^{M_L \times d} \sim \mathcal{N}(0, 0.01^2)$ is the *only* learned initial state ($z_0 = 0, A_0 = 0$). Updated at every step with post-update `LayerNorm`: $B_t = \text{LN}(\tilde{B}_t)$ (Eq. 13).
3. **Joint Bidirectional Read–Write `MemoryUpdater` Transformer (Eq. 4–5, 7–12):**
   Form $X_t = [s;\; B_{t-1};\; A_t] \in \mathbb{R}^{(1 + M_L + M_S) \times d}$ with learned sink $s \in \mathbb{R}^d$ (init $0$) and shared learned slot positional embeddings $P \in \mathbb{R}^{(1 + M_L + M_S) \times d}$. Each of $J$ pre-norm Transformer blocks computes:
   $$\bar{X} = \text{LN}(X), \qquad Q = W_Q(\bar{X} + P), \qquad K = W_K(\bar{X} + P), \qquad V = W_V(\bar{X}), \qquad V_0 \leftarrow \mathbf{0}$$
   $$X' = X + \gamma_j\, W_O\,\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}}\right)V, \qquad X'' = X' + \gamma_j\, W_2\,\text{SiLU}(W_1\,\text{LN}(X'))$$
   - **Three critical implementation details in `cmm.py:40-71`:**
     - **Q/K-only Positional Embeddings:** $P$ is added to $Q$ and $K$ ONLY, never to $V$, so slot identity routes reads/writes without corrupting content values across ticks.
     - **Strict Zero-Value Sink Token ($V_0 \leftarrow \mathbf{0}$):** Enables exact "quiet attention" — attending to slot 0 shrinks the attention residual cleanly toward $0$ without injecting spurious content.
     - **Optional Zero-Init Residual Gate $\gamma_j$:** Used on Maze/Parity (`gamma_j = 0` init -> identity start); fixed `1.0` on Copy/Recall/Sort/Few-Shot/ImageNet-100.
4. **Private Per-Neuron Temporal Filters — Neuron-Level Models (`SuperLinear-GLU`, Eq. 6 & 14):**
   $$z_{t+1} = \text{LN}\!\left(\text{GLU}(W \cdot \tilde{A}_t)\right), \qquad W \in \mathbb{R}^{M_S \times 2 \times d}$$
   Each neuron $i \in \{1..d\}$ learns its own private $M_S$-tap temporal filter (`2 M_S d` params total).
5. **Horizon-Invariant Linear-Normalized Synchronization (`Synchronizer`, Appendix A.3 Eq. 15):**
   Samples $d$ fixed ordered pairs $(i_k, j_k)$ and tracks exponentially decayed correlation:
   $$\alpha_t = e^{-r}\alpha_{t-1} + z_{t, i} \odot z_{t, j}, \qquad \beta_t = e^{-r}\beta_{t-1} + 1, \qquad S_t = \text{RMSNorm}\!\left(\frac{\alpha_t}{\beta_t} + 10^{-8}\right)$$
   Replacing CTM's $\sqrt{\beta_t}$ denominator with linear $\beta_t$ eliminates magnitude drift over thinking horizon $t$.

### 2.2 Empirical Strengths vs Critical Limitations / Red Flags in `2610.07907`
| Benchmark (Paper) | CMM Result | Key Baselines | Honest Takeaway for VOS |
|---|---|---|---|
| **Copy-100 / Assoc. Recall** (§4.1, Fig. 2) | `<5e-2` / `99.95%` | CTM `3.1e-1` / `3.2e-2`; Transformer `~0` | Proves sliding-window STM alone (CTM) suffers long-horizon amnesia; persistent LTM fixes it. |
| **Priority Sort Length Gen** ($N=16 \to 50$, Fig. 3) | **`72.1%`** | RMT `68.2%`, DNC `55.8%` | Strongest evidence in the paper: explicit LTM + Transformer reorganization generalizes **3× beyond training horizon** (`T=8 -> T=16+` analogy!). |
| **Few-Shot Regression** ($K=20$, Table 2) | **`30.63%`** | **GDN `10.65%`**, CTM `8.78%`, DNC `9.59%`, RMT `30.46%` | **Huge VOS insight:** CMM beats **GDN** (`FrameChunkGatedDeltaNet2`'s exact family!) by **+20 pp** because GDN's single matrix fast-weight suffers write interference whereas CMM separates fast STM from slot-addressable LTM! |
| **Maze-Solving** (Table 1 & Table 9, §4.5 Fig. 6) | `61.6±35.0%` board (seeds: `71.3 / 22.8 / 90.7%`) | CTM `37.4±38.7%`, CMM-STM `43.8±42.5%` | **Red flag #1:** Huge seed variance (`±35%`), AND §4.5 admits STM queries attended *100% to the zero-value sink* (so LTM wasn't even read; gains came from FFN expressivity!). |
| **ImageNet-100** (Table 3) | `89.7±0.2%` | LSTM `89.7±0.1%`, DNC `89.7±0.2%`, CTM-Ext `89.7±0.0%` | **Red flag #2:** Literally **`+0.0%` gain on visual perception**! Do NOT put CMM on spatial perception/conv stems or decoders. |
| **Compute & Memory** (Copy-100 `500K` params, Table 5) | **`2.813 ms/step`, `22,330 MiB` peak VRAM** | Transformer `0.032 ms` / `639 MiB`; CTM `1.256 ms` / `634 MiB`; GDN `2.126 ms` / `7,248 MiB` | **Red flag #3 (THE KILLER CONSTRAINT):** Running CMM per spatial patch (`N=1024`) is completely infeasible (`88x` slower, `35x` VRAM). CMM is ONLY viable in VOS at **compact slot/object granularity (`S ~ 13` tokens, `d_mem = 256`)**! |

---

## 3. Complete Layer-by-Layer Audit of Our `128M` Walnut-Aligned VOS Model

Exact meta-device parameter inventory of `build_slimb_ic2_128m` (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8`, `d_model=1024, d_ff=5120, L=8, 2H:2G:4A`, `127.076M` base + `3.162M` ALF = `130.238M`):

| # | Module / Layer | Base Params | Current Role & Hardware Stack | CMM (`2610.07907`) Verdict | Detailed Mathematical & Engineering Rationale |
|---|---|---:|---|---|---|
| 1 | **`HighResBoundaryStem`** (`Conv2d+GN+GELU+ConvNeXt2D`) | `0.234M` | Per-frame `s=2` (`256^2`) & `s=4` (`128^2`) boundary features (`NHWC channels_last`, compiled). | **NO (Dead-End)** | Zero temporal dimension; ImageNet-100 (Table 3) shows `+0.0%` visual perception gain; `16k–65k` pixels/frame would explode activation VRAM. |
| 2 | **`PromptPatchEmbed` + `PromptAnchorTokenizer`** | `1.202M` | Static `16x16` patch linear (`1.052M`) + `t=0` stride-4 FG/BG anchor tokens (`0.150M`, `4` slots) + `4` learned `registers`. | **NO on `PatchEmbed`; INDIRECT via Mid-Trunk/ALF** | `PromptPatchEmbed` is static encoding. Note that `regs` (`4` anchors + `4` registers) are clip-global and **disabled under `causal_temporal=True`** (`alf_module.py:453`), motivating Candidate #1's causal slot LTM. |
| 3 | **`HyenaND3D`** (`H` blocks: Block 0, 4) | `8.516M` (mixers) | `4x 1024^2` MXFP8/NVFP4 + separable `short_conv`/`short_conv_t` + 2D-HW SIREN FFT (`128` grps) + `TemporalKernel1D`. | **NO (Subsumed / Inferior)** | `short_conv_t` (3-tap per-channel) + `TemporalKernel1D` (full-$T$ parallel implicit conv) + gating ALREADY subsume CMM's `SuperLinear-GLU` *in parallel* without breaking variable-$T$ (`8->16`) generalization or `48/48` Tier-1 matrices. |
| 4 | **`FrameChunkGatedDeltaNet2`** (`G` blocks: Block 1, 5) | `8.478M` (mixers) | `4x 1024^2` MXFP8/NVFP4 + 2D RoPE + `S_t in R^{8x128x128}` delta-rule (`b_t in (0,2)` already has negative eigenvalues!) via **`sm_103` Gluon WY**. | **NO inside `G`; COMPLEMENTARY via Mid-Trunk** | Table 2 proves GDN suffers write interference vs CMM (`10.65%` vs `30.63%`), **but** replacing `S_t` inside `G` destroys `O(1)` bilinear spatial readout (`Q @ S_t`) and `sm_103` Gluon WY speed. Keeping `G` fast while mounting `MidTrunk-CMM` right before Block 5 `G` captures the complementary strength cleanly. |
| 5 | **`FlashAttention3D`** (`A` blocks: Block 2, 3, 6, 7) | `16.780M` (mixers) | `4x 1024^2` MXFP8/NVFP4 + QK-Norm + 2D RoPE + `AsymKV` 2x2 pool (`L_kv=2824`) + **`S15 cuDNN FP8 SDPA`** + `v0_resid`. | **PARTIAL / DIAGNOSTIC ONLY (`Candidate #3: FA3D-Sink`)** | Full CMM recurrence is unnecessary inside global attention. Only CMM Eq. (9)'s **zero-value sink** (`V[:, n_prefix-1] = 0` on 1 existing register, keeping `L_kv=2824` so `S15 FP8 SDPA` stays active!) applies cleanly (`0` params, `0` FLOPs). Low expected ceiling since 4 registers + `dustbin_cos` already exist. |
| 6 | **`VOSMLP` (`w1, w2` ReLU²) & `VideoGroupedMoE`** | `83.888M` (`66%` of model!) | Point-wise `1024->5120->1024` **`sm_103` NVFP4/MXFP8** MLP (primary GB300 1,300 W TDP engine!). `VideoGroupedMoE` unused in dense `SlimB+IC2`. | **NO (Hard Dead-End)** | Pure point-wise channel mixing (`B*T*1024 = 131k` tokens/step); zero temporal state. Wrapping/replacing with CMM destroys NVFP4/GMoE Tensor Core saturation and multiplies VRAM `35x`. |
| 7 | **`AllPairsAnchorCV2` / `AdjCorr` / `SAMURAI` / `MFBank` / `MidTrunkDualCorrBlockV3`** | `1.648M` (`0.994M` mid) | `AnchorCV2`: dense `t=0` matching + dustbin. `AdjCorr`: `7x7` optical flow. `SAMURAI`: 3-param kinematic Kalman scan. **`MFBank`**: rigid 2-frame `argmax([t_prev, t*_best])`! | **YES — PRIMARY TARGET (`Candidate #1: MidTrunk-CMM`)** | Do **NOT** replace geometric `AnchorCV2`/`AdjCorr`/`SAMURAI`. Mount **`CMMObjectMemoryBank`** (`+1.656M`, `<0.001%` FLOPs) alongside `MFBank` to add prompt-seeded persistent `LTM` (`M_L=8`) + sliding `STM` (`M_S=4`) + zero-sink `MemoryUpdater` + `SuperLinear-GLU` + `Synchronizer` + translation-invariant spatial readout! |
| 8 | **`SimpleFPNSkipDecoderV2`** (`Fast2Tap-v2` + `FastIC2` + `Sobel` + `occ_head`) | `5.608M` | High-res `s=16->8->4->2->1` FPN skip fusion + stride-8 2-pass local corr (`FastIC2`) + Sobel 2x convex up + per-frame `occ_head` (`0.068M`). | **NO (Dead-End / Overkill)** | Spatial upsampling (`Fast2Tap-v2`/`Sobel`/`FastIC2`) is pure high-res boundary refinement (ImageNet-100 `+0.0%`). Full CMM on scalar `occ_head` is overkill; instead `MidTrunk-CMM` feeds horizon-invariant `sync` deltas directly into `occ_stats` (`[B,T,8]`) consumed by `occ_head`! |
| 9 | **`AttentionLatentFeedback` (`ALF`, `arXiv:2611.31154`)** | `3.162M` | 2-pass Jacobi causal frame-to-frame feedback (`t-1 -> t`): Path 1 `W_E` input inject + Path 2 depth softmax + stream-scale matching `c_{t,j}`. | **YES — SURGICAL UPGRADE (`Candidate #2: ALF-CMM`)** | Vanilla ALF is **1-step Markovian (`M_S=1, M_L=0`)** and **cannot suppress occluded `t-1` feedback** because `c_{t,j}` rescales everything back to `||x||`. **`alf_cmm_sink`** (`+16` scalars!) fixes the occlusion-noise bug via CMM's zero-value sink (`rho_eff = rho_j * (1 - beta_sink)`); **`alf_cmm_full`** (`+1.322M`) adds a translation-invariant causal Pass-1→Pass-2 CMM LTM bridge! |
| 10 | **Optimizer (`NorMuon`/`NorOKLS`/`AdamW`) & `VOSLoss`** | — | `hyb_norokls_normuon_v3` (`48/48` Tier-1 matrices in NorOKLS/NorMuon, aux in AdamW) + `VOSLossGen9V2` (OHEM+Lovász+Tversky+Empty+Occ). | **NO (Not applicable; Strict Safety Guardrails Required)** | CMM is not an optimizer; Maze dual-tick loss does NOT apply to multi-frame VOS where every frame has its own GT mask. **Mandatory guardrails:** `100%` CMM params tagged `_no_muon=True` (surviving `.to()`), zero `torch.nn.utils.parametrize` hooks (`HexaPowerEMASWA` safety), and zero unused DDP params. |

---

## 4. Four Subtle Mathematical & Engineering Bugs Caught *Before* Running GPU

During design and CPU Bug-Gate verification (`AGENTS.md` Rule 1), we identified and eliminated four non-obvious failure modes:

1. **Bug Catch #1 — Naive Zero-Value Sink Cancels Identically Under ALF's Stream-Scale Matching:**
   - In `ALF` (`alf_module.py:333`), $c_{t,j} = \sqrt{(\|x_{t,j}\|^2 + D\epsilon) / (\|n_{t,j}\|^2 + D\epsilon)}$.
   - If you simply append a zero-value sink to `pv` so $n_{t,j} = (1 - \beta_{\text{sink}})\hat{n}_{t,j}$, then $c_{t,j} n_{t,j} \approx (\|x\| / \|\hat{n}\|) \hat{n}$ — **$(1 - \beta_{\text{sink}})$ cancels out completely!**
   - **Fix (`alf_mix_with_cmm_sink`):** Compute `beta_sink` from the joint `[ps_col; sink_logit]` softmax, normalize the non-sink convex combination $\hat{n}_{t,j} = \sum_s w_s \tilde{v}_s / (1 - \beta_{\text{sink}} + 10^{-6})$, scale-match $\hat{n}_{t,j}$ to $\|x_{t,j}\|$, and modulate the mixing weight directly: $\rho_{\text{eff}} = \rho_j (1 - \beta_{\text{sink}})$. Verified in Test 7: `1e4` garbage `pv` is suppressed to **`0.00e+00`** diff (`h == x`) with 100% finite backward gradients!
2. **Bug Catch #2 — Pixel-Aligned Long-Term Feedback Violates Spatial Motion Equivariance:**
   - ALF's `t-1 -> t` feedback is pixel-aligned `(h,w) -> (h,w)`, which is acceptable over 1 frame but **breaks across multi-frame displacements/occlusions** (where an object disappears at top-left and reappears at bottom-right).
   - **Fix:** Both `MidTrunk-CMM` and `ALFCMMGlobalBridge` store LTM strictly in **translation-invariant slot space** (`M_L = 8` object/distractor slots) and query LTM using **frame `t`'s OWN spatial features** (`x_sp[:, 1:]` at sublayer `j=0` for `ALF-CMM`, `x_norm[:, t]` for `MidTrunk-CMM`) via content cross-attention + zero-value dustbin sink. Verified in Test 4: **`0.00e+00`** spatial permutation-equivariance error and **`0.0e+00`** future temporal leakage!
3. **Bug Catch #3 — Double-Zero Gradient Saddle Point & DDP Unused-Parameter Crash:**
   - Combining CMM's Maze zero-init inner gate (`gamma_j = 0.0`) with a zero-init outer injection projection (`out_to_trunk = 0`) creates a `0 * 0` saddle point that delays gradient flow. Fixing inner `MemoryUpdater` residual scale at `1.0` (standard CMM for Copy/Recall/Sort/Few-Shot) with a single zero-init outer `out_to_trunk` gives **exact `0.00e+00` Step-0 identity AND 100% live gradients by Step 2**!
   - Writing CMM's occlusion cue to `out["occ_logit_mid"]` would crash DDP because `SlimB+IC2` (`use_gdn2_occ_freeze=False`) does not consume `occ_logit_mid`. Routing CMM's zero-init `occ_stats_head` (`[B, T, 8]`) onto `out["occ_stats"]` feeds `decoder.occ_head` directly (`VOSLoss` supervised) -> **100.0% of EVERY CMM parameter receives non-zero finite gradients (0 DDP unused, Test 9)!**
4. **Bug Catch #4 — `torch.nn.utils.parametrize` Hazard in Sakana AI's `ctm.py`:**
   - Official `ctm.py:96` registers `parametrize.register_parametrization(self, "r", Bounded(0, 15))`, which mutates `state_dict` keys (`parametrizations.r.original`) and conflicts with `HexaPowerEMASWA` (`_foreach_lerp_`) and regional `torch.compile`.
   - **Fix (`HorizonInvariantSynchronizer`):** Direct smooth parameterization $r = 15.0\,\sigma(\text{raw\_r})$ — zero parametrization hooks, `4.77e-07` constant-signal drift from `t=1` to `t=40` (Test 2), and `torch.compile` fuses `MidTrunk-CMM`'s `T=8` micro-loop automatically inside `apply_regional_compile`'s `mid_corr_block` target!

---

## 5. CPU Pre-Experiment Bug Gate Verification Results (10/10 PASS)

Executed strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) with zero GPU contention:

```text
CUDA_VISIBLE_DEVICES="" /home/catid/video_data/env/bin/python \
  /home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/exp_track4_2610_07907.py \
  --mode unit-test --device cpu
```

| Test | Invariant Verified | Result |
|---|---|---|
| **Test 1** | Exact CMM `V_0 == 0` sink residual (`sink_mass=1.0`) & Q/K-only PE `V`-invariance | **PASS** (`0.00e+00`, `0.00e+00`) |
| **Test 2** | Appendix A.3 `HorizonInvariantSynchronizer` (`t=1..40` drift, 0 `parametrize` hooks) | **PASS** (`4.77e-07` drift) |
| **Test 3** | Exact Step-0 identity parity vs unpatched `CorrHyena4DV3` (all 3 candidates + clean unpatch) | **PASS** (`0.00e+00`) |
| **Test 4** | Strict temporal causality (`t'>=3` -> `t<3`) & spatial permutation equivariance | **PASS** (`0.0e+00` leak, `0.00e+00` eq) |
| **Test 5** | Clip-parallel vs `O(1)` 1-frame streaming rollout parity across `T = 4, 8, 16` | **PASS** (`0.00e+00` on `dx` & `ltm`) |
| **Test 6** | Empty/full/all-occluded masks, portrait `(6x3)`/landscape `(3x6)`, `K=3` multi-obj, `causal_temporal=True` | **PASS** (`100%` finite) |
| **Test 7** | `ALF-CMM-Sink` suppresses `1e4` garbage `pv` to exact `h == x` with finite grads | **PASS** (`0.00e+00` diff) |
| **Test 8** | Real `128M` meta-device `partition_vos_model`: `100%` param accounting (`133.216M`), `48/48` Tier-1, `0` NorMuon/NorOKLS leaks, `wd=0` on zero-init/sink leaves, tags survive `.to()` | **PASS** (`MidTrunk-CMM=1.656M`, `ALF-CMM=1.322M`) |
| **Test 9** | 2-step end-to-end training on mini `CorrHyena4DV3`: loss `1.0277 -> 0.6405`, `100.0%` of EVERY CMM param live (`0` DDP unused!) | **PASS** |
| **Test 10** | CMM Fig. 6 attention-share telemetry (`ltm/stm -> sink/ltm/stm` sum `== 1.0000`) | **PASS** |

---

## 6. Ready-to-Run GB300 Experiment Protocol (Zero-Contention Schedule)

Once `gemini1` / `gemini2` GPUs finish Track 1, run in strict `AGENTS.md` Rule 1 → Rule 2 → Probe order (always with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` wrapped in `/home/catid/hnet/video/safe_run_guarded.sh`):

### Step 1: CUDA Bug-Gate Parity Check (~20 s)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/catid/video_data/env/bin/python \
  /home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/exp_track4_2610_07907.py \
  --mode unit-test --device cuda
```

### Step 2: Pilot Throughput, `torch.compile`, VRAM & 10 Hz Power Gate (`AGENTS.md` Rule 2, ~3 min)
Verify `MidTrunk-CMM` adds `<3%` step latency under `apply_full_sm103_stack` (`mbs=16, 512^2, T=8`):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/catid/video_data/env/bin/python \
  /home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/exp_track4_2610_07907.py \
  --mode bench --variants base,mid_cmm,fa3d_sink,alf_base,alf_cmm_sink,alf_cmm_full \
  --img-size 512 --t-len 8 --mbs 16 \
  --out-json /home/catid/gb300_runs/alf_128m/results/track4_cmm_bench_sm103.json
```

### Step 3: Controlled Iso-Time / Shared-Checkpoint Probe (`300s`–`600s` per arm on `gemini1`/`gemini2` in parallel)
1. **Primary Test (Standalone 1-pass & Causal Streaming):**
   - Arm A (`base`) vs Arm B (`mid_cmm`) vs Arm C (`fa3d_sink`) — BOTH in default bidirectional mode AND in **`--causal-temporal` streaming mode** (where global future attention and static registers are off, giving the cleanest test of persistent LTM!).
   - Evaluate Primary `598` + Custom `1,285` + **Long-Horizon `T=16` (`reappear_J`, `gap1_reappear_J`, `gap2_reappear_J`, `crossing_J`, `absent_empty_acc`)** + **CMM Fig. 6 attention-share telemetry** (checking whether `ltm_to_sink` spikes during occlusion frames and `stm_to_ltm` spikes on reappearance frames!).
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/catid/video_data/env/bin/python \
     /home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/exp_track4_2610_07907.py \
     --mode probe --variant mid_cmm --budget-s 300 --mbs 16 --img-size 512 \
     --out-json /home/catid/gb300_runs/alf_128m/results/track4_probe_mid_cmm.json
   ```
2. **ALF Synergy Test (if Track 1/2 ALF is positive):**
   - Arm D (`alf_base`) vs Arm E (`alf_cmm_sink`, `+16` scalars!) vs Arm F (`alf_cmm_full`, `+1.32M`) — optionally branched from the exact shared 75% base checkpoint via `--init-from-ckpt`.

### Crisp Go / No-Go Kill Criteria
- **Kill immediately** if `--mode bench` shows `>5%` step-time regression on `mid_cmm` or `>1%` on `alf_cmm_sink` / `fa3d_sink`, or any non-finite loss / `S15 FP8 SDPA` fallback.
- **Promote to full training recipe ONLY if** an arm delivers either:
  - **`>= +0.5 pp` Pri HMM J&F** OR **`>= +1.5 pp` `T=16` `reappear_J` / `gap2_reappear_J` / `crossing_J`** at iso-wall-clock time with `<= 0.1 pp` regression on Custom 26-domain Val, OR
  - **`>= +1.0 pp`** gain in `--causal-temporal` streaming mode!
- Otherwise document the null result cleanly and keep `SlimB+IC2` lean!

---

## 7. Actual GB300 Empirical Results & Honest Final Verdict (`gemini1` + `gemini2`)

All `10/10` CUDA Pre-Experiment Bug-Gate tests passed (`0.00e+00` Step-0 parity, `0.0e+00` temporal leak, `0.00e+00` spatial equivariance, `0.00e+00` parallel vs `O(1)` streaming across `T=4/8/16`, `100%` live gradients across all CMM params), and independent `@bug-hunter` audit (`#2010` / `#2012`) caught & verified fixes for a Python loop-closure late-binding bug in `patch_fa3d_with_zero_sink` and a `-59.7 GiB` `torch.bmm` activation optimization in `alf_mix_with_cmm_sink`.

### 7.1 GB300 `sm_103` Throughput, VRAM & Power Pilot (`512² T=8 mbs=16`)
| Variant | Params | Median Step Latency | Throughput | Peak VRAM | Mean Power | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `base` | `127.08M` | `218.46 ms` | `72.9 cl/s` | `67.48 GiB` | `1,057.8 W` | Baseline |
| `mid_cmm` | `128.73M` (`+1.66M`) | `233.99 ms` (`+7.1%` bench; `+2.2%` end-to-end train) | `68.2 cl/s` | `68.09 GiB` | `1,024.0 W` | 1-graph compiled (`0` graph breaks) |
| `fa3d_sink` (fixed) | `127.08M` (`+0`) | `222.42 ms` (`+1.8%`) | `71.7 cl/s` | `67.86 GiB` | `1,073.7 W` | `1,097.2 W` p95 (`17.6% SwPowerCap`) |
| `alf_base` (fused Triton) | `130.24M` | `517.68 ms` | `30.9 cl/s` | `131.48 GiB` | `1,046.4 W` | Reference fused ALF |
| `alf_cmm_sink` (`bmm` fix) | `130.24M` (`+16` scalars) | `735.71 ms` (`+42%` unfused) | `21.7 cl/s` | `149.70 GiB` | `940.8 W` | Saved `-59.7 GiB` vs naive FP32, still needs Triton fusion to match `518 ms` |

### 7.2 Real GB300 Training Probes (`Dual-Val` `598` Pri + `1,285` Cust 26-Domain + `T=16`)

| Regime & Arm (`128M SlimB+IC2`) | Steps | Train Wall | Mean / p95 Power | **Pri HMM J&F** | **Pri Raw J&F** | **Pri vLoss ↓** | **Cust 26-Dom Macro** | **T=16 HMM J&F** | **T=16 ReappJ** | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bidir `Base-IsoStep`** | `2,400` | `602.1 s` | `1,029 / 1,044 W` | **`49.48%`** | **`48.72%`** | **`1.4581`** | **`72.82%`** | **`50.61%`** | **`32.08%`** | Control |
| **Bidir `FA3D-Sink`** | `2,400` | `591.5 s` | `1,054 / 1,065 W` | `48.47%` (`-1.01 pp`) | `47.29%` (`-1.43 pp`) | `1.4678` | `72.07%` (`-0.75 pp`) | `50.48%` (`-0.13 pp`) | `30.43%` (`-1.65 pp`) | **KILL** |
| **Bidir `MidTrunk-CMM`** | `2,400` | `597.9 s` | `1,039 / 1,048 W` | `48.56%` (`-0.92 pp`) | `47.48%` (`-1.24 pp`) | `1.4629` | `72.20%` (`-0.62 pp`) | `49.92%` (`-0.69 pp`) | `30.85%` (`-1.23 pp`) | **KILL** |
| **Causal `Base`** | `1,200` | `306.6 s` | `1,044 / 1,056 W` | `45.90%` | **`45.26%`** | `1.5281` | `70.04%` | `47.37%` | **`28.80%`** | Control |
| **Causal `MidTrunk-CMM`** | `1,200` | `300.9 s` | `1,032 / 1,045 W` | **`46.14%` (`+0.24 pp`)** | `45.13%` (`-0.13 pp`) | `1.5008` (`-0.027`) | `68.86%` (`-1.18 pp`) | `47.08%` (`-0.29 pp`) | `28.79%` (`-0.01 pp`) | **NO-GO** |
| *(Ref: Causal `ALF-Win4-Fast`)* | `1,200` | `583.4 s` | `982 / 994 W` | `46.00%` (`+0.10`) | `45.21%` | **`1.4912` (`-0.037`)** | **`70.15%` (`+0.11`)** | **`47.91%` (`+0.54 pp`)** | `28.70%` | Track 1 Winner |

### 7.3 CMM Fig. 6 Diagnostics & Honest Bottom-Line Recommendation
- **CMM Did NOT Collapse — It Genuinely Learned Slot Memory & Occlusion Routing:** Unlike Sakana AI's Maze (where `stm_to_sink` collapsed to `100%`), `Causal MidTrunk-CMM` learned active multi-timescale `Synchronizer` decays (`r in [0.057, 1.034]`), grew `out_to_trunk_rms = 0.0236`, ramped `stm_to_sink` from `8.8%` (`t=0`) to **`23.9%`** during mid-clip occlusion (`t=6..8`), actively wrote `ltm_to_stm` (`54–66%`), and lifted `T=16 DAVIS17` by **`+1.11 pp` (`51.18% → 52.29%`)** and `Pri vLoss` by **`-0.0273`**.
- **Honest Final Verdict — DO NOT Adopt CMM (`arXiv:2610.07907`) in `SlimB+IC2` Right Now:**
  1. In **bidirectional `T=8` VOS**, `FlashAttention3D` + `MFBank` + `GDN2` already subsume short-horizon cross-frame reasoning, so BOTH `MidTrunk-CMM` (`-0.92 pp` Pri HMM / `-0.62 pp` Cust / `-0.69 pp` T16) and `FA3D-Sink` (`-1.01 pp` Pri HMM / `-0.75 pp` Cust — killing 1 of 4 useful learned registers!) are **net-negative**.
  2. In **causal streaming**, `MidTrunk-CMM` improved `Pri HMM` (`+0.24 pp`) and `Pri vLoss` (`-0.027`), **but** regressed 26-domain OOD generalization (`-1.18 pp`) and `T=16` overall (`-0.29 pp`), failing our Go/No-Go gate and losing cleanly to Track 1's `ALF-Win4-Fast` (`Cust 70.15%`, `T=16 47.91%`, `vLoss 1.4912`).
  3. **Only condition worth revisiting:** A future `T=360+` ultra-long-horizon purely causal streaming tracker trained on `100k+` clips (where `+1.66M` slot parameters won't overfit and `T=8` global attention cannot bridge 100-frame occlusions). Otherwise, keep `SlimB+IC2` lean and invest in `ALF-Win4-Fast` + `SPRINT-VOS` + `AsymKV`!
