# Unlabeled Video Pretraining -> Labeled Mid-Training -> High-Res Fine-Tuning -> Edge Distillation: Research Plan & Engineering Notes

**Status:** Research Design & Pre-Execution Notes (deferred while `Flagship v3` `B1_v3`/`B2_v3` finishes)  
**Date:** 2026-12-10  
**Hardware Context:** Walnut **8× NVIDIA HGX B300 SXM6 AC** (`sm_103a`, `275 GiB` usable HBM3e/GPU, `2.2 TB` aggregate VRAM, `NCCL_NVLS_ENABLE=0`) + `gemini1` (`2× GB300`, `sm_103a` speedup lab) + `foureyes`/`loki` (dataset curation & exact-3D Blender/GSO synthesis)  
**Related Design Docs:** [SSL_VS_SELFKD_DESIGN.md](SSL_VS_SELFKD_DESIGN.md), [results_vos/specs/flagship_v3_p2a_b1_1024_native.json](results_vos/specs/flagship_v3_p2a_b1_1024_native.json)

---

## 1. Core Thesis: The 4-Stage Scaling Funnel

Instead of trying to stay 100% zero-human-label all the way to deployment (which hits a sharp boundary/calibration ceiling and forces brittle pseudo-label RL hacks), OR training 100% from random initialization on ~50k labeled videos (which repeats clips 100–200× and hits an open-world generalization ceiling), combine both paradigms into a **4-stage scaling funnel**:

```text
Stage 1: Unlabeled Video Pretraining (500k–2M+ diverse raw videos @ 512²)
   └─► Learns universal visual features, dense correspondence, occlusion permanence,
       and 3D camera ego-motion vs. world-frame object motion.
          │
          ▼
Stage 2: Broad Labeled Mid-Training (320k+ human-GT + 7.4k+ exact-3D clips @ 512:8 -> 512:16)
   └─► Grounds sharp masks, long-horizon occlusion re-ID, panoptic/prompted tracking,
       and exact 3D inertial moving/stationary heads; exits at constant-LR plateau fork.
          │
          ▼
Stage 3: Highest-Quality Native-1024² Fine-Tuning + Co-Basin Soup (B1 + B2 -> FP64 Soup)
   └─► Strictly cleanest HD/4K human-GT + native 1536×1024 HD 3D (0% low-res/noisy pseudo);
       full Flagship v3 polish (P0-1/2/3, WSD cosine, Pure-BF16 cooldown, EDM2 EMA).
          │
          ▼
Stage 4: Semi-Supervised Causal Distillation (400M-active Teacher -> 128M-active Edge Student)
   └─► Distills causally on BOTH high-quality labeled clips (Live-KD) AND 50k–200k raw
       unlabeled target clips (uncertainty-weighted soft teacher logits + memory alignment)
       with randomized frame drops for deterministic 60–188+ FPS edge streaming.
```

### Strategic Purity & Quarantine Policy (MUST DECIDE BEFORE STAGE 1)
Walnut's current `A6` (`81.56%` macro / `90.13%` DAVIS-17) and `Flagship v3` track is **100% Zero-SAM Cleanroom** (zero SAM 2/3/3.1, zero VLM masks, zero `XMem`). When resuming this research line, pick **one** explicit lane and never cross-contaminate manifests or checkpoints:
- **Lane A — 100% Zero-SAM Cleanroom Track (Recommended for Walnut Flagship `v4+`):** Stage 1 uses pure self-supervised objectives (masked latent prediction / temporal correspondence / self-supervised photometric+feature Ego-Warp) and optionally commercial-safe geometry-only teachers (`VGGT-1B-Commercial`, zero SAM/VLM masks). Fully compatible with all existing Walnut cleanroom benchmarks and manifests.
- **Lane B — Quarantined Foundation-Bootstrapped Unsupervised 4D Track (Non-Commercial Research):** Stage 1 (or a Stage-1.5 bridge) may additionally use `Pi4` (`CC BY-NC 4.0`), `DINOv3`, `V-JEPA 2.1`, `TrackEverything`, and/or `SAM 3.1 Multiplex` to bootstrap prompt-free open-world panoptic + 3D motion discovery. **Must write all caches, manifests, and checkpoints to an isolated directory tree** (`results_vos/track_b_unsupervised_4d/`, never mixed into cleanroom `train_manifest_v15/v16/v17`).

---

## 2. Preserved Original Specification: 4D Panoptic Tracking & Inertial World-Frame Motion

This section preserves the core problem formulation, literature, checkpoints, and operators from the initial 168-hour unsupervised 4D specification so nothing is lost when resuming later.

### 2.1 Formal Task Interface (Unifies Prompted sVOS & Open-World Panoptic Tracking)
Given RGB frames $I_{1:T} \in \mathbb{R}^{T \times H \times W \times 3}$ with timestamps $\tau_{1:T}$ ($\Delta \tau_t = \tau_t - \tau_{t-1} > 0$), maintain $K$ foreground instance slots ($k \in \{1, \dots, K\}$) plus one background/`stuff` sink ($k = 0$):
1. **Dense Panoptic Partition (Root Slots):**
   $$M_{t,k}(u) = \frac{\exp\!\left(\beta^{-1}\psi_{\text{mask}}(q_{t,k})^\top \mathcal{F}_t(u)\right)}{\sum_{j=0}^{K}\exp\!\left(\beta^{-1}\psi_{\text{mask}}(q_{t,j})^\top \mathcal{F}_t(u)\right)}, \qquad \sum_{k=0}^{K} M_{t,k}(u) = 1$$
   *(See Section 4.4 patch: use exclusive softmax for root slots, per-slot sigmoid for child/attached slots.)*
2. **Decoupled Existence Gate $\alpha_{t,k} \in (0,1)$:** Explicitly decoupled from visible pixel area $A_{t,k} = \sum_u M_{t,k}(u)$ so a 100%-occluded object keeps $\alpha_{t,k} \to 1$ in memory while $A_{t,k} \to 0$. Maps directly to Walnut's proven `vis_pre_head` + `occ_head_v2` + `PtrDistBank` design.
3. **Intrinsic Mask-IoU Quality Score $\hat{q}_{t,k} \in (0,1)$:** Self-supervised mask quality head (AutoQ-VIS / Walnut `s4_occ_iou_head`).
4. **2-Level Kinematic Hierarchy Pointer $P_{\text{parent}}(k \to j) \in \Delta^K$:** $j = k$ denotes an independent root entity; $j \neq k$ denotes an articulated sub-part or temporarily carried/attached object (e.g., person carrying a box).
5. **Decomposed 3D World-Frame Motion State:**
   - $m_{t,k}^{\text{part}} \in (0,1)$: *Is any articulated part moving in the 3D inertial world frame (waving arm, spinning wheel)?*
   - $m_{t,k}^{\text{trans}} \in (0,1)$: *Is the object centroid translating in 3D space?*
   - Aggregate moving probability: $m_{t,k} = \max(m_{t,k}^{\text{part}}, m_{t,k}^{\text{trans}})$.
6. **Unified Dual-Mode Query Interface:** Our exact `H4-K4` (`HHAAHHAA` Sparse-MoE trunk + Ego-Warp Neck + `PtrDistBank`/`MFBank` memory) can serve **both** prompted sVOS (seed queries from frame-0 user mask) and prompt-free open-world panoptic tracking (newborn queries $Q^{\text{detect}}$ spawn on unclaimed foreground residual $1 - M_{t,0}(u) - \sum_{k \in \mathcal{A}_t} M_{t,k}(u)$).

### 2.2 Candidate External Checkpoints & Literature (Hour-0 Verification Required for Lane B)
| Model | Repo / Checkpoint | Params | License | Role & Constraint |
| :--- | :--- | :---: | :--- | :--- |
| **VGGT-1B-Commercial** | `facebook/VGGT-1B-Commercial` | 1.2B | Commercial | Feed-forward intrinsics $K_t$, extrinsics $T_{c_t \leftarrow w}$, metric depth $D_t$, confidence, 4D latent Gram features (pair w/ `CoTracker3` 30M + `SEA-RAFT` 20M). **Zero-SAM.** |
| **$\pi^4$ (`Pi4`)** | `yyfz233/Pi4` | 0.5B | **CC BY-NC 4.0** | Single pass over 64–1,000 views -> metric 3D pointmaps, $K_t$, $T_{c_t \leftarrow w}$, 2D/3D tracks, `tracking_confidence`, `dynamic_mask`. |
| **TrackEverything** | `katefgroup/TrackEverything` | ~150M | Check license | All-point 3D world tracking over 1,000+ frames in $O(T)$ memory via signed-log 3D world-voxel de-duplication. |
| **V-JEPA 2.1** | `facebookresearch/vjepa2` | 1B–2B | **MIT** | Dense predictive world model; counterfactual object-modularity critic or Stage-1 SSL reference. |
| **DINOv3** | `facebookresearch/dinov3` | 0.3–1.1B | Meta DINOv3 | Dense semantic/part affinity; `thing`-vs-`stuff` prior. |
| **SAM 3.1 Multiplex** | `sam3.1_multiplex.pt` | 848M | Commercial SAM | **Lane B ONLY (breaks Zero-SAM!)**. Tracks buckets of 16 objects jointly; DETR detector takes 1 concept prompt/pass (never loop 32 prompts/frame). |
| **SAM 3D** | Meta `sam-3d` encoders | ~1B | Commercial SAM | **Lane B ONLY**. Single-image amodal 3D shape/layout priors. |

**Hour-0 Environment Warning:** Before starting any Lane-B run on Walnut (`sm_103a` / CUDA 13 / Python 3.13), validate checkpoint availability, exact APIs, and isolated venv/container compatibility first — integrating 5–7 third-party repos routinely burns 12–24h if attempted mid-sprint.

**Literature Anchor List:** *VideoCutLER* (CVPR'24), *FlowCut* (2025), *AutoQ-VIS* (WACV'26), *UnSAMv2* (TMLR'26), *SlotContrast* (CVPR'25), *Reconstruction-Guided Slot Curriculum* (CVPR'26), *Segment Any Motion* (CVPR'25), *GeoMotion* (CVPR'26), *VGGT4D* (CVPR'26), *MoRSe* (Oct'26), *GMOS* (NeurIPS'26).

### 2.3 Six Canonical Failure Modes to Guard Against
1. **Static-Clone Linear Inseparability & $k=0$ Collapse:** Two identical parked cars have zero velocity and identical semantics; $\mathcal{F}_t(u)$ must inject 3D/spatial Fourier positional harmonics, and contour repulsion needs a foreground completeness barrier.
2. **$S_K$ Slot-Permutation & Birth/Death Clash:** Never use per-frame Hungarian re-permutation on active tracks; use deterministic index carry-over $Q_t^{\text{track}}$ + $S_K$-invariant Gram transport.
3. **Collinear Lead-Vehicle Scale Degeneracy vs. Far-Field Depth Flicker:** Pure 2D epipolar triangulation gives $\Lambda = 0$ for a collinear lead vehicle moving at $\mathbf{v}_{\text{obj}} = \gamma \mathbf{v}_{\text{cam}}$ by hallucinating static depth $Z_{\text{fake}} = Z_{\text{true}}/(1-\gamma)$; naive 3D difference $\|X_{t+\delta}-X_t\|_2$ explodes on static far-field objects ($Z=80\text{m}$) under $\pm 3\%$ depth flicker. Solved via damped log-depth MAP test $\Lambda_{\text{static}}^{\text{MAP}}$ (with Section 3 patches!).
4. **Articulated Amputation vs. Carried-Cargo Coalescence:** Handled by seam-velocity hinge (zero velocity/depth jump along shared seam binds parts to same root) + anti-coalescence barrier (two slots independent for $\ge 4$ frames with $\alpha > 0.8$ cannot merge upon co-moving contact, activating $P_{\text{parent}}$ instead).
5. **Non-Lambertian Ghost Objects (Cast Shadows & Mirror/Wet-Floor Reflections):** Handled by patched shadow/mirror gates (Section 3) AND our `foureyes` exact-3D `bokeh_wet_mirror_64f` supervision!
6. **Dense Pixel REINFORCE Explosion & Non-Causal MoE Leakage:** Keep RL strictly on ~150 discrete slot/parent/motion gates (detaching $H\times W$ masks), and NEVER route MoE across the temporal axis $1:T$ (strictly per-frame causal routing).

---

## 3. Math & Geometry Audit Table (Bugs Found + Closed-Form Patches)

Every bug below was identified in auditing Section 3 of the original 4D spec and **MUST** be applied before implementing any of these operators:

| # | Operator / Loss | Bug / Degeneracy Found | Exact Closed-Form Fix |
| :---: | :--- | :--- | :--- |
| **M1** | **$\Lambda_{\text{static}}^{\text{MAP}}$ Depth Scale Drift** | Feed-forward 3D models (`VGGT`/`Pi4`) have $\pm 3\text{--}5\%$ **per-frame global scale breathing $s_t$**. Raw $\log D_t(u)$ falsely marks entire static scenes as `moving` whenever scale breathes across a 32-frame window. | Estimate a robust per-frame global log-scale nuisance parameter $c_t = \operatorname{median}_{u \in \mathcal{B}_t}\!\big(\log (T_{c_t \leftarrow w} X_u)_z - \log D_t(u)\big)$ over consensus background points $\mathcal{B}_t$, and replace $\log D_t(u)$ with $\log D_t(u) + c_t$ inside $\Lambda_{\text{static}}^{\text{MAP}}$ (alternating 1 median update per LM step in `FP32`). |
| **M2** | **$\Lambda_{\text{static}}^{\text{MAP}}$ Rolling Shutter** | Consumer phones/dashcams/drones have rolling-shutter row readout $\delta t_{\text{rs}}(y/H)$; fast horizontal pans induce vertical-edge shear that breaks rigid pinhole triangulation (`FPR@Static >> 1.5%`). | Inflate horizontal reprojection variance dynamically with estimated camera angular rate $\omega_t$: $\sigma_{u,x,t}^2 = \sigma_u^2 + (\kappa_{\text{rs}} f_t \|\omega_t\|_2)^2$ (or include 1-DoF linearized per-frame readout shear $\Delta u_{\text{rs}}(y) = \gamma_{\text{rs}} (y/H - 0.5)\,[\omega_t \times \tilde{u}]$ inside the LM Jacobian). |
| **M3** | **GRIC Low-Parallax Radial Blindspot** | In the near-zero-baseline GRIC fallback (`GRIC(H) < GRIC(F)`), pure 2D homography residual $\|u_{t+\delta} - \pi(H\tilde{u}_t)\|_2^2$ is **blind to radial motion straight toward/away from a tripod camera** ($u_{t+\delta} \approx u_t$, $D_{t+\delta} \neq D_t$). | Keep the scale-normalized log-depth residual active in the GRIC branch: $s_{\text{GRIC}}(i) = \rho_{\text{Huber}}(\|u_{t+\delta}-\pi(H\tilde{u}_t)\|_2^2/\sigma_u^2) + \big((\log D_{t+\delta}+c_{t+\delta}) - (\log D_t+c_t)\big)^2 / (2\sigma_{\log D}^2)$. |
| **M4** | **$Q_{0.90}(s_{\text{mot}})$ Swaying Foliage / Specular Glint** | Pooling `m^part` via raw 90th percentile inside $M_{t,k}$ triggers `moving` on stationary cars with a specular glint or bushes swaying in wind. | Require a **minimum contiguous connected-component area** (e.g. $\ge \max(32\text{ px}, 0.03\,A_{t,k})$) of pixels with $s_{\text{mot}}(u) > \tau_{\text{mot}}$ before setting $y_{t,k}^{\text{part}}=1$, and down-weight DINOv3 `foliage/water/sky` stuff classes. |
| **M5** | **Cast Shadow Gate Erasing Flat Stationary Objects** | Testing only $C^1$-smoothness of normals/log-depth + static micro-tracks ($\Lambda_{\text{static}} \approx 0$) **accidentally erases flat stationary objects** (rugs, mats, papers, crosswalk markings, flat laptop lids) into $k=0$! | Gate shadow suppression additionally on **chromaticity invariance**: compute normalized albedo $\tilde{c}(u) = I(u) / (\|I(u)\|_1 + \epsilon)$ and luminance $Y(u)$ across both sides of the contour; trigger shadow sink ONLY when $\|\tilde{c}_{\text{in}} - \tilde{c}_{\text{out}}\|_2 < \epsilon_c$ AND $Y_{\text{in}} / Y_{\text{out}} \in [0.15, 0.85]$ (luminance drop without chromaticity/texture change). |
| **M6** | **Mirror Reflection Depth Corruption** | On wet floors and glass storefronts, `VGGT`/`Pi4` frequently predict the **glass/floor plane depth** rather than the virtual reflected depth $\mathcal{R}_\Pi(X)$, causing $X_{k_2} \approx \mathcal{R}_\Pi(X_{k_1})$ to miss ~50% of reflections. | Supplement the 3D reflection test with a **2D contact-line reflection test**: project candidate $k_2$ across the horizontal/planar contact boundary with $k_1$ and check vertically/horizontally mirrored DINOv3 patch cosine similarity $> \tau_{\text{mir}}$ + synchronized boundary-contact motion. Even better: supervise directly with `foureyes` **`bokeh_wet_mirror_64f`** (exact 2-pass `IndexOB`, `0.00px` reflection bleed)! |
| **M7** | **Ego-Warp Neck: Disocclusion Halo, $\Delta\tau \to 0$, Fixed $\delta$** | (a) In-frustum gate $V^{\text{fov}}$ still lights up a false `moving` **wake/halo** on newly disoccluded static background behind a moving foreground object.<br>(b) Dividing by $\Delta\tau$ explodes at high FPS / jittery timestamps in BF16/FP8.<br>(c) Fixed frame lags $\delta \in \{2,6\}$ break when Stage 4/5 drops frames ($\Delta t \in \{1..4\} \implies \delta=6$ becomes 24 frames!). | (a) Multiply $V^{\text{fov}}$ by a **forward-backward depth consistency gate**: $V^{\text{occ}}(u) = \mathbb{1}\!\left[|\hat{D}_{t-\delta}(u') - Z'_{t-\delta}| / \max(Z'_{t-\delta}, \epsilon_z) < \tau_{\text{occ}}\right]$ (with $\tau_{\text{occ}} \approx 0.15$).<br>(b) Never divide by raw $\Delta\tau$: clamp $\Delta\tau_{\text{eff}} = \max(\Delta\tau, 0.03\text{s})$, apply `RMSNorm` to the difference, and feed $\log\Delta\tau_{\text{eff}}$ via FiLM conditioning.<br>(c) Index the causal ego-warp ring buffer by **elapsed wall-time** ($\Delta\tau \approx 0.10\text{s}, 0.35\text{s}$) rather than fixed step offsets. |
| **M8** | **Discrete-DAG GRPO Acyclicity `OR` Bug, Recall Hacking & Variance** | (a) *"strictly larger area **or** earlier birth timestamp"* is **not acyclic** ($A$ larger than $B$ while $B$ born earlier than $A \implies A \to B \to A$ 2-cycle!).<br>(b) Optimizing PTIR + Cutout-ReID with RL hacks reward by suppressing small/hard objects (`a_keep = 0`).<br>(c) Clip-level scalar reward over 150 correlated decisions has high variance at $G=8$. | (a) Enforce a **strict lexicographic total order**: allow $j \to k$ iff $(\tau_{\text{birth}}(j), -A_j, j) <_{\text{lex}} (\tau_{\text{birth}}(k), -A_k, k)$ (birth timestamp primary so a small person can carry a larger mattress!).<br>(b) Add a **foreground recall / coverage floor** anchored to Stage-2/3 labeled & 30-clip probe object counts.<br>(c) Compute **per-tracklet rewards $R_k^{(g)}$** (each slot's own palindrome IoU, own re-ID recovery, own $\Lambda_{\text{static}}$ agreement) rather than a single clip scalar — cuts $G=8$ gradient variance by $10\text{--}30\times$. |
| **M9** | **$\mathcal{L}_{\text{gram-track}}$ $O(A^2)$ Area Dominance & $k=0$ Trivial Zero** | Uniform point-pair sampling gives a 40%-area bus **$1,600\times$ more pairs** than a 1%-area small object; excluding $k=0$ also allows $M_{t,0}\equiv 1$ to trivially achieve $\mathcal{L}_{\text{gram-track}} = 0$. | Stratify sampled point pairs **uniformly across candidate instances/clusters** (equal pair quota per object, capped per cluster) rather than uniform pixel sampling, and always pair with foreground completeness barrier $\lambda_{\text{fg}}$. |

---

## 4. Walnut Architectural & `8× B300` Battle-Tested Reality Check

These lessons come directly from building and training `H4-K4` (`964.64M` total / `398.2M` active Sparse-MoE `HHAAHHAA`, `A5 -> A6 81.56% / DAVIS 90.13% -> Flagship v3`) on this exact 8× B300 server (cross-referenced with [SSL_VS_SELFKD_DESIGN.md](SSL_VS_SELFKD_DESIGN.md)):

### 4.1 Dense-Grid `HyenaND` Gets `0%` MAE Token-Drop Speedup
- Walnut's `H4-K4` trunk uses `["H", "H", "A", "A", "H", "H", "A", "A"]`: 4 of 8 blocks are **`HyenaND` 2D/3D FFT convolutions** requiring a full dense `(T, Hp, Wp)` grid.
- Pure-ViT SSL (MAE / VideoMAE / V-JEPA) achieves its `3–4×` speedup **only by dropping 75–90% of masked patch tokens** — which `HyenaND` cannot do (`0%` FLOP reduction; masked tokens remain on the dense grid).
- **Implication for Stage 1:** Do NOT waste B300 hours on naive pixel-MAE over `H4-K4` expecting ViT token-drop speeds. Instead, favor **dense-frame objectives that utilize 100% of pixels productively**:
  1. **Dense-grid EMA latent prediction** (V-JEPA style, ~`310–350 ms/step` at `512:8` — still ~200k steps in 18h!), **paired with**
  2. **Frustum-Masked Ego-Warp 4D geometry pretraining** (dense inverse depth + 6-DoF relative pose + static-world feature warping $\Delta\mathcal{F}_{t,\delta}^{\text{world}}$), **paired with**
  3. **Self-tracked pseudo-prompt conditioning** (next bullet!).

### 4.2 Solving the `L3 -> mid_corr_block -> L4..L7 GMoE` Mid-Trunk Transfer Shock
In `CorrHyena4DV3` (`models.py:22233-23827`), ALL FOUR `GMoE` layers (`blocks[4..7]`, `4 groups × 64 experts × FFN 384`, **`~600M` of `964.64M` total params!**) sit **downstream of `mid_corr_block` at `L3 -> L4`**.
- **The Trap:** If Stage-1 unlabeled pretraining runs with `mid_corr_block` bypassed (`delta_x = 0`), then `L4..L7` experts specialize for unconditioned RGB; injecting a randomly initialized `mid_corr_block` on Stage-2 transfer shocks the activation distribution into `L4..L7` and causes mass GMoE expert re-routing.
- **Two Concrete Fixes (Use Both!):**
  1. **Stage-1 Self-Tracked Pseudo-Prompt Task (Best Fix!):** Feed a **zero-SAM self-discovered frame-0 region prompt** (e.g., an Ego-Warp motion blob, superpixel/spectral cut, or synthetic depth-consistent patch) through `PromptPatchEmbed -> L0..L3 -> mid_corr_block -> L4..L7 GMoE -> MFBank -> decoder` using cycle-consistent / Ego-Warp / photometric-correspondence supervision! That pretrains **100% of all `964.64M` parameters** (`stem`, `L0..L3`, `mid_corr_block`, `L4..L7 GMoE`, `MFBank`, `decoder`) in their **exact Stage-2/3 operating regime**!
  2. **Zero-Init Residual Gate + Differential LR Handoff:** For any newly added Stage-2 head or `mid_corr_block` projection not active in Stage 1, initialize its output residual gate at `0.0` (ControlNet/ReZero style) and use **`0.25–0.5×` LR on the pretrained trunk + GMoE experts** for the first `2k–3k` Stage-2 steps while new heads train at `1.0×` LR.

### 4.3 Aux-Loss-Free Sparse-MoE Stability (`GMoE-StabV2` + `P0-2`)
DeepSeek-v3 style bias-adjusted top-$k$ routing WILL suffer dead-expert collapse or late-cooldown routing drift unless all 4 Walnut safeguards are active:
- **Router logit softcap (`3.5`)** + tiny centered **z-loss (`3e-4`)** + `gmoe_yg_softcap_c = 12.0`.
- **Freeze GMoE bias updates AND set `aux_router` LR = `0.0`** during the final `0.5%` cooldown (`--gmoe-bias-freeze-frac 0.995`).
- **Keep live routing biases in EMA/SWA** (`--ema-keep-live-route-bias`) — never let EMA lag routing biases out of phase with router weights.
- **Pure-BF16 FP8-SDPA cooldown** (`U5`, final `~2.0%` of steps) + independent S15 delayed-amax ring resets on resolution/stage changes.

### 4.4 Architecture Fixes for $M_{\text{1B/400M}} \to S_{\text{128M}}$
1. **Do NOT rely on Activation-Weighted SVD Expert Merging ($M_{\text{1B}} \to S_{\text{128M}}$):** Routed SwiGLU experts sit in unaligned permutation bases and interact non-linearly with router gates; weight-space linear averaging + SVD blurs boundary/distractor specialists. Instead:
   - Include an always-on **shared expert** in $M_{\text{1B}}$ to seed $S_{\text{128M}}$'s dense FFN, **OR** warm-start via **data-driven activation/ridge matching** on a calibration batch of target frames, then distill with **`gemini1`'s fast `G24-B / G25-C` Live-KD**!
2. **Replace Coarse `56×56` RoI-Only Masks with Sparse Bbox-Restricted `1/4`-Stride Decoding:**
   - A `56×56` RoI grid on an `800px` foreground object at `1024²` has `~14 px` cells — shredding limbs/poles and making overlapping cross-slot softmax $\sum_{k=0}^K M_{t,k}(u) = 1$ ill-defined.
   - Instead, evaluate dot-product logits $q_{t,k}^\top \mathcal{F}_t(u)$ on the **shared `1/4`-stride feature grid restricted to each slot's dilated bounding box**. Memory stays strictly $O(\sum_k \text{Area}(b_k))$ (never materializing $K \times H \times W$), edges stay crisp at `4 px` resolution, and overlapping slots share exact pixel coordinates for panoptic softmax!
3. **Root Softmax + Child Sigmoid for `P_parent`:** Let root slots compete via panoptic softmax, while child/carried/part slots ($P_{\text{parent}}(k \to j) > 0.5$) decode with per-slot binary sigmoid inside their parent's region so carried cargo doesn't oscillate against its carrier.
4. **Skip 4-Hour 2:4 Structured Sparsity as a Hard Stage-4 Requirement:** 4 hours of recovery after 50% structured pruning on a dense-mask tracker causes a 2–4 pp boundary $F$-measure cliff. Dense BF16/FP8 `128M` already targets **`188+ FPS` on B300 / `60+ FPS` on edge TensorRT** — keep 2:4 pruning as an optional post-distillation ablation only.
5. **Muon + AutoQ-VIS Pullback Compatibility:** Never apply hard periodic weight resets ($\theta \leftarrow 0.9\theta + 0.1\theta_{\text{Stage1}}$ every 3k steps) alongside Muon/OKLS — it desyncs momentum and second-order curvature state and causes 50–100 step loss spikes. Replace with **continuous anchored weight decay** toward $\theta_{\text{Stage1}}$: $\theta \leftarrow \theta - \eta \lambda_{\text{anchor}}(\theta - \theta_{\text{Stage1}})$. Restrict Muon/NorMuon strictly to `ndim == 2` hidden projections (keep AdamW on embeddings, norms, biases, MoE routers, and low-rank LoRA).
6. **Same-Gauge Resolution & Fork EMA Discipline (`P0-1` / `P0-3`):** Always lock `--model-ref-img-size 512` (FoV-normalized RoPE / 3D Fourier coordinates) when transitioning `512² -> 1024²`, run `--fork-reset-ema` on resolution forks (so EDM2/SWA decay horizons aren't squashed), and always validate at native inference resolution (`--val-img-size 1024`).

---

## 5. Exact `8× B300` Systems, Memory & Realistic Schedule Budget

### 5.1 Real Measured `8× B300` Throughput & Memory Baseline
Measured on Walnut `8× B300` (`275 GiB` usable HBM3e, `NCCL_NVLS_ENABLE=0`, `H4-K4` `965M/398M-active`):

| Regime (`8× B300`) | Current Production (`G23-B`) | Projected w/ `gemini1` `Wave G25 + G26` | Peak VRAM / GPU |
| :--- | :---: | :---: | :---: |
| **`512:8`** (`mbs=8, ga=1`, `bs=64`) | `~272 ms/st` (`1,880 fr/s`) | `~210–230 ms/st` | `~83 GB` (`~192 GB` free) |
| **`512:16`** (`mbs=4, ga=1`, `bs=32`) | `~300–330 ms/st` (`1,600 fr/s`) | `~240–270 ms/st` | `~88 GB` (`~187 GB` free) |
| **`1024:16`** (`mbs=2, ga=2`, `bs=32`, BF16+FP8-SDPA) | **`1,520–1,545 ms/st`** (`585 TF/G`) | **`~1,075–1,180 ms/st`** (`-10%` GB300 proven!) | `160.9 GB` (`-8.8 GB` w/ `G26`) |
| **`1024:16`** (`G23-A` MXFP8+NVFP4+FP8-SDPA) | `~1,380 ms/st` | **`~960–1,050 ms/st`** (sub-second on GB300!) | `~150–161 GB` |

### 5.2 Critical Systems Pitfalls Caught in the Original 168-Hour Spec
1. **Why Exp 1A (`60k` clips in `7–8h` = `3.84 s/clip`) Is Off by ~4–8×:** Running decode + `Pi4`/`VGGT` + `TrackEverything` + `DINOv3` + forward & backward `SAM 3.1 Multiplex` over `K=128` slots (`8 buckets × 16 = 1,024 bucket-frames/clip`) + `FP32` LM triangulation takes **`15–35 s/clip`** realistically (`30–70h` for 60k clips). If Lane B mining is ever run, cut to **`12k–15k` high-diversity clips** + **`K=32` (2 buckets × 16, 4× faster)** + `1/2` temporal stride for `Pi4`/`DINOv3` + producer-consumer split (`4 GPUs mining -> NVMe tar/LMDB shards`, `4 GPUs training` starting at Hour 2).
2. **`1024² × 32f/48f` Activation & Panoptic Head Blowup:** A full `1/4`-stride `K=128` panoptic softmax at `T=48` (`[B, 48, 128, 256, 256]`) is `402M` logits (`~3.2 GB` in FP32 softmax+bwd for the final head alone!) on top of 3× trunk activations. Always use **progressive resolution (`512²` for 85% -> `1024²` for 15%)** + **sparse bbox-restricted `1/4`-stride decoding** + temporal chunking/checkpointing for `T >= 32`.
3. **Mandatory `FP32` Precision Islands Inside `BF16`/`FP8` Graphs:**
   - `torch.linalg.cholesky` in 3-step LM ($\Lambda_{\text{static}}^{\text{MAP}}$)
   - Log-domain Sinkhorn / softmax scaling & `grid_sample` projective coordinate math ($\hat{K}\hat{T}\hat{d}^{-1}\hat{K}^{-1}\tilde{u}$)
   - QK-Norm variance, `RMSNorm`, and `self_kd.py` KD numerators/denominators (`FP64` DDP global denom sync)
4. **`torch.compile` Static-Shape Discipline on `sm_103a`:** Never pass dynamic active slot counts, variable `RoIAlign` shapes, or dynamic token-drop lengths into compiled graphs. Pad slots to static `K_max` with boolean masks, keep `compile_regions` strictly on static trunk/conv heads, and register `FP8-SDPA` static lengths (`G23-B` + `G26-A`).
5. **NVMe Data Pipeline & Storage Reality:** Never store loose per-frame files (destroys page cache & starves B300s). Pack all raw video clips / pre-extracted features / RLE caches into contiguous **sharded memmaps or tar/WebDataset shards** (`data=0.0 ms` verified on Walnut!). Budget **`1–2 TB`** (not `200 GB`) if caching soft logits/depth, or prefer **online Live-KD** (`0 GB` logit cache, exact post-augmentation alignment!).

### 5.3 Realistic 4-Stage `8× B300` Wall-Clock Schedule (w/ `Wave G25 + G26` Kernels)
| Stage | Objective & Resolution | Data Scale | Est. Wall Time (`8× B300`) |
| :--- | :--- | :--- | :---: |
| **Stage 1: Unlabeled Pretrain** | Dense SSL (EMA latent pred + Ego-Warp 4D + self-tracked pseudo-prompt) @ `512:8/16` | `500k–2M` raw unlabeled clips (streamed/pre-packed) | **18–24h** |
| **Stage 2: Broad Labeled Mid-Train** | `512:8 -> 512:16` constant-LR plateau (`differential LR` first 3k steps) + exact-3D motion/depth | `320k+` human-GT + `7.4k+` `foureyes` 3D (`v249+`) | **12–16h** |
| **Stage 3: HD Native `1024²` FT + Soup** | `B1` (`+16.8k` steps) + `B2` co-basin (`+7.9k` steps) -> FP64 `Soup(B1+B2)` | Strictly HD/4K human-GT + `5,060+` native `1536×1024` HD 3D | **7–10h** |
| **Stage 4: Causal `400M -> 128M` Distill** | Live-KD on labeled + semi-supervised KD on `50k–200k` unlabeled target clips (`512:16 -> 1024:16`, $\Delta t \in \{1..4\}$) | Labeled HD + unlabeled target pool | **14–18h** |
| **Total End-to-End** | **Full 4-Stage Pipeline (Teacher + `128M` Edge Student)** | — | **~52–68h (~2.5 days)** |

---

## 6. Data Inventory & Secret Weapon (`foureyes` Exact-3D Synergy)

### 6.1 Already Local & Verified on Walnut (`2026-12-10`)
- **Cleanroom Unlabeled Raw RGB (Local):**
  - `SA-V` train raw HD `.mp4` videos (`/home/catid/video_data/extracted/sav/sav_train/`, `462 GB`): **`50,583` HD videos** (`~15–20M` frames, pure RGB pixels only — zero `sav_auto` masks).
  - `COCO train2017` (`/home/catid/video_data/extracted/coco/train2017/`, `19 GB`): **`118,287` unique images** (excluding `val2017` + `lvis_val`).
  - *Scaling note from [SSL_VS_SELFKD_DESIGN.md](SSL_VS_SELFKD_DESIGN.md):* `50.6k` videos is too small on its own to beat 18h of direct supervised VOS training; **for Stage 1 to deliver large generalization gains, curate `500k–2M+` diverse raw unlabeled videos via `foureyes` first** (e.g., Kinetics/WebVid-style open-license CC video, ego-video, dashcam, sports, wildlife, indoor — strictly deduped against `val_videos.json`, `custom_val_videos.json`, `val_blocklist.json`, and `vos_firewall_v2.3_sav_lvos_r3`!).
- **Certified Labeled Stage-2/3 Corpus (Local, `v249`):**
  - **Human-GT VOS:** `SA-V` manual (`36,735` clips), `MOSEv2`, `MOSE`, `LVOS v2 train`, `LV-VIS`, `VOST` (`570`), `OVIS` (`378`), `VIPSeg` (`2,519`), `BURST`, `DAVIS-17` (~`320k` Stage-2 clips; ~`96.5k` T=16 native-1024 HD Stage-3 clips).
  - **`foureyes` Tier-A Exact-3D Blender/GSO Corpus (`v249`, `0` human labeling cost!):** **`7,408` clean clips / `4,111,442` USTAR 3D masks / `5,060` native `1536×1024` HD clips** — including `dense_swarm_24obj_64f` (identical-clone swarms), `border_flythrough_96f` (fast camera whip-pans & Dutch rolls), `bokeh_wet_mirror_64f` (exact 2-pass `IndexOB` reflections & shallow-DoF with `0.00px` reflection bleed!), plus incoming Queue X (`tiny_eyelevel_96f`, `nonrigid_deform_64f`, `shell_game_reid_128f`).
  - **Hard-Blocked Forever (NEVER TRAIN):** `val_aerial_small_v1` (`eval_only_holdout`), all `excluded_uses_sam3_or_vlm` waves (`pillar_b_*`), `sav_auto`, `val_videos.json`, `custom_val_videos.json`.

### 6.2 Why `foureyes` Exact-3D Is a Cheat Code for 4D World-Motion
Our `foureyes` Blender/GSO synthesis pipeline already generates exact 3D scene geometry — meaning **for `$0` human labeling cost**, we can export (or already have):
- **Exact pixel-level panoptic instance IDs** across 100%-occlusion re-entries (`>40f`),
- **Exact 3D inertial `moving` vs `stationary` ground truth** (both articulated part motion & centroid translation!),
- **Exact metric depth $D_t$ and exact camera $SE(3)$ pose $T_{c_t \leftarrow w}$** to directly supervise the 2M Ego-Warp Neck without neural depth drift,
- **Exact negative examples for shadows & mirror reflections** (`bokeh_wet_mirror_64f`), plus a **zero-cost exact-GT automated evaluation suite** to complement real-video probes!

---

## 7. Automated Evaluation Gates & 30-Clip Golden Micro-Probe

Track alongside Walnut's frozen **325-video strict causal streaming sVOS suite** (`DAVIS-17` 30v + `LVOS v2` 140v + `SA-V` 155v = `593` objects, `sav_fps=6`):
1. **PTIR (Palindrome Tubelet Identity Rate):** % of tracked slots achieving $\text{3D-Tubelet-IoU} \ge 0.80$ with `0` ID switches between forward ($1 \to T$) and reversed ($T \to 1$) causal passes (**Gate:** $\ge 85\%$ teacher, $\ge 80\%$ `128M` student).
2. **FPR@Static (Camera-Pan / Parallax / Rolling-Shutter Null Test):** False-positive `moving` rate on real static-scene pans + synthetic homography warps + `foureyes` static camera flythroughs (**Gate:** $\le 1.5\%$).
3. **Cutout-ReID@12f:** Exact pre-occlusion ID recovery within 2 frames after 12-frame depth-ordered full occlusion (**Gate:** $\ge 88\%$ teacher, $\ge 80\%$ `128M` student).
4. **Static Bundle-Adjustment Residual Drop:** Epipolar reprojection RMSE reduction after masking predicted `moving` slots.
5. **30-Clip Real-Video Golden Micro-Probe (90 min human effort):** 3 sparse keyframes × 30 adversarial real clips (fast pans, identical clones crossing, carried cargo, glass/shadows) scoring `STQ`, `OWTA`, and `Motion F1` (strictly held out in `val_blocklist.json`).

---

## 8. Resume Checklist (Exact First Steps When We Pick This Up)

Before writing training code or spending GPU hours, resolve these 3 decisions and run 3 fast Hour-0 probes:

### Decisions to Lock With User
1. **Task Scope:**
   - **(a) Prompted sVOS only** (pushing frozen 325v benchmark `83–84%+ -> 86%+` -> `128M` student),
   - **(b) Open-world prompt-free panoptic tracking + 3D `moving`/`stationary`**, or
   - **(c) Unified dual-mode** (shared `H4-K4` trunk + Ego-Warp Neck + `PtrDistBank`, with both prompt encoder & newborn proposer head).
2. **Purity Lane:** **Lane A (100% Zero-SAM Cleanroom)** vs. **Lane B (Quarantined Foundation-Pretrained Non-Commercial Track)**.
3. **Unlabeled Video Corpus Sourcing:** Dispatch `foureyes` to curate & firewall-dedup a **`500k–2M` clip raw unlabeled HD video corpus** (packed into contiguous memmap/WebDataset shards, zero eval overlap) so Stage 1 isn't limited to the `50.6k` local SA-V RGB videos.

### Hour-0 Pre-Flight Technical Steps
1. **Port `gemini1` `Wave G25 + G26` (`origin/exp/alf-128m @ d1075f4`) + `G27`** onto Walnut first — cuts `1024:16` step time by ~`10–12%` (toward `~1.0s/st`), saves `~8.8 GB` VRAM, and unlocks `G24-B / G25-C` fast `400M -> 128M` Live-KD!
2. **Run a 4-hour `512²` Ego-Warp Neck Ablation (`Exp 2` compressed):** Prototype the **2M Frustum-Masked Ego-Warp Neck** (with Section 3 Patch **M7**: depth-consistency disocclusion gate, clamped $\Delta\tau$ FiLM, time-indexed ring buffer) on `foureyes` exact-3D + real VOS and verify ONNX/TensorRT `FP16`/`FP8` export before committing to full Stage-1 pretraining.
3. **Run a 6-hour Stage-1 -> Stage-2 Transfer Micro-Test (`512:8`):** Verify that **Stage-1 self-tracked pseudo-prompt + Ego-Warp pretraining** transfers cleanly through `mid_corr_block -> L4..L7 GMoE` with **zero GMoE dead-expert spike** and strictly beats a matched-compute from-scratch control on the frozen validation suite before scaling Stage 1 to 24h on 500k–2M unlabeled clips.
