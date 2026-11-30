# Gen 10 `70–75%+` Primary / `88%+` Custom VOS Architecture Frontier

**Author:** `video-arch-scout` (Gen 10 CPU Frontier Council — Mission #2, `#887`)
**Date:** 2026-11-30
**Hardware Target:** `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e/GPU), `600.0 s` fixed wall-clock training (`120 s` Gen 10A screens)
**Baseline Audited:** Gen 8B `600 s` (`g8b_4 = 60.19%` Pri / `79.64%` Cust; `g8b_6 = 59.96%` Pri / `80.96%` Cust; `g8b_7 = 59.94%` Pri / `80.97%` Cust), Gen 9A `120 s` (`g9a_1..8`), live Gen 9B `600 s` (`results_vos/specs/gen9b_full.json`, `fast2tap_v2 + v9_longsav + IC2 + S8Win2 + Triton-Q8 + 640² Wave-10 + Gluon GDN2/NVFP4`)
**Hard Invariants (100% Enforced Across Every Proposal):**
- **100% From-Scratch Policy:** Strictly **ZERO** SAM 2 / SAM 2.1 weights or teacher/feature distillation, **ZERO** DINOv2 / DINOv3 / SigLIP weights, **ZERO** forbidden datasets (`pvsg`, `visor`, `tao`, `ego4d`, `epic`, `ava`, `hacs`).
- **Systems & Optimizer Contract:** `~395–405M` total parameters, **`>= 94%` clean 2D matrices**, **`48/48` Tier-1 MXFP8/NVFP4** trunk partitioning (`6` matrices/rank, **`1.0000×`** cubic & numel ZeRO-1 parity), original **`nn.GroupNorm`** on all 2D convs (zero `RMSNorm2D`), zero `QuACK`, zero `DDP(static_graph=True)` unused parameters, and **exact `K=1` mathematical equivalence** for strict single-object evaluation.

---

## Executive Summary

Gen 8B (`60.19%` Primary / `80.97%` Custom) and Gen 9B (`~64–66%` Primary / `~83–85%` Custom projected) have pushed **single-object, open-loop, `s=16`-recurrent `CorrHyena4DV3`** close to its architectural ceiling. Reaching **`70–75%+` Primary Macro `J&F`** (on strict `K=1` eval, with an extra `+1.5–3.0 pp` optional bonus on native multi-object videos) and **`88%+` Custom `J&F`** inside the same `600.0 s` 8× B300 wall-clock requires **three orthogonal structural paradigm shifts**:

1. **Pillar 1 — Multi-Object Joint-Track Shared-RGB Trunk (`K=2..3` Co-Visible Tracks Sharing ONE `385.9M` Trunk + Cross-Object Softmax Competition, `+3.5–5.5 pp` Pri `K=1` / `+3.0–4.5 pp` Cust):**
   - **Smoking-Gun Corpus Finding:** Our live `train_manifest_v9_mevis_lvis_longsav.json` (`92,132` clips, `57,784` unique RGB clips) **ALREADY** contains **`67.91%` (`62,570`)** frame-aligned `K>=2` sibling tracks in `data.py`'s zero-rebuild CSR table (`99.2%` of `sav_long` with `97.0% K>=3`!, `100%` of `lvis_pseudo`, `92.9%` of `bdd100k_mot`, `88.0%` of `trackingnet`, `87.8%` of `mevisv2`, `86.3%` of `vidor`). Yet `CorrHyena4DV3` injects a single binary `prompt_mask` at Layer 0, forcing **one full `398M` (`~93%` of total FLOPs!) trunk pass per object**.
   - **Solution (`G10-M1` `IDBank-SharedTrunk-CorrGDN2`):** Inject all `K` prompts jointly at `t=0` via a permutation-symmetric **Orthogonal ID Bank** (`n_prefix = 4 obj anchors + 4 registers = 8`, preserving exact `L_q = 8200 / L_kv = 2824` cuDNN FP8 SDPA & MXFP8 shapes!), run the `8`-block `D=2048` trunk **ONCE (`1.00×`)**, and run `K`-batched `MidCorr + DiscMF + Triton-Q8 + ObjCrossAttn` + shared-RGB `Fast2Tap-v2` with exact log-space `soft_aggregate_logits([0, l_1, ..., l_K])`.
   - **Payoff:** **`~2.5–2.8×` supervised object tracks per second** (natural siblings + batch object-paste on `K=1` clips) plus explicit pixel-wise `(K+1)`-way competition for only **`+7.4–11.8%` FLOPs (`+9–13 ms/step`)** — while maintaining **100.0% exact `K=1` binary sigmoid equivalence** at single-object eval! (And on Primary Val, where **`69.2%`** of tracks share `331` unique RGB clips, optional multi-object eval gives an extra `+1.5–3.0 pp` AND `1.7×` faster inference.)

2. **Pillar 2 — Hierarchical `s=16 + s=8` Recurrent Memory (`DiscMF` + `ObjPtrBank(M=16)` + `MemQualityHead` 4-Bank Gate + `S8-RecMem`, `+2.5–4.0 pp` Pri / `+4–6 pp` `SA-V`/`LVOS`/`rJ`):**
   - Graft the **four strictly teacher-free Wave-15..17 memory engines** from `hyena_attn_128m/src/models/temporal_mem_attn.py` directly into our clip-parallel `CorrHyena4DV3` (`< 3.5 ms/step` total, preserving B300 clip-parallel TensorCore saturation!):
     - **`DiscMF-Triton` (`D_p=64`, `+0.5 ms`):** Diagonal Ridge-LDA (`O(D_p)` — avoiding `g9a_5`'s slow `64×64` Cholesky!) + 2-step damped hard-negative Huber imprint + online occlusion-frozen MIRAS-Yaad/ETTT fast weights + `O(K)` leave-one-out margin.
     - **`ObjPtrBank (M=16)` + `ObjCrossAttn` (`+0.6 ms`, `0.0084 MB/obj`):** Permanent prompt pointer + `6` recent stride-1 + `10` long-horizon stride-8 pointers + masked `K`-object self-attention & `topk(2)` prototype competition.
     - **`MemQualityHead (pred_iou + pred_occ)` (`+0.15 ms`, `+44K` params, `0 B` state):** Unified `q_t = pred_iou * pred_occ` driving a sign-safe `tanh(mem_qual_gate)` across **all 4 memory write gates** (`GDN2` Layer 5 freeze, `MFBank` selection, `DiscMF` online step size, `ObjPtrBank` admission).
     - **`S8-RecMem` (`+1.5 ms`):** Upgrades Gen 9's fixed-window `S8Win2` with `s16→s8` flow-warped prior + half-shifted `8×8` window block + **`LiVOS`-style `O(1)` `s=8` Gated Linear Matching (`d=64`, `4 KB/obj`)**, delivering **infinite spatial search radius at `64×64` (`8×8 px`) resolution** for `<0.5%` tiny `SA-V`/`LVOS` objects!

3. **Pillar 3 — Closed-Loop Upper Trunk (`Blocks 4..7`) Feedback & `v0_resid`-Fixed Foreground-Sharpened `AsymKV-v2` (`+1.5–2.8 pp` Pri, Closes `J` vs `F` `-7.0 pp` Gap):**
   - **Codebase Forensic Catch (`models.py:17703`):** In Gen 9A `g9a_5`, enabling `asym_kv_topk_k=64` silently **disabled `v0_resid` on BOTH deep attention blocks `6` and `7`** (`and not (int(config.asym_kv_topk_k) > 0 and bi > self.mid_requery_idx)`), confounding the ablation.
   - **Solution (`G10-M3`):** (a) Feed mid-trunk `[p_mid, top1-top2 uncertainty, disc_margin, s8_prior, pred_iou]` back into Block 4 AND refresh the `4` object anchor prefix tokens at midpoint `Block 3→4`; (b) fix `AsymKV-v2` to gather matching `v0` tokens via the same `topk_idx` (`v0_resid` 100% preserved, FP8 SDPA shapes `(8200, 3272)` / `(12808, 5080)` whitelisted); and (c) add **zero-extra-param Stochastic `25%` `Recycled-Top2` (`Blocks 6..7` Only)** feeding Pass-1 decoded `s=4→s=16` masks + uncertainty back into Blocks `6..7` (`+6%` avg train cost, `0` extra Tier-1 params!).

---

## 1. Executive Diagnosis: Quantified Failure Modes & Clean-Room Transfer Audit

### 1.1 Hard Forensic Breakdown of Gen 8B (`600 s`) & Gen 9A (`120 s`) Bottlenecks

From our verified `summary.json` logs (`results_vos/gen8b_full/`, `results_vos/gen9a_screen/`) and full-manifest structural audits (`data/manifests/`):

| Metric / Failure Slice | `g8b_4` (`2-Tap`, `5,057` st) | `g8b_6` (`2-Tap+IC2`, Dual-Crown) | `g9a_1 / g9a_7 / g9a_8` (`120 s`) | Structural Root Cause Even After Gen 9B |
|---|---:|---:|---:|---|
| **Primary Macro `J&F` (EMA / Comp+TTA)** | `56.73%` / **`60.19%`** | **`57.04%`** / `59.96%` | `49.10` → `53.12%` (`g9a_1`) / `52.72%` (`g9a_7`) | Single-object `1×` trunk throughput + open-loop upper trunk |
| **`J` vs `F` Split (Pri EMA)** | `53.22%` / `60.25%` (**`-7.03 pp`**) | `53.50%` / `60.58%` (**`-7.08 pp`**) | `~7.0 pp` `J < F` gap persists | Edges sharp (`Fast2Tap+Sobel`), but interior region completeness drops on articulated/multi-part objects (`Blocks 4..7` lack mask feedback + `AsymKV 2×2` blurs foreground!) |
| **`DAVIS-17` vs `SA-V` vs `LVOS v2` (EMA)** | `69.33` / `50.11` / `50.76%` | **`70.54`** / `49.65` / `50.93%` | `g9a_4` (`v9` manifest) lifts `SA-V` `+2.70 pp` | `SA-V` (`J=45.7, F=53.6, occ=73.5%`, `51.2% <0.5%` area, `stride=63.4`) & `LVOS v2` (`J=47.4, F=54.4, occ=77.5%`) suffer tiny-object collapse, uncalibrated memory write during occlusion, & lookalike ID drift |
| **`reappear_J` (Pri EMA)** | `36.36%` (`SA-V 33.5%`) | **`37.48%`** (`SA-V 34.7%`) | `g9a_7` (`S8Win2`) `+1.58 pp rJ` | `MFBank` keeps only `2` dense frames (`t_prev, t_best`); no `M=16` strided `ObjPtrBank`, no `DiscMF` fast weights, uncalibrated `GDN2` freeze |
| **Hard Crowded Custom (`MOSEv2` / `DanceTrack`)** | `~55.7%` / `~54.5%` | `55.65%` / `54.09%` (`drift=-13.7`) | `g9a_8` (`IC2`) `#1` Cust `76.42%` | Zero explicit cross-object softmax competition (`[BG, obj_1..K]`) & zero `ObjCrossAttn` during training! |
| **Articulated / Tiny Custom (`youtube_ugc_4k`, `synth_100`, `fred`)** | `~53%` / `~62%` / `~54%` | `J/F = 44/62`, `48/77`, `16/93` | — | `s=16`-only recurrence + non-recurrent `S8Win2` fixed `8×8` windows drop tiny fast-moving parts |
| **Multi-Object Sibling Utilization (`v9` Train)** | `1.00×` (`L_dist` passive only) | `1.00×` (`L_dist` passive only) | `1.00×` (**`67.91%` siblings unused as targets!**) | Early binary `prompt_mask` at Layer 0 locks the `385.9M` (`93%` FLOP) trunk to `1` object/forward! |

### 1.2 Exact Multi-Object Corpus Anatomy (Live Zero-Rebuild Measurements)

Direct metadata scan of our live manifests (`data.py:585` exact `(bucket, dataset, video, clip_base, frame_indices)` key):

| Manifest | Total Tracks | Unique RGB Clips | Tracks w/ `K>=2` | Tracks w/ `K>=3` | Natural Mean `K` (`cap=3`) | Top Multi-Object Sources (`K>=2` / `K>=3`) |
|---|---:|---:|---:|---:|---:|---|
| **`train_manifest_v9_mevis_lvis_longsav.json`** | **`92,132`** | `57,784` | **`62,570` (`67.91%`)** | **`17,848` (`19.37%`)** | **`1.873×`** (`2.5–2.8×` w/ paste!) | `sav_long` (**`99.2%` / `97.0%`**), `lvis_pseudo` (`100%`), `bdd100k_mot` (`92.9%`), `trackingnet` (`88.0%`), `mevisv2` (`87.8%` / `58.2%`), `vidor` (`86.3%`), `lvvis` (`51.0%`), `sav` (`46.8%`) |
| **`val_videos.json` (Primary Val)** | **`598`** | **`331`** | **`414` (`69.2%`)** | `252` (`42.1%`) | `1.81×` avg/clip | `davis2017` (`80.3%`, `2.20×`), `sav` (`75.1%`, `1.89×`), `lvos_v2` (`59.0%`, `1.64×`) |
| **`custom_val_videos.json` (Custom Val)** | **`1,285`** | **`1,276`** | `15` (`1.2%`) | `9` (`0.7%`) | `1.01×` avg/clip | Almost strictly single-object (`K=1`) — proves `K=1` parity is mandatory! |

> **Critical Eval Fairness Protocol:** Because Primary Val is currently benchmarked as `598` independent single-object queries AND Custom Val is `98.8%` single-object (`K=1`), **every Gen 10 model MUST be judged on strict `K=1` single-object eval (`soft_aggregate_logits([0, l_1]) == sigmoid(l_1)`)** for apples-to-apples headline comparison against Gen 8B/9B! Native multi-object joint inference (`K>1` across Primary Val's `331` unique RGB clips) MUST be reported as a **separate** secondary metric (`MO-Joint Eval`) so we never conflate training gains with multi-prompt eval privilege.

### 1.3 Clean-Room Transfer Audit of `hyena_attn_128m` (Wave-14..17)

Our audit of `.cache/video_model_repo/hyena_attn_128m` (`71.13%` 5-ds from random init, `72.09%` R17, `72.94%` TTA) reveals **exact architectural transfer value** vs **strictly forbidden components**:

| Component in `hyena_attn_128m` | Status on `walnut` | Measured Signal (R14–R17) | Exact Port Strategy for `walnut` Gen 10 |
|---|---|---|---|
| `SAM-2.1 Large` feature KD (`stop=0.65`) | **STRICTLY FORBIDDEN** | Distillation shortcut | **NEVER USE — 100% teacher-free from scratch!** |
| `K=3` Shared-RGB Multi-Object Training + `soft_aggregate_logits` + `compute_other_masks` | **100% TRANSFERABLE** | Core driver of multi-object separation & `3×` object supervision | **Pillar 1 (`G10-M1`)** via Orthogonal ID-Bank into shared `398M` trunk + exact log-space soft-aggregation |
| Wave-15 `DiscMFBankCorr16` (`D_p=64` diag Ridge-LDA + 2-step Huber imprint + online occlusion-frozen Yaad-ETTT + `O(K)` margin) | **100% TRANSFERABLE** | `+1.1 pp` on occlusion/distractors, `<0.5 ms` | **Pillar 2 (`G10-M2`)** inside `MidTrunkDualCorrBlockV4` (`DiscMF-Triton`) |
| Wave-16 `ObjPtrBank (M=16)` + `ObjCrossAttn` (`topk(2)` LOO margin + masked `K`-obj self-attn) | **100% TRANSFERABLE** | `obj_cross_gamma` opened `+0.0576`; `0.0084 MB/obj` | **Pillar 2 (`G10-M2`)** paired with `K=2..3` joint tracks + `T=8→16` long horizon |
| Wave-17 `MemQualityHead` (`pred_iou + pred_occ` + `tanh(mem_qual_gate)` 4-bank gate) | **100% TRANSFERABLE** | **`+0.19` 5-ds / `+0.42` 3-std** across BOTH `SPRINT` & `H-G-H-A` (`+44K` params, `0 B` state!) | **Pillar 2 (`G10-M2`)** gating `GDN2` freeze, `MFBank`, `DiscMF`, and `ObjPtrBank` simultaneously! |
| Wave-15 `O(HW)` `_warp_prev_mask_s8` + `UncIterCorr2Pass` (`1 - (p_top1 - p_top2)`) | **100% TRANSFERABLE** | Crisp `s=8` motion continuity & multi-object boundary uncertainty | **Pillar 2 (`S8-RecMem`)** + upgrades our `IC2` binary uncertainty `4p(1-p)` to multi-object `1 - (p_top1 - p_top2)` |
| Frame-sequential `t=0..T-1` backbone/propagator Python loop | **DO NOT PORT AS-IS** | Hurts GPU occupancy at `400M` scale on B300 | Keep our clip-parallel `2H:2G:4A` MXFP8/Gluon trunk; run ONLY tiny `C=64..256` memory scans causally in Triton! |

---

## 2. Pillar 1: Multi-Object Joint-Track Shared-RGB Trunk (`K=2..3`) & Cross-Object Softmax Competition

### 2.1 Why Sharing the `385.9M` Trunk Is the Single Highest-ROI Compute Multiplier on 8× B300

Exact forward FLOP accounting of live `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` (`512²`, `T=8`, `L_q = 8200`, `L_kv = 2824`, `est_fwd_gflops_per_clip = 6,783 GFLOPs`):

| Submodule | Params | Share of Params | Fwd GFLOPs / Clip (`512² T=8`) | Share of FLOPs | Scaling Under Shared-Trunk `K=3` |
|---|---:|---:|---:|---:|---|
| **`8` Trunk Blocks (`2H:2G:4A`, `D=2048`, `d_ff=7680`)** | **`385.88M`** | **`96.81%`** | **`~6,340`** *(MLP `4,127` + QKVO `1,454` + SDPA `759`)* | **`93.5%`** | **`1.00×` (SHARED!)** |
| **`HighResBoundaryStem` + `PromptPatchEmbed` + `corr_enc`** | `1.92M` | `0.48%` | `~118` | `1.7%` | **`1.00×` (SHARED!)** |
| **`AnchorCV_in` + `AdjCorr_in` + `MidTrunkDualCorrBlockV3`** | `6.14M` | `1.54%` | `~145` | `2.1%` | `~2.1×` (shared `phi`, `K`-batched corr/memory) |
| **`SimpleFPNSkipDecoderV2` (`Fast2Tap-v2` + `S8Win2`/`IC2`)** | `4.63M` | `1.16%` | `~180` | `2.7%` | `~1.8×` (shared RGB skips/taps, `K`-batched `d=128` head) |
| **TOTAL (`K=1` → `K=3` Shared Trunk)** | `398.57M` → **`401.2M`** | `96.8%` → **`96.2%`** 2D | `6,783` → **`~7,315`** (**`+7.8%`!**) | `100%` | **`+7.8%` FLOPs for `2.5–3.0×` object tracks/step!** |

**Implication:** Running `K=3` objects independently would cost `3.00×` FLOPs (`20,349 GFLOPs/clip`). Sharing the `385.9M` RGB trunk + RGB stem/FPN costs **`1.078×` FLOPs** (or `~1.11×` with `IC2 + S8Win2`), giving a **`~2.3–2.6×` net increase in supervised object tracks per second** inside the exact same `600.0 s` 8× B300 budget — **BEFORE** even counting the representation-quality jump from explicit pixel-wise cross-object competition!

### 2.2 Three Multi-Object Trunk Architectures Compared (AOT/DeAOT vs Split-Trunk)

| Design | Prompt Injection into `385.9M` Trunk | Trunk Compute (`K=3`) | `48/48` Tier-1 & `1.0000×` ZeRO-1 | `K=1` Strict Eval Parity | Arbitrary `K=20` Eval Speed | Risk / Verdict |
|---|---|---|---|---|---|---|
| **Design 1A: `IDBank-SharedTrunk-CorrGDN2` (AOT-Style Shared `8`-Block Trunk)** | Orthogonal ID-Bank `E_id [K_max, D]` painted at `t=0` + `4` obj-anchor prefix tokens (`n_prefix=8` unchanged!) + ID-tagged mid-trunk feedback | **`1.00×`** (`+9–13 ms/step` total) | **100% Exact** (`48/48`, `1.0000×`) | **100% Exact** (`slot 1` + `20%` `K=1` train mix) | Chunked `K_max=4` (`4×` faster than `K=1`!) | **P0 RECOMMENDED** — keeps full deep trunk prompt-awareness that beat prompt-free encoders by `+3–5 pp` in Gen 4–6! |
| **Design 1B: `Split-6+2` (Prompt-Free Blocks `0..5` + `K`-Batched Upper Blocks `6..7`)** | Prompt-free `Blocks 0..5`; `Blocks 6..7` expanded `[B*K, ...]` | `1.50×` (`+38–45 ms/step` at `D=2048`!) | Exact (`48/48`) | **100% Exact** | `~2.5×` faster | **NOT recommended at `D=2048`** — `+40 ms` wipes out `35%` of `600 s` steps! (Only viable if `K=2` cap `+25%`.) |
| **Design 1C: `DeAOT-DualStream` (Prompt-Free `8`-Block Visual Trunk + Parallel `d_id=256` Gated ID Stream)** | Visual trunk `Blocks 0..7` **100% prompt-free**; lightweight `d_id=256` gated ID propagation stream coupled at Layers `{2, 4, 6, 7}` | **`1.00×` visual** (`+11–16 ms/step` total) | **100% Exact** (`48/48`, `1.0000×`) | **100% Exact** | **`~5–8×` faster** (unlimited `K`!) | **P1 GEN 10A ABLATION** — ideal for `K=4..6` & `K=20` deployment if `from-scratch` visual trunk matches 1A within `0.5 pp`! |

### 2.3 Exact Mathematical & Tensor Specification of Design 1A (`IDBank-SharedTrunk-CorrGDN2`)

1. **Input Batch Contract (`VOSMultiObjBatch`, Zero Disk Rebuild!):**
   - `frames_rgb`: `[B, T, 3, H, W]` (BF16 normalized — **loaded ONCE**, zero extra RGB I/O!).
   - `prompt_masks`: `[B, K, H, W]` (`K = K_max = 3` default, `{0, 1}` at `t=0`, padded slots strictly `0.0`).
   - `target_masks`: `[B, T, K, H, W]` (`{0, 1}`, mutually disjoint at every pixel via occlusion-ordered compositing).
   - `valid_objects`: `[B, K]` (`bool`; slot 0 always True, slots `1..K-1` True for real siblings or synthetic pasted objects, False for padding).
   - `present_masks`: `[B, T, K]` (`bool`), `valid_frame_mask`: `[B, T]` (`bool`), `ignore_pixel_mask`: `[B, T, 1, H, W]` (`bool | None`).
   - **Zero-Rebuild Data Assembly (`data.py:596–624`):**
     - `data.py` already maps every clip `i` to exact-frame-aligned siblings `self._sib_indices[lo:hi]` (`67.91%` of `v9` clips!). Instead of bitwise-ORing them into a passive `distractor_mask`, `read_multiobj_into()` reads up to `K-1` distinct sibling mask rows (`masks.bin` bitpacked = `262 KB`/sibling, `0` RGB reads!) plus their `present.bin` rows.
     - **Online `B1-MultiObj` Batch Object-Paste (lifts `K=1` clips from `32.1%` → `0%` wasted slots, `<0.15 ms` on GPU!):** On `p_paste = 0.65` of clips with `K_active < K_max`, take a visible object track from clip `(b + 1) % B` in the same GPU batch, apply a consistent random scale/translation across `t=0..7`, alpha-paste its RGB onto `frames_rgb[b]` with 2-px feathered edges, place it in slot `k_new`, set `valid_objects[b, k_new] = True`, and punch out its foreground from occluded lower-depth slots `target_masks[b, :, k_old] *= (1 - m_pasted)`! This simultaneously **teaches real partial occlusion + multi-object competition** at `0` CPU cost!

2. **Permutation-Symmetric Orthogonal ID-Bank Prompt Injection (Preserves `1.00×` Trunk & `n_prefix = 8`!):**
   - Learnable orthogonal bank $E_{\text{id}}^{\text{s4}} \in \mathbb{R}^{K_{\text{bank}} \times c_4}$, $E_{\text{id}}^{\text{s16}} \in \mathbb{R}^{K_{\text{bank}} \times D}$ ($K_{\text{bank}} = 4$, initialized with QR-orthogonal rows, `wd=0.0`, AdamW, `_no_muon=True`), plus a dedicated `e_empty` vector for padded slots.
   - **Random Slot Permutation (Training Only):** Draw a random permutation $\pi_b \in S_{K_{\text{bank}}}$ per clip (`p_canonical = 0.25` keeps $\pi = \text{id}$ and `p_k1_drop = 0.15` trains pure `K=1` clips using slot 0 so `K=1` eval is 100% in-distribution!).
   - **Stem & PatchEmbed (`t = 0` only, `1×` RGB cost):**
     $$P_{\text{s4}}(b, y, x) = \sum_{k=0}^{K-1} \mathbb{I}[\text{valid}_{b,k}]\, m_{b,k}^{(0,\text{s4})}(y, x)\, E_{\text{id}}^{\text{s4}}[\pi_b(k)], \qquad P_{\text{s16}}(b, y, x) = \sum_{k=0}^{K-1} \mathbb{I}[\text{valid}_{b,k}]\, m_{b,k}^{(0,\text{s16})}(y, x)\, E_{\text{id}}^{\text{s16}}[\pi_b(k)]$$
     Inject `P_s4` into `f_s4[:, 0]` (zero-init residual gate) and `P_s16` into `x[:, 0]` (`PromptPatchEmbed`). Because `f_s2, f_s4, x` remain `[B, T, ...]` (NOT `[B*K, ...]`), **the entire `8`-block `D=2048` trunk runs exactly ONCE (`1.00×`)**!
   - **Exact `n_prefix = 8` Per-Object Anchor Prefix (`L_q = 8200, L_kv = 2824` Unchanged!):**
     - `PromptAnchorTokenizerMO` pools `1` rich FG-prototype token per slot `k ∈ {0..3}` from `(f_s4[:, 0], prompt_masks[:, k])` + adds $E_{\text{id}}^{\text{s16}}[\pi_b(k)]$ (or `e_empty` if `k >= K` or `~valid_objects[:, k]`), concatenated with `4` global register tokens → **`n_prefix = 4 + 4 = 8` tokens**! Every cuDNN FP8 SDPA plan, MXFP8 `M % 32 == 0` alignment, and Gluon `tcgen05` `GDN2` tile shape remains **100% identical to Gen 9B**!

3. **Shared-`phi` `K`-Batched Input/Mid Correspondence + `ObjCrossAttn` + ID-Tagged Trunk Feedback:**
   - Compute `phi_in [B, T, Hp, Wp, 192]` and `phi_mid [B, T, Hp, Wp, 192]` **once** (`1×`).
   - Run `AnchorCV2`, `MFBank`, `DiscMF` (§3.2), and `Triton-Q8` across `[B*K, T, Hp, Wp, C]` (using shared `phi` broadcast — zero `phi` duplication!).
   - Compute exact **Cross-Object Competitive Features** at `s=16`:
     - `other_masks`: `compute_other_masks(p_mid, valid_objects)` = `(sum_j (valid_j * p_j) - p_k).clamp(0, 1)`.
     - **O(NK) Leave-One-Out Prototype Margin** (`ObjCrossAttn` from `temporal_mem_attn.py:3280–3450`):
       1. Pool mask-weighted object queries $q_{b,t,k} \in \mathbb{R}^{256}$ for each active object (`k ∈ 0..K-1`).
       2. Run 1-layer **masked `K`-object self-attention** with mask `attn_mask[i, j] = (valid_i & valid_j) | (i == j)` — guarantees **exact padded-slot invariance** and `K=1` identity!
       3. Compute pixel-to-object cosine scores $s_{b,t,k}(n) = \langle \hat{\phi}_{b,t}(n), \hat{q}_{b,t,k} \rangle$ and leave-one-out margin $m_{b,t,k}(n) = s_{b,t,k}(n) - \max_{j \ne k, \text{valid}_j} s_{b,t,j}(n)$ via `topk(k=2)` (reduces to $s_{b,t,0}(n)$ when `K=1`!).
   - **ID-Tagged Re-Projection Into Shared `D=2048` Trunk (`Block 3 → 4`):**
     $$\tilde{h}_{b,t,k}(y,x) = \text{Norm}(\text{mid\_feats}_{b,t,k}(y,x)) + E_{\text{id}}^{\text{mid}}[\pi_b(k)]$$
     $$\Delta X_{\text{mid}}(b, t, y, x) = \tanh(\gamma_{\text{mid}})\,\text{Proj}_{\text{back}}\!\Big(\sum_{k=0}^{K-1} \alpha_{b,t,k}(y,x)\, \tilde{h}_{b,t,k}(y,x)\Big), \qquad \alpha_{b,t,k} = \frac{\mathbb{I}[\text{valid}_{b,k}]\, (p_{b,t,k} + \epsilon)}{\sum_j \mathbb{I}[\text{valid}_{b,j}]\, (p_{b,t,j} + \epsilon)}$$
     **Why this works:** At every pixel `(t, y, x)`, the winning object's correlation features AND its orthogonal ID tag $E_{\text{id}}^{\text{mid}}[\pi_b(k)]$ enter Blocks `4..7`, while overlapping collision pixels carry a weighted superposition of both competing IDs so `FA3D` Blocks `6, 7` actively disambiguate colliding siblings!

4. **Shared-RGB Multi-Object `Fast2Tap-v2` Decoder & Exact Log-Space `soft_aggregate_logits`:**
   - Compute trunk tap projections (`tap3, tap7 → f16_shared [BT, 256, 32, 32]`) and stem skip projections (`f_s4 → p4_shared [BT, 128, 128, 128]`, `f_s2 → p2_shared [BT, 64, 256, 256]`) **ONCE (`1×`)**.
   - Condition each object `k ∈ {0..K-1}` at `s=16` via `readout_k = f16_shared + FiLM_id(k) + corr_readout_k + obj_cross_broadcast_k` (`[BT*K, 128, 32, 32]`), upsample `s=16 → s=8 → s=4` with lightweight `d_mo = 96/64` per-object fusion (broadcasting `p4_shared`), optionally run `S8-RecMem` (§3.3) & multi-object `IC2` using **Top1-Top2 margin uncertainty** $u_{\text{mo}} = 1 - (p_{\text{top1}} - p_{\text{top2}})$, and apply shared `s=2` convex upsampling (`Fast2Tap-v2`) to emit per-object logits `obj_logits [B, T, K, H, W]`.
   - **Exact Log-Space Soft-Aggregation (`base_vos.py` exact math):**
     $$\text{agg\_logits} = \big[\,\underbrace{0}_{\text{BG}},\; \tilde{\ell}_1,\; \dots,\; \tilde{\ell}_K\,\big] \in \mathbb{R}^{B \times T \times (K+1) \times H \times W}, \qquad \tilde{\ell}_k = \begin{cases} \ell_k & \text{if } \text{valid}_k \\ -\infty & \text{if } \neg\text{valid}_k \end{cases}$$
     **Mathematical Proof of Exact `K=1` & Padded-Slot Invariance:**
     - Setting `valid = [True, False, False]` yields `softmax([0, l_1, -inf, -inf]) = [1/(1+e^{l_1}), e^{l_1}/(1+e^{l_1}), 0, 0] = [1 - σ(l_1), σ(l_1), 0, 0]` — **bit-exact equivalence to binary VOS!**
     - Adding `0` to BG fixes the gauge freedom of `(K+1)`-way softmax, making every per-object logit $\ell_k$ directly calibrated as log-odds vs background!

5. **Exact Multi-Object Competitive Loss (`VOSMultiObjLossQ4`) & `DDP(static_graph=True)` Safety Proof:**
   - **Term 1 — Joint `(K+1)`-Way Competitive Pixel CE + Hard-Pixel Focal (`λ_ce = 1.0`):**
     $$\mathcal{L}_{\text{joint-CE}} = \text{CE}\big(\text{agg\_logits},\, y_{\text{cls}} \in \{0, 1, \dots, K\}\big) \quad \text{(masked by } \text{valid\_frame} \land \neg\text{ignore}\text{)}$$
     Because every pixel has ONE ground-truth class $y_{\text{cls}} \in \{0..K\}$, if object 2 hallucinates onto object 1's pixel, $\mathcal{L}_{\text{joint-CE}}$ simultaneously pushes $\ell_1 \uparrow$ and $\ell_2 \downarrow$ with exact coupled gradients!
   - **Term 2 — Per-Valid-Object Binary Lovász-Hinge + Boundary-Weighted Dice (`λ_obj = 1.0`):**
     Run our existing pure-Triton `VOSLossQ4` (`loss_kernels_q4.py`) on the `B*K` per-object logits `obj_logits` with per-slot weight `w_{b,k} = valid_objects[b, k] / max(1, sum_j valid_objects[b, j])` (normalized per clip so `K=3` clips don't `3×` dominate gradient norm over `K=1` clips, OR `sqrt(K_active)` weighting to reward rich multi-object scenes!).
   - **Term 3 — Explicit Sibling Competition Margin (`λ_comp = 0.25`):**
     On every pixel belonging to valid object $k$, penalize the strongest rival object $j \ne k$:
     $$\mathcal{L}_{\text{comp}} = \frac{1}{|S_{\text{fg}}|} \sum_{(b,t,p) \in \text{obj } k} \text{softplus}\!\Big(m_{\text{margin}} - \big(\ell_{b,t,k}(p) - \max_{j \ne k,\, \text{valid}_j} \ell_{b,t,j}(p)\big)\Big), \qquad m_{\text{margin}} = 2.0$$
   - **Term 4 — Per-Object `MemQualityHead` Supervision (`λ_iou = 0.20, λ_occ = 0.25`):**
     Online detached IoU target $\text{IoU}_{b,t,k}^{\text{gt}} = \frac{|(\sigma(\ell) > 0.5) \cap y|}{|(\sigma(\ell) > 0.5) \cup y| + \epsilon}$ supervised via Smooth-L1 on `pred_iou`, plus Focal BCE + Brier (`0.25`) on `pred_occ`!
   - **`DDP(static_graph=True)` Zero-Unused-Param Proof:**
     - Every batch uses fixed tensor dimension `K = K_max` (`3`), so tensor shapes never change across steps/ranks.
     - All `E_id` rows (`0..K_bank-1` + `e_empty`) and all conditional heads add an explicit `0.0 * sum(p)` autograd anchor into `obj_logits` whenever `torch.is_grad_enabled()`, guaranteeing **100% finite, non-None gradients on all parameters on all 8 ranks even on a `K=1` batch** (`0` `reducer.cpp:337` risk!).

### 2.4 Exact Memory, FLOP, and 8× B300 Step-Time Budget for `K=2, 3, 4` (`512² T=8`, `B=4/GPU`)

| Metric (`B=4/GPU, T=8, 512²`, `8× B300`) | Gen 9B `fast2tap_v2` (`K=1`) | **`G10-M1` (`K=2`)** | **`G10-M1` (`K=3`, Rec.)** | **`G10-M1` (`K=4`)** |
|---|---:|---:|---:|---:|
| Effective Object Tracks / Global Step (`8` GPUs) | `32` | **`56–64`** (`~1.9×`) | **`80–96`** (**`~2.7×`**) | `96–128` (`~3.3×`) |
| Fwd GFLOPs / RGB Clip (`%` vs `K=1`) | `6,783` (`1.000×`) | `7,052` (`+4.0%`) | **`7,315` (`+7.8%`)** | `7,580` (`+11.7%`) |
| Est. Step Wall-Clock (`ms/step`, w/ Gluon+Part A) | `~82–90 ms` | `~88–97 ms` (`+6–7 ms`) | **`~93–103 ms` (`+11–13 ms`)** | `~99–111 ms` (`+17–21 ms`) |
| **Supervised Object Tracks / Second (8× B300)** | `~355–390 obj/s` | `~620–700 obj/s` (`1.75×`) | **`~830–960 obj/s` (`2.4×`!)** | `~950–1,100 obj/s` (`2.7×`) |
| Peak Allocated VRAM / GPU (out of `268.6 GiB`!) | `~36.6 GB` | `~42.5 GB` (`+5.9 GB`) | **`~48.8 GB` (`+12.2 GB`)** | `~55.2 GB` (`+18.6 GB`) |
| `600 s` Optimizer Steps × Active Objects | `~6,500 × 32 = 208K` | `~6,000 × 60 = 360K` | **`~5,600 × 88 = 493K` (`2.37×`!)** | `~5,200 × 105 = 546K` |

> **Why `K=3` is the Sweet Spot:** On `train_manifest_v9`, `sav_long` (`97.0% K>=3`!) and `mevisv2` (`58.2% K>=3`) natively fill `K=3`, `48.8 GB` uses only **`18.2%`** of B300's `268.6 GiB` HBM3e, and `K=3` delivers **`2.37×` more supervised object tracks in `600.0 s`** with true 3-way multi-object competition!

---

## 3. Pillar 2: Hierarchical `s=16 + s=8` Recurrent Memory vs Gen 9B `2H:2G:4A + S8Win2 + Triton-Q8 + IC2`

### 3.1 Rigorous Architectural Comparison Matrix (`temporal_mem_attn` vs Gen 9B `CorrHyena4DV3`)

| Architectural Dimension | `hyena_attn_128m` `temporal_mem_attn` (Wave-14..17) | Gen 9B `CorrHyena4DV3` (`2H:2G:4A + S8Win2 + Q8 + IC2`) | Exact Gen 9B Blind Spot Solved by Gen 10 `HierRecMem-s16s8` |
|---|---|---|---|
| **Trunk Compute Structure** | Frame-by-frame sequential loop (`T` Python iterations) | **Clip-parallel `8`-block `2H:2G:4A`** (MXFP8/NVFP4/Gluon `tcgen05`, `>400 clips/s`!) | **KEEP clip-parallel `2H:2G:4A` trunk!** Never regress to a slow frame-sequential trunk! |
| **`s=16` Long-Term Memory Horizon** | Permanent `t=0` + `5`-frame FIFO + **`ObjPtrBank (M=16 = 6 recent + 10 strided-8)`** | `AnchorCV2 (t=0)` + `MFBank` (`2` frames: `t_prev, t_best`) + `Triton-Q8` (`8` queries) | `MFBank` sees only `2` frames; `ObjPtrBank (M=16)` adds `16`-slot long-horizon multi-pose re-ID (`0.0084 MB/obj`)! |
| **Online Discriminative Fast Weights** | **`DiscMFBankCorr16`** (`D_p=64` diag Ridge-LDA + 2-step Huber imprint + online occlusion-frozen Yaad-ETTT) | None (`HR64-RidgeLDA` in `g9a_5` used slow `64×64` Cholesky at `64×64` res, `-1.10 pp`, `-75` st) | **`DiscMF-Triton` at `s=16` (`D_p=64` diagonal)** is `O(D_p)` (`<0.5 ms`!) and adds exact BG/distractor whitening + anchor-elastic online adaptation! |
| **Memory Write Admission Gate** | **`MemQualityHead`** (`pred_iou + pred_occ` + `tanh(mem_qual_gate)` 4-bank gate, **`+0.42` 3-std**!) | Raw `occ_logit_mid` on `GDN2` freeze only; uncalibrated `conf` on `MFBank` | **Single `MemQualityHead` (`+44K` params, `0 B` state)** calibrates ALL 4 memory banks (`GDN2`, `MFBank`, `DiscMF`, `ObjPtrBank`)! |
| **Cross-Object Interaction** | **`ObjCrossAttn`** (masked `K`-obj self-attn + `topk(2)` LOO margin, `+0.0576` gate) | `Triton-Q8` (4 FG + 4 BG distractor slots for `K=1` only) | Unify `Triton-Q8` (intra-object FG-vs-BG) + **`ObjCrossAttn`** (inter-object `K`-way competition)! |
| **`s=8` (`64×64`) High-Res Temporal Modeling** | `O(HW)` `s16→s8` flow-warped `prev_prob_s8` prior into `UncIterCorr2Pass` | **`S8Win2`** (independent `8×8` window attention across `t=0..T-1`, `+1.58 rJ`!) + `IC2` | `S8Win2` has **ZERO cross-window shift & ZERO recurrent `s=8` state** — fast tiny `<0.5%` objects jump across `64 px` window borders! **`S8-RecMem`** adds flow-warp + shifted window + `LiVOS` `O(1)` `s=8` linear matching! |

### 3.2 `s=16` Memory Engine Upgrade Inside `MidTrunkDualCorrBlockV4` (`+1.25 ms/step`, `+0.55M` Phase-2 Params)

All three modules below run inside `MidTrunkDualCorrBlockV4` (strictly Phase-2 AdamW/aux params, **ZERO** changes to the `48/48` Tier-1 trunk matrices!):

1. **`DiscMF-Triton` (Closed-Form Diagonal Ridge-LDA + Online Occlusion-Frozen Yaad-ETTT, `+0.45–0.55 ms`):**
   - Project shared `x_mid` (`1×`) via `disc_proj: Conv1×1(2048→64) + LN` → L2-normalized `z [B, T, N_16, 64]`.
   - **Hard-Negative BG Weight Construction (exact Wave-15 `temporal_mem_attn.py:2601–2608`):**
     $$w_{\text{bg}} = 2.0 \cdot m_{\text{other}} + 1.5 \cdot m_{\text{ring5×5}} + 0.5 \cdot m_{\text{global\_bg}} + 1.5 \cdot (1 - m_{\text{fg}}) \cdot p_{\text{disc}}^{\text{prev}}$$
     *(Note how naturally `m_other` activates for `K>1` multi-object training while reducing cleanly to `0` at `K=1`!)*
   - **Frame `t = 0` Closed-Form Diagonal Ridge-LDA + 2-Step Damped Huber Imprint:**
     $$\sigma_{\text{pool}}^2 = \tfrac{1}{2}(\text{Var}_{\text{fg}} + \text{Var}_{\text{bg}}) + \frac{\text{softplus}(\rho) + 0.02}{64}, \qquad w_0 = \widehat{\Sigma^{-1}(\mu_{\text{fg}} - \mu_{\text{bg}})}$$
     followed by 2 damped Pseudo-Huber hard-negative steps (`delta = softplus(h_raw) + 0.1`, step `0.60`), establishing permanent anchor fast-weights `(w_0, b_0, Σ^{-1})`.
   - **Causal Online Step `t = 1..T-1` (Quality-Gated MIRAS-Yaad + ETTT Anchor Elastic Pull):**
     $$w_t = \widehat{w_{t-1} - \eta_t^{\text{eff}} \hat{g}_{\text{Huber}}(w_{t-1}) - \lambda_{\text{el}}(w_{t-1} - w_0)}, \qquad \eta_t^{\text{eff}} = \eta \cdot g_{\text{qual}}(t)$$
     When frame `t` is occluded or drifted (`g_qual(t) → 0`), `w_t = w_{t-1}` (frozen!) and `s_anc = scale * (w_0 · z_t + b_0)` stays 100% intact for instant post-occlusion reappearance!
   - **Causal Readout (`6` crisp `s=16` channels):** `[tanh(0.25 s_cur), tanh(0.25 s_anc), tanh(0.25 m_cur), tanh(0.25 m_anc), sigmoid(s_cur), sigmoid(s_cur)*sigmoid(s_anc)]` where `m_cur, m_anc` are `O(K)` leave-one-out margins (`_leave_one_out_margin`).
   - **Why `DiscMF-Triton` Avoids `g9a_5`'s `-1.10 pp / -75 st` Failure:** `g9a_5` ran full `64×64` `torch.linalg.cholesky_ex` (`O(D^3)` + CUDA sync overhead) on `64×64 = 4,096` pixels AND broke `v0_resid` on `AsymKV-TopK`. `DiscMF-Triton` uses diagonal `O(D_p)` variance scaling on `32×32 = 1,024` tokens in ONE fused Triton scan kernel (`0` syncs, `0` Cholesky, `<0.5 ms` across `T=8`!).

2. **`ObjPtrBank (M=16)` + `ObjCrossAttn` (`+0.55–0.70 ms`, `0.0084 MB/obj`):**
   - For each frame `t` and valid object `k`, extract a compact object pointer $p_{t,k} \in \mathbb{R}^{256}$ via mask-weighted attention pooling over `mid_readout`, concatenated with normalized `(y_c, x_c, log_area)` geometric encoding.
   - Maintain a causal **`M=16` two-tier pointer bank** (`1` permanent `t=0` prompt pointer + `6` recent stride-1 slots + `9` long-term stride-2/8 slots admitted ONLY when `g_qual(t) > τ_ptr`, with learned temporal age embeddings).
   - At frame `t`, current spatial tokens `x_mid[t]` cross-attend to all valid pointers in `ObjPtrBank` (`1024 × 16` = **`0.08 ms`!**), and active objects' current pointers exchange information via 1-layer masked **`ObjCrossAttn`** (`attn_mask = (valid_i & valid_j) | eye_k`), broadcasting `[s_self, s_other_max, s_self - s_other_max]` + zero-init FiLM back into spatial features.
   - **Why this scales to `T=16..64` & full-video streaming:** Unlike dense spatial memory banks (`O(M · HW)` VRAM & FLOPs), `ObjPtrBank` stores `16 × 256 × 2 B = 8.4 KB/object` — constant `O(1)` memory over arbitrarily long `LVOS v2` / `SA-V` videos!

3. **`MemQualityHead (pred_iou + pred_occ)` 4-Bank Admission Gate (`+0.15 ms`, `+44K` params, `0 B` State!):**
   - Input vector (`D_q = 256 + 14 = 270`): mask-weighted `fg_vec (256)` + `14` exact scalar cues `[p_max, p_mean_fg, area_s16, area_ratio_vs_t0, anchor_sim_max, anchor_margin, disc_s_cur_max, disc_s_anc_max, disc_agree, disc_loo_margin, flow_disp_norm, prev_vis_age, ptr_sim_max, top1_top2_margin]`.
   - 2-layer MLP (`270 → 128 → 2`, GroupNorm/LN + GELU, strictly AdamW `wd=0.0`) emitting `(iou_logit, occ_logit)`.
   - Compute unified quality gate:
     $$q_t = \sigma(\text{iou\_logit}_t) \cdot \sigma(\text{occ\_logit}_t), \qquad g_{\text{qual}}(t) = \sigma\!\Big(a_q \cdot \text{logit}(q_t) + b_q\Big) \cdot \big(1 + \tanh(\gamma_{\text{qual}})\big)$$
     *(Zero-centered `tanh(mem_qual_gate)` ensures sign-safe, bounded modulation from step 0!)*
   - **Drives ALL 4 Memory Write Gates Simultaneously:**
     1. **`GDN2` Block 5 Fast-Weight Freeze:** $\beta_t^{\text{eff}} = g_{\text{qual}}(t)\beta_t$, $\alpha_t^{\text{eff}} = 1 - g_{\text{qual}}(t)(1-\alpha_t)$.
     2. **`MFBank` Frame Selection:** `t_best` & `t_prev_vis` updated ONLY when `q_t >= 0.45` (stopping drifted partial masks from hijacking `t_best`!).
     3. **`DiscMF` Online Yaad-ETTT Step:** $\eta_t^{\text{eff}} = \eta \cdot g_{\text{qual}}(t)$.
     4. **`ObjPtrBank (M=16)` Long-Term Write:** Long-term pointer slot written ONLY when `q_t` exceeds running threshold (prevents background/distractor pollution across `SA-V`'s `28.3%` absent frames!).

### 3.3 `S8-RecMem`: Upgrading `S8Win2` to Hierarchical `s=8` (`64×64`) Dual-Scale Recurrent Memory (`+1.3–1.8 ms/step`)

**Exact Diagnosis of Gen 9 `S8Win2` (`models.py:8824`, `g9a_7 = 52.72%`, `#2` Pri, `+1.58 rJ`):**
`S8Win2` partitions the `64×64` (`s=8`) map into `8×8 = 64` non-overlapping spatial windows of `8×8` cells (`64×64 px` each) and runs temporal self-attention across `T` frames within each fixed window. This works brilliantly when objects move `< 40 px` (giving `+1.58 rJ`!), **but has two blind spots on Primary `SA-V` (`stride = 63.4`, `adj_IoU = 11.4%`) and `LVOS v2` (`stride = 42.7`):**
1. Any object crossing an `8×8` window border (`64 px` grid seam) suffers an abrupt receptive-field discontinuity.
2. Any tiny `<0.5%` object (`51.2%` of `SA-V`!) jumping `120–300 px` between frames leaves its `t=0` window completely — `S8Win2` cannot match it to `t=0` at `s=8`!

**Gen 10 `S8-RecMem` Solution (3 Lightweight Composable Primitives, Zero Quadratic `4096×4096` Attention!):**
1. **Primitive A — `O(HW)` `s16→s8` Flow-Warped Mask & Confidence Prior (`+0.12 ms`, exact Wave-15 `_warp_prev_mask_s8`):**
   - Bilinearly upsample `u_flow_s16` to `64×64` (`×2` displacement scale) and warp `prev_prob_s8 [B, K, 64, 64]` in **ONE `F.grid_sample` launch** (treating `K` as channels!), feeding `[warped_prev_s8, flow_conf_s8]` into the `s=8` decoder fusion!
2. **Primitive B — `S8Win2-Shift` (`+0.65 ms`, `+0.18M` params):**
   - Keep `S8Win2`'s proven Layer-1 regular `8×8` temporal window attention (`d=128`), and add a lightweight Layer-2 **half-shifted (`roll(-4, -4)`) `8×8` window** (`d=96`, zero-init residual gate) so every `64 px` grid boundary is bridged seamlessly!
3. **Primitive C — `LiVOS`-Style `O(1)` Recurrent `s=8` Gated Linear Matching (`S8-GLM`, `+0.55–0.85 ms`, `4 KB/obj` State!):**
   - Inspired by **LiVOS (CVPR 2025)** gated linear matching: project shared `s=8` features (`p8_shared [B, T, 64, 64, 128]`) **once** (`1×`) to positive-kernel keys/queries $\phi_k^{(8)}, \phi_q^{(8)} = \text{ELU}(W_{k,q} p_8) + 1 \in \mathbb{R}^{B \times T \times 4096 \times 64}$ (`H_8 = 4` heads × `d_h = 16`).
   - Maintain a compact **`4 × 16 × 16` associative state per object** (`M_t^{(8)}` + normalizer `Z_t^{(8)}`, total `4.25 KB/obj`!) storing **infinite-range `s=8` foreground, background, sibling-other, and value prototypes**:
     $$V_t^{(8)}(i) = \big[\, m_{t,k}^{(8)}(i),\;\; 1 - m_{t,k}^{(8)}(i),\;\; \text{other}_{t,k}^{(8)}(i),\;\; v_{\text{ctx}}^{(8)}(t, i) \,\big] \in \mathbb{R}^{16}$$
     $$M_t^{(8)} = \alpha_t^{(8)} M_{t-1}^{(8)} + g_{\text{qual}}(t)\, (\phi_k^{(8)}(t))^\top V_t^{(8)}, \qquad Z_t^{(8)} = \alpha_t^{(8)} Z_{t-1}^{(8)} + g_{\text{qual}}(t)\, \sum_i \phi_k^{(8)}(t, i)$$
     $$R_t^{(8)} = \frac{\phi_q^{(8)}(t)\, M_{t-1}^{(8)}}{\max\big(\phi_q^{(8)}(t)\, Z_{t-1}^{(8)},\, 10^{-4}\big)} \in \mathbb{R}^{B \times K \times 4096 \times 16}$$
   - **Permanent `t=0` Anchor Branch (`M_0^{(8)}`):** Also evaluate $\phi_q^{(8)}(t)\, M_0^{(8)} / (\phi_q^{(8)}(t) Z_0^{(8)})$ directly against the immutable `t=0` `64×64` GT prompt!
   - **Why `S8-GLM` is a Game-Changer for `SA-V` & `LVOS v2`:**
     - **Complexity:** Linear `O(N_8 · d_h · d_v)` = `4096 × 16 × 16 × 4 = 4.2M` MACs/frame (`~0.55 ms` for `T=8` in 1 fused Triton kernel!) vs `O(N_8^2)` (`16.7M` pairs = prohibitive!).
     - **Geometry:** Provides **100% global infinite-radius matching at `8×8 px` (`64×64`) resolution** — catching tiny `<0.5%` objects (`20` cells at `64×64` vs `~1.2` blurred tokens in `AsymKV`!) even after a **`300 px` `stride=63` jump** or **multi-frame occlusion reappearance**!

---

## 4. Pillar 3: Iterative Trunk-Level Mask & Query Feedback (Closed-Loop Upper Trunk `Blocks 4..7`)

### 4.1 Forensic Diagnosis: Why Open-Loop `Blocks 4..7` & Broken `AsymKV-TopK` Cause the `-7.0 pp` `J < F` Gap

Auditing `src/second_opt/vos/models.py:17699–17713` and `18489–18538` uncovers **three concrete bottlenecks** in our current upper trunk (`Blocks 4..7 = H, G, A, A`):
1. **Static `t=0`-Only Prefix Anchors (`n_prefix = 8`):** The `4` `PromptAnchorTokenizer` tokens are computed once at `t=0` from low-level `f_s4` (`stem`) and never updated after `MidTrunkDualCorrBlockV3` has localized the object across `t=1..7`!
2. **Silent `v0_resid` Disabling Bug in Gen 9A `AsymKV-TopK` (`models.py:17703`):**
   ```python
   use_value_resid=(
       self.use_value_resid
       and (kind == "A")
       and (bi > self.first_a_idx)
       and not (int(config.asym_kv_topk_k) > 0 and bi > self.mid_requery_idx)  # <-- KILLED v0_resid on Blocks 6 & 7!
   )
   ```
   When `g9a_5` enabled `asym_kv_topk_k=64`, it **silently turned off `v0_resid` on BOTH deep attention blocks (`6, 7`)** (losing `~+0.6–1.0 pp`!) while also incurring un-whitelisted SDPA shapes and slow `64×64` Cholesky `HR64-RidgeLDA` (`-75` steps). Thus foreground-preserving `AsymKV` was **never cleanly tested**!
3. **Zero Feedback From Decoded Coarse Masks Into `Blocks 6..7`:** Our `Fast2Tap-v2` + `IC2` decoder refines edges (`F = 60.58%`), but when the trunk misses a body part or articulated limb (`J = 53.50%`, `-7.08 pp` below `F`!), a lightweight `d=128` decoder cannot recover global semantic coherence that only the `D=2048` attention blocks (`6, 7`) possess!

### 4.2 Exact Gen 10 Closed-Loop Upper Trunk Specification (`TrunkMaskFeedback-v2`)

1. **Mid-Trunk Closed-Loop Feedback + Midpoint Prefix Anchor Refresh (`Block 3 → 4`, `+0.35 ms`, `+0.6M` Phase-2 Params):**
   - Form a `6`-channel closed-loop diagnostic map at `s=16`:
     $$M_{\text{fb}} = \big[\, p_{\text{mid}},\; 1 - (p_{\text{top1}} - p_{\text{top2}}),\; \tanh(0.25\, m_{\text{disc}}),\; \text{area\_pool}(r_{\text{s8-glm}}),\; q_{\text{iou}} \cdot \mathbf{1},\; q_{\text{occ}} \cdot \mathbf{1} \,\big]$$
   - Project via `Conv3×3(6→32) + GroupNorm(8, 32) + GELU + Linear(32→2048)` with zero-init scalar gate $\gamma_{\text{fb}} = 0$ into `x` entering Block `4` (ID-tagged for `K>1` per §2.3!).
   - **Midpoint Anchor Prefix Refresh:** Add a zero-init residual from `ObjPtrBank`'s causal `t`-mean active object prototypes (and `Triton-Q8` FG/BG summaries) directly into the `4` object anchor prefix slots `regs[:, :4]` at Layer `3 → 4`! Now Blocks `4..7` attend to **live multi-frame object + distractor queries** rather than static `t=0` stem crops!

2. **Quality-Gated `GDN2` Fast-Weight Freeze (`Block 5`, `+0.05 ms`, `0` Extra Tier-1 Params):**
   - Route `MemQualityHead`'s calibrated `log(q_t / (1 - q_t))` (instead of raw `occ_logit_mid`) into `Block 5`'s `GDN2` Gluon `tcgen05` occlusion-freeze gate so BOTH occluded frames AND low-IoU drifted frames freeze $S_t = S_{t-1}$!

3. **`v0_resid`-Fixed Foreground-Sharpened `AsymKV-v2` (`Blocks 6, 7`, `+0.55 ms`):**
   - Keep ALL `2×2` pooled background K/V tokens (`2824` @ `512²`, `4408` @ `640²` — **never drop global context!**) AND append `K_fg = 64` unpooled full-res `s=16` tokens per frame `t = 1..7` selected by `salience = max_k(p_mid_k) + 0.5 * unc_top12 + 0.5 * sigmoid(disc_margin)` → `L_kv = 3272` (`% 8 == 0`) @ `512²` / `5080` (`% 8 == 0`) @ `640²`!
   - **Fix `models.py:17703` (`v0_resid` Preserved!):** Save `v0_full` (`[B, L_q, D]`) from Block `2` (or recompute via `v0_asym_cat = cat([v0_pooled, gather(v0_full, topk_idx)], dim=1)`) so Blocks `6, 7` keep **100% full `v0_resid`**! Whitelist `(8200, 3272)` and `(12808, 5080)` in `STATIC_FP8_SDPA_ASYM_KV_LS`!
   - **Payoff:** Every tiny `<0.5%` object (`51.2%` of `SA-V`) AND its sharpest competing distractors stay at **`4×` higher KV resolution** inside `Blocks 6, 7` with zero `v0_resid` regression!

4. **Zero-Param Stochastic `25%` `Recycled-Top2` (`Blocks 6..7` Only — AlphaFold2 / RAFT-Style Iterative Trunk Refinement!):**
   - **Mechanism:** After Pass-1 completes `Blocks 0..7 + Fast2Tap-v2` to produce high-res mask probabilities $P^{(1)} \in [0, 1]^{B \times T \times K \times H \times W}$:
     - Downsample `[P^{(1)}, max_pool(P^{(1)}), Sobel_edge(P^{(1)}), 1 - (p_1 - p_2)]` to `s=16`, **detach** (`stop_gradient` like AlphaFold2 recycling — zero double-BPTT VRAM explosion!), project via a zero-init `recycle_proj (6→2048)` (+ ID-bank weighting for `K>1`) onto saved `h_blk5` (output of Block `5`), and **re-run ONLY `Blocks 6, 7` + Decoder** to yield $P^{(2)}$!
     - **Training Schedule:** Run Pass-2 stochastically on **`p_recycle = 0.25`** of batches (`+6.2%` avg trunk FLOPs ≈ **`+5.5 ms/step` amortized**, `0` extra Tier-1 params, `+12 KB` aux params, `0.0 * recycle_proj` anchor on non-recycled steps for `DDP(static_graph=True)`!).
     - **Eval Schedule:** Run Pass-2 on `100%` of clips (or uncertainty-gated on clips with mean boundary/top1-top2 uncertainty `> 0.08`, costing only `~+15%` eval time for **`+1.2–2.0 pp` pure `J` region recovery** without needing an extra model!).

---

## 5. Ranked Gen 10 ~400M Architecture Frontier (`395–405M`, `48/48` Tier-1, `1.0000×` ZeRO-1)

### 5.1 Master Comparison Table (All 5 Candidates Strictly From-Scratch, `8× B300`, `600.0 s`)

| Rank / ID | Architecture Name & Core Innovation | Exact Config (`d, L, H:G:A`) | Total Params (`Tier-1 2D%`, `ZeRO-1`) | Est. Fwd GFLOPs / Clip (`512²`) | Active Obj / Step (`8` GPUs) | Est. B300 Wall (`512²` / `640²`, `ms/st`) | Peak VRAM (`512²`) | Target Failure Modes | Projected `Δ Pri` (`K=1` Strict) / `Δ Cust` vs Gen 9B (`~65% / ~84%`) |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| **1 (P0)** | **`G10-M1`: `IDBank-SharedTrunk-CorrGDN2` (`K=3` Joint-Track + Softmax Comp + `ObjCrossAttn`)** | `2048, L=8, 2H:2G:4A`, `n_prefix=8` (`4` obj+`4` reg), `Fast2Tap-v2 + IC2` | **`401.2M`** (`96.18%`, `48/48`, `1.0000×`) | `7,315` (`+7.8%`) | **`80–96`** (`2.7×`!) | **`~93–103`** / `~142–158` | `48.8 GB` | `1×` supervision ceiling, lookalike ID switches (`SA-V`, `LVOS`, `MOSEv2`, `DanceTrack`) | **`+3.0 to +4.8 pp` Pri** *(+`1.5–3.0` extra on `MO-Joint`!)* / **`+2.5 to +4.0 pp` Cust** |
| **2 (P0)** | **`G10-M2`: `HierMem-MemQual-CorrGDN2` (`DiscMF-Triton` + `ObjPtrBank(16)` + `MemQualityHead` + `S8-RecMem`)** | `2048, L=8, 2H:2G:4A`, `MidCorrV4`, `S8-RecMem` (`S8Win2-Shift + S8-GLM`) | **`401.8M`** (`96.04%`, `48/48`, `1.0000×`) | `7,090` (`+4.5%`) | `32` (`K=1` 1-var) | **`~86–94`** / `~132–145` | `40.2 GB` | `SA-V` `<0.5%` tiny objects, `stride=63` jumps, occlusion `rJ`, `LVOS` long-horizon drift | **`+2.2 to +3.6 pp` Pri** *(`+4–6 pp` `SA-V`/`LVOS`/`rJ`!)* / **`+1.8 to +3.0 pp` Cust** |
| **3 (P1)** | **`G10-M3`: `ClosedLoop-FGKV-CorrGDN2` (Mid-FB + Anchor Refresh + `v0`-Fixed `AsymKV-v2` + `25%` `Recycled-Top2`)** | `2048, L=8, 2H:2G:4A`, `L_kv=3272` (`512²`) / `5080` (`640²`), `Blocks 6..7` recycle | **`400.4M`** (`96.37%`, `48/48`, `1.0000×`) | `6,980` (`7,410` w/ `25%` rec) | `32` (`K=1` 1-var) | **`~84–91`** (`~90–98` w/ rec) | `41.5 GB` | `-7.0 pp` `J < F` region completeness gap, tiny-object `AsymKV` dilution | **`+1.5 to +2.6 pp` Pri** *(cuts `J/F` gap by `2–3 pp`!)* / **`+1.2 to +2.2 pp` Cust** |
| **4 (P1)** | **`G10-M4`: `DeAOT-PromptFree-CorrGDN2` (Prompt-Free `385.9M` Visual Trunk + Parallel `d_id=256` Gated ID Stream)** | `2048, L=8, 2H:2G:4A` (prompt-free!) + `4`-tap `d_id=256` DeAOT ID stream | **`403.5M`** (`95.63%`, `48/48`, `1.0000×`) | `7,460` (`K=3`) | **`80–112`** (`K=3..4`) | **`~95–106`** / `~146–162` | `51.0 GB` | Unlimited `K` deployment (`4–8×` faster `K=20` eval!), visual/ID disentanglement | **`+2.5 to +4.2 pp` Pri** / **`+2.0 to +3.5 pp` Cust** *(verify `K=1` vs `G10-M1` in Gen 10A!)* |
| **5 (APEX)** | **`G10-Apex`: `MultiObj-HierMem-ClosedLoop-T16` (`M1 + M2 + M3` Synthesis + `T=16` Long-Horizon + `640²` Wave-10 + Soup)** | `2048, L=8, 2H:2G:4A`, `K=3` shared trunk + `HierMem` + `ClosedLoop` + `T=8→16` + `640²` | **`403.8M`** (`95.56%`, `48/48`, `1.0000×`) | `7,690` (`512² T=8`) | **`80–96`** (`2.7×`!) | **`~98–110`** (`512²`) / `~152–168` (`640²`) | `54.5 GB` (`214 GB` free!) | **ALL 5 structural ceilings simultaneously!** | **`+6.5 to +10.0 pp` Pri (`71–75%+` `K=1`!)** / **`+4.5 to +6.5 pp` Cust (`88–90%+`!)** |

### 5.2 Honest Overlap-Discounted Trajectory to `70–75%+` Primary & `88%+` Custom (`100%` From-Scratch)

| Stage / Milestone | Pri Macro `J&F` (`K=1` Strict Eval) | `DAVIS-17` / `SA-V` / `LVOS v2` (Est.) | Custom Macro `J&F` | Key Mechanisms |
|---|---:|---|---:|---|
| **Verified Gen 8B Baseline (`g8b_4 / g8b_6 / g8b_7`)** | **`60.19%`** | `73.2%` / `55.3%` / `52.1%` | **`80.97%`** | `2H:2G:4A`, `Fast2Tap/IC2`, `v8_clean`, `512² T=8` |
| **Live Gen 9B Running (`g9b_1..8`, Projected)** | **`~64.5–66.0%`** (`+4.3–5.8 pp`) | `~75.5%` / `~61.5%` / `~58.0%` | **`~83.5–85.0%`** | `v9_longsav`, `B1` long-stride, `S8Win2`, `Triton-Q8`, `640² Wave-10`, Gluon `GDN2`/`NVFP4`, Eval-v3+MS640 |
| **+ Pillar 1 (`G10-M1`: `K=3` Shared-Trunk + Softmax Competition)** | **`~68.0–69.8%`** (`+3.5–3.8 pp` net) | `~78.0%` / `~65.5%` / `~62.0%` | **`~86.2–87.5%`** | `2.4×` supervised obj/s, explicit `(K+1)`-way softmax & `ObjCrossAttn` |
| **+ Pillar 2 (`G10-M2`: `DiscMF` + `ObjPtrBank(16)` + `MemQualityHead` + `S8-RecMem`)** | **`~70.5–72.2%`** (`+2.2–2.5 pp` net) | `~79.5%` / `~68.5%` / `~65.5%` | **`~87.8–88.8%`** | Online Ridge-LDA/Yaad-ETTT, 4-bank quality gate, infinite-range `s=8` linear matching |
| **+ Pillar 3 (`G10-M3`: Closed-Loop `Blocks 4..7` + `v0`-Fixed `AsymKV-v2` + `Recycled-Top2`)** | **`~71.8–73.8%`** (`+1.3–1.6 pp` net) | `~80.5%` / `~70.2%` / `~67.2%` | **`~88.5–89.5%`** | Closes `J` vs `F` `-7.0 pp` gap + midpoint prefix refresh + `4×` sharper FG KV |
| **+ `T=16` Long-Horizon Stage + Eval-v4 (`MemQuality`-SAM2Long + Tracked `ROI-Zoom-v3`) + Model Soup** | **`~73.0–75.5%+`** *(+`1.5–3.0` on `MO-Joint`!)* | **`~81.5%` / `~72.0%` / `~69.0%`** | **`~89.2–90.5%+`** | Multi-frame occlusion chains (`T=16`), quality-scored tree search, 2–3 ckpt weight soup (`model_soup.py`) |

> **Why `T=16` Pairs Uniquely Well With `G10-Apex`:** On `B=2, T=16, 512²` (same `32` frames/GPU as `B=4, T=8`!), `G10-M1`'s `K=3` shared trunk still delivers **`48` object tracks/step** (`1.5×` more objects than Gen 9B `B=4, T=8, K=1`!), while doubling temporal horizon so `GDN2`, `DiscMF`, `ObjPtrBank (M=16)`, and `S8-GLM` all train over genuine `16`-frame multi-occlusion chains! (And with our existing `SPRINT-VOS` `50%` static-BG patchout on `T=16`, `L_sub = 8,712` runs at `~T=8` speed!)

---

## 6. Phased Gen 10A (`120 s`) → Gen 10B (`600 s`) Implementation Roadmap & Verification Gates

### 6.1 Exact Codebase Touchpoints (Clean, Modular, Zero Trunk-Kernel Regressions)

| Subsystem | Live File Touchpoint | Exact Addition |
|---|---|---|
| **Multi-Object Data** | `src/second_opt/vos/data.py` (`VOSDataset`, `VOSBatch`, GPU augs) | `read_multiobj_into(K_max=3)` reusing existing `_sib_offsets/_sib_indices` (`0 GB` disk rebuild!) + GPU `B1-MultiObj` batch object-paste (`<0.15 ms`). |
| **Multi-Object Loss** | `src/second_opt/vos/loss_kernels_q4.py` | `VOSMultiObjLossQ4`: `(K+1)`-way `soft_aggregate_logits` CE + `VOSLossQ4` per-valid-object Lovász/Dice + `L_compete` margin + `MemQualityHead` Smooth-L1 IoU + Focal/Brier Occ loss. |
| **ID-Bank Trunk & Closed-Loop** | `src/second_opt/vos/models.py` (`CorrHyena4DV3`, `PromptAnchorTokenizer`, `SimpleFPNSkipDecoderV2`) & `attention_3d.py` | Orthogonal ID-Bank (`E_id`), `n_prefix=8` (`4` obj + `4` reg), `MidTrunkDualCorrBlockV4`, **fix `models.py:17703` `v0_resid` gather for `AsymKV-v2`**, whitelist `(8200, 3272)` & `(12808, 5080)` in `STATIC_FP8_SDPA_ASYM_KV_LS`, `Recycled-Top2` (`Blocks 6..7`). |
| **Hierarchical Memory Kernels** | **New** `src/second_opt/vos/hier_rec_mem_triton.py` | Pure-Triton `DiscMF-Triton` (`D_p=64` diag Ridge-LDA + Yaad-ETTT scan), `ObjPtrBank (M=16) + ObjCrossAttn`, `MemQualityHead`, and `S8-GLM` (`LiVOS` `O(1)` `s=8` linear matching kernel). |
| **Eval-v4 & Model Soup** | `src/second_opt/vos/train_vos.py` | Strict `K=1` headline eval + optional separate `MO-Joint` eval table + `MemQuality`-weighted `SAM2Long` + Pass-1-Tracked `ROI-Zoom-v3` + greedy post-run EMA Model Soup. |

### 6.2 Gen 10A (`8 × 120 s` 1-Var Screen Matrix — Clean Causal Isolation!)

Starting from the winning Gen 9B preset (`G9B*` on `train_manifest_v9` + Gluon `GDN2`/`NVFP4`):
1. **`g10a_0_baseline`:** Winning Gen 9B flagship (`K=1`, control).
2. **`g10a_1_mo_idbank_k3` (`G10-M1` 1-var):** Orthogonal ID-Bank `K=3` shared trunk + `soft_aggregate_logits` + `ObjCrossAttn` + `VOSMultiObjLossQ4` (natural siblings only, testing pure `1.87×` real sibling gain!).
3. **`g10a_2_mo_idbank_k3_paste` (`G10-M1 + B1-MultiObj`):** `g10a_1` + GPU batch object-paste lifting active `K` to `~2.7×` across `100%` of clips!
4. **`g10a_3_deaot_promptfree_k3` (`G10-M4` 1-var):** Prompt-free `8`-block RGB trunk + parallel `d_id=256` gated ID stream (`K=3`) — direct A/B vs `g10a_2`!
5. **`g10a_4_discmf_ptr_memqual` (`G10-M2a` 1-var):** `DiscMF-Triton` + `ObjPtrBank (M=16)` + `MemQualityHead` 4-bank gate (`K=1`, pure memory isolation!).
6. **`g10a_5_s8_recmem` (`G10-M2b` 1-var):** `S8-RecMem` (`s16→s8` flow-warp + `S8Win2-Shift` + `S8-GLM` `O(1)` `s=8` linear matching, `K=1`, direct A/B vs Gen 9B `S8Win2`!).
7. **`g10a_6_closedloop_fgkv` (`G10-M3` 1-var):** Mid-trunk mask/margin/quality feedback + midpoint anchor prefix refresh + `v0_resid`-fixed `AsymKV-v2 (L_kv=3272)` + `25%` `Recycled-Top2` (`K=1`).
8. **`g10a_7_apex_preview` (`M1 + M2 + M3` Early Fusion):** Early stack check of `IDBank K=3 + MemQuality/DiscMF/ObjPtr + S8-RecMem + v0-Fixed AsymKV-v2` to verify zero negative interaction before `600 s` Gen 10B!

### 6.3 Gen 10B (`8 × 600 s` Full Showdown — Path to `70–75%+` Pri & `88%+` Cust)

Promote every Gen 10A winner (`>= +0.4 pp` Pri or `>= +0.5 pp` Cust without step-time collapse) into an 8-run `600 s` matrix:
- `g10b_1`: Verified `G10-M1` (`K=3` Shared Trunk) @ `512² T=8`
- `g10b_2`: `G10-M1 + G10-M2` (`K=3` + full `HierRecMem-s16s8`) @ `512² T=8`
- `g10b_3`: `G10-M1 + G10-M2 + G10-M3` (`G10-Apex` `512² T=8`)
- `g10b_4`: `G10-Apex` + **`640²` Wave-10 Progressive Resolution (`256→384→512→640`)**
- `g10b_5`: `G10-Apex` + **`T=16` Long-Horizon Second Stage** (`B=4, T=8` first `65%` → `B=2, T=16` final `35%`, matching `32` frames/GPU!)
- `g10b_6`: `G10-Apex` + **`SPRINT-VOS` `T=16`** (`50%` static-BG patchout on `B=2, T=16` → `100%` dense cooldown!)
- `g10b_7`: `G10-Apex` + **`640²` + `T=16` Dual-Stage** (seed 42)
- `g10b_8`: `G10-Apex` + **`640²` + `T=16` + Recipe/Opt Frontier** (seed 1337, enabling **zero-cost Post-Run EMA Model Soup** with `g10b_7` for an extra `+0.4–0.9 pp`!)

### 6.4 Mandatory Pre-Flight Unit Tests & Known Dead-Ends to Avoid

**Required Pytest Verification Suite (`tests/test_gen10_multiobj_hiermem.py`) Before Any `120 s` Run:**
1. **`K=1` & Padded-Slot Bit-Exact Equivalence Test:** Verify `model(frames, pm[:, :1], valid=[[True]])` matches `model(frames, cat([pm[:, :1], zeros, zeros]), valid=[[True, False, False]])` to `< 1e-5` max abs diff across `logits`, `pred_iou`, `pred_occ`, and gradients!
2. **Permutation Symmetry Test:** Verify permuting slots `(0, 1, 2) → (2, 0, 1)` produces exact correspondingly permuted output probabilities (at eval / fixed ID permutation).
3. **`DDP(static_graph=True)` Zero-Unused-Param Stress Test:** Run 3 backward steps on `2` GPUs with mixed batches (`rank 0` gets `K_active=1` all-occluded clip; `rank 1` gets `K_active=3` all-visible clip + non-recycled vs recycled step) → verify `0` unused params, `0` NaN/Inf grads, `48/48` Tier-1 MXFP8 matrices, and `1.0000×` ZeRO-1 sharding imbalance!
4. **Pure-Triton Gradient Parity (`DiscMF-Triton` & `S8-GLM`):** FP32 finite-difference / PyTorch reference parity (`< 1e-3` fwd, `< 2e-3` bwd) and `0` register spills on `sm_103`.

**Known Dead-Ends Explicitly Avoided in Gen 10:**
- **NO `64×64` dense Cholesky (`O(D^3)`)** inside the step loop (`g9a_5` `-1.10 pp`, `-75` st) → replaced by `O(D_p)` diagonal `DiscMF-Triton` + `O(N_8 d_8)` `S8-GLM`.
- **NO disabling `v0_resid` on `AsymKV-TopK`** (`models.py:17703` bug) → gather matching `v0` tokens via `topk_idx` and whitelist exact `L_kv` shapes for FP8 SDPA.
- **NO `RMSNorm2D` on stem/decoder convs** (caused `-2.8 pp` in Gen 7) → strictly preserve `nn.GroupNorm`.
- **NO frame-sequential Python loops over `D=2048` trunk blocks** → keep clip-parallel `2H:2G:4A` MXFP8/Gluon trunk; keep causal scans strictly in `C=64..256` Triton kernels.
- **NO SAM 2 / SAM 2.1 / DINOv2 / DINOv3 / SigLIP teachers or weights** — 100% from-scratch purity verified.

---

### References (100% From-Scratch Architectural Primitives)
- **AOT / DeAOT** (Yang et al., *NeurIPS 2021 / 2022*): Shared RGB backbone with orthogonal multi-object ID-bank embedding and decoupled visual/ID gated propagation.
- **Cutie** (Cheng et al., *CVPR 2024*): Object-level transformer queries with bidirectional pixel-object masked attention for distractor rejection.
- **OneVOS** (Li et al., *ECCV 2024*): Unified all-in-one spatiotemporal transformer with dynamic token selection.
- **LiVOS** (Liu et al., *CVPR 2025*): Lightweight `O(1)` gated linear matching recurrent memory for long-horizon VOS.
- **DAM4SAM / SAM2.1++** (Videnović et al., *CVPR 2025*): Distractor-resolving memory (DRM) and quality-aware memory bank separation.
- **SAM2Long** (Ding et al., *ICCV 2025*) & **SAMURAI** (Yang et al., 2024/2025): Constrained memory-tree search and motion/quality-gated long-term VOS.
- **EdgeTAM** (Zhou et al., *CVPR 2025*) & **EfficientTAM** (Xiong et al., 2024/2025): 2D spatial perceiver and sparse memory retrieval efficiency insights.
- **MIRAS-Yaad / ETTT / SPRINT** (*2025–2026*): Huber-clipped fast-weight test-time memory with anchor-elastic pull (`yaad_ettt.py`) and prompt-protected sparse trunk patchout (`sprint_vos.py`).
- **Internal Audited Sources:** `docs/gen8b_full_audit.md`, `docs/gen9a_screen_audit.md`, `docs/gen9_trunk_speed_and_sav_lvos_leap.md`, `results_vos/specs/gen9b_full.json`, `src/second_opt/vos/{models.py,data.py,loss_kernels_q4.py,causal_objdist_q8_triton.py}`, and teacher-free architectural primitives from `.cache/video_model_repo/hyena_attn_128m/src/models/{base_vos.py,temporal_mem_attn.py}`.
