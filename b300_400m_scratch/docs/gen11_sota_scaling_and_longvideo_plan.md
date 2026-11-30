# Gen 11 Post-Gen-10B SOTA-Closing, Multi-Hour Scaling, & Full-Length Streaming Plan

**Author:** `video-arch-scout` (CPU-only, read-only under Gen 10B code freeze — `#1059` Item 4)
**Date:** 2026-11-30
**Hardware Target:** `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e/GPU, `2.0 TiB` host RAM, `NCCL_NVLS_ENABLE=0`)
**Hard Compliance (100% Enforced Across Every Stage):**
- Strictly **100% from-scratch** — ZERO SAM 2 / SAM 2.1 weights or teachers, ZERO DINOv2 / DINOv3 / SigLIP weights, ZERO banned datasets (`ego4d`, `epic`, `ava`, `hacs`, `visor`, `tao`, `pvsg`), leak-purged `*_noleak` manifests ONLY.
- Preserves **`~400M` (`395–405M`)** flagship parameter budget, **`>= 94%` clean 2D matrices**, **`48/48` Tier-1 MXFP8/NVFP4** (`1.0000×` ZeRO-1 `[6]*8`), original **`nn.GroupNorm`** on all 2D convs, `DDP(static_graph=True)` safety, and **strict `K=1` single-object eval fairness**.
- **Measurement Discipline:** Every baseline number below is **live-measured** from Gen 9B / Gen 10A / Gen 10B Gate / Eval-v4.1 logs; every Gen 11 / multi-hour accuracy or latency figure is explicitly tagged as a **projection / target** until measured.

---

## 0. Live Baseline Reality Check (Where We Stand Entering Gen 11)

| Live Anchor (Measured) | Exact Measured Value | Implications for Gen 11 & Multi-Hour Scaling |
|---|---|---|
| **Gen 9B `600 s` Best Solo (`g9b_2` / `g9b_7` / `g9b_3`)** | **`62.44%`** Pri MS-640 (`g9b_2`), **`58.28%`** Base EMA (`g9b_7`), **`81.64%`** Cust (`g9b_3`); `reapp_J ≈ 38–39%` raw (`33.5–38.9%` HMM-v2) | `600 s` sees only `~192K` clips (`~2.1` epochs of `v9_noleak`); `reapp_J` trails visible `J` by `~18–22 pp` |
| **Gen 9B 3-Model Ensemble (`ens3_371`)** | **`63.42%`** Pri / **`81.72%`** Cust (`+1.0 pp` Pri over `#1` solo) | Cross-basin diversity adds `~+0.8–1.0 pp` — motivating `Fork-After-Rewind` single-model soup (`t_fork=0.55..0.65`) |
| **Gen 10A / 10B Gate Speed (`#967`, `#976`, `#1058`)** | `g10a_7` SlimB **`97.6 ms`** (`120 s`) / **`99.5 ms`** (`Gen 10B Gate`, `512²`); `g10a_4` `DiscMF+Ptr+MQ` `110.0 ms`; `g10a_8` `T=16` `192.0 ms`; `g10b_8` `K=3` **`134.8 ms`** | SlimB `512²` runs `~6,000` steps in `600 s`, **`~36,000` steps in `1 hr`**, and **`~105,000` steps in `3 hr`**! |
| **Live Leak-Purged Corpora (Verified Disk Footprint)** | `train_manifest_v9_noleak.json` (`91,314` `T=8` clips, `614.9 GB`, SHA `9fd02f2e...`) + `train_manifest_v10_t16_noleak.json` (`21,564` `T=16` clips, `286.9 GB`, SHA `a6a790a8...`, `49.2% K>=2`, `40.6% K>=3`) | Combined **`901.8 GB` fits 100% resident in `walnut`'s `2.0 TiB` host RAM** — zero NVMe bottleneck in 1–3 hr runs! |
| **Live `MemQualityHead` Fix (`hier_rec_mem_triton.py:2413`)** | Non-negative `relu(tanh(g))` + leaky STE ALREADY landed from `#970`! *(Note: `L2416` centers `write_scale` at `0.5` vs hyena W19's `0.35`, and gate scalars still need `summary.json` logging.)* | Safe to scale into `1 hr` / `3 hr` runs once gate logging is added and `g10b_7` verifies `600 s` quality |
| **Live `Eval-v4.1` Certification (`docs/gen10b_eval_v4_zero_leak_spec.md` §5–§6)** | **FAIL** at `512²` (`g9b_3 −0.58 pp`); `SAM2Long-v3` **rejected** (`−0.31 to −0.60 pp`); `Eval-v3 + MS-640` stays sparse headline. Only `HMM-v3b` (`+0.01..+0.23` Pri, `+0.30..+0.84` `rJ`, never negative) & MS-640 half (`+0.26..+0.60`, un-isolated) were positive. | Do **NOT** rely on post-hoc `SAM2Long` tricks (forbidden in streaming eval anyway!). Real SOTA gains must come from **training-time long-horizon memory + multi-hour scaling + clean streaming carryover**! |

---

## 1. Next-Wave Long-Horizon & Multi-Object Mechanisms (Gen 11)

All four mechanisms below mount strictly in **Phase-2 (`0` extra Tier-1 trunk matrices, `48/48` MXFP8/NVFP4 & `1.0000×` ZeRO-1 intact)**, preserve original `nn.GroupNorm` and exact `K=1` equivalence, and MUST pass isolated 1-var `120 s` / `600 s` screening before promotion into multi-hour runs.

### 1.1 Why `ObjPtrBank` and `QualityRankedFIFO` Stay Dormant Without Multi-Chunk Training

Auditing live `ObjPtrCrossAttnMid` (`src/second_opt/vos/hier_rec_mem_triton.py:1886–2030`) exposes a fundamental training-horizon mismatch:
- `ObjPtrStreamState` allocates `M = 16` slots (`6` recent + `10` long stride-8) plus `1` pinned prompt slot (`0.0084 MB/obj`).
- Yet during `T=8` clip training (`g10b_7`), frame `t` sees at most `t <= 7` past frames — **the `10` long-term slots never fill and eviction never triggers once!** Moreover, because `FA3D` (`Blocks 2, 3, 6, 7`) has direct full-resolution access to the `t=0` RGB prompt frame on every `T=8` step, the trunk can shortcut straight to `t=0` rather than relying on `ObjPtrBank` (the exact phenomenon seen in `hyena_attn_128m` R16–R18 where `ptr_spatial_gamma` stalled at `0.00013` and shrinking FIFO `train_fifo_size=2` backfired by `-0.94 pp`, `#970`).
- **The Right Fix:** Don't cripple short-term memory — **remove `t=0` RGB from `FA3D` on Chunk 1 (`t=8..15`) via Sequential-Step `Chunk-Carry` training (§1.3)** and introduce **`QualityRankedFIFO` eviction inside `ObjPtrBank`** so long-term pointer retention is genuinely exercised with full gradient flow!

### 1.2 `G11-R1` (`DRM-Bank`) & `G11-R2` (`NoPE ReID-Slot` + `r_trig` Local-Veto Switch)

Building cleanly on `@mixer-researcher`'s line-anchored kernel spec (`docs/gen11_drm_bank_reid_slot_and_chunk_carry_spec.md` §1–§2, zero duplicated code):

| Mechanism | Exact Problem Solved Beyond Gen 10B (`g10b_1..8`) | Architecture & Phase-2 Budget (Projected) | Mandatory 1-Var Screening Rules |
|---|---|---|---|
| **`G11-R1`: `DRM-Bank`** (`mid_corr_block.drm_bank`, `M_neg=12`, `D_d=128`) | `DiscMFTriton` stores only 1 linear direction `w ∈ R^{64}` (cannot separate multiple crowd distractors), and `ObjPtrCrossAttnMid` stores only positive FG pointers. Absent frames (`28.3%` of `SA-V`, `absent_FP` in streaming!) let lookalikes hijack the track. | `4` perm `t=0` deterministic NMS lookalikes (reserving up to `2` slots for active siblings when `K>1`, exact `K=1 == padded K=3`) + `8` causal FIFO absent-frame/off-mask harvesters w/ `cos < 0.92` dedup. Pure-Triton `second_opt::drm_bank_scan_{fwd,bwd}` (`0` spills, `0` atomics, `0.0` det). Feeds `m_drm` spatial map + cues `#15–#16` into `MemQualityHead`/`OccHead-v2` + `L_drm` (`λ=0.08`). **Budget:** `+0.53M` Phase-2 (`0.27M` @ `D_d=64`), `~+0.4–0.7 ms` projected. | **1-var only** vs winning Gen 10B base. Per `#970`, **NEVER pair with mirrored self-lookalike paste** (hurt `-0.56` in hyena W20); use natural hard-BG mining + existing `B1` cross-clip paste only. Log `drm_out_gamma` in `summary.json`! |
| **`G11-R2`: `NoPE ReID-Slot`** (`mid_corr_block.reid_slot_attn`, `P=4 + [ABSENT_DUSTBIN]`) | After `1–4` occluded frames (`stride=43..63` on `SA-V`/`LVOS` or multi-second absences in full-video streaming!), objects reappear `150–350 px` away or in partial view; `SAMURAIMotionGate`, `AdjCorr`, and `S8` flow-warp actively suppress the re-detection! | `P=4` appearance-only (`0` RoPE, `0` coords) prototypes: `t=0` core + `2` analytical `2×2`-PCA part prototypes + causal highest-`q` (`>0.80`) mid-clip pose + `[ABSENT_DUSTBIN]` (`cue #17`). Explicit `1024 × 5` cross-attn + causal absence-age switch `r_trig(t)` with zero-init `reid_veto_gate` scaling down `SAMURAIMotionGate` `log_g` & `AdjCorr` on post-absence jumps. **Budget:** `+0.19M` Phase-2 (fused into `mid_readout_k`), `~+0.5–0.9 ms` projected. | **Split `L_reapp_boost` (`1.75×` on label-defined `is_reapp`) into its own 1-var arm** (respecting hyena W19's negative HFM lesson — never confound loss reweighting with architecture!). Log `gamma_reid` & `reid_veto_gate`! |

### 1.3 `G11-R3`: Chunk-Carry Multi-Chunk Training (`T=8+8` / `T=8+8+8`) + `QualityRankedFIFO` Eviction Activation

**Critical Architectural Catch on `M=16` Under `T=8+8`:**
In `@mixer-researcher`'s §3 spec (`docs/gen11_drm_bank_reid_slot_and_chunk_carry_spec.md:211–296`), `ChunkCarryState` (`~7.0 MB` detached state at `B=4, K=3`) carries `GDN2[:nf]` forward-only heads (Catch A: never `nf:` backward heads; `pin_t0_vis=False` on `chunk >= 1`), `DiscMF` `(w0, b0, inv_var, w_cur, b_cur)`, `ObjPtrStreamState`, `DRM-Bank`, `ReID-Slot`, `S8-GLM`, and immutable `t=0` `(phi0_in, phi0_mid, m0)`.
However, if `ObjPtrBank` keeps all `M = 16` slots flat (`6` recent + `10` long), a `T=8+8` (`16`-frame) clip only generates `15` past frames — **so `QualityRankedFIFO` eviction STILL never fires during `T=8+8` training!**

**Exact Gen 11 Upgrade — Two-Tier Quality-Ranked `ObjPtrStreamStateV2` (`+32 B/obj`):**
1. Add `hist_qual: torch.Tensor` (`[B, K, M]` BF16, `-1.0` for empty slots) to `ObjPtrStreamState` (`hier_rec_mem_triton.py:1886`).
2. Partition history into **`M_rec` recent slots** (`4` during `T=8+8` training / `6` during `T=24` & streaming eval) + **`M_long` quality-ranked long-term slots** (`6` during `T=8+8` training / `10` during `T=24` & streaming eval; `ptr_time_emb` indexes `[prompt=0, recent=1..M_rec, long=M_rec+1..M_rec+M_long]`, cleanly broadcastable across train/eval!).
3. **Branchless Order-Preserving Quality-Ranked Eviction (Exact Port of hyena W19 `QualityRankedFIFO` `#970`):**
   - Permanent slot `0` (`prompt_ptr` from `t=0`) is **immutable**.
   - Every valid frame `t >= 1` enters the newest recent slot (`M_rec - 1`), shifting older recent slots left by 1.
   - The pointer pushed out of recent slot `0` (with quality $q_{\text{out}} = \text{pred\_iou} \cdot \sigma(\text{pred\_occ})$) enters `M_long` ONLY if `qual_ok` is True: when `M_long` is full, evict the single lowest-scoring slot using exact branchless gather:
     $$\text{slot\_score}_j = \begin{cases} \text{gate\_pos}.\text{detach}() \cdot q_j + \frac{j}{1000} & \text{if } \text{valid}_j \\ -2.0 + \frac{j}{1000} & \text{if } \neg\text{valid}_j \end{cases}, \qquad j_{\text{evict}} = \arg\min_{j \in [0, M_{\text{long}})} \text{slot\_score}_j$$
     *(Reduces to exact standard FIFO slot `0` when `gate_pos == 0.0` at Step 0; strictly `0` graph breaks, `0` D2H syncs, and trains eviction starting on frame `t = 11` of EVERY `T=8+8` clip — and continuously on `T=8+8+8` & `2,140`-frame `LVOS v2` streaming!)*
4. **Zero-Wasted-FLOP Sequential-Step Training Loop (`v10_t16_noleak`, `21,564` clips, `0 GB` extra disk!):**
   - On even steps (`step % 2 == 0`), all 8 ranks in lockstep run Chunk 0 (`frames[:, 0:8]`, `prompt_mask[0]`) at exact `B=4, T=8` **`~100 ms/step`** speed and cache detached `Σ_7` (`~7 MB`).
   - On odd steps (`step % 2 == 1`), all 8 ranks run Chunk 1 (`frames[:, 8:16]`, `prompt_mask = zeros`, `carry_state = Σ_7`) as a **full supervised optimizer step** (with `0.0 * param` static-graph anchors on unused `t=0` prompt params and `carry_gdn_logit`).
   - **Also tighten `MemQualityHead` centering (`hier_rec_mem_triton.py:2416`):** test shifting `(q_score - 0.5) → (q_score - self.qual_write_thresh)` (`0.35`, matching W19 `clamp(0.2, 1.5)` so moderately confident `q=0.45` frames aren't penalized!) in the same Gen 11A `MemQuality` check.

### 1.4 `G11-MO`: Isolated `CompMemEnc` + `compute_competitor_max_masks` for the `K=3` Lane

**Promotion Precondition:** Run ONLY if `g10b_8` (`K=3` ID-Bank + `corr_aux`) proves positive/competitive in the `600 s` Gen 10B showdown (or after `K=3` step-matched verification).

1. **`compute_competitor_max_masks` (`hier_rec_mem_triton.py`, `loss_kernels_q4.py`):**
   - Replace clamped-sum `compute_other_masks` (`(sum_j m_j - m_k).clamp(0, 1)`) with `O(K)` `topk(2)` leave-one-out max (`other_max[k] = max_{j != k} (p_j * active_j)`, NaN-immune via `torch.where` before `topk`, exact `0.0` when `K <= 1`!). Preserves peak competitor probability instead of saturating to `1.0` in crowded scenes.
2. **Clip-Parallel `CompAwareMidEncoder` (`CompMemEnc` Adapted for `CorrHyena4DV3`):**
   - Mount inside `MidTrunkDualCorrBlockV3` directly on `mid_readout_k [B, K, T, 256, Hp, Wp]` (before `ObjPtrCrossAttnMid` and decoder, strictly Phase-2, `+18K` params, `0 B` state):
     - Downsample `comp_max_mask` and `self_mask` to `(Hp, Wp)` via right/bottom `F.pad + avg_pool2d/max_pool2d(16, 16)` (incorporating hyena W20's `#549` Blackwell Inductor non-divisible fix — zero `adaptive_avg_pool2d` IMA risk!).
     - Compute `comp_halo_16 = MaxPool3x3(comp_max_16)`, `overlap_16 = (self_area_16 * comp_max_16).clamp(0, 1)`, and `f16_comp = comp_f16_proj(f16_shared) * comp_halo_16` (`16` ch).
     - `Conv2d(19, 32, k=3, p=1, bias=False) -> nn.GroupNorm(8, 32) -> GELU -> zero-init Conv2d(32, 256, k=1, bias=False)` (`_no_muon=True`), multiplied by `comp_halo_16` and added to `mid_readout_k`!
   - **Exact `K=1` Invariance Proof:** When `K=1` (or padded `[T, F, F]`), `comp_max_mask ≡ 0 ⇒ comp_halo_16 ≡ 0 ⇒ comp_delta ≡ 0.00e+00` even after training! **Zero regression risk on `K=1` single-object eval** (with `0.0 * sum(comp_params)` DDP static-graph anchor).

### 1.5 Mandatory Gen 11A `120 s` / `600 s` 1-Var Screen Before Any Multi-Hour Commitment

Starting from the **winning Gen 10B checkpoint recipe (`G10B*`)** (plus any lossless Sprint-S19 speedups `@sys-perf-architect` certifies):

| Arm | 1-Var Change on Top of `G10B*` | Isolates | Pass Gate to Enter Multi-Hour Run |
|---|---|---|---|
| `g11a_0` | `G10B*` control (`v9_noleak`, logged scalar gates!) | Exact baseline | Reference (`0` NaN, `0` spikes) |
| `g11a_1` | `+ G11-R1` (`DRM-Bank M_neg=12`, `L_drm=0.08`) | Multi-modal negative distractor bank | `>= +0.25 pp` Pri or `>= +1.0 pp` `SA-V occ_acc`/`rJ`, `<= +1.5 ms` |
| `g11a_2` | `+ G11-R2` (`NoPE ReID-Slot P=4 + r_trig`, NO `L_reapp_boost`) | Spatial-agnostic re-ID + veto switch | `>= +0.25 pp` Pri or `>= +1.5 pp` `reapp_J`, `<= +1.5 ms` |
| `g11a_3` | `+ L_reapp_boost (1.75×)` alone on `G10B*` | Pure label-defined reapp loss weight | Must improve `reapp_J` without hurting Custom `> 0.15 pp` |
| `g11a_4` | `+ G11-R3` (`Chunk-Carry T=8+8` + `QualityRankedFIFO` on `v10_t16_noleak`) | Multi-chunk state training & eviction | `ptr_spatial_gamma > 0.02`, `>= +0.30 pp` Pri or streaming `LVOS [101+]` gain, `<= +2.0 ms` |
| `g11a_5` | `+ G11-MO` (`CompMemEnc` + `competitor_max`) on `g10b_8` (`K=3`) | Isolated `K=3` competitor encoding | Only if `g10b_8` advances; must beat `g10b_8` `K=1` & `K=3` eval |
| `g11a_6` | `G11-Full` (ONLY arms passing above gates!) | Combined interaction check | Must beat every individual arm at `600 s` before launching `1 hr`! |

---

## 2. Concrete Multi-Hour Scaling Plan (`1 hr = 3,600 s` & `3 hr = 10,800 s` on `8× B300`)

### 2.1 Architecture Choice at Multi-Hour Scale: Keep `~400M` `SlimB` (`2H:2G:4A`, `D=2048, L=8`)

- **Why NOT change trunk dimensions before saturating `~400M`:** At `600 s` (`~6,000` steps, `192K` clip views = `~2.1` epochs of `v9_noleak`), a `400M` from-scratch video model is massively compute- and data-undertrained (`~1.54M` frames vs `>100M` frames for pretrained vision backbones). Scaling wall-clock `6×` (`1 hr`) and `18×` (`3 hr`) on the **exact verified `~400M` `SlimB` (`48/48` MXFP8/NVFP4, `1.0000×` ZeRO-1)** plus the winning Gen 10B/11 modules isolates pure scaling returns with zero kernel risk.
- **Depth vs Width Evidence:** Both `hyena_attn_128m` W18 (`20×640` lost `-0.50` vs `16×768`) and `gb300` `g9_arm8` (`L=12, D=1536` lost `-0.39` vs `L=8, D=2048`) confirmed that **width (`D=2048`) beats depth-at-fixed-params** for VOS. Only if a `3 hr` `400M` run shows clear training-loss saturation (zero val gain between `2 hr` and `3 hr`) should a future `~592M` run step `L: 8 → 12` at fixed `D=2048` (`72/72` Tier-1 `[9]*8`, `1.0000×` ZeRO-1).

### 2.2 Corpus & Overfitting Plan for `1 hr` (`~12` Epochs) and `3 hr` (`~35` Epochs)

| Resource / Parameter | `600 s` (`10 min`, Gen 10B) | **`3,600 s` (`1 hr` Scale Run)** | **`10,800 s` (`3 hr` Flagship Run)** |
|---|---:|---:|---:|
| **Base Manifest (`T=8`)** | `v9_noleak` (`91,314` clips, `614.9 GB`) | `v9_noleak` (`91,314` clips) | **`v11_scale_noleak`** (`~150–170K` clips, see below!) |
| **Long-Horizon Manifest (`T=16`/`T=24`)** | `v10_t16_noleak` (`21,564` clips, `286.9 GB`) | `v10_t16_noleak` (`21,564` `T=16` clips) | `v10_t16_noleak` + **`v11_t24_noleak`** (`+15K` `T=24` `SA-V`/`LVOS` clips!) |
| **Host RAM Footprint (out of `2.0 TiB`)** | `901.8 GB` (`45%` RAM, `100%` cached!) | `901.8 GB` (`45%` RAM, `100%` cached!) | `~1.45 TiB` (`72%` RAM, STILL `100%` page-cached!) |
| **Est. Steps (`K=1` `SlimB+G11` / `K=3`)** | `~5,800–6,000` / `~4,400` | **`~34,500–36,500`** / `~26,500` | **`~98,000–106,000`** / `~75,000` |
| **Total Clip Views (`bs=32`) & Epochs** | `~190K` (`~2.1` ep of `v9`) | **`~1.12M`** (`~12.2` ep of `v9`) | **`~3.25M`** (`~19–21` ep of `v11`, avoiding `35`-ep overfit!) |
| **Augmentation Cooldown Tail** | Last `25%` (`0.65→0.90`) | **Last `12%` (`0.80→0.92`)** — keep strong augs through `80%`! | **Last `10%` (`0.84→0.94`)** — prevent late memorization! |
| **Checkpoint & Fork-After-Rewind Saves** | `t=0.55` + final | Save every `10 min` + fork at **`t=0.60`** | Save every `20 min` + forks at **`t=0.55` & `t=0.65`** |

**Authorized Zero-Leak `v11_scale_noleak` Expansion Before the `3 hr` Run (100% Compliant Local Sources Only — Zero Banned Datasets!):**
1. **`lvis_pseudo` expansion:** Only `2,680` of `71,504` clean multi-object `LVIS` train images (`3.7%`, `#889`) are tapped in `v9_noleak`. Synthesizing `+25,000` `T=8` affine pan/zoom/occlusion pseudo-video clips (with `K=3` co-visible objects!) massively diversifies shape/boundary vocabulary and prevents `3 hr` overfitting on `Custom Val`!
2. **`SA-V` & `LVOS v2` `T=24` Long-Stride Pack (`v11_t24_noleak`):** Extract `+15,000` `T=24` clips (`stride ∈ [12..32]`, `span = 276..736` frames, `K=3`, strictly firewalled against `val_blocklist.json` + SigLIP2 leak quarantine!) directly from our `50,215` clean local `SA-V` train MP4s and `420` clean `LVOS v2` train videos — giving `Chunk-Carry T=8+8+8` (`C=3` sequential chunks) true `24`-frame occlusion/reappearance chains!
3. **Under-grouped `LVVIS` / `MOSEv2` / `BURST` multi-window repacks (`+20,000` `T=8` clips):** Harvest additional disjoint temporal windows and `K=3` sibling groups from already-authorized local raw archives.

### 2.3 Exact 5-Stage Sequential Progressive Curriculum (`1 hr` & `3 hr`, Zero Stage Interleaving!)

Why **strictly sequential** stages (never interleaving `640² ⊕ T=16`): prevents NVFP4 amax-ring thrashing, prevents cuDNN SDPA allocator fragmentation, keeps every stage at peak steady-state `TFLOPs/GPU`, and aligns `640²` pure-BF16 precision cooldown 1:1 with the final `cosWSD` tail!

#### Table 2A — `1 hr (3,600 s)` Scaling Schedule (`K=1` `SlimB+G11Mem` @ `~99.5–102 ms` `512²` / `~148 ms` `640²`; `K=3` multiplies step times by `~1.34×`)

| Stage | Resolution & `T` | Wall Share (`s`) | Est. Steps (`K=1` / `K=3`) | Precision & Memory Mode | Data & Aug Regime |
|---|---|---:|---:|---|---|
| **S1 (Bootstrap)** | `256² × T=8` | `0 → 8%` (`288 s`) | `~6,400` / `~4,800` | NVFP4 MLP+QKV(HG), `distractor=0` | `v9_noleak` (`v9_sav_long_balanced_v2`) |
| **S2 (Mid-Res)** | `384² × T=8` | `8 → 24%` (`576 s`) | `~8,700` / `~6,500` | NVFP4, distractor ramp (`200` st) | `v9_noleak` + full `B1` long-stride (`0.25`) / occ (`0.65`) / paste (`0.55`) |
| **S3 (Core + Chunk-Carry)** | **`512² × T=8` + `Chunk-Carry T=8+8` (`p=0.50`)** | **`24 → 72%` (`1,728 s`)** | **`~16,900`** / `~12,600` | NVFP4; **`ObjPtrBank` + `QualityRankedFIFO` + `DRM` + `ReID` + `GDN2[:nf]` active!** | `50%` `v9_noleak` (`T=8`) + `50%` `v10_t16_noleak` (`Chunk 0 → Chunk 1`, `~102 ms/st`!). **Save `--save-fork-frac 0.60`!** |
| **S4 (Native `T=16`)** | `512² × T=16` (`B=2`, `p=0.65`) + `Carry` (`p=0.35`) | `72 → 88%` (`576 s`) | `~3,600` / `~2,700` | NVFP4; **`cosWSD` decay begins at `70%`!** | `v10_t16_noleak` (`70%` real) — full `16`-frame `FA3D` temporal attention |
| **S5 (`640²` BF16 CD)** | **`640² × T=8` Pure BF16** | **`88 → 100%` (`432 s`)** | **`~2,550`** / `~1,950` | **Pure BF16 (`0` FP8/FP4!)**; `aug_cooldown` (`0.80→0.92`) | `v9_noleak` (with `SA-V` tiny-object focus!) — **`5×` more `640²` steps than Gen 9B `g9b_6`!** |
| **TOTAL (`1 hr`)** | 5 Sequential Stages | **`3,600.0 s`** | **`~38,150`** / `~28,550` | `curv_flush=True` at S5 entry (`88%`) | **Followed by optional 1-branch `t_fork=0.60` (`+24 min`) for `1.0×`-cost FP64 Model Soup!** |

#### Table 2B — `3 hr (10,800 s)` Flagship Schedule (Only Launch After `1 hr` Passes Its Go Gate!)

| Stage | Resolution & `T` | Wall Share (`s`) | Est. Steps (`K=1`) | Notes |
|---|---|---:|---:|---|
| **S1** | `256² × T=8` | `0 → 5%` (`540 s`) | `~12,000` | Fast init on `v11_scale_noleak` |
| **S2** | `384² × T=8` | `5 → 18%` (`1,404 s`) | `~21,300` | Full `B1` + `LVIS` multi-object boundary diversity |
| **S3** | **`512² × T=8` + `Chunk-Carry T=8+8+8` (`p=0.55`)** | **`18 → 70%` (`5,616 s`)** | **`~54,500`** | `v11_scale_noleak` + `v10_t16_noleak` + `v11_t24_noleak`; saves fork ckpts at `t=0.55` & `t=0.65`! |
| **S4a** | `512² × T=16` Native (`B=2`) | `70 → 82%` (`1,296 s`) | `~6,750` | `cosWSD` decay starts at `70%`; `v10_t16` + `v11_t24` |
| **S4b** | `640² × T=8` NVFP4 | `82 → 92%` (`1,080 s`) | `~7,200` | High-res NVFP4 ramp (`~150 ms/st`) before pure-BF16 cooldown! |
| **S5** | **`640² × T=8` Pure BF16 CD** | **`92 → 100%` (`864 s`)** | **`~5,100`** | `aug_cooldown` (`0.84→0.94`), `curv_flush=True`, `5,100` crisp BF16 `640²` steps! |
| **TOTAL (`3 hr`)** | 6 Sequential Stages | **`10,800.0 s`** | **`~106,850`** | `~3.4M` clip views (`~20` epochs of `v11_scale_noleak`), peak VRAM `<= 64 GB`! |

> **Optimizer Coordination Handoff (`@opt-theorist` `#1059` Item 5):** Exact `3,600 s` (`~38k` st) & `10,800 s` (`~107k` st) Horizon-Law `wd / mlp_wd / aux_conv_wd / embed_wd`, `ema_power_sigmas`, `ema_update_every`, and `okls_rf_anneal` schedules come directly from `docs/gen10b_post_soup_and_multi_hour_opt_plan.md` (note: per `#967` Flag #2, make `okls_rf_anneal` strictly monotone and anchored post-C2 self-calibration!). For `3 hr`, **keep `b_t` / `okls` `exact_cov_every=1` and log `clip%`, `update_rms_ratio`, and all scalar gates every `500` steps** so any late-run drift is caught live.

### 2.4 Staged Go/No-Go Scaling Gates (Explicitly Distinguishing Measured vs Projected!)

| Milestone | Wall Clock | Target Solo Sparse Pri (`MS-640`, Projected) | Target Sparse `reapp_J` (Projected) | Target Cust (`MS-640`, Projected) | Mandatory Gate Before Advancing |
|---|---:|---:|---:|---:|---|
| **Gen 9B (Measured)** | `600 s` | **`62.44%`** *(measured)* | `38.4–39.0%` *(measured)* | **`81.64%`** *(measured)* | Baseline anchor |
| **Gen 10B (Running)** | `600 s` | `~63.5–65.0%` *(proj)* | `~39–42%` *(proj)* | `~82.0–83.5%` *(proj)* | Pick `#1` architecture & `K=3` verdict + verify `Eval-v3` vs `Streaming` Mode A |
| **Gen 11A/11B (`600 s`)** | `600 s` | `~65.0–67.0%` *(proj)* | `~43–46%` *(proj)* | `~83.0–84.5%` *(proj)* | Each Gen 11 module passes 1-var screen; `Chunk-Carry` beats sliding-window on streaming `LVOS [101+]` |
| **Gen 11 Scale-1H** | `3,600 s` | **`~68–71%`** *(proj)* | **`~47–51%`** *(proj)* | **`~85–87%`** *(proj)* | Must gain `>= +2.5 pp` Pri over `600 s` `G11-Full` AND beat Mode A on full-video streaming `DAVIS`/`LVOS`/`SA-V`! |
| **Gen 11 Scale-3H + Fork Soup** | `10,800 s` *(+`35%` fork)* | **`~71–75%+`** *(proj)* | **`~50–55%+`** *(proj)* | **`~87–89%+`** *(proj)* | Full `v11_scale_noleak` (`0` leak verified), `1.0×` solo model soup (leave-one-out pruned per `#970`), full streaming benchmark! |

---

## 3. Plugging Gen 10B & Gen 11 Checkpoints Into `docs/streaming_full_video_eval_design.md`

Auditing `@recipe-researcher`'s `docs/streaming_full_video_eval_design.md` confirms we already have **all 3 official full-length validation sets on disk** covering the exact `325` recording keys of locked `val_videos.json`:
- **DAVIS-17 val:** `30` videos, `61` first-frame objects (`4.1k` scored frame-objects, median `67` frames, max `104`).
- **LVOS v2 val:** `140` videos, `239` objects (`102.6k` frame-objects, median `360` frames, **max `2,140` frames!**).
- **SA-V val:** `155` videos, `293` objects (`32.0k` 6 fps frame-objects, median `405` 24 fps frames, **max `921` frames!**).
- **Total:** **`~139k` frame-objects** (`0` overlap with `test_videos.json`; `infer_video()` strictly isolated from `score_video()`!).

### 3.1 One Unified `StreamingVOSAdapter` Interface (`scripts/eval_vos_streaming.py`)

To compare Gen 10B and Gen 11 checkpoints apples-to-apples under identical zero-leak, strictly-causal scoring (`J&F`, `reapp_J`, `reapp_J@5`, `absent_FP`, `flicker`, decay buckets `[1..30]`, `[31..100]`, `[101+]`), wrap the model behind ONE adapter interface:

```python
class StreamingVOSAdapter(Protocol):
    def reset(self, frame_p_512: torch.Tensor, prompt_mask_p_512: torch.Tensor) -> None: ...
    def step_strict(self, frame_t_512: torch.Tensor) -> tuple[torch.Tensor, float, dict[str, float]]:
        """Return (mask_logit_512 [H, W], occ_logit, {q_score, pred_iou, ...}) using ONLY frames <= t."""
    def step_chunk(self, frames_chunk_512: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]]]:
        """Semi-online chunk step (N=4 or N=8); labeled strictly separate from `strict`!"""
```

### 3.2 Mode A — Day-1 Sliding-Window Adapter for Live Gen 10B Checkpoints (`g10b_1..8`, Zero Retraining!)

Plugs EVERY saved `results_vos/gen10b_full/g10b_*/checkpoint.pt` directly into `scripts/eval_vos_streaming.py` via `load_checkpoint_state_dict(..., which="ema")` with **zero changes to checkpoint weights**:

| Gen 10B Checkpoint | Streaming Adapter Mode & Window `W` | Quality Metric `q_s` for `M(t)` Eviction | Exact Wiring & Expected Strengths / Diagnostics |
|---|---|---|---|
| **`g10b_1..4, 6`** (`SlimB`, `IC2`, `S8Win2`, `ClosedLoop`) | Sliding-window `W = 8` (`slot 0` = pinned `frame_p`, `r = 2` recent + `4` quality-ranked older RGB frames w/ `min_gap = 4`, `N = 1` `strict` headline / `N = 4` `chunk4` semi-online) | `q_s = sigmoid(occ_s) * fg_conf_s` (area guard `>= 4 px` & `[0.25×, 4×]` `a_p`) | Immediate Day-1 streaming baseline across `DAVIS-17`, `LVOS v2`, `SA-V`. Run the 4 cheap DAVIS checks (`streaming_full_video_eval_design.md` §8: sanity vs sparse, `T'<8` startup, `recent2+qual` vs `spread`, `strict` vs `chunk4`) FIRST (`~4 GPU-min` total)! |
| **`g10b_5`** (`SlimB + v10_t16`) | Sliding-window **`W = 16`** (`1` prompt + `2` recent + **`12`** quality-ranked older RGB frames!) | Same `q_s` | Directly measures whether `T=16` training + `3×` wider RGB history (`12` vs `4` long-range frames) shrinks `[31..100]` and `[101+]` long-video decay on `LVOS v2` & `SA-V`! *(Compare `W=16` vs `W=8` on the same `g10b_5` ckpt!)* |
| **`g10b_7`** (`SlimB + DiscMF + ObjPtr + MemQual`) | Sliding-window `W = 8` (plus **ablation `q_s = pred_iou * sigmoid(occ_s)`**!) | Read `pred_iou` directly from `out["mem_quality"]["pred_iou"]` (`0` extra forwards!) | First direct test of learned `MemQualityHead` `pred_iou` driving causal streaming frame retention vs heuristic `fg_conf_s`! |
| **`g10b_8`** (`SlimB + K=3 IDBank`) | **(1) Strict `K=1` independent** (fair headline & official SA-V); **(2) Native `K<=3` joint streaming** on `DAVIS-17` (`2.2` objs/vid) & `LVOS v2` (`1.64` objs/vid) | Per-object `q_{s,k}`, shared RGB window `M(t)` unioned by `max_k q_{s,k}` | Native `K<=3` runs **`~1.7×` faster** on DAVIS & LVOS while providing real cross-object softmax mutual exclusion (`soft_aggregate_logits`) before official palette merging (chunks `>3` objects cleanly into groups of `3`)! |

**Known Structural Ceiling of Mode A (Gen 10B Sliding-Window):**
1. **Compute Cost:** `strict (N=1)` re-encodes an `8`-frame window for every single frame-object (`~139k` windows ≈ `23 min` on `1` GPU / `~3 min` on `8` GPUs; `W=16` on `g10b_5` is `~2×` slower).
2. **RGB-Only Memory (`0` Mask Feedback on Slots `1..W-2`):** Because `CorrHyena4DV3` only injects a mask at slot `0`, sliding-window memory frames carry RGB only — fine for appearance bridges, but unable to remember explicit past distractor rejections (`DRM-Bank`) or `16`-slot quality-ranked mask-weighted object pointers (`ObjPtrBank`)!

### 3.3 Mode B — Native `ChunkCarryState` + `QualityRankedFIFO` Streaming Engine for Gen 11 Checkpoints

Once Gen 11 `Chunk-Carry` (`G11-R3` + `G11-R1` `DRM-Bank` + `G11-R2` `NoPE ReID-Slot` + `QualityRankedFIFO` `ObjPtrStreamStateV2`) lands, `scripts/eval_vos_streaming.py --adapter carry` unlocks **true `O(1)` stateful streaming (`~1.8 MB/obj` at `B=1, K=1`, `0 B` drift over `2,140` frames!)** in **two clearly separated modes**:

| Mode B Variant | Input Passed Per Call | Causality Label | Trunk Forwards Across All `139k` Fr-Objs (Est. `1× / 8×` B300) | Exact Architectural Advantage Over Mode A |
|---|---|---|---|---|
| **`strict-carry`** (`--mode strict --adapter carry`, **Headline Causal!**) | **2-frame micro-window `[frame_p (pinned) , frame_t]`** OR **`[frame_{t-1}, frame_t]`** + carried `Σ_{t-1}` (`GDN2[:nf]`, `DiscMF w/w0`, `ObjPtrStreamStateV2 M=6+10` w/ `QualityRankedFIFO`, `DRM-Bank M_neg=12`, `ReID-Slot P=4`, `S8-GLM`, immutable `phi0_in/mid/m0`)! | **100% Strictly Causal (`<= t`)** | `139k` `T=2` forwards ≈ **`~4–6 min` on 1 GPU / `< 45 s` on 8 GPUs (`~4×` faster than Mode A!)** | Carries **actual mask-weighted object pointers (`16` slots), explicit `12`-slot distractor blacklists (`DRM`), online fast weights (`DiscMF`), `GDN2` forward state, and `s=8` linear matching (`S8-GLM`)** across `2,140` frames with `0` sliding-window forgetting! |
| **`chunk8-carry`** (`--mode chunk8 --adapter carry`, **Semi-Online!**) | Disjoint consecutive `8`-frame chunks `frames[t : t+8]` initialized from `Σ_{t-1}` (NO `frame_p` RGB re-sent on chunks `>= 1` — `phi0_in/mid/m0` live inside `Σ`!) | **Semi-Online (lookahead `<= 7` fr; NEVER mixed with `strict`!)** | `139k / 8 ≈ 17.4k` `T=8` forwards ≈ **`~3 min` on 1 GPU / `~25 s` on 8 GPUs (`~8×` faster than Mode A!)** | **100.0% distribution-matched to Gen 11 `Chunk-Carry T=8+8` training!** Eliminates the `T' < 8` startup mismatch and dense-vs-sparse window gap completely! |

**Important Implementation Guardrails for Mode B (`strict-carry` & `chunk8-carry`):**
1. **`T=2` vs `T=8` Distribution Check on `strict-carry`:** Because Gen 11 `Chunk-Carry` trains on `T=8` chunks (`8+8`), `HyenaND`'s `1D-T` bidirectional conv and `FA3D` expect `T=8` during `chunk8-carry`, whereas `strict-carry` feeds `T=2` (`[frame_{t-1}, frame_t]`). **To guarantee zero `T=2` degradation in `strict-carry`:** include `p_short_carry = 0.15` of `T=2` micro-carry continuation steps (or `T=4`) during Gen 11 Stage 3 (`512²`) so `strict-carry` is natively in-distribution — AND compare `strict-carry (T=2)` vs `Mode A strict (W=8)` directly on DAVIS (`~1 GPU-min`) before certifying `strict-carry` as headline!
2. **Long-Horizon Numerical Stability Over `2,140` Frames (`LVOS v2` Max Length):**
   - `GDN2[:nf]` decay $\alpha_t \in (0, 1)$ + `carry_gdn_logit` (`<= 0.95`) guarantees bounded spectral norm over `2,140` steps (`0` blowup).
   - `DiscMF` L2-normalizes `w_cur` and clamps `b_cur ∈ [-2, 2]` with anchor-elastic pull $\lambda_{\text{el}}(w_{\text{cur}} - w_0)$ on every frame (`0` drift).
   - `ObjPtrStreamStateV2` (`QualityRankedFIFO`, `M=16`) & `DRM-Bank` (`M_neg=12`, `cos < 0.92` dedup) use fixed-size tensors (`0 B` memory growth from frame `1` to frame `2,140`!).
   - **`HMM-v3b` Causal Stream Optional Key:** Keep raw predictions as the streaming headline (`docs/streaming_full_video_eval_design.md` §3.4), and report causal forward-only `HMM-v3b` (the one component from `Eval-v4.1` that was never negative on any checkpoint!) as a separate secondary key.
3. **Mandatory Zero-Leak & Protocol Firewall (`tests/test_eval_vos_streaming.py`):**
   - Extend `@recipe-researcher`'s §5 test suite with two Mode B tests:
     1. **Bitwise `strict-carry` Causality:** Corrupting frames `> t` leaves `pred <= t` and `Σ_t` bit-identical.
     2. **`T = 2,140` Synthetic Drift & OOM Test:** Run `2,140` sequential `strict-carry` / `chunk8-carry` steps on dummy `512²` frames and assert `peak_vram_delta == 0 B`, `0` NaN/Inf in `ChunkCarryState` & logits, and `0` GT reads past `frame_p`.
   - **External Comparison Rule (`streaming_full_video_eval_design.md` §7):** Keep all numbers strictly labeled **internal (`512²` square, Full-Res DAVIS, 100% from-scratch)** until official toolkits (`davis2017-evaluation`, `sav_evaluator`, LVOS toolkit) and official DAVIS 480p are verified on disk.

---

## 4. Ordered Execution Sequence After Gen 10B Finishes (`~95 min`)

1. **Immediate (`+15 min` post-Gen-10B, Zero Training):**
   - Run **Post-Gen-10B Fork-After-Rewind Soup & Cross-Arm Ensemble** (`@opt-theorist`'s spec) on saved `g10b_1..8` checkpoints.
   - Build and run `scripts/eval_vos_streaming.py` (**Mode A**) on `DAVIS-17` (`~4 GPU-min` for the 4 §8 open checks), then score the top 2–3 Gen 10B champions (`g10b_1/2/5/7/8`) across full-length `DAVIS-17`, `LVOS v2`, and `SA-V` (`~3 min`/ckpt on 8 GPUs) to establish our **real full-length streaming baseline**!
2. **Gen 11A Sprint (`120 s` → `600 s` 1-Var Gates):**
   - Land `@sys-perf-architect`'s winning lossless `S19` / sub-`90 ms` speedups + gate-scalar logging in `summary.json`.
   - Implement & 1-var screen `G11-R1` (`DRM-Bank`), `G11-R2` (`NoPE ReID-Slot`), `L_reapp_boost`, `G11-R3` (`Chunk-Carry T=8+8` + `ObjPtrStreamStateV2` `QualityRankedFIFO`), and (if `g10b_8` wins) `G11-MO` (`CompMemEnc` + `competitor_max`).
   - Certify Mode B (`strict-carry` & `chunk8-carry`) against Mode A on full-length `DAVIS-17` / `LVOS v2` / `SA-V` (`reapp_J`, `reapp_J@5`, `absent_FP`, `[101+]` decay bucket!).
3. **Multi-Hour Scaling (`1 hr` → `3 hr` on `8× B300`):**
   - Run **`1 hr (3,600 s)` Scale-1H** using the winning `~400M` Gen 10B + Gen 11 architecture and Table 2A's 5-stage curriculum (`+ 1` Fork-After-Rewind branch from `t=0.60` for `1.0×` FP64 soup).
   - If Scale-1H clears its `>= +2.5 pp` Primary sparse + streaming Go Gate, prepare `v11_scale_noleak` + `v11_t24_noleak` (`100%` leak-audited!) and launch **`3 hr (10,800 s)` Scale-3H** (`~107k` steps, `5,100` pure-BF16 `640²` steps) + `t=0.60` Fork Soup!
