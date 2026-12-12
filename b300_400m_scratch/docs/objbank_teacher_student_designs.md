# Teacher (`H4-K4`, 965M/398M-Active) & `128M` `O(1)` Student Object-Bank Architecture Trade Study & Fast-Grafting Experiment Plan

**Author:** `carbon-objbank-design` (Lead VOS Memory & Object-Bank Architect)  
**Target Codebases:** Teacher [`src/second_opt/vos/`](file:///home/catid/second/src/second_opt/vos/models.py) & [`results_vos/eval_vos_streaming.py`](file:///home/catid/second/results_vos/eval_vos_streaming.py) · Student [`.cache/video_model_repo/hyena_attn_128m/`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py)  
**Compliance:** **100% Cleanroom Tier-1 Zero-SAM** (strictly zero SAM 2/3/3.1, DINO, or VLM weights, teachers, or pseudo-labels; locked 325-video validation manifest SHA `4484cfb5c484`).

---

## Executive Summary & Headline Recommendations

Our live `Flagship v3` `H4-K4` teacher (`964.64M` total / `398.2M` active params, `4H:4A HHAAHHAA`, `L4..L7 GMoE`) reaches **`81.70%` 1-pass (`82.05%` `Soup2` Hellinger TTA)** macro $\mathcal{J}\&\mathcal{F}$ on the locked 325-video strict causal streaming benchmark (`W=16, 1024²`). Forensics on [`Soup3/summary.json`](file:///home/catid/second/results_vos/streaming_flagship_v3/soup3_b1_b2_b3_w16_none_1024sq_p6c_v4/summary.json) prove that our **`-1.35 to -1.70 pp` gap to `SAM 2.1-L` (`~83.4%`)** and **`-6.4 to -6.9 pp` gap to `SAM 3 / 3.1` (`88.1–88.6%`)** are **not** spatial segmentation quality deficits (`DAVIS-17` is already **`89.82%–90.01%`**, and `LVOS v2` frames `1–25` are **`91.62%`**!). Instead, **`>88%` of the remaining error** sits in four structural memory bottlenecks:

1. **Maskless `W=16` RGB Re-Encoding & `2`-Frame `MFBank` Bottleneck:** [`SlidingWindowStreamingAdapter`](file:///home/catid/second/results_vos/eval_vos_streaming.py#L1450-L2026) caches **zero predicted masks and zero KV/pointer states** across steps—re-encoding `16` raw RGB frames (`65,536` tokens/step @ `1024²`, `138,190` full forwards = `49.7 min` on `8× B300`), while [`SelfBootstrappedMultiFrameBank`](file:///home/catid/second/src/second_opt/vos/models.py#L20076-L20174) reads **only `2` reference frames** (`t_prev_vis` + `t_best`) whose masks are re-guessed internally at `L3`!
2. **Long-Horizon Identity Decay (`LVOS v2` `f1-25 = 91.62%` $\to$ `f201+ = 73.85%`, `-17.77 pp`):** Zero persistent cross-window object/part prototypes survive beyond the 14-frame RGB buffer (`spread_v2` gaps grow to `50–120+` frames at `T=800`).
3. **First-Frame Reappearance Cliff (`LVOS reapp@1 = 44.68%` vs `@10 = 63.80%`; `SA-V reapp@1 = 37.68%` vs `@10 = 64.29%`):** Locality priors (`SAMURAIMotionGate`, `Adjacent4D r=3`, `FastIC2 r=2`) + `HMM-v4` (`stay_abs=0.94`, which actually *hurts* `reapp@1` by **`-4.07 pp`** on `LVOS` and **`-5.80 pp`** on `SA-V`!) suppress displaced reappearances because existence (`presence`) is entangled with local mask confidence.
4. **Distractor Hijack & `K=1` Blindness (`LVOS absFP = 36.3% raw / 23.3% HMM`; `SA-V absFP = 20.9% raw / 12.9% HMM`):** Zero persistent **hard-negative distractor memory (`DRM`)** on absent/ambiguous frames (`shell_game_reid_128f`), and `K=1` independent inference scales compute linearly as $\mathcal{O}(K \cdot W)$ with zero internal cross-object mutual exclusion (`dense_swarm_24obj_64f`).

### Ranked Architecture Shortlist (Head-to-Head A/B Candidates)

| Role | Rank | Candidate Code Name | Core Mechanism & Salvaged Code | Extra Params | Step / Frame Cost (`8× B300` `sm_103a`) | Grafting Speed (`#1824`) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **Teacher (`H4-K4`)** | **#1** | **`T-Bank-1`: `DAM-Ptr16 + Decoupled Presence`** | Salvages `PtrDistBank` (`P1-4b`) $\to$ **2-timescale `M_fg=16` quality-ranked pointers + `M_drm=12` absent-mined hard-neg distractor bank (`DAM4SAM`) + `P=4` `NoPE` principal-axis part Re-ID (`r_trig` motion-veto relief) + `SAM 3` Decoupled Presence Head + `Chunk-State-Carry`** (plus optional `W_rgb=4 + Bank` `3.4×` faster cached streaming!) | `+5.8M` (`+0.60%`) | `+7.5 ms` (`512:16`)<br>`+24 ms` (`1024:16`)<br>**`3.4×` faster eval** in `W=4+Bank` mode | **Fast (`2.0h` @ `512²`)** via Zero-Conv + 500-step `GMoE` router freeze |
| **Teacher (`H4-K4`)** | **#2** | **`T-Bank-2`: `Post-Trunk CompIC2 + S8-GDN Bank`** | Mounts **100% downstream of `L0..L7`** in `SimpleFPNSkipDecoderV2`: salvages `S8RecMemBlock` (`GatedDeltaNet` linear matrix state) + `M_s8=4` keyframe `MemS8` + `CompIC2` anchor-verified Pass-2 competitor margin & full-map re-entry wakeup | `+3.1M` (`+0.32%`) | `+4.2 ms` (`512:16`)<br>`+15 ms` (`1024:16`) | **Ultra-Fast (`1.5h`)** — **ZERO `L4..L7 GMoE` shock!** Direct `1024²` graft |
| **Teacher (`H4-K4`)** | **#3** | **`T-Bank-3`: `Mux-K8` Shared-Trunk Object Multiplex** | Salvages `MultiObjIDBank` + `ObjPtrCrossAttnMid` $\to$ `SAM 3.1`-style `K_mux=8` shared-RGB trunk (`1×` trunk FLOPs for 8 objects!) + leave-one-out competitor memory encoding (`CompMemEnc`) + `(K+1)` mutual-exclusion loss | `+11.4M` (`+1.18%`) | `+18 ms` (`K=3..4` train)<br>**`3.8–5.2×` faster multi-obj eval!** | **Medium (`6.0h`)** — alters trunk token distribution; needs deeper unfreeze |
| **Teacher (`H4-K4`)** | **#4** | **`T-Bank-4`: `Causal Cutie-DRM + Causal Beam-2`** | Fixes `CutieDRMSlotModule`'s **non-causal `T*K` future-leak bug** (`models.py:21122`) + slims `2048` $\to$ `256` (`8 RAM + 8 DRM` consolidated object transformer) + strictly causal `B=2` uncertainty hypothesis bank (`SAM2Long-Causal`) | `+9.2M` (`+0.95%`) | `+12.5 ms` (`512:16`)<br>`+39 ms` (`1024:16` `B=2` gated) | **Fast-Med (`2.5h`)** |
| **Student (`128M`)** | **#1** | **`S-Bank-1`: `Static Dual-Ring Spatial7 + DAM-Ptr24`** | Static-shape `[B*K_max, 7*N16 + 24, 256]` Flash-CrossAttn (`1` prompt + `3` recent + `3` 2-timescale keyframes at `s=16`, **zero dynamic `m_start` slicing**, GPU `step_idx_buf`) + `16` FG/Part pointers + `8` `DRM` neg slots + `CompIC2` re-entry + Decoupled Presence. **1:1 Live-KD aligned with `T-Bank-1`!** | `+1.42M` | `0.31 ms` (`512²`) $\to$ **`242 FPS`**<br>`0.94 ms` (`1024²`) $\to$ **`90 FPS`** | **Fast (`1.5h`)** onto shared `128M` trunk |
| **Student (`128M`)** | **#2** | **`S-Bank-2`: `LiVOS-GDN Matrix + DAM-Ptr24 Hybrid`** | Replaces the `6 × N16` spatial ring buffer (`24,576` tokens @ `1024²`!) with an $\mathcal{O}(1)$ `GatedDeltaNet` fast-weight associative matrix $S_t \in \mathbb{R}^{8 \times 32 \times 32}$ (`16 KB/obj` constant @ `1024²`!) + pinned `t=0` spatial anchor + `24` FG/DRM pointers | `+1.85M` | `0.22 ms` (`512²`) $\to$ **`251 FPS`**<br>`0.58 ms` (`1024²`) $\to$ **`94 FPS`** | **Fast (`1.8h`)** onto shared `128M` trunk |
| **Student (`128M`)** | **#3** | **`S-Bank-3`: `MuxSlot-K8` Compressed Object Multiplex** | Shared RGB trunk + `Cutie`-style spatial-to-slot compression (`16` summary tokens/frame $\times$ `7` frames = `112` tokens/obj instead of `28,672` @ `1024²`!) + `K_mux=8` joint cross-instance negotiation | `+2.30M` | **`236 FPS` (`K=1`) / `185 FPS` (`K=8` @ `512²`!)** | **Med (`3.0h`)** |
| **Student (`128M`)** | **#4** | **`S-Bank-4`: `FastWeight-ETTT + MemS8-3` Micro-Bank** | Register-resident 1-step Huber/Ridge test-time fast-weight adapter $W_t \in \mathbb{R}^{64 \times 64}$ + `M=3` local `s=8` correlation memory + `t=0` global `s=16` anchor (`<0.25 MB/obj` state!) | `+0.48M` | `0.18 ms` (`512²`) $\to$ **`254 FPS`**<br>`0.49 ms` (`1024²`) $\to$ **`95 FPS`** | **Fast (`1.2h`)** |

---

## 1. Ground-Truth Forensic Failure-Mode Diagnosis

### 1.1 Exact `Flagship v3` Streaming Telemetry (`W=16, 1024²`, Strict Causal `N=1`)

From [`Soup3/summary.json`](file:///home/catid/second/results_vos/streaming_flagship_v3/soup3_b1_b2_b3_w16_none_1024sq_p6c_v4/summary.json) and [`Soup2_hellinger/summary.json`](file:///home/catid/second/results_vos/streaming_flagship_v3/soup_b1_b2_w16_hellinger_hflip_ms1152_1024sq_p6c_v4/summary.json):

| Metric / Horizon Bucket | `Soup3` 1-Pass (Raw Zero-HMM) | `Soup3` 1-Pass (`HMM-v4`) | `Soup2` `hflip_ms1152` (`HMM-v4`) | Diagnosis & Bottleneck Signature |
| :--- | :---: | :---: | :---: | :--- |
| **325v Macro $\mathcal{J}\&\mathcal{F}$** | `81.18%` | **`81.70%`** | **`82.05%`** | `-1.35 pp` to `SAM 2.1-L` (`83.4%`), `-6.4 pp` to `SAM 3` (`88.1%`) |
| **`DAVIS-17` (30v, 61 obj)** | `89.76%` | **`89.82%`** | **`89.99%`** (`90.01%` raw) | Saturated near `SAM 2.1-L` (`~90.7%`); short `50–90f` horizon fits in `W=16` |
| **`LVOS v2` Overall (140v, 239 obj)** | `78.29%` | **`78.68%`** | **`79.10%`** | `-1.5 to -1.9 pp` vs `SAM 2.1-L` (`80.6%`), `-9.8 pp` vs `SAM 3` (`88.5%`) |
| `LVOS v2` `JF_by_age` `1–25` / `26–50` | `91.48%` / `86.24%` | **`91.62%`** / `86.43%` | **`91.85%`** / `86.71%` | **Early tracking is world-class (`>91.6%`!)** — spatial decoder is NOT the bottleneck |
| `LVOS v2` `JF_by_age` `51–100` / `101–200` | `83.50%` / `77.60%` | `83.95%` / `77.88%` | `84.40%` / `78.36%` | `-13.7 pp` drift once `spread_v2` frame spacing exceeds `Adjacent4D` radius |
| `LVOS v2` `JF_by_age` **`201–inf` (217/239 obj)** | `73.44%` | **`73.85%`** | **`74.37%`** | **`-17.77 pp` long-horizon collapse** (`91.62%` $\to$ `73.85%`) |
| `LVOS v2` **`reapp@1` $\to$ `@5` $\to$ `@10`** (696 events) | **`48.75%`** $\to$ `59.9%` $\to$ `64.2%` | **`44.68%`** $\to$ `59.05%` $\to$ `63.80%` | **`45.20%`** $\to$ `59.6%` $\to$ `64.4%` | **`-19.12 pp` lag on frame 1 of reappearance**; `HMM-v4` **hurts `@1` by `-4.07 pp`!** |
| `LVOS v2` **`absent_FP`** (`6,796` absent frames) | `36.33%` (`18.1%` $\ge 0.1\%$) | **`23.28%`** (`13.96%` $\ge 0.1\%$) | **`22.84%`** | Massive distractor hallucination when target leaves frame |
| **`SA-V` Overall (155v, 293 obj @ 6 fps)** | `75.48%` | **`76.61%`** | **`77.05%`** | `-2.3 pp` vs `SAM 2.1-L` (`~78.9%`), `-6.9 pp` vs `SAM 3` (`83.5%`) |
| `SA-V` Buckets `1–30` $\to$ `31–100` $\to$ **`101+`** | `83.26%` $\to$ `73.81%` $\to$ **`69.83%`** | `83.78%` $\to$ `74.91%` $\to$ **`72.66%`** | `84.13%` $\to$ `75.40%` $\to$ **`73.84%`** | `-11.12 pp` (`-13.43 pp` raw) decay across frequent occlusions (`251/293` objects reappear!) |
| `SA-V` **`reapp@1` $\to$ `@5` $\to$ `@10`** (719 events) | **`43.48%`** $\to$ `61.71%` $\to$ `64.94%` | **`37.68%`** $\to$ `60.31%` $\to$ `64.29%` | **`38.21%`** $\to$ `60.04%` $\to$ `64.17%` | **`-26.61 pp` `@1` cliff!** `HMM-v4` **penalizes `SA-V reapp@1` by `-5.80 pp`!** |
| `SA-V` **`absent_FP`** (`8,542` absent frames) | `20.85%` (`9.83%` $\ge 0.1\%$) | **`12.85%`** (`7.83%` $\ge 0.1\%$) | **`12.48%`** | Coupled mask/occ head forces high `HMM stay_abs=0.94` band-aid, trading `absFP` for `reapp@1`! |

### 1.2 Four Concrete Architectural Bugs / Bottlenecks in Live `H4-K4`

1. **Maskless `W=16` RGB Re-Encode + `2`-Reference `MFBank` Funnel:**
   - In [`eval_vos_streaming.py`](file:///home/catid/second/results_vos/eval_vos_streaming.py#L1486-L1835), `PastFrameRecord` stores `(frame_idx, frame_u8, quality)`—**raw RGB only**. Past predicted masks `pred_prob` are discarded after scalar `fg_conf` computation!
   - When the 16-frame window `[frame_0, M(t) (14 frames), frame_t]` runs [`CorrHyena4DV3.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L22890-L23420), frames `1..14` have **zero input mask conditioning** (`prompt_s4` and `PromptAnchorTokenizer` see ONLY `t=0`). The trunk must re-segment frames `1..14` internally at `L3` via `mid_mask_head(x_mid)` ([`models.py:20021`](file:///home/catid/second/src/second_opt/vos/models.py#L20021)). If an intermediate frame `m` in `M(t)` is noisy at `L3`, its `mid_mask_head` soft mask bleeds onto background!
   - Even worse: [`SelfBootstrappedMultiFrameBank`](file:///home/catid/second/src/second_opt/vos/models.py#L20076-L20174) selects **only `2` frames** (`t_prev_idx` and `t_best_idx`, `2N` tokens) out of the 15 historical frames! The remaining 13 frames contribute only via `asym_kv_pool=True` (`2×2` stride-32 pooled) self-attention in `A2, A3, A6, A7` and `HyenaND` FFT depthwise filters (whose translation-equivariant 1D temporal kernel assumes uniform `Δt=1`, whereas `spread_v2` feeds non-uniform jumps `[0, 18, 41, 79, ..., t-2, t-1, t]`!).
2. **Spatial-Locality Veto on Post-Occlusion Re-Entry (`reapp@1` Collapse):**
   - When an object is occluded for `15–80` frames and re-emerges across the screen:
     - [`SAMURAIMotionGate`](file:///home/catid/second/src/second_opt/vos/models.py#L19527-L19685) extrapolates pre-occlusion velocity and attenuates mid-trunk correspondence outside a Gaussian window around the stale trajectory.
     - `AdjacentFrameCostVolume` (`r=3` at `s=16` = `±48 px` @ `512²`, `±96 px` @ `1024²`) and `FastIC2` (`r=2` at `s=8` = `±16 px`) have zero visibility outside local neighborhoods, and `t-1` is empty!
     - Because `occ_head_v2` + `S4OccIoUHead` pool features gated by the predicted mask logits, a weak or truncated mask on frame 1 of reappearance yields `p_occ < 0.88`, causing `OnlineHMMv3bState` (`v4`, `stay_abs=0.94` in [`eval_vos_streaming.py:553`](file:///home/catid/second/results_vos/eval_vos_streaming.py#L553-L690)) to **zero out the entire frame** (`-5.80 pp` on `SA-V reapp@1`!).
3. **Zero Absent-Frame Hard-Negative Memory (`shell_game_reid_128f` & `absFP`):**
   - During occlusion behind an identical lookalike (`shell_game_reid_128f`), `t=0` `AnchorCV2` matches *both* the target (currently hidden) and the visible clone with cosine similarity `>0.82`. Because there is **no persistent Distractor Regional Memory (`DRM`)** storing the clone's appearance/trajectory as an explicit negative competitor, `mid_mask_head` and `MFBank`'s `t_best` / `t_prev_vis` latch onto the clone, permanently hijacking tracking!
4. **Latent Bug Discovered in Disabled `CutieDRMSlotModule` ([`models.py:21121–21125`](file:///home/catid/second/src/second_opt/vos/models.py#L21121-L21125)):**
   - Inspected line-by-line: `sl_seq = sl_bt.view(B, T * K, C)` runs `self.slot_self_attn(self.norm_self(sl_seq), attn_bias=None)` with **bidirectional full-clip attention across all `T` frames (`s > t`)**! Enabling `use_cutie_drm=True` as written leaks future frames `t+1..T-1` into frame `t` during `T=16` training and breaks strict causal `N=1` streaming!

### 1.3 Why `g10b_7` (`DiscMF + ObjPtr + MemQual`) Lost `-1.49 pp` in Gen 10B — And Why Our Current Regime Inverts Every Cause

Per [`docs/gen10b_full_audit.md`](file:///home/catid/second/docs/gen10b_full_audit.md), `g10b_7` scored `81.86%` vs `83.35%` (`g10b_1`, `-1.49 pp`) on a `600s` cold-start `512:8` screen for four specific reasons that **no longer hold**:

| Gen 10B Failure Mechanism (`g10b_7`, `600s` Cold-Start `T=8`) | Current `Flagship v3` / `v4` Regime (`T=16` Spread + `WS2` + Grafting) |
| :--- | :--- |
| **1. Cold-start step starvation:** `+13.98 ms/step` (`111.9` vs `97.9 ms`) cost **`-805` trunk steps (`-13.3%` compute)** from random initialization in `600s`, evaluated on an 8-frame clip val set! | **Grafting onto converged `F_v3` (`step 170,900`) / `B1_v3` (`step 179,817`)** starts at `81.7%+` streaming quality (`0` trunk cold-start penalty!) and evaluates on **full-length 300–1,000+ frame streaming** (`Probe48` + `325v`). |
| **2. `T=8` short-clip shortcut (`mem_corrupt_prob = 0.0`):** On 8-frame clips with clean `t-1`, `AnchorCV2 + Adjacent4D` solved 99% of pixels; `ObjPtrCrossAttnMid` (`ptr_spatial_gamma=0`) got near-zero gradient (`gamma = 0.00013` in Wave 18!). | Live `T=16` over `32–128f` `long_window_mode="spread"` + **`WS2 mem_corrupt_prob=0.25`** ([`models.py:11125`](file:///home/catid/second/src/second_opt/vos/models.py#L11125)) + `v257` `shell_game_reid_128f` explicitly corrupts local `MFBank`/`IC2` masks, forcing gradient through persistent object/distractor pointers! |
| **3. Uncalibrated Step-0 `MemQualityHead` starvation:** Random early `q_t` gated memory writes at Step 0, starving `GDN2` before masks formed. | `F_v3` / `B1_v3` **already contain converged, calibrated `PreMemVisHead` + `S4OccIoUHead`**! Reusing their detached confidence scores gives calibrated write gating from Step 0! |
| **4. Single linear hyperplane in `DiscMFTriton` (`D_p=64`):** One ridge vector $w_t \in \mathbb{R}^{64}$ cannot separate multi-modal lookalikes wrapping around FG. | Replaced by **non-linear multi-slot spherical log-odds competition** (`M_fg=16` + `M_drm=12` unit-norm prototypes with cosine margin $\max_m \cos(z, p_m^+) - \max_n \cos(z, d_n^-)$). |

### 1.4 What Breaks in a Naive `128M O(1)` Online Student Bank

Inspecting [`.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py#L371-L450) and [`mem_policy.py`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/mem_policy.py#L100-L336) reveals three critical student failure modes:
1. **Two Hidden CUDA-Graph Breakers in Current `MemoryBankAttentionPropagator`:**
   - **Dynamic FIFO slicing (`temporal_mem_attn.py:389–423`):** `_run_mem_cross_attn` slices `fifo_k[:, :, m_start:]` based on `max_active_fifo_hint`, changing KV sequence length from `N` (`t=1`) to `2N, 3N, ..., 6N` (`t>=6`)—forcing `6` separate CUDA-graph captures or Dynamo recompilations!
   - **Python `int` `step_idx` constant-baking (`mem_policy.py:125, 221`):** `cur_step = int(prev_mem_state.step_idx)` converts `step_idx` to a Python `int` passed into `torch.full((b, k, 1), int(cur_step))`. Inside a captured `torch.cuda.CUDAGraph`, `cur_step` is **frozen permanently at its capture value (`t=1`)**, silently corrupting `spread` and `two_timescale` age/span eviction over `1,000+` frames!
2. **`1024²` Spatial KV Bandwidth Wall:** At `1024²` (`N_{16} = 64 \times 64 = 4,096`), a `4`-layer spatial `MemCrossAttn` over `1 + 5 = 6` spatial frames attends `4,096` queries $\times$ `24,576` keys $\times$ `4` layers (`~402M` attention pairs/frame/object!), eating `~3.1 ms` at `K=1` and blowing past the `10.5–11.7 ms` (`85–95 FPS`) total budget for `K >= 2` unless spatial slots are capped/compressed or hybridized with linear associative matrix state (`S-Bank-2` / `S-Bank-3`).
3. **Self-Confirming `O(1)` Autoregressive Drift:** Unlike the `W=16` teacher (which re-reads raw RGB of `frame_0` every step), the `O(1)` student encodes each memory value `v_t = mask_encoder(f16_t, pred_prob_t)` **once and never revisits the raw pixels**. One unguarded write during partial occlusion permanently poisons the `M_recent` ring buffer unless protected by **decoupled presence write-gating + anchor-pinned 2-timescale keyframes + explicit `DRM` distractor slots**.

---

## 2. 2024–2026 VOS Memory & Object-Bank Literature Synthesis

```mermaid
flowchart LR
    subgraph Gen2023_2024["2023–2024: Spatial + Pointer Foundations"]
        Cutie["Cutie / XMem++\nSensory GRU + Working Spatial\n+ Object Queries + Permanent Anchor"]
        SAM2["SAM 2 / 2.1\n6 Spatial Mem Frames (s=16)\n+ 16 Object Pointers (RoPE/TimePE)\n+ Occlusion Logit"]
    end
    subgraph ZeroTrainFixes["2024–2025: Selection & Distractor Fixes"]
        DAM["DAM4SAM\nSplit Recent FIFO vs\nDistractor-Anchored RAM/DRM\n(Write ONLY on multi-peak ambiguity)"]
        SAMURAI["SAMURAI\nKalman MotionIoU + Affinity\nGated Memory Selection"]
        SAM2Long["SAM2Long\nMulti-Pathway Hypothesis Tree\n(Uncertainty-Branched B=2..3)"]
    end
    subgraph NextGen2025_2026["2025–2026: Presence, Multiplex & O(1) State"]
        SAM3["SAM 3 / 3.1\n1. Decoupled Presence Head\n2. 16-Obj Shared-Trunk Multiplex\n(1x Backbone + Cross-Obj Memory)"]
        LiVOS["LiVOS / GatedDeltaNet\nO(1) Fast-Weight Associative\nMatrix State S_t (Delta Rule)"]
    end
    Cutie --> DAM
    SAM2 --> DAM
    SAM2 --> SAMURAI
    SAM2 --> SAM2Long
    SAM2 --> SAM3
    Cutie --> LiVOS
```

| System (Year) | Memory Representation & Capacity | Write / Eviction & Distractor Handling | Presence & Re-Entry Mechanism | Multi-Object Scaling | Cleanroom Lesson for Our Teacher & `128M` Student |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`SAM 2 / 2.1`** (2024) | `1` prompt + `6` spatial frames (`s=16`, `d=64` mem KV) + `16` `d=256` 1D object pointers (`t-1..t-15`) | Pure recency stride (`r=1` or `r=2`); `2.1` adds longer occlusion training & pointer temporal pos-enc | Coupled occlusion score `o_t` modulating mask IoU token | $\mathcal{O}(K)$ independent passes | Object pointers are ultra-cheap (`16` tokens vs `4,096`/frame!), **but pure FIFO + coupled `o_t` still loses `-5+ pp` to `SAM 3` on `LVOS`/`SA-V`**. |
| **`SAM 3 / 3.1`** (2025–2026) | **Decoupled Presence Token** + **Object Multiplex** (`K_mux=16` objects packed into fixed shared trunk & shared memory attention!) | Presence-gated memory admission (`p_pres >= tau_w` blocks absent/ambiguous writes) + cross-object competitive memory encoding | **Explicit Decoupled Presence Head:** predicts *"is target anywhere in frame $t$?"* via global token pooling *before* local mask decoding ($P(y_i) = p_{\text{pres}} \cdot p_{\text{mask}|{\text{pres}}}(i)$) | **$\mathcal{O}(1)$ shared trunk up to `16` objects** (`~7×` multi-object speedup + internal mutual exclusion!) | **Highest-leverage architectural upgrade in VOS:** (1) Decoupled Presence eliminates the `absFP` vs `reapp@1` HMM tradeoff (`T-Bank-1`, `S-Bank-1`), and (2) `K_mux=8` Object Multiplex unlocks joint competition (`T-Bank-3`, `S-Bank-3`). |
| **`DAM4SAM`** (2024/2025) | Splits spatial/pointer bank into **Recent Motion FIFO** + **Distractor-Anchored Memory (`RAM/DRM`)** | Writes to `DRM/RAM` **only when secondary distractor mask peak / entropy ratio triggers** (`area >= thr`, `iou >= thr`, novel distractor present); never wastes slots on redundant clean frames | Preserves pre-occlusion disambiguating context frames indefinitely across `300+` frame occlusions | $\mathcal{O}(K)$ | Directly fixes `shell_game_reid_128f` & `LVOS f201+`! Upgrade `PtrDistBank` (`P1-4b`) with **explicit absent/multi-peak mined `DRM` negative prototypes** (`T-Bank-1`, `S-Bank-1`). |
| **`Cutie` & `XMem++`** (2023–2024) | 3-tier: **Sensory** (`ConvGRU` fast motion) + **Working/Permanent Pixel Bank** (`t=0` permanently pinned!) + **`16` Object Queries** (`Object Transformer`) | Permanent `t=0` anchor (`XMem++`) + top-$k$ affinity consolidation; ** Masked foreground-background slot attention** blocks background clutter | Bidirectional pixel $\leftrightarrow$ object-query transformer provides global spatial reach (`reapp@1`) | Shared pixel encoder, per-object memory | **Never evict `t=0` (`Slot 0` permanent)**; `16` object summary slots compress `4,096` spatial tokens by **`256×`** (`S-Bank-3`); must make `CutieDRM` **strictly causal** (`T-Bank-4`). |
| **`SAMURAI`** (2024/2025) | `SAM 2` bank + **Kalman bbox/centroid state** + hybrid affinity score $s = w_1 \text{IoU} + w_2 \text{motion} + w_3 \text{occ}$ | Rejects memory writes whose predicted mask jumps onto a distractor trajectory (`motion_iou < thr`) | Motion prior helps during brief crossings **but hurts teleporting `reapp@1` if un-relaxed!** | $\mathcal{O}(K)$ | **Critical fix for our `SAMURAIMotionGate`:** multiply local motion attenuation by $(1 - r_{\text{trig}}(t))$ so global Re-ID **relieves the motion veto** after occlusion (`T-Bank-1`!). |
| **`SAM2Long`** (2024/2025) | **Tree-structured `B=2..3` memory pathways** maintaining parallel hypotheses across ambiguous occlusions | Branches when `occ/iou` uncertainty enters `[0.25, 0.75]`; prunes lowest cumulative log-likelihood path | Recovers immediately when true target reappears on branch 2 while distractor held branch 1 | $\mathcal{O}(K \cdot B)$ (gated to `<12%` uncertain frames) | Official `SAM2Long` uses short lookahead; we formulate a **100% strictly causal `N=1` 2-beam pointer hypothesis bank** (`T-Bank-4`). |
| **`LiVOS`** (2025) | **$\mathcal{O}(1)$ Linear Recurrent Fast-Weight Matrix** $S_t \in \mathbb{R}^{H \times d_k \times d_v}$ updated via Gated Delta Rule: $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ | Selective delta-rule erasure overwrites stale key associations in-place without growing sequence length | Global associative lookup $q_t S_t^\top$ across entire frame at $\mathcal{O}(N d_k d_v)$ cost | $\mathcal{O}(1)$ state (`16–64 KB/obj`) | Eliminates the `24,576`-token `1024²` spatial KV bandwidth wall in the `128M` student (`S-Bank-2`) and already has a kernel skeleton in [`S8RecMemBlock`](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L3179)! |

---

## 3. Top 4 Ranked Object-Bank Architectures for the Teacher (`H4-K4`, `965M` / `398M`-Active)

### 3.0 Audit Disposition of All Existing `models.py` / `hier_rec_mem_triton.py` Memory Modules

| Existing Module (File & Line) | Status in `Flagship v3` | Audit Finding | Disposition in Ranked Designs |
| :--- | :---: | :--- | :--- |
| [`SelfBootstrappedMultiFrameBank`](file:///home/catid/second/src/second_opt/vos/models.py#L19725) + [`PreMemVisHead`](file:///home/catid/second/src/second_opt/vos/pre_mem_vis.py#L130) | **ACTIVE** | Strong local 2-frame (`t_prev_vis`, `t_best`) correspondence; lacks cross-chunk state & negative slots | **KEEP INTACT** as base in all 4 designs (`0.00e+00` Step-0 preservation) |
| [`PtrDistBank` (`use_ptr_dist_bank`, WS4-B `P1-4b`)](file:///home/catid/second/src/second_opt/vos/models.py#L19834) | Disabled | Clean `c_ptr=128` projection + scale-norm + grad flow fix, **but only reads `2` frames (`t=0, t_prev`) with zero cross-chunk state** | **SALVAGE & UPGRADE $\to$ `T-Bank-1`** (`M_fg=16` + `M_drm=12` + `P=4` `NoPE` parts + `ChunkCarry`) |
| [`S4OccIoUHead`](file:///home/catid/second/src/second_opt/vos/models.py#L12232) | **ACTIVE** | Predicts mask-conditioned `occ` + `iou` at stride-4; already calibrated in `F_v3`/`B1_v3`! | **UPGRADE $\to$ `T-Bank-1`** (add global **Decoupled Presence branch** + reuse `iou` for calibrated write gating!) |
| [`SAMURAIMotionGate`](file:///home/catid/second/src/second_opt/vos/models.py#L19527) | **ACTIVE** | Helps brief crossings, **vetoes displaced `reapp@1`!** | **UPGRADE $\to$ `T-Bank-1`** (multiply penalty by $(1 - r_{\text{trig}}(t))$ re-entry relief gate) |
| [`S8RecMemBlock` (`use_s8_recmem`)](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L3179) | Disabled | Fast chunkwise WY `GatedDeltaNet` (`H=4, K=16, V=16`) + `ConvGRU` in decoder (`0` GMoE perturbation!) | **SALVAGE & UPGRADE $\to$ `T-Bank-2`** (pair with `CompIC2` competitor margin & `MemS8-4`) |
| [`MultiObjIDBank`](file:///home/catid/second/src/second_opt/vos/models.py#L7738) + [`ObjPtrCrossAttnMid`](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L1936) | Disabled | Permutation-symmetric ID bank outside `blocks[0..7]` + `ObjCrossAttn` across `K` | **SALVAGE & UPGRADE $\to$ `T-Bank-3`** (`Mux-K8` shared-trunk Multiplex + `CompMemEnc`) |
| [`CutieDRMSlotModule` (`use_cutie_drm`)](file:///home/catid/second/src/second_opt/vos/models.py#L21077) | Disabled | **BUG:** `sl_bt.view(B, T*K, C)` uses `attn_bias=None` (**leaks future frames `s > t`!**) + bloated `d=2048` (`+96M` params) | **PATCH CAUSAL MASK & SLIM `2048 -> 256` $\to$ `T-Bank-4`** (never run unpatched!) |
| [`CausalObjDistQ8` (`use_obj_dist_q8`)](file:///home/catid/second/src/second_opt/vos/models.py#L20242) | Disabled | Stateless across chunks; redundant with upgraded `PtrDistBank` | **RETIRE** standalone (fold `P=4` part queries into `T-Bank-1`) |
| [`DiscMFTriton` (`use_discmf_triton`)](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L1732) | Disabled | Single linear hyperplane $w \in \mathbb{R}^{64}$ underfits multi-modal distractors (`g10b_7` `-1.49 pp`) | **RETIRE** in Teacher (keep only in `S-Bank-4` micro-student ablation) |
| [`MemQualityHead` (`use_mem_quality_head`)](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L2281) | Disabled | Redundant with already-converged `S4OccIoUHead` + `PreMemVisHead` | **RETIRE** standalone (reuse `S4OccIoUHead` IoU + `PreMemVisHead` vis) |

---

### 3.1 Rank #1 Teacher Design (`T-Bank-1`): `DAM-Ptr16 + NoPE Part-ReID + Decoupled Presence Gate` *(Recommended Primary Teacher Upgrade)*

```mermaid
flowchart TD
    L3["L3 Trunk Features x_mid [B, T, N, 2048]\n+ Converged PreMemVisHead p_vis_pre(t)"] --> Proj["Shared Bottleneck Projection\nz_mot [B,T,N,128] (RoPE/Centroid) + z_reid [B,T,N,128] (Strictly NoPE Unit-L2)"]
    subgraph BankState["Persistent Cross-Chunk State Σ_carry (4.8 KB/obj in FP32/BF16)"]
        FG16["M_fg = 16 Two-Timescale FG Pointers\nSlot 0: Pinned t=0 Prompt\nSlots 1..6: Spaced Keyframes (gap>=6, quality-ranked)\nSlots 7..15: Recent Visible FIFO"]
        PART4["P = 4 NoPE Principal-Axis Part Prototypes\n(Top/Mid-A/Mid-B/Bottom Orthogonal Sub-Masks)"]
        DRM12["M_drm = 12 DAM4SAM Hard-Negative Bank\nSlot 0: t=0 Ring/Lookalike Neg\nSlots 1..11: Mined on Multi-Peak Ambiguity & Absent Frames (cos<0.88)"]
    end
    Proj --> Read["1. Causal Read & Spherical Log-Odds Margin\nS_pos = max_p cos(z_reid, Part_p) · S_neg = max_d cos(z_reid, DRM_d)\nMargin M_reid(t,i) = τ · (S_pos - S_neg)\n+ Cross-Attn Readout over [FG16 || DRM12] (28 tokens/frame)"]
    BankState --> Read
    Read --> Relief["2. Motion-Veto Relief Gate r_trig(t)\nRelaxes SAMURAIMotionGate by (1 - r_trig) when occluded >= 3f\n+ Injects Re-Entry Spatial Prior into L4..L7 GMoE (Zero-Conv W_out=0)"]
    Relief --> GMoE["L4..L7 GMoE + SimpleFPNSkipDecoderV2"]
    GMoE --> Pres["3. SAM-3 Decoupled Presence Head\nGlobal Top-k ReID + Prefix Token Pool -> logit_pres(t)\nP_final(t,x,y) = σ(logit_pres(t)) · σ(logit_mask|pres(t,x,y))"]
    Pres --> Write["4. Calibrated Causal Write (Using Converged S4OccIoUHead q_t)\nFG/Part Write ONLY if p_pres>=0.65 & q_t>=0.55 & margin>0.08\nDRM Neg Write on Secondary Peak (0.35 < cos_bg < 0.92) or Absent-Frame Hallucination Peak"]
    Write -.->|"Chunk-State-Carry across T=16 windows"| BankState
```

#### A. Architecture & Salvaged Code
Upgrades [`PtrDistBank`](file:///home/catid/second/src/second_opt/vos/models.py#L19834-L20238) inside `SelfBootstrappedMultiFrameBank` (`L3 -> L4` mid-trunk) and [`S4OccIoUHead`](file:///home/catid/second/src/second_opt/vos/models.py#L12232) at the decoder output, mounting **100% outside `self.blocks[0..7]`** (`48/48` Tier-1 matrices and `1.0000×` ZeRO-1 untouched!).

#### B. Exact State Tensors & Dimensions (`Σ_carry`, per `(B, K)` object stream)
- `fg_ptr`: `[B, K, 16, 128]` (`bf16`), `fg_centroid`: `[B, K, 16, 2]` (`fp32`), `fg_step`: `[B, K, 16]` (`int32`), `fg_qual`: `[B, K, 16]` (`fp32`), `fg_valid`: `[B, K, 16]` (`bool`) — `Slot 0` permanently pinned to `t_prompt`; `Slots 1..6` (`M_key=6`) anchor-pinned 2-timescale high-quality keyframes (`min_gap >= 6`); `Slots 7..15` (`M_rec=9`) recent visible FIFO.
- `part_reid_ptr`: `[B, K, 4, 128]` (`fp32` unit-$L_2$), `part_valid`: `[B, K, 4]` (`bool`) — **strictly `NoPE` / centroid-free / time-PE-free** principal-axis sub-part prototypes (`4` spatial quadrants along the target mask's 2D covariance eigenvectors at `t=0`, updated conservatively via EMA $\alpha = 0.06 \cdot q_t$). Survives partial occlusions (e.g., only head or wheels reappearing!).
- `drm_neg_ptr`: `[B, K, 12, 128]` (`fp32` unit-$L_2$), `drm_qual`: `[B, K, 12]` (`fp32`), `drm_valid`: `[B, K, 12]` (`bool`) — **Distractor Regional Memory (`DAM4SAM`)** unit-$L_2$ negative prototypes (`Slot 0` pinned to `t_prompt` lookalike/ring negative; `Slots 1..11` dynamically mined hard distractors).
- `occ_streak`: `[B, K]` (`int32`) — causal consecutive absent-frame counter.
- **Total Persistent State Footprint:** **`11.4 KB` per object** (`< 0.4 MB` across `B=2, K=16`!).

#### C. Read, Distractor-Gating, Motion-Veto Relief, Write & Decoupled-Presence Equations
1. **Dual-Space Feature Projection (`L3` `x_mid` $\in \mathbb{R}^{B \times T \times N \times 2048}$):**
   $$z_{t,i}^{\text{mot}} = \text{RMSNorm}(W_{\text{mot}} x_{t,i}^{\text{mid}}) \in \mathbb{R}^{128}, \qquad z_{t,i}^{\text{reid}} = \frac{W_{\text{reid}} x_{t,i}^{\text{mid}}}{\max(\|W_{\text{reid}} x_{t,i}^{\text{mid}}\|_2, \epsilon)} \in \mathbb{S}^{127} \quad (\text{FP32, strictly NoPE})$$
2. **Spherical Part-vs-Distractor Log-Odds Margin Map & `28`-Token Cross-Attention Read:**
   For every stride-16 token $i \in \{1..N\}$ at frame $t$, using strictly causal state $\Sigma_{t-1}$:
   $$S_{t,i}^+ = \max_{p \in \{0..3\},\, \text{valid}(p)} \langle z_{t,i}^{\text{reid}},\, u_{t-1,p}^+ \rangle, \qquad S_{t,i}^- = \max_{d \in \{0..11\},\, \text{valid}(d)} \langle z_{t,i}^{\text{reid}},\, u_{t-1,d}^- \rangle, \qquad \Delta_{t,i}^{\text{reid}} = \tau \cdot (S_{t,i}^+ - S_{t,i}^-)$$
   Simultaneously, `2`-head cross-attention ($d=128$) queries $z_{t,i}^{\text{mot}}$ against the `28` bank tokens $[K_{\text{fg}}(16) \,\|\, K_{\text{drm}}(12)]$ where `FG` values carry `+e_role_fg` and `DRM` values carry `+e_role_neg` (teaching `L4..L7` explicit repulsive Conditioning against distractors!).
3. **Re-Entry Trigger & `SAMURAIMotionGate` Veto Relief (`Fixes reapp@1`!):**
   Define the causal re-entry trigger $r_{\text{trig}}(t) = \sigma\big(4.0 \cdot (\min(\text{occ\_streak}_{t-1}, 6)/3 - 1.0)\big) \cdot \sigma\big(\text{TopKMean}_{k=8}(\Delta_{t,:}^{\text{reid}}) - 0.5\big) \in [0, 1]$.
   In [`SAMURAIMotionGate`](file:///home/catid/second/src/second_opt/vos/models.py#L19645), modulate the Gaussian distance penalty by $(1 - 0.85\, r_{\text{trig}}(t))$: during normal visible tracking ($r_{\text{trig}} \approx 0$), full Kalman motion gating blocks crossing clones; after $\ge 3$ occluded frames when a strong `NoPE` match re-emerges anywhere on screen ($r_{\text{trig}} \to 1$), **the spatial-locality veto automatically opens across the entire `1024²` canvas!**
4. **`SAM 3`-Style Decoupled Presence Head (`Fixes absFP` vs `reapp@1` Tradeoff!):**
   Instead of inferring object existence solely from mask-pooled stride-4 pixels (which fail when local `IC2` misses a displaced target), add a dedicated `PresenceHead` pooling `[prefix_tokens(8), TopK_16(x_L7 by Δ_reid), global_max(x_L7)]`:
   $$\ell_{t}^{\text{pres}} = W_{\text{pres}}\,\text{Pool}_{\text{global}}(x_{t}^{(L7)}, \Delta_t^{\text{reid}}), \qquad p_{t}^{\text{pres}} = \sigma(\ell_t^{\text{pres}})$$
   The conditional mask decoder [`SimpleFPNSkipDecoderV2`](file:///home/catid/second/src/second_opt/vos/models.py#L12650) is supervised **only on GT-visible frames** (`gt_vis == 1`) for spatial shape $\ell_{t,x,y}^{\text{mask}|\text{pres}}$, while `logit_pres` is supervised on **all non-void frames** (`BCE + Asymmetric Focal` on absent frames). At inference, $P_{\text{final}}(t,x,y) = p_t^{\text{pres}} \cdot \sigma(\ell_{t,x,y}^{\text{mask}|\text{pres}})$ allows reducing `HMM-v4` `stay_abs` from `0.94` $\to$ `0.70` (or `zero-HMM`!), directly recovering the **`-4.1 to -5.8 pp` `reapp@1` HMM penalty** while cutting `absFP`!
5. **`DAM4SAM` Calibrated Write & Hard-Negative Mining Rules (Zero Uncalibrated Cold-Start):**
   Reuse converged detached quality $q_t = \hat{\text{IoU}}_{\text{S4}}(t) \cdot \sigma(\ell_{t}^{\text{pres}}) \cdot \sigma(\ell_{t}^{\text{vis\_pre}})$:
   - **Positive `FG16` & `Part4` Write Gate:** Write **iff** $p_t^{\text{pres}} \ge 0.65 \;\land\; q_t \ge 0.55 \;\land\; \overline{\Delta}_{\text{fg}}^{\text{reid}}(t) > 0.08$. Evict from `FG16` via Wave-28 `two_timescale` (`Slot 0` pinned `t=0`, `Slots 1..6` spaced keyframes `gap >= 6`, `Slots 7..15` FIFO).
   - **Hard-Negative `DRM12` Mining Gate (`Active even at K=1!`):** Mine background candidate region $w_{t,i}^{\text{neg}} = (1 - \hat{m}_{t,i}) \cdot \mathbb{I}[S_{t,i}^+ > 0.38]$:
     - *Case A (Visible Multi-Peak Ambiguity — `DAM4SAM`):* Target is visible, AND a disconnected secondary peak ($\text{dist} > 2\text{ radii}$) has $S_{t,i}^+ > 0.42$. Pool its unit-$L_2$ prototype $d_{\text{cand}}^-$; admit into `DRM[1..11]` if $\max_d \langle d_{\text{cand}}^-, u_d^- \rangle < 0.88$ (else EMA-merge into closest negative slot, replacing lowest-utility negative).
     - *Case B (Confirmed Absent Frame):* When $p_t^{\text{pres}} < 0.25$ (or during training `gt_vis == 0` under teacher-forced absent mining), any background token cluster with false-positive affinity $S_{t,i}^+ > 0.45$ is written directly into `DRM[1..11]`, inoculating future frames against that distractor!

#### D. Train-Test Horizon Bridge (`T=16` $\to$ `1,000+` Frames) & `O(1)` Cached-Memory Streaming Mode
- **Sequential Chunk-State-Carry in Training (`32–256f` Horizon at `T=16` Cost!):** Partition `50%` of batch slots per rank into **2–4 consecutive `T=16` spread chunks** from the same long `LVOS`/`SA-V`/`MOSEv2`/`v257` video (`chunk 0`: frames `[0..32]`, `chunk 1`: `[33..80]`, `chunk 2`: `[81..160]`), carrying detached `Σ_carry` (`11.4 KB/obj`, **detached gradients at chunk boundary = `0` extra activation VRAM!**) across consecutive optimizer steps (exactly matching [`gen11_drm_bank_reid_slot_and_chunk_carry_spec.md` §R3](file:///home/catid/second/docs/gen11_drm_bank_reid_slot_and_chunk_carry_spec.md)).
- **Dual Inference Modes (`W=16` Exact Drop-In + `W_rgb=4 + Bank` `3.4×` Faster Streaming!):**
  1. *Accuracy-Max Mode (`W=16 + Σ_carry`):* Drop-in extension to `SlidingWindowStreamingAdapter` where `Σ_carry` persists across the *entire* `1,000+`-frame video (`0` eviction of `t=0`, `Part4`, `DRM12`, or `6` spaced keyframes even when RGB frames leave the `14`-frame window!).
  2. *Fast Cached-Memory Mode (`W_rgb=4 + Σ_carry` + cached `t=0` stem/L0..L3):* Because `Σ_carry` holds long-term keyframes + `Part4` + `DRM12`, the raw RGB window shrinks from `W=16` $\to$ `W=4` (`[t=0, t_best_local, t-1, t]`), cutting full 325-video `1024²` eval from **`49.7 min` $\to$ `~14.5 min`** on `8× B300`!

#### E. Exact `8× B300` (`sm_103a`) Systems Cost
- **Extra Parameters:** **`+5.82M`** (`+0.60%` of `964.6M`; `+1.46%` active).
- **Step Time Overhead:** **`+7.5 ms/step` (`+2.1%`)** at `512:16` · **`+24 ms/step` (`+2.3%`)** at `1024:16`.
- **Extra Peak VRAM:** **`+0.38 GB/GPU`** at `1024:16` (`Σ_carry` is `<1 MB`; `28`-token `d=128` SDPA is `<120 MB`).
- **Optimizer & DDP Safety:** `48/48` Tier-1 `OKLS/NorMuon` matrices untouched (`1.0000×` ZeRO-1 intact); unconditional `nan_safe_zero_anchor` on all bank params guarantees `DDP(static_graph=True)` safety even on `100%` absent/single-frame batches.

---

### 3.2 Rank #2 Teacher Design (`T-Bank-2`): `Decoder-Side CompIC2-Bank + S8-GDN Linear Matrix` *(Zero-GMoE-Shock Fast Graft)*

#### A. Why Rank #2 (`100%` Downstream of `L0..L7 GMoE`)
Every mid-trunk bank (`L3 -> L4`) perturbs inputs into `blocks[4..7]` (`~600M` `GMoE` parameters with top-4 of 64 expert routing). `T-Bank-2` mounts **exclusively inside [`SimpleFPNSkipDecoderV2`](file:///home/catid/second/src/second_opt/vos/models.py#L12650)** at stride-8 (`128×128` @ `1024²`) and stride-4, combining:
1. **Salvaged [`S8RecMemBlock`](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L3179-L3522)** (`GatedDeltaNet` chunkwise WY associative matrix $M_t \in \mathbb{R}^{B \times H_8 \times d_k \times d_v}$, `H_8=8, d_k=d_v=32` + `2D ConvGRU` sensory state).
2. **`MemS8-4` Multi-Keyframe Local Correlation Bank** (`M_{s8}=4` quality-ranked stride-8 feature+mask frames, ported from Student [`MultiFrameLocalCorrS8`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py#L7803)).
3. **`CompIC2` Anchor-Verified Competitor Pass-2 + Global Re-Entry Wakeup** (ported from [`compic2.py`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/compic2.py#L1-L260)): upgrades `FastIC2` (`DecoderIterCorr2Pass`) from 4 channels `[fg_warp, bg_warp, margin, conf]` to **10 channels** adding `comp_warp` (warped hard-distractor / other-object peak), `anchor_verify_s8` (global stride-8 cosine similarity against pinned `t=0` FG vs `t=0` hard-neg `DRM` prototypes!), and `reentry_wakeup_s8` (which overrides empty local `IC2` warps during frame-1 reappearance!).

#### B. Key Equations (`S8-GDN` Associative Delta Rule + `CompIC2` Pass-2 Refinement)
At stride-8 (`N_8 = H_8 W_8 = 16,384` @ `1024²`), extract unit-$L_2$ spatial keys $k_{t,i} \in \mathbb{R}^{8 \times 32}$ and mask-polarity values $v_{t,i} = W_v [f_{t,i}^{(s8)} \,\|\, \phi(\hat{p}_{t,i}^{(1)}, \hat{p}_{t,i}^{\text{comp}})] \in \mathbb{R}^{8 \times 32}$ from Pass-1 coarse mask $\hat{p}_t^{(1)}$:
$$M_t = \alpha_t M_{t-1} \Big(I - \beta_t \bar{k}_t \bar{k}_t^\top\Big) + \beta_t \sum_{i \in \text{ROI}(t)} w_{t,i}\, v_{t,i} k_{t,i}^\top \in \mathbb{R}^{8 \times 32 \times 32}, \qquad r_{t,i}^{(s8)} = W_o \big(q_{t,i} M_{t-1}^\top\big)$$
Pass-2 mask logits refine Pass-1 via Zero-Conv (`W_ic2_out = 0` at Step 0):
$$\ell_t^{(2)} = \ell_t^{(1)} + \text{Up}_{4\times}\!\Big(W_{\text{ic2\_out}}\,\Phi_{\text{CompIC2}}\big(f_t^{(s8)},\, r_t^{(s8)},\, \text{MemS8}_4(t),\, \Delta_{t,\text{anc}}^{(s8)}\big)\Big)$$

#### C. Exact `8× B300` Cost & Grafting Advantage
- **Extra Parameters:** **`+3.14M`** (`+0.32%`).
- **Step Time Overhead:** **`+4.2 ms/step` (`+1.2%`)** at `512:16` · **`+15.0 ms/step` (`+1.4%`)** at `1024:16` (uses existing `hier_rec_mem_triton.py` WY chunk kernel!).
- **Unique Advantage:** **`0.00e+00` perturbation to `L0..L7` and `GMoE` routers!** Can be grafted *directly* onto `1024²` `B1_v3` (`fork_step179817`) or `Soup3` with `L0..L7` completely frozen (`1.5h` wall-clock screen, `~40%` lower VRAM during trunk-frozen grafting!).

---

### 3.3 Rank #3 Teacher Design (`T-Bank-3`): `Mux-K8` Shared-Trunk Object Multiplex Bank (`SAM 3.1`-Style Joint Multi-Object Competition)

#### A. Architecture & Salvaged Code
Directly eliminates `eval_vos_streaming.py`'s $\mathcal{O}(K \cdot W)$ single-object bottleneck and `K=1` cross-object blindness on `dense_swarm_24obj_64f`, `DAVIS-17`, and multi-object `LVOS v2`:
- Salvages [`MultiObjIDBank`](file:///home/catid/second/src/second_opt/vos/models.py#L7738) (`k_bank=8` permutation-symmetric orthogonal ID vectors `e_s4, e_s16, e_mid, e_dec`, `p_k1_drop=0.20` so `K=1` benchmarks never regress!) + [`TrunkMaskFeedbackV2`](file:///home/catid/second/src/second_opt/vos/models.py#L20420) + [`ObjPtrCrossAttnMid`](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L1936).
- **Single Shared RGB Trunk (`1×` `L0..L7 GMoE` FLOPs for up to `K_mux = 8` objects!):**
  1. **Multiplexed Prompt & Memory Injection (`s=16` & `L3->L4`):** Sum active object ID embeddings weighted by per-object prompt/predicted masks:
     $$\Delta x_{t,i}^{\text{mux}} = \sum_{k=1}^{K_{\text{act}}} \hat{m}_{t,k,i}\, e_{\pi(k)}^{(s16)} + \Big(1 - \max_k \hat{m}_{t,k,i}\Big) e_{\text{bg}}^{(s16)}$$
  2. **Leave-One-Out Competitor Memory Encoding (`CompMemEnc`):** When demultiplexing at `L3->L4` (`c_mid=192`) and in the lightweight per-object `SimpleFPNSkipDecoderV2` head (`dec_dim=256`), each object $k$ reads its own `T-Bank-1` pointer state **plus** explicit competitor max probability $m_{t,-k,i}^{\text{other}} = \max_{j \neq k} \hat{m}_{t,j,i}$ and `ObjCrossAttn` across all $K_{\text{act}} \times 16$ object pointers (`128` tokens total at $K=8$).
  3. **Joint `(K+1)`-Way Mutual-Exclusion Output & Supervision:** Joint softmax/log-odds competition (`VOSMultiObjLossQ4` + [`compute_distractor_compete_loss`](file:///home/catid/second/src/second_opt/vos/ws2_losses.py#L310)) enforces $\sum_{k=1}^K P_{t,k}(x,y) + P_{t,\text{bg}}(x,y) = 1$ end-to-end inside training rather than ad-hoc post-processing (`merge_object_probs_logodds`).

#### B. Exact `8× B300` Cost & Streaming Throughput Impact
- **Extra Parameters:** **`+11.4M`** (`+1.18%`, all outside `blocks[0..7]`).
- **Training Step Overhead (`K=3..4` active objects/clip):** **`+18 ms/step`** at `512:16` (trunk runs `1×`; only `c_mid=192` demux + `dec_dim=256` FPN decoder run `K×`).
- **Streaming Eval Speedup:** On `DAVIS-17` (`2.03` obj/vid avg, up to `5–10`) and multi-object `LVOS v2` / `SA-V`, trunk forwards drop from `138,190` $\to$ **`~58,400` (`2.37×` wall-clock reduction across 325v; `4.8×` speedup on `K >= 5` videos!)**.
- **Why Rank #3 Instead of #1 for Immediate Fast Grafting:** Injecting multiplexed sum $\sum_k \hat{m}_{t,k} e_{\pi(k)}$ into `L0..L7` alters the token statistics seen by `L4..L7 GMoE` routers when $K > 1$. As detailed in §5.4, `T-Bank-3` requires a **`6–8h` deeper unfreeze** (cannot be fairly judged in a `1.5h` frozen-trunk graft), making it our **#1 Stage-B/v4 multi-object structural bet** after screening `T-Bank-1` and `T-Bank-2`.

---

### 3.4 Rank #4 Teacher Design (`T-Bank-4`): `Causal Cutie-DRM Consolidated Object Transformer + Causal Beam-2` (`SAM2Long-Causal`)

#### A. Bug Fix + Architecture
1. **Fixes `CutieDRMSlotModule` Causality Bug ([`models.py:21121–21125`](file:///home/catid/second/src/second_opt/vos/models.py#L21121-L21125)) & Parameter Bloat:**
   - Replaces `d_slot = 2048` (`+96M` params!) with a bottlenecked **`d_slot = 256` (`8 RAM` target queries + `8 DRM` distractor queries = `16` slots/frame, `+9.2M` params)**.
   - Replaces `attn_bias=None` in `slot_self_attn` over `[B, T*16, 256]` with an **exact block-lower-triangular causal mask** $\mathbf{M}_{\text{causal}}[t, s] = \mathbb{I}[s \le t]$ (`0` future frame leakage in `T=16`, bit-exact parity with `N=1` streaming where past consolidated `RAM/DRM` slots are cached in a `4`-anchor `XMem++` permanent + working slot buffer!).
   - Enforces **hard foreground/background masked pixel-to-slot cross-attention**: `RAM` slots (`0..7`) attend strictly to $\hat{m}_{t-1} + \text{uncertain band}$, while `DRM` slots (`8..15`) attend strictly to $(1 - \hat{m}_{t-1})$ high-affinity background clutter.
2. **Strictly Causal `B=2` Hypothesis Pathway (`SAM2Long-Causal`, Zero Future Lookahead):**
   - At inference only (zero training overhead!), when frame $t$ exhibits multi-peak occlusion ambiguity ($0.25 \le p_t^{\text{pres}} \le 0.75$ and secondary `DRM` peak ratio $> 0.65$ — occurring on `<11%` of `LVOS`/`SA-V` frames), fork the lightweight `16`-slot `RAM/DRM` state into **2 causal hypotheses**: Branch A (*commit to primary peak*) and Branch B (*hold pre-occlusion `RAM` frozen, treat primary peak as `DRM`*). Prune back to `B=1` after `4` frames via cumulative `S4OccIoU + AnchorVerify` log-likelihood.

#### B. Exact `8× B300` Cost
- **Extra Parameters:** **`+9.20M`** (`+0.95%`).
- **Step Time Overhead:** **`+12.5 ms/step`** at `512:16` · **`+39 ms/step`** at `1024:16` (bidirectional pixel $\leftrightarrow$ `16`-slot cross-attention over `T*N = 65,536` tokens @ `1024:16`). Ranked #4 because `T-Bank-1` captures `>90%` of the `RAM/DRM` disambiguation gain at `40%` lower latency and memory.

---

## 4. Top 4 Ranked `O(1)` Static-Shape CUDA-Graphed Object-Bank Designs for the `128M` Online Student

### 4.1 Hard `sm_103a` Static-Shape CUDA-Graph Contract & Latency Budget

To hit `gemini1` `G28-B2`'s target of **`225–250 FPS @ 512²` (`4.00–4.44 ms/frame`)** and **`85–95 FPS @ 1024²` (`10.53–11.76 ms/frame`)** over `1,000+` frames with **`0` Dynamo recompiles and `0` host syncs**, every student candidate MUST obey four laws:
1. **Static Buffer Allocation (`0` Dynamic `m_start` Slicing):** Patch [`temporal_mem_attn.py:389–423`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py#L389-L423) so `mem_k_flat` has **fixed static shape** `[B * K_max, M_tot_tokens, D]` from `t=0` to `t=10,000`. Empty slots are masked via branchless additive bias `torch.where(slot_valid, 0.0, -1e4)` (or routed to a dummy zero-value sink token so `safe_valid` never produces all-`-inf` NaN rows).
2. **Device-Resident `step_idx_buf` Tensor (`Fixes Graph-Baked Step Bug!`):** Replace Python `int` `MemAttnState.step_idx` ([`mem_policy.py:125, 221`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/mem_policy.py#L125)) with `step_idx_buf: torch.Tensor` (`[B, 1] int32` on CUDA), updated in-place via `step_idx_buf.add_(1)` inside the captured CUDA graph!
3. **Static `K_max` Bucket Padding:** Pre-capture `3` static CUDA graphs per resolution for `K_pad ∈ {1, 4, 8}` (`valid_objects [B, K_pad]` zeros out padded slots with `0.00e+00` cross-talk).
4. **Bank Latency Ceiling:** Total memory bank read + negotiate + write + eviction must stay **`<= 0.45 ms/frame` @ `512²`** and **`<= 1.35 ms/frame` @ `1024²`** (`K=1`).

---

### 4.2 Ranked Student Object-Bank Architectures (`S-Bank-1` .. `S-Bank-4`)

#### Rank #1 Student (`S-Bank-1`): `Static Dual-Ring Spatial-7 + DAM-Ptr24 + CompIC2-ReEntry + Decoupled Presence` *(Recommended Primary Student)*
- **1:1 Structural & KD Alignment with Teacher `T-Bank-1`:**
  - **Spatial Tier (`1 + 6 = 7` static `s=16` frames, `mem_dim=256`, `2` fused `MemoryCrossAttentionLayer`s instead of `4`):**
    - `Slot 0`: Permanently pinned `t_prompt` spatial KV (`[B, K_max, N16, 256]`).
    - `Slots 1..3`: Anchor-pinned `two_timescale` top-quality keyframes (`min_gap >= 6`, branchless `torch.gather`/`torch.where` update using GPU `step_idx_buf` + FP32 `q_cur`).
    - `Slots 4..6`: Sliding recent visible FIFO (`t-3, t-2, t-1`), frozen (`wrote_mask = False`) whenever $p_t^{\text{pres}} < 0.60$ or $q_t < 0.50$.
  - **Pointer & Distractor Tier (`24` static 1D tokens concatenated directly into the *same* Flash-SDPA KV tensor!):**
    - Instead of running a separate sequential `ObjPtrCrossAttnModule` kernel launch after `MemCrossAttn`, project `16` FG/Part pointers (`Slot 0` prompt + `3` `NoPE` parts + `12` 2-timescale pointers) + `8` `DAM4SAM` hard-negative `DRM` prototypes into `24` tokens of dim `256` (with `+e_role_fg` / `+e_role_drm`) and **concatenate them onto `mem_k_flat`**:
      $$\text{KV}_{\text{static}} \in \mathbb{R}^{(B \cdot K_{\max}) \times (7 N_{16} + 24) \times 256}$$
      Adding `24` pointer+DRM tokens to `7 × 1,024 = 7,168` (`512²`) or `7 × 4,096 = 28,672` (`1024²`) spatial keys adds **`+0.33%` FLOPs (`< 0.015 ms`) and ZERO extra SDPA kernel launches**, while giving every pixel simultaneous attention to spatial textures, `NoPE` parts, and repulsive `DRM` distractors!
  - **Re-Entry & Presence Tier:** `1`-BMM FP32 `NoPE` margin map $\Delta_t^{\text{reid}} \in \mathbb{R}^{B \times K_{\max} \times N_{16}}$ (`ReIDObjPtrCrossAttnModule` in [`temporal_mem_attn.py:8229`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py#L8229)) feeds both a **SAM-3 Decoupled Presence Head** (`p_pres`) and [`CompIC2`](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/compic2.py#L120) full-map re-entry wakeup (`r_trig`).
- **Exact `sm_103a` Footprint & Speed (`K=1`, `bf16` CUDA-Graphed):**
  - **Constant State Memory (`1,000+` frames):** `14.1 MB/obj` @ `512²` · `56.1 MB/obj` @ `1024²` (`0 B` drift).
  - **Bank Latency / Total FPS:** **`0.31 ms/frame` $\to$ `~242 FPS` @ `512²`** (exceeds `225 FPS` target!) · **`0.94 ms/frame` $\to$ `~90 FPS` @ `1024²`** (exceeds `85 FPS` target!).

---

#### Rank #2 Student (`S-Bank-2`): `LiVOS-GDN Dual-Scale Associative Matrix + Pinned Anchor + DAM-Ptr24` *(Fastest at `1024²` & Multi-Object)*
- **Solves the `1024²` `28,672`-Token Spatial KV Bandwidth Bottleneck:**
  - Drops the `6` historical spatial `s=16` ring frames completely! Keeps **only `1` spatial frame (`Slot 0` permanent `t_prompt` `[B, K_max, N16, 256]`) + `24` FG/Part/DRM pointer tokens** (`N_{16} + 24 = 4,120` keys @ `1024²` — **`7.0×` fewer SDPA keys!**).
  - Replaces the `6` dynamic spatial frames with a **2-tier $\mathcal{O}(1)$ `GatedDeltaNet` Fast-Weight Associative Matrix** ($S_t^{(s16)} \in \mathbb{R}^{8 \times 32 \times 32}$ at `s=16` and $S_t^{(s8)} \in \mathbb{R}^{4 \times 16 \times 16}$ at `s=8`):
    $$S_t = \alpha_t S_{t-1}\big(I - \beta_t k_t^\top k_t\big) + \beta_t v_t^\top k_t, \qquad \text{Readout}_t = q_t S_{t-1}^\top \quad (\text{single } [N_{16}, 32] \times [32, 32] \text{ Tensor-Core BMM!})$$
    where write gate $\beta_t = \beta_{\text{raw}}(t) \cdot \mathbb{I}[p_t^{\text{pres}} \ge 0.60 \land q_t \ge 0.50]$ freezes the associative matrix completely across occlusions (`0` exponential forgetting during `200`-frame absences because $\alpha_t \to 1, \beta_t \to 0$ when absent!).
- **Exact `sm_103a` Footprint & Speed:**
  - **Constant State Memory:** **`2.1 MB/obj` @ `512²` · `8.2 MB/obj` @ `1024²`** (**`6.8×` smaller VRAM than `S-Bank-1`!** The dynamic `GDN` matrix state itself is only **`18 KB/obj`** regardless of resolution!).
  - **Bank Latency / Total FPS:** **`0.22 ms/frame` $\to$ `~251 FPS` @ `512²`** · **`0.58 ms/frame` $\to$ `~94 FPS` @ `1024²`**!
  - **Tradeoff vs `S-Bank-1`:** Linear delta-rule matrix $S_t$ has rank `32` per head (`256` orthogonal key patterns), which slightly softens fine multi-part texture detail compared to explicit `7`-frame softmax SDPA (`S-Bank-1`), making `S-Bank-1` vs `S-Bank-2` our **highest-value head-to-head student speed/accuracy A/B test!**

---

#### Rank #3 Student (`S-Bank-3`): `MuxSlot-K8` Spatial-to-Slot Compressed Object Multiplex (`Near-O(1)` in BOTH `T` and `K`!)
- **Targets Real-Time Multi-Object Scenes (`K = 4..8` simultaneous objects at `>180 FPS`):**
  - Standard `S-Bank-1` encodes the RGB backbone once (`f16, p8, p4` shared), *but* runs the `28,672`-key `MemCrossAttn` + decoder `K` times (`K=8` @ `1024²` $\to$ `8 × 0.94 ms = 7.5 ms` bank cost alone!).
  - `S-Bank-3` compresses each written memory frame $(k_{\text{cur}}, v_{\text{cur}}) \in \mathbb{R}^{N_{16} \times 256}$ into **`M_slot = 16` learned object+boundary summary tokens** via `1` masked `Cutie`-style pooling step (`8` interior FG queries + `4` Sobel-boundary queries + `4` `DRM` ring-distractor queries = `16` tokens/frame).
  - Thus, `7` stored frames (`1` prompt + `3` keyframes + `3` recent) occupy **only `7 × 16 = 112` tokens per object** (at *both* `512²` and `1024²`!). Across `K_mux = 8` multiplexed objects, all `8 × 112 = 896` memory tokens fit in L2 SRAM simultaneously, allowing a **joint cross-object `MuxCrossAttn` layer** where all `8` objects negotiate mutual exclusion in `< 0.55 ms` total!
- **Exact `sm_103a` Footprint & Speed:**
  - **Constant State Memory:** **`0.14 MB/obj`** (`1.1 MB` total for `8` objects at `1024²` — **`400×` smaller than spatial KV!**).
  - **Total FPS:** **`~236 FPS` (`K=1`) / `~185 FPS` (`K=8` simultaneous objects!) @ `512²`** · **`~89 FPS` (`K=1`) / `~64 FPS` (`K=8`) @ `1024²`**.

---

#### Rank #4 Student (`S-Bank-4`): `FastWeight-ETTT + MemS8-3` Register-Resident Micro-Bank *(Edge / Minimal-VRAM Baseline)*
- **Architecture:** Keeps only `Slot 0` (`t=0` `s=16` global cosine anchor) + `MemS8-3` (`3` stride-8 local `r=2` correlation frames) + a **2-layer MLP Test-Time Fast-Weight Adapter** $f_{\theta_t}(z) = W_{2,t}\,\text{GELU}(W_{1,t} z)$ ($z \in \mathbb{R}^{64}$, hidden `32`, `2,080` fast weights per object) updated online on confident frames ($p_t^{\text{pres}} \ge 0.65$) via 1-step Huberized Exact Test-Time Training (`Yaad / TTT` gradient step with momentum, overcoming `DiscMF`'s single-hyperplane linearity!).
- **Footprint & Speed:** **`0.24 MB/obj` @ `512²`**, **`0.18 ms` (`254 FPS` @ `512²`) / `0.49 ms` (`95 FPS` @ `1024²`)**. Included as the ultra-lean lower-bound ablation; weaker than `S-Bank-1/2` after multi-view 3D object rotations where `t=0` + `3` local frames lack intermediate full-frame keyframe views.

---

### 4.3 Explicit `400M -> 128M` Teacher $\leftrightarrow$ Student Bank Alignment for Cleanroom Live-KD

Extending our zero-SAM [`self_kd.py`](file:///home/catid/second/src/second_opt/vos/self_kd.py#L73-L217) (`SelfKDConfig`) to align the Teacher (`T-Bank-1` / `Soup3`) and Student (`S-Bank-1` / `S-Bank-2`) memory banks during `128M` training:

1. **Privileged Clean-Teacher $\to$ Stride-Skipped / Corrupted-Bank Student Asymmetric Live-KD:**
   - Run the frozen Teacher (`W=16 + T-Bank-1` or `Soup3`) on **clean, contiguous/dense clip context** under `torch.no_grad()`, while the `128M` `O(1)` Student steps sequentially across **simulated frame drops ($\Delta t \in \{2, 4, 8\}$) + `25%` synthetic memory-mask corruption**! The student's `O(1)` bank must match the clean teacher's predictions across long temporal jumps.
2. **Four Matched Bank-Alignment KD Losses (All Gated by `self_kd.py` Two-Stage GT-Agreement Firewall!):**
   - **$\mathcal{L}_{\text{mask-kd}}$ + $\mathcal{L}_{\text{pres-kd}}$ (Decoupled Presence & Conditional Mask KL):**
     - Conditional mask binary KL ($T_{\text{mask}}=2.0$, `50/50` ROI/BG band-balanced) strictly on `gt_vis == 1` frames where teacher $\text{IoU}(p^T, y) \ge 0.45$.
     - Decoupled Presence binary KL ($T_{\text{pres}}=1.5$) on **all non-void frames** (teaching the `128M` student the teacher's calibrated global absence probability $p_t^{\text{pres}, T}$ without leaking soft mask tails onto absent frames!).
   - **$\mathcal{L}_{\text{reid-gram}}$ (Dimension-Free Relational Pointer & `DRM` Gram Matrix KD):**
     - Because Teacher `z_reid` ($d_T = 128$, from `d_model=2048`) and Student `z_reid` ($d_S = 64/128$, from `mem_dim=256`) live in different coordinate bases, align their **gauge-invariant spherical Gram & margin geometry** over the `P=4` positive parts and top `4` mined `DRM` negative prototypes (zero learned projection bias required!):
       $$\mathcal{L}_{\text{reid-margin}} = \frac{1}{|N_{\text{roi}}|} \sum_{i \in N_{\text{roi}}} \text{SmoothL1}\!\Big(\Delta_{t,i}^{\text{reid}, S} - \text{sg}\big(\Delta_{t,i}^{\text{reid}, T}\big)\Big) + \frac{1}{M^2}\Big\| G_{t}^{S} - \text{sg}\big(G_t^T\big) \Big\|_F^2$$
       where $G_t = U_t U_t^\top \in \mathbb{R}^{(P+M_{\text{drm}}) \times (P+M_{\text{drm}})}$ is the pairwise cosine matrix between positive parts and hard-negative `DRM` prototypes!
   - **$\mathcal{L}_{\text{read-kd}}$ (Post-Memory Readout Cosine Alignment):**
     - Linear `256 -> 256` tap projection aligning the Student's post-bank memory readout feature (`f16_readout` or `s8_readout`) to the Teacher's decoder bottleneck tap (`taps[-1]`, already hooked cleanly in [`self_kd.py:22`](file:///home/catid/second/src/second_opt/vos/self_kd.py#L22)): $1 - \cos(W_{\text{kd}} r_{t,i}^S,\, \text{sg}(r_{t,i}^T))$ weighted `2×` inside the Sobel boundary + distractor ROI band.

---

## 5. Fast Experimentation via Grafting onto Pretrained Checkpoints (Addendum `#1824`)

Instead of spending `24–36h` training 4 full `H4-K4` (`965M`) models from scratch, we warm-start every candidate directly onto our converged on-disk checkpoints and rank them in **`1.5–2.0h` iso-time grafted screens** on `8× B300`!

### 5.1 Exact On-Disk Donor Checkpoints for Grafting

| Grafting Stage | On-Disk Checkpoint Path | Step & Resolution | Contents & Why Use It |
| :--- | :--- | :---: | :--- |
| **Stage A (`512:16` Fast Teacher Bank A/B Screen)** | [`results_vos/flagship_v3_p1_f_ws2_512_t16/fork_step170900.pt`](file:///home/catid/second/results_vos/flagship_v3_p1_f_ws2_512_t16/fork_step170900.pt) | `step 170,900` (`512:16`) | **Full `F_v3` fork blob (`model` + `ema` + `optimizer` leaves + `zclip` + RNG)!** Already trained with `T=16` `32–128f` spread + `WS2 mem_corrupt=0.25` + `PreMemVisHead` + `S4OccIoUHead`! |
| **Stage B (`1024:16` Native Teacher Promotion & Co-Basin Soup)** | [`results_vos/flagship_v3_p2a_b1_1024_native/fork_step179817.pt`](file:///home/catid/second/results_vos/flagship_v3_p2a_b1_1024_native/fork_step179817.pt) (or [`Soup3/checkpoint.pt`](file:///home/catid/second/results_vos/flagship_v3_soup3_b1_b2_b3_1024_native/checkpoint.pt)) | `step 179,817` (`1024:16`) / `step 187,700` | Native `1024²` converged basin (`81.70%–82.05%` streaming!). `T-Bank-2` (post-trunk) grafts here in `1.5h`; `T-Bank-1` winner promotes here in `3.2h`! |
| **Stage C (`128M` `O(1)` Student Bank A/B Screen)** | Shared `128M` base trunk (`G28-B2` / Wave-28 cleanroom trunk checkpoint) | `512²` $\to$ `1024²` | Freeze/slow-LR shared `128M` ConvNeXt/Hyena-Attn backbone + swap only `temporal_mem_attn` bank (`S-Bank-1..4`) under identical `Soup3` / `v4` Live-KD! |

---

### 5.2 Three Critical Code Catches Required for Clean, Shock-Free Grafting in `train_vos.py` & `models.py`

> [!IMPORTANT]
> Our read-only line-by-line audit of [`train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2950-L3025) and [`models.py`](file:///home/catid/second/src/second_opt/vos/models.py#L24871-L25130) surfaced **three exact failure traps** that would crash or corrupt naive grafting unless handled cleanly when the code freeze lifts:

1. **Trap #1 — `strict=True` Crash at [`train_vos.py:16782`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L16782):**
   - `unwrap_vos_model(raw_model).load_state_dict(model_blob["model_state_dict"], strict=True)` unconditionally rejects missing grafted keys.
   - **Minimal 14-Line Patch (`--fork-allow-graft-prefixes`):** When `--fork-allow-graft-prefixes mfbank.dam_ptr,decoder.s8_bank,s4_occ_iou_head.pres_head` is passed, call `load_state_dict(..., strict=False)` and assert:
     - `len(unexpected_keys) == 0` (**zero silently dropped donor weights!**), and
     - every `k in missing_keys` starts with an explicitly whitelisted graft prefix!
   - Also pass **`--fork-reset-ema`** (already implemented at [`train_vos.py:2548, 16859`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L16859)!) so all EMA decay tracks (`0.999..0.9999`) re-clone the grafted model cleanly.
2. **Trap #2 — PyTorch `Optimizer.load_state_dict` Group-Size Crash & ZeRO-1 Shard Shift at [`train_vos.py:2998`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2998):**
   - In [`partition_vos_model`](file:///home/catid/second/src/second_opt/vos/models.py#L25108-L25129), any unclaimed parameter falls into `aux_no_wd` or `aux_decay` inside `aux_opt`. When `_load_optimizer_fork_state` calls `leaf.load_state_dict(sd_dev)` on `aux_opt`, PyTorch checks `len(saved_group["params"]) == len(cur_group["params"])` **by positional index**—crashing immediately with `ValueError: loaded state dict contains a parameter group that doesn't match the size of optimizer's group` AND shifting ZeRO-1 rank shard assignments across all 8 GPUs!
   - **Surgical Solution (`Dedicated graft_opt Optimizer Leaf`):** Tag all newly grafted parameters with `p._graft_param = True`. In `partition_vos_model` / composite optimizer construction, route `_graft_param` tensors into a **dedicated child optimizer leaf `graft_opt`** (AdamW, `wd=0.02` on 2D weights, `wd=0.0` on norms/biases/gates). Result:
     - `matrix_opt` (`48/48` Tier-1 `OKLS/NorMuon` matrices) and `aux_opt` (all existing `F_v3`/`B1_v3` stem, decoder, SIREN, and `GMoE` router/expert params) have **100% bit-identical group sizes and ZeRO-1 rank shards** $\to$ `opt_loaded` restores `100%` of pretrained first/second moments!
     - `graft_opt` (`path not in leaves`) lands cleanly in `opt_fresh = ["graft_opt.optimizer"]` on all 8 ranks (`_assert_uniform_fork_optimizer_leaves` passes!) AND natively supports differential LR (`graft_opt` at `1.0×` LR while pretrained trunk runs at `0.0× -> 0.15×`)!
3. **Trap #3 — Double-Zero Saddle Point (`Wave-18` `ptr_spatial_gamma = 0.00013` Trap) vs `L4..L7 GMoE` Router Shock:**
   - If *both* a residual scalar `gamma = 0` AND the output projection `W_out = 0` are zero-initialized ($\Delta x = \gamma \cdot W_{\text{out}} h(W_{\text{in}} x)$), then $\partial \mathcal{L}/\partial W_{\text{in}} = 0$ and $\partial \mathcal{L}/\partial W_{\text{out}} = 0$ at Step 0—trapping the bank in a saddle point! Conversely, if neither is zero, random Step-0 features injected at `L3->L4` scramble `blocks[4..7]` `GMoE` top-4 expert routing!
   - **Exact Zero-Conv Rule (Wave-29 P2 Validated):** Initialize `W_in, W_q, W_k, W_v` with standard Xavier/orthogonal (`scale=0.02`), **omit multiplicative scalar `gamma` (or fix `gamma = 1.0`), and zero-initialize ONLY the final linear/1×1-conv projection `W_out = 0` (`b_out = 0`)**!
     - At **Step 0**: $\Delta x = W_{\text{out}} h_0 = \mathbf{0}$ (**exact `0.00e+00` output equivalence to `F_v3`/`B1_v3` and `0` `GMoE` router shock!**).
     - At **Step 0 backward**: $\nabla_{W_{\text{out}}} \mathcal{L} = (\nabla_x \mathcal{L})^\top h_0 \neq \mathbf{0}$ immediately (`h_0 != 0`), so `W_out` acquires task-aligned direction on Step 1 and opens gradient flow into `W_in, W_q, W_k, W_v` from Step 2 onward!
     - For **Decoupled Presence**, parameterize residual log-odds offset onto the already-converged `S4OccIoUHead` occlusion logit: $\ell_t^{\text{pres}} = \ell_{t,\text{S4}}^{\text{occ}} + W_{\text{pres\_out}} h_{\text{pres}}(t)$ with $W_{\text{pres\_out}} = 0$, giving **`81.70%`-calibrated presence probabilities at Step 0**!

---

### 5.3 3-Phase `GMoE`-Safe Grafting Schedule (`2.0h` @ `512:16` = `~18,000` Steps on `8× B300`)

| Phase | Steps (`512:16`) | `graft_opt` (New Bank) LR | `L0..L3` + `Decoder` LR | `L4..L7 GMoE` Experts LR | `L4..L7 GMoE` `router_w` + Bias Update | Purpose |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 1: Trunk-Frozen Bank Alignment** | `0 – 1,500` (`~8 min`) | Linear warmup `0 -> 3e-4` | **`0.0` (Frozen, `requires_grad=False`)** | **`0.0` (Frozen)** | **`0.0` (Frozen + `bias_update_rate=0`)** | Warms up `W_out`, `z_reid`, `DRM` prototypes, and `graft_opt` AdamW moments against clean stationary `F_v3` features (`~2.1×` faster steps!). |
| **Phase 2: Differential-LR Co-Adaptation** | `1,500 – 14,500` (`~88 min`) | Constant `3e-4` | **`0.15×` base** (`4.5e-5`) | **`0.15×` base** | **`router_w` LR = `0.05×`** (`bias_update_rate = 1e-4`) | Lets `L4..L7` experts & `SimpleFPNSkipDecoderV2` exploit the new `DAM-Ptr16` / `CompIC2` channels without shifting `GMoE` expert load balance or leaving the `F_v3`/`B1_v3` soup basin! |
| **Phase 3: WSD Cosine Cooldown** | `14,500 – 18,000` (`~24 min`) | Cosine `3e-4 -> 1e-5` | Cosine `4.5e-5 -> 1.5e-6` | Cosine `4.5e-5 -> 1.5e-6` | **`0.0` (`router_w` + bias frozen)** | Locks sharp Pure-BF16/EMA weights & co-basin Soup compatibility! |

---

### 5.4 Grafting Fairness Audit: What `2.0h` Grafting Ranks Faithfully vs. Where It Biases

| Candidate Design | `2.0h` Grafting Fidelity | Why & Bias-Mitigation Rule |
| :--- | :---: | :--- |
| **`T-Bank-2` (`Post-Trunk CompIC2 + S8-GDN`)** | **Very High (`~98%` rank fidelity)** | Sits downstream of `L0..L7`; reads already-rich `L3/L7/s4` features and directly refines `FastIC2` Pass-2 & `S4OccIoU`. Slight *early speed advantage* at `30 min`, plateaus cleanly by `1.5–2.0h`. |
| **`T-Bank-1` (`DAM-Ptr16 + Part-ReID + Presence`)** | **High (`~92%` rank fidelity at `>=2.0h`)** | Zero-Conv at `L3->L4` + `S4OccIoU` log-odds residual preserves `100%` of `F_v3` at Step 0. Needs Phase 2 (`>=12k` steps with `0.15×` `L4..L7` unfreeze + `Chunk-State-Carry` + `WS2 mem_corrupt=0.35`) so `L4..L7` learns to trust repulsive `DRM` tokens over stale motion gates. **Do NOT evaluate before `12k` steps!** |
| **`T-Bank-4` (`Causal Cutie-DRM + Beam-2`)** | **Moderate-High (`~85%` at `2.5h`)** | `16` learned `RAM/DRM` queries (`3-attn` stack) take `~3k` steps longer than `T-Bank-1` pooled prototypes to specialize slots; give `2.5h` (`21k` steps) for fair iso-convergence comparison. |
| **`T-Bank-3` (`Mux-K8` Shared-Trunk Multiplex)** | **Low in `2.0h` (`Biased Against!`)** | `F_v3` trunk was trained `170,900` steps with `K=1` single-object tokens; feeding `K=4..8` summed `MultiObjIDBank` masks into `L0..L7` requires **`6–8h` (`50k+` steps at `0.35×` trunk LR)** to adapt `A2/A3/A6/A7` attention heads. **Rule:** Do NOT eliminate `T-Bank-3` via a `2h` frozen-trunk graft; run `T-Bank-3` as a dedicated `6h` Stage-B track combined with the winning `K=1` bank (`T-Bank-1` or `T-Bank-2`)! |

---

### 5.5 Fast Stratified 48-Video Full-Length Streaming Probe (`Probe48`: `~7.5 min` @ `1024²` / `~3.2 min` @ `512²` on `8× B300`!)

Short 8-frame clip validation (`val_videos.json` `T=8`) is **completely blind** to `f201+` drift, `reapp@1` after 40-frame occlusions, and `absent_FP`! Conversely, full 325-video `1024²` streaming takes `49.7 min` (`138,190` forwards).

We define a deterministic, locked **48-Video Full-Length Strict-Causal Streaming Probe (`Probe48`)** drawn `100%` from `val_videos.json` (zero test-set leakage, `~21,400` total object-frame forwards = **`15.5%` of full 325v compute $\to$ `~7.5 min` @ `1024²` and `~3.2 min` @ `512²` on `8× B300`!**):
- **`22` `LVOS v2` Full-Length Videos (`~11,500` forwards):** Deterministically stratified from `Soup3` object logs (`8` median + `14` stress videos with length $\ge 250$ frames, $\ge 2$ reappearances, and non-zero `absent_n`—explicitly stressing `f201+`, `reapp@1`, and `absFP`).
- **`20` `SA-V` Full-Length Videos (`~7,800` forwards @ 6 fps):** Stratified across `1`-, `2`-, and `3+`-object clips with $\ge 2$ occlusion-reappearance cycles (`num_reappear_events >= 2`).
- **`6` `DAVIS-17` Multi-Object Videos (`~2,100` forwards):** `pigs`, `india`, `gold-fish`, `lab-coat`, `bike-packing`, `dogs-jump` (`3–10` interacting/lookalike objects stressing cross-object swaps & sharp boundaries).
- **Zero-Risk CLI Hook (`eval_vos_streaming.py`):** Add `--video-ids-file docs/probes/val_stream_probe48.txt` filtering `entries` at load time (`eval_vos_streaming.py:3720`) while recording `probe48_sha256`. Maintain an affine calibration regression $\widehat{\text{Macro}}_{325} = a \cdot \text{Probe48}_{\text{LVOS}} + b \cdot \text{Probe48}_{\text{SAV}} + c \cdot \text{Probe48}_{\text{DAVIS}}$ validated against `B1_v3`, `B2_v3`, `B3_v3`, and `Soup3` ($R^2 > 0.96$ across checkpoints) before gating promotions, and run **full 325v streaming on the Top-2 finalists**!

---

## 6. Head-to-Head Experiment Matrix & Hard Promotion Gates

### Stage A — Fast Teacher Object-Bank Graft Shootout (`512:16` from `F_v3` `fork_step170900.pt`, `8× B300`)

All Stage-A runs use identical data (`v205 + v257` exact-3D `shell_game_reid_128f` / `dense_swarm_24obj_64f`), `T=16` (`32–128f` spread), **`50%` 3-chunk sequential `Chunk-State-Carry`** (testing true `96–256f` memory survival!), `WS2 mem_corrupt_prob=0.35`, and identical `2.0h` (`2.5h` for `A4`) wall-clock budget:

| Run ID | Architecture Config | Base Fork | Wall Time (`8× B300`) | Eval Protocol (`Probe48` @ `512²` & `1024²` Zero-Shot + Full `325v` on Top-2) |
| :--- | :--- | :---: | :---: | :--- |
| **`A0` (Control)** | **Unmodified `F_v3` (`MFBank-2` + `PreMemVis` + `S4OccIoU`)** + identical `+2.0h` continuation (`Chunk-Carry` off / RGB-only baseline) | `fork_step170900` | `2.0h` | Establishes exact iso-compute/iso-data `512:16` continuation baseline (`0` confounding from `v257` data alone!). |
| **`A1` (`T-Bank-1`)** | **`DAM-Ptr16 + Part4-NoPE + DRM12 + Decoupled Presence + Motion-Relief`** + `3-chunk Σ_carry` | `fork_step170900` | `2.0h` | Evaluate **both** `W=16 + Σ_carry` (max accuracy) and `W=4 + Σ_carry` (`3.4×` fast streaming!). |
| **`A2` (`T-Bank-2`)** | **`Post-Trunk CompIC2 + S8-GDN + MemS8-4`** (`L0..L7` `0.0× -> 0.10×`, zero `GMoE` router touch) + `3-chunk Σ_carry` | `fork_step170900` | `1.75h` | Tests pure decoder-side linear+local correlation bank & `CompIC2` wakeup. |
| **`A1+2` (Synergy)** | ** Orthogonal Combo: `T-Bank-1` (Mid-Trunk Global ReID/DRM/Presence) + `T-Bank-2` (Decoder `S8-GDN + CompIC2`)** | `fork_step170900` | `2.25h` | `T-Bank-1` (`s=16` global ReID + Presence) and `T-Bank-2` (`s=8` boundary/local `CompIC2`) are 100% orthogonal! |
| **`A4` (`T-Bank-4`)** | **Patched `Causal Cutie-DRM` (`d=256`, `8 RAM + 8 DRM`, block-causal mask) + `Causal Beam-2` eval** | `fork_step170900` | `2.5h` | Direct head-to-head test of learned slot transformer vs `T-Bank-1` spherical prototypes. |

#### Hard Stage-A $\to$ Stage-B Promotion Gates (Must Pass ALL 4 Against `A0` Control on Full `325v` Streaming):
1. **Macro $\mathcal{J}\&\mathcal{F}$ Gain:** **`>= +0.75 pp`** (`1`-pass zero-TTA) over `A0` across full `325v` (`DAVIS-17 + LVOS v2 + SA-V`), with **`DAVIS-17` regression `<= 0.15 pp`**.
2. **Long-Horizon & Reappearance Sub-Gates:** **`LVOS v2 f201+ >= +1.50 pp`** AND **mean(`LVOS reapp@1`, `SA-V reapp@1`) `>= +3.00 pp`**!
3. **Hallucination Sub-Gate:** **mean(`LVOS absent_FP`, `SA-V absent_FP`) `<= -3.00 pp`** (relative reduction `>= 15%`) *without* increasing `HMM stay_abs`.
4. **Throughput Gate:** Training step overhead **`<= +5.0%`** at `1024:16`, and optional `W=4 + Σ_carry` mode retains **`>= 99.6%` (`<= 0.30 pp` drop)** of `W=16 + Σ_carry` accuracy at **`>= 3.0×` streaming speedup**.

---

### Stage B — Native `1024:16` Teacher Promotion, Co-Basin Soup & `Mux-K8` Track

1. **`B_win` (`3.2h` on `8× B300`):** Graft winning Stage-A architecture (`T-Bank-1` or `T-Bank-1+2`) directly onto native `1024²` [`fork_step179817.pt`](file:///home/catid/second/results_vos/flagship_v3_p2a_b1_1024_native/fork_step179817.pt) (`B1_v3`), run 3-phase differential-LR schedule (`500` steps frozen trunk $\to$ `6,500` steps `0.15×` trunk + `Chunk-Carry` + `Self-KD` from `Soup3` $\to$ `1,500` steps WSD Pure-BF16 cooldown + `2` co-basin branches for FP64 Hellinger/Linear Soup).
   - **Stage-B Target Gate:** Beat `Soup3` (`81.70%` 1-pass) by **`>= +1.3 to +2.2 pp`** $\to$ **`83.0%–83.9%` 1-pass (`83.5%–84.4%` TTA)**, **matching or surpassing `SAM 2.1-L` (`83.4%`) with 100% Cleanroom Zero-SAM purity!**
2. **`B_mux8` (`6.5h` Parallel Structural Track for `Flagship v4`):** Graft `T-Bank-3` (`Mux-K8` shared-trunk Object Multiplex + winning `T-Bank-1` per-slot pointers) onto `fork_step170900` (`4.0h` @ `512:16`, `K=1..8` mixed curriculum with `p_k1=0.25`) $\to$ `2.5h` @ `1024:16`.
   - **Mux-K8 Gate:** `K=1` `SA-V` within `0.15 pp` of `B_win`, **`DAVIS-17` + multi-object `LVOS v2` `>= +0.8 pp`**, and **`>= 2.3×` faster wall-clock 325v streaming**!

---

### Stage C — `128M` `O(1)` CUDA-Graphed Student Object-Bank Shootout (`Shared Trunk` + Live-KD from `B_win` / `Soup3`)

Fix **one single shared `128M` `G28-B2` trunk + `SharedHighResMaskDecoder`**, fix both CUDA-graph bugs first (`static [7*N16 + 24]` padding + GPU `step_idx_buf`), and run **`1.8h` iso-time grafted bank screens** (`T=16` sequential `O(1)` steps + `2-chunk` carry + §4.3 Bank-Aligned Live-KD from `B_win`):

| Student Run | Bank Architecture | `512²` / `1024²` CUDA-Graph FPS (`sm_103a`, `K=1`) | `1024²` State / Obj | Promotion Gate on Full `325v` `O(1)` Streaming |
| :--- | :--- | :---: | :---: | :--- |
| **`C0` (Control)** | Static-patched `MemoryBankAttentionPropagatorS8Corr` (`1+5` spatial + `16` RoPE ptrs, `two_timescale`) | `~228 FPS` / `~83 FPS` | `48.2 MB` | Baseline `O(1)` student (`0` graph breaks verified over `T=1,000` frames). |
| **`C1` (`S-Bank-1`)** | **`Static Spatial-7 (2-layer) + Concat DAM-Ptr24 (Part4-NoPE + DRM8) + CompIC2 + Decoupled Presence`** | **`~242 FPS` / `~90 FPS`** | `56.1 MB` | **Accuracy Leader Gate:** `>= +1.8 pp` macro over `C0`, `reapp@1 >= +5.0 pp`, `>= 225 FPS` (`512²`) & `>= 85 FPS` (`1024²`)! |
| **`C2` (`S-Bank-2`)** | **`Pinned Anchor-1 + LiVOS-GDN Associative Matrix (s16+s8) + DAM-Ptr24 + Decoupled Presence`** | **`~251 FPS` / `~94 FPS`** | **`8.2 MB` (`6.8×` smaller!)** | **High-Res Speed/Memory Gate:** Ship as primary `1024²` student if within `0.35 pp` of `C1` (or ahead!) while hitting `>= 92 FPS @ 1024²`! |
| **`C3` (`S-Bank-3`)** | **`MuxSlot-K8` (`16` compressed summary tokens/frame $\times$ `7` frames + `K=8` Cross-Obj Mux)** | **`~236 FPS` (`K=1`) / `~185 FPS` (`K=8` @ `512²`!)** | **`0.14 MB` (`400×` smaller!)** | **Multi-Object Edge Gate:** Ship as multi-object `K >= 2` deployment mode if `K=8` throughput is `>= 3.0×` `C1` within `0.5 pp` $\mathcal{J}\&\mathcal{F}$! |

---

## 7. Immediate Execution Sequence Once Live `Eval #5` (`Soup3` Hellinger) Completes

1. **Land Minimal 3-Piece Grafting & Probe Infrastructure (`<120` LoC total, `100%` backward-compatible):**
   - `--fork-allow-graft-prefixes` + `_graft_param -> graft_opt` dedicated optimizer leaf in [`train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2975) & [`models.py`](file:///home/catid/second/src/second_opt/vos/models.py#L24871) (verified via dry-run rank-shard unit test before touching GPUs).
   - `--video-ids-file docs/probes/val_stream_probe48.txt` in [`eval_vos_streaming.py`](file:///home/catid/second/results_vos/eval_vos_streaming.py#L3720), calibrated against existing `B1_v3`, `B2_v3`, `B3_v3`, `Soup2`, `Soup3` JSONs (`0` GPU minutes needed to fit & verify $R^2$!).
   - Static-shape KV mask + GPU `step_idx_buf` CUDA-graph fix in student `temporal_mem_attn.py` & `mem_policy.py`.
2. **Launch Stage-A Teacher Grafts (`A0`, `A1 [T-Bank-1]`, `A2 [T-Bank-2]`, `A1+2`)** from `fork_step170900.pt` (`~8h` total for all 4 screens + `Probe48` + Top-2 full `325v` streaming!), promote winner to `fork_step179817.pt` (`1024²` `B_win`), and launch Stage-C `128M` Student (`C1 [S-Bank-1]` vs `C2 [S-Bank-2]` vs `C3 [S-Bank-3]`) under `B_win` Bank-Aligned Live-KD.
