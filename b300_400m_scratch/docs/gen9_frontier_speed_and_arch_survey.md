# Gen 9 Frontier Blackwell (`sm_103`) Speedups & From-Scratch sVOS Architecture Survey

**Author:** `video-arch-scout` (`#795` Item 3)  
**Date:** 2026-11-29  
**Scope:** Strictly CPU-only, read-only survey (`docs/`-only; zero GPU use, zero edits to `src/`, `scripts/`, `tests/`, or `results_vos/` while `gen8b_full` trains on GPUs `0–7`) combining:
1. Full read-only audit of all 3 sibling repositories in `/home/catid/second/.cache/video_model_repo/{gb300_speedup_lab,gb300_frontier_archs,hyena_attn_128m}` (through commits `1716a62` / `359ed94` / `5e643ae` / `bbd1c35`),
2. Live CPU probe of our installed `walnut` Blackwell `.venv` (`PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`, `NCCL 2.30.7`), and
3. Targeted 2025–2026 literature survey across Blackwell (`sm_100`/`sm_103`/`tcgen05`) training kernels and **100% from-scratch-compatible** sVOS/dense-tracking architectures.

**Hard Compliance Invariants:** **100% from-scratch** (strictly NO SAM 2.1 weights/teachers, NO DINOv2/v3, NO SigLIP/VLMs, NO Ego4D/EPIC-KITCHENS/AVA/HACS/PVSG per `external/autolabel_video/AGENTS.md`; original `nn.GroupNorm` locked — ZERO `RMSNorm2D`, ZERO `QuACK` CuTeDSL, ZERO cloning `TrunkCUDAGraph` on 8-GPU DDP).

---

## 0. Executive Summary (Top 6 Actionable Gen 9 Discoveries)

| # | Track | Discovery / Proposal | Evidence & Hardware Status on `walnut` | Est. Impact (Gen 9 `8× B300`, `600.0 s`) | Priority |
| :-: | :--- | :--- | :--- | :--- | :---: |
| **1** | **Systems (Untapped `sm_103`)** | **`Triton 3.9 Gluon` (`triton.experimental.gluon.language.nvidia.blackwell`) IS ALREADY INSTALLED!** Exposes native **`tcgen05_mma`, `tcgen05_mma_scaled`, `allocate_tensor_memory` (256 KB TMEM), `tma`, `mbarrier`, `clc` (Cluster Launch Control), `cluster` (2-CTA), `fma2`** — **ZERO external deps / ZERO CuTeDSL 8-min JIT hang!** | Verified live in `.venv` (`NO` `flash_attn`/`cutlass`/`tilelang`/`fla` installed!). Unlocks **FlashQLA-style TMEM-resident `GDN2` chunk/scan** AND **fused `tcgen05_mma_scaled` `NVFP4+ReLU²` epilogue** deleting `3.5 GB/step` `h_pre` HBM traffic! | **`-3.5 to -7.5 ms/step`** @ `512²` (`-8 to -14 ms` @ `640²`/`T=16`), zero math loss | **P1 (Gen 9A/9B Kernels)** |
| **2** | **Systems (`640²` Catch!)** | **`640²` `cuDNN 9.26` FP8 SDPA Whitelist Catch + Exact Shape Audit vs `#793`:** Exact `640²` shapes are `L_q=12,808, L_kv=4,408` (`M_q=51,232 % 32 == 0`, `M_kv=17,632 % 32 == 0` — correcting `#793`'s `B·T·(N+8)=51,456` typo!). Without adding `(12808, 4408)` to `STATIC_FP8_SDPA_*` in `attention_3d.py`, Stage-4 `640²` silently falls back to BF16 SDPA! | Verified directly against `attention_3d.py:2747` & `nvfp4_mlp.py:557` (`R_pad=_pad_up(51232,64)=51264` safe!). | Prevents **`+5 to +8 ms/step`** silent `640²` slowdown! | **P0 (2-Line Guard!)** |
| **3** | **Systems (`NCCL 2.30.7` & `scaled_mm_v2`)** | **`NCCL 2.30.7` Hardware `NVLS=1` + `aten._scaled_mm_v2.out` Pre-Allocated Scratch:** In-network NVSwitch reduction (`NVLS=1`) frees GPU SMs during `25×` DDP AllReduce (strictly beating software FP8/PowerSGD comm hooks inside single-node NVLink5 `1.8 TB/s`!), while `aten._scaled_mm_v2.out` eliminates allocator churn alongside `#794`'s `G9-K1` & selective no-ckpt (`~235 GiB` HBM3e free!). | Verified live: `NCCL 2.30.7`, `aten._scaled_mm_v2` & `.out` present; `g8b` uses only `29–34 / 268.6 GiB`! | **`-1.5 to -3.0 ms`** (`NVLS=1` + `.out`) on top of `#794` (`91–94.5 ms` -> **`sub-85 ms`** w/ selective no-ckpt!) | **P0 (30 s Smoke + K1)** |
| **4** | **Arch #1 (vs `#793` Pillar 1)** | **`OnlineDiscriminativeMatcher` (Closed-Form Diagonal Ridge-LDA + 2-Step Hard-Negative Huber Fast-Weight Classifier, `388 B/obj`) Fused Into `CausalObjDistQ8`:** Directly whitens correlated crowd/texture covariance that generative cosine attention queries cannot separate — **proven `+2.31 pp` MOSE** (`53.87 -> 56.19%`) & **#1 From-Scratch DAVIS (`71.14%`) / MOSE (`54.38%`)** at `+0.28%` cost in `hyena_attn_128m` Wave 15! | Read verbatim in [temporal_mem_attn.py:2375-2580](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py#L2375-L2580). 100% from-scratch, frozen `t=0` ETTT anchor `(w0, b0)`, occlusion-frozen `(w_t, b_t)`, `0.00` Step-0 zero-init gate! | **`+0.4–0.6 ms`**, `+0.08M` params -> **`+0.8–1.8 pp`** `SA-V`/`LVOS`/`mosev2`/`dancetrack`! | **P1 (Gen 9A Refinement)** |
| **5** | **Arch #2 (vs `#793` Pillar 2)** | **Flow-Warped `s=8` Mask Prior (`_warp_prev_mask_s8`) + Motion-Safe Strided-KV `(T×8×8)` Window in `S8WindowFusion`:** Fixes `#793` Pillar 2's stationary `(T×4×4)` (`32×32 px`) fast-motion clipping bug (where `15–40 px/fr` objects exit the tube in 1–2 frames!) using already-computed `u_flow_s16` (`+0.25 ms`, `0` new corr cost!) + `2×2`-strided `t!=cur` K/V (`4×` larger `64×64 px` motion radius at equal FLOPs!). | Backed by `AllTracker` (2025), `SAMURAI` (2025), `MoRSe` (2026), and [temporal_mem_attn.py:2325-2372](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py#L2325-L2372). | **`+0.3–0.5 ms`** over `#793` Pillar 2 -> cures fast-motion `SA-V`/`DAVIS`/`sportsmot`/`uavdt`! | **P1 (Gen 9A Refinement)** |
| **6** | **Arch #3 (New `PS4x` Cure!)** | **`RingProto-PS4x` (`s=4` `O(HW)` FG vs `5×5` Local-Ring BG Cosine Prototype Gate):** Gives `PS4x` (`105.8 ms`) `IC2`-grade fine boundary & tiny-object contrast (`aot`, `fred`, `4k_drones`, `DAVIS F`) at **`1/15` the latency of `DeVOS+IC2`** (`+0.6–0.9 ms` vs `+13 ms`!), keeping `100%` orig `GroupNorm` & `0` 4D corr volume! | Inspired by `OASIS` (2025) + [components.py:743-845](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/components.py#L743-L845) (`UncIterCorr2Pass` `5×5` local-ring BG prototype + `4p(1-p)` uncertainty). | **`+0.6–0.9 ms`**, `+0.11M` params -> **`+0.5–1.0 pp` `F`/tiny/`M23`** on `PS4x`! | **P1 (Gen 9A Standalone Arm)** |

---

## Part 1: Untapped Blackwell B300 (`sm_103`) Training Speedups

### 1.1 Live `.venv` Hardware/Software Inventory (Verified CPU-Only)
Before chasing external 2025–2026 papers, we probed our exact production environment (`/home/catid/second/.venv/bin/python`) and sibling repo `gb300_speedup_lab/RESULTS.md` (through `S14` / `Wave 8B` — `85.78 / 128.39 ms` on `1× GB300`, `91.73 ms` solo / `116.41 ms` live 8-GPU `512²` in `#794`):
- **INSTALLED & READY TODAY:** `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 9.26 (92600)`, `Triton 3.9.0` (with **`triton.experimental.gluon.language.nvidia.blackwell`**, `tl.dot_scaled`, `tl.make_tensor_descriptor`), **`NCCL 2.30.7`**, **`torch.ops.aten._scaled_mm_v2` & `.out`**.
- **NOT INSTALLED:** `flash_attn` (FA4 CuTeDSL), `cutlass`/`cute`, `fla`, `tilelang`, `transformer_engine`, `quack` (permanently banned after 8+ min CuTeDSL JIT val hang!), `torchao`.
- **Strategic Implication:** Any Gen 9 kernel written in **native `Triton 3.9` / `triton.experimental.gluon`**, **`cuDNN 9.26`**, **`aten._scaled_mm_v2`**, or **`NCCL 2.30.7`** has **ZERO new dependencies, ZERO build fragility, and ZERO CuTeDSL JIT-hang risk!**

### 1.2 Five Untapped Blackwell `sm_103` Speedup Levers (Beyond `#794`'s `G9-S1..S5` & `G9-K1..K3`)

#### Lever 1 — Native `Triton 3.9 Gluon` (`tcgen05` + `TMEM` + `TMA` + `CLC` + `2-CTA`) — **BIGGEST UNTAPPED KERNEL UNLOCK!**
Live `.venv` inspection confirmed `triton.experimental.gluon.language.nvidia.blackwell` exports **every Blackwell 5th-gen Tensor Core primitive directly in Python**:
`tcgen05_mma`, `tcgen05_mma_scaled`, `tcgen05_copy`, `tcgen05_commit`, `allocate_tensor_memory` (256 KB/SM TMEM), `TensorMemoryLayout`, `TensorMemoryScalesLayout`, `tma`, `mbarrier`, `clc` (Cluster Launch Control dynamic work-stealing), `cluster` (2-CTA cooperative MMA), and `fma2`/`add2`/`mul2` (packed FP32×2 vector ALU).

Whereas standard Triton 3.9 (`tl.dot_scaled`) hit warp-specialization ceilings on `sm_103` (causing `gb300_speedup_lab` to abandon `triton_fp8_fa_sm103.py` in `RESULTS.md:115`), **Gluon** gives direct explicit control over TMA producer warps, `tcgen05` MMA warps, and TMEM-resident accumulators — unlocking **two ultra-high-value custom kernels**:

1. **`Gluon` Warp-Specialized `GDN2` Chunk-Summary + Recurrence Kernel (`FlashQLA`-Inspired):**
   - **Literature benchmark (2025–2026):** Qwen's **`FlashQLA`** (TileLang warp-specialized TMA + Tensor Core chunked GDN, 2025–2026) achieved **`2–3×` forward and up to `4.4×` backward** over standard Triton `flash-linear-attention` (`fla`) by warp-specializing async TMA loads against Tensor Core `K^T K`/`K^T V` + keeping recurrent state `S_t` on-chip across chunks instead of materializing intermediate chunk tensors.
   - **Why it hits our `corrgdn2` directly:** Our `S11` `gdn2_core_wave6` (`RESULTS.md:69`) already eliminated `[B,T,H,N,D]` intermediates in standard Triton (`-1.9 ms @ T=8`, `-4.3 ms @ T=16` per `G` block), **but** still executes `G_t = K_w^T K_w`, `U_t = K_w^T V_w`, `triton_gdn2_state_scan`, and `Q_t @ S_t` as **4 separate kernel boundaries** with HBM round-trips of `[B,T,H,128,128]` `(G, U, S_all)`!
   - **Gluon `sm_103` Design:** One `128×128` BF16 state tile `S_t` fits in just **`32 KB`** of Blackwell's **`256 KB` TMEM** (leaving `224 KB` for double-buffered `G_t, U_t, Q_t @ S_t`!). A warp-specialized Gluon kernel with `tma` producer warps streaming `K_w, V_w, Q` + `tcgen05_mma` consumer warp accumulating `G_t, U_t` directly into TMEM + in-TMEM WY rank-update of `S_t` + fused readout `Q_t @ S_t` deletes all 4 boundaries -> **est. `-2.0 to -4.0 ms @ 512² T=8` (`2×G` / `4×G`), `-5.0 to -9.0 ms @ T=16` / `640²`**!
2. **`Gluon` `tcgen05_mma_scaled` Fused `NVFP4 + ReLU²` Epilogue GEMM (Solving `h_pre` HBM & `Q1`!):**
   - **Literature benchmark (2025–2026):** DeepSeek's **`DeepGEMM`** and **`QuTLASS`/`Quartet`** prove that block-scaled GEMM performance on Blackwell is bottlenecked NOT by `tcgen05.mma.block_scale` compute (`~4–9 PF/s`), but by **unfused BF16 activation round-trips between consecutive GEMMs**!
   - **Exact Bottleneck in Our Live `nvfp4_mlp.py` & `nvfp4_qkv.py`:** Right now `w1(h2)` writes BF16 `h_pre` (`[32800 × 7680]` = `504 MB/block` × `7` blocks = **`3.53 GB/step`**!) to HBM, then a separate Triton kernel re-reads `504 MB` to compute `ReLU²` + `16×16` RHT + `NVFP4` pack for `w2`! Similarly, `Q1` (`nvfp4_qkv.py` on `2048`-wide `QKV/O`) regressed `+3–4 ms / +4.56 GB` on live `g8b_1` because `2048`-wide separate quant/dequant launches & saved tensors cost MORE than `NVFP4` saves over `MXFP8`!
   - **Gluon `sm_103` Design:** Use `tcgen05_mma_scaled` + `clc` dynamic persistent tiling so `w1`'s TMEM epilogue applies **`ReLU²` → `Q64` RHT → `cvt.rn.satfinite.e2m1x2` + `SWIZZLE_32_4_4` directly from TMEM to NVFP4**, eliminating `h_pre` BF16 write+read (**`-2.5 to -4.5 ms/step` @ `512²`**, **`-4.0 to -7.0 ms` @ `640²`**)! Until such an epilogue-fused `QKV` kernel exists, **keep `2048`-wide `QKV/O` in `MXFP8` (`Q1=OFF`)** and reserve `NVFP4` strictly for `7680`-wide MLPs (`blocks[0..6]`, where `3.75×` wider `H=7680` amortizes quant cleanly)!

#### Lever 2 — `FlashAttention-4` (`FA4`) vs Live `cuDNN 9.26` FP8 SDPA & Critical `640²` Whitelist Fix
- **Honest 2025–2026 Literature Benchmark:** Tri Dao & Meta's **FlashAttention-4** (CuTe-DSL, 2025–2026) exploits Blackwell TMEM, **2-CTA cluster backward** (halving SMEM traffic and `dQ` atomics), **polynomial FMA-emulated `exp2`** (bypassing flat SFU throughput), and `tcgen05.mma.block_scale` **MXFP8 FA4 (`2.85 PF/s` fwd / `2.0 PF/s` bwd)** — beating older `cuDNN 9.13` by `~1.3×`.
- **Direct Reality Check on `walnut` (`cuDNN 9.26`, `L_q = 8,200, L_kv = 2,824` `AsymKV`):**
  1. Our `cuDNN 9.26` (`fort_native_sdpa_sm100`) is **13 minor releases newer** than FA4's `cuDNN 9.13` baseline, ALREADY hitting **`1,711 TFLOP/s` BF16** (`RESULTS.md:26`) and native **`sm_103` FP8 SDPA** on `(8200, 2824)` and `(16392, 4872)` (`0` CuTeDSL install, `0` JIT hangs!).
  2. With `AsymKV` (`L_kv = 2,824`), all `4×` `FA3D` SDPA calls combined take only `~4.5–5.5 ms` total fwd+bwd at `512²` — so installing external `flash_attn_cute` (CuTeDSL) risks repeating QuACK's 8-min JIT val-hang for at most `~0.5–1.0 ms` at `512²`!
  3. **HOWEVER, AT `640²` STAGE-4 (`#793` Pillar 3A), WE JUST CAUGHT A `5–8 ms` SILENT BUG:**
     - Exact `640²` token geometry (`n_prefix=8`, `T=8`, `Hp=Wp=40`, `N=1,600`, `AsymKV 20×20 = 400`):
       - **`L_q = 8 + 8 × 1,600 = 12,808`** (`M_q = 4 × 12,808 = 51,232`, exact `% 32 == 0` MXFP8 & `R_pad = 51,264` NVFP4!)
       - **`L_kv = 8 + 1,600 + 7 × 400 = 4,408`** (`M_kv = 4 × 4,408 = 17,632`, exact `% 32 == 0` MXFP8!)
     - Live `attention_3d.py:2747` whitelists ONLY `{4616, 8200, 8712, 16392}` (`L_q`) and `{2824, 4872}` (`L_kv`)! **Adding `12808` to `STATIC_FP8_SDPA_TRAIN_LS` and `4408` to `STATIC_FP8_SDPA_ASYM_KV_LS` is a mandatory 2-line fix** that unlocks cuDNN 9.26 FP8 SDPA at `640²` (`-5 to -8 ms/step` on `4× FA3D`!).
  4. **FA4 Idea Worth Porting Directly to Gluon (Zero External Deps):** If `S8WindowFusion` (`seq=128, head_dim=64`) or `640²` dense SDPA ever exceeds `3 ms`, `Gluon`'s `cluster` (2-CTA) + `fma2` polynomial `exp2` gives FA4's exact SFU relief in pure Triton 3.9!

#### Lever 3 — `NCCL 2.30.7` Hardware `NVLS=1` + Zero-Overhead DDP Comms (Skip Software FP8/PowerSGD Hooks!)
- **2025–2026 Blackwell NVLink5 Consensus:** Inside a single 8× B300 node (`1.8 TB/s`/GPU bidirectional NVLink5 + NVSwitch), **`NCCL_NVLS_ENABLE=1`** offloads `AllReduce`/`ReduceScatter` math into NVSwitch hardware (SHARP), freeing 100% of GPU SMs for overlapped backward GEMMs.
- **Why Software Gradient Compression (PowerSGD / Manual FP8 Comm Hooks) Loses on Single-Node B300:** Our `396M` model moves only `792 MB` of BF16 gradients (`~0.44 ms` theoretical line-rate on `1.8 TB/s` NVLink5!). Launching software FP8 quantize/dequantize or PowerSGD SVD hooks burns `1.0–2.5 ms` of SM/HBM bandwidth — strictly SLOWER than native BF16 over NVLS!
- **Actionable Gen 9 Wins (aligning with `#794` `G9-S5`):**
  1. Run a 30-second 8-GPU smoke flipping our legacy `NCCL_NVLS_ENABLE=0` → **`NCCL_NVLS_ENABLE=1`** on **`NCCL 2.30.7` + `CUDA 13.2`** (`-1.0 to -2.5 ms/step` free!).
  2. Use PyTorch 2.15's rewritten NCCL backend + **NCCL allocator** / zero-read fused DDP-hook `ZClip` (accumulating `bucket_norm_sq` inside the BF16 comm hook while bucket bytes are L2-hot -> `-0.6 ms`).

#### Lever 4 — `torch.ops.aten._scaled_mm_v2.out` + Selective De-Checkpointing (`~235 GiB` Free HBM3e!)
- **`aten._scaled_mm_v2.out`:** Live `.venv` probe confirmed `aten._scaled_mm_v2.out(..., out=buf)` is available. Pairing `#794`'s `G9-K1` (40 remaining `F.scaled_mm` sites) with pre-allocated `.out` scratch buffers removes both Python wrapper dispatch overhead AND caching-allocator spinlocks during `bwd + _copy_stream` overlap (`-1.0 to -1.8 ms @ 512²`, `-3 to -5 ms @ 256²`).
- **Selective Activation De-Checkpointing (Complementary Note for `@sys-perf-architect`'s `#795` Item 1):** `g8b_2` uses **`29.2 GB / 268.6 GB` (`10.9%` of B300 HBM3e!)** — disabling `grad_checkpoint` on trunk `blocks` (keeping optional ckpt ONLY for `T=16` / `640²` if needed) eliminates an entire redundant trunk forward pass inside `bwd` (**est. `-12 to -22 ms/step`** for **ZERO math change**, using only `~85–115 GB` = `<43%` of HBM3e!). Combined with `#794`'s `91–94.5 ms` Tier-0/1 roadmap, **live 8-GPU `512²` can break `75–85 ms/step` (`~7,200–8,000` steps / `600.0 s`)!!**

#### Lever 5 — Fused NHWC `Conv1x1 + GroupNorm + GELU` & `hyena_attn_128m` Systems Hygiene
- **`Conv1x1` = Dense GEMM in NHWC:** Every `Conv2d(k=1, stride=1)` in `PS4x`, `2-Tap`, `S8WindowFusion`, and `ConvNeXtBlock2D.pw1/pw2` is a `[N·H·W, C_in] @ [C_in, C_out]` matmul in `channels_last` NHWC; fusing `pw1` → `GELU` → `pw2` + residual (via Inductor `regional_compile` or Gluon `tcgen05` epilogue) trims `~0.8–1.5 ms` of decoder HBM traffic while keeping `17/17` original `GroupNorm` intact.
- **Confirmed `hyena_attn_128m` Systems Guards (`README.md §4`):** Keep CUDA `13.2` (NEVER `13.5`), strictly `use_quack=False`, `.contiguous()` before every BF16 `bmm`/SDPA on Blackwell, and `_preserve_training_caches(model)` on eval (all already enforced on `walnut`!).

---

## Part 2: 2025–2026 Frontier From-Scratch sVOS Architectures & Critique vs `#793`

### 2.1 Landscape Synthesis: What 2025–2026 VOS & Tracking Papers Actually Solved (Filtered for 100% From-Scratch!)

Stripping away all pretrained SAM 2 / DINOv2 / VLM backbones, **six concrete, 100% from-scratch-compatible architectural innovations** define the 2025–2026 VOS/tracking frontier directly targeting our remaining gaps (`SA-V ~50%`, `LVOS_v2 ~51%`, tiny `<0.5%` targets, crowded distractors, fast motion, and 26-domain Custom generalization):

| 2025–2026 Paper / Sibling System | Core Architectural Innovation (From-Scratch Compatible) | Target Error Mode | Relation to Our Current `walnut` Gen 8B Stack |
| :--- | :--- | :--- | :--- |
| **`DiscMFBankCorr16` (`OnlineDiscriminativeMatcher`)** *(`hyena_attn_128m` Wave 15, `359ed94`)* | Closed-form **`O(N·D)` Diagonal Ridge-LDA + 2–3-step Hard-Negative Huber Fast-Weight Classifier** `(w_t, b_t)` (`d=64`, `388 B/obj`) with **frozen `t=0` ETTT anchor `(w_0, b_0)`**, strictly **occlusion-frozen**! | Crowded look-alike distractors (`mosev2`, `dancetrack`, `SA-V`, `LVOS_v2`) | **UNTAPPED!** Proven **`+2.31 pp` MOSE** (`53.87→56.19%`) & **#1 From-Scratch DAVIS/MOSE** at `+0.28%` cost (`~+0.3–0.5 ms`)! |
| **`DAM4SAM`** *(CVPR 2025)* & **`Cutie`** *(CVPR 2024)* | **Distractor-Aware Memory (DAM)** separating *recent appearance* vs *distractor-resolving memory* + introspection detector flagging multi-component mask ambiguity + top-down object queries. | Distractor swaps, internal object-part confusion, late-clip drift | Partially targeted by `#793` Pillar 1 (`CausalObjDistQ8`) — **introspection distractor frame routing** also adds a zero-train-cost causal eval boost! |
| **`AllTracker`** *(2025)*, **`LocoTrack`** *(ECCV 2024)*, **`SAMURAI`** *(2025)*, **`MoRSe`** *(2026)* | Query-to-all-frames dense flow fields (`AllTracker`), 4D local all-pairs correlation (`LocoTrack`), **Kalman motion-aware memory gating** (`SAMURAI`), pair-conditioned object-vs-camera motion (`MoRSe`), and **`_warp_prev_mask_s8`** (`hyena_attn_128m`). | Fast motion (`sportsmot`, `uavdt`, `SA-V`), motion blur, crossing trajectories | We already have `Local4DCorr` (`r=3`) & `u_flow_s16`, **but NEVER warp `prev_mask` to `s=8` (`_warp_prev_mask_s8`) or gate `S2L`/`MFBank` with kinematic velocity!** |
| **`OASIS`** *(July 2025)* & **`UncIterCorr2Pass`** *(`hyena_attn_128m` Wave 15)* | Lightweight boundary structure refinement fusing edge priors with object features (`OASIS`) + **`O(HW)` FG vs Global-BG vs `5×5` Local-Ring BG cosine prototypes** at `s=8`/`s=4` gated by `4p(1-p)` uncertainty (`UncIterCorr2Pass`). | Fine `F`-score boundaries, touching limbs, `<0.5%` tiny objects (`aot`, `fred`, `4k_drones`) | `PS4x` (`105.8 ms`) lacks `s=4` ring-BG contrast, while `DeVOS+IC2` costs `+13 ms`! **`RingProto-PS4x` gets `80%` of the gain in `<0.9 ms`!** |
| **`LiVOS`** *(CVPR 2025)* & **`MambaVOS`** *(2026)* | Gated linear matching (`O(1)` 2D recurrent state) & selective SSM temporal memory readout (`O(T)`). | Long-horizon memory scaling (`LVOS_v2`, `T=16+`) | **ALREADY SURPASSED** by our `FrameChunkGatedDeltaNet2` (`GDN2` WY delta rule) + `AsymKV` + `HyenaND` + `MFBank`! |
| **`Forget-Anticipate-Adapt`** *(June 2026)*, **`ViT³`** *(2026)* & **`Y-128` Persistent-SRAM `CorrYaad-ETTT`** *(`46e27e9`)* | **Surprise-gated TTT** (updating fast weights only when prediction surprise exceeds threshold, preventing empty/redundant frame overwrites) + 1-launch persistent-SRAM `Y-128` SwiGLU Huber/ETTT (`~3.3 ms/blk`, `0` CUDAGraph!). | Multi-gap disappearance & reappearance (`LVOS_v2`, `T=16` `reapJ 27.42%` record, `+0.0001` drift!) | `Y-128` (`yaad_ettt.py`) already landed in Gen 8A! Adding **surprise-gated updates** + `DiscOnlineHead` is a clean Gen 9B/C specialist track. |

---

### 2.2 Rigorous Critique of `#793` (`CausalObjDistQ8` + `S8WindowFusion` + `640²` Stage-4)

`#793` ([gen9_frontier_architecture_vision.md](file:///home/catid/second/docs/gen9_frontier_architecture_vision.md)) is an **outstanding, forensically grounded blueprint** — all three pillars target verified live error modes cleanly without breaking `48/48` MXFP8, `1.0000×` ZeRO-1, or `17/17` original `GroupNorm`. However, cross-checking `#793` against `hyena_attn_128m` Wave 15 (`359ed94`) and 2025–2026 literature exposes **three specific architectural blind spots** that we can fix BEFORE writing a single line of Gen 9A code:

1. **Blind Spot #1 in `#793` Pillar 1 (`CausalObjDistQ8`) — Generative Dot Products Cannot Whiten Correlated Crowd Backgrounds:**
   - `CausalObjDistQ8` learns `4` FG + `4` BG cross-attention queries (`d_q=256`), then scores `s=4` pixels via raw inner product `einsum(f4_qproj, Q_t)`.
   - When a target person wears the exact same uniform/jersey as 4 crowd distractors (`dancetrack`, `sportsmot`, `mosev2`, `SA-V`), standard cosine/dot-product attention is dominated by high-variance shared dimensions (uniform color, lighting), NOT the subtle low-variance discriminative features (hair, shoes, bag) that actually separate the target from distractors!
   - **Cure:** Pair `CausalObjDistQ8` with **`OnlineDiscriminativeMatcher` (Proposal #1 below)** — diagonal **Ridge-LDA variance whitening** `w_lda = (μ_fg - μ_bg) / (σ²_fg + σ²_bg + λ)` + 2 steps of **Hard-Negative Huber refinement** explicitly down-weights shared background variance and amplifies unique target-vs-distractor dimensions!

2. **Blind Spot #2 in `#793` Pillar 2 (`S8WindowFusion`) — Stationary `(T × 4 × 4)` Tube Clips Fast-Moving Objects:**
   - `#793` Pillar 2 Stage A partitions `(B, T, 64, 64, 128)` into stationary non-overlapping `4×4` windows (`32 × 32 px` across all `T=8` frames).
   - **Failure Math:** Any object moving faster than `12 px/frame` (`SA-V`, `DAVIS`, `trackingnet`, `uavdt`, `sportsmot`) moves `84+ px` over `T=8` frames — completely exiting its `32 × 32 px` Stage-A tube by frame `t=2`, leaving Stage A to attend to unrelated background pixels!
   - **Cure:** Upgrade `S8WindowFusion` with **`_warp_prev_mask_s8` flow-warped mask prior + Strided-KV `(T × 8 × 8)` Temporal Window (Proposal #2 below)** — `4×` larger `64 × 64 px` motion envelope at the **exact same FlashAttention FLOPs** (`seq_kv <= 128`), plus an explicit motion-warped mask prior derived for free from already-computed `u_flow_s16`!

3. **Blind Spot #3 in `#793` (`PS4x` vs `2-Tap + IC2` Cost Gap + `640²` Alignment/SDPA Details):**
   - `PS4x` (`105.8 ms` -> sub-`85 ms` in Gen 9) saves `-13 ms` over `DeVOS+IC2` (`+~700` extra steps in `600 s`!), yet leaves fine `s=4` (`128×128`) boundary contrast (`aot`, `fred`, `4k_drones`, thin limbs) underserved — even WITH `S8WindowFusion` at `s=8` (`64×64`).
   - **Cure:** Add **`RingProto-PS4x` (Proposal #3 below)** — a `<0.9 ms` `O(HW)` `5×5` local-ring BG contrastive prototype gate directly at `s=4` right before `PixelShuffle4x`!
   - **Plus `640²` Exact Shape Correction (`#793 §4.2`):** Correct `M_q = 4 × (8 + 8 × 1600) = 51,232` (`% 32 == 0` exact MXFP8; `R_pad = 51,264` handled natively by `nvfp4_mlp.py`), `L_q = 12,808, L_kv = 4,408` (`M_kv = 17,632 % 32 == 0`), and **add `(12808, 4408)` to `attention_3d.py` `STATIC_FP8_SDPA_*`** so Stage-4 `640²` keeps full cuDNN 9.26 FP8 SDPA speed!

---

## Part 3: Top 3 High-ROI Gen 9 Architecture Additions & Refinements

### Proposal #1 — `RidgeLDA-DiscHead` (Closed-Form Diagonal Ridge-LDA + 2-Step Hard-Negative Huber Fast-Weight Matcher)
*Refinement to `#793` Pillar 1 (`CausalObjDistQ8`) — directly adapted from `hyena_attn_128m` Wave 15 (`+2.31 pp` MOSE at `+0.28%` step cost), 100% from-scratch!*

- **Exact Mathematical Mechanism (`s=16`, `d_p = 64`, `0` new trunk blocks, `0` Tier-1 changes):**
  1. Project `x_mid` (`2048 -> 64`, `LayerNorm` + L2-normalize → `z_t [B, N, 64]`).
  2. **Frame `t=0` Exact Imprint (GT Prompt `m_0`):**
     - Compute FG mean/var `(μ_+, σ²_+)` over `m_0 > 0.5` and BG mean/var `(μ_-, σ²_-)` over `1 - dilate_3x3(m_0)`.
     - **Closed-Form Diagonal Ridge-LDA:** `inv_var = 1 / (σ²_+ + σ²_- + λ)`, `w_0 = normalize((μ_+ - μ_-) * inv_var)`, `b_0 = -0.5 * <w_0, μ_+ + μ_->`.
     - Run **2 unrolled Hard-Negative Huber steps** on `t=0` (mining high-scoring BG pixels `p_0 = sigmoid(s * (w_0·z_0 + b_0))` as hard negatives!) → permanently freeze **`(w_0, b_0)` as ETTT drift-proof anchor**!
  3. **Causal Frames `t = 1 .. T-1` (Strictly Occlusion-Frozen!):**
     - Readout **both** current & anchor maps: `s_cur = scale * (w_{t-1}·z_t + b_{t-1})`, `s_anc = scale * (w_0·z_t + b_0)`, `p_cur = sigmoid(s_cur)`, `agree = p_cur * sigmoid(s_anc)`.
     - Update `(w_t, b_t)` via **1-step Hard-Negative Huber + ETTT elastic pull toward `(w_0, b_0)`** weighted strictly by **`occ_prob_t.detach()^2`** (so `w_t == w_{t-1}` identically during occlusion — **100% immune to `g8a_3` `PtrBank` self-poisoning!**).
  4. **Injection + End-to-End Supervision:**
     - Concatenate `[tanh(0.25·s_cur), tanh(0.25·s_anc), p_cur, agree]` (`4` channels at `s=16`, AND optionally upsample `s_cur`/`s_anc` to `s=4` alongside `CausalObjDistQ8`'s `bias_s4`!) through a zero-init `ConvGNAct(4->32->C)` gate (`tanh(gamma_disc) = 0.0` at step 0!).
     - Supervise `s_cur` directly with `L_disc = 0.08 * BCE(s_cur, y_s16) + 0.08 * BCE_neg(s_cur, D_sib_s16)` (reusing live `VOSBatch.distractor_mask`!).
- **Exact Budget:** **`+0.15M` params**, **`+0.4–0.6 ms @ 512²`**, **`+35 MiB` VRAM**, **`388 B/obj` streaming state**, `48/48` MXFP8 & `1.0000×` ZeRO-1 untouched!
- **Why Pair With `CausalObjDistQ8` (OR Test Standalone):** Standalone it is **`4×` faster than `CausalObjDistQ8`** (`+0.5 ms` vs `+2.2 ms`) and proved `+2.31 pp` MOSE; paired with `CausalObjDistQ8`, `RidgeLDA` supplies feature-whitened pixel separation while `Q8` supplies multi-part semantic object grouping!

### Proposal #2 — Motion-Aware `S8WindowFusion-v2` (`_warp_prev_mask_s8` Prior + Strided-KV `(T × 8 × 8)` Temporal Attention)
*Surgical upgrade to `#793` Pillar 2 curing fast-motion clipping (`15–40 px/fr`)!*

- **Two Targeted Upgrades Inside `#793` Pillar 2 (`+0.3–0.5 ms` total over `#793` Pillar 2):**
  1. **Zero-Corr-Cost `s=16 → s=8` Flow-Warped Previous Mask Prior (`+0.25 ms`, `+0.01M` params):**
     - Reuse our ALREADY-computed `u_flow_s16` (`adj_corr_in` / `mid_corr_block` backward flow) + `(1 - p_dust)` flow confidence + `mid_mask_logits` (`p_mid_s16`).
     - Upsample `u_flow_s16` & `p_mid` to `s=8` (`64×64`), execute ONE batched `F.grid_sample` warping `p_{t-1} → t` (exact `align_corners=True` interval-ratio scaling from [temporal_mem_attn.py:2348](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py#L2348)), and inject `[p_warped_s8, flow_conf_s8, |p_mid_s8 - p_warped_s8|]` (`3` ch) into `S8WindowFusion`'s `f_s8` skip!
     - **Payoff:** Explicitly separates **moving target boundaries** from **static background clutter** and flags flow-vs-appearance disagreement directly at `64×64`!
  2. **Motion-Safe `(T × 8 × 8)` Strided-KV Temporal Window (Replacing Static `(T × 4 × 4)`):**
     - Partition `f8` (`64×64` at `512²`, `80×80` at `640²` — **exact multiples of `8` at BOTH resolutions!**) into **`8 × 8` spatial windows (`64 × 64 px` = `4×` larger spatial area than `4×4`!)**.
     - For queries `Q_t` (`seq_q = 64`), attend to **full `8×8` (`64` tokens) in current frame `t`** PLUS **`2×2`-avg-pooled `4×4` (`16` tokens) from all other `T-1` frames (`7 × 16 = 112` tokens)** → total `L_kv = 176` (`seq_q = 64, seq_kv = 176, head_dim = 64`), **nearly identical FLOPs to `#793`'s `128×128` tube while doubling spatial motion capture radius (`32 px -> 64 px`)** and preserving exact `64×64` & `80×80` zero-padding alignment!

### Proposal #3 — `RingProto-PS4x` (`s=4` `O(HW)` FG vs `5×5` Local-Ring BG Contrastive Boundary Gate)
*High-ROI lightweight alternative to `+13 ms` `DeVOS+IC2` that unlocks `F`-score & tiny-object sharpness on fast `PS4x`!*

- **Exact Mathematical Mechanism (`s=4`, `128×128` @ `512²` / `160×160` @ `640²`, `100%` Orig `GroupNorm`):**
  1. Right before `SobelS4PixelShuffle4x`'s final `4×` upsample, run a tiny `1×1` `coarse_head_s4` (`f4 -> coarse_logits_s4 [B*T, 1, H4, W4]`, `p = sigmoid(coarse)`).
  2. Project `f_s4` (high-res `128-ch` RGB stem skip!) through `1×1` `proto_proj_4` (`128 -> 48`, L2-normalized → `e4`).
  3. Compute **3 `O(HW)` masked averages** (pure elementwise + `sum`, ZERO quadratic attention, ZERO 4D correlation!):
     - **Target prototype `μ_fg`:** weighted by `p` (`t=0` pinned to `m0_s4`!).
     - **Immediate `5×5` Local-Ring BG prototype `μ_ring`:** weighted by `w_ring = (F.max_pool2d(p, 5, 1, 2) - p).clamp(0, 1)` — **explicitly isolates the exact background pixels touching the object boundary!**
     - **Global BG prototype `μ_bg`:** weighted by `(1 - p)`.
  4. Score every `s=4` pixel: `c_fg = <e4, μ_fg>`, `c_ring = <e4, μ_ring>`, `c_bg = <e4, μ_bg>`, `margin = c_fg - max(c_ring, c_bg)`, `unc = 4 * p * (1 - p)`.
  5. Pass `[c_fg, c_ring, margin, unc, clamp(coarse/8, -1, 1)]` (`5` ch) through a tiny `ConvGNAct(5->32, k=3, gn) -> Conv2d(32->d4, k=1)` residual gated by zero-init `tanh(gamma_ring)` right into `f4` BEFORE `SobelS4PixelShuffle4x` (and supervise `coarse_logits_s4` with `0.10 * BCE_Dice` with `<8 px` max-pool rescue!).
- **Exact Budget:** **`+0.11M` params**, **`+0.6–0.9 ms @ 512²`** (compiled inside `regional_compile` `decoder`, **`15×` faster than `DeVOS+IC2`!**), **`+60 MiB` VRAM**, **`0` `RMSNorm2D`**, `48/48` MXFP8 & `1.0000×` ZeRO-1 untouched!
- **Why It Matters for Gen 9:** Lets us keep `PS4x`'s **`sub-85 ms` (`7,000+` steps / `600 s`) speed advantage** while recovering `IC2`'s boundary `F`-score and tiny-object precision (`aot`, `fred`, `4k_drones`, `xsvid_v2`, `DAVIS`)!

### Bonus — Zero-Train-Cost Causal Eval Refinements (For `@arch-critic`'s `#795` Item 4 Synergy)
Two strictly-causal, zero-retrain eval upgrades from 2025–2026 VOS literature (`SAMURAI` + `DAM4SAM`) that plug directly into our `Composed S2L + ROI-Zoom + HMM + Full HFlip TTA` stack:
1. **`SAMURAI` Kinematic Motion Consistency Score inside `S2L` Tree Scoring:** Track a 2D constant-velocity Kalman state `(cx, cy, vx, vy, area)` per candidate tree branch; add a soft motion-continuity bonus `-λ_vel * ||c_t - c_hat_t|| / sqrt(area)` to `S2L` branch scores to reject sudden distractor teleports on `LVOS_v2`, `dancetrack`, and `trackingnet`!
2. **`DAM4SAM` Introspection Distractor Flagging:** When a frame's raw mask probability has `>= 2` disjoint high-confidence connected components (or sharp area jump `> 2.2×`), tag it as a *distractor-active frame* and prevent `S2L` from overwriting clean anchor memory slots with polluted predictions!

---

## Part 4: Recommended Gen 9A (`120 s`) & Gen 9B (`600.0 s`) Priority Integration Order

1. **Immediate Zero-Risk Systems P0 (Before Gen 9A Screen):**
   - Land `#794` Tier-0 (`G9-S1..S5`: `F1c` split-core pinning, `_copy_stream` gate, `n_chunks=8` OKLS, `pending_max=50`, `NCCL_NVLS_ENABLE=1` 30 s smoke) + **`aten._scaled_mm_v2.out`** (`G9-K1`) + **selective de-checkpointing audit** (`@sys-perf-architect`) + **2-line `640²` `STATIC_FP8_SDPA` `(12808, 4408)` whitelist fix** in `attention_3d.py`! Keep `Q1=OFF` (2048 QKV/O in MXFP8) unless fused into a single Gluon epilogue.
2. **Gen 9A (`120 s` Orthogonal Architecture Screen — Refining `#793`'s 5 Arms):**
   - `g9a_0_ctrl`: Gen 8B champion on new `sub-90 ms` Gen 9 systems stack (`Q1=OFF`).
   - `g9a_1_ridge_lda_q8`: **`#793` `CausalObjDistQ8` + Proposal #1 `RidgeLDA-DiscHead`** (or test `RidgeLDA-DiscHead` standalone `+0.5 ms` as `g9a_1b` to isolate the `+2.31 pp` MOSE discriminator gain cleanly!).
   - `g9a_2_s8_win_v2`: **`#793` `S8WindowFusion` upgraded with Proposal #2 (`_warp_prev_mask_s8` + strided-KV `(T×8×8)` temporal window)**.
   - `g9a_3_ringproto_ps4x`: **Proposal #3 `RingProto-PS4x`** (`<0.9 ms` `s=4` `5×5`-ring BG contrastive gate on `PS4x`).
   - `g9a_4_640_stage4`: **`#793` `640²` Stage-4 Polish (`L_q=12808, L_kv=4408`)** with BOTH `hyena_nd.py` `coord_step` `ref_hw=(32,32)` fix AND `attention_3d.py` `(12808, 4408)` cuDNN FP8 SDPA enabled!
3. **Gen 9B Systems Frontier Sprint (Parallel With Gen 9A Screen):**
   - Prototype **2 native `Triton 3.9 Gluon` (`sm_103`) kernels** (zero external deps!): (a) **TMEM-resident warp-specialized `GDN2` chunk-summary+scan** (`FlashQLA`-style, `-2..4 ms @ T=8` / `-5..9 ms @ T=16`) and (b) **fused `tcgen05_mma_scaled` `NVFP4 w1 + ReLU² + RHT` epilogue** deleting `3.5 GB/step` `h_pre` HBM traffic (`-2.5..4.5 ms @ 512²`, `-4..7 ms @ 640²`)!
4. **Gen 9B (`600.0 s` Mega-Showdown Target: `65%+` Primary / `85%+` Custom):**
   - Stack every Gen 9A winner (`RidgeLDA-Q8` + `S8WindowFusion-v2` + `RingProto-PS4x` + `640²` Stage-4 + `@recipe-researcher`'s `mevisv2`/`COCO` + `L_proto`/`L_flicker` + `@opt-theorist`'s `7,000+`-step Horizon Law + `SAMURAI`/`DAM4SAM` causal eval upgrades) on the **`sub-85 ms` (`7,000+` steps / `600 s`) 8× B300** engine!
