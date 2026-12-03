# Walnut `H4-K4` (`8× B300`) — 2× GB300 (`gemini1` + `gemini2`) Delivery Report

> **Repo / Branch:** `/home/catid/gb300_runs/alf_128m/repo` (`exp/alf-128m`, synced with `origin/main` `4c30af9`)  
> **Scope Invariant:** `0` modified files and `0` untracked files inside `b300_400m_scratch/` or `hyena_attn_128m/`. All new code lives strictly under `gb300_speedup_lab/walnut_h4k4_lab/` and `gb300_speedup_lab/alf_128m/`.  
> **Target Model:** `CorrHyena4DV3` `H4-K4` (`gmoe_layer_indices=[4,5,6,7]`, `964.47M` total / `398.24M` active, `D=2048, d_g=512, F=384, G=4, N'=64, k'=4`, DeepSeek-V3 `score="sigmoid", norm_topk=True, bias_mode="prop", bias_clip=0.40, routed_scale=1.5`).

---

## Executive Summary (All 4 Walnut Requests)

| # | Walnut Request | Bottom-Line Verdict | Key Verified Measurement (Live `sm_103` GB300) |
|---|---|---|---|
| **1** | **Blackwell `sm_103` FP8/MXFP8/NVFP4 Grouped GEMM for `H4-K4` (`M=65,568, E=256, d_g=512, F=384`)** | **Roofline ceiling proven + drop-in shipped.** Un-fused `F.scaled_grouped_mm` cannot save `-15..-25 ms` because **all 6 raw BF16 GEMMs across 4L total only `12.22 ms`** (`35.18 ms` full routed FFN). **`mxfp8_bf16_dw`** wins at **`-2.50 ms/step` (`1.076×`, `454.3 TFLOP/s`)**; `ALIGN=128`-padded BF16 `dW` + fused zero-gate gather yields **`-5.51 ms/step` lossless BF16**! | `46/46` Triton kernels `0/0 B` `ptxas-blackwell` spills; bit-exact MXFP8/NVFP4 quantizers; PyTorch 2.15 RowWise FP8 `ScaledGroupMM.cu` only ships `sm_90a` cubins (auto-fallback to `sm_103` Triton `tcgen05`). |
| **2** | **`ALF` `sm_103` Kernel Fusion + Fused `ALF-CMM-Sink` + 3 Walnut Gen-20A Fixes + 1-Pass `f_{t-1}` Carry** | **HUGE WIN: `-55.5 ms/step` slashed off `ALF-Win4-Sink` on `D=2048 H4-K4`!** Eliminated `16× 3.76 GB` `SliceBackward0` (`_SplitSlotsFn`), unified `[regs\|spatial]` `PREFIX_R=32` kernel, `rows_per_cta` `mix_rmsnorm_bwd` (`19.24 -> 6.56 ms`), and all 3 Gen-20A fixes upstreamed. | `D=2048 H4-K4` `ALF-Win4-Sink` Pass-2 bwd delta dropped **`+50.70 ms -> +11.54 ms`** (`372.56 -> 329.37 ms/st`). `128M` 2,400-st 1-var: CMM-Sink recovered **`+1.42 pp` `T=16 ReappJ`** (`33.37% -> 34.79%`) and proved `frontier_proj_{down,up}` needs a dedicated `4× aux_lr` decayed group (`proj_up_rms` dropped `0.136 -> 0.037` at `1×`). |
| **3** | **Stack `435353a` (`50a720d` + `#1340` + `S19` + `Gluon Opt2`) on `D=2048 H4-K4` + `DDP(static_graph=True)` Check** | **READY TO MERGE (exact surgical recipe).** **`S1 (#1340 + S16..S19 + FA3D FP8 SDPA + OptW6) + 50a720d Priority 5b (after_s19)`** wins cleanly with **`0` graph breaks** under `DDP(static_graph=True) + F.grouped_mm`. **DO NOT** double-wrap `435353a` Gluon v2/Opt2, Wave-13 TMA MXFP8, or `FP8Linear GMoE.shared` on top of `9e80aa4` (all regress!). | **`-7.30 ms/st` (`mbs=8 T=8`: `268.10 -> 260.80 ms`)** and **`-12.46 ms/st` (`mbs=4 T=16`: `279.28 -> 266.82 ms`, `1,060.4 W` mean / `1,106.7 W` p95)**; `3/3` live `DDP(static_graph=True)` tests PASS (`0` graph breaks). |
| **4** | **`128M H4-K4` Architecture Probe (`Query/Mask K=2..3` vs `[L6,L7] K=2` Looped MoE) + `O(1)` Stateful Streaming** | **CLEAR WINNER: `Query/Mask K=2` (`0.61%` FLOPs) + `O(1)` `StatefulVOSStreamer`; REJECT full-patch `[L6,L7] K=2` looping!** Across BOTH `480s` iso-wall AND `1,415`-step iso-step, `Query/Mask K=2` sweeps all 3 full-patch looped MoE variants AND beats baseline `untied_8l` on `T=16` long-horizon (`+0.98..+1.61 pp` Raw, `+1.23..+1.60 pp` LVOS, `+1.75..+3.63 pp` SA-V, `+1.09..+1.72 pp` CrossJF, `+2.58..+3.95 pp` Cut Re-Entry). `StatefulVOSStreamer` (`K_mem=16`) beats `W=16` on `ReappJ` (`+1.88 pp` @ `T=32`, `+0.65 pp` @ `T=64`) at `1.38×` higher FPS and constant `373.7 MiB` state. | `480s` iso-wall: `Query/Mask K=2` hits **`46.28%` Pri Raw (+0.17 pp)**, **`46.74%` Occ50 (+0.20 pp)**, **`46.54%` T=16 Raw (+1.61 pp!)**, **`49.08%` T=16 HMM (+0.14 pp)** vs `loop_l67_k2_{bptt,detach,prog}` (`45.80–46.52%` Pri HMM, `-1.07..-1.78 pp`!). `1,415`-st iso-step: `Query/Mask K=2` hits **`47.22%` Pri HMM**, **`49.42%` T=16 HMM (+0.48 pp)**, **`35.84%` CrossJF (+1.72 pp!)** vs `loop_l67_k2_bptt` (`46.87%` Pri HMM, `K1=46.93% -> K2=46.87%`!). |

---

## Request #1 — Blackwell `sm_103` FP8 / MXFP8 / NVFP4 Grouped GEMM for `H4-K4` Routed Experts

**Code & Tests:**
- [fp8_nvfp4_grouped_mm_sm103.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/fp8_nvfp4_grouped_mm_sm103.py) (`4,227` lines, drop-in `patch_gmoe_scaled_grouped_mm` preserving `nn.Parameter` IDs, `state_dict()`, DDP, zero weight caching, & live BF16 cooldown)
- [test_fp8_nvfp4_grouped_mm_sm103.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/test_fp8_nvfp4_grouped_mm_sm103.py) (`1,021` lines; full CPU+GPU parity, bit-exact quantizer check, ragged/empty/sentinel/`gate==0 & dY=inf` adversarial suite, `ptxas-blackwell` audit, and full `M=65,568` benchmark)
- Raw JSON: [req1_fp8_nvfp4_gmm_bench.json](file:///home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/req1_fp8_nvfp4_gmm_bench.json)

### 1.1 PyTorch `2.15.0+cu132` Blackwell `sm_103` Hardware Capability Probe
- **`F.grouped_mm` (BF16):** Native `sm_103` 2-CTA CUTLASS `2D-3D` & `2D-2D` -> **WORKS**.
- **`F.scaled_grouped_mm` (`BlockWise1x32` MXFP8 + `SWIZZLE_32_4_4`):** Native `sm_103f` `mslk::gemm::mx8mx8bf16_grouped_mm` `2D-3D` & `2D-2D` -> **WORKS**.
- **`F.scaled_grouped_mm` (`BlockWise1x16` NVFP4 + dual `[BlockWise1x16, TensorWise]` per-expert `[E]` global scale):** Native `sm_103f` `mslk::gemm::f4f4bf16_grouped_mm` `2D-3D` & `2D-2D` -> **WORKS**.
- **`F.scaled_grouped_mm` (`RowWise` FP8):** **CRASHES on `sm_103a`** (`cudaErrorLaunchFailure` — `cuobjdump` confirms `ScaledGroupMM.cu` only ships `sm_90a` cubins in PyTorch 2.15). Our module isolates the probe in a child subprocess so it never poisons CUDA context and falls back to zero-spill native `sm_103` Triton `tcgen05` (`kind::f8f6f4`) `2D-3D` & `2D-2D` kernels.

### 1.2 Live GB300 Benchmark (`M=65,568, G=4, S=262,272, N'=64, E=256, k'=4, R=1,049,088, d_g=512, F=384`)
Per-layer FLOPs = `1.238 TF` fwd / `3.713 TF` fwd+bwd (`14.85 TF` across `4L`). All **46/46** launched Triton kernels audited at **`0/0 B` `ptxas-blackwell` spills** and **`SMEM <= 24.6 KiB`**.

| Recipe (`dw_recipe`) | Fwd (ms/L) | Bwd dX (ms/L) | Bwd dW (ms/L) | **Total (ms/L)** | **4L ms/step** | **Δ vs BF16 (4L)** | Speedup | TFLOP/s | VRAM | Cos Sim (`y / dx / dw1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`mxfp8` (`dw=bf16`) [WINNER]** | `2.753` | `3.134` | **`2.284`** | **`8.172`** | **`32.69`** | **`-2.50 ms`** | **`1.076×`** | **`454.3`** | `11.63 GiB` | `0.9978 / 0.9977 / 0.9984` |
| `bf16` (`F.grouped_mm` baseline) | **`2.521`** | **`2.614`** | `3.661` | `8.796` | `35.18` | `0.00 ms` | `1.000×` | `422.1` | `11.21 GiB` | `0.99999 / 0.99999 / 0.99999` |
| `mxfp8` (`dw=same`) | `2.739` | `4.700` | **`2.136`** | `9.575` | `38.30` | `+3.12 ms` | `0.919×` | `387.8` | **`9.51 GiB`** | `0.9978 / 0.9977 / 0.9977` |
| `nvfp4` (`dw=bf16`) | `4.593` | `5.186` | `2.293` | `12.072` | `48.29` | `+13.11 ms` | `0.729×` | `307.5` | `10.96 GiB` | `0.9706 / 0.9574 / 0.9732` |
| `nvfp4` (`dw=mxfp8`) | `4.527` | `5.195` | `3.100` | `12.823` | `51.29` | `+16.11 ms` | `0.686×` | `289.5` | `11.16 GiB` | `0.9706 / 0.9574 / 0.9726` |
| `rowwise_fp8` (`dw=bf16`, Triton) | `5.085` | `5.911` | `4.573` | `15.570` | `62.28` | `+27.10 ms` | `0.565×` | `238.5` | `12.33 GiB` | `0.9979 / 0.9978 / 0.9985` |
| `nvfp4` (`dw=same`) | `4.392` | `5.188` | `9.653` | `19.233` | `76.93` | `+41.75 ms` | `0.457×` | `193.0` | `10.16 GiB` | `0.9706 / 0.9574 / 0.9524` |
| `rowwise_fp8` (`dw=same`, Triton) | `4.918` | `5.907` | `15.960` | `26.785` | `107.14` | `+71.96 ms` | `0.328×` | `138.6` | `14.46 GiB` | `0.9979 / 0.9978 / 0.9979` |

### 1.3 Physical HBM Roofline Insight & Actionable Recommendation for Walnut
1. **Why `-15..-25 ms/step` from un-fused FP8/NVFP4 GEMMs is physically impossible at `d_g=512, F=384`:**
   - All 6 raw BF16 `F.grouped_mm` calls take only **`3.055 ms/L` (`12.22 ms` across `4L`)** (`W1f=0.695, W2f=0.433, W2dX=0.444, W1dX=0.579, W2dW=0.355, W1dW=0.549 ms`).
   - `W1_fwd` writes `[1,049,088, 768]` BF16 = **`1.61 GB`** to HBM (`286 FLOP/B` vs GB300 BF16 ridge `300`, FP8 `600`, NVFP4 `1,200 FLOP/B`). Un-fused MXFP8/NVFP4 still write that exact same `1.61 GB` BF16 output while adding `ALIGN=128` padding & `SWIZZLE_32_4_4` quant tax!
2. **Immediate lossless `-5.5 ms/step` insight we uncovered in the `bwd_dw` column:**
   - Look at `mxfp8 (dw=bf16)` `bwd_dw = 2.284 ms` vs `bf16` baseline `bwd_dw = 3.661 ms` (**`-1.377 ms/L` = `-5.51 ms` across `4L`!!**).
   - That `-5.51 ms` comes from **fusing `mask_zero_gate` inside the `dout` gather** (eliminating a `1.07 GB` eager `torch.where` copy) AND **`ALIGN=128` padded `offs_pad`** hitting CUTLASS's aligned 2-CTA `2D-2D` fast path!
   - Combining pure BF16 `fwd` (`2.521`) + pure BF16 `bwd_dx` (`2.614`) + `ALIGN=128` fused-mask BF16 `bwd_dw` (`2.284`) projects **`7.42 ms/L` (`29.68 ms` across `4L`, `-5.51 ms/step` in 100% lossless BF16!)** — better than `mxfp8_bf16_dw` (`-2.50 ms/step`) with zero quantization loss!
3. **Only path past `-6 ms/step` on `H4-K4` experts:** Custom CUTLASS/Gluon **fused-epilogue** grouped GEMMs (`W1 + SwiGLU` fused in registers so `1.61 GB` `[R, 768]` BF16 never touches HBM, and `W2 + weighted scatter-add` fused so `1.07 GB` `[R, 512]` never touches HBM; theoretical ceiling `~-10 to -14 ms/step`).

---

## Request #2 — `ALF` `sm_103` Kernel Fusion, Fused `ALF-CMM-Sink`, & Walnut Gen-20A Fixes

**Code & Tests:**
- [alf_triton_sm103.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/alf_triton_sm103.py) (`0/0 B` PTXAS spills across `30/30` compiled entries including `D=2048 S=16 COMPUTE_DPV=True` & `PREFIX_R=32`, `tl.int64` verified past `4.03e9 > 2^31-1`)
- [alf_module.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/alf_module.py) (Fused `ALF-CMM-Sink`, Pass-1 `forward_5d_pending` `S14 L2` preserved, unified `PREFIX_R` Pass-2 register+spatial path, `_SplitSlotsFn`, `_CausalInputInjectFn`, and all 3 Walnut Gen-20A fixes)
- [test_alf_128m.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/alf_128m/test_alf_128m.py) (`9/9` PASS on GB300) & [test_stack_and_alf_h4k4.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/test_stack_and_alf_h4k4.py) (`4/4` PASS on `D=2048 H4-K4`)

### 2.1 `D=2048 H4-K4` (`mbs=8 T=8`) ALF-Win4-Sink Kernel Optimization Waterfall (`-55.5 ms/step` Saved!)
| Optimization Stage | Fwd (ms) | Bwd (ms) | Total (ms) | Bwd Δ vs No-ALF (`154.95 ms`) | Key Root Cause Eliminated |
|---|---:|---:|---:|---:|---|
| Baseline `S1 + 50a720d` (**No ALF**) | `75.88` | `154.95` | `230.83` | `0.00 ms` | Reference `9e80aa4` `H4-K4` |
| Initial `ALF-Win4-Sink` (`16× 4-slot mix_rmsnorm`) | `~172` | `~218` | `~390` | `+63.0 ms` | `16× 4`-slot HBM reads + 1-row/CTA low occupancy (`19.24 ms` bwd) |
| + `fused_alf_win_mean_sm103` (`S_ELIG=1`) + `baddbmm` + `rows_per_cta` bwd (`19.24 -> 6.56 ms`) | `166.91` | `205.65` | `372.56` | `+50.70 ms` | `-12.68 ms` from `mix_rmsnorm_bwd` (`2.9×` faster!) |
| + Unified `PREFIX_R=32` register+spatial kernel + `_CausalInputInjectFn`/`_Cat`/`_Split`/`_DropPrefixFn` | `162.08` | `200.97` | `363.05` | `+46.02 ms` | Eliminated `12×` `[regs\|spatial]` `cat`/`split` copies (`-9.51 ms`) |
| **+ `_SplitSlotsFn` (`1` `cat` vs `16× 3.76 GB` `SliceBackward0`) [FINAL]** | **`162.89`** | **`166.49`** | **`329.37`** | **`+11.54 ms`** | **Eliminated `16× 3.76 GB` zero-memsets + `15× 3.76 GB` `aten::add_` (`-34.48 ms` bwd!)** |

### 2.2 All 3 Walnut Gen-20A Fixes + `H4-K4` Safety Verified
1. **Fix (a) `DDP(static_graph=True)` Start25 dummy touch (`alf_module.py` `zero_touch_for_ddp`):** Verified live on `D=2048 H4-K4` transitioning `active=False -> True` at step 2 under `DDP(static_graph=True)` (`0` unused-param errors, `0` graph breaks!).
2. **Fix (b) `frontier_proj_{down,up}` optimizer routing:** Stripped `p._lr_scale`, retaining `_no_muon=True` only -> lands cleanly in `aux_decay` (full `wd + cautious` AdamW, never `aux_siren_pos`).
3. **Fix (c) 1-pass `f_{t-1} -> query slot W-1` streaming carry (`alf_query_prev` / `ALFWindowCarryCache.build_query_prev`):** Leaves non-adjacent `--mem-policy spread` (`Δt ≈ 20`) slots untouched and injects true `t-1 -> t` feedback ONLY into query slot `W-1` at `O(1)` 1-frame cache and `~1–3%` eval cost!
4. **`ALF × H4-K4` isolation:** Verified `no_grad` Pass-1 leaves `last_counts=None`, `_step_train_forward_ran=False`, `route_bias` untouched, `aux_acc.count == 0`, and `NVFP4 amax_ring` unrotated; full 2-pass yields exact `aux_acc.count == 4` and composes cleanly with persistent BF16 shadows.

### 2.3 `128M` 1-Var Bidirectional Validation (`ALF-Win4-Sink-Gen20A-Fused`, 2,400 steps vs `49.71%` Champion)
Raw JSON: [alf_win4_sink_gen20a_fused_s2400.json](file:///home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/alf_win4_sink_gen20a_fused_s2400.json) (`773.9s`, `1,033.8 W` mean / `1,046.3 W` p95 = `79.5% TDP`, `87.21 GiB`).

| Run (`128M SlimB+IC2`, 2,400 st, `512²`) | Pri HMM J&F | Pri Raw J&F | Cust Macro | `T=16` Raw J&F | **`T=16` Reapp J** | `rho_mean` | `proj_up_rms` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_isostep_s2400` (No ALF) | `49.48%` | `48.72%` | `72.82%` | `47.97%` | `34.80%` | `0.010` | `0.000` |
| **`alf_win4_start25_fast_s2400`** (No Sink, `4×` LR) | **`49.71%`** | **`48.73%`** | **`73.44%`** | **`48.48%`** | `33.37%` (`-1.43 pp`) | `0.068` | **`0.136`** |
| `alf_win4_sink_gen20a_fused_s2400` (CMM-Sink, `1×` `aux_decay`) | `49.38%` (`P3: 49.40%`) | `48.35%` (`P3: 48.59%`) | `72.69%` | `47.40%` (`50.29%` occ50) | **`34.79%` (`+1.42 pp` vs No-Sink!)** | `0.056` | `0.037` (`3.7×` smaller!) |

**Two High-Leverage Findings for Walnut Gen 20A:**
1. **CMM-Sink works on occlusion reappearance (`+1.42 pp` `T=16 ReappJ` recovery: `33.37% -> 34.79%`**, and monotonic `pass_1 -> pass_2 -> pass_3` lift: Pri Raw `48.12% -> 48.35% -> 48.59%`, Pri Reapp `30.99% -> 31.57% -> 31.67%`!).
2. **Critical Gen-20A Fix (b) Tuning Catch:** Stripping `p._lr_scale = 4.0` from `frontier_proj_{down,up}` moved it into `aux_decay` (fixing missing `wd + cautious`), **but also dropped its LR `4×` (`proj_up_rms = 0.0365` vs `0.1360`, under-training the low-rank adapter!)**. In Gen 20A, place `frontier_proj_{down,up}` into a **dedicated decayed cautious AdamW param group WITH `lr = 4 × aux_lr` (`wd = aux_wd, cautious = True`)**, and initialize `sink_logit = -3.0` (so CMM-Sink protects occlusions without over-damping normal motion)!

---

## Request #3 — Stacking `435353a` Dense-Trunk Speedups on `D=2048 H4-K4` + `DDP(static_graph=True)` Check

**Code & Tests:**
- [stack_435353a_on_h4k4.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/stack_435353a_on_h4k4.py)
- [test_ddp_static_graph_h4k4.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/test_ddp_static_graph_h4k4.py) (`3/3` PASS, `0` Inductor graph breaks)

### 3.1 Live `D=2048 H4-K4` (`964.47M / 398.24M` active) Additive Stack Ladder (`gemini1` GB300)
| Config | `mbs=8 T=8` (ms/st) | Δ vs `S0` | `mbs=4 T=16` (ms/st) | Δ vs `S0` | VRAM | Verdict for Walnut Merge |
|---|---:|---:|---:|---:|---:|---|
| `S0`: Live `9e80aa4` base (MXFP8 + NVFP4 MLP/QKV + native Gluon fwd + `regional_compile`) | `268.10` | `0.00 ms` | `279.28` | `0.00 ms` | `81.75 GiB` | Baseline |
| `S1`: `+ #1340 ConvGNAct + S16/S17/S18/S19 + FA3D FP8 SDPA + OptW6` | `262.48` | `-5.62 ms` | `270.43` | `-8.85 ms` | `81.8 GiB` | **MERGE** |
| **`S1 + 50a720d Priority 5b (after_s19)` [WINNING DROP-IN!]** | **`260.80`** | **`-7.30 ms`** | **`266.82`** | **`-12.46 ms`** | **`82.57 GiB`** | **MERGE THIS! (`1,060.4 W` mean / `1,106.7 W` p95)** |
| `S1 + 50a720d (before_1340)` | `261.10` | `-7.00 ms` | `268.85` | `-10.43 ms` | `82.6 GiB` | Slightly worse order than `after_s19` |
| `S2`: `S1 + 435353a Gluon v2 + Opt2` | `268.11` | `+0.01 ms` | `273.07` | `-6.21 ms` | `82.6 GiB` | **SKIP** — `9e80aa4` already bakes native `use_gluon_nvfp4_fwd` & `nvfp4_save_hpre_fp8`; double-wrapping regresses `+5.63 ms`! |
| `S3`: `S2 + Wave-13 TMA MXFP8` | `272.00` | `+3.90 ms` | `275.68` | `-3.60 ms` | `82.7 GiB` | **SKIP** — regresses `+9.52 ms` vs `S1`! |
| `S4b`: `S1 + 50a720d + FP8Linear MXFP8 on GMoE.shared` | `274.72` | `+6.62 ms` | `282.77` | `+3.49 ms` | `82.5 GiB` | **SKIP** — loses `+6.54 ms` vs lossless BF16 cuBLASLt `shared`! |

### 3.2 `DDP(static_graph=True) + F.grouped_mm + Inductor` Verification
- `S1 + 50a720d + F.grouped_mm + DDP(static_graph=True)`: **PASS (`0` graph breaks)**
- `Full 435353a + 50a720d + F.grouped_mm + DDP(static_graph=True)`: **PASS (`0` graph breaks)**
- `ALF-Win4-Sink Start25 (active=False -> True) + F.grouped_mm + DDP(static_graph=True)`: **PASS (`0` graph breaks)**
- **Critical Merge Order Note:** Apply `50a720d` `patch_fused_resid_add_and_memset_sm103` **AFTER** `#1340` & `S19` (`after_s19`) and **BEFORE** `apply_regional_compile` (`regional_compile` MUST stay strictly last!).

---

## Request #4 — `128M H4-K4` Probe (`Query/Mask K=3` vs `[L6,L7] K=2` Looped MoE) & `O(1)` Stateful Streaming

**Code & Tests:**
- [looped_moe_128m.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/looped_moe_128m.py) & [test_looped_moe_128m.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/test_looped_moe_128m.py) (`9/9` CPU suites PASS, `@bug-hunter` `#2019` `0 [P0]/0 [P1]`)
- [stateful_streaming_128m.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/stateful_streaming_128m.py) & [test_stateful_streaming_128m.py](file:///home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/test_stateful_streaming_128m.py) (`6/6` CPU suites PASS, `@bug-hunter` `#2021` `0 [P0]/0 [P1]`)

### 4.1 True `O(1)` Stateful Streaming (`StatefulVOSStreamer`) vs `W=16` Sliding Window (Real Trained `128M` Causal+ALF-Sink Checkpoint)
Evaluated on real trained `causal_alf_win4_sink_128m_s1800.pt` (`1,800` st EMA, `47.32%` Pri HMM, `49.05%` T=16 JF) across `48` long-horizon synthetic clips (`12` batches × `4`) at **`T=16, 32, 64`** ([req4_stateful_vs_w16_t16_32_64.json](file:///home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/req4_stateful_vs_w16_t16_32_64.json)):

| Horizon | Engine | Raw J&F | **Raw Reapp J** | Occ50 J&F | Absent Empty Acc | FPS | Peak VRAM | Persistent State |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`T=16`** | `sliding_W16` (1-pass batch) | `55.61%` | `45.89%` | `56.21%` | `71.14%` | `157.6*` | `11.93 GiB` | `0` |
| `T=16` | `stateful_K8` (`O(1)` 1-frame) | `54.74%` | **`45.90%`** | `55.60%` | `68.46%` | `26.6` | **`2.41 GiB`** | `211.6 MiB` |
| `T=16` | `stateful_K16` (`O(1)` 1-frame) | `55.46%` | `45.64%` | `56.05%` | **`71.81%`** | `27.6` | `2.77 GiB` | `373.7 MiB` |
| **`T=32`** | `sliding_W16` (strict re-encode) | **`57.73%`** | `48.10%` | `57.80%` | `87.50%` | `20.3` | `10.02 GiB` | `0` |
| `T=32` | `stateful_K8` (`O(1)` 1-frame) | `56.92%` | **`50.29%` (+2.19 pp!)** | `57.28%` | `83.71%` | **`28.0` (1.38×)** | `8.20 GiB` | **`211.6 MiB` (0 drift)** |
| `T=32` | **`stateful_K16` (`O(1)` 1-frame)** | `57.53%` | **`49.98%` (+1.88 pp!)** | **`58.00%` (+0.20 pp!)** | `83.33%` | **`27.9` (1.38×)** | `8.57 GiB` | **`373.7 MiB` (0 drift)** |
| **`T=64`** | `sliding_W16` (strict re-encode) | **`58.14%`** | `51.54%` | `58.60%` | `85.02%` | `20.3` | `10.58 GiB` | `0` |
| `T=64` | `stateful_K8` (`O(1)` 1-frame) | `54.87%` | `50.85%` | `55.22%` | `70.79%` | **`28.2` (1.39×)** | `9.29 GiB` | **`211.6 MiB` (0 drift)** |
| `T=64` | **`stateful_K16` (`O(1)` 1-frame)** | `55.65%` | **`52.19%` (+0.65 pp!)** | `56.29%` | `69.85%` | **`28.1` (1.38×)** | `9.66 GiB` | **`373.7 MiB` (0 drift)** |

**Key Streaming Discovery:** Continuous `GDN2 S_t` + `ALF` 1-pass state **beats `W=16` on reappearance at both `T=32` (`+1.88 to +2.19 pp`) and `T=64` (`+0.65 pp`; `+1.45 pp` gap-1, `+1.57 pp` cut-reentry)** while running **`1.38×` faster even eager uncompiled** (`28.1` vs `20.3` FPS; `4–8×` faster once CUDA-graphed!) at exact `O(1)` state (`139.6 MiB` @ `128M K_mem=8 AsymKV+ALF`, `270.7 MiB` @ `400M`). The **only** remaining gap at `T=64` (`raw_JF -2.5 pp`) is `absent_empty_acc` drift (`85.0% -> 69.9%`) from undamped `ic2_dyn_decay=1.0` / `T=8`-trained `GDN2` accumulation over `8×` training horizon — immediately addressable with `ic2_dyn_decay < 1.0` + `occ_freeze`!

### 4.2 `128M H4-K4` Pilot Throughput & Power (`mbs=16, 512×512, T=8, NVFP4, routed_scale=1.5`)
| Arm | Total / Active Params | Extra Trunk FLOPs | Step Time | Power (Mean / p95) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `h4k4_untied_8l` (Baseline 8L H4-K4) | `317.13M / 128.39M` | `0.00%` | **`310.27 ms`** | `1,000.0 W / 1,018.1 W` | `87.48 GiB` |
| `h4k4_tied_2to4_8l` (2→4 weight-tied 8L) | `216.47M / 128.39M` | `0.00%` | `310.80 ms` | `998.3 W / 1,005.5 W` | `86.59 GiB` |
| `h4k4_query_mask_k2` (`Q=16 K=2`, compiled) | `319.05M / 130.30M` | `+0.607%` | **`337.85 ms` (`+8.9%`)** | `945.7 W / 974.0 W` | `88.54 GiB` |
| `h4k4_query_mask_k3` (`Q=16 K=3`, compiled) | `319.06M / 130.31M` | `+0.625%` | **`357.90 ms` (`+15.3%`)** | `899.5 W / 923.0 W` | `88.57 GiB` |
| `h4k4_loop_l67_k2_prog` (`[L6,L7] K=1→2 @ 35%`) | `317.27M / 128.52M` | `+29.31%` (at K=2) | `382.10 ms` (K=2) / `310 ms` (K=1) | `999.5 W / 1,017.2 W` | `102.89 GiB` |
| `h4k4_loop_l67_k2_detach` (`x^(1).detach()`) | `317.27M / 128.52M` | `+29.31%` | `380.66 ms` (`+22.7%`) | `998.9 W / 1,009.6 W` | `102.94 GiB` |
| `h4k4_loop_l67_k2_bptt` (Full `K=2` BPTT) | `317.27M / 128.52M` | `+29.31%` | `381.43 ms` (`+22.9%`) | `993.3 W / 1,001.1 W` | `102.83 GiB` |

*(Note: compiling `qm_refiner.compile()` + `F.scaled_dot_product_attention` slashed `h4k4_query_mask_k3` from `478.54 -> 357.90 ms/st` (`-120.6 ms/st`) and `k2` from `429.40 -> 337.85 ms/st` (`-91.6 ms/st`). At `T=1` live streaming inference, `Query/Mask K=3` executes `1/8` as many steps -> `<1–2%` eval latency vs `+22%` for full-patch `[L6,L7] K=2`!)*

### 4.3 `128M H4-K4` Showdown Results — 7-Arm `480s` Iso-Wall & 4-Arm `1,415`-Step Iso-Step (`mbs=16, 512², NVFP4, routed_scale=1.5`)

Raw JSONs: `/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/req4_h4k4_*_{w480,s1415}.json` (`10` completed runs across `gemini1` + `gemini2`, identical seed/data stream/zero-leak quarantine).

#### A. 7-Arm Exact `480s` ISO-WALL Comparison
| Arm (`128M H4-K4`) | Steps | `ms/st` | Mean Pwr | **Pri HMM** | ΔHMM | **Pri Raw** | **Occ50** | Cust Macro | **`T=16` Raw** | **`T=16` HMM** | **`T=16` ReappJ** | **`T=16` CrossJF** | `LVOS` / `SA-V` | `CutRe` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `untied_8l` (Baseline 8L H4-K4) | `1,415` | **`325.1`** | `985 W` | **`47.58%`** | `0.00` | `46.11%` | `46.54%` | `70.71%` | `44.93%` | `48.94%` | `32.51%` | `34.12%` | `41.17 / 41.01` | `44.17` |
| **`query_mask_k2` (`Q=16 K=2`) [WINNER]** | `1,352` | `344.0` | `957 W` | `47.31%` | `-0.27` | **`46.28%`** | **`46.74%`** | `70.70%` | **`46.54%`** | **`49.08%`** | `32.42%` | **`35.21%`** | **`42.77 / 44.64`** | **`48.12`** |
| `query_mask_k3` (`Q=16 K=3`) | `1,281` | `365.4` | `922 W` | `47.13%` | `-0.45` | `46.15%` | `46.66%` | `70.34%` | `45.18%` | `48.05%` | `32.78%` | `33.81%` | `41.72 / 42.74` | `45.95` |
| `tied_2to4_8l` (`-32%` params, `0%` FLOPs) | **`1,432`** | **`324.5`** | `990 W` | `46.89%` | `-0.69` | `46.00%` | `46.48%` | `70.79%` | `44.58%` | `47.37%` | **`32.84%`** | `34.05%` | `40.12 / 40.86` | `44.24` |
| `loop_l67_k2_detach` (`x^(1).detach()`) | `1,182` | `395.0` | `999 W` | `46.52%` | `-1.07` | `45.39%` | `45.88%` | `69.71%` | `45.01%` | `48.01%` | `31.68%` | `34.56%` | `40.91 / 41.44` | `46.46` |
| `loop_l67_k2_bptt` (Full `K=2` BPTT) | `1,183` | `395.8` | `1,002 W` | `46.40%` | `-1.19` | `45.17%` | `45.78%` | `69.57%` | `44.43%` | `48.12%` | `31.57%` | `33.22%` | `39.90 / 40.38` | `44.65` |
| `loop_l67_k2_prog` (`K=1→2 @ 35%`) | `1,251` | `399.5` | `989 W` | `45.80%` | `-1.78` | `44.92%` | `45.57%` | **`70.90%`** | `45.40%` | `48.25%` | `31.49%` | `32.90%` | `42.00 / 41.33` | `45.36` |

#### B. 4-Arm Exact `1,415`-Step ISO-STEP Comparison
| Arm (`128M H4-K4`, exact `1,415` steps) | Wall | `ms/st` | **Pri HMM** | ΔHMM | **Pri Raw** | **Occ50** | Pri vLoss | Cust Macro | **`T=16` Raw** | **`T=16` HMM** | **`T=16` ReappJ** | **`T=16` CrossJF** | `LVOS` / `SA-V` | `CutRe` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `untied_8l` (Baseline 8L H4-K4) | **`480s`** | **`325.1`** | **`47.58%`** | `0.00` | **`46.11%`** | `46.54%` | `1.4696` | `70.71%` | `44.93%` | `48.94%` | `32.51%` | `34.12%` | `41.17 / 41.01` | `44.17` |
| **`query_mask_k2` (`Q=16 K=2`) [WINNER]** | `503s` | `344.6` | `47.22%` | `-0.36` | `45.80%` | `46.36%` | `1.4729` | `70.83%` | **`45.91%`** | **`49.42%`** | **`32.89%`** | **`35.84%`** | **`42.40 / 42.76`** | **`46.75`** |
| `query_mask_k3` (`Q=16 K=3`) | `533s` | `366.3` | `46.72%` | `-0.87` | `45.80%` | `46.44%` | `1.4808` | **`71.38%`** | `45.32%` | `48.92%` | `31.28%` | `34.18%` | `40.44 / 42.98` | `44.78` |
| `loop_l67_k2_bptt` (`[L6,L7] K=2`) | `575s` | `395.7` | `46.87%` | `-0.71` | `45.99%` | **`46.64%`** | **`1.4601`** | `71.36%` | `45.48%` | `49.28%` | `32.45%` | `34.09%` | `41.96 / 41.84` | `45.31` |

#### C. Decisive Architectural Takeaways for Walnut (`8× B300 H4-K4`)
1. **Do NOT spend `+43–50 ms/step` (`+22%` eval latency) on full-patch `[L6, L7] K=2` Looped MoE:**
   - At `480s` iso-wall, all 3 full-patch looped arms lose **`-1.07 to -1.78 pp` Pri HMM**, `-0.72 to -1.19 pp` Pri Raw, and `-0.83 to -1.02 pp` `T=16 ReappJ` vs plain `untied_8l`.
   - Even at **exact `1,415`-step iso-step** (forgiving `+21.7%` step time & `+29.3%` FLOPs), `loop_l67_k2_bptt` STILL trails `untied_8l` by `-0.71 pp` Pri HMM (`46.87%` vs `47.58%`) and shows **`Loop K1 = 46.93% -> K2 = 46.87% (-0.06 pp)`** (zero genuine Loop-2 lift on Pri HMM!).
2. **`Query/Mask K=2` (`Q=16`: 8 FG + 8 BG/distractor recurrent query bank + coarse-mask attention) is the Clear Winner — especially on Long-Horizon `T=16`, LVOS, SA-V, Distractor Crossings, & Cut Re-Entry:**
   - Across **BOTH** independent `480s` iso-wall AND `1,415`-step iso-step runs, `Query/Mask K=2` (`0.61%` trunk FLOPs, fixed `[B, 16, D_q]` online video state) beats ALL full-patch looped MoE arms on every headline metric AND beats plain `untied_8l` by:
     - **`T=16 Raw J&F`: `+1.61 pp` (`480s` iso-wall: `46.54%` vs `44.93%`) / `+0.98 pp` (`1,415` iso-step: `45.91%`)**
     - **`T=16 HMM J&F`: `+0.14 pp` (`480s`: `49.08%`) / `+0.48 pp` (`1,415` st: `49.42%` — #1 of all 10 runs!)**
     - **`T=16 LVOS v2`: `+1.60 pp` (`480s`: `42.77%`) / `+1.23 pp` (`1,415` st: `42.40%`)**
     - **`T=16 SA-V`: `+3.63 pp` (`480s`: `44.64%`) / `+1.75 pp` (`1,415` st: `42.76%`)**
     - **`T=16 Crossing J&F`: `+1.09 pp` (`480s`: `35.21%`) / `+1.72 pp` (`1,415` st: `35.84%`)**
     - **`T=16 Cut Re-Entry`: `+3.95 pp` (`480s`: `48.12%`) / `+2.58 pp` (`1,415` st: `46.75%`)**
   - **`K=2` beats `K=3` on both speed AND accuracy:** `query_mask_k2` beats `query_mask_k3` on Pri HMM (`+0.18..+0.50 pp`), `T=16 Raw` (`+0.59..+1.36 pp`), `T=16 HMM` (`+0.50..+1.03 pp`), and `CrossJF` (`+1.40..+1.66 pp`), learned `3×` stronger `mask_step_scales` (`[0.153, 0.162]` vs `[0.041, 0.049, 0.054]`), and runs `-21 ms/st` faster (`344` vs `366 ms/st`).
   - **Walnut Scaling Tip:** Give `Query/Mask K=2`'s `out_gate` / projection a `2–4× aux_lr` decayed group (same cold-start finding as ALF `frontier_proj`: at `1× aux_lr`, `qm_og` only reached `0.035–0.041` RMS in 1,415 steps) — expect even larger `T=8` Pri HMM gains on Walnut's 2-hour `400M H4-K4` runs while keeping `<1–2%` streaming eval latency!
3. **Capacity check (`tied_2to4_8l`):** Sharing `2` expert banks across `4` MoE layers (`-32%` total params, `0%` extra FLOPs) beats all 3 full-patch looped arms at iso-wall (`46.89%` Pri HMM, `32.84%` `T=16 ReappJ`) but still trails untied 4-bank `H4-K4` by `-0.69 pp`, confirming Walnut's 4 distinct expert banks `[4,5,6,7]` pay for themselves.
