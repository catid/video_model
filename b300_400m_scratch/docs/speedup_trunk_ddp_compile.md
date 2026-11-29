# B300 Trunk, Regional `torch.compile`, DDP/NVLink, Micro-Batch & Calibration Speedup Blueprint

> **Author:** `sys-perf-architect` (100% CPU-only static audit & live telemetry dissection — zero GPU runs, zero edits to `src/` or `scripts/`)  
> **Hardware:** 8× NVIDIA B300 SXM6 AC (`sm_103`, `268.6 GiB` HBM3e, NVLink 5 `NV18` `1,800 GB/s` bidir, `148` SMs, `torch 2.15.0+cu132`, `triton 3.9.0`, `cuDNN 9.26`, `NCCL 2.30.7`, `NCCL_NVLS_ENABLE=0`)  
> **Baseline Dissected:** `results_vos/gen6c_full/gen6c_1_gdn2_v2_hybv2` (`corrgdn2_v2_2048_l8`, `396.59M` params, `48/48` MXFP8, `mbs=4`, `384²@0.40 → 512²@0.60`, `FP8→BF16` final `10%` cooldown, `bucket_cap_mb=64`, `static_graph=True`)

---

## Executive Summary & Live Telemetry Dissection (`gen6c_1_gdn2_v2_hybv2`)

### 1. Where Every Millisecond & Second Actually Went in `gen6c_1` (`2,779` steps, `574.17 s` wall, `54.96 GB` = `20.4%` HBM)

Dissecting `gen6c_1_gdn2_v2_hybv2/metrics.jsonl`, `summary.json`, and `calibration_cache.json` alongside `gen6c_2` and `gen6c_tune` (`t6c_0..8`) exposes **five high-ROI systems bottlenecks**:

| Phase / Regime (`gen6c_1`) | `step_total` (`p50`) | `data_ms` | `fwd_ms` | `bwd+ar` (`bwd/fwd`) | `opt_total` (`dec / app / syn / aux / st`) | `ema_ms` | Unacct (`zclip`/sync) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Blended `timing_summary` (mean)** | `192.01 ms` (`207.5`) | `0.92` | `60.35` | `119.42` (`1.98×`) | `7.29` (`2.04 / 0.78 / 2.51 / 1.22 / 0.68`) | `2.57` | `1.46 ms` |
| **Stage 1: `384² MXFP8` (st 30–1100)** | **`158.84 ms`** (`156.5`) | `0.00` | `42.35` | **`102.39`** (**`2.42×`!!**) | **`9.92`** (`1.50 / 0.66 /` **`6.31`** `/ 0.87 / 0.54`) | `2.45` | `1.73 ms` |
| **Stage 2: `512² MXFP8` (st 1130–2490)** | **`200.39 ms`** (`200.3`) | `0.00` | `70.81` | **`120.53`** (`1.70×`) | `5.61` (`1.55 / 0.67 / 1.47 / 1.30 / 0.55`) | `2.48` | `0.95 ms` |
| **Stage 2: `512² BF16 cd` (st 2520–2779)** | **`209.10 ms`** (`209.1`) | `0.00` | `70.98` | **`128.92`** (`1.82×`) | `5.73` (`1.62 / 0.70 / 1.50 / 1.28 / 0.57`) | `2.51` | `0.96 ms` |
| **Step 1 Cold Startup (`gen6c_1` / `_calib_512`)** | **`25.1 s` / `41.0 s`** | **`6.9 s` / `13.4 s`** | **`15.6 s` / `16.6 s`** | `2.2 s` / `5.1 s` | `0.4 s` / `5.6 s` | `1.6 ms` | Steps 2–10 add `+15.8 s` / `+25.6 s`! |

**Five Headline Surprises Exposed by Live Telemetry:**
1. **BRAND-NEW DISCOVERY — `corrgdn2_v2` Stage-1 (`384²`) `+24 ms` `bwd+ar` & `+5 ms` `opt_sync` Anomaly:**
   - At `512²`, `corrgdn2_v2` (`201.9 ms`) is **`10.8 ms` FASTER** than `corr4d_v2_nos8` (`t6c_1`: `213.0 ms`).
   - **At `384²`, `corrgdn2_v2` (`157.5–158.9 ms`, `bwd p10/p50/p90 = 94/100/112 ms`, `syn = 6.33 ms`) is `+26.4 ms` SLOWER than `corr4d_v2_nos8` (`t6c_1`: `131.1 ms`, `bwd = 75/78/82 ms`, `syn = 0.66 ms`)** — even though `corrgdn2_v2` has faster `fwd` (`42.3` vs `43.1 ms`)! Both anomalies vanish **instantly** at step `1112` (`512²`). Fixing this anomaly alone recovers **`-20 to -26 ms/st` on Stage 1 (`-8 to -10.5 ms/st` blended = `+140–180` free steps in `600 s`)**!
2. **Calibration Budget Theft (`-25.8 s` = `-128` Lost Steps per `600 s` Run) + `3.5 min`/Config Calib Tax:**
   - `_calib_512` (`115 s` wall) + `_calib_384` (`93 s` wall) burned **`208 s` (`3m28s`)** before `gen6c_1` even started (`~15–17 min` wasted per 5-run wave!).
   - Worse, cold `_calib_512` measured `warmup_overhead_s = 66.65 s` (polluted by `13.4 s` cold OS page-cache `data_ms` + `5.6 s` cold `opt` + `25.6 s` CG capture), so `run_vos_study.py` deducted `72.15 s` — while the warm `gen6c_1` run only spent `40.6 s` warmup + `2.1 s` switch (`42.7 s`), finishing at **`574.2 s` instead of `598 s`** and throwing away **`25.8 s` (`+128` free 8-GPU steps, `+4.6%` training!)**.
3. **Unexploited Regional `torch.compile(mode="default", dynamic=False)` on Pure-PyTorch High-Res & Loss Regions (`-12 to -20 ms/st`, `-4 to -8 GB` VRAM):**
   - `RMSNorm`, `add_norm`, `_relu2`, `HyenaND3D`, `GDN2`, `QK-Norm+RoPE`, `AnchorCV2`, `Local4DCorr`, `SobelS2`, `ConvexUp2x`, and `MXFP8` are **already Triton-fused** (`src/second_opt/model.py`, `corr_kernels.py`, `gdn2.py`, `fp8_linear.py`).
   - However, **`stem`, `patch_embed`, `corr_enc`, `anchor_tok`, `mid_corr_block` glue, `decoder` (`SimpleFPNSkipDecoderV2`), `VOSLoss` (`~35` eager ops on `8.4M` pixels!), `gdn2` gate/salience prologue, and `resize_vos_batch_gpu`** all run **100% eager** (`compile_conv_heads=False` since Gen 3!), costing **`~42–50 ms/st`**. Compiling ONLY those pure-PyTorch regions gives `-12 to -20 ms/st` with **zero FP8-cooldown recompile risk**.
4. **`MXFP8` Saves Only `0.17 ms` in Forward (`70.81` vs `70.98 ms`) and `8.39 ms` in Backward (`120.53` vs `128.92 ms`) at `mbs=4`:**
   - Unfused `x_2d` + `weight` dual-axis MXFP8 quantizers (`96` Triton launches, `~18.5 GB` traffic) consume nearly all `~9.1 ms` of forward Tensor Core speedup at `mbs=4` (directly motivating `@mixer-researcher`'s fused `ReLU²+MXFP8` / `RMSNorm+MXFP8` kernels and explaining why `mbs=6/8` amortizes weight quantization).
5. **DDP Buckets Are Too Small (`bucket_cap_mb=64` → `27` buckets of `31.5 MB` BF16) + `22` `1×1` Convs Trigger `reducer.cpp:337` Grad Copies:**
   - Raising `bucket_cap_mb` `64 → 128/256` cuts NCCL launches `27 → 14/8` (`-1.5 to -2.5 ms/st`, zero tail exposure on NV18 `450 GB/s`!). Fixing `enable_channels_last_conv` for `1×1` convs eliminates `22` grad-stride mismatch copies (`-0.2 to -0.5 ms/st`), and keeping `[R+L]` concatenated across consecutive `G-A-A` blocks eliminates `4 × 134 MB` `torch.cat` copies (`-0.8 to -1.5 ms/st`).

### 2. Ranked Master Priority Table (`sys-perf-architect` Scope)

| Rank | Optimization | Exact File / Lines | Est. LOC | Per-Step Savings (`512²` / Blended) | Wall-Clock / Budget Gain (`600 s`) | Risk |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **P0-1** | **Surgical Regional `torch.compile(mode="default", dynamic=False)`** (`stem`, `patch_embed`, `corr_enc`, `anchor_tok`, `mid_corr_block`, `decoder`, **`VOSLoss`**, `gdn2` prologue) + `accumulated_cache_size_limit=512` + val cache snapshot/restore | `models.py:3345`, `train_vos.py:1321,2396-2407,2532`, `gdn2.py:1416-1439` | `~55 LOC` | **`-12.0 to -20.0 ms`** (`-4..8 GB` VRAM) | **`+190 to +320` steps** (`+6.8–11.5%`) | Low (zero FP8-cooldown recompile!) |
| **P0-2** | **Self-Calibrating `600 s` Runs + Non-Timing Cache Key Filter + Pre-Barrier Prefetch Warmup** | `run_vos_study.py:1136-1190,1289-1490`, `train_vos.py:2955-2965,3348-3395` | `~90 LOC` | `0 ms/st` (pure budget & turnaround!) | **`+128` FREE steps (`+25.8 s` recovered!) + `-15 min`/wave calib eliminated!** | Very Low |
| **P0-3** | **Diagnose & Fix `corrgdn2_v2` Stage-1 (`384²`) `+24 ms` `bwd+ar` & `+5 ms` `opt_sync` Anomaly** | `gdn2.py:668-686,1435-1491`, `data.py:1734-1804`, `train_vos.py:2415` | Diagnostic + `~20 LOC` | **`-20 to -26 ms @ 384²`** (**`-8.0 to -10.5 ms` blended!**) | **`+140 to +180` steps** (`+5–6.5%`) | Low (30s GPU-0 + 8-GPU bisect first) |
| **P1-1** | **DDP `bucket_cap_mb=128` (or `256`) + `1×1` Conv `channels_last` Fix** (eliminates `reducer.cpp:337`!) + NVLS `2.30.7` re-check | `train_vos.py:1993,2415-2429`, `models.py:3337`, `run_vos_study.py:1230` | `~10 LOC` | **`-1.7 to -3.0 ms`** (extra `-1.0 ms` if NVLS works) | **`+25 to +45` steps** | Zero |
| **P1-2** | **Fuse Consecutive `G-A-A` Register Concat** (`blocks[1..3]` & `blocks[5..7]` stay flat `[B, R+L, C]`) | `models.py:2576-2596,8168-8240` | `~25 LOC` | **`-0.8 to -1.5 ms`** (`-0.54 GB` VRAM) | **`+12 to +22` steps** | Zero |
| **P2-1** | **Micro-Batch Policy: Keep `mbs=4` for `600 s` Training (A/B `mbs=6` only if `+1.22×` LR wins); Use `val_batch_size=12..16` for Eval** | `specs/*.json`, `train_vos.py:2047` | `~2 LOC` | `+5.5%` cl/s (`mbs=6`), `-29%` opt steps | `mbs=4` wins J&F; **`val_batch_size=12` cuts Dual-Val `1.6–2.0×`** | Zero |

> **Combined Realistic `corrgdn2_v2` Impact (before `@mixer-researcher`'s fused `ReLU²+MXFP8` & `@opt-explore`'s `opt_ms` cuts!):**
> - Blended step time drops from **`192.0 ms` → `~158–168 ms`** (`512²`: `200.4 ms` → **`~177–186 ms`**; `384²`: `158.9 ms` → **`~122–130 ms`**).
> - Combined with recovering the lost `25.8 s` calibration margin, `600.0 s` steps rise from **`2,779` → `~3,300–3,550` steps (`+19% to +28%` MORE 8-GPU STEPS!)**, while cutting per-wave wall-clock turnaround by **`~15 minutes`**!

---

## §1. Surgical Regional `torch.compile(mode="default", dynamic=False)` + Pure-PyTorch Trunk Cleanups (P0-1, P1-2)

### 1.1 Honest Grounding: Why Our Gain Is `-12 to -20 ms` (`+7–11%`), Not `+42–48%` (`#561`)

The parallel Blackwell swarm (`#561`) achieved `+42–48%` throughput and `-25..35 GB` VRAM from regional `torch.compile(mode="default")` because their baseline ran **eager PyTorch `RMSNorm`, eager `ReLU²`/`SwiGLU`, eager RoPE, eager stem/decoder, and eager loss**. By contrast, our codebase (`src/second_opt/model.py:59,111,382`, `corr_kernels.py`, `gdn2.py`, `hyena_nd.py`, `attention_3d.py`, `fp8_linear.py`) **already has hand-written `@torch.library.custom_op` Triton kernels** for:
- `RMSNorm` (`_rmsnorm_fwd_kernel`) and fused residual `RMSNorm.add_norm` (`_add_rmsnorm_fwd_kernel`),
- `_relu2` (`_relu2_fwd_kernel` / `_relu2_bwd_kernel`) and `_swiglu`,
- `HyenaND3D`, `FrameChunkGatedDeltaNet2`, `QK-Norm + 3D-RoPE`, `AllPairsAnchorCostVolumeV2`, `Local4DCorr`, `SobelBoundaryConvexUpsample2x`, and `MXFP8` swizzled quantizers!

**Critical Compiler Consequence for `VOSHybridBlock` / `VOSMLP`:**
- Inside `VOSMLP.forward` (`models.py:2270-2274`): `self.w2(_relu2(self.w1(x)))` calls `_MXFP8LinearFn` (`_mxfp8_quant_swizzled_v2` custom_op + `F.scaled_mm`) → `_relu2_fwd_op` (custom_op) → `_MXFP8LinearFn` (custom_op). Because `@torch.library.custom_op` nodes are **opaque to Inductor fusion**, compiling `VOSMLP` alone CANNOT fuse `_relu2` into `w1` or `w2` (`~0.5–1.0 ms` max launch cleanup across 8 blocks — true fusion across `w1 → relu2 → mxfp8_quant` requires `@mixer-researcher`'s custom Triton kernel!).
- Furthermore, wrapping full `VOSHybridBlock` creates an unnecessary **step-2500 BF16-cooldown recompile risk**: `FP8Linear._can_use_fp8()` (`fp8_linear.py:771`) guards on `self.fp8_enabled`, which flips `True → False` at `progress = 0.90` (`train_vos.py:2985`), triggering an Inductor recompile across all 8 blocks mid-cooldown!
- **Verdict:** Keep `VOSHybridBlock` (`HyenaND`, `GDN2`, `FA3D`, `FP8Linear`, `RMSNorm`, `_relu2`) **eager** (except `gdn2`'s tiny pure-PyTorch gate+salience prologue!), and compile **100% of the pure-PyTorch high-res conv, decoder, correlation glue, and loss regions** — zero FP8 cooldown recompile risk, `< 15 s` cold compile (`< 2 s` cached on disk)!

### 1.2 Exact Target Regions & Estimated Savings (`corrgdn2_v2_2048_l8`, `mbs=4`, `512²`)

| Target Region (`file:lines`) | Invoked Method (Compile Wrapper Target!) | Pure-PyTorch Eager Ops Fused by Inductor | Custom Ops Inside (All `register_fake`-Verified!) | Est. Savings (`ms/st`) | Est. VRAM Saved |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **1. `VOSLoss` (`criterion`)** (`metrics.py`, `train_vos.py:2532`) | `criterion.forward` (`__call__`) | **`~35` eager ops on `(4,8,1,512,512)` = `8.4M` px**: `BCE + Focal + Dice + Lovasz Pool-2 + Sobel boundary + BoundaryTversky + EmptyMaxLogit + JointEmpty` fused into `2–3` Triton kernels! | None (100% pure PyTorch!) | **`-4.0 to -7.5 ms`** | **`-1.5 to -2.5 GB`** |
| **2. `HighResBoundaryStem` (`stem`)** (`models.py:2276-2311`) | `self.stem` (`__call__`) | `256²` & `128²` `ConvGNAct` + `ConvNeXtBlock2D` (`GroupNorm+GELU`, `DWConv` epilogue, residual add, `prompt_s4` + `zeros_like/cat`) | None (100% cuDNN + PyTorch!) | **`-2.5 to -4.0 ms`** | **`-0.8 to -1.5 GB`** |
| **3. `SimpleFPNSkipDecoderV2` (`decoder`)** (`models.py:3100-3284`) | `self.decoder` (`__call__`) | `4× tap_proj + permute + add`, `up16_8`, `s4_prompt_skip`, `128² fuse_s4`, **`256² fuse_s2`** (`interpolate + cat + GN + GELU + ConvNeXt`), `occ_head`, `aux_heads`, `s2_convex_up` conv/GN/GELU glue | `sobel_edges_s2_v1`, `convex_up2x_v1` (both `custom_op + register_fake`!) | **`-3.5 to -5.5 ms`** | **`-1.2 to -2.5 GB`** |
| **4. `corr_enc` + `patch_embed` + `anchor_tok` + `mid_corr_block`** (`models.py:2313,8005,8027,7915`) | Each module's `__call__` | `128²→64²→32²` `ConvGNAct/ConvNeXt`, `rgb_proj + permute + prompt_proj`, anchor pooling, mid-trunk norm/proj/cat glue | `anchor_cv_v3`, `local_4d_corr_v1` (both `custom_op + register_fake`!) | **`-1.5 to -2.2 ms`** | `-0.4 to -0.8 GB` |
| **5. `gdn2` gate+salience prologue + `resize_vos_batch_gpu`** (`gdn2.py:1416-1439`, `train_vos.py:499`) | `_compute_gates_and_salience`, `resize_vos_batch_gpu` | Fuses `x_pool`, `gate_down/up`, `sigmoid/sqrt/vis_proj`, `softmax + sqrt(pi)` (eliminates `4.2 MB` FP32 `pi` temp!); fuses `384²` mask `avg+max+where` | None | **`-0.5 to -0.8 ms`** | `-0.1 to -0.3 GB` |
| **Total Regional `torch.compile`** | — | **Zero trunk FP8 / Hyena / FA3 / GDN2 custom-op friction!** | 100% fake-tensor verified | **`-12.0 to -20.0 ms`** | **`-4.0 to -7.6 GB`** |

### 1.3 Mandatory Production Safety Checklist (Folding `#561` Parallel Swarm Lessons!)

1. **Wrap the EXACT invoked method / submodule (`models.py:3345`):**
   - Expand `BaseVOSModel.compile_regions()` (`models.py:3345-3350`) from `("stem", "enc2d", "compressor", "decoder", "corr_enc")` to **`("stem", "patch_embed", "anchor_tok", "enc2d", "compressor", "corr_enc", "mid_corr_block", "decoder")`** (every caller in `CorrHyena4DV2.forward` invokes `self.<attr>(...)` via `__call__` — verified!).
   - In `train_vos.py:2532` (when `--compile-conv-heads` / `--compile-regions` is enabled), compile `criterion = torch.compile(criterion, mode=args.compile_mode, dynamic=False)` — **note:** keep dynamic scalar weights (`aux_weight`, `corr_aux_weight`, `ohem_top_frac`, `empty_max_logit_weight`) passed as **0-D GPU tensors** (or module tensor buffers updated via `.fill_()` instead of Python floats!) so cosine/linear loss-weight annealing (`train_vos.py:3008-3067`) NEVER triggers a Dynamo guard failure every step!! *(CRITICAL CATCH: right now `criterion.aux_weight = cur_aux_w` mutates a Python float every step — under `torch.compile(criterion)`, mutating a Python float attribute every step would trigger `cache_size_limit` recompilation on steps `1..64` unless stored in a `0-D` `register_buffer` updated via `.fill_()`!)*
2. **Dynamo Cache Config (`train_vos.py:2397-2401`):**
   - Set `torch._dynamo.config.optimize_ddp = False` (required with `static_graph=True`), `cache_size_limit = 64`, **AND `accumulated_cache_size_limit = 512`** (missing today!).
   - Set `TORCHINDUCTOR_CACHE_DIR=/home/catid/second/.cache/inductor_v2` and `TORCHINDUCTOR_FX_GRAPH_CACHE=1`.
3. **Variable-Resolution Eval Safety (`train_vos.py:1321` + Dynamic Cache Snapshot/Restore):**
   - `evaluate_vos_validation()` ALREADY wraps eval in `torch.compiler.set_stance("force_eager")` (`train_vos.py:1321`) — verified!
   - **Missing today:** Add a `12`-line context manager around `evaluate_vos_validation` to **snapshot and restore dynamic resolution dict caches** (`_rope_tables` in `attention_3d.py`/`gdn2.py`, `_grid_cache` / `_causal_mask_cache` / `_rope_cache` in `models.py`, and `_DFT_CACHE` / `_SPATIAL_2D_DFT_CACHE` in `hyena_nd.py`) so variable-aspect Dual-Val (`598 + 1,285` clips) never bloats caches or mutates dict state across mid-training evals!
4. **Verified Clean Audits:**
   - **Zero `.item()` calls** anywhere in `models.py`, `gdn2.py`, `hyena_nd.py`, `attention_3d.py`, `corr_kernels.py`, or `fp8_linear.py` (CPU grep verified!).
   - **Strict Guard (`#561`):** Never replace `src/second_opt/model.py`'s Triton `RMSNorm` with `QuACK` (`use_quack=True` causes 8+ min CuTe DSL JIT hangs on variable-aspect val!).
5. **Zero-Risk Pure-PyTorch Trunk Cleanup (P1-2, `~25 LOC`, `-0.8 to -1.5 ms/st`, `-0.54 GB` VRAM):**
   - In `CorrHyena4DV2` (`models.py:2578-2595, 8168-8240`), `VOSHybridBlock.forward` runs `x_cat = torch.cat([registers, x.reshape(B, L, C)], dim=1)` (`134.3 MB` copy!) on **EVERY `G` and `A` block (`6×` per forward pass!)**, then immediately slices `out_cat[:, R:]` and `out_cat[:, :R]`!
   - In `corrgdn2_v2` (`H - G - A - A - H - G - A - A`), keeping `x_cat [B, R + L, C]` flat across consecutive non-`H` runs (`blocks[1..3]` and `blocks[5..7]`) eliminates **`4` of the `6` full `134.3 MB` `torch.cat` copies** (`2.15 GB` fwd+bwd HBM traffic eliminated!).

---

## §2. Micro-Batch `mbs=6` / `mbs=8` Scaling on `268.6 GiB` B300 (P2-1)

### 2.1 Exact Arithmetic, HBM & Step-Count Tradeoff (`corrgdn2_v2_2048_l8`, 8× B300)

At `mbs=4`, `gen6c_1` uses only **`54.96 GB` (`20.4%` of `268.6 GiB` HBM3e)**: `~9.5 GB` fixed (FP32 master params `1.59 GB`, FP32 DDP grad buckets `1.59 GB`, sharded `NorOKLS/NorMuon` + `aux` states `~1.5 GB`, `3×` FP32 Power-EMA shadows `4.76 GB`) + `~45.5 GB` activations (`11.4 GB/clip` at `512²`, `6.35 GB/clip` at `384²`).

Fixed `O(1)` per-step costs independent of `mbs` at `512²` total **`~23 ms`** (`opt 5.61 ms` + `ema 2.48 ms` + `zclip/gap 0.95 ms` + `48×` MXFP8 weight dual-axis quant `~0.8 ms` + exposed DDP/launch `~4 ms` + Python/micro-kernel dispatch `~9 ms`), leaving `~177.4 ms` (`44.35 ms/clip`) scaling linearly with `mbs` (with `~1.5%–2.8%` GEMM/SM efficiency gain from larger `M`: `32,800 → 49,200 → 65,600`, validated directly against our historical B300 `results_vos/shape_perf_profiles.json` where `mbs=4 → 8` yielded `+3.2%` `cl/s` on `iso_ws_2048_l8`, `+4.9%` on `iso_bal_1408_all_fa`, and `+9.4%` on `pyra_hhaa`):

| `mbs` (`B_global` / Frames) | `512²` Step Time (`cl/s`) | Clean Blended `384@0.40` (`cl/s`) | Throughput Gain vs `mbs=4` | **`600 s` Optimizer Steps** (560s steady) | **`600 s` Clips Seen** | Peak VRAM (`%` B300 HBM) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mbs = 4`** (`32` cl / `256` fr) | `200.4 ms` (`159.7 cl/s`) | `171.9 ms` (`186.1 cl/s`) | `1.000×` (baseline) | **`3,257` steps** (`2,779` w/ current S1/calib) | `104,224` (`88,928` cur) | `55.1 GB` (`20.5%`) |
| **`mbs = 6`** (`48` cl / `384` fr) | `285.1 ms` (`168.4 cl/s`) | `243.2 ms` (`197.4 cl/s`) | **`+5.5%` (`+6.1%` blend)** | **`2,302` steps (`-29.3%`!)** | `110,496` (`+6.0%`) | `77.9 GB` (`29.0%`) |
| **`mbs = 8`** (`64` cl / `512` fr) | `367.9 ms` (`174.0 cl/s`) | `312.9 ms` (`204.6 cl/s`) | **`+9.0%` (`+9.9%` blend)** | **`1,789` steps (`-45.1%`!)** | `114,496` (`+9.9%`) | `100.7 GB` (`37.5%`) |
| **`mbs = 12`** (`96` cl / `768` fr) | `531.3 ms` (`180.7 cl/s`) | `450.4 ms` (`213.1 cl/s`) | `+13.2%` (`+14.5%` blend) | `1,243` steps (`-61.8%`!) | `119,328` (`+14.5%`) | `146.3 GB` (`54.5%`) |

### 2.2 Clear Systems Verdict on `mbs`

1. **DO NOT switch `600 s` training to `mbs=8`!** At `mbs=4`, global batch is ALREADY `32` clips = `256` frames = `262,144` patch tokens/step (`16.8M` `512²` pixels/step) on a `47,310`-clip dataset (`~1.9` epochs in `600 s`). Doubling `mbs=4 → 8` buys only **`+9.0%` clips/s** while throwing away **`-45.1%` of `NorOKLS`/`NorMuon` optimizer steps** (`3,257 → 1,789` steps — far fewer curvature refreshes and gradient updates in `600 s`, historically costing `-1.0 to -2.5 pp` J&F in iso-time regimes!).
2. **`mbs=6` (`B_global=48`, `78 GB` VRAM) Is the ONLY Worthwhile Training A/B:** Buys `+5.5%–6.1%` more clips/s (and raises `384²` MXFP8 `M` from `18,464` to `27,696` and `512²` `M` to `49,200`) at a milder `-29.3%` step reduction. Test ONLY as a single `120 s` A/B with `sqrt(1.5) = 1.225×` LR scaling (`lr=0.0367, mlp_lr=1.65e-3, aux_lr=1.10e-3`); keep `mbs=4` unless `mbs=6` wins outright at iso-time!
3. **THE RIGHT WAY to Spend Our Idle `213 GiB` B300 HBM3e:**
   - **Training:** Keep **`mbs=4` and grow temporal horizon `T=8 → T=12/16`** (`~110 GB` = `41%` HBM at `mbs=4, T=16`!) — gives richer long-horizon occlusion/reappearance supervision without slashing optimizer steps!
   - **Validation (`--val-batch-size 12` or `16`, `train_vos.py:2047`):** Currently `--val-batch-size 4` leaves `240+ GiB` completely idle during `598 + 1,285` Dual-Val! Raising `val_batch_size` to `12` or `16` has **zero accuracy or step-count downside** and cuts Dual-Val inference latency by **`~1.5–1.8×`** immediately!

---

## §3. DDP Bucketing, `gradient_as_bucket_view`, NVLink B300 Overlap & Urgent `384²` Anomaly (P0-3, P1-1)

### 3.1 Exact DDP Bucket Audit on `corrgdn2_v2_2048_l8` (`396.59M` Params)

`train_vos.py:2415-2429` configures `DDP(..., gradient_as_bucket_view=True, bucket_cap_mb=64, static_graph=True, broadcast_buffers=False)` + `ddp_default_hooks.bf16_compress_hook`.
- **CRITICAL SUBTLETY:** PyTorch DDP packs buckets using **FP32 parameter storage size** (`396.59M × 4B = 1,586.4 MB`), and `bf16_compress_hook` then halves each bucket's wire payload to BF16 (`793.2 MB` total).
- On `corrgdn2_v2_2048_l8`, every `w1`/`w2` matrix (`2048×7680`) is **`62.9 MB` FP32 (`31.5 MB` BF16)** — almost equal to `bucket_cap_mb=64`!

| `bucket_cap_mb` (FP32) | # DDP Buckets | Wire Size per Bucket (BF16 MB, reverse-param order) | Est. NCCL Launch Overhead (`~0.12 ms/bkt`) | Tail Bucket Wire Time (`NV18`, `450 GB/s`) | Verdict |
| :---: | :---: | :--- | :---: | :---: | :--- |
| `25` (PyTorch default) | `51` | `[0.5, 8.0, 31.5, 31.5, 8.4×4, ...]` | `~6.1 ms` | `0.04 ms` | Too fragmented |
| **`64` (current)** | **`27`** | **`[0.5, 8.0, 31.5, 31.5, 33.6, 31.5, 31.5, 33.6, ..., 12.0]`** | **`~3.24 ms`** | `0.05 ms` | Every MLP mat forces its own bucket (`27` small `31.5 MB` ARs!) |
| **`128` (Recommended)** | **`14`** | **`[0.5, 39.5, 65.0, 62.9, 65.0, ..., 45.5]`** | **`~1.68 ms`** | **`0.18 ms`** | **`-1.5 ms/st`**, `~1` bucket/block, `100%` overlapped! |
| **`256` (Test alongside `128`)** | **`8`** | **`[0.5, 104.5, 127.9, 128.4, 130.0, 127.9, 128.4, 45.5]`** | **`~0.96 ms`** | **`0.18 ms`** | **`-2.2 ms/st`**, `1` bucket per `2` blocks, tail still only `45.5 MB` (`0.18 ms` wire!) |

- **Total Ring Wire Budget (`NCCL_NVLS_ENABLE=0`, B300 `NV18` `1,800 GB/s` bidir):**
  - `793.2 MB × 2·(7/8) = 1.388 GB` ring traffic/GPU ÷ `450 GB/s` sustained NCCL ring busbw = **`3.08 ms` pure wire** (`+ ~0.9 ms` `bf16_compress_hook` FP32↔BF16 cast = **`~4.0 ms` total**). Against `120 ms` `512²` backward, **99% of wire time overlaps completely**, so the ONLY exposed DDP cost at `512²` is **per-bucket NCCL launch + stream-wait jitter (`27` buckets → `8–14` buckets saves `-1.5 to -2.5 ms/st`!)**.
- **Fix `reducer.cpp:337` Grad-Stride Mismatch Warning (`models.py:3337`, `1 LOC`, `-0.2 to -0.5 ms/st`):**
  - Live `gen6c_1/stdout.log` prints on **ALL 8 ranks**:
    `Warning: Grad strides do not match bucket view strides. grad.sizes()=[128,64,1,1], strides()=[64,1,64,64] vs bucket_view strides()=[64,1,1,1]`.
  - **Root cause:** `enable_channels_last_conv()` (`models.py:3337`) skips `1×1` convs (`kH == 1 and kW == 1` — **`22` convs, `4.45 MB` FP32** in `stem`/`decoder`/`corr_enc`!), leaving their weights NCHW while cuDNN outputs NHWC grads from upstream `3×3` convs — defeating `gradient_as_bucket_view=True` and forcing `22` extra grad copies/step!
  - **Fix:** Remove the `(sub.weight.shape[2] > 1 or sub.weight.shape[3] > 1)` filter at `models.py:3337` (or set `memory_format=torch.channels_last` for all 4D `Conv2d` weights in `stem`/`decoder`/`corr_enc`!).
- **Re-Test `NCCL_NVLS_ENABLE=1` on `NCCL 2.30.7 + CUDA 13.2` (10-second smoke test):**
  - `NCCL_NVLS_ENABLE=0` (`run_vos_study.py:1230`) was locked earlier to work around a Blackwell NVLS SHARP hang on an older NCCL build. On our current `NCCL 2.30.7 + CUDA 13.2`, a 15-step smoke test with `NCCL_NVLS_ENABLE=1` takes `15 s` — if stable, NVLS cuts ring overhead `1.75× → 1.0×` (`-0.8 to -1.5 ms/st` across DDP + ZeRO-1 `all_gather`). Keep `=0` as fallback if any hang appears!

### 3.2 URGENT Diagnostic: The `corrgdn2_v2` Stage-1 (`384²`) `+24 ms` `bwd+ar` & `+5 ms` `opt_sync` Anomaly (P0-3)

Live telemetry across **five independent runs** proves a massive, architecture-specific Stage-1 (`384²`) regression on `corrgdn2_v2` that disappears completely at `512²`:

| Run (Model / Opt / `gdn2.py` ver) | `S1 (384²)` `fwd` | `S1 (384²)` `bwd+ar` (`p10 / p50 / p90`) | `S1` `opt_sync` (`p50`) | `S2 (512²)` `fwd` | `S2 (512²)` `bwd+ar` (`p50`) | `S2` `opt_sync` (`p50`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `t6c_1` (`corr4d_v2_nos8` / `hyb_v3`) | `43.1 ms` | **`74.9 / 77.9 / 81.6 ms`** | **`0.66 ms`** | `73.9 ms` | `127.6 ms` | `0.92 ms` |
| `gen6c_1` (`corrgdn2_v2` / `hyb_v2` / retiled `gdn2`) | `42.3 ms` | **`94.1 / 99.8 / 111.5 ms`** (**`+21.9 ms`!**) | **`6.77 ms`** (**`10×`!**) | `70.8 ms` | **`120.7 ms`** (`-6.9 ms`!) | `1.46 ms` |
| `gen6c_2` (`corrgdn2_v2` / `hyb_v3` / retiled `gdn2`) | `42.5 ms` | **`85.5 / 91.1 / 105.9 ms`** (**`+13.2 ms`!**) | **`2.86 ms`** (**`4.3×`!**) | `70.9 ms` | **`121.0 ms`** (`-6.6 ms`!) | `0.68 ms` |
| `t6c_7` (`corrgdn2_v2` / `hyb_v3` / retiled `gdn2`) | `42.3 ms` | **`87.2 / 101.9 / 117.7 ms`** (**`+24.0 ms`!**) | **`4.63 ms`** (**`7.0×`!**) | `70.9 ms` | **`120.5 ms`** (`-7.1 ms`!) | `0.71 ms` |
| `g6b_9` (`corrgdn2_v3` / `hyb_v2` / **OLD `gdn2`**) | `47.1 ms` | `111.5 / 116.3 / 119.0 ms` (tight `7.5 ms` spread!) | **`1.39 ms`** (normal!) | `75.2 ms` | `140.9 ms` | `1.43 ms` |

**Why BOTH `bwd+ar` AND `opt_sync` Spike with `20–30 ms` Jitter ONLY at `384²` on Retiled `corrgdn2_v2`:**
- Notice `fwd` is rock-solid (`42.3 ± 0.2 ms`) while BOTH NCCL-synchronized phases (`bwd_allreduce_ms` and `opt_sync_ms`) jump wildly and **instantly return to tight `120.7 ms / 0.68 ms` the moment Stage 2 (`512²`) begins at step `1112`**!
- Two narrow candidate causes (testable in **30 seconds** right after Wave 1 finishes!):
  1. **Candidate A — `GDN2` `384²` (`N=576`, `576 % 128 == 64`) Backward Kernel / `static_graph` DDP Interaction:** Compare single-GPU (`GPU 0`, no DDP) `384²` vs `512²` backward timing of `corrgdn2_v2` vs `corr4d_v2_nos8` (`20` steps) — if single-GPU `corrgdn2_v2` `384²` `bwd` is `~74 ms` (fast!), then it is **100% 8-rank skew / DDP bucket stall**; if single-GPU `bwd` is `~95 ms`, then it is inside **`gdn2_out_norm_skip_v3_bwd` / `gdn2_qkv_prep_v2_bwd` / `k_w^T @ k_w` (`K=576`)**!
  2. **Candidate B — 8-Rank Straggler / Stream Overlap at `> 6.5 st/s` (`384²`) + `AsyncVOSBatchPrefetcher`:** Run 30 steps of `corrgdn2_v2` at `384²` with `--profile-allreduce-every 5` and log `data_ms`, `fwd_ms`, `bwd_ms` on **all 8 ranks** (`rank 0..7`) + `--synthetic-smoke` (eliminating disk/memmap!).
- **Payoff:** Fixing this single Stage-1 anomaly recovers **`-20 to -26 ms/st` at `384²` = `-8.0 to -10.5 ms/st` blended across `600 s` (`+140–180` FREE steps!)**.

---

## §4. Slashing Calibration Overhead (`3.5 min → 0 s`) & Recovering the Lost `+25.8 s` (`+128` Steps!) per `600 s` Run (P0-2)

### 4.1 Forensic Proof of Exact Wall-Clock Waste in `gen6c_full`

Measured directly from file timestamps and `summary.json` in `results_vos/gen6c_full/`:
- `gen6c_1` (`corrgdn2_v2` / `hyb_v2`): `_calib_512` (`115 s`) + `_calib_384` (`93 s`) = **`208 s` (`3m28s`) calibration** before training started!
- `gen6c_2` (`corrgdn2_v2` / `hyb_v3`): `_calib_512` (`103 s`) + `_calib_384` (`93 s`) = **`196 s` (`3m16s`) calibration** — **even though `gen6c_2` uses the exact same model and `211.2 vs 209.5 ms` step time!**
- **Per 5-run `600 s` wave:** `~15–17 minutes` of 8× B300 time is spent JUST spawning 10 redundant cold `torchrun` calibration jobs!
- **WORSE — Calibration Systematically Under-Allocates Steps on Warm `600 s` Runs:**
  - Cold `_calib_512` (`fa23e4`) suffered `step 1 = 41.0 s` (`data_ms = 13.4 s` cold OS page-cache fault! `fwd = 16.6 s`, `bwd = 5.1 s`, `opt = 5.6 s`) + `steps 2..10 = +25.6 s` → **`raw_warmup_s = 66.65 s`**. `run_vos_study.py:1433` added `switch = 5.50 s` → deducted **`72.15 s`** (`12.0%` of the entire `600 s` budget!!).
  - The actual `gen6c_1` run (warm OS page cache + warm Triton cache!) spent ONLY `step 1 = 25.1 s` (`data = 6.9 s`, `fwd = 15.6 s`, `bwd = 2.2 s`, `opt = 0.4 s`) + `steps 2..10 = +15.8 s` + actual `384→512` switch `2.08 s` = **`42.9 s`**!
  - **Result:** `gen6c_1` finished at **`574.17 s` instead of `598 s`**, leaving **`25.83 s` (`+128` FREE 8-GPU STEPS = `+4.6%` training!) completely unused!**

### 4.2 Four Concrete Zero-Risk Fixes (`run_vos_study.py` & `train_vos.py`)

#### Fix 4A (Immediate, `~10 LOC`, `5×` Fewer Calib Spawns): Strip Non-Timing Hyperparameters from `_calib_cache_key` (`run_vos_study.py:1136-1190`)
Currently `payload["opt_kw"] = spec.optimizer_kwargs` hashes `mlp_lr`, `mlp_wd`, `aux_conv_lr`, `aux_conv_wd`, `aux_corr_lr_scale`, `nesterov_alpha`, `mup_gamma`, `sketch_seed` — **NONE of which affect step time!** Stripping pure scalar LR/WD/alpha keys from `opt_kw` inside `_calib_cache_key` makes LR/WD/MARS/schedule sweeps (`gen6c_tune`, `gen6c_2` vs `gen6c_3`) hit the calibration cache on **90% of runs immediately**!

#### Fix 4B (`~15 LOC`, Cuts Step-1 Warmup `25–41 s → ~15 s` & Eliminates Cold `data_ms` Polluting Calibration): Pre-Barrier Prefetcher Warmup + Clean Cache Dirs
1. **In `train_vos.py:2956` (right BEFORE `dist.barrier()` and `seg_wall_start`):** Pull and discard (or pre-stage in `prefetcher._prefetched`) **1 warm batch** via `prefetcher._build_gpu_batch_async(block=True)` so cold OS page-cache faults + `_copy_stream` GPU-aug JIT (`6.9–17.8 s`!) happen BEFORE `seg_wall_start` (identical across all optimizers/models!).
2. **In `run_vos_study.py:1228` (`_make_ddp_env`):** Pin a clean `TRITON_CACHE_DIR=/home/catid/second/.cache/triton_b300` (currently `/home/catid/.triton/cache` holds **`155,779` files** and `/tmp/torchinductor_catid` holds **`461,876` files**, adding multi-second filesystem `stat()` latency on every 8-rank `torchrun` startup!).

#### Fix 4C (`~35 LOC`, Cuts Dual-Res Calib Wall Time `208 s → ~55 s`!): Single-Spawn Dual-Res Calibration Probe
Replace the two sequential `torchrun` spawns (`_calib_512` `25` steps + `_calib_384` `12` steps = `208 s`!) with **ONE single `torchrun` flag `--calib-dual-res 384,512`**:
- Runs `14` steps at `384²` (steps `1..6` warmup including `SuperBkt+CG` capture at steps 2 & 4; steps `7..14` measure exact `ms_s1`), then switches directly to `512²` inside the SAME process for `12` steps (measures **exact** `switch_overhead_s` — `2.1 s` instead of hardcoded `5.5 s`! — plus exact `ms_s2` on steps `17..26`)!
- Eliminates 100% of the second `torchrun` Python/NCCL/Triton/CG startup (**`-93 to -115 s` saved per unique config!**).

#### Fix 4D (BEST Long-Term Solution — `~45 LOC`, **`0 s` Calibration Spawns & `597.5 ± 1.5 s` Exact Budget Utilization!**): Self-Calibrating In-Loop `total_steps` Lock
Why spawn ANY separate `_calib_*` process for a `600.0 s` run when the training loop itself can lock exact `total_steps` on the fly with **100% smooth WSD decay**?!
- Launch every `600.0 s` run **directly** (`--self-calibrate-budget 600.0`, initial conservative `steps_est = 3,000`, `warmup_steps = 225` fixed):
  1. **Check 1 (at step `25`, `~4%` into Stage 1 `384²`):** Measure exact `actual_warmup_s` (`wall_clock_s(25) - 25 * ms_s1`) and exact `ms_s1`. Using a conservative `ms_s2 / ms_s1` prior (`1.38×`, or cached ratio if available), estimate preliminary `stage1_end_step` (`~40%` of steps).
  2. **Check 2 (at `stage1_end_step + 15`, i.e., `~42%` of budget — LONG BEFORE the `78%` WSD decay starts!):** Now Rank 0 knows the **EXACT** elapsed wall-clock `t_now`, the **EXACT** measured `ms_s2` (with live thermal steady-state!), and the **EXACT** remaining seconds `t_rem = 598.0 - t_now`!
  3. Rank 0 computes exact `remaining_steps = floor(t_rem / (ms_s2_eff / 1000.0))` (accounting for the final `10%` BF16 cooldown `+4.3%` step time: `ms_s2_eff = (0.83 * ms_s2 + 0.17 * 1.045 * ms_s2)`), sets `args.steps = step + remaining_steps`, and broadcasts 1 `int64` to ranks `1..7`!
- **Mathematical Guarantees:**
  - Zero disruption to LR warmup (`warmup_steps` already finished at `8%`!),
  - **100% exact, unbroken `22%` WSD decay** (decay doesn't even start until `78%`!),
  - **Zero `_calib_*` `torchrun` spawns (`-15 min` saved per 5-run wave!)**,
  - **Zero `+25.8 s` budget under-run (`597.5 ± 1.5 s` EVERY run → `+128` FREE steps on `gen6c_1`-style runs!)** and zero `620–666 s` overruns (like `gen5c_5/7/8`)!

---

## §5. Execution & Verification Sequence (Zero-Risk Rollout After Gen 6C Wave 1)

1. **Step 1 (`30 s` GPU-0 + 8-GPU Diagnostic):** Isolate the `corrgdn2_v2` Stage-1 (`384²`) `+24 ms` `bwd+ar` / `+5 ms` `opt_sync` anomaly (GPU-0 solo `384²` vs 8-GPU `--profile-allreduce-every 5 --synthetic-smoke`). Fix if kernel/bucket-side → **`-8 to -10.5 ms` blended**.
2. **Step 2 (`15 min` implementation + `25`-step 8-GPU smoke):** Land `P1-1` (`bucket_cap_mb=128/256` + `1×1` conv `channels_last` fix + `NCCL_NVLS_ENABLE=1` check) + `P1-2` (consecutive `G-A-A` register concat elimination) + `P0-1` (Surgical Regional `torch.compile` on `stem/patch_embed/anchor_tok/corr_enc/mid_corr_block/decoder/VOSLoss/gdn2-prologue` with `0-D` buffer loss weights, `accumulated_cache_size_limit=512`, and val dynamic-cache snapshot/restore) → verify `step_ms` drops `200.4 → ~177–186 ms` (`512²`), peak VRAM drops `55.0 → ~48–51 GB`, `train_loss` parity `±0.005`, and Dual-Val runs clean in `force_eager`!
3. **Step 3 (`15 min` implementation + CPU unit tests):** Land `P0-2` (strip non-timing keys from `_calib_cache_key`, pre-barrier prefetcher warmup, clean `TRITON_CACHE_DIR`, and `--self-calibrate-budget 600.0` in-loop step lock) → eliminates `~15 min`/wave calib overhead and recovers `+25.8 s` (`+128` free steps) per `600 s` run!
4. **Step 4 (Optional `120 s` A/B):** Test `mbs=6` (`1.225×` LR) vs `mbs=4` only after Steps 1–3 land; lock `--val-batch-size 12` immediately for `1.6×` faster Dual-Val.
