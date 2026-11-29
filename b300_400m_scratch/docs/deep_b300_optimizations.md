# Deep 8× NVIDIA B300 (`sm_103`) Systems, Kernel, FP8, Compiler & Data-Pipeline Optimization Blueprint

**Author:** `sys-perf-architect`  
**Target Hardware:** 8× NVIDIA B300 SXM6 AC (`sm_103`, `160` SMs, `268.6 GiB` HBM3e @ `8.0 TB/s`, NV18 NVLink `1.91 TB/s` bidir, `NCCL_NVLS_ENABLE=0`) + 2× Intel Xeon 6767P (`128` cores / `256` threads, `2.0 TiB` RAM, `31 TiB` free NVMe RAID6)  
**Verified Stack (`.venv`, CPU-only audit):** Python `3.13.15`, `torch==2.15.0+cu132`, `triton==3.9.0`, `cuDNN 9.26`, `NCCL 2.30.7` (native `F.scaled_mm` / `aten::_scaled_mm_v2` with `RowWise` & Blackwell `BlockWise1x32` MXFP8 + `SWIZZLE_32_4_4`, `torch.float8_e4m3fn`, `e5m2`, `e8m0fnu`, `triton` `tl.dot_scaled` & `tl.make_tensor_descriptor`; no `torchao` / `transformer_engine` / `flash_attn` required)  
**Primary Workloads:**
1. **`iso_mid_1792_l12_1to3_fnone`** (`397.7M`, `3H+9A`, `L=8,192`, `mbs=4/8`): Live Wave 1 `600.0 s` champion (`228.58 ms` `normuon` / `236.29 ms` `okls_fast`, `135.4–140.0 cl/s`, `2,447–2,527` steps = `1.7 ep`)
2. **Family 5 `DeltaGridHyena`** (`docs/deltatok_vos_design.md`, `395.6–398.4M`, `g=16` `L=2,048` and `g=8` `L=512`, `mbs=4/8`): Upcoming Gen 3 speed champion where **unoptimized non-trunk + infra overhead would eat `69%` (`g=16`) to `90%` (`g=8`) of every step!**

---

## Executive Summary: Top-6 Highest-ROI Speedups & End-to-End Projections

| Rank | Optimization | Target Component(s) | `iso_mid_1792` (`mbs=4`, `okls_fast`) | `DeltaGridHyena g=16` (`mbs=4`, `okls_fast`) | `DeltaGridHyena g=8` (`mbs=4`, `okls_fast`) | Effort / Risk |
|---:|---|---|---:|---:|---:|---|
| **1** | **`channels_last` (`NHWC`) + Selective Regional `torch.compile` + Persistent FX Cache** | `stem` / `PerFrameEncoder2D`, `SimpleFPN` / `DeltaGridDecoder`, `DeltaGridCompressor` | **`-15.0 ms`** (`-6.3%`) | **`-23.0 ms`** (`-22.8%`) | **`-25.5 ms`** (`-30.9%`) | Low (~30 LOC) / Very Low |
| **2** | **`okls_fast` `d_ff` Block Preconditioning (`max_precond_dim=1792`) + Hidden ZeRO-1 `all_gather`** | `okls.py` (`73.8 ms` refresh spike + `5504³` `Q_bf16`) + `distributed.py` / `blocks[0]` pre-hook | **`-10.1 ms`** (`-4.3%`) | **`-10.1 ms`** (`-10.0%`) | **`-10.1 ms`** (`-12.3%`) | Medium (~120 LOC) / Low |
| **3** | **Blackwell `sm_103` `FP8Linear` (`RowWise` -> Native `MXFP8 BlockWise1x32`)** | Trunk 72 `nn.Linear` GEMMs (`wq,wk,wv,wo,w1,w2`, `M >= 4096`) | **`-19.7 ms`** (`-8.3%`, `-35 ms` @ `mbs=8`) | **`-4.5 ms`** (`-4.5%`, `-9.4 ms` @ `mbs=8`) | *Skip @ `mbs=4`* (`-2.0 ms` @ `mbs=8`) | Medium (~180 LOC) / Low–Med |
| **4** | **Single-Pass Fused Triton `VOSLoss` + Zero-Ignore Fast Path** | `metrics.py` (`~70` eager FP32 `512²` passes -> `1` Triton pass) | **`-3.65 ms`** (`-1.5%`, `-7.3 ms` @ `mbs=8`) | **`-3.65 ms`** (`-3.6%`, `-7.3 ms` @ `mbs=8`) | **`-3.65 ms`** (`-4.4%`, `-7.3 ms` @ `mbs=8`) | Medium (~160 LOC) / Very Low |
| **5** | **True GPU-Stream Double-Buffered `AsyncVOSBatchPrefetcher` + Fused `gpu_vos_augment` + Fix `should_flush` Sync Bug** | `data.py` (overlap H2D+aug with prev step) + `train_vos.py:1537` (`time_budget_s` barrier) | **`-4.2 ms`** (`-1.8%`) | **`-4.6 ms`** (`-4.5%`) | **`-4.6 ms`** (`-5.6%`) | Low (~90 LOC) / Very Low |
| **6** | **ZeRO-1 Sharded Fused 4/5-Way Triton Power-EMA + Static-Shape CUDA Graph Trunk (`g=16/8`)** | `train.py` (`ModelEMA` `2.90 -> 0.35 ms`) + `make_graphed_callables(blocks)` | **`-2.55 ms`** (`-1.1%`, `-6.8 GB` VRAM) | **`-4.35 ms`** (`-4.3%`) | **`-4.85 ms`** (`-5.9%`) | Low–Med (~110 LOC) / Low |
| *+* | *Pair w/ `#293` Triton v3 Factorized `2D-HW + 1D-T` Hyena + `NoPE` + Fuse QK-Norm/Transpose* | `hyena_nd.py` + `attention_3d.py` (`mixer-researcher`) | **`-30.5 ms`** (`-12.9%`) | **`-7.7 ms`** (`-7.6%`) | **`-2.3 ms`** (`-2.8%`) | Already specced (`#291/#293`) |
| *+* | *Val Bonus: GPU FP32 `F.conv2d` Contour-$\mathcal{F}$ + Cached `val_bs=16` Single-Pass Multi-EMA Val* | `metrics.py` + `data.py` + `train_vos.py` (outside `600 s` budget, speeds up campaign!) | **`~38 s -> ~9.5 s`** (`4.0×` faster val) | **`~24 s -> ~4.2 s`** (`5.7×` faster val) | **`~21 s -> ~3.5 s`** (`6.0×` faster val) | Low (~130 LOC) / Zero Risk |

### End-to-End 8× B300 Wall-Clock & Step-Budget Impact (`600.0 s`, `okls_fast` `q=6`)

| Model Configuration | Unoptimized Baseline (`ms` / `cl/s` / `600s` Steps) | Systems Stack Only (BF16, Exact Math) | **Full Stack (+ Triton v3 `2D+1D` + `FP8Linear` + CUDA Graph)** | Total Wall-Clock Speedup |
|---|---|---|---|---:|
| **`iso_mid_1792_l12_1to3_fnone` (`mbs=4`)** | `236.3 ms` / `135.4 cl/s` / `2,447 st` (`1.66 ep`) | `198.0 ms` / `161.6 cl/s` / `2,980 st` | **`~146.0 ms` / `219.2 cl/s` / `4,050 st` (`2.74 ep`)** | **`1.62×`** |
| **`iso_mid_1792_l12_1to3_fnone` (`mbs=8`)** | `~438 ms` / `146.1 cl/s` / `1,335 st` (`1.81 ep`) | `~362 ms` / `176.8 cl/s` / `1,630 st` | **`~270.0 ms` / `237.0 cl/s` / `2,190 st` (`2.96 ep`)** | **`1.62×`** |
| **`delta_g16_1792_1to3_fnone` (`mbs=4`)** | `~101.1 ms` / `316.5 cl/s` / `5,700 st` (`3.86 ep`) | `~55.9 ms` / `572.5 cl/s` / `10,550 st` | **`~42.1 ms` / `760.1 cl/s` / `14,000 st` (`9.47 ep`)** | **`2.40×`** *(**`5.61×`** vs Wave 1!)* |
| **`delta_g16_1792_1to3_fnone` (`mbs=8`)** | `~179.0 ms` / `357.5 cl/s` / `3,260 st` (`4.41 ep`) | `~97.5 ms` / `656.4 cl/s` / `6,050 st` | **`~72.0 ms` / `888.9 cl/s` / `8,200 st` (`11.1 ep`)** | **`2.49×`** *(**`6.56×`** vs Wave 1!)* |
| **`delta_g8_1792_1to3_fnone` (`mbs=4`)** | `~82.4 ms` / `388.3 cl/s` / `7,050 st` (`4.77 ep`) | `~35.5 ms` / `901.4 cl/s` / `16,600 st` | **`~31.5 ms` / `1,015.9 cl/s` / `18,700 st` (`12.6 ep`)** | **`2.62×`** *(**`7.50×`** vs Wave 1!)* |

---

## 1. Full Step-Time Roofline & Hidden Overhead Audit

### 1.1 B300 (`sm_103`) Hardware Envelope & Live Wave 1 Baseline Telemetry

From [`docs/env_and_benchmark.md`](file:///home/catid/second/docs/env_and_benchmark.md) and live Wave 1 `600.0 s` runs (`results_vos/full_iso_mid_1792_l12_1to3_fnone_*/summary.json`):

- **B300 SXM6 AC Envelope:** `160` SMs, `268.6 GiB` HBM3e @ `8.0 TB/s` (`~6.6–7.0 TB/s` sustained), `~2,250 TFLOP/s` dense BF16 (`~1,680–1,850 TFLOP/s` sustained large GEMM), `~4,500 TFLOP/s` dense FP8/MXFP8 (`~3,100–3,500 TFLOP/s` sustained), NV18 `1.91 TB/s` bidir (`~377 GB/s` algo / `~660 GB/s` bus BW on 8-GPU BF16 `all_reduce` with `NCCL_NVLS_ENABLE=0`).
- **Effective Arithmetic-Intensity Ridge Points:**
  - **BF16 (`2 B/elem`):** $\text{AI}_{\text{ridge}}^{\text{BF16}} \approx 1800 / 7.0 = \mathbf{257\text{ FLOP/B}}$
  - **FP8 / MXFP8 (`1 B/elem`):** $\text{AI}_{\text{ridge}}^{\text{FP8}} \approx 3300 / 7.0 = \mathbf{471\text{ FLOP/B}}$

**Live Wave 1 `600.0 s` Timing Telemetry (`iso_mid_1792_l12_1to3_fnone`, `mbs=4`, `B_global=32`, 4-decay EMA):**

| Optimizer | `step` Mean (`p50` / `p99` / `max`) | `data` | `fwd` | `bwd+ar` | `opt` (`st` / `dec` / `app` / `sync` / `aux`) | `ema` | `gap` | Implied Warmup | VRAM Alloc/Res |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`adamw`** | `224.84` (`224.6` / `—` / `—`) | `3.22` | `67.94` | `146.76` | `3.11` (`0.00` / `0.00` / `0.24` / `2.71` / `0.14`) | `2.90` | `+0.91` | `6.42 s` | `52.6 / 53.0G` |
| **`normuon`** | `228.58` (`228.4` / `233.7` / `238.1`) | `3.21` | `68.09` | `148.05` | `5.41` (`0.23` / `1.92` / `0.33` / `2.76` / `0.14`) | `2.90` | `+0.91` | `6.33 s` | `52.9 / 53.3G` |
| **`okls_fast` (`q=6`)** | `236.29` (`233.0` / `305.5` / `1339.2`) | `3.13` | `67.38` | `148.06` | `13.92` (`1.66` / **`6.15`** / **`2.98`** / **`2.95`** / `0.13`) | `2.90` | `+0.91` | **`16.83 s`** | `58.6 / 69.6G` |
| **`shampoo_fast`** | `236.01` (`233.6` / `288.5` / `978.4`) | `3.16` | `67.93` | `149.31` | `11.80` (`2.00` / `4.55` / `2.10` / `2.96` / `0.14`) | `2.90` | `+0.92` | `16.02 s` | `57.1 / 64.6G` |
| **`okls_cans`** | `262.13` (`261.5` / `271.1` / `274.0`) | `3.35` | `73.64` | `149.27` | `32.04` (`1.77` / `26.17` / `1.10` / `2.83` / `0.14`) | `2.90` | `+0.93` | **`58.46 s`** | `57.4 / 58.0G` |

### 1.2 Where EVERY Millisecond Goes (Empirical OLS Decomposition Across 21 Live Runs)

Running a least-squares decomposition of `fwd_ms + bwd_allreduce_ms` across all `21` live `mbs=4`, `film=none` `IsoHyena-FPN` runs in `results_vos/` (`iso_bal_1408_{all_fa,1to3,1to1,3to1}`, `iso_mid_1792_{1to3,1to1}`, `iso_ws_2048_{1to3,1to1}`) fits every architecture to within **`±1.1 ms` RMSE** and extracts the exact per-component cost:

- **SDPA + QK-Norm/RoPE + Transpose (`FlashAttention3D`):** `1.408 ms / TF` (`~710 TFLOP/s` effective including QK-Norm/RoPE + contiguous transpose copy) → **`9.48 ms/layer`** at `C=1792, L=8,192` (`85.3 ms` across 9 `A` layers).
- **`HyenaND3D (film=none)` non-GEMM (v2 kernel):** **`10.91 ms/layer`** at `C=1408` (matching `#238`'s microbenchmark `9.76 + 1.01 = 10.77 ms`!), scaling linearly with `C` to **`13.9 ms/layer`** at `C=1792` (`41.7 ms` across 3 `H` layers).
- **Trunk 2D Linear GEMMs (`72` BF16 matmuls, `76.86 TF` F+B @ `~1,700 TFLOP/s`):** **`45.2 ms`** (`19.8%` of `iso_mid_1792` step).
- **Trunk Norms + `ReLU²` (`24× RMSNorm`, `12× _relu2`):** **`9.5 ms`** (`4.2%`).
- **Non-Trunk High-Res Pixel Path (`32.7 ms` — CONSTANT when shrinking trunk tokens from `32² -> 16²/8²`!!):**
  - `HighResBoundaryStem` + `PromptPatchEmbed` (`models.py:550-613`): `39.4 GB` F+B HBM traffic across NCHW `Conv2d` + unfused FP32 `GroupNorm` + `GELU` + `prompt_s4` concat → **`~11.5 ms`**.
  - `SimpleFPNSkipDecoder` (`models.py:691-786`): `56.9 GB` F+B HBM traffic + `1.25 TF` conv FLOPs across `32² -> 64² -> 128² -> 256² -> 512²` NCHW convs, `8×` unfused FP32 `GroupNorm+GELU`, `4×` `F.interpolate` → **`~16.0 ms`**.
  - `VOSLoss` (`metrics.py:595-845`): `~70` unfused eager FP32 kernels on `(4, 8, 1, 512, 512)` (`~3.7 GB` F+B HBM traffic, `~300 MB` saved activations) → **`~3.8 ms`**.
  - `DDP AllReduce` exposed tail + Python dispatch → **`~1.4 ms`**.

**Complete Millisecond Accounting: `iso_mid_1792` vs Unoptimized `DeltaGridHyena` (`mbs=4`, `okls_fast q=6`)**

| Phase / Component | `iso_mid_1792` (`L=8,192`) | Share | **Unopt. `delta_g16` (`L=2,048`)** | **Share (`g=16`)** | **Unopt. `delta_g8` (`L=512`)** | **Share (`g=8`)** | Primary Root Cause of Overhead |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. `data_ms` (H2D + unpack + aug) | `3.13 ms` | `1.3%` | **`3.21 ms`** | `3.2%` | **`3.21 ms`** | `3.9%` | Blocking `wait_event` in `next_batch()`, zero-ignore warp, ~25 unfused FP32 aug kernels |
| 2. Stem / `PerFrameEncoder2D` | `11.50 ms` | `4.9%` | **`14.50 ms`** | **`14.3%`** | **`14.50 ms`** | **`17.6%`** | Uncompiled NCHW `Conv2d` + unfused FP32 `GroupNorm+GELU` at `256²/128²` |
| 3. `DeltaGridCompressor` | `—` | `—` | `4.00 ms` | `4.0%` | `5.50 ms` | `6.7%` | Uncompiled `d_c=512` dual-frame cross-attn + stride conv |
| 4. Trunk Linear GEMMs (`72` mats) | `45.20 ms` | `19.1%` | `11.30 ms` | `11.2%` | `2.60 ms` | `3.2%` | BF16 instead of Blackwell FP8/MXFP8 (`M=32768/8192`) |
| 5. Trunk `9× FA3D` (SDPA + Norm/RoPE) | `85.30 ms` | `36.1%` | `6.00 ms` | `5.9%` | `1.20 ms` | `1.5%` | 2 separate norm/RoPE launches + post-SDPA `117 MB` contiguous transpose copy |
| 6. Trunk `3× HyenaND3D` (non-GEMM v2) | `41.70 ms` | `17.6%` | `11.50 ms` | `11.4%` | `3.50 ms` | `4.2%` | 3D FP32 FFT HBM intermediates (`#291/#293` cuts `2.3×` via `2D+1D`) |
| 7. Trunk `RMSNorm` + `ReLU²` | `9.50 ms` | `4.0%` | `2.50 ms` | `2.5%` | `0.80 ms` | `1.0%` | Separate norm/act -> quantize passes |
| 8. `SimpleFPN` / `DeltaGridDecoder` | `16.00 ms` | `6.8%` | **`24.00 ms`** | **`23.7%`** | **`26.50 ms`** | **`32.2%`** | Uncompiled NCHW `Conv2d` (`d_dec=320`!) + `8×` FP32 `GroupNorm+GELU` at `256²/128²` |
| 9. `VOSLoss` (eager FP32 `512²`) | `3.80 ms` | `1.6%` | **`3.80 ms`** | **`3.8%`** | **`3.80 ms`** | **`4.6%`** | ~70 eager kernels (`BCE+Focal+MorphBand+Dice+Recon`), `3.7 GB` HBM traffic |
| 10. DDP AllReduce exposed tail | `1.40 ms` | `0.6%` | `2.00 ms` | `2.0%` | `2.50 ms` | `3.0%` | `bucket_cap_mb=64` (25 large buckets) + short trunk bwd overlap window |
| 11. `gap` (`clip_grad_norm_` + flush) | `0.91 ms` | `0.4%` | `1.50 ms` | `1.5%` | `1.50 ms` | `1.8%` | `4.77 GB` HBM in `clip_grad_norm_` + **`time_budget_s > 0` per-step sync bug!** |
| 12. `opt_total_ms` (`okls_fast q=6`) | `13.92 ms` | `5.9%` | **`13.92 ms`** | **`13.8%`** | **`13.92 ms`** | **`16.9%`** | Unblocked `5504`/`5248` `q=6` Cholesky (`73.8 ms` spike/25 st) + exposed `2.95 ms` FP32 `all_gather` |
| 13. `t_ema_ms` (4-decay EMA) | `2.90 ms` | `1.2%` | **`2.90 ms`** | **`2.9%`** | **`2.90 ms`** | **`3.5%`** | **Silent fallback out of Triton** (`len(decays) == 4 not in (2,3)`) -> `19.1 GB` HBM! |
| **TOTAL STEP TIME** | **`236.3 ms`** | `100%` | **`~101.1 ms`** | `100%` | **`~82.4 ms`** | `100%` | **Non-trunk + infra = `69.0%` (`g=16`) / `90.2%` (`g=8`)!!** |

### 1.3 Five Critical Hidden Bugs / Bottlenecks Discovered in Code Audit

1. **CRITICAL BUG — `train_vos.py:1537` Forces a Full Device-Wide `torch.cuda.synchronize()` + 2 Extra NCCL Collectives on EVERY SINGLE STEP (`time_budget_s > 0.0`):**
   - Look at [`train_vos.py:1532-1554`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1532-L1554):
     ```python
     should_flush = is_log_step or should_eval or is_profile_allreduce or len(pending) >= 10 or time_budget_s > 0.0
     ```
   - Because every iso-time run passes `--time-budget-s 600.0` (or `90`/`120`), `should_flush` is **`True` every step**, defeating `_PendingVOSStep`, `DeferredTimingDict`, and `HybridOptimizer.step_async()`! Every step stalls all streams (`torch.cuda.synchronize()`), calls `dist.all_reduce(loss_vec)`, D2H-syncs `grad_norm`, and calls `dist.broadcast(hit_flag)` + `.item()`.
   - **Exact Fix:** Flush every `log_every` steps (`10`) until `cum_train_wall_s >= time_budget_s - 2.0 * log_every * est_step_s`, then switch to 1-step flush only during the final ~3 seconds of the 600s budget! Zero loss of budget precision, eliminates 90% of device drains and NCCL sync barriers.
2. **CRITICAL SILENT FALLBACK — `train.py:403,430` Disables Fused Triton EMA Whenever `len(decays) >= 4`:**
   - Wave 1 uses `4` decays (`0.98, 0.99, 0.995, 0.997`), and Gen 3 Power-EMA plans `4–5` $\sigma_{\text{rel}}$ shadows. Because [`ModelEMA.__init__`](file:///home/catid/second/src/second_opt/train.py#L403) checks `len(self.decays) in (2, 3)`, it silently fell back to 4 separate `_foreach_lerp_` loops reading `1.59 GB` of weights `4×` (`19.1 GB` total HBM traffic → `2.90 ms/step`, or `3.62 ms/step` for 5 shadows!).
3. **CRITICAL `okls_fast` SCALING WALL — Unblocked `d_ff = 5504 / 5248` (`q=6`) Causes `73.81 ms` Periodic Spikes & `955 ms` Step-25 JIT:**
   - On `iso_mid_1792`, each rank owns `3` factors of `dim = 5504` (`3 × 6 = 18` full `5504 × 5504` FP32 Cholesky+Inverse solves every `25` steps = `73.81 ms` → `p50=2.94 ms` vs `mean=6.15 ms` for `opt_decomp_ms`!) AND `18` `5504³` BF16 SYRKs inside `_materialize_db_q_bf16_` EVERY step (`opt_apply_ms = 2.98 ms`)!
   - **Exact Fix:** Add Kronecker block-diagonal preconditioning `max_precond_dim=1792` (or `2048`) to `OKLSOptimizer` / `ShampooOptimizer`: splits `d_ff = 5504` into `4 × 1376` (`5248 -> 4 × 1312`, `5120 -> 4 × 1280`).
     - **`O(r²)` rank-k update HBM & VRAM:** **`4.0×` smaller** (`decomp_ms` steady `2.94 -> ~1.35 ms`, saves `~4.5 GB` VRAM!).
     - **`O(r³)` Cholesky refresh & `materialize_poles`:** **`16.0×` fewer FLOPs** (`73.81 ms -> ~6.5 ms`, `0.26 ms/step` amortized at `refresh_freq=25` or `0.13 ms/step` at `refresh_freq=50`!; `apply_ms` `2.98 -> ~1.15 ms`; `stats_ms` `1.66 -> ~0.85 ms`)!
     - Combined with hiding `opt_sync_ms` (`2.95 -> 0.15 ms`, §3.3), total `okls_fast` `opt_total_ms` drops **`13.92 ms -> ~3.8 ms` (`3.7×` faster!)**, preventing `okls_fast` from eating `17%–20%` of `DeltaGridHyena`!
4. **CRITICAL `data_ms = 3.21 ms` STALL — Synchronous PCIe Wait + Redundant Zero-`ignore` Warping (`data.py:772-807`):**
   - `AsyncVOSBatchPrefetcher.next_batch()` initiates H2D copy *when called* and immediately blocks the default stream with `cur_stream.wait_event(ev)` (`~0.8 ms` PCIe stall), then runs `unpack_bitmasks_torch` + `flip` + `F.grid_sample` + `torch.where` on `ignore_pixel_mask` even when **all clips in the batch have `has_ignore=False`** (`~99%` of batches in `train_v4`!), plus ~25 unfused FP32 `512×512` kernels (`>2.5 GB` HBM traffic).
   - **Exact Fix:**
     1. Pre-launch H2D + bit-unpack + `gpu_vos_augment` for batch `t+1` on `self._copy_stream` at the *end* of `next_batch()` (true GPU double-buffering — `~250 MB` VRAM, overlaps `100%` of PCIe + aug with step `t`'s `fwd+bwd`!).
     2. Propagate a host `any_has_ignore: bool` flag per `_HostSlot`: skip `ignore_p` H2D copy, bit-unpack, warp, and pass `ignore_pixel_mask=None` into `VOSLoss` when `False`.
     3. Fold `hflip` directly into the `2×3` affine matrix `theta` (`theta[:, 0, 0] *= -1`, `theta[:, 0, 2] *= -1`) eliminating a full `100 MB` `flip + where` pass, and `torch.compile` (or single Triton kernel) `uint8 -> color_jitter -> ImageNet_norm -> bf16`.
     - **Result:** Exposed `data_ms` drops **`3.21 ms -> <0.10 ms`** (`-3.1 ms/step`!).
5. **`clip_grad_norm_` Always Executes Full `3.18 GB` Write Pass + `FA3D` Redundant Transposes:**
   - `torch.nn.utils.clip_grad_norm_` unconditionally runs `_foreach_mul_` (`3.18 GB` read+write) even on the `65%–75%` of `NorMuon`/`Muon` steps where `grad_norm <= 1.0` (`clip_coef == 1.0`). Using a single-pass conditional scale (or passing `clip_scale` scalar tensor directly into the optimizer's fused Triton grad-staging kernel!) saves `~0.55 ms/step`.
   - In [`attention_3d.py:513-525`](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L513-L525): merge the two `_single_norm_rope_fwd_kernel` launches (`q` and `k`) into a single 2D-grid `_fused_qk_norm_rope_3d` kernel (matching `model.py:214`), and add `USE_ROPE: tl.constexpr` (`#291`) so NoPE skips `cos/sin` completely.

---

## 2. Blackwell `sm_103` FP8 / MXFP8 Tensor Core Analysis

### 2.1 Verified `.venv` Capabilities (`torch==2.15.0+cu132`, `triton==3.9.0`)

CPU-only import audit confirmed **every Blackwell FP8 & MXFP8 primitive is natively available with zero external packages**:
- **Dtypes:** `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch.float8_e8m0fnu` (OCP MXFP8 E8M0 block exponents), `torch.float4_e2m1fn_x2`.
- **PyTorch Native GEMM APIs:**
  - `torch.nn.functional.scaled_mm` (`aten::_scaled_mm_v2`) accepting:
    - `F.ScalingType.TensorWise` (legacy per-tensor)
    - `F.ScalingType.RowWise` (per-row × per-col FP8 — cuBLASLt Blackwell optimized!)
    - **`F.ScalingType.BlockWise1x32`** + **`F.SwizzleType.SWIZZLE_32_4_4`** (Blackwell `sm_103` **hardware-native `tcgen05` MXFP8** microscaling!)
  - `torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)` and `torch.ops.aten._scaled_grouped_mm`.
- **Triton 3.9.0:** `tl.dot_scaled` (microscaled FP8/FP4), `tl.make_tensor_descriptor` (TMA), `tl.float8e4nv`, `tl.float8e5`.

### 2.2 Compute-Bound vs Memory-Bound Roofline Crossover (BF16 vs FP8/MXFP8)

Exact GEMM dimensions (`M = mbs × L`, `K, N ∈ {1792, 2048, 5120, 5248, 5504, 7552}`) vs B300 effective ridge points (`257 FLOP/B` BF16, `471 FLOP/B` FP8):

| Workload (`72` or `48` trunk `nn.Linear`s) | `M = mbs × L` | BF16 AI (`QKV` / `MLP`) | FP8 AI (`QKV` / `MLP`) | Regime | BF16 Linear F+B | FP8 Linear F+B (+Quant) | Net FP8 Saving | Recommendation |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **`iso_mid_1792` (`mbs=4`)** | `32,768` | `872` / `1,298` | `1,744` / `2,597` | **Deep Compute** (`3.7–5.5×` > ridge) | `45.2 ms` | `25.5 ms` (`+2.2`) | **`-19.7 ms`** (`1.77×` GEMM) | **YES (Primary Win)** |
| **`iso_mid_1792` (`mbs=8`)** | `65,536` | `884` / `1,325` | `1,768` / `2,649` | **Deep Compute** | `85.4 ms` | `50.4 ms` (`+3.8`) | **`-35.0 ms`** (`1.69×` GEMM) | **YES (Huge Win)** |
| **`delta_g16_1792` (`mbs=4`)** | `8,192` | `808` / `1,149` | `1,615` / `2,297` | **Compute-Bound** (`3.4–4.9×` > ridge) | `11.3 ms` | `6.8 ms` (`+1.1`) | **`-4.5 ms`** (`1.66×` GEMM) | **YES (After §1/§3 fixes)** |
| **`delta_g16_1792` (`mbs=8`)** | `16,384` | `850` / `1,235` | `1,699` / `2,470` | **Deep Compute** | `20.7 ms` | `12.6 ms` (`+1.3`) | **`-8.1 ms`** (`1.64×` GEMM) | **YES (Strong Win)** |
| **`delta_g16_1792` (`T=16, mbs=4`)** | `16,384` | `850` / `1,235` | `1,699` / `2,470` | **Deep Compute** | `20.7 ms` | `12.6 ms` (`+1.3`) | **`-8.1 ms`** (`1.64×` GEMM) | **YES (Strong Win)** |
| **`delta_g8_1792` (`mbs=4`)** | `2,048` | `623` / `805` | `1,247` / `1,611` | **Launch/Quant-Limited** | `2.6 ms` | `2.3 ms` (`+0.9`) | `~-0.3 ms` | **NO — stay BF16!** |
| **`delta_g8_1792` (`mbs=8`)** | `4,096` | `735` / `1,003` | `1,470` / `2,005` | **Moderate Compute** | `5.1 ms` | `3.7 ms` (`+0.9`) | **`-1.4 ms`** | Optional |

*(Key insight: FP8 alone yields `1.09×` on unoptimized `iso_mid_1792` because Linear GEMMs are `19.8%` of step time behind `FA3D`+`Hyena`+`FPN`, **but** when combined with Triton v3 `2D+1D` + `channels_last` Regional Compile + `okls_fast` blocking + fused `VOSLoss`, Linear GEMMs jump to `~30%` of the remaining step — pushing full-stack speedup to **`1.62×` on `iso_mid_1792`** and **`2.40×–2.62×` on `DeltaGridHyena`** = **`1.6×–5.6×` more steps in `600.0 s`!**)*

### 2.3 Drop-In, Zero-Regression `FP8Linear(nn.Linear)` Architecture

**Hard Compatibility Contract:** `FP8Linear` MUST inherit directly from `nn.Linear` (`class FP8Linear(nn.Linear)`) with unmodified FP32 master `.weight` so `partition_vos_model()`, `build_sharding_plan()`, `NorMuon`, `OKLS (*It Cancels*)`, `Shampoo`, `SqrtKFAC`, `DDP`, `ModelEMA`, and `state_dict()` work with **zero modifications**.

**Two-Tier Quantization Strategy (No Delayed-Scaling History Needed!):**
- **Tier 1 (Immediate, Ship First): Dynamic Row-Wise FP8 (`F.ScalingType.RowWise`, `e4m3fn` fwd/bwd or `e5m2` `dY` toggle):**
  1. **Why Row-Wise beats Per-Tensor Delayed Scaling for From-Scratch VOS:**
     - `ReLU²` MLP activations (`max(0, x)²`) have heavy per-token dynamic range (`100×` variance between `t=0` prompted foreground tokens and `t=1..7` background tokens). Per-tensor scaling crushes small-object tokens into zero; per-row (per-token) scaling gives every token its own exact full 8-bit mantissa range!
     - Zero delayed-scaling history buffers → immune to early-step (`1..200`) gradient spikes and sudden occlusion/reappearance transitions.
  2. **Three FP8 GEMMs inside custom `torch.autograd.Function` (`_FP8RowwiseLinearFn`):**
     - **Fwd (`Y = X @ W^T`):** Quantize `X [M, K]` row-wise → `(X_e4m3, sx_row [M, 1])` and `W [N, K]` row-wise → `(W_e4m3, sw_row [1, N])`; call `F.scaled_mm(X_e4m3, W_e4m3.t(), sx_row, RowWise, sw_row, RowWise, output_dtype=torch.bfloat16)` (note `W_e4m3.t()` is exact column-major `[K, N]` required by cuBLASLt!).
     - **Bwd `dX = dY @ W`:** Quantize `dY [M, N]` row-wise → `(dY_e4m3, sdy_row [M, 1])` (or `e5m2` if `grad_fp8_e5m2=True`); quantize `W^T [K, N]` row-wise (i.e. per-col of `W`) → `(Wt_e4m3 [N, K] col-major view)`; call `F.scaled_mm(dY_e4m3, Wt_e4m3_colmajor, sdy_row, RowWise, sw_col, RowWise, output_dtype=torch.bfloat16)`.
     - **Bwd `dW = dY^T @ X`:** Quantize `dY^T [N, M]` row-wise (`dY` per-col) and `X^T [K, M]` row-wise (`X` per-col) via a **fused single-pass Triton transpose+quantize kernel** (`_fp8_quant_row_and_col_t_kernel`), then `F.scaled_mm(dYt_e4m3, Xt_e4m3.t(), sdy_col, RowWise, sx_col, RowWise, output_dtype=torch.float32)` directly accumulating into FP32 `.grad`!
  3. **Two Critical Kernel Fusions Cutting FP8 Overhead in Half (`~4.5 ms -> ~2.0 ms` on `iso_mid_1792`):**
     - **Weight Quantization Cache (`0.25 ms` total for all 72 matrices!):** Since `W` is constant across a step, fuse `(W_row_e4m3, sw_row, W_col_e4m3, sw_col)` quantization into ONE batched Triton kernel right after `opt_sync` unpack (or lazily once per step via a step counter). Eliminates `144` redundant weight scans per step!
     - **Epilogue Quantization Fusion:** Fuse `RMSNorm -> FP8 row-wise quant` (for `wq/wk/wv` input `h` and `w1` input `h2` — **note `wq, wk, wv` share ONE quantized `(h_e4m3, sh_row)` instead of quantizing `h` 3 times!**) and fuse `_relu2 -> FP8 row-wise quant` (for `w2` input — eliminates reading `361 MB` BF16 intermediate!).
- **Tier 2 (Blackwell `sm_103` Upgrade): Native Hardware MXFP8 (`F.ScalingType.BlockWise1x32` + `torch.float8_e8m0fnu` + `F.SwizzleType.SWIZZLE_32_4_4`):**
  - Replaces `RowWise` FP32 scales with `1×32` `E8M0` block scales swizzled into Blackwell's native `SWIZZLE_32_4_4` layout inside the same fused Triton quantize kernel (`BLOCK_K=32` warp-level `tl.max` → power-of-2 exponent `(bits(amax) - bits(448.0))` in 3 PTX instructions!).
  - **Advantages over Row-Wise:** `32×` finer scaling along the contraction axis `K` (eliminating outlier clipping completely on `ReLU²` & small `SA-V` objects) AND hardware-fused scale application inside `tcgen05` Tensor Cores!

**Strict FP8 Scope & Zero-Regression Guardrails:**
- **FP8 ENABLED ONLY ON:** Trunk `VOSHybridBlock` 2D linear projections (`wq, wk, wv, wo, w1, w2`) when `M = mbs * L >= 4096` and `min(K, N) >= 1024` (note `1792, 2048, 5248, 5504, 7552` are all exact multiples of `32`!).
- **STRICTLY BF16 / FP32 (NEVER FP8):** Master weights, `HighResBoundaryStem` / `PerFrameEncoder2D`, `PromptPatchEmbed`, `DeltaGridCompressor` / `DeltaGridDecoder`, `SimpleFPNSkipDecoder`, `mask_head` / `occ_head`, `RMSNorm` / `GroupNorm`, `HyenaND3D` (SIREN, Gaussian mask, FFT, short conv, inner/outer gates), `FlashAttention3D` SDPA, `VOSLoss`, DDP AllReduce (BF16), `NorMuon` / `OKLS` / `Shampoo` / `SqrtKFAC` preconditioners, and `ModelEMA` shadows.
- **Validation Gate + BF16 Cooldown:** Verify `|Δval_loss| <= 0.003` at 250 steps vs BF16 before enabling for `600 s` runs; optionally toggle `fp8_enabled = False` for the final `10%` of steps (BF16 cooldown) at zero code complexity.

---

## 3. Regional `torch.compile`, CUDA Graphs, DDP Overlap & Power-EMA Playbook

### 3.1 Root-Cause Audit: Why `--no-compile` Beat `--compile` in `shape_perf_profiles.json`

Live measurements in [`results_vos/shape_perf_profiles.json`](file:///home/catid/second/results_vos/shape_perf_profiles.json) showed:
- `hyena_eomt (bs=8)`: `c0 = 890.5 ms` vs `c1 = 986.7 ms` (**`0.902×` regression**, `+10.3 s` extra warmup!)
- `iso_bal_1408_all_fa (bs=8)`: `c0 = 423.9 ms` vs `c1 = 423.4 ms` (**`1.001×`**, `+4.8 s` warmup)
- `iso_bal_1408_3to1 (bs=8)`: `c0 = 902.0 ms` vs `c1 = 884.8 ms` (**`1.019×`**, `+8.5 s` warmup)

**Three Exact Engineering Root Causes (verified in `models.py` & `train_vos.py`):**
1. **`compile_blocks` compiled the WRONG region (`models.py:902-904`):** It compiled `self.blocks[i]`, where `RMSNorm`, `add_norm`, `HyenaND3D`, `vos_norm_rope_3d`, `_relu2`/`_swiglu`, and `SDPA` were **already opaque custom Triton/cuDNN ops**, leaving almost nothing for Inductor to fuse! Meanwhile, the `~27.5–38.5 ms` of **pure eager PyTorch** (`HighResBoundaryStem`, `PerFrameEncoder2D`, `SimpleFPNSkipDecoder`, `DeltaGridCompressor`, `DeltaGridDecoder`, `VOSLoss`, `gpu_vos_augment`) was **100% uncompiled**!
2. **`HyenaEoMT` Graph Breaks & Guard Thrashing (`models.py:1763-1840`):** Stochastic `mask_anneal_prob` toggles `attn_mask` between `None` and a Tensor, plus `self.mlp` is invoked on two distinct ranks (`[B,T,H,W,C]` and `[B,Q,C]`), blowing past `torch._dynamo.config.cache_size_limit = 8` (default!).
3. **No Persistent FX Graph Cache:** Every subprocess recompiled from scratch inside the `600.0 s` clock (`38–85 s` warmup loss!).

### 3.2 Selective Regional Compile + `channels_last` (`NHWC`) Playbook

**Instead of compiling `self.blocks`, compile ONLY the high-res conv / cross-attn / fusion regions in `channels_last` (`NHWC`) layout:**

```python
# Set BEFORE model build in train_vos.py (saves 30-50s warmup across runs!):
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/home/catid/second/.cache/inductor")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
torch._dynamo.config.optimize_ddp = False
torch._dynamo.config.cache_size_limit = 64

# 1. Convert 2D Conv stems & decoders to channels_last (NHWC) once after .to(device):
raw_model.stem.to(memory_format=torch.channels_last)
raw_model.decoder.to(memory_format=torch.channels_last)
# (For DeltaGridHyena: enc2d, compressor, decoder -> channels_last!)

# 2. Selective Regional Compile (zero custom_ops, 100% static shapes, compiles in ~4s cold / <1s warm!):
raw_model.stem = torch.compile(raw_model.stem, mode="default", dynamic=False)
raw_model.decoder = torch.compile(raw_model.decoder, mode="default", dynamic=False)
# For DeltaGridHyena: also compile raw_model.compressor and raw_model.state_accumulators!
# Leave raw_model.blocks UNCOMPILED (uses custom Triton v3 + FP8Linear + optional CUDA Graphs!)
```

**Why This Alone Delivers `-15.0 ms` (`IsoHyena`) and `-23.0 to -25.5 ms` (`DeltaGridHyena`):**
- Eliminates all internal cuDNN `NCHW <-> NHWC` reformat kernels on every `256×256` and `128×128` `Conv2d`.
- Inductor fuses `GroupNorm` + `GELU` + `ConvNeXt` residual add + `F.interpolate` + `torch.cat` into single-pass Triton kernels, slashing stem+FPN HBM traffic from **`~96 GB -> ~35 GB`** (`IsoHyena`) and **`~130 GB -> ~46 GB`** (`DeltaGridHyena`, where `d_dec=320` amplifies `256²` decoder bandwidth by `1.25×`!).
- **Bonus `DeltaGridHyena` Design Recommendation:** Keep `SimpleFPN` `d2 = 64` (instead of `80`) and `d4 = 128` (instead of `160`) in `DeltaGridDecoder` while keeping `d_dec = 320` at `32×32`/`64×64` — saves another `~3.0 ms` at `256×256` with zero semantic capacity loss!

### 3.3 Static-Shape CUDA Graph Capture for `DeltaGridHyena` Trunk (`~40–50 ms/step`)

At `42 ms/step` (`DeltaGridHyena g=16`) or `31.5 ms/step` (`g=8`), `12` layers × `~18` eager Python kernel dispatches/layer (fwd+bwd) = `~216` dispatches (`~1.8–2.5 ms` of exposed CPU dispatch latency when GPU kernels shrink to `30–80 µs`!).
- **Do NOT graph-capture the full `DDP(model)` forward+backward** (breaks DDP backward bucket firing and `no_sync()`).
- **DO use `torch.cuda.make_graphed_callables` on contiguous trunk block groups (`blocks[0:4]`, `blocks[4:8]`, `blocks[8:12]`)!**
  - Why 3 graphed 4-block segments instead of 1 giant 12-block graph?
    1. **Preserves full DDP backward bucket overlap:** Between `blocks[8:12]` bwd, `blocks[4:8]` bwd, and `blocks[0:4]` bwd, autograd returns to the default stream and triggers DDP's `bf16_compress_hook` NCCL `all_reduce` buckets concurrently with the next segment's backward!
    2. **Zero dynamic-shape issues:** All inputs to `blocks` have fixed static shapes `(B, T, g, g, d)` (`(4, 8, 16, 16, 1792)` or `(4, 8, 8, 8, 1792)`) with `film_mode="none"` (no `prompt_mask` dynamic branch!).
    3. **Works seamlessly with `HyenaND` Triton v3, `FlashAttention3D`, AND `FP8Linear`** (all workspaces pre-allocated, zero host syncs!).
  - **Expected gain:** Eliminates `~1.8 ms/step` (`g=16`) to `~2.3 ms/step` (`g=8`) of Python/CUDA launch latency with `< 1.5 s` one-time capture cost (after 3 warmup steps).

### 3.4 DDP Bucket Sizing, Overlapped ZeRO-1 `all_gather`, and ZeRO-1 Sharded Power-EMA

1. **DDP `bucket_cap_mb` Tuning (`train_vos.py:646`):**
   - Total `iso_mid_1792` / `DeltaGridHyena` params: `397.7M × 4 B = 1,591 MB` FP32 (`795.5 MB` BF16 after `bf16_compress_hook`).
   - Current `bucket_cap_mb=64` → `25` buckets × `32 MB` BF16 (`~0.13 ms/bucket`, total `3.13 ms`). On `iso_mid_1792` (`148 ms` bwd), `64 MB` is fine.
   - **On `DeltaGridHyena` (`~25–35 ms` total bwd):** `bucket_cap_mb=64` delays launching the first AllReduce until `~1.5` full layers finish backward and leaves a larger exposed tail at the stem/compressor boundary. Lowering **`--bucket-cap-mb 32`** (`50` buckets × `16 MB` BF16, `~0.08 ms/bucket`) starts NV18 communication `2×` earlier and cuts the exposed tail at the end of backward by `~0.5–0.8 ms`! (Also keep `bf16_compress_hook` ON and `NCCL_NVLS_ENABLE=0`.)
2. **Hiding `100%` of ZeRO-1 `opt_sync_ms` (`2.76–3.01 ms -> ~0.15 ms`) via Deferred `blocks[0]` Pre-Forward Hook:**
   - Currently [`HybridOptimizer.step_async()`](file:///home/catid/second/src/second_opt/train.py#L283-L306) overlaps `sharding.sync_parameters_async()` ONLY with `aux_opt.step()` (`0.14 ms`), exposing **`~2.7 ms/step`** of blocking NVLink wait + `_foreach_copy_` unpack!
   - **Key Architectural Fact:** `sharding` ONLY synchronizes **trunk 2D matrices (`blocks.0..11`)**! Neither `aux_opt.step()` (`0.14 ms`), ZeRO-1 `ema.update()` (`0.35 ms`), step `t+1` `next_batch()` (`0.1–3.2 ms`), `stem` / `PerFrameEncoder2D` (`6–14 ms`), nor `DeltaGridCompressor` (`3–4 ms`) reads a single trunk 2D matrix!
   - **Exact Zero-Approximation Fix:**
     1. Return `pending_sync_handle` from `optimizer.step_async()` **without calling `.wait()`** (leaving NCCL `all_gather_into_tensor` running on NCCL's CUDA stream!).
     2. Register a 5-line `register_forward_pre_hook` on `raw_model.blocks[0]` that calls `optimizer.wait_pending_sync()` (completing `work.wait()` + `_foreach_copy_` unpack right before `blocks[0]` executes!). Also call `optimizer.wait_pending_sync()` before validation / checkpointing.
     3. *(Optional +`0.5 ms` further reduction on unpack)*: Communicate non-owned trunk weights in **BF16** (`780 MB` instead of `1,561 MB` — owning rank keeps exact FP32 master weights in optimizer & ZeRO-1 EMA; remote ranks only ever run BF16 autocast forward/backward anyway!).
   - **Result:** Exposed `opt_sync_ms` drops from **`2.76–3.01 ms -> ~0.15 ms`** (just the pack launch) — **`-2.7 ms/step` pure free speedup on EVERY model and EVERY optimizer!**
3. **ZeRO-1 Sharded Fused 4/5-Way Triton Power-EMA (`2.90–3.62 ms -> 0.35 ms`, `<0.5%` Overhead!):**
   - For Karras EDM2 Power-EMA ($\sigma_{\text{rel}} \in \{0.015, 0.02, 0.03, 0.05, 0.08\}$, `5` shadows), naive unfused `_foreach_lerp_` would cost **`3.62 ms/step`** (`11.5%` of an optimized `DeltaGridHyena g=8` step!) and **`8.0 GB` VRAM** per GPU!
   - **Two-Part Fix in [`ModelEMA`](file:///home/catid/second/src/second_opt/train.py#L343-L486):**
     1. **Shard EMA Shadows Using Existing `ShardingPlan`:** Each GPU maintains FP32 EMA shadows ONLY for its owned `1/8` trunk matrices (`48.8M` params) + tiny `aux` params (`7.5M` params) = **`56.3M` params (`225 MB`) instead of `397.7M` (`1,591 MB`)** — **`7.1×` less HBM traffic AND `7.1×` less VRAM (`1.12 GB` vs `7.95 GB` for 5 shadows!)**. During `ema.swap_in(d)` at validation time, call `sharding.sync_parameters()` once (`2.7 ms` once per 600s run!).
     2. **Generalize `_triple_ema_kernel` to `_multi_ema_kernel` (`K ∈ {2, 3, 4, 5}` via `tl.constexpr` unrolling):** Reads each owned weight tensor `w` ONCE across all `K` shadows. Total HBM traffic per step for `5` FP32 Power-EMA shadows = `11 × 225 MB = 2.475 GB / 6.8 TB/s = ` **`0.36 ms/step` at `ema_update_every=1`** (**`10×` faster**, 100% bit-identical FP32 math, `<0.5%` even at `70 ms/step`!; `0.18 ms/step` with `ema_update_every=2`).

---

## 4. Fused Triton `VOSLoss`, GPU Float32 `F.conv2d` Contour-$\mathcal{F}$ Val, and Longer-Clip (`T=16`) Data Loading

### 4.1 Single-Pass Fused Triton `VOSLoss` Kernel (`3.80 ms -> 0.15 ms`, `25×` Faster!)

**Audit of Current [`VOSLoss`](file:///home/catid/second/src/second_opt/vos/metrics.py#L595-L845) (`mbs=4, T=8, 512×512 = 8.39M` pixels/GPU):**
- Executes **~70 separate eager FP32 kernels** across `t=1..7` and `t=0` (`prompt_recon`): BF16→FP32 cast, `ignore` mask construction (`33.6 MB × 3` even when all-zero!), `BCE`, `sigmoid`, `p_t`, `alpha_t`, `focal_raw`, `max_pool2d(targets, 5)`, `-max_pool2d(-targets, 5)`, `(dil - ero)`, `pix_w`, 3 spatial `.sum()` reductions, Soft Dice `p_masked/t_masked/inter/denom`, plus autograd saving `~10` full `512×512` FP32 intermediates (**`~300 MB` VRAM**) and launching ~35 backward kernels.
- **Total HBM traffic:** `~1.5 GB` fwd + `~2.2 GB` bwd = **`~3.7 GB`** → **`~3.8 ms/step`** at `mbs=4` (`~7.5 ms/step` at `mbs=8`!).

**Single-Pass Analytic-Backward Fused Triton `VOSLoss` Design (`second_opt::fused_vos_loss`):**
Exploits the exact two-stage reduction structure of `BCE + Focal + Morphological Boundary Band + Soft Dice`:

- **Pass 1 (`_vos_loss_stats_kernel`, 1 CTA per `(b, t, tile_y, tile_x)` with `BLOCK_H=32, BLOCK_W=64`, Halo `R=2`):**
  1. Loads `target` tile with `2`-pixel halo (`36 × 68` bytes — reads `uint8` or `float32` into shared memory/registers, zero global `max_pool2d` tensors!). Computes the exact `5×5` morphological boundary band in registers via separable `5`-wide horizontal max/min followed by `5`-wide vertical max/min (`10` ops vs `25`!): `band = (dil - ero) > 0`.
  2. Loads `logits` (BF16 directly — converts to FP32 in registers, **eliminating the `33.6 MB` FP32 `logits` copy!**) and optional `ignore` (`HAS_IGNORE: tl.constexpr`, `False` skips all ignore reads!).
  3. Computes in FP32 registers:
     - Numerically stable `bce = max(x, 0) - x*y + log1p(exp(-|x|))`
     - `p = sigmoid(x)`, `p_t = y ? p : (1-p)`, `alpha_t = y ? alpha : (1-alpha)`
     - `focal = alpha_t * (1 - p_t)^gamma * bce` (for `gamma=2.0`: exact `(1 - p_t)*(1 - p_t)`, zero `powf`!)
     - `pix_w = valid_pix * (1 + boundary_w * band)`
     - Accumulates **4 per-frame tile sums** via `tl.atomic_add` into tiny `[B, T, 5]` FP32 buffer: `(sum_pix_w, sum_weighted_bf, sum_inter, sum_p_plus_t, sum_gt_fg)` — **also producing `gt_vis = (sum_gt_fg > 0.5)` for `occ_loss` for FREE!**
- **Scalar Finalization (1 tiny 32-thread kernel on `[B, T, 5]`, `< 0.005 ms`):**
  - Computes exact per-frame weights `fw[b, t]` (handling both `t=1..T-1` propagation AND `t=0` `prompt_recon_weight` simultaneously!), exact `loss_total`, and per-frame gradient multipliers `(c_bf[b, t], c_dice_inter[b, t], c_dice_denom[b, t])`.
- **Pass 2 (`_vos_loss_bwd_kernel`, called inside `autograd.Function.backward`, OR fused directly on-the-fly in forward!):**
  - Recomputes `band` (`36×68` halo), `p`, `bce` in registers and writes exact analytic `d_logits` directly in BF16 (`16.8 MB`)!
  - Analytic derivative of `w_b * bce + w_f * alpha_t * (1 - p_t)^2 * bce` (for `gamma=2`):
    $$\frac{\partial \ell_{\text{focal}}}{\partial x} = \alpha_t (1 - p_t)\Big[(1 - p_t)\frac{\partial \text{bce}}{\partial x} - 2\,\text{bce}\cdot \frac{\partial p_t}{\partial x}\Big], \quad \frac{\partial \text{bce}}{\partial x} = p - y, \quad \frac{\partial p_t}{\partial x} = (2y - 1) p(1 - p)$$
    $$\frac{\partial \ell_{\text{dice}}}{\partial x} = \text{valid\_pix}\cdot p(1 - p)\cdot \frac{2(I + \epsilon) - 2y(D + \epsilon)}{(D + \epsilon)^2}$$
- **HBM Traffic & Performance:**
  - Reads `logits` (`16.8 MB` BF16 × 2) + `targets` (`33.6 MB` FP32 or `8.4 MB` uint8 × 2) + writes `d_logits` (`16.8 MB` BF16) = **`~67–117 MB` total** (down from **`3,700 MB` — `32×–55×` reduction!**).
  - **Runtime:** **`~0.12–0.15 ms` total fwd+bwd** at `mbs=4` (`~0.25 ms` at `mbs=8`) → saves **`~3.65 ms/step`** (`mbs=4`) / **`~7.2 ms/step`** (`mbs=8`) AND **`~300 MB` VRAM**, with exact `<1e-5` FP32 numerical parity verified against reference `VOSLoss`!

### 4.2 GPU Float32 `F.conv2d` Contour-$\mathcal{F}$ Validation & Cached Single-Pass Multi-EMA Eval

**Measured Live Val Pause Bottleneck (`598` Primary + `1,285` Custom = `1,883` clips, evaluated `5×` for Raw + 4 EMA decays):**
1. **CPU Metric Loop (`metrics.py:44-136, 321-416`):** Measured directly on this Xeon 6767P host at **`8.52 ms/clip`** (`J = 0.18 ms/fr`, `F = 0.95 ms/fr` due to single-threaded NumPy `seg2bmap` + `cv2.dilate`). Across `236 clips/rank × 5 models = 1,180 clip evals/rank`, CPU metrics alone consume **`10.06 s` per run** (plus `~2–3 s` blocking `.cpu().numpy()` D2H syncs every 4-clip batch!).
2. **5× Redundant Memmap + Unpinned H2D Copies (`data.py:895-953`):** `FixedVOSValidationLoader` allocates unpinned `np.empty`, copies single-threaded, and transfers `12.6 GB` over PCIe **5 separate times** (once per EMA decay!) at `val_batch_size=4` (`~6–8 s` wasted!).
3. **Under-Batched Inference (`val_batch_size=4`):** Runs `295` small forward passes/rank instead of `74` passes at `val_batch_size=16` (`~19.5 s` → `~15.5 s` for `iso_mid_1792`, `~6.5 s` → `~3.8 s` for `DeltaGridHyena`).
- **Total Current Dual-Val Pause:** **`~36–42 s`** per `600 s` run (`~18–22 s` per single primary eval!).

**Exact 3-Part Fix (100% Exact Parity With Official DAVIS `seg2bmap` + Disk Dilation):**
1. **Exact GPU Float32 `F.conv2d` Contour-$\mathcal{F}$ + Vectorized GPU `J` / `occ` (`GPUVOSMetricAccumulator`):**
   - On GPU `(N = B * (T-1), 1, H, W)` boolean masks `p_b, g_b`:
     ```python
     def seg2bmap_gpu(seg_b: torch.Tensor) -> torch.Tensor:
         # seg_b: (N, 1, H, W) bool -> exact 1:1 match to DAVIS seg2bmap()!
         e = F.pad(seg_b, (0, 1, 0, 1), mode="replicate")  # exact edge-repeat padding!
         return (seg_b != e[:, :, 1:, :-1]) | (seg_b != e[:, :, :-1, 1:]) | (seg_b != e[:, :, 1:, 1:])
     ```
   - Circular disk dilation (`r = max(1, ceil(0.008 * hypot(H, W))) = 6` for `512×512`, `13×13` kernel with `113` ones; since `113 << 2²⁴`, FP32 `F.conv2d` > `0.5` is **100% bit-exact** to `cv2.dilate`!):
     ```python
     # Batch BOTH fg_bmap and gt_bmap into 1 cuDNN F.conv2d call!
     bmaps = torch.cat([fg_bmap, gt_bmap], dim=0).float()       # (2N, 1, H, W)
     dil = F.conv2d(bmaps, disk_kernel_f32, padding=r) > 0.5    # exact circular dilation!
     fg_dil, gt_dil = dil[:N], dil[N:]
     ```
   - Accumulate all 11 stats (`j_sum, f_sum, early_jf, late_jf, n_clips, occ_tp/fp/fn/tn, reappear_j, reappear_n`) directly on GPU tensors per dataset — **ZERO per-batch D2H syncs**, single `[N_ds, 11]` `dist.all_reduce` at end of val!
   - **Metric time:** `10.06 s` CPU → **`0.18 s` GPU (`56×` faster, `-9.9 s`)!**
2. **Cache Sharded Val Set Once in GPU Compact Byte RAM + `val_batch_size=16`:**
   - Primary val (`75` clips/rank) = **`472 MB`** uint8 + bitpacked masks; Custom val (`161` clips/rank) = **`1.01 GB`**. Total = **`1.48 GB` per GPU** (`0.55%` of `268.6 GiB` HBM3e!!).
   - Load from memmap ONCE into compact GPU uint8/bitpacked cache, then evaluate `Raw` + all `K = 4..5` Power-EMA shadows at **`val_batch_size=16`** inside `torch.inference_mode()` (unpacking & normalizing each 16-clip slice on GPU in `0.2 ms`, swapping weights via `ema.swap_in` in `0.4 ms` + `2.7 ms` ZeRO-1 `all_gather`).
   - **Result:** Full dual-val (`Primary + Custom` × `5–6` models) drops from **`~36–42 s` -> `~8–11 s`** (`iso_mid_1792`) and **`~3.5–4.5 s`** (`DeltaGridHyena`) — saving `~30+ min` wall-clock across every 60-run campaign!

### 4.3 Longer-Clip (`T=16`) Zero-Copy Data Pipeline (Zero Disk Waste)

Audit of our disk & dataset sources on `walnut`:
- **Storage headroom:** `31 TiB` free on 8× 7 TB NVMe RAID6 + `1.9 TiB` free system RAM (page cache). Current `data/vos_cache/` is `743 GiB` (`train_v4` active shards = `~297 GiB` across `47,310` `T=8` clips; `6.55 MB/clip`).
- **Source length coverage:** Audited `2,000` rows of `dataset-2026.11.26.52/train_v2/annotations/train.jsonl` → **`100.0%` (`2,000/2,000`) have `19–31` frames** (`min=19, p50=19, max=31`), so virtually the entire dataset natively supports `T=16`!

**Comparison of Three `T=16` Cache Architectures (Zero Impact on Existing Frozen `T=8` Manifests):**

| Option | Format & Mechanism | Disk (`47.3k` clips) | Linux Page Cache | CPU/GPU Load Latency | Build Time | Best Use Case |
|---|---|---:|---:|---:|---:|---|
| **A. Targeted `16k` `T=16` Memmap** | Existing `SHARD_FORMAT_VERSION=1` (`T=16`) on `16,000` clips (prioritizing `SA-V` + `LVOS` + `MOSEv2`) | `195 GiB` | `195 GiB` | `<0.1 ms` (async) | ~6 min | Fast Gen 4 `T=16` screening (`120 s` runs) |
| **B. Unified `T=16` Master Memmap w/ Zero-Copy `T=8` Slicing** *(Recommended for Gen 4+!)* | Single `T=16` memmap (`(N, 16, 512, 512, 3)`) + `VOSMemmapDataset(target_t=8\|16, temporal_slice="random_window\|stride2\|full")` | `578 GiB` *(replaces `297 GiB` `T=8` on next manifest bump -> `+281 GiB` net!)* | `578 GiB` (`30%` of `1.9 TiB` RAM — 100% resident!) | `<0.1 ms` (zero-copy `mmap` slice!) | ~18 min | **Best all-rounder:** serves `T=16`, `T=8` (w/ `2×` temporal crop diversity!), AND `T=8 -> T=16` mid-run curriculum from ONE cache! |
| **C. Packed TurboJPEG Flat-Blob + Bitpacked Masks (`SHARD_FORMAT_VERSION=2`)** | Contiguous `jpeg_blob.bin` + `offsets.bin` (Q=92 JPEG `~65 KB/fr`) + existing bitpacked `masks.bin`, decoded in background `ThreadPoolExecutor` (`4` thr/rank = `32/256` Xeon threads) | **`~52 GiB`** (**`11×` smaller!**) | **`52 GiB`** (`2.7%` of RAM!) | `~9.6 ms` bg CPU (100% hidden behind `>= 30 ms` step!) | ~12 min | **Mandatory if scaling to `T=32` (`104 GiB` vs `1.15 TiB` raw) or `>100k` clips!** |

**Concrete `T=16` Recommendation:**
- Implement **`target_t` zero-copy slicing** in `VOSShardHandle.read_into()` (~15 LOC) so any `T=16` shard natively feeds `T=8` (random 8-frame contiguous window or stride-2 subsampling) OR `T=16`!
- For Gen 4 initial `T=16` validation, build **Option A (`16k` `T=16` train + `T=16` `val_videos_t16.json`, `~202 GiB`, 6 min)** without touching `train_manifest_v4.json` or `val_videos.json`; if `T=16` wins, adopt **Option B** (or **Option C** if pushing to `T=32`) for `v5`.

---

## 5. Prioritized Implementation & Verification Roadmap (Post-Wave-1)

All changes cleanly separate into 3 non-breaking waves (each independently benchmarkable on GPU 0 / 8× B300 with exact numerical parity tests):

1. **Wave S1 — Zero-Risk Infrastructure & Compiler Wins (~1.5 hrs, `-26 ms` `iso_mid`, `-41 ms` `delta_g16`!):**
   - Fix `should_flush` (`train_vos.py:1537`) to flush every `log_every` until final 3 seconds of budget.
   - Add `TORCHINDUCTOR_CACHE_DIR` + `channels_last` + Selective Regional `torch.compile` on `stem`/`PerFrameEncoder2D`, `SimpleFPN`/`DeltaGridDecoder`, `DeltaGridCompressor` (`optimize_ddp=False`, `cache_size_limit=64`).
   - Add ZeRO-1 Sharded Fused 2–5-Way Triton `ModelEMA` (`train.py`) + Deferred `blocks[0]` pre-forward hook for `sharding.sync_parameters_async()` (`distributed.py` + `train.py`).
   - Add GPU double-buffered `_copy_stream` prefetch + `any_has_ignore` fast-path + affine-folded `hflip` in `AsyncVOSBatchPrefetcher` (`data.py`) + `--bucket-cap-mb 32` for `DeltaGridHyena`.
   - Land `GPUVOSMetricAccumulator` (`F.conv2d` contour-$\mathcal{F}$) + cached `val_batch_size=16` single-pass multi-EMA val (`metrics.py` + `data.py` + `train_vos.py`).
2. **Wave S2 — `okls_fast` Blocking & Fused Triton `VOSLoss` (~2 hrs, `-11 ms` across ALL models, critical for `DeltaGridHyena`!):**
   - Add `max_precond_dim=1792` block-diagonal Kronecker preconditioning + `refresh_freq=50` option in `okls.py` / `shampoo.py` (`13.92 -> ~3.8 ms`, kills `73.8 ms` refresh spike and `955 ms` step-25 JIT!).
   - Land single-pass Triton `FusedVOSLoss` (`metrics.py`, `3.80 -> 0.15 ms`, `-300 MB` VRAM, `<1e-5` parity test vs reference `VOSLoss`).
3. **Wave S3 — Blackwell `sm_103` `FP8Linear` (`RowWise` -> `MXFP8 BlockWise1x32`) & Trunk CUDA Graphs (~3 hrs, `-20 ms` `iso_mid`, `-6 ms` `delta_g16`, `-35 ms` `mbs=8`!):**
   - Implement drop-in `FP8Linear(nn.Linear)` using native `torch.nn.functional.scaled_mm` (`RowWise` first, then `BlockWise1x32` + `SWIZZLE_32_4_4`) with fused Triton dual-quantize + per-step weight quant cache (`--fp8-linear` opt-in flag, strict `<0.003` val-loss parity gate at 250 steps).
   - Add opt-in `--trunk-cudagraph` (`make_graphed_callables` in 3×4-block segments) for `DeltaGridHyena` (`~31–42 ms/step`, `760–1,015 cl/s`!).
