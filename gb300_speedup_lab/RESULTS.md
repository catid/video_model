# Track 1 (`gb300_speedup_lab`) — 1× NVIDIA GB300 Benchmark & Verification Ledger

**Host:** `gemini1` (`1× NVIDIA GB300 256GB`, `sm_103`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`)  
**Software Stack:** `Python 3.13.15` · `PyTorch 2.15.0+cu132` · `CUDA 13.2` · `cuDNN 92600` · `Triton 3.9.0` (exact parity with `walnut`)  
**Anchor Config:** `corrgdn2_v2_2048_l8` (`396.59M` params, `H-G-A-A-H-G-A-A`, `d=2048, L=8, d_ff=7680`, `48/48` MXFP8, `--channels-last-2d`, `B=4, T=8`, `VOSLoss v2`, `hyb_norokls_normuon_v3` AOL+MARS `nesterov_alpha=0.5`, `GPUZClip`, `PowerModelEMA(0.025,0.060,0.105, k=1)`)  
**Harness:** [`benchmarks/bench_corrgdn2.py`](benchmarks/bench_corrgdn2.py) (`8` warmup + `20` CUDA-event timed steady-state steps under exclusive `infra/gpu_lock.sh`)

> **Note on 1× GB300 vs 8× B300 `walnut` timings:** On 1× GB300 (`world_size=1`), `opt` (`~27.0 ms`) runs unsharded across 100% of matrix parameters (vs `~7–8 ms` 8-way ZeRO-1 sharded on `walnut`), and `384²` eager `trunk_fwd` exposes Grace ARM64 Python dispatch overhead. All speedup deltas (`Δ ms/step`, `Δ VRAM`) are measured strictly apples-to-apples against the unpatched 1× GB300 golden baseline below.

---

## 1. Golden Unpatched Baseline (`benchmarks/baseline_gb300.json`)

| Resolution | Median Total | p90 Total | `stem` | `trunk_fwd` | `decoder` | `loss_fwd` | `bwd` | `zclip` | `opt` | `ema` | Peak VRAM | Clips/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`384×384`** (`L=4616`) | **`174.46 ms`** | `175.98 ms` | `9.48` | `39.59` | `11.68` | `7.88` | `71.22` | `0.84` | `26.68` | `6.05` | `43.45 GiB` | `22.93` |
| **`512×512`** (`L=8200`) | **`224.53 ms`** | `235.10 ms` | `14.79` | `39.74` | `17.26` | `3.96` | `113.50` | `0.85` | `26.97` | `6.08` | `61.74 GiB` | `17.82` |
| **Blended (`40/60`)** | **`204.50 ms`** | — | `12.66` | `39.68` | `15.03` | `5.53` | `96.59` | `0.85` | `26.85` | `6.07` | `61.74 GiB` | `19.56` |

---

## 2. Phase-1 Blackwell Diagnostics (`benchmarks/diag_blackwell_baselines.py`)

### Diag A — `FA3D` cuDNN SDPA Audit (`benchmarks/diag_a_fa3d.json`)
- **Finding:** `can_use_cudnn_attention=True` on **BOTH** contiguous `BHLD` and transposed `BLHD` at `L=8200` (`512²`) and `L=4616` (`384²`). Default SDPA dispatches directly to Blackwell native `cudnn_generated_fort_native_sdpa_sm100_flash_{fprop,bprop}_f16` (no FA-2 fallback!).
- `L=8200 BLHD_transposed` (current `FlashAttention3D`): **`1.288 ms` fwd (`1,711 TF`) / `4.276 ms` bwd (`1,288 TF`) / `5.559 ms` tot** (`BHLD_contig`: `5.625 ms`; FA-2: `20.35 ms`).
- `L=4616 BLHD_transposed`: **`0.424 ms` fwd (`1,647 TF`) / `1.332 ms` bwd (`1,310 TF`) / `1.756 ms` tot** (`BHLD_contig`: `1.749 ms`; FA-2: `6.77 ms`).
- **Implication:** No layout-forced `BHLD` transpose is needed for cuDNN. W3 speedups come from fusing Q/K Norm + 2D-RoPE + `v0_resid`, fusing SDPA output transpose directly into `wo`'s MXFP8 quantizer, and FP8 `tcgen05` FlashAttention targeting the `4 × 4.28 ms = 17.1 ms` bwd budget.

### Diag B — P0-3 `384²` `bwd` Anomaly Bisect (`benchmarks/diag_b_p03.json`)
- **Finding:** On solo 1× GB300 (`world_size=1`, no DDP), there is **zero `+24 ms` `bwd` anomaly and zero `20–30 ms` jitter** on `corrgdn2_v2` at `384²`:
  - `corrgdn2_v2_384`: `bwd p10/p50/p90 = [71.61, 71.96, 72.30] ms` (`0.69 ms` spread) vs `corr4d_nos8_384` `[69.68, 69.90, 70.11] ms`.
  - Per-block `384²` bwd: `blk1_G (4.003 ms) + blk5_G (3.756 ms) = 7.759 ms` vs `blk1_A (3.580 ms) + blk5_A (4.182 ms) = 7.762 ms` (identical to `0.003 ms`!).
  - Isolated `GDN2` mixer scales smoothly across `N=576 / 640 / 1024` (`bwd p50 = 5.02 / 6.01 / 6.66 ms`), proving `walnut`'s 8× B300 Stage-1 jitter is **8-rank DDP/NCCL straggler skew / prefetcher stream contention** (Candidate B).
- **Secondary Discovery:** `GDN2` launches many small PyTorch elementwise ops (`elementwise_kernel` is #1 in `GDN2` bwd at `1.43 ms @ 512²`) and exposes `~3 ms/block` CPU launch bubbles at `384²` (`trunk_fwd = 39.59 ms @ 384²` vs `39.74 ms @ 512²`), directly guiding `gdn2_fast.py` fusion.

---

## 3. Standalone Feature Verification & Benchmark Table

*(Each entry added only after independent code audit, 100% pytest parity/gradcheck pass, and exclusive-GPU measurement.)*

| Feature (`--enable`) | Owner | Category | `384²` Total (`Δ ms`) | `512²` Total (`Δ ms`) | Blended `Δ ms` | `512²` VRAM (`Δ GiB`) | Parity / Gate Status | Commit |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `bench-verifier` | Anchor | `174.46 ms` (`—`) | `224.53 ms` (`—`) | `204.50 ms` (`—`) | `61.74 GiB` (`—`) | Golden reference | `0e15fad` |
| `fused_relu2_mxfp8` | `fp8-kernels` | Lossless (P0-K2) | `167.02 ms` (`-7.44`) | `216.41 ms` (`-8.12`) | `-7.84 ms` | `61.75 GiB` (`+0.01`) | `87/87` pytest + `[audit-pass]` | `f8200af` |
| `fused_rmsnorm_qkv_mxfp8` | `fp8-kernels` | Lossless (P0-K3) | `166.17 ms` (`-8.29`) | `212.59 ms` (`-11.94`) | `-10.48 ms` | `60.72 GiB` (`-1.02`) | `87/87` pytest + `[audit-pass]` | `f8200af` |
| `channels_last_1x1,regional_compile` | `compile-stem-worker` | Lossless (P0-1) | `155.35 ms` (`-19.11`) | `212.29 ms` (`-12.24`) | `-14.99 ms` | `53.68 GiB` (`-8.06`) | `10/10` pytest + `[audit-pass]` | `8369686` |
| `opt_ema W6 (k=1)` (`batched_sharded_ema,fused_zclip,unified_aux_conv_normuon,dual_stream_cg_opt`) | `opt-ema-worker` | Lossless (W6) | `161.50 ms` (`-12.96`) | `212.35 ms` (`-12.18`) | `-12.49 ms` | `61.70 GiB` (`-0.04`) | `26/26` pytest + `[audit-pass]` | `6f79d11` |
| `opt_ema W6 (ema_k4)` | `opt-ema-worker` | Lossless* (W6, `<0.03%` EMA drift) | `163.38 ms` (`-11.08`) | `212.17 ms` (`-12.36`) | `-11.85 ms` | `61.70 GiB` (`-0.04`) | `26/26` pytest + `[audit-pass]` | `6f79d11` |
| `fused_vos_loss_v2` | `loss-corr-kernels` | Lossless (P0-K1) | `167.43 ms` (`-7.03`) | `217.74 ms` (`-6.79`) | `-6.89 ms` | `61.75 GiB` (`+0.01`) | `56/56` pytest + `[audit-pass]` | `6f79d11` |
| `gdn2_fast` | `loss-corr-kernels` | Lossless (P0-3/P1-K5c) | `164.89 ms` (`-9.57`) | `213.61 ms` (`-10.92`) | `-10.38 ms` | `60.75 GiB` (`-0.99`) | `20/20` pytest + `[audit-pass]` | pending |

---

## 4. Cumulative Stacked Progression

### 4A. Lossless / Exact-Math Speedup Stack (Zero Architecture Change)

| Stack Stage | Enabled Features | `384²` Total (`Δ ms`) | `512²` Total (`Δ ms`) | Blended (`Δ ms`, Speedup) | `512²` Peak VRAM | Real `train_v4` Loss Parity | Commit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| S0 | `baseline` | `174.46 ms` | `224.53 ms` | `204.50 ms` (`1.00×`) | `61.74 GiB` | Reference (`2.44473`) | `0e15fad` |
| S1 | `fused_relu2_mxfp8,fused_rmsnorm_qkv_mxfp8` | `162.24 ms` (`-12.22`) | `207.97 ms` (`-16.56`) | `189.67 ms` (`-14.83`, `1.078×`) | `60.72 GiB` (`-1.02`) | `2.44458` (`Δ=0.00015`) | `f8200af` |
| S2 | `S1 + channels_last_1x1,regional_compile` | `144.56 ms` (`-29.90`) | `200.37 ms` (`-24.16`) | `178.05 ms` (`-26.45`, `1.149×`) | `52.65 GiB` (`-9.09`) | `2.44076` (`Δ=0.00397`) | `8369686` |
| S3 | `S2 + opt_ema W6 (ema_k4, fused_zclip, unified_aux_conv_normuon, dual_stream_cg_opt)` | `138.98 ms` (`-35.48`) | `194.01 ms` (`-30.52`, p90 `-38.69`) | `172.00 ms` (`-32.50`, `1.189×`) | `52.60 GiB` (`-9.14`) | `2.44063` (`Δ=0.00410`) | `6f79d11` |
| S4 | `S3 + gdn2_fast` | `136.21 ms` (`-38.25`) | `189.27 ms` (`-35.26`) | `168.05 ms` (`-36.45`, `1.217×`) | `51.60 GiB` (`-10.14`) | `2.44191` (`Δ=0.00282`) | pending |

> **Stacking Note (`fused_vos_loss_v2` vs `regional_compile`):** Standalone against eager `VOSLoss`, `fused_vos_loss_v2` wins **`-6.89 ms` blended** (`-7.03 ms @ 384²`, `-6.79 ms @ 512²`, `bwd -5.08 ms @ 512²`). When stacked with `regional_compile` (`CompilableVOSLoss` compiled by Inductor), eager `FusedVOSLossV2` (`S2 + fused_vos_loss_v2`: `148.52 / 201.10 / 180.07 ms`) is `+2.02 ms` slower in median than Inductor-compiled `CompilableVOSLoss` (`178.05 ms`) while tightening `512²` p90 by `-19.5 ms` (`251.87 -> 232.38 ms`). Therefore `fused_vos_loss_v2` is best used when `regional_compile` is disabled (eager mode / dynamic shapes) or compiled end-to-end; S3 keeps Inductor-compiled `CompilableVOSLoss` for fastest steady-state median.

### 4B. Architecture-Accelerated Stack (`RMSNorm2D`, `AsymKV-FA3D`, `PixelShuffle4x`, `2H:4G:2A`, `NVFP4`)

| Stack Stage | Enabled Features | `384²` Total (`Δ ms`) | `512²` Total (`Δ ms`) | Blended (`Δ ms`, Speedup) | `512²` Peak VRAM | Notes / Real-Data Convergence | Commit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *(populated as W4 / NVFP4 milestones pass verification)* | | | | | | | |
