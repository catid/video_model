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
| `gdn2_fast` | `loss-corr-kernels` | Lossless (P0-3/P1-K5c) | `164.89 ms` (`-9.57`) | `213.61 ms` (`-10.92`) | `-10.38 ms` | `60.75 GiB` (`-0.99`) | `20/20` pytest + `[audit-pass]` | `0ebe73e` |
| `corr_hyena_fast` (`AnchorCV2` + `HyenaND3D` fused `dw1d+gate` + `Local4DCorr` TC) | `loss-corr-kernels` | Lossless (M3 P1-K5) | `166.79 ms` (`-7.67`) | `217.53 ms` (`-7.00`, `bwd=109.01`) | `-7.26 ms` | `61.25 GiB` (`-0.49`) | `30/30` pytest + `[audit-pass]` | `f735029` |
| `gaa_flat_concat` | `compile-stem-worker` | Lossless (P1-2) | `168.65 ms` (`-5.81`) | `217.14 ms` (`-7.39`) | `-6.75 ms` | `61.62 GiB` (`-0.12`) | `19/19` pytest + `[audit-pass]` | `2ed699a` |
| `fa3d_fused_prep` | `fp8-kernels` | Lossless (W3 M2a) | `163.80 ms` (`-10.66`) | `213.10 ms` (`-11.43`) | `-11.12 ms` | `60.62 GiB` (`-1.12`) | `114/114` pytest + `[audit-pass]` | `2ed699a` |
| `opt_wave2` (Dynamic-CG Aux + Fast NS/AOL + Fast OKLS) | `opt-ema-worker` | Lossless (W6 Wave-2) | `151.53 ms` (`-22.93`) | `199.63 ms` (`-24.90`, `opt=17.88`) | `-24.11 ms` | `61.74 GiB` (`+0.00`) | `40/40` pytest + `[audit-pass]` | `f488fab` |
| `nvfp4_mlp` (`blocks[0..6]`, `min_m=20000`) | `fp8-kernels` | Quantized (Item #5 NVFP4) | `164.63 ms` (`-9.83`, MXFP8) | `217.67 ms` (`-6.86`, NVFP4) | `-8.05 ms` | `60.68 GiB` (`-1.06`) | `114/114` pytest + `[audit-pass]` | `2ed699a` |
| `nvfp4_fused_rmsnorm` + `cudnn_fp8_sdpa` (Fused `norm2+RHT+NVFP4` & Native `cuDNN 9.26` FP8 SDPA) | `fp8-kernels` | Quantized (W1/W3 Wave-2) | `102.05 ms` (A2b, `-2.48` vs S7) | `156.00 ms` (A2b, `-12.88` vs S7) | `-8.72 ms` (stacked on S7+RMS2D) | `46.85 GiB` (`-2.99` vs S7) | `143/143` pytest + `[audit-pass]` | `2435222` |
| `nvfp4_fused_relu2_wave6` (Fused `ReLU²`+Single-Load `128×128` Delayed-Amax NVFP4 + `nvfp4_mlp` §3.1 `FP32 dw`) | `fp8-kernels` | Quantized (Wave 6A `ult3`/`Gen8`) | **`88.54 ms`** vs `90.72 ms` (**`-2.18 ms`** on `S11-CG+ult3`, `45.2 clips/s`!) | **`133.37 ms`** vs `136.97 ms` (**`-3.60 ms`** on `S11-CG+ult3`, `30.0 clips/s`!) | **`-3.03 ms`** vs Wave-5 NVFP4 (`trunk_fwd -1.63`, `bwd -1.98 ms` @ `512²`!) | **`34.41 GiB` (`+0.00 GiB`!)** | `27/27` + `3/3` pytest (`12.1s`) + `0` spills + `[audit-pass]` | `ad73ed9` |
| `hyena_wave3` + `vos_loss_wave3` (Zero-HBM `HyenaFFTConv2D` v3 + 3-Stream `DWConv2D` + `FastVOSLossV2Wave3` CG) | `loss-corr-kernels` | Lossless (Wave 3) | `105.03 ms` (S8, `trunk -0.38`) | `168.03 ms` (S8, `-0.85` vs S7) | `-0.31 ms` (standalone `-2.08 ms`, `-1.4 GiB` Hyena) | `49.91 GiB` (`-204 MiB` loss) | `36/36` pytest + `[audit-pass]` | `3d0fb89` |
| `hyena_q3_wave7` (Gen 8 `Q3` `HyenaND3D` Pre/Post-FFT Zero-Saved-Intermediate Fusion, `0` spills `17/17`, `SMEM <= 19 KB`, `DDP`-native!) | `loss-corr-kernels` | Lossless (Wave 7C `Q3`) | **`107.31 ms`** vs `110.58 ms` non-CG (**`-3.27 ms`**, `-0.43 GiB`); `S12-CG 96.94 ms` (`-0.64`) | **`150.42 ms`** vs `151.80 ms` non-CG (**`-1.38 ms`**, **`-0.75 GiB`**); `S12-CG 154.41 ms` (`-1.43`) | **`-2.14 ms`** non-CG / **`-1.11 ms`** CG / **`-1.18 ms`** `ult3-W6` (`2×H T=16`: `-2.49 ms / -2.00 GiB`!) | **`47.13 GiB`** (`-0.75` non-CG) / `34.65 GiB` CG | `34/34` pytest (`11.93s`) + `0.0` det + `0` spills + `[audit-pass]` | Wave 7C |
| `trunk_cudagraph` (Per-Block Shared-Pool Trunk CUDA Graphs) | `compile-stem-worker` | Lossless (Wave 3) | `80.08 ms` (A10, `-27.46` vs A9!) | `116.00 ms` (A10b, p90 `-11.4`) | `-9.83 ms` on A9 (`-13.36 GiB` on S7!) | **`36.48 GiB` S8-CG** (`-13.36` vs S7!) | `9/9` pytest + `[audit-pass]` | `3d0fb89` |
| `fused_gn_gelu` (`P1-K6` Lossless Pure-BF16 NHWC `GroupNorm+GELU`) | `loss-corr-kernels` | Lossless (Wave 4 Cross-Pollination) | `105.96 ms` (S9-CG, p90 `-8.48` vs S8!) | `164.80 ms` (S9, `-2.88` vs S8; stem `-5.62 ms`) | `s2` `3.36×` / `-2.00 GiB`; `S9 @ 512²` `-2.88 ms` | **`35.02 GiB` S9-CG** (`-1.46` vs S8-CG, `-26.72` vs S0!) | `21/21` pytest + `[audit-pass]` | `701f844` |
| `stem_decoder_wave5` (`S10` Zero-Cat Split `ConvGNAct` + Pure-Triton 3.9 Fused `SobelBoundaryConvexUpsample2x`, ZERO `RMSNorm2D`!; `060f16e` `devos_skip`/`iter_corr`/`pixelshuffle_4x` preserved!) | `loss-corr-kernels` | Lossless (Wave 5 `S10` + `060f16e` fix) | **`99.37 ms` (S10-CG, `-6.59` vs S9-CG, first sub-`100 ms` pure lossless!)** | **`153.73 ms` (S10, `-11.07` vs S9! `dec 18.45 -> 7.48 ms` `2.47×`!)** | **`-9.41 ms` on `S10-CG` (`-7.18 ms` on `S10`)** | **`34.65 GiB` S10-CG** (`-27.09` vs S0; `S10` `47.89 GiB`, `-0.67` vs S9) | `48/48` pytest on live `060f16e` + `267/267` grad parity + `[audit-pass]` | `d140bf8` |
| `gdn2_core_wave6` (`S11` Zero-Intermediate Register-Fused `GDN2` Core `D=128`, `0 B` `[B,T,H,N,D]` intermediates, `SMEM <= 48 KB`, `use_m3=True` skipped) | `loss-corr-kernels` | Lossless (Wave 6B `S11`) | **`110.58 ms`** vs `111.44 ms` non-CG (`-0.86 ms`, `trunk_fwd -1.18 ms`!) | **`151.80 ms`** vs `152.04 ms` non-CG (**#1 ALL-TIME `512²` PURE LOSSLESS!**, p90 `-1.19 ms`) | **`-0.49 ms`** non-CG `2×G T=8` (`1×G` core `-1.9 ms / -0.55 GiB` `T=8`, **`-4.3 ms / -1.1 GiB` `T=16`**!) | `47.88 GiB` non-CG / `34.65 GiB` CG (`-7.78 / -15.56 GB/step` HBM!) | `15/15` pytest + `0.0` determinism + `[audit-pass]` | `d140bf8` |
| `opt_wave3_syrk_ns` (`auto` BF16 2D-TMA SYRK + Fused `A^2+Poly` / `fp8_hybrid` `D(QQ^T)D`) | `opt-ema-worker` | Lossless / FP8 (Wave 5B) | **`97.75 ms` BF16 / `97.39 ms` FP8** (p90 **`99.89 ms`** on S10-CG!) | **`155.73 ms` BF16 / `155.27 ms` FP8** (`opt 17.42 -> 16.77 / 16.33 ms`) | `-1.57 ms` BF16 / `-1.99 ms` FP8 on S10-CG (`mlp_opt -0.99 / -1.64 ms`) | **`34.65 GiB` (`+0.00` BF16)** / `34.94 GiB` FP8 | `72/72` pytest on `6c29c46` + `0.0` sym + `[audit-pass]` | `bba28c3` |
| `opt_wave4_okls_tma_syrk` (`NorOKLS` 1-Launch Split-Half 2D-TMA Upper-Tri SYRK + FP32 EMA, `0 B` `U_buf`) | `opt-ema-worker` | Lossless (Wave 6C-2) | **`97.55 ms` (p90 `99.95 ms`! first sub-`100 ms` p90 pure-BF16 lossless!)** | **`155.67 ms` (`opt 16.77 -> 16.49 ms`; `attn_opt -0.232 ms` / `1.29–1.32×` micro)** | `-0.12 ms` on `S10-CG+OptW3` (`-2.05 GB/step` `U_buf` HBM deleted!) | **`34.65 GiB` (`+0.00 GiB`!)** | `34/34` pytest (`10.21s`) + `0.0` err/sym + `[audit-pass]` | `d2a236a` |
| `ic2_devos_fast_wave6` (Gen 7B / Gen 8 `S10-PS4x` Stride-2 `2×2` Conv + Coalesced `DeVOS` + `IC2` `c2d` Warp + Zero-Cat Splits) | `opt-ema-worker` | Lossless (Wave 6C-1 Gen7B/8) | `g7a6_2tap_ic2` `T=8`: `39.31` vs `45.33 ms` (`1.153×`, `-0.85 GiB`) | `g7b5_ps4x_ic2`: **`30.39` vs `36.99 ms` (`T=8`, `-6.61 ms`, `-1.22 GiB`)** / **`53.50` vs `71.49 ms` (`T=16`, `-17.99 ms`, `-2.45 GiB`)** | Beats live `060f16e` across every module (`PS4x 2.02–2.10×`, `DeVOS 1.51–1.55×`, `IC2 1.29×` `T=16`) | `-1.22 GiB` (`T=8`) / **`-2.45 GiB`** (`T=16`) | `24/24` pytest (`16.05s`) + `0` breaks + `0` `RMSNorm2D` + `[audit-pass]` | `37c922c` |
| `asymkv_fused_mxfp8` (Fused `AsymKV-FA3D` Shared Dual-Axis MXFP8 + `#166` `min_hw=24`) | `fp8-kernels` | Arch+Kernel (Wave 4 Cross-Pollination) | `99.58 ms` (S9-CG+AsymKV, `-6.38` vs S9-CG!) | `153.06 ms` (S9-CG+AsymKV, `-15.51` vs S9-CG; `4×A -9.50` T=8 / `-13.87` T=16!) | `-11.85 ms` on `S9-CG` (zero `256²` SA-V drop!) | **`34.70 GiB`** (`-0.32` vs S9-CG, `-27.04` vs S0!) | `12/12` pytest + `[audit-pass]` | `701f844` |
| `rmsnorm2d_stem_decoder` | `compile-stem-worker` | Arch-Norm (Item #4b) | `162.64 ms` (`-11.82`) | `211.38 ms` (`-13.15`) | `-12.62 ms` | `54.52 GiB` (`-7.22`) | `10/10` pytest + `[audit-pass]` | `2ed699a` |
| `asymkv_fa3d` | `compile-stem-worker` | Arch (W4 M3) | `173.47 ms` (`-0.99`) | `211.71 ms` (`-12.82`) | `-8.09 ms` | `59.88 GiB` (`-1.86`) | `10/10` pytest + `[audit-pass]` | `2ed699a` |
| `pixelshuffle4x` | `compile-stem-worker` | Arch (W4 M3) | `161.33 ms` (`-13.13`) | `198.88 ms` (`-25.65`) | `-20.64 ms` | `50.09 GiB` (`-11.65`) | `10/10` pytest + `[audit-pass]` | `2ed699a` |
| `preset_2h4g2a` (`3:1` Linear:FA) | `compile-stem-worker` | Arch (W4 M3) | `176.43 ms` (`+1.97`) | `216.03 ms` (`-8.50`) | `-4.31 ms` | `61.38 GiB` (`-0.36`) | `10/10` pytest + `[audit-pass]` | `2ed699a` |
| `preset_sprint_2h2g4a,sprint_vos` (50% token drop `blocks[1..6]`) | `compile-stem-worker` | Arch (Frontier #1 SPRINT) | `165.83 ms` (`-8.63`) | `195.09 ms` (`-29.44`, `bwd=89.21`) | `-21.11 ms` | `56.11 GiB` (`-5.63`) | `10/10` pytest + `[audit-pass]` | `997ee74` |
| `two_tap_decoder` (`4 -> 2` taps `[3, 7]`, pure-BF16 `tap_fuse`) | `compile-stem-worker` | Arch (Arch #5 Wave 2B) | `165.93 ms` (`-8.53`) | `215.93 ms` (`-8.60`, `bwd=109.19`) | `-8.57 ms` | `60.91 GiB` (`-0.83`) | `6/6` pytest + `[audit-pass]` | `2b40bae` |

---

## 4. Cumulative Stacked Progression

### 4A. Lossless / Exact-Math Speedup Stack (Zero Architecture Change)

| Stack Stage | Enabled Features | `384²` Total (`Δ ms`) | `512²` Total (`Δ ms`) | Blended (`Δ ms`, Speedup) | `512²` Peak VRAM | Real `train_v4` Loss Parity | Commit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| S0 | `baseline` | `174.46 ms` | `224.53 ms` | `204.50 ms` (`1.00×`) | `61.74 GiB` | Reference (`2.44473`) | `0e15fad` |
| S1 | `fused_relu2_mxfp8,fused_rmsnorm_qkv_mxfp8` | `162.24 ms` (`-12.22`) | `207.97 ms` (`-16.56`) | `189.67 ms` (`-14.83`, `1.078×`) | `60.72 GiB` (`-1.02`) | `2.44458` (`Δ=0.00015`) | `f8200af` |
| S2 | `S1 + channels_last_1x1,regional_compile` | `144.56 ms` (`-29.90`) | `200.37 ms` (`-24.16`) | `178.05 ms` (`-26.45`, `1.149×`) | `52.65 GiB` (`-9.09`) | `2.44076` (`Δ=0.00397`) | `8369686` |
| S3 | `S2 + opt_ema W6 (ema_k4, fused_zclip, unified_aux_conv_normuon, dual_stream_cg_opt)` | `138.98 ms` (`-35.48`) | `194.01 ms` (`-30.52`, p90 `-38.69`) | `172.00 ms` (`-32.50`, `1.189×`) | `52.60 GiB` (`-9.14`) | `2.44063` (`Δ=0.00410`) | `6f79d11` |
| S4 | `S3 + gdn2_fast` | `136.21 ms` (`-38.25`) | `189.27 ms` (`-35.26`) | `168.05 ms` (`-36.45`, `1.217×`) | `51.60 GiB` (`-10.14`) | `2.44191` (`Δ=0.00282`) | `0ebe73e` |
| S5 | `S4 + gaa_flat_concat + fa3d_fused_prep` | `130.13 ms` (`-44.33`) | `183.23 ms` (`-41.30`, p90 `-49.17`) | `161.99 ms` (`-42.51`, `1.262×`) | `50.34 GiB` (`-11.40`) | `2.44132` (`Δ=0.00341`) | `2ed699a` |
| S6 | `S5 + opt_wave2` | `107.65 ms` (`-66.81`, `1.621×`) | `171.48 ms` (`-53.05`, p90 `-60.94`) | `145.95 ms` (`-58.55`, `1.401×`) | `50.34 GiB` (`-11.40`) | `2.44130` (`Δ=0.00343`, `172.71 ms`) | `f488fab` |
| S7 | `S6 + corr_hyena_fast` | **`104.53 ms` (`-69.93`, `1.669×`)** | `168.88 ms` (`-55.65`, p90 `-64.93`) | `143.14 ms` (`-61.36`, `1.429×`) | `49.84 GiB` (`-11.90`) | `2.43987` (`Δ=0.00486`, `168.38 ms`) | `f735029` |
| S8 | `S7 + hyena_wave3 + vos_loss_wave3` | `105.03 ms` (`-69.43`, `1.661×`) | `168.03 ms` (`-56.50`, p90 `-64.05`) | **`142.83 ms` (`-61.67`, `1.432×`)** | `49.91 GiB` (`-11.83`) | `2.44486` (**`Δ=0.00013`**, `168.82 ms`) | `3d0fb89` |
| S8-CG | `S7 + trunk_cudagraph` (Min-VRAM Pure Lossless!) | `107.86 ms` (p90 `109.85`, `-5.17`) | `171.57 ms` (p90 `173.40`) | `146.09 ms` (`1.400×`) | `36.48 GiB` (`-25.26`) | Pure lossless `-13.36 GiB` VRAM vs S7 (`0.0` parity) | `3d0fb89` |
| S9 | `S8 + fused_gn_gelu` (`P1-K6` Lossless NHWC GroupNorm+GELU, `be4ca92`) | `109.89 ms` (vs `S8` `104.50` on `be4ca92`) | `164.80 ms` (`-59.73`, `-2.88` vs `S8`) | `142.84 ms` (`1.432×`) | `48.56 GiB` (`-13.18`, `-0.72` vs `S8`) | Real `train_v4`: `2.06369` vs `S8` `2.06122` (`Δ=+0.00247`, `165.62 ms`) | `701f844` |
| S9-CG | `S9 + trunk_cudagraph` (Wave 4 Min-VRAM Pure Lossless) | `105.96 ms` (p90 `108.20`) | `168.57 ms` (`-3.00` vs `S8-CG`) | `143.52 ms` (`1.425×`) | `35.02 GiB` (`-26.72` vs S0, `-1.46` vs `S8-CG`) | 100% pure lossless original `GroupNorm` math (`33.67 GiB @ 384²`) | `701f844` |
| S10 | `S9 + stem_decoder_wave5` (Zero-Cat `ConvGNAct` + Fused Triton `SobelConvexUp2x`) | `108.56 ms` (`-65.90`, `1.607×`) | **`153.73 ms` (`-70.80`, `-11.07` vs `S9`!! `1.461×`)** | `135.66 ms` (`-68.84`, `1.507×`) | `47.89 GiB` (`-13.85`, `-0.67` vs `S9`) | Real `train_v4`: **`152.86 ms`**, step-0 `Δ=0.000021`, `267/267` grad parity (`dec 18.65 -> 7.47 ms` `2.50×`!) | `7285e23` |
| S10-CG | `S10 + trunk_cudagraph` (Wave 5 Min-VRAM Pure Lossless) | `99.37 ms` (`-75.09`, `1.756×`, p90 `102.00`) | `157.26 ms` (`-67.27`, `-11.31` vs `S9-CG`) | `134.11 ms` (`-70.39`, `1.525×`) | **`34.65 GiB` (`-27.09` vs S0!!)** | First sub-`100 ms` `384²` & `>1.52×` pure lossless stack (`17/17` `GroupNorm`, `0` `RMSNorm2D`) | `7285e23` |
| S10-CG+OptW3 | `S10-CG + opt_wave3_syrk_ns` (Wave 5B Pure Lossless) | `97.75 ms` (`-76.71`, `1.785×`) *(FP8: `97.39 ms`, p90 `99.89`)* | `155.73 ms` (`-68.80`, `1.442×`) *(FP8: `155.27 ms`)* | `132.54 ms` (`-71.96`, `1.543×`) *(FP8: `132.12 ms` `1.548×`)* | `34.65 GiB` (`-27.09`, `+0.00`) | `opt 17.42 -> 16.77 ms` BF16 / `16.33 ms` FP8, `0.0` SYRK symmetry, `17/17` `GroupNorm` | `bba28c3` |
| S10-CG+OptW4 | `S10-CG+OptW3 + opt_wave4_okls_tma_syrk` (**#1 ALL-TIME BLENDED PURE LOSSLESS CHAMPION!!**) | **`97.55 ms` (`-76.91`, `1.788×`, p90 `99.95`!!)** | `155.67 ms` (`-68.86`, `1.442×`, p90 `157.52`) | **`132.42 ms` (`-72.08`, `1.544×`!!)** | **`34.65 GiB` (`-27.09`, `+0.00`!)** | `opt 16.45/16.49 ms` (`-10.48 ms` vs S0!), `0.0` err/sym, `-2.05 GB/step` `U_buf` HBM! | `d2a236a` |
| S11 | `S10 + OptW3 + OptW4 + gdn2_core_wave6` (Wave 6B Non-CG Pure Lossless) | `110.58 ms` (`-0.86` vs `S10+OptW4`, `trunk_fwd -1.18 ms`) | `151.80 ms` (`-72.73`, `1.479×`, p90 `154.95`) | `135.31 ms` (`-0.49` vs `S10+OptW4` non-CG) | `47.88 GiB` (`-13.86`) | `0 B` `[B,T,H,N,D]` GDN2 intermediates (`-7.78 / -15.56 GB/step` HBM!), `17/17` `GroupNorm` | `d140bf8` |
| S11-CG | `S10-CG+OptW4 + gdn2_core_wave6` (Wave 6B Min-VRAM Pure Lossless) | `97.58 ms` (`-76.88`, `1.788×`) | `155.84 ms` (`-68.69`, `1.441×`) | `132.53 ms` (`-71.97`, `1.543×`) | `34.65 GiB` (`-27.09`) | Matches `S10-CG+OptW4` within `0.11 ms` on `2×G T=8` CG; scales to `-8.6/-17.2 ms` on `T=16` (`2×G`/`4×G`)! | `d140bf8` |
| S12 | `S11 + hyena_q3_wave7` (**#1 ALL-TIME `512²` PURE LOSSLESS CHAMPION!!**) | `107.31 ms` (`-3.27` vs S11, `35.21 GiB` `-0.43`) | **`150.42 ms` (`-74.11`, `1.493×`!! p10 `149.67`, p90 `153.17`)** | `133.17 ms` (`-2.14` vs S11 non-CG!) | **`47.13 GiB` (`-14.61`, `-0.75` vs S11!)** | `Q3` zero-saved-intermediate Hyena (`-1.0 / -2.0 GiB` saved, `0` CUDAGraph required, `DDP`-native!) | Wave 7C |
| S12-CG | `S11-CG + hyena_q3_wave7` (**#1 ALL-TIME BLENDED PURE LOSSLESS CHAMPION!!**) | **`96.94 ms` (`-77.52`, `1.800×`!! p90 `99.27`, `41.3 clips/s`)** | **`154.41 ms` (`-70.12`, `1.454×`, `-1.43` vs S11-CG!)** | **`131.42 ms` (`-73.08`, `1.556×`!!)** | **`34.65 GiB` (`-27.09`!)** | First `1.80×` `384²` & `1.556×` blended pure lossless (`17/17` `GroupNorm`, `0` `RMSNorm2D`, `0` spills!) | Wave 7C |

> **Stacking Note (`fused_vos_loss_v2` vs `regional_compile`):** Standalone against eager `VOSLoss`, `fused_vos_loss_v2` wins **`-6.89 ms` blended** (`-7.03 ms @ 384²`, `-6.79 ms @ 512²`, `bwd -5.08 ms @ 512²`). Under `regional_compile`, even compiled `FusedVOSLossV2` (`4.15/4.36 ms`) trails Inductor-compiled `CompilableVOSLoss` (`2.12/2.30 ms`) while using `4.3×` less loss VRAM (`71 MiB` vs `304 MiB`); S3–S6 keep `CompilableVOSLoss` for fastest steady-state latency and `fused_vos_loss_v2` remains the optimal eager / dynamic-shape drop-in.
> **Stacking Note (`triton_fp8_fa` vs `cuDNN 9.26`):** Per M2b audit (`#54`), `cuDNN 9.26` native `sm_100` BF16 SDPA (`5.08 ms @ L=8200`) beats Triton 3.9 `tl.dot_scaled` MXFP8 FA due to Triton 3.9 warp-specialization limits; `triton_fp8_fa` is wired as an opt-in reference only.

### 4B. Architecture-Accelerated Stack (`RMSNorm2D`, `NVFP4`, `AsymKV-FA3D`, `2H:4G:2A`, `PixelShuffle4x`, `SPRINT-VOS`, `LateTailSWA`)

| Stack Stage | Enabled Features | `384²` Total (`Δ ms`) | `512²` Total (`Δ ms`) | Blended (`Δ ms`, Speedup) | `512²` Peak VRAM | Notes / Real-Data Convergence | Commit |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| A1 | `S5 + rmsnorm2d_stem_decoder` | `130.05 ms` (`-44.41`) | `180.82 ms` (`-43.71`) | `160.51 ms` (`-43.99`, `1.274×`) | `49.05 GiB` (`-12.69`) | Pure-BF16 stem/dec (`bwd=93.03 ms`, finite) | `2ed699a` |
| A2 | `A1 + nvfp4_mlp` (`blocks[0..6]`) | `128.55 ms` (`-45.91`) | `178.88 ms` (`-45.65`) | `158.74 ms` (`-45.76`, `1.288×`) | `47.98 GiB` (`-13.76`) | Real `train_v4`: `2.3753 -> 2.7036` (`181.11 ms`, finite) | `2ed699a` |
| A2b | `S7 + rmsnorm2d + nvfp4_mlp + nvfp4_fused_rmsnorm + cudnn_fp8_sdpa` (100% Dense `2H:2G:4A`!) | `102.05 ms` (`-72.41`, `1.710×`) | `156.00 ms` (`-68.53`, `1.439×`) | `134.42 ms` (`-70.08`, `1.521×`) | `46.85 GiB` (`-14.89`) | Real `train_v4`: `2.3711 -> 2.7101` (`157.34 ms`, `-12.88 ms` & `-2.99 GiB` vs S7!) | `2435222` |
| A3 | `A2 + preset_2h4g2a + asymkv_fa3d` (Tier-1) | `131.97 ms` (`-42.49`) | `173.29 ms` (`-51.24`) | `156.76 ms` (`-47.74`, `1.305×`) | `47.20 GiB` (`-14.54`) | `3:1` Linear:FA + AsymKV (`bwd=80.45 ms`, finite) | `2ed699a` |
| A4 | `A3 + pixelshuffle4x` (Full Tier-2) | `128.76 ms` (`-45.70`) | `149.15 ms` (`-75.38`, `1.505×`) | `140.99 ms` (`-63.51`, `1.450×`) | `42.06 GiB` (`-19.68`) | Real `train_v4`: `2.6784 -> 2.6626` (`150.24 ms`, finite) | `2ed699a` |
| A5 | `A4 + opt_wave2 + late_tail_swa` | `111.39 ms` (`-63.07`, `1.566×`) | `125.47 ms` (`-99.06`, `1.790×`) | `119.84 ms` (`-84.66`, `1.706×`) | `37.63 GiB` (`-24.11`) | Real `train_v4`: `2.7113 -> 2.6860` (`125.78 ms`, finite) | `f488fab` |
| A5b | `A5 + corr_hyena_fast + nvfp4_fused_rmsnorm` (Dense Tier-2 Wave-2) | `107.02 ms` (`-67.44`, `1.630×`) | `122.27 ms` (`-102.26`, `1.836×`) | `116.17 ms` (`-88.33`, `1.760×`) | `37.12 GiB` (`-24.62`) | Zero token drop, `bwd=64.57 ms`, finite | `2435222` |
| A6 | `S6 + rmsnorm2d + preset_sprint_2h2g4a + sprint_vos + late_tail_swa` | `119.11 ms` (`-55.35`) | `142.26 ms` (`-82.27`, `1.578×`) | `133.00 ms` (`-71.50`, `1.538×`) | `41.38 GiB` (`-20.36`) | SPRINT 50% drop, full 4×FA3D + full s=2 dec (`bwd=76.70 ms`) | `997ee74` |
| A7 | `A6 + pixelshuffle4x` (SPRINT `2H:2G:4A` + PS4x Frontier) | `111.32 ms` (`-63.14`, `1.567×`) | `118.03 ms` (`-106.50`, `1.902×`) | `115.35 ms` (`-89.15`, `1.773×`) | `36.30 GiB` (`-25.44`) | Real `train_v4`: `2.4509 -> 2.5409` (`118.42 ms`, finite; all 4×FA3D intact!) | `997ee74` |
| A8 | `A7 + two_tap_decoder` (SPRINT `2H:2G:4A` + PS4x + 2-Tap) | `112.66 ms` (`-61.80`, `1.549×`) | `118.15 ms` (`-106.38`, `1.900×`) | `115.95 ms` (`-88.55`, `1.764×`) | `35.98 GiB` (`-25.76`) | `bwd` `-0.61 ms` (`62.72 ms`), `-0.32 GiB` VRAM (`< 36 GiB`!) | `2b40bae` |
| A9 | `A7 + corr_hyena_fast` (SPRINT `2H:2G:4A` + PS4x + M3) | `107.54 ms` (`-66.92`, `1.622×`) | **`114.34 ms` (`-110.19`, `1.964×`)** | `111.62 ms` (`-92.88`, `1.832×`) | `35.80 GiB` (`-25.94`) | `bwd=60.19 ms`, all 4×FA3D intact, zero NVFP4, finite | `f735029` |
| A10 | `A9 + trunk_cudagraph` (SPRINT `2H:2G:4A` + TrunkCG) | `80.08 ms` (`-94.38`, `2.179×`) | `117.55 ms` (p90 `118.72`) | `102.56 ms` (`-101.94`, `1.994×`) | **`29.66 GiB` (`-32.08`!!)** | Real `train_v4`: `2.4526 -> 2.5410` (`118.22 ms`, **`25.04 GiB`**!) | `3d0fb89` |
| A10b | `SPRINT 2H:4G:2A + PS4x + M3 + trunk_cudagraph` | `80.46 ms` (`-94.00`, `2.168×`) | `116.00 ms` (p90 **`117.10`**) | `101.79 ms` (`-102.71`, `2.009×`) | **`29.66 GiB` (`-32.08`!!)** | Wipes out `+11.7 ms` Grace CPU bubble -> beats `2H:2G:4A`! | `3d0fb89` |
| A11 | `A10b + hyena_wave3 + vos_loss_wave3` (Ultimate Frontier, `RMSNorm2D`*) | `80.09 ms` (`-94.37`, `2.178×`) | `116.17 ms` (p90 `117.76`) | `101.74 ms` (`-102.76`, `2.010×`) | `29.73 GiB` (`-32.01`) | *Superseded by `A12` (uses `RMSNorm2D`, `-3.3 pp` HMM regression) | `3d0fb89` |
| A11b | `A10 + hyena_wave3 + vos_loss_wave3` (All 4× `FA3D`, `RMSNorm2D`*) | `79.81 ms` (`-94.65`, `2.186×`, `50.1 clips/s`) | `118.53 ms` (p90 `120.03`) | `103.04 ms` (`-101.46`, `1.985×`) | `29.73 GiB` (`-32.01`) | *Superseded by `A12b` (uses `RMSNorm2D`, `-3.3 pp` HMM regression) | `3d0fb89` |
| S9-CG+AsymKV | `S9-CG + asymkv_fused_mxfp8` (`min_hw=24`, 100% Dense Query + Intact `GroupNorm`!) | `99.58 ms` (`-74.88`, `1.752×`) | `153.06 ms` (`-71.47`, `1.467×`) | `131.67 ms` (`-72.83`, `1.553×`) | `34.70 GiB` (`-27.04`) | Sub-`100 ms` @ `384²`, `-15.51 ms` @ `512²` vs S9-CG, `0` `RMSNorm2D`, `0` token drop | `eb087db` |
| S10-CG+AsymKV | `S10-CG + asymkv_fused_mxfp8` (Wave 5 Dense-Query Zero-Token-Drop) | `93.73 ms` (`-80.73`, `1.861×`, p90 `96.29`) | `141.21 ms` (`-83.32`, `1.590×`, `-11.85` vs S9-CG+AsymKV) | `122.22 ms` (`-82.28`, `1.673×`) | `34.41 GiB` (`-27.34`) | `dec=4.28/7.30 ms`, `17/17` `GroupNorm`, `0` `RMSNorm2D`, `0` token drop | `7285e23` |
| S11-CG+AsymKV | `S11-CG + asymkv_fused_mxfp8` (Wave 6B MXFP8 Dense-Query + Intact `GroupNorm`) | `92.00 ms` (`-82.46`, `1.896×`, `43.5 clips/s`, p90 `94.70`) | `139.94 ms` (`-84.59`, `1.604×`) | `120.77 ms` (`-83.73`, `1.693×`) | `34.41 GiB` (`-27.34`) | `opt=16.41 ms`, `dec=4.27/7.29 ms`, `17/17` `GroupNorm`, `0` `RMSNorm2D`, `0` token drop | `d140bf8` |
| S11-CG+ult3-W5 | `S11-CG+AsymKV + nvfp4_mlp_m10k (FP32 dw) + nvfp4_fused_rmsnorm + cudnn_fp8_sdpa` (Wave-5 NVFP4 Control) | `90.72 ms` (`-83.74`, `1.923×`, `44.1 clips/s`) | `136.97 ms` (`-87.56`, `1.639×`, `29.2 clips/s`) | `118.47 ms` (`-86.03`, `1.726×`) | `34.41 GiB` (`-27.34`) | `ult3` Blackwell Precision Law (`FP32 dw`, `17/17` `GroupNorm`, `0` token drop) | `ad73ed9` |
| S11-CG+ult3-W6 | `S11-CG+ult3-W5 + nvfp4_fused_relu2_wave6` (Wave 6A Dense-Query + Intact `GroupNorm`) | `88.54 ms` (`-85.92`, `1.970×`, p90 `90.89`, `45.2 clips/s`) | `133.37 ms` (`-91.16`, `1.684×`, p90 `135.46`, `30.0 clips/s`) | `115.44 ms` (`-89.06`, `1.772×`, `-3.03 ms` vs W5) | `34.41 GiB` (`-27.34`, `+0.00` vs W5) | `trunk_fwd=13.77/21.70 ms`, `bwd=47.24/77.23 ms`, `FP32 dw`, `17/17` `GroupNorm`, `0` token drop | `ad73ed9` |
| S12-CG+ult3-W6 | `S11-CG+ult3-W6 + hyena_q3_wave7` (**#1 ALL-TIME 100% DENSE-QUERY + INTACT `GroupNorm` CHAMPION!!**) | **`87.69 ms` (`-86.77`, `1.989×`!! p90 `90.00`, `45.6 clips/s`!)** | **`131.98 ms` (`-92.55`, `1.701×`!! p90 `134.16`, `30.3 clips/s`!)** | **`114.26 ms` (`-90.24`, `1.790×`!! `-1.18 ms` vs S11!)** | **`34.41 GiB` (`-27.34`!!)** | **First `>30 clips/s` `512²` Dense-Query (`trunk_fwd=13.39/21.19 ms`, `bwd=46.86/76.36 ms`, `17/17` `GroupNorm`)!!** | Wave 7C |
| A12 | `SPRINT 2H:4G:2A + PS4x + fused_gn_gelu + TrunkCG + LateTailSWA` (**ZERO `RMSNorm2D`!**) | **`80.56 ms` (`-93.90`, `2.166×`)** | **`116.66 ms` (`-107.87`, `1.925×`)** | **`102.22 ms` (`-102.28`, `2.001×`!!)** | **`29.73 GiB` (`-32.01`!!)** | **PRODUCTION SPRINT `3:1` CHAMPION:** `2.001×` blended, intact `GroupNorm` (`+0.48 ms` / `+0.00 GiB` vs A11!) | `eb087db` |
| A12b | `SPRINT 2H:2G:4A + PS4x + fused_gn_gelu + TrunkCG + LateTailSWA` (**All 4× `FA3D`, ZERO `RMSNorm2D`!**) | **`80.09 ms` (`-94.37`, `2.178×`)** | **`118.34 ms` (`-106.19`, `1.897×`)** | **`103.04 ms` (`-101.46`, `1.985×`)** | **`29.73 GiB` (`-32.01`!!)** | **PRODUCTION SPRINT `4×FA` CHAMPION:** Exact `0.00 ms` / `0.00 GiB` parity with A11b, intact `GroupNorm`! | `eb087db` |

> **IMPORTANT Accuracy Callout (Track 2 Dual-Val Bisect `arm0..arm9`):** Do **NOT** deploy `rmsnorm2d_stem_decoder` in production — controlled 180s iso-time Dual-Val bisects (`gb300_frontier_archs/transfer_ablations/results/TRANSFER_ABLATION_RESULTS.md`) proved `RMSNorm2D` replacing `GroupNorm` in stem/decoder causes a **`-3.3 pp` HMM-Bayes regression**, whereas **keeping original `GroupNorm`** makes **`AsymKV-FA3D` (`+0.80 pp` HMM -> `40.03%`)**, **`SPRINT 2H:2G:4A` (`+0.58 pp` HMM / `+0.70 pp` Raw / `+0.69 pp` SA-V)**, and **`2H:4GDN2:2A` (`+0.47 pp` Raw / `#1 LVOS 34.90%`)** ALL verified accuracy + speed winners!

> **Stacking Note (`SPRINT-VOS` `2H:2G:4A` vs `2H:4G:2A + NVFP4`):** On `T=8, 512²`, `A7` (`preset_sprint_2h2g4a + pixelshuffle4x`, `118.03 ms`, `36.30 GiB`) outperforms `preset_sprint_2h4g2a + nvfp4_mlp` (`131.46 ms`, `36.02 GiB`, `bench_a7_frontier_sprint.json`) by **`-13.43 ms`** while keeping all 4 `FA3D` blocks and zero NVFP4 quantization: (1) eager `_gdn2_sparse_post_qkv` adds `~5.5 ms/block` Grace ARM64 Python dispatch overhead in `trunk_fwd` (`20.91 ms` @ 2 GDN2 vs `32.57 ms` @ 4 GDN2), and (2) under SPRINT `50%` token drop `M_sub = 4×4616 = 18,464 < nvfp4_mlp min_m=20000`, so middle blocks skip NVFP4 while disabling `fused_norm2_mxfp8`. Using `2H:2G:4A` MXFP8 under SPRINT gives the fastest frontier!

---

## 5. `T=16` Long-Horizon Scaling Proof (`compile_stem/decoder_2tap_and_t16.py`)

Verified independently on real `396M` `corrgdn2_sprint_2048_l8` (`512×512, B=2, T=16`, MXFP8 + P0-K2/K3 + 2-Tap + PixelShuffle4x, fwd+bwd CUDA events, `0` graph breaks / `0` Dynamo recompiles across sparse `T=16` -> dense `T=16` cooldown -> BF16 cooldown -> variable-`T` (`T=8/16`) odd-aspect eval):

| `T=16, B=2, 512²` Mode | Sequence Length | Fwd+Bwd Median | Speedup vs Dense `T=16` | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| Dense `T=16` | `L=16,392` | `194.89 ms` | `1.000×` | `14.31 GiB` |
| `AsymKV-FA3D` (`avg`) | `L_kv=4,872` | `168.09 ms` (`-26.80 ms`) | `1.159×` | `16.86 GiB` |
| **`SPRINT-VOS` (`50%`)** | `L_sub=8,712` | **`156.50 ms` (`-38.39 ms`)** | **`1.245×`** | **`14.17 GiB`** |

---

## 6. `walnut` 1-Call Drop-In Lifecycle & 100-Step Real-Data Convergence Parity (`walnut_dropin/`)

Verified independently via `tests/test_walnut_dropin.py` (**`8/8` PASSED in `47.67s`**) + `[audit-pass]` (`#92`): `384² -> 512²` ProgRes (`0` steady recompiles), per-step annealed `VOSLoss v2` scalars (`0` recompiles), variable-aspect real `eval_eager_guard` (`0` cache growth, `0` eval/post-val recompiles), Step-90% `FP8+NVFP4 -> BF16` cooldown (`0` recompiles), bit-exact (`0.0`) EMA/SWA restore, and mock 8-GPU `SplitPhaseShardingPlan` BF16 `all_gather` parity. See [`walnut_dropin/WALNUT_INTEGRATION_GUIDE.md`](walnut_dropin/WALNUT_INTEGRATION_GUIDE.md) and [`walnut_dropin/convergence_parity_report.md`](walnut_dropin/convergence_parity_report.md):

| 100-Step `train_v4` `512²` Config (`seed=42`, `400` real clips + `96` real `val_videos`) | `512²` Median | Peak VRAM | Mean Last-10 Loss | Live Val Loss | Best EMA/SWA `J&F` | Recompiles (Steady / Cooldown) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`PowerModelEMA k=1`) | `220.12 ms` | `63.36 GiB` | `2.244398` | `2.3477` | `15.18%` (`0.025`) | `0 / 0` |
| **`s6_lossless`** (`ShardedPowerModelEMA k=4`) | **`174.67 ms` (`1.260×`)** | **`52.98 GiB` (`-10.38`)** | **`2.244419` (`Δ=+0.000021`)** | **`2.3397` (`-0.0080`)** | `14.88%` (`0.105`) | `0 / 0` |
| `s6_rmsnorm2d` (MXFP8 control) | `169.41 ms` | `51.64 GiB` | `2.246399` | `2.2316` | `10.92%` (`0.025`) | `0 / 0` |
| **`a2_nvfp4`** (`blocks[0..6]` NVFP4 + 10% BF16 cooldown) | **`170.90 ms`** | **`51.64 GiB`** | `2.249724` (`+0.15%`) | **`2.2052` (`-0.0264`)** | `10.60%` (`0.025`) | `0 / 0` (`48` FP8 + `7` NVFP4) |
| **`s6_late_tail_swa`** (BF16 SR last 15% steps `86..100`) | `176.15 ms` | **`49.29 GiB` (`-14.07`)** | `2.244385` | **`2.3182` (SWA)** | `14.51%` (`swa`) | `0 / 0` |
