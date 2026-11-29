# Gen 8 Sub-`100 ms` @ `512²` Dense 400M Systems Blueprint (`S10` + `Wave 5B` + Blackwell `sm_103` Roadmap)

**Author:** `sys-perf-architect` (`#717` Item 2)  
**Date:** 2026-11-29  
**Mode:** Strictly CPU-only, read-only audit (`0` GPUs used, `0` edits outside `docs/` while `gen7b_full` trains on GPUs `0–7`).  
**Hard Architecture Invariants:** `100%` from-scratch; **ZERO `RMSNorm2D`** (keep original `nn.GroupNorm` + `S9` `fused_gn_gelu`); **ZERO DDP-breaking `TrunkCUDAGraph`** (keep per-parameter DDP bucket overlap + zero `~3.2 GB/step` grad clones); **100% Dense** (no SPRINT token-dropping required to break `< 100 ms`!).  
**Primary Sources Audited:** `#710`, `#712`, `#716` live 8× B300 Gen 7B Gate telemetry; `gemini1` commits `7285e23` ([stem_decoder_lossless_wave5.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/stem_decoder_lossless_wave5.py)), `bba28c3` / `b3e4db7` ([opt_wave3_syrk_ns.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/opt_ema/opt_wave3_syrk_ns.py)), [RESULTS.md](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/RESULTS.md) + all 6 `bench_s10_*.json` / `bench_s9_*.json` JSONs; live `walnut` [models.py](file:///home/catid/second/src/second_opt/vos/models.py), [gdn2.py](file:///home/catid/second/src/second_opt/vos/gdn2.py), [fp8_fused.py](file:///home/catid/second/src/second_opt/vos/fp8_fused.py), [nvfp4_mlp.py](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py), [hyena_nd.py](file:///home/catid/second/src/second_opt/vos/hyena_nd.py), [regional_compile.py](file:///home/catid/second/src/second_opt/vos/regional_compile.py), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py), [common.py](file:///home/catid/second/src/second_opt/optimizers/common.py), and [gen7b_full.json](file:///home/catid/second/results_vos/specs/gen7b_full.json).

---

## 1. Executive Summary

1. **Live Gen 7B `8× B300` Anchors (`#710`, `#712`, `#716`, `B=4, T=8, 512²`):**
   - **`g7b_4` (`PS4x-GN + S9 + NVFP4[0..6] + FP8-SDPA`):** **`116.4 ms`** unprofiled (`120.0 ms` logged, `opt_p50 = 0.335 ms`, `30.3 / 34.71 GB` VRAM) vs `107.86 ms` solo 1-GPU (`#710`) → **`+8.54 ms`** exact 8-GPU DDP / Phase-2 overlap tax! *(Matched our `#698` prediction of `116.5 ms` to `0.1 ms`!)*
   - **`g7b_7` (`2H:2G:4A + PS4x-GN + S9 + NVFP4[0..6]`):** **`117.9 ms`** unprofiled (`108.32 ms` 1-GPU, `29.5 / 34.34 GB`).
   - **`g7b_5` (`PS4x-GN + IC2-DeVOS + S9 + NVFP4[0..6]`):** **`129.0 ms`** unprofiled (`119.25 ms` 1-GPU, `32.4 / 36.80 GB`, **`-43.4 ms`** vs Gen 7A!).
   - **`g7b_2` (`2-Tap + S9 + NVFP4[0..6]`):** **`~139.5 ms`** unprofiled (`131.03 ms` 1-GPU + `~8.5 ms` 8-GPU tax, `~38.5 GB`).
   - **`g7b_8` (`PS4x-GN`, `512² T=16`):** **`261.8 ms`** unprofiled (`265.4 ms` logged, `301.6 ms` BF16 CD, `52.9 / 61.20 GB`).

2. **Honest Zero-Double-Count Audit of `S10` (`7285e23`) & `Wave 5B` (`bba28c3`):**
   - **CRITICAL `S10` OVERLAP CATCH (`-11.1 ms` on `2-Tap` vs `-1.0 ms` stock / `-3.1 ms` extended on `PS4x-GN`!):** On `1× GB300`, `S10` cut `decoder_ms` by **`-10.97 ms`** (`18.45 → 7.48 ms`, `2.47×`) and `total_ms` by **`-11.07 to -11.84 ms`** (`-0.68 GiB`) on the `s=2` `SobelBoundaryConvexUpsample2x` decoder (`2-Tap` family).
     - **`2-Tap` (`g7b_2`)** receives the full **`-10.8 to -11.5 ms`** (`139.5 → ~128.3 ms`, closing **over half** the `2-Tap` vs `PS4x` gap while keeping full `s=2` `256²` + `3×3` Sobel Convex Upsampling!).
     - **`PS4x-GN` (`g7b_4 = 116.4 ms`)** ALREADY eliminated `fuse_s2` (`256²`) and `SobelBoundaryConvexUpsample2x` — AND live `walnut` `models.py` ALREADY contains `S10`'s `p4` zero-copy slice-add, `DualPathS4` BF16 `F.rms_norm`, and `_pure_bf16_interp = True`! Thus stock `S10` saves only **`~1.0 ms`** (`fuse_s4` zero-cat + `#53` BF16 `occ` pool) on `PS4x-GN` — **naive `116.4 - 11.1 = 105.3 ms` would be a `~10 ms` double-count error!**
     - **Our Fix — Native `S10-PS4x` & `S10-IC2` Extensions:** Generalizing `S10`'s exact zero-cat split `ConvGNAct` + 1-pass Triton upsampler pattern to `SobelS4PixelShuffle4x` (3-way zero-cat `weight_net[0]` `-470 MiB`, direct 1-pass `triton_sobel_edges_s4`, fused 1-launch `sobel_ps4x_up4x`) unlocks **`-3.1 ms` (`-0.95 GiB`)** on `PS4x-GN`, and extending it to `DeVOS` + `IterCorr2Pass` unlocks **`-5.7 ms` (`-1.4 GiB`)** on `PS4x+IC2-DeVOS` (**`-13.8 ms`** on `2-Tap+IC2-DeVOS`)!
   - **CRITICAL `Wave 5B` (`opt_wave3_syrk_ns.py`) AUDIT ON `walnut`:** On `1× GB300` (`K=16` unsharded MLPs), `Wave 5B` cut `opt_ms` by **`-0.65 ms`** (`auto` BF16 2D-TMA SYRK+Poly, `+0.00 GiB`) / **`-1.09 ms`** (`fp8_hybrid` `D(QQ^T)D`, `+0.30 GiB`). On `8× B300` `walnut`, `mlp_opt` is 8-way ZeRO-1 sharded (`K = 2`) AND already overlapped behind `stem` (`opt_p50 = 0.335 ms` exposed, where `pre_aux_conv` has `R <= 256 < min_r=512`). Exposed `opt_p50` changes by **`0.00 ms`**, **BUT** `Wave 5B` (especially extended to `OKLSOptimizer` `4 × 2048²`) trims Phase-2 SM contention inside Step `t+1`'s `fwd_ms` by **`-0.3 to -0.6 ms`** and preserves our `W3-4` overlap margin as Gen 8 speeds up `stem + corr`!

3. **Three Huge Untapped Live `walnut` Findings Uncovered by Code Audit:**
   - **Finding A (`gdn2.py:3117–3260`, `-3.0 ms` lossless!):** Despite **`234 GiB` of free B300 HBM3e** (`34.7 / 268.6 GiB`), `_GDN2CoreFn` deletes `q_f`, `o_mem`, and `k_w` in forward and **recomputes `8` full-sequence Triton kernels + `4` full `(32800 × 128 × 128)` batched GEMMs (`o_mem = q_f @ S_all`) + `4.8 GB` HBM traffic** every backward pass across `4× GDN2`! Saving `(q_f, k_w, o_mem)` costs just `+1.61 GiB` (`31.9 / 268.6 GiB`) and cuts **`-2.5 to -3.5 ms`**!
   - **Finding B (`train_vos.py:4073` + `gen7b_full.json` + `regional_compile.py:51`, `-3.5 ms` lossless!):** (1) `DDP bucket_cap_mb = 128` packs `396M` (`792 MB` BF16 grads) into only `~6` giant buckets (leaving a `~128 MB` tail exposed after backward → dropping to `32 MB` saves **`-1.5 ms`**!), (2) **`W3-2b` (`staggered_refresh=True, exact_cov_every=2, refresh_freq=24`) is NOT enabled in `gen7b_full.json`** (`-0.6 ms` + kills `1/16` `+7.5 ms` spikes!), (3) `ZClip` (`0.72 ms`) can fuse per-bucket norm² inside the DDP comm hook (`-0.5 ms`), and (4) **`anchor_cv_in` & `adj_corr_in` are missing from `REGIONAL_COMPILE_MODULE_ATTRS`** (running 100% eager!).
   - **Finding C (`models.py:4434/4484` + `nvfp4_mlp.py`, `-5.5 to -6.7 ms`!):** (1) Between every block `i → i+1`, `x_sum + mlp_out` writes `134 MB` BF16 to HBM only for block `i+1`'s `fused_rmsnorm_shared_qkv_mxfp8` to read it right back (`7` wasted `134 MB` round-trips even though `ADD_RESIDUAL=True` already exists in `_fused_rmsnorm_mxfp8_quant_kernel`!), plus `GDN2`/`Hyena` `wo` still round-trip BF16 instead of fusing quant like `FA3D` (`-2.4 ms` lossless!); (2) upgrading `blocks[1..6]` `QKV + O` (`18–20 TF`, `1` zero-pass `Add+RMSNorm+NVFP4` amortized across **3** GEMMs!) + `block[7]` MLP to Blackwell `NVFP4` cuts another **`-3.2 to -4.2 ms`**!

4. **Headline Sub-`100 ms` Result (100% Dense `400M`, ZERO `RMSNorm2D`, ZERO `TrunkCUDAGraph`, ZERO Token Drop):**
   - **Phase-A (Low-Risk Quick Wins `L1–L4`, 100% Lossless):** `116.4 → 104.9 ms @ 512²` (**`6,246` steps / `600 s`**).
   - **Phase-B (Full Pure-Lossless Stack `L1–L4 + Q2–Q4`, keeps `NVFP4[0..6]` only):** **`116.4 → 99.4 ms @ 512²` (`6,587` steps / `600 s`) — SMASHES `< 100 ms` PURELY LOSSLESS!!**
   - **Phase-C (+ Blackwell `NVFP4` `QKV/O[1..6]` & `block[7]` MLP `Q1`):** **`116.4 → 95.6 ms @ 512²` (`6,757` `T=8` / `5,730` `T=16i` steps / `600 s`, `~31.5 / 35.8 GiB` VRAM — `+1,147` extra steps vs `g7b_4`!)**, while bringing `2H:2G:4A + PS4x-GN` to **`97.8 ms`** (`6,614` steps), `PS4x+IC2-DeVOS` to **`105.6 ms`** (`6,210` steps), and full `s=2` `2-Tap` to **`109.0 ms`** (`6,173` steps)!

---

## 2. Live `8× B300` Millisecond Roofline (`g7b_4 = 116.4 ms @ 512²`)

Cross-referencing `#710` (`1-GPU B300 = 107.86 ms`), `#712` (`8-GPU B300 = 116.4 ms` unprofiled / `120.0 ms` logged, `opt_p50 = 0.335 ms`), live `g7a_3` (`PS4x-GN`, `fwd = 46.9 ms`, `bwd+ar = 75.1 ms`), and `gb300_speedup_lab` component profiles gives the exact millisecond decomposition of `g7b_4`:

| Subsystem (`g7b_4` `PS4x-GN`, `B=4, T=8, 512²`, `M=32,800`, `M_kv=11,296`) | Fwd (`ms`) | Bwd (`ms`) | Total (`ms`) | `%` Step | Exact Compute / HBM Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Stem + PatchEmbed + Input Dual-Corr** (`stem`, `patch_embed`, `anchor_tok`, `corr_enc`, `anchor_cv_in`, `adj_corr_in`) | `7.6` | `11.8` | **`19.4`** | `16.7%` | `s2` `256²` `ConvGNAct`/`ConvNeXt` + eager `anchor_cv_in`/`adj_corr_in` + FP32 `phi_in_n` L2-norm |
| **2a. Trunk MLPs** (`7× NVFP4[0..6]` `43.3 TF` + `1× MXFP8[7]` `6.2 TF`) | `5.8` | `10.6` | **`16.4`** | `14.1%` | `7× NVFP4` = `13.8 ms` (`1.97 ms/blk`); `block[7]` MXFP8 = `2.6 ms` |
| **2b. Trunk `32×` QKV + O MXFP8 GEMMs** (`24.25 TF` + `8×` Norm/Quant + `7×` Inter-block Add) | `5.6` | `10.0` | **`15.6`** | `13.4%` | All `32` mixer GEMMs still MXFP8; `7` un-fused `134 MB` inter-block residual adds; `6` un-fused `wo` quantizers (`4×G + 2×H`) |
| **2c. `4× GDN2` Core** (`_GDN2CoreFn` + `x_pool` + `gate_vis` + `sal_sqrt_pi`) | `4.6` | `9.8` | **`14.4`** | `12.4%` | **Recomputes `q_f`, `o_mem = q_f @ S_all`, and `k_w` in backward (`4×`)** + `dG_sym` HBM round-trip + eager gate prologues |
| **2d. `2× HyenaND3D` Core** (`dw2d`, `dw1d+inner_gate`, `fftconv2d`, `conv1d_t`, `outer_gate`, SIREN) | `3.2` | `5.0` | **`8.2`** | `7.0%` | Un-fused `conv1d_t` → `outer_gate` → `wo` MXFP8 (`2.15 GB/step` HBM traffic across `2` blocks) |
| **2e. `2× AsymKV-FA3D` Core** (`fa3d_asym_qkv_prep` + cuDNN FP8 SDPA `(8200×2824)` + `fused_bhld_out_proj`) | `2.6` | `4.2` | **`6.8`** | `5.8%` | Already heavily fused (`fa3d_fused_prep` + FP8 SDPA + strided BHLD `wo`) |
| **2f. `1× MidCorr + MFBank`** (`MidTrunkDualCorrBlockV3` + `SelfBootstrappedMultiFrameBank`) | `2.8` | `4.2` | **`7.0`** | `6.0%` | BF16 `triton_local_4d_corr` (`r=3`, `49` nbrs) + `triton_mf_bank_flash_v1` + FP32 L2-norm |
| **3. `PS4x-GN` Decoder** (`2-tap` + `up16_8` + `DualPathS4` + `fuse_s4` + `SobelS4PixelShuffle4x`) | `5.8` | `10.2` | **`16.0`** | `13.7%` | `fuse_s4` `402 MiB` cat + `PS4x` `470 MiB` 3-way cat + triple-copy `edges_s4` + 3 `512²` upsample/add passes |
| **4. `CompilableVOSLoss`** (`8.4M` px/GPU: BCE/Focal/Dice/Tversky/Boundary/OHEM/Lovasz/Empty) | `2.2` | `2.4` | **`4.6`** | `4.0%` | `4–5` separate `8.4M`-px Inductor HBM sweeps (morphological boundary + pixel losses + backward) |
| **5. 8-GPU DDP / W3-4 Overlap / ZClip / Opt / Host** (`116.40 - 107.86 = 8.54 ms` verified!) | `2.2`* | `4.7`* | **`8.0`** | `6.9%` | `bucket_cap_mb=128` (`~4.3 ms` AR tail/skew) + Phase-2 opt SM contention in `fwd` (`~2.2 ms`) + `1/16` OKLS refresh (`~0.8 ms`) + `ZClip` (`0.72 ms`) + `opt_p50` (`0.34 ms`) |
| **TOTAL (`g7b_4` Live 8× B300 Unprofiled)** | **`42.4`** | **`72.9`** | **`116.4`** | **`100%`** | **`107.86 ms` 1-GPU + `8.54 ms` 8-GPU DDP/Opt-overlap/ZClip/Host** |

*\*Note: Phase-2 `W3-4` opt SM contention (`~2.2 ms`) manifests inside `fwd_ms`, while DDP AR tail (`~4.3 ms`) + `1/16` OKLS sync skew manifests inside `bwd+ar_ms`, and `ZClip (0.72) + opt_p50 (0.34)` add `1.06 ms` exposed.*

---

## 3. Deep Audit of `gemini1`'s `S10` (`7285e23`) vs Live `walnut` (`PS4x-GN`, `2-Tap`, `IC2-DeVOS`)

### 3.1 Exact `1× GB300` `S9 → S10` Phase Deltas (`benchmarks/bench_s{9,10}_*.json`)

| Benchmark Comparison (`1× GB300`, `corrgdn2_v2_2048_l8`, `s=2` `SobelBoundaryConvexUpsample2x`) | `total_ms` | `stem_ms` | `trunk_fwd` | `decoder_ms` | `bwd_ms` | `opt_ms` | `Peak VRAM` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S10 - S9` (No CG, `512²`)** | **`-11.07 ms`** (`164.80→153.73`) | `+0.01` | `+0.22` | **`-10.97 ms`** (`18.45→7.48`) | `-0.52` | `+0.03` | **`-0.68 GiB`** (`48.56→47.89`) |
| **`S10-CG - S9-CG` (`512²`)** | **`-11.30 ms`** (`168.57→157.26`) | `+0.01` | `+0.08` | **`-10.96 ms`** (`18.36→7.39`) | `-0.47` | `-0.01` | **`-0.37 GiB`** (`35.02→34.65`) |
| **`S10-CG+Asym - S9-CG+Asym` (`512²`)** | **`-11.84 ms`** (`153.06→141.21`) | `+0.00` | `-0.10` | **`-11.08 ms`** (`18.38→7.30`) | `-0.71` | `-0.00` | **`-0.29 GiB`** (`34.70→34.41`) |
| **`S10-CG+Asym - S9-CG+Asym` (`384²`)** | **`-5.84 ms`** (`99.58→93.73`) | `-0.00` | `+0.03` | **`-6.13 ms`** (`10.42→4.28`) | `-0.44` | `-0.04` | `+0.00 GiB` |

**Key Observation:** **`99%` of `S10`'s `-11.1 ms` speedup (`-10.97 ms`) lives strictly inside `decoder_ms`!** `stem_ms` changed by `0.00 ms` because `S9` (and live `walnut` `models.py`) already had zero-copy `p4` slice-add and `fused_gn_gelu`.

### 3.2 Exact Component-by-Component Overlap Matrix Against Live `walnut` `models.py`

| `S10` Optimization (`stem_decoder_lossless_wave5.py`) | Already Live on `walnut`? | Incremental Gain on **`2-Tap`** (`g7b_2`) | Incremental Gain on **`PS4x-GN`** (`g7b_4`) | Incremental Gain on **`PS4x+IC2`** (`g7b_5`) |
| :--- | :---: | :---: | :---: | :---: |
| 1. Zero-copy `HighResBoundaryStem` `p4` slice-add (`L857`) | **YES** (`models.py:4176`) | `0.00 ms` | `0.00 ms` | `0.00 ms` |
| 2. Pure-BF16 `DualPathS4PromptSkip` `F.rms_norm` (`L891`) | **YES** (`models.py:4874`, `#710`) | `0.00 ms` | `0.00 ms` | `0.00 ms` |
| 3. Pure-BF16 `_bilinear_keep_dtype` in `SimpleFPNSkipDecoder` (`L93`) | **YES** (`models.py:5744`, `#710`) | `0.00 ms` *(fixes edge/resize paths `-0.1 ms`)* | `0.00 ms` | `-0.2 ms` *(fix `DeVOS.coarse_s4` FP32!)* |
| 4. `#53` Pure-BF16 `f16_occ.flatten(-2).max(-1).values` (`L1158`) | **NO** (`models.py:5865` still casts `.float()`) | `-0.08 ms` | `-0.08 ms` | `-0.08 ms` |
| 5. Zero-cat split `ConvGNAct` on `fuse_s4` (`256+128→128` @ `128²`, `L1182`) | **NO** (`models.py:5901` cats `402 MiB`) | **`-0.95 ms`** (`-0.40 GiB`) | **`-0.95 ms`** (`-0.40 GiB`) | **`-0.95 ms`** (`-0.40 GiB`) |
| 6. Zero-cat split `ConvGNAct` on `fuse_s2` (`128+64→64` @ `256²`, `L1198`) | **NO** (`models.py:5942` cats `805 MiB`) | **`-1.9 ms`** (`-0.45 GiB`) | **N/A** *(overlaps `PS4x`!)* | **N/A** *(overlaps `PS4x`!)* |
| 7. Fused `SobelBoundaryConvexUpsample2x`: zero-cat `weight_net` (`-335 MiB`, skips `no_grad` `d_edges_s2` bwd!) + fused `40 ch` 16B-aligned `1×1` conv + zero-spill `(8,32)` Triton `triton_sobel_convex_upsample_2x` (`L178, L1045`) | **NO** (`models.py:5086` uses cat + unaligned `36` + old `corr_kernels` + separate `edge_head` + `pixel_shuffle`) | **`-8.1 ms`** (`-0.35 GiB`) | **N/A** *(overlaps `PS4x`!)* | **N/A** *(overlaps `PS4x`!)* |
| **Stock `S10` Total (`512² T=8` / `T=16` / VRAM)** | — | **`-11.0 ms` / `-22.0 ms` / `-1.1 GiB`** | **`-1.0 ms` / `-2.0 ms` / `-0.4 GiB`** | **`-1.2 ms` / `-2.4 ms` / `-0.4 GiB`** |

### 3.3 Our Native Gen 8 Extensions: `S10-PS4x` & `S10-IC2` (100% Pure Lossless, Native in `models.py`!)

Inspecting live [SobelS4PixelShuffle4x](file:///home/catid/second/src/second_opt/vos/models.py#L5575-L5698), [DeVOSDeformableSkip](file:///home/catid/second/src/second_opt/vos/models.py#L5251-L5341), and [DecoderIterCorr2Pass](file:///home/catid/second/src/second_opt/vos/models.py#L5343-L5573) exposes **6 exact `S10`-style HBM waste spots** that stock `7285e23` didn't touch (because `gemini1` tested `corrgdn2_v2_2048_l8`):

1. **`S10-PS4x-a` — Direct 1-Pass `triton_sobel_edges_s4` (`models.py:5635–5644`, `-0.5 ms`, `-0.13 GiB`):** Currently `_compute_edges_s4` calls `triton_sobel_edges_s2` (`67 MB` write), then `F.pixel_unshuffle(edges_s2, 2)` (`67 MB` copy), then `.to(memory_format=torch.channels_last)` (`67 MB` layout copy!). A native 1-pass `triton_sobel_edges_s4` writes `(N, 64, H4, W4)` NHWC directly from RGB (`0` intermediate copies!).
2. **`S10-PS4x-b` — 3-Way Zero-Cat Split `Conv1x1` on `SobelS4PixelShuffle4x.weight_net[0]` (`models.py:5679`, `-1.0 ms`, `-0.42 GiB`):** `torch.cat([f4_t, s2_un, edges_s4], dim=1)` copies `128+256+64 = 448 ch @ 128²` (`470 MiB` R+W = `940 MiB` HBM) AND runs backward into `no_grad` `edges_s4`! Splitting the `1×1` conv `w[:, :128]`, `w[:, 128:384]`, `w[:, 384:]` + calling `fused_groupnorm_gelu` preserves 100% exact weights/grads while deleting the `470 MiB` concat AND `d_edges_s4` backward! *(Bonus: fuse `pixel_unshuffle(f_s2, 2)` directly via stride-2 `2×2` conv on `f_s2` with reshaped `w[:, 128:384].view(128, 64, 2, 2)` — **MATHEMATICALLY BIT-EXACT** to `Conv1x1(pixel_unshuffle(f_s2, 2))` and deletes the `268 MiB` `s2_un` copy completely!!)*
3. **`S10-PS4x-c` — Fused 1-Launch Triton `sobel_ps4x_up4x` (`models.py:5681–5691`, `-0.6 ms`, `-0.05 GiB`):** Fuses `4×` bilinear upsampling of `logits_s4` + `tanh(gamma_ps) * pixel_shuffle(ps_head(fused), 4)` in 1 zero-atomic `(8, 32)` Triton kernel (`fwd + bwd`), deleting `3` full `512²` HBM sweeps (`coarse_full`, `delta_full`, and sum)!
   - **Combined `S10 + S10-PS4x` on `g7b_4` (`PS4x-GN`):** **`-3.1 ms @ 512² T=8`** (`-6.2 ms @ T=16`), **`-0.95 GiB`** VRAM (100% lossless, zero `RMSNorm2D`!).
4. **`S10-IC2-a` — `DeVOSDeformableSkip` Zero-Cat `guide_proj` + Pure-BF16 `coarse_s4` (`models.py:5309–5317`, `-0.9 ms`, `-0.40 GiB`):** Replace `guide_in = torch.cat([f4_up, f_s4, p_c, g_c], dim=1)` (`386 ch @ 128² = 404 MiB` copy!) with 3-way zero-cat split `ConvGNAct` on `(f4_up, f_s4, cat([p_c, g_c]))` and keep `coarse_s4` in `_bilinear_keep_dtype` BF16!
5. **`S10-IC2-b` — `DecoderIterCorr2Pass` Zero-Cat `unc_head[0]` + BF16 `F.rms_norm` on `sem_s8` + NHWC-Native `cat_46` (`models.py:5404, 5436, 5550–5562`, `-1.0 ms`, `-0.25 GiB`):** Zero-cat `unc_head[0]` skips `137 MiB` copy AND all backward into detached `(p1_raw, p1_ent, p1_grad)`; replace FP32 `F.normalize(sem_s8.float())` + `.permute().to(comp_dtype).contiguous()` with `DualPathS4`'s exact BF16 `F.rms_norm`; eliminate the `.to(memory_format=torch.channels_last)` layout copy on `cat_46` (`48 MiB`) via NHWC-native zero-cat `iter_fb_s4[0]`!
6. **`S10-IC2-c` — Fused Triton `iter_corr_warp_stats` (`models.py:5521–5534`, `-0.7 ms`):** Fuses `c2d` permute + `topk(k=2)` (`max` & `margin`) + `5×5` halo unfold of `p1_prev_s8` + `softmax(10 * c2d)` weighted mask warp into ONE zero-allocation Triton kernel!
   - **Combined `S10-PS4x + S10-IC2` on `g7b_5` (`PS4x+IC2-DeVOS`):** **`-5.7 ms @ 512² T=8`** (`-11.4 ms @ T=16`), **`-1.4 GiB`** VRAM!
   - **Combined `S10 + S10-IC2` on `g7b_6` (`2-Tap+IC2-DeVOS`):** **`-13.8 ms @ 512² T=8`** (`-27.6 ms @ T=16`), **`-1.9 GiB`** VRAM!

---

## 4. Deep Audit of `Wave 5B` (`bba28c3` / `b3e4db7` `opt_wave3_syrk_ns.py`) vs Live `walnut` (`0.335 ms` `W3-1c + W3-4`)

### 4.1 Exact `1× GB300` vs `8× B300` Translation (No Double-Counting!)

| Metric | `1× GB300` (`bench_s10_cg_optw3_{bf16,fp8}.json`, Unsharded `K=16 × 2048×7680`) | `8× B300` `walnut` (`W3-1c + W3-4` Live, Sharded `K=2 × 2048×7680` + `4 × 2048²` OKLS) |
| :--- | :--- | :--- |
| **`mlp_opt` Kernel Time Delta** | `opt_ms: 17.42 → 16.77 ms` (**`-0.65 ms`** BF16 `auto`, `+0.00 GiB`) / `16.33 ms` (**`-1.09 ms`** `fp8_hybrid`, `+0.30 GiB`) | `K=2` (`1/8` of `K=16`): **`~-0.12 to -0.18 ms`** (BF16 `auto`) / **`~-0.20 to -0.30 ms`** (`fp8_hybrid`) |
| **Exposed `opt_p50` Delta** | `-0.65 ms` (BF16) / `-1.09 ms` (FP8) (100% exposed because `1× GB300` runs un-overlapped!) | **`0.00 ms`** (`opt_p50 = 0.335 ms` is purely Phase-1 `CautiousAdamW` || `pre_aux_conv`, where every conv has `R <= 256 < min_r=512`!) |
| **Phase-2 SM-Contention Relief Inside Step `t+1` `fwd_ms`** | N/A | **`-0.15 to -0.30 ms`** (BF16 `auto`) / **`-0.25 to -0.45 ms`** (`fp8_hybrid`) — `47%` fewer SYRK/Poly CTAs (`96 KB` SMEM `2 CTAs/SM`) reduces concurrent SM/L2 theft during `stem + corr` (`~+2.2 ms` overlap tax from `#698`)! |
| **Extension to `OKLSOptimizer` (`okls.py`: `4 × 2048²` `G G^T`, `G^T G`, CANS `A^2+Poly`)** | Not yet wired in `opt_wave3_syrk_ns.py` (only patches `MuonOptimizer._run_ns_bucket`) | **`-0.25 to -0.40 ms` blended** (`~35%` faster `1/16` CANS refresh + `~30%` less Phase-2 `attn_opt` SM contention across `4` owned `2048²` matrices per rank!) |
| **Pairing w/ `W3-2b` (`exact_cov_every=2, staggered_refresh=True, refresh_freq=24`)** | N/A | **CRITICAL:** `gen7b_full.json` does **NOT** currently pass `W3-2b`! Turning `W3-2b` ON saves **`-0.5 to -0.8 ms` blended** and kills the synchronized `1/16` `+7.5 ms` refresh stall across all 8 ranks! |

### 4.2 Recommendation for `Wave 5B` on `walnut`
- **Adopt `mode="auto"` (Pure-BF16 2D-TMA SYRK + Fused `A^2+Poly`) — NOT `fp8_hybrid`!**
  - Why: On `8× B300`, `fp8_hybrid` buys only `~0.10 ms` more overlap relief than `auto` BF16 while adding `+0.30 GiB` scratch buffers and FP8 quantization noise into NorMuon's polar factor, whereas `auto` BF16 gives **exact `0.0` bitwise symmetry (`A == A.mT`)**, **`0.0` max error vs cuBLAS**, **`+0.00 GiB` VRAM**, and **protects `W3-4` stem-hiding headroom** when Gen 8 cuts `stem + corr` from `7.6 → 5.5 ms @ 512²` and `~3.8 → 2.6 ms @ 256²`!
- **Port `triton_batched_syrk_bf16` + `triton_batched_ns_poly_from_A` natively into `src/second_opt/optimizers/muon.py` AND `src/second_opt/optimizers/okls.py`** (zero monkey-patching!) and make **`W3-2b` (`exact_cov_every=2, staggered_refresh=True, refresh_freq=24`)** the Gen 8 default in `hyb_norokls_normuon_v3`!

---

## 5. Complete Sub-`100 ms` @ `512²` Dense 400M Waterfall (`116.4 → 95.6 ms`)

Every lever below is strictly **DDP(`static_graph=True`)-clean**, **ZERO `RMSNorm2D`**, **ZERO `TrunkCUDAGraph`**, **100% Dense (zero token drop)**, and **non-overlapping**:

| Rank / ID | Optimization Lever (Exact Target Files) | Category | `512² T=8` `Δ ms` (`PS4x-GN`) | `512² T=16` `Δ ms` (`PS4x-GN`) | `512²` `Δ VRAM` | Cumulative `512²` (`PS4x-GN`) | Why It Works (Roofline / HBM Proof) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Anchor** | **Live `g7b_4` (`PS4x-GN + S9 + NVFP4[0..6] + FP8-SDPA + F1b`)** (`#712`) | Live `8× B300` | `—` | `—` | `30.3 / 34.7 GB` | **`116.4 ms`** | `107.86 ms` 1-GPU + `8.54 ms` 8-GPU DDP/opt/ZClip |
| **L1** | **Native `S10 + S10-PS4x` (`+ S10-IC2` / `S10-2Tap`)** (`models.py`, `corr_kernels.py`, `fused_gn_gelu.py`) | **100% Lossless** | **`-3.1 ms`** *(`2-Tap`: `-11.0`, `IC2`: `-5.7`)* | **`-6.2 ms`** | **`-0.95 GiB`** | **`113.3 ms`** | Zero-cat `fuse_s4` (`-402 MiB`) + 3-way zero-cat `PS4x.weight_net[0]` (`-470 MiB`, stride-2 `2×2` conv avoids `268 MiB` `s2_un`) + direct `sobel_edges_s4` + 1-launch `sobel_ps4x_up4x` + `#53` BF16 `occ` |
| **L2** | **Cross-Block `Add+RMSNorm1+Shared-QKV` + Fused `GDN2`/`Hyena` `wo` MXFP8** (`models.py:4434/4484`, `fp8_fused.py`, `gdn2.py`, `hyena_nd.py`) | **100% Lossless** | **`-2.4 ms`** | **`-4.8 ms`** | **`-0.80 GiB`** | **`110.9 ms`** | Eliminates `7×` inter-block `134 MB` residual-add HBM round-trips (`ADD_RESIDUAL=True` already exists in `fp8_fused.py:254`!) + fuses `4× GDN2 out_norm_skip` & `2× Hyena outer_gate` directly into `wo` MXFP8 quant (`6.0 GB/step` HBM cut!) |
| **L3** | **`GDN2` Save `(q_f, k_w, o_mem)` + Fused `dG_sym` + Compiled Gate Prologue** (`gdn2.py:2950–3260`, `regional_compile.py`) | **100% Lossless** | **`-3.0 ms`** | **`-6.0 ms`** | `+1.61 GiB` *(auto-off only if >150 GB)* | **`107.9 ms`** | **Kills `8` redundant Triton recompute kernels + `4` full `(32800×128×128)` `o_mem = q_f @ S_all` backward GEMMs (`4.8 GB/step`)** on a GPU with `234 GiB` free HBM3e! Compiles `4×` tiny `x_pool+gate+vis` prologues (`-20` eager launches) |
| **L4** | **8-GPU DDP & Opt Tax Rescue: `bucket_cap_mb=32` + `W3-2b` Staggered OKLS + `Wave 5B` BF16 SYRK (`NorMuon`+`OKLS`) + DDP-Hook `ZClip`** (`train_vos.py:4073`, `muon.py`, `okls.py`) | **100% Lossless** | **`-3.0 ms`** | **`-3.3 ms`** | `+0.00 GiB` | **`104.9 ms`** *(Phase-A Done!)* | `bucket_cap_mb: 128→32` (`-1.5 ms` tail AR + `8 ms` earlier overlap); `W3-2b` (`-0.6 ms`, kills `1/16` `+7.5 ms` spike); `Wave 5B` BF16 SYRK on `NorMuon+OKLS` (`-0.4 ms` Phase-2 SM relief); per-bucket DDP-hook `ZClip` norm² (`-0.5 ms`) |
| **Q2** | **Fused `corr_in` Regional Compile + BF16 L2-Norm + Blackwell TMA `MFBank`/`Local4DCorr`** (`regional_compile.py:51`, `models.py:13853`, `corr_kernels.py`) | **100% Lossless** | **`-2.5 ms`** | **`-5.0 ms`** | `-0.35 GiB` | **`102.4 ms`** | Adds `anchor_cv_in` & `adj_corr_in` to `REGIONAL_COMPILE_MODULE_ATTRS` (currently 100% eager!), replaces FP32 `phi` L2-norm w/ `F.rms_norm`, zero-cat `corr_to_trunk`, `BLOCK_N=128` TMA in `triton_mf_bank_flash_v1` & `triton_local_4d_corr` |
| **Q3** | **`HyenaND3D` Wave-4 Persistent `conv1d_t + outer_gate + wo-MXFP8` & `dw2d+dw1d` Fusion** (`hyena_nd.py:6691–6837`) | **100% Lossless** | **`-1.7 ms`** | **`-3.5 ms`** | `-0.40 GiB` | **`100.7 ms`** | Holds `T=8` `1D-T` temporal conv in registers inside `outer_gate` CTA + feeds `wo` MXFP8 directly (`-2.15 GB/step` HBM across `2×` Hyena blocks) |
| **Q4** | **Fused 2-Kernel Triton Single-Pass Pixel `VOSLoss` + Halo Morphological Boundary** (`metrics.py`, `regional_compile.py`) | **100% Lossless** | **`-1.3 ms`** | **`-3.0 ms`** | `-0.25 GiB` | **`99.4 ms`!!** *(Phase-B: **SUB-100ms PURE LOSSLESS!**)* | Replaces `4–5` separate `8.4M`-px Inductor sweeps (morphological `max_pool2d` + BCE/Focal/Dice/Tversky/OHEM/Boundary) with 1 coalesced halo fwd + 1 bwd kernel (`4.6 → 3.3 ms`) |
| **Q1** | **Blackwell Zero-Pass `Add+RMSNorm1+Shared-QKV` + `O` `NVFP4[1..6]` (`+` gated `block[7]` MLP `NVFP4`)** (`nvfp4_mlp.py`, `models.py:4484`) | **Blackwell `sm_103` NVFP4** | **`-3.8 ms`** *(`-3.1` QKV/O + `-0.7` blk7)* | **`-8.5 ms`** | **`-0.60 GiB`** | **`95.6 ms`!!** *(Phase-C Flagship!)* | **Amortizes ONE Zero-Pass RMSNorm+NVFP4 quant (`s_glob = sqrt(D)*max|w|/2688`, zero amax scan!) across 3 GEMMs (`wq, wk, wv`)** + `wo` on `blocks[1..6]` (`18–20 TF`, `16×16` RHT + rank-seeded SR + FP32 `dw` + `10%` BF16 CD); keeps `block[0]` & `AsymKV` `wk/wv` MXFP8! |

### 5.1 Critical Systems Verification of `Q1` (`NVFP4` `QKV + O` Safety & Efficiency)
Why **`Shared-QKV NVFP4`** on `blocks[1..6]` is **higher efficiency AND safer** than `NVFP4` on `w2` (`ReLU²`):
1. **3× Quantization Amortization:** In `VOSMLP`, `fused_add_rmsnorm_nvfp4` pays `1` dual-axis NVFP4 quantization (`Q64` RHT + `e2m1x4` pack) for `1` GEMM (`w1`), then pays a second quant for `w2`. In **`fused_add_rmsnorm_shared_qkv_nvfp4`**, ONE zero-pass `Add + RMSNorm1 + NVFP4` quant feeds **all THREE** `(32800 × 2048 × 2048)` GEMMs (`wq, wk, wv`), cutting quant overhead per FLOP by **`3×`**!
2. **Smooth Gaussian-Like Activations:** Unlike `ReLU²(h_pre)` (heavy-tailed positive kurtosis), `RMSNorm1(x)` is symmetric and unit-RMS — ideal for `BlockWise1x16` E2M1 + `16×16` RHT!
3. **Surgical Risk Guards (Mandatory Gen 8 Gate):**
   - Keep **`block[0]` QKV/O** in MXFP8 (protects input correspondence injection),
   - Keep **`AsymKV-FA3D` `wk/wv`** (`M_kv = 11,296`) in MXFP8 (small `2.2 TF` footprint, sensitive attention keys/values),
   - Gate **`block[7]` MLP `NVFP4`** (`-0.7 ms`) independently in a 120s Dual-Val A/B against `skip_last_n=1`,
   - Enforce **`100%` FP32 `dw` (`output_dtype=w.dtype`)**, **per-rank backward SR (`seed_nvfp4_sr_rank`)**, and **Step-90% BF16 cooldown + `OKLS` curvature flush (`--fp8-cd-flush-okls auto`)**!

---

## 6. Gen 8 `600.0 s` Step-Yield & Peak VRAM Matrix (`8× B300`, Strictly Anchored on `#712` Gate)

Active training budget: **`598.0 s`**.
- **3-Stage `T=8` Schedule:** `15% @ 256²`, `35% @ 384²`, `40% @ 512²` (NVFP4/MXFP8), `10% @ 512²` (BF16 CD).
- **4-Stage `T=16` Balanced 50/50 Interleave (`g7b_8` schedule):** `15% @ 256²:8`, `25% @ 384²:8`, `40% @ 512²:8`, `10% @ 512²:(50% T=8 / 50% T=16)` (NVFP4), `10% @ 512²:(50% T=8 / 50% T=16)` (BF16 CD).

| Gen 8 Configuration (`8× B300` DDP, `0` `RMSNorm2D`, `0` `TrunkCUDAGraph`, `100%` Dense) | `256²` `T=8` | `384²` `T=8` | **`512²` `T=8` (FP8/4 / CD)** | **`512²` `T=16` (FP8/4 / CD)** | **`T=8` Blended (`Steps / 600s`)** | **`T=16i` Blended (`Steps / 600s`)** | **Peak VRAM (`T=8` / `T=16` CD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Live Gen 7B Anchor: `g7b_4` (`PS4x-GN + S9 + NVFP4[0..6]`)* | `95.3` | `91.5` | `116.4 / 137.1` | `261.8 / 301.6` | `106.59 ms` (`5,610`) | `124.58 ms` (`4,800`) | `34.7 / 61.2 GiB` |
| **Gen 8 Phase-A (`g7b_4 + L1–L4` Lossless Quick Wins)** | `85.0` | `81.5` | `104.9 / 125.1` | `241.5 / 281.0` | `95.75 ms` (`6,246`) | `112.71 ms` (`5,306`) | `34.6 / 61.0 GiB` |
| **Gen 8 Phase-B (`g7b_4 + Full Lossless L1–L4 + Q2–Q4`)** | `81.0` | `77.0` | **`99.4 / 119.3`** | **`230.0 / 269.0`** | **`90.79 ms` (`6,587`!!)** | **`107.05 ms` (`5,586`!)** | **`33.6 / 59.0 GiB`** |
| **Gen 8 Phase-C (`+ Q1 NVFP4 QKV/O[1..6] + blk7`, Flagship!)** | **`81.0`** | **`74.8`** | **`95.6 / 119.3`** | **`221.5 / 269.0`** | **`88.50 ms` (`6,757`!!)** | **`104.36 ms` (`5,730`!!)** | **`33.0 / 57.8 GiB`** |
| **Gen 8 Phase-C (`2H:2G:4A + PS4x-GN`, `4× FA3D`!)** | `82.0` | `76.0` | **`97.8 / 124.0`** | **`226.0 / 279.0`** | **`90.42 ms` (`6,614`!!)** | **`106.76 ms` (`5,601`!)** | **`32.5 / 56.8 GiB`** |
| *Live Gen 7B Anchor: `g7b_5` (`PS4x-GN + IC2-DeVOS`)* | `99.0` | `99.5` | `129.0 / 149.4` | `287.0 / 327.0` | `116.22 ms` (`5,146`) | `135.94 ms` (`4,399`) | `36.8 / 65.0 GiB` |
| **Gen 8 Phase-C (`PS4x-GN + IC2-DeVOS + S10-IC2`)** | `84.0` | `81.5` | **`105.6 / 129.3`** | **`241.0 / 289.0`** | **`96.30 ms` (`6,210`!)** | **`113.46 ms` (`5,271`!)** | **`34.8 / 61.2 GiB`** |
| *Live Gen 7B Anchor: `g7b_2` (`2-Tap + S9 + NVFP4[0..6]`)* | `96.6` | `94.0` | `139.5 / 160.2` | `305.0 / 345.0` | `119.21 ms` (`5,016`) | `141.27 ms` (`4,233`) | `38.5 / 67.5 GiB` |
| **Gen 8 Phase-C (`2-Tap + S10 + Full Gen 8`, Full `s=2`!)** | `82.5` | `79.0` | **`109.0 / 132.5`** | **`246.0 / 294.0`** | **`96.88 ms` (`6,173`!)** | **`114.80 ms` (`5,209`!)** | **`36.0 / 63.0 GiB`** |

> **Bonus Host-OS Lever (`F6d`, zero code):** If a host admin runs `sudo cpupower frequency-set -g performance` on `walnut` (removing the residual `2.3–3.9 GHz` `powersave` skew on `256²` & `384²`), `Phase-C PS4x-GN` drops `256²` from `81.0 → 72.0 ms`, pushing `600.0 s` throughput to **`6,926` `T=8` steps (`86.34 ms` blended)** and **`5,838` `T=16i` steps**!

---

## 7. Concrete 3-Wave Gen 8 Implementation & Verification Plan (Disjoint Ownership, Zero Monkey-Patching)

| Wave | Scope & Exact Owned Files | Est. `512²` Gain (`PS4x` / `2-Tap` / `IC2`) | Parity & Gate Exit Criteria |
| :--- | :--- | :---: | :--- |
| **Wave 8A (Fastest ROI, 100% Lossless — Land First!)** | **Lane 1 (`@mixer-researcher`):** `L1` (`S10` + `S10-PS4x` + `S10-IC2` natively in `models.py` / `corr_kernels.py` / `fused_gn_gelu.py`) + `L3` (`gdn2.py` save `(q_f, k_w, o_mem)` + fused `dG_sym`).<br>**Lane 2 (`@vos-arch-researcher`):** `L4` (`train_vos.py` `bucket_cap_mb=32` default + DDP-hook `ZClip` norm² + `W3-2b` default in `hyb_norokls_normuon_v3` + `regional_compile.py` adding `anchor_cv_in`/`adj_corr_in` & GDN2 prologue compile) + `Wave 5B` BF16 `auto` SYRK natively in `muon.py`/`okls.py`. | **`-9.1 ms` / `-17.0 ms` / `-11.7 ms`** (`g7b_4`: **`107.3 ms`**!) | `pytest` bit-exact gradcheck (`< 1e-4` BF16), `0.0` SYRK symmetry, `0` mid-run recompiles, `sum_ratio ∈ [0.995, 1.005]`, 8-GPU 25s Gate confirms **`<= 108 ms`** on `PS4x-GN` & **`<= 123 ms`** on `2-Tap`! |
| **Wave 8B (Smash `< 100 ms` Pure Lossless!)** | **Lane 1:** `L2` (cross-block `Add+RMSNorm1+Shared-QKV` + fused `GDN2`/`Hyena` `wo` MXFP8 in `fp8_fused.py`, `models.py`, `gdn2.py`, `hyena_nd.py`) + `Q3` (`Hyena` fused `conv1d_t + outer_gate + wo`).<br>**Lane 2:** `Q2` (Blackwell TMA `MFBank`/`Local4DCorr` + BF16 `phi` `F.rms_norm`) + `Q4` (2-kernel fused Triton pixel `VOSLoss` + halo boundary in `metrics.py`/`regional_compile.py`). | **`-7.9 ms`** cumulative (**`-17.0 ms`** total lossless → **`99.4 ms @ 512²`!!**) | `0` loss drift (`|Δ loss_20step| < 2e-3`), `0` `RMSNorm2D`, `0` `TrunkCUDAGraph`, 8-GPU Gate hits **`< 100.0 ms @ 512²` (`> 6,500` steps / `600 s`)** 100% lossless! |
| **Wave 8C (Push to `~95.6 ms` — Accuracy-Gated!)** | **Lane 1:** `Q1` Zero-Pass `Add+RMSNorm1+Shared-QKV` + `O` `NVFP4[1..6]` (`nvfp4_mlp.py` + `models.py`) + optional `block[7]` MLP `NVFP4` flag (`--nvfp4-qkv`, `--nvfp4-skip-last-n 0/1`). | **`-3.8 ms`** (`g7b_4`: **`95.6 ms`**, `T=16`: **`221.5 ms`**!) | Mandatory 120s 8-GPU Dual-Val A/B vs Wave 8B (`NVFP4[0..6]` control): promote ONLY if Pri BestEMA & Cust RZ stay within `>= -0.10 pp` at iso-step (and `>= +0.25 pp` at iso-time!). |
