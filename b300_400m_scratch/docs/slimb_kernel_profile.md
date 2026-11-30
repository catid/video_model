# SlimB (`g10a_7`) 512² Step: Measured Per-Kernel CUDA Profile

**Author:** `sys-perf-architect` · **Date:** 2026-11-30 · **Request:** `#966` · **GPU:** B300 GPU 1 only (left at `0 MiB`)

## 1. How this was measured

- **Run:** the exact `g10a_7` SlimB CLI (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8`) on **1 GPU**, with these changes: `--prog-res-stages 512:1.0`, `--fp8-bf16-cooldown-frac 0`, no eval, 90 steps, mbs=4, T=8. NVFP4 is MLP on blocks 0–6 and QKV/O on blocks 1/4/5; A blocks stay MXFP8 (`--nvfp4-qkv-hybrid-hg-only`).
- **Profiler:** `torch.profiler` (CPU+CUDA) over 5 steady-state steps (71–77, after 2 warmup steps). All numbers are **ms per step**.
- **Module labels:** forward kernels are labeled by `record_function` ranges on the top-level children (class-level `__call__` wrap, outside the `mod.compile()` regions) and on `VOSHybridBlock` entry methods + `_apply_norm2_mlp_pair`. Backward kernels are labeled by matching each autograd `evaluate_function` node's `sequence_nr` to the forward op that created it.
- **Scripts:** `/home/catid/.gemini/antigravity-cli/brain/3055c312-14a8-4db8-9a3f-7d5308528d88/scratch/prof_wrap.py` + `/home/catid/.gemini/antigravity-cli/brain/3055c312-14a8-4db8-9a3f-7d5308528d88/scratch/bench_train.sh`. Nothing in `src/` was changed.

**Caveats**
1. This is 1 GPU, so the optimizer is **unsharded**: about 17 ms/step here, versus `opt_p50 ≈ 0.3 ms` + `sync ≈ 1.9 ms` on 8 GPUs with ZeRO-1. There is no DDP allreduce either.
2. Profiler overhead stretches wall time (about 209 ms/step while profiling, 107.9 ms/step without). Kernel times are unaffected.
3. All kernel times add up to 115.7 ms/step. The union of busy intervals is 110.9 ms, because streams overlap (bg refresh, side streams). The per-module tables attribute 87.3 ms + 4.2 ms of unattributed backward glue. The remaining ~24 ms is mostly optimizer and side-stream kernels launched outside a traced forward/backward op (syrk / NS-poly / poles / memcpy).

## 2. Model fwd+bwd roll-up by module (ms/step)

| Module | fwd | bwd | **total** | Notes |
|---|---:|---:|---:|---|
| **Trunk MLP, all 8 blocks** | 6.56 | 10.67 | **17.23** | 1.93 ms/block on NVFP4 (blocks 0–6). **blk7, which stays MXFP8 via `--nvfp4-skip-last-n 1`: 3.12 ms (+1.2 ms).** |
| **A mixers ×4** (A2/A3/A6/A7, FA3D + S15 FP8 SDPA) | 4.99 | 10.13 | **15.12** | ~3.77 ms/block. cuDNN SDPA is 1.49 ms/block of that (fwd 0.34 + bwd 1.15). |
| **H mixers ×2** (HyenaND, blk0/blk4) | 5.07 | 9.58 | **14.65** | **7.3 ms/block, the most expensive block type.** FFT conv is ~2.2 ms/block; the q3 depthwise conv/gate kernels are ~2.3 ms/block. |
| **Decoder** (SimpleFPNSkipDecoderV2) | 3.84 | 8.17 | **12.01** | The backward is 2.1× the forward: dw3x3+GN bwd, ConvNeXt pw bwd, and BF16 cuDNN conv fprop (2.5 ms). |
| **Stem** (HighResBoundaryStem) | 2.17 | 4.96 | **7.13** | |
| **G mixers ×2** (GDN2, blk1/blk5) | 1.76 | 4.17 | **5.93** | ~2.96 ms/block. |
| Backward glue (compiled-region bwd, Mm/Slice/View bwd, anchor warp bwd) | — | 4.16 | 4.16 | |
| patch_embed | 2.80 | 1.15 | 3.95 | |
| mid_corr_block | 1.31 | 2.27 | 3.58 | |
| loss (CompilableVOSLoss) | 1.75 | 0.17 | 1.92 | |
| anchor_cv_in + adj_corr_in | 0.68 | 0.96 | 1.64 | |
| **Attributed model total** | **30.9** | **56.4** | **91.5** | |

Per block, MLP included: H ≈ 9.5 ms, A ≈ 5.7 ms, G ≈ 4.9 ms.

## 3. Top 25 kernels by self CUDA time (ms/step)

| # | ms | calls/step | Kernel | Class |
|---:|---:|---:|---|---|
| 1 | 6.50 | 14 | `_nvfp4_fused_gemm_act_quant_gluon_kernel` | NVFP4 MLP |
| 2 | 5.61 | 17.8 | `nvjet_sm103_tst_128x256_64x6_2x1_2cta_v_bz_NNT` | **plain BF16 GEMM** (no block scales) |
| 3 | 4.59 | 4 | cuDNN `sdpa_sm100_flash_bprop_f8` | FP8 SDPA bwd |
| 4 | 3.66 | 14.4 | `_batched_syrk_bf16_2dtma_kernel` | optimizer (1/8 of this on 8 GPUs) |
| 5 | 3.52 | 40 | `nvjet_sm103_qqtst_..._Avec32UE8M0_Bvec32UE8M0_TNT` | MXFP8 GEMM |
| 6 | 2.57 | 17 | `cutlass3x_sm103_bstensorop_..._ue4m3xf4_..._f32_f32_f32` | NVFP4 block-scaled GEMM |
| 7 | 2.51 | 2 | `cutlass_tensorop_bf16_s16816fprop_optimized_bf16_128x128_32x3_nhwc` | BF16 conv fprop (decoder/stem) |
| 8 | 2.30 | 2 | `_fftconv2d_64_s32_dx_ds_kernel` | HyenaND bwd |
| 9 | 2.15 | 17 | `cutlass3x_sm103_bstensorop_..._ue4m3xf4_..._bf16_bf16` | NVFP4 block-scaled GEMM |
| 10 | 2.12 | 2 | `_fftconv2d_64_s32_fused_fwd_kernel` | HyenaND fwd |
| 11 | 1.85 | 1.4 | `_materialize_poles_sym_bf16_kernel` | optimizer |
| 12 | 1.70 | 6 | `_q3_dw2d_qkv_3stream_conv_kernel` | HyenaND depthwise |
| 13 | 1.69 | 1.2 | `_wave2_wy_sweep_tf32_kernel` | GDN2 |
| 14 | 1.64 | 42 | `direct_copy_kernel_cuda` | layout copies |
| 15 | 1.49 | 30 | `_nvfp4_single_load_128x128_kernel` | NVFP4 quant |
| 16 | 1.44 | 12 | `_rmsnorm_bwd_multi_kernel` | RMSNorm bwd |
| 17 | 1.42 | 14.4 | `_batched_ns_poly_bf16_2dtma_kernel` | optimizer |
| 18 | 1.37 | 4 | cuDNN `sdpa_sm100_flash_fprop_f8` | FP8 SDPA fwd |
| 19 | 1.35 | 16 | `nvjet_sm103_qqsss_..._Avec32UE8M0_Bvec32UE8M0_TNT` | MXFP8 GEMM |
| 20 | 1.33 | 27 | `_mxfp8_quant_swizzled_kernel` | MXFP8 quant |
| 21 | 1.26 | 4 | `_s14_add_rmsnorm_asym_kv_single_read_kernel` | A-block norm + AsymKV pool |
| 22 | 1.19 | 7 | `_nhwc_dw3x3_gn_bwd_pass1_kernel` | decoder dw3x3+GN bwd |
| 23 | 1.08 | 7 | `_nhwc_dw3x3_bwd_ddw_kernel` | decoder dw3x3 bwd |
| 24 | 0.99 | 2.4 | `_okls_syrk_ema_bf16_2dtma_kernel` | optimizer |
| 25 | 0.94 | 2 | `_q3_dw2d_qkv_dw_nobarrier_kernel` | HyenaND depthwise bwd |

**By kernel class (ms/step):**

| Class | ms/step |
|---|---:|
| GEMM, BF16 + MXFP8 nvjet | 25.9 |
| other | 16.3 |
| norm (RMSNorm / GN) | 11.6 |
| MXFP8 quant + block-scaled GEMM | 11.1 |
| NVFP4 | 9.6 |
| elementwise / copy | 9.6 |
| optimizer (8-GPU: ~1/8) | 9.0 |
| cuDNN SDPA | 6.0 |
| HyenaND FFT | 5.5 |
| GDN2 | 4.6 |
| conv | 4.3 |
| corr | 1.3 |
| loss | 0.4 |
| aug | 0.4 |

## 4. What the measured profile says about future speed work

The ranking is by measured ms. None of these have been implemented or measured as changes yet.

1. **HyenaND blocks are the costliest blocks: 7.3 ms each, 9.5 ms with MLP.** The FFT kernels have already been optimized (`#947`). The next-largest piece is the **q3 depthwise conv/gate family**: `_q3_dw2d_qkv_3stream_conv` 1.70 + `_q3_dw2d_qkv_dw_nobarrier` 0.94 + `_q3_dw1d_qk_gate_1pass_bwd` 0.91 ≈ **3.5 ms/step**. Its spill/occupancy should be audited before anything else.
2. **Decoder backward is 8.2 ms**, 2.1× its forward. Most of that is dw3x3+GN bwd (2.3 ms), BF16 cuDNN conv fprop (2.5 ms), and ConvNeXt pw bwd (0.87 ms). A layout or fusion audit of the dw3x3 bwd pair is the obvious candidate.
3. **Plain BF16 nvjet GEMM: 5.6 ms/step over 17.8 calls.** These GEMMs run outside the FP8/NVFP4 paths and are not attributed to a module yet. The next step is to identify their call sites with a `record_shapes=True` profile. If they are large trunk-adjacent linears, MXFP8 could plausibly halve them.
4. **The last block's MXFP8 MLP costs +1.2 ms** compared with the NVFP4 MLP on the other blocks. `--nvfp4-skip-last-n 1` is a §5.1 safety choice. Changing it is a quality question and needs a gradient-cosine and val check, not just a speed check.
5. **Layout copies: `direct_copy` 1.6 ms over 42 calls.** Some of them are probably avoidable `.contiguous()` / `.to()` calls on the hot path. Each call site would need tracing.
6. **Not worth pursuing:** FP8 SDPA autotune (0, only one engine exists) and NVFP4 `wq/wo` on A blocks (−0.38 ms for 4× larger attention-grad error). See the errata in `docs/gen10b_sub90ms_and_k3_speed_dissection.md`. The FP8 SDPA kernels total 6.0 ms/step and are already a single cuDNN engine.

The raw JSON for every number above is `/home/catid/.gemini/antigravity-cli/brain/3055c312-14a8-4db8-9a3f-7d5308528d88/scratch/prof_slimb2.json` (top 40 kernels, class roll-up, fwd/bwd module roll-up).

---

## 5. Appendix (`#977`): who calls what (`record_shapes=True, with_stack=True`, 3 steps)

Same harness. Kernels are attributed to the CPU op that launched them. Backward kernels are mapped to their forward module through the autograd `sequence_nr`. Raw rows are in `/home/catid/.gemini/antigravity-cli/brain/3055c312-14a8-4db8-9a3f-7d5308528d88/scratch/prof_slimb3_attrib.json`.

### 5.1 The 5.6 ms of plain BF16 `nvjet tst NNT`: mostly not the model

- Only **0.75 ms/step** of it comes from model forward/backward ops:
  - decoder 1×1-conv backward (0.35 ms)
  - `mid_corr_block` linears, e.g. `[32768,600]@[600,2048]` (0.08 ms)
  - GDN2 `bmm` `[512,1024,128]@[512,128,128]` (0.14 ms over both G blocks)
  - stem / adj_corr (0.06 ms)
- The other ≈**4.9 ms** is launched outside any traced model op. That matches the optimizer's BF16 Newton–Schulz / OKLS GEMMs on background refresh threads, which run unsharded in this 1-GPU harness. Under 8-GPU ZeRO-1 they should be about 1/8 of that, and they overlap the backward.
- **Verdict: no accidental FP8 skip in the trunk.** The model-side BF16 GEMMs are small, irregular projections and 1×1 convs, mostly inside compiled decoder / mid-corr regions.
- The other non-scaled nvjet BF16 GEMMs add **2.67 ms/step**. The decoder is 1.49 ms of that: a `bmm` `[4,64,131072]@[4,131072,1]` (0.25 ms, a GEMV-shaped reduction) and 1×1 conv backward at 256² (`[32,48,256,256]→40`, 0.17 ms). `mid_corr_block` is 0.34 ms and the stem 0.18 ms.

### 5.2 `direct_copy` (1.67 ms/step): 1.33 ms is nine full-trunk-tensor copies

Each copy moves `[4,8,32,32,2048]` or `[4,8192,2048]` BF16 (134 MB) at about 0.15 ms per copy:

| Source | ms/step | What it is |
|---|---:|---|
| `ViewBackward0` → `aten::clone`, H-block MLP path (blk0, blk4; 2 per block) | **0.59** | The grad of a `.view()` on a non-contiguous tensor is materialized as a contiguous clone. |
| `SliceBackward0` → `slice_backward` `[4,8192,2048]` (2/step) | **0.30** | Slicing the register prefix off `x_cat` in backward allocates a zero-filled full tensor and copies into it. |
| fwd `aten::clone` `[4,8,32,32,2048]` (blk4_H, mid_corr_block) | 0.30 | Explicit `.contiguous()`/`.clone()` on the 5D trunk tensor. |
| mid_corr compiled-region backward clone | 0.15 | |
| 128²/256² feature clones | 0.33 | |

The first two rows (0.89 ms) are avoidable layout artifacts. Whether they can be removed depends on the exact call sites in `models.py` (H-block 5D↔flat handoff and the register-prefix slice).

### 5.3 HyenaND q3 kernels: 5.76 ms/step in total, about 2.5× off the memory roofline

| Op (per H block; ×2 blocks per step) | ms | kernels |
|---|---:|---:|
| `_HyenaQ3PreFFTFn` **backward** (`_q3_pre_fft_bwd_impl`, `hyena_nd.py:7190`) | **1.68** | 6 |
| `_HyenaQ3PreFFTFn` forward | 0.55 | 4 |
| `_HyenaQ3PostFFT*` backward | 0.42 | 6 |
| `_HyenaQ3PostFFT*` forward | 0.18–0.27 | 3 |

How the pre-FFT backward spends its 1.68 ms, with B=4, T=8, 32×32, C=2048, so each tensor is 134 MB:
- (1) `crms` reads z and dz: about 0.27 GB of traffic.
- (2) It **recomputes `qs/ks/vs`** with `_q3_dw2d_qkv_3stream_conv` (reads q/k/v, writes 3 tensors): 0.80 GB.
- (3) `dw1d_qk_gate_1pass_bwd`: 0.67 GB.
- (4) `dw1d_v_bwd`: 0.40 GB.
- (5) The 3-stream dw2d dx pass: 0.80 GB.
- (6) `dw2d_qkv_dw_nobarrier` re-reads q/k/v and dqs/dks/dvs: 0.80 GB.

That totals about **3.75 GB per call**. At 1.68 ms the effective bandwidth is ≈2.2 TB/s. Per kernel:
- `_q3_dw2d_qkv_3stream_conv`: ≈0.28 ms per 0.8 GB, ≈2.9 TB/s.
- `_q3_dw2d_qkv_dw_nobarrier`: ≈0.47 ms per 0.8 GB, ≈1.7 TB/s.
- `_q3_dw1d_qk_gate_1pass_bwd`: ≈0.45 ms per 0.67 GB, ≈1.5 TB/s.

All of these use `num_warps=2` with small tiles.

**Two independent targets, both unmeasured:**
- **(a) Tuning only:** re-tile and raise warps on the three kernels above toward ≥5 TB/s. If they reach that, the pre-FFT backward drops to about 0.8 ms/block, saving ≈1.7 ms/step.
- **(b) Fusion:** fold the step-2 recompute into steps 3/4 (3×3 halo recompute in-tile) and fuse step 6 (dw) into step 5 (dx), since both read `dqs/dks/dvs`. That cuts traffic to about 1.6 GB per call (≈0.3 ms at roofline), saving up to ≈2.5–2.8 ms/step if it lands near roofline.

The forward pre-FFT (0.55 ms per ≈0.55 GB, ≈1.0 TB/s) has the same pattern and adds roughly 0.7 ms/step more headroom.

**Ranking from this pass:** HyenaND q3 pre-FFT fwd/bwd (≈2.4–3.5 ms/step possible, exactness-preserving) > avoidable 5D view/slice backward copies (≈0.9 ms) > decoder small-GEMM/conv backward (≈1–1.5 ms, harder). The BF16 GEMM item is closed: it is the optimizer, not the model.
