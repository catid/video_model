# Systems Optimization & Distillation Stack Report (`~128M` Video-Native VOS Search)

**Hardware Profiled**: `cashew` — 2× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM/GPU, `sm_120`, `CUDA 13.4`, `torch 2.14.0+cu132`, `subquadratic-ops 0.3.1`, `transformers 5.24.0`, `NCCL_IB_DISABLE=1`, `NCCL_SOCKET_IFNAME=bond-data`)  
**Workload**: End-to-end 2-GPU DDP online video distillation at production shape `384×640, T=8, K=3` objects, matched effective batch size `16 clips/step` (`128 video frames/step`), `bf16` autocast, online frozen `facebook/sam2.1-hiera-large` (`224.45M` params, `teacher_hw=768×768` canonical & `512×512` comparison), `FeatureProjectorBank` (`0.165M` params excluded from student weights), full `DistillVOSLoss` (Hard GT + Multi-Scale Feature KD + Temporal-Delta KD + Boundary-Weighted Mask Logit KD + Spatio-Temporal Affinity KD), and 3-way Parallel Multi-EMA (`power_s05`, `power_s10`, `warmup_998` in `fp32`).  
**Raw Measured Benchmark Data**: [bench_train_opt_cashew.json](file:///home/catid/distill_vos/src/optim/bench_train_opt_cashew.json) (`64` isolated 2-GPU DDP runs across all 6 architectures).

---

## 1. Executive Summary — Per-Architecture Winning Stacks (`6/6` Verified)

Across **every single one of the 6 parameter-matched (`126.1M–129.4M`) video-native architectures**, our **Block-Level Regional Compilation (`compile_scope="regional"`, `mode="default"`) + Compiled `768×768` Online SAM 2.1 Large Teacher + Fused AdamW + Tuned DDP (`bucket_cap_mb=50`, `gradient_as_bucket_view=True`, `no_sync=True`)** delivers:
- **`+42.2%` to `+48.2%` end-to-end training throughput gain** (`1.42×–1.48×` including the online 224.45M SAM 2.1 teacher forward, representing `~1.7×–2.0×` speedup on the student forward+backward!).
- **`-25 GB` to `> -35 GB` peak VRAM reduction**, **unlocking `bs=4 × grad_accum=2, grad_checkpointing=False` on ALL 6/6 architectures** — including all 4 pyramid models that OOMed at `95.0 GiB` in eager mode!
- **`+28.2%` to `+34.4%` MORE net clips in a 30-minute wall-clock run EVEN INCLUDING cold Inductor compile time** (`145.6s–231.6s`), and `+37%–44%` more clips in 60-minute runs (or full `+42–48%` when Inductor cache is warm).
- **`0` steady-state training recompiles AND `0` variable-resolution validation recompiles (`0/0`)** across every architecture (`torch.compiler.set_stance("force_eager")` cleanly bypasses all regional wrappers during variable-aspect-ratio DAVIS/MOSE/YTVOS/AutoLabel validation).
- **Verified Numerical Parity & Zero Instability**: `0` NaNs across all `64` runs, `val_finite=True`, `max_logit_diff <= 0.039`, and `grad_norm_rel_diff <= 0.021` vs the clean eager reference (dominated by expected `bf16` compiled teacher rounding; student-only eager parity diffs are `< 6.5e-5`!).

| Architecture | Params | Eager Ref (`bs=2×4`) | Eager `bs=4×2` (`ckpt=0`) | Eager + Comp Teacher (`768`) | **Winning Stack (`Regional default` + Comp `768` Teacher, `bs=4×2, ckpt=0`)** | End-to-End Speedup | VRAM Saved (`bs=4×2`) | Cold Compile | Net 30m Clips *(incl. compile)* | Recompiles (`Train/Val`) | Parity (`max_diff` / `gn_rel` / `NaNs`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`vid_vit5_ha_3d_iso_128m`** | 126.28M | 4.67 c/s (`41.9G`) | 4.76 c/s (`77.7G`) | 5.13 c/s (`77.7G`) | **`6.76 c/s`** (`2,366.6 ms`, **`49.9G`**) | **`+44.8%`** | **`-27.8 GB`** | 159.9s | **11,087** (`+31.5%`) | **`0 / 0`** | `0.0385` / `0.0205` / **`0`** |
| **`vid_hhaa_wide_shallow_128m`** | 126.11M | 4.21 c/s (`49.0G`) | 4.29 c/s (`91.5G`) | 4.45 c/s (`49.0G`) | **`6.24 c/s`** (`2,564.0 ms`, **`58.4G`**) | **`+48.2%`** | **`-33.1 GB`** | 192.1s | **10,033** (`+34.4%`) | **`0 / 0`** | `0.0352` / `0.0115` / **`0`** |
| **`vid_ha_interleaved_st_128m`** | 129.43M | 4.15 c/s (`52.0G`) | **OOM (>95G)** | 4.39 c/s (`52.0G`) | **`6.12 c/s`** (`2,612.2 ms`, **`61.1G`**) | **`+47.5%`** | **`> -34 GB`** *(unlocked)* | 231.6s | **9,599** (`+30.7%`) | **`0 / 0`** | `0.0298` / `0.0113` / **`0`** |
| **`vid_hhaa_2d1d_pyr_128m`** | 126.91M | 3.99 c/s (`51.3G`) | **OOM (>95G)** | 4.21 c/s (`51.3G`) | **`5.81 c/s`** (`2,753.5 ms`, **`60.5G`**) | **`+45.6%`** | **`> -35 GB`** *(unlocked)* | 177.4s | **9,427** (`+33.4%`) | **`0 / 0`** | `0.0308` / `0.0093` / **`0`** |
| **`vid_hhha_st_heavy_128m`** | 128.80M | 3.99 c/s (`57.3G`) | **OOM (>95G)** | 4.24 c/s (`57.3G`) | **`5.75 c/s`** (`2,783.2 ms`, **`70.5G`**) | **`+44.1%`** | **`> -25 GB`** *(unlocked)* | 225.0s | **9,056** (`+28.2%`) | **`0 / 0`** | `0.0317` / `0.0104` / **`0`** |
| **`vid_hhaa_3d_native_128m`** | 126.59M | 3.22 c/s (`58.1G`) | **OOM (>95G)** | 3.36 c/s (`58.1G`) | **`4.58 c/s`** (`3,493.1 ms`, **`65.5G`**) | **`+42.2%`** | **`> -30 GB`** *(unlocked)* | 145.6s | **7,577** (`+31.4%`) | **`0 / 0`** | `0.0282` / `0.0097` / **`0`** |

> **Per-Architecture Production Configs**: Generated cleanly in [configs/](file:///home/catid/distill_vos/configs/) inheriting [base_distill.yaml](file:///home/catid/distill_vos/configs/base_distill.yaml):
> `vid_vit5_ha_3d_iso_128m.yaml`, `vid_hhaa_wide_shallow_128m.yaml`, `vid_ha_interleaved_st_128m.yaml`, `vid_hhha_st_heavy_128m.yaml`, `vid_hhaa_2d1d_pyr_128m.yaml`, `vid_hhaa_3d_native_128m.yaml`.

---

## 2. Key Systems Discoveries & Root-Cause Analysis

### 2.1 Why Monolithic `torch.compile` Failed & How `forward_clip` Regional Compilation Won Big
1. **Monolithic `torch.compile(full_student)` (`>374s` timeout)**: Wrapping the entire VOS student in `torch.compile` unrolls all 14–26 backbone blocks PLUS all 8 frames of the growing-memory `MemoryBankAttentionPropagator` (`M=1..6` keys) + 8× `HighResMaskDecoder` + 8× `MaskValueEncoder` into a single `~10,000`-node Inductor graph that takes `>6 min` to compile.
2. **Critical `.forward_clip()` Discovery (`#198`)**: Calling `blk.compile()` on `CausalSTHyena2D1DBlock` and `CausalSTAttentionBlock` was initially a no-op because `video_backbones.py` calls `blk.forward_clip(x, regs=...)` directly (only `H_3d` overrides `forward()`). Compiling only `neck`/`mask_encoder`/`mask_decoder`/`projectors` yielded `+14.8%` (`5.36 c/s`) and `-8.3 GB` VRAM on `vid_vit5`. Explicitly compiling `blk.forward_clip = torch.compile(blk.forward_clip, mode="default")` when `type(mod).forward is nn.Module.forward and hasattr(mod, "forward_clip")` jumped `vid_vit5` from `5.36` → **`6.76 clips/s` (`+44.8%`)** and cut VRAM from `77.7 GB` → **`49.9 GB` (`-27.8 GB`)**!
3. **Zero-Recompile Variable-Res Validation**: Because `eval_utils.py` wraps `predict_video(...)` inside `torch.compiler.set_stance("force_eager")`, variable-resolution DAVIS-17 / MOSE / YTVOS-19 / AutoLabel validation bypasses all regional-compiled submodules cleanly with **exact `0` validation recompiles** across all 6 models.

### 2.2 Compiler Mode & CUDAGraphs Ablation (`default` vs `max-autotune-no-cudagraphs` vs `reduce-overhead`)
- **`default` (Regional)**: **CLEAR WINNER** across all 6 architectures (`+42.2%–48.2%`, `145–232s` cold compile, `-25` to `>-35 GB` VRAM, `0/0` recompiles, `0` NaNs).
- **`max-autotune-no-cudagraphs`**: Exceeded `300s` (still compiling at `>600s` on `vid_vit5`, the shallowest 14-layer model) — completely non-viable for 30–60 min fixed-budget sweeps.
- **`reduce-overhead` (CUDAGraphs)**: Strictly **incompatible** with multi-frame VOS training — crashes on `vid_vit5` with `RuntimeError: accessing gradient tensor output of CUDAGraphs that has been overwritten by a subsequent run` (`distill_loss.py`) and logs repeated `Unable to hit fast path of CUDAGraphs because outputs from a previous step still require backward` fallbacks on `vid_hhaa_2d1d_pyr_128m`.

### 2.3 Batch Size, Gradient Checkpointing, and DDP Tuning
- **DDP `static_graph=True` + `no_sync()` Conflict Caught & Fixed**: In PyTorch 2.14, combining `DDP(static_graph=True)` with `train_model.no_sync()` during `grad_accum > 1` triggers `RuntimeError: expect_autograd_hooks_ INTERNAL ASSERT FAILED at reducer.cpp:1732`. `train_distill.py:_wrap_ddp_and_compile` now automatically disables `static_graph` whenever `will_use_no_sync=True` (`grad_accum > 1`), while automatically enabling `static_graph=True` for `grad_accum == 1` (e.g. 4-GPU full-node champion runs with `bs=4 × ga=1 × 4 GPUs = 16`).
- **Optimal Microbatch (`bs=4 × grad_accum=2`, `grad_checkpointing=False`)**:
  - Beats `bs=2 × grad_accum=4` under Regional Compilation by **`+5.3%` to `+8.3%`** on every single architecture (`vid_vit5`: `6.76` vs `6.37`; `wide_shallow`: `6.24` vs `5.84`; `ha_interleaved`: `6.12` vs `5.78`; `hhaa_2d1d`: `5.81` vs `5.46`; `hhha_st_heavy`: `5.75` vs `5.46`; `hhaa_3d`: `4.58` vs `4.23`) while sitting safely at **`49.9–70.5 GB`** (`25–45 GB` headroom on 96 GB GPUs).
  - **Bonus `bs=8 × grad_accum=1, ckpt=0, static_graph=True` on `vid_vit5`**: Fit at `93.2 GB` (triggering `expandable_segments` retries) and measured **`6.71 c/s`**, slightly slower than `bs=4×2` (`6.76 c/s` at `49.9 GB`). Confirmed `bs=4×2` is superior on both speed and stability.
  - **`grad_checkpointing=True`**: Costs **`-9.7%` to `-12.3%`** throughput across all 6 models in eager mode (`vid_vit5`: `4.29` vs `4.76`; `wide_shallow`: `3.81` vs `4.29`; `ha_interleaved`: `3.76` vs `4.19`; `hhha_st_heavy`: `3.57` vs `4.04`; `hhaa_2d1d`: `3.59` vs `4.02`; `hhaa_3d`: `2.84` vs `3.24`) AND doubles Regional Compilation trace time. Since Regional Compilation brings `bs=4×2 ckpt=0` down to `50–70.5 GB`, **`grad_checkpointing=False` wins universally**.
- **Fused AdamW + DDP `bucket_cap_mb=50` + `gradient_as_bucket_view=True`**: Consistent **`+0.5%` to `+1.3%`** gain over unfused AdamW + `bucket_cap_mb=25` across all 6 architectures with `gn_rel <= 3e-6`. `bucket_cap_mb=100` tied `50` within `0.1%`.
- **`channels_last=True`**: Tested on both isotropic (`vid_vit5`: `4.69` vs `4.76`, `-1.5%`) and pyramid (`wide_shallow`: `4.19` vs `4.22`, `-0.7%`) — **slower** due to Linear/SDPA/FFT layout transposes. Kept **`channels_last=False`**.
- **HyenaND FFT Backend**: `subq_ops_auto` (using `subq_fused` on `<=16×16` grids and `subq_ops` on larger grids) tied or edged `subq_ops` across all 6 models; forcing `subq_ops_fused` globally fails with `RuntimeError: fused_fft_conv2d_fwd failed with error: invalid argument (CUDA error 1)` on `>16×16` grids. Kept **`fft_backend: subq_ops_auto`**.

### 2.4 Online SAM 2.1 Large Teacher Resolution Pareto (`768×768` vs `512×512`)
Comparing compiled `768×768` (`88.44%` DAVIS-17 teacher ceiling) vs compiled `512×512` (`85.10%` DAVIS-17 teacher ceiling) end-to-end on 2× Blackwell (`Regional default` student, `bs=4×2` for `vid_vit5`, `bs=2×4` for pyramids):

| Architecture | Regional `768×768` (`bs=2×4` / `bs=4×2`) | Regional `512×512` (`bs=2×4` / `bs=4×2`) | `512` Speedup vs Same-BS `768` | Note |
|---|---:|---:|---:|---|
| `vid_vit5_ha_3d_iso_128m` | 6.37 / **6.76 c/s** | — / **7.92 c/s** | **`+17.2%`** | Fastest student → highest teacher share |
| `vid_hhaa_wide_shallow_128m` | 5.84 / **6.24 c/s** | 6.58 / ~7.0 c/s | `+12.7%` | Strong teacher headroom |
| `vid_ha_interleaved_st_128m` | 5.78 / **6.12 c/s** | 6.42 / ~6.8 c/s | `+11.1%` | Balanced student/teacher split |
| `vid_hhha_st_heavy_128m` | 5.46 / **5.75 c/s** | 6.03 / ~6.4 c/s | `+10.4%` | Balanced student/teacher split |
| `vid_hhaa_2d1d_pyr_128m` | 5.46 / **5.81 c/s** | 6.02 / ~6.4 c/s | `+10.3%` | Balanced student/teacher split |
| `vid_hhaa_3d_native_128m` | 4.23 / **4.58 c/s** | 4.55 / ~4.9 c/s | `+7.6%` | Student 3D-FFT bound (`4.58` @ `bs=4, 768` > `4.55` @ `bs=2, 512`!) |

**Recommendation**: Keep **`teacher_hw: [768, 768]`** (`compile_mode: default`) as the canonical Wave 1 default (`+3.34%` higher DAVIS-17 teacher ceiling `88.44%` vs `85.10%` for only `7.6%–17.2%` throughput delta), while keeping `512×512` trivially toggleable via `--config` overlay for speed-vs-teacher-quality ablations!

---

## 3. Full Per-Architecture Benchmark Breakdown (All 64 Runs)

<details>
<summary>Complete measured 2-GPU DDP table on cashew (click to expand)</summary>

- **`vid_vit5_ha_3d_iso_128m` (`126.28M`, 21 compiled submodules)**:
  - `01_eager_ref_bs2x4`: `4.67 c/s` (`3426.0 ms`, `41.9G`, ref)
  - `02_eager_bs2x4_fused_ddp50`: `4.72 c/s` (`3387.5 ms`, `41.9G`, `gn_rel=3e-6`)
  - `03_eager_bs4x2_nockpt`: `4.76 c/s` (`3362.2 ms`, `77.7G`, `gn_rel=6.4e-5`)
  - `04_eager_bs4x2_ckpt`: `4.29 c/s` (`3732.3 ms`, `41.8G`, `gn_rel=6.2e-5`)
  - `05_eager_bs8x1_ckpt_static`: `4.17 c/s` (`3832.7 ms`, `78.2G`, `gn_rel=1.9e-5`)
  - `06_channels_last`: `4.69 c/s` (`3413.4 ms`, `77.7G`, `gn_rel=1.5e-5`)
  - `07_fft_subq_ops`: `4.76 c/s` (`3363.2 ms`, `77.7G`, `gn_rel=6.1e-5`)
  - `08_fft_subq_ops_fused`: `error` (`fused_fft_conv2d_fwd CUDA error 1`)
  - `09_ddp_bucket100`: `4.76 c/s` (`3363.0 ms`, `77.7G`, `gn_rel=6.4e-5`)
  - `10_eager_student_compile_teacher`: `5.13 c/s` (`3119.8 ms`, `59.0s` comp, `77.7G`)
  - **`11_regional_default_both` (`bs=4×2, 768`)**: **`6.76 c/s`** (`2366.6 ms`, `159.9s` comp, **`49.9G`**, `0/0` recomp, `0` NaNs)
  - `12_regional_max_autotune_nocg`: timeout `>600s`
  - `13_regional_reduce_overhead`: `error` (CUDAGraphs buffer overwrite)
  - `14_regional_alt_bs2x4_ck0`: `6.37 c/s` (`2511.1 ms`, `158.7s` comp, `28.1G`)
  - `15_regional_default_teacher512`: `7.92 c/s` (`2020.8 ms`, `72.0s` warm-student comp, `49.9G`)
  - `16_bonus_bs8x1_ck0_static_regional`: `6.71 c/s` (`2384.9 ms`, `177.3s` comp, `93.2G`)

- **`vid_hhaa_wide_shallow_128m` (`126.11M`, 26 compiled submodules)**:
  - `01_eager_ref_bs2x4`: `4.21 c/s` (`3803.8 ms`, `49.0G`) | `02_fused_ddp50`: `4.22 c/s` (`49.0G`)
  - `03_bs4x2_nockpt`: `4.29 c/s` (`91.5G`) | `04_bs4x2_ckpt`: `3.81 c/s` (`42.6G`) | `05_bs8x1_ckpt_static`: `3.72 c/s` (`79.9G`)
  - `06_channels_last`: `4.19 c/s` (`49.0G`) | `07_fft_subq_ops`: `4.23 c/s` | `09_ddp_bucket100`: `4.23 c/s`
  - `10_eager_student_compile_teacher`: `4.45 c/s` (`3594.2 ms`, `59.6s` comp)
  - `11_regional_default_both` (`bs=2×4`): `5.84 c/s` (`2739.6 ms`, `190.7s` comp, `32.5G`)
  - **`14_regional_alt_bs4x2_ck0` (`bs=4×2, 768`)**: **`6.24 c/s`** (`2564.0 ms`, `192.1s` comp, **`58.4G`**, `0/0` recomp, `0` NaNs)
  - `15_regional_default_teacher512` (`bs=2×4`): `6.58 c/s` (`2433.3 ms`, `77.1s` comp, `32.5G`)

- **`vid_ha_interleaved_st_128m` (`129.43M`, 34 compiled submodules)**:
  - `01_eager_ref_bs2x4`: `4.15 c/s` (`3855.4 ms`, `52.0G`) | `02_fused_ddp50`: `4.19 c/s` (`52.0G`)
  - `03_bs4x2_nockpt`: **OOM** (`94.86 GiB`) | `04_bs4x2_ckpt`: `3.76 c/s` (`42.5G`) | `07_fft_subq_ops`: `4.18 c/s`
  - `10_eager_student_compile_teacher`: `4.39 c/s` (`3644.1 ms`, `60.1s` comp)
  - `11_regional_default_both` (`bs=2×4`): `5.78 c/s` (`2769.8 ms`, `233.4s` comp, `34.2G`)
  - **`14_regional_alt_bs4x2_ck0` (`bs=4×2, 768`)**: **`6.12 c/s`** (`2612.2 ms`, `231.6s` comp, **`61.1G`**, `0/0` recomp, `0` NaNs)
  - `15_regional_default_teacher512` (`bs=2×4`): `6.42 c/s` (`2491.2 ms`, `80.1s` comp, `34.2G`)

- **`vid_hhha_st_heavy_128m` (`128.80M`, 36 compiled submodules)**:
  - `01_eager_ref_bs2x4`: `3.99 c/s` (`4011.1 ms`, `57.3G`) | `02_fused_ddp50`: `4.04 c/s` (`57.3G`)
  - `03_bs4x2_nockpt`: **OOM** (`94.85 GiB`) | `04_bs4x2_ckpt`: `3.57 c/s` (`42.6G`) | `07_fft_subq_ops`: `4.03 c/s`
  - `10_eager_student_compile_teacher`: `4.24 c/s` (`3774.6 ms`, `60.4s` comp)
  - `11_regional_default_both` (`bs=2×4`): `5.46 c/s` (`2928.1 ms`, `223.8s` comp, `38.7G`)
  - **`14_regional_alt_bs4x2_ck0` (`bs=4×2, 768`)**: **`5.75 c/s`** (`2783.2 ms`, `225.0s` comp, **`70.5G`**, `0/0` recomp, `0` NaNs)
  - `15_regional_default_teacher512` (`bs=2×4`): `6.03 c/s` (`2652.6 ms`, `81.9s` comp, `38.7G`)

- **`vid_hhaa_2d1d_pyr_128m` (`126.91M`, 36 compiled submodules)**:
  - `01_eager_ref_bs2x4`: `3.99 c/s` (`4005.1 ms`, `51.3G`) | `02_fused_ddp50`: `4.02 c/s` (`51.3G`)
  - `03_bs4x2_nockpt`: **OOM** (`95.01 GiB`) | `04_bs4x2_ckpt`: `3.59 c/s` (`42.4G`) | `07_fft_subq_ops`: `4.01 c/s`
  - `10_eager_student_compile_teacher`: `4.21 c/s` (`3799.4 ms`, `60.2s` comp)
  - `11_regional_default_both` (`bs=2×4`): `5.46 c/s` (`2928.7 ms`, `176.1s` comp, `34.0G`)
  - **`14_regional_alt_bs4x2_ck0` (`bs=4×2, 768`)**: **`5.81 c/s`** (`2753.5 ms`, `177.4s` comp, **`60.5G`**, `0/0` recomp, `0` NaNs)
  - `15_regional_default_teacher512` (`bs=2×4`): `6.02 c/s` (`2656.7 ms`, `74.1s` comp, `34.0G`)

- **`vid_hhaa_3d_native_128m` (`126.59M`, 36 compiled submodules)**:
  - `01_eager_ref_bs2x4`: `3.22 c/s` (`4962.8 ms`, `58.1G`) | `02_fused_ddp50`: `3.24 c/s` (`58.1G`)
  - `03_bs4x2_nockpt`: **OOM** (`95.00 GiB`) | `04_bs4x2_ckpt`: `2.84 c/s` (`42.4G`) | `07_fft_subq_ops`: `3.23 c/s`
  - `10_eager_student_compile_teacher`: `3.36 c/s` (`4759.8 ms`, `40.3s` comp)
  - `11_regional_default_both` (`bs=2×4`): `4.23 c/s` (`3783.4 ms`, `144.1s` comp, `37.8G`)
  - **`14_regional_alt_bs4x2_ck0` (`bs=4×2, 768`)**: **`4.58 c/s`** (`3493.1 ms`, `145.6s` comp, **`65.5G`**, `0/0` recomp, `0` NaNs)
  - `15_regional_default_teacher512` (`bs=2×4`): `4.55 c/s` (`3513.5 ms`, `51.8s` comp, `37.8G`)

</details>

---

## 4. Distillation Stack & Verification Summary

- **[src/losses/distill_loss.py](file:///home/catid/distill_vos/src/losses/distill_loss.py)**:
  - Strictly FP32 computation across all terms.
  - Hard GT VOS (`BootstrappedCrossEntropyLoss` + `SoftDiceLoss` + per-object BCE + `1/8` aux, exact `atol=1e-6` parity with verified `edge_video/src/losses/vos_loss.py`, exact DAVIS void-`255` & `0.0`-grad mid-video prompt exclusion).
  - `FeatureProjectorBank` (`1×1 Conv + ChannelLayerNorm2d / GroupNorm / MLP`, kept outside ~128M student weights) + `MultiScaleFeatureKDLoss` (Cosine + Smooth-L1/Norm-L2 + video-native Temporal-Delta with static-frame motion guard + optional `scene_mem_feat_16` routing + wall-clock cosine decay).
  - `MaskLogitKDLoss` (exact zero-floor temperature-scaled Binary KL + Multi-Object Softmax KL + GPU morphological boundary weighting, strict `0.0` prompt & void-`255` leakage).
  - `SpatialAffinityKDLoss` (`self_sim`, `temporal_sim`, `both`, `proto_contrast`, dimension-agnostic on `feat_16`).
  - `DistillVOSLoss` with seamless 2-stage video-native budget split (`clip_len >= 4` & `stage1_clip_len >= 4` enforced).
- **[src/optim/ema.py](file:///home/catid/distill_vos/src/optim/ema.py) & [src/optim/eval_utils.py](file:///home/catid/distill_vos/src/optim/eval_utils.py)**:
  - Fused `torch._foreach_lerp_` Parallel Multi-EMA tracking 3 configs simultaneously (`power_s05` $\sigma_{\text{rel}}=0.05/\gamma=16.97$, `power_s10` $\sigma_{\text{rel}}=0.10/\gamma=6.94$, `warmup_998` $d=0.998$) in `fp32` (zero `bf16` rounding stagnation, ~1.5 GB total for 3×128M shadows).
  - Pointer-preserving in-place `apply_shadow(name, raw_model)` preserving DDP/AdamW/compile data pointers and calling `clear_static_filter_cache()` on enter & exit.
  - Uncompiled LPT-sharded GPU `F.conv2d` contour-F evaluation (`torch.compiler.set_stance("force_eager")`, bit-exact static filter cache cleared per video) + `_preserve_training_caches(model)` snapshotting/restoring `SIRENPositionalEmbeddingND._buffers['grid_cache']`, `L_cache_per_axis`, `_BLOCK_CAUSAL_MASK_CACHE`, and `_SPATIAL_ROPE_ANGLES_CACHE` across variable-resolution validation (preventing a `+11.4 GB` VRAM / `-12%` throughput post-validation Hyena recompile cliff!). Scores `raw` + all EMA shadows on DAVIS-17 + full final eval across DAVIS-17, MOSE-dev, YTVOS-19-dev, AutoLabel-val, and AutoLabel-v2-val.
- **[src/train_distill.py](file:///home/catid/distill_vos/src/train_distill.py)**:
  - Regional compilation with `_ensure_regional_dynamo_limits(min_limit=64, min_accum=512)` so all 6 architectures (up to 22 blocks/class with distinct `drop_path_prob` scalars at `drop_path_rate=0.15`, including 2-stage `T=4 -> T=8`) compile 100% of blocks with `0` steady-state recompiles and zero silent eager fallback.
  - Synchronized rank-0 `dist.broadcast` pure-training wall-clock budget timer (paused during validation & checkpointing), separate `compile_sec`, `pure_train_sec`, `total_wall_sec`, and `total_wall_incl_eval_sec` reporting, time-based cosine LR decay, 60-min NCCL timeout, single-sync symmetric DDP NaN guard, atomic `summary.json`/`metrics.jsonl`/`best.ckpt`/`last.ckpt`, completed-run resume guard, and 100% CLI & schema parity with `orchestrator/launch_distill.py`.
- **Automated Tests Verified**:
  - `pytest -v src/optim/test_distill_stack.py`: **24/24 PASSED** (all 12 original tests + Wave 6/7 tests + 4 Wave-11 tests covering SAM-2.1 high-res `s8` KD + exact `0.0` post-drop grad, decoupled `muon_wd`/`adamw_wd`/`muon_momentum`, Stage-2 step-up config/cache prewarm/CLI flags, and all 3 Wave-11 architecture configs).
  - `pytest -v src/teacher/test_teacher.py` (`work` GPU 0, `HF_HUB_OFFLINE=1`): **12/12 PASSED** (including opt-in `return_high_res_s8=True` backward compatibility & `cos > 0.9999` parity between `extract_features()` and `forward()`).
  - `pytest -v src/teacher/test_dinov2_teacher.py` (`work` GPU 0, `HF_HUB_OFFLINE=1`): **4/4 PASSED** (frozen hygiene/autograd, `0.0` bit-exact future-frame & batch leakage, 4-quadrant spatial coordinate alignment + odd `371×513` shape, `392×644` `torch.compile(default)` parity `cos > 0.999` & `0` recompiles).
  - Live 2-GPU DDP `cashew` & `work` tests: synchronized `--time-budget-sec`, auto-resume, 2-stage `T=4 -> T=8` transition, asymmetric rank-0 NaN DDP recovery, plus Wave 6 end-to-end production smoke runs (Muon + WSD `sqrt` + `swa_stage2` + GPU random occlusion `0.30` + `max_stride=10` on `vid_hhha_st_heavy_128m`, AND Dual-Teacher SAM-2.1 `384×640` + DINOv2-L `336×560` + 3-stage `features_only -> full_video scene_mem_feat_16/logit_kd -> teacher_off` + Muon + WSD `cosine` + `swa_stage2` on `vid_vit5_ha_3d_iso_128m` under `DDP(static_graph=True)` + Regional `torch.compile(default)` -> `0` NaNs, `0` steady-state recompiles, clean auto-resume, pure student CPU checkpoint verified).

---

## 5. Wave 6 R&D Breakthroughs — Verified Benchmarks (`cashew` & `work`, Blackwell)

All 4 Wave 6 features are **100% opt-in** via YAML/CLI flags (all Rounds 1–5 configs resolve identically).

### 5.1 GPU Muon Optimizer (`src/optim/muon.py`, `train.optimizer: muon`)
- **Formulation**: Quintic Newton-Schulz (`ns_steps=5`) in `bf16` with FP32 Frobenius pre-normalization (`0.0` exact output & `0` NaNs on zero/extreme grads), Nesterov momentum (`0.95`), Moonlight RMS-match scaling (`0.2 * sqrt(max(out, in))`), decoupled weight decay, shape-bucketed batched `bmm` + fused `torch._foreach_lerp_` updates, paired with CUDA fused `AdamW` for 1D biases/norms/embeddings/stems/heads/SIREN filter kernels/projectors (`87.8%–90.5%` of ~128M student weights on Muon; `muon_include_conv1x1` opt-in adds `~2.9M` hidden 1×1 projections).
- **Measured on `cashew` (`2× RTX PRO 6000 Server Ed`, `vid_hhha_st_heavy_128m`, `384×640, T=8, bs=4×1`, compiled student `908.36 ms/step`)**:
  - **Fused AdamW baseline**: `opt_step = 3.28–10.13 ms`, `max_ddp_rank_diff = 0.000e+00`, `0` NaNs, `58.6 GB` VRAM.
  - **Fused Muon (`2D`)**: `opt_delta = +12.10 ms` (**`+1.33%`** overhead on fastest student-only step; **`~+1.1%`** with online teacher!), **`max_ddp_rank_diff = 0.000e+00`** (bit-exact DDP parity), `0` NaNs, `58.6 GB` VRAM.
  - **Fused Muon (`+conv1x1`)**: `opt_delta = +13.44 ms` (**`+1.48%`** overhead), **`max_ddp_rank_diff = 0.000e+00`**, `0` NaNs.

### 5.2 WSD (Warmup-Stable-Decay) LR Schedule + Stage-2 SWA (`mode: swa_stage2`)
- **WSD (`train.lr_schedule: wsd`, `wsd_decay_frac: 0.35`, `wsd_decay_type: cosine | sqrt | linear`)**: True linear warmup `[0, warmup_frac)` → flat peak LR plateau `[warmup_frac, 1 - wsd_decay_frac]` (synergizing with Stage-1 teacher feature imprint up to `teacher_stop_frac=0.65`) → clean decay over `[0.65, 1.0]`. (Also fixed legacy `warmup_frac` floor bug so `warmup_steps=0` delivers a true linear `[0, warmup_frac)` ramp instead of saturating in 9 steps.)
- **Stage-2 SWA / Checkpoint-Soup EMA (`mode: swa_stage2`, `start_frac: 0.65`)**: Mirrors live weights prior to `start_frac` (`num_updates=0`, so early periodic vals never see step-0 init), then computes the exact FP32 uniform arithmetic mean across `[start_frac, 1.0]` via fused `torch._foreach_lerp_`.

### 5.3 Dual-Teacher Feature Distillation (`SAM-2.1 Hiera-Large` + `DINOv2-Large with Registers`)
- **`facebook/dinov2-with-registers-large` (`src/teacher/dinov2_teacher.py`)**: Public non-gated (`304.37M` params, `hidden_size=1024`, `patch_size=14`, `4` registers, exact ImageNet mean/std parity, synced & offline-verified across 6/6 hosts).
- **Measured on `work` GPU 0 (`bf16`, `torch.compile(mode="default")`, `T=8`)**:
  - **`336×560` (`24×40` patches — exact 1:1 grid match to student `feat_16` @ `384×640`)**: **`21.17 ms/clip`** (`B=2`, `1.01 GB`) / **`22.65 ms/clip`** (`B=4`, **`1.08 GB` VRAM**, `8.74s` warmup) / **`23.10 ms/clip`** (`B=8`, `1.49 GB`).
  - **`392×644` (`28×46` patches)**: `30.40 ms/clip` (`B=2`, `1.23 GB`) / `31.86 ms/clip` (`B=4`, `1.33 GB` VRAM).
- **Independent `aux_projectors` (`0.264M` `1×1 Conv+LN`)**: Kept strictly outside `raw_model` (zero student param pollution), regionally compiled, and zero-touched in `_ddp_zero` after `teacher_stop_frac` for `DDP(static_graph=True)` safety.

### 5.4 3-Stage Progressive Memory KD + GPU Non-Prompt Random Occlusion
- **3-Stage Progressive Memory KD (`loss.stage_mem_start: 0.35`, `teacher_stop_frac: 0.65`)**:
  - Pre-warms `Sam2VideoTeacher`'s full-video `_vision_fpn_runner` ONCE during `compile_warmup_steps` so `Stage 1 (features_only) -> Stage 2 (full_video scene_mem_feat_16 + boundary-weighted MaskLogitKD) -> Stage 3 (teacher_off)` transitions with **exact `0` steady-state recompiles** and `0 ms` stall!
  - Measured end-to-end on `cashew` 2-GPU DDP (`vid_vit5_ha_3d_iso_128m`, `bs=4×1`, Dual-Teacher SAM-2.1 `384×640` + DINOv2-L `336×560` + Muon + WSD + `swa_stage2` + GPU occlusion `0.25`): **Stage 1 `7.8–7.9 c/s` (`48.8 GB`) → Stage 2 `7.1–7.4 c/s` (`50.0 GB`) → Stage 3 `10.1 c/s` (`50.0 GB`)**, **`8.38 c/s` blended**, **`0` NaNs**, **`0` steady-state recompiles**!
- **GPU Random Occlusion (`data.random_occlude_prob`, `data.max_stride=10`)**: Pure-GPU zero-sync vectorized cutout (`0.462 ms/batch` at `B=4, T=8, 384×640, max_boxes=2`), strictly protecting frame `0` and all valid mid-video prompt frames (`0.0` bit-exact diff), keeping teacher inputs clean by default for amodal temporal memory distillation.

---

## 6. Wave 11 Training-Recipe Upgrades — Verified Benchmarks (`cashew` & `work`, Blackwell)

All 3 Wave-11 upgrades are **100% opt-in and backward-compatible** (all Rounds 1–10 configs resolve identically with default `teacher_s8_weight=0.0`, `stage2_*=null`, `muon_weight_decay=null`).

### 6.1 Zero-Extra-Teacher-FLOP SAM-2.1 High-Res `s8` Feature KD (`--teacher-s8-weight`, default `0.0`)
- **Teacher (`src/teacher/teacher_wrapper.py`)**: Opt-in `return_high_res_s8=True` exposes SAM-2.1's `mask_decoder.conv_s1(fpn_8)` (`64ch`, `48×80` at `384×640`) via `_VisionFeaturesWithS8Runner` in `extract_features()` and zero-cost reuse of `s1_bt` in `forward()`, while default `return_high_res_s8=False` preserves exact legacy dict keys `{"feat_4", "feat_8", "feat_16"}`.
- **Measured Compiled Latency Overhead (`work` GPU 0, `bf16`, `torch.compile(default)`, `B=4, T=8, 384×640`, 5 warmup + 20 timed)**:
  - **`512×512` teacher**: `90.17 ms` (`22.54 ms/clip`) → `90.33 ms` (`22.58 ms/clip`), delta **`+0.16 ms` (`+0.18%`)**.
  - **`768×768` teacher**: `212.40 ms` (`53.10 ms/clip`) → `213.22 ms` (`53.31 ms/clip`), delta **`+0.83 ms` (`+0.39%`)**.
- **Student Projector (`DistillTrainWrapper.s8_projector`)**: Lightweight `1×1 Conv + ChannelLN` (`256 → 64`, `0.0165M` params) compiled regionally, assigned strictly to Aux-AdamW (`is_projector=True`), excluded from `raw_model`/EMA/`best.ckpt["model"]` (saved in `last.ckpt`), and zero-touched via `_ddp_zero` post-`teacher_stop_frac` (`0.0` exact post-drop grad, `DDP(static_graph=True)` safe).

### 6.2 Stage-2 Post-Teacher High-Res / Longer-Clip Step-Up (`--stage2-img-size H W`, `--stage2-num-frames T`, `--stage2-batch-size`, `--stage2-grad-accum`)
- **Design (`src/train_distill.py`)**: At the exact rank-0-broadcast step crossing `teacher_stop_frac` (e.g. `0.65`), tears down Stage-1 DataLoader workers, frees dropped teacher GPU weights, calls `_prewarm_stage2_caches()` (clears stale Stage-1 static/mask/RoPE caches and eagerly pre-extends all 2D/3D `SIRENPositionalEmbeddingND.grid_cache` + `L_cache_per_axis` buffers to Stage-2 shape under `force_eager`), builds `loader_post_drop` (`DistributedSampler` with distinct `seed_offset=62674`), raises regional Dynamo limits (`min_limit=128, min_accum=1024`), auto-disables `static_graph` if `stage2_grad_accum > 1` (`no_sync()` safety), and pauses `time_budget_sec` across the single Stage-2 shape compile step so WSD cosine decay stays smooth with zero progress jump (`pure_train_sec` fair; `stage2_compile_sec` & `total_wall_sec` logged honestly).
- **Verified 2-GPU Blackwell DDP Measurements (`eff_bs=8`, `Muon+conv1x1`, `WSD`, `fast_multi_swa85`, `s8=0.5`, `stop=0.65`, `features_only=1`, real `train_distill_v2_clips.json`, mid-Stage-2 DAVIS-17 val)**:

| Model | Host (2G) | Stage-2 Step-Up | S1 VRAM / `c/s` (`768` teacher) | **S2 Peak VRAM** | **S2 Steady `c/s`** | S2 Compile (Cold / Warm) | S2 Ongoing Recompiles | NaNs |
|---|---|---|---|---|---|---|---|---|
| `vid_hhha_st_heavy_128m` | `cashew` | `448×768`, `T=8`, `bs=4×1` | `65.1G` / `6.69 c/s` | `84.14G` (`12G` free) | **`5.49 c/s`** | `312.4s` / **`48.9s`** | **`0`** (incl. post-val!) | **`0`** |
| `vid_hhha_st_heavy_128m` | `cashew` | `448×768`, `T=8`, **`bs=2×2`** | `64.9G` / `6.75 c/s` | **`64.87G`** (`31G` free) | **`5.34 c/s`** | `301.2s` | **`0`** | **`0`** |
| `vid_hhha_st_heavy_128m` | `cashew` | `384×640`, **`T=12`**, **`bs=2×2`** | `64.9G` / `6.67 c/s` | **`64.87G`** (`31G` free) | **`5.03 c/s`** (`60.4 fps`) | `290.5s` | **`0`** | **`0`** |
| `vid_vit5_hhha_3d_iso_128m` | `work` | `448×768`, `T=8`, **`bs=4×1`** | `52.0G` / `8.00 c/s` | **`65.55G`** (`30G` free) | **`6.75 c/s`** | `234.7s` | **`0`** (incl. post-val!) | **`0`** |
| `vid_vit5_hhha_3d_iso_128m` | `work` | `384×640`, **`T=12`**, **`bs=4×1`** | `52.0G` / `7.94 c/s` | **`69.75G`** (`26G` free) | **`6.68 c/s`** (`80.2 fps`) | `216.1s` | **`0`** (incl. post-val!) | **`0`** |

- **Round-11 Launch Recommendation**:
  - For **`vid_hhha_st_heavy_128m`** (and `vid_hhha_v2_rope_128m` / `vid_vit5_s8_hhha_128m`): use `--stage2-batch-size 2 --stage2-grad-accum 2` (or `bs=4×1` on `96G` for `448×768` at `84.1G`) — `bs=2×2` keeps peak VRAM flat at **`64.9G`** (`-19.3G` vs `bs=4×1`) with only `-2.7%` throughput delta (`5.34` vs `5.49 c/s`) and safely supports `T=12` (`5.03 c/s`, `64.9G`)!
  - For **`vid_vit5_hhha_3d_iso_128m`** (and `vid_vit5_hhha_wide_iso_128m`): run full **`bs=4×1`** directly for BOTH `448×768` (`65.55G`, `6.75 c/s`) and `T=12` (`69.75G`, `6.68 c/s`) with `DDP(static_graph=True)` and `26–30G` VRAM headroom!

### 6.3 Decoupled `--muon-wd` vs `--adamw-wd` + `--muon-momentum` + `--muon-include-conv1x1`
- Exposed cleanly via CLI and YAML in `src/train_distill.py` & `src/optim/muon.py`, logged explicitly in the startup Muon partition banner and `summary.json` (`adamw_wd`, `muon_wd`, `muon_momentum`, `muon_include_conv1x1`), and unit-tested for exact per-group weight decay & momentum separation (including `muon_wd=0.0` vs `adamw_wd>0`, `no_wd=0.0`, and `0.0` momentum bleed into Aux-AdamW).
- Added Wave-11 per-architecture configs: `configs/{vid_hhha_v2_rope_128m,vid_vit5_s8_hhha_128m,vid_vit5_hhha_wide_iso_128m}.yaml` (all verified in `test_distill_stack.py`, `24/24` PASS).

---

## 7. Wave 12 Distillation, Optimizer, Data & Eval Upgrades — Verified Benchmarks (`cashew`, `work`, `foureyes`)

All 4 Wave-12 upgrades are **100% opt-in and backward-compatible** (`tiny_zoom_prob=0.0`, `muon_precond=none`, `muon_nesterov_alpha=1.0`, `empty_max_logit_weight=0.0`, `eval.hmm_bayes=false`), verified by **`37/37` Blackwell GPU pytest PASS** (`13/13` `test_wave12_distill.py` + `24/24` `test_distill_stack.py` in `27.03s` on `work` GPU 0).

### 7.1 `Turbo-AOL` + `Zero-Buffer MARS-α` (`src/optim/muon.py`)
- **`Turbo-AOL` (`--muon-precond aol`, Boissin et al. `arXiv:2512.04632`)**: Zero-extra-GEMM Step-0 Gram-reuse preconditioner (`D_ii = (sum_j |A_ij|)^{-1/2} / 1.01` accumulated in FP32; Schur's test guarantees `||(D/1.01)A(D/1.01)||_2 <= 0.980 < 1`, zero-row/zero-matrix safe). Cuts rectangular row-imbalanced orth error `~2.0×` (`0.64 → 0.32`, Jordan 5-step minimax floor), rescues collapsed singular values (`sv_min` `0.02 → 0.67`, `>10×`), lifts `||U||_F / sqrt(r)` `0.76 → 0.92`, and matches `b300_400m_scratch` reference (`cos = 0.9995`). *Round-12 LR note*: test `~0.80–0.85×` `muon_lr` alongside iso-`muon_lr` because AOL lifts update Frobenius norm on ill-conditioned layers.
- **`Zero-Buffer MARS-α` (`--muon-nesterov-alpha 0.50`, default `1.0`)**: Exact scale-invariant equivalent `u = α(1-β)g + β b_new` with **`0` extra state tensors (`0 MB` VRAM)**; `α=1.0` hits the bit-exact legacy `torch._foreach_lerp` path (`0.0` diff), `α=0.0` matches `nesterov=False` bit-for-bit.
- **Measured Standalone GPU Microbenchmark (`work` Blackwell GPU 0, `include_conv1x1=True`, 10 warmup + 40 timed)**:

| Model | `precond` | `alpha` | `muon_ms / step` | Delta vs Baseline | Steady VRAM | Peak VRAM | Extra State Keys | Non-Finite |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `vid_vit5_s8_hhha_128m` (`118.13M` / `176t`) | `none` | `1.00` | `17.503 ms` | — | `1613.2 MB` | `2807.8 MB` | `[]` | `0` |
| `vid_vit5_s8_hhha_128m` | `aol` | `1.00` | `18.587 ms` | **`+1.084 ms` (`+0.10%`/step)** | `1617.8 MB` | `2812.4 MB` | `[]` | `0` |
| `vid_vit5_s8_hhha_128m` | `aol` | `0.50` | `19.172 ms` | **`+1.669 ms` (`+0.16%`/step)** | `1622.4 MB` | `2817.0 MB` | `[]` | `0` |
| `vid_hhha_st_heavy_128m` (`118.74M` / `206t`) | `none` | `1.00` | `14.971 ms` | — | `1641.8 MB` | `2412.0 MB` | `[]` | `0` |
| `vid_hhha_st_heavy_128m` | `aol` | `1.00` | `15.820 ms` | **`+0.849 ms` (`+0.08%`/step)** | `1623.4 MB` | `2393.6 MB` | `[]` | `0` |
| `vid_hhha_st_heavy_128m` | `aol` | `0.50` | `16.452 ms` | **`+1.481 ms` (`+0.14%`/step)** | `1628.2 MB` | `2398.4 MB` | `[]` | `0` |

- **2-GPU DDP Bit-Exact Rank Consistency (`work` 2G, `Turbo-AOL + MARS-α=0.50`, 8 steps)**:
  - `vid_vit5_s8_hhha_128m`: **`max_rank_diff = 0.000e+00`**, `non_finite = 0`
  - `vid_hhha_st_heavy_128m`: **`max_rank_diff = 0.000e+00`**, `non_finite = 0`

### 7.2 Tiny-Target Zoom-In (`src/data/vos_dataset.py`) + Empty-Frame Max-Logit Calibration (`src/losses/distill_loss.py`) + Aliased-Submodule EMA Fix (`src/optim/ema.py`)
- **Tiny-Target Zoom-In (`--tiny-zoom-prob`, default `0.0`)**: Zooms `1.35–1.80×` (`~1.8–3.2×` pixel area) centered on frame-0 targets with `area ∈ [2e-4, 2.5e-2]`, strictly clamping crop bounds around the full target bbox (0 drops across all 4 corners + center, exact RGB↔mask↔prompt alignment), prioritizing the zoomed target into `chosen[0]`, and consuming `0` extra RNG calls when disabled.
- **Empty-Frame Max-Logit Calibration (`--empty-max-logit-weight`, default `0.0`, `margin=1.0`, `topk=1024`)**: Applies top-k `F.softplus(top_z + margin)` strictly on active supervised absent object-frames (`fg_count < 0.5 & valid_pix >= 1`), masking DAVIS void-255 and concurrently-prompted pixels to `-1e4`, contributing exact `0.0` grad on visible/prompt frames, and normalizing by **total active object-frames `vm.sum()`** (zero single-frame Dirac spikes, `DDP(static_graph=True)` safe).
- **Critical `ema.py` Aliased-Submodule Export Bug Fix**: Discovered during R11 checkpoint verification that models aliasing `feature_encoder.backbone = self.backbone` had duplicate keys in `state_dict()` where `SingleEMAShadow.export_state_dict` only overwrote canonical `named_parameters()` (`backbone.*`), leaving trailing `feature_encoder.backbone.*` at raw weights (silently reverting `r11_vit5_s8_hhha_srv` `swa_85` `63.41% → 62.62%` on reload!). Fixed `SingleEMAShadow.export_state_dict` via `id(param)` mapping across `named_parameters(remove_duplicate=False)` AND added `_reconcile_aliased_state_dict` on `--init-from` load in `src/train_distill.py` (restoring exact **`63.41% == 63.41%`** reload parity!).
- **Full Wave-12 Combo 2-GPU DDP Regional-Compile Verification (`Turbo-AOL + MARS-α=0.50 + tiny_zoom=0.20 + empty_w=0.30 + eval_hmm_bayes`, `384×640`, `T=8`, `bs=4×1`, `768×768` feat-only teacher, `stop=0.65`, real `train_distill_v2_clips.json`, 25 steps)**:

| Model | Host (2G) | S1 `c/s` → S2 `c/s` (Blended) | Peak VRAM | Compile (`2` stp) | Ongoing Recompiles | NaNs | `loss_empty` Range |
|---|---|---|---:|---:|---:|---:|---|
| `vid_vit5_s8_hhha_128m` | `cashew` | `6.7 → 8.3 c/s` (**`7.16 c/s`**) | **`66.33G`** | `343.1s` | **`0`** | **`0`** | `0.0492–0.1928` (smooth, finite) |
| `vid_hhha_st_heavy_128m` | `cashew` | `6.7 → 8.4 c/s` (**`7.21 c/s`**) | **`65.07G`** | `368.9s` | **`0`** | **`0`** | `0.0290–0.1745` (smooth, finite) |
| `vid_hhha_st_heavy_128m` | `work` | `7.1 → 9.1 c/s` (**`7.66 c/s`**) | **`65.07G`** | `428.0s` | **`0`** | **`0`** | `0.0290–0.1752` (smooth, finite) |

### 7.3 Zero-Train-Cost `HMM-Bayes` Temporal Gating (`src/optim/eval_utils.py`) — Instant Read-Only 5-Dataset Eval
- Fixed zero-shot defaults (`--eval-hmm-bayes`, `stay_prob=0.80`, `gamma=0.50`, `presence_topk=16`, `thresh=0.50` — **zero validation tuning, zero retraining**), evaluated single-pass on exact matched logits (zero `bf16` run-to-run variance) on both `#1` checkpoints (strictly read-only):

| Checkpoint (Host) | Mode | DAVIS-17 | MOSE-dev | YTVOS-19 | AutoLabel-v1 | AutoLabel-v2 | **3-std Mean** | **5-ds Mean** | Overhead |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r10_champ_hhha_4g`** (`foureyes`, `power_s015`) | Raw | `61.73%` | `46.57%` | `68.53%` | `64.57%` | `65.22%` | `58.94%` | `61.33%` | — |
| **`r10_champ_hhha_4g`** + **`HMM-Bayes`** | HMM | `61.70%` (`-0.03`) | `46.61%` (`+0.04`) | `68.57%` (`+0.04`) | `64.64%` (`+0.06`) | `65.32%` (`+0.10`) | **`58.96%` (`+0.02`)** | **`61.37%` (`+0.04`)** | `0.15–0.89 ms/fr` |
| **`r11_vit5_s8_hhha_srv`** (`cashew`, `swa_85`) | Raw | `63.41%` | `45.29%` | `67.91%` | `63.14%` | `63.48%` | `58.87%` | `60.64%` | — |
| **`r11_vit5_s8_hhha_srv`** + **`HMM-Bayes`** | HMM | `63.32%` (`-0.09`, flk `-0.0032`) | **`45.56%` (`+0.26`, flk `-0.0032`)** | `67.92%` (`+0.01`) | `63.26%` (`+0.12`) | **`63.85%` (`+0.37`)** | **`58.93%` (`+0.06`)** | **`60.78%` (`+0.13`)** | `0.19–1.18 ms/fr` |

- **Takeaway**: Zero-shot `HMM-Bayes` is **net positive on 4/5 datasets and BOTH aggregates (`+0.04` to `+0.13 pp` 5-ds, up to `+0.26 pp` MOSE & `+0.37 pp` AutoLabel-v2, `-0.0032` flicker)** even on uncalibrated R10/R11 checkpoints, at `< 1.2 ms/frame` overhead. Pairing `--eval-hmm-bayes` with `--empty-max-logit-weight 0.30` in Round 12 directly calibrates absent-frame emission logits for even larger occlusion gains.

---

## 8. Wave 13 Distillation, Data & Optimizer Upgrades — Verified Benchmarks (`cashew` & `work`, Blackwell)

All 3 Wave-13 upgrades are **100% opt-in and backward-compatible** (`boundary_loss_weight=0.0`, `boundary_kernel=5`, `tiny_obj_loss_boost=1.0`, `tiny_obj_area_thresh=0.025`, `temporal_stride_mix=false`, `muon_scale_mode=spectral`, `muon_mup_d_ref=768`, `adamw_cautious=false`), verified by **`50/50` Blackwell GPU pytest PASS** (`13/13` `test_wave13_distill.py` + `13/13` `test_wave12_distill.py` + `24/24` `test_distill_stack.py` in `62.02s` on `work` GPU 0, `0` skipped, `0` failed).

### 8.1 Boundary-Band + Small-Object-Weighted GT Loss (`src/losses/distill_loss.py`)
- **Flags**: `--boundary-loss-weight` (default `0.0`), `--boundary-kernel` (odd `>=3`, default `5`), `--tiny-obj-loss-boost` (default `1.0`), `--tiny-obj-area-thresh` (default `0.025`).
- **Design**:
  - **Morphological Contour Band**: Computes `band = clamp(max_pool2d(y, k) - (-max_pool2d(-y, k)), 0, 1)` under `no_grad()`, intersects strictly with non-void/non-prompt pixels (`band_valid = band * vp_f`), restricts strictly to visible objects with non-empty valid contour (`is_vis_obj & (band_pix_count >= 1.0)`), and computes `0.5 * (BCE_band + SoftDice_band)` normalized by `vm_w.sum().clamp_min(1.0)` (anti-Dirac scaling; exact `0.0` prompt/void/absent/full-frame gradient; exposed as `loss_boundary` in `metrics.jsonl` and logs).
  - **Small-Object Inverse-Area Boost**: Bounded inverse-sqrt weight `w_obj = clamp(sqrt(thresh / area_frac), 1.0, tiny_obj_loss_boost)` strictly on visible supervised targets (`1.0` on absent/large targets), applied uniformly via `vm_w = vm * w_obj` across Soft-Dice, BCE, Aux-1/8 Dice, and Boundary-Band losses.
- **Measured `HardVOSLoss` Overhead (`cashew` GPU 0, `bf16`, `B=4, T=8, K=3, 384×640`, 5 warmup + 25 timed)**: `10.458 ms` → `13.837 ms` (**`+3.38 ms/step`**, `+0.33%` of full step time).

### 8.2 Multi-Stride Temporal Sampling (`src/data/vos_dataset.py`)
- **Flag**: `--temporal-stride-mix` (`data.temporal_stride_mix`, default `false`).
- **Design**: When `false`, consumes `0` extra RNG draws with bit-identical legacy indices. When `true`, uniformly selects eligible `(stride, valid_anchors)` over `{1, 2, 3, 4}` fitting inside video length `n` (auto-flipping direction on late-entry clips so `indices[0] in non_empty` holds 100% of the time with zero tail-clamping repeats whenever `n >= t`, plus monotonic max-coverage fallback for `n < t`). Covers `8–29` frames per `T=8` clip.

### 8.3 Vectorized `_foreach_` `Cautious-AdamW` + Dual-Width Spectral-μP Muon (`src/optim/muon.py`, `src/train_distill.py`)
- **Flags**: `--muon-scale-mode spectral|mup` (default `spectral`), `--muon-mup-d-ref` (default `768`), `--adamw-cautious` (default `false`, wired into BOTH Muon Aux-AdamW AND standalone `--optimizer adamw` via `CautiousAdamW`).
- **Dual-Width Spectral-μP (`mup`, `d_ref=768`)**: `rms_scale * sqrt(max(out, in)) * min(1, sqrt(out / in)) * min(2, sqrt(d_ref / min(out, in)))` — exact `1.000×` LR transfer on `768×768` core layers, width-invariant across `256..896` pyramid stages, `2.0×`-capped Stage-0 `128×128` lift, and `0.5×` damping on `768×3072` FFN down-projections.
- **Zero-Extra-VRAM Vectorized `_foreach_` `Cautious-AdamW` (`arXiv:2411.16085`)**:
  - Replaces naive per-tensor Python loop (`+29.3 ms/step` across `797` Aux-AdamW tensors!) with pure multi-tensor `_foreach_` kernels (`_foreach_mul` → `_foreach_sign_` → `_foreach_clamp_min_` → `_foreach_norm(ord=1)` → `_foreach_addcmul_`) with **exact `0.000e+00` bit-for-bit parity**, **`0` D2H syncs** (CPU `step` scalar), **`0` extra state buffers** (`{"step", "exp_avg", "exp_avg_sq"}`, bidirectional `AdamW <-> CautiousAdamW` checkpoint interop), and underflow-proof sign masking for `fp16`/`bf16`.
  - **Measured Optimizer Microbenchmark (`work` Blackwell GPU 0, `include_conv1x1=True`, 5 warmup + 30 timed)**:

| Model | `scale_mode` | `adamw_cautious` | `opt_ms / step` | Delta vs Baseline | Extra State Keys |
|---|---|---|---:|---:|---|
| `vid_vit5_s8_corr16_128m` | `spectral` | `False` (`fused`) | `17.537 ms` | — | `[]` |
| `vid_vit5_s8_corr16_128m` | `mup` | `False` (`fused`) | `17.765 ms` | **`+0.228 ms` (`+0.02%`/step)** | `[]` |
| `vid_vit5_s8_corr16_128m` | `mup` | `True` (`_foreach_`) | **`17.884 ms`** | **`+0.347 ms` (`+0.03%`/step, `84×` less than naive loop!)** | `[]` |
| `vid_hgha_corr16_128m` | `spectral` | `False` (`fused`) | `15.361 ms` | — | `[]` |
| `vid_hgha_corr16_128m` | `mup` | `False` (`fused`) | `15.542 ms` | **`+0.181 ms` (`+0.02%`/step)** | `[]` |
| `vid_hgha_corr16_128m` | `mup` | `True` (`_foreach_`) | **`15.877 ms`** | **`+0.516 ms` (`+0.05%`/step)** | `[]` |

### 8.4 Full 2-GPU Blackwell DDP Regional-Compile Verification (`cashew` & `work`)
- **2-GPU `cashew` DDP (`eff_bs=8`, `384×640`, `T=8`, `Muon+conv1x1`, Regional Compile, 4 warmup + 10 timed steps, Wave-13 = `mup + cautious + bnd=0.30(k=5) + tiny_boost=2.0`)**:

| Model | Mode | Mean `ms/step` | Overhead | `clips/s` | Peak VRAM | Steady Recompiles | NaNs | DDP Param / State Diff | `loss_boundary` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `vid_vit5_s8_corr16_128m` | Wave-12 Baseline | `1028.08 ms` | — | `7.78 c/s` | `65.91G` | `0` | `0` | `0.00e+00 / 0.00e+00` | `0.0000` |
| `vid_vit5_s8_corr16_128m` | **Wave-13 Full** | **`1035.47 ms`** | **`+7.39 ms` (`+0.72%`)** | **`7.73 c/s`** | `66.55G` | **`0`** | **`0`** | **`0.00e+00 / 0.00e+00`** | `0.5456` |
| `vid_hgha_corr16_128m` | Wave-12 Baseline | `1004.27 ms` | — | `7.97 c/s` | `65.30G` | `0` | `0` | `0.00e+00 / 0.00e+00` | `0.0000` |
| `vid_hgha_corr16_128m` | **Wave-13 Full** | **`1016.23 ms`** | **`+11.96 ms` (`+1.19%`)** | **`7.87 c/s`** | **`64.98G`** | **`0`** | **`0`** | **`0.00e+00 / 0.00e+00`** | `0.5453` |

- **2-GPU `work` Real-Data + Real-SAM-2.1 E2E Regional-Compile Smoke** (`vid_vit5_s8_corr16_128m`, `train_distill_v2_clips.json`, `384×640`, `bs=4×1`, `stop=0.65`, `--temporal-stride-mix --boundary-loss-weight 0.30 --tiny-obj-loss-boost 2.0 --muon-scale-mode mup --adamw-cautious`, `16` steps): **`0` NaNs**, **`0` steady recompiles** (`38` dynamo frames, exact match to R12), **`69.22G` peak VRAM** (vs R12 `69.08G`), `S1 6.7–6.8 → S2 8.6 c/s` (`7.27 c/s` blended), clean post-`0.65` teacher drop (`loss_feat=0.0000`, `loss_boundary=0.6105`), all Wave-13 fields persisted in `summary.json`/`metrics.jsonl`.

### 8.5 Bonus Zero-Shot `--eval-hmm-bayes` (`stay=0.80, gamma=0.50`) Read-Only 5-Dataset A/B on Round-12 Champions
- Single-pass paired raw vs zero-shot `HMM-Bayes` eval (`0` val tuning, strictly read-only to `/home/catid/distill_vos_env/scratch_w13_eval/`):

| R12 Champion (Host, `emp` Training) | Mode | DAVIS-17 | MOSE-dev | YTVOS-19 | AutoLabel-v1 | AutoLabel-v2 | **3-std Mean** | **5-ds Mean** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`#1 r12_vit5_s8_corr16_super_ws`** (`work`, `swa_90`, **`emp=0.30`**) | Raw | `67.88%` | `49.86%` | `73.89%` | `70.42%` | `70.50%` | `63.87%` | `66.51%` |
| **`#1 r12_vit5_s8_corr16_super_ws`** + `HMM-Bayes` | HMM | `67.55%` (`-0.33`) | `49.52%` (`-0.34`) | `73.67%` (`-0.22`) | `70.39%` (`-0.03`) | `70.51%` (`+0.01`) | `63.58%` (`-0.30`) | `66.33%` (`-0.18`) |
| **`#2 r12_hgha_corr16_srv`** (`cashew`, `swa_85`, **`emp=0.0`**) | Raw | `66.47%` | `50.43%` | `73.40%` | `70.57%` | `69.55%` | `63.43%` | `66.08%` |
| **`#2 r12_hgha_corr16_srv`** + **`HMM-Bayes`** | HMM | **`66.63%` (`+0.16`)** | `50.35%` (`-0.08`) | `73.31%` (`-0.09`) | `70.58%` (`+0.01`) | **`69.82%` (`+0.27`)** | `63.43%` (`-0.00`) | **`66.14%` (`+0.05`)** |

- **Scientific Takeaway**: Zero-shot `HMM-Bayes` (`gamma=0.50`) consistently helps **uncalibrated (`emp=0.0`)** checkpoints (`+0.04` to `+0.13 pp` 5-ds across R10/R11/R12, including `+0.16 pp` DAVIS & `+0.27 pp` AL-v2 on `#2 r12_hgha_corr16_srv`), whereas stacking it on top of an **already-calibrated (`emp=0.30`)** checkpoint (`#1 r12_vit5_s8_corr16_super_ws`) double-suppresses borderline detections (`-0.18 pp` 5-ds / `-0.30 pp` 3-std). Treat `emp=0.30` and `HMM-Bayes (gamma=0.50)` as mutually exclusive alternatives, and keep `eval.hmm_bayes=false` for primary leaderboard continuity.

---

## 9. Wave 14 Stage-2 High-Res Warm-Start, Anti-Drift Augmentations, `channels_last` A/B & Zero-Train-Cost H-Flip TTA — Verified Benchmarks (`cashew` & `work`, Blackwell)

All Wave-14 upgrades are **100% opt-in and backward-compatible** (`init_strict: true`, `freeze_backbone_frac: 0.0`, `channels_last: false`, `scale_jitter_prob: 0.0`, `prompt_part_drop_prob: 0.0`, `eval.tta_hflip: false`), verified by **`64/64` Blackwell GPU pytest PASS** (`14/14` `test_wave14_distill.py` + `13/13` `test_wave13_distill.py` + `13/13` `test_wave12_distill.py` + `24/24` `test_distill_stack.py` in `69.75s` on `work` GPU 0, `0` failed, `0` skipped).

### 9.1 Cross-Architecture Stage-2 Warm-Start & Backbone-Freeze (`src/optim/muon.py`, `src/train_distill.py`)
- **Flags**: `--init-strict true|false` (default `true`), `--freeze-backbone-frac` (default `0.0`, e.g., `0.15–0.35`).
- **Design**:
  - `_load_warmstart_state_dict(..., strict=False)` loads all matching-shape keys (reconciling `backbone.*` / `feature_encoder.backbone.*` alias pairs via `_reconcile_aliased_state_dict` so stale alias keys never overwrite canonical weights), skips missing/shape-mismatched heads cleanly, starts a fresh optimizer & fresh EMA shadow tracker, and records full `init_warmstart` stats in `summary.json`.
  - When `freeze_backbone_frac > 0.0`, `build_muon_param_groups(..., separate_backbone_groups=True)` and standalone AdamW/Cautious-AdamW tag backbone groups `is_backbone=True` (never toggling `requires_grad`, preserving `DDP(static_graph=True)` & zero recompiles). During `progress < freeze_backbone_frac`, `_set_lr_by_progress` sets backbone `lr=0.0` AND the train loop clears `p.grad = None` on `is_backbone` params so `opt.step()` allocates **`0` backbone optimizer state entries** and applies **`0.00e+00` optimizer updates**; upon unfreezing, backbone LR ramps smoothly over `min(0.05, 0.25 * (1 - freeze_frac))`.
- **2-GPU `cashew` DDP Regional-Compile Stage-2 Verification** (`vid_vit5_s8_corr16_128m -> vid_vit5_s8_itercorr_128m`, `448×768`, `T=8`, `bs=2×2`, `eff_bs=8`, `freeze_backbone_frac=0.35`, `Muon+conv1x1+Spectral-μP+Cautious-AdamW`, `/home/catid/distill_vos_env/scratch_w14_eval/ddp_verify_w14.json`):
  - Warm-start load: **`1722` loaded, `18` missing (`IterCorr2Pass` head), `0` unexpected, `0` shape-mismatched, `max_alias_diff=0.00e+00`** (verified even with intentionally corrupted `777.0` alias keys in source ckpt).
  - Freeze/unfreeze integrity: **`0` backbone optimizer state entries** during freeze, **`0.00e+00` optimizer drift** across all backbone parameters (isolated pre-step vs post-step check confirms `pre == post` bit-for-bit; only `nvSubquadratic` `CKConvND.mask.std_param` performs a 1-ULP `4.66e-10` forward-time clamp on step 0), unfrozen `mask_decoder` trains immediately (`refine_gamma_abs=0.000986`), post-unfreeze backbone updates cleanly, **`0` NaNs**, **`0` steady recompiles**, **`max_ddp_param_diff=0.00e+00`**, **`max_ddp_state_diff=0.00e+00`**, **`1649.37 ms/step` (`4.85 c/s`)**, **`48.32G` peak VRAM**.

### 9.2 Causal ROI-Zoom / Scale-Jitter & Tiny-Guarded Prompt-Part Drop (`src/data/vos_dataset.py`) + Real-Data E2E Smoke
- **Flags**: `--scale-jitter-prob` (default `0.0`, `scale_jitter_range=(0.70, 1.65)`), `--prompt-part-drop-prob` (default `0.0`, `prompt_part_drop_cut_range=(0.72, 0.88)`).
- **Design**:
  - **Clip-Consistent Causal ROI-Zoom / Scale-Jitter**: Samples one uniform scale factor per clip from `(0.70, 1.65)`, protects tiny frame-0 targets (`< 256 px` or `< 0.5%` frame area) from zoom-out collapse (`eff_lo = max(1.0, sj_lo)`), clamps zoom-in crops around the frame-0 prompt target bbox, and pads zoom-out borders with void label `255` (ignored by GT loss) + zero prompt masks; consumes `0` extra RNG draws when disabled.
  - **Tiny-Guarded Prompt-Part Drop**: Corrupts strictly the frame-0 prompt mask (dropping a `12–28%` outer directional slice via `cut_frac ∈ (0.72, 0.88)` strictly on targets `>= 512 px` while guaranteeing `>= 64 px` survival) while keeping GT masks 100% untouched; consumes `0` extra RNG draws when disabled.
- **2-GPU `cashew` Real-Data (`train_distill_v2_clips.json`) `src.train_distill` E2E Smoke** (`vid_vit5_s8_corr16_128m -> vid_vit5_s8_itercorr_128m`, `448×768 bs=2×2`, `--init-strict false --freeze-backbone-frac 0.35 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10 --temporal-stride-mix --tiny-zoom-prob 0.20 --boundary-loss-weight 0.25 --tiny-obj-loss-boost 2.0 --adamw-cautious --muon-scale-mode mup --muon-include-conv1x1 1 --eval-tta-hflip`, `12` steps, Regional Compile, `/home/catid/distill_vos_env/scratch_w14_eval/smoke_s2_cashew_summary.json`):
  - **`0` NaNs**, **`0` steady recompiles** (`36` dynamo frames), exact `1722` loaded / `18` missing warm-start, clean unfreeze at `step=5 (progress=0.417 >= 0.35)`, **`4.84 c/s`**, **`48.44G` peak VRAM**, all Wave-14 metadata persisted in `summary.json`, and final `--eval-tta-hflip` DAVIS-17 evaluation passed cleanly (`19.7–20.7 fps`).

### 9.3 `--channels-last 0` vs `1` 2-GPU Blackwell DDP Benchmark (`cashew`)
- Measured on `cashew` 2G DDP (`384×640`, `T=8`, `bs=4×1`, `eff_bs=8`, `Muon+conv1x1+Spectral-μP+Cautious-AdamW`, Regional Compile, 4 warmup + 10 timed steps):

| Model | `channels_last` | Mean `ms/step` | Delta | `clips/s` | Peak VRAM | Steady Recompiles | NaNs | DDP Param Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vid_vit5_s8_corr16_128m` | `False` | **`1031.06 ms`** | — | **`7.76 c/s`** | **`65.86G`** | `0` | `0` | `0.00e+00` |
| `vid_vit5_s8_corr16_128m` | `True` | `1034.55 ms` | `+3.49 ms (+0.34%)` | `7.73 c/s` | `66.35G (+0.49G)` | `0` | `0` | `0.00e+00` |
| `vid_hgha_corr16_128m` | `False` | **`1013.10 ms`** | — | **`7.90 c/s`** | **`64.80G`** | `0` | `0` | `0.00e+00` |
| `vid_hgha_corr16_128m` | `True` | `1014.77 ms` | `+1.67 ms (+0.16%)` | `7.88 c/s` | `64.81G (+0.01G)` | `0` | `0` | `0.00e+00` |

- **Verdict**: Zero cuBLAS faults and exact DDP parity under `--channels-last 1`, but **no speedup** (`+1.7` to `+3.5 ms` slower, `0` to `+0.49G` VRAM) because our 128M HyenaND + ViT-5/GDN backbones are dominated by `Linear`/FFT/SDPA rather than 2D Conv stems. **Keep `channels_last: false` for Round 14.**

### 9.4 Zero-Train-Cost OOM-Proof `--eval-tta-hflip` (`src/optim/eval_utils.py`) — Instant 5-Dataset A/B on `#1 r13_vit5_s8_corr16_clean_ws` (`work` 2G)
- **Streaming OOM-Proof Implementation (`decode_hflip_tta_streaming`)**: Immediately offloads Pass-1 and Pass-2 logits to CPU in native dtype (before launching Pass 2) and combines/upsamples in 8-frame chunks on GPU (`combine_hflip_tta_probs`, or background-anchored log-odds `z_c = log(p_c) - log(p_0)` via `combine_hflip_tta_logits` when paired with `--eval-hmm-bayes`), with bit-exact `np.array_equal` parity verified in `test_wave14_distill.py` across `fp32`/`bf16`, same/upsampled resolutions, and `eval_hmm_bayes=False/True`. Eliminates the `>85.7G` long-MOSE OOM completely, capping MOSE peak VRAM at **`29.03G`** (`2.84G–8.63G` on the other 4 datasets).
- **Read-Only Paired 5-Dataset A/B on All-Time `#1` Champion `r13_vit5_s8_corr16_clean_ws` (`swa_90`, `work` 2G, `/home/catid/distill_vos_env/scratch_w14_eval/tta_eval_r13_clean_ws.json`)**:

| Dataset | Raw J&F | **`--eval-tta-hflip` J&F** | **Delta (pp)** | Raw Flk → TTA Flk | Raw FPS → TTA FPS | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `davis17` | `69.37%` | `69.27%` | `-0.10 pp` | `0.0875 → 0.0908` | `77.7 → 39.0` | `3.73G` |
| `mose_dev` | `49.98%` | **`50.85%`** | **`+0.87 pp`** | `0.1978 → 0.2010` | `67.7 → 34.0` | `29.03G` |
| `ytvos19_dev` | `74.12%` | **`75.17%`** | **`+1.06 pp`** | `0.0990 → 0.0982` | `76.2 → 38.2` | `2.84G` |
| `autolabel` | `70.26%` | **`71.15%`** | **`+0.89 pp`** | `0.1159 → 0.1163` | `39.7 → 19.9` | `6.78G` |
| `autolabel_v2` | `70.67%` | **`71.23%`** | **`+0.56 pp`** | `0.1361 → 0.1371` | `43.5 → 21.8` | `8.63G` |
| **3-std Mean** (`D/M/Y`) | `64.49%` | **`65.10%`** | **`+0.61 pp`** | — | — | — |
| **5-ds Mean** | `66.88%` | **`67.54%`** | **`+0.66 pp`** | — | — | — |

- **Scientific Takeaway**: Zero-train-cost `--eval-tta-hflip` delivers a massive **`+0.66 pp` 5-ds (`66.88% → 67.54%`) / `+0.61 pp` 3-std (`64.49% → 65.10%`)** jump on our already-strongest R13 champion — breaking **`67.5%+` 5-ds** and **`75.1%+` YTVOS-19 (`+1.06 pp`)** with **`+0.87 pp` MOSE** and **`+0.89 pp` AutoLabel-v1** at `34–39 fps` on 2 GPUs and `<= 29.0G` VRAM! Keep `eval.tta_hflip: false` for fast apples-to-apples primary training leaderboard runs, and apply `--eval-tta-hflip` as a zero-train-cost finalist/deployment boost.

---

## 10. Wave 15 Synthetic Mid-Clip Occlusion, Stage-2 `448×768` Teacher-Anchored Distillation, Pass-1 Margin-Uncertainty Aux Loss & R14 `448×768` H-Flip TTA — Verified Benchmarks (`cashew` & `work`, Blackwell)

All Wave-15 upgrades are **100% opt-in and backward-compatible** (`synth_occlusion_prob: 0.0`, `aux_pass1_weight: 0.0`, `aux_pass1_unc_boost: 2.0`), verified by **`79/79` Blackwell GPU pytest PASS** (`15/15` `test_wave15_distill.py` + `14/14` `test_wave14_distill.py` + `13/13` `test_wave13_distill.py` + `13/13` `test_wave12_distill.py` + `24/24` `test_distill_stack.py`, `0` failed, `0` skipped, including CUDA BF16 compiled `SAM-2.1` `448×768` & `HardVOSLoss` verification).

### 10.1 Realistic Synthetic Mid-Clip Occlusion & Re-Entry (`src/data/vos_dataset.py`)
- **Flag**: `--synth-occlusion-prob` (default `0.0`, e.g., `0.25`; `synth_occlusion_len_range=(1, 3)`, `synth_occlusion_full_prob=0.65`).
- **Design**:
  - Consumes `0` extra RNG draws when `synth_occlusion_prob == 0.0` (exact bit-for-bit legacy clip parity) and enforces a `T >= 6` clip-length guard.
  - Strictly protects `t=0..1` prompts/tracking, DAVIS void-255 pixels, and late-frame target re-appearance (`>= 8 px` visible on at least one frame `t > t_e`).
  - Pastes real RGB distractor patches (cross-video via file or zero-extraction `ustar_tar` `os.pread`, or same-clip minimum-target-overlap fallback — never flat black boxes) with smooth `±3 px` temporal motion drift over `1–3` consecutive mid-clip frames (`t ∈ [2, T-2]`) in **full occlusion** (`65%` when `max_frac <= 0.60`, inscribing the target bbox and cleanly zeroing non-void target GT so `EmptyCal` and `MFBankCorr16` `t_prev_vis` train on genuine disappear/reappear transitions) or **partial occlusion** (`35%`, directional `55–85%` strip).
  - Real-manifest audit (`24` clips from `train_distill_v2_clips.json`): `0` errors / `0` void or prompt leaks; `+7.43 ms/clip` CPU DataLoader cost at `p=0.25` (`0.00 c/s` GPU throughput impact in multi-worker training).

### 10.2 Stage-2 High-Res (`448×768`) Teacher-Anchored Distillation & Pass-1 Margin-Uncertainty Aux Loss (`src/losses/distill_loss.py`, `src/train_distill.py`)
- **Flags**: `--img-size H W`, `--teacher-hw H W`, `--aux-pass1-weight` (default `0.0`, e.g., `0.25`), `--aux-pass1-unc-boost` (default `2.0`).
- **Design**:
  - **Compiled `SAM-2.1` `features_only` at `448×768`** (`cashew`, `bs=2, T=8`, `/home/catid/distill_vos_env/scratch_w15_eval/ddp_verify_w15.json`): outputs exact `(P4=[2,8,256,112,192], P8=[2,8,256,56,96], F16=[2,8,256,28,48])` with `all_finite=True`, **`55.48 ms` microbatch (`27.74 ms/clip`)**, and **`1.77G` peak VRAM**.
  - **Pass-1 Coarse-Mask & Margin-Uncertainty Aux Loss (`HardVOSLoss`)**: Auto-discovers Wave-15 `outputs["coarse_logits"]` / `pass1_logits` (`[B, T, K, H4, W4]` or `[B, T, K+1, H4, W4]` — directly compatible with `UncIterCorr2PassMaskDecoder` `return_aux=True`) or falls back cleanly to `aux_logits_8` on Wave-13/14 models. Uses tiny-object-safe GT downsampling (`area >= 0.25` with `max_pool2d` rescue for `<8 px` targets), detached multi-object margin uncertainty `u_1 = 1 - |p_top1 - p_top2|` BCE boosting (`aux_pass1_unc_boost`), optional `gt_vis`-protected boundary FocalBCE (`alpha=0.75` on rare errors, `0.0` on absent frames) for `unc_logits`, and `DDP(static_graph=True)`-safe zero-touch when `aux_pass1_weight == 0.0`.
- **2-GPU `cashew` DDP Regional-Compile Stage-2 `448×768` Verification (`bs=2×2`, `eff_bs=8`, `teacher_hw=448×768`, `/home/catid/distill_vos_env/scratch_w15_eval/ddp_verify_w15.json`)**:

| Model | Mode (`aux_pass1`) | Mean `ms/step` | Overhead | `clips/s` | Peak VRAM | Steady Recompiles | NaNs | DDP Param / State Diff | `loss_aux_pass1` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `vid_vit5_s8_sprint_mfcorr16_128m` | `0.00` (Baseline) | `1716.80 ms` | — | `4.66 c/s` | `49.53G` | `0` | `0` | `0.00e+00 / 0.00e+00` | `0.0000` |
| `vid_vit5_s8_sprint_mfcorr16_128m` | **`0.25` (`unc=2.0`)** | **`1717.34 ms`** | **`+0.54 ms` (`+0.03%`)** | **`4.66 c/s`** | **`49.55G`** | **`0`** | **`0`** | **`0.00e+00 / 0.00e+00`** | `0.4157` |
| `vid_vit5_s8_mfcorr16_128m` | **`0.25` (`unc=2.0`)** | **`1895.71 ms`** | — | **`4.22 c/s`** | **`52.09G`** | **`0`** | **`0`** | **`0.00e+00 / 0.00e+00`** | `0.3905` |

- **2-GPU `cashew` Real-Data (`train_distill_v2_clips.json`) `src.train_distill` E2E Smoke** (`vid_vit5_s8_sprint_mfcorr16_128m`, `448×768 bs=2×2`, real `SAM-2.1` `448×768`, `--synth-occlusion-prob 0.25 --aux-pass1-weight 0.25 --aux-pass1-unc-boost 2.0 --teacher-stop-frac 0.50 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10 --tiny-zoom-prob 0.20 --empty-max-logit-weight 0.30 --adamw-cautious --muon-include-conv1x1 1`, `12` steps, Regional Compile, `/home/catid/distill_vos_env/scratch_w15_eval/smoke_w15_cashew_summary.json`):
  - **`0` NaNs**, **`0` steady recompiles** (`38` dynamo frames), **`4.91 c/s` blended** (`S1 4.6–4.7 → S2 5.1 c/s`, `0.00 c/s` DataLoader bottleneck), **`49.78G` peak VRAM**, clean step-6 teacher drop (`stage=2`, `swa_85` `6` updates), and all Wave-15 fields (`synth_occlusion_prob`, `aux_pass1_weight`, `aux_pass1_unc_boost`, `teacher_hw`, `crop_hw`) persisted cleanly in `summary.json`.

### 10.3 Bonus Zero-Train-Cost `--eval-tta-hflip` 5-Dataset A/B on R14 Stage-2 `448×768` Winner (`work` 2G)
- **Read-Only Paired 5-Dataset A/B on `r14_stage2_448_polish_ws` (`vid_vit5_s8_mfcorr16_128m`, `swa_85`, `work` 2G, `/home/catid/distill_vos_env/scratch_w15_eval/tta_eval_r14_stage2_448_polish_ws.json`)**:

| Dataset | Raw J&F | **`--eval-tta-hflip` J&F** | **Delta (pp)** | Raw Flk → TTA Flk | Raw FPS → TTA FPS | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `davis17` | `69.53%` | **`69.92%`** | **`+0.39 pp`** | `0.0956 → 0.0974` | `72.2 → 36.3` | `3.79G` |
| `mose_dev` | `51.30%` | **`52.11%`** | **`+0.80 pp`** | `0.1972 → 0.1976` | `62.5 → 31.4` | `29.04G` |
| `ytvos19_dev` | `75.83%` | **`76.88%`** | **`+1.05 pp`** | `0.0913 → 0.0888` | `70.8 → 35.5` | `2.89G` |
| `autolabel` | `71.76%` | **`72.62%`** | **`+0.86 pp`** | `0.1100 → 0.1087` | `35.8 → 17.9` | `6.94G` |
| `autolabel_v2` | `71.57%` | **`72.19%`** | **`+0.62 pp`** | `0.1303 → 0.1297` | `39.1 → 19.6` | `8.64G` |
| **3-std Mean** (`D/M/Y`) | `65.55%` | **`66.30%`** | **`+0.75 pp`** | — | — | — |
| **5-ds Mean** | `68.00%` | **`68.74%`** | **`+0.74 pp`** | — | — | — |

- **Scientific Takeaway**: Zero-train-cost `--eval-tta-hflip` scales even stronger on high-resolution Stage-2 `448×768` models — improving **ALL 5/5 datasets** (`+0.39` DAVIS, `+0.80` MOSE, `+1.05` YTVOS, `+0.86` AL-v1, `+0.62` AL-v2) for **`+0.74 pp` 5-ds (`68.00% → 68.74%`) / `+0.75 pp` 3-std (`65.55% → 66.30%`)** while also lowering flicker on YTVOS (`-0.0026`), AL-v1 (`-0.0013`), and AL-v2 (`-0.0006`) at `31.4–36.3 fps` on 2 GPUs and `<= 29.04G` peak VRAM.

---

## 11. Wave 16 Training-Split Source-Weighted Sampling, Native `512×896` & `T=12`/`T=16` Scaling (`ref_hw`/`window_t` Warm-Start Fix) & Zero-Train-Cost Model Soup — Verified Benchmarks (`cashew` & `work`, Blackwell)

All Wave-16 upgrades are **100% opt-in and backward-compatible** (`data.source_weights: ""`, `model.window_t: 8`, `model.ref_hw: null`), verified by **`94/94` Blackwell GPU pytest PASS** (`15/15` `test_wave16_distill.py` + `15/15` `test_wave15_distill.py` + `14/14` `test_wave14_distill.py` + `13/13` `test_wave13_distill.py` + `13/13` `test_wave12_distill.py` + `24/24` `test_distill_stack.py`, `0` failed, `0` skipped, `83.83s` on `work` GPU 0).

### 11.1 Deterministic DDP-Sharded Training-Split Source-Weighted Sampling (`src/data/vos_dataset.py`, `src/train_distill.py`)
- **Flag**: `--source-weights ""` (default `""`, e.g., `"mose:2.5"` or `"mose:2.5,davis:1.5,autolabel:1.5"`).
- **Design**:
  - `parse_source_weights` + `resolve_source_weight_multiplier` resolve exact dataset names (`autolabel_4k`) and family prefixes (`davis→davis17`, `ytvos→ytvos19`, `autolabel→autolabel_*`), rejecting typos/invalid weights cleanly while leaving `VOSValVideoDataset` 100% untouched (zero validation leakage).
  - `DistributedWeightedSampler` builds an FP64 inverse-CDF strictly over nonzero slots (mathematically `0.0` probability on zero-weight sources), seeded via a private `torch.Generator(seed + epoch)` (zero global RNG mutation) with strided DDP sharding `global[rank::world_size]`. When `--source-weights ""`, `_build_loader` takes the exact Wave-15 `DistributedSampler` path (`0` extra RNG draws).
- **2-GPU `cashew` DDP Verification on Real `train_distill_v2_clips.json`** (`38,378` pool slots, `19,189`/rank, `/home/catid/distill_vos_env/scratch_w16_eval/ddp_verify_w16.json`):
  - `--source-weights "mose:2.5"`: `ranks_distinct_sequences=True`, analytical MOSE share **`0.291702` (`29.17%`)** vs empirical 2-rank share **`0.291078` (`29.11%`, `abs_err=0.000624`)**; resolved mix: `autolabel_v2=50.12%`, `mose=29.17%`, `ytvos19=14.06%`, `autolabel_4k=2.42%`, `davis17=1.55%`, `autolabel_unified=1.51%`, `autolabel_video=1.16%`.

### 11.2 Native `512×896` Ultra-High-Res, `T=12`/`T=16` Long-Clip (`bs=1×4`) & Critical Warm-Start `ref_hw`/`window_t=8` Fix
- **Flags**: `--num-frames T` (sets `clip_len` & `stage1_clip_len`), `--ref-hw H W` (optional explicit override; auto-preserved from `--init-from` checkpoint or sibling `resolved_config.json`/`summary.json`).
- **Warm-Start `ref_hw` & `window_t=8` Bug Fix (`train_distill.py`)**:
  - Previously, warm-starting a `384×640, T=8` checkpoint into `448×768`/`512×896` or `T=12`/`T=16` shifted non-persistent HyenaND SIREN `omega_0` (`ref_hw`) and `window_t` (`8 → 12/16`), causing **`1.09 / 1.67` logit Step-0 drift** on real trained `r14_champ_vit5_s8_mfcorr16_4g/best.ckpt` (`0.0708–0.1000` BF16 / `0.0066–0.0096` FP32 even at init `ls=0.25` across `vid_vit5_s8_sprint_discmf_128m` & `vid_hgha_discmf_128m` on `cashew` GPU).
  - Auto-preserving `ref_hw` on `--init-from` and defaulting `model.window_t=8` (plus persisting `ref_hw`/`window_t` into `best.ckpt`) eliminates Step-0 warm-start drift to **exact `0.0` FP32 and `0.0` BF16 across all 6/6 GPU checks** (`448×768 T=8`, `512×896 T=8`, `512×896 T=12`).
- **Compiled `SAM-2.1` `features_only` Microbenchmark @ `512×896` (`cashew`, `ddp_verify_w16.json`)**:
  - Exact `(P4=128×224, P8=64×112, F16=32×56)` shapes, `all_finite=True`: **`bs=1×T=8` → `36.00 ms/clip` (`7.58G`)**, **`bs=1×T=12` → `55.86 ms/clip` (`8.02G`)**.
- **2-GPU `cashew` DDP Regional-Compile Benchmarks (`eff_bs=8`, `Muon+conv1x1+mup+cautious`, `SAM-2.1` Teacher-Anchored, `ref_hw=384×640`, `window_t=8`, `aux_pass1=0.25`, `/home/catid/distill_vos_env/scratch_w16_eval/ddp_verify_w16.json`)**:

| Model | Resolution & Clip | `bs × ga` | Mean `ms/step` | `clips/s` | Peak VRAM | Steady Recompiles | NaNs | DDP Param / State Diff | `loss_aux_pass1` |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `vid_vit5_s8_sprint_discmf_128m` | `512×896, T=8` | `1×4` | `2798.10 ms` | `2.86 c/s` | `42.43G` | `0` | `0` | `0.00e+00 / 0.00e+00` | `0.8439` |
| `vid_hgha_discmf_128m` | `512×896, T=8` | `1×4` | `3043.93 ms` | `2.63 c/s` | `45.09G` | `0` | `0` | `0.00e+00 / 0.00e+00` | `0.4570` |
| `vid_vit5_s8_sprint_discmf_128m` | `384×640, T=12` | `2×2` | `1908.74 ms` | `4.19 c/s` | `58.63G` | `0` | `0` | `0.00e+00 / 0.00e+00` | `0.8486` |
| `vid_vit5_s8_sprint_discmf_128m` | `448×768, T=12` | `1×4` | `3282.08 ms` | `2.44 c/s` | `46.18G` | `0` | `0` | `0.00e+00 / 0.00e+00` | `0.7701` |

- **2-GPU `cashew` Real-Data (`train_distill_v2_clips.json`) `src.train_distill` E2E Smoke** (`vid_vit5_s8_sprint_discmf_128m`, `--img-size 512 896 --teacher-hw 512 896 --ref-hw 384 640 --num-frames 8 --batch-size 1 --grad-accum 4 --source-weights "mose:2.5" --teacher-stop-frac 0.50 --synth-occlusion-prob 0.25 --aux-pass1-weight 0.25 --aux-pass1-unc-boost 2.0`, `8` steps, Regional Compile, `/home/catid/distill_vos_env/scratch_w16_eval/smoke_w16_cashew_summary.json`):
  - **`0` NaNs**, **`0` steady recompiles** (`46` dynamo frames), **`2.93 c/s` blended** (`S1 2.8 → S2 3.0 c/s`), **`38.32G` peak VRAM**, clean step-4 teacher drop (`stage=2`), and all Wave-16 fields (`crop_hw=[512, 896]`, `clip_len=8`, `ref_hw=[384, 640]`, `window_t=8`, `batch_size=1`, `grad_accum=4`, `source_weights={"mose": 2.5}`, `source_sampling_shares["mose"]=0.291702`) persisted in `summary.json`.

### 11.3 Zero-Train-Cost, Zero-Inference-Cost Aliased-Safe Weight-Space Model Soup (`src/optim/model_soup.py`) — 5-Dataset Validation on R14 + R15 `448×768` Champions (`work` 2G)
- **Design**: Standalone library + CLI (`python -m src.optim.model_soup`) supporting uniform, weighted, and Wortsman-2022 greedy soups with FP64 accumulation, exact dtype (`fp32/bf16/fp16`) & non-float buffer preservation, pre- & post-alias reconciliation (`0.0e+00` diff across `746` alias pairs, defending corrupted aliases & `_orig_mod.`/`module.` prefixes), arch/key/shape/NaN validation, and atomic PID-tagged serialization.
- **Read-Only 50/50 Uniform Model Soup of `r14_stage2_448_polish_ws` (Pure-GT, `swa_85`, `67.98%`) + `r15_stage2_448_teacher_ws` (Teacher-Anchored `SAM-2.1`, `raw`, `68.19%`)** (`vid_vit5_s8_mfcorr16_128m`, `ref_hw=(448, 768)`, standard non-TTA eval on `work` 2G, `746` aliases `0.0e+00` diff, `/home/catid/distill_vos_env/scratch_w16_eval/soup_eval_r14_r15_448_ws.json`):

| Dataset | Parent A (`r14` Pure-GT) | Parent B (`r15` Teacher-Anc) | **50/50 Uniform Soup** | **Delta vs Best Parent** | Soup Flk | Soup FPS | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `davis17` | `69.41%` | `69.37%` | **`69.74%`** | **`+0.33 pp`** | **`0.0857`** | `72.2` | `3.80G` |
| `mose_dev` | `51.24%` | `51.84%` | **`52.66%`** | **`+0.82 pp`** | `0.1852` | `62.6` | `29.05G` |
| `ytvos19_dev` | `75.82%` | `75.66%` | **`76.44%`** | **`+0.62 pp`** | `0.0850` | `70.3` | `2.91G` |
| `autolabel` | `71.85%` | `72.40%` | **`72.82%`** | **`+0.42 pp`** | `0.1015` | `35.5` | `6.95G` |
| `autolabel_v2` | `71.58%` | `71.68%` | **`72.17%`** | **`+0.49 pp`** | `0.1267` | `39.1` | `8.65G` |
| **3-std Mean** (`D/M/Y`) | `65.49%` | `65.62%` | **`66.28%`** | **`+0.66 pp`** | — | — | — |
| **5-ds Mean** | `67.98%` | `68.19%` | **`68.77%`** | **`+0.58 pp`** | — | — | — |

- **Scientific Takeaway**: Combining Pure-GT Stage-2 (`67.98%`, `0.0988` flk) and Teacher-Anchored `SAM-2.1` Stage-2 (`68.19%`, `0.0889` flk) via an 8-second CPU **50/50 Uniform Model Soup** improves **ALL 5/5 datasets simultaneously** (`+0.33` D, **`+0.82` MOSE**, `+0.62` YTVOS, `+0.42` AL-v1, `+0.49` AL-v2) for **`+0.58 pp` 5-ds (`68.19% → 68.77%`) / `+0.66 pp` 3-std (`65.62% → 66.28%`)** AND cuts DAVIS flicker to **`0.0857`** (`-0.0032` below best parent) — at **zero extra training cost and zero extra inference cost (`72.2 fps` single-pass)**, even outperforming 2-pass H-Flip TTA (`68.74%` @ `36.3 fps`) at **2× the speed**!

---

## 12. Wave 17 `MemQualityHead` Supervision (`loss_iou`, `loss_occ`, `loss_dist`), Learned `pred_occ` `HMM-Bayes`, Streaming Multi-Scale TTA, `last.ckpt` Metadata Fix & 3-Way Model Soup — Verified Benchmarks (`cashew` & `work`, Blackwell)

All Wave-17 upgrades are **100% opt-in and backward-compatible** (`loss.iou_head_weight: 0.0`, `loss.occ_head_weight: 0.0`, `loss.distractor_margin_weight: 0.0`, `eval.hmm_use_learned_occ: true`, `eval.tta_scales: "1.0"`), verified by **`107/107` Blackwell GPU pytest PASS** (`13/13` `test_wave17_distill.py` + `15/15` `test_wave16_distill.py` + `15/15` `test_wave15_distill.py` + `14/14` `test_wave14_distill.py` + `13/13` `test_wave13_distill.py` + `13/13` `test_wave12_distill.py` + `24/24` `test_distill_stack.py`, `0` failed, `0` skipped, `90.23s` on `work` GPU 0).

### 12.1 Wave-17 Losses (`src/losses/distill_loss.py`, `src/train_distill.py`, `configs/base_distill.yaml`)
- **`--iou-head-weight` (`0.0`, `--iou-head-beta 0.1`)**: `SmoothL1` supervising `out["pred_iou"]` (`[B, T, K] ∈ [0, 1]`) against exact detached mutually-exclusive frame IoU strictly over non-prompt, valid, seen, `gt_vis == 1` object slots with DAVIS void-255 excluded.
- **`--occ-head-weight` (`0.0`, `--occ-head-focal-gamma 2.0`)**: Unbiased symmetric Focal-BCE `((1 - pt) ** gamma) * BCE` supervising raw visibility logits `out["pred_occ"]` (`[B, T, K]`) against exact `gt_vis ∈ {0, 1}` over non-prompt, valid, seen, non-all-void frames (preserving exact `z=0 ⇔ P(vis)=0.5` calibration for both `MemQualityHead` gating and `HMM-Bayes`).
- **`--distractor-margin-weight` (`0.0`, `--distractor-margin 0.25`, `--distractor-topk 32`)**: Vectorized `bmm` hard-distractor cosine margin loss on unit-L2 `out["disc_s16_feats"]` (clean fallback to `feat_16`) penalizing per-pixel violations `F.relu(top_neg - pos_sim + margin)` over the `q` hardest non-void BG / other-instance `s16` tokens (preventing non-violating negatives from canceling out compact MOSE lookalike distractors), with smooth `sqrt(||x||^2 + 1e-8)` normalization and `_downsample_gt_tiny_safe` tiny-object rescue.
- **`DDP(static_graph=True)` & Checkpoint Fixes**: All optional Wave-15/17 head tensors (`pred_iou`, `pred_occ`, `disc_s16_feats`) are zero-touched whenever their loss weights are `0.0`, `n_sup == 0`, or `HardVOSLoss` is skipped. `_save_last_checkpoint` now persists top-level `"ref_hw"` and `"window_t"` into `last.ckpt` (closing `@auditor` `#454` nit, verified standalone recovery without sibling JSON + `will_resume` fallback).

### 12.2 2-GPU `cashew` DDP Regional-Compile Joint Verification (Both Wave-17 128M Models, `384×640, T=8, bs=2`, Muon)
Isolated fresh-process 2-GPU Blackwell DDP Regional-Compile benchmarks (`compile_mode=default`, `compile_scope=regional`, `static_graph=True`, `/home/catid/distill_vos_env/wave17_staging/distill/bench/{cashew_w17_ddp_verify,hgha_off,hgha_on}.json`) comparing Wave-15/17 losses **OFF** (`0.0`) vs **ON** (`aux_pass1=0.25, iou=0.50, occ=0.25, dist=0.20`):

| Model (`~128M`) | Mode | Mean `ms/step` | Overhead | Peak VRAM | Steady Recompiles | NaNs | DDP Max Param Diff | `loss_iou` / `loss_occ` / `loss_dist` | GPU Eval Hook & `"1.0,1.15"` Pixel Diffs |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `vid_vit5_s8_sprint_memiou_128m` | OFF (`0.0`) | `645.88 ms` | — | `29.37G` | `0` | `0` | `0.00e+00` | `0.0 / 0.0 / 0.0` | — |
| `vid_vit5_s8_sprint_memiou_128m` | **ON (`0.25/0.50/0.25/0.20`)** | **`648.95 ms`** | **`+0.48%`** | `30.61G` | **`0`** | **`0`** | **`0.00e+00`** | `0.2298 / 0.0706 / 0.2567` | `occ=[6,2]`, **`0` raw / `0` HMM+occ diffs** |
| `vid_hgha_memiou_128m` | OFF (`0.0`) | `674.55 ms` | — | `30.92G` | `0` | `0` | `0.00e+00` | `0.0 / 0.0 / 0.0` | — |
| `vid_hgha_memiou_128m` | **ON (`0.25/0.50/0.25/0.20`)** | **`677.01 ms`** | **`+0.36%`** | `30.68G` | **`0`** | **`0`** | **`0.00e+00`** | `0.2267 / 0.0734 / 0.2867` | `occ=[6,2]`, **`0` raw / `0` HMM+occ diffs** |

- **2-GPU `cashew` Real-Data (`train_distill_v2_clips.json`) `src.train_distill` E2E Smoke** (`vid_vit5_s8_sprint_memiou_128m`, `384×640`, `--aux-pass1-weight 0.25 --iou-head-weight 0.50 --occ-head-weight 0.25 --distractor-margin-weight 0.20 --eval-hmm-bayes --hmm-use-learned-occ true --eval-tta-scales "1.0,1.15"`, Regional Compile, `4` steps): **`0` NaNs**, **`0` steady recompiles** (`36` dynamo frames), **`35.98G` peak VRAM**, `last.ckpt` persisted `ref_hw=[384, 640]` & `window_t=8`, and 5-variant Multi-EMA multi-scale + learned-`pred_occ` `HMM-Bayes` eval completed cleanly.

### 12.3 3-Way Uniform Model Soup (`r14 + r15 + r16`, `0%` Train/Infer Cost) & Streaming Multi-Scale TTA Ablation (`work` 2G)
- **Read-Only 3-Way Uniform Model Soup** of `r14_stage2_448_polish_ws` (`67.98%`) + `r15_stage2_448_teacher_ws` (`68.19%`) + `r16_stage2_448_refhw_mose_ws` (`68.44%`, `#1` 2G) (`vid_vit5_s8_mfcorr16_128m`, `746` aliases `0.0e+00` diff, `ref_hw=(448, 768)`, `/home/catid/distill_vos_env/wave17_staging/distill/bench/soup3_ref448_*.json`):

| Dataset | `r14` (`67.98%`) | `r15` (`68.19%`) | `r16` (`68.44%`, `#1` 2G) | 2-Way Soup (`r14+r15`) | **3-Way Uniform Soup (`r14+r15+r16`)** | **Delta vs `#1` 2G (`r16`)** | **Delta vs 2-Way Soup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `davis17` | `69.41%` | `69.37%` | `70.35%` | `69.74%` | **`71.07%`** (`flk=0.0860`) | **`+0.72 pp`** | **`+1.33 pp`** |
| `mose_dev` | `51.24%` | `51.84%` | `52.55%` | `52.66%` | **`53.12%`** (`flk=0.1847`) | **`+0.57 pp`** | **`+0.46 pp`** |
| `ytvos19_dev` | `75.82%` | `75.66%` | `75.88%` | `76.44%` | **`76.64%`** (`flk=0.0868`) | **`+0.76 pp`** | **`+0.20 pp`** |
| `autolabel` | `71.85%` | `72.40%` | `71.86%` | `72.82%` | **`72.98%`** (`flk=0.1016`) | **`+1.12 pp`** | **`+0.16 pp`** |
| `autolabel_v2` | `71.58%` | `71.68%` | `71.57%` | `72.17%` | **`72.41%`** (`flk=0.1256`) | **`+0.84 pp`** | **`+0.24 pp`** |
| **3-std Mean** (`D/M/Y`) | `65.49%` | `65.62%` | `66.26%` | `66.28%` | **`66.94%`** | **`+0.68 pp`** | **`+0.66 pp`** |
| **5-ds Mean** | `67.98%` | `68.19%` | `68.44%` | `68.77%` | **`69.24%`** | **`+0.80 pp`** | **`+0.47 pp`** |

  *(Check at `ref_hw=(384, 640)`: `71.04%` D `flk=0.0858` / `53.21%` M `flk=0.1846` — ViT-5 `mfcorr16` has no SIREN kernel so all 3 checkpoints soup seamlessly.)*

- **Streaming Multi-Scale vs H-Flip TTA Ablation on 3-Way Soup (`work` 2G, `davis17` / `mose_dev`)**:
  - Single-scale raw (`"1.0"`): **`71.07%` D (`flk=0.0860`) / `53.12%` M**
  - **`--eval-tta-hflip` (`"1.0"` + H-Flip)**: **`71.34%` D (`+0.27 pp`, `flk=0.0835`, `+0.99 pp` over `#1` 2G `r16`!)** — stacks cleanly on top of 3-way Model Soup!
  - `--eval-tta-scales "1.0,1.15"`: `70.65%` D (`-0.42 pp`, `flk=0.0911`) / `52.31%` M (`-0.81 pp`) (`"1.0,1.15"` + H-Flip: `70.07%` D)
  - `--eval-tta-scales "0.85,1.0"`: `70.56%` D (`-0.51 pp`, `flk=0.0963`)
  - **Scientific Takeaway**: Resizing native `480×854` validation frames away from `1.0` (`560×992` OOD above `448×768` training crop, or `416×736` downscale + nearest prompt jitter) hurts both J&F and flicker; keep `--eval-tta-scales "1.0"` as default and stack **Model Soup (`+0.80 pp` at `0%` infer cost) + `--eval-tta-hflip` (`+0.27–0.93 pp` at exact native resolution)**!

---

## 13. Wave 18: SAM-2.1 Multi-Mask WTA Oracle Loss, Cross-Family Frozen-Champion Logit Self-KD, `train_fifo_size`, `hexa_swa`, & 4-Way Model Soup

Wave 18 extends the distillation, supervision, memory-training, and post-training EMA stack with 4 strictly opt-in, 100% backward-compatible breakthroughs (`configs/base_distill.yaml`, `src/losses/distill_loss.py`, `src/optim/ema.py`, `src/optim/__init__.py`, `src/train_distill.py`, `src/optim/test_wave18_distill.py`):

### 13.1 Implemented Features (All Opt-In, Default OFF — 100% R1–R17 Backward-Compatible)
1. **SAM-2.1 Multi-Mask Winner-Takes-All (WTA) Oracle Loss + 3-Head IoU Calibration (`src/losses/distill_loss.py`)**:
   - Flags: `--multimask-oracle-weight` (`loss.multimask_oracle_weight`, default `0.0`), `--multimask-iou-weight` (`loss.multimask_iou_weight`, default `0.5`), `--multimask-iou-beta` (`loss.multimask_iou_beta`, default `0.1`).
   - Consumes `@research-arch`'s `out["multimask_logits"]` (`[B, T, K, 3, H4, W4]`) and `out["multimask_iou"]` (`[B, T, K, 3]` probability in `[0, 1]`), strictly masked to valid non-prompted foreground-object frames (`valid_objects` & non-`255` void pixels).
   - Computes per-`(b, t, k, m)` BCE+Dice seg loss (`M=3`), applies **Winner-Takes-All (WTA) `min_m`** so only the best matching hypothesis (`m*`) receives mask gradient (eliminating fine-part vs whole-object vs context blur on ambiguous prompts), and calibrates ALL `3` `multimask_iou` heads via Smooth-L1 against detached exact per-hypothesis binary IoU (guiding inference-time `argmax` selection). Zero-safe when `multimask_logits` is absent or `weight == 0.0`.
2. **Born-Again / Cross-Family Frozen-Champion Logit Self-KD (`src/train_distill.py` + `src/losses/distill_loss.py`)**:
   - Flags: `--self-kd-ckpt` (`self_kd.ckpt`), `--self-kd-arch` (`self_kd.arch`, optional — auto-read from checkpoint), `--self-kd-logit-weight` (`self_kd.logit_weight`, default `0.0`), `--self-kd-temp` (`self_kd.temperature`, default `2.0`).
   - Loads any frozen ~128M champion checkpoint (same-family Born-Again OR cross-family, e.g., `vid_hgha_memiou_128m` → `vid_vit5_s8_sprint_multimask_128m`) via `build_self_kd_teacher_module`, auto-preserving the teacher checkpoint's persisted `ref_hw` & `window_t` (preventing SIREN `omega_0` drift), strictly reconciling aliased state_dict keys, freezing weights in `eval()` mode with `enable_static_filter_cache()`, and executing eagerly under `torch.no_grad()` + `torch.compiler.set_stance("force_eager")` (zero Dynamo graph impact, zero GT leakage, zero checkpoint leakage!).
   - Runs alongside offline `SAM-2.1` in Stage 1 via boundary-weighted binary+multiclass `MaskLogitKDLoss` (`loss_self_kd`) and drops cleanly together with `SAM-2.1` at `teacher_stop_frac` (releasing filter cache + VRAM cleanly, `+0.00%` Stage-2 overhead).
3. **Training-Only Short Spatial FIFO Wiring (`train_fifo_size`)**:
   - Flag: `--train-fifo-size` (`model.train_fifo_size`, default `0` = legacy `max_recent_frames`).
   - Forwarded to `build_distill_vos_model(..., train_fifo_size=...)` and `model.set_train_fifo_size(n)` so `train()` caps spatial FIFO memory slots (forcing `ObjPtrBank` long-range object pointers to activate under occlusion/re-entry) while `eval()` / `predict_video()` preserves full `5`-slot spatial FIFO memory.
4. **Hexa-Power+SWA Parallel EMA Suite (`--ema-mode hexa_swa` in `src/optim/ema.py` + `src/train_distill.py`)**:
   - `hexa_swa_ema_configs()` tracks `7` parallel FP32 shadows (`power_s010`, `power_s015`, `power_s02`, `power_s03`, `swa_75`, `swa_85`, `swa_90`) covering ultra-short EDM2 Power-EMA horizons (`sigma_rel=0.010` for fast Stage-2 polish!) plus dense Stage-2 SWA tails (`0.75/0.85/0.90`).

### 13.2 Isolated Wave-18 Blackwell GPU Verification (`work` + `cashew`, Joint `wave18_arch` + `wave18_distill`)
- **Full Wave 1–18 Blackwell GPU Pytest (`work` GPU 0, `src/optim/test_distill_stack.py` + `test_wave12..18_distill.py`)**: **`116 passed, 0 skipped, 0 failed` (`107.91s`)** (includes all `8` new Wave-18 unit/integration tests in `src/optim/test_wave18_distill.py`: WTA oracle gradient isolation + 3-head IoU calibration + void/invalid-obj/all-prompt guards, `MaskLogitKDLoss` self-KD S1→S2 clean drop + non-zero grads, cross-family `build_self_kd_teacher_module` `ref_hw` preservation + zero-GT-leakage, `train_fifo_size` forwarding, `hexa_swa` 7-shadow monotonicity, and Wave 1–17 backward compatibility).
- **2-GPU `cashew` DDP Regional-Compile Benchmarks (`384×640, T=8, K=2, bs=2×1`, Muon+conv1x1, isolated fresh subprocesses, `/home/catid/distill_vos_env/wave18_staging/distill/bench/{mm_off,mm_on,deep_tfifo2_hexa}.json`)**:

| Model (`~128M`) | Config | `ms/step` | Overhead | Peak VRAM | Steady Recompiles | NaNs | DDP Max Param Diff | Key Active Losses / Shadows |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `vid_vit5_s8_sprint_multimask_128m` | OFF (`mm=0, W17=0`) | `703.41 ms` | — | `29.73G` | `0` | `0` | `0.00e+00` | — |
| `vid_vit5_s8_sprint_multimask_128m` | **ON (`mm=0.50` + all 4 W17)** | **`708.86 ms`** | **`+0.77%`** | `29.50G` | **`0`** | **`0`** | **`0.00e+00`** | `mm=0.3239, mm_iou=0.2250, iou=0.2286, occ=0.0745, dist=0.2565` |
| `vid_vit5_s8_sprint_deep_memiou_128m` | **`train_fifo_size=2` + `hexa_swa` + W17** | **`673.77 ms`** | — | `34.06G` | **`0`** | **`0`** | **`0.00e+00`** | `7` shadows (`power_s010..swa_90`); `iou=0.2269, occ=0.0760, dist=0.2563` |

- **2-GPU `cashew` Real End-to-End `src.train_distill` Cross-Family Self-KD Benchmark (`vid_vit5_s8_sprint_multimask_128m`, `bs=4×1` `eff_bs=8`, `384×640`, real `train_distill_v2_clips.json`, real offline `SAM-2.1 features_only`, `stop=0.50`, `hexa_swa`, `mm=0.50` + all W17 losses; `selfkd_e2e_report.json`)**:
  - **Baseline (NO Self-KD)**: S1 median `1200.0 ms/step` (`6.67 c/s`), S2 median `1080.0 ms/step` (`7.41 c/s`), **`73.44G` VRAM**, `0` NaN, `0` steady recompiles.
  - **Cross-Family Self-KD ON** (`--self-kd-ckpt r17_hgha_memiou_srv/best.ckpt` → auto-resolved `vid_hgha_memiou_128m`, `source=ema_model`, `ref_hw=[384,640]`, `129.853M`, `w=0.50, T=2.0`):
    - S1 median **`1660.0 ms/step` (`+38.33%` S1 eager forward overhead)**; S2 median **`1080.0 ms/step` (`+0.00%` S2 overhead after drop!)**.
    - Peak VRAM: **`75.39G` (`+1.95G` only!)** — fits full `bs=4×1` (`eff_bs=8`) cleanly on 96G Blackwell (`>20G` headroom).
    - Clean drop @ `step=9 (0.500)`: S1 `loss_self_kd ∈ [1.516, 2.712]`, `loss_feat ∈ [1.654, 2.009]` → S2 both exact `0.0000` (`loss_multimask ≥ 0.668`, `loss_dist ≥ 0.252` alive); `0` NaN, `0` steady recompiles.
    - `last.ckpt` verified CPU `strict=True` pure-student (`ref_hw=[384,640]`, `window_t=8`, `0` non-finite, `0` leaked teacher/self-KD/projector keys).

### 13.3 4-Way Uniform Model Soup (`r14 + r15 + r16 + r17`, `0%` Extra Train/Infer Cost, `work` 2G)
- Adding Round 17's `#1` 2G `r17_stage2_448_refhw_mose_ldist_ws` (`68.61%`) to the `r14+r15+r16` 3-way soup (`vid_vit5_s8_mfcorr16_128m`, `0.25` uniform weights, `746` aliases `0.0e+00` diff, raw `ref_hw=(448, 768)`, `soup4_r14_r15_r16_r17_5ds.json`) pushes our 2G family to its **FIRST raw `>67%` 3-std (`67.09%`)** and **`69.35%` 5-ds**:

| Dataset | `r17` (`#1` 2G Single) | 3-Way Soup (`r14+r15+r16`) | **4-Way Uniform Soup (`r14+r15+r16+r17`)** | **Delta vs `#1` 2G (`r17`)** | **Delta vs 3-Way Soup** |
|---|---:|---:|---:|---:|---:|
| `davis17` | `70.66%` | `71.07%` | **`71.04%`** (`flk=0.0877`) | **`+0.38 pp`** | `-0.03 pp` |
| `mose_dev` | `52.56%` | `53.12%` | **`53.40%`** (`flk=0.1827`) | **`+0.84 pp`** | **`+0.28 pp`** |
| `ytvos19_dev` | `75.91%` | `76.64%` | **`76.84%`** (`flk=0.0865`) | **`+0.93 pp`** | **`+0.20 pp`** |
| `autolabel` | `72.02%` | `72.98%` | **`73.05%`** (`flk=0.1020`) | **`+1.03 pp`** | **`+0.07 pp`** |
| `autolabel_v2` | `71.87%` | `72.41%` | **`72.42%`** (`flk=0.1263`) | **`+0.55 pp`** | **`+0.01 pp`** |
| **3-std Mean** (`D/M/Y`) | `66.38%` | `66.94%` | **`67.09%`** | **`+0.71 pp`** | **`+0.15 pp`** |
| **5-ds Mean** | `68.61%` | `69.24%` | **`69.35%`** | **`+0.74 pp`** | **`+0.11 pp`** |

---

## 14. Wave 19: Dual-Champion Cross-Architecture Ensemble Self-KD, Online Hard-Frame Mining, Zero-Train-Cost Streaming Ensemble Eval, & 5-Way Model Soup

Wave 19 delivers 3 strictly opt-in, 100% Wave-18 backward-compatible upgrades (`configs/base_distill.yaml`, `src/losses/distill_loss.py`, `src/optim/__init__.py`, `src/optim/ensemble_eval.py`, `src/optim/test_wave19_distill.py`, `src/train_distill.py`):

### 14.1 Implemented Features (All Opt-In, Default OFF — 100% R1–R18 Backward-Compatible)
1. **Dual-Champion Cross-Architecture Ensemble Self-KD (`src/train_distill.py` + `src/losses/distill_loss.py`)**:
   - Flags: `--self-kd-ckpt2 ""` (`self_kd.ckpt2`), `--self-kd-arch2 ""` (`self_kd.arch2`), `--self-kd-ens-alpha 0.5` (`self_kd.ens_alpha`).
   - `build_self_kd_teacher_pair` loads 2 frozen heterogeneous champions (e.g., `H-G-H-A` + `SPRINT`) while independently auto-preserving each model's own persisted `ref_hw` & `window_t` (`eval()`, `requires_grad=False`, `force_eager`, `0` Dynamo graph impact, strips intermediate dicts after extracting `obj_logits` to bound VRAM).
   - `MaskLogitKDLoss` computes **true soft-probability ensemble averaging** ($p_{\text{ens}} = \alpha p_1 + (1-\alpha) p_2$ at temperature $\tau$) with exact zero-floor `torch.special.entr` KL for BOTH binary per-object sigmoid and multi-object softmax plus averaged morphological boundary bands (`0` prompt/mid-prompt/unseen/invalid/void leakage). BOTH frozen champions drop cleanly together with `SAM-2.1` at `teacher_stop_frac` (`0` leaked teacher keys in checkpoints).
2. **Online Hard-Frame Mining (`--hard-frame-mine-alpha 0.0` in `src/losses/distill_loss.py`)**:
   - Strictly sync-free (zero `.item()` host-device syncs!) detached per-frame difficulty weighting $w_f = \text{clamp}(1 + \alpha (L_f / \bar{L} - 1), 0.5, 2.5)$ over valid non-prompt supervised frames on CE/Dice/BCE, with all-void & single-frame guards (`0` prompt/void leakage, bit-exact Wave-18 parity at `alpha=0.0`).
3. **Zero-Train-Cost Cross-Architecture Streaming Ensemble Eval (`src/optim/ensemble_eval.py`)**:
   - Standalone read-only CLI (`python -m src.optim.ensemble_eval --ckpts ... [--weights ...] [--all-5ds | --manifest ...] [--eval-tta-hflip] [--eval-hmm-bayes] [--sequential-offload] [--out-json ...]`) supporting `torchrun` LPT DDP sharding, per-ckpt `arch`/`ref_hw`/`window_t` auto-preservation, OOM-proof CPU-offload chunked probability averaging (`decode_multiscale_tta_streaming`, `<= 128 MiB` working VRAM, heterogeneous output strides), and atomic PID-tagged JSON writes.

### 14.2 Isolated Wave-19 Blackwell GPU Verification (`work` + `cashew`, Joint `wave19_arch` + `wave19_distill`)
- **Full Wave 1–19 Blackwell GPU Pytest (`work` GPU 0, `src/optim/test_distill_stack.py` + `test_wave12..19_distill.py`)**: **`124 passed, 0 skipped, 0 failed` (`112.79s`)** (includes all `8` Wave-19 unit & real E2E CLI tests in `src/optim/test_wave19_distill.py`).
- **2-GPU `cashew` DDP Regional-Compile Benchmarks (`384×640, T=8, K=2, bs=2×1`, Muon+conv1x1, isolated fresh subprocesses, `/home/catid/distill_vos_env/wave19_staging/distill/bench/{sprint,hgha}_ps4_*.json`)**:

| Model (`~128M`) | Config | `ms/step` | Overhead | Peak VRAM | Steady Recompiles | NaNs | DDP Max Param Diff | Active Losses |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `vid_vit5_s8_sprint_ps4_memv3_128m` | OFF (`hfm=0, W17=0`) | `638.91 ms` | — | `29.23G` | `0` | `0` | `0.00e+00` | — |
| `vid_vit5_s8_sprint_ps4_memv3_128m` | **ON (`hfm=0.50` + all 4 W17)** | **`643.76 ms`** | **`+0.76%`** | `29.88G` | **`0`** | **`0`** | **`0.00e+00`** | `iou=0.2266, occ=0.0723, dist=0.2554` |
| `vid_hgha_ps4_memv3_128m` | OFF (`hfm=0, W17=0`) | `679.69 ms` | — | `30.73G` | `0` | `0` | `0.00e+00` | — |
| `vid_hgha_ps4_memv3_128m` | **ON (`hfm=0.50` + all 4 W17)** | **`745.23 ms`** | `+9.64%` | `31.60G` | **`0`** | **`0`** | **`0.00e+00`** | `iou=0.1867, occ=0.0728, dist=0.2794` |

- **2-GPU `cashew` Real End-to-End `src.train_distill` Dual-Champion Cross-Arch Ensemble Self-KD Benchmark (`vid_vit5_s8_sprint_ps4_memv3_128m`, `bs=4×1` `eff_bs=8`, `384×640`, real `train_distill_v2_clips.json`, real offline `SAM-2.1 features_only`, `stop=0.50`, `hfm=0.50`, `hexa_swa`; `dual_skd_e2e_report.json`)**:
  - **Baseline (NO Self-KD)**: S1 median `1150.0 ms/step` (`6.96 c/s`), S2 median `1040.0 ms/step` (`7.69 c/s`), **`72.86G` VRAM**, `0` NaN, `0` steady recompiles.
  - **Dual-Champion Cross-Arch Ensemble Self-KD ON** (`r17_hgha_memiou_srv` `vid_hgha_memiou_128m` `129.853M` + `r15_vit5_s8_sprint_discmf_srv` `vid_vit5_s8_sprint_discmf_128m` `128.088M`, `ens_alpha=0.50, w=0.50, T=2.0`, both `ref_hw=[384,640]` auto-preserved):
    - S1 median `2050.0 ms/step` (`+78.26%` eager dual-teacher forward); **S2 median `1030.0 ms/step` (`-0.96%` / `~0%` overhead once dropped!)**.
    - **Peak VRAM: `75.69G` (`+2.83G` for TWO frozen 128M champions!)** — fits full `bs=4×1` (`eff_bs=8`) cleanly on 96G Blackwell (`>20G` headroom).
    - Clean triple-teacher drop @ `step=9 (0.500)`: S1 `loss_self_kd ∈ [1.496, 2.774]`, `loss_feat ∈ [1.692, 1.990]` → S2 both exact `0.0000` (`loss_iou ≥ 0.220`, `loss_occ ≥ 0.020`, `loss_dist ≥ 0.249` alive); `0` NaN, `0` steady recompiles.
    - `last.ckpt` verified CPU `strict=True` pure-student (`ref_hw=[384,640]`, `window_t=8`, `0` non-finite, `0` leaked teacher/self-KD/projector keys).

### 14.3 Cross-Architecture Streaming Ensemble (`cashew` 2G) & 5-Way Uniform Model Soup (`work` 2G)
- **Zero-Train-Cost 50/50 Cross-Architecture Streaming Ensemble (`cashew` 2G, `ensemble_eval.py`, `cashew_ens_{davis17,mose_dev}.json`)**:
  - Parents (`45m 2G`): `r17_hgha_memiou_srv` (`vid_hgha_memiou_128m`, `68.02%` D `flk=0.0845` / `50.72%` M `flk=0.1695`) + `r15_vit5_s8_sprint_discmf_srv` (`vid_vit5_s8_sprint_discmf_128m`, `67.78%` D `flk=0.0969` / `50.90%` M `flk=0.1808`).
  - **50/50 Cross-Arch Ensemble**: **`68.65%` DAVIS (`+0.63 pp` over best single parent!, `flk=0.0879`, `15.9 fps`)** | **`51.62%` MOSE (`+0.72 pp` over best single parent!, `flk=0.1756`, `15.7 fps`)** — confirms strong complementary diversity between `H-G-H-A` and `SPRINT`!
- **5-Way Uniform Model Soup (`r14 + r15 + r16 + r17 + r18`, `0.20` each, `0%` extra train/infer cost, `work` 2G, evaluated via `ensemble_eval.py --all-5ds`, `soup5_r14_r15_r16_r17_r18_5ds.json`)**:

| Dataset | `r17` (`#1` 2G Single) | 4-Way Soup (`r14..r17`) | **5-Way Uniform Soup (`r14..r18`)** | **Delta vs `#1` 2G (`r17`)** | **Delta vs 4-Way Soup** |
|---|---:|---:|---:|---:|---:|
| `davis17` | `70.66%` | `71.04%` | **`70.98%`** (`flk=0.0841`) | **`+0.32 pp`** | `-0.06 pp` |
| `mose_dev` | `52.56%` | `53.40%` | **`53.46%`** (`flk=0.1814`) | **`+0.90 pp`** | **`+0.06 pp`** |
| `ytvos19_dev` | `75.91%` | `76.84%` | **`77.01%`** (`flk=0.0836`) | **`+1.10 pp`** | **`+0.17 pp`** |
| `autolabel` | `72.02%` | `73.05%` | **`73.04%`** (`flk=0.1000`) | **`+1.02 pp`** | `-0.01 pp` |
| `autolabel_v2` | `71.87%` | `72.42%` | **`72.42%`** (`flk=0.1260`) | **`+0.55 pp`** | `+0.00 pp` |
| **3-std Mean** (`D/M/Y`) | `66.38%` | `67.09%` | **`67.15%`** | **`+0.77 pp`** | **`+0.06 pp`** |
| **5-ds Mean** | `68.61%` | `69.35%` | **`69.38%`** | **`+0.77 pp`** | **`+0.03 pp`** |

---

## 15. Wave 20: Identical-Lookalike Distractor Copy-Paste, Smooth Cosine Teacher Tapering, Recall-Balanced Tversky-Dice, & Pruned Top-4 Model Soup

Wave 20 delivers 3 strictly opt-in, MOSE-targeting training/loss upgrades with 100% Wave-19 default backward compatibility (`configs/base_distill.yaml`, `src/data/vos_dataset.py`, `src/losses/distill_loss.py`, `src/optim/test_wave20_distill.py`, `src/train_distill.py`):

### 15.1 Implemented Features (All Opt-In, Default OFF — 100% R1–R19 Backward-Compatible)
1. **Identical-Lookalike Distractor Copy-Paste (`--lookalike-paste-prob 0.0` in `src/data/vos_dataset.py`)**:
   - On `lookalike_paste_prob` fraction of clips, pastes a horizontally-flipped, laterally-shifted, gently-drifting clone of an active `t=0` target strictly onto pure background pixels (`raw_masks[t] == 0`) across the entire clip (carrying the last visible crop across occluded frames) as an explicit hard-negative MOSE lookalike distractor.
   - Guarantees: zero RNG calls when `0.0` (bit-exact Wave-19 parity), `0` foreground or void-255 pixel overwrites, `100%` unmodified `raw_masks` and `t=0` prompts, and returns `eff_priority_oid` (matching `_apply_synthetic_midclip_occlusion`) so the cloned object is always tracked in `chosen[:max_objects]` on crowded MOSE clips (`20/20` real MOSE clips applied at `p=1.0`, `40/40` finite).
2. **Smooth Cosine Teacher Weight Tapering (`--teacher-decay-mode step|cosine` default `step`, `--teacher-taper-start 0.45` in `src/losses/distill_loss.py` + `src/train_distill.py`)**:
   - Eliminates abrupt S1→S2 teacher-drop loss cliffs by holding all teacher weights flat at `1.0` over `[0, teacher_taper_start]`, applying a smooth $C^1$ cosine ramp $0.5 (1 + \cos(\pi u))$ from `1.0 → 0.0` over `(teacher_taper_start, teacher_stop_frac)` across all teacher terms (`w_feat`, `w_logit`, `w_affinity`, `w_aux_feat`, `w_aux_affinity`, `w_s8_feat`, `w_self_kd_logit`) while keeping `w_gt` untouched, and dropping all teacher terms cleanly to exact `0.0` (`teacher_active=False`) at `progress >= teacher_stop_frac`.
3. **Recall-Balanced Gentle Tversky-Dice (`--tversky-beta 0.50` in `src/losses/distill_loss.py` + `src/train_distill.py`)**:
   - Generalizes `SoftDiceLoss` → `HardVOSLoss` → `DistillVOSLoss` to `(2*TP + smooth) / (2*(1-beta)*sum(p) + 2*beta*sum(y) + smooth)` in FP32 with valid-object & void-255 masking (`[0, 1]` bounded): bit-exact standard Soft Dice at `tversky_beta=0.50`, penalizing False Negatives harder than False Positives for `beta > 0.50` (e.g., `0.58`) to boost tiny/occluded MOSE recall.

### 15.2 Isolated Wave-20 Blackwell GPU Verification (`work` + `cashew`, Joint `wave20_arch` + `wave20_distill`)
- **Full Wave 1–20 Blackwell GPU Pytest (`work` GPU 0, `src/optim/test_distill_stack.py` + `test_wave12..20_distill.py`, `wave20_pytest_work.xml`)**: **`129 passed, 0 skipped, 0 failed` (`114.85s`)** (live post-polish CPU suite on `foureyes`: `126 passed, 3 skipped [GPU-only], 0 failed` in `99.28s`; `5/5` `test_wave20_distill.py` in `3.97s`).
- **Real DataLoader Throughput & Integrity (`cashew`, `train_distill_v2_clips.json`, `384×640, T=8, K=3, bs=4, 4 workers`, 40 batches, `cashew_dataloader_lookalike.json`)**:
  - `lookalike_paste_prob=0.0`: `234.82 ms/batch` (`17.03 clips/s`) → `lookalike_paste_prob=0.25`: **`237.42 ms/batch` (`16.85 clips/s`, `+1.11%` overhead, completely hidden behind GPU compute)**, `0` FG/void corruptions, `0` non-finite frames.
- **2-GPU `cashew` DDP Regional-Compile Benchmarks (`384×640, T=8, K=3, bs=2×1`, Muon+conv1x1, all 11 Wave-20 gates incl. `s8_corr_gamma=0.25` & `comp_s16_out` active, isolated fresh subprocesses, `/home/catid/distill_vos_env/wave20_staging/distill/bench/cashew_ddp_*.json`)**:

| Model (`~128M`) | Config | Median `ms/step` | Overhead | Peak VRAM | Steady Recompiles | NaNs | DDP Max Param Diff | Wave-20 Grad Norms & Taper Err |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `vid_vit5_s8_sprint_s8corr_128m` | OFF (`step, beta=0.50, lkp=0`) | `786.30 ms` | — | `36.53G` | `0` | `0` | `0.00e+00` | `s8=0.00935, comp=0.10367, err=0.0` |
| `vid_vit5_s8_sprint_s8corr_128m` | **ON (`cos 0.45→0.65, beta=0.58, lkp=0.25`)** | **`790.70 ms`** | **`+0.56%`** | `36.56G` | **`0`** | **`0`** | **`0.00e+00`** | `s8=0.02532, comp=0.14121, err=0.0` |
| `vid_hgha_s8corr_128m` | OFF (`step, beta=0.50, lkp=0`) | `829.99 ms` | — | `38.25G` | `0` | `0` | `0.00e+00` | `s8=0.02060, comp=0.00156, err=0.0` |
| `vid_hgha_s8corr_128m` | **ON (`cos 0.45→0.65, beta=0.58, lkp=0.25`)** | **`837.01 ms`** | **`+0.85%`** | `38.28G` | **`0`** | **`0`** | **`0.00e+00`** | `s8=0.00936, comp=0.00116, err=0.0` |

- **2-GPU `cashew` Real End-to-End `src.train_distill` Joint Smoke (`384×640, bs=2×1, 16 steps`, real `train_distill_v2_clips.json`, real offline `SAM-2.1 full_video`, `--lookalike-paste-prob 0.25 --teacher-decay-mode cosine --teacher-taper-start 0.45 --teacher-stop-frac 0.65 --tversky-beta 0.58 --ema-mode hexa_swa` + all W17 losses; `cashew_e2e_w20_report.json`)**:
  - **`vid_vit5_s8_sprint_s8corr_128m`**: `40.89G` peak VRAM, `0` NaN skips, `0` steady recompiles, smooth cosine taper over steps `8–11` → exact `0.0` teacher drop at step `12` (`loss_feat=0.0, loss_logit_kd=0.0, loss_affinity=0.0`, `loss == loss_gt`, throughput `4.10 → 4.98 c/s`), BOTH `last.ckpt` & `best.ckpt` verified CPU `strict=True` pure-student (`570` aliases `0.00e+00`, `0` bad keys, `ref_hw=[384,640]`, `window_t=8`).
  - **`vid_hgha_s8corr_128m`**: `42.73G` peak VRAM, `0` NaN skips, `0` steady recompiles, smooth cosine taper → exact `0.0` teacher drop at step `12` (`loss_feat=0.0, loss_logit_kd=0.0`), BOTH `last.ckpt` & `best.ckpt` verified CPU `strict=True` pure-student (`799` aliases `0.00e+00`, `0` bad keys, `ref_hw=[384,640]`, `window_t=8`).

### 15.3 Pruned Top-4 vs 6-Way `work` Model Soup Ablation (`0%` Extra Cost, `work` 2G)
- Comparing uniform parameter-space Model Soups (`vid_vit5_s8_mfcorr16_128m`, `746` aliases `0.00e+00`, read-only via `ensemble_eval.py`, `/home/catid/distill_vos_env/wave20_staging/distill/bench/work_soup_comparison.json`) shows that **pruning weaker/regressed members (`r14` pre-`ref_hw` and `r19` `HFM`-regressed)** strictly improves MOSE at both `ref_hw` settings:

| Soup Variant | Members | `ref_hw` | `davis17` J&F (`flk`) | `mose_dev` J&F (`flk`) | Mean(D, M) | Delta MOSE vs 6-Way |
|---|---|---|---:|---:|---:|---:|
| Wave-19 5-Way Soup | `r14..r18` | `448×768` | `70.98%` (`0.0841`) | `53.46%` (`0.1814`) | `62.22%` | `+0.01 pp` |
| 6-Way Uniform Soup | `r14..r19` | `448×768` | `70.98%` (`0.0818`) | `53.45%` (`0.1805`) | `62.21%` | — |
| **Top-4 Pruned Soup** | **`r15..r18`** | **`448×768`** | **`70.98%` (`0.0837`)** | **`53.80%` (`0.1791`)** | **`62.39%`** | **`+0.35 pp` (`+1.02` vs `#1` 2G!)** |
| 6-Way Uniform Soup | `r14..r19` | `384×640` | `70.96%` (`0.0839`) | `53.50%` (`0.1796`) | `62.23%` | — |
| Top-4 Pruned Soup | `r15..r18` | `384×640` | `70.85%` (`0.0809`) | `53.62%` (`0.1797`) | `62.24%` | `+0.12 pp` |

---

## 16. Wave 21: Differential New-Module & Backbone LR Multipliers, SAM-2.1 448×768 Online `full_video` Soft-Mask KD, In-Run Multi-EMA Soup, & R19 H-Flip TTA Benchmark

Wave 21 delivers 3 strictly opt-in Stage-2 warm-start, distillation, and zero-cost post-training upgrades with 100% Wave-20 default backward compatibility (`configs/base_distill.yaml`, `src/optim/__init__.py`, `src/optim/muon.py`, `src/optim/model_soup.py`, `src/optim/test_wave21_distill.py`, `src/teacher/teacher_wrapper.py`, `src/train_distill.py`):

### 16.1 Implemented Features (All Opt-In, Default OFF — 100% R1–R20 Backward-Compatible)
1. **Differential New-Module & Backbone LR Multipliers (`--new-module-lr-mult 1.0`, `--backbone-lr-mult 1.0` in `src/optim/muon.py` + `src/train_distill.py`)**:
   - Directly solves the Stage-2 warm-start cold-gate bottleneck observed in Round 20 (where freshly initialized `s8_corr_gamma` and `comp_s16_out` converged `4.7×`/`2.4×` smaller on Stage-2 `ripper_4g` than from-scratch `acorn_a`).
   - `resolve_new_module_param_ids` matches `load_state_dict(strict=False)` warm-start `missing_keys` by live tensor identity across aliased parameter prefixes (`backbone.* <-> feature_encoder.backbone.*`) and routes them into dedicated Muon & Aux-AdamW / Cautious-AdamW / AdamW param groups scaled by `new_module_lr_mult ×` (`new_module_lr_mult` takes precedence over `backbone_lr_mult`, and new-module groups are exempt from `--freeze-backbone-frac`).
   - Guarantees: exact `0` parameter-group change when `new_module_lr_mult == 1.0` and `backbone_lr_mult == 1.0`, and persists `new_module_missing_keys` in `last.ckpt` for bit-exact resume across restarts.
2. **SAM-2.1 `448×768` Online `full_video` Soft-Mask KD (`--teacher-mode features_only|full_video`, `--teacher-logit-weight 0.0` in `src/teacher/teacher_wrapper.py` + `src/train_distill.py`)**:
   - Fixes `teacher_wrapper.py` unconditional `.to(torch.bfloat16)` → `dtype=high_res_masks.dtype` (preserving FP32 on CPU and BF16 on GPU), adds `return_mem_features=uses_mem_feat` passthrough in `_call_teacher` (skipping unused `mem_feat_16` allocations at `448×768`), and cleanly propagates `--teacher-logit-weight > 0` to `stage1_logit_weight` and `mem_stage_logit_weight` when `--teacher-mode full_video` is active.
   - **Stage-2 `448×768` Config Note**: Set `stage1_frac: 0.0` (or `stage1_batch_size: 2, stage1_grad_accum: 2`) in `448×768` YAMLs, because inheriting `base_distill.yaml`'s `stage1_batch_size: 4` with `stage1_frac > 0` OOMs at `448×768`.
3. **In-Run Multi-EMA Soup Candidate Export & CLI (`--save-ema-soup-candidates` default `False` in `src/train_distill.py` + `src/optim/model_soup.py`)**:
   - Zero extra disk usage when OFF (`ema_soup_candidates/` is not created). When enabled, atomically exports the top-3 diverse reconciled pure-student EMA shadows (`swa_75`, `power_s015`, `swa_90` preferred) to `<run_dir>/ema_soup_candidates/*.ckpt` + `manifest.json` at run end.
   - Paired with `select_diverse_ema_soup_shadows`, `compute_state_dict_pairwise_diversity`, `discover_ema_soup_candidates`, `build_in_run_ema_soup`, and CLI `python -m src.optim.model_soup --from-run-dir <run_dir> --out <soup.ckpt> --verify-model` with automatic `ref_hw` / `window_t` preservation and `0.00e+00` alias reconciliation.

### 16.2 Isolated Wave-21 Blackwell GPU Verification (`work` + `cashew`, Joint `wave21_arch` + `wave21_distill`)
- **Full Wave 1–21 Blackwell GPU Pytest (`work` GPU 0, `src/optim/test_distill_stack.py` + `test_wave12..21_distill.py`, `/home/catid/distill_vos_env/wave21_staging/distill/bench/wave21_pytest_work.xml`)**: **`134 passed, 0 skipped, 0 failed` (`144.84s`)** (CPU Wave 1–21 suite: `131 passed, 3 skipped [GPU-only], 0 failed` in `134.48s`; `5/5` `test_wave21_distill.py` incl. real offline `SAM-2.1` @ `448×768` `full_video` + diff-LR + resume + in-run EMA soup in `24.33s`).
- **2-GPU `cashew` DDP Regional-Compile Differential-LR Benchmark (`384×640, B=2×1, T=8, K=3`, Muon+conv1x1+Cautious-AdamW, warm-start `vid_vit5_s8_sprint_s8corr_128m → vid_vit5_s8_sprint_ms8film_128m` `128.99M`, `13/13` missing keys / `30,468` params, `cashew_ddp_ms8film_difflr_{off,on}.json`)**:

| Config (`new_lr`, `bb_lr`) | Param Groups (`new`) | Median `ms/step` (Mean) | Overhead | Peak VRAM | Recompiles / NaNs / DDP Diff | Post-12-Step `\|ms8_d2_gamma\|` | Post-12-Step `\|film_gamma\|` | `new_disp_l2` | `bb_disp_l2` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| OFF (`1.0×`, `1.0×`) | `8` (`0`) | `726.29 ms` (`727.71`) | — | `37.64G` | `0 / 0 / 0.00e+00` | `0.002313` | `0.0002415` | `0.140046` | `6.406685` |
| **ON (`5.0×`, `0.5×`)** | **`11` (`3`)** | **`737.51 ms` (`737.05`)** | **`+1.54%`** | **`37.65G` (`+0.01G`)** | **`0 / 0 / 0.00e+00`** | **`0.011344` (`4.90×`)** | **`0.0014356` (`5.94×`)** | **`0.696200` (`4.97×`)** | **`3.304368` (`0.516×`)** |

- **2-GPU `cashew` Real End-to-End `src.train_distill` @ `448×768 bs=2×2` (`eff_bs=8`, `teacher_hw=448×768`, `stop=0.50`, `14` steps, `hexa_swa`, `ref_hw=[384,640]` auto-preserved, real `train_distill_v2_clips.json` + real offline `SAM-2.1`, `cashew_e2e_w21_448_fullvideo_report.json`)**:

| Mode (`vid_vit5_s8_sprint_ms8film_128m`) | S1 Median `ms/step` | S2 Median `ms/step` | Peak VRAM | Recompiles / NaNs | S1 `loss_logit_kd` | S2 `loss_logit_kd` / `loss_feat` | `ema_soup_candidates/` & Pure-Student `strict=True` |
|---|---:|---:|---:|---|---|---|---|
| Baseline (`features_only`, `logit_w=0.0`, `difflr=OFF`, `soup_cands=OFF`) | `1984.1 ms` | `1841.6 ms` | `56.34G` | `0 / 0` | `0.0` | `0.0 / 0.0` | Not created; `last`+`best` `570` aliases `0.00e+00` |
| **Wave-21 Full Stack (`full_video`, `logit_w=0.50`, `new=5.0×, bb=0.5×, frz=0.15`, `soup_cands=ON`)** | **`2141.3 ms` (`+7.92%`)** | **`1851.9 ms` (`+0.56%`)** | **`56.94G` (`+0.60G`)** | **`0 / 0`** | **`2.22941–4.48212`** | **`0.0 / 0.0` (clean drop @ step 7)** | `swa_75`+`power_s015`+`swa_90` + CLI `--from-run-dir --verify-model` PASS (`570` aliases `0.00e+00`) |

### 16.3 Zero-Train-Cost Horizontal-Flip TTA Benchmark on Round 19 `#1` Champion (`ripper` GPUs 0–1)
- Read-only 5-dataset H-Flip TTA evaluation (`ensemble_eval.py --tta-hflip --all-5ds`, `/home/catid/distill_vos_env/wave20_staging/distill/bench/ripper_r19_sprint7294_hflip_tta_5ds.json`) on `r19_stage2_448_ps4_memv3_champ_sprint_4g` (`vid_vit5_s8_sprint_ps4_memv3_128m`, `power_s015`, `ref_hw=[384,640]`, `570` aliases `0.00e+00`) delivered the first `>60%` MOSE evaluation in project history and lowest DAVIS flicker (`0.0752`), setting the reference bar before Round 20's `73.32%` RAW / `60.45%` MOSE RAW breakthrough:

| Dataset | R19 `#1` RAW (`power_s015`) | **R19 `#1` + H-Flip TTA** | **Delta (`pp`)** | H-Flip TTA Flicker (`eval_fps`) |
|---|---:|---:|---:|---:|
| `davis17` | `73.79%` (`flk=0.0792`) | **`74.54%`** (`F=77.78%`) | **`+0.75 pp`** | `0.0752` (`19.64 fps`) |
| `mose_dev` | `59.26%` | **`60.26%`** | **`+1.00 pp`** | `0.1602` (`19.38 fps`) |
| `ytvos19_dev` | `80.09%` | **`80.98%`** | **`+0.89 pp`** | `0.0678` (`24.69 fps`) |
| `autolabel` | `76.68%` | **`77.41%`** | **`+0.73 pp`** | `0.0898` (`11.32 fps`) |
| `autolabel_v2` | `74.89%` | **`75.44%`** | **`+0.55 pp`** | `0.1183` (`12.10 fps`) |
| **3-std Mean** (`D/M/Y`) | `71.05%` | **`71.93%`** | **`+0.88 pp`** | — |
| **5-ds Mean** | `72.94%` | **`73.72%`** | **`+0.78 pp`** | — |










### 16.4 Post-R20 Zero-Train-Cost Bonus Evals (read-only, `/home/catid/distill_vos_env/eval_bonus_r20/`)
- **H-Flip TTA on the R20 `#1` Champion** (`r20_stage2_448_s8corr_champ_sprint_4g/best.ckpt`, `vid_vit5_s8_sprint_s8corr_128m`, `swa_75`, `570` aliases `0.00e+00`, `ripper` GPU 0, `ripper_r20_s8corr_7332_hflip_tta_5ds.json`):

| Dataset | R20 `#1` RAW (`swa_75`) | **R20 `#1` + H-Flip TTA** | **Delta (`pp`)** | H-Flip TTA Flicker (`eval_fps`) |
|---|---:|---:|---:|---:|
| `davis17` | `74.02%` | **`75.07%`** (`J=71.99%`, `F=78.14%`) | **`+1.05 pp`** | `0.0724` (`10.6 fps`) |
| `mose_dev` | `60.45%` | **`61.16%`** | **`+0.71 pp`** | `0.1611` (`9.8 fps`) |
| `ytvos19_dev` | `80.49%` | **`81.55%`** | **`+1.06 pp`** | `0.0648` (`12.4 fps`) |
| `autolabel` | `76.52%` | **`77.44%`** | **`+0.92 pp`** | `0.0939` (`5.6 fps`) |
| `autolabel_v2` | `75.13%` | **`75.72%`** | **`+0.59 pp`** | `0.1177` (`6.0 fps`) |
| **3-std Mean** (`D/M/Y`) | `71.65%` | **`72.59%`** | **`+0.94 pp`** | — |
| **5-ds Mean** | `73.32%` | **`74.19%`** | **`+0.87 pp`** | — |

- **DAVIS-only `best.ckpt` selection does not track 5-ds** (`foureyes_r20_ps4_clean_best_raw_5ds.json`): `r20_stage2_448_ps4_clean_champ_sprint_4g/best.ckpt` (DAVIS-selected, step `1354`, `73.15%` D) scored `71.60%` 5-ds / `69.65%` 3-std (`56.64%` M, `79.17%` Y, `75.26%` A1, `73.78%` A2). That is `0.42` below the same run's final `72.02%`. Wave-22 adds a leak-free multi-dataset selection proxy for this.
- **Weight soups need a shared parent** (`foureyes_r19_r20_ps4_soup5050_raw_5ds.json`, `soup5050_diversity.json`): a 50/50 soup of R19 `72.94%` and R20 `foureyes` best scored `9.40%` 5-ds (`1.52%` D, `13.92%` M). The two come from different from-scratch runs (weight cosine `0.829`, rel-L2 `0.581`), even though the arch matched and the soup ckpt itself was valid (`570` aliases `0.00e+00`). Only soup checkpoints that share a parent (e.g. `--save-ema-soup-candidates` shadows or Stage-2 runs from one parent).

---

## 17. Wave-22 Training/Eval Suite, R21 Zero-Cost Bonus Evals & Honest 0-Leak Historical Re-Scoring

### 17.1 Wave-22 Distill Suite & Pre-Merge Hardening (Live 6-Way Merge + Gate `#1+#2` PASS)
All Wave-22 features default strictly OFF (100% legacy parity) and passed independent `loki` Blackwell Gate `#1+#2` (`0` issues, `6/6` hosts bit-exact):

1. **Leak-Free Multi-Dataset `best.ckpt` / Multi-EMA Selection Proxy (`src/optim/selection_proxy.py`, `--select-metric davis|proxy|mix`, `--select-proxy-manifest`)**:
   - Deterministic `64`-video internal-val manifest (`val_select_proxy.json`, `32` hard-source uniform + `32` general-source proportional from `val_autolabel_v2_full`) verified **100% source-disjoint and frame-disjoint (`0/64` overlap)** from all training and eval manifests.
   - Decoupled `select_metric="proxy"` from `val_davis_manifest` presence in both periodic validation (`val_select_proxy`) and final multi-EMA selection, and aligned `--save-ema-soup-candidates` ranking to `final_select_scores` when active (`CARBON-4` fix).
2. **H-Flip TTA Self-KD (`--self-kd-tta-hflip`) & Persistent In-Run EMA-Teacher Consistency (`src/losses/consistency.py`, `--consistency-*`)**:
   - `self_kd.tta_hflip=true` averages original and unflipped H-flip frozen champion probabilities (`alpha=0.5`).
   - `TemporalConsistencyLoss` + `EMATeacherRefresher` keep a frozen eager EMA shadow (`default: ema:power_s02`, active from step 1, with `[distill] WARNING` if a `swa_stage2` shadow is selected before its `start_frac` — `CARBON-2` fix) active across all stages including post-`teacher_stop_frac`, with optional H-flip TTA (`consistency.hflip`) and zero-sync CPU `consistency.datasets` batch-skip (`P3-3(a)`).
   - Hardened `TemporalConsistencyLoss` multiclass confidence to use per-frame active count `k_act` for `floor = 1/(k_act+1)` (exact `0.00e+00` padding invariance, `0.0` weight on 50/50 noise) and unscaled (`tau=1.0`) `p_mc_raw` (`CARBON-1a/1b` fix).
3. **Wave-22 4-Pillar Aug Plumbing & Clean Teacher Prompts (`train_distill.py`)**:
   - Wired all 8 `aug-lab` probability flags (`camera_affine_prob`, `copy_paste_prob`, `video_photo_aug_prob`, `grayscale_prob`, `temporal_color_drift_prob`, `video_degrade_prob`, `var_stride_prob`, `prompt_mask_jitter_prob`, all default `0.0`) + zero-IPC GPU `_reconstruct_clean_prompt_masks` so `SAM-2.1`, `self_kd`, and `consistency` teachers always receive disjoint, void-free GT prompts even when `prompt_mask_jitter_prob > 0.0` (`CARBON-5` part 2 fix).

### 17.2 Isolated Wave-22 Blackwell GPU Verification (`work` + `cashew`)
- **Full Wave 1–22 Blackwell GPU Pytest (`work` GPU 0, `wave22_pytest_work_gpu.xml`)**: **`156 passed, 0 failed`** (`159.71s`).
- **20-Checkpoint `val_select_proxy.json` Rank Correlation (`work` GPUs 0–1, `proxy_correlation_work_summary.json`)**:

| Cohort (`n` checkpoints) | Metric vs 5-ds* (Spearman) | `DAVIS` | `proxy` | `mix25` (`0.25D+0.75P`) | **`mix50` (`0.50D+0.50P`)** | `mix50` vs 4-ds clean | Top-1 Selected (`mix25`/`mix50`) |
|---|---:|---:|---:|---:|---:|---:|---|
| All historical runs (`n=20`) | vs 5-ds* | `0.9534` | `0.9669` | `0.9774` | **`0.9835`** | **`0.9940`** | Exact `#1` (`r17_stage2`) |
| High-skill (`r12..r21`, `n=9`) | vs 5-ds* | `0.5500` | `0.7167` | `0.8000` | **`0.8500`** | **`0.9667`** | Exact `#1` (`r17_stage2`) |
| Tight Stage-2 (`r14..r21`, `n=7`) | vs 5-ds* | `0.3214` | `0.3929` | `0.5714` | **`0.6786`** | **`0.9286`** | Exact `#1` (`r17_stage2`) |

- **2-GPU `cashew` Regional-Compile DDP Overhead (`7/7` PASS: `0` NaN, `0` steady recompiles, `0.00e+00` DDP parity, `cashew_wave22_ddp_bench_summary.json`)**:

| Run (`s8corr`, real data + offline `SAM-2.1`) | Shape (`bs×ga`) | S1 Median `ms/step` | S2 Median `ms/step` | Peak VRAM | Overhead vs Matched Base | Active Loss Signals (`S1 → S2`) |
|---|---|---:|---:|---:|---|---|
| `base384` (all W22 OFF) | `384×640 (4×1)` | `1175.1` | `1059.9` | `74.94G` | — | `skd=0, cons=0` |
| **`aug384` (all 4 aug pillars ON)** | `384×640 (4×1)` | `1185.5` | `1078.2` | `75.00G` | **`+0.89%` S1 / `+1.73%` S2 (`+0.06G`)** | `0` DataLoader starvation |
| `skd384` (frozen self-KD) | `384×640 (4×1)` | `1734.6` | `1058.8` | `76.46G` | `+47.61%` S1 / `-0.10%` S2 (`+1.52G`) | `skd=1.938 → 0.0` |
| `skdtta384` (H-flip TTA self-KD) | `384×640 (4×1)` | `2232.1` | `1057.6` | `76.91G` | `+89.95%` S1 / `-0.22%` S2 (`+1.97G`) | `skd=1.932 → 0.0` |
| `cons384` (`start=0.5`, `hflip=true`) | `384×640 (4×1)` | `1243.0` | `2000.0` | `76.33G` | `+0.18%` pre-start / `+88.70%` S2 (`+1.39G`) | `cons=0.0049 → 0.0243` |
| `base448` (all W22 OFF) | `448×768 (2×2)` | `1943.6` | `1838.2` | `56.58G` | — | `skd=0, cons=0` |
| **`aug448` (all 4 aug pillars ON)** | `448×768 (2×2)` | `1943.6` | `1798.6` | `56.68G` | **`+0.00%` S1 / `-2.15%` S2 (`+0.10G`)** | `0` DataLoader starvation |

### 17.3 Post-R21 Zero-Train-Cost Bonus Evals (`ripper` GPUs 0–1, `/home/catid/distill_vos_env/eval_bonus_r21/r21_bonus_summary.json`)
*(Lead metric: leak-free `4-clean = mean(D, Y, A1, A2)`; `M*`/`5-ds*`/`3-std*` carry the `val_mose_dev` 111/150 overlap caveat prior to `train_distill_v3_clean_clips.json`.)*

| Variant (`r21_stage2_448_ms8film_fv_champ_sprint_4g`) | **4-clean** | **DAVIS-17** (`flk`) | **YTVOS-19** (`flk`) | **AL-1** | **AL-2** | M* | 5-ds* | 3-std* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R21 RAW (`power_s010`) | `77.05%` | `74.91%` (`0.0653`) | `80.53%` (`0.0639`) | `77.40%` | `75.37%` | `60.53%` | `73.75%` | `71.99%` |
| **In-Run EMA Soup RAW** (`swa_75+power_s015+swa_90`, `0%` cost) | **`77.08%`** (`+0.03`) | `74.76%` (`0.0659`) | **`80.55%`** (`0.0635`) | **`77.56%`** | **`75.45%`** | **`60.71%`** | **`73.81%`** (`+0.06`) | **`72.01%`** |
| **R21 H-Flip TTA** (`best.ckpt`) | **`77.98%`** (`+0.92`) | **`76.00%`** (`0.0670`) | **`81.62%`** (`0.0621`) | **`78.17%`** | **`76.12%`** | **`61.75%`** | **`74.73%`** (`+0.98`) | **`73.12%`** |

- **In-run EMA Model Soup validated at 0% extra training/inference cost**: Uniform 3-shadow soup (`min_cosine=0.99999821`, `570/570` aliases `0.00e+00`, `ref_hw=[384,640]`) beats single `power_s010` on **4/5 datasets** (`+0.15` A1, `+0.08` A2, `+0.03` Y, `+0.19` M*), setting a new `#1` single-model RAW bar (`77.08%` 4-clean).
- **First-ever `76.00%` single-model DAVIS-17**: R21 H-Flip TTA (`77.98%` 4-clean / `74.73%` 5-ds*) beats R20 H-Flip TTA (`77.45%` 4-clean / `74.19%` 5-ds* / `75.07%` D) by **`+0.53` 4-clean** (`+0.93` DAVIS-17, `+0.73` AL-1, `+0.40` AL-2).

### 17.4 Honest 0-Leak Historical Re-Scoring of R17–R21 Flagship Champions (`ripper` GPUs 0–3, `/home/catid/distill_vos_env/eval_unseen_history/unseen_history_summary.json`)
After all-frame perceptual leakage auditing (`763,764` train × `49,719` eval frames) identified `111/150` MOSE-dev and `37/200` same-YouTube YTVOS-19 overlap in `train_distill_v2_clips.json` (eliminated in `train_distill_v3_clean_clips.json` starting Round 22), all 5 flagship checkpoints (`ckpt_step == final_step`, `ckpt_ema == final_best_ema`) were re-scored RAW single-pass (`evaluate_manifest_distill`, `bf16`, `480×960`, `window_t=8`) on the strictly never-seen splits **`val_mose_dev_unseen.json` (`39` videos)** and **`val_ytvos19_dev_unseen.json` (`163` videos)**:

| Round / Flagship (`best.ckpt` RAW) | **MOSE-39** (`flk`) | Old M* (`150`) | **YTVOS-163** (`flk`) | Old Y* (`200`) | DAVIS-17 | AL-1 | AL-2 | **3-std CLEAN** | **5-ds CLEAN** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R17 FS** (`sprint_memiou`) | `64.49%` (`0.1264`) | `56.34%` | `77.76%` (`0.0783`) | `77.61%` | `72.83%` | `75.17%` | `73.70%` | `71.69%` | `72.79%` |
| **R18 S2** (`mose_ldist`) | `65.53%` (`0.1240`) | `58.31%` | `79.88%` (`0.0688`) | `79.72%` | `74.04%` | `76.02%` | `74.68%` | `73.15%` | `74.03%` |
| **R19 S2** (`ps4_memv3`) | `65.68%` (`0.1226`) | `59.26%` | `80.02%` (`0.0674`) | `80.09%` | `73.79%` | `76.68%` | `74.89%` | `73.16%` | `74.21%` |
| **R20 S2** (`s8corr`) | `66.77%` (`0.1202`) | `60.45%` | `80.48%` (`0.0653`) | `80.49%` | `74.02%` | `76.52%` | `75.13%` | `73.76%` | `74.58%` |
| **R21 S2** (`ms8film_fv`) | **`67.18%`** (`0.1115`) | `60.53%` | **`80.58%`** (`0.0628`) | `80.53%` | **`74.91%`** | **`77.40%`** | **`75.37%`** | **`74.23%`** | **`75.09%`** |
| **Total Gain (`R17 → R21`)** | **`+2.69`** (`-0.0149`) | *(`+4.19`)* | **`+2.83`** (`-0.0155`) | *(`+2.92`)* | **`+2.09`** | **`+2.23`** | **`+1.67`** | **`+2.53`** | **`+2.30`** |

- **6/6 Strict Monotonicity Verified**: Every single round R17→R21 improves strictly monotonically on MOSE-unseen-39, YTVOS-unseen-163, `3-std CLEAN`, and `5-ds CLEAN`, while flicker drops strictly monotonically on both unseen splits.
- **Exact Leakage Impact**: YTVOS-19 had negligible inflation (`+2.83` unseen-163 vs `+2.92` full-200). On MOSE, the 111/150 overlap inflated R17→R21 apparent MOSE gain by `+1.50` pp (`+4.19` old `M*` vs `+2.69` genuine unseen MOSE-39 gain), while confirming R19→R20 (`s8corr`, `+1.09` unseen MOSE) and R20→R21 (`+0.41` unseen MOSE, `-0.0087` MOSE flicker) were real generalization breakthroughs. From Round 22 onward (`train_distill_v3_clean_clips.json`), all 5 standard evaluation benchmarks are 100% leak-free.
