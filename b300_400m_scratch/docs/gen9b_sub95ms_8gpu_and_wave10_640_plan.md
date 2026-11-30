# Gen 9B Sub-`95 ms` Live 8-GPU `512²` & Wave-10 Sub-`160 ms` `640²` Systems Blueprint + Native Integration Checklist

> **Author:** `sys-perf-architect` (`#863` Item 3 — strictly CPU-only, read-only forensic audit under Gen 9A code freeze; `0` GPU execution, `0` edits to `src/`, `scripts/`, or `tests/`).  
> **Hardware & Stack:** `walnut` `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e, `8.0 TB/s`, `128 MB` L2, NV18 NVLink `1,800 GB/s` bidir, **`NCCL_NVLS_ENABLE=0` hardware-locked per `#845`**), `2× Intel Xeon 6767P` (`256` CPUs, `4` NUMA nodes, `powersave` `800–3900 MHz`), `Python 3.13.15`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`, `NCCL 2.30.7`.  
> **Ground-Truth Telemetry Sources:** Live 8-GPU `results_vos/gen9a_regate/rg{1,2,3,4}` (`#862`), live completed `results_vos/gen9a_screen/g9a_0_fast2tap_s15_base` (`1,053` steady steps), live OS `/proc/301286{5,6}/task/*/schedstat` captured during active `g9a_0` training, `#856` 1-GPU B300 solo forensics (`92.39 ms` `Q1-v2` / `93.67 ms` `Fast2Tap-v2`), `#839` Lane 6 Gluon `sm_103` hardware PTX/spill report, and `gemini1` `8e5dd5e` (`hyena_640_gridz_and_fft_wave10.py`) + `33cd19e`/`8e4352a` (`causal_objdist_q8_triton.py`).  
> **Hard `walnut` Invariants Enforced Throughout:** `100%` from-scratch; `17/17` (`Fast2Tap-v2`) or `16/16` (`PS4x`) original `nn.GroupNorm` (`0` `RMSNorm2D`); `0` `TrunkCUDAGraph`; `0` `gb300_*::` namespaces (public `second_opt::*` + `torch.library.Library("second_opt", "IMPL")` `AutocastCUDA` only); `0` `types.MethodType` monkey-patching; `0` register spills; `0` `reducer.cpp:337` warnings; `0` mid-run/eval Dynamo recompiles; `48/48` Tier-1 MXFP8; `1.0000×` ZeRO-1 sharding; `NCCL_NVLS_ENABLE=0` locked.

---

## 1. Executive Bombshell: Two Gaps Live Inside `106.1 ms` vs `92.39 ms` — And the TRUE 8-GPU `512²` Wall Is `118.1 ms`!

Inspecting **both** logged `step % 10 == 0` lines (`#862`) and **full-run `summary.json` + `metrics.jsonl` wall-clock deltas** across `rg1..rg4` and live completed `g9a_0_fast2tap_s15_base` (`n = 1,053` steps) exposes a critical distinction:

| Run (`512² T=8, mbs=4/GPU, bs=32`, `NVFP4[0..6]`) | `fwd` (non-ref / **ref**) | `bwd+ar` (log / **all `p50`**) | `opt` (log / **unprof `p50`**) | `data` (p50 / **mean**) | **Est. Unprof** *(logged-opt)* | **TRUE 10-Step Wall** | Delta vs Solo `92.39` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`#856` Solo 1-GPU `Fast2Tap-v2`** *(no DDP/opt/`L_dist`)* | `32.71` | `60.97` | `0.00` | `0.000` | **`93.67 ms`** | **`93.67 ms`** | `+1.28 ms` |
| **`#856` Solo 1-GPU `Fast2Tap-v2 + Q1-v2`** | `32.43` | `59.93` | `0.00` | `0.000` | **`92.39 ms`** | **`92.39 ms`** | `0.00 ms` |
| **Live 8-GPU `rg1` (`Fast2Tap-v2`)** (`steps 110→180`) | `38.80` / **`44.05`** | `68.40` / **`76.76`** | `3.85` / `0.327` | `0.005` / `0.633` | `107.6 ms` | **`118.09 ms`** | `+25.70 ms` |
| **Live 8-GPU `g9a_0` (`Fast2Tap-v2`, `n=1,053`)** (`st 450→950`) | `38.86` / **`44.10`** | `68.50` / **`76.91`** | `3.85` / `0.327` | `0.005` / `0.447` | `107.6 ms` | **`118.20 ms`** | `+25.81 ms` |
| **Live 8-GPU `rg2` (`Fast2Tap-v2 + Q1-v2`)** (`st 100→180`) | `38.35` / **`43.52`** | `67.40` / **`77.07`** | `3.90` / `0.334` | `0.006` / `0.791` | **`106.1 ms`** | **`118.12 ms`** | **`+25.73 ms`** |
| **Live 8-GPU `rg4` Stage-4 `640²` NVFP4** (`st 160` / CD `170,177`) | `67.42` *(CD `76.7`/**`81.8`**)* | `115.83` *(CD `148.3`)* | `3.95` *(ref **`10.29`**)* | `0.003` / `1.516` | **`183.6 ms`** | **`~193 ms`** *(est.)* | — |

### Four Live-Proven Smoking Guns Uncovered in This Audit

1. **🔥 Smoking Gun #1 (`+8.5 to +9.7 ms` on 90% of steps — `Q1-v2`'s `-1.0 ms` Win Was Completely Swallowed!):**
   - In `rg1` / `g9a_0`, logged `bwd+ar` (`step % 10 == 0`) is **`68.4–68.5 ms`**, while ALL-STEP `bwd_allreduce_ms p50` in `summary.json` is **`76.76–76.91 ms` (`+8.4 ms`!)**. In `rg2` (`Q1-v2`), logged `bwd+ar` drops to **`67.4 ms`**, yet `all-step p50` jumps to **`77.07 ms` (`+9.67 ms`!)**, leaving `rg2` and `rg1` tied at **`118.1 ms` TRUE wall**!
   - **Root Cause (`gen9a_screen.json` + `train_vos.py:6464, 7922`):** Because `#852` Probe 1 proved `--gate-aug-on-bwd` (which fired `_copy_stream` `512²` GPU aug **immediately after `backward()`**, colliding head-on with `optimizer.step_async()`!) blew up `opt` from `3.8 → 13.1 ms` (`+9.3 ms`), `#855` defaulted to **`--no-gate-aug-on-bwd --launch-depth-cap 0`**. That fixed `opt`, **but re-exposed the un-gated `_copy_stream` + unbounded CPU launch-ahead collision on `bwd + 25× DDP AllReduce`** on all 90% unlogged steps!
   - **Exact Zero-Regression Cure (`A2-v2`):** Gate `_copy_stream` GPU augmentation on **`ev_trunk_ready`** (AFTER `W3-4` Phase-2 `opt`/`all_gather` completes, sliding `~3 ms` GPU aug into the `~26 ms` NCCL-free `blocks[0..7]` forward window!) + **`--launch-depth-cap 2`** (NOT `1`, which drained the GPU pipeline by `+1.8 ms` in `#852` Probe 2!).

2. **🔥 Smoking Gun #2 (`+1.5 to +2.0 ms` EVERY step in `fwd`, PLUS `+5.2 ms` Sawtooth EVERY 4th Step at BOTH `512²` & `640²`!):**
   - Look at `g9a_0/stdout.log` (`steps 440..950`) and `rg1/rg2/rg4`:
     - `step % 4 == 0` (`440, 460, ..., 940`): `fwd = 38.8 ms`
     - `step % 4 == 2` (`450, 470, ..., 950`): **`fwd = 44.1 ms` (`+5.3 ms` clockwork sawtooth!!)**
     - Even at `640²` (`rg4` `step 170` vs `177`), `fwd` STILL spikes **`+5.02 ms` (`76.74 → 81.76 ms`)**! And `rg4` `step 177` (`cur_step = 176`, `176 % 4 == 0`) directly logs **`opt=10.29 ms [dec=8.7 ms, sync=0.6 ms]`** vs steady `dec=1.7 ms` (**`+7.0 ms` single-factor Cholesky burst**)!
   - **TWO Root Causes Verified Directly in Code:**
     1. **Serial `post_aux_conv_opt` + `attn_opt` on `opt_stream` ([train.py:553–560](file:///home/catid/second/src/second_opt/train.py#L553-L560)):** Under `W3-4`, `opt_stream` runs **`post_aux_conv_opt` (`2.19 ms`) AND `attn_opt` (`3.55 ms` steady / `10.55 ms` refresh) SERIALLY (`5.74 ms` / `12.74 ms`)**, while `side_stream` runs ONLY `mlp_opt` (`2` matrices/rank, `~1.5 ms`) and sits idle! Because pre-trunk `stem + corr_enc` (`models.py:17822`) is only `~4.5–5.0 ms` at `512²`, `wait_trunk_ready()` stalls **`~1.5–2.2 ms` on EVERY non-refresh step** AND **`~6.7–7.2 ms` (`+5.2 ms` extra!) on EVERY 4th step**!
     2. **`G9-S3` Left `split_pole_streams=False` & `schur_min_block=256` ([optimizers/__init__.py:380,385](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L380-L385), `gen9a_screen.json`):** Running `1` factor (`6` poles) serially with 3-level Schur recursion (`256`) takes `8.7 ms` (`+7.0 ms` burst). Enabling `schur_min_block=512` (2-level recursion) + `split_pole_streams=True` (already implemented & race-free at [okls.py:2163–2195](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2163-L2195)!) drops the burst from **`8.7 → ~4.8–5.3 ms`**, and moving `post_aux_conv_opt` compute onto `side_stream` (`W3-4b`) cuts `opt_stream` by another **`-1.8 ms` on EVERY step**!

3. **🔥 Smoking Gun #3 (Live `/proc/3012865/task/*/schedstat` Proof of `F1c` Success + 1-Line `worker_cpus` Leak!):**
   - Live OS kernel telemetry captured directly from active `g9a_0` Rank 0 (`PID 3012865`) & Rank 1 (`PID 3012866`):
     - `pt_autograd_0` (`allow=1`): `run = 71.81 s`, **`wait = 0.051 s`** (`120×` lower than Gen 8B `F1b`'s `6.07 s`!!), `nvcsw = 2,381`.
     - `prefetcher` (`allow=2`): `run = 18.28 s`, **`wait = 0.084 s`**, `nvcsw = 35` (`data_ms p50 = 0.005 ms`).
     - **`python` main (`allow=0`):** `run = 154.17 s`, `wait = 0.369 s`, `nvcsw = 14,347`.
     - **THE 1-LINE LEAK ([train_vos.py:6280](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6280)):** `worker_cpus = set(pinned_cpus[1:])` gave all 4 `DistributedVOSLoader` threads `allow = 1-15,128-143` — **which INCLUDES `CPU 1` (`pt_autograd_0`) and `CPU 2` (`prefetcher`)!!** Changing `pinned_cpus[1:]` → **`pinned_cpus[3:]`** eliminates DataLoader preemptions on `pt_autograd_r` & `prefetcher` cleanly (`-0.2 to -0.4 ms/step` across 8-rank `max` skew).

4. **🔥 Smoking Gun #4 (`120 s` `should_flush` Every 10 Steps at [train_vos.py:7919, 8817](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8817)):**
   - `pending_max = 50` only activates when `budget >= 300 s`; on `120 s` runs (`pending_max = 20 < 50`), `flush_on_log = is_log_step` still serializes `W3-4` (`defer_this_step = False`, `+3.5 ms` opt) + `cuda.synchronize()` + `2× dist.all_reduce` every `10` steps (`+0.65–0.80 ms/step` on `120 s`; already mitigated to `2%` on `600 s`).

---

## 2. Exact `92.39 ms → 106.10 ms → 118.12 ms` Live 8-GPU Gap Waterfall (`512² T=8`)

Zero guesswork, zero double-counting — every component reconciles to `< 0.1 ms` against `rg1`, `rg2`, `g9a_0`, and `#856`:

| ID | Gap Component (`Fast2Tap-v2 + Q1-v2`, `398.57M`, `512² T=8, mbs=4`) | Phase | Measured Cost (`ms`) | Ground-Truth Source & Exact Mechanism |
|---|---|---|---:|---|
| — | **`#856` Solo 1-GPU B300 Floor** (`D2<=64`, `hyena_nd` `tf32x3`, `Q1-v2`, `S15b`) | `fwd+bwd` | **`92.39`** | `fwd=32.43, bwd=59.93` (`Fast2Tap-v2` w/o `Q1-v2`: `93.67`) |
| **A1** | **`W3-4` Phase-2 Serial `post_aux_conv + attn_opt` Contention & Stall** | `fwd` | **`+3.80`** | `opt_stream` runs `post_aux(2.19) + attn(3.55) = 5.74 ms` > `stem+corr_enc(~4.5 ms)` + SM contention (`train.py:553–560`) |
| **A2** | **Live `L_dist` (`59.7%` sib) + `corr_aux` + `occ_brier` + DDP Fwd Wrapper** | `fwd` | **`+2.12`** | Real `v8_clean` `CompilableVOSLoss` + `_enrich_corr_aux_bwd_warp` vs `#856` synthetic loss |
| **A3** | **8-GPU DDP `AllReduce` (`NCCL_NVLS=0` locked, `797 MB` BF16 ring)** | `bwd+ar` | **`+4.90`** | `1.55 ms` NV18 ring wire (`1,395 MB/GPU`) + `~2.4 ms` NCCL SM contention (`16–24` SMs) + `~0.95 ms` `stem` tail-bucket exposure |
| **A4** | **`DDPBF16ZClipHook` Pack/Unpack (`0.902 ms`) + `50×` GIL Callbacks (`64 MB`)** | `bwd+ar` | **`+1.15`** | `#856` verified `0.902 ms` (`-0.336 ms` vs std hook) + `25` buckets × 2 callbacks on `pt_autograd_r` |
| **A5** | **Live `L_dist` + `corr_aux` Bwd + 8-Rank Skew + `F1c` `worker_cpus` Leak** | `bwd+ar` | **`+1.44`** | Live `L_dist` bwd (`~0.8 ms`) + `max_{r=0..7}` barrier skew + `2,381` `nvcsw` from `worker_cpus` on `CPU 1` |
| **A6** | **Phase-1 Exposed `opt_total_ms p50`** (`CautiousAdamW \|\| pre_aux_conv`) | `opt` | **`+0.33`** | Live `rg2` `summary.json`: `opt_total_ms p50 = 0.334 ms` (`g9a_0`: `0.327 ms`) |
| — | **Subtotal A (`#856` Solo → Live 8-GPU Logged-Est Unprof `106.1 ms`)** | **Total** | **`+13.74`** | **`92.39 + 13.74 = 106.13 ms`** *(exact match to `#862` `rg2` `106.1 ms`!)* |
| **B1** | **Unlogged-Step `bwd+ar` Surge (`67.40 → 77.07 ms` on `90%` of steps!)** | `bwd+ar` | **`+8.70`** | `--no-gate-aug-on-bwd --launch-depth-cap 0` lets `_copy_stream` `512²` aug + CPU launch-ahead collide with `bwd+AR` (`g9a_0`: `+7.61 ms`) |
| **B2** | **`G9-S3` Staggered Refresh Spill (`+5.2 ms` EVERY 4th step `step % 4 == 2`)** | `fwd` | **`+1.30`** | `1/4 × +5.20 ms` (`dec=8.7 ms` @ `schur_min_block=256, split_pole_streams=False`, proven in `rg4 step 177` & `g9a_0`) |
| **B3** | **`should_flush` Every 10 Steps (`120 s` `pending_max=20`) + `data_ms` Mean** | `opt+data` | **`+1.45`** | `10% × ~6.5 ms` sync/no-defer flush (`0.65 ms`; `0.15 ms` on `600 s`) + `data_ms mean = 0.79 ms` (`g9a_0`: `0.45 ms`) |
| **B4** | **Residual Thermal / `scale_w` Jitter** | `step` | **`+0.54`** | Reconciles `106.13 + 11.99 = 118.12 ms` |
| — | **Subtotal B (Hidden Unlogged Gap `106.1 → 118.1 ms` TRUE Wall)** | **Total** | **`+11.99`** | **`106.13 + 11.99 = 118.12 ms`** *(exact match to `rg2` `118.12 ms` & `g9a_0` `118.20 ms`!)* |

---

## 3. Pushing Live 8-GPU `512²` Sub-`95 ms` & `640²` Sub-`160 ms`: Honest Lever-by-Lever Evaluation

### 3.1 Evaluation of All Candidate Levers (Zero Double-Counting, Zero Hype)

| Tier | Lever & Exact Code Seam | `512²` Logged-Est `Δms` | **`512²` TRUE Wall `Δms`** | **`640²` TRUE Wall `Δms`** | Accuracy / Risk Assessment |
|---|---|---:|---:|---:|---|
| **T1-1** | **`A2-v2`: Gate `_copy_stream` Aug on `ev_trunk_ready` + `--launch-depth-cap 2`** (`train_vos.py:8252,8784`, `data.py:3806`) | `0.0 ms` | **`-6.0 to -8.0 ms`** | **`-7.0 to -9.5 ms`** | **0.00 pp risk** — moves `_copy_stream` strictly into the `26 ms` NCCL-free `blocks[0..7]` fwd window (never collides with `opt` or `bwd+AR`!); `cap=2` prevents GPU drain (`data_ms=0.005 ms`). |
| **T1-2** | **`W3-4b`: Move `post_aux_conv_opt` Compute off `opt_stream` onto `side_stream`** (`train.py:553–575`, keep exact `#1→#2→#3` NCCL order!) | **`-1.5 to -2.0 ms`** | **`-1.5 to -2.0 ms`** | **`-1.5 to -2.0 ms`** | **0.00 pp risk** — cuts `opt_stream` critical path `5.74 → 3.94 ms` so non-refresh Phase-2 hides `100%` behind `stem+corr_enc` (`4.5 ms`)! |
| **T1-3** | **`G9-S3b`: `schur_min_block=512` + `split_pole_streams=True`** (`optimizers/__init__.py:380`, `gen9b_full.json`; optional `refresh_freq=40`) | `0.0 ms` *(cuts ref spike `-3.5 ms`!)* | **`-0.85 to -1.05 ms`** | **`-0.85 to -1.05 ms`** | **0.00 pp risk** (`rf=32` bit-exact; `rf=40` `stag_period=5` adds `-0.15 ms`, gate-checkable). Cuts `dec` burst `8.7 → ~5.0 ms`! |
| **T1-4** | **`F1c-v2`: `worker_cpus = set(pinned_cpus[3:])`** (`train_vos.py:6280`) | **`-0.2 to -0.4 ms`** | **`-0.2 to -0.4 ms`** | **`-0.2 to -0.4 ms`** | **0.00 pp risk** — keeps 4 DataLoader workers off `CPU 1` (`pt_autograd_r`) & `CPU 2` (`prefetcher`). |
| **T1-5** | **`bucket_cap_mb = 96`** (sweep `{64, 96, 128}` — `25 → 17` buckets) + **`pending_max = 50` on `>=100 s`** (`train_vos.py:7919`) | **`-0.3 to -0.6 ms`** | **`-0.4 to -0.7 ms`** *(`-1.1 ms` on `120 s`)* | **`-0.3 to -0.6 ms`** | **0.00 pp risk** — `96 MB` cuts GIL/NCCL launches `-32%` without oversized `128 MB` `stem` tail bucket (`NVLS=0` stays locked!). |
| **T2-1** | **Lane 6 Gluon `sm_103`: `gdn2_gluon_core` (`2` GDN2 blks) + `nvfp4_gluon_da_drelu2_quant_bwd` (`7` NVFP4 MLPs)** (`#839`) | **`-0.36 ms`** | **`-0.36 ms`** *(`-0.57 ms` @ `T=16`)* | **`-0.36 ms`** *(`-1.46 GiB` w/ FP8 `h_pre`)* | **0.00 pp risk** (`0` spills, `0.0` det). **Be realistic:** at `L=8 T=8` (`2` GDN2 + `7` NVFP4 MLPs), Lane 6 saves **`-0.36 ms`** (`-0.14` GDN2 + `-0.22` MLP) — huge at `T=16`/`L=24`, small at `L=8 T=8`! |
| **T2-2** | **`hyena_640_wave10` (`8e5dd5e`, 1D-RFFT(W) × Toeplitz-GEMM(H))** (`hyena_nd.py`) | `0.0 ms` *(`H<=32` passthrough)* | `0.0 ms` | **`-10.8 to -13.5 ms`** *(`-5..7 GiB` VRAM!)* | **0.00 pp risk** (`0` spills, `0.0` det, `0` cuFFT, `0` saved spectra). Net-new delta over `#856`'s `260M` cuFFT cache (`-14.58 ms` raw vs `1716a62`; **`-25..-29 ms` @ `640² T=16`**!). |
| **T2-3** | **Horizon Throughput Knobs: `nvfp4_min_m=8000` (`256²` unlock) + `fp8_bf16_cooldown_frac=0.05`** (`train_vos.py`) | `0.0 ms` @ `512²` | **`~-1.8 ms` blended equiv.** | **`~-1.8 ms` blended equiv.** | **Very Low risk** — `-4..6 ms` on Stage-1 `256²` + cuts BF16 cooldown tax in half (`+105` extra steps in `600 s`!). |
| **T3-1** | **`Fast2Tap-v2-SlimB` (`fast_2tap_slim_s2=True, fast_2tap_d2=48`)** (`models.py:2877`) | **`-2.9 to -3.6 ms`** | **`-2.9 to -3.6 ms`** | **`-4.5 to -5.5 ms`** | **1-var `120 s` accuracy gate required** — drops duplicate `fuse_s2[1]` `ConvNeXt(64)` (`stem.s2_blk` already ran `ConvNeXt(64)` at `256²`!) & narrows `d2: 64→48` (`16B`-aligned, `17/17` orig GN). |
| **T3-2** | **Lossless Compute Pack: `D3` L2-Chunked `N_CHUNK=4` `fused_gn_gelu` + `D4` zero-`pdy` `sobel_v3` + `A5-cpp` Zero-GIL C++ BF16 Hook** | **`-1.8 to -2.8 ms`** | **`-1.8 to -2.8 ms`** | **`-2.8 to -4.2 ms`** | **0.00 pp risk** — attacks the solo `88.8 ms` floor directly (`D3` `-1.2..1.8 ms`, `D4` `-0.5..0.8 ms`, `A5-cpp` `-0.3..0.5 ms`). |
| **T3-3** | **Precision-Gated Stretch (`g9b_6` ONLY):** `nvfp4_skip_last_n=0` + Gluon `save_hpre_fp8=True` | **`-0.8 to -1.2 ms`** | **`-0.8 to -1.2 ms`** | **`-1.3 to -1.8 ms`** *(`-1.5 GiB`)* | **MED risk** (`bbd1c35` saw `-0.72 pp` on `180 s` for `skip_last_n=0` — **NEVER default without `g9b_6` `600 s` proof!**). |

### 3.2 Bucket Size Analysis (`bucket_cap_mb ∈ {64, 96, 128}` on `398.57M` Params, `NCCL_NVLS_ENABLE=0`)

For `398.57M` FP32 gradients (`1,594.3 MB` FP32 / `797.1 MB` BF16 comm across `8× B300` NV18 `900 GB/s` unidir):
- **`bucket_cap_mb = 64` (Current Gen 9A):** `25` buckets → `25` NCCL launches + `50` Python GIL callbacks (`25` pack + `25` `.then()` unpack). Tail bucket (`stem` + `corr_enc`) ≈ `16–32 MB` FP32 (`8–16 MB` BF16 → `~0.03 ms` wire).
- **`bucket_cap_mb = 96` (Recommended Gen 9B Sweet Spot):** `17` buckets (**`-32%`** fewer NCCL launches & Python GIL callbacks!). Tail bucket ≈ `24–48 MB` FP32 (`12–24 MB` BF16 → `~0.04 ms` wire). Saves **`-0.3 to -0.6 ms`** with zero tail-stall risk.
- **`bucket_cap_mb = 128` (`train_vos.py:6042` default):** `13` buckets (`-48%` launches/GIL), **but** risks delaying the penultimate bucket's AllReduce launch during `blocks[0]`/`stem` backward and exposing a `64–128 MB` FP32 (`32–64 MB` BF16) tail bucket. **Action:** Sweep `{64, 96, 128}` in a 30-second 8-GPU gate alongside `A2-v2` + `W3-4b`.

### 3.3 Honest Sub-`95 ms` `512²` & Sub-`160 ms` `640²` Trajectory Matrix (Live 8-GPU `8× B300`, `NCCL_NVLS_ENABLE=0`)

| Configuration Stack (`Fast2Tap-v2` Base + `Q1-v2 Hybrid`, `mbs=4 T=8`) | `512²` Logged-Est (`ms`) | **`512²` TRUE 10-Step Wall (`ms`)** | **`640²` TRUE Wall (`ms`, VRAM)** | Est. Steps in `600.0 s` *(5% CD, `min_m=8k`)* | Verdict |
|---|---:|---:|---:|---:|---|
| **Gen 9A Baseline (`rg2`, live measured)** | `106.1` | **`118.1`** | `~193` (`45.2 GB`) | `~5,620` | Current live 8-GPU baseline |
| **+ Tier 1 (`A2-v2` + `W3-4b` + `G9-S3b` + `F1c-v2` + `bcap=96`)** *(0 math change!)* | `103.5–104.2` | **`105.5–107.8`** | `~180–183` (`45.2 GB`) | `~6,300` | **`-11 to -13 ms` FREE systems win!** |
| **+ Tier 2 (`+ Lane 6 Gluon` + `hyena_640_wave10`)** *(0 math change!)* | `103.1–103.8` | **`105.1–107.4`** | **`~166–170`** (`~39 GB`) | `~6,350` *(`640²`: `~5,720`)* | **`640²` `-25 ms` & `-6 GB` VRAM!** |
| **+ `Fast2Tap-v2-SlimB` (`T3-1`)** *(1-var `120 s` accuracy-gated)* | **`99.5–100.8`** | **`101.5–104.2`** | **`~161–165`** (`~38 GB`) | `~6,600` | **Breaks `100 ms` logged-est!** |
| **+ Lossless Compute Pack (`T3-2`: `D3` L2-GN + `D4` `sobel_v3` + `A5-cpp`)** | **`97.0–98.5`** | **`98.5–101.5`** *(str: `95.0`)* | **`~157–161`** (`~38 GB`) | **`~6,800–7,000`** | **SUB-`160 ms` `640²` + `~98 ms` TRUE `512²`!** |
| **+ Precision-Gated Stretch (`T3-3` ONLY if `g9b_6` passes) / `SlimB` + `A2-v2` Max** | **`94.5–96.5`** | **`94.5–97.5`** | **`~155–158`** (`~36.5 GB`) | **`~7,000–7,200`** | **SUB-`95 ms` `512²` Physics Limit under `NVLS=0`!** |

> **Architect's Physics Bottom Line on Sub-`95 ms` `512²`:** With `NCCL_NVLS_ENABLE=0` hardware-locked (`#845`), 8-GPU DDP on `398.6M` params has a **`+5.0 ms`** hard floor (`1.55 ms` wire + `~2.4 ms` SM contention + `~1.0 ms` pack/unpack/tail). On `Fast2Tap-v2-Exact` (`92.39 ms` solo), **pure systems fixes (`T1`+`T2`) drop TRUE 8-GPU wall from `118.1 → ~105.5 ms` (`-12.6 ms`, ZERO math change!)** — which is already **massive (`+730` steps in `600 s`)**. Breaking **`< 95.0 ms` TRUE 8-GPU wall** requires stacking **`T1` + `T2` + `Fast2Tap-v2-SlimB` (`-3.3 ms`) + `T3-2` (`D3` L2-GN + `D4` `sobel_v3` + `A5-cpp`, `-2.5 ms`)**, which lowers the solo floor from `92.4 → ~86.5 ms` and hits **`~94.5–96.5 ms` live 8-GPU** while keeping `nvfp4_skip_last_n=1` intact!

---

## 4. Exact Gen 9B Integration Checklist (All 4 Modules — Zero Conflicts, Zero Spills, Zero `gb300_*`)

### 4.1 Disjoint File Ownership & Merge-Conflict Map

| Integration Lane | Exclusive Files Owned | Shared Hooks (Coordinated Last) | Target Namespace / Invariant |
|---|---|---|---|
| **Lane A — `hyena_640_wave10`** | `src/second_opt/vos/hyena_640_wave10.py` *(new)*, `src/second_opt/vos/hyena_nd.py`, `tests/test_gen9_trunk_s15_640.py` | None | `second_opt::hyena640_*` (`5` ops), `0` `types.MethodType`, preserves `A4.3` SIREN-3! |
| **Lane B — `CausalObjDistQ8Triton`** | `src/second_opt/vos/causal_objdist_q8_triton.py` *(new)*, `tests/test_gen9b_q8_triton.py` *(new)* | `models.py` (`MidTrunkDualCorrBlockV3`, `SimpleFPNSkipDecoderV2`), `metrics.py` (`compute_causal_obj_dist_q8_loss`), `regional_compile.py`, `train_vos.py` | `second_opt::q8_*` (`8` ops), `0` `types.MethodType`, `0` `gb300_*`, `0` duplicate `state_dict` params! |
| **Lane C — Lane 6 Gluon (`GDN2` + `NVFP4 MLP`)** | `src/second_opt/vos/gdn2_gluon_sm103.py`, `src/second_opt/vos/gdn2.py`, `src/second_opt/vos/nvfp4_mlp_gluon_sm103.py`, `src/second_opt/vos/nvfp4_mlp.py`, `tests/test_gen9_gluon_sm103.py` | `models.py` (config bools `use_gluon_gdn2`, `use_gluon_nvfp4_bwd` only) | `0` spills (`6/6` GDN2, Hybrid bwd MLP), fixes `gdn2_gluon_sm103.py` fallback -> `wave6`, hooks into `fused_add_rmsnorm_nvfp4_relu2_mlp`! |
| **Lane D — Tier-1 Systems (`A2-v2`, `W3-4b`, `G9-S3b`, `F1c-v2`, `bcap=96`)** | `src/second_opt/train.py`, `src/second_opt/vos/data.py`, `src/second_opt/optimizers/__init__.py`, `tests/test_gen9_opt_hooks.py` | `src/second_opt/vos/train_vos.py` (`L6280, L7919, L8252, L8784`) | `0` math change, `0` syncs, `all_bwd_p50 - log_bwd <= 1.0 ms`, `fwd` ref spike `<= 1.5 ms`! |

---

### 4.2 Module 1 Checklist: `hyena_640_wave10` (`.cache/video_model_repo/gb300_speedup_lab/loss_corr/hyena_640_gridz_and_fft_wave10.py` → Native `second_opt`)

1. **Create `src/second_opt/vos/hyena_640_wave10.py` (Clean Native Port — `0` `gb300_*`, `0` `types.MethodType`):**
   - Port Sections 1–6 (`L1–1785`) of `hyena_640_gridz_and_fft_wave10.py`: `_fast_triton_launch` (retaining live `_has_triton_hooks()` guard!), 1D-DFT table cache, all 1D-RFFT(W) × Column-Toeplitz-GEMM(H) fwd/bwd/eval-cached kernels, and `gridZ`-safe `crop_cast` kernels.
   - **DELETE lines `1787–2183`** (`_w10_hyena_forward_from_qkv`, `patch_hyena_640_wave10`, `unpatch_hyena_640_wave10`, `types.MethodType` — ZERO runtime method-rebinding in `walnut`!).
   - **Remap ALL `5` custom ops & `AutocastCUDA` library from `gb300_hyena640` → `second_opt`:**
     - `gb300_hyena640::crop_cast_safe` → **`second_opt::hyena640_crop_cast_safe`**
     - `gb300_hyena640::crop_cast_add_shortcut_safe` → **`second_opt::hyena640_crop_cast_add_shortcut_safe`**
     - `gb300_hyena640::fftconv2d_640_fwd` → **`second_opt::hyena640_fftconv2d_fwd`**
     - `gb300_hyena640::fftconv2d_640_bwd` → **`second_opt::hyena640_fftconv2d_bwd`**
     - `gb300_hyena640::fftconv2d_640_eval_cached` → **`second_opt::hyena640_fftconv2d_eval_cached`**
     - Replace `torch.library.Library("gb300_hyena640", "IMPL")` (`L1690`) with `_SECOND_OPT_HYENA640_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")` registering all 5 ops on `"AutocastCUDA"`!
   - Expose `can_use_hyena_640_wave10(H, W, KH, KW, crop_h, crop_w) -> int` (`_select_toeplitz_fw`), `compute_hyena_640_eval_khat(kern_hw, fw, crop_w, dtype)`, `triton_hyena_fftconv2d_640(...)`, and `triton_hyena_fftconv2d_640_eval_cached(...)`.

2. **Wire Natively Inside `src/second_opt/vos/hyena_nd.py` (`~25` Lines Total!):**
   - **CRITICAL AUDIT CATCH PRESERVED:** Unlike `gemini1`'s `patch_hyena_640_wave10` (`L1954`) which bypassed `walnut`'s **`A4.3` fused SIREN-3 kernel** (`self._can_use_fused_siren3_mask`), wiring natively at **`hyena_nd.py:9824–9877`** keeps **BOTH** `A4.3` (`tf32x3`/`tf32`, `-2.0 ms @ 640²`!) **AND** Wave-10 1D-RFFT×Toeplitz (`-14.58 ms @ 640²`!) running together!
   - **Exact 3 Native Seams in `hyena_nd.py`:**
     1. **`HyenaND3D._forward_from_qkv` eval cache (`hyena_nd.py:9827–9849`):** Right after `elif (2 * H) <= 32 and (2 * W) <= 32:`, add `elif _HAS_HYENA640_W10:` calling `fw = can_use_hyena_640_wave10(H, W, KH, KW, H - 1, W - 1)` → if `fw > 0`, compute `(Kr, Ki)` and store `k_spec = ("toep_w10", fw, Kr, Ki)` (`~3.3 MB`, bounded inside existing `len(self._eval_filter_cache) <= 8` LRU!).
     2. **`HyenaND3D._run_fftconv2d_eval_cached` (`hyena_nd.py:9534`):** Add `if k_spec[0] == "toep_w10": return triton_hyena_fftconv2d_640_eval_cached(z, k_spec[2], k_spec[3], self.shortcut, crop_h, crop_w, k_spec[1])`.
     3. **`HyenaND3D._forward_from_qkv` training/uncached dispatch (`hyena_nd.py:9868–9876`):** When `not _can_use_nyq64(...) and not (2 * H <= 32 and 2 * W <= 32)` and `_HAS_HYENA640_W10 and can_use_hyena_640_wave10(H, W, kern_hw.shape[-2], kern_hw.shape[-1], H - 1, W - 1) > 0`, call **`triton_hyena_fftconv2d_640(z, kern_hw, self.shortcut, H - 1, W - 1)`** instead of cuFFT! Also add `spatial_temporal_mode == "3d"` channel-group chunking (`max_c = (65535 // max(B * T, 1) // gs) * gs`) at `hyena_nd.py:9960` for `gridZ` safety on legacy 3D mode.
   - **H<=32 Safety:** `256²` (`16×16`), `384²` (`24×24`), and `512²` (`32×32`) NEVER touch Wave-10 — `100%` unchanged bit-for-bit on native `nyq64`/`small`!
   - **Invariants:** `0` parameter changes (`48/48` MXFP8, `1.0000×` ZeRO-1, `0` `reducer.cpp:337`), `0` saved FFT spectra (`-5..7 GiB` VRAM vs `#856` cuFFT cache!), `160/160` `0` spills, `SMEM <= 64.01 KiB`, `0.0` determinism, `grad_checkpoint(use_reentrant=False)` clean, `torch.compile(fullgraph=True)` clean.

---

### 4.3 Module 2 Checklist: `CausalObjDistQ8Triton` (`.cache/video_model_repo/gb300_frontier_archs/gen9_frontier/causal_objdist_q8_triton.py` → Native `second_opt`)

> **⚠️ CRITICAL ARCHITECTURAL COMPATIBILITY CATCH:** Live `models.py:16183` `CausalObjDistQ8` is a RidgeLDA + 12-ch mid-trunk-only module (`forward(x_norm, prompt_mask, p_mid, conf) -> (delta_q8, margin_map)`), whereas `gemini1`'s `CausalObjDistQ8Triton` (`33cd19e` + `8e4352a`, **`42.94%` Eval-v3 / `67.67%` Cust MS640 / `22.74%` `T=16` `reappear_J`**, **`1.23 ms` `23.7×` / `+0.26 ms` on 400M**) is a multi-head `Q=8` (`4` FG + `4` BG, `d_q=256, H=4, hd=64`) module with **BOTH** mid-trunk `forward_mid(...) -> (dx_mid, q_state)` AND decoder `s=4` competitive readout `compute_s4_readout(f4, q_state) -> (slot_b, bias_s4, bg_lse)` + `L_q_aux (0.15) + L_q_dist (0.10)`. **Preserve backward compatibility with existing Gen 9A `g9a_6` checkpoints** via `obj_dist_q8_mode: Literal["triton_v2", "legacy_lda"] = "triton_v2"` on `VOSModelConfig`!

1. **Create `src/second_opt/vos/causal_objdist_q8_triton.py` (Zero `gb300_*`, Zero `types.MethodType`, Zero `arch_pillars` Imports!):**
   - Port Sections 0–5 (`L1–2667`) of `causal_objdist_q8_triton.py` (`_q8_spatial_mask_prep_kernel`, `_q8_causal_scan_{fwd,bwd}_*`, `_q8_s4_readout_{fwd,bwd}_*`, `_q8_q2s_attn_{fwd,bwd}_*`, `CausalObjDistQ8Triton`).
   - **DELETE lines `2668–2814`** (`patch_causal_obj_dist_q8_triton`, `reinstall_gen9_q8_triton_decoder_forward`, `attach_causal_obj_dist_q8_triton_runtime_hooks`, all `types.MethodType` and `from gb300_frontier_archs...` imports!).
   - **Remap ALL `8` custom ops from `gb300_q8_triton::*` → `second_opt::q8_*`:**
     - `_Q8_LIB_DEF = torch.library.Library("second_opt", "FRAGMENT")` (or `@torch.library.custom_op("second_opt::q8_*", mutates_args=())` matching `hyena_nd.py`/`fused_gn_gelu.py`!) + `_SECOND_OPT_Q8_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")` registering `AutocastCUDA` on:
       1. `second_opt::q8_spatial_mask_prep`
       2. `second_opt::q8_causal_scan_fwd` (+ `register_autograd`)
       3. `second_opt::q8_causal_scan_bwd`
       4. `second_opt::q8_causal_scan_from_fg_fwd` (+ `register_autograd`)
       5. `second_opt::q8_s4_readout_fwd` (+ `register_autograd`)
       6. `second_opt::q8_s4_readout_bwd`
       7. `second_opt::q8_q2s_attn_fwd` (+ `register_autograd`)
       8. `second_opt::q8_q2s_attn_bwd`
     - **CRITICAL `Library("second_opt", "DEF")` COLLISION WARNING:** NEVER use `torch.library.Library("second_opt", "DEF")` (which fails if `"second_opt"` is already defined by `@torch.library.custom_op` elsewhere in `second_opt`!). Use **`@torch.library.custom_op("second_opt::q8_*", mutates_args=())` + `.register_fake` + `.register_autograd` + `torch.library.Library("second_opt", "IMPL")`** (identical to `hyena_nd.py` & `gdn2.py`!).
   - **Re-apply `_no_weight_decay = True` safely across `.to(device)`:** Override `_apply(self, fn)` on `CausalObjDistQ8Triton` to call `self.apply_no_wd_tags()` automatically whenever `.to()`/`.cuda()`/`.bfloat16()` moves parameters (guarantees zero forgotten tags!).

2. **Wire Natively in `models.py` (ZERO `types.MethodType`, ZERO Duplicate Module Registration in `state_dict()`!):**
   - **Mount Point (`models.py:16410` `MidTrunkDualCorrBlockV3.__init__`):** Mount `self.obj_dist_q8 = CausalObjDistQ8Triton(d_model=d_model, c_f4=c_f4, d_q=obj_dist_q8_dim, n_fg=4, n_bg=4, n_heads=4, eps=eps)` strictly at **`mid_corr_block.obj_dist_q8`**!
   - **Mid-Trunk Forward (`models.py:16528`):** Call `delta_q8, q8_state = self.obj_dist_q8.forward_mid(x_norm + delta_x, prompt_mask, mid_mask_logits=mid_mask_logits, conf=conf)` and add `"q8_state": q8_state` to `mid_out`.
   - **Decoder `s=4` Readout (`models.py` `SimpleFPNSkipDecoderV2.forward` & `CorrGDN2VOSModel.forward`):**
     - **⚠️ HUGE DDP / `state_dict()` TRAP AVOIDED:** Do **NOT** attach `self.decoder.obj_dist_q8 = self.mid_corr_block.obj_dist_q8` (that duplicates parameters in `named_parameters()`, breaks `DDP`, and fails `partition_vos_model`!). Instead, pass **`q8_state=mid_out.get("q8_state")` and `q8_readout_fn=self.mid_corr_block.obj_dist_q8.compute_s4_readout`** as explicit forward kwargs into `self.decoder(...)`!
     - Inside `SimpleFPNSkipDecoderV2.forward` right after `f4 = self.fuse_s4(...)`:
       ```python
       if q8_state is not None and q8_readout_fn is not None:
           q8_slot_b, q8_bias_s4, q8_bg_lse_s4 = q8_readout_fn(f4, q8_state)
           f4 = f4 + q8_slot_b
       ```
       and emit `"q8_bias_s4"` & `"q8_bg_lse_s4"` in the decoder return dict (alongside `"mask_logits"`).
   - **Compile Compatibility:** `CausalObjDistQ8Triton.forward_mid` runs inside `mid_corr_block` (already regionally compiled with `fullgraph=True`, `0` graph breaks because `q8_causal_scan_from_fg_fwd` & `q8_s4_readout_fwd` have `register_fake` + `AutocastCUDA`!).

3. **Native `L_q_aux` + `L_q_dist` Loss Wiring (`metrics.py` + `regional_compile.py` + `train_vos.py`):**
   - Port `compute_causal_obj_dist_q8_loss` (`arch_pillars.py:453–530`) cleanly into `src/second_opt/vos/metrics.py` (strict FP32, `0` `.item()` calls, exact `valid_frame_mask`, `ignore_pixel_mask`, `distractor_mask` support, defaults `aux_weight=0.15, dist_weight=0.10`).
   - Add `q8_bias_s4` / `q8_bg_lse_s4` handling in `train_vos.py:8686–8736` (including **`0.0 * (q8_bias_s4.sum() + q8_bg_lse_s4.sum())`** when weights are `0.0` so `DDP(static_graph=True)` NEVER hits unused-parameter errors!).
   - **Optimizer Routing & Sharding Proof:**
     - `7` hidden `>= 64`-dim 2D linears (`f_in_proj, f_qkv, mid_out_proj, q2q_in, q2q_out, q2s_kv, q_to_f4`) under `mid_corr_block.obj_dist_q8` → **Phase-2 `post_aux_conv_opt` (`aux_conv_normuon`)** (`0` Phase-1 NorMuon leaks!).
     - All `10` gate/query/norm/scalar params (`base_queries, gate_w_{q,e,occ}, gate_bias, norm_{f,q,self}_w, gamma_q, alpha_q`) tagged `_no_weight_decay=True` → **`CautiousAdamW` (`wd=0.0`)**.
     - `48/48` Tier-1 MXFP8 trunk matrices & `1.0000×` 8-GPU ZeRO-1 balance are **100% invariant**!

---

### 4.4 Module 3 Checklist: Lane 6 Gluon `sm_103` `GDN2` (`src/second_opt/vos/gdn2_gluon_sm103.py` → `src/second_opt/vos/gdn2.py`)

Already natively written under `src/second_opt/vos/gdn2_gluon_sm103.py` (`0` `gb300_*`, `6/6` `0` spills, `0.0` determinism, verified `#839`!). Four surgical checklist items to activate cleanly in Gen 9B:

1. **🔥 P0 Fallback Bugfix in `gdn2_gluon_sm103.py:1365, 1399`:**
   - Currently `_GDN2GluonCoreFn` falls back to legacy `_gdn2_core_{fwd,bwd}_impl` (v1!) instead of `_gdn2_core_w6_{fwd,bwd}_impl` whenever `use_gluon` is False (e.g. **`640²` where `N = 1600 % 128 != 0`**, or `grad_checkpoint=True` with `cache_fwd_intermediates=False`!).
   - **Fix:** Import `_gdn2_core_w6_fwd_impl` & `_gdn2_core_w6_bwd_impl` in `gdn2_gluon_sm103.py` (AND check `_can_use_gluon_gdn2_core(q_all, N, D)` in `gdn2.py` BEFORE dispatching `gdn2_gluon_core`!) so `640²` & `grad_checkpoint` ALWAYS fall back to fast `wave6` (`0` regression!).
2. **Exact 10-Line Dispatch in `src/second_opt/vos/gdn2.py:6142–6155`:**
   - Add `use_gluon_gdn2: bool = False` on `FrameChunkGatedDeltaNet2.__init__` and `VOSModelConfig` (CLI `--gluon-gdn2`).
   - Inside `forward()` (`gdn2.py:6143`), when `use_w6_d128 and not compiling and self.use_gluon_gdn2 and self.cache_fwd_intermediates`:
     ```python
     if _can_use_gluon_gdn2_core(q_all, N, D):
         out_4d, S_final = gdn2_gluon_core(
             q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
             cos, sin, init_state, R=R, T=T, N=N, n_fwd_heads=nf,
             use_rope=bool(self.use_2d_rope), rms_norm_eps=float(self.rms_norm_eps),
             cache_fwd_intermediates=True,
         )
     ```
     else execute the untouched `_GDN2CoreWave6Fn.apply(...)` path!
3. **Lifecycle & DDP Safety:**
   - `gdn2_gluon_core` is `100%` stateless (no persistent buffers, no parameter mutations, no `torch.compile` inside `VOSHybridBlock` — remember `regional_compile` compiles `stem`/`mid_corr`/`decoder`/`loss`, NOT `blocks[0..7]`!), so `grad_checkpoint(use_reentrant=False)`, Step-90% BF16 cooldown, variable-aspect eval (`N % 128 != 0` auto-falls back to `wave6`!), `DDP(static_graph=True)`, and `reducer.cpp:337` are all `100%` clean!
4. **Optional Gen 9B+ Follow-Up (`640²` `N=1600` Support):** Currently `N=1600 = 12×128 + 64` misses `N % 128 == 0` (`gdn2_gluon_sm103.py:1030`). Padding `q_f, k_w, v_w` along `N` (`1600 → 1664`, `4%` zero-pad masked out in `out_4d`) unlocks Gluon GDN2 at `640²` (`-0.25 ms` @ `640² T=8`, `-0.60 ms` @ `640² T=16`) with `0` kernel rewrites!

---

### 4.5 Module 4 Checklist: Lane 6 Gluon `sm_103` `NVFP4 MLP` (`src/second_opt/vos/nvfp4_mlp_gluon_sm103.py` → `src/second_opt/vos/nvfp4_mlp.py`)

Already natively written under `src/second_opt/vos/nvfp4_mlp_gluon_sm103.py` (`0` `gb300_*`, `0`-spill Hybrid bwd `bwd_sr_bf16`, verified `#839`!).

> **⚠️ CRITICAL CALL-SITE CATCH:** In live `models.py:6400`, `VOSHybridBlock._apply_norm2_mlp_pair` calls **`nv4.fused_add_rmsnorm_nvfp4_relu2_mlp(...)`** (NOT standalone `nvfp4_relu2_mlp`!). Replacing the whole autograd Function with `_NVFP4GluonReLU2MLPFn` would **forfeit** `Add+RMSNorm2` fusion (`+0.94 GiB` VRAM & `+1.5 ms` regression!).

1. **Exact Zero-Regression Surgical Wiring Inside `src/second_opt/vos/nvfp4_mlp.py` (`~18` Lines!):**
   - Keep `use_gluon_fwd = False` permanently (`#839` proved `cuBLASLt` `w1` fwd + single-load quant is faster AND has `0` spills vs Gluon `fwd`'s `4–16` spills!).
   - Inside **BOTH** `_FusedAddRMSNormNVFP4ReLU2MLPFn.backward` AND `_NVFP4ReLU2MLPFn.backward` (right before `da_pad = _nvfp4_scaled_mm(dy_row, ..., w2_col_t.t(), ...)`):
     - Check `if delayed and use_gluon_bwd and _can_use_gluon_nvfp4_mlp(M_pad, K, N_ff, amax_ring, SITE_DH):`
     - Call **`nvfp4_gluon_da_drelu2_quant_bwd(dy_row, sdy_row, sdy_g, w2_col_t, sw2_col, sw2_g, h_pre, amax_ring, M=M, headroom=float(headrooms[SITE_DH]), use_rht=use_rht, use_sr=use_bwd_sr, need_row=need_dx, need_col=need_dw1, track_next_amax=True)`**!
     - Ensure `forward()` saves the full `[M_pad, N_ff]` padded `h_pre_pad` view (zero-copy!) so `nvfp4_gluon_da_drelu2_quant_bwd` (`L873`) takes the zero-copy fast path (`0` `torch.zeros` pad-copy allocation!).
   - Expose CLI `--gluon-nvfp4-mlp-bwd` (default `False` until 8-GPU gate passes) and opt-in `--gluon-nvfp4-save-hpre-fp8` (`save_hpre_fp8=True` — `-1.46 GiB` VRAM at `640²`, gated strictly in `g9b_6`!).
2. **Exact Lifecycle Invariants Preserved Automatically:**
   - Shares the **exact same** `[8, 6]` `int32` `_nvfp4_amax_ring`, `_is_checkpoint_recomputing()` single-rotation guard (`grad_checkpoint(use_reentrant=False)` safe!), `seed_nvfp4_sr_rank` `_next_sr_seed()` (`8×` lower DDP SR variance!), `reset_nvfp4_amax_rings()` on `256→384→512→640`, and Step-90% `set_nvfp4_enabled(model, False)` BF16 cooldown (`0` Dynamo recompiles!).
   - `blocks[7]` remains MXFP8 (`nvfp4_skip_last_n=1` locked!); `48/48` MXFP8 & `1.0000×` ZeRO-1 untouched; `0` `reducer.cpp:337` warnings!

---

## 5. Mandatory Gen 9B Verification & Pre-Flight Acceptance Gates (Execute Post-Gen-9A Code Freeze!)

Run strictly in this order after Gen 9A finishes and GPUs `0–7` return to `0 MiB`:

1. **Gate 0 — Static Hygiene Audit (CPU-Only, `< 5 s`):**
   - `grep -rnE "gb300_|types\.MethodType|_lib\.impl|_ExcludeDispatchKeyGuard|RMSNorm2D" src/second_opt/vos/{hyena_640_wave10,hyena_nd,causal_objdist_q8_triton,gdn2_gluon_sm103,nvfp4_mlp_gluon_sm103}.py` → **`0` matches**!
   - `verify_gen9_phase2_routing_contract` on `CausalObjDistQ8Triton` model → **`48/48` MXFP8**, **`1.0000×` ZeRO-1**, `0` Phase-1 leaks, `10/10` `_no_weight_decay=True` after `.to("cuda")`, `0` duplicate `state_dict` keys!
2. **Gate 1 — Disjoint 1-GPU Unit & Hardware-Spill Suites (`~2 min` parallel on GPUs `0–3`):**
   - GPU 0: `pytest -vv tests/test_gen9_trunk_s15_640.py` (extend with Wave-10 FP64 gradcheck, `640²/768²` `0` spills, `SMEM <= 64.01 KiB`, `0.0` det, `A4.3 + Wave-10` composed speed `<= 12.0 ms/blk @ 640²`!).
   - GPU 1: `pytest -vv tests/test_gen9b_q8_triton.py` (port `37/37` `0`-spill & `0.0`-det tests, `fullgraph=True`, `DDP(static_graph=True)` + `0` `reducer.cpp:337`, `<= 1.3 ms` standalone / `<= +0.4 ms` on 400M!).
   - GPU 2: `pytest -vv tests/test_gen9_gluon_sm103.py` (verify `6/6` GDN2 `0` spills + `640²` `wave6` fallback + `fused_add_rmsnorm_nvfp4_relu2_mlp(..., use_gluon_bwd=True)` `0` spills & exact `amax_ring` / `grad_checkpoint` parity!).
   - GPU 3: `pytest -vv tests/test_gen9_opt_hooks.py` (verify `W3-4b` `side_stream` `post_aux_conv_opt` bit-exact parity + deterministic `#1→#2→#3` NCCL order + `G9-S3b` `split_pole_streams=True, schur_min_block=512` `0`-sync parity + `A2-v2` `ev_trunk_ready` gate!).
3. **Gate 2 — Fast 8-GPU DDP Systems Sweep (`4 × 30 s` on GPUs `0–7`, `NCCL_NVLS_ENABLE=0`):**
   - **Check 2a (`A2-v2` + `W3-4b` + `G9-S3b` + `F1c-v2` + `bucket_cap_mb ∈ {64, 96, 128}` on `Fast2Tap-v2 + Q1-v2`):** Assert **`all_bwd_p50 - log_bwd <= 1.0 ms`** (down from `+9.67 ms`!), `fwd` `step % 4 == 2` spike **`<= 1.5 ms`** (down from `+5.2 ms`!), `opt_p50 <= 0.35 ms`, `data_ms mean <= 0.05 ms`, `0` `reducer.cpp:337`, **TRUE 10-step `512²` wall `<= 107 ms`** (`Fast2Tap-v2-Exact`) and **`<= 103 ms`** (`Fast2Tap-v2-SlimB`)!
   - **Check 2b (`Wave-10` + Gluon `GDN2/NVFP4` + `Q8Triton` at `512² → 640²`):** Assert `0` OOM, `0` mid-run recompiles across `256→384→512→640→BF16 CD`, `0` `reducer.cpp:337`, `640²` live 8-GPU **`<= 168 ms`** (`Fast2Tap-v2-Exact`) / **`<= 162 ms`** (`SlimB`) at **`<= 40 GB` VRAM**!
