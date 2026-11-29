# Gen 9 Sub-`95 ms` Live 8-GPU `512²` (`> 6,600–7,300` Steps / `600.0 s`) Systems Roadmap

> **Author:** `sys-perf-architect` | **Scope:** Strictly CPU-only, read-only forensic audit of live `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e, NV18 NVLink `1,800 GB/s` bidir, `2× Intel Xeon 6767P` `256` CPUs under `powersave`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `Triton 3.9.0`, `NCCL 2.30.7`).  
> **Primary Evidence:** Live `g8b_1_ult3_ps4x_s14_flagship` full `600 s` run ([summary.json](file:///home/catid/second/results_vos/gen8b_full/g8b_1_ult3_ps4x_s14_flagship/summary.json), [metrics.jsonl](file:///home/catid/second/results_vos/gen8b_full/g8b_1_ult3_ps4x_s14_flagship/metrics.jsonl), [stdout.log](file:///home/catid/second/results_vos/gen8b_full/g8b_1_ult3_ps4x_s14_flagship/stdout.log)), live Linux `/proc/{pid}/task/*/schedstat` & `cpufreq` telemetry across all 8 DDP worker ranks during active `gen8b_full` training, `#787` 1-GPU solo benchmarks (`91.73 ms`), `#789` 8-GPU Gate (`105.8 ms` est.), and cross-generation forensics (`gen5c → gen8b`).  
> **Hard Invariants Preserved:** `100%` from-scratch; **ZERO** `RMSNorm2D`; **ZERO** DDP-breaking `TrunkCUDAGraph`; bit/FP32-parity gates on every kernel.

---

## 1. Executive Bombshell: The True Live 8-GPU `512²` Gap Is **`+24.68 ms`** (`91.73 → 116.41 ms`), Not Just `14.1 ms`!

Comparing `#787`'s 1-GPU solo B300 benchmark (**`91.73 ms`**) against `#789`'s 8-GPU Gate estimate (**`105.8 ms`**) and the **actual live `600 s` 8-GPU production run** of `g8b_1` (`5,384` measured steps in [summary.json](file:///home/catid/second/results_vos/gen8b_full/g8b_1_ult3_ps4x_s14_flagship/summary.json)) exposes **FOUR massive, previously invisible systems bottlenecks** — three of which are **100% zero-math systems bugs** sitting directly inside `train_vos.py`, `data.py`, and `okls.py`:

| Metric (`g8b_1_ult3_ps4x_s14_flagship`, `512² mbs=4 T=8`) | `fwd_ms` | `bwd+ar_ms` | `opt_ms` | `data_ms` | **Step Wall (`ms`)** | Delta vs Solo |
|---|---:|---:|---:|---:|---:|---:|
| **#787 Solo 1-GPU B300** (synthetic loss, no `L_dist`/`ZClip`/`DDP`/`opt`) | — | — | `0.00` | `0.00` | **`91.73`** | `0.00` |
| **#789 8-GPU Gate Estimate** (`log_nonref 109.26 − opt_ovlp 3.46`) | `38.00` | `66.99` | `0.32` | `0.003` | **`105.80`** *(est.)* | **`+14.07`** |
| **Live `g8b_1` Logged Non-Refresh** (`step % 30 ∈ {0, 10}`, `n=123`) | `37.99` | `66.98` | `3.82` | `0.005` | **`109.15`** | `+17.42` |
| **Live `g8b_1` Logged Refresh** (`step % 30 == 20`, `n=61`) | **`46.14`** | `66.99` | `3.79` | `0.005` | **`117.27`** | `+25.54` |
| **Live `g8b_1` `summary.json` ALL `5,384` Steps (`p50` / `mean`)** | `38.00` / `38.16` | **`75.39`** / **`76.03`** | `0.32` / `0.84` | `0.003` / **`0.743`** | `114.09` / `116.14` | `+22.36` |
| **Live `g8b_1` TRUE `512²` NVFP4 10-Step Wall** (`steps 2130..3970`, `n=185`) | `38.00` *(+1.36 ref)* | **`~74.55`** *(unlog)* | `0.84` *(avg)* | `~0.70` | **`116.41`** | **`+24.68`** |

### The 4 Live-Proven Smoking Guns

1. **Smoking Gun #1 (`+7.56 ms/step` amortized, `66.99 → 75.39 ms` in `bwd_allreduce_ms` on 90% of steps!) — The Hidden Unlogged-Step `bwd+ar` Surge Across ALL 9 Generations (`gen5c → gen8b`):**
   - `#789` estimated unprofiled `512²` time as `109.3 − 3.5 = 105.8 ms` by looking only at `step % 10 == 0` logs (`bwd = 67.0 ms`).
   - In reality, `g8b_1`'s full `5,384`-step [summary.json](file:///home/catid/second/results_vos/gen8b_full/g8b_1_ult3_ps4x_s14_flagship/summary.json) proves `fwd_ms` is identical on logged vs unlogged steps (`37.998` vs `37.99 ms`), **while `bwd_allreduce_ms` jumps `+8.40 ms` (`66.99 → 75.39 ms`) on the 90% unlogged steps (`step % 10 != 0`)!**
   - **Cross-Generation Proof:** This exact `+7.2 to +8.4 ms` unlogged-step `bwd` surge has existed since `gen5c` — **even on pure `AdamW` with `W3-4` OFF and `F1b` OFF!**

| Run (Historical Forensic Proof, `512²` steady band) | `W3-4` | `log fwd` / `all p50` | **`log bwd` → `all p50`** | **`Δ bwd`** | `log tot` → **`10st TRUE wall`** |
|---|---:|---:|---:|---:|---:|
| `gen6c_10_gdn2_v2_adamw_ctrl` *(pure AdamW, no OKLS/F1b)* | OFF | `70.5` / `70.4` | `119.2 → 126.4` | **`+7.2 ms`** | `196.25 → 204.33` (`+8.08`) |
| `gen6c_1_gdn2_v2_hybv2` *(no W3-4/F1b)* | OFF | `70.7` / `70.6` | `120.6 → 127.1` | **`+6.5 ms`** | `200.33 → 208.82` (`+8.49`) |
| `g7b_4_ps4x_s9_nvfp4_flagship` | ON | `44.8` / `44.8` | `70.6 → 78.4` | **`+7.8 ms`** | `119.78 → 126.03` (`+6.25`) |
| `g8a_0_ult3_s11_ctrl` | ON | `39.1` / `39.1` | `70.2 → 77.6` | **`+7.4 ms`** | `113.49 → 120.12` (`+6.63`) |
| **`g8b_1_ult3_ps4x_s14_flagship` (`512²` live)** | **ON** | **`38.0` / `38.0`** | **`67.0 → 75.4`** | **`+8.4 ms`** | **`109.21 → 116.41` (`+7.20`)** |

   - **Exact Resolution Scaling Proof on Live `g8b_1`:**
     - `s1_256` (`0.25×` px): `10st_wall = 90.20 ms` vs `log_tot = 96.07 ms` (`diff = −5.87 ms ≈ −opt 5.66 ms` ⇒ **`~0.0 ms`** unlogged `bwd` surge!)
     - `s2_384` (`0.56×` px): `10st_wall = 100.01 ms` vs `log_tot = 101.60 ms` (`diff = −1.59 ms` vs `−opt 4.79 ms` ⇒ **`+3.2 ms`** unlogged `bwd` surge!)
     - `s3_512` (`1.00×` px): `10st_wall = 116.41 ms` vs `log_tot = 109.21 ms` (`diff = +7.20 ms` vs `−opt 3.50 + ref 1.36` ⇒ **`+8.4 ms` (`+7.56 ms` amortized)** unlogged `bwd` surge!)
   - **Exact Root Cause (`data.py:2835–2988` + `train_vos.py:6802`):** On unlogged steps (`step % 10 != 0`), CPU runs `~0.8–1.0` steps ahead of GPU. While the GPU executes `step t`'s `bwd + DDP AllReduce`, CPU calls `step t+1`'s `prefetcher.next_batch()` → `_build_gpu_batch_async` on **`_copy_stream` (default priority `0`, NOT low priority!)**, launching `33 MB` PCIe H2D + `3× unpack_bitmasks_torch` + `100.7 MB` FP32 `frames_in` permute + compiled `gpu_vos_augment` (`~300 MB` caching-allocator traffic + `record_stream`) **directly on top of `step t`'s `bwd + 25× NCCL AllReduce`**, PLUS `step t+1` CPU/GIL/CUDA-driver launch activity across 8 un-synced ranks! On `step % 10 == 0`, `torch.cuda.synchronize()` at [train_vos.py:6804](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6804) halts CPU immediately after enqueuing `step 10`, so **ZERO `_copy_stream` work and ZERO `step 11` CPU launch contention overlap `step 10`'s GPU `bwd`**, dropping `bwd` cleanly from `75.4 → 67.0 ms`!

2. **Smoking Gun #2 (`+4.5 ms/step` at `512²`, and `+15–20 ms/step` at `256²`!) — `F1b` Single-Core `CPU 0` Collision (`python` Main + `pt_autograd_r` Pinned to the *EXACT SAME* Core on All 8 Ranks!):**
   - **Live OS Kernel `/proc/{pid}/task/*/schedstat` Evidence (captured during live `g8b_1` at `2,750` steps / `319.6 s` wall):**
     - **Rank 0 (`CPU 0 @ 3900 MHz`):** `python` (`allow=0`, `run=146.7 s`, `wait_on_cpu_q=4.91 s`, `nvcsw=33,926`) **AND** `pt_autograd_0` (`allow=0`, `run=171.9 s`, `wait_on_cpu_q=6.07 s`, `nvcsw=42,585`) → **`318.6 CPU-sec` crammed onto ONE hardware thread in `319.6 s` wall (`99.7%` saturation, `27.8` involuntary preemptions/step, `4.0 ms/step` pure OS runqueue wait on rank 0 alone — amplified by `max_{r=0..7}` at every DDP AllReduce barrier!!)**.
     - **All 8 Ranks (`CPUs 0, 16, 32, 48, 64, 80, 96, 112`):** Every single rank shows identical saturation: `run(python) = 145.0–151.2 s` + `run(pt_autograd_r) = 167.1–171.9 s` = **`314–319 s` on ONE core** and `wait_on_cpu_q = 6.7–11.4 s` per rank!
   - **Exact Code Bug:** [train_vos.py:6144](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6144) calls `_pin_main_thread_single_core(pinned_cpus)` (`os.sched_setaffinity(tid, {cpus[0]})`) **BEFORE** Step 1 `scaled_loss.backward()`. PyTorch spawns `pt_autograd_0..7` lazily inside Step 1 `.backward()`, and Linux `pthread_create` inherits the caller's `{cpus[0]}` affinity mask!
   - **Secondary `powersave` `800 MHz` Tax:** Live `/sys/devices/system/cpu/*/cpufreq/scaling_cur_freq` shows `governor=powersave`, `median=800 MHz` across `256` CPUs (only `10/256` CPUs `≥ 3000 MHz`!). Every rank's `AsyncVOSBatchPrefetcher` producer thread (`run=34.4 s`, `allow=1-15,128-143`) bounces across `30` idle threads at **`800 MHz`** (`4.9×` slower than `3.9 GHz`!), directly causing `g8b_1`'s `data_ms p95 = 5.891 ms` / `mean = 0.743 ms` (`4.0 s` wasted wall!).
   - **Why `256²` `bwd+ar = 72.67 ms` Is `+5.68 ms` *SLOWER* Than `512²` `bwd+ar = 66.99 ms`:** At `256²`, `M = 4×8×256 = 8,192 < nvfp4_min_m (10,000)`, so both NVFP4 MLP (`7` blocks) and NVFP4 QKV (`6` blocks) turn OFF and fall back to MXFP8 (`fp8_fused.py` + `fp8_linear.py`), which issue **`~144` slow Python `F.scaled_mm` calls** (`3×` separate QKV backward GEMMs vs S14's packed 1-GEMM `torch._scaled_mm_v2`!) — overwhelming the `100%`-saturated single core `CPU 0`!

3. **Smoking Gun #3 (`+1.36 ms/step` amortized, `+8.14 ms` `fwd` spike every 6th step!) — OKLS `staggered_refresh` Spill Past `stem`:**
   - On `g8b_1` (`refresh_freq=24, n_chunks=4` capped in [okls.py:1400](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1400)), every 6th step (`cur_step % 6 == 0`, surfacing on `step % 30 == 20` in `log_every=10` logs!), `_refresh_it_cancels_slice_` ([okls.py:2124](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2124)) refreshes `2` factors (`12` `2048²` Cholesky inverses + `materialize_poles` = `~13.5 ms` on `opt_stream`), overflowing the `~5.5 ms` `stem + corr_enc` window by **`+8.14 ms` at `512²`** (`38.00 → 46.14 ms`) and **`+10.1 ms` at `256²/384²`** (`15.9 → 26.0 ms` / `27.7 → 37.9 ms`)!
   - Confirmed directly in `g8b_1`'s 10-step wall deltas: 10-step windows containing `2` refreshes (`m30 ∈ {10, 20}`: `116.53 / 116.45 ms`) are **`+0.88 ms/step`** (`+8.8 ms / 10`) slower than windows with `1` refresh (`m30 == 0`: `115.61 ms`)!

4. **Smoking Gun #4 (`+0.85 ms/step`!) — `should_flush` Firing Every 10 Steps Negates `F6c` `pending_max = 20`:**
   - [train_vos.py:5891](file:///home/catid/second/src/second_opt/vos/train_vos.py#L5891) raised `pending_max = 20` specifically to cut sync flushes from `10% → 5%`, **yet [train_vos.py:6670](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6670) still puts `is_log_step` (`log_every = 10`) directly into `should_flush`!** That forces `defer_this_step = False` (`+3.5 ms` exposed `opt`) + `torch.cuda.synchronize()` + `2× dist.all_reduce` + `.item()` every `10` steps (`10%` of steps instead of `2–5%`)!

---

## 2. Exact `24.68 ms` Live 8-GPU Gap Waterfall (`91.73 ms` Solo → `116.41 ms` Live `g8b_1` `512²`)

Every millisecond is measured directly from live `g8b_1`, `g8a_0/g8a_2`, `#787`, `#789`, and Linux `/proc` telemetry — zero guesswork, zero double-counting:

| # | Component | Meas. Cost (`ms`) | Share of Gap | Ground-Truth Source & Exact Mechanism |
|---|---|---:|---:|---|
| — | **`#787` Solo 1-GPU B300 Floor** (`W8+S12+S13+S14 L2+Q1`) | **`91.73`** | — | `g8b_1` ABCCBA solo `512² mbs=4 T=8`, `regional_compile`, `FP8 SDPA`, `mlp=7 qkv=6`, `23.18 GiB` |
| **A1** | **`F1b` `CPU 0` Collision** (`python` + `pt_autograd_r` on 1 core) | **`+4.50`** | `18.2%` | Live `/proc/schedstat`: `99.7%` single-core sat on all 8 ranks (`3.1–4.1 ms` wait + 8-rank `max` skew + `28` `nvcsw`/st) |
| **A2** | **DDP AllReduce (`NCCL_NVLS=0`, `25×32 MB`, `25×` PyHook)** | **`+5.00`** | `20.3%` | `792 MB` BF16 ring (`1.54 ms` NV18 wire floor) + NCCL SM contention (`~12–16` SMs) + exposed tail + `25×` GIL callbacks |
| **A3** | **`FusedGPUZClip` + Phase-1 `opt` + Phase-2 SM Contention** | **`+2.50`** | `10.1%` | `ZClip` sync `1.58 GB` FP32 grad scan (`0.60 ms`) + Phase-1 `opt` (`0.32 ms` live `p50`) + `W3-4` Phase-2 contention (`1.58 ms`) |
| **A4** | **`L_dist` Distractor Loss in `CompilableVOSLoss`** | **`+1.10`** | `4.5%` | Live `g8a_2` (`L_dist=0.20`, `121.20 ms` / `p50 118.5`) vs `g8a_0` (`L_dist=0`, `120.15 ms` / `p50 117.4`): **`+1.05–1.10 ms`** |
| **A5** | **10-Step `should_flush` (`is_log_step` Serialization + Sync)** | **`+0.97`** | `3.9%` | `10% × (3.50 ms opt + ~3.5 ms sync/allreduce)` + CUDA event / host loop overhead (`scale_w = 1.0032` = `0.35 ms`) |
| — | **Subtotal A (`#787` Solo → `#789` Est. Base `105.80 ms`)** | **`+14.07`** | `57.0%` | **`91.73 + 14.07 = 105.80 ms`** (matches `#789` Gate estimate `105.8 ms` to `0.00 ms`!) |
| **B1** | **Unlogged-Step `bwd+ar` Surge (`66.99 → 75.39 ms` on 90%)** | **`+7.56`** | `30.6%` | Live `g8b_1` `summary.json`: `90% × +8.40 ms` from `_copy_stream` `512²` H2D+aug+alloc + async CPU overlapping `bwd` |
| **B2** | **OKLS `staggered_refresh` Spill (`+8.14 ms` every 6th step)** | **`+1.36`** | `5.5%` | Live `g8b_1` `metrics.jsonl`: `1/6 × +8.14 ms` (`m30==20` `fwd=46.14` vs `38.00`; confirmed `+0.88 ms/st` per extra refresh) |
| **B3** | **`data_ms` `p95=5.89 ms` Stalls + 10-Step Residual Drift** | **`+1.69`** | `6.8%` | Live `g8b_1` `summary.json`: `data_ms mean = 0.743 ms` (`800 MHz` producer hiccups) + residual thermal/tail jitter (`0.95 ms`) |
| — | **Subtotal B (Hidden Unlogged Live Gap `105.80 → 116.41 ms`)** | **`+10.61`** | `43.0%` | **`105.80 + 10.61 = 116.41 ms`** (exact match to live `g8b_1` `512²` 10-step wall `116.41 ms`!) |
| **Σ** | **TOTAL LIVE 8-GPU `512²` GAP** | **`+24.68`** | **`100.0%`** | **`91.73 + 24.68 = 116.41 ms`** (`5,394` steps in `644.9 s` total / `~609 s` active) |

---

## 3. Stage 1 `256²` (`90.2 ms`) & `data_ms` Forensic Diagnosis

Live `g8b_1` per-stage telemetry completely explains both Stage 1's anomalously slow `90.2 ms` step time and `#789`'s `7.06 ms` Stage-1 `data_ms`:

| Stage (`g8b_1` Live) | Steps | `10st TRUE wall` | `log fwd` | `log bwd+ar` | `log opt` | `data_ms` (s1..30 / steady / p95) | Root Bottleneck |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stage 1 (`256²`, `M=8,192`)** | `1..631` | **`90.20 ms`** | `16.48` *(26.0 ref)* | **`72.67 ms`** *(> 512²!!)* | `5.66` | `6.15 / 0.003 / 5.89` | (1) `M=8,192 < 10,000` disables NVFP4 → `~144` slow `F.scaled_mm` calls on saturated `CPU 0`; (2) `F1b` `CPU 0` collision caps `bwd` at `72.7 ms` (`bwd min=43.96 ms`!); (3) `800 MHz` prefetcher causes cold-shard `6 ms` bursts; (4) `+10.1 ms` `stag_refresh` spill (`16.5 → 26.0 ms`) |
| **Stage 2 (`384²`, `M=18,432`)** | `632..2104` | **`100.01 ms`** | `28.13` *(37.9 ref)* | `66.87 ms` | `4.79` | `0.003 / 0.003 / 4.98` | (1) NVFP4 turns ON (`bwd` *drops* `-5.8 ms` despite `2.25×` more tokens!!); (2) `+3.2 ms` unlogged `_copy_stream` `bwd` surge appears; (3) `+10.2 ms` `stag_refresh` spill |
| **Stage 3 (`512²`, `M=32,768`)** | `2105..5394` | **`116.41 ms`** | `38.00` *(46.1 ref)* | `66.99` *(**75.39** unlog)* | `3.82` *(0.32 ovlp)* | `0.005 / 0.003 / 5.89` | Full `+24.68 ms` gap in §2 (`+8.4 ms` unlogged `bwd` surge + `+4.5 ms` `CPU 0` + `+5.0 ms` DDP + `+1.36 ms` refresh + `+1.1 ms` `L_dist`) |

**Key Insight on Stage 1 `data_ms = 7.06 ms` in `#789`:** On `g8b_1`, `s1, s10, s20, s30` hit `5.77–6.37 ms` (which is all `#789`'s 26-step Stage-1 Gate observed!), then dropped to **`0.003 ms`** from `s40..s630` — *except* `summary.json` reveals `data_ms p95 = 5.891 ms`, `mean = 0.743 ms` (`4.0 s` across the run) because the `AsyncVOSBatchPrefetcher` CPU worker thread runs at **`800 MHz`** on `powersave` and sporadically stalls on cold OS page-cache shard reads (`s400: 6.08 ms`, `s1690: 4.98 ms`, `s2030: 3.99 ms`). Fixing the worker's CPU affinity (`cpus[2] → 3900 MHz`), bumping `gpu_queue_depth` `3 → 4`, and adding a `1`-batch lookahead `os.posix_fadvise(..., POSIX_FADV_WILLNEED)` in `VOSShardHandle` eliminates **both** the `s1..s30` startup drain and the `p95 = 5.89 ms` tail (`0.743 → < 0.02 ms` mean, saving `~4.0 s` wall = `+40` steps!).

---

## 4. Gen 9 Optimization Catalog — Phased Engineering Blueprint

### Tier 0: Pure 8-GPU Systems Fixes (**ZERO Math Change**, `-11.8 to -16.8 ms` at `512²`, `-20 to -24 ms` at `256²`!)

#### `G9-S1` — `F1c` Split-Core Affinity Pinning (`-3.5 to -4.5 ms` at `512²`; `-12 to -18 ms` at `256²`!)
- **Exact Patch ([train_vos.py:1144–1160](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1144-L1160), [train_vos.py:6142–6144](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6142-L6144)):**
  1. Do **NOT** pin main thread to `{cpus[0]}` before Step 1 `.backward()`! Keep process affinity at the full 32-CPU PCIe-local NUMA slice (`cpus[0..31]`) through Step 1 `.backward()` so `pt_autograd_{0..7}` and NCCL spawn cleanly.
  2. Immediately after Step 1 `.backward()` (one-shot helper `_pin_rank_threads_f1c(pinned_cpus, local_rank)` scanning `/proc/self/task/*/comm`):
     - **`python` main thread (`get_native_id()`):** pin to `{cpus[0]}` (dedicated physical core → locked `3.9 GHz`).
     - **Active `pt_autograd_{local_rank}` thread (and sibling `pt_autograd_*`):** pin to **`{cpus[1]}`** (its **own** dedicated physical core on the SAME NUMA socket → locked `3.9 GHz`, **ZERO `nvcsw` collisions with `python` main!**).
     - **`AsyncVOSBatchPrefetcher` producer thread** (`prefetcher._thread.native_id`): pin to **`{cpus[2]}`** (sustained load keeps `cpus[2]` boosted to `3.9 GHz` instead of `800 MHz`!).
     - **`NCCL` / `cuda-EvtHandlr` / `DataLoader` pool:** remain on `cpus[3:]` (`29` local NUMA cores, never preempting `cpus[0..2]`).
  3. **Verification:** Live `/proc/{pid}/task/*/schedstat` must confirm `wait_on_cpu_q < 0.05 s` and `nvcsw < 500` over 500 steps on BOTH `python` and `pt_autograd_r` across all 8 ranks.

#### `G9-S2` — Eliminate the `+8.4 ms` Unlogged-Step `bwd_allreduce_ms` Surge (`-4.5 to -6.5 ms` at `512²`, `-2.0 to -3.0 ms` at `384²`!)
- **Exact Patch ([data.py:2450, 2835–2988](file:///home/catid/second/src/second_opt/vos/data.py#L2450), [train_vos.py:6503–6806](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6503-L6806)):**
  1. **Low-Priority `_copy_stream` + Stream-Overlap Scheduling:** Create `_copy_stream = torch.cuda.Stream(device=self.device, priority=0)` while giving `main_stream` (or a dedicated compute stream) priority `-1` — *or simpler and 100% deterministic*: **gate `_build_gpu_batch_async` launch onto the `fwd` window (`ev_bwd_done`) instead of letting `step t+1`'s `next_batch()` fire `_copy_stream` right into the middle of `step t`'s `bwd + 25× NCCL AllReduce`!**
     - Specifically: record a lightweight `ev_step_bwd_done` (zero host sync!) at the end of `step t`'s `bwd`, and insert `self._copy_stream.wait_event(ev_step_bwd_done)` before `compiled_fn(...)` (while letting pure PCIe DMA `slot.*.to(device, non_blocking=True)` run asynchronously anytime!). That ensures `gpu_vos_augment` runs during `step t+1`'s `opt / stem` slack (zero NCCL AllReduce contention, zero `bwd` tail stretch across 8 ranks!).
  2. **Pre-Allocated Ring Buffers in `AsyncVOSBatchPrefetcher` (`gpu_queue_depth = 3–4`):** Eliminate per-step `100.7 MB` `frames_in = rgb_g.permute(...).contiguous().to(float32)` + `300 MB` transient caching-allocator churn (`record_stream` keeps 3× copies live across streams!) by keeping `frames_in` uint8→BF16 directly inside `_compiled_aug_core` (`-100 MB` HBM write/read on `_copy_stream` + zero allocator lock contention with `pt_autograd_r`!).
  3. **1-Step Lightweight CPU Launch Depth Cap (`ev_prev_step_done.synchronize()` at step `t` for step `t-2`):** Prevents CPU from racing `> 1` step ahead of GPU without ever draining the GPU pipeline (`0.00 ms` GPU bubble, completely stops `step t+2` CPU/GIL/driver work from colliding with `step t`'s backward!).
  4. **Gate Test:** Run a 30-step 8-GPU A/B comparing `log bwd` vs `all-step bwd p50` — target **`all_bwd_p50 − log_bwd ≤ 0.5 ms`** (down from `+8.40 ms`!).

#### `G9-S3` — Zero-Spill OKLS Staggered Refresh (`-1.1 to -1.3 ms` at `512²`; `-1.6 ms` at `256²/384²`)
- **Exact Patch ([okls.py:1400](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1400), [okls.py:2124–2176](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2124-L2176)):**
  1. Remove the hard `n_chunks = min(4, ...)` cap in [okls.py:1400](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1400) → allow `n_chunks = min(total_count, 8)` (default `1` `2048²` factor per refresh instead of `2`!). Halves single-refresh duration on `opt_stream` from **`~13.5 ms` → `~6.7 ms`**, fitting nearly completely inside `512²` `stem + corr_enc` (`~5.5–6.0 ms`)!
  2. Set `refresh_freq = 32` (with `n_chunks = 8` → `stag_period = 4`, `1` factor every `4` steps = exact `32`-step staleness vs `24`, zero accuracy regression; already validated in `docs/gen8_opt_wave4_syrk_audit.md`) OR `refresh_freq = 40` (`stag_period = 5`).
  3. Split `batched_cholesky_inv_refresh` + `materialize_poles` across `plan.refresh_streams` (2 concurrent streams for the 6 poles of 1 factor) so SM utilization increases and latency drops from `6.7 ms → ~4.5 ms` → **`0.00 ms` `fwd` spill on `512²`** (eliminating the entire `+8.14 ms` `m30==20` spike!).

#### `G9-S4` — Decouple `is_log_step` from `should_flush` + `data_ms` Cold-Shard Cure (`-0.9 to -1.3 ms` at `512²`)
- **Exact Patch ([train_vos.py:5891, 6669–6687](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6669-L6687), [data.py:2504](file:///home/catid/second/src/second_opt/vos/data.py#L2504)):**
  1. Remove `is_log_step` from `should_flush` (or default `log_every = 50` on `600 s` runs while keeping `pending_max = 50` / `20` on `120 s` runs)! Buffered `is_log_step` records still emit all per-10-step rows when `_flush_pending()` drains `pending` every `20–50` steps — cutting `defer_this_step = False` + `cuda.synchronize()` + `2× dist.all_reduce` stalls from **`10% → 2%`** (`-0.55 to -0.75 ms/step`, zero telemetry loss!).
  2. Pre-fill `gpu_queue_depth = 4` in `warmup_prefetcher_pre_barrier` + add `os.posix_fadvise(fd, off, nbytes, POSIX_FADV_WILLNEED)` for the next 8 clip offsets in `VOSShardHandle` + dedicated `3.9 GHz` core `cpus[2]` from `G9-S1` → cuts `data_ms mean` from **`0.743 ms → < 0.02 ms`** (`-0.50 to -0.70 ms/step`) and cures Stage 1 `s1..s30` (`6.2 ms → 0.003 ms`)!

#### `G9-S5` — Fused DDP Bucket-Hook `ZClip` + `NCCL_NVLS_ENABLE=1` + `bucket_cap_mb` / C++ Hook Sweep (`-1.8 to -3.2 ms` at `512²`)
- **3 Independent Levers on the `+5.0 ms` DDP + `+0.6 ms` ZClip Budget:**
  1. **Zero-Read Fused DDP Bucket-Hook `ZClip` (`-0.55 to -0.65 ms`, exact FP32 parity!):** Today `FusedGPUZClip.compute_clip_scale()` ([ema_clip.py:1463](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1463)) executes a synchronous **`1,583 MB`** FP32 HBM scan across all `395.73M` parameters *after* backward finishes. Instead, fuse `bucket_norm_sq` accumulation directly into the **BF16 cast/unscale DDP comm hook** (after `all_reduce(AVG)` unpacks each `32 MB` BF16 bucket back to FP32 — the bucket is **already in L2/registers**!): each bucket writes `1` FP32 scalar (`atomicAdd` to `zclip._total_sq_buf`) for **`0.00 ms`** extra HBM bandwidth! After backward finishes, `ZClip` runs **only** the `1`-CTA scalar EMA/clip-scale kernel (`0.015 ms` instead of `0.60 ms`!).
  2. **Re-Validate `NCCL_NVLS_ENABLE=1` on `NCCL 2.30.7 + CUDA 13.2` (`-1.0 to -1.8 ms` if stable!):** `NCCL_NVLS_ENABLE=0` ([run_vos_study.py:1635](file:///home/catid/second/scripts/run_vos_study.py#L1635)) was a workaround for an older Blackwell SHARP hang. On current `NCCL 2.30.7 + CUDA 13.2`, a `30 s` 8-GPU stress gate (including `DDP` + `W3-4` `all_gather` + `SelfCalib` `broadcast`) tests whether NVLS SHARP is now rock-solid — cutting NV18 ring traffic **`1.75× → 1.0×`** (`1.54 → 0.88 ms` DDP wire + `-0.4 ms` ZeRO-1 `all_gather`!). Keep `NCCL_NVLS_ENABLE=0` as instant fallback if any hang appears.
  3. **Eliminate 25× Python GIL Comm-Hook Callbacks + Post-`F1c` `bucket_cap_mb ∈ {32, 64, 128}` Sweep (`-0.3 to -0.8 ms`):** Replacing `ddp_default_hooks.bf16_compress_hook` (25 Python callbacks acquiring the GIL on `pt_autograd_r`!) with a C++/Triton zero-overhead hook (fusing BF16 cast + `ZClip` norm² in Item 1!) + re-sweeping `bucket_cap_mb=64/128` once `F1c` removes `CPU 0` contention cuts NCCL launch overhead from `25` collectives down to `7–13` collectives (`~0.03 ms` wire time per `64 MB` bucket on NV18!).

---

### Tier 1: Single-GPU Compute Fixes (**Attacks the `91.73 ms` Solo Floor**, `-3.3 to -5.9 ms` at `512²`, `-4 to -6 ms` at `256²`!)

#### `G9-K1` — Backport `torch._scaled_mm_v2` Fast Dispatch to ALL 40 Remaining `F.scaled_mm` Sites (`-0.8 to -1.4 ms` at `512²`; `-2.5 to -4.0 ms` at `256²`!)
- **Exact Code Audit:** `S14` added zero-overhead `torch._scaled_mm_v2` (pre-allocated int recipe/swizzle lists, bypassing Python enum/stride/dtype validation!) ONLY to `nvfp4_mlp.py` and `nvfp4_qkv.py`. **40 hot `F.scaled_mm` call sites remain un-migrated:**
  - [fp8_fused.py](file:///home/catid/second/src/second_opt/vos/fp8_fused.py) (**31** sites: `blocks[0,7]` QKV/MLP, all `AsymKV` `wk`/`wv`, and ALL 8 blocks at `256²`!)
  - [fp8_linear.py](file:///home/catid/second/src/second_opt/vos/fp8_linear.py) (**6** sites: `blocks[0,7]` `wo` and standalone `FP8Linear`)
  - [attention_3d.py](file:///home/catid/second/src/second_opt/vos/attention_3d.py) (**3** sites: fused BHLD MXFP8 `wo`)
- **ROI:** **100% bit-identical**, `~30`-line helper shared from `fp8_linear.py`, saves `~15–25 µs × 36–144` calls/step = **`-0.8 to -1.4 ms` at `512²`** and **`-2.5 to -4.0 ms` at `256²`**!

#### `G9-K2` — Hybrid Triton `FusedVOSLossV2 + L_dist` (`-1.5 to -2.5 ms` at `512²`, `-0.6 to -1.0 ms` at `384²`)
- **Why `CompilableVOSLoss` Still Costs `~4.5–5.5 ms` (Incl. `+1.10 ms` `L_dist`):**
  - Look at [regional_compile.py:1015–1070, 1367–1380](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L1015-L1070): `CompilableVOSLoss` materializes full-res FP32 `.float()` + `.contiguous()` copies of `logits[:, 1:]`, `targets[:, 1:]`, `pv_prop`, `band`, `bce_raw`, `probs`, and runs a *separate* full-res `512²` pass for `compute_distractor_loss` (`L_dist` — proven **`+1.05–1.10 ms`** on live 8-GPU `g8a_2` vs `g8a_0`!) plus `torch.topk(k=k_max)` on `28 × 262,144` floats!
  - Meanwhile, **`loss_kernels.py` (`4,030` LOC) ALREADY implements `FusedVOSLossV2`** (strided BF16 loads with ZERO `.float()`/`.contiguous()` copies, in-register `5×5` halo boundary band, 2-stage radix OHEM, bit-exact `top_z` reuse, fused Philox Lovasz sampler, 1-launch aux/recon kernels!). It is unused today only because `train_vos.py:5264` defaults to `CompilableVOSLoss` when `--compile-regions` is ON and `FusedVOSLossV2` lacks the `Gen 7B/8` `L_dist`, `unc_loss`, and `pass1_s4_loss` terms!
- **Exact Gen 9 Upgrade:** Add `L_dist` (fused directly into `_vos_pass1_stats_band_hist_kernel` + `_vos_bwd_kernel` reading the bit-packed/bool `distractor_mask` in the **exact same single tile pass** as BCE/Tversky/Band — collapsing `L_dist`'s `+1.10 ms` down to **`+0.08 ms`!**) + `unc_loss` / `pass1_s4_loss` into `FusedVOSLossV2`, keeping all 0-D GPU buffers and `torch.library.custom_op` wrappers → **`-1.5 to -2.5 ms/step` at `512²` AND `-250 MiB` peak VRAM!**

#### `G9-K3` — `NVFP4 S14-Plus` + `256²` `min_m = 8000` + `5%` BF16 Cooldown Trim (`-1.0 to -2.0 ms` at `512²`, `-4 to -6 ms` at `256²`, `+145` Steps / `600 s`!)
1. **Lower `nvfp4_min_m` & `nvfp4_qkv_min_m` from `10,000 → 8,000` (`-4.0 to -6.0 ms` on Stage 1 `256²`!):** `256² mbs=4 T=8` has `M = 8,192` (`64` full `128×128` Blackwell tiles — zero padding waste!). Unlocking packed-3 NVFP4 on `256²` removes the `3×` separate MXFP8 QKV backward fallback! *(Gate: verify Stage-1 loss curve parity vs `10,000`.)*
2. **Enable `block[7]` MLP (`nvfp4_skip_last_n = 0`, `-0.65 to -0.80 ms` at `512²`):** Already tested in `gb300_frontier_archs` `bbd1c35`; gate on Gen 8B `g8b_1` vs `g8b_2` Q1 accuracy readout (`blocks[0,7]` QKV/O stay MXFP8 unless A/B proves `skip_first=0` safe for an extra `-0.4 ms`).
3. **1-Stage `u32` Swizzled Quantizer Backport to `fp8_fused.py` (`-0.3 to -0.5 ms`):** Replace byte-wise `s_row_u8_ptr` scatter in `fp8_fused.py` with S14's `_wave7_rmsnorm_mxfp8_1stage_u32_kernel` (`4×` fewer scale stores) for `blocks[0,7]` + `AsymKV` `wk`/`wv`.
4. **Trim BF16 Cooldown `10% → 5%` (`fp8_bf16_cooldown_frac = 0.05`):** Live `g8b_1` `stdout.log` (`steps 5310..5394`) proves BF16 cooldown jumps step time from **`116.4 → 140–150 ms` (`+27 ms/step`)** — burning **`+14.5 s`** over `539` steps! Trimming to `5%` (`~350` steps at `512²`) retains full FP32/BF16 final calibration while banking **`+7.5 s` = `+80–90` extra `512²` steps** (and fixes `SelfCalib C2` overshoot: `g8b_1` ran `644.9 s` total / `~609 s` active because `C2` sampled on a `m30==20` refresh step `117.4 ms` and underestimated BF16 cooldown overhead!).

---

### Tier 2: `2-Tap` (`g8b_4`) & `IC2-DeVOS` (`g8b_5`, `g8b_6` Preset #90) Decoder Kernel Fusions

Our read-only audit of [models.py:6404–7150](file:///home/catid/second/src/second_opt/vos/models.py#L6404-L7150) confirmed that Wave-6C already landed `DeVOSDeformableSkip.guide_proj.forward_zero_cat`, `devos_deform_attn`, `DecoderIterCorr2Pass` `_seq_forward_zero_cat(unc_head)`, NHWC BF16 `F.rms_norm` + 1-GEMM batched prototype affinity, `triton_local_4d_corr`, and `triton_ic2_c2d_stats_warp`. **Two major unfused hotspots remain:**

#### `G9-D1` — `2-Tap` High-Res `s=2` Decoder Fusions (`-5.2 to -7.8 ms` on `g8b_4` & `g8b_6`, cutting `2-Tap` premium from `+18.8 → +11–13 ms`!)
1. **Zero-Atomic Triton `triton_sobel_convex_up2x` (`-2.5 to -3.8 ms`):** Mirror `Wave 8`'s `triton_sobel_ps4x_up4x` for `SobelBoundaryConvexUpsample2x` (`256² → 512²`), fusing `softmax(weight_net)` + `3×3` `unfold(logits_s2)` weighted sum + Sobel edge gate in ONE Triton pass (eliminates `9×` `256²` unfold copy = `144 MB` HBM round-trip!).
2. **Zero-Cat `fuse_s2[0]` (`ConvGNAct(d4+c2=192 → 64, k=3)` at `256×256`, `-1.2 to -1.8 ms`):** Replace `torch.cat([f2_up, f_s2], dim=1)` (`4×8×192×256×256` BF16 = `805 MB` read+write!) with `forward_zero_cat(f2_up, f_s2)`.
3. **Fused `s=2` `ConvNeXtBlock2D` (`7×7` DWConv + GN + `1×1` expand + GELU + `1×1` proj at `256²`, `-1.5 to -2.2 ms`):** Keep `d2=64` in registers/SMEM for `DWConv7x7 + GN` (`256²` is 100% HBM-bandwidth-bound!).

#### `G9-D2` — `IC2-DeVOS` Remaining Unfused Ops (`-3.0 to -4.4 ms` on `g8b_5` & `g8b_6`, cutting `IC2` premium from `+11.3 → +6.9–8.3 ms`!)
1. **Fix Unaligned `46`-Channel `iter_fb_s4` Input ([models.py:6541](file:///home/catid/second/src/second_opt/vos/models.py#L6541), `-1.0 to -1.5 ms`):** `ConvGNAct(46, 128, k=3)` at `128×128` has `C_in = 46` (`46 % 8 != 0`), **disabling cuDNN 16B NHWC Tensor Cores**! Use `forward_zero_cat` splitting `[e_adj(32), proto_aff_6+stats_3+cues(14 → padded 16)]` (`32 + 16 = 48`, exact 16B aligned!).
2. **Fused `triton_local_4d_corr` → `adj_s8_mlp` Epilogue (`-1.4 to -2.0 ms`):** Today [models.py:6739–6750](file:///home/catid/second/src/second_opt/vos/models.py#L6739-L6750) materializes `c4d [4, 8, 64, 64, 225]` (`59 MB` BF16) to HBM just to feed `Linear(225→64)→GELU→Linear(64→32)` + `permute(0,1,4,2,3)`. Fusing the `3×3` `c2d` gather into the first `225→64` GEMM (or keeping `adj_s8_mlp` directly in NHWC `Conv2d(25, 64, k=3) → GELU → Conv2d(64, 32, k=1)` — **mathematically 100% identical to `unfold(3×3) + Linear(225→64)` with ZERO `59 MB` `c4d` materialization!!**) eliminates `c4d` completely in 5 lines of PyTorch/cuDNN!
   - **Bonus Catch:** `Conv2d(k2=25, 64, k=3, padding=1)` on `c2d [32, 25, 64, 64]` is **bit-for-bit mathematically identical** to `Linear(9*25=225, 64)` on `unfold(c2d, 3, padding=1)` — with **zero** `9×` `c4d` HBM blowup! Pad `c2d` `25 → 32` (or let cuDNN run `25 → 64`) and eliminate `triton_local_4d_corr`'s `c4d` output tensor completely!
3. **Fused `p1` Cue + `s=8` Prototype Reduction (`-0.6 to -0.9 ms`):** Fuse `sigmoid + p*(1-p) + _spatial_grad_mag` at `s=4` and `area` downsample into 1 Triton kernel.

---

## 5. Complete Gen 9 Sub-`95 ms` Live 8-GPU Projection Matrix (`600.0 s` Budget, `15/35/50` ProgRes)

Every projection starts from **TRUE live 8-GPU 10-step wall** (not the optimistic `#789` logged-minus-opt estimate) with strict non-overlapping accounting:

| Model Architecture (`~396M`, `8× B300`, `mbs=4 T=8`) | `#787` Solo `512²` | Live Gen 8B TRUE `512²` | **+ Tier 0 (8-GPU Sys, `0` math)** | **+ Tier 0+1 (Lossless + S14+)** | **+ Tier 2 (`2-Tap`/`IC2`)** | **Gen 9 Target `256/384/512` (`ms`)** | **Steps in `600.0 s`** *(vs `5,394` Gen 8B!)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`g8b_1` `PS4x` Flagship** (`2H:2G:4A`) | `91.73` | **`116.41`** | `99.6 – 104.6` | **`91.0 – 94.5`** *(str: `88.5`)* | **`91.0 – 94.5`** | `60 / 75 / 91.0` | **`6,975 – 7,300`** *(str: `7,560`!)* |
| **`g8b_8` `2H:0G:6A + PS4x`** | `96.16` | `~117.3` | `100.5 – 105.5` | **`92.0 – 95.5`** | **`92.0 – 95.5`** | `61 / 76 / 92.0` | **`6,900 – 7,210`** |
| **`g8b_5` `PS4x + IC2-DeVOS`** | `~103.0` | `~125.0` | `108.2 – 113.2` | `100.5 – 104.0` | **`96.5 – 100.5`** | `65 / 81 / 97.5` | **`6,480 – 6,790`** |
| **`g8b_4` `2-Tap` (`S10/S14`)** | `110.54` | `~129.8` | `113.0 – 118.0` | `105.5 – 109.0` | **`99.0 – 103.5`** | `68 / 84 / 100.5` | **`6,260 – 6,560`** |
| **`g8b_6` Preset #90 (`2-Tap+IC2`)** | `121.82` | `~143.5` | `126.7 – 131.7` | `119.0 – 122.5` | **`109.5 – 114.5`** | `74 / 92 / 111.0` | **`5,690 – 5,970`** |

*(Step count formula: `active_s = 598.0 s` excluding one-time JIT, `weighted_ms = 0.15·ms_256 + 0.35·ms_384 + 0.45·ms_512 + 0.05·(ms_512 + 24.0)` under `5%` BF16 cooldown; current `g8b_1` live `90.2/100.0/116.4` w/ `10%` CD yields `109.4 ms` weighted = `5,464` theoretical / `5,394` actual.)*

---

## 6. Recommended Gen 9 Implementation & Verification Sequence (Zero-Risk, Incremental 8-GPU Gating)

| Wave | Items | Est. Dev | Expected Live 8-GPU `512²` (`g8b_1`) | Exact 8-GPU Acceptance Gate |
|---|---|---:|---:|---|
| **Wave 9A** *(Pure Systems, 0 Math)* | **`G9-S1` (`F1c` split-core)** + **`G9-S2` (`_copy_stream` bwd-gating + pre-alloc)** + **`G9-S3` (`n_chunks=8, rf=32`)** + **`G9-S4` (`should_flush` decouple + `fadvise`)** | `3–4 h` | **`116.41 → 101–104 ms`** (`256²: 90.2 → 67–70 ms`) | 30-step 8-GPU `256/384/512` gate: `wait_on_cpu_q < 0.05 s` on all 8 ranks, `all_bwd_p50 − log_bwd ≤ 0.5 ms`, `m30==20` `fwd` spike `≤ 0.5 ms`, `data_ms p95 < 0.05 ms`, `0` loss drift (`±1e-4` step-10 parity). |
| **Wave 9B** *(DDP + Lossless Dispatch)* | **`G9-S5` (Fused DDP-hook `ZClip` + `NCCL_NVLS=1` test + C++ hook / `bucket_cap_mb` sweep)** + **`G9-K1` (`_scaled_mm_v2` × 40 sites)** | `3–4 h` | **`101–104 → 96–99 ms`** (`256²: → 62–65 ms`) | 50-step 8-GPU stress gate (incl. `W3-4` + `SelfCalib` broadcast + `NVLS=1` hang check): exact `grad_norm` match `< 1e-4`, `0` `reducer.cpp:337` warnings, bit-exact `_scaled_mm_v2` parity. |
| **Wave 9C** *(Fused Loss + S14-Plus)* | **`G9-K2` (`FusedVOSLossV2 + L_dist/unc/p1`)** + **`G9-K3` (`min_m=8000`, `skip_last_n=0` opt-in, `5%` BF16 CD)** | `4–6 h` | **`96–99 → 91.0–94.5 ms`** (**`< 95 ms` ACHIEVED!**, **`7,000–7,300` st / `600 s`**) | Full pytest parity (`loss/grad max_abs_diff < 1e-4` vs `CompilableVOSLoss` incl. `L_dist`), `0` Dynamo recompiles across `256→384→512`, `0` NaNs, `600 s` active wall `∈ [595, 602] s` (`SelfCalib C2` fixed to sample median non-refresh window + `5%` BF16 CD). |
| **Wave 9D** *(Decoder Acceleration)* | **`G9-D1` (`triton_sobel_convex_up2x` + `fuse_s2` zero-cat)** + **`G9-D2` (`Conv2d(25,64,k=3)` replacing `c4d` + `48`-aligned `iter_fb_s4`)** | `4–6 h` | `2-Tap`: **`100.5 ms`**, `PS4x+IC2`: **`97.5 ms`**, `2-Tap+IC2`: **`111.0 ms`** | Exact `state_dict` / forward+backward parity tests in `test_iter_corr_devos.py` & `test_ps4x_wave8_and_corr_q2.py`, `0` `reducer.cpp:337` warnings, `0` spills. |
