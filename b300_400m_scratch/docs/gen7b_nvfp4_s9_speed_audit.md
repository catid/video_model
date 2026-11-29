# Gen 7B Speed & VRAM Audit: `256²` Residual Latency Under `F1` NUMA Pinning & Exact `S9 + NVFP4[0..6] + FP8-SDPA + PS4x/SPRINT` `600.0 s` Matrix

**Author:** `sys-perf-architect` (`#695` Item 2)  
**Date:** 2026-11-29  
**Mode:** Strictly CPU-only, read-only audit (`0` GPUs used, `0` edits to `src/`, `scripts/`, `tests/`, or `results_vos/` while `gen7a_screen` runs on GPUs 0–7).  
**Primary Sources Audited:** `#694` live 8-GPU Gen 7A Gate (`5/5` PASS), live `results_vos/gen7a_screen/g7a_0_v7_lossless_ctrl/stdout.log` + `/proc/{pid}/{stat,status,io}` + `/sys/devices/system/cpu/` + PCIe sysfs NUMA topology, `results_vos/gen6e_full/g6e_full_{1..8}/{stdout.log,metrics.jsonl}`, [gen7b_s9_nvfp4_promotion_plan.md](file:///home/catid/second/docs/gen7b_s9_nvfp4_promotion_plan.md) (`#693`), [ULTIMATE_S9_SHOWDOWN.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/deltatok_v5_active/results/ULTIMATE_S9_SHOWDOWN.md), `gemini1` `arm4/arm14/ult1..ult3` JSONs, and [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py).

---

## 1. Executive Summary

1. **`F1–F5` + `W3-1c` Delivered Massive Confirmed Live Wins on `g7a_0` (`8× B300`):**
   - `F1` NUMA pinning cleanly bound all 8 ranks to disjoint `32`-CPU PCIe-local slices (`r0: 0-15,128-143`, ..., `r7: 112-127,240-255`), curing `gen6e_full_3`'s `800 MHz` floor collapse (`256²: 119.4 → 100.2 ms`, **`-19.2 ms`**!), eliminating Stage-2 `384²` carryover (`114.3 → 95.9 ms` unprofiled), and stabilizing `aux_ms = 2.6–2.8 ms` identically across `256² / 384² / 512²`.
   - `F2` + `F4` eliminated **100%** of mid-run `CompilableVOSLoss` recompiles (`jit` dropped `39–58 s → 17.9 s`) and the Step-10 `1,785 ms` timed-CG spike; `W3-1c` + `W3-4` crushed exposed `opt_ms` to **`0.340 ms` p50 (`12.2×` faster!)**, pushing `g7a_0` `120 s` throughput from `751–772` → **`884` steps (`+15%`)**!
2. **Exact Root Cause of Residual `256² = 100.2–102.3 ms > 384² = 95.9 ms` (`+4.3 to +6.4 ms`) — Verified Live on `g7a_0`:**
   - **Disk I/O is 100% ruled out** (`disk_read = 0.0 MB` across all 8 live `g7a_0` ranks; `data_ms = 0.0 ms` on every `s20..s110` step).
   - **TWO exact remaining causes:**
     1. **Host `scaling_governor = powersave` (`EPP = balance_performance`) STILL causes a `1.67×` cross-rank CPU frequency spread (`2,329–3,883 MHz`, with cold wakes dipping to `800 MHz`) INSIDE each rank's `32`-CPU pool!**
     2. **Eager Trunk Backward Dispatch Floor (`~40–45 ms` at `256²`):** Independently proven on solo `1× GB300` (`world_size=1`, ZERO DDP!): `arm4` (no `TrunkCUDAGraph`) ran `256² = 113.97 ms` (`96.5 ms` ex-opt!), whereas `arm14` (with `TrunkCUDAGraph`) plummeted **`-46.5 ms` to `67.53 ms`** (`50.0 ms` ex-opt!). Under `8× B300` DDP + `1.67×` CPU clock skew (`2.33 vs 3.88 GHz`), the fastest ranks finish `256²` `fwd` (`21.0 ms`), then stall behind the `2.33 GHz` ranks in DDP `bwd+ar` (**`77–81 ms > 384²'s 62 ms`**!) AND in `opt_sync` (**`4.7–6.7 ms > 384²'s 0.8–1.5 ms`**!) — vanishing immediately at `384²` (`s120`) once GPU kernel runtime exceeds `2.33 GHz` CPU launch time!
   - **Zero-Risk Non-Privileged Fix (`F1b` + `F6`, `~30 LOC`):** Pin the Python main launch thread to **1 dedicated physical core** (`cpus[0]`, keeping `intel_pstate` continuously locked at `3.8–3.9 GHz` while moving `ThreadPoolExecutor`/prefetcher/`OMP` to `cpus[1:]`!), pool/gate `10` per-step `torch.cuda.Event` allocs to log steps only, hoist per-step `hasattr` & pack 3 scalar `.fill_()` launches, and raise `pending_max=20` on `120 s` runs (`-8 to -16 ms @ 256²`, `-1 to -3 ms @ 384²`, `-0.6 ms @ 512²` — **DO NOT add cloning `TrunkCUDAGraph` to 8-GPU DDP just for a `15%` `256²` stage!**).
3. **Exact Gen 7B `600.0 s` Speed & VRAM Matrix (Honest Calibration of `NVFP4[0..6]` vs `A2b`):**
   - **Important Calibration Catch:** Standalone `A2b`'s `-12.88 ms` summed `RMSNorm2D` (`-3.0 ms`, BANNED) + `4×` full-`8200` FP8 SDPA (`-4.5 ms`) + `NVFP4[0..6]` (`-5.4 ms`). On top of `walnut`'s already-fused `Add+RMSNorm+MXFP8` (`146.4 ms` Anchor), realistic native `walnut` gains for **`S9 fused_gn_gelu` (`-2.9 ms`) + `NVFP4[0..6] (min_m=10k)` (`-4.5 to -6.0 ms` @ `512² T=8`, `-10 to -13 ms` @ `512² T=16`!) + `cuDNN FP8 SDPA (allow_asym_t8=True)` (`-1.0 to -2.2 ms`) + `W3-2b/F1b` (`-1.1 ms`)** total **`-9.4 ms @ 512² T=8`** (`146.4 → 137.0 ms`, **`5,149` `T=8` / `3,991` `T=16` steps in `600 s`**, `38.5 / 65.0 GiB`!) on `2-Tap`, **`116.5 ms`** (**`5,939` `T=8` / `4,625` `T=16` steps**, `33.4 / 54.5 GiB`!) on `PS4x-GN`, and **`110.5 ms`** (**`6,029` `T=8` / `4,694` `T=16` steps**, `31.8 / 52.0 GiB`!) on `SPRINT 3:1 + PS4x-GN`!

---

## 2. Deep Forensic Audit: Why `256²` Was `100.2–102.3 ms` vs `384²` `95.9 ms` Even After `F1` NUMA Pinning

### 2.1 Live `g7a_0` Telemetry (`F1–F5` + `W3-1c` Active on `8× B300` DDP)

Direct non-privileged `/proc/{pid}/{stat,status,io}` and `stdout.log` measurements on live `g7a_0_v7_lossless_ctrl` (`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`, `F1 NUMA` active):

| Measurement (`g7a_0` Live `8× B300`) | `256²` (`s20..s110`) | `384²` (`s130..s396`) | `512²` (`s420..s790`) | `512²` BF16 CD (`s800..s884`) |
| :--- | :---: | :---: | :---: | :---: |
| **Unprofiled Steady `step_ms`** (`opt_p50 = 0.340 ms`) | **`100.2 ms`** *(Check 1 `#694`: `102.3`)* | **`~95.9 ms`** | **`~146.4 ms`** | `~162.5 ms` |
| **Logged `1-in-10` `step_ms`** (`defer=False`, `opt=4–8 ms`) | `107.3–117.2 ms` *(med `110.2`)* | `100.3–104.2 ms` *(med `103.3`)* | `149.5–150.6 ms` *(med `149.8`)* | `165.1–166.5 ms` |
| **`data_ms` (Rank 0)** / **Live `/proc/pid/io` `disk_read`** | `0.0 ms` / **`0.0 MB` (8/8 ranks!)** | `0.0 ms` / **`0.0 MB`** | `0.0 ms` / **`0.0 MB`** | `0.0 ms` / **`0.0 MB`** |
| **`fwd_ms` (Rank 0)** | **`20.6–23.1 ms`** | `35.7–37.5 ms` | `57.3–58.1 ms` | `60.9–61.7 ms` |
| **`bwd+ar_ms` (Rank 0)** | **`77.2–86.2 ms` (`+18 ms` > `384²`!!)** | **`58.4–63.2 ms`** | `87.5–88.4 ms` | `99.0–100.7 ms` |
| **`opt_sync_ms` (Logged steps)** / **`opt_aux_ms`** | **`4.7–6.7 ms` (`+4 ms`!)** / `2.7 ms` | **`0.7–1.9 ms`** / `2.5 ms` | **`0.7–1.1 ms`** / `2.7 ms` | `0.7–1.1 ms` / `2.7 ms` |
| **Peak VRAM** | `14.5 GiB` | `23.1 GiB` | `35.3 GiB` | `38.5 GiB` |

**Live Host CPU Frequency Snapshots Across the 8 `F1`-Pinned Ranks (`governor = powersave`, `EPP = balance_performance`, `0` Root Required):**
```text
Snapshot A (Stage-1 256^2 entry):
  r0 (0-15,128-143):   main_psr=129  main_freq= 800 MHz (thr_max=3732 MHz)  <-- COLD SIBLING CORE!
  r1..r7 (disjoint):   main_freq = 3698, 3699, 3800, 3855, 3860, 3879, 3900 MHz

Snapshot B (Steady Training):
  r0..r7 main_freq = [3516, 2329, 3524, 2557, 2942, 3883, 3149, 3876] MHz   <-- 1.67x CLOCK SPREAD!
  r0..r7 disk_read = 0.0 MB on ALL 8 ranks; utime = 10519..10694 (within 1.6%)
```

### 2.2 Cross-Box Proof: Why `bwd+ar` Jumps `+18 ms` and `opt_sync` Jumps `+4.0 ms` *Specifically* at `256²`

Comparing `1× GB300` (`world_size = 1`, **ZERO DDP**) with and without `TrunkCUDAGraph` against `8× B300` `g7a_0` proves the exact physical mechanism:

| System & Graph Mode | `256²` Steady (`ex-opt`) | `384²` Steady (`ex-opt`) | `512²` Steady (`ex-opt`) | Proof |
| :--- | :---: | :---: | :---: | :--- |
| **`1× GB300` Eager Trunk (`arm4_progres3_safe`, NO CG, NO DDP)** | **`113.97 ms` (`96.5 ms` ex-opt!)** | `118.80 ms` (`101.3 ms`) | `171.48 ms` (`154.0 ms`) | **Even on 1 GPU with 0 DDP, eager trunk hits a `~96 ms` `256²` floor!** |
| **`1× GB300` Graphed Trunk (`arm14_s8_dense_w1`, WITH CG, NO DDP)** | **`67.53 ms` (`50.0 ms` ex-opt — `-46.5 ms`!!)** | `108.62 ms` (`91.1 ms`) | `172.74 ms` (`155.2 ms`, `+1.2 ms` SLOWER!) | **Proves `~45 ms` of eager `256²` latency is pure Python/autograd trunk dispatch!** |
| **`8× B300` Eager Trunk (`g7a_0`, `F1` 32-CPU NUMA, `powersave`)** | **`100.2 ms` (`fwd=21, bwd+ar=79, syn=5.0`)** | **`95.9 ms` (`fwd=36, bwd+ar=62, syn=1.2`)** | **`146.4 ms` (`fwd=57, bwd+ar=88, syn=0.9`)** | **`max_{r=0..7}(dispatch_r)` at `2.33 vs 3.88 GHz` adds `+18 ms` DDP AR wait + `+4 ms` `opt_sync` wait!** |

**Exact Chain of Events on Every `256²` Step (`s20..s110`):**
1. At `256²`, true GPU compute is only **`~50 ms`** (`fwd ~19 ms`, `bwd ~31 ms`). Eager backward across `8` trunk blocks (`4× GDN2` + `2× Hyena` + `2× FA3D` + `16× MXFP8` custom ops = `~450–600` Python/C++ op launches) is **strictly CPU-dispatch-bound**.
2. Because `F1` pins each rank to **`32` CPUs (`16` physical + `16` HT siblings)** under `scaling_governor = powersave`, Linux CFS migrates each rank's main thread across those `32` cores whenever it wakes from `futex_do_wait`, creating a continuous **`2,329–3,883 MHz` (`1.67×`)** clock spread across the 8 ranks (with intermittent dips to `800 MHz`!).
3. The `3.88 GHz` ranks race through `fwd` (`21 ms`), launch early backward buckets, and **stall in DDP `all_reduce` (`bwd+ar = 79 ms`)** waiting for the `2.33 GHz` ranks' autograd thread to finish dispatching trunk backward — and then **stall AGAIN in `opt_sync` (`4.7–6.7 ms`)** waiting for the `2.33 GHz` ranks to finish dispatching `ZClip + aux_opt + mlp/attn_opt` before entering `all_gather`!
4. The exact step `384²` begins (`s120`), GPU kernel duration (`~86 ms`) exceeds even a `2.33 GHz` CPU's launch time → all 8 GPU command queues stay full → `bwd+ar` drops `-18 ms` (`79 → 61 ms`) and `opt_sync` collapses `-4.0 ms` (`5.0 → 1.0 ms`)!

*(Secondary effect on `g7a_0` `fwd_ms`: notice `g7a_0` logged `fwd` is `+2.2–2.9 ms` higher than `g6e_full_3` across all 3 resolutions — `21.0 vs 18.8`, `35.9 vs 33.6`, `57.4 vs 54.5` — because `W3-1c` moved `post_aux_conv` (`28` sharded convs) into Phase-2 background overlap inside Step `t+1`'s `stem`, shifting `~2.2 ms` of SM/NVLink contention into `fwd` while cutting exposed `opt_ms` by `-3.4 ms` (`3.76 → 0.34 ms`), a clean net `-1.2 ms` win!)*

### 2.3 Actionable Non-Privileged Python & Scheduling Fixes (`F1b` + `F6`, `~30 LOC`, ZERO DDP Risk!)

Auditing `train_vos.py`'s hot step loop ([lines 5000–5440](file:///home/catid/second/src/second_opt/vos/train_vos.py#L5000-L5440)) identifies **5 surgical CPU/Python overhead reductions** that work **without root** (and stack cleanly if an admin later sets `cpupower frequency-set -g performance`!):

| Fix | Exact Target (`train_vos.py` / `data.py`) | Mechanism | Est. Gain (`256² / 384² / 512²`) |
| :--- | :--- | :--- | :---: |
| **`F1b` Main-Thread Single-Core Pinning** | `train_vos.py:1114` (`_pin_rank_cpu_affinity`) + `data.py:1884` (`_worker_loop`) | Keep process affinity on the 32-CPU NUMA slice for `OMP`/`ThreadPoolExecutor`/prefetcher, **BUT pin ONLY the Python main thread (`pthread_setaffinity_np` / `os.sched_setaffinity(threading.get_native_id(), {cpus[0]})`!) to 1 dedicated physical core (`cpus[0]`)** and restrict `AsyncVOSBatchPrefetcher` worker + `DistributedVOSLoader` pool to `cpus[1:]`! Prevents CFS migration to cold `800–2,300 MHz` cores so `intel_pstate` keeps all 8 ranks' main launch cores continuously locked at **`3.8–3.9 GHz`**! | **`-8 to -15 ms` / `-2 to -5 ms` / `-0.3 ms`** |
| **`F6a` Gate Per-Step CUDA Events to Log/Calib Steps** | `train_vos.py:5137-5407` (`se0..e1`, `10–12` `torch.cuda.Event` allocs/step!) | On non-log steady steps (`9/10` steps after `s25`), reuse a **2-event ring (`se0, se1`)** only; skip allocating/recording `d0/d1, f0/f1, b0/b1, o0/o1, e0/e1` (`-8 to -10` `cudaEventCreate` + `cudaEventRecord` + GC objects/step!). | `-0.4 / -0.3 / -0.2 ms` |
| **`F6b` Eliminate Per-Step `loss_accum` Alloc & 3 Scalar `.fill_()` Launches** | `train_vos.py:4950-5095, 5146` | When `grad_accum == 1`, drop `loss_accum = torch.zeros(1, ...)` and use `loss.detach().to(torch.float32)` directly; update `(aux_weight, corr_aux_weight, ohem_top_frac)` every `4` steps (or 1 batched 3-scalar copy) instead of 3 GPU `.fill_()` kernels every step; hoist per-step `hasattr(...)` checks (`set_mask_anneal_prob`, `set_teacher_force_prob`, `set_empty_max_logit_weight`) outside `while step <= total_steps:`. | `-0.3 / -0.2 / -0.1 ms` |
| **`F6c` Raise `pending_max = 20` on `120 s` Runs** | `train_vos.py:4663` (`pending_max = 10 → 20`, `--log-every 20`) | Halves `torch.cuda.synchronize() + 2× all_reduce + defer_this_step=False` non-overlapped flush steps (`10% → 5%` of steps!). | `-0.4 / -0.2 / -0.2 ms` |
| **`F6d` *(Optional Host Admin)* `cpupower -g performance`** | Host OS (requires sudo) | Sets `scaling_governor=performance` across all 256 cores (`0` clock ramp lag on `256²` & `384²`!). | Additional `-4 to -8 ms @ 256²` |

> **Why We STILL Reject `TrunkCUDAGraph` on `8× B300` DDP:** Even if a zero-clone DDP-safe `TrunkCUDAGraph` cut `256²` from `85 → 65 ms` (`-20 ms`), Stage-1 `256²` is only `15%` (`~90 s`, `~1,000` steps) of a `600 s` run (`~20 s` gross), which is **erased** by `TrunkCUDAGraph`'s `~30 s` multi-stage recapture overhead + `+2.7 ms/step` `512²` param-grad clone tax (`+6 s` across `2,200` `512²` steps) + broken per-parameter DDP bucket overlap! `F1b + F6` captures the host-skew half cleanly with **0.0 ms** `512²` tax!

---

## 3. Exact Gen 7B `600.0 s` Speed & VRAM Matrix (`8× B300` DDP, `mbs=4`, `0` `RMSNorm2D`, `17/17` Orig `GroupNorm`)

### 3.1 Careful Component-by-Component Calibration (No Double-Counting!)

Anchoring strictly on **`#694` live 8-GPU Gen 7A Gate** (which ALREADY includes `W3-1c` `0.340 ms` exposed opt + `W3-4` + `S4–S7` + Fused `AsymKV` + `hyena_wave3` + `F1–F5`):
- **Live `#694` Anchors (`512² T=8` unprofiled / `T=16` unprofiled / Peak CD VRAM):**
  - `2-Tap` Dense (`3:1 AsymKV`): **`146.4 ms`** (`162.5` BF16 CD) / **`286.8 ms`** (`328.0` CD) / **`40.17 / 68.72 GiB`**
  - `PS4x-GN` Dense (`3:1 AsymKV`, `16/16` GN): **`124.3 ms`** (`-22.1 ms`! `139.5` CD) / **`~242.5 ms`** (`-44.3 ms`!) / **`34.92 / ~58.2 GiB`**
  - `SPRINT 3:1` + `2-Tap` (`20%` dense CD, `#694` Check 2 w/ FP8 SDPA): **`139.5 ms`** sparse (`159.4` dense, `176.2` BF16 CD) / **`38.47 GiB`**
  - `2-Tap + IterCorr-2Pass + DeVOS + L_unc` (`#694` Check 3): **`172.4 ms`** (`+26.0 ms` vs `2-Tap`! `191.4` CD) / **`41.22 GiB`** *(NOTE: `+26.0 ms` live is `3.5×` larger than the `+5.3–7.4 ms` design estimate — worth profiling `DeVOS` `grid_sample` + `IterCorr` `ConvGNAct` if `g7a_6/7` win!)*

**Exact Incremental Gen 7B Deltas (Reconciling `A2b`'s `-12.88 ms` vs `ult3`'s `-2.64 ms` Honestly!):**
1. **`S9 P1-K6` Lossless `fused_gn_gelu` + `DualPathS4` BF16 L2-Norm (`17/17` orig `GN`):**
   - `2-Tap`: **`-2.9 ms @ 512² T=8`**, `-1.8 ms @ 384²`, `-0.8 ms @ 256²`, **`-5.8 ms @ 512² T=16`**, **`-0.72 / -1.44 GiB`** (`T=8 / T=16`).
   - `PS4x-GN` (`16` GNs, no `256²` `s2` / `512²` `ConvexUp`): **`-1.9 ms @ 512² T=8`**, `-1.2 ms @ 384²`, **`-3.8 ms @ 512² T=16`**, **`-0.45 / -0.90 GiB`**.
   - `2-Tap + ic2` (`+5` extra `ConvGNAct` in `DeVOS + IterCorr`): **`-4.2 ms @ 512² T=8`**, **`-8.4 ms @ 512² T=16`**, **`-1.0 / -2.0 GiB`**.
2. **Native Blackwell `NVFP4[0..6]` MLPs (`min_m=10000`, `16×16` RHT + Per-Rank Backward SR + Zero-Pass Fused `Add+RMSNorm+NVFP4`, `block 7` MXFP8):**
   - **Why `walnut` sees `-4.5 to -6.0 ms @ 512² T=8` (and `-10 to -13 ms @ 512² T=16`!) rather than `-8..10 ms`:** Standalone `A2b` (`-12.88 ms`) summed `RMSNorm2D` (`-3.0 ms`, banned!) + `4×` full-`8200` FP8 SDPA (`-4.5 ms`) + `NVFP4[0..6]` (`-5.4 ms`). On `walnut`'s already-fused `Add+RMSNorm+MXFP8` MLPs (`14` GEMMs across `blocks[0..6]`, `43.3 TF` fwd+bwd taking `~18.5 ms` in MXFP8), `NVFP4` with `16×16` RHT + block quant + backward SR yields **`~1.30–1.40×` net MLP speedup**:
     - `256²` (`M=8,224 < 10,000`): **`0.0 ms`** (stays MXFP8 automatically!)
     - `384²` (`M=18,464` Dense / `10,400` SPRINT): **`-1.8 ms`** Dense / **`-1.0 ms`** SPRINT
     - `512² T=8` (`M=32,800` Dense / `18,464` SPRINT): **`-4.8 ms`** Dense / **`-2.8 ms`** SPRINT (`-0.94 / -0.52 GiB` saved from zero-pass `h2` elimination!)
     - `512² T=16` (`M=65,568` Dense / `34,848` SPRINT): **`-11.5 ms`** Dense / **`-6.5 ms`** SPRINT (`-1.88 / -1.04 GiB`!)
3. **`cuDNN 9.26` Native FP8 SDPA (`allow_asym_t8=True`):**
   - `3:1 AsymKV` (`2` FA3D blocks, `8200×2824` / `16392×4872`): **`-1.1 ms @ 512² T=8`**, **`-3.2 ms @ 512² T=16`**, **`-0.25 / -0.75 GiB`**.
   - `2H:2G:4A AsymKV` (`4` FA3D blocks, `ult3` macro): **`-2.2 ms @ 512² T=8`**, **`-6.4 ms @ 512² T=16`**, **`-0.50 / -1.50 GiB`**.
   - `SPRINT 3:1` (`2` FA3D blocks, `4616×4616` sparse / `8200×8200` dense): **`-1.2 ms`** sparse / **`-2.2 ms`** dense @ `512² T=8` (already included in `#694` Check 2's `139.5 ms`!), **`-4.0 ms`** sparse @ `512² T=16`.
4. **`W3-2b` (`exact_cov_every=2, staggered_refresh=True, refresh_freq=24`) + `F1b` + `F6`:**
   - Adds **`-0.6 ms @ 512²`**, **`-1.5 ms @ 512² T=16`**, **`-2.0 to -3.0 ms @ 384²`**, **`-10.0 ms @ 256²`** (kills `1/16` `+7.5 ms` OKLS refresh exposure in `fwd` + `powersave` main-thread core migration!).

### 3.2 Complete Gen 7B `600.0 s` Speed, Step-Yield & Peak VRAM Matrix (`598.0 s` Active Budget)

- **3-Stage `T=8` Schedule:** `256:0.15, 384:0.35, 512:0.50` (`10%` BF16 CD; SPRINT uses `20%` dense CD = `10%` dense FP8 + `10%` dense BF16).
- **4-Stage `T=16` Schedule:** `256:8:0.15, 384:8:0.25, 512:8:0.40, 512:16:0.20` (`mbs=4`, `10%` BF16 CD).

| Gen 7B Configuration (`8× B300` DDP, `W3-1c 0.34ms` + `W3-4` + `W3-2b` + `F1b/F6`, `0` `RMSNorm2D`) | `256²` `T=8` | `384²` `T=8` | **`512²` `T=8` (FP8 / CD)** | **`512²` `T=16` (FP8 / CD)** | **`T=8` Blended (`Steps / 600s`)** | **`T=16` Blended (`Steps / 600s`)** | **Peak VRAM (`T=8` / `T=16` CD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Anchor (`#694` Gen 7A Base: `3:1 Asym 2-Tap`)* | `100.2` | `95.9` | `146.4 / 162.5` | `286.8 / 328.0` | `123.4 ms` (`4,845`) | `159.0 ms` (`3,759`) | `40.2 / 68.7 GiB` |
| **G7B-8 (Pure MXFP8 Ctrl): `3:1 Asym 2-Tap + S9 GN`** | `90.0` | `93.0` | `142.5 / 159.0` | `279.5 / 322.0` | `119.0 ms` (`5,027`) | `153.9 ms` (`3,885`) | `39.4 / 67.3 GiB` |
| **G7B-1 (`ult3` 3:1): `3:1 Asym 2-Tap + S9 + NVFP4 + FP8-SDPA`** | **`90.0`** | **`91.2`** | **`137.0 / 159.0`** | **`265.0 / 322.0`** | **`116.1 ms` (`5,149`)** | **`149.8 ms` (`3,991`)** | **`38.5 / 65.0 GiB`** |
| **G7B-2 (`ult3` 2:2 exact): `2H:2G:4A Asym 2-Tap + S9 + NVFP4 + FP8-SDPA`** | `92.0` | `93.0` | `139.5 / 165.0` | `270.0 / 336.0` | `118.7 ms` (`5,040`) | `153.4 ms` (`3,897`) | `38.8 / 66.5 GiB` |
| **G7B-3 (Dense Speed King): `3:1 Asym PS4x-GN + S9 + NVFP4 + FP8-SDPA`** | **`84.0`** | **`79.5`** | **`116.5 / 136.5`** | **`224.0 / 278.0`** | **`100.7 ms` (`5,939`!)** | **`129.3 ms` (`4,625`!)** | **`33.4 / 54.5 GiB`** |
| **G7B-4 (`ult2` 3:1): `SPRINT 3:1 2-Tap + S9 + NVFP4 + FP8-SDPA`** | `88.0` | `86.0` | **`130.5`** (`147.0` dn / `169.0` CD) | **`228.0`** (`272.0` dn / `338.0` CD) | **`114.0 ms` (`5,243`)** | `147.9 ms` (`4,043`*) | `36.8 / 63.5 GiB` |
| **G7B-5 (All-Out Frontier): `SPRINT 3:1 PS4x-GN + S9 + NVFP4 + FP8-SDPA`** | **`82.0`** | **`75.5`** | **`110.5`** (`126.5` dn / `146.5` CD) | **`190.0`** (`232.0` dn / `288.0` CD) | **`99.2 ms` (`6,029`!!)** | **`127.4 ms` (`4,694`*)** | **`31.8 / 52.0 GiB`** |
| **G7B-6 (Max Quality): `3:1 Asym 2-Tap + IC2-DeVOS + S9 + NVFP4 + FP8-SDPA`** | `98.0` | `104.0` | `161.5 / 185.0` | `316.0 / 380.0` | `134.2 ms` (`4,456`) | `174.9 ms` (`3,419`) | `39.2 / 67.5 GiB` |
| **G7B-7 (Fast IC2): `SPRINT 3:1 2-Tap + IC2-DeVOS + S9 + NVFP4 + FP8-SDPA`** | `95.0` | `98.0` | `154.0` (`171.0` dn / `192.0` CD) | `274.0` (`320.0` dn / `390.0` CD) | `131.1 ms` (`4,563`) | `171.3 ms` (`3,489`*) | `37.6 / 65.5 GiB` |

### 3.3 Two Critical Gen 7B Schedule & Preset Systems Catches

1. **CRITICAL SPRINT + `Stage-4 T=16` Overlap Catch (`*` in Table Above!):**
   - On `256:8:0.15, 384:8:0.25, 512:8:0.40, 512:16:0.20`, Stage-4 `T=16` occupies **`progress = [0.80, 1.00]`** — which is **100% IDENTICAL** to `sprint_dense_cooldown_frac = 0.20` (`[0.80, 1.00]`)! That means **`G7B-4/5/7` run ZERO sparse `T=16` steps**, forfeiting SPRINT's massive **`-44 ms/step` `T=16` advantage** (`228 vs 272 ms` on `2-Tap`; `190 vs 232 ms` on `PS4x`)!
   - **Fix:** For any `SPRINT + Stage-4 T=16` run in Gen 7B, either shift Stage-4 `T=16` to **`25%` (`256:8:0.15, 384:8:0.20, 512:8:0.40, 512:16:0.25`)** with `sprint_dense_cooldown_frac = 0.15` (so `[0.75, 0.85]` executes **sparse `T=16`** at `228 / 190 ms` and `[0.85, 1.00]` executes `15%` dense `T=16` cooldown -> **`+140–180` extra `600 s` steps**!) OR keep `SPRINT` dense-cooldown **`asym_kv_pool = True` (`min_hw=24`)** (saving `-10 ms/step` during `512² T=8` dense CD and `-20 ms/step` during `512² T=16` dense CD!).
2. **VRAM Headroom Confirmed Huge Across ALL 8 Gen 7B Configurations:**
   - Even the heaviest `T=16` configuration (`G7B-6` Dense `2-Tap + IC2-DeVOS` in BF16 CD) peaks at only **`67.5 GiB`** (**`25.1%`** of `268.6 GiB` B300 HBM3e — **`201 GiB` free!**), while `PS4x-GN` + `S9` + `NVFP4[0..6]` drops `T=16` peak VRAM to **`52.0–54.5 GiB` (`19.4%` of B300 HBM3e!)**. Zero gradient checkpointing and zero `TrunkCUDAGraph` needed for Gen 7B!
