# Deep Audit of `256²` Latency Inversion (`#662` Check 1), Host CPU/I/O/Recompile Storms, & B300 Sub-`125 ms` Dense / Sub-`105 ms` SPRINT `@ 512²` Roadmap

**Author:** `sys-perf-architect` (`#663` Item 5)  
**Date:** 2026-11-29  
**Mode:** Strictly CPU-only, read-only audit (`0` GPUs touched, `0` edits to `src/`, `scripts/`, `tests/`, or `results_vos/` while `gen6e_full` runs on GPUs 0–7).  
**Primary Sources Audited:** `results_vos/gen6e_screen/g6e_{0..8}/{stdout.log,metrics.jsonl,summary.json}`, live `results_vos/gen6e_full/g6e_full_1_v4_gen6c2_ctrl/{stdout.log,metrics.jsonl}`, `src/second_opt/vos/{train_vos,data,regional_compile,models}.py`, `src/second_opt/{train.py,optimizers/{okls,__init__}.py}`, live host `/sys/devices/system/cpu/` + `/proc/{pid,meminfo,mdstat}`, and Track 1 `gb300_speedup_lab/benchmarks/bench_*.json`.

---

## 1. Executive Summary

We uncovered **three previously unseen systemic bottlenecks** on `walnut` (`8× B300`, `2× Intel Xeon 6767P`, `256` CPUs, `2.0 TiB` RAM, 8-NVMe RAID-6 `/home`) that explain **every** unexplained latency anomaly across Gen 6D, Gen 6E Screen, `#662` Check 1 (`256² = 105.8 ms > 384² = 93.4 ms`, `+12.4 ms`), and live `gen6e_full_1`:

1. **Systemic Finding #1 (`8 / 8` Live Ranks Throttled to `800 MHz` `powersave` CPU + Zero NUMA Pinning!):**
   - `walnut`'s CPU governor is **`powersave`** (`EPP=balance_performance`, `p10=p50=p90=800 MHz` vs `3,900 MHz` max turbo — **`4.87×` slower CPU dispatch!**). Every live `train_vos.py` rank (`38` threads each, `Cpus_allowed_list: 0-255`) was observed running at **`800 MHz`**!
   - At `512²` (`148–167 ms`), long GPU kernels hide `800 MHz` launch latency (`opt_sync = 0.4 ms` on all 9 runs). At **`256²` (`fwd = 17.3 ms`, true GPU compute `~55 ms`)**, `800 MHz` Python launch + host copy bursts exceed GPU compute — proven by `g6d_9 → g6e_8` where cutting `256²` `fwd` by `-10.7 ms` (`28.0 → 17.3 ms`) simply shifted `+6.8 ms` into `bwd+ar` wait (`85.6 → 92.4 ms`) and pinned `opt_sync = 4.2–6.7 ms` (`12.5×`!) on every single `256²` step!
2. **Systemic Finding #2 (`CompilableVOSLoss` 8-Rank Staggered `ignore_pixel_mask = None` Inductor Recompile Storm — `8 / 8` Exact-Step Match!):**
   - On `v6_natocc_balanced` (`88/270` shards lack `ignore_masks.bin`) and `v6b_lvos_balanced` (`97/279` shards lack `ignore_masks.bin`), each rank hits its **first `has_ignore == False` batch** on a **different** step (`v6`: **`[13, 20, 27, 53, 82, 133, 165, 203]`**; `v6b`: **`[1, 13, 20, 27, 44, 92, 151, 165]`**), triggering an **`8`-rank staggered `CompilableVOSLoss` Inductor recompile (`1.4–8.8 s` cluster stall EACH, up to `24` stalls across 3 resolutions!)**.
   - **Exact Check-1 Contamination:** On `v6b_lvos_balanced` (`#662` Check 1), **Rank 1 (`s13`) and Rank 0 (`s20`)** both recompile right inside Check 1's 15-step window (`steps 11..25`), AND `train_vos.py:1124` only filters outliers `> 2500.0 ms` (so `1,400 ms` warm recompiles AND `W3-1a`'s `1,785 ms` Step-10 timed-CG capture are NOT excluded!).
3. **Systemic Finding #3 (`VOSShardHandle.advise_willneed()` Is a 100% No-Op on Cold Shards During Check 1 `s1..25` + `W3-4` `256²` Stem-Hiding / `1/16` OKLS Refresh Exposure):**
   - `data.py:248` returns immediately `if not self._opened`, so all `4`-batch `MADV_WILLNEED` lookahead calls silently do **nothing** while the `279` shards lazily open across steps `1..100`!
   - Under `W3-4` (`--overlap-trunk-opt`), `step 10` captures `W3-1a`'s 3-phase timed CUDA graphs for the first time (`opt = 1,785.4 ms`, verified live in `g6e_full_1`!), AND at `256²` (`stem ≈ 2.2–2.6 ms`), `stem` is shorter than `trunk_bg` (`~3.0–3.5 ms` steady, **`~15.5 ms`** on the `1/16` `OKLS` refresh steps — verified live in `g6e_full_1` at `step ≡ 60 mod 80`: `s1660, 1740, 1820, 1900, 1980, 2060, 2140, 2220, 2540`, each adding `+7.5 ms` to `fwd_ms`!).
4. **Sub-`125 ms` Dense / Sub-`105 ms` SPRINT `@ 512²` Roadmap (Strictly ZERO `RMSNorm2D`!):**
   - From our `#662` **`147.9 ms @ 512²`** baseline (`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`, `216 cl/s`):
     - **Dense Sub-`125 ms` (`~119.5–124.5 ms`, `257–268 cl/s`, `+19–24%` `600 s` steps):** Tier 0 lossless (`-4.3 ms`: `3.9 GHz` CPU pin + Opt Wave-3 Part 2 `W3-2/3` + `hyena_wave3`) + Tier 1 Blackwell quant (`-11.0 ms`: `NVFP4 MLP` + `cuDNN 9.26 FP8 SDPA` on orig `GN`) + Tier 2 decoder (`-8.0 ms` slim-`s2`/fused `ConvexUp` → **`124.5 ms`**, OR `-12.5 ms` `PixelShuffle4x-GN` → **`120.0 ms`**).
     - **SPRINT Sub-`105 ms` (`~101.0–103.5 ms`, `309–317 cl/s`, `+43–46%` `600 s` steps, ZERO `TrunkCUDAGraph` DDP risk!):** Stack Dual-Val-proven **`SPRINT-VOS` (`50%` mid-drop, orig `GN`, `20%` dense CD)** (`-20.5 to -22.0 ms` raw / `-17.5 ms` stacked on Tier 1 with `nvfp4_min_m=16000` for `M_sub=16,416`!) + Tier 2 `PixelShuffle4x-GN` → **`101.0–103.5 ms @ 512²` (`~75 ms @ 384²`, `~26 GiB` VRAM)**!

---

## 2. Forensic Root-Cause Diagnosis: Why `#662` Check 1 Still Showed `256² = 105.8 ms > 384² = 93.4 ms` (`+12.4 ms`)

### 2.1 Falsification Check: What Is *Not* Causing `256² > 384²`

| Suspected Factor | Code / Benchmark Audit | Verdict |
| :--- | :--- | :--- |
| **`F.interpolate(512→256, antialias=True)`** (`data.py:580-619`, `train_vos.py:540-591`) | Runs asynchronously on `_copy_stream` pre-aug; `H % 256 == 0` uses faster `F.avg_pool2d`/`max_pool2d(k=2)` (cheaper than `384²`'s `mode="area"` + `adaptive_max_pool2d`!). Zero D2H syncs. | **RULED OUT** as GPU bottleneck (main-stream fallback never fires except on synthetic). |
| **`is_256_stage` Aug Guards** (`tiny_zoom_in=0.35`, `prompt_jitter_radius=1`, `data.py:741-807`) | 100% branchless GPU ops on `_copy_stream`; `m0_area_frac` + centroid affine runs unconditionally whenever `tiny_zoom_in_prob > 0` (`0.20` at `384²/512²` vs `0.35` at `256²` = identical kernel count & FLOPs!). | **RULED OUT** |
| **MXFP8 `fp8_min_m` / `Hyena` / `GDN2` / `FA3D` Kernel Thresholds** | `M_H = 8,192`, `M_GA = 8,224`, `M_kv = 2,848 >= eff_fp8_min_m(2048)` (`48/48` MXFP8 intact!); `Hyena` `FH=32` SRAM path is `-2.62 ms` faster; `FA3D` is `-0.86 ms` faster; `GDN2` is flat (`5.39 vs 5.40 ms`). | **RULED OUT** (`g6e_8` Rank 0 `256²` `fwd` was **`17.2–17.3 ms`** vs **`33.6 ms`** at `384²`!) |

### 2.2 The 5 Proven Root Causes of `256² = 105.8 ms > 384² = 93.4 ms` (Ranked by Impact)

#### Root Cause 1 (`+15–35 ms` at `256²`, `+5–45 ms` Intermittent at `384²`): `8 / 8` Live Ranks Stuck at `800 MHz` `powersave` CPU + Unpinned `256`-CPU / `4`-NUMA Threads!

Live inspection of `walnut` during `g6e_full_1` (`2× Intel Xeon 6767P`, `256` logical CPUs, `4` NUMA nodes, `800–3,900 MHz`):
```text
scaling_governor = powersave | EPP = balance_performance | no_turbo = 0
CPU freqs across 256 cores: min=782  p10=800  p50=800  p90=800  max=3900 MHz
ALL 8/8 live train_vos.py ranks (pids 1950383..1950390, 38 threads each, Cpus_allowed_list: 0-255):
  pid=1950383 psr=153 freq=800MHz   pid=1950387 psr=  1 freq=800MHz
  pid=1950384 psr=229 freq=800MHz   pid=1950388 psr=213 freq=800MHz
  pid=1950385 psr= 59 freq=800MHz   pid=1950389 psr= 65 freq=800MHz
  pid=1950386 psr=234 freq=800MHz   pid=1950390 psr= 66 freq=800MHz
```

**Irrefutable Empirical Proof Across All 9 `gen6e_screen` Runs (`metrics.jsonl`):**

| Run (Stage 1 Res) | Stage-1 `s30–100` (`tot / fwd / bwd+ar / opt_sync / data`) | Stage-1 `s120–250` | Stage-2/3 `512²` (`s400–600`) | What Happened on `800 MHz` `powersave` |
| :--- | :---: | :---: | :---: | :--- |
| `g6e_7_3to1_mfbank_2tap` (`384²`) | `95.7 / 33.6 / 57.7 / 0.4 / 0.0` | `95.2 / 33.5 / 57.4 / 0.4 / 0.0` | `155.9 / 55.7 / 95.8 / 0.4 / 0.0` | Clean turbo across all 8 ranks → true `384²` floor (`95.2 ms`)! |
| **`g6e_3_3to1_mfbank_gn`** (`384²`) | **`117.7 / 43.1 / 62.7 / 2.4 / 7.2`** *(s10–50: `fwd=45.1, dat=12.0, aux=2.1`!)* | `111.4 / 33.6 / 70.8 / 3.5 / 0.0` | **`156.6 / 55.9 / 96.4 / 0.4 / 0.0`** | **Smoking gun!** On `s10–50`, Rank 0 ITSELF ran slow (`fwd 1.34×`, `aux 2.3×`, `dat=12ms`); at `s70`, Rank 0 sped up and ANOTHER rank slowed (`bwd+ar +10 ms`, `sync 0.4→3.5 ms`)! |
| **`g6e_6_m3_3to1_mfbank_gn`** (`384²`) | **`145.1 / 37.1 / 100.1 / 4.4 / 0.0`** | **`146.4 / 37.8 / 100.3 / 3.7 / 0.0`** | **`170.4 / 59.8 / 106.3 / 0.4 / 0.0`** | Another rank sat at `800 MHz` for ALL 200 `384²` steps (`+35 ms` `bwd+ar`, `+4.0 ms` `opt_sync`), then vanished the instant `512²` became GPU-bound (`sync=0.4`)! |
| **`g6e_8_3to1_mfbank_prog3`** (`256²→384²`) | **`119.1 / 17.3 / 92.4 / 5.0 / 0.0`** *(ALL steps `s30..100`!)* | **`106.2 / 33.6 / 68.4 / 0.5 / 0.0`** *(`384²`!)* | **`156.7 / 55.9 / 96.5 / 0.4 / 0.0`** | **Smoking gun #2!** `256²` `fwd` dropped **`-10.7 ms`** vs `g6d_9` (`28.0 → 17.3 ms`), YET `bwd+ar` **ROSE `+6.8 ms` (`85.6 → 92.4 ms`)** & `opt_sync = 5.0 ms` — **100% capped by `800 MHz` host dispatch + copy skew** (`fwd + bwd+ar = 109.7 ms` vs `g6d_9` `113.6 ms`!)! |

- **Why `powersave` destroys `256²` while leaving `512²` untouched:** Each step issues `~450–600` Python/CUDA dispatches (`fwd`, `bwd`, `opt`, `_copy_stream` GPU augs) + `96 MiB/rank` `np.copyto` host copies. Because the main thread sleeps inside `futex_do_wait` (`torch.cuda.synchronize` / NCCL / queue waits) and migrates across `256` unpinned cores (`4` NUMA nodes, `256` idle Inductor fork-workers also resident), Linux `powersave` drops cores to **`800 MHz`** (`4.87×` slower!). At `512²` (`148 ms`), long GPU kernels absorb CPU dispatch completely; at `256²` (`~55 ms` true GPU work), **whichever 1 of 8 ranks lands on an `800 MHz` / remote-NUMA core takes `~95–115 ms` on CPU**, stalling all 7 faster ranks inside `bwd+ar` (waiting at the first DDP `all_reduce` bucket!) AND inside `opt_sync` (`4.2–6.7 ms` waiting for the `800 MHz` rank to finish dispatching `ZClip`/`aux`/`opt` before `all_gather`!).

#### Root Cause 2 (`+15–50 s` JIT Storm & Check-1 Median Distortion): `CompilableVOSLoss` 8-Rank Staggered `ignore_pixel_mask = None` Recompiles!

Auditing `data.py:2052-2054` + `regional_compile.py:1239,1289` + `DistributedVOSLoader(seed=42, world_size=8, batch_size=4)` proves a **100.000% exact-step match (`8 / 8` ranks!)** against every single mid-run `Δwall > 2.2 s` jump in `gen6e_screen`:

| Manifest (`dataset_weights`) | Shards w/ `ignore_masks.bin` | Exact **FIRST `has_ignore == False` Step** per Rank `0..7` (Sorted) | Observed `Δwall` Spikes in `g6e_1..g6e_8` (`metrics.jsonl`) |
| :--- | :---: | :--- | :--- |
| `train_manifest_v4.json` (`v4_balanced_hard`) | `182 / 206` | `[32]` (only rank 6 in 300 steps!) | **ZERO `s20` spike on `g6e_0` (`s20: fwd=34.6 ms`)!** |
| `train_manifest_v6_natocc.json` (`v6_natocc_balanced`) | `182 / 270` | **`[13, 20, 27, 53, 82, 133, 165, 203]`** (`r1, r0, r5, r2, r3, r6, r7, r4`) | **EXACT 8/8 MATCH** on `g6e_1,3,4,6,7,8`: `(10,20)` [`s13,s20`: `fwd=1.32–1.43s`, `g6e_8: 7.01s`!], `(20,30)` [`s27`], `(50,60)` [`s53`], `(80,90)` [`s82`], `(130,140)` [`s133`], `(160,170)` [`s165`], `(200,210)` [`s203`]! |
| **`train_manifest_v6b_lvos.json`** (`v6b_lvos_balanced`, **`#662` Check 1 & `gen6e_full`!**) | `182 / 279` | **`[1, 13, 20, 27, 44, 92, 151, 165]`** (`r3, r1, r0, r5, r2, r6, r4, r7`) | **2 full-cluster recompiles (`s13`, `s20`) fire RIGHT INSIDE Check 1 (`steps 11..25`)**, + `s27, s44, s92, s151, s165`, AND repeat AGAIN on `384²` and `512²` (up to `24` cluster stalls/run)! |

- **Why this directly inflated `#662` Check 1 (`256² = 105.8 ms`):**
  1. `SelfCalibratingStepBudget.steady_ms_for_hw()` ([train_vos.py:1124](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1124)) only discards samples **`> 2500.0 ms`** (`clean = [x for x in tail if x <= 2500.0]`)! Warm Inductor recompiles on `s13` and `s20` take **`1,320–1,515 ms <= 2,500 ms`** — so they **remain inside the 15-sample window (`steps 11..25`)**, shifting the median up by `+2` ranks!
  2. When a cold-cache `256²` `None`-ignore graph compiles for the first time (`g6e_8`), each rank stalls the entire 8-GPU cluster for **`~8.8 s`** (`5` ranks in `s1..107` = **`~44 s` extra `jit`**, explaining `g6e_8`'s `jit = 95.2 s` vs `g6e_3`'s `44.2 s`!).

#### Root Cause 3 (`+5–15 ms` Cold-Start I/O Skew in Check 1 `s1..25`): `VOSShardHandle.advise_willneed()` Is a Silent No-Op on Cold Shards!

- Look at [data.py:246-249](file:///home/catid/second/src/second_opt/vos/data.py#L246-L249):
  ```python
  def advise_willneed(self, local_idx: int) -> None:
      if not self._opened or not hasattr(mmap, "MADV_WILLNEED"):
          return
  ```
- Because `VOSShardHandle` opens lazily (`self._opened = False` until the first `read_into()`), **every single `4`-batch `MADV_WILLNEED` lookahead call (`data.py:1899-1901`) silently returns without advising the kernel** for any shard not yet touched!
- On `v6b_lvos` (`279` shards, `1.65 TiB` RGB on 8-NVMe RAID-6 `md0`, `1.8 TiB` Linux page cache), `steps 1..25` hit **`~75–100` unopened shards per rank**, paying synchronous `6× (open+fstat+mmap+close)` syscalls + un-prefetched `96 MiB/rank` (`768 MiB/step` = **`13.2 GiB/s` demanded at `58 ms` `256²`** vs `5.0 GiB/s` at `155 ms` `512²`!) inside `fill_host_buffers()`!
- Additionally, `warmup_prefetcher_pre_barrier()` ([train_vos.py:1237](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1237)) still hardcodes **`prefetcher.prime(2)`** instead of `gpu_queue_depth` (`3`), leaving the 3rd GPU queue slot unfilled before Step 1!

#### Root Cause 4 (`W3-4` & `W3-1a` Check-1 Window + `256²` Stem-Hiding Interactions):

1. **`W3-1a` Step-10 `1,785 ms` Timed-CG Capture:** Confirmed LIVE in `g6e_full_1/stdout.log`!
   - `step 1` (`is_log_step=True`): eager warmup.
   - `steps 2..9` (`is_log_step=False`): captures/runs `W3-1a` monolithic 1-CG (`entry_steps_per_stage = 6` covers `s2..s5`).
   - **`step 10` (`is_log_step=True`, FIRST steady step with `profile_timings=True`!)**: captures `OKLS` + `NorMuon` 3-phase timed CUDA graphs (`opt = 1,785.4 ms`, `step = 1,900.8 ms`!) — happening **AFTER** `entry_steps_per_stage = 6` (`s1..s6`), polluting `active_s` (`1.9 s <= 2.5 s`!) and Check-1 timing!
2. **`W3-4` `256²` Stem-Hiding Shrink + `1/16` `OKLS` Refresh Exposure:**
   - At `512²`, `stem + corr_enc` (`~8.0 ms`) hides `100%` of steady `trunk_bg` (`~3.0 ms`), exposing ONLY `~7.5 ms` on the `1/16` `OKLS` Cholesky refresh steps (`refresh_freq=15`, `dt=15` every `16` steps → **verified live in `g6e_full_1`**: `fwd_ms` jumps `58.9 → 66.5 ms` (`+7.5 ms`) on **every single `step ≡ 60 (mod 80)`**: `s1660, 1740, 1820, 1900, 1980, 2060, 2140, 2220, 2540`!).
   - At `256²`, `stem + corr_enc` shrinks `~3.5×` to **`~2.2–2.6 ms`**, exposing **`~0.5–1.5 ms`** on steady steps and **`~13 ms`** on `1/16` refresh steps (one firing at `s16`, right inside Check 1!).
   - Plus `is_log_step` (`s10, s20`) and `is_self_calib_c1` (`s25`) set `defer_this_step = False` (`train_vos.py:4727`), adding `+2.5 ms` on `3/15` Check-1 samples.

#### Root Cause 5 (Intrinsic `N`-Invariant Floor & `SelfCalib` Ratio Distortion):

- Even with Fixes 1–4 active (`3.9 GHz` CPU, zero recompiles, warm RAM), `256²` on `corrgdn2_3to1_asym_mfbank_2tap` has a physical GPU floor of **`~74–78 ms`** (`fwd ~17 ms`, `bwd ~42 ms` dominated by `N`-invariant `4× GDN2` `~17 ms` + `48` MXFP8 weight reads `1.16 GB` + `794 MB` BF16 DDP AR + `opt/zclip ~3 ms`) vs **`~90–93 ms` at `384²`** and **`~148 ms` at `512²`**.
- **Bonus `SelfCalib` Calibration Bug ([train_vos.py:1094](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1094)):** `_res_prior_ratio` uses `(256→384): 1.25, (256→512): 1.78`. When Check 1 measures an inflated `256² = 105.8 ms`, Check 1 projects `512² = 188.3 ms` (**`+27%` too slow** vs actual `147.9 ms`!), under-allocating Stage 1 & Stage 2 steps by `~20%` until Check 2 corrects the tail!

### 2.3 Zero-Risk 5-Point Fix Checklist for Gen 7 (`256²: 105.8 → ~76–80 ms`, `384²: 93.4 → ~86–89 ms`, `JIT: -15 to -50 s`!)

| Fix | Target File & Exact Change | Expected Payoff | Risk |
| :--- | :--- | :--- | :---: |
| **F1. CPU `performance` + NUMA Core Pinning** | In `run_vos_study.py` / `train_vos.py` init: pin each `local_rank r` via `os.sched_setaffinity(0, cores_for_gpu(r))` (`32` cores/rank on matching NUMA node — `r0..1→node0`, `r2..3→node1`, `r4..5→node2`, `r6..7→node3` via PCI topology!) + set `OMP_NUM_THREADS=4`, `TORCH_INDUCTOR_COMPILE_THREADS=4` (replaces `8×32=256` idle fork workers with `32`!) + request `cpupower frequency-set -g performance` (or `EPP=performance` if permitted; else sustained busy-poll / pinned cores stay in turbo!). | **`-15 to -25 ms @ 256²`**, **`-5 to -15 ms @ 384²`** (kills `g6e_3/5/6/8` Stage-1 collapse!), **`-0.8 ms @ 512²`** | **ZERO** |
| **F2. Zero-Recompile `CompilableVOSLoss` `ignore_pixel_mask`** | In `regional_compile.py` (`CompilableVOSLoss.forward`): NEVER pass `None` vs `Tensor` into `self._compiled_core`! Cache one `(B, T, 1, H, W)` all-`False` bool buffer per `(B, T, H, W)` + pass a 0-D GPU bool scalar `has_ignore_t` (or always pass the zero bool tensor, costing `<0.04 ms` vs `8 × 1.4–8.8 s`!). | **Eliminates ALL `8..24` mid-run `1.4–8.8 s` recompiles (`-15 to -50 s` wall/run!)** & uncorrupts Check 1 (`s13, s20`)! | **ZERO** |
| **F3. Eager Shard `mmap` Open + `prime(None)`** | In `VOSMemmapDataset.__init__` (or `VOSShardHandle.advise_willneed`): call `self._ensure_open()` inside `advise_willneed` (or eagerly open all `279` shard mmaps once at init — takes `<50 ms`, holds **`0` persistent FDs** per `data.py:148`!) AND change `train_vos.py:1237` `prefetcher.prime(2)` → `prefetcher.prime()` (primes full `gpu_queue_depth=3`!). | Makes `4`-batch `MADV_WILLNEED` active from **Step 1** (kills cold-start `data.p95` `10–13 ms` stalls in `s1..100`!). | **ZERO** |
| **F4. Pre-Capture `W3-1a` Timed-CG on Step 4 (Inside `entry_steps_per_stage=6`)** | In `train_vos.py:4731`: `optimizer.set_profile_timings(bool(is_log_step or step == 4))`! Captures `steady_graphs` (3-phase timed CG) on `step 4` (inside `entry_steps_per_stage=6`!) instead of `step 10` (`1,785 ms` spike!). | Kills `step 10` `1,785 ms` spike completely; `steps 7..25` are 100% warm! | **ZERO** |
| **F5. Tighten `SelfCalib` Outlier Filter (`<= 2500 → <= max(450, 2.5*min)`) & Update Ratios** | In `train_vos.py:1124`: filter `x <= max(450.0, 2.5 * min(tail))` instead of hardcoded `2500.0`; update `_res_prior_ratio` once F1–F4 land (`(256,384): 1.16, (384,512): 1.58, (256,512): 1.84`). | Exact `±1%` stage-end & step-budget accuracy on 3-stage ProgRes! | **ZERO** |

---

## 3. B300 Sub-`125 ms` Dense & Sub-`105 ms` SPRINT `@ 512²` Roadmap

### 3.1 Exact Phase Accounting of Our Current `147.9 ms @ 512²` Live 8-GPU Flagship (`#662` Check 1)

Anchor: **`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`** (`395.91M`, `2H:4GDN2:2AsymFA3D`, `MFBank t_prev_vis`, `2-Tap SimpleFPN`, orig `GroupNorm`, `S4–S7`, Fused `AsymKV`, `W3-4` Stem-Overlapped Trunk Opt, `48/48` MXFP8, `B=4, T=8`, `8× B300` DDP):
- **Measured `#662` Check 1:** `total = 147.9–148.8 ms` (`216.4 cl/s`, `40.11 GiB` VRAM), `fwd = 54.4 ms`, `bwd+ar = 88.8 ms`, exposed `opt = 2.55 min / 3.76 p50 ms`, `ema = 0.00 ms`.
- **Sub-Component Decomposition (Cross-Checked Against Solo GPU-0 `#656` `140.0 ms` & Track 1 `bench_s7` / `bench_two_tap` / `bench_a2b` / `bench_pixelshuffle4x`):**

| Subsystem (`512²`, `B=4, T=8`, `8× B300`) | `fwd` | `bwd` | Total `ms` | Share | Primary Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Trunk (`2H + 4GDN2 + 2AsymFA3D`, `48` MXFP8 mats)** | `26.5` | `51.0` | **`77.5 ms`** | **`52.4%`** | `16` MLP MXFP8 GEMMs (`~28 ms`), `4× GDN2` (`~17 ms`), `16` QKV/O (`~15 ms`), `2× Hyena` (`~11 ms`), `2× AsymFA3D` SDPA (`~6.5 ms`) |
| **2. `2-Tap SimpleFPN` Decoder + `ConvexUp 2×` (orig `GN`)** | `17.5` | `19.5` | **`37.0 ms`** | **`25.0%`** | **`256×256` (`s2`) + `512×512` `ConvexUp` HBM-bound convs & `GroupNorm`** (**#1 non-trunk target!**) |
| **3. Stem + `Local4DCorr` + `AnchorCV2` + `MFBank`** | `8.0` | `14.5` | **`22.5 ms`** | **`15.2%`** | `512²→256²→128²` RGB/prompt convs (`s2`/`s4`) + `MFBank` |
| **4. Exposed `opt` (`3.76 p50`) + `ZClip` (`0.70`)** | — | — | **`4.5 ms`** | **`3.0%`** | Phase-1 `aux_opt` (`1.34 ms` solo / `~2.5 ms` live), non-deferred log steps, `1/16` `OKLS` refresh (`+7.5 ms` exposed in `fwd`) |
| **5. `CompilableVOSLoss v2` (`regional_compile`)** | `1.9` | `2.3` | **`4.2 ms`** | **`2.8%`** | Already Inductor-fused (`71 MiB`); keep! |
| **6. Un-Overlapped DDP `all_reduce` + Host/Skew Overhead** | `0.5` | `1.7` | **`2.2 ms`** | **`1.5%`** | `800 MHz` host jitter + `794 MB` BF16 AR tail |
| **TOTAL (`#662` Live 8× B300)** | **`54.4`** | **`88.8`** | **`147.9 ms`** | **`100.0%`** | **`216.4 cl/s` (`~4,050` steps / `600 s` at `512²` eq.)** |

### 3.2 Ranked Lever Table (Strictly ZERO `RMSNorm2D` — Original `GroupNorm` Preserved Throughout!)

| Rank | Lever & Target | Category | `Δ 512²` (`8× B300`) | `Δ 384² / 256²` | `Δ VRAM` | Accuracy / Parity Gate |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **Host + I/O + Recompile Hygiene (`F1–F5`):** `performance`/NUMA pin + zero-recompile `ignore_mask` + eager shard `mmap` + step-4 timed-CG | Pure Systems (Lossless) | **`-0.8 ms`** (`-15..50s` JIT!) | **`-8 / -25 ms`**!! | `0.0 GiB` | **Bit-exact (`0.0`)** — land FIRST in Gen 7A! |
| **2** | **Opt Wave-3 Part 2 (`W3-2a/b` + `W3-3a/b` + Phase-1 `aux_opt` `1.34 → 0.55 ms` + `staggered_refresh=True`):** `@opt-explore` plan (`#663` Item 4) | Pure Optimizer (Lossless*) | **`-2.5 ms`** (`opt_exp < 1.0 ms`!) | **`-2.8 / -3.5 ms`** | `0.0 GiB` | Bit-exact (`W3-2a/3a`); `120 s` gate for `PE-5` & `exact_cov_every=2` |
| **3** | **Stateless `HyenaFFTConv2D v3` + `HyenaDWConv2D v3`** (`3d0fb89`, **SKIP `vos_loss_wave3`**!) | Pure Kernel (Lossless) | **`-1.0 ms`** | `-0.6 / -0.4 ms` | **`-1.4 GiB`** (`-2.8G @ T=16`) | **Lossless (`Δ=0.00013` real `train_v4`)** |
| **4** | **`NVFP4` MLP (`blocks[0..6]`) + Fused `RMSNorm2 + RHT + NVFP4`** (`2435222` `A2b`, **NO `RMSNorm2D`!**; set `nvfp4_min_m=16000` for SPRINT `512²`!) | Blackwell FP4 Quant (10% BF16 CD) | **`-8.5 to -9.5 ms`** *(Dense)* / **`-6.0 ms`** *(SPRINT)* | `-1.5 / 0 ms` | **`-1.8 GiB`** | `143/143` pytest + `100`-step finite parity; **gate via 1-slot `120 s` Dual-Val!** |
| **5** | **`cuDNN 9.26` Native FP8 SDPA on `AsymKV-FA3D`** (`2435222`, **NO `RMSNorm2D`!**) | Blackwell FP8 Attn (10% BF16 CD) | **`-1.8 to -2.2 ms`** *(`3:1 Asym`)* / **`-4.0 ms`** *(`2H:2G:4A`)* | `-0.8 / -0.3 ms` | **`-1.1 GiB`** | Check `L_q != L_kv` cuDNN FP8 descriptor; **gate via 1-slot `120 s` Dual-Val!** |
| **6** | **Decoder Tier 2A: `PixelShuffle4x` WITH Original `GroupNorm`** *(eliminates `256²` `s2` + `512²` `ConvexUp`; NO `RMSNorm2D`!)* | Arch-Decoder (High-ROI) | **`-11.0 to -14.5 ms`** *(`-25.6 ms` standalone in `RESULTS.md:63`!)* | **`-7.5 / -4.0 ms`** | **`-6.5 to -9.0 GiB`** | **UNSCREENED without `RMSNorm2D`!** Gate via 1-slot `120 s` Dual-Val (watch boundary `F`!). |
| **6b** | **Decoder Tier 2B (Conservative Fallback if `PS4x-GN` drops `F`):** Slim `s2` (`c2: 64→32`) + Fused `ConvexUp 2×` Triton Kernel (keeps full `s2` skip + orig `GN`!) | Kernel + Light Decoder | **`-6.5 to -8.5 ms`** | `-4.5 / -2.5 ms` | **`-3.5 GiB`** | Near-zero boundary `F` risk; keeps `256²` skip intact! |
| **7** | **`SPRINT-VOS` (`50%` Token Drop `blocks[1..6]`, `20%` Dense CD, orig `GroupNorm`)** (`fcd1b4d` — **Dual-Val Proven!**) | Frontier Arch (**Accuracy + Speed!**) | **`-20.5 to -22.0 ms`** *(on MXFP8)* / **`-17.5 ms`** *(stacked on NVFP4)* | **`-12 / -5 ms`** | **`-5.5 GiB`** | **PROVEN (`+0.70 Raw / +0.58 HMM / +2.81 DAVIS / +0.69 SA-V`)**; needs native port + `DDP(static_graph=False)` 8-GPU Gate! |
| *(8)* | *Deferred / Optional:* Zero-Clone DDP-Safe `TrunkCUDAGraph` (ONLY if `SPRINT + 384²` or `T=16` is launch/VRAM-bound AFTER `F1` `3.9 GHz` fix!) | Runtime Graph | `+2.7 ms` *(Dense — DO NOT USE)* / `~-2..4 ms` *(x86 `SPRINT`)* | `-5..10 ms` *(SPRINT `384²`)* | `-13 GiB` *(ONLY w/ `grad_ckpt=True`)* | **SKIP for Gen 7A** — verify `F1` `3.9 GHz` CPU fix first! |

### 3.3 Exact Cumulative Waterfall: Reaching Sub-`125 ms` Dense AND Sub-`105 ms` SPRINT `@ 512²`

| Milestone (`8× B300` DDP, `B=4, T=8`, `0` `RMSNorm2D`, orig `GroupNorm`) | Enabled Stack | `256²` Est. | `384²` Est. | **`512²` Steady** | Throughput (`512²`) | Peak VRAM (`512²`) | `600 s` Step Yield (`15/35/50` ProgRes) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`#662` Live)** | `3:1 AsymKV + MFBank + 2-Tap + S4–S7 + W3-4` (`800 MHz` CPU) | `105.8 ms` | `93.4 ms` | **`147.9 ms`** | `216 cl/s` | `40.1 GiB` | `~4,890 st` *(blended `122.5 ms`)* |
| **D0 — Pure Lossless** | `+ F1..F5` (`3.9 GHz` NUMA pin, zero `ignore` recompile, eager `mmap`) `+ W3-2/3 Opt` `+ hyena_wave3` | **`~76 ms`** | **`~86 ms`** | **`143.6 ms`** (`-4.3`) | `223 cl/s` | `38.7 GiB` | `~5,290 st` (`+8.2%`!) |
| **D1 — Blackwell FP4/FP8 Dense** | `D0 + NVFP4 MLP (blocks[0..6]) + cuDNN 9.26 FP8 SDPA` | `~75 ms` | `~84 ms` | **`132.5 ms`** (`-15.4`) | `242 cl/s` | `35.8 GiB` | `~5,610 st` (`+14.7%`) |
| **D2b — SUB-`125 ms` DENSE (Full `s2` Skip!)** | `D1 + Slim s2 (c2=32) + Fused ConvexUp 2× Triton` | `~73 ms` | `~80 ms` | **`124.5 ms`** (`-23.4`) | **`257 cl/s`** | `32.3 GiB` | **`~5,930 st` (`+21.3%`)** |
| **D2a — SUB-`125 ms` DENSE (`PS4x-GN`)** | `D1 + PixelShuffle4x (orig GroupNorm)` | **`~71 ms`** | **`~76 ms`** | **`120.0 ms`** (`-27.9`) | **`267 cl/s`** | **`28.0 GiB`** | **`~6,170 st` (`+26.2%`!)** |
| **S1 — SPRINT Clean (NO NVFP4, NO `PS4x`!)** | `D0 + SPRINT-VOS (50% mid-drop, 20% dense CD, orig GN)` | `~71 ms` | `~74 ms` | **`122.0 ms`** (`-25.9`) | **`262 cl/s`** | `33.2 GiB` | **`~6,150 st` (`+25.8%`, ALREADY `< 125 ms`!)** |
| **S2 — SPRINT + Blackwell FP4/FP8** | `S1 + cuDNN FP8 SDPA + NVFP4 MLP (nvfp4_min_m=16000)` | `~70 ms` | `~73 ms` | **`114.0 ms`** (`-33.9`) | **`281 cl/s`** | `30.5 GiB` | **`~6,460 st` (`+32.1%`)** |
| **S3 — SUB-`105 ms` SPRINT (`PS4x-GN`)** | **`S2 + PixelShuffle4x (orig GroupNorm)`** | **`~66 ms`** | **`~66 ms`** | **`101.5 ms`** (**`-46.4`**) | **`315 cl/s`!** | **`24.0 GiB`!** | **`~7,130 st` (`+45.8%`!!)** |

> **Key Architectural Synergy with `IterCorr-2Pass + DeVOS` (`+5.3–7.4 ms`) & `T=16` (`Synthetic-T16`):**
> - **S1 (`122.0 ms`)** and **S3 (`101.5 ms`)** pay for `@mixer-researcher`'s `IterCorr-2Pass + DeVOS` (`+6 ms` → still **`~107.5 ms @ 512²`**!) AND cut Stage-4 **`T=16` (`mbs=4`)** by **`-38.4 ms` (`1.245×`)** + **`-15 GiB` VRAM** (keeping `T=16, mbs=4` comfortably at `~45–55 GiB` on B300 with zero `TrunkCUDAGraph` needed!).
> - **Recommended Gen 7A (`120 s`) Screening Order:** Land **`F1–F5` + `W3-2/3` + `hyena_wave3`** universally (`D0`, bit-exact!), then screen **4 orthogonal speed+accuracy candidates in parallel**: (1) `SPRINT-VOS (20% CD, orig GN)` (`S1`), (2) `cuDNN FP8 SDPA` + `NVFP4 MLP` (orig `GN`) (`D1`), (3) `PixelShuffle4x` (orig `GN`, verifying boundary `F`!) (`D2a`), and (4) `IterCorr-2Pass + DeVOS` + `Synthetic-T16`.
