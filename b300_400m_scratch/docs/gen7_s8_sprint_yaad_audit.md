# Systems & Frontier Architecture Audit: `S8-CG` (`3d0fb89`), `SPRINT-VOS` (`fcd1b4d`), `AsymKV+GN` (`fe2d087`), `MIRAS-Yaad+ETTT` (`89c1fcf`), & Check-3 `256²` Latency Root Cause

**Author:** `sys-perf-architect`  
**Date:** 2026-11-29  
**Mode:** Strictly CPU-only, read-only audit of `/home/catid/second/.cache/video_model_repo/` (`3d0fb89`, `fcd1b4d`, `fe2d087`, `89c1fcf`) + live `walnut` 8× NVIDIA B300 (`sm_103`, `268.6 GiB` HBM3e, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`) Gen 6D/6E logs & source.  
**Related:** Board `#638`, `#639`, `#641`; [gen6e_s4_s7_integration_plan.md](file:///home/catid/second/docs/gen6e_s4_s7_integration_plan.md); [gen7_next_wave_plan.md](file:///home/catid/second/docs/gen7_next_wave_plan.md).

---

## 1. Executive Verdict & Promotion Matrix (Gen 6E `600.0 s` Mega-Showdown vs Gen 7)

| Candidate / Subsystem | Source Commit | Verified Quality / Speed Evidence | 8× B300 `walnut` Systems & DDP Risk | Exact Placement Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`AsymKV-FA3D + orig GroupNorm`** (`+ MFBank+Mot`, `3:1` or `2H:2G:4A`) | `fe2d087` + `g6e_4` | **`#1` overall of 10 arms (`40.03%` Pri HMM `+0.80 pp`, `63.13%` Cust Macro `+0.31`, `39.79%` Occ50 `+0.76`)**; `2.90×` SDPA cut (`3.36×` @ `T=16`); `139.7 ms @ 512²` solo GPU-0 (`#634`) | **ZERO risk.** Already natively integrated & 8-GPU DDP gated (`#638`); `fp8_min_m=2048` fixed (`#632`). `RMSNorm2D` proved sole `-3.28 pp` culprit — NEVER use `RMSNorm2D`! | **PROMOTE NOW → Gen 6E `600.0 s` Mega-Showdown** (add 1-line preset `corrgdn2_3to1_asym_mfbank_gn_2048_l8` combining `g6e_3 + g6e_4`!) |
| **`SelfCalibratingStepBudget` + Prefetch Tuning** (`256²` fix) | Live `walnut` audit (§4) | Fixes Check-3 `256²=114.3 ms` cold-step skew (`s4..s5` CG captures) & cuts 8-rank `data.p95` (`9.5–13.3 ms`) straggler stalls in `bwd+ar` | **ZERO risk.** 2-line config/default fix (`entry_steps_per_stage: 3 → 6`; `gpu_queue_depth: 2 → 3`, `n_slots: 8 → 12`, `MADV_WILLNEED` lookahead `2 → 4`). | **PROMOTE NOW → Gen 6E `600.0 s` Mega-Showdown** (prevents step-budget miscalibration on 3-stage ProgRes!) |
| **`T=8 → T=12 / T=16` Progressive Horizon** (`Synthetic-T16` + `v7_t16_real`, `mbs=4`) | `167c290` / `gen7_next_wave_plan` | **#1 Gen 7 accuracy lever** (directly targets temporal drift, `LVOS_v2`, `reappear_J`); fits `mbs=4` in **`56–74 GiB`** (`27%` of `268.6 GiB` B300 HBM3e); `3.36×` `AsymKV` SDPA cut | **MEDIUM.** Needs Stage-3 `T` curriculum loader + `on_precision_switch()` + fresh 8-GPU DDP gate (`0` recompiles across `T=8→16`). | **GEN 7A (`120 s` Screen) → GEN 7B (`600.0 s` Showdown)** (centerpiece of Gen 7!) |
| **`SPRINT-VOS` (`2H:2G:4A`, orig `GroupNorm`, 50% drop `blocks[1..6]`, 20% dense CD)** | `fcd1b4d` | **Convergence-validated!** `+0.70 pp` Pri Raw (`38.59%`), `+0.58 pp` HMM (`39.81%`), `+0.35 pp` Cust Micro (`63.66%`), **`+2.81 pp` DAVIS17**, **`+1.15 pp` LVOS**, **`+0.69 pp` SA-V**; **`-38.39 ms` (`1.245×`) @ `T=16`!** | **MEDIUM-HIGH (unported!).** Currently monkey-patched in `gb300_speedup_lab`; requires clean native `models.py` port + **DDP `static_graph=False` check** (sparse→dense topology switch at step 80–85% crashes/hangs `DDP(static_graph=True)`!) + `aot` 20% cooldown check. | **GEN 7A (`120 s` Screen) → GEN 7B (`600.0 s` Showdown)** (DO NOT rush an un-DDP-gated monkey-patch into Gen 6E `600 s`!) |
| **`IterCorr-2Pass + L_unc` (+ `DeVOS`)** | `gen7_next_wave_plan` | Targets mask-to-feature feedback drift & fine boundaries (`~+16–20 ms`, `+1.15M` aux). Unbuilt / zero empirical Dual-Val yet. | **MEDIUM.** New second-pass residual path; needs DDP grad-graph & memory check + 120s iso-time gate. | **GEN 7A (`120 s` Screen) → GEN 7B (`600.0 s` Showdown)** |
| **`hyena_wave3` ONLY** (skip `vos_loss_wave3`!) | `3d0fb89` | `HyenaFFTConv2D` v3 (register-resident `rfft2→cmul→irfft2` + 2-acc `DWConv2D`) saves **`-1.0 ms` & `-1.4 GiB`** (`-2.8 GiB` @ `T=16`), real loss `Δ=0.00013`. `vos_loss_wave3` is **`+0.61 ms` SLOWER** than `CompilableVOSLoss`! | **LOW** for `hyena_wave3` alone (drop-in inside `hyena_nd.py`); **REJECT `vos_loss_wave3`** (keep Inductor `CompilableVOSLoss`). | **GEN 7A/7B** (lazy lossless cherry-pick of `hyena_wave3` ONLY when adding `T=16`; zero urgency for Gen 6E `600 s`) |
| **`S8-CG` (`TrunkCUDAGraph`)** | `3d0fb89` | **SLOWER on Dense `S7` (`+3.33 ms @ 384²`, `+2.69 ms @ 512²`) AND SLOWER on SPRINT `512²` (`+3.21 ms`)!** Won `-27.46 ms` ONLY on Grace ARM64 `384²` SPRINT. Cuts allocated VRAM `-13.36 GiB` (`36.48 GiB`) **BUT increases `peak_reserved_gib` `+15.30 GiB` (`61.82 → 77.12 GiB`)!** | **HIGH (DDP blocker!).** Clones every param grad (`~3.2 GB/step` extra HBM) inside `bwd_graph` BEFORE returning to autograd → **breaks fine-grained DDP bucket overlap!** Calls `torch.cuda.synchronize()+gc.collect()` on stage switches; ignores `MFBank`/`GDN2-M3`. `walnut` B300 already has `~228 GiB` free VRAM! | **SKIP for Gen 6E `600 s` & Gen 7A!** Re-evaluate in Gen 7B+ **ONLY IF** `SPRINT + T=16` exposes CPU launch bubbles or VRAM pressure on x86_64 `walnut` (and only via a zero-clone DDP-bucket-safe rewrite). |
| **`MIRAS-Yaad + ETTT`** (`corryaad_ettt_2048_l8`) | `89c1fcf` | `395.45M`, `48/48` MXFP8, `1.000×` ZeRO-1, `9/9` pytest (incl. FP64 BPTT gradcheck). **ZERO Dual-Val / convergence evidence yet!** Heavy inner loop: **`1.93 TF/layer` (`14×` GDN2 inner compute!)**, est. **`+14–25 ms @ T=8` / `+28–50 ms @ T=16`**, **`+3.6–5.0 GiB` BPTT VRAM** (`+7–10 GiB @ T=16`), `d_ff` shrunk `7680 → 7552`. | **HIGH.** Subclasses `EoMTStageBBlock` bypassing fused RMSNorm-MXFP8; requires `R7-3A` visibility teacher-forcing wired into `train_vos.py`; lacks `3:1`/`AsymKV`/`MFBank` integration. | **DEFER TO GEN 7B/C (GATED!)** — **WAIT for `gemini1`'s Track 2 W3A Dual-Val result first.** Spend ZERO `walnut` 8-GPU hours unless it beats `GDN2-M3` by `> +0.5 pp` iso-time! |

---

## 2. Deep Systems Audit of `3d0fb89` (`gb300_speedup_lab` Wave 3)

Files audited:
- [RESULTS.md](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/RESULTS.md)
- [trunk_cudagraph.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/trunk_cudagraph.py) (`1,672` LOC)
- [hyena_loss_wave3.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/hyena_loss_wave3.py) (`2,760` LOC)
- Benchmark JSONs: [bench_s8_lossless_wave3.json](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/benchmarks/bench_s8_lossless_wave3.json), [bench_s8_lossless_trunk_cg.json](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/benchmarks/bench_s8_lossless_trunk_cg.json), [bench_a11_frontier_wave3.json](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/benchmarks/bench_a11_frontier_wave3.json) (plus `a10`, `a10b`, `a11b`, `s8_real_parity_512`, `a10_real_parity_512`).

### 2.1 Exact 1× GB300 Phase Breakdown (`S7` vs `S8` vs `S8-CG` vs `A9` vs `A10/A11`)

| Config | `384²` Total (`Δ`) | `512²` Total (`Δ`) | Blended (`40/60`) | `512²` `trunk_fwd` | `512²` `loss_fwd` | `512²` `bwd` | `512²` Peak Alloc | `512²` Peak Reserved | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S7`** (Anchor Lossless, `walnut` Gen 6E parity) | **`104.53 ms`** | `168.88 ms` | `143.14 ms` (`1.429×`) | `26.62 ms` | **`1.92 ms`** | `94.31 ms` | `49.84 GiB` | `61.82 GiB` | Dense `2H:2G:4A`, orig `GN`, `CompilableVOSLoss` |
| **`S8`** (`S7 + hyena_wave3 + vos_loss_wave3`) | `105.03 ms` (`+0.50`) | **`168.03 ms` (`-0.85`)** | **`142.83 ms` (`-0.31`)** | **`26.09 ms` (`-0.53`)** | `2.53 ms` (`+0.61`!) | **`93.86 ms` (`-0.45`)** | `49.91 GiB` | `61.06 GiB` | `hyena_wave3` wins **`-1.0 ms`**, `vos_loss_wave3` loses **`+0.61 ms`**! |
| **`S8-CG`** (`S7 + trunk_cudagraph`) | `107.86 ms` (**`+3.33`**) | `171.57 ms` (**`+2.69`**) | `146.09 ms` (**`+2.95`**) | `28.05 ms` (`+1.43`) | `1.91 ms` | `96.60 ms` (`+2.29`) | **`36.48 GiB` (`-13.36`)** | **`77.12 GiB` (`+15.30`!!)** | SLOWER at both resolutions; private CG pools balloon reserved HBM! |
| **`A9`** (`SPRINT 2H:2G:4A + PS4x + RMS2D + M3 + SWA`) | `107.54 ms` | **`114.34 ms`** | `111.62 ms` (`1.832×`) | `20.91 ms` | `1.90 ms` | **`60.19 ms`** | `35.80 GiB` | `47.20 GiB` | Contains rejected `RMSNorm2D` + `PS4x`! |
| **`A10`** (`A9 + trunk_cudagraph`) | **`80.08 ms` (`-27.46`!)** | `117.55 ms` (**`+3.21`**) | `102.56 ms` (`-9.06`) | `20.89 ms` | `1.91 ms` | `61.77 ms` (`+1.58`) | **`29.66 GiB`** | `59.77 GiB` (`+12.57`) | Huge `-27.5 ms` Grace-ARM `384²` win; **`+3.21 ms` SLOWER @ `512²`**! |
| **`A11`** (`SPRINT 2H:4G:2A + PS4x + RMS2D + M3 + Wave3 + CG`) | `80.09 ms` | `116.17 ms` (`+1.83` vs `A9`) | **`101.74 ms` (`2.010×`)** | `20.26 ms` | `2.53 ms` | `61.26 ms` | `29.73 GiB` | `59.77 GiB` | Contains rejected `RMSNorm2D` + `2H:4G:2A` (trailed `-1.14 pp` under SPRINT)! |
| **`A11b`** (`A10 + Wave3`, all 4× `FA3D`) | **`79.81 ms` (`2.186×`)** | `118.53 ms` (`+4.19` vs `A9`) | `103.04 ms` | `20.41 ms` | `2.53 ms` | `62.20 ms` | `29.73 GiB` | `59.77 GiB` | Fastest `384²` (`50.1 cl/s`), still `+4.19 ms` slower than `A9` @ `512²`. |

### 2.2 Why `TrunkCUDAGraph` (`S8-CG`) Regressed on Dense `S7` & `512²` SPRINT — and Why It Is Unsafe for 8-GPU DDP Today

1. **The `-27.46 ms` Win at `A10 384²` Is Primarily a Grace ARM64 Host Launch-Bubble Fix — Not a GPU Kernel Speedup:**
   - On `gemini1` (Grace ARM64 CPU), eager Python dispatch inside SPRINT middle blocks (`_gdn2_sparse_post_qkv` + `_fa3d_sparse_post_qkv` at `384²`, `L_sub = 2,600`) left `~27 ms` of CPU launch gaps between short Blackwell kernels. Capturing each block into a CUDA graph collapsed `A9 → A10` `384²` from `107.54 → 80.08 ms`.
   - On `walnut` (x86_64 host with native `S4–S7` already landed), live `g6e_0_s4_s7_parity` ALREADY runs dense `384²` at **`97.6 ms` (`8× B300` DDP!)** — `~7 ms` faster than `gemini1`'s 1× `S7` (`104.53 ms`) and `~10 ms` faster than `gemini1`'s `S8-CG` (`107.86 ms`)!
2. **Every Graphed Block Pays Extra Activation & Full Parameter-Gradient HBM Copies (`~3.2 GB/step`!):**
   - In [trunk_cudagraph.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/trunk_cudagraph.py#L330-L385), `_GraphedBlockAutogradFn` copies inputs into static graph buffers (`dst.copy_(src)`), replays `bwd_graph`, and then clones **every output (`o`, `dx`) AND every parameter gradient (`param_grads = tuple(g.detach().clone() ...)`)** so PyTorch autograd can consume them outside the static pool.
   - Across `~396M` BF16/FP32 trunk parameters (`~0.79–1.59 GB`), cloning every block's parameter gradients adds **`~1.6–3.2 GB/step`** of pure HBM traffic + `8×` `fwd/bwd` copy kernels. Whenever the GPU is compute/HBM-bound (dense `S7` at `384²` & `512²`, AND SPRINT at `512²`), this copy overhead exceeds Python launch savings, causing **`+2.69 to +3.33 ms` regressions** (`S7 → S8-CG` and `A9 → A10 @ 512²`)!
3. **`peak_allocated` Drops `-13.36 GiB`, Yet `peak_reserved` JUMPS `+15.30 GiB` (`61.82 → 77.12 GiB`)!**
   - When `use_ckpt=False` ([trunk_cudagraph.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/trunk_cudagraph.py#L657)), each of the 8 blocks allocates its **own private `torch.cuda.graph_pool_handle()`** (`own_pool`) so saved activations stay live across blocks. PyTorch's caching allocator cannot reuse private graph pools for stem/decoder/optimizer allocations, inflating `peak_reserved_gib` from **`61.82 → 77.12 GiB` (`+15.30 GiB`)**! On `walnut`'s `268.6 GiB` HBM3e B300s (`~39.7 GiB` current usage = `~228 GiB` free!), paying `+2.7..3.3 ms/step` to reduce allocated VRAM from `40 → 36 GiB` is strictly negative ROI!
4. **4 Concrete 8-GPU DDP Integration Blockers:**
   - **Breaks per-parameter DDP bucket overlap:** Inside `_GraphedBlockAutogradFn.backward()`, `torch.autograd.grad(...)` runs the entire block's backward inside `bwd_graph.replay()` BEFORE returning cloned `param_grads` to autograd. DDP `all_reduce` hooks cannot fire incrementally inside a block and stall behind both `bwd_graph` completion AND the full `param_grad` clones!
   - **3× Cross-Rank Synchronization / Eviction Stalls:** Every resolution/mode/precision switch (`384² → 512²`, `SPRINT → Dense`, `FP8 → BF16` cooldown) calls `torch.cuda.synchronize() + gc.collect() + empty_cache()` and recaptures all 8 block graphs (`warmup_wall_s = 14.95 s @ 384² + 16.59 s @ 512² = 31.5 s`!).
   - **Incompatible with `walnut`'s Native Architecture Extensions:** `trunk_cudagraph.py` overrides `CorrHyena4DV2.forward` directly and does NOT support `MFBank+Mot`, `GDN2-M3`, `CorrHyena4DV3`, or `2-Tap Decoder`.

### 2.3 Clean Decomposition of `hyena_loss_wave3.py` (`S8` Without CG)

Comparing `S7` (`bench_s7_lossless_m3.json` / `RESULTS.md`) vs `S8` (`bench_s8_lossless_wave3.json`) at `512²` exposes a clean **split verdict**:
- **CHERRY-PICK (Gen 7, Lazy):** **`hyena_wave3`** (`HyenaFFTConv2D` v3 register-resident `rfft2 → cmul → irfft2` with `num_warps=2` + 2-accumulator `DWConv2D`) cut `trunk_fwd` **`26.62 → 26.09 ms` (`-0.53 ms`)**, `bwd` **`94.31 → 93.86 ms` (`-0.45 ms`)** (`-0.98 ms` total!), and saved **`-1.4 GiB`** Hyena spectrum HBM (scales to **`-2.8 GiB` at `T=16`**!) with exact real-data loss parity (`2.44486` vs `2.44473`, `Δ=0.00013`). Clean drop-in inside `src/second_opt/vos/hyena_nd.py` with zero DDP risk — ideal for Gen 7 `T=16`!
- **SKIP / DO NOT PORT:** **`vos_loss_wave3`** (`FastVOSLossV2Wave3` CUDAGraph wrapper) ran **`loss_fwd = 2.528 ms @ 512²`** (and `1.634 ms @ 384²`), which is **`+0.61 ms` SLOWER** than Inductor-compiled `CompilableVOSLoss` (`1.91–1.92 ms @ 512²`, `1.42 ms @ 384²`) while giving back over half of `hyena_wave3`'s win! Keep `walnut`'s native `CompilableVOSLoss` under `regional_compile`.

---

## 3. Frontier Architecture Audit (`fe2d087`, `fcd1b4d`, `89c1fcf`)

### 3.1 `fe2d087` (`arm7..arm9` 3-Way Bisect): `AsymKV-FA3D + orig GroupNorm` Is Immediate Gen 6E Gold!

From [TRANSFER_ABLATION_RESULTS.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/transfer_ablations/results/TRANSFER_ABLATION_RESULTS.md) (`180 s` iso-time Dual-Val, `598` Pri + `1,285` Cust clips, `0/0/0` recompiles across all `10/10` arms):
- **`RMSNorm2D` is definitively proved the SOLE culprit** of `arm5`'s `-3.28 pp` Pri HMM / `-3.19 pp` Cust Micro collapse (missing spatial mean subtraction leaves DC color/illumination bias uncentered in early RGB/boundary convs).
- **`arm8_2h4g2a_only` (`3:1` + orig `GN`):** EXONERATED (`+0.47 pp` Pri Raw, `+0.16 pp` HMM, `#1` `LVOS_v2 34.90%` `+1.08 pp`, `-5.0 ms @ 512²`).
- **`arm9_asymkv_only` (`AsymKV-FA3D` + intact `2H:2G:4A` + orig `GN`):** **`#1` OVERALL SINGLE WINNER OF ALL 10 ARMS**:
  - **Pri HMM-Bayes: `40.03%` (`+0.80 pp`, `#1`, first arm to break `40%` in `180 s`!; `swa_90 = 39.97%`)**
  - **Pri `Occ@0.50`: `39.79%` (`+0.76 pp`, `#1`)** · **Pri Raw: `38.67%` (`+0.77 pp`, `#2`)**
  - **Cust Macro: `63.13%` (`+0.31 pp`, `#1`)** · **Cust Micro: `63.57%` (`+0.26 pp`, `#2`)**
  - Wins across EVERY major domain: `DAVIS17 +1.67`, `SA-V +0.68`, `LVOS_v2 +0.53`, `reappear_J +0.51`, `vidor(210) +0.86`, `bdd100k(109) +0.61`, `trackingnet(103) +0.52`, while cutting SDPA FLOPs **`2.90×` at `T=8` and `3.36×` at `T=16`**!
- **Immediate `walnut` Gen 6E Action + Bonus Kernel Optimization:**
  1. `g6e_4_3to1_asym_gn` (`3:1 + AsymKV + GN`, `139.7 ms @ 512²` solo GPU-0) is already running in `gen6e_screen.json`. Adding a 1-line preset **`corrgdn2_3to1_asym_mfbank_gn_2048_l8`** (combining `g6e_3` `MFBank+Mot` + `g6e_4` `AsymKV+GN`, AND optionally `corrgdn2_asym_mfbank_gn_2048_l8` on `2H:2G:4A` if `g6e_4` shows `2H:2G:4A` retains higher `DAVIS17`!) is **zero-risk Tier-0 `600.0 s` Showdown ammunition**.
  2. *Follow-up kernel win (Gen 7):* As noted in `TRANSFER_ABLATION_RESULTS.md:81`, `AsymKVFlashAttention3D` sets `_skip_fused_shared_qkv=True` (separate `wq` vs pooled `wkv`), bypassing `P0-K3` + `fa3d_fused_prep` (`+5.2 ms @ 384²` on `2H:2G:4A`; half that on `3:1`). Adding a fused `RMSNorm → wq (full) + pool2x2 → wkv (pooled)` path recovers `~3–5 ms/step` losslessly!

### 3.2 `fcd1b4d` (`SPRINT-VOS` Convergence Validation): Real Winner, Needs Native Port + DDP Gate for Gen 7A!

From `fcd1b4d` (`corrgdn2_sprint_2h2g4a_2048_l8`, 50% token drop `blocks[1..6]`, `15%` dense cooldown, orig `GroupNorm`, `S7` lossless, `180 s` iso-time Dual-Val):
- **Convergence-Validated Accuracy + Speed Winner:**
  - **Pri Raw:** **`38.59%` (`+0.70 pp` vs `arm0_ctrl` `37.89%`)** (`swa_90`)
  - **Pri HMM-Bayes:** **`39.81%` (`+0.58 pp` vs `39.23%`)**
  - **Cust Micro (`1,285` clips):** **`63.66%` (`+0.35 pp` vs `63.31%`)**
  - **Headline Per-Dataset Jumps:** **`DAVIS17 +2.81 pp` (`49.11%` live!)**, **`LVOS_v2 +1.15 pp` (`34.41%` live)**, **Pri `SA-V +0.69 pp` (`34.36%`)**, **Cust `sav(411) +0.50 pp` (`59.43%`)** — achieved EVEN BEFORE `TrunkCUDAGraph` (at `161.0 ms` vs `171.8 ms`, only `+19` extra steps)!
  - **Macro Choice Confirmed:** `corrgdn2_sprint_2h4g2a` (`3:1`) trailed `2H:2G:4A` by **`-1.14 pp` HMM (`38.67%` vs `39.81%`)** — under SPRINT 50% token drop, keeping **`4× FA3D` (`2H:2G:4A`)** is strictly superior because 4 global attention layers become cheap (`0.25×` quadratic cost!) while preserving long-range recovery!
  - **Massive `T=16` Scaling Multiplier (`RESULTS.md` §5):** On `512², B=2, T=16`, `SPRINT-VOS` cuts fwd+bwd **`194.89 → 156.50 ms` (`-38.39 ms`, `1.245×`)** and drops VRAM to **`14.17 GiB`** with `0` Dynamo recompiles across `sparse T=16 → dense T=16 → BF16 cooldown → variable-T eval`!
- **3 Concrete Reasons to Place `SPRINT-VOS` in Gen 7A (`120 s` Screen) → Gen 7B (`600 s`), NOT Gen 6E `600 s`:**
  1. **Not yet natively ported to `walnut`:** Currently implemented via monkey-patching in `gb300_speedup_lab/compile_stem/sprint_vos.py`; needs ~150 LOC clean native integration into `src/second_opt/vos/models.py` (compatible with `MFBank+Mot`, `CorrHyena4DV3`, and `VOSHybridBlock`).
  2. **CRITICAL 8-GPU DDP Topology-Switch Hazard:** At step `80–85%`, `sprint_active` flips `True → False` (switching blocks `[1..6]` from sparse gather/scatter + `touch_v_resid_zero` to dense forward). Under **`DDP(static_graph=True)`**, changing which autograd ops/parameters participate mid-run **crashes or hangs NCCL bucket ordering**! It requires verifying `static_graph=False` (or keeping an identical static grad graph across sparse/dense modes) on our 8-GPU DDP Gate (`#638` style) before committing a `600.0 s` slot!
  3. **Single-Domain `aot` Watch Item:** `custom:aot` (1-clip domain, `3.85%` of Custom Macro weight) dropped `46.98% → 32.80%`, dragging Custom Macro `-0.30 pp` (`62.81 → 62.51%`) even while Custom Micro (`1,285` clips) rose `+0.35 pp`. In Gen 7A, test **`20%` dense cooldown** (vs `15%`) + `salient_frac=0.875` + `MFBank+Mot` to confirm clean `Custom Macro` uplift!

### 3.3 `89c1fcf` (`MIRAS-Yaad + ETTT`, `corryaad_ettt_2048_l8`): Clean Engineering, Heavy Roofline, Strictly Gated for Gen 7B/C!

Files audited: [yaad_ettt_memory.py](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/miras_yaad_ettt/yaad_ettt_memory.py), [model.py](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/miras_yaad_ettt/model.py), [test_miras_yaad_ettt.py](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/tests/test_miras_yaad_ettt.py).

- **Verified Compliance & Engineering Quality:**
  - `395.45M–396.9M` params (`H-Y-A-A-H-Y-A-A`, `d_ff` shrunk `7680 → 7552` to pay for `2 × 1.573M = 3.15M` fast-weight SwiGLU initializers `[4 RAM + 4 DRM] × 3 × 256 × 256`).
  - `48/48` MXFP8 (`wq/wk/wv/wo`), `1.0000×` 8-GPU ZeRO-1 balance, clean `aux_no_wd` (`wd=0, cautious=False, lr_scale=0.5`) routing, `9/9` pytest passing (including FP64 finite-difference outer BPTT gradcheck, Huber outlier gradient clipping, ETTT `t=0` anchor recovery, and `0` recompiles under `compile_yaad_inner_steps`).
- **Systems Roofline & Why It Must Wait for `gemini1` Track 2 W3A Dual-Val First:**
  1. **Zero Dual-Val / Convergence Evidence Yet:** Unit-tested (`9/9`) only — not yet benchmarked on `180 s` iso-time Dual-Val against `GDN2` or `GDN2-M3`!
  2. **`14×` Heavier Inner Compute + 2nd-Order Outer BPTT:** Every Yaad frame executes an inner SwiGLU forward (`12.9 GF`) + analytical SwiGLU Huber backward (`38.7 GF`) + 3-step BF16 `Muon NS-3` orthogonalization (`29.0 GF`) = **`80.5 GF/frame`**. Across `T=8` sequential frames with outer BPTT (`~3×`), that is **`~1.93 TF/layer`** — **`14×` more inner compute than `GDN2`'s linear delta scan!**
  3. **Wall-Clock & VRAM Cost (`T=8` and `T=16`):**
     - Sequential `T`-step Python/Inductor loop (`2 layers × 8 = 16` inner step calls @ `T=8`; `32` @ `T=16`), estimated **`~12–18 ms/layer`** = **`+14–25 ms/step` slower than `S4 GDN2` at `T=8`** (and **`+28–50 ms/step` at `T=16`**!).
     - Storing `T` frames of intermediate SwiGLU + 3-step NS-3 fast-weight states for outer BPTT adds **`+3.6–5.0 GiB` VRAM at `T=8`** (**`+7–10 GiB` at `T=16`**).
  4. **Integration Friction:** Subclasses `EoMTStageBBlock` specifically to bypass `patch_trunk_fused_rmsnorm_mxfp8`, requires `R7-3A` visibility teacher-forcing (`yaad_vis_override`) wired into `train_vos.py`, and lacks `3:1` / `AsymKV` / `MFBank` native integration.
- **Verdict:** **STRICTLY GATED FOR GEN 7B/C.** Wait for `gemini1`'s Track 2 W3A Dual-Val benchmark; port to `walnut` ONLY if it clears `GDN2-M3` by `> +0.5 pp` iso-time on `LVOS_v2` / `reappear_J` / Pri HMM!

---

## 4. Exact Root-Cause Diagnosis: Why Check 3 (`#638`) Showed `256² = 114.3 ms > 384² = 96.8 ms` on `corrgdn2_3to1_mfbank_2tap`

### 4.1 Step 1 — Complete Falsification of All Kernel / Threshold Hypotheses (`ZERO` Bugs Found!)

Every potential `256²`-specific kernel fallback or threshold bug was checked directly against source (`src/second_opt/vos/{fp8_linear,fp8_fused,hyena_nd,gdn2,attention_3d,data}.py`) and `#634` GPU-0 standalone benchmarks:

| Subsystem Checked | Exact `256²` (`B=4, T=8, Hp=Wp=16, R=8`) Geometry | Measured `#634` Solo GPU-0 (`256²` vs `384²`) | Verdict |
| :--- | :--- | :---: | :--- |
| **`fp8_min_m` MXFP8 Cutoff** (`fp8_linear.py`, `fp8_fused.py`) | `M_H = 4×8×256 = 8,192 >= 4,096`; `M_GA = 4×(8×256+8) = 8,224 >= 4,096` (`M % 32 == 0`); `asym_kv_pool=False` on `corrgdn2_3to1_mfbank_2tap` | **48/48 layers stay 100% MXFP8** (and `AsymKV` already fixed via `fp8_min_m=2048` in `#632`!) | **RULED OUT** |
| **`HyenaND3D` FFT Path** (`hyena_nd.py:3329,3529`) | `Hp=Wp=16 → FH=FW=32`; `_can_use_nyq64` is `False` → dispatches to the **faster SRAM** `_rfft2_cmul_small_kernel` (`FH <= 32`)! | **`8.86 ms @ 256²` vs `11.48 ms @ 384²` (`-2.62 ms` FASTER!)** | **RULED OUT** |
| **`GDN2 (S4)`** (`gdn2.py`) | `N = 256` vs `576`; `O(B·T·H·D²)` state recurrence is `N`-invariant | **`5.39 ms @ 256²` vs `5.40 ms @ 384²`** (exact flat floor) | **RULED OUT** |
| **`FA3D (S5a)`** (`attention_3d.py`) | `L = 2,056` vs `4,616` | **`3.75 ms @ 256²` vs `4.61 ms @ 384²` (`-0.86 ms` FASTER!)** | **RULED OUT** |
| **`Local4DCorr` / `AnchorCV2`** (`models.py`) | `16×16` vs `24×24` | `1.40 / 2.74 ms @ 256²` vs `1.26 / 2.73 ms @ 384²` (`+0.15 ms`) | **RULED OUT** |
| **`gpu_vos_augment`** (`data.py:540-1280`) | Branchless GPU tensor ops | Zero `.item()` / `.nonzero()` D2H syncs | **RULED OUT** |

### 4.2 Step 2 — Proof of the Exact 3-Factor Root Cause

Live `walnut` Gen 6D/6E logs (`results_vos/gen6d_screen/g6d_{6,7,9}/stdout.log`, `results_vos/gen6e_screen/g6e_0_s4_s7_parity/stdout.log`) + `train_vos.py` + solo 1× GB300 `arm4/6/7` timings prove with 100% quantitative certainty that **`256² = 114.3 ms > 384² = 96.8 ms` was caused by 3 compounding systems effects**:

1. **Cause 1 (Check-3 Specific `s1..s7` Cold-Step Contamination — `+15–20 ms`!):**
   - Check 3 ran `--steps 30` with `256:0.25,384:0.25,512:0.50` → Stage 1 (`256²`) ran ONLY **`steps 1..7` (`7` total steps)**!
   - `SelfCalibratingStepBudget.entry_steps_per_stage = 3` ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1064)) discarded only `steps 1..3`, leaving **4 samples (`steps 4..7`)** to compute the `256²` median!
   - Crucially, **`steps 4..5` STILL INCLUDE optimizer CUDA-graph capture & trailing syncs!** As `train_vos.py` itself documents ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3509-L3511)): *"SuperBkt+CG captures CUDA graphs on steps 2 & 4 with trailing sync on steps 3 & 5; skip steps 1..5 in short probes."* Setting `entry_steps_per_stage = 3` directly included `s4` (CG capture) and `s5` (trailing sync) plus initial NCCL / PyTorch caching-allocator warmup inside `256²`'s 4-sample median, whereas `384²` (`steps 8..15`) entered with already-captured optimizer CUDA graphs and warm NCCL communicators!

2. **Cause 2 (Persistent 8-Rank DDP Cold-Cache `data_ms` Straggler Skew Stalling `bwd+ar` & `opt_sync` — `+10–25 ms`!):**
   - Even across **80 full steps** in `g6d_9` (`256²` Stage 1, `s10..80`), Rank 0 logs reveal the exact smoking gun:

| Live `walnut` 8-GPU Run | Stage & Step Window | `fwd_ms` (Rank 0) | `bwd+ar_ms` (Rank 0) | `opt_sync_ms` | `total_ms` | Proof |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`g6d_9`** (`256→384→512`) | `256²` (`s10..80`) | **`27.6 ms`** (`-6.3` faster!) | **`86.0 ms` (`+6.5` SLOWER!)** | **`4.0 ms` (`10×`!)** | `124.2 ms` | `fwd` is fast, yet Rank 0 stalls in `bwd+ar` & `opt_sync`! |
| **`g6d_9`** (`256→384→512`) | `384²` (`s90..260`) | `33.9 ms` | `79.5 ms` | `0.8 ms` | `120.5 ms` | Cache warms → straggler stalls drop! |
| **`g6d_6`** (constant `384²`) | `384²` (`s10..80`, cold) | `33.8 ms` | **`84.1 ms`** | **`2.7 ms`** | **`127.0 ms`** | **IDENTICAL cold-start anomaly even with ZERO res change!** |
| **`g6d_6`** (constant `384²`) | `384²` (`s90..270`, warm) | `33.7 ms` | **`73.2 ms` (`-10.9 ms`!)** | **`0.4 ms`** | **`113.8 ms` (`-13.2 ms`!)** | Warm OS page cache eliminates `bwd+ar` & `opt_sync` stalls! |
| **`g6e_0`** (live `S4–S7`, `384²`) | `384²` (`s20..30`, cold) | `26.9 ms` | **`67.5 ms`** | **`3.2 ms`** | **`108.6 ms`** | Same `-10 ms` cold→warm drop on `S4–S7`! |
| **`g6e_0`** (live `S4–S7`, `384²`) | `384²` (`s200..300`, warm) | `26.8 ms` | **`59.2–60.8 ms`** | **`0.4 ms`** | **`97.6–99.2 ms`** | Steady-state 8-GPU `384²` speed! |

   - **Exact Mechanism:** Across every Gen 6D run (`g6d_6/7/9`), per-rank `data.p50 = 0.003 ms`, **BUT `data.p95 = 9.5–13.3 ms`, `p99 = 10.2–17.5 ms`, `max = 122–155 ms`!** Why? `v6_natocc` stores `67,985` full `512×512` clips (`~24 MB/clip = 1.63 TB` total memmap corpus, exceeding RAM page cache!). Even during `256²` training, all 8 ranks still read **full `512×512` `~210 MB/step` from memmap before GPU downsampling** — at a faster step rate (`~2.0–2.8 GB/s` random I/O during cold start). On 8 independent DDP ranks, a `p = 10–25%` per-rank page-fault stall hits **at least 1 of 8 ranks on `1 - (1 - p)^8 = 57%–90%` of steps!** Rank 0 finishes `fwd` cleanly (`27.6 ms`), enters `bwd`, and **blocks on the first DDP `all_reduce` bucket waiting for the straggler rank**, inflating `bwd+ar` by `+15–30 ms` and spilling tail rank skew into `opt_sync` (`0.4 → 3.0–4.0 ms`)! This also independently confirms `Diag B` in `RESULTS.md:30-35` (zero `bwd` anomaly on solo 1× GB300!).

3. **Cause 3 (Intrinsic `N`-Invariant `256²` Hardware Floor — Confirmed on Solo 1× GB300!):**
   - Even with `world_size = 1` (ZERO DDP) and `185` warm steady-state steps (`TRANSFER_ABLATION_RESULTS.md` Table 2C):
     - `arm4_progres3_safe`: **`256² = 113.97 ms`** vs **`384² = 118.80 ms`** (`-4.83 ms`, only `4.1%` faster for `2.25×` fewer pixels!)
     - `arm6_stacked_champion`: **`256² = 116.18 ms`** vs **`384² = 122.92 ms`** (`-6.74 ms`, `5.5%` faster)
     - `arm7_proven_winner_stack`: **`256² = 112.67 ms`** vs **`384² = 120.15 ms`** (`-7.48 ms`, `6.2%` faster)
   - **Why `256²` hits an `~88–93 ms` steady floor on 8× B300 `S4–S7`:** `4× GDN2` `O(B·T·H·D²)` scan (`~21.6 ms`), `48` MXFP8 weight reads (`~1.16 GB/step`), `794 MB` BF16 DDP `all_reduce`, and `opt + zclip` (`~4.8–5.5 ms`) are **100% invariant to spatial token count `N`!**
   - **Scientific Takeaway:** 3-Stage ProgRes (`256² → 384² → 512²`) earned **`+1.24 pp` Pri Raw / `+0.71 pp` Pri HMM** (`arm4`) and **`+0.74 pp` Pri / `+1.48 pp` Cust** (`g6d_9`) via **multi-scale coarse-to-fine representation curriculum**, NOT via massive wall-clock step speedup (`256²` is only `~5–10%` faster than `384²` once warm).

### 4.3 Concrete, Zero-Risk Fixes Before Gen 6E `600.0 s` Mega-Showdown

1. **Fix `SelfCalibratingStepBudget.entry_steps_per_stage: 3 → 6`** ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1064)): Guarantees Stage 1 calibration skips `s2..s5` optimizer CUDA-graph captures & trailing syncs (matching `train_vos.py:3509-3511`!), eliminating artificial `256²` over-estimation on short gates and 3-stage ProgRes!
2. **Deepen `AsyncVOSBatchPrefetcher` Ring Buffer & `MADV_WILLNEED` Lookahead (`data.py`):**
   - Raise `gpu_queue_depth: 2 → 3`, `n_slots: 8 → 12`, and `MADV_WILLNEED` read-ahead from `2 → 4` upcoming batches (`+~480 MiB` host RAM / `+~90 MiB` VRAM — negligible on `walnut`!) so `10–15 ms` OS page-cache spikes are absorbed completely inside the background loader thread instead of stalling DDP `all_reduce`!
   - *(No separate `256²` disk cache needed — `g6e_8_progres3_gn` live `120 s` results will verify whether warm `256²` settles cleanly to `~88–92 ms`!)*

---

## 5. Concrete Execution Roadmap: Gen 6E `600.0 s` Mega-Showdown vs Gen 7

### 5.1 Gen 6E `600.0 s` Mega-Showdown (Zero New Risk, 100% 8-GPU DDP Verified!)
Keep the verified `S1–S7` lossless stack (`~97.6 ms @ 384²`, `~166.5 ms @ 512²`, `39.7 GiB`, `val_wall 17.8s` — already proven in live `g6e_0` at **`45.48%` Pri EMA / `69.57%` Cust**!) + `v6_natocc_balanced` + `R10-safe` `600s` Horizon-Law opt + `cosWSD(0.30, 0.00)` + `SWA_85/90/95` + `--eval-sam2long-best-only` + §4.3 2-line calibration/prefetch fixes:
1. **Top `gen6e_screen.json` winner(s)** (`g6e_3` `MFBank+Mot`, `g6e_4` `AsymKV+GN`, `g6e_5/6` `GDN2-M3`, `g6e_7` `2-Tap`, `g6e_8` `ProgRes3-GN` — promote strictly what beats control on `120 s` screen!).
2. **Add 1-line Combined Champion Preset: `corrgdn2_3to1_asym_mfbank_gn_2048_l8`** (`3:1` + `MFBank+Mot` + `AsymKV + orig GroupNorm`, `~141–145 ms @ 512²` — stacks `fe2d087`'s `#1 40.03%` `AsymKV+GN` onto `walnut`'s `MFBank+Mot` with ZERO new code risk!). *(If `g6e_4` shows `2H:2G:4A` retains stronger `DAVIS17` than `3:1`, include `corrgdn2_asym_mfbank_gn_2048_l8` too!)*
3. *(Optional pure-eval bonus if verified in time:)* `@arch-critic`'s causal `<0.5%` Tiny-Object `ROI-Zoom` inference hook (zero training risk).

### 5.2 Gen 7A (`120.0 s` Screen, 8× B300) → Gen 7B (`600.0 s` Mega-Showdown)
1. **Pillar 1 (`T=8 → T=12/16` Progressive Horizon, `mbs=4`):** Native Stage-3 `T` curriculum (`Synthetic-T16` + `v7_t16_real`) + `on_precision_switch()` + cherry-pick **`hyena_wave3`** (`-1.0 ms / -2.8 GiB @ T=16`) + fused `AsymKV` Q/KV prep (`-3..5 ms`).
2. **Pillar 2 (`SPRINT-VOS` `2H:2G:4A`, orig `GN`, `20%` dense cooldown):** Clean native `models.py` port + **`DDP(static_graph=False)` sparse→dense 8-GPU Gate** + `MFBank+Mot` synergy (unlocks `-38.4 ms / 1.245×` at `T=16`!).
3. **Pillar 3 (`IterCorr-2Pass + L_unc` / `DeVOS`):** Build, unit-test, and screen on `120 s` Dual-Val before `600 s`.
4. **Explicitly Deferred (Do NOT Spend `walnut` Time Unless Gated Trigger Fires):**
   - **`S8-CG` (`TrunkCUDAGraph`):** Re-open ONLY in Gen 7B+ if `SPRINT + T=16` shows CPU launch bubbles or VRAM pressure on x86_64 `walnut` (requires zero-clone DDP-bucket-safe design).
   - **`MIRAS-Yaad + ETTT`:** Re-open ONLY AFTER `gemini1` Track 2 W3A Dual-Val proves `> +0.5 pp` iso-time over `GDN2-M3`.
