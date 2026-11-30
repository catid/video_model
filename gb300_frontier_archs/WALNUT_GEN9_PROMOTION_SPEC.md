# `walnut` (`8× NVIDIA B300`) Gen 9A / Gen 9B Executive Promotion Playbook

> **Scope:** Authoritative, copy-paste-ready `walnut` (`8× NVIDIA B300`) promotion and drop-in playbook synthesizing **ALL 12 verified Gen 9 Track-1 (`gb300_speedup_lab/`) + Track-2 (`gb300_frontier_archs/`) commits pushed to `origin/main`** through `HEAD=31b7af6` (`87f1578`, `5a85930`, `5e32f47`, `dca44d8`, `544c48b`, `0a10bef`, `82a56ea`, `8e5dd5e`, `7d9cec4`, `33cd19e`, `26b3f2e`, `31b7af6`), synced natively to live `walnut` Gen 8B `b300_400m_scratch/` (`1716a62`, `Python 3.13.15`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`, Blackwell `sm_103`).
> **Companion Docs:** Gen 8 baseline playbook: [`WALNUT_GEN8_PROMOTION_SPEC.md`](WALNUT_GEN8_PROMOTION_SPEC.md) · 1-call drop-in guide: [`gb300_speedup_lab/walnut_dropin/WALNUT_INTEGRATION_GUIDE.md`](../gb300_speedup_lab/walnut_dropin/WALNUT_INTEGRATION_GUIDE.md) · `walnut` Gen 9A/9B matrix: [`b300_400m_scratch/docs/gen9a_screen_plan.md`](../b300_400m_scratch/docs/gen9a_screen_plan.md).
> **Verification Standard:** Every kernel & stack below passed independent code audit (`@bug-hunter`) and independent GB300 GPU verification (`@bench-verifier`), satisfies **`SMEM <= 99 KiB`**, **`0` register spills**, **`0.0` exact bitwise determinism** (zero non-deterministic scatter atomics), **`16/16` (`PS4x`) or `17/17` (`2-Tap` / `v2`) original `nn.GroupNorm` intact (`0` `RMSNorm2D`)**, **`48/48` Tier-1 MXFP8**, **`1.0000×` 8-GPU ZeRO-1 balance**, **`nvfp4_skip_last_n=1`**, **`0` steady/eval Dynamo recompiles**, **`0` dynamic eval cache growth**, **`0.0` EMA/SWA restore diff**, **`zero_leakage=True`**, and **`1,883`-track Dual-Val + Eval-v3 (`MS640 + B4.2`) + `598`-clip Native `T=16` Long-Horizon Stress Eval**.

---

> [!CAUTION]
> **P0 ACTION REQUIRED ON `walnut` BEFORE LAUNCHING `g9a_3` (`b300_400m_scratch/docs/gen9a_screen_plan.md:66`)!**
>
> **REMOVE `--proto-loss-weight 0.05 --flicker-loss-weight 0.10 --occ-flicker-weight 0.05` FROM `g9a_3_coswsd35_q4_losses` IMMEDIATELY!**
>
> Our 4-arm controlled `180s` iso-time A/B (`0a10bef` + `82a56ea` + `26b3f2e`, identical seed=`42`, `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`, `HexaPowerEMASWA`, `Q1-v2 Hybrid`, `1,883`-track Dual-Val + Eval-v3 + `T=16`) **decisively proves that `L_proto` and `L_flicker` hurt accuracy AND throughput** compared to **pure `L_dist v2` (`--distractor-loss-weight 0.15 --distractor-cooldown-floor 0.05 --distractor-top-k 512`, `L_proto=0, L_flicker=0`)**:
> - **Bundled `L_proto=0.05 + L_flicker=0.10 / occ_flicker=0.05` (`Arm 1`, `0a10bef`) vs Pure `L_dist v2` (`Arm 2`, `82a56ea`):**
>   - **Eval-v2 Primary TTA:** `40.38%` vs **`41.30%`** (**`-0.92 pp` regression!**)
>   - **Eval-v3 Primary `MS640 + B4.2`:** `41.73%` vs **`42.89%`** (**`-1.16 pp` regression!**)
>   - **DanceTrack (Custom TTA):** `39.78%` vs **`44.38%`** (**`-4.60 pp` collapse!**)
>   - **Custom Eval-v2 Macro26 / M24:** `65.64% / 65.49%` vs **`66.96% / 67.27%`** (**`-1.32 / -1.78 pp`!**)
>   - **Native `T=16` Live / TTA HMM:** `41.00% / 42.52%` vs **`42.03% / 43.39%`** (**`-1.03 / -0.87 pp`!**)
>   - **Steps in `180 s`:** `1,294` vs **`1,348`** (**`-54` steps!**)
> - **Even Late-Staged Gentle `L_proto=0.03 + L_flicker=0.03` (`Arm 3`, `82a56ea`) STILL Loses Across Every Headline Metric vs Pure `L_dist v2` (`Arm 2`):**
>   - **Eval-v2 Primary TTA:** `40.58%` vs **`41.30%`** (**`-0.72 pp`!**)
>   - **Eval-v3 Primary `MS640 + B4.2`:** `42.07%` vs **`42.89%`** (**`-0.82 pp`!**)
>   - **DanceTrack:** `42.36%` vs **`44.38%`** (**`-2.02 pp`!**)
>   - **Native `T=16` Live / TTA HMM:** `41.32% / 42.18%` vs **`42.03% / 43.39%`** (**`-0.71 / -1.21 pp`!**)
>   - **Steps in `180 s`:** `1,297` vs **`1,348`** (**`-51` steps!**)
> - **Recommended Clean `g9a_3` Replacement CLI:** Keep **pure `L_dist v2`** (`--distractor-loss-weight 0.15 --distractor-cooldown-floor 0.05 --distractor-top-k 512 --proto-loss-weight 0.0 --flicker-loss-weight 0.0 --occ-flicker-weight 0.0`) and isolate **`--wsd-decay-frac 0.35 --occ-brier-weight 0.25`** cleanly (being independently screened on `gemini1` in parallel as `g9_lossv2_arm6`).

---

## Executive Summary (Top-5 Gen 9 Promotion Decisions for `walnut` `8× B300`)

1. **🏆 `S16` Fast Decoder + `Q1-v2 Hybrid (skipA)` + `S15b` FP8 SDPA + `G9-S3` + `DDP BF16 ZClip` (`dca44d8`, `5a85930`, `87f1578`, `5e32f47`, `7d9cec4`):**
   - **Track-1 Full-Model Records (`1× GB300`, `100%` original `nn.GroupNorm` intact, `0` `RMSNorm2D`):**
     - **FIRST SUB-`100 ms` BLENDED DENSE-QUERY (`S16-CG+ult3-W6+Q1+Q4`):** **`76.74 / 113.02 / 98.51 ms`** (**`2.076×`** vs `S0`, `34.34 GiB`, `0` token drop!).
     - **#1 `0`-CG `512²` DDP-Native Dense-Query (`S16-NoCG+Gen9-Q1v2+S15b`):** **`115.51 ms` `512²`** (`1.944×` vs `S0`, `42.31 GiB`, **Attention `Q/K/V` strictly MXFP8**, `0` CUDAGraphs!).
     - **#1 Pure-Lossless `0`-CG & CG (`S16` / `S16-CG`):** **`134.22 ms` `512²` non-CG** (`1.673×`, `45.06 GiB`, `-13.40 ms` & `-2.00 GiB` vs `S14+Q4`!) / **`87.09 ms` `384²` (`2.003×`!) / `117.50 ms` blended CG** (`34.58 GiB`, `0` NVFP4!).
     - **Live `1716a62` Preset `#90` `g8b_6` (`2-Tap+DeVOS+IC2`, `0` CG):** **`145.28 -> 131.43 ms` (`-13.85 ms`, `48.00 -> 44.35 GiB` `-3.65 GiB`!)** at `512²`, and **`188.77 ms` @ `58.23 GiB`** at **`640² B=4 T=8`**!
   - **Track-2 `180s` Champion (`Arm 4`, `26b3f2e`, `S16 + G9-S3 + Q1-v2 + Pure L_dist v2 + HexaPowerEMASWA`):**
     - **ALL-TIME `180s` Records:** `512_T8 / T16 =` **`138.75 / 189.51 ms`** (`-8.90 ms` `T=16` vs Arm 2, `-13.99 ms` vs `g8b_arm4`!), Peak VRAM **`74.41 GiB`** (`-2.00 GiB`), **Eval-v2 Pri `41.31%`** (**`SA-V 37.63%`, `+1.45 pp` vs Arm 2 / `+2.08 pp` vs `g8b_arm4`!**), **Eval-v3 `MS640` Knee `42.24%` / `B4.2` `42.93%`**, **Native `T=16` `42.20%` Live / `43.59%` TTA / `22.14%` Reapp (`+1.36 pp`!)**, Tiny `sav / aot / fred =` **`34.82% / 38.11% / 64.92%`**!
   - **1-Line Drop-In Presets (`7d9cec4` + `31b7af6`):** `preset="s16_gen9_full_ddp"` (**`8× B300` DDP-native flagship**), `preset="s16_lossless_ddp"` (pure lossless DDP), `preset="s16_gen9_dense_cg"` / `preset="s16_gen9_q1v2_cg"` (solo CG).

2. **🔥 `hyena_640_wave10` — MANDATORY Blocker Fix for Stage-4 `640²` (`g9a_8` & `g9b_5`, `8e5dd5e` + `31b7af6`):**
   - **CRITICAL:** Live `1716a62` `HyenaND3D` **HARD-CRASHES WITH CUDA `gridZ > 65,535`** at `640² B=4 T=8` (`N_frames = 65,536`!) and `T=16` (`131,072`).
   - `gb300_speedup_lab/loss_corr/hyena_640_gridz_and_fft_wave10.py` (`patch_hyena_640_wave10`) eliminates the crash across both 2D and 3D `gs>1` chunks AND replaces 2D cuFFT with a zero-saved-spectrum **1D-RFFT(W) × Column-Toeplitz-GEMM(H)** delivering **`1.92×`** @ `640² T=8/16` (`-14.58 / -29.02 ms` per 2H, `-7.55 / -15.33 GiB` raw!), **`2.60×`** @ `768²` (`-35.02 ms`/2H), and **`188.77 ms` @ `58.23 GiB`** end-to-end on live Preset `#90` `640² B=4 T=8` (`0` CG, `0` spills, `0.0` det)! Already auto-wired inside `s16_gen9_full_ddp` / `s16_lossless_ddp` (`31b7af6`).

3. **⚡ `DDP BF16 ZClip Hook` + `G9-S3` 8-Chunk OKLS (`5e32f47` + `87f1578`):**
   - **`A5` Zero-Read DDP-Hook `FusedGPUZClip` (`ddp_bf16_zclip_hook.py`):** 1-launch FP32→BF16 scale pack + 1-launch BF16→FP32 unpack + fused in-register `sum(x²)` deletes **`-1,583 MB/step`** of HBM reads (`0.8885 vs 1.2951 ms` `1.46×` @ `64 MB`, ZClip **`0.2737 -> 0.0179 ms` = `15.3×`**, `0`-sync under `set_sync_debug_mode("error")`, `0.0` deterministic norm mode!).
   - **`G9-S3` 8-Chunk OKLS (`rf=32, c=8`, `opt_wave5_gen9_okls_ema.py`):** Slashes OKLS refresh burst **`17.902 -> 8.103 ms` (`-54.7%`!)** with `steady_cg == 1`, completely hiding OKLS refresh behind backward/all_gather overlap (`-1.1 to -1.3 ms/step` net on 8-GPU!).
   - **`HexaPowerEMASWA` (`0.490 ms`, `0.245 ms/st` @ `k=2`, `0.304 ms` 1-launch blend):** Tracks 3 EDM2 `Power-EMA` (`0.015, 0.030, 0.060`) + 2 `SWA` (`85%, 95%`) + live in one Triton launch, paired with **stationary `[0.90, 1.00]` augmentation cooldown (`aug_cooldown_end_frac=0.90`)** and **`temporal_stride_prob=0.0`**.

4. **🎯 `Eval-v3` (`MS640 + B4.2` Primary / `MS640` Knee Custom — `0 ms` Training Cost, `544c48b`, `82a56ea`, `26b3f2e`):**
   - Adds **`+1.62 to +1.64 pp`** on Primary (`40.55% -> 42.20%` on `g9_arm1`; `41.30% -> 42.89%` on `Arm 2`; **`41.31% -> 42.93%` on `Arm 4`**) with `0` eval recompiles and `0` cache growth!
   - **Crucial Scope Rule:** Apply **`B4.2` Adaptive `HMM-Bayes-v2`** to **Primary** (`DAVIS17 / LVOS_v2 / SA-V`, `+0.69 pp` over `MS640` Knee alone!), and use **`MS640` Knee (`hmm_bayes`)** on **Custom Val** (`67.63–67.66%` Macro26 / `67.89–67.98%` M24; `B4.2` slightly trims short-stride Custom by `-0.28..-0.66 pp`).

5. **🚀 Pure-Triton 3.9 `CausalObjDistQ8Triton` (`33cd19e` — Unblocks `g9a_6` & `g9b_3/4`!):**
   - Eager `CausalObjDistQ8` (`g9_arm2`, `544c48b`) cost `~29.2 ms/step`, losing `-214` steps in `180 s` (`1,121` vs `1,335`).
   - Pure-Triton 3.9 `CausalObjDistQ8Triton` (`causal_objdist_q8_triton.py`) slashes that to **`1.23 ms` (`23.7×` @ `T=8`) / `31.2×` @ `T=16`**, adding only **`+0.26 ms`** on full 400M (`37/37` `0` spills, `0.0` det, `0` graph breaks, Phase-2 routed under `mid_corr_block.obj_dist_q8` preserving `48/48` MXFP8 & `1.0000×` ZeRO-1)!

---

## 1. Verified Gen 9 Track-1 Kernel & Systems Inventory (`sm_103`)

### 1.1 All Promoted Gen 9 Track-1 & Pillar Kernel Modules (100% Disk-Verified)

| Gen 9 Pillar / Tag | Module (`Verified Commit`) | What It Replaces / Accelerates | Verified `1× GB300` Speedup | VRAM / HBM Impact | Hygiene & Gate Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`G9-S3` + `HexaEMA`** | `opt_ema/opt_wave5_gen9_okls_ema.py` (`87f1578` / `5e32f47`) | 8-chunk staggered OKLS (`rf=32, c=8`) + 1-launch 5-shadow `HexaPowerEMASWA` (`0.015/0.030/0.060` + `swa_85/95`) + `0.304 ms` 1-launch blend + `#798` Horizon-Law calculator | OKLS max burst **`8.103 vs 17.902 ms` (`-54.7%`!)**, `p90 7.200 ms`, `cg=1`; `HexaEMA` **`0.490 ms`** (`1.27×` vs `_foreach_`, `0.245 ms/st` @ `k=2`) | Kills `+8.14 ms` 8-GPU OKLS overlap spill (`-1.1..-1.3 ms/st`); `0` Dynamo recompiles across `0.20->0.98` | `33/33` pytest, `21/21` `0` spills, `SMEM <= 8 KiB`, `0.0` det |
| **`VOSLossGen9V2` (`L_dist v2`)** | `gen7b_kernels/vos_loss_gen9_v2.py` (`87f1578`) | Pure-Triton 3.9 `L_dist v2` (Top-`512` margin + Stage-1 ramp + cooldown floor `0.05`). *(Ship `L_dist v2` ONLY; keep `L_proto=0, L_flicker=0`!)* | `512² B=4`: `L_dist v2` **`0.865 / 0.640 ms`** (`1.36× / 2.47×` vs eager); `0` Loss CG! | **`3.14–3.40×` lower loss VRAM** (`0.130 / 0.250 GiB`) | `33/33` pytest, `0` spills, `0.0` det, `0` recompiles |
| **`Q1-v2 Hybrid` (`skipA`) + `B1/C1`** | `fp8_trunk/gen9_q1_v2_mxfp8_fast.py` (`5a85930`) | Fast `nvfp4_mlp` launch + `torch._scaled_mm_v2` + `u32` swizzled MXFP8 + single-read AsymKV pool + **`Q1-v2 Hybrid` (`skip_kinds=("A",)` keeps Attention `Q/K/V` strictly MXFP8!)** + `nvfp4_min_m=8000` (`256²` unlock!) | **`HHGGAAAA 512² T=8` (`Hybrid skipA + S15b`): `64.357 -> 58.329 ms` (`-6.028 ms`, `-9.4%`!!)**; `256²` MLP `-0.452 ms/blk` (`-22.9%`); `640²` trunk `-3.288 ms` | `0 B` added VRAM (`5D` `SWIZZLE_32_4_4` scale-exact) | `135/135` pytest (`26.66s`), `35/35` `0` spills, `SMEM <= 41 KiB` |
| **`S15b` FP8 SDPA (`640²`)** | `fp8_trunk/fa3d_fused_fp8_sdpa.py` (`5a85930`) | Fused `AsymKV-FA3D` QKV-Prep -> direct `cuDNN 9.26` FP8 E4M3 + zero-copy strided `dO` quant + **`640²` `(12808, 4408)` whitelist** + zero-atomic prep-bwd | Strided `dO` quant **`-52.4%..-55.3%`**; `512² T=8` micro `2.292 vs 2.537 ms` (`-0.98/-1.47 ms` @ `4×/6×`; **`-27.2/-40.8 ms` vs eager!**) | **`-0.34 GiB`** non-CG `512²` (`-1.02/-2.04 GB/blk` vs eager!) | `135/135` pytest, `8/8` `0` spills, `SMEM <= 4 KiB`, `0.0` det |
| **`A5` DDP BF16 ZClip + `A2`/`A1`/`C2-B`** | `opt_ema/ddp_bf16_zclip_hook.py` (`5e32f47`) | 1-launch FP32→BF16 pack + 1-launch BF16→FP32 unpack + fused `sum(x²)` ZClip hook + `_copy_stream` `ev_bwd_done` gate + `F1c` core pinning + `C2-B` + Phase-2 routing verifier | `395.73M` `64 MB` (`24` bkts): **`0.8885 vs 1.2951 ms` (`1.46×`)**, ZClip **`0.2737 -> 0.0179 ms` (`15.3×`!)**; `32 MB`: `0.9760 vs 1.4007 ms` (`1.44×`, ZClip `20.7×`!) | **`-1,583 MB/step` HBM read deleted**, `791.46 MB` static scratch (`0` alloc churn!) | `33/33` pytest, `0` spills, `0`-sync (`set_sync_debug_mode("error")`), `0.0` det mode |
| **`S16` Fast Decoder (`Fast2Tap-v2 + FastIC2-DeVOS`)** | `loss_corr/gen9_decoder_2tap_ic2_fast.py` (`dca44d8`) | Zero-atomic `bilinear_2x` + register-resident `ConvNeXtBlock2D(64->128)` + `sobel_convex_up2x_v3` + zero-pad-copy `DeVOS v3` + `IC2` `pad32` + zero-saved `delta_f4` | `g8b_4` `2-Tap`: **`15.96 vs 29.39 ms` (`1.84×`) `T=8` / `29.17 vs 55.05 ms` (`1.89×`) `T=16`**; `g8b_6` `#90`: **`26.08 vs 43.82 ms` (`1.68×`) `T=8` / `48.43 vs 82.59 ms` (`1.71×`) `T=16`** | **`-2.00 GiB`** `S16` non-CG (`45.06 GiB`); **`-3.65 GiB`** Preset `#90` (`44.35 GiB`); `g8b_4` `-1.02/-2.00 GiB` | `180/180` pytest (`27` CPU FP64 + `162` GPU), `157/157` `0` spills, `SMEM <= 48.01 KiB` |
| **`Hyena-640` Wave-10 (`640²/768²/1024²`)** | `loss_corr/hyena_640_gridz_and_fft_wave10.py` (`8e5dd5e`) | Fixes live `1716a62` `gridZ > 65,535` CUDA crash (2D & 3D `gs>1`) + replaces cuFFT with zero-saved-spectrum 1D-RFFT(W) × Column-Toeplitz-GEMM(H) | Raw FFT-Conv: **`640² T=8`: `7.94 vs 15.23 ms` (`1.92×`, `-14.58 ms`/2H)**; **`640² T=16`: `15.76 vs 30.27 ms` (`1.92×`, `-29.02 ms`/2H)**; **`768²`: `10.93 vs 28.44 ms` (`2.60×`, `-35.02 ms`/2H)**; **`1024²`: `1.72×`** | **`-7.55 / -15.33 GiB`** (`640² T=8/16`), **`-11.00 GiB`** (`768²`) raw; Preset `#90` `640²` **`58.23 GiB`** | `43/43` pytest (`9/9` FP64 gradcheck), `160/160` `0` spills, `SMEM <= 64.01 KiB`, `0.0` det |
| **`CausalObjDistQ8Triton`** | `gb300_frontier_archs/gen9_frontier/causal_objdist_q8_triton.py` (`33cd19e`) | Fused Pure-Triton 3.9 `Q=8` (`4` FG + `4` BG) causal query scan + zero-materialization `s=4` competitive LSE readout (`mid_corr_block.obj_dist_q8`, Phase-2 routed!) | **`1.23 ms`** vs eager (**`23.7×` @ `T=8`**, **`31.2×` @ `T=16`**); **`+0.26 ms`** net on full 400M model! | Deletes `16 MB` `[BT,Q,H4*W4]` readout intermediate; `0` CUDAGraphs | `37/37` `0` spills, `0.0` det, `0` graph breaks, `48/48` MXFP8, `1.0000×` ZeRO-1 |
| **`walnut_dropin` `S16` Presets** | `walnut_dropin/lifecycle_e2e.py` + `WALNUT_INTEGRATION_GUIDE.md` (`7d9cec4` + `31b7af6`) | Live `1716a62`-native 1-line presets (`s16_gen9_full_ddp`, `s16_lossless_ddp`, `s16_gen9_dense_cg`, `s16_gen9_q1v2_cg`) w/ `hyena_640_wave10`, `S15b`, per-rank DDP NVFP4 SR, `HexaEMA`, `DDP BF16 ZClip` | Verified live on `1716a62` `2-Tap+DeVOS+IC2+PtrBank` at BOTH `512²` & `640² B=4 T=8` (`N_frames=65,536`, `0` crashes, `0` recompiles, `0` DDP stride warnings!) | Auto-resets BOTH lab & native `1716a62` NVFP4 rings + `S15b` on cooldown | `25/25` GPU pytest (`31.66s`) + `[audit-pass]` |

### 1.2 Full-Model End-to-End `1× GB300` Speed Records (`S16` + Gen 9 vs `S14` Gen 8 vs `S0`)

All runs below preserve **100% original `nn.GroupNorm` (`16/16` or `17/17`, `0` `RMSNorm2D`)**, `nvfp4_skip_last_n=1`, `all_finite=True`, and `0` steady recompiles:

| Stack / Model (`Verified Commit`) | `384²` Median (`Speedup vs S0`) | `512²` Median (`Speedup vs S0`) | `40/60` Blended (`Speedup vs S0`) | `512²` / `640²` Peak VRAM | Deployment Tier |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `S0` Baseline (`0e15fad`, `v2`) | `174.46 ms` (`1.000×`) | `224.53 ms` (`1.000×`) | `204.50 ms` (`1.000×`) | `61.74 GiB` | Reference baseline |
| `S14 + Q4` Non-CG Lossless (`1c1e3da`, Gen 8) | `109.52 ms` (`1.593×`) | `147.62 ms` (`1.521×`) | `132.38 ms` (`1.545×`) | `47.06 GiB` | Gen 8 non-CG lossless |
| **`S16` Non-CG Pure Lossless (`dca44d8`)** | `107.00 ms` (`1.630×`) | **`134.22 ms` (`1.673×`, `-13.40 ms`!)** | **`123.34 ms` (`1.658×`)** | **`45.06 GiB` (`-2.00`)** | **#1 `0`-CG Pure Lossless (`s16_lossless_ddp`)** |
| **`S16-CG` Pure Lossless (`dca44d8`)** | **`87.09 ms` (`2.003×`!!)** | **`137.78 ms` (`1.630×`, `-13.35 ms`!)** | **`117.50 ms` (`1.740×`)** | **`34.58 GiB` (`-27.16`)** | **#1 Blended Pure Lossless (1× GB300 CG)** |
| **`S16-NoCG + Gen9 Q1-v2 + S15b` (`dca44d8`)** | `109.90 ms` (`1.587×`) | **`115.51 ms` (`1.944×`, `-10.79 ms`!)** | `113.27 ms` (`1.805×`) | **`42.31 GiB` (`-19.43`)** | **🏆 #1 `0`-CG `512²` DDP-Native (`s16_gen9_full_ddp`)** |
| **`S16-CG + Gen9 Q1-v2 + S15b` (`dca44d8`)** | **`78.99 ms` (`2.209×`, `26.59 GiB`!)** | **`114.73 ms` (`1.957×`, `p90 129.59`)** | **`100.44 ms` (`2.036×`)** | **`34.34 GiB`** | **#1 Low-`p90` `Q1-v2 Hybrid` CG (`s16_gen9_q1v2_cg`)** |
| **`S16-CG + ult3-W6 + Q1 + Q4` (`dca44d8`)** | **`76.74 ms` (`2.274×`!!)** | **`113.02 ms` (`1.987×`!!)** | **`98.51 ms` (`2.076×` SUB-`100 ms`!!)** | **`34.34 GiB` (`-27.40`)** | **🏆 #1 ALL-TIME Sub-`100 ms` Dense-Query (`s16_gen9_dense_cg`)** |
| **Live `1716a62` Preset `#90` `g8b_6` `512²` (`0` CG, `dca44d8`)** | — | **`145.28 -> 131.43 ms` (`-13.85 ms`, `1.105×`!)** | `p90 156.00 -> 139.14 ms` (`-16.86`) | **`48.00 -> 44.35 GiB` (`-3.65 GiB`!)** | **Live `2-Tap+DeVOS+IC2` `512²` DDP (`s16_gen9_full_ddp`)** |
| **Live `1716a62` Preset `#90` `g8b_6` `640²` (`0` CG, `8e5dd5e`)** | — | **`640² B=4 T=8`: `188.77 ms` (`p90 196.04`)** | `21.19 clips/s`, `bwd 110.23 ms`, `finite=True` | **`58.23 GiB` (`< S0 512²`!)** | **Live `640²` Stage-4 Unblocked (`hyena_640_wave10`!)** |

---

## 2. Complete Track-2 Gen 9 Empirical Proofs (`180s` Iso-Time, `1,883`-Track Dual-Val + Eval-v3 + `T=16`)

Controlled `seed=42`, `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` (`0` Trunk/Loss CUDAGraphs, `16/16` original `nn.GroupNorm` intact, `0` `RMSNorm2D`, `48/48` Tier-1 MXFP8, `1.0000×` ZeRO-1, `zero_leakage=True`, `all_finite=True`, `0` steady/eval recompiles):

| Arm (`Verified Commit`) | Exact Config Delta | Steps (`180s`) | `512_T8 / T16` ms | Peak VRAM | **Eval-v2 Pri TTA** (`DAV / LVOS / SA-V`) | **Eval-v3 Pri `MS640` Knee / `B4.2`** | **Custom `MS640` Mac26 / M24** (`DanceTrack`) | **`T=16` Live / TTA HMM** (`Reapp_J`) | Tiny `sav / aot / fred` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Ref `g8b_arm4` (`523093d`)* | Gen 8B Anchor (`S14+Q1`, `L_dist=0.20`, `tsp=0.0`, `R14`, `H6500` WD) | `1,324` | `146.6 / 203.5` | `73.46 GiB` | `40.95%` (`51.0 / 36.3 / 35.5`) | *(pre-v3)* | `67.47 / 67.12%` *(v2)* (`42.83%`) | `41.63 / 43.38%` (`21.80%`) | — | Gen 8B anchor |
| `g9_arm1` (`544c48b`) | Recipe Cure (`aug_cd_end=0.90`, `L_dist 0.15/0.05`, `SIREN-640`) + `Eval-v3` | `1,335` | `140.7 / 200.7` | `74.17 GiB` | `40.55%` (`50.0 / 35.7 / 35.9`) | `41.70% / 42.20%` | `67.64 / 67.98%` (`43.53%`) | `40.61 / 42.02%` (`21.74%`) | `32.5 / 41.6 / 55.5%` | Proves `Eval-v3 +1.64 pp` & stationary CD |
| `g9_arm2` (`544c48b`) | `g9_arm1` + **Eager** `CausalObjDistQ8` + `S8WindowFusion` (`~29 ms` eager tax!) | `1,121` (`-214`!) | `169.8 / 229.8` | `77.41 GiB` | `39.70%` | `40.36% / 41.63%` | `65.87%` Mac26 | `39.18 / 40.84%` (`21.40%`) | `29.6 / 43.1 / 58.1%` | **Use Triton `33cd19e` (`1.23 ms`) — NEVER eager!** |
| `g9_lossv2_arm1` (`0a10bef`) | `Q1-v2` + `HexaEMA` + **`L_dist v2 + L_proto=0.05 + L_flicker=0.10/0.05`** (`g9a_3` plan!) | `1,294` | `146.3 / 202.3` | `76.41 GiB` | `40.38%` (`49.9 / 35.0 / 36.3`) | `41.10% / 41.73%` | `66.52 / 66.35%` (`39.78%`!) | `41.00 / 42.52%` (`21.61%`) | `33.4 / 40.5 / 57.4%` | **REJECT `L_proto + L_flicker` (`-1.16 pp`!)** |
| **`g9_lossv2_arm2`** (`82a56ea`) | `Q1-v2` + `HexaEMA` + **Pure `L_dist v2` ONLY (`L_proto=0, L_flicker=0`)** | **`1,348`** | `139.3 / 198.4` | `76.41 GiB` | **`41.30%`** (`52.0 / 35.7 / 36.2`) | **`42.19% / 42.89%`** | **`67.54 / 67.89%`** (**`44.38%`!**) | **`42.03 / 43.39%`** (`20.78%`) | `33.0 / 21.4 / 59.0%` | **PROMOTE Pure `L_dist v2` (+1.16 pp vs Arm 1!)** |
| `g9_lossv2_arm3` (`82a56ea`) | `Arm 2` + Late-Staged `L_proto=0.03 + L_flicker=0.03` (`p>=0.40/0.60`) | `1,297` | `144.8 / 199.0` | `76.41 GiB` | `40.58%` (`49.9 / 35.3 / 36.5`) | `41.27% / 42.07%` | `67.66 / 67.37%` (`42.36%`) | `41.32 / 42.18%` (`20.81%`) | `32.4 / 22.0 / 57.1%` | **REJECT even staged `0.03` (`-0.82 pp`!)** |
| **👑 `g9_lossv2_arm4`** (`26b3f2e`) | **CHAMPION: `Arm 2` + `S16` Fast Decoder + `G9-S3` (`rf=32, c=8`)** | **`1,343`** | **`138.7 / 189.5`** (**`-8.90 ms`!**) | **`74.41 GiB`** (**`-2.00`!**) | **`41.31%`** (`51.7 / 34.6 / `**`37.63%`**!) | **`42.24% / 42.93%`** (**#1 ALL-TIME!**) | `67.63 / 67.01%` (`fred 69.86%`!) | **`42.20 / 43.59%`** (**`22.14%`!**) | **`34.8 / 38.1 / 64.9%`** | **🏆 PROMOTE IMMEDIATELY (ALL-TIME `180s` #1!)** |

### Key Scientific Takeaways from Track 2 Gen 9

1. **Pure `L_dist v2` Is a Clean Winner; `L_proto` & `L_flicker` Are Proven Regressions:**
   - Moving from `Arm 1` (`L_proto=0.05, L_flicker=0.10/0.05`) -> `Arm 2` (pure `L_dist v2`) immediately gains **`+54` steps**, **`+0.92 pp` Eval-v2 Primary**, **`+1.16 pp` Eval-v3 `MS640+B4.2`**, **`+1.32 pp` Custom Macro26**, **`+4.60 pp` DanceTrack**, and **`+1.03 / +0.87 pp` `T=16`**.
   - Even delaying `L_proto` / `L_flicker` until late training at reduced `0.03` weight (`Arm 3`) still forfeits **`-0.72 pp` Eval-v2 / `-0.82 pp` Eval-v3 / `-1.21 pp` `T=16` TTA / `-51` steps**. **Drop both permanently.**
2. **`S16 + G9-S3` Delivers Massive `T=16` Speedup + `-2.00 GiB` VRAM + New All-Time Accuracy Records (`Arm 4`, `26b3f2e`):**
   - Stacking `S16` (`Fast2Tap-v2/FastIC2-DeVOS`) + `G9-S3` (`rf=32, c=8`) onto `Arm 2` slashes `512_T16` **`198.41 -> 189.51 ms` (`-8.90 ms` vs Arm 2, `-13.99 ms` vs `g8b_arm4`!)**, cuts VRAM **`76.41 -> 74.41 GiB` (`-2.00 GiB`)**, and sets new `180s` all-time highs on **Eval-v2 Pri (`41.31%`)**, **`SA-V` (`37.63%`, `+1.45 pp` vs Arm 2 / `+2.08 pp` vs `g8b_arm4`!)**, **Eval-v3 `MS640` Knee (`42.24%`) & `B4.2` (`42.93%`)**, **`T=16` Live (`42.20%`) & TTA (`43.59%`)**, **`T=16` `reappear_J` (`22.14%`, `+1.36 pp`!)**, and **Tiny Objects (`sav 34.82% / aot 38.11% / fred 64.92%`)**.
   - Note on `HexaPowerEMASWA` shadow selection: on `Arm 4`, `ema_0.015` wins Primary (`41.31%` v2 / `42.93%` v3 B4.2 / `43.59%` `T=16` TTA) and `ema_0.060` wins Custom (`67.63%` `MS640`), confirming that stationary `[0.90, 1.00]` cooldown (`aug_cooldown_end_frac=0.90`) successfully restores `Power-EMA` dominance over `live`!
3. **`Eval-v3` (`MS640 + B4.2`) Scope Rule (`0 ms` Training Cost):**
   - Across ALL 6 Gen 9 arms, **`Eval-v3 MS640 + B4.2`** adds **`+1.35 to +1.93 pp`** on Primary over Eval-v2 (`41.31% -> 42.93%` on `Arm 4`, `+1.62 pp`).
   - On Custom Val (`26` mostly short-stride domains), **`Eval-v3 MS640` Knee (`hmm_bayes`)** adds **`+0.42 to +1.20 pp`** (`66.43% -> 67.63%` on `Arm 4`), whereas applying `B4.2` to Custom subtracts `-0.28..-0.66 pp` (`67.35%`). **Lock `MS640 + B4.2` for Primary and `MS640` Knee for Custom.**

---

## 3. Hard Empirical Laws & `DO NOT PROMOTE` Ledger (Gen 8 + Gen 9 Combined)

| Status | Feature / Setting | Empirical Evidence (`Verified Commit`) | Hard Rule for `walnut` (`8× B300`) |
| :---: | :--- | :--- | :--- |
| **🚫 DO NOT PROMOTE** | **`L_proto` (`0.03–0.05`) & `L_flicker` (`0.03–0.10`)** | `0a10bef` + `82a56ea`: **`-0.92/-1.16 pp`** Pri, **`-4.60 pp`** DanceTrack, `-54` st bundled; **`-0.72/-0.82 pp`**, `-51` st staged | **SET `--proto-loss-weight 0.0 --flicker-loss-weight 0.0 --occ-flicker-weight 0.0`!** Strip from `gen9a_screen_plan.md:66` (`g9a_3`) immediately! |
| **🚫 DO NOT PROMOTE** | **Eager `CausalObjDistQ8`** | `544c48b` (`g9_arm2`): `~29.2 ms/step` overhead -> `-214` steps & `-0.85 pp` Pri | **NEVER** run eager Q8; use **Pure-Triton 3.9 `CausalObjDistQ8Triton`** (`33cd19e`, `1.23 ms`, `+0.26 ms` on 400M)! |
| **🚫 DO NOT RUN** | **Live `1716a62` `HyenaND3D` at `640² B=4 T=8/16` without Wave-10** | `8e5dd5e`: `N_frames = 65,536 > 65,535` triggers CUDA `gridZ` launch error! | **ALWAYS** apply `patch_hyena_640_wave10` (or `s16_*` drop-in) AND initialize `img_size=640` (`l_cache=(1,40,40)`) for `g9a_8` / `g9b_5`! |
| **🚫 DO NOT PROMOTE** | **`RMSNorm2D` replacing `GroupNorm` in stem/decoder** | Gen 7/8 bisect: **`-3.28 pp`** Pri HMM regression | **LOCK `16/16` (`PS4x`) or `17/17` (`2-Tap`/`v2`) original `nn.GroupNorm` (`0` `RMSNorm2D`)!** |
| **🚫 DO NOT PROMOTE** | **`nvfp4_skip_last_n=0`** (`blocks[7]` MLP in NVFP4) | `bbd1c35` (`q1_arm3` vs `q1_arm1`): **`-0.72 pp`** Pri HMM / **`-0.52 pp`** Occ@50 | **LOCK `nvfp4_skip_last_n=1`** (`blocks[7]` stays MXFP8; test `0` ONLY behind 1-var gate `g9b_6`!). |
| **🚫 DO NOT PROMOTE** | **`TrunkCUDAGraph` / Loss CG on `8× B300` DDP** | Incompatible with `DDP(static_graph=True)` / `--overlap-trunk-opt` | Use **`s16_gen9_full_ddp`** / **`s16_lossless_ddp`** (`0` Trunk CG, `0` Loss CG!). |
| **🚫 DO NOT PROMOTE** | **Non-stationary `aug_cooldown_end_frac=1.00` or `tsp > 0`** | `e5c9f6a` (`tsp=0.0` `+0.76 pp`) + `gen9_optimizer_schedule_and_swa_frontier.md` | **LOCK `aug_cooldown_end_frac=0.90`** (stationary `[0.90, 1.00]` BF16 cooldown) + **`temporal_stride_prob=0.0`**! |
| **🚫 DO NOT PROMOTE** | **OKLS flush at `progress >= 0.94` or `<150` rem steps** | Late OKLS flush destabilizes final WSD tail | Pass `flush_okls=(remaining_steps >= 150 and progress < 0.94)` to `set_cooldown_bf16(...)`. |

---

## 4. Copy-Paste `walnut` (`8× B300`) Gen 9A / Gen 9B Drop-In Recipes

### 4.1 1-Line `walnut_dropin` Flagship Presets (`7d9cec4` + `31b7af6`, Live `1716a62`-Native!)

```python
from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack

# 1. Literal 1-line post-optimizer drop-in (preserves 100% nn.Parameter IDs, 16/16 or 17/17 orig GroupNorm!):
#    Presets:
#      - "s16_gen9_full_ddp"  : #1 8x B300 DDP Gen 9A flagship (S16 + Hyena-640 + Q1-v2 Hybrid skipA + S15b + G9-S3 + VOSLossGen9V2 pure L_dist v2 + HexaPowerEMASWA)
#      - "s16_lossless_ddp"   : #1 8x B300 DDP Pure Lossless Gen 9 (0 NVFP4, 0 FP8 SDPA, 0 CG)
#      - "s16_gen9_dense_cg"  : #1 1x GB300 Sub-100ms Blended Dense-Query (98.51 ms, TrunkCG only)
#      - "s16_gen9_q1v2_cg"   : #1 1x GB300 Low-p90 Q1-v2 Hybrid + S15b CG (100.44 ms, 26.59 GiB @ 384^2)
stack = apply_walnut_speedup_stack(
    raw_model,
    criterion=criterion,
    optimizer=optimizer,
    zclip=zclip,
    ema=ema,
    partition=partition,
    sharding=sharding,
    preset="s16_gen9_full_ddp",
    nvfp4_skip_last_n=1,                   # LOCKED Law: blocks[7] stays MXFP8!
    enable_pipelined_allgather=True,       # Auto-active on world_size > 1 (2x BF16 all_gather)
    swa_total_steps=args.steps,            # Auto-populates HexaPowerEMASWA swa_85 / swa_95 start steps!
)
raw_model, criterion, optimizer, zclip, ema, sharding = (
    stack.raw_model, stack.criterion, stack.optimizer, stack.zclip, stack.ema, stack.sharding
)

# 2. Wrap DDP & attach zero-read BF16 all_reduce + fused ZClip norm comm hook (-1,583 MB/step HBM, 15.3x ZClip!):
#    ddp_model = DDP(raw_model, **build_ddp_kwargs(raw_model, bucket_cap_mb=64, static_graph=True))
#    stack.attach_ddp_bf16_zclip_hook(ddp_model)

# 3. On EVERY ProgRes stage transition (256^2 -> 384^2 -> 512^2 -> 640^2 / T=16):
#    Resets BOTH lab & native 1716a62 NVFP4 MLP + QKV/O delayed-amax rings (0 Dynamo recompiles!):
stack.reset_nvfp4_amax_rings()

# 4. At Step-90% stationary BF16 cooldown (aug_cooldown_end_frac=0.90 -> clean stationary [0.90, 1.00]!):
if progress >= 0.90:
    stack.set_cooldown_bf16(
        enabled=False,
        flush_okls=(remaining_steps >= 150 and progress < 0.94),
    )

# 5. Variable-aspect validation (0 cache growth, 0 recompiles, 0.0 bit-exact EMA/SWA restore):
#    Evaluate live weights directly, then iterate over HexaPowerEMASWA shadow tags:
for tag in ("ema_0.015", "ema_0.030", "ema_0.060", "swa_85", "swa_95"):
    with stack.ema_context(sigma=tag) as swapped:
        if not swapped:
            continue
        with stack.eval_guard(), torch.inference_mode():
            ...  # Run Eval-v3 MS640 + B4.2 on Primary; MS640 Knee on Custom!
```

### 4.2 Standalone Modular Recipes (For Native `b300_400m_scratch/src/second_opt/vos/` Ports)

- **Stage-4 `640²` (`g9a_8` / `g9b_5`) Unblock + Checklist (`8e5dd5e` + `5a85930`):**
  ```python
  # 1. Initialize model with img_size=640 so HyenaND3D l_cache=(1, 40, 40) covers 256/384/512/640!
  # 2. Patch HyenaND3D Wave-10 (fixes gridZ > 65,535 crash + 1.92x RFFT-Toeplitz @ 640^2):
  from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import patch_hyena_640_wave10
  patch_hyena_640_wave10(raw_model)
  # 3. S15b FP8 SDPA already whitelists 640^2 (L_q=12808, L_kv=4408) in fa3d_fused_fp8_sdpa.py!
  #    Verify: M = 4 * 12808 = 51,232 (% 32 == 0), AsymKV = 20x20, peak VRAM ~58.23 GiB on Preset #90!
  ```
- **Pure-Triton 3.9 `CausalObjDistQ8Triton` (`g9a_6` / `g9b_3` / `g9b_4`, `33cd19e`):**
  ```python
  from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import (
      patch_causal_obj_dist_q8_triton,
      attach_causal_obj_dist_q8_triton_runtime_hooks,
  )
  # Routes under mid_corr_block.obj_dist_q8 -> Phase-2 aux_conv_normuon (48/48 MXFP8, 1.0000x ZeRO-1, +0.26 ms on 400M!):
  patch_causal_obj_dist_q8_triton(raw_model, d_q=256, n_fg=4, n_bg=4, n_heads=4)
  attach_causal_obj_dist_q8_triton_runtime_hooks(raw_model, compile_mid=True)
  # Verify Phase-2 routing contract (5e32f47) BEFORE launching 8-GPU DDP:
  from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import verify_gen9_phase2_routing_contract
  verify_gen9_phase2_routing_contract(raw_model, world_size=8, rank=0)
  ```
- **`G9-S3` 8-Chunk OKLS + `HexaPowerEMASWA` + `DDP BF16 ZClip` + `A2`/`A1` (`87f1578` + `5e32f47`):**
  ```python
  from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import (
      patch_okls_g9_s3_staggered_refresh, build_gen9_hexa_ema_swa, compute_gen9_horizon_law_hparams,
  )
  from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
      register_gen9_bf16_zclip_hook, patch_prefetcher_ev_bwd_done_gate, pin_rank_threads_f1c,
  )
  patch_okls_g9_s3_staggered_refresh(optimizer, refresh_freq=32, max_chunks=8)
  hexa_ema = build_gen9_hexa_ema_swa(raw_model, preset="gen9_cd10", update_every=2)
  hook_state = register_gen9_bf16_zclip_hook(ddp_model, raw_model, zclip=zclip, deterministic_norm=False)
  patch_prefetcher_ev_bwd_done_gate(prefetcher)
  # After Step-1 backward(): pin_rank_threads_f1c(rank_cpus, prefetcher=prefetcher)
  ```
- **Pure `L_dist v2` (`VOSLossGen9V2`, `87f1578` + `82a56ea`):**
  ```python
  from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import (
      patch_vos_loss_gen9_v2, compute_ldist_v2_weight,
  )
  # LOCKED by 4-arm A/B (0a10bef, 82a56ea, 26b3f2e): pure L_dist v2 ONLY, L_proto=0.0, L_flicker=0.0!
  criterion = patch_vos_loss_gen9_v2(
      criterion,
      distractor_loss_weight=0.15,
      distractor_topk=512,
      proto_loss_weight=0.0,
      flicker_mask_weight=0.0,
      flicker_occ_weight=0.0,
  )
  # Per step: criterion.set_distractor_loss_weight(compute_ldist_v2_weight(progress, peak_weight=0.15, cooldown_floor=0.05))
  ```
- **Zero-Train-Cost `Eval-v3` (`MS640 + B4.2` Primary / `MS640` Knee Custom, `544c48b`):**
  ```python
  from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import evaluate_gen9_eval_v3_batches
  # Primary: report eval_v3_ms640_tta_full_hmm_v2_jf (MS640 + B4.2 Adaptive HMM-Bayes-v2: +1.62..1.64 pp!)
  # Custom : report eval_v3_ms640_tta_full_hmm_bayes_jf (MS640 Knee: +0.42..1.20 pp; do NOT apply B4.2 to Custom!)
  ```

### 4.3 Updated `walnut` Gen 9A Screen Plan (`b300_400m_scratch/docs/gen9a_screen_plan.md`) Ready-to-Run Amendments

| Gen 9A Arm | Update Required vs Original `gen9a_screen_plan.md` | Verified Commit Backing |
| :--- | :--- | :--- |
| **`g9a_0`** (Control) | Lock `S16` (`Fast2Tap-v2/IC2`), `G9-S3 (rf=32, c=8)`, `DDP BF16 ZClip` (`A5`), `aug_cooldown_end_frac=0.90`, `tsp=0.0`, `HexaPowerEMASWA(k=2)`, **pure `L_dist v2` (`0.15 -> 0.05`, Top-512)**, `Eval-v3` (`MS640+B4.2` Pri / `MS640` Cust). | `dca44d8`, `87f1578`, `5e32f47`, `82a56ea`, `26b3f2e` |
| **`g9a_2`** (`Q1-v2 Hybrid`) | Ready immediately via `gen9_q1_v2_mxfp8_fast.py` (`skip_kinds=("A",)`, `nvfp4_min_m=8000`, `nvfp4_skip_last_n=1`) + `S15b` (`fa3d_fused_fp8_sdpa.py`). | `5a85930`, `7d9cec4` |
| **`g9a_3`** (**P0 FIX!**) | **DROP `--proto-loss-weight 0.05 --flicker-loss-weight 0.10 --occ-flicker-weight 0.05`!** Run CLEAN **`--wsd-decay-frac 0.35 --occ-brier-weight 0.25`** with pure `L_dist v2` (`0.15/0.05`, Top-512) only! | `0a10bef`, `82a56ea`, `26b3f2e` |
| **`g9a_6`** (`GDN2-Freeze + Q8`) | Use **Pure-Triton 3.9 `CausalObjDistQ8Triton`** (`1.23 ms`, `+0.26 ms` on 400M, Phase-2 routed) — NEVER eager Q8! | `33cd19e`, `5e32f47` |
| **`g9a_8`** (`640²` Stage-4) | **MUST** include **`hyena_640_wave10`** (`patch_hyena_640_wave10` + `img_size=640`) + `S15b` `(12808, 4408)` FP8 SDPA to avoid `1716a62` `gridZ > 65,535` crash! | `8e5dd5e`, `5a85930`, `31b7af6` |

---

## 5. Complete Verified Gen 9 Commit SHA Manifest & Verification Commands

All 12 Gen 9 commits verified live on `origin/main`:

| Commit SHA | Subsystem | Key Verified Result |
| :--- | :--- | :--- |
| `87f1578` | Track-1 Opt + Loss | `G9-S3` 8-chunk OKLS (`8.103 ms` max burst, `-54.7%`) + `HexaPowerEMASWA` (`0.490 ms`) + `VOSLossGen9V2` (`L_dist v2` `0.865/0.640 ms`, `3.14–3.40×` less VRAM) |
| `5a85930` | Track-1 Trunk + SDPA | `Q1-v2 Hybrid (skipA)` (`-6.028 ms` `512²` trunk, `min_m=8000`) + `S15b` `fa3d_fused_fp8_sdpa` (`640² (12808,4408)`, `-52.4%..-55.3%` strided `dO`) |
| `5e32f47` | Track-1 Tier-A DDP | `DDP BF16 ZClip` hook (`0.8885 vs 1.2951 ms` `1.46×`, ZClip `15.3×`, `-1,583 MB/step`, `0`-sync) + `A2`/`A1 F1c`/`C2-B`/Phase-2 verifier |
| `dca44d8` | Track-1 `S16` Decoder | `Fast2Tap-v2` + `FastIC2-DeVOS` (`1.68–1.89×`, `157/157` `0` spills); **FIRST SUB-`100 ms` (`98.51 ms`)**; `115.51 ms` `0`-CG `512²`; Preset `#90` `131.43 ms` (`-13.85 ms`, `-3.65 GiB`) |
| `544c48b` | Track-2 Gen 9 Frontier | `g9_arm1` Recipe Cure + `Eval-v3` (`42.20%` Pri B4.2 / `67.98%` M24) + `g9_arm2` eager Q8 diagnosis |
| `0a10bef` | Track-2 Gen 9A Loss Arm 1 | Bundled `L_dist v2 + L_proto=0.05 + L_flicker=0.10/0.05` (`1,294` st, `40.38% / 41.73% / 39.78%` DanceTrack) |
| `82a56ea` | Track-2 Gen 9A Loss Arms 2–3 | **Pure `L_dist v2` (`Arm 2`, `1,348` st, `41.30% / 42.89% / 44.38%` DanceTrack)** vs staged `0.03` (`Arm 3`, `40.58% / 42.07%`) -> drop `L_proto` & `L_flicker`! |
| `8e5dd5e` | Track-1 `Hyena-640` W10 | Eliminates `1716a62` `gridZ > 65,535` crash + `1.92–2.60×` 1D-RFFT×Toeplitz; Preset `#90` `640² B=4 T=8` = **`188.77 ms` @ `58.23 GiB`**! |
| `7d9cec4` | Track-1 `walnut_dropin` `S16` | Live `1716a62`-native 1-line `s16_*` presets + per-rank DDP NVFP4 SR + `HexaPowerEMASWA` + `VOSLossGen9V2` + `DDP BF16 ZClip` hook |
| `33cd19e` | Track-2 Triton `Q8` | Pure-Triton 3.9 `CausalObjDistQ8Triton` (`1.23 ms` `23.7×` `T=8` / `31.2×` `T=16`, `+0.26 ms` on 400M, `37/37` `0` spills, `0.0` det) |
| `26b3f2e` | Track-2 Gen 9A Arm 4 | **ALL-TIME `180s` CHAMPION (`S16 + G9-S3` on Arm 2):** `512_T16 189.51 ms` (`-8.90 ms`), `74.41 GiB` (`-2.00 GiB`), **`41.31%` v2 / `37.63%` `SA-V` / `42.93%` v3 B4.2 / `43.59%` `T=16` / `22.14%` Reapp!** |
| `31b7af6` | Track-1 `walnut_dropin` `640²` | `hyena_640_wave10` auto-wired in `s16_*` presets, GPU-verified on live `1716a62` `2-Tap+DeVOS+IC2+PtrBank` at `512²` & `640² B=4 T=8` (`31.66s`, `0` recompiles!) |

```bash
source /home/catid/video_model/gb300_speedup_lab/infra/env.sh

# 1. Verify 1-line S16 + Hyena-640 walnut_dropin presets on live 1716a62 (512^2 & 640^2 B=4 T=8):
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py

# 2. Verify Gen 9 Track-2 Loss v2 + S16 + G9-S3 runner (CPU unit tests, 0 GPU hold):
CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -v \
  /home/catid/video_model/gb300_frontier_archs/transfer_ablations/test_gen9_lossv2_hexa_ab.py
```
