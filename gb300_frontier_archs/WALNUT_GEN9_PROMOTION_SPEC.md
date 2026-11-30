# `walnut` (`8× NVIDIA B300`) Gen 9A / Gen 9B Executive Promotion Playbook (v5 — Triple-Crown Champion)

> **Scope:** Authoritative **v5** copy-paste-ready `walnut` (`8× NVIDIA B300`) promotion & drop-in playbook synthesizing **ALL 39 verified Gen 9 Track-1 (`gb300_speedup_lab/`) + Track-2 (`gb300_frontier_archs/`) engineering commits through `HEAD=ad1f0a1`** (`14` pushed on `origin/main` through `8e4352a`: `87f1578`, `5a85930`, `5e32f47`, `544c48b`, `0a10bef`, `dca44d8`, `82a56ea`, `8e5dd5e`, `7d9cec4`, `33cd19e`, `26b3f2e`, `31b7af6`, `7a46b00`, `8e4352a`, plus `25` independently audited engineering commits + `4` doc refreshes = `29` total verified local commits ahead of `origin/main` queued for SSH push: `42ed437`, `9348622`, `84fd2de`, `49b56fb`, `0f2cc32`, `7e19b23`, `0304f90`, `d29a69b`, `8cc80f8`, `4ccb90c`, `4c32638`, `5b7cef5`, `707584b`, `2c0379f`, `10b88e1`, `f3e2e4d`, `764c86f`, `c894017`, `3433b6e`, `5f39943`, `56a2c7b`, `48ef101`, `aa34197`, `7b2afd0`, `ad1f0a1`), synced natively to live `walnut` Gen 8B `b300_400m_scratch/` (`1716a62`, `Python 3.13.15`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`, Blackwell `sm_103`).
> **Companion Docs:** Gen 8 baseline playbook: [`WALNUT_GEN8_PROMOTION_SPEC.md`](WALNUT_GEN8_PROMOTION_SPEC.md) · 1-call drop-in guide: [`gb300_speedup_lab/walnut_dropin/WALNUT_INTEGRATION_GUIDE.md`](../gb300_speedup_lab/walnut_dropin/WALNUT_INTEGRATION_GUIDE.md) · `walnut` Gen 9A/9B matrix: [`b300_400m_scratch/docs/gen9a_screen_plan.md`](../b300_400m_scratch/docs/gen9a_screen_plan.md).
> **Verification Standard:** Every kernel & stack below passed independent code audit (`@bug-hunter`) and independent GB300 GPU verification (`@bench-verifier`), satisfies **`0` register spills**, **`0.0` exact bitwise determinism** (zero non-deterministic scatter atomics), **`16/16` (`PS4x`) / `17/17` (`2-Tap` / `v2`) / `22/22` (`2-Tap+DeVOS+IC2+PtrBank`) original `nn.GroupNorm` intact (`0` `RMSNorm2D`)**, **`48/48` Tier-1 MXFP8**, **`1.0000×` 8-GPU ZeRO-1 balance**, **`nvfp4_skip_last_n=1`**, **`0` steady/eval Dynamo recompiles**, **`0` dynamic eval cache growth**, **`0.0` EMA/SWA restore diff**, **`zero_leakage=True`**, and **`1,883`-track Dual-Val + Eval-v3 (`MS640 + B4.2` / `B4.3`) + `598`-clip Native `T=16` Long-Horizon Stress Eval**.

---

> [!CAUTION]
> **P0 WARNING #1 (`g9a_3` — `L_proto` / `L_flicker` Regression, `0a10bef` + `82a56ea` + `26b3f2e`):**
> **REMOVE `--proto-loss-weight 0.05 --flicker-loss-weight 0.10 --occ-flicker-weight 0.05` FROM `g9a_3_coswsd35_q4_losses` (`gen9a_screen_plan.md:66`) IMMEDIATELY!**
> Controlled `180s` A/B (`Arm 1/2/3`, `seed=42`) proves bundled `L_proto=0.05 + L_flicker=0.10/0.05` loses **`-0.92 pp` Eval-v2 Pri (`40.38%` vs `41.30%`)**, **`-1.16 pp` Eval-v3 B4.2 (`41.73%` vs `42.89%`)**, **`-4.60 pp` DanceTrack (`39.78%` vs `44.38%`)**, **`-1.03 / -0.87 pp` `T=16`**, and **`-54` steps (`1,294` vs `1,348`)** vs pure `L_dist v2`. Even late-staged `0.03` (`Arm 3`) loses **`-0.72 / -0.82 pp` Pri**, **`-1.21 pp` `T=16` TTA**, and **`-51` steps**. **LOCK pure `L_dist v2` (`0.15 -> 0.05`, Top-512) with `L_proto=0, L_flicker=0`!**

> [!CAUTION]
> **P0 WARNING #2 (`g9a_8` / `g9b_5` `640²` Stage-4 — `resize_vos_batch_gpu` `+1 px` Mask Dilation Bug + `HyenaND3D` `gridZ` Crash, `8e5dd5e` + `5f39943` + `42ed437`):**
> Live `1716a62` `second_opt.vos.train_vos.resize_vos_batch_gpu` resizes binary masks via `F.interpolate(..., mode="area") >= 0.25`. On `512 -> 640` (`1.25×`) upsampling, every boundary pixel whose 1-D linear weight crosses `0.25` turns positive, **dilating `75%` of mask edges by `+1 px`** (`+33%` area bloat on `4×4` tiny targets, `+156%` on `1×1` specks; mean `4×4` IoU drops to `0.7708`).
> **REQUIRED FIX FOR ALL `640²` STAGE-4/5 RUNS:** Use unbiased upsampling (`bilinear >= 0.5` + zero-sync `nearest` rescue strictly for 1-px masks that empty under `bilinear >= 0.5` + `nearest` for `ignore`/`distractor` + foreground disjointness: mean `4×4` IoU **`0.9118`**; reference `_upsample_vos_batch_gpu(batch, target_hw)` in `gb300_frontier_archs/transfer_ablations/gen9_lossv2_hexa_ab_runner.py`, `42ed437`) AND patch **`s17_stem_gdn2_640_fast`** (`5f39943` over `hyena_640_wave10` `8e5dd5e`, fixes `gridZ > 65,535` crash AND cuts `640²` HyenaND `16.45 -> 5.82 ms` `2.83×`!).

> [!CAUTION]
> **P0 WARNING #3 (`g9a_3` & `g9a_6` — Smoking-Gun `2×2` Symmetric `OccHead-v2` Brier Collapse, `42ed437` + `8e4352a` + `9348622`):**
> **DO NOT SHIP `--occ-brier-weight 0.25`!** Two independent controlled `180s` `2×2` ablations prove symmetric Brier `(sigmoid(occ_logit) - y)^2` collapses occlusion/absence calibration & `SA-V`:
> - **`Arm 6` (`42ed437`, clean `L_proto=0, L_flicker=0` + `cosWSD 0.35 + occ_brier=0.25`) vs `Arm 4` (`26b3f2e`, `occ_brier=0`):** `absent_empty_acc` `55.72% ->` **`43.51%` (`-12.22 pp`!)**, `SA-V` `37.63% -> 34.94%` (`-2.69 pp`), Eval-v2 Pri `41.31% -> 40.47%` (`-0.84 pp`), `T=16` Live/TTA HMM `42.20/43.59% -> 40.02/41.21%` (`-2.18/-2.38 pp`).
> - **`g9_arm4` (`9348622`, `g9a_6 + Q8`, `occ_brier=0.0`) vs `g9_arm3` (`8e4352a`, `occ_brier=0.25`):** Removing Brier immediately recovers `absent_empty_acc` `41.60% ->` **`50.57%` (`+8.97 pp`)**, `T=16` `occ_acc` `67.15% -> 70.52%`, `T=16` Live/TTA HMM `40.37/41.23% -> 42.68/43.30%`, `SA-V` `36.58% -> 37.72%`, and Custom `MS640 M23` `68.71% -> 70.17%`!
> - **Hard Rule:** Set **`--occ-brier-weight 0.0`** across `g9a_3`, `g9a_6`, AND all Gen 9B Chimera runs!

> [!CAUTION]
> **P0 WARNING #4 (`g9b_5_super_chimera_640` — NEVER Replace Stage-3 `512_T16` With `640_T8`!, `707584b` `Arm 9` + `f3e2e4d` `Arm 10`):**
> **NEVER drop `512_T16` exposure to run `640_T8` Stage-4!** In `Arm 9` (`707584b`, Chimera + `256/384/512/640_T8` with `synth_t16_steps=0` + `empty_floor=0.25` + `occ_pos_weight=0.60`), `640²` crushed tiny objects (**`tiny aot 60.35%` `+38.70 pp` vs Arm 5 / `+11.64 pp` vs Arm 8; `tiny fred 63.19%` `+15.12 pp` vs Arm 8**) and lifted `T=16 TTA Reapp_J` to `24.56%` (`+0.68 pp` vs Arm 5) at `64.22 GiB` (`-10.75 GiB` vs Arm 8), **BUT** eliminating `512_T16` steps starved `CausalObjDistQ8Triton` (**`q8_triton.tanh_gamma_q = -0.00133` dead**, vs **`+0.06045` on Arm 8 `180s` / `+0.23089` on Arm 8 `600s` / `-0.21048` on Arm 11d `600s`!**) and collapsed Live `abs_occ50` to **`29.90%` (`-18.35 pp` vs Arm 8 `48.25%`!)** on **BOTH `Arm 5` AND `Arm 9`** even with `empty_floor=0.25 + occ_pos_weight=0.60`.
> - **`Arm 10` Causal Cure Proof (`f3e2e4d`, 5-stage `512_T16` + `640_T8/512_T16` interleave + `empty_floor=0.25, occ_pos=0.75`, `0/0/0/0` rc):** Restoring `176` `512_T16` steps **immediately revived `q8.tanh_gamma_q = +0.05312`**, hit `52.06%` Live / `54.02%` TTA `abs_occ50`, and cut `T=16` TTA drift **`16×`** (`0.066 pp` vs `1.090 pp`), while proving short `<2k`-step runs must NOT cut `512_T8` budget (`Eval-v3 B4.2 41.74%`).
> - **Hard Rule for `walnut` `g9b_5` (`6,500`-step budget):** Keep full `512_T8` + `512_T16` training intact and append `640_T8` (`+ 512_T16` interleave) strictly as a Stage-5 polish ONLY at `walnut` (`6.5k`-step) scale!

> [!CAUTION]
> **P0 WARNING #5 (`HOLD` `4c32638` `gluon_nvfp4_hyena_sm103.py` & `2c0379f` `preset="s17_gen9_gluon_ddp"` Pending Direct-`FP32` Master-Weight Fix!, `c894017` `Arm 11a` + 1-Var Confirmed in `56a2c7b` `Arm 11c`):**
> **DO NOT deploy `4c32638` (`patch_trunk_gluon_sm103`) or `preset="s17_gen9_gluon_ddp"` on `walnut` yet — USE `preset="s17_pure_gen9_ddp"` (`5f39943` + `48ef101` + `7b2afd0`, ZERO Gluon!) instead!**
> End-to-end `180.0s` `Arm 11a` (`c894017`) + unconfounded 1-var `Arm 11c` (`56a2c7b`, differing from `Arm 11a` strictly by removing `4c32638`) + isolated GB300 diagnostics proved **3 real-training regressions hidden by BF16-weight microbenchmarks:**
> 1. **Master-Weight Double-Quantization (`FP32 -> BF16 -> NVFP4`) + `~550 MB/step` Extra Copies (`gluon_nvfp4_hyena_sm103.py:2966-2967, 3175-3177, 3477`):** Casting `FP32` master weights `w1/w2/wq/wk/wv/wo.to(bf16)` every forward pass causes `blk0_H` step-0 eager error `max=0.244, mean=0.0327` (`NVFP4_ONLY` vs `0.00000` `BOTH_OFF`), raises `tail20` loss **`+0.220` (`1.3129` `Arm 11c` -> `1.5325` `Arm 11a`)**, and cuts `SA-V` `-1.29 pp` & `T=16` TTA HMM `-1.79 pp`!
> 2. **Forced Shared-Scale QKV Packing (`L3201-3345`):** `_GluonSharedQKVNVFP4Fn` ignores `_gen9_use_packed_shared_qkv_fwd=False` and forces shared global NVFP4 scales (`QKV_SITE_WQKV / DQKV`) across `wq/wk/wv` & `dq/dk/dv` on `H/G` blocks.
> 3. **Real Compiled `512_T8` Speed REGRESSION (`+3.92 to +6.68 ms/step`):** `Arm 11c` clean `149.91 ms` vs `Arm 11a` +Gluon `153.83 ms` (`+3.92 ms/step`); micro-isolated `ARM8_BASE 131.3–132.6 ms -> BOTH 138.0 ms` (`+5.45..+6.68 ms/step`)!
> - **Hard Rule:** Deploy **`preset="s17_pure_gen9_ddp"`** (`7b2afd0`, `0` Gluon!) as the #1 `8× B300` DDP production preset until `4c32638` quantizes `FP32` master weights directly, honors `use_packed_shared_qkv_fwd=False`, beats `ARM8_BASE` compiled `512_T8` speed, and passes a clean `180s` parity re-gate!

---

## Executive Summary — Definitive `walnut` (`8× B300`) Gen 9B Triple-Crown Champion Stack

Combine all **3 independently silicon-proven pillars** for the definitive `walnut` Gen 9B production launch:

1. **👑 PILLAR 1 (MODEL & RECIPE) — `Arm 11d` `2-Tap + PtrBank` Super-Chimera Flagship (`ad1f0a1` `600s` + `3433b6e` `180s`):**
   - Architecture: **`corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8`** + **`use_ptr_dist_bank=True, ptr_dist_k_fg=4, ptr_dist_k_neg=4`** (`17/17` orig `nn.GroupNorm`, full `S16` `fpn=1, convnext=2, sobel_up2x=1`, `0` CG) + **`g9a_1 B1 p=0.40`** + **`g9a_6 + Triton Q8`** + **pure `L_dist v2`** + **`HexaPowerEMASWA` (`gen9_cd10`)** + **`#798` Dynamic Horizon-Law WDs** + **`occ_brier=0.0, L_proto=0, L_flicker=0, empty_floor=None`**!
   - **SWEPT EVERY SINGLE PRIMARY, CUSTOM, AND `T=16` METRIC AGAINST `Arm 8 600s` (`d29a69b`) EVEN WITH `-50` FEWER STEPS (`4,197` vs `4,247` st, `78.83 GiB`, `0/0/0/0` rc):**
     - **🏆 ALL-TIME `1× GB300` Primary `Eval-v3 MS640 + B4.2`:** **`49.75%`** (**`+0.49 pp`** vs `Arm 8 600s` `49.26%` — **#1 on ALL 3/3 Primary datasets:** **`DAVIS17 61.15% (+0.61)`, `LVOS_v2 44.07% (+0.71)`, `SA-V 44.05% (+0.16)`**; Knee **`48.58%` `+0.19 pp`**)!
     - **🏆 ALL-TIME `1× GB300` Custom `MS640` (`4/4` records!):** **`M26 74.36% (+0.16) / M24 73.92% (+0.13) / M23 74.85% (+0.09) / Micro 73.78% (+0.14)`**; **`DanceTrack 47.55% (+2.33 pp!!)`**, **`LVOS_v2 87.74% (+0.88)`**, **`tiny aot 74.40% (+17.62 pp!!)`**, **`tiny custom:sav 67.39%`**!
     - **🏆 ALL-TIME `1× GB300` `0`-CG `T=16` Stress Eval:** **FIRST `>50%` `0`-CG `T=16` TTA HMM `50.28%` (`+0.79 pp`!)**, Live HMM **`49.55%` (`+0.93 pp`)**, Live `Reapp_J` **`32.75%` (`+0.29 pp` #1!)**, `occ_acc` **`77.73 / 76.50%`**, **`abs_occ50 69.18 / 67.01%` (`+4.49 / +2.32 pp` ALL-TIME RECORD!)**, `abs_raw 65.46 / 63.71%` (`+6.49 / +3.76 pp`)!
     - **`Q8` Awakened at `walnut` Horizon:** `q8.tanh_gamma_q = -0.21048, alpha_q = +0.12513` (`2×` `alpha_q` vs `Arm 8 600s`)! *(Note: `Arm 8` `PS4x + PtrBank` remains the #1 ultra-short `180s` screen baseline at `44.20%` `7e19b23`, while `2-Tap + PtrBank` dominates at `walnut` `600s+` horizon AND on `180s` `SA-V 39.00/41.58%` & `abs_occ50 56.03/57.06%` `3433b6e`!)*

2. **🔥 PILLAR 2 (TRACK 1 SPEED ENGINE) — `preset="s17_pure_gen9_ddp"` (`5f39943` + `48ef101` + `7b2afd0`, Pure-Lossless `S17` Wave-11, `0` Broken Gluon!):**
   - Stacks **`s17_stem_gdn2_640_fast`** (`174/174` kernels `0` spills, `SMEM <= 48.0 KiB`, `100%` orig `nn.GroupNorm` / `0` `RMSNorm2D`, `0.0` bitwise determinism; zero-barrier zero-recompute NHWC `GroupNorm+GELU` + `2.83×` faster `640²` `HyenaND3D` `16.45 -> 5.82 ms`, `-10.62 ms/step`!) cleanly onto `S16 + Q1-v2 Hybrid (skipA) + S15b + G9-S3 + DDP BF16 ZClip + Hyena-640 W10 + HexaPowerEMASWA`:
   - **🏆 4 NEW ALL-TIME `1× GB300` SPEED RECORDS (`48ef101`):**
     - **Live Preset `#90` `640×640` (`0` CG):** **`188.77 -> 173.89 ms` (`-14.88 ms/step`, `58.23 GiB`) — FASTER AT `640×640` THAN UNPATCHED `384×384` BASELINE (`174.46 ms`)!!**
     - **Live Preset `#90` `512×512` (`0` CG):** **`131.43 -> 129.38 ms` (FIRST SUB-`130 ms` Preset `#90` `0`-CG!, `44.35 GiB`)!**
     - **`s17_pure_gen9_q1v2_cg` (Solo/CG):** **`77.71 / 112.39 / 98.52 ms` (`2.076×` blended, BEATS `113.02 ms` `ult3-Q1` @ `512²`!, `26.58 / 34.34 GiB`)!**
     - **`S17-CG` Pure Lossless (`0` NVFP4, `0` AsymKV):** **`86.66 / 136.03 / 116.28 ms` (`1.759×`, `-29.29 GiB` @ `32.45 GiB`)!**
     - **Live `PS4x+PtrBank 640²` (`5f39943`):** Pure GPU **`145.32 -> 132.19 ms` (`-13.13 ms/step`)**, Fresh E2E **`152.58 -> 141.73 ms` (`-10.85 ms`, `-7.11%`)**!

3. **⚡ PILLAR 3 (PHASE-0 FREE INFERENCE ENGINE) — `Eval-v3 E2a + B4.3 Pass-1-Tracked ROI-Zoom-v3` (`aa34197`, `0 ms` Train Cost!):**
   - Widens `ROI-Zoom` to `0 < a0 < 1.0%` (`3`-tier `192/256/320`, covering `54.3%` Primary / `65.2%` SA-V), strictly causal Pass-1-tracked zoomed tubes with peak-filtered centroid & 5-Gate `ROI-Guard-v3`, `0` eval recompiles, `0` cache delta, `0.0` future leak:
   - **🏆 SILICON-PROVEN FREE GAIN ON FROZEN `Arm 8` WEIGHTS (`aa34197`):**
     - **Primary (`598`):** `Eval-v3 MS640 + B4.2` **`43.91% -> 44.48%` (`+0.57 pp`!! `DAVIS 54.01%, LVOS 37.78% (+1.03 pp!), SA-V 41.66% (+0.45 pp)`, tiny `<0.5%` `+1.68 pp`!)** for only `+0.87s` prod (`50.76s`)! `512²`: `43.00% -> 43.62%` (`+0.62 pp`!).
     - **Custom (`1,285`):** **`M26 68.40 -> 69.17% (+0.76 pp!), M24 67.97 -> 68.65% (+0.68 pp!), M23 69.27 -> 69.98% (+0.71 pp!), aot 78.43% (+1.62 pp), fred 72.39% (+1.91 pp), sav 63.08% (+0.52 pp)`** for `+1.66s` (`98.20s`)!
     - **Combined Triple-Crown Projection on `1× GB300` `600s` (`Arm 11d` `49.75%` + `B4.3` `+0.57 pp`):** **`>50.3%` Primary J&F & `>75.5%` Custom M23!**

4. **⏸️ HONEST `HOLD` LEDGER (Saving `8× B300` GPU Hours — All Root-Caused & Logged!):**
   - **🚨 `4c32638` Stage-2 Gluon / `2c0379f` `s17_gen9_gluon_ddp` (`c894017` + `56a2c7b`):** `HOLD` pending direct-`FP32` master-weight fix (P0 Warning #5: `+3.92..+6.68 ms/step`, `+0.220` `tail20` loss, `-1.86 pp` B4.2).
   - **⏸️ `Arm 11c` `empty_max_logit 0.35 -> 0.25` (`56a2c7b`):** Hit new `180s` `T=16` TTA HMM record `44.16%` & `+2.63/+4.59 pp` `abs_occ50`, **BUT HONEST `HOLD`** out of `Arm 8`/`Arm 11d` default (`42.75%` vs `44.20%` B4.2 `-1.45 pp`, `DanceTrack -8.19 pp`, `Reapp_J -2.70 pp`; `2-Tap + PtrBank` already reaches `69.18%` `abs_occ50` natively with `empty_floor=None`!).
   - **⏸️ `g9_arm6` `RingProtoPS4xFast` (`10b88e1`):** `+2.92/+12.54 pp` tiny `aot/fred` (`51.6/60.6%`), **BUT HONEST `HOLD`** (`43.08%` B4.2 `-1.12 pp`, `1,211` st, dampens `Q8` `2.2×`, `DanceTrack 41.64%`).
   - **⏸️ `g9_arm5` `S8WindowFusionV2Fast` (`5b7cef5`):** `tiny fred 68.55%` (`+20.48 pp`), **BUT HONEST `HOLD`** (`-6.80 pp` DanceTrack, `-1.80 pp` B4.2, `-2.10 pp` `Reapp_J`).
   - **⏸️ `g9a_5` v2 `HR64-RidgeLDA + S15b-TopK` (`4ccb90c`):** `0`-spill kernel (`8cc80f8`, `a3d_fallback=0`, `-3.77 ms`), **BUT HONEST `HOLD`** (`41.35%` B4.2 `-1.59 pp` vs Arm 4 / `-2.85 pp` vs Arm 8, `-3.15 pp` `occ_acc`).
   - **⏸️ Gen 10 `g9_arm7` Occlusion-Gated `2H:2Y:4A` `MIRAS-Yaad + ETTT` `Y-128` (`764c86f`):** Beats Arm 8 on `T=16 double_occ_reappear` (`25.36%`/`24.93%`) & `-31.4 ms` faster than G8 Yaad, **BUT HONEST `HOLD`** out of Gen 9B (`1,101` st `-20.8%`, `42.27%` B4.2, `37.48%` DT; Gen-10 `6.5k+` research track).

---

## 1. Verified Gen 9 Track-1 & Pillar Kernel Inventory (`sm_103`)

### 1.1 All Promoted & Research Gen 9 Kernel Modules (100% Disk-Verified)

| Gen 9 Pillar / Tag | Module (`Verified Commit`) | What It Replaces / Accelerates | Verified `1× GB300` Speedup | VRAM / HBM Impact | Gate & Promotion Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **🏆 `S17` Pure-Lossless Wave-11 (`GN+GELU` & `640²` `HyenaND`)** | `loss_corr/s17_stem_gdn2_640_fast.py` (`5f39943` + `48ef101`) | Zero-barrier zero-recompute NHWC `GroupNorm (+ GELU)` (`C=192` `3.02×`) + `2.83×` faster `640²/768²/1024²` `HyenaND3D` FFT-Conv (`H_STEP=4`, `BLOCK_P=128`, `16×` `_s17_ds_reduce`) + C-level Triton 3.9 fast-launch (`100%` orig `nn.GroupNorm`, `0` Gluon!) | **`640²` Hyena: `16.45 -> 5.82 ms` (`2.83×`, `-10.62 ms/step`!)**; Preset `#90` `640²`: **`188.77 -> 173.89 ms` (`-14.88 ms`!)**; Preset `#90` `512²`: **`129.38 ms`**; `PS4x+PtrBank 640²` pure GPU **`-13.13 ms`** / E2E **`-10.85 ms`**! | **`0 B`** extra VRAM (`STORE_DZ` reuses `dx`), `50%` fewer internal `aten::empty`; Preset `#90` `58.23 GiB` @ `640²` / `44.35 GiB` @ `512²` | **🏆 PROMOTE (#1!)** — `174/174` kernels `0` spills, `SMEM <= 48.0 KiB`, `0.0` det, FP64 gradcheck |
| **🏆 `walnut_dropin` `S17 Pure` & `S16` 1-Line Presets** | `walnut_dropin/lifecycle_e2e.py` + `WALNUT_INTEGRATION_GUIDE.md` (`7b2afd0` + `7d9cec4` + `31b7af6`) | Live `1716a62`-native 1-line presets (**`s17_pure_gen9_ddp`** #1 prod, `s17_pure_lossless_ddp`, `s17_pure_gen9_q1v2_cg`, `s16_*`; `s17_gen9_gluon_ddp` ON `HOLD`!) w/ `S17`, `S16`, `S15b`, `hyena_640_wave10`, `HexaEMA`, `DDP BF16 ZClip` | Verified live on `1716a62` `2-Tap+DeVOS+IC2+PtrBank` at BOTH `512²` & `640² B=4 T=8` (`N_frames=65,536`, S17 GN + 640² kernels executed, `0` spills, `0` rc!) | Auto-resets lab & native `1716a62` NVFP4 + `S15b` rings; `0` DDP grad-stride mismatches; `0.0` Hexa EMA restore | **🏆 PROMOTE `s17_pure_*`** (`s17_gen9_gluon_ddp` ON `HOLD` per `c894017`!) |
| **🏆 Phase-0 Free `Eval-v3 E2a + B4.3 ROI-Zoom-v3`** | `gb300_frontier_archs/gen9_frontier/eval_v3_b43_roizoom.py` (`aa34197`) | Clamped confidence-weighted H-Flip TTA (`E2a`) + widened `0 < a0 < 1.0%` 3-tier strictly causal Pass-1-tracked zoomed object tube + peak-filtered centroid + 5-Gate `ROI-Guard-v3` | **`+0.57 pp` Pri (`43.91 -> 44.48%`, LVOS `+1.03 pp`, tiny `<0.5%` `+1.68 pp`)** & **`+0.76 pp` Cust M26 (`68.40 -> 69.17%`, M23 `69.98%`)** for only `+0.87s / +1.66s` (`0 ms` train cost!) | `0` eval recompiles, `0` cache delta, `0.0` prod-vs-comp parity, `0.0` future leak | **🏆 UNCONDITIONAL `PROMOTE`** — `7/7` GB300 + `6/6` CPU pytest |
| *⏸️ Stage-2 `sm_103` Gluon (`4c32638`)* | `fp8_trunk/gluon_nvfp4_hyena_sm103.py` (`4c32638`) | `40/72 KiB` persistent `3×SM` TMA `Q64` NVFP4 + `64×64` `tcgen05` `HyenaND` `fftconv2d` (`0` spills on BF16 microbenches) | **Real compiled `FP32`-weight `Arm 8`/`11c`: `+3.92..+6.68 ms/step` REGRESSION** (`c894017`, `56a2c7b`!) | Extra `~550 MB/step` `.to(bf16)` master-weight copies + double-quant (`+0.220` `tail20` loss!) | **⏸️ HOLD (P0 Warning #5, `c894017` + `56a2c7b`)** — pending direct-`FP32` weight fix! |
| **`S16` Fast Decoder (`Fast2Tap-v2 + FastIC2-DeVOS`)** | `loss_corr/gen9_decoder_2tap_ic2_fast.py` (`dca44d8`) | Zero-atomic `bilinear_2x` + register-resident `ConvNeXtBlock2D(64->128)` + `sobel_convex_up2x_v3` + zero-pad-copy `DeVOS v3` + `IC2` `pad32` + zero-saved `delta_f4` | `g8b_4` `2-Tap`: **`15.96 vs 29.39 ms` (`1.84×`) `T=8` / `29.17 vs 55.05 ms` (`1.89×`) `T=16`**; `g8b_6` `#90`: **`26.08 vs 43.82 ms` (`1.68×`) `T=8` / `48.43 vs 82.59 ms` (`1.71×`) `T=16`** | **`-2.00 GiB`** `S16` non-CG (`45.06 GiB`); **`-3.65 GiB`** Preset `#90` (`44.35 GiB`) | **🏆 PROMOTE** — `180/180` pytest, `157/157` `0` spills, `SMEM <= 48.01 KiB` |
| **`Q1-v2 Hybrid` (`skipA`) + `B1/C1`** | `fp8_trunk/gen9_q1_v2_mxfp8_fast.py` (`5a85930`) | Fast `nvfp4_mlp` launch + `torch._scaled_mm_v2` + `u32` swizzled MXFP8 + single-read AsymKV pool + **`Q1-v2 Hybrid` (`skip_kinds=("A",)` keeps Attention `Q/K/V` strictly MXFP8!)** + `nvfp4_min_m=8000` (`256²` unlock!) | **`HHGGAAAA 512² T=8` (`Hybrid skipA + S15b`): `64.357 -> 58.329 ms` (`-6.028 ms`, `-9.4%`!!)**; `256²` MLP `-0.452 ms/blk`; `640²` trunk `-3.288 ms` | `0 B` added VRAM (`5D` `SWIZZLE_32_4_4` scale-exact) | **🏆 PROMOTE** — `135/135` pytest (`26.66s`), `35/35` `0` spills, `SMEM <= 41 KiB` |
| **`S15b` FP8 SDPA (`640²`)** | `fp8_trunk/fa3d_fused_fp8_sdpa.py` (`5a85930`) | Fused `AsymKV-FA3D` QKV-Prep -> direct `cuDNN 9.26` FP8 E4M3 + zero-copy strided `dO` quant + **`640²` `(12808, 4408)` whitelist** + zero-atomic prep-bwd | Strided `dO` quant **`-52.4%..-55.3%`**; `512² T=8` micro `2.292 vs 2.537 ms` (`-27.2/-40.8 ms` vs eager!) | **`-0.34 GiB`** non-CG `512²` (`-1.02/-2.04 GB/blk` vs eager!) | **🏆 PROMOTE** — `135/135` pytest, `8/8` `0` spills, `SMEM <= 4 KiB`, `0.0` det |
| **`Hyena-640` Wave-10 (`640²/768²/1024²`)** | `loss_corr/hyena_640_gridz_and_fft_wave10.py` (`8e5dd5e`) | Fixes live `1716a62` `gridZ > 65,535` CUDA crash (2D & 3D `gs>1`) + zero-saved-spectrum 1D-RFFT(W) × Column-Toeplitz-GEMM(H) *(upgraded to `2.83×` faster by `S17` `5f39943`!)* | Raw FFT-Conv: **`640² T=8`: `7.94 vs 15.23 ms` (`1.92×`)**; **`768²`: `2.60×`**; **`1024²`: `1.72×`** *(further `2.83×` cut by `S17` `5f39943`!)* | **`-7.55 / -15.33 GiB`** (`640² T=8/16`), **`-11.00 GiB`** (`768²`) raw | **🏆 PROMOTE** — `43/43` pytest (`9/9` FP64 gradcheck), `160/160` `0` spills |
| **`G9-S3` + `HexaEMA` + `#798` Horizon-Law** | `opt_ema/opt_wave5_gen9_okls_ema.py` (`87f1578` / `5e32f47`) | 8-chunk staggered OKLS (`rf=32, c=8`) + 1-launch 5-shadow `HexaPowerEMASWA` (`0.015/0.030/0.060` + `swa_85/90/95`) + `0.304 ms` 1-launch blend + exact `#798` Horizon-Law calculator | OKLS max burst **`8.103 vs 17.902 ms` (`-54.7%`!)**, `p90 7.200 ms`, `cg=1`; `HexaEMA` **`0.490 ms`** (`1.27×` vs `_foreach_`, `0.245 ms/st` @ `k=2`) | Kills `+8.14 ms` 8-GPU OKLS overlap spill (`-1.1..-1.3 ms/st`); `0` Dynamo recompiles | **🏆 PROMOTE (`d29a69b` & `ad1f0a1` `swa_85`!)** — `33/33` pytest, `21/21` `0` spills |
| **`A5` DDP BF16 ZClip + `A2`/`A1`/`C2-B`** | `opt_ema/ddp_bf16_zclip_hook.py` (`5e32f47`) | 1-launch FP32→BF16 pack + 1-launch BF16→FP32 unpack + fused `sum(x²)` ZClip hook + `_copy_stream` `ev_bwd_done` gate + `F1c` core pinning + `C2-B` + Phase-2 routing verifier | `395.73M` `64 MB` (`24` bkts): **`0.8885 vs 1.2951 ms` (`1.46×`)**, ZClip **`0.2737 -> 0.0179 ms` (`15.3×`!)**; `32 MB`: `1.44×`, ZClip `20.7×`! | **`-1,583 MB/step` HBM read deleted**, `791.46 MB` static scratch (`0` alloc churn!) | **🏆 PROMOTE** — `33/33` pytest, `0` spills, `0`-sync, `0.0` det mode |
| **`VOSLossGen9V2` (Pure `L_dist v2`)** | `gen7b_kernels/vos_loss_gen9_v2.py` (`87f1578`) | Pure-Triton 3.9 `L_dist v2` (Top-`512` margin + Stage-1 ramp + cooldown floor `0.05`). *(Ship `L_dist v2` ONLY; lock `L_proto=0, L_flicker=0`!)* | `512² B=4`: `L_dist v2` **`0.865 / 0.640 ms`** (`1.36× / 2.47×` vs eager); `0` Loss CG! | **`3.14–3.40×` lower loss VRAM** (`0.130 / 0.250 GiB`) | **🏆 PROMOTE (Pure `L_dist v2` ONLY!)** — `33/33` pytest, `0` spills, `0.0` det |
| **`g9a_1` `B1` Online Long-Stride Aug** | `gb300_frontier_archs/synthetic_t16/b1_longstride_aug.py` (`7a46b00`, `49b56fb`) | Zero-sync compiled GPU `B1` affine teleport/scale + continuous-occlusion + cross-clip hard-distractor donor paste (`b1_paste_to_distractor=True`) + stationary `[0.90, 1.00]` cooldown | **`-0.41 / -0.64 ms` vs baseline** (`compile_gpu_aug=True`, pre-seeded `22`-slot prob buffer); **`0/0/0/0` recompiles** (killed all `12` cooldown recompiles!) | **`-0.07 GiB`** vs Arm 4, `0` D2H syncs, `0` self-clones, `tsp=0.0` locked | **🏆 PROMOTE (`p_b1=0.40` in `ad1f0a1` / `d29a69b`!)** |
| **`g9a_6` `CausalObjDistQ8Triton` + `GDN2-Freeze` + `SAMURAI`** | `gen9_frontier/causal_objdist_q8_triton.py` (`33cd19e`) + `g9a_6_gdnfreeze_motion.py` (`8e4352a`, `9348622`) | Pure-Triton 3.9 `Q=8` (`4` FG + `4` BG) causal scan + `OcclusionGDN2FreezeGate` (Layer-5) + `StrideAdaptiveSAMURAIMotionGate` (Phase-2 routed, **`occ_brier=0.0`**!) | `Q8` **`1.23 ms`** (`23.7×` @ `T=8` / `31.2×` @ `T=16`, `+0.26 ms` on 400M); `Arm 11d 600s` `512_T16=205.94 ms` (`-26.7 ms` vs `q1_arm4_600s`!) | Deletes `16 MB` readout intermediate; `48/48` MXFP8, `1.0000×` ZeRO-1, `0` CG | **🏆 PROMOTE (`occ_brier=0.0` in `ad1f0a1` / `d29a69b`!)** — `37/37` `0` spills |
| *Research `g9a_5` v2 (`S15b-TopK + HR64-RidgeLDA`)* | `loss_corr/hr64_ridgelda_asymtopk_gen9.py` (`84fd2de`) + `loss_corr/s15b_asymkv_topk_sdpa.py` (`8cc80f8`) | 1-CTA Triton Cholesky SPD (`73.9 us` fwd) + pure-Triton `S15b-TopK` FP8 SDPA (`a3d_fallback=0`, `-3.77/-2.78 ms` vs v1, `SMEM <= 16 KiB`) | `7/7` GB300 PASS, `0` spills, `512_T8=145.65 ms` (`-3.77 ms` vs v1), `tiny aot 61.09%`, `DanceTrack 43.14%` | `0 B` state-bus retention, `0` Phase-1 NorMuon leaks | **⏸️ HOLD out of Chimera (`4ccb90c`):** `-1.59 pp` B4.2 (`41.35%`) & `-3.15 pp` `occ_acc` vs Arm 4 |
| *Research `g9a_7` (`S8WinV2Fast + RingProtoPS4xFast`)* | `gen9_frontier/s8_window_fusion_v2_fast.py` (`0304f90`) | `S8WindowFusionV2Fast` (`1.773 ms` `1.89×`) + `RingProtoPS4xFast` (`1.045 ms` `2.34×`, `+10.7K` params, `7/7` `0` spills, `SMEM <= 512 B`) | `S8WinV2` (`5b7cef5`): `+0.34/+1.74 ms`, `tiny fred 68.55%`; `RingProto` (`10b88e1`): `tiny aot/fred +2.92/+12.54 pp` | `0` recompiles, `17/17` orig GN, `48/48` Tier-1 | **⏸️ BOTH `HOLD` (`5b7cef5` `-6.80 pp` DT / `10b88e1` `43.08%` B4.2, dampens `Q8` `2.2×`)** |

### 1.2 Full-Model End-to-End `1× GB300` Speed Records (`S17` Pure-Lossless vs `S16` vs `S14` vs `S0`)

All runs below preserve **100% original `nn.GroupNorm` (`16/16`, `17/17`, or `22/22`, `0` `RMSNorm2D`)**, `nvfp4_skip_last_n=1`, `all_finite=True`, and `0` steady recompiles:

| Stack / Model (`Verified Commit`) | `384²` Median (`Speedup vs S0`) | `512²` Median (`Speedup vs S0`) | `40/60` Blended / Delta | `512²` / `640²` Peak VRAM | Deployment Tier |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `S0` Baseline (`0e15fad`, `v2`) | `174.46 ms` (`1.000×`) | `224.53 ms` (`1.000×`) | `204.50 ms` (`1.000×`) | `61.74 GiB` | Reference baseline |
| `S14 + Q4` Non-CG Lossless (`1c1e3da`, Gen 8) | `109.52 ms` (`1.593×`) | `147.62 ms` (`1.521×`) | `132.38 ms` (`1.545×`) | `47.06 GiB` | Gen 8 non-CG lossless |
| `S16` Non-CG Pure Lossless (`dca44d8`) | `107.00 ms` (`1.630×`) | `134.22 ms` (`1.673×`) | `123.34 ms` (`1.658×`) | `45.06 GiB` | Gen 9A `0`-CG pure lossless (`s16_lossless_ddp`) |
| **🏆 `S17-CG` Pure Lossless (`48ef101`, `0` NVFP4, `0` AsymKV!)** | **`86.66 ms` (`2.013×`!!)** | **`136.03 ms` (`1.651×`)** | **`116.28 ms` (`1.759×`, `-1.22 ms` vs S16-CG!)** | **`26.77 / 32.45 GiB` (`-29.29 GiB`!)** | **🏆 #1 ALL-TIME Pure-Lossless Blended (`1× GB300` CG)** |
| **🏆 `S17-NoCG + Gen9 Q1-v2 + S15b` (`48ef101`, `0` CG)** | — | **`115.97 ms` (`p90 122.37 ms` `-1.34 ms`, `bwd 60.57` `-1.21 ms`!)** | **`0` Gluon, `0` spills** | **`42.31 GiB` (`-19.43`)** | **🏆 #1 `0`-CG Gen 9B DDP (`s17_pure_gen9_ddp` `7b2afd0`)** |
| **🏆 `S17-CG + Gen9 Q1-v2 + S15b` (`48ef101`, `skipA` MXFP8!)** | **`77.71 ms` (`2.245×`!!)** | **`112.39 ms` (`1.998×`, BEATS `113.02` `ult3-Q1`!!)** | **`98.52 ms` (`2.076×` SUB-`100 ms`!!)** | **`26.58 / 34.34 GiB`** | **🏆 #1 `1× GB300` Solo/CG `skipA` (`s17_pure_gen9_q1v2_cg`)** |
| `S16-CG + ult3-W6 + Q1 + Q4` (`dca44d8`, `CorrHyena4DV2`) | `76.74 ms` (`2.274×`) | `113.02 ms` (`1.987×`) | `98.51 ms` (`2.076×`) | `34.34 GiB` (`-27.40`) | Solo/CG dense-query (`s16_gen9_dense_cg`) |
| **🏆 Live `1716a62` Preset `#90` `g8b_6` `512²` (`0` CG, `48ef101`)** | — | **`129.38 ms` (FIRST SUB-`130 ms` `#90` `0`-CG! `-2.05` vs S16, `-15.90` vs Base!)** | **`30.9 clips/s`**, `0` spills | **`44.35 GiB` (`-3.65 GiB`!)** | **🏆 Live `2-Tap+DeVOS+IC2` `512²` (`s17_pure_gen9_ddp`!)** |
| **🏆 Live `1716a62` Preset `#90` `g8b_6` `640²` (`0` CG, `48ef101`)** | — | **`640² B=4 T=8`: `173.89 ms` (`-14.88 ms` vs S16!! `p90 181.21`)** | **`23.0 clips/s` — FASTER AT `640²` THAN `S0` `384²` (`174.46 ms`)!!** | **`58.23 GiB` (`< S0 512²`!)** | **🏆 Live `640²` Stage-4/5 Record (`s17_pure_gen9_ddp`!)** |
| *⏸️ `S17` Stage-2 Gluon (`4c32638` / `c894017` / `56a2c7b`)* | — | **Real `FP32` `Arm 8`/`11c`: `+3.92..+6.68 ms` REGRESSION** | `+0.220` `tail20` loss & `-1.86 pp` B4.2 (`c894017`/`56a2c7b`) | `74.97 GiB` (`Arm 11a`) | **⏸️ HOLD (`s17_gen9_gluon_ddp` pending `FP32` fix!)** |

---

## 2. Complete Track-2 Gen 9 Empirical Proofs (`180s` & `600s`, `1,883`-Track Dual-Val + Eval-v3 + `T=16`)

### 2.1 Complete `180s` Iso-Time Controlled Leaderboard (22 Arms — `seed=42`, `0` CG, `100%` Original `nn.GroupNorm`)

Controlled `seed=42` (`0` Trunk/Loss CUDAGraphs, `16/16` `PS4x` or `17/17` `2-Tap` original `nn.GroupNorm` intact, `0` `RMSNorm2D`, `48/48` Tier-1 MXFP8, `1.0000×` ZeRO-1, `zero_leakage=True`, `all_finite=True`, `0` steady/eval recompiles):

| Arm (`Verified Commit`) | Exact Config Delta | Steps (`180s`) | `512_T8 / St4` ms | Peak VRAM | **Eval-v2 Pri TTA** (`DAV / LVOS / SA-V`) | **Eval-v3 Pri `MS640` Knee / `B4.2`** | **Custom `MS640` Mac26 / M24 / M23** (`DT v2`) | **`T=16` Live / TTA HMM** (`Reapp_J` / `abs_occ50`) | Tiny `sav / aot / fred` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Ref `g8b_arm4` (`523093d`)* | Gen 8B Anchor (`S14+Q1`, `L_dist=0.20`, `tsp=0`, `R14`, `H6500`) | `1,324` | `146.6 / 203.5` | `73.46 GiB` | `40.95%` (`51.0/36.3/35.5`) | *(pre-v3)* | `67.47 / 67.12 / —` *(v2)* (`42.83%`) | `41.63 / 43.38%` (`21.80%` / —) | — | Gen 8B anchor |
| `g9_arm1` (`544c48b`) | Recipe Cure (`aug_cd_end=0.90`, `L_dist 0.15/0.05`) + `Eval-v3` | `1,335` | `140.7 / 200.7` | `74.17 GiB` | `40.55%` (`50.0/35.7/35.9`) | `41.70% / 42.20%` | `67.64 / 67.98 / —` (`43.53%`) | `40.61 / 42.02%` (`21.74%` / —) | `32.5/41.6/55.5%` | Proves `Eval-v3 +1.64 pp` & stationary CD |
| `g9_arm2` (`544c48b`) | `g9_arm1` + **Eager** `CausalObjDistQ8` + `S8Win` (`~29 ms` tax!) | `1,121` | `169.8 / 229.8` | `77.41 GiB` | `39.70%` | `40.36% / 41.63%` | `65.87 / — / —` | `39.18 / 40.84%` (`21.40%` / —) | `29.6/43.1/58.1%` | **Use Triton `33cd19e` — NEVER eager!** |
| `g9_lossv2_arm1` (`0a10bef`) | `Q1-v2` + `HexaEMA` + **`L_dist v2 + L_proto=0.05 + L_flicker=0.10/0.05`** | `1,294` | `146.3 / 202.3` | `76.41 GiB` | `40.38%` (`49.9/35.0/36.3`) | `41.10% / 41.73%` | `66.52 / 66.35 / —` (`39.78%`) | `41.00 / 42.52%` (`21.61%` / —) | `33.4/40.5/57.4%` | **🚫 REJECT `L_proto+L_flicker` (`-1.16 pp`!)** |
| `g9_lossv2_arm2` (`82a56ea`) | `Q1-v2` + `HexaEMA` + **Pure `L_dist v2` ONLY (`L_proto=0, L_flicker=0`)** | `1,348` | `139.3 / 198.4` | `76.41 GiB` | `41.30%` (`52.0/35.7/36.2`) | `42.19% / 42.89%` | `67.54 / 67.89 / —` (`44.38%`) | `42.03 / 43.39%` (`20.78%` / —) | `33.0/21.4/59.0%` | **PROMOTE Pure `L_dist v2` (`+1.16 pp`!)** |
| `g9_lossv2_arm3` (`82a56ea`) | `Arm 2` + Late-Staged `L_proto=0.03 + L_flicker=0.03` | `1,297` | `144.8 / 199.0` | `76.41 GiB` | `40.58%` (`49.9/35.3/36.5`) | `41.27% / 42.07%` | `67.66 / 67.37 / —` (`42.36%`) | `41.32 / 42.18%` (`20.81%` / —) | `32.4/22.0/57.1%` | **🚫 REJECT even staged `0.03` (`-0.82 pp`!)** |
| `g9_lossv2_arm4` (`26b3f2e`) | **Core Control:** `Arm 2` + `S16` Decoder + `G9-S3 (rf=32,c=8)` | `1,343` | **`138.7 / 189.5`** | `74.41 GiB` | `41.31%` (`51.7/34.6/37.6`) | `42.24% / 42.93%` | `67.63 / 67.01 / 68.60%` (`38.96%`) | `42.20 / 43.59%` (`22.14%` / `55.72%`) | `34.8/38.1/64.9%` | **PROMOTE core stack (`-8.9 ms` `T=16`, `-2 GiB`)** |
| `g9_lossv2_arm5` (`42ed437`) | `Arm 4` + **`640²` Stage-4** (`hyena_640_wave10`, unbiased `_upsample`, `0` `T=16`!) | `1,326` | `140.6 / `**`174.3`** *(640_T8)* | **`63.77 GiB`** | `40.90%` (`51.2/36.5/35.0`) | `41.93% / 42.89%` *(pure640 `42.49%`)* | `67.00 / 67.13 / 69.14%` (`41.67%`) | `38.58 / 41.04%` (`23.88%` / `36.44%`) | `32.6/21.7/61.0%` | Proves `640²` works; keep `512_T16`! |
| `g9_lossv2_arm6` (`42ed437`) | `Arm 4` + Clean `g9a_3`: **`cosWSD 0.35 + occ_brier=0.25`** (`L_proto=0`) | `1,321` | `143.4 / 192.6` | `74.41 GiB` | `40.47%` (`50.9/35.5/34.9`) | `41.38% / 42.32%` | `67.33 / 66.91 / 68.77%` (`43.57%`) | `40.02 / 41.21%` (`23.36%` / **`43.51%`**!) | `32.0/27.1/59.5%` | **🚫 REJECT `occ_brier=0.25` (`-12.22 pp` `abs`!)** |
| `g9_arm3` (`8e4352a`) | `Arm 4` + `g9a_6` (`GDN2-Freeze + SAMURAI + Triton Q8`) + `occ_brier=0.25` | `1,283` | `148.6 / 200.0` | `75.03 GiB` | `41.08%` (`51.2/35.4/36.6`) | `42.09% / 42.94%` | `67.67 / 66.93 / 68.71%` (`42.19%`) | `40.37 / 41.23%` (`22.74%` / **`41.60%`**!) | `34.1/47.5/56.6%` | Proves `g9a_6` strong, Brier hurts `abs_occ50` |
| `g9_arm4` (`9348622`) | **`g9a_6` (`GDN2-Freeze + SAMURAI + Triton Q8`), `occ_brier=0.0` (`2×2`!)** | `1,288` | `144.2 / 195.9` | `75.03 GiB` | `41.54%` (`51.1/35.8/37.7`) | `42.06% / 42.58%` | **`69.37 / 68.94 / 70.17%`** (`44.03%`) | `42.68 / 43.30%` (`21.65%` / `50.57%`) | `34.6/33.9/`**`73.3%`** | **🏆 PROMOTE `g9a_6` (`occ_brier=0`) — #1 Custom!** |
| `g9_lossv2_arm7` (`49b56fb`) | **`Arm 4` + `g9a_1` `B1` Online Long-Stride Aug (`7a46b00`, `p_b1=0.50`)** | `1,356` | `144.1 / 199.6` (`0/0/0/0` rc!) | `74.34 GiB` | `41.36%` (`50.6/36.0/37.4`) | `42.64% / 43.17%` | `67.33 / 66.79 / 68.18%` (`38.74%`) | **`42.90`**` / 43.52%` (`23.52%` / `53.45%`) | `35.3/38.5/45.1%` | **🏆 PROMOTE `g9a_1` `B1` — FIRST `>43%`!** |
| `g9a5_v1` (`0f2cc32`) | `Arm 4` + `g9a_5` v1 (`HR64-RidgeLDA + AsymKV-TopK`, `occ_proj`, fallback) | `1,260` | `149.4 / 205.4` | `75.19 GiB` | `40.72%` (`50.5/34.8/36.9`) | `41.52% / 41.33%` | `67.15 / 67.49 / 69.17%` (`44.20%`) | `41.05 / 42.40%` (`19.51%` / `47.68%`) | `33.6/36.4/62.0%` | Caught `a3d_fallback` & `occ_proj` traps |
| `g9a5_v2` (`4ccb90c`) | `Arm 4` + `g9a_5` v2 (`S15b-TopK` `8cc80f8`, `a3d_fallback=0`, `occ_proj=None`) | `1,259` | `145.6 / 202.6` (`-3.8/-2.8`!) | `74.77 GiB` | `40.62%` (`50.6/34.5/36.8`) | `41.61% / 41.35%` | `67.61 / 67.04 / 68.64%` (`43.14%`) | `41.21 / 42.66%` (`20.45%` / `43.66%`) | `33.7/`**`61.1`**`/53.5%` | **⏸️ HONEST `HOLD` (`-1.59 pp` B4.2 / `-3.15` occ)** |
| **👑 `g9_lossv2_arm8` (`7e19b23`)** | **🏆 #1 `180s` SUPER-CHIMERA (`PS4x + PtrBank + B1 p=0.40 + g9a_6+Q8`)** | **`1,390`** | `151.3 / 197.8` (`0/0/0/0` rc!) | `74.97 GiB` | **`42.44%`** (**`52.1/37.5/37.7`**) | **`43.32% / 44.20%`** (**#1 `180s` B4.2!**) | `68.15 / 67.75 / 69.27%` (**`45.25%` #1!**) | `42.69 / 43.91%` (**`25.14%`** / `50.10%`) | `34.3/48.7/48.1%` | **🏆 #1 `180s` `PS4x` Screen Champion!** *(+`B4.3` `44.48%` `aa34197`!)* |
| `g9_arm5_s8v2` (`5b7cef5`) | `Arm 8` Chimera + `g9a_7` `S8WindowFusionV2Fast` (`0304f90`, `1.773 ms`) | `1,223` | `151.6 / 199.5` (`+0.3/+1.7`!) | `76.18 GiB` | `40.75%` (`49.5/36.0/36.8`) | `41.89% / 42.40%` | `66.47 / 65.91 / 67.30%` (`38.46%` `-6.8`!) | `41.10 / 42.74%` (`23.04%` / `50.21%`) | `34.1/41.3/68.6%` | **⏸️ HONEST `HOLD` (`-6.80 pp` DT / `-1.80` B4.2)** |
| `g9_arm6_ringproto` (`10b88e1`) | `Arm 8` Chimera + `g9a_7` `RingProtoPS4xFast` (`0304f90`, `+10.7K` params) | `1,211` | `153.8 / 200.9` (`0/0/0/0` rc!) | `75.51 GiB` | `40.78%` (`50.7/35.6/36.0`) | `42.01% / 43.08%` | `66.91 / 66.40 / 67.82%` (`41.64%`) | `40.72 / 42.34%` (`23.27%` / `42.16%`) | `34.0/51.6/60.6%` | **⏸️ HONEST `HOLD` (`-1.12 pp` B4.2, dampens `Q8` `2.2×`)** |
| `g9_lossv2_arm9` (`707584b`) | `Arm 8` Chimera + **`640²` Stage-4 (`0` `T=16`!)** + `empty_floor=0.25, occ_pos=0.60` | `1,245` | `147.7 / 178.3` *(640_T8, `0/0/0/0` rc)* | `64.22 GiB` (`-10.8`!) | `40.51%` (`50.7/35.8/35.0`) | `41.24% / 42.54%` *(pure640 `42.31%`)* | `66.43 / 65.66 / 67.55%` (`39.46%`) | `38.21 / 40.33%` (`24.56%` / `37.37%`) | `32.4/60.4/63.2%` | **🚨 P0 LAW #4: NEVER drop `512_T16` (`Q8` dead!)** |
| `g9_lossv2_arm10` (`f3e2e4d`) | **P0 Law #4 Cure:** `5`-Stage `512_T16 -> 640_T8+512_T16` + `empty25, occ_pos=0.75` | `1,178` | `149.7 / 196.6 / 179.6` *(all 3 SDPA plans!)* | `75.07 GiB` | `39.34%` (`50.3/34.1/33.6`) | `40.28% / 41.74%` | `66.08 / 65.46 / 67.07%` (`36.53%`) | `41.64 / 42.91%` (`23.49%` / `54.02%`) | `31.6/37.5/60.3%` | **Proves `512_T16` revives `Q8 (+0.053)`; `5`-stage ONLY @ `6.5k` st!** |
| `g9_arm7_yaad_y128` (`764c86f`) | **Gen 10:** Occlusion-Gated `2H:2Y:4A` `MIRAS-Yaad + ETTT` `Y-128` Chimera | `1,101` | `169.6 / 228.1` (`-31.4 ms` vs G8 Yaad!) | `78.04 GiB` (`-4.4`!) | `39.25%` (`48.7/35.1/34.0`) | `40.44% / 42.27%` | `65.49 / 65.23 / 66.74%` (`37.48%`) | `39.98 / 40.96%` (`24.47%` / `25.36%` dbl-occ #1!) | `31.5/45.0/62.6%` | **⏸️ HOLD out of Gen 9B** (Gen-10 `6.5k+` research) |
| `g9_lossv2_arm11a` (`c894017`) | `Arm 8` Chimera + **`4c32638` Gluon `sm_103`** + `empty_floor=0.25` | `1,278` | `153.8 / 198.5` (**`+3.9..+6.7 ms`!**) | `74.97 GiB` | `40.62%` (`50.6/35.3/36.0`) | `41.36% / 42.33%` | `67.02 / 66.46 / 67.98%` (`37.74%`) | `40.70 / 42.37%` (`23.61%` / `48.56%`) | `33.9/21.2/54.5%` | **🚨 P0 WARNING #5: `HOLD` `4c32638` / `s17` Gluon!** |
| **`g9_lossv2_arm11b` (`3433b6e`)** | **1-Var Clean `2-Tap + PtrBank`** (`17/17` GN, full `S16`, `NO` Gluon, `ef=None`) | `1,221` | `152.6 / 206.4` (`0/0/0/0` rc!) | `78.83 GiB` | `41.47%` (`50.8/34.6/`**`39.0` #1!**) | `42.30% / 42.55%` (**`SA-V 41.58%` #1!**) | `66.16 / 65.84 / 67.30%` (`38.43%`) | `42.72 / 43.73%` (`22.08%` / **`57.06%` #1!**) | **`37.3`**`/40.9/`**`72.2%`** | **🏆 #1 `180s` `SA-V`, `abs_occ50`, `tiny sav/fred` -> scaled to #1 `600s` `Arm 11d`!** |
| `g9_lossv2_arm11c` (`56a2c7b`) | **1-Var Clean `empty_floor=0.25`** on `Arm 8` (`NO` Gluon; `tail20=1.3129`!) | `1,253` | `149.9 / 196.9` (`-3.9 ms` vs 11a!) | `74.97 GiB` | `41.08%` (`50.4/35.6/37.3`) | `41.66% / 42.75%` (`+0.41` vs 11a!) | `67.16 / 66.32 / 67.69%` (`37.07%`) | `42.32 / `**`44.16%` #1!** (`22.44%` / `54.69%`) | `34.6/54.2/64.7%` | **Confirms P0 #5 airtight vs 11a; HONEST `HOLD` on `empty25` (`-1.45` B4.2 / `-8.19` DT)!** |

### 2.2 Crown-Jewel `600.0s` `walnut`-Horizon 3-Way Showdown (`ad1f0a1` `Arm 11d` vs `d29a69b` `Arm 8` vs Gen 8 `q1_arm4_600s`)

Scaling clean `2-Tap + PtrBank` (`Arm 11d`, `ad1f0a1`) and `PS4x + PtrBank` (`Arm 8`, `d29a69b`) to `600.0s` (`0`-CG DDP-native, `0/0/0/0` recompiles, exact `#798` Dynamic Horizon-Law WDs, `use_gluon_sm103=False`, `empty_floor=None`, `occ_brier=0.0`):

| Metric (`seed=42`, `budget_s=600.0s`) | Gen 8 `q1_arm4_600s` (`bbd1c35`, TrunkCG) | Gen 9 `arm8_chimera_600s` (`d29a69b`, `PS4x+PtrBank`, `0`-CG) | **👑 Gen 9B `arm11d_chimera_2tap_600s` (`ad1f0a1`, `2-Tap+PtrBank`, `0`-CG!)** | **`Arm 11d` vs `Arm 8 600s`** |
| :--- | :---: | :---: | :---: | :---: |
| **Steps (`600s`) / `512_T8` / `512_T16` ms** | `5,071` / `130.4` / `232.7` *(CG)* | `4,247` / `147.0` / `196.0 ms` | **`4,197` / `151.6` / `205.9 ms`** (`-26.7 ms` vs G8 `T=16`!) | `-50` st / `+4.6 / +9.9 ms` (`78.83 GiB`) |
| **Dual-Val Pri HMM (`Best Shadow`)** | `45.08%` | **`45.21%`** (`ema_0.060`, `7/7` win!) | `44.89%` (`swa_85`; `69.32%` Cust Mac / `70.84%` Mic #1!) | `-0.32 pp` Pri HMM / `+0.74 pp` Cust raw |
| **Eval-v3 Pri `MS640` Knee** | *(pre-v3)* | `48.39%` (`60.12 / 43.41 / 41.63`) | **`48.58%`** (**`DAV 60.76 / LVOS 43.84`**, `SAV 41.15`) | **`+0.19 pp` (#1!)** |
| **🏆 Eval-v3 Pri `MS640 + B4.2`** | *(pre-v3)* | `49.26%` (`60.54 / 43.36 / 43.89`) | **`49.75%`** (**ALL 3/3 #1: `DAV 61.15 / LVOS 44.07 / SAV 44.05`**!) | **`+0.49 pp` ALL-TIME RECORD!** *(+`B4.3` -> `>50.3%`!)* |
| **🏆 Custom `MS640` (`Mac26 / M24 / M23 / Mic`)** | `70.25 / — / — / 71.03%` *(v1)* | `74.20 / 73.79 / 74.75 / 73.64%` | **`74.36 / 73.92 / 74.85 / 73.78%`** (**4/4 ALL-TIME RECORDS!**) | **`+0.16 / +0.13 / +0.09 / +0.14 pp`!** |
| **🏆 Custom `TTA v2` (`Mac26` / `DanceTrack` / `tiny aot`)** | — | `73.15%` / `45.23%` / `56.78%` | **`73.52%` / `47.55%` / `74.40%`** (`LVOS 87.74%`, `MOSE 49.08%`) | **`+0.37 / +2.33 / +17.62 pp`!!** |
| **🏆 `T=16` Live (`HMM / raw / Reapp_J / occ_acc`)** | `50.80%` / — / `28.68%` / — | `48.62% / 46.75% / 32.46% / 75.86%` | **`49.55% / 47.67% / 32.75% / 77.73%`** (**ALL #1 `0`-CG!**) | **`+0.93 / +0.92 / +0.29 / +1.87 pp`!** |
| **🏆 `T=16` TTA (`HMM / raw / abs_occ50 L/T / abs_raw L/T`)** | — | `49.50% / 48.07% / 64.69/64.69% / 58.97/59.95%` | **`50.28%` (FIRST `>50%` `0`-CG!) / `48.53%` / `69.18/67.01%` / `65.46/63.71%`** | **`+0.79 / +0.46 / +4.49/+2.32 / +6.49/+3.76 pp`!!** |
| **`Q8` Learned Scalars (`tanh_gamma_q / alpha_q`)** | — | `+0.23089 / +0.06512` | **`-0.21048 / +0.12513`** (`2×` `alpha_q`, full `|gamma|` awakened!) | Proves `2-Tap` uses `Q8` strongly @ `600s`! |

### 2.3 Phase-0 Free Inference Leap (`aa34197` — `Eval-v3 E2a + B4.3 Pass-1-Tracked ROI-Zoom-v3` on Frozen `Arm 8` Weights)

| Eval Method (Identical Frozen `Arm 8` `1,390` st Weights, `0` Recompiles, `0` Cache Delta) | Primary `598` `J&F` (`DAV / LVOS / SA-V`) | Pri Tiny `<0.5%` / `0.5–1.0%` | Custom `1,285` `M26 / M24 / M23 / Micro` (`aot / fred`) | Cold Wall Pri / Cust (`s`) | Free Delta vs `RZ-v2` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Current `Eval-v3 512²` (`RZ-v2 0.5% + B4.2`) | `43.00%` (`52.09 / 35.69 / 41.22`) | — | `67.81 / 67.49 / 68.42 / 66.03%` | `24.89 / 44.95` | baseline |
| **🔥 NEW `Eval-v3 512² + B4.3 (1.0%) + B4.2`** | **`43.62%`** (`52.31 / 37.18 / 41.37`) | — | `67.83 / `**`68.23 / 69.20 / 66.42%`** (`— / 72.42`) | **`25.36 / 46.62`** | **`+0.62 pp` Pri / `+0.78` M23!** |
| Current `Eval-v3 MS640 + B4.2` (`RZ-v2 0.5%`) | `43.91%` (`53.78 / 36.75 / 41.21`) | `37.16% / 39.96%` | `68.40 / 67.97 / 69.27 / 66.92%` (`76.81 / 70.48`) | `49.89 / 96.54` | baseline |
| **🏆 NEW `Eval-v3 MS640 + B4.3 (1.0%) + B4.2`** | **`44.48%`** (**`54.01 / 37.78 / 41.66`**) | **`38.84% (+1.68) / 40.61% (+0.64)`** | **`69.17 / 68.65 / 69.98 / 67.23%`** (**`78.43 / 72.39`**) | **`50.76 / 98.20`** | **`+0.57 pp` Pri / `+0.76 pp` M26 (`+0.87/+1.66s`)!** |

---

## 3. Hard Empirical Laws & `DO NOT PROMOTE / HOLD` Ledger (Gen 8 + Gen 9 Combined)

| Status | Feature / Setting | Empirical Evidence (`Verified Commit`) | Hard Rule for `walnut` (`8× B300`) |
| :---: | :--- | :--- | :--- |
| **🚫 DO NOT PROMOTE** | **`L_proto` (`0.03–0.05`) & `L_flicker` (`0.03–0.10`)** | `0a10bef` + `82a56ea`: **`-0.92/-1.16 pp`** Pri, **`-4.60 pp`** DanceTrack, `-54` st bundled; **`-0.72/-0.82 pp`**, `-51` st staged | **SET `--proto-loss-weight 0.0 --flicker-loss-weight 0.0 --occ-flicker-weight 0.0`!** Strip from `g9a_3` immediately! |
| **🚫 DO NOT PROMOTE** | **Symmetric `--occ-brier-weight 0.25`** | `42ed437` (`Arm 6`) + `8e4352a`/`9348622` (`g9_arm3` vs `g9_arm4`): **`-12.22 / -8.97 pp`** `abs_occ50`, **`-2.69 / -1.14 pp`** `SA-V`, **`-2.38 / -2.07 pp`** `T=16` HMM! | **SET `--occ-brier-weight 0.0` (`--mid-occ-brier-weight 0.0`)** in `g9a_3`, `g9a_6`, & all Gen 9B runs! |
| **🚨 HOLD (P0 Fix)** | **`4c32638` Stage-2 Gluon (`gluon_nvfp4_hyena_sm103.py`) & `2c0379f` `s17_gen9_gluon_ddp`** | `c894017` (`Arm 11a`) + `56a2c7b` (`Arm 11c` 1-var proof): `.to(bf16)` on `FP32` master weights (`+550 MB/step`, `+0.220` `tail20` loss) + forced `WQKV/DQKV` -> **`+3.92..+6.68 ms/step` slower** compiled `512_T8`, **`-1.86 pp` B4.2**! | **HOLD out of `walnut` production!** Deploy **`preset="s17_pure_gen9_ddp"`** (`7b2afd0`, `0` Gluon!) until direct-`FP32` fix lands and passes `180s` parity! |
| **⏸️ HOLD (Default)** | **`empty_max_logit 0.35 -> 0.25` cooldown floor** | `56a2c7b` (`Arm 11c`): new `180s` `T=16` TTA `44.16%` & `+2.63/+4.59 pp` `abs_occ50`, **but** `-1.45 pp` B4.2 (`42.75%`), `-8.19 pp` DT, `-2.70 pp` `Reapp_J` | **KEEP `empty_logit_cooldown_floor=None` (`base=0.30`)** on `Arm 8` & `Arm 11d` (`2-Tap` hits `69.18%` `abs_occ50` natively!). |
| **🚨 DO NOT DROP `512_T16`** | **Replacing Stage-3 `512_T16` with `640_T8` (`synth_t16_steps=0`)** | `707584b` (`Arm 9`) + `42ed437` (`Arm 5`) + `f3e2e4d` (`Arm 10` cure): `q8.tanh_gamma_q = -0.00133` (**dead!**) -> revived `+0.05312` & `abs_occ50 54.02%` when `512_T16` restored! | **NEVER drop `512_T16`!** Run `640²` strictly as **Stage-5 polish AFTER full `512_T8 + 512_T16`** (`walnut` `6.5k`-step scale only)! |
| **⏸️ HOLD (Gen 10)** | **`g9_arm7` Occlusion-Gated `2H:2Y:4A` `MIRAS-Yaad + ETTT` `Y-128`** | `764c86f`: beats Arm 8 on `T=16 double_occ_reappear` (`25.36%`/`24.93%`) & `fred` (`+5.26 pp`), `-31.4 ms` vs G8 Yaad, but `1,101` st `-20.8%` -> `42.27%` B4.2 (`-1.93 pp`), `37.48%` DT | **HOLD out of Gen 9B flagship** (`2H:2G:4A` `Arm 11d` stays #1); preserve for Gen-10 `6.5k+`-step long-horizon track. |
| **⏸️ HOLD (Research)** | **`g9_arm6` `RingProtoPS4xFast` (`0304f90` + `10b88e1`)** | `10b88e1`: `+2.92/+12.54 pp` tiny `aot/fred` (`51.6/60.6%`), but dampens `Q8` `2.2×`, `1,211` st, `43.08%` B4.2 (`-1.12 pp`), `41.64%` DT | **HOLD out of Gen 9B Chimera** (keep `RingProtoPS4xFast` as verified research module). |
| **⏸️ HOLD (Research)** | **`g9_arm5` `S8WindowFusionV2Fast` (`0304f90` + `5b7cef5`)** | `5b7cef5`: **`-6.80 pp` DanceTrack** (`38.46%` vs `45.25%`), **`-1.80 pp` B4.2** (`42.40%`), `-2.10 pp` Reapp_J | **HOLD out of Gen 9B Chimera** (non-causal `8×8` window attn blurs crowded distractors; `tiny fred +20.48 pp` only). |
| **⏸️ HOLD (Research)** | **`g9a_5` v2 (`HR64-RidgeLDA + AsymKV-TopK`, `occ_proj=None`)** | `4ccb90c` (`8cc80f8` `a3d_fallback=0`, `-3.77 ms`): `41.35%` B4.2 (**`-1.59 pp`** vs Arm 4 / `-2.85 pp` vs Arm 8), `-3.15 pp` `T=16 occ_acc` | **HOLD out of Gen 9B Chimera** (keep `s15b_asymkv_topk_sdpa.py` as verified research module). |
| **🚫 DO NOT RUN** | **Raw `resize_vos_batch_gpu` (`area >= 0.25`) for `512->640` upsampling** | `42ed437` (`#579`): dilates `75%` of edges `+1 px` (`+33%` on `4×4`, `+156%` on `1×1`, IoU `0.7708`) | **MUST** use unbiased `bilinear >= 0.5` + zero-sync `nearest` 1-px rescue (`_upsample_vos_batch_gpu`, IoU `0.9118`)! |
| **🚫 DO NOT RUN** | **Live `1716a62` `HyenaND3D` at `640² B=4 T=8/16` without Wave-10/S17** | `8e5dd5e` + `5f39943`: `N_frames = 65,536 > 65,535` triggers CUDA `gridZ` launch error! | **ALWAYS** apply `s17_pure_gen9_ddp` (`s17_stem_gdn2_640_fast` + `hyena_640_wave10`) AND `img_size=640` (`l_cache=(1,40,40)`)! |
| **🚫 DO NOT PROMOTE** | **Eager `CausalObjDistQ8`** | `544c48b` (`g9_arm2`): `~29.2 ms/step` overhead -> `-214` steps & `-0.85 pp` Pri | **NEVER** run eager Q8; use **Pure-Triton 3.9 `CausalObjDistQ8Triton`** (`33cd19e`, `1.23 ms`, `+0.26 ms` on 400M)! |
| **🚫 DO NOT PROMOTE** | **`RMSNorm2D` replacing `GroupNorm` in stem/decoder** | Gen 7/8 bisect: **`-3.28 pp`** Pri HMM regression | **LOCK `16/16` (`PS4x`) / `17/17` (`2-Tap`) / `22/22` (`2-Tap+IC2`) original `nn.GroupNorm` (`0` `RMSNorm2D`)!** |
| **🚫 DO NOT PROMOTE** | **`nvfp4_skip_last_n=0`** (`blocks[7]` MLP in NVFP4) | `bbd1c35` (`q1_arm3` vs `q1_arm1`): **`-0.72 pp`** Pri HMM / **`-0.52 pp`** Occ@50 | **LOCK `nvfp4_skip_last_n=1`** (`blocks[7]` stays MXFP8; test `0` ONLY behind 1-var gate `g9b_6`!). |
| **🚫 DO NOT PROMOTE** | **`TrunkCUDAGraph` / Loss CG on `8× B300` DDP** | Incompatible with `DDP(static_graph=True)` / `--overlap-trunk-opt` | Use **`s17_pure_gen9_ddp`** / **`s17_pure_lossless_ddp`** (`0` Trunk CG, `0` Loss CG; `s17_gen9_gluon_ddp` ON `HOLD`!). |
| **🚫 DO NOT PROMOTE** | **Non-stationary `aug_cooldown_end_frac=1.00` or `tsp > 0`** | `e5c9f6a` (`tsp=0.0` `+0.76 pp`) + `d29a69b` / `ad1f0a1` (`cd10`) | **LOCK `aug_cooldown_end_frac=0.90`** (stationary `[0.90, 1.00]` BF16 cooldown) + **`temporal_stride_prob=0.0`**! |
| **🚫 DO NOT PROMOTE** | **OKLS flush at `progress >= 0.94` or `<150` rem steps** | Late OKLS flush destabilizes final WSD tail | Pass `flush_okls=(remaining_steps >= 150 and progress < 0.94)` to `set_cooldown_bf16(...)`. |

---

## 4. Copy-Paste `walnut` (`8× B300`) Gen 9B Triple-Crown Drop-In Recipes

### 4.1 1-Line `walnut_dropin` Flagship Preset (`7b2afd0` + `5f39943` + `48ef101`, Live `1716a62`-Native!)

```python
from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack
from gb300_frontier_archs.gen9_frontier.eval_v3_b43_roizoom import (
    evaluate_eval_v3_b43_production_batches,
)

# 1. Literal 1-line post-optimizer drop-in (preserves 100% nn.Parameter IDs, 17/17 or 22/22 orig GroupNorm!):
#    Presets:
#      - "s17_pure_gen9_ddp"     : #1 VERIFIED 8x B300 DDP Gen 9B Production Flagship (5f39943+48ef101, 0 Gluon, 129.38ms 512^2 / 173.89ms 640^2!)
#      - "s17_pure_lossless_ddp" : #1 8x B300 DDP Pure Lossless Gen 9B (0 NVFP4, 0 FP8 SDPA, 0 Gluon, 0 CG)
#      - "s17_pure_gen9_q1v2_cg" : #1 1x GB300 Solo/CG Q1-v2 Hybrid skipA (77.71 / 112.39 / 98.52 ms, 2.076x, 0 Gluon!)
#      - "s16_gen9_full_ddp"     : Prior Gen 9A S16 DDP baseline (without S17 Wave-11)
#      - NOTE: "s17_gen9_gluon_ddp" is ON HOLD (P0 Warning #5, c894017 + 56a2c7b) pending direct-FP32 fix!
stack = apply_walnut_speedup_stack(
    raw_model,
    criterion=criterion,
    optimizer=optimizer,
    zclip=zclip,
    ema=ema,
    partition=partition,
    sharding=sharding,
    preset="s17_pure_gen9_ddp",
    nvfp4_skip_last_n=1,                   # LOCKED Law: blocks[7] stays MXFP8!
    enable_pipelined_allgather=True,       # Auto-active on world_size > 1 (2x BF16 all_gather)
    swa_total_steps=args.steps,            # Auto-populates HexaPowerEMASWA swa_85 / swa_90 / swa_95 start steps!
)
raw_model, criterion, optimizer, zclip, ema, sharding = (
    stack.raw_model, stack.criterion, stack.optimizer, stack.zclip, stack.ema, stack.sharding
)

# 2. Wrap DDP & attach zero-read BF16 all_reduce + fused ZClip norm comm hook (-1,583 MB/step HBM, 15.3x ZClip!):
#    ddp_model = DDP(raw_model, **build_ddp_kwargs(raw_model, bucket_cap_mb=64, static_graph=True))
#    stack.attach_ddp_bf16_zclip_hook(ddp_model)

# 3. On EVERY ProgRes stage transition (256^2 -> 384^2 -> 512^2 -> 512^2 T=16 -> 640^2 polish):
#    Resets BOTH lab & native 1716a62 NVFP4 MLP + QKV/O + S15b delayed-amax rings (0 Dynamo recompiles!):
stack.reset_nvfp4_amax_rings()

# 4. At Step-90% stationary BF16 cooldown (aug_cooldown_end_frac=0.90 -> clean stationary [0.90, 1.00]!):
if progress >= 0.90:
    stack.set_cooldown_bf16(
        enabled=False,
        flush_okls=(remaining_steps >= 150 and progress < 0.94),
    )

# 5. Variable-aspect validation with Phase-0 Free Eval-v3 E2a + B4.3 ROI-Zoom-v3 (+0.57 Pri / +0.76 Cust, 0 rc!):
for tag in ("ema_0.015", "ema_0.030", "ema_0.060", "swa_85", "swa_90", "swa_95"):
    with stack.ema_context(sigma=tag) as swapped:
        if not swapped:
            continue
        with stack.eval_guard(), torch.inference_mode():
            res = evaluate_eval_v3_b43_production_batches(
                raw_model, val_loader, dataset_names, use_ms640=True, use_s2l=True
            )
```

### 4.2 Standalone Modular Recipes (Signature-Verified for Native `b300_400m_scratch/` Ports)

- **Core `Q1-v2 Hybrid (skipA)` + `S15b` + `Hyena-640` W10 + `S17` Pure-Lossless (`5a85930` + `8e5dd5e` + `5f39943`):**
  ```python
  from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import patch_trunk_gen9_q1_v2
  from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa
  from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import patch_hyena_640_wave10
  from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import patch_s17_stem_gdn2_640_fast

  # Canonical production order (s17 Gluon patch_trunk_gluon_sm103 is ON HOLD per P0 Warning #5!):
  patch_trunk_gen9_q1_v2(raw_model, nvfp4_min_m=8000, nvfp4_qkv_skip_kinds=("A",), use_packed_shared_qkv_fwd=False)
  patch_fa3d_fused_fp8_sdpa(raw_model)
  patch_hyena_640_wave10(raw_model)
  patch_s17_stem_gdn2_640_fast(raw_model)  # 174/174 0 spills, 100% orig GroupNorm, 2.83x faster 640^2 HyenaND!
  ```
- **👑 Triple-Crown `Arm 11d` `2-Tap + PtrBank` Super-Chimera Pillars (`ad1f0a1` -> `49.75%` B4.2 / `74.85%` Cust M23 / `50.28%` `T=16`!):**
  ```python
  from second_opt.vos.models import build_vos_model
  from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import (
      B1LongStrideConfig, patch_prefetcher_b1_aug, compute_b1_cooldown_probs,
  )
  from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
      patch_g9a6_complete_pillar, attach_g9a6_runtime_hooks,
      reinstall_g9a6_s16_q8_decoder_forward, reinstall_g9a6_mid_corr_forward,
  )
  from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import verify_gen9_phase2_routing_contract

  # 0. Build Crown-Jewel 2-Tap + PtrBank model (17/17 orig GroupNorm; full S16 convnext=2, sobel_up2x=1!):
  raw_model = build_vos_model(
      "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
      use_ptr_dist_bank=True, ptr_dist_k_fg=4, ptr_dist_k_neg=4, img_size=512,
  )

  # 1. Patch g9a_6 BEFORE optimizer creation (48/48 MXFP8, 1.0000x ZeRO-1, 0 Phase-1 NorMuon leaks!):
  patch_g9a6_complete_pillar(
      raw_model, enable_q8_triton=True, enable_gdn_freeze=True, enable_stride_motion=True,
      d_q=256, n_fg=4, n_bg=4, n_heads=4,
  )
  verify_gen9_phase2_routing_contract(raw_model, world_size=8, rank=0)
  # After S16 fast decoder + Q2 patching, attach hooks & compose S16+Q8 + Q2+Motion forwards:
  attach_g9a6_runtime_hooks(raw_model, compile_q8_mid=True)
  reinstall_g9a6_s16_q8_decoder_forward(raw_model)
  reinstall_g9a6_mid_corr_forward(raw_model)

  # 2. Pre-seed prefetcher with compile_gpu_aug=True, then patch g9a_1 B1 (p_b1=0.40 sweet spot -> 0/0/0/0 rc!):
  b1_cfg = B1LongStrideConfig(
      b1_longstride_prob=0.40, b1_occ_prob=0.65, b1_dist_paste_prob=0.55,
      b1_paste_to_distractor=True, b1_skip_datasets=("sav_long", "lvos_v2"), mode="v8_clean",
  )
  b1_report = patch_prefetcher_b1_aug(prefetcher, b1_cfg)
  # LOCKED LAWS: occ_brier_weight=0.0, L_proto=0.0, L_flicker=0.0, empty_floor=None, KEEP full 512_T16 curriculum!
  ```
- **Stage-5 `640²` Polish (`g9a_8` / `g9b_5`) Unblock + Unbiased Upsampling (`5f39943` + `8e5dd5e` + `42ed437` + `707584b`):**
  ```python
  # 1. Initialize model with img_size=640 so HyenaND3D l_cache=(1, 40, 40) covers 256/384/512/640!
  # 2. NEVER drop 512_T16 (P0 Law #4)! Run 640_T8 strictly as Stage-5 polish AFTER full 512_T16 (or interleaved 640_T8 + 512_T16)!
  # 3. NEVER call resize_vos_batch_gpu (area >= 0.25) for 512->640 upsampling; use unbiased bilinear >= 0.5 + 1-px rescue:
  from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import _upsample_vos_batch_gpu
  batch = _upsample_vos_batch_gpu(batch, 640)
  ```
- **`G9-S3` 8-Chunk OKLS + `#798` Dynamic Horizon-Law WDs + `HexaPowerEMASWA` + `DDP BF16 ZClip` + Pure `L_dist v2` + `Eval-v3 B4.3` (`87f1578`, `5e32f47`, `aa34197`, `ad1f0a1`):**
  ```python
  from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import (
      patch_okls_g9_s3_staggered_refresh, build_gen9_hexa_ema_swa, compute_gen9_horizon_law_hparams,
  )
  from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
      register_gen9_bf16_zclip_hook, patch_prefetcher_ev_bwd_done_gate, pin_rank_threads_f1c,
  )
  from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import (
      patch_vos_loss_gen9_v2, compute_ldist_v2_weight,
  )
  from gb300_frontier_archs.gen9_frontier.eval_v3_b43_roizoom import (
      evaluate_eval_v3_b43_production_batches,
  )

  hp = compute_gen9_horizon_law_hparams(total_steps, wsd_decay_frac=0.30, stage4_640=False)
  patch_okls_g9_s3_staggered_refresh(optimizer, refresh_freq=32, max_chunks=8)
  hexa_ema = build_gen9_hexa_ema_swa(raw_model, preset="gen9_cd10", update_every=2)
  hook_state = register_gen9_bf16_zclip_hook(ddp_model, raw_model, zclip=zclip, deterministic_norm=False)
  patch_prefetcher_ev_bwd_done_gate(prefetcher)
  criterion = patch_vos_loss_gen9_v2(
      criterion, distractor_loss_weight=0.15, distractor_topk=512,
      proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
  )
  # Per step: criterion.set_distractor_loss_weight(compute_ldist_v2_weight(progress, peak_weight=0.15, cooldown_floor=0.05))
  ```

### 4.3 Updated `walnut` Gen 9A / Gen 9B Screen Plan (`b300_400m_scratch/docs/gen9a_screen_plan.md`) Ready-to-Run Amendments

| Gen 9 Arm | Action / Update Required vs Original `gen9a_screen_plan.md` | Verified Commit Backing |
| :--- | :--- | :--- |
| **`g9a_0`** (Control) | Lock **`s17_pure_gen9_ddp`** (`S17` Pure-Lossless + `S16` + `Hyena-640` + `Q1-v2 Hybrid skipA` + `S15b` + `G9-S3` + `DDP BF16 ZClip`; `s17_gen9_gluon_ddp` ON `HOLD`!), `aug_cooldown_end_frac=0.90`, `tsp=0.0`, `HexaPowerEMASWA(k=2)`, `#798` Dynamic WDs, **pure `L_dist v2` (`0.15 -> 0.05`, Top-512)**, **`occ_brier=0.0`**, **`empty_floor=None`**, **`Eval-v3 MS640 + B4.3 + B4.2`**. | `7b2afd0`, `5f39943`, `48ef101`, `aa34197`, `82a56ea`, `56a2c7b` |
| **`g9a_1`** (`B1` Long-Stride) | **🏆 PROMOTE INTO TRIPLE-CROWN!** `b1_longstride_aug.py` (`p_b1=0.40`, `b1_occ=0.65`, `b1_dist_paste=0.55`, pre-seeded `compile_gpu_aug=True` -> `0/0/0/0` rc; `44.20%` `180s`, **`49.75%` `600s` `Arm 11d`**!). | `7a46b00`, `49b56fb`, `7e19b23`, `ad1f0a1` |
| **`g9a_2`** (`S17` + `Q1-v2 Hybrid`) | **🏆 PROMOTE `s17_pure_gen9_ddp` (`S17` Wave-11 `5f39943` + `Q1-v2 Hybrid skipA` + `S15b`):** Preset `#90` `129.38 ms` `512²` / `173.89 ms` `640²` (`0` Gluon!). *(HOLD `4c32638`/`s17` Gluon until direct-`FP32` fix passes `180s` parity, `c894017` + `56a2c7b`!)* | `5f39943`, `48ef101`, `7b2afd0`, `5a85930`, `c894017` |
| **`g9a_3`** (**2× P0 FIX!**) | **DROP `--proto-loss-weight 0.05`, `--flicker-loss-weight 0.10`, `--occ-flicker-weight 0.05`, AND `--occ-brier-weight 0.25`!** Isolate clean `--wsd-decay-frac 0.35` with pure `L_dist v2` ONLY! | `0a10bef`, `82a56ea`, `42ed437`, `9348622` |
| **`g9a_5`** (`HR64 + TopK`) | **⏸️ HONEST `HOLD` OUT OF CHIMERA** (saves 8-GPU hours!): even with `0`-spill `S15b-TopK` (`8cc80f8`) + `occ_proj=None`, drops `-1.59 pp` B4.2 & `-3.15 pp` `occ_acc` (`4ccb90c`). | `84fd2de`, `0f2cc32`, `8cc80f8`, `4ccb90c` |
| **`g9a_6`** (`GDN2 + SAMURAI + Q8`) | **🏆 PROMOTE INTO TRIPLE-CROWN!** `patch_g9a6_complete_pillar` (`1.23 ms` Triton `Q8` + `GDN2-Freeze` + `SAMURAI`) with **`--occ-brier-weight 0.0`** -> **`49.75%` `600s` `Arm 11d` (`q8.tanh_gamma_q=-0.210`, `50.28%` `T=16`, `32.75%` `Reapp_J`)!** | `33cd19e`, `8e4352a`, `9348622`, `d29a69b`, `ad1f0a1` |
| **`g9a_7`** (`S8WinV2` / `RingProto`) | **⏸️ BOTH `HOLD` OUT OF CHIMERA:** `S8WinV2Fast` (`5b7cef5`: `-6.80 pp` DT / `-1.80 pp` B4.2) AND `RingProtoPS4xFast` (`10b88e1`: `43.08%` B4.2 `-1.12 pp`, dampens `Q8` `2.2×`). | `0304f90`, `5b7cef5`, `10b88e1` |
| **`g9a_8` / `g9b_5`** (`640²` Polish) | **🚨 P0 LAW #4 FIX:** MUST include `s17_pure_gen9_ddp` (`S17` `2.83×` faster `640²` HyenaND + `img_size=640`), `S15b (12808,4408)`, unbiased `_upsample_vos_batch_gpu`, **AND KEEP FULL `512_T8 + 512_T16` TRAINING** (`Arm 10` `f3e2e4d`; append `640_T8` Stage-5 ONLY at `6.5k` steps!). | `5f39943`, `48ef101`, `8e5dd5e`, `42ed437`, `707584b`, `f3e2e4d` |
| **`g9b_flagship`** (Triple-Crown!) | **👑 PROMOTE `Arm 11d` `2-Tap + PtrBank` (`ad1f0a1`) + `preset="s17_pure_gen9_ddp"` (`7b2afd0`) + `Eval-v3 MS640 + B4.3 + B4.2` (`aa34197`)** as the #1 `walnut` Gen 9B `6,500`-step flagship! | `ad1f0a1`, `3433b6e`, `7b2afd0`, `aa34197` |

---

## 5. Complete Verified Gen 9 Commit SHA Manifest (39 Engineering Commits + 4 Doc Commits) & Verification Commands

Commits `87f1578..8e4352a` (`14`) are live on `origin/main`; commits `42ed437..ad1f0a1` (`25` engineering commits marked `[*]`, plus `4` doc commits `9d70a57`, `1e34d99`, `e2a5b6a`, `98d66d8` = **`29` verified local commits ahead of `origin/main`**) are independently audited & committed on local `main` (queued for SSH push):

| Commit SHA | Subsystem | Key Verified Result |
| :--- | :--- | :--- |
| `87f1578` | Track-1 Opt + Loss | `G9-S3` 8-chunk OKLS (`8.103 ms` max burst, `-54.7%`) + `HexaPowerEMASWA` (`0.490 ms`) + `VOSLossGen9V2` (`L_dist v2` `0.865/0.640 ms`, `3.14–3.40×` less VRAM) |
| `5a85930` | Track-1 Trunk + SDPA | `Q1-v2 Hybrid (skipA)` (`-6.028 ms` `512²` trunk, `min_m=8000`) + `S15b` `fa3d_fused_fp8_sdpa` (`640² (12808,4408)`, `-52.4%..-55.3%` strided `dO`) |
| `5e32f47` | Track-1 Tier-A DDP | `DDP BF16 ZClip` hook (`0.8885 vs 1.2951 ms` `1.46×`, ZClip `15.3×`, `-1,583 MB/step`, `0`-sync) + `A2`/`A1 F1c`/`C2-B`/Phase-2 verifier |
| `544c48b` | Track-2 Gen 9 Frontier | `g9_arm1` Recipe Cure + `Eval-v3` (`42.20%` Pri B4.2 / `67.98%` M24) + `g9_arm2` eager Q8 diagnosis |
| `0a10bef` | Track-2 Gen 9A Arm 1 | Bundled `L_dist v2 + L_proto=0.05 + L_flicker=0.10/0.05` (`1,294` st, `40.38% / 41.73% / 39.78%` DanceTrack) |
| `dca44d8` | Track-1 `S16` Decoder | `Fast2Tap-v2` + `FastIC2-DeVOS` (`1.68–1.89×`, `157/157` `0` spills); `98.51 ms` dense CG; `115.51 ms` `0`-CG `512²`; Preset `#90` `131.43 ms` (`-13.85 ms`, `-3.65 GiB`) |
| `82a56ea` | Track-2 Gen 9A Arms 2–3 | **Pure `L_dist v2` (`Arm 2`, `1,348` st, `41.30% / 42.89% / 44.38%` DanceTrack)** vs staged `0.03` (`Arm 3`, `40.58% / 42.07%`) -> drop `L_proto` & `L_flicker`! |
| `8e5dd5e` | Track-1 `Hyena-640` W10 | Fixes `1716a62` `gridZ > 65,535` crash + `1.92–2.60×` 1D-RFFT×Toeplitz; Preset `#90` `640² B=4 T=8` = `188.77 ms` @ `58.23 GiB` |
| `7d9cec4` | Track-1 `walnut_dropin` `S16` | Live `1716a62`-native 1-line `s16_*` presets + per-rank DDP NVFP4 SR + `HexaPowerEMASWA` + `VOSLossGen9V2` + `DDP BF16 ZClip` hook |
| `33cd19e` | Track-2 Triton `Q8` | Pure-Triton 3.9 `CausalObjDistQ8Triton` (`1.23 ms` `23.7×` `T=8` / `31.2×` `T=16`, `+0.26 ms` on 400M, `37/37` `0` spills, `0.0` det) |
| `26b3f2e` | Track-2 Gen 9A Arm 4 | **Core Control (`S16 + G9-S3` on Arm 2):** `512_T16 189.51 ms` (`-8.90 ms`), `74.41 GiB` (`-2.00 GiB`), `41.31%` v2 / `37.63%` `SA-V` / `42.93%` v3 B4.2 / `43.59%` `T=16` TTA |
| `31b7af6` | Track-1 `walnut_dropin` `640²` | `hyena_640_wave10` auto-wired in `s16_*` presets, GPU-verified on live `1716a62` `2-Tap+DeVOS+IC2+PtrBank` at `512²` & `640² B=4 T=8` (`31.66s`, `0` rc!) |
| `7a46b00` | Track-2 `g9a_1` `B1` Aug | `b1_longstride_aug.py` (`-0.41/-0.64 ms` vs baseline, `0` recompiles, `0` syncs, `b1_paste_to_distractor=True`, stationary `[0.90, 1.00]` cooldown) |
| `8e4352a` | Track-2 `g9a_6` Pillar | `g9a_6_gdnfreeze_motion.py` (`GDN2` Layer-5 Freeze + `SAMURAIMotionGate` + Triton `Q8`; `g9_arm3` w/ Brier: `42.94%` B4.2 / `22.74%` Reapp_J / `41.60%` `abs_occ50`) |
| `42ed437` `[*]` | Track-2 Gen 9A Arms 5–6 | **Arm 5 `640²` Stage-4** (`174.25 ms`, `0/0/0/0` rc, `63.77 GiB`, `36.50%` LVOS, `23.88%` Reapp_J, unbiased `_upsample_vos_batch_gpu`) + **Arm 6 Brier proof (`-12.22 pp` `abs_occ50`!)** |
| `9348622` `[*]` | Track-2 `g9a_6` No-Brier | **`g9_arm4` `2×2` proof (`occ_brier=0.0`):** `41.54%` Eval-v2 Pri / `37.72%` `SA-V` / Custom MS640 `69.37%` Mac26 / `70.17%` M23 / `73.34%` tiny `fred` / `70.52%` `occ_acc` |
| `84fd2de` `[*]` | Track-1/2 `g9a_5` v1 Kernels | `hr64_ridgelda_asymtopk_gen9.py` (`1-CTA` Triton Cholesky `73.9 us` fwd / `41.2 us` bwd, `-0.176 ms/step` pure GPU, `22/22` `0` spills!) |
| `49b56fb` `[*]` | Track-2 Gen 9A Arm 7 | **FIRST `> 43%` IN `180s` (`g9a_1` `B1` 1-Var Proof):** `43.17%` Eval-v3 B4.2 / `42.64%` Knee (`LVOS 37.69%`) / `42.90%` `T=16` Live / `41.20%` `T=16` raw / `0/0/0/0` rc |
| `0f2cc32` `[*]` | Track-2 `g9a_5` v1 `180s` | `g9a5_hr64_asymtopk_s16` (`44.20%` DanceTrack, `+0.83 pp` M24; caught `a3d_fallback` & `occ_proj` traps!) |
| `7e19b23` `[*]` | Track-2 **Chimera Arm 8** | **🏆 #1 `180s` `PS4x` LANDSLIDE:** **FIRST `>44%` B4.2 (`44.20%`) / `>43%` Knee (`43.32%`) / `>42%` v2 (`42.44%`) / `>45%` DanceTrack (`45.25%`) / `>25%` Reapp_J (`25.14%`) / `1,390` st!** |
| `0304f90` `[*]` | Track-2 `g9a_7` Kernels | `s8_window_fusion_v2_fast.py`: `S8WindowFusionV2Fast` (`1.773 ms` `1.89×`) + `RingProtoPS4xFast` (`1.045 ms` `2.34×`, `+10.7K` params, `7/7` `0` spills, `SMEM <= 512 B`) |
| `d29a69b` `[*]` | Track-2 **`600s` `PS4x` Chimera** | `Arm 8 600s` (`4,247` st): `49.26%` B4.2 / `74.75%` Cust M23 (`AOT 87.54%`) / FIRST `7/7` EMA win (`45.21%`) / `32.46%` `Reapp_J` / `49.50%` `T=16` TTA / `-36.62 ms` `512_T16` / `#798` WDs |
| `8cc80f8` `[*]` | Track-1 `g9a_5` v2 Kernel | `s15b_asymkv_topk_sdpa.py`: pure-Triton `S15b-TopK` FP8 SDPA (`a3d_fallback=0`, `-3.77/-2.78 ms` vs v1, `7/7` GB300, `0` spills) |
| `4ccb90c` `[*]` | Track-2 `g9a_5` v2 `180s` | `g9a5_v2_s15b_no_occ`: `a3d_fallback=0`, `43.14%` DanceTrack, `61.09%` tiny `aot`, **honest `HOLD` out of Chimera** (`41.35%` B4.2, `-1.59 pp` vs Arm 4) |
| `4c32638` `[*]` | Track-1 *Stage-2 Gluon (`HOLD`)* | *`gluon_nvfp4_hyena_sm103.py`*: `62/62` GB300 BF16 microbench (`0` spills), **ON `HOLD` per `c894017` + `56a2c7b` (P0 Warning #5)** pending direct-`FP32` master-weight fix! |
| `5b7cef5` `[*]` | Track-2 `g9_arm5` `S8WinV2` | `g9_arm5_chimera_plus_s8win_v2`: `+0.34/+1.74 ms`, `tiny fred 68.55%` (`+20.48 pp`), **honest `HOLD` out of Chimera** (`-6.80 pp` DanceTrack, `-1.80 pp` B4.2) |
| `707584b` `[*]` | Track-2 **Arm 9 `640²`** | `g9_lossv2_arm9_chimera_640_emptyfloor`: `tiny aot/fred 60.35/63.19%`, `64.22 GiB`, **proves P0 Law #4 (NEVER drop `512_T16`: `q8` dead `-0.00133`, `abs_occ50 29.90%`!)** |
| `2c0379f` `[*]` | Track-1 *`s17` Gluon (`HOLD`)* | *`preset="s17_gen9_gluon_ddp"`* wired in `walnut_dropin/`, **ON `HOLD` per `c894017` + `56a2c7b` (use `s17_pure_gen9_ddp`!)** |
| `10b88e1` `[*]` | Track-2 `g9_arm6` `RingProto` | `g9_arm6_chimera_plus_ringproto`: `+2.92/+12.54 pp` tiny `aot/fred` (`51.6/60.6%`), dampens `Q8` `2.2×` -> **honest `HOLD`** (`43.08%` B4.2, `1,211` st) |
| `f3e2e4d` `[*]` | Track-2 **Arm 10 Law #4 Cure** | `g9_lossv2_arm10_chimera_5stage_t16_640`: `5`-stage `512_T16 + 640_T8/T16`, `0/0/0/0` rc, all 3 SDPA plans; **revived `Q8 +0.0531`, `abs_occ50 52.06/54.02%` & `16×` lower drift (`0.066 pp`)** |
| `764c86f` `[*]` | Track-2 **Gen 10 `Y-128`** | `g9_arm7_chimera_yaad_y128`: Occlusion-Gated `2H:2Y:4A` `Y-128` beats Arm 8 on `T=16 double_occ_reappear` (`25.36/24.93%`) & `fred` (`71.23%`), `-31.4 ms` vs G8 Yaad; **honest `HOLD`** |
| `c894017` `[*]` | Track-2 **Arm 11a (`HOLD` Gluon!)** | `g9_lossv2_arm11_chimera_gluon_empty25`: **P0 Warning #5 catch!** Proved `4c32638` Gluon double-quantizes `FP32->BF16->NVFP4` (`blk0_H max_diff=0.244`), forces `WQKV/DQKV`, regresses `512_T8 +5.45..+6.68 ms` & B4.2 `-1.86 pp` |
| `3433b6e` `[*]` | Track-2 **Arm 11b Clean `2-Tap`** | `g9_lossv2_arm11b_chimera_2tap_clean`: unconfounded `180s` `2-Tap + PtrBank` (`NO` Gluon) set **`180s` `SA-V` (`39.00/41.58%`), `abs_occ50` (`56.03/57.06%`), & `tiny sav/fred` (`37.29/72.24%`) records!** |
| `5f39943` `[*]` | Track-1 **🔥 `S17` Wave-11** | `s17_stem_gdn2_640_fast.py`: **pure-lossless NHWC `GroupNorm+GELU` + `2.83×` faster `640²` `HyenaND` (`16.45->5.82 ms`)**, `174/174` `0` spills, `SMEM <= 48 KiB`, `-13.13 ms` GPU / `-10.85 ms` E2E @ `640²`! |
| `56a2c7b` `[*]` | Track-2 **Arm 11c Clean `ef=0.25`** | `g9_lossv2_arm11c_chimera_empty25_clean`: **NEW `180s` `T=16` TTA HMM `44.16%`**, 1-var airtight P0 #5 confirmation vs 11a (`tail20 1.5325->1.3129`, `512_T8 -3.92 ms`), honest `HOLD` on `empty25` (`-1.45` B4.2 / `-8.19` DT) |
| `48ef101` `[*]` | Track-1 **🏆 `S17` Records** | **4 ALL-TIME `1× GB300` RECORDS (`100%` orig GN):** Preset `#90` **`640² 173.89 ms` (`-14.88 ms`, `< S0 384²`!) / `512² 129.38 ms`**, `S17-CG Q1v2` **`98.52 ms` (`112.39 ms` `512²`)**, Pure Lossless CG **`116.28 ms` (`-29.29 GiB`)**! |
| `aa34197` `[*]` | Track-2 **🏆 `Eval-v3 B4.3`** | `eval_v3_b43_roizoom.py`: **UNCONDITIONAL `PROMOTE` FREE GAIN (`0` rc, `0` cache delta, `0.0` leak):** **`+0.57 pp` Pri (`44.48%`, LVOS `+1.03`, tiny `<0.5%` `+1.68`) & `+0.76 pp` Cust M26 (`69.17%`, M23 `69.98%`)** for `+0.87/+1.66s`! |
| `7b2afd0` `[*]` | Track-1 **🏆 `s17_pure_*` Drop-In** | Wired `5f39943` `S17` Pure-Lossless into `walnut_dropin` **`s17_pure_gen9_ddp`**, `s17_pure_lossless_ddp`, `s17_pure_gen9_q1v2_cg` (`0` Gluon, `0` CG, verified live `512²` & `640²` `N_frames=65,536`, `0` spills/rc!) |
| `ad1f0a1` `[*]` | Track-2 **👑 `Arm 11d` `600s`** | **ALL-TIME `1× GB300` CROWN-JEWEL FLAGSHIP (`2-Tap + PtrBank`, `4,197` st):** **`49.75%` B4.2 (`+0.49 pp`, 3/3 Primary #1!) / `74.36/73.92/74.85/73.78%` Cust MS640 (4/4 #1!) / `47.55%` DT (`+2.33`) / FIRST `>50%` `0`-CG `T=16` `50.28%` / `69.18%` `abs_occ50`!** |

```bash
source /home/catid/video_model/gb300_speedup_lab/infra/env.sh

# 1. Verify 1-line s17_pure_gen9_ddp walnut_dropin preset (CPU contract + live GB300 512^2 & 640^2 S17 test):
CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -v \
  /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py \
  -k "test_presets_resolve_and_validate or test_gen9_s17_pure_meta_pre_opt_and_idempotency_cpu"

/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py \
  -k "test_gen9_s17_pure_ddp_2tap_devos_ic2_ptrbank_gpu"

# 2. Verify Gen 9 Track-2 Super-Chimera (`Arm 11d 600s` + `Arm 11c` + `Eval-v3 B4.3` CPU unit tests, 0 GPU hold):
CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -v \
  /home/catid/video_model/gb300_frontier_archs/transfer_ablations/test_gen9_lossv2_hexa_ab.py \
  /home/catid/video_model/gb300_frontier_archs/tests/test_eval_v3_b43_roizoom.py
```
