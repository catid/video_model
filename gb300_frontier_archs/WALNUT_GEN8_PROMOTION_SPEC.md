# `walnut` (`8× NVIDIA B300`) Gen 8 Executive Promotion Playbook

> **Scope:** Synthesizes **all verified Wave 6 / Wave 7 / Wave 8 Track 1 (`gb300_speedup_lab/`) + Track 2 (`gb300_frontier_archs/`) + `walnut` Gen 8A/8B (`b300_400m_scratch/`, `eda7b58` / `e5c9f6a` / `1716a62`)** systems, Triton 3.9 kernel, optimizer, recipe, and architecture breakthroughs measured on `gemini1` (`1× NVIDIA GB300 256GB`, `sm_103`, `Python 3.13.15`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0` — exact software & silicon parity with `walnut`) through commits `d140bf8`, `37c922c`, `d2a236a`, `23ab640`, `8764b49`, `d383cff`, `46e27e9`, `38ca7f3`, `2e2a2fc`, `eda7b58`, `2fec587`, `2be8f51`, `a8378da`, `a41cb13`, `e5c9f6a`, `bbd1c35`, `d09714b`, `01438af`, `c7a7f8b`, `f071e0a`, `2253ab4`, `5e643ae`, `c8d71c9`, **`1716a62`** (live `walnut` 5/5 8-GPU-gated Gen 8B native sync: `91.73 ms` solo / `105.8 ms` 8-GPU `W8+S12+S13+S14 L2/Q1`, `0.003 ms` SymInt aug, `0` reducer warnings, `TTA-HFlip full`, `scale_jitter=0.25`, Preset `#90`), and **`1c1e3da`** (Wave 7D-2 `Q4` `VOSLossQ4` + `Q2 PtrBank` fix: **`109.91 ms`** blended dense-query / **`128.78 ms`** blended lossless / **`147.62 ms`** `512²` non-CG lossless!).
> **Verification Standard:** Every promoted stack passed independent code audit (`@bug-hunter`), GPU unit/parity/gradcheck & full-step verification (`@bench-verifier`), `SMEM <= 99 KiB` & `0` register spills across all Triton 3.9 kernels, `0.0` exact bitwise determinism (zero non-deterministic atomics), `0` Dynamo steady/cooldown/eval recompiles, `0` dynamic cache growth, `0.0` EMA/SWA restore diff, `1.0000×` 8-GPU ZeRO-1 balance, `16/16` (`PS4x`) or `17/17` (`2-Tap` / `s=2` Sobel) original `nn.GroupNorm` intact (**`0` `RMSNorm2D`**), and **`1,883`-track Dual-Val** (`598` Primary `DAVIS17 / LVOS_v2 / SA-V` + `1,285` Custom across `26` domains, all `6` weight sets `live`, `ema_0.025/0.060/0.105`, `swa_85/90`) + **`598`-clip Native `T=16` Long-Horizon Stress Eval** + **`Composed S2L+RZ+HMM`**.

---

## Executive Summary (One-Glance Promotion Recommendations for `walnut` `8× B300`)

1. **Tier 0 — #1 ALL-TIME Pure-Lossless Stack (`S14 + Q4 + OptW3/W4`, `147.62 ms` Non-CG `512²` / `128.78 ms` Blended CG — ZERO Architecture Changes!):**
   - Stacks `S10` (`stem_decoder_wave5`, `d140bf8`) + `S11` (`gdn2_core_wave6` zero-intermediate `GDN2` core, `d140bf8`) + `S12` (`hyena_q3_wave7` Pre/Post-FFT zero-saved-intermediate fusion, `23ab640`/`8764b49`) + `S13` (`mfbank_corr_q2_wave7` 2D-TMA `MFBank` + Split-C `64×64` `AnchorCV2` + `AdjStatsFlow` + `ConcatRMSNorm`, `d383cff` + Gen 8B `PtrBank` `[P0-1/P0-2/P1-2]`) + `S14 L2` (`nvfp4_shared_qkv_crossblock` cross-block deferred-residual MXFP8, `2e2a2fc`/`f071e0a`) + **`Q4`** (`vos_loss_q4_wave7` pure-Triton fused eager `VOSLoss v2 + S4 + L_dist`, `1.779–1.826 ms` & `12.4–18.8×` lower loss VRAM!) + `OptW3/W4` (`opt_wave3_syrk_ns` + `opt_wave4_okls_tma_syrk`, `bba28c3`/`d2a236a`) + Wave 8 `PS4x-W8` (`ps4x_sobel_wave8`, `38ca7f3`/`2253ab4`) / `PtrBank-W8` (`ptr_distractor_mfbank_wave8`, `c7a7f8b`).
   - **Verified `1× GB300` Records (`1c1e3da`):** **`147.62 ms`** `512²` **non-CG** pure lossless (`-76.91 ms` / `1.521×` vs `S0` `224.53 ms`, first sub-`148 ms` non-CG!), and **`128.78 ms`** blended **CG** lossless (`1.588×` vs `S0` `204.50 ms`, **`34.58 GiB` `-27.16 GiB`**) — **100% original `GroupNorm` intact, `0` `RMSNorm2D`**.
   - **1-Line Drop-In Presets:** `preset="s14_lossless"` (CG, `1× GB300`) and `preset="gen8b_ddp_l2_nocg"` (**`0` CUDAGraphs**, `8× B300` DDP-native!).

2. **Tier 1 — #1 ALL-TIME `100%` Dense-Query `T=8` & Sub-`110 ms` Champion (`S14 + Q1 + Q4`, `nvfp4_skip_last_n=1` Empirically Locked!):**
   - Adds Wave 6A fused `ReLU²` single-load `128×128` delayed-amax `NVFP4` MLPs (`blocks[0..L-2]`, `min_m=10000`, FP32 `dw`, `2.50×` grad headroom) + Wave 7A **`Q1` Interior `NVFP4` Shared-QKV/O (`blocks[1..L-2]`; strictly MXFP8 on `blocks[0, L-1]` and all `AsymKV wk/wv`!)** + `4× cuDNN 9.26 FP8 SDPA` (`(8200, 2824)` & `(16392, 4872)`) + Step-90% BF16 cooldown via unified `set_all_nvfp4_enabled` / `reset_all_nvfp4_amax_rings` (`f071e0a`).
   - **Track 1 Speed Record (`1c1e3da`):** **FIRST SUB-`110 ms` (`109.91 ms`) blended `100%` dense-query stack (`1.861×` vs `S0`)** with `S14-CG+ult3-W6+Q1+Q4` @ **`34.34 GiB` (`-27.40 GiB`**, `17/17` original `GroupNorm`, `0` token dropping)!
   - **Track 2 `180s` `T=8` Grand Slam (`q1_arm1`, `2be8f51`):** `1,645` dense steps (`+211` vs Gen 7 `ult3`!), `35.94 GiB`, **`42.24%` Pri HMM** (`+1.64 pp` vs Gen 7 `ult3` `40.60%`!), **`41.30%` Pri Raw** (`+1.82 pp`!), **`41.72%` Pri Occ@0.50** (`+1.16 pp`!), **`64.61%` Cust Macro**, **`65.87%` Cust Micro** (`+0.67 pp`!), `0` recompiles!
   - **Empirical `nvfp4_skip_last_n=1` Lock (`q1_arm1` vs `q1_arm3`, `bbd1c35`):** Putting `block[7]` MLP in NVFP4 (`nvfp4_skip_last_n=0`) gains `+25` steps (`1,670` vs `1,645`, `-1.25 ms` @ `512²`) BUT loses **`-0.72 pp` Pri HMM** (`41.52%` vs `42.24%`), **`-0.63 pp` Raw**, **`-0.52 pp` Occ@0.50**, and **`-0.33 pp` Cust Micro** -> **LOCK `nvfp4_skip_last_n=1` permanently!**
   - **1-Line Drop-In Presets:** `preset="s14_q1_ult3"` (CG, `1× GB300`) and `preset="gen8b_ddp_q1_nocg"` (**`0` CUDAGraphs**, `8× B300` DDP-native!).

3. **Tier 2 — #1 ALL-TIME `600s` `walnut`-Horizon Proof (`q1_arm4_600s_s14_ult5_q1_t16`, `bbd1c35` — FIRST `>50%` `T=16` HMM & FIRST `>70%` Cust Macro / `>71%` Cust Micro!):**
   - Full `600s` iso-time proof of **`S14 + Q1` (`nvfp4_skip_last_n=1`) + `fwd_interleave50` `T=8+T=16`** (`5,071` dense steps — `+668` st / `+15.2%` vs Gen 7 `flagship3_ult5_600s` `4,403` st!; `52.05 GiB`; `68.3 / 89.6 / 130.4 ms` `T=8` & **`232.7 ms` `512² T=16`** [`-43.4 ms` vs Gen 7 `276.1 ms`!]):
     - **#1 ALL-TIME `T=16` HMM-Bayes: `50.80%`** (`+1.19 pp` vs Gen 7 `flagship3` `49.61%`, **FIRST `>= 50%`!**)
     - **#1 ALL-TIME `T=16` Occ@0.50: `49.96%`** (`+1.46 pp`), **`T=16` Raw `48.38%`** (`+0.71 pp`), **`double_occ 51.86%`**, **`cut_reentry 49.56%`**, **`absent_empty_acc 74.48%`**, **`reappear_J 32.31%`** (`gap1 33.63%`, `gap2 30.67%`)
     - **#1 ALL-TIME `T=8` Cust Macro: `70.25%`** (**FIRST `>= 70%`!**), **#1 ALL-TIME `T=8` Cust Micro: `71.03%`** (**FIRST `>= 71%`!**), **`T=8` Pri HMM `45.08%`** (`+0.06 pp`), `0` steady/cooldown/eval recompiles, `0` NaNs/spikes!
   - **1-Line Drop-In Preset:** `preset="s14_q1_ult5_t16"` (auto-configures `TrunkCUDAGraph(max_cached_stages=2)` + `Q4` zero-graph eager loss + `cuDNN 9.26 FP8 SDPA` on `(8200, 2824)` & `(16392, 4872)`!).

4. **Tier 3 — `walnut` Gen 8B `8× B300` Mega-Showdown Stack (`eda7b58` + `W8 + S12 + S13 + S14 (L2+Q1) + Q4` -> `~101.8–103.8 ms` Non-CG `512²`, `~6,050–6,150` Steps in `600s`!):**
   - Combines `walnut`'s Gen 8A verified `120s` winners (`e5c9f6a`: **`temporal_stride_prob=0.0`** `48.40%` Pri EMA `[+0.76 pp]`, **`L_dist=0.20`** `50.16%` Comp Pri `[+0.65 pp]` — first `>50%` at `120s`!, **`Composed S2L+RZ+HMM`** `10/10` unanimous win, **`S10 2-Tap`** `+0.42 pp`, **`PS4x + IC2-DeVOS + L_unc`** `#1` `vLoss 1.4545` & `#1` Comp Cust `74.83%`) with **`W8 + S12 + S13 + S14 (L2+Q1) + Q4`** (cutting `8× B300` non-CG `512²` from `110.0 ms` -> **`~101.8–103.8 ms`** and `34.60 -> ~32.5 GiB`!), **Stage 1–2 `data_ms` prefetch fix** (`+200–250` steps), **R14 causal `scale_jitter` + H-Flip TTA**, and **#764 `6500st` Horizon-Law WD** (`g8b_1..8` matrix in `b300_400m_scratch/docs/gen8b_600s_matrix_plan.md`).
   - **Decisive Architecture Eliminations (Cross-Confirmed on BOTH `1× GB300` & `8× B300`!):**
     - **`L=12 D=1536` (`g8a_arm2`, `01438af` & `walnut g8a_7`, `e5c9f6a`):** 100% kernel-ready (`72/72` MXFP8, `11/12` NVFP4, `1.0000×` ZeRO-1, `0` recompiles), **HARD REJECT** on iso-time (`-1.72 pp` `T=8` HMM / `-1.85 pp` `T=16` HMM on `gemini1`; `-0.60 pp` & `1` spike on `walnut`) — **`L=8 D=2048` decisively wins!**
     - **`Y-128` `CorrYaad-ETTT` (`yaad_arm8/9`, `2fec587` & `walnut g8a_6`, `e5c9f6a`):** Persistent-SRAM Triton `Y-128` (`46e27e9`) is 100% DDP-native (`0` CUDAGraphs; `2H:2Y:4A` `yaad_arm8` beats `2H:2G:2Y:2A` `yaad_arm9` by `+1.12 / +1.65 pp`), **HARD REJECT** for `600s` `8× B300` (`-1.95 pp` on `walnut g8a_6`) — retain as a research/streaming fast-weight alternative.
     - **`PtrBank-W8 + L_dist` (`c7a7f8b` & `5e643ae`, `g8b_ptrbank_ldist_s14_q1_t16`):** Pure-Triton `PtrBank-W8` cuts `eda7b58` eager `PtrBank` `4.06×` (`<0.35 ms` GPU!), making `PtrBank-W8 + L_dist + S14 Q1` **faster** than `g8a_arm1` (`-1.69 ms` `T=8`, `-1.17 ms` `T=16`) while boosting **`T=16` HMM `+0.26 pp` (`42.19%`)**, **`T=16` Raw `+0.89 pp`**, **`cut_reentry +1.69 pp`**, **`Cust Comp M24 +0.39 pp`**, **`personpath22 +1.91 pp`**, **`dancetrack raw +1.30 pp`**, and **`mosev2 comp +0.74 pp`**! On `walnut` `T=8` `120s` screen (`g8a_3` vs `g8a_2`), `L_dist=0.20` alone drives the Primary win (`50.16%` vs `49.79%`) while `PtrBank` shines on multi-object / `T=16` / crowded Custom (`+1.32 pp` Cust Comp) — lock **`L_dist=0.20`** into ALL `g8b_1..8` runs and keep **`PtrBank-W8`** cleanly auto-wired in `walnut_dropin` whenever `use_ptr_dist_bank=True`!

---

## 1. Verified Wave 6 / 7 / 8 Track 1 Kernel & Systems Matrix (`1× GB300` & `8× B300`)

### 1.1 Standalone & Cumulative Wave 6–8 Kernel Inventory (100% Verified on `sm_103`)

Every kernel below satisfies **`SMEM <= 99 KiB`**, **`0` register spills**, **`0.0` exact bitwise determinism** (zero non-deterministic scatter atomics), **public `torch.library.Library(..., "IMPL")` `AutocastCUDA`** (zero private `_lib.impl` / `_ExcludeDispatchKeyGuard`), **`16/16` or `17/17` original `nn.GroupNorm` intact (`0` `RMSNorm2D`)**, and **`0` Dynamo recompiles**.

| Wave / Tag | Module (`Commit`) | What It Replaces / Fuses | Verified Standalone / Stacked Speedup (`1× GB300`) | VRAM / HBM Impact | Pytest & Kernel Hygiene |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Wave 5A (`S10`)** | `loss_corr/stem_decoder_lossless_wave5.py` (`d140bf8`/`8764b49`) | Zero-cat split `ConvGNAct` + pure-Triton fused `SobelBoundaryConvexUpsample2x` + `060f16e` `devos`/`iter_corr`/`ps4x` guards | `S10` `512² 153.73 ms` (`-11.07 ms` vs S9; `dec 2.50×`), `S10-CG 99.37/157.26 ms` | `34.65 GiB` CG (`-27.09 GiB` vs S0) | `48/48` pytest, `267/267` grad parity, `17/17` GN |
| **Wave 5B (`OptW3`)** | `opt_ema/opt_wave3_syrk_ns.py` (`bba28c3`) | Blackwell 2D-TMA upper-tri `SYRK` + fused `A^2+Poly` NS5 + `6c29c46` `pre/post_aux_conv_opt` | `S10-CG+OptW3 97.75/155.73 ms` (`-1.57 ms` BF16 / `-1.99 ms` FP8) | `+0.00 GiB` BF16 | `72/72` pytest, `0.0` SYRK sym |
| **Wave 6C-2 (`OptW4`)** | `opt_ema/opt_wave4_okls_tma_syrk.py` (`d2a236a`) | `NorOKLS` 1-launch split-half 2D-TMA upper-tri `SYRK` + FP32 EMA | `97.55/155.67 ms` (`p90 99.95 ms`, `attn_opt 1.29–1.32×`) | **`-2.05 GB/step`** `U_buf` HBM (`+0.00 GiB`) | `34/34` pytest, `0.0` err/sym, `0` spills |
| **Wave 6C-1 (`IC2/DeVOS`)** | `gen7b_kernels/ic2_devos_fast_wave6.py` (`37c922c`) | Stride-2 `2×2` `PS4x` conv + coalesced `DeVOS` deform attn + `IC2` `c2d` warp + zero-cat splits | `g7b5_ps4x_ic2`: **`-6.61 ms` (`T=8`) / `-17.99 ms` (`T=16`)** vs `060f16e` | `-1.22 GiB` (`T=8`) / **`-2.45 GiB`** (`T=16`) | `24/24` pytest, `0` breaks, `0` `RMSNorm2D` |
| **Wave 6B (`S11`)** | `loss_corr/gdn2_core_wave6.py` (`d140bf8`/`8764b49`) | Zero-intermediate register-fused `GDN2` core (`D=128`; skips `use_m3=True`) | `S11` non-CG `512² 151.80 ms`; `1×G` core `-1.9 ms` (`T=8`) / **`-4.3 ms`** (`T=16`) | **`-7.78 / -15.56 GB/step`** HBM (`0 B` `[B,T,H,N,D]`) | `15/15` pytest, `0.0` det, `SMEM <= 48 KiB` |
| **Wave 6A (`NVFP4-W6`)** | `fp8_trunk/nvfp4_fused_relu2.py` (`ad73ed9`/`2e2a2fc`) | Single-load `128×128` delayed-amax `NVFP4` MLP + fused `ReLU²` + FP32 `dw` + `2.50×` grad headroom | `S11-CG+ult3-W6`: **`88.54 / 133.37 ms`** (`-3.03 ms` blended vs W5 NVFP4!) | `34.41 GiB` (`+0.00 GiB`) | `30/30` pytest, `0` spills |
| **Wave 7C (`S12` `Q3`)** | `loss_corr/hyena_q3_wave7.py` (`23ab640`/`8764b49`) | `HyenaND3D` Pre/Post-FFT zero-saved-intermediate fusion (`D=2048` & `D=1536` `G=6`) | `S12` non-CG `107.31 / 150.42 ms` (`-2.14 ms` vs S11); `2×H T=16`: `-2.49 ms` | **`-0.75 GiB` (`T=8`) / `-2.00 GiB` (`T=16`)** non-CG | `34/34` pytest, `17/17` `0` spills, `SMEM <= 19 KiB` |
| **Wave 7D-1 (`S13` `Q2`)** | `gen7b_kernels/mfbank_corr_q2_wave7.py` (`d383cff` + `#446` `PtrBank` fix) | 2D-TMA `MFBank` + Split-C `64×64` `AnchorCV2` + `AdjStatsFlow` + `ConcatRMSNorm` + `corr_in` compile (`PtrBank` `out_dim=160` `[P0-1/P0-2/P1-2]` safe!) | `S13` `512² 149.12 ms` (first `<150 ms` lossless); `S13-CG 96.19/152.65 ms` (`130.06 ms` blended); `g7b` `corr_in`: `-1.81 / -3.71 ms` | `-0.36 / -0.61 GiB` on `g7b` | `61/61` pytest, `0.0` det, `SMEM <= 99 KiB` |
| **Wave 7A (`S14` `L2+Q1`)** | `fp8_trunk/nvfp4_shared_qkv_crossblock.py` (`2e2a2fc`/`a41cb13`/`f071e0a`) | `L2` cross-block deferred-residual MXFP8 + `Q1` interior `blocks[1..L-2]` `NVFP4` QKV/O (`blocks[0,L-1]` & `AsymKV wk/wv` MXFP8) + `kind="Y"` + unified `reset_all/set_all_nvfp4_*` (`OptimizedModule` dedup!) | `S14-CG+ult3-W6+Q1`: **`85.78 / 128.39 ms`** (`111.35 ms` blended, `1.837×`); `Add+Norm1+QKV`: `-4.43 ms` (`T=8`) / **`-5.51 ms`** (`T=16`)! | `-2.41 GB/step` HBM non-CG (`9×134 MB` deleted!) | `62/62` pytest, `13/13` `0` spills, `SMEM <= 41 KiB` |
| **Wave 7B (`Y-128`)** | `gb300_frontier_archs/miras_yaad_ettt/` (`46e27e9`/`4ea2c38`/`c8d71c9`) | Persistent-SRAM Triton `Y-128` (`MIRAS-Yaad + ETTT`, `0` `YaadCUDAGraph`, DDP-native) + `compile_stem` `kind="Y"` guards | `~3.30 ms/blk` GPU, `12.5×` lower VRAM vs eager `Yaad` | DDP-native (`0` CUDAGraphs) | Verified in `yaad_arm8/9` (`2fec587`) |
| **Wave 8 (`PS4x-W8`)** | `loss_corr/ps4x_sobel_wave8.py` (`38ca7f3`/`2253ab4`) | `vec16` `sobel_edges_s4` + 1-launch zero-atomic `sobel_ps4x_up4x` (`P1-1` fake dtype + `P1-4` `Conv2d` hooks + `fix_1x1_ddp_grad_stride`) | `SobelS4PixelShuffle4x`: **`3.880 ms`** (`1.873×` `T=8`) / **`5.294 ms`** (`2.625×` `T=16`), `-0.92 / -3.16 ms` net-new vs `eda7b58`! | **`-496 MiB` (`T=8`) / `-992 MiB` (`T=16`)** net-new (`-771 MiB / -1.50 GiB` vs `060f16e`) | `91/91` pytest, `0` spills, `0 B` SMEM, `0` DDP stride warns |
| **Wave 8B (`PtrBank-W8`)** | `loss_corr/ptr_distractor_mfbank_wave8.py` (`c7a7f8b`/`d09714b`) | Pure-Triton `ObjectPointerDistractorMFBank` (NMS top-k + cross-attn + `L_dist` margin) aligned to `eda7b58` + `_ptr_grid_cache` guard | Compiled **`1.69–1.80 ms`** vs `6.86–7.31 ms` eager (**`4.06×`**), GPU **`0.347 ms`** (`T=8`) / **`0.444 ms`** (`T=16`)! | `-46 MiB` (`T=8`) / `-92 MiB` (`T=16`) vs `eda7b58` | `60/60` pytest, `74/74` `0` spills, `SMEM <= 42 KiB` |
| **Wave 7D-2 (`Q4`)** | `gen7b_kernels/vos_loss_q4_wave7.py` (`1c1e3da`) | Full-tensor pure-Triton fused eager `VOSLoss v2 + S4 (pass1+unc) + L_dist + occ` (`0` full-res FP32 copies, `0` loss CUDAGraphs, bit-exact `bf16/fp16` L2 hist, `MULTI_PASS_F` `N_frames > 1024` safe) | Standalone `512² B=4` Gen 8A: **`1.826 ms` (`T=8`, `1.54×` vs `CompilableVOSLoss`, `6.46×` vs eager)** / **`1.779 ms` (`T=16`, `2.33×` vs Compilable, `7.51×` vs eager!)** | **`0.027 GiB` (`12.4×` lower `T=8`) / `0.060 GiB` (`15.5×` lower `T=16`, `-0.872 GiB`!)** | `162/162` combined Q4+Q2 pytest (`28.56s`), `0` spills, `SMEM <= 99 KiB`, `0.0` det |

### 1.2 Full-Model End-to-End Records (`1× GB300` `bench_corrgdn2.py` vs `8× B300` `walnut` Gen 8B Measured/Projected)

| Stack Configuration (`1× GB300` Anchor = `corrgdn2_v2_2048_l8`) | `1× GB300` `384² / 512² / Blended` (`Speedup vs S0`) | `1× GB300` `512²` VRAM (`Δ vs S0`) | Notes / Equivalent `8× B300` `walnut` Gen 8B (`1716a62`, `512² T=8`, Non-CG DDP) |
| :--- | :---: | :---: | :--- |
| `S0` Baseline (`0e15fad`) | `174.46 / 224.53 / 204.50 ms` (`1.000×`) | `61.74 GiB` (`—`) | Gen 6 golden `walnut` baseline: `198.67 ms` (`~55.0 GiB`, `3,020` st / `600s`) |
| `S10-CG + OptW4` (Gen 7 #1 Lossless, `d2a236a`) | `97.55 / 155.67 / 132.42 ms` (`1.544×`) | `34.65 GiB` (`-27.09`) | Live Gen 8A `eda7b58` (`g8a_0` `PS4x + S11 + NVFP4-MLP + OptW4`): `~110.0 ms` (`34.60 GiB`) |
| `S13` / `S14` Non-CG Pure Lossless (`d383cff`/`2e2a2fc`) | `108.35 / 149.12 / 132.83 ms` (`1.540×`) | `47.13 GiB` (`-14.61`) | First sub-`150 ms` `512²` non-CG lossless (`17/17` orig `GroupNorm`) |
| **`S14 + Q4` Non-CG Pure Lossless (`1c1e3da`)** | **`109.52 / 147.62 / 132.38 ms`** (**`1.521×` #1 ALL-TIME `512²` NON-CG LOSSLESS!**) | **`47.06 GiB` (`-14.68`)** | **`-1.53 ms`** over `S14` non-CG purely from `Q4` (`0` CUDAGraphs, `17/17` GN!) |
| **`S14-CG + Q4` Blended Pure Lossless (`1c1e3da`)** | **`95.24 / 151.13 / 128.78 ms`** (**`1.588×` #1 ALL-TIME BLENDED LOSSLESS!**) | **`34.58 GiB` (`-27.16`)** | **`-1.38 ms`** over `S14-CG` (`p90 97.64 / 153.19 ms`, `17/17` GN, `0` `RMSNorm2D`) |
| `S14-CG + ult3-W6 + Q1` (`2e2a2fc`) | `85.78 / 128.39 / 111.35 ms` (`1.837×`) | `34.41 GiB` (`-27.34`) | Live `1716a62` `walnut` Gen 8B (`W8+S12+S13+S14 L2/Q1`): **`91.73 ms` solo / `105.8 ms` 8-GPU gated!** |
| **`S14-CG + ult3-W6 + Q1 + Q4` (`1c1e3da`)** | **`84.88 / 126.60 / 109.91 ms`** (**`1.861×` FIRST SUB-`110 ms` DENSE-QUERY!!**) | **`34.34 GiB` (`-27.40`)** | **`47.1 / 31.6 clips/s`, `-1.79 ms @ 512²` / `-1.44 ms` blended** over `S14-CG+ult3-W6+Q1` (`0` token drop, `17/17` GN!) |

---

## 2. Complete Track 2 Gen 8 Empirical Proofs (`1,883`-Track Dual-Val + Native `T=16` + `Composed S2L+RZ+HMM`)

### 2.1 Wave 8C `Q1` Dual-Val Proof & `600s` `walnut`-Horizon Breakthrough (`2be8f51` + `bbd1c35`)

Controlled `corrgdn2_v2_2048_l8` (`396.59M`, `48/48` MXFP8, `17/17` original `GroupNorm`, `0` `RMSNorm2D`, `1.0000×` ZeRO-1, `seed=42`, `B=4`, `0` steady/cooldown/eval recompiles, `0` spikes):

| Arm (`Commit`, Budget) | Config (`Q1` = Interior `blocks[1..6]` NVFP4 QKV/O) | Steps | Peak VRAM | Stage Median ms (`256 / 384 / 512 [/ T16]`) | `T=8` Pri Raw | `T=8` Pri Occ@50 | **`T=8` Pri HMM (`Δ`)** | **`T=8` Cust Mac / Mic** | **`T=16` Live Raw / Occ50 / HMM (`Δ`)** | `T=16` `reapp_J` / `abs_acc` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Gen 7 Ref `ult3` (`f8b5f07`, `180s`)* | S9 + NVFP4-W5 MLP `[0..6]` + `4× FP8 SDPA` | `1,434` | `36.26 GiB` | `71.3 / 103.2 / 153.0` | `39.48%` | `40.56%` | `40.60%` (`—`) | `64.48% / 65.20%` | *(`T=8`-only)* | *—* |
| **`q1_arm1_s14_ult3_q1_t8`** (`2be8f51`, `180s`) | **`S14 + Q1` (`skip_last_n=1`: MLP `[0..6]`, QKV/O `[1..6]`)** | **`1,645`** (`+211`) | **`35.94 GiB`** | **`69.0 / 90.1 / 131.0`** | **`41.30%`** (`+1.82`) | **`41.72%`** (`+1.16`) | **`42.24%` (`+1.64 pp` #1 `180s`!)** | **`64.61% / 65.87%`** | *(`T=8`-only)* | *—* |
| `q1_arm3_skip_last_n0_t8` (`bbd1c35`, `180s`) | `S14 + Q1` w/ **`skip_last_n=0`** (MLP `[0..7]`) — **REJECTED!** | `1,670` (`+25`) | `35.94 GiB` | `67.8 / 89.4 / 129.8` | `40.67%` (`-0.63`) | `41.20%` (`-0.52`) | `41.52%` (**`-0.72 pp`!**) | `64.93% / 65.54%` (`-0.33`) | *(`T=8`-only)* | *—* |
| *Gen 7 Ref `ult5` (`189a65f`, `180s`)* | S9 + NVFP4-W5 MLP `[0..6]` + `fwd_interleave50` | `1,315` | `53.08 GiB` | `73.5 / 103.6 / 152.9 / 277.6` | `39.51%` | `40.30%` | `40.32%` (`—`) | `61.79% / 63.82%` | `39.89% / 43.89% / 44.00%` | `26.02% / 65.36%` |
| **`q1_arm2_s14_ult5_q1_t16`** (`2be8f51`, `180s`) | **`S14 + Q1` (`skip_last_n=1`) + `fwd_interleave50`** | **`1,517`** (`+202`) | **`51.94 GiB`** | **`69.1 / 90.0 / 130.8 / 234.4`** (`-43.2 ms`!) | **`40.56%`** (`+1.05`) | **`40.94%`** (`+0.64`) | **`41.74%` (`+1.42 pp`!)** | **`64.96% / 65.22%`** (`+3.17` Mac!) | **`41.28% / 43.59% / 45.00%` (`+1.00 pp`!)** | **`27.35% / 60.10%`** |
| *Gen 7 Ref `flagship3_ult5_600s` (`ccbdcb2`, `600s`)* | S9 + NVFP4-W5 MLP `[0..6]` + `fwd_interleave50` | `4,403` | `53.08 GiB` | `71.9 / 103.2 / 152.5 / 276.1` | `44.24%` | `44.31%` | `45.02%` (`—`) | `69.82% / 70.72%` | `47.67% / 48.50% / 49.61%` | `32.03% / —` |
| **`q1_arm4_600s_s14_ult5_q1_t16`** (`bbd1c35`, **`600s`**) | **#1 ALL-TIME `600s` PROOF: `S14 + Q1` (`skip_last_n=1`) + `fwd_interleave50`!** | **`5,071`** (**`+668`!**) | **`52.05 GiB`** (`-1.03`) | **`68.3 / 89.6 / 130.4 / 232.7`** (**`-43.4 ms`!**) | `44.00%` | `44.18%` | **`45.08%`** (`+0.06`) | **`70.25% / 71.03%`** (**#1 FIRST `>70%/71%`!**) | **`48.38% / 49.96% / 50.80%`** (**`+1.19 pp`, FIRST `>50%`!**) | **`32.31% / 74.48%`** (`dbl 51.86% / cut 49.56%`) |

### 2.2 Track 2 DDP-Native Gen 8A / Gen 8B Showdowns on Live `eda7b58` (`0` CUDAGraphs, `180s` Iso-Time)

All 5 arms below run **100% DDP-native (`trunk_cudagraph_wrappers == 0`, `use_yaad_cudagraph == False`)** directly on `eda7b58` presets (`16/16` or `17/17` original `GroupNorm`, `0` `RMSNorm2D`, `1.0000×` ZeRO-1, `0` steady/cooldown/eval recompiles, `0` cache growth, `fwd_interleave50` `T=8+T=16`):

| Arm (`Commit`) | Model Preset (`Params`, `Tier-1`, `GN`) | Stack (`0` CUDAGraphs!) | Steps | Peak VRAM | Stage ms (`256 / 384 / 512 / T16`) | `T=8` Pri Raw / Occ50 / HMM | `T=8` Cust Mac / Mic | `Comp S2L+RZ+H` Pri / Cust (`M24`) | `T=16` Live Raw / Occ50 / HMM | `T=16` `reapp_J` / `cut_re` | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`g8a_arm1_l8_d2048_s14_t16`** (`01438af`) | `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`395.73M`, `48`, `16` GN) | `S14 L2` + `PS4x-W8` + `NVFP4[0..6]` + `OptW3/W4` | **`1,314`** | **`73.25 GiB`** | `116.8 / 129.6 / 143.6 / 202.6` | **`39.06 / 39.35 / 39.67%`** | **`62.51 / 63.80%`** | **`39.75% / 66.39%`** (`65.49%`) | `37.97 / 40.40 / 41.93%` | **`26.37%`** / `41.03%` | **WINNER vs `L=12` (`+1.72` `T=8` / `+1.85` `T=16` HMM!)** |
| `g8a_arm2_l12_d1536_s14_t16` (`01438af`) | `corrgdn2_l12_1536_asym_mfbank_ps4x_2048` (`395.34M`, `72`, `16` GN) | `S14 L2` + `PS4x-W8` + `NVFP4[0..10]` + `OptW3/W4` | `1,040` (`-274`) | `80.86 GiB` (`+7.61`) | `147.3 / 162.9 / 178.9 / 232.3` | `37.27 / 37.63 / 37.95%` | `59.99 / 61.37%` | `37.55% / 64.38%` | `35.92 / 38.64 / 40.08%` | `24.19%` / `—` | **Kernel-Ready, Iso-Time REJECT** (matches `walnut g8a_7`!) |
| **`g8b_ptrbank_ldist_s14_q1_t16`** (`5e643ae`) | `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` (`395.80M`, `48`, `16` GN) | **`PtrBank-W8 + L_dist(0.20) + S14 Q1 + PS4x-W8`** | `1,294` (`-20`) | `73.31 GiB` (`+0.06`) | `119.7 / 134.2 /` **`141.9 / 201.5`** (`-1.69/-1.17`!) | `38.94 / 39.33 / 39.53%` | `62.49 / 63.47%` | `39.69% / 66.01%` (**`65.89%` `+0.39`!**) | **`38.86 / 40.76 / 42.19%`** (**`+0.89 / +0.26`!**) | `24.34%` / **`42.72%` (`+1.69`!)** | **`T=16` & Crowded-Distractor WIN** (`personpath22 +1.91`, `dancetrack +1.30`, `mosev2 +0.74`) |
| **`yaad_arm8_y128_2h2y4a_s13_nvfp4_t16`** (`2fec587`) | `Y-128` `2H:2Y:4A` (`398.19M`, `48`, `17` GN) | Persistent-SRAM `Y-128` + `S13` + `NVFP4[0..6]` (`0` CG!) | `1,136` | `82.47 GiB` | `135.9 / 151.0 / 163.5 / 259.4` | **`38.70 / 39.96 / 40.33%`** | **`62.14 / 62.43%`** | *—* | **`37.53 / 42.20 / 43.09%`** | `25.55%` / `—` | **#1 DDP-Native `Y-128`** (`+1.12 / +1.65 pp` vs `yaad_arm9`; REJECT vs `GDN2` on `walnut g8a_6`!) |
| `yaad_arm9_y128_2h2g2y2a_s13_nvfp4_t16` (`2fec587`) | `Y-128` `2H:2G:2Y:2A` (`398.40M`, `48`, `17` GN) | Persistent-SRAM `Y-128` + `S13` + `NVFP4[0..6]` (`0` CG!) | `1,109` | `81.98 GiB` | `145.0 / 158.5 / 166.5 / 256.0` | `37.63 / 38.84 / 39.21%` | `61.30 / 61.90%` | *—* | `33.84 / 39.69 / 41.44%` | `25.32%` / `—` | Dominated by `yaad_arm8` (`4× FA3D` beats `2× FA3D`!) |

### 2.3 `walnut` `8× B300` Audited Gen 8A `120s` Screen Synthesis (`e5c9f6a` — `10/10` PASS, `9,761` Steps, `0` NaNs)

Cross-verified from `b300_400m_scratch/docs/gen8a_screen_audit.md` (`100%` 4-decimal parity):

| Gen 8A Isolated Lever (`120.0 s`, `8× B300`) | Anchor -> Treatment | Pri BestEMA (`Δ`) | `Comp S2L+RZ+H` Pri (`Δ`) | Key Custom / Diagnostic Signal | Gen 8B `600s` Action |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`temporal_stride_prob=0.0`** | `g8a_0` -> `g8a_1` | **`47.64 → 48.40%` (`+0.76 pp` #1!)** | **`49.51 → 49.98%` (`+0.47 pp`)** | `#1` Raw `48.25%`, `#1` Occ@50 `48.69%`, `#1` DAVIS `59.73%`, `+1.80` SA-V, `+0.0 ms`! | **LOCK into ALL `g8b_1..8`** |
| **Zero-Rebuild Sibling `L_dist=0.20`** | `g8a_0` -> `g8a_2` | **`47.64 → 48.02%` (`+0.38 pp`)** | **`49.51 → 50.16%` (`+0.65 pp` FIRST `>50%`!)** | `+1.88` SA-V (`45.05%`), `-0.0045` `vLoss`, `+0.2 ms`, `0` spikes | **LOCK into ALL `g8b_1..8`** |
| **`S10/S11 2-Tap` Decoder (`2H:2G:4A`)** | `g8a_0` -> `g8a_8` | **`47.64 → 48.06%` (`+0.42 pp` #2!)** | **`49.51 → 49.72%` (`+0.21 pp`)** | `+1.88` SA-V (`45.05%`), `#1` `mosev2` `45.28%`, `#1` `fred` `66.11%` despite `-87` st | **PROMOTE (`g8b_4` & `g8b_6`)** |
| **`PS4x + IC2-DeVOS + L_unc(0.15)`** | `g8a_0` -> `g8a_4` | `47.64 → 47.74%` (`+0.09 pp`) | **`49.51 → 49.95%` (`+0.44 pp`)** | **`#1` `vLoss` (`1.4545`)**, **`#1` Comp Cust (`74.83%`, `+0.71`)**, **`#1` Micro (`72.51%`)** despite `-91` st | **PROMOTE (`g8b_5` & `g8b_6`)** |
| **`2H:0G:6A` (`6× AsymKV-FA3D`)** | `g8a_0` -> `g8a_5` | `47.64 → 47.82%` (`+0.18 pp`) | `49.51 → 49.69%` (`+0.19 pp`) | Ties `g8a_0` speed (`1,044` st, `113.7 ms`), `#1 reapJ` (`27.29%`), `#1` Occ F1 (`88.33%`) | **1-Seat Showdown (`g8b_8`)** |
| **`train_manifest_v8_clean`** (`0` `pvsg`, `+ mots20 + vkitti2`) | `g8a_4` -> `g8a_9` *(confounded)* | `47.74 → 47.39%` (`-0.35 pp`) | `49.95 → 49.33%` (`-0.61 pp`) | **`#1` `M23` (`73.62%`), `#1` LVOS (`41.70%`), tied `#1` Micro (`72.51%`)** | **Clean 1-Var A/B (`g8b_7 vs g8b_1`)** |
| **`PtrBank` (`64`-slot) on `T=8` `120s`** | `g8a_2` -> `g8a_3` | `48.02 → 47.88%` (`-0.14 pp`) | `50.16 → 49.79%` (`-0.37 pp`; **`+1.32` Cust!**) | Helps Cust (`74.26%`) & `T=16` (`5e643ae`), trails `L_dist`-only on `120s` Primary | **Opt-In (`PtrBank-W8` ready!)** |
| **`L=12 D=1536` (`g8a_7`) & `Y-128` (`g8a_6`)** | `g8a_0` -> `g8a_7 / g8a_6` | `-0.60 pp` / `-1.95 pp` | `-0.40 pp` / `-1.57 pp` | `-206 / -175` st, `1` spike on `L=12` | **HARD REJECT for `600s`** |

### 2.4 Gen 8B `R14` `scale_jitter=0.25` + `#764` Horizon-6500 WD + `HFlip-TTA` Proof (`8c0f96d`, `g8b_arm1..3`, `0` CUDAGraphs, `180s`)

Pure 1-variable causal ablation ladder on `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`16/16` original `GroupNorm`, `0` CUDAGraphs, `S14 Q1`, `fwd_interleave50`, `tsp=0.0`, `seed=42`, `0` eval recompiles, `0` cache delta):

| Arm (`gb300_frontier_archs/gen8a_frontier/results/`) | Isolated Delta | Steps (`512 T8 / T16 ms`) | `T=8` Pri Raw / Occ50 / HMM | `T=8` Cust Mac / Mic | `T=16` Raw / HMM / **TTA-HMM** | `Comp Pri` -> **TTA-Full (`Δ`)** | `Comp Cust` -> **TTA-Full (`Δ`)** | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`g8b_arm1_s14_q1_ctrl`** | `S14 Q1` + `SJ=0.0` + Gen 8A WDs | `1,306` (`139.5 / 202.9`) | `38.50 / 39.06 / 39.15%` | `63.58 / 63.37%` | `36.72 / 42.06 / 43.19%` | `39.33%` -> `40.37%` (`+1.04`) | `66.92%` -> `66.95%` (`+0.03`) | Clean `0`-CG control |
| **`g8b_arm2_r14_scale_jitter`** | **`+ R14 scale_jitter=0.25` (`0.70..1.65` + mean-pad)** | **`1,353`** (`139.6 /` **`198.9`**) | **`38.98 / 39.60 / 39.52%`** (`+0.48/+0.54/+0.37`) | `62.63 /` **`63.77%`** (`+0.40` Mic) | **`37.84`** (`+1.12`) `/ 41.61 / 42.74%` | **`40.14%`** (`+0.81`!) -> **`41.04%`** (`+0.90`) | `66.57%` -> `67.02%` (`+0.46`) | **PROMOTE (`+0.81 pp` Comp Pri, `0` train overhead!)** |
| **`g8b_arm3_r14_horizon6500_wd`** | **`+ #764 Horizon-6500 WDs + R10 aux_lr/embed_wd`** | `1,329` (`139.4 / 201.2`) | **`39.07 / 39.38 / 39.67%`** (**`+0.57/+0.52`** vs ctrl!) | **`63.94%`** (`+0.36` vs ctrl, `+1.31` vs arm2!) `/ 63.24%` | **`39.52 / 43.08 / 43.95%`** (**`+2.80 / +1.02 pp`!**) | `40.08%` -> `40.83%` (`+0.75`) | **`66.94%`** -> **`67.40%`** (`+0.45`!) | **PROMOTE (Dominates `T=16` `+2.80` Raw / `+1.02` HMM & Cust TTA `67.40%`!)** |

> **Key Takeaway:** **BOTH** `R14 scale_jitter=0.25` (`+0.81 pp` Composed Pri, `+0.54 pp` Occ@50, `0` overhead) AND `#764` Horizon-6500 WD (`+2.80 pp` `T=16` Raw, `+1.02 pp` `T=16` HMM, `+1.31 pp` Cust Macro over `arm2`) AND `HFlip-TTA full` (`+0.75..+1.04 pp` Pri / `+0.45..+0.46 pp` Cust at `0` training cost) are independently validated on live `1716a62`!

---

## 3. The 10 Hard Gen 8 Empirical & Systems Laws (DO NOT VIOLATE!)

1. **Law #1 — Original `GroupNorm` Permanently Locked (`0` `RMSNorm2D`):** Keep `16/16` (`PS4x`) or `17/17` (`2-Tap`/`s=2`) original `nn.GroupNorm` accelerated losslessly via `fused_gn_gelu` + `stem_decoder_wave5` + `ps4x_sobel_wave8`.
2. **Law #2 — `nvfp4_skip_last_n=1` & §5.1 Interior `Q1` Boundary Lock (`bbd1c35` + `gen8b_s14_q1_dropin_plan.md`):**
   - `NVFP4` MLPs run strictly on **`blocks[0 .. L-2]`** (`block[L-1]` stays strictly MXFP8 — verified **`+0.72 pp` Pri HMM** over `skip_last_n=0` in `q1_arm1` vs `q1_arm3`!).
   - `Q1` `NVFP4` Shared-QKV/O runs strictly on interior **`blocks[1 .. L-2]`** (`blocks[0]` & `blocks[L-1]` stay strictly MXFP8; all `AsymKV wk/wv` stay strictly MXFP8; `min_m=10000` keeps `256²` in MXFP8; `2.50×` grad headroom protects `50/50` `T=8 <-> T=16` interleave!).
3. **Law #3 — Unified `NVFP4` Lifecycle Hygiene (`f071e0a`):**
   - On `8× B300`, call `seed_nvfp4_sr_rank(rank, seed)` once at init across ONE shared `_SR_STEP_COUNTER` for BOTH MLP & QKV/O.
   - On EVERY ProgRes stage transition (`256² -> 384² -> 512²`), call **`reset_all_nvfp4_amax_rings(raw_model)`** (`OptimizedModule`-deduped) so stale delayed-amax history never leaks across resolutions.
   - At Step-90% BF16 cooldown, call **`set_all_nvfp4_enabled(raw_model, False)`** + `set_fp8_enabled(raw_model, False)` + `set_cudnn_fp8_attn_enabled(raw_model, False)` (`0` Dynamo recompiles; NEVER flush OKLS curvature at `progress >= 0.94`!).
   - Enforce `delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)` so `eval_eager_guard()` / `torch.no_grad()` NEVER mutates `amax_ring`.
4. **Law #4 — ZERO `TrunkCUDAGraph` / `YaadCUDAGraph` on `8× B300` DDP (`gen8b_ddp_*_nocg`):**
   - `1× GB300` Grace ARM64 benefits from `TrunkCUDAGraph` (`s14_lossless`, `s14_q1_ult3`, `s14_q1_ult5_t16`), which forces `defer_output_residual=False` inside `S14 L2`.
   - `8× B300` `walnut` (`DDP(static_graph=True)` + `--overlap-trunk-opt`) runs **strictly ZERO trunk/loss CUDAGraphs** (`gen8b_ddp_l2_nocg`, `gen8b_ddp_q1_nocg`), unlocking **100% of `S14 L2` cross-block deferred residuals (`2.41 GB/step` HBM deleted on `L=8`!)** + `Q4` pure-Triton eager loss (`0` loss CUDAGraphs!).
5. **Law #5 — `PS4x-W8` Must Run AFTER `channels_last_1x1` (`fix_1x1_ddp_grad_stride=True`):**
   - `SobelS4PixelShuffle4x.weight_net[0].conv.weight` uses slice-backward views (`SliceBackward0` outputs contiguous grads); calling `patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)` AFTER `patch_channels_last_1x1` guarantees **`0` DDP `reducer.cpp:337` 4D warnings**!
6. **Law #6 — Clean `PtrBank-W8` + `Q2` Dual Composition (`1c1e3da`):**
   - `patch_ptr_distractor_mfbank_wave8(raw_model, attach_if_disabled=False)` patches `_compute_ptr_dist_features` in-place (`<0.35 ms` GPU, `4.06×`, `0` added params) while `patch_mfbank_corr_q2_wave7(raw_model, patch_mf_bank=True, compile_corr_in=...)` patches `MFBank.forward` (which calls `self._compute_ptr_dist_features(...)` when `use_ptr_dist_bank=True`!) PLUS `AnchorCV2`, `AdjCorr`, `MidTrunkDualCorrBlockV3`, and `corr_in` — so BOTH Pure-Triton 3.9 `MFBank` Flash attention (`134` ch) AND `PtrBank-W8` (`+26` ch = `160` ch) execute together natively!
7. **Law #7 — Lock `temporal_stride_prob=0.0` + `distractor_loss_weight=0.20` + `Composed S2L+RZ+HMM`:** `+0.76 pp` (`g8a_1`) + `+0.65 pp` (`g8a_2`, `50.16%`) + `10/10` unanimous eval lift at `+0.2 ms` total cost!
8. **Law #8 — `#764` `6500st` Horizon-Law WD & `W3-4` Optimizer Hygiene:** Scale `wd = 31.17 / T`, `mlp_wd = 112.9 / T`, `aux_conv_wd = 79.0 / T` (`exact_cov_every=1`, `staggered_refresh=True`, `refresh_freq=24`, `bucket_cap_mb=32`, `OptW3` + `OptW4` TMA SYRK, traversing `pre_aux_conv_opt` / `post_aux_conv_opt`!).
9. **Law #9 — Never Pool `AsymKV` Below `12×12` (`min_hw=24`) & Never Exceed `15–20%` Ping-Pong `clean_long` in `T=16`:** Keeps `256²` dense (`0` `SA-V` drop) and uses `50/50` forward `T=8` / `Synthetic-T16` (`fwd_interleave50`, `h_sw=1`) -> **`50.80%` `T=16` HMM (`q1_arm4_600s`)**.
10. **Law #10 — Zero-Overhead `Q4` Loss Hygiene (`#453`):** `VOSLossQ4` handles arbitrary `N_frames > 1024` via `MULTI_PASS_F` (`0.000 ms` overhead on `N_frames <= 1024`), clones per-call override weight buffers for multi-microbatch gradient accumulation, respects live post-import Triton launch hooks, and isolates CUDAGraph private pools (`_can_use_cache()`).

---

## 4. `walnut_dropin` 1-Line Gen 8B Presets & Production Wiring Recipes

### 4.1 1-Line `gb300_speedup_lab/walnut_dropin` Gen 8B Preset Matrix

All 5 Gen 8B presets are **literal 1-line post-optimizer drop-ins** (zero `nn.Parameter` ID mutations, `0` `RMSNorm2D`, full `1716a62` compatibility across standard `corrgdn2_v2_2048_l8`, `PS4x`, `PtrBank`, `IC2-DeVOS`, `L=12 D=1536`, and `kind="Y"`!):

| Preset Name | Target Hardware | Trunk/Loss CG | Core Stack Wired Automatically | Best Use Case |
| :--- | :--- | :---: | :--- | :--- |
| **`s14_lossless`** | `1× GB300` (or eval) | TrunkCG (`1` st) / `Q4` (`0` loss CG) | `S10 + S11 + S12 (Q3) + S13 (Q2/PtrBank-W8) + S14 L2 + Q4 + PS4x-W8 + OptW3 + OptW4 + ShardedEMA(k=4)` | **#1 ALL-TIME Blended Pure Lossless (`128.78 ms`, `34.58 GiB`, `17/17` GN)** |
| **`s14_q1_ult3`** | `1× GB300` | TrunkCG (`1` st) / `Q4` (`0` loss CG) | `s14_lossless` + `FusedAsymKV(min_hw=24)` + `NVFP4-W6 MLP[0..L-2]` (`skip_last_n=1`, `min_m=10k`) + **`Q1 QKV/O[1..L-2]`** + `4× cuDNN FP8 SDPA` | **#1 ALL-TIME Sub-`110 ms` (`109.91 ms`) & `42.24%` `180s` `T=8` Dense-Query Grand Slam** |
| **`s14_q1_ult5_t16`** | `1× GB300` | TrunkCG (`2` st) / `Q4` (`0` loss CG) | Exact `s14_q1_ult3` with `TrunkCUDAGraph(max_cached_stages=2)` + `cuDNN FP8 SDPA` on **BOTH `(8200, 2824)` & `(16392, 4872)`** | **#1 ALL-TIME `600s` Unified `T=8+T=16` (`50.80%` `T=16` HMM, `70.25%` Cust Mac, `71.03%` Mic!)** |
| **`gen8b_ddp_l2_nocg`** | **`8× B300` DDP (`walnut`)** | **`0` TrunkCG / `0` LossCG** | `S10 + S11 + S12 (Q3) + S13 (Q2/PtrBank-W8) + S14 L2 (full cross-block!) + Q4 + PS4x-W8 (post-`CL1x1`!) + OptW3 + OptW4 + Pipelined BF16 AG` | **#1 DDP-Native Pure Lossless (`147.62 ms` `1× GB300`, `0` CUDAGraphs, `16/16` or `17/17` GN!)** |
| **`gen8b_ddp_q1_nocg`** | **`8× B300` DDP (`walnut`)** | **`0` TrunkCG / `0` LossCG** | `gen8b_ddp_l2_nocg` + `FusedAsymKV(min_hw=24)` + `NVFP4-W6 MLP[0..L-2]` (`skip_last_n=1`) + **`Q1 QKV/O[1..L-2]`** + `cuDNN FP8 SDPA` | **#1 DDP-Native Gen 8B Flagship (`~101.8–103.8 ms` `8× B300`, `~6,050` st / `600s`, `0` CUDAGraphs!)** |

### 4.2 Exact 1-Line `walnut_dropin` Usage & Lifecycle Protocol

```python
from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack

# 1. Literal 1-line post-optimizer drop-in (preserves 100% nn.Parameter IDs & original GroupNorm!):
stack = apply_walnut_speedup_stack(
    raw_model,
    criterion=criterion,
    optimizer=optimizer,
    zclip=zclip,
    ema=ema,
    partition=partition,
    sharding=sharding,
    preset="gen8b_ddp_q1_nocg",   # OR "gen8b_ddp_l2_nocg" / "s14_q1_ult5_t16" / "s14_q1_ult3" / "s14_lossless"
    enable_pipelined_allgather=True,
)

# 2. On EVERY ProgRes stage transition (256^2 -> 384^2 -> 512^2): reset BOTH MLP & QKV/O delayed-amax rings!
stack.reset_nvfp4_amax_rings()

# 3. At Step-90% BF16 cooldown (NEVER flush OKLS at progress >= 0.94!):
#    Atomically disables MXFP8 + Wave-6A NVFP4 MLP + Wave-7A Q1 QKV/O + cuDNN FP8 SDPA with 0 Dynamo recompiles!
stack.set_cooldown_bf16(enabled=False, flush_okls=(remaining_steps >= 150 and progress < 0.94))

# 4. Mid-run / final variable-aspect validation (0 cache growth, 0 recompiles, 0 amax_ring mutation, 0.0 EMA restore):
with stack.ema_context(sigma=0.060), stack.eval_guard(), torch.inference_mode():
    ...
```

### 4.3 `walnut` `8× B300` Native Port (`1716a62`, Synced!) & `g8b_1..8` Mega-Showdown Reference

`walnut`'s zero-monkeypatch native `second_opt` Gen 8B port is **ALREADY SYNCED AND 5/5 8-GPU-GATED IN `1716a62`** (`91.73 ms` solo / `105.8 ms` 8-GPU `W8 + S12 + S13 + S14 L2/Q1`, `0.003 ms` SymInt aug, `0` DDP `reducer.cpp:337` warnings, `TTA-HFlip full`, `scale_jitter=0.25`, Preset `#90` `corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8`, and materialized [`b300_400m_scratch/results_vos/specs/gen8b_full.json`](../b300_400m_scratch/results_vos/specs/gen8b_full.json)):
- **Native Modules Synced in `1716a62`:** `hyena_nd.py` (`S12` Hyena Q3 + `wo_fn`), `corr_kernels.py` (`PS4x-W8` + `S13` Q2), `nvfp4_qkv.py` (new native `S14 L2 + Q1` + unified `nvfp4_mlp.py` `set_nvfp4_enabled`/`reset_nvfp4_amax_rings`), `models.py` (native deferred residual `_enable_crossblock_l2=True` + `PtrBank` `[P0-1/P0-2]`), `data.py` (`0.003 ms` SymInt aug + R14 `scale_jitter=0.25`), `train_vos.py` (`--nvfp4-qkv`, `--nvfp4-skip-last-n 1`, `--eval-tta-hflip`). Next optional native addition: `Q4` (`vos_loss_q4_wave7.py`, `1c1e3da`, `-1.44 to -1.79 ms` & `12.4–18.8×` lower loss VRAM!).
- **8-Run `600.0 s` Mega-Showdown (`g8b_1..8`, `seed=42`, `B=32`, `#764` Horizon-Law WD, target `61.8–63.8%+` Comp+TTA Pri / `82.0–84.0%+` Comp+TTA Cust):**
  - **`g8b_1`** Anchor (`2H:2G:4A + PS4x + S14 L2+Q1 + SJ=0.25 + L_dist=0.20 + tsp=0.0 + v6b`, `~102.5 ms`, `~6,050` st, `~32.5 GiB`)
  - **`g8b_2`** 1-Var `Q1` A/B (`nvfp4_qkv=false`), **`g8b_3`** 1-Var `scale_jitter` A/B (`scale_jitter_prob=0.0`), **`g8b_7`** 1-Var Dataset A/B (`train_manifest_v8_clean`), **`g8b_8`** 1-Var Trunk A/B (`2H:0G:6A`, `~101.8 ms`, `~6,150` st)
  - **`2 × 2` Decoder Factorial:** `g8b_1` (`PS4x`), `g8b_4` (`S10 2-Tap`, `~117.5 ms`), `g8b_5` (`PS4x + IC2-DeVOS`, `~115.5 ms`), **`g8b_6` (`S10 2-Tap + IC2-DeVOS`, `~127.5 ms`)**!
