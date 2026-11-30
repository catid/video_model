# Gen 11 Sub-`90 ms` Lossless Speedup Plan & `S17`–`S19` Silicon Audit

**Author:** `sys-perf-architect` (strict CPU-only read-only audit during Gen 10B Mega-Showdown code freeze; zero GPU use, zero edits outside this document)  
**Target Platform:** `8× NVIDIA B300` (`sm_103`, `268.6 GiB` HBM3e, `148` SMs/GPU, PyTorch `2.15+cu132`, Triton `3.9.0`, `NCCL_NVLS_ENABLE=0`)  
**Scope:** Full-stack audit of `gb300_speedup_lab` Waves 11–13 (`S17`/`S18`/`S19`, commits `5f39943`/`38a6620`/`fad8eae`/`1989bfa`/`3f33873`/`f862c7b`/`bf9aced`) cross-referenced against our live Gen 10B SlimB (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8`) kernel profile and source code, mapping **every remaining pure-lossless (`0.00 pp`) speedup** across `512² K=1`, `512² K=3`, and `640² K=1` to break **`< 90 ms/step` on `8× B300`**.

---

## 1. Executive Summary & Live Gen 10B Gate Anchors

### 1.1 Live `8× B300` Gen 10B Gate Baseline (`#1058`, `results_vos/gen10b_gate/`)

| Gate Arm | Preset / Mode | `512²` TRUE Median (`ms`) | `512²` Mean (`ms`) | `512²` BF16 Cooldown (`ms`) | Peak VRAM (`GB`) | `opt_p50` (`ms`) | `data_p50` (`ms`) | `t_ema` (`ms`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`G1`** | `slimb_v9` flagship (`K=1`, `T=8`) | **`99.48`** *(fork: `99.65`)* | `100.43` | `123.53` | `35.39` | `0.318` | `0.003` | `0.00` | `T_proj=6,117` in `600s`; step 360: `fwd=35.04`, `bwd+ar=61.67`, refresh `opt=4.26 ms` |
| `G2` | `slimb_ic2` (`K=1`) | `107.18` | — | `129.33` | `37.04` | `0.317` | `0.003` | `0.00` | `+7.70 ms` over `G1` (IC2 `2`-pass decoder) |
| `G3` | `slimb_s8win2` (`K=1`) | `103.65` | — | `127.26` | `36.04` | `0.317` | `0.003` | `0.00` | `+4.17 ms` over `G1` |
| `G4` | `slimb_t16_cd5` (`T=8 / S4 T=16`) | `106.71` / `133.33` (`S4`) | — | `203.82` (`T=16`) | `62.03` | `0.317` | `0.003` | `0.00` | `C3`: `186.2 / 108.8 ms` |
| `G5` | `slimb_closedloop` (`K=1`) | `108.48` | — | `127.53` | `36.15` | `0.320` | `0.003` | `0.00` | Closed-loop FG-KV |
| `G6` | `slimb_discmf_ptr_mq` (`K=1`) | `114.23` | — | `126.96` | `35.78` | `0.317` | `0.003` | `0.00` | DiscMF + PtrBank + MQ |
| **`G7`** | `slimb_mo_idbank_k3` (**`K=3`**) | **`134.83`** (**`+35.35 ms`**) | — | `161.53` | `45.61` | `0.317` | `0.003` | `0.00` | Step 240: `fwd=46.20 (+11.16)`, `bwd+ar=86.02 (+24.35)`, refresh `opt=4.43 ms` |

### 1.2 Live Single-GPU SlimB `512² K=1` Module Breakdown (Adjusted for Post-Profile Commits)

From `docs/slimb_kernel_profile.md` (`prof_slimb2.json` + `prof_slimb3_attrib.json`, `512² T=8 B=4`), adjusted strictly for landed commits `#989` (Hyena Q3 pipelining `-1.06 ms`) and `#1019` (CroissAttn NVFP4 ceil+col-SR `+0.23 ms`):

| Module / Subsystem | Profile `fwd` (`ms`) | Profile `bwd` (`ms`) | Live Adjusted Total (`ms`) | Share of `99.5 ms` | Primary Lossless Lever(s) Left |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Trunk MLP (`×8`: 7× NVFP4 + `blk7` MXFP8)** | `6.56` | `10.67` | **`~17.46`** | `17.5%` | Delete `0.59 ms` H-block `ViewBackward0` copy; direct `FP32→NVFP4` weight quant (`nvfp4_mlp.py:1689`) |
| **A Mixers (`×4` FA3D: `5.96 ms` SDPA + `9.16 ms` non-SDPA)** | `4.99` | `10.13` | **`15.12`** | `15.2%` | `S15+wo_bwd→dO_fp8` epilogue (`-0.45..-0.65 ms`); fuse `qkv_prep_bwd→MXFP8` (`-0.30..-0.45 ms`) |
| **H Mixers (`×2` HyenaND, post-`#989` `-1.06 ms`)** | `5.07` | `9.58` | **`~13.59`** | `13.7%` | `S18-P1` H4 hshift + Split-W `dw` + BF16-ring `dw1d` (net of `#989`); save `qs/ks/vs` (`+0.75 GiB`, `-33%` `dw2d`); `Gr/Gi` fusion; **`S17-P2` `-10.6 ms` @ `640²`** |
| **Decoder (`SimpleFPNSkipDecoderV2`, `d2=48`)** | `3.84` | `8.17` | **`12.01`** | `12.1%` | `S17-P1+S19-P4` `STORE_DZ` GN+GELU (**extended to `C=48`!**); `fused_dw3x3_gn` audit; `S19-P2a/P2b` (`C=48` `c1_k1`, `16→48` `edges_s2`); `s4_prompt_skip` `bmm`; **`3×` multiplied at `K=3`!** |
| **Stem (`HighResBoundaryStem`, `c2=64, c4=128`)** | `2.17` | `4.96` | **`7.13`** | `7.2%` | `S17-P1+S19-P4` `STORE_DZ` GN+GELU; `S19-P3b` Split-N `pw_mlp_resid` (`0.87 ms` `s2_blk` bwd!); `fused_dw3x3_gn` audit; `stem.s2_in` `3→64 s=2` `sm_80` kill |
| **G Mixers (`×2` GDN2, `gdn2_gluon_sm103.py`)** | `1.76` | `4.17` | **`5.93`** | `6.0%` | Already near Gluon roofline (`wy_sweep` `1.69 ms` was an optimizer regex mislabel in `prof_slimb2.json` — see §3.7!) |
| **Corr (`mid_corr` `3.58` + `BwdWarp` `0.92` + `anchor_cv` `1.04` + `adj_corr` `0.59`)** | `2.20` | `3.93` | **`6.13`** | `6.2%` | `S18-P2` 2D-TMA `AnchorBwdWarp` (`2.20×`); `S18-P3` zero-spill `AnchorCV2` bwd (`1.55–1.98×`); **`3×` multiplied + Shared-`Q@K^T` `K`-mask fusion at `K=3`!** |
| **`patch_embed` (`PromptPatchEmbed`, `k=16, s=16`)** | `2.80` | `1.15` | **`3.95`** | `4.0%` | **`S19-P1` Patchify-GEMM + Fused Frame-Emb Add (`-2.30..-2.85 ms`, kills `2.51 ms` Ampere `sm_80` fallback!)** |
| **Unattributed Glue / Layout Copies (`SliceBackward0`, `CompiledFn`, `MmBwd`, `aten::to`)** | `1.36` | `4.16` | **`~5.52`** | `5.5%` | Delete `0.74 ms` remaining `128 MiB` `direct_copy` (`SliceBackward0` `0.30` + `mid_corr`/`blk4_H` `0.44`); kill `0.89 ms` `aten::to` via direct `FP32→NVFP4` weight quant |
| **`loss` (`CompilableVOSLoss`)** | `1.75` | `0.17` | **`1.92`** | `1.9%` | `VOSLossQ4` A/B (`1.15 ms` fwd measured in `RESULTS.md`, **`3×` at `K=3`!**) |
| **8-GPU DDP Allreduce Tail + Amortized Opt (`0.32 ms`) + Host** | — | — | **`~8.8`** | `8.8%` | C-level `_fast_triton_launch` (`CompiledKernel.run`), trim `169` `Memset` calls (`0.80 ms`), tune DDP bucket split |
| **LIVE `8× B300` TOTAL (`G1` Flagship)** | — | — | **`99.48 ms`** | **`100%`** | **Pure-lossless stacked target: `86.7 – 90.8 ms` (`K=1`), `111.3 – 118.6 ms` (`K=3`), `~118 – 126 ms` (`640²`)** |

### 1.3 Bottom-Line Verdict

1. **Breaking `< 90 ms/step` (`~86.7–90.8 ms`, `+8% to +13%` more 600s steps) on `8× B300` SlimB `512² K=1` is achievable 100% PURE LOSSLESS (`0.00 pp` quality risk, `0` architecture changes, `100%` original `nn.GroupNorm`)** — without needing quality-gated `blk7` NVFP4 (`-1.19 ms`) or `CLA-AsymKV`.
2. **Three major repo-specific findings prevent double-counting and silent fallbacks:**
   - **SlimB `d2=48` trap:** SlimB's `s=2` decoder uses **`C=48, G=16`** (`fuse_s2.0.norm`, `weight_net.norm`, `mask_head_s2: 48→1`, `weight_net.conv_b: 16→48`). Verbatim `S19-P2a`, `S19-P2b`, and `S19-P4` hardcode pow2 `C in (32, 64, 128, 256)` and `16→64` — porting them unmodified would **silently fall back to PyTorch** on SlimB's hottest `256²` decoder layers! Every ported kernel MUST mask/pad `C=48` (`C_PAD=64`).
   - **Live `nvfp4_mlp.py:1689` FP32→BF16 weight cast bug (`aten::to = 0.89 ms`):** Our `_nvfp4_single_load_delayed_v1` currently casts all `14` FP32 MLP master weights (`w1`, `w2` across `blocks[0..6]`, `631 MB` read + `315 MB` write/step!) to BF16 in HBM before `_nvfp4_single_load_128x128_kernel`, causing BOTH `~0.45–0.70 ms` wasted HBM traffic AND `FP32→BF16→NVFP4` double quantization (the exact `c894017`/`79a303c` Gluon v2 bug!).
   - **`prof_slimb2.json` regex artifact & already-landed items:** `_wave2_wy_sweep_tf32_kernel` (`1.69 ms`, `1.2×`) is in `src/second_opt/optimizers/it_cancels.py:1835` (optimizer, already amortized to `0.318 ms` on 8 GPUs), NOT `gdn2.py`! And we **already have** minimax `exp2` GELU (`fused_gn_gelu.py:243`), `#989` Hyena Q3 pipelining (`-1.06 ms`), `Gluon Option-2` `save_hpre_fp8=True` (`models.py:3721`), `hoist_s2_skip`, and `hoist_sobel` (`models.py:10889-10906`). None of these are double-counted below.
3. **`K=3` (`134.83 ms`, `+35.35 ms` over `K=1`) is a `3×` force multiplier:** Every `S19` decoder speedup and `S18` corr speedup scales `2.5–3.0×` on `K=3`. Adding two `K=3`-specific pure-lossless hoists (`fuse_s4.conv_skip` + `sim_proj` `1×`, and Shared-`Q@K^T` `K`-mask `AnchorCV2`/`AnchorBwdWarp`) drops `K=3` by **`-16.2 to -23.5 ms` (`134.83 → 111.3–118.6 ms`)**!

---

## 2. Forensic Audit of `gb300_speedup_lab` `S17` / `S18` / `S19` (Net-New vs Already Landed vs Reject)

All files audited read-only in `.cache/video_model_repo/gb300_speedup_lab/loss_corr/{s17_stem_gdn2_640_fast,s18_corr_loss_640_fast,s19_2tap_vosloss_fast}.py` (`HEAD bb0530a`, incl. `bf9aced` & `f862c7b` fixes).

| Pillar | Lab Source (`file:line`) | Sibling Measured Win (Lab 400M) | Local Status in `src/second_opt/vos/` | SlimB (`d2=48`) Verdict & Required Adaptation |
| :--- | :--- | :--- | :--- | :--- |
| **`S19-P1`** `PromptPatchEmbed` Patchify-GEMM + Fused Frame-Emb Add | `s19_2tap_vosloss_fast.py:427-935, 3303-3390` | **`6.18×` standalone** (`rgb_proj` + `prompt_proj` + `torch.cat` deleted); main driver of `S19` `-6.59 ms @ 640²` / `-4.1..-4.4 ms GPU @ 512²` | **100% NET-NEW.** `models.py:7663,7681` still runs `Conv2d(3,2048,k=16,s=16)` → Ampere `sm_80` `cutlass__5x_cudnn` (`2.513 ms`, 2 calls!) | **ADOPT P0.** Port natively inside `PromptPatchEmbed.forward` (`models.py:7651`) using `second_opt::patchify_16_{fwd,bwd}` + `F.linear` + `second_opt::patch_embed_add_emb_{fwd,bwd}`. Support `id_emb_s16` (`K>1`) before `add_emb`. |
| **`S19-P2a`** Zero-`c1_k1` `Conv2d(C, 1, k=1)` | `s19_2tap_vosloss_fast.py:943-1328` | Eliminates slow `conv2d_c1_k1_nhwc_specialized` + `wgrad2d_c1_k1_nhwc` on `mask_head_s2/s4`, `aux_heads` | **100% NET-NEW.** `models.py:9036` (`mask_head_s2: 48→1`), `aux_heads.0: 256→1` use `nn.Conv2d` (`0.099 ms` bwd + `~0.08 ms` fwd @ `K=1`; `3×` @ `K=3`) | **ADOPT P1 (EXTEND TO `C=48`!).** Upstream only allows `C in (32,64,128,256)` (`s19:88`). Use `C_PAD = next_pow2(C)` with `c_mask = c_offs < C` so **`C=48` (`mask_head_s2`)** runs at full speed! |
| **`S19-P2b`** Zero-`sm_80` `Conv3x3(16→C_out)` `no_grad` (`edges_s2`) | `s19_2tap_vosloss_fast.py:1009-1485` | **`4.21×` standalone** on `16→64, k=3 @ 320²`; kills `sm80_xmma_fprop_implicit_gemm` | **100% NET-NEW.** `models.py:9039` (`FastSplitConvGNAct.conv_b: 16→48, k=3`) calls cuDNN `F.conv2d` | **ADOPT P1 (EXTEND TO `COUT=48` + ADD `stem.s2_in` `3→64 s=2`!).** Upstream hardcodes `COUT == 64` (`s19:1345`). Generalize to `COUT in (48, 64)` (`COUT_PAD=64`, masked `<48`) and add sister `conv3x3_s2_c3_nogradx` for `stem.s2_in.conv` (`3→64 s=2`)! |
| **`S19-P3a`** Triton `H4` `dwconv3x3` | `s19_2tap_vosloss_fast.py:1528-2022` | **REGRESSED `+1.68 ms`** vs cuDNN `sm_100` in compiled 400M ablation (disabled by default at `s19:3608`) | Local `fused_gn_gelu.py:4438-5232` runs Triton `fused_dw3x3_gn` (`~3.6 ms` across 5 ConvNeXt blocks!) | **REJECT `S19-P3a`!** Instead, use this finding to **A/B disable our Triton `fused_dw3x3_gn` in favor of cuDNN `sm_100` `dwconv3x3` + `S19-P4` fast `GroupNorm`** (see §3.2.2!). |
| **`S19-P3b`** Non-Persistent `fwd/dh` + 2D Split-N Zero-Atomic `wgrad` `pw_mlp_resid` | `s19_2tap_vosloss_fast.py:1729-2270` | `0` spills, `<= 81 KiB` SMEM; `-1.56 GiB` VRAM at `640²` for `C=128` | **PARTIAL NET-NEW.** `fused_gn_gelu.py:5298` runs a slow persistent `C=64` bwd (`0.868 ms` in 1 call on `stem.s2_blk`!) and tiled `C=128/256` | **ADOPT P1 for `C=64` (and A/B `C=128`)** natively inside `fused_gn_gelu.py:5668-5880` to replace `_convnext_pw_mlp_resid_persist_bwd_kernel` (`0.868 ms → ~0.38 ms`)! |
| **`S19-P4` + `S17-P1`** Zero-Recompute `STORE_DZ` + Median-of-3 + High-Occ `constexpr-C` NHWC `GroupNorm (+ GELU)` + 2-FMA `bwd_pass2` | `s17_stem_gdn2_640_fast.py:1-28`, `s19_2tap_vosloss_fast.py:2278-3296` | `S17-P1`: `-2.91 ms @ 512²` GPU sum (`bwd_pass2` `~2.6×` faster); `S19-P4`: `1.40×` fwd p2 / `1.96×` bwd p1 | **PARTIAL NET-NEW.** `fused_gn_gelu.py:243` ALREADY has minimax `exp2` GELU & vectorized merge, **BUT LACKS:** `STORE_DZ` into `dx` (`bwd_pass2` still recomputes GELU'!), median-of-3 zero-barrier `stats_p1`, `BLOCK_HW=32/16` `constexpr-C`, `#933-7` `div_rn` fix, and C-level `_fast_triton_launch`! | **ADOPT P0 (EXTEND TO `C=48` + `fused_ps2_add_gn_gelu`!).** Upstream `s19:86` restricts `C in (32,64,128,256)` → add `C=48` (`C_PAD=64`, masked `<48`) so SlimB's two `256²` `C=48` decoder GNs hit the fast path! Port `f862c7b` `#933-7` `div_rn` & `bf9aced` FP64/alias guard. Leave `add2_gn_fusion=False` by default (`0` extra VRAM). |
| **`S18-P1`** Hyena Q3 `H4` 1-Read H-Shift `dw2d` + Split-W `dw2d_dw` + BF16-Ring `dw1d_bwd` + C-Launcher | `s18_corr_loss_640_fast.py:8-20` | `-2.28 ms` @ `640²` (`1.57×` `dw2d`, `2.10×` `dw2d_dw`); `1.28×`/`1.31×` @ `512²` vs un-pipelined Q3 | **PARTIAL NET-NEW (NET OF `#989`!).** `#989` added `tl.range(num_stages=NS)` (`-1.06 ms`), **BUT** `hyena_nd.py:6060-6165` still reads `x` `3×` in `dw2d`, loops serially over `W` & `3×` over `kh` in `dw2d_dw`, and uses `BLOCK_S=16` in `dw1d_bwd` (`0.91 ms`)! | **ADOPT P1 (NET OF `#989`!).** Port `H4` 1-read hshift, Split-W 9-tap `dw2d_dw`, BF16-ring `BLOCK_S=32` `dw1d_bwd`, and C-launcher natively into `hyena_nd.py:6013-7260` (`-0.70..-1.10 ms` net of `#989` at `512²`). |
| **`S18-P2`** Split-C `128+64` 2D-TMA `AnchorBwdWarp` | `s18_corr_loss_640_fast.py:22-26` | **`2.20×` @ `512² C=192`**, **`2.38×` @ `640² C=192`**, `0` spills, `SMEM <= 80 KiB` | **100% NET-NEW.** `corr_kernels.py:1739-1850, 2193` still uses `C_PAD=256` non-TMA `32×32` (`0.92 ms` @ `K=1`; **`~2.76 ms` @ `K=3`!**) | **ADOPT P1.** Port natively into `corr_kernels.py` (`second_opt::anchor_bwd_warp_v2_*`) using `tl.make_tensor_descriptor` + per-thread `ContextVar` TMA scratch allocator (`s18:112`). |
| **`S18-P3`** Zero-Spill Pipelined `AnchorCV2` Bwd (`BQ=64,BK=64,nw=8` `dq` + `T`-Split `BQ=32,BK=64,nw=4,ns=3` `dk`) | `s18_corr_loss_640_fast.py:28-32` | **`1.55×` `dq`, `1.98×` `dk` @ `C=192`**; eliminates **`76–242` register spills**! | **100% NET-NEW.** `corr_kernels.py:2049-2065` still runs `BLOCK_Q=32, BLOCK_K=32, C_PAD=256` with spills (`1.52 ms` bwd @ `K=1`; **`~4.5 ms` @ `K=3`!**) | **ADOPT P1.** Port natively into `corr_kernels.py:1518-2148` (`second_opt::anchor_cv_v2_bwd`). |
| **`S17-P2`** `640²/768²/1024²` Fast `HyenaND3D` FFT-Conv (`H_STEP=4`, native BF16 TC Toeplitz, `16×` `ds_reduce`) | `s17_stem_gdn2_640_fast.py:29-42` | **`16.45 → 5.82 ms` (`-10.62 ms/step`, `2.83×`!) @ `640²`**, `0` spills, `SMEM <= 36 KiB` | **100% NET-NEW.** `hyena_nd.py:8889` currently carries Wave-10 (`16.45 ms` @ `640²`)! | **ADOPT P0 for `640²` Stage-4** (`0 ms` at `512²`, **`-10.6 ms` at `640²`**!). Port natively into `hyena_nd.py:8889+`. |
| **Gluon Option-2 (`e4f7ebb`)** FP8 `h_pos` save | `WALNUT_INTEGRATION_GUIDE.md:9,32` | `-0.35..-0.56 ms`, `-1.64 GiB` (`T=8`) / `-3.36 GiB` (`T=16`) | **ALREADY LANDED!** `models.py:3721` sets `nvfp4_save_hpre_fp8=True` in all SlimB presets (`nvfp4_mlp_gluon_sm103.py:844`). | **DO NOT DOUBLE-COUNT.** Already active in `G1..G7`. |
| **Gluon v2 (`79a303c`)** Direct `FP32→NVFP4` Master-Weight Quant | `WALNUT_INTEGRATION_GUIDE.md:9,31` | Fixed `c894017` `FP32→BF16→NVFP4` double quant (`0.000000` step-0 FP32 parity) | **STILL BUGGED LOCALLY!** `nvfp4_mlp.py:1688-1689` casts FP32 `w1/w2` to BF16 in HBM every forward! | **ADOPT P1!** Fix `nvfp4_mlp.py:1688-1689` (`-0.45..-0.70 ms` + kills `FP32→BF16→NVFP4` double quant!). |

### 2.1 Mandatory Code-Hygiene Guardrails for All Gen 11 Native Ports

`gb300_speedup_lab` is a drop-in patch harness that uses `gb300_*` op namespaces and `types.MethodType` monkey-patching. Every port into `/home/catid/second/src/second_opt/vos/` **MUST** enforce:
1. **Zero `gb300_*` identifiers** — register all custom ops strictly under `second_opt::*` with public `torch.library.Library("second_opt", "IMPL")` `AutocastCUDA` (never `Library("second_opt", "DEF")`, never `_ExcludeDispatchKeyGuard`).
2. **Zero `types.MethodType` monkey-patching** — wire directly inside native `forward()` methods (`PromptPatchEmbed`, `ConvGNAct`, `FastSplitConvGNAct`, `FastUpsampleFuse2x`, `ConvNeXtBlock2D`, `SobelBoundaryConvexUpsample2x`, `HyenaND3D`, `AllPairsAnchorCostVolumeV2`).
3. **100% original `nn.GroupNorm` intact** — zero `RMSNorm2D` (Track 2 Dual-Val proved `-3.3 pp` HMM-Bayes regression from `RMSNorm2D`), zero added/removed parameters, exact `nn.Parameter` IDs & `state_dict()` keys.
4. **Exact `channels_last` DDP grad strides** — every 4D weight gradient MUST mirror `ref_w.stride()` (zero `DDP reducer.cpp:337` stride warnings!), including `S19-P1` zero-copy weight views (`w.permute(0,2,3,1).reshape(D, P*P*C)` when `channels_last`).
5. **Hardware & Compiler Invariants** — `0` register spills (`n_spills == 0`) on 100% of compiled kernels, `SMEM <= 99 KiB`, `0.0` bitwise determinism (zero atomics in reductions), FP64-preserving fallback (`bf9aced` `#988 [P2]`), constant-group exact-zero `dx` (`f862c7b` `#933-7` `div_rn`), `fullgraph=True` compile safety, and `torch.compiler.is_compiling()` + `triton.knobs.runtime` hook guards on every C-level `_fast_triton_launch` (`CompiledKernel.run`).

---

## 3. Full-Stack Module-by-Module Lossless Speedup Dissection

### 3.1 `patch_embed` (`3.95 ms` = `2.80 fwd + 1.15 bwd`) — Highest-ROI Single Win (`-2.30 to -2.85 ms`)

- **Exact Root Cause (`models.py:7651-7709`):**
  - `self.rgb_proj = nn.Conv2d(3, 2048, k=16, s=16)` (`[32, 3, 512, 512] → [32, 2048, 32, 32]`) and `self.prompt_proj = nn.Conv2d(1, 2048, k=16, s=16)` (`[4, 1, 512, 512] → [4, 2048, 32, 32]`) hit cuDNN's legacy **Ampere `sm_80` fallback** `cutlass__5x_cudnn::Kernel<cutlass_tensorop_bf16_s16816fprop_optimized_bf16_128x128_32x3_nhwc_align8>` (`2.513 ms` across `2.0` calls — **Top-7 kernel in the entire model** in `prof_slimb2.json`!).
  - Followed by `x.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()` (`128 MiB` transpose copy!) + `pm_map.permute(0, 2, 3, 1).contiguous()` + `torch.cat([t0, t_rest], dim=1)` (`128 MiB` copy in fwd + `SliceBackward0` in bwd!).
- **Exact Lossless Fix (`S19-P1` Native Port into `models.py:7651` + `fused_gn_gelu.py` or `patch_embed_triton.py`):**
  1. `second_opt::patchify_16_{fwd,bwd}`: 1-pass coalesced Triton patchify `[N, C, H, W] → [N*Hp*Wp, C*256]` (`0` spills, `0 B` SMEM; `NCHW` and `NHWC` fast paths; backward only launched if `frames.requires_grad`, which is `False` in training!).
  2. Zero-copy weight view + Blackwell cuBLAS BF16 `F.linear`: `w_2d = w.permute(0, 2, 3, 1).reshape(D, P*P*C)` if `channels_last` else `w.reshape(D, C*P*P)` — produces `[B*T*Hp*Wp, 2048]` directly in token-major `(B, T, Hp, Wp, D)` layout (**deleting the `128 MiB` `permute().contiguous()` completely!**) while keeping `w.grad.stride() == w.stride()` exact!
  3. `second_opt::patch_embed_add_emb_{fwd,bwd}`: 1-pass fused `t=0: x + pm + prompt_frame_emb; t>0: x + prop_frame_emb` (with zero-atomic per-`(b,t)` `d_emb` reduction in bwd), deleting the `128 MiB` `torch.cat([t0, t_rest])` copy! Works identically for `K>1` `id_emb_s16` (add `pm_id` into `pm` before calling `patch_embed_add_emb`).
- **Roofline Math & Expected Gain:**
  - `F.linear([32768, 768], [2048, 768])` = `103 GFLOPs` → `~0.09 ms` fwd + `~0.18 ms` wgrad on B300 BF16 TC (`~1.1 PFLOPS`), plus `~0.08 ms` patchify (`25 MB` HBM) + `~0.25 ms` `add_emb` fwd+bwd (`512 MB` @ `6 TB/s`) = **`~0.7–1.1 ms` total** (down from `3.95 ms`!).
  - **Net Pure-Lossless Savings:** **`-2.30 to -2.85 ms`** (`512² K=1` & `K=3`), **`-3.50 to -4.40 ms`** (`640² K=1`).

---

### 3.2 `decoder` (`12.01 ms`) & `stem` (`7.13 ms`) = `19.14 ms` (`~38 ms` at `K=3`!)

Exact SlimB (`d2=48`) layer inventory verified on `meta` device (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8`):
- **Stem (`HighResBoundaryStem`):** `s2_in` (`3→64 k=3 s=2` + `GN(32,64)`), `s2_blk` (`ConvNeXt C=64 @ 256²`), `s4_in` (`64→128 k=3 s=2` + `GN(32,128)`), `s4_blk` (`ConvNeXt C=128 @ 128²`), `prompt_s4` (`1→64→128`).
- **Decoder (`SimpleFPNSkipDecoderV2`, `fast_2tap_v2` `d2=48`):** `tap_fuse` (`512→256` + `ConvNeXt C=256 @ 32²`), `up16_8` (`conv_up 256→1024` + `GN(32,256)` + `ConvNeXt C=256 @ 64²`), `s4_prompt_skip` (`sim_proj 128→64`, `aff_fuse 3→32→128` + `GN(32,32)`), `fuse_s4` (`conv_up 256→512`, `conv_skip 128→128`, `GN(32,128)` + `ConvNeXt C=128 @ 128²`), `fuse_s2` (`conv_up 128→192`, `conv_skip 64→48`, **`GN(16,48) @ 256²`**), `s2_convex_up` (`mask_head_s2: 48→1`, `weight_net: conv_a 48→48 + conv_b 16→48 + GN(16,48)`, `we_head: 48→40`), `aux_heads.0: 256→1`.

#### 3.2.1 `S17-P1 + S19-P4` Zero-Recompute `STORE_DZ` NHWC `GroupNorm (+ GELU)` Extended to `C=48` (`-1.10 to -1.65 ms` `K=1`; **`-2.60 to -3.80 ms` `K=3`!**)
- **What we ALREADY have (`fused_gn_gelu.py:243-703`):** minimax `exp2` + `rcp.approx` exact GELU and vectorized 2D Chan merge (`_nhwc_gn_stats_merge_kernel`, `_nhwc_gn_bwd_reduce_c1c2_kernel`). **Do NOT double-count `erf` replacement!**
- **What is GENUINELY NET-NEW over `fused_gn_gelu.py`:**
  1. **Zero-Recompute `STORE_DZ` (`S17-P1` / `S19-P4`):** Currently `_nhwc_gn_bwd_pass2_dx_kernel` (`0.764 ms`, `13 calls`, `prof_slimb2.json` #35, `fused_gn_gelu.py:676-698`) re-reads BOTH `x` and `dy` AND recomputes `z` + `_fast_gelu_exact_bwd_f32(z)` a second time! Storing quantized `dz` directly into the pre-allocated `dx` buffer in `bwd_pass1` (`0` extra VRAM!, rounded to `dx.dtype` BEFORE `ds/db` accumulation per `#933-7` self-consistency!) reduces `bwd_pass2` to 2 FMAs (`dx = (dz * w - c2) * rstd + (x - mean) * b_c`, `~2.6×` faster) with exact-zero constant-group `dx` (`f862c7b` `#933-7` `div_rn` fix!).
  2. **Zero-Barrier Register-Accumulated `stats_pass1` & `bwd_pass1` + Blackwell Occupancy Schedule:** Currently `fused_gn_gelu.py:331-332, 532-533` calls `tl.sum(..., axis=0)` **inside the `ti` loop** (inducing per-iteration warp/CTA reductions) at `BLOCK_HW=64`. Switching to register-accumulated `(BLOCK_HW, C_PAD)` tiles (`sum_tile += d; sq_tile += d * d` with ONE `tl.sum` after the loop!), median-of-3 anchor shift (immune to single-pixel outliers), and `BLOCK_HW=32/16, SPLIT_HW<=64, TILES_PER_CTA<=8` raises Blackwell SM occupancy sharply!
  3. **Extend `constexpr-C` fast path to SlimB `C=48` (`G=16`) + `fused_ps2_add_gn_gelu`:** Upstream `S19-P4` restricts `_SUPPORTED_FAST_GN_C = (32, 64, 128, 256)`. Adding `C=48` (`C_PAD=64`, `c_mask = c_offs < 48`) covers SlimB's two heaviest `256²` decoder GNs (`fuse_s2.0.norm` and `weight_net.norm`), and porting `STORE_DZ` + 2-FMA `bwd_pass2` into `fused_ps2_add_gn_gelu` (`models.py:7193`) upgrades `up16_8`, `fuse_s4`, and `fuse_s2` simultaneously!
  4. **C-Level `_fast_triton_launch` (`CompiledKernel.run`):** Eliminates `~65+` Python Triton dispatch calls/step across all GN passes (`s19:130-194`, with `triton_spec_bits` + live hook + `torch.compiler.is_compiling()` guards).

#### 3.2.2 `ConvNeXtBlock2D` Fix: `fused_dw3x3_gn` (`~3.6 ms`!) Audit + `S19-P3b` Split-N `pw_mlp_resid` (`0.87 ms`!) (`-1.10 to -1.90 ms` `K=1`; **`-1.90 to -3.20 ms` `K=3`!**)
- **Surprising Profile Finding (`prof_slimb2.json` #22, #23, #29, #33):**
  - Our 5 `ConvNeXtBlock2D` blocks (`stem.s2_blk C=64`, `stem.s4_blk C=128`, `decoder.fuse_s4.1 C=128`, `decoder.up16_8.1 C=256`, `decoder.tap_fuse.1 C=256`) currently call `fused_dw3x3_gn` (`models.py:7346`), whose kernels take:
    - `_nhwc_dw3x3_gn_pass1_kernel`: **`0.780 ms`** (`6 calls`)
    - `_nhwc_dw3x3_gn_bwd_pass1_kernel`: **`1.185 ms`** (`7 calls`)
    - `_nhwc_dw3x3_bwd_ddw_kernel`: **`1.082 ms`** (`7 calls`)
    - Plus `_nhwc_dw3x3_bwd_dx_kernel` + `gn_pass2`: `~0.55 ms` → **`~3.60 ms/step` total**!
  - Inspection of `fused_gn_gelu.py:4511-4513` and `4767-4805` explains why: `_nhwc_dw3x3_gn_pass1` loads `xl, xc, xr` (`3×` redundant row loads, NO horizontal shift!), and `_nhwc_dw3x3_bwd_ddw` holds `9` `(BLOCK_W, BLOCK_C)` FP32 tiles in registers! Meanwhile, `S19-P3a`'s live 400M compiled ablation (`s19:25-26`) proved **cuDNN `sm_100` `dwconv3x3` beat even 1-read `H4` Triton `dwconv3x3` by `1.68 ms`**!
  - **Concrete Action:** Do **NOT** port `S19-P3a`. Instead, **A/B benchmark cuDNN `sm_100` `self.dwconv(x)` + `S19-P4` fast `GroupNorm` (`STORE_DZ`!) against `fused_dw3x3_gn`** (and if `fused_dw3x3_gn` still wins at `C=64`, upgrade its `ddw` to `S18-P1`-style Split-W 1-read sliding window!). Expected net win: **`-0.70 to -1.40 ms`** (`K=1`), **`-1.50 to -2.70 ms`** (`K=3`).
- **`S19-P3b` Split-N `convnext_pw_mlp_resid` (`fused_gn_gelu.py:5694`):**
  - `_convnext_pw_mlp_resid_persist_bwd_kernel` (`prof_slimb2.json` #29) runs **`1.0×` per step** (exclusively on `stem.s2_blk`, `C=64, M_mid=128 @ 256²` because of `C <= 64 and M_mid <= 128` at `fused_gn_gelu.py:5694`) and costs **`0.868 ms` alone** for only `16.7 MB` of input — because a single 444-CTA `num_warps=8` persistent kernel computes `dh`, `dw1`, AND `dw2` simultaneously with heavy register pressure!
  - Replacing it with `S19-P3b`'s non-persistent `_s19_pw_mlp_bwd_dh_kernel` (`BM=64, BN=64, nw=4, ns=2`) + 2D `(split_m=148, split_n=2)` zero-atomic `_s19_pw_mlp_bwd_dw_splitn_kernel` (`0` spills, `<= 66.6 KiB` SMEM) drops `stem.s2_blk` bwd to `~0.38–0.45 ms` (**`-0.40 to -0.50 ms`** at `512² K=1/K=3`; **`-0.70 to -1.00 ms`** + **`-1.56 GiB` VRAM** at `640²` when enabled for `C=128`!).

#### 3.2.3 `S19-P2a` (`C=48` `conv1x1_c1`), `S19-P2b` (`16→48` `edges_s2` + `3→64 s=2` `stem.s2_in`), & `s4_prompt_skip` `bmm` (`-0.80 to -1.20 ms` `K=1`; `-1.40 to -2.05 ms` `K=3`)
- **`P2a` (`second_opt::conv1x1_c1_{fwd,bwd}`, extended to `C=48`):**
  - Replaces `mask_head_s2: Conv2d(48, 1, k=1)` (`0.099 ms` bwd in `prof_slimb3_attrib.json` + `~0.08 ms` fwd = `~0.18 ms` @ `K=1`, `~0.54 ms` @ `K=3`) and `aux_heads.0: Conv2d(256, 1, k=1)` (plus `IC2` `pass1`/`unc` heads in `G2`!) with 1-pass NHWC dot-product fwd + persistent zero-atomic `dx+dw+db` bwd (`C_PAD=64` masked `<48`). Expected: **`-0.15 to -0.25 ms`** (`K=1`), **`-0.45 to -0.70 ms`** (`K=3`).
- **`P2b` (`second_opt::conv3x3_smallcin_nogradx` `16→48/64` + sister `conv3x3_s2_c3_nogradx` `3→64 s=2`):**
  - `prof_slimb2.json` #40 shows **`0.700 ms` (`1.0×` call)** still hitting legacy Ampere `cutlass__5x_cudnn` on small-`C_in` `3×3` conv (`stem.s2_in.conv: 3→64, k=3, s=2 @ 512²` and/or `weight_net.conv_b: 16→48, k=3 @ 256²`, both `no_grad` inputs!).
  - Porting `S19-P2b` extended to `COUT in (48, 64)` (`weight_net.conv_b`) + a 1-pass Triton `3→64 k=3 s=2` (`no_grad` RGB input!) kernel for `stem.s2_in.conv` (exact same `S19-P2b` wgrad template with `stride=2`, `CIN=3` packed into 1 coalesced `float32` / `3×BF16` load, `0` spills, `0` atomics!) eliminates **100% of remaining `cutlass__5x_cudnn` `sm_80` fallbacks in the entire model**! Expected: **`-0.50 to -0.75 ms`** (`K=1/K=3`, since both `stem` and `hoist_sobel` run `1×`!), **`-0.90 to -1.40 ms`** (`640²`).
- **`s4_prompt_skip` skinny `aten::bmm` (`0.253 ms` @ `K=1`, `~0.75 ms` @ `K=3`):**
  - `prof_slimb3_attrib.json` flags `aten::bmm [[4, 64, 131072], [4, 131072, 1]]` (`0.253 ms`, `2.0×`) in `decoder` backward (inner-product reduction over `131,072` spatial pixels with `N=1` starves Blackwell `sm_103` TC tiles!). Replacing with a 1-pass Split-K Triton dot-reduction (`BLOCK_K=1024`, zero-atomic partial sum) cuts it from `0.253 ms → ~0.06 ms` (**`-0.15 to -0.20 ms`** `K=1`, **`-0.45 to -0.60 ms`** `K=3`).

---

### 3.3 `HyenaND` (`~13.59 ms` live `512²`, `>24 ms` `640²`) — `S18-P1` (Net of `#989`) + Pre-FFT Cache + `Gr/Gi` + `S17-P2` (`640²`)

- **Baseline Breakdown (`prof_slimb2.json` + `prof_slimb3_attrib.json`, post-`#989` `-1.06 ms`):**
  - `512²` FFT conv (`2×` blocks): `_fftconv2d_64_s32_fused_fwd_kernel` (`2.124 ms`) + `_fftconv2d_64_s32_dx_ds_kernel` (`2.296 ms`) + `dk` (`~1.1 ms`) + pole materialization (`_materialize_poles_sym_bf16_kernel`, `1.845 ms` @ `1.4×` — already cached per-step in `#947`, verify amortizes cleanly to `~0.6–0.9 ms`!) = `~6.4 ms`.
  - Q3 Pre/Post-FFT (`5.759 ms` pre-`#989` → **`~4.70 ms` post-`#989`**): `_q3_dw2d_qkv_3stream_conv_kernel` (`1.698 ms` pre-`#989`, `6 calls`!), `_q3_dw2d_qkv_dw_nobarrier_kernel` (`0.944 ms` pre-`#989`, `2 calls`), `_q3_dw1d_qk_gate_1pass_bwd_kernel` (`0.908 ms`, `2 calls`), plus Post-FFT (`1.28 ms`).
  - MXFP8 `wqkv`/`wo` GEMMs + norms: `~2.5 ms`.
- **Concrete Net-New Pure-Lossless Wins:**
  1. **`S18-P1` Native Port (Strictly Net of `#989`!):**
     - `_q3_dw2d_qkv_3stream_conv_kernel` (`hyena_nd.py:6013`): upgrade from `3×` row loads (`xm1/x0/xp1`) to `S18-P1`'s **4-row horizontal-shift 1-read `H4`** (`BLOCK_C=512, num_warps=2, 0 spills, 0 B SMEM`).
     - `_q3_dw2d_qkv_dw_nobarrier_kernel` (`hyena_nd.py:6103`): upgrade from serial-`W` × `3`-pass `pid_kh` to `S18-P1`'s **Split-W (`BLOCK_W=4, BLOCK_C=256, nw=2`) 1-read 3-row sliding window** (all 9 taps in one pass, `0` spills, `1–2 KiB` SMEM).
     - `_q3_dw1d_qk_gate_1pass_bwd_kernel` (`hyena_nd.py:6363`, `0.908 ms`, untouched by `#989`!): upgrade to `S18-P1`'s **BF16-ring `BLOCK_S=32, BLOCK_C=32, nw=4`** (`2×` wider `dz` coalescing, `0` spills) + C-level `_fast_triton_launch`.
     - **Expected Gain (strictly net of `#989`'s `-1.06 ms`):** **`-0.65 to -1.00 ms`** (`512² K=1/K=3`), **`-1.20 to -1.80 ms`** (`640²`).
  2. **Eliminate Pre-FFT `qs/ks/vs` Backward Recomputation (`+0.75 GiB` VRAM on `35.4 / 268.6 GiB` B300!):**
     - Currently `_HyenaQ3PreFFTFnBackward` (`prof_slimb3_attrib.json`: `1.684 ms × 2 = 3.368 ms`!) re-runs `_q3_dw2d_qkv_3stream_conv_kernel` (`2` of the `6` calls = `33%` of all `dw2d` time!) just to recompute `qs, ks, vs` for `dw1d_bwd` so it could save `0.75 GiB` VRAM on 80 GB GPUs!
     - On `268.6 GiB` B300 (SlimB peak VRAM is only `35.4 GB` = `13%` of HBM!), saving BF16 `(qs, ks, vs)` (opt-in flag `hyena_q3_save_dw2d_out=True`, disabled automatically if `T >= 16` and VRAM-constrained) deletes `2` full `dw2d_3stream` launches/step → **`-0.50 to -0.75 ms`** pure-lossless at `512²` (`-1.00 to -1.20 ms` at `640²`)!
  3. **`512²` `Gr/Gi` HBM Round-Trip Elimination (`hyena_nd.py:4183-4212`):**
     - At `512²` (`do_cache_w3=True`, `65.5M <= 320M` cap already bumped at `hyena_nd.py:3921`), `_fftconv2d_64_s32_dx_ds_kernel` writes `Gr, Gi, Gnr, Gni` (`~512 MB/blk` FP16/BF16) to HBM solely so `dk` can read them back. A/B testing our zero-HBM `dk` (computing `Gr/Gi` on-the-fly from `dy` in registers while streaming cached `Xr/Xi`, or fusing BF16 `dk` accumulation inside `dx_ds` via `N_SPLITS` partial buffers) saves **`-0.25 to -0.45 ms`** at `512²` with **`-512 MB` peak VRAM**.
  4. **`S17-P2` `640²` Fast `HyenaND3D` FFT-Conv (`hyena_nd.py:8889`):**
     - Our `hyena_nd.py:8889` currently implements Wave-10 (`16.45 ms` at `640²`). Porting `S17-P2` (`_s17_rfft1d_pack_hstep_kernel` `H_STEP=4`, native BF16 TC `_s17_toeplitz_bmm_fast_kernel`/`_s17_toeplitz_dk_fast_kernel` `SMEM <= 36 KiB`, `16×` faster `_s17_ds_reduce_fast_kernel`) delivers **`-10.60 ms/step` (`16.45 → 5.82 ms`, `2.83×`) at `640²`** (`0 ms` at `512²`)!

---

### 3.4 Correspondence (`6.13 ms` `K=1`; **`~15 ms` `K=3`!**) & Layout Glue (`1.33 ms` `direct_copy`!)

#### 3.4.1 `S18-P2` (`AnchorBwdWarp`) & `S18-P3` (`AnchorCV2` Bwd) Native Port (`corr_kernels.py`)
- **Verified Gap (`corr_kernels.py:1518-2295`):** Both `AnchorBwdWarp` (`0.921 ms` = `0.217 fwd + 0.703 bwd` @ `K=1`) and `AnchorCV2` bwd (`anchor_cv_in 0.669 ms + mid_corr_block ~0.85 ms = ~1.52 ms` @ `K=1`) STILL run pre-`S18` `C_PAD=256`, `BLOCK_Q=32, BLOCK_K=32` non-TMA schedules with `76–242` register spills in `AnchorCV2` bwd!
- **Exact Fixes (`corr_kernels.py`):**
  1. **`S18-P2` Split-C `128+64` 2D-TMA `AnchorBwdWarp`:** `BLOCK_Q=64, BLOCK_K=64, nw=4, ns=2` via `tl.make_tensor_descriptor` (`0` spills, `SMEM <= 80 KiB`, `2.20×` @ `512² C=192`, `2.38×` @ `640²`) → **`-0.45 to -0.50 ms`** (`K=1`), **`-1.35 to -1.50 ms`** (`K=3`), **`-0.85 to -1.00 ms`** (`640²`).
  2. **`S18-P3` Zero-Spill Pipelined `AnchorCV2` Bwd:** `BQ=64, BK=64, nw=8, ns=2` `dq` (`1.55×`, `SMEM <= 97 KiB`, `0` spills) + `T`-split `BQ=32, BK=64, nw=4, ns=3` `dk` (`1.98×`, `SMEM <= 52 KiB`, `0` spills) → **`-0.50 to -0.75 ms`** (`K=1`), **`-1.50 to -2.25 ms`** (`K=3`), **`-0.90 to -1.30 ms`** (`640²`).

#### 3.4.2 Delete **`1.33 ms`** of Redundant `128 MiB` `[4, 8, 32, 32, 2048]` `direct_copy` Artifacts (`models.py` + `nvfp4_mlp.py`)
`prof_slimb3_attrib.json` (`direct_copy` total = `1.671 ms`) pinpointed **6 giant `128 MiB` BF16 copies (`1.329 ms` = `~1.05 GB/step` wasted HBM!)**:

| Measured Cost (`ms`) | Calls | Exact Profile Site | Exact Code Root Cause | Pure-Lossless Fix |
| :---: | :---: | :--- | :--- | :--- |
| **`0.588`** (`0.294 × 2`) | `4.0×` | `blk0_H.mlp` & `blk4_H.mlp` `bwd:ViewBackward0` | H-blocks pass 5D `[B, T, Hp, Wp, D]` tokens into `VOSMLP`/`nvfp4_mlp`, where view/reshape mismatches trigger `aten::copy_` in backward (`blk0/4.mlp` bwd = `1.41/1.48 ms` vs `1.16 ms` on `G/A` blocks!) | Flatten `[B, T, Hp, Wp, D] → [B*L, D]` once around H-block MLP (matching `G/A` blocks!) or pass explicit `(B, L, D)` contiguous view into `nvfp4_add_rmsnorm_relu2_mlp`! |
| **`0.297`** | `2.0×` | `bwd:SliceBackward0` `[[4, 8192, 2048]]` | Register unsplit `regs = x_cat[:, :R]; x = x_cat[:, R:].view(...)` (`models.py:20733, 20753, 20899, 20971`) generates an eager `SliceBackward0` copy of `[B, L, D]` when re-concatenating grads into `[B, R+L, D]`! | Pair `second_opt::s14_fused_add_cat_prefix_v1` with a matching zero-copy `second_opt::s14_split_prefix_v1` (or fuse the `R`-token offset directly into `blk0/4` `add_rmsnorm` / `norm_f.add_norm`!) |
| **`0.444`** (`0.147 + 0.149 + 0.148`) | `3.0×` | `mid_corr_block` fwd+bwd & `blk4_H` fwd | `x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)` has batch stride `(R+L)*D` (non-contiguous across `B`, even though each clip `[T, Hp, Wp, D]` is **100% contiguous**!), triggering `x.contiguous()` (`models.py:21034`) + `HyenaND3D`/`mid_corr` `.contiguous()`! | Accept per-batch strided `stride_b = (R+L)*D` directly in `HyenaND3D` `qkv` quant/RMSNorm and `MidTrunkDualCorrBlockV3.mid_to_corr` (trivial 1-line `stride_b` arg — zero copies in fwd OR bwd!) |

- **Total Pure-Lossless Copy Elimination:** **`-1.00 to -1.30 ms`** (`512² K=1` & `K=3`), **`-1.50 to -2.00 ms`** (`640²`), **`-2.00 to -2.60 ms`** (`T=16`)!

---

### 3.5 `A-Block` Non-SDPA (`9.16 ms` = `15.12 − 5.96 ms` cuDNN FP8 SDPA) — `-0.70 to -1.05 ms`

- **Closed / Do-Not-Chase Items (per `#965` errata):**
  - `cuDNN FP8 SDPA` (`5.96 ms` = `1.37 fprop + 4.59 bprop`): single compiled engine (`knob_1`/`knob_2`); `S4.2` autotune gain is **`0.00 ms`**.
  - `S4.1` C++ VP overhead: **`≈0 ms`** wall-clock.
  - `G11-S3` NVFP4 `wq/wo`: rejected on quality & speed (`nvjet_sm103_qqtst`/`qqsss` MXFP8 GEMMs are already `~4.6 ms` across 4 blocks = `~85–90%` TC utilization).
- **Two Concrete Pure-Lossless Non-SDPA Fusions Left (`attention_3d.py`):**
  1. **`S15 + wo_bwd → dO_fp8` Gluon/Triton Epilogue (`-0.45 to -0.65 ms`):**
     - Currently in `A`-block backward, `wo_bwd` (`dO = dy @ W_o`, MXFP8 GEMM) writes `[B, L, D]` BF16 `dO` (`64 MB/blk`) to HBM, and then `_s15_fp8_do_delayed_quant_kernel` (`attention_3d.py:4965`) reads all `64 MB` back to quantize `dO → dO_fp8` + `bwd_scales` (4 blocks = `512 MB/step` wasted HBM traffic!).
     - Fusing `dO_fp8` delayed quantization + amax-ring update directly into a Gluon/Triton `wo_bwd` dgrad epilogue (mirroring our already-proven `nvfp4_mlp_gluon_sm103.py` epilogue!) deletes both the `512 MB` BF16 `dO` HBM round-trip and all `4` `_s15_fp8_do_delayed_quant_kernel` launches!
  2. **Fuse `dQ/dK/dV` MXFP8 Swizzled Quant into `_s15_fa3d_qkv_prep_bwd_kernel` (`-0.30 to -0.45 ms`):**
     - Currently `_s15_fa3d_qkv_prep_bwd_kernel` (`0.767 ms`, `4 calls`, `prof_slimb2.json` #34) writes BF16 `dQ, dK, dV` to HBM, immediately followed by `12` calls to `_mxfp8_quant_swizzled_kernel` (`1.326 ms` across 27 total calls, `prof_slimb2.json` #20) to quantize them for `wq/wk/wv` backward!
     - Emitting swizzled MXFP8 `(dQ_fp8, s_dQ)` directly in the epilogue of `_s15_fa3d_qkv_prep_bwd_kernel` eliminates `12` kernel launches and `~384 MB/step` of HBM traffic!
  3. *(Secondary polish)* `_s14_add_rmsnorm_asym_kv_single_read_kernel` (`1.263 ms`, `4 calls` = `0.316 ms/blk`, #21) + `_wave7_rmsnorm_bwd_asym_kv_dsum_kernel` (`0.702 ms`, `4 calls`, #38): tune `BLOCK_N`/warp-specialization + C-level launch for another `~0.15–0.25 ms` (conservative; folded into Item #10 below).

---

### 3.6 `MLP` (`17.23 ms` → `~17.46 ms` live) — Direct `FP32→NVFP4` Weight Quant Fix (`-0.45 to -0.70 ms`) & Honest Ceiling

- **Live Bug / Speedup Found at `nvfp4_mlp.py:1688-1689`:**
  ```python
  target_dtype = _resolve_cuda_compute_dtype(x)
  xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
  ```
  - Under BF16 autocast, `w1` (`[5504, 2048]`) and `w2` (`[2048, 5504]`) are **FP32 master weights** (`11.27M` floats = `45.1 MB` each). Every forward pass across `blocks[0..6]` (`14` weights!), line 1689 executes an HBM `aten::to(bfloat16)` (`631 MB` FP32 read + `315 MB` BF16 write = **`946 MB/step`**, accounting for the lion's share of `other_top_level: aten::to = 0.890 ms` in `prof_slimb2.json`!) **AND** causes `FP32 → BF16 → NVFP4` double quantization!
  - `_nvfp4_single_load_128x128_kernel` (`nvfp4_mlp.py:816`) ALREADY loads tiles via `tl.load` and converts in registers. Allowing FP32 inputs directly (skipping the HBM `.to(bf16)` copy when `x.dtype == torch.float32`, converting in-register to BF16 only inside the `USE_RHT` `tl.dot` or using `tf32` dot — matching `79a303c` Gluon v2!) saves **`-0.45 to -0.70 ms/step`** across `K=1`, `K=3`, and `640²` while **strictly improving** weight quantization fidelity (`0.000000` step-0 FP32 parity in `79a303c`, `44.77%` B4.2 un-HOLD proof in `c56de53`)!
- **Honest Lossless Ceiling on NVFP4 Blocks `0–6`:** Once H-block `ViewBackward0` (`-0.59 ms`, §3.4.2) and direct `FP32→NVFP4` weight quant (`-0.45..-0.70 ms`) land, each NVFP4 MLP block runs at `~1.83 ms` (`0.72 fwd + 1.11 bwd`), already using `nvfp4_mlp_gluon_sm103.py` (`6.50 ms` / 14 calls) + `cutlass3x_sm103` NVFP4 (`5.52 ms`) + `save_hpre_fp8=True` (Gluon Option-2!). Only `~0.15–0.25 ms` remains in `_rmsnorm_bwd_multi_kernel` (`1.44 ms`, 12 calls) + C-launcher polish.
- **Strictly Quality-Gated (NOT in Pure-Lossless Waterfall!):** `blk7_A.mlp` currently stays MXFP8 (`3.12 ms` vs `1.93 ms` NVFP4 = **`-1.19 ms`**). Because `nvfp4_skip_last_n=1` guards final trunk representation precision, enabling NVFP4 on `blk7` MUST be gated by an explicit 180s/600s val ablation, NOT counted as pure lossless.

---

### 3.7 `GDN2` (`5.93 ms`), `Loss` (`1.92 ms`), & `8-GPU DDP / Host` (`~8.8 ms`)

- **`GDN2` (`5.93 ms` across 2 blocks = `2.96 ms/blk`): ALREADY AT ROOFLINE.**
  - **Audit Correction:** `prof_slimb2.json` #13 listed `_wave2_wy_sweep_tf32_kernel` (`1.690 ms`, `1.2 calls/step`) under class `"gdn2"`. Source grep confirmed it lives in **`src/second_opt/optimizers/it_cancels.py:1835`** (OKLS/NorMuon preconditioner), NOT `gdn2.py`! On live 8-GPU training, it is sharded & amortized over `refresh_freq=24..48` (`opt_p50_ms = 0.318 ms`). `blk1_G` and `blk5_G` already execute `gdn2_gluon_sm103.py` (`0.88 ms fwd + 2.08 ms bwd`). Do NOT burn Gen 11 sprint time chasing GDN2!
- **`loss` (`CompilableVOSLoss`, `1.92 ms` @ `K=1`, `~5.7 ms` @ `K=3`):**
  - `RESULTS.md` line 124 measured pure-Triton `VOSLossQ4` (`vos_loss_q4_wave7`) at **`1.15 ms` fwd** (`-0.60 ms` vs `1.75 ms` compiled `CompilableVOSLoss`, zero Inductor `304 MiB` buffer, zero compile warmup). Worth a direct A/B on `512² K=1` (`-0.25..-0.55 ms` net) and especially **`K=3` (`-0.80..-1.60 ms` net!)**!
- **8-GPU DDP / Host / Memset Overhead (`~8.8 ms`):**
  - `opt_p50_ms = 0.318 ms`, `data_p50_ms = 0.003 ms`, `t_ema_ms = 0.00 ms` — optimizer, dataloader, and EMA are ALREADY completely solved!
  - Remaining `~8.5 ms` is NCCL allreduce tail (`NCCL_NVLS_ENABLE=0`) + Python host dispatch + `169` `Memset (Device)` calls/step (`0.796 ms`, `prof_slimb2.json` #32). Deploying C-level `_fast_triton_launch` (`CompiledKernel.run`) across `fused_gn_gelu`, `hyena_nd`, `corr_kernels`, and `nvfp4_mlp` + replacing unnecessary `torch.zeros` buffers with `torch.empty` (where kernels overwrite) + tuning DDP `first_bucket_bytes` recovers **`-0.40 to -0.70 ms`** pure lossless!

---

### 3.8 `K=3` Multi-Object (`134.83 ms`, `+35.35 ms` over `K=1`) — Exact Breakdown & `K=3`-Specific Pure-Lossless Hoists

Comparing `G7` (`K=3` step 240: `fwd=46.20, bwd+ar=86.02`) vs `G1` (`K=1` step 360: `fwd=35.04, bwd+ar=61.67`) against `models.py:20232-21140` accounts for `+35.35 ms` to within `~0.1 ms`:
- **Already Shared `1×` (`B`):** `stem` (`7.13 ms`), `patch_embed` (`3.95 ms`), `trunk` (`2H+2G+4A`, `~52 ms`), `adj_corr_in` (`0.59 ms`), `decoder.tap_fuse` + `up16_8`, `hoist_s2_skip` (`fuse_s2.0.conv_skip`, `models.py:10889`), and `hoist_sobel` (`edges_s2` + `weight_net.conv_b`, `models.py:9145, 10900`).
- **Currently Repeated `K=3×` (`B*K`):**
  1. `decoder` `s4/s2` (`s4_prompt_skip`, `fuse_s4`, `fuse_s2`, `s2_convex_up`, `aux_heads`): `+2×` on `~10.2 ms` ≈ **`+20.5 ms`**
  2. `mid_corr_block` (`AnchorCV2` + `AnchorBwdWarp` + `mf_bank`): `+2×` on `~3.2 ms` ≈ **`+6.4 ms`**
  3. `loss` (`CompilableVOSLoss`): `+2×` on `~1.9 ms` ≈ **`+3.8 ms`**
  4. `anchor_cv_in`: `+2×` on `~1.04 ms` ≈ **`+2.1 ms`**
  5. `K=3` broadcast / `id_emb` FiLM / `f_s4_eff` repeat copy (`models.py:10888`, `384 MB`!): **`~+2.5 ms`**

**Two `K=3`-Specific Pure-Lossless Speedups (`-3.30 to -4.80 ms` ON TOP of the `3×`-multiplied `S18/S19` wins!):**
1. **Hoist `fuse_s4.0.conv_skip(f_s4)` & `s4_prompt_skip.sim_proj(f_s4)` `1×` (`models.py:10888`) (`-1.50 to -2.20 ms`):**
   - Currently `f_s4_eff = _repeat_b_k_t_4d(f_s4, B, K, T)` clones `f_s4` (`[32, 128, 128, 128] → [96, 128, 128, 128]`, `384 MB`!) BEFORE running `fuse_s4.0.conv_skip` (`128→128 k=3 @ 128²`) and `s4_prompt_skip.sim_proj` (`128→64 k=1 @ 128²`) — even though `f_s4` is 100% shared across all `K` objects!
   - Mirroring `hoist_s2_skip` (`models.py:10889`): run `conv_skip(f_s4)` and `sim_proj(f_s4)` ONCE at `B*T=32` and pass `h_skip_precomputed=_repeat_b_k_t_4d(...)` (or broadcast inside `fused_ps2_add_gn_gelu` with zero `384 MB` clone!). **0.00 pp exact algebraic identity!**
2. **Shared-`Q@K^T` Multi-Mask (`K`-Object) `AnchorCV2` & `AnchorBwdWarp` (`models.py:20291, mid_corr_block`) (`-1.80 to -2.60 ms` net of `S18-P2/P3`):**
   - In both `anchor_cv_in` (`models.py:20292`) and `mid_corr_block`, `phi_in_bk = phi_in_n.unsqueeze(1).expand(B, K, ...).reshape(BK, ...)` materializes a `3×` copy of `Q` and `K` and runs `3×` redundant `Q @ K^T` + `softmax` matrices — even though **all `K=3` objects share the EXACT SAME similarity matrix `S = Q @ K^T` and `lse`!!**
   - Extending `S18-P2` (`AnchorBwdWarp`) and `S18-P3` (`AnchorCV2`) with a `K_MASKS: tl.constexpr` (`K=3`) inner register reduction computes `S = Q @ K^T` and `p = exp2(S - lse)` **ONCE per clip** (`1×` instead of `3×` Tensor Core + HBM work!), accumulating `K=3` per-object `p_warp[k]`, `u_flow[k]`, `dq`, `dk` in one pass! **0.00 pp exact math!**

---

## 4. Master Ranked Roadmap & Honest Sub-`90 ms` Waterfall

### 4.1 Ranked Speedup Table (Pure-Lossless First, Quality-Gated Strictly Segregated)

*All `Δ ms` figures are strictly non-overlapping (net of `#989`, `#947`, `#1019`, `Gluon Opt-2`, `hoist_s2_skip`, `hoist_sobel`). Projections clearly separated from measured lab micro-benchmarks.*

| Rank | Item | Target Module(s) | `Δ 512² K=1` (`ms`) | `Δ 512² K=3` (`ms`) | `Δ 640² K=1` (`ms`) | Exactness / Risk | Effort | Target File(s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`S19-P1` `PromptPatchEmbed` Patchify-GEMM + Fused Frame-Emb Add** | `patch_embed` (`3.95 ms`) | **`-2.30 .. -2.85`** | **`-2.30 .. -2.85`** | **`-3.50 .. -4.40`** | `0.00 pp` Pure Lossless | S (0.5d) | `models.py`, `fused_gn_gelu.py` (or `patch_embed_triton.py`) |
| **2** | **`S17-P1 + S19-P4` `STORE_DZ` Zero-Recompute 2-FMA GN+GELU (extended to `C=48` + `ps2_add_gn`) + C-Launcher** | `decoder` + `stem` (`19.14 ms`) | **`-1.10 .. -1.65`** | **`-2.60 .. -3.80`** | **`-1.80 .. -2.70`** | `0.00 pp` Pure Lossless (`#933-7` `div_rn`) | M (1d) | `fused_gn_gelu.py` |
| **3** | **Delete `1.33 ms` `128 MiB` `direct_copy` (`blk0/4` `ViewBwd` + `SliceBwd` + `mid_corr`/`blk4_H` strided view)** | `blk0/4_H.mlp`, `mid_corr`, glue | **`-1.00 .. -1.30`** | **`-1.00 .. -1.30`** | **`-1.50 .. -2.00`** | `0.00 pp` Pure Lossless | S–M (0.75d) | `models.py`, `hyena_nd.py`, `nvfp4_mlp.py` |
| **4** | **`ConvNeXtBlock2D` Fix: `fused_dw3x3_gn` Audit (cuDNN `sm_100` + `S19-P4` GN) + `S19-P3b` Split-N `pw_mlp_resid` (`C=64`)** | `stem` (`s2_blk`, `s4_blk`) + `decoder` (`fuse_s4`, `up16_8`, `tap_fuse`) | **`-1.10 .. -1.90`** | **`-1.90 .. -3.20`** | **`-1.90 .. -3.20`** | `0.00 pp` Pure Lossless (**Reject `S19-P3a`!**) | M (1d) | `fused_gn_gelu.py`, `models.py` |
| **5** | **`S18-P1` Hyena Q3 `H4` H-Shift + Split-W `dw` + BF16-Ring `dw1d` (net of `#989`) + `PreFFT` Save (`+0.75 GiB`)** | `blk0_H`, `blk4_H` (`13.59 ms`) | **`-1.15 .. -1.75`** | **`-1.15 .. -1.75`** | **`-2.20 .. -3.00`** | `0.00 pp` Pure Lossless | M (1d) | `hyena_nd.py` |
| **6** | **`S18-P2` (Split-C `128+64` 2D-TMA `AnchorBwdWarp`) + `S18-P3` (Zero-Spill Pipelined `AnchorCV2` Bwd)** | `mid_corr_block`, `anchor_cv_in` | **`-0.95 .. -1.25`** | **`-2.85 .. -3.75`** | **`-1.75 .. -2.30`** | `0.00 pp` Pure Lossless (fixes `76–242` spills!) | M (1d) | `corr_kernels.py` |
| **7** | **`S19-P2a/P2b` (`C=48` `conv1x1_c1` + `16→48` `edges_s2` + `3→64 s=2` `stem.s2_in`) + `s4_prompt_skip` `bmm`** | `decoder` (`s2_convex_up`, `s4_skip`) + `stem.s2_in` | **`-0.80 .. -1.20`** | **`-1.40 .. -2.05`** | **`-1.40 .. -2.10`** | `0.00 pp` Pure Lossless | M (1d) | `fused_gn_gelu.py`, `models.py` |
| **8** | **`A-Block` Non-SDPA: `S15+wo_bwd→dO_fp8` Gluon Epilogue + Fused `qkv_prep_bwd→MXFP8` Quant** | `blk2/3/6/7_A` (`9.16 ms` non-SDPA) | **`-0.70 .. -1.05`** | **`-0.70 .. -1.05`** | **`-1.10 .. -1.65`** | `0.00 pp` Pure Lossless | L (1.5d) | `attention_3d.py`, `fp8_linear.py` |
| **9** | **`NVFP4` Direct `FP32→NVFP4` Master-Weight Quant (delete `nvfp4_mlp.py:1689` `aten::to` HBM cast)** | `blocks[0..6].mlp` (`aten::to 0.89 ms`) | **`-0.45 .. -0.70`** | **`-0.45 .. -0.70`** | **`-0.45 .. -0.70`** | `≥ 0.00 pp` (fixes double-quant, `79a303c` parity) | S (0.5d) | `nvfp4_mlp.py` |
| **10** | **Tail Polish: `HyenaND` `512²` `Gr/Gi` Fusion + `VOSLossQ4` A/B + C-Launcher / `169` Memset Trim** | `hyena_nd`, `loss`, host/DDP | **`-0.65 .. -1.15`** | **`-1.45 .. -2.45`** | **`-1.00 .. -1.60`** | `0.00 pp` Pure Lossless | M (1d) | `hyena_nd.py`, `loss.py`, `train_vos.py` |
| **11** | **`S17-P2` `640²` Fast `HyenaND3D` FFT-Conv (`16.45 → 5.82 ms`, `2.83×`)** | `blk0/4_H` (`640²` Stage-4 ONLY) | `0.00` | `0.00` | **`-10.60`** *(measured)* | `0.00 pp` Pure Lossless | M (1d) | `hyena_nd.py` |
| **12** | **`K=3`-Only Hoists: `fuse_s4.conv_skip`+`sim_proj` `1×` + Shared-`Q@K^T` `K`-Mask `AnchorCV2`/`BwdWarp`** | `decoder` + `corr` (`K=3` ONLY) | `0.00` | **`-3.30 .. -4.80`** | `0.00` | `0.00 pp` Pure Lossless | M–L (1.5d) | `models.py`, `corr_kernels.py` |
| **G1** *(Opt-In)* | `blk7_A.mlp` NVFP4 (`nvfp4_skip_last_n=0`) | `blk7_A.mlp` (`3.12 → 1.93 ms`) | `-1.19` | `-1.19` | `-1.85` | **QUALITY-GATED** (must pass 180s/600s val!) | XS | `models.py` preset |

### 4.2 Honest Stacked Sub-`90 ms` Waterfall (`8× B300` E2E Realization)

Accounting conservatively for **10–15% overlap/DDP-tail compression** when stacking kernel reductions on `8× B300`:

| Metric | `512² K=1` (`G1` SlimB) | `512² K=3` (`G7` Multi-Obj) | `640² K=1` (Stage-4 SlimB) |
| :--- | :---: | :---: | :---: |
| **Gen 10B Live Baseline** | **`99.48 ms`** (`6,117` steps / `600s`) | **`134.83 ms`** (`4,450` steps / `600s`) | **`~148 ms`** *(proj. from Wave-10 + SlimB)* |
| **Sum of Pure-Lossless Items (Raw)** | `-10.20 .. -14.80 ms` | `-19.10 .. -27.70 ms` | `-27.20 .. -34.25 ms` |
| **Honest `8× B300` E2E Realization (`85–90%`)** | **`-8.7 .. -12.8 ms`** | **`-16.2 .. -23.5 ms`** | **`-23.5 .. -30.0 ms`** |
| **Projected Pure-Lossless Step Time** | **`86.7 – 90.8 ms`** (**SUB-`90 ms`!**) | **`111.3 – 118.6 ms`** | **`~118 – 125 ms`** |
| **Projected `600s` Training Steps (`Δ`)** | **`~6,600 – 6,920` (`+480 .. +800` steps, `+8%..+13%`!)** | **`~5,060 – 5,390` (`+610 .. +940` steps, `+14%..+21%`!)** | **`~4,800 – 5,080` (`+20%..+25%`!)** |
| **With Opt-In Quality-Gated `blk7` NVFP4 (`G1`)** | `85.5 – 89.6 ms` *(only if 180s/600s val clears!)* | `110.1 – 117.4 ms` | `~116 – 123 ms` |

---

## 5. Recommended Post-Freeze Gen 11 Sprint Execution Plan & Verification Gates

### 5.1 Disjoint Parallel Implementation Lanes (Zero File Overlap!)

- **Wave A (Fastest Path to Sub-`93 ms` in ~1.5 Days — Highest ROI/Effort):**
  - **Lane 1 (`fused_gn_gelu.py` + `models.py` PatchEmbed/Decoder):** Rank #1 (`S19-P1` `PromptPatchEmbed`), Rank #2 (`S17-P1 + S19-P4` `STORE_DZ` GN+GELU incl. `C=48`), Rank #4 (`ConvNeXt` `dw3x3_gn` A/B + `S19-P3b` `C=64` Split-N `pw_mlp_resid`), Rank #7 (`S19-P2a/P2b` `C=48` + `stem.s2_in` `3→64 s=2` + `s4_skip` `bmm`). *(Expected Wave A Lane 1: `-5.3 .. -7.6 ms` @ `K=1`, `-8.2 .. -11.9 ms` @ `K=3`!)*
  - **Lane 2 (`corr_kernels.py`):** Rank #6 (`S18-P2` 2D-TMA `AnchorBwdWarp` + `S18-P3` zero-spill `AnchorCV2` bwd) + Rank #12b (`K=3` Shared-`Q@K^T` `K`-mask fusion). *(Expected Wave A Lane 2: `-1.0 .. -1.3 ms` @ `K=1`, `-4.7 .. -6.4 ms` @ `K=3`!)*
  - **Lane 3 (`hyena_nd.py`):** Rank #5 (`S18-P1` H4 hshift + Split-W `dw` + BF16-ring `dw1d` + `PreFFT` cache) + Rank #11 (`S17-P2` `640²` FFT-Conv). *(Expected Wave A Lane 3: `-1.2 .. -1.8 ms` @ `512²`, **`-12.8 .. -13.6 ms` @ `640²`!**)*
  - **Lane 4 (`nvfp4_mlp.py`):** Rank #9 (direct `FP32→NVFP4` master-weight quant fix at `nvfp4_mlp.py:1689`). *(Expected: `-0.5 .. -0.7 ms` + fixes double-quant!)*
- **Wave B (Pushing Cleanly Below `88–89 ms` — ~1.5 Days):**
  - **Lane 1 (`models.py` + `hyena_nd.py`):** Rank #3 (delete all `1.33 ms` `128 MiB` `direct_copy` sites) + Rank #12a (`K=3` `fuse_s4.conv_skip` + `sim_proj` `1×` hoist).
  - **Lane 2 (`attention_3d.py` + `fp8_linear.py`):** Rank #8 (`S15+wo_bwd→dO_fp8` Gluon epilogue + fused `qkv_prep_bwd→MXFP8`).
  - **Lane 3 (`hyena_nd.py`, `loss.py`, `train_vos.py`):** Rank #10 (`Gr/Gi` fusion, `VOSLossQ4` A/B, C-level launcher & `Memset` trim).

### 5.2 Mandatory Verification Gates (Every Lane Before Merge)

1. **Exactness & Precision:** FP64 `torch.autograd.gradcheck` on small shapes (verifying `bf9aced` FP64 fallback & `f862c7b` `#933-7` exact-zero constant-group `dx`), plus BF16 fwd/bwd cosine `>= 0.9999` vs PyTorch reference on real SlimB shapes (`C=48, 64, 128, 192, 256`, `512²`, `640²`, `T=8`, `T=16`, `K=1`, `K=3`).
2. **Hardware Audit (`sm_103`):** `n_spills == 0` across **100%** of compiled Triton/Gluon kernels; `SMEM <= 99 KiB` (`<= 48 KiB` for GN/Hyena); `0.0` bitwise determinism across repeated runs (zero atomics in reductions).
3. **Compile & DDP Contract:** `torch.compile(fullgraph=True)` (`0` graph breaks, `0` steady-state recompiles across `256²→384²→512²→640²` ProgRes & odd-aspect eval), exact `w.grad.stride() == w.stride()` on every `channels_last` 4D conv weight (`0` `DDP reducer.cpp:337` warnings), and `0` `gb300_*` / `types.MethodType` / `RMSNorm2D` occurrences.
4. **Fresh-Subprocess E2E A/B Gate:** Measure every Wave A/B lane independently in a **fresh subprocess** on live SlimB `512² K=1`, `512² K=3`, and `640² K=1` (keeping ONLY items that show real positive E2E wall-clock wins — e.g. immediately dropping `fused_dw3x3_gn` replacement or `VOSLossQ4` if cuDNN/Inductor wins on live compiled SlimB!).
5. **100-Step Real-Data Convergence Parity:** Verify step-0 and step-100 loss & grad-norm parity (`|Δ loss| < 1e-3`, `0` NaNs, `0` spikes) on `8× B300` before launching Gen 11 `600s` runs.
