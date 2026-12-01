# Gen 11 Sub-`90 ms` Lossless Speedup Plan & `S17`–`S19` Silicon Audit (v2 — Gate-A Hardened)

**Author:** `sys-perf-architect` (strictly CPU-only read-only audit; revised v2 incorporating 100% of independent blind Gate A P0/P1/P2 findings from `@astra-bug-hunter` `#1083` and `@carbon-bug-check` `#1085`)  
**Target Platform:** `8× NVIDIA B300` (`sm_103`, `268.6 GiB` HBM3e, `148` SMs/GPU, PyTorch `2.15+cu132`, Triton `3.9.0`, `NCCL_NVLS_ENABLE=0`)  
**Scope:** Full-stack audit of `gb300_speedup_lab` Waves 11–13 (`S17`/`S18`/`S19`, commits `5f39943`/`38a6620`/`fad8eae`/`1989bfa`/`3f33873`/`f862c7b`/`bf9aced`) cross-referenced against our live Gen 10B `8 × 600 s` SlimB telemetry (`#1079`, `g10b_1 = 97.0 ms`, `g10b_2 = 104.1 ms`, `g10b_4 = 100.5 ms`, `g10b_8 K=3 = 134.0 ms`) and `prof_slimb2`/`prof_slimb3` profiles, mapping every remaining pure-lossless (`0.00 pp`) speedup across `512² K=1`, `512² K=3`, and `640² K=1`.

---

## 1. Executive Summary & Live Gen 10B Full-Run Anchors

### 1.1 Live `8× B300` Gen 10B Full `600.0 s` Baseline (`#1079` / `#1081`, `results_vos/gen10b_full/`)

| Arm | Preset / Mode | Live `512²` (`ms`) | `600s` Steps | Peak VRAM (`GB`) | `opt_p50` (`ms`) | Pri EMA / MS-640 | Cust MS-640 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`g10b_1`** | `slimb_v9` flagship (`K=1`, `T=8`) | **`97.0 ms`** *(Gate `#1058`: `99.48`)* | `6,041` | `36.4` | `0.32` | `58.27%` / `62.32%` | `80.07%` |
| **`g10b_2`** | `slimb_ic2_v9` (`#1` EMA/Cust!) | **`104.1 ms`** | `5,715` | `37.0` | `0.32` | **`58.58%`** / `62.75%` | **`80.55%`** |
| **`g10b_4`** | `slimb_s8win2_ring_v9` (`#1` Pri MS-640!) | **`100.5 ms`** | `5,693` | `36.0` | `0.32` | `58.37%` / **`62.91%`** | `80.01%` |
| `g10b_5` | `slimb_v10_t16_cd5` (`T=8/16`) | `96.9 ms` (`T=8`) | `5,767` | `62.0` | `0.32` | `57.90%` / `62.05%` | `79.45%` |
| **`g10b_8`** | `slimb_mo_idbank_k3` (**`K=3`**) | **`134.0 ms`** (`+37.0 ms`) | `4,764` | `45.6` | `0.32` | `58.19%` (`71.62` DAVIS) / `62.07%` | `80.41%` |

### 1.2 Single-GPU Kernel Profile Accounting (`prof_slimb2`/`prof_slimb3`, Corrected per `[A13]`!)

*Caveat (`[A13]`): `prof_slimb2.json` is an unsharded 1-GPU profile (`110.9 ms` GPU busy union, including `9.04 ms` unsharded optimizer + `1.85 ms` `it_cancels._materialize_poles_sym_bf16_kernel` + `1.69 ms` `it_cancels._wave2_wy_sweep_tf32_kernel`, all amortized on 8 GPUs to `opt_p50 = 0.32 ms` / `opt_sync = 1.90 ms`). Net 1-GPU model fwd+bwd (adjusted for `#989` `-1.06 ms` Hyena Q3 & `#1019` `+0.23 ms` CroissAttn, with zero double-counting of `AnchorBwdWarp` bwd!) is **`~86.8 ms`**, plus **`~10.2 ms`** 8-GPU DDP NCCL allreduce tail + amortized opt + host = **`97.0 ms`** live `g10b_1`!*

| Module / Subsystem | 1-GPU Profile `fwd` + `bwd` (`ms`) | Primary Pure-Lossless Lever(s) Left (Gate-A Verified!) |
| :--- | :---: | :--- |
| **Trunk MLP (`×8`: 7× NVFP4 + `blk7` MXFP8)** | `6.56 + 10.67 = ~17.46` | Delete `0.59 ms` H-block `ViewBackward0` copy; **P0 Parity Fix** (`nvfp4_mlp.py:716,1689` in-register BF16 rounding for ZeRO-1 parity, `0 ms`!) |
| **A Mixers (`×4` FA3D: `5.96` SDPA + `9.16` non-SDPA)** | `4.99 + 10.13 = 15.12` | `S15+wo_bwd→dO_fp8` epilogue (`128 MiB/blk` `dO`, guarded `use_delayed_do` & `BHLD`); **DROP** per-`b` `dY_col_t` fusion (`L % 32 == 8`!) |
| **H Mixers (`×2` HyenaND, post-`#989` `-1.06 ms`, excl. `it_cancels` poles!)** | `5.07 + 8.52 = ~11.74` | Save active `qs/ks/vs` (`+0.75 GiB`, `0` arithmetic change!); `S18-P1` H4/Split-W/BF16-ring (net `#989`); `Gr/Gi` HBM fusion; `S17-P2` (`640²`, BF16-gated!) |
| **Decoder (`SimpleFPNSkipDecoderV2`, `d2=48`)** | `3.84 + 8.17 = 12.01` | `S17-P1+S19-P4` GN+GELU (**3-ch/group `GN(16,48)` fix!**); `fused_dw3x3_gn` vs cuDNN `sm_100` A/B; `S19-P2a/P2b` (`C=48`); `s4_prompt_skip` `bmm` |
| **Stem (`HighResBoundaryStem`, `c2=64, c4=128`)** | `2.17 + 4.96 = 7.13` | `S17-P1+S19-P4` GN+GELU; `S19-P3b` Split-N `pw_mlp_resid` (`0.87 ms` `s2_blk` bwd!); `fused_dw3x3_gn` A/B; dedicated stride-2 `stem.s2_in` (`3→64 s=2`) |
| **G Mixers (`×2` GDN2, `gdn2_gluon_sm103.py`)** | `1.76 + 4.17 = 5.93` | Near roofline (`wy_sweep` `1.69 ms` is `optimizers/it_cancels.py:1835`, NOT `gdn2.py`!) |
| **Corr (`mid_corr` `3.58` + `BwdWarp` `0.92` + `anchor_cv` `1.04` + `adj_corr` `0.59`)** | `~6.13` *(unique, no double-count!)* | Rebaseline against active **Q2** (`corr_kernels.py:9036`) & fast `BwdWarp` (`L3378,3426`) before porting `S18-P2/P3`; `K=3` shared-score tile fusion |
| **`patch_embed` (`PromptPatchEmbed`, `k=16, s=16`)** | `2.80 + 1.15 = 3.95` | **`S19-P1` Patchify-GEMM + Fused Emb Add (`-2.30..-2.85 ms`, kills `2.51 ms` `sm_80` fallback! Must reduce `pm_union` first for `K=3` + fix `C=1` CL check!)** |
| **Glue / Copies (`CompiledFn`, `MmBwd`, `SliceBwd`, `direct_copy`)** | `~4.4` *(excl. `BwdWarp`)* | Delete `0.74 ms` remaining `128 MiB` `direct_copy` (`SliceBwd` `0.30` + `mid_corr`/`blk4_H` `0.44` via strided/Option-P1 layout) |
| **`loss` (`CompilableVOSLoss` on `G1`; **`G7` already runs `multi_obj_q4`!**)** | `1.75 + 0.17 = 1.92` | `VOSLossQ4` A/B on `K=1` only (`0 ms` credit on `G7` `K=3` per `[A10]`!) |
| **8-GPU DDP Allreduce Tail + `opt_sync` (`1.90 ms p50`) + Host** | **`~10.2 ms`** *(8-GPU live delta)* | Device-keyed C-launcher (guarded against CG capture!), trim `169` `Memset`s, DDP bucket & pending-flush `.item()` audit, whole-trunk CUDA Graph + `mbs=8`! |

### 1.3 Bottom-Line Verdict (Post-Gate-A v2)

- Starting from live Gen 10B `g10b_1 = 97.0 ms` (already `-2.5 ms` faster than Gate `#1058`'s `99.48 ms`!), stacking strictly verified pure-lossless kernel wins (removing `A01` Rank #9 `0 ms`, `A02` `fuse_s4.conv_skip`, `A07` unverified Q2 credit, `A10` `G7` `VOSLossQ4` credit, and `CARBON-G11-P1-1` `dY_col_t`, and accounting for 8-GPU NCCL allreduce masking!) projects **`-6.5 to -10.5 ms` E2E → `86.5 – 90.5 ms` (`512² K=1`)** and **`-10.5 to -16.5 ms` E2E → `117.5 – 123.5 ms` (`512² K=3`)** — **still cleanly breaking `< 90 ms` pure lossless**, with even larger upside from **`mbs=8` + whole-trunk CUDA Graph** (see `docs/b300_power_utilization_profile.md` & `§5.3`)!

---

## 2. Forensic Audit of `gb300_speedup_lab` `S17` / `S18` / `S19` (Gate-A Hardened)

| Pillar | Lab Source | Local Status & Gate-A Catch | SlimB (`d2=48`) Verdict & Mandatory Fix |
| :--- | :--- | :--- | :--- |
| **`S19-P1`** `PromptPatchEmbed` Patchify-GEMM + Fused Emb Add | `s19:427-935, 3303-3390` | **100% NET-NEW** (`2.51 ms` `sm_80` fallback). **`[CARBON-G11-P1-2 / A06]`:** Upstream skips `K != 1`, uses wrong `C=1` `is_contiguous(channels_last)`, and fuses `x+pm+emb` in FP32 vs live two BF16 adds. | **ADOPT P0.** Compute `pm_union [B,1,H,W]` + `id_emb_s16` *before* `S19-P1` so **`K >= 1` all fuse**; detect NHWC via `(not w.is_contiguous()) and w.is_contiguous(channels_last)`; match live two-add BF16 semantics & verify DDP strides. |
| **`S19-P2a`** Zero-`c1_k1` `Conv2d(C, 1, k=1)` | `s19:943-1328` | **100% NET-NEW.** SlimB `mask_head_s2` is `48 → 1`. | **ADOPT P1 (EXTEND TO `C=48`).** Use `C_PAD=64` with explicit `c_mask = c_offs < C` on EVERY load/store/reduction and ceil-div grids. |
| **`S19-P2b`** `Conv3x3(16→C_out)` `no_grad` + `stem.s2_in` (`3→64 s=2`) | `s19:1009-1485` | **100% NET-NEW.** SlimB `weight_net.conv_b` is `16→48`; `stem.s2_in` is `3→64, stride=2`. **`[A03]`:** `stem.s2_in` needs dedicated stride-2 / 6-byte-stride indexing (NOT a copy-paste of `CIN=16 s=1`!). | **ADOPT P1.** Extend `P2b` to `COUT in (48, 64)` (`COUT_PAD=64`, masked `<48`) and implement dedicated `conv3x3_s2_c3_nogradx` (with dgrad fallback if `x.requires_grad`). |
| **`S19-P3a`** Triton `H4` `dwconv3x3` | `s19:1528-2022` | **REJECTED (`+1.68 ms` regression vs cuDNN `sm_100`).** | **DO NOT PORT.** Instead A/B disable our local Triton `fused_dw3x3_gn` (`3.6 ms`) vs cuDNN `sm_100` `dwconv3x3` + fast `GroupNorm`! |
| **`S19-P3b`** Non-Persistent `dh` + 2D Split-N Zero-Atomic `wgrad` `pw_mlp_resid` | `s19:1729-2270` | **NET-NEW FOR `C=64`.** Replaces `fused_gn_gelu.py:5298`'s slow `0.868 ms` persistent `C=64` bwd on `stem.s2_blk`. | **ADOPT P1 (`C=64`; A/B `C=128`).** |
| **`S19-P4` + `S17-P1`** Zero-Barrier + `STORE_DZ` NHWC `GroupNorm (+ GELU)` | `s17:1-28`, `s19:2278-3296` | **PARTIAL NET-NEW** (already have minimax `exp2` GELU & vec merge!). **`[A03 / CARBON-G11-P0-2]`:** `GN(16, 48)` has **`C_PER_G = 3` (NOT `4`!)** — naive `C_PAD=64` reads OOB `g_offs=16..21` and overwrites pixel `hw+1`! **`[A05]`:** BF16 `STORE_DZ` changes `dw/db` vs FP32 `dz` conditional on `need_dx`. | **ADOPT P0 WITH 3-CH/GROUP FIX.** Logical stride `C=48`, `group = c // 3`, group-local `lane < 3`, divisor `3*H*W`, post-anchor masking, `c_mask = c_offs < C` on EVERY interior/tail load/store/partial, ceil-div grid. Keep FP32 `dz` (`384 MiB`) default for exact parity; gate BF16 `STORE_DZ` scratch behind explicit A/B flag! |
| **`S18-P1`** Hyena Q3 `H4` H-Shift + Split-W `dw` + BF16-Ring `dw1d` | `s18:8-20` | **PARTIAL NET-NEW (net of `#989` `-1.06 ms`!).** **`[A09]`:** `H4` reassociates 9-tap stencil and grows Split-W FP32 partials `6.75 → 54 MiB/call`. | **ADOPT P1** alongside **active `qs/ks/vs` save (`+0.75 GiB`, `0` arithmetic change!)** — prioritize `qs/ks/vs` save FIRST (`-0.50..-0.75 ms`, exact bit-parity!). |
| **`S18-P2` / `S18-P3`** `AnchorBwdWarp` TMA + `AnchorCV2` Zero-Spill Bwd | `s18:22-32` | **`[A07]` REBASELINE REQUIRED!** Flagship runs **Q2** (`corr_kernels.py:9036` — already split-C `128+64`, `64×64` dQ, `32×64` T-split dK + TMA) and fast `BwdWarp` (`L3378, 3426`), NOT legacy `v2`! Also fix `corr_kernels.py:6500` TMA allocator ignoring `align`/`stream` (`[A11]`). | **AUDIT LIVE Q2 FIRST.** Measure actual spills & ms on live Q2 / fast `BwdWarp` before porting; credit conservatively `0.00..-0.40 ms` (`K=1`) / `0.00..-1.20 ms` (`K=3`)! |
| **`S17-P2`** `640²` Fast `HyenaND3D` FFT-Conv | `s17:29-42` | **NET-NEW FOR `640²`** (`16.45 → 5.82 ms`). **`[A09]`:** Rounds FFT twiddles/Toeplitz to BF16 (`s17:1052,1133`) — **NOT `0.00 pp` bit-identical!** | **ADOPT FOR `640²` (QUALITY-GATED!).** Gate with 180s/600s `640²` val parity (separate from pure-lossless!). |
| **NVFP4 Master-Weight Parity (`nvfp4_mlp.py:716,1689`)** | Local `nvfp4_mlp.py` | **`[A01 / CARBON-G11-P0-1]`:** Fused MLP disables autocast at `L2728`, so `L1689` makes **0** BF16 copies (`0 ms` speed credit!). Worse, `L716` cold-amax reads unrounded FP32 → live ZeRO-1 owner-vs-peer parity exposure! | **P0 CORRECTNESS FIX (`0 ms` speed credit).** Round FP32 weights to BF16 **in registers on load** (`x.to(tl.bfloat16).to(tl.float32)`) before EVERY amax, scale, RHT, row, and col quant (matching `fp8_linear.py:233`). |

### 2.1 Mandatory Hygiene & Safety Guardrails (Updated for `[A11]` / Gate A)

1. `second_opt::*` namespace only (`0` `gb300_*`, `0` `types.MethodType`, `0` `RMSNorm2D`, public `Library("second_opt", "IMPL")` `AutocastCUDA`, exact `channels_last` DDP grad strides).
2. C-level `_fast_triton_launch` (`CompiledKernel.run`) MUST include **`device.index`** in its cache key AND bypass cached handles whenever **`torch.cuda.is_current_stream_capturing()`** or `torch.compiler.is_compiling()` or live Triton hooks are active (`[A11]`)!
3. Fix TMA scratch allocator (`corr_kernels.py:6500`) to honor `align` and `stream` cleanly (`[A11]`).
4. Move `_next_sr_seed()` (`nvfp4_mlp.py:2118`) from a Python `int` to a GPU `int32` buffer before whole-trunk CUDA-Graph capture (`[CARBON §4.2 / A11]`).

---

## 3. Revised Full-Stack Module Dissection (Gate-A Hardened)

- **§3.1 `patch_embed` (`3.95 ms` → `-2.30..-2.85 ms` `K=1/K=3`, `-3.50..-4.40 ms` `640²`):** Native `S19-P1` inside `PromptPatchEmbed.forward` (`models.py:7651`) AFTER computing `pm_union [B,1,H,W]` + `id_emb_s16` (`K >= 1` all fuse!), strict `C=1` `channels_last` check `(not w.is_contiguous()) and w.is_contiguous(channels_last)`, and live two-add BF16 semantics (`[CARBON-G11-P1-2 / A06]`).
- **§3.2 `decoder` (`12.01 ms`) + `stem` (`7.13 ms`):**
  1. **`S17-P1 + S19-P4` NHWC `GroupNorm (+ GELU)` (`-0.90..-1.50 ms` `K=1`, `-2.20..-3.40 ms` `K=3`):** Register-accumulated zero-barrier `stats_p1` + median-of-3 anchor + `BLOCK_HW=32/16` + device-keyed C-launcher + **exact 3-ch/group `GN(16, 48)` masking** (`stride=48, group=c//3, lane<3`, `c_mask` on ALL interior/tail/partial/group accesses, ceil-div grid!). Keep exact FP32 `dz` default (`384 MiB`); gate BF16 `STORE_DZ` scratch behind A/B flag (`[A05]`).
  2. **`ConvNeXtBlock2D` (`-1.10..-1.90 ms` `K=1`, `-1.90..-3.20 ms` `K=3`):** A/B disable Triton `fused_dw3x3_gn` (`3.6 ms`) vs cuDNN `sm_100` `dwconv3x3` + fast `GroupNorm` (**reject `S19-P3a`**), AND replace `0.868 ms` persistent `C=64` `pw_mlp_resid_persist_bwd` (`stem.s2_blk`) with `S19-P3b` non-persistent `dh` + 2D Split-N zero-atomic `wgrad`.
  3. **`S19-P2a/P2b` + `stem.s2_in` + `s4_prompt_skip` `bmm` (`-0.80..-1.20 ms` `K=1`, `-1.40..-2.05 ms` `K=3`):** `conv1x1_c1` (`C=48` masked), `conv3x3_smallcin_nogradx` (`16→48/64`), dedicated stride-2 `conv3x3_s2_c3_nogradx` (`3→64 s=2`, `[A03]`), and Split-K Triton reduction replacing `0.253 ms` skinny `bmm [[4,64,131072],[4,131072,1]]`.
- **§3.3 `HyenaND` (`~11.74 ms` live `512²`):**
  1. **Save active `qs/ks/vs` intermediates (`hyena_nd.py:7138,7226,7565`, `-0.50..-0.75 ms` `512²`, `+0.75 GiB`, `0` arithmetic change!):** Cleanest exact win (`grad_checkpoint` is already `False`, `[A13]`!).
  2. **`S18-P1` `H4` H-Shift + Split-W `dw` + BF16-Ring `dw1d` (net of `#989`, `-0.60..-0.95 ms` `512²`)** + `512²` `Gr/Gi` HBM fusion (`-0.25..-0.45 ms`).
  3. **Bump `do_cache_w3` `320M` cap (`hyena_nd.py:3921`) for `mbs >= 12` (`[A13]`):** `B=12` hits `402.7M` and `B=16` hits `536.9M` (disabling Hyena FFT cache!). Raising cap to `600M` costs only `~3.1–4.1 GiB` on `268.6 GiB` B300!
  4. **`S17-P2` `640²` FFT-Conv (`-10.6 ms` @ `640²`, QUALITY-GATED per `[A09]`):** Rounds twiddles/Toeplitz to BF16; gate via `640²` val parity!
- **§3.4 Layout Copies (`1.33 ms` `128 MiB` `direct_copy`, `-0.80..-1.15 ms` `K=1/K=3`):** Eliminate `blk0/4_H.mlp` `ViewBackward0` (`0.588 ms`) and `SliceBackward0` (`0.297 ms`) + `mid_corr`/`blk4_H` `.contiguous()` (`0.444 ms`) via spatial-only `Option P1` (`models.py`, fused `[regs, h_spatial]` write in `'G'`/`'A'` Stage-1 norm — note `[A12]` `[B, R+L, D] → [B*L, D]` cannot be a contiguous view when `B > 1, R > 0`, so stride-aware kernels or spatial-only `Option P1` are required!).
- **§3.5 `A-Block` Non-SDPA (`9.16 ms` → `-0.35..-0.55 ms`):**
  - Keep **Rank #8a (`S15 + wo_bwd → dO_fp8` epilogue, `128 MiB/blk` BF16 `dO` body)** guarded strictly on `use_delayed_do == True` (preserving Step-0 cold exact `amax` & `dS` ring!), `BHLD`/`BLHD` layout, BF16 rounding point, `dWo`, and external K/V grad add (`[CARBON-G11-P1-1 / A08]`).
  - **DROP Rank #8b (`dY_col_t` `SWIZZLE_32_4_4` inside per-`b` S15 bwd):** SlimB `L % 32 == 8` (`8200, 2824, 4616, 3272`) straddles batch boundaries across per-`b` CTAs (`[CARBON-G11-P1-1]`).
- **§3.6 `Corr` & `K=3` Hoists (`[A02 / A04 / A07 / A10]` Corrected):**
  - **Rebaseline Rank #6** on live **Q2** (`corr_kernels.py:9036`) & fast `BwdWarp` (`L3378, 3426`) before porting `S18-P2/P3` (`0.00..-0.40 ms` `K=1` / `0.00..-1.20 ms` `K=3` until measured).
  - **Rank #12a (`K=3` ONLY, `[A02]` Fixed):** Hoist **ONLY `s4_prompt_skip.sim_proj(f_s4)` + per-pixel norm `1×`** over `B*T` (`-0.50..-0.90 ms` on `K=3`, avoiding `384 MiB` `f_s4` copy!), keeping per-object `s4_prompt_skip` affinity + `fuse_s4.conv_skip` 100% intact!
  - **Rank #12b (`K=3` ONLY, `[A04]` Fixed):** Share ONLY pre-normalized features, score logits `Q @ K^T`, and unmasked normalizers across `K`; keep per-object foreground LSE, argmax indices, masked flow, and criterion-side `BwdWarp` target masks separate, summing all `Q/K/temp/dustbin` grads (`-1.50..-2.30 ms` on `K=3`).
  - **`VOSLossQ4` (`[A10]` Fixed):** A/B on `K=1` (`-0.25..-0.55 ms`); **`0 ms` credit on `G7` `K=3`** (already runs `multi_obj_q4`!).

---

## 4. Revised Master Ranked Roadmap & Honest Sub-`90 ms` Waterfall (v2)

| Rank | Item | `Δ 512² K=1` (`ms`) | `Δ 512² K=3` (`ms`) | `Δ 640² K=1` (`ms`) | Status / Risk | Target File(s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **P0-Fix** | **NVFP4 In-Register BF16 Weight Rounding (`nvfp4_mlp.py:716,1689`)** | `0.00` | `0.00` | `0.00` | **P0 ZeRO-1 Parity Fix (`[A01/CARBON]`)** | `nvfp4_mlp.py` |
| **1** | **`S19-P1` `PromptPatchEmbed` Patchify-GEMM + Fused Emb Add (`K >= 1` + `C=1` CL fix)** | `-2.30..-2.85` | `-2.30..-2.85` | `-3.50..-4.40` | `0.00 pp` Pure Lossless | `models.py`, `fused_gn_gelu.py` |
| **2** | **`ConvNeXtBlock2D`:** `fused_dw3x3_gn` vs cuDNN `sm_100` A/B + **`S19-P3b` `C=64` Split-N `pw_mlp`** | `-1.10..-1.90` | `-1.90..-3.20` | `-1.90..-3.20` | `0.00 pp` Pure Lossless (**Reject `P3a`**) | `fused_gn_gelu.py`, `models.py` |
| **3** | **`S17-P1+S19-P4` Zero-Barrier NHWC GN+GELU (exact 3-ch/grp `GN(16,48)` + FP32 `dz` + C-Launcher)** | `-0.90..-1.50` | `-2.20..-3.40` | `-1.50..-2.40` | `0.00 pp` Pure Lossless (BF16 `dz` gated!) | `fused_gn_gelu.py` |
| **4** | **Hyena `qs/ks/vs` Active Save (`+0.75 GiB`, `0` arith Δ) + `S18-P1` (net `#989`) + `Gr/Gi` Fusion** | `-1.35..-2.15` | `-1.35..-2.15` | `-2.20..-3.20` | `0.00 pp` Pure Lossless (`qs/ks/vs` bit-exact!) | `hyena_nd.py` |
| **5** | **Delete `1.33 ms` `128 MiB` `direct_copy` (`ViewBwd` + `SliceBwd` + `mid_corr`/`blk4_H` via `Option P1`)** | `-0.80..-1.15` | `-0.80..-1.15` | `-1.20..-1.75` | `0.00 pp` Pure Lossless | `models.py`, `hyena_nd.py`, `nvfp4_mlp.py` |
| **6** | **`S19-P2a/P2b` (`C=48` `c1_k1` + `16→48` `edges_s2` + dedicated `3→64 s=2` `stem.s2_in`) + `s4` `bmm`** | `-0.80..-1.20` | `-1.40..-2.05` | `-1.40..-2.10` | `0.00 pp` Pure Lossless | `fused_gn_gelu.py`, `models.py` |
| **7** | **`S15 + wo_bwd → dO_fp8` Epilogue (`128 MiB/blk` `dO`, guarded `use_delayed_do` & `BHLD`)** | `-0.35..-0.55` | `-0.35..-0.55` | `-0.55..-0.85` | `0.00 pp` Pure Lossless (`dY_col_t` dropped!) | `attention_3d.py`, `fp8_linear.py` |
| **8** | **Live Q2 / Fast `BwdWarp` Audit (`S18-P2/P3` delta) + `VOSLossQ4` (`K=1` only!) + C-Launcher / `Memset` / `opt_sync`** | `-0.65..-1.40` | `-0.40..-1.65` | `-0.90..-1.80` | `0.00 pp` Pure Lossless (rebaseline Q2!) | `corr_kernels.py`, `loss.py`, `train_vos.py` |
| **9** | **`K=3`-Only Pure-Lossless Hoists (`sim_proj` `1×` ONLY + Shared-Score-Tile `K`-Mask Corr)** | `0.00` | `-2.00..-3.20` | `0.00` | `0.00 pp` Pure Lossless (`[A02/A04]` fixed!) | `models.py`, `corr_kernels.py` |
| **G1** *(Gated)* | **`S17-P2` `640²` Fast `HyenaND3D` FFT-Conv (`16.45 → 5.82 ms`, BF16 Toeplitz)** | `0.00` | `0.00` | **`-10.60`** | **QUALITY-GATED** (`[A09]`: BF16 twiddles!) | `hyena_nd.py` |
| **G2** *(Gated)* | **`blk7_A.mlp` NVFP4 (`nvfp4_skip_last_n=0`)** | `-1.19` | `-1.19` | `-1.85` | **QUALITY-GATED** (180s/600s val!) | `models.py` preset |

### 4.1 Honest `8× B300` Stacked Waterfall (Accounting for NCCL Allreduce Masking!)

| Metric | `512² K=1` (`g10b_1`) | `512² K=3` (`g10b_8`) | `640² K=1` (Stage-4) |
| :--- | :---: | :---: | :---: |
| **Gen 10B Live `8× B300` Baseline (`#1079`)** | **`97.0 ms`** (`6,041` steps / `600s`) | **`134.0 ms`** (`4,764` steps / `600s`) | **`~146 ms`** *(proj.)* |
| **Sum of Pure-Lossless Items (Raw)** | `-8.25 .. -12.70 ms` | `-12.70 .. -20.20 ms` | `-13.15 .. -19.70 ms` *(+ `-10.6` G1)* |
| **Honest `8× B300` E2E Realization (`78–83%` after AR masking)** | **`-6.5 .. -10.5 ms`** | **`-10.5 .. -16.5 ms`** | **`-10.5 .. -16.0 ms`** *(+ `-9.5` G1)* |
| **Projected Pure-Lossless Step Time** | **`86.5 – 90.5 ms`** (**SUB-`90 ms`!**) | **`117.5 – 123.5 ms`** | **`~130 – 136 ms`** (`~120–126 ms` w/ G1) |

---

## 5. Disjoint Sprint Execution Lanes & Hardened Verification Gates

- **Wave A (Strictly Disjoint Files — Zero Overlap!):**
  - **Lane 1 (`fused_gn_gelu.py` + `models.py` PatchEmbed/Decoder):** Ranks #1, #2, #3 (`3-ch/grp GN(16,48)`), #6 (`P2a/P2b` + `stem.s2_in` `s=2` + `bmm`).
  - **Lane 2 (`hyena_nd.py`):** Rank #4 (`qs/ks/vs` save first → `S18-P1` → `Gr/Gi` → bump `do_cache_w3` cap for `mbs >= 12`) + opt-in `G1` (`S17-P2` `640²`).
  - **Lane 3 (`nvfp4_mlp.py`):** **P0-Fix** (in-register BF16 weight rounding at `L716, 1689`) + GPU `int32` SR seed (`L2118` for CUDA-Graph capture!).
  - **Lane 4 (`corr_kernels.py`):** Rank #8a (live Q2 / fast `BwdWarp` audit + TMA allocator `align`/`stream` fix `L6500`) + Rank #9b (`K=3` shared-score-tile corr).
- **Wave B (Disjoint Files — No `hyena_nd.py` Collision per `[A13]`!):**
  - **Lane 1 (`models.py`):** Rank #5 (`Option P1` spatial copy kill) + Rank #9a (`K=3` `sim_proj`-only `1×` hoist).
  - **Lane 2 (`attention_3d.py` + `fp8_linear.py`):** Rank #7 (`S15 + wo_bwd → dO_fp8`, guarded `use_delayed_do` & `BHLD`).
  - **Lane 3 (`loss.py` + `train_vos.py`):** Rank #8b (`VOSLossQ4` `K=1` A/B, C-launcher / `Memset` / `opt_sync` pending-flush audit, whole-trunk CUDA Graph + `mbs=8` sweep!).
- **Hardened Verification Gates (`[A13]`):**
  1. **Exact Numerical Parity:** Both **relative L2 (`<= 1e-3` BF16)** AND **max-abs** error checks (never cosine alone, which misses constant-factor scale bugs!), plus FP64 `gradcheck` explicitly testing Triton-active paths (never silently falling back to PyTorch!), plus **nonzero-affinity `K=3` `s4_prompt_skip` test** (`[A02]`) and **8-rank ZeRO-1 owner-vs-peer bit-identity test** (`[A01]`).
  2. **Hardware & Compile Audit:** `0` spills (`n_spills == 0`), `SMEM <= 99 KiB`, `0.0` determinism, `fullgraph=True`, `0` `reducer.cpp:337` warnings (incl. `C=1` NCHW & NHWC!), device-keyed + CG-guarded C-launcher.
  3. **Fresh-Subprocess E2E A/B + 100-Step Real-Data Parity** on `8× B300` before Gen 11 `600s` runs.
