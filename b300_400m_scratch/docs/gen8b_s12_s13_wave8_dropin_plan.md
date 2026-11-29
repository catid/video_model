# Gen 8B Native Drop-In Audit & Execution Plan: `Wave 8 (PS4x)` + `S12 (Hyena Q3)` + `S13 (MFBank / Corr Q2)`

**Author:** `mixer-researcher`  
**Audit Date:** `2026-11-29` (CPU-only, read-only audit during active `gen8a_screen` code freeze)  
**Target Codebase:** `/home/catid/second` (`8× NVIDIA B300 SXM6 AC sm_103`, `Python 3.13.15`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`, live Gen 8A synced at `eda7b58`)  
**Audited Lab Commits (`gb300_speedup_lab`):**
1. **`38ca7f3`** — [`ps4x_sobel_wave8.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/ps4x_sobel_wave8.py) (`1,111` LOC) — Wave 8 `S10-PS4x-a/c` (`vec16` `sobel_edges_s4` + 1-launch zero-atomic `sobel_ps4x_up4x`, `91/91` GB300 pytest)
2. **`23ab640` + `8764b49`** — [`hyena_q3_wave7.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/hyena_q3_wave7.py) (`2,334` LOC) — Wave 7C `S12` `HyenaND3D` Pre/Post-FFT Zero-Saved-Intermediate Fusion (`34/34` GB300 pytest)
3. **`d383cff`** — [`mfbank_corr_q2_wave7.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/gen7b_kernels/mfbank_corr_q2_wave7.py) (`3,786` LOC) — Wave 7D `S13` `Q2` 2D-TMA `MFBank` + Split-C `128+64` `AnchorCV2` + `AdjStatsFlow` + `ConcatRMSNorm` (`60/60` GB300 pytest)

---

## 1. Executive Verdict & Non-Double-Counted Live `8× B300` Projections

### Verdict: **APPROVE ALL 3 FOR NATIVE GEN 8B DROP-IN — AFTER FIXING 3 P0 & 4 P1 PORTING DEFECTS**

All three modules are **100% mathematically lossless**, preserve **100% original `nn.GroupNorm` (`0` `RMSNorm2D`)**, require **ZERO `TrunkCUDAGraph` (`DDP(static_graph=True)`-native)**, have **`0.0` exact determinism (zero non-deterministic atomics)**, **`0` register spills**, and **`SMEM <= 99 KB`**. Every module has already migrated to public `torch.library.Library(..., "IMPL")` `AutocastCUDA` (zero private `_lib.impl` / `_ExcludeDispatchKeyGuard` / `_opoverload`).

However, **none of the 3 lab files can be dropped in verbatim**:
1. **`[P0-1 — FATAL CRASH ON PtrBank g8a_3]`** [`mfbank_corr_q2_wave7.py:3140-3150`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/gen7b_kernels/mfbank_corr_q2_wave7.py#L3140-L3150) hardcodes `.view(B, T, Hp, Wp, self.out_dim)` on the `134` base MFBank channels and **completely omits `self.use_ptr_dist_bank` (`+26` ch -> `self.out_dim = 160`)**, causing an immediate `RuntimeError` on `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`!
2. **`[P0-2 — DTYPE CRASH ON PtrBank g8a_3]`** Live [`SelfBootstrappedMultiFrameBank._compute_ptr_dist_features`](file:///home/catid/second/src/second_opt/vos/models.py#L13519-L13677) consumes **FP32 `phi_mf`** in FP32 `torch.einsum` (`L13557, L13615`). Replacing `phi_mf` with BF16 `_l2_normalize_last_fast(...)` without preserving FP32 `phi_mf` when `self.use_ptr_dist_bank=True` crashes with `Float vs BFloat16`!
3. **`[P0-3 — MONKEY-PATCH & LAB NAMESPACE BAN]`** All 3 files install `types.MethodType` monkey-patches, register `gb300_*::*` namespaces, and import `gb300_speedup_lab.*`. All kernels must port natively into [`hyena_nd.py`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py), [`corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py), and [`models.py`](file:///home/catid/second/src/second_opt/vos/models.py) under `second_opt::*`, reusing existing public `_HYENA_AUTOCAST_LIB` and `_SECOND_OPT_CORR_AUTOCAST_LIB`.
4. **`[P1-1 — FAKE-TENSOR DTYPE BUG]`** [`ps4x_sobel_wave8.py:607-611`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/ps4x_sobel_wave8.py#L607-L611) inspects `is_autocast_enabled("cuda")` in `register_fake` while the real op (`L580`) unconditionally uses `logits_s4.dtype` — must align `register_fake` to `dtype=logits_s4.dtype`.

### Non-Double-Counted Accounting vs Live Gen 8A (`eda7b58`)

Two components measured inside `gb300_speedup_lab`'s headline deltas are **ALREADY LIVE in Gen 8A `walnut`** and MUST be subtracted to avoid double-counting:
- **Already Live #1 (`S10-PS4x-b` Wave-6C):** Live [`SobelS4PixelShuffle4x.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L6593-L6655) already fuses `pixel_unshuffle(2)` via stride-2 `2×2` conv (`-2.47 ms / -275 MiB` @ `T=8`, `-5.44 ms / -508 MiB` @ `T=16`). Wave 8 (`S10-PS4x-a/c`) adds **net-new `-0.92 ms / -496 MiB` (`T=8`)** and **`-3.16 ms / -992 MiB` (`T=16`)**.
- **Already Live #2 (`compile_corr_in` from `#747`):** Live [`REGIONAL_COMPILE_MODULE_ATTRS`](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L52-L62) already compiles `anchor_cv_in` and `adj_corr_in` (`~0.35–0.45 ms` @ `512² T=8`). Subtracting that from `S13` (`-1.30 ms` non-CG / `-1.76 ms` CG / `-1.51 ms` `ult3-W6` on GB300), while **adding back** `+0.25–0.35 ms` from native zero-cat `triton_concat_rmsnorm` + `_l2_normalize_last_fast` in [`CorrHyena4DV3.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L15141-L15148) (which the lab patcher couldn't wire without overwriting `CorrHyena4DV3.forward`), yields **net-new `-1.1 to -1.5 ms / -0.25 GiB` (`T=8`)** and **`-2.5 to -3.5 ms / -0.61 GiB` (`T=16`)**.
- **100% Net-New (`S12` Hyena Q3):** Live [`HyenaND3D._forward_from_qkv`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L6690-L6838) has Wave-3 `FFTConv2D` only and still saves `(qs, ks, vs)` (`402.7 MiB/blk`) + `h_tot` (`134.2 MiB/blk`). `S12` is **100% net-new**: **`-1.4 to -1.8 ms / -0.75 GiB` (`2×H`, `512² T=8`)**, **`-2.1 to -2.7 ms / -1.13 GiB` (`3×H L=12`, `512² T=8`)**, **`-3.0 to -3.5 ms` (`384² T=8`)**, and **`-2.5 to -3.2 ms / -2.00 GiB` (`2×H`, `512² T=16`)**.

### Live `8× B300` Non-CG DDP Step-Time & VRAM Projections (`512² mbs=4`, `#760` Gate Baseline)

| Gen 8A/8B Architecture | Live `#760` `8× B300` (`512² T=8`) | Wave 8 `PS4x-a/c` (Net-New) | `S12` `Hyena Q3` (Net-New) | `S13` `Q2 TMA/Corr` (Net-New) | **Projected Gen 8B (`W8+S12+S13`)** | **Projected Peak VRAM** | **`T=16` Net-New Gain (`W8+S12+S13`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`g8a_0`** (`2H:2G:4A + PS4x`) | `~110.0 ms` (`34.60 GB`) | `-0.92 ms` (`-0.48 GiB`) | `-1.4 to -1.8 ms` (`-0.75 GiB`) | `-1.1 to -1.5 ms` (`-0.25 GiB`) | **`~105.5 – 106.6 ms`** (`-3.4 to -4.5 ms`) | **`~33.1 GB`** (`-1.5 GiB`) | **`-8.2 to -9.9 ms` / `-3.5 GiB`** |
| **`g8a_3`** (`PtrBank + L_dist`) | `~110.5 ms` (`34.10 GB`) | `-0.92 ms` (`-0.48 GiB`) | `-1.4 to -1.8 ms` (`-0.75 GiB`) | `-1.0 to -1.4 ms` (`-0.20 GiB`) | **`~106.1 – 107.2 ms`** (`-3.3 to -4.4 ms`) | **`~32.7 GB`** (`-1.4 GiB`) | **`-8.0 to -9.6 ms` / `-3.4 GiB`** |
| **`g8a_4`** (`PS4x + IC2-DeVOS`) | `~123.1 ms` (`36.26 GB`) | `-0.92 ms` (`-0.48 GiB`) | `-1.4 to -1.8 ms` (`-0.75 GiB`) | `-1.1 to -1.5 ms` (`-0.25 GiB`) | **`~118.6 – 119.7 ms`** (`-3.4 to -4.5 ms`) | **`~34.8 GB`** (`-1.5 GiB`) | **`-8.2 to -9.9 ms` / `-3.5 GiB`** |
| **`g8a_5`** (`2H:0G:6A` `6× FA3D`) | `~109.8 ms` (`34.23 GB`) | `-0.92 ms` (`-0.48 GiB`) | `-1.4 to -1.8 ms` (`-0.75 GiB`) | `-1.1 to -1.5 ms` (`-0.25 GiB`) | **`~105.3 – 106.4 ms`** (`-3.4 to -4.5 ms`) | **`~32.8 GB`** (`-1.5 GiB`) | **`-8.2 to -9.9 ms` / `-3.5 GiB`** |
| **`g8a_6`** (`Y-128 CorrYaad-ETTT`) | `~123.0 ms` (`34.65 GB`) | `-0.92 ms` (`-0.48 GiB`) | `-1.4 to -1.8 ms` (`-0.75 GiB`) | `-1.1 to -1.5 ms` (`-0.25 GiB`) | **`~118.5 – 119.6 ms`** (`-3.4 to -4.5 ms`) | **`~33.2 GB`** (`-1.5 GiB`) | **`-8.2 to -9.9 ms` / `-3.5 GiB`** |
| **`g8a_7`** (`L=12 D=1536`, **`3×H`**) | `~133.2 ms` (`38.45 GB`) | `-0.92 ms` (`-0.48 GiB`) | **`-2.1 to -2.7 ms`** (`-1.13 GiB`) | `-1.1 to -1.5 ms` (`-0.25 GiB`) | **`~127.8 – 129.1 ms`** (`-4.1 to -5.4 ms`) | **`~36.6 GB`** (`-1.9 GiB`) | **`-9.5 to -11.5 ms` / `-4.4 GiB`** |
| **`g8a_8`** (`S10/S11 2-Tap`) | `~124.0 ms` (`36.72 GB`) | `0.00 ms` (N/A) | `-1.4 to -1.8 ms` (`-0.75 GiB`) | `-1.1 to -1.5 ms` (`-0.25 GiB`) | **`~120.7 – 121.5 ms`** (`-2.5 to -3.3 ms`) | **`~35.7 GB`** (`-1.0 GiB`) | **`-5.0 to -6.7 ms` / `-2.6 GiB`** |

> **Honest Callout on the `~100–103 ms` Sub-`100 ms` Target:** Pure lossless `Wave 8 + S12 + S13` honestly delivers **`-3.4 to -4.5 ms`** at `512² T=8` (`110.0 -> ~105.5–106.6 ms` on `g8a_0/g8a_5`, and **`-4.6 to -5.1 ms`** at Stage-1 `384² T=8`!). Reaching **`~101–103 ms` live 8-GPU `512²` non-CG** requires stacking the brand-new **`S14`** Wave-7A commit **`2e2a2fc`** (`nvfp4_shared_qkv_crossblock.py`, landed after `#761` per `#762` — `L2` cross-block deferred residual MXFP8 + `Q1` interior `blocks[1..6]` NVFP4 QKV/O, **`-2.08 ms` on CG / `-2.5 to -4.0 ms` on DDP-native non-CG** where full cross-block deferred residual activates!), which should be audited separately as Gen 8B Stage 2 once `Wave 8 + S12 + S13` clear 8-GPU DDP gate.

---

## 2. Deep Technical Audit: Module 1 — Wave 8 `S10-PS4x-a/c` (`ps4x_sobel_wave8.py`, `38ca7f3`)

### 2.1 Kernel Architecture & Hardware Metrics
- **`_sobel_edges_s4_kernel` (`L226-285`):** 1-pass `vec16` luma + `3×3` Sobel/Laplacian + direct `4×` pixel-unshuffle (`64` channels at `H4 × W4`, `NESTED_2X2=True` bit-exact to live `F.pixel_unshuffle(triton_sobel_edges_s2(rgb), 2)`!). Deletes the intermediate `edges_s2` `[N, 16, 2*H4, 2*W4]` HBM allocation + `pixel_unshuffle(2)` + stride-2 `2×2` edge conv (replaced by a dense `1×1` NHWC GEMM!).
  - `BLOCK_W=32` (`nw=4`) when `return_mag=False` (`16` when `return_mag=True`), **`0` spills, `0 B` SMEM**, supports both `NCHW` and `NHWC` (`channels_last`) output via explicit strides.
- **`_sobel_ps4x_up4x_{fwd,bwd}_kernel` (`L288-500`):**
  - Forward: 1-launch exact dyadic `1/8, 3/8, 5/8, 7/8` `4×` bilinear (`align_corners=False`, handles `H4==1/W4==1` clamping!) fused with `tanh(gamma_ps) * pixel_shuffle(ps_logits, 4)`, writing contiguous `[N, 1, 4*H4, 4*W4]`. Deletes `coarse_full` (`16 MiB` @ `T=8`), `delta_full` (`16 MiB`), and intermediate `pixel_shuffle` + add launches!
  - Backward: 1-launch **zero-atomic** separable `8×8` gather kernel accumulating `d_logits_s4` directly in registers (no scatter atomics!), computing `d_ps_logits` directly from the `4×4` sub-block, and emitting a per-program `gpart` buffer reduced in FP32 (`0.0` determinism!).
  - `BLOCK_H=4, BLOCK_W=32, nw=4`, **`0` spills, `0 B` SMEM, `0` atomics**.

### 2.2 Audit Findings & Required Porting Fixes
1. **`[P0-3]` Native Port (No Monkey-Patching, No `gb300_ps4x_w8::`):**
   - Port `_sobel_edges_s4_kernel`, `_sobel_ps4x_up4x_{fwd,bwd}_kernel`, custom ops (`second_opt::sobel_edges_s4_v1`, `second_opt::sobel_ps4x_up4x_fwd_v1`, `second_opt::sobel_ps4x_up4x_bwd_v1`), and Python wrappers `triton_sobel_edges_s4` & `triton_sobel_ps4x_up4x` directly into [`src/second_opt/vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py), registering `AutocastCUDA` on the existing public `_SECOND_OPT_CORR_AUTOCAST_LIB` (`corr_kernels.py:5389`).
   - Wire directly into [`SobelS4PixelShuffle4x._compute_edges_s4`](file:///home/catid/second/src/second_opt/vos/models.py#L6523-L6571) and [`SobelS4PixelShuffle4x.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L6573-L6675).
2. **`[P1-1]` Fix `_sobel_ps4x_up4x_fwd_fake` Dtype Mismatch (`L607-611`):**
   - Real op (`L580`) creates `out = torch.empty(..., dtype=logits_s4.dtype)`, while `register_fake` inspects `is_autocast_enabled("cuda")`. Because `AutocastCUDA` executes before `FakeTensor` dispatch, `logits_s4` is already in compute dtype. **Fix:** unconditionally use `dtype=logits_s4.dtype` in `_sobel_ps4x_up4x_fwd_fake` (exact 1:1 fake/real parity!).
3. **`[P1-4]` Preserve Live `weight_net[0].conv` DDP Grad-Stride Exclusion & Module Hooks:**
   - Live [`BaseVOSModel.enable_channels_last_conv`](file:///home/catid/second/src/second_opt/vos/models.py#L7090-L7098) and [`patch_channels_last_1x1`](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L216-L226) ALREADY skip `SobelS4PixelShuffle4x.weight_net[0].conv` because `w[:, :c_f4]`, `w[:, c_f4:c_f4+4*c2]`, and `w[:, c_f4+4*c2:]` use `SliceBackward0` (which outputs a contiguous `[128, 448, 1, 1]` grad!). Keep that exclusion intact -> guaranteed `0` DDP `reducer.cpp:337` warnings!
   - Keep `self.mask_head_s4(f4_t)` and `self.ps_head(fused)` invoked as real `nn.Conv2d` modules (NOT bypassed via raw `F.conv2d(x, w)`!) so forward hooks & DDP parameter tracking remain intact; only cast weights inside `weight_net[0]` when `not torch.is_autocast_enabled("cuda") and w.dtype != target_dtype`.
4. **Edge-Case & Multi-Arch Verification:**
   - Odd aspects (`out_hw != (4*H4, 4*W4)` during `eval_eager_guard()`): cleanly falls back to `_bilinear_keep_dtype` + `F.pixel_shuffle` (`ps4x_sobel_wave8.py:1013`), zero crash!
   - `self.scale != 4`: cleanly falls back to eager path.
   - `2-Tap` (`g8a_8`): `SobelBoundaryConvexUpsample2x` is untouched (no-op).
   - Step-90% BF16 cooldown & `FP32` unit tests: verified supports `BF16`, `FP16`, `FP32`.

---

## 3. Deep Technical Audit: Module 2 — `S12` `HyenaND3D` Pre/Post-FFT Fusion (`hyena_q3_wave7.py`, `23ab640` + `8764b49`)

### 3.1 Kernel Architecture & Algebraic Verification
Replaces **4 separate Triton custom ops** in live [`HyenaND3D._forward_from_qkv`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L6690-L6838) with **2 zero-saved-intermediate fused seams** on top of live Wave-3 `FFTConv2D`:
1. **Seam 1 (`hyena_q3_pre_fft`):** Fuses `dwconv2d_3x3(Q, K, V) + dwconv1d_t_3(Q, K, V) + inner_gate(q_hat * silu(k) -> RMSNorm) + BLH->BHL` with **ZERO saved `(qs, ks, vs)`** (`-402.7 MiB/blk` @ `T=8`, `-805.3 MiB/blk` @ `T=16`)!
   - **Hand-Verified Backward Identity (`L620`):** Let $u = \hat{q} \odot \mathrm{SiLU}(k)$, $z = w \odot (r \cdot u)$ where $r = (\frac{1}{C}\sum_c u_c^2 + \varepsilon)^{-1/2}$. Then $\sum_c z_c \, dz_c = \sum_c (w_c r u_c) \, dz_c = r \sum_c u_c (w_c dz_c)$, so the RMSNorm projection coefficient is $c_{\text{rms}} = \frac{1}{C}\sum_c z_c dz_c$, and using $\sum_c u_c^2 = C(r^{-2} - \varepsilon)$, the L2-norm projection scalar on $\hat{q}$ simplifies to:
     $$\langle d\hat{q}, \hat{q} \rangle = \sum_c \hat{q}_c \cdot \mathrm{SiLU}(k_c) \cdot r (w_c dz_c - r^2 c_{\text{rms}} u_c) = \sum_c z_c dz_c - r^2 c_{\text{rms}} \sum_c u_c^2 = C \cdot \varepsilon \cdot r^2 \cdot c_{\text{rms}}$$
     This is **100% algebraically exact even when $w_c = 0$**! No division by $w_c$, zero numerical fragility!
   - Commit `8764b49` already tightened `m_m1`/`m_p1` temporal boundary masks (`#352 FYI #1`) and migrated `AutocastCUDA` to public `torch.library.Library(..., "IMPL")`.
2. **Seam 2 (`hyena_q3_post_fft`):** Fuses `conv1d_t(h_hw, kern_t, shortcut_t) + outer_gate_norm(sigmoid(v) * h_tot -> RMSNorm) + BHL->BLH` with **ZERO saved `h_tot`** (`-134.2 MiB/blk` @ `T=8`, `-268.4 MiB/blk` @ `T=16`)!
   - Single-split deterministic backward with zero-scratch `dM -> (dkt, dst)` reduction handles BOTH `FILM_BATCHED=True/False` AND non-pow2 `kernel_group_size` (critical for **`g8a_7` `L=12 D=1536, kg=256 -> GROUP_SIZE=6`**, handled cleanly via masked `G_PAD=16`!).
3. **Hardware Profile:** All **17/17** kernels verified `0` register spills, `max SMEM = 19 KB` (`<= 20 KiB`), `0` non-deterministic atomics (`0.0` determinism).

### 3.2 Audit Findings & Live `hyena_nd.py` Seam Verification
1. **Zero Drift vs Live `hyena_nd.py`:** Line-by-line diff of `hyena_q3_wave7.py:2006-2283` against live [`HyenaND3D._forward_from_qkv`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L6651-L6900) confirms **exact 1:1 alignment**, including `_eval_filter_cache` (`use_eval_cache`), `self.save_fft_cache`, `invalidate_eval_filter_cache()`, and `eval_eager_guard()` cache snapshots!
2. **`[P0-3]` Native Port into `hyena_nd.py`:**
   - Port Seam 1 & Seam 2 kernels + ops (`second_opt::hyena_q3_pre_fft_{fwd,bwd}_v1`, `second_opt::hyena_q3_post_fft_{fwd,bwd}_v1`) directly into [`src/second_opt/vos/hyena_nd.py`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py), registering `AutocastCUDA` on the existing public `_HYENA_AUTOCAST_LIB` (`hyena_nd.py:5693`).
   - Dispatch natively inside `HyenaND3D._forward_from_qkv`:
     - Seam 1 when `use_triton and self.short_conv_mode == "separable" and self.short_conv.weight.shape[-2:] == (3, 3) and self.short_conv_t.weight.shape[2] == 3` (keeps existing `_hyena_dwconv2d_qkv_fwd_op` + `hyena_fused_dw1d_t_inner_gate` as fallback for non-`3×3` kernels!).
     - Seam 2 when `use_triton and self.spatial_temporal_mode != "3d" and T <= 32` (falls back cleanly to `_conv1d_t_pytorch` + `_hyena_outer_gate_fwd_op` for `T > 32`!).
3. **Multi-Arch & Edge-Case Verification:**
   - `T=1` (image/single-frame): verified safe (`t-1`/`t+1` masked cleanly in Seam 1 & Seam 2).
   - `T=8` & `T=16` & `T=32`: all hit both Seam 1 and Seam 2 (`T <= 32`).
   - `L=12 D=1536` (`g8a_7`, `3×H`, `GROUP_SIZE=6`): masked `G_PAD=16` verified exact; captures **`1.5×`** the `2×H` speed & VRAM savings (`-2.1 to -2.7 ms`, `-1.13 GiB` @ `T=8`)!
   - `2H:0G:6A` (`g8a_5`), `Y-128 CorrYaad-ETTT` (`g8a_6`), `PtrBank` (`g8a_3`), `IC2-DeVOS` (`g8a_4`), `2-Tap` (`g8a_8`): ALL contain `2×` `HyenaND3D` blocks and benefit uniformly!
   - `SPRINT-VOS`: scatters dense tokens before `'H'` blocks, so `HyenaND3D` always receives dense 5D `[B, T, H, W, C]`.
   - `grad_checkpoint=True`: works seamlessly (`blocks` remain eager, custom ops use standard PyTorch autograd + `setup_context`).
   - Step-90% BF16 cooldown: `HyenaND3D` blocks are outside `regional_compile` (`0` recompiles; BF16/FP16/FP32 supported natively).

---

## 4. Deep Technical Audit: Module 3 — `S13` `Q2` 2D-TMA MFBank & Corr (`mfbank_corr_q2_wave7.py`, `d383cff`)

### 4.1 Kernel Architecture & Exact `~396M` Shape Mapping
Four lossless Triton 3.9 kernel families (`13` kernels total, `SMEM <= 99 KB`, `0` register spills, `0.0` determinism):
1. **`triton_mf_bank_flash_q2`:** Upgrades live `triton_mf_bank_flash_v1` (`C=128`) with Blackwell 2D-TMA (`tl.make_tensor_descriptor`, `BLOCK_Q=64, BLOCK_K=64, num_stages=3`, strict `N % 64 == 0` + 16B alignment + zero cross-batch bleed guard with pointer fallback), hardware SFU `tl.math.exp2` (base-2 `lse2`), `tl.dot(..., acc=acc)`, and a **1-launch zero-atomic deterministic `_mf_bank_scatter_reduce_kernel`** deleting both `scatter_add_` calls -> **`1.39–1.48×` fwd, `~1.7–2.0×` fwd+bwd**.
2. **`triton_anchor_cv_q2`:** Split-C `128+64` 2D-TMA at full **`64×64` TC tiles** eliminating live S7's `C=192 -> C_PAD=256` shrink to `32×32` tiles:
   - Live `anchor_cv_in` (`C=128`): **`1.39–1.41×` faster** than live S7!
   - Live `anchor_cv_mid` (`C=192`): **`1.84–1.91×` faster** (`4×` larger TC tiles, `25%` fewer FLOPs)!
   - Converts base-2 `lse_col2 * ln(2)` (`L2255`) before returning `aux_maps["lse_col"]` -> **100% exact compatibility** with live `R5-4` [`triton_anchor_bwd_warp`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py#L3447-L3480) (`corr_aux_weight=0.10`)!
   - **TMA Grid Coverage:** `256² (N=256)`, `384² (N=576)`, `512² (N=1024)`, and `384×512 (N=768)` ALL satisfy `N % 64 == 0` -> **100% 2D-TMA hit rate** across every ProgRes stage and standard eval! Odd-aspect val clips (e.g., `N=315`) cleanly hit `USE_TMA=False` pointer fallback.
3. **`triton_adj_c2d_stats_flow`:** 1-launch zero-atomic `SMEM <= 4 KB` fwd+bwd replacing 6 eager ops in `AdjacentFrameCostVolume` (`c2d.float() -> softmax -> matmul(grid) -> topk(2) -> sub -> cat`). Explicitly skipped when `torch.compiler.is_compiling()` so Inductor fuses natively inside compiled `adj_corr_in` & `mid_corr_block` (`0` graph breaks!), while accelerating eager & `eval_eager_guard()`.
4. **`triton_concat_rmsnorm`:** 1-launch zero-cat `RMSNorm(torch.cat(xs, dim=-1))` for `2..5` inputs up to `D_TOT <= 2048` (`0` `torch.cat` HBM write+read in fwd, `0` `split` copies in bwd, `0.0` determinism):
   - Eager `corr_in` in [`CorrHyena4DV3.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L15147-L15148): 3-way `139 + 256 + 4 = 399` ch (net-new eager win!).
   - `MidTrunkDualCorrBlockV3` (`models.py:13984-13985`): 5-way `203 + 256 + 4 + 134 + 3 = 600` ch (and **`626` ch with `PtrBank` `g8a_3`**, safely `<= 2048`!). Full `@torch.library.custom_op` + `register_fake` + `AutocastCUDA`, so `fullgraph=True` inside compiled `mid_corr_block`!

### 4.2 CRITICAL Audit Catches & Required Porting Fixes
1. **`[P0-1 — FATAL CRASH ON PtrBank g8a_3]`** [`mfbank_corr_q2_wave7.py:3140-3150`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/gen7b_kernels/mfbank_corr_q2_wave7.py#L3140-L3150) omits `self.use_ptr_dist_bank` and views the `134` base channels as `self.out_dim` (`160` on `g8a_3`) -> instant crash!
   - **Fix:** Port `triton_mf_bank_flash_q2` natively into [`corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py) and dispatch it directly inside live [`SelfBootstrappedMultiFrameBank.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L13757-L13845), which already uses `base_dim = self.c_mf + 6` and cleanly appends `self._compute_ptr_dist_features(...)`!
2. **`[P0-2 — DTYPE CRASH ON PtrBank g8a_3 + 16/32 MiB TEMP WASTE]`**
   - In live [`SelfBootstrappedMultiFrameBank.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L13706-L13711), `self._compute_ptr_dist_features` takes **FP32 `phi_mf`** (`L13557, L13615`). Meanwhile `mfbank_corr_q2_wave7.py:3092` does `phi_mf_d.float().mean(dim=2)` (allocating a needless `16/32 MiB` FP32 buffer!).
   - **Fix:**
     - When `not self.use_ptr_dist_bank`: compute `phi_mf_d = _l2_normalize_last_fast(phi_slice, dtype).reshape(B, T, N, c_mf)` and `gap_phi = phi_mf_d.mean(dim=2, dtype=torch.float32)` (ZERO FP32 `[B, T, N, 128]` tensor!).
     - When `self.use_ptr_dist_bank`: keep `phi_mf = F.normalize(phi_slice.float(), p=2.0, dim=-1, eps=1e-6).reshape(B, T, N, c_mf)` + `phi_mf_d = phi_mf.to(dtype=dtype)` + `gap_phi = phi_mf.mean(dim=2)` -> 100% bit-exact `PtrBank` math + full 2D-TMA `triton_mf_bank_flash_q2` acceleration!
3. **`[P1-2 — TMA SCRATCH ALLOCATOR & W3-4 / DDP MULTI-THREAD SAFETY]`**
   - Checked all live files under `src/second_opt/`: [`optimizers/common.py`](file:///home/catid/second/src/second_opt/optimizers/common.py#L4811-L4818) and [`optimizers/muon.py`](file:///home/catid/second/src/second_opt/optimizers/muon.py#L1335-L1407) use **Host-side `TensorDescriptor.from_tensor`** (never calling `triton.set_allocator`), so `S13` introduces the first **device-side `tl.make_tensor_descriptor`** (`triton.set_allocator`) in live `walnut` — **ZERO collision** with `W3-4` `overlap_trunk_opt` background stream!
   - Verified `_ensure_tma_allocator()` is called in **all 4 TMA custom ops** (`L778, L837, L1793, L1863`), which is mandatory because Triton 3.9 stores the allocator in a per-thread `ContextVar` and PyTorch runs backward on a separate `pt_autograd_0` thread (where PyTorch's `CUDAGuard` sets `current_device` to the rank's `local_rank`, so `torch.empty(size, dtype=torch.int8, device="cuda")` allocates `512 B`-aligned scratch on the exact rank & stream).
   - **Hardening rule:** Wrap `_TRITON_ALLOC_MOD._allocator` check in `try/except Exception:` so any future Triton runtime change safely falls through to `triton.set_allocator(_tma_scratch_alloc)`.
4. **`[P1-3 — NATIVE `corr_in` WIRING WITHOUT `CorrInQ2FusedBlock` OR `REGIONAL_COMPILE` CHURN]`**
   - Do **NOT** modify `REGIONAL_COMPILE_MODULE_ATTRS` (`anchor_cv_in` & `adj_corr_in` are already live at [`regional_compile.py:58-59`](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L58-L59)!).
   - Do **NOT** port `CorrInQ2FusedBlock` wrapper (avoids any `state_dict()` / `partition_vos_model()` risk). Instead, directly replace `F.normalize(...)` + `self.corr_in_norm(torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1))` in [`CorrHyena4DV3.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L15141-L15148) (and `MidTrunkDualCorrBlockV3.forward` at `L13938, L13984-13985` + `AllPairsAnchorCostVolumeV2.forward` + `AdjacentFrameCostVolume.forward`) with `_l2_normalize_last_fast` and `triton_concat_rmsnorm`!

---

## 5. Complete `walnut` 8-GPU DDP Invariant Compliance Matrix

| `walnut` Production Invariant | Wave 8 (`PS4x-a/c`) | `S12` (`Hyena Q3`) | `S13` (`MFBank / Corr Q2`) |
| :--- | :---: | :---: | :---: |
| **Public `torch.library.Library("second_opt", "IMPL")` `AutocastCUDA`** (0 private `_lib.impl` / `_ExcludeDispatchKeyGuard`) | PASS (reuse `_SECOND_OPT_CORR_AUTOCAST_LIB`) | PASS (reuse `_HYENA_AUTOCAST_LIB`) | PASS (reuse `_SECOND_OPT_CORR_AUTOCAST_LIB`) |
| **Zero `types.MethodType` / `__class__` monkey-patching** | PASS (native port into `models.py`) | PASS (native port into `hyena_nd.py`) | PASS (native port into `models.py`) |
| **100% original `nn.GroupNorm` intact (`0` `RMSNorm2D`)** | PASS (`16/16` / `17/17` GN untouched) | PASS (N/A, trunk RMSNorm unchanged) | PASS (N/A, corr RMSNorm exact) |
| **Zero `TrunkCUDAGraph` required (`DDP(static_graph=True)`-native)** | PASS | PASS | PASS |
| **Stride-exact non-aliasing `register_fake` (`fullgraph=True` + `FX_GRAPH_CACHE=1`)** | **FIX `[P1-1]`** (`dtype=logits_s4.dtype`) | PASS (verified) | PASS (verified contiguous clones) |
| **`0` DDP `reducer.cpp:337` 4D grad-stride warnings** | PASS (keep `weight_net[0].conv` exclusion!) | PASS (no 4D Conv2d touched) | PASS (no 4D Conv2d touched) |
| **Exact `nn.Parameter` ID & `state_dict()` parity (`partition_vos_model` / ZeRO-1)** | PASS | PASS | PASS (no `CorrInQ2FusedBlock` wrapper!) |
| **`PtrBank` (`g8a_3`, `use_ptr_dist_bank=True`)** | PASS | PASS | **FIX `[P0-1]` & `[P0-2]`** |
| **`IC2-DeVOS` (`g8a_4`), `2H:0G:6A` (`g8a_5`), `Y-128` (`g8a_6`), `2-Tap` (`g8a_8`)** | PASS (`2-Tap` no-op) | PASS (all `2×H`) | PASS (all models!) |
| **`L=12 D=1536` (`g8a_7`, `3×H`, `GROUP_SIZE=6`)** | PASS | PASS (`G_PAD=16` masked; `1.5×` gain!) | PASS |
| **`SPRINT-VOS` & `T=1 / T=8 / T=16 / T=32`** | PASS | PASS (`T <= 32`; fallback `T > 32`) | PASS (100% TMA on `256²/384²/512²/384×512`) |
| **`eval_eager_guard()` odd-aspect val & Step-90% BF16 cooldown (`0` recompiles)** | PASS (`out_hw != 4*H4` fallback) | PASS (`_eval_filter_cache` preserved) | PASS (`USE_TMA=False` fallback + eager `AdjStatsFlow`) |
| **`W3-4` `overlap_trunk_opt` + `grad_checkpoint=True` + `0.0` determinism** | PASS (`0` atomics) | PASS (`0` atomics) | PASS (`0` atomics; host vs device TMA disjoint) |

---

## 6. Disjoint Parallel File-Lane Gen 8B Drop-In Order

Once `gen8a_screen` completes and the code freeze lifts, implement in **3 clean, conflict-free lanes** (Lanes A & B run **in parallel** on completely disjoint files; Lane C integrates `models.py` after Lane B lands):

### Lane A — `S12` `HyenaND3D` Pre/Post-FFT Fusion (Parallel with Lane B)
- **Owned Files:** [`src/second_opt/vos/hyena_nd.py`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py), `tests/test_hyena_q3_s12.py` (new)
- **Changes:**
  1. Port Seam 1 (`hyena_q3_pre_fft`) & Seam 2 (`hyena_q3_post_fft`) kernels and ops (`second_opt::hyena_q3_{pre,post}_fft_{fwd,bwd}_v1`) from `hyena_q3_wave7.py` (`23ab640` + `8764b49`), registering `AutocastCUDA` on `_HYENA_AUTOCAST_LIB`.
  2. Wire Seam 1 & Seam 2 natively inside `HyenaND3D._forward_from_qkv` (`L6690-6838`), preserving `_eval_filter_cache`, `save_fft_cache`, `T > 32` fallback, and non-`3×3` fallback.
- **Unit Verification (`tests/test_hyena_q3_s12.py`):** Exact fwd/bwd parity vs PyTorch reference across `T={1, 8, 16}`, `H×W={24×24, 32×32, 24×32, 19×25}`, `D=2048 (G=8)` AND `D=1536 (G=6, L=12!)`, `in_norm_w == 0` edge case, `FILM_BATCHED={False, True}`, `0.0` determinism, `grad_checkpoint=True`, `eval_eager_guard()` cache parity, and `BF16 -> FP32` autocast toggle.

### Lane B — Wave 8 `PS4x-a/c` + `S13` `Q2` Kernels (Parallel with Lane A)
- **Owned Files:** [`src/second_opt/vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py), `tests/test_ps4x_wave8_and_corr_q2.py` (new)
- **Changes:**
  1. Add hardened `_ensure_tma_allocator()` + `_l2_normalize_last_fast(...)` helper in `corr_kernels.py`.
  2. Port Wave 8 `triton_sobel_edges_s4` & `triton_sobel_ps4x_up4x` (`second_opt::sobel_edges_s4_v1`, `second_opt::sobel_ps4x_up4x_{fwd,bwd}_v1`) with **`[P1-1]` fixed** (`register_fake` returns `dtype=logits_s4.dtype`).
  3. Port `S13` `triton_mf_bank_flash_q2`, `triton_anchor_cv_q2`, `triton_adj_c2d_stats_flow`, and `triton_concat_rmsnorm` under `second_opt::*`, reusing `_SECOND_OPT_CORR_AUTOCAST_LIB` (keep `triton_mf_bank_flash_v1` & `triton_anchor_cost_volume_v2` as internal fallbacks or delegate transparently!).
- **Unit Verification (`tests/test_ps4x_wave8_and_corr_q2.py`):**
  - Wave 8: `edges_s4` bit-exact parity vs `pixel_unshuffle(triton_sobel_edges_s2, 2)` (`NCHW` & `NHWC`, `return_mag={False, True}`), `up4x` fwd/bwd parity (`H4==1/W4==1`, `128×128`, odd `31×47`, `0.0` determinism, `torch.compile(fullgraph=True)` fake-tensor dtype check!).
  - `S13`: 2D-TMA (`N={256, 576, 768, 1024}`) AND pointer-fallback (`N=315`) parity for `MFBank Q2` (`C=128`) & `AnchorCV2 Q2` (`C={128, 192}` including `return_aux_maps=True` `lse_col` + `triton_anchor_bwd_warp`!), `AdjStatsFlow` fwd/bwd (`r={2,3}`, tie-break left), `ConcatRMSNorm` (`2..5` inputs including `399`, `600`, and `626` PtrBank!), `0.0` determinism, and `pt_autograd` thread TMA allocator safety.

### Lane C — Native `models.py` Wiring + End-to-End 7-Arch & DDP Gate (Runs After Lanes A & B)
- **Owned Files:** [`src/second_opt/vos/models.py`](file:///home/catid/second/src/second_opt/vos/models.py), [`tests/test_vos_models.py`](file:///home/catid/second/tests/test_vos_models.py)
- **Changes (Zero edits to `regional_compile.py`, zero `state_dict` / parameter-ID changes!):**
  1. `SobelS4PixelShuffle4x` (`L6523-6675`): dispatch `triton_sobel_edges_s4` (`1×1` NHWC GEMM on `w[:, c_f4 + 4*c_s2:]`) and `triton_sobel_ps4x_up4x` (keeping `self.mask_head_s4(f4_t)` & `self.ps_head(fused)` module calls and existing `weight_net[0].conv` contiguous exclusion!).
  2. `SelfBootstrappedMultiFrameBank.forward` (`L13706-13845`): dispatch `triton_mf_bank_flash_q2`, apply **`[P0-1]` & `[P0-2]` fix** (`base_dim = self.c_mf + 6` + preserve FP32 `phi_mf` when `use_ptr_dist_bank=True` + zero-temp `phi_mf_d.mean(dim=2, dtype=torch.float32)` when `False`).
  3. `AllPairsAnchorCostVolumeV2.forward` (`L11417-11456`): `_l2_normalize_last_fast` + `triton_anchor_cv_q2`.
  4. `AdjacentFrameCostVolume.forward` (`L11645-11694`): `_l2_normalize_last_fast` + `triton_adj_c2d_stats_flow` (guarded by `not torch.compiler.is_compiling()`).
  5. `MidTrunkDualCorrBlockV3.forward` (`L13938, L13984-13985`) & `CorrHyena4DV3.forward` (`L15141, L15147-15148`): `_l2_normalize_last_fast` + `triton_concat_rmsnorm` (plus `MidTrunkDualCorrBlock` & `CorrHyena4DV2` if desired).
- **Mandatory Pre-Flight Verification Checklist:**
  1. **1-GPU Full Regression Suite (GPU 0):** `pytest tests/test_hyena_q3_s12.py tests/test_ps4x_wave8_and_corr_q2.py tests/test_vos_models.py tests/test_gdn2.py tests/test_nvfp4_s9.py tests/test_yaad_ettt.py tests/test_iter_corr_devos.py tests/test_opt_speedups.py` -> **100% PASS**.
  2. **1-GPU Parity + Lifecycle Smoke:** Verify `0` `torch.compile` graph breaks, `0` mid-run recompiles across `384² -> 512²` ProgRes + `eval_eager_guard()` odd aspect (`384×512`, `360×640`) + Step-90% BF16 cooldown, `100%` identical `partition_vos_model()` counts (`48/0` MXFP8, `7/8` NVFP4; `72/0`, `11/12` on `L=12`), and `PtrBank` (`g8a_3`) exact loss/grad parity!
  3. **8-GPU DDP Pre-Flight Gate (`@vos-verifier`):** 10-step `512² mbs=4` live 8-GPU DDP gate (`NCCL_NVLS_ENABLE=0`, `W3-4` `overlap_trunk_opt`, `stag=True/ev=1`) across `g8a_0`, `g8a_3` (`PtrBank`!), `g8a_4` (`IC2-DeVOS`), `g8a_5` (`2H:0G:6A`), `g8a_6` (`Y-128`), `g8a_7` (`L=12 3×H`), `g8a_8` (`2-Tap`), plus 1 `T=16` smoke -> require **`0` NaNs/spikes**, **`0` DDP `reducer.cpp:337` warnings**, **`0` recompiles**, and verified **`-3.4 to -5.4 ms`** wall-clock win!
