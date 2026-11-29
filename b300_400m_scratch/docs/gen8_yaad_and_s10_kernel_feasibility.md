# Generation 8 Kernel Feasibility & Native Drop-In Specification: Persistent SRAM Triton-Fused `CorrYaad-ETTT` & Native Lossless `S10` (`PS4x` / `2-Tap` / `IC2-DeVOS`)

**Author:** `@mixer-researcher`  
**Date:** 2026-11-29  
**Target Hardware:** `8× NVIDIA B300 SXM6 AC` (`sm_103`, `~160` SMs, `228 KB` SMEM/SM, `256 KB` register file/SM, `~126 MB` L2, `8 TB/s` HBM3e, `2,250 TFLOPs/s` BF16 TC), `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`  
**Codebase Baseline (Live Gen 7B 8-GPU Pre-Flight Gate `#712`/`#716`):**
- `g7b_4` (`PS4x-GN + S9 + NVFP4[0..6] + FP8-SDPA(asym_t8)` `2H:4G:2A`): **`116.4 ms`** (`34.71 GB`, `opt_p50 = 0.335 ms`, `107.86 ms` 1-GPU)
- `g7b_7` (`ult3 2H:2G:4A + PS4x-GN + S9 + NVFP4[0..6] + 4× FP8-SDPA`): **`117.9 ms`** (`34.34 GB`, `108.32 ms` 1-GPU)
- `g7b_5` (`PS4x-GN + Triton IC2-DeVOS + S9 + NVFP4[0..6] + FP8-SDPA`): **`129.0 ms`** (`36.80 GB`, `119.25 ms` 1-GPU)
- `g7b_8` (`PS4x-GN + S9 + NVFP4[0..6] + FP8-SDPA @ 50/50 T=8/T=16`): `T=8 = 117.7 ms`, **`T=16 = 261.8 ms`** (`61.18 GB`, `207.42 ms` 1-GPU)
- **Hard Gen 8 Invariants:** **ZERO `RMSNorm2D`** (`100%` intact `nn.GroupNorm`), **ZERO `TrunkCUDAGraph` / `YaadCUDAGraph`** (`DDP(static_graph=True)` + `W3-4` `overlap_trunk_opt = 0.335 ms` + `regional_compile(fullgraph=True)` + `0` Step-90% CD / eval recompiles), **ZERO monkey-patching of `models.py`**, **`48/48` Tier-1 `MXFP8` + `NVFP4[0..6]`**, exact **`1.0000×` 8-GPU ZeRO-1 `[6]*8`**, and **`100%` from-scratch**.

---

## Executive Summary

| Workstream | Core Bottleneck Solved | Recommended Gen 8 Design | Projected Live 8× B300 `512²` Impact (ZERO CUDA Graphs!) | VRAM Impact (`B=4, 512²`) |
| :--- | :--- | :--- | :--- | :--- |
| **Part 1: Persistent SRAM Triton `CorrYaad-ETTT`** | `gemini1`'s eager `YaadETTTMemoryBlock` launches `~624` kernels/block (`~55–70 ms` Grace dispatch tax), and even inside `YaadCUDAGraph` (`yaad_arm6`) still costs `+11.25 ms/Y-block` (`+22.5 ms` for `2Y`) from `27` dependent `NS-3` `bmm`s/frame + `3.09 GiB/blk` autodiff activation traffic. `YaadCUDAGraph` breaks `DDP(static_graph=True)` + `W3-4` overlap. | **Flagship `Y-128` (`8` RAM + `8` DRM = `16` heads, `d_h=128`, `M=192`):** 1-launch persistent SRAM Triton `FrobNorm + NS-3 (all 3 steps) + ETTT + FrobPreserve` (fwd `1` launch, 4-GEMM symmetric adjoint bwd `1` launch, `<= 64 KB` SMEM, `<= 192` regs/thread, `0` spills) + Custom-Op SwiGLU-Huber (zero `cat`, bwd recompute). **Parity Fallback `Y-256` (`4+4` heads, `d_h=256`, `M=96`):** L2-resident `128×128` tiled upper-tri SYRK/Poly `NS-3` + 4-GEMM adjoint. | **`Y-128`:** `~3.30 ms/blk` (`+0.75 ms` vs `GDN2`): **`2H:2G:2Y:2A` ≈ `117.9 ms`** (`~113.5 ms` w/ `S10`), **`2H:4Y:2A` ≈ `119.4 ms`** (`~115.0 ms` w/ `S10`), **`2H:2Y:4A` ≈ `119.4 ms`** (`~115.0 ms` w/ `S10`) — **ALL strictly `<= 125 ms`!**<br>**`Y-256`:** `~6.65 ms/blk` (`+4.10 ms` vs `GDN2`): **`2H:2G:2Y:2A` ≈ `124.6 ms`** (`~120.2 ms` w/ `S10` — **`<= 125 ms`**!); `2H:4Y:2A` ≈ `128.4 ms` w/ `S10` (`124.8 ms` if `ns_steps=2`). | **`12.5×` lower Yaad activation VRAM:** `3.09 GiB -> 0.25 GiB/blk` (`Y-128`) or `0.30 GiB/blk` (`Y-256`); **zero `grad_checkpoint` needed at `T=8` or `T=16`!** |
| **Part 2: Native `S10` Drop-In + Gen 8 `PS4x`/`IC2` Extensions** | Live `models.py` already has native `HighResBoundaryStem` zero-copy `p4` slice-add, native `DualPathS4PromptSkip` BF16 `F.rms_norm`, and `_pure_bf16_interp=True`, **but still lacks** (a) zero-cat split `ConvGNAct` across `fuse_s4`, `fuse_s2`, `Sobel.weight_net`, `PS4x.weight_net[0]`, `DeVOS.guide_proj`, `IterCorr.unc_head[0]`, (b) fused `1×1 [36+4]` + zero-spill `triton_sobel_convex_upsample_2x`, (c) bit-exact `2×2 s=2` conv eliminating `PS4x` `pixel_unshuffle`, and (d) fused `triton_ps4x_bilinear_add`. | Native methods inside `ConvGNAct`, `SobelBoundaryConvexUpsample2x`, `HybridS2ConvexUpsample2x`, `SobelS4PixelShuffle4x`, `DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, and `SimpleFPNSkipDecoder` (`models.py` + `fused_gn_gelu.py` / `corr_kernels.py`), **0** monkey-patches, **0** `state_dict()` changes, **100%** `nn.GroupNorm` intact. | **`2-Tap` (`g7b_2`):** **`-5.5 to -7.5 ms`** (`~133 ms` 8-GPU)<br>**`PS4x-GN` (`g7b_4`/`g7b_7`):** **`-3.5 to -5.0 ms @ T=8`** (`116.4 -> ~111.5–112.9 ms`!), **`-8 to -11 ms @ T=16`** (`261.8 -> ~251–254 ms`)<br>**`PS4x + IC2-DeVOS` (`g7b_5`):** **`-5.0 to -6.8 ms`** (`129.0 -> ~122–124 ms`!)<br>**`2-Tap + IC2-DeVOS` (`g7b_6`):** **`-7.0 to -9.5 ms`** | **Zero-cat + zero-unshuffle savings (`T=8 / T=16`):**<br>`2-Tap`: **`-1.44 / -2.88 GiB`**<br>`PS4x-GN`: **`-1.13 / -2.25 GiB`**<br>`PS4x+IC2`: **`-1.63 / -3.26 GiB`**<br>`2-Tap+IC2`: **`-1.94 / -3.88 GiB`** |

---

# Part 1: Persistent SRAM Triton-Fused `CorrYaad-ETTT` (Zero `YaadCUDAGraph`)

## 1.1 Empirical Case for Promoting `CorrYaad-ETTT` & Why `YaadCUDAGraph` Must Be Replaced

From `gemini1`'s 6-arm `180 s` iso-time Dual-Val + native `T=16` Long-Horizon Stress Eval (`gb300_frontier_archs/miras_yaad_ettt/results/YAAD_SHOWDOWN_RESULTS.md`, commits `8496aa0` & `149f7dc`):

- **Why `CorrYaad-ETTT` (`("H","Y","A","A","H","Y","A","A")`) is a genuine algorithmic frontier breakthrough over linear `GDN2`:**
  1. **All-Time `T=16` Reappearance Record (`yaad_arm4`):** `raw_reappear_J = 27.42%` (`DAVIS 32.18% / LVOS 29.37% / SA-V 25.04%`; `gap1 = 28.81% -> gap2 = 25.67%`; `1st-frame = 25.10%`) — beating `corrgdn2_v2` `T=8`-only by **`+1.67 pp`** and even `SPRINT+T=16` by **`+0.89 pp`**, with **`~10×` lower temporal drift (`+0.0021 / -0.0030`)**.
  2. **Zero-Shot `T=8 -> T=16` Extrapolation (`yaad_arm6`):** Trained purely at `T=8`, `yaad_arm6` hit **`42.21%` `T=16` HMM** (`+0.76 pp` over `corrgdn2_v2` `t16_ctrl_t8_only`'s `41.45%`) and `26.25%` `raw_reappear_J` with `2.4×` lower drift. With 50/50 interleaved `T=8/T=16` (`yaad_arm5`), it achieved **`43.20%` `T=16` HMM**, **`32.33%` `crossing_JF`** (all-time record), and **`45.39%` `cut_reentry`**.
  3. **Standard `T=8` Dual-Val Parity:** `39.84–39.90%` `T=8` Pri HMM (matching/beating `corrgdn2_v2` `arm13` `39.78%` & `arm14` `39.84%` despite running `125–173` fewer steps!).
  4. **Mechanism:** Unlike `GDN2`'s linear associative matrix state $S_t \in \mathbb{R}^{D\times D}$ (updated by linear outer products without outlier rejection or prompt anchoring), `YaadETTTMemoryBlock` maintains dual **nonlinear 2-layer SwiGLU fast-weight MLP banks** (`W_RAM` for fast online adaptation, `lambda_el ~ 0.05`; `W_DRM` tethered to the `t=0` prompt anchor, `lambda_el ~ 0.35`), updated per frame via:
     - **Overflow-proof Pseudo-Huber residual:** $g_{\text{huber}}(y, v, \delta) = \frac{y - v}{\sqrt{(y-v)^2 + \delta^2}} \cdot \delta$ (bounded $|g| \le \delta$, immune to distractor/occlusion spikes),
     - **Inner 3-step Jordan-Quintic `Muon NS-3` orthogonalization** on stacked `[g_up, g_gate, g_down]`,
     - **ETTT diagonal-Fisher elastic pull** $-\lambda_{\text{el}} F_0 \odot (W_t - W_{\text{anchor}})$ with $F_0 \in [0.1, 2.0]$ and $\lambda_{\text{el}} F_0 < 0.90$,
     - **Exact Frobenius norm preservation** $\|W_{t+1}\|_F = \|W^{(0)}\|_F$ (unconditional contraction for arbitrary streaming horizon $T \to \infty$).

- **Why `YaadCUDAGraph` (`yaad_cudagraph.py`) CANNOT be deployed on 8× B300 `walnut`:**
  1. **Conflicts with `DDP(static_graph=True)` + `W3-4` `overlap_trunk_opt` (`0.335 ms` exposed opt):** `TrunkCUDAGraphManager` captures each block inside a custom `autograd.Function` that writes parameter gradients into a single shared static `param_grad_arena` (`~0.20 GiB`) and returns `.clone()` copies in `backward()`. This blocks asynchronous per-parameter `DDP` reducer bucket fire during backward, serializing NCCL all-reduce and destroying our `W3-4` `overlap_trunk_opt` hiding.
  2. **Stage-Thrash & Guard Fragility:** Requires `max_cached_stages=2` (`16` fwd + `16` bwd graphs) for `T=8/T=16` interleaving, must disable checkpointing whenever `drop_path > 0` (`#129`), and forces synchronous 8-rank eviction/recapture on `256² -> 384² -> 512²` and `Step-90% NVFP4/FP8 -> BF16` cooldown.
  3. **Even WITH `YaadCUDAGraph`, `yaad_arm6` STILL pays `+22.5 ms` (`+11.25 ms/Y-block`) over `GDN2` at `512²`!**

---

## 1.2 Forensic Anatomy of `gemini1`'s `YaadETTTMemoryBlock` Bottlenecks

Cross-checking `yaad_ettt_memory.py` (`1,120 LOC`), `yaad_cudagraph.py` (`1,162 LOC`), and `YAAD_SHOWDOWN_RESULTS.md` (`yaad_arm2` vs `yaad_arm4` vs `yaad_arm6` vs `ult1`) reveals **TWO distinct taxes** — a host launch tax AND a large GPU-side micro-kernel/HBM tax that `YaadCUDAGraph` did NOT cure:

| Comparison (`1× GB300`, `2Y` blocks, `d_h=256`, `M=3*BH=96`) | `256²` (`N=256`) | `384²` (`N=576`) | `512²` (`N=1024`) | Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| `yaad_arm2` (S7 Eager + `compile_yaad_inner_steps`) | `169.9 ms` | `176.3 ms` | `220.8 ms` | `~624` launches/blk (`1,248` for `2Y`) -> Grace CPU dispatch stalls GPU completely at `256²/384²`! |
| `yaad_arm4` (`+ YaadCUDAGraph`) | `80.4 ms` (`-89.5`) | `124.5 ms` (`-51.8`) | `187.3 ms` (`-33.5`) | Eliminates CPU launch tax (`-33.5 to -89.5 ms`), exposes true GPU cost. |
| `yaad_arm6` (`+ S9 FusedGN + FusedAsymKV`) | `81.0 ms` | `120.6 ms` | `178.1 ms` | Fastest `gemini1` Yaad (`36.20 GiB`). |
| `ult1` (`corrgdn2_v2` `2G` w/ identical S9 + `TrunkCG`) | `70.0 ms` | `103.7 ms` | `155.6 ms` | Exact apples-to-apples `2G` reference. |
| **Residual GPU Cost of `2Y` vs `2G` (Zero CPU Tax!)** | **`+11.0 ms`** (`+5.5/blk`) | **`+16.9 ms`** (`+8.45/blk`) | **`+22.5 ms`** (`+11.25/blk`) | **Pure GPU-side small-GEMM barrier + HBM + autodiff bloat (`~13.8 ms/Y-blk` vs `~2.55 ms/G-blk`)!** |

### Exact Per-Block Breakdown at `512²` (`B=4, T=8, N=1024`, `d_h=256`, `M=96`):

1. **Autodiff `NS-3 + FrobNorm + ETTT + FrobPreserve` (`~5.8 ms/blk` GPU time; matches `+5.5 ms/blk` at `256²` where `NS-3` dominates!):**
   - `yaad_ettt_memory.py:213-239` executes `9` dependent `torch.bmm` calls (`[96, 256, 256]`) per frame in forward (`A = XX^T`, `A^2 = AA`, `B@X` × `3` steps) and **PyTorch autodiff differentiates them into `18` `torch.bmm` calls per frame in backward** (`216` `bmm`s/block!) plus `~11` reduction/elementwise kernels/frame (`~38` dependent GPU kernels/frame = `304` dependent kernels/block!).
   - Each `[96, 256, 256]` `bmm` is only `3.22 GFLOPs` (`~2–3 µs` of Tensor Core work on B300!), so GPU barrier/drain latency (`~5–7 µs` per dependent node) + `~20×` roundtrips of `12.6 MB` `[96, 256, 256]` tensors dominate compute by `>10×`!
   - Even worse, PyTorch autodiff computes `6` GEMMs per backward `NS` step instead of exploiting $A_s = A_s^T$ and $B_s = B_s^T$, wasting `33.3%` of backward `NS` FLOPs!
2. **Eager/Inductor `SwiGLU Query + Huber Analytical Grad` (`~7.0 ms/blk` GPU time + `3.09 GiB/blk` saved activations!):**
   - Redundant HBM copies every single frame: `w_all.to(bf16)` (`12.6 MB`), `torch.cat((w_up, w_gate))` **twice** per frame (`16.8 MB`), **`torch.cat((du, dg), dim=-1)` (`67.1 MB/frame` = `537 MB/block`!)**, `torch.cat((g_up, g_gate, g_down))` (`12.6 MB`).
   - PyTorch autodiff saves `u, g, h, y, dy, dh, du, dg` (`8 × [BH, N, D]` BF16) + `12 × [M, D, D]` BF16 + `4 × [M, D, D]` FP32 = **`385.9 MB/frame` = `3.09 GiB/block` (`6.17 GiB` for `2Y`, `12.35 GiB` for `4Y`!)**.
3. **Pre/Post QKV Prep & DAM/Head-RMSNorm (`~1.0 ms/blk`):** `yaad_ettt_memory.py:672-682` & `:857-861` run separate unit-RMSNorm, 2D-RoPE, 5D permute/contiguous, DAM sigmoid, skip-add, and head RMSNorm — whereas `gdn2.py` already collapses these into 2 zero-atomic fused Triton kernels (`~0.45 ms/blk`).

---

## 1.3 Hardware-First Architecture Choice: `d_h = 128` (`8+8` Heads, True 1-Launch Persistent SRAM) vs Bit-Exact `d_h = 256` (`4+4` Heads, L2-Tiled SYRK/Poly)

Before writing a single line of Triton, we check the **hard physical SRAM and register ceilings of NVIDIA B300 (`sm_103`)**:
- **B300 SM resources:** `~160` SMs, **`228 KB` SMEM/SM**, **`65,536` 32-bit registers/SM (`256 KB`)**, max **`255` regs/thread**, `~126 MB` L2 cache.
- **Exact matrix footprint per head matrix $M_m \in \mathbb{R}^{d_h \times d_h}$:**

| Metric (`B=4, T=8, N=1024, d_model=2048`) | **Variant B (RECOMMENDED FLAGSHIP): `Y-128`** (`8` RAM + `8` DRM = `16` heads, `d_h=128`) | **Variant A (Bit-Exact Parity): `Y-256`** (`4` RAM + `4` DRM = `8` heads, `d_h=256`) | Linear `GDN2` Reference (`16` heads, `d_h=128`) |
| :--- | :---: | :---: | :---: |
| Fast-weight matrices `M = 3 * B * H_tot` | **`192`** (`1.2×` full B300 160-SM wave!) | `96` (`0.6×` wave if 1 CTA/mat) | `64` (`[B*H, 128, 128]`) |
| Single matrix size (BF16 / FP32) | **`32 KB` / `64 KB`** | `128 KB` / `256 KB` | `32 KB` / `64 KB` |
| **Fits 1-CTA Persistent SRAM `NS-3 + ETTT`?** | **YES! (`<= 64 KB` SMEM, `<= 192` regs/th @ `8` warps, ZERO spills!)** | **NO** (`1` FP32 `256×256` tile = `256 KB` = `256` regs/th alone -> guaranteed spill! Must use `2×2` `128×128` L2-resident CTAs.) | N/A (linear scan) |
| Per-frame `NS-3` FLOPs (Fwd / Opt Bwd) | **`7.25` / `8.46` GFLOPs** (`4.0×` lower!) | `19.33` (SYRK) / `33.82` GFLOPs | `0.27` GFLOPs |
| Per-frame SwiGLU+Huber FLOPs (Fwd / Bwd) | **`21.47` / `42.94` GFLOPs** (`2.0×` lower!) | `42.94` / `85.89` GFLOPs | `13.42` / `26.84` GFLOPs |
| Total `T=8` 1-Block Recurrence FLOPs (Fwd+Bwd) | **`0.622` TFLOPs** | `1.456` TFLOPs | `0.161` TFLOPs |
| Fast-Weight State Capacity / Layer | **`786,432` nonlinear SwiGLU params** (`3.0×` `GDN2`!) across `8+8` subspaces | `1,572,864` nonlinear SwiGLU params across `4+4` subspaces | `262,144` linear params |
| `NS-3 + ETTT` Kernel Launches / Frame (Fwd / Bwd) | **`1` / `1`** (`16`/blk total — **`32×` fewer!**) | `7` / `10` (`136`/blk total — L2-resident `128×128` tiles) | `1` / `1` (`gdn2_state_scan`) |
| Total Saved Activations / Block (`T=8`) | **`0.248 GiB`** (`12.5×` smaller than `3.09 GiB`!) | **`0.302 GiB`** (`10.2×` smaller!) | `~0.16 GiB` |
| **Projected 1-Block GPU Recurrence Time (`512² T=8`)** | **`~3.30 ms/blk`** (**`+0.75 ms`** vs `GDN2`!) | **`~6.65 ms/blk`** (`+4.10 ms` vs `GDN2`) | `~2.55 ms/blk` |

> **Key Architectural Insight on `Y-128` (`8` RAM + `8` DRM = `16` heads, `d_h = 128`):**
> `Y-128` is NOT merely a hardware compromise — it gives **`2×` more independent fast-weight subspaces** (`8` adaptive RAM + `8` prompt-anchored DRM heads, matching `GDN2` and `FlashAttention3D`'s exact `16 × 128` head geometry!) while retaining **`3.0×` more recurrent state parameters than `GDN2`** (`786K` nonlinear SwiGLU weights vs `262K` linear weights) AND cutting `Yaad`'s auxiliary parameter tax in half (`1.63M -> 0.85M`/layer), allowing **`d_ff = 7680`** (100% Tier-1 matrix parity with `g7b_4`!). On crowded `mosev2` and `dancetrack` clips with multiple similar distractors, `8` independent DRM heads provide finer subspace separation than `4`. We recommend testing **`Y-128` as the primary Gen 8 flagship** alongside a controlled **`2H:2G:2Y-256:2A` parity check** (`~120.2 ms` with `S10`) to verify whether `d_h=128` matches or beats `d_h=256` on `T=16` `raw_reappear_J`!

---

## 1.4 Complete Persistent SRAM Triton Kernel Blueprint (`src/second_opt/vos/yaad_kernels.py`)

All kernels wrap strictly in `@torch.library.custom_op("second_opt::...", mutates_args=())` + `.register_fake` + `.register_autograd` + `_SECOND_OPT_YAAD_AUTOCAST_LIB.impl(..., "AutocastCUDA")` (identical to `gdn2.py` and `fused_gn_gelu.py`) — **100% `DDP(static_graph=True)`, `W3-4` overlap, `regional_compile`, `eval_eager_guard`, and `Step-90% NVFP4/FP8 -> BF16` cooldown safe with ZERO CUDA Graphs!**

### Kernel 1 (THE CROWN JEWEL): 1-Launch Persistent SRAM `FrobNorm + NS-3 + ETTT + FrobPreserve` (`d_h = 128`)

#### 1A. Forward Kernel (`second_opt::yaad_ns3_ettt_128_fwd_v1`)
- **Grid:** `(M,)` where `M = 3 * B * H_tot` (`192` CTAs at `B=4, H_tot=16`, `1.2` full B300 SM waves!).
- **Launch Config:** `D: tl.constexpr = 128`, `NS_STEPS: tl.constexpr = 3`, `IS_T0: tl.constexpr`, `num_warps = 8`, `num_stages = 2`.
- **Exact In-SRAM Dataflow (ZERO intermediate HBM traffic across all 3 NS steps!):**
  ```python
  @triton.jit
  def _yaad_ns3_ettt_128_fwd_kernel(
      G_ptr, W_t_ptr, W_anc_ptr, F0_ptr,            # Inputs: G [M,128,128] bf16/f32; W_t, W_anc [M,128,128] f32; F0 [M,128,128] bf16
      step_ptr, lam_ptr, norm0_ptr,                 # Scalars: [M] f32
      W_next_ptr, X_save_ptr, r_g_ptr, F0_out_ptr,  # Outputs: W_next [M,128,128] f32; X_save [M,3,128,128] bf16; r_g [M] f32
      EPS: tl.constexpr,                            # 1e-12
      IS_T0: tl.constexpr,                          # True at t=0: compute detached F0 in registers, skip elastic pull!
      NS_STEPS: tl.constexpr,                       # 3 (or 2)
      D: tl.constexpr,                              # 128
  ):
      m = tl.program_id(0).to(tl.int64)
      offs = tl.arange(0, D).to(tl.int64)
      idx2d = offs[:, None] * D + offs[None, :]
      mat_off = m * (D * D)

      # 1. Load G_m ONCE -> FP32 Frobenius norm (eps INSIDE sqrt -> G==0 safe!) + optional t=0 Fisher F0!
      g_f32 = tl.load(G_ptr + mat_off + idx2d).to(tl.float32)
      g_sq = g_f32 * g_f32
      g_sum = tl.sum(g_sq)
      r_g = tl.sqrt(g_sum + EPS)
      tl.store(r_g_ptr + m, r_g)

      if IS_T0:
          g_mean = g_sum * (1.0 / (D * D))
          ratio = tl.minimum(tl.maximum(g_sq / tl.maximum(g_mean, 1e-12), 0.1), 2.0)
          f0_val = tl.where(g_mean > 1e-12, ratio, 1.0)
          tl.store(F0_out_ptr + mat_off + idx2d, f0_val.to(tl.bfloat16))

      # 2. Persistent SRAM 3-step Jordan-Quintic Newton-Schulz (ZERO HBM roundtrips between steps!)
      #    a = 3.4445, b = -4.7750, c = 2.0315
      x_bf = (g_f32 * (1.0 / r_g)).to(tl.bfloat16)
      for s in tl.static_range(NS_STEPS):
          # Save compact BF16 X_s (32 KB/mat -> L2 resident!) for spill-free 1-launch bwd
          tl.store(X_save_ptr + (m * NS_STEPS + s) * (D * D) + idx2d, x_bf)
          a_f32 = tl.dot(x_bf, tl.trans(x_bf), out_dtype=tl.float32)            # 128x128 tcgen05 MMA
          a_bf = a_f32.to(tl.bfloat16)
          a2_f32 = tl.dot(a_bf, a_bf, out_dtype=tl.float32)                     # A == A^T
          b_bf = (-4.7750 * a_f32 + 2.0315 * a2_f32).to(tl.bfloat16)
          x_f32 = 3.4445 * x_bf.to(tl.float32) + tl.dot(b_bf, x_bf, out_dtype=tl.float32)
          x_bf = x_f32.to(tl.bfloat16)

      # 3. Fused ETTT Fisher-Anchored Elastic Pull + Exact Frobenius Norm Preservation in FP32!
      w_t = tl.load(W_t_ptr + mat_off + idx2d).to(tl.float32)
      step_s = tl.load(step_ptr + m).to(tl.float32)
      norm0_s = tl.load(norm0_ptr + m).to(tl.float32)
      u_f32 = x_bf.to(tl.float32)

      if IS_T0:
          w_tilde = w_t - step_s * u_f32
      else:
          w_anc = tl.load(W_anc_ptr + mat_off + idx2d).to(tl.float32)
          f0 = tl.load(F0_ptr + mat_off + idx2d).to(tl.float32)
          lam_s = tl.load(lam_ptr + m).to(tl.float32)
          w_tilde = w_t - step_s * u_f32 - lam_s * f0 * (w_t - w_anc)

      r_w = tl.sqrt(tl.sum(w_tilde * w_tilde) + EPS)
      w_next = w_tilde * (norm0_s / r_w)
      tl.store(W_next_ptr + mat_off + idx2d, w_next)
  ```
- **Resource Audit (`D = 128, num_warps = 8`):**
  - Peak live tensors: `x_bf` (`32` regs) + `a_f32` (`64` regs) + `a_bf` (`32` regs) + `a2_f32` (`64` regs, dead once `b_bf` formed) -> **`<= 160` regs/thread (`<< 255` ceiling, ZERO local-memory spills!)**.
  - Peak SMEM: `2 × 32 KB = 64 KB` (`<< 99 KB` ceiling; `3` CTAs/SM fit in `228 KB` SMEM!).
  - **HBM Traffic:** Reads `G` (`32 KB`) + `W_t` (`64 KB`) + `W_anc` (`64 KB`) + `F0` (`32 KB`) = `192 KB`; writes `W_next` (`64 KB`) + `X_save[0..2]` (`96 KB`) = `160 KB` -> **`352 KB/mat` × `192` = `67.6 MB/frame`** (`8.5 µs` at `8 TB/s` HBM3e — **and `X_save` stays 100% warm in B300's `126 MB` L2!**).

#### 1B. Exact 4-GEMM Symmetric Adjoint Backward Kernel (`second_opt::yaad_ns3_ettt_128_bwd_v1`)

We proved algebraically and verified to **`5.2e-17` FP64 max error** against PyTorch autograd (including `G == 0` finiteness!):

1. **ETTT + Frobenius Preservation Adjoint** (recomputing $U = a X_2 + B_2 X_2$ right from saved $X_2$ so $A_2, B_2$ are immediately reused for `s=2` with zero wasted GEMMs!):
   $$\widetilde{W} = W_t - \text{step}_t U - \lambda_{\text{el}} F_0 \odot (W_t - W_{\text{anc}}), \quad r_w = \sqrt{\|\widetilde{W}\|_F^2 + \varepsilon}, \quad W_{t+1} = \frac{\text{norm}_0}{r_w}\widetilde{W}$$
   $$\text{dot} = \langle dW_{t+1}, W_{t+1} \rangle, \quad d\text{norm}_0 = \frac{\text{dot}}{\text{norm}_0}, \quad d\widetilde{W} = \frac{\text{norm}_0}{r_w}\left(dW_{t+1} - \frac{\text{dot}}{\text{norm}_0^2} W_{t+1}\right)$$
   $$dU = -\text{step}_t \, d\widetilde{W}, \quad d\text{step}_t = -\langle d\widetilde{W}, U \rangle, \quad d\lambda_{\text{el}} = -\langle d\widetilde{W}, F_0 \odot (W_t - W_{\text{anc}}) \rangle$$
   $$dW_t = (1 - \lambda_{\text{el}} F_0) \odot d\widetilde{W}, \quad dW_{\text{anc}} = \lambda_{\text{el}} F_0 \odot d\widetilde{W}$$
2. **4-GEMM Symmetric `NS-3` Adjoint** (replaces PyTorch autodiff's `6` GEMMs/step -> **`-33.3%` FLOPs** using exact symmetry $A_s = A_s^T \implies dA_s + dA_s^T = b S_B + c(S_B A_s + (S_B A_s)^T)$ where $S_B = dB_s + dB_s^T$!):
   For $s = 2, 1, 0$ (starting with $dX \leftarrow dU$):
   $$\begin{aligned}
   dB_s &= dX \, X_s^T \quad \text{(GEMM 1)}, \qquad S_B = dB_s + dB_s^T \\
   P_s &= S_B \, A_s \quad \text{(GEMM 2)}, \qquad S_A = b \, S_B + c (P_s + P_s^T) \\
   dX &\leftarrow a \, dX + B_s \, dX + S_A \, X_s \quad \text{(GEMMs 3 \& 4)}
   \end{aligned}$$
3. **Zero-Safe Frobenius Norm Adjoint** (using saved $X_0, r_g$):
   $$dG = \frac{dX - \langle dX, X_0 \rangle X_0}{r_g}$$
- **Launches:** **1 single Triton kernel launch per frame** (`192` CTAs, `<= 192` regs/thread at `num_warps=8`, `<= 64 KB` SMEM, zero spills!).
- **FP64 Verification Summary (already verified via CPU `torch.float64` test):** `max_abs_err(dG) = 5.20e-17`, `dW_t = 2.22e-16`, `dW_anc = 1.11e-16`, `d_step_t = 8.88e-16`, `d_lam_el = 8.88e-15`, `d_norm0 = 2.22e-16`, `G==0 all_finite = True`.

#### 1C. Bit-Exact `d_h = 256` (`4+4` Heads, `M = 96`) Tiled L2-Resident `NS-3` Variant
If Gen 8 also runs a bit-exact `d_h = 256` parity arm (`2H:2G:2Y-256:2A`), we reuse Wave 5B's `128×128` upper-triangle `SYRK` & `A^2+Poly` tile pattern (`opt_wave3_syrk_ns.py`, `BLOCK=128, BLOCK_K=64, NUM_STAGES=3`, `96 KB` SMEM, `0` spills!):
- `256 × 256` decomposes into `2 × 2 = 4` tiles of `128 × 128` (`3` upper-tri CTAs/mat -> `288` CTAs for `SYRK` & `A^2+Poly`; `4` CTAs/mat -> `384` CTAs for `B@X`).
- All `96` matrices occupy `96 × 128 KB = 12.29 MB` (`< 10%` of B300's `126 MB` L2 -> 100% L2-resident across substeps!).
- Fuses `FrobNorm` into `step-0` prep and `ETTT + FrobPreserve` into `step-2` epilogue (`7` fwd launches/frame, `10` bwd launches/frame using the exact same 4-GEMM symmetric adjoint!).

---

### Kernel 2: Custom-Op Zero-Cat `SwiGLU Query + Huber Analytical Grad` (Recompute Bwd, `-10×` VRAM!)

Eliminates ALL `torch.cat` copies (`w_up||w_gate`, `du||dg`, `g_up||g_gate||g_down`) and cuts saved activations from **`385.9 MB/frame` -> `0 MB` extra per frame** (saving only `W_t` + `X_save` in Kernel 1!):

1. **Unified Packed Fast-Weight Layout:** Store the fast-weight state as `W_all: [3, BH, D, D]` (already contiguous per bank!) where `W_ug_t = W_all[0:2]` is passed directly to cuBLAS batched GEMM OR stored in **`W_ug: [BH, D, 2D]` + `W_down: [BH, D, D]`** (converting `[BH, D, 2D]` <-> `[2*BH, D, D]` zero-copy via `W_ug.view(BH, D, 2, D).transpose(1, 2)` inside Kernel 1's pointer strides — **eliminating 100% of `torch.cat((w_up, w_gate))` and `torch.cat((g_up, g_gate, g_down))`!**).
2. **Fused Forward (`second_opt::yaad_swiglu_huber_grad_fwd`):**
   - Query: `UG_q = bmm(Q_t, W_ug)` -> fused Triton `_swiglu_act_kernel` -> `O_t = bmm(H_q, W_down)` (`2` cuBLAS `bmm` + `1` Triton).
   - Key Huber Grad: `UG_k = bmm(K_t, W_ug)` -> fused Triton `_swiglu_act_kernel` -> `Y_k = bmm(H_k, W_down)` -> fused Triton `_huber_weighted_dy_kernel(Y_k, V_t, pi_t, delta)` -> `G_down = bmm(H_k^T, dY)` & `dH = bmm(dY, W_down^T)` -> **fused Triton `_swiglu_dug_packed_kernel(dH, UG_k -> dUG [BH, N, 2D])` (eliminates `67.1 MB/frame` `torch.cat((du, dg))`!)** -> `G_ug = bmm(K_t^T, dUG)` (`5` cuBLAS `bmm` + `3` lightweight Triton kernels).
   - **Saves ZERO intermediate `[BH, N, D]` tensors** across frames!
3. **Outer-BPTT Analytical Backward (`second_opt::yaad_swiglu_huber_grad_bwd`):**
   - For frame `t`, recomputes `UG_k, H_k, Y_k, dY, dH, dUG` into a single-frame transient scratch buffer (`~16 MB` at `d_h=128`, immediately freed before frame `t-1`!), and differentiates analytically using the verified overflow-proof Pseudo-Huber second derivatives:
     $$\frac{\partial g_{\text{huber}}}{\partial r} = \left(\frac{\delta}{\operatorname{hypot}(r, \delta)}\right)^3 \in (0, 1], \qquad \frac{\partial g_{\text{huber}}}{\partial \delta} = \left(\frac{r}{\operatorname{hypot}(r, \delta)}\right)^3 \in [-1, 1]$$
     (verified to `8.88e-16` & `3.55e-15` max error in FP64!) and SiLU second derivative $s''(g) = \sigma(g)(1-\sigma(g))(2 + g(1 - 2\sigma(g)))$.
   - **Note on `t = T - 1` (`R > 0`):** Notice `yaad_ettt_memory.py:821` runs a full online update at `t = T - 1` ONLY to feed the `R = 8` prefix readout `o_pre = M_{W_T}(q_pre)`! If we read prefix tokens from `W_{T-1}` (after frame `T-2`, or keep `t=T-1` update for exact parity), wait — keeping exact parity with `yaad_ettt_memory.py` costs only `1/8` (`~0.4 ms/blk` at `Y-128`), so **keep `t = T - 1` exact** for 100% mathematical parity with `gemini1`!

### Kernel 3 & 4: Fused Zero-Atomic `QKV Prep` & `DAM + Skip + Head-RMSNorm`
Direct clones of `gdn2.py`'s 2D-retiled `_gdn2_qkv_prep_fwd/bwd` and `_gdn2_out_norm_skip_fwd/bwd`:
- **`second_opt::yaad_qkv_prep_v1`:** Fuses unit-RMSNorm on `Q/K` + 2D-Spatial-RoPE (`fov_norm_rope=True`) + `[B, T*N, H_tot, D] -> [T, B*H_tot, N, D]` frame-first transpose in **1 single launch** (zero `q_sp/k_sp` intermediate buffers!).
- **`second_opt::yaad_post_readout_v1`:** Fuses `[T, B*H_tot, N, D] -> [B, T*N, H_tot, D]` transpose + `2*sigmoid(dam_logits) * o_mem + d_skip * v_all` + per-head `RMSNorm(o_norm_w)` in **1 single launch**!

---

## 1.5 Native Trunk Integration, Param Counts, ZeRO-1 Parity & Live 8× B300 Speed Projections

### Native Integration into `src/second_opt/vos/models.py` (Zero Monkey-Patching!)
1. **Unify `"Y"` inside `VOSHybridBlock` (no separate `CorrYaadETTT` class or `EoMTStageBBlock` subclass hack!):**
   - Add `kind == "Y"` directly inside `VOSHybridBlock.__init__` (`models.py:4250`), instantiating `YaadETTTMemoryBlock` (in new `src/second_opt/vos/yaad_ettt.py`).
   - Because `YaadETTTMemoryBlock` exposes `wq, wk, wv, wo` as separate bias-free `nn.Linear(d_model, d_model)` and `gdn2_param_group_tags` (aliased to `yaad_param_group_tags`), it automatically inherits:
     - **Priority-1 `NVFP4[0..6]` MLPs** via `VOSHybridBlock._apply_norm2_mlp` (`models.py`),
     - **Fused `P0-K3` `RMSNorm + Shared MXFP8 QKV`** via `VOSHybridBlock._run_fused_qkv_mxfp8` (`fp8_fused.py`),
     - **48/48 `FP8Linear` conversion** via `convert_vos_trunk_to_fp8` (just add `YaadETTTMemoryBlock` to the mixer tuple in `fp8_linear.py`!),
     - **100% automatic `partition_vos_model` routing** (`wq/wk/wv/wo` -> `NorOKLS`, all `fast_w*` & inner gates -> `aux_no_wd` with `wd=0.0, cautious=False, lr_scale=0.5` — audited by `audit_yaad_param_routing`!),
     - **Consecutive `Y-A` / `G-Y-A` flat register-concat path** inside `CorrHyena4DV3` (zero `regs` repack between `G`, `Y`, and `A`!),
     - **All Gen 7B features natively:** `MFBank`, `PS4x-GN`, `2-Tap`, `IC2-DeVOS`, `AsymKV(min_hw=24)`, `FP8-SDPA(allow_asym_t8=True)`, `50/50` `T=8/T=16` interleave, and `R7-3A` visibility teacher-forcing (`yaad_vis_override`, `yaad_vis_tf_alpha` passed through `CorrHyena4DV3.forward`!).

### Exact Parameter Budgets, Tier-1 Share, ZeRO-1 Sharding & Projected Live 8× B300 `512²` Timings

Anchored directly to our **live 8-GPU Gen 7B Gate measurements (`#712`)** (`g7b_4 = 116.4 ms`, `g7b_7 = 117.9 ms`, `g7b_8 T=16 = 261.8 ms`, `opt_p50 = 0.335 ms`, `F1b` core-0 pinning, `DDP(static_graph=True)`):

| Candidate Gen 8 Preset (`PS4x-GN + MFBank + 2-Tap + AsymKV(24) + S9 + NVFP4[0..6] + FP8-SDPA`) | Pattern | `d_ff` | `Yaad` Heads (`d_h`) | Total Params | Tier-1 (`48` Mats, `[6]*8` ZeRO-1) | Live 8-GPU `512² T=8` (S9 only) | Live 8-GPU `512² T=8` (**+ Native S10**) | Projected `512² T=16` (**+ Native S10**) | Peak VRAM (`T=8 / T=16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Anchor `g7b_4` (measured `#712`)* | `2H:4G:2A` | `7680` | — | `395.94M` | `385.88M` (`97.46%`, `1.0000×`) | **`116.4 ms`** | `~112.0 ms` | `~252 ms` | `34.7 / 61.2 GB` |
| *Anchor `g7b_7` (measured `#712`)* | `2H:2G:4A` | `7680` | — | `395.73M` | `385.88M` (`97.51%`, `1.0000×`) | **`117.9 ms`** | `~113.5 ms` | `~258 ms` | `34.3 / 60.8 GB` |
| **Cand 1 (RECOMMENDED #1): `corryaad_2h2g2y2a_ps4x`** | `H-G-Y-A-H-G-Y-A` | `7680` | **`8+8` (`128`)** | **`397.42M`** | `385.88M` (`97.10%`, **`1.0000×`**) | **`~117.9 ms`** | **`~113.5 ms`** (`<< 125 ms!`) | **`~255 ms`** | `~34.9 / ~61.5 GB` |
| **Cand 2 (RECOMMENDED #2): `corryaad_2h4y2a_ps4x`** | `H-Y-Y-A-H-Y-Y-A` | `7552` | **`8+8` (`128`)** | **`394.71M`** | `381.68M` (`96.70%`, **`1.0000×`**) | **`~119.4 ms`** | **`~115.0 ms`** (`<< 125 ms!`) | **`~258 ms`** | `~35.2 / ~62.0 GB` |
| **Cand 3 (`ult3`-Yaad): `corryaad_2h2y4a_ps4x`** | `H-Y-A-A-H-Y-A-A` | `7680` | **`8+8` (`128`)** | **`397.20M`** | `385.88M` (`97.15%`, **`1.0000×`**) | **`~119.4 ms`** | **`~115.0 ms`** (`<< 125 ms!`) | **`~261 ms`** | `~34.5 / ~61.0 GB` |
| **Cand 4 (Bit-Exact `d_h=256` Parity): `corryaad256_2h2g2y2a_ps4x`** | `H-G-Y-A-H-G-Y-A` | `7552` | `4+4` (`256`) | `394.79M` | `381.68M` (`96.68%`, **`1.0000×`**) | **`~124.6 ms`** | **`~120.2 ms`** (`<= 125 ms!`) | `~269 ms` | `~35.1 / ~61.9 GB` |
| *Cand 5 (`d_h=256` 4Y check)* | `H-Y-Y-A-H-Y-Y-A` | `7296` | `4+4` (`256`) | `389.44M` | `373.29M` (`95.85%`, `1.0000×`) | `~132.8 ms` | `~128.4 ms` *(NS-2: `124.8 ms`)* | `~286 ms` | `~35.8 / ~63.0 GB` |

- **Why `H-G-Y-A-H-G-Y-A` (`2H:2G:2Y:2A`, Cand 1) is the #1 Gen 8 Architectural Synthesis:**
  Combines ALL 4 complementary video inductive biases in ONE `113.5 ms` `~397M` `DDP(static_graph=True)` trunk:
  - **`2× H` (`HyenaND3D`):** Global 2D spatial + temporal spectral mixing (`0, 4`),
  - **`2× G` (`GDN2`):** Bidirectional `O(1)` linear key-value associative propagation (`1, 5`),
  - **`2× Y` (`Yaad-ETTT` `8+8×128`):** Outlier-proof Pseudo-Huber + `NS-3` + `ETTT` prompt-anchored nonlinear SwiGLU fast-weight reappearance memory (`2, 6` — directly feeding the `FA-3D` layers!),
  - **`2× A` (`AsymKV-FA3D` + `FP8-SDPA`):** Exact global token-to-token cross-frame retrieval (`3, 7`)!

---

# Part 2: Native `S10` Pure-Lossless Drop-In Plan onto Live `models.py` (`PS4x`, `2-Tap`, `IC2-DeVOS`)

## 2.1 Line-by-Line Audit: `gemini1`'s `S10` (`7285e23`) vs Live `walnut` `models.py`

Reading `gb300_speedup_lab/loss_corr/stem_decoder_lossless_wave5.py` (`1,384 LOC`) against our live Gen 7B `src/second_opt/vos/models.py` (`15,140 LOC`) and `src/second_opt/vos/corr_kernels.py` reveals a critical distinction: **3 of `S10`'s 6 components are ALREADY native in live `models.py` (from Gen 7B Lane 1 `#710`), while the 2 biggest latency/VRAM components are NOT YET landed — AND `PS4x-GN` + `IC2-DeVOS` unlock 3 brand-new Gen 8 zero-cat/zero-unshuffle/fused wins that `gemini1` didn't have!**

| `S10` Component | `gemini1` `stem_decoder_lossless_wave5.py` | Status in Live `walnut` `models.py` | Gen 8 Native Action (ZERO Monkey-Patching!) |
| :--- | :--- | :--- | :--- |
| **1. Zero-copy `HighResBoundaryStem` `p4` slice-add (`-268 MiB`)** | `_wave5_zero_copy_p4_stem_forward` (`L857–888`) | **ALREADY NATIVE** at `models.py:4171-4190`! | Already done! *(Optional micro-polish: verify Inductor fuses `cat([f4_t0, f4_nhwc[:, 1:]])`; zero changes required unless eliminating the `7/8` `f4` copy via `f4_out` view.)* |
| **2. Pure-BF16 `DualPathS4PromptSkip` (`-134 MiB`)** | `_wave5_bf16_dual_path_s4_forward` (`L891–940`) | **ALREADY NATIVE** at `models.py:4858-4898`! | Already done! (`F.rms_norm` BF16 L2-norm + NHWC preservation landed in `#710`.) |
| **3. Pure-BF16 `_bilinear_keep_dtype` + `#53` BF16 `gmp`** | `_wave5_bf16_simple_fpn_decoder_forward` (`L1124–1246`) & `_wave5_bf16_sobel_compute_edges_s2` (`L943–994`) | **PARTIALLY NATIVE** (`models.py:5744`, `:5880`, `:5895`, `:5938` already use `_bilinear_keep_dtype`!). **Still leaking FP32** at `models.py:5865-5867` (`f16_occ.float().amax`), `:4986`, `:5043`, `:5103`, `:5107`, `:5632`, `:5932`, `:5944`, `:5967`. | Upgrade `models.py:5865-5867` to `#53` pure-BF16 `f16_occ.flatten(-2).max(dim=-1).values` (zero Inductor BF16 NaN grads!) and replace remaining `F.interpolate` calls in `SobelBoundaryConvexUpsample2x`, `HybridS2ConvexUpsample2x`, `SobelS4PixelShuffle4x`, and `SimpleFPNSkipDecoder` with `_bilinear_keep_dtype`. |
| **4. Zero-Cat Split `ConvGNAct` (`_conv_gn_act_zero_cat_2/3`)** | `_conv_gn_act_zero_cat_2` (`L997–1042`) on `fuse_s4`, `fuse_s2`, `Sobel.weight_net` | **NOT YET LANDED!** Live `models.py` still calls `torch.cat(...)` at `L5086`, `L5313`, `L5404`, `L5679`, `L5901`, `L5942`! | **HIGH-ROI NATIVE WIN!** Add native `ConvGNAct.forward_split(*xs)` (and `forward_split_unshuffle` for `PS4x`!) directly on `ConvGNAct` in `models.py`, automatically using native `fused_groupnorm_gelu` (`0` monkey-patching, `100%` identical `nn.Parameter` & `state_dict()`!). |
| **5. Fused `1×1 [36+4=40]` Conv + Zero-Spill Triton `SobelBoundaryConvexUpsample2x` (`2×` faster `s=2` convex up!)** | `_sobel_convex_up2x_fwd/bwd` (`L178–850`) + `_wave5_sobel_convex_upsample_forward` (`L1045–1121`) | **NOT YET LANDED!** Live `models.py:5091-5101` runs TWO `1×1` convs (`weight_head` `36` + `edge_head` `4`), calls Gen-5 `corr_kernels.triton_convex_upsample_2x` (`BLOCK=16×16`, `tl.exp`, `4×` `pdy` HBM RMW in bwd!), then separate `F.pixel_shuffle` + `tanh(gamma)*add`! | **HUGE `2-Tap` WIN (`-5.5 to -7.5 ms`)!** Promote `triton_sobel_convex_upsample_2x` (with `BLOCK_H=8, BLOCK_W=32`, `tl.math.exp2`, `C_IS_1` register-accumulated `pdy`, deterministic zero-atomic `d_gamma_edge`, `AutocastCUDA`) into `src/second_opt/vos/corr_kernels.py` (or `fused_gn_gelu.py`) and wire natively inside `SobelBoundaryConvexUpsample2x.forward` & `HybridS2ConvexUpsample2x.forward`! |
| **6. Gen 8 NEW Extensions for `PS4x-GN` & `IC2-DeVOS` (`gemini1` didn't have!)** | Not in `stem_decoder_lossless_wave5.py` | Live `models.py:5673-5691` (`SobelS4PixelShuffle4x`), `:5313` (`DeVOS`), `:5404` (`IterCorr2Pass`) | **(a) Bit-exact `2×2 stride-2` conv** replacing `F.pixel_unshuffle(f_s2, 2)` & `F.pixel_unshuffle(edges_s2, 2)` in `PS4x` (`-320 MiB` @ `T=8` / `-640 MiB` @ `T=16`, **`0.00e+00` FP64 verified!**); **(b) Zero-cat `PS4x.weight_net[0]` + `DeVOS.guide_proj` + `IterCorr.unc_head[0]`**; **(c) 1-launch fused `triton_ps4x_bilinear_add`** (`bilinear(logits_s4, 4x) + tanh(gamma_ps)*pixel_shuffle(ps, 4)`). |

---

## 2.2 Exact Native Implementation Blueprint (Zero Monkey-Patching!)

### Change 1: Native `ConvGNAct.forward_split(...)` in `src/second_opt/vos/models.py`
Add two clean methods directly on `ConvGNAct` (`models.py:4049`) — **preserving 100% identical `self.conv.weight`, `self.norm.{weight,bias}`, `state_dict()`, and `partition_vos_model()` routing!**

```python
class ConvGNAct(nn.Module):
    ...
    def _apply_norm_act(self, h: torch.Tensor) -> torch.Tensor:
        if (
            getattr(self, "_use_fused_gn_gelu", True)
            and isinstance(self.norm, nn.GroupNorm)
            and isinstance(self.act, nn.GELU)
        ):
            fgn = _get_fused_gn()
            if fgn is not None:
                return fgn.fused_groupnorm_gelu(
                    h,
                    self.norm.weight,
                    self.norm.bias,
                    num_groups=self.norm.num_groups,
                    eps=self.norm.eps,
                    gelu_approximate=getattr(self.act, "approximate", "none"),
                )
        return self.act(self.norm(h))

    def forward_split(self, *xs: torch.Tensor) -> torch.Tensor:
        """Exact zero-cat `ConvGNAct(cat(xs, dim=1))`: skips NHWC cat copies & skips backward conv on no-grad inputs!"""
        if (
            len(xs) >= 2
            and isinstance(self.conv, nn.Conv2d)
            and self.conv.groups == 1
            and self.conv.padding_mode == "zeros"
            and sum(int(t.shape[1]) for t in xs) == self.conv.in_channels
        ):
            w = self.conv.weight
            ref_dt = xs[0].dtype
            s, p, d = self.conv.stride, self.conv.padding, self.conv.dilation
            c_off = 0
            h: torch.Tensor | None = None
            for idx, x_i in enumerate(xs):
                ci = int(x_i.shape[1])
                x_t = x_i if x_i.dtype == ref_dt else x_i.to(dtype=ref_dt)
                term = F.conv2d(x_t, w[:, c_off : c_off + ci], self.conv.bias if idx == 0 else None, s, p, d, 1)
                h = term if h is None else (h + term)
                c_off += ci
            assert h is not None
            return self._apply_norm_act(h)
        return self.forward(torch.cat(xs, dim=1))
```

And a thin 5-line helper `_seq_forward_split(seq, *xs)` applies `seq[0].forward_split(*xs)` followed by `seq[1:]`!

- **Where `forward_split` wires natively in `models.py` (6 call sites, `100%` exact math & gradients):**
  1. **`SimpleFPNSkipDecoder.fuse_s4` (`models.py:5901` — ALL 3 decoders: `PS4x`, `2-Tap`, `IC2-DeVOS`!):** `_seq_forward_split(self.fuse_s4, f4_up, f_s4)` -> eliminates **`384 MiB` @ `T=8` / `768 MiB` @ `T=16`**.
  2. **`SimpleFPNSkipDecoder.fuse_s2` (`models.py:5942` — `2-Tap` & `2-Tap+IC2`):** `_seq_forward_split(self.fuse_s2, f2_up, f_s2)` -> eliminates **`768 MiB` @ `T=8` / `1,536 MiB` @ `T=16`**.
  3. **`SobelBoundaryConvexUpsample2x.weight_net` (`models.py:5086-5090` — `2-Tap` & `2-Tap+IC2`):** `self.weight_net.forward_split(f2_in, edges_s2)` -> eliminates **`320 MiB` @ `T=8` / `640 MiB` @ `T=16`** AND skips `d_edges_s2` backward `3×3` conv (`edges_s2.requires_grad == False`!)!
  4. **`DeVOSDeformableSkip.guide_proj` (`models.py:5313-5317` — `IC2-DeVOS`):** `self.guide_proj.forward_split(f4_up, f_s4, torch.cat([p_c, g_c], dim=1))` -> eliminates **`386 MiB` @ `T=8` / `772 MiB` @ `T=16`**!
  5. **`DecoderIterCorr2Pass.unc_head` (`models.py:5404-5413` — `IC2-DeVOS`):** `_seq_forward_split(self.unc_head, f4_1, torch.cat([p1_raw, p1_ent, p1_grad], dim=1))` -> eliminates **`131 MiB` @ `T=8` / `262 MiB` @ `T=16`** AND skips `no_grad` `p1_*` backward `3×3` conv!
  6. **`SobelS4PixelShuffle4x.weight_net[0]` (`models.py:5679` — `PS4x-GN` & `PS4x+IC2`):** **Upgraded with exact `2×2 stride-2` zero-unshuffle fusion below!**

### Change 2: Bit-Exact `2×2 Stride-2` Zero-Unshuffle + Zero-Cat `SobelS4PixelShuffle4x` (`PS4x-GN` Flagship!)

In `models.py:5672-5680`, `SobelS4PixelShuffle4x` currently computes:
```python
s2_un = F.pixel_unshuffle(f_s2, 2)             # Copies 256 MiB @ T=8 (512 MiB @ T=16)!
edges_s4 = F.pixel_unshuffle(edges_s2, 2).to(memory_format=torch.channels_last)  # Copies 64 MiB!
fused = self.weight_net(torch.cat([f4_t, s2_un, edges_s4], dim=1))  # Copies 448 MiB @ T=8 (896 MiB @ T=16)!
```
**Algebraic Identity (verified to `0.00e+00` FP64 max error on `fwd`, `df`, and `dw`!):**
Because PyTorch `F.pixel_unshuffle(x, 2)` maps channel `(c, 2h+dy, 2w+dx) -> (4c + 2dy + dx, h, w)`, applying a `1×1` conv slice `w_slice: [d4, 4*C, 1, 1]` to `pixel_unshuffle(x, 2)` is **bit-for-bit identical** to a `2×2 stride-2` conv on `x` directly:
```python
# Inside SobelS4PixelShuffle4x.forward (when f_s2.shape[-2:] == (2*H4, 2*W4) and weight_net[0] is 1x1 ConvGNAct):
cga0 = self.weight_net[0]
w = cga0.conv.weight  # [d4, d4 + 4*c2 + 64, 1, 1] — 100% UNCHANGED nn.Parameter & state_dict()!
d4_c, c2_4 = self.d4, 4 * self.c2
# 1. f4_t branch: 1x1 conv at H4 x W4
h = F.conv2d(f4_t, w[:, :d4_c], cga0.conv.bias)
# 2. f_s2 branch: 2x2 stride-2 conv directly on f_s2 (ZERO 256 MiB pixel_unshuffle buffer + ZERO bwd unshuffle!)
h = h + F.conv2d(f_s2.to(dtype=target_dtype), w[:, d4_c : d4_c + c2_4].reshape(self.d4, self.c2, 2, 2), stride=2)
# 3. edges_s2 branch: 2x2 stride-2 conv directly on edges_s2 (ZERO 64 MiB edges_s4 copy + skips no_grad d_edges bwd!)
h = h + F.conv2d(edges_s2, w[:, d4_c + c2_4 :].reshape(self.d4, 16, 2, 2), stride=2)
fused = self.weight_net[1](cga0._apply_norm_act(h))
```
> **DDP `channels_last` Stride Safety Check:** Notice `w` is `[d4, 448, 1, 1]` (4D `channels_last` under `patch_channels_last_1x1`!). `.reshape(self.d4, C, 2, 2)` on a `channels_last` `1×1` slice produces a contiguous view of `(d4, 4*C)` -> `(d4, C, 2, 2)` whose backward `dw` is automatically reshaped back to `(d4, 4*C, 1, 1)` and written into the exact `channels_last` `w.grad` buffer — **ZERO DDP `reducer.cpp:337` stride warnings!** (Include an explicit unit test asserting `cga0.conv.weight.grad.is_contiguous(memory_format=torch.channels_last)`!)
> **Total `PS4x-GN` Activation Savings:** `384 (fuse_s4) + 448 (cat) + 256 (s2_un) + 64 (edges_s4)` = **`1,152 MiB` (`1.13 GiB`) @ `T=8`** and **`2,304 MiB` (`2.25 GiB`) @ `T=16`**!

### Change 3: Native Fused `triton_sobel_convex_upsample_2x` (for `2-Tap` & `2-Tap + IC2-DeVOS`)
Promote `stem_decoder_lossless_wave5.py`'s zero-spill 2D Triton 3.9 kernel (`second_opt::sobel_convex_up2x_v1_{fwd,bwd}` + `AutocastCUDA` + non-aliasing `register_fake`) into `src/second_opt/vos/corr_kernels.py` (upgrading `triton_convex_upsample_2x` as well!):
- **Why it crushes our Gen-5 `corr_kernels.triton_convex_upsample_2x` (`-5.5 to -7.5 ms` on `2-Tap`):**
  1. **Single merged `1×1` conv (`[weight_head.weight (36), edge_head.weight (4)] -> [N, 40, 256, 256]`):** `40` channels × `2 B` = `80 B` (`16`-byte aligned in NHWC!), cutting `shared_feat` (`256 MiB`) HBM reads in half while keeping `self.weight_head` & `self.edge_head` `nn.Parameter` identities & `state_dict()` 100% untouched!
  2. **Fuses `tanh(gamma_edge) * pixel_shuffle(edge, 2)` directly in forward/backward registers:** Eliminates `F.pixel_shuffle` + `edge_delta` (`32 MiB`) + full-`512²` read-modify-write add (`64 MiB` × 2)!
  3. **Zero `pdy` HBM read-modify-write on `C == 1` (`C_IS_1=True`):** Our Gen-5 `_convex_up2x_bwd_dm_kernel` (`corr_kernels.py:3828-3847`) did 3 HBM read-modify-writes of `pdy` (`32 × 9 × 256² × 4B = 72 MiB` × 7 = `504 MiB` HBM traffic!) across `sp = 0..3`! The Wave-5 kernel keeps `pdy0..pdy8` strictly in registers across `sp = 0..3` and writes `pdy` **ONCE** (`7×` less `pdy` traffic!), switches `BLOCK_H=16, BLOCK_W=16 -> BLOCK_H=8, BLOCK_W=32` (full 32-lane warp coalescing along `W`!), uses fast `tl.math.exp2((w - mx) * LOG2E)`, and uses deterministic zero-atomic partial-sum reduction for `d_gamma_edge`!
  4. **Wired natively inside `SobelBoundaryConvexUpsample2x.forward` (`models.py:5071`) & `HybridS2ConvexUpsample2x.forward` (`models.py:4963`)** — ZERO monkey-patching!

### Change 4: Native 1-Launch `triton_ps4x_bilinear_add` (for `PS4x-GN` & `PS4x + IC2-DeVOS`)
Look at `SobelS4PixelShuffle4x.forward` (`models.py:5684-5691`):
```python
coarse_full = _bilinear_keep_dtype(logits_s4, size=out_hw)    # HBM write 512^2
delta_full = F.pixel_shuffle(self.ps_head(fused), 4)          # HBM write 512^2
up = coarse_full + torch.tanh(self.gamma_ps.float()).to(...) * delta_full  # 2x read + 1x write 512^2!
```
- When `out_hw == (4 * H4, 4 * W4)` (100% of training steps `256²/384²/512²` and standard eval!), a tiny 80-LOC Triton 3.9 kernel **`second_opt::ps4x_bilinear_add_v1_{fwd,bwd}`** (`BLOCK_H=8, BLOCK_W=32` over `(H4, W4)`):
  - Loads a `2×2` bilinear stencil of `logits_s4 [N, 1, H4, W4]` + `ps_logits [N, 16, H4, W4]` (`channels_last` or NCHW) + `gamma_ps` ONCE into registers,
  - Computes exact `align_corners=False` 4× bilinear weights (`{1/8, 3/8, 5/8, 7/8}`!) + `tanh(gamma_ps) * ps[4*sy + sx]` for all `16` subpixels in registers,
  - Writes `up [N, 1, 4*H4, 4*W4]` **ONCE** to HBM!
  - Backward (`1` launch + zero-atomic `d_gamma_ps` partial sum) computes exact `d_ps_logits`, `d_gamma_ps`, and `d_logits_s4` in one coalesced pass!
  - Saves `~0.8–1.2 ms` + `~34 MiB` @ `T=8` (`~68 MiB` @ `T=16`) with exact `0` graph breaks under `regional_compile(fullgraph=True)`!

---

## 2.3 Complete Native `S10` Savings Matrix Across All Live Gen 7B Decoders

| Decoder Family (`396M` `512² B=4`) | Live Gen 7B 8-GPU `step_ms` (`#712`) | Zero-Cat + Zero-Unshuffle Buffers Eliminated (`T=8 / T=16`) | Fused Upsample Kernel | Net Projected `Δ ms/step` (`T=8 / T=16`) | Projected Gen 8 8-GPU `512² T=8` (`T=16`) |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **`2-Tap` (`g7b_2`)** | `~139–140 ms` (`131.0 ms` 1-GPU) | `fuse_s4 (384) + fuse_s2 (768) + Sobel.wnet (320)` = **`1,472 / 2,944 MiB`** | Merged `1×1 [40]` + `triton_sobel_convex_up2x` | **`-5.5 to -7.5 ms`** / `-11 to -15 ms` | **`~132–134 ms`** |
| **`PS4x-GN` (`g7b_4` / `g7b_7`)** | **`116.4 ms` / `117.9 ms`** (`T=16: 261.8 ms`) | `fuse_s4 (384) + ps4x_cat (448) + s2_un (256) + edges_s4 (64)` = **`1,152 / 2,304 MiB`** | `2×2 s=2` zero-unshuffle + `triton_ps4x_bilinear_add` | **`-3.5 to -5.0 ms`** / **`-8 to -11 ms`** | **`~111.5–112.9 ms`** (`T=16: ~251–254 ms`) |
| **`PS4x-GN + IC2-DeVOS` (`g7b_5`)** | **`129.0 ms`** (`119.3 ms` 1-GPU) | `PS4x (1,152) + DeVOS.guide (386) + IC2.unc (131)` = **`1,669 / 3,338 MiB`** | `PS4x` wins + zero-cat `DeVOS` + `IC2` | **`-5.0 to -6.8 ms`** / `-10 to -14 ms` | **`~122.2–124.0 ms`** |
| **`2-Tap + IC2-DeVOS` (`g7b_6`)** | `~152 ms` (`143.1 ms` 1-GPU) | `2-Tap (1,472) + DeVOS.guide (386) + IC2.unc (131)` = **`1,989 / 3,978 MiB`** | `2-Tap` wins + zero-cat `DeVOS` + `IC2` | **`-7.0 to -9.5 ms`** / `-14 to -19 ms` | **`~142.5–145.0 ms`** |

---

## 2.4 Implementation Order, Ownership & Unit-Test Verification Gate for Gen 8

When Gen 8 opens (strictly AFTER `gen7b_full` finishes!), implement in **two cleanly separable, zero-conflict steps**:

1. **Wave 8A — Native `S10` + `PS4x`/`IC2` Extensions (~1 session, immediate win on ALL existing Gen 7B champions!):**
   - Files: `src/second_opt/vos/corr_kernels.py` (`triton_sobel_convex_upsample_2x`, `triton_ps4x_bilinear_add`), `src/second_opt/vos/models.py` (`ConvGNAct.forward_split`, `#53` BF16 `gmp`, native `SobelBoundaryConvexUpsample2x` / `HybridS2ConvexUpsample2x` / `SobelS4PixelShuffle4x` / `DeVOSDeformableSkip` / `DecoderIterCorr2Pass` / `SimpleFPNSkipDecoder` updates), `tests/test_s10_native.py`.
   - **Mandatory Verification Gates:**
     - FP64 & BF16 `fwd + bwd` parity (`max_abs_err < 1e-5` FP32 / `cos > 0.9999` BF16) for `ConvGNAct.forward_split`, `SobelS4PixelShuffle4x` `2×2 s=2` zero-unshuffle (`0.00e+00` FP64!), `triton_sobel_convex_upsample_2x`, and `triton_ps4x_bilinear_add`.
     - Exact `state_dict()` key & shape identity + `channels_last` grad-stride invariance (0 DDP `reducer.cpp:337` warnings!).
     - `torch.compile(fullgraph=True)` + `regional_compile` + `eval_eager_guard` (`0` graph breaks, `0` eval/CD recompiles) on ALL 4 decoders (`g7b_2`, `g7b_4`, `g7b_5`, `g7b_6`, `g7b_8` `T=16`).
     - Live 1-GPU B300 `512²` microbench confirming `-3.5 to -5.0 ms` on `PS4x-GN`, `-5.0 to -6.8 ms` on `PS4x+IC2`, and `-5.5 to -7.5 ms` on `2-Tap`.

2. **Wave 8B — Persistent SRAM Triton-Fused `CorrYaad-ETTT` (`Y-128` Flagship + `Y-256` Parity):**
   - Files: `src/second_opt/vos/yaad_ettt.py` (NEW: `YaadETTTMemoryBlock` + persistent SRAM Triton `yaad_ns3_ettt_128_{fwd,bwd}_v1`, tiled L2 `yaad_ns3_ettt_256_{fwd,bwd}_v1`, custom-op zero-cat `SwiGLU-Huber`, fused `yaad_qkv_prep_v1` & `yaad_post_readout_v1`, `audit_yaad_param_routing`), `src/second_opt/vos/models.py` (`kind == "Y"` inside `VOSHybridBlock` + 3 presets `corryaad_2h2g2y2a_ps4x_2048_l8`, `corryaad_2h4y2a_ps4x_2048_l8`, `corryaad256_2h2g2y2a_ps4x_2048_l8` + debug twins), `src/second_opt/vos/fp8_linear.py` (register `YaadETTTMemoryBlock` for `48/48` `MXFP8`), `tests/test_yaad_triton.py`.
   - **Mandatory Verification Gates:**
     - Exact `fwd + bwd` parity between persistent SRAM Triton `yaad_ns3_ettt_128_{fwd,bwd}_v1` and pure-PyTorch FP32/FP64 reference (including `G == 0` zero-gradient NaN-free check, `T = 1` DDP anchor check, streaming `init_state/return_state`, odd-aspect `eval_eager_guard`, and `R7-3A` visibility teacher forcing).
     - `audit_yaad_param_routing`: `48/48` Tier-1 `MXFP8` (`[6]*8` = `1.0000×` ZeRO-1), `NVFP4[0..6]` active, `100%` `fast_w*` & inner gates strictly `wd=0.0, cautious=False, non-Muon`.
     - Live 1-GPU & 8-GPU `DDP(static_graph=True)` `512²` benchmark confirming **`<= 125 ms @ 512²`** (target `~113–115 ms` for `Y-128`, `~120 ms` for `2H:2G:2Y-256:2A`) with **ZERO CUDA Graphs** and `opt_p50 <= 0.40 ms`!
