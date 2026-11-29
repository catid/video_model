# Gen 7B (`600.0 s` Mega-Showdown) Line-by-Line Promotion Plan: `S9` Lossless `fused_gn_gelu` + Native Blackwell `NVFP4[0..6]` + `cuDNN 9.26 FP8 SDPA`

**Author:** `video-arch-scout`  
**Date:** 2026-11-29  
**Scope:** Board `#692` — Exact line-by-line native integration blueprint against our live post-Gen-7A `src/second_opt/vos/` codebase for **Gen 7B (`600.0 s` `8× B300` Mega-Showdown targeting `62–66%+` Primary / `82–85%+` Custom)**:
1. **Native `P1-K6` Lossless `fused_gn_gelu`** (`17/17` original `nn.GroupNorm` intact, **ZERO `RMSNorm2D`**, `fullgraph=True` `regional_compile` & DDP safe, plus native `DualPathS4PromptSkip` BF16 L2-norm without clobbering `SimpleFPNSkipDecoderV2` / `DeVOS` / `IterCorr`!);
2. **Native Blackwell `NVFP4[0..6]` MLPs (`min_m=10000`, `16×16` RHT + backward SR + Zero-Pass Fused `Add+RMSNorm+NVFP4`) + Step-90% BF16 Cooldown** integrated directly into `VOSHybridBlock._apply_norm2_mlp` (zero subclassing!) so it composes natively with `corrgdn2_3to1_asym_mfbank_2tap`, `2H:2G:4A` `AsymKV(min_hw=24)`, `SPRINT-VOS`, `GDN2-M3`, `DeVOS+IterCorr`, `W3-4` (`--overlap-trunk-opt`), `W3-1c` (`--shard-optimizer`), and `ShardedPowerModelEMA`;
3. **Enabling `cuDNN 9.26 FP8 SDPA` on `(8200, 2824)` (`ult3` `512² T=8 AsymKV`)** + exact **8-GPU `walnut` DDP / `regional_compile` / `ShardedPowerModelEMA` / OKLS-flush** trap guards!

**Audited Upstream Sources (`/home/catid/second/.cache/video_model_repo/`):**
- [WALNUT_GEN7_PROMOTION_SPEC.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/WALNUT_GEN7_PROMOTION_SPEC.md) (`2438512`)
- [ULTIMATE_S9_SHOWDOWN.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/deltatok_v5_active/results/ULTIMATE_S9_SHOWDOWN.md) (`ec5f145`, `f8b5f07`)
- [fused_gn_gelu.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/fused_gn_gelu.py) (`701f844`, `1,089` LOC)
- [nvfp4_mlp.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_mlp.py) (`1,121` LOC) & [nvfp4_fused_rmsnorm.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_fused_rmsnorm.py) (`895` LOC)
- [walnut_dropin/WALNUT_INTEGRATION_GUIDE.md](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/walnut_dropin/WALNUT_INTEGRATION_GUIDE.md) & [walnut_dropin/lifecycle_e2e.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/walnut_dropin/lifecycle_e2e.py) (`e761716`)

**Hard Standing Invariants (Zero Exceptions):**
- **100% From-Scratch (`external/autolabel_video/AGENTS.md`):** ZERO SAM-2.1 weights/teachers, ZERO DINOv2/DINOv3, ZERO Ego4D / EPIC-KITCHENS / AVA / HACS / PVSG.
- **Permanently Banned:** `RMSNorm2D` (`-3.28 pp` Pri HMM / `-3.19 pp` Cust Micro) and `QuACK RMSNorm` (8+ min CuTeDSL JIT val hang). **Keep `17/17` original `nn.GroupNorm` intact!**
- **Do NOT import `gb300_speedup_lab.walnut_dropin` or `TrunkCUDAGraph` directly into `walnut` `8× B300` DDP:**
  1. `walnut_dropin` monkey-patches `SimpleFPNSkipDecoder.forward` (`fused_gn_gelu.py:1077`), which would **silently destroy our Gen 7A `DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, `pixelshuffle_4x`, `slot_fn_s4`, and `aux0_override`**!
  2. `TrunkCUDAGraph` clones every block's parameter gradients (`~3.2 GB/step`), breaking `8× B300` DDP bucket overlap and regressing `+2.7–3.3 ms @ 512²` ([gen7_s8_sprint_yaad_audit.md §2.2](file:///home/catid/second/docs/gen7_s8_sprint_yaad_audit.md#L45-L58)) — whereas native `VOSHybridBlock` + `regional_compile` + `W3-4` (`--overlap-trunk-opt`) + `W3-1c` (`--shard-optimizer`) already runs x86_64 `walnut` faster than Grace ARM64 `S8-CG` with full DDP overlap!
  3. **Promote the exact silicon winners NATIVELY into `src/second_opt/vos/`:** `fused_gn_gelu` + `NVFP4[0..6]` + `cuDNN 9.26 FP8 SDPA (incl. 8200×2824)`!

---

## 0. Why Gen 7B (`S9` `fused_gn_gelu` + `NVFP4[0..6]` + `cuDNN FP8 SDPA`) Is a Proven Simultaneous Speed + VRAM + Accuracy Multiplier

Verified across **two independent controlled pairwise A/B proofs** in [ULTIMATE_S9_SHOWDOWN.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/deltatok_v5_active/results/ULTIMATE_S9_SHOWDOWN.md#L51-L59) (`180 s`, `1,883`-track Dual-Val, `17/17` original `GroupNorm`, `0` recompiles, `all_finite=True`, `0.0` EMA restore diff):

| Controlled Pair (Exact Same Base Model & Recipe) | Δ Steps (`180s`) | Δ `512²` ms | Δ VRAM | Δ Pri Raw | Δ Pri Occ@50 | **Δ Pri HMM** | **Δ Cust Macro** | **Δ Cust Micro** | Δ `DAVIS17` | Δ `reapp_J` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ult3` vs `ult1`** (100% Dense `AsymKV(min_hw=24)` + `NVFP4[0..6]` + `4× FP8 SDPA (8200,2824)`) | **`+16`** | **`-2.64 ms`** | `+0.001 GiB` | **`+0.53 pp`** | **`+0.51 pp`** | **`+0.39 pp`** (`40.60%` #1!) | **`+0.84 pp`** (`64.48%` #1!) | **`+0.54 pp`** (`65.20%` #1!) | **`+1.15 pp`** (`49.83%` #1!) | **`+1.97 pp`** (`23.89%` #1!) |
| **`ult2` vs `champ2`** (`3:1` SPRINT + `P1-K6 GN` + `NVFP4[0..6]` + `2× FP8 SDPA`) | **`+16`** | **`-3.02 / -4.94 ms`** | **`-1.21 GiB`** | **`+0.12 pp`** | **`+0.39 pp`** | **`+0.23 pp`** (`40.50%` #2!) | `-0.35 pp` | **`+1.02 pp`** (`65.02%` #2!) | **`+0.99 pp`** (`49.62%`) | **`+1.43 pp`** (`23.48%`) |
| **`S9` (`fused_gn_gelu`) vs `S8`** (pure lossless `GroupNorm` on `512²`) | `+~18` | **`-2.88 ms`** | **`-0.72 GiB`** | `0.00` *(lossless)* | `0.00` | `0.00` *(real loss `Δ=0.0024`)* | `0.00` | `0.00` | `0.00` | `0.00` |
| **`ult3` vs `ult4`** (`4× FA3D` Dense `AsymKV` vs SPRINT `2:2` under `NVFP4+FP8`) | `0` (`1434=1434`) | `+6.32 / -12.25 ms` | **`-0.57 GiB`** | **`+0.51 pp`** | **`+0.77 pp`** | **`+0.79 pp`** | **`+0.22 pp`** | **`+0.81 pp`** | **`+0.18 pp`** | **`+1.80 pp`** |

**Why `NVFP4[0..6]` + `RHT` + Backward `SR` + Step-90% BF16 Cooldown *Improves* Generalization (`+0.39 pp` HMM / `+1.97 pp` `reapp_J`) Instead of Hurting It:**
1. **`16×16` Orthogonal RHT** spreads heavy-tailed `ReLU²` activations evenly across 16-element E2M1 blocks (`+4–8 dB` SNR); **unbiased backward Stochastic Rounding (`cvt.rs.satfinite.e2m1x4.f32`)** acts as exact zero-mean gradient regularization during the high-LR plateau, then **Step-90% pure-BF16 cooldown** locks crisp final weights!
2. **`min_m = 10000`** keeps Stage-1 `256²` (`M = 8,224` Dense / `4,640` SPRINT) in high-precision **fused MXFP8** (zero early tiny-object quantization noise!), while engaging **NVFP4** on `384²` (`M = 18,464` / `10,400`), `512² T=8` (`32,800` / `18,464`), and **`512² T=16` (`65,568` / `34,848` — where `NVFP4` MLP FLOPs double!)**.
3. **Architecture Synergy on `walnut`:** `ult3` (`#1` all-time 5/5 Grand Slam) used `corrgdn2_v2` (`2H:2G:4A` + `AsymKV(min_hw=24)`), while `ult2` proved **`3:1` (`2H:4G:2A`) beats `2:2` by `+0.69 pp` HMM under SPRINT** (`40.50%` vs `39.81%`). On `walnut` `600.0 s`, combining `S9 + NVFP4[0..6] + FP8 SDPA` with our Gen 6E/7A winners (`MFBank(t_prev_vis)`, `2-Tap`, `DeVOS+IterCorr`, `v7_t16_real` native `T=16`, `W3-4` + `W3-1c`) unlocks **`~4,500–4,900` steps in `600.0 s`**!

---

## Part 1: Native `P1-K6` Lossless `fused_gn_gelu` (`17/17` Original `GroupNorm` Intact)

### 1.1 New Module: `src/second_opt/vos/fused_gn_gelu.py` (~890 LOC, Pure Native Port)
Port lines `1–946` of [gb300_speedup_lab/loss_corr/fused_gn_gelu.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/fused_gn_gelu.py#L1-L946) cleanly into **`src/second_opt/vos/fused_gn_gelu.py`** (renaming the custom op namespace from `gb300_loss_corr::` to **`second_opt::fused_gn_gelu_fwd`** and **`second_opt::fused_gn_gelu_bwd`**) — **DO NOT port `patch_fused_groupnorm_stem_decoder(..., patch_lossless_bf16_helpers=True)` or import `rmsnorm2d_stem_decoder.py`!**

1. **Exact Triton 3.9 Kernels Ported Verbatim (100% Bit-Exact FP32 Welford `GroupNorm` Math, Zero Atomics, SMEM `<= 16 KB`):**
   - `_nhwc_gn_stats_pass1_kernel`: Coalesced 128-byte NHWC BF16 Block-Welford with per-channel anchor shift (`shift_c`) preventing FP32 catastrophic cancellation even at `|mean| = 1e5, std = 1e-2`.
   - `_nhwc_gn_stats_merge_kernel`: Exact Chan parallel merge across `(SPLIT_HW, C_PER_G)` → FP32 `(mean, rstd)[N, G]`.
   - `_nhwc_gn_fwd_pass2_kernel`: Coalesced NHWC normalize + affine + optional exact (`erf`) or overflow-proof `tanh` GELU → BF16/FP32 output (eliminating BOTH `nn.GroupNorm`'s `537 MB` FP32 promotion AND the `ConvGNAct` pre-GELU activation buffer!).
   - `_nhwc_gn_bwd_pass1_kernel` + `_nhwc_gn_bwd_reduce_c1c2_kernel` + `_nhwc_gn_bwd_dwdb_kernel` + `_nhwc_gn_bwd_pass2_dx_kernel`: 2-pass zero-atomic backward recomputing `z = x_hat * w + b` + `GELU'(z)` in registers directly from BF16 `x` + tiny `(N, G)` FP32 `(mean, rstd)`!
2. **CRITICAL `regional_compile(fullgraph=True)` + `AutocastCUDA` Guard (Fix vs Upstream):**
   - Look at [fused_gn_gelu.py:80-83, 555](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/fused_gn_gelu.py#L80-L83): upstream checks `torch.is_autocast_enabled("cuda")` inside the Python wrapper and passes `out_dtype_code: int` into `_fused_gn_gelu_fwd_op`.
   - **Verify `AutocastCUDA` dispatch safety under PyTorch 2.15 `fullgraph=True` (`regional_compile.py:1532`):**
     - Add an explicit `AutocastCUDA` `torch.library.Library` registration (matching `fp8_fused.py:1057-1115` and `attention_3d.py:2643-2671`!) OR confirm `torch._dynamo` folds `torch.is_autocast_enabled("cuda")` into constant `out_dtype_code=1` (BF16) cleanly without a graph break — registering a pass-through `AutocastCUDA` impl on `second_opt::fused_gn_gelu_fwd` & `second_opt::fused_gn_gelu_bwd` (leaving `weight` & `bias` in FP32 while letting `out_dtype_code` control output dtype) guarantees **0 autocast fallback warnings AND 0 Dynamo graph breaks** across `stem`, `corr_enc`, `mid_corr_block`, and `decoder`!
   - Preserve `dx_channels_last = bool(x.is_contiguous(memory_format=torch.channels_last))` in `_fused_gn_gelu_setup_context` so upstream `nn.Conv2d` backward receives exact `channels_last` `grad_output` (0 cuDNN layout-copy stalls, 0 DDP grad-stride mismatches!).
3. **Runtime Toggle (`USE_FUSED_GN_GELU` / Module Attribute):**
   - Expose `set_fused_gn_gelu_enabled(model: nn.Module, enabled: bool) -> int` toggling `mod._use_fused_gn_gelu = bool(enabled)` on `ConvGNAct` & `ConvNeXtBlock2D` (and any standalone `nn.GroupNorm` in `models.py`) so we can 1:1 A/B bisect `fused_gn_gelu=True` vs PyTorch `nn.GroupNorm` without changing a single `nn.Parameter`, `state_dict` key, or module class!

### 1.2 Exact Line-by-Line Edits in `src/second_opt/vos/models.py` (~55 LOC — Zero Monkey-Patching!)

1. **Lazy Module Loader (right next to `_get_fp8_fused()` near top of `models.py`):**
   ```python
   _FUSED_GN_MOD: Any = None
   def _get_fused_gn() -> Any | None: ...  # lazy import second_opt.vos.fused_gn_gelu (pre-warmed in regional_compile.py!)
   ```
2. **`ConvGNAct.forward` ([models.py:3810-3811](file:///home/catid/second/src/second_opt/vos/models.py#L3810-L3811)):**
   - Currently: `return self.act(self.norm(self.conv(x)))`.
   - Upgrade to:
     ```python
     def forward(self, x: torch.Tensor) -> torch.Tensor:
         h = self.conv(x)
         if getattr(self, "_use_fused_gn_gelu", True) and isinstance(self.norm, nn.GroupNorm) and isinstance(self.act, nn.GELU):
             fgn = _get_fused_gn()
             if fgn is not None:
                 return fgn.fused_groupnorm_gelu(
                     h, self.norm.weight, self.norm.bias,
                     num_groups=self.norm.num_groups, eps=self.norm.eps,
                     gelu_approximate=getattr(self.act, "approximate", "none"),
                 )
         return self.act(self.norm(h))
     ```
   - **Automatic Coverage (ZERO extra wiring needed!):** Instantly fuses ALL `ConvGNAct` sites across `HighResBoundaryStem`, `DualPathS4PromptSkip`, `SobelBoundaryConvexUpsample2x`, `SimpleFPNSkipDecoder`/`V2`, `corr_enc`, `mid_corr_block`, `DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, and `PixelShuffle4xHead` — keeping `isinstance(self.norm, nn.GroupNorm) == True`, exact `state_dict()` keys, exact `aux_no_wd` param routing, and exact `ShardedPowerModelEMA` parameter IDs!
3. **`ConvNeXtBlock2D.forward` ([models.py:3828-3832](file:///home/catid/second/src/second_opt/vos/models.py#L3828-L3832)):**
   - Replace `h = self.norm(h)` with:
     ```python
     if getattr(self, "_use_fused_gn_gelu", True) and isinstance(self.norm, nn.GroupNorm):
         fgn = _get_fused_gn()
         h = fgn.fused_groupnorm(h, self.norm.weight, self.norm.bias, num_groups=self.norm.num_groups, eps=self.norm.eps) if fgn is not None else self.norm(h)
     else:
         h = self.norm(h)
     ```
   - Covers every standalone `GroupNorm` in `s2_blk`, `s4_blk`, `fuse_s4`, `fuse_s2`, `up16_8`, and `corr_enc`!
4. **Audit of the 4 Lossless BF16 Stem/Decoder Helpers (LIVE CODE VERIFIED — DO NOT MONKEY-PATCH!):**
   - `HighResBoundaryStem.forward` ([models.py:3886-3905](file:///home/catid/second/src/second_opt/vos/models.py#L3886-L3905)): **ALREADY NATIVE** (zero-copy `p4` NHWC slice-add present!).
   - `SobelBoundaryConvexUpsample2x._compute_edges_s2` ([models.py:4709-4735](file:///home/catid/second/src/second_opt/vos/models.py#L4709-L4735)): **ALREADY NATIVE** (`triton_sobel_edges_s2` BF16 NHWC present!).
   - `SimpleFPNSkipDecoder.forward` ([models.py:5546-5615](file:///home/catid/second/src/second_opt/vos/models.py#L5546-L5615)): **ALREADY NATIVE** (`self._pure_bf16_interp` `_bilinear_keep_dtype` + Gen 7A `devos_skip` + `iter_corr` + `pixelshuffle_4x` + `slot_fn_s4`!). *Note: Verify `self._pure_bf16_interp` defaults to `True` in `SimpleFPNSkipDecoder.__init__` so BF16 `F.interpolate` is active by default!*
   - **`DualPathS4PromptSkip.forward` ([models.py:4568-4582](file:///home/catid/second/src/second_opt/vos/models.py#L4568-L4582)) — ONLY MISSING HELPER (`~15 LOC` native upgrade!):**
     - Currently materializes `134 MB` FP32 `emb_raw.float()` at `:4569-4570`.
     - Replace lines `4568-4582` natively with `F.rms_norm(emb_nhwc, (sim_dim,), None, 1e-12 / float(sim_dim)) * inv_sqrt_d` under `torch.amp.autocast(device_type=..., enabled=False)` (exact algorithm from [rmsnorm2d_stem_decoder.py:221-255](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/rmsnorm2d_stem_decoder.py#L221-L255)), preserving `channels_last` NHWC output for `self.aff_fuse` (`ConvGNAct`)!
5. **Pre-Warm Global in `src/second_opt/vos/regional_compile.py` ([line 188](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L188)):**
   - Add `_vos_models._get_fused_gn()` right after `_vos_models._get_fp8_fused()` in `configure_dynamo_for_regional_compile()` so Dynamo sees an already-populated module global when tracing `stem`, `corr_enc`, and `decoder` (`0` graph breaks!).
   - Also check `CHANNELS_LAST_CONV_ATTRS` ([regional_compile.py:62-75](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L62-L75)): add `"mid_corr_block"` if it contains 2D convs (`ConvGNAct`) so `fused_gn_gelu` hits zero-copy NHWC there too!

---

## Part 2: Native Blackwell `NVFP4[0..6]` MLPs (`min_m=10000`, RHT+SR) + Zero-Subclass Integration

### 2.1 New Module: `src/second_opt/vos/nvfp4_mlp.py` (~780 LOC, Clean Native Port — ZERO Subclasses!)
Combine the verified Triton 3.9 kernels and autograd functions from [nvfp4_mlp.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_mlp.py#L1-L911) and [nvfp4_fused_rmsnorm.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_fused_rmsnorm.py#L1-L757) into a single clean native module **`src/second_opt/vos/nvfp4_mlp.py`** (namespace **`second_opt::nvfp4_quant_dual_v1`**, **`second_opt::nvfp4_quant_dual_auto_sr_v1`**, **`second_opt::fused_rmsnorm_nvfp4_quant_v1`**), **reusing our native `second_opt.vos.fp8_fused._rmsnorm_bwd_multi_v1`, `has_module_hooks`, `_resolve_cuda_compute_dtype`, and `fp8_linear.{FP8Linear, _ceil_div, _pad_up}`**!

1. **Core Kernels & Autograd Functions Ported:**
   - `get_rht16_matrix(device)` & `get_rht64_block_diag_bf16(device)` (cached orthogonal `16×16` RHT `Q = diag(s) @ H_16` & bit-exact `64×64` BF16 `block_diag(Q16×4)`).
   - `_nvfp4_fused_amax_kernel` + `_nvfp4_quant_dual_kernel` (128×64 Dual-Axis NVFP4 quantizer with Tensor-Core `Q64` RHT, `SWIZZLE_32_4_4` `float8_e4m3fn` scales, native Blackwell `sm_103` PTX `cvt.rn.satfinite.e2m1x2.f32` fwd & `cvt.rs.satfinite.e2m1x4.f32` unbiased backward SR, plus fused `FUSE_MODE=1` `ReLU²` fwd and `FUSE_MODE=2` `ReLU²` bwd!).
   - `_fused_rmsnorm_nvfp4_dual_kernel` (**Zero-Pass Exact RMSNorm Global Scale Theorem**: `s_glob_row = sqrt(D)*max|w|/2688`, `s_glob_col = 4*sqrt(D)*max|w|/2688` → **ZERO `amax` kernel, ZERO `134 MB` BF16 `h2` HBM write, `-0.94 GiB` saved across `blocks[0..6]`!**).
   - `_NVFP4ReLU2MLPFn` (`nvfp4_relu2_mlp`) AND `_FusedAddRMSNormNVFP4ReLU2MLPFn` (`fused_add_rmsnorm_nvfp4_relu2_mlp` — calls our native `fp8_fused._rmsnorm_bwd_multi_v1` in backward!).
   - Exact `AutocastCUDA` dispatch impls & non-aliasing `register_fake` on all 3 custom ops (keeping `norm2.weight` in FP32 in `_fused_rmsnorm_nvfp4_autocast_cuda`!).

2. **REQUIRED `8× B300` DDP UPGRADE #1 — Per-Rank Independent Backward SR Seed (`seed_nvfp4_sr_rank`):**
   - Upstream [nvfp4_mlp.py:773-779](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_mlp.py#L773-L779) initializes global `_SR_STEP_COUNTER = 1337` identically on every process — on `8× B300` DDP, that correlates SR rounding errors across all 8 ranks!
   - **Add `seed_nvfp4_sr_rank(rank: int, base_seed: int = 42) -> int`:**
     ```python
     def seed_nvfp4_sr_rank(rank: int, base_seed: int = 42) -> int:
         global _SR_STEP_COUNTER
         h = (1337 ^ ((int(base_seed) * 2654435761) & 0x7FFFFFFF) ^ (((int(rank) + 1) * 0x9E3779B9) & 0x7FFFFFFF)) & 0x7FFFFFFF
         _SR_STEP_COUNTER = h if h != 0 else 1337
         return _SR_STEP_COUNTER
     ```
   - Call `seed_nvfp4_sr_rank(ctx.rank, args.seed)` once during `train_vos.py` init → all 8 B300 ranks draw strictly independent unbiased SR rounding noise, reducing DDP-averaged gradient quantization variance by **`8×`** (`1/sqrt(8)` std) at **0.00 ms** cost!

3. **ZERO-SUBCLASS Configuration & Eligibility Helpers (`enable_nvfp4_mlp`, `set_nvfp4_enabled`, `can_use_fused_add_rmsnorm_nvfp4_mlp`, `can_use_nvfp4_relu2_mlp`):**
   - **Instead of mutating `mlp.__class__ = NVFP4ReLU2MLP` and `blk.__class__ = FusedNorm2NVFP4HybridBlock`**, simply stamp lightweight boolean/int attributes directly on `blk.mlp` for **`blocks[0 .. n_layers - skip_last_n_blocks - 1]`** (`blocks[0..6]` on `L=8`, leaving **`block 7`** untouched in MXFP8!):
     ```python
     mlp._nvfp4_enabled = True
     mlp._nvfp4_active = True
     mlp._nvfp4_min_m = int(min_m)        # default 10000! (MXFP8 @ 256^2, NVFP4 @ 384^2/512^2/T=16!)
     mlp._nvfp4_min_dim = int(min_dim)    # default 512
     mlp._nvfp4_use_rht = bool(use_rht)   # default True
     mlp._nvfp4_use_bwd_sr = bool(use_bwd_sr)  # default True
     ```
   - **Exact Eligibility Guard (`can_use_fused_add_rmsnorm_nvfp4_mlp(norm2, mlp, x, M=None)`):**
     Returns `True` iff ALL hold:
     1. `getattr(mlp, "_nvfp4_enabled", False)` and `getattr(mlp, "_nvfp4_active", False)` and `mlp.training`
     2. `x.is_cuda`, `x.dtype in (torch.bfloat16, torch.float32)`, `D <= 4096`, `D % 64 == 0`
     3. `getattr(mlp, "w3", None) is None` (`ReLU²` MLP only!)
     4. `w1, w2 = mlp.w1, mlp.w2` are `FP8Linear` with **`w1.fp8_enabled and w2.fp8_enabled`** (auto-disables on `set_fp8_enabled(raw_model, False)`!), `bias is None`, `in_features % 64 == 0`, `out_features % 64 == 0`, `min(K, H) >= mlp._nvfp4_min_dim`
     5. `not has_module_hooks(norm2) and not has_module_hooks(mlp) and not has_module_hooks(w1) and not has_module_hooks(w2)`
     6. **`m_rows >= max(int(mlp._nvfp4_min_m), int(w1.fp8_cfg.min_m))`** (`>= 10,000` by default!)
     7. `_is_blackwell_cuda(x.device)` (`sm_100+` hardware PTX & `F.scaled_mm` `BlockWise1x16` support!).
   - **`set_nvfp4_enabled(model: nn.Module, enabled: bool) -> int`:** Toggles `mod._nvfp4_active = bool(enabled)` on all `VOSMLP` modules with `_nvfp4_enabled=True` (`0` recompiles, `0` class mutations!).
   - **Automatic Fallback Table (`min_m = 10000`, `mbs = 4`, `n_prefix = 8`):**

| Stage / Mode | `M` (`mbs=4`) | `blocks[0..6]` MLP Path | `block 7` MLP Path | `wq/wk/wv/wo` Mixers |
| :--- | :---: | :--- | :--- | :--- |
| **`256² T=8` Dense / `AsymKV(min_hw=24)`** | `8,224` (`<10k`) | **Fused `Add+RMSNorm+MXFP8`** | Fused `Add+RMSNorm+MXFP8` | Dense Fused MXFP8 (`min_hw=24`!) |
| **`256² T=8` SPRINT (`50%`)** | `4,640` (`<10k`) | **Fused `Add+RMSNorm+MXFP8`** | Fused `Add+RMSNorm+MXFP8` | Sparse Fused MXFP8 |
| **`384² T=8` Dense / `AsymKV`** | `18,464` (`>=10k`) | **Fused `Add+RMSNorm+NVFP4`** (`RHT+SR`) | Fused `Add+RMSNorm+MXFP8` | Fused `AsymKV` MXFP8 |
| **`384² T=8` SPRINT (`50%`)** | `10,400` (`>=10k`) | **Fused `Add+RMSNorm+NVFP4`** (`RHT+SR`) | Fused `Add+RMSNorm+MXFP8` | Sparse Fused MXFP8 |
| **`512² T=8` Dense / `AsymKV`** | `32,800` (`>=10k`) | **Fused `Add+RMSNorm+NVFP4`** (`RHT+SR`) | Fused `Add+RMSNorm+MXFP8` | Fused `AsymKV` MXFP8 + **`FP8 SDPA`** |
| **`512² T=8` SPRINT (`50%`)** | `18,464` (`>=10k`) | **Fused `Add+RMSNorm+NVFP4`** (`RHT+SR`) | Fused `Add+RMSNorm+MXFP8` | Sparse Fused MXFP8 + **`FP8 SDPA`** |
| **`512² T=16` Dense / `AsymKV`** | `65,568` (`>=10k`) | **Fused `Add+RMSNorm+NVFP4`** (`RHT+SR`) | Fused `Add+RMSNorm+MXFP8` | Fused `AsymKV` MXFP8 + **`FP8 SDPA`** |
| **`512² T=16` SPRINT (`50%`)** | `34,848` (`>=10k`) | **Fused `Add+RMSNorm+NVFP4`** (`RHT+SR`) | Fused `Add+RMSNorm+MXFP8` | Sparse Fused MXFP8 + **`FP8 SDPA`** |
| **Step-90% BF16 Cooldown (`progress >= 0.90`)** | Any | **Pure BF16 (`norm2.add_norm + F.linear`)** | Pure BF16 | Pure BF16 + BF16 SDPA |
| **Mid-Run / Final Eval (`model.eval()`)** | Any | **Pure BF16** | Pure BF16 | Pure BF16 + BF16 SDPA |

### 2.2 Exact Line-by-Line Wiring in `src/second_opt/vos/models.py` (~22 LOC — Automatically Covers Dense, `AsymKV`, `SPRINT`, AND `GDN2-M3`!)

Look how clean our post-Gen-7A architecture already is: **BOTH** dense `VOSHybridBlock` ([models.py:4131](file:///home/catid/second/src/second_opt/vos/models.py#L4131)) **AND** sparse `SPRINT-VOS` ([sprint_vos.py:1961](file:///home/catid/second/src/second_opt/vos/sprint_vos.py#L1961)) call **`VOSHybridBlock._apply_norm2_mlp(x_base, mix_delta, dp)`**!

1. **Add lazy `_get_nvfp4_mlp()` helper** next to `_get_fp8_fused()` in `models.py`.
2. **In `VOSHybridBlock._apply_norm2_mlp` ([models.py:4131-4161](file:///home/catid/second/src/second_opt/vos/models.py#L4131-L4161)):**
   Insert Priority-1 NVFP4 dispatch right BEFORE `fp8f = _get_fp8_fused()`:
   ```python
   nv4 = _get_nvfp4_mlp()
   if nv4 is not None and nv4.can_use_fused_add_rmsnorm_nvfp4_mlp(self.norm2, self.mlp, x_base):
       x_sum, mlp_out = nv4.fused_add_rmsnorm_nvfp4_relu2_mlp(
           x_base,
           mix_delta,
           self.norm2.weight,
           self.mlp.w1.weight,
           self.mlp.w2.weight,
           eps=float(self.norm2.eps),
           use_rht=bool(getattr(self.mlp, "_nvfp4_use_rht", True)),
           use_bwd_sr=bool(getattr(self.mlp, "_nvfp4_use_bwd_sr", True)),
       )
       return x_sum + _drop_path(mlp_out, dp, self.training)
   ```
   - **Zero code changes needed in `sprint_vos.py`!** Because `sprint_vos.py:1961` calls `orig_blk._apply_norm2_mlp(xc, mix_cat, dp)` directly, **ALL `SPRINT` blocks `[1..6]` + dense `blk0`** automatically execute fused `Add+RMSNorm+NVFP4` while **`blk7`** automatically stays fused `Add+RMSNorm+MXFP8`!
3. **In `VOSMLP.forward` ([models.py:3850-3856](file:///home/catid/second/src/second_opt/vos/models.py#L3850-L3856)):**
   Insert standalone fallback right BEFORE `fp8f.can_use_fused_relu2_mxfp8_mlp`:
   ```python
   nv4 = _get_nvfp4_mlp()
   if nv4 is not None and nv4.can_use_nvfp4_relu2_mlp(self, x):
       return nv4.nvfp4_relu2_mlp(
           x, self.w1.weight, self.w2.weight,
           use_rht=bool(getattr(self, "_nvfp4_use_rht", True)),
           use_bwd_sr=bool(getattr(self, "_nvfp4_use_bwd_sr", True)),
       )
   ```
   - Ensures standalone `VOSMLP` tests and any non-fused caller respect `_nvfp4_enabled` identically!

---

## Part 3: `cuDNN 9.26 FP8 SDPA` `(8200, 2824)` Unlock + `train_vos.py` Lifecycle Wiring

### 3.1 Exact 3-Line Unlock for `ult3` `512² T=8 AsymKV` (`(8200, 2824)`) in `attention_3d.py` & `train_vos.py`
Verified directly in live post-Gen-7A [attention_3d.py:2788-2816](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2788-L2816) and [train_vos.py:3781-3809](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3781-L3809):
- Live `attention_3d.py` **ALREADY** has native `cudnn_fp8_sdpa` (`@torch.library.custom_op` + `AutocastCUDA` + `register_fake` + `_fa3d_cudnn_fp8_sdpa_dispatch`) AND `allow_asym_t8` parameter at `:2794`!
- **HOWEVER**, `allow_asym_t8` currently defaults to `False` (`:2794`), and `train_vos.py:3789` calls `_en_fn(raw_model, True)` without passing `allow_asym_t8=True` — which leaves `ult3`'s exact winning `(8200, 2824)` `512² T=8 AsymKV` FP8 SDPA plan **OFF**!
- **Exact Fix:**
  1. Add CLI flag `--fp8-sdpa-allow-asym-t8` (default **`True`** whenever `--fp8-sdpa` is set; plus `--no-fp8-sdpa-allow-asym-t8` escape hatch).
  2. In [train_vos.py:3789](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3789): call `enable_cudnn_fp8_sdpa(raw_model, True, allow_asym_t8=bool(getattr(args, "fp8_sdpa_allow_asym_t8", True)))`!
  3. **Verify `sprint_vos.py` calls `mixer._run_sdpa(...)` (or `_fa3d_cudnn_fp8_sdpa_dispatch`)** inside sparse `'A'` blocks so `ult2`-style `SPRINT` (`L_sub = 4,616 @ 512² T=8`, `8,712 @ 512² T=16`) hits native `cudnn_fp8_sdpa` automatically without needing `walnut_dropin`'s context manager!

### 3.2 Exact `train_vos.py` CLI Flags, Init Ordering & Step-90% BF16 Cooldown Wiring

1. **New CLI Args (near `--fp8-sdpa` in `train_vos.py`):**
   - `--fused-gn-gelu` / `--no-fused-gn-gelu` (`bool`, default `True` for Gen 7B — 100% lossless `GroupNorm`!)
   - `--nvfp4-mlp` (`bool`, default `False` — opt-in per run in JSON study spec!)
   - `--nvfp4-min-m` (`int`, default **`10000`** — proven sweet spot from `ult2`/`ult3`!)
   - `--nvfp4-skip-last-n` (`int`, default **`1`** — keeps `block 7` in MXFP8!)
   - `--nvfp4-no-rht` / `--nvfp4-no-bwd-sr` (`bool`, default `False` — diagnostic ablations only!)
   - `--fp8-cd-flush-okls` (`str`, default `"auto"`, choices `{"auto", "always", "never"}`).

2. **Exact Initialization Order in `train_vos.py` ([lines 3770–3970](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3770-L3970)):**
   1. `raw_model = build_vos_model(...).to(ctx.device)` + `broadcast_model_state(raw_model, src=0)` (strictly `stem_norm="gn"` — **assert `0` `RMSNorm2D` modules!**).
   2. `set_fused_gn_gelu_enabled(raw_model, bool(args.fused_gn_gelu))` (preserves `17/17` `nn.GroupNorm` & `nn.Parameter` IDs!).
   3. `convert_vos_trunk_to_fp8(raw_model, fp8_cfg, ...)` (`48/48` MXFP8 `FP8Linear` — MUST happen before `enable_nvfp4_mlp` and before `partition_vos_model` / `DDP` / `EMA`!).
   4. If `args.nvfp4_mlp`:
      - Assert `fp8_enabled and fp8_cfg.recipe == "mxfp8"` (so `w1/w2` are `FP8Linear` with `fp8_enabled` BF16 cooldown toggle & `M < 10000` MXFP8 fallback!).
      - Call `seed_nvfp4_sr_rank(ctx.rank, args.seed)` (independent per-rank SR!).
      - Call `nvfp4_stats = enable_nvfp4_mlp(raw_model, skip_last_n_blocks=int(args.nvfp4_skip_last_n), min_m=int(args.nvfp4_min_m), use_rht=not args.nvfp4_no_rht, use_bwd_sr=not args.nvfp4_no_bwd_sr)` → assert `nvfp4_stats["enabled"] == 7` on `L=8` and `block 7` remains MXFP8!
   5. If `args.fp8_sdpa`: `enable_cudnn_fp8_sdpa(raw_model, True, allow_asym_t8=bool(args.fp8_sdpa_allow_asym_t8))`.
   6. `patch_channels_last_1x1(raw_model)` + `compile_vos_regions(raw_model, ...)` (`regional_compile` compiles `stem`, `corr_enc`, `mid_corr_block`, `decoder` with `fused_gn_gelu` inside `fullgraph=True`; NEVER compiles `blocks`!).
   7. `DDP(raw_model, ...)` → `partition_vos_model` → `build_sharding_plan` (`1.0000×` `[6]*8` ZeRO-1!) → `create_vos_optimizer` (`W3-1c` + `W3-4`!) → `ShardedPowerModelEMA`!

3. **Exact Step-90% BF16 Cooldown Hook ([train_vos.py:4919-4945](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4919-L4945)) — Fixing the `0.895` Curvature Flush Catch!**
   ```python
   _drain_deferred_trunk(zero_matrix_grads=True)       # W3-4 barrier BEFORE precision switch!
   set_fp8_enabled(raw_model, False)                   # Disables 48x MXFP8 + auto-disables NVFP4 & cuDNN FP8 SDPA!
   if nvfp4_enabled:
       set_nvfp4_enabled(raw_model, False)             # Explicit belt-and-suspenders toggle (nvfp4=7 -> BF16)
   if req_fp8_sdpa:
       set_fp8_sdpa_enabled(raw_model, False)          # Explicit toggle (sdpa=2 or 4 -> BF16)
   fp8_active = False
   # Law #4 Guard (`WALNUT_GEN7_PROMOTION_SPEC.md` + `ULTIMATE_S9_SHOWDOWN.md:118`):
   # NEVER flush OKLS inside the final 6% (`progress >= 0.94`) or with <150 steps left (short 120s runs!),
   # BUT DO flush at Step-90% (`progress <= 0.91` with >=150 steps left, e.g. ~420-480 steps on 600s!)
   # especially when exiting NVFP4+FP8 -> BF16 (matches `ult2`/`ult3` `okls_refreshed=2`!).
   rem_steps = int(total_steps - step)
   if fp8_cd_flush_mode == "always":
       did_flush_fp8 = rem_steps >= 100
   elif fp8_cd_flush_mode == "never":
       did_flush_fp8 = False
   else:  # "auto"
       did_flush_fp8 = bool(
           (nvfp4_enabled and progress <= 0.915 and rem_steps >= 150)
           or ((not nvfp4_enabled) and progress < 0.895 and rem_steps >= 100)
       )
   if did_flush_fp8:
       _flush_optimizer_curvature(optimizer)
   ```
   - **Why this satisfies BOTH `#674` Rule #2 AND `ult2`/`ult3` Law #4:** On `120 s` short screens (`rem_steps < 100`), it does NOT flush late; on `600.0 s` Mega-Showdowns (`~450` steps left at `progress=0.90`), it cleanly flushes stale NVFP4/FP8 Kronecker curvature (`okls_refreshed=2`) with `450` BF16 steps remaining to re-converge!

---

## Part 4: 8-GPU `walnut` DDP / `regional_compile` / `ShardedPowerModelEMA` / `W3-4` Trap Audit

| # | Potential 8-GPU `walnut` Trap | Root Cause | Exact Guard in This Plan |
| :---: | :--- | :--- | :--- |
| **1** | **Silent Deletion of Gen 7A `DeVOS` / `IterCorr` / `PixelShuffle4x`** | Calling upstream `patch_fused_groupnorm_stem_decoder(..., patch_lossless_bf16_helpers=True)` overwrites `SimpleFPNSkipDecoder.forward` with `_bf16_simple_fpn_decoder_forward`! | **NEVER monkey-patch `SimpleFPNSkipDecoder`!** Integrate `fused_gn_gelu` directly inside `ConvGNAct` & `ConvNeXtBlock2D`, and inline only the `15-LOC` `DualPathS4PromptSkip` BF16 L2-norm fix natively! |
| **2** | **Correlated Backward SR Across 8 GPUs** | Upstream `_SR_STEP_COUNTER = 1337` is identical on all 8 ranks → correlated E2M1 rounding errors across DDP AllReduce. | Call **`seed_nvfp4_sr_rank(ctx.rank, args.seed)`** at init → independent unbiased SR across 8 ranks (`8×` lower averaged quantization variance!). |
| **3** | **Dynamo Graph Break / Recompile on `fused_gn_gelu` Inside `regional_compile(fullgraph=True)`** | `stem`, `corr_enc`, `mid_corr_block`, `decoder` are compiled with `fullgraph=True`; lazy global import or missing `AutocastCUDA` impl can trigger graph break / recompile. | Pre-warm `_vos_models._get_fused_gn()` in `configure_dynamo_for_regional_compile()`, register explicit `AutocastCUDA` + `register_fake` on `second_opt::fused_gn_gelu_{fwd,bwd}`, and assert `dynamo_compile_count` delta == `0` across steady / BF16 CD / `eval_eager_guard`! |
| **4** | **`DDP(static_graph=True)` Mode Switch (`256² MXFP8 → 384² NVFP4 → Step-90% BF16`)** | Dense `ult3` runs `static_graph=True`, switching `blocks[0..6]` MLP backward across 3 different autograd implementations (though touching the exact same `(w2, w1, norm2)` leaves!). | **Explicitly gate on 8-GPU DDP** with `static_graph=True` across all 4 transitions (`256² → 384² → 512² → Step-90% BF16`). Keep `static_graph=False` auto-enforced for SPRINT (`ult2`) as already landed in Gen 7A! |
| **5** | **`W3-4` (`--overlap-trunk-opt`) + `W3-1c` (`--shard-optimizer`) + `ShardedPowerModelEMA` Races** | Any cached quantized weight or subclass param mutation breaks `ShardedPowerModelEMA.swap_in/out`, `SplitPhaseShardingPlan` (`[6]*8`), or deferred Phase-2 AllGather. | **Zero subclassing & zero weight caching:** `w1/w2` remain original `FP8Linear`, quantized fresh on each forward AFTER `_pre_trunk_wait_fn()`. `_drain_deferred_trunk(zero_matrix_grads=True)` executes right before `set_fp8_enabled(False)` / `set_nvfp4_enabled(False)`! |
| **6** | **Stale `eval_eager_guard` / Dynamic Cache Growth** | `_RHT16_MAT_CACHE` & `_RHT64_BF16_CACHE` are initialized lazily on first CUDA call; cuDNN FP8 SDPA caches execution plans per `(Lq, Lkv)`. | Pre-warm `get_rht16_matrix(device)` & `get_rht64_block_diag_bf16(device)` during `enable_nvfp4_mlp()` (constant `2`-entry cache, `0` growth); `cudnn_fp8_sdpa` auto-disables on `not mod.training`, so **0 cuDNN plans allocated during variable-aspect eval**! |
| **7** | **`NVFP4` Numerical NaN / Scale Overflow on `ReLU²` Spikes** | Without `16×16` RHT, heavy-tailed `ReLU²` activations clip E2M1 (`max=6.0`); without `Zero-Pass` `4×` col-axis margin (`nvfp4_fused_rmsnorm.py:199`), col-axis RHT can clip `s_blk_fp8` (`448.0`). | Keep **`use_rht=True`**, **`use_bwd_sr=True`**, **`skip_last_n_blocks=1` (`block 7` MXFP8)**, **`min_m=10000`**, and the exact **`1×` row / `4×` col** RMSNorm global-scale theorem (`nvfp4_fused_rmsnorm.py:198-199`) intact! |

---

## Part 5: Disjoint File Ownership, Unit-Test Matrix & Mandatory 8-GPU DDP Gate

### 5.1 Disjoint Implementation Plan (2 Clean Parallel Lanes After Gen 7A Screen!)

| Lane | Owned Files (Strictly Disjoint!) | Est. LOC | Verification |
| :--- | :--- | :---: | :--- |
| **Lane A: `P1-K6` Lossless `fused_gn_gelu` + `DualPathS4` BF16** | `src/second_opt/vos/fused_gn_gelu.py` *(new)*, `models.py` (`ConvGNAct`, `ConvNeXtBlock2D`, `DualPathS4PromptSkip`), `regional_compile.py` (pre-warm `_get_fused_gn`), `tests/test_fused_gn_gelu_native.py` *(new)* | `~970` | Bit-exact FP32 Welford parity (`max_diff <= 1e-2` BF16 / `1e-5` FP32 fwd & `dx/dw/db`), `17/17` `nn.GroupNorm` intact, `0` `RMSNorm2D`, `fullgraph=True` `0` breaks, `0` eval cache growth |
| **Lane B: Native `NVFP4[0..6]` + `(8200,2824)` FP8 SDPA + `train_vos.py`** | `src/second_opt/vos/nvfp4_mlp.py` *(new)*, `models.py` (`VOSMLP` + `VOSHybridBlock._apply_norm2_mlp` — coordinate 25-line hook after Lane A or keep disjoint!), `train_vos.py` (CLI + init + Step-90% CD + `allow_asym_t8=True`), `tests/test_nvfp4_mlp_native.py` *(new)* | `~860` | Exact RHT orthogonality, RTN + unbiased SR expectation check, zero-pass fused `Add+RMSNorm+NVFP4` vs standalone parity, `48/48` Tier-1 & `1.0000×` ZeRO-1 `[6]*8`, per-rank SR seed check, `0.0` `ShardedEMA` restore diff |

### 5.2 Mandatory 1× B300 & 8× B300 DDP Gate Before Gen 7B `600.0 s` Mega-Showdown
1. **1× B300 Unit + Microbench Gate (`pytest -q tests/test_fused_gn_gelu_native.py tests/test_nvfp4_mlp_native.py`):**
   - Verify `fused_gn_gelu` saves **`-2.5 to -3.5 ms/step` & `-0.7+ GiB`** at `512² T=8` on `corrgdn2_3to1_asym_mfbank_2tap` with **`DeVOS + IterCorr`** intact!
   - Verify `NVFP4[0..6] (min_m=10000)` + `cuDNN FP8 SDPA (8200,2824)` saves **`-2.5 to -5.0 ms/step`** at `512² T=8` and **`-8 to -15 ms/step`** at `512² T=16` (`mbs=4`), with `all_finite=True`, `0` NaNs across 30 real `train_v6b` steps!
2. **8× B300 DDP Lifecycle Gate (24-step `torchrun --nproc_per_node=8`, BOTH Flagships!):**
   - **Gate A (`ult3`-style Dense Flagship, `DDP(static_graph=True)`):** `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (or `2H:2G:4A` twin) + `--fused-gn-gelu` + `--nvfp4-mlp --nvfp4-min-m 10000` + `--fp8-sdpa --fp8-sdpa-allow-asym-t8` + `--overlap-trunk-opt` (`W3-4`) + `--shard-optimizer` (`W3-1c`) + `--sharded-ema`:
     - Compressed stages: `256:8` (`MXFP8` + dense `min_hw=24`, steps 1–4) → `384:8` (`NVFP4` + `AsymKV`, steps 5–8) → `512:8` (`NVFP4` + `AsymKV` + `FP8 SDPA (8200,2824)`, steps 9–12) → `512:16` (`NVFP4` + `AsymKV` + `FP8 SDPA (16392,4872)`, steps 13–18) → **Step-90% BF16 CD** (`48 MXFP8 + 7 NVFP4 + 2/4 FP8 SDPA → BF16` + OKLS flush, steps 19–24) → **`ShardedPowerModelEMA.swap_in()` + `eval_eager_guard` variable-aspect eval**!
   - **Gate B (`ult2`-style `3:1` SPRINT Flagship, `DDP(static_graph=False)`):** Identical 24-step gate on `corrgdn2_sprint_3to1_mfbank_2tap_2048_l8` verifying `SPRINT -> Dense` (`step 17`) + `NVFP4/FP8 -> BF16` (`step 21`) + `ShardedEMA` eval!
   - **Pass Criteria (Zero Exceptions):** `0` NCCL hangs / `static_graph` errors, `17/17` `GroupNorm` / `0` `RMSNorm2D`, `48/48` Tier-1 / `1.0000×` ZeRO-1 `[6]*8`, `all_finite=True`, `0` steady/CD/eval Dynamo recompiles, `0` eval dynamic cache growth, `0.0` `ShardedEMA` restore diff, and measured `ms/step` improvement verified on all 8× B300s!

### 5.3 Recommended Gen 7B `600.0 s` Mega-Showdown Flagship Slots (Chasing `62–66%+` Pri / `82–85%+` Cust)
1. **Slot 1 (`ult3`-style Dense-Query `3:1` Super-Champion):** Gen 7A winning `corrgdn2_3to1_asym_mfbank_2tap` (`+ DeVOS+IterCorr` if Gen 7A green) + **`S9 fused_gn_gelu` + `NVFP4[0..6] (min_m=10000)` + `cuDNN FP8 SDPA (8200,2824 / 16392,4872)` + `v7_t16_real` Stage-4**!
2. **Slot 2 (`ult3`-style Dense-Query `2H:2G:4A` `4× FA3D` Twin):** Same full Gen 7B stack on `2H:2G:4A` (exact `ult3` macro ratio where `4× FP8 SDPA` gave `#1` all-time `40.60%` HMM / `64.48%` Cust Macro / `65.20%` Cust Micro / `49.83%` DAVIS!).
3. **Slot 3 (`ult2`-style `3:1` SPRINT `20%` CD Super-Champion):** `corrgdn2_sprint_3to1_mfbank_2tap` + **`S9 fused_gn_gelu` + `NVFP4[0..6]` + `cuDNN FP8 SDPA (4616/8200/8712)` + `v7_t16_real` Stage-4** (`#1` throughput `~4,700–4,900` steps & `#1 LVOS/mosev2`!).
4. **Slot 4 (Pure-MXFP8 `S9` Control Anchor):** Identical to Slot 1 **without** `--nvfp4-mlp` (`S9 fused_gn_gelu + MXFP8 + AsymKV(min_hw=24)`) to give a strict 1:1 `600.0 s` `8× B300` A/B proof of `NVFP4[0..6] + FP8 SDPA` at full `600 s` scale!
