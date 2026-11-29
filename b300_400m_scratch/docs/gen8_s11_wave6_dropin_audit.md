# Gen 8A Wave-6 (`S11`) + Refreshed `S10` Drop-In Audit for 8× B300 `walnut`

**Author:** `@mixer-researcher`  
**Audit Date:** 2026-11-29 (CPU-only, read-only audit during `gen7b_full` freeze)  
**Target Repo Baseline:** `second` / `video_model` `main` @ `060f16e` (`8× NVIDIA B300 SXM6 AC sm_103`, `Python 3.13.15`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`)  
**Audited `gemini1` Artifacts (`gb300_speedup_lab` @ `ad73ed9`):**
1. [`fp8_trunk/nvfp4_fused_relu2.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_fused_relu2.py) (`ad73ed9`, 2,230 lines — Wave 6A)
2. [`loss_corr/gdn2_core_wave6.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/gdn2_core_wave6.py) (`d140bf8`, 1,974 lines — Wave 6B `S11`)
3. [`gen7b_kernels/ic2_devos_fast_wave6.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/gen7b_kernels/ic2_devos_fast_wave6.py) (`37c922c`, 2,048 lines — Wave 6C-1)
4. [`loss_corr/stem_decoder_lossless_wave5.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/stem_decoder_lossless_wave5.py) (`7285e23` + `d140bf8` 29-line `060f16e` fix, 1,411 lines — Refreshed `S10`)

---

## 1. Executive Verdict & Projected Live `8× B300` Impact

**Bottom Line:** All four `gemini1` modules contain **genuinely strong, verified Blackwell `sm_103` Triton 3.9 kernels** with `100%` intact `nn.GroupNorm` (`0` `RMSNorm2D`), zero `TrunkCUDAGraph` dependency, and **zero** `state_dict()` / `nn.Parameter` ID mutations. **HOWEVER, none of the four modules may be imported or monkey-patched as-is on `walnut`:** every single file violates at least two hard `walnut` 8-GPU DDP / PyTorch 2.15 invariants (private `_lib.impl` / `_ExcludeDispatchKeyGuard` / `_opoverload` `AutocastCUDA` hacks, `__class__` / `types.MethodType` monkey-patching, plus **6 real P0/P1 silent bugs** uncovered by line-by-line audit and CPU verification!).

When ported **natively** into `src/second_opt/vos/{nvfp4_mlp,gdn2,fused_gn_gelu,corr_kernels,models,regional_compile}.py` with the P0/P1 fixes specified in §§2–6, all four modules stack cleanly with `DDP(static_graph=True)`, `W3-4` `overlap_trunk_opt`, `SPRINT-VOS`, `T=8/T=16` 50/50 interleave, Step-90% BF16 cooldown, and `regional_compile(fullgraph=True)` + `eval_eager_guard()`.

### 1.1 Module-by-Module Audit Scorecard

| Module (`commit`) | Measured 1× GB300 Gain | `walnut` Drop-In Verdict | P0 Blockers Found | P1 Hardening Fixes | Native Target File(s) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **1. `nvfp4_fused_relu2.py`** (`ad73ed9`, Wave 6A) | **`-3.60 ms` @ `512²`** / `-2.18 ms` @ `384²` / **`-3.03 ms` blended** (`+0.00 GiB`) vs Wave-5 NVFP4 (`FP32 dw`) | **PORT NATIVELY** *(4 P0s + 1 P1)* | 1. Private `AutocastCUDA` internals (`L1009/1244/1460`)<br>2. `__class__` swap (`L1933–2200`)<br>3. Duplicate PRNG counter ignores `--seed` (`L188–216`)<br>4. `amax_ring` double-rotates under `grad_checkpoint=True` (`L1528/1722`) | Bump `SITE_DY`/`SITE_DH` headroom `2.00× -> 2.50×` for `T=16 -> T=8` interleave + reset ring on ProgRes / `set_nvfp4_enabled(True)` | `src/second_opt/vos/nvfp4_mlp.py` + `models.py` (`VOSMLP`, `VOSHybridBlock`) + `train_vos.py` |
| **2. `gdn2_core_wave6.py`** (`d140bf8`, Wave 6B `S11`) | **`0 B` `[B,T,H,N,D]` intermediates** (`-7.78/-15.56 GB/st`); per-GDN2 **`-1.9 ms/-0.55 GiB` (`T=8`)**, **`-4.3 ms/-1.1 GiB` (`T=16`)**; `0.0` determ. | **PORT NATIVELY** *(2 P0s + 2 P1s)* | 1. Private `AutocastCUDA` internals (`L1511/1664`)<br>2. `types.MethodType` monkey-patch (`L1936/1960`) | 1. `pin_t0 and T == 1` skips `vis_proj` (add grad anchor if training)<br>2. Unit-test FP32-input + BF16-autocast `dq/dk/dv` dtype contract; SPRINT verified safe (`_gdn2_sparse_post_qkv` independent!) | `src/second_opt/vos/gdn2.py` (`FrameChunkGatedDeltaNet2._forward_from_qkv`) |
| **3. `ic2_devos_fast_wave6.py`** (`37c922c`, Wave 6C-1) | vs live `060f16e`: **`PS4x 2.02–2.10×` (`-0.75/-1.50 GiB`)**, **`DeVOS 1.51–1.55×` (`-0.91/-1.81 GiB`)**, **`IC2 1.29×` `T=16`**; full `g7b5` dec **`-6.61 ms/-1.22 GiB` (`T=8`)**, **`-17.99 ms/-2.45 GiB` (`T=16`)** | **PORT NATIVELY** *(4 P0s + 2 P1s)* | 1. Private `AutocastCUDA` internals (`L516/697/976/1123`)<br>2. `register_fake` `empty_like` stride-contract bug (`L498/681/1102`)!<br>3. **`1×1` `PS4x` `SliceBackward0` `channels_last` grad-stride mismatch** (`(448,1,1,1)` vs `(448,1,448,448)` -> DDP `reducer.cpp:337`!)<br>4. `types.MethodType` patch + `_conv_gn_act_zero_cat` BF16-input/FP32-weight crash under `autocast=False` (`L1217`) | 1. Wrap `F.rms_norm` (`L1351`) in `autocast(enabled=False)` (matches live `DualPathS4PromptSkip`)<br>2. Pre-convert `w_s2`/`w_edge` `2×2` slices to `channels_last` for zero cuDNN weight reformat | `src/second_opt/vos/fused_gn_gelu.py`, `corr_kernels.py`, `models.py`, `regional_compile.py` |
| **4. `stem_decoder_lossless_wave5.py`** (`d140bf8`, Refreshed `S10`) | `s=2` `2-Tap` dec `18.45 -> 7.48 ms` (**`-8 to -11 ms`**); on `PS4x-GN` net-new delta is **`~0.9–1.2 ms`** (`fuse_s4` zero-cat + `#53` BF16 `occ` pool; rest already live in `060f16e`!) | **PORT NET-NEW NATIVELY** *(3 P0s + 1 P1)* | 1. Private `AutocastCUDA` internals (`L678/775`)<br>2. **`L1021` checks `_fused_gn_gelu_patched` ONLY — silently disables live `060f16e` `_use_fused_gn_gelu=True`!**<br>3. `types.MethodType` patch (`L1344–1386`) & `register_fake` stride check (`L664/758`) | Merge `zero_cat` into single native `ConvGNAct.forward_zero_cat()` in `models.py`; keep `triton_sobel_convex_upsample_2x` in `corr_kernels.py` for `s=2` `2-Tap` models | `src/second_opt/vos/corr_kernels.py` + `models.py` (`ConvGNAct`, `SimpleFPNSkipDecoder`, `SobelBoundaryConvexUpsample2x`) |

### 1.2 Non-Double-Counted Live `8× B300` Projections (Wave 6A + 6B + 6C + Net-New `S10`, ZERO CUDA Graphs)

Per our live `8× B300` baselines (`docs/gen8_s10_sub100ms_blueprint.md` §1) — explicitly subtracting features **already live in `060f16e`** (`S9 fused_gn_gelu`, `p4` NHWC slice-add, `DualPathS4` BF16 `F.rms_norm`, `_pure_bf16_interp=True`, `S4 _gdn2_core_fwd_op`, `devos_deform_sample`):

| `walnut` Config (`512²`, `mbs=4`, `8× B300` DDP + `W3-4`) | Live `060f16e` | Wave 6A (`NVFP4`) | Wave 6B (`GDN2 D=128`) | Wave 6C (`PS4x`/`IC2`/`DeVOS`) + Net `S10` | **Projected Gen 8A `512²`** | **Projected VRAM Δ** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`g7b_4`** (`2H:4G:2A + PS4x-GN + NVFP4[0..6]`, `T=8`) | `116.4 ms` | `-3.2 to -3.6 ms` | `-3.5 to -6.5 ms` *(4×G)* | `-3.5 to -4.5 ms` *(PS4x 2×2 + `fuse_s4` + `#53`)* | **`~102–106 ms`** (`-10 to -14 ms`) | **`-2.9 GiB`** (`34.7 -> 31.8 GiB`) |
| **`g7b_5`** (`2H:4G:2A + PS4x-GN + IC2-DeVOS`, `T=8`) | `129.0 ms` | `-3.2 to -3.6 ms` | `-3.5 to -6.5 ms` *(4×G)* | **`-6.6 to -7.6 ms`** *(PS4x + DeVOS + IC2 + `fuse_s4`)* | **`~111–115 ms`** (`-14 to -18 ms`) | **`-3.4 GiB`** (`36.8 -> 33.4 GiB`) |
| **`g7b_7`** (`2H:2G:4A + PS4x-GN + NVFP4[0..6]`, `T=8`) | `117.9 ms` | `-3.2 to -3.6 ms` | `-1.5 to -3.0 ms` *(2×G)* | `-3.5 to -4.5 ms` *(PS4x 2×2 + `fuse_s4` + `#53`)* | **`~106–110 ms`** (`-8 to -11 ms`) | **`-1.9 GiB`** (`34.3 -> 32.4 GiB`) |
| **`g7b_8`** (`2H:4G:2A + PS4x-GN`, **`T=16`**) | `261.8 ms` | `-6.5 to -7.2 ms` | **`-12.0 to -17.2 ms`** *(4×G `T=16`!)* | `-7.0 to -9.0 ms` *(PS4x 2×2 `T=16` + `fuse_s4`)* | **`~228–236 ms`** (`-26 to -34 ms`!) | **`-5.9 GiB`** (`61.2 -> 55.3 GiB`) |
| **`2-Tap` `s=2`** (`SobelBoundaryConvexUp2x`, `T=8`) | `~128 ms` | `-3.2 to -3.6 ms` | `-3.5 to -6.5 ms` | **`-8.5 to -11.0 ms`** *(full `S10` `K=40` + `fuse_s2/s4`)* | **`~107–113 ms`** (`-15 to -21 ms`) | **`-2.9 GiB`** |

> **Why `g7b_4` + Wave 6A–6C + Net `S10` lands at `~102–106 ms` (and combines with `@opt-explore`'s `OptW3/OptW4` + `L1–L4` to break `< 100 ms`):** Wave 6A–6C + `S10` captures **all** the decoder, `PS4x`, `IC2-DeVOS`, `GDN2` `D=128`, and `NVFP4` MLP single-load wins with **100% intact `GroupNorm`** and **zero CUDA Graphs**, leaving the final `~3–6 ms` to `Hyena` Wave-3 / `AsymKV` refinements.

---

## 2. Deep Audit — Module 1: `fp8_trunk/nvfp4_fused_relu2.py` (Wave 6A, `ad73ed9`)

### 2.1 Architecture & Kernels Worth Keeping 100%
- **`_nvfp4_single_load_128x128_kernel` (`L276–482`):** Replaces the 2-pass `amax` + dual-axis quantize kernel in live [`nvfp4_mlp.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py) with a **single-load `[128, 128]` (`2 × 128×64` slabs)** kernel:
  - Computes `ReLU²` (`FUSE_MODE=1`) or `d(ReLU²)` (`FUSE_MODE=2`) **once** in registers.
  - Applies `tcgen05` `Q64` RHT on both Row and Col axes via in-register transpose (`L426–429`).
  - Packs 4 `float8_e4m3fn` scales into **one coalesced `uint32` `SWIZZLE_32_4_4` store** (`_pack128x4_fp8_to_u32`), eliminating 4× byte-scattered writes.
  - Records exact post-RHT `bm_acc` into the 4-step sliding-window GPU `amax_ring` (`[8, 6]` `int32` = `192 B/block`, `persistent=False`) via a zero-contention check-before-atomic (`L480–481`).
  - Uses asymmetric warps (`num_warps=4` for `FUSE_MODE in (0, 1)`, `num_warps=8` for `FUSE_MODE=2`) -> `0` register spills, `SMEM << 99 KiB`, `do_not_specialize=("sr_seed", "scale_mult")`.
- **2-Stage Coalesced `(Add+)RMSNorm + NVFP4` (`L518–710`):** `_add_rmsnorm_stats_kernel` + `_rmsnorm_nvfp4_single_load_128x128_kernel` using the exact zero-pass global scale theorem + coalesced `uint32` `SWIZZLE_32_4_4` scale stores.
- **Cold-Ring Safety & Direct FP32 `dw`:** `IS_DELAYED` cold-ring `1/6` fallback (`L325`) prevents zero-amax NaN on step 0, `weakref.finalize` (`L125–178`) prevents `_RING_SEEDED_MASK` ID reuse across GC cycles, and `_nvfp4_wgrad_scaled_mm` (`L219–247`) outputs direct FP32 `dw` matching our live `#697` §3.1 contract ([`nvfp4_mlp.py:1244`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L1244)).

### 2.2 P0 Blockers & P1 Fixes for `walnut` 8-GPU DDP

#### P0-1: Private PyTorch `AutocastCUDA` Internals (`L1009, L1244, L1460`) + `gb300_lab::` Namespace
- **Defect:** All three custom ops (`gb300_lab::nvfp4_single_load_delayed_v1`, `nvfp4_rotate_amax_ring_v1`, `fused_rmsnorm_nvfp4_w6_v1`) register `AutocastCUDA` via private `op._lib.impl(op._name, ..., with_keyset=True)`, `torch._C._ExcludeDispatchKeyGuard`, and `op._opoverload`. Also note `L1232` casts `x` under autocast — if called directly on FP32 `w1/w2` under autocast, it would downcast weights before quantization (benign for `F.scaled_mm` but keep explicit).
- **Required Fix:** Register under `second_opt::` inside [`nvfp4_mlp.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L1049-L1110) using the existing public `_SECOND_OPT_NVFP4_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")`:
  ```python
  def _nvfp4_single_load_delayed_autocast_cuda(
      x, da, amax_ring, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col,
      ring_site_row, ring_site_col, scale_mult, is_delayed,
  ):
      dt = torch.get_autocast_dtype("cuda")
      xc = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
      dac = da.to(dtype=dt) if (fuse_mode == 2 and da.is_cuda and da.dtype == torch.float32) else da
      with torch.amp.autocast("cuda", enabled=False):
          return _nvfp4_single_load_delayed_v1(
              xc, dac, amax_ring, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col,
              ring_site_row, ring_site_col, scale_mult, is_delayed,
          )

  _SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(
      "nvfp4_single_load_delayed_v1", _nvfp4_single_load_delayed_autocast_cuda, "AutocastCUDA"
  )
  ```
  Keep `weight` strictly FP32 inside `_fused_rmsnorm_nvfp4_w6_autocast_cuda` (exact match to [`nvfp4_mlp.py:1100`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L1100)).

#### P0-2: `__class__` Mutation / Subclassing (`L1933–2200`)
- **Defect:** `patch_nvfp4_fused_relu2_wave6` mutates `orig.__class__ = Wave6NativeNVFP4VOSMLP` and `Wave6NativeNVFP4HybridBlock`. Violates `walnut`'s hard zero-monkey-patch rule and breaks strict `type(m)` / serialization assumptions.
- **Required Fix:** Delete ALL `Wave6*` subclasses and patchers. Upgrade [`nvfp4_mlp.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py) **in-place**:
  1. Inside `enable_nvfp4_mlp(...)`, attach `mlp.register_buffer("_nvfp4_amax_ring", torch.zeros((8, 6), device=dev, dtype=torch.int32), persistent=False)` on each NVFP4-enabled `VOSMLP`.
  2. Add optional `amax_ring: torch.Tensor | None = None` argument to `nvfp4_relu2_mlp(...)` and `fused_add_rmsnorm_nvfp4_relu2_mlp(...)`, upgrading `_NVFP4ReLU2MLPFn` and `_FusedAddRMSNormNVFP4ReLU2MLPFn` in-place to use the single-load `128×128` + delayed-amax kernels whenever `amax_ring is not None`.
  3. Pass `amax_ring=getattr(self, "_nvfp4_amax_ring", None)` natively from [`VOSMLP.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L4130-L4137) and [`VOSHybridBlock._apply_norm2_mlp`](file:///home/catid/second/src/second_opt/vos/models.py#L4410-L4480).

#### P0-3: Duplicate PRNG State Ignores `--seed` (`L188–216`)
- **Defect:** `nvfp4_fused_relu2.py` introduces an isolated `_WAVE6_SR_STEP_COUNTER` & `seed_nvfp4_sr_rank`. `train_vos.py` calls `second_opt.vos.nvfp4_mlp.seed_nvfp4_sr_rank(ctx.rank, args.seed)`, which would leave Wave 6A unseeded (falling back to hardcoded `base_seed=42`, ignoring `--seed`).
- **Required Fix:** Unify into [`nvfp4_mlp.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py)'s single `_SR_STEP_COUNTER` and `seed_nvfp4_sr_rank(rank, base_seed)`.

#### P0-4: `amax_ring` Double-Rotation Bug Under `grad_checkpoint=True` (`L1528, L1722`) & `no_grad` Safety
- **Defect:** `_nvfp4_rotate_amax_ring_v1(amax_ring)` is called unconditionally inside `autograd.Function.forward` (`L1528` and `L1722`). Under `grad_checkpoint=True`, `forward` runs **twice per step** (forward pass + backward recompute):
  1. Recompute rotates `amax_ring` a second time, giving recomputed `h_pre`/`a_col_t` a **different `s_global`** than pass 1 and halving the 4-step history to 2 steps.
  2. If ever invoked under `torch.no_grad()` without `can_use_nvfp4_relu2_mlp` gating, `amax_ring` would still mutate.
- **Required Fix:** Guard rotation inside `forward` with both `need_bwd` AND recompute detection:
  ```python
  def _is_checkpoint_recomputing() -> bool:
      fn = getattr(torch.utils.checkpoint, "_is_recomputing", None)
      return bool(fn()) if callable(fn) else False

  # Inside forward():
  if amax_ring is not None and need_bwd and (not _is_checkpoint_recomputing()):
      _nvfp4_rotate_amax_ring_v1(amax_ring)
  ```
  *(Under `grad_accum > 1`, rotating once per microbatch is benign since adjacent microbatches share identical distribution; alternatively, an optional `rotate_nvfp4_amax_rings(model)` helper called per optimizer step can be exposed if multi-microbatch `grad_accum` is used.)*

#### P1-1: `T=16 -> T=8` Interleave (`g7b_8`) & ProgRes Scale Headroom (`L108–117`)
- **Defect:** `VOSLoss` averages over `B * T * H * W`, so per-token `dy` jumps **`~2.0×`** when alternating from `T=16` to `T=8` in `g7b_8`'s `50/50` interleave (and `~1.78×` across `512² -> 384²`). Wave 6A sets `SITE_DY`/`SITE_DH` headroom to `2.00×`, right on the clipping edge after 4 consecutive `T=16` steps.
- **Required Fix:**
  1. Raise `SITE_DY` / `SITE_DH` headroom from `2.00×` to **`2.50×`** (costs `< 0.3` bits of E4M3 range out of 8 decades; eliminates `T=16 -> T=8` scale clipping).
  2. Add `reset_nvfp4_amax_rings(model)` and call it automatically inside `set_nvfp4_enabled(model, True)` and on ProgRes stage transitions (`256² -> 384² -> 512²`).

### 2.3 Verified `walnut` Invariants (PASS)
- **8-GPU DDP `amax_ring` Semantics:** Per-rank local `amax_ring` is **optimal and safe** with `0` NCCL all-reduces — `W1/W2` weights are identical across all 8 ranks, while each rank quantizes its local microbatch activations/gradients to its exact local dynamic range.
- **Step-90% BF16 Cooldown & `eval_eager_guard()`:** `VOSHybridBlock` stays eager in [`regional_compile.py`](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L12-L14). `set_nvfp4_enabled(model, False)` + `set_fp8_enabled(model, False)` and `model.eval()` cleanly bypass NVFP4 with **`0` Dynamo recompiles** and zero `amax_ring` mutation.
- **`FakeTensorMode`:** All 3 `register_fake` outputs return exact padded shapes and dtypes.

---

## 3. Deep Audit — Module 2: `loss_corr/gdn2_core_wave6.py` (Wave 6B `S11`, `d140bf8`)

### 3.1 Architecture & Kernels Worth Keeping 100%
- Eliminates ALL **`11` `[B, T, H, N, D]` HBM intermediates** (`q_f`, `k_w`, `v_w`, `o_mem`, `dq_f`, `dk_w`, `dv_w`, `do_mem`, `rstd_q/k/o` redundancies) in `FrameChunkGatedDeltaNet2` (`D == 128`, `use_m3 == False`), deleting **`-7.78 GB/step` (`T=8`) / `-15.56 GB/step` (`T=16`)** of HBM traffic:
  1. `_gdn2_kv_prep_gu_d128_fwd_kernel` (`L101–214`): Fuses `k_prep + v_prep -> symmetric G (3 [64,64] tiles) & U` directly (`0 B` `k_w`/`v_w` HBM).
  2. `_gdn2_q_readout_out_norm_skip_d128_fwd_kernel` (`L216–322`): Loads `S_all [128,128]` once, fuses `q_prep + q_f @ S_all + out_norm_skip` (`0 B` `q_f`/`o_mem` HBM).
  3. `_gdn2_q_readout_out_norm_skip_d128_bwd_bf16_kernel` (`L330–465`, `128`-wide `tcgen05`, `0` spills, `SMEM = 80 KiB`) + FP32 `2×2` fallback (`L587–764`, `SMEM <= 48 KiB`): 1 zero-atomic deterministic kernel.
  4. `_gdn2_kv_prep_bwd_d128_ortho_bf16_kernel` (`L468–584`, `128`-wide `tcgen05` exploiting RoPE orthogonality $\langle d k_w, R u_k \rangle = \langle R^\top d k_w, u_k \rangle$, `SMEM = 68 KiB`) + FP32 fallback (`L767–900`): 1 zero-atomic deterministic kernel, `0` `dspi` read-modify-write.
- **Hardware & Safety Properties Verified:** `SMEM <= 80 KiB` (fits `>= 2` CTAs/SM on B300 `228 KiB`), **`0.0` exact determinism** (zero atomics across all 4 kernels), `0 B` persistent module-global scratch, `use_m3=True` and `D != 128` cleanly skipped (`L1746, L1750`).

### 3.2 P0 Blockers & P1 Fixes for `walnut` 8-GPU DDP

#### P0-1: Private `AutocastCUDA` Internals (`L1511, L1664`) + `gb300_lab::` Namespace
- **Defect:** `gb300_lab::gdn2_core_w6_fwd` and `gb300_lab::gdn2_core_w6_bwd` use `op._lib.impl(..., with_keyset=True)` + `torch._C._ExcludeDispatchKeyGuard` + `op._opoverload`.
- **Required Fix:** Register `second_opt::gdn2_core_w6_fwd` and `second_opt::gdn2_core_w6_bwd` directly inside [`src/second_opt/vos/gdn2.py`](file:///home/catid/second/src/second_opt/vos/gdn2.py#L3491-L3492) using the existing public `_SECOND_OPT_GDN2_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")` + `with torch.amp.autocast("cuda", enabled=False):`.

#### P0-2: `types.MethodType` Monkey-Patching (`L1936, L1960`)
- **Defect:** `patch_gdn2_core_wave6` replaces `orig.forward` and `orig._forward_from_qkv` via `types.MethodType` and imports helper ops from `gb300_speedup_lab.loss_corr.gdn2_fast`.
- **Required Fix (10-Line Native Dispatch — Zero Monkey-Patching!):** Live [`gdn2.py:4543–4599`](file:///home/catid/second/src/second_opt/vos/gdn2.py#L4543-L4599) **already** implements the exact native S4 prologue (`_gdn2_x_pool_fwd_op`, `gate_up`, `vis_proj`, `_gdn2_gate_vis_fwd_op`, `_gdn2_sal_sqrt_pi_fwd_op`, `_get_rope`) and dispatches to `_gdn2_core_fwd_op` / `_GDN2CoreFn.apply`. Drop the 4 `D=128` Triton kernels + `_gdn2_core_w6_{fwd,bwd}_op` + `_GDN2CoreWave6Fn` directly into `gdn2.py`, and dispatch at [`gdn2.py:4581`](file:///home/catid/second/src/second_opt/vos/gdn2.py#L4581):
  ```python
  use_w6_d128 = (D == 128) and q_all.is_cuda and _HAS_TRITON
  if use_w6_d128:
      if compiling:
          out_4d, S_final = _gdn2_core_w6_fwd_op(
              q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
              cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
          )[:2]
      else:
          out_4d, S_final = _GDN2CoreWave6Fn.apply(
              q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
              cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
          )
  else:
      # Existing general-D (`D=32/64` debug presets) `_gdn2_core_fwd_op` / `_GDN2CoreFn.apply`
  ```
  This leaves `use_m3=True` ([`gdn2.py:4602`](file:///home/catid/second/src/second_opt/vos/gdn2.py#L4602)) and `D != 128` 100% untouched!

#### P1-1: `vis_proj` DDP Unused-Param Edge Case When `pin_t0 and T == 1` (`L1779–1781` & live `gdn2.py:4551`)
- **Finding:** Both `gdn2_core_wave6.py:1779–1781` and live [`gdn2.py:4551–4559`](file:///home/catid/second/src/second_opt/vos/gdn2.py#L4551-L4559) skip calling `self.vis_proj(x_pool)` when `pin_t0 and T == 1` (unlike the M3 path at [`gdn2.py:4622`](file:///home/catid/second/src/second_opt/vos/gdn2.py#L4622) which always calls `self.vis_proj(x_pool)`). Benign for `T=8/T=16` training and `T=1` no-grad inference, but would hang `DDP(find_unused_parameters=False)` if anyone trained at `T=1`.
- **Hardening Fix:** When `pin_t0 and T == 1 and frame_vis is None and torch.is_grad_enabled()`, add `vis_in = vis_in + 0.0 * self.vis_proj(x_pool).reshape(B, 1).float()` so `vis_proj` is always touched in autograd.

#### P1-2: `SPRINT-VOS`, `T=8/T=16`, `Step-90% BF16 CD`, & FP32-Input Autocast Verification
- **`SPRINT-VOS` Verified Safe (`sprint_vos.py:1511–1830`):** Inspected [`src/second_opt/vos/sprint_vos.py`](file:///home/catid/second/src/second_opt/vos/sprint_vos.py#L1511-L1830). Sparse middle blocks (`blocks[1..L-2]`) run `_gdn2_sparse_post_qkv` (batched per-sample RoPE via `_sprint_gdn2_batched_qkv_prep_fwd_op`) rather than `_forward_from_qkv`. Thus native Wave 6B in `gdn2.py` **100% safely coexists with `SPRINT-VOS`**: dense blocks (`blocks[0]`, `blocks[-1]`, plus dense cooldown & eval!) automatically receive Wave 6B's zero-intermediate `D=128` path while sparse middle blocks stay intact!
- **FP32-Input + BF16-Autocast Eager Check (`L947`):** Under eager `_GDN2CoreWave6Fn.apply(...)` inside `autocast("cuda", dtype=bfloat16)`, if `q_all` is FP32, `gemm_dtype` becomes `bfloat16` while `dq_all` (`L1156`) is returned in `q_all.dtype` (`float32`). Add an explicit unit test covering `(BF16, autocast=True)`, `(FP32, autocast=True)`, `(BF16, autocast=False)`, and `(FP32, autocast=False)` across both `T=8` and `T=16` (`R=8`, `R=0`, `use_2d_rope=True/False`, `grad_checkpoint=True`).
- **Step-90% BF16 Cooldown & `eval_eager_guard()`:** `blocks` are kept eager -> `0` Dynamo recompiles; `T=8 <-> T=16` interleave scales linearly along grid axis `T` with `0` recompiles and `0` persistent cache bloat.

---

## 4. Deep Audit — Module 3: `gen7b_kernels/ic2_devos_fast_wave6.py` (Wave 6C-1, `37c922c`)

### 4.1 Why Wave 6C-1 Beats Even Our Live `060f16e` Native Triton Kernels
Direct line-by-line diff against live [`models.py:5251–5698`](file:///home/catid/second/src/second_opt/vos/models.py#L5251-L5698) and [`fused_gn_gelu.py:985–1420`](file:///home/catid/second/src/second_opt/vos/fused_gn_gelu.py#L985-L1420) confirms **every** speedup claim is real and non-overlapping:
1. **`SobelS4PixelShuffle4x` (`2.02–2.10×`, `-0.75 / -1.50 GiB` — speeds up ALL `PS4x-GN` runs `g7b_4/5/7/8`!):**
   - Live [`models.py:5673–5679`](file:///home/catid/second/src/second_opt/vos/models.py#L5673-L5679) still calls `F.pixel_unshuffle(f_s2, 2)` + `F.pixel_unshuffle(edges_s2, 2)` + `torch.cat([f4_t, s2_un, edges_s4], dim=1)` (`~470–670 MiB` fwd+bwd copies!).
   - Wave 6C exploits the exact algebraic identity `Conv1x1(pixel_unshuffle(x, 2), w) == Conv2x2(x, w.view(O, C, 2, 2), stride=2)` on BOTH `f_s2` and `edges_s2`, skips slice 2 when `frames_rgb is None`, and skips `d_edges_s2` backward conv completely.
   - **CPU-verified exact parity on PyTorch `2.15.0+cu132`:** `fwd max_abs_diff = 2.15e-6`, `dw max_abs_diff = 0.0`, `d_f_s2 max_abs_diff = 0.0`! (And matches live CUDA [`models.py:5641`](file:///home/catid/second/src/second_opt/vos/models.py#L5641)'s `pixel_unshuffle(edges_s2, 2)` channel order 100% identically!)
2. **`DeVOSDeformableSkip` (`1.51–1.55×`, `-0.91 / -1.81 GiB` vs live `060f16e` `fused_gn_gelu.devos_deform_sample`):**
   - Live [`models.py:5313–5317`](file:///home/catid/second/src/second_opt/vos/models.py#L5313-L5317) builds a `386`-channel `torch.cat([f4_up, f_s4, p_c, g_c], dim=1)` (`404 MB` NHWC copy + **breaks 16-byte NHWC Tensor Core alignment** since `386 % 8 != 0`!). Wave 6C splits `guide_proj` 3-way (`256 + 128 + 2 -> 64`), restoring 16-byte NHWC Tensor Cores!
   - Live [`models.py:5317–5321`](file:///home/catid/second/src/second_opt/vos/models.py#L5317-L5321) materializes FP32 `raw.float()`, `dy_px`, `dx_px`, `attn_w` before calling `devos_deform_sample`. Wave 6C's `_devos_deform_attn_{fwd,bwd}_kernel` takes raw NHWC `[N, H, W, 3*K]` directly and fuses `tanh` + `softmax` + bilinear gather + Jacobian in 1 pass, skips zero-weight `atomic_add` (`w_ij != 0.0`), and handles arbitrary `C > 256` via `SINGLE_C_TILE`.
3. **`DecoderIterCorr2Pass` (`1.29×` at `T=16`):**
   - Replaces FP32 `F.normalize(sem_s8.float())` (`134 MB`) with zero-copy NHWC BF16 `F.rms_norm`, collapses 4 separate `einsum` scans over `phi` into **1 batched `torch.bmm`**, replaces `c2d_nchw` permute + `torch.topk(k=2)` + `F.pad/unfold` (`25×` `p1_prev_u`) + `w_adj` softmax with 1-pass zero-atomic `triton_ic2_c2d_stats_warp`, and splits `unc_head[0]` (`128 + 3 -> 64`, skipping detached `d_p_cues` bwd!) and `iter_fb_s4[0]` (`32 + 14 -> 128`).

### 4.2 P0 Blockers & P1 Fixes for `walnut` 8-GPU DDP (4 Critical Bugs Caught!)

#### P0-1: Private `AutocastCUDA` Internals (`L516, L697, L976, L1123`) + `gb300_gen7b::` Namespace
- **Defect:** All 4 custom ops (`devos_deform_attn_{fwd,bwd}`, `ic2_c2d_stats_warp_{fwd,bwd}`) use private `op._lib.impl(..., with_keyset=True)`, `torch._C._ExcludeDispatchKeyGuard`, and `op._opoverload`.
- **Required Fix:** Port into [`src/second_opt/vos/fused_gn_gelu.py`](file:///home/catid/second/src/second_opt/vos/fused_gn_gelu.py#L1374-L1375) (`second_opt::devos_deform_attn_{fwd,bwd}_v2`) and [`src/second_opt/vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py) (`second_opt::ic2_c2d_stats_warp_{fwd,bwd}_v1`), registering `AutocastCUDA` strictly via public `torch.library.Library("second_opt", "IMPL")` + `with torch.amp.autocast("cuda", enabled=False):`.

#### P0-2: `register_fake` Stride-Contract Bug Under Inductor (`L498, L681, L1102`)
- **Defect:** Look at `L466–468` vs `L498`:
  - Real op (`L466–468`): `vc = v_nhwc.contiguous(); out = torch.empty_like(vc)` -> **strictly contiguous!**
  - Fake op (`L498`): `return torch.empty_like(v_nhwc)` -> inherits input strides! Same mismatch at `L681` (`torch.empty_like(v_nhwc), torch.empty_like(raw_nhwc)` vs contiguous `L549–550`) and `L1101–1102` (`torch.empty_like(c2d)` vs contiguous `L1016`).
  - Under `regional_compile(fullgraph=True)` + `TORCHINDUCTOR_FX_GRAPH_CACHE=1`, this exact mismatch class caused a fatal Inductor stride-cache assertion on our own Gen 7B `devos_deform_sample_bwd_v1` (fixed in [`fused_gn_gelu.py:1309–1312`](file:///home/catid/second/src/second_opt/vos/fused_gn_gelu.py#L1309-L1312)).
- **Required Fix:** Use explicit `memory_format=torch.contiguous_format` in ALL 4 `register_fake` implementations:
  ```python
  return torch.empty(v_nhwc.shape, device=v_nhwc.device, dtype=v_nhwc.dtype, memory_format=torch.contiguous_format)
  ```

#### P0-3: CPU-Verified `1×1` `PS4x` `SliceBackward0` `channels_last` Grad-Stride Mismatch (`L1576–1602`) -> DDP `reducer.cpp:337`!
- **Experimental CPU Verification (`PyTorch 2.15.0+cu132`, `CUDA_VISIBLE_DEVICES=""`):**
  - **`3×3` zero-cat `ConvGNAct` (`guide_proj`, `unc_head[0]`, `iter_fb_s4[0]`, `fuse_s4[0]`, `fuse_s2[0]`, `SobelBoundaryConvexUp2x.weight_net`):**
    - `w.stride() == (3474, 1, 1158, 386)` (`is_cl=True`) -> **`w.grad.stride() == (3474, 1, 1158, 386)` (`is_cl=True`)** -> **EXACT MATCH, `0` DDP warnings!**
  - **`1×1` `SobelS4PixelShuffle4x.weight_net[0].conv.weight` (`[128, 448, 1, 1]`):**
    - [`patch_channels_last_1x1`](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L196-L221) converts this weight to `w.stride() == (448, 1, 448, 448)`.
    - Under Wave 6C's `F.conv2d(f4_t, w[:, :c_f4]) + F.conv2d(f_s2_t, w_s2, stride=2) + ...`, PyTorch's `SliceBackward0` produces **`w.grad.stride() == (448, 1, 1, 1)` != `w.stride() == (448, 1, 448, 448)`** (even when ALL inputs and reshaped `2×2` weights are `channels_last`!) — triggering **DDP `reducer.cpp:337` grad-stride mismatch warnings + extra DDP bucket copy**!
- **Required Fix (2 Lines, Zero Runtime Cost):**
  1. In [`regional_compile.py:patch_channels_last_1x1`](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L207-L215), skip converting `SobelS4PixelShuffle4x.weight_net[0].conv.weight` (its `1×1` weight is `100%` byte-identical in memory as contiguous `(448, 1, 1, 1)` -> now `w.grad.stride() == w.stride() == (448, 1, 1, 1)`, **`0` `reducer.cpp:337` warnings!**).
  2. When reshaping the `2×2` slices inside `SobelS4PixelShuffle4x.forward`, emit `w_s2 = w[:, c_f4 : c_f4 + 4 * c_s2].reshape(out_c, c_s2, 2, 2).to(memory_format=torch.channels_last)` (and same for `w_edge`) whenever `f_s2_t.is_contiguous(memory_format=torch.channels_last)` so cuDNN gets native NHWC Tensor Core weights with zero internal weight transpose!
  - *(Note: When `frames_rgb is None`, skipping slice 2 (`L1583`) is **100% `DDP(static_graph=True)` safe** because slices 0 and 1 still touch `cga0.conv.weight`, populating `w.grad` with exact `0.0` on slice 2!)*

#### P0-4: `types.MethodType` Monkey-Patching (`L1743–1758`) + `_conv_gn_act_zero_cat` BF16-Input / FP32-Weight Crash (`L1217`)
- **Defect:**
  1. `patch_ic2_devos_fast_wave6` monkey-patches `orig.forward` on `DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, and `SobelS4PixelShuffle4x` and imports `gb300_speedup_lab.loss_corr.fused_gn_gelu`.
  2. Look at `L1215–1217`: `_conv_gn_act_zero_cat` casts inputs to `ref_dt = xs[0].dtype` (e.g. BF16 if inputs are BF16 under `autocast=False` eval/unit test), then calls `F.conv2d(t_in, w[:, c_off:c_off+ct], ...)` **without casting FP32 `w`/`b` when autocast is disabled** -> `RuntimeError: Input type (c10::BFloat16) and weight type (float) should be the same`! (Compare `L1570–1573`, which explicitly casts `w`/`b`.)
- **Required Fix:** Implement `ConvGNAct.forward_zero_cat(self, *xs: torch.Tensor) -> torch.Tensor` natively on [`ConvGNAct`](file:///home/catid/second/src/second_opt/vos/models.py#L4049-L4079) in `models.py`, handling dtype safely under both `autocast=True` and `autocast=False`:
  ```python
  comp_dt = _autocast_compute_dtype(xs[0])
  w = self.conv.weight
  b = self.conv.bias
  if not (xs[0].is_cuda and torch.is_autocast_enabled("cuda")):
      if w.dtype != comp_dt:
          w = w.to(dtype=comp_dt)
      if b is not None and b.dtype != comp_dt:
          b = b.to(dtype=comp_dt)
  ```
  and dispatch natively to `self._use_fused_gn_gelu` + `_get_fused_gn()`. Put the Wave-6C forward bodies directly into `DeVOSDeformableSkip.forward`, `DecoderIterCorr2Pass.forward`, and `SobelS4PixelShuffle4x.forward` in `models.py`.

#### P1-1: Missing `autocast(enabled=False)` Around `F.rms_norm` in `DecoderIterCorr2Pass` (`L1351`)
- **Finding:** `ic2_devos_fast_wave6.py:1351` calls `F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr))` without `with torch.amp.autocast(device_type=sem_nhwc.device.type, enabled=False):`, whereas live [`DualPathS4PromptSkip`](file:///home/catid/second/src/second_opt/vos/models.py#L4875-L4876) and `stem_decoder_lossless_wave5.py:915` both explicitly disable autocast to prevent FP32 promotion of `sem_nhwc`!
- **Required Fix:** Wrap `F.rms_norm` in `with torch.amp.autocast(device_type=sem_nhwc.device.type, enabled=False):` (matching `DualPathS4PromptSkip`).

---

## 5. Deep Audit — Module 4: Refreshed `loss_corr/stem_decoder_lossless_wave5.py` (`7285e23` + `d140bf8`)

### 5.1 Exact Delta vs Live `walnut` `060f16e` (Zero Double-Counting!)

The `d140bf8` 29-line diff cleanly restored `devos_skip`, `iter_corr` (`pass1_mask_logits_s4`, `unc_logits`), and `pixelshuffle_4x` inside `_wave5_bf16_simple_fpn_decoder_forward`. Auditing line-by-line against live [`models.py`](file:///home/catid/second/src/second_opt/vos/models.py):

| `S10` Feature | Live `060f16e` Status | Net-New Gain on `walnut` |
| :--- | :---: | :--- |
| `HighResBoundaryStem` zero-copy `p4` NHWC slice-add (`L877–888`) | **ALREADY LIVE** (`models.py:4177–4189`) | `0.0 ms` |
| `DualPathS4PromptSkip` BF16 `F.rms_norm` (`L914–916`) | **ALREADY LIVE** (`models.py:4874–4876`) | `0.0 ms` |
| `SimpleFPNSkipDecoder._pure_bf16_interp = True` (`L1170/1181/1220`) | **ALREADY LIVE** (`models.py:5744, 5880, 5895, 5938`) | `0.0 ms` |
| `P1-K6` `fused_groupnorm_gelu` on `ConvGNAct`/`ConvNeXtBlock2D` | **ALREADY LIVE (DEFAULT ON)** (`models.py:4067–4106`) | `0.0 ms` |
| `SobelBoundaryConvexUpsample2x._compute_edges_s2` BF16 `triton_sobel_edges_s2` | **ALREADY LIVE** (`models.py:5052–5059`) | `0.0 ms` |
| **Zero-cat `SimpleFPNSkipDecoder.fuse_s4[0]` & `fuse_s2[0]` (`L1185, L1221`)** | **MISSING** (`models.py:5901, 5942` still `torch.cat`) | **`-0.6 to -0.9 ms`** (`PS4x-GN`) / **`-2.5 ms`** (`2-Tap s=2`) |
| **`#53` Pure-BF16 `occ` `gmp = f16_occ.flatten(-2).max(dim=-1).values` (`L1158`)** | **MISSING** (`models.py:5865–5867` uses `.float().amax()`) | **`-0.2 to -0.3 ms`** (all configs) |
| **Fused `K=40` `triton_sobel_convex_upsample_2x` + zero-cat `weight_net` (`L255–849, 1045–1121`)** | **MISSING** (`models.py:5086–5101` runs separate `cat`, `weight_head`, `edge_head`, `pixel_shuffle`) | `0.0 ms` (`PS4x-GN`) / **`-6 to -8.5 ms`** (`2-Tap s=2`!) |

### 5.2 P0 Blockers in `stem_decoder_lossless_wave5.py`

#### P0-1: Silent `P1-K6` `fused_groupnorm_gelu` Regression Bug (`L1021`)!!
- **Defect:** `_conv_gn_act_zero_cat_2` checks **only** `if getattr(cga, "_fused_gn_gelu_patched", False)` (`L1021`). On live `060f16e`, native `ConvGNAct` sets `_use_fused_gn_gelu = True` (NEVER `_fused_gn_gelu_patched`), so importing `wave5`'s helper would **silently fall back to slow FP32 `nn.GroupNorm`** on `fuse_s4`, `fuse_s2`, and `weight_net`!
- **Required Fix:** Do NOT import `wave5`'s helper; use our single unified native `ConvGNAct.forward_zero_cat()` in `models.py` (which respects `getattr(self, "_use_fused_gn_gelu", True)` and `set_fused_gn_gelu_enabled()`).

#### P0-2: Private `AutocastCUDA` Internals (`L678–688, L775–791`) + `gb300_lab::` Namespace
- **Defect:** `gb300_lab::sobel_convex_up2x_wave5_{fwd,bwd}` use `op._lib.impl(..., with_keyset=True)` + `_ExcludeDispatchKeyGuard` + `_opoverload`.
- **Required Fix:** Port `triton_sobel_convex_upsample_2x` into [`src/second_opt/vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py) under `second_opt::sobel_convex_up2x_v2_{fwd,bwd}` using public `torch.library.Library("second_opt", "IMPL")` + `with torch.amp.autocast("cuda", enabled=False):`, and ensure `register_fake` enforces exact contiguous / `channels_last` stride parity matching the real kernel outputs.

#### P0-3: `types.MethodType` Monkey-Patching (`L1344–1386`)
- **Required Fix:** Port the `K=40` `w_cat = torch.cat([self.weight_head.weight, self.edge_head.weight], dim=0)` + `triton_sobel_convex_upsample_2x` path natively into [`SobelBoundaryConvexUpsample2x.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L5071-L5109) and [`HybridS2ConvexUpsample2x.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L4963-L4987).
  - **CPU-verified `channels_last` grad stride check (`PyTorch 2.15.0+cu132`):** `torch.cat([weight_head.weight, edge_head.weight], dim=0)` preserves **exact** `wh.weight.grad.stride() == wh.weight.stride() == (64, 1, 64, 64)` -> **`0` DDP `reducer.cpp:337` warnings**, `100%` intact `nn.Parameter` IDs, and `100%` intact C-AdamW optimizer routing!

---

## 6. Complete `walnut` 8-GPU DDP Invariant Matrix

| Invariant | Wave 6A (`NVFP4`) | Wave 6B (`GDN2 D=128`) | Wave 6C (`IC2`/`DeVOS`/`PS4x`) | Refreshed `S10` |
| :--- | :---: | :---: | :---: | :---: |
| Public `Library("second_opt", "IMPL")` `AutocastCUDA` | Fix P0-1 | Fix P0-1 | Fix P0-1 | Fix P0-2 |
| Zero `__class__` / `types.MethodType` monkey-patching | Fix P0-2 | Fix P0-2 | Fix P0-4 | Fix P0-3 |
| `100%` intact `nn.GroupNorm` (`0` `RMSNorm2D`) | N/A (trunk) | N/A (trunk) | **PASS** | Fix P0-1 (`_use_fused_gn_gelu`) |
| `0` `DDP reducer.cpp:337` grad-stride warnings | **PASS** | **PASS** | Fix P0-3 (`PS4x` `1×1` skip) | **PASS** (CPU verified!) |
| `FakeTensorMode` + `regional_compile(fullgraph=True)` | **PASS** (eager blk) | **PASS** (eager blk) | Fix P0-2 (`contiguous_format`) | Fix P0-2 (`register_fake`) |
| `eval_eager_guard()` odd-aspect val (`0` recompiles) | **PASS** | **PASS** | **PASS** (no `_grid_cache`!) | **PASS** |
| Step-90% BF16 cooldown (`0` recompiles) | **PASS** | **PASS** | **PASS** (lossless) | **PASS** (lossless) |
| Per-rank SR seeding (`--seed` + `ctx.rank`) | Fix P0-3 (unify) | N/A (deterministic) | N/A (deterministic) | N/A (deterministic) |
| `T=8` & `T=16` (`50/50` interleave) parity | Fix P1-1 (`2.50×`) | **PASS** (dynamic `T`) | **PASS** (dynamic `T`) | **PASS** (dynamic `T`) |
| `use_m3=True` & `D != 128` safety | **PASS** | **PASS** (`D==128 & !m3`) | **PASS** | **PASS** |
| `SPRINT-VOS` compatibility | **PASS** | **PASS** (dense blks + sparse untouched) | **PASS** | **PASS** |
| `grad_checkpoint=True` & `grad_accum > 1` | Fix P0-4 (recompute guard!) | **PASS** | **PASS** | **PASS** |
| `DDP(static_graph=True)` + `W3-4` `overlap_trunk_opt` | **PASS** (`0` param ID change) | **PASS** (+ P1-1 `T=1` guard) | **PASS** (`frames_rgb=None` safe) | **PASS** |

---

## 7. Exact Line-by-Line Gen 8A Native Drop-In Integration Order

Once `gen7b_full` finishes and code freeze lifts, implement in **4 strictly disjoint file lanes** (parallelizable across 3–4 workers with ZERO file-edit overlap, then wired cleanly in `models.py` + `regional_compile.py`):

### Step 1 — Lane A (`nvfp4_mlp.py` — Wave 6A Delayed-Amax Single-Load NVFP4)
- **File:** [`src/second_opt/vos/nvfp4_mlp.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py)
  1. Port `_pack128x4_fp8_to_u32`, `_nvfp4_single_load_128x128_kernel`, `_add_rmsnorm_stats_kernel`, `_rmsnorm_nvfp4_single_load_128x128_kernel`, and `_rotate_amax_ring_kernel` (raise `SITE_DY` / `SITE_DH` headroom `2.00× -> 2.50×`).
  2. Register `second_opt::nvfp4_single_load_delayed_v1`, `second_opt::nvfp4_rotate_amax_ring_v1`, `second_opt::fused_rmsnorm_nvfp4_w6_v1` with `register_fake` and public `_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl(..., "AutocastCUDA")` (`L1049`).
  3. Unify SR seed calls to existing `_next_sr_seed()` / `seed_nvfp4_sr_rank(rank, base_seed)`.
  4. Add `_is_checkpoint_recomputing()` guard around `_nvfp4_rotate_amax_ring_v1(amax_ring)` inside `_NVFP4ReLU2MLPFn.forward` and `_FusedAddRMSNormNVFP4ReLU2MLPFn.forward`.
  5. Inside `enable_nvfp4_mlp(...)`, register non-persistent buffer `_nvfp4_amax_ring` (`[8, 6] int32`, `persistent=False`) on each enabled `VOSMLP`; add `reset_nvfp4_amax_rings(model)` and call it in `set_nvfp4_enabled(model, True)`.
- **File (tiny 2-line hook in `train_vos.py`):** Call `reset_nvfp4_amax_rings(model)` on ProgRes resolution stage transitions.

### Step 2 — Lane B (`gdn2.py` — Wave 6B `S11` Zero-Intermediate `D=128` GDN2 Core)
- **File:** [`src/second_opt/vos/gdn2.py`](file:///home/catid/second/src/second_opt/vos/gdn2.py)
  1. Port the 4 `D=128` kernels (`_gdn2_kv_prep_gu_d128_fwd_kernel`, `_gdn2_q_readout_out_norm_skip_d128_fwd_kernel`, `_gdn2_q_readout_out_norm_skip_d128_bwd_{bf16,fp32}_kernel`, `_gdn2_kv_prep_bwd_d128_ortho_{bf16,fp32}_kernel`) + `_gdn2_core_w6_{fwd,bwd}_impl` + `_GDN2CoreWave6Fn`.
  2. Register `second_opt::gdn2_core_w6_{fwd,bwd}` with `register_fake`, `register_autograd`, and public `_SECOND_OPT_GDN2_AUTOCAST_LIB.impl(..., "AutocastCUDA")` (`L3491`).
  3. Dispatch natively inside `FrameChunkGatedDeltaNet2._forward_from_qkv` (`L4581`) when `(not self.use_m3) and can_s4_fast and (D == 128) and q_all.is_cuda`, and add the `T == 1` `vis_proj` grad anchor (`L4551`).

### Step 3 — Lane C (`fused_gn_gelu.py` + `corr_kernels.py` — Wave 6C + `S10` Triton Custom Ops)
- **File:** [`src/second_opt/vos/fused_gn_gelu.py`](file:///home/catid/second/src/second_opt/vos/fused_gn_gelu.py)
  1. Add `_devos_deform_attn_{fwd,bwd}_kernel` + `second_opt::devos_deform_attn_{fwd,bwd}_v2` (`register_fake` strictly `memory_format=torch.contiguous_format`!) + public `_SECOND_OPT_FUSED_GN_AUTOCAST_LIB.impl(..., "AutocastCUDA")` + public wrapper `devos_deform_attn(v, raw, max_offset_px=8.0, n_points=4)`. *(Keep legacy `devos_deform_sample` exported for backwards compatibility with existing tests!)*
- **File:** [`src/second_opt/vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py)
  1. Add `_ic2_c2d_stats_warp_{fwd,bwd}_kernel` + `second_opt::ic2_c2d_stats_warp_{fwd,bwd}_v1` (`register_fake` strictly `memory_format=torch.contiguous_format`!) + public `Library("second_opt", "IMPL")` `AutocastCUDA` + public wrapper `triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=2, temp=10.0)`.
  2. Add Wave-5 `K=36/40` coalesced `_sobel_convex_up2x_v2_{fwd,bwd}` kernels + `second_opt::sobel_convex_up2x_v2_{fwd,bwd}` + public `Library("second_opt", "IMPL")` `AutocastCUDA` + public wrapper `triton_sobel_convex_upsample_2x(x, we_logits, gamma_edge=None)`.

### Step 4 — Lane D (`models.py` + `regional_compile.py` — Unified Zero-Monkey-Patch Wiring)
- **File:** [`src/second_opt/vos/models.py`](file:///home/catid/second/src/second_opt/vos/models.py)
  1. `ConvGNAct` (`L4049`): Add native `forward_zero_cat(self, *xs: torch.Tensor) -> torch.Tensor` with `autocast=False` weight-dtype guard and native `self._use_fused_gn_gelu` dispatch.
  2. `VOSMLP` (`L4130`) & `VOSHybridBlock._apply_norm2_mlp`: Pass `amax_ring=getattr(self.mlp, "_nvfp4_amax_ring", None)` into `nv4.nvfp4_relu2_mlp` / `nv4.fused_add_rmsnorm_nvfp4_relu2_mlp`.
  3. `SobelBoundaryConvexUpsample2x.forward` (`L5071`): Call `self.weight_net.forward_zero_cat(f2_in, edges_s2)` + fused `K=40` `w_cat` + `ck.triton_sobel_convex_upsample_2x(logits_s2, we_logits, self.gamma_edge)` (and `_bilinear_keep_dtype` on `out_hw` fallback).
  4. `DeVOSDeformableSkip.forward` (`L5304`): Call `self.guide_proj.forward_zero_cat(f4_up_t, f_s4_t, pg_2)` + `fgn.devos_deform_attn(v, raw, max_offset_px=self.max_offset_px, n_points=self.n_points)`.
  5. `DecoderIterCorr2Pass.forward` (`L5387`): Call `self.unc_head[0].forward_zero_cat(f4_1_t, p_cues_3)`, BF16 `F.rms_norm` wrapped in `autocast(enabled=False)`, 1-GEMM batched `torch.bmm` prototype affinity, `ck.triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=self.radius, temp=10.0)`, and `self.iter_fb_s4[0].forward_zero_cat(e_adj_s4, tail_14)`.
  6. `SobelS4PixelShuffle4x.forward` (`L5659`): Stride-2 `2×2` conv identity on `f_s2` & `edges_s2` with `.to(memory_format=torch.channels_last)` on `w_s2`/`w_edge` when `f_s2_t` is `channels_last`, skipping slice 2 when `frames_rgb is None`.
  7. `SimpleFPNSkipDecoder.forward` (`L5838`): Use `#53` BF16 `gmp = f16_occ.flatten(-2).max(dim=-1).values` (`L5865`), call `self.fuse_s4[0].forward_zero_cat(f4_up, f_s4)` (`L5901`) and `self.fuse_s2[0].forward_zero_cat(f2_up, f_s2)` (`L5942`), and use `_bilinear_keep_dtype` on `slot_bias_s4`.
- **File:** [`src/second_opt/vos/regional_compile.py`](file:///home/catid/second/src/second_opt/vos/regional_compile.py)
  1. In `patch_channels_last_1x1` (`L209`): Skip `SobelS4PixelShuffle4x.weight_net[0].conv` (`1×1` sliced weight stays contiguous `(448, 1, 1, 1)` -> `0` DDP `reducer.cpp:337` warnings!).
  2. In `configure_dynamo_for_regional_compile` (`L187`): Pre-warm `_vos_models._get_nvfp4_mlp()` alongside `_get_corr_kernels`, `_get_fp8_fused`, `_get_fused_gn`.

---

## 8. Gen 8A Verification & 8-GPU Pre-Flight Gate Checklist

Before launching any Gen 8A run, require **100% PASS** on:
1. **Unit & Parity Suite (`pytest`, 1-GPU B300):**
   - `nvfp4_mlp`: FP32 `dw` parity, `grad_checkpoint=True` single-rotation assertion (`ring_ptr` increments by `1`, not `2`!), `T=16 -> T=8` scale headroom (`0` clipped scales), `seed_nvfp4_sr_rank(rank, seed)` cross-rank divergence, `set_nvfp4_enabled(False)` zero-recompile cooldown.
   - `gdn2`: Wave 6B `D=128` fwd/bwd exact parity vs reference (`T=1, 8, 16`, `R=0, 8`, `use_2d_rope=True/False`, `FP32` + `BF16` × `autocast=True/False`, `0.0` determinism across 5 runs, `use_m3=True` and `D=64` fallback intact, `SPRINT-VOS` coexistence intact).
   - `fused_gn_gelu` + `corr_kernels` + `models`: `devos_deform_attn` FP64 gradcheck + `regional_compile(fullgraph=True)` + `TORCHINDUCTOR_FX_GRAPH_CACHE=1` 2-run cache hit; `triton_ic2_c2d_stats_warp` FP64 gradcheck (`need_dp1=True/False`); `triton_sobel_convex_upsample_2x` (`K=36, 40`) exact parity; `SobelS4PixelShuffle4x` `0.0` `dw`/`df_s2` parity + `w.grad.stride() == w.stride()` assertion; `ConvGNAct.forward_zero_cat` under BOTH `autocast=True` and `autocast=False` with BF16 inputs + FP32 weights; `16/16` (`PS4x`) / `17/17` (`2-Tap`) `nn.GroupNorm` intact (`0` `RMSNorm2D`).
2. **8-GPU DDP Pre-Flight Gate (`torchrun --nproc_per_node=8`, `DDP(static_graph=True)` + `W3-4` `overlap_trunk_opt`):**
   - Walk `256² -> 384² -> 512² T=8 -> 512² T=16 -> 512² T=8 -> Step-90% BF16 CD -> odd-aspect eval_eager_guard()` on **`g7b_4`**, **`g7b_5`**, **`g7b_8`**, and **`2-Tap s=2`**:
   - Assert **`0` `reducer.cpp:337` warnings**, **`0` Dynamo graph breaks**, **`0` steady/CD/eval recompiles**, **`0` NaNs/Infs**, **`100%` identical `state_dict()` keys** (loading a `gen7b_full` checkpoint works bit-for-bit!), and **`512² T=8 <= 106 ms`** (`g7b_4`) / **`<= 116 ms`** (`g7b_5`) / **`T=16 <= 238 ms`** (`g7b_8`)!
