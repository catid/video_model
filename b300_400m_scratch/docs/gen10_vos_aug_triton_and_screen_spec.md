# Gen 10 Code-Ready Spec: Zero-Contention Single-Pass Triton `vos_aug_triton.py` (`K=1..3`), Post-Gen-9B `< 85 s` Offline Soup/Ensemble Runner, & Gen 10A `10 × 120.0 s` Screen Matrix

> **Author:** `arch-critic` (`#892` Item 3 — strictly CPU-only, read-only code audit & spec under live Gen 9B code freeze; `0` GPU use, `0` edits outside `docs/`).  
> **Ground-Truth Sources Audited:** `src/second_opt/vos/data.py:80–90, 820–2225, 3350–3820`, `src/second_opt/vos/train_vos.py:2015–2240, 8335–8355, 9375–9460`, live completed **`g9b_1_fast2tap_v2_flagship`** (`5,533` st, **`61.53%` Pri MS-640 / `78.51%` Raw Cust / `81.20%` Cust TTA-Comp**, `checkpoint.pt = 3.19 GB`), and all 4 Gen 10 Council blueprints (`#888`, `#889`, `#890`, `#891`).  
> **Hard `walnut` Invariants:** `100%` from-scratch (zero SAM 2 / DINO / SigLIP / forbidden datasets), original `nn.GroupNorm` (`0` `RMSNorm2D`), `0` `gb300_*` namespaces (`second_opt::*` only), `0` D2H syncs, `0` Triton spills, `0` Dynamo recompiles, `0` `reducer.cpp:337`, `NCCL_NVLS_ENABLE=0` locked.

---

## 1. Pillar 1 (`#891` Lever `L1`): Exact Code-Ready Spec for `src/second_opt/vos/vos_aug_triton.py`

### 1.1 Line-Anchored Audit of Why Live `gpu_vos_augment` Costs `9.3–10.0 ms/step` (`512²`) / `~14.5 ms` (`640²`)

Live telemetry (`#891` Conservation Law #1: `g9b_1` `s=5533` `-10.03 ms` `bwd` drop; `RG9B-1` `+9.25 ms`; `Gate 9B-1` `A2-v2` shifting `-8.87 ms` `bwd` → `+9.88 ms` `fwd`) traces directly to three structural wastes in [data.py](file:///home/catid/second/src/second_opt/vos/data.py):

1. **Pre-Aug Unpack/Convert Tax ([data.py:3692–3735](file:///home/catid/second/src/second_opt/vos/data.py#L3692-L3735)):** Before `_compiled_aug_core` starts, `_run_gpu_aug_from_tensors` runs `unpack_bitmasks_torch` (`100.7 MB` FP32 for masks+ignore+dist), `rgb_g.permute(0,1,4,2,3).contiguous().float().mul_(1/255)` (`100.7 MB` FP32), `_pre_resize_vos_tensors` (`~125 MB` R/W on `256²/384²/640²`), and `.to(bf16)` (`50.3 MB`) — **`~450 MB` HBM traffic before a single augmentation runs**.
2. **Unconditional Dead-Masked FP32 Graph ([data.py:3456–3483](file:///home/catid/second/src/second_opt/vos/data.py#L3456-L3483)):** Pinning every `ever_on` probability to `1.0` for branchless `torch.compile` executes **19 `F.grid_sample` + 6 `avg_pool2d` + 3 `max_pool2d` + 7 `torch.roll` + 8 `torch.cat` + 127 `torch.where`** in FP32 on every clip (`~5.8–6.8 GB/step` at `512²`, `~9.5–10.5 GB/step` at `640²`), even during `>90%` cooldown when `>80%` of branches are masked off!
3. **Multi-Object `K = 3` Blowup:** Under Gen 10 `G10-M1` (`K=3` masks `[B, K, T, H, W]`), running eager/compiled `gpu_vos_augment` triples mask warps and adds another **`+6–8 ms/step`** unless masks stay bitpacked inside one fused kernel.

### 1.2 Exact Bit-Order & Coordinate Invariants Verified From Live `data.py`

Every mathematical detail below is verified verbatim against `data.py` so `vos_aug_triton.py` achieves **bit-exact geometric parity** (`mask_iou == 1.0000`, `max_abs(rgb) < 5e-3` BF16 / `1e-4` FP32):

- **Bitmask Packing Format ([data.py:80–90](file:///home/catid/second/src/second_opt/vos/data.py#L80-L90)):** **Strictly LSB-first** `(packed_u8[..., y, x >> 3] >> (x & 7)) & 1` where `packed_w = (W_src + 7) // 8` (`64` bytes/row at `W_src = 512`).
- **RGB Input Layout ([data.py:1163](file:///home/catid/second/src/second_opt/vos/data.py#L1163)):** `rgb_u8 [B, T, H_src, W_src, 3]` contiguous `uint8` (`25.17 MB` for `B=4, T=8, 512²`).
- **Exact `F.grid_sample(align_corners=False)` Pixel-Center Convention ([data.py:992–1011](file:///home/catid/second/src/second_opt/vos/data.py#L992-L1011)):**
  - Normalized output coordinate: $u_x = (x_{\text{out}} + 0.5)\frac{2}{W_{\text{out}}} - 1,\quad u_y = (y_{\text{out}} + 0.5)\frac{2}{H_{\text{out}}} - 1$.
  - Affine inverse warp $(u_x^{\text{src}}, u_y^{\text{src}}) = M \cdot [u_x, u_y, 1]^\top$ maps directly to continuous source pixel coordinates:
    $$x_{\text{src}} = (u_x^{\text{src}} + 1)\frac{W_{\text{src}}}{2} - 0.5, \qquad y_{\text{src}} = (u_y^{\text{src}} + 1)\frac{H_{\text{src}}}{2} - 0.5$$
  - **Compose pre-resize (`256/384/512/640`) for FREE:** Because `u_x, u_y ∈ [-1, 1]` are already scale-normalized, evaluating `x_src, y_src` at `(H_src, W_src)` from `(H_out, W_out)` **automatically fuses `target_hw` resize into the single affine matrix `M`**, deleting `_pre_resize_vos_tensors` completely!
  - **Exact OOB & Padding Rules:**
    - `oob = (|u_x_src| > 1.0) | (|u_y_src| > 1.0)` (matches `data.py:1648, 1670`!).
    - RGB: when `zoom_out_mean_pad` (or `is_b1_prop`), OOB pixels receive exact `IMAGENET_MEAN` (`(0.485, 0.456, 0.406)` → `0.0` AFTER ImageNet normalization!!); otherwise `border` clamp `clamp(ix, 0, W_src - 1)` (or exact `reflection` fold for legacy tests).
    - Masks / Ignore / Distractor: `nearest` via `ix = floor(x_src + 0.5)` (matching CUDA `grid_sample` `rintf` / nearest-neighbor rounding!) and `0` whenever `ix < 0 | ix >= W_src | iy < 0 | iy >= H_src` (`padding_mode="zeros"`).
- **Exact Donor Composition Trick (ZERO Intermediate Full-Res Buffers!):**
  - In `data.py:1714, 1853, 2005`, `Copy-Paste`, `B1-DistPaste`, `Occ Mode 1`, and Gen 10 `B1-MultiObj Paste` read donor clip `d = (b + 1) % B` **after** Stage-1 geometric warping `M_base[d, t]`.
  - Because affine warps form a group under composition, sampling warped donor `d` through donor warp `M_donor[b, t]` is mathematically **100% identical** to sampling **raw `rgb_u8[d, t_src_d]` and raw bitpacked `masks_p[d, t_src_d]`** via the composed matrix:
    $$M_{\text{ov\_src}}[b, t] = M_{\text{base}}\!\big[d,\, t\big] \circ M_{\text{donor}}[b, t] \qquad \text{(exact } 2\times 3 \text{ affine product in Stage 0!)}$$
  - Likewise, **`Occ Mode 2` Pan (`data.py:2099`)** composes `M_eff[b, t] = M_base[b, t] ∘ M_pan[b, t]` (deleting 4 `grid_sample`s!), and **`Occ Mode 2` Cut-Away (`data.py:2090`)** simply switches `src_b[b, t] = (b + 1) % B`, `M_eff[b, t] = M_base[d, t]`, `zero_masks[b, t] = 1`!

### 1.3 Complete 4-Stage Kernel Architecture of `src/second_opt/vos/vos_aug_triton.py`

All kernels live strictly under `src/second_opt/vos/vos_aug_triton.py` (no autograd needed — pure inference-mode data-pipeline kernels on `_copy_stream`, zero `torch.compile`, zero graph breaks, zero D2H syncs!):

| Stage | Kernel / Routine | Grid & Launch Shape | Purpose & Exact Memory Footprint | Est. `512²` / `640²` Time |
|---|---|---|---|---:|
| **0A** | `_bitmask_stats_kernel` | `grid = (B * T * K,)` (`BLOCK_BYTES=256`, `1` CTA/frame) | Scans raw bitpacked `masks_p [B, K, T, H_s, W_s//8]` (`262 KB` @ `K=1`, `786 KB` @ `K=3`) using bitwise `popc` (`x & 1` unrolled 8b LUT) to emit **`stats [B, K, T, 7]`** (`area_px, y_min, y_max, x_min, x_max, sum_y, sum_x`)! Zero FP32 unpack! | **`0.015 ms`** / `0.015 ms` |
| **0B** | `_plan_aug_metadata_gpu` + `_verify_t0_warp_kernel` | Tiny eager GPU ops on `[B, T, ...]` (`< 8 KB`) + `grid = (B,)` `t=0` bitmask verifier | Draws all RNG via `_probs_gpu[22]` (+ optional `b1_mo_paste_prob`), computes temporal map `t_src[B, T]`, `valid_out[B, T]`, `M_base[B, T, 6]`, verifies `keep_warp` (`m0_warped >= min_px_eff`) directly on bitpacked `masks_p[:, 0, t_src[:, 0]]` (`_verify_t0_warp_kernel`, `< 0.01 ms`, `0` syncs!), composes `M_eff[B, T, 6]`, donor overlay descriptors `ov_meta[B, T, 2, 10]` (up to 2 overlays: `cp/b1_dp/mo_paste` + `occ_m1/m3`), `cj_params[B, T, 7]` (using strided `1/16` RGB pre-pass `_rgb_mean_subsample_kernel` `< 0.012 ms` ONLY on `do_cj` clips!). | **`0.045 ms`** / `0.050 ms` |
| **1** | **`_vos_aug_fused_stage1_kernel`** *(Core Single-Pass Kernel)* | `grid = (cdiv(W_out, 32), cdiv(H_out, 16), B * T)` (`BLOCK_H=16, BLOCK_W=32`, `num_warps=4`, **`SMEM=0 B`**, **`0` spills!**) | **ONE pass** reading raw `rgb_u8` + raw bitpacked `masks_p/ign_p/dist_p`:<br>1. Bilinear `uint8→fp32` RGB + nearest bitmask (`K ∈ {1,2,3}` via `tl.static_range(K)`) + tiny-preserving `2×2` bitmask downsample when `H_out < H_src`.<br>2. **Per-clip predicated overlays** (`if ov_flag != 0:` skipped on `~65–95%` of clips!): inline composed `M_ov_src` donor RGB + `3×3` feathered donor bitmask alpha in registers + `3×3` `t=0` target-guard halo (`t=0` strictly invariant!) + `K`-slot exclusivity (`owner = lowest_valid_k`) + `B1-MultiObj` slot assignment & `b1_paste_to_distractor` union!<br>3. **Per-clip predicated `Occ Mode 1 / 3`** (`if occ_mode == 1 or occ_mode == 3:` skipped on `~75–90%` of clips!).<br>4. **Per-clip predicated Photometric + Blur + ImageNet Norm:** `bri/con/sat/drift` (skipped if `!do_cj`), `t>=1` `photo_drift`/`blur` (skipped if disabled), `((rgb - mean) / std).to(bf16)`!<br>5. **Single coalesced HBM write:** `frames_out [B, T, 3, H_o, W_o]` (BF16), `masks_out [B, K, T, H_o, W_o]` (or `[B, T, 1, H_o, W_o]` when `K==1`), `ign_out`, `dist_out`, plus `tl.atomic_add` into tiny `pix_cnt [B, K, T]` (`int32`) for `present_out` & post-warp `obj_valid_k`! | **`0.220 ms`** / **`0.350 ms`** (`K=1`);<br>**`0.270 ms`** / **`0.420 ms`** (`K=3`) |
| **2** | `_prompt_morph_partdrop_kernel` | `grid = (cdiv(W_o, 32), cdiv(H_o, 16), B * K)` (`t=0` ONLY!) | Replaces `_apply_prompt_morph_jitter` (`r ∈ {1,2,3}` via 1 fused `(2r+1)×(2r+1)` box max/min directly from `masks_out[:, :, 0]`) + `_apply_prompt_part_drop` (`min_area >= 512 px` outer-slice projection) on `t=0` ONLY (`B*K = 4..12` frames vs `32`!). Writes `prompt_out [B, K, H_o, W_o]` (or `[B, 1, H_o, W_o]` at `K=1`)! | **`0.025 ms`** / `0.035 ms` |
| **TOTAL** | **`vos_aug_triton_forward(...)`** | **`0` D2H syncs, `0` Dynamo compiles, `0` spills** | **Total HBM: `~115–175 MB` vs `~6,000 MB` (`35–52×` reduction!)** | **`~0.30 ms`** (`512²`) / **`~0.45 ms`** (`640²`) |

### 1.4 Exact Data Structures, Multi-Object `K = 1..3` Contract, & `data.py` Integration Seam

1. **Exact Public API (`src/second_opt/vos/vos_aug_triton.py`):**
   ```python
   def vos_aug_triton_forward(
       rgb_u8: torch.Tensor,                      # [B, T, H_s, W_s, 3] uint8
       masks_packed_u8: torch.Tensor,             # [B, T, H_s, W_s//8] (K=1) OR [B, K, T, H_s, W_s//8] (K>=1) uint8
       valid_bool: torch.Tensor,                  # [B, T] bool
       ignore_packed_u8: torch.Tensor | None,     # [B, T, H_s, W_s//8] uint8 | None
       distractor_packed_u8: torch.Tensor | None, # [B, T, H_s, W_s//8] uint8 | None
       probs_gpu: torch.Tensor,                   # [24] float32 pinned/GPU (slots 0..21 verbatim data.py + 22: b1_mo_paste_prob, 23: b1_mo_paste_k_max)
       *,
       target_hw: int | None = None,              # 256 / 384 / 512 / 640 (fused into M_inv!)
       out_dtype: torch.dtype = torch.bfloat16,
       obj_valid_bool: torch.Tensor | None = None,# [B, K] bool (None -> K=1 all-True)
       b1_skip_mask: torch.Tensor | None = None,  # [B] bool
       has_ignore: bool = False,
       has_distractor: bool = False,
       occ_aug_v2: bool = True,
       occ_max_frames: int = 4,
       scale_jitter_range: tuple[float, float] = (0.70, 1.65),
       zoom_out_mean_pad: bool = True,
       anchor_swap_monotonic: bool = True,
       temporal_stride_mode: str = "monotonic",
       b1_paste_to_distractor: bool = True,
       pj_radius_cap: int = 3,
       generator: torch.Generator | None = None,
       scratch_bufs: _VOSAugScratch | None = None,# pre-allocated per-stream ring -> 0 cudaMalloc/step!
   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
       # Returns (frames_bf16, prompt_mask, target_masks, valid_out, present_out, ignore_out, distractor_out, obj_valid_out)
   ```
2. **Exact Per-Clip `meta` Struct Packing (Zero Host-Device Syncs, Zero Variable-Length Loops):**
   - `t_src [B, T]` (`int32`): source frame index after `temp_rev` → `anchor_swap` → `temporal_stride`.
   - `src_b [B, T]` (`int32`): source batch index (`b` normally; `(b+1)%B` on `Occ Mode 2` cut-away).
   - `M_eff [B, T, 6]` (`float32`): exact `2×3` inverse warp `(m00, m01, m02, m10, m11, m12)` mapping `u_out → u_src`.
   - `flags [B, T]` (`uint32` bitmask):
     - `bit 0`: `oob_mean_pad` (`1` = ImageNet mean OOB fill → `0.0` normalized; `0` = reflection/border)
     - `bit 1`: `zero_target_masks` (`1` on `Occ Mode 2` cut-away / `Mode 3` patch-covered pixels)
     - `bit 2`: `has_cp_or_b1dp` (enables inline overlay slot 0)
     - `bit 3`: `ov0_t0_guard` (`1` on `t == 0` when overlay active -> `3×3` target-guard halo!)
     - `bit 4`: `ov0_union_distractor` (`b1_paste_to_distractor`)
     - `bit 5`: `ov0_is_mo_paste` (Gen 10 `B1-MultiObj`: writes donor into empty slot `ov0_target_k` instead of distractor!)
     - `bits 6..7`: `occ_mode ∈ {0: none, 1: M1 sweep donor, 2: M2 already folded, 3: M3 local patch}`
     - `bit 8`: `do_cj` | `bit 9`: `do_pfd` | `bit 10`: `do_blur`
   - `ov0_meta [B, T, 8]` (`float32`): `(ov_m00..ov_m12, ov_src_b_as_f, ov_target_k_as_f)`.
   - `occ_meta [B, T, 10]` (`float32`): `(m1_m00..m1_m12, box_y0, box_y1, box_x0, box_x1)` + `m3_use_same_bg`.
   - `cj_meta [B, T, 8]` (`float32`): `(bri_drift, con, sat, mean_r, mean_g, mean_b, pfd_g_or_0, pfd_c_or_1)`.
3. **Exact Multi-Object `K = 1..3` Behavior Inside `_vos_aug_fused_stage1_kernel`:**
   - **Shared-Warp Guarantee:** All `K` object channels sample using the **exact same `M_eff[b, t]`** (exact `#889` §2.3 & `#890` §2.3 contract).
   - **Online `B1-MultiObj` Object Paste (`flags & (1 << 5)`):** When a `K=1` or `K=2` clip has an empty slot `k_new = ov0_target_k ∈ {1, 2}` and `rand() < b1_mo_paste_prob (0.65)`, Stage 0 sets `ov0` to sample a valid visible object from donor clip `(b + 1) % B` with a consistent clip-level random scale `(0.75..1.15)` and translation `(-0.45..0.45)` (avoiding `t=0` overlap via `3×3` union target-guard halo!). Inside Stage 1, the pasted pixel's RGB blends with `3×3` feathered alpha, its binary mask is written to slot `k_new`, and any existing slot `k < k_new` at `t >= 1` is cleanly punched out (`m_k *= (1 - dm)`), guaranteeing **100% occlusion-ordered, mutually disjoint `[BG, obj_1..K]` ground truth** at `+0.05 ms`!
   - **Deterministic Overlap Hygiene & `obj_valid_k` Update:** On pixels where `>= 2` valid slots equal `1` (rare 1–2 px boundary touch after nearest resampling), assign ownership strictly to the lowest active `k` (`m_k &= ~claimed; claimed |= m_k`). After Stage 1, `obj_valid_out[b, k] = obj_valid[b, k] & (pix_cnt[b, k, 0] >= min_px_eff)` (zero D2H syncs!) and `present_out[b, k, t] = (pix_cnt[b, k, t] > 0) & valid_out[b, t]`.
4. **Exact Integration Seam in `src/second_opt/vos/data.py:3673–3810`:**
   - Add CLI flag `--gpu-aug-backend {triton,compiled,eager}` (default `"triton"` post-Gate 1) in `train_vos.py` and pass `gpu_aug_backend` into `AsyncVOSBatchPrefetcher.__init__`.
   - Inside `_run_gpu_aug_from_tensors` (`data.py:3689`), BEFORE `unpack_bitmasks_torch`:
     ```python
     if self._gpu_aug_backend == "triton" and self.training and self.augment and rgb_g.is_cuda:
         frames, prompt_mask, masks_out, valid_out, present_out, ignore_out, distractor_out, obj_valid_out = (
             vos_aug_triton_forward(
                 rgb_g, masks_p_g, valid_g,
                 ignore_p_g if has_ignore else None,
                 distractor_p_g if has_distractor else None,
                 self._probs_gpu,
                 target_hw=target_hw, out_dtype=self.dtype,
                 obj_valid_bool=obj_valid_g, b1_skip_mask=b1_skip_g,
                 has_ignore=has_ignore, has_distractor=has_distractor,
                 ...,
             )
         )
     ```
   - **Pre-Allocated Output & Scratch Ring (`_VOSAugScratch`):** Reuse per-slot buffers across steps so `_copy_stream` performs **`0` `cudaMalloc` calls** during steady-state, and preserve exact `self._record_batch_stream(batch, self._copy_stream)` lifetime management!
   - **Expected Live 8-GPU Impact (`#891` Waterfall):** Drops `gpu_vos_augment` from **`~9.5 ms → ~0.30 ms`** (`512²`) and **`~14.5 ms → ~0.45 ms`** (`640²`), immediately recovering **`-8.8 to -9.5 ms/step` at `512²`** (`116.5 → ~107.5 ms` TRUE wall BEFORE `G9-S3c`/`W3-4c`!) and **`-13.5 to -15.0 ms/step` at `640²`** (`-18 ms/step` at `512² T=16`!) with **`0.00 pp` accuracy risk**!

### 1.5 Mandatory Pre-Flight Unit & Parity Suite (`tests/test_vos_aug_triton.py`)
1. **Exact Pixel Parity (`K=1`, `256²/384²/512²/640²`):** Feed identical Stage-0 metadata into both `vos_aug_triton_forward` and PyTorch reference `gpu_vos_augment` across every single branch (`hflip`, `affine`, `scale_jitter + zoom_out_mean_pad`, `B1` jump, `copy_paste`, `B1-dist-paste`, `occ_v2` M1/M2-cut/M2-pan/M3, `color_jitter`, `prompt_jitter/part_drop`) → assert `max_abs(frames) < 5e-3` (BF16) / `< 2e-4` (FP32) and `mask_IoU >= 0.9999` (`1.0000` on `512²/640²`).
2. **Multi-Object `K = 1..3` Contract:** Verify (a) `K=3` padded `[T, F, F]` produces bit-exact identical output to `K=1` on slot 0; (b) `B1-MultiObj` paste enforces `sum_k masks_out <= 1.0` at `100.0%` of pixels and `0` mutation on `t=0` existing prompts; (c) `present_out` matches `(masks_out.sum((-2,-1)) > 0.5) & valid_out` bit-for-bit.
3. **Zero-Sync & Hardware Hygiene:** `torch.cuda.set_sync_debug_mode("error")` PASS; `0` Triton register spills across all 4 kernels; `0` dynamic allocator growth over 20 steps; solo GPU-0 benchmark asserting **`< 0.35 ms` @ `512² T=8 K=1`**, **`< 0.42 ms` @ `512² T=8 K=3`**, **`< 0.55 ms` @ `640² T=8 K=1`**.

---

## 2. Pillar 2 (`#888`): Post-Gen-9B `< 85 s` Offline Diverse Ensemble (`g9b_7 + g9b_8`) & Intra-Run Soup Runner Spec

### 2.1 Live `g9b_1` Anchor & Checkpoint Compatibility Facts
Live completed `results_vos/gen9b_full/g9b_1_fast2tap_v2_flagship/` (`5,533` st, `599.0 s`, `checkpoint.pt = 3.19 GB`) already proved:
- **Primary Val (`598`):** Base EMA `57.18%` → `Eval-v3 HMM-v2 58.48%` → `Eval-v3 Comp 60.53%` → `Eval-v3 TTA+Comp 61.01%` → **`Eval-v3 MS-640 + HMM-v2 61.53%` (`+1.34 pp` over Gen 8B record!)**.
- **Custom Val (`1,285`):** Base EMA **`78.51%`** (`M24 = 79.13%`, `µ = 79.56%`) → `LegTTA+Comp` **`81.22% / 81.20%`** | `Ev3 MS-640 std_hmm` **`81.15%`** (note: on converged `600 s` Custom Val, `roi_zoom = 80.26%` still edged `eval_v3_roi_v3 = 79.79%` by `+0.47 pp`, making side-by-side reporting in our offline runner valuable!).
- **Why Diverse Logit Ensemble Beats Naive Cross-Run Weight Soup (`#888` §1.1):** Because `g9b_1/3/7/8` have different auxiliary submodules initialized before `blocks.0..7` at `seed=42`, all `48` trunk matrices (`385.88M`) start from shifted `W_0` basins (Frankle LMC barrier). **Intra-run `raw × ema` soup** has `0` LMC barrier, while **cross-run `g9b_7 + g9b_8` logit ensemble** turns independent basins + `512²` vs `640²` + `Triton-Q8 + GDN2Freeze` vs `IC2 + S8Win2` diversity into a massive **`+0.8–1.5 pp` Primary / `+0.6–1.2 pp` Custom** zero-train leap!

### 2.2 Exact Standalone Runner Spec: `scripts/eval_gen9b_soup_and_ensemble.py` (`0` Edits to `train_vos.py`!)

Launch immediately after `gen9b_full` finishes (`~82–85 s` total on `8× B300`, `NCCL_NVLS_ENABLE=0`):
```bash
NCCL_NVLS_ENABLE=0 .venv/bin/torchrun --standalone --nproc_per_node=8 \
  scripts/eval_gen9b_soup_and_ensemble.py \
  --ckpts results_vos/gen9b_full/g9b_7_ic2_s8win2_v9_chimera/checkpoint.pt \
          results_vos/gen9b_full/g9b_8_apex_ic2_q8_s8win2_640/checkpoint.pt \
  --optional-third results_vos/gen9b_full/g9b_3_fast2tap_ic2_flagship/checkpoint.pt \
  --val-manifest data/manifests/val_videos.json \
  --extra-val-manifest data/manifests/custom_val_videos.json \
  --output-dir results_vos/gen9b_ensemble \
  --val-batch-size 16 --eval-v3 --eval-tta-batch-2x --eval-multiscale-640
```

**Exact 3-Stage Distributed Execution Protocol (Zero GT Leakage, 100% Strictly Causal):**

1. **Stage 0 — Checkpoint Integrity & Single-Model Parity Gate (`~2 s`):**
   - Load each `checkpoint.pt` on rank 0 (`weights_only=False`), verify `model_preset`, `model_config`, `model_state_dict`, `ema_state_dict`, and verify frozen manifest SHA-256 locks (`val_videos = 4484cfb5c484cb17`, `custom_val = 239345defbce4304`).
   - Instantiate each model via `build_vos_model(VOSModelConfig.from_dict(ckpt["model_config"]))` in BF16 (`channels_last_2d=True`, `eval()`).
2. **Stage A — Intra-Run Co-Basin `raw × ema` Trajectory Soup (`~15 s` per flagship on Primary Val):**
   - For each checkpoint `c ∈ {g9b_7, g9b_8}`, build FP64-accumulated co-basin interpolants (exact `model_soup.py` pattern, `verify_alias_parity == 0.0`):
     $$W_c(\alpha) = \text{cast}_{\text{fp32}}\!\big(\alpha \cdot W^{\text{ema}}_c.\text{double}() + (1 - \alpha) \cdot W^{\text{raw}}_c.\text{double}()\big), \qquad \alpha \in \{0.50, 0.70, 0.85, 1.00\}$$
   - Evaluate fast single-pass Primary Val (`598` clips, `~3.2 s`/α across 8 GPUs) on `α ∈ {0.50, 0.70, 0.85}` vs `α = 1.00` (`ema_state_dict`).
   - Lock `W*_c = W_c(α*_c)` (saving `W*_c` ONLY if `ΔPri >= +0.05 pp` — expected `+0.10–0.25 pp` whenever `raw` outscores `ema` on `DAVIS/LVOS`!).
3. **Stage B — Zero-Train `< 85 s` Distributed 2-Model Diverse Ensemble (`W*_7 + W*_8`, Optional `+ W*_3`):**
   - **Shard-Aligned Deterministic Distributed Caching (`~140 MB/rank`, `0` Disk Writes):**
     - Partition `val_videos.json` (`598` clips → `~75` clips/rank) and `custom_val_videos.json` (`1,285` clips → `~161` clips/rank) identically across ranks `0..7` using the exact `DistributedSampler(..., shuffle=False)` order of `train_vos.py`.
     - **Model 1 Pass (`W*_7`, `~18 s` Pri + `~20 s` Cust = `38 s`):** Call `train_vos.py`'s existing strictly-causal `Eval-v3` helpers (`_eval_model_forward_tta` `2×B` `conf_clamped`, `_eval_composed_s2l_rz_v3`, `_eval_ms640_batch`) to collect per-batch **pre-HMM** FP16 tensors in rank-local CPU pinned RAM:
       - `z_base [B, T, 1, H, W]`, `o_base [B, T]` (single-pass `512²`)
       - `z_tta_comp [B, T, 1, H, W]`, `o_tta_comp [B, T]` (`Eval-v3 H-Flip + S2L + ROI-v3`)
       - `z_ms640_comp [B, T, 1, H, W]`, `o_ms640_comp [B, T]` (`Eval-v3 MS-640 + Composed`)
       - Plus `z_leg_tta_comp` (`Legacy ROI-Zoom a0<0.5%` on Custom Val for the `g9b_1` `-0.47 pp` diagnostic!), `c_adj [B, T]`, `gt_masks`, `valid_frame`, `ignore`, `dataset_ids`.
       - Free Model 1 GPU memory (`del model_1; torch.cuda.empty_cache()`).
     - **Model 2 Pass (`W*_8`, `~20 s` Pri + `~22 s` Cust = `42 s`):** Run identical exact shard order; stream Model 2 outputs directly into the offline fusion accumulator (no second full cache needed if fusing on-the-fly, OR keep both FP16 caches `~280 MB/rank` to sweep all `(π, fusion, γ)` in `< 2 s`!).
   - **Exact Pre-HMM Logit & Occlusion Fusion Sweep (`< 2 s` total across 8 GPUs):**
     - For every prior weight `π_8 ∈ {0.40, 0.50, 0.60}` (`π_7 = 1 - π_8`) and both fusion laws (`train_vos.py:2015–2038`):
       - **`conf_clamped(C=5.0, β=2.0)`:** $w_m = \pi_m (1 + \beta |\sigma(z_m) - 0.5|),\; z_{\text{ens}} = \frac{\sum_m w_m \operatorname{clamp}(z_m, -C, C)}{\sum_m w_m}$ (applied identically to `mask_logits` AND `occ_logits`!).
       - **`prob_mean`:** $z_{\text{ens}} = \operatorname{logit}\big(\sum_m \pi_m \sigma(z_m)\big)$.
     - Run BOTH **Forward-Only `HMM-Bayes-v2`** (`_hmm_filter_occ_adaptive`, `γ ∈ {0.25, 0.35, 0.50}`) AND **`Std-HMM`** (`γ ∈ {0.15, 0.25, 0.35}`) on `(z_ens, o_ens)`, aggregate via `VOSMetricAccumulator.all_reduce()`, and emit:
       - `results_vos/gen9b_ensemble/summary.json`: full per-dataset (`DAVIS17 / SA-V / LVOS_v2 / reapJ`) & 26-domain Custom tables comparing `g9b_7` solo, `g9b_8` solo, `W*_7` / `W*_8` intra-run soups, and `g9b_7 + g9b_8` (and optional `+ g9b_3` `~122 s`) ensembles!
   - **Wall-Clock Budget:** `2 s (load) + 38 s (g9b_7) + 42 s (g9b_8) + 2 s (sweep) = 84 s` (`+30 s` if Stage A runs 3 α-points on both checkpoints!).

---

## 3. Pillar 3: Gen 10A `10 × 120.0 s` Pure 1-Variable Screen Matrix (`results_vos/specs/gen10a_screen.json` Blueprint)

### 3.1 Shared Gen 10A Lossless Systems Base (`g10a_0_sys10_base` — **`~99–104 ms`** `512²` TRUE Wall, **`~1,220–1,280` Steps in `120.0 s`**!)

Synthesizing all 4 Gen 10 Council blueprints (`#888`, `#889`, `#890`, `#891`) onto the winning Gen 9B `512²` anchor `<GEN9B_WINNER_PRESET>` (default `fast2tap_v2_2048_l8` or `fast2tap_ic2_s8win2_2048_l8` once `g9b_2..8` finish):

- **Sprint-1 + Lossless Compute Stack (`0.00 pp` Risk, `-12.3 to -17 ms/st` vs `g9b_1` `116.5 ms`!):**
  - **`L1`:** `--gpu-aug-backend triton` (`src/second_opt/vos/vos_aug_triton.py`, `< 0.35 ms`, `-9.0 ms @ 512²` / `-14.2 ms @ 640²`, `0` spills, `K=1..3` native!).
  - **`L2`:** `G9-S3c` 1-step lagged low-prio background pre-refresh (`n_str <= 2`, `stag_max_chunks=8`) + `#888` phase-annealed `refresh_freq: 24→32→48` + `W3-4c` `mlp → attn → post_aux` NCCL order (`-3.3 ms`, `0.0 ms` `s%4==2` sawtooth!).
  - **`L4`:** `A5-cpp` Zero-GIL `c10d::CppCommHookInterface` BF16+ZClip (`bucket_cap_mb=96`, `-0.6 ms`, `NCCL_NVLS_ENABLE=0` locked).
  - **Lossless Compute (`L5/L6`):** `D3` L2-chunked `N_CHUNK=4` `fused_gn_gelu`, `D4-v3` zero-`pdy` Sobel bwd, `A4.3` SIREN-3 bwd `466 → 0` spills, `GDN2` `N=1600` `640²` unlock, Gluon `GDN2 + NVFP4-MLP` (`--gluon-gdn2 --gluon-nvfp4-mlp-bwd`).
- **Locked Gen 9B Recipe & Eval Base:**
  - `Q1-v2 Hybrid` (`--nvfp4-qkv --nvfp4-qkv-hybrid-hg-only`), `S15b` w/ `dQ/dK` fix, `--vos-loss-backend compilable`, `train_manifest_v9_mevis_lvis_longsav.json` (`63eb2c93385f3b1e`, `v9_sav_long_balanced_v2`), `B1 p=0.25` (`--b1-paste-to-distractor`), `scale_jitter=0.25 (0.70,1.65) + zoom_out_mean_pad`, `L_dist` Stage-1 ramp `0.0→0.15→0.05`, `--aug-cooldown-end-frac 0.90`, `cosWSD(0.30)`, `Power-EMA (0.015,0.030,0.060)` (`ema_update_every=4`) + **In-Eval zero-cost `shadow_soup_top2` & `edm2_posthoc_synth` (`#888`)**, cured `--eval-v3 --eval-tta-fusion conf_clamped --eval-tta-batch-2x --eval-multiscale-640`.
- **Uniform `120.0 s` Horizon-Law WDs (`T ≈ 1,280–1,350` st, `cosWSD(0.30)`, identical across all 10 arms = zero WD confounding!):**
  - `lr = 0.030`, `mlp_lr = 1.05e-3`, `aux_conv_lr = 1.0e-3`, `aux_lr = 0.00120`, `weight_decay = 0.0088`, `mlp_wd = 0.031`, `aux_conv_wd = 0.023`, `--embed-weight-decay 0.018` (`Λ = 0.348 / 0.045 / 0.030`!).

### 3.2 Complete 10-Arm Pure 1-Variable Causal Matrix (9 Strictly Independent Arms vs `g10a_0`!)

| Run Name | Exact 1-Variable Delta vs `g10a_0_sys10_base` | Est. `512²` TRUE Wall (`120 s` St) | Active Obj / Step (`8` GPUs) | Scientific Hypothesis & Hard Promotion Gate to Gen 10B (`600.0 s`) |
|---|---|---:|---:|---|
| **`g10a_0_sys10_base`** | **Gen 10A Lossless Systems Anchor:** `<GEN9B_WINNER_PRESET>` (`K=1`) + Sprint-1 (`L1` Triton aug + `L2` `G9-S3c`/`W3-4c` + `L4` `A5-cpp`) + `D3/D4-v3/SIREN-0spill` + In-Eval Shadow Soup | **`~101 ms`** (`~1,280` st) | `32` (`1.0×`) | **Gate:** `TRUE wall <= 104 ms` (`-12.5 ms` vs `g9b_1`!), `Δfwd(s%4==2) <= 0.4 ms`, `all_bwd − flush_bwd <= 0.6 ms`, `0` `reducer:337`, `0` spikes, beats Gen 9A `53.12%` by `>= +1.5 pp`! |
| **`g10a_1_mo_idbank_k3_nat`** | **Pillar 1 (`G10-M1` Natural `K=3`):** Orthogonal ID-Bank (`n_prefix=8` unchanged!) + `read_multiobj_into(K=3)` (`0 GB` disk on `v9`!) + `soft_aggregate_logits` + `ObjCrossAttn` + `VOSMultiObjLoss` (`b1_mo_paste=0.0`) | `~112 ms` (`~1,160` st) | **`~62`** (`1.95×`) | Isolates pure `1.95×` real-sibling joint-track supervision + `(K+1)`-way softmax competition on strict **`K=1` eval**! **Promote if** `>= +0.60 pp` Pri `K=1` OR `>= +0.80 pp` Cust (`MOSEv2`/`DanceTrack`)! |
| **`g10a_2_mo_idbank_k3_paste`** | **`G10-M1 + B1-MultiObj` Paste (`p=0.65`):** `g10a_1` + inline Triton `B1-MultiObj` batch object-paste inside `vos_aug_triton.py` (`+0.05 ms`!), filling empty slots on `K=1/2` clips | `~112.5 ms` (`~1,155` st) | **`~86`** (**`2.7×`!**) | Tests whether boosting active `K` from `1.95× → 2.7×` via occlusion-ordered paste beats `g10a_1` on BOTH `SA-V`/`LVOS` AND `Custom`! **Promote over `g10a_1` if** `>= +0.25 pp` Pri `K=1` & `>= -0.10 pp` Cust! |
| **`g10a_3_deaot_promptfree_k3`** | **Pillar 1B (`G10-M4` DeAOT Dual-Stream `K=3`):** Prompt-free `8`-block `385.9M` RGB trunk + parallel `d_id=256` gated ID stream (`4` taps) + `K=3` w/ paste | `~114 ms` (`~1,140` st) | **`~86`** (`2.7×`) | Clean head-to-head A/B vs `g10a_2` (`IDBank-SharedTrunk`): tests whether prompt-free visual trunk matches prompt-aware trunk from scratch while unlocking `5–8×` faster multi-object eval! **Promote if** beats `g10a_2` OR within `0.15 pp`! |
| **`g10a_4_discmf_ptr_memqual`** | **Pillar 2A (`G10-M2a` `s=16` Memory):** `DiscMF-Triton` (`D_p=64` diag Ridge-LDA + Yaad-ETTT, `<0.5 ms`) + `ObjPtrBank (M=16)` + `MemQualityHead` (`pred_iou * pred_occ` 4-bank gate!) (`K=1`) | `~102.5 ms` (`~1,260` st) | `32` | Clean 1-var memory engine isolation (directly replacing heavy `g9a_5` Cholesky!). **Promote if** `>= +0.40 pp` Pri (`SA-V`/`LVOS`/`reapJ >= +0.8 pp`) at `<= +2.5 ms`! |
| **`g10a_5_s8_recmem`** | **Pillar 2B (`G10-M2b` `s=8` Recurrent Memory):** `S8-RecMem` (`s16→s8` flow-warp + half-shifted `S8Win2-Shift` + `LiVOS` `O(1)` `S8-GLM` `64×64` linear matching!) (`K=1`) | `~103 ms` (`~1,255` st) | `32` | Direct 1-var upgrade over Gen 9B `S8Win2`: infinite spatial radius at `8×8 px` resolution for `<0.5%` tiny `SA-V`/`LVOS` jumps! **Promote if** `>= +0.35 pp` Pri (`SA-V`/`tiny >= +0.7 pp`) at `<= +3.0 ms`! |
| **`g10a_6_closedloop_fgkv`** | **Pillar 3 (`G10-M3` Closed-Loop + `v0`-Fixed `AsymKV-v2`):** Mid-trunk `M_fb` + midpoint anchor refresh + **`v0_resid`-fixed `AsymKV-v2 (L_kv=3272)`** + `25%` `Recycled-Top2 (Blocks 6..7)` (`K=1`) | `~107 ms` (`~1,210` st) | `32` | Directly attacks the **`-7.0 pp` `J < F` region completeness gap** & cures `models.py:17703` `v0_resid` bug! **Promote if** `>= +0.40 pp` Pri (or `J` gain `>= +0.60 pp` shrinking `F − J` gap)! |
| **`g10a_7_slimb_and_hpre_fp8`** | **Sub-`95 ms` Speed Gate (`#891` `L3 + L5`):** `Fast2Tap-v2-SlimB` (`fast_2tap_slim_s2=True, d2=64`, `-3.0 ms`) + Full-Gluon `NVFP4` `0`-spill `w1` fwd + **`save_hpre_fp8=True`** (`-1.2 ms, -1.46 GiB`) | **`~95.5 ms`** (**`~1,355` st!**) | `32` | Clean 1-var precision/decoder gate unlocking **SUB-`95 ms` `512²` / SUB-`145 ms` `640²`**! **Promote if** `step_ms <= g10a_0 - 3.5 ms` AND `Pri >= g10a_0 - 0.10 pp`, `Cust >= g10a_0 - 0.10 pp`! |
| **`g10a_8_cd5pct_opt20`** | **Optimizer 2.0 Gate (`#888`):** `fp8_bf16_cooldown_frac=0.05` + `--aug-cooldown-end-frac 0.95` + matched `Power-EMA (0.015,0.025,0.045)` + `swa (0.03,0.05,0.08)` + Stage-4 upper-depth LR (`0.75/1.0/1.2×`) | **`~99.5 ms`** blended (`~1,310` st) | `32` | Tests `+100` extra `600 s` steps from `5%` BF16 CD with drift-free matched shadows (`#888` §2.3)! **Promote if** `>= +0.15 pp` Pri & `>= 0.00 pp` Cust! |
| **`g10a_9_apex_preview_k3`** | **Gen 10 Apex Stack Preview:** Composes `G10-M1 (K=3 + B1-MultiObj)` + `G10-M2a (DiscMF + ObjPtr + MemQuality)` + `G10-M2b (S8-RecMem)` + `v0`-fixed `AsymKV-v2` (+ `SlimB` if verified!) | **`~111–116 ms`** (`~1,130` st) | **`~86`** (**`2.7×`!**) | **Early Fusion Integration Gate:** Verifies synergistic super-additive gain (`+1.5–2.5 pp` in `120 s`!), `48/48` MXFP8, `1.0000×` ZeRO-1, `0` `reducer:337`, and `~52 GB` VRAM BEFORE committing `8 × 600 s` Gen 10B! |

*(Total Gen 10A wall-clock budget: `10 × (120 s + ~30 s JIT + ~25 s Eval-v3) ≈ 29 min` on `8× B300`! All runs judged strictly on **`K=1` single-object Primary + Custom Eval-v3/MS-640** for 100% apples-to-apples comparison against Gen 8B/9B, with `MO-Joint` logged only as a separate secondary metric!)*

---

## 4. Gen 10B (`8 × 600.0 s`) Graduation Path to `70–75%+` Primary & `88–90%+` Custom

Once Gen 10A locks winners AND `scripts/build_v10_t16_longsav.py` (`#889`, `~6.5 min` CPU, `21,620` `T=16` clips with `98%` `K>=2` / `95%` `K>=3` `SA-V` `stride 8..32`) completes:
1. **`g10b_1`–`g10b_4` (Clean 1-Var `600 s` Scaling):** `Sys10 Base` (`~6,900` st @ `94 ms`!) → `+ G10-M1 (K=3)` (`~5,800` st × `86` obj = **`500K` supervised tracks!**) → `+ G10-M2 (HierRecMem-s16s8)` → **`G10-Apex (M1+M2+M3)` @ `512² T=8`**.
2. **`g10b_5`–`g10b_6` (Sequential 5-Stage `T=16 → BF16 640²` Polish, `#888` §2.4):** `256:10 → 384:20 → 512:50 → 512×T16 (v10_t16_longsav, p=0.5):10 → 640×T8 (BF16 CD + Wave-10):10` (`~5,700` st, `~154 ms` @ `640²` even with `K=3`!), comparing `G10-Apex` vs `G10-Apex + Recycled-Top2`.
3. **`g10b_7`–`g10b_8` (`Fork-After-Rewind` Single-Model Grand Soup, `#888` §1.4):** Fork 2–3 specialized `300 s` Stage-3/4 branches (`640²` polish, `T=16` long-horizon, clean `v8_clean` precision) from ONE shared `50%` `fork_50pct.pt` ancestor (`0` LMC barrier!) → `model_soup.py` produces **ONE `403M` Grand Soup checkpoint** (`1.0×` inference cost!) targeting **`70–75%+` Primary (`K=1` strict) & `88–90%+` Custom**, with optional 2-model diverse logit ensemble pushing even higher!
